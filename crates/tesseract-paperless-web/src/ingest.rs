//! The ingestion pipeline: raw bytes -> S-2 gate -> OCR -> `DocIr` -> archive.
//!
//! ```text
//!   S-2 DECIDES BEFORE RECOGNITION SPENDS ANYTHING.
//! ```
//!
//! Mirrors `tesseract_paperless::intake::ingest_doc_ir`'s shape (gate first,
//! producer only runs on `Verdict::Novel`) with the producer instantiated as
//! THIS binary's own OCR call. `ingest_doc_ir` takes a synchronous closure;
//! this crate's producer is inherently async (recognition is dispatched via
//! `spawn_blocking`, the store write is async I/O), so the pipeline is
//! written out here rather than forced through that generic entry point. The
//! invariant it protects — the gate decides before the producer runs, and a
//! duplicate's bytes never reach the producer at all — holds identically:
//! see [`ingest_for_customer`]'s early return on [`Verdict::Duplicate`].

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use ogar_doc_ir::DocIr;
use serde_json::Value;
use tesseract_ogar::reasoning::SentenceBelief;
use tesseract_ogar::sentences::assemble_sentences;
use tesseract_ogar::{BinarizeMode, OcrExecError, OcrRequest, OcrResponse};
use tesseract_paperless::blobs::{BlobError, PutOutcome};
use tesseract_paperless::kv::{mint_document_root, preflight, MatchedOn, Verdict};
use tesseract_paperless::search::SearchError;
use tesseract_paperless::store::StoreError;

use crate::customers::Scope;
use crate::decode::decode_grey;
use crate::state::{AppState, OcrLang};

/// What ingesting one upload produced — the S-2 gate's two outcomes, each
/// carrying what a caller needs to redirect to the document's detail page.
#[derive(Debug, Clone)]
pub enum IngestOutcome {
    /// Bytes not seen before: recognized, converted, and stored.
    Stored {
        /// Hex `content_sha256` — the document's primary key.
        hash_hex: String,
        /// The minted root address.
        document_guid: [u8; 16],
        /// Pages in the recognized document.
        page_count: usize,
        /// Mean word confidence, 0..=100.
        mean_confidence: u32,
        /// Whether the recognizer itself was not confident.
        low_confidence: bool,
        /// How many SPO triples the reasoning layer extracted across every
        /// sentence on the page. `0` either because extraction never ran
        /// (`spo_extraction_ran == false`, no deepnsm vocabulary loaded) or
        /// because it ran and genuinely found nothing — `spo_extraction_ran`
        /// is what tells the two apart.
        triple_count: usize,
        /// Whether the reasoning layer ran at all — a loaded `AppState`
        /// reasoner, independent of whether any triples were actually
        /// found (see `triple_count`).
        spo_extraction_ran: bool,
    },
    /// Bytes already held — recognition was skipped entirely. The OCR pass
    /// this branch never runs is exactly the spend S-2 exists to save.
    Duplicate {
        /// Hex `content_sha256` of the incoming (and the matched) bytes.
        hash_hex: String,
        /// The already-stored document's root address.
        document_guid: [u8; 16],
        /// Which stored hash matched.
        matched: MatchedOn,
        /// The document predated the original-file store, so these bytes
        /// were kept as its original. Its row and metadata are unchanged.
        original_added: bool,
    },
}

impl IngestOutcome {
    /// The hex hash either branch carries — the routing key for a redirect
    /// to `/documents/{hash_hex}`.
    #[must_use]
    pub fn hash_hex(&self) -> &str {
        match self {
            Self::Stored { hash_hex, .. } | Self::Duplicate { hash_hex, .. } => hash_hex,
        }
    }
}

/// Why ingestion failed.
#[derive(Debug)]
pub enum IngestError {
    /// The uploaded bytes did not decode to an image.
    Decode(String),
    /// The `spawn_blocking` recognition task itself panicked or the server
    /// is shutting down (permit acquisition failed).
    Task(String),
    /// The recognizer failed.
    Recognize(OcrExecError),
    /// `doc.v1` -> `DocIr` conversion failed.
    Convert(ogar_from_docv1::FromDocV1Error),
    /// The original could not be kept. For a new document nothing was
    /// stored: the row is only written after its original is (S-5).
    Blob(BlobError),
    /// The archive write failed.
    Store(StoreError),
    /// The document was archived, but the search index write failed --
    /// stored yet unsearchable. Reported rather than swallowed (see
    /// [`ingest_for_customer`]'s doc comment on why this is a real, if narrow, gap).
    Search(SearchError),
    /// The archive already holds these bytes, filed under a customer the
    /// uploader cannot see. Nothing was changed.
    Hidden,
    /// The archive already holds these bytes and the document is in the
    /// trash. Nothing was changed: the uploader restores it from the trash
    /// instead (paperless-ngx answers "duplicate (in trash)" the same way).
    Trashed,
}

impl std::fmt::Display for IngestError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Decode(e) => write!(f, "decode: {e}"),
            Self::Task(e) => write!(f, "recognition task: {e}"),
            Self::Recognize(e) => write!(f, "recognition: {e:?}"),
            Self::Convert(e) => write!(f, "doc.v1 conversion: {e:?}"),
            Self::Blob(e) => write!(f, "original-file store: {e}"),
            Self::Store(e) => write!(f, "archive write: {e}"),
            Self::Search(e) => write!(f, "search index write: {e}"),
            Self::Hidden => write!(f, "already held under a customer the uploader cannot see"),
            Self::Trashed => write!(
                f,
                "this file is already in the archive, in the trash; restore it from the trash"
            ),
        }
    }
}

/// Run the S-2-gated ingest pipeline over one upload's raw bytes.
///
/// `mime` is the caller's best-effort guess at the source media type
/// (informational, carried into [`DocIr::mime`] — the decoder itself sniffs
/// the real image format independently and does not trust this value).
///
/// # A named gap: the archive write and the search-index write are not one
/// transaction
///
/// `store.put` and `search.index_document` are two separate stores with no
/// shared commit. If the process dies between them, the document is archived
/// (findable by direct link, by `LanceStore::list`) but not yet in the search
/// index -- an inconsistency, not data loss, because the index holds no text
/// of its own. `Err(IngestError::Search(_))` surfaces it, and
/// `tesseract_paperless::reconcile` repairs it on the next start.
///
/// # Filing under a customer
///
/// The customer is written under the document's hash lock, after a re-check
/// that no other upload committed the same bytes meanwhile, and before the
/// document row. So only the upload that actually creates the document sets
/// its customer (a concurrent upload of the same file by another customer gets
/// `Duplicate` and changes nothing), and a committed document is never left
/// without the customer it was uploaded for, even if search indexing fails
/// afterwards. A duplicate never changes the customer it has. The caller has
/// validated `customer` against its scope.
pub async fn ingest_for_customer(
    state: &Arc<AppState>,
    bytes: Vec<u8>,
    filename: Option<String>,
    mime: &str,
    customer: Option<&str>,
    scope: &Scope,
    lang: OcrLang,
) -> Result<IngestOutcome, IngestError> {
    // The recognizer for the document's language; German falls back to
    // English when the German model is not installed.
    let lang = state.executor_for(lang).1;
    let (hash, verdict) = preflight(&bytes, &state.store);
    let hex = format!("{hash:?}");

    if let Verdict::Duplicate { matched } = verdict {
        // The gate looked before taking the lock, so a delete may have removed
        // the document since. Re-check under the lock: a document that is gone
        // is uploaded as new (below), never answered as "already held" with a
        // link to nothing.
        #[cfg(test)]
        crate::state::lock_probe::reached(&hex);
        let held = state.hash_lock(&hash).lock_owned().await;
        if state
            .store
            .get(&hex)
            .await
            .map_err(IngestError::Store)?
            .is_some()
        {
            // Checked under the lock refiling also takes, before the original
            // is attached: a document moved to another customer meanwhile is
            // refused here, not after it has been changed.
            if !may_see(state, scope, &hex).await {
                drop(held);
                return Err(IngestError::Hidden);
            }
            // After the visibility check, so a caller who cannot see the
            // document learns nothing about it, not even that it is trashed.
            if state
                .store
                .meta()
                .is_trashed(&hex)
                .await
                .map_err(IngestError::Store)?
            {
                drop(held);
                return Err(IngestError::Trashed);
            }
            // Deterministic from the hash alone — no store round-trip needed to
            // learn the address a Stored ingest of these exact bytes already
            // minted (`store::LanceStore::put` computes the identical value).
            let guid = mint_document_root(&hash).root.0.to_bytes();
            // A document stored before originals were kept has a row and no
            // blob. These bytes hash to its key, so they are its original: keep
            // them, and change nothing else. No recognition either way.
            // The lock moves into the blocking write and is released only when
            // it returns, even if this request is cancelled meanwhile: a refile
            // or a delete cannot slip in while the original is being written.
            let original_added = if matched == MatchedOn::Original {
                let st = state.clone();
                let outcome = tokio::task::spawn_blocking(move || {
                    let _held = held;
                    st.blobs.put(&hash, &bytes)
                })
                .await
                .map_err(|e| IngestError::Task(e.to_string()))?
                .map_err(IngestError::Blob)?;
                outcome == PutOutcome::Written
            } else {
                drop(held);
                false
            };
            if original_added {
                // The record in S3 says the document has no original yet.
                state.replicate_document(&hex);
            }
            return Ok(IngestOutcome::Duplicate {
                hash_hex: hex,
                document_guid: guid,
                matched,
                original_added,
            });
        }
        drop(held);
    }

    // S-2 cleared: pay for recognition now, off the async runtime, bounded by
    // the shared permit pool so a burst of uploads can't oversubscribe CPU.
    let permit = state
        .recognize_permits
        .clone()
        .acquire_owned()
        .await
        .map_err(|_| IngestError::Task("server is shutting down".to_string()))?;
    let st = state.clone();
    let (bytes, doc_json, spo_json, triple_count) = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let (grey, w, h) = decode_grey(&bytes).map_err(IngestError::Decode)?;
        let executor = st.executor_for(lang).0;
        let doc_json = match executor.execute(OcrRequest::RecognizeDocument {
            grey: &grey,
            width: w,
            height: h,
            with_dict: true,
            harvest_profile: None,
            binarize: BinarizeMode::default(),
        }) {
            Ok(OcrResponse::DocumentOut { doc_json, .. }) => doc_json,
            Ok(_) => unreachable!("RecognizeDocument always returns DocumentOut"),
            Err(e) => return Err(IngestError::Recognize(e)),
        };

        // Reasoning layer — sentence assembly + deepnsm SPO/`NarsTruth`
        // extraction, run over the SAME already-decoded `grey` buffer as a
        // second recognition pass (`RecognizePageWords`, the typed
        // `LineWords` surface `reasoning.rs`/`sentences.rs` need — distinct
        // from `RecognizeDocument`'s serialized `doc.v1` string above).
        // Mirrors `tesseract-ogar/examples/ocr_demo.rs`'s own step 6.
        // `None` reasoner (no deepnsm vocabulary loaded) means this whole
        // block is skipped, not a failed ingest.
        // The deepnsm vocabulary is the English COCA list and its parser reads
        // English word order, so facts are extracted from English documents
        // only. A German document is archived without them, not with English
        // misreadings of German sentences.
        let reasoner = st.reasoner.as_ref().filter(|_| lang == OcrLang::Eng);
        let (spo_json, triple_count) = match reasoner {
            Some(reasoner) => {
                let words = match executor.execute(OcrRequest::RecognizePageWords {
                    grey: &grey,
                    width: w,
                    height: h,
                    with_dict: true,
                }) {
                    Ok(OcrResponse::LineWordsOut(lines)) => lines,
                    Ok(_) => unreachable!("RecognizePageWords always returns LineWordsOut"),
                    Err(e) => return Err(IngestError::Recognize(e)),
                };
                let page = tesseract_ogar::DocPage::from_line_words(
                    &words,
                    executor.charset(),
                    w as u32,
                    h as u32,
                );
                let sentences = assemble_sentences(&page);
                let beliefs = reasoner.analyze(sentences);
                let triple_count = beliefs.iter().map(|b| b.triples.len()).sum();
                (Some(spo_beliefs_to_json(&beliefs)), triple_count)
            }
            None => (None, 0),
        };

        Ok((bytes, doc_json, spo_json, triple_count))
    })
    .await
    .map_err(|e| IngestError::Task(e.to_string()))??;

    let (mean_confidence, low_confidence) = quality_from_doc_json(&doc_json);
    let ir: DocIr = ogar_from_docv1::from_doc_v1(&doc_json, *hash.as_bytes(), mime)
        .map_err(IngestError::Convert)?;
    let page_count = ir.pages.len();
    let spo_extraction_ran = state.reasoner.is_some() && lang == OcrLang::Eng;

    let ingested_at_unix_ms = now_unix_ms();

    // S-5: the original lands before the row is written. A crash between the
    // two leaves a blob without a row, which the next upload of the same bytes
    // reuses; it can never leave a row without its original. Kept only once
    // recognition succeeded, so a file that is not a readable image never
    // reaches the store. The hash lock keeps a concurrent delete of the same
    // document from removing the original between these two writes.
    let lock = state.hash_lock(&hash);
    let held = lock.lock().await;
    // Another upload of the same bytes may have committed while this one was
    // recognizing. It created the document and set its customer; this one is a
    // duplicate and changes nothing.
    if state
        .store
        .get(&hex)
        .await
        .map_err(IngestError::Store)?
        .is_some()
    {
        let visible = may_see(state, scope, &hex).await;
        let trashed = visible
            && state
                .store
                .meta()
                .is_trashed(&hex)
                .await
                .map_err(IngestError::Store)?;
        drop(held);
        if !visible {
            return Err(IngestError::Hidden);
        }
        if trashed {
            return Err(IngestError::Trashed);
        }
        return Ok(IngestOutcome::Duplicate {
            hash_hex: hex,
            document_guid: mint_document_root(&hash).root.0.to_bytes(),
            matched: MatchedOn::Original,
            original_added: false,
        });
    }
    let st = state.clone();
    tokio::task::spawn_blocking(move || st.blobs.put(&hash, &bytes))
        .await
        .map_err(|e| IngestError::Task(e.to_string()))?
        .map_err(IngestError::Blob)?;
    // The hash has no document row, so any metadata still keyed by it is an
    // orphan a failed delete or an earlier failed attempt left: assignments,
    // review flag, details (title, created day, ASN). The new document must not
    // inherit them, and a leftover ASN must not stay reserved.
    state
        .store
        .meta()
        .forget_document(&hex)
        .await
        .map_err(IngestError::Store)?;
    // Before the row: a failure here stores nothing visible, and a crash
    // between the two leaves an orphan customer row the next start removes.
    // Written even without a customer: `None` clears an orphan a failed
    // earlier attempt left, which this document must not inherit.
    {
        state
            .store
            .meta()
            .set_customer(&hex, customer, ingested_at_unix_ms)
            .await
            .map_err(|e| match e {
                tesseract_paperless::archive_meta::MetaError::Store(e) => IngestError::Store(e),
                other => IngestError::Task(other.to_string()),
            })?;
    }

    let guid = state
        .store
        .put(
            &hash,
            filename.as_deref(),
            mean_confidence,
            low_confidence,
            &ir,
            ingested_at_unix_ms,
            spo_json.as_deref(),
        )
        .await
        .map_err(IngestError::Store)?;
    drop(held);
    // The S3 copy of the original and record, as soon as the local commit
    // stands: not after search indexing, so a failed index write cannot leave
    // a committed document uncopied (`docs/RECOVERY.md` §4).
    state.replicate_document(&hex);

    // Same text `LanceStore::put` itself just computed and stored -- recomputed
    // here rather than threaded through `put`'s return value, since it is a
    // cheap linear walk over `ir` and keeps `LanceStore`'s API from having to
    // know a search index exists at all.
    let text_for_search = tesseract_paperless::render::plain_text(&ir);
    let text_for_s8 = text_for_search.clone();
    let display_name = filename.clone().unwrap_or_default();
    let st = state.clone();
    let hex_for_index = hex.clone();
    tokio::task::spawn_blocking(move || {
        st.search
            .index_document(&hex_for_index, &display_name, &text_for_search)
    })
    .await
    .map_err(|e| IngestError::Task(e.to_string()))?
    .map_err(IngestError::Search)?;

    // S-8 at ingest (spec R8): assign what the non-AUTO definitions' rules
    // match. The document is already archived, so a failure here is logged,
    // never turned into a failed upload.
    s8_assign(state, &hex, &text_for_s8).await;

    // The metadata the rules may have assigned. A failure there never fails
    // the upload (`docs/RECOVERY.md` §4).
    state.replicate_metadata();

    Ok(IngestOutcome::Stored {
        hash_hex: hex,
        document_guid: guid.0.to_bytes(),
        page_count,
        mean_confidence,
        low_confidence,
        triple_count,
        spo_extraction_ran,
    })
}

/// [`ingest_for_customer`] without a customer, as tests call it.
#[cfg(test)]
pub async fn ingest(
    state: &Arc<AppState>,
    bytes: Vec<u8>,
    filename: Option<String>,
    mime: &str,
) -> Result<IngestOutcome, IngestError> {
    ingest_for_customer(
        state,
        bytes,
        filename,
        mime,
        None,
        &Scope::All,
        OcrLang::Eng,
    )
    .await
}

/// Whether `scope` covers the document's current customer. A failed read
/// answers no: an upload is refused rather than let through unchecked.
async fn may_see(state: &AppState, scope: &Scope, hex: &str) -> bool {
    if *scope == Scope::All {
        return true;
    }
    match state.store.meta().customer_of(hex).await {
        Ok(customer) => scope.covers(customer.as_deref()),
        Err(_) => false,
    }
}

/// Milliseconds since the Unix epoch; 0 if the clock is before it.
pub(crate) fn now_unix_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
        .unwrap_or(0)
}

/// Run S-8 on a freshly archived document and write what it matched, with
/// `source = rule`. Never marks the document reviewed (spec R3a).
async fn s8_assign(state: &AppState, hash_hex: &str, text: &str) {
    use tesseract_paperless::archive_meta::Source;
    let meta = state.store.meta();
    let defs = match meta.definitions().await {
        Ok(d) => d,
        Err(e) => {
            eprintln!("tesseract-paperless-web: S-8 skipped for {hash_hex}: {e}");
            return;
        }
    };
    let existing = meta.assignments_for(hash_hex).await.unwrap_or_default();
    let now = now_unix_ms();
    for (kind, id) in tesseract_paperless::auto_model::s8_matches(&defs, &existing, text) {
        if let Err(e) = meta.assign(hash_hex, kind, id, Source::Rule, now).await {
            eprintln!(
                "tesseract-paperless-web: S-8 could not assign {} {id} to {hash_hex}: {e}",
                kind.as_str()
            );
        }
    }
}

/// Serialize the reasoning layer's per-sentence output to the JSON shape
/// stored in [`tesseract_paperless::store::DocumentRow::spo_json`]: an array
/// of `{text, coverage, truth: {frequency, confidence}, triples: [{subject,
/// predicate, object}]}` objects, one per assembled sentence (including
/// sentences with zero triples — a low/zero-coverage sentence is still
/// reported, matching `SentenceReasoner::analyze`'s own
/// never-drop-a-sentence guarantee). Neither `SentenceBelief` nor its
/// fields derive `serde::Serialize` (they live in `tesseract-ogar`, which
/// has no reason to carry a serde dependency for this crate's own storage
/// shape), so this hand-builds the `Value` rather than adding derives
/// upstream.
fn spo_beliefs_to_json(beliefs: &[SentenceBelief]) -> String {
    let sentences: Vec<Value> = beliefs
        .iter()
        .map(|b| {
            let triples: Vec<Value> = b
                .triples
                .iter()
                .map(|t| {
                    serde_json::json!({
                        "subject": t.subject,
                        "predicate": t.predicate,
                        "object": t.object,
                    })
                })
                .collect();
            serde_json::json!({
                "text": b.sentence.text,
                "coverage": b.coverage,
                "truth": {
                    "frequency": b.truth.frequency,
                    "confidence": b.truth.confidence,
                },
                "triples": triples,
            })
        })
        .collect();
    // `Vec<Value>` -> JSON text never fails (every value here is already a
    // valid `Value`, no NaN/Infinity floats can appear from this module's
    // own `sentence_nars_truth` clamp), so a malformed-serialization branch
    // would be dead code -- collapse it to the empty array rather than
    // carry an unreachable `Result`.
    serde_json::to_string(&sentences).unwrap_or_else(|_| "[]".to_string())
}

/// Pull `pages[0].quality.{mean_conf,low_confidence}` out of the RAW
/// `doc.v1` JSON.
///
/// `ogar_from_docv1::from_doc_v1`'s conversion into [`DocIr`] drops the
/// quality object entirely — the IR carries no confidence field at all — so
/// this crate's own archive columns for it can only come from the source
/// JSON, read directly rather than through the typed IR. `recognize_document`
/// always emits exactly one page (`tesseract_ocr::structured::render_doc`
/// hardcodes `"page":1` and never loops), so `pages[0]` is safe; a
/// missing/malformed quality object degrades to `(0, false)` rather than
/// failing the whole ingest over a display-only signal.
fn quality_from_doc_json(doc_json: &str) -> (u32, bool) {
    let v: Value = match serde_json::from_str(doc_json) {
        Ok(v) => v,
        Err(_) => return (0, false),
    };
    let quality = &v["pages"][0]["quality"];
    let mean = quality["mean_conf"]
        .as_f64()
        .unwrap_or(0.0)
        .round()
        .clamp(0.0, 100.0) as u32;
    let low = quality["low_confidence"].as_bool().unwrap_or(false);
    (mean, low)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The happy path: both fields present and well-typed.
    #[test]
    fn quality_reads_mean_conf_and_low_confidence() {
        let json = r#"{"pages":[{"quality":{"mean_conf":87.3,"low_confidence":false}}]}"#;
        assert_eq!(quality_from_doc_json(json), (87, false));
    }

    /// `mean_conf` is `null` on a page with no recognized words — the real
    /// shape `structured::render_doc` emits, not a hypothetical one.
    #[test]
    fn quality_defaults_mean_conf_when_null() {
        let json = r#"{"pages":[{"quality":{"mean_conf":null,"low_confidence":false}}]}"#;
        assert_eq!(quality_from_doc_json(json), (0, false));
    }

    /// `low_confidence: true` must survive the extraction, not just the
    /// numeric field — a one-sided test on `mean_conf` alone could pass with
    /// this field hardcoded to `false`.
    #[test]
    fn quality_reads_low_confidence_true() {
        let json = r#"{"pages":[{"quality":{"mean_conf":12.0,"low_confidence":true}}]}"#;
        assert_eq!(quality_from_doc_json(json), (12, true));
    }

    /// Malformed/absent JSON must degrade, never panic — this signal is
    /// display-only and must not be able to fail the whole ingest.
    #[test]
    fn quality_defaults_on_malformed_json() {
        assert_eq!(quality_from_doc_json("not json"), (0, false));
        assert_eq!(quality_from_doc_json("{}"), (0, false));
    }

    use tesseract_ogar::reasoning::{NarsTruth, ResolvedTriple};
    use tesseract_ogar::sentences::AssembledSentence;

    fn sample_belief(text: &str, triples: Vec<ResolvedTriple>) -> SentenceBelief {
        SentenceBelief {
            sentence: AssembledSentence {
                text: text.to_string(),
                bbox: (0, 0, 100, 10),
                line_indices: vec![0],
                mean_conf: 91.5,
            },
            triples,
            coverage: 0.8,
            truth: NarsTruth::new(0.9, 0.75),
        }
    }

    /// The round-trippable shape a consumer of `spo_json` needs: sentence
    /// text, coverage, the truth pair, and every triple field — verified by
    /// parsing the output back rather than substring-matching the string
    /// (a substring check could pass on a shape a real JSON consumer can't
    /// actually read).
    #[test]
    fn spo_beliefs_to_json_round_trips_a_real_triple() {
        let belief = sample_belief(
            "The dog sees the cat.",
            vec![ResolvedTriple {
                subject: "dog".to_string(),
                predicate: "see".to_string(),
                object: Some("cat".to_string()),
            }],
        );
        let json = spo_beliefs_to_json(std::slice::from_ref(&belief));
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("valid JSON");
        assert_eq!(parsed.as_array().expect("array").len(), 1);
        let s0 = &parsed[0];
        assert_eq!(s0["text"], "The dog sees the cat.");
        assert!((s0["coverage"].as_f64().expect("coverage") - 0.8).abs() < 1e-6);
        assert!((s0["truth"]["frequency"].as_f64().expect("frequency") - 0.9).abs() < 1e-6);
        assert!((s0["truth"]["confidence"].as_f64().expect("confidence") - 0.75).abs() < 1e-6);
        let triples = s0["triples"].as_array().expect("triples array");
        assert_eq!(triples.len(), 1);
        assert_eq!(triples[0]["subject"], "dog");
        assert_eq!(triples[0]["predicate"], "see");
        assert_eq!(triples[0]["object"], "cat");
    }

    /// An intransitive triple's `object: None` must survive as JSON `null`,
    /// not be silently dropped or coerced to an empty string — the
    /// distinction a reader needs to tell "no object" from "empty object".
    #[test]
    fn spo_beliefs_to_json_preserves_a_null_object() {
        let belief = sample_belief(
            "The dog barks.",
            vec![ResolvedTriple {
                subject: "dog".to_string(),
                predicate: "bark".to_string(),
                object: None,
            }],
        );
        let json = spo_beliefs_to_json(std::slice::from_ref(&belief));
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("valid JSON");
        assert!(parsed[0]["triples"][0]["object"].is_null());
    }

    /// A sentence with zero triples (the reasoning layer's own
    /// never-drop-a-sentence guarantee) must still appear in the array —
    /// an implementation that filtered empty-triple sentences out would
    /// silently lose the sentence's own text/coverage/truth from the
    /// stored record.
    #[test]
    fn spo_beliefs_to_json_never_drops_a_zero_triple_sentence() {
        let belief = sample_belief("Zxqvblorptfizz wobbledoop.", Vec::new());
        let json = spo_beliefs_to_json(std::slice::from_ref(&belief));
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("valid JSON");
        assert_eq!(parsed.as_array().expect("array").len(), 1);
        assert!(parsed[0]["triples"]
            .as_array()
            .expect("triples array")
            .is_empty());
    }

    /// An empty belief slice (extraction ran but produced no sentences —
    /// distinct from `spo_extraction_ran == false`) must serialize to the
    /// empty JSON array, never an error string or a malformed value.
    #[test]
    fn spo_beliefs_to_json_of_no_beliefs_is_an_empty_array() {
        assert_eq!(spo_beliefs_to_json(&[]), "[]");
    }
}
