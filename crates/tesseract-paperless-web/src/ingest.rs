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

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use ogar_doc_ir::DocIr;
use serde_json::Value;
use tesseract_ocr_pdf::{
    extract_page_image, extract_text_layer, page_media_box_points, pdf_page_count,
};
use tesseract_ogar::reasoning::{SentenceBelief, SentenceReasoner};
use tesseract_ogar::recall::{recall, Recalled, TextMemory};
use tesseract_ogar::sentences::assemble_sentences;
use tesseract_ogar::{
    best_turn, binarize_mode_for, may_be_turned, straighten_turned, OcrExecError, OcrExecutor,
    OcrRequest, OcrResponse, Straightened, Turn, READER_VERSION,
};
use tesseract_paperless::archive_meta::Collection;
use tesseract_paperless::blobs::{BlobError, PutOutcome};
use tesseract_paperless::kv::{mint_document_root, preflight, ContentSha256, MatchedOn, Verdict};
use tesseract_paperless::search::SearchError;
use tesseract_paperless::store::{DocumentRow, StoreError};
use tesseract_paperless::word_truth::{self, Weighed};

use crate::customers::Scope;
use crate::decode::decode_grey;
use crate::replica::Replica;
use crate::state::{AppState, EnglishWords, OcrLang};

/// Most pages one PDF upload may have. A policy pin that bounds the
/// recognition time and memory a single upload can cost; a longer PDF is
/// refused with [`IngestError::TooManyPages`] before any page is recognized.
pub const MAX_PDF_PAGES: usize = 50;

/// Smallest page-image side, in pixels, the recognizer's line path accepts
/// (the same floor `decode_grey` applies to image uploads). A smaller image
/// embedded in a PDF page is not recognized; the page falls back to its text
/// layer.
const MIN_PAGE_IMAGE_DIM: usize = 3;

/// Resolution, in dots per inch, at which a page with no image gets its pixel
/// size from its `/MediaBox` (the same 300 dpi the archive PDF is rebuilt at).
const TEXT_PAGE_DPI: f64 = 300.0;

/// Whether `bytes` start with the PDF signature `%PDF-`.
#[must_use]
pub fn is_pdf(bytes: &[u8]) -> bool {
    bytes.starts_with(b"%PDF-")
}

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

/// Why ingestion failed.
#[derive(Debug)]
pub enum IngestError {
    /// The uploaded bytes did not decode to an image, or are an unreadable PDF.
    Decode(String),
    /// A PDF with more pages than [`MAX_PDF_PAGES`].
    TooManyPages {
        /// Pages the PDF has.
        pages: usize,
        /// The limit, [`MAX_PDF_PAGES`].
        max: usize,
    },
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
            Self::TooManyPages { pages, max } => write!(
                f,
                "this PDF has {pages} pages; at most {max} pages are accepted per upload"
            ),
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
    ingest_into(
        state,
        bytes,
        filename,
        mime,
        Collection::Archive,
        customer,
        scope,
        lang,
    )
    .await
}

/// [`ingest_for_customer`] into `collection`. `scope` is the caller's scope in
/// that collection, for the duplicate checks: an upload of bytes the archive
/// already holds in ANOTHER collection is refused as [`IngestError::Hidden`]
/// and changes nothing, so a file can never move between collections by being
/// uploaded again. The collection is written with the customer, under the same
/// lock and before the document row.
#[allow(clippy::too_many_arguments)]
pub async fn ingest_into(
    state: &Arc<AppState>,
    bytes: Vec<u8>,
    filename: Option<String>,
    mime: &str,
    collection: Collection,
    customer: Option<&str>,
    scope: &Scope,
    lang: OcrLang,
) -> Result<IngestOutcome, IngestError> {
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
            if !may_see(state, scope, collection, &hex).await {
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

    // S-2 cleared: pay for recognition now.
    let (bytes, reading) =
        read_document(state, &hash, bytes, filename.as_deref(), mime, lang).await?;
    let page_count = reading.ir.pages.len();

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
        let visible = may_see(state, scope, collection, &hex).await;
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
        state
            .store
            .meta()
            .set_collection(&hex, collection, ingested_at_unix_ms)
            .await
            .map_err(IngestError::Store)?;
    }

    let guid = state
        .store
        .put_recalled(
            &hash,
            filename.as_deref(),
            reading.mean_confidence,
            reading.low_confidence,
            &reading.ir,
            ingested_at_unix_ms,
            reading.spo_json.as_deref(),
            reading.recalled_json.as_deref(),
            Some(READER_VERSION),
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
    let text_for_search = tesseract_paperless::render::plain_text(&reading.ir);
    let text_for_s8 = text_for_search.clone();
    let display_name = filename.clone().unwrap_or_default();
    let st = state.clone();
    let hex_for_index = hex.clone();
    // The index result is reported only after the rules and workflows below
    // have run: the document is already committed, and a retry of the same
    // file takes the duplicate path, so returning here would leave it without
    // its rule assignments and workflow actions for good.
    let indexed = tokio::task::spawn_blocking(move || {
        st.search
            .index_document(&hex_for_index, &display_name, &text_for_search)
    })
    .await
    .map_err(|e| IngestError::Task(e.to_string()))
    .and_then(|r| r.map_err(IngestError::Search));

    // S-8 at ingest (spec R8): assign what the non-AUTO definitions' rules
    // match. The document is already archived, so a failure here is logged,
    // never turned into a failed upload.
    s8_assign(state, &hex, &text_for_s8).await;

    // Workflows with the "document added" trigger run after S-8, so a
    // workflow can override or remove what a matching rule assigned.
    run_workflows(state, &hex, filename.as_deref(), &text_for_s8).await;

    // The metadata the rules may have assigned. A failure there never fails
    // the upload (`docs/RECOVERY.md` §4).
    state.replicate_metadata();
    indexed?;

    Ok(IngestOutcome::Stored {
        hash_hex: hex,
        document_guid: guid.0.to_bytes(),
        page_count,
        mean_confidence: reading.mean_confidence,
        low_confidence: reading.low_confidence,
        triple_count: reading.triple_count,
        spo_extraction_ran: reading.spo_extraction_ran,
    })
}

/// What reading a document's bytes gave: everything its archive row says about
/// the content.
struct Reading {
    ir: DocIr,
    /// Mean word confidence, 0..=100.
    mean_confidence: u32,
    low_confidence: bool,
    spo_json: Option<String>,
    triple_count: usize,
    /// Whether facts were looked for at all.
    spo_extraction_ran: bool,
    recalled_json: Option<String>,
}

/// Read a document: recognize an image or PDF, take the text of a Word file.
/// `mime` is what the row says unless the bytes are a Word file. Hands `bytes`
/// back.
async fn read_document(
    state: &Arc<AppState>,
    hash: &ContentSha256,
    bytes: Vec<u8>,
    filename: Option<&str>,
    mime: &str,
    lang: OcrLang,
) -> Result<(Vec<u8>, Reading), IngestError> {
    // The recognizer for the document's language; German falls back to
    // English when the German model is not installed.
    let lang = state.executor_for(lang).1;
    // Off the async runtime, bounded by the shared permit pool so a burst of uploads can't oversubscribe CPU.
    let permit = state
        .recognize_permits
        .clone()
        .acquire_owned()
        .await
        .map_err(|_| IngestError::Task("server is shutting down".to_string()))?;
    // A Word file is read, not recognized: decided from the bytes, with the
    // file name only telling the two zip-based formats apart when the bytes
    // alone do not.
    let word = word_kind(&bytes, filename);
    let st = state.clone();
    let (bytes, doc_json, spo_json, triple_count, recalled_json) =
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let executor = st.executor_for(lang).0;
            // The deepnsm vocabulary is the English COCA list and its parser reads
            // English word order, so facts are extracted from English documents
            // only. A German document is archived without them, not with English
            // misreadings of German sentences. `None` (no deepnsm vocabulary
            // loaded, or a German document) skips extraction; it is not a failed
            // ingest.
            let english = st
                .reasoner
                .as_ref()
                .filter(|_| lang == OcrLang::Eng)
                .map(|reasoner| English {
                    reasoner,
                    words: st.words.as_ref(),
                });
            let recognized = if is_pdf(&bytes) {
                recognize_pdf(executor, english, &bytes)?
            } else if let Some(kind) = word {
                read_word(kind, &bytes)?
            } else {
                recognize_image(executor, english, &bytes)?
            };
            Ok::<_, IngestError>((
                bytes,
                recognized.doc_json,
                recognized.spo_json,
                recognized.triple_count,
                recognized.recalled_json,
            ))
        })
        .await
        .map_err(|e| IngestError::Task(e.to_string()))??;

    let (mean_confidence, low_confidence) = quality_from_doc_json(&doc_json);
    let mime: &str = match word {
        Some(kind) => kind.mime(),
        None => mime,
    };
    let mut ir: DocIr = ogar_from_docv1::from_doc_v1(&doc_json, *hash.as_bytes(), mime)
        .map_err(IngestError::Convert)?;
    if word.is_some() {
        // Read from the file's own text, not recognized from pixels.
        ir.source = ogar_doc_ir::Provenance::Dom;
    }
    let reading = Reading {
        ir,
        mean_confidence,
        low_confidence,
        spo_json,
        triple_count,
        spo_extraction_ran: state.reasoner.is_some() && lang == OcrLang::Eng,
        recalled_json,
    };
    Ok((bytes, reading))
}

/// Write `reading` into the document's row and the search index, keeping its
/// name and the time it was archived. If the index cannot be written, the row is
/// put back, so a failure leaves the document as it was. The caller holds the document's hash lock
/// and has checked under it that the document may be changed.
async fn store_reading(
    state: &Arc<AppState>,
    hash: &ContentSha256,
    reading: &Reading,
) -> Result<(), IngestError> {
    let hex = format!("{hash:?}");
    let row = state
        .store
        .get(&hex)
        .await
        .map_err(IngestError::Store)?
        .ok_or(IngestError::Hidden)?;
    // The S3 record is about to be out of date. Noted first, so that a failed
    // copy is made up for by the replicator, also after a restart.
    Replica::record_copy_intent(&state.blobs, &hex)
        .map_err(|e| IngestError::Task(e.to_string()))?;
    let before = row.doc_ir().map_err(|e| IngestError::Task(e.to_string()))?;
    state
        .store
        .put_recalled(
            hash,
            row.filename.as_deref(),
            reading.mean_confidence,
            reading.low_confidence,
            &reading.ir,
            row.ingested_at_unix_ms,
            reading.spo_json.as_deref(),
            reading.recalled_json.as_deref(),
            Some(READER_VERSION),
        )
        .await
        .map_err(IngestError::Store)?;
    let text = tesseract_paperless::render::plain_text(&reading.ir);
    let name = row.filename.clone().unwrap_or_default();
    let st = state.clone();
    let indexed = tokio::task::spawn_blocking(move || st.search.index_document(&hex, &name, &text))
        .await
        .map_err(|e| IngestError::Task(e.to_string()))
        .and_then(|r| r.map_err(IngestError::Search));
    if indexed.is_err() {
        state
            .store
            .put_recalled(
                hash,
                row.filename.as_deref(),
                row.mean_confidence,
                row.low_confidence,
                &before,
                row.ingested_at_unix_ms,
                row.spo_json.as_deref(),
                row.recalled_json.as_deref(),
                row.reader_version,
            )
            .await
            .map_err(IngestError::Store)?;
    }
    indexed
}

/// Read an archived document again from its original `bytes` and replace what
/// the archive holds of its content: text, facts and word suggestions. Its
/// name, dates, metadata, notes and customer stay, and no rule or workflow
/// runs.
///
/// `lock` takes the document's hash lock once the reading is there and checks
/// that the document may still be changed; its error is the caller's refusal.
///
/// # Errors
/// [`IngestError`] when the reading or a write fails; the document is then
/// unchanged, unless putting it back failed too ([`IngestError::Store`]).
pub async fn read_again<G, F>(
    state: &Arc<AppState>,
    hash: &ContentSha256,
    bytes: Vec<u8>,
    row: &DocumentRow,
    lang: OcrLang,
    lock: impl FnOnce() -> F,
) -> Result<(), IngestError>
where
    F: std::future::Future<Output = Option<G>>,
{
    let (_, reading) =
        read_document(state, hash, bytes, row.filename.as_deref(), &row.mime, lang).await?;
    let held = lock().await.ok_or(IngestError::Hidden)?;
    let stored = store_reading(state, hash, &reading).await;
    drop(held);
    state.replicate_document(&format!("{hash:?}"));
    stored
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

/// What recognizing one upload produced, before it is converted and stored.
struct Recognized {
    /// The `doc.v1` JSON: exactly one page for an image, one per PDF page for
    /// a PDF.
    doc_json: String,
    /// Per-sentence facts as stored in `spo_json`; `None` when extraction did
    /// not run.
    spo_json: Option<String>,
    /// SPO triples found across all sentences.
    triple_count: usize,
    /// Corrected and suggested words in a book's fold, as [`recall_words`]
    /// writes them; `None` when there are none.
    recalled_json: Option<String>,
}

/// What reading English text needs: the fact extractor and the word list.
#[derive(Clone, Copy)]
struct English<'a> {
    reasoner: &'a SentenceReasoner,
    words: Option<&'a EnglishWords>,
}

/// One page read for its text: its words, and which of them (by their boxes) lie
/// where a book's fold damaged the page.
struct EnglishPage {
    words: tesseract_ogar::DocPage,
    /// Each with its place on the original raster.
    in_fold: HashMap<(i32, i32, i32, i32), [u32; 4]>,
    /// Those of them the model's own dictionary holds.
    in_dictionary: HashSet<(i32, i32, i32, i32)>,
}

/// Recognize one image upload: decode, recognize, and (when `english` is
/// given) extract facts and word suggestions.
fn recognize_image(
    executor: &OcrExecutor,
    english: Option<English<'_>>,
    bytes: &[u8],
) -> Result<Recognized, IngestError> {
    let (grey, w, h) = decode_grey(bytes).map_err(IngestError::Decode)?;
    let (mut doc_json, read) = recognize_page(executor, english, &grey, w, h)?;
    let mut pages: Vec<(usize, EnglishPage)> = read.into_iter().map(|p| (1, p)).collect();
    let recalled_json =
        english.and_then(|e| recall_words(&mut pages, &[], e.words?, &mut doc_json));
    let (spo_json, triple_count) = facts(english, &pages);
    Ok(Recognized {
        doc_json,
        spo_json,
        triple_count,
        recalled_json,
    })
}

/// The facts of all pages as stored, and how many there are. Read after
/// [`recall_words`], so they never state a word it corrected.
fn facts(english: Option<English<'_>>, pages: &[(usize, EnglishPage)]) -> (Option<String>, usize) {
    let Some(english) = english else {
        return (None, 0);
    };
    let beliefs: Vec<SentenceBelief> = pages
        .iter()
        .flat_map(|(_, p)| english.reasoner.analyze(assemble_sentences(&p.words)))
        .collect();
    let triples = beliefs.iter().map(|b| b.triples.len()).sum();
    (Some(spo_beliefs_to_json(&beliefs)), triples)
}

/// Recall the words a book's fold left half legible, from the readable text of
/// the whole document and the word list. `pages` carry their page numbers;
/// `exact` is the text of the pages that needed no recognition.
///
/// A word with strong evidence ([`word_truth`]) is put into `doc_json` and
/// `pages`, the weaker ones are only suggested. Either way the result says what was read,
/// where, and how sure this is: the word's frequency and confidence as bytes,
/// and whether it was `applied`.
fn recall_words(
    pages: &mut [(usize, EnglishPage)],
    exact: &[&str],
    words: &EnglishWords,
    doc_json: &mut String,
) -> Option<String> {
    if pages.iter().all(|(_, p)| p.in_fold.is_empty()) {
        return None;
    }
    let mut memory = TextMemory::new();
    for (_, p) in pages.iter() {
        memory.learn(&p.words, |w| p.in_fold.contains_key(&w.bbox));
    }
    for text in exact {
        memory.learn_text(text);
    }
    let classes = memory.classes(&words.classes);
    let mut out = Vec::new();
    let mut doc: Option<Value> = None;
    let mut changed = false;
    for (number, p) in pages.iter_mut() {
        let mut corrected: Vec<Recalled> = Vec::new();
        for r in recall(
            &p.words,
            |w| p.in_fold.contains_key(&w.bbox),
            &memory,
            &words.list,
            None,
        ) {
            let line: Vec<&str> = p.words.lines[r.line]
                .words
                .iter()
                .map(|w| w.text.as_str())
                .collect();
            let read = &p.words.lines[r.line].words[r.word];
            if p.in_dictionary.contains(&read.bbox) && !r.outweighs_a_dictionary() {
                continue;
            }
            let Weighed {
                belief,
                sure,
                verdict,
            } = word_truth::weigh(&r, &classes);
            if verdict == word_truth::Verdict::Drop {
                continue;
            }
            let applied = verdict == word_truth::Verdict::Accept && {
                let doc = doc
                    .get_or_insert_with(|| serde_json::from_str(doc_json).unwrap_or(Value::Null));
                replace_word(doc, *number, p.in_fold[&read.bbox], &r.from, &r.to)
            };
            changed |= applied;
            out.push(serde_json::json!({
                "page": number,
                "line": line.join(" "),
                "read": r.from,
                "suggestion": r.to,
                "seen_in_text": r.seen_in_text,
                "sure": (sure * 100.0).floor() / 100.0,
                "frequency": belief.frequency_u8(),
                "confidence": belief.confidence_u8(),
                "applied": applied,
            }));
            if applied {
                corrected.push(r);
            }
        }
        for r in corrected {
            p.words.lines[r.line].words[r.word].text = r.to;
        }
    }
    if let Some(doc) = doc.filter(|_| changed) {
        *doc_json = doc.to_string();
    }
    (!out.is_empty()).then(|| Value::from(out).to_string())
}

/// Put `to` where page `number` of `doc` has `from` at `place` (original
/// raster). Changes nothing unless exactly one word there says that.
fn replace_word(
    doc: &mut Value,
    number: usize,
    [l, t, r, b]: [u32; 4],
    from: &str,
    to: &str,
) -> bool {
    let inside = |v: &Value| {
        bbox_of(&v["bbox"]).is_some_and(|q| {
            let (x, y) = ((q[0] + q[2]) / 2.0, (q[1] + q[3]) / 2.0);
            (f64::from(l)..=f64::from(r)).contains(&x) && (f64::from(t)..=f64::from(b)).contains(&y)
        })
    };
    let mut found: Vec<&mut Value> = Vec::new();
    let page = number.checked_sub(1).and_then(|i| doc["pages"].get_mut(i));
    for region in page
        .and_then(|p| p["regions"].as_array_mut())
        .into_iter()
        .flatten()
    {
        for line in region["lines"].as_array_mut().into_iter().flatten() {
            let words = line["words"].as_array_mut().into_iter().flatten();
            found.extend(words.filter(|w| w["text"] == from && inside(w)));
        }
    }
    let [word] = found.as_mut_slice() else {
        return false;
    };
    word["text"] = Value::from(to);
    true
}

/// Recognize one page raster: straighten it if it is rotated or keystoned
/// (nothing is cropped), recognize the
/// straightened page, and map every box of the `doc.v1` JSON back onto the
/// original raster. Facts and words (when `english` is given) are read from the
/// same straightened page.
///
/// The searchable archive PDF lays the text over the original image (see
/// `routes::placed_words`), so the stored boxes must stay in the original's
/// frame. A page that needs neither correction is recognized as before, byte
/// for byte.
///
/// A page with little readable text gets tried in the other three
/// directions ([`upright`]); its boxes still lie on the original.
fn recognize_page(
    executor: &OcrExecutor,
    english: Option<English<'_>>,
    grey: &[u8],
    w: usize,
    h: usize,
) -> Result<(String, Option<EnglishPage>), IngestError> {
    let read = |turn: Turn| {
        let straightened = straighten_turned(grey, w, h, turn);
        let (page, pw, ph) = straightened
            .as_ref()
            .map_or((grey, w, h), |s| (s.grey.as_slice(), s.w, s.h));
        let (doc_json, words, unread) = recognize_raster(executor, page, pw, ph, false)?;
        Ok::<_, IngestError>((straightened, doc_json, words, unread))
    };
    let (mut straightened, mut doc_json, mut words, mut unread) = read(Turn::None)?;
    if may_be_turned(&words) {
        let turn = upright(executor, &words, grey, w, h)?;
        if turn != Turn::None {
            (straightened, doc_json, words, unread) = read(turn)?;
        }
    }
    // Only now, with the page the right way up: the second reader would find
    // something to read in the wrong directions too.
    if executor.has_second_reader() && is_unsure(&words, unread) {
        let (page, pw, ph) = straightened
            .as_ref()
            .map_or((grey, w, h), |s| (s.grey.as_slice(), s.w, s.h));
        (doc_json, words, _) = recognize_raster(executor, page, pw, ph, true)?;
    }
    if let Some(s) = &straightened {
        doc_json = restore_frame(s, &doc_json, w, h)?;
    }
    if english.is_none() {
        return Ok((doc_json, None));
    }
    let in_fold = straightened.as_ref().map_or_else(HashMap::new, |s| {
        let boxes = words.lines.iter().flat_map(|l| &l.words);
        boxes
            .map(|w| w.bbox)
            .filter(|&(l, t, r, b)| s.in_fold(f64::from(l + r) / 2.0, f64::from(t + b) / 2.0))
            .map(|q| (q, s.box_to_source([q.0, q.1, q.2, q.3].map(f64::from))))
            .collect()
    });
    let in_dictionary = words
        .lines
        .iter()
        .flat_map(|l| &l.words)
        .filter(|w| in_fold.contains_key(&w.bbox))
        .filter(|w| executor.knows_word(w.text.trim_matches(|c: char| !c.is_alphabetic())))
        .map(|w| w.bbox)
        .collect();
    let read = EnglishPage {
        words,
        in_fold,
        in_dictionary,
    };
    Ok((doc_json, Some(read)))
}

/// Whether our own reader doubts a word of the page, or found none in one of its
/// rows (`unread`) or in all of them.
fn is_unsure(page: &tesseract_ogar::DocPage, unread: usize) -> bool {
    let mut words = page.lines.iter().flat_map(|l| &l.words).peekable();
    unread > 0 || words.peek().is_none() || words.any(|w| w.conf < tesseract_ogar::UNSURE)
}

/// The direction a page has to be turned in to be read: tried on the
/// page as it is, without straightening, which is enough to tell.
fn upright(
    executor: &OcrExecutor,
    as_is: &tesseract_ogar::DocPage,
    grey: &[u8],
    w: usize,
    h: usize,
) -> Result<Turn, IngestError> {
    let tried = std::thread::scope(|scope| {
        let runs = Turn::OTHERS.map(|turn| {
            scope.spawn(move || {
                let (page, w, h) = turn.apply(grey, w, h);
                recognize_raster(executor, &page, w, h, false).map(|(_, words, _)| (turn, words))
            })
        });
        runs.into_iter()
            .map(|r| {
                r.join()
                    .unwrap_or_else(|_| Err(IngestError::Task("reading a turned page".into())))
            })
            .collect::<Result<Vec<_>, _>>()
    })?;
    Ok(best_turn(as_is, &tried))
}

/// Rewrite a `doc.v1` JSON from the straightened page's frame into the
/// original's: every `bbox`, every `baseline` (taken at its line's horizontal
/// centre) and the page's own size.
fn restore_frame(
    page: &Straightened,
    doc_json: &str,
    w: usize,
    h: usize,
) -> Result<String, IngestError> {
    let mut doc: Value = serde_json::from_str(doc_json)
        .map_err(|e| IngestError::Task(format!("recognizer output is not JSON: {e}")))?;
    restore_value(page, &mut doc);
    for p in doc
        .get_mut("pages")
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
    {
        p["width"] = Value::from(w);
        p["height"] = Value::from(h);
    }
    Ok(doc.to_string())
}

fn restore_value(page: &Straightened, v: &mut Value) {
    match v {
        Value::Object(map) => {
            if let Some(b) = map.get("bbox").and_then(bbox_of) {
                // On the original, the baseline of a page read sideways is not
                // a height any more.
                if page.turn().is_quarter() {
                    map.remove("baseline");
                }
                if let Some(baseline) = map.get("baseline").and_then(Value::as_f64) {
                    let (_, y) = page.to_source((b[0] + b[2]) / 2.0, baseline);
                    map.insert("baseline".into(), Value::from((y * 10.0).round() / 10.0));
                }
                map.insert("bbox".into(), Value::from(page.box_to_source(b).to_vec()));
            }
            map.values_mut().for_each(|c| restore_value(page, c));
        }
        Value::Array(items) => items.iter_mut().for_each(|c| restore_value(page, c)),
        _ => {}
    }
}

/// A `doc.v1` box `[l, t, r, b]`.
fn bbox_of(v: &Value) -> Option<[f64; 4]> {
    let a = v.as_array().filter(|a| a.len() == 4)?;
    let n: Vec<f64> = a.iter().filter_map(Value::as_f64).collect();
    <[f64; 4]>::try_from(n).ok()
}

/// One `RecognizeDocument` call over a grey raster, returning its `doc.v1`
/// JSON (always a single page) and the page it was rendered from, for the memory
/// of [`recall_words`] and the [`facts`]. With `second_reader` the lines our own
/// reader is unsure of are read by the other one.
fn recognize_raster(
    executor: &OcrExecutor,
    grey: &[u8],
    w: usize,
    h: usize,
    second_reader: bool,
) -> Result<(String, tesseract_ogar::DocPage, usize), IngestError> {
    match executor.execute(OcrRequest::RecognizeDocument {
        grey,
        width: w,
        height: h,
        with_dict: true,
        harvest_profile: None,
        binarize: binarize_mode_for(grey, w, h),
        ruled_tables: true,
        second_reader,
    }) {
        Ok(OcrResponse::DocumentOut {
            doc_json,
            page,
            unread_rows,
            ..
        }) => Ok((doc_json, page, unread_rows)),
        Ok(_) => unreachable!("RecognizeDocument always returns DocumentOut"),
        Err(e) => Err(IngestError::Recognize(e)),
    }
}

/// Recognize a PDF upload page by page into one combined `doc.v1` document.
///
/// Each page is handled by the best source it has:
/// - a page with a usable embedded image is recognized from its largest image
///   (a scan); the fact-extraction pass runs on that raster too;
/// - otherwise a page with a text layer takes that text, with no word
///   positions (see [`text_layer_page`]); the fact extractor skips these
///   pages because it needs recognized word boxes;
/// - otherwise the page is empty.
///
/// A page whose image uses an unsupported encoding (CCITT, JBIG2, an
/// unsupported colour space, ...) falls back to its text layer and is logged;
/// it never fails the upload. There is no rasterizer, so a page drawn only
/// with vector graphics and no text layer is empty.
///
/// # Errors
/// [`IngestError::Decode`] when the bytes are not a readable PDF,
/// [`IngestError::TooManyPages`] above [`MAX_PDF_PAGES`], and
/// [`IngestError::Recognize`] if the recognizer fails on a page image.
fn recognize_pdf(
    executor: &OcrExecutor,
    english: Option<English<'_>>,
    bytes: &[u8],
) -> Result<Recognized, IngestError> {
    let page_total = pdf_page_count(bytes)
        .map_err(|e| IngestError::Decode(format!("could not read the PDF: {e}")))?;
    if page_total == 0 {
        return Err(IngestError::Decode("the PDF has no pages".to_string()));
    }
    if page_total > MAX_PDF_PAGES {
        return Err(IngestError::TooManyPages {
            pages: page_total,
            max: MAX_PDF_PAGES,
        });
    }
    // One entry per page. A failure to read the text layer only removes the
    // fallback, it does not fail the upload.
    let texts = extract_text_layer(bytes).unwrap_or_else(|e| {
        eprintln!("tesseract-paperless-web: PDF text layer unreadable: {e}");
        Vec::new()
    });

    let mut pages: Vec<Value> = Vec::with_capacity(page_total);
    let mut first_ocr_doc: Option<Value> = None;
    let mut read: Vec<(usize, EnglishPage)> = Vec::new();
    let mut exact: Vec<&str> = Vec::new();
    for index in 0..page_total {
        let number = index + 1;
        let text = texts.get(index).and_then(|t| t.as_deref());
        let raster = match u32::try_from(number)
            .map_err(|_| "page number out of range".to_string())
            .and_then(|n| extract_page_image(bytes, n).map_err(|e| e.to_string()))
        {
            Ok(Some(img)) if img.w >= MIN_PAGE_IMAGE_DIM && img.h >= MIN_PAGE_IMAGE_DIM => {
                Some(img)
            }
            Ok(_) => None,
            Err(e) => {
                eprintln!(
                    "tesseract-paperless-web: PDF page {number}: image not usable ({e}); \
                     using the text layer"
                );
                None
            }
        };
        match raster {
            Some(img) => {
                let (doc_json, page_read) =
                    recognize_page(executor, english, &img.data, img.w, img.h)?;
                let mut doc: Value = serde_json::from_str(&doc_json).map_err(|e| {
                    IngestError::Task(format!("page {number}: recognizer output is not JSON: {e}"))
                })?;
                let mut page = doc
                    .get_mut("pages")
                    .and_then(|p| p.get_mut(0))
                    .map(Value::take)
                    .filter(Value::is_object)
                    .ok_or_else(|| {
                        IngestError::Task(format!("page {number}: recognizer output has no page"))
                    })?;
                page["page"] = Value::from(number);
                pages.push(page);
                first_ocr_doc.get_or_insert(doc);
                read.extend(page_read.map(|p| (number, p)));
            }
            None => {
                let media_box = u32::try_from(number)
                    .ok()
                    .and_then(|n| page_media_box_points(bytes, n));
                pages.push(text_layer_page(number, text, media_box));
                exact.extend(text);
            }
        }
    }

    let mut doc_json = combine_pages(first_ocr_doc, pages);
    let recalled_json =
        english.and_then(|e| recall_words(&mut read, &exact, e.words?, &mut doc_json));
    let (spo_json, triple_count) = facts(english, &read);
    Ok(Recognized {
        doc_json,
        spo_json,
        triple_count,
        recalled_json,
    })
}

/// A word-processing file the archive reads with WordCraft instead of
/// recognizing it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WordKind {
    /// Word 2007 and later (`.docx`).
    Docx,
    /// OpenDocument text (`.odt`).
    Odt,
    /// Rich Text Format (`.rtf`).
    Rtf,
}

impl WordKind {
    /// The MIME type stored for the original.
    #[must_use]
    pub fn mime(self) -> &'static str {
        match self {
            Self::Docx => "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            Self::Odt => "application/vnd.oasis.opendocument.text",
            Self::Rtf => "application/rtf",
        }
    }
}

/// Which word-processing format `bytes` are, if any. RTF is recognized by its
/// `{\rtf` signature. A zip package is a `.docx` when it holds
/// `word/document.xml` and an `.odt` when its stored `mimetype` entry names
/// OpenDocument text (both names appear uncompressed in the package); the file
/// name decides only between the two when neither name is found. Any other zip
/// (or anything else) is not a word-processing file.
#[must_use]
pub fn word_kind(bytes: &[u8], filename: Option<&str>) -> Option<WordKind> {
    let contains = |needle: &[u8]| bytes.windows(needle.len()).any(|w| w == needle);
    if bytes.starts_with(b"{\\rtf") {
        return Some(WordKind::Rtf);
    }
    if !bytes.starts_with(b"PK\x03\x04") {
        return None;
    }
    if contains(b"word/document.xml") {
        return Some(WordKind::Docx);
    }
    if contains(b"application/vnd.oasis.opendocument.text") {
        return Some(WordKind::Odt);
    }
    let ext = filename?.rsplit_once('.')?.1.to_ascii_lowercase();
    match ext.as_str() {
        "docx" => Some(WordKind::Docx),
        "odt" => Some(WordKind::Odt),
        _ => None,
    }
}

/// The plain text of a word-processing file, as WordCraft exports it: one line
/// per paragraph, list numbers included. The readers are written not to panic
/// on hostile input; a panic is still turned into a refusal, never a crashed
/// upload.
fn word_text(kind: WordKind, bytes: &[u8]) -> Result<String, IngestError> {
    let unreadable = |e: String| IngestError::Decode(format!("could not read the document: {e}"));
    std::panic::catch_unwind(|| {
        let doc = match kind {
            WordKind::Docx => wordcraft_docx::read(bytes).map_err(|e| unreadable(e.to_string()))?,
            WordKind::Odt | WordKind::Rtf => {
                let ext = if kind == WordKind::Odt { "odt" } else { "rtf" };
                match wordcraft_formats::import(ext, bytes) {
                    Some(Ok(d)) => d,
                    Some(Err(e)) => return Err(unreadable(e)),
                    None => return Err(unreadable("unknown format".into())),
                }
            }
        };
        let text = wordcraft_formats::txt::export(&doc);
        Ok(String::from_utf8_lossy(&text).replace("\r\n", "\n"))
    })
    .map_err(|_| unreadable("the reader stopped".into()))?
}

/// A word-processing file as one `doc.v1` page of its exact text (confidence
/// 100, no word positions), the shape a PDF text layer takes
/// ([`text_layer_page`]). The page is A4. No facts are extracted: the extractor
/// needs recognized word boxes, as for a PDF text layer.
fn read_word(kind: WordKind, bytes: &[u8]) -> Result<Recognized, IngestError> {
    const A4_POINTS: (f64, f64) = (595.0, 842.0);
    let text = word_text(kind, bytes)?;
    let page = text_layer_page(1, Some(&text), Some(A4_POINTS));
    Ok(Recognized {
        doc_json: combine_pages(None, vec![page]),
        spo_json: None,
        triple_count: 0,
        recalled_json: None,
    })
}

/// One `doc.v1` page for a PDF page that was not recognized from an image.
///
/// With `text`, the page holds one `text` region whose lines are the text's
/// non-blank lines and whose words are its whitespace-separated tokens
/// (confidence 100: the text is exact, not recognized). The text layer has no
/// positions, so the region, every line and every word carry the whole-page
/// box. Without `text` the page has no regions. The page is `media_box`
/// points at [`TEXT_PAGE_DPI`] (1x1 when unknown), and `number` is 1-based.
fn text_layer_page(number: usize, text: Option<&str>, media_box: Option<(f64, f64)>) -> Value {
    // Bound against a hostile /MediaBox; far above any real page at 300 dpi.
    const MAX_SIDE_PX: f64 = 100_000.0;
    let to_px = |points: f64| {
        (points * TEXT_PAGE_DPI / 72.0)
            .round()
            .clamp(1.0, MAX_SIDE_PX) as u32
    };
    let (width, height) = media_box.map_or((1, 1), |(w, h)| (to_px(w), to_px(h)));
    let bbox = [0, 0, width, height];

    let token_lines: Vec<Vec<&str>> = text
        .unwrap_or("")
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>())
        .filter(|tokens| !tokens.is_empty())
        .collect();
    let lines: Vec<Value> = token_lines
        .iter()
        .map(|tokens| {
            let words: Vec<Value> = tokens
                .iter()
                .enumerate()
                .map(|(i, token)| {
                    serde_json::json!({
                        "text": token,
                        "bbox": bbox,
                        "conf": 100.0,
                        "leading_space": i > 0,
                    })
                })
                .collect();
            serde_json::json!({ "bbox": bbox, "words": words })
        })
        .collect();
    // The same shape `render_doc` emits: every non-empty line, then "\n".
    let plain_text: String = token_lines
        .iter()
        .map(|tokens| format!("{}\n", tokens.join(" ")))
        .collect();
    let (regions, quality) = if lines.is_empty() {
        (
            Vec::new(),
            serde_json::json!({ "mean_conf": null, "low_confidence": false }),
        )
    } else {
        (
            vec![serde_json::json!({ "type": "text", "bbox": bbox, "lines": lines })],
            serde_json::json!({ "mean_conf": 100.0, "low_confidence": false }),
        )
    };
    serde_json::json!({
        "page": number,
        "width": width,
        "height": height,
        "quality": quality,
        "plain_text": plain_text,
        "regions": regions,
        "fields": [],
    })
}

/// Joins per-page `doc.v1` page objects, in order, into one document.
///
/// Top-level keys other than `pages` come from `first_doc` (the first
/// recognized page's own document), so the schema marker and any additive
/// keys survive. Without one, only the schema marker is written.
fn combine_pages(first_doc: Option<Value>, pages: Vec<Value>) -> String {
    let mut doc = match first_doc {
        Some(Value::Object(map)) => Value::Object(map),
        _ => serde_json::json!({ "schema": "tesseract-rs/doc.v1" }),
    };
    doc["pages"] = Value::Array(pages);
    doc.to_string()
}

/// Whether the document is in `collection` and `scope` covers its current
/// customer. A failed read answers no: an upload is refused rather than let
/// through unchecked. A document of another collection is never visible, not
/// even to [`Scope::All`]: scopes are per collection.
async fn may_see(state: &AppState, scope: &Scope, collection: Collection, hex: &str) -> bool {
    match state.store.meta().collection_of(hex).await {
        Ok(c) if c == collection => {}
        _ => return false,
    }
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

/// Run the "document added" workflows on a freshly archived document: every
/// enabled workflow whose filters hold applies its actions, in run order.
/// Assignments are written with `source = rule`. A failure is logged and never
/// fails the upload.
async fn run_workflows(state: &AppState, hash_hex: &str, filename: Option<&str>, text: &str) {
    use tesseract_paperless::archive_meta::{workflow_actions, Source, WorkflowAction};
    let meta = state.store.meta();
    let workflows = match meta.workflows().await {
        Ok(w) => w,
        Err(e) => {
            eprintln!("tesseract-paperless-web: workflows skipped for {hash_hex}: {e}");
            return;
        }
    };
    let now = now_unix_ms();
    for action in workflow_actions(&workflows, filename, text) {
        let result = match action {
            WorkflowAction::Assign(kind, id) => meta
                .assign(hash_hex, kind, id, Source::Rule, now)
                .await
                .map_err(|e| e.to_string()),
            WorkflowAction::Remove(kind, id) => meta
                .unassign(hash_hex, kind, id)
                .await
                .map_err(|e| e.to_string()),
        };
        if let Err(e) = result {
            eprintln!(
                "tesseract-paperless-web: workflow action {} failed on {hash_hex}: {e}",
                action.encode()
            );
        }
    }
}

/// Serialize the reasoning layer's per-sentence output to the JSON shape
/// stored in [`tesseract_paperless::store::DocumentRow::spo_json`]: an array
/// of `{text, resolved, tokens, f, c, triples: [{subject, predicate, object,
/// w}]}` objects, one per assembled sentence (including
/// sentences with zero triples — a low/zero-coverage sentence is still
/// reported, matching `SentenceReasoner::analyze`'s own
/// never-drop-a-sentence guarantee). Neither `SentenceBelief` nor its
/// fields derive `serde::Serialize` (they live in `tesseract-ogar`, which
/// has no reason to carry a serde dependency for this crate's own storage
/// shape), so this hand-builds the `Value` rather than adding derives
/// upstream.
///
/// `f`/`c` are the 0..=255 frequency and confidence bytes of the sentence's
/// `CausalEdge64`, and `w` is each triple's W slot. Rows written before this
/// shape carry a float `coverage` and `truth: {frequency, confidence}`
/// instead; the only reader, `routes::parse_spo_triples`, reads `text` and
/// `triples` alone, so both shapes render.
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
                        "w": t.edge.w_slot(),
                    })
                })
                .collect();
            serde_json::json!({
                "text": b.sentence.text,
                "resolved": b.resolved,
                "tokens": b.tokens,
                "f": b.edge.frequency_u8(),
                "c": b.edge.confidence_u8(),
                "triples": triples,
            })
        })
        .collect();
    // `Vec<Value>` -> JSON text never fails (every value here is already a
    // valid `Value`, and none of them is a float), so a malformed-serialization branch
    // would be dead code -- collapse it to the empty array rather than
    // carry an unreachable `Result`.
    serde_json::to_string(&sentences).unwrap_or_else(|_| "[]".to_string())
}

/// Aggregate the per-page `quality` objects of the RAW `doc.v1` JSON into
/// `(mean_confidence, low_confidence)`.
///
/// `ogar_from_docv1::from_doc_v1`'s conversion into [`DocIr`] drops the
/// quality object entirely — the IR carries no confidence field at all — so
/// this crate's own archive columns for it can only come from the source
/// JSON, read directly rather than through the typed IR.
///
/// An image upload's document has exactly one page
/// (`tesseract_ocr::structured::render_doc` always emits `"page":1`); a PDF
/// upload's combined document has one per PDF page. The mean is the plain
/// mean of the pages' `mean_conf` values, skipping pages without a numeric
/// one, and the result is low-confidence when any page is. Malformed JSON or
/// no usable quality object degrades to `(0, false)` rather than failing the
/// whole ingest over a display-only signal.
fn quality_from_doc_json(doc_json: &str) -> (u32, bool) {
    let v: Value = match serde_json::from_str(doc_json) {
        Ok(v) => v,
        Err(_) => return (0, false),
    };
    let Some(pages) = v["pages"].as_array() else {
        return (0, false);
    };
    let mut sum = 0.0_f64;
    let mut counted = 0_u32;
    let mut low = false;
    for page in pages {
        let quality = &page["quality"];
        if let Some(mean) = quality["mean_conf"].as_f64() {
            sum += mean;
            counted += 1;
        }
        low |= quality["low_confidence"].as_bool().unwrap_or(false);
    }
    let mean = if counted == 0 {
        0
    } else {
        (sum / f64::from(counted)).round().clamp(0.0, 100.0) as u32
    };
    (mean, low)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use tesseract_ogar::correction::Lexicon;
    use tesseract_ogar::word_class::WordClasses;

    /// The share of a page's ink under the word boxes of its `doc.v1` JSON.
    fn ink_under_words(json: &str, grey: &[u8], w: usize, h: usize) -> f64 {
        let doc: Value = serde_json::from_str(json).expect("JSON");
        let mut covered = vec![false; w * h];
        let mut words = 0;
        for region in doc["pages"][0]["regions"].as_array().expect("regions") {
            for line in region["lines"].as_array().into_iter().flatten() {
                for word in line["words"].as_array().into_iter().flatten() {
                    let [l, t, r, b] = bbox_of(&word["bbox"]).expect("bbox").map(|v| v as usize);
                    words += 1;
                    for y in t..b.min(h) {
                        covered[y * w + l.min(w)..y * w + r.min(w)].fill(true);
                    }
                }
            }
        }
        assert!(words > 30, "the page must be read ({words} words)");
        let ink: Vec<usize> = (0..w * h).filter(|&i| grey[i] < 100).collect();
        ink.iter().filter(|&&i| covered[i]).count() as f64 / ink.len() as f64
    }

    fn english(words: &[&str]) -> EnglishWords {
        EnglishWords {
            list: Lexicon::from_words(words.iter().map(|w| (w.to_string(), 100))),
            classes: WordClasses::from_counts([("the", "a", 9.0), ("ran", "v", 9.0)]),
        }
    }

    fn english_page(words: &[(&str, f32)], in_fold: &[usize]) -> EnglishPage {
        let bbox = |i: usize| (10 * i as i32, 0, 10 * i as i32 + 8, 20);
        let word = |(i, &(text, conf)): (usize, &(&str, f32))| tesseract_ogar::DocWord {
            text: text.to_string(),
            bbox: bbox(i),
            conf,
            leading_space: i > 0,
            numeric_norm: None,
        };
        EnglishPage {
            words: tesseract_ogar::DocPage {
                width: 1000,
                height: 100,
                lines: vec![tesseract_ogar::DocLine {
                    bbox: (0, 0, 1000, 20),
                    words: words.iter().enumerate().map(word).collect(),
                    metrics: None,
                }],
            },
            // The original raster lies 100 px further right.
            in_fold: in_fold
                .iter()
                .map(|&i| {
                    let (l, t, r, b) = bbox(i);
                    (bbox(i), [l + 100, t, r + 100, b].map(|v| v as u32))
                })
                .collect(),
            in_dictionary: HashSet::new(),
        }
    }

    /// What one page taught helps another page of the same document, and only
    /// words in the fold are questioned.
    #[test]
    fn half_legible_words_are_suggested_from_the_whole_document() {
        let mut doc = "{}".to_string();
        let words = english(&["the", "ran"]);
        let readable = english_page(
            &[
                ("the", 99.0),
                ("Rabbit", 99.0),
                ("ran", 99.0),
                ("the", 99.0),
                ("Rabbit", 99.0),
            ],
            &[],
        );
        let damaged = |fold: &[usize]| {
            english_page(&[("the", 99.0), ("rabbil,", 88.0), ("rabbil", 88.0)], fold)
        };
        let said = recall_words(
            &mut [(1, readable), (2, damaged(&[1]))],
            &[],
            &words,
            &mut doc,
        );
        let said: Value = serde_json::from_str(&said.expect("a suggestion")).expect("JSON");
        assert_eq!(said.as_array().map(Vec::len), Some(1), "{said}");
        assert_eq!(said[0]["page"], 2);
        assert_eq!(said[0]["read"], "rabbil,");
        assert_eq!(said[0]["suggestion"], "rabbit,");
        assert_eq!(said[0]["seen_in_text"], 2);
        assert_eq!(said[0]["line"], "the rabbil, rabbil");
        assert_eq!(
            recall_words(&mut [(1, damaged(&[]))], &[], &words, &mut doc),
            None,
            "no fold"
        );

        // The model's dictionary holds what was read: two letters off is not
        // enough to doubt it.
        let taught = || english_page(&[("Rabbit", 99.0), ("Rabbit", 99.0)], &[]);
        let mut held = english_page(&[("the", 99.0), ("rabbll,", 88.0)], &[1]);
        held.in_dictionary = held.in_fold.keys().copied().collect();
        assert_eq!(
            recall_words(&mut [(1, taught()), (2, held)], &[], &words, &mut doc),
            None
        );
        let not_held = recall_words(
            &mut [(1, taught()), (2, damaged(&[1]))],
            &[],
            &words,
            &mut doc,
        );
        assert!(not_held.is_some());

        // A page that came as text teaches too, and counts as this document.
        let nothing = recall_words(&mut [(2, damaged(&[1]))], &[], &words, &mut doc);
        assert_eq!(nothing, None);
        let exact = ["The Rabbit ran.", "A rabbit!"];
        let taught = recall_words(&mut [(2, damaged(&[1]))], &exact, &words, &mut doc);
        let taught: Value = serde_json::from_str(&taught.expect("a suggestion")).expect("JSON");
        assert_eq!(taught[0]["suggestion"], "rabbit,");
        assert_eq!(taught[0]["seen_in_text"], 2);
    }

    /// Strong evidence corrects the stored text, at the word's own place on the
    /// original; weak evidence, or no such single word there, leaves it alone.
    #[test]
    fn a_word_the_text_keeps_putting_there_is_corrected_in_the_stored_text() {
        let words = english(&["the"]);
        let run = |told: &str, stored: &str| {
            let told = [told; 6];
            let page = english_page(&[("White", 99.0), ("Rabbil,", 88.0)], &[1]);
            let mut doc = stored.to_string();
            let mut pages = [(1, page)];
            let said = recall_words(&mut pages, &told, &words, &mut doc).expect("a word");
            let said: Value = serde_json::from_str(&said).expect("JSON");
            assert_eq!(said[0]["read"], "Rabbil,", "what was read stays on record");
            let applied = said[0]["applied"] == true;
            // The facts are read from these words.
            let kept = if applied { "Rabbit," } else { "Rabbil," };
            assert_eq!(pages[0].1.words.lines[0].words[1].text, kept);
            (applied, doc)
        };
        let doc = |second: &str| {
            let word = |text: &str, l: i32| serde_json::json!({"text": text, "bbox": [l, 0, l + 8, 20], "conf": 88.0});
            // The same misreading elsewhere on the page must not be touched.
            let lines = serde_json::json!([
                {"words": [word("White", 100), word("Rabbil,", 110)]},
                {"words": [word("Rabbil,", 300), word(second, 112)]},
            ]);
            serde_json::json!({"pages": [{"regions": [{"lines": lines}]}]}).to_string()
        };
        let often = "the White Rabbit ran.";
        let (applied, got) = run(often, &doc("end"));
        assert!(applied);
        let got: Value = serde_json::from_str(&got).expect("JSON");
        let lines = &got["pages"][0]["regions"][0]["lines"];
        assert_eq!(lines[0]["words"][1]["text"], "Rabbit,");
        assert_eq!(lines[1]["words"][0]["text"], "Rabbil,");
        // Known to the document, but never seen there: a suggestion only.
        assert_eq!(run("a Rabbit.", &doc("end")), (false, doc("end")));
        // Two words there say the same, or none does: nothing to be sure of.
        assert_eq!(run(often, &doc("Rabbil,")), (false, doc("Rabbil,")));
        assert_eq!(run(often, "{}"), (false, "{}".to_string()));
    }

    /// A tilted scan is read straightened, but its stored boxes lie on the
    /// tilted original: the archive PDF lays the text over that image. The
    /// straight page gives the share word boxes cover at best.
    #[test]
    fn a_tilted_scan_keeps_its_boxes_on_the_original_image() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus");
        let model = |n: &str| root.join(format!("model/eng.{n}"));
        let executor = OcrExecutor::from_data_paths(
            &model("lstm"),
            &model("lstm-unicharset"),
            &model("lstm-recoder"),
            None,
            None,
            None,
        )
        .expect("the committed model loads");
        let page = |name: &str| {
            let bytes = std::fs::read(root.join(name)).expect("fixture");
            tesseract_ogar::parse_pgm(&bytes).expect("PGM")
        };
        let (grey, w, h) = page("pages/page_01.pgm");
        let (json, ..) = recognize_raster(&executor, &grey, w, h, false).expect("recognized");
        let straight = ink_under_words(&json, &grey, w, h);

        // 2.5 degrees goes through deskew; at 5 degrees leptonica's confidence
        // gate declines and the trapezoid step corrects the page.
        for (name, deskewed) in [("skew_m025", true), ("skew_p050", false)] {
            let (grey, w, h) = page(&format!("quality/{name}.pgm"));
            let s = straighten_turned(&grey, w, h, Turn::None).expect("tilted");
            assert_eq!(
                (s.deskewed(), s.rectified()),
                (deskewed, !deskewed),
                "{name}"
            );

            let (json, _) = recognize_page(&executor, None, &grey, w, h).expect("recognized");
            let doc: Value = serde_json::from_str(&json).expect("JSON");
            assert_eq!(doc["pages"][0]["width"], w);
            assert_eq!(doc["pages"][0]["height"], h);
            let mapped = ink_under_words(&json, &grey, w, h);

            let (raw, ..) =
                recognize_raster(&executor, &s.grey, s.w, s.h, false).expect("recognized");
            let unmapped = ink_under_words(&raw, &grey, w, h);
            eprintln!("{name}: straight {straight:.3} mapped {mapped:.3} unmapped {unmapped:.3}");
            assert!(
                mapped > straight - 0.03,
                "{name}: {mapped:.3} of the ink, straight {straight:.3}"
            );
            // Anti-vacuity: without the mapping the boxes miss the ink.
            assert!(
                unmapped < mapped - 0.1,
                "{name}: unmapped boxes cover {unmapped:.3}"
            );
        }
    }

    /// The English model with its dictionaries, as the archive loads it.
    fn english_executor() -> OcrExecutor {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/model");
        let model = |n: &str| root.join(format!("eng.{n}"));
        let (net, chars, codes) = (
            model("lstm"),
            model("lstm-unicharset"),
            model("lstm-recoder"),
        );
        OcrExecutor::from_data_paths(
            &net,
            &chars,
            &codes,
            Some(&model("lstm-word-dawg")),
            Some(&model("lstm-punc-dawg")),
            Some(&model("lstm-number-dawg")),
        )
        .expect("model")
    }

    /// A blurred cell of the resolution grid that our own reader gets wrong is
    /// read by the second one, and a clean page is not touched by it.
    /// Disable: drop the `has_second_reader` branch in `recognize_page`.
    #[test]
    fn a_blurred_page_goes_to_the_second_reader() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus");
        let page = |name: &str| {
            let bytes = std::fs::read(root.join(name)).expect("fixture");
            tesseract_ogar::parse_pgm(&bytes).expect("PGM")
        };
        let (grid, w, _) = page("quality/resgrid.pgm");
        // The cell in the sixth column of the lower row, as wide as its text.
        let (x, y, cw, ch) = (2029, 191, 353, 111);
        let cell: Vec<u8> = (y..y + ch)
            .flat_map(|y| &grid[y * w + x..y * w + x + cw])
            .copied()
            .collect();
        let clean = page("pages/page_02.pgm");
        let read = |executor: &OcrExecutor, (grey, w, h): (&[u8], usize, usize)| {
            let (json, _) = recognize_page(executor, None, grey, w, h).expect("recognized");
            let doc: Value = serde_json::from_str(&json).expect("JSON");
            doc["pages"][0]["plain_text"]
                .as_str()
                .expect("text")
                .to_string()
        };
        let second = tesseract_ogar::SecondReader::from_dir(&root.join("model")).expect("model");
        let alone = english_executor();
        let both = english_executor().with_second_reader(second.into());
        let (before, after) = (read(&alone, (&cell, cw, ch)), read(&both, (&cell, cw, ch)));
        let second_line = "printed pages into machine";
        assert!(!before.contains(second_line), "{before}");
        assert!(after.contains(second_line), "{after}");
        let clean = (clean.0.as_slice(), clean.1, clean.2);
        assert_eq!(read(&both, clean), read(&alone, clean));
    }

    /// Whoever changes what a page is read as raises [`READER_VERSION`], or
    /// archives never learn that their texts are out of date. The pages: a
    /// large initial, a clean text and a table. Disable:
    /// change any of the texts, for instance by not reading the initial.
    #[test]
    fn a_changed_reading_gets_a_new_version() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus");
        let second = tesseract_ogar::SecondReader::from_dir(&root.join("model")).expect("model");
        let executor = english_executor().with_second_reader(second.into());
        let mut texts = String::new();
        for name in [
            "quality/initial.pgm",
            "pages/page_02.pgm",
            "lab/lab_table_ruled.pgm",
        ] {
            let bytes = std::fs::read(root.join(name)).expect("fixture");
            let (grey, w, h) = tesseract_ogar::parse_pgm(&bytes).expect("PGM");
            let (json, _) = recognize_page(&executor, None, &grey, w, h).expect("recognized");
            let doc: Value = serde_json::from_str(&json).expect("JSON");
            texts += doc["pages"][0]["plain_text"].as_str().expect("text");
            texts.push('\n');
        }
        let digest = format!("{:?}", ContentSha256::of(texts.as_bytes()));
        assert_eq!(
            (READER_VERSION, &digest[..16]),
            (1, "fcb6863a4b6bb795"),
            "the reading changed: raise READER_VERSION and note the new digest\n{texts}"
        );
    }

    /// A row in which our own reader finds no word is missing from the page, so
    /// its words cannot show it: it is counted, and one makes the surest page
    /// doubtful. Disable: drop the `unread` count in `read_rows_on`, or
    /// `unread > 0` in `is_unsure`.
    #[test]
    fn an_unread_row_makes_a_sure_page_doubtful() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus");
        let executor = english_executor();
        let read = |name: &str| {
            let bytes = std::fs::read(root.join(name)).expect("fixture");
            let (grey, w, h) = tesseract_ogar::parse_pgm(&bytes).expect("PGM");
            let read = recognize_raster(&executor, &grey, w, h, false);
            let (_, words, unread) = read.expect("recognized");
            (words, unread)
        };
        assert_eq!(read("quality/unreadable_row.pgm").1, 1);
        let (sure, unread) = read("pages/page_02.pgm");
        assert_eq!(unread, 0);
        assert!(!is_unsure(&sure, 0));
        assert!(is_unsure(&sure, 1));
    }

    /// A page lying on its side or upside down reads like the upright one, and
    /// its boxes lie on the page as it was sent.
    /// Disable: skip the `may_be_turned` branch in `recognize_page`, or drop
    /// `self.turn.to_source` in `Straightened::to_source`.
    #[test]
    fn a_turned_page_is_read_the_right_way_up() {
        let executor = english_executor();
        let page =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/pages/page_01.pgm");
        let bytes = std::fs::read(page).expect("fixture");
        let (grey, w, h) = tesseract_ogar::parse_pgm(&bytes).expect("PGM");
        let read = |grey: &[u8], w, h| {
            let (json, _) = recognize_page(&executor, None, grey, w, h).expect("recognized");
            let doc: Value = serde_json::from_str(&json).expect("JSON");
            let page = &doc["pages"][0];
            assert_eq!((&page["width"], &page["height"]), (&w.into(), &h.into()));
            let text = page["plain_text"].as_str().expect("text").to_string();
            (text, ink_under_words(&json, grey, w, h))
        };
        let (upright, covered) = read(&grey, w, h);
        assert!(upright.contains("The old clock"));
        for turn in Turn::OTHERS {
            let (turned, tw, th) = turn.apply(&grey, w, h);
            let (text, ink) = read(&turned, tw, th);
            assert_eq!(text, upright, "{turn:?}");
            assert!(ink > covered - 0.03, "{turn:?}: {ink} of {covered}");
        }
    }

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

    /// A combined PDF document averages the pages that report a confidence
    /// and is low when any page is. The page without a number (a blank page)
    /// must not drag the mean down.
    #[test]
    fn quality_aggregates_over_all_pages() {
        let json = r#"{"pages":[
            {"quality":{"mean_conf":90.0,"low_confidence":false}},
            {"quality":{"mean_conf":null,"low_confidence":false}},
            {"quality":{"mean_conf":60.0,"low_confidence":true}}
        ]}"#;
        assert_eq!(quality_from_doc_json(json), (75, true));

        let clean = r#"{"pages":[
            {"quality":{"mean_conf":100.0,"low_confidence":false}},
            {"quality":{"mean_conf":80.0,"low_confidence":false}}
        ]}"#;
        assert_eq!(quality_from_doc_json(clean), (90, false));
    }

    /// The page shape `ogar_from_docv1` accepts, with the text split into
    /// lines and words and the page sized from its media box at 300 dpi.
    #[test]
    fn text_layer_page_round_trips_through_from_doc_v1() {
        let page = text_layer_page(
            2,
            Some("Hello archive\n\n  invoice 42 \n"),
            Some((72.0, 144.0)),
        );
        assert_eq!(page["width"], 300);
        assert_eq!(page["height"], 600);
        assert_eq!(page["page"], 2);
        assert_eq!(page["plain_text"], "Hello archive\ninvoice 42\n");
        let lines = page["regions"][0]["lines"].as_array().expect("lines");
        assert_eq!(lines.len(), 2, "the blank line is skipped");
        assert_eq!(lines[1]["words"][1]["text"], "42");
        assert_eq!(lines[1]["words"][0]["leading_space"], false);
        assert_eq!(lines[1]["words"][1]["leading_space"], true);

        let combined = combine_pages(None, vec![page]);
        let ir = ogar_from_docv1::from_doc_v1(&combined, [0u8; 32], "application/pdf")
            .expect("from_doc_v1 accepts the page");
        assert_eq!(ir.pages.len(), 1);
        let text = tesseract_paperless::render::plain_text(&ir);
        assert!(text.contains("invoice 42"), "{text:?}");
    }

    /// No text and no media box: an empty page that still converts.
    #[test]
    fn empty_text_layer_page_has_no_regions_and_converts() {
        let page = text_layer_page(1, None, None);
        assert_eq!(page["width"], 1);
        assert_eq!(page["height"], 1);
        assert!(page["regions"].as_array().expect("regions").is_empty());
        assert!(page["quality"]["mean_conf"].is_null());
        let combined = combine_pages(None, vec![page]);
        let ir = ogar_from_docv1::from_doc_v1(&combined, [0u8; 32], "application/pdf")
            .expect("converts");
        assert_eq!(ir.pages.len(), 1);
    }

    /// Pages keep their order, and top-level keys of the first document
    /// other than `pages` are kept.
    #[test]
    fn combine_pages_keeps_order_and_top_level_keys() {
        let first = serde_json::json!({"schema": "tesseract-rs/doc.v1", "extra": 1, "pages": [{"page": 1}]});
        let out = combine_pages(
            Some(first),
            vec![
                serde_json::json!({"page": 1}),
                serde_json::json!({"page": 2}),
            ],
        );
        let v: Value = serde_json::from_str(&out).expect("json");
        assert_eq!(v["schema"], "tesseract-rs/doc.v1");
        assert_eq!(v["extra"], 1);
        assert_eq!(v["pages"].as_array().expect("pages").len(), 2);
        assert_eq!(v["pages"][1]["page"], 2);
    }

    #[test]
    fn pdf_is_recognized_by_its_signature_only() {
        assert!(is_pdf(b"%PDF-1.7\n..."));
        assert!(!is_pdf(b" %PDF-1.7"));
        assert!(!is_pdf(b"\x89PNG"));
        assert!(!is_pdf(b""));
    }

    use tesseract_ogar::reasoning::{CausalEdge64, ResolvedTriple};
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
            resolved: 4,
            tokens: 5,
            edge: truth_edge(229, 191),
        }
    }

    fn truth_edge(f: u8, c: u8) -> CausalEdge64 {
        let mut e = CausalEdge64(0);
        e.set_frequency_u8(f);
        e.set_confidence_u8(c);
        e
    }

    fn triple(s: &str, p: &str, o: Option<&str>, w: u8) -> ResolvedTriple {
        ResolvedTriple {
            subject: s.to_string(),
            predicate: p.to_string(),
            object: o.map(str::to_string),
            edge: truth_edge(229, 191).with_w_slot(w),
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
            vec![
                triple("dog", "see", Some("cat"), 0),
                triple("cat", "see", Some("dog"), 1),
            ],
        );
        let json = spo_beliefs_to_json(std::slice::from_ref(&belief));
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("valid JSON");
        assert_eq!(parsed.as_array().expect("array").len(), 1);
        let s0 = &parsed[0];
        assert_eq!(s0["text"], "The dog sees the cat.");
        assert_eq!(s0["resolved"], 4);
        assert_eq!(s0["tokens"], 5);
        assert_eq!(s0["f"], 229);
        assert_eq!(s0["c"], 191);
        let triples = s0["triples"].as_array().expect("triples array");
        assert_eq!(triples.len(), 2);
        assert_eq!(triples[0]["w"], 0);
        assert_eq!(triples[1]["w"], 1);
        assert_eq!(triples[0]["subject"], "dog");
        assert_eq!(triples[0]["predicate"], "see");
        assert_eq!(triples[0]["object"], "cat");
    }

    /// An intransitive triple's `object: None` must survive as JSON `null`,
    /// not be silently dropped or coerced to an empty string — the
    /// distinction a reader needs to tell "no object" from "empty object".
    #[test]
    fn spo_beliefs_to_json_preserves_a_null_object() {
        let belief = sample_belief("The dog barks.", vec![triple("dog", "bark", None, 0)]);
        let json = spo_beliefs_to_json(std::slice::from_ref(&belief));
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("valid JSON");
        assert!(parsed[0]["triples"][0]["object"].is_null());
    }

    /// A sentence with zero triples (the reasoning layer's own
    /// never-drop-a-sentence guarantee) must still appear in the array —
    /// an implementation that filtered empty-triple sentences out would
    /// silently lose the sentence's own text, token counts and truth bytes from the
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

    /// A Word file of the given plain text, written by WordCraft itself.
    pub(crate) fn docx_of(text: &str) -> Vec<u8> {
        let doc = wordcraft_formats::txt::import(text.as_bytes());
        wordcraft_docx::write(&doc).expect("write docx")
    }

    fn export_as(ext: &str, text: &str) -> Vec<u8> {
        let doc = wordcraft_formats::txt::import(text.as_bytes());
        wordcraft_formats::export(ext, &doc)
            .expect("known format")
            .expect("export")
    }

    /// Each word-processing format is recognized from its bytes; a zip that is
    /// neither, an image and plain text are not.
    /// Disable: drop the `word/document.xml` check, or accept any zip.
    #[test]
    fn word_files_are_recognized_from_their_bytes() {
        assert_eq!(word_kind(&docx_of("Hallo"), None), Some(WordKind::Docx));
        assert_eq!(
            word_kind(&export_as("odt", "Hallo"), None),
            Some(WordKind::Odt)
        );
        assert_eq!(
            word_kind(&export_as("rtf", "Hallo"), None),
            Some(WordKind::Rtf)
        );
        let other_zip = b"PK\x03\x04\x14\x00\x00\x00\x00\x00readme.txt hello";
        assert_eq!(word_kind(other_zip, Some("notes.zip")), None);
        assert_eq!(
            word_kind(other_zip, Some("contract.docx")),
            Some(WordKind::Docx),
            "the name decides only when the package names neither format"
        );
        assert_eq!(word_kind(b"\x89PNG\r\n\x1a\n", Some("a.docx")), None);
        assert_eq!(word_kind(b"plain text", None), None);
    }

    /// T-A2: a Word file's text becomes the page's text, every paragraph a
    /// line; an empty document is a page with no text, not a refusal; bytes
    /// that only claim to be a document are refused as unreadable.
    /// Disable: return an empty string from `word_text`.
    #[test]
    fn a_word_file_reads_as_its_exact_text() {
        let r = read_word(
            WordKind::Docx,
            &docx_of("Wartungsvertrag Musterkunde\nLaufzeit zwei Jahre"),
        )
        .expect("read");
        let v: Value = serde_json::from_str(&r.doc_json).expect("json");
        assert_eq!(
            v["pages"][0]["plain_text"],
            "Wartungsvertrag Musterkunde\nLaufzeit zwei Jahre\n"
        );
        assert!(r.spo_json.is_none());
        let ir = ogar_from_docv1::from_doc_v1(&r.doc_json, [0u8; 32], WordKind::Docx.mime())
            .expect("converts");
        assert!(tesseract_paperless::render::plain_text(&ir).contains("Laufzeit"));

        let odt = read_word(WordKind::Odt, &export_as("odt", "Anleitung Drucker")).expect("odt");
        assert!(odt.doc_json.contains("Drucker"), "{}", odt.doc_json);

        let empty = read_word(WordKind::Docx, &docx_of("")).expect("empty");
        let v: Value = serde_json::from_str(&empty.doc_json).expect("json");
        assert!(v["pages"][0]["regions"]
            .as_array()
            .is_none_or(Vec::is_empty));

        let broken = b"PK\x03\x04 word/document.xml but not a package";
        assert!(matches!(
            read_word(WordKind::Docx, broken),
            Err(IngestError::Decode(_))
        ));
    }
}
