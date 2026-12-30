//! Shared, read-only-ish application state: the loaded recognizer, the
//! archive connection, and the full-text search index.

use std::path::Path;
use std::sync::Arc;

use tesseract_ogar::correction::Lexicon;
use tesseract_ogar::reasoning::SentenceReasoner;
use tesseract_ogar::word_class::WordClasses;
use tesseract_ogar::{OcrExecutor, SecondReader};
use tesseract_paperless::auto_match::AutoMatchParams;
use tesseract_paperless::auto_model::{index_tokenizer, AutoModel, MineInputs};
use tesseract_paperless::auto_rows::VocabParams;
use tesseract_paperless::blobs::BlobStore;

use crate::replica::Replica;
use tesseract_paperless::kv::ContentSha256;
use tesseract_paperless::search::SearchIndex;
use tesseract_paperless::store::LanceStore;
use tokio::sync::Semaphore;

/// What the last replication pass found.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReplicaStatus {
    /// When the last pass ended, milliseconds since the Unix epoch.
    pub checked_at_unix_ms: Option<i64>,
    /// Documents still without a copy in S3 after that pass.
    pub backlog: Option<usize>,
    /// Why the last pass failed, if it did.
    pub error: Option<String>,
}

/// How many S3 copies run at once in the background.
pub const REPLICA_PERMITS: usize = 4;

/// How many locks [`AppState::hash_lock`] spreads hashes over.
pub const HASH_LOCK_STRIPES: usize = 64;

/// COCA as a word list and as parts of speech.
pub struct EnglishWords {
    /// The words and how common they are.
    pub list: Lexicon,
    /// What each can be: noun, verb, ...
    pub classes: WordClasses,
}

impl EnglishWords {
    fn load(dir: &Path) -> Result<Self, String> {
        Ok(Self {
            list: Lexicon::from_deepnsm_vocab_dir(dir)?,
            classes: WordClasses::from_deepnsm_vocab_dir(dir).map_err(|e| e.to_string())?,
        })
    }
}

/// The archive's tissue, loaded once at startup and shared.
pub struct AppState {
    /// The pure-Rust recognizer for English (`eng`), dict-optional.
    pub executor: OcrExecutor,
    /// The German recognizer (`deu`), the default document language. `None`
    /// when the `deu.lstm*` files are not in the model directory; German
    /// uploads then fall back to `eng` ([`Self::executor_for`]).
    pub executor_deu: Option<OcrExecutor>,
    /// The document archive.
    pub store: LanceStore,
    /// The full-text search index (BM25 + snippets) over the archive's
    /// text. A SEPARATE persistent store from `store` (see `search.rs`'s
    /// module doc for why): both are kept in sync by `ingest.rs`/`routes.rs`
    /// calling `search.index_document`/`search.delete_document` alongside
    /// every `store.put`/`store.delete`.
    pub search: SearchIndex,
    /// The uploaded originals, keyed by their SHA-256 (`blobs.rs`). Written
    /// before the document row (S-5), so a row never points at a missing file
    /// unless the row predates this store.
    pub blobs: Arc<BlobStore>,
    /// The S3 copy (`replica.rs`), when `PAPERLESS_S3_*` is configured.
    pub replica: Option<Arc<Replica>>,
    /// The Graph drive of the cold tier (`cold.rs`), when `PAPERLESS_GRAPH_*`
    /// is configured. Set after loading, like the policy.
    pub cold_graph: Option<crate::cold::GraphCold>,
    /// What the last Graph pass found, for the dashboard.
    pub cold_status: std::sync::Mutex<crate::cold::ColdStatus>,
    /// Held during a Graph pass, so two never upload the same document.
    pub cold_pass: tokio::sync::Mutex<()>,
    /// What the last replication pass found, for the dashboard.
    pub replica_status: std::sync::Mutex<ReplicaStatus>,
    /// Bounds how many S3 copies run at once in the background.
    replica_permits: Arc<Semaphore>,
    /// Serializes the original and row writes of an upload with the row and
    /// original deletes of a delete, for the same hash (see [`Self::hash_lock`]).
    hash_locks: Box<[Arc<tokio::sync::Mutex<()>>]>,
    /// Sentence assembly + deepnsm SPO/`CausalEdge64` extraction
    /// (`tesseract_ogar::{sentences,reasoning}`) — `None` when the deepnsm
    /// `word_frequency/` vocabulary is not present at `DEEPNSM_VOCAB_DIR`
    /// (or its build-time fallback), the SAME graceful-degrade shape
    /// `tesseract-ogar/examples/ocr_demo.rs`'s own step 6 already uses:
    /// absence means `ingest.rs` skips extraction and archives the document
    /// with `spo_json: None`, never a startup failure. This is a
    /// post-processing layer over an already-recognized page, not a 15th
    /// `OcrExecutor` capability — see `reasoning.rs`'s module docs for the
    /// AS-IS BOUNDARY this sits on.
    pub reasoner: Option<SentenceReasoner>,
    /// The same vocabulary as a word list, for recalling words a book's fold
    /// left half legible (`tesseract_ogar::recall`). English, like the facts.
    pub words: Option<EnglishWords>,
    /// Bounds concurrent CPU-bound recognitions, same reasoning as
    /// `tesseract-ocr-web::AppState::recognize_permits`.
    pub recognize_permits: Arc<Semaphore>,
    /// The upload queue (`tasks.rs`): one task per upload, in memory.
    pub tasks: crate::tasks::TaskBoard,
    /// The AUTO model (spec `archive-metadata-auto-match-v3.md` R7). Swapped
    /// whole on every re-mine; a reader clones the slot and never holds the
    /// lock across an `.await`.
    pub auto: std::sync::RwLock<AutoSlot>,
    /// Who may see which customers' documents (`customers.rs`). `None`: no
    /// policy is configured and every admitted caller sees every document.
    /// Set by `main` after [`Self::load`], from the environment.
    pub policy: Option<crate::customers::CustomerPolicy>,
    /// Days a document stays in the trash before it is deleted for good
    /// (`PAPERLESS_EMPTY_TRASH_DELAY`); `0` keeps it until deleted by hand.
    pub empty_trash_days: u32,
    /// Production or kiosk (`PAPERLESS_MODE`): which retention period of the
    /// policy applies. Set by `main` after [`Self::load`].
    pub mode: crate::customers::Mode,
}

/// Where the AUTO model stands.
#[derive(Clone)]
pub enum AutoSlot {
    /// No mine has finished yet. Mining runs off the boot path, so the app
    /// serves before it has a model (spec R7).
    Pending,
    /// The current model.
    Ready(Arc<AutoModel>),
    /// The last mine was refused; the text is shown on the definitions page
    /// (for example "no content term survived", spec R5).
    Refused(String),
}

/// The language a document is recognized in. German is the default: the
/// archive's documents are German; English stays selectable per upload.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum OcrLang {
    /// German (`deu.lstm`).
    #[default]
    Deu,
    /// English (`eng.lstm`).
    Eng,
}

impl OcrLang {
    /// The form and API value: `deu` or `eng`. Anything else is `None`, so a
    /// caller can refuse it instead of guessing.
    #[must_use]
    pub fn parse(v: &str) -> Option<Self> {
        match v.trim() {
            "deu" => Some(Self::Deu),
            "eng" => Some(Self::Eng),
            _ => None,
        }
    }

    /// The model name, `deu` or `eng`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Deu => "deu",
            Self::Eng => "eng",
        }
    }
}

impl AppState {
    /// The recognizer for `lang`, and the language it actually recognizes in:
    /// German falls back to English when the German model is not installed.
    #[must_use]
    pub fn executor_for(&self, lang: OcrLang) -> (&OcrExecutor, OcrLang) {
        match (lang, &self.executor_deu) {
            (OcrLang::Deu, Some(e)) => (e, OcrLang::Deu),
            _ => (&self.executor, OcrLang::Eng),
        }
    }

    /// Load the model from `model_dir`, connect the archive at
    /// `lancedb_uri`, open (or create) the search index at
    /// `search_index_dir` and the original-file store at `blob_dir`.
    ///
    /// # Errors
    /// A human-readable message on any failure — the caller prints it and
    /// exits, matching `tesseract-ocr-web`'s startup contract.
    pub async fn load(
        model_dir: &Path,
        lancedb_uri: &str,
        search_index_dir: &Path,
        blob_dir: &Path,
        deepnsm_vocab_dir: &Path,
        replica: Option<Replica>,
    ) -> Result<Self, String> {
        let load_model = |lang: &str| {
            let path = |name: &str| model_dir.join(format!("{lang}.{name}"));
            let opt = |name: &str| path(name).exists().then(|| path(name));
            OcrExecutor::from_data_paths(
                &path("lstm"),
                &path("lstm-unicharset"),
                &path("lstm-recoder"),
                opt("lstm-word-dawg").as_deref(),
                opt("lstm-punc-dawg").as_deref(),
                opt("lstm-number-dawg").as_deref(),
            )
            .map_err(|e| format!("load {lang} model from {}: {e:?}", model_dir.display()))
        };
        let executor = load_model("eng")?;
        // German is the default document language. Its absence is no startup
        // failure: German uploads are then recognized with `eng`, and the log says so.
        let executor_deu = if model_dir.join("deu.lstm").exists() {
            Some(load_model("deu")?)
        } else {
            eprintln!(
                "warning: no deu.lstm in {}; German uploads are recognized with eng",
                model_dir.display()
            );
            None
        };

        // Reads the lines the models above are unsure of. Without it the
        // archive reads them alone, as before.
        let second = SecondReader::from_dir(model_dir).map(Arc::new);
        let (executor, executor_deu) = match second {
            Ok(r) => (
                executor.with_second_reader(r.clone()),
                executor_deu.map(|e| e.with_second_reader(r)),
            ),
            Err(e) => {
                eprintln!(
                    "warning: no second reader from {}: {e}",
                    model_dir.display()
                );
                (executor, executor_deu)
            }
        };

        let store = LanceStore::connect(lancedb_uri)
            .await
            .map_err(|e| format!("connect archive at {lancedb_uri}: {e}"))?;

        // Synchronous, but a one-time startup call (not per-request) —
        // the same tradeoff `OcrExecutor::from_data_paths` above already
        // makes in this same function.
        let search = SearchIndex::open_or_create(search_index_dir)
            .map_err(|e| format!("open search index at {}: {e}", search_index_dir.display()))?;

        let blobs = Arc::new(
            BlobStore::open(blob_dir)
                .map_err(|e| format!("open original-file store at {}: {e}", blob_dir.display()))?,
        );

        // An empty volume (or an interrupted restore) is filled from the S3
        // copy before anything else reads the archive, so the reconcile below
        // indexes the restored documents (paperless-rs `docs/RECOVERY.md` §6).
        // A failure stops the start: an empty archive must not begin taking
        // uploads while its history is unreachable.
        let replica = replica.map(Arc::new);
        if let Some(r) = &replica {
            let restore = crate::replica::needs_restore(&store, blob_dir)
                .await
                .map_err(|e| format!("check whether to restore: {e}"))?;
            if restore {
                let report = crate::replica::restore(r, &store, &blobs)
                    .await
                    .map_err(|e| {
                        format!(
                            "restore from the S3 copy failed: {e} (the archive is empty or a \
                             restore was interrupted; it will retry on the next start)"
                        )
                    })?;
                eprintln!(
                    "tesseract-paperless-web: restored from S3: {} documents ({} already local, \
                     {} skipped, {} without original), metadata {}",
                    report.restored,
                    report.already_local,
                    report.skipped,
                    report.without_original,
                    if report.metadata {
                        "imported"
                    } else {
                        "absent"
                    }
                );
            } else if crate::replica::has_snapshot_hold(blob_dir) {
                // A degraded restore skipped damaged records. Retry them on
                // every start; a failure here is logged, never fatal, since
                // the archive itself is present and usable.
                match crate::replica::retry_held(r, &store, &blobs).await {
                    Ok(report) => eprintln!(
                        "tesseract-paperless-web: retried held S3 records: {} restored, {} \
                         still damaged",
                        report.restored, report.skipped
                    ),
                    Err(e) => eprintln!(
                        "tesseract-paperless-web: retrying held S3 records failed: {e}; will \
                         retry on the next start"
                    ),
                }
            }
        }

        // The index holds references into the archive, never text of its
        // own, so it is brought back in line with the archive on every start:
        // documents archived before a crash reached the index are indexed,
        // entries whose document was deleted are dropped, and an index rebuilt
        // for a schema change is refilled. A failure here degrades search,
        // never the archive, so it is logged rather than fatal.
        if search.was_rebuilt() {
            eprintln!(
                "tesseract-paperless-web: search index at {} had a stale schema and was rebuilt",
                search_index_dir.display()
            );
        }
        match tesseract_paperless::reconcile::reconcile(&store, &search).await {
            Ok(r) if r != tesseract_paperless::reconcile::ReconcileReport::default() => eprintln!(
                "tesseract-paperless-web: search index reconciled: {} indexed, {} removed, \
                 {} unreadable",
                r.indexed, r.removed, r.unreadable
            ),
            Ok(_) => {}
            Err(e) => eprintln!("tesseract-paperless-web: search index reconcile failed: {e}"),
        }

        // Assignment and review rows whose document is gone are orphans: a
        // delete that failed between the document row and its metadata leaves
        // them (spec `archive-metadata-auto-match-v3.md` R2a). Sweeping them
        // here also keeps a re-upload of a deleted hash from inheriting its old
        // review flag. Logged, never fatal, like the index reconcile above.
        let live = store
            .hashes()
            .await
            .map(|h| h.into_iter().collect::<std::collections::HashSet<_>>());
        match live {
            Ok(live) => match store.meta().reconcile(&live).await {
                Ok(r) if r.assignments_removed + r.reviews_removed > 0 => eprintln!(
                    "tesseract-paperless-web: metadata reconciled: {} assignments, {} reviews \
                     removed",
                    r.assignments_removed, r.reviews_removed
                ),
                Ok(_) => {}
                Err(e) => eprintln!("tesseract-paperless-web: metadata reconcile failed: {e}"),
            },
            Err(e) => eprintln!("tesseract-paperless-web: metadata reconcile skipped: {e}"),
        }

        // Graceful degrade, not a startup failure — mirrors
        // `tesseract-ogar/examples/ocr_demo.rs`'s own step 6: absence of the
        // deepnsm vocabulary means SPO extraction is skipped per-document,
        // never that the archive refuses to start.
        let reasoner = if deepnsm_vocab_dir.join("word_rank_lookup.csv").exists() {
            match SentenceReasoner::from_vocab_dir(deepnsm_vocab_dir) {
                Ok(r) => Some(r),
                Err(e) => {
                    eprintln!(
                        "tesseract-paperless-web: deepnsm vocabulary at {} failed to load ({e}) \
                         — SPO extraction disabled, archiving still proceeds",
                        deepnsm_vocab_dir.display()
                    );
                    None
                }
            }
        } else {
            eprintln!(
                "tesseract-paperless-web: deepnsm vocabulary not present at {} \
                 — SPO extraction disabled, archiving still proceeds",
                deepnsm_vocab_dir.display()
            );
            None
        };

        let words = reasoner.as_ref().and_then(|_| {
            EnglishWords::load(deepnsm_vocab_dir)
                .map_err(|e| {
                    eprintln!("tesseract-paperless-web: no word list ({e}), no word suggestions");
                })
                .ok()
        });

        let permits = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2);

        Ok(Self {
            executor,
            executor_deu,
            store,
            search,
            blobs,
            replica,
            cold_graph: None,
            cold_status: std::sync::Mutex::default(),
            cold_pass: tokio::sync::Mutex::default(),
            replica_status: std::sync::Mutex::new(ReplicaStatus::default()),
            replica_permits: Arc::new(Semaphore::new(REPLICA_PERMITS)),
            hash_locks: (0..HASH_LOCK_STRIPES)
                .map(|_| Arc::new(tokio::sync::Mutex::new(())))
                .collect(),
            reasoner,
            words,
            recognize_permits: Arc::new(Semaphore::new(permits)),
            tasks: crate::tasks::TaskBoard::default(),
            auto: std::sync::RwLock::new(AutoSlot::Pending),
            policy: None,
            empty_trash_days: crate::routes::DEFAULT_EMPTY_TRASH_DAYS,
            mode: crate::customers::Mode::Production,
        })
    }

    /// The lock an upload holds while it writes a document's original and row,
    /// and a delete holds while it removes them. Without it, a delete can
    /// remove the original a concurrent upload of the same file just wrote,
    /// and the upload then commits a row whose original is gone.
    ///
    /// Striped by the first hash byte: two different documents share a lock
    /// only 1 time in [`HASH_LOCK_STRIPES`], and then only wait for each
    /// other's short write, never for recognition.
    ///
    /// Shared ownership so a task can hold it after the request that started
    /// the task is gone (see `routes::document_delete`).
    #[must_use]
    pub fn hash_lock(&self, key: &ContentSha256) -> Arc<tokio::sync::Mutex<()>> {
        self.hash_locks[usize::from(key.as_bytes()[0]) % self.hash_locks.len()].clone()
    }

    /// Copy one document to S3 after its local commit, in the background: the
    /// request that committed it does not wait for S3. The copy takes the
    /// document's lock, so it stays ordered with a delete of the same
    /// document. A failure is logged; the replicator copies it later
    /// (`docs/RECOVERY.md` §4 and §5). Nothing is lost if the process stops
    /// before the copy runs: the replicator finds every document whose S3
    /// copy is missing or lacks its original.
    pub fn replicate_document(self: &Arc<Self>, hash: &str) {
        if self.replica.is_none() {
            return;
        }
        let Some(key) = ContentSha256::from_hex(hash) else {
            return;
        };
        let state = Arc::clone(self);
        let hash = hash.to_string();
        // A copy that finds no free slot is dropped, not queued: the
        // replicator finds every document whose S3 copy is missing or lacks
        // its original, so nothing is lost and tasks cannot pile up.
        let Ok(permit) = Arc::clone(&self.replica_permits).try_acquire_owned() else {
            return;
        };
        tokio::spawn(async move {
            let _permit = permit;
            let Some(r) = &state.replica else { return };
            if let Err(e) = r
                .upload_document(&state.store, &state.blobs, &hash, state.hash_lock(&key))
                .await
            {
                eprintln!("replica: copying {hash} to S3 failed: {e}; the replicator will retry");
            }
        });
    }

    /// Upload the metadata snapshot after a metadata change, in the
    /// background. Each upload reads the metadata when it runs, under the
    /// snapshot lock, so whichever runs last uploads the newest state. A
    /// failure is logged; the replicator uploads it again.
    pub fn replicate_metadata(self: &Arc<Self>) {
        if self.replica.is_none() {
            return;
        }
        let state = Arc::clone(self);
        // Dropped when no slot is free, like a document copy: the replicator
        // uploads the snapshot on every pass.
        let Ok(permit) = Arc::clone(&self.replica_permits).try_acquire_owned() else {
            return;
        };
        tokio::spawn(async move {
            let _permit = permit;
            let Some(r) = &state.replica else { return };
            if let Err(e) = r.upload_snapshot(&state.store, &state.blobs).await {
                eprintln!(
                    "replica: metadata snapshot upload failed: {e}; the replicator will retry"
                );
            }
        });
    }

    /// Remove a deleted document from S3. First a delete intent is written to
    /// disk, so the delete survives a failure or a restart; then, if a slot is
    /// free, it is carried out in the background (record, then original) and
    /// the snapshot uploaded. Without a free slot, or after a failure, the
    /// replicator carries it out on its next pass. The local delete has
    /// already finished; the request does not wait for S3.
    pub fn replicate_delete(self: &Arc<Self>, hash: &str) {
        if self.replica.is_none() {
            return;
        }
        if let Err(e) = Replica::record_delete_intent(&self.blobs, hash) {
            eprintln!(
                "replica: recording the S3 delete of {hash} failed: {e}; the S3 copy may keep it"
            );
        }
        let Some(key) = ContentSha256::from_hex(hash) else {
            return;
        };
        let Ok(permit) = Arc::clone(&self.replica_permits).try_acquire_owned() else {
            return;
        };
        let state = Arc::clone(self);
        let hash = hash.to_string();
        tokio::spawn(async move {
            let _permit = permit;
            let Some(r) = &state.replica else { return };
            if let Err(e) = r
                .apply_delete_intent(&state.store, &state.blobs, &hash, state.hash_lock(&key))
                .await
            {
                eprintln!(
                    "replica: deleting {hash} from S3 failed: {e}; the replicator will retry"
                );
            }
            if let Err(e) = r.upload_snapshot(&state.store, &state.blobs).await {
                eprintln!(
                    "replica: metadata snapshot upload failed: {e}; the replicator will retry"
                );
            }
        });
    }

    /// One replication pass: copy what is missing in S3, upload the snapshot,
    /// and record the backlog for the dashboard.
    pub async fn replicate_now(&self) {
        let Some(r) = &self.replica else { return };
        let outcome = r
            .replicate(&self.store, &self.blobs, &|k| self.hash_lock(k))
            .await;
        let backlog = r.backlog(&self.store, &self.blobs).await;
        let now = crate::ingest::now_unix_ms();
        let mut status = self
            .replica_status
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        status.checked_at_unix_ms = Some(now);
        match (outcome, backlog) {
            (Ok(report), Ok(n)) => {
                if report.uploaded + report.deleted + report.failed > 0 {
                    eprintln!(
                        "replica: {} copied to S3, {} deleted from S3, {} failed, {n} still pending",
                        report.uploaded, report.deleted, report.failed
                    );
                }
                status.backlog = Some(n);
                status.error = None;
            }
            (Err(e), _) | (_, Err(e)) => {
                eprintln!("replica: replication pass failed: {e}");
                status.error = Some(e.to_string());
            }
        }
    }

    /// The current AUTO slot.
    #[must_use]
    pub fn auto_slot(&self) -> AutoSlot {
        self.auto
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Mine a fresh AUTO model from the archive and swap it in.
    ///
    /// The archive is read on the async runtime; the CPU-bound build runs on
    /// a blocking thread. A refusal replaces the slot with its reason (the
    /// previous model is dropped: it was mined from an archive that no longer
    /// exists). A read failure leaves the slot as it was.
    pub async fn remine(self: Arc<Self>) {
        let inputs = match MineInputs::load(&self.store).await {
            Ok(i) => i,
            Err(e) => {
                eprintln!("tesseract-paperless-web: AUTO mine could not read the archive: {e}");
                return;
            }
        };
        let st = self.clone();
        let built = tokio::task::spawn_blocking(move || {
            AutoModel::build(
                &inputs,
                &index_tokenizer(&st.search),
                AutoMatchParams::default(),
                VocabParams::default(),
            )
        })
        .await;
        let slot = match built {
            Ok(Ok(model)) => {
                eprintln!(
                    "tesseract-paperless-web: AUTO model mined, {} rules",
                    model.rule_count()
                );
                AutoSlot::Ready(Arc::new(model))
            }
            Ok(Err(e)) => {
                eprintln!("tesseract-paperless-web: AUTO mine refused: {e}");
                AutoSlot::Refused(e.to_string())
            }
            Err(e) => {
                eprintln!("tesseract-paperless-web: AUTO mine task failed: {e}");
                return;
            }
        };
        *self
            .auto
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = slot;
    }
}

/// Tells a waiting test that a request is about to take a document's hash
/// lock, so the test can change the document at exactly that point instead of
/// guessing with a sleep. Keyed by hash, so tests running in parallel on
/// different documents do not see each other's signals.
#[cfg(test)]
pub(crate) mod lock_probe {
    use std::collections::HashMap;
    use std::sync::Mutex;

    use tokio::sync::oneshot;

    static WAITERS: Mutex<Option<HashMap<String, oneshot::Sender<()>>>> = Mutex::new(None);

    /// Arm the probe for `hash`; the receiver fires when a request reaches it.
    pub(crate) fn expect(hash: &str) -> oneshot::Receiver<()> {
        let (tx, rx) = oneshot::channel();
        WAITERS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get_or_insert_with(HashMap::new)
            .insert(hash.to_string(), tx);
        rx
    }

    /// Called just before a request takes `hash`'s lock.
    pub(crate) fn reached(hash: &str) {
        let tx = WAITERS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_mut()
            .and_then(|m| m.remove(hash));
        if let Some(tx) = tx {
            let _ = tx.send(());
        }
    }
}
