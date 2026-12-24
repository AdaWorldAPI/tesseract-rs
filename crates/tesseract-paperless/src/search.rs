//! Full-text search over the archive: a real, PERSISTENT Tantivy index --
//! BM25 ranking + snippet/highlight generation.
//!
//! ```text
//!   THIS IS AN ORDINARY TANTIVY INDEX.  IT IS NOT THE RESIDENT-LANE SEAM.
//! ```
//!
//! # Why this is a SEPARATE thing from `token::seam_tantivy`
//!
//! `token::seam_tantivy::ReceiptTokenizer` is a research probe: a `Tokenizer`
//! that reads pre-tokenized BPE ids out of an in-RAM `TokenLane` loaded once
//! from a fixed corpus, proving a shared-tokenization architecture with
//! DeepNSM-v2. It has no add/delete/persist-across-restart story, which is
//! exactly what an archive that grows one document at a time and survives a
//! Railway redeploy needs. Reusing it here would mean building that story
//! from scratch underneath a tool designed for a different job. This module
//! is the OTHER, much more ordinary use of Tantivy -- the one every Tantivy
//! user writes: a plain on-disk index over plain document text, the direct
//! Rust analogue of the Whoosh index paperless-ngx itself runs.
//!
//! # Design
//!
//! One Tantivy index, on disk, three fields: `hash` (`STRING | STORED`, the
//! primary key -- exact-match only, never tokenized, so `delete_term` and a
//! hash lookup are exact), and `filename` + `text` (`TEXT`, **indexed but not
//! stored**).
//!
//! # The index holds references, not text
//!
//! The one stored copy of a document's text is its `DocIr`, archived by
//! `crate::store`. This index keeps only the postings needed to rank a query
//! and the hash that joins a hit back to that copy. Snippets are therefore
//! cut from text the CALLER supplies ([`SearchResults::snippet_html`]), which
//! is the archived `DocIr`'s derived plain text -- not from a second copy kept
//! here. The consequence worth knowing: the index is disposable. It can be
//! deleted and rebuilt from the archive at any time (`crate::reconcile`),
//! which is also how a schema change is handled
//! ([`SearchIndex::open_or_create`]).
//!
//! # Stemming, per language
//!
//! The body text is indexed three times: `text` with Tantivy's default
//! analyzer (exact surface, and the analyzer the AUTO vocabulary reads via
//! [`SearchIndex::tokenize_text`], so AUTO's terms do not move), plus one
//! stemmed field per language in [`STEM_LANGUAGES`] (`text_en`, `text_de`).
//! The text is owned by the archived `DocIr`; these fields are postings over
//! it (lenses), never a second owner of the document.
//!
//! Two steps, at two different times:
//!
//! - **Index time — morphological routing.** [`stem_languages_for`] picks
//!   which stem field(s) a document's postings go into, from observed
//!   Snowball stopword evidence. If one language's stopwords clearly
//!   outnumber the other's, the document goes only into that stem field. If
//!   the evidence is ambiguous (no function words, or no clear winner), it
//!   goes into every stem field, so recall in either language is kept. This
//!   is a heuristic for choosing a stemmer, not a statement about the
//!   document: the archive records no per-document language (it OCRs with
//!   one model). The point of routing is to stop cross-language stem
//!   collisions: stemming German text with the English stemmer would let
//!   `died` match the article `die`.
//! - **Query time — fan-out over the lenses.** A query is analyzed by every
//!   field's own analyzer. `Rechnungen` reaches `rechnung` through the German
//!   field, and `invoices` reaches `invoice` through the English one.
//!
//! Only postings are added; no text is stored. Tantivy does not persist
//! analyzers, so they are registered on every [`SearchIndex::open_or_create`].
//!
//! Indexing is idempotent: [`SearchIndex::index_document`] deletes any
//! existing doc with the same hash before adding the new one, then commits --
//! the same delete-then-insert shape [`crate::store::LanceStore::put`]'s
//! `merge_insert` already uses, so a retried write never leaves two
//! searchable copies of the same document.
//!
//! A single [`IndexWriter`] is held for the process lifetime, guarded by a
//! [`Mutex`] -- only [`IndexWriter::commit`] needs `&mut`; `add_document`/
//! `delete_term` are `&self` and already thread-safe on their own (tantivy's
//! own internal indexing threads). The mutex exists to serialize COMMITS,
//! matching tantivy's own "there must be only one writer at a time" rule --
//! it is not protecting the writer's internal state from concurrent reads.

use std::path::Path;
#[cfg(test)]
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use tantivy::collector::{DocSetCollector, TopDocs};
use tantivy::directory::MmapDirectory;
use tantivy::query::{AllQuery, MoreLikeThisQuery, QueryParser};
use tantivy::schema::{
    Field, IndexRecordOption, OwnedValue, Schema, TextFieldIndexing, TextOptions, Value, STORED,
    STRING, TEXT,
};
use tantivy::snippet::SnippetGenerator;
use tantivy::tokenizer::{
    Language, LowerCaser, RemoveLongFilter, SimpleTokenizer, Stemmer, StopWordFilter, TextAnalyzer,
};
use tantivy::{doc, Index, IndexReader, IndexWriter, ReloadPolicy, TantivyDocument, Term};

/// The languages the body text is stemmed for, each into its own field:
/// `(field name, registered analyzer name, Snowball language)`. English and
/// German match the two OCR models this workspace ships (`eng`, `deu`).
pub const STEM_LANGUAGES: [(&str, &str, Language); 2] = [
    ("text_en", "paperless_stem_en", Language::English),
    ("text_de", "paperless_stem_de", Language::German),
];

/// The stemmed analyzer for one language: Tantivy's default chain
/// (simple tokenizer, drop tokens over 40 bytes, lowercase) plus a Snowball
/// stemmer. The stemmer does not lowercase, so the order matters.
fn stem_analyzer(language: Language) -> TextAnalyzer {
    TextAnalyzer::builder(SimpleTokenizer::default())
        .filter(RemoveLongFilter::limit(40))
        .filter(LowerCaser)
        .filter(Stemmer::new(language))
        .build()
}

/// How many times one language's function words must outnumber every other
/// language's before a text is attributed to it alone. A policy pin, not a
/// measurement: below it the text is indexed for every language.
const LANGUAGE_DOMINANCE: usize = 2;

/// How many of `text`'s tokens are Snowball stopwords of `language`: tokens
/// in, minus tokens left after the stopword filter.
fn stopword_hits(text: &str, language: Language) -> usize {
    let count = |mut a: TextAnalyzer| {
        let mut stream = a.token_stream(text);
        let mut n = 0;
        while stream.advance() {
            n += 1;
        }
        n
    };
    let Some(stop) = StopWordFilter::new(language) else {
        return 0;
    };
    let plain = TextAnalyzer::builder(SimpleTokenizer::default())
        .filter(LowerCaser)
        .build();
    let filtered = TextAnalyzer::builder(SimpleTokenizer::default())
        .filter(LowerCaser)
        .filter(stop)
        .build();
    count(plain) - count(filtered)
}

/// Which [`STEM_LANGUAGES`] fields a document's text is indexed into -- an
/// index-time morphological routing heuristic, not a language classification.
///
/// Stemming a text with another language's stemmer makes unrelated words
/// collide (English `died` stems to `die`, the German article), so a text is
/// indexed only for the language whose function words clearly dominate it.
/// A text with none, or with no clear winner, is indexed for every language:
/// it cannot be attributed, and dropping it from every stem field would lose
/// recall rather than gain precision.
#[must_use]
pub fn stem_languages_for(text: &str) -> [bool; STEM_LANGUAGES.len()] {
    let hits = STEM_LANGUAGES.map(|(_, _, language)| stopword_hits(text, language));
    let mut out = [true; STEM_LANGUAGES.len()];
    for (i, &h) in hits.iter().enumerate() {
        let dominates = h > 0
            && hits.iter().enumerate().all(|(j, &other)| {
                j == i || h >= other.saturating_mul(LANGUAGE_DOMINANCE).max(1) && h > other
            });
        if dominates {
            out = [false; STEM_LANGUAGES.len()];
            out[i] = true;
            break;
        }
    }
    out
}

/// Most distinct terms of a document a "more like this" query is built from:
/// the highest-scoring ones by term frequency and inverse document frequency.
/// A policy pin, not a measurement.
pub const MORE_LIKE_THIS_TERMS: usize = 25;

/// Shortest term a "more like this" query uses, in characters. Shorter tokens
/// are mostly OCR fragments and abbreviations. A policy pin.
const MORE_LIKE_THIS_MIN_WORD: usize = 3;

/// `text`'s tokens without the English and German Snowball stopwords, joined
/// by spaces: the words that can tell one document from another.
fn content_words(text: &str) -> String {
    let mut builder = TextAnalyzer::builder(SimpleTokenizer::default())
        .filter(LowerCaser)
        .dynamic();
    for (_, _, language) in STEM_LANGUAGES {
        if let Some(stop) = StopWordFilter::new(language) {
            builder = builder.filter_dynamic(stop);
        }
    }
    let mut analyzer = builder.build();
    let mut stream = analyzer.token_stream(text);
    let mut out = String::new();
    while stream.advance() {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(&stream.token().text);
    }
    out
}

/// One ranked search result: a reference into the archive, never text.
#[derive(Debug, Clone)]
pub struct SearchHit {
    /// Hex `content_sha256` -- joins back to [`crate::store::DocumentRow`].
    pub hash_hex: String,
    /// BM25 relevance score. [`SearchIndex::search`] already returns hits
    /// highest-score-first; this is carried for display, not re-sorting.
    pub score: f32,
}

/// The ranked hits of one query, plus what is needed to highlight them.
pub struct SearchResults {
    /// Hits, highest score first.
    pub hits: Vec<SearchHit>,
    /// One generator per body field (plain, then each stem field): a query
    /// can match a document only through a stem field, and a generator only
    /// highlights the terms its own field produced.
    snippets: Vec<SnippetGenerator>,
}

impl SearchResults {
    /// An HTML snippet (`<b>`-highlighted matches) cut from `text` -- the
    /// hit's document text as derived from the archive. Tantivy's highlighter
    /// HTML-escapes everything around the `<b>` tags, so the result is safe
    /// to render unescaped.
    #[must_use]
    pub fn snippet_html(&self, text: &str) -> String {
        // Each generator highlights only the terms its own field produced, so
        // a query mixing an exact term with a stem-only term is highlighted
        // in full only by the stem field's generator. Take the snippet with
        // the most highlighted ranges; on a tie (including none at all) keep
        // the earliest, which is the plain field.
        let mut best: Option<(usize, tantivy::snippet::Snippet)> = None;
        for snippet in self.snippets.iter().map(|g| g.snippet(text)) {
            let count = snippet.highlighted().len();
            if best.as_ref().is_none_or(|(n, _)| count > *n) {
                best = Some((count, snippet));
            }
        }
        best.map_or_default(|(_, s)| s.to_html())
    }
}

impl core::fmt::Debug for SearchResults {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SearchResults")
            .field("hits", &self.hits)
            .finish_non_exhaustive()
    }
}

/// Why a search-index operation failed.
#[derive(Debug)]
pub enum SearchError {
    /// The index itself failed to create/write/commit/read.
    Tantivy(tantivy::TantivyError),
    /// The user's query string did not parse (unbalanced quotes, an unknown
    /// field prefix, ...). A search box is user input; this is expected to
    /// happen and callers should show it, not treat it as a server error.
    Query(tantivy::query::QueryParserError),
    /// The on-disk index directory could not be opened.
    Directory(tantivy::directory::error::OpenDirectoryError),
    /// The directory could not be created.
    Io(std::io::Error),
}

impl std::fmt::Display for SearchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Tantivy(e) => write!(f, "tantivy: {e}"),
            Self::Query(e) => write!(f, "query: {e}"),
            Self::Directory(e) => write!(f, "index directory: {e}"),
            Self::Io(e) => write!(f, "index directory: {e}"),
        }
    }
}

impl std::error::Error for SearchError {}

impl From<tantivy::TantivyError> for SearchError {
    fn from(e: tantivy::TantivyError) -> Self {
        Self::Tantivy(e)
    }
}

impl From<tantivy::query::QueryParserError> for SearchError {
    fn from(e: tantivy::query::QueryParserError) -> Self {
        Self::Query(e)
    }
}

impl From<tantivy::directory::error::OpenDirectoryError> for SearchError {
    fn from(e: tantivy::directory::error::OpenDirectoryError) -> Self {
        Self::Directory(e)
    }
}

struct Fields {
    hash: Field,
    filename: Field,
    text: Field,
    /// One per [`STEM_LANGUAGES`] entry, in that order.
    text_stem: [Field; STEM_LANGUAGES.len()],
}

fn schema_and_fields() -> (Schema, Fields) {
    let mut b = Schema::builder();
    let hash = b.add_text_field("hash", STRING | STORED);
    let filename = b.add_text_field("filename", TEXT);
    let text = b.add_text_field("text", TEXT);
    let text_stem = STEM_LANGUAGES.map(|(field, analyzer, _)| {
        let indexing = TextFieldIndexing::default()
            .set_tokenizer(analyzer)
            .set_index_option(IndexRecordOption::WithFreqsAndPositions);
        b.add_text_field(field, TextOptions::default().set_indexing_options(indexing))
    });
    (
        b.build(),
        Fields {
            hash,
            filename,
            text,
            text_stem,
        },
    )
}

/// Memory the index writer may use before it writes a segment.
const WRITER_MEMORY: usize = 50_000_000;

/// An open, persistent full-text index.
pub struct SearchIndex {
    index: Index,
    fields: Fields,
    /// `None` after a failed batch: the next one opens a new writer.
    writer: Mutex<Option<IndexWriter>>,
    reader: IndexReader,
    /// A batch is committed but the reader could not be reloaded yet; the next
    /// search does it ([`Self::searcher`]).
    stale: Mutex<bool>,
    rebuilt: bool,
    #[cfg(test)]
    reload_fails: AtomicBool,
    /// Held by a test to keep a reload running; the count says one has begun.
    #[cfg(test)]
    reload_gate: Mutex<()>,
    #[cfg(test)]
    reloads: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    commits: std::sync::atomic::AtomicUsize,
}

impl SearchIndex {
    /// Open the index at `dir`, creating it (and the directory) if absent.
    ///
    /// An existing index whose schema differs from this build's -- e.g. one
    /// written before the text field stopped being stored -- is discarded and
    /// recreated empty rather than refused: the index holds no content the
    /// archive does not, so `crate::reconcile` repopulates it.
    /// [`Self::was_rebuilt`] reports when that happened. `dir` must be
    /// dedicated to this index, since a rebuild clears it.
    ///
    /// # Errors
    /// [`SearchError`] if the directory, index, writer, or reader fail to
    /// open.
    pub fn open_or_create(dir: &Path) -> Result<Self, SearchError> {
        std::fs::create_dir_all(dir).map_err(SearchError::Io)?;
        let (schema, fields) = schema_and_fields();
        let mut rebuilt = false;
        // An index that cannot be opened (corrupt or truncated files) is
        // treated like one with a stale schema: wiped and rebuilt. The index
        // holds no text of its own, so the start-up reconcile refills it from
        // the archive, and a damaged index can never keep the archive down.
        let exists = Index::exists(&MmapDirectory::open(dir)?).unwrap_or(true);
        if exists {
            let usable = match Index::open(MmapDirectory::open(dir)?) {
                Ok(existing) => existing.schema() == schema,
                Err(_) => false,
            };
            if !usable {
                for entry in std::fs::read_dir(dir).map_err(SearchError::Io)? {
                    let path = entry.map_err(SearchError::Io)?.path();
                    if path.is_dir() {
                        std::fs::remove_dir_all(&path)
                    } else {
                        std::fs::remove_file(&path)
                    }
                    .map_err(SearchError::Io)?;
                }
                rebuilt = true;
            }
        }
        let mmap = MmapDirectory::open(dir)?;
        let index = Index::open_or_create(mmap, schema)?;
        for (_, analyzer, language) in STEM_LANGUAGES {
            index
                .tokenizers()
                .register(analyzer, stem_analyzer(language));
        }
        let writer: IndexWriter = index.writer(WRITER_MEMORY)?;
        // `Manual`, not `OnCommitWithDelay`: the delayed policy reloads the
        // reader ASYNCHRONOUSLY off a filesystem watcher, so a search that
        // runs immediately after `commit()` can race it and see the STALE
        // (pre-write) snapshot -- measured directly: every test that wrote
        // then searched in the same call chain returned zero hits under
        // `OnCommitWithDelay`, while a fresh `SearchIndex` opened against the
        // same already-committed directory (no race, no delay) found them
        // fine. This archive needs a document searchable the moment ingest
        // returns, so [`Self::index_document`]/[`Self::delete_document`] call
        // [`IndexReader::reload`] synchronously right after `commit()`.
        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()?;
        Ok(Self {
            index,
            fields,
            writer: Mutex::new(Some(writer)),
            reader,
            stale: Mutex::new(false),
            rebuilt,
            #[cfg(test)]
            reload_fails: AtomicBool::new(false),
            #[cfg(test)]
            reload_gate: Mutex::new(()),
            #[cfg(test)]
            reloads: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(test)]
            commits: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    /// Split `text` into tokens exactly as the index splits its `text` field.
    ///
    /// The AUTO matcher's vocabulary is built with this, so its content terms
    /// are the index's own tokens, not a second tokenizer's guess at them
    /// (spec `archive-metadata-auto-match-v3.md` R5). Tokens come back in
    /// order, repeats included.
    ///
    /// # Errors
    /// [`SearchError::Tantivy`] if the field has no registered analyzer.
    pub fn tokenize_text(&self, text: &str) -> Result<Vec<String>, SearchError> {
        let mut analyzer = self.index.tokenizer_for_field(self.fields.text)?;
        let mut stream = analyzer.token_stream(text);
        let mut out = Vec::new();
        while stream.advance() {
            out.push(stream.token().text.clone());
        }
        Ok(out)
    }

    /// Whether [`Self::open_or_create`] discarded an index with a stale
    /// schema. When true the index is empty until reconciled.
    #[must_use]
    pub fn was_rebuilt(&self) -> bool {
        self.rebuilt
    }

    /// Every indexed document's hash -- what `crate::reconcile` compares
    /// against the archive.
    ///
    /// # Errors
    /// [`SearchError::Tantivy`] on a read failure.
    pub fn indexed_hashes(&self) -> Result<Vec<String>, SearchError> {
        let searcher = self.searcher()?;
        let addrs = searcher.search(&AllQuery, &DocSetCollector)?;
        let mut out = Vec::with_capacity(addrs.len());
        for addr in addrs {
            let doc: TantivyDocument = searcher.doc(addr)?;
            if let Some(h) = doc.get_first(self.fields.hash).and_then(|v| v.as_str()) {
                out.push(h.to_string());
            }
        }
        Ok(out)
    }

    /// Index (or re-index) one document. Idempotent: a document already
    /// carrying `hash_hex` is deleted first, so calling this twice for the
    /// same document never leaves two searchable copies.
    ///
    /// # Errors
    /// [`SearchError::Tantivy`] on a write/commit failure.
    pub fn index_document(
        &self,
        hash_hex: &str,
        filename: &str,
        text: &str,
    ) -> Result<(), SearchError> {
        self.apply_batch(&[(hash_hex, filename, text)], &[])
    }

    /// Index every `(hash, filename, text)` in `upserts` and remove every
    /// hash in `deletes`, under one writer lock and ONE commit. A commit
    /// writes and fsyncs a segment, so doing this per document would cost
    /// one segment per document -- which is what rebuilding a whole index
    /// through [`Self::index_document`] would do. Upserts are idempotent, as
    /// in [`Self::index_document`].
    ///
    /// # Errors
    /// [`SearchError::Tantivy`] on a write/commit failure.
    pub fn apply_batch(
        &self,
        upserts: &[(&str, &str, &str)],
        deletes: &[&str],
    ) -> Result<(), SearchError> {
        let mut slot = self
            .writer
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut writer = match slot.take() {
            Some(w) => w,
            None => self.index.writer(WRITER_MEMORY)?,
        };
        // On failure the writer is dropped with everything it had queued, or
        // the next batch's commit would bring this one's changes in.
        self.stage_and_commit(&mut writer, upserts, deletes)?;
        *slot = Some(writer);
        drop(slot);
        #[cfg(test)]
        self.commits
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // The batch is in the index now, so it did not fail, whatever becomes
        // of the reader: an error here would tell the caller to undo it.
        *self.stale() = true;
        if let Err(e) = self.searcher() {
            eprintln!("search index: reload failed, repeated at the next search: {e}");
        }
        Ok(())
    }

    /// A searcher that sees every committed batch.
    ///
    /// # Errors
    /// [`SearchError::Tantivy`] when the reader is behind and cannot be
    /// reloaded; an outdated result is never returned instead.
    fn searcher(&self) -> Result<tantivy::Searcher, SearchError> {
        // Held over the reload, so a search that starts meanwhile waits for it
        // instead of answering from before the batch.
        let mut stale = self.stale();
        if *stale {
            self.reload()?;
            *stale = false;
        }
        Ok(self.reader.searcher())
    }

    fn stale(&self) -> std::sync::MutexGuard<'_, bool> {
        self.stale
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn reload(&self) -> tantivy::Result<()> {
        #[cfg(test)]
        {
            self.reloads.fetch_add(1, Ordering::SeqCst);
            let _gate = self.reload_gate.lock();
            if self.reload_fails.load(Ordering::Relaxed) {
                return Err(tantivy::TantivyError::SystemError("test".into()));
            }
        }
        self.reader.reload()
    }

    fn stage_and_commit(
        &self,
        writer: &mut IndexWriter,
        upserts: &[(&str, &str, &str)],
        deletes: &[&str],
    ) -> Result<(), SearchError> {
        for hash_hex in deletes {
            writer.delete_term(Term::from_field_text(self.fields.hash, hash_hex));
        }
        for &(hash_hex, filename, text) in upserts {
            writer.delete_term(Term::from_field_text(self.fields.hash, hash_hex));
            let mut d = doc!(
                self.fields.hash => hash_hex,
                self.fields.filename => filename,
                self.fields.text => text,
            );
            let languages = stem_languages_for(text);
            for (field, on) in self.fields.text_stem.into_iter().zip(languages) {
                if on {
                    d.add_text(field, text);
                }
            }
            writer.add_document(d)?;
        }
        writer.commit()?;
        Ok(())
    }

    /// Commits made through this handle. Segment count cannot stand in for
    /// it: one commit yields a segment per indexing thread.
    #[cfg(all(test, feature = "store"))]
    pub(crate) fn commit_count(&self) -> usize {
        self.commits.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Remove a document from the index by its hash. A no-op (not an error)
    /// if the hash was never indexed -- `delete_term` on an absent term is
    /// itself a no-op, and a bare commit afterward is harmless.
    ///
    /// # Errors
    /// [`SearchError::Tantivy`] on a delete/commit failure.
    pub fn delete_document(&self, hash_hex: &str) -> Result<(), SearchError> {
        self.apply_batch(&[], &[hash_hex])
    }

    /// Ranked full-text search over `filename` + `text`, highest score
    /// first. Highlight a hit with [`SearchResults::snippet_html`], passing
    /// that document's text from the archive.
    ///
    /// # Errors
    /// [`SearchError::Query`] if `query_str` does not parse;
    /// [`SearchError::Tantivy`] on a search failure.
    pub fn search(&self, query_str: &str, limit: usize) -> Result<SearchResults, SearchError> {
        self.search_on(&self.searcher()?, query_str, limit)
    }

    /// [`Self::search`] with no limit: every matching document, ranked. The
    /// limit is the number of documents in the same searcher the query runs
    /// on, so an index reload between sizing and searching cannot add a hit
    /// that pushes another one out. For callers that filter hits afterwards
    /// (a customer-scoped search) and must not lose a hit they keep to one
    /// they drop.
    ///
    /// # Errors
    /// As [`Self::search`].
    pub fn search_every_match(&self, query_str: &str) -> Result<SearchResults, SearchError> {
        let searcher = self.searcher()?;
        let limit = usize::try_from(searcher.num_docs())
            .unwrap_or(usize::MAX)
            .max(1);
        self.search_on(&searcher, query_str, limit)
    }

    /// Documents like the one with `hash_hex`, most similar first: paperless-ngx's
    /// "more like this". `text` is that document's text from the archive (the
    /// index stores none). The query is built from its words minus English and
    /// German stopwords: the [`MORE_LIKE_THIS_TERMS`] terms with the highest
    /// term frequency times inverse document frequency. The document itself is
    /// never a hit. Without content words there are no hits.
    ///
    /// # Errors
    /// [`SearchError::Tantivy`] on a search failure.
    pub fn more_like_this(
        &self,
        hash_hex: &str,
        text: &str,
    ) -> Result<Vec<SearchHit>, SearchError> {
        let words = content_words(text);
        if words.is_empty() {
            return Ok(Vec::new());
        }
        let searcher = self.searcher()?;
        let limit = usize::try_from(searcher.num_docs())
            .unwrap_or(usize::MAX)
            .max(1);
        let query = MoreLikeThisQuery::builder()
            .with_min_doc_frequency(1)
            .with_min_term_frequency(1)
            .with_min_word_length(MORE_LIKE_THIS_MIN_WORD)
            .with_max_query_terms(MORE_LIKE_THIS_TERMS)
            .with_document_fields(vec![(self.fields.text, vec![OwnedValue::Str(words)])]);
        let top_docs = searcher.search(&query, &TopDocs::with_limit(limit).order_by_score())?;
        let mut hits = Vec::with_capacity(top_docs.len());
        for (score, addr) in top_docs {
            let doc: TantivyDocument = searcher.doc(addr)?;
            let hit = doc
                .get_first(self.fields.hash)
                .and_then(|v| v.as_str())
                .unwrap_or_default();
            if hit != hash_hex {
                hits.push(SearchHit {
                    hash_hex: hit.to_string(),
                    score,
                });
            }
        }
        Ok(hits)
    }

    fn search_on(
        &self,
        searcher: &tantivy::Searcher,
        query_str: &str,
        limit: usize,
    ) -> Result<SearchResults, SearchError> {
        let mut fields = vec![self.fields.filename, self.fields.text];
        fields.extend(self.fields.text_stem);
        let query_parser = QueryParser::for_index(&self.index, fields);
        let query = query_parser.parse_query(query_str)?;
        let top_docs = searcher.search(&query, &TopDocs::with_limit(limit).order_by_score())?;
        let mut snippets = vec![SnippetGenerator::create(
            searcher,
            &*query,
            self.fields.text,
        )?];
        for field in self.fields.text_stem {
            snippets.push(SnippetGenerator::create(searcher, &*query, field)?);
        }

        let mut hits = Vec::with_capacity(top_docs.len());
        for (score, addr) in top_docs {
            let doc: TantivyDocument = searcher.doc(addr)?;
            let hash_hex = doc
                .get_first(self.fields.hash)
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .to_string();
            hits.push(SearchHit { hash_hex, score });
        }
        Ok(SearchResults { hits, snippets })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn index() -> (tempfile::TempDir, SearchIndex) {
        let dir = tempfile::tempdir().expect("tempdir");
        let idx = SearchIndex::open_or_create(dir.path()).expect("open_or_create");
        (dir, idx)
    }

    /// The most similar document ranks first, the document itself is never a
    /// hit, and one sharing no content word is not returned. Disable: drop the
    /// self filter, or build the query from the raw text with stopwords.
    #[test]
    fn more_like_this_ranks_by_shared_content_words() {
        let (_dir, idx) = index();
        let src = "invoice electricity supplier meter reading kilowatt hours";
        idx.index_document("a", "a.pdf", src).expect("a");
        idx.index_document(
            "b",
            "b.pdf",
            "electricity invoice meter reading for the kilowatt hours of May",
        )
        .expect("b");
        idx.index_document("c", "c.pdf", "invoice for garden furniture")
            .expect("c");
        idx.index_document("d", "d.pdf", "the and of with for a to in")
            .expect("d");
        let hits: Vec<String> = idx
            .more_like_this("a", src)
            .expect("mlt")
            .into_iter()
            .map(|h| h.hash_hex)
            .collect();
        assert_eq!(hits.first().map(String::as_str), Some("b"), "{hits:?}");
        assert!(
            !hits.contains(&"a".to_string()),
            "the document itself: {hits:?}"
        );
        assert!(
            hits.contains(&"c".to_string()),
            "shares 'invoice': {hits:?}"
        );
        assert!(!hits.contains(&"d".to_string()), "stopwords only: {hits:?}");
    }

    /// Stopwords alone build no query. Disable: skip the stopword filter.
    #[test]
    fn more_like_this_of_stopwords_only_is_empty() {
        let (_dir, idx) = index();
        idx.index_document("a", "a.pdf", "the and of with")
            .expect("a");
        idx.index_document("b", "b.pdf", "the and of with for")
            .expect("b");
        assert!(idx
            .more_like_this("a", "the and of with")
            .expect("mlt")
            .is_empty());
        assert_eq!(
            content_words("Der Vertrag und die Rechnung"),
            "vertrag rechnung"
        );
    }

    /// `search_every_match` returns every matching document, not a page.
    /// Disable: give it a fixed limit of 1.
    #[test]
    fn search_every_match_returns_every_hit() {
        let (_dir, idx) = index();
        for i in 0..5 {
            idx.index_document(&format!("{i:064x}"), "doc.png", "Stadtwerke Rechnung")
                .expect("index");
        }
        idx.index_document(&format!("{:064x}", 9), "doc.png", "unrelated")
            .expect("index");
        assert_eq!(
            idx.search_every_match("Stadtwerke")
                .expect("search")
                .hits
                .len(),
            5
        );
        assert_eq!(idx.search("Stadtwerke", 2).expect("search").hits.len(), 2);
    }

    /// `tokenize_text` is the index's own analyzer, not a whitespace split:
    /// it lower-cases, splits on punctuation, and drops tokens over 40 bytes.
    /// A plain `split_whitespace` fails all three. And every token it returns
    /// is findable, which is the property the AUTO vocabulary relies on.
    #[test]
    fn tokenize_text_is_the_index_analyzer() {
        let (_dir, idx) = index();
        let long = "x".repeat(41);
        let text = format!("Invoice, STADTWERKE; invoice {long}");
        let tokens = idx.tokenize_text(&text).expect("tokenize");
        assert_eq!(tokens, vec!["invoice", "stadtwerke", "invoice"]);
        idx.index_document("aa11", "a.pdf", &text).expect("index");
        for t in &tokens {
            assert_eq!(idx.search(t, 10).expect("search").hits.len(), 1, "{t}");
        }
    }

    /// The basic round-trip: index one document, find it by a word that
    /// only appears in its body.
    #[test]
    fn indexed_document_is_findable_by_body_text() {
        let (_dir, idx) = index();
        idx.index_document("aa11", "invoice.pdf", "the quick brown fox jumps")
            .expect("index");
        let hits = idx.search("fox", 10).expect("search").hits;
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].hash_hex, "aa11");
    }

    /// A term that appears nowhere returns zero hits -- the can-stay-silent
    /// half, proving `search` does not just return everything indexed.
    #[test]
    fn a_term_that_does_not_appear_finds_nothing() {
        let (_dir, idx) = index();
        idx.index_document("aa11", "invoice.pdf", "the quick brown fox jumps")
            .expect("index");
        let hits = idx.search("giraffe", 10).expect("search").hits;
        assert!(hits.is_empty());
    }

    /// Ranking: a document repeating the query term scores higher than one
    /// mentioning it once -- proves this is BM25 ranking, not an unordered
    /// substring match dressed up as "search".
    #[test]
    fn a_document_with_more_matches_scores_higher() {
        let (_dir, idx) = index();
        idx.index_document("weak", "a.txt", "widgets are useful sometimes")
            .expect("index");
        idx.index_document(
            "strong",
            "b.txt",
            "widgets widgets widgets widgets everywhere widgets",
        )
        .expect("index");
        let hits = idx.search("widgets", 10).expect("search").hits;
        assert_eq!(hits.len(), 2);
        assert_eq!(
            hits[0].hash_hex, "strong",
            "higher term frequency must rank first"
        );
        assert!(hits[0].score > hits[1].score);
    }

    /// Re-indexing the same hash must REPLACE, not duplicate -- the
    /// idempotence `index_document`'s own doc comment claims.
    #[test]
    fn reindexing_the_same_hash_replaces_not_duplicates() {
        let (_dir, idx) = index();
        idx.index_document("aa11", "v1.pdf", "the original wording")
            .expect("index v1");
        idx.index_document("aa11", "v2.pdf", "the revised wording")
            .expect("index v2");
        let hits = idx.search("wording", 10).expect("search").hits;
        assert_eq!(hits.len(), 1, "must not leave two searchable copies");
        assert!(
            idx.search("original", 10).expect("search").hits.is_empty(),
            "the replaced wording must no longer match"
        );
        assert_eq!(idx.search("revised", 10).expect("search").hits.len(), 1);
    }

    /// Delete actually removes the document from search results.
    #[test]
    fn deleted_document_is_no_longer_findable() {
        let (_dir, idx) = index();
        idx.index_document("aa11", "invoice.pdf", "the quick brown fox jumps")
            .expect("index");
        assert_eq!(idx.search("fox", 10).expect("search").hits.len(), 1);
        idx.delete_document("aa11").expect("delete");
        assert!(idx.search("fox", 10).expect("search").hits.is_empty());
    }

    /// Deleting a hash that was never indexed must not error -- a delete
    /// racing an ingest failure, or a double-click on the delete button,
    /// must degrade gracefully rather than surfacing an internal error.
    #[test]
    fn deleting_an_unindexed_hash_is_not_an_error() {
        let (_dir, idx) = index();
        idx.delete_document("never-indexed")
            .expect("delete of absent hash must not error");
    }

    /// The snippet is real HTML highlighting, not the raw text echoed back
    /// -- proves `SnippetGenerator` is actually wired, not stubbed.
    #[test]
    fn snippet_highlights_the_matched_term() {
        let (_dir, idx) = index();
        idx.index_document(
            "aa11",
            "report.pdf",
            "quarterly revenue increased significantly this year",
        )
        .expect("index");
        let results = idx.search("revenue", 10).expect("search");
        assert_eq!(results.hits.len(), 1);
        let html = results.snippet_html("quarterly revenue increased significantly this year");
        assert!(
            html.contains("<b>") && html.to_lowercase().contains("revenue"),
            "got: {html}"
        );
    }

    /// A malformed query (unbalanced quote) must return a typed
    /// `SearchError::Query`, not a panic and not silently no hits.
    #[test]
    fn a_malformed_query_reports_a_query_error() {
        let (_dir, idx) = index();
        idx.index_document("aa11", "a.txt", "hello world")
            .expect("index");
        let err = idx.search("\"unterminated", 10).unwrap_err();
        assert!(matches!(err, SearchError::Query(_)), "got: {err:?}");
    }

    /// Reopening an existing index directory must not lose what was
    /// indexed -- the whole point of using `MmapDirectory` instead of an
    /// in-RAM index is surviving a process restart.
    #[test]
    fn reopening_the_index_directory_preserves_documents() {
        let dir = tempfile::tempdir().expect("tempdir");
        {
            let idx = SearchIndex::open_or_create(dir.path()).expect("open_or_create #1");
            idx.index_document("aa11", "a.txt", "persistent survives a restart")
                .expect("index");
        }
        let idx2 = SearchIndex::open_or_create(dir.path()).expect("open_or_create #2");
        let hits = idx2.search("persistent", 10).expect("search").hits;
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].hash_hex, "aa11");
    }

    /// The index keeps the hash and nothing else: the text is indexed for
    /// ranking but not stored, so the archive's `DocIr` stays its only copy.
    #[test]
    fn the_index_stores_no_text() {
        let (_dir, idx) = index();
        idx.index_document("aa11", "invoice.pdf", "the quick brown fox jumps")
            .expect("index");
        let searcher = idx.reader.searcher();
        let addrs = searcher.search(&AllQuery, &DocSetCollector).expect("all");
        assert_eq!(addrs.len(), 1);
        let doc: TantivyDocument = searcher.doc(*addrs.iter().next().unwrap()).expect("doc");
        assert_eq!(
            doc.get_first(idx.fields.hash).and_then(|v| v.as_str()),
            Some("aa11")
        );
        assert!(
            doc.get_first(idx.fields.text).is_none(),
            "text must not be stored"
        );
        assert!(
            doc.get_first(idx.fields.filename).is_none(),
            "filename must not be stored"
        );
    }

    /// The snippet is cut from the text the caller passes, not from anything
    /// the index kept -- highlighting a text the index never saw still works.
    #[test]
    fn the_snippet_is_cut_from_the_supplied_text() {
        let (_dir, idx) = index();
        idx.index_document("aa11", "a.txt", "revenue")
            .expect("index");
        let results = idx.search("revenue", 10).expect("search");
        let html = results.snippet_html("an entirely different sentence about revenue growth");
        assert!(html.contains("<b>revenue</b>"), "got: {html}");
        assert!(
            html.contains("growth"),
            "the snippet comes from the supplied text: {html}"
        );
    }

    /// An index written with an older schema (text STORED) is discarded and
    /// recreated empty instead of refusing to open; reconcile refills it.
    #[test]
    fn a_stale_schema_index_is_rebuilt_empty() {
        let dir = tempfile::tempdir().expect("tempdir");
        {
            let mut b = Schema::builder();
            let hash = b.add_text_field("hash", STRING | STORED);
            let text = b.add_text_field("text", TEXT | STORED);
            let old = Index::create_in_dir(dir.path(), b.build()).expect("old index");
            let mut w: IndexWriter = old.writer(15_000_000).expect("writer");
            w.add_document(doc!(hash => "old1", text => "stored text"))
                .expect("add");
            w.commit().expect("commit");
        }
        let idx = SearchIndex::open_or_create(dir.path()).expect("a stale index must reopen");
        assert!(idx.was_rebuilt());
        assert_eq!(idx.indexed_hashes().expect("hashes").len(), 0);
        idx.index_document("new1", "b.txt", "fresh wording")
            .expect("index");
        assert_eq!(idx.search("fresh", 10).expect("search").hits.len(), 1);
    }

    /// Slice C: an index whose files are damaged is wiped and rebuilt instead
    /// of stopping the archive from starting.
    #[test]
    fn a_corrupt_index_is_rebuilt_empty() {
        let dir = tempfile::tempdir().expect("tempdir");
        SearchIndex::open_or_create(dir.path())
            .expect("first open")
            .index_document("aa11", "a.txt", "kept")
            .expect("index");
        std::fs::write(dir.path().join("meta.json"), b"{ not json").expect("corrupt");
        let idx = SearchIndex::open_or_create(dir.path()).expect("a corrupt index must reopen");
        assert!(idx.was_rebuilt());
        assert_eq!(idx.indexed_hashes().expect("hashes").len(), 0);
        idx.index_document("bb22", "b.txt", "after rebuild")
            .expect("index");
        assert_eq!(idx.search("rebuild", 10).expect("search").hits.len(), 1);
    }

    /// A current-schema index is reopened as is -- the silence half of the
    /// rebuild rule.
    #[test]
    fn a_current_schema_index_is_not_rebuilt() {
        let dir = tempfile::tempdir().expect("tempdir");
        SearchIndex::open_or_create(dir.path())
            .expect("first open")
            .index_document("aa11", "a.txt", "kept")
            .expect("index");
        let idx = SearchIndex::open_or_create(dir.path()).expect("reopen");
        assert!(!idx.was_rebuilt());
        assert_eq!(
            idx.indexed_hashes().expect("hashes"),
            vec!["aa11".to_string()]
        );
    }

    /// German inflection reaches the German stem field: the plural finds a
    /// document that only has the singular. The plain `text` field alone
    /// cannot do this (`rechnungen` != `rechnung`).
    #[test]
    fn a_german_plural_finds_its_singular() {
        let (_dir, idx) = index();
        idx.index_document("de01", "a.pdf", "Die Rechnung vom Mai")
            .expect("index");
        let hits = idx.search("Rechnungen", 10).expect("search").hits;
        assert_eq!(hits.len(), 1, "German plural must match the singular");
        assert_eq!(hits[0].hash_hex, "de01");
    }

    /// The English half of the same rule.
    #[test]
    fn an_english_plural_finds_its_singular() {
        let (_dir, idx) = index();
        idx.index_document("en01", "a.pdf", "one invoice attached")
            .expect("index");
        let hits = idx.search("invoices", 10).expect("search").hits;
        assert_eq!(hits.len(), 1, "English plural must match the singular");
    }

    /// The silence twin: stemming widens a word to its own family, not to
    /// unrelated words. A stem field that matched everything would pass the
    /// two tests above and fail this one.
    #[test]
    fn stemming_does_not_match_unrelated_words() {
        let (_dir, idx) = index();
        idx.index_document("de01", "a.pdf", "Die Rechnung vom Mai")
            .expect("index");
        assert!(idx.search("Vertrag", 10).expect("search").hits.is_empty());
        assert!(idx.search("contracts", 10).expect("search").hits.is_empty());
    }

    /// A stemmed match is highlighted: the snippet marks the surface word the
    /// query reached through its stem, not nothing.
    #[test]
    fn a_stemmed_match_is_highlighted() {
        let (_dir, idx) = index();
        let text = "one invoice attached";
        idx.index_document("en01", "a.pdf", text).expect("index");
        let results = idx.search("invoices", 10).expect("search");
        assert!(
            results.snippet_html(text).contains("<b>invoice</b>"),
            "{}",
            results.snippet_html(text)
        );
    }

    /// A query that mixes an exact term with a stem-only term must still mark
    /// the stem match. The plain field highlights only `paid`; the English
    /// field highlights `invoice` and `paid`. Taking the first generator that
    /// highlights anything would return the plain snippet and hide `invoice`.
    #[test]
    fn a_stem_match_is_highlighted_beside_an_exact_match() {
        let (_dir, idx) = index();
        let text = "The invoice was paid";
        idx.index_document("en01", "a.pdf", text).expect("index");
        let results = idx.search("invoices paid", 10).expect("search");
        let html = results.snippet_html(text);
        assert!(html.contains("<b>invoice</b>"), "{html}");
        assert!(html.contains("<b>paid</b>"), "{html}");
    }

    /// Analyzers are not persisted by Tantivy; they are registered on every
    /// open. A reopened index must still stem, or a restart would silently
    /// fall back to unknown-tokenizer errors or exact matching.
    #[test]
    fn a_reopened_index_still_stems() {
        let dir = tempfile::tempdir().expect("tempdir");
        SearchIndex::open_or_create(dir.path())
            .expect("first open")
            .index_document("de01", "a.pdf", "Die Rechnung vom Mai")
            .expect("index");
        let idx = SearchIndex::open_or_create(dir.path()).expect("reopen");
        assert_eq!(idx.search("Rechnungen", 10).expect("search").hits.len(), 1);
    }

    /// Cross-language collisions stay out (review on #102): English stemming
    /// of German text would turn the article `die` into a match for `died`.
    /// A German document is indexed for German only, so the English query
    /// reaches nothing in it.
    #[test]
    fn an_english_query_does_not_reach_german_function_words() {
        let (_dir, idx) = index();
        idx.index_document("de01", "a.pdf", "Die Rechnung vom Mai und die Mahnung")
            .expect("index");
        assert!(idx.search("died", 10).expect("search").hits.is_empty());
        // ...while the German family still matches it.
        assert_eq!(idx.search("Rechnungen", 10).expect("search").hits.len(), 1);
    }

    /// The reverse direction: an English document is not stemmed as German.
    #[test]
    fn a_german_query_does_not_reach_english_stems() {
        let (_dir, idx) = index();
        idx.index_document(
            "en01",
            "a.pdf",
            "The invoice was paid and the receipt is attached",
        )
        .expect("index");
        assert_eq!(idx.search("invoices", 10).expect("search").hits.len(), 1);
        assert_eq!(
            stem_languages_for("The invoice was paid and the receipt is attached"),
            [true, false]
        );
    }

    /// A text with no function words in either language (a bare keyword
    /// list, a filename-like line) cannot be attributed, so it is indexed for
    /// every language rather than for none.
    #[test]
    fn a_text_without_function_words_is_indexed_for_every_language() {
        assert_eq!(stem_languages_for("Rechnung invoice 2026"), [true, true]);
        let (_dir, idx) = index();
        idx.index_document("xx01", "a.pdf", "Rechnung invoice 2026")
            .expect("index");
        assert_eq!(idx.search("Rechnungen", 10).expect("search").hits.len(), 1);
        assert_eq!(idx.search("invoices", 10).expect("search").hits.len(), 1);
    }

    /// Controlled ranking falsifier: does the number of equivalent indexed
    /// lenses change a document's score?
    ///
    /// Both documents carry the same source text, the same filename, the same
    /// plain `text` field and the same `text_en` field. Doc B additionally
    /// carries `text_de`. The token `alpha` analyzes to `alpha` in every
    /// lens (asserted below), so the extra field shows the same single
    /// observation again -- nothing more. The documents are written directly
    /// through the writer to bypass [`stem_languages_for`]: routing a document
    /// differently would require changing its text, which would change its
    /// length, stopword counts and BM25 statistics.
    ///
    /// Measured: A = 0.364643, B = 0.856554. The query parser joins the
    /// fields as optional clauses, and their BM25 scores are summed.
    /// A = 2 x ln(1.2) (`text` + `text_en`, df 2 of 2); B adds the `text_de`
    /// term, ln(2) x 0.70968 (df 1, average field length 0.5). So the same
    /// observation counts once per lens it is visible through, and a sparser
    /// lens counts for more. Equivalent lenses should combine as alternative
    /// readings (MAX-like), not as independent relevance evidence.
    ///
    /// This test PINS THE KNOWN VIOLATION; it does not endorse it. A ranking
    /// change that combines equivalent lenses as alternatives makes it fail,
    /// and it must then be re-pinned to equal scores.
    #[test]
    fn equivalent_lens_multiplicity_currently_adds_score() {
        let token = "alpha";
        for (_, _, language) in STEM_LANGUAGES {
            let mut analyzer = stem_analyzer(language);
            let mut stream = analyzer.token_stream(token);
            let mut out = Vec::new();
            while let Some(t) = stream.next() {
                out.push(t.text.clone());
            }
            assert_eq!(out, [token], "{language:?} must preserve {token}");
        }

        let (_dir, idx) = index();
        assert_eq!(idx.tokenize_text(token).expect("tokenize"), [token]);
        let [en, de] = idx.fields.text_stem;
        {
            let mut slot = idx.writer.lock().expect("writer");
            let w = slot.as_mut().expect("writer");
            w.add_document(doc!(
                idx.fields.hash => "docA",
                idx.fields.filename => "doc.pdf",
                idx.fields.text => token,
                en => token,
            ))
            .expect("add A");
            w.add_document(doc!(
                idx.fields.hash => "docB",
                idx.fields.filename => "doc.pdf",
                idx.fields.text => token,
                en => token,
                de => token,
            ))
            .expect("add B");
            w.commit().expect("commit");
        }
        idx.reader.reload().expect("reload");

        let hits = idx.search(token, 10).expect("search").hits;
        let score = |h: &str| {
            hits.iter()
                .find(|x| x.hash_hex == h)
                .map(|x| x.score)
                .expect("both documents match")
        };
        let (a, b) = (score("docA"), score("docB"));
        // Doc A alone already sums two equivalent lenses.
        assert!((a - 2.0 * 1.2f32.ln()).abs() < 1e-4, "A = {a}");
        // The extra equivalent lens raises B above A.
        assert!(b > a + 0.4, "A = {a}, B = {b}");
    }

    /// A failed batch leaves nothing behind: a later document's commit does not
    /// bring it in, and indexing works again once the directory does.
    /// Disable: keep the writer after a failure in `apply_batch`.
    #[test]
    fn a_failed_batch_leaves_nothing_for_the_next_commit() {
        let parent = tempfile::tempdir().expect("tempdir");
        let (dir, away) = (parent.path().join("index"), parent.path().join("away"));
        let idx = SearchIndex::open_or_create(&dir).expect("open_or_create");
        idx.index_document("a", "a.png", "first apple")
            .expect("index");
        std::fs::rename(&dir, &away).expect("take the directory away");
        assert!(idx.index_document("b", "b.png", "second banana").is_err());
        assert!(idx.index_document("a", "a.png", "other cherry").is_err());
        std::fs::rename(&away, &dir).expect("bring it back");
        idx.index_document("c", "c.png", "third damson")
            .expect("indexing works again");
        let mut held = idx.indexed_hashes().expect("hashes");
        held.sort();
        assert_eq!(held, ["a", "c"]);
        assert_eq!(idx.search("apple", 10).expect("search").hits.len(), 1);
    }

    /// A batch whose reload fails is still written: it succeeds, searching says
    /// it cannot answer instead of answering from before it, and the next
    /// search that can reload finds it.
    /// Disable: return the reload error from `apply_batch`, or clear `stale`
    /// before the reload in `searcher`.
    #[test]
    fn a_failed_reload_is_repeated_at_the_next_search() {
        let (_dir, idx) = index();
        idx.reload_fails.store(true, Ordering::Relaxed);
        idx.index_document("a", "a.png", "first apple")
            .expect("committed");
        assert!(idx.search("apple", 10).is_err());
        assert!(idx.indexed_hashes().is_err());
        idx.reload_fails.store(false, Ordering::Relaxed);
        assert_eq!(idx.search("apple", 10).expect("search").hits.len(), 1);
    }

    /// A search that starts while another one repeats a failed reload waits for
    /// it, instead of answering from before the batch.
    /// Disable: release the `stale` lock before the reload in `searcher`.
    #[test]
    fn a_search_waits_for_a_reload_in_progress() {
        let (_dir, idx) = index();
        idx.reload_fails.store(true, Ordering::Relaxed);
        idx.index_document("a", "a.png", "first apple")
            .expect("committed");
        idx.reload_fails.store(false, Ordering::Relaxed);
        let begun = idx.reloads.load(Ordering::SeqCst);
        let gate = idx.reload_gate.lock().expect("gate");
        std::thread::scope(|s| {
            let hits = || idx.search("apple", 10).map(|r| r.hits.len());
            let first = s.spawn(hits);
            while idx.reloads.load(Ordering::SeqCst) == begun {
                assert!(!first.is_finished(), "searched without a reload");
                std::thread::yield_now();
            }
            let second = s.spawn(hits);
            std::thread::sleep(std::time::Duration::from_millis(200));
            assert!(!second.is_finished(), "answered during the reload");
            drop(gate);
            assert_eq!(first.join().expect("first").expect("search"), 1);
            assert_eq!(second.join().expect("second").expect("search"), 1);
        });
    }
}
