//! The collection API: contracts, docs and wiki pages, for a service calling
//! on a user's behalf (report-rs `RPT-DOCSTORE-1`, with that user's token).
//!
//! # Who may do what
//!
//! A collection's readers and writers come from the customer policy's
//! version 2 grants ([`CustomerPolicy::scope_in`]): a grant names one
//! collection and says `read` or `write`. Nothing else opens a collection: an
//! archive grant on a customer gives none of that customer's contracts, and
//! without a policy this API answers 403, as the per-customer archive API does.
//!
//! A contract belongs to one customer. Docs and wiki pages belong to none, so
//! only a `"*"` grant reaches them.
//!
//! Out of scope looks exactly like absent: a document of another collection,
//! of a customer outside the caller's grants, or in the trash, answers the same
//! 404 as an unknown hash. The archive pages never show these documents
//! (`routes::filter_scoped`), and this API never shows archive documents.
//!
//! # Search filters after ranking, over every match
//!
//! The search index holds no access facts (no collection, no customer): a
//! stale index entry must never decide who sees a document. A query therefore
//! takes every match ([`tesseract_paperless::search::SearchIndex::search_every_match`]),
//! keeps those the caller may read by the metadata tables, and cuts the page
//! afterwards, so a permitted hit is never pushed out by forbidden ones.
//!
//! Responses carry metadata and paths; the text stays out, as in `api.rs`.
//!
//! # Versions
//!
//! A saved edit is a new document (the archive is content-addressed) linked to
//! the one it replaced (`archive_meta::collections`). Lists and searches show
//! each document's newest version only; every version stays readable by its
//! hash. A save names the version it was based on in its path; if another save
//! landed on that version first, the answer is 409 with the current head, so
//! two people editing the same document never overwrite each other silently.
//!
//! # Cold store choice
//!
//! The customer policy names the cold stores a collection may use
//! ([`crate::customers::CustomerPolicy::cold_stores`]); `…/cold` shows them and
//! the current choice, and lets a caller who may write EVERY document of the
//! collection (an operator or admin, never a per-customer service manager) pick
//! one or clear it. The choice is recorded with who made it and when. A store
//! the policy no longer allows stops being used even while still recorded.
//!
//! # Retention and deletion decisions
//!
//! Inside its retention period (`crate::retention`) a document is deleted for
//! good only with a decision on record. `…/deletion-decision` records one: an
//! early deletion by a caller who may change the document (a contract's
//! customer service manager), or a migration override by a caller who may
//! change the whole collection (an admin). It records who (subject and role
//! grants), when, the kind and the reason, and the record stays after the
//! document is gone; `…/deletion-decisions` lists them. Recording a decision
//! deletes nothing; `…/documents/:hash/delete` then deletes the document for
//! good, and refuses (409) while its retention period holds it without one.

// The error side is the complete refusal, built at most once per request.
#![allow(clippy::result_large_err)]

use std::collections::HashMap;
use std::sync::Arc;

use axum::extract::{Json, Multipart, Path, Query, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Extension;
use serde::{Deserialize, Serialize};
use tesseract_paperless::archive_meta::{
    valid_customer_code, Collection, DecisionKind, DeletionDecisionRow, Supersede, Tier,
};
use tesseract_paperless::kv::ContentSha256;
use tesseract_paperless::store::{DocumentRow, StoreError};

use crate::auth::Caller;
use crate::customers::{Need, Scope};
use crate::ingest::{ingest_into, IngestError, IngestOutcome};
use crate::state::{AppState, OcrLang};

/// Most documents one response lists.
pub const MAX_LIMIT: usize = 500;
const DEFAULT_LIMIT: usize = 50;

#[derive(Serialize)]
struct ErrorJson<'a> {
    error: &'a str,
}

pub(crate) fn json<T: Serialize>(status: StatusCode, body: &T) -> Response {
    match serde_json::to_vec(body) {
        Ok(bytes) => (
            status,
            [
                (header::CONTENT_TYPE, "application/json"),
                (header::CACHE_CONTROL, "private, no-store"),
            ],
            bytes,
        )
            .into_response(),
        Err(_) => (StatusCode::INTERNAL_SERVER_ERROR, "serialization failed").into_response(),
    }
}

pub(crate) fn error(status: StatusCode, msg: &str) -> Response {
    json(status, &ErrorJson { error: msg })
}

pub(crate) fn not_found() -> Response {
    error(StatusCode::NOT_FOUND, "no document with this hash")
}

pub(crate) fn read_failed(e: &StoreError) -> Response {
    eprintln!("api_collections: archive read failed: {e}");
    error(StatusCode::INTERNAL_SERVER_ERROR, "archive read failed")
}

/// The collection named in the path. The archive has its own pages and API;
/// this one serves the other collections only.
fn collection_of_path(name: &str) -> Result<Collection, Response> {
    match Collection::parse(name) {
        Some(Collection::Archive) | None => Err(error(
            StatusCode::NOT_FOUND,
            "not a collection (contract, docs or wiki)",
        )),
        Some(c) => Ok(c),
    }
}

/// The caller's scope in `collection` for `need`. Without a policy there is
/// no separation to enforce, so the API refuses (403), as `api.rs` does.
pub(crate) fn scope(
    state: &AppState,
    caller: Option<&Extension<Caller>>,
    collection: Collection,
    need: Need,
) -> Result<Scope, Response> {
    let Some(policy) = &state.policy else {
        return Err(error(
            StatusCode::FORBIDDEN,
            "the archive has no customer policy, so it serves no collections",
        ));
    };
    Ok(match caller {
        Some(Extension(c)) => policy.scope_in(&c.grants, collection, need),
        None => Scope::Customers(Default::default()),
    })
}

/// Whether a document of `collection` is filed under a customer: contracts
/// always, docs and wiki pages never.
fn takes_customer(collection: Collection) -> bool {
    collection == Collection::Contract
}

#[derive(Serialize)]
pub(crate) struct DocumentJson {
    hash: String,
    collection: &'static str,
    customer: Option<String>,
    filename: Option<String>,
    mime: String,
    page_count: u16,
    ingested_at_unix_ms: i64,
    /// Path of the original file, relative to the archive's origin.
    original: String,
}

impl DocumentJson {
    pub(crate) fn new(row: DocumentRow, collection: Collection, customer: Option<String>) -> Self {
        Self {
            original: format!(
                "/api/v1/collections/{}/documents/{}/original",
                collection.as_str(),
                row.content_sha256_hex
            ),
            hash: row.content_sha256_hex,
            collection: collection.as_str(),
            customer,
            filename: row.filename,
            mime: row.mime,
            page_count: row.page_count,
            ingested_at_unix_ms: row.ingested_at_unix_ms,
        }
    }
}

#[derive(Serialize)]
struct ListJson {
    collection: &'static str,
    /// Every document the caller may read here (after `customer`), not only
    /// those in `documents`.
    total: usize,
    documents: Vec<DocumentJson>,
}

/// The heads of `collection` the caller may read (older versions are left
/// out), with their customer, not in the trash. One read per metadata table.
async fn readable(
    state: &AppState,
    scope: &Scope,
    collection: Collection,
    customer: Option<&str>,
) -> Result<HashMap<String, Option<String>>, StoreError> {
    let meta = state.store.meta();
    let collections = meta.collections().await?;
    let customers = meta.customers().await?;
    let trashed = meta.trashed().await?;
    let superseded = meta.superseded().await?;
    Ok(collections
        .into_iter()
        .filter(|(h, c)| *c == collection && !trashed.contains_key(h) && !superseded.contains(h))
        .map(|(h, _)| {
            let c = customers.get(&h).cloned();
            (h, c)
        })
        .filter(|(_, c)| scope.covers(c.as_deref()))
        .filter(|(_, c)| customer.is_none_or(|want| c.as_deref() == Some(want)))
        .collect())
}

#[derive(Deserialize)]
pub(crate) struct ListQuery {
    limit: Option<usize>,
    customer: Option<String>,
}

fn customer_filter(q: Option<&str>) -> Result<Option<&str>, Response> {
    match q.map(str::trim).filter(|c| !c.is_empty()) {
        None => Ok(None),
        Some(c) if valid_customer_code(c) => Ok(Some(c)),
        Some(_) => Err(error(StatusCode::BAD_REQUEST, "not a customer code")),
    }
}

/// `GET /api/v1/collections/:collection/documents?customer=K01&limit=N`:
/// the documents the caller may read, newest first.
pub(crate) async fn list(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path(name): Path<String>,
    Query(q): Query<ListQuery>,
) -> Response {
    let collection = match collection_of_path(&name) {
        Ok(c) => c,
        Err(r) => return r,
    };
    let scope = match scope(&state, caller.as_ref(), collection, Need::Read) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let customer = match customer_filter(q.customer.as_deref()) {
        Ok(c) => c,
        Err(r) => return r,
    };
    let limit = q.limit.unwrap_or(DEFAULT_LIMIT).clamp(1, MAX_LIMIT);
    let read = async {
        let hashes = readable(&state, &scope, collection, customer).await?;
        let mut rows = Vec::with_capacity(hashes.len());
        for (h, c) in hashes {
            // A metadata row without its document is an orphan the next start
            // sweeps; it is not listed.
            if let Some(row) = state.store.get(&h).await? {
                rows.push((row, c));
            }
        }
        Ok::<_, StoreError>(rows)
    };
    let mut rows = match read.await {
        Ok(r) => r,
        Err(e) => return read_failed(&e),
    };
    rows.sort_by(|(a, _), (b, _)| {
        b.ingested_at_unix_ms
            .cmp(&a.ingested_at_unix_ms)
            .then_with(|| a.content_sha256_hex.cmp(&b.content_sha256_hex))
    });
    let total = rows.len();
    let documents = rows
        .into_iter()
        .take(limit)
        .map(|(row, c)| DocumentJson::new(row, collection, c))
        .collect();
    json(
        StatusCode::OK,
        &ListJson {
            collection: collection.as_str(),
            total,
            documents,
        },
    )
}

#[derive(Deserialize)]
pub(crate) struct SearchQuery {
    q: String,
    limit: Option<usize>,
    customer: Option<String>,
}

#[derive(Serialize)]
struct SearchJson {
    collection: &'static str,
    /// Matches the caller may read, not only those in `documents`.
    total: usize,
    /// Best match first.
    documents: Vec<DocumentJson>,
}

/// `GET /api/v1/collections/:collection/search?q=...&customer=K01&limit=N`:
/// full-text search over the documents the caller may read, best match first.
pub(crate) async fn search(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path(name): Path<String>,
    Query(q): Query<SearchQuery>,
) -> Response {
    let collection = match collection_of_path(&name) {
        Ok(c) => c,
        Err(r) => return r,
    };
    let scope = match scope(&state, caller.as_ref(), collection, Need::Read) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let customer = match customer_filter(q.customer.as_deref()) {
        Ok(c) => c,
        Err(r) => return r,
    };
    let query = q.q.trim().to_string();
    if query.is_empty() {
        return error(StatusCode::BAD_REQUEST, "an empty query matches nothing");
    }
    let limit = q.limit.unwrap_or(DEFAULT_LIMIT).clamp(1, MAX_LIMIT);
    let mut allowed = match readable(&state, &scope, collection, customer).await {
        Ok(a) => a,
        Err(e) => return read_failed(&e),
    };
    // Every match, then the filter: a top-N cut before it could drop a hit the
    // caller may read in favour of hits it may not.
    let st = state.clone();
    let results =
        match tokio::task::spawn_blocking(move || st.search.search_every_match(&query)).await {
            Ok(Ok(r)) => r,
            Ok(Err(e)) => return error(StatusCode::BAD_REQUEST, &format!("search: {e}")),
            Err(_) => return error(StatusCode::INTERNAL_SERVER_ERROR, "search task failed"),
        };
    let mut found = Vec::new();
    for hit in &results.hits {
        let Some(c) = allowed.remove(&hit.hash_hex) else {
            continue;
        };
        match state.store.get(&hit.hash_hex).await {
            Ok(Some(row)) => found.push(DocumentJson::new(row, collection, c)),
            Ok(None) => {}
            Err(e) => return read_failed(&e),
        }
    }
    let total = found.len();
    found.truncate(limit);
    json(
        StatusCode::OK,
        &SearchJson {
            collection: collection.as_str(),
            total,
            documents: found,
        },
    )
}

/// `GET /api/v1/collections/:collection/documents/:hash/original`: the
/// uploaded file, to a caller who may read it.
pub(crate) async fn original(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path((name, hash)): Path<(String, String)>,
) -> Response {
    let collection = match collection_of_path(&name) {
        Ok(c) => c,
        Err(r) => return r,
    };
    let scope = match scope(&state, caller.as_ref(), collection, Need::Read) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let Some(key) = ContentSha256::from_hex(&hash) else {
        return not_found();
    };
    // Under the hash lock, so the file served belongs to the document whose
    // collection and customer were checked (as `routes::load_original_in`).
    let held = state.hash_lock(&key).lock_owned().await;
    let visible = async {
        let meta = state.store.meta();
        if meta.collection_of(&hash).await? != collection || meta.is_trashed(&hash).await? {
            return Ok(None);
        }
        let customer = meta.customer_of(&hash).await?;
        if !scope.covers(customer.as_deref()) {
            return Ok(None);
        }
        state.store.get(&hash).await
    };
    // A failed read answers 404 too, so it never tells a document the caller
    // may not see from an unknown one.
    let Ok(Some(row)) = visible.await else {
        return not_found();
    };
    // Local first, else a cold placement, checked against the hash
    // (`cold.rs`); still under the hash lock.
    let read = crate::cold::original_bytes(&state, &key).await;
    drop(held);
    match read {
        Ok(Some(bytes)) => crate::routes::original_response(&row, bytes, &hash),
        Ok(None) => error(
            StatusCode::NOT_FOUND,
            "the original of this document is not available",
        ),
        Err(e) => {
            eprintln!("api_collections: original read failed: {e}");
            error(StatusCode::INTERNAL_SERVER_ERROR, "original read failed")
        }
    }
}

#[derive(Serialize)]
struct UploadJson {
    hash: String,
    collection: &'static str,
    customer: Option<String>,
    /// `"stored"` for a new document, `"duplicate"` when the collection
    /// already held these bytes.
    outcome: &'static str,
    original: String,
}

/// `POST /api/v1/collections/:collection/documents` (multipart: `file`, and
/// `customer` for a contract, optional `ocr_lang` `deu`/`eng`, optional `path`
/// to place the document in the wiki, which needs `write` on `wiki`): file a
/// document.
/// Recognition runs before the answer, so a large PDF takes its time.
pub(crate) async fn upload(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path(name): Path<String>,
    mut multipart: Multipart,
) -> Response {
    let collection = match collection_of_path(&name) {
        Ok(c) => c,
        Err(r) => return r,
    };
    let scope = match scope(&state, caller.as_ref(), collection, Need::Write) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let mut file: Option<(Vec<u8>, Option<String>)> = None;
    let mut customer: Option<String> = None;
    let mut lang = OcrLang::default();
    let mut wiki_path: Option<String> = None;
    loop {
        match multipart.next_field().await {
            Ok(Some(field)) => match field.name().unwrap_or_default() {
                "file" => {
                    let filename = field.file_name().map(str::to_string);
                    match field.bytes().await {
                        Ok(b) if !b.is_empty() => file = Some((b.to_vec(), filename)),
                        Ok(_) => {}
                        Err(_) => return error(StatusCode::BAD_REQUEST, "upload read error"),
                    }
                }
                "customer" => {
                    if let Ok(t) = field.text().await {
                        let t = t.trim();
                        if !t.is_empty() {
                            customer = Some(t.to_string());
                        }
                    }
                }
                "ocr_lang" => {
                    let Some(l) = field.text().await.ok().and_then(|t| OcrLang::parse(&t)) else {
                        return error(StatusCode::BAD_REQUEST, "ocr_lang must be deu or eng");
                    };
                    lang = l;
                }
                "path" => {
                    let raw = field.text().await.unwrap_or_default();
                    if !raw.trim().is_empty() {
                        let Some(p) = tesseract_paperless::archive_meta::normalize_wiki_path(&raw)
                        else {
                            return error(StatusCode::BAD_REQUEST, "not a wiki path");
                        };
                        wiki_path = Some(p);
                    }
                }
                _ => {}
            },
            Ok(None) => break,
            Err(_) => return error(StatusCode::BAD_REQUEST, "malformed upload"),
        }
    }
    let Some((bytes, filename)) = file else {
        return error(StatusCode::BAD_REQUEST, "a file is required");
    };
    // Checked before anything is stored, so a refused placement files nothing.
    if wiki_path.is_some() {
        match crate::api_wiki::may_place(&state, caller.as_ref()) {
            Ok(true) => {}
            Ok(false) => return error(StatusCode::FORBIDDEN, "you may not edit the wiki"),
            Err(r) => return r,
        }
    }
    match (takes_customer(collection), customer.as_deref()) {
        (true, None) => {
            return error(StatusCode::BAD_REQUEST, "a contract needs its customer");
        }
        (true, Some(c)) if !valid_customer_code(c) => {
            return error(StatusCode::BAD_REQUEST, "not a customer code");
        }
        (false, Some(_)) => {
            return error(
                StatusCode::BAD_REQUEST,
                "docs and wiki pages belong to no customer",
            );
        }
        _ => {}
    }
    if !scope.covers(customer.as_deref()) {
        return error(
            StatusCode::FORBIDDEN,
            "you cannot file documents here for this customer",
        );
    }
    let mime = if crate::ingest::is_pdf(&bytes) {
        "application/pdf"
    } else {
        "application/octet-stream"
    };
    let outcome = ingest_into(
        &state,
        bytes,
        filename,
        mime,
        collection,
        customer.as_deref(),
        &scope,
        lang,
    )
    .await;
    let (hash, outcome) = match outcome {
        Ok(IngestOutcome::Stored { hash_hex, .. }) => (hash_hex, "stored"),
        Ok(IngestOutcome::Duplicate { hash_hex, .. }) => (hash_hex, "duplicate"),
        // Bytes already held elsewhere (another collection or a customer the
        // caller cannot see) or in the trash: nothing changed.
        Err(IngestError::Hidden | IngestError::Trashed) => {
            return error(
                StatusCode::CONFLICT,
                "the archive already holds this file where you cannot file it",
            );
        }
        Err(
            e @ (IngestError::Decode(_)
            | IngestError::TooManyPages { .. }
            | IngestError::Recognize(_)
            | IngestError::Convert(_)),
        ) => {
            return error(StatusCode::UNPROCESSABLE_ENTITY, &e.to_string());
        }
        Err(e) => {
            eprintln!("api_collections: upload failed: {e}");
            return error(StatusCode::INTERNAL_SERVER_ERROR, "upload failed");
        }
    };
    if let Some(path) = wiki_path.as_deref() {
        let placed = state
            .store
            .meta()
            .set_wiki_place(&hash, Some(path), crate::ingest::now_unix_ms())
            .await;
        if let Err(e) = placed {
            // The document is filed; only its place is missing, and the
            // answer says so rather than reporting the upload as failed.
            eprintln!("api_collections: wiki place failed: {e}");
            return error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "the file was stored but could not be placed in the wiki",
            );
        }
        state.replicate_metadata();
    }
    json(
        StatusCode::OK,
        &UploadJson {
            original: format!(
                "/api/v1/collections/{}/documents/{hash}/original",
                collection.as_str()
            ),
            hash,
            collection: collection.as_str(),
            customer,
            outcome,
        },
    )
}

/// Whether the caller's `scope` may reach `hash` in `collection`: the
/// document is there, not in the trash, and its customer is covered. Returns
/// its customer. A failed read answers `None`, as an unknown hash does.
async fn reachable(
    state: &AppState,
    scope: &Scope,
    collection: Collection,
    hash: &str,
) -> Option<Option<String>> {
    let meta = state.store.meta();
    if meta.collection_of(hash).await.ok()? != collection || meta.is_trashed(hash).await.ok()? {
        return None;
    }
    let customer = meta.customer_of(hash).await.ok()?;
    scope.covers(customer.as_deref()).then_some(customer)
}

/// As [`reachable`], but a document in the trash counts too: retention and
/// deletion decisions are about the permanent delete, which happens from the
/// trash.
async fn reachable_or_trashed(
    state: &AppState,
    scope: &Scope,
    collection: Collection,
    hash: &str,
) -> Option<Option<String>> {
    let meta = state.store.meta();
    if meta.collection_of(hash).await.ok()? != collection {
        return None;
    }
    let customer = meta.customer_of(hash).await.ok()?;
    scope.covers(customer.as_deref()).then_some(customer)
}

#[derive(Serialize)]
struct VersionsJson {
    collection: &'static str,
    /// Newest first; the first is the head.
    versions: Vec<String>,
}

/// `GET /api/v1/collections/:collection/documents/:hash/versions`: every
/// version of the document `hash` belongs to, newest first.
pub(crate) async fn versions(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path((name, hash)): Path<(String, String)>,
) -> Response {
    let collection = match collection_of_path(&name) {
        Ok(c) => c,
        Err(r) => return r,
    };
    let scope = match scope(&state, caller.as_ref(), collection, Need::Read) {
        Ok(s) => s,
        Err(r) => return r,
    };
    if ContentSha256::from_hex(&hash).is_none()
        || reachable(&state, &scope, collection, &hash).await.is_none()
    {
        return not_found();
    }
    match state.store.meta().versions_of(&hash).await {
        Ok(versions) => json(
            StatusCode::OK,
            &VersionsJson {
                collection: collection.as_str(),
                versions,
            },
        ),
        Err(e) => read_failed(&e),
    }
}

#[derive(Serialize)]
struct SaveJson {
    /// The head after the save.
    hash: String,
    /// The version the save was based on.
    supersedes: String,
    /// `"saved"`, or `"unchanged"` when the bytes are the base's own.
    outcome: &'static str,
    original: String,
}

#[derive(Serialize)]
struct StaleJson<'a> {
    error: &'a str,
    /// The current newest version: load it, then save again.
    head: String,
}

/// `POST /api/v1/collections/:collection/documents/:hash/versions` (multipart
/// `file`, optional `ocr_lang`): save a new version of the document `hash`,
/// which must be its newest version. The new version keeps the base's
/// collection and customer. 409 with the current head when another save
/// landed first; 409 when the bytes are already another document.
pub(crate) async fn save_version(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path((name, base)): Path<(String, String)>,
    mut multipart: Multipart,
) -> Response {
    let collection = match collection_of_path(&name) {
        Ok(c) => c,
        Err(r) => return r,
    };
    let scope = match scope(&state, caller.as_ref(), collection, Need::Write) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let Some(base_key) = ContentSha256::from_hex(&base) else {
        return not_found();
    };
    let mut file: Option<(Vec<u8>, Option<String>)> = None;
    let mut lang = OcrLang::default();
    loop {
        match multipart.next_field().await {
            Ok(Some(field)) => match field.name().unwrap_or_default() {
                "file" => {
                    let filename = field.file_name().map(str::to_string);
                    match field.bytes().await {
                        Ok(b) if !b.is_empty() => file = Some((b.to_vec(), filename)),
                        Ok(_) => {}
                        Err(_) => return error(StatusCode::BAD_REQUEST, "upload read error"),
                    }
                }
                "ocr_lang" => {
                    let Some(l) = field.text().await.ok().and_then(|t| OcrLang::parse(&t)) else {
                        return error(StatusCode::BAD_REQUEST, "ocr_lang must be deu or eng");
                    };
                    lang = l;
                }
                _ => {}
            },
            Ok(None) => break,
            Err(_) => return error(StatusCode::BAD_REQUEST, "malformed upload"),
        }
    }
    let Some((bytes, filename)) = file else {
        return error(StatusCode::BAD_REQUEST, "a file is required");
    };
    let original = |h: &str| {
        format!(
            "/api/v1/collections/{}/documents/{h}/original",
            collection.as_str()
        )
    };
    // Held from the head check to the link, so two saves from the same base
    // are serialized here and the second sees the first's head. Taken before
    // ingest, which locks only the NEW hash; the same bytes as the base are
    // answered below without ingesting, so the two locks never coincide.
    let _base_held = state.hash_lock(&base_key).lock_owned().await;
    let Some(customer) = reachable(&state, &scope, collection, &base).await else {
        // A caller who may read the document but not write it is told so; one
        // who may not even read it learns nothing (the same 404 as an unknown
        // hash).
        let reader = match self::scope(&state, caller.as_ref(), collection, Need::Read) {
            Ok(read) => reachable(&state, &read, collection, &base).await.is_some(),
            Err(_) => false,
        };
        return if reader {
            error(
                StatusCode::FORBIDDEN,
                "you may read this document but not save it",
            )
        } else {
            not_found()
        };
    };
    let new_hash = format!("{:?}", ContentSha256::of(&bytes));
    if new_hash == base {
        return json(
            StatusCode::OK,
            &SaveJson {
                original: original(&base),
                hash: base.clone(),
                supersedes: base,
                outcome: "unchanged",
            },
        );
    }
    match state.store.meta().head_of(&base).await {
        Ok(head) if head != base => {
            return json(
                StatusCode::CONFLICT,
                &StaleJson {
                    error: "another version was saved on top of this one; load the newest and save again",
                    head,
                },
            );
        }
        Ok(_) => {}
        Err(e) => return read_failed(&e),
    }
    let mime = if crate::ingest::is_pdf(&bytes) {
        "application/pdf"
    } else {
        "application/octet-stream"
    };
    match ingest_into(
        &state,
        bytes,
        filename,
        mime,
        collection,
        customer.as_deref(),
        &scope,
        lang,
    )
    .await
    {
        Ok(IngestOutcome::Stored { .. }) => {}
        // The bytes are already a document: linking it as this one's next
        // version would join two unrelated documents.
        Ok(IngestOutcome::Duplicate { .. }) | Err(IngestError::Hidden | IngestError::Trashed) => {
            return error(
                StatusCode::CONFLICT,
                "the archive already holds this file as another document",
            );
        }
        Err(
            e @ (IngestError::Decode(_)
            | IngestError::TooManyPages { .. }
            | IngestError::Recognize(_)
            | IngestError::Convert(_)),
        ) => return error(StatusCode::UNPROCESSABLE_ENTITY, &e.to_string()),
        Err(e) => {
            eprintln!("api_collections: save failed: {e}");
            return error(StatusCode::INTERNAL_SERVER_ERROR, "save failed");
        }
    }
    let now = crate::ingest::now_unix_ms();
    match state
        .store
        .meta()
        .supersede(&base, &new_hash, collection, now)
        .await
    {
        Ok(Supersede::Done) => {
            // The new version stands where its base stood in the wiki. On a
            // failure the save stands and the version is only unplaced.
            if let Err(e) = state.store.meta().carry_wiki_place(&base, &new_hash).await {
                eprintln!("api_collections: wiki place not carried: {e}");
            }
            state.replicate_metadata();
            json(
                StatusCode::OK,
                &SaveJson {
                    original: original(&new_hash),
                    hash: new_hash,
                    supersedes: base,
                    outcome: "saved",
                },
            )
        }
        // Unreachable while every save holds the base lock; reported, not
        // hidden, if a writer outside this API ever races it. The new bytes
        // stay archived as a document of their own.
        Ok(Supersede::NotHead { head }) => json(
            StatusCode::CONFLICT,
            &StaleJson {
                error:
                    "another version was saved on top of this one; load the newest and save again",
                head,
            },
        ),
        Ok(Supersede::BaseOutside) => not_found(),
        Err(e) => read_failed(&e),
    }
}

/// A scope as JSON: `"*"` for every customer (and documents with none), else
/// the customer codes.
fn scope_json(scope: &Scope) -> serde_json::Value {
    match scope {
        Scope::All => serde_json::Value::from("*"),
        Scope::Customers(set) => serde_json::Value::from(set.iter().cloned().collect::<Vec<_>>()),
    }
}

/// `GET /api/v1/collections/:collection/access`: what the caller may read and
/// write here, so a calling service can show or hide a page and its upload
/// without keeping a copy of the policy. The answer is advice for display; every
/// other route still checks the grants itself.
pub(crate) async fn access(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path(name): Path<String>,
) -> Response {
    let collection = match collection_of_path(&name) {
        Ok(c) => c,
        Err(r) => return r,
    };
    let read = match scope(&state, caller.as_ref(), collection, Need::Read) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let write = match scope(&state, caller.as_ref(), collection, Need::Write) {
        Ok(s) => s,
        Err(r) => return r,
    };
    json(
        StatusCode::OK,
        &serde_json::json!({
            "collection": collection.as_str(),
            "read": scope_json(&read),
            "write": scope_json(&write),
        }),
    )
}

/// The cold store answer: what the policy allows, what is chosen, by whom.
fn cold_json(
    collection: Collection,
    allowed: &[Tier],
    chosen: Option<&tesseract_paperless::archive_meta::ColdChoiceRow>,
) -> serde_json::Value {
    let in_force = chosen.filter(|c| allowed.contains(&c.tier));
    serde_json::json!({
        "collection": collection.as_str(),
        "allowed": allowed.iter().map(|t| t.as_str()).collect::<Vec<_>>(),
        "chosen": in_force.map(|c| c.tier.as_str()),
        "chosen_by": in_force.map(|c| c.chosen_by.as_str()),
        "chosen_at_unix_ms": in_force.map(|c| c.chosen_at_unix_ms),
    })
}

/// `GET /api/v1/collections/:collection/cold`: the cold stores the policy
/// allows this collection and the one chosen, if any. Needs read access to
/// some of the collection.
pub(crate) async fn cold(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path(name): Path<String>,
) -> Response {
    let collection = match collection_of_path(&name) {
        Ok(c) => c,
        Err(r) => return r,
    };
    match scope(&state, caller.as_ref(), collection, Need::Read) {
        Ok(Scope::Customers(set)) if set.is_empty() => {
            return error(StatusCode::FORBIDDEN, "you may not read this collection")
        }
        Ok(_) => {}
        Err(r) => return r,
    }
    let allowed = state
        .policy
        .as_ref()
        .map_or(&[][..], |p| p.cold_stores(collection));
    match state.store.meta().cold_choices().await {
        Ok(choices) => json(
            StatusCode::OK,
            &cold_json(collection, allowed, choices.get(&collection)),
        ),
        Err(e) => read_failed(&e),
    }
}

/// The body of `POST …/cold`: a store's name, or `null` to clear the choice.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ColdBody {
    tier: Option<String>,
}

/// `POST /api/v1/collections/:collection/cold` (JSON `{"tier": "sharepoint"}`
/// or `{"tier": null}`): choose the collection's cold store among those the
/// policy allows, or clear it. Only a caller who may write every document of
/// the collection may choose (403 otherwise); a store the policy does not allow
/// is refused (422).
pub(crate) async fn choose_cold(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path(name): Path<String>,
    Json(body): Json<ColdBody>,
) -> Response {
    let collection = match collection_of_path(&name) {
        Ok(c) => c,
        Err(r) => return r,
    };
    match scope(&state, caller.as_ref(), collection, Need::Write) {
        Ok(Scope::All) => {}
        Ok(Scope::Customers(_)) => {
            return error(
                StatusCode::FORBIDDEN,
                "only a caller who may write the whole collection chooses its cold store",
            )
        }
        Err(r) => return r,
    }
    let Some(Extension(who)) = caller.as_ref() else {
        return error(StatusCode::FORBIDDEN, "sign in to choose a cold store");
    };
    let allowed = state
        .policy
        .as_ref()
        .map_or(&[][..], |p| p.cold_stores(collection));
    let tier = match body.tier.as_deref() {
        None => None,
        Some(t) => match Tier::parse(t).filter(|t| allowed.contains(t)) {
            Some(t) => Some(t),
            None => {
                return error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "the policy does not allow this cold store for this collection",
                )
            }
        },
    };
    let meta = state.store.meta();
    if let Err(e) = meta
        .set_cold_choice(collection, tier, &who.subject, crate::ingest::now_unix_ms())
        .await
    {
        return read_failed(&e);
    }
    state.replicate_metadata();
    match meta.cold_choices().await {
        Ok(choices) => json(
            StatusCode::OK,
            &cold_json(collection, allowed, choices.get(&collection)),
        ),
        Err(e) => read_failed(&e),
    }
}

/// `POST /api/v1/collections/:collection/documents/:hash/free-space`
/// (Speicherplatz freigeben, T-A3e): drop the document's local original once a
/// copy on the `SharePoint` or `OneDrive` drive is confirmed to hold the same
/// bytes ([`crate::cold::free_local`]). Needs write access to the document.
/// The document stays, and opening it reads the copy back. Answers `freed`,
/// `already_free`, or 409 when no copy on the drive could be confirmed (the
/// local original is kept).
pub(crate) async fn free_space(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path((name, hash)): Path<(String, String)>,
) -> Response {
    let collection = match collection_of_path(&name) {
        Ok(c) => c,
        Err(r) => return r,
    };
    let scope = match scope(&state, caller.as_ref(), collection, Need::Write) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let Some(key) = ContentSha256::from_hex(&hash) else {
        return not_found();
    };
    if reachable(&state, &scope, collection, &hash).await.is_none() {
        return not_found();
    }
    match crate::cold::free_local(&state, &key).await {
        Ok(crate::cold::FreeOutcome::Freed) => json(
            StatusCode::OK,
            &serde_json::json!({"hash": hash, "outcome": "freed"}),
        ),
        Ok(crate::cold::FreeOutcome::AlreadyFree) => json(
            StatusCode::OK,
            &serde_json::json!({"hash": hash, "outcome": "already_free"}),
        ),
        Ok(crate::cold::FreeOutcome::NoPersistingCopy) => error(
            StatusCode::CONFLICT,
            "no copy in SharePoint or OneDrive could be confirmed; the local original is kept",
        ),
        Err(e) => {
            eprintln!("api_collections: free space for {hash} failed: {e}");
            error(StatusCode::INTERNAL_SERVER_ERROR, "freeing space failed")
        }
    }
}

fn decision_json(d: &DeletionDecisionRow) -> serde_json::Value {
    serde_json::json!({
        "hash": d.content_sha256_hex,
        "kind": d.kind,
        "collection": d.collection,
        "customer": d.customer,
        "filename": d.filename,
        "actor": d.actor,
        "roles": d.roles,
        "reason": d.reason,
        "decided_at_unix_ms": d.decided_at_unix_ms,
    })
}

/// `GET /api/v1/collections/:collection/documents/:hash/retention`: until when
/// the document is kept (`null` without a period), whether it may be deleted
/// for good now, and its decisions. Needs read access to the document.
pub(crate) async fn retention(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path((name, hash)): Path<(String, String)>,
) -> Response {
    let collection = match collection_of_path(&name) {
        Ok(c) => c,
        Err(r) => return r,
    };
    let scope = match scope(&state, caller.as_ref(), collection, Need::Read) {
        Ok(s) => s,
        Err(r) => return r,
    };
    if ContentSha256::from_hex(&hash).is_none()
        || reachable_or_trashed(&state, &scope, collection, &hash)
            .await
            .is_none()
    {
        return not_found();
    }
    let read = async {
        let Some(row) = state.store.get(&hash).await? else {
            return Ok(None);
        };
        let hold = crate::retention::hold(&state, &hash, crate::ingest::now_unix_ms()).await?;
        let decisions = state.store.meta().deletion_decisions_of(&hash).await?;
        Ok::<_, StoreError>(Some((row, hold, decisions)))
    };
    match read.await {
        Ok(Some((row, hold, decisions))) => json(
            StatusCode::OK,
            &serde_json::json!({
                "hash": hash,
                "collection": collection.as_str(),
                "mode": state.mode.as_str(),
                "retained_until_unix_ms":
                    crate::retention::retained_until(&state, collection, row.ingested_at_unix_ms),
                "deletable": !matches!(hold, crate::retention::Hold::Until(_)),
                "decisions": decisions.iter().map(decision_json).collect::<Vec<_>>(),
            }),
        ),
        Ok(None) => not_found(),
        Err(e) => read_failed(&e),
    }
}

/// The body of `POST …/deletion-decision`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct DecisionBody {
    kind: String,
    reason: String,
}

/// `POST /api/v1/collections/:collection/documents/:hash/deletion-decision`
/// (JSON `{"kind": "early_deletion" | "migration_override", "reason": "…"}`):
/// record a decision that allows deleting the document inside its retention
/// period. An early deletion needs write access to the document, a migration
/// override write access to the whole collection (403 otherwise); a reason is
/// required (422). Deletes nothing.
pub(crate) async fn record_decision(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path((name, hash)): Path<(String, String)>,
    Json(body): Json<DecisionBody>,
) -> Response {
    let collection = match collection_of_path(&name) {
        Ok(c) => c,
        Err(r) => return r,
    };
    let Some(kind) = DecisionKind::parse(body.kind.trim()) else {
        return error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "kind is early_deletion or migration_override",
        );
    };
    let write = match scope(&state, caller.as_ref(), collection, Need::Write) {
        Ok(s) => s,
        Err(r) => return r,
    };
    if ContentSha256::from_hex(&hash).is_none() {
        return not_found();
    }
    let Some(customer) = reachable_or_trashed(&state, &write, collection, &hash).await else {
        return not_found();
    };
    if kind == DecisionKind::MigrationOverride && write != Scope::All {
        return error(
            StatusCode::FORBIDDEN,
            "a migration override needs write access to the whole collection",
        );
    }
    let Some(Extension(who)) = caller.as_ref() else {
        return error(StatusCode::FORBIDDEN, "sign in to record a decision");
    };
    let roles = who
        .grants
        .iter()
        .map(|(org, role)| format!("{org}:{role}"))
        .collect::<Vec<_>>()
        .join(",");
    let meta = state.store.meta();
    let filename = match state.store.get(&hash).await {
        Ok(Some(row)) => row.filename,
        Ok(None) => return not_found(),
        Err(e) => return read_failed(&e),
    };
    match meta
        .record_deletion_decision(
            &hash,
            kind,
            collection,
            customer.as_deref(),
            filename.as_deref(),
            &who.subject,
            &roles,
            &body.reason,
            crate::ingest::now_unix_ms(),
        )
        .await
    {
        Ok(row) => {
            state.replicate_metadata();
            json(StatusCode::OK, &decision_json(&row))
        }
        Err(StoreError::Malformed(m)) => error(StatusCode::UNPROCESSABLE_ENTITY, m),
        Err(e) => read_failed(&e),
    }
}

/// `GET /api/v1/collections/:collection/deletion-decisions`: every decision
/// recorded in this collection for a customer the caller may write (or with
/// none, for a `"*"` writer), its document live or gone, oldest first.
pub(crate) async fn decisions(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path(name): Path<String>,
) -> Response {
    let collection = match collection_of_path(&name) {
        Ok(c) => c,
        Err(r) => return r,
    };
    let write = match scope(&state, caller.as_ref(), collection, Need::Write) {
        Ok(s) => s,
        Err(r) => return r,
    };
    if write == Scope::Customers(Default::default()) {
        return error(
            StatusCode::FORBIDDEN,
            "only a writer of this collection sees its decisions",
        );
    }
    match state.store.meta().all_deletion_decisions().await {
        Ok(mut rows) => {
            rows.retain(|d| {
                d.collection == collection.as_str() && write.covers(d.customer.as_deref())
            });
            rows.sort_by_key(|d| d.decided_at_unix_ms);
            json(
                StatusCode::OK,
                &serde_json::json!({
                    "collection": collection.as_str(),
                    "decisions": rows.iter().map(decision_json).collect::<Vec<_>>(),
                }),
            )
        }
        Err(e) => read_failed(&e),
    }
}

/// `POST /api/v1/collections/:collection/documents/:hash/delete`: delete the
/// document for good (row, search entry, original, S3 copy), in the trash or
/// not. Needs write access to the document. Inside its retention period it is
/// refused (409) unless a deletion decision is on record. The sequence runs in
/// its own task, so a cancelled request still finishes the delete it started.
pub(crate) async fn delete(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path((name, hash)): Path<(String, String)>,
) -> Response {
    let collection = match collection_of_path(&name) {
        Ok(c) => c,
        Err(r) => return r,
    };
    let write = match scope(&state, caller.as_ref(), collection, Need::Write) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let task = tokio::spawn(crate::routes::delete_in_collection(
        state,
        hash.clone(),
        collection,
        write,
    ));
    match task.await {
        Ok(Ok(())) => json(
            StatusCode::OK,
            &serde_json::json!({"hash": hash, "outcome": "deleted"}),
        ),
        Ok(Err(refused)) => refused,
        Err(e) => {
            eprintln!("api_collections: delete task for {hash} failed: {e}");
            error(StatusCode::INTERNAL_SERVER_ERROR, "delete failed")
        }
    }
}
