//! The wiki API: the tree of wiki paths, one path's page with its
//! attachments, and placing a document at a path (report-rs `RPT-DOCSTORE-1`,
//! R3). The model is in `tesseract_paperless::archive_meta::wiki_places`.
//!
//! # Who sees what
//!
//! The wiki is open to whoever may read the `wiki` collection; to anyone else
//! the tree is empty and every page is absent. Within it, **each document is
//! checked on its own**: a page's attachments may come from any collection
//! (contracts and docs as well as wiki), and an attachment the caller may not
//! read in its own collection is left out, exactly as if it were not placed
//! there. A path whose every document is left out is not in the tree.
//!
//! Placing a document is editing the wiki: it needs `write` on `wiki`, plus
//! `read` on the document's own collection. Archive paperwork is never placed;
//! it has its own pages.

// The error side is the complete refusal, built at most once per request.
#![allow(clippy::result_large_err)]

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::response::Response;
use axum::{Extension, Json};
use serde::{Deserialize, Serialize};
use tesseract_paperless::archive_meta::{normalize_wiki_path, Collection, WikiPlaceRow};
use tesseract_paperless::kv::ContentSha256;
use tesseract_paperless::store::StoreError;

use crate::api_collections::{error, json, not_found, read_failed, scope, DocumentJson};
use crate::auth::Caller;
use crate::customers::{Need, Scope};
use crate::state::AppState;

/// The collections a document placed in the wiki can belong to.
const PLACEABLE: [Collection; 3] = [Collection::Wiki, Collection::Docs, Collection::Contract];

/// A placed document the caller may read: its row, collection and customer.
struct Visible {
    place: WikiPlaceRow,
    collection: Collection,
    customer: Option<String>,
}

/// Every placed head the caller may read, each checked against its own
/// collection's read scope. Empty when the caller may not read the wiki.
async fn visible_places(
    state: &AppState,
    scopes: &HashMap<Collection, Scope>,
) -> Result<Vec<Visible>, StoreError> {
    let wiki_open = scopes
        .get(&Collection::Wiki)
        .is_some_and(|s| s.covers(None));
    if !wiki_open {
        return Ok(Vec::new());
    }
    let meta = state.store.meta();
    let places = meta.wiki_places().await?;
    let collections = meta.collections().await?;
    let customers = meta.customers().await?;
    let trashed = meta.trashed().await?;
    let superseded = meta.superseded().await?;
    Ok(places
        .into_values()
        .filter_map(|place| {
            let h = place.content_sha256_hex.as_str();
            let collection = *collections.get(h)?;
            let customer = customers.get(h).cloned();
            let readable = !trashed.contains_key(h)
                && !superseded.contains(h)
                && scopes
                    .get(&collection)
                    .is_some_and(|s| s.covers(customer.as_deref()));
            readable.then_some(Visible {
                place,
                collection,
                customer,
            })
        })
        .collect())
}

/// The caller's read scope in each placeable collection.
fn read_scopes(
    state: &AppState,
    caller: Option<&Extension<Caller>>,
) -> Result<HashMap<Collection, Scope>, Response> {
    PLACEABLE
        .into_iter()
        .map(|c| scope(state, caller, c, Need::Read).map(|s| (c, s)))
        .collect()
}

#[derive(Serialize)]
struct TreePath {
    path: String,
    /// Whether the path has a page (a `wiki` document) the caller may read.
    page: bool,
    /// The documents placed here the caller may read, the page included.
    documents: usize,
}

#[derive(Serialize)]
struct TreeJson {
    /// Sorted by path; only paths that hold something the caller may read.
    paths: Vec<TreePath>,
}

/// `GET /api/v1/wiki/tree`: the wiki paths holding something the caller may
/// read.
pub(crate) async fn tree(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
) -> Response {
    let scopes = match read_scopes(&state, caller.as_ref()) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let visible = match visible_places(&state, &scopes).await {
        Ok(v) => v,
        Err(e) => return read_failed(&e),
    };
    let mut by_path: BTreeMap<String, (bool, usize)> = BTreeMap::new();
    for v in visible {
        let entry = by_path.entry(v.place.path).or_default();
        entry.0 |= v.collection == Collection::Wiki;
        entry.1 += 1;
    }
    json(
        StatusCode::OK,
        &TreeJson {
            paths: by_path
                .into_iter()
                .map(|(path, (page, documents))| TreePath {
                    path,
                    page,
                    documents,
                })
                .collect(),
        },
    )
}

#[derive(Deserialize)]
pub(crate) struct PageQuery {
    path: String,
}

#[derive(Serialize)]
struct PlacedJson {
    #[serde(flatten)]
    document: DocumentJson,
    /// The document's title, when it has one.
    title: Option<String>,
}

#[derive(Serialize)]
struct PageJson {
    path: String,
    /// The `wiki` document placed here first, if the caller may read one.
    page: Option<PlacedJson>,
    /// Every other document placed here that the caller may read, oldest
    /// placement first.
    attachments: Vec<PlacedJson>,
}

/// `GET /api/v1/wiki/page?path=a/b`: the page at `path` and its attachments.
/// 404 when the caller may read nothing placed there.
pub(crate) async fn page(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Query(q): Query<PageQuery>,
) -> Response {
    let Some(path) = normalize_wiki_path(&q.path) else {
        return error(StatusCode::BAD_REQUEST, "not a wiki path");
    };
    let scopes = match read_scopes(&state, caller.as_ref()) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let read = async {
        let mut here: Vec<Visible> = visible_places(&state, &scopes)
            .await?
            .into_iter()
            .filter(|v| v.place.path == path)
            .collect();
        here.sort_by(|a, b| {
            (a.place.placed_at_unix_ms, &a.place.content_sha256_hex)
                .cmp(&(b.place.placed_at_unix_ms, &b.place.content_sha256_hex))
        });
        let meta = state.store.meta();
        let mut out = Vec::with_capacity(here.len());
        for v in here {
            // A metadata row without its document is an orphan the next start
            // sweeps; it is not shown.
            let Some(row) = state.store.get(&v.place.content_sha256_hex).await? else {
                continue;
            };
            let title = meta
                .details_of(&v.place.content_sha256_hex)
                .await?
                .and_then(|d| d.title);
            out.push((
                v.collection,
                PlacedJson {
                    document: DocumentJson::new(row, v.collection, v.customer),
                    title,
                },
            ));
        }
        Ok::<_, StoreError>(out)
    };
    let placed = match read.await {
        Ok(p) => p,
        Err(e) => return read_failed(&e),
    };
    if placed.is_empty() {
        return error(
            StatusCode::NOT_FOUND,
            "nothing you may read is at this path",
        );
    }
    let mut page = None;
    let mut attachments = Vec::new();
    for (collection, p) in placed {
        if page.is_none() && collection == Collection::Wiki {
            page = Some(p);
        } else {
            attachments.push(p);
        }
    }
    json(
        StatusCode::OK,
        &PageJson {
            path,
            page,
            attachments,
        },
    )
}

/// Whether the caller may edit the wiki: `write` on the `wiki` collection.
pub(crate) fn may_place(
    state: &AppState,
    caller: Option<&Extension<Caller>>,
) -> Result<bool, Response> {
    Ok(scope(state, caller, Collection::Wiki, Need::Write)?.covers(None))
}

#[derive(Deserialize)]
pub(crate) struct PlaceBody {
    hash: String,
    /// Where to place the document; `null` takes it out of the wiki.
    path: Option<String>,
}

/// `POST /api/v1/wiki/place` (JSON `{"hash", "path"}`): place a document the
/// caller may read at `path`, or take it out of the wiki with `"path": null`.
pub(crate) async fn place(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Json(body): Json<PlaceBody>,
) -> Response {
    match may_place(&state, caller.as_ref()) {
        Ok(true) => {}
        Ok(false) => return error(StatusCode::FORBIDDEN, "you may not edit the wiki"),
        Err(r) => return r,
    }
    let path = match body.path.as_deref() {
        None => None,
        Some(raw) => match normalize_wiki_path(raw) {
            Some(p) => Some(p),
            None => return error(StatusCode::BAD_REQUEST, "not a wiki path"),
        },
    };
    let Some(key) = ContentSha256::from_hex(&body.hash) else {
        return not_found();
    };
    let scopes = match read_scopes(&state, caller.as_ref()) {
        Ok(s) => s,
        Err(r) => return r,
    };
    // Under the hash lock, so the document checked is the one placed.
    let _held = state.hash_lock(&key).lock_owned().await;
    let meta = state.store.meta();
    let readable = async {
        let collection = meta.collection_of(&body.hash).await?;
        if meta.is_trashed(&body.hash).await? || state.store.get(&body.hash).await?.is_none() {
            return Ok(false);
        }
        let customer = meta.customer_of(&body.hash).await?;
        Ok::<_, StoreError>(
            scopes
                .get(&collection)
                .is_some_and(|s| s.covers(customer.as_deref())),
        )
    };
    // A failed read answers 404 too, so it never tells a document the caller
    // may not see from an unknown one.
    if !matches!(readable.await, Ok(true)) {
        return not_found();
    }
    match meta
        .set_wiki_place(&body.hash, path.as_deref(), crate::ingest::now_unix_ms())
        .await
    {
        Ok(()) => {
            state.replicate_metadata();
            json(
                StatusCode::OK,
                &serde_json::json!({"hash": body.hash, "path": path}),
            )
        }
        Err(e) => read_failed(&e),
    }
}
