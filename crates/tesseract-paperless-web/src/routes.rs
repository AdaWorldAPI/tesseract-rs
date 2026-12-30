//! The paperless-ngx-shaped HTTP surface: upload, list, search, view, delete,
//! plus the filing metadata (definitions, assignments, review, AUTO
//! suggestions).

// The metadata handlers return `Result<Redirect, Response>`: the error side is
// a complete error page, built at most once per request. Boxing it would only
// add an allocation to a path that ends the request.
#![allow(clippy::result_large_err)]

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use askama::Template;
use axum::extract::{DefaultBodyLimit, Form, Multipart, Path, Query, State};
use axum::http::{header, StatusCode, Uri};
use axum::response::{Html, IntoResponse, Redirect, Response};
use axum::routing::{get, post};
use axum::{Extension, Router};
use tower_http::limit::RequestBodyLimitLayer;

use ogar_doc_ir::{DocIr, RegionKind};
use tesseract_paperless::archive_meta::{
    render_storage_path, AssignmentRow, Collection, DefinitionRow, DetailsRow, FieldType,
    HistoryAction, HistoryEvent, HistoryRow, MetaError, MetaKind, NewWorkflow, PathContext,
    SavedViewRow, ShareFileVersion, ShareLinkRow, Source, WorkflowAction, MAX_TITLE_CHARS,
    MAX_WORKFLOW_MATCH_ALGORITHM,
};
use tesseract_paperless::auto_match::{certification, expectation_percent, Cue};
use tesseract_paperless::auto_model::{doc_content, index_tokenizer};
use tesseract_paperless::kv::ContentSha256;
use tesseract_paperless::matching::MatchAlgorithm;
use tesseract_paperless::store::DocumentRow;

use crate::auth::Caller;
use crate::customers::Scope;
use crate::fetch::fetch_image_url;
use crate::ingest::{ingest_for_customer, now_unix_ms, read_again, IngestError, IngestOutcome};
use crate::state::{AppState, AutoSlot, OcrLang};
use crate::tasks::{Task, TaskStatus};
use tesseract_ogar::READER_VERSION;

/// Gives every page template access to the deployment's branding
/// ([`crate::branding`]) as `self.brand()`, so no handler has to pass it in.
macro_rules! branded {
    ($($t:ty),+ $(,)?) => {$(
        impl $t {
            fn brand(&self) -> &'static crate::branding::Branding {
                crate::branding::get()
            }
            /// Whether sign-in is on, so the page offers "Sign out".
            fn sign_in(&self) -> bool {
                crate::auth::enabled()
            }
            /// The shared zone geometry (side menu | centre | quick-menu
            /// rail), the same rules the other AdaWorldAPI apps use.
            fn zones_css(&self) -> &'static str {
                a2ui_layout::ZONES_CSS
            }
            /// The page grid mode: a wide centre between the 210px side menu
            /// and the 70px quick-menu rail.
            fn layout_class(&self) -> &'static str {
                a2ui_layout::LayoutMode::MainWide.class()
            }
            /// The interface text in the request's language ([`crate::i18n`]).
            fn t(&self, en: &'static str) -> &'static str {
                crate::i18n::t(en)
            }
            /// The caller's saved views marked for the main menu
            /// ([`crate::sidebar`]).
            fn sidebar_views(&self) -> Vec<crate::sidebar::SidebarView> {
                crate::sidebar::current()
            }
            /// The request's interface language, for `<html lang>`.
            fn lang(&self) -> &'static str {
                crate::i18n::current().code()
            }
        }
    )+};
}
branded!(
    IndexTemplate,
    DocumentsTemplate,
    DocumentDetailTemplate,
    DefinitionsTemplate,
    DashboardTemplate,
    TrashTemplate,
    AttributesTemplate,
    ViewsTemplate,
    TasksTemplate,
    ShareLinksTemplate,
    WorkflowsTemplate
);

// Which main-menu entry a page belongs to (`base.html` marks it current).
impl IndexTemplate {
    fn nav(&self) -> &'static str {
        "upload"
    }
}
impl DocumentsTemplate {
    fn nav(&self) -> &'static str {
        self.nav
    }
}
impl DocumentDetailTemplate {
    /// A neighbour's page opened with the same list, so its previous / next
    /// keep following it.
    fn in_list(&self, hash: &str) -> String {
        detail_href_in_list(hash, self.list_query.as_deref().unwrap_or_default())
    }

    fn nav(&self) -> &'static str {
        if self.from_inbox {
            "inbox"
        } else {
            "documents"
        }
    }
}
impl DefinitionsTemplate {
    fn nav(&self) -> &'static str {
        self.nav
    }
}
impl DashboardTemplate {
    fn nav(&self) -> &'static str {
        "dashboard"
    }
}
impl TrashTemplate {
    fn nav(&self) -> &'static str {
        "trash"
    }
}
impl AttributesTemplate {
    fn nav(&self) -> &'static str {
        "attributes"
    }
}
impl ViewsTemplate {
    fn nav(&self) -> &'static str {
        "views"
    }
}
impl TasksTemplate {
    fn nav(&self) -> &'static str {
        "tasks"
    }
}
impl ShareLinksTemplate {
    fn nav(&self) -> &'static str {
        "share-links"
    }
}
impl WorkflowsTemplate {
    fn nav(&self) -> &'static str {
        "workflows"
    }
}

/// Uploads capped at 20 MB — scans run larger than the line-image demos this
/// stack's other web crate targets; both the per-extractor and the raw-body
/// limit must move together, same reasoning as `tesseract-ocr-web::routes`.
const MAX_UPLOAD: usize = 20 * 1024 * 1024;

/// Liveness for the platform healthcheck. Answers without a session (the sign-in
/// gate exempts it) and reveals nothing about the archive.
async fn healthz() -> &'static str {
    "ok"
}

pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/", get(index))
        .route("/dashboard", get(dashboard))
        .route("/dashboard/drive-copy", post(drive_copy_switch))
        .route("/inbox", get(inbox))
        .route("/healthz", get(healthz))
        .route("/lang", get(crate::i18n::switch))
        .route("/upload", post(upload))
        .route("/tasks", get(tasks_page))
        .route("/tasks/dismiss", post(tasks_dismiss_finished))
        .route("/tasks/:id", get(task_page))
        .route("/tasks/:id/dismiss", post(task_dismiss))
        .route("/documents", get(documents))
        .route("/documents/bulk", post(documents_bulk))
        .route("/documents/:hash", get(document_detail))
        .route("/documents/:hash/original", get(document_original))
        .route("/documents/:hash/preview", get(document_preview))
        .route("/documents/:hash/archive.pdf", get(document_archive_pdf))
        .route("/documents/:hash/delete", post(document_delete))
        .route("/documents/:hash/read-again", post(document_read_again))
        .route("/trash", get(trash_page))
        .route("/trash/empty", post(trash_empty))
        .route("/trash/:hash/restore", post(trash_restore))
        .route("/trash/:hash/delete", post(trash_delete))
        .route("/documents/:hash/assign", post(document_assign))
        .route("/documents/:hash/unassign", post(document_unassign))
        .route("/documents/:hash/accept", post(document_accept))
        .route("/documents/:hash/review", post(document_review))
        .route("/documents/:hash/customer", post(document_customer))
        .route("/documents/:hash/details", post(document_details))
        .route("/documents/:hash/storage-path", post(document_storage_path))
        .route("/documents/:hash/fields", post(document_fields))
        .route("/attributes", get(attributes_page))
        .route("/attributes/storage-paths", post(storage_path_create))
        .route("/attributes/storage-paths/:id", post(storage_path_update))
        .route(
            "/attributes/storage-paths/:id/retire",
            post(storage_path_retire),
        )
        .route("/attributes/custom-fields", post(custom_field_create))
        .route("/attributes/custom-fields/:id", post(custom_field_rename))
        .route(
            "/attributes/custom-fields/:id/retire",
            post(custom_field_retire),
        )
        .route("/documents/:hash/notes", post(note_add))
        .route("/documents/:hash/notes/:id/delete", post(note_delete))
        .route("/documents/:hash/share", post(share_link_create))
        .route(
            "/documents/:hash/share/:slug/delete",
            post(share_link_delete),
        )
        .route("/share-links", get(share_links_page))
        .route("/share/:slug", get(share_download))
        .route("/asn/:n", get(asn_redirect))
        .route("/views", get(views_page).post(view_save))
        .route("/views/:id", get(view_open).post(view_update))
        .route("/views/:id/delete", post(view_delete))
        .route(
            "/api/v1/customers/:code/documents",
            get(crate::api::customer_documents),
        )
        .route(
            "/api/v1/collections/:collection/documents",
            get(crate::api_collections::list).post(crate::api_collections::upload),
        )
        .route(
            "/api/v1/collections/:collection/search",
            get(crate::api_collections::search),
        )
        .route(
            "/api/v1/collections/:collection/access",
            get(crate::api_collections::access),
        )
        .route(
            "/api/v1/collections/:collection/cold",
            get(crate::api_collections::cold).post(crate::api_collections::choose_cold),
        )
        .route(
            "/api/v1/collections/:collection/documents/:hash/original",
            get(crate::api_collections::original),
        )
        .route(
            "/api/v1/collections/:collection/deletion-decisions",
            get(crate::api_collections::decisions),
        )
        .route(
            "/api/v1/collections/:collection/documents/:hash/retention",
            get(crate::api_collections::retention),
        )
        .route(
            "/api/v1/collections/:collection/documents/:hash/delete",
            post(crate::api_collections::delete),
        )
        .route(
            "/api/v1/collections/:collection/documents/:hash/deletion-decision",
            post(crate::api_collections::record_decision),
        )
        .route(
            "/api/v1/collections/:collection/documents/:hash/free-space",
            post(crate::api_collections::free_space),
        )
        .route(
            "/api/v1/collections/:collection/documents/:hash/versions",
            get(crate::api_collections::versions).post(crate::api_collections::save_version),
        )
        .route("/api/v1/wiki/tree", get(crate::api_wiki::tree))
        .route("/api/v1/wiki/page", get(crate::api_wiki::page))
        .route("/api/v1/wiki/place", post(crate::api_wiki::place))
        .route("/workflows", get(workflows_page).post(workflow_create))
        .route("/workflows/:id/enabled", post(workflow_enabled))
        .route("/workflows/:id/delete", post(workflow_delete))
        .route("/definitions", get(definitions_page))
        .route("/definitions/create", post(definition_create))
        .route("/definitions/rename", post(definition_rename))
        .route("/definitions/rule", post(definition_rule))
        .route("/definitions/retire", post(definition_retire))
        .route("/auto/mine", post(auto_mine))
        .route(crate::desktop::DESKTOP_ROUTE, get(crate::desktop::desktop))
        .route("/desktop/folders/:source/:key", get(crate::desktop::folder))
        .route("/static/desktop.js", get(crate::desktop::script))
        .route(crate::glass::CSS_ROUTE, get(crate::glass::css))
        .route(crate::glass::JS_ROUTE, get(crate::glass::js))
        .route(crate::glass::WALLPAPER_ROUTE, get(crate::glass::wallpaper))
        .layer(DefaultBodyLimit::max(MAX_UPLOAD))
        .layer(RequestBodyLimitLayer::new(MAX_UPLOAD))
        .layer(axum::middleware::from_fn_with_state(
            state.clone(),
            crate::sidebar::load,
        ))
        .layer(axum::middleware::from_fn(crate::i18n::negotiate))
        .with_state(state)
}

fn render<T: Template>(t: &T) -> Html<String> {
    match t.render() {
        Ok(s) => Html(s),
        Err(e) => {
            eprintln!("template render error: {e}");
            Html("<h1>internal template error</h1>".to_string())
        }
    }
}

// ---- customer scope --------------------------------------------------------

/// The scope of this request's caller. Without a customer policy every caller
/// sees everything (the archive's earlier behaviour). With one, a caller the
/// gate attached no grants to sees nothing: the start rule makes that
/// unreachable (a policy needs sign-in), and failing closed keeps it so.
pub(crate) fn scope_of(state: &AppState, caller: Option<&Extension<Caller>>) -> Scope {
    match (&state.policy, caller) {
        (None, _) => Scope::All,
        (Some(p), Some(Extension(c))) => p.scope_for(&c.grants),
        (Some(_), None) => Scope::Customers(Default::default()),
    }
}

/// Which side of the trash a per-document route acts on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Lifecycle {
    /// Documents in the archive proper. A document in the trash answers the
    /// same 404 as a hash the archive does not hold.
    Live,
    /// Documents in the trash (restore, permanent delete). A document that is
    /// not in the trash answers 404, so the trash routes cannot act on live
    /// documents.
    Trashed,
}

impl Lifecycle {
    /// Whether a document that is (`trashed`) or is not in the trash belongs
    /// to this side.
    fn admits(self, trashed: bool) -> bool {
        trashed == (self == Self::Trashed)
    }
}

/// Keep the rows `scope` may see that are on the `life` side of the trash. One
/// read of the customers table and one of the trash table, not one per row.
///
/// The archive pages show only the archive collection: a contract, a doc or a
/// wiki page is reached through the collection API (`api_collections.rs`) and
/// its own grants, never here, not even for [`Scope::All`]. An archive grant
/// on a customer must not open that customer's contracts.
async fn filter_scoped(
    state: &AppState,
    scope: &Scope,
    rows: Vec<DocumentRow>,
    life: Lifecycle,
) -> Result<Vec<DocumentRow>, tesseract_paperless::store::StoreError> {
    let trashed = state.store.meta().trashed().await?;
    let elsewhere = state.store.meta().collections().await?;
    let rows: Vec<DocumentRow> = rows
        .into_iter()
        .filter(|r| life.admits(trashed.contains_key(&r.content_sha256_hex)))
        .filter(|r| !elsewhere.contains_key(&r.content_sha256_hex))
        .collect();
    if *scope == Scope::All {
        return Ok(rows);
    }
    let customers = state.store.meta().customers().await?;
    Ok(rows
        .into_iter()
        .filter(|r| scope.covers(customers.get(&r.content_sha256_hex).map(String::as_str)))
        .collect())
}

/// Keep the rows `scope` may see, without documents in the trash.
pub(crate) async fn filter_visible(
    state: &AppState,
    scope: &Scope,
    rows: Vec<DocumentRow>,
) -> Result<Vec<DocumentRow>, tesseract_paperless::store::StoreError> {
    filter_scoped(state, scope, rows, Lifecycle::Live).await
}

/// Keep the rows `scope` may see that are in the trash (the trash page).
async fn filter_trashed(
    state: &AppState,
    scope: &Scope,
    rows: Vec<DocumentRow>,
) -> Result<Vec<DocumentRow>, tesseract_paperless::store::StoreError> {
    filter_scoped(state, scope, rows, Lifecycle::Trashed).await
}

/// The document must exist, be visible to the caller AND be on the `life` side
/// of the trash. Every failure is the same 404, so a caller cannot tell another
/// customer's document from a hash that is not in the archive, nor a trashed
/// document from a live one it has no business acting on.
async fn require_visible(
    state: &AppState,
    scope: &Scope,
    hash: &str,
    life: Lifecycle,
) -> Result<(), Response> {
    let not_found = || fail(StatusCode::NOT_FOUND, "no document with this hash");
    let read_failed = |e: tesseract_paperless::store::StoreError| {
        fail(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("archive read failed: {e}"),
        )
    };
    match state.store.get(hash).await {
        Ok(Some(_)) => {}
        Ok(None) => return Err(not_found()),
        Err(e) => return Err(read_failed(e)),
    }
    // A document of another collection is absent from the archive pages, for
    // every scope; a failed read answers the same 404 (see `filter_scoped`).
    if !matches!(
        state.store.meta().collection_of(hash).await,
        Ok(Collection::Archive)
    ) {
        return Err(not_found());
    }
    if *scope != Scope::All {
        // A failed customer read answers 404 too: a 500 here, for a hash whose
        // row exists, would tell another customer's document from an unknown
        // one.
        let Ok(customer) = state.store.meta().customer_of(hash).await else {
            return Err(not_found());
        };
        if !scope.covers(customer.as_deref()) {
            return Err(not_found());
        }
    }
    // After the scope check, so a read failure here is only ever reported for
    // a document the caller may see.
    match state.store.meta().is_trashed(hash).await {
        Ok(trashed) if life.admits(trashed) => Ok(()),
        Ok(_) => Err(not_found()),
        Err(e) => Err(read_failed(e)),
    }
}

/// [`require_visible`], checked while holding the document's hash lock, which
/// is returned to be held across the write that follows. Refiling, deletes,
/// assignments, reviews and an upload's duplicate path all take this lock, so a
/// move to another customer (or to or from the trash) cannot land between the
/// check and the write: a write that waited for the lock sees the document as
/// it is then.
async fn lock_visible(
    state: &AppState,
    scope: &Scope,
    hash: &str,
    life: Lifecycle,
) -> Result<tokio::sync::OwnedMutexGuard<()>, Response> {
    let Some(key) = ContentSha256::from_hex(hash) else {
        return Err(fail(StatusCode::NOT_FOUND, "no document with this hash"));
    };
    #[cfg(test)]
    crate::state::lock_probe::reached(hash);
    let held = state.hash_lock(&key).lock_owned().await;
    require_visible(state, scope, hash, life).await?;
    Ok(held)
}

#[derive(Template)]
#[template(path = "index.html")]
struct IndexTemplate {
    error: Option<String>,
    /// The customers the caller may file under; `None`: any code, or none.
    customer_choices: Option<Vec<String>>,
}

async fn index(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
) -> Html<String> {
    render(&IndexTemplate {
        error: None,
        customer_choices: scope_of(&state, caller.as_ref()).choices(),
    })
}

/// The `file`/`url` upload form's parsed fields — mirrors
/// `tesseract-ocr-web`'s `UploadedImage`, minus the recognition-affecting
/// checkboxes that crate carries (this crate always runs with the
/// dictionary beam on, and always straightens a page before reading it, see
/// `ingest::recognize_page`).
struct UploadedFile {
    source: UploadSource,
    /// The customer to file the document under; `None` when left empty.
    customer: Option<String>,
    /// The document's language for recognition: German unless the form says `eng`.
    lang: crate::state::OcrLang,
}

/// Where the upload's bytes come from. A URL is fetched only after the
/// customer check, so a refused upload causes no outbound request.
enum UploadSource {
    File {
        bytes: Vec<u8>,
        filename: Option<String>,
    },
    Url(String),
}

impl UploadSource {
    /// The bytes, the filename and the MIME guess. A file that starts with
    /// the PDF signature is `application/pdf`; everything else keeps the
    /// generic `application/octet-stream` (the image decoder sniffs the real
    /// format itself).
    async fn into_bytes(self) -> Result<(Vec<u8>, Option<String>, String), String> {
        let (bytes, filename) = match self {
            Self::File { bytes, filename } => (bytes, filename),
            Self::Url(u) => (fetch_image_url(&u).await?, None),
        };
        let mime = if crate::ingest::is_pdf(&bytes) {
            "application/pdf"
        } else {
            "application/octet-stream"
        };
        Ok((bytes, filename, mime.to_string()))
    }
}

async fn read_upload(mut multipart: Multipart) -> Result<UploadedFile, String> {
    let mut file_bytes: Option<Vec<u8>> = None;
    let mut file_name: Option<String> = None;
    let mut url: Option<String> = None;
    let mut customer: Option<String> = None;
    let mut lang = crate::state::OcrLang::default();

    loop {
        match multipart.next_field().await {
            Ok(Some(field)) => {
                let name = field.name().unwrap_or_default().to_string();
                match name.as_str() {
                    "file" => {
                        file_name = field.file_name().map(str::to_string);
                        match field.bytes().await {
                            Ok(b) if !b.is_empty() => file_bytes = Some(b.to_vec()),
                            Ok(_) => {}
                            Err(e) => return Err(format!("upload read error: {e}")),
                        }
                    }
                    "url" => {
                        if let Ok(t) = field.text().await {
                            if !t.trim().is_empty() {
                                url = Some(t.trim().to_string());
                            }
                        }
                    }
                    "customer" => {
                        if let Ok(t) = field.text().await {
                            if !t.trim().is_empty() {
                                customer = Some(t.trim().to_string());
                            }
                        }
                    }
                    "ocr_lang" => {
                        if let Ok(t) = field.text().await {
                            lang = crate::state::OcrLang::parse(&t).ok_or_else(|| {
                                format!("{:?} is not a document language (deu or eng)", t.trim())
                            })?;
                        }
                    }
                    _ => {}
                }
            }
            Ok(None) => break,
            Err(e) => return Err(format!("malformed upload: {e}")),
        }
    }

    let source = if let Some(bytes) = file_bytes {
        UploadSource::File {
            bytes,
            filename: file_name,
        }
    } else if let Some(u) = url {
        UploadSource::Url(u)
    } else {
        return Err("please choose a file or paste an image URL".to_string());
    };
    Ok(UploadedFile {
        source,
        customer,
        lang,
    })
}

/// Whether `scope` may file a document under `customer` (`None`: no customer).
/// A scoped caller must name one of its own customers; only [`Scope::All`]
/// may leave a document unfiled.
fn may_file_under(scope: &Scope, customer: Option<&str>) -> Result<(), String> {
    if let Some(c) = customer {
        if !tesseract_paperless::archive_meta::valid_customer_code(c) {
            return Err(format!(
                "{c:?} is not a customer code (1 to {} letters, digits, '-' or '_')",
                tesseract_paperless::archive_meta::MAX_CUSTOMER_CODE
            ));
        }
    }
    match (scope, customer) {
        (Scope::All, _) => Ok(()),
        (Scope::Customers(_), None) => Err("choose the customer this document belongs to".into()),
        (s, Some(c)) if s.covers(Some(c)) => Ok(()),
        (_, Some(c)) => Err(format!("you cannot file documents under customer {c}")),
    }
}

async fn upload(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    multipart: Multipart,
) -> Response {
    let scope = scope_of(&state, caller.as_ref());
    let page_error = |e: String| {
        render(&IndexTemplate {
            error: Some(e),
            customer_choices: scope.choices(),
        })
        .into_response()
    };
    let uploaded = match read_upload(multipart).await {
        Ok(u) => u,
        Err(e) => return page_error(e),
    };
    // Refused before a URL is fetched or recognition is spent.
    if let Err(e) = may_file_under(&scope, uploaded.customer.as_deref()) {
        return page_error(e);
    }
    let (bytes, filename, mime) = match uploaded.source.into_bytes().await {
        Ok(b) => b,
        Err(e) => return page_error(e),
    };
    println!("ingest: document language {}", uploaded.lang.as_str());
    // From here the upload is a task: recognition runs in the background and
    // the browser goes to the task's page, which forwards to the document when
    // it is done. Whether the caller may see a document these bytes already
    // belong to is still decided inside ingest, under that document's hash
    // lock and before anything is changed, so a concurrent move to another
    // customer cannot slip in between. A re-upload never changes a
    // document's customer.
    let id = state.tasks.start(
        filename.clone().unwrap_or_else(|| "(untitled)".to_string()),
        uploaded.customer.clone(),
        now_unix_ms(),
    );
    let st = state.clone();
    let customer = uploaded.customer;
    let lang = uploaded.lang;
    let filename_for_history = filename.clone();
    tokio::spawn(async move {
        let result = ingest_for_customer(
            &st,
            bytes,
            filename,
            &mime,
            customer.as_deref(),
            &scope,
            lang,
        )
        .await;
        if let Ok(IngestOutcome::Stored { hash_hex, .. }) = &result {
            record(
                &st,
                caller.as_ref(),
                hash_hex,
                HistoryAction::Created,
                filename_for_history.as_deref().unwrap_or(""),
            )
            .await;
            // Ingest scheduled its snapshot before this event was written,
            // so schedule another that carries it.
            st.replicate_metadata();
        }
        let status = task_status(result);
        st.tasks.finish(id, status, now_unix_ms());
    });
    Redirect::to(&format!("/tasks/{id}")).into_response()
}

/// How an ingest ends, as a task status; the log line is written here too.
fn task_status(result: Result<IngestOutcome, IngestError>) -> TaskStatus {
    match result {
        Ok(outcome) => {
            log_ingest_outcome(&outcome);
            match outcome {
                IngestOutcome::Stored { hash_hex, .. } => TaskStatus::Stored { hash: hash_hex },
                IngestOutcome::Duplicate { hash_hex, .. } => {
                    TaskStatus::Duplicate { hash: hash_hex }
                }
            }
        }
        Err(IngestError::Hidden) => TaskStatus::Failed {
            message: "this file is already in the archive, filed under a customer you cannot see"
                .into(),
        },
        Err(IngestError::Trashed) => TaskStatus::Failed {
            message: "this file is already in the archive, in the trash; restore it from the trash"
                .into(),
        },
        Err(e) => TaskStatus::Failed {
            message: format!("ingestion failed: {e}"),
        },
    }
}

// ---- tasks -------------------------------------------------------------------

/// One task, as the task pages show it.
struct TaskView {
    id: u64,
    filename: String,
    customer: String,
    started: String,
    /// `running`, `stored`, `duplicate` or `failed`.
    state: &'static str,
    /// The document the task ended on; empty otherwise.
    document: String,
    /// Why it failed; empty otherwise.
    message: String,
}

impl From<Task> for TaskView {
    fn from(t: Task) -> Self {
        let (state, document, message) = match t.status {
            TaskStatus::Running => ("running", String::new(), String::new()),
            TaskStatus::Stored { hash } => ("stored", hash, String::new()),
            TaskStatus::Duplicate { hash } => ("duplicate", hash, String::new()),
            TaskStatus::Failed { message } => ("failed", String::new(), message),
        };
        Self {
            id: t.id,
            filename: t.filename,
            customer: t.customer.unwrap_or_default(),
            started: format_unix_ms(t.started_ms),
            state,
            document,
            message,
        }
    }
}

#[derive(Template)]
#[template(path = "tasks.html")]
struct TasksTemplate {
    tasks: Vec<TaskView>,
    /// The single-task page of one task, which refreshes while it runs.
    single: bool,
    any_finished: bool,
}

/// `/tasks`: the caller's tasks, newest first.
async fn tasks_page(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
) -> Html<String> {
    let scope = scope_of(&state, caller.as_ref());
    let tasks: Vec<TaskView> = state
        .tasks
        .visible(&scope)
        .into_iter()
        .map(Into::into)
        .collect();
    let any_finished = tasks.iter().any(|t| t.state != "running");
    render(&TasksTemplate {
        tasks,
        single: false,
        any_finished,
    })
}

/// `/tasks/{id}`: a finished task that ended on a document forwards to it;
/// otherwise its page, which refreshes while the task runs. A task the caller
/// may not see is the same 404 as one that does not exist.
async fn task_page(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path(id): Path<u64>,
) -> Response {
    let scope = scope_of(&state, caller.as_ref());
    let Some(task) = state.tasks.get(id, &scope) else {
        return fail(StatusCode::NOT_FOUND, "no such task");
    };
    if let Some(hash) = task.status.document() {
        return Redirect::to(&format!("/documents/{hash}")).into_response();
    }
    render(&TasksTemplate {
        tasks: vec![task.into()],
        single: true,
        any_finished: false,
    })
    .into_response()
}

async fn task_dismiss(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path(id): Path<u64>,
) -> Result<Redirect, Response> {
    let scope = scope_of(&state, caller.as_ref());
    if state.tasks.dismiss(id, &scope) {
        Ok(Redirect::to("/tasks"))
    } else {
        Err(fail(StatusCode::NOT_FOUND, "no finished task to dismiss"))
    }
}

async fn tasks_dismiss_finished(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
) -> Redirect {
    let scope = scope_of(&state, caller.as_ref());
    state.tasks.dismiss_finished(&scope);
    Redirect::to("/tasks")
}

/// One informational line per ingest, to stdout (Railway logs) — the same
/// "loss must be loud" convention `tesseract-rs`'s own doc-drop findings keep
/// re-learning applied to a quieter case: a duplicate silently skipping
/// recognition, or a low-confidence page landing in the archive unflagged,
/// should both be visible in the log even though neither is an error.
fn log_ingest_outcome(outcome: &IngestOutcome) {
    match outcome {
        IngestOutcome::Stored {
            hash_hex,
            document_guid,
            page_count,
            mean_confidence,
            low_confidence,
            triple_count,
            spo_extraction_ran,
        } => {
            println!(
                "ingest: stored {hash_hex} (guid {}) -- {page_count} page(s), confidence {mean_confidence}{}, \
                 {}",
                hex16(document_guid),
                if *low_confidence { ", LOW CONFIDENCE" } else { "" },
                if *spo_extraction_ran {
                    format!("{triple_count} SPO triple(s) extracted")
                } else {
                    "SPO extraction skipped (English documents only, and only with the deepnsm vocabulary)".to_string()
                }
            );
        }
        IngestOutcome::Duplicate {
            hash_hex,
            document_guid,
            matched,
            original_added,
        } => {
            println!(
                "ingest: {hash_hex} (guid {}) already held (matched: {matched:?}) -- recognition skipped{}",
                hex16(document_guid),
                if *original_added {
                    "; original kept for a document stored before originals were"
                } else {
                    ""
                }
            );
        }
    }
}

fn hex16(bytes: &[u8; 16]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// A row on the document list — a display projection of [`DocumentRow`], not
/// the row itself (Askama renders against plain fields, and the confidence
/// display rule — "—" for zero-word pages — belongs at the render boundary,
/// not inside the stored type).
struct DocumentListItem {
    hash_hex: String,
    filename: String,
    preview: String,
    /// `Some` only in search-result mode: the tantivy-generated `<b>`-
    /// highlighted HTML snippet (see `search.rs`), pre-escaped by
    /// `Snippet::to_html` (which HTML-entity-encodes the surrounding
    /// document text and inserts only the `<b>`/`</b>` wrapper itself --
    /// verified against the fork's own source, not assumed -- so it is safe
    /// to render with `|safe` in the template). `None` for a plain listing,
    /// where the template falls back to the auto-escaped `preview` field.
    snippet_html: Option<String>,
    page_count: u16,
    confidence: String,
    low_confidence: bool,
    outdated: bool,
    /// The link that shows this document in the document list's preview pane,
    /// keeping the list's filters and page; empty where there is no pane (the
    /// inbox).
    preview_href: String,
    /// The link that opens this document with the list it came from, so its
    /// previous / next follow the list; empty on the inbox.
    detail_href: String,
}

/// Characters of document text shown as a list preview.
const PREVIEW_CHARS: usize = 240;

impl From<DocumentRow> for DocumentListItem {
    fn from(r: DocumentRow) -> Self {
        // Text is derived from the archived `DocIr`, the one stored copy. A
        // row whose IR does not parse lists with an empty preview rather than
        // failing the whole page.
        let text = r.text().unwrap_or_default();
        Self::from_row_with_text(r, &text)
    }
}

impl DocumentListItem {
    /// Build a search-result row: archive metadata from `row`, but the
    /// preview slot filled by the hit's highlighted snippet instead of the
    /// plain first-N-chars preview -- the paperless-ngx-shaped result. The
    /// snippet is cut from the row's archived text, since the index keeps
    /// no copy of it.
    fn from_search_hit(
        row: DocumentRow,
        results: &tesseract_paperless::search::SearchResults,
    ) -> Self {
        let text = row.text().unwrap_or_default();
        Self {
            snippet_html: Some(results.snippet_html(&text)),
            ..Self::from_row_with_text(row, &text)
        }
    }

    /// Build a row from text already derived from its IR, so the IR is
    /// parsed once per row rather than once per field.
    fn from_row_with_text(r: DocumentRow, text: &str) -> Self {
        let outdated = outdated(&r);
        Self {
            hash_hex: r.content_sha256_hex,
            filename: r.filename.unwrap_or_else(|| "(untitled)".to_string()),
            preview: tesseract_paperless::render::preview_of_text(text, PREVIEW_CHARS),
            snippet_html: None,
            page_count: r.page_count,
            confidence: confidence_str(r.mean_confidence, text),
            low_confidence: unreadable(r.low_confidence, r.mean_confidence, text),
            outdated,
            preview_href: String::new(),
            detail_href: String::new(),
        }
    }

    /// The row with its document link set.
    fn with_detail_href(mut self, href: String) -> Self {
        self.detail_href = href;
        self
    }

    /// The row with its preview-pane link set.
    fn with_preview_href(mut self, href: String) -> Self {
        self.preview_href = href;
        self
    }
}

/// Whether a document with words is marked unreadable. The stored flag is of
/// the version that read it; the limit is applied here too, so documents read
/// before it was raised are marked as well.
fn unreadable(flagged: bool, mean_confidence: u32, text: &str) -> bool {
    let limit = tesseract_ogar::LOW_CONFIDENCE_THRESHOLD;
    flagged || (!text.trim().is_empty() && (mean_confidence as f32) < limit)
}

/// Whether an older version of the recognition read the document, so reading it
/// again may give a better text. A PDF's own text has no confidence, and none
/// is better.
fn outdated(row: &DocumentRow) -> bool {
    row.mean_confidence > 0 && row.reader_version.is_none_or(|v| v < READER_VERSION)
}

/// Whether the document was read in English: facts were looked for, which only
/// an English reading does.
fn read_in_english(row: &DocumentRow) -> bool {
    row.spo_json.is_some()
}

fn confidence_str(mean_confidence: u32, text: &str) -> String {
    if text.trim().is_empty() {
        "\u{2014}".to_string() // em dash — no words recognized
    } else {
        mean_confidence.to_string()
    }
}

#[derive(Template)]
#[template(path = "documents.html")]
struct DocumentsTemplate {
    /// `"documents"` or `"inbox"`: the same list template serves both.
    nav: &'static str,
    /// Page links, on both the inbox and the document list.
    pager: Option<Pager>,
    query: String,
    count: usize,
    documents: Vec<DocumentListItem>,
    error: Option<String>,
    /// The filter bar and preview pane of the document list; empty on the
    /// inbox, which has neither.
    filters: FilterView,
}

/// Documents per page of the document list.
const PAGE_SIZE: usize = 50;

/// One option of a filter `<select>`.
struct Choice {
    id: u32,
    name: String,
    selected: bool,
}

/// A tag the list is filtered by, with the link that drops it again.
struct ActiveTag {
    name: String,
    remove_href: String,
}

/// The document shown in the preview pane.
struct PreviewView {
    hash_hex: String,
    /// The document page, opened with the list it came from.
    detail_href: String,
    filename: String,
    /// Whether the original is kept: without it there is no preview image and
    /// no archive PDF, only the document page.
    has_original: bool,
}

/// One of the caller's saved views, as the document list links it.
struct SavedViewItem {
    id: u64,
    name: String,
    /// `/views/{id}`: opening it redirects to the list with the stored query.
    href: String,
}

/// What the document list's filter bar and preview pane render: the options
/// of each select, the current values, and the query string that reproduces
/// the filters in a link.
#[derive(Default)]
struct FilterView {
    /// The caller's own saved views, by name; empty on the inbox and when the
    /// read failed.
    saved_views: Vec<SavedViewItem>,
    correspondents: Vec<Choice>,
    document_types: Vec<Choice>,
    /// Tags that can still be added: not retired, not already active.
    tag_choices: Vec<Choice>,
    active_tags: Vec<ActiveTag>,
    /// The active tag ids, comma separated, carried by a hidden input.
    tags_value: String,
    added_from: String,
    added_to: String,
    outdated: bool,
    /// The sort order's query value; empty when none was asked for.
    sort: &'static str,
    /// The search text and filters as a query string, without `page` and
    /// `preview`. Empty when nothing is set.
    filter_query: String,
    /// Whether any filter (not the sort order, not the search) is set.
    filtered: bool,
    /// The same search and order with every filter cleared.
    reset_href: String,
    preview: Option<PreviewView>,
    /// The bulk edit targets: every definition that is not retired, by kind.
    bulk_correspondents: Vec<Choice>,
    bulk_document_types: Vec<Choice>,
    bulk_tags: Vec<Choice>,
    /// The list's query string with its page, carried by the bulk form so the
    /// list it returns to is the one it was sent from.
    bulk_back: String,
    /// Set when the list shows the documents like one document.
    more_like: Option<MoreLikeView>,
}

/// The document a "more like this" list is about.
struct MoreLikeView {
    hash_hex: String,
    title: String,
}

/// The order of the document list.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum SortOrder {
    /// Newest ingest first.
    #[default]
    AddedDesc,
    AddedAsc,
    /// By filename, case-insensitive; documents without one last.
    TitleAsc,
    TitleDesc,
    PagesDesc,
    ConfidenceAsc,
}

impl SortOrder {
    fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "added_desc" => Self::AddedDesc,
            "added_asc" => Self::AddedAsc,
            "title_asc" => Self::TitleAsc,
            "title_desc" => Self::TitleDesc,
            "pages_desc" => Self::PagesDesc,
            "confidence_asc" => Self::ConfidenceAsc,
            _ => return None,
        })
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::AddedDesc => "added_desc",
            Self::AddedAsc => "added_asc",
            Self::TitleAsc => "title_asc",
            Self::TitleDesc => "title_desc",
            Self::PagesDesc => "pages_desc",
            Self::ConfidenceAsc => "confidence_asc",
        }
    }
}

/// The document list's query string. Every value is text: an HTML form sends
/// an empty string for a select left on "any", which a numeric field would
/// refuse with a 400, so the values are parsed in [`ListFilter::from_query`].
#[derive(serde::Deserialize, Default)]
struct DocumentsQuery {
    q: Option<String>,
    /// A correspondent definition id.
    correspondent: Option<String>,
    /// A document type definition id.
    document_type: Option<String>,
    /// Tag definition ids, comma separated (a repeated key does not reach a
    /// `Query` extractor as a list).
    tags: Option<String>,
    /// One more tag id, merged into `tags` (the filter form's tag select).
    tag_add: Option<String>,
    /// `YYYY-MM-DD`, inclusive, UTC.
    added_from: Option<String>,
    added_to: Option<String>,
    /// `1`: only documents an older version of the recognition read.
    outdated: Option<String>,
    sort: Option<String>,
    page: Option<String>,
    /// The hash of the document shown in the preview pane.
    preview: Option<String>,
    /// List the documents like this one (its hash), most similar first:
    /// paperless-ngx's "more like this". The search text is then ignored.
    more_like: Option<String>,
}

/// `v` trimmed, or `None` for an absent or blank value.
fn non_empty(v: &Option<String>) -> Option<&str> {
    v.as_deref().map(str::trim).filter(|s| !s.is_empty())
}

/// What the document list is narrowed and ordered by. A document is kept only
/// if it matches EVERY filter that is set.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct ListFilter {
    correspondent: Option<u32>,
    document_type: Option<u32>,
    /// Sorted, without duplicates; a document needs all of them.
    tags: Vec<u32>,
    /// `YYYY-MM-DD`, already validated; the whole day counts.
    added_from: Option<String>,
    added_to: Option<String>,
    outdated: bool,
    /// `None`: not asked for (or not a known order).
    sort: Option<SortOrder>,
}

impl ListFilter {
    /// The filter a query asks for, and a message for each date that did not
    /// parse (that bound is then not applied).
    fn from_query(q: &DocumentsQuery) -> (Self, Vec<String>) {
        let id = |v: &Option<String>| non_empty(v).and_then(|s| s.parse::<u32>().ok());
        let mut tags: Vec<u32> = non_empty(&q.tags)
            .map(|s| s.split(',').filter_map(|p| p.trim().parse().ok()).collect())
            .unwrap_or_default();
        tags.extend(id(&q.tag_add));
        tags.sort_unstable();
        tags.dedup();

        let mut problems = Vec::new();
        let mut date = |v: &Option<String>| -> Option<String> {
            let text = non_empty(v)?;
            if day_start_ms(text).is_some() {
                Some(text.to_string())
            } else {
                problems.push(format!(
                    "{text:?} is not a date (use YYYY-MM-DD); that bound was ignored"
                ));
                None
            }
        };
        let added_from = date(&q.added_from);
        let added_to = date(&q.added_to);

        let filter = Self {
            correspondent: id(&q.correspondent),
            document_type: id(&q.document_type),
            tags,
            added_from,
            added_to,
            outdated: non_empty(&q.outdated) == Some("1"),
            sort: non_empty(&q.sort).and_then(SortOrder::parse),
        };
        (filter, problems)
    }

    /// Whether a filter on filing (not date) is set, so assignments are needed.
    fn needs_assignments(&self) -> bool {
        self.correspondent.is_some() || self.document_type.is_some() || !self.tags.is_empty()
    }

    /// Whether any filter is set; the sort order is not one.
    fn is_active(&self) -> bool {
        self.needs_assignments()
            || self.added_from.is_some()
            || self.added_to.is_some()
            || self.outdated
    }

    fn tags_csv(&self) -> String {
        self.tags
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(",")
    }
}

/// The Unix time in milliseconds at the start (UTC) of a `YYYY-MM-DD` day;
/// `None` for anything else, including a day the calendar does not have.
fn day_start_ms(s: &str) -> Option<i64> {
    let mut parts = s.split('-');
    let (y, m, d) = (parts.next()?, parts.next()?, parts.next()?);
    if parts.next().is_some() || y.len() != 4 || m.len() != 2 || d.len() != 2 {
        return None;
    }
    if ![y, m, d]
        .iter()
        .all(|p| p.bytes().all(|b| b.is_ascii_digit()))
    {
        return None;
    }
    let (y, m, d): (i64, i64, i64) = (y.parse().ok()?, m.parse().ok()?, d.parse().ok()?);
    let leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    let days_in_month = match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if leap => 29,
        2 => 28,
        _ => return None,
    };
    if !(1..=days_in_month).contains(&d) {
        return None;
    }
    Some(days_from_civil(y, m, d) * 86_400_000)
}

/// Days from 1970-01-01 to a civil date (Howard Hinnant's `days_from_civil`,
/// the inverse of the algorithm in [`format_unix_ms`]).
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// The rows that match every filter that is set, in their input order.
fn filter_documents(
    rows: Vec<DocumentRow>,
    assignments: &[AssignmentRow],
    f: &ListFilter,
) -> Vec<DocumentRow> {
    let held: HashSet<(&str, MetaKind, u32)> = if f.needs_assignments() {
        assignments
            .iter()
            .map(|a| (a.content_sha256_hex.as_str(), a.kind, a.definition_id))
            .collect()
    } else {
        HashSet::new()
    };
    let from = f.added_from.as_deref().and_then(day_start_ms);
    // The whole `added_to` day counts, so the bound is the last millisecond.
    let to = f
        .added_to
        .as_deref()
        .and_then(day_start_ms)
        .map(|ms| ms + 86_400_000 - 1);
    rows.into_iter()
        .filter(|r| {
            let h = r.content_sha256_hex.as_str();
            f.correspondent
                .is_none_or(|id| held.contains(&(h, MetaKind::Correspondent, id)))
                && f.document_type
                    .is_none_or(|id| held.contains(&(h, MetaKind::DocumentType, id)))
                && f.tags
                    .iter()
                    .all(|id| held.contains(&(h, MetaKind::Tag, *id)))
                && from.is_none_or(|ms| r.ingested_at_unix_ms >= ms)
                && to.is_none_or(|ms| r.ingested_at_unix_ms <= ms)
                && (!f.outdated || outdated(r))
        })
        .collect()
}

/// Order `rows`; equal keys fall back to the hash, so the order is the same
/// on every request.
fn sort_documents(rows: &mut [DocumentRow], order: SortOrder) {
    // A document without a filename comes last in both title orders.
    let by_title =
        |a: &DocumentRow, b: &DocumentRow, descending: bool| match (&a.filename, &b.filename) {
            (None, None) => std::cmp::Ordering::Equal,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (Some(_), None) => std::cmp::Ordering::Less,
            (Some(x), Some(y)) => {
                let o = x.to_lowercase().cmp(&y.to_lowercase());
                if descending {
                    o.reverse()
                } else {
                    o
                }
            }
        };
    rows.sort_by(|a, b| {
        let primary = match order {
            SortOrder::AddedDesc => b.ingested_at_unix_ms.cmp(&a.ingested_at_unix_ms),
            SortOrder::AddedAsc => a.ingested_at_unix_ms.cmp(&b.ingested_at_unix_ms),
            SortOrder::TitleAsc => by_title(a, b, false),
            SortOrder::TitleDesc => by_title(a, b, true),
            SortOrder::PagesDesc => b.page_count.cmp(&a.page_count),
            SortOrder::ConfidenceAsc => a.mean_confidence.cmp(&b.mean_confidence),
        };
        primary.then_with(|| a.content_sha256_hex.cmp(&b.content_sha256_hex))
    });
}

/// The rows that match the filter, in the filter's order (newest first when
/// none was asked for).
fn select_documents(
    rows: Vec<DocumentRow>,
    assignments: &[AssignmentRow],
    f: &ListFilter,
) -> Vec<DocumentRow> {
    let mut rows = filter_documents(rows, assignments, f);
    sort_documents(&mut rows, f.sort.unwrap_or_default());
    rows
}

/// `s` as a query-string value: every byte but the unreserved characters is
/// percent-encoded.
fn pct(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(char::from(b));
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// The search text and filters as a query string, without `page` and
/// `preview`. A sort order is kept once it was asked for, because with a search
/// it replaces the ranking.
fn filter_query(query: &str, f: &ListFilter) -> String {
    let mut parts = Vec::new();
    if !query.is_empty() {
        parts.push(format!("q={}", pct(query)));
    }
    if let Some(id) = f.correspondent {
        parts.push(format!("correspondent={id}"));
    }
    if let Some(id) = f.document_type {
        parts.push(format!("document_type={id}"));
    }
    if !f.tags.is_empty() {
        parts.push(format!("tags={}", f.tags_csv()));
    }
    if let Some(d) = &f.added_from {
        parts.push(format!("added_from={}", pct(d)));
    }
    if let Some(d) = &f.added_to {
        parts.push(format!("added_to={}", pct(d)));
    }
    if f.outdated {
        parts.push("outdated=1".to_string());
    }
    if let Some(order) = f.sort {
        parts.push(format!("sort={}", order.as_str()));
    }
    parts.join("&")
}

/// The document list's link for a search text and filters.
fn documents_href(query: &str, f: &ListFilter) -> String {
    let fq = filter_query(query, f);
    if fq.is_empty() {
        "/documents".to_string()
    } else {
        format!("/documents?{fq}")
    }
}

/// The list's own query: the filters, plus the document a "more like this"
/// list is about (kept out of `filter_query`, which a saved view stores).
fn list_query_of(filter_query: &str, more_like: Option<&str>) -> String {
    match more_like {
        Some(h) if filter_query.is_empty() => format!("more_like={}", pct(h)),
        Some(h) => format!("{filter_query}&more_like={}", pct(h)),
        None => filter_query.to_string(),
    }
}

/// A document's page opened from a list: its previous / next then follow
/// that list. `list_query` is the list's own query ([`list_query_of`]).
fn detail_href_in_list(hash: &str, list_query: &str) -> String {
    format!("/documents/{hash}?list={}", pct(list_query))
}

/// The list query a document page was opened with, parsed back into the
/// fields the document list reads. Unknown keys are ignored; `page` and
/// `preview` do not change which documents the list holds.
fn parse_list_query(list: &str) -> DocumentsQuery {
    let mut q = DocumentsQuery::default();
    for (k, v) in url::form_urlencoded::parse(list.as_bytes()) {
        let v = Some(v.into_owned());
        match k.as_ref() {
            "q" => q.q = v,
            "correspondent" => q.correspondent = v,
            "document_type" => q.document_type = v,
            "tags" => q.tags = v,
            "tag_add" => q.tag_add = v,
            "added_from" => q.added_from = v,
            "added_to" => q.added_to = v,
            "outdated" => q.outdated = v,
            "sort" => q.sort = v,
            "more_like" => q.more_like = v,
            _ => {}
        }
    }
    q
}

/// The document list's link up to where `page=` goes.
fn documents_page_base(filter_query: &str) -> String {
    if filter_query.is_empty() {
        "/documents?".to_string()
    } else {
        format!("/documents?{filter_query}&")
    }
}

impl FilterView {
    fn build(defs: &[DefinitionRow], f: &ListFilter, query: &str) -> Self {
        // A retired definition stays listed while it is the current choice, so
        // the filter in force is never hidden from the person who set it.
        let choices = |kind: MetaKind, selected: Option<u32>| -> Vec<Choice> {
            defs.iter()
                .filter(|d| d.kind == kind && (!d.retired || Some(d.definition_id) == selected))
                .map(|d| Choice {
                    id: d.definition_id,
                    name: d.name.clone(),
                    selected: Some(d.definition_id) == selected,
                })
                .collect()
        };
        let tag_name = |id: u32| {
            defs.iter()
                .find(|d| d.kind == MetaKind::Tag && d.definition_id == id)
                .map_or_else(|| format!("#{id}"), |d| d.name.clone())
        };
        let active = |kind: MetaKind| -> Vec<Choice> {
            defs.iter()
                .filter(|d| d.kind == kind && !d.retired)
                .map(|d| Choice {
                    id: d.definition_id,
                    name: d.name.clone(),
                    selected: false,
                })
                .collect()
        };
        let active_tags = f
            .tags
            .iter()
            .map(|&id| {
                let mut without = f.clone();
                without.tags.retain(|t| *t != id);
                ActiveTag {
                    name: tag_name(id),
                    remove_href: documents_href(query, &without),
                }
            })
            .collect();
        let tag_choices = defs
            .iter()
            .filter(|d| d.kind == MetaKind::Tag && !d.retired && !f.tags.contains(&d.definition_id))
            .map(|d| Choice {
                id: d.definition_id,
                name: d.name.clone(),
                selected: false,
            })
            .collect();
        Self {
            saved_views: Vec::new(),
            correspondents: choices(MetaKind::Correspondent, f.correspondent),
            document_types: choices(MetaKind::DocumentType, f.document_type),
            tag_choices,
            active_tags,
            tags_value: f.tags_csv(),
            added_from: f.added_from.clone().unwrap_or_default(),
            added_to: f.added_to.clone().unwrap_or_default(),
            outdated: f.outdated,
            sort: f.sort.map_or("", SortOrder::as_str),
            filter_query: filter_query(query, f),
            filtered: f.is_active(),
            reset_href: documents_href(
                query,
                &ListFilter {
                    sort: f.sort,
                    ..ListFilter::default()
                },
            ),
            preview: None,
            bulk_correspondents: active(MetaKind::Correspondent),
            bulk_document_types: active(MetaKind::DocumentType),
            bulk_tags: active(MetaKind::Tag),
            bulk_back: String::new(),
            more_like: None,
        }
    }
}

const LIST_LIMIT: usize = 200;

/// The document list's error page, with the filter bar as far as it was built.
fn documents_error(query: String, filters: FilterView, message: String) -> Html<String> {
    render(&DocumentsTemplate {
        nav: "documents",
        pager: None,
        query,
        count: 0,
        documents: Vec::new(),
        error: Some(message),
        filters,
    })
}

/// Show each document's title where the list shows its filename: the row's
/// `filename` is replaced by the title when one is set. Done once per request
/// on the rows the caller may see, before sorting, so the title orders and
/// displays exactly as a filename does (the sort is by title-or-filename).
fn overlay_titles(rows: &mut [DocumentRow], details: &[DetailsRow]) {
    let titles: HashMap<&str, &str> = details
        .iter()
        .filter_map(|d| {
            d.title
                .as_deref()
                .map(|t| (d.content_sha256_hex.as_str(), t))
        })
        .collect();
    if titles.is_empty() {
        return;
    }
    for r in rows.iter_mut() {
        if let Some(t) = titles.get(r.content_sha256_hex.as_str()) {
            r.filename = Some((*t).to_string());
        }
    }
}

/// Every archived document the scope may see, newest first.
async fn visible_rows(
    state: &AppState,
    scope: &Scope,
) -> Result<Vec<DocumentRow>, tesseract_paperless::store::StoreError> {
    let total = state.store.count().await?;
    let rows = state.store.list(total.max(1)).await?;
    filter_visible(state, scope, rows).await
}

/// The documents next to `hash` in archive order (newest first; documents
/// ingested in the same millisecond are ordered by hash, so the order is the
/// same on every request): `(newer, older)`. Each is `None` when `hash` is the
/// newest or the oldest document, or is not among `rows`.
fn archive_neighbours(rows: &[DocumentRow], hash: &str) -> (Option<String>, Option<String>) {
    let mut order: Vec<(i64, &str)> = rows
        .iter()
        .map(|r| (r.ingested_at_unix_ms, r.content_sha256_hex.as_str()))
        .collect();
    order.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(b.1)));
    let Some(i) = order.iter().position(|(_, h)| *h == hash) else {
        return (None, None);
    };
    let newer = i.checked_sub(1).map(|j| order[j].1.to_string());
    let older = order.get(i + 1).map(|(_, h)| (*h).to_string());
    (newer, older)
}

/// The documents before and after `hash` in a list, in its order:
/// `(previous, next)`. `None` when `hash` is not in the list.
fn list_neighbours(rows: &[DocumentRow], hash: &str) -> Option<(Option<String>, Option<String>)> {
    let i = rows.iter().position(|r| r.content_sha256_hex == hash)?;
    let previous = i.checked_sub(1).map(|j| rows[j].content_sha256_hex.clone());
    let next = rows.get(i + 1).map(|r| r.content_sha256_hex.clone());
    Some((previous, next))
}

/// The documents of the list a document page was opened from, in list order,
/// and that list's canonical query (rebuilt from what was parsed, never the
/// raw text). The selection is the document list's own: the same search,
/// filters, order and "more like this".
async fn list_selection(
    state: &Arc<AppState>,
    scope: &Scope,
    list: &str,
) -> Result<(Vec<DocumentRow>, String), String> {
    let q = parse_list_query(list);
    let more_like = non_empty(&q.more_like).map(str::to_string);
    let query = if more_like.is_some() {
        String::new()
    } else {
        non_empty(&q.q).unwrap_or_default().to_string()
    };
    let (filter, _) = ListFilter::from_query(&q);
    let canonical = list_query_of(&filter_query(&query, &filter), more_like.as_deref());
    let rows = match &more_like {
        Some(h) => select_similar(state, scope, h, &filter).await?.0,
        None => select_listed(state, scope, &query, &filter).await?.0,
    };
    Ok((rows, canonical))
}

/// The document list: every document the caller may see that matches the
/// search text and every filter, in the chosen order, `PAGE_SIZE` to a page.
/// Without a search the order is the chosen one (newest first by default); with
/// one it is the ranking, unless an order was asked for.
async fn documents(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Query(q): Query<DocumentsQuery>,
) -> Html<String> {
    let more_like = non_empty(&q.more_like).map(str::to_string);
    // Trimmed once: a whitespace-only search is no search, everywhere below.
    // A "more like this" list ignores the search text.
    let query = if more_like.is_some() {
        String::new()
    } else {
        q.q.as_deref()
            .map(str::trim)
            .unwrap_or_default()
            .to_string()
    };
    let scope = scope_of(&state, caller.as_ref());
    let (filter, problems) = ListFilter::from_query(&q);
    let problem = (!problems.is_empty()).then(|| problems.join("; "));

    let defs = match state.store.meta().definitions().await {
        Ok(d) => d,
        Err(e) => {
            return documents_error(
                query,
                FilterView::default(),
                format!("archive read failed: {e}"),
            )
        }
    };
    let mut view = FilterView::build(&defs, &filter, &query);
    // The caller's own saved views. A failed read leaves the block empty: the
    // list itself does not depend on it.
    match state
        .store
        .meta()
        .saved_views_for(view_owner(caller.as_ref()))
        .await
    {
        Ok(rows) => {
            view.saved_views = rows
                .into_iter()
                .map(|v| SavedViewItem {
                    id: v.view_id,
                    href: format!("/views/{}", v.view_id),
                    name: v.name,
                })
                .collect();
        }
        Err(e) => eprintln!("documents: saved views read failed: {e}"),
    }
    let (selected, hits) = if let Some(hash) = &more_like {
        match select_similar(&state, &scope, hash, &filter).await {
            Ok((rows, title)) => {
                view.more_like = Some(MoreLikeView {
                    hash_hex: hash.clone(),
                    title,
                });
                (rows, None)
            }
            Err(e) => return documents_error(query, view, e),
        }
    } else {
        match select_listed(&state, &scope, &query, &filter).await {
            Ok(r) => r,
            Err(e) => return documents_error(query, view, e),
        }
    };

    let total = selected.len();
    // The pane shows only a document of the result the caller is looking at,
    // so a hash from elsewhere (another customer's, or filtered out) opens
    // nothing.
    view.preview = q
        .preview
        .as_deref()
        .and_then(|h| selected.iter().find(|r| r.content_sha256_hex == h))
        .map(|r| PreviewView {
            has_original: ContentSha256::from_hex(&r.content_sha256_hex)
                .is_some_and(|k| state.blobs.contains(&k)),
            hash_hex: r.content_sha256_hex.clone(),
            detail_href: String::new(),
            filename: r
                .filename
                .clone()
                .unwrap_or_else(|| "(untitled)".to_string()),
        });
    // The list's own query: the filters, plus the document a "more like this"
    // list is about. Kept out of `filter_query`, which a saved view stores.
    let list_query = list_query_of(&view.filter_query, more_like.as_deref());
    if let Some(p) = view.preview.as_mut() {
        p.detail_href = detail_href_in_list(&p.hash_hex, &list_query);
        // A freed original (Speicherplatz freigeben) is still there, on the
        // drive: `cold::has_original` counts a readable placement too.
        if !p.has_original {
            if let Some(k) = ContentSha256::from_hex(&p.hash_hex) {
                p.has_original = crate::cold::has_original(&state, &k).await;
            }
        }
    }
    let base = documents_page_base(&list_query);
    let pager = Pager::sized(
        total,
        non_empty(&q.page).and_then(|s| s.parse().ok()),
        PAGE_SIZE,
        &base,
    );
    let page = pager.page;
    view.bulk_back = if page > 1 {
        format!("{base}page={page}")
            .trim_start_matches("/documents?")
            .to_string()
    } else {
        list_query.clone()
    };
    let documents = selected
        .into_iter()
        .skip((page - 1) * PAGE_SIZE)
        .take(PAGE_SIZE)
        .map(|r| {
            let href = format!("{base}page={page}&preview={}", r.content_sha256_hex);
            let detail = detail_href_in_list(&r.content_sha256_hex, &list_query);
            let item = match &hits {
                Some(results) => DocumentListItem::from_search_hit(r, results),
                None => DocumentListItem::from(r),
            };
            item.with_preview_href(href).with_detail_href(detail)
        })
        .collect();

    render(&DocumentsTemplate {
        nav: "documents",
        pager: Some(pager),
        query,
        count: total,
        documents,
        error: problem,
        filters: view,
    })
}

/// The documents a list query shows the caller, in list order: the caller's
/// visible rows (titles overlaid), narrowed by `filter` and, with a search
/// text, by the full-text index in rank order. The document list and the
/// dashboard's saved-view widgets both use this, so a widget shows exactly
/// what opening the view shows. The hits are returned for the snippets.
async fn select_listed(
    state: &Arc<AppState>,
    scope: &Scope,
    query: &str,
    filter: &ListFilter,
) -> Result<
    (
        Vec<DocumentRow>,
        Option<tesseract_paperless::search::SearchResults>,
    ),
    String,
> {
    let assignments = if filter.needs_assignments() {
        state
            .store
            .meta()
            .all_assignments()
            .await
            .map_err(|e| format!("archive read failed: {e}"))?
    } else {
        Vec::new()
    };
    // The whole table is read and the scope applied before anything is cut, so
    // a scoped caller's list and count are exactly their own documents.
    let mut rows = visible_rows(state, scope)
        .await
        .map_err(|e| format!("archive read failed: {e}"))?;
    // One read of the details table for the whole page, never one per row.
    // Display only, as in the inbox: a failed read leaves the filenames in
    // place rather than failing the list.
    match state.store.meta().all_details().await {
        Ok(details) => overlay_titles(&mut rows, &details),
        Err(e) => eprintln!("documents: details read failed: {e} (filenames shown)"),
    }
    if query.trim().is_empty() {
        return Ok((select_documents(rows, &assignments, filter), None));
    }
    // Ranked full-text search (BM25 + snippet generation) is CPU/disk work,
    // dispatched off the async runtime the same way OCR and the search-index
    // write are. Every match is taken: the filters and the paging come after,
    // so a hit they would keep is never cut before them.
    let st = state.clone();
    let q_for_search = query.to_string();
    let results = match tokio::task::spawn_blocking(move || {
        st.search.search_every_match(&q_for_search)
    })
    .await
    {
        Ok(Ok(results)) => results,
        Ok(Err(e)) => return Err(format!("search failed: {e}")),
        Err(e) => return Err(format!("search task failed: {e}")),
    };
    // Each hit is joined back to its archive row for the metadata the index
    // does not carry. A hit with no row is another customer's document
    // (dropped by the scope above) or, for a caller who sees everything, a
    // stale index entry -- see `ingest.rs`'s doc comment on the store/index
    // consistency gap.
    let mut by_hash: HashMap<String, DocumentRow> = rows
        .into_iter()
        .map(|r| (r.content_sha256_hex.clone(), r))
        .collect();
    let mut ordered = Vec::with_capacity(results.hits.len());
    for hit in &results.hits {
        match by_hash.remove(&hit.hash_hex) {
            Some(row) => ordered.push(row),
            None if *scope == Scope::All => eprintln!(
                "search hit {} has no matching archive row (index/archive drift)",
                hit.hash_hex
            ),
            None => {}
        }
    }
    let mut ordered = filter_documents(ordered, &assignments, filter);
    if let Some(order) = filter.sort {
        sort_documents(&mut ordered, order);
    }
    Ok((ordered, Some(results)))
}

/// The documents like `hash`, most similar first ("more like this"), narrowed
/// by `filter` and in its order when one is asked for, plus the title of the
/// document they are like. `hash` must be a document the caller may see: one
/// that is absent, trashed or another customer's gives the same error.
async fn select_similar(
    state: &Arc<AppState>,
    scope: &Scope,
    hash: &str,
    filter: &ListFilter,
) -> Result<(Vec<DocumentRow>, String), String> {
    let assignments = if filter.needs_assignments() {
        state
            .store
            .meta()
            .all_assignments()
            .await
            .map_err(|e| format!("archive read failed: {e}"))?
    } else {
        Vec::new()
    };
    let mut rows = visible_rows(state, scope)
        .await
        .map_err(|e| format!("archive read failed: {e}"))?;
    match state.store.meta().all_details().await {
        Ok(details) => overlay_titles(&mut rows, &details),
        Err(e) => eprintln!("documents: details read failed: {e} (filenames shown)"),
    }
    let Some(source) = rows.iter().find(|r| r.content_sha256_hex == hash) else {
        return Err("No such document.".to_string());
    };
    let title = source
        .filename
        .clone()
        .unwrap_or_else(|| "(untitled)".to_string());
    let text = source
        .text()
        .map_err(|e| format!("archive read failed: {e}"))?;
    let st = state.clone();
    let h = hash.to_string();
    let hits = match tokio::task::spawn_blocking(move || st.search.more_like_this(&h, &text)).await
    {
        Ok(Ok(hits)) => hits,
        Ok(Err(e)) => return Err(format!("search failed: {e}")),
        Err(e) => return Err(format!("search task failed: {e}")),
    };
    let mut by_hash: HashMap<String, DocumentRow> = rows
        .into_iter()
        .map(|r| (r.content_sha256_hex.clone(), r))
        .collect();
    let ordered: Vec<DocumentRow> = hits
        .iter()
        .filter_map(|hit| by_hash.remove(&hit.hash_hex))
        .collect();
    let mut ordered = filter_documents(ordered, &assignments, filter);
    if let Some(order) = filter.sort {
        sort_documents(&mut ordered, order);
    }
    Ok((ordered, title))
}

/// One region, flattened for display — the detail page shows a document as a
/// linear reading-order list rather than reconstructing the tree, so a
/// nested [`ogar_doc_ir::Region::children`] walk collapses to a depth-first
/// append here rather than a recursive template (Askama templates cannot
/// recurse into a Rust-side tree without a second `Template` type per level).
struct RegionView {
    kind: &'static str,
    text: String,
}

fn kind_label(k: RegionKind) -> &'static str {
    match k {
        RegionKind::Header => "header",
        RegionKind::Footer => "footer",
        RegionKind::Main => "main",
        RegionKind::Nav => "nav",
        RegionKind::Table => "table",
        RegionKind::Figure => "figure",
        RegionKind::Text => "text",
    }
}

/// One extracted SPO triple, flattened for the detail template's table --
/// the sentence it came from is carried alongside each row rather than
/// grouped, matching [`RegionView`]'s own flat-list-over-tree shape (Askama
/// cannot recurse a Rust-side tree, and one flat table is simpler than a
/// nested per-sentence template here too).
struct TripleView {
    sentence: String,
    subject: String,
    predicate: String,
    /// Empty string for an intransitive triple's `None` object -- Askama
    /// renders `Option<String>` awkwardly in a table cell, and "no object"
    /// is exactly what an empty cell already communicates.
    object: String,
}

/// One word a book's fold left half legible, corrected or only suggested.
#[derive(Debug, Clone, PartialEq)]
struct RecalledView {
    page: u64,
    read: String,
    suggestion: String,
    line: String,
    /// The document itself uses the word elsewhere.
    seen: bool,
    /// The stored text already has it.
    applied: bool,
}

/// Words stored before they were weighed (`tesseract_paperless::word_truth`)
/// carry only their lead; below this more were wrong than right.
const SHOWN_LEAD: f64 = 1.2;

/// Parse [`tesseract_paperless::store::DocumentRow::recalled_json`] (written by
/// `ingest::recall_words`), surest first within a page. Malformed JSON shows
/// nothing, like [`parse_spo_triples`].
fn parse_recalled(json: &str) -> Vec<RecalledView> {
    let Ok(serde_json::Value::Array(mut all)) = serde_json::from_str(json) else {
        return Vec::new();
    };
    let rank = |v: &serde_json::Value| {
        let lead = v["lead"].as_f64().filter(|&l| l >= SHOWN_LEAD);
        v["sure"].as_f64().or(lead)
    };
    let page = |v: &serde_json::Value| v["page"].as_u64().unwrap_or(0);
    all.retain(|v| rank(v).is_some());
    all.sort_by(|a, b| {
        page(a)
            .cmp(&page(b))
            .then(rank(b).unwrap_or(0.0).total_cmp(&rank(a).unwrap_or(0.0)))
    });
    let text = |v: &serde_json::Value, key: &str| v[key].as_str().unwrap_or_default().to_string();
    all.iter()
        .map(|v| RecalledView {
            page: page(v),
            read: text(v, "read"),
            suggestion: text(v, "suggestion"),
            line: text(v, "line"),
            seen: v["seen_in_text"].as_u64().unwrap_or(0) > 0,
            applied: v["applied"] == true,
        })
        .filter(|v| !v.suggestion.is_empty())
        .collect()
}

/// Parse [`tesseract_paperless::store::DocumentRow::spo_json`] (the shape
/// `tesseract-paperless-web::ingest::spo_beliefs_to_json` writes) into the
/// flat rows the template renders. Malformed/absent JSON degrades to an
/// empty list -- this is a display-only enrichment of an already-successful
/// archive read, never a reason to fail the whole detail page.
fn parse_spo_triples(spo_json: &str) -> Vec<TripleView> {
    let Ok(sentences) = serde_json::from_str::<serde_json::Value>(spo_json) else {
        return Vec::new();
    };
    let Some(sentences) = sentences.as_array() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for s in sentences {
        let text = s["text"].as_str().unwrap_or_default().to_string();
        let Some(triples) = s["triples"].as_array() else {
            continue;
        };
        for t in triples {
            let subject = t["subject"].as_str().unwrap_or_default().to_string();
            let predicate = t["predicate"].as_str().unwrap_or_default().to_string();
            if subject.is_empty() && predicate.is_empty() {
                continue;
            }
            out.push(TripleView {
                sentence: text.clone(),
                subject,
                predicate,
                object: t["object"].as_str().unwrap_or_default().to_string(),
            });
        }
    }
    out
}

fn flatten_regions(ir: &DocIr, out: &mut Vec<RegionView>) {
    fn walk(r: &ogar_doc_ir::Region, out: &mut Vec<RegionView>) {
        let mut text = r.text.clone().unwrap_or_default();
        if r.kind == RegionKind::Table && !r.cells.is_empty() {
            let mut rows: Vec<(u8, u8, &str)> = r
                .cells
                .iter()
                .map(|c| (c.row, c.col, c.text.as_str()))
                .collect();
            rows.sort_by_key(|(row, col, _)| (*row, *col));
            let cells: Vec<String> = rows.into_iter().map(|(_, _, t)| t.to_string()).collect();
            text = cells.join(" | ");
        }
        if !text.trim().is_empty() {
            out.push(RegionView {
                kind: kind_label(r.kind),
                text,
            });
        }
        for c in &r.children {
            walk(c, out);
        }
    }
    for page in &ir.pages {
        for r in &page.regions {
            walk(r, out);
        }
    }
}

#[derive(Template)]
#[template(path = "document.html")]
struct DocumentDetailTemplate {
    hash_hex: String,
    filename: String,
    /// The title; empty when none is set (the heading then shows the filename).
    title: String,
    /// The created day, `YYYY-MM-DD`; empty when none is set.
    created_day: String,
    /// The archive serial number as text; empty when none is set.
    asn: String,
    /// The next free ASN, offered beside the field.
    next_asn: Option<u32>,
    mime: String,
    source: String,
    page_count: u16,
    confidence: String,
    low_confidence: bool,
    outdated: bool,
    ingested_at: String,
    text: String,
    regions: Vec<RegionView>,
    fields: Vec<(String, String)>,
    triples: Vec<TripleView>,
    corrected: Vec<RecalledView>,
    recalled: Vec<RecalledView>,
    /// Current assignments and assignable definitions, one group per kind.
    groups: Vec<KindGroup>,
    /// Whether the document is marked reviewed (spec R3a).
    reviewed: bool,
    /// AUTO suggestions for this document (read-only: rendering them stores
    /// nothing, spec G4).
    suggestions: Vec<SuggestionView>,
    /// Why there are no suggestions, when there are none.
    suggestions_note: Option<String>,
    /// Opened from the inbox: the back link and "Mark reviewed, next" lead there.
    from_inbox: bool,
    /// Whether the uploaded original is kept (false for documents stored
    /// before the original-file store).
    has_original: bool,
    /// Facts were looked for, which only an English reading does: the language
    /// preselected for reading the document again.
    read_in_english: bool,
    /// Whether the preview image can be shown: always when the original is
    /// kept, except for a PDF whose first page has no image to show.
    preview_available: bool,
    /// The customer the document is filed under.
    customer: Option<String>,
    /// The customers the caller may file it under; `None`: any code, or none.
    customer_choices: Option<Vec<String>>,
    /// The document's notes, newest first (paperless-ngx's order).
    notes: Vec<NoteView>,
    /// What was done to the document, newest first.
    history: Vec<HistoryView>,
    /// The document's share links, oldest first.
    share_links: Vec<ShareLinkView>,
    /// The documents before and after this one: in the list the page was
    /// opened from, or else the next newer and next older document the caller
    /// may see, in archive order (paperless-ngx's previous / next).
    newer: Option<String>,
    older: Option<String>,
    /// The list the page was opened from, as its canonical query: the
    /// neighbour links keep it and the back link returns to it. `None`: no
    /// list, the neighbours are in archive order.
    list_query: Option<String>,
    /// The storage paths that can be chosen (not retired), plus the current one.
    storage_path_options: Vec<PathOption>,
    /// The document's storage path filled in; empty without one.
    rendered_path: String,
    /// One entry per usable custom field, plus retired fields with a value.
    custom_fields: Vec<FieldEntryView>,
    error: Option<String>,
}

/// One storage path in the document page's select.
struct PathOption {
    path_id: u32,
    name: String,
    /// The document's current storage path.
    selected: bool,
}

/// One custom field on the document page.
struct FieldEntryView {
    field_id: u32,
    name: String,
    /// The stored type name, for the input hint.
    data_type: &'static str,
    /// The stored value; empty when not set.
    value: String,
    /// A retired field shows its value but takes no input.
    retired: bool,
}

/// One history row, for display.
struct HistoryView {
    /// The time as `YYYY-MM-DD HH:MM:SS UTC`.
    when: String,
    /// Who, or an em dash.
    actor: String,
    /// What, as English interface text.
    action: &'static str,
    detail: String,
}

impl HistoryView {
    fn of(r: HistoryRow) -> Self {
        Self {
            when: format_unix_ms(r.at_ms),
            actor: r.actor.unwrap_or_else(|| "\u{2014}".to_string()),
            action: history_label(r.action),
            detail: r.detail,
        }
    }
}

/// One share link, for display.
struct ShareLinkView {
    slug: String,
    hash_hex: String,
    /// The document's name (on the share-links page only).
    filename: String,
    /// The served file, as English interface text.
    version: &'static str,
    /// The creation time as `YYYY-MM-DD HH:MM:SS UTC`.
    created: String,
    /// The expiry time, or an em dash when the link never expires.
    expires: String,
    /// Whether the expiry has passed.
    expired: bool,
}

impl ShareLinkView {
    fn of(l: ShareLinkRow, filename: String, now_ms: i64) -> Self {
        Self {
            expired: !l.is_live(now_ms),
            version: match l.file_version {
                ShareFileVersion::Original => "Original file",
                ShareFileVersion::Archive => "Archived PDF",
            },
            created: format_unix_ms(l.created_ms),
            expires: l
                .expires_ms
                .map_or_else(|| "\u{2014}".to_string(), format_unix_ms),
            slug: l.slug,
            hash_hex: l.content_sha256_hex,
            filename,
        }
    }
}

/// The interface text for a history action (German in `i18n`).
fn history_label(a: HistoryAction) -> &'static str {
    match a {
        HistoryAction::Created => "Document added",
        HistoryAction::DetailsChanged => "Details changed",
        HistoryAction::Assigned => "Assigned",
        HistoryAction::Unassigned => "Removed",
        HistoryAction::SuggestionAccepted => "Suggestion accepted",
        HistoryAction::Reviewed => "Marked reviewed",
        HistoryAction::Unreviewed => "Marked unreviewed",
        HistoryAction::CustomerChanged => "Customer changed",
        HistoryAction::NoteAdded => "Note added",
        HistoryAction::NoteDeleted => "Note deleted",
        HistoryAction::Trashed => "Moved to the trash",
        HistoryAction::Restored => "Restored from the trash",
        HistoryAction::ReadAgain => "Read again",
    }
}

/// One note, for display.
struct NoteView {
    note_id: u64,
    text: String,
    /// The author's subject, or an em dash when the note has none.
    author: String,
    /// The time as `YYYY-MM-DD HH:MM:SS UTC`.
    created: String,
}

/// One current assignment, for display.
struct AssignedView {
    definition_id: u32,
    name: String,
    /// `manual` / `rule` / `auto_accepted`.
    source: &'static str,
}

/// One definition offered in an assign `<select>`.
struct OptionView {
    definition_id: u32,
    name: String,
}

/// The metadata card's per-kind block.
struct KindGroup {
    /// The form value ([`MetaKind::as_str`]).
    kind: &'static str,
    label: &'static str,
    assigned: Vec<AssignedView>,
    options: Vec<OptionView>,
}

/// One AUTO suggestion, for display.
struct SuggestionView {
    kind: &'static str,
    label: &'static str,
    definition_id: u32,
    name: String,
    /// NARS expectation as a whole percentage, from the edge's F/C bytes.
    percent: u32,
    /// The edge's Epi5 certification, as a label.
    certification: &'static str,
    evidence: u32,
    /// The cues that fired, already joined for display.
    cues: String,
}

/// The label for an Epi5 certification code (bits 61..63).
fn certification_label(code: u8) -> &'static str {
    match code {
        0 => "Open",
        1 => "Associated",
        2 => "Related",
        3 => "Supports",
        4 => "Causal candidate",
        5 => "Causes",
        _ => "Invalid",
    }
}

const KIND_LABELS: [(MetaKind, &str); 3] = [
    (MetaKind::Correspondent, "Correspondent"),
    (MetaKind::DocumentType, "Document type"),
    (MetaKind::Tag, "Tags"),
];

fn kind_groups(defs: &[DefinitionRow], assigns: &[AssignmentRow]) -> Vec<KindGroup> {
    KIND_LABELS
        .iter()
        .map(|&(kind, label)| KindGroup {
            kind: kind.as_str(),
            label,
            assigned: assigns
                .iter()
                .filter(|a| a.kind == kind)
                .map(|a| {
                    let name = match defs
                        .iter()
                        .find(|d| d.kind == kind && d.definition_id == a.definition_id)
                    {
                        Some(d) if d.retired => format!("{} (retired)", d.name),
                        Some(d) => d.name.clone(),
                        None => format!("(unknown #{})", a.definition_id),
                    };
                    AssignedView {
                        definition_id: a.definition_id,
                        name,
                        source: a.source.as_str(),
                    }
                })
                .collect(),
            options: defs
                .iter()
                .filter(|d| d.kind == kind && !d.retired)
                .map(|d| OptionView {
                    definition_id: d.definition_id,
                    name: d.name.clone(),
                })
                .collect(),
        })
        .collect()
}

/// A cue as text. The ids inside a [`Cue`] are the model's dense ids, not
/// definition ids, and there is deliberately no reverse vocabulary lookup, so
/// terms and field keys show their id and the three assignment cues show
/// only their kind.
fn cue_label(c: Cue) -> String {
    match c {
        Cue::Term(id) => format!("term {id}"),
        Cue::FieldKey(id) => format!("field key {id}"),
        Cue::Correspondent(_) => "correspondent".to_string(),
        Cue::DocumentType(_) => "document type".to_string(),
        Cue::Tag(_) => "tag".to_string(),
    }
}

/// The suggestions block. Reads the model slot; writes nothing.
fn suggestions_for(
    state: &AppState,
    row: &DocumentRow,
    assigns: &[AssignmentRow],
) -> (Vec<SuggestionView>, Option<String>) {
    match state.auto_slot() {
        AutoSlot::Pending => (
            Vec::new(),
            Some("No suggestions yet (the model is still being mined).".to_string()),
        ),
        AutoSlot::Refused(reason) => (
            Vec::new(),
            Some(format!(
                "No suggestions: the last mine was refused ({reason})."
            )),
        ),
        AutoSlot::Ready(model) => {
            let content = match doc_content(row) {
                Ok(c) => c,
                Err(e) => return (Vec::new(), Some(format!("Suggestions unavailable: {e}"))),
            };
            let tokenize = index_tokenizer(&state.search);
            let views: Vec<SuggestionView> = model
                .suggest_for(assigns, &content, &tokenize)
                .into_iter()
                .map(|s| SuggestionView {
                    kind: s.kind.as_str(),
                    label: KIND_LABELS
                        .iter()
                        .find(|(k, _)| *k == s.kind)
                        .map_or("", |(_, l)| *l),
                    definition_id: s.definition_id,
                    name: s.name,
                    percent: expectation_percent(s.suggestion.edge),
                    certification: certification_label(certification(s.suggestion.edge)),
                    evidence: s.suggestion.evidence,
                    cues: s
                        .suggestion
                        .because
                        .iter()
                        .map(|c| cue_label(*c))
                        .collect::<Vec<_>>()
                        .join(", "),
                })
                .collect();
            if views.is_empty() {
                (
                    views,
                    Some("The model has no suggestion for this document.".to_string()),
                )
            } else {
                (views, None)
            }
        }
    }
}

fn not_found_detail(hash_hex: &str, error: impl Into<String>) -> DocumentDetailTemplate {
    DocumentDetailTemplate {
        hash_hex: hash_hex.to_string(),
        filename: String::new(),
        title: String::new(),
        created_day: String::new(),
        asn: String::new(),
        next_asn: None,
        mime: String::new(),
        source: String::new(),
        page_count: 0,
        confidence: String::new(),
        low_confidence: false,
        outdated: false,
        ingested_at: String::new(),
        text: String::new(),
        regions: Vec::new(),
        fields: Vec::new(),
        triples: Vec::new(),
        corrected: Vec::new(),
        recalled: Vec::new(),
        groups: Vec::new(),
        reviewed: false,
        suggestions: Vec::new(),
        suggestions_note: None,
        from_inbox: false,
        has_original: false,
        read_in_english: false,
        preview_available: false,
        customer: None,
        customer_choices: None,
        notes: Vec::new(),
        history: Vec::new(),
        share_links: Vec::new(),
        newer: None,
        older: None,
        list_query: None,
        storage_path_options: Vec::new(),
        rendered_path: String::new(),
        custom_fields: Vec::new(),
        error: Some(error.into()),
    }
}

#[derive(serde::Deserialize)]
struct DetailQuery {
    /// `inbox` when opened from the inbox; anything else is ignored.
    from: Option<String>,
    /// The query of the document list the page was opened from: previous /
    /// next then follow that list instead of the archive order.
    list: Option<String>,
}

async fn document_detail(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path(hash): Path<String>,
    Query(dq): Query<DetailQuery>,
) -> Response {
    let scope = scope_of(&state, caller.as_ref());
    // The hash lock is taken with the visibility check and held by the page
    // while it reads this document's customer, assignments, details and notes:
    // a refile to another customer cannot land between the check and those
    // reads, so the page never shows a document's metadata after it left scope.
    let held = match lock_visible(&state, &scope, &hash, Lifecycle::Live).await {
        Ok(held) => held,
        Err(refused) => return refused,
    };
    document_detail_page(&state, &scope, hash, dq, held)
        .await
        .into_response()
}

async fn document_detail_page(
    state: &Arc<AppState>,
    scope: &Scope,
    hash: String,
    dq: DetailQuery,
    held: tokio::sync::OwnedMutexGuard<()>,
) -> Html<String> {
    let from_inbox = dq.from.as_deref() == Some("inbox");
    let row = match state.store.get(&hash).await {
        Ok(Some(r)) => r,
        Ok(None) => return render(&not_found_detail(&hash, "no document with this hash")),
        Err(e) => {
            return render(&not_found_detail(
                &hash,
                format!("archive read failed: {e}"),
            ))
        }
    };
    let ir = match row.doc_ir() {
        Ok(ir) => ir,
        Err(e) => {
            return render(&not_found_detail(
                &hash,
                format!("stored doc.v1 is corrupt: {e:?}"),
            ))
        }
    };

    let text = tesseract_paperless::render::plain_text(&ir);
    let mut regions = Vec::new();
    flatten_regions(&ir, &mut regions);
    let fields = ir
        .fields
        .iter()
        .map(|f| (f.key.clone(), f.value.clone()))
        .collect();
    let triples = row
        .spo_json
        .as_deref()
        .map(parse_spo_triples)
        .unwrap_or_default();

    // Read-only from here to the render (spec G4): this handler never
    // assigns, reviews or re-mines. Metadata is read, suggestions are
    // computed from the current model slot, and nothing is stored.
    let meta = state.store.meta();
    let (defs, assigns, reviewed, customer) = match (
        meta.definitions().await,
        meta.assignments_for(&hash).await,
        meta.is_reviewed(&hash).await,
        meta.customer_of(&hash).await,
    ) {
        (Ok(d), Ok(a), Ok(r), Ok(c)) => (d, a, r, c),
        (Err(e), _, _, _) | (_, Err(e), _, _) | (_, _, Err(e), _) | (_, _, _, Err(e)) => {
            return render(&not_found_detail(
                &hash,
                format!("archive metadata read failed: {e}"),
            ))
        }
    };
    let (details, next_asn) = match (meta.details_of(&hash).await, meta.next_asn().await) {
        (Ok(d), Ok(n)) => (d, n),
        (Err(e), _) | (_, Err(e)) => {
            return render(&not_found_detail(
                &hash,
                format!("archive metadata read failed: {e}"),
            ))
        }
    };
    let notes: Vec<NoteView> = match meta.notes_for(&hash).await {
        Ok(rows) => rows
            .into_iter()
            .rev()
            .map(|n| NoteView {
                note_id: n.note_id,
                text: n.text,
                author: n.author.unwrap_or_else(|| "\u{2014}".to_string()),
                created: format_unix_ms(n.created_ms),
            })
            .collect(),
        Err(e) => {
            return render(&not_found_detail(
                &hash,
                format!("archive metadata read failed: {e}"),
            ))
        }
    };
    let (paths, path_id, custom_defs, values) = match (
        meta.storage_paths().await,
        meta.path_of(&hash).await,
        meta.custom_fields().await,
        meta.values_for(&hash).await,
    ) {
        (Ok(p), Ok(i), Ok(f), Ok(v)) => (p, i, f, v),
        (Err(e), _, _, _) | (_, Err(e), _, _) | (_, _, Err(e), _) | (_, _, _, Err(e)) => {
            return render(&not_found_detail(
                &hash,
                format!("archive metadata read failed: {e}"),
            ))
        }
    };
    let history: Vec<HistoryView> = match meta.history_for(&hash).await {
        Ok(rows) => rows.into_iter().map(HistoryView::of).collect(),
        Err(e) => {
            return render(&not_found_detail(
                &hash,
                format!("archive metadata read failed: {e}"),
            ))
        }
    };
    let now = now_unix_ms();
    let share_links: Vec<ShareLinkView> = match meta.share_links_for(&hash).await {
        Ok(rows) => rows
            .into_iter()
            .map(|l| ShareLinkView::of(l, String::new(), now))
            .collect(),
        Err(e) => {
            return render(&not_found_detail(
                &hash,
                format!("archive metadata read failed: {e}"),
            ))
        }
    };
    // Every per-document metadata read is done: release the lock before the
    // archive-wide neighbour scan and the render, which need not hold it.
    drop(held);
    let rendered_path = path_id
        .and_then(|id| paths.iter().find(|p| p.path_id == id))
        .map(|p| {
            let name_of = |kind: MetaKind| -> Vec<String> {
                assigns
                    .iter()
                    .filter(|a| a.kind == kind)
                    .filter_map(|a| {
                        defs.iter()
                            .find(|d| d.kind == kind && d.definition_id == a.definition_id)
                            .map(|d| d.name.clone())
                    })
                    .collect()
            };
            let ctx = PathContext {
                correspondent: name_of(MetaKind::Correspondent).into_iter().next(),
                document_type: name_of(MetaKind::DocumentType).into_iter().next(),
                title: details.as_ref().and_then(|d| d.title.clone()),
                created_day: details.as_ref().and_then(|d| d.created_day.clone()),
                asn: details.as_ref().and_then(|d| d.asn),
                original_name: row.filename.clone(),
                tags: name_of(MetaKind::Tag),
            };
            render_storage_path(&p.template, &ctx)
        })
        .unwrap_or_default();
    let storage_path_options = paths
        .iter()
        .filter(|p| !p.retired || Some(p.path_id) == path_id)
        .map(|p| PathOption {
            path_id: p.path_id,
            name: p.name.clone(),
            selected: Some(p.path_id) == path_id,
        })
        .collect();
    let custom_fields = custom_defs
        .iter()
        .filter_map(|f| {
            let value = values
                .iter()
                .find(|v| v.field_id == f.field_id)
                .map(|v| v.value.clone());
            (!f.retired || value.is_some()).then(|| FieldEntryView {
                field_id: f.field_id,
                name: f.name.clone(),
                data_type: f.data_type.as_str(),
                value: value.unwrap_or_default(),
                retired: f.retired,
            })
        })
        .collect();
    // Display only: without the neighbour scan the page renders without its
    // newer/older links. Opened from a list that still holds the document,
    // the neighbours are the list's; otherwise (no list, or the document has
    // left it, e.g. a filter no longer matches) they are the archive order.
    let in_list = match dq.list.as_deref() {
        Some(list) => match list_selection(state, scope, list).await {
            Ok((rows, canonical)) => list_neighbours(&rows, &hash).map(|(p, n)| (p, n, canonical)),
            Err(e) => {
                eprintln!("document detail: list neighbour lookup failed: {e}");
                None
            }
        },
        None => None,
    };
    let (newer, older, list_query) = match in_list {
        Some((p, n, canonical)) => (p, n, Some(canonical)),
        None => match visible_rows(state, scope).await {
            Ok(rows) => {
                let (newer, older) = archive_neighbours(&rows, &hash);
                (newer, older, None)
            }
            Err(e) => {
                eprintln!("document detail: neighbour lookup failed: {e} (no newer/older links)");
                (None, None, None)
            }
        },
    };
    let (suggestions, suggestions_note) = suggestions_for(state, &row, &assigns);
    // Local, or freed and readable from its placement (`cold::has_original`).
    let has_original = match ContentSha256::from_hex(&row.content_sha256_hex) {
        Some(k) => crate::cold::has_original(state, &k).await,
        None => false,
    };
    // A PDF is previewed from its first page's image, which a born-digital
    // PDF does not have; every other original previews as before. The probe
    // reads the local copy only, so a freed PDF shows no preview here rather
    // than being downloaded for the detail page; opening it brings it back.
    let preview_available = if has_original && row.mime == "application/pdf" {
        pdf_first_page_has_image(state, &row.content_sha256_hex).await
    } else {
        has_original
    };

    let (corrected, recalled) = row
        .recalled_json
        .as_deref()
        .map(parse_recalled)
        .unwrap_or_default()
        .into_iter()
        .partition(|r| r.applied);
    let in_english = read_in_english(&row);
    let outdated = outdated(&row);
    render(&DocumentDetailTemplate {
        groups: kind_groups(&defs, &assigns),
        reviewed,
        suggestions,
        suggestions_note,
        hash_hex: row.content_sha256_hex,
        filename: row.filename.unwrap_or_else(|| "(untitled)".to_string()),
        title: details
            .as_ref()
            .and_then(|d| d.title.clone())
            .unwrap_or_default(),
        created_day: details
            .as_ref()
            .and_then(|d| d.created_day.clone())
            .unwrap_or_default(),
        asn: details
            .as_ref()
            .and_then(|d| d.asn)
            .map(|n| n.to_string())
            .unwrap_or_default(),
        next_asn,
        mime: row.mime,
        source: row.source,
        page_count: row.page_count,
        confidence: confidence_str(row.mean_confidence, &text),
        low_confidence: unreadable(row.low_confidence, row.mean_confidence, &text),
        outdated,
        ingested_at: format_unix_ms(row.ingested_at_unix_ms),
        text,
        regions,
        fields,
        triples,
        corrected,
        recalled,
        from_inbox,
        has_original,
        read_in_english: in_english,
        preview_available,
        customer,
        customer_choices: scope.choices(),
        notes,
        history,
        share_links,
        newer,
        older,
        list_query,
        storage_path_options,
        rendered_path,
        custom_fields,
        error: None,
    })
}

/// Serve a document's original upload, byte for byte.
///
/// Only for a document the archive holds: a blob without a row (left by a
/// crash between the two writes) is not served. The bytes are re-hashed on
/// read and refused if they no longer match. Always an attachment with
/// `nosniff`, so an upload is never rendered as a page of this origin.
async fn document_original(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path(hash): Path<String>,
) -> Response {
    let (row, bytes) = match load_original(&state, caller.as_ref(), &hash).await {
        Ok(v) => v,
        Err(refused) => return refused,
    };
    original_response(&row, bytes, &hash)
}

/// The original as a download, under its own name and a MIME type a browser
/// will not execute.
pub(crate) fn original_response(row: &DocumentRow, bytes: Vec<u8>, hash: &str) -> Response {
    let name = download_name(row.filename.as_deref(), hash);
    (
        [
            (header::CONTENT_TYPE, download_mime(&row.mime).to_string()),
            (
                header::CONTENT_DISPOSITION,
                content_disposition("attachment", &name),
            ),
            (header::X_CONTENT_TYPE_OPTIONS, "nosniff".to_string()),
            (header::CACHE_CONTROL, "private, no-store".to_string()),
        ],
        bytes,
    )
        .into_response()
}

/// The document row and its integrity-checked original, for a caller who may
/// see the document. Every refusal is a finished error response: an unknown or
/// out-of-scope hash is the same 404, a document stored before originals were
/// kept is a 404 that says so, and a blob that no longer matches its hash is a
/// 500.
async fn load_original(
    state: &Arc<AppState>,
    caller: Option<&Extension<Caller>>,
    hash: &str,
) -> Result<(DocumentRow, Vec<u8>), Response> {
    load_original_in(state, &scope_of(state, caller), hash).await
}

/// [`load_original`] for a given scope. A share link serves with
/// [`Scope::All`]: the link itself is the permission, and the document must
/// still be live (a trashed document is not served).
async fn load_original_in(
    state: &Arc<AppState>,
    scope: &Scope,
    hash: &str,
) -> Result<(DocumentRow, Vec<u8>), Response> {
    let Some(key) = ContentSha256::from_hex(hash) else {
        return Err(fail(StatusCode::NOT_FOUND, "no document with this hash"));
    };
    // Under the hash lock, so the row and original that are served belong to
    // the document whose visibility was checked: a delete and re-upload of the
    // same bytes for another customer cannot slip in between. The lock is
    // released with this function, before any conversion or rendering.
    let held = lock_visible(state, scope, hash, Lifecycle::Live).await?;
    let row = match state.store.get(hash).await {
        Ok(Some(r)) => r,
        Ok(None) => return Err(fail(StatusCode::NOT_FOUND, "no document with this hash")),
        Err(e) => {
            return Err(fail(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("archive read failed: {e}"),
            ))
        }
    };
    // Local first, else a cold placement, checked against the hash
    // (`cold.rs`); still under the hash lock.
    let read = crate::cold::original_bytes(state, &key).await;
    drop(held);
    match read {
        Ok(Some(b)) => Ok((row, b)),
        Ok(None) => Err(fail(
            StatusCode::NOT_FOUND,
            "the original of this document is not available: it was stored before \
             originals were kept. Upload the same file again to attach it.",
        )),
        Err(e) => {
            eprintln!("original {hash}: {e}");
            Err(fail(
                StatusCode::INTERNAL_SERVER_ERROR,
                "the stored original failed its integrity check and is not served",
            ))
        }
    }
}

/// `attachment` or `inline`, with the filename in both the ASCII and the
/// RFC 5987 form.
fn content_disposition(kind: &str, name: &str) -> String {
    format!(
        "{kind}; filename=\"{}\"; filename*=UTF-8''{}",
        ascii_fallback(name),
        percent_encode_filename(name)
    )
}

/// Show the original in the browser: the same bytes as
/// [`document_original`], served inline when they are a web image and as PNG
/// when they are another raster. The type is read from the bytes, never from
/// the stored mime: uploads record `application/octet-stream`. The sandboxing
/// CSP and `nosniff` keep an upload from ever acting as a page of this
/// origin.
async fn document_preview(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path(hash): Path<String>,
) -> Response {
    let (row, bytes) = match load_original(&state, caller.as_ref(), &hash).await {
        Ok(v) => v,
        Err(refused) => return refused,
    };
    let name = download_name(row.filename.as_deref(), &hash);
    let converted = tokio::task::spawn_blocking(move || {
        if crate::ingest::is_pdf(&bytes) {
            pdf_preview(&bytes)
        } else {
            web_preview(bytes)
        }
    })
    .await;
    let (mime, bytes) = match converted {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => {
            return fail(
                StatusCode::UNPROCESSABLE_ENTITY,
                format!("the original cannot be shown as a preview: {e}"),
            )
        }
        Err(e) => {
            return fail(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("preview task failed: {e}"),
            )
        }
    };
    (
        [
            (header::CONTENT_TYPE, mime),
            (
                header::CONTENT_DISPOSITION,
                content_disposition("inline", &name),
            ),
            (header::X_CONTENT_TYPE_OPTIONS, "nosniff".to_string()),
            (header::CACHE_CONTROL, "private, no-store".to_string()),
            (
                header::CONTENT_SECURITY_POLICY,
                "default-src 'none'; sandbox".to_string(),
            ),
        ],
        bytes,
    )
        .into_response()
}

/// The image of a PDF's first page, when it has one the preview can show.
/// The preview route and the detail page both decide through this, so the
/// page never links a preview the route would refuse.
fn pdf_first_page_image(pdf: &[u8]) -> Option<tesseract_ocr_pdf::GreyImage> {
    match tesseract_ocr_pdf::extract_page_image(pdf, 1) {
        Ok(Some(img)) if img.w > 0 && img.h > 0 => Some(img),
        _ => None,
    }
}

/// Whether the stored PDF `hash_hex` has a first-page image to preview.
/// Reads and decodes the original off the async runtime; any failure is "no".
async fn pdf_first_page_has_image(state: &Arc<AppState>, hash_hex: &str) -> bool {
    let Some(key) = ContentSha256::from_hex(hash_hex) else {
        return false;
    };
    let st = state.clone();
    tokio::task::spawn_blocking(move || match st.blobs.get(&key) {
        Ok(Some(bytes)) => pdf_first_page_image(&bytes).is_some(),
        _ => false,
    })
    .await
    .unwrap_or(false)
}

/// The preview of a PDF original: its first page's image, encoded as PNG.
/// There is no page rasterizer, so a page without an embedded image (a
/// born-digital PDF) has no preview.
fn pdf_preview(pdf: &[u8]) -> Result<(String, Vec<u8>), String> {
    let img = pdf_first_page_image(pdf)
        .ok_or_else(|| "this PDF has no page image to preview".to_string())?;
    let (w, h) = (
        u32::try_from(img.w).map_err(|e| e.to_string())?,
        u32::try_from(img.h).map_err(|e| e.to_string())?,
    );
    let grey = image::GrayImage::from_raw(w, h, img.data)
        .ok_or_else(|| "the page image has an inconsistent size".to_string())?;
    let mut png = Vec::new();
    image::DynamicImage::ImageLuma8(grey)
        .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
        .map_err(|e| e.to_string())?;
    Ok(("image/png".to_string(), png))
}

/// The raster formats every browser renders in an `<img>`, with the type the
/// preview is served as. An original in one of these is previewed as stored.
fn web_image_type(format: image::ImageFormat) -> Option<&'static str> {
    match format {
        image::ImageFormat::Png => Some("image/png"),
        image::ImageFormat::Jpeg => Some("image/jpeg"),
        image::ImageFormat::Gif => Some("image/gif"),
        image::ImageFormat::WebP => Some("image/webp"),
        _ => None,
    }
}

/// The preview of an original: its own bytes when the browser can show them,
/// otherwise (PGM, TIFF, BMP, ...) the decoded page encoded as PNG. The format
/// is sniffed from the bytes. The PNG is made on request and never stored,
/// like the archive PDF.
fn web_preview(bytes: Vec<u8>) -> Result<(String, Vec<u8>), String> {
    if let Some(mime) = image::guess_format(&bytes).ok().and_then(web_image_type) {
        return Ok((mime.to_string(), bytes));
    }
    let decoded = crate::decode::decode_image(&bytes)?;
    // 8 bits per channel, keeping colour and alpha: a colour TIFF or BMP keeps
    // its highlights in the preview.
    let page = match (decoded.color().has_color(), decoded.color().has_alpha()) {
        (true, true) => image::DynamicImage::ImageRgba8(decoded.to_rgba8()),
        (true, false) => image::DynamicImage::ImageRgb8(decoded.to_rgb8()),
        (false, true) => image::DynamicImage::ImageLumaA8(decoded.to_luma_alpha8()),
        (false, false) => image::DynamicImage::ImageLuma8(decoded.to_luma8()),
    };
    drop(decoded);
    let mut png = Vec::new();
    page.write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
        .map_err(|e| e.to_string())?;
    Ok(("image/png".to_string(), png))
}

#[derive(serde::Deserialize)]
struct ArchivePdfQuery {
    /// `1` (or `true`) to download instead of viewing inline.
    download: Option<String>,
}

/// One axis of a box in image pixels, from its two rails. Rails are quantized
/// from pixels as `v * 255 / span`, so the start edge is the rail times the
/// span over 255 and the end edge is taken up to the end of its rail step,
/// clamped to the image.
fn rail_span(lo: u8, hi: u8, span: u32) -> (u32, u32) {
    let start = u32::from(lo) * span / 255;
    let end = ((u32::from(hi) + 1) * span).div_ceil(255).min(span);
    (start, end)
}

/// The words of one page for the invisible text layer: the leaf text regions
/// (a region whose descendants carry text contributes only those
/// descendants), each placed at its bounding box scaled from the page's own
/// width and height to the decoded image's.
fn placed_words(
    page: &ogar_doc_ir::DocPage,
    img_w: u32,
    img_h: u32,
) -> Vec<tesseract_ocr_pdf::PlacedWord> {
    fn has_text(region: &ogar_doc_ir::Region) -> bool {
        region.text.as_deref().is_some_and(|t| !t.trim().is_empty())
            || region.cells.iter().any(|c| !c.text.trim().is_empty())
            || region.children.iter().any(has_text)
    }
    fn place(
        text: &str,
        bbox: &ogar_doc_ir::BBoxRail,
        (img_w, img_h): (u32, u32),
        out: &mut Vec<tesseract_ocr_pdf::PlacedWord>,
    ) {
        let (left, right) = rail_span(bbox.tl.x, bbox.br.x, img_w);
        let (top, bottom) = rail_span(bbox.tl.y, bbox.br.y, img_h);
        out.push(tesseract_ocr_pdf::PlacedWord {
            text: text.to_string(),
            box_: (left, top, right, bottom),
        });
    }
    fn walk(
        region: &ogar_doc_ir::Region,
        (img_w, img_h): (u32, u32),
        out: &mut Vec<tesseract_ocr_pdf::PlacedWord>,
    ) {
        if region.children.iter().any(has_text) {
            for child in &region.children {
                walk(child, (img_w, img_h), out);
            }
            return;
        }
        // A table's text lives in its cells, each read at its own place on
        // the page; the region's own text (if any) would only repeat it.
        if region.cells.iter().any(|c| !c.text.trim().is_empty()) {
            let mut cells: Vec<&ogar_doc_ir::TableCell> = region.cells.iter().collect();
            cells.sort_by_key(|c| (c.row, c.col));
            for cell in cells {
                let text = cell.text.trim();
                if !text.is_empty() {
                    place(text, &cell.bbox, (img_w, img_h), out);
                }
            }
            return;
        }
        let Some(text) = region
            .text
            .as_deref()
            .map(str::trim)
            .filter(|t| !t.is_empty())
        else {
            return;
        };
        place(text, &region.bbox, (img_w, img_h), out);
    }

    // The rails are fractions of the page, so the page's own pixel size does
    // not enter the inversion: the decoded image's size does.
    let mut out = Vec::new();
    for region in &page.regions {
        walk(region, (img_w, img_h), &mut out);
    }
    out
}

/// Total grey bytes of page images [`archive_pdf_from_pdf`] holds at once
/// (about 500 MB, roughly 60 scanned A4 pages at 300 dpi). A PDF whose images
/// would exceed it keeps its original instead of being rebuilt.
const ARCHIVE_PDF_PIXEL_BUDGET: usize = 500_000_000;

/// The archive PDF of a PDF original.
///
/// When every page has an embedded image, the PDF is rebuilt from those
/// images with the recognized words as an invisible text layer, one output
/// page per input page. Otherwise (a born-digital or mixed PDF, a page image
/// in an unsupported encoding, a stored page count that disagrees with the
/// file, or images over [`ARCHIVE_PDF_PIXEL_BUDGET`]) the original already
/// carries what it has, so it is returned as is with the document
/// information applied.
///
/// # Errors
/// A message when the file cannot be read, has more than
/// [`crate::ingest::MAX_PDF_PAGES`] pages, or the output cannot be built.
fn archive_pdf_from_pdf(
    pdf: &[u8],
    pages: &[ogar_doc_ir::DocPage],
    info: &tesseract_ocr_pdf::PdfInfo,
) -> Result<Vec<u8>, String> {
    let count = tesseract_ocr_pdf::pdf_page_count(pdf).map_err(|e| e.to_string())?;
    if count > crate::ingest::MAX_PDF_PAGES {
        return Err(format!(
            "this PDF has {count} pages; at most {} are supported",
            crate::ingest::MAX_PDF_PAGES
        ));
    }
    if let Some(rebuilt) = rebuild_from_page_images(pdf, pages, count)? {
        return tesseract_ocr_pdf::with_document_info(&rebuilt, info).map_err(|e| e.to_string());
    }
    tesseract_ocr_pdf::with_document_info(pdf, info).map_err(|e| e.to_string())
}

/// The rebuilt searchable PDF, or `None` when the original must be kept (see
/// [`archive_pdf_from_pdf`]).
fn rebuild_from_page_images(
    pdf: &[u8],
    pages: &[ogar_doc_ir::DocPage],
    count: usize,
) -> Result<Option<Vec<u8>>, String> {
    if pages.len() != count {
        return Ok(None);
    }
    let mut rebuilt = Vec::with_capacity(count);
    let mut held_bytes = 0_usize;
    for (index, doc_page) in pages.iter().enumerate() {
        let Ok(number) = u32::try_from(index + 1) else {
            return Ok(None);
        };
        let img = match tesseract_ocr_pdf::extract_page_image(pdf, number) {
            Ok(Some(img)) if img.w > 0 && img.h > 0 => img,
            _ => return Ok(None),
        };
        held_bytes = held_bytes.saturating_add(img.data.len());
        if held_bytes > ARCHIVE_PDF_PIXEL_BUDGET {
            return Ok(None);
        }
        let words = placed_words(doc_page, img.w as u32, img.h as u32);
        rebuilt.push(tesseract_ocr_pdf::PageOcr { grey: img, words });
    }
    let (out, _report) =
        tesseract_ocr_pdf::render_searchable_pdf(&rebuilt, 300).map_err(|e| e.to_string())?;
    Ok(Some(out))
}

/// The archive version of a document: a searchable PDF built on request from
/// the original and the stored recognition, never stored itself. It carries
/// the deployment's name as author and creator in the PDF's document
/// information. Inline by default; `?download=1` makes it an attachment.
async fn document_archive_pdf(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path(hash): Path<String>,
    Query(q): Query<ArchivePdfQuery>,
) -> Response {
    let (row, bytes) = match load_original(&state, caller.as_ref(), &hash).await {
        Ok(v) => v,
        Err(refused) => return refused,
    };
    let download = matches!(q.download.as_deref(), Some("1" | "true"));
    archive_pdf_response(row, bytes, &hash, download).await
}

/// The searchable archive PDF built from the original and its recognized
/// words, inline or as a download.
async fn archive_pdf_response(
    row: DocumentRow,
    bytes: Vec<u8>,
    hash: &str,
    download: bool,
) -> Response {
    let ir = match row.doc_ir() {
        Ok(ir) => ir,
        Err(e) => {
            return fail(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("stored doc.v1 is corrupt: {e}"),
            )
        }
    };
    let pages = ir.pages;
    let name = download_name(row.filename.as_deref(), hash);
    let stem = name
        .rsplit_once('.')
        .map(|(s, _)| s)
        .filter(|s| !s.is_empty())
        .unwrap_or(&name)
        .to_string();
    let brand = crate::branding::get().name.clone();
    let info = tesseract_ocr_pdf::PdfInfo {
        title: Some(stem.clone()),
        author: Some(brand.clone()),
        subject: None,
        creator: Some(brand),
        producer: Some("tesseract-rs".to_string()),
    };

    let built = tokio::task::spawn_blocking(move || -> Result<Vec<u8>, String> {
        if crate::ingest::is_pdf(&bytes) {
            return archive_pdf_from_pdf(&bytes, &pages, &info);
        }
        let page = pages.into_iter().next();
        let (data, w, h) = crate::decode::decode_grey(&bytes)?;
        let words = page
            .map(|p| placed_words(&p, w as u32, h as u32))
            .unwrap_or_default();
        let page = tesseract_ocr_pdf::PageOcr {
            grey: tesseract_ocr_pdf::GreyImage { data, w, h },
            words,
        };
        let (pdf, _report) =
            tesseract_ocr_pdf::render_searchable_pdf(&[page], 300).map_err(|e| e.to_string())?;
        tesseract_ocr_pdf::with_document_info(&pdf, &info).map_err(|e| e.to_string())
    })
    .await;
    let pdf = match built {
        Ok(Ok(pdf)) => pdf,
        Ok(Err(e)) => {
            return fail(
                StatusCode::UNPROCESSABLE_ENTITY,
                format!("the archive PDF could not be built: {e}"),
            )
        }
        Err(e) => {
            return fail(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("archive PDF task failed: {e}"),
            )
        }
    };

    let kind = if download { "attachment" } else { "inline" };
    (
        [
            (header::CONTENT_TYPE, "application/pdf".to_string()),
            (
                header::CONTENT_DISPOSITION,
                content_disposition(kind, &format!("{stem}.pdf")),
            ),
            (header::X_CONTENT_TYPE_OPTIONS, "nosniff".to_string()),
            (header::CACHE_CONTROL, "private, no-store".to_string()),
        ],
        pdf,
    )
        .into_response()
}

/// The stored MIME type when it is a plain raster image type or exactly
/// `application/pdf`, else `application/octet-stream`. The stored value comes from the upload request,
/// so it is not trusted to name anything a browser would execute.
fn download_mime(mime: &str) -> &str {
    if mime == "application/pdf" {
        return mime;
    }
    let plain = mime.len() <= 64
        && mime.strip_prefix("image/").is_some_and(|sub| {
            !sub.is_empty()
                && !sub.contains("svg")
                && sub
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"+-.".contains(&b))
        });
    if plain {
        mime
    } else {
        "application/octet-stream"
    }
}

/// The stored filename without any directory part, or the hash when there is
/// none.
fn download_name(filename: Option<&str>, hash: &str) -> String {
    filename
        .and_then(|f| f.rsplit(['/', '\\']).next())
        .map(str::trim)
        .filter(|f| !f.is_empty() && *f != "." && *f != "..")
        .map_or_else(|| hash.to_string(), str::to_string)
}

/// The filename with every character outside printable ASCII, and the two
/// that would end the quoted string, replaced by `_`.
fn ascii_fallback(name: &str) -> String {
    name.chars()
        .map(|c| {
            if (c.is_ascii_graphic() && c != '"' && c != '\\') || c == ' ' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// RFC 5987 encoding for `filename*`.
fn percent_encode_filename(name: &str) -> String {
    let mut out = String::new();
    for b in name.bytes() {
        if b.is_ascii_alphanumeric() || b"!#$&+-.^_`|~".contains(&b) {
            out.push(char::from(b));
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// "Delete" on a document page moves it to the trash (paperless-ngx soft
/// delete): the row, original, metadata and search entry stay, and the document
/// leaves every list and search until it is restored. Only the trash's own
/// route ([`trash_delete`]) removes anything. The caller's access is checked
/// under the document's hash lock, so a move to another customer while the
/// request waits for it is honoured.
async fn document_delete(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path(hash): Path<String>,
) -> Result<Redirect, Response> {
    let scope = scope_of(&state, caller.as_ref());
    let _held = lock_visible(&state, &scope, &hash, Lifecycle::Live).await?;
    state
        .store
        .meta()
        .trash(&hash, now_unix_ms(), view_owner(caller.as_ref()))
        .await
        .map_err(|e| meta_fail(&e))?;
    record(&state, caller.as_ref(), &hash, HistoryAction::Trashed, "").await;
    state.replicate_metadata();
    Ok(Redirect::to("/documents"))
}

#[derive(serde::Deserialize)]
struct ReadAgainForm {
    ocr_lang: String,
}

/// Read a document again from its original (paperless-ngx's "Reprocess"), as a
/// task like an upload: its page forwards to the document when it is done. Who
/// may do it is checked before the reading and, under the document's lock,
/// before the result is written.
async fn document_read_again(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path(hash): Path<String>,
    Form(form): Form<ReadAgainForm>,
) -> Result<Redirect, Response> {
    let Some(lang) = OcrLang::parse(&form.ocr_lang) else {
        return Err(fail(
            StatusCode::BAD_REQUEST,
            "the document language must be deu or eng",
        ));
    };
    let (row, bytes) = load_original(&state, caller.as_ref(), &hash).await?;
    let key = ContentSha256::from_hex(&hash)
        .ok_or_else(|| fail(StatusCode::NOT_FOUND, "no document with this hash"))?;
    let customer = state
        .store
        .meta()
        .customer_of(&hash)
        .await
        .map_err(|e| store_fail(&e))?;
    let id = state.tasks.start(
        row.filename.clone().unwrap_or_else(|| hash.clone()),
        customer,
        now_unix_ms(),
    );
    tokio::spawn(async move {
        let status = read_again_status(&state, caller.as_ref(), &key, &row, bytes, lang).await;
        state.tasks.finish(id, status, now_unix_ms());
    });
    Ok(Redirect::to(&format!("/tasks/{id}")))
}

/// Read one loaded document again, record it, and say how it went.
async fn read_again_status(
    state: &Arc<AppState>,
    caller: Option<&Extension<Caller>>,
    key: &ContentSha256,
    row: &DocumentRow,
    bytes: Vec<u8>,
    lang: OcrLang,
) -> TaskStatus {
    let hash = &row.content_sha256_hex;
    let scope = scope_of(state, caller);
    let lock = || async {
        lock_visible(state, &scope, hash, Lifecycle::Live)
            .await
            .ok()
    };
    match read_again(state, key, bytes, row, lang, lock).await {
        Ok(()) => {
            let action = HistoryAction::ReadAgain;
            record(state, caller, hash, action, lang.as_str()).await;
            state.replicate_metadata();
            TaskStatus::Stored { hash: hash.clone() }
        }
        Err(IngestError::Hidden) => TaskStatus::Failed {
            message: "the document is no longer in the archive".into(),
        },
        Err(e) => TaskStatus::Failed {
            message: format!("reading the document again failed: {e}"),
        },
    }
}

/// Read several documents again, one after the other in the background, with
/// one task each. The caller has checked that every one may be seen; each is
/// checked again when its turn comes. A document keeps the language it was
/// read in (see [`read_in_english`]).
async fn read_many_again(
    state: Arc<AppState>,
    caller: Option<Extension<Caller>>,
    hashes: Vec<String>,
) -> Result<Redirect, Response> {
    let mut queue = Vec::with_capacity(hashes.len());
    for hash in hashes {
        let row = state.store.get(&hash).await.map_err(|e| store_fail(&e))?;
        let name = row.and_then(|r| r.filename).unwrap_or_else(|| hash.clone());
        let customer = state.store.meta().customer_of(&hash).await;
        let customer = customer.map_err(|e| store_fail(&e))?;
        queue.push((hash, name, customer));
    }
    let queue: Vec<(String, u64)> = queue
        .into_iter()
        .map(|(hash, name, customer)| (hash, state.tasks.start(name, customer, now_unix_ms())))
        .collect();
    tokio::spawn(async move {
        for (hash, id) in queue {
            let loaded = load_original(&state, caller.as_ref(), &hash).await.ok();
            let status = match loaded.zip(ContentSha256::from_hex(&hash)) {
                Some(((row, bytes), key)) => {
                    let lang = if read_in_english(&row) {
                        OcrLang::Eng
                    } else {
                        OcrLang::Deu
                    };
                    read_again_status(&state, caller.as_ref(), &key, &row, bytes, lang).await
                }
                None => TaskStatus::Failed {
                    message: "the original of this document is not available".into(),
                },
            };
            state.tasks.finish(id, status, now_unix_ms());
        }
    });
    Ok(Redirect::to("/tasks"))
}

/// Take a document out of the trash and open it.
async fn trash_restore(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path(hash): Path<String>,
) -> Result<Redirect, Response> {
    let scope = scope_of(&state, caller.as_ref());
    let _held = lock_visible(&state, &scope, &hash, Lifecycle::Trashed).await?;
    state
        .store
        .meta()
        .restore(&hash)
        .await
        .map_err(|e| store_fail(&e))?;
    record(&state, caller.as_ref(), &hash, HistoryAction::Restored, "").await;
    state.replicate_metadata();
    Ok(Redirect::to(&format!("/documents/{hash}")))
}

/// Delete a document in the trash for good: row, search entry, original and the
/// S3 copy, removed by [`delete_document_and_original`].
async fn trash_delete(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path(hash): Path<String>,
) -> Response {
    let scope = scope_of(&state, caller.as_ref());
    // The search-index delete only runs when the archive delete actually
    // succeeded. Doing both unconditionally (codex P1 on PR #88) meant a
    // transient LanceDB failure left the document ARCHIVED but UNSEARCHABLE
    // -- worse than doing nothing, and silently so, since the redirect below
    // looks identical to a real success either way. Gating on success keeps
    // a failed delete's outcome identical to the pre-delete state (both
    // stores untouched) rather than a half-deleted one.
    //
    // The hash lock is held across the row and original deletes so a
    // concurrent upload of the same file cannot write its original in between
    // and then lose it to this delete. The sequence runs in its own task that
    // owns the lock: if the request is cancelled (the client goes away), the
    // task still finishes and releases the lock only after the original is
    // gone. Holding the guard in the handler would drop it on cancellation
    // while a started unlink kept running. The caller's access is checked in
    // that task too, under the lock, so a move to another customer, or a
    // restore, while the delete waits for it is honoured.
    let task = tokio::spawn(delete_document_and_original(
        state,
        hash,
        scope,
        Lifecycle::Trashed,
    ));
    match task.await {
        Ok(Err(refused)) => return refused,
        Ok(Ok(())) => {}
        Err(e) => eprintln!("delete task failed: {e}"),
    }
    Redirect::to("/trash").into_response()
}

/// Delete every document in the caller's scope that is in the trash, one at a
/// time through the same sequence as [`trash_delete`], each under its own lock.
/// A document restored or moved out of the caller's scope since the list was
/// read answers 404 inside its task and is skipped. If the request is
/// cancelled, the document being deleted still finishes; the rest stay in the
/// trash.
async fn trash_empty(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
) -> Response {
    let scope = scope_of(&state, caller.as_ref());
    let hashes: Vec<String> = match trashed_rows(&state, &scope).await {
        Ok(rows) => rows.into_iter().map(|r| r.content_sha256_hex).collect(),
        Err(e) => {
            return fail(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("archive read failed: {e}"),
            )
        }
    };
    for hash in hashes {
        let task = tokio::spawn(delete_document_and_original(
            state.clone(),
            hash,
            scope.clone(),
            Lifecycle::Trashed,
        ));
        match task.await {
            // `Ok(Err(_))` is a document restored or moved since the list was read.
            Ok(_) => {}
            Err(e) => eprintln!("empty trash: delete task failed: {e}"),
        }
    }
    Redirect::to("/trash").into_response()
}

/// Days a trashed document is kept before [`purge_trash`] deletes it, when
/// `PAPERLESS_EMPTY_TRASH_DELAY` is unset: paperless-ngx's `EMPTY_TRASH_DELAY`
/// default.
pub const DEFAULT_EMPTY_TRASH_DAYS: u32 = 30;

/// One day in milliseconds.
const DAY_MS: i64 = 24 * 60 * 60 * 1000;

/// `PAPERLESS_EMPTY_TRASH_DELAY`: whole days, `0` to keep the trash until it
/// is emptied by hand. Unset or blank is [`DEFAULT_EMPTY_TRASH_DAYS`].
///
/// # Errors
/// A value that is not a whole number of days.
pub fn empty_trash_days(var: Option<&str>) -> Result<u32, String> {
    match var.map(str::trim).filter(|v| !v.is_empty()) {
        None => Ok(DEFAULT_EMPTY_TRASH_DAYS),
        Some(v) => v.parse().map_err(|_| {
            format!("PAPERLESS_EMPTY_TRASH_DELAY must be a whole number of days, got {v:?}")
        }),
    }
}

/// When a document moved to the trash at `trashed_ms` is deleted for good, or
/// `None` when the trash is never emptied automatically.
fn purge_at(trashed_ms: i64, days: u32) -> Option<i64> {
    (days > 0).then(|| trashed_ms.saturating_add(i64::from(days).saturating_mul(DAY_MS)))
}

/// Delete for good every document that has been in the trash for `days` or
/// longer at `now_ms`, through the same sequence as a manual delete, each under
/// its own lock. `days == 0` deletes nothing. A document restored since the
/// trash was read is skipped. Returns how many were deleted.
pub(crate) async fn purge_trash(state: Arc<AppState>, now_ms: i64, days: u32) -> usize {
    let trashed = match state.store.meta().trashed().await {
        Ok(t) => t,
        Err(e) => {
            eprintln!("trash: read failed, nothing deleted: {e}");
            return 0;
        }
    };
    let mut due: Vec<String> = trashed
        .into_values()
        .filter(|t| purge_at(t.trashed_ms, days).is_some_and(|at| at <= now_ms))
        .map(|t| t.content_sha256_hex)
        .collect();
    due.sort();
    let mut deleted = 0;
    for hash in due {
        let task = tokio::spawn(delete_document_and_original(
            state.clone(),
            hash,
            Scope::All,
            Lifecycle::Trashed,
        ));
        match task.await {
            Ok(Ok(())) => deleted += 1,
            // Restored (or deleted by hand) since the trash was read.
            Ok(Err(_)) => {}
            Err(e) => eprintln!("trash: delete task failed: {e}"),
        }
    }
    deleted
}

/// Every document in the trash the scope may see, newest trashed first.
async fn trashed_rows(
    state: &AppState,
    scope: &Scope,
) -> Result<Vec<DocumentRow>, tesseract_paperless::store::StoreError> {
    let total = state.store.count().await?;
    let rows = state.store.list(total.max(1)).await?;
    let mut rows = filter_trashed(state, scope, rows).await?;
    let trash = state.store.meta().trashed().await?;
    let when = |r: &DocumentRow| trash.get(&r.content_sha256_hex).map_or(0, |t| t.trashed_ms);
    rows.sort_by(|a, b| {
        when(b)
            .cmp(&when(a))
            .then_with(|| a.content_sha256_hex.cmp(&b.content_sha256_hex))
    });
    Ok(rows)
}

/// A row on the trash page.
struct TrashItem {
    hash_hex: String,
    filename: String,
    /// When it was moved to the trash, formatted.
    trashed: String,
    /// Who moved it there, or an em dash.
    trashed_by: String,
    /// When it is deleted for good, formatted; empty when the trash is not
    /// emptied automatically.
    purge_on: String,
}

#[derive(Template)]
#[template(path = "trash.html")]
struct TrashTemplate {
    items: Vec<TrashItem>,
    error: Option<String>,
    /// [`AppState::empty_trash_days`]; `0` when the trash is kept.
    empty_after_days: u32,
}

/// The trash page: the caller's trashed documents with restore, permanent
/// delete and empty-trash actions.
async fn trash_page(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
) -> Html<String> {
    let scope = scope_of(&state, caller.as_ref());
    let read = async {
        let mut rows = trashed_rows(&state, &scope).await?;
        let meta = state.store.meta();
        let trash = meta.trashed().await?;
        // Display only: a failed read leaves the filenames in place.
        match meta.all_details().await {
            Ok(details) => overlay_titles(&mut rows, &details),
            Err(e) => eprintln!("trash: details read failed: {e} (filenames shown)"),
        }
        let items: Vec<TrashItem> = rows
            .into_iter()
            .map(|r| {
                let t = trash.get(&r.content_sha256_hex);
                TrashItem {
                    trashed: t.map_or_else(String::new, |t| format_unix_ms(t.trashed_ms)),
                    purge_on: t
                        .and_then(|t| purge_at(t.trashed_ms, state.empty_trash_days))
                        .map_or_else(String::new, format_unix_ms),
                    trashed_by: t
                        .and_then(|t| t.trashed_by.clone())
                        .unwrap_or_else(|| "\u{2014}".to_string()),
                    filename: r.filename.unwrap_or_else(|| "(untitled)".to_string()),
                    hash_hex: r.content_sha256_hex,
                }
            })
            .collect();
        Ok::<_, tesseract_paperless::store::StoreError>(items)
    };
    match read.await {
        Ok(items) => render(&TrashTemplate {
            items,
            error: None,
            empty_after_days: state.empty_trash_days,
        }),
        Err(e) => render(&TrashTemplate {
            items: Vec::new(),
            error: Some(format!("archive read failed: {e}")),
            empty_after_days: state.empty_trash_days,
        }),
    }
}

/// The permanent delete sequence behind [`trash_delete`] and [`trash_empty`]:
/// row (which also removes the document's metadata, its trash row included),
/// search entry, then original, under the document's hash lock, after checking
/// under that lock that `scope` covers the document and that it is on the
/// `life` side of the trash.
/// A document inside its retention period with no deletion decision on record
/// is refused (409) and stays in the trash (`retention.rs`); the purge and
/// "empty trash" skip it.
async fn delete_document_and_original(
    state: Arc<AppState>,
    hash: String,
    scope: Scope,
    life: Lifecycle,
) -> Result<(), Response> {
    let _held = lock_visible(&state, &scope, &hash, life).await?;
    delete_held(&state, &hash).await
}

/// The permanent delete of a contract, doc or wiki page (the collection API's
/// delete): under the hash lock, the document must still be in `collection`
/// and covered by `scope`, in the trash or not; then the same sequence as the
/// archive's ([`delete_held`]), its retention check included.
pub(crate) async fn delete_in_collection(
    state: Arc<AppState>,
    hash: String,
    collection: Collection,
    scope: Scope,
) -> Result<(), Response> {
    let Some(key) = ContentSha256::from_hex(&hash) else {
        return Err(fail(StatusCode::NOT_FOUND, "no document with this hash"));
    };
    let _held = state.hash_lock(&key).lock_owned().await;
    let meta = state.store.meta();
    let visible = async {
        if state.store.get(&hash).await?.is_none() || meta.collection_of(&hash).await? != collection
        {
            return Ok(false);
        }
        let customer = meta.customer_of(&hash).await?;
        Ok::<_, tesseract_paperless::store::StoreError>(scope.covers(customer.as_deref()))
    };
    if !matches!(visible.await, Ok(true)) {
        return Err(fail(StatusCode::NOT_FOUND, "no document with this hash"));
    }
    delete_held(&state, &hash).await
}

/// Row, search entry, original and S3 copy of `hash`, after the retention
/// check. The caller holds the document's hash lock and has checked who may
/// delete it.
async fn delete_held(state: &Arc<AppState>, hash: &str) -> Result<(), Response> {
    let hash = hash.to_string();
    // Retention (O-4): inside its period a document is deleted only with a
    // decision on record. A failed check deletes nothing.
    match crate::retention::hold(state, &hash, now_unix_ms()).await {
        Ok(crate::retention::Hold::Until(until)) => {
            return Err(fail(
                StatusCode::CONFLICT,
                format!(
                    "This document is kept until {} (retention period). It is deleted before \
                     then only once a deletion decision for it is recorded.",
                    crate::retention::day_of(until)
                ),
            ))
        }
        Ok(_) => {}
        Err(e) => {
            return Err(fail(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("retention check failed, nothing deleted: {e}"),
            ))
        }
    }
    let key = ContentSha256::from_hex(&hash);
    match state.store.delete(&hash).await {
        Ok(()) => {
            // Same off-runtime dispatch as every other search-index write.
            let st = state.clone();
            let hash_for_index = hash.clone();
            match tokio::task::spawn_blocking(move || st.search.delete_document(&hash_for_index))
                .await
            {
                Ok(Err(e)) => eprintln!("delete {hash} from search index failed: {e}"),
                Err(e) => eprintln!("delete {hash} from search index task failed: {e}"),
                Ok(Ok(())) => {}
            }
            // The original goes after its row: a failure here leaves an
            // unreferenced blob, never a row without its original.
            if let Some(key) = key {
                let st = state.clone();
                match tokio::task::spawn_blocking(move || st.blobs.delete(&key)).await {
                    Ok(Err(e)) => eprintln!("delete original of {hash} failed: {e}"),
                    Err(e) => eprintln!("delete original of {hash} task failed: {e}"),
                    Ok(Ok(())) => {}
                }
            }
            // Then the S3 copy, record before original (`docs/RECOVERY.md` §4),
            // in the background: the delete answers without waiting for S3.
            // A failure leaves the S3 objects; a later restore would bring the
            // document back, so it is logged with the hash.
            state.replicate_delete(&hash);
        }
        Err(e) => eprintln!("delete {hash} from archive failed: {e} (search index left untouched)"),
    }
    Ok(())
}

// ---- metadata: errors ------------------------------------------------------

/// A short error page with a real status code. Reuses the index template's
/// error banner, the same surface `upload` shows its failures on.
fn fail(status: StatusCode, msg: impl Into<String>) -> Response {
    (
        status,
        render(&IndexTemplate {
            error: Some(msg.into()),
            // The upload form under an error page re-checks on submit.
            customer_choices: None,
        }),
    )
        .into_response()
}

fn meta_fail(e: &MetaError) -> Response {
    let status = match e {
        MetaError::NameTaken { .. } | MetaError::AsnTaken { .. } | MetaError::NameInUse(_) => {
            StatusCode::CONFLICT
        }
        MetaError::UnknownDefinition { .. }
        | MetaError::UnknownStoragePath(_)
        | MetaError::UnknownField(_) => StatusCode::NOT_FOUND,
        MetaError::InvalidCustomer
        | MetaError::InvalidDetails(_)
        | MetaError::InvalidNote(_)
        | MetaError::InvalidView(_)
        | MetaError::InvalidShareLink(_)
        | MetaError::InvalidWorkflow(_)
        | MetaError::InvalidField(_)
        | MetaError::InvalidTemplate(_)
        | MetaError::InvalidValue(_) => StatusCode::BAD_REQUEST,
        MetaError::Store(_) => StatusCode::INTERNAL_SERVER_ERROR,
    };
    fail(status, e.to_string())
}

fn store_fail(e: &tesseract_paperless::store::StoreError) -> Response {
    fail(
        StatusCode::INTERNAL_SERVER_ERROR,
        format!("archive write failed: {e}"),
    )
}

/// An unknown kind string is a 400.
fn parse_kind(s: &str) -> Result<MetaKind, Response> {
    MetaKind::parse(s).ok_or_else(|| {
        fail(
            StatusCode::BAD_REQUEST,
            format!("unknown kind {s:?} (expected correspondent, document_type or tag)"),
        )
    })
}

/// A name must have content once trimmed; `MetaStore` accepts an empty one,
/// so the check is here.
fn require_name(name: &str) -> Result<&str, Response> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        Err(fail(StatusCode::BAD_REQUEST, "a name must not be empty"))
    } else {
        Ok(trimmed)
    }
}

/// Back to the document page; when the form came from the inbox
/// (`from=inbox`), keep that origin so the inbox actions stay on the page.
fn back_to_document(hash: &str, from: Option<&str>) -> Redirect {
    if from == Some("inbox") {
        Redirect::to(&format!("/documents/{hash}?from=inbox"))
    } else {
        Redirect::to(&format!("/documents/{hash}"))
    }
}

// ---- metadata: document actions -------------------------------------------

#[derive(serde::Deserialize)]
struct AssignForm {
    kind: String,
    definition_id: u32,
    /// `inbox` when the page was opened from the inbox (see `back_to_document`).
    #[serde(default)]
    from: Option<String>,
}

#[derive(serde::Deserialize)]
struct ReviewForm {
    reviewed: String,
    /// `inbox`: after marking reviewed, open the next document still to
    /// review (or the empty inbox). Absent: back to this document.
    #[serde(default)]
    next: Option<String>,
    /// `inbox` when the page was opened from the inbox (see `back_to_document`).
    #[serde(default)]
    from: Option<String>,
}

/// Manual assign: `Source::Manual`. Single-valued kinds replace.
async fn document_assign(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path(hash): Path<String>,
    Form(f): Form<AssignForm>,
) -> Result<Redirect, Response> {
    let kind = parse_kind(&f.kind)?;
    let _held = lock_visible(
        &state,
        &scope_of(&state, caller.as_ref()),
        &hash,
        Lifecycle::Live,
    )
    .await?;
    state
        .store
        .meta()
        .assign(&hash, kind, f.definition_id, Source::Manual, now_unix_ms())
        .await
        .map_err(|e| meta_fail(&e))?;
    let detail = definition_detail(&state, kind, f.definition_id).await;
    record(
        &state,
        caller.as_ref(),
        &hash,
        HistoryAction::Assigned,
        &detail,
    )
    .await;
    state.replicate_metadata();
    Ok(back_to_document(&hash, f.from.as_deref()))
}

async fn document_unassign(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path(hash): Path<String>,
    Form(f): Form<AssignForm>,
) -> Result<Redirect, Response> {
    let kind = parse_kind(&f.kind)?;
    let _held = lock_visible(
        &state,
        &scope_of(&state, caller.as_ref()),
        &hash,
        Lifecycle::Live,
    )
    .await?;
    state
        .store
        .meta()
        .unassign(&hash, kind, f.definition_id)
        .await
        .map_err(|e| store_fail(&e))?;
    let detail = definition_detail(&state, kind, f.definition_id).await;
    record(
        &state,
        caller.as_ref(),
        &hash,
        HistoryAction::Unassigned,
        &detail,
    )
    .await;
    state.replicate_metadata();
    Ok(back_to_document(&hash, f.from.as_deref()))
}

// ---- bulk edit ---------------------------------------------------------------

/// Most documents one bulk edit may name: two list pages.
const BULK_MAX: usize = 2 * PAGE_SIZE;

/// What a bulk edit does to every selected document.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BulkAction {
    /// Assign a definition manually; a single-valued kind replaces.
    Assign(MetaKind, u32),
    /// Remove one definition.
    Remove(MetaKind, u32),
    /// Move to the trash.
    Trash,
    /// Read the text of the originals again.
    ReadAgain,
}

/// A parsed bulk edit form.
#[derive(Debug, PartialEq, Eq)]
struct BulkRequest {
    /// The selected documents, sorted and without duplicates: the order the
    /// hash locks are taken in, so two overlapping bulk edits cannot deadlock.
    hashes: Vec<String>,
    action: BulkAction,
    /// Where to go afterwards: the list with the caller's search and filters.
    back: String,
}

/// Parse the bulk form: `hash` once per selected document, `action`
/// (`assign`, `remove`, `trash` or `read_again`), `target` (`<kind>:<id>`, for assign and
/// remove) and `back` (the list's query string). Everything is checked before
/// anything is locked or written.
fn parse_bulk(body: &[u8]) -> Result<BulkRequest, String> {
    let mut hashes = Vec::new();
    let (mut action, mut target, mut back) = (None, None, String::new());
    for (k, v) in url::form_urlencoded::parse(body) {
        match k.as_ref() {
            "hash" => {
                if ContentSha256::from_hex(&v).is_none() {
                    return Err(format!("not a document hash: {v:?}"));
                }
                hashes.push(v.into_owned());
            }
            "action" => action = Some(v.into_owned()),
            "target" => target = Some(v.into_owned()),
            "back" => back = v.into_owned(),
            _ => {}
        }
    }
    hashes.sort_unstable();
    hashes.dedup();
    if hashes.is_empty() {
        return Err("select at least one document".into());
    }
    if hashes.len() > BULK_MAX {
        return Err(format!("select at most {BULK_MAX} documents at once"));
    }
    let target = || -> Result<(MetaKind, u32), String> {
        let t = target
            .as_deref()
            .filter(|t| !t.is_empty())
            .ok_or("choose what to assign or remove")?;
        let (kind, id) = t
            .split_once(':')
            .ok_or_else(|| format!("bad target {t:?}"))?;
        let kind = MetaKind::parse(kind).ok_or_else(|| format!("unknown kind {kind:?}"))?;
        let id = id
            .parse()
            .map_err(|_| format!("bad definition id {id:?}"))?;
        Ok((kind, id))
    };
    let action = match action.as_deref() {
        Some("assign") => {
            let (k, id) = target()?;
            BulkAction::Assign(k, id)
        }
        Some("remove") => {
            let (k, id) = target()?;
            BulkAction::Remove(k, id)
        }
        Some("trash") => BulkAction::Trash,
        Some("read_again") => BulkAction::ReadAgain,
        other => return Err(format!("unknown action {other:?}")),
    };
    // `back` is appended to a fixed path, so only query-string characters are
    // allowed: no scheme, host, path or header break can be smuggled in.
    let query_char = |c: char| c.is_ascii_alphanumeric() || "%&=+._~-,".contains(c);
    if back.len() > 2048 || !back.chars().all(query_char) {
        return Err("bad return address".into());
    }
    let back = if back.is_empty() {
        "/documents".to_string()
    } else {
        format!("/documents?{back}")
    };
    Ok(BulkRequest {
        hashes,
        action,
        back,
    })
}

/// Bulk edit from the document list: assign or remove one definition on every
/// selected document, or move them all to the trash. Every document is checked
/// under its hash lock before anything is written, so one document the caller
/// may not see (another customer's, trashed, unknown) refuses the whole batch
/// with the same 404 a single-document action gives, and changes nothing.
/// The write is one batch per table, not one per document.
async fn documents_bulk(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    body: axum::body::Bytes,
) -> Result<Redirect, Response> {
    let req = parse_bulk(&body).map_err(|m| fail(StatusCode::BAD_REQUEST, m))?;
    let scope = scope_of(&state, caller.as_ref());
    let mut held = Vec::with_capacity(req.hashes.len());
    for hash in &req.hashes {
        held.push(lock_visible(&state, &scope, hash, Lifecycle::Live).await?);
    }
    if req.action == BulkAction::ReadAgain {
        drop(held);
        return read_many_again(state, caller, req.hashes).await;
    }
    let meta = state.store.meta();
    match req.action {
        BulkAction::Assign(kind, id) => meta
            .assign_many(&req.hashes, kind, id, Source::Manual, now_unix_ms())
            .await
            .map_err(|e| meta_fail(&e))?,
        BulkAction::Remove(kind, id) => meta
            .unassign_many(&req.hashes, kind, id)
            .await
            .map_err(|e| store_fail(&e))?,
        BulkAction::Trash => meta
            .trash_many(&req.hashes, now_unix_ms(), view_owner(caller.as_ref()))
            .await
            .map_err(|e| meta_fail(&e))?,
        BulkAction::ReadAgain => unreachable!("handled above"),
    }
    let (action, detail) = match req.action {
        BulkAction::Assign(kind, id) => (
            HistoryAction::Assigned,
            definition_detail(&state, kind, id).await,
        ),
        BulkAction::Remove(kind, id) => (
            HistoryAction::Unassigned,
            definition_detail(&state, kind, id).await,
        ),
        BulkAction::Trash => (HistoryAction::Trashed, String::new()),
        BulkAction::ReadAgain => unreachable!("handled above"),
    };
    record_many(&state, caller.as_ref(), &req.hashes, action, &detail).await;
    drop(held);
    state.replicate_metadata();
    Ok(Redirect::to(&req.back))
}

/// Accept an AUTO suggestion: exactly one `AutoAccepted` assignment and
/// NOTHING else. It never marks the document reviewed (spec R3a, G5).
async fn document_accept(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path(hash): Path<String>,
    Form(f): Form<AssignForm>,
) -> Result<Redirect, Response> {
    let kind = parse_kind(&f.kind)?;
    let _held = lock_visible(
        &state,
        &scope_of(&state, caller.as_ref()),
        &hash,
        Lifecycle::Live,
    )
    .await?;
    state
        .store
        .meta()
        .assign(
            &hash,
            kind,
            f.definition_id,
            Source::AutoAccepted,
            now_unix_ms(),
        )
        .await
        .map_err(|e| meta_fail(&e))?;
    let detail = definition_detail(&state, kind, f.definition_id).await;
    record(
        &state,
        caller.as_ref(),
        &hash,
        HistoryAction::SuggestionAccepted,
        &detail,
    )
    .await;
    state.replicate_metadata();
    Ok(back_to_document(&hash, f.from.as_deref()))
}

/// The reviewed toggle: `reviewed=true` marks, `reviewed=false` clears.
async fn document_review(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path(hash): Path<String>,
    Form(f): Form<ReviewForm>,
) -> Result<Redirect, Response> {
    let scope = scope_of(&state, caller.as_ref());
    let held = lock_visible(&state, &scope, &hash, Lifecycle::Live).await?;
    // Validate `next` before anything is written: a refused request changes nothing.
    let to_inbox = match f.next.as_deref() {
        None | Some("") => false,
        Some("inbox") => true,
        Some(other) => {
            return Err(fail(
                StatusCode::BAD_REQUEST,
                format!("next must be inbox, not {other:?}"),
            ))
        }
    };
    let meta = state.store.meta();
    match f.reviewed.as_str() {
        "true" => meta
            .mark_reviewed(&hash, now_unix_ms())
            .await
            .map_err(|e| store_fail(&e))?,
        "false" => meta
            .mark_unreviewed(&hash)
            .await
            .map_err(|e| store_fail(&e))?,
        other => {
            return Err(fail(
                StatusCode::BAD_REQUEST,
                format!("reviewed must be true or false, not {other:?}"),
            ))
        }
    }
    let action = if f.reviewed == "true" {
        HistoryAction::Reviewed
    } else {
        HistoryAction::Unreviewed
    };
    record(&state, caller.as_ref(), &hash, action, "").await;
    drop(held);
    // The review flag is written: copy it before either redirect, so a failed
    // inbox lookup below cannot skip the copy.
    state.replicate_metadata();
    if !to_inbox {
        return Ok(back_to_document(&hash, f.from.as_deref()));
    }
    let next = unreviewed_rows(&state, &scope)
        .await
        .map_err(|e| store_fail(&e))?
        .into_iter()
        .find(|r| r.content_sha256_hex != hash);
    Ok(match next {
        Some(r) => Redirect::to(&format!("/documents/{}?from=inbox", r.content_sha256_hex)),
        None => Redirect::to("/inbox"),
    })
}

#[derive(serde::Deserialize)]
struct CustomerForm {
    /// The customer code; empty clears it (only a caller who sees every
    /// customer may leave a document unfiled).
    #[serde(default)]
    customer: String,
    #[serde(default)]
    from: Option<String>,
}

/// File a document under a customer, or clear it. The caller must see the
/// document now and be allowed to file under the new customer, so a scoped
/// caller can move a document only between its own customers.
async fn document_customer(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path(hash): Path<String>,
    Form(f): Form<CustomerForm>,
) -> Result<Redirect, Response> {
    let scope = scope_of(&state, caller.as_ref());
    let customer = Some(f.customer.trim()).filter(|c| !c.is_empty());
    let _held = lock_visible(&state, &scope, &hash, Lifecycle::Live).await?;
    may_file_under(&scope, customer).map_err(|e| fail(StatusCode::FORBIDDEN, e))?;
    state
        .store
        .meta()
        .set_customer(&hash, customer, now_unix_ms())
        .await
        .map_err(|e| meta_fail(&e))?;
    record(
        &state,
        caller.as_ref(),
        &hash,
        HistoryAction::CustomerChanged,
        customer.unwrap_or("\u{2014}"),
    )
    .await;
    state.replicate_metadata();
    Ok(back_to_document(&hash, f.from.as_deref()))
}

#[derive(serde::Deserialize)]
struct DetailsForm {
    /// The title; empty clears it.
    #[serde(default)]
    title: String,
    /// The created day, `YYYY-MM-DD`; empty clears it.
    #[serde(default)]
    created: String,
    /// The archive serial number; empty clears it.
    #[serde(default)]
    asn: String,
    #[serde(default)]
    from: Option<String>,
}

/// Set a document's title, created day and archive serial number together (the
/// paperless-ngx Details tab). The caller must see the document, checked under
/// the hash lock before the input is looked at, so an out-of-scope document is
/// the same 404 whatever the form says. An ASN another document holds is a 409
/// that names the number and nothing else about the holder.
async fn document_details(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path(hash): Path<String>,
    Form(f): Form<DetailsForm>,
) -> Result<Redirect, Response> {
    let _held = lock_visible(
        &state,
        &scope_of(&state, caller.as_ref()),
        &hash,
        Lifecycle::Live,
    )
    .await?;
    let title = f.title.trim();
    if title.chars().count() > MAX_TITLE_CHARS {
        return Err(fail(
            StatusCode::BAD_REQUEST,
            format!("a title is at most {MAX_TITLE_CHARS} characters"),
        ));
    }
    let created = Some(f.created.trim()).filter(|c| !c.is_empty());
    if let Some(c) = created {
        if day_start_ms(c).is_none() {
            return Err(fail(
                StatusCode::BAD_REQUEST,
                format!("{c:?} is not a date (use YYYY-MM-DD)"),
            ));
        }
    }
    let asn = match Some(f.asn.trim()).filter(|a| !a.is_empty()) {
        None => None,
        Some(a) => match a.parse::<u32>() {
            Ok(n) if n > 0 => Some(n),
            _ => {
                return Err(fail(
                    StatusCode::BAD_REQUEST,
                    "the archive serial number must be a positive whole number",
                ))
            }
        },
    };
    state
        .store
        .meta()
        .set_details(&hash, Some(title), created, asn, now_unix_ms())
        .await
        .map_err(|e| meta_fail(&e))?;
    let shown = |v: Option<String>| v.unwrap_or_else(|| "\u{2014}".to_string());
    let detail = format!(
        "title: {}; created: {}; ASN: {}",
        shown(Some(title.to_string()).filter(|t| !t.is_empty())),
        shown(created.map(str::to_string)),
        shown(asn.map(|n| n.to_string())),
    );
    record(
        &state,
        caller.as_ref(),
        &hash,
        HistoryAction::DetailsChanged,
        &detail,
    )
    .await;
    state.replicate_metadata();
    Ok(back_to_document(&hash, f.from.as_deref()))
}

// ---- storage paths and custom fields ------------------------------------------

#[derive(serde::Deserialize)]
struct StoragePathForm {
    /// The path id; empty clears the document's storage path.
    #[serde(default)]
    path_id: String,
    #[serde(default)]
    from: Option<String>,
}

/// Choose a document's storage path, or clear it.
async fn document_storage_path(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path(hash): Path<String>,
    Form(f): Form<StoragePathForm>,
) -> Result<Redirect, Response> {
    let _held = lock_visible(
        &state,
        &scope_of(&state, caller.as_ref()),
        &hash,
        Lifecycle::Live,
    )
    .await?;
    let path_id = match f.path_id.trim() {
        "" => None,
        id => Some(
            id.parse::<u32>()
                .map_err(|_| fail(StatusCode::BAD_REQUEST, "not a storage path id"))?,
        ),
    };
    // The page offers a retired path only as the current choice; saving it
    // unchanged writes nothing (the store refuses new assignments to it).
    let current = state
        .store
        .meta()
        .path_of(&hash)
        .await
        .map_err(|e| store_fail(&e))?;
    if path_id.is_some() && path_id == current {
        return Ok(back_to_document(&hash, f.from.as_deref()));
    }
    state
        .store
        .meta()
        .set_document_path(std::slice::from_ref(&hash), path_id, now_unix_ms())
        .await
        .map_err(|e| meta_fail(&e))?;
    state.replicate_metadata();
    Ok(back_to_document(&hash, f.from.as_deref()))
}

/// Set a document's custom field values: one `field_<id>` per field; a blank
/// value clears. Every value is checked before any is written, so one bad
/// value changes nothing.
async fn document_fields(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path(hash): Path<String>,
    body: axum::body::Bytes,
) -> Result<Redirect, Response> {
    let _held = lock_visible(
        &state,
        &scope_of(&state, caller.as_ref()),
        &hash,
        Lifecycle::Live,
    )
    .await?;
    let mut from = None;
    let mut wanted: Vec<(u32, String)> = Vec::new();
    for (k, v) in url::form_urlencoded::parse(&body) {
        if k == "from" {
            from = Some(v.into_owned());
        } else if let Some(id) = k.strip_prefix("field_") {
            let id = id
                .parse::<u32>()
                .map_err(|_| fail(StatusCode::BAD_REQUEST, "not a custom field id"))?;
            wanted.push((id, v.into_owned()));
        }
    }
    let meta = state.store.meta();
    let fields = meta.custom_fields().await.map_err(|e| store_fail(&e))?;
    for (id, value) in &wanted {
        let Some(field) = fields.iter().find(|f| f.field_id == *id && !f.retired) else {
            return Err(meta_fail(&MetaError::UnknownField(*id)));
        };
        if !value.trim().is_empty() {
            field
                .data_type
                .normalize(value)
                .map_err(|why| fail(StatusCode::BAD_REQUEST, format!("{}: {why}", field.name)))?;
        }
    }
    // Checked again and written under one lock, so a field retired since the
    // check above fails the whole form instead of saving part of it.
    let batch: Vec<(u32, Option<&str>)> = wanted
        .iter()
        .map(|(id, value)| (*id, Some(value.as_str())))
        .collect();
    meta.set_field_values(&hash, &batch, now_unix_ms())
        .await
        .map_err(|e| meta_fail(&e))?;
    state.replicate_metadata();
    Ok(back_to_document(&hash, from.as_deref()))
}

/// One storage path on the attributes page.
struct StoragePathView {
    path_id: u32,
    name: String,
    template: String,
    retired: bool,
    /// How many documents use it.
    documents: usize,
}

/// One field type in the create form's select.
struct TypeOption {
    /// The stored name, also the translation key.
    name: &'static str,
}

/// One custom field on the attributes page.
struct CustomFieldView {
    field_id: u32,
    name: String,
    data_type: &'static str,
    retired: bool,
    /// How many documents have a value for it.
    documents: usize,
}

#[derive(Template)]
#[template(path = "attributes.html")]
struct AttributesTemplate {
    paths: Vec<StoragePathView>,
    fields: Vec<CustomFieldView>,
    /// Every field type, for the create form.
    types: Vec<TypeOption>,
    /// The placeholders a template may use, for the help text.
    placeholders: String,
    error: Option<String>,
}

/// `/attributes`: storage paths and custom fields (paperless-ngx's Document
/// attributes, the two sections that are not definitions). The document
/// counts cover only documents the caller may see.
async fn attributes_page(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
) -> Html<String> {
    let scope = scope_of(&state, caller.as_ref());
    let (visible, visible_error): (HashSet<String>, Option<String>) =
        match visible_rows(&state, &scope).await {
            Ok(rows) => (
                rows.into_iter().map(|r| r.content_sha256_hex).collect(),
                None,
            ),
            // Counts would read 0, which is not the same as no documents, so
            // the page says the read failed.
            Err(e) => (HashSet::new(), Some(format!("archive read failed: {e}"))),
        };
    let meta = state.store.meta();
    let read = async {
        Ok::<_, tesseract_paperless::store::StoreError>((
            meta.storage_paths().await?,
            meta.all_document_paths().await?,
            meta.custom_fields().await?,
            meta.all_field_values().await?,
        ))
    };
    let (paths, doc_paths, fields, values, error) = match read.await {
        Ok((p, d, f, v)) => (p, d, f, v, visible_error),
        Err(e) => (
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Some(format!("archive read failed: {e}")),
        ),
    };
    render(&AttributesTemplate {
        paths: paths
            .into_iter()
            .map(|p| StoragePathView {
                documents: doc_paths
                    .iter()
                    .filter(|d| d.path_id == p.path_id && visible.contains(&d.content_sha256_hex))
                    .count(),
                path_id: p.path_id,
                name: p.name,
                template: p.template,
                retired: p.retired,
            })
            .collect(),
        fields: fields
            .into_iter()
            .map(|f| CustomFieldView {
                documents: values
                    .iter()
                    .filter(|v| v.field_id == f.field_id && visible.contains(&v.content_sha256_hex))
                    .count(),
                field_id: f.field_id,
                name: f.name,
                data_type: f.data_type.as_str(),
                retired: f.retired,
            })
            .collect(),
        types: FieldType::ALL
            .iter()
            .map(|t| TypeOption { name: t.as_str() })
            .collect(),
        placeholders: tesseract_paperless::archive_meta::PATH_PLACEHOLDERS
            .iter()
            .map(|p| format!("{{{p}}}"))
            .collect::<Vec<_>>()
            .join(" "),
        error,
    })
}

#[derive(serde::Deserialize)]
struct StoragePathDefForm {
    #[serde(default)]
    name: String,
    #[serde(default)]
    template: String,
}

async fn storage_path_create(
    State(state): State<Arc<AppState>>,
    Form(f): Form<StoragePathDefForm>,
) -> Result<Redirect, Response> {
    state
        .store
        .meta()
        .create_storage_path(&f.name, &f.template, now_unix_ms())
        .await
        .map_err(|e| meta_fail(&e))?;
    state.replicate_metadata();
    Ok(Redirect::to("/attributes"))
}

async fn storage_path_update(
    State(state): State<Arc<AppState>>,
    Path(id): Path<u32>,
    Form(f): Form<StoragePathDefForm>,
) -> Result<Redirect, Response> {
    state
        .store
        .meta()
        .update_storage_path(id, &f.name, &f.template)
        .await
        .map_err(|e| meta_fail(&e))?;
    state.replicate_metadata();
    Ok(Redirect::to("/attributes"))
}

async fn storage_path_retire(
    State(state): State<Arc<AppState>>,
    Path(id): Path<u32>,
) -> Result<Redirect, Response> {
    state
        .store
        .meta()
        .retire_storage_path(id)
        .await
        .map_err(|e| meta_fail(&e))?;
    state.replicate_metadata();
    Ok(Redirect::to("/attributes"))
}

#[derive(serde::Deserialize)]
struct CustomFieldDefForm {
    #[serde(default)]
    name: String,
    #[serde(default)]
    data_type: String,
}

async fn custom_field_create(
    State(state): State<Arc<AppState>>,
    Form(f): Form<CustomFieldDefForm>,
) -> Result<Redirect, Response> {
    let ty = FieldType::parse(&f.data_type).ok_or_else(|| {
        fail(
            StatusCode::BAD_REQUEST,
            format!("unknown field type {:?}", f.data_type),
        )
    })?;
    state
        .store
        .meta()
        .create_custom_field(&f.name, ty, now_unix_ms())
        .await
        .map_err(|e| meta_fail(&e))?;
    state.replicate_metadata();
    Ok(Redirect::to("/attributes"))
}

async fn custom_field_rename(
    State(state): State<Arc<AppState>>,
    Path(id): Path<u32>,
    Form(f): Form<CustomFieldDefForm>,
) -> Result<Redirect, Response> {
    state
        .store
        .meta()
        .rename_custom_field(id, &f.name)
        .await
        .map_err(|e| meta_fail(&e))?;
    state.replicate_metadata();
    Ok(Redirect::to("/attributes"))
}

async fn custom_field_retire(
    State(state): State<Arc<AppState>>,
    Path(id): Path<u32>,
) -> Result<Redirect, Response> {
    state
        .store
        .meta()
        .retire_custom_field(id)
        .await
        .map_err(|e| meta_fail(&e))?;
    state.replicate_metadata();
    Ok(Redirect::to("/attributes"))
}

#[derive(serde::Deserialize)]
struct NoteForm {
    /// The note; blank or over the limit is a 400.
    #[serde(default)]
    text: String,
    #[serde(default)]
    from: Option<String>,
}

#[derive(serde::Deserialize)]
struct NoteDeleteForm {
    #[serde(default)]
    from: Option<String>,
}

/// Add a note to a document (the paperless-ngx Notes tab). The caller must see
/// the document, checked under the hash lock before the text is looked at, so
/// an out-of-scope document is the same 404 whatever the form says. The author
/// is the caller's subject; without sign-in the note has none.
async fn note_add(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path(hash): Path<String>,
    Form(f): Form<NoteForm>,
) -> Result<Redirect, Response> {
    let _held = lock_visible(
        &state,
        &scope_of(&state, caller.as_ref()),
        &hash,
        Lifecycle::Live,
    )
    .await?;
    let author = caller.as_ref().map(|c| c.0.subject.as_str());
    state
        .store
        .meta()
        .add_note(&hash, &f.text, author, now_unix_ms())
        .await
        .map_err(|e| meta_fail(&e))?;
    record(
        &state,
        caller.as_ref(),
        &hash,
        HistoryAction::NoteAdded,
        f.text.trim(),
    )
    .await;
    state.replicate_metadata();
    Ok(back_to_document(&hash, f.from.as_deref()))
}

/// Delete one note of a document. A note id that is not this document's, or is
/// not a number, is a 404 and nothing is removed.
async fn note_delete(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path((hash, id)): Path<(String, String)>,
    Form(f): Form<NoteDeleteForm>,
) -> Result<Redirect, Response> {
    let _held = lock_visible(
        &state,
        &scope_of(&state, caller.as_ref()),
        &hash,
        Lifecycle::Live,
    )
    .await?;
    let no_note = || fail(StatusCode::NOT_FOUND, "no note with this id");
    let Ok(note_id) = id.parse::<u64>() else {
        return Err(no_note());
    };
    let removed = state
        .store
        .meta()
        .delete_note(&hash, note_id)
        .await
        .map_err(|e| store_fail(&e))?;
    if !removed {
        return Err(no_note());
    }
    record(
        &state,
        caller.as_ref(),
        &hash,
        HistoryAction::NoteDeleted,
        &format!("note {note_id}"),
    )
    .await;
    state.replicate_metadata();
    Ok(back_to_document(&hash, f.from.as_deref()))
}

// ---- share links -----------------------------------------------------------

/// Characters a share slug is drawn from: letters and digits, so the slug is
/// safe in a URL path and passes [`valid_share_slug`].
const SLUG_ALPHABET: &[u8; 62] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

/// Length of a new slug: 32 characters of a 62-letter alphabet, about 190
/// bits, so a slug cannot be guessed.
const SLUG_LEN: usize = 32;

/// A fresh random slug. Rejection sampling keeps every letter equally likely.
fn new_share_slug() -> String {
    let mut out = String::with_capacity(SLUG_LEN);
    while out.len() < SLUG_LEN {
        let mut buf = [0u8; 64];
        // An OS without entropy cannot hand out an unguessable link.
        getrandom::getrandom(&mut buf).expect("OS entropy available");
        for b in buf {
            // 248 = 4 * 62: bytes from 248 up would favour the first letters.
            if b < 248 && out.len() < SLUG_LEN {
                out.push(char::from(SLUG_ALPHABET[usize::from(b % 62)]));
            }
        }
    }
    out
}

/// The lifetimes the form offers, in days; 0 is "never".
const SHARE_DAYS: [i64; 5] = [0, 1, 7, 30, 365];

#[derive(serde::Deserialize)]
struct ShareForm {
    /// `original` or `archive`; anything else is a 400.
    #[serde(default)]
    file_version: String,
    /// One of [`SHARE_DAYS`]; anything else is a 400.
    #[serde(default)]
    expires_days: String,
    #[serde(default)]
    from: Option<String>,
}

#[derive(serde::Deserialize)]
struct ShareDeleteForm {
    /// `share-links` to return to the share-links page, `inbox` as elsewhere.
    #[serde(default)]
    from: Option<String>,
}

/// Make a share link to one of a document's files. The caller must see the
/// document, checked under the hash lock before the form is looked at, so an
/// out-of-scope document is the same 404 whatever the form says. The link
/// belongs to the caller's subject; without sign-in it has no owner.
async fn share_link_create(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path(hash): Path<String>,
    Form(f): Form<ShareForm>,
) -> Result<Redirect, Response> {
    let _held = lock_visible(
        &state,
        &scope_of(&state, caller.as_ref()),
        &hash,
        Lifecycle::Live,
    )
    .await?;
    let Some(version) = ShareFileVersion::parse(&f.file_version) else {
        return Err(fail(StatusCode::BAD_REQUEST, "unknown file version"));
    };
    let days = f
        .expires_days
        .parse::<i64>()
        .ok()
        .filter(|d| SHARE_DAYS.contains(d))
        .ok_or_else(|| fail(StatusCode::BAD_REQUEST, "unknown expiry"))?;
    let now = now_unix_ms();
    let expires = (days > 0).then(|| now + days * 86_400_000);
    let owner = caller.as_ref().map(|c| c.0.subject.as_str());
    state
        .store
        .meta()
        .add_share_link(&new_share_slug(), &hash, owner, version, now, expires)
        .await
        .map_err(|e| meta_fail(&e))?;
    state.replicate_metadata();
    Ok(back_to_document(&hash, f.from.as_deref()))
}

/// Delete one share link of a document. A slug that is not this document's is
/// a 404 and nothing is removed.
async fn share_link_delete(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path((hash, slug)): Path<(String, String)>,
    Form(f): Form<ShareDeleteForm>,
) -> Result<Redirect, Response> {
    let _held = lock_visible(
        &state,
        &scope_of(&state, caller.as_ref()),
        &hash,
        Lifecycle::Live,
    )
    .await?;
    let removed = state
        .store
        .meta()
        .delete_share_link(&hash, &slug)
        .await
        .map_err(|e| store_fail(&e))?;
    if !removed {
        return Err(fail(StatusCode::NOT_FOUND, "no share link with this slug"));
    }
    state.replicate_metadata();
    if f.from.as_deref() == Some("share-links") {
        return Ok(Redirect::to("/share-links"));
    }
    Ok(back_to_document(&hash, f.from.as_deref()))
}

#[derive(Template)]
#[template(path = "share_links.html")]
struct ShareLinksTemplate {
    items: Vec<ShareLinkView>,
    error: Option<String>,
}

// ---- workflows ---------------------------------------------------------------

/// How many action rows the create form offers.
const WORKFLOW_FORM_ACTIONS: u8 = 3;

/// The English label of a definition kind, singular (translated in the
/// template).
fn meta_kind_name(k: MetaKind) -> &'static str {
    match k {
        MetaKind::Correspondent => "Correspondent",
        MetaKind::DocumentType => "Document type",
        MetaKind::Tag => "Tag",
    }
}

/// One action line of a workflow on the workflows page.
struct WorkflowActionView {
    verb: &'static str,
    kind: &'static str,
    name: String,
}

/// One workflow on the workflows page.
struct WorkflowView {
    workflow_id: u32,
    /// Sent back by the forms, so a reused id is not changed.
    created_ms: i64,
    name: String,
    enabled: bool,
    sort_order: i32,
    filename: Option<String>,
    match_algorithm: u8,
    algorithm_name: &'static str,
    match_pattern: String,
    actions: Vec<WorkflowActionView>,
}

/// One live definition the create form can name, `value` = `<kind>:<id>`.
struct WorkflowTarget {
    value: String,
    kind: &'static str,
    name: String,
}

#[derive(Template)]
#[template(path = "workflows.html")]
struct WorkflowsTemplate {
    items: Vec<WorkflowView>,
    targets: Vec<WorkflowTarget>,
    alg_options: Vec<AlgOption>,
    action_slots: Vec<u8>,
    error: Option<String>,
}

/// The workflows page: every workflow in run order, and the create form.
async fn workflows_page(State(state): State<Arc<AppState>>) -> Html<String> {
    let meta = state.store.meta();
    let read = async {
        Ok::<_, tesseract_paperless::store::StoreError>((
            meta.workflows().await?,
            meta.definitions().await?,
        ))
    };
    let (workflows, defs, error) = match read.await {
        Ok((w, d)) => (w, d, None),
        Err(e) => (
            Vec::new(),
            Vec::new(),
            Some(format!("archive read failed: {e}")),
        ),
    };
    let name_of = |kind: MetaKind, id: u32| {
        defs.iter()
            .find(|d| d.kind == kind && d.definition_id == id)
            .map_or_else(|| format!("#{id}"), |d| d.name.clone())
    };
    let items = workflows
        .iter()
        .map(|w| WorkflowView {
            workflow_id: w.workflow_id,
            created_ms: w.created_ms,
            name: w.name.clone(),
            enabled: w.enabled,
            sort_order: w.sort_order,
            filename: w.filename_filter.clone(),
            match_algorithm: w.match_algorithm,
            algorithm_name: algorithm_name(w.match_algorithm),
            match_pattern: w.match_pattern.clone(),
            actions: w
                .actions
                .iter()
                .map(|a| {
                    let (verb, kind, id) = match *a {
                        WorkflowAction::Assign(k, id) => ("Assign", k, id),
                        WorkflowAction::Remove(k, id) => ("Remove", k, id),
                    };
                    WorkflowActionView {
                        verb,
                        kind: meta_kind_name(kind),
                        name: name_of(kind, id),
                    }
                })
                .collect(),
        })
        .collect();
    let mut targets: Vec<WorkflowTarget> = defs
        .iter()
        .filter(|d| !d.retired)
        .map(|d| WorkflowTarget {
            value: format!("{}:{}", d.kind.as_str(), d.definition_id),
            kind: meta_kind_name(d.kind),
            name: d.name.clone(),
        })
        .collect();
    targets.sort_by(|a, b| a.kind.cmp(b.kind).then_with(|| a.name.cmp(&b.name)));
    render(&WorkflowsTemplate {
        items,
        targets,
        alg_options: (0..=MAX_WORKFLOW_MATCH_ALGORITHM)
            .map(|v| AlgOption {
                value: v,
                name: algorithm_name(v),
                selected: v == 0,
            })
            .collect(),
        action_slots: (1..=WORKFLOW_FORM_ACTIONS).collect(),
        error,
    })
}

#[derive(serde::Deserialize)]
struct WorkflowForm {
    name: String,
    #[serde(default)]
    sort_order: String,
    /// An unchecked checkbox is simply absent from the body.
    #[serde(default)]
    enabled: Option<String>,
    #[serde(default)]
    filename_filter: String,
    /// Wider than `u8` so any number reaches the 400 check below instead of a
    /// form-parse rejection.
    #[serde(default)]
    match_algorithm: u32,
    #[serde(default)]
    match_pattern: String,
    #[serde(default)]
    case_insensitive: Option<String>,
    #[serde(default)]
    action1_verb: String,
    #[serde(default)]
    action1_target: String,
    #[serde(default)]
    action2_verb: String,
    #[serde(default)]
    action2_target: String,
    #[serde(default)]
    action3_verb: String,
    #[serde(default)]
    action3_target: String,
}

impl WorkflowForm {
    /// The form as a [`NewWorkflow`]; a 400 for an order that is not a
    /// number, an unknown algorithm or a malformed action. An action row with
    /// no target is skipped.
    fn to_new(&self) -> Result<NewWorkflow, Response> {
        let bad = |m: &str| fail(StatusCode::BAD_REQUEST, m.to_string());
        let sort_order = match self.sort_order.trim() {
            "" => 0,
            n => n.parse().map_err(|_| bad("order is not a number"))?,
        };
        let match_algorithm = u8::try_from(self.match_algorithm)
            .ok()
            .filter(|v| *v <= MAX_WORKFLOW_MATCH_ALGORITHM)
            .ok_or_else(|| bad("unknown matching algorithm"))?;
        let mut actions = Vec::new();
        for (verb, target) in [
            (&self.action1_verb, &self.action1_target),
            (&self.action2_verb, &self.action2_target),
            (&self.action3_verb, &self.action3_target),
        ] {
            if target.is_empty() {
                continue;
            }
            let action = WorkflowAction::parse(&format!("{verb}:{target}"))
                .ok_or_else(|| bad("malformed action"))?;
            actions.push(action);
        }
        let filter = self.filename_filter.trim();
        Ok(NewWorkflow {
            name: self.name.clone(),
            enabled: self.enabled.is_some(),
            sort_order,
            filename_filter: (!filter.is_empty()).then(|| filter.to_string()),
            match_algorithm,
            match_pattern: self.match_pattern.clone(),
            match_insensitive: self.case_insensitive.is_some(),
            actions,
        })
    }
}

/// Create a workflow from the form.
async fn workflow_create(
    State(state): State<Arc<AppState>>,
    Form(f): Form<WorkflowForm>,
) -> Result<Redirect, Response> {
    let new = f.to_new()?;
    state
        .store
        .meta()
        .add_workflow(&new, now_unix_ms())
        .await
        .map_err(|e| meta_fail(&e))?;
    state.replicate_metadata();
    Ok(Redirect::to("/workflows"))
}

#[derive(serde::Deserialize)]
struct WorkflowEnabledForm {
    enabled: bool,
    /// The creation time the page showed, so a reused id is not changed.
    created: i64,
}

#[derive(serde::Deserialize)]
struct WorkflowDeleteForm {
    /// As [`WorkflowEnabledForm::created`].
    created: i64,
}

/// Turn a workflow on or off; 404 for an unknown id.
async fn workflow_enabled(
    State(state): State<Arc<AppState>>,
    Path(id): Path<u32>,
    Form(f): Form<WorkflowEnabledForm>,
) -> Result<Redirect, Response> {
    let found = state
        .store
        .meta()
        .set_workflow_enabled(id, f.created, f.enabled)
        .await
        .map_err(|e| store_fail(&e))?;
    if !found {
        return Err(fail(StatusCode::NOT_FOUND, "no such workflow".to_string()));
    }
    state.replicate_metadata();
    Ok(Redirect::to("/workflows"))
}

/// Delete a workflow; 404 for an unknown id.
async fn workflow_delete(
    State(state): State<Arc<AppState>>,
    Path(id): Path<u32>,
    Form(f): Form<WorkflowDeleteForm>,
) -> Result<Redirect, Response> {
    let found = state
        .store
        .meta()
        .delete_workflow(id, f.created)
        .await
        .map_err(|e| store_fail(&e))?;
    if !found {
        return Err(fail(StatusCode::NOT_FOUND, "no such workflow".to_string()));
    }
    state.replicate_metadata();
    Ok(Redirect::to("/workflows"))
}

/// The caller's share links (those it made, or every ownerless link without
/// sign-in), on documents it may still see, newest first.
async fn share_links_page(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
) -> Html<String> {
    let scope = scope_of(&state, caller.as_ref());
    let owner = caller.as_ref().map(|c| c.0.subject.clone());
    let read = async {
        let meta = state.store.meta();
        let links: Vec<ShareLinkRow> = meta
            .all_share_links()
            .await?
            .into_iter()
            .filter(|l| l.owner == owner)
            .collect();
        let trashed = meta.trashed().await?;
        let customers = meta.customers().await?;
        let elsewhere = meta.collections().await?;
        let details = meta.all_details().await?;
        let now = now_unix_ms();
        let mut items = Vec::new();
        for l in links.into_iter().rev() {
            let h = &l.content_sha256_hex;
            if trashed.contains_key(h)
                || elsewhere.contains_key(h)
                || !scope.covers(customers.get(h).map(String::as_str))
            {
                continue;
            }
            let Some(row) = state.store.get(h).await? else {
                continue;
            };
            let title = details
                .iter()
                .find(|d| &d.content_sha256_hex == h)
                .and_then(|d| d.title.clone());
            let filename = title
                .or(row.filename)
                .unwrap_or_else(|| "(untitled)".to_string());
            items.push(ShareLinkView::of(l, filename, now));
        }
        Ok::<_, tesseract_paperless::store::StoreError>(items)
    };
    match read.await {
        Ok(items) => render(&ShareLinksTemplate { items, error: None }),
        Err(e) => render(&ShareLinksTemplate {
            items: Vec::new(),
            error: Some(format!("archive read failed: {e}")),
        }),
    }
}

#[derive(serde::Deserialize)]
struct ShareQuery {
    #[serde(default)]
    download: Option<String>,
}

/// `/share/:slug`: the shared file, without sign-in. The slug is the
/// permission: the caller's own scope does not apply, and the customer policy
/// does not limit who may download through a link, even for a document filed
/// under a customer (as in paperless-ngx; decided 2026-12-04). The policy
/// governs who may CREATE a link: only a caller who sees the document. An
/// unknown, malformed or
/// expired slug, and a link whose document is in the trash or gone, all answer
/// the same 404, so a guess learns nothing. The archived PDF is shown inline
/// unless `?download=1`; the original is always a download.
async fn share_download(
    State(state): State<Arc<AppState>>,
    Path(slug): Path<String>,
    Query(q): Query<ShareQuery>,
) -> Response {
    let gone = || fail(StatusCode::NOT_FOUND, "no such share link");
    let link = match state.store.meta().share_link(&slug).await {
        Ok(Some(l)) if l.is_live(now_unix_ms()) => l,
        Ok(_) => return gone(),
        Err(e) => {
            return fail(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("archive read failed: {e}"),
            )
        }
    };
    let hash = link.content_sha256_hex;
    let (row, bytes) = match load_original_in(&state, &Scope::All, &hash).await {
        Ok(v) => v,
        Err(refused) if refused.status() == StatusCode::NOT_FOUND => return gone(),
        Err(refused) => return refused,
    };
    match link.file_version {
        ShareFileVersion::Original => original_response(&row, bytes, &hash),
        ShareFileVersion::Archive => {
            let download = matches!(q.download.as_deref(), Some("1" | "true"));
            archive_pdf_response(row, bytes, &hash, download).await
        }
    }
}

/// `/asn/:n`: the document holding that archive serial number. A number nobody
/// holds, one that is not a number, and one held by a document the caller may
/// not see are the same 404.
async fn asn_redirect(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path(n): Path<String>,
) -> Response {
    let not_found = || fail(StatusCode::NOT_FOUND, "no document with this hash");
    let Some(asn) = n.parse::<u32>().ok().filter(|&n| n > 0) else {
        return not_found();
    };
    let hash = match state.store.meta().hash_for_asn(asn).await {
        Ok(Some(h)) => h,
        Ok(None) => return not_found(),
        Err(e) => {
            return fail(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("archive read failed: {e}"),
            )
        }
    };
    if let Err(refused) = require_visible(
        &state,
        &scope_of(&state, caller.as_ref()),
        &hash,
        Lifecycle::Live,
    )
    .await
    {
        return refused;
    }
    Redirect::to(&format!("/documents/{hash}")).into_response()
}

// ---- saved views -----------------------------------------------------------

/// The owner a saved view is stored under: the caller's subject, `None`
/// without sign-in. A view is listed, opened and deleted only for the owner it
/// was saved under.
/// Record one change in a document's history (see [`record_many`]).
async fn record(
    state: &AppState,
    caller: Option<&Extension<Caller>>,
    hash: &str,
    action: HistoryAction,
    detail: &str,
) {
    record_many(state, caller, &[hash.to_string()], action, detail).await;
}

/// Record the same change on several documents, in one write. Best effort:
/// the change itself is already written, so a failed history write is logged
/// rather than turned into an error for a change that did happen.
async fn record_many(
    state: &AppState,
    caller: Option<&Extension<Caller>>,
    hashes: &[String],
    action: HistoryAction,
    detail: &str,
) {
    let actor = view_owner(caller);
    let events: Vec<HistoryEvent<'_>> = hashes
        .iter()
        .map(|h| HistoryEvent {
            hash: h,
            actor,
            action,
            detail,
        })
        .collect();
    if let Err(e) = state
        .store
        .meta()
        .record_history(&events, now_unix_ms())
        .await
    {
        eprintln!(
            "history: {} on {} document(s) not recorded: {e}",
            action.as_str(),
            hashes.len()
        );
    }
}

/// `<kind>: <definition name>` for the history; the id when the name cannot be
/// read.
async fn definition_detail(state: &AppState, kind: MetaKind, id: u32) -> String {
    let name = match state.store.meta().definitions().await {
        Ok(defs) => defs
            .into_iter()
            .find(|d| d.kind == kind && d.definition_id == id)
            .map(|d| d.name),
        Err(_) => None,
    };
    format!(
        "{}: {}",
        kind.as_str(),
        name.unwrap_or_else(|| format!("#{id}"))
    )
}

fn view_owner(caller: Option<&Extension<Caller>>) -> Option<&str> {
    caller.map(|c| c.0.subject.as_str())
}

/// The canonical form of a document-list query string: only the keys
/// [`DocumentsQuery`] knows and that belong to a stored view (search text and
/// filters, not `page` or `preview`), values normalised, in a fixed order. An
/// unparseable query or a bad date is an error, so nothing a person typed or a
/// store held can reach a redirect except through this function.
fn canonical_view_query(raw: &str) -> Result<String, String> {
    let bad = || "the saved query is not a valid document-list query".to_string();
    let uri: Uri = format!("/documents?{raw}").parse().map_err(|_| bad())?;
    let Query(q) = Query::<DocumentsQuery>::try_from_uri(&uri).map_err(|_| bad())?;
    let text = q.q.as_deref().map(str::trim).unwrap_or_default();
    let (filter, problems) = ListFilter::from_query(&q);
    if !problems.is_empty() {
        return Err(problems.join("; "));
    }
    Ok(filter_query(text, &filter))
}

/// The document list's link for a stored (canonical) query. Always under
/// `/documents`.
fn saved_query_href(query: &str) -> String {
    if query.is_empty() {
        "/documents".to_string()
    } else {
        format!("/documents?{query}")
    }
}

#[derive(serde::Deserialize)]
struct ViewForm {
    /// The view's name; blank or over the limit is a 400.
    #[serde(default)]
    name: String,
    /// The document-list query to store, as the list page's current
    /// `filter_query`. Normalised by [`canonical_view_query`] before it is
    /// stored.
    #[serde(default)]
    query: String,
}

/// Save the current document-list query under a name (paperless-ngx "save
/// view"). The query is stored in its canonical form, so what a later open
/// redirects to contains only known keys. The owner is the caller's subject.
async fn view_save(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Form(f): Form<ViewForm>,
) -> Result<Redirect, Response> {
    let query = canonical_view_query(&f.query).map_err(|e| fail(StatusCode::BAD_REQUEST, e))?;
    state
        .store
        .meta()
        .add_saved_view(view_owner(caller.as_ref()), &f.name, &query, now_unix_ms())
        .await
        .map_err(|e| meta_fail(&e))?;
    state.replicate_metadata();
    Ok(Redirect::to(&saved_query_href(&query)))
}

/// The saved view with this id if it exists AND the caller owns it. A bad id,
/// an absent view and another owner's view are the same 404.
async fn owned_view(
    state: &AppState,
    caller: Option<&Extension<Caller>>,
    id: &str,
) -> Result<SavedViewRow, Response> {
    let not_found = || fail(StatusCode::NOT_FOUND, "no saved view with this id");
    let Ok(view_id) = id.parse::<u64>() else {
        return Err(not_found());
    };
    match state.store.meta().saved_view(view_id).await {
        Ok(Some(v)) if v.owner.as_deref() == view_owner(caller) => Ok(v),
        Ok(_) => Err(not_found()),
        Err(e) => Err(fail(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("archive read failed: {e}"),
        )),
    }
}

/// Open a saved view: redirect to the document list with its stored query. The
/// query is normalised again on the way out, so even a row that did not come
/// through [`view_save`] (a restored snapshot) can only lead to a link under
/// `/documents` with known keys; one that does not parse opens the plain list.
async fn view_open(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path(id): Path<String>,
) -> Result<Redirect, Response> {
    let view = owned_view(&state, caller.as_ref(), &id).await?;
    let query = canonical_view_query(&view.query).unwrap_or_default();
    Ok(Redirect::to(&saved_query_href(&query)))
}

/// Delete a saved view of the caller's own. Another owner's view and an absent
/// one are the same 404 and nothing is removed.
async fn view_delete(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path(id): Path<String>,
    Form(f): Form<ViewOriginForm>,
) -> Result<Redirect, Response> {
    let not_found = || fail(StatusCode::NOT_FOUND, "no saved view with this id");
    let Ok(view_id) = id.parse::<u64>() else {
        return Err(not_found());
    };
    let removed = state
        .store
        .meta()
        .delete_saved_view(view_owner(caller.as_ref()), view_id)
        .await
        .map_err(|e| store_fail(&e))?;
    if !removed {
        return Err(not_found());
    }
    state.replicate_metadata();
    Ok(Redirect::to(if f.from.as_deref() == Some("views") {
        "/views"
    } else {
        "/documents"
    }))
}

#[derive(serde::Deserialize)]
struct ViewOriginForm {
    /// `views` when the form is on the saved-views page, which it returns to.
    #[serde(default)]
    from: Option<String>,
}

#[derive(serde::Deserialize)]
struct ViewUpdateForm {
    #[serde(default)]
    name: String,
    /// A checkbox: present when ticked.
    #[serde(default)]
    on_dashboard: Option<String>,
    #[serde(default)]
    in_sidebar: Option<String>,
}

/// Rename one of the caller's saved views and set where it is shown
/// (paperless-ngx's saved-views settings). Another owner's view and an absent
/// one are the same 404 and nothing changes.
async fn view_update(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Path(id): Path<String>,
    Form(f): Form<ViewUpdateForm>,
) -> Result<Redirect, Response> {
    let not_found = || fail(StatusCode::NOT_FOUND, "no saved view with this id");
    let Ok(view_id) = id.parse::<u64>() else {
        return Err(not_found());
    };
    let updated = state
        .store
        .meta()
        .update_saved_view(
            view_owner(caller.as_ref()),
            view_id,
            &f.name,
            f.on_dashboard.is_some(),
            f.in_sidebar.is_some(),
        )
        .await
        .map_err(|e| meta_fail(&e))?;
    if updated.is_none() {
        return Err(not_found());
    }
    state.replicate_metadata();
    Ok(Redirect::to("/views"))
}

/// One saved view on the saved-views page.
struct ViewRowView {
    id: u64,
    name: String,
    /// `/views/{id}`.
    href: String,
    /// The stored query, shown so a person can tell two views apart; empty
    /// for "all documents".
    query: String,
    on_dashboard: bool,
    in_sidebar: bool,
}

#[derive(Template)]
#[template(path = "views.html")]
struct ViewsTemplate {
    views: Vec<ViewRowView>,
    error: Option<String>,
}

/// `/views`: the caller's saved views, to open, rename, show on the dashboard
/// or in the menu, and delete (paperless-ngx's saved-views settings page).
async fn views_page(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
) -> Html<String> {
    match state
        .store
        .meta()
        .saved_views_for(view_owner(caller.as_ref()))
        .await
    {
        Ok(rows) => render(&ViewsTemplate {
            views: rows
                .into_iter()
                .map(|v| ViewRowView {
                    href: format!("/views/{}", v.view_id),
                    id: v.view_id,
                    name: v.name,
                    query: v.query,
                    on_dashboard: v.on_dashboard,
                    in_sidebar: v.in_sidebar,
                })
                .collect(),
            error: None,
        }),
        Err(e) => render(&ViewsTemplate {
            views: Vec::new(),
            error: Some(format!("archive read failed: {e}")),
        }),
    }
}

/// A stored view query read back as the list's search text and filter.
/// `None` for a query that does not parse (a restored snapshot can hold one).
fn parse_view_query(raw: &str) -> Option<(String, ListFilter)> {
    let uri: Uri = format!("/documents?{raw}").parse().ok()?;
    let Query(q) = Query::<DocumentsQuery>::try_from_uri(&uri).ok()?;
    let (filter, problems) = ListFilter::from_query(&q);
    if !problems.is_empty() {
        return None;
    }
    let text =
        q.q.as_deref()
            .map(str::trim)
            .unwrap_or_default()
            .to_string();
    Some((text, filter))
}

/// Documents a dashboard widget lists, at most.
const WIDGET_ROWS: usize = 10;

/// One saved view shown on the dashboard.
struct ViewWidget {
    name: String,
    /// `/views/{id}`, the whole list.
    href: String,
    /// How many documents the view shows in total.
    total: usize,
    documents: Vec<RecentItem>,
    /// Why the widget is empty when it could not be computed.
    error: Option<String>,
}

/// The caller's dashboard widgets: one per saved view marked for the
/// dashboard, listing the first documents the view shows, in the view's order.
async fn view_widgets(
    state: &Arc<AppState>,
    caller: Option<&Extension<Caller>>,
    scope: &Scope,
) -> Vec<ViewWidget> {
    let views = match state.store.meta().saved_views_for(view_owner(caller)).await {
        Ok(v) => v,
        Err(e) => {
            eprintln!("dashboard: saved views read failed: {e}");
            return Vec::new();
        }
    };
    let mut out = Vec::new();
    for v in views.into_iter().filter(|v| v.on_dashboard) {
        let href = format!("/views/{}", v.view_id);
        let selected = match parse_view_query(&v.query) {
            Some((text, filter)) => select_listed(state, scope, &text, &filter)
                .await
                .map(|(rows, _)| rows),
            None => Err("the saved query is not a valid document-list query".to_string()),
        };
        out.push(match selected {
            Ok(rows) => ViewWidget {
                name: v.name,
                href,
                total: rows.len(),
                documents: rows
                    .into_iter()
                    .take(WIDGET_ROWS)
                    .map(|r| RecentItem {
                        hash_hex: r.content_sha256_hex,
                        filename: r.filename.unwrap_or_else(|| "(untitled)".to_string()),
                        ingested_at: format_unix_ms(r.ingested_at_unix_ms),
                    })
                    .collect(),
                error: None,
            },
            Err(e) => ViewWidget {
                name: v.name,
                href,
                total: 0,
                documents: Vec::new(),
                error: Some(e),
            },
        });
    }
    out
}

// ---- inbox and dashboard ---------------------------------------------------

/// Every archived document not marked reviewed, newest first. Reads the whole
/// table (`count` rows) and the reviewed set; the archive is small enough for
/// that today, and the result is exact, unlike a filter over the newest
/// `LIST_LIMIT` rows, which would hide older unreviewed documents.
async fn unreviewed_rows(
    state: &AppState,
    scope: &Scope,
) -> Result<Vec<DocumentRow>, tesseract_paperless::store::StoreError> {
    let total = state.store.count().await?;
    let reviewed: std::collections::HashSet<String> = state
        .store
        .meta()
        .reviewed_hashes()
        .await?
        .into_iter()
        .collect();
    let rows = state
        .store
        .list(total.max(1))
        .await?
        .into_iter()
        .filter(|r| !reviewed.contains(&r.content_sha256_hex))
        .collect();
    filter_visible(state, scope, rows).await
}

/// Page links of a list: the 1-based page, the previous and next page where
/// they exist, and the link to each.
struct Pager {
    page: usize,
    prev: Option<usize>,
    next: Option<usize>,
    href_prev: Option<String>,
    href_next: Option<String>,
}

impl Pager {
    /// The inbox's pager: pages of `LIST_LIMIT`, linked as `/inbox?page=N`.
    fn for_total(total: usize, requested: Option<usize>) -> Self {
        Self::sized(total, requested, LIST_LIMIT, "/inbox?")
    }

    /// The page shown for `total` documents in pages of `size` when
    /// `requested` was asked for: clamped to `1..=pages`, with neighbours only
    /// where they exist. A page links to `{base}page=N`, so `base` is the list's
    /// address up to and including the `?` or `&` that precedes it.
    fn sized(total: usize, requested: Option<usize>, size: usize, base: &str) -> Self {
        let pages = total.div_ceil(size).max(1);
        let page = requested.unwrap_or(1).clamp(1, pages);
        let prev = (page > 1).then(|| page - 1);
        let next = (page < pages).then(|| page + 1);
        let href = |n: usize| format!("{base}page={n}");
        Pager {
            page,
            prev,
            next,
            href_prev: prev.map(href),
            href_next: next.map(href),
        }
    }
}

#[derive(serde::Deserialize)]
struct InboxQuery {
    /// 1-based page of `LIST_LIMIT` documents; absent, 0 or past the end is
    /// clamped to a valid page.
    page: Option<usize>,
}

/// The inbox: documents to review, as paperless-ngx's inbox, `LIST_LIMIT`
/// per page, every page reachable.
async fn inbox(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Query(q): Query<InboxQuery>,
) -> Html<String> {
    match unreviewed_rows(&state, &scope_of(&state, caller.as_ref())).await {
        Ok(mut rows) => {
            // Display only: a failed read leaves the filenames in place.
            match state.store.meta().all_details().await {
                Ok(details) => overlay_titles(&mut rows, &details),
                Err(e) => eprintln!("inbox: details read failed: {e} (filenames shown)"),
            }
            let pager = Pager::for_total(rows.len(), q.page);
            let page = pager.page;
            render(&DocumentsTemplate {
                nav: "inbox",
                pager: Some(pager),
                query: String::new(),
                count: rows.len(),
                documents: rows
                    .into_iter()
                    .skip((page - 1) * LIST_LIMIT)
                    .take(LIST_LIMIT)
                    .map(DocumentListItem::from)
                    .collect(),
                error: None,
                filters: FilterView::default(),
            })
        }
        Err(e) => render(&DocumentsTemplate {
            nav: "inbox",
            pager: None,
            query: String::new(),
            count: 0,
            documents: Vec::new(),
            error: Some(format!("archive read failed: {e}")),
            filters: FilterView::default(),
        }),
    }
}

/// One kind's tile on the dashboard.
struct KindStat {
    kind: &'static str,
    label: &'static str,
    /// Definitions of this kind that are not retired.
    definitions: usize,
}

/// One inbox entry on the dashboard.
struct RecentItem {
    hash_hex: String,
    filename: String,
    ingested_at: String,
}

#[derive(Template)]
#[template(path = "dashboard.html")]
struct DashboardTemplate {
    total: usize,
    unreviewed: usize,
    kinds: Vec<KindStat>,
    /// The newest documents to review, at most `DASHBOARD_RECENT`.
    recent: Vec<RecentItem>,
    /// The S3 copy's state, `None` when no copy is configured.
    replica: Option<String>,
    /// The copy on a `SharePoint` or `OneDrive` drive, `None` when none is
    /// configured or the caller may not switch it.
    drive: Option<DriveCopy>,
    /// The caller's saved views marked for the dashboard.
    widgets: Vec<ViewWidget>,
    error: Option<String>,
}

/// The drive copy of the archive collection as the dashboard shows it.
struct DriveCopy {
    /// `SharePoint` or `OneDrive`.
    name: &'static str,
    folder: String,
    /// `None` when the choice could not be read.
    on: Option<bool>,
    placed: usize,
    failed: usize,
    checked: Option<String>,
    error: Option<String>,
}

/// The state of the drive copy, or `None` without a drive the archive
/// collection may use.
async fn drive_copy(state: &AppState) -> Option<DriveCopy> {
    use tesseract_paperless::archive_meta::{Collection, Tier};
    let g = state.cold_graph.as_ref()?;
    if !crate::cold::allowed(state, Collection::Archive).contains(&g.cfg.tier) {
        return None;
    }
    let status = state
        .cold_status
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    let (on, unread) = match crate::cold::collections_for(state, g.cfg.tier).await {
        Ok(c) => (Some(c.contains(&Collection::Archive)), None),
        Err(e) => (None, Some(e)),
    };
    Some(DriveCopy {
        name: if g.cfg.tier == Tier::OneDrive {
            "OneDrive"
        } else {
            "SharePoint"
        },
        folder: g.cfg.folder.clone(),
        on,
        placed: status.archive.placed,
        failed: status.archive.failed,
        checked: status.checked_at_unix_ms.map(format_unix_ms),
        error: unread.or(status.incomplete).or(status.archive.error),
    })
}

#[derive(serde::Deserialize)]
struct DriveCopyForm {
    /// `on` or `off`.
    to: String,
}

/// `POST /dashboard/drive-copy`: start or stop copying the archive's originals
/// to the configured drive. Only for a caller who sees every document, since
/// all of them go there. Turning it off removes nothing from the drive.
async fn drive_copy_switch(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
    Form(form): Form<DriveCopyForm>,
) -> Response {
    use tesseract_paperless::archive_meta::Collection;
    if scope_of(&state, caller.as_ref()) != Scope::All {
        return fail(
            StatusCode::FORBIDDEN,
            "only someone who sees every document may copy them all to a drive",
        );
    }
    let tier = match &state.cold_graph {
        Some(g) if crate::cold::allowed(&state, Collection::Archive).contains(&g.cfg.tier) => {
            g.cfg.tier
        }
        _ => return fail(StatusCode::NOT_FOUND, "no drive is set up for the archive"),
    };
    let choice = match form.to.as_str() {
        "on" => Some(tier),
        "off" => None,
        _ => return fail(StatusCode::UNPROCESSABLE_ENTITY, "on or off"),
    };
    let by = caller
        .as_ref()
        .map_or("(no sign-in)", |Extension(c)| c.subject.as_str());
    if let Err(e) = state
        .store
        .meta()
        .set_cold_choice(
            Collection::Archive,
            choice,
            by,
            crate::ingest::now_unix_ms(),
        )
        .await
    {
        return fail(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("the choice was not saved: {e}"),
        );
    }
    state.replicate_metadata();
    if choice.is_some() {
        let st = state.clone();
        tokio::spawn(async move { crate::cold::graph_pass_now(&st).await });
    }
    Redirect::to("/dashboard").into_response()
}

/// One line about the S3 copy for the dashboard, or `None` without a copy.
fn replica_summary(state: &AppState) -> Option<String> {
    state.replica.as_ref()?;
    let status = state
        .replica_status
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    Some(
        match (status.checked_at_unix_ms, status.error, status.backlog) {
            (None, _, _) => "S3 copy: first check pending".to_string(),
            (Some(at), Some(e), _) => {
                format!("S3 copy: last check failed ({}): {e}", format_unix_ms(at))
            }
            (Some(at), None, Some(0)) => {
                format!(
                    "S3 copy: no documents waiting to be copied (estimate, checked {})",
                    format_unix_ms(at)
                )
            }
            (Some(at), None, Some(n)) => format!(
                "S3 copy: about {n} document{} not yet copied (estimate, checked {})",
                if n == 1 { "" } else { "s" },
                format_unix_ms(at)
            ),
            (Some(at), None, None) => format!("S3 copy: checked {}", format_unix_ms(at)),
        },
    )
}

const DASHBOARD_RECENT: usize = 5;

async fn dashboard(
    State(state): State<Arc<AppState>>,
    caller: Option<Extension<Caller>>,
) -> Html<String> {
    let scope = scope_of(&state, caller.as_ref());
    // The replica backlog counts every customer's documents, so only a caller
    // who sees every customer is shown it.
    let replica = if scope == Scope::All {
        replica_summary(&state)
    } else {
        None
    };
    let drive = if scope == Scope::All {
        drive_copy(&state).await
    } else {
        None
    };
    let widgets = view_widgets(&state, caller.as_ref(), &scope).await;
    let read = async {
        let unreviewed = unreviewed_rows(&state, &scope).await?;
        // The total a scoped caller sees counts only its own documents.
        // Documents in the trash are not counted.
        let total = {
            let all = state.store.hashes().await?;
            let trashed = state.store.meta().trashed().await?;
            let elsewhere = state.store.meta().collections().await?;
            let customers = if scope == Scope::All {
                HashMap::new()
            } else {
                state.store.meta().customers().await?
            };
            all.iter()
                .filter(|h| !trashed.contains_key(*h))
                .filter(|h| !elsewhere.contains_key(*h))
                .filter(|h| {
                    scope == Scope::All || scope.covers(customers.get(*h).map(String::as_str))
                })
                .count()
        };
        let defs = state.store.meta().definitions().await?;
        Ok::<_, tesseract_paperless::store::StoreError>((unreviewed, total, defs))
    };
    match read.await {
        Ok((unreviewed, total, defs)) => render(&DashboardTemplate {
            total,
            unreviewed: unreviewed.len(),
            kinds: DEF_SECTIONS
                .iter()
                .map(|&(kind, label)| KindStat {
                    kind: kind.as_str(),
                    label,
                    definitions: defs.iter().filter(|d| d.kind == kind && !d.retired).count(),
                })
                .collect(),
            recent: unreviewed
                .into_iter()
                .take(DASHBOARD_RECENT)
                .map(|r| RecentItem {
                    hash_hex: r.content_sha256_hex,
                    filename: r.filename.unwrap_or_else(|| "(untitled)".to_string()),
                    ingested_at: format_unix_ms(r.ingested_at_unix_ms),
                })
                .collect(),
            replica,
            drive,
            widgets,
            error: None,
        }),
        Err(e) => render(&DashboardTemplate {
            total: 0,
            unreviewed: 0,
            kinds: Vec::new(),
            recent: Vec::new(),
            replica,
            drive,
            widgets: Vec::new(),
            error: Some(format!("archive read failed: {e}")),
        }),
    }
}

// ---- metadata: definitions page -------------------------------------------

/// The seven paperless-ngx algorithm names, by number.
fn algorithm_name(v: u8) -> &'static str {
    match MatchAlgorithm::from_paperless(v) {
        Some(MatchAlgorithm::None) => "None",
        Some(MatchAlgorithm::Any) => "Any",
        Some(MatchAlgorithm::All) => "All",
        Some(MatchAlgorithm::Literal) => "Literal",
        Some(MatchAlgorithm::Regex) => "Regex",
        Some(MatchAlgorithm::Fuzzy) => "Fuzzy",
        Some(MatchAlgorithm::Auto) => "Auto",
        None => "Unknown",
    }
}

/// One option of a rule form's algorithm `<select>`.
struct AlgOption {
    value: u8,
    name: &'static str,
    selected: bool,
}

/// One definition row on the definitions page.
struct DefView {
    definition_id: u32,
    name: String,
    algorithm_name: &'static str,
    pattern: String,
    case_insensitive: bool,
    retired: bool,
    alg_options: Vec<AlgOption>,
    /// Documents this definition is assigned to.
    documents: usize,
}

struct DefSection {
    kind: &'static str,
    label: &'static str,
    rows: Vec<DefView>,
}

#[derive(Template)]
#[template(path = "definitions.html")]
struct DefinitionsTemplate {
    sections: Vec<DefSection>,
    auto_status: String,
    /// `"definitions"` for all kinds, else the kind's name (menu entry).
    nav: &'static str,
    /// The kind shown, as the forms send it back (`""` for all kinds).
    view: &'static str,
    heading: &'static str,
}

/// The three kinds, in menu order, with their headings.
const DEF_SECTIONS: [(MetaKind, &str); 3] = [
    (MetaKind::Correspondent, "Correspondents"),
    (MetaKind::DocumentType, "Document types"),
    (MetaKind::Tag, "Tags"),
];

fn def_sections(
    defs: &[DefinitionRow],
    assigns: &[AssignmentRow],
    only: Option<MetaKind>,
) -> Vec<DefSection> {
    DEF_SECTIONS
        .iter()
        .filter(|(kind, _)| only.is_none_or(|o| o == *kind))
        .map(|&(kind, label)| DefSection {
            kind: kind.as_str(),
            label,
            rows: defs
                .iter()
                .filter(|d| d.kind == kind)
                .map(|d| DefView {
                    definition_id: d.definition_id,
                    name: d.name.clone(),
                    algorithm_name: algorithm_name(d.match_algorithm),
                    pattern: d.match_pattern.clone(),
                    case_insensitive: d.case_insensitive,
                    retired: d.retired,
                    alg_options: (0u8..=6)
                        .map(|v| AlgOption {
                            value: v,
                            name: algorithm_name(v),
                            selected: v == d.match_algorithm,
                        })
                        .collect(),
                    documents: assigns
                        .iter()
                        .filter(|a| a.kind == kind && a.definition_id == d.definition_id)
                        .count(),
                })
                .collect(),
        })
        .collect()
}

fn auto_status(state: &AppState) -> String {
    match state.auto_slot() {
        AutoSlot::Pending => "Pending: the first mine has not finished.".to_string(),
        AutoSlot::Ready(model) => format!("Ready: {} rules.", model.rule_count()),
        AutoSlot::Refused(reason) => format!("Refused: {reason}"),
    }
}

#[derive(serde::Deserialize)]
struct DefinitionsQuery {
    /// One kind (`correspondent`, `document_type`, `tag`); absent or empty:
    /// all three. Anything else is a 400.
    kind: Option<String>,
}

async fn definitions_page(
    State(state): State<Arc<AppState>>,
    Query(q): Query<DefinitionsQuery>,
) -> Response {
    let only = match q.kind.as_deref() {
        None | Some("") => None,
        Some(k) => match parse_kind(k) {
            Ok(kind) => Some(kind),
            Err(r) => return r,
        },
    };
    let meta = state.store.meta();
    match (meta.definitions().await, meta.all_assignments().await) {
        (Ok(defs), Ok(assigns)) => {
            let (nav, view, heading) = match only {
                None => ("definitions", "", "Definitions"),
                Some(kind) => {
                    let label = DEF_SECTIONS
                        .iter()
                        .find(|(k, _)| *k == kind)
                        .map_or("Definitions", |(_, l)| *l);
                    (kind.as_str(), kind.as_str(), label)
                }
            };
            render(&DefinitionsTemplate {
                sections: def_sections(&defs, &assigns, only),
                auto_status: auto_status(&state),
                nav,
                view,
                heading,
            })
            .into_response()
        }
        (Err(e), _) | (_, Err(e)) => fail(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("archive read failed: {e}"),
        ),
    }
}

/// Where a definition form returns to: the kind's own page when it came
/// from one (`view` names a known kind), else the page with all kinds. Only
/// a parsed kind reaches the URL, so `view` cannot inject a location.
fn definitions_location(view: Option<&str>) -> String {
    match view.and_then(MetaKind::parse) {
        Some(kind) => format!("/definitions?kind={}", kind.as_str()),
        None => "/definitions".to_string(),
    }
}

#[derive(serde::Deserialize)]
struct CreateForm {
    kind: String,
    name: String,
    /// The page the form came from (see `definitions_location`).
    #[serde(default)]
    view: Option<String>,
}

#[derive(serde::Deserialize)]
struct RenameForm {
    kind: String,
    definition_id: u32,
    name: String,
    /// The page the form came from (see `definitions_location`).
    #[serde(default)]
    view: Option<String>,
}

#[derive(serde::Deserialize)]
struct RuleForm {
    kind: String,
    definition_id: u32,
    /// Wider than `u8` so 7..=255 and beyond reach the 400 check below
    /// instead of a form-parse rejection.
    match_algorithm: u32,
    #[serde(default)]
    match_pattern: String,
    /// An unchecked checkbox is simply absent from the body.
    #[serde(default)]
    case_insensitive: Option<String>,
    /// The page the form came from (see `definitions_location`).
    #[serde(default)]
    view: Option<String>,
}

#[derive(serde::Deserialize)]
struct RetireForm {
    kind: String,
    definition_id: u32,
    /// The page the form came from (see `definitions_location`).
    #[serde(default)]
    view: Option<String>,
}

/// Create a definition. `MetaStore::create_definition` defaults it to AUTO
/// (spec R1, G14); the empty-name check is this handler's.
async fn definition_create(
    State(state): State<Arc<AppState>>,
    Form(f): Form<CreateForm>,
) -> Result<Redirect, Response> {
    let kind = parse_kind(&f.kind)?;
    let name = require_name(&f.name)?;
    state
        .store
        .meta()
        .create_definition(kind, name, now_unix_ms())
        .await
        .map_err(|e| meta_fail(&e))?;
    state.replicate_metadata();
    Ok(Redirect::to(&definitions_location(f.view.as_deref())))
}

async fn definition_rename(
    State(state): State<Arc<AppState>>,
    Form(f): Form<RenameForm>,
) -> Result<Redirect, Response> {
    let kind = parse_kind(&f.kind)?;
    let name = require_name(&f.name)?;
    state
        .store
        .meta()
        .rename_definition(kind, f.definition_id, name)
        .await
        .map_err(|e| meta_fail(&e))?;
    state.replicate_metadata();
    Ok(Redirect::to(&definitions_location(f.view.as_deref())))
}

async fn definition_rule(
    State(state): State<Arc<AppState>>,
    Form(f): Form<RuleForm>,
) -> Result<Redirect, Response> {
    let kind = parse_kind(&f.kind)?;
    let algorithm = u8::try_from(f.match_algorithm)
        .ok()
        .filter(|v| MatchAlgorithm::from_paperless(*v).is_some())
        .ok_or_else(|| {
            fail(
                StatusCode::BAD_REQUEST,
                format!(
                    "unknown match algorithm {} (expected 0 to 6)",
                    f.match_algorithm
                ),
            )
        })?;
    state
        .store
        .meta()
        .set_rule(
            kind,
            f.definition_id,
            algorithm,
            &f.match_pattern,
            f.case_insensitive.is_some(),
        )
        .await
        .map_err(|e| meta_fail(&e))?;
    state.replicate_metadata();
    Ok(Redirect::to(&definitions_location(f.view.as_deref())))
}

async fn definition_retire(
    State(state): State<Arc<AppState>>,
    Form(f): Form<RetireForm>,
) -> Result<Redirect, Response> {
    let kind = parse_kind(&f.kind)?;
    state
        .store
        .meta()
        .retire_definition(kind, f.definition_id)
        .await
        .map_err(|e| meta_fail(&e))?;
    state.replicate_metadata();
    Ok(Redirect::to(&definitions_location(f.view.as_deref())))
}

/// Re-mine the AUTO model in the background and go back to the definitions
/// page, which shows the slot's state.
async fn auto_mine(State(state): State<Arc<AppState>>) -> Redirect {
    tokio::spawn(state.clone().remine());
    Redirect::to("/definitions")
}

/// Milliseconds since the Unix epoch -> a plain `YYYY-MM-DD HH:MM:SS UTC`
/// string, hand-rolled rather than pulling `chrono`/`time` for one call site.
pub(crate) fn format_unix_ms(ms: i64) -> String {
    let secs = ms.div_euclid(1000);
    let days = secs.div_euclid(86_400);
    let secs_of_day = secs.rem_euclid(86_400);
    let (h, m, s) = (
        secs_of_day / 3600,
        (secs_of_day / 60) % 60,
        secs_of_day % 60,
    );

    // Civil-from-days (Howard Hinnant's algorithm) — proleptic Gregorian,
    // valid for the entire range this archive will ever store a timestamp
    // in, and avoids a chrono/time dependency for one formatting call site.
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m_num = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m_num <= 2 { y + 1 } else { y };

    format!("{y:04}-{m_num:02}-{d:02} {h:02}:{m:02}:{s:02} UTC")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With no `BRAND_*` variable set (the test process sets none) the upload
    /// page is the unbranded archive: its name, tagline and accent, no logo
    /// and no "powered by" credit. The branding values come from one source,
    /// so the custom case is covered by `branding`'s own tests.
    #[test]
    fn the_upload_page_renders_the_default_branding() {
        let html = IndexTemplate {
            error: None,
            customer_choices: None,
        }
        .render()
        .expect("render");
        assert!(html.contains("<title>tesseract-paperless — Dokumentenarchiv</title>"));
        assert!(html.contains("<h1>tesseract-paperless</h1>"));
        assert!(html.contains("deduplicated by content hash"));
        // The default accent reaches the page as a token, and the upload
        // button paints itself from the token, not from a fixed colour.
        assert!(html.contains("--brand-accent: #2563eb;"));
        assert!(html.contains("background: var(--brand-accent)"));
        assert!(!html.contains("{{"), "no unrendered template syntax");
        assert!(!html.contains("powered by tesseract-rs"));
        assert!(!html.contains("class=\"logo\""));
        // The hover state must not re-colour the button: the on_accent token
        // is the text colour for the unfiltered accent, so a filter can push it
        // below 4.5:1 (white on #757575 under brightness(1.08) is ~4.04:1).
        assert!(html.contains("button:hover { outline:"));
        assert!(!html.contains("button:hover { filter"));
    }

    /// A real 16-byte guid renders as exactly 32 lowercase hex chars, in
    /// byte order — the log line's only way of showing which document a
    /// stored/duplicate outcome refers to besides its hash.
    #[test]
    fn hex16_renders_32_lowercase_chars_in_byte_order() {
        let mut g = [0u8; 16];
        g[0] = 0x08;
        g[1] = 0x0b;
        g[15] = 0xff;
        assert_eq!(hex16(&g), "080b00000000000000000000000000ff");
    }

    /// A known instant (2024-01-15 12:30:45 UTC = 1705321845000 ms) — the
    /// Howard Hinnant civil-from-days algorithm checked against a value
    /// computed independently, not just "doesn't panic".
    #[test]
    fn format_unix_ms_matches_a_known_instant() {
        assert_eq!(format_unix_ms(1_705_321_845_000), "2024-01-15 12:30:45 UTC");
    }

    /// The Unix epoch itself — the zero-point boundary.
    #[test]
    fn format_unix_ms_handles_the_epoch() {
        assert_eq!(format_unix_ms(0), "1970-01-01 00:00:00 UTC");
    }

    /// A page with real words never shows the em-dash placeholder, even at
    /// `mean_confidence: 0` (a genuinely low but real score) — proves the
    /// branch is keyed on "were there words", not on the confidence value
    /// itself.
    #[test]
    fn confidence_str_shows_zero_when_words_exist() {
        assert_eq!(confidence_str(0, "hello"), "0");
    }

    /// A document an older version read is marked, and found by the filter; a PDF's
    /// own text, which nothing read, is not. Disable: `outdated` without its first
    /// condition, or without its second.
    #[test]
    fn a_document_read_by_an_older_version_is_marked_and_found() {
        let read_by = |hash: &str, version, confidence| DocumentRow {
            reader_version: version,
            ..list_row(hash, Some("a.png"), 1, 1, confidence)
        };
        let rows = vec![
            read_by("before", None, 97),
            read_by("older", Some(READER_VERSION - 1), 97),
            read_by("now", Some(READER_VERSION), 97),
            read_by("own-text", None, 0),
        ];
        let (f, _) = ListFilter::from_query(&query_of(&[("outdated", "1")]));
        assert!(f.is_active());
        let found = filter_documents(rows.clone(), &[], &f);
        assert_eq!(hashes(&found), ["before", "older"]);
        let marked = |r: DocumentRow| DocumentListItem::from_row_with_text(r, "text").outdated;
        let marked: Vec<bool> = rows.into_iter().map(marked).collect();
        assert_eq!(marked, [true, true, false, false]);
    }

    /// Below 95 a document is unreadable, also when the flag stored with it says
    /// otherwise; one without words is not. Disable: return `flagged`.
    #[test]
    fn below_95_is_marked_unreadable() {
        assert!(unreadable(false, 94, "text"));
        assert!(!unreadable(false, 95, "text"));
        assert!(unreadable(true, 97, "one bad page"));
        assert!(!unreadable(false, 0, " "));
    }

    /// An empty-text page shows the placeholder regardless of the stored
    /// confidence number (which is meaningless with no words to average).
    #[test]
    fn confidence_str_shows_placeholder_when_text_is_empty() {
        assert_eq!(confidence_str(97, "   "), "\u{2014}");
    }

    /// The exact shape `ingest::spo_beliefs_to_json` writes — parsed back
    /// into flat rows, one per triple, each carrying its own sentence text.
    #[test]
    fn parse_spo_triples_flattens_sentences_into_rows() {
        let json = r#"[
            {"text":"The dog sees the cat.","coverage":1.0,
             "truth":{"frequency":0.9,"confidence":0.75},
             "triples":[{"subject":"dog","predicate":"see","object":"cat"}]},
            {"text":"The dog barks.","coverage":0.8,
             "truth":{"frequency":0.8,"confidence":0.5},
             "triples":[{"subject":"dog","predicate":"bark","object":null}]}
        ]"#;
        let rows = parse_spo_triples(json);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].sentence, "The dog sees the cat.");
        assert_eq!(rows[0].subject, "dog");
        assert_eq!(rows[0].predicate, "see");
        assert_eq!(rows[0].object, "cat");
        // A `null` object must render as an empty cell, not the literal
        // string "null" or a dropped row.
        assert_eq!(rows[1].object, "");
        assert_eq!(rows[1].sentence, "The dog barks.");
    }

    /// A sentence with zero triples contributes NO rows — proven by feeding
    /// a mixed array where only one of two sentences has triples, so a
    /// version that emitted a placeholder row per sentence would fail this
    /// alongside the previous test's row count.
    #[test]
    fn parse_spo_triples_skips_sentences_with_no_triples() {
        let json = r#"[
            {"text":"Zxqvblorptfizz wobbledoop.","coverage":0.0,
             "truth":{"frequency":0.0,"confidence":0.0},"triples":[]},
            {"text":"The dog sees the cat.","coverage":1.0,
             "truth":{"frequency":0.9,"confidence":0.75},
             "triples":[{"subject":"dog","predicate":"see","object":"cat"}]}
        ]"#;
        let rows = parse_spo_triples(json);
        assert_eq!(
            rows.len(),
            1,
            "the zero-triple sentence must contribute no row"
        );
        assert_eq!(rows[0].sentence, "The dog sees the cat.");
    }

    #[test]
    fn recalled_words_are_shown_surest_first_and_doubtful_ones_not_at_all() {
        let json = r#"[
            {"page":2,"line":"the bam","read":"bam","suggestion":"bank","seen_in_text":0,"lead":3.0},
            {"page":1,"line":"a gol","read":"gol","suggestion":"got","seen_in_text":2,"lead":0.6},
            {"page":1,"line":"x begam","read":"begam","suggestion":"began","seen_in_text":4,"lead":1.8},
            {"page":3,"line":"x abowt","read":"abowt","suggestion":"about","seen_in_text":9,"sure":0.7},
            {"page":3,"line":"the hct","read":"hct","suggestion":"hat","seen_in_text":9,"sure":0.98,"applied":true}
        ]"#;
        let shown: Vec<(u64, String, bool, bool)> = parse_recalled(json)
            .into_iter()
            .map(|v| (v.page, v.suggestion, v.seen, v.applied))
            .collect();
        let want = [
            (1, "began", true, false),
            (2, "bank", false, false),
            (3, "hat", true, true),
            (3, "about", true, false),
        ];
        assert_eq!(
            shown,
            want.map(|(p, s, seen, done)| (p, s.to_string(), seen, done))
        );
        assert!(parse_recalled("nonsense").is_empty() && parse_recalled("{}").is_empty());
    }

    /// Malformed or absent `spo_json` (the "no reasoner ran" state) must
    /// degrade to an empty list, never panic the detail page.
    #[test]
    fn parse_spo_triples_degrades_on_malformed_json() {
        assert!(parse_spo_triples("not json").is_empty());
        assert!(parse_spo_triples("{}").is_empty());
        assert!(parse_spo_triples("[]").is_empty());
    }

    // ---- router harness (spec order step 8) -------------------------------
    //
    // `tower::oneshot` over `router()` with an `AppState` on tempdirs and
    // store rows seeded directly. Nothing here uploads or runs OCR: the model
    // is loaded (that is fine) but never asked to recognize.

    use std::path::Path as FsPath;

    use crate::ingest::{ingest, IngestError};
    use axum::body::Body;
    use axum::http::{header, Request};
    use lopdf::dictionary;
    use tesseract_paperless::archive_meta::{valid_share_slug, MATCH_AUTO};
    use tesseract_paperless::kv::ContentSha256;
    use tower::ServiceExt as _;

    const MODEL_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../corpus/model");

    struct Harness {
        state: Arc<AppState>,
        app: Router,
        _dirs: (tempfile::TempDir, tempfile::TempDir, tempfile::TempDir),
    }

    async fn harness() -> Harness {
        harness_with(None).await
    }

    async fn harness_with(policy: Option<&str>) -> Harness {
        let archive = tempfile::tempdir().expect("archive tempdir");
        let index = tempfile::tempdir().expect("index tempdir");
        let blobs = tempfile::tempdir().expect("blob tempdir");
        let state = AppState::load(
            FsPath::new(MODEL_DIR),
            &archive.path().to_string_lossy(),
            index.path(),
            blobs.path(),
            FsPath::new("/nonexistent/deepnsm/word_frequency"),
            None,
        )
        .await
        .expect("AppState::load");
        let mut state = state;
        state.policy =
            policy.map(|p| crate::customers::CustomerPolicy::from_json(p).expect("test policy"));
        let state = Arc::new(state);
        let app = router(state.clone());
        Harness {
            state,
            app,
            _dirs: (archive, index, blobs),
        }
    }

    /// [`harness_with`] and a `SharePoint` drive that is `store`.
    async fn harness_with_drive(
        policy: Option<&str>,
        store: Arc<dyn crate::s3::ObjectStore>,
    ) -> Harness {
        let Harness { state, app, _dirs } = harness_with(policy).await;
        drop(app);
        let mut state = Arc::try_unwrap(state).unwrap_or_else(|_| panic!("shared"));
        state.cold_graph = Some(crate::cold::GraphCold {
            cfg: crate::graph::GraphConfig::for_tests(
                tesseract_paperless::archive_meta::Tier::SharePoint,
            ),
            store,
        });
        let state = Arc::new(state);
        Harness {
            app: router(state.clone()),
            state,
            _dirs,
        }
    }

    /// A one-page IR with a single text region (the shape of
    /// `store.rs`'s `sample_ir`).
    fn sample_ir() -> DocIr {
        DocIr {
            version: ogar_doc_ir::DOC_IR_VERSION.to_string(),
            source: ogar_doc_ir::Provenance::Ocr,
            geometry: ogar_doc_ir::Geometry::DomOrder,
            content_sha256: [0u8; 32],
            mime: "image/png".to_string(),
            pages: vec![ogar_doc_ir::DocPage {
                number: 0,
                width: 100,
                height: 100,
                regions: vec![ogar_doc_ir::Region {
                    kind: RegionKind::Text,
                    bbox: ogar_doc_ir::BBoxRail {
                        tl: ogar_doc_ir::Rail { x: 0, y: 0 },
                        br: ogar_doc_ir::Rail { x: 10, y: 10 },
                    },
                    reading_order: 0,
                    text: Some("Stadtwerke Rechnung Strom".to_string()),
                    cells: Vec::new(),
                    children: Vec::new(),
                }],
            }],
            fields: Vec::new(),
        }
    }

    /// Seed one document straight into the store; returns its hex hash.
    async fn seed(h: &Harness, name: &[u8]) -> String {
        let hash = ContentSha256::of(name);
        h.state
            .store
            .put(&hash, Some("doc.png"), 90, false, &sample_ir(), 1, None)
            .await
            .expect("put");
        format!("{hash:?}")
    }

    fn post_form(uri: &str, body: &str) -> Request<Body> {
        Request::builder()
            .method("POST")
            .uri(uri)
            .header(header::CONTENT_TYPE, "application/x-www-form-urlencoded")
            .body(Body::from(body.to_string()))
            .expect("request")
    }

    fn get_req(uri: &str) -> Request<Body> {
        Request::builder()
            .method("GET")
            .uri(uri)
            .body(Body::empty())
            .expect("request")
    }

    /// Status, headers and raw body bytes.
    async fn send_raw(
        h: &Harness,
        req: Request<Body>,
    ) -> (StatusCode, axum::http::HeaderMap, Vec<u8>) {
        let resp = h.app.clone().oneshot(req).await.expect("oneshot");
        let status = resp.status();
        let headers = resp.headers().clone();
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .expect("body");
        (status, headers, bytes.to_vec())
    }

    /// A real page the recognizer reads, so the new-document path runs OCR.
    fn page_bytes() -> Vec<u8> {
        std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../corpus/pages/page_01.pgm"
        ))
        .expect("corpus page")
    }

    /// Every blob file under the store, excluding nothing: a leftover
    /// temporary file would be counted too.
    fn blob_files(h: &Harness) -> usize {
        let mut n = 0;
        for d in std::fs::read_dir(h.state.blobs.root()).expect("blob root") {
            let d = d.expect("entry").path();
            if d.is_dir() {
                n += std::fs::read_dir(&d).expect("fan-out dir").count();
            }
        }
        n
    }

    fn blob_path(h: &Harness, hash: &str) -> std::path::PathBuf {
        h.state.blobs.root().join(&hash[..2]).join(hash)
    }

    /// Seed a document whose archived text is not what its original (the
    /// corpus page) says; returns its hash.
    async fn seed_misread(h: &Harness) -> String {
        let bytes = page_bytes();
        let hash = ContentSha256::of(&bytes);
        h.state.blobs.put(&hash, &bytes).expect("blob");
        h.state
            .store
            .put(&hash, Some("p.pgm"), 90, false, &sample_ir(), 7, None)
            .await
            .expect("put");
        let hex = format!("{hash:?}");
        h.state
            .search
            .index_document(&hex, "p.pgm", "Stadtwerke Rechnung Strom")
            .expect("index");
        hex
    }

    async fn read_again_and_wait(h: &Harness, req: Request<Body>) -> TaskStatus {
        let (status, location, body) = send(h, req).await;
        assert_eq!(status, StatusCode::SEE_OTHER, "{body}");
        let id = location.expect("location")["/tasks/".len()..]
            .parse()
            .expect("task id");
        wait_for_task(h, id).await;
        let task = h.state.tasks.get(id, &crate::customers::Scope::All);
        task.expect("task").status
    }

    /// Reading a document again replaces its text, in the archive and in the
    /// search, and nothing else.
    /// Disable: drop the `put_recalled` or the `index_document` call in
    /// `ingest::store_reading`, or archive the new reading as of now.
    #[tokio::test(flavor = "multi_thread")]
    async fn reading_again_replaces_the_text_and_keeps_the_rest() {
        let h = harness().await;
        let hash = seed_misread(&h).await;
        let meta = h.state.store.meta();
        let tag = meta
            .create_definition(MetaKind::Tag, "Strom", 1)
            .await
            .expect("tag");
        meta.assign(&hash, MetaKind::Tag, tag.definition_id, Source::Manual, 1)
            .await
            .expect("assign");
        let uri = format!("/documents/{hash}/read-again");
        let (_, _, page) = send(&h, get_req(&format!("/documents/{hash}"))).await;
        assert!(page.contains(&uri), "the page offers it");
        let (status, _, _) = send(&h, post_form(&uri, "ocr_lang=fra")).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);

        let status = read_again_and_wait(&h, post_form(&uri, "ocr_lang=eng")).await;
        assert_eq!(status, TaskStatus::Stored { hash: hash.clone() });
        let row = h.state.store.get(&hash).await.expect("get").expect("row");
        let text = row.text().expect("text");
        assert!(text.contains("The old clock"), "{text}");
        assert!(!text.contains("Stadtwerke"), "{text}");
        assert_eq!(
            (row.filename.as_deref(), row.ingested_at_unix_ms),
            (Some("p.pgm"), 7)
        );
        assert_eq!(meta.assignments_for(&hash).await.expect("tags").len(), 1);
        let hits = |q: &str| h.state.search.search(q, 5).expect("search").hits.len();
        assert_eq!((hits("clock"), hits("Stadtwerke")), (1, 0));
        let (_, _, page) = send(&h, get_req(&format!("/documents/{hash}"))).await;
        assert!(page.contains("Neu gelesen"), "recorded in the history");
    }

    /// Reading again from the list: every selected document gets a task, a
    /// missing original fails only its own, and a foreign one refuses all.
    /// Disable: read only the first of the queue in `read_many_again`.
    #[tokio::test(flavor = "multi_thread")]
    async fn several_documents_are_read_again_at_once() {
        let h = harness().await;
        let gone = seed_named(&h, "gone.pgm", 1).await;
        let hash = seed_misread(&h).await;
        let body = bulk_body(&[&gone, &hash], "action=read_again");
        let (status, location, body) = send(&h, post_form("/documents/bulk", &body)).await;
        assert_eq!(status, StatusCode::SEE_OTHER, "{body}");
        assert_eq!(location.as_deref(), Some("/tasks"));
        let mut done = Vec::new();
        for id in 1..=2 {
            wait_for_task(&h, id).await;
            let task = h.state.tasks.get(id, &crate::customers::Scope::All);
            done.push(task.expect("task").status);
        }
        assert!(
            done.contains(&TaskStatus::Stored { hash: hash.clone() }),
            "{done:?}"
        );
        let failed = |t: &TaskStatus| matches!(t, TaskStatus::Failed { .. });
        assert_eq!(done.iter().filter(|t| failed(t)).count(), 1, "{done:?}");
        let row = h.state.store.get(&hash).await.expect("get").expect("row");
        assert!(!row.text().expect("text").contains("Stadtwerke"));
    }

    /// If the search index cannot be written, the document keeps its old text.
    /// Disable: drop the second `put_recalled` in `ingest::store_reading`.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_failed_index_write_leaves_the_document_unchanged() {
        let h = harness().await;
        let hash = seed_misread(&h).await;
        std::fs::remove_dir_all(h._dirs.1.path()).expect("take the index away");
        let uri = format!("/documents/{hash}/read-again");
        let status = read_again_and_wait(&h, post_form(&uri, "ocr_lang=eng")).await;
        assert!(matches!(status, TaskStatus::Failed { .. }), "{status:?}");
        let row = h.state.store.get(&hash).await.expect("get").expect("row");
        assert!(row.text().expect("text").contains("Stadtwerke"));
        assert_eq!((row.mean_confidence, row.ingested_at_unix_ms), (90, 7));
    }

    /// Only a caller who sees the document may have it read again, and that is
    /// checked again before the new text is written; without an original there
    /// is nothing to read.
    /// Disable: replace the `lock_visible` in `document_read_again`'s task by
    /// the bare lock.
    #[tokio::test(flavor = "multi_thread")]
    async fn reading_again_is_refused_to_others_and_after_a_move() {
        let h = harness_with(Some(POLICY)).await;
        let hash = seed_misread(&h).await;
        let meta = h.state.store.meta();
        meta.set_customer(&hash, Some("K01"), 1).await.expect("k01");
        let req = |hash: &str, role: &str| {
            let uri = format!("/documents/{hash}/read-again");
            as_role(post_form(&uri, "ocr_lang=eng"), role)
        };
        let (status, _, _) = send(&h, req(&hash, "paperless.k02")).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let bare = seed(&h, b"no original").await;
        meta.set_customer(&bare, Some("K01"), 1).await.expect("k01");
        let (status, _, _) = send(&h, req(&bare, "paperless.k01")).await;
        assert_eq!(status, StatusCode::NOT_FOUND);

        // Held from before the reading ends until the document has moved.
        let (status, location, _) = send(&h, req(&hash, "paperless.k01")).await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        let key = ContentSha256::from_hex(&hash).expect("hash");
        let held = h.state.hash_lock(&key).lock_owned().await;
        meta.set_customer(&hash, Some("K02"), 2)
            .await
            .expect("move");
        drop(held);
        let id = location.expect("location")["/tasks/".len()..]
            .parse()
            .expect("task id");
        wait_for_task(&h, id).await;
        let task = h.state.tasks.get(id, &crate::customers::Scope::All);
        assert!(matches!(
            task.expect("task").status,
            TaskStatus::Failed { .. }
        ));
        let row = h.state.store.get(&hash).await.expect("get").expect("row");
        assert!(row.text().expect("text").contains("Stadtwerke"));
    }

    /// Slice B: upload then download returns the exact bytes, as an attachment
    /// that a browser cannot sniff into a page. A second upload of the same
    /// bytes runs no recognition and stores no second blob.
    #[tokio::test(flavor = "multi_thread")]
    async fn an_upload_keeps_its_original_and_a_duplicate_adds_nothing() {
        let h = harness().await;
        let bytes = page_bytes();
        let outcome = ingest(
            &h.state,
            bytes.clone(),
            Some("scan 01.pgm".to_string()),
            "image/x-portable-graymap",
        )
        .await
        .expect("ingest");
        let IngestOutcome::Stored { hash_hex: hash, .. } = outcome else {
            panic!("first upload must be stored, got {outcome:?}");
        };
        assert_eq!(blob_files(&h), 1);

        let (status, headers, body) =
            send_raw(&h, get_req(&format!("/documents/{hash}/original"))).await;
        assert_eq!(status, StatusCode::OK);
        assert!(body == bytes, "downloaded bytes differ from the upload");
        assert_eq!(headers[header::CONTENT_TYPE], "image/x-portable-graymap");
        assert_eq!(headers[header::X_CONTENT_TYPE_OPTIONS], "nosniff");
        assert_eq!(
            headers[header::CONTENT_DISPOSITION],
            "attachment; filename=\"scan 01.pgm\"; filename*=UTF-8''scan%2001.pgm"
        );
        let (_, _, page) = send(&h, get_req(&format!("/documents/{hash}"))).await;
        assert!(page.contains(&format!("href=\"/documents/{hash}/original\"")));

        let row_before = h.state.store.get(&hash).await.expect("get").expect("row");
        let again = ingest(
            &h.state,
            bytes,
            Some("other name.pgm".to_string()),
            "image/png",
        )
        .await
        .expect("ingest again");
        match again {
            IngestOutcome::Duplicate {
                hash_hex,
                original_added,
                ..
            } => {
                assert_eq!(hash_hex, hash);
                assert!(!original_added, "an intact original was rewritten");
            }
            other => panic!("second upload must be a duplicate, got {other:?}"),
        }
        assert_eq!(blob_files(&h), 1, "a duplicate stored a second blob");
        let row_after = h.state.store.get(&hash).await.expect("get").expect("row");
        assert_eq!(
            row_after.ingested_at_unix_ms,
            row_before.ingested_at_unix_ms
        );
        assert_eq!(row_after.filename, row_before.filename);
    }

    /// Slice B: a document stored before the blob store has a row and no
    /// original. Its detail page says so and the download is 404. Uploading
    /// the same bytes keeps them as its original and changes neither the row
    /// nor its metadata.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_duplicate_of_a_document_without_original_attaches_it() {
        let h = harness().await;
        let legacy = b"legacy upload bytes";
        let hash = seed(&h, legacy).await;
        let def = h
            .state
            .store
            .meta()
            .create_definition(MetaKind::Tag, "Alt", 1)
            .await
            .expect("create");
        let (status, _, _) = send(
            &h,
            post_form(
                &format!("/documents/{hash}/assign"),
                &format!("kind=tag&definition_id={}", def.definition_id),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::SEE_OTHER);

        let (_, _, page) = send(&h, get_req(&format!("/documents/{hash}"))).await;
        assert!(page.contains("Das Original fehlt"));
        assert!(!page.contains(&format!("/documents/{hash}/original")));
        let (status, _, _) = send_raw(&h, get_req(&format!("/documents/{hash}/original"))).await;
        assert_eq!(status, StatusCode::NOT_FOUND);

        let row_before = h.state.store.get(&hash).await.expect("get").expect("row");
        let assigns_before = h
            .state
            .store
            .meta()
            .assignments_for(&hash)
            .await
            .expect("for");
        // Not an image: proves the bytes never reached the decoder or OCR.
        let outcome = ingest(&h.state, legacy.to_vec(), None, "image/png")
            .await
            .expect("ingest");
        assert!(
            matches!(
                outcome,
                IngestOutcome::Duplicate {
                    original_added: true,
                    ..
                }
            ),
            "{outcome:?}"
        );
        let row_after = h.state.store.get(&hash).await.expect("get").expect("row");
        assert_eq!(
            row_after.ingested_at_unix_ms,
            row_before.ingested_at_unix_ms
        );
        assert_eq!(row_after.doc_ir_json, row_before.doc_ir_json);
        assert_eq!(row_after.filename, row_before.filename);
        assert_eq!(
            h.state
                .store
                .meta()
                .assignments_for(&hash)
                .await
                .expect("for"),
            assigns_before
        );

        let (status, _, body) = send_raw(&h, get_req(&format!("/documents/{hash}/original"))).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, legacy);
        let (_, _, page) = send(&h, get_req(&format!("/documents/{hash}"))).await;
        assert!(page.contains("Original herunterladen"));
    }

    /// Slice B, S-5: when the original cannot be written, no row is written
    /// either. A blob left without a row (a crash after the blob, before the
    /// row) is not served, and the next upload of the same bytes completes
    /// the document using that blob.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_document_row_is_never_written_without_its_original() {
        let h = harness().await;
        let bytes = page_bytes();
        let key = ContentSha256::of(&bytes);
        let hash = format!("{key:?}");

        // A file where the fan-out directory belongs makes the blob write fail.
        let block = h.state.blobs.root().join(&hash[..2]);
        std::fs::write(&block, b"not a directory").expect("block");
        match ingest(&h.state, bytes.clone(), None, "image/x-portable-graymap").await {
            Err(IngestError::Blob(_)) => {}
            other => panic!("expected a blob failure, got {other:?}"),
        }
        assert!(
            h.state.store.get(&hash).await.expect("get").is_none(),
            "a row was written although its original was not"
        );
        std::fs::remove_file(&block).expect("unblock");

        // The crash case: the blob exists, the row does not. Not served.
        h.state.blobs.put(&key, &bytes).expect("orphan blob");
        let (status, _, _) = send_raw(&h, get_req(&format!("/documents/{hash}/original"))).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "an orphan blob was served");

        let outcome = ingest(&h.state, bytes.clone(), None, "image/x-portable-graymap")
            .await
            .expect("ingest");
        assert!(
            matches!(outcome, IngestOutcome::Stored { .. }),
            "{outcome:?}"
        );
        assert_eq!(blob_files(&h), 1);
        let (status, _, body) = send_raw(&h, get_req(&format!("/documents/{hash}/original"))).await;
        assert_eq!(status, StatusCode::OK);
        assert!(body == bytes);
    }

    /// A customer row a failed attempt left without its document is not
    /// inherited by a later upload of the same bytes without a customer.
    /// Disable: write the customer in ingest only when one is given.
    #[tokio::test(flavor = "multi_thread")]
    async fn an_unfiled_upload_does_not_inherit_an_orphan_customer() {
        let h = harness().await;
        let bytes = page_bytes();
        let hash = format!("{:?}", ContentSha256::of(&bytes));
        let meta = h.state.store.meta();
        meta.set_customer(&hash, Some("K02"), 1)
            .await
            .expect("orphan");
        assert_eq!(
            meta.customer_of(&hash).await.expect("c").as_deref(),
            Some("K02"),
            "the orphan must exist, or this test measures nothing"
        );
        let outcome = ingest(&h.state, bytes, None, "image/x-portable-graymap")
            .await
            .expect("ingest");
        assert!(
            matches!(outcome, IngestOutcome::Stored { .. }),
            "{outcome:?}"
        );
        assert_eq!(
            meta.customer_of(&hash).await.expect("c"),
            None,
            "the new document inherited a customer it was not uploaded for"
        );
    }

    /// Details, assignments and a review flag left by a failed delete are not
    /// inherited by a later upload of the same bytes, and the leftover ASN is
    /// free again. Disable: drop the `forget_document` call in ingest.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_new_upload_does_not_inherit_orphan_details() {
        let h = harness().await;
        let bytes = page_bytes();
        let hash = format!("{:?}", ContentSha256::of(&bytes));
        let meta = h.state.store.meta();
        meta.set_details(&hash, Some("Alt"), Some("2020-01-01"), Some(77), 1)
            .await
            .expect("orphan details");
        meta.mark_reviewed(&hash, 1).await.expect("orphan review");
        assert!(
            meta.details_of(&hash).await.expect("d").is_some(),
            "the orphan must exist, or this test measures nothing"
        );
        let outcome = ingest(&h.state, bytes, None, "image/x-portable-graymap")
            .await
            .expect("ingest");
        assert!(
            matches!(outcome, IngestOutcome::Stored { .. }),
            "{outcome:?}"
        );
        assert_eq!(meta.details_of(&hash).await.expect("d"), None);
        assert_eq!(meta.hash_for_asn(77).await.expect("asn"), None, "ASN freed");
        assert!(!meta.is_reviewed(&hash).await.expect("r"));
    }

    /// Slice B: an original survives a restart. A new `AppState` over the same
    /// directories (what a redeploy with the volume does) serves the same
    /// bytes, and their SHA-256 is the document's key.
    #[tokio::test(flavor = "multi_thread")]
    async fn an_original_survives_a_restart() {
        let archive = tempfile::tempdir().expect("archive tempdir");
        let index = tempfile::tempdir().expect("index tempdir");
        let blobs = tempfile::tempdir().expect("blob tempdir");
        let load = || async {
            Arc::new(
                AppState::load(
                    FsPath::new(MODEL_DIR),
                    &archive.path().to_string_lossy(),
                    index.path(),
                    blobs.path(),
                    FsPath::new("/nonexistent/deepnsm/word_frequency"),
                    None,
                )
                .await
                .expect("AppState::load"),
            )
        };
        let bytes = page_bytes();
        let first = load().await;
        let hash = match ingest(
            &first,
            bytes.clone(),
            Some("p.pgm".to_string()),
            "image/png",
        )
        .await
        .expect("ingest")
        {
            IngestOutcome::Stored { hash_hex, .. } | IngestOutcome::Duplicate { hash_hex, .. } => {
                hash_hex
            }
        };
        drop(first);

        let state = load().await;
        let h = Harness {
            app: router(state.clone()),
            state,
            _dirs: (
                tempfile::tempdir().expect("unused"),
                tempfile::tempdir().expect("unused"),
                tempfile::tempdir().expect("unused"),
            ),
        };
        let (status, _, body) = send_raw(&h, get_req(&format!("/documents/{hash}/original"))).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(format!("{:?}", ContentSha256::of(&body)), hash);
        assert!(body == bytes);
    }

    /// Slice B: a delete and an upload of the same document take the same
    /// lock, so the delete cannot remove an original between the upload's
    /// original and row writes. Holding the lock here stalls both.
    ///
    /// Re-pinned for the trash: the document page's delete now only moves the
    /// document to the trash (it waits for the lock all the same); the removal
    /// of row and original is asserted after the trash's permanent delete.
    #[tokio::test(flavor = "multi_thread")]
    async fn delete_and_upload_of_one_document_wait_for_each_other() {
        let h = harness().await;
        let legacy = b"locked document";
        let hash = seed(&h, legacy).await;
        let key = ContentSha256::from_hex(&hash).expect("hex");
        let lock = h.state.hash_lock(&key);
        let held = lock.lock().await;

        let st = h.state.clone();
        let upload =
            tokio::spawn(async move { ingest(&st, legacy.to_vec(), None, "image/png").await });
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        assert!(
            !h.state.blobs.contains(&key),
            "the upload wrote its original without the lock"
        );
        assert!(!upload.is_finished());

        let app = h.app.clone();
        let del = tokio::spawn(async move {
            app.oneshot(post_form(&format!("/documents/{hash}/delete"), ""))
                .await
        });
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        assert!(!del.is_finished(), "the delete ran without the lock");
        let hash = format!("{key:?}");
        assert!(h.state.store.get(&hash).await.expect("get").is_some());

        drop(held);
        let outcome = upload.await.expect("join").expect("ingest");
        assert!(matches!(
            outcome,
            IngestOutcome::Duplicate {
                original_added: true,
                ..
            }
        ));
        del.await.expect("join").expect("delete");
        // The lock is first-come: the upload attached the original, then the
        // delete moved the document to the trash, leaving row and original.
        assert!(h.state.store.get(&hash).await.expect("get").is_some());
        assert!(h.state.blobs.contains(&key));
        assert!(h.state.store.meta().is_trashed(&hash).await.expect("t"));
        // The permanent delete removes row and original together.
        let (status, _, _) = send(&h, post_form(&format!("/trash/{hash}/delete"), "")).await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert!(h.state.store.get(&hash).await.expect("get").is_none());
        assert!(!h.state.blobs.contains(&key));
    }

    /// Slice B: a delete that started runs to the end even when its request is
    /// cancelled, so the hash lock is never released halfway through it.
    ///
    /// Re-pinned for the trash: the sequence that must survive cancellation is
    /// the permanent delete, so the document is trashed first and the request is
    /// `POST /trash/:hash/delete`.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_cancelled_delete_still_finishes_under_the_lock() {
        let h = harness().await;
        let original = b"delete survives cancellation";
        let hash = seed(&h, original).await;
        let key = ContentSha256::from_hex(&hash).expect("hex");
        h.state.blobs.put(&key, original).expect("put");
        h.state
            .store
            .meta()
            .trash(&hash, 1, None)
            .await
            .expect("trash");

        // Hold the lock so the delete is parked inside its sequence, then
        // cancel the request.
        let lock = h.state.hash_lock(&key);
        let held = lock.lock().await;
        let reached = crate::state::lock_probe::expect(&hash);
        let app = h.app.clone();
        let uri = format!("/trash/{hash}/delete");
        let req = tokio::spawn(async move { app.oneshot(post_form(&uri, "")).await });
        // Abort only once the delete has reached the lock (it signals just
        // before taking it), so the abort lands while it is parked there.
        tokio::time::timeout(std::time::Duration::from_secs(10), reached)
            .await
            .expect("the delete never reached the document's lock")
            .expect("probe dropped");
        req.abort();
        assert!(req.await.expect_err("aborted").is_cancelled());
        assert!(h.state.store.get(&hash).await.expect("get").is_some());

        drop(held);
        // The delete completes on its own: row and original both gone.
        let mut done = false;
        for _ in 0..200 {
            if h.state.store.get(&hash).await.expect("get").is_none()
                && !h.state.blobs.contains(&key)
            {
                done = true;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        assert!(done, "the cancelled delete did not finish");
        // And it released the lock when it was done: the guard is dropped just
        // after the original goes, so wait for it rather than sampling once.
        let reacquired = tokio::time::timeout(std::time::Duration::from_secs(5), lock.lock()).await;
        assert!(reacquired.is_ok(), "the delete never released the lock");
    }

    /// Slice B: the duplicate check runs before the lock, so a document can be
    /// deleted after the check said "already held". The upload re-checks under
    /// the lock and stores the document as new instead of pointing at nothing.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_duplicate_whose_document_was_deleted_meanwhile_is_stored_anew() {
        let h = harness().await;
        let bytes = page_bytes();
        let key = ContentSha256::of(&bytes);
        let hash = format!("{key:?}");
        h.state
            .store
            .put(&key, Some("old.pgm"), 90, false, &sample_ir(), 1, None)
            .await
            .expect("seed");

        // The upload passes the gate as a duplicate, then waits on the lock
        // while the document is deleted underneath it.
        let lock = h.state.hash_lock(&key);
        let held = lock.lock().await;
        let st = h.state.clone();
        let b = bytes.clone();
        let upload = tokio::spawn(async move {
            ingest(
                &st,
                b,
                Some("new.pgm".to_string()),
                "image/x-portable-graymap",
            )
            .await
        });
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        assert!(!upload.is_finished());
        h.state.store.delete(&hash).await.expect("delete");
        drop(held);

        let outcome = upload.await.expect("join").expect("ingest");
        assert!(
            matches!(outcome, IngestOutcome::Stored { .. }),
            "a deleted document was answered as a duplicate: {outcome:?}"
        );
        let row = h.state.store.get(&hash).await.expect("get").expect("row");
        assert_eq!(row.filename.as_deref(), Some("new.pgm"));
        let (status, _, body) = send_raw(&h, get_req(&format!("/documents/{hash}/original"))).await;
        assert_eq!(status, StatusCode::OK);
        assert!(body == bytes);
    }

    /// Slice B: altered stored bytes are refused, not served.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_tampered_original_is_refused() {
        let h = harness().await;
        let original = b"original bytes";
        let hash = seed(&h, original).await;
        let key = ContentSha256::from_hex(&hash).expect("hex");
        h.state.blobs.put(&key, original).expect("put");
        std::fs::write(blob_path(&h, &hash), b"altered bytes").expect("tamper");

        let (status, headers, body) =
            send_raw(&h, get_req(&format!("/documents/{hash}/original"))).await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert!(headers.get(header::CONTENT_DISPOSITION).is_none());
        assert!(!body.windows(13).any(|w| w == b"altered bytes"));
    }

    /// T-A3b: the cold tier's read-through. With the local original gone, it is
    /// fetched from its S3 placement, checked against its hash and written back
    /// locally; a forged copy in the bucket is never served; a damaged local
    /// copy is replaced from a good placement, and refused when there is none.
    /// Disable: skip the hash check in `cold::original_bytes`, or its refill,
    /// or its placement lookup.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_missing_original_is_read_back_from_its_placement() {
        let archive = tempfile::tempdir().expect("archive tempdir");
        let index = tempfile::tempdir().expect("index tempdir");
        let blobs = tempfile::tempdir().expect("blob tempdir");
        let bucket = Arc::new(crate::s3::memory::MemoryStore::default());
        let state = AppState::load(
            FsPath::new(MODEL_DIR),
            &archive.path().to_string_lossy(),
            index.path(),
            blobs.path(),
            FsPath::new("/nonexistent/deepnsm/word_frequency"),
            Some(crate::replica::Replica::new(bucket.clone(), "pl")),
        )
        .await
        .expect("AppState::load");
        let state = Arc::new(state);
        let h = Harness {
            app: router(state.clone()),
            state,
            _dirs: (archive, index, blobs),
        };
        let original = b"cold original";
        let hash = seed(&h, original).await;
        let key = ContentSha256::from_hex(&hash).expect("hex");
        h.state.blobs.put(&key, original).expect("put");
        let replica = h.state.replica.clone().expect("replica");
        replica
            .upload_document(
                &h.state.store,
                &h.state.blobs,
                &hash,
                Arc::new(tokio::sync::Mutex::new(())),
            )
            .await
            .expect("copy");
        let object = replica.original_key(&hash);
        let uri = format!("/documents/{hash}/original");

        h.state.blobs.delete(&key).expect("lose the local copy");
        let (status, _, body) = send_raw(&h, get_req(&uri)).await;
        assert_eq!(status, StatusCode::OK);
        assert!(body == original, "the placement's bytes are served");
        assert!(h.state.blobs.contains(&key), "and written back locally");

        bucket
            .objects
            .lock()
            .expect("lock")
            .insert(object.clone(), b"forged".to_vec());
        h.state.blobs.delete(&key).expect("lose it again");
        let (status, _, body) = send_raw(&h, get_req(&uri)).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "a forged copy is not served");
        assert!(!body.windows(6).any(|w| w == b"forged"));
        assert!(!h.state.blobs.contains(&key));

        bucket
            .objects
            .lock()
            .expect("lock")
            .insert(object.clone(), original.to_vec());
        h.state.blobs.put(&key, original).expect("put");
        std::fs::write(blob_path(&h, &hash), b"altered bytes").expect("tamper");
        let (status, _, body) = send_raw(&h, get_req(&uri)).await;
        assert_eq!(status, StatusCode::OK, "a damaged local copy is replaced");
        assert!(body == original);

        bucket
            .objects
            .lock()
            .expect("lock")
            .insert(object, b"forged".to_vec());
        std::fs::write(blob_path(&h, &hash), b"altered bytes").expect("tamper");
        let (status, _, _) = send_raw(&h, get_req(&uri)).await;
        assert_eq!(
            status,
            StatusCode::INTERNAL_SERVER_ERROR,
            "a damaged copy nothing can replace is still refused as damaged"
        );
    }

    /// A3 Graph tier: the pass copies the originals of the collections whose
    /// chosen cold store is the drive only (nothing before a choice, nothing
    /// once the policy stops allowing it), records each placement after the
    /// upload was confirmed (a failed upload records none and is retried by
    /// the next pass), skips what is placed already, and a lost local original
    /// is read back from the drive.
    /// Disable: record the placement before the upload, drop the collection
    /// filter, skip the policy check in `collections_for`, or leave the Graph
    /// tier out of the read-through.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_graph_pass_places_the_chosen_collections_after_the_upload() {
        use std::sync::atomic::Ordering;
        let archive = tempfile::tempdir().expect("archive tempdir");
        let index = tempfile::tempdir().expect("index tempdir");
        let blobs = tempfile::tempdir().expect("blob tempdir");
        let drive = Arc::new(crate::s3::memory::MemoryStore::default());
        let mut state = AppState::load(
            FsPath::new(MODEL_DIR),
            &archive.path().to_string_lossy(),
            index.path(),
            blobs.path(),
            FsPath::new("/nonexistent/deepnsm/word_frequency"),
            None,
        )
        .await
        .expect("AppState::load");
        state.cold_graph = Some(crate::cold::GraphCold {
            cfg: crate::graph::GraphConfig::for_tests(
                tesseract_paperless::archive_meta::Tier::SharePoint,
            ),
            store: drive.clone(),
        });
        state.policy = Some(
            crate::customers::CustomerPolicy::from_json(
                r#"{"version": 2, "cold_stores": {"contract": ["sharepoint"], "docs": ["onedrive"]},
                    "grants": [{"org":"o","role_key":"r","collection":"docs","access":"read","customers":"*"}]}"#,
            )
            .expect("policy"),
        );
        let state = Arc::new(state);
        let h = Harness {
            app: router(state.clone()),
            state,
            _dirs: (archive, index, blobs),
        };
        let stored = |bytes: &'static [u8], c: Collection, with_original: bool| {
            let h = &h;
            async move {
                let hash = seed_in(h, bytes, c, None).await;
                if with_original {
                    let key = ContentSha256::from_hex(&hash).expect("hex");
                    h.state.blobs.put(&key, bytes).expect("put");
                }
                hash
            }
        };
        let contract = stored(b"contract original", Collection::Contract, true).await;
        let howto = stored(b"how-to original", Collection::Docs, true).await;
        let bare = stored(b"contract without original", Collection::Contract, false).await;
        let meta = h.state.store.meta();
        use tesseract_paperless::archive_meta::Tier;

        let r = crate::cold::graph_pass(&h.state, &mut Default::default())
            .await
            .expect("pass");
        assert_eq!((r.copied, r.failed), (0, 0), "nothing before a choice");
        // Docs choose OneDrive, which this drive is not; contracts choose it.
        meta.set_cold_choice(Collection::Docs, Some(Tier::OneDrive), "op", 1)
            .await
            .expect("choose");
        meta.set_cold_choice(Collection::Contract, Some(Tier::SharePoint), "op", 1)
            .await
            .expect("choose");

        drive.down.store(true, Ordering::SeqCst);
        let r = crate::cold::graph_pass(&h.state, &mut Default::default())
            .await
            .expect("pass");
        assert_eq!((r.copied, r.failed), (0, 1));
        assert!(
            meta.placements_of(&contract)
                .await
                .expect("read")
                .is_empty(),
            "no row without the bytes"
        );

        drive.down.store(false, Ordering::SeqCst);
        let r = crate::cold::graph_pass(&h.state, &mut Default::default())
            .await
            .expect("pass");
        assert_eq!((r.copied, r.failed), (1, 0));
        let placed = meta.placements_of(&contract).await.expect("read");
        assert_eq!(placed.len(), 1);
        assert_eq!(placed[0].tier, "sharepoint");
        let row = h
            .state
            .store
            .get(&contract)
            .await
            .expect("read")
            .expect("row");
        assert_eq!(
            placed[0].locator,
            format!(
                "paperless/originals/contract/{}/{} {}.png",
                &crate::retention::day_of(row.ingested_at_unix_ms)[..7],
                row.filename
                    .as_deref()
                    .unwrap_or_default()
                    .trim_end_matches(".png"),
                &contract[..12]
            )
        );
        assert!(drive.keys().contains(&placed[0].locator));
        assert!(
            meta.placements_of(&howto).await.expect("read").is_empty(),
            "docs chose another store"
        );
        assert!(meta.placements_of(&bare).await.expect("read").is_empty());
        assert_eq!(
            crate::cold::graph_pass(&h.state, &mut Default::default())
                .await
                .expect("pass")
                .copied,
            0,
            "placed once"
        );
        // A choice the policy does not allow (docs may use OneDrive only) is
        // recorded by no route, but a stale or restored one is not followed.
        meta.set_cold_choice(Collection::Docs, Some(Tier::SharePoint), "op", 2)
            .await
            .expect("choose");
        assert_eq!(
            crate::cold::graph_pass(&h.state, &mut Default::default())
                .await
                .expect("pass")
                .copied,
            0,
            "a choice the policy does not allow is not followed"
        );
        assert!(meta.placements_of(&howto).await.expect("read").is_empty());

        let key = ContentSha256::from_hex(&contract).expect("hex");
        h.state.blobs.delete(&key).expect("lose the local copy");
        let back = crate::cold::original_bytes(&h.state, &key)
            .await
            .expect("read");
        assert_eq!(back.as_deref(), Some(&b"contract original"[..]));
        assert!(h.state.blobs.contains(&key));
    }

    /// Slice B: deleting a document removes its original; a malformed or
    /// unknown hash is 404 without touching the filesystem by that name.
    ///
    /// Re-pinned for the trash: the document page's delete keeps the original,
    /// and the trash's permanent delete removes it (the original assertion).
    #[tokio::test(flavor = "multi_thread")]
    async fn delete_removes_the_original_and_bad_hashes_are_404() {
        let h = harness().await;
        let original = b"to be deleted";
        let hash = seed(&h, original).await;
        let key = ContentSha256::from_hex(&hash).expect("hex");
        h.state.blobs.put(&key, original).expect("put");

        let (status, _, _) = send(&h, post_form(&format!("/documents/{hash}/delete"), "")).await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert!(
            h.state.blobs.contains(&key),
            "moving to the trash removed the original"
        );
        let (status, _, _) = send(&h, post_form(&format!("/trash/{hash}/delete"), "")).await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert!(
            !h.state.blobs.contains(&key),
            "the original outlived its document"
        );

        for bad in [
            "nothex".to_string(),
            "..%2F..%2Fetc%2Fpasswd".to_string(),
            hash.to_uppercase(),
            format!("{:?}", ContentSha256::of(b"never stored")),
        ] {
            let (status, _, _) = send_raw(&h, get_req(&format!("/documents/{bad}/original"))).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{bad}");
        }
    }

    #[test]
    fn only_plain_image_types_are_served_as_such() {
        assert_eq!(download_mime("image/png"), "image/png");
        assert_eq!(
            download_mime("image/x-portable-graymap"),
            "image/x-portable-graymap"
        );
        for risky in [
            "image/svg+xml",
            "text/html",
            "image/",
            "image/png; charset=utf-8",
            "image/PNG",
            // `application/pdf` used to be listed here. PDF uploads are now
            // archived as PDFs and served exactly (always as an attachment
            // with `nosniff`); `download_mime_passes_pdf_through_exactly`
            // pins that and every near-miss spelling.
            "application/x-pdf",
            "",
        ] {
            assert_eq!(download_mime(risky), "application/octet-stream", "{risky}");
        }
    }

    #[test]
    fn download_names_drop_directories_and_quote_safely() {
        let h = "ab".repeat(32);
        assert_eq!(download_name(Some("../../etc/passwd"), &h), "passwd");
        assert_eq!(download_name(Some("C:\\scans\\a.png"), &h), "a.png");
        assert_eq!(download_name(Some(".."), &h), h);
        assert_eq!(download_name(None, &h), h);
        assert_eq!(
            ascii_fallback("Rechnung \"März\".png"),
            "Rechnung _M_rz_.png"
        );
        assert_eq!(percent_encode_filename("März 1.png"), "M%C3%A4rz%201.png");
    }

    /// German is the default document language, and it is the German model: its
    /// charset has the umlauts and ß, which the English one lacks. CAN FIRE: load
    /// `eng` for both languages, or default to `Eng`.
    #[tokio::test]
    async fn german_documents_use_the_german_model() {
        let h = harness().await;
        assert_eq!(crate::state::OcrLang::default(), crate::state::OcrLang::Deu);
        let (deu, lang) = h.state.executor_for(crate::state::OcrLang::Deu);
        assert_eq!(lang, crate::state::OcrLang::Deu);
        for c in ["ä", "ö", "ü", "ß", "Ä"] {
            assert!(deu.charset().unichar_to_id(c).is_some(), "deu lacks {c}");
        }
        let (eng, lang) = h.state.executor_for(crate::state::OcrLang::Eng);
        assert_eq!(lang, crate::state::OcrLang::Eng);
        assert!(eng.charset().unichar_to_id("ß").is_none());
        assert_eq!(
            crate::state::OcrLang::parse("eng"),
            Some(crate::state::OcrLang::Eng)
        );
        assert_eq!(crate::state::OcrLang::parse("fra"), None);
    }

    /// Without the German files the app still starts, and German uploads are
    /// recognized with English (and say so in the language they return).
    #[tokio::test]
    async fn without_the_german_model_german_falls_back_to_english() {
        let models = tempfile::tempdir().expect("model tempdir");
        for f in ["eng.lstm", "eng.lstm-unicharset", "eng.lstm-recoder"] {
            std::fs::copy(FsPath::new(MODEL_DIR).join(f), models.path().join(f)).expect("copy");
        }
        let archive = tempfile::tempdir().expect("archive tempdir");
        let index = tempfile::tempdir().expect("index tempdir");
        let blobs = tempfile::tempdir().expect("blob tempdir");
        let state = AppState::load(
            models.path(),
            &archive.path().to_string_lossy(),
            index.path(),
            blobs.path(),
            FsPath::new("/nonexistent/deepnsm/word_frequency"),
            None,
        )
        .await
        .expect("loads with eng alone");
        assert!(state.executor_deu.is_none());
        assert_eq!(
            state.executor_for(crate::state::OcrLang::Deu).1,
            crate::state::OcrLang::Eng
        );
    }

    /// The interface is German by default and English when the `lang` cookie says
    /// so; the upload form offers the document language with German selected.
    #[tokio::test]
    async fn the_interface_is_german_unless_english_is_chosen() {
        let h = harness().await;
        let get = |cookie: Option<&'static str>| {
            let mut r = Request::builder().uri("/");
            if let Some(c) = cookie {
                r = r.header(header::COOKIE, c);
            }
            r.body(Body::empty()).expect("request")
        };
        let (status, _, de) = send(&h, get(None)).await;
        assert_eq!(status, StatusCode::OK);
        assert!(de.contains("<html lang=\"de\""));
        assert!(de.contains(">Dokument erfassen</button>"));
        assert!(de.contains(">Dokumente</a>"));
        assert!(de.contains("<option value=\"deu\" selected>Deutsch</option>"));
        assert!(!de.contains("Ingest document"));
        let (_, _, en) = send(&h, get(Some("lang=en"))).await;
        assert!(en.contains("<html lang=\"en\""));
        assert!(en.contains(">Ingest document</button>"));
        assert!(en.contains("<option value=\"deu\" selected>German</option>"));
        assert!(!en.contains("Dokument erfassen"));
    }

    /// The switch sets the cookie and goes back to the page it was clicked on.
    #[tokio::test]
    async fn the_language_switch_remembers_and_returns() {
        let h = harness().await;
        let req = Request::builder()
            .uri("/lang?set=en")
            .header(header::HOST, "ocr.example")
            .header(header::REFERER, "https://ocr.example/documents?q=Strom")
            .body(Body::empty())
            .expect("request");
        let resp = h.app.clone().oneshot(req).await.expect("oneshot");
        assert_eq!(resp.headers()[header::LOCATION], "/documents?q=Strom");
        assert!(resp.headers()[header::SET_COOKIE]
            .to_str()
            .unwrap()
            .starts_with("lang=en;"));
        // A referer from another site is not followed.
        let req = Request::builder()
            .uri("/lang?set=de")
            .header(header::HOST, "ocr.example")
            .header(header::REFERER, "https://evil.example/x")
            .body(Body::empty())
            .expect("request");
        let resp = h.app.clone().oneshot(req).await.expect("oneshot");
        assert_eq!(resp.headers()[header::LOCATION], "/dashboard");
    }

    /// An unknown document language is refused before anything is recognized.
    #[tokio::test]
    async fn an_unknown_document_language_is_refused() {
        let h = harness().await;
        let b = "XLANGX";
        let mut body = Vec::new();
        body.extend_from_slice(
            format!("--{b}\r\nContent-Disposition: form-data; name=\"ocr_lang\"\r\n\r\nfra\r\n")
                .as_bytes(),
        );
        body.extend_from_slice(
            format!("--{b}\r\nContent-Disposition: form-data; name=\"url\"\r\n\r\nhttps://example.com/x.png\r\n")
                .as_bytes(),
        );
        body.extend_from_slice(format!("--{b}--\r\n").as_bytes());
        let req = Request::builder()
            .method("POST")
            .uri("/upload")
            .header(
                header::CONTENT_TYPE,
                format!("multipart/form-data; boundary={b}"),
            )
            .body(Body::from(body))
            .expect("request");
        let (status, location, page) = send(&h, req).await;
        assert_eq!(status, StatusCode::OK, "the form again, with the error");
        assert!(location.is_none());
        assert!(page.contains("not a document language"), "{page}");
        assert_eq!(h.state.store.count().await.expect("count"), 0);
    }

    /// Status, `Location` header (if any) and body text.
    async fn send(h: &Harness, req: Request<Body>) -> (StatusCode, Option<String>, String) {
        let resp = h.app.clone().oneshot(req).await.expect("oneshot");
        let status = resp.status();
        let location = resp
            .headers()
            .get(header::LOCATION)
            .and_then(|v| v.to_str().ok())
            .map(str::to_string);
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .expect("body");
        (
            status,
            location,
            String::from_utf8_lossy(&bytes).to_string(),
        )
    }

    /// G4. Disable: make `document_detail` (or `suggestions_for`) write --
    /// auto-accept a suggestion, call `mark_reviewed`, or `remine`. The
    /// page-rendered assertions keep the test from passing on an error page
    /// that never reached the metadata code.
    #[tokio::test(flavor = "multi_thread")]
    async fn get_document_detail_writes_nothing() {
        let h = harness().await;
        let hash = seed(&h, b"g4").await;
        h.state
            .store
            .meta()
            .create_definition(MetaKind::Tag, "Energie", 1)
            .await
            .expect("create");

        let (status, _, body) = send(&h, get_req(&format!("/documents/{hash}"))).await;
        assert_eq!(status, StatusCode::OK);
        assert!(body.contains("Nicht geprüft"), "the metadata card rendered");
        assert!(body.contains("Energie"), "the definition is offered");

        let meta = h.state.store.meta();
        assert!(
            meta.assignments_for(&hash).await.expect("for").is_empty(),
            "G4: a GET assigned something"
        );
        assert!(
            !meta.is_reviewed(&hash).await.expect("is"),
            "G4: a GET marked the document reviewed"
        );
    }

    /// G5. Disable: have `document_accept` also call `mark_reviewed`, or
    /// write `Source::Manual`.
    #[tokio::test(flavor = "multi_thread")]
    async fn accept_writes_one_auto_accepted_row_and_no_review() {
        let h = harness().await;
        let hash = seed(&h, b"g5").await;
        let tag = h
            .state
            .store
            .meta()
            .create_definition(MetaKind::Tag, "Energie", 1)
            .await
            .expect("create")
            .definition_id;

        let (status, location, _) = send(
            &h,
            post_form(
                &format!("/documents/{hash}/accept"),
                &format!("kind=tag&definition_id={tag}"),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert_eq!(
            location.as_deref(),
            Some(format!("/documents/{hash}").as_str())
        );

        let meta = h.state.store.meta();
        let rows = meta.assignments_for(&hash).await.expect("for");
        assert_eq!(rows.len(), 1, "exactly one assignment: {rows:?}");
        assert_eq!(rows[0].kind, MetaKind::Tag);
        assert_eq!(rows[0].definition_id, tag);
        assert_eq!(rows[0].source, Source::AutoAccepted);
        assert!(
            !meta.is_reviewed(&hash).await.expect("is"),
            "G5: accept must not mark the document reviewed"
        );
    }

    /// Disable: make the `"true"` arm of `document_review` a no-op, or swap
    /// the two arms.
    #[tokio::test(flavor = "multi_thread")]
    async fn review_toggle_marks_and_clears() {
        let h = harness().await;
        let hash = seed(&h, b"review").await;
        let uri = format!("/documents/{hash}/review");

        let (status, _, _) = send(&h, post_form(&uri, "reviewed=true")).await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert!(h.state.store.meta().is_reviewed(&hash).await.expect("is"));

        let (status, _, _) = send(&h, post_form(&uri, "reviewed=false")).await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert!(!h.state.store.meta().is_reviewed(&hash).await.expect("is"));

        let (status, _, _) = send(&h, post_form(&uri, "reviewed=maybe")).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }

    /// G12 via HTTP. Disable: have `document_assign` force `MetaKind::Tag`
    /// (the correspondent ids then resolve to nothing and both POSTs fail),
    /// or drop the delete-first step in `MetaStore::assign`.
    #[tokio::test(flavor = "multi_thread")]
    async fn assigning_a_correspondent_twice_leaves_one_row() {
        let h = harness().await;
        let hash = seed(&h, b"g12").await;
        for name in ["Alpha", "Beta"] {
            h.state
                .store
                .meta()
                .create_definition(MetaKind::Correspondent, name, 1)
                .await
                .expect("create");
        }
        let uri = format!("/documents/{hash}/assign");
        for id in [0, 1] {
            let (status, _, _) = send(
                &h,
                post_form(&uri, &format!("kind=correspondent&definition_id={id}")),
            )
            .await;
            assert_eq!(status, StatusCode::SEE_OTHER);
        }
        let rows = h
            .state
            .store
            .meta()
            .assignments_for(&hash)
            .await
            .expect("for");
        let corr: Vec<_> = rows
            .iter()
            .filter(|r| r.kind == MetaKind::Correspondent)
            .collect();
        assert_eq!(corr.len(), 1, "{rows:?}");
        assert_eq!(
            corr[0].definition_id, 1,
            "the later POST replaced the earlier"
        );
        assert_eq!(corr[0].source, Source::Manual);
    }

    /// G14 via HTTP. Disable: default the created definition to ANY (in
    /// `MetaStore::create_definition` or by a `set_rule` in the handler).
    #[tokio::test(flavor = "multi_thread")]
    async fn create_via_http_yields_an_auto_definition() {
        let h = harness().await;
        let (status, location, _) = send(
            &h,
            post_form("/definitions/create", "kind=tag&name=Energie"),
        )
        .await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert_eq!(location.as_deref(), Some("/definitions"));

        let defs = h
            .state
            .store
            .meta()
            .definitions()
            .await
            .expect("definitions");
        assert_eq!(defs.len(), 1);
        assert_eq!(defs[0].name, "Energie");
        assert_eq!(defs[0].kind, MetaKind::Tag);
        assert_eq!(defs[0].match_algorithm, MATCH_AUTO);
    }

    /// Disable: drop `require_name` from `definition_create` -- `MetaStore`
    /// stores the empty name and the POST redirects.
    #[tokio::test(flavor = "multi_thread")]
    async fn an_empty_name_is_refused_and_nothing_is_stored() {
        let h = harness().await;
        let (status, _, body) = send(
            &h,
            post_form("/definitions/create", "kind=tag&name=%20%20%20"),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(body.contains("must not be empty"), "{body}");
        assert!(h
            .state
            .store
            .meta()
            .definitions()
            .await
            .expect("definitions")
            .is_empty());
    }

    /// Disable: drop the `from_paperless` filter in `definition_rule`
    /// (algorithm 7 would be stored), or `parse_kind`'s `ok_or_else`.
    #[tokio::test(flavor = "multi_thread")]
    async fn unknown_kind_and_algorithm_are_400() {
        let h = harness().await;
        let (status, _, _) = send(&h, post_form("/definitions/create", "kind=folder&name=x")).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);

        h.state
            .store
            .meta()
            .create_definition(MetaKind::Tag, "Energie", 1)
            .await
            .expect("create");
        let (status, _, _) = send(
            &h,
            post_form(
                "/definitions/rule",
                "kind=tag&definition_id=0&match_algorithm=7&match_pattern=x",
            ),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let d = &h
            .state
            .store
            .meta()
            .definitions()
            .await
            .expect("definitions")[0];
        assert_eq!(
            d.match_algorithm, MATCH_AUTO,
            "the refused rule stored nothing"
        );

        // The can-succeed half: a valid rule is stored, and an unchecked
        // checkbox (absent field) means case-sensitive.
        let (status, _, _) = send(
            &h,
            post_form(
                "/definitions/rule",
                "kind=tag&definition_id=0&match_algorithm=1&match_pattern=strom",
            ),
        )
        .await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        let d = &h
            .state
            .store
            .meta()
            .definitions()
            .await
            .expect("definitions")[0];
        assert_eq!(
            (
                d.match_algorithm,
                d.match_pattern.as_str(),
                d.case_insensitive
            ),
            (1, "strom", false)
        );
    }

    /// Disable: register no `/definitions` route, or render the sections
    /// from an empty list. The before/after pair keeps the name from being
    /// present for another reason.
    #[tokio::test(flavor = "multi_thread")]
    async fn definitions_page_lists_a_created_definition() {
        let h = harness().await;
        let (status, _, before) = send(&h, get_req("/definitions")).await;
        assert_eq!(status, StatusCode::OK);
        assert!(!before.contains("Energie"));
        assert!(before.contains("Pending"), "the AUTO status is shown");

        send(
            &h,
            post_form("/definitions/create", "kind=tag&name=Energie"),
        )
        .await;
        let (status, _, after) = send(&h, get_req("/definitions")).await;
        assert_eq!(status, StatusCode::OK);
        assert!(after.contains("Energie"));
        assert!(
            after.contains("class=\"badge\">Auto<"),
            "a new definition shows its algorithm badge"
        );
    }

    /// The shell: every page carries the same menu, and in each of its two
    /// copies (side and compact) exactly the page's own entry is marked current.
    #[tokio::test(flavor = "multi_thread")]
    async fn every_page_has_the_menu_with_its_own_entry_current() {
        let h = harness().await;
        let hash = seed(&h, b"shell").await;
        for (uri, current) in [
            ("/".to_string(), "/\""),
            ("/dashboard".to_string(), "/dashboard\""),
            ("/inbox".to_string(), "/inbox\""),
            ("/documents".to_string(), "/documents\""),
            (format!("/documents/{hash}"), "/documents\""),
            (format!("/documents/{hash}?from=inbox"), "/inbox\""),
            (
                "/definitions?kind=tag".to_string(),
                "/definitions?kind=tag\"",
            ),
            (
                "/definitions?kind=correspondent".to_string(),
                "/definitions?kind=correspondent\"",
            ),
            ("/workflows".to_string(), "/workflows\""),
        ] {
            let (status, _, body) = send(&h, get_req(&uri)).await;
            assert_eq!(status, StatusCode::OK, "{uri}");
            assert!(body.contains("<nav class=\"main\""), "{uri}: no menu");
            // Two menus carry it: the side menu and the compact phone menu, which
            // mark the same entry so the current section survives at phone width.
            assert_eq!(
                body.matches(" aria-current=\"page\">").count(),
                2,
                "{uri}: one current entry per menu"
            );
            assert_eq!(
                body.matches(&format!("href=\"{current} aria-current=\"page\""))
                    .count(),
                2,
                "{uri}: wrong current entry"
            );
            assert!(!body.contains("{{"), "{uri}: unrendered template syntax");
        }
        // The page listing all kinds marks no menu entry current.
        let (_, _, body) = send(&h, get_req("/definitions")).await;
        assert_eq!(body.matches(" aria-current=\"page\">").count(), 0);
    }

    /// The workflows page creates, lists, toggles and deletes a workflow;
    /// unknown ids answer 404 and a bad form 400.
    #[tokio::test(flavor = "multi_thread")]
    async fn workflows_page_creates_toggles_and_deletes() {
        let h = harness().await;
        let meta = h.state.store.meta();
        let tag = meta
            .create_definition(MetaKind::Tag, "Rechnung", 1)
            .await
            .expect("tag")
            .definition_id;
        let (status, _, empty) = send(&h, get_req("/workflows")).await;
        assert_eq!(status, StatusCode::OK);
        assert!(empty.contains("Rechnung"), "the form offers the tag");
        assert!(!empty.contains("Invoices"));

        let body = format!(
            "name=Invoices&sort_order=2&enabled=on&filename_filter=*.pdf&match_algorithm=1\
             &match_pattern=rechnung&case_insensitive=on&action1_verb=assign&action1_target=tag%3A{tag}\
             &action2_verb=assign&action2_target="
        );
        let (status, location, _) = send(&h, post_form("/workflows", &body)).await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert_eq!(location.as_deref(), Some("/workflows"));
        let stored = meta.workflows().await.expect("list");
        assert_eq!(stored.len(), 1);
        let w = &stored[0];
        assert_eq!(w.actions, vec![WorkflowAction::Assign(MetaKind::Tag, tag)]);
        assert_eq!(w.filename_filter.as_deref(), Some("*.pdf"));
        assert!(w.enabled && w.match_insensitive);
        let (_, _, page) = send(&h, get_req("/workflows")).await;
        assert!(page.contains("Invoices") && page.contains("<code>*.pdf</code>"));

        for bad in [
            "name=X&match_algorithm=6&action1_verb=assign&action1_target=tag%3A1".to_string(),
            "name=X&sort_order=two&action1_verb=assign&action1_target=tag%3A1".to_string(),
            format!("name=X&action1_verb=move&action1_target=tag%3A{tag}"),
            "name=X".to_string(),
        ] {
            let (status, _, _) = send(&h, post_form("/workflows", &bad)).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{bad}");
        }
        let id = w.workflow_id;
        let created = w.created_ms;
        assert!(page.contains(&format!("name=\"created\" value=\"{created}\"")));
        // A form from before the id was given to another workflow changes
        // nothing.
        let stale = created + 1;
        let (status, _, _) = send(
            &h,
            post_form(
                &format!("/workflows/{id}/enabled"),
                &format!("enabled=false&created={stale}"),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert!(meta.workflow(id).await.expect("get").expect("row").enabled);
        let (status, _, _) = send(
            &h,
            post_form(
                &format!("/workflows/{id}/enabled"),
                &format!("enabled=false&created={created}"),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert!(!meta.workflow(id).await.expect("get").expect("row").enabled);
        let (status, _, _) = send(
            &h,
            post_form("/workflows/99/enabled", "enabled=true&created=0"),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let (status, _, _) = send(
            &h,
            post_form(
                &format!("/workflows/{id}/delete"),
                &format!("created={stale}"),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let (status, _, _) = send(
            &h,
            post_form(
                &format!("/workflows/{id}/delete"),
                &format!("created={created}"),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert_eq!(meta.workflows().await.expect("list"), Vec::new());
        let (status, _, _) = send(
            &h,
            post_form(
                &format!("/workflows/{id}/delete"),
                &format!("created={created}"),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }

    /// An upload runs the workflows whose filters match, in run order, with
    /// `source = rule`: a later workflow removes what an earlier one assigned,
    /// and a workflow whose filename filter fails does nothing.
    /// Disable: drop the `run_workflows` call in `ingest_for_customer`.
    #[tokio::test(flavor = "multi_thread")]
    async fn an_upload_runs_the_matching_workflows_in_order() {
        use tesseract_paperless::archive_meta::NewWorkflow;
        let h = harness().await;
        let meta = h.state.store.meta();
        let mut ids = Vec::new();
        for name in ["Scan", "Temp", "Image"] {
            ids.push(
                meta.create_definition(MetaKind::Tag, name, 1)
                    .await
                    .expect("tag")
                    .definition_id,
            );
        }
        let (scan, temp, image) = (ids[0], ids[1], ids[2]);
        let workflow =
            |name: &str, order: i32, glob: &str, actions: Vec<WorkflowAction>| NewWorkflow {
                name: name.into(),
                enabled: true,
                sort_order: order,
                filename_filter: Some(glob.into()),
                match_algorithm: 0,
                match_pattern: String::new(),
                match_insensitive: true,
                actions,
            };
        // Added first but ordered last: removes what "tag scans" assigns.
        meta.add_workflow(
            &workflow(
                "untag",
                9,
                "*.pgm",
                vec![WorkflowAction::Remove(MetaKind::Tag, temp)],
            ),
            1,
        )
        .await
        .expect("untag");
        meta.add_workflow(
            &workflow(
                "tag scans",
                0,
                "scan*.PGM",
                vec![
                    WorkflowAction::Assign(MetaKind::Tag, scan),
                    WorkflowAction::Assign(MetaKind::Tag, temp),
                ],
            ),
            1,
        )
        .await
        .expect("tag scans");
        meta.add_workflow(
            &workflow(
                "images",
                0,
                "*.png",
                vec![WorkflowAction::Assign(MetaKind::Tag, image)],
            ),
            1,
        )
        .await
        .expect("images");

        let outcome = ingest(
            &h.state,
            page_bytes(),
            Some("scan 01.pgm".to_string()),
            "image/x-portable-graymap",
        )
        .await
        .expect("ingest");
        let IngestOutcome::Stored { hash_hex: hash, .. } = outcome else {
            panic!("a new page is stored");
        };
        let tags: Vec<(u32, Source)> = meta
            .assignments_for(&hash)
            .await
            .expect("assignments")
            .into_iter()
            .filter(|a| a.kind == MetaKind::Tag)
            .map(|a| (a.definition_id, a.source))
            .collect();
        assert_eq!(tags, vec![(scan, Source::Rule)]);
    }

    /// The pages every shell test below renders: one per template.
    async fn shell_pages(h: &Harness) -> Vec<(String, String)> {
        let hash = seed(h, b"shell-pages").await;
        let mut pages = Vec::new();
        for uri in [
            "/".to_string(),
            "/dashboard".to_string(),
            "/inbox".to_string(),
            "/documents".to_string(),
            format!("/documents/{hash}"),
            "/definitions".to_string(),
            "/definitions?kind=tag".to_string(),
        ] {
            let (status, _, body) = send(h, get_req(&uri)).await;
            assert_eq!(status, StatusCode::OK, "{uri}");
            pages.push((uri, body));
        }
        pages
    }

    /// The phone rule exactly as `base.html` writes it.
    const PHONE_RULE: &str = "@media (max-width: 640px) { .a2-body, .a2-body.mode-main-wide { grid-template-columns: minmax(0, 1fr); } aside.sidemenu-region, aside.quick-rail { display: none; } nav.topnav-links { display: flex; flex-wrap: wrap; } }";

    /// Every page lays itself out on the shared main-wide grid, carries the
    /// shared zone rules once, and collapses to one column on a phone with the
    /// rule placed after them (equal specificity: the later rule wins).
    /// Disable: drop `zones_css()` from `base.html` (the count becomes 0), or
    /// move the phone rule above it.
    #[tokio::test(flavor = "multi_thread")]
    async fn every_page_uses_the_main_wide_grid_and_collapses_on_a_phone() {
        let h = harness().await;
        for (uri, body) in shell_pages(&h).await {
            assert!(
                body.contains("<div class=\"a2-body mode-main-wide\">"),
                "{uri}: not the main-wide grid"
            );
            assert_eq!(
                body.matches(a2ui_layout::ZONES_CSS).count(),
                1,
                "{uri}: the zone rules must appear exactly once"
            );
            let zones_at = body.find(a2ui_layout::ZONES_CSS).expect("zone rules");
            let phone_at = body
                .find(PHONE_RULE)
                .unwrap_or_else(|| panic!("{uri}: phone rule missing or reworded"));
            assert!(
                phone_at > zones_at,
                "{uri}: the phone rule must come after the zone rules"
            );
            // The compact links are hidden by default, before the phone rule
            // can show them.
            let hidden_at = body
                .find("nav.topnav-links { display: none; }")
                .unwrap_or_else(|| panic!("{uri}: compact nav not hidden by default"));
            assert!(
                hidden_at < phone_at,
                "{uri}: default hide must precede the phone rule"
            );
            assert!(body.contains("color-scheme: light;"), "{uri}");
            assert!(!body.contains("color-scheme: light dark"), "{uri}");
        }
    }

    /// The text of the first `<nav ...>` element that starts with `open`.
    fn nav_text<'a>(body: &'a str, open: &str) -> &'a str {
        let start = body.find(open).unwrap_or_else(|| panic!("no {open}"));
        let end = body[start..].find("</nav>").expect("nav close") + start;
        &body[start..end]
    }

    /// The side menu lists all seven destinations and marks exactly the page's
    /// own entry; two different pages mark different entries, so a menu that
    /// always marks the same one cannot pass. The compact top-bar copy has the
    /// same links and marks the same entry.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_side_menu_has_all_seven_links_and_marks_only_the_current_page() {
        let h = harness().await;
        let hrefs = [
            "href=\"/dashboard\"",
            "href=\"/inbox\"",
            "href=\"/documents\"",
            "href=\"/definitions?kind=correspondent\"",
            "href=\"/definitions?kind=tag\"",
            "href=\"/definitions?kind=document_type\"",
            "href=\"/\"",
        ];
        let mut current_of = Vec::new();
        for (uri, body) in shell_pages(&h).await {
            let side = nav_text(&body, "<nav class=\"main\"");
            for href in hrefs {
                assert!(side.contains(href), "{uri}: side menu lacks {href}");
            }
            assert_eq!(
                side.matches("aria-current=\"page\"").count(),
                if uri == "/definitions" { 0 } else { 1 },
                "{uri}: current entries in the side menu"
            );
            let compact = nav_text(&body, "<nav class=\"topnav-links\"");
            for href in hrefs {
                assert!(compact.contains(href), "{uri}: compact nav lacks {href}");
            }
            // The compact copy marks the same entry, so phone users keep it.
            assert_eq!(
                compact.matches("aria-current=\"page\"").count(),
                side.matches("aria-current=\"page\"").count(),
                "{uri}: current entries in the compact nav"
            );
            if let (Some(a), Some(b)) = (
                side.find("aria-current=\"page\""),
                compact.find("aria-current=\"page\""),
            ) {
                let href_before = |t: &str, i: usize| {
                    let h = t[..i].rfind("href=\"").expect("href before marker");
                    t[h..i].trim_end().to_owned()
                };
                assert_eq!(href_before(side, a), href_before(compact, b), "{uri}");
            }
            assert!(
                body.contains("class=\"quick-rail region-right_panel\""),
                "{uri}"
            );
            assert!(
                body.contains("aria-label=\"Hochladen\""),
                "{uri}: quick-menu upload link"
            );
            if let Some(i) = side.find("aria-current=\"page\"") {
                // The href of the link carrying the marker.
                let before = &side[..i];
                let h_at = before.rfind("href=\"").expect("href before marker");
                current_of.push((uri.clone(), before[h_at..].trim_end().to_owned()));
            }
        }
        let dashboard = current_of
            .iter()
            .find(|(u, _)| u == "/dashboard")
            .expect("dashboard");
        let documents = current_of
            .iter()
            .find(|(u, _)| u == "/documents")
            .expect("documents");
        assert_ne!(
            dashboard.1, documents.1,
            "different pages must mark different entries"
        );
    }

    /// Every `#rgb` / `#rrggbb` colour in `css`, lowercased. An id selector
    /// (`#customer`) and a numeric entity (`&#8212;`) are not colours.
    fn hex_colours(css: &str) -> Vec<String> {
        let b = css.as_bytes();
        let mut out = Vec::new();
        let mut i = 0;
        while i < b.len() {
            if b[i] == b'#' && (i == 0 || b[i - 1] != b'&') {
                let mut j = i + 1;
                while j < b.len() && b[j].is_ascii_hexdigit() {
                    j += 1;
                }
                let word_follows =
                    j < b.len() && (b[j].is_ascii_alphanumeric() || b[j] == b'_' || b[j] == b'-');
                // CSS hex colours have 3, 4, 6 or 8 digits.
                let digits = j - i - 1;
                if matches!(digits, 3 | 4 | 6 | 8) && !word_follows {
                    out.push(css[i..j].to_ascii_lowercase());
                }
                i = j;
            } else {
                i += 1;
            }
        }
        out
    }

    /// The only fixed colours allowed: statuses, not identity, and the white
    /// label on the fixed danger red (a brand colour there could match the red).
    const STATUS_COLOURS: [&str; 4] = ["#d97706", "#ef4444", "#f59e0b", "#fff"];

    /// The scanner finds colours and skips what only looks like one.
    #[test]
    fn the_colour_scanner_finds_colours_and_skips_selectors_and_entities() {
        assert_eq!(
            hex_colours("a{color:#123456;} #customer{} &#8212; b{c:#ABC} #file{} d{e:#d97706 1px}"),
            ["#123456", "#abc", "#d97706"]
        );
        assert!(hex_colours("a { color: var(--brand-fg); }").is_empty());
    }

    /// After the brand's `:root` line, the stylesheet of every page uses only
    /// brand tokens and the three status colours: no other fixed hex, no
    /// `rgb()`/`rgba()`, no system colours (the pages are light only).
    /// Disable: put `border: 1px solid #e5e7eb` into any page's style block.
    #[tokio::test(flavor = "multi_thread")]
    async fn rendered_stylesheets_use_only_brand_tokens_and_status_colours() {
        let h = harness().await;
        for (uri, body) in shell_pages(&h).await {
            let open = body.find("<style>").expect("style open");
            let close = body[open..].find("</style>").expect("style close") + open;
            let css = &body[open..close];
            let vars_at = css.find("--brand-font-family").expect("brand vars");
            let after_vars = &css[vars_at + css[vars_at..].find('\n').expect("vars line end")..];
            assert!(
                after_vars.len() > 1500,
                "{uri}: the page rules must follow the vars"
            );
            let colours = hex_colours(after_vars);
            // Can-fire: the scanner does see the status colour of `.error`.
            assert!(
                colours.contains(&"#ef4444".to_owned()),
                "{uri}: scanner saw nothing"
            );
            for c in &colours {
                assert!(
                    STATUS_COLOURS.contains(&c.as_str()),
                    "{uri}: fixed colour {c}"
                );
            }
            for banned in ["rgb(", "rgba(", "Canvas"] {
                assert!(!after_vars.contains(banned), "{uri}: {banned}");
            }
        }
    }

    /// The same check straight on the template sources, so a colour in a
    /// branch the rendered pages above do not take (an error state, an empty
    /// list) is caught too.
    #[test]
    fn template_sources_use_only_brand_tokens_and_status_colours() {
        for (name, src) in [
            ("base", include_str!("../templates/base.html")),
            ("index", include_str!("../templates/index.html")),
            ("dashboard", include_str!("../templates/dashboard.html")),
            ("documents", include_str!("../templates/documents.html")),
            ("document", include_str!("../templates/document.html")),
            ("definitions", include_str!("../templates/definitions.html")),
        ] {
            for c in hex_colours(src) {
                assert!(
                    STATUS_COLOURS.contains(&c.as_str()),
                    "{name}.html: fixed colour {c}"
                );
            }
            for banned in ["rgb(", "rgba(", "Canvas", "brand().accent", "on_accent()"] {
                assert!(!src.contains(banned), "{name}.html: {banned}");
            }
        }
    }

    /// The inbox lists exactly the documents not marked reviewed; marking one
    /// reviewed takes it off. Disable: drop the `reviewed` filter in
    /// `unreviewed_rows`.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_inbox_lists_exactly_the_unreviewed_documents() {
        let h = harness().await;
        let a = seed(&h, b"inbox-a").await;
        let b = seed(&h, b"inbox-b").await;
        let (_, _, body) = send(&h, get_req("/inbox")).await;
        assert!(body.contains(&a) && body.contains(&b), "both to review");
        assert!(body.contains("2 Dokumente"), "{body}");

        h.state
            .store
            .meta()
            .mark_reviewed(&a, 1)
            .await
            .expect("mark");
        let (_, _, body) = send(&h, get_req("/inbox")).await;
        assert!(!body.contains(&a), "a reviewed document leaves the inbox");
        assert!(body.contains(&b));
        assert!(body.contains("1 Dokument "), "{body}");
        // The document list still shows both.
        let (_, _, body) = send(&h, get_req("/documents")).await;
        assert!(body.contains(&a) && body.contains(&b));
    }

    /// "Mark reviewed, next" marks the document and opens the next one still to
    /// review, then the empty inbox. Without `next` the old behaviour holds;
    /// an unknown `next` is a 400 and marks nothing.
    #[tokio::test(flavor = "multi_thread")]
    async fn review_and_next_walks_the_inbox() {
        let h = harness().await;
        let a = seed(&h, b"next-a").await;
        let b = seed(&h, b"next-b").await;

        let (status, loc, _) = send(
            &h,
            post_form(
                &format!("/documents/{a}/review"),
                "reviewed=true&next=inbox",
            ),
        )
        .await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert_eq!(
            loc.as_deref(),
            Some(format!("/documents/{b}?from=inbox").as_str())
        );
        assert!(h.state.store.meta().is_reviewed(&a).await.expect("is"));

        let (_, loc, _) = send(
            &h,
            post_form(
                &format!("/documents/{b}/review"),
                "reviewed=true&next=inbox",
            ),
        )
        .await;
        assert_eq!(loc.as_deref(), Some("/inbox"));

        let (_, loc, _) = send(
            &h,
            post_form(&format!("/documents/{a}/review"), "reviewed=false"),
        )
        .await;
        assert_eq!(loc.as_deref(), Some(format!("/documents/{a}").as_str()));

        let (status, _, _) = send(
            &h,
            post_form(
                &format!("/documents/{a}/review"),
                "reviewed=true&next=elsewhere",
            ),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(
            !h.state.store.meta().is_reviewed(&a).await.expect("is"),
            "a refused request marks nothing"
        );

        // The button exists only when the page was opened from the inbox.
        let (_, _, from_inbox) = send(&h, get_req(&format!("/documents/{a}?from=inbox"))).await;
        let (_, _, plain) = send(&h, get_req(&format!("/documents/{a}"))).await;
        assert!(from_inbox.contains("Als geprüft markieren, weiter"));
        assert!(!plain.contains("Als geprüft markieren, weiter"));
    }

    /// The dashboard counts documents, documents to review and live definitions
    /// per kind.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_dashboard_counts_what_the_archive_holds() {
        let h = harness().await;
        let a = seed(&h, b"dash-a").await;
        seed(&h, b"dash-b").await;
        h.state
            .store
            .meta()
            .mark_reviewed(&a, 1)
            .await
            .expect("mark");
        let meta = h.state.store.meta();
        meta.create_definition(MetaKind::Tag, "Energie", 1)
            .await
            .expect("tag");
        let retired = meta
            .create_definition(MetaKind::Tag, "Alt", 1)
            .await
            .expect("tag")
            .definition_id;
        meta.retire_definition(MetaKind::Tag, retired)
            .await
            .expect("retire");

        let (status, _, body) = send(&h, get_req("/dashboard")).await;
        assert_eq!(status, StatusCode::OK);
        assert!(
            body.contains("<span class=\"n\">2</span><span class=\"l\">Dokumente</span>"),
            "{body}"
        );
        assert!(
            body.contains("<span class=\"n\">1</span><span class=\"l\">zu prüfen</span>"),
            "{body}"
        );
        assert!(
            body.contains("<span class=\"n\">1</span><span class=\"l\">Schlagwörter</span>"),
            "a retired tag is not counted: {body}"
        );
        assert!(
            !body.contains(&format!("/documents/{a}?from=inbox")),
            "a reviewed document is not in the inbox card"
        );
    }

    /// One kind per page: `?kind=` shows only that section, with document
    /// counts; an unknown kind is a 400; a form returns to the page it came
    /// from, and only a known kind reaches the redirect.
    #[tokio::test(flavor = "multi_thread")]
    async fn definitions_split_by_kind_and_forms_return_to_their_page() {
        let h = harness().await;
        let hash = seed(&h, b"kinds").await;
        let meta = h.state.store.meta();
        let tag = meta
            .create_definition(MetaKind::Tag, "Energie", 1)
            .await
            .expect("tag")
            .definition_id;
        meta.create_definition(MetaKind::Correspondent, "Stadtwerke", 1)
            .await
            .expect("corr");
        meta.assign(&hash, MetaKind::Tag, tag, Source::Manual, 1)
            .await
            .expect("assign");

        let (_, _, tags) = send(&h, get_req("/definitions?kind=tag")).await;
        assert!(
            tags.contains("Energie") && !tags.contains("Stadtwerke"),
            "{tags}"
        );
        assert!(tags.contains("1 Dokument<"), "{tags}");
        let (_, _, all) = send(&h, get_req("/definitions")).await;
        assert!(all.contains("Energie") && all.contains("Stadtwerke"));
        let (status, _, _) = send(&h, get_req("/definitions?kind=storage_path")).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);

        let (_, loc, _) = send(
            &h,
            post_form("/definitions/create", "kind=tag&name=Wasser&view=tag"),
        )
        .await;
        assert_eq!(loc.as_deref(), Some("/definitions?kind=tag"));
        let (_, loc, _) = send(&h, post_form("/definitions/create", "kind=tag&name=Gas")).await;
        assert_eq!(loc.as_deref(), Some("/definitions"));
        let (_, loc, _) = send(
            &h,
            post_form(
                "/definitions/create",
                "kind=tag&name=Luft&view=https%3A%2F%2Fevil.example",
            ),
        )
        .await;
        assert_eq!(
            loc.as_deref(),
            Some("/definitions"),
            "an unknown view never reaches the URL"
        );
    }

    /// Every inbox document is reachable: pages of `LIST_LIMIT`, clamped,
    /// with neighbours only where they exist.
    #[test]
    fn the_inbox_pager_reaches_every_page() {
        let p = Pager::for_total(0, None);
        assert_eq!((p.page, p.prev, p.next), (1, None, None));
        let p = Pager::for_total(LIST_LIMIT, Some(2));
        assert_eq!((p.page, p.prev, p.next), (1, None, None), "one full page");
        let p = Pager::for_total(LIST_LIMIT + 1, None);
        assert_eq!((p.page, p.prev, p.next), (1, None, Some(2)));
        let p = Pager::for_total(LIST_LIMIT + 1, Some(2));
        assert_eq!((p.page, p.prev, p.next), (2, Some(1), None));
        let p = Pager::for_total(3 * LIST_LIMIT, Some(0));
        assert_eq!(p.page, 1, "page 0 clamps to 1");
        let p = Pager::for_total(3 * LIST_LIMIT, Some(99));
        assert_eq!(
            (p.page, p.prev, p.next),
            (3, Some(2), None),
            "past the end clamps"
        );
    }

    // ---- document list: filters, sort, pages, preview pane ---------------------

    fn list_row(
        hash: &str,
        filename: Option<&str>,
        ingested_at_unix_ms: i64,
        page_count: u16,
        mean_confidence: u32,
    ) -> DocumentRow {
        DocumentRow {
            content_sha256_hex: hash.to_string(),
            document_guid: [0; 16],
            filename: filename.map(str::to_string),
            mime: "image/png".to_string(),
            source: "ocr".to_string(),
            page_count,
            mean_confidence,
            low_confidence: false,
            doc_ir_json: String::new(),
            ingested_at_unix_ms,
            spo_json: None,
            recalled_json: None,
            reader_version: None,
        }
    }

    fn held(hash: &str, kind: MetaKind, definition_id: u32) -> AssignmentRow {
        AssignmentRow {
            content_sha256_hex: hash.to_string(),
            kind,
            definition_id,
            source: Source::Manual,
            assigned_at_unix_ms: 1,
        }
    }

    fn hashes(rows: &[DocumentRow]) -> Vec<&str> {
        rows.iter().map(|r| r.content_sha256_hex.as_str()).collect()
    }

    fn query_of(pairs: &[(&str, &str)]) -> DocumentsQuery {
        let mut q = DocumentsQuery::default();
        for (k, v) in pairs {
            let v = Some((*v).to_string());
            match *k {
                "correspondent" => q.correspondent = v,
                "document_type" => q.document_type = v,
                "tags" => q.tags = v,
                "tag_add" => q.tag_add = v,
                "added_from" => q.added_from = v,
                "added_to" => q.added_to = v,
                "outdated" => q.outdated = v,
                "sort" => q.sort = v,
                other => panic!("unknown key {other}"),
            }
        }
        q
    }

    /// Four documents, newest first a, b, c, d, filed so that each filter
    /// alone keeps some and the combinations keep fewer.
    fn filed_four() -> (Vec<DocumentRow>, Vec<AssignmentRow>) {
        let rows = vec![
            list_row("a", Some("a.png"), 4, 1, 90),
            list_row("b", Some("b.png"), 3, 1, 90),
            list_row("c", Some("c.png"), 2, 1, 90),
            list_row("d", Some("d.png"), 1, 1, 90),
        ];
        let assignments = vec![
            held("a", MetaKind::Correspondent, 1),
            held("a", MetaKind::Tag, 5),
            held("a", MetaKind::Tag, 6),
            held("a", MetaKind::DocumentType, 9),
            held("b", MetaKind::Correspondent, 1),
            held("b", MetaKind::Tag, 5),
            held("c", MetaKind::Correspondent, 2),
            held("c", MetaKind::Tag, 5),
            held("c", MetaKind::Tag, 6),
        ];
        (rows, assignments)
    }

    /// Every filter that is set must match, so combining filters narrows the
    /// list. CAN FIRE: each filter alone drops something. Disable: make `tags`
    /// match ANY listed tag, or ignore the kind in the assignment lookup.
    #[test]
    fn combined_filters_narrow_the_list() {
        let (rows, assignments) = filed_four();
        let pick = |f: ListFilter| {
            let kept = select_documents(rows.clone(), &assignments, &f);
            kept.iter()
                .map(|r| r.content_sha256_hex.clone())
                .collect::<Vec<_>>()
        };
        let corr = |id| ListFilter {
            correspondent: Some(id),
            ..ListFilter::default()
        };
        let tags = |ids: &[u32]| ListFilter {
            tags: ids.to_vec(),
            ..ListFilter::default()
        };
        assert_eq!(pick(ListFilter::default()), ["a", "b", "c", "d"]);
        assert_eq!(pick(corr(1)), ["a", "b"]);
        assert_eq!(pick(tags(&[5])), ["a", "b", "c"]);
        assert_eq!(
            pick(tags(&[5, 6])),
            ["a", "c"],
            "a document needs every tag"
        );
        assert_eq!(
            pick(ListFilter {
                correspondent: Some(1),
                tags: vec![5, 6],
                ..ListFilter::default()
            }),
            ["a"],
            "correspondent AND tags is narrower than either"
        );
        assert_eq!(
            pick(ListFilter {
                document_type: Some(9),
                ..ListFilter::default()
            }),
            ["a"]
        );
        // Id 9 is a document type, not a correspondent: the kind counts.
        assert!(pick(corr(9)).is_empty());
        assert!(
            pick(tags(&[7])).is_empty(),
            "a tag nobody holds keeps nothing"
        );
    }

    /// Both date bounds are inclusive: the whole of each named day counts.
    /// Disable: make the upper bound `<` the start of `added_to`'s day.
    #[test]
    fn the_date_range_is_inclusive_at_both_ends() {
        let day = 1_705_276_800_000_i64; // 2024-01-15 00:00:00 UTC
        assert_eq!(day_start_ms("2024-01-15"), Some(day));
        let last = day + 86_400_000 - 1;
        let rows = vec![
            list_row("before", None, day - 1, 1, 1),
            list_row("first", None, day, 1, 1),
            list_row("mid", None, day + 43_200_000, 1, 1),
            list_row("last", None, last, 1, 1),
            list_row("after", None, last + 1, 1, 1),
        ];
        let range = |from: Option<&str>, to: Option<&str>| {
            let f = ListFilter {
                added_from: from.map(str::to_string),
                added_to: to.map(str::to_string),
                ..ListFilter::default()
            };
            let mut kept = hashes(&filter_documents(rows.clone(), &[], &f))
                .into_iter()
                .map(str::to_string)
                .collect::<Vec<_>>();
            kept.sort();
            kept
        };
        assert_eq!(
            range(Some("2024-01-15"), Some("2024-01-15")),
            ["first", "last", "mid"]
        );
        assert_eq!(
            range(Some("2024-01-15"), None),
            ["after", "first", "last", "mid"]
        );
        assert_eq!(
            range(None, Some("2024-01-15")),
            ["before", "first", "last", "mid"]
        );
        assert_eq!(range(None, None).len(), 5);
        assert!(
            range(Some("2024-01-16"), Some("2024-01-15")).is_empty(),
            "a reversed range keeps nothing"
        );
    }

    /// Dates are `YYYY-MM-DD` and must exist on the calendar.
    #[test]
    fn dates_that_do_not_exist_are_not_dates() {
        assert_eq!(day_start_ms("1970-01-01"), Some(0));
        assert!(day_start_ms("2024-02-29").is_some(), "2024 is a leap year");
        for bad in [
            "2023-02-29",
            "2024-02-30",
            "2024-13-01",
            "2024-00-10",
            "2024-04-31",
            "24-01-15",
            "2024-1-5",
            "2024-01-15-01",
            "2024/01/15",
            "",
            "today",
        ] {
            assert_eq!(day_start_ms(bad), None, "{bad:?}");
        }
    }

    /// Each order, on rows that tell the orders apart. Disable: reverse any one
    /// comparison in `sort_documents`.
    #[test]
    fn every_sort_order_orders_as_named() {
        let rows = vec![
            list_row("h1", Some("beta.png"), 20, 3, 70),
            list_row("h2", Some("Alpha.png"), 30, 9, 95),
            list_row("h3", None, 10, 1, 40),
            list_row("h4", Some("gamma.png"), 40, 5, 85),
        ];
        let order = |o: SortOrder| {
            let mut r = rows.clone();
            sort_documents(&mut r, o);
            r.iter()
                .map(|r| r.content_sha256_hex.clone())
                .collect::<Vec<_>>()
        };
        assert_eq!(order(SortOrder::AddedDesc), ["h4", "h2", "h1", "h3"]);
        assert_eq!(order(SortOrder::AddedAsc), ["h3", "h1", "h2", "h4"]);
        // "Alpha" before "beta": the comparison ignores case; no filename last.
        assert_eq!(order(SortOrder::TitleAsc), ["h2", "h1", "h4", "h3"]);
        assert_eq!(
            order(SortOrder::TitleDesc),
            ["h4", "h1", "h2", "h3"],
            "no filename stays last when the order is reversed"
        );
        assert_eq!(order(SortOrder::PagesDesc), ["h2", "h4", "h1", "h3"]);
        assert_eq!(order(SortOrder::ConfidenceAsc), ["h3", "h1", "h4", "h2"]);
        // Equal keys fall back to the hash, whatever the input order.
        let tied = vec![
            list_row("z", Some("same"), 5, 2, 50),
            list_row("m", Some("same"), 5, 2, 50),
            list_row("a", Some("same"), 5, 2, 50),
        ];
        for o in [
            SortOrder::AddedDesc,
            SortOrder::AddedAsc,
            SortOrder::TitleAsc,
            SortOrder::TitleDesc,
            SortOrder::PagesDesc,
            SortOrder::ConfidenceAsc,
        ] {
            let mut r = tied.clone();
            sort_documents(&mut r, o);
            assert_eq!(hashes(&r), ["a", "m", "z"], "{o:?}");
        }
    }

    /// An unknown (or empty) sort is the default, newest first, and says so by
    /// leaving `sort` unset. Each name round-trips.
    #[test]
    fn an_unknown_sort_is_added_desc() {
        for o in [
            SortOrder::AddedDesc,
            SortOrder::AddedAsc,
            SortOrder::TitleAsc,
            SortOrder::TitleDesc,
            SortOrder::PagesDesc,
            SortOrder::ConfidenceAsc,
        ] {
            assert_eq!(SortOrder::parse(o.as_str()), Some(o));
        }
        for bad in ["bogus", "", "ADDED_ASC", "added asc"] {
            let (f, _) = ListFilter::from_query(&query_of(&[("sort", bad)]));
            assert_eq!(f.sort, None, "{bad:?}");
            let rows = vec![
                list_row("old", None, 1, 1, 1),
                list_row("new", None, 2, 1, 1),
            ];
            assert_eq!(
                hashes(&select_documents(rows, &[], &f)),
                ["new", "old"],
                "{bad:?}"
            );
        }
        let (f, _) = ListFilter::from_query(&query_of(&[("sort", "added_asc")]));
        assert_eq!(f.sort, Some(SortOrder::AddedAsc));
        // Values are trimmed like every other field of the query.
        let (f, _) = ListFilter::from_query(&query_of(&[("sort", " added_asc ")]));
        assert_eq!(f.sort, Some(SortOrder::AddedAsc));
    }

    /// A form sends an empty string for a select left on "any"; that is no
    /// filter, not an error. Tags arrive as one comma list plus the tag the
    /// form adds. A date that does not parse is reported and not applied.
    #[test]
    fn the_query_is_read_leniently() {
        let (f, problems) = ListFilter::from_query(&query_of(&[
            ("correspondent", ""),
            ("document_type", "  "),
            ("tags", ""),
            ("tag_add", ""),
            ("added_from", ""),
            ("added_to", ""),
            ("sort", ""),
        ]));
        assert_eq!(f, ListFilter::default());
        assert!(problems.is_empty());
        assert!(!f.is_active());

        let (f, problems) = ListFilter::from_query(&query_of(&[
            ("correspondent", "3"),
            ("tags", "7, x,3,,7,-1"),
            ("tag_add", "5"),
        ]));
        assert_eq!(f.correspondent, Some(3));
        assert_eq!(f.tags, [3, 5, 7], "sorted, no duplicates, junk dropped");
        assert!(problems.is_empty());
        assert!(f.is_active());

        let (f, problems) = ListFilter::from_query(&query_of(&[
            ("added_from", "2024-02-30"),
            ("added_to", "2024-03-01"),
        ]));
        assert_eq!(f.added_from, None);
        assert_eq!(f.added_to.as_deref(), Some("2024-03-01"));
        assert_eq!(problems.len(), 1);
        assert!(problems[0].contains("2024-02-30"), "{problems:?}");
    }

    /// Search text and values are percent-encoded; the page and the preview are
    /// not part of the filter's own query.
    #[test]
    fn the_filter_query_encodes_and_keeps_every_filter() {
        let f = ListFilter {
            correspondent: Some(1),
            document_type: Some(2),
            tags: vec![3, 4],
            added_from: Some("2024-01-01".to_string()),
            added_to: Some("2024-02-01".to_string()),
            outdated: true,
            sort: Some(SortOrder::TitleAsc),
        };
        assert_eq!(
            filter_query("a b&c=ä", &f),
            "q=a%20b%26c%3D%C3%A4&correspondent=1&document_type=2&tags=3,4\
             &added_from=2024-01-01&added_to=2024-02-01&outdated=1&sort=title_asc"
        );
        assert_eq!(filter_query("", &ListFilter::default()), "");
        assert_eq!(documents_href("", &ListFilter::default()), "/documents");
        assert_eq!(documents_page_base(""), "/documents?");
        assert_eq!(documents_page_base("tags=3"), "/documents?tags=3&");
    }

    /// The inbox's links keep the shape the template used to hardcode, and the
    /// document list's pager links where its base says.
    #[test]
    fn pager_links_follow_their_base() {
        let p = Pager::for_total(LIST_LIMIT + 1, None);
        assert_eq!(p.href_prev, None);
        assert_eq!(p.href_next.as_deref(), Some("/inbox?page=2"));
        let p = Pager::for_total(LIST_LIMIT + 1, Some(2));
        assert_eq!(p.href_prev.as_deref(), Some("/inbox?page=1"));
        assert_eq!(p.href_next, None);
        let p = Pager::sized(2 * PAGE_SIZE + 1, Some(2), PAGE_SIZE, "/documents?tags=3&");
        assert_eq!(p.href_prev.as_deref(), Some("/documents?tags=3&page=1"));
        assert_eq!(p.href_next.as_deref(), Some("/documents?tags=3&page=3"));
    }

    /// The sort select's default is the automatic order (empty value), so a
    /// first search submitted from the list keeps relevance order instead of
    /// sending `added_desc`. Disable: select `added_desc` while browsing.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_default_sort_is_sent_empty() {
        let h = harness().await;
        seed(&h, b"sort-default").await;
        let (_, _, browse) = send(&h, get_req("/documents")).await;
        assert!(
            browse.contains("<option value=\"\" selected>Neueste zuerst</option>"),
            "{browse}"
        );
        assert!(
            !browse.contains("value=\"added_desc\" selected"),
            "{browse}"
        );
        let (_, _, search) = send(&h, get_req("/documents?q=sort")).await;
        assert!(
            search.contains("<option value=\"\" selected>Beste Treffer</option>"),
            "{search}"
        );
        let (_, _, chosen) = send(&h, get_req("/documents?sort=added_desc")).await;
        assert!(chosen.contains("value=\"added_desc\" selected"), "{chosen}");
    }

    /// A correspondent filter lists only the documents filed under it. CAN FIRE
    /// and can stay silent: unfiltered, both are listed. Disable: skip
    /// `filter_documents` in the no-search branch of `documents`.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_list_filters_by_correspondent() {
        let h = harness().await;
        let a = seed(&h, b"filter-a").await;
        let b = seed(&h, b"filter-b").await;
        let meta = h.state.store.meta();
        let stadtwerke = meta
            .create_definition(MetaKind::Correspondent, "Stadtwerke", 1)
            .await
            .expect("create")
            .definition_id;
        meta.assign(&a, MetaKind::Correspondent, stadtwerke, Source::Manual, 1)
            .await
            .expect("assign");

        let (status, _, body) = send(&h, get_req("/documents")).await;
        assert_eq!(status, StatusCode::OK);
        assert!(body.contains(&a) && body.contains(&b), "unfiltered: both");
        assert!(body.contains("2 Dokumente"), "{body}");

        let (_, _, body) = send(
            &h,
            get_req(&format!("/documents?correspondent={stadtwerke}")),
        )
        .await;
        assert!(body.contains(&a));
        assert!(!body.contains(&b), "the other document is filtered out");
        assert!(
            body.contains("1 Dokument</p>"),
            "the count is the match count"
        );
        // The select keeps the choice; the option is there and selected.
        assert!(
            body.contains(&format!(
                "<option value=\"{stadtwerke}\" selected>Stadtwerke"
            )),
            "{body}"
        );

        // A form sends empty strings for the selects left on "any".
        let (status, _, body) = send(
            &h,
            get_req("/documents?q=&correspondent=&document_type=&tags=&tag_add=&added_from=&added_to=&sort=added_desc"),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(body.contains(&a) && body.contains(&b));

        // Nothing matches: say so rather than "No documents yet".
        let (_, _, body) = send(&h, get_req("/documents?correspondent=999")).await;
        assert!(body.contains("Keine Dokumente passen zu diesen Filtern"));
        assert!(!body.contains("Noch keine Dokumente"));
    }

    /// Tags combine with AND, the form's `tag_add` joins the list, and an
    /// active tag has a chip whose link drops just that tag.
    /// Disable: match any listed tag instead of all.
    #[tokio::test(flavor = "multi_thread")]
    async fn tags_in_the_list_filter_combine_with_and() {
        let h = harness().await;
        let both = seed(&h, b"tags-both").await;
        let one = seed(&h, b"tags-one").await;
        let meta = h.state.store.meta();
        let energie = meta
            .create_definition(MetaKind::Tag, "Energie", 1)
            .await
            .expect("tag")
            .definition_id;
        let steuer = meta
            .create_definition(MetaKind::Tag, "Steuer", 1)
            .await
            .expect("tag")
            .definition_id;
        for (hash, tag) in [(&both, energie), (&both, steuer), (&one, energie)] {
            meta.assign(hash, MetaKind::Tag, tag, Source::Manual, 1)
                .await
                .expect("assign");
        }

        let (_, _, body) = send(&h, get_req(&format!("/documents?tags={energie}"))).await;
        assert!(body.contains(&both) && body.contains(&one), "one tag: both");
        for uri in [
            format!("/documents?tags={energie},{steuer}"),
            format!("/documents?tags={energie}&tag_add={steuer}"),
        ] {
            let (_, _, body) = send(&h, get_req(&uri)).await;
            assert!(body.contains(&both), "{uri}");
            assert!(!body.contains(&one), "{uri}: needs every tag");
            assert!(body.contains("1 Dokument</p>"), "{uri}");
        }

        // Both active tags have a chip; removing one keeps the other.
        let (_, _, body) = send(&h, get_req(&format!("/documents?tags={energie},{steuer}"))).await;
        assert!(
            body.contains(&format!("href=\"/documents?tags={steuer}\"")),
            "the chip of {energie} keeps {steuer}: {body}"
        );
        assert!(body.contains(&format!("href=\"/documents?tags={energie}\"")));
        // An active tag is no longer offered for adding; an inactive one is.
        assert!(!body.contains(&format!("<option value=\"{energie}\">Energie")));
        let (_, _, body) = send(&h, get_req(&format!("/documents?tags={steuer}"))).await;
        assert!(body.contains(&format!("<option value=\"{energie}\">Energie")));
        assert!(!body.contains(&format!("<option value=\"{steuer}\">Steuer")));
    }

    /// Every page link keeps every filter, the sort order and the search text;
    /// the list is cut into pages, none dropped.
    /// Disable: build the pager base from `/documents?` alone.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_document_pager_keeps_the_filters() {
        let h = harness().await;
        for i in 0..=PAGE_SIZE {
            seed(&h, format!("paged {i}").as_bytes()).await;
        }
        let list = "<li class=\"doc\">";
        let (_, _, first) = send(
            &h,
            get_req("/documents?added_from=1970-01-01&sort=title_asc"),
        )
        .await;
        assert_eq!(first.matches(list).count(), PAGE_SIZE);
        assert!(first.contains(&format!("{} Dokumente", PAGE_SIZE + 1)));
        assert!(
            first.contains(
                "href=\"/documents?added_from=1970-01-01&amp;sort=title_asc&amp;page=2\""
            ),
            "{first}"
        );
        assert!(!first.contains("rel=\"prev\""));

        let (_, _, second) = send(
            &h,
            get_req("/documents?added_from=1970-01-01&sort=title_asc&page=2"),
        )
        .await;
        assert_eq!(second.matches(list).count(), 1, "the 51st document");
        assert!(
            second.contains(
                "href=\"/documents?added_from=1970-01-01&amp;sort=title_asc&amp;page=1\""
            ),
            "{second}"
        );
        assert!(!second.contains("rel=\"next\""));

        // The two pages together are every document, once each.
        let ids = |body: &str| -> HashSet<String> {
            body.split("href=\"/documents/")
                .skip(1)
                .filter(|s| s.len() >= 64 && s[..64].bytes().all(|b| b.is_ascii_hexdigit()))
                .map(|s| s[..64].to_string())
                .collect()
        };
        let all: HashSet<String> = ids(&first).union(&ids(&second)).cloned().collect();
        assert_eq!(all.len(), PAGE_SIZE + 1);

        // A page past the end is the last page.
        let (_, _, past) = send(&h, get_req("/documents?page=99")).await;
        assert_eq!(past.matches(list).count(), 1);
    }

    /// The inbox keeps `/inbox?page=N` links and its single-column layout.
    /// Disable: build the inbox pager with a `/documents?` base.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_inbox_pager_links_are_unchanged() {
        let h = harness().await;
        for i in 0..=LIST_LIMIT {
            seed(&h, format!("inbox page {i}").as_bytes()).await;
        }
        let (_, _, first) = send(&h, get_req("/inbox")).await;
        assert!(first.contains("href=\"/inbox?page=2\""), "{first}");
        assert!(!first.contains("rel=\"prev\""));
        let (_, _, second) = send(&h, get_req("/inbox?page=2")).await;
        assert!(second.contains("href=\"/inbox?page=1\""), "{second}");
        for body in [&first, &second] {
            assert!(
                !body.contains("class=\"a2-duo doc-duo\""),
                "the inbox is not a dual page"
            );
            assert!(!body.contains("class=\"pane pane-preview\""));
            assert!(!body.contains("name=\"correspondent\""), "no filter bar");
        }
    }

    /// The document list is a dual page: list left, preview right. The pane
    /// shows the chosen document's preview and the links to it, and shows
    /// nothing for a hash the list does not contain.
    /// Disable: skip the `selected.iter().find` check on `preview`.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_preview_pane_shows_only_a_listed_document() {
        let h = harness().await;
        let a = seed(&h, b"duo-a").await;
        let b = seed(&h, b"duo-b").await;
        // Both keep their original, so the pane can show a preview image.
        for name in [&b"duo-a"[..], &b"duo-b"[..]] {
            h.state
                .blobs
                .put(&ContentSha256::of(name), name)
                .expect("original");
        }
        let stadtwerke = h
            .state
            .store
            .meta()
            .create_definition(MetaKind::Correspondent, "Stadtwerke", 1)
            .await
            .expect("create")
            .definition_id;
        h.state
            .store
            .meta()
            .assign(&a, MetaKind::Correspondent, stadtwerke, Source::Manual, 1)
            .await
            .expect("assign");
        let img = |hash: &str| format!("<img class=\"preview\" src=\"/documents/{hash}/preview\"");

        let (_, _, body) = send(&h, get_req(&format!("/documents?preview={a}"))).await;
        let duo = body.find("class=\"a2-duo doc-duo\"").expect("two panes");
        let list = body.find("class=\"pane pane-list\"").expect("list pane");
        let pane = body
            .find("class=\"pane pane-preview\"")
            .expect("preview pane");
        let shown = body.find(&img(&a)).expect("the chosen preview");
        assert!(duo < list && list < pane && pane < shown, "{body}");
        assert!(!body.contains(&img(&b)), "only the chosen document");
        assert!(body.contains(&format!("href=\"/documents/{a}/archive.pdf\"")));
        assert!(!body.contains("Wählen Sie ein Dokument für die Vorschau"));
        // Each list entry links to its own preview, keeping page and filters.
        assert!(body.contains(&format!("href=\"/documents?page=1&amp;preview={b}\"")));

        // No choice: the note, and no image.
        let (_, _, body) = send(&h, get_req("/documents")).await;
        assert!(body.contains("Wählen Sie ein Dokument für die Vorschau"));
        assert!(!body.contains("<img class=\"preview\""));

        // A well-formed hash that is not in the archive opens nothing.
        let unknown = format!("{:?}", ContentSha256::of(b"never stored"));
        let (_, _, body) = send(&h, get_req(&format!("/documents?preview={unknown}"))).await;
        assert!(!body.contains("<img class=\"preview\""));
        assert!(!body.contains(&unknown), "the hash is not echoed");

        // A document the filters leave out opens nothing either, and the
        // entries' preview links keep the filter.
        let (_, _, body) = send(
            &h,
            get_req(&format!(
                "/documents?correspondent={stadtwerke}&preview={b}"
            )),
        )
        .await;
        assert!(!body.contains(&b));
        assert!(!body.contains("<img class=\"preview\""));
        assert!(body.contains(&format!(
            "href=\"/documents?correspondent={stadtwerke}&amp;page=1&amp;preview={a}\""
        )));
    }

    /// A listed document without a kept original gets a note in the preview
    /// pane, not a broken image or a dead archive-PDF link, and keeps its link
    /// to the document page. Disable: drop the `has_original` branch.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_preview_pane_says_when_no_original_is_kept() {
        let h = harness().await;
        let hash = seed(&h, b"no original").await;
        let (_, _, body) = send(&h, get_req(&format!("/documents?preview={hash}"))).await;
        assert!(!body.contains("<img class=\"preview\""), "{body}");
        assert!(!body.contains(&format!("/documents/{hash}/archive.pdf")));
        // The page link keeps the (here empty) list, so previous / next
        // follow it.
        assert!(body.contains(&format!("<a href=\"/documents/{hash}?list=\">")));
        assert!(
            body.contains("Laden Sie dieselbe Datei erneut hoch"),
            "{body}"
        );
    }

    /// Another customer's document opens no preview for a scoped caller, even
    /// by its hash; an unrestricted caller still gets it.
    /// Disable: look the preview hash up in the unscoped rows.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_foreign_hash_opens_no_preview() {
        let h = harness_with(Some(POLICY)).await;
        let (k01, k02, _) = three_customers(&h).await;
        h.state
            .blobs
            .put(&ContentSha256::of(b"k02 document"), b"k02 document")
            .expect("original");
        let (_, _, body) = send(
            &h,
            as_role(
                get_req(&format!("/documents?preview={k02}")),
                "paperless.k01",
            ),
        )
        .await;
        assert!(body.contains(&k01), "own document listed");
        assert!(!body.contains(&k02), "the foreign hash appears nowhere");
        assert!(!body.contains("<img class=\"preview\""));

        let (_, _, body) = send(
            &h,
            as_role(
                get_req(&format!("/documents?preview={k02}")),
                "paperless.admin",
            ),
        )
        .await;
        assert!(body.contains(&format!(
            "<img class=\"preview\" src=\"/documents/{k02}/preview\""
        )));
    }

    /// A form on a page opened from the inbox returns to it with the inbox
    /// origin; the same form from the document list returns without it.
    #[tokio::test(flavor = "multi_thread")]
    async fn document_forms_keep_the_inbox_origin() {
        let h = harness().await;
        let hash = seed(&h, b"origin").await;
        let tag = h
            .state
            .store
            .meta()
            .create_definition(MetaKind::Tag, "Energie", 1)
            .await
            .expect("tag")
            .definition_id;
        let inbox_loc = format!("/documents/{hash}?from=inbox");
        let plain_loc = format!("/documents/{hash}");
        for (action, body) in [
            ("assign", format!("kind=tag&definition_id={tag}")),
            ("unassign", format!("kind=tag&definition_id={tag}")),
            ("accept", format!("kind=tag&definition_id={tag}")),
            ("review", "reviewed=false".to_string()),
        ] {
            let uri = format!("/documents/{hash}/{action}");
            let (_, loc, _) = send(&h, post_form(&uri, &format!("{body}&from=inbox"))).await;
            assert_eq!(loc.as_deref(), Some(inbox_loc.as_str()), "{action}");
            let (_, loc, _) = send(&h, post_form(&uri, &body)).await;
            assert_eq!(loc.as_deref(), Some(plain_loc.as_str()), "{action}");
            let (_, loc, _) = send(
                &h,
                post_form(&uri, &format!("{body}&from=https%3A%2F%2Fevil.example")),
            )
            .await;
            assert_eq!(
                loc.as_deref(),
                Some(plain_loc.as_str()),
                "{action}: unknown origin ignored"
            );
        }
        // The page opened from the inbox puts the origin into every form.
        let (_, _, page) = send(&h, get_req(&inbox_loc)).await;
        assert!(page.contains("name=\"from\" value=\"inbox\""));
        let (_, _, plain) = send(&h, get_req(&plain_loc)).await;
        assert!(!plain.contains("name=\"from\" value=\"inbox\""));
    }

    // ---- customer separation ------------------------------------------------

    const POLICY: &str = r#"{"version": 1, "grants": [
        {"org": "o1", "role_key": "paperless.k01", "customers": ["K01"]},
        {"org": "o1", "role_key": "paperless.admin", "customers": "*"}
    ]}"#;

    /// `req` as sent by a caller the gate admitted with one role.
    fn as_role(mut req: Request<Body>, role: &str) -> Request<Body> {
        req.extensions_mut().insert(Caller {
            subject: "oidc:t".to_string(),
            grants: vec![("o1".to_string(), role.to_string())],
        });
        req
    }

    /// Three documents: one under K01, one under K02, one unfiled.
    async fn three_customers(h: &Harness) -> (String, String, String) {
        let k01 = seed(h, b"k01 document").await;
        let k02 = seed(h, b"k02 document").await;
        let none = seed(h, b"unfiled document").await;
        let meta = h.state.store.meta();
        meta.set_customer(&k01, Some("K01"), 1).await.expect("k01");
        meta.set_customer(&k02, Some("K02"), 1).await.expect("k02");
        (k01, k02, none)
    }

    /// The list, inbox and dashboard show a scoped caller its own documents
    /// only; a caller with `*` sees all three.
    /// Disable: return `rows` unfiltered from `filter_visible`.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_scoped_caller_lists_only_its_customers_documents() {
        let h = harness_with(Some(POLICY)).await;
        let (k01, k02, none) = three_customers(&h).await;
        for uri in ["/documents", "/inbox"] {
            let (_, _, body) = send(&h, as_role(get_req(uri), "paperless.k01")).await;
            assert!(body.contains(&k01), "{uri}: own document listed");
            assert!(
                !body.contains(&k02),
                "{uri}: another customer's document leaked"
            );
            assert!(!body.contains(&none), "{uri}: an unfiled document leaked");
            let (_, _, body) = send(&h, as_role(get_req(uri), "paperless.admin")).await;
            for hash in [&k01, &k02, &none] {
                assert!(
                    body.contains(hash.as_str()),
                    "{uri}: admin sees every document"
                );
            }
        }
        let (_, _, body) = send(&h, as_role(get_req("/dashboard"), "paperless.k01")).await;
        assert!(!body.contains(&k02) && !body.contains(&none));
    }

    /// Every per-document route answers a document outside the caller's scope
    /// exactly as a hash the archive does not hold: 404, and nothing changes.
    /// Disable: make `require_visible` skip the customer check.
    #[tokio::test(flavor = "multi_thread")]
    async fn another_customers_document_is_not_found_on_every_route() {
        let h = harness_with(Some(POLICY)).await;
        let (k01, k02, _) = three_customers(&h).await;
        h.state
            .store
            .meta()
            .create_definition(MetaKind::Tag, "t", 1)
            .await
            .expect("tag");
        let requests = |hash: &str| {
            vec![
                get_req(&format!("/documents/{hash}")),
                get_req(&format!("/documents/{hash}/original")),
                post_form(
                    &format!("/documents/{hash}/assign"),
                    "kind=tag&definition_id=0",
                ),
                post_form(&format!("/documents/{hash}/review"), "reviewed=true"),
                post_form(&format!("/documents/{hash}/customer"), "customer=K01"),
                post_form(&format!("/documents/{hash}/delete"), ""),
            ]
        };
        for req in requests(&k02) {
            let what = req.uri().to_string();
            let (status, _, _) = send(&h, as_role(req, "paperless.k01")).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{what}");
        }
        let meta = h.state.store.meta();
        assert!(
            h.state.store.get(&k02).await.expect("get").is_some(),
            "not deleted"
        );
        assert!(
            !h.state.store.meta().is_trashed(&k02).await.expect("t"),
            "not trashed"
        );
        assert!(
            meta.assignments_for(&k02).await.expect("a").is_empty(),
            "not assigned"
        );
        assert!(!meta.is_reviewed(&k02).await.expect("r"), "not reviewed");
        assert_eq!(
            meta.customer_of(&k02).await.expect("c").as_deref(),
            Some("K02"),
            "not moved"
        );
        // The same routes work on the caller's own document.
        let (status, _, _) = send(
            &h,
            as_role(get_req(&format!("/documents/{k01}")), "paperless.k01"),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
    }

    /// A caller no grant matches, and a request the gate attached no caller
    /// to, see nothing once a policy is set: the check fails closed.
    /// Disable: return `Scope::All` for `(Some(_), None)` in `scope_of`.
    #[tokio::test(flavor = "multi_thread")]
    async fn without_a_matching_grant_nothing_is_visible() {
        let h = harness_with(Some(POLICY)).await;
        let (k01, _, none) = three_customers(&h).await;
        for req in [
            as_role(get_req("/documents"), "paperless.other"),
            get_req("/documents"),
        ] {
            let (_, _, body) = send(&h, req).await;
            assert!(!body.contains(&k01) && !body.contains(&none));
        }
        let (status, _, _) = send(&h, get_req(&format!("/documents/{none}"))).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }

    /// Without a policy the archive keeps its earlier behaviour.
    #[tokio::test(flavor = "multi_thread")]
    async fn without_a_policy_every_caller_sees_every_document() {
        let h = harness().await;
        let (k01, k02, none) = three_customers(&h).await;
        let (_, _, body) = send(&h, get_req("/documents")).await;
        for hash in [&k01, &k02, &none] {
            assert!(body.contains(hash.as_str()));
        }
    }

    /// A scoped caller may move its document only between its own customers
    /// and may not unfile it; a caller with `*` may do both.
    /// Disable: skip `may_file_under` in `document_customer`.
    #[tokio::test(flavor = "multi_thread")]
    async fn filing_is_limited_to_the_callers_own_customers() {
        let h = harness_with(Some(POLICY)).await;
        let (k01, _, _) = three_customers(&h).await;
        let uri = format!("/documents/{k01}/customer");
        for body in ["customer=K02", "customer="] {
            let (status, _, _) = send(&h, as_role(post_form(&uri, body), "paperless.k01")).await;
            assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
        }
        let meta = h.state.store.meta();
        assert_eq!(
            meta.customer_of(&k01).await.expect("c").as_deref(),
            Some("K01")
        );
        let (status, _, _) = send(
            &h,
            as_role(post_form(&uri, "customer=K%2002"), "paperless.admin"),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::FORBIDDEN,
            "an invalid code is refused for anyone"
        );
        let (status, _, _) = send(
            &h,
            as_role(post_form(&uri, "customer=K02"), "paperless.admin"),
        )
        .await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert_eq!(
            meta.customer_of(&k01).await.expect("c").as_deref(),
            Some("K02")
        );
        let (status, _, _) =
            send(&h, as_role(post_form(&uri, "customer="), "paperless.admin")).await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert_eq!(meta.customer_of(&k01).await.expect("c"), None);
    }

    /// Sends an upload and, when it became a task, waits for the task to end
    /// and returns what its page answers: a redirect to the document, or the
    /// failure page. A refusal before the task (no redirect) is returned as is.
    async fn send_upload(
        h: &Harness,
        role: Option<&str>,
        req: Request<Body>,
    ) -> (StatusCode, Option<String>, String) {
        let req = match role {
            Some(r) => as_role(req, r),
            None => req,
        };
        let (status, location, body) = send(h, req).await;
        let Some(id) = location
            .as_deref()
            .and_then(|l| l.strip_prefix("/tasks/"))
            .and_then(|n| n.parse::<u64>().ok())
        else {
            return (status, location, body);
        };
        wait_for_task(h, id).await;
        let page = get_req(&format!("/tasks/{id}"));
        let page = match role {
            Some(r) => as_role(page, r),
            None => page,
        };
        send(h, page).await
    }

    async fn wait_for_task(h: &Harness, id: u64) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(600);
        loop {
            let task = h
                .state
                .tasks
                .get(id, &crate::customers::Scope::All)
                .expect("task");
            if task.status.finished() {
                return;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "task {id} never ended"
            );
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
    }

    fn upload_req(bytes: &[u8], customer: Option<&str>) -> Request<Body> {
        let b = "XBOUNDARYX";
        let mut body = Vec::new();
        body.extend_from_slice(
            format!(
                "--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"f.png\"\r\n\
                 Content-Type: application/octet-stream\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(bytes);
        body.extend_from_slice(b"\r\n");
        if let Some(c) = customer {
            body.extend_from_slice(
                format!(
                    "--{b}\r\nContent-Disposition: form-data; name=\"customer\"\r\n\r\n{c}\r\n"
                )
                .as_bytes(),
            );
        }
        body.extend_from_slice(format!("--{b}--\r\n").as_bytes());
        Request::builder()
            .method("POST")
            .uri("/upload")
            .header(
                header::CONTENT_TYPE,
                format!("multipart/form-data; boundary={b}"),
            )
            .body(Body::from(body))
            .expect("request")
    }

    /// Re-uploading a file another customer already holds neither moves that
    /// document to the uploader nor links to it; a scoped upload without a
    /// customer is refused before any recognition is spent.
    /// Disable: drop the `Duplicate` visibility check in `upload`, or move
    /// `set_customer` ahead of the `Stored` match.
    #[tokio::test(flavor = "multi_thread")]
    async fn uploads_respect_the_callers_customers() {
        let h = harness_with(Some(POLICY)).await;
        let (_, k02, _) = three_customers(&h).await;
        let (status, location, body) = send_upload(
            &h,
            Some("paperless.k01"),
            upload_req(b"k02 document", Some("K01")),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::OK,
            "an error page, not a redirect: {location:?}"
        );
        assert!(body.contains("filed under a customer you cannot see"));
        assert!(!body.contains(&k02), "the page must not name the document");
        assert_eq!(
            h.state
                .store
                .meta()
                .customer_of(&k02)
                .await
                .expect("c")
                .as_deref(),
            Some("K02"),
            "a duplicate upload must not move the document"
        );

        let before = h.state.store.count().await.expect("count");
        let (_, _, body) = send(&h, as_role(upload_req(b"new bytes", None), "paperless.k01")).await;
        assert!(body.contains("choose the customer"));
        let (_, _, body) = send(
            &h,
            as_role(upload_req(b"new bytes", Some("K02")), "paperless.k01"),
        )
        .await;
        assert!(body.contains("cannot file documents under customer K02"));
        assert_eq!(
            h.state.store.count().await.expect("count"),
            before,
            "nothing archived"
        );
    }

    /// Sends `req` while this test holds the document's hash lock, so the
    /// request has to wait for it; moves the document from K01 to K02 while it
    /// waits, as a concurrent refile by an unrestricted caller would; then
    /// releases the lock. The move happens only once the request signals that it
    /// is about to take the lock (`lock_probe`), so a write that checked access
    /// before taking the lock always sees the old customer and fails the test.
    async fn send_while_moved(h: &Harness, hash: &str, req: Request<Body>) -> (StatusCode, String) {
        let key = ContentSha256::from_hex(hash).expect("hash");
        let held = h.state.hash_lock(&key).lock_owned().await;
        let reached = crate::state::lock_probe::expect(hash);
        let app = h.app.clone();
        let task = tokio::spawn(async move { app.oneshot(req).await.expect("oneshot") });
        // Move the document only once the request is about to take the lock,
        // never earlier: a request that has not reached the lock yet could
        // read the moved customer even with a check made before the lock.
        tokio::time::timeout(std::time::Duration::from_secs(10), reached)
            .await
            .expect("the request never reached the document's lock")
            .expect("probe dropped");
        assert!(
            !task.is_finished(),
            "the write did not wait for the document's lock"
        );
        h.state
            .store
            .meta()
            .set_customer(hash, Some("K02"), 2)
            .await
            .expect("move");
        drop(held);
        let resp = task.await.expect("task");
        let status = resp.status();
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .expect("body");
        (status, String::from_utf8_lossy(&bytes).to_string())
    }

    /// The upload form of [`send_while_moved`]: the upload answers at once with
    /// its task, and the task's ingest is what waits for the lock. The document
    /// moves from K01 to K02 once the ingest is about to take the lock; returns
    /// the task page the K01 caller then sees.
    async fn upload_while_moved(h: &Harness, hash: &str, req: Request<Body>) -> String {
        let key = ContentSha256::from_hex(hash).expect("hash");
        let held = h.state.hash_lock(&key).lock_owned().await;
        let reached = crate::state::lock_probe::expect(hash);
        let (status, location, _) = send(h, as_role(req, "paperless.k01")).await;
        assert_eq!(status, StatusCode::SEE_OTHER, "the upload became a task");
        let id: u64 = location
            .as_deref()
            .and_then(|l| l.strip_prefix("/tasks/"))
            .and_then(|n| n.parse().ok())
            .expect("task redirect");
        tokio::time::timeout(std::time::Duration::from_secs(10), reached)
            .await
            .expect("the ingest never reached the document's lock")
            .expect("probe dropped");
        assert!(
            !h.state
                .tasks
                .get(id, &crate::customers::Scope::All)
                .expect("task")
                .status
                .finished(),
            "the ingest did not wait for the document's lock"
        );
        h.state
            .store
            .meta()
            .set_customer(hash, Some("K02"), 2)
            .await
            .expect("move");
        drop(held);
        wait_for_task(h, id).await;
        send(
            h,
            as_role(get_req(&format!("/tasks/{id}")), "paperless.k01"),
        )
        .await
        .2
    }

    /// A K01 caller's write that waits for the document's lock while the
    /// document moves to K02 is refused with 404 and changes nothing: access is
    /// checked under the lock, not before it.
    /// Disable: check access before taking the lock in `lock_visible`.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_write_waiting_for_the_lock_honours_a_concurrent_move() {
        let h = harness_with(Some(POLICY)).await;
        let meta = h.state.store.meta();
        let tag = meta
            .create_definition(MetaKind::Tag, "Strom", 1)
            .await
            .expect("tag")
            .definition_id;
        let cases: [(&str, &str); 6] = [
            ("assign", "kind=tag&definition_id=TAG"),
            ("unassign", "kind=tag&definition_id=TAG"),
            ("accept", "kind=tag&definition_id=TAG"),
            ("review", "reviewed=true"),
            ("customer", "customer=K01"),
            ("delete", ""),
        ];
        for (i, (route, form)) in cases.iter().enumerate() {
            let hash = seed(&h, format!("moved document {i}").as_bytes()).await;
            meta.set_customer(&hash, Some("K01"), 1).await.expect("k01");
            if *route == "unassign" {
                meta.assign(&hash, MetaKind::Tag, tag, Source::Manual, 1)
                    .await
                    .expect("assign");
            }
            let body = form.replace("TAG", &tag.to_string());
            let req = as_role(
                post_form(&format!("/documents/{hash}/{route}"), &body),
                "paperless.k01",
            );
            let (status, _) = send_while_moved(&h, &hash, req).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{route}: refused");

            assert!(
                h.state.store.get(&hash).await.expect("get").is_some(),
                "{route}: the document must still exist"
            );
            assert_eq!(
                meta.customer_of(&hash).await.expect("c").as_deref(),
                Some("K02"),
                "{route}: the move must stand"
            );
            assert!(
                !meta.is_reviewed(&hash).await.expect("reviewed"),
                "{route}: nothing marked reviewed"
            );
            assert!(
                !meta.is_trashed(&hash).await.expect("trashed"),
                "{route}: nothing moved to the trash"
            );
            let tags = meta
                .assignments_for(&hash)
                .await
                .expect("for")
                .into_iter()
                .filter(|a| a.kind == MetaKind::Tag)
                .count();
            let expected = usize::from(*route == "unassign");
            assert_eq!(tags, expected, "{route}: assignments unchanged");
        }
    }

    /// The same interleaving without the move: the write waits for the lock,
    /// then succeeds, so the guard does not refuse a caller who may write.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_write_waiting_for_the_lock_succeeds_when_nothing_moves() {
        let h = harness_with(Some(POLICY)).await;
        let hash = seed(&h, b"stays in k01").await;
        let meta = h.state.store.meta();
        meta.set_customer(&hash, Some("K01"), 1).await.expect("k01");
        let key = ContentSha256::from_hex(&hash).expect("hash");
        let held = h.state.hash_lock(&key).lock_owned().await;
        let reached = crate::state::lock_probe::expect(&hash);
        let app = h.app.clone();
        let req = as_role(
            post_form(&format!("/documents/{hash}/review"), "reviewed=true"),
            "paperless.k01",
        );
        let task = tokio::spawn(async move { app.oneshot(req).await.expect("oneshot") });
        tokio::time::timeout(std::time::Duration::from_secs(10), reached)
            .await
            .expect("the request never reached the document's lock")
            .expect("probe dropped");
        assert!(!task.is_finished(), "the write did not wait for the lock");
        drop(held);
        assert_eq!(task.await.expect("task").status(), StatusCode::SEE_OTHER);
        assert!(meta.is_reviewed(&hash).await.expect("reviewed"));
    }

    /// An upload of bytes the archive holds, for a document stored before
    /// originals were kept: allowed when the caller sees the document (the
    /// original is attached), refused without touching it when the document
    /// moves to another customer while the upload waits for its lock.
    /// Disable: drop the `may_see` check in ingest's duplicate path.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_duplicate_upload_is_checked_under_the_lock_before_the_original_is_attached() {
        let h = harness_with(Some(POLICY)).await;
        let meta = h.state.store.meta();

        let allowed = b"legacy k01 scan";
        let hash = seed(&h, allowed).await;
        meta.set_customer(&hash, Some("K01"), 1).await.expect("k01");
        let (status, location, _) =
            send_upload(&h, Some("paperless.k01"), upload_req(allowed, Some("K01"))).await;
        assert_eq!(
            status,
            StatusCode::SEE_OTHER,
            "a visible duplicate is accepted"
        );
        assert_eq!(
            location.as_deref(),
            Some(format!("/documents/{hash}").as_str())
        );
        assert_eq!(blob_files(&h), 1, "its original is attached");

        let refused = b"legacy scan that moves";
        let hash = seed(&h, refused).await;
        meta.set_customer(&hash, Some("K01"), 1).await.expect("k01");
        let body = upload_while_moved(&h, &hash, upload_req(refused, Some("K01"))).await;
        assert!(
            body.contains("filed under a customer you cannot see"),
            "refused: {body}"
        );
        assert_eq!(
            blob_files(&h),
            1,
            "no original attached to the moved document"
        );
        assert_eq!(
            meta.customer_of(&hash).await.expect("c").as_deref(),
            Some("K02")
        );
    }

    /// The per-customer JSON lists exactly that customer's documents, to a
    /// caller whose own grants cover it, and only with a policy configured.
    /// Disable: drop the `scope.covers` check in `api::customer_documents`.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_customer_documents_api_is_scoped_by_the_callers_grants() {
        let h = harness_with(Some(POLICY)).await;
        let (k01, k02, none) = three_customers(&h).await;
        let (status, _, body) = send(
            &h,
            as_role(get_req("/api/v1/customers/K01/documents"), "paperless.k01"),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let v: serde_json::Value = serde_json::from_str(&body).expect("json");
        assert_eq!(v["customer"], "K01");
        assert_eq!(v["total"], 1);
        assert_eq!(v["documents"][0]["hash"], k01.as_str());
        assert_eq!(v["documents"][0]["path"], format!("/documents/{k01}"));
        assert!(!body.contains(&k02) && !body.contains(&none));
        assert!(!body.contains("Stadtwerke"), "no document text in the API");

        let (status, _, _) = send(
            &h,
            as_role(get_req("/api/v1/customers/K02/documents"), "paperless.k01"),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN, "outside the caller's grants");
        let (status, _, _) = send(&h, get_req("/api/v1/customers/K01/documents")).await;
        assert_eq!(status, StatusCode::FORBIDDEN, "no caller, no scope");
        let (status, _, body) = send(
            &h,
            as_role(
                get_req("/api/v1/customers/K02/documents"),
                "paperless.admin",
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(body.contains(&k02));

        let open = harness().await;
        let (status, _, _) = send(
            &open,
            as_role(
                get_req("/api/v1/customers/K01/documents"),
                "paperless.admin",
            ),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::FORBIDDEN,
            "no policy, no per-customer API"
        );
    }

    /// "More like this" lists the documents sharing the source's words, most
    /// similar first, never the source itself, and pages keep `more_like`.
    /// A document the caller may not see lists nothing. Disable: list with
    /// `select_listed` instead, or drop `more_like` from the page base.
    #[tokio::test(flavor = "multi_thread")]
    async fn more_like_this_lists_similar_documents() {
        let h = harness_with(Some(POLICY)).await;
        let meta = h.state.store.meta();
        let index = |hash: &str, text: &str| {
            h.state
                .search
                .index_document(hash, "doc.png", text)
                .expect("index");
        };
        // The source's archive text is `sample_ir`'s: "Stadtwerke Rechnung Strom".
        let source = seed(&h, b"source").await;
        index(&source, "Stadtwerke Rechnung Strom");
        let close = seed(&h, b"close").await;
        index(&close, "Stadtwerke Rechnung Strom Mai");
        let far = seed(&h, b"far").await;
        index(&far, "Rechnung Gartenmöbel");
        let none = seed(&h, b"none").await;
        index(&none, "Urlaubsfoto vom Strand");
        let hidden = seed(&h, b"hidden").await;
        index(&hidden, "Stadtwerke Rechnung Strom Juni");
        for hash in [&source, &close, &far, &none] {
            meta.set_customer(hash, Some("K01"), 1).await.expect("k01");
        }
        meta.set_customer(&hidden, Some("K02"), 1)
            .await
            .expect("k02");

        let uri = format!("/documents?more_like={source}");
        let (_, _, body) = send(&h, as_role(get_req(&uri), "paperless.k01")).await;
        let at = |hash: &str| body.find(&format!("/documents/{hash}?list="));
        assert!(body.contains("Dokumente ähnlich wie"), "{body}");
        let (c, f) = (
            at(&close).expect("close listed"),
            at(&far).expect("far listed"),
        );
        assert!(c < f, "the closer document ranks first");
        assert!(at(&none).is_none(), "shares no word: {body}");
        assert!(at(&hidden).is_none(), "another customer's: {body}");
        assert!(
            body.contains("2 Dokumente"),
            "the source itself is not a hit: {body}"
        );
        assert!(
            body.contains(&format!("name=\"back\" value=\"more_like={source}\"")),
            "the list's links keep more_like: {body}"
        );

        let other = format!("/documents?more_like={hidden}");
        let (_, _, body) = send(&h, as_role(get_req(&other), "paperless.k01")).await;
        assert!(body.contains("No such document."), "{body}");
        assert!(!body.contains(&close), "{body}");
    }

    /// A scoped caller's search is filtered before it is cut to LIST_LIMIT:
    /// more than LIST_LIMIT higher-ranking matches of another customer must not
    /// hide the caller's own match.
    /// Disable: search with `LIST_LIMIT` for every scope.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_scoped_search_is_not_cut_before_the_customer_filter() {
        let h = harness_with(Some(POLICY)).await;
        let meta = h.state.store.meta();
        for i in 0..=LIST_LIMIT {
            let hash = seed(&h, format!("other {i}").as_bytes()).await;
            meta.set_customer(&hash, Some("K02"), 1).await.expect("k02");
            h.state
                .search
                .index_document(&hash, "doc.png", "Stadtwerke Stadtwerke Stadtwerke")
                .expect("index");
        }
        let own = seed(&h, b"own document").await;
        meta.set_customer(&own, Some("K01"), 1).await.expect("k01");
        h.state
            .search
            .index_document(
                &own,
                "doc.png",
                "Stadtwerke with many more words that lower its rank considerably here",
            )
            .expect("index");
        let (_, _, body) = send(
            &h,
            as_role(get_req("/documents?q=Stadtwerke"), "paperless.k01"),
        )
        .await;
        assert!(body.contains(&own), "the caller's own match must be found");
    }

    /// A stale index entry (no archive row) that outranks the caller's match
    /// does not push it out: the scoped search limit is the index size, not
    /// the archive's row count.
    /// Disable: take the scoped limit from `state.store.count()`.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_stale_index_entry_does_not_hide_a_scoped_match() {
        let h = harness_with(Some(POLICY)).await;
        let stale = format!("{:?}", ContentSha256::of(b"deleted, still indexed"));
        h.state
            .search
            .index_document(&stale, "doc.png", "Stadtwerke Stadtwerke Stadtwerke")
            .expect("index stale");
        let own = seed(&h, b"own document").await;
        h.state
            .store
            .meta()
            .set_customer(&own, Some("K01"), 1)
            .await
            .expect("k01");
        h.state
            .search
            .index_document(
                &own,
                "doc.png",
                "Stadtwerke with many more words that lower its rank considerably here",
            )
            .expect("index");
        assert_eq!(h.state.store.count().await.expect("count"), 1);
        let (_, _, body) = send(
            &h,
            as_role(get_req("/documents?q=Stadtwerke"), "paperless.k01"),
        )
        .await;
        assert!(body.contains(&own), "the caller's own match must be found");
    }

    /// The S3 backlog counts every customer's documents, so the dashboard
    /// shows it only to a caller who sees every customer.
    /// Disable: render `replica_summary` for every caller.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_dashboard_shows_the_s3_backlog_only_to_unrestricted_callers() {
        let archive = tempfile::tempdir().expect("archive tempdir");
        let index = tempfile::tempdir().expect("index tempdir");
        let blobs = tempfile::tempdir().expect("blob tempdir");
        let bucket = Arc::new(crate::s3::memory::MemoryStore::default());
        let mut state = AppState::load(
            FsPath::new(MODEL_DIR),
            &archive.path().to_string_lossy(),
            index.path(),
            blobs.path(),
            FsPath::new("/nonexistent/deepnsm/word_frequency"),
            Some(crate::replica::Replica::new(bucket, "pl")),
        )
        .await
        .expect("AppState::load");
        state.policy = Some(crate::customers::CustomerPolicy::from_json(POLICY).expect("policy"));
        let state = Arc::new(state);
        let h = Harness {
            app: router(state.clone()),
            state,
            _dirs: (archive, index, blobs),
        };
        let (_, _, admin) = send(&h, as_role(get_req("/dashboard"), "paperless.admin")).await;
        assert!(
            admin.contains("S3 copy"),
            "an unrestricted caller sees the backlog"
        );
        let (_, _, scoped) = send(&h, as_role(get_req("/dashboard"), "paperless.k01")).await;
        assert!(!scoped.contains("S3 copy"), "a scoped caller does not");
    }

    // ---- glass background + desktop view -----------------------------------

    use crate::desktop::{ArchiveSource, FolderCtx, FolderSource as _};

    /// Two documents, a tag on the first, a correspondent with no documents, and
    /// a retired tag that still holds the second document.
    async fn filed(h: &Harness) -> (String, String, u32, u32, u32) {
        let first = seed(h, b"first filed").await;
        let second = seed(h, b"second filed").await;
        let meta = h.state.store.meta();
        let tag = meta
            .create_definition(MetaKind::Tag, "Strom", 1)
            .await
            .expect("tag")
            .definition_id;
        let corr = meta
            .create_definition(MetaKind::Correspondent, "Stadtwerke", 1)
            .await
            .expect("correspondent")
            .definition_id;
        let old = meta
            .create_definition(MetaKind::Tag, "Altbestand", 1)
            .await
            .expect("old tag")
            .definition_id;
        meta.assign(&first, MetaKind::Tag, tag, Source::Manual, 1)
            .await
            .expect("assign");
        meta.assign(&second, MetaKind::Tag, old, Source::Manual, 1)
            .await
            .expect("assign old");
        meta.retire_definition(MetaKind::Tag, old)
            .await
            .expect("retire");
        (first, second, tag, corr, old)
    }

    /// Every archive page carries the shared material with the wallpaper only
    /// (no surface asks for refraction maps), the background picker and the
    /// way to the desktop; Rosé is the default because no page sets
    /// `data-pg-bg`. Disable: drop `data-material` from `base.html`.
    #[tokio::test(flavor = "multi_thread")]
    async fn every_archive_page_shows_the_glass_background() {
        let h = harness().await;
        let hash = seed(&h, b"glass page").await;
        for uri in [
            "/".to_string(),
            "/dashboard".to_string(),
            "/inbox".to_string(),
            "/documents".to_string(),
            format!("/documents/{hash}"),
            "/definitions?kind=tag".to_string(),
        ] {
            let (status, _, body) = send(&h, get_req(&uri)).await;
            assert_eq!(status, StatusCode::OK, "{uri}");
            for needle in [
                "<html lang=\"de\" data-material=\"physical-glass\">",
                "href=\"/static/physical-glass.css\"",
                "src=\"/static/physical-glass.js\" data-surfaces=\":not(*)\"",
                "<select data-pg-bg-choice",
                "href=\"/desktop\"",
            ] {
                assert!(body.contains(needle), "{uri}: missing {needle}");
            }
            assert!(
                !body.contains("data-pg-bg=\""),
                "{uri}: Rosé is the default"
            );
        }
    }

    /// The material is served from `a2ui-theme`'s asset table: the sheet names
    /// the Rosé wallpaper, the wallpaper is a real WebP. Only `.webp` names
    /// reach the table. Disable: drop the `.ends_with(".webp")` guard in
    /// `glass::wallpaper`; the theme's `README.md` is then served.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_glass_material_is_served_and_only_wallpapers_reach_the_table() {
        let h = harness().await;
        let (status, headers, css) = send_raw(&h, get_req("/static/physical-glass.css")).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers[header::CONTENT_TYPE], "text/css; charset=utf-8");
        let css = String::from_utf8(css).expect("utf-8");
        assert!(css.contains("physical-glass/wallpapers/rose.webp"));
        let (status, headers, js) = send_raw(&h, get_req("/static/physical-glass.js")).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            headers[header::CONTENT_TYPE],
            "text/javascript; charset=utf-8"
        );
        assert!(String::from_utf8(js).expect("utf-8").contains("data-pg-bg"));
        let (status, headers, webp) =
            send_raw(&h, get_req("/static/physical-glass/wallpapers/rose.webp")).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers[header::CONTENT_TYPE], "image/webp");
        assert!(webp.len() > 1024 && &webp[..4] == b"RIFF" && &webp[8..12] == b"WEBP");
        for bad in ["README.md", "rose.png", "missing.webp", "..%2Frose.webp"] {
            let (status, _, _) = send_raw(
                &h,
                get_req(&format!("/static/physical-glass/wallpapers/{bad}")),
            )
            .await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{bad}");
        }
    }

    /// The archive source offers "All documents" first, then one folder per
    /// ACTIVE definition with its document count; the retired tag is not
    /// offered even though a document still carries it.
    /// Disable: drop `!d.retired` from `ArchiveSource::folders`.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_archive_offers_all_documents_and_one_folder_per_active_definition() {
        let h = harness().await;
        let (_, _, tag, corr, old) = filed(&h).await;
        let scope = Scope::All;
        let ctx = FolderCtx {
            state: &h.state,
            scope: &scope,
        };
        let folders = ArchiveSource.folders(ctx).await.expect("folders");
        let got: Vec<(&str, &str, usize)> = folders
            .iter()
            .map(|f| (f.key.as_str(), f.label.as_str(), f.count))
            .collect();
        let tag_key = format!("tag-{tag}");
        let corr_key = format!("correspondent-{corr}");
        assert_eq!(
            got,
            vec![
                ("all", "Alle Dokumente", 2),
                (corr_key.as_str(), "Stadtwerke", 0),
                (tag_key.as_str(), "Strom", 1),
            ]
        );

        let (status, _, page) = send(&h, get_req("/desktop")).await;
        assert_eq!(status, StatusCode::OK);
        for needle in [
            "data-material=\"physical-glass\"".to_string(),
            "data-surfaces=\":not(*)\"".to_string(),
            "src=\"/static/desktop.js\"".to_string(),
            "<select data-pg-bg-choice".to_string(),
            // The tiles scroll in their own layer; the windows on #desk do not.
            "<main id=\"desk\"><div id=\"icons\">".to_string(),
            "href=\"/desktop/folders/archive/all\"".to_string(),
            format!("data-win=\"archive-{tag_key}\" data-title=\"Strom\" href=\"/desktop/folders/archive/{tag_key}\""),
            format!("href=\"/desktop/folders/archive/{corr_key}\""),
        ] {
            assert!(page.contains(&needle), "desktop: missing {needle}");
        }
        assert!(
            !page.contains(&format!("tag-{old}\"")),
            "retired tag offered"
        );
        assert!(!page.contains("Altbestand"));
    }

    /// A folder window lists exactly its documents, each opening its detail
    /// page as a window; "All documents" lists every one.
    /// Disable: skip the `these.contains` filter in `ArchiveSource::listing`.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_folder_window_lists_exactly_its_documents() {
        let h = harness().await;
        let (first, second, tag, corr, _) = filed(&h).await;
        let (status, _, tagged) =
            send(&h, get_req(&format!("/desktop/folders/archive/tag-{tag}"))).await;
        assert_eq!(status, StatusCode::OK);
        assert!(tagged.contains(&format!(
            "data-win=\"doc-{first}\" data-title=\"doc.png\" href=\"/documents/{first}\""
        )));
        assert!(!tagged.contains(&second), "an untagged document listed");
        assert!(tagged.contains("1 Dokument<"));

        let (_, _, all) = send(&h, get_req("/desktop/folders/archive/all")).await;
        assert!(all.contains(&first) && all.contains(&second));
        assert!(all.contains("src=\"/static/desktop.js\""));

        let (status, _, empty) = send(
            &h,
            get_req(&format!("/desktop/folders/archive/correspondent-{corr}")),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(empty.contains("Dieser Ordner ist leer."));
    }

    /// An unknown source, a malformed key, a key no active definition has and
    /// a retired definition's key are all the same 404.
    /// Disable: drop `!d.retired` from `ArchiveSource::listing`.
    #[tokio::test(flavor = "multi_thread")]
    async fn an_unknown_or_retired_folder_is_not_found() {
        let h = harness().await;
        let (_, _, tag, _, old) = filed(&h).await;
        for uri in [
            "/desktop/folders/s3/all".to_string(),
            "/desktop/folders/archive/ALL".to_string(),
            "/desktop/folders/archive/tag-999".to_string(),
            format!("/desktop/folders/archive/tag-0{tag}"),
            "/desktop/folders/archive/label-0".to_string(),
            format!("/desktop/folders/archive/tag-{old}"),
        ] {
            let (status, _, _) = send(&h, get_req(&uri)).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{uri}");
        }
    }

    /// A scoped caller's desktop counts and lists its own customer's documents
    /// only, in "All documents" and in a tag folder alike.
    /// Disable: return `rows` unfiltered from `ArchiveSource::visible`.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_scoped_caller_sees_only_its_documents_on_the_desktop() {
        let h = harness_with(Some(POLICY)).await;
        let (k01, k02, none) = three_customers(&h).await;
        let meta = h.state.store.meta();
        let tag = meta
            .create_definition(MetaKind::Tag, "Strom", 1)
            .await
            .expect("tag")
            .definition_id;
        for hash in [&k01, &k02, &none] {
            meta.assign(hash, MetaKind::Tag, tag, Source::Manual, 1)
                .await
                .expect("assign");
        }
        let scope = Scope::Customers(["K01".to_string()].into_iter().collect());
        let ctx = FolderCtx {
            state: &h.state,
            scope: &scope,
        };
        let counts: Vec<usize> = ArchiveSource
            .folders(ctx)
            .await
            .expect("folders")
            .iter()
            .map(|f| f.count)
            .collect();
        assert_eq!(counts, vec![1, 1]);
        for uri in [
            "/desktop/folders/archive/all".to_string(),
            format!("/desktop/folders/archive/tag-{tag}"),
        ] {
            let (status, _, body) = send(&h, as_role(get_req(&uri), "paperless.k01")).await;
            assert_eq!(status, StatusCode::OK, "{uri}");
            assert!(body.contains(&k01), "{uri}: own document listed");
            assert!(!body.contains(&k02), "{uri}: another customer's document");
            assert!(!body.contains(&none), "{uri}: an unfiled document");
            let (_, _, admin) = send(&h, as_role(get_req(&uri), "paperless.admin")).await;
            assert!(
                admin.contains(&k02) && admin.contains(&none),
                "{uri}: admin"
            );
        }
    }

    /// The window script is served and carries the hook a folder window uses
    /// to open a document as another window.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_window_script_is_served() {
        let h = harness().await;
        let (status, headers, js) = send_raw(&h, get_req("/static/desktop.js")).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            headers[header::CONTENT_TYPE],
            "text/javascript; charset=utf-8"
        );
        let js = String::from_utf8(js).expect("utf-8");
        assert!(js.contains("window.desktopOpen = open"));
        assert!(js.contains("a[data-win]"));
    }

    // ---- preview and archive PDF -------------------------------------------

    fn region(
        text: Option<&str>,
        tl: (u8, u8),
        br: (u8, u8),
        children: Vec<ogar_doc_ir::Region>,
    ) -> ogar_doc_ir::Region {
        ogar_doc_ir::Region {
            kind: RegionKind::Text,
            bbox: ogar_doc_ir::BBoxRail {
                tl: ogar_doc_ir::Rail { x: tl.0, y: tl.1 },
                br: ogar_doc_ir::Rail { x: br.0, y: br.1 },
            },
            reading_order: 0,
            text: text.map(str::to_string),
            cells: Vec::new(),
            children,
        }
    }

    fn page_of(regions: Vec<ogar_doc_ir::Region>) -> ogar_doc_ir::DocPage {
        ogar_doc_ir::DocPage {
            number: 0,
            width: 255,
            height: 255,
            regions,
        }
    }

    /// A region spanning the whole rail range covers the whole image, and the
    /// inversion scales to the image it is given, not the page's own size.
    #[test]
    fn placed_words_cover_the_image_for_a_full_rail_region() {
        let page = page_of(vec![region(Some("all"), (0, 0), (255, 255), Vec::new())]);
        let words = placed_words(&page, 255, 255);
        assert_eq!(words.len(), 1);
        assert_eq!(words[0].text, "all");
        assert_eq!(words[0].box_, (0, 0, 255, 255));

        let scaled = placed_words(&page, 1000, 500);
        assert_eq!(scaled[0].box_, (0, 0, 1000, 500));

        // A partial box differs from the full one (the inversion is not a
        // constant): rails 10..20 of 255 on a 255-px image.
        let partial = page_of(vec![region(Some("p"), (10, 20), (30, 40), Vec::new())]);
        assert_eq!(placed_words(&partial, 255, 255)[0].box_, (10, 20, 31, 41));
    }

    /// A table's text is its cells, each placed at its own box, in row then
    /// column order, so table values are searchable in the archive PDF.
    /// Disable: drop the cell branch in `placed_words`.
    #[test]
    fn placed_words_include_table_cells() {
        let cell =
            |row: u8, col: u8, text: &str, tl: (u8, u8), br: (u8, u8)| ogar_doc_ir::TableCell {
                row,
                col,
                text: text.to_string(),
                bbox: ogar_doc_ir::BBoxRail {
                    tl: ogar_doc_ir::Rail { x: tl.0, y: tl.1 },
                    br: ogar_doc_ir::Rail { x: br.0, y: br.1 },
                },
                confidence: 90,
            };
        let mut table = region(None, (0, 0), (255, 255), Vec::new());
        table.kind = RegionKind::Table;
        table.cells = vec![
            cell(1, 0, "b", (0, 128), (127, 255)),
            cell(0, 0, "a", (0, 0), (127, 127)),
            cell(0, 1, " ", (128, 0), (255, 127)),
        ];
        let words = placed_words(&page_of(vec![table]), 255, 255);
        let texts: Vec<&str> = words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(texts, ["a", "b"]);
        assert_eq!(words[0].box_, (0, 0, 128, 128));
    }

    /// A container with text-bearing children contributes only the children,
    /// so its own text is not placed twice; a region with empty text and no
    /// text-bearing child is skipped.
    #[test]
    fn placed_words_use_leaf_regions_only() {
        let page = page_of(vec![
            region(
                Some("container text"),
                (0, 0),
                (255, 255),
                vec![
                    region(Some("child one"), (0, 0), (100, 100), Vec::new()),
                    region(Some("child two"), (100, 100), (200, 200), Vec::new()),
                ],
            ),
            region(Some("   "), (0, 0), (10, 10), Vec::new()),
            region(None, (0, 0), (10, 10), Vec::new()),
        ]);
        let words = placed_words(&page, 255, 255);
        let texts: Vec<&str> = words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(texts, ["child one", "child two"]);
    }

    /// A container whose children carry no text keeps its own text.
    #[test]
    fn placed_words_keep_a_container_whose_children_have_no_text() {
        let page = page_of(vec![region(
            Some("own text"),
            (0, 0),
            (255, 255),
            vec![region(None, (0, 0), (10, 10), Vec::new())],
        )]);
        let words = placed_words(&page, 255, 255);
        assert_eq!(words.len(), 1);
        assert_eq!(words[0].text, "own text");
    }

    async fn stored_page(h: &Harness) -> String {
        let outcome = ingest(
            &h.state,
            page_bytes(),
            Some("scan 01.pgm".to_string()),
            "image/x-portable-graymap",
        )
        .await
        .expect("ingest");
        let IngestOutcome::Stored { hash_hex, .. } = outcome else {
            panic!("first upload must be stored, got {outcome:?}");
        };
        hash_hex
    }

    /// The preview is the exact original, inline, in a sandbox.
    /// A web image type is passed through untouched; anything else is
    /// re-encoded as PNG, and a file that is not an image is an error.
    #[test]
    fn web_preview_passes_web_images_and_converts_the_rest() {
        let png = {
            let img = image::GrayImage::from_pixel(3, 2, image::Luma([90u8]));
            let mut out = Vec::new();
            img.write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
                .expect("png");
            out
        };
        let (mime, same) = web_preview(png.clone()).expect("png");
        assert_eq!(mime, "image/png");
        assert!(same == png, "a PNG original is served as stored");
        let pgm = b"P5\n3 3\n255\n\x01\x02\x03\x04\x05\x06\x07\x08\x09".to_vec();
        let (mime, converted) = web_preview(pgm).expect("pgm");
        assert_eq!(mime, "image/png");
        let back = image::load_from_memory(&converted)
            .expect("decodes")
            .to_luma8();
        assert_eq!(back.as_raw(), &[1, 2, 3, 4, 5, 6, 7, 8, 9]);
        assert!(web_preview(b"not an image".to_vec()).is_err());
        // A colour BMP keeps its colour. Disable: convert through decode_grey.
        let bmp = {
            let img = image::RgbImage::from_pixel(3, 3, image::Rgb([200u8, 10, 30]));
            let mut out = Vec::new();
            img.write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Bmp)
                .expect("bmp");
            out
        };
        let (mime, converted) = web_preview(bmp).expect("bmp");
        assert_eq!(mime, "image/png");
        let back = image::load_from_memory(&converted)
            .expect("decodes")
            .to_rgb8();
        assert_eq!(back.get_pixel(1, 1), &image::Rgb([200u8, 10, 30]));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn the_preview_serves_the_original_inline_in_a_sandbox() {
        let h = harness().await;
        let hash = stored_page(&h).await;
        let (status, headers, body) =
            send_raw(&h, get_req(&format!("/documents/{hash}/preview"))).await;
        assert_eq!(status, StatusCode::OK);
        // A PGM original is not something a browser shows in an <img>, so the
        // preview is the same page as PNG.
        assert_eq!(headers[header::CONTENT_TYPE], "image/png");
        let shown = image::load_from_memory(&body)
            .expect("preview decodes")
            .to_luma8();
        let (grey, w, h) = crate::decode::decode_grey(&page_bytes()).expect("original decodes");
        assert_eq!((shown.width() as usize, shown.height() as usize), (w, h));
        assert!(
            shown.as_raw() == &grey,
            "preview pixels differ from the original"
        );
        assert_eq!(
            headers[header::CONTENT_DISPOSITION],
            "inline; filename=\"scan 01.pgm\"; filename*=UTF-8''scan%2001.pgm"
        );
        assert_eq!(headers[header::X_CONTENT_TYPE_OPTIONS], "nosniff");
        assert_eq!(headers[header::CACHE_CONTROL], "private, no-store");
        assert_eq!(
            headers[header::CONTENT_SECURITY_POLICY],
            "default-src 'none'; sandbox"
        );
    }

    /// An upload records `application/octet-stream`, so the preview must read
    /// the type from the bytes. Disable: gate the preview on the stored mime.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_preview_ignores_an_octet_stream_mime() {
        let h = harness().await;
        let outcome = ingest(
            &h.state,
            page_bytes(),
            Some("scan 02.pgm".to_string()),
            "application/octet-stream",
        )
        .await
        .expect("ingest");
        let IngestOutcome::Stored { hash_hex, .. } = outcome else {
            panic!("first upload must be stored, got {outcome:?}");
        };
        let (status, headers, body) =
            send_raw(&h, get_req(&format!("/documents/{hash_hex}/preview"))).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers[header::CONTENT_TYPE], "image/png");
        assert!(image::load_from_memory(&body).is_ok(), "preview decodes");
    }

    /// The archive PDF is built on request: a PDF, inline by default and an
    /// attachment with `?download=1`, whose document information names the
    /// deployment and the engine.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_archive_pdf_carries_the_deployment_identity() {
        let h = harness().await;
        let hash = stored_page(&h).await;
        let (status, headers, pdf) =
            send_raw(&h, get_req(&format!("/documents/{hash}/archive.pdf"))).await;
        assert_eq!(status, StatusCode::OK);
        assert!(pdf.starts_with(b"%PDF-"));
        assert_eq!(headers[header::CONTENT_TYPE], "application/pdf");
        assert_eq!(headers[header::X_CONTENT_TYPE_OPTIONS], "nosniff");
        assert_eq!(
            headers[header::CONTENT_DISPOSITION],
            "inline; filename=\"scan 01.pdf\"; filename*=UTF-8''scan%2001.pdf"
        );

        let doc = lopdf::Document::load_mem(&pdf).expect("reload pdf");
        let info_id = match doc.trailer.get(b"Info").expect("trailer /Info") {
            lopdf::Object::Reference(id) => *id,
            other => panic!("/Info is not a reference: {other:?}"),
        };
        let info = doc.get_dictionary(info_id).expect("info dictionary");
        let text_of = |key: &[u8]| match info.get(key).expect("key present") {
            lopdf::Object::String(bytes, _) => bytes.clone(),
            other => panic!("not a string: {other:?}"),
        };
        let name = crate::branding::get().name.clone();
        assert_eq!(text_of(b"Author"), name.as_bytes());
        assert_eq!(text_of(b"Creator"), name.as_bytes());
        assert_eq!(text_of(b"Producer"), b"tesseract-rs");
        assert_eq!(text_of(b"Title"), b"scan 01");

        let (status, headers, _) = send_raw(
            &h,
            get_req(&format!("/documents/{hash}/archive.pdf?download=1")),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            headers[header::CONTENT_DISPOSITION],
            "attachment; filename=\"scan 01.pdf\"; filename*=UTF-8''scan%2001.pdf"
        );
    }

    /// A hash that is not a document hash is a 404 on both routes.
    #[tokio::test(flavor = "multi_thread")]
    async fn preview_and_archive_pdf_refuse_a_malformed_hash() {
        let h = harness().await;
        for uri in [
            "/documents/not-a-hash/preview",
            "/documents/not-a-hash/archive.pdf",
        ] {
            let (status, _, _) = send_raw(&h, get_req(uri)).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{uri}");
        }
    }

    /// The document page shows the preview and offers the archive PDF.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_document_page_links_the_preview_and_the_archive_pdf() {
        let h = harness().await;
        let hash = stored_page(&h).await;
        let (status, _, page) = send(&h, get_req(&format!("/documents/{hash}"))).await;
        assert_eq!(status, StatusCode::OK);
        assert!(page.contains(&format!("src=\"/documents/{hash}/preview\"")));
        assert!(page.contains(&format!("href=\"/documents/{hash}/archive.pdf\"")));
        assert!(page.contains(&format!(
            "href=\"/documents/{hash}/archive.pdf?download=1\""
        )));
        // Dual page: the folders pane comes first and the preview sits in the
        // second pane of a2ui-layout's two-pane split.
        let duo = page
            .find("class=\"a2-duo doc-duo\"")
            .expect("two-pane split");
        let folders = page
            .find("class=\"pane pane-folders\"")
            .expect("folders pane");
        let preview_pane = page
            .find("class=\"pane pane-preview\"")
            .expect("preview pane");
        let preview_img = page
            .find(&format!("src=\"/documents/{hash}/preview\""))
            .expect("img");
        assert!(duo < folders && folders < preview_pane && preview_pane < preview_img);
        assert!(
            page.contains("📁") || page.contains("📂"),
            "folders are shown as folders"
        );
    }

    // ---- details: title, created day, archive serial number ----------------

    /// Saving the details shows them on the document page: the title is the
    /// heading, the day and number fill their fields, and the next free number
    /// is offered.
    /// Disable: make `document_details` skip `set_details`, or drop the title
    /// from the template's heading.
    #[tokio::test(flavor = "multi_thread")]
    async fn saved_details_are_shown_on_the_document_page() {
        let h = harness().await;
        let hash = seed(&h, b"details page").await;
        let (status, loc, _) = send(
            &h,
            post_form(
                &format!("/documents/{hash}/details"),
                "title=Stromrechnung+2024&created=2024-02-29&asn=42",
            ),
        )
        .await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert_eq!(loc.as_deref(), Some(format!("/documents/{hash}").as_str()));
        let (status, _, page) = send(&h, get_req(&format!("/documents/{hash}"))).await;
        assert_eq!(status, StatusCode::OK);
        assert!(page.contains("<h1>Stromrechnung 2024</h1>"), "{page}");
        assert!(page.contains("name=\"created\" type=\"date\" value=\"2024-02-29\""));
        assert!(page.contains("pattern=\"[0-9]*\" value=\"42\""));
        assert!(page.contains("data-next-asn=\"43\""), "next free is 43");
        // An untitled document keeps its filename as the heading.
        let other = seed(&h, b"details page other").await;
        let (_, _, page) = send(&h, get_req(&format!("/documents/{other}"))).await;
        assert!(page.contains("<h1>doc.png</h1>"));
        assert!(page.contains("data-next-asn=\"43\""));
    }

    /// The highest possible ASN leaves no next free number; every document
    /// page still renders, without the hint. Disable: fail the page when
    /// `next_asn` has no number.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_highest_asn_does_not_break_document_pages() {
        let h = harness().await;
        let top = seed(&h, b"asn top").await;
        let other = seed(&h, b"asn other").await;
        let (status, _, _) = send(
            &h,
            post_form(
                &format!("/documents/{top}/details"),
                &format!("asn={}", u32::MAX),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        let (status, _, page) = send(&h, get_req(&format!("/documents/{other}"))).await;
        assert_eq!(status, StatusCode::OK);
        assert!(page.contains("name=\"asn\""), "the details form is there");
        assert!(!page.contains("data-next-asn"), "no next free number");
    }

    /// An ASN another document holds is refused with a 409 that names the
    /// number; the holder keeps it and the refused document stores nothing.
    /// Disable: drop the holder check in `MetaStore::set_details`.
    #[tokio::test(flavor = "multi_thread")]
    async fn an_asn_conflict_is_refused_and_the_first_document_keeps_it() {
        let h = harness().await;
        let first = seed(&h, b"asn first").await;
        let second = seed(&h, b"asn second").await;
        let (status, _, _) = send(
            &h,
            post_form(&format!("/documents/{first}/details"), "title=A&asn=7"),
        )
        .await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        let (status, _, body) = send(
            &h,
            post_form(&format!("/documents/{second}/details"), "title=B&asn=7"),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert!(body.contains("serial number 7 is already taken"), "{body}");
        assert!(!body.contains(&first), "the holder is not named");
        let meta = h.state.store.meta();
        assert_eq!(meta.details_of(&second).await.expect("of"), None);
        assert_eq!(
            meta.hash_for_asn(7).await.expect("asn").as_deref(),
            Some(first.as_str())
        );
    }

    /// Invalid input is a 400 and changes nothing: a day the calendar does not
    /// have, a number that is not positive, a title over the limit. Blank
    /// fields clear what was stored.
    /// Disable: drop one of the three checks in `document_details`.
    #[tokio::test(flavor = "multi_thread")]
    async fn invalid_details_change_nothing_and_blank_fields_clear() {
        let h = harness().await;
        let hash = seed(&h, b"details invalid").await;
        let uri = format!("/documents/{hash}/details");
        let (status, _, _) = send(&h, post_form(&uri, "title=Keep&created=2024-01-31&asn=3")).await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        let long = "x".repeat(MAX_TITLE_CHARS + 1);
        for body in [
            "title=T&created=2024-02-30".to_string(),
            "title=T&created=29.02.2024".to_string(),
            "title=T&asn=0".to_string(),
            "title=T&asn=abc".to_string(),
            "title=T&asn=-1".to_string(),
            format!("title={long}"),
        ] {
            let (status, _, _) = send(&h, post_form(&uri, &body)).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        }
        let row = h
            .state
            .store
            .meta()
            .details_of(&hash)
            .await
            .expect("of")
            .expect("row");
        assert_eq!(
            (row.title.as_deref(), row.created_day.as_deref(), row.asn),
            (Some("Keep"), Some("2024-01-31"), Some(3)),
            "a refused request changed the stored details"
        );
        let (status, _, _) = send(&h, post_form(&uri, "title=&created=&asn=")).await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert_eq!(
            h.state.store.meta().details_of(&hash).await.expect("of"),
            None
        );
    }

    /// `/asn/N` redirects to the document holding the number; a number nobody
    /// holds, zero and a non-number are 404.
    /// Disable: look the number up in the wrong column, or redirect to a fixed
    /// document.
    #[tokio::test(flavor = "multi_thread")]
    async fn asn_redirects_to_the_right_document() {
        let h = harness().await;
        let a = seed(&h, b"asn a").await;
        let b = seed(&h, b"asn b").await;
        for (hash, n) in [(&a, 9), (&b, 10)] {
            h.state
                .store
                .meta()
                .set_details(hash, None, None, Some(n), 1)
                .await
                .expect("set");
        }
        for (n, want) in [("9", &a), ("10", &b)] {
            let (status, loc, _) = send(&h, get_req(&format!("/asn/{n}"))).await;
            assert_eq!(status, StatusCode::SEE_OTHER, "{n}");
            assert_eq!(
                loc.as_deref(),
                Some(format!("/documents/{want}").as_str()),
                "{n}"
            );
        }
        for n in ["11", "0", "abc", "-1"] {
            let (status, _, _) = send(&h, get_req(&format!("/asn/{n}"))).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{n}");
        }
    }

    /// Under a customer policy another customer's ASN is the same 404 as one
    /// nobody holds, and its details cannot be written; the caller's own and an
    /// admin's lookups redirect.
    /// Disable: skip `require_visible` in `asn_redirect`, or `lock_visible` in
    /// `document_details`.
    #[tokio::test(flavor = "multi_thread")]
    async fn another_customers_asn_is_not_found() {
        let h = harness_with(Some(POLICY)).await;
        let (k01, k02, _) = three_customers(&h).await;
        let meta = h.state.store.meta();
        meta.set_details(&k01, None, None, Some(4), 1)
            .await
            .expect("k01");
        meta.set_details(&k02, None, None, Some(5), 1)
            .await
            .expect("k02");
        let (foreign, _, _) = send(&h, as_role(get_req("/asn/5"), "paperless.k01")).await;
        let (unheld, _, _) = send(&h, as_role(get_req("/asn/99"), "paperless.k01")).await;
        assert_eq!(foreign, StatusCode::NOT_FOUND);
        assert_eq!(foreign, unheld, "a foreign number looks like an unheld one");
        let (status, loc, _) = send(&h, as_role(get_req("/asn/4"), "paperless.k01")).await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert_eq!(loc.as_deref(), Some(format!("/documents/{k01}").as_str()));
        let (status, loc, _) = send(&h, as_role(get_req("/asn/5"), "paperless.admin")).await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert_eq!(loc.as_deref(), Some(format!("/documents/{k02}").as_str()));
        // Writing another customer's details is a 404 and changes nothing.
        let (status, _, _) = send(
            &h,
            as_role(
                post_form(&format!("/documents/{k02}/details"), "title=Hijack&asn=6"),
                "paperless.k01",
            ),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let row = meta.details_of(&k02).await.expect("of").expect("row");
        assert_eq!((row.title, row.asn), (None, Some(5)));
    }

    /// The list shows a title where it showed the filename, and the title
    /// sorts: "title_asc" orders by title-or-filename, case-insensitively.
    /// Disable: drop `overlay_titles` from `documents` (the filename shows and
    /// sorts), or sort by the stored filename only.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_list_shows_and_sorts_by_title() {
        let h = harness().await;
        let zulu = seed(&h, b"list zulu").await;
        let alpha = seed(&h, b"list alpha").await;
        // A document with no title, named by its filename.
        let plain = ContentSha256::of(b"list plain");
        h.state
            .store
            .put(&plain, Some("Mike.png"), 90, false, &sample_ir(), 1, None)
            .await
            .expect("put");
        for (hash, title) in [(&zulu, "Zulu invoice"), (&alpha, "alpha letter")] {
            h.state
                .store
                .meta()
                .set_details(hash, Some(title), None, None, 1)
                .await
                .expect("set");
        }
        let (_, _, body) = send(&h, get_req("/documents?sort=title_asc")).await;
        assert!(!body.contains("doc.png"), "a title replaces the filename");
        let at = |needle: &str| {
            body.find(needle)
                .unwrap_or_else(|| panic!("{needle} missing"))
        };
        assert!(at("alpha letter") < at("Mike.png"), "{body}");
        assert!(at("Mike.png") < at("Zulu invoice"));
        let (_, _, body) = send(&h, get_req("/documents?sort=title_desc")).await;
        let at = |needle: &str| {
            body.find(needle)
                .unwrap_or_else(|| panic!("{needle} missing"))
        };
        assert!(at("Zulu invoice") < at("Mike.png"));
        assert!(at("Mike.png") < at("alpha letter"));
    }

    // ---- history -------------------------------------------------------------

    /// Assigning a correspondent and adding a note each leave a history row
    /// naming the caller, newest first, and the page shows both with the
    /// definition's name. Disable: drop the `record` call in `document_assign`
    /// or in `note_add`.
    #[tokio::test(flavor = "multi_thread")]
    async fn assign_and_note_are_recorded_and_shown_newest_first() {
        let h = harness().await;
        let hash = seed(&h, b"history page").await;
        let meta = h.state.store.meta();
        meta.create_definition(MetaKind::Correspondent, "Stadtwerke", 1)
            .await
            .expect("def");
        let before = meta.history_for(&hash).await.expect("before").len();
        let (status, _, _) = send(
            &h,
            as_role(
                post_form(
                    &format!("/documents/{hash}/assign"),
                    "kind=correspondent&definition_id=0",
                ),
                "paperless.k01",
            ),
        )
        .await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        let (status, _, _) = send(
            &h,
            post_form(&format!("/documents/{hash}/notes"), "text=bitte+pruefen"),
        )
        .await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        let rows = meta.history_for(&hash).await.expect("history");
        assert_eq!(rows.len(), before + 2, "{rows:?}");
        assert_eq!(rows[0].action, HistoryAction::NoteAdded);
        assert_eq!(rows[0].detail, "bitte pruefen");
        assert_eq!(rows[0].actor, None);
        assert_eq!(rows[1].action, HistoryAction::Assigned);
        assert_eq!(rows[1].detail, "correspondent: Stadtwerke");
        assert_eq!(rows[1].actor.as_deref(), Some("oidc:t"));
        let (status, _, page) = send(&h, get_req(&format!("/documents/{hash}"))).await;
        assert_eq!(status, StatusCode::OK);
        let at = |needle: &str| {
            page.find(needle)
                .unwrap_or_else(|| panic!("{needle} missing: {page}"))
        };
        // German is the default interface language.
        assert!(at("Notiz hinzugefügt") < at("Zugewiesen"));
        assert!(at("Zugewiesen") < at("correspondent: Stadtwerke"));
    }

    /// A bulk assign records one row per selected document and none on an
    /// unselected one. Disable: record only `req.hashes[0]` in
    /// `documents_bulk`, or drop the `record_many` call.
    #[tokio::test(flavor = "multi_thread")]
    async fn bulk_assign_records_history_per_selected_document() {
        let h = harness().await;
        let (d1, d2, d3) = (
            seed(&h, b"h1").await,
            seed(&h, b"h2").await,
            seed(&h, b"h3").await,
        );
        let meta = h.state.store.meta();
        meta.create_definition(MetaKind::Tag, "Strom", 1)
            .await
            .expect("tag");
        let assigned = |rows: Vec<HistoryRow>| {
            rows.into_iter()
                .filter(|r| r.action == HistoryAction::Assigned)
                .count()
        };
        let (status, _, _) = send(
            &h,
            post_form(
                "/documents/bulk",
                &bulk_body(&[&d1, &d2], "action=assign&target=tag:0"),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert_eq!(assigned(meta.history_for(&d1).await.expect("d1")), 1);
        assert_eq!(assigned(meta.history_for(&d2).await.expect("d2")), 1);
        assert_eq!(
            assigned(meta.history_for(&d3).await.expect("d3")),
            0,
            "not selected"
        );
    }

    // ---- share links ---------------------------------------------------------

    /// A document with a kept original; returns its hex hash.
    async fn seed_original(h: &Harness, original: &[u8]) -> String {
        let hash = seed(h, original).await;
        let key = ContentSha256::from_hex(&hash).expect("hex");
        h.state.blobs.put(&key, original).expect("put");
        hash
    }

    /// The slug of the document's only link.
    async fn only_slug(h: &Harness, hash: &str) -> String {
        let links = h
            .state
            .store
            .meta()
            .share_links_for(hash)
            .await
            .expect("links");
        assert_eq!(links.len(), 1, "{links:?}");
        links[0].slug.clone()
    }

    /// A link made on the document page serves the original byte for byte to a
    /// request without a caller, lists on the page and on `/share-links`, and
    /// is owned by the caller's subject.
    /// Disable: make `share_download` answer 404 always, or skip
    /// `add_share_link` in `share_link_create`.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_share_link_serves_the_original_without_sign_in() {
        let h = harness().await;
        let original = b"shared original bytes";
        let hash = seed_original(&h, original).await;
        let (status, loc, _) = send(
            &h,
            as_role(
                post_form(
                    &format!("/documents/{hash}/share"),
                    "file_version=original&expires_days=7",
                ),
                "paperless.k01",
            ),
        )
        .await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert_eq!(loc.as_deref(), Some(format!("/documents/{hash}").as_str()));
        let slug = only_slug(&h, &hash).await;
        assert_eq!(slug.len(), SLUG_LEN);
        assert!(valid_share_slug(&slug));
        let link = h
            .state
            .store
            .meta()
            .share_link(&slug)
            .await
            .expect("get")
            .expect("link");
        assert_eq!(link.owner.as_deref(), Some("oidc:t"));
        let days = link.expires_ms.expect("expiry") - link.created_ms;
        assert_eq!(days, 7 * 86_400_000);

        let (status, headers, body) = send_raw(&h, get_req(&format!("/share/{slug}"))).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, original);
        assert!(headers[header::CONTENT_DISPOSITION]
            .to_str()
            .expect("ascii")
            .starts_with("attachment"));

        let (_, _, page) = send(&h, get_req(&format!("/documents/{hash}"))).await;
        assert!(page.contains(&format!("/share/{slug}")), "{page}");
        let (status, _, list) = send(&h, as_role(get_req("/share-links"), "paperless.k01")).await;
        assert_eq!(status, StatusCode::OK);
        assert!(list.contains(&format!("/share/{slug}")), "{list}");
        let (_, _, others) = send(&h, get_req("/share-links")).await;
        assert!(
            !others.contains(&format!("/share/{slug}")),
            "a link is listed for its owner only"
        );
    }

    /// An unknown slug, a malformed one, an expired link and a link whose
    /// document is in the trash all answer the same 404.
    /// Disable: drop the `is_live` check in `share_download`, or let it serve
    /// with `Lifecycle` ignored.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_dead_share_link_answers_the_same_404() {
        let h = harness().await;
        let expired = seed_original(&h, b"expired share").await;
        let trashed = seed_original(&h, b"trashed share").await;
        let meta = h.state.store.meta();
        let past = "E".repeat(SLUG_LEN);
        let in_trash = "T".repeat(SLUG_LEN);
        meta.add_share_link(
            &past,
            &expired,
            None,
            ShareFileVersion::Original,
            1,
            Some(2),
        )
        .await
        .expect("expired link");
        meta.add_share_link(
            &in_trash,
            &trashed,
            None,
            ShareFileVersion::Original,
            1,
            None,
        )
        .await
        .expect("trash link");
        meta.trash(&trashed, 3, None).await.expect("trash");
        let unknown = "U".repeat(SLUG_LEN);
        let mut bodies = Vec::new();
        for slug in [unknown.as_str(), "short", past.as_str(), in_trash.as_str()] {
            let (status, _, body) = send(&h, get_req(&format!("/share/{slug}"))).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{slug}");
            bodies.push(body);
        }
        assert!(bodies.windows(2).all(|w| w[0] == w[1]), "{bodies:?}");
        meta.restore(&trashed).await.expect("restore");
        let (status, _, _) = send(&h, get_req(&format!("/share/{in_trash}"))).await;
        assert_eq!(status, StatusCode::OK, "a restored document serves again");
    }

    /// A caller who may not see a document cannot make or delete its links:
    /// both are the out-of-scope 404, and nothing changes.
    /// Disable: drop the `lock_visible` call in `share_link_create`.
    #[tokio::test(flavor = "multi_thread")]
    async fn share_links_need_the_document_in_scope() {
        let h = harness_with(Some(POLICY)).await;
        let (_k01, k02, _none) = three_customers(&h).await;
        let key = ContentSha256::from_hex(&k02).expect("hex");
        h.state.blobs.put(&key, b"k02 document").expect("put");
        let (status, _, _) = send(
            &h,
            as_role(
                post_form(
                    &format!("/documents/{k02}/share"),
                    "file_version=original&expires_days=0",
                ),
                "paperless.k01",
            ),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert!(h
            .state
            .store
            .meta()
            .share_links_for(&k02)
            .await
            .expect("links")
            .is_empty());
        let slug = "S".repeat(SLUG_LEN);
        h.state
            .store
            .meta()
            .add_share_link(&slug, &k02, None, ShareFileVersion::Original, 1, None)
            .await
            .expect("link");
        let (status, _, _) = send(
            &h,
            as_role(
                post_form(&format!("/documents/{k02}/share/{slug}/delete"), ""),
                "paperless.k01",
            ),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert!(h
            .state
            .store
            .meta()
            .share_link(&slug)
            .await
            .expect("get")
            .is_some());
    }

    /// The form takes only the listed versions and lifetimes; a link is deleted
    /// only through its own document; `never` stores no expiry.
    /// Disable: drop the `SHARE_DAYS` filter, or compare no hash in
    /// `delete_share_link`.
    #[tokio::test(flavor = "multi_thread")]
    async fn share_link_forms_are_checked() {
        let h = harness().await;
        let a = seed_original(&h, b"share form a").await;
        let b = seed_original(&h, b"share form b").await;
        for body in [
            "file_version=thumbnail&expires_days=7",
            "file_version=original&expires_days=3",
            "file_version=original&expires_days=-1",
        ] {
            let (status, _, _) = send(&h, post_form(&format!("/documents/{a}/share"), body)).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        }
        assert!(h
            .state
            .store
            .meta()
            .share_links_for(&a)
            .await
            .expect("links")
            .is_empty());
        let (status, _, _) = send(
            &h,
            post_form(
                &format!("/documents/{a}/share"),
                "file_version=archive&expires_days=0",
            ),
        )
        .await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        let slug = only_slug(&h, &a).await;
        let link = h
            .state
            .store
            .meta()
            .share_link(&slug)
            .await
            .expect("get")
            .expect("link");
        assert_eq!(link.expires_ms, None);
        assert_eq!(link.file_version, ShareFileVersion::Archive);
        let (status, _, _) = send(
            &h,
            post_form(&format!("/documents/{b}/share/{slug}/delete"), ""),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let (status, loc, _) = send(
            &h,
            post_form(
                &format!("/documents/{a}/share/{slug}/delete"),
                "from=share-links",
            ),
        )
        .await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert_eq!(loc.as_deref(), Some("/share-links"));
        assert!(h
            .state
            .store
            .meta()
            .share_link(&slug)
            .await
            .expect("get")
            .is_none());
    }

    /// Slugs are drawn from the full alphabet and differ between calls.
    #[test]
    fn new_slugs_are_valid_and_distinct() {
        let slugs: std::collections::HashSet<String> = (0..64).map(|_| new_share_slug()).collect();
        assert_eq!(slugs.len(), 64);
        assert!(slugs
            .iter()
            .all(|s| valid_share_slug(s) && s.len() == SLUG_LEN));
    }

    // ---- notes ---------------------------------------------------------------

    /// A note shows on the document page with its author (an em dash when the
    /// note has none), and its text is escaped. The order is pinned separately
    /// (`notes_render_newest_first_by_time_then_id`), with fixed times.
    /// Disable: make `note_add` skip `add_note`, or print the text with `|safe`.
    #[tokio::test(flavor = "multi_thread")]
    async fn an_added_note_is_shown_with_its_author_newest_first() {
        let h = harness().await;
        let hash = seed(&h, b"notes page").await;
        let uri = format!("/documents/{hash}/notes");
        let (status, loc, _) = send(
            &h,
            as_role(post_form(&uri, "text=erste+Notiz"), "paperless.k01"),
        )
        .await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert_eq!(loc.as_deref(), Some(format!("/documents/{hash}").as_str()));
        // Written second, by nobody signed in, with markup in it.
        let (status, _, _) = send(&h, post_form(&uri, "text=%3Cb%3Ezweite+Notiz%3C%2Fb%3E")).await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        let (status, _, page) = send(&h, get_req(&format!("/documents/{hash}"))).await;
        assert_eq!(status, StatusCode::OK);
        assert!(page.contains("erste Notiz"), "{page}");
        assert!(
            page.contains("oidc:t"),
            "the author is the caller's subject"
        );
        assert!(
            page.contains("\u{2014}"),
            "a note without an author shows a dash"
        );
        assert!(
            page.contains("&lt;b&gt;zweite Notiz"),
            "the text is escaped"
        );
        assert!(!page.contains("<b>zweite Notiz</b>"));
        let rows = h.state.store.meta().notes_for(&hash).await.expect("notes");
        assert_eq!(
            rows.iter().map(|n| n.author.as_deref()).collect::<Vec<_>>(),
            vec![Some("oidc:t"), None]
        );
    }

    /// The page lists notes newest first by creation time, and notes with the
    /// same time by id, highest first. The times are fixed, not the clock.
    /// Disable: drop the `.rev()` in `document_detail_page`, or change the
    /// order in `MetaStore::notes_for`.
    #[tokio::test(flavor = "multi_thread")]
    async fn notes_render_newest_first_by_time_then_id() {
        let h = harness().await;
        let hash = seed(&h, b"notes order").await;
        let meta = h.state.store.meta();
        // Ids are `max(largest + 1, created ms)`: 500, 1000, 1001 (the same
        // time as the one before it, so only the id separates them), 2000.
        meta.add_note(&hash, "note-oldest", None, 500)
            .await
            .expect("oldest");
        meta.add_note(&hash, "note-tie-a", None, 1000)
            .await
            .expect("tie a");
        meta.add_note(&hash, "note-tie-b", None, 1000)
            .await
            .expect("tie b");
        meta.add_note(&hash, "note-newest", None, 2000)
            .await
            .expect("newest");
        let (status, _, page) = send(&h, get_req(&format!("/documents/{hash}"))).await;
        assert_eq!(status, StatusCode::OK);
        let at = |needle: &str| {
            page.find(needle)
                .unwrap_or_else(|| panic!("{needle} missing"))
        };
        assert!(at("note-newest") < at("note-tie-b"), "newest time first");
        assert!(
            at("note-tie-b") < at("note-tie-a"),
            "same time: higher id first"
        );
        assert!(at("note-tie-a") < at("note-oldest"), "oldest last");
    }

    /// A blank note and one over the limit are a 400 and add nothing; exactly
    /// the limit is accepted.
    /// Disable: drop the length or the empty check in `MetaStore::add_note`.
    #[tokio::test(flavor = "multi_thread")]
    async fn invalid_notes_are_refused_and_add_nothing() {
        let h = harness().await;
        let hash = seed(&h, b"notes invalid").await;
        let uri = format!("/documents/{hash}/notes");
        let too_long = format!(
            "text={}",
            "x".repeat(tesseract_paperless::archive_meta::MAX_NOTE_CHARS + 1)
        );
        for body in ["text=".to_string(), "text=+%0A+".to_string(), too_long] {
            let (status, _, _) = send(&h, post_form(&uri, &body)).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body:.20}");
        }
        let meta = h.state.store.meta();
        assert_eq!(meta.notes_for(&hash).await.expect("notes"), Vec::new());
        let fits = format!(
            "text={}",
            "x".repeat(tesseract_paperless::archive_meta::MAX_NOTE_CHARS)
        );
        let (status, _, _) = send(&h, post_form(&uri, &fits)).await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert_eq!(meta.notes_for(&hash).await.expect("notes").len(), 1);
    }

    /// Deleting a note removes that note and no other.
    /// Disable: make `note_delete` remove every note of the document, or skip
    /// `delete_note`.
    #[tokio::test(flavor = "multi_thread")]
    async fn deleting_a_note_removes_only_that_note() {
        let h = harness().await;
        let hash = seed(&h, b"notes delete").await;
        let meta = h.state.store.meta();
        let a = meta.add_note(&hash, "a", None, 1).await.expect("a");
        let b = meta.add_note(&hash, "b", None, 2).await.expect("b");
        let (status, loc, _) = send(
            &h,
            post_form(&format!("/documents/{hash}/notes/{}/delete", a.note_id), ""),
        )
        .await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert_eq!(loc.as_deref(), Some(format!("/documents/{hash}").as_str()));
        assert_eq!(meta.notes_for(&hash).await.expect("notes"), vec![b]);
    }

    /// A note id that belongs to another document, one nobody holds and one that
    /// is not a number are a 404, and the other document's note survives.
    /// Disable: drop the document check in `MetaStore::delete_note` (the
    /// predicate or the membership test).
    #[tokio::test(flavor = "multi_thread")]
    async fn another_documents_note_id_is_not_found_and_survives() {
        let h = harness().await;
        let mine = seed(&h, b"notes mine").await;
        let theirs = seed(&h, b"notes theirs").await;
        let meta = h.state.store.meta();
        let note = meta.add_note(&theirs, "keep", None, 1).await.expect("note");
        for id in [
            note.note_id.to_string(),
            "999".to_string(),
            "abc".to_string(),
        ] {
            let (status, _, _) = send(
                &h,
                post_form(&format!("/documents/{mine}/notes/{id}/delete"), ""),
            )
            .await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{id}");
        }
        assert_eq!(meta.notes_for(&theirs).await.expect("notes"), vec![note]);
    }

    /// Under a customer policy another customer's document takes no notes and
    /// loses none: both routes are the 404 of an absent document and write
    /// nothing; the caller's own document and an admin work.
    /// Disable: replace `lock_visible` in `note_add` or `note_delete` with no
    /// check.
    #[tokio::test(flavor = "multi_thread")]
    async fn another_customers_document_takes_and_loses_no_notes() {
        let h = harness_with(Some(POLICY)).await;
        let (k01, k02, _) = three_customers(&h).await;
        let meta = h.state.store.meta();
        let foreign = meta
            .add_note(&k02, "k02 only", None, 1)
            .await
            .expect("note");
        let (status, _, _) = send(
            &h,
            as_role(
                post_form(&format!("/documents/{k02}/notes"), "text=hijack"),
                "paperless.k01",
            ),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let (status, _, _) = send(
            &h,
            as_role(
                post_form(
                    &format!("/documents/{k02}/notes/{}/delete", foreign.note_id),
                    "",
                ),
                "paperless.k01",
            ),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(meta.notes_for(&k02).await.expect("notes"), vec![foreign]);
        let (status, _, _) = send(
            &h,
            as_role(
                post_form(&format!("/documents/{k01}/notes"), "text=mine"),
                "paperless.k01",
            ),
        )
        .await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        let (status, _, _) = send(
            &h,
            as_role(
                post_form(&format!("/documents/{k02}/notes"), "text=admin"),
                "paperless.admin",
            ),
        )
        .await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert_eq!(meta.notes_for(&k01).await.expect("notes").len(), 1);
        assert_eq!(meta.notes_for(&k02).await.expect("notes").len(), 2);
    }

    // ---- saved views ---------------------------------------------------------

    /// `req` as sent by a signed-in caller with this subject. No grants: the
    /// saved-view tests run without a customer policy, and `as_role` always
    /// gives the subject `oidc:t`, so two owners need this.
    fn as_subject(mut req: Request<Body>, subject: &str) -> Request<Body> {
        req.extensions_mut().insert(Caller {
            subject: subject.to_string(),
            grants: Vec::new(),
        });
        req
    }

    /// Saving the list's query and opening the view lands on the list with the
    /// same search and filters, normalised (tag ids sorted, one key order), and
    /// the row belongs to the caller's subject. An empty query is "all
    /// documents".
    /// Disable: skip `add_saved_view` in `view_save`, or make `view_open`
    /// redirect to `/documents` without the stored query.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_saved_view_opens_the_list_with_the_same_filters() {
        let h = harness().await;
        let want = "/documents?q=rechnung&tags=1,2&sort=title_asc";
        let body = "name=Offen&query=q%3Drechnung%26tags%3D2%2C1%26sort%3Dtitle_asc";
        let (status, loc, _) = send(&h, as_role(post_form("/views", body), "paperless.k01")).await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert_eq!(loc.as_deref(), Some(want), "saving lands on the saved list");
        let meta = h.state.store.meta();
        let views = meta.saved_views_for(Some("oidc:t")).await.expect("views");
        assert_eq!(views.len(), 1);
        assert_eq!(
            (views[0].name.as_str(), views[0].query.as_str()),
            ("Offen", "q=rechnung&tags=1,2&sort=title_asc")
        );
        let open = format!("/views/{}", views[0].view_id);
        let (status, loc, _) = send(&h, as_role(get_req(&open), "paperless.k01")).await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert_eq!(loc.as_deref(), Some(want));
        let (_, loc, _) = send(
            &h,
            as_role(post_form("/views", "name=Alle&query="), "paperless.k01"),
        )
        .await;
        assert_eq!(loc.as_deref(), Some("/documents"));
    }

    /// Whatever is saved or held, a view redirects only to `/documents` with
    /// known keys: junk keys, `page` and `preview` are dropped on the way in,
    /// and a stored row that did not come through the form (a restored
    /// snapshot) is normalised again on the way out; one that does not parse
    /// opens the plain list.
    /// Disable: store the raw form query in `view_save`, or redirect to the
    /// stored query as it is in `view_open` (the two halves are separate).
    #[tokio::test(flavor = "multi_thread")]
    async fn a_saved_view_redirects_only_under_documents_with_known_keys() {
        let h = harness().await;
        let junk = "name=J&query=evil%3D1%26q%3D%252F%252Fevil.example%26page%3D9%26preview%3Dabc%26sort%3Dnope";
        let (status, loc, _) = send(&h, as_role(post_form("/views", junk), "paperless.k01")).await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        let loc = loc.expect("location");
        assert!(loc.starts_with("/documents?"), "{loc}");
        assert_eq!(loc, "/documents?q=%2F%2Fevil.example");
        let stored = h
            .state
            .store
            .meta()
            .saved_views_for(Some("oidc:t"))
            .await
            .expect("views");
        assert_eq!(stored[0].query, "q=%2F%2Fevil.example");

        let meta = h.state.store.meta();
        let raw = meta
            .add_saved_view(
                Some("oidc:t"),
                "raw",
                "https://evil.example/&evil=1&page=2",
                1,
            )
            .await
            .expect("raw");
        let unparsable = meta
            .add_saved_view(Some("oidc:t"), "space", "q=a b", 2)
            .await
            .expect("space");
        for v in [&raw, &unparsable] {
            let uri = format!("/views/{}", v.view_id);
            let (status, loc, _) = send(&h, as_role(get_req(&uri), "paperless.k01")).await;
            assert_eq!(status, StatusCode::SEE_OTHER);
            assert_eq!(loc.as_deref(), Some("/documents"), "{}", v.query);
        }
    }

    /// Another owner's view, and a caller without sign-in, get the 404 of an
    /// absent view on open and on delete, and the view survives; a bad id is
    /// the same 404; the owner opens and deletes it.
    /// Disable: drop the owner comparison in `owned_view`, or in
    /// `MetaStore::delete_saved_view`.
    #[tokio::test(flavor = "multi_thread")]
    async fn another_owners_view_is_not_found_and_survives() {
        let h = harness().await;
        let (status, _, _) = send(
            &h,
            as_subject(post_form("/views", "name=Meine&query=q%3Dx"), "anna"),
        )
        .await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        let meta = h.state.store.meta();
        let id = meta.saved_views_for(Some("anna")).await.expect("views")[0].view_id;
        let open = format!("/views/{id}");
        let delete = format!("/views/{id}/delete");
        for (what, req) in [
            ("bert opens", as_subject(get_req(&open), "bert")),
            ("bert deletes", as_subject(post_form(&delete, ""), "bert")),
            ("anonymous opens", get_req(&open)),
            ("anonymous deletes", post_form(&delete, "")),
            ("bad id opens", as_subject(get_req("/views/abc"), "anna")),
            (
                "bad id deletes",
                as_subject(post_form("/views/abc/delete", ""), "anna"),
            ),
        ] {
            let (status, _, _) = send(&h, req).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{what}");
        }
        assert_eq!(
            meta.all_saved_views().await.expect("all").len(),
            1,
            "survives"
        );
        let (status, loc, _) = send(&h, as_subject(get_req(&open), "anna")).await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert_eq!(loc.as_deref(), Some("/documents?q=x"));
        let (status, loc, _) = send(&h, as_subject(post_form(&delete, ""), "anna")).await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert_eq!(loc.as_deref(), Some("/documents"));
        assert_eq!(meta.all_saved_views().await.expect("all"), Vec::new());
    }

    /// A blank or over-long name, a bad date and an over-long query are a 400
    /// and write nothing; a name of exactly the limit is accepted.
    /// Disable: drop the name or query checks in `MetaStore::add_saved_view`,
    /// or the `problems` check in `canonical_view_query`.
    #[tokio::test(flavor = "multi_thread")]
    async fn an_invalid_view_is_a_400_and_writes_nothing() {
        let name_limit = tesseract_paperless::archive_meta::MAX_VIEW_NAME_CHARS;
        let query_limit = tesseract_paperless::archive_meta::MAX_VIEW_QUERY_CHARS;
        let h = harness().await;
        let long_name = format!("name={}&query=", "n".repeat(name_limit + 1));
        let long_query = format!("name=n&query=q%3D{}", "x".repeat(query_limit + 1));
        for body in [
            "name=&query=q%3Dx".to_string(),
            "name=+%0A+&query=q%3Dx".to_string(),
            long_name,
            "name=n&query=added_from%3D2026-13-45".to_string(),
            long_query,
        ] {
            let (status, _, _) = send(&h, post_form("/views", &body)).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body:.40}");
        }
        let meta = h.state.store.meta();
        assert_eq!(meta.all_saved_views().await.expect("all"), Vec::new());
        let fits = format!("name={}&query=", "n".repeat(name_limit));
        let (status, _, _) = send(&h, post_form("/views", &fits)).await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert_eq!(meta.all_saved_views().await.expect("all").len(), 1);
    }

    /// The document list shows the caller's own views, each linking
    /// `/views/{id}` with a delete form, never another owner's; the save form
    /// carries the current canonical query; a view name is escaped.
    /// Disable: drop the owner filter in `MetaStore::saved_views_for`, drop the
    /// `saved_views` fill in `documents`, or print the name with `|safe`.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_documents_page_lists_the_callers_own_views_only() {
        let h = harness().await;
        let meta = h.state.store.meta();
        let anna = meta
            .add_saved_view(Some("anna"), "Anna<i>x</i>", "q=a", 1)
            .await
            .expect("anna");
        meta.add_saved_view(Some("bert"), "Bert Ansicht", "", 2)
            .await
            .expect("bert");
        meta.add_saved_view(None, "Anonym Ansicht", "", 3)
            .await
            .expect("anonymous");

        let (_, _, page) = send(&h, as_subject(get_req("/documents"), "anna")).await;
        assert!(
            page.contains(&format!("href=\"/views/{}\"", anna.view_id)),
            "{page}"
        );
        assert!(page.contains(&format!("action=\"/views/{}/delete\"", anna.view_id)));
        assert!(page.contains("Anna&lt;i&gt;x"), "the name is escaped");
        assert!(!page.contains("Anna<i>x</i>"));
        assert!(!page.contains("Bert Ansicht") && !page.contains("Anonym Ansicht"));

        let (_, _, page) = send(&h, get_req("/documents")).await;
        assert!(page.contains("Anonym Ansicht"));
        assert!(!page.contains("Anna&lt;") && !page.contains("Bert Ansicht"));

        let (_, _, page) = send(&h, get_req("/documents?correspondent=2&tags=3&page=2")).await;
        assert!(
            page.contains("name=\"query\" value=\"correspondent=2"),
            "{page}"
        );
        let (_, _, page) = send(&h, get_req("/documents")).await;
        assert!(page.contains("name=\"query\" value=\"\""));
    }

    /// Seed a document ingested at `at_ms`; returns its hex hash.
    async fn seed_at(h: &Harness, name: &[u8], at_ms: i64) -> String {
        let hash = ContentSha256::of(name);
        h.state
            .store
            .put(&hash, Some("doc.png"), 90, false, &sample_ir(), at_ms, None)
            .await
            .expect("put");
        format!("{hash:?}")
    }

    fn newer_link(body: &str) -> Option<String> {
        neighbour_link(body, "prev")
    }

    fn older_link(body: &str) -> Option<String> {
        neighbour_link(body, "next")
    }

    /// The hash a `rel="prev"` / `rel="next"` neighbour link points at.
    fn neighbour_link(body: &str, rel: &str) -> Option<String> {
        let tail = format!("\" rel=\"{rel}\"");
        let end = body.find(&tail)?;
        let start = body[..end].rfind("/documents/")? + "/documents/".len();
        let link = &body[start..end];
        Some(link.split('?').next().unwrap_or(link).to_string())
    }

    /// Seed a document with its own filename, ingested at `at_ms`.
    async fn seed_named(h: &Harness, name: &str, at_ms: i64) -> String {
        let hash = ContentSha256::of(name.as_bytes());
        h.state
            .store
            .put(&hash, Some(name), 90, false, &sample_ir(), at_ms, None)
            .await
            .expect("put");
        format!("{hash:?}")
    }

    /// Opened from a list sorted by title, the neighbours are the list's,
    /// not the archive's: `b` sits between `a` and `c` by title, while by
    /// archive order (newest first) it is the newest with `a` after it. The
    /// links keep the list and the back link returns to it.
    /// Disable: ignore `dq.list` in `document_detail_page` (always archive
    /// order).
    #[tokio::test(flavor = "multi_thread")]
    async fn neighbours_follow_the_list_the_document_was_opened_from() {
        let h = harness().await;
        let c = seed_named(&h, "c.png", 1_000).await;
        let a = seed_named(&h, "a.png", 2_000).await;
        let b = seed_named(&h, "b.png", 3_000).await;

        let (_, _, body) = send(&h, get_req(&format!("/documents/{b}"))).await;
        assert_eq!(newer_link(&body), None, "archive: b is the newest");
        assert_eq!(older_link(&body).as_deref(), Some(a.as_str()));

        let (_, _, body) = send(
            &h,
            get_req(&format!("/documents/{b}?list=sort%3Dtitle_asc")),
        )
        .await;
        assert_eq!(newer_link(&body).as_deref(), Some(a.as_str()));
        assert_eq!(older_link(&body).as_deref(), Some(c.as_str()));
        assert!(
            body.contains(&format!(
                "/documents/{c}?list=sort%3Dtitle_asc\" rel=\"next\""
            )),
            "the next link keeps the list"
        );
        assert!(
            body.contains("href=\"/documents?sort=title_asc\""),
            "the back link returns to the list"
        );
    }

    /// A list that no longer holds the document (here: a filter nothing
    /// matches) falls back to the archive order and its labels.
    /// Disable: keep the list, with no neighbours, when it does not hold the
    /// document.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_list_without_the_document_falls_back_to_archive_order() {
        let h = harness().await;
        let old = seed_named(&h, "old.png", 1_000).await;
        let mid = seed_named(&h, "mid.png", 2_000).await;
        let new = seed_named(&h, "new.png", 3_000).await;
        let (_, _, body) = send(
            &h,
            get_req(&format!("/documents/{mid}?list=correspondent%3D999")),
        )
        .await;
        assert_eq!(newer_link(&body).as_deref(), Some(new.as_str()));
        assert_eq!(older_link(&body).as_deref(), Some(old.as_str()));
        assert!(!body.contains("?list="), "no list is kept");
    }

    /// The document list links each document with its own query, so the
    /// detail page knows the list.
    /// Disable: drop `.with_detail_href(detail)` in `documents`.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_list_links_documents_with_the_list_query() {
        let h = harness().await;
        let a = seed_named(&h, "a.png", 1_000).await;
        let (_, _, body) = send(&h, get_req("/documents?sort=title_asc")).await;
        assert!(
            body.contains(&format!("href=\"/documents/{a}?list=sort%3Dtitle_asc\"")),
            "the list links the document with its query"
        );
    }

    /// The list a page was opened from is the caller's own: a scoped caller
    /// gets no neighbour from another customer through `list=` either.
    /// Disable: pass `&Scope::All` to `list_selection`.
    #[tokio::test(flavor = "multi_thread")]
    async fn list_neighbours_skip_documents_outside_the_scope() {
        let h = harness_with(Some(POLICY)).await;
        let (k01, k02, none) = three_customers(&h).await;
        let (_, _, body) = send(
            &h,
            as_role(get_req(&format!("/documents/{k01}?list=")), "paperless.k01"),
        )
        .await;
        assert_eq!(newer_link(&body), None);
        assert_eq!(older_link(&body), None);
        assert!(
            !body.contains(k02.as_str()),
            "another customer's document leaked"
        );
        assert!(!body.contains(none.as_str()), "an unfiled document leaked");
    }

    /// The middle document links to the newer and the older one; the newest
    /// has no newer link and the oldest no older link.
    /// Disable: return `(None, None)` from `archive_neighbours`.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_detail_page_links_the_newer_and_older_document() {
        let h = harness().await;
        let old = seed_at(&h, b"oldest", 1_000).await;
        let mid = seed_at(&h, b"middle", 2_000).await;
        let new = seed_at(&h, b"newest", 3_000).await;

        let (_, _, body) = send(&h, get_req(&format!("/documents/{mid}"))).await;
        assert_eq!(newer_link(&body).as_deref(), Some(new.as_str()));
        assert_eq!(older_link(&body).as_deref(), Some(old.as_str()));

        let (_, _, body) = send(&h, get_req(&format!("/documents/{new}"))).await;
        assert_eq!(newer_link(&body), None, "the newest has no newer document");
        assert_eq!(older_link(&body).as_deref(), Some(mid.as_str()));

        let (_, _, body) = send(&h, get_req(&format!("/documents/{old}"))).await;
        assert_eq!(newer_link(&body).as_deref(), Some(mid.as_str()));
        assert_eq!(older_link(&body), None, "the oldest has no older document");
    }

    /// Documents ingested in the same millisecond are ordered by hash, so
    /// the links agree with each other and do not change between requests.
    /// Disable: drop `.then_with(|| a.1.cmp(b.1))` from `archive_neighbours`.
    #[tokio::test(flavor = "multi_thread")]
    async fn same_millisecond_documents_are_ordered_by_hash() {
        let h = harness().await;
        // Seed in descending hash order, so the store's own order differs
        // from the hash order and only the tie-break can produce it.
        let mut names: Vec<&[u8]> = vec![b"tie a", b"tie b", b"tie c", b"tie d"];
        names.sort_by_key(|n| std::cmp::Reverse(format!("{:?}", ContentSha256::of(n))));
        let mut hashes = Vec::new();
        for name in names {
            hashes.push(seed_at(&h, name, 5_000).await);
        }
        hashes.sort();
        for (i, hash) in hashes.iter().enumerate() {
            let (_, _, body) = send(&h, get_req(&format!("/documents/{hash}"))).await;
            let want_newer = i.checked_sub(1).map(|j| hashes[j].clone());
            let want_older = hashes.get(i + 1).cloned();
            assert_eq!(newer_link(&body), want_newer, "newer of {hash}");
            assert_eq!(older_link(&body), want_older, "older of {hash}");
        }
    }

    /// A scoped caller never gets a link to a document it may not see: with
    /// only its own document visible there is no neighbour at all, while an
    /// admin on the same document gets links.
    /// Disable: pass all rows (unfiltered `store.list`) to
    /// `archive_neighbours` instead of `visible_rows`.
    #[tokio::test(flavor = "multi_thread")]
    async fn neighbour_links_skip_documents_outside_the_scope() {
        let h = harness_with(Some(POLICY)).await;
        let (k01, k02, none) = three_customers(&h).await;
        let (_, _, body) = send(
            &h,
            as_role(get_req(&format!("/documents/{k01}")), "paperless.k01"),
        )
        .await;
        assert_eq!(newer_link(&body), None);
        assert_eq!(older_link(&body), None);
        assert!(
            !body.contains(k02.as_str()),
            "another customer's document leaked"
        );
        assert!(!body.contains(none.as_str()), "an unfiled document leaked");

        let (_, _, body) = send(
            &h,
            as_role(get_req(&format!("/documents/{k01}")), "paperless.admin"),
        )
        .await;
        assert!(
            newer_link(&body).is_some() || older_link(&body).is_some(),
            "an admin sees the other documents as neighbours"
        );
    }

    // ---- trash ---------------------------------------------------------------

    /// Which side of the trash a route admits is decided by `Lifecycle::admits`
    /// alone: each side takes its own documents and refuses the other's.
    /// Disable: invert the comparison in `Lifecycle::admits`.
    #[test]
    fn a_lifecycle_admits_only_its_own_side() {
        assert!(Lifecycle::Live.admits(false));
        assert!(!Lifecycle::Live.admits(true));
        assert!(Lifecycle::Trashed.admits(true));
        assert!(!Lifecycle::Trashed.admits(false));
    }

    /// The document page's delete moves the document to the trash: it leaves
    /// the list and the inbox and answers 404 on its page and original, while
    /// its row and original stay and `/trash` lists it.
    /// Disable: make `document_delete` call `store.delete`, or drop the trash
    /// check from `require_visible`.
    #[tokio::test(flavor = "multi_thread")]
    async fn deleting_a_document_moves_it_to_the_trash() {
        let h = harness().await;
        let original = b"goes to the trash";
        let hash = seed(&h, original).await;
        let other = seed(&h, b"stays live").await;
        let key = ContentSha256::from_hex(&hash).expect("hex");
        h.state.blobs.put(&key, original).expect("put");

        // Before the move it is listed, or the exclusion below measures nothing.
        for uri in ["/documents", "/inbox"] {
            let (_, _, body) = send(&h, get_req(uri)).await;
            assert!(body.contains(&hash), "{uri}: listed before the move");
        }
        let (status, loc, _) = send(&h, post_form(&format!("/documents/{hash}/delete"), "")).await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert_eq!(loc.as_deref(), Some("/documents"));

        for uri in ["/documents", "/inbox"] {
            let (_, _, body) = send(&h, get_req(uri)).await;
            assert!(!body.contains(&hash), "{uri}: still listed");
            assert!(
                body.contains(&other),
                "{uri}: a live document is unaffected"
            );
        }
        for uri in [
            format!("/documents/{hash}"),
            format!("/documents/{hash}/original"),
        ] {
            let (status, _, _) = send(&h, get_req(&uri)).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{uri}");
        }
        assert!(h.state.store.get(&hash).await.expect("get").is_some());
        assert!(h.state.blobs.contains(&key), "the original was removed");
        let (status, _, page) = send(&h, get_req("/trash")).await;
        assert_eq!(status, StatusCode::OK);
        assert!(page.contains(&format!("/trash/{hash}/restore")));
        assert!(page.contains(&format!("/trash/{hash}/delete")));
        assert!(page.contains("/trash/empty"));
        assert!(
            !page.contains(&other),
            "a live document is on the trash page"
        );
    }

    /// Restore brings the document back: it is reachable and listed again and
    /// the trash no longer lists it; an empty trash says so and offers no
    /// "empty" button.
    /// Disable: skip `meta.restore` in `trash_restore`.
    #[tokio::test(flavor = "multi_thread")]
    async fn restoring_a_document_brings_it_back() {
        let h = harness().await;
        let hash = seed(&h, b"restore me").await;
        let (_, _, page) = send(&h, get_req("/trash")).await;
        assert!(page.contains("Der Papierkorb ist leer."));
        assert!(!page.contains("/trash/empty"), "nothing to empty");

        send(&h, post_form(&format!("/documents/{hash}/delete"), "")).await;
        let (status, _, _) = send(&h, get_req(&format!("/documents/{hash}"))).await;
        assert_eq!(status, StatusCode::NOT_FOUND);

        let (status, loc, _) = send(&h, post_form(&format!("/trash/{hash}/restore"), "")).await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert_eq!(loc.as_deref(), Some(format!("/documents/{hash}").as_str()));
        let (status, _, _) = send(&h, get_req(&format!("/documents/{hash}"))).await;
        assert_eq!(status, StatusCode::OK);
        let (_, _, list) = send(&h, get_req("/documents")).await;
        assert!(list.contains(&hash));
        let (_, _, page) = send(&h, get_req("/trash")).await;
        assert!(!page.contains(&hash));
        assert!(page.contains("Der Papierkorb ist leer."));
    }

    /// The trash routes act on trashed documents only: on a live one they are
    /// 404 and nothing is removed or changed.
    /// Disable: make `Lifecycle::Trashed` admit live documents.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_trash_routes_refuse_live_documents() {
        let h = harness().await;
        let original = b"live and well";
        let hash = seed(&h, original).await;
        let key = ContentSha256::from_hex(&hash).expect("hex");
        h.state.blobs.put(&key, original).expect("put");
        for uri in [
            format!("/trash/{hash}/delete"),
            format!("/trash/{hash}/restore"),
        ] {
            let (status, _, _) = send(&h, post_form(&uri, "")).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{uri}");
        }
        assert!(h.state.store.get(&hash).await.expect("get").is_some());
        assert!(h.state.blobs.contains(&key));
        let (status, _, _) = send(&h, get_req(&format!("/documents/{hash}"))).await;
        assert_eq!(status, StatusCode::OK);
    }

    /// Deleting from the trash removes row, original and the trash row, and
    /// redirects to the trash.
    /// Disable: skip `store.delete` in `delete_document_and_original`, or drop
    /// the trash delete from `MetaStore::forget_document`.
    #[tokio::test(flavor = "multi_thread")]
    async fn deleting_from_the_trash_removes_the_document_for_good() {
        let h = harness().await;
        let original = b"gone for good";
        let hash = seed(&h, original).await;
        let key = ContentSha256::from_hex(&hash).expect("hex");
        h.state.blobs.put(&key, original).expect("put");
        send(&h, post_form(&format!("/documents/{hash}/delete"), "")).await;
        assert!(h.state.store.meta().is_trashed(&hash).await.expect("t"));

        let (status, loc, _) = send(&h, post_form(&format!("/trash/{hash}/delete"), "")).await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert_eq!(loc.as_deref(), Some("/trash"));
        assert!(h.state.store.get(&hash).await.expect("get").is_none());
        assert!(!h.state.blobs.contains(&key));
        assert!(h.state.store.meta().trashed().await.expect("t").is_empty());
    }

    /// The automatic purge deletes a document trashed `days` or more ago (the
    /// boundary included), keeps a more recent one and a live one, and with
    /// `days = 0` deletes nothing. Disable: compare with `<` instead of `<=`,
    /// or ignore the trash date.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_trash_is_purged_after_the_delay() {
        let h = harness().await;
        let now = 100 * DAY_MS;
        let old = seed(&h, b"trashed long ago").await;
        let edge = seed(&h, b"trashed exactly 30 days ago").await;
        let recent = seed(&h, b"trashed yesterday").await;
        let live = seed(&h, b"never trashed").await;
        let meta = h.state.store.meta();
        meta.trash(&old, 0, None).await.expect("old");
        meta.trash(&edge, now - 30 * DAY_MS, None)
            .await
            .expect("edge");
        meta.trash(&recent, now - DAY_MS, None)
            .await
            .expect("recent");

        assert_eq!(
            purge_trash(h.state.clone(), now, 0).await,
            0,
            "0 keeps the trash"
        );
        assert!(h.state.store.get(&old).await.expect("get").is_some());

        assert_eq!(purge_trash(h.state.clone(), now, 30).await, 2);
        for gone in [&old, &edge] {
            assert!(h.state.store.get(gone).await.expect("get").is_none());
        }
        for kept in [&recent, &live] {
            assert!(h.state.store.get(kept).await.expect("get").is_some());
        }
        assert!(meta.is_trashed(&recent).await.expect("t"));
        assert!(!meta.is_trashed(&live).await.expect("t"));
    }

    /// `PAPERLESS_EMPTY_TRASH_DELAY`: unset or blank is 30 days, a number is
    /// taken as days, `0` turns the purge off, anything else is refused.
    #[test]
    fn the_trash_delay_setting_parses() {
        assert_eq!(empty_trash_days(None), Ok(DEFAULT_EMPTY_TRASH_DAYS));
        assert_eq!(empty_trash_days(Some("  ")), Ok(DEFAULT_EMPTY_TRASH_DAYS));
        assert_eq!(empty_trash_days(Some("7")), Ok(7));
        assert_eq!(empty_trash_days(Some("0")), Ok(0));
        assert!(empty_trash_days(Some("30d")).is_err());
        assert!(empty_trash_days(Some("-1")).is_err());
        assert_eq!(purge_at(5, 0), None);
        assert_eq!(purge_at(5, 2), Some(5 + 2 * DAY_MS));
    }

    /// The trash page states the delay and when each document goes. Disable:
    /// leave `purge_on` empty.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_trash_page_shows_when_a_document_is_deleted() {
        let h = harness().await;
        let hash = seed(&h, b"shown in trash").await;
        h.state
            .store
            .meta()
            .trash(&hash, 0, None)
            .await
            .expect("trash");
        let (_, _, body) = send(&h, get_req("/trash")).await;
        assert!(body.contains("endgültig gelöscht werden: 30."), "{body}");
        assert!(
            body.contains(&format!(
                "endgültig gelöscht am {}",
                format_unix_ms(30 * DAY_MS)
            )),
            "{body}"
        );
    }

    /// Empty trash deletes every trashed document and leaves a live one alone.
    /// Disable: make `trash_empty` delete every listed document regardless of
    /// the trash, or stop after the first.
    #[tokio::test(flavor = "multi_thread")]
    async fn emptying_the_trash_deletes_every_trashed_document_only() {
        let h = harness().await;
        let a = seed(&h, b"trashed a").await;
        let b = seed(&h, b"trashed b").await;
        let live = seed(&h, b"not trashed").await;
        let meta = h.state.store.meta();
        meta.trash(&a, 1, None).await.expect("a");
        meta.trash(&b, 2, None).await.expect("b");

        let (status, loc, _) = send(&h, post_form("/trash/empty", "")).await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert_eq!(loc.as_deref(), Some("/trash"));
        for gone in [&a, &b] {
            assert!(h.state.store.get(gone).await.expect("get").is_none());
        }
        assert!(h.state.store.get(&live).await.expect("get").is_some());
        assert!(!meta.is_trashed(&live).await.expect("t"));
        assert!(meta.trashed().await.expect("t").is_empty());
    }

    /// The trash is scoped like the archive: a caller sees only its own
    /// customers' trashed documents, another customer's is 404 on restore and
    /// delete, and "empty trash" leaves it alone.
    /// Disable: use the unscoped rows in `trashed_rows`, or skip the customer
    /// check in `require_visible` for `Lifecycle::Trashed`.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_trash_is_scoped_to_the_callers_customers() {
        let h = harness_with(Some(POLICY)).await;
        let (k01, k02, _) = three_customers(&h).await;
        let meta = h.state.store.meta();
        meta.trash(&k01, 5, Some("a")).await.expect("k01");
        meta.trash(&k02, 6, None).await.expect("k02");

        let (_, _, page) = send(&h, as_role(get_req("/trash"), "paperless.k01")).await;
        assert!(page.contains(&format!("/trash/{k01}/restore")));
        assert!(!page.contains(&k02), "another customer's trash leaked");

        for uri in [
            format!("/trash/{k02}/restore"),
            format!("/trash/{k02}/delete"),
        ] {
            let (status, _, _) = send(&h, as_role(post_form(&uri, ""), "paperless.k01")).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{uri}");
        }
        assert!(meta.is_trashed(&k02).await.expect("t"), "still trashed");

        let (status, _, _) =
            send(&h, as_role(post_form("/trash/empty", ""), "paperless.k01")).await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert!(h.state.store.get(&k01).await.expect("get").is_none());
        assert!(h.state.store.get(&k02).await.expect("get").is_some());
        assert!(meta.is_trashed(&k02).await.expect("t"));

        let (_, _, page) = send(&h, as_role(get_req("/trash"), "paperless.admin")).await;
        assert!(
            page.contains(&format!("/trash/{k02}/restore")),
            "admin sees it"
        );
    }

    /// A restore or a permanent delete that waits for the document's lock while
    /// the document moves to another customer is refused with 404 and changes
    /// nothing: the access check runs under the lock.
    /// Disable: check access before taking the lock in `lock_visible`.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_trash_write_waiting_for_the_lock_honours_a_concurrent_move() {
        let h = harness_with(Some(POLICY)).await;
        let meta = h.state.store.meta();
        for route in ["restore", "delete"] {
            let hash = seed(&h, format!("trashed then moved {route}").as_bytes()).await;
            meta.set_customer(&hash, Some("K01"), 1).await.expect("k01");
            meta.trash(&hash, 1, None).await.expect("trash");
            let req = as_role(
                post_form(&format!("/trash/{hash}/{route}"), ""),
                "paperless.k01",
            );
            let (status, _) = send_while_moved(&h, &hash, req).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{route}: refused");
            assert!(
                h.state.store.get(&hash).await.expect("get").is_some(),
                "{route}: the document must still exist"
            );
            assert!(
                meta.is_trashed(&hash).await.expect("t"),
                "{route}: still in the trash"
            );
        }
    }

    /// A trashed document is not counted or listed on the other surfaces: the
    /// dashboard total and inbox count, the per-customer JSON and the desktop.
    /// Disable: drop the trash filter from the dashboard total, from
    /// `api::customer_documents` or from `ArchiveSource::visible_hashes`.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_trashed_document_is_left_out_of_counts_and_listings() {
        let h = harness_with(Some(POLICY)).await;
        let meta = h.state.store.meta();
        let live = seed(&h, b"counted").await;
        let trashed = seed(&h, b"not counted").await;
        for hash in [&live, &trashed] {
            meta.set_customer(hash, Some("K01"), 1).await.expect("k01");
        }
        let (_, _, before) = send(&h, as_role(get_req("/dashboard"), "paperless.k01")).await;
        assert!(
            before.contains("<span class=\"n\">2</span><span class=\"l\">Dokumente</span>"),
            "two documents counted before the move"
        );
        meta.trash(&trashed, 1, None).await.expect("trash");

        let (_, _, page) = send(&h, as_role(get_req("/dashboard"), "paperless.k01")).await;
        assert!(page.contains("<span class=\"n\">1</span><span class=\"l\">Dokument</span>"));
        assert!(page.contains("<span class=\"n\">1</span><span class=\"l\">zu prüfen</span>"));
        assert!(!page.contains(&trashed));

        let (_, _, body) = send(
            &h,
            as_role(get_req("/api/v1/customers/K01/documents"), "paperless.k01"),
        )
        .await;
        let v: serde_json::Value = serde_json::from_str(&body).expect("json");
        assert_eq!(v["total"], 1);
        assert_eq!(v["documents"][0]["hash"], live.as_str());

        let scope = Scope::All;
        let ctx = FolderCtx {
            state: &h.state,
            scope: &scope,
        };
        let folders = ArchiveSource.folders(ctx).await.expect("folders");
        assert_eq!(folders[0].key, "all");
        assert_eq!(folders[0].count, 1);
        let listing = ArchiveSource
            .listing(ctx, "all")
            .await
            .expect("listing")
            .expect("all folder");
        assert_eq!(listing.total, 1);
    }

    /// Uploading the bytes of a trashed document is refused with
    /// `IngestError::Trashed` and changes nothing (no original attached); a
    /// caller who cannot see the document still gets `Hidden`, so nothing leaks;
    /// a live duplicate is unaffected.
    /// Disable: drop the `is_trashed` check from the duplicate path in
    /// `ingest_for_customer`, or test it before `may_see`.
    #[tokio::test(flavor = "multi_thread")]
    async fn uploading_a_trashed_document_is_refused_and_leaks_nothing() {
        let h = harness_with(Some(POLICY)).await;
        let bytes = b"trashed duplicate bytes";
        let hash = seed(&h, bytes).await;
        let key = ContentSha256::from_hex(&hash).expect("hex");
        let meta = h.state.store.meta();
        meta.trash(&hash, 1, None).await.expect("trash");

        // Not an image: proves the bytes never reached the decoder or OCR.
        match ingest(&h.state, bytes.to_vec(), None, "image/png").await {
            Err(IngestError::Trashed) => {}
            other => panic!("expected Trashed, got {other:?}"),
        }
        assert!(
            IngestError::Trashed.to_string().contains("trash"),
            "the message names the trash"
        );
        assert!(!h.state.blobs.contains(&key), "an original was attached");

        // Filed under K02 and trashed: K01 is told nothing about it.
        meta.set_customer(&hash, Some("K02"), 1).await.expect("k02");
        let k01 = Scope::Customers(["K01".to_string()].into_iter().collect());
        match ingest_for_customer(
            &h.state,
            bytes.to_vec(),
            None,
            "image/png",
            Some("K01"),
            &k01,
            crate::state::OcrLang::default(),
        )
        .await
        {
            Err(IngestError::Hidden) => {}
            other => panic!("expected Hidden, got {other:?}"),
        }

        let live_bytes = b"live duplicate bytes";
        seed(&h, live_bytes).await;
        let outcome = ingest(&h.state, live_bytes.to_vec(), None, "image/png")
            .await
            .expect("ingest");
        assert!(
            matches!(outcome, IngestOutcome::Duplicate { .. }),
            "{outcome:?}"
        );
    }

    // ---- PDF uploads --------------------------------------------------------

    const PDF_IMAGE_W: i64 = 64;
    const PDF_IMAGE_H: i64 = 48;

    fn finish_pdf(
        mut doc: lopdf::Document,
        pages_id: lopdf::ObjectId,
        kids: Vec<lopdf::Object>,
    ) -> Vec<u8> {
        let count = kids.len() as i64;
        doc.objects.insert(
            pages_id,
            lopdf::Object::Dictionary(dictionary! {
                "Type" => "Pages",
                "Kids" => kids,
                "Count" => count,
            }),
        );
        let catalog_id = doc.add_object(dictionary! {
            "Type" => "Catalog",
            "Pages" => pages_id,
        });
        doc.trailer.set("Root", catalog_id);
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).expect("save in-memory PDF");
        bytes
    }

    /// A PDF whose every page is one unfiltered 64x48 `DeviceGray` image: a
    /// white page with a black block, small enough to recognize quickly.
    fn image_pdf(pages: usize) -> Vec<u8> {
        let mut grey = vec![255u8; (PDF_IMAGE_W * PDF_IMAGE_H) as usize];
        for y in 10..20 {
            for x in 8..28 {
                grey[(y * PDF_IMAGE_W + x) as usize] = 0;
            }
        }
        let mut doc = lopdf::Document::new();
        let pages_id = doc.new_object_id();
        let mut kids = Vec::new();
        for _ in 0..pages {
            let image_id = doc.add_object(lopdf::Stream::new(
                dictionary! {
                    "Type" => "XObject",
                    "Subtype" => "Image",
                    "Width" => PDF_IMAGE_W,
                    "Height" => PDF_IMAGE_H,
                    "ColorSpace" => "DeviceGray",
                    "BitsPerComponent" => 8,
                },
                grey.clone(),
            ));
            let resources_id = doc.add_object(dictionary! {
                "XObject" => dictionary! { "Im0" => image_id },
            });
            let page_id = doc.add_object(dictionary! {
                "Type" => "Page",
                "Parent" => pages_id,
                "Resources" => resources_id,
                "MediaBox" => vec![0.into(), 0.into(), PDF_IMAGE_W.into(), PDF_IMAGE_H.into()],
            });
            kids.push(page_id.into());
        }
        finish_pdf(doc, pages_id, kids)
    }

    /// A one-page born-digital PDF: `text` drawn with a standard font, no image.
    fn text_pdf(text: &str) -> Vec<u8> {
        use lopdf::content::{Content, Operation};
        let mut doc = lopdf::Document::new();
        let pages_id = doc.new_object_id();
        let font_id = doc.add_object(dictionary! {
            "Type" => "Font",
            "Subtype" => "Type1",
            "BaseFont" => "Helvetica",
            "Encoding" => "WinAnsiEncoding",
        });
        let resources_id = doc.add_object(dictionary! {
            "Font" => dictionary! { "F1" => font_id },
        });
        let content = Content {
            operations: vec![
                Operation::new("BT", vec![]),
                Operation::new("Tf", vec!["F1".into(), 24.into()]),
                Operation::new("Td", vec![72.into(), 700.into()]),
                Operation::new("Tj", vec![lopdf::Object::string_literal(text)]),
                Operation::new("ET", vec![]),
            ],
        };
        let content_id = doc.add_object(lopdf::Stream::new(
            dictionary! {},
            content.encode().expect("encode content"),
        ));
        let page_id = doc.add_object(dictionary! {
            "Type" => "Page",
            "Parent" => pages_id,
            "Contents" => content_id,
            "Resources" => resources_id,
            "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
        });
        finish_pdf(doc, pages_id, vec![page_id.into()])
    }

    /// A PDF of `pages` empty pages.
    fn blank_pdf(pages: usize) -> Vec<u8> {
        let mut doc = lopdf::Document::new();
        let pages_id = doc.new_object_id();
        let kids = (0..pages)
            .map(|_| {
                doc.add_object(dictionary! {
                    "Type" => "Page",
                    "Parent" => pages_id,
                    "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
                })
                .into()
            })
            .collect();
        finish_pdf(doc, pages_id, kids)
    }

    /// A two-page scanned PDF uploaded through the real route: stored with its
    /// page count and `application/pdf`, served back byte for byte, previewed
    /// from its first page's image, and rebuilt as a two-page archive PDF.
    /// Disable: leave `into_bytes` on `application/octet-stream`, or build the
    /// archive PDF from `ir.pages[0]` only.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_scanned_pdf_upload_is_stored_previewed_and_rebuilt_per_page() {
        let h = harness().await;
        let pdf = image_pdf(2);
        let (status, location, body) = send_upload(&h, None, upload_req(&pdf, None)).await;
        assert_eq!(status, StatusCode::SEE_OTHER, "upload refused: {body}");
        let hash = location
            .and_then(|l| l.strip_prefix("/documents/").map(str::to_string))
            .expect("redirect to the new document");

        let row = h.state.store.get(&hash).await.expect("get").expect("row");
        assert_eq!(row.page_count, 2);
        assert_eq!(row.mime, "application/pdf");

        let (status, _, page) = send(&h, get_req(&format!("/documents/{hash}"))).await;
        assert_eq!(status, StatusCode::OK);
        assert!(page.contains(&format!("src=\"/documents/{hash}/preview\"")));

        let (status, headers, body) =
            send_raw(&h, get_req(&format!("/documents/{hash}/original"))).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers[header::CONTENT_TYPE], "application/pdf");
        assert!(body == pdf, "the original differs from the upload");

        let (status, headers, body) =
            send_raw(&h, get_req(&format!("/documents/{hash}/preview"))).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers[header::CONTENT_TYPE], "image/png");
        assert!(body.starts_with(b"\x89PNG"), "the preview is not a PNG");

        let (status, _, archive) =
            send_raw(&h, get_req(&format!("/documents/{hash}/archive.pdf"))).await;
        assert_eq!(status, StatusCode::OK);
        assert!(archive.starts_with(b"%PDF-"));
        let rebuilt = lopdf::Document::load_mem(&archive).expect("reload archive pdf");
        assert_eq!(rebuilt.get_pages().len(), 2);
        // Rebuilt at 300 dpi, a 64 px page is about 15 pt wide; the original
        // page is 64 pt wide, so a pass-through would fail this.
        let (width_pt, _) = tesseract_ocr_pdf::page_media_box_points(&archive, 1)
            .expect("rebuilt page has a media box");
        assert!(
            width_pt < 30.0,
            "a PDF whose pages all have images is rebuilt, not passed through ({width_pt} pt)"
        );
    }

    /// A born-digital PDF keeps its text layer as the document text, has no
    /// preview (the route says 422 and the page shows a note instead of a
    /// broken image), and its archive PDF is the original with its text.
    /// Disable: drop the `preview_available` branch in `document.html`, or
    /// rebuild the archive PDF without checking that every page has an image.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_born_digital_pdf_uses_its_text_and_has_no_preview() {
        let h = harness().await;
        let pdf = text_pdf("Hello archive invoice 42");
        let outcome = ingest(
            &h.state,
            pdf.clone(),
            Some("digital.pdf".into()),
            "application/pdf",
        )
        .await
        .expect("ingest");
        let IngestOutcome::Stored {
            hash_hex: hash,
            page_count,
            ..
        } = outcome
        else {
            panic!("must be stored, got {outcome:?}");
        };
        assert_eq!(page_count, 1);
        let row = h.state.store.get(&hash).await.expect("get").expect("row");
        let text = tesseract_paperless::render::plain_text(&row.doc_ir().expect("ir"));
        assert!(text.contains("invoice"), "text layer lost: {text:?}");

        let (status, _, _) = send_raw(&h, get_req(&format!("/documents/{hash}/preview"))).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        let (status, _, page) = send(&h, get_req(&format!("/documents/{hash}"))).await;
        assert_eq!(status, StatusCode::OK);
        assert!(page.contains("preview-missing"), "no note on the page");
        assert!(
            !page.contains(&format!("src=\"/documents/{hash}/preview\"")),
            "the page links a preview the route refuses"
        );

        let (status, _, archive) =
            send_raw(&h, get_req(&format!("/documents/{hash}/archive.pdf"))).await;
        assert_eq!(status, StatusCode::OK);
        assert!(archive.starts_with(b"%PDF-"));
        assert_eq!(
            lopdf::Document::load_mem(&archive)
                .expect("reload")
                .get_pages()
                .len(),
            1
        );
        let layer = tesseract_ocr_pdf::extract_text_layer(&archive).expect("text layer");
        assert!(
            layer[0].as_deref().is_some_and(|t| t.contains("invoice")),
            "the original's text did not survive: {layer:?}"
        );
    }

    /// A PDF over the page limit is refused, with a message that names the
    /// limit, before anything is stored.
    /// Disable: remove the `MAX_PDF_PAGES` check in `recognize_pdf`.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_pdf_over_the_page_limit_is_refused_and_nothing_is_stored() {
        let h = harness().await;
        let pdf = blank_pdf(crate::ingest::MAX_PDF_PAGES + 1);
        match ingest(&h.state, pdf.clone(), None, "application/pdf").await {
            Err(IngestError::TooManyPages { pages, max }) => {
                assert_eq!(pages, crate::ingest::MAX_PDF_PAGES + 1);
                assert_eq!(max, crate::ingest::MAX_PDF_PAGES);
            }
            other => panic!("expected TooManyPages, got {other:?}"),
        }
        let (_, _, body) = send_upload(&h, None, upload_req(&pdf, None)).await;
        assert!(
            body.contains(&format!("at most {} pages", crate::ingest::MAX_PDF_PAGES)),
            "the upload page does not explain the refusal"
        );
        assert_eq!(h.state.store.count().await.expect("count"), 0);
        assert_eq!(blob_files(&h), 0);
    }

    /// Only the exact `application/pdf` joins the plain image types.
    #[test]
    fn download_mime_passes_pdf_through_exactly() {
        assert_eq!(download_mime("application/pdf"), "application/pdf");
        for other in [
            "application/pdf; x=y",
            "Application/PDF",
            "application/pdfx",
        ] {
            assert_eq!(download_mime(other), "application/octet-stream", "{other}");
        }
    }

    // ---- storage paths and custom fields ------------------------------------

    /// A storage path made on `/attributes` can be chosen on a document, and the
    /// document page shows the path filled in from the document's details.
    /// Disable: drop the `set_document_path` call in `document_storage_path`.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_storage_path_is_created_chosen_and_rendered() {
        let h = harness().await;
        let hash = seed(&h, b"path doc").await;
        let (status, loc, _) = send(
            &h,
            post_form(
                "/attributes/storage-paths",
                "name=Jahresordner&template=%7Bcreated_year%7D%2F%7Btitle%7D",
            ),
        )
        .await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert_eq!(loc.as_deref(), Some("/attributes"));
        let meta = h.state.store.meta();
        let path = meta.storage_paths().await.expect("paths")[0].clone();
        meta.set_details(&hash, Some("Stromrechnung"), Some("2025-03-04"), None, 1)
            .await
            .expect("details");

        let (status, _, _) = send(
            &h,
            post_form(
                &format!("/documents/{hash}/storage-path"),
                &format!("path_id={}", path.path_id),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert_eq!(meta.path_of(&hash).await.expect("path"), Some(path.path_id));
        let (_, _, page) = send(&h, get_req(&format!("/documents/{hash}"))).await;
        assert!(page.contains("<code>2025/Stromrechnung</code>"), "{page}");

        // A blank choice clears it.
        send(
            &h,
            post_form(&format!("/documents/{hash}/storage-path"), "path_id="),
        )
        .await;
        assert_eq!(meta.path_of(&hash).await.expect("path"), None);
    }

    /// A template with an unknown placeholder is refused and nothing is stored.
    /// Disable: skip `check_template` in `create_storage_path`.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_bad_template_is_refused() {
        let h = harness().await;
        let (status, _, _) = send(
            &h,
            post_form(
                "/attributes/storage-paths",
                "name=Kaputt&template=%7Bno_such_thing%7D",
            ),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(h
            .state
            .store
            .meta()
            .storage_paths()
            .await
            .expect("paths")
            .is_empty());
    }

    /// Field values are checked against the field type, all before any is
    /// written: one bad value in the form stores none of them.
    /// Disable: write each value as it is checked.
    #[tokio::test(flavor = "multi_thread")]
    async fn custom_field_values_are_checked_before_any_is_written() {
        let h = harness().await;
        let hash = seed(&h, b"fields doc").await;
        for body in [
            "name=Betrag&data_type=monetary",
            "name=Faellig&data_type=date",
        ] {
            let (status, _, _) = send(&h, post_form("/attributes/custom-fields", body)).await;
            assert_eq!(status, StatusCode::SEE_OTHER, "{body}");
        }
        let meta = h.state.store.meta();
        let fields = meta.custom_fields().await.expect("fields");
        let id = |name: &str| fields.iter().find(|f| f.name == name).expect(name).field_id;
        let (amount, due) = (id("Betrag"), id("Faellig"));
        let uri = format!("/documents/{hash}/fields");

        // The amount is valid, the date is not: nothing is written.
        let (status, _, _) = send(
            &h,
            post_form(
                &uri,
                &format!("field_{amount}=12%2C50&field_{due}=31.02.2025"),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(meta.values_for(&hash).await.expect("values").is_empty());

        let (status, _, _) = send(
            &h,
            post_form(
                &uri,
                &format!("field_{amount}=12%2C50&field_{due}=2025-03-31"),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        let mut values: Vec<(u32, String)> = meta
            .values_for(&hash)
            .await
            .expect("values")
            .into_iter()
            .map(|v| (v.field_id, v.value))
            .collect();
        values.sort();
        assert_eq!(
            values,
            vec![
                (amount, "EUR12.50".to_string()),
                (due, "2025-03-31".to_string())
            ]
        );

        // An unknown field id is a 404.
        let (status, _, _) = send(&h, post_form(&uri, "field_999=x")).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }

    /// A scoped caller cannot set a storage path or field values on another
    /// customer's document; it gets the same 404 as for a missing hash.
    /// Disable: drop `lock_visible` from `document_fields`.
    #[tokio::test(flavor = "multi_thread")]
    async fn storage_path_and_fields_respect_customer_scope() {
        let h = harness_with(Some(POLICY)).await;
        let (_, k02, _) = three_customers(&h).await;
        let meta = h.state.store.meta();
        let path = meta
            .create_storage_path("P", "{title}", 1)
            .await
            .expect("path");
        let field = meta
            .create_custom_field("F", FieldType::Text, 1)
            .await
            .expect("field");
        for req in [
            post_form(
                &format!("/documents/{k02}/storage-path"),
                &format!("path_id={}", path.path_id),
            ),
            post_form(
                &format!("/documents/{k02}/fields"),
                &format!("field_{}=x", field.field_id),
            ),
        ] {
            let (status, _, _) = send(&h, as_role(req, "paperless.k01")).await;
            assert_eq!(status, StatusCode::NOT_FOUND);
        }
        assert_eq!(meta.path_of(&k02).await.expect("path"), None);
        assert!(meta.values_for(&k02).await.expect("values").is_empty());
    }

    /// The attributes page counts only documents the caller may see.
    /// Disable: drop the `visible.contains` filter in `attributes_page`.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_attributes_page_counts_only_visible_documents() {
        let h = harness_with(Some(POLICY)).await;
        let (k01, k02, _) = three_customers(&h).await;
        let meta = h.state.store.meta();
        let path = meta
            .create_storage_path("Ablage", "{title}", 1)
            .await
            .expect("path");
        meta.set_document_path(&[k01.clone(), k02.clone()], Some(path.path_id), 1)
            .await
            .expect("assign");
        let (_, _, body) = send(&h, as_role(get_req("/attributes"), "paperless.k01")).await;
        assert!(body.contains("Ablage"), "{body}");
        assert!(body.contains("1 Dokument<"), "{body}");
        let (_, _, body) = send(&h, as_role(get_req("/attributes"), "paperless.admin")).await;
        assert!(body.contains("2 Dokumente<"), "{body}");
    }

    // ---- saved views management ---------------------------------------------

    /// The owner renames a view and sets its flags on `/views`; another
    /// signed-in caller gets a 404 for the same id and changes nothing.
    /// Disable: pass `None` as the owner in `view_update`.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_saved_view_is_managed_only_by_its_owner() {
        let h = harness().await;
        let v = h
            .state
            .store
            .meta()
            .add_saved_view(Some("oidc:anna"), "Alt", "tags=1", 1)
            .await
            .expect("view");
        let uri = format!("/views/{}", v.view_id);
        let (status, _, _) = send(
            &h,
            as_subject(post_form(&uri, "name=Fremd&on_dashboard=on"), "oidc:bert"),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let (status, loc, _) = send(
            &h,
            as_subject(
                post_form(&uri, "name=Rechnungen&in_sidebar=on"),
                "oidc:anna",
            ),
        )
        .await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert_eq!(loc.as_deref(), Some("/views"));
        let got = h
            .state
            .store
            .meta()
            .saved_view(v.view_id)
            .await
            .expect("read")
            .expect("row");
        assert_eq!(got.name, "Rechnungen");
        assert!(got.in_sidebar && !got.on_dashboard);

        // The page lists the owner's view and not to anyone else.
        let (_, _, page) = send(&h, as_subject(get_req("/views"), "oidc:anna")).await;
        assert!(page.contains("Rechnungen"), "{page}");
        let (_, _, page) = send(&h, as_subject(get_req("/views"), "oidc:bert")).await;
        assert!(!page.contains("Rechnungen"));
    }

    /// A view marked for the menu is listed in every page's menu for its
    /// owner, and an unmarked one is not, in both the side menu and the
    /// compact navigation. Disable: drop the `in_sidebar` filter in
    /// `sidebar::load`, or the loop in the compact navigation.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_view_marked_for_the_menu_is_in_the_menu() {
        let h = harness().await;
        let meta = h.state.store.meta();
        let shown = meta
            .add_saved_view(Some("oidc:anna"), "Steuer", "", 1)
            .await
            .expect("shown");
        meta.update_saved_view(Some("oidc:anna"), shown.view_id, "Steuer", false, true)
            .await
            .expect("update");
        let hidden = meta
            .add_saved_view(Some("oidc:anna"), "Versteckt", "", 2)
            .await
            .expect("hidden");
        // `/documents` also lists every saved view in its own block, so the
        // menu is told apart by its own markup.
        let menu = |id: u64| format!("<li class=\"sub\"><a href=\"/views/{id}\">");
        let (_, _, page) = send(&h, as_subject(get_req("/documents"), "oidc:anna")).await;
        assert!(
            page.contains(&format!("{}Steuer</a>", menu(shown.view_id))),
            "{page}"
        );
        assert!(!page.contains(&menu(hidden.view_id)));
        // The compact navigation, shown instead of the side menu on phones,
        // carries the same shortcut.
        let compact = nav_text(&page, "<nav class=\"topnav-links\"");
        let link = |id: u64| format!("<a class=\"sub\" href=\"/views/{id}\">");
        assert!(
            compact.contains(&format!("{}Steuer</a>", link(shown.view_id))),
            "{compact}"
        );
        assert!(!compact.contains(&link(hidden.view_id)));
        let (_, _, page) = send(&h, as_subject(get_req("/documents"), "oidc:bert")).await;
        assert!(!page.contains(&menu(shown.view_id)));
        assert!(!page.contains(&link(shown.view_id)));
    }

    /// A view marked for the dashboard shows the documents opening it would
    /// show: here, only the tagged one.
    /// Disable: build the widget from every visible row, ignoring the filter.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_dashboard_widget_lists_the_views_documents() {
        let h = harness().await;
        let tagged = seed(&h, b"widget tagged").await;
        let other = seed(&h, b"widget other").await;
        let meta = h.state.store.meta();
        let tag = meta
            .create_definition(MetaKind::Tag, "Strom", 1)
            .await
            .expect("tag")
            .definition_id;
        meta.assign(&tagged, MetaKind::Tag, tag, Source::Manual, 1)
            .await
            .expect("assign");
        let v = meta
            .add_saved_view(None, "Stromrechnungen", &format!("tags={tag}"), 1)
            .await
            .expect("view");
        let (_, _, page) = send(&h, get_req("/dashboard")).await;
        assert!(
            !page.contains("Stromrechnungen"),
            "not on the dashboard yet"
        );
        meta.update_saved_view(None, v.view_id, "Stromrechnungen", true, false)
            .await
            .expect("update");
        let (_, _, page) = send(&h, get_req("/dashboard")).await;
        assert!(page.contains("Stromrechnungen"), "{page}");
        // The inbox card links with `?from=inbox`; the widget links plainly.
        assert!(
            page.contains(&format!("href=\"/documents/{tagged}\"")),
            "{page}"
        );
        assert!(!page.contains(&format!("href=\"/documents/{other}\"")));
    }

    // ---- tasks --------------------------------------------------------------

    /// An upload answers at once with its task; the task page forwards to the
    /// document once the ingest is done, and the task list shows it. Bytes the
    /// archive already holds take the duplicate path, so no recognition runs.
    /// Disable: redirect `upload` straight to the document (no task), or let
    /// `task_page` render a finished task instead of forwarding.
    #[tokio::test(flavor = "multi_thread")]
    async fn an_upload_becomes_a_task_that_forwards_to_its_document() {
        let h = harness().await;
        let hash = seed(&h, b"held scan").await;
        let (status, location, _) = send(&h, upload_req(b"held scan", None)).await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        let id: u64 = location
            .as_deref()
            .and_then(|l| l.strip_prefix("/tasks/"))
            .and_then(|n| n.parse().ok())
            .expect("redirect to the task");
        wait_for_task(&h, id).await;
        let (status, location, _) = send(&h, get_req(&format!("/tasks/{id}"))).await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert_eq!(
            location.as_deref(),
            Some(format!("/documents/{hash}").as_str())
        );
        let (status, _, list) = send(&h, get_req("/tasks")).await;
        assert_eq!(status, StatusCode::OK);
        assert!(list.contains("f.png"), "the task is listed");
        assert!(
            list.contains(&format!("/documents/{hash}")),
            "with its document"
        );
    }

    /// An upload that stores a new document records a "created" history
    /// event, written by the upload task once the ingest is done.
    /// Disable: drop the `record` call in `upload`'s task.
    #[tokio::test(flavor = "multi_thread")]
    async fn an_uploaded_document_gets_a_created_event() {
        let h = harness().await;
        let (status, location, _) = send(&h, upload_req(&page_bytes(), None)).await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        let id: u64 = location
            .as_deref()
            .and_then(|l| l.strip_prefix("/tasks/"))
            .and_then(|n| n.parse().ok())
            .expect("redirect to the task");
        wait_for_task(&h, id).await;
        let (_, location, _) = send(&h, get_req(&format!("/tasks/{id}"))).await;
        let hash = location
            .as_deref()
            .and_then(|l| l.strip_prefix("/documents/"))
            .expect("the task forwards to its document")
            .to_string();
        let events = h
            .state
            .store
            .meta()
            .history_for(&hash)
            .await
            .expect("history");
        assert_eq!(
            events
                .iter()
                .map(|e| (e.action, e.detail.as_str()))
                .collect::<Vec<_>>(),
            vec![(HistoryAction::Created, "f.png")]
        );
    }

    /// A failed task stays on its page with the reason, and can be dismissed.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_failed_task_shows_why_and_can_be_dismissed() {
        let h = harness_with(Some(POLICY)).await;
        let (_, _, _) = three_customers(&h).await;
        let (status, location, body) = send_upload(
            &h,
            Some("paperless.k01"),
            upload_req(b"k02 document", Some("K01")),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{location:?}");
        assert!(body.contains("filed under a customer you cannot see"));
        let id = h.state.tasks.visible(&crate::customers::Scope::All)[0].id;
        let (status, location, _) = send(
            &h,
            as_role(
                post_form(&format!("/tasks/{id}/dismiss"), ""),
                "paperless.k01",
            ),
        )
        .await;
        assert_eq!(
            (status, location.as_deref()),
            (StatusCode::SEE_OTHER, Some("/tasks"))
        );
        assert!(h
            .state
            .tasks
            .visible(&crate::customers::Scope::All)
            .is_empty());
    }

    /// Another customer's task is the same 404 as an unknown one, is not
    /// listed, and cannot be dismissed. Disable: look tasks up with
    /// `Scope::All` in `task_page`.
    #[tokio::test(flavor = "multi_thread")]
    async fn another_customers_task_is_not_found() {
        let h = harness_with(Some(POLICY)).await;
        let foreign = h
            .state
            .tasks
            .start("k02 scan.png".into(), Some("K02".into()), 1);
        h.state.tasks.finish(
            foreign,
            TaskStatus::Failed {
                message: "x".into(),
            },
            2,
        );
        let (status, _, _) = send(
            &h,
            as_role(get_req(&format!("/tasks/{foreign}")), "paperless.k01"),
        )
        .await;
        let (unknown, _, _) = send(&h, as_role(get_req("/tasks/999"), "paperless.k01")).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(status, unknown);
        let (_, _, list) = send(&h, as_role(get_req("/tasks"), "paperless.k01")).await;
        assert!(
            !list.contains("k02 scan.png"),
            "another customer's task leaked"
        );
        let (status, _, _) = send(
            &h,
            as_role(
                post_form(&format!("/tasks/{foreign}/dismiss"), ""),
                "paperless.k01",
            ),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert!(h
            .state
            .tasks
            .get(foreign, &crate::customers::Scope::All)
            .is_some());
        let (_, _, admin) = send(&h, as_role(get_req("/tasks"), "paperless.admin")).await;
        assert!(admin.contains("k02 scan.png"));
    }

    // ---- bulk edit ----------------------------------------------------------

    fn bulk_body(hashes: &[&str], rest: &str) -> String {
        let mut parts: Vec<String> = hashes.iter().map(|h| format!("hash={h}")).collect();
        parts.push(rest.to_string());
        parts.join("&")
    }

    /// The parser refuses before anything is locked: no selection, a bad
    /// hash, a missing target, an unknown action, a return address that
    /// leaves `/documents`. Duplicates collapse and the hashes come out
    /// sorted, the lock order.
    #[test]
    fn parse_bulk_checks_every_field_first() {
        let a = "a".repeat(64);
        let b = "b".repeat(64);
        let ok = parse_bulk(
            bulk_body(
                &[&b, &a, &b],
                "action=assign&target=tag:3&back=tags%3D1%2C2%26page%3D2",
            )
            .as_bytes(),
        )
        .expect("valid");
        assert_eq!(ok.hashes, vec![a.clone(), b.clone()]);
        assert_eq!(ok.action, BulkAction::Assign(MetaKind::Tag, 3));
        assert_eq!(ok.back, "/documents?tags=1,2&page=2");
        let trash = parse_bulk(bulk_body(&[&a], "action=trash").as_bytes()).expect("trash");
        assert_eq!(
            (trash.action, trash.back.as_str()),
            (BulkAction::Trash, "/documents")
        );
        for bad in [
            "action=trash".to_string(),
            bulk_body(&["nothex"], "action=trash"),
            bulk_body(&[&a.to_uppercase()], "action=trash"),
            bulk_body(&[&a], "action=assign"),
            bulk_body(&[&a], "action=remove&target=folder:1"),
            bulk_body(&[&a], "action=remove&target=tag:x"),
            bulk_body(&[&a], "action=rename&target=tag:1"),
            bulk_body(&[&a], "action=trash&back=%2F%2Fevil.example"),
            bulk_body(&[&a], "action=trash&back=x%0D%0ALocation:%20/"),
        ] {
            assert!(parse_bulk(bad.as_bytes()).is_err(), "accepted {bad}");
        }
        let many: Vec<String> = (0..=BULK_MAX).map(|i| format!("{i:064x}")).collect();
        let many: Vec<&str> = many.iter().map(String::as_str).collect();
        assert!(parse_bulk(bulk_body(&many, "action=trash").as_bytes()).is_err());
    }

    /// Bulk assign through HTTP: every selected document gets the
    /// correspondent, an unselected one keeps its own, and the redirect keeps
    /// the list's query. Disable: assign only `req.hashes[0]`.
    #[tokio::test(flavor = "multi_thread")]
    async fn bulk_assign_files_every_selected_document() {
        let h = harness().await;
        let (d1, d2, d3) = (
            seed(&h, b"b1").await,
            seed(&h, b"b2").await,
            seed(&h, b"b3").await,
        );
        let meta = h.state.store.meta();
        meta.create_definition(MetaKind::Correspondent, "Old", 1)
            .await
            .expect("old");
        meta.create_definition(MetaKind::Correspondent, "New", 1)
            .await
            .expect("new");
        meta.assign(&d3, MetaKind::Correspondent, 0, Source::Manual, 1)
            .await
            .expect("d3");
        let (status, loc, _) = send(
            &h,
            post_form(
                "/documents/bulk",
                &bulk_body(
                    &[&d1, &d2],
                    "action=assign&target=correspondent:1&back=q%3Dstrom%26page%3D2",
                ),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert_eq!(loc.as_deref(), Some("/documents?q=strom&page=2"));
        let corr = |rows: Vec<AssignmentRow>| -> Vec<u32> {
            rows.into_iter()
                .filter(|r| r.kind == MetaKind::Correspondent)
                .map(|r| r.definition_id)
                .collect()
        };
        assert_eq!(corr(meta.assignments_for(&d1).await.expect("d1")), vec![1]);
        assert_eq!(corr(meta.assignments_for(&d2).await.expect("d2")), vec![1]);
        assert_eq!(
            corr(meta.assignments_for(&d3).await.expect("d3")),
            vec![0],
            "not selected"
        );
    }

    /// Bulk remove and bulk trash. Disable: map `remove` to `Assign`.
    #[tokio::test(flavor = "multi_thread")]
    async fn bulk_remove_and_trash() {
        let h = harness().await;
        let (d1, d2) = (seed(&h, b"r1").await, seed(&h, b"r2").await);
        let meta = h.state.store.meta();
        meta.create_definition(MetaKind::Tag, "Strom", 1)
            .await
            .expect("tag");
        for d in [&d1, &d2] {
            meta.assign(d, MetaKind::Tag, 0, Source::Manual, 1)
                .await
                .expect("tag");
        }
        let (status, _, _) = send(
            &h,
            post_form(
                "/documents/bulk",
                &bulk_body(&[&d1, &d2], "action=remove&target=tag:0"),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert!(meta.all_assignments().await.expect("all").is_empty());
        let (status, _, _) = send(
            &h,
            post_form("/documents/bulk", &bulk_body(&[&d1, &d2], "action=trash")),
        )
        .await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        assert!(meta.is_trashed(&d1).await.expect("d1") && meta.is_trashed(&d2).await.expect("d2"));
        // A trashed document is not live: a second bulk edit naming it is a 404.
        let (status, _, _) = send(
            &h,
            post_form("/documents/bulk", &bulk_body(&[&d1], "action=trash")),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }

    /// Under a customer policy, one document of another customer in the
    /// selection refuses the whole batch with the 404 a single action gives,
    /// and the caller's own document is not changed either.
    /// Disable: skip `lock_visible` in `documents_bulk` (the foreign
    /// document is filed), or check after writing (the own one is filed).
    #[tokio::test(flavor = "multi_thread")]
    async fn bulk_edit_with_a_foreign_document_changes_nothing() {
        let h = harness_with(Some(POLICY)).await;
        let (k01, k02, _) = three_customers(&h).await;
        let meta = h.state.store.meta();
        meta.create_definition(MetaKind::Tag, "Strom", 1)
            .await
            .expect("tag");
        let (status, _, _) = send(
            &h,
            as_role(
                post_form(
                    "/documents/bulk",
                    &bulk_body(&[&k01, &k02], "action=assign&target=tag:0"),
                ),
                "paperless.k01",
            ),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert!(meta.all_assignments().await.expect("all").is_empty());
        let (status, _, _) = send(
            &h,
            as_role(
                post_form(
                    "/documents/bulk",
                    &bulk_body(&[&k01], "action=assign&target=tag:0"),
                ),
                "paperless.k01",
            ),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::SEE_OTHER,
            "its own document alone is allowed"
        );
        assert_eq!(meta.assignments_for(&k01).await.expect("k01").len(), 1);
    }

    /// The list offers the bulk form and a checkbox per document; the inbox
    /// offers neither. Retired definitions are not offered.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_list_offers_bulk_edit() {
        let h = harness().await;
        let d = seed(&h, b"l1").await;
        let meta = h.state.store.meta();
        meta.create_definition(MetaKind::Tag, "Aktiv", 1)
            .await
            .expect("a");
        meta.create_definition(MetaKind::Tag, "Alt", 1)
            .await
            .expect("b");
        meta.retire_definition(MetaKind::Tag, 1)
            .await
            .expect("retire");
        let (_, _, list) = send(&h, get_req("/documents")).await;
        assert!(list.contains(r#"action="/documents/bulk""#), "no bulk form");
        assert!(list.contains(&format!(r#"form="bulk" name="hash" value="{d}""#)));
        assert!(list.contains(r#"value="tag:0""#));
        assert!(
            !list.contains(r#"value="tag:1""#),
            "a retired tag is offered"
        );
        let (_, _, inbox) = send(&h, get_req("/inbox")).await;
        assert!(
            !inbox.contains("/documents/bulk"),
            "the inbox has no bulk edit"
        );
    }

    // ---- the collection API (RPT-DOCSTORE A1) ---------------------------------

    const POLICY_V2: &str = r#"{"version": 2, "grants": [
        {"org": "o1", "role_key": "paperless.k01", "collection": "archive", "customers": ["K01"]},
        {"org": "o1", "role_key": "paperless.admin", "collection": "archive", "customers": "*"},
        {"org": "o1", "role_key": "sm.k01", "collection": "contract", "access": "write", "customers": ["K01"]},
        {"org": "o1", "role_key": "reader", "collection": "docs", "access": "read", "customers": "*"},
        {"org": "o1", "role_key": "operator", "collection": "docs", "access": "write", "customers": "*"}
    ]}"#;

    /// Seed a document into `collection` under `customer`; returns its hash.
    async fn seed_in(
        h: &Harness,
        name: &[u8],
        collection: Collection,
        customer: Option<&str>,
    ) -> String {
        let hash = seed(h, name).await;
        let meta = h.state.store.meta();
        meta.set_customer(&hash, customer, 1)
            .await
            .expect("customer");
        meta.set_collection(&hash, collection, 1)
            .await
            .expect("collection");
        hash
    }

    fn collection_upload(uri: &str, bytes: &[u8], customer: Option<&str>) -> Request<Body> {
        let mut req = upload_req(bytes, customer);
        *req.uri_mut() = uri.parse().expect("uri");
        req
    }

    /// T-A1a: a contract is read only by a grant on that collection AND that
    /// customer. An archive grant on the same customer, even `*`, reaches no
    /// contract; a docs reader reaches docs only.
    /// Disable: drop the `*c == collection` filter in `api_collections::readable`,
    /// or answer `original` without the collection check.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_contract_is_read_only_by_its_collection_grant_and_customer() {
        let h = harness_with(Some(POLICY_V2)).await;
        let c01 = seed_in(&h, b"contract k01", Collection::Contract, Some("K01")).await;
        let c02 = seed_in(&h, b"contract k02", Collection::Contract, Some("K02")).await;
        let doc = seed_in(&h, b"how-to", Collection::Docs, None).await;

        let (status, _, body) = send(
            &h,
            as_role(get_req("/api/v1/collections/contract/documents"), "sm.k01"),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let v: serde_json::Value = serde_json::from_str(&body).expect("json");
        assert_eq!(v["total"], 1);
        assert_eq!(v["documents"][0]["hash"], c01.as_str());
        assert!(!body.contains(&c02) && !body.contains(&doc));

        for (uri, role) in [
            (
                format!("/api/v1/collections/contract/documents/{c02}/original"),
                "sm.k01",
            ),
            (
                format!("/api/v1/collections/contract/documents/{c01}/original"),
                "paperless.admin",
            ),
            (
                format!("/api/v1/collections/contract/documents/{c01}/original"),
                "reader",
            ),
            (
                format!("/api/v1/collections/docs/documents/{c01}/original"),
                "reader",
            ),
        ] {
            let (status, _, _) = send(&h, as_role(get_req(&uri), role)).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{role} {uri}");
        }
        let (status, _, _) = send(
            &h,
            as_role(
                get_req(&format!(
                    "/api/v1/collections/contract/documents/{c01}/original"
                )),
                "sm.k01",
            ),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND, "seeded without an original");

        for role in ["paperless.admin", "reader", "paperless.k01"] {
            let (_, _, body) = send(
                &h,
                as_role(get_req("/api/v1/collections/contract/documents"), role),
            )
            .await;
            let v: serde_json::Value = serde_json::from_str(&body).expect("json");
            assert_eq!(v["total"], 0, "{role} sees no contract: {body}");
        }
        let (_, _, body) = send(
            &h,
            as_role(get_req("/api/v1/collections/docs/documents"), "reader"),
        )
        .await;
        let v: serde_json::Value = serde_json::from_str(&body).expect("json");
        assert_eq!(v["total"], 1);
        assert_eq!(v["documents"][0]["hash"], doc.as_str());
    }

    /// The archive pages and the per-customer archive API never show another
    /// collection's document, not even to `*`.
    /// Disable: drop the `elsewhere` filter in `filter_scoped`, or the
    /// collection check in `require_visible`.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_archive_pages_never_show_another_collection() {
        let h = harness_with(Some(POLICY_V2)).await;
        let archived = seed_in(&h, b"archive k01", Collection::Archive, Some("K01")).await;
        let contract = seed_in(&h, b"contract k01", Collection::Contract, Some("K01")).await;
        for role in ["paperless.admin", "paperless.k01"] {
            let (_, _, body) = send(&h, as_role(get_req("/documents"), role)).await;
            assert!(
                body.contains(&archived),
                "{role} lists the archive document"
            );
            assert!(
                !body.contains(&contract),
                "{role} must not list the contract"
            );
            let (status, _, _) = send(
                &h,
                as_role(get_req(&format!("/documents/{contract}")), role),
            )
            .await;
            assert_ne!(status, StatusCode::OK, "{role} must not open the contract");
            let (_, _, body) = send(
                &h,
                as_role(get_req("/api/v1/customers/K01/documents"), role),
            )
            .await;
            assert!(
                body.contains(&archived) && !body.contains(&contract),
                "{body}"
            );
        }
    }

    /// T-A1b: twenty matching documents the caller may not read never push the
    /// one it may read out of a five-hit page.
    /// Disable: cut `results.hits` to `limit` before the `allowed` filter.
    #[tokio::test(flavor = "multi_thread")]
    async fn forbidden_matches_never_push_a_permitted_one_out_of_the_page() {
        let h = harness_with(Some(POLICY_V2)).await;
        for i in 0..20 {
            let hash = seed_in(
                &h,
                format!("other {i}").as_bytes(),
                Collection::Contract,
                Some("K02"),
            )
            .await;
            h.state
                .search
                .index_document(
                    &hash,
                    "c.pdf",
                    "Wartungsvertrag Wartungsvertrag Wartungsvertrag",
                )
                .expect("index");
        }
        let mine = seed_in(&h, b"mine", Collection::Contract, Some("K01")).await;
        h.state
            .search
            .index_document(
                &mine,
                "c.pdf",
                "Wartungsvertrag und viele andere Woerter hier",
            )
            .expect("index");
        let (status, _, body) = send(
            &h,
            as_role(
                get_req("/api/v1/collections/contract/search?q=Wartungsvertrag&limit=5"),
                "sm.k01",
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let v: serde_json::Value = serde_json::from_str(&body).expect("json");
        assert_eq!(v["total"], 1, "{body}");
        assert_eq!(v["documents"][0]["hash"], mine.as_str());
    }

    /// Writing needs a write grant and the right customer shape; bytes the
    /// archive holds in another collection are refused and stay where they are.
    /// None of these cases reaches recognition.
    /// Disable: use `Need::Read` in `upload`, or drop the collection check in
    /// `ingest::may_see`.
    #[tokio::test(flavor = "multi_thread")]
    async fn uploads_need_a_write_grant_and_never_move_a_file_between_collections() {
        let h = harness_with(Some(POLICY_V2)).await;
        let cases = [
            (
                "/api/v1/collections/docs/documents",
                "reader",
                None,
                StatusCode::FORBIDDEN,
            ),
            (
                "/api/v1/collections/docs/documents",
                "operator",
                Some("K01"),
                StatusCode::BAD_REQUEST,
            ),
            (
                "/api/v1/collections/contract/documents",
                "sm.k01",
                None,
                StatusCode::BAD_REQUEST,
            ),
            (
                "/api/v1/collections/contract/documents",
                "sm.k01",
                Some("K02"),
                StatusCode::FORBIDDEN,
            ),
            (
                "/api/v1/collections/archive/documents",
                "paperless.admin",
                None,
                StatusCode::NOT_FOUND,
            ),
        ];
        for (uri, role, customer, want) in cases {
            let (status, _, body) =
                send(&h, as_role(collection_upload(uri, b"x", customer), role)).await;
            assert_eq!(status, want, "{role} {uri} {customer:?}: {body}");
        }

        let archived = seed_in(&h, b"same bytes", Collection::Archive, Some("K01")).await;
        let (status, _, body) = send(
            &h,
            as_role(
                collection_upload(
                    "/api/v1/collections/contract/documents",
                    b"same bytes",
                    Some("K01"),
                ),
                "sm.k01",
            ),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT, "{body}");
        assert_eq!(
            h.state
                .store
                .meta()
                .collection_of(&archived)
                .await
                .expect("collection"),
            Collection::Archive,
            "the file stays in the archive"
        );
    }

    fn version_save(uri: &str, bytes: &[u8]) -> Request<Body> {
        collection_upload(uri, bytes, None)
    }

    /// T-A1d at the API: a save on a version that is no longer the head is
    /// refused with 409 and the current head, before anything is recognized;
    /// the same bytes as the base are "unchanged"; lists show heads only; the
    /// versions endpoint walks the chain; a reader cannot save.
    /// Disable: drop the `head_of` check in `save_version`, or the
    /// `superseded` filter in `readable`.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_save_on_a_stale_version_is_refused_with_the_current_head() {
        let h = harness_with(Some(POLICY_V2)).await;
        let v1 = seed_in(&h, b"how-to v1", Collection::Docs, None).await;
        let v2 = seed(&h, b"how-to v2").await;
        h.state
            .store
            .meta()
            .supersede(&v1, &v2, Collection::Docs, 2)
            .await
            .expect("supersede");

        let (status, _, body) = send(
            &h,
            as_role(
                version_save(
                    &format!("/api/v1/collections/docs/documents/{v1}/versions"),
                    b"an edit made on the old version",
                ),
                "operator",
            ),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT, "{body}");
        let v: serde_json::Value = serde_json::from_str(&body).expect("json");
        assert_eq!(v["head"], v2.as_str());

        let (status, _, body) = send(
            &h,
            as_role(
                version_save(
                    &format!("/api/v1/collections/docs/documents/{v2}/versions"),
                    b"how-to v2",
                ),
                "operator",
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let v: serde_json::Value = serde_json::from_str(&body).expect("json");
        assert_eq!(v["outcome"], "unchanged");

        let (status, _, _) = send(
            &h,
            as_role(
                version_save(
                    &format!("/api/v1/collections/docs/documents/{v2}/versions"),
                    b"x",
                ),
                "reader",
            ),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN, "a reader cannot save");

        let (_, _, body) = send(
            &h,
            as_role(get_req("/api/v1/collections/docs/documents"), "reader"),
        )
        .await;
        let v: serde_json::Value = serde_json::from_str(&body).expect("json");
        assert_eq!(v["total"], 1, "heads only: {body}");
        assert_eq!(v["documents"][0]["hash"], v2.as_str());

        let (status, _, body) = send(
            &h,
            as_role(
                get_req(&format!("/api/v1/collections/docs/documents/{v1}/versions")),
                "reader",
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let v: serde_json::Value = serde_json::from_str(&body).expect("json");
        assert_eq!(v["versions"], serde_json::json!([v2, v1]));
    }

    /// A save never links bytes that are already another document, and never
    /// saves onto another collection's document.
    /// Disable: treat `IngestOutcome::Duplicate` as a stored version in
    /// `save_version`.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_save_never_links_an_existing_document_or_crosses_collections() {
        let h = harness_with(Some(POLICY_V2)).await;
        let base = seed_in(&h, b"page one", Collection::Docs, None).await;
        let other = seed_in(&h, b"page two", Collection::Docs, None).await;
        let (status, _, body) = send(
            &h,
            as_role(
                version_save(
                    &format!("/api/v1/collections/docs/documents/{base}/versions"),
                    b"page two",
                ),
                "operator",
            ),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT, "{body}");
        let meta = h.state.store.meta();
        assert_eq!(meta.head_of(&base).await.expect("head"), base);
        assert_eq!(meta.head_of(&other).await.expect("head"), other);

        let contract = seed_in(&h, b"contract", Collection::Contract, Some("K01")).await;
        let (status, _, _) = send(
            &h,
            as_role(
                version_save(
                    &format!("/api/v1/collections/docs/documents/{contract}/versions"),
                    b"y",
                ),
                "operator",
            ),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::NOT_FOUND,
            "another collection's document"
        );
    }

    /// T-A2 end to end: a Word file uploaded into a collection is read (not
    /// recognized), stored with its Word MIME type and `dom` source, and found
    /// by a search for one of its words.
    /// Disable: drop the `word` branch in `ingest_into`'s dispatch (the file is
    /// then decoded as an image and refused).
    #[tokio::test(flavor = "multi_thread")]
    async fn a_word_file_uploaded_to_a_collection_is_found_by_its_words() {
        let h = harness_with(Some(POLICY_V2)).await;
        let docx = crate::ingest::tests::docx_of("Anleitung Druckerwarteschlange leeren");
        // `upload_req` names the file f.png; the bytes decide, not the name.
        let req = collection_upload("/api/v1/collections/docs/documents", &docx, None);
        let (status, _, body) = send(&h, as_role(req, "operator")).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let v: serde_json::Value = serde_json::from_str(&body).expect("json");
        let hash = v["hash"].as_str().expect("hash").to_string();
        let row = h.state.store.get(&hash).await.expect("get").expect("row");
        assert_eq!(row.mime, crate::ingest::WordKind::Docx.mime());
        assert_eq!(row.source, "dom");

        let (status, _, body) = send(
            &h,
            as_role(
                get_req("/api/v1/collections/docs/search?q=Druckerwarteschlange"),
                "reader",
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let v: serde_json::Value = serde_json::from_str(&body).expect("json");
        assert_eq!(v["total"], 1, "{body}");
        assert_eq!(v["documents"][0]["hash"], hash.as_str());
    }

    // ---- wiki places ---------------------------------------------------------

    /// `POLICY_V2` plus the wiki: readers read it, operators write it.
    const POLICY_WIKI: &str = r#"{"version": 2, "grants": [
        {"org": "o1", "role_key": "sm.k01", "collection": "contract", "access": "write", "customers": ["K01"]},
        {"org": "o1", "role_key": "reader", "collection": "docs", "access": "read", "customers": "*"},
        {"org": "o1", "role_key": "reader", "collection": "wiki", "access": "read", "customers": "*"},
        {"org": "o1", "role_key": "operator", "collection": "wiki", "access": "write", "customers": "*"},
        {"org": "o1", "role_key": "operator", "collection": "docs", "access": "write", "customers": "*"},
        {"org": "o1", "role_key": "docs.editor", "collection": "docs", "access": "write", "customers": "*"}
    ]}"#;

    /// `req` as sent by a caller the gate admitted with these roles.
    fn as_roles(mut req: Request<Body>, roles: &[&str]) -> Request<Body> {
        req.extensions_mut().insert(Caller {
            subject: "oidc:t".to_string(),
            grants: roles
                .iter()
                .map(|r| ("o1".to_string(), (*r).to_string()))
                .collect(),
        });
        req
    }

    fn place_req(hash: &str, path: Option<&str>) -> Request<Body> {
        Request::builder()
            .method("POST")
            .uri("/api/v1/wiki/place")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                serde_json::json!({"hash": hash, "path": path}).to_string(),
            ))
            .expect("request")
    }

    async fn page_json(h: &Harness, path: &str, roles: &[&str]) -> (StatusCode, serde_json::Value) {
        let uri = format!("/api/v1/wiki/page?path={}", path.replace(' ', "%20"));
        let (status, _, body) = send(h, as_roles(get_req(&uri), roles)).await;
        (
            status,
            serde_json::from_str(&body).unwrap_or(serde_json::Value::Null),
        )
    }

    fn hashes_of(v: &serde_json::Value) -> Vec<String> {
        v["attachments"]
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|d| d["hash"].as_str().unwrap_or_default().to_string())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// T-R3 at the source: a wiki page shows only the attachments the caller
    /// may read, each judged in its own collection. A K01 service manager sees
    /// K01's contract; a plain reader sees no contract; nobody sees K02's.
    /// The page is the wiki document placed first; a path that holds only
    /// what the caller may not read is absent from the tree and answers 404.
    /// Disable: skip the per-collection scope check in `visible_places`.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_wiki_page_shows_only_the_attachments_the_caller_may_read() {
        let h = harness_with(Some(POLICY_WIKI)).await;
        let page = seed_in(&h, b"onboarding page", Collection::Wiki, None).await;
        let note = seed_in(&h, b"second wiki doc", Collection::Wiki, None).await;
        let c01 = seed_in(&h, b"contract k01", Collection::Contract, Some("K01")).await;
        let c02 = seed_in(&h, b"contract k02", Collection::Contract, Some("K02")).await;
        let howto = seed_in(&h, b"how-to", Collection::Docs, None).await;
        let only_k02 = seed_in(&h, b"contract k02 alone", Collection::Contract, Some("K02")).await;
        let meta = h.state.store.meta();
        for (i, hash) in [&page, &note, &c01, &c02, &howto].into_iter().enumerate() {
            meta.set_wiki_place(hash, Some("Handbuch/Onboarding"), i as i64 + 1)
                .await
                .expect("place");
        }
        meta.set_wiki_place(&only_k02, Some("Kunden/K02"), 1)
            .await
            .expect("place");

        let (status, v) = page_json(&h, "Handbuch/Onboarding", &["reader", "sm.k01"]).await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(
            v["page"]["hash"],
            page.as_str(),
            "the first wiki doc is the page"
        );
        assert_eq!(
            hashes_of(&v),
            vec![note.clone(), c01.clone(), howto.clone()]
        );

        let (_, v) = page_json(&h, "Handbuch/Onboarding", &["reader"]).await;
        assert_eq!(
            hashes_of(&v),
            vec![note.clone(), howto.clone()],
            "no contract"
        );
        assert!(!v.to_string().contains(&c02));

        let (status, _) = page_json(&h, "Kunden/K02", &["reader", "sm.k01"]).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let (_, _, body) = send(
            &h,
            as_roles(get_req("/api/v1/wiki/tree"), &["reader", "sm.k01"]),
        )
        .await;
        let tree: serde_json::Value = serde_json::from_str(&body).expect("json");
        assert_eq!(
            tree["paths"],
            serde_json::json!([{"path": "Handbuch/Onboarding", "page": true, "documents": 4}]),
            "five placed, K02's contract not counted"
        );

        // Without wiki read, there is no wiki, even for a contract's reader.
        let (status, _) = page_json(&h, "Handbuch/Onboarding", &["sm.k01"]).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let (_, _, body) = send(&h, as_roles(get_req("/api/v1/wiki/tree"), &["sm.k01"])).await;
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&body).expect("json")["paths"],
            serde_json::json!([])
        );
    }

    /// Placing needs wiki write and a document the caller may read; a bad
    /// path is refused; `null` takes a document out; archive paperwork and
    /// other people's contracts answer 404.
    /// Disable: drop the `may_place` check, or the readable check, in `place`.
    #[tokio::test(flavor = "multi_thread")]
    async fn placing_needs_wiki_write_and_a_readable_document() {
        let h = harness_with(Some(POLICY_WIKI)).await;
        let howto = seed_in(&h, b"how-to", Collection::Docs, None).await;
        let c02 = seed_in(&h, b"contract k02", Collection::Contract, Some("K02")).await;
        let archived = seed_in(&h, b"scan", Collection::Archive, None).await;

        let (status, _, _) = send(&h, as_roles(place_req(&howto, Some("A")), &["reader"])).await;
        assert_eq!(
            status,
            StatusCode::FORBIDDEN,
            "a reader does not edit the wiki"
        );
        for (hash, path, want) in [
            (&howto, Some(" A / B "), StatusCode::OK),
            (&howto, Some(" / "), StatusCode::BAD_REQUEST),
            (&c02, Some("A"), StatusCode::NOT_FOUND),
            (&archived, Some("A"), StatusCode::NOT_FOUND),
        ] {
            let (status, _, body) =
                send(&h, as_roles(place_req(hash, path), &["operator", "sm.k01"])).await;
            assert_eq!(status, want, "{hash} {path:?}: {body}");
        }
        let places = h.state.store.meta().wiki_places().await.expect("read");
        assert_eq!(places.len(), 1, "{places:?}");
        assert_eq!(places[&howto].path, "A/B");

        let (status, _, _) = send(&h, as_roles(place_req(&howto, None), &["operator"])).await;
        assert_eq!(status, StatusCode::OK);
        assert!(h
            .state
            .store
            .meta()
            .wiki_places()
            .await
            .expect("read")
            .is_empty());
    }

    /// An upload with a `path` lands placed; one from a caller without wiki
    /// write is refused before anything is stored; a saved version keeps the
    /// page's place, so the page stays the page.
    /// Disable: drop the `carry_wiki_place` call in `save_version`, or the
    /// `may_place` check in `upload`.
    #[tokio::test(flavor = "multi_thread")]
    async fn an_upload_places_and_a_new_version_keeps_the_place() {
        let h = harness_with(Some(POLICY_WIKI)).await;
        let with_path = |uri: &str, bytes: &[u8], path: &str| {
            let b = "XBOUNDARYX";
            let mut body = Vec::new();
            body.extend_from_slice(
                format!(
                    "--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"p.docx\"\r\n\
                     Content-Type: application/octet-stream\r\n\r\n"
                )
                .as_bytes(),
            );
            body.extend_from_slice(bytes);
            body.extend_from_slice(
                format!("\r\n--{b}\r\nContent-Disposition: form-data; name=\"path\"\r\n\r\n{path}\r\n--{b}--\r\n")
                    .as_bytes(),
            );
            Request::builder()
                .method("POST")
                .uri(uri)
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={b}"),
                )
                .body(Body::from(body))
                .expect("request")
        };
        let v1 = crate::ingest::tests::docx_of("Onboarding Schritt eins");
        let (status, _, body) = send(
            &h,
            as_role(
                with_path("/api/v1/collections/docs/documents", &v1, "Handbuch"),
                "docs.editor",
            ),
        )
        .await;
        // docs.editor may file docs, so only the wiki placement refuses this.
        assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
        assert!(
            h.state
                .store
                .meta()
                .collections()
                .await
                .expect("read")
                .is_empty(),
            "nothing stored"
        );

        let (status, _, body) = send(
            &h,
            as_role(
                with_path(
                    "/api/v1/collections/wiki/documents",
                    &v1,
                    "Handbuch / Onboarding",
                ),
                "operator",
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let base = serde_json::from_str::<serde_json::Value>(&body).expect("json")["hash"]
            .as_str()
            .expect("hash")
            .to_string();
        let attachment = seed_in(&h, b"attached how-to", Collection::Docs, None).await;
        h.state
            .store
            .meta()
            .set_wiki_place(&attachment, Some("Handbuch/Onboarding"), i64::MAX)
            .await
            .expect("place");

        let v2 = crate::ingest::tests::docx_of("Onboarding Schritt zwei");
        let (status, _, body) = send(
            &h,
            as_role(
                version_save(
                    &format!("/api/v1/collections/wiki/documents/{base}/versions"),
                    &v2,
                ),
                "operator",
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let head = serde_json::from_str::<serde_json::Value>(&body).expect("json")["hash"]
            .as_str()
            .expect("hash")
            .to_string();
        assert_ne!(head, base);

        let (status, v) = page_json(&h, "Handbuch/Onboarding", &["reader"]).await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(
            v["page"]["hash"],
            head.as_str(),
            "the new version is the page"
        );
        assert_eq!(
            hashes_of(&v),
            vec![attachment],
            "the old version is not shown"
        );
    }

    /// The access answer is the caller's own read and write scope per
    /// collection: what decides the other routes, never more.
    /// T-A3e Speicherplatz freigeben: a writer frees the local original of a
    /// document whose copy on the drive is confirmed; the document stays, its
    /// original is still reported and is read back from the drive when opened.
    /// A document without such a copy, or whose copy on the drive does not
    /// match, keeps its local original (409). A reader cannot free (404, as
    /// out of scope looks absent).
    /// Disable: skip the hash check of the downloaded copy in
    /// `cold::free_local`, or free without a placement.
    #[tokio::test(flavor = "multi_thread")]
    async fn speicherplatz_freigeben_drops_only_a_confirmed_local_original() {
        let archive = tempfile::tempdir().expect("archive tempdir");
        let index = tempfile::tempdir().expect("index tempdir");
        let blobs = tempfile::tempdir().expect("blob tempdir");
        let drive = Arc::new(crate::s3::memory::MemoryStore::default());
        let mut state = AppState::load(
            FsPath::new(MODEL_DIR),
            &archive.path().to_string_lossy(),
            index.path(),
            blobs.path(),
            FsPath::new("/nonexistent/deepnsm/word_frequency"),
            None,
        )
        .await
        .expect("AppState::load");
        state.cold_graph = Some(crate::cold::GraphCold {
            cfg: crate::graph::GraphConfig::for_tests(
                tesseract_paperless::archive_meta::Tier::SharePoint,
            ),
            store: drive.clone(),
        });
        state.policy =
            Some(crate::customers::CustomerPolicy::from_json(POLICY_COLD).expect("policy"));
        let state = Arc::new(state);
        let h = Harness {
            app: router(state.clone()),
            state,
            _dirs: (archive, index, blobs),
        };
        let stored = |bytes: &'static [u8]| {
            let h = &h;
            async move {
                let hash = seed_in(h, bytes, Collection::Contract, Some("K01")).await;
                let key = ContentSha256::from_hex(&hash).expect("hex");
                h.state.blobs.put(&key, bytes).expect("put");
                (hash, key)
            }
        };
        let (placed, placed_key) = stored(b"contract copied to the drive").await;
        let (tampered, tampered_key) = stored(b"contract whose drive copy is wrong").await;
        let meta = h.state.store.meta();
        meta.set_cold_choice(
            Collection::Contract,
            Some(tesseract_paperless::archive_meta::Tier::SharePoint),
            "op",
            1,
        )
        .await
        .expect("choose");
        let r = crate::cold::graph_pass(&h.state, &mut Default::default())
            .await
            .expect("pass");
        assert_eq!(r.copied, 2);
        let (unplaced, unplaced_key) = stored(b"contract not copied yet").await;
        let tampered_at = &meta.placements_of(&tampered).await.expect("read")[0].locator;
        crate::s3::ObjectStore::put(
            &*drive,
            tampered_at,
            b"other bytes",
            "application/octet-stream",
        )
        .expect("tamper");

        let free = |hash: &str, role: &'static str| {
            let req = Request::builder()
                .method("POST")
                .uri(format!(
                    "/api/v1/collections/contract/documents/{hash}/free-space"
                ))
                .body(Body::empty())
                .expect("request");
            send(&h, as_role(req, role))
        };
        let (status, _, _) = free(&placed, "reader").await;
        assert_eq!(status, StatusCode::NOT_FOUND, "a reader cannot free");
        assert!(h.state.blobs.contains(&placed_key));
        let (status, _, body) = free(&unplaced, "sm.k01").await;
        assert_eq!(status, StatusCode::CONFLICT, "{body}");
        assert!(h.state.blobs.contains(&unplaced_key), "no copy, kept");
        let (status, _, body) = free(&tampered, "sm.k01").await;
        assert_eq!(status, StatusCode::CONFLICT, "{body}");
        assert!(h.state.blobs.contains(&tampered_key), "wrong copy, kept");

        let (status, _, body) = free(&placed, "sm.k01").await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert!(body.contains("freed"), "{body}");
        assert!(
            !h.state.blobs.contains(&placed_key),
            "local original dropped"
        );
        assert!(h.state.store.get(&placed).await.expect("read").is_some());
        assert!(crate::cold::has_original(&h.state, &placed_key).await);
        let (_, _, body) = free(&placed, "sm.k01").await;
        assert!(body.contains("already_free"), "{body}");

        let (status, _, body) = send(
            &h,
            as_role(
                get_req(&format!(
                    "/api/v1/collections/contract/documents/{placed}/original"
                )),
                "sm.k01",
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, "contract copied to the drive");
        assert!(h.state.blobs.contains(&placed_key), "opened, kept again");
    }

    const POLICY_RETENTION: &str = r#"{"version": 2,
        "retention": {"archive": {"production_days": 3650}, "contract": {"production_days": 3650, "kiosk_days": 1}},
        "grants": [
        {"org": "o1", "role_key": "paperless.admin", "collection": "archive", "customers": "*"},
        {"org": "o1", "role_key": "sm.k01", "collection": "contract", "access": "write", "customers": ["K01"]},
        {"org": "o1", "role_key": "admin", "collection": "contract", "access": "write", "customers": "*"},
        {"org": "o1", "role_key": "reader", "collection": "docs", "access": "read", "customers": "*"}
    ]}"#;

    /// T-A3d retention: inside its retention period a document is not
    /// deleted for good (the trash's and the collection API's delete answer
    /// 409, the purge skips it) until a deletion decision is on record. An early deletion is recorded
    /// by a writer of the document with a reason; a migration override only by
    /// a writer of the whole collection. The record names who, which roles,
    /// when and why, and stays after the document is gone. A decision recorded
    /// before the document's current upload allows nothing.
    /// Disable: skip `retention::hold` in `delete_document_and_original`, drop
    /// the `decided_at >= ingested_at` condition in `retention::hold`, or
    /// accept a migration override from any writer.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_document_inside_its_retention_period_needs_a_recorded_decision() {
        let h = harness_with(Some(POLICY_RETENTION)).await;
        let now = now_unix_ms();
        let seed_now = |bytes: &'static [u8], c: Collection, customer: Option<&'static str>| {
            let h = &h;
            async move {
                let hash = ContentSha256::of(bytes);
                h.state
                    .store
                    .put(
                        &hash,
                        Some("vertrag.pdf"),
                        90,
                        false,
                        &sample_ir(),
                        now,
                        None,
                    )
                    .await
                    .expect("put");
                let hex = format!("{hash:?}");
                let meta = h.state.store.meta();
                meta.set_customer(&hex, customer, 1)
                    .await
                    .expect("customer");
                meta.set_collection(&hex, c, 1).await.expect("collection");
                hex
            }
        };
        let archived = seed_now(b"archived letter", Collection::Archive, None).await;
        let contract = seed_now(b"k01 contract", Collection::Contract, Some("K01")).await;
        let migrated = seed_now(b"k01 old contract", Collection::Contract, Some("K01")).await;
        let meta = h.state.store.meta();
        for hash in [&archived, &contract, &migrated] {
            meta.trash(hash, now, None).await.expect("trash");
        }

        let (status, _, body) = send(
            &h,
            as_role(
                post_form(&format!("/trash/{archived}/delete"), ""),
                "paperless.admin",
            ),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT, "{body}");
        assert!(h.state.store.get(&archived).await.expect("read").is_some());
        let later = now + 31 * 24 * 60 * 60 * 1000;
        assert_eq!(purge_trash(h.state.clone(), later, 30).await, 0, "all held");

        let (status, _, body) = send(
            &h,
            as_role(
                get_req(&format!(
                    "/api/v1/collections/contract/documents/{contract}/retention"
                )),
                "sm.k01",
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let v: serde_json::Value = serde_json::from_str(&body).expect("json");
        assert_eq!(v["deletable"], false);
        assert!(v["retained_until_unix_ms"].as_i64().expect("until") > later);

        let decide = |hash: &str, kind: &str, reason: &str, role: &'static str| {
            let req = Request::builder()
                .method("POST")
                .uri(format!(
                    "/api/v1/collections/contract/documents/{hash}/deletion-decision"
                ))
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    serde_json::json!({"kind": kind, "reason": reason}).to_string(),
                ))
                .expect("request");
            send(&h, as_role(req, role))
        };
        let (status, _, _) = decide(&contract, "early_deletion", "ended", "reader").await;
        assert_eq!(
            status,
            StatusCode::NOT_FOUND,
            "a reader of docs has no contract"
        );
        let (status, _, _) = decide(&contract, "early_deletion", "  ", "sm.k01").await;
        assert_eq!(
            status,
            StatusCode::UNPROCESSABLE_ENTITY,
            "a reason is required"
        );
        let (status, _, _) = decide(&migrated, "migration_override", "move", "sm.k01").await;
        assert_eq!(status, StatusCode::FORBIDDEN, "an override is an admin's");
        let delete = |hash: &str, role: &'static str| {
            let req = Request::builder()
                .method("POST")
                .uri(format!(
                    "/api/v1/collections/contract/documents/{hash}/delete"
                ))
                .body(Body::empty())
                .expect("request");
            send(&h, as_role(req, role))
        };
        let (status, _, _) = delete(&contract, "reader").await;
        assert_eq!(status, StatusCode::NOT_FOUND, "a reader cannot delete");
        let (status, _, body) = delete(&contract, "sm.k01").await;
        assert_eq!(status, StatusCode::CONFLICT, "no decision yet: {body}");
        assert!(h.state.store.get(&contract).await.expect("read").is_some());
        let (status, _, body) =
            decide(&contract, "early_deletion", "ended by agreement", "sm.k01").await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let (status, _, body) = decide(
            &migrated,
            "migration_override",
            "moved to the new system",
            "admin",
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");

        let (status, _, body) = delete(&contract, "sm.k01").await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let (status, _, body) = delete(&migrated, "admin").await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(
            purge_trash(h.state.clone(), later, 30).await,
            0,
            "archive still held"
        );
        assert!(h.state.store.get(&contract).await.expect("read").is_none());
        assert!(h.state.store.get(&migrated).await.expect("read").is_none());
        assert!(
            h.state.store.get(&archived).await.expect("read").is_some(),
            "still held"
        );

        let (status, _, body) = send(
            &h,
            as_role(
                get_req("/api/v1/collections/contract/deletion-decisions"),
                "admin",
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let v: serde_json::Value = serde_json::from_str(&body).expect("json");
        let list = v["decisions"].as_array().expect("decisions");
        assert_eq!(list.len(), 2, "kept after the documents are gone");
        let early = list
            .iter()
            .find(|d| d["hash"] == contract.as_str())
            .expect("early deletion");
        assert_eq!(early["kind"], "early_deletion");
        assert_eq!(early["actor"], "oidc:t");
        assert_eq!(early["roles"], "o1:sm.k01");
        assert_eq!(early["reason"], "ended by agreement");
        assert_eq!(early["customer"], "K01");
        assert_eq!(early["filename"], "vertrag.pdf");
        let (status, _, _) = send(
            &h,
            as_role(
                get_req("/api/v1/collections/contract/deletion-decisions"),
                "reader",
            ),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);

        // A decision older than the document's current upload allows nothing.
        meta.record_deletion_decision(
            &archived,
            tesseract_paperless::archive_meta::DecisionKind::EarlyDeletion,
            Collection::Archive,
            None,
            None,
            "oidc:old",
            "o1:paperless.admin",
            "about an earlier upload",
            now - 1,
        )
        .await
        .expect("record");
        assert!(matches!(
            crate::retention::hold(&h.state, &archived, later)
                .await
                .expect("hold"),
            crate::retention::Hold::Until(_)
        ));
    }

    /// Without a customer policy the archive's own documents go to the drive
    /// once someone turns the copy on, and only then; the file keeps its name.
    /// Turning it off stops new copies and leaves the old one. A caller who does
    /// not see every document may not turn it on, and sees no card.
    /// Disable: answer an empty list in `cold::allowed` without a policy, copy
    /// without a choice, or drop the `Scope::All` check in `drive_copy_switch`.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_archive_goes_to_the_drive_once_someone_turns_it_on() {
        use tesseract_paperless::archive_meta::Collection;
        let drive = Arc::new(crate::s3::memory::MemoryStore::default());
        let with_drive = |policy: Option<&'static str>| harness_with_drive(policy, drive.clone());
        let switch = |to: &str| {
            Request::builder()
                .method("POST")
                .uri("/dashboard/drive-copy")
                .header(header::CONTENT_TYPE, "application/x-www-form-urlencoded")
                .body(Body::from(format!("to={to}")))
                .expect("request")
        };
        let h = with_drive(None).await;
        let hash = seed_in(&h, b"an ordinary upload", Collection::Archive, None).await;
        let key = ContentSha256::from_hex(&hash).expect("hex");
        h.state.blobs.put(&key, b"an ordinary upload").expect("put");

        crate::cold::graph_pass_now(&h.state).await;
        assert!(drive.keys().is_empty(), "nothing before the switch");
        let (_, _, page) = send_raw(&h, get_req("/dashboard")).await;
        assert!(String::from_utf8_lossy(&page).contains("Einschalten"));

        let (status, _, _) = send_raw(&h, switch("on")).await;
        assert_eq!(status, StatusCode::SEE_OTHER);
        crate::cold::graph_pass_now(&h.state).await;
        let keys = drive.keys();
        assert_eq!(keys.len(), 1, "{keys:?}");
        assert!(
            keys[0].starts_with("paperless/originals/archive/"),
            "{keys:?}"
        );
        assert!(keys[0].contains(&hash[..12]), "{keys:?}");
        let (_, _, page) = send_raw(&h, get_req("/dashboard")).await;
        let page = String::from_utf8_lossy(&page);
        assert!(page.contains("Ausschalten") && page.contains("1 Dokumente"));

        send_raw(&h, switch("off")).await;
        let second = seed_in(&h, b"uploaded after the switch", Collection::Archive, None).await;
        let key = ContentSha256::from_hex(&second).expect("hex");
        h.state
            .blobs
            .put(&key, b"uploaded after the switch")
            .expect("put");
        crate::cold::graph_pass_now(&h.state).await;
        assert_eq!(drive.keys(), keys, "off adds nothing and removes nothing");

        let h = with_drive(Some(
            r#"{"version": 2, "cold_stores": {"archive": ["sharepoint"]},
                "grants": [{"org":"o1","role_key":"k01","collection":"archive","customers":["K01"]}]}"#,
        ))
        .await;
        let (status, _, _) = send_raw(&h, switch("on")).await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert!(h
            .state
            .store
            .meta()
            .cold_choices()
            .await
            .expect("read")
            .is_empty());
        let (_, _, page) = send_raw(&h, get_req("/dashboard")).await;
        assert!(!String::from_utf8_lossy(&page).contains("drive-copy"));
    }

    /// Turned off while the pass waits for a document (here for its lock; it may
    /// as well be reading the original from another store), that document is not
    /// uploaded any more.
    /// Disable: drop the `collections_for` in `cold::copy_to_graph`.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_document_the_pass_waited_for_is_not_uploaded_after_the_switch() {
        use tesseract_paperless::archive_meta::{Collection, Tier};
        let drive = Arc::new(crate::s3::memory::MemoryStore::default());
        let h = harness_with_drive(None, drive.clone()).await;
        let hash = seed_in(&h, b"waited for", Collection::Archive, None).await;
        let key = ContentSha256::from_hex(&hash).expect("hex");
        h.state.blobs.put(&key, b"waited for").expect("put");
        let choose = |tier| {
            let st = h.state.clone();
            async move {
                st.store
                    .meta()
                    .set_cold_choice(Collection::Archive, tier, "op", 1)
                    .await
                    .expect("choice");
            }
        };
        choose(Some(Tier::SharePoint)).await;
        let held = h.state.hash_lock(&key).lock_owned().await;
        let st = h.state.clone();
        let pass = tokio::spawn(async move { crate::cold::graph_pass_now(&st).await });
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
        choose(None).await;
        drop(held);
        pass.await.expect("pass");
        assert!(drive.keys().is_empty(), "{:?}", drive.keys());
    }

    /// The card counts the archive's own documents: someone who sees all of them
    /// need not learn that contracts are copied to the same drive.
    /// Disable: count every collection into `ArchivePart`.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_card_does_not_count_contracts() {
        use tesseract_paperless::archive_meta::{Collection, Tier};
        let drive = Arc::new(crate::s3::memory::MemoryStore::default());
        let h = harness_with_drive(
            Some(
                r#"{"version": 2,
                    "cold_stores": {"archive": ["sharepoint"], "contract": ["sharepoint"]},
                    "grants": [{"org":"o1","role_key":"all","collection":"archive","customers":"*"}]}"#,
            ),
            drive.clone(),
        )
        .await;
        for (bytes, c) in [
            (&b"paperwork"[..], Collection::Archive),
            (b"contract one", Collection::Contract),
            (b"contract two", Collection::Contract),
        ] {
            let hash = seed_in(&h, bytes, c, None).await;
            let key = ContentSha256::from_hex(&hash).expect("hex");
            h.state.blobs.put(&key, bytes).expect("put");
        }
        for c in [Collection::Archive, Collection::Contract] {
            h.state
                .store
                .meta()
                .set_cold_choice(c, Some(Tier::SharePoint), "op", 1)
                .await
                .expect("choice");
        }
        for _ in 0..2 {
            crate::cold::graph_pass_now(&h.state).await;
            assert_eq!(drive.keys().len(), 3);
            let card = drive_copy(&h.state).await.expect("card");
            assert_eq!((card.on, card.placed, card.failed), (Some(true), 1, 0));
        }
        drive.down.store(true, std::sync::atomic::Ordering::SeqCst);
        let hash = seed_in(&h, b"contract three", Collection::Contract, None).await;
        let key = ContentSha256::from_hex(&hash).expect("hex");
        h.state.blobs.put(&key, b"contract three").expect("put");
        crate::cold::graph_pass_now(&h.state).await;
        let card = drive_copy(&h.state).await.expect("card");
        assert_eq!((card.placed, card.failed, card.error), (1, 0, None));
    }

    /// A choice that cannot be read is shown as unknown with its reason, never
    /// as off: the copy may well be running.
    /// Disable: show the off text when `on` is `None`.
    #[test]
    fn an_unreadable_choice_is_not_shown_as_off() {
        let page = |on, error: Option<&str>| {
            DashboardTemplate {
                total: 0,
                unreviewed: 0,
                kinds: Vec::new(),
                recent: Vec::new(),
                replica: None,
                drive: Some(DriveCopy {
                    name: "SharePoint",
                    folder: "f".into(),
                    on,
                    placed: 0,
                    failed: 0,
                    checked: None,
                    error: error.map(str::to_string),
                }),
                widgets: Vec::new(),
                error: None,
            }
            .render()
            .expect("render")
        };
        let unknown = page(None, Some("metadata unreadable"));
        assert!(unknown.contains("metadata unreadable"));
        assert!(!unknown.contains("Ausgeschaltet."));
        assert!(page(Some(false), None).contains("Ausgeschaltet."));
    }

    /// Turning the copy off stops a pass that is already running: the upload
    /// under way ends, no other starts.
    /// Disable: drop the second `collections_for` in `cold::graph_pass`.
    #[tokio::test(flavor = "multi_thread")]
    async fn turning_the_copy_off_stops_a_running_pass() {
        use crate::s3::{ObjectError, ObjectStore};
        use tesseract_paperless::archive_meta::{Collection, Tier};

        /// Someone turns the copy off while the first upload is under way.
        #[derive(Default)]
        struct TurnedOffMeanwhile {
            state: std::sync::OnceLock<Arc<AppState>>,
            uploads: std::sync::atomic::AtomicUsize,
        }
        impl ObjectStore for TurnedOffMeanwhile {
            fn get(&self, _: &str) -> Result<Vec<u8>, ObjectError> {
                Err(ObjectError::new("not_found"))
            }
            fn put(&self, _: &str, _: &[u8], _: &str) -> Result<(), ObjectError> {
                self.uploads
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let state = self.state.get().expect("state");
                tokio::runtime::Handle::current()
                    .block_on(state.store.meta().set_cold_choice(
                        Collection::Archive,
                        None,
                        "op",
                        2,
                    ))
                    .expect("off");
                Ok(())
            }
            fn delete(&self, _: &str) -> Result<(), ObjectError> {
                Ok(())
            }
            fn list(&self, _: &str) -> Result<Vec<String>, ObjectError> {
                Ok(Vec::new())
            }
        }

        let drive = Arc::new(TurnedOffMeanwhile::default());
        let h = harness_with_drive(None, drive.clone()).await;
        assert!(drive.state.set(h.state.clone()).is_ok());
        for bytes in [&b"one"[..], b"two", b"three"] {
            let hash = seed_in(&h, bytes, Collection::Archive, None).await;
            let key = ContentSha256::from_hex(&hash).expect("hex");
            h.state.blobs.put(&key, bytes).expect("put");
        }
        h.state
            .store
            .meta()
            .set_cold_choice(Collection::Archive, Some(Tier::SharePoint), "op", 1)
            .await
            .expect("on");
        crate::cold::graph_pass_now(&h.state).await;
        assert_eq!(drive.uploads.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    const POLICY_COLD: &str = r#"{"version": 2,
        "cold_stores": {"contract": ["sharepoint", "s3"], "docs": ["onedrive"]},
        "grants": [
        {"org": "o1", "role_key": "sm.k01", "collection": "contract", "access": "write", "customers": ["K01"]},
        {"org": "o1", "role_key": "admin", "collection": "contract", "access": "write", "customers": "*"},
        {"org": "o1", "role_key": "reader", "collection": "docs", "access": "read", "customers": "*"},
        {"org": "o1", "role_key": "operator", "collection": "docs", "access": "write", "customers": "*"}
    ]}"#;

    fn cold_req(collection: &str, tier: Option<&str>) -> Request<Body> {
        Request::builder()
            .method("POST")
            .uri(format!("/api/v1/collections/{collection}/cold"))
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(serde_json::json!({"tier": tier}).to_string()))
            .expect("request")
    }

    /// T-A3c (O-2): a collection's cold store is chosen among those the policy
    /// allows, by a caller who may write the whole collection; the choice
    /// records who made it. A store the policy does not allow is refused
    /// (422), a per-customer writer or a reader is refused (403), and `null`
    /// clears the choice. Anyone who may read sees what is allowed and chosen.
    /// Disable: drop the `allowed.contains` filter, or accept any write scope
    /// (not only `Scope::All`) in `api_collections::choose_cold`.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_cold_store_is_chosen_within_the_policy_by_an_operator() {
        let h = harness_with(Some(POLICY_COLD)).await;
        let view = |uri: &'static str, role: &'static str| {
            let h = &h;
            async move {
                let (status, _, body) = send(h, as_role(get_req(uri), role)).await;
                (
                    status,
                    serde_json::from_str::<serde_json::Value>(&body)
                        .unwrap_or(serde_json::Value::Null),
                )
            }
        };
        let (status, v) = view("/api/v1/collections/docs/cold", "reader").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(v["allowed"], serde_json::json!(["onedrive"]));
        assert_eq!(v["chosen"], serde_json::Value::Null);

        let (status, _, body) = send(
            &h,
            as_role(cold_req("docs", Some("sharepoint")), "operator"),
        )
        .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
        let (status, _, body) =
            send(&h, as_role(cold_req("docs", Some("onedrive")), "reader")).await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
        let (status, _, body) =
            send(&h, as_role(cold_req("docs", Some("onedrive")), "operator")).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let v: serde_json::Value = serde_json::from_str(&body).expect("json");
        assert_eq!(v["chosen"], "onedrive");
        assert_eq!(v["chosen_by"], "oidc:t");

        let (status, _, body) = send(&h, as_role(cold_req("contract", Some("s3")), "sm.k01")).await;
        assert_eq!(
            status,
            StatusCode::FORBIDDEN,
            "a per-customer writer: {body}"
        );
        let (status, _, _) = send(&h, as_role(cold_req("contract", Some("s3")), "admin")).await;
        assert_eq!(status, StatusCode::OK);
        let (status, v) = view("/api/v1/collections/contract/cold", "sm.k01").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(v["allowed"], serde_json::json!(["sharepoint", "s3"]));
        assert_eq!(v["chosen"], "s3");
        let (status, _) = view("/api/v1/collections/contract/cold", "reader").await;
        assert_eq!(status, StatusCode::FORBIDDEN, "no contract grant");

        let (status, _, _) = send(&h, as_role(cold_req("docs", None), "operator")).await;
        assert_eq!(status, StatusCode::OK);
        let choices = h.state.store.meta().cold_choices().await.expect("read");
        assert_eq!(choices.len(), 1, "docs cleared, contract kept");
        assert_eq!(choices[&Collection::Contract].chosen_by, "oidc:t");
        let (status, _, _) = send(&h, as_role(cold_req("archive", Some("s3")), "admin")).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }

    /// Disable: answer the read scope for `write` in `api_collections::access`.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_access_answer_is_the_callers_own_scope() {
        let h = harness_with(Some(POLICY_V2)).await;
        let get = |uri: &'static str, role: &'static str| {
            let h = &h;
            async move {
                let (status, _, body) = send(h, as_role(get_req(uri), role)).await;
                assert_eq!(status, StatusCode::OK, "{body}");
                serde_json::from_str::<serde_json::Value>(&body).expect("json")
            }
        };
        let v = get("/api/v1/collections/docs/access", "reader").await;
        assert_eq!(v["read"], "*");
        assert_eq!(v["write"], serde_json::json!([]));
        let v = get("/api/v1/collections/docs/access", "operator").await;
        assert_eq!(v["write"], "*");
        let v = get("/api/v1/collections/contract/access", "sm.k01").await;
        assert_eq!(v["read"], serde_json::json!(["K01"]));
        assert_eq!(v["write"], serde_json::json!(["K01"]));
        let v = get("/api/v1/collections/contract/access", "paperless.admin").await;
        assert_eq!(
            v["read"],
            serde_json::json!([]),
            "an archive grant opens no contract"
        );
        let (status, _, _) = send(&h, get_req("/api/v1/collections/archive/access")).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }
}
