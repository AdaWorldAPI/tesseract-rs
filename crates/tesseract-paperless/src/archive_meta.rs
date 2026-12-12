//! Filing metadata for the archive: definitions (correspondent, document
//! type, tag), their assignments to documents, and the "reviewed" flag.
//!
//! # The three tables
//!
//! | table | one row per | columns |
//! |---|---|---|
//! | [`TAXONOMY_TABLE`] | `(kind, definition_id)` | kind, definition_id, name, match_algorithm, match_pattern, case_insensitive, retired, created_at_unix_ms |
//! | [`ASSIGNMENTS_TABLE`] | `(document, kind, definition_id)` | content_sha256_hex, kind, definition_id, source, assigned_at_unix_ms |
//! | [`REVIEWS_TABLE`] | reviewed document | content_sha256_hex, reviewed_at_unix_ms |
//! | [`CUSTOMERS_TABLE`] | document with a customer | content_sha256_hex, customer_code, assigned_at_unix_ms |
//! | [`DETAILS_TABLE`] | document with a title, created day or ASN | content_sha256_hex, title, created_day, asn, updated_ms |
//! | [`NOTES_TABLE`] | note on a document | note_id, content_sha256_hex, text, author, created_ms |
//! | [`SAVED_VIEWS_TABLE`] | saved document-list query | view_id, owner, name, query, created_ms |
//! | [`HISTORY_TABLE`] | what was done to a document | entry_id, content_sha256_hex, at_ms, actor, action, detail |
//! | [`TRASH_TABLE`] | document in the trash | content_sha256_hex, trashed_ms, trashed_by |
//! | [`COLLECTIONS_TABLE`] | document outside the archive collection | content_sha256_hex, collection, assigned_at_unix_ms |
//!
//! # Trash
//!
//! The paperless-ngx soft delete. A document is in the trash exactly when it
//! has a row here; the document row, its original and its other metadata stay
//! untouched, so restoring is removing the row. Trashing an already trashed
//! document keeps the original `trashed_ms`. [`MetaStore::forget_document`]
//! (the permanent delete) and [`MetaStore::reconcile`] remove a document's
//! trash row with the rest of its metadata.
//!
//! # Saved views
//!
//! The paperless-ngx "save view": a named, stored document-list query. `query`
//! is the canonical filter query string the web crate builds (known keys only,
//! possibly empty for "all documents"); this module stores it as text and does
//! not interpret it. A view belongs to its `owner` (the caller's subject, `None`
//! when sign-in is off) and is listed and deleted only for that owner. Saved
//! views are not document metadata: [`MetaStore::forget_document`] and
//! [`MetaStore::reconcile`] never touch them.
//!
//! # Notes
//!
//! The paperless-ngx "Notes" tab: a document carries any number of short notes,
//! each with its text, an optional author and a time. A note is identified by
//! `(content_sha256_hex, note_id)`: ids are per document, assigned under the
//! write lock as `max(that document's largest id + 1, created ms)`, and a caller
//! must never identify a note by `note_id` alone. The text is stored
//! trimmed, 1 to [`MAX_NOTE_CHARS`] characters. A note belongs to one document:
//! [`MetaStore::delete_note`] removes a note only through its own document's
//! hash.
//!
//! # Details: title, created day, archive serial number
//!
//! The paperless-ngx "Details" fields that are not filing definitions. All
//! three are optional; a document whose three are all empty has no row. The
//! created day is the date printed on the document, stored as text
//! `YYYY-MM-DD` (a calendar day has no time zone, and the text sorts as the
//! date does). The archive serial number (ASN) is a positive integer that is
//! **unique across the archive**: [`MetaStore::set_details`] refuses an ASN
//! another document holds and writes nothing ([`MetaError::AsnTaken`]).
//!
//! # The customer is an access fact, not a filing definition
//!
//! A document's customer decides who may see it (the web crate's customer
//! policy), so it is not a [`MetaKind`]: a definition can be renamed, retired
//! and suggested by AUTO, and none of that may move a document between
//! customers. The code is the report-rs customer code (`K01`), validated by
//! [`valid_customer_code`], at most one per document. Only an explicit action
//! writes it: nothing here infers a customer from a document's content.
//!
//! # Why they are NOT columns of `documents`
//!
//! `crate::store::LanceStore::put` is a whole-row `merge_insert`: a second
//! `put` of the same hash rewrites every column of the document row. Metadata
//! stored there would be overwritten by any direct re-`put`, a double upload
//! or a future writer. Keeping it in its own tables makes that a non-event
//! (spec R2, gate G1). The exposure is at the store level, not on the web
//! path, which dedups before `put`.
//!
//! # Ids are filing ids, never classids
//!
//! `definition_id` is a consumer-local filing id, `max + 1` per kind and
//! never reused, even after a retire. It is NOT an OGAR classid and is never
//! passed to `NodeGuid`, `FacetCascade` or `mint_for` (spec F10).
//!
//! # Rules are plain columns
//!
//! `match_algorithm` (paperless numbering), `match_pattern` and
//! `case_insensitive` are stored as plain columns. This module knows exactly
//! one algorithm number, [`MATCH_AUTO`]. The conversion to `MatchRule` lives
//! in glue under `all(store, matching)`, because `store` must not imply
//! `matching` (spec R1). New definitions default to AUTO with
//! `case_insensitive = true`, as the paperless-ngx UI does; the model's own
//! default (ANY with an empty pattern) would leave a new definition dead on
//! both tiers.
//!
//! # Delete order contract
//!
//! Callers delete the document row FIRST, then call
//! [`MetaStore::forget_document`]. A crash between the two leaves orphan
//! metadata rows (swept by [`MetaStore::reconcile`]), never a document whose
//! metadata is gone (spec R2a).
//!
//! # Nothing here marks a document reviewed as a side effect
//!
//! [`MetaStore::assign`] and [`MetaStore::unassign`] never touch the reviews
//! table. Only [`MetaStore::mark_reviewed`] writes it, only
//! [`MetaStore::mark_unreviewed`] (or a forget/reconcile) removes from it
//! (spec R3a, gate G5).
//!
//! # Concurrency
//!
//! Every write goes through one async mutex inside [`MetaStore`], so the
//! read-then-write operations are serialized by the store itself, not by an
//! assumption about its callers. A web server serves requests concurrently:
//! without the lock, two `create_definition` calls for one kind can read the
//! same `max`, mint the same `definition_id`, and the second `merge_insert`
//! silently overwrites the first definition (and a single-valued `assign`
//! racing another can leave two rows). Reads take no lock. The lock is
//! per process: two processes on one archive are still not serialized.

use std::collections::HashSet;
use std::sync::Arc;

use arrow_array::{
    Array, BooleanArray, Int64Array, RecordBatch, RecordBatchIterator, StringArray, UInt32Array,
    UInt64Array, UInt8Array,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use futures::TryStreamExt;
use lancedb::query::{ExecutableQuery, QueryBase};
use lancedb::{Connection, Table};

use crate::store::StoreError;

mod fields;
pub use fields::{
    check_template, render_storage_path, CustomFieldRow, DocumentPathRow, FieldType, FieldValueRow,
    PathContext, StoragePathRow, CUSTOM_FIELDS_TABLE, DOCUMENT_PATHS_TABLE, FIELD_VALUES_TABLE,
    MAX_NAME_CHARS, MAX_TEMPLATE_CHARS, PATH_PLACEHOLDERS, STORAGE_PATHS_TABLE,
};
mod collections;
pub use collections::{Collection, CollectionRow, Supersede, COLLECTIONS_TABLE};
mod placements;
pub use placements::{PlacementRow, Tier, PLACEMENTS_TABLE};
mod cold_choices;
pub use cold_choices::{ColdChoiceRow, COLD_CHOICES_TABLE};
mod deletion_decisions;
pub use deletion_decisions::{
    DecisionKind, DeletionDecisionRow, DELETION_DECISIONS_TABLE, MAX_DECISION_REASON_CHARS,
};
mod wiki_places;
pub use wiki_places::{
    normalize_wiki_path, WikiPlaceRow, MAX_WIKI_DEPTH, MAX_WIKI_SEGMENT_CHARS, WIKI_PLACES_TABLE,
};
mod history;
pub use history::{
    HistoryAction, HistoryEvent, HistoryRow, HISTORY_TABLE, MAX_HISTORY_DETAIL_CHARS,
};
mod share_links;
mod workflows;
pub use share_links::{
    valid_share_slug, ShareFileVersion, ShareLinkRow, MAX_SHARE_SLUG_CHARS, MIN_SHARE_SLUG_CHARS,
    SHARE_LINKS_TABLE,
};
#[cfg(feature = "matching")]
pub use workflows::workflow_actions;
pub use workflows::{
    glob_matches, NewWorkflow, WorkflowAction, WorkflowRow, MAX_WORKFLOW_ACTIONS,
    MAX_WORKFLOW_MATCH_ALGORITHM, MAX_WORKFLOW_NAME_CHARS, MAX_WORKFLOW_PATTERN_CHARS,
    WORKFLOWS_TABLE,
};

/// Definitions table name.
pub const TAXONOMY_TABLE: &str = "taxonomy";
/// Assignments table name.
pub const ASSIGNMENTS_TABLE: &str = "assignments";
/// Reviews table name.
pub const REVIEWS_TABLE: &str = "reviews";
/// Customers table name: one row per document that has a customer.
pub const CUSTOMERS_TABLE: &str = "customers";

/// Details table name: one row per document with a title, created day or ASN.
pub const DETAILS_TABLE: &str = "details";

/// Notes table name: one row per note on a document.
pub const NOTES_TABLE: &str = "notes";

/// Saved views table name: one row per saved view.
pub const SAVED_VIEWS_TABLE: &str = "saved_views";

/// Trash table name: one row per document in the trash.
pub const TRASH_TABLE: &str = "trash";

/// Longest saved-view name accepted, in characters (after trimming).
pub const MAX_VIEW_NAME_CHARS: usize = 128;

/// Longest saved-view query accepted, in characters.
pub const MAX_VIEW_QUERY_CHARS: usize = 2000;

/// Longest note accepted, in characters (after trimming).
pub const MAX_NOTE_CHARS: usize = 2000;

/// Longest title accepted, in characters (after trimming).
pub const MAX_TITLE_CHARS: usize = 256;

/// Longest customer code accepted.
pub const MAX_CUSTOMER_CODE: usize = 32;

/// `true` for a customer code: 1 to [`MAX_CUSTOMER_CODE`] ASCII letters,
/// digits, `-` or `_`. Anything else is refused rather than normalised, so a
/// code is the same string in the policy, the table and report-rs.
#[must_use]
pub fn valid_customer_code(code: &str) -> bool {
    !code.is_empty()
        && code.len() <= MAX_CUSTOMER_CODE
        && code
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// paperless-ngx's `MATCH_AUTO` number. The ONLY algorithm number store code
/// knows; converting a stored number to a `MatchRule` is glue under
/// `all(store, matching)`.
pub const MATCH_AUTO: u8 = 6;

/// Column names, named once so a rename cannot desync a schema from a builder.
mod col {
    pub const KIND: &str = "kind";
    pub const DEFINITION_ID: &str = "definition_id";
    pub const NAME: &str = "name";
    pub const MATCH_ALGORITHM: &str = "match_algorithm";
    pub const MATCH_PATTERN: &str = "match_pattern";
    pub const CASE_INSENSITIVE: &str = "case_insensitive";
    pub const RETIRED: &str = "retired";
    pub const CREATED_AT: &str = "created_at_unix_ms";
    pub const HASH: &str = "content_sha256_hex";
    pub const SOURCE: &str = "source";
    pub const ASSIGNED_AT: &str = "assigned_at_unix_ms";
    pub const REVIEWED_AT: &str = "reviewed_at_unix_ms";
    pub const CUSTOMER: &str = "customer_code";
    pub const TITLE: &str = "title";
    pub const CREATED_DAY: &str = "created_day";
    pub const ASN: &str = "asn";
    pub const UPDATED_AT: &str = "updated_ms";
    pub const NOTE_ID: &str = "note_id";
    pub const TEXT: &str = "text";
    pub const AUTHOR: &str = "author";
    pub const CREATED_MS: &str = "created_ms";
    pub const VIEW_ID: &str = "view_id";
    pub const OWNER: &str = "owner";
    pub const QUERY: &str = "query";
    pub const ON_DASHBOARD: &str = "on_dashboard";
    pub const IN_SIDEBAR: &str = "in_sidebar";
    pub const TRASHED_MS: &str = "trashed_ms";
    pub const TRASHED_BY: &str = "trashed_by";
}

/// What a definition files documents under.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MetaKind {
    /// Who the document is from. Single-valued.
    Correspondent,
    /// What sort of document it is. Single-valued.
    DocumentType,
    /// A label; a document has a set of them.
    Tag,
}

impl MetaKind {
    /// The stored spelling.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Correspondent => "correspondent",
            Self::DocumentType => "document_type",
            Self::Tag => "tag",
        }
    }

    /// Inverse of [`Self::as_str`]; `None` for anything else.
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "correspondent" => Some(Self::Correspondent),
            "document_type" => Some(Self::DocumentType),
            "tag" => Some(Self::Tag),
            _ => None,
        }
    }

    /// A document has at most one correspondent and one document type; tags
    /// are a set.
    #[must_use]
    pub fn is_single_valued(self) -> bool {
        !matches!(self, Self::Tag)
    }
}

/// Provenance of an assignment. Shown in the UI; has no effect on mining.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Source {
    /// A person set it.
    Manual,
    /// A non-AUTO matching rule set it at ingest.
    Rule,
    /// A person accepted an AUTO suggestion.
    AutoAccepted,
}

impl Source {
    /// The stored spelling.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Manual => "manual",
            Self::Rule => "rule",
            Self::AutoAccepted => "auto_accepted",
        }
    }

    /// Inverse of [`Self::as_str`]; `None` for anything else.
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "manual" => Some(Self::Manual),
            "rule" => Some(Self::Rule),
            "auto_accepted" => Some(Self::AutoAccepted),
            _ => None,
        }
    }
}

/// One definition, as stored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DefinitionRow {
    /// Which kind of filing entity this is.
    pub kind: MetaKind,
    /// Consumer-local filing id, `max + 1` per kind, never reused.
    pub definition_id: u32,
    /// Display name, unique per kind (retired ones included).
    pub name: String,
    /// paperless-ngx numbering. See [`MATCH_AUTO`].
    pub match_algorithm: u8,
    /// The rule's pattern, possibly empty.
    pub match_pattern: String,
    /// Whether matching ignores case.
    pub case_insensitive: bool,
    /// Retired definitions keep their row (and id) but take no new assignments.
    pub retired: bool,
    /// Creation time, milliseconds since the Unix epoch.
    pub created_at_unix_ms: i64,
}

/// One assignment, as stored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssignmentRow {
    /// Hex `content_sha256` of the document.
    pub content_sha256_hex: String,
    /// Kind of the assigned definition.
    pub kind: MetaKind,
    /// Id of the assigned definition.
    pub definition_id: u32,
    /// How the assignment came about.
    pub source: Source,
    /// Assignment time, milliseconds since the Unix epoch.
    pub assigned_at_unix_ms: i64,
}

/// One review flag, as stored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReviewRow {
    /// Hex `content_sha256` of the document.
    pub content_sha256_hex: String,
    /// When it was marked reviewed, milliseconds since the Unix epoch.
    pub reviewed_at_unix_ms: i64,
}

/// One document's details, as stored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DetailsRow {
    /// Hex `content_sha256` of the document.
    pub content_sha256_hex: String,
    /// The title, trimmed, at most [`MAX_TITLE_CHARS`] characters.
    pub title: Option<String>,
    /// The day printed on the document, `YYYY-MM-DD`.
    pub created_day: Option<String>,
    /// The archive serial number, a positive integer unique in the archive.
    pub asn: Option<u32>,
    /// When the details were last written, milliseconds since the Unix epoch.
    pub updated_ms: i64,
}

/// One note on a document, as stored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NoteRow {
    /// Unique within its document only: a note's identity is
    /// `(content_sha256_hex, note_id)`, never `note_id` alone (two documents
    /// can hold the same number). Allocated under the write lock as `max(largest id on the document + 1, created_ms)`, so a
    /// note added after a snapshot was taken cannot take the id of a note the
    /// snapshot still holds, as long as the clock did not run backwards.
    pub note_id: u64,
    /// Hex `content_sha256` of the document the note belongs to.
    pub content_sha256_hex: String,
    /// The note, trimmed, 1 to [`MAX_NOTE_CHARS`] characters.
    pub text: String,
    /// Who wrote it (the caller's subject), `None` when sign-in is off.
    pub author: Option<String>,
    /// When it was written, milliseconds since the Unix epoch.
    pub created_ms: i64,
}

/// One saved view, as stored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SavedViewRow {
    /// Unique across the archive. Allocated as `max(largest id + 1,
    /// created_ms)`, so a view added after a snapshot was taken cannot take the
    /// id of a view the snapshot still holds, as long as the clock did not run
    /// backwards.
    pub view_id: u64,
    /// Who owns the view (the caller's subject), `None` when sign-in is off.
    pub owner: Option<String>,
    /// The view's name, trimmed, 1 to [`MAX_VIEW_NAME_CHARS`] characters.
    pub name: String,
    /// The canonical filter query string, at most [`MAX_VIEW_QUERY_CHARS`]
    /// characters; empty means "all documents".
    pub query: String,
    /// When it was saved, milliseconds since the Unix epoch.
    pub created_ms: i64,
    /// Shown as a widget on the dashboard (paperless-ngx `show_on_dashboard`).
    pub on_dashboard: bool,
    /// Listed in the main menu (paperless-ngx `show_in_sidebar`).
    pub in_sidebar: bool,
}

/// One document in the trash, as stored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrashRow {
    /// Hex `content_sha256` of the trashed document.
    pub content_sha256_hex: String,
    /// When it was moved to the trash, milliseconds since the Unix epoch.
    pub trashed_ms: i64,
    /// Who trashed it (the caller's subject), `None` when sign-in is off.
    pub trashed_by: Option<String>,
}

/// `true` for the stored form of a document hash: 64 lowercase hex digits.
fn hash_form_ok(h: &str) -> bool {
    h.len() == 64 && h.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// The storage paths and custom fields of a snapshot that an import did not
/// write (invalid template, name taken, or another type under the id). A
/// restore that holds documents keeps this list for its retries
/// ([`MetaStore::import_held`]): the retry cannot tell from the store alone
/// whether a local definition under such an id is the snapshot's own.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ImportRejections {
    /// Rejected storage path ids.
    pub storage_paths: Vec<u32>,
    /// Rejected custom field ids.
    pub custom_fields: Vec<u32>,
}

/// Every metadata row at one moment: what the S3 copy keeps and a restore
/// writes back ([`MetaStore::export`], [`MetaStore::import`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MetaSnapshot {
    /// Every definition, retired ones included, with its id.
    pub definitions: Vec<DefinitionRow>,
    /// Every assignment.
    pub assignments: Vec<AssignmentRow>,
    /// Every review flag.
    pub reviews: Vec<ReviewRow>,
    /// Every document's customer, as `(hash, customer code)`, sorted by hash.
    /// A snapshot taken before customers existed has none.
    pub customers: Vec<(String, String)>,
    /// Every document outside the archive collection, as `(hash, collection)`,
    /// sorted by hash. A snapshot taken before collections existed has none,
    /// so every document restores into the archive collection.
    pub collections: Vec<CollectionRow>,
    /// Every document's title, created day and ASN, sorted by hash. A
    /// snapshot taken before details existed has none.
    pub details: Vec<DetailsRow>,
    /// Every note, sorted by `note_id`. A snapshot taken before notes existed
    /// has none.
    pub notes: Vec<NoteRow>,
    /// Every saved view, sorted by `view_id`. A snapshot taken before saved
    /// views existed has none.
    pub saved_views: Vec<SavedViewRow>,
    /// Every document in the trash, sorted by hash. A snapshot taken before
    /// the trash existed has none.
    pub trash: Vec<TrashRow>,
    /// Every storage path, retired ones included, by id. A snapshot taken
    /// before storage paths existed has none.
    pub storage_paths: Vec<StoragePathRow>,
    /// Every document's storage path, by hash.
    pub document_paths: Vec<DocumentPathRow>,
    /// Every custom field, retired ones included, by id.
    pub custom_fields: Vec<CustomFieldRow>,
    /// Every custom field value, by hash then field.
    pub field_values: Vec<FieldValueRow>,
    /// Every history row, by document then id. A snapshot taken before the
    /// history existed has none.
    pub history: Vec<HistoryRow>,
    /// Every share link, oldest first. A snapshot taken before share links
    /// existed has none.
    pub share_links: Vec<ShareLinkRow>,
    /// Every workflow, in run order. A snapshot taken before workflows
    /// existed has none.
    pub workflows: Vec<WorkflowRow>,
    /// The ids of deleted workflows, ascending. They are never given to a
    /// new workflow, and a restore keeps them reserved.
    pub deleted_workflow_ids: Vec<u32>,
    /// Every placed document's wiki place, sorted by hash. A snapshot taken
    /// before wiki places existed has none.
    pub wiki_places: Vec<WikiPlaceRow>,
    /// Every placement of an original in a cold store, sorted. A snapshot
    /// taken before placements existed has none.
    pub placements: Vec<PlacementRow>,
    /// Every collection's chosen cold store, sorted. A snapshot taken before
    /// cold choices existed has none. Restored only by a full restore, with
    /// the saved views: a choice belongs to no document.
    pub cold_choices: Vec<ColdChoiceRow>,
    /// Every recorded deletion decision, sorted, its document live or gone. A
    /// snapshot taken before decisions existed has none.
    pub deletion_decisions: Vec<DeletionDecisionRow>,
}

/// What [`MetaStore::reconcile`] removed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetaReconcileReport {
    /// Assignment rows removed (rows, not distinct documents).
    pub assignments_removed: usize,
    /// Review rows removed.
    pub reviews_removed: usize,
    /// Customer rows removed.
    pub customers_removed: usize,
    /// Details rows removed.
    pub details_removed: usize,
    /// Note rows removed.
    pub notes_removed: usize,
}

/// Why a metadata operation failed.
#[derive(Debug)]
pub enum MetaError {
    /// The underlying store failed.
    Store(StoreError),
    /// A definition of this kind (retired or not) already has this name.
    NameTaken {
        /// The kind that already holds the name.
        kind: MetaKind,
        /// The contested (trimmed) name.
        name: String,
    },
    /// No such definition, or it is retired and cannot take assignments.
    UnknownDefinition {
        /// The kind looked up.
        kind: MetaKind,
        /// The id looked up.
        definition_id: u32,
    },
    /// A customer code [`valid_customer_code`] refuses.
    InvalidCustomer,
    /// Another document already holds this archive serial number.
    AsnTaken {
        /// The contested number.
        asn: u32,
    },
    /// A title, created day or ASN [`MetaStore::set_details`] refuses; the
    /// text names the field.
    InvalidDetails(&'static str),
    /// A note text [`MetaStore::add_note`] refuses; the text names the problem.
    InvalidNote(&'static str),
    /// A saved-view name or query [`MetaStore::add_saved_view`] refuses; the
    /// text names the problem.
    InvalidView(&'static str),
    /// A storage path or custom field name already in use.
    NameInUse(String),
    /// A storage path or custom field name that is empty or too long.
    InvalidField(&'static str),
    /// A storage path template [`check_template`] refuses.
    InvalidTemplate(&'static str),
    /// A custom field value its type refuses.
    InvalidValue(&'static str),
    /// No such storage path, or it is retired and takes no new documents.
    UnknownStoragePath(u32),
    /// No such custom field, or it is retired and takes no new values.
    UnknownField(u32),
    /// A share link [`MetaStore::add_share_link`] refuses; the text names the
    /// problem.
    InvalidShareLink(&'static str),
    /// A workflow [`MetaStore::add_workflow`] refuses; the text names the
    /// problem.
    InvalidWorkflow(&'static str),
}

impl core::fmt::Display for MetaError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Store(e) => write!(f, "{e}"),
            Self::NameTaken { kind, name } => {
                write!(f, "a {} named {name:?} already exists", kind.as_str())
            }
            Self::UnknownDefinition {
                kind,
                definition_id,
            } => write!(
                f,
                "no usable {} definition with id {definition_id}",
                kind.as_str()
            ),
            Self::InvalidCustomer => write!(
                f,
                "a customer code is 1 to {MAX_CUSTOMER_CODE} letters, digits, '-' or '_'"
            ),
            Self::AsnTaken { asn } => {
                write!(f, "the archive serial number {asn} is already taken")
            }
            Self::InvalidDetails(what) => write!(f, "invalid {what}"),
            Self::InvalidNote(what) => write!(f, "invalid note: {what}"),
            Self::InvalidView(what) => write!(f, "invalid saved view: {what}"),
            Self::NameInUse(name) => write!(f, "the name {name:?} is already in use"),
            Self::InvalidField(what) | Self::InvalidTemplate(what) | Self::InvalidValue(what) => {
                write!(f, "{what}")
            }
            Self::UnknownStoragePath(id) => write!(f, "no usable storage path with id {id}"),
            Self::UnknownField(id) => write!(f, "no usable custom field with id {id}"),
            Self::InvalidShareLink(what) => write!(f, "invalid share link: {what}"),
            Self::InvalidWorkflow(what) => write!(f, "invalid workflow: {what}"),
        }
    }
}

impl std::error::Error for MetaError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Store(e) => Some(e),
            _ => None,
        }
    }
}

impl From<StoreError> for MetaError {
    fn from(e: StoreError) -> Self {
        Self::Store(e)
    }
}

impl From<lancedb::Error> for MetaError {
    fn from(e: lancedb::Error) -> Self {
        Self::Store(StoreError::Db(e))
    }
}

fn taxonomy_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new(col::KIND, DataType::Utf8, false),
        Field::new(col::DEFINITION_ID, DataType::UInt32, false),
        Field::new(col::NAME, DataType::Utf8, false),
        Field::new(col::MATCH_ALGORITHM, DataType::UInt8, false),
        Field::new(col::MATCH_PATTERN, DataType::Utf8, false),
        Field::new(col::CASE_INSENSITIVE, DataType::Boolean, false),
        Field::new(col::RETIRED, DataType::Boolean, false),
        Field::new(col::CREATED_AT, DataType::Int64, false),
    ]))
}

fn assignments_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new(col::HASH, DataType::Utf8, false),
        Field::new(col::KIND, DataType::Utf8, false),
        Field::new(col::DEFINITION_ID, DataType::UInt32, false),
        Field::new(col::SOURCE, DataType::Utf8, false),
        Field::new(col::ASSIGNED_AT, DataType::Int64, false),
    ]))
}

fn customers_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new(col::HASH, DataType::Utf8, false),
        Field::new(col::CUSTOMER, DataType::Utf8, false),
        Field::new(col::ASSIGNED_AT, DataType::Int64, false),
    ]))
}

fn details_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new(col::HASH, DataType::Utf8, false),
        Field::new(col::TITLE, DataType::Utf8, true),
        Field::new(col::CREATED_DAY, DataType::Utf8, true),
        Field::new(col::ASN, DataType::UInt32, true),
        Field::new(col::UPDATED_AT, DataType::Int64, false),
    ]))
}

fn notes_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new(col::NOTE_ID, DataType::UInt64, false),
        Field::new(col::HASH, DataType::Utf8, false),
        Field::new(col::TEXT, DataType::Utf8, false),
        Field::new(col::AUTHOR, DataType::Utf8, true),
        Field::new(col::CREATED_MS, DataType::Int64, false),
    ]))
}

fn saved_views_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new(col::VIEW_ID, DataType::UInt64, false),
        Field::new(col::OWNER, DataType::Utf8, true),
        Field::new(col::NAME, DataType::Utf8, false),
        Field::new(col::QUERY, DataType::Utf8, false),
        Field::new(col::CREATED_MS, DataType::Int64, false),
        // Nullable: a table created before these existed gains them as all
        // nulls (see `MetaStore::open`), and null reads as `false`.
        Field::new(col::ON_DASHBOARD, DataType::Boolean, true),
        Field::new(col::IN_SIDEBAR, DataType::Boolean, true),
    ]))
}

/// The display-flag columns of `saved_views_schema`, for adding them to a
/// table created before they existed.
fn saved_view_flag_fields() -> Vec<Field> {
    vec![
        Field::new(col::ON_DASHBOARD, DataType::Boolean, true),
        Field::new(col::IN_SIDEBAR, DataType::Boolean, true),
    ]
}

fn trash_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new(col::HASH, DataType::Utf8, false),
        Field::new(col::TRASHED_MS, DataType::Int64, false),
        Field::new(col::TRASHED_BY, DataType::Utf8, true),
    ]))
}

fn reviews_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new(col::HASH, DataType::Utf8, false),
        Field::new(col::REVIEWED_AT, DataType::Int64, false),
    ]))
}

/// Open the table if it exists, else create it empty. Open first, exactly as
/// `LanceStore::connect` does: `create_empty_table` in `exist_ok` mode refuses
/// an existing table whose schema differs.
async fn open_or_create(
    db: &Connection,
    name: &str,
    schema: SchemaRef,
) -> Result<Table, StoreError> {
    match db.open_table(name).execute().await {
        Ok(t) => Ok(t),
        Err(lancedb::Error::TableNotFound { .. }) => Ok(db
            .create_empty_table(name, schema)
            .mode(lancedb::database::CreateTableMode::exist_ok(|req| req))
            .execute()
            .await?),
        Err(e) => Err(e.into()),
    }
}

/// Escape a string for a single-quoted SQL literal, exactly as `store.rs`.
fn sql_quote(s: &str) -> String {
    s.replace('\'', "''")
}

/// `'a', 'b', ...` for an SQL `IN` list.
fn sql_in_list(values: &[String]) -> String {
    values
        .iter()
        .map(|v| format!("'{}'", sql_quote(v)))
        .collect::<Vec<_>>()
        .join(", ")
}

fn typed<'a, T: 'static>(batch: &'a RecordBatch, name: &'static str) -> Result<&'a T, StoreError> {
    batch
        .column_by_name(name)
        .ok_or(StoreError::Malformed(name))?
        .as_any()
        .downcast_ref::<T>()
        .ok_or(StoreError::Malformed(name))
}

async fn collect(table: &Table, only_if: Option<String>) -> Result<Vec<RecordBatch>, StoreError> {
    let stream = match only_if {
        Some(p) => table.query().only_if(p).execute().await?,
        None => table.query().execute().await?,
    };
    Ok(stream.try_collect().await?)
}

/// `merge_insert` one batch on `keys` (update on match, insert otherwise) —
/// the same call shape as `LanceStore::put`.
async fn upsert(
    table: &Table,
    keys: &[&str],
    batch: RecordBatch,
    schema: SchemaRef,
) -> Result<(), StoreError> {
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let mut merge = table.merge_insert(keys);
    merge
        .when_matched_update_all(None)
        .when_not_matched_insert_all();
    merge.execute(Box::new(reader)).await?;
    Ok(())
}

fn definition_batch(d: &DefinitionRow) -> Result<RecordBatch, StoreError> {
    RecordBatch::try_new(
        taxonomy_schema(),
        vec![
            Arc::new(StringArray::from(vec![d.kind.as_str()])),
            Arc::new(UInt32Array::from(vec![d.definition_id])),
            Arc::new(StringArray::from(vec![d.name.as_str()])),
            Arc::new(UInt8Array::from(vec![d.match_algorithm])),
            Arc::new(StringArray::from(vec![d.match_pattern.as_str()])),
            Arc::new(BooleanArray::from(vec![d.case_insensitive])),
            Arc::new(BooleanArray::from(vec![d.retired])),
            Arc::new(Int64Array::from(vec![d.created_at_unix_ms])),
        ],
    )
    .map_err(|_| StoreError::Malformed("taxonomy batch assembly"))
}

fn definitions_from_batches(batches: &[RecordBatch]) -> Result<Vec<DefinitionRow>, StoreError> {
    let mut out = Vec::new();
    for batch in batches {
        let kind = typed::<StringArray>(batch, col::KIND)?;
        let id = typed::<UInt32Array>(batch, col::DEFINITION_ID)?;
        let name = typed::<StringArray>(batch, col::NAME)?;
        let alg = typed::<UInt8Array>(batch, col::MATCH_ALGORITHM)?;
        let pat = typed::<StringArray>(batch, col::MATCH_PATTERN)?;
        let ci = typed::<BooleanArray>(batch, col::CASE_INSENSITIVE)?;
        let retired = typed::<BooleanArray>(batch, col::RETIRED)?;
        let created = typed::<Int64Array>(batch, col::CREATED_AT)?;
        for i in 0..batch.num_rows() {
            out.push(DefinitionRow {
                kind: MetaKind::parse(kind.value(i)).ok_or(StoreError::Malformed(col::KIND))?,
                definition_id: id.value(i),
                name: name.value(i).to_string(),
                match_algorithm: alg.value(i),
                match_pattern: pat.value(i).to_string(),
                case_insensitive: ci.value(i),
                retired: retired.value(i),
                created_at_unix_ms: created.value(i),
            });
        }
    }
    Ok(out)
}

fn assignments_from_batches(batches: &[RecordBatch]) -> Result<Vec<AssignmentRow>, StoreError> {
    let mut out = Vec::new();
    for batch in batches {
        let hash = typed::<StringArray>(batch, col::HASH)?;
        let kind = typed::<StringArray>(batch, col::KIND)?;
        let id = typed::<UInt32Array>(batch, col::DEFINITION_ID)?;
        let source = typed::<StringArray>(batch, col::SOURCE)?;
        let at = typed::<Int64Array>(batch, col::ASSIGNED_AT)?;
        for i in 0..batch.num_rows() {
            out.push(AssignmentRow {
                content_sha256_hex: hash.value(i).to_string(),
                kind: MetaKind::parse(kind.value(i)).ok_or(StoreError::Malformed(col::KIND))?,
                definition_id: id.value(i),
                source: Source::parse(source.value(i)).ok_or(StoreError::Malformed(col::SOURCE))?,
                assigned_at_unix_ms: at.value(i),
            });
        }
    }
    Ok(out)
}

fn customers_from_batches(batches: &[RecordBatch]) -> Result<Vec<(String, String)>, StoreError> {
    let mut out = Vec::new();
    for batch in batches {
        let hash = typed::<StringArray>(batch, col::HASH)?;
        let code = typed::<StringArray>(batch, col::CUSTOMER)?;
        out.extend(
            (0..batch.num_rows()).map(|i| (hash.value(i).to_string(), code.value(i).to_string())),
        );
    }
    Ok(out)
}

fn reviews_from_batches(batches: &[RecordBatch]) -> Result<Vec<ReviewRow>, StoreError> {
    let mut out = Vec::new();
    for batch in batches {
        let hash = typed::<StringArray>(batch, col::HASH)?;
        let at = typed::<Int64Array>(batch, col::REVIEWED_AT)?;
        out.extend((0..batch.num_rows()).map(|i| ReviewRow {
            content_sha256_hex: hash.value(i).to_string(),
            reviewed_at_unix_ms: at.value(i),
        }));
    }
    Ok(out)
}

fn details_batch(d: &DetailsRow) -> Result<RecordBatch, StoreError> {
    details_batch_many(std::slice::from_ref(d))
}

/// One batch holding every row, so a single `merge_insert` writes them all in
/// one atomic commit.
fn details_batch_many(rows: &[DetailsRow]) -> Result<RecordBatch, StoreError> {
    RecordBatch::try_new(
        details_schema(),
        vec![
            Arc::new(StringArray::from(
                rows.iter()
                    .map(|d| d.content_sha256_hex.as_str())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                rows.iter().map(|d| d.title.as_deref()).collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                rows.iter()
                    .map(|d| d.created_day.as_deref())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(UInt32Array::from(
                rows.iter().map(|d| d.asn).collect::<Vec<_>>(),
            )),
            Arc::new(Int64Array::from(
                rows.iter().map(|d| d.updated_ms).collect::<Vec<_>>(),
            )),
        ],
    )
    .map_err(|_| StoreError::Malformed("details batch assembly"))
}

fn details_from_batches(batches: &[RecordBatch]) -> Result<Vec<DetailsRow>, StoreError> {
    let mut out = Vec::new();
    for batch in batches {
        let hash = typed::<StringArray>(batch, col::HASH)?;
        let title = typed::<StringArray>(batch, col::TITLE)?;
        let day = typed::<StringArray>(batch, col::CREATED_DAY)?;
        let asn = typed::<UInt32Array>(batch, col::ASN)?;
        let at = typed::<Int64Array>(batch, col::UPDATED_AT)?;
        for i in 0..batch.num_rows() {
            out.push(DetailsRow {
                content_sha256_hex: hash.value(i).to_string(),
                title: (!title.is_null(i)).then(|| title.value(i).to_string()),
                created_day: (!day.is_null(i)).then(|| day.value(i).to_string()),
                asn: (!asn.is_null(i)).then(|| asn.value(i)),
                updated_ms: at.value(i),
            });
        }
    }
    Ok(out)
}

fn note_batch(n: &NoteRow) -> Result<RecordBatch, StoreError> {
    RecordBatch::try_new(
        notes_schema(),
        vec![
            Arc::new(UInt64Array::from(vec![n.note_id])),
            Arc::new(StringArray::from(vec![n.content_sha256_hex.as_str()])),
            Arc::new(StringArray::from(vec![n.text.as_str()])),
            Arc::new(StringArray::from(vec![n.author.as_deref()])),
            Arc::new(Int64Array::from(vec![n.created_ms])),
        ],
    )
    .map_err(|_| StoreError::Malformed("notes batch assembly"))
}

fn notes_from_batches(batches: &[RecordBatch]) -> Result<Vec<NoteRow>, StoreError> {
    let mut out = Vec::new();
    for batch in batches {
        let id = typed::<UInt64Array>(batch, col::NOTE_ID)?;
        let hash = typed::<StringArray>(batch, col::HASH)?;
        let text = typed::<StringArray>(batch, col::TEXT)?;
        let author = typed::<StringArray>(batch, col::AUTHOR)?;
        let at = typed::<Int64Array>(batch, col::CREATED_MS)?;
        for i in 0..batch.num_rows() {
            out.push(NoteRow {
                note_id: id.value(i),
                content_sha256_hex: hash.value(i).to_string(),
                text: text.value(i).to_string(),
                author: (!author.is_null(i)).then(|| author.value(i).to_string()),
                created_ms: at.value(i),
            });
        }
    }
    Ok(out)
}

fn saved_view_batch(v: &SavedViewRow) -> Result<RecordBatch, StoreError> {
    RecordBatch::try_new(
        saved_views_schema(),
        vec![
            Arc::new(UInt64Array::from(vec![v.view_id])),
            Arc::new(StringArray::from(vec![v.owner.as_deref()])),
            Arc::new(StringArray::from(vec![v.name.as_str()])),
            Arc::new(StringArray::from(vec![v.query.as_str()])),
            Arc::new(Int64Array::from(vec![v.created_ms])),
            Arc::new(BooleanArray::from(vec![Some(v.on_dashboard)])),
            Arc::new(BooleanArray::from(vec![Some(v.in_sidebar)])),
        ],
    )
    .map_err(|_| StoreError::Malformed("saved views batch assembly"))
}

fn saved_views_from_batches(batches: &[RecordBatch]) -> Result<Vec<SavedViewRow>, StoreError> {
    let mut out = Vec::new();
    for batch in batches {
        let id = typed::<UInt64Array>(batch, col::VIEW_ID)?;
        let owner = typed::<StringArray>(batch, col::OWNER)?;
        let name = typed::<StringArray>(batch, col::NAME)?;
        let query = typed::<StringArray>(batch, col::QUERY)?;
        let at = typed::<Int64Array>(batch, col::CREATED_MS)?;
        let on_dashboard = typed::<BooleanArray>(batch, col::ON_DASHBOARD)?;
        let in_sidebar = typed::<BooleanArray>(batch, col::IN_SIDEBAR)?;
        let flag = |a: &BooleanArray, i: usize| !a.is_null(i) && a.value(i);
        for i in 0..batch.num_rows() {
            out.push(SavedViewRow {
                view_id: id.value(i),
                owner: (!owner.is_null(i)).then(|| owner.value(i).to_string()),
                name: name.value(i).to_string(),
                query: query.value(i).to_string(),
                created_ms: at.value(i),
                on_dashboard: flag(on_dashboard, i),
                in_sidebar: flag(in_sidebar, i),
            });
        }
    }
    Ok(out)
}

fn trash_batch(t: &TrashRow) -> Result<RecordBatch, StoreError> {
    RecordBatch::try_new(
        trash_schema(),
        vec![
            Arc::new(StringArray::from(vec![t.content_sha256_hex.as_str()])),
            Arc::new(Int64Array::from(vec![t.trashed_ms])),
            Arc::new(StringArray::from(vec![t.trashed_by.as_deref()])),
        ],
    )
    .map_err(|_| StoreError::Malformed("trash batch assembly"))
}

fn trash_from_batches(batches: &[RecordBatch]) -> Result<Vec<TrashRow>, StoreError> {
    let mut out = Vec::new();
    for batch in batches {
        let hash = typed::<StringArray>(batch, col::HASH)?;
        let at = typed::<Int64Array>(batch, col::TRASHED_MS)?;
        let by = typed::<StringArray>(batch, col::TRASHED_BY)?;
        for i in 0..batch.num_rows() {
            out.push(TrashRow {
                content_sha256_hex: hash.value(i).to_string(),
                trashed_ms: at.value(i),
                trashed_by: (!by.is_null(i)).then(|| by.value(i).to_string()),
            });
        }
    }
    Ok(out)
}

/// A saved-view name as stored: trimmed, 1 to [`MAX_VIEW_NAME_CHARS`]
/// characters.
fn view_name_ok(trimmed: &str) -> bool {
    !trimmed.is_empty() && trimmed.chars().count() <= MAX_VIEW_NAME_CHARS
}

/// A saved-view query as stored: at most [`MAX_VIEW_QUERY_CHARS`] characters,
/// empty allowed.
fn view_query_ok(query: &str) -> bool {
    query.chars().count() <= MAX_VIEW_QUERY_CHARS
}

/// A note text as stored: trimmed, 1 to [`MAX_NOTE_CHARS`] characters.
fn note_text_ok(trimmed: &str) -> bool {
    !trimmed.is_empty() && trimmed.chars().count() <= MAX_NOTE_CHARS
}

/// `true` for the shape `YYYY-MM-DD` (digits and two dashes). Whether the day
/// exists on the calendar is the caller's check; this only keeps a stored value
/// from being free text.
fn day_shape_ok(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 10
        && b.iter().enumerate().all(|(i, c)| {
            if i == 4 || i == 7 {
                *c == b'-'
            } else {
                c.is_ascii_digit()
            }
        })
}

/// The title and created day as stored: a title is already trimmed, not empty
/// and at most [`MAX_TITLE_CHARS`] characters; a day is shaped `YYYY-MM-DD`.
/// The one check behind both [`MetaStore::set_details`] and the import of a
/// snapshot's details. The error names the offending field.
fn details_stored_form_ok(
    title: Option<&str>,
    created_day: Option<&str>,
) -> Result<(), &'static str> {
    if title.is_some_and(|t| t.is_empty() || t != t.trim() || t.chars().count() > MAX_TITLE_CHARS) {
        return Err("title");
    }
    if created_day.is_some_and(|d| !day_shape_ok(d)) {
        return Err("created day");
    }
    Ok(())
}

fn hashes_from_batches(batches: &[RecordBatch]) -> Result<Vec<String>, StoreError> {
    let mut out = Vec::new();
    for batch in batches {
        let hash = typed::<StringArray>(batch, col::HASH)?;
        out.extend((0..batch.num_rows()).map(|i| hash.value(i).to_string()));
    }
    Ok(out)
}

/// Handles to the metadata tables.
pub struct MetaStore {
    taxonomy: Table,
    assignments: Table,
    reviews: Table,
    customers: Table,
    collections: Table,
    details: Table,
    notes: Table,
    saved_views: Table,
    trash: Table,
    storage_paths: Table,
    document_paths: Table,
    custom_fields: Table,
    field_values: Table,
    history: Table,
    share_links: Table,
    workflows: Table,
    wiki_places: Table,
    placements: Table,
    cold_choices: Table,
    deletion_decisions: Table,
    /// Serializes every write (see the module doc's Concurrency section).
    writes: tokio::sync::Mutex<()>,
}

impl MetaStore {
    /// Open (or create) each of the three tables separately, so a database
    /// that predates this module gains them and one that has them reuses them.
    ///
    /// # Errors
    /// [`StoreError::Db`] if opening or creating any table fails.
    pub async fn open(db: &Connection) -> Result<Self, StoreError> {
        let taxonomy = open_or_create(db, TAXONOMY_TABLE, taxonomy_schema()).await?;
        let assignments = open_or_create(db, ASSIGNMENTS_TABLE, assignments_schema()).await?;
        let reviews = open_or_create(db, REVIEWS_TABLE, reviews_schema()).await?;
        let customers = open_or_create(db, CUSTOMERS_TABLE, customers_schema()).await?;
        let collections =
            open_or_create(db, COLLECTIONS_TABLE, collections::collections_schema()).await?;
        let details = open_or_create(db, DETAILS_TABLE, details_schema()).await?;
        let notes = open_or_create(db, NOTES_TABLE, notes_schema()).await?;
        let saved_views = open_or_create(db, SAVED_VIEWS_TABLE, saved_views_schema()).await?;
        // A table created before the display flags lacks them; add them as
        // all-null columns (read as `false`), keeping every row.
        let existing = saved_views.schema().await?;
        let missing: Vec<Field> = saved_view_flag_fields()
            .into_iter()
            .filter(|f| existing.field_with_name(f.name()).is_err())
            .collect();
        if !missing.is_empty() {
            saved_views
                .add_columns()
                .transform(lancedb::table::NewColumnTransform::AllNulls(Arc::new(
                    Schema::new(missing),
                )))
                .execute()
                .await?;
        }
        let trash = open_or_create(db, TRASH_TABLE, trash_schema()).await?;
        let storage_paths =
            open_or_create(db, STORAGE_PATHS_TABLE, fields::storage_paths_schema()).await?;
        let document_paths =
            open_or_create(db, DOCUMENT_PATHS_TABLE, fields::document_paths_schema()).await?;
        let custom_fields =
            open_or_create(db, CUSTOM_FIELDS_TABLE, fields::custom_fields_schema()).await?;
        let field_values =
            open_or_create(db, FIELD_VALUES_TABLE, fields::field_values_schema()).await?;
        let history = open_or_create(db, HISTORY_TABLE, history::history_schema()).await?;
        let share_links =
            open_or_create(db, SHARE_LINKS_TABLE, share_links::share_links_schema()).await?;
        let workflows = open_or_create(db, WORKFLOWS_TABLE, workflows::workflows_schema()).await?;
        let wiki_places =
            open_or_create(db, WIKI_PLACES_TABLE, wiki_places::wiki_places_schema()).await?;
        let placements =
            open_or_create(db, PLACEMENTS_TABLE, placements::placements_schema()).await?;
        let cold_choices =
            open_or_create(db, COLD_CHOICES_TABLE, cold_choices::cold_choices_schema()).await?;
        let deletion_decisions = open_or_create(
            db,
            DELETION_DECISIONS_TABLE,
            deletion_decisions::deletion_decisions_schema(),
        )
        .await?;
        Ok(Self {
            taxonomy,
            assignments,
            reviews,
            customers,
            collections,
            details,
            notes,
            saved_views,
            trash,
            storage_paths,
            document_paths,
            custom_fields,
            field_values,
            history,
            share_links,
            workflows,
            wiki_places,
            placements,
            cold_choices,
            deletion_decisions,
            writes: tokio::sync::Mutex::new(()),
        })
    }

    async fn upsert_definition(&self, d: &DefinitionRow) -> Result<(), StoreError> {
        upsert(
            &self.taxonomy,
            &[col::KIND, col::DEFINITION_ID],
            definition_batch(d)?,
            taxonomy_schema(),
        )
        .await
    }

    async fn find_definition(
        &self,
        kind: MetaKind,
        definition_id: u32,
    ) -> Result<DefinitionRow, MetaError> {
        self.definitions()
            .await?
            .into_iter()
            .find(|d| d.kind == kind && d.definition_id == definition_id)
            .ok_or(MetaError::UnknownDefinition {
                kind,
                definition_id,
            })
    }

    /// Create a definition. The id is `max(existing ids of this kind,
    /// retired included) + 1`, or 0 if there are none, so an id is never
    /// reused. Defaults: [`MATCH_AUTO`], empty pattern, case-insensitive,
    /// not retired (paperless UI parity, spec R1).
    ///
    /// The name is trimmed and compared case-sensitively against every
    /// definition of the same kind, retired ones included.
    ///
    /// # Errors
    /// [`MetaError::NameTaken`] on a duplicate name; [`MetaError::Store`] on
    /// a store failure.
    pub async fn create_definition(
        &self,
        kind: MetaKind,
        name: &str,
        now_ms: i64,
    ) -> Result<DefinitionRow, MetaError> {
        let _write = self.writes.lock().await;
        let name = name.trim();
        let existing = self.definitions().await?;
        let of_kind = || existing.iter().filter(|d| d.kind == kind);
        if of_kind().any(|d| d.name == name) {
            return Err(MetaError::NameTaken {
                kind,
                name: name.to_string(),
            });
        }
        let definition_id = match of_kind().map(|d| d.definition_id).max() {
            None => 0,
            Some(m) => m
                .checked_add(1)
                .ok_or(StoreError::Malformed("definition_id overflow"))?,
        };
        let row = DefinitionRow {
            kind,
            definition_id,
            name: name.to_string(),
            match_algorithm: MATCH_AUTO,
            match_pattern: String::new(),
            case_insensitive: true,
            retired: false,
            created_at_unix_ms: now_ms,
        };
        self.upsert_definition(&row).await?;
        Ok(row)
    }

    /// Rename a definition (trimmed, case-sensitive uniqueness per kind).
    /// Renaming to its own current name is a no-op success.
    ///
    /// # Errors
    /// [`MetaError::UnknownDefinition`] if absent; [`MetaError::NameTaken`]
    /// if another definition of the kind has the name.
    pub async fn rename_definition(
        &self,
        kind: MetaKind,
        definition_id: u32,
        name: &str,
    ) -> Result<(), MetaError> {
        let _write = self.writes.lock().await;
        let name = name.trim();
        let all = self.definitions().await?;
        let mut row = all
            .iter()
            .find(|d| d.kind == kind && d.definition_id == definition_id)
            .cloned()
            .ok_or(MetaError::UnknownDefinition {
                kind,
                definition_id,
            })?;
        if all
            .iter()
            .any(|d| d.kind == kind && d.definition_id != definition_id && d.name == name)
        {
            return Err(MetaError::NameTaken {
                kind,
                name: name.to_string(),
            });
        }
        row.name = name.to_string();
        self.upsert_definition(&row).await?;
        Ok(())
    }

    /// Replace a definition's rule columns.
    ///
    /// # Errors
    /// [`MetaError::UnknownDefinition`] if absent.
    pub async fn set_rule(
        &self,
        kind: MetaKind,
        definition_id: u32,
        match_algorithm: u8,
        match_pattern: &str,
        case_insensitive: bool,
    ) -> Result<(), MetaError> {
        let _write = self.writes.lock().await;
        let mut row = self.find_definition(kind, definition_id).await?;
        row.match_algorithm = match_algorithm;
        row.match_pattern = match_pattern.to_string();
        row.case_insensitive = case_insensitive;
        self.upsert_definition(&row).await?;
        Ok(())
    }

    /// Mark a definition retired. The row (and id) is kept.
    ///
    /// # Errors
    /// [`MetaError::UnknownDefinition`] if absent.
    pub async fn retire_definition(
        &self,
        kind: MetaKind,
        definition_id: u32,
    ) -> Result<(), MetaError> {
        let _write = self.writes.lock().await;
        let mut row = self.find_definition(kind, definition_id).await?;
        row.retired = true;
        self.upsert_definition(&row).await?;
        Ok(())
    }

    /// Every definition of every kind, retired included, sorted by
    /// `(kind, name)`. Name order is load-bearing: S-8 takes the first match
    /// by name (spec F7). Names sort by byte order (case-sensitive).
    ///
    /// # Errors
    /// [`StoreError::Db`] on a read failure; [`StoreError::Malformed`] on an
    /// undecodable row.
    pub async fn definitions(&self) -> Result<Vec<DefinitionRow>, StoreError> {
        let batches = collect(&self.taxonomy, None).await?;
        let mut rows = definitions_from_batches(&batches)?;
        rows.sort_by(|a, b| {
            a.kind
                .as_str()
                .cmp(b.kind.as_str())
                .then_with(|| a.name.cmp(&b.name))
                .then_with(|| a.definition_id.cmp(&b.definition_id))
        });
        Ok(rows)
    }

    /// Assign a definition to a document.
    ///
    /// For a single-valued kind every existing `(hash, kind)` row is deleted
    /// FIRST, then the new one inserted, so a document never holds two
    /// correspondents (G12). For a tag the write is a `merge_insert` on
    /// `(hash, kind, definition_id)`, so re-assigning is idempotent.
    ///
    /// **This never touches the reviews table.** Assigning does not mark a
    /// document reviewed (spec R3a, G5).
    ///
    /// # Errors
    /// [`MetaError::UnknownDefinition`] if the definition is absent or retired.
    pub async fn assign(
        &self,
        hash: &str,
        kind: MetaKind,
        definition_id: u32,
        source: Source,
        now_ms: i64,
    ) -> Result<(), MetaError> {
        let _write = self.writes.lock().await;
        let def = self.find_definition(kind, definition_id).await?;
        if def.retired {
            return Err(MetaError::UnknownDefinition {
                kind,
                definition_id,
            });
        }
        if kind.is_single_valued() {
            let predicate = format!(
                "{} = '{}' AND {} = '{}'",
                col::HASH,
                sql_quote(hash),
                col::KIND,
                kind.as_str()
            );
            self.assignments.delete(&predicate).await?;
        }
        let batch = RecordBatch::try_new(
            assignments_schema(),
            vec![
                Arc::new(StringArray::from(vec![hash])),
                Arc::new(StringArray::from(vec![kind.as_str()])),
                Arc::new(UInt32Array::from(vec![definition_id])),
                Arc::new(StringArray::from(vec![source.as_str()])),
                Arc::new(Int64Array::from(vec![now_ms])),
            ],
        )
        .map_err(|_| StoreError::Malformed("assignments batch assembly"))?;
        upsert(
            &self.assignments,
            &[col::HASH, col::KIND, col::DEFINITION_ID],
            batch,
            assignments_schema(),
        )
        .await?;
        Ok(())
    }

    /// [`Self::assign`] for many documents at once: one definition check, one
    /// delete for a single-valued kind and one write for every row, so a batch
    /// costs the same few table versions as one document. An empty list is a
    /// no-op. Whether each document exists is the caller's check.
    ///
    /// # Errors
    /// As [`Self::assign`]; on an unknown or retired definition nothing is
    /// written.
    pub async fn assign_many(
        &self,
        hashes: &[String],
        kind: MetaKind,
        definition_id: u32,
        source: Source,
        now_ms: i64,
    ) -> Result<(), MetaError> {
        if hashes.is_empty() {
            return Ok(());
        }
        let _write = self.writes.lock().await;
        let def = self.find_definition(kind, definition_id).await?;
        if def.retired {
            return Err(MetaError::UnknownDefinition {
                kind,
                definition_id,
            });
        }
        if kind.is_single_valued() {
            let predicate = format!(
                "{} IN ({}) AND {} = '{}'",
                col::HASH,
                sql_in_list(hashes),
                col::KIND,
                kind.as_str()
            );
            self.assignments.delete(&predicate).await?;
        }
        let n = hashes.len();
        let batch = RecordBatch::try_new(
            assignments_schema(),
            vec![
                Arc::new(StringArray::from_iter_values(hashes.iter())),
                Arc::new(StringArray::from(vec![kind.as_str(); n])),
                Arc::new(UInt32Array::from(vec![definition_id; n])),
                Arc::new(StringArray::from(vec![source.as_str(); n])),
                Arc::new(Int64Array::from(vec![now_ms; n])),
            ],
        )
        .map_err(|_| StoreError::Malformed("assignments batch assembly"))?;
        upsert(
            &self.assignments,
            &[col::HASH, col::KIND, col::DEFINITION_ID],
            batch,
            assignments_schema(),
        )
        .await?;
        Ok(())
    }

    /// [`Self::unassign`] for many documents at once, in one delete. Absent
    /// assignments are not an error; an empty list is a no-op.
    ///
    /// # Errors
    /// [`StoreError::Db`] on a delete failure.
    pub async fn unassign_many(
        &self,
        hashes: &[String],
        kind: MetaKind,
        definition_id: u32,
    ) -> Result<(), StoreError> {
        if hashes.is_empty() {
            return Ok(());
        }
        let _write = self.writes.lock().await;
        let predicate = format!(
            "{} IN ({}) AND {} = '{}' AND {} = {}",
            col::HASH,
            sql_in_list(hashes),
            col::KIND,
            kind.as_str(),
            col::DEFINITION_ID,
            definition_id
        );
        self.assignments.delete(&predicate).await?;
        Ok(())
    }

    /// Remove one assignment. Absent is not an error. Never touches reviews.
    ///
    /// # Errors
    /// [`StoreError::Db`] on a delete failure.
    pub async fn unassign(
        &self,
        hash: &str,
        kind: MetaKind,
        definition_id: u32,
    ) -> Result<(), StoreError> {
        let _write = self.writes.lock().await;
        let predicate = format!(
            "{} = '{}' AND {} = '{}' AND {} = {}",
            col::HASH,
            sql_quote(hash),
            col::KIND,
            kind.as_str(),
            col::DEFINITION_ID,
            definition_id
        );
        self.assignments.delete(&predicate).await?;
        Ok(())
    }

    /// Every assignment of one document.
    ///
    /// # Errors
    /// As [`Self::definitions`].
    pub async fn assignments_for(&self, hash: &str) -> Result<Vec<AssignmentRow>, StoreError> {
        let predicate = format!("{} = '{}'", col::HASH, sql_quote(hash));
        let batches = collect(&self.assignments, Some(predicate)).await?;
        assignments_from_batches(&batches)
    }

    /// Every assignment of every document.
    ///
    /// # Errors
    /// As [`Self::definitions`].
    pub async fn all_assignments(&self) -> Result<Vec<AssignmentRow>, StoreError> {
        let batches = collect(&self.assignments, None).await?;
        assignments_from_batches(&batches)
    }

    /// Mark a document reviewed. Idempotent (`merge_insert` on the hash; a
    /// repeat refreshes the timestamp). Only an explicit action calls this.
    ///
    /// # Errors
    /// [`StoreError::Db`] on a write failure.
    pub async fn mark_reviewed(&self, hash: &str, now_ms: i64) -> Result<(), StoreError> {
        let _write = self.writes.lock().await;
        let batch = RecordBatch::try_new(
            reviews_schema(),
            vec![
                Arc::new(StringArray::from(vec![hash])),
                Arc::new(Int64Array::from(vec![now_ms])),
            ],
        )
        .map_err(|_| StoreError::Malformed("reviews batch assembly"))?;
        upsert(&self.reviews, &[col::HASH], batch, reviews_schema()).await
    }

    /// Clear a document's reviewed flag. Absent is not an error.
    ///
    /// # Errors
    /// [`StoreError::Db`] on a delete failure.
    pub async fn mark_unreviewed(&self, hash: &str) -> Result<(), StoreError> {
        let _write = self.writes.lock().await;
        let predicate = format!("{} = '{}'", col::HASH, sql_quote(hash));
        self.reviews.delete(&predicate).await?;
        Ok(())
    }

    /// Whether a document is marked reviewed.
    ///
    /// # Errors
    /// As [`Self::definitions`].
    pub async fn is_reviewed(&self, hash: &str) -> Result<bool, StoreError> {
        let predicate = format!("{} = '{}'", col::HASH, sql_quote(hash));
        let stream = self
            .reviews
            .query()
            .only_if(predicate)
            .limit(1)
            .execute()
            .await?;
        let batches: Vec<RecordBatch> = stream.try_collect().await?;
        Ok(batches.iter().any(|b| b.num_rows() > 0))
    }

    /// Hex hashes of every reviewed document.
    ///
    /// # Errors
    /// As [`Self::definitions`].
    pub async fn reviewed_hashes(&self) -> Result<Vec<String>, StoreError> {
        let stream = self
            .reviews
            .query()
            .select(lancedb::query::Select::columns(&[col::HASH]))
            .execute()
            .await?;
        let batches: Vec<RecordBatch> = stream.try_collect().await?;
        hashes_from_batches(&batches)
    }

    /// Set (`Some`) or clear (`None`) a document's customer. Setting replaces
    /// any previous customer (`merge_insert` on the hash).
    ///
    /// # Errors
    /// [`MetaError::InvalidCustomer`] for a code [`valid_customer_code`]
    /// refuses (nothing is written); [`MetaError::Store`] on a store failure.
    pub async fn set_customer(
        &self,
        hash: &str,
        code: Option<&str>,
        now_ms: i64,
    ) -> Result<(), MetaError> {
        if let Some(c) = code {
            if !valid_customer_code(c) {
                return Err(MetaError::InvalidCustomer);
            }
        }
        let _write = self.writes.lock().await;
        let Some(code) = code else {
            let predicate = format!("{} = '{}'", col::HASH, sql_quote(hash));
            self.customers.delete(&predicate).await?;
            return Ok(());
        };
        let batch = RecordBatch::try_new(
            customers_schema(),
            vec![
                Arc::new(StringArray::from(vec![hash])),
                Arc::new(StringArray::from(vec![code])),
                Arc::new(Int64Array::from(vec![now_ms])),
            ],
        )
        .map_err(|_| StoreError::Malformed("customers batch assembly"))?;
        upsert(&self.customers, &[col::HASH], batch, customers_schema()).await?;
        Ok(())
    }

    /// A document's customer, if it has one.
    ///
    /// # Errors
    /// As [`Self::definitions`].
    pub async fn customer_of(&self, hash: &str) -> Result<Option<String>, StoreError> {
        let predicate = format!("{} = '{}'", col::HASH, sql_quote(hash));
        let batches = collect(&self.customers, Some(predicate)).await?;
        Ok(customers_from_batches(&batches)?
            .into_iter()
            .next()
            .map(|(_, code)| code))
    }

    /// Every document's customer, by hash. Documents without one are absent.
    ///
    /// # Errors
    /// As [`Self::definitions`].
    pub async fn customers(&self) -> Result<std::collections::HashMap<String, String>, StoreError> {
        let batches = collect(&self.customers, None).await?;
        Ok(customers_from_batches(&batches)?.into_iter().collect())
    }

    /// Set a document's title, created day and ASN together; each `None`
    /// clears that field. The title is trimmed (blank clears it). When all
    /// three end up empty the document's row is deleted rather than stored
    /// empty. Replaces whatever was stored (`merge_insert` on the hash).
    ///
    /// The ASN check and the write happen under the store's write lock, so two
    /// concurrent requests for one number cannot both succeed. Setting the ASN
    /// a document already holds is fine.
    ///
    /// # Errors
    /// [`MetaError::InvalidDetails`] for a title over [`MAX_TITLE_CHARS`], a
    /// created day that is not shaped `YYYY-MM-DD`, or an ASN of 0;
    /// [`MetaError::AsnTaken`] when another document holds the ASN. Nothing is
    /// written on either. [`MetaError::Store`] on a store failure.
    pub async fn set_details(
        &self,
        hash: &str,
        title: Option<&str>,
        created_day: Option<&str>,
        asn: Option<u32>,
        now_ms: i64,
    ) -> Result<(), MetaError> {
        let title = title.map(str::trim).filter(|t| !t.is_empty());
        details_stored_form_ok(title, created_day).map_err(MetaError::InvalidDetails)?;
        if asn == Some(0) {
            return Err(MetaError::InvalidDetails("archive serial number"));
        }
        let _write = self.writes.lock().await;
        if let Some(n) = asn {
            let holder = self.hash_for_asn(n).await?;
            if holder.is_some_and(|h| h != hash) {
                return Err(MetaError::AsnTaken { asn: n });
            }
        }
        if title.is_none() && created_day.is_none() && asn.is_none() {
            let predicate = format!("{} = '{}'", col::HASH, sql_quote(hash));
            self.details.delete(&predicate).await?;
            return Ok(());
        }
        let row = DetailsRow {
            content_sha256_hex: hash.to_string(),
            title: title.map(str::to_string),
            created_day: created_day.map(str::to_string),
            asn,
            updated_ms: now_ms,
        };
        upsert(
            &self.details,
            &[col::HASH],
            details_batch(&row)?,
            details_schema(),
        )
        .await?;
        Ok(())
    }

    /// A document's details, if it has any.
    ///
    /// # Errors
    /// As [`Self::definitions`].
    pub async fn details_of(&self, hash: &str) -> Result<Option<DetailsRow>, StoreError> {
        let predicate = format!("{} = '{}'", col::HASH, sql_quote(hash));
        let batches = collect(&self.details, Some(predicate)).await?;
        Ok(details_from_batches(&batches)?.into_iter().next())
    }

    /// Every document's details, sorted by hash. One read, for a list page.
    ///
    /// # Errors
    /// As [`Self::definitions`].
    pub async fn all_details(&self) -> Result<Vec<DetailsRow>, StoreError> {
        let batches = collect(&self.details, None).await?;
        let mut rows = details_from_batches(&batches)?;
        rows.sort_by(|a, b| a.content_sha256_hex.cmp(&b.content_sha256_hex));
        Ok(rows)
    }

    /// The hash of the document holding this ASN, if any.
    ///
    /// # Errors
    /// As [`Self::definitions`].
    pub async fn hash_for_asn(&self, asn: u32) -> Result<Option<String>, StoreError> {
        let predicate = format!("{} = {asn}", col::ASN);
        let batches = collect(&self.details, Some(predicate)).await?;
        Ok(details_from_batches(&batches)?
            .into_iter()
            .find(|r| r.asn == Some(asn))
            .map(|r| r.content_sha256_hex))
    }

    /// The next free ASN to offer: the highest held plus one, or 1 for an empty
    /// archive. A suggestion only; [`Self::set_details`] is what enforces
    /// uniqueness.
    ///
    /// `None` when the highest ASN is `u32::MAX`: there is no number above it,
    /// and a missing suggestion must not make the document page fail.
    ///
    /// # Errors
    /// As [`Self::definitions`].
    pub async fn next_asn(&self) -> Result<Option<u32>, StoreError> {
        let max = self
            .all_details()
            .await?
            .into_iter()
            .filter_map(|r| r.asn)
            .max();
        Ok(match max {
            None => Some(1),
            Some(m) => m.checked_add(1),
        })
    }

    /// Write details rows back, under the caller's write lock (part of
    /// [`Self::import`]). A row whose document is not in `live_hashes` is
    /// dropped. ASNs stay unique: a document named in the snapshot gives up the
    /// number it held, a number held by a document the snapshot does not name
    /// is kept by that document, and the snapshot's rows then claim their
    /// numbers in hash order, so the outcome does not depend on the order of
    /// the rows or on a retried import. A row that loses its number keeps its
    /// title and day; ASN `0` is never a number. A row left with nothing is
    /// deleted, not stored empty. A row whose title or created day is not in
    /// its stored form (see `set_details`) is skipped. All surviving rows are
    /// written in one batch, one atomic commit. Upserts, so importing twice
    /// changes nothing.
    async fn import_details_locked(
        &self,
        rows: &[DetailsRow],
        live_hashes: &HashSet<String>,
    ) -> Result<(), StoreError> {
        let mut incoming: Vec<&DetailsRow> = rows
            .iter()
            .filter(|r| live_hashes.contains(&r.content_sha256_hex))
            .filter(|r| {
                details_stored_form_ok(r.title.as_deref(), r.created_day.as_deref()).is_ok()
            })
            .collect();
        incoming.sort_by(|a, b| a.content_sha256_hex.cmp(&b.content_sha256_hex));
        incoming.dedup_by(|a, b| a.content_sha256_hex == b.content_sha256_hex);
        let named: HashSet<&str> = incoming
            .iter()
            .map(|r| r.content_sha256_hex.as_str())
            .collect();
        let mut held: std::collections::HashMap<u32, String> = self
            .all_details()
            .await?
            .into_iter()
            .filter(|r| !named.contains(r.content_sha256_hex.as_str()))
            .filter_map(|r| r.asn.map(|n| (n, r.content_sha256_hex)))
            .collect();
        // Every row to write goes into ONE batch and one `merge_insert`, so a
        // failure cannot leave two documents holding the same ASN.
        let mut to_write: Vec<DetailsRow> = Vec::new();
        for r in incoming {
            let mut row = r.clone();
            row.asn = row.asn.filter(|&n| n > 0);
            if let Some(n) = row.asn {
                match held.entry(n) {
                    std::collections::hash_map::Entry::Occupied(_) => row.asn = None,
                    std::collections::hash_map::Entry::Vacant(free) => {
                        free.insert(row.content_sha256_hex.clone());
                    }
                }
            }
            if row.title.is_none() && row.created_day.is_none() && row.asn.is_none() {
                let predicate = format!("{} = '{}'", col::HASH, sql_quote(&row.content_sha256_hex));
                self.details.delete(&predicate).await?;
                continue;
            }
            to_write.push(row);
        }
        if !to_write.is_empty() {
            upsert(
                &self.details,
                &[col::HASH],
                details_batch_many(&to_write)?,
                details_schema(),
            )
            .await?;
        }
        Ok(())
    }

    /// Add a note to a document. The text is trimmed and stored; the id is
    /// `max(that document's largest id + 1, now_ms)` (ids are per document;
    /// identify a note by `(content_sha256_hex, note_id)`, never by `note_id`
    /// alone), assigned under the write lock so two concurrent adds to one
    /// document cannot share one.
    ///
    /// # Errors
    /// [`MetaError::InvalidNote`] for a text that is blank or longer than
    /// [`MAX_NOTE_CHARS`] characters (nothing is written);
    /// [`MetaError::Store`] on a store failure.
    pub async fn add_note(
        &self,
        hash: &str,
        text: &str,
        author: Option<&str>,
        now_ms: i64,
    ) -> Result<NoteRow, MetaError> {
        let text = text.trim();
        if text.is_empty() {
            return Err(MetaError::InvalidNote("text is empty"));
        }
        if !note_text_ok(text) {
            return Err(MetaError::InvalidNote("text is too long"));
        }
        let _write = self.writes.lock().await;
        let max = self
            .notes_for(hash)
            .await?
            .into_iter()
            .map(|n| n.note_id)
            .max();
        let after_max = match max {
            None => 1,
            Some(m) => m
                .checked_add(1)
                .ok_or(StoreError::Malformed("note_id overflow"))?,
        };
        // Never below the creation time: a restore that is still holding a
        // snapshot note (its document's record was damaged) may import it
        // later, and an id taken from the local maximum alone could collide
        // with it on the same document.
        let note_id = after_max.max(u64::try_from(now_ms).unwrap_or(0));
        let row = NoteRow {
            note_id,
            content_sha256_hex: hash.to_string(),
            text: text.to_string(),
            author: author.map(str::to_string),
            created_ms: now_ms,
        };
        upsert(
            &self.notes,
            &[col::HASH, col::NOTE_ID],
            note_batch(&row)?,
            notes_schema(),
        )
        .await?;
        Ok(row)
    }

    /// A document's notes, oldest first (by time, then id).
    ///
    /// # Errors
    /// As [`Self::definitions`].
    pub async fn notes_for(&self, hash: &str) -> Result<Vec<NoteRow>, StoreError> {
        let predicate = format!("{} = '{}'", col::HASH, sql_quote(hash));
        let batches = collect(&self.notes, Some(predicate)).await?;
        let mut rows = notes_from_batches(&batches)?;
        rows.sort_by(|a, b| {
            a.created_ms
                .cmp(&b.created_ms)
                .then_with(|| a.note_id.cmp(&b.note_id))
        });
        Ok(rows)
    }

    /// Every note of every document, sorted by id.
    ///
    /// # Errors
    /// As [`Self::definitions`].
    pub async fn all_notes(&self) -> Result<Vec<NoteRow>, StoreError> {
        let batches = collect(&self.notes, None).await?;
        let mut rows = notes_from_batches(&batches)?;
        rows.sort_by_key(|n| n.note_id);
        Ok(rows)
    }

    /// Delete one note of a document. `true` when a row was removed. A note id
    /// that belongs to another document is NOT removed and gives `false`, as an
    /// absent id does.
    ///
    /// # Errors
    /// [`StoreError::Db`] on a read or delete failure.
    pub async fn delete_note(&self, hash: &str, note_id: u64) -> Result<bool, StoreError> {
        let _write = self.writes.lock().await;
        if !self
            .notes_for(hash)
            .await?
            .iter()
            .any(|n| n.note_id == note_id)
        {
            return Ok(false);
        }
        let predicate = format!(
            "{} = '{}' AND {} = {}",
            col::HASH,
            sql_quote(hash),
            col::NOTE_ID,
            note_id
        );
        self.notes.delete(&predicate).await?;
        Ok(true)
    }

    /// Write note rows back, under the caller's write lock (part of
    /// [`Self::import`]). A note of a document that is not in `live_hashes` and
    /// a note whose text does not validate are skipped. Upserts on (document,
    /// `note_id`), so importing twice changes nothing and a note never lands on
    /// another document's note.
    ///
    /// No local note can occupy a snapshot note's key: a first restore starts
    /// from an empty archive, and a retry imports only documents it wrote
    /// itself (`.retry-restored`), which were absent locally and so carry no
    /// notes. A held document uploaded again keeps its local notes because the
    /// retry does not import into it at all.
    async fn import_notes_locked(
        &self,
        rows: &[NoteRow],
        live_hashes: &HashSet<String>,
    ) -> Result<(), StoreError> {
        for n in rows.iter().filter(|n| {
            live_hashes.contains(&n.content_sha256_hex)
                && n.text == n.text.trim()
                && note_text_ok(&n.text)
        }) {
            upsert(
                &self.notes,
                &[col::HASH, col::NOTE_ID],
                note_batch(n)?,
                notes_schema(),
            )
            .await?;
        }
        Ok(())
    }

    /// Save a document-list query under a name for `owner`. The name is
    /// trimmed; the query is stored as given (an empty query means "all
    /// documents"). The id is `max(largest id + 1, now_ms)`, assigned under the
    /// write lock so two concurrent saves cannot share one.
    ///
    /// # Errors
    /// [`MetaError::InvalidView`] for a blank or over-long name or an over-long
    /// query (nothing is written); [`MetaError::Store`] on a store failure.
    pub async fn add_saved_view(
        &self,
        owner: Option<&str>,
        name: &str,
        query: &str,
        now_ms: i64,
    ) -> Result<SavedViewRow, MetaError> {
        let name = name.trim();
        if name.is_empty() {
            return Err(MetaError::InvalidView("name is empty"));
        }
        if !view_name_ok(name) {
            return Err(MetaError::InvalidView("name is too long"));
        }
        if !view_query_ok(query) {
            return Err(MetaError::InvalidView("query is too long"));
        }
        let _write = self.writes.lock().await;
        let max = self
            .all_saved_views()
            .await?
            .into_iter()
            .map(|v| v.view_id)
            .max();
        let after_max = match max {
            None => 1,
            Some(m) => m
                .checked_add(1)
                .ok_or(StoreError::Malformed("view_id overflow"))?,
        };
        // Never below the creation time, for the same reason as a note id: a
        // restore still holding a snapshot view may import it later.
        let view_id = after_max.max(u64::try_from(now_ms).unwrap_or(0));
        let row = SavedViewRow {
            view_id,
            owner: owner.map(str::to_string),
            name: name.to_string(),
            query: query.to_string(),
            created_ms: now_ms,
            on_dashboard: false,
            in_sidebar: false,
        };
        upsert(
            &self.saved_views,
            &[col::VIEW_ID],
            saved_view_batch(&row)?,
            saved_views_schema(),
        )
        .await?;
        Ok(row)
    }

    /// The saved views of one owner, sorted by name then id. `owner` matches
    /// exactly: `None` sees only views saved without sign-in.
    ///
    /// # Errors
    /// As [`Self::definitions`].
    pub async fn saved_views_for(
        &self,
        owner: Option<&str>,
    ) -> Result<Vec<SavedViewRow>, StoreError> {
        let mut rows: Vec<SavedViewRow> = self
            .all_saved_views()
            .await?
            .into_iter()
            .filter(|v| v.owner.as_deref() == owner)
            .collect();
        rows.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.view_id.cmp(&b.view_id)));
        Ok(rows)
    }

    /// One saved view by id, whoever owns it. Callers compare the owner.
    ///
    /// # Errors
    /// As [`Self::definitions`].
    pub async fn saved_view(&self, view_id: u64) -> Result<Option<SavedViewRow>, StoreError> {
        let predicate = format!("{} = {view_id}", col::VIEW_ID);
        let batches = collect(&self.saved_views, Some(predicate)).await?;
        Ok(saved_views_from_batches(&batches)?
            .into_iter()
            .find(|v| v.view_id == view_id))
    }

    /// Every saved view of every owner, sorted by id.
    ///
    /// # Errors
    /// As [`Self::definitions`].
    pub async fn all_saved_views(&self) -> Result<Vec<SavedViewRow>, StoreError> {
        let batches = collect(&self.saved_views, None).await?;
        let mut rows = saved_views_from_batches(&batches)?;
        rows.sort_by_key(|v| v.view_id);
        Ok(rows)
    }

    /// Delete one saved view, only when it exists and belongs to `owner`.
    /// `true` when a row was removed; another owner's id and an absent id both
    /// give `false` and remove nothing.
    ///
    /// # Errors
    /// [`StoreError::Db`] on a read or delete failure.
    pub async fn delete_saved_view(
        &self,
        owner: Option<&str>,
        view_id: u64,
    ) -> Result<bool, StoreError> {
        let _write = self.writes.lock().await;
        let is_callers = self
            .saved_view(view_id)
            .await?
            .is_some_and(|v| v.owner.as_deref() == owner);
        if !is_callers {
            return Ok(false);
        }
        let predicate = format!("{} = {view_id}", col::VIEW_ID);
        self.saved_views.delete(&predicate).await?;
        Ok(true)
    }

    /// Rename a saved view of `owner`'s and set its display flags. The name is
    /// trimmed and checked as in [`Self::add_saved_view`]; the query and the
    /// creation time stay. `Ok(None)` when the view is absent or belongs to
    /// another owner, and nothing is written.
    ///
    /// # Errors
    /// [`MetaError::InvalidView`] for a blank or over-long name (nothing is
    /// written); [`MetaError::Store`] on a store failure.
    pub async fn update_saved_view(
        &self,
        owner: Option<&str>,
        view_id: u64,
        name: &str,
        on_dashboard: bool,
        in_sidebar: bool,
    ) -> Result<Option<SavedViewRow>, MetaError> {
        let name = name.trim();
        if name.is_empty() {
            return Err(MetaError::InvalidView("name is empty"));
        }
        if !view_name_ok(name) {
            return Err(MetaError::InvalidView("name is too long"));
        }
        let _write = self.writes.lock().await;
        let Some(current) = self
            .saved_view(view_id)
            .await?
            .filter(|v| v.owner.as_deref() == owner)
        else {
            return Ok(None);
        };
        let row = SavedViewRow {
            name: name.to_string(),
            on_dashboard,
            in_sidebar,
            ..current
        };
        upsert(
            &self.saved_views,
            &[col::VIEW_ID],
            saved_view_batch(&row)?,
            saved_views_schema(),
        )
        .await?;
        Ok(Some(row))
    }

    /// Write saved-view rows back, under the caller's write lock (part of
    /// [`Self::import`]). A row whose name or query does not validate is
    /// skipped. Saved views belong to no document, so there is no live-hash
    /// filter. Upserts on `view_id`, so importing twice changes nothing.
    async fn import_saved_views_locked(&self, rows: &[SavedViewRow]) -> Result<(), StoreError> {
        for v in rows
            .iter()
            .filter(|v| v.name == v.name.trim() && view_name_ok(&v.name) && view_query_ok(&v.query))
        {
            upsert(
                &self.saved_views,
                &[col::VIEW_ID],
                saved_view_batch(v)?,
                saved_views_schema(),
            )
            .await?;
        }
        Ok(())
    }

    /// Move a document to the trash. Re-trashing a document that is already
    /// there keeps its first `trashed_ms` and `trashed_by`. Whether the
    /// document exists is the caller's check.
    ///
    /// # Errors
    /// [`MetaError::Store`] on a store failure.
    pub async fn trash(&self, hash: &str, now_ms: i64, by: Option<&str>) -> Result<(), MetaError> {
        let _write = self.writes.lock().await;
        if self.trash_row(hash).await?.is_some() {
            return Ok(());
        }
        let row = TrashRow {
            content_sha256_hex: hash.to_string(),
            trashed_ms: now_ms,
            trashed_by: by.map(str::to_string),
        };
        upsert(
            &self.trash,
            &[col::HASH],
            trash_batch(&row)?,
            trash_schema(),
        )
        .await?;
        Ok(())
    }

    /// [`Self::trash`] for many documents at once, in one write. Documents
    /// already in the trash keep their first `trashed_ms` and `trashed_by`;
    /// an empty list is a no-op.
    ///
    /// # Errors
    /// [`MetaError::Store`] on a store failure.
    pub async fn trash_many(
        &self,
        hashes: &[String],
        now_ms: i64,
        by: Option<&str>,
    ) -> Result<(), MetaError> {
        if hashes.is_empty() {
            return Ok(());
        }
        let _write = self.writes.lock().await;
        let already = self.trashed().await?;
        let fresh: Vec<&String> = hashes
            .iter()
            .filter(|h| !already.contains_key(*h))
            .collect();
        if fresh.is_empty() {
            return Ok(());
        }
        let n = fresh.len();
        let batch = RecordBatch::try_new(
            trash_schema(),
            vec![
                Arc::new(StringArray::from_iter_values(
                    fresh.iter().map(|h| h.as_str()),
                )),
                Arc::new(Int64Array::from(vec![now_ms; n])),
                Arc::new(StringArray::from(vec![by; n])),
            ],
        )
        .map_err(|_| StoreError::Malformed("trash batch assembly"))?;
        upsert(&self.trash, &[col::HASH], batch, trash_schema()).await?;
        Ok(())
    }

    /// Take a document out of the trash. `true` when it was there.
    ///
    /// # Errors
    /// [`StoreError::Db`] on a read or delete failure.
    pub async fn restore(&self, hash: &str) -> Result<bool, StoreError> {
        let _write = self.writes.lock().await;
        if self.trash_row(hash).await?.is_none() {
            return Ok(false);
        }
        let predicate = format!("{} = '{}'", col::HASH, sql_quote(hash));
        self.trash.delete(&predicate).await?;
        Ok(true)
    }

    async fn trash_row(&self, hash: &str) -> Result<Option<TrashRow>, StoreError> {
        let predicate = format!("{} = '{}'", col::HASH, sql_quote(hash));
        let batches = collect(&self.trash, Some(predicate)).await?;
        Ok(trash_from_batches(&batches)?
            .into_iter()
            .find(|t| t.content_sha256_hex == hash))
    }

    /// Every document in the trash, keyed by hash, in one read.
    ///
    /// # Errors
    /// As [`Self::definitions`].
    pub async fn trashed(&self) -> Result<std::collections::HashMap<String, TrashRow>, StoreError> {
        let batches = collect(&self.trash, None).await?;
        Ok(trash_from_batches(&batches)?
            .into_iter()
            .map(|t| (t.content_sha256_hex.clone(), t))
            .collect())
    }

    /// Whether one document is in the trash.
    ///
    /// # Errors
    /// As [`Self::definitions`].
    pub async fn is_trashed(&self, hash: &str) -> Result<bool, StoreError> {
        Ok(self.trash_row(hash).await?.is_some())
    }

    /// Write trash rows back, under the caller's write lock (part of
    /// [`Self::import`]). A row whose document is not in `live_hashes` or
    /// whose hash is not in stored form (64 lowercase hex digits) is skipped.
    /// Upserts on the hash, so importing twice changes nothing.
    async fn import_trash_locked(
        &self,
        rows: &[TrashRow],
        live_hashes: &HashSet<String>,
    ) -> Result<(), StoreError> {
        for t in rows.iter().filter(|t| {
            hash_form_ok(&t.content_sha256_hex) && live_hashes.contains(&t.content_sha256_hex)
        }) {
            upsert(&self.trash, &[col::HASH], trash_batch(t)?, trash_schema()).await?;
        }
        Ok(())
    }

    /// Delete a document's assignments, review row, customer, collection and details. Called by
    /// `LanceStore::delete` AFTER the document row is gone (spec R2a), so the
    /// worst case is an orphan, never a document with its metadata missing.
    ///
    /// # Errors
    /// [`StoreError::Db`] on a delete failure.
    pub async fn forget_document(&self, hash: &str) -> Result<(), StoreError> {
        let _write = self.writes.lock().await;
        let predicate = format!("{} = '{}'", col::HASH, sql_quote(hash));
        self.assignments.delete(&predicate).await?;
        self.reviews.delete(&predicate).await?;
        self.customers.delete(&predicate).await?;
        self.collections.delete(&predicate).await?;
        self.wiki_places.delete(&predicate).await?;
        self.placements.delete(&predicate).await?;
        self.details.delete(&predicate).await?;
        self.notes.delete(&predicate).await?;
        self.trash.delete(&predicate).await?;
        self.document_paths.delete(&predicate).await?;
        self.field_values.delete(&predicate).await?;
        self.history.delete(&predicate).await?;
        self.share_links.delete(&predicate).await?;
        Ok(())
    }

    /// Remove assignment and review rows whose hash is not in `live_hashes`
    /// (the archived documents). Runs at startup so a re-upload of a deleted
    /// hash never inherits a stale review flag.
    ///
    /// # Errors
    /// As [`Self::definitions`] and [`Self::forget_document`].
    pub async fn reconcile(
        &self,
        live_hashes: &HashSet<String>,
    ) -> Result<MetaReconcileReport, StoreError> {
        let _write = self.writes.lock().await;
        let assignment_rows = self.all_assignments().await?;
        let dead_assigned: HashSet<&str> = assignment_rows
            .iter()
            .map(|r| r.content_sha256_hex.as_str())
            .filter(|h| !live_hashes.contains(*h))
            .collect();
        let assignments_removed = assignment_rows
            .iter()
            .filter(|r| dead_assigned.contains(r.content_sha256_hex.as_str()))
            .count();

        let reviewed = self.reviewed_hashes().await?;
        let dead_reviewed: HashSet<&str> = reviewed
            .iter()
            .map(String::as_str)
            .filter(|h| !live_hashes.contains(*h))
            .collect();
        let reviews_removed = reviewed
            .iter()
            .filter(|h| dead_reviewed.contains(h.as_str()))
            .count();

        let customer_rows = self.customers().await?;
        let dead_customers: HashSet<&str> = customer_rows
            .keys()
            .map(String::as_str)
            .filter(|h| !live_hashes.contains(*h))
            .collect();
        let customers_removed = dead_customers.len();

        delete_hashes(&self.assignments, &dead_assigned).await?;
        delete_hashes(&self.reviews, &dead_reviewed).await?;
        let detail_rows = self.all_details().await?;
        let dead_details: HashSet<&str> = detail_rows
            .iter()
            .map(|r| r.content_sha256_hex.as_str())
            .filter(|h| !live_hashes.contains(*h))
            .collect();
        let details_removed = dead_details.len();

        let note_rows = self.all_notes().await?;
        let dead_notes: HashSet<&str> = note_rows
            .iter()
            .map(|n| n.content_sha256_hex.as_str())
            .filter(|h| !live_hashes.contains(*h))
            .collect();
        let notes_removed = note_rows
            .iter()
            .filter(|n| dead_notes.contains(n.content_sha256_hex.as_str()))
            .count();

        delete_hashes(&self.customers, &dead_customers).await?;
        delete_hashes(&self.details, &dead_details).await?;
        delete_hashes(&self.notes, &dead_notes).await?;
        // Trash rows of documents that are gone are swept too; they are not
        // counted in the report.
        let dead_trash: Vec<TrashRow> = self
            .trashed()
            .await?
            .into_values()
            .filter(|t| !live_hashes.contains(&t.content_sha256_hex))
            .collect();
        let dead_trash: HashSet<&str> = dead_trash
            .iter()
            .map(|t| t.content_sha256_hex.as_str())
            .collect();
        delete_hashes(&self.trash, &dead_trash).await?;
        // Storage path and custom field rows of documents that are gone, also
        // uncounted.
        self.reconcile_fields_locked(live_hashes).await?;
        // History of documents that are gone is swept too, uncounted like trash.
        let history_rows = self.all_history().await?;
        let dead_history: HashSet<&str> = history_rows
            .iter()
            .map(|r| r.content_sha256_hex.as_str())
            .filter(|h| !live_hashes.contains(*h))
            .collect();
        self.drop_history_locked(&dead_history).await?;
        // Links of documents that are gone are swept too, uncounted like trash.
        let link_rows = self.all_share_links().await?;
        let dead_links: HashSet<&str> = link_rows
            .iter()
            .map(|l| l.content_sha256_hex.as_str())
            .filter(|h| !live_hashes.contains(*h))
            .collect();
        self.drop_share_links_locked(&dead_links).await?;
        // Collection rows of documents that are gone, uncounted like trash: a
        // re-upload of the same hash must not inherit a contract's collection.
        let collection_rows = self.all_collections().await?;
        let dead_collections: HashSet<&str> = collection_rows
            .iter()
            .map(|r| r.content_sha256_hex.as_str())
            .filter(|h| !live_hashes.contains(*h))
            .collect();
        self.drop_collections_locked(&dead_collections).await?;
        self.reconcile_places_locked(live_hashes).await?;
        Ok(MetaReconcileReport {
            assignments_removed,
            reviews_removed,
            customers_removed,
            details_removed,
            notes_removed,
        })
    }
}

impl MetaStore {
    /// The wiki places and cold-tier placements of documents that are gone,
    /// uncounted, under the caller's write lock (part of [`Self::reconcile`]):
    /// a re-upload of the same bytes starts outside the wiki and is placed
    /// again by its own copy.
    async fn reconcile_places_locked(
        &self,
        live_hashes: &HashSet<String>,
    ) -> Result<(), StoreError> {
        let place_rows = self.all_wiki_places().await?;
        let dead_places: HashSet<&str> = place_rows
            .iter()
            .map(|r| r.content_sha256_hex.as_str())
            .filter(|h| !live_hashes.contains(*h))
            .collect();
        self.drop_wiki_places_locked(&dead_places).await?;
        let placement_rows = self.all_placements().await?;
        let dead_placements: HashSet<&str> = placement_rows
            .iter()
            .map(|r| r.content_sha256_hex.as_str())
            .filter(|h| !live_hashes.contains(*h))
            .collect();
        self.drop_placements_locked(&dead_placements).await
    }

    /// Every metadata row, read under the write lock so the three tables
    /// describe one moment.
    ///
    /// # Errors
    /// As [`Self::definitions`].
    pub async fn export(&self) -> Result<MetaSnapshot, StoreError> {
        let _write = self.writes.lock().await;
        let definitions = self.definitions().await?;
        let assignments = self.all_assignments().await?;
        let reviews = reviews_from_batches(&collect(&self.reviews, None).await?)?;
        let mut customers = customers_from_batches(&collect(&self.customers, None).await?)?;
        customers.sort();
        let collections = self.all_collections().await?;
        let details = self.all_details().await?;
        let notes = self.all_notes().await?;
        let saved_views = self.all_saved_views().await?;
        let history = self.all_history().await?;
        let share_links = self.all_share_links().await?;
        let workflows = self.workflows().await?;
        let deleted_workflow_ids = self.deleted_workflow_ids().await?;
        let mut trash: Vec<TrashRow> = self.trashed().await?.into_values().collect();
        trash.sort_by(|a, b| a.content_sha256_hex.cmp(&b.content_sha256_hex));
        let storage_paths = self.storage_paths().await?;
        let document_paths = self.all_document_paths().await?;
        let custom_fields = self.custom_fields().await?;
        let field_values = self.all_field_values().await?;
        let wiki_places = self.all_wiki_places().await?;
        let placements = self.all_placements().await?;
        let cold_choices = self.all_cold_choices().await?;
        let deletion_decisions = self.all_deletion_decisions().await?;
        Ok(MetaSnapshot {
            definitions,
            assignments,
            reviews,
            customers,
            collections,
            details,
            notes,
            saved_views,
            trash,
            storage_paths,
            document_paths,
            custom_fields,
            field_values,
            history,
            share_links,
            workflows,
            deleted_workflow_ids,
            wiki_places,
            placements,
            cold_choices,
            deletion_decisions,
        })
    }

    /// Write a snapshot back, keeping every definition id. Assignments and
    /// reviews whose document is not in `live_hashes` are dropped, as
    /// [`Self::reconcile`] would drop them. Upserts, but importing the same
    /// snapshot again can decide storage paths and fields differently: the
    /// first import may have renamed the definition whose name made it reject
    /// another. Only [`Self::import_resumed`] with the saved rejections (see
    /// [`Self::plan_import_rejections`]) repeats the same result. Returns the
    /// storage paths and fields that were not written; a restore that holds
    /// documents passes them to [`Self::import_held`].
    ///
    /// # Errors
    /// [`StoreError::Db`] on a write failure.
    pub async fn import(
        &self,
        snapshot: &MetaSnapshot,
        live_hashes: &HashSet<String>,
    ) -> Result<ImportRejections, StoreError> {
        self.import_inner(snapshot, live_hashes, false, &ImportRejections::default())
            .await
    }

    /// [`Self::import`] for a first restore that resumes after an
    /// interruption: `earlier` is what the interrupted import rejected, and
    /// those storage paths and fields stay rejected. The interrupted import
    /// may have renamed definitions since, so deciding afresh could accept a
    /// definition the first decision refused and overwrite a local one.
    /// Returns `earlier` together with what this import rejected.
    ///
    /// # Errors
    /// As [`Self::import`].
    pub async fn import_resumed(
        &self,
        snapshot: &MetaSnapshot,
        live_hashes: &HashSet<String>,
        earlier: &ImportRejections,
    ) -> Result<ImportRejections, StoreError> {
        self.import_inner(snapshot, live_hashes, false, earlier)
            .await
    }

    /// [`Self::import`] for a retry of held documents (a restore over a live
    /// archive): the same, except that saved views and workflows are not
    /// imported. They belong to no document, so the live-hash filter cannot
    /// keep a retry from writing them; the retry imports the old snapshot
    /// again, and one deleted locally since the first restore would come back.
    /// `first` is what the first restore's [`Self::import`] rejected: those
    /// storage paths and fields stay rejected, and their rows are not restored
    /// onto a local definition that holds the id.
    ///
    /// # Errors
    /// As [`Self::import`].
    pub async fn import_held(
        &self,
        snapshot: &MetaSnapshot,
        live_hashes: &HashSet<String>,
        first: &ImportRejections,
    ) -> Result<ImportRejections, StoreError> {
        self.import_inner(snapshot, live_hashes, true, first).await
    }

    async fn import_inner(
        &self,
        snapshot: &MetaSnapshot,
        live_hashes: &HashSet<String>,
        held: bool,
        earlier: &ImportRejections,
    ) -> Result<ImportRejections, StoreError> {
        let saved_views = !held;
        let _write = self.writes.lock().await;
        for d in &snapshot.definitions {
            self.upsert_definition(d).await?;
        }
        for a in snapshot
            .assignments
            .iter()
            .filter(|a| live_hashes.contains(&a.content_sha256_hex))
        {
            let batch = RecordBatch::try_new(
                assignments_schema(),
                vec![
                    Arc::new(StringArray::from(vec![a.content_sha256_hex.as_str()])),
                    Arc::new(StringArray::from(vec![a.kind.as_str()])),
                    Arc::new(UInt32Array::from(vec![a.definition_id])),
                    Arc::new(StringArray::from(vec![a.source.as_str()])),
                    Arc::new(Int64Array::from(vec![a.assigned_at_unix_ms])),
                ],
            )
            .map_err(|_| StoreError::Malformed("assignments batch assembly"))?;
            upsert(
                &self.assignments,
                &[col::HASH, col::KIND, col::DEFINITION_ID],
                batch,
                assignments_schema(),
            )
            .await?;
        }
        for r in snapshot
            .reviews
            .iter()
            .filter(|r| live_hashes.contains(&r.content_sha256_hex))
        {
            let batch = RecordBatch::try_new(
                reviews_schema(),
                vec![
                    Arc::new(StringArray::from(vec![r.content_sha256_hex.as_str()])),
                    Arc::new(Int64Array::from(vec![r.reviewed_at_unix_ms])),
                ],
            )
            .map_err(|_| StoreError::Malformed("reviews batch assembly"))?;
            upsert(&self.reviews, &[col::HASH], batch, reviews_schema()).await?;
        }
        // A customer decides who sees a document, so a code that does not
        // validate is never written back; it is skipped, as a row whose
        // document is gone is.
        for (hash, code) in snapshot
            .customers
            .iter()
            .filter(|(h, c)| live_hashes.contains(h) && valid_customer_code(c))
        {
            let batch = RecordBatch::try_new(
                customers_schema(),
                vec![
                    Arc::new(StringArray::from(vec![hash.as_str()])),
                    Arc::new(StringArray::from(vec![code.as_str()])),
                    Arc::new(Int64Array::from(vec![0_i64])),
                ],
            )
            .map_err(|_| StoreError::Malformed("customers batch assembly"))?;
            upsert(&self.customers, &[col::HASH], batch, customers_schema()).await?;
        }
        self.import_collections_locked(&snapshot.collections, live_hashes)
            .await?;
        self.import_wiki_places_locked(&snapshot.wiki_places, live_hashes)
            .await?;
        self.import_placements_locked(&snapshot.placements, live_hashes)
            .await?;
        self.import_details_locked(&snapshot.details, live_hashes)
            .await?;
        self.import_notes_locked(&snapshot.notes, live_hashes)
            .await?;
        if saved_views {
            self.import_saved_views_locked(&snapshot.saved_views)
                .await?;
            self.import_workflows_locked(&snapshot.workflows, &snapshot.deleted_workflow_ids)
                .await?;
            self.import_cold_choices_locked(&snapshot.cold_choices)
                .await?;
        }
        self.import_history_locked(&snapshot.history, live_hashes)
            .await?;
        // A decision is a record, not document metadata: every row comes
        // back, its document live or gone, on a full restore and a held retry
        // alike (rows are never changed, so writing one again is harmless).
        self.import_deletion_decisions_locked(&snapshot.deletion_decisions)
            .await?;
        self.import_share_links_locked(&snapshot.share_links, live_hashes)
            .await?;
        self.import_trash_locked(&snapshot.trash, live_hashes)
            .await?;
        // A held retry (no saved views) keeps the live storage path and field
        // definitions: they belong to no document, and the old snapshot would
        // undo local renames and retirements.
        self.import_fields_locked(snapshot, live_hashes, held, earlier)
            .await
    }
}

/// Delete every row whose hash is in `dead`, in bounded `IN (...)` chunks.
async fn delete_hashes(table: &Table, dead: &HashSet<&str>) -> Result<(), StoreError> {
    let dead: Vec<&str> = dead.iter().copied().collect();
    for chunk in dead.chunks(200) {
        let list = chunk
            .iter()
            .map(|h| format!("'{}'", sql_quote(h)))
            .collect::<Vec<_>>()
            .join(", ");
        let predicate = format!("{} IN ({list})", col::HASH);
        table.delete(&predicate).await?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_uri() -> (tempfile::TempDir, String) {
        let dir = tempfile::tempdir().expect("tmpdir");
        let uri = dir.path().to_string_lossy().to_string();
        (dir, uri)
    }

    async fn fresh() -> (tempfile::TempDir, MetaStore) {
        let (dir, uri) = tmp_uri();
        let db = lancedb::connect(&uri).execute().await.expect("connect");
        let store = MetaStore::open(&db).await.expect("open");
        (dir, store)
    }

    fn set(hashes: &[&str]) -> HashSet<String> {
        hashes.iter().map(|h| (*h).to_string()).collect()
    }

    /// Slice C: a snapshot written into an empty store reproduces every
    /// definition (ids, rules, retired flag), every assignment and every review
    /// of a live document, and drops rows of documents that are not live.
    #[tokio::test(flavor = "multi_thread")]
    async fn export_then_import_reproduces_the_metadata() {
        let (_a, src) = fresh().await;
        let tag = src
            .create_definition(MetaKind::Tag, "Strom", 10)
            .await
            .expect("tag");
        let corr = src
            .create_definition(MetaKind::Correspondent, "Stadtwerke", 11)
            .await
            .expect("corr");
        let old = src
            .create_definition(MetaKind::Tag, "Alt", 12)
            .await
            .expect("old");
        src.set_rule(MetaKind::Tag, tag.definition_id, 3, "strom", false)
            .await
            .expect("rule");
        src.retire_definition(MetaKind::Tag, old.definition_id)
            .await
            .expect("retire");
        src.assign("h1", MetaKind::Tag, tag.definition_id, Source::Manual, 20)
            .await
            .expect("assign");
        src.assign(
            "h1",
            MetaKind::Correspondent,
            corr.definition_id,
            Source::Rule,
            21,
        )
        .await
        .expect("assign");
        src.assign("gone", MetaKind::Tag, tag.definition_id, Source::Manual, 22)
            .await
            .expect("assign");
        src.mark_reviewed("h1", 30).await.expect("review");
        src.mark_reviewed("gone", 31).await.expect("review");

        let snap = src.export().await.expect("export");
        assert_eq!(snap.definitions.len(), 3);
        assert_eq!(snap.assignments.len(), 3);
        assert_eq!(snap.reviews.len(), 2);

        let (_b, dst) = fresh().await;
        dst.import(&snap, &set(&["h1"])).await.expect("import");
        // Twice: idempotent.
        dst.import(&snap, &set(&["h1"]))
            .await
            .expect("import again");

        assert_eq!(dst.definitions().await.expect("defs"), snap.definitions);
        let mut assigns = dst.all_assignments().await.expect("assigns");
        assigns.sort_by_key(|a| a.assigned_at_unix_ms);
        let mut want: Vec<_> = snap
            .assignments
            .iter()
            .filter(|a| a.content_sha256_hex == "h1")
            .cloned()
            .collect();
        want.sort_by_key(|a| a.assigned_at_unix_ms);
        assert_eq!(assigns, want);
        let exported = dst.export().await.expect("export");
        assert_eq!(
            exported.reviews,
            vec![ReviewRow {
                content_sha256_hex: "h1".to_string(),
                reviewed_at_unix_ms: 30
            }]
        );
        // The next id continues after the restored ones.
        let next = dst
            .create_definition(MetaKind::Tag, "Neu", 40)
            .await
            .expect("next");
        assert!(next.definition_id > old.definition_id);
    }

    /// G14 support. Disable: default `match_algorithm` to ANY (1) or
    /// `case_insensitive` to false in `create_definition`.
    #[tokio::test(flavor = "multi_thread")]
    async fn create_defaults_to_auto_and_case_insensitive() {
        let (_d, s) = fresh().await;
        let row = s
            .create_definition(MetaKind::Correspondent, "  ACME  ", 5)
            .await
            .expect("create");
        assert_eq!(row.match_algorithm, MATCH_AUTO);
        assert!(row.case_insensitive);
        assert!(!row.retired);
        assert_eq!(row.match_pattern, "");
        assert_eq!(row.name, "ACME", "the name is stored trimmed");
        let stored = s.definitions().await.expect("definitions");
        assert_eq!(stored, vec![row], "what was returned is what was stored");
    }

    /// Ids are never reused. Disable: allocate `count` instead of `max + 1`
    /// (c would get id 1, colliding with retired b).
    #[tokio::test(flavor = "multi_thread")]
    async fn ids_are_never_reused_after_a_retire() {
        let (_d, s) = fresh().await;
        let a = s.create_definition(MetaKind::Tag, "a", 1).await.expect("a");
        let b = s.create_definition(MetaKind::Tag, "b", 2).await.expect("b");
        assert_eq!((a.definition_id, b.definition_id), (0, 1));
        s.retire_definition(MetaKind::Tag, 1).await.expect("retire");
        let c = s.create_definition(MetaKind::Tag, "c", 3).await.expect("c");
        assert_eq!(c.definition_id, 2);
        // Retire keeps the row.
        let all = s.definitions().await.expect("definitions");
        assert_eq!(all.len(), 3);
        assert!(all.iter().any(|d| d.definition_id == 1 && d.retired));
        // Ids are per kind.
        let corr = s
            .create_definition(MetaKind::Correspondent, "x", 4)
            .await
            .expect("x");
        assert_eq!(corr.definition_id, 0);
    }

    /// Name uniqueness per kind, retired included. Disable: skip the name
    /// check, or filter retired rows out of it.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_duplicate_name_is_refused_within_a_kind_including_retired() {
        let (_d, s) = fresh().await;
        s.create_definition(MetaKind::Correspondent, "Acme", 1)
            .await
            .expect("first");
        let dup = s
            .create_definition(MetaKind::Correspondent, " Acme ", 2)
            .await;
        assert!(
            matches!(dup, Err(MetaError::NameTaken { kind: MetaKind::Correspondent, ref name }) if name == "Acme"),
            "got {dup:?}"
        );
        // Case-sensitive: a different case is a different name.
        s.create_definition(MetaKind::Correspondent, "acme", 3)
            .await
            .expect("case differs");
        // Retired names stay taken.
        s.retire_definition(MetaKind::Correspondent, 0)
            .await
            .expect("retire");
        let again = s
            .create_definition(MetaKind::Correspondent, "Acme", 4)
            .await;
        assert!(matches!(again, Err(MetaError::NameTaken { .. })));
        // Same name, different kind: fine.
        s.create_definition(MetaKind::Tag, "Acme", 5)
            .await
            .expect("other kind");
        // Rename collides with another id, not with itself.
        let other = s
            .create_definition(MetaKind::Tag, "Other", 6)
            .await
            .expect("o");
        let clash = s
            .rename_definition(MetaKind::Tag, other.definition_id, "Acme")
            .await;
        assert!(matches!(clash, Err(MetaError::NameTaken { .. })));
        s.rename_definition(MetaKind::Tag, other.definition_id, "Other")
            .await
            .expect("renaming to its own name is fine");
        s.rename_definition(MetaKind::Tag, other.definition_id, "Renamed")
            .await
            .expect("rename");
        assert!(s
            .definitions()
            .await
            .expect("definitions")
            .iter()
            .any(|d| d.kind == MetaKind::Tag && d.name == "Renamed"));
    }

    /// G12. Disable: skip the delete-first step for single-valued kinds (two
    /// correspondent rows remain). Tags: replace the `merge_insert` with a
    /// plain append (tag 0 twice leaves two rows).
    #[tokio::test(flavor = "multi_thread")]
    async fn single_valued_kinds_replace_and_tags_accumulate() {
        let (_d, s) = fresh().await;
        for n in ["c0", "c1"] {
            s.create_definition(MetaKind::Correspondent, n, 1)
                .await
                .expect("corr");
        }
        for n in ["t0", "t1"] {
            s.create_definition(MetaKind::Tag, n, 1).await.expect("tag");
        }
        s.assign("h", MetaKind::Correspondent, 0, Source::Manual, 10)
            .await
            .expect("assign c0");
        s.assign("h", MetaKind::Correspondent, 1, Source::AutoAccepted, 11)
            .await
            .expect("assign c1");
        let corr: Vec<_> = s
            .assignments_for("h")
            .await
            .expect("for")
            .into_iter()
            .filter(|r| r.kind == MetaKind::Correspondent)
            .collect();
        assert_eq!(corr.len(), 1, "exactly one correspondent row");
        assert_eq!(corr[0].definition_id, 1);
        assert_eq!(corr[0].source, Source::AutoAccepted);

        s.assign("h", MetaKind::Tag, 0, Source::Manual, 12)
            .await
            .expect("tag 0");
        s.assign("h", MetaKind::Tag, 0, Source::Rule, 13)
            .await
            .expect("tag 0 again");
        let tags = |rows: Vec<AssignmentRow>| {
            rows.into_iter()
                .filter(|r| r.kind == MetaKind::Tag)
                .collect::<Vec<_>>()
        };
        assert_eq!(
            tags(s.assignments_for("h").await.expect("for")).len(),
            1,
            "re-assigning a tag is idempotent"
        );
        s.assign("h", MetaKind::Tag, 1, Source::Manual, 14)
            .await
            .expect("tag 1");
        assert_eq!(
            tags(s.assignments_for("h").await.expect("for")).len(),
            2,
            "tags accumulate"
        );
        // Another document is untouched by all of this.
        s.assign("other", MetaKind::Correspondent, 0, Source::Manual, 15)
            .await
            .expect("other doc");
        assert_eq!(s.all_assignments().await.expect("all").len(), 4);
    }

    /// Disable: drop the retired check in `assign`, or the absent lookup.
    #[tokio::test(flavor = "multi_thread")]
    async fn assigning_an_absent_or_retired_definition_is_refused() {
        let (_d, s) = fresh().await;
        let absent = s.assign("h", MetaKind::Tag, 9, Source::Manual, 1).await;
        assert!(matches!(
            absent,
            Err(MetaError::UnknownDefinition {
                kind: MetaKind::Tag,
                definition_id: 9
            })
        ));
        s.create_definition(MetaKind::Tag, "t", 1).await.expect("t");
        s.retire_definition(MetaKind::Tag, 0).await.expect("retire");
        let retired = s.assign("h", MetaKind::Tag, 0, Source::Manual, 2).await;
        assert!(matches!(retired, Err(MetaError::UnknownDefinition { .. })));
        assert_eq!(s.assignments_for("h").await.expect("for").len(), 0);
        // Wrong kind for a real id is also unknown.
        let wrong_kind = s
            .assign("h", MetaKind::Correspondent, 0, Source::Manual, 3)
            .await;
        assert!(matches!(
            wrong_kind,
            Err(MetaError::UnknownDefinition { .. })
        ));
    }

    fn hs(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| (*s).to_string()).collect()
    }

    /// Bulk edit. A single-valued kind is replaced on every listed document
    /// and on no other; a tag is added beside the tags already there.
    /// Disables: drop the delete (two correspondents remain), or widen it to
    /// the whole kind (the unlisted document loses its correspondent).
    #[tokio::test(flavor = "multi_thread")]
    async fn assign_many_replaces_single_valued_kinds_on_the_listed_documents_only() {
        let (_d, s) = fresh().await;
        s.create_definition(MetaKind::Correspondent, "old", 1)
            .await
            .expect("old");
        s.create_definition(MetaKind::Correspondent, "new", 2)
            .await
            .expect("new");
        s.create_definition(MetaKind::Tag, "a", 3).await.expect("a");
        s.create_definition(MetaKind::Tag, "b", 4).await.expect("b");
        for h in ["h1", "h2", "h3"] {
            s.assign(h, MetaKind::Correspondent, 0, Source::Manual, 5)
                .await
                .expect("c");
            s.assign(h, MetaKind::Tag, 0, Source::Manual, 5)
                .await
                .expect("t");
        }
        let batch = hs(&["h1", "h2"]);
        s.assign_many(&batch, MetaKind::Correspondent, 1, Source::Manual, 6)
            .await
            .expect("bulk correspondent");
        s.assign_many(&batch, MetaKind::Tag, 1, Source::Manual, 6)
            .await
            .expect("bulk tag");
        let of = |rows: Vec<AssignmentRow>, kind: MetaKind| -> Vec<u32> {
            let mut v: Vec<u32> = rows
                .into_iter()
                .filter(|r| r.kind == kind)
                .map(|r| r.definition_id)
                .collect();
            v.sort_unstable();
            v
        };
        for h in ["h1", "h2"] {
            let rows = s.assignments_for(h).await.expect("for");
            assert_eq!(of(rows.clone(), MetaKind::Correspondent), vec![1], "{h}");
            assert_eq!(
                of(rows, MetaKind::Tag),
                vec![0, 1],
                "{h}: the tag is added, not replaced"
            );
        }
        let rows = s.assignments_for("h3").await.expect("for");
        assert_eq!(
            of(rows.clone(), MetaKind::Correspondent),
            vec![0],
            "h3 was not listed"
        );
        assert_eq!(of(rows, MetaKind::Tag), vec![0]);
    }

    /// A refused definition writes nothing, on any document.
    #[tokio::test(flavor = "multi_thread")]
    async fn assign_many_with_a_retired_definition_writes_nothing() {
        let (_d, s) = fresh().await;
        s.create_definition(MetaKind::Tag, "t", 1).await.expect("t");
        s.retire_definition(MetaKind::Tag, 0).await.expect("retire");
        let r = s
            .assign_many(&hs(&["h1", "h2"]), MetaKind::Tag, 0, Source::Manual, 2)
            .await;
        assert!(matches!(r, Err(MetaError::UnknownDefinition { .. })));
        assert_eq!(s.all_assignments().await.expect("all"), Vec::new());
    }

    /// Disable: drop the definition-id clause (h1 also loses tag 0).
    #[tokio::test(flavor = "multi_thread")]
    async fn unassign_many_removes_one_definition_from_the_listed_documents() {
        let (_d, s) = fresh().await;
        s.create_definition(MetaKind::Tag, "a", 1).await.expect("a");
        s.create_definition(MetaKind::Tag, "b", 2).await.expect("b");
        for h in ["h1", "h2", "h3"] {
            s.assign(h, MetaKind::Tag, 0, Source::Manual, 3)
                .await
                .expect("a");
            s.assign(h, MetaKind::Tag, 1, Source::Manual, 3)
                .await
                .expect("b");
        }
        s.unassign_many(&hs(&["h1", "h2"]), MetaKind::Tag, 1)
            .await
            .expect("bulk unassign");
        for (h, want) in [("h1", vec![0]), ("h2", vec![0]), ("h3", vec![0, 1])] {
            let mut got: Vec<u32> = s
                .assignments_for(h)
                .await
                .expect("for")
                .into_iter()
                .map(|r| r.definition_id)
                .collect();
            got.sort_unstable();
            assert_eq!(got, want, "{h}");
        }
    }

    /// A document already in the trash keeps when and by whom it was trashed.
    #[tokio::test(flavor = "multi_thread")]
    async fn trash_many_keeps_an_earlier_trash_entry() {
        let (_d, s) = fresh().await;
        s.trash("h1", 10, Some("first")).await.expect("trash");
        s.trash_many(&hs(&["h1", "h2"]), 20, Some("bulk"))
            .await
            .expect("bulk trash");
        let t = s.trashed().await.expect("trashed");
        assert_eq!(t.len(), 2);
        assert_eq!(
            (t["h1"].trashed_ms, t["h1"].trashed_by.as_deref()),
            (10, Some("first"))
        );
        assert_eq!(
            (t["h2"].trashed_ms, t["h2"].trashed_by.as_deref()),
            (20, Some("bulk"))
        );
        assert!(!s.is_trashed("h3").await.expect("is"));
    }

    /// G5 support. Disable: make `assign` (or `unassign`) call
    /// `mark_reviewed`. Also checks a review survives an unassign.
    #[tokio::test(flavor = "multi_thread")]
    async fn assign_and_unassign_never_touch_the_review_flag() {
        let (_d, s) = fresh().await;
        s.create_definition(MetaKind::Correspondent, "c", 1)
            .await
            .expect("c");
        s.assign("h", MetaKind::Correspondent, 0, Source::Manual, 2)
            .await
            .expect("assign");
        assert!(!s.is_reviewed("h").await.expect("is_reviewed"));
        s.unassign("h", MetaKind::Correspondent, 0)
            .await
            .expect("unassign");
        assert!(!s.is_reviewed("h").await.expect("is_reviewed"));
        assert_eq!(s.assignments_for("h").await.expect("for").len(), 0);

        s.mark_reviewed("h", 3).await.expect("mark");
        s.assign("h", MetaKind::Correspondent, 0, Source::Manual, 4)
            .await
            .expect("assign again");
        s.unassign("h", MetaKind::Correspondent, 0)
            .await
            .expect("unassign again");
        assert!(
            s.is_reviewed("h").await.expect("is_reviewed"),
            "an unassign must not clear the review"
        );
    }

    /// Disable: replace the `merge_insert` in `mark_reviewed` with a plain
    /// append (two rows after a repeat), or make `mark_unreviewed` a no-op.
    #[tokio::test(flavor = "multi_thread")]
    async fn mark_reviewed_is_idempotent_and_unreview_clears() {
        let (_d, s) = fresh().await;
        s.mark_reviewed("h", 1).await.expect("first");
        s.mark_reviewed("h", 2).await.expect("second");
        assert_eq!(s.reviewed_hashes().await.expect("hashes"), vec!["h"]);
        assert!(s.is_reviewed("h").await.expect("is"));
        assert!(!s.is_reviewed("nope").await.expect("is"));
        s.mark_unreviewed("h").await.expect("unreview");
        assert!(!s.is_reviewed("h").await.expect("is"));
        assert_eq!(s.reviewed_hashes().await.expect("hashes").len(), 0);
        s.mark_unreviewed("h").await.expect("absent is fine");
    }

    /// Disable: drop the sort in `definitions` (creation order returns
    /// "zeta" first).
    #[tokio::test(flavor = "multi_thread")]
    async fn definitions_are_sorted_by_kind_then_name() {
        let (_d, s) = fresh().await;
        s.create_definition(MetaKind::Tag, "zeta", 1)
            .await
            .expect("z");
        s.create_definition(MetaKind::Tag, "alpha", 2)
            .await
            .expect("a");
        s.create_definition(MetaKind::Correspondent, "mid", 3)
            .await
            .expect("m");
        let got: Vec<(MetaKind, String)> = s
            .definitions()
            .await
            .expect("definitions")
            .into_iter()
            .map(|d| (d.kind, d.name))
            .collect();
        assert_eq!(
            got,
            vec![
                (MetaKind::Correspondent, "mid".to_string()),
                (MetaKind::Tag, "alpha".to_string()),
                (MetaKind::Tag, "zeta".to_string()),
            ]
        );
    }

    /// Rule columns round-trip. Disable: make `set_rule` a no-op.
    #[tokio::test(flavor = "multi_thread")]
    async fn set_rule_persists_the_rule_columns() {
        let (_d, s) = fresh().await;
        s.create_definition(MetaKind::Tag, "t", 1).await.expect("t");
        s.set_rule(MetaKind::Tag, 0, 3, "invoice", false)
            .await
            .expect("set_rule");
        let d = &s.definitions().await.expect("definitions")[0];
        assert_eq!(
            (
                d.match_algorithm,
                d.match_pattern.as_str(),
                d.case_insensitive
            ),
            (3, "invoice", false)
        );
        let missing = s.set_rule(MetaKind::Tag, 5, 3, "x", true).await;
        assert!(matches!(missing, Err(MetaError::UnknownDefinition { .. })));
    }

    /// Disable: delete only assignments (or only reviews) in
    /// `forget_document`, or drop the hash predicate (the other document
    /// would lose its rows too).
    #[tokio::test(flavor = "multi_thread")]
    async fn forget_document_removes_that_hash_only() {
        let (_d, s) = fresh().await;
        s.create_definition(MetaKind::Tag, "t", 1).await.expect("t");
        for h in ["gone", "kept"] {
            s.assign(h, MetaKind::Tag, 0, Source::Manual, 2)
                .await
                .expect("assign");
            s.mark_reviewed(h, 3).await.expect("mark");
        }
        s.forget_document("gone").await.expect("forget");
        assert_eq!(s.assignments_for("gone").await.expect("for").len(), 0);
        assert!(!s.is_reviewed("gone").await.expect("is"));
        assert_eq!(s.assignments_for("kept").await.expect("for").len(), 1);
        assert!(s.is_reviewed("kept").await.expect("is"));
    }

    /// G6 support. Disable: skip the review sweep (a dead hash keeps its
    /// review), or sweep live hashes too. The first half (everything live)
    /// proves the sweep is discriminating, not always-on.
    #[tokio::test(flavor = "multi_thread")]
    async fn reconcile_removes_orphans_only_and_reports_counts() {
        let (_d, s) = fresh().await;
        s.create_definition(MetaKind::Tag, "t0", 1)
            .await
            .expect("t0");
        s.create_definition(MetaKind::Tag, "t1", 1)
            .await
            .expect("t1");
        for (h, ids) in [("live", &[0u32, 1][..]), ("dead", &[0, 1][..])] {
            for id in ids {
                s.assign(h, MetaKind::Tag, *id, Source::Manual, 2)
                    .await
                    .expect("assign");
            }
            s.mark_reviewed(h, 3).await.expect("mark");
        }
        // A review with no assignments, and a hash unknown to the archive.
        s.mark_reviewed("dead-review-only", 4).await.expect("mark");

        let nothing = s
            .reconcile(&set(&["live", "dead", "dead-review-only"]))
            .await
            .expect("reconcile all live");
        assert_eq!(
            nothing,
            MetaReconcileReport {
                assignments_removed: 0,
                reviews_removed: 0,
                customers_removed: 0,
                details_removed: 0,
                notes_removed: 0
            }
        );
        assert_eq!(s.all_assignments().await.expect("all").len(), 4);

        let report = s.reconcile(&set(&["live"])).await.expect("reconcile");
        assert_eq!(
            report,
            MetaReconcileReport {
                assignments_removed: 2,
                reviews_removed: 2,
                customers_removed: 0,
                details_removed: 0,
                notes_removed: 0
            }
        );
        assert!(
            !s.is_reviewed("dead").await.expect("is"),
            "G6: stale review gone"
        );
        assert!(!s.is_reviewed("dead-review-only").await.expect("is"));
        assert!(s.is_reviewed("live").await.expect("is"));
        assert_eq!(s.assignments_for("live").await.expect("for").len(), 2);
        assert_eq!(s.assignments_for("dead").await.expect("for").len(), 0);
    }

    /// A quote in a hash must be data, not SQL. Disable: drop `sql_quote`
    /// from one predicate (the query errors or matches everything).
    #[tokio::test(flavor = "multi_thread")]
    async fn a_quote_in_a_hash_does_not_break_or_widen_the_predicate() {
        let (_d, s) = fresh().await;
        s.create_definition(MetaKind::Tag, "t", 1).await.expect("t");
        s.assign("innocent", MetaKind::Tag, 0, Source::Manual, 2)
            .await
            .expect("assign");
        let evil = "' OR '1'='1";
        assert_eq!(s.assignments_for(evil).await.expect("for").len(), 0);
        s.forget_document(evil).await.expect("forget");
        assert_eq!(s.assignments_for("innocent").await.expect("for").len(), 1);
    }

    /// Each table is opened, not recreated. Disable: `create_empty_table`
    /// without the open-first branch, or `CreateTableMode::Overwrite`
    /// (data would be gone after the reopen).
    #[tokio::test(flavor = "multi_thread")]
    async fn data_persists_across_a_reopen() {
        let (_dir, uri) = tmp_uri();
        {
            let db = lancedb::connect(&uri).execute().await.expect("connect");
            let s = MetaStore::open(&db).await.expect("open");
            s.create_definition(MetaKind::Correspondent, "Acme", 1)
                .await
                .expect("create");
            s.assign("h", MetaKind::Correspondent, 0, Source::Rule, 2)
                .await
                .expect("assign");
            s.mark_reviewed("h", 3).await.expect("mark");
        }
        let db = lancedb::connect(&uri).execute().await.expect("connect");
        let s = MetaStore::open(&db).await.expect("reopen");
        assert_eq!(s.definitions().await.expect("definitions").len(), 1);
        let rows = s.assignments_for("h").await.expect("for");
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].source, Source::Rule);
        assert!(s.is_reviewed("h").await.expect("is"));
        // The next id continues after the reopened max.
        let next = s
            .create_definition(MetaKind::Correspondent, "Beta", 4)
            .await
            .expect("create");
        assert_eq!(next.definition_id, 1);
    }

    /// Concurrent creates, as a web server issues them, each get their own
    /// id and all survive. Without the write lock two creates read the same
    /// `max`, mint the same id, and the second `merge_insert` overwrites the
    /// first definition. Disable: drop `self.writes.lock()` from
    /// `create_definition`.
    #[tokio::test(flavor = "multi_thread", worker_threads = 8)]
    async fn concurrent_creates_never_overwrite_each_other() {
        const N: u32 = 24;
        let (_d, s) = fresh().await;
        let s = Arc::new(s);
        let tasks: Vec<_> = (0..N)
            .map(|i| {
                let s = s.clone();
                tokio::spawn(async move {
                    s.create_definition(MetaKind::Tag, &format!("tag {i}"), 1)
                        .await
                        .expect("create")
                        .definition_id
                })
            })
            .collect();
        let mut ids = Vec::new();
        for t in tasks {
            ids.push(t.await.expect("join"));
        }
        ids.sort_unstable();
        assert_eq!(ids, (0..N).collect::<Vec<_>>(), "ids were minted twice");
        assert_eq!(
            s.definitions().await.expect("definitions").len(),
            N as usize,
            "a definition was overwritten"
        );
    }

    /// Concurrent single-valued assigns to one document leave exactly one
    /// row. Disable: drop `self.writes.lock()` from `assign`.
    #[tokio::test(flavor = "multi_thread", worker_threads = 8)]
    async fn concurrent_single_valued_assigns_leave_one_row() {
        const N: u32 = 16;
        let (_d, s) = fresh().await;
        for i in 0..N {
            s.create_definition(MetaKind::Correspondent, &format!("c {i}"), 1)
                .await
                .expect("create");
        }
        let s = Arc::new(s);
        let tasks: Vec<_> = (0..N)
            .map(|i| {
                let s = s.clone();
                tokio::spawn(async move {
                    s.assign("h", MetaKind::Correspondent, i, Source::Manual, 2)
                        .await
                        .expect("assign");
                })
            })
            .collect();
        for t in tasks {
            t.await.expect("join");
        }
        assert_eq!(s.assignments_for("h").await.expect("for").len(), 1);
    }

    #[test]
    fn kind_and_source_spellings_round_trip() {
        for k in [
            MetaKind::Correspondent,
            MetaKind::DocumentType,
            MetaKind::Tag,
        ] {
            assert_eq!(MetaKind::parse(k.as_str()), Some(k));
        }
        for s in [Source::Manual, Source::Rule, Source::AutoAccepted] {
            assert_eq!(Source::parse(s.as_str()), Some(s));
        }
        assert_eq!(MetaKind::parse("Tag"), None);
        assert_eq!(Source::parse(""), None);
        assert!(MetaKind::Correspondent.is_single_valued());
        assert!(MetaKind::DocumentType.is_single_valued());
        assert!(!MetaKind::Tag.is_single_valued());
    }

    /// Disable: drop the `valid_customer_code` check in `set_customer`.
    #[tokio::test(flavor = "multi_thread")]
    async fn customer_codes_are_validated_before_anything_is_written() {
        let (_d, s) = fresh().await;
        for bad in [
            "",
            "K 01",
            "K01'",
            "../K01",
            &"K".repeat(MAX_CUSTOMER_CODE + 1),
        ] {
            assert!(
                matches!(
                    s.set_customer("h", Some(bad), 1).await,
                    Err(MetaError::InvalidCustomer)
                ),
                "{bad:?} must be refused"
            );
        }
        assert!(s.customers().await.expect("read").is_empty());
        for good in ["K01", "R10", "a-b_c", &"K".repeat(MAX_CUSTOMER_CODE)] {
            assert!(valid_customer_code(good), "{good:?} must be accepted");
        }
    }

    /// Disable: make `set_customer(None)` a no-op, or insert instead of
    /// `merge_insert` on the hash.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_document_has_at_most_one_customer() {
        let (_d, s) = fresh().await;
        s.set_customer("h", Some("K01"), 1).await.expect("set");
        s.set_customer("h", Some("K02"), 2).await.expect("replace");
        s.set_customer("other", Some("K01"), 3).await.expect("set");
        assert_eq!(
            s.customer_of("h").await.expect("of").as_deref(),
            Some("K02")
        );
        let all = s.customers().await.expect("all");
        assert_eq!(all.len(), 2, "replacing a customer must not add a row");
        s.set_customer("h", None, 4).await.expect("clear");
        assert_eq!(s.customer_of("h").await.expect("of"), None);
        assert_eq!(
            s.customer_of("other").await.expect("of").as_deref(),
            Some("K01")
        );
    }

    /// A deleted document must not leave its customer behind: a re-upload of
    /// the same file would otherwise inherit it, and with it who may see it.
    /// Disable: drop the customers delete from `forget_document` / `reconcile`.
    #[tokio::test(flavor = "multi_thread")]
    async fn forget_and_reconcile_remove_customer_rows() {
        let (_d, s) = fresh().await;
        for h in ["live", "forgotten", "orphan"] {
            s.set_customer(h, Some("K01"), 1).await.expect("set");
        }
        s.forget_document("forgotten").await.expect("forget");
        assert_eq!(s.customer_of("forgotten").await.expect("of"), None);
        let report = s.reconcile(&set(&["live"])).await.expect("reconcile");
        assert_eq!(report.customers_removed, 1);
        assert_eq!(s.customer_of("orphan").await.expect("of"), None);
        assert_eq!(
            s.customer_of("live").await.expect("of").as_deref(),
            Some("K01")
        );
    }

    /// A restore brings each document's customer back, because it decides who
    /// may see the document; a code that does not validate is not written back.
    /// Disable: drop the customers loop from `import`, or the code check.
    #[tokio::test(flavor = "multi_thread")]
    async fn customers_survive_export_and_import() {
        let (_a, src) = fresh().await;
        src.set_customer("h1", Some("K01"), 1).await.expect("h1");
        src.set_customer("h2", Some("K02"), 1).await.expect("h2");
        let mut snap = src.export().await.expect("export");
        assert_eq!(
            snap.customers,
            vec![("h1".into(), "K01".into()), ("h2".into(), "K02".into())]
        );
        snap.customers.push(("h3".into(), "bad code".into()));
        let (_b, dst) = fresh().await;
        dst.import(&snap, &set(&["h1", "h3"]))
            .await
            .expect("import");
        assert_eq!(
            dst.customer_of("h1").await.expect("h1").as_deref(),
            Some("K01")
        );
        assert_eq!(dst.customer_of("h2").await.expect("h2"), None, "not live");
        assert_eq!(
            dst.customer_of("h3").await.expect("h3"),
            None,
            "invalid code"
        );
    }

    /// Details round-trip: the title is stored trimmed, a blank title clears
    /// it, and a set with all three empty deletes the row.
    /// Disable: skip the trim/blank filter in `set_details`, or store the
    /// empty row instead of deleting it.
    #[tokio::test(flavor = "multi_thread")]
    async fn details_round_trip_and_an_empty_set_removes_the_row() {
        let (_d, s) = fresh().await;
        s.set_details(
            "h",
            Some("  Stromrechnung  "),
            Some("2024-02-29"),
            Some(7),
            5,
        )
        .await
        .expect("set");
        let row = s.details_of("h").await.expect("of").expect("row");
        assert_eq!(
            row,
            DetailsRow {
                content_sha256_hex: "h".into(),
                title: Some("Stromrechnung".into()),
                created_day: Some("2024-02-29".into()),
                asn: Some(7),
                updated_ms: 5,
            }
        );
        assert_eq!(s.details_of("other").await.expect("of"), None);
        // A blank title and no day or number: only the ASN is left.
        s.set_details("h", Some("   "), None, Some(7), 6)
            .await
            .expect("blank title");
        let row = s.details_of("h").await.expect("of").expect("row");
        assert_eq!((row.title, row.created_day, row.asn), (None, None, Some(7)));
        assert_eq!(
            s.all_details().await.expect("all").len(),
            1,
            "no second row"
        );
        s.set_details("h", None, None, None, 7)
            .await
            .expect("clear");
        assert_eq!(s.details_of("h").await.expect("of"), None);
        assert_eq!(s.all_details().await.expect("all"), Vec::new());
    }

    /// An ASN another document holds is refused and nothing is written; the
    /// holder keeps it, and setting your own ASN again is fine.
    /// Disable: drop the holder check in `set_details`.
    #[tokio::test(flavor = "multi_thread")]
    async fn an_asn_is_unique_and_a_refused_set_writes_nothing() {
        let (_d, s) = fresh().await;
        assert_eq!(s.next_asn().await.expect("next"), Some(1), "empty archive");
        s.set_details("a", Some("A"), None, Some(5), 1)
            .await
            .expect("a");
        let refused = s.set_details("b", Some("B"), None, Some(5), 2).await;
        assert!(
            matches!(refused, Err(MetaError::AsnTaken { asn: 5 })),
            "got {refused:?}"
        );
        assert_eq!(s.details_of("b").await.expect("b"), None, "nothing written");
        assert_eq!(s.hash_for_asn(5).await.expect("asn").as_deref(), Some("a"));
        s.set_details("a", Some("A again"), None, Some(5), 3)
            .await
            .expect("own asn again");
        s.set_details("b", None, None, Some(6), 4)
            .await
            .expect("b 6");
        assert_eq!(s.hash_for_asn(6).await.expect("asn").as_deref(), Some("b"));
        assert_eq!(s.hash_for_asn(9).await.expect("asn"), None);
        assert_eq!(s.next_asn().await.expect("next"), Some(7));
        // A freed number can be taken by another document.
        s.set_details("a", Some("A"), None, None, 5)
            .await
            .expect("free");
        s.set_details("c", None, None, Some(5), 6)
            .await
            .expect("c 5");
    }

    /// A title over the limit, a malformed day and an ASN of 0 are refused
    /// before anything is written. The limit is counted in characters.
    /// Disable: drop one of the three checks at the top of `set_details`.
    #[tokio::test(flavor = "multi_thread")]
    async fn invalid_details_are_refused_before_anything_is_written() {
        let (_d, s) = fresh().await;
        let long = "ä".repeat(MAX_TITLE_CHARS + 1);
        for (title, day, asn) in [
            (Some(long.as_str()), None, None),
            (None, Some("2024-2-29"), None),
            (None, Some("29.02.2024"), None),
            (None, Some("2024-02-29'"), None),
            (None, None, Some(0)),
        ] {
            let r = s.set_details("h", title, day, asn, 1).await;
            assert!(
                matches!(r, Err(MetaError::InvalidDetails(_))),
                "{title:?} {day:?} {asn:?}: {r:?}"
            );
        }
        assert_eq!(s.all_details().await.expect("all"), Vec::new());
        let fits = "ä".repeat(MAX_TITLE_CHARS);
        s.set_details("h", Some(&fits), None, None, 1)
            .await
            .expect("exactly the limit is fine");
    }

    /// Forgetting a document removes its details, and only its details.
    /// Disable: drop the details delete from `forget_document`, or its hash
    /// predicate.
    #[tokio::test(flavor = "multi_thread")]
    async fn forget_document_removes_its_details_only() {
        let (_d, s) = fresh().await;
        s.set_details("gone", Some("G"), None, Some(1), 1)
            .await
            .expect("gone");
        s.set_details("kept", Some("K"), None, Some(2), 1)
            .await
            .expect("kept");
        s.forget_document("gone").await.expect("forget");
        assert_eq!(s.details_of("gone").await.expect("of"), None);
        assert_eq!(s.hash_for_asn(1).await.expect("asn"), None, "ASN freed");
        assert!(s.details_of("kept").await.expect("of").is_some());
    }

    /// Reconcile sweeps details of dead documents and counts them; with every
    /// document live it removes nothing.
    /// Disable: drop the details sweep from `reconcile`, or sweep live hashes.
    #[tokio::test(flavor = "multi_thread")]
    async fn reconcile_removes_orphan_details() {
        let (_d, s) = fresh().await;
        for (h, n) in [("live", 1), ("dead", 2)] {
            s.set_details(h, Some("T"), None, Some(n), 1)
                .await
                .expect("set");
        }
        let none = s
            .reconcile(&set(&["live", "dead"]))
            .await
            .expect("all live");
        assert_eq!(none.details_removed, 0);
        assert_eq!(s.all_details().await.expect("all").len(), 2);
        let report = s.reconcile(&set(&["live"])).await.expect("reconcile");
        assert_eq!(report.details_removed, 1);
        assert_eq!(s.details_of("dead").await.expect("of"), None);
        assert!(s.details_of("live").await.expect("of").is_some());
    }

    /// A restore brings details back for live documents, drops dead ones, and
    /// never lets a restore put one ASN on two documents (the later row keeps
    /// its title and day but loses the number).
    /// Disable: drop the live filter or the ASN-conflict clearing in
    /// `import_details_locked`, or its call from `import`.
    #[tokio::test(flavor = "multi_thread")]
    async fn details_survive_export_and_import_with_asns_unique() {
        let (_a, src) = fresh().await;
        src.set_details("h1", Some("One"), Some("2024-01-02"), Some(10), 1)
            .await
            .expect("h1");
        src.set_details("h2", Some("Two"), None, Some(11), 1)
            .await
            .expect("h2");
        src.set_details("gone", Some("Gone"), None, None, 1)
            .await
            .expect("gone");
        let mut snapshot = src.export().await.expect("export");
        assert_eq!(snapshot.details.len(), 3);
        // A hand-edited snapshot that gives h3 the number h1 holds.
        snapshot.details.push(DetailsRow {
            content_sha256_hex: "h3".into(),
            title: Some("Three".into()),
            created_day: None,
            asn: Some(10),
            updated_ms: 2,
        });
        let (_b, dst) = fresh().await;
        let live = set(&["h1", "h2", "h3"]);
        dst.import(&snapshot, &live).await.expect("import");
        dst.import(&snapshot, &live).await.expect("again");
        assert_eq!(dst.all_details().await.expect("all").len(), 3, "idempotent");
        assert_eq!(
            dst.details_of("h1")
                .await
                .expect("h1")
                .expect("row")
                .created_day,
            Some("2024-01-02".to_string())
        );
        assert_eq!(
            dst.hash_for_asn(10).await.expect("asn").as_deref(),
            Some("h1")
        );
        let h3 = dst.details_of("h3").await.expect("h3").expect("row");
        assert_eq!((h3.title.as_deref(), h3.asn), (Some("Three"), None));
        assert_eq!(
            dst.details_of("gone").await.expect("gone"),
            None,
            "not live"
        );
    }

    /// A restore swaps two documents' numbers whatever the row order, never
    /// keeps ASN 0, and stores no empty row. Disable: keep the documents named
    /// in the snapshot in `held`, drop the zero filter, or upsert empty rows.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_restore_moves_asns_independent_of_row_order() {
        for reversed in [false, true] {
            let (_d, s) = fresh().await;
            s.set_details("a", None, None, Some(5), 1).await.expect("a");
            let mut snapshot = s.export().await.expect("export");
            let row = |hash: &str, asn: Option<u32>| DetailsRow {
                content_sha256_hex: hash.into(),
                title: None,
                created_day: None,
                asn,
                updated_ms: 2,
            };
            snapshot.details = vec![row("a", Some(6)), row("b", Some(5)), row("c", Some(0))];
            if reversed {
                snapshot.details.reverse();
            }
            s.import(&snapshot, &set(&["a", "b", "c"]))
                .await
                .expect("import");
            assert_eq!(
                s.hash_for_asn(5).await.expect("5").as_deref(),
                Some("b"),
                "{reversed}"
            );
            assert_eq!(
                s.hash_for_asn(6).await.expect("6").as_deref(),
                Some("a"),
                "{reversed}"
            );
            assert_eq!(s.details_of("c").await.expect("c"), None, "{reversed}");
        }
    }

    /// The details table is opened, not recreated, on a reopen.
    /// Disable: `CreateTableMode::Overwrite` or skip the open-first branch for
    /// the details table.
    #[tokio::test(flavor = "multi_thread")]
    async fn details_persist_across_a_reopen() {
        let (_dir, uri) = tmp_uri();
        {
            let db = lancedb::connect(&uri).execute().await.expect("connect");
            let s = MetaStore::open(&db).await.expect("open");
            s.set_details("h", Some("T"), Some("2024-03-04"), Some(3), 1)
                .await
                .expect("set");
        }
        let db = lancedb::connect(&uri).execute().await.expect("connect");
        let s = MetaStore::open(&db).await.expect("reopen");
        let row = s.details_of("h").await.expect("of").expect("row");
        assert_eq!(
            (row.title.as_deref(), row.created_day.as_deref(), row.asn),
            (Some("T"), Some("2024-03-04"), Some(3))
        );
        assert_eq!(s.next_asn().await.expect("next"), Some(4));
    }

    /// A note is stored trimmed with an author, ids are numbered per document
    /// and never below the creation time, and a document's notes list oldest
    /// first. (Ids were archive-wide `1, 2, 3` before #127's review: a global
    /// id let a held snapshot note lose its id to another document's note.)
    /// Disable: drop the trim in `add_note`, take the maximum over all notes
    /// instead of the document's, or drop the sort in `notes_for`.
    #[tokio::test(flavor = "multi_thread")]
    async fn notes_are_added_trimmed_and_listed_oldest_first() {
        let (_d, s) = fresh().await;
        let late = s
            .add_note("h", "  zweite  ", Some("anna"), 20)
            .await
            .expect("late");
        let early = s.add_note("h", "erste", None, 10).await.expect("early");
        let other = s.add_note("o", "fremd", None, 5).await.expect("other");
        // late: max(1, 20); early: max(20 + 1, 10); other: its own document.
        assert_eq!((late.note_id, early.note_id, other.note_id), (20, 21, 5));
        assert_eq!(late.text, "zweite", "stored trimmed");
        assert_eq!(late.author.as_deref(), Some("anna"));
        let got = s.notes_for("h").await.expect("notes");
        assert_eq!(got, vec![early, late], "oldest first, by time not id");
        assert_eq!(s.notes_for("o").await.expect("notes").len(), 1);
        assert_eq!(s.notes_for("none").await.expect("notes"), Vec::new());
    }

    /// A blank note and one over the limit are refused and nothing is written;
    /// exactly the limit, counted in characters, is accepted.
    /// Disable: drop the empty check or the length check in `add_note`.
    #[tokio::test(flavor = "multi_thread")]
    async fn invalid_notes_are_refused_and_nothing_is_written() {
        let (_d, s) = fresh().await;
        let long = "ä".repeat(MAX_NOTE_CHARS + 1);
        for bad in ["", "   \n\t ", long.as_str()] {
            let r = s.add_note("h", bad, None, 1).await;
            assert!(matches!(r, Err(MetaError::InvalidNote(_))), "{r:?}");
        }
        assert_eq!(s.all_notes().await.expect("all"), Vec::new());
        let fits = "ä".repeat(MAX_NOTE_CHARS);
        s.add_note("h", &fits, None, 1)
            .await
            .expect("exactly the limit is fine");
    }

    /// A note is deleted only through its own document: another document's id
    /// is refused (`false`) and the note survives; an absent id is `false` too.
    /// Disable: drop the hash from the predicate or the membership check in
    /// `delete_note`.
    #[tokio::test(flavor = "multi_thread")]
    async fn delete_note_only_within_its_own_document() {
        let (_d, s) = fresh().await;
        let a = s.add_note("a", "A", None, 1).await.expect("a");
        let b = s.add_note("b", "B", None, 2).await.expect("b");
        assert!(!s.delete_note("a", b.note_id).await.expect("cross"));
        assert_eq!(s.notes_for("b").await.expect("b").len(), 1, "b survives");
        assert!(!s.delete_note("a", 99).await.expect("absent"));
        assert!(s.delete_note("a", a.note_id).await.expect("own"));
        assert_eq!(s.notes_for("a").await.expect("a"), Vec::new());
        assert_eq!(s.notes_for("b").await.expect("b").len(), 1);
    }

    /// Forgetting a document removes its notes, and only its notes.
    /// Disable: drop the notes delete from `forget_document`, or its hash
    /// predicate.
    #[tokio::test(flavor = "multi_thread")]
    async fn forget_document_removes_its_notes_only() {
        let (_d, s) = fresh().await;
        s.add_note("gone", "G", None, 1).await.expect("gone");
        s.add_note("kept", "K", None, 1).await.expect("kept");
        s.forget_document("gone").await.expect("forget");
        assert_eq!(s.notes_for("gone").await.expect("gone"), Vec::new());
        assert_eq!(s.notes_for("kept").await.expect("kept").len(), 1);
    }

    /// Reconcile sweeps notes of dead documents and counts them; with every
    /// document live it removes nothing.
    /// Disable: drop the notes sweep from `reconcile`, or sweep live hashes.
    #[tokio::test(flavor = "multi_thread")]
    async fn reconcile_removes_orphan_notes() {
        let (_d, s) = fresh().await;
        s.add_note("live", "L", None, 1).await.expect("live");
        s.add_note("dead", "D1", None, 1).await.expect("dead");
        s.add_note("dead", "D2", None, 2).await.expect("dead");
        let none = s
            .reconcile(&set(&["live", "dead"]))
            .await
            .expect("all live");
        assert_eq!(none.notes_removed, 0);
        assert_eq!(s.all_notes().await.expect("all").len(), 3);
        let report = s.reconcile(&set(&["live"])).await.expect("reconcile");
        assert_eq!(report.notes_removed, 2, "rows, not documents");
        assert_eq!(s.notes_for("dead").await.expect("dead"), Vec::new());
        assert_eq!(s.notes_for("live").await.expect("live").len(), 1);
    }

    /// A restore brings notes back for live documents with their ids, drops
    /// dead ones, and importing twice changes nothing.
    /// Disable: drop the live filter in `import_notes_locked`, its call from
    /// `import`, or use a plain append instead of the `note_id` upsert.
    #[tokio::test(flavor = "multi_thread")]
    async fn notes_survive_export_and_import_idempotently() {
        let (_a, src) = fresh().await;
        let n1 = src.add_note("h1", "eins", Some("a"), 1).await.expect("n1");
        let n2 = src.add_note("h1", "zwei", None, 2).await.expect("n2");
        src.add_note("gone", "weg", None, 3).await.expect("gone");
        let snap = src.export().await.expect("export");
        assert_eq!(snap.notes.len(), 3);
        let (_b, dst) = fresh().await;
        let live = set(&["h1"]);
        dst.import(&snap, &live).await.expect("import");
        dst.import(&snap, &live).await.expect("again");
        assert_eq!(dst.all_notes().await.expect("all"), vec![n1, n2.clone()]);
        assert_eq!(dst.notes_for("gone").await.expect("gone"), Vec::new());
        // A creation time below the restored ids: the id continues from them.
        let next = dst.add_note("h1", "drei", None, 0).await.expect("next");
        assert_eq!(next.note_id, n2.note_id + 1, "ids continue after a restore");
    }

    /// A degraded restore holds document B's notes while A's are restored; a
    /// note added to A meanwhile must not take B's note's place when the
    /// retry imports B. Ids are per document, so the same number on A and B
    /// are two notes.
    /// Disable: upsert imported notes on `note_id` alone.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_held_note_of_another_document_survives_a_retry() {
        let (_a, src) = fresh().await;
        src.add_note("A", "from A", None, 0).await.expect("a");
        src.add_note("B", "from B", None, 0).await.expect("b");
        let snap = src.export().await.expect("export");
        let (_b, dst) = fresh().await;
        dst.import(&snap, &set(&["A"])).await.expect("B held");
        dst.add_note("A", "added meanwhile", None, 0)
            .await
            .expect("new");
        dst.import(&snap, &set(&["A", "B"])).await.expect("retry");
        let texts = |rows: Vec<NoteRow>| rows.into_iter().map(|n| n.text).collect::<Vec<_>>();
        assert_eq!(
            texts(dst.notes_for("A").await.expect("A")),
            vec!["from A".to_string(), "added meanwhile".to_string()]
        );
        assert_eq!(
            texts(dst.notes_for("B").await.expect("B")),
            vec!["from B".to_string()]
        );
    }

    /// The same on one document: a note added while the document's snapshot
    /// notes are still held gets an id no lower than its creation time, so the
    /// retry does not overwrite it with a held note of the same id.
    /// Disable: drop the `now_ms` floor from `add_note`.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_note_added_while_its_document_is_held_survives_a_retry() {
        let (_a, src) = fresh().await;
        src.add_note("B", "held", None, 0).await.expect("held");
        let snap = src.export().await.expect("export");
        let (_b, dst) = fresh().await;
        dst.import(&snap, &set(&[])).await.expect("B held");
        let new = dst
            .add_note("B", "added meanwhile", None, 200)
            .await
            .expect("new");
        assert_eq!(
            new.note_id, 200,
            "the id is no lower than the creation time"
        );
        dst.import(&snap, &set(&["B"])).await.expect("retry");
        let mut texts: Vec<String> = dst
            .notes_for("B")
            .await
            .expect("B")
            .into_iter()
            .map(|n| n.text)
            .collect();
        texts.sort();
        assert_eq!(
            texts,
            vec!["added meanwhile".to_string(), "held".to_string()]
        );
    }

    /// The notes table is opened, not recreated, on a reopen.
    /// Disable: `CreateTableMode::Overwrite` or skip the open-first branch for
    /// the notes table.
    #[tokio::test(flavor = "multi_thread")]
    async fn notes_persist_across_a_reopen() {
        let (_dir, uri) = tmp_uri();
        {
            let db = lancedb::connect(&uri).execute().await.expect("connect");
            let s = MetaStore::open(&db).await.expect("open");
            s.add_note("h", "bleibt", Some("anna"), 1)
                .await
                .expect("add");
        }
        let db = lancedb::connect(&uri).execute().await.expect("connect");
        let s = MetaStore::open(&db).await.expect("reopen");
        let rows = s.notes_for("h").await.expect("notes");
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].text, "bleibt");
        assert_eq!(rows[0].author.as_deref(), Some("anna"));
    }

    /// Views are stored with a trimmed name and listed by name, then id.
    /// Disable: drop the trim in `add_saved_view` or the sort in
    /// `saved_views_for`.
    #[tokio::test(flavor = "multi_thread")]
    async fn saved_views_are_added_trimmed_and_listed_by_name() {
        let (_d, s) = fresh().await;
        let zeta = s
            .add_saved_view(Some("anna"), "  Zeta  ", "tag=1", 5)
            .await
            .expect("zeta");
        let alpha = s
            .add_saved_view(Some("anna"), "Alpha", "", 6)
            .await
            .expect("alpha");
        assert_eq!(zeta.name, "Zeta", "stored trimmed");
        assert_eq!(alpha.query, "", "an empty query is allowed");
        assert_eq!(
            s.saved_views_for(Some("anna")).await.expect("list"),
            vec![alpha, zeta],
            "by name, not by creation order"
        );
    }

    /// A view is listed only for its own owner: `None` sees only ownerless
    /// views and a named owner never sees another's.
    /// Disable: drop the owner filter in `saved_views_for`, or compare owners
    /// case-insensitively or by prefix.
    #[tokio::test(flavor = "multi_thread")]
    async fn saved_views_are_scoped_to_their_owner() {
        let (_d, s) = fresh().await;
        s.add_saved_view(Some("anna"), "A", "q=a", 1)
            .await
            .expect("a");
        s.add_saved_view(Some("bert"), "B", "q=b", 2)
            .await
            .expect("b");
        s.add_saved_view(None, "N", "q=n", 3).await.expect("n");
        let names = |rows: Vec<SavedViewRow>| rows.into_iter().map(|v| v.name).collect::<Vec<_>>();
        assert_eq!(
            names(s.saved_views_for(Some("anna")).await.expect("anna")),
            vec!["A".to_string()]
        );
        assert_eq!(
            names(s.saved_views_for(None).await.expect("none")),
            vec!["N".to_string()]
        );
        assert_eq!(
            s.saved_views_for(Some("carl")).await.expect("carl"),
            Vec::new()
        );
        assert_eq!(s.all_saved_views().await.expect("all").len(), 3);
    }

    /// Renaming sets the name and both flags for the owner only; the query and
    /// creation time stay. Another owner's update writes nothing.
    /// Disable: drop the owner filter in `update_saved_view`.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_saved_view_is_updated_only_by_its_owner() {
        let (_d, s) = fresh().await;
        let v = s
            .add_saved_view(Some("anna"), "Alt", "tag=1", 5)
            .await
            .expect("add");
        assert!(!v.on_dashboard && !v.in_sidebar, "new views show nowhere");
        assert_eq!(
            s.update_saved_view(Some("bert"), v.view_id, "Fremd", true, true)
                .await
                .expect("bert"),
            None
        );
        let got = s
            .update_saved_view(Some("anna"), v.view_id, "  Neu  ", true, false)
            .await
            .expect("anna")
            .expect("own view");
        assert_eq!(
            (got.name.as_str(), got.query.as_str(), got.created_ms),
            ("Neu", "tag=1", 5)
        );
        let stored = s.saved_view(v.view_id).await.expect("read").expect("row");
        assert!(stored.on_dashboard && !stored.in_sidebar);
        assert_eq!(stored.name, "Neu");
        assert!(matches!(
            s.update_saved_view(Some("anna"), v.view_id, "  ", false, false)
                .await,
            Err(MetaError::InvalidView(_))
        ));
    }

    /// A saved-views table created before the display flags existed is
    /// migrated in place: its rows survive and read as shown nowhere, and a
    /// flag can then be set. Disable: drop the `add_columns` migration in
    /// `MetaStore::open` (every read fails on the missing column).
    #[tokio::test(flavor = "multi_thread")]
    async fn an_old_saved_views_table_gains_the_display_flags() {
        let (_dir, uri) = tmp_uri();
        let db = lancedb::connect(&uri).execute().await.expect("connect");
        let old_schema = Arc::new(Schema::new(vec![
            Field::new(col::VIEW_ID, DataType::UInt64, false),
            Field::new(col::OWNER, DataType::Utf8, true),
            Field::new(col::NAME, DataType::Utf8, false),
            Field::new(col::QUERY, DataType::Utf8, false),
            Field::new(col::CREATED_MS, DataType::Int64, false),
        ]));
        let batch = RecordBatch::try_new(
            old_schema,
            vec![
                Arc::new(UInt64Array::from(vec![7u64])),
                Arc::new(StringArray::from(vec![Some("anna")])),
                Arc::new(StringArray::from(vec!["Rechnungen"])),
                Arc::new(StringArray::from(vec!["tag=1"])),
                Arc::new(Int64Array::from(vec![3i64])),
            ],
        )
        .expect("batch");
        db.create_table(SAVED_VIEWS_TABLE, batch)
            .execute()
            .await
            .expect("old table");
        let s = MetaStore::open(&db).await.expect("open migrates");
        let rows = s.saved_views_for(Some("anna")).await.expect("read");
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].name, "Rechnungen");
        assert!(!rows[0].on_dashboard && !rows[0].in_sidebar);
        s.update_saved_view(Some("anna"), 7, "Rechnungen", false, true)
            .await
            .expect("update")
            .expect("own");
        assert!(
            s.saved_view(7)
                .await
                .expect("read")
                .expect("row")
                .in_sidebar
        );
    }

    /// A view is deleted only by its own owner: another owner's delete and an
    /// absent id give `false` and the row survives.
    /// Disable: drop the owner comparison in `delete_saved_view`.
    #[tokio::test(flavor = "multi_thread")]
    async fn delete_saved_view_only_for_its_owner() {
        let (_d, s) = fresh().await;
        let a = s.add_saved_view(Some("anna"), "A", "", 1).await.expect("a");
        assert!(!s
            .delete_saved_view(Some("bert"), a.view_id)
            .await
            .expect("x"));
        assert!(!s.delete_saved_view(None, a.view_id).await.expect("none"));
        assert!(!s.delete_saved_view(Some("anna"), 99).await.expect("absent"));
        assert_eq!(s.saved_view(a.view_id).await.expect("get"), Some(a.clone()));
        assert!(s
            .delete_saved_view(Some("anna"), a.view_id)
            .await
            .expect("own"));
        assert_eq!(s.saved_view(a.view_id).await.expect("get"), None);
    }

    /// A blank or over-long name and an over-long query are refused and
    /// nothing is written; exactly the limits, counted in characters, are
    /// accepted.
    /// Disable: drop the empty-name, name-length or query-length check in
    /// `add_saved_view`, or count bytes instead of characters.
    #[tokio::test(flavor = "multi_thread")]
    async fn invalid_saved_views_are_refused_and_nothing_is_written() {
        let (_d, s) = fresh().await;
        let long_name = "ä".repeat(MAX_VIEW_NAME_CHARS + 1);
        let long_query = "ä".repeat(MAX_VIEW_QUERY_CHARS + 1);
        for (name, query) in [
            ("", "q=a"),
            ("   \t", "q=a"),
            (long_name.as_str(), "q=a"),
            ("ok", long_query.as_str()),
        ] {
            let r = s.add_saved_view(None, name, query, 1).await;
            assert!(matches!(r, Err(MetaError::InvalidView(_))), "{r:?}");
        }
        assert_eq!(s.all_saved_views().await.expect("all"), Vec::new());
        let fits_name = "ä".repeat(MAX_VIEW_NAME_CHARS);
        let fits_query = "ä".repeat(MAX_VIEW_QUERY_CHARS);
        s.add_saved_view(None, &fits_name, &fits_query, 1)
            .await
            .expect("exactly the limits are fine");
    }

    /// A restore brings saved views back with their ids and owners, and
    /// importing twice changes nothing. Views are not document metadata, so
    /// the live-hash set does not matter.
    /// Disable: drop the call to `import_saved_views_locked` from `import`, or
    /// use a plain append instead of the `view_id` upsert.
    #[tokio::test(flavor = "multi_thread")]
    async fn saved_views_survive_export_and_import_idempotently() {
        let (_a, src) = fresh().await;
        let v1 = src
            .add_saved_view(Some("anna"), "Eins", "tag=1", 1)
            .await
            .expect("v1");
        let v2 = src.add_saved_view(None, "Zwei", "", 2).await.expect("v2");
        let snap = src.export().await.expect("export");
        assert_eq!(snap.saved_views.len(), 2);
        let (_b, dst) = fresh().await;
        dst.import(&snap, &set(&[])).await.expect("import");
        dst.import(&snap, &set(&[])).await.expect("again");
        assert_eq!(
            dst.all_saved_views().await.expect("all"),
            vec![v1, v2.clone()]
        );
        // A creation time below the restored ids: the id continues from them.
        let next = dst.add_saved_view(None, "Drei", "", 0).await.expect("next");
        assert_eq!(next.view_id, v2.view_id + 1, "ids continue after a restore");
    }

    /// An imported row whose name is not in its stored form (trimmed, 1 to
    /// `MAX_VIEW_NAME_CHARS` characters) is skipped.
    /// Disable: drop the `v.name == v.name.trim()` check, or `view_name_ok`,
    /// in `import_saved_views_locked`.
    #[tokio::test(flavor = "multi_thread")]
    async fn import_skips_invalid_saved_views() {
        let (_d, s) = fresh().await;
        let good = SavedViewRow {
            view_id: 1,
            owner: None,
            name: "ok".to_string(),
            query: String::new(),
            created_ms: 1,
            on_dashboard: true,
            in_sidebar: false,
        };
        // Only the trim check rejects this one, only the length check the next.
        let padded = SavedViewRow {
            view_id: 2,
            name: " x ".to_string(),
            ..good.clone()
        };
        let empty = SavedViewRow {
            view_id: 3,
            name: String::new(),
            ..good.clone()
        };
        let snap = MetaSnapshot {
            saved_views: vec![good.clone(), padded, empty],
            ..MetaSnapshot::default()
        };
        s.import(&snap, &set(&[])).await.expect("import");
        assert_eq!(s.all_saved_views().await.expect("all"), vec![good]);
    }

    /// An imported note whose text is not in its stored form (trimmed, 1 to
    /// `MAX_NOTE_CHARS` characters) is skipped, like a blank one.
    /// Disable: drop the `n.text == n.text.trim()` check, or `note_text_ok`,
    /// in `import_notes_locked`.
    #[tokio::test(flavor = "multi_thread")]
    async fn import_skips_notes_not_in_stored_form() {
        let (_d, s) = fresh().await;
        let good = NoteRow {
            note_id: 1,
            content_sha256_hex: "h".to_string(),
            text: "ok".to_string(),
            author: None,
            created_ms: 1,
        };
        // Only the length check rejects this one, only the trim check the next.
        let blank = NoteRow {
            note_id: 2,
            text: String::new(),
            ..good.clone()
        };
        let padded = NoteRow {
            note_id: 3,
            text: " padded ".to_string(),
            ..good.clone()
        };
        let snap = MetaSnapshot {
            notes: vec![good.clone(), blank, padded],
            ..MetaSnapshot::default()
        };
        s.import(&snap, &set(&["h"])).await.expect("import");
        assert_eq!(s.all_notes().await.expect("all"), vec![good]);
    }

    /// An imported details row whose title or created day is not in its stored
    /// form is skipped, as `set_details` would refuse it.
    /// Disable: drop the `details_stored_form_ok` filter in
    /// `import_details_locked`.
    #[tokio::test(flavor = "multi_thread")]
    async fn import_skips_details_not_in_stored_form() {
        let (_d, s) = fresh().await;
        let good = DetailsRow {
            content_sha256_hex: "good".to_string(),
            title: Some("Titel".to_string()),
            created_day: Some("2026-01-02".to_string()),
            asn: Some(1),
            updated_ms: 1,
        };
        let row = |h: &str, title: Option<&str>, day: Option<&str>, asn: u32| DetailsRow {
            content_sha256_hex: h.to_string(),
            title: title.map(str::to_string),
            created_day: day.map(str::to_string),
            asn: Some(asn),
            updated_ms: 1,
        };
        let too_long = "x".repeat(MAX_TITLE_CHARS + 1);
        let snap = MetaSnapshot {
            details: vec![
                good.clone(),
                // Each fails exactly one check.
                row("padded", Some(" t "), None, 2),
                row("empty", Some(""), None, 3),
                row("long", Some(&too_long), None, 4),
                row("badday", None, Some("2026-1-2"), 5),
            ],
            ..MetaSnapshot::default()
        };
        let live = set(&["good", "padded", "empty", "long", "badday"]);
        s.import(&snap, &live).await.expect("import");
        assert_eq!(s.all_details().await.expect("all"), vec![good]);
    }

    /// Saved views are not document metadata: forgetting a document and a
    /// reconcile with no live documents leave them alone.
    /// Disable: add a saved-views delete to `forget_document` or `reconcile`.
    #[tokio::test(flavor = "multi_thread")]
    async fn forget_and_reconcile_leave_saved_views_alone() {
        let (_d, s) = fresh().await;
        s.add_saved_view(None, "V", "q=x", 1).await.expect("v");
        s.forget_document("anything").await.expect("forget");
        s.reconcile(&set(&[])).await.expect("reconcile");
        assert_eq!(s.all_saved_views().await.expect("all").len(), 1);
    }

    fn hex(c: char) -> String {
        c.to_string().repeat(64)
    }

    /// A trashed document is listed with its time and actor; restore removes it
    /// and reports whether it was there.
    /// Disable: make `trash` skip the upsert, or make `restore` always `true`.
    #[tokio::test(flavor = "multi_thread")]
    async fn trash_lists_and_restore_removes() {
        let (_d, s) = fresh().await;
        let h = hex('a');
        assert!(!s.is_trashed(&h).await.expect("is"));
        s.trash(&h, 10, Some("anna")).await.expect("trash");
        let all = s.trashed().await.expect("trashed");
        assert_eq!(all.len(), 1);
        assert_eq!(
            all[&h],
            TrashRow {
                content_sha256_hex: h.clone(),
                trashed_ms: 10,
                trashed_by: Some("anna".to_string()),
            }
        );
        assert!(s.is_trashed(&h).await.expect("is"));
        assert!(s.restore(&h).await.expect("restore"));
        assert!(!s.restore(&h).await.expect("again"));
        assert!(s.trashed().await.expect("trashed").is_empty());
    }

    /// Trashing twice keeps the first time and actor.
    /// Disable: drop the existing-row early return in `trash`.
    #[tokio::test(flavor = "multi_thread")]
    async fn retrash_keeps_the_original_time() {
        let (_d, s) = fresh().await;
        let h = hex('b');
        s.trash(&h, 5, Some("anna")).await.expect("first");
        s.trash(&h, 99, None).await.expect("second");
        let row = s.trashed().await.expect("trashed").remove(&h).expect("row");
        assert_eq!(row.trashed_ms, 5);
        assert_eq!(row.trashed_by.as_deref(), Some("anna"));
    }

    /// The trash survives export and import, importing twice changes nothing.
    /// Disable: drop `import_trash_locked` from `import`, or the trash read
    /// from `export`.
    #[tokio::test(flavor = "multi_thread")]
    async fn trash_survives_export_and_import_idempotently() {
        let (_a, src) = fresh().await;
        let (h1, h2) = (hex('1'), hex('2'));
        src.trash(&h1, 1, Some("anna")).await.expect("t1");
        src.trash(&h2, 2, None).await.expect("t2");
        let snap = src.export().await.expect("export");
        assert_eq!(snap.trash.len(), 2);
        let (_b, dst) = fresh().await;
        let live = set(&[h1.as_str(), h2.as_str()]);
        dst.import(&snap, &live).await.expect("import");
        dst.import(&snap, &live).await.expect("again");
        let mut got: Vec<TrashRow> = dst.trashed().await.expect("t").into_values().collect();
        got.sort_by(|a, b| a.content_sha256_hex.cmp(&b.content_sha256_hex));
        assert_eq!(got, snap.trash);
    }

    /// Import skips a trash row whose document is not live, and one whose hash
    /// is not in stored form.
    /// Disable: drop the live check, or the `hash_form_ok` check, in
    /// `import_trash_locked`.
    #[tokio::test(flavor = "multi_thread")]
    async fn import_skips_trash_rows_for_dead_or_malformed_hashes() {
        let (_d, s) = fresh().await;
        let (live, dead) = (hex('c'), hex('d'));
        let upper = "A".repeat(64);
        let short = "abc".to_string();
        let row = |h: &str| TrashRow {
            content_sha256_hex: h.to_string(),
            trashed_ms: 1,
            trashed_by: None,
        };
        let snap = MetaSnapshot {
            trash: vec![row(&live), row(&dead), row(&upper), row(&short)],
            ..MetaSnapshot::default()
        };
        // `upper` and `short` are in the live set, so only the form check
        // rejects them; `dead` is well formed, so only the live check does.
        s.import(
            &snap,
            &set(&[live.as_str(), upper.as_str(), short.as_str()]),
        )
        .await
        .expect("import");
        let got = s.trashed().await.expect("trashed");
        assert_eq!(got.keys().collect::<Vec<_>>(), vec![&live]);
    }

    /// The permanent delete path (`forget_document`) and `reconcile` both drop
    /// trash rows of documents that are gone.
    /// Disable: drop the trash delete from `forget_document` or `reconcile`.
    #[tokio::test(flavor = "multi_thread")]
    async fn forget_and_reconcile_drop_trash_rows() {
        let (_d, s) = fresh().await;
        let (a, b) = (hex('e'), hex('f'));
        s.trash(&a, 1, None).await.expect("a");
        s.trash(&b, 1, None).await.expect("b");
        s.forget_document(&a).await.expect("forget");
        assert_eq!(s.trashed().await.expect("t").len(), 1);
        s.reconcile(&set(&[])).await.expect("reconcile");
        assert!(s.trashed().await.expect("t").is_empty());
    }

    /// The saved-views table is opened, not recreated, on a reopen.
    /// Disable: `CreateTableMode::Overwrite` or skip the open-first branch for
    /// the saved-views table.
    #[tokio::test(flavor = "multi_thread")]
    async fn saved_views_persist_across_a_reopen() {
        let (_dir, uri) = tmp_uri();
        {
            let db = lancedb::connect(&uri).execute().await.expect("connect");
            let s = MetaStore::open(&db).await.expect("open");
            s.add_saved_view(Some("anna"), "Bleibt", "tag=2", 1)
                .await
                .expect("add");
        }
        let db = lancedb::connect(&uri).execute().await.expect("connect");
        let s = MetaStore::open(&db).await.expect("reopen");
        let rows = s.saved_views_for(Some("anna")).await.expect("views");
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].name, "Bleibt");
        assert_eq!(rows[0].query, "tag=2");
    }
}
