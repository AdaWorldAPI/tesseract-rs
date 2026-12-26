//! The S3 copy of the archive: originals, document records and a metadata
//! snapshot (paperless-rs `docs/RECOVERY.md`).
//!
//! Local first, then S3: the volume stays the primary copy and S3 is the copy
//! that survives losing it. Every function here takes the local stores
//! explicitly, so restore can run inside `AppState::load` before the rest of
//! the state exists.
//!
//! Layout under the configured prefix:
//!
//! - `originals/<sha256>`: the exact uploaded bytes;
//! - `documents/<sha256>.json`: a [`DocumentRecord`], written after its original;
//! - `metadata/current.json`: a [`SnapshotFile`], replaced after every change.

use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tesseract_paperless::archive_meta::{
    AssignmentRow, ColdChoiceRow, Collection, CollectionRow, CustomFieldRow, DefinitionRow,
    DeletionDecisionRow, DetailsRow, DocumentPathRow, FieldType, FieldValueRow, HistoryAction,
    HistoryRow, ImportRejections, MetaKind, MetaSnapshot, NoteRow, PlacementRow, ReviewRow,
    SavedViewRow, ShareFileVersion, ShareLinkRow, Source, StoragePathRow, Tier, TrashRow,
    WikiPlaceRow, WorkflowAction, WorkflowRow,
};
use tesseract_paperless::blobs::BlobStore;
use tesseract_paperless::kv::ContentSha256;
use tesseract_paperless::store::LanceStore;

use crate::s3::{ObjectError, ObjectStore};

/// The per-document lock a delete holds (`AppState::hash_lock`). A copy takes
/// the same lock, so it can never write a document's S3 objects after a
/// delete has removed them.
pub type DocLock = Arc<tokio::sync::Mutex<()>>;

/// Schema tag of a [`DocumentRecord`].
pub const RECORD_SCHEMA: &str = "paperless-rs/document-record/v1";
/// Schema tag of a [`SnapshotFile`].
pub const SNAPSHOT_SCHEMA: &str = "paperless-rs/metadata-snapshot/v1";
/// File name of the restore marker in the original-file directory.
pub const RESTORE_MARKER: &str = ".restore-in-progress";

/// The metadata snapshot a restore imports, kept beside the marker until the
/// restore finishes. A restore that resumes after a crash imports this same
/// snapshot, never a newer one from S3, so it cannot mix two snapshots.
pub const RESTORE_SNAPSHOT: &str = ".restore-snapshot.json";

/// Written by a restore that had to skip damaged records. While it exists the
/// metadata snapshot in S3 is not replaced: the local metadata lacks the
/// skipped documents' assignments and reviews (start-up reconciliation
/// removes rows whose document is missing), and replacing the snapshot would
/// lose them from S3 as well. It lists the skipped hashes. Every start retries
/// the restore of the documents it lists ([`retry_held`]); once their records
/// are repaired in S3, they come back with their metadata and the hold is
/// removed. Remove it by hand only to give those documents up.
pub const SNAPSHOT_HOLD: &str = ".snapshot-hold";

/// The documents a retry of held records wrote, one hash per line, appended
/// before each document's row is written. Only these get their held metadata
/// imported: a held document that was uploaded again before the retry is
/// already local, and its metadata (a title set since, say) must not be
/// overwritten by the old snapshot. The file outlives an interruption, so a
/// resumed retry still imports metadata for documents it wrote before the
/// interruption. Retries run at start-up, before the server accepts uploads.
pub const RETRY_RESTORED: &str = ".retry-restored";

/// The storage paths and custom fields the first restore's metadata import
/// rejected, kept beside the [`SNAPSHOT_HOLD`] for its retries: one
/// `path <id>` or `field <id>` per line. A retry cannot tell from the local
/// store whether a definition under such an id is the snapshot's own, so
/// without this list it could restore a held document's assignment onto
/// another path. Written by the first restore as soon as its metadata import
/// returns, so a first restore that resumes after an interruption applies the
/// same decision; read by every retry; removed with the hold.
pub const HOLD_REJECTED: &str = ".snapshot-hold-rejected";

fn rejections_text(r: &ImportRejections) -> String {
    let paths = r.storage_paths.iter().map(|id| format!("path {id}\n"));
    let fields = r.custom_fields.iter().map(|id| format!("field {id}\n"));
    paths.chain(fields).collect()
}

fn parse_rejections(text: &str) -> Result<ImportRejections, ReplicaError> {
    let mut r = ImportRejections::default();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let bad = || ReplicaError::Invalid(format!("{HOLD_REJECTED}: {line:?}"));
        let (kind, id) = line.split_once(' ').ok_or_else(bad)?;
        let id: u32 = id.trim().parse().map_err(|_| bad())?;
        match kind {
            "path" => r.storage_paths.push(id),
            "field" => r.custom_fields.push(id),
            _ => return Err(bad()),
        }
    }
    Ok(r)
}

/// Marker contents: which kind of restore is running.
const MARKER_FIRST: &[u8] = b"restore in progress\n";
const MARKER_RETRY: &[u8] = b"retry of held records in progress\n";

/// Whether a degraded restore left a [`SNAPSHOT_HOLD`] in `blob_dir`.
#[must_use]
pub fn has_snapshot_hold(blob_dir: &Path) -> bool {
    blob_dir.join(SNAPSHOT_HOLD).exists()
}

/// Retry the documents a degraded restore skipped (see [`SNAPSHOT_HOLD`]).
/// It is a restore over a non-empty archive: only documents missing locally
/// are restored, and only *their* assignments and reviews are imported from
/// the held snapshot, so metadata changed locally since then is untouched.
/// The hold is rewritten with whatever is still damaged, or removed.
///
/// # Errors
/// As [`restore`].
pub async fn retry_held(
    replica: &Replica,
    store: &LanceStore,
    blobs: &Arc<BlobStore>,
) -> Result<RestoreReport, ReplicaError> {
    restore(replica, store, blobs).await
}

/// Directory in `BLOB_DIR` holding one empty file per pending S3 delete.
pub const DELETE_INTENTS: &str = ".s3-deletes";

/// Directory in `BLOB_DIR` holding one empty file per document whose row changed
/// after it was copied to S3.
pub const COPY_INTENTS: &str = ".s3-copies";

/// How many times a copy starts over when the document changed under it.
const COPY_ROUNDS: usize = 3;

/// Why a replica operation failed.
#[derive(Debug)]
pub enum ReplicaError {
    /// The bucket refused or could not be reached.
    Object(ObjectError),
    /// The local archive failed.
    Local(String),
    /// A stored object is not what it should be.
    Invalid(String),
}

impl std::fmt::Display for ReplicaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Object(e) => write!(f, "{e}"),
            Self::Local(e) => write!(f, "local archive: {e}"),
            Self::Invalid(e) => write!(f, "invalid object: {e}"),
        }
    }
}

impl From<ObjectError> for ReplicaError {
    fn from(e: ObjectError) -> Self {
        Self::Object(e)
    }
}

fn local(e: impl std::fmt::Display) -> ReplicaError {
    ReplicaError::Local(e.to_string())
}

/// One archived document as kept in S3.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DocumentRecord {
    pub schema: String,
    pub content_sha256_hex: String,
    pub filename: Option<String>,
    pub ingested_at_unix_ms: i64,
    pub mean_confidence: u32,
    pub low_confidence: bool,
    pub doc_ir_json: String,
    pub spo_json: Option<String>,
    /// Absent in records written before suggestions existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recalled_json: Option<String>,
    /// Absent in records written before versions were kept.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reader_version: Option<u32>,
    pub has_original: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct DefinitionJson {
    kind: String,
    definition_id: u32,
    name: String,
    match_algorithm: u8,
    match_pattern: String,
    case_insensitive: bool,
    retired: bool,
    created_at_unix_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct AssignmentJson {
    content_sha256_hex: String,
    kind: String,
    definition_id: u32,
    source: String,
    assigned_at_unix_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct ReviewJson {
    content_sha256_hex: String,
    reviewed_at_unix_ms: i64,
}

/// The metadata snapshot as kept in S3.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotFile {
    schema: String,
    taken_at_unix_ms: i64,
    definitions: Vec<DefinitionJson>,
    assignments: Vec<AssignmentJson>,
    reviews: Vec<ReviewJson>,
    /// Each document's customer. Absent in a snapshot written before
    /// customers existed, which then restores with none.
    #[serde(default)]
    customers: Vec<CustomerJson>,
    /// Each document outside the archive collection. Absent in a snapshot
    /// written before collections existed, which then restores every
    /// document into the archive collection.
    #[serde(default)]
    collections: Vec<CollectionJson>,
    /// Each document's title, created day and ASN. Absent in a snapshot
    /// written before details existed, which then restores with none.
    #[serde(default)]
    details: Vec<DetailsJson>,
    /// Each document's notes. Absent in a snapshot written before notes
    /// existed, which then restores with none.
    #[serde(default)]
    notes: Vec<NoteJson>,
    /// Every saved view. Absent in a snapshot written before saved views
    /// existed, which then restores with none.
    #[serde(default)]
    saved_views: Vec<SavedViewJson>,
    /// Every document in the trash. Absent in a snapshot written before the
    /// trash existed, which then restores with none.
    #[serde(default)]
    trash: Vec<TrashJson>,
    /// Storage paths, custom fields and their per-document rows. Absent in a
    /// snapshot written before they existed, which then restores with none.
    #[serde(default)]
    storage_paths: Vec<StoragePathJson>,
    #[serde(default)]
    document_paths: Vec<DocumentPathJson>,
    #[serde(default)]
    custom_fields: Vec<CustomFieldJson>,
    #[serde(default)]
    field_values: Vec<FieldValueJson>,
    /// Each document's history. Absent in a snapshot written before
    /// history existed, which then restores with none.
    #[serde(default)]
    history: Vec<HistoryJson>,
    /// Every share link. Absent in a snapshot written before share links
    /// existed, which then restores with none.
    #[serde(default)]
    share_links: Vec<ShareLinkJson>,
    /// Every workflow. Absent in a snapshot written before workflows
    /// existed, which then restores with none.
    #[serde(default)]
    workflows: Vec<WorkflowJson>,
    /// The ids of deleted workflows, kept reserved. Absent in a snapshot
    /// written before they were kept, which then restores with none.
    #[serde(default)]
    deleted_workflow_ids: Vec<u32>,
    /// Each placed document's wiki place. Absent in a snapshot written before
    /// wiki places existed, which then restores with none.
    #[serde(default)]
    wiki_places: Vec<WikiPlaceJson>,
    /// Each placement of an original in a cold store. Absent in a snapshot
    /// written before placements existed, which then restores with none.
    #[serde(default)]
    placements: Vec<PlacementJson>,
    /// Each collection's chosen cold store. Absent in a snapshot written
    /// before cold choices existed, which then restores with none.
    #[serde(default)]
    cold_choices: Vec<ColdChoiceJson>,
    /// Every recorded deletion decision, its document live or gone. Absent in
    /// a snapshot written before decisions existed, which then restores with
    /// none.
    #[serde(default)]
    deletion_decisions: Vec<DeletionDecisionJson>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct DeletionDecisionJson {
    content_sha256_hex: String,
    kind: String,
    collection: String,
    customer: Option<String>,
    filename: Option<String>,
    actor: String,
    roles: String,
    reason: String,
    decided_at_unix_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct ColdChoiceJson {
    collection: String,
    tier: String,
    chosen_by: String,
    chosen_at_unix_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct PlacementJson {
    content_sha256_hex: String,
    tier: String,
    locator: String,
    written_at_unix_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct WorkflowJson {
    workflow_id: u32,
    name: String,
    enabled: bool,
    sort_order: i32,
    filename_filter: Option<String>,
    match_algorithm: u8,
    match_pattern: String,
    match_insensitive: bool,
    /// Each action as `assign:<kind>:<id>` or `remove:<kind>:<id>`.
    actions: Vec<String>,
    created_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct StoragePathJson {
    path_id: u32,
    name: String,
    template: String,
    retired: bool,
    created_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct DocumentPathJson {
    content_sha256_hex: String,
    path_id: u32,
    assigned_at_unix_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct CustomFieldJson {
    field_id: u32,
    name: String,
    data_type: String,
    retired: bool,
    created_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct FieldValueJson {
    content_sha256_hex: String,
    field_id: u32,
    value: String,
    updated_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct HistoryJson {
    entry_id: u64,
    content_sha256_hex: String,
    at_ms: i64,
    actor: Option<String>,
    action: String,
    detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct ShareLinkJson {
    slug: String,
    content_sha256_hex: String,
    owner: Option<String>,
    file_version: String,
    created_ms: i64,
    expires_ms: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct TrashJson {
    content_sha256_hex: String,
    trashed_ms: i64,
    trashed_by: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct SavedViewJson {
    view_id: u64,
    owner: Option<String>,
    name: String,
    query: String,
    created_ms: i64,
    /// Absent in a snapshot written before the display flags existed.
    #[serde(default)]
    on_dashboard: bool,
    #[serde(default)]
    in_sidebar: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct NoteJson {
    note_id: u64,
    content_sha256_hex: String,
    text: String,
    author: Option<String>,
    created_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct DetailsJson {
    content_sha256_hex: String,
    title: Option<String>,
    created_day: Option<String>,
    asn: Option<u32>,
    updated_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct CustomerJson {
    content_sha256_hex: String,
    customer: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct WikiPlaceJson {
    content_sha256_hex: String,
    path: String,
    placed_at_unix_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct CollectionJson {
    content_sha256_hex: String,
    collection: String,
    /// The version this document replaced. Absent in a snapshot written
    /// before versions existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    supersedes: Option<String>,
}

impl SnapshotFile {
    fn from_snapshot(s: &MetaSnapshot, now_ms: i64) -> Self {
        Self {
            schema: SNAPSHOT_SCHEMA.to_string(),
            taken_at_unix_ms: now_ms,
            definitions: s
                .definitions
                .iter()
                .map(|d| DefinitionJson {
                    kind: d.kind.as_str().to_string(),
                    definition_id: d.definition_id,
                    name: d.name.clone(),
                    match_algorithm: d.match_algorithm,
                    match_pattern: d.match_pattern.clone(),
                    case_insensitive: d.case_insensitive,
                    retired: d.retired,
                    created_at_unix_ms: d.created_at_unix_ms,
                })
                .collect(),
            assignments: s
                .assignments
                .iter()
                .map(|a| AssignmentJson {
                    content_sha256_hex: a.content_sha256_hex.clone(),
                    kind: a.kind.as_str().to_string(),
                    definition_id: a.definition_id,
                    source: a.source.as_str().to_string(),
                    assigned_at_unix_ms: a.assigned_at_unix_ms,
                })
                .collect(),
            reviews: s
                .reviews
                .iter()
                .map(|r| ReviewJson {
                    content_sha256_hex: r.content_sha256_hex.clone(),
                    reviewed_at_unix_ms: r.reviewed_at_unix_ms,
                })
                .collect(),
            customers: s
                .customers
                .iter()
                .map(|(h, c)| CustomerJson {
                    content_sha256_hex: h.clone(),
                    customer: c.clone(),
                })
                .collect(),
            collections: s
                .collections
                .iter()
                .map(|r| CollectionJson {
                    content_sha256_hex: r.content_sha256_hex.clone(),
                    collection: r.collection.as_str().to_string(),
                    supersedes: r.supersedes.clone(),
                })
                .collect(),
            details: s
                .details
                .iter()
                .map(|d| DetailsJson {
                    content_sha256_hex: d.content_sha256_hex.clone(),
                    title: d.title.clone(),
                    created_day: d.created_day.clone(),
                    asn: d.asn,
                    updated_ms: d.updated_ms,
                })
                .collect(),
            notes: s
                .notes
                .iter()
                .map(|n| NoteJson {
                    note_id: n.note_id,
                    content_sha256_hex: n.content_sha256_hex.clone(),
                    text: n.text.clone(),
                    author: n.author.clone(),
                    created_ms: n.created_ms,
                })
                .collect(),
            saved_views: s
                .saved_views
                .iter()
                .map(|v| SavedViewJson {
                    view_id: v.view_id,
                    owner: v.owner.clone(),
                    name: v.name.clone(),
                    query: v.query.clone(),
                    created_ms: v.created_ms,
                    on_dashboard: v.on_dashboard,
                    in_sidebar: v.in_sidebar,
                })
                .collect(),
            trash: s
                .trash
                .iter()
                .map(|t| TrashJson {
                    content_sha256_hex: t.content_sha256_hex.clone(),
                    trashed_ms: t.trashed_ms,
                    trashed_by: t.trashed_by.clone(),
                })
                .collect(),
            storage_paths: s
                .storage_paths
                .iter()
                .map(|p| StoragePathJson {
                    path_id: p.path_id,
                    name: p.name.clone(),
                    template: p.template.clone(),
                    retired: p.retired,
                    created_ms: p.created_ms,
                })
                .collect(),
            document_paths: s
                .document_paths
                .iter()
                .map(|r| DocumentPathJson {
                    content_sha256_hex: r.content_sha256_hex.clone(),
                    path_id: r.path_id,
                    assigned_at_unix_ms: r.assigned_at_unix_ms,
                })
                .collect(),
            custom_fields: s
                .custom_fields
                .iter()
                .map(|f| CustomFieldJson {
                    field_id: f.field_id,
                    name: f.name.clone(),
                    data_type: f.data_type.as_str().to_string(),
                    retired: f.retired,
                    created_ms: f.created_ms,
                })
                .collect(),
            field_values: s
                .field_values
                .iter()
                .map(|v| FieldValueJson {
                    content_sha256_hex: v.content_sha256_hex.clone(),
                    field_id: v.field_id,
                    value: v.value.clone(),
                    updated_ms: v.updated_ms,
                })
                .collect(),
            history: s
                .history
                .iter()
                .map(|h| HistoryJson {
                    entry_id: h.entry_id,
                    content_sha256_hex: h.content_sha256_hex.clone(),
                    at_ms: h.at_ms,
                    actor: h.actor.clone(),
                    action: h.action.as_str().to_string(),
                    detail: h.detail.clone(),
                })
                .collect(),
            share_links: s
                .share_links
                .iter()
                .map(|l| ShareLinkJson {
                    slug: l.slug.clone(),
                    content_sha256_hex: l.content_sha256_hex.clone(),
                    owner: l.owner.clone(),
                    file_version: l.file_version.as_str().to_string(),
                    created_ms: l.created_ms,
                    expires_ms: l.expires_ms,
                })
                .collect(),
            workflows: s
                .workflows
                .iter()
                .map(|w| WorkflowJson {
                    workflow_id: w.workflow_id,
                    name: w.name.clone(),
                    enabled: w.enabled,
                    sort_order: w.sort_order,
                    filename_filter: w.filename_filter.clone(),
                    match_algorithm: w.match_algorithm,
                    match_pattern: w.match_pattern.clone(),
                    match_insensitive: w.match_insensitive,
                    actions: w.actions.iter().map(|a| a.encode()).collect(),
                    created_ms: w.created_ms,
                })
                .collect(),
            deleted_workflow_ids: s.deleted_workflow_ids.clone(),
            wiki_places: s
                .wiki_places
                .iter()
                .map(|r| WikiPlaceJson {
                    content_sha256_hex: r.content_sha256_hex.clone(),
                    path: r.path.clone(),
                    placed_at_unix_ms: r.placed_at_unix_ms,
                })
                .collect(),
            placements: s
                .placements
                .iter()
                .map(|r| PlacementJson {
                    content_sha256_hex: r.content_sha256_hex.clone(),
                    tier: r.tier.clone(),
                    locator: r.locator.clone(),
                    written_at_unix_ms: r.written_at_unix_ms,
                })
                .collect(),
            cold_choices: s
                .cold_choices
                .iter()
                .map(|r| ColdChoiceJson {
                    collection: r.collection.as_str().to_string(),
                    tier: r.tier.as_str().to_string(),
                    chosen_by: r.chosen_by.clone(),
                    chosen_at_unix_ms: r.chosen_at_unix_ms,
                })
                .collect(),
            deletion_decisions: s
                .deletion_decisions
                .iter()
                .map(|r| DeletionDecisionJson {
                    content_sha256_hex: r.content_sha256_hex.clone(),
                    kind: r.kind.clone(),
                    collection: r.collection.clone(),
                    customer: r.customer.clone(),
                    filename: r.filename.clone(),
                    actor: r.actor.clone(),
                    roles: r.roles.clone(),
                    reason: r.reason.clone(),
                    decided_at_unix_ms: r.decided_at_unix_ms,
                })
                .collect(),
        }
    }

    fn to_snapshot(&self) -> Result<MetaSnapshot, ReplicaError> {
        if self.schema != SNAPSHOT_SCHEMA {
            return Err(ReplicaError::Invalid(format!(
                "metadata snapshot schema {}",
                self.schema
            )));
        }
        let kind =
            |k: &str| MetaKind::parse(k).ok_or_else(|| ReplicaError::Invalid(format!("kind {k}")));
        Ok(MetaSnapshot {
            definitions: self
                .definitions
                .iter()
                .map(|d| {
                    Ok(DefinitionRow {
                        kind: kind(&d.kind)?,
                        definition_id: d.definition_id,
                        name: d.name.clone(),
                        match_algorithm: d.match_algorithm,
                        match_pattern: d.match_pattern.clone(),
                        case_insensitive: d.case_insensitive,
                        retired: d.retired,
                        created_at_unix_ms: d.created_at_unix_ms,
                    })
                })
                .collect::<Result<_, ReplicaError>>()?,
            assignments: self
                .assignments
                .iter()
                .map(|a| {
                    Ok(AssignmentRow {
                        content_sha256_hex: a.content_sha256_hex.clone(),
                        kind: kind(&a.kind)?,
                        definition_id: a.definition_id,
                        source: Source::parse(&a.source)
                            .ok_or_else(|| ReplicaError::Invalid(format!("source {}", a.source)))?,
                        assigned_at_unix_ms: a.assigned_at_unix_ms,
                    })
                })
                .collect::<Result<_, ReplicaError>>()?,
            reviews: self
                .reviews
                .iter()
                .map(|r| ReviewRow {
                    content_sha256_hex: r.content_sha256_hex.clone(),
                    reviewed_at_unix_ms: r.reviewed_at_unix_ms,
                })
                .collect(),
            customers: self
                .customers
                .iter()
                .map(|c| (c.content_sha256_hex.clone(), c.customer.clone()))
                .collect(),
            // A collection decides who sees a document, so a spelling this
            // build does not know fails the restore: read as the archive
            // default, a contract would land with the archive's readers.
            collections: self
                .collections
                .iter()
                .map(|c| {
                    Collection::parse(&c.collection)
                        .map(|col| CollectionRow {
                            content_sha256_hex: c.content_sha256_hex.clone(),
                            collection: col,
                            supersedes: c.supersedes.clone(),
                        })
                        .ok_or_else(|| {
                            ReplicaError::Invalid(format!("collection {}", c.collection))
                        })
                })
                .collect::<Result<_, ReplicaError>>()?,
            details: self
                .details
                .iter()
                .map(|d| DetailsRow {
                    content_sha256_hex: d.content_sha256_hex.clone(),
                    title: d.title.clone(),
                    created_day: d.created_day.clone(),
                    asn: d.asn,
                    updated_ms: d.updated_ms,
                })
                .collect(),
            notes: self
                .notes
                .iter()
                .map(|n| NoteRow {
                    note_id: n.note_id,
                    content_sha256_hex: n.content_sha256_hex.clone(),
                    text: n.text.clone(),
                    author: n.author.clone(),
                    created_ms: n.created_ms,
                })
                .collect(),
            saved_views: self
                .saved_views
                .iter()
                .map(|v| SavedViewRow {
                    view_id: v.view_id,
                    owner: v.owner.clone(),
                    name: v.name.clone(),
                    query: v.query.clone(),
                    created_ms: v.created_ms,
                    on_dashboard: v.on_dashboard,
                    in_sidebar: v.in_sidebar,
                })
                .collect(),
            trash: self
                .trash
                .iter()
                .map(|t| TrashRow {
                    content_sha256_hex: t.content_sha256_hex.clone(),
                    trashed_ms: t.trashed_ms,
                    trashed_by: t.trashed_by.clone(),
                })
                .collect(),
            storage_paths: self
                .storage_paths
                .iter()
                .map(|p| StoragePathRow {
                    path_id: p.path_id,
                    name: p.name.clone(),
                    template: p.template.clone(),
                    retired: p.retired,
                    created_ms: p.created_ms,
                })
                .collect(),
            document_paths: self
                .document_paths
                .iter()
                .map(|r| DocumentPathRow {
                    content_sha256_hex: r.content_sha256_hex.clone(),
                    path_id: r.path_id,
                    assigned_at_unix_ms: r.assigned_at_unix_ms,
                })
                .collect(),
            custom_fields: self
                .custom_fields
                .iter()
                .map(|f| {
                    Ok(CustomFieldRow {
                        field_id: f.field_id,
                        name: f.name.clone(),
                        data_type: FieldType::parse(&f.data_type).ok_or_else(|| {
                            ReplicaError::Invalid(format!("field type {}", f.data_type))
                        })?,
                        retired: f.retired,
                        created_ms: f.created_ms,
                    })
                })
                .collect::<Result<_, ReplicaError>>()?,
            field_values: self
                .field_values
                .iter()
                .map(|v| FieldValueRow {
                    content_sha256_hex: v.content_sha256_hex.clone(),
                    field_id: v.field_id,
                    value: v.value.clone(),
                    updated_ms: v.updated_ms,
                })
                .collect(),
            history: self
                .history
                .iter()
                .map(|h| {
                    Ok(HistoryRow {
                        entry_id: h.entry_id,
                        content_sha256_hex: h.content_sha256_hex.clone(),
                        at_ms: h.at_ms,
                        actor: h.actor.clone(),
                        action: HistoryAction::parse(&h.action).ok_or_else(|| {
                            ReplicaError::Invalid(format!("history action {}", h.action))
                        })?,
                        detail: h.detail.clone(),
                    })
                })
                .collect::<Result<_, ReplicaError>>()?,
            share_links: self
                .share_links
                .iter()
                .map(|l| {
                    Ok(ShareLinkRow {
                        slug: l.slug.clone(),
                        content_sha256_hex: l.content_sha256_hex.clone(),
                        owner: l.owner.clone(),
                        file_version: ShareFileVersion::parse(&l.file_version).ok_or_else(
                            || ReplicaError::Invalid(format!("file version {}", l.file_version)),
                        )?,
                        created_ms: l.created_ms,
                        expires_ms: l.expires_ms,
                    })
                })
                .collect::<Result<_, ReplicaError>>()?,
            workflows: self
                .workflows
                .iter()
                .map(|w| {
                    let actions = w
                        .actions
                        .iter()
                        .map(|a| {
                            WorkflowAction::parse(a).ok_or_else(|| {
                                ReplicaError::Invalid(format!("workflow action {a}"))
                            })
                        })
                        .collect::<Result<_, ReplicaError>>()?;
                    Ok(WorkflowRow {
                        workflow_id: w.workflow_id,
                        name: w.name.clone(),
                        enabled: w.enabled,
                        sort_order: w.sort_order,
                        filename_filter: w.filename_filter.clone(),
                        match_algorithm: w.match_algorithm,
                        match_pattern: w.match_pattern.clone(),
                        match_insensitive: w.match_insensitive,
                        actions,
                        created_ms: w.created_ms,
                    })
                })
                .collect::<Result<_, ReplicaError>>()?,
            deleted_workflow_ids: self.deleted_workflow_ids.clone(),
            // A place is not an access fact; a path the store would not write
            // is skipped on import, so it is carried through as it is.
            wiki_places: self
                .wiki_places
                .iter()
                .map(|w| WikiPlaceRow {
                    content_sha256_hex: w.content_sha256_hex.clone(),
                    path: w.path.clone(),
                    placed_at_unix_ms: w.placed_at_unix_ms,
                })
                .collect(),
            // A tier this build does not know is kept and never read from.
            placements: self
                .placements
                .iter()
                .map(|p| PlacementRow {
                    content_sha256_hex: p.content_sha256_hex.clone(),
                    tier: p.tier.clone(),
                    locator: p.locator.clone(),
                    written_at_unix_ms: p.written_at_unix_ms,
                })
                .collect(),
            // A collection or tier this build does not know is skipped: it is
            // never read as another store.
            cold_choices: self
                .cold_choices
                .iter()
                .filter_map(|c| {
                    Some(ColdChoiceRow {
                        collection: Collection::parse(&c.collection)?,
                        tier: Tier::parse(&c.tier)?,
                        chosen_by: c.chosen_by.clone(),
                        chosen_at_unix_ms: c.chosen_at_unix_ms,
                    })
                })
                .collect(),
            // Every decision is kept as it was, an unknown kind included: it
            // allows nothing, but it is still a record.
            deletion_decisions: self
                .deletion_decisions
                .iter()
                .map(|d| DeletionDecisionRow {
                    content_sha256_hex: d.content_sha256_hex.clone(),
                    kind: d.kind.clone(),
                    collection: d.collection.clone(),
                    customer: d.customer.clone(),
                    filename: d.filename.clone(),
                    actor: d.actor.clone(),
                    roles: d.roles.clone(),
                    reason: d.reason.clone(),
                    decided_at_unix_ms: d.decided_at_unix_ms,
                })
                .collect(),
        })
    }
}

/// What [`Replica::replicate`] did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReplicateReport {
    /// Documents whose record was missing and has now been written.
    pub uploaded: usize,
    /// Documents (copies or pending deletes) that failed this time.
    pub failed: usize,
    /// Pending S3 deletes carried out.
    pub deleted: usize,
}

/// What [`restore`] did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RestoreReport {
    /// Documents written locally from S3.
    pub restored: usize,
    /// Documents already present locally (an interrupted restore resuming).
    pub already_local: usize,
    /// Records skipped because they failed a check.
    pub skipped: usize,
    /// Documents restored without their original, because it was missing in S3
    /// or failed its hash check.
    pub without_original: usize,
    /// Whether a metadata snapshot was imported.
    pub metadata: bool,
}

/// The S3 side of the archive.
pub struct Replica {
    store: Arc<dyn ObjectStore>,
    prefix: String,
    /// Serializes snapshot uploads; each reads the state while holding it, so
    /// an older snapshot never lands after a newer one.
    snapshot: Arc<tokio::sync::Mutex<()>>,
}

async fn blocking<T: Send + 'static>(
    f: impl FnOnce() -> Result<T, ObjectError> + Send + 'static,
) -> Result<T, ReplicaError> {
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|e| ReplicaError::Local(format!("task: {e}")))?
        .map_err(ReplicaError::Object)
}

fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .and_then(|d| i64::try_from(d.as_millis()).ok())
        .unwrap_or(0)
}

impl Replica {
    pub fn new(store: Arc<dyn ObjectStore>, prefix: &str) -> Self {
        Self {
            store,
            prefix: prefix.trim_matches('/').to_string(),
            snapshot: Arc::new(tokio::sync::Mutex::new(())),
        }
    }

    fn key(&self, rest: &str) -> String {
        if self.prefix.is_empty() {
            rest.to_string()
        } else {
            format!("{}/{rest}", self.prefix)
        }
    }

    /// The object at `key` in the S3 copy, for the cold-tier read-through
    /// (`cold.rs`). The caller checks it against the hash it expects.
    ///
    /// # Errors
    /// [`ReplicaError::Object`] when the read fails or the object is absent.
    pub async fn get_object(&self, key: &str) -> Result<Vec<u8>, ReplicaError> {
        let s = self.store.clone();
        let k = key.to_string();
        blocking(move || s.get(&k)).await
    }

    pub fn original_key(&self, hash: &str) -> String {
        self.key(&format!("originals/{hash}"))
    }

    pub fn record_key(&self, hash: &str) -> String {
        self.key(&format!("documents/{hash}.json"))
    }

    fn records_prefix(&self) -> String {
        self.key("documents/")
    }

    pub fn snapshot_key(&self) -> String {
        self.key("metadata/current.json")
    }

    /// Hashes that have a record in S3.
    ///
    /// # Errors
    /// [`ReplicaError::Object`] when the listing fails.
    pub async fn recorded_hashes(&self) -> Result<HashSet<String>, ReplicaError> {
        self.listed_hashes(self.records_prefix(), ".json").await
    }

    /// Hashes that have an original in S3.
    ///
    /// # Errors
    /// [`ReplicaError::Object`] when the listing fails.
    pub async fn original_hashes(&self) -> Result<HashSet<String>, ReplicaError> {
        self.listed_hashes(self.key("originals/"), "").await
    }

    async fn listed_hashes(
        &self,
        prefix: String,
        suffix: &'static str,
    ) -> Result<HashSet<String>, ReplicaError> {
        let store = self.store.clone();
        let p = prefix.clone();
        let keys = blocking(move || store.list(&p)).await?;
        Ok(keys
            .iter()
            .filter_map(|k| k.strip_prefix(prefix.as_str()))
            .filter_map(|k| k.strip_suffix(suffix))
            .filter(|h| ContentSha256::from_hex(h).is_some())
            .map(str::to_string)
            .collect())
    }

    /// Local documents whose S3 copy is missing or incomplete: no record, or
    /// a local original that S3 does not hold. The second case is a document
    /// stored before originals were kept, whose original was attached later by
    /// a re-upload; its record then still says `has_original: false`, and
    /// copying it again uploads the original and rewrites the record. Also the
    /// documents [`Self::record_copy_intent`] noted as changed.
    async fn pending(
        &self,
        store: &LanceStore,
        blobs: &Arc<BlobStore>,
    ) -> Result<Vec<String>, ReplicaError> {
        let recorded = self.recorded_hashes().await?;
        let originals = self.original_hashes().await?;
        let local_hashes = store.hashes().await.map_err(local)?;
        let b = blobs.clone();
        tokio::task::spawn_blocking(move || {
            local_hashes
                .into_iter()
                .filter(|h| {
                    if !recorded.contains(h) || b.root().join(COPY_INTENTS).join(h).exists() {
                        return true;
                    }
                    !originals.contains(h)
                        && ContentSha256::from_hex(h).is_some_and(|k| b.contains(&k))
                })
                .collect()
        })
        .await
        .map_err(|e| ReplicaError::Local(format!("task: {e}")))
    }

    /// Copy one local document: its original first (when there is one), then
    /// its record. `lock` is the lock a delete of the same document holds. It
    /// is taken only for the two local checks, never across S3 I/O, so a slow
    /// S3 never holds up an upload or delete:
    ///
    /// 1. under the lock, read the row; a document already deleted is not
    ///    copied (`Ok(false)`);
    /// 2. without the lock, upload the original and the record;
    /// 3. under the lock, check the row again. If a delete removed it while
    ///    the copy ran, the copy removes what it just wrote (record first) and
    ///    returns `Ok(false)`, so a deleted document never stays in S3.
    ///
    /// If that compensating delete fails, the record stays in S3 and a restore
    /// would bring the document back; it is logged with the hash.
    ///
    /// # Errors
    /// [`ReplicaError`] when the document cannot be read locally or written to S3.
    pub async fn upload_document(
        &self,
        store: &LanceStore,
        blobs: &Arc<BlobStore>,
        hash: &str,
        lock: DocLock,
    ) -> Result<bool, ReplicaError> {
        let key = ContentSha256::from_hex(hash)
            .ok_or_else(|| ReplicaError::Invalid(format!("hash {hash}")))?;
        // A few rounds: if the document was deleted and uploaded again while a
        // round's PUTs ran, its row changed and the record just written is the
        // old one, so the next round copies the new row over it.
        for _ in 0..COPY_ROUNDS {
            let row = {
                let _held = lock.clone().lock_owned().await;
                match store.get(hash).await.map_err(local)? {
                    Some(row) => row,
                    None => return Ok(false),
                }
            };
            let b = blobs.clone();
            let original = tokio::task::spawn_blocking(move || b.get(&key))
                .await
                .map_err(|e| ReplicaError::Local(format!("task: {e}")))?
                .map_err(local)?;
            // A freed original (Speicherplatz freigeben, `cold::free_local`) is
            // not kept locally, but its S3 copy, written before it was freed,
            // still is: the record keeps saying so, or a restore would lose it.
            let s3_placed = original.is_none()
                && store
                    .meta()
                    .placements_of(hash)
                    .await
                    .map_err(local)?
                    .iter()
                    .any(|p| p.tier == Tier::S3.as_str());
            let has_original = original.is_some() || s3_placed;
            if let Some(bytes) = original {
                let s = self.store.clone();
                let k = self.original_key(hash);
                let put_key = k.clone();
                blocking(move || s.put(&put_key, &bytes, "application/octet-stream")).await?;
                // Bytes before address: the placement is recorded only now that
                // the PUT was confirmed, so a failed copy leaves no row.
                store
                    .meta()
                    .set_placement(hash, Tier::S3, &k, now_ms())
                    .await
                    .map_err(local)?;
            }
            let record = DocumentRecord {
                schema: RECORD_SCHEMA.to_string(),
                content_sha256_hex: hash.to_string(),
                filename: row.filename,
                ingested_at_unix_ms: row.ingested_at_unix_ms,
                mean_confidence: row.mean_confidence,
                low_confidence: row.low_confidence,
                doc_ir_json: row.doc_ir_json,
                spo_json: row.spo_json,
                recalled_json: row.recalled_json,
                reader_version: row.reader_version,
                has_original,
            };
            let body = serde_json::to_vec(&record).map_err(local)?;
            let s = self.store.clone();
            let k = self.record_key(hash);
            blocking(move || s.put(&k, &body, "application/json")).await?;

            let held = lock.clone().lock_owned().await;
            match store.get(hash).await.map_err(local)? {
                Some(r)
                    if r.ingested_at_unix_ms == record.ingested_at_unix_ms
                        && r.filename == record.filename
                        && r.mean_confidence == record.mean_confidence
                        && r.low_confidence == record.low_confidence
                        && r.doc_ir_json == record.doc_ir_json
                        && r.spo_json == record.spo_json
                        && r.recalled_json == record.recalled_json
                        && r.reader_version == record.reader_version =>
                {
                    // Under the lock a new reading is written under, so an
                    // intent noted for one is never removed here.
                    remove_if_present(&blobs.root().join(COPY_INTENTS).join(hash))?;
                    return Ok(true);
                }
                // Read again, or deleted and uploaded again, meanwhile: copy
                // the new row, now or on the next pass.
                Some(_) => Self::record_copy_intent(blobs, hash)?,
                None => {
                    drop(held);
                    // The copy is being removed, so is its placement.
                    if let Err(e) = store.meta().drop_placement(hash, Tier::S3).await {
                        eprintln!("replica: {hash}: placement not dropped: {e}");
                    }
                    if let Err(e) = self.delete_document(hash).await {
                        eprintln!(
                            "replica: {hash} was deleted while being copied and removing the \
                             copy failed: {e}; the S3 copy still holds it"
                        );
                        return Err(e);
                    }
                    return Ok(false);
                }
            }
        }
        Err(ReplicaError::Invalid(format!(
            "{hash} changed during {COPY_ROUNDS} copy rounds; the replicator will retry"
        )))
    }

    /// Record that the row of `hash` changed and its S3 record must be written
    /// again. The intent is a file under [`COPY_INTENTS`] in `blobs`, so it
    /// survives a failed copy and a restart; a finished copy removes it.
    ///
    /// # Errors
    /// [`ReplicaError::Local`] when the intent cannot be written.
    pub fn record_copy_intent(blobs: &BlobStore, hash: &str) -> Result<(), ReplicaError> {
        Self::record_intent(blobs, COPY_INTENTS, hash)
    }

    fn record_intent(blobs: &BlobStore, kind: &str, hash: &str) -> Result<(), ReplicaError> {
        if ContentSha256::from_hex(hash).is_none() {
            return Err(ReplicaError::Invalid(format!("hash {hash}")));
        }
        let dir = blobs.root().join(kind);
        std::fs::create_dir_all(&dir).map_err(local)?;
        std::fs::write(dir.join(hash), b"").map_err(local)
    }

    /// Record that `hash` was deleted locally and must be removed from S3.
    /// The intent is a file under [`DELETE_INTENTS`] in `blobs`, so it survives
    /// a failed S3 delete and a restart; the replicator retries it on every
    /// pass until it succeeds. Unlike a missing copy, a missing delete could
    /// not otherwise be found again: the replicator never deletes on its own.
    ///
    /// # Errors
    /// [`ReplicaError::Local`] when the intent cannot be written.
    pub fn record_delete_intent(blobs: &BlobStore, hash: &str) -> Result<(), ReplicaError> {
        Self::record_intent(blobs, DELETE_INTENTS, hash)
    }

    /// The hashes with a pending S3 delete.
    fn delete_intents(blobs: &BlobStore) -> Vec<String> {
        let Ok(entries) = std::fs::read_dir(blobs.root().join(DELETE_INTENTS)) else {
            return Vec::new();
        };
        let mut out: Vec<String> = entries
            .filter_map(Result::ok)
            .filter_map(|e| e.file_name().into_string().ok())
            .filter(|h| ContentSha256::from_hex(h).is_some())
            .collect();
        out.sort();
        out
    }

    /// Carry out one pending S3 delete. If the document is local again (it
    /// was uploaded again after the delete), the intent is dropped and nothing
    /// is deleted: the copy of the new upload owns those keys. Otherwise the
    /// S3 objects are removed (record first) and the intent with them.
    /// `Ok(true)` when S3 objects were removed.
    ///
    /// # Errors
    /// [`ReplicaError`] when the S3 delete fails; the intent then stays.
    pub async fn apply_delete_intent(
        &self,
        store: &LanceStore,
        blobs: &Arc<BlobStore>,
        hash: &str,
        lock: DocLock,
    ) -> Result<bool, ReplicaError> {
        let intent = blobs.root().join(DELETE_INTENTS).join(hash);
        let back = {
            let _held = lock.lock_owned().await;
            store.get(hash).await.map_err(local)?.is_some()
        };
        if back {
            remove_if_present(&intent)?;
            return Ok(false);
        }
        self.delete_document(hash).await?;
        remove_if_present(&intent)?;
        Ok(true)
    }

    /// Remove one document from S3: the record first, then the original, so a
    /// failure leaves an unused original, never a record without its original.
    ///
    /// # Errors
    /// [`ReplicaError::Object`] when a delete fails.
    pub async fn delete_document(&self, hash: &str) -> Result<(), ReplicaError> {
        let s = self.store.clone();
        let k = self.record_key(hash);
        blocking(move || s.delete(&k)).await?;
        let s = self.store.clone();
        let k = self.original_key(hash);
        blocking(move || s.delete(&k)).await
    }

    /// Upload the current metadata as the snapshot, unless a degraded restore
    /// left a [`SNAPSHOT_HOLD`] in `blobs`.
    ///
    /// # Errors
    /// [`ReplicaError`] when the metadata cannot be read or written, or
    /// [`ReplicaError::Invalid`] while the hold is in place.
    pub async fn upload_snapshot(
        &self,
        store: &LanceStore,
        blobs: &Arc<BlobStore>,
    ) -> Result<(), ReplicaError> {
        if blobs.root().join(SNAPSHOT_HOLD).exists() {
            return Err(ReplicaError::Invalid(format!(
                "metadata snapshot not replaced: a restore skipped damaged records \
                 (listed in {SNAPSHOT_HOLD}); remove that file once they are dealt with"
            )));
        }
        let serial = self.snapshot.clone().lock_owned().await;
        let snap = store.meta().export().await.map_err(local)?;
        let body =
            serde_json::to_vec(&SnapshotFile::from_snapshot(&snap, now_ms())).map_err(local)?;
        let s = self.store.clone();
        let k = self.snapshot_key();
        // Released only when the PUT has returned, even if this future is
        // dropped: an older snapshot can never land after a newer one.
        blocking(move || {
            let _serial = serial;
            s.put(&k, &body, "application/json")
        })
        .await
    }

    /// Copy every local document whose S3 copy is missing or lacks its
    /// original, then upload the snapshot. Never deletes anything in S3.
    ///
    /// # Errors
    /// [`ReplicaError`] when the listing, the local read or the snapshot fails.
    /// A single document that fails to copy is counted, not returned.
    pub async fn replicate(
        &self,
        store: &LanceStore,
        blobs: &Arc<BlobStore>,
        lock_for: &(dyn Fn(&ContentSha256) -> DocLock + Sync),
    ) -> Result<ReplicateReport, ReplicaError> {
        let mut report = ReplicateReport::default();
        for hash in Self::delete_intents(blobs) {
            let Some(key) = ContentSha256::from_hex(&hash) else {
                continue;
            };
            match self
                .apply_delete_intent(store, blobs, &hash, lock_for(&key))
                .await
            {
                Ok(true) => report.deleted += 1,
                Ok(false) => {}
                Err(e) => {
                    eprintln!("replica: deleting {hash} from S3 failed: {e}; will retry");
                    report.failed += 1;
                }
            }
        }
        for hash in self.pending(store, blobs).await? {
            let Some(key) = ContentSha256::from_hex(&hash) else {
                continue;
            };
            match self
                .upload_document(store, blobs, &hash, lock_for(&key))
                .await
            {
                Ok(true) => report.uploaded += 1,
                Ok(false) => {}
                Err(e) => {
                    eprintln!("replica: copying {hash} failed: {e}");
                    report.failed += 1;
                }
            }
        }
        self.upload_snapshot(store, blobs).await?;
        Ok(report)
    }

    /// Local documents whose S3 copy is missing or lacks its original.
    ///
    /// # Errors
    /// [`ReplicaError`] when the listing or the local read fails.
    pub async fn backlog(
        &self,
        store: &LanceStore,
        blobs: &Arc<BlobStore>,
    ) -> Result<usize, ReplicaError> {
        Ok(self.pending(store, blobs).await?.len() + Self::delete_intents(blobs).len())
    }
}

/// Whether a start must restore: the local archive is empty, or an earlier
/// restore did not finish.
///
/// # Errors
/// [`ReplicaError::Local`] when the archive cannot be counted.
pub async fn needs_restore(store: &LanceStore, blob_dir: &Path) -> Result<bool, ReplicaError> {
    if blob_dir.join(RESTORE_MARKER).exists() {
        return Ok(true);
    }
    Ok(store.count().await.map_err(local)? == 0)
}

/// Restore the local archive from S3 (`docs/RECOVERY.md` §6). Idempotent: an
/// interrupted restore resumes, skipping documents already local.
///
/// # Errors
/// [`ReplicaError::Object`] when the bucket cannot be listed or a record cannot
/// be read; the marker then stays and the next start resumes.
/// [`ReplicaError::Local`] when the local archive cannot be written.
pub async fn restore(
    replica: &Replica,
    store: &LanceStore,
    blobs: &Arc<BlobStore>,
) -> Result<RestoreReport, ReplicaError> {
    restore_with(replica, store, blobs, &|p| {
        std::fs::remove_file(p).map_err(local)
    })
    .await
}

/// [`restore`], with the removal of the marker passed in, so a test can
/// stop the end of a restore at that point.
async fn restore_with(
    replica: &Replica,
    store: &LanceStore,
    blobs: &Arc<BlobStore>,
    remove_marker: &(dyn Fn(&Path) -> Result<(), ReplicaError> + Sync),
) -> Result<RestoreReport, ReplicaError> {
    let marker = blobs.root().join(RESTORE_MARKER);
    let pinned = blobs.root().join(RESTORE_SNAPSHOT);
    // A first restore (empty archive) imports the metadata of every local
    // document. A restore over a live archive is the retry of a snapshot
    // hold: it imports only the held documents' metadata, so it never
    // overwrites metadata changed locally since the snapshot. The marker says
    // which kind is running, so an interrupted one resumes as the same kind.
    // A snapshot hold makes it a retry even with no document local: a first
    // restore that skipped every record leaves an empty archive, and running
    // the next one as a first restore again would import the snapshot's
    // definitions over local edits.
    let fresh = match std::fs::read(&marker) {
        Ok(body) => body.starts_with(MARKER_FIRST),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            !blobs.root().join(SNAPSHOT_HOLD).exists() && store.count().await.map_err(local)? == 0
        }
        Err(e) => return Err(local(e)),
    };
    let held: HashSet<String> = std::fs::read_to_string(blobs.root().join(SNAPSHOT_HOLD))
        .map(|t| t.lines().map(str::to_string).collect())
        .unwrap_or_default();
    // A pin belongs to the restore its marker announces. A pin without a
    // marker is left over from a restore that finished (marker removed, pin
    // not yet), so a new restore drops it and reads the current snapshot.
    let retry_restored_path = blobs.root().join(RETRY_RESTORED);
    let rejected_path = blobs.root().join(HOLD_REJECTED);
    if !marker.exists() {
        remove_if_present(&pinned)?;
        remove_if_present(&retry_restored_path)?;
        // A new first restore decides afresh; a retry keeps the list. A list
        // left without a hold belongs to no restore.
        if fresh || !blobs.root().join(SNAPSHOT_HOLD).exists() {
            remove_if_present(&rejected_path)?;
        }
    }
    // `None` until a first restore has saved its decision.
    let saved_rejections = match std::fs::read_to_string(&rejected_path) {
        Ok(t) => Some(parse_rejections(&t)?),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(local(e)),
    };
    std::fs::write(&marker, if fresh { MARKER_FIRST } else { MARKER_RETRY }).map_err(local)?;

    let mut report = RestoreReport::default();
    // Documents whose record was damaged and skipped. They are listed in the
    // snapshot hold (below); their metadata is not imported locally. It stays
    // in the S3 snapshot, which the hold keeps from being replaced, so a later
    // restore after the record is repaired brings it back.
    let mut skipped_hashes: HashSet<String> = HashSet::new();
    let local_hashes: HashSet<String> = store.hashes().await.map_err(local)?.into_iter().collect();
    // An original present in S3 is restored even when its record still says
    // `has_original: false`: the record is rewritten only after the original
    // is uploaded, and a failed rewrite must not cost the original.
    let originals = replica.original_hashes().await?;
    let mut recorded: Vec<String> = replica.recorded_hashes().await?.into_iter().collect();
    recorded.sort();
    for hash in recorded {
        if local_hashes.contains(&hash) {
            report.already_local += 1;
            continue;
        }
        let s = replica.store.clone();
        let k = replica.record_key(&hash);
        let body = blocking(move || s.get(&k)).await?;
        let record: DocumentRecord = match serde_json::from_slice(&body) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("restore: record {hash} unreadable ({e}); skipped");
                report.skipped += 1;
                skipped_hashes.insert(hash.clone());
                continue;
            }
        };
        if record.schema != RECORD_SCHEMA || record.content_sha256_hex != hash {
            eprintln!("restore: record {hash} has the wrong schema or hash; skipped");
            report.skipped += 1;
            skipped_hashes.insert(hash.clone());
            continue;
        }
        let Some(key) = ContentSha256::from_hex(&hash) else {
            report.skipped += 1;
            skipped_hashes.insert(hash.clone());
            continue;
        };
        let ir = match ogar_doc_ir::from_json(&record.doc_ir_json) {
            Ok(ir) => ir,
            Err(e) => {
                eprintln!("restore: record {hash} has an unreadable DocIr ({e:?}); skipped");
                report.skipped += 1;
                skipped_hashes.insert(hash.clone());
                continue;
            }
        };
        if record.has_original || originals.contains(&hash) {
            let s = replica.store.clone();
            let k = replica.original_key(&hash);
            match blocking(move || s.get(&k)).await {
                Ok(bytes) if ContentSha256::of(&bytes) == key => {
                    let b = blobs.clone();
                    tokio::task::spawn_blocking(move || b.put(&key, &bytes))
                        .await
                        .map_err(|e| ReplicaError::Local(format!("task: {e}")))?
                        .map_err(local)?;
                }
                Ok(_) => {
                    eprintln!(
                        "restore: original of {hash} fails its hash check; restored without it"
                    );
                    report.without_original += 1;
                }
                Err(ReplicaError::Object(e)) if e.is_not_found() => {
                    eprintln!("restore: original of {hash} is missing; restored without it");
                    report.without_original += 1;
                }
                Err(e) => return Err(e),
            }
        }
        if !fresh {
            append_line(&retry_restored_path, &hash)?;
        }
        store
            .put_recalled(
                &key,
                record.filename.as_deref(),
                record.mean_confidence,
                record.low_confidence,
                &ir,
                record.ingested_at_unix_ms,
                record.spo_json.as_deref(),
                record.recalled_json.as_deref(),
                record.reader_version,
            )
            .await
            .map_err(local)?;
        report.restored += 1;
    }

    let fetched = match std::fs::read(&pinned) {
        Ok(body) => Ok(body),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let s = replica.store.clone();
            let k = replica.snapshot_key();
            let got = blocking(move || s.get(&k)).await;
            if let Ok(body) = &got {
                std::fs::write(&pinned, body).map_err(local)?;
            }
            got
        }
        Err(e) => return Err(local(e)),
    };
    match fetched {
        Ok(body) => {
            let file: SnapshotFile = serde_json::from_slice(&body)
                .map_err(|e| ReplicaError::Invalid(format!("metadata snapshot: {e}")))?;
            let snapshot = file.to_snapshot()?;
            // Only documents that are local get their assignments and reviews.
            // Importing rows for skipped documents too would leave rows that a
            // later restore, from a different snapshot, could not replace.
            let local_now: HashSet<String> =
                store.hashes().await.map_err(local)?.into_iter().collect();
            let live: HashSet<String> = if fresh {
                local_now
            } else {
                let written: HashSet<String> = match std::fs::read_to_string(&retry_restored_path) {
                    Ok(t) => t.lines().map(str::to_string).collect(),
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => HashSet::new(),
                    Err(e) => return Err(local(e)),
                };
                local_now
                    .intersection(&held)
                    .filter(|h| written.contains(*h))
                    .cloned()
                    .collect()
            };
            // A retry imports only the held documents' rows, and no saved
            // views: those belong to no document, and a view deleted locally
            // since the first restore must not come back.
            if fresh {
                // The decision is saved before the import writes anything, so
                // an interrupted first restore resumes with it: the import may
                // rename definitions, and deciding again afterwards could
                // accept one the first decision refused.
                let decided = match saved_rejections {
                    Some(r) => r,
                    None => {
                        let r = store
                            .meta()
                            .plan_import_rejections(&snapshot)
                            .await
                            .map_err(local)?;
                        write_atomic(&rejected_path, rejections_text(&r).as_bytes())?;
                        r
                    }
                };
                let rejections = store
                    .meta()
                    .import_resumed(&snapshot, &live, &decided)
                    .await
                    .map_err(local)?;
                if rejections != decided {
                    write_atomic(&rejected_path, rejections_text(&rejections).as_bytes())?;
                }
            } else {
                store
                    .meta()
                    .import_held(&snapshot, &live, &saved_rejections.unwrap_or_default())
                    .await
                    .map_err(local)?;
            }
            report.metadata = true;
        }
        Err(ReplicaError::Object(e)) if e.is_not_found() => {}
        Err(e) => return Err(e),
    }

    let hold = blobs.root().join(SNAPSHOT_HOLD);
    if skipped_hashes.is_empty() {
        remove_if_present(&hold)?;
    } else {
        let mut list: Vec<&String> = skipped_hashes.iter().collect();
        list.sort();
        let body: String = list.iter().map(|h| format!("{h}\n")).collect();
        // The first restore saved its rejection list before its import, so a
        // hold that followed an import never exists without it.
        std::fs::write(&hold, body).map_err(local)?;
    }
    // The retry's list of written documents goes before the marker: once the
    // import above has run, an interruption that resumes the retry must not
    // import those documents' held metadata a second time.
    remove_if_present(&retry_restored_path)?;
    // Marker first, then the pin: while the marker exists the pin stays
    // authoritative, so an interruption between the two can never make a
    // resumed restore read a newer snapshot.
    remove_marker(&marker)?;
    remove_if_present(&pinned)?;
    // The rejection list outlives the marker: a restore interrupted while the
    // marker exists resumes with it. With no hold left, nothing needs it.
    if skipped_hashes.is_empty() {
        remove_if_present(&rejected_path)?;
    }
    Ok(report)
}

/// Replace the file at `path` with `body`: written to a temporary file beside
/// it, then renamed over it, so an interruption leaves the old file or the
/// new one, never a part of either.
fn write_atomic(path: &Path, body: &[u8]) -> Result<(), ReplicaError> {
    use std::io::Write;
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = std::path::PathBuf::from(tmp);
    let mut f = std::fs::File::create(&tmp).map_err(local)?;
    f.write_all(body).map_err(local)?;
    f.sync_all().map_err(local)?;
    drop(f);
    std::fs::rename(&tmp, path).map_err(local)?;
    if let Some(dir) = path.parent() {
        std::fs::File::open(dir)
            .and_then(|d| d.sync_all())
            .map_err(local)?;
    }
    Ok(())
}

/// Append `line` and a newline to the file at `path`, creating it.
fn append_line(path: &Path, line: &str) -> Result<(), ReplicaError> {
    use std::io::Write;
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(local)?;
    writeln!(f, "{line}").map_err(local)?;
    f.sync_all().map_err(local)
}

fn remove_if_present(path: &Path) -> Result<(), ReplicaError> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(local(e)),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;

    use tesseract_paperless::archive_meta::{MetaKind, Source};

    use super::*;
    use crate::s3::memory::MemoryStore;

    struct Local {
        store: LanceStore,
        blobs: Arc<BlobStore>,
        _dirs: (tempfile::TempDir, tempfile::TempDir),
    }

    async fn local() -> Local {
        let archive = tempfile::tempdir().expect("archive");
        let blobs = tempfile::tempdir().expect("blobs");
        Local {
            store: LanceStore::connect(&archive.path().to_string_lossy())
                .await
                .expect("connect"),
            blobs: Arc::new(BlobStore::open(blobs.path()).expect("blobs")),
            _dirs: (archive, blobs),
        }
    }

    fn ir(text: &str) -> ogar_doc_ir::DocIr {
        ogar_doc_ir::DocIr {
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
                    kind: ogar_doc_ir::RegionKind::Text,
                    bbox: ogar_doc_ir::BBoxRail {
                        tl: ogar_doc_ir::Rail { x: 0, y: 0 },
                        br: ogar_doc_ir::Rail { x: 10, y: 10 },
                    },
                    reading_order: 0,
                    text: Some(text.to_string()),
                    cells: Vec::new(),
                    children: Vec::new(),
                }],
            }],
            fields: Vec::new(),
        }
    }

    /// Store one document locally, with or without its original.
    async fn add(l: &Local, bytes: &[u8], name: &str, at: i64, with_original: bool) -> String {
        let key = ContentSha256::of(bytes);
        if with_original {
            l.blobs.put(&key, bytes).expect("blob");
        }
        l.store
            .put(&key, Some(name), 88, false, &ir(name), at, Some("[]"))
            .await
            .expect("row");
        format!("{key:?}")
    }

    fn replica(bucket: &Arc<MemoryStore>) -> Replica {
        Replica::new(bucket.clone(), "pl")
    }

    /// A fresh lock per call: these tests run no delete concurrently.
    fn no_lock(_: &ContentSha256) -> DocLock {
        Arc::new(tokio::sync::Mutex::new(()))
    }

    fn lock() -> DocLock {
        Arc::new(tokio::sync::Mutex::new(()))
    }

    /// Slice C acceptance: an empty volume gets back every document with its
    /// original (byte-identical), filename and upload time, every definition
    /// with its id, every assignment and review flag. A document stored
    /// before originals were kept comes back without one.
    #[tokio::test(flavor = "multi_thread")]
    async fn an_empty_volume_restores_documents_originals_and_metadata() {
        let bucket = Arc::new(MemoryStore::default());
        let r = replica(&bucket);
        let src = local().await;
        let a = add(&src, b"original A", "a.png", 100, true).await;
        let b = add(&src, b"legacy B", "b.png", 200, false).await;
        let meta = src.store.meta();
        let tag = meta
            .create_definition(MetaKind::Tag, "Strom", 1)
            .await
            .expect("tag");
        meta.assign(&a, MetaKind::Tag, tag.definition_id, Source::Manual, 2)
            .await
            .expect("assign");
        meta.mark_reviewed(&b, 3).await.expect("review");

        let report = r
            .replicate(&src.store, &src.blobs, &no_lock)
            .await
            .expect("replicate");
        assert_eq!(
            report,
            ReplicateReport {
                uploaded: 2,
                failed: 0,
                deleted: 0
            }
        );
        assert_eq!(r.backlog(&src.store, &src.blobs).await.expect("backlog"), 0);
        assert!(bucket.keys().contains(&r.original_key(&a)));
        assert!(!bucket.keys().contains(&r.original_key(&b)));

        let dst = local().await;
        assert!(needs_restore(&dst.store, dst.blobs.root())
            .await
            .expect("check"));
        let report = restore(&r, &dst.store, &dst.blobs).await.expect("restore");
        assert_eq!(report.restored, 2);
        assert_eq!(report.skipped, 0);
        assert_eq!(report.without_original, 0);
        assert!(report.metadata);
        assert!(!dst.blobs.root().join(RESTORE_MARKER).exists());
        assert!(!needs_restore(&dst.store, dst.blobs.root())
            .await
            .expect("check"));

        for (hash, name, at) in [(&a, "a.png", 100), (&b, "b.png", 200)] {
            let row = dst
                .store
                .get(hash)
                .await
                .expect("get")
                .expect("restored row");
            assert_eq!(row.filename.as_deref(), Some(name));
            assert_eq!(row.ingested_at_unix_ms, at);
            assert_eq!(row.mean_confidence, 88);
            assert_eq!(row.spo_json.as_deref(), Some("[]"));
            assert_eq!(row.text().ok().as_deref(), Some(name));
        }
        let key_a = ContentSha256::from_hex(&a).expect("hex");
        assert_eq!(
            dst.blobs.get(&key_a).expect("get"),
            Some(b"original A".to_vec())
        );
        let key_b = ContentSha256::from_hex(&b).expect("hex");
        assert_eq!(dst.blobs.get(&key_b).expect("get"), None);
        assert_eq!(
            dst.store.meta().export().await.expect("export"),
            src.store.meta().export().await.expect("export")
        );
    }

    /// An S3 copy that cannot be reached stops the restore and keeps the
    /// marker, so the start fails and the next one tries again.
    #[tokio::test(flavor = "multi_thread")]
    async fn restore_fails_while_s3_is_unreachable_and_keeps_its_marker() {
        let bucket = Arc::new(MemoryStore::default());
        bucket.down.store(true, Ordering::SeqCst);
        let dst = local().await;
        let r = replica(&bucket);
        assert!(matches!(
            restore(&r, &dst.store, &dst.blobs).await,
            Err(ReplicaError::Object(_))
        ));
        assert!(dst.blobs.root().join(RESTORE_MARKER).exists());
        assert_eq!(dst.store.count().await.expect("count"), 0);
    }

    /// An empty, reachable bucket is a new archive: the restore finds nothing
    /// and removes its marker.
    #[tokio::test(flavor = "multi_thread")]
    async fn an_empty_bucket_is_a_new_archive() {
        let bucket = Arc::new(MemoryStore::default());
        let dst = local().await;
        let report = restore(&replica(&bucket), &dst.store, &dst.blobs)
            .await
            .expect("restore");
        assert_eq!(report, RestoreReport::default());
        assert!(!dst.blobs.root().join(RESTORE_MARKER).exists());
    }

    /// A restore interrupted after some documents resumes: the marker makes a
    /// non-empty archive restore again, and documents already local are
    /// skipped rather than rewritten.
    #[tokio::test(flavor = "multi_thread")]
    async fn an_interrupted_restore_resumes() {
        let bucket = Arc::new(MemoryStore::default());
        let r = replica(&bucket);
        let src = local().await;
        let a = add(&src, b"doc A", "a.png", 1, true).await;
        add(&src, b"doc B", "b.png", 2, true).await;
        r.replicate(&src.store, &src.blobs, &no_lock)
            .await
            .expect("replicate");

        let dst = local().await;
        // As if the first attempt restored A and stopped.
        add(&dst, b"doc A", "a.png", 1, true).await;
        std::fs::write(dst.blobs.root().join(RESTORE_MARKER), MARKER_FIRST).expect("marker");
        assert!(needs_restore(&dst.store, dst.blobs.root())
            .await
            .expect("check"));

        let report = restore(&r, &dst.store, &dst.blobs).await.expect("resume");
        assert_eq!(report.already_local, 1);
        assert_eq!(report.restored, 1);
        assert_eq!(dst.store.count().await.expect("count"), 2);
        assert!(dst.store.get(&a).await.expect("get").is_some());
        assert!(!needs_restore(&dst.store, dst.blobs.root())
            .await
            .expect("check"));
    }

    /// An original whose bytes no longer match its key is not restored; the
    /// document comes back without it. A record that is not a record is
    /// skipped.
    #[tokio::test(flavor = "multi_thread")]
    async fn damaged_objects_are_skipped_not_trusted() {
        let bucket = Arc::new(MemoryStore::default());
        let r = replica(&bucket);
        let src = local().await;
        let a = add(&src, b"doc A", "a.png", 1, true).await;
        let b = add(&src, b"doc B", "b.png", 2, true).await;
        src.store.meta().mark_reviewed(&b, 3).await.expect("review");
        r.replicate(&src.store, &src.blobs, &no_lock)
            .await
            .expect("replicate");
        bucket
            .objects
            .lock()
            .expect("lock")
            .insert(r.original_key(&a), b"tampered".to_vec());
        bucket
            .objects
            .lock()
            .expect("lock")
            .insert(r.record_key(&b), b"not json".to_vec());

        let dst = local().await;
        let report = restore(&r, &dst.store, &dst.blobs).await.expect("restore");
        assert_eq!(report.restored, 1);
        assert_eq!(report.without_original, 1);
        assert_eq!(report.skipped, 1);
        assert!(dst.store.get(&a).await.expect("get").is_some());
        let key_a = ContentSha256::from_hex(&a).expect("hex");
        assert_eq!(dst.blobs.get(&key_a).expect("get"), None);
        assert!(dst.store.get(&b).await.expect("get").is_none());
        // The snapshot in S3 is held, so it keeps B's review even after the
        // local metadata loses it (start-up reconciliation drops rows of
        // missing documents) and the next replication pass runs.
        let before = bucket.get(&r.snapshot_key()).expect("snapshot");
        assert!(dst.blobs.root().join(SNAPSHOT_HOLD).exists());
        let live: HashSet<String> = dst
            .store
            .hashes()
            .await
            .expect("hashes")
            .into_iter()
            .collect();
        dst.store.meta().reconcile(&live).await.expect("reconcile");
        assert!(r.replicate(&dst.store, &dst.blobs, &no_lock).await.is_err());
        let after = bucket.get(&r.snapshot_key()).expect("snapshot");
        assert_eq!(after, before);
        let held = SnapshotFile::to_snapshot(&serde_json::from_slice(&after).expect("json"))
            .expect("snapshot");
        assert!(held.reviews.iter().any(|v| v.content_sha256_hex == b));
        // A complete restore leaves no hold.
        let clean = local().await;
        bucket
            .objects
            .lock()
            .expect("lock")
            .remove(&r.record_key(&b));
        restore(&r, &clean.store, &clean.blobs)
            .await
            .expect("restore");
        assert!(!clean.blobs.root().join(SNAPSHOT_HOLD).exists());
    }

    /// A restore in which every record is damaged leaves the archive empty
    /// and imports no assignment or review rows for the skipped documents, so
    /// a later restore from a newer snapshot cannot merge with stale rows.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_restore_that_skips_every_record_imports_no_rows_for_them() {
        let bucket = Arc::new(MemoryStore::default());
        let r = replica(&bucket);
        let src = local().await;
        let a = add(&src, b"only doc", "a.png", 1, true).await;
        let meta = src.store.meta();
        let tag = meta
            .create_definition(MetaKind::Tag, "Alt", 1)
            .await
            .expect("tag");
        meta.assign(&a, MetaKind::Tag, tag.definition_id, Source::Manual, 2)
            .await
            .expect("assign");
        meta.mark_reviewed(&a, 3).await.expect("review");
        r.replicate(&src.store, &src.blobs, &no_lock)
            .await
            .expect("replicate");
        bucket
            .objects
            .lock()
            .expect("lock")
            .insert(r.record_key(&a), b"not json".to_vec());

        let dst = local().await;
        let report = restore(&r, &dst.store, &dst.blobs).await.expect("restore");
        assert_eq!((report.restored, report.skipped), (0, 1));
        let snap = dst.store.meta().export().await.expect("export");
        assert!(snap.assignments.is_empty(), "{:?}", snap.assignments);
        assert!(snap.reviews.is_empty(), "{:?}", snap.reviews);
        // The definitions come back with their ids; the hold keeps S3 intact.
        assert!(snap
            .definitions
            .iter()
            .any(|d| d.definition_id == tag.definition_id));
        assert!(dst.blobs.root().join(SNAPSHOT_HOLD).exists());
    }

    /// A copy whose document was deleted and uploaded again (same bytes, new
    /// name and time) while its PUTs ran does not leave the old record: it
    /// copies the new row over it.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_delayed_copy_does_not_leave_a_stale_record_after_re_upload() {
        let bucket = Arc::new(MemoryStore::default());
        let r = replica(&bucket);
        let src = local().await;
        let bytes: &[u8] = b"same bytes";
        let a = add(&src, bytes, "old.png", 1, true).await;
        bucket.put_delay_ms.store(200, Ordering::SeqCst);
        let l = lock();
        let copy = r.upload_document(&src.store, &src.blobs, &a, l.clone());
        let reupload = async {
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            let held = l.clone().lock_owned().await;
            src.store.delete(&a).await.expect("delete");
            add(&src, bytes, "new.png", 2, true).await;
            drop(held);
        };
        let (copied, ()) = tokio::join!(copy, reupload);
        assert!(copied.expect("copy"));
        let rec: DocumentRecord =
            serde_json::from_slice(&bucket.get(&r.record_key(&a)).expect("record")).expect("json");
        assert_eq!(rec.filename.as_deref(), Some("new.png"));
        assert_eq!(rec.ingested_at_unix_ms, 2);
    }

    /// A document read again after its copy (same name and time) gets
    /// a new record: while the copy runs, and by the replicator after a failure.
    /// Disable: leave the confidence out of the comparison, or drop the `COPY_INTENTS` check in
    /// `pending`.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_new_reading_replaces_the_s3_record() {
        let bucket = Arc::new(MemoryStore::default());
        let r = replica(&bucket);
        let src = local().await;
        let a = add(&src, b"read twice", "a.png", 1, true).await;
        let reread = |confidence: u32| {
            let (src, a) = (&src, &a);
            async move {
                let row = src.store.get(a).await.expect("get").expect("row");
                // Only the confidence differs: the least a new reading changes.
                let ir = row.doc_ir().expect("ir");
                Replica::record_copy_intent(&src.blobs, a).expect("intent");
                let key = ContentSha256::from_hex(a).expect("hash");
                src.store
                    .put(&key, Some("a.png"), confidence, false, &ir, 1, Some("[]"))
                    .await
                    .expect("put");
            }
        };
        let copied = || {
            let body = bucket.get(&r.record_key(&a)).expect("record");
            let rec: DocumentRecord = serde_json::from_slice(&body).expect("json");
            rec.mean_confidence
        };
        bucket.put_delay_ms.store(200, Ordering::SeqCst);
        let l = lock();
        let copy = r.upload_document(&src.store, &src.blobs, &a, l.clone());
        let during = async {
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            let _held = l.clone().lock_owned().await;
            reread(71).await;
        };
        let (done, ()) = tokio::join!(copy, during);
        assert!(done.expect("copy"));
        assert_eq!(copied(), 71);
        assert_eq!(r.backlog(&src.store, &src.blobs).await.expect("backlog"), 0);

        bucket.put_delay_ms.store(0, Ordering::SeqCst);
        reread(72).await;
        assert_eq!(copied(), 71, "not copied yet");
        r.replicate(&src.store, &src.blobs, &no_lock)
            .await
            .expect("replicate");
        assert_eq!(copied(), 72);
        assert_eq!(r.backlog(&src.store, &src.blobs).await.expect("backlog"), 0);
    }

    /// A pending S3 delete survives a failure (and so a restart: it is a file)
    /// and is carried out by the next replication pass.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_failed_s3_delete_is_retried_by_the_replicator() {
        let bucket = Arc::new(MemoryStore::default());
        let r = replica(&bucket);
        let src = local().await;
        let a = add(&src, b"to delete", "a.png", 1, true).await;
        r.replicate(&src.store, &src.blobs, &no_lock)
            .await
            .expect("replicate");
        src.store.delete(&a).await.expect("local delete");
        Replica::record_delete_intent(&src.blobs, &a).expect("intent");
        bucket.deletes_fail.store(true, Ordering::SeqCst);
        assert!(r
            .apply_delete_intent(&src.store, &src.blobs, &a, lock())
            .await
            .is_err());
        let intent = src.blobs.root().join(DELETE_INTENTS).join(&a);
        assert!(intent.exists(), "a failed delete keeps its intent");
        assert_eq!(r.backlog(&src.store, &src.blobs).await.expect("backlog"), 1);

        bucket.deletes_fail.store(false, Ordering::SeqCst);
        let report = r
            .replicate(&src.store, &src.blobs, &no_lock)
            .await
            .expect("replicate");
        assert_eq!(report.deleted, 1);
        assert!(!bucket.keys().contains(&r.record_key(&a)));
        assert!(!bucket.keys().contains(&r.original_key(&a)));
        assert!(!intent.exists());
    }

    /// A pending delete for a document that was uploaded again is dropped
    /// without touching S3.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_pending_delete_of_a_re_uploaded_document_is_dropped() {
        let bucket = Arc::new(MemoryStore::default());
        let r = replica(&bucket);
        let src = local().await;
        let a = add(&src, b"back again", "a.png", 1, true).await;
        r.replicate(&src.store, &src.blobs, &no_lock)
            .await
            .expect("replicate");
        Replica::record_delete_intent(&src.blobs, &a).expect("intent");
        let report = r
            .replicate(&src.store, &src.blobs, &no_lock)
            .await
            .expect("replicate");
        assert_eq!(report.deleted, 0);
        assert!(bucket.keys().contains(&r.record_key(&a)));
        assert!(!src.blobs.root().join(DELETE_INTENTS).join(&a).exists());
    }

    /// The documents a degraded restore skipped come back once their records
    /// are repaired: the next start retries them, imports only their
    /// assignments and reviews (leaving metadata changed locally since
    /// alone), removes the hold, and the next snapshot carries everything.
    #[tokio::test(flavor = "multi_thread")]
    async fn held_documents_come_back_with_their_metadata_after_repair() {
        let bucket = Arc::new(MemoryStore::default());
        let r = replica(&bucket);
        let src = local().await;
        let a = add(&src, b"fine", "a.png", 1, true).await;
        let b = add(&src, b"damaged then repaired", "b.png", 2, true).await;
        let meta = src.store.meta();
        let tag = meta
            .create_definition(MetaKind::Tag, "Wichtig", 1)
            .await
            .expect("tag");
        meta.assign(&b, MetaKind::Tag, tag.definition_id, Source::Manual, 2)
            .await
            .expect("assign");
        meta.mark_reviewed(&b, 3).await.expect("review b");
        let view = meta
            .add_saved_view(None, "Inbox", "q=inbox", 4)
            .await
            .expect("view");
        r.replicate(&src.store, &src.blobs, &no_lock)
            .await
            .expect("replicate");
        let good_record = bucket.get(&r.record_key(&b)).expect("record");
        bucket
            .objects
            .lock()
            .expect("lock")
            .insert(r.record_key(&b), b"not json".to_vec());

        // Degraded restore: a only, hold written.
        let dst = local().await;
        restore(&r, &dst.store, &dst.blobs).await.expect("restore");
        assert!(has_snapshot_hold(dst.blobs.root()));
        let live: HashSet<String> = dst
            .store
            .hashes()
            .await
            .expect("hashes")
            .into_iter()
            .collect();
        dst.store.meta().reconcile(&live).await.expect("reconcile");
        // A local change made while held must survive the retry.
        dst.store
            .meta()
            .mark_reviewed(&a, 9)
            .await
            .expect("review a locally");
        // The first restore brought the saved view back; deleting it while
        // held must survive the retry too.
        assert_eq!(
            dst.store
                .meta()
                .saved_views_for(None)
                .await
                .expect("views")
                .len(),
            1
        );
        assert!(dst
            .store
            .meta()
            .delete_saved_view(None, view.view_id)
            .await
            .expect("delete view"));

        // Repair, then the retry a start performs.
        bucket
            .objects
            .lock()
            .expect("lock")
            .insert(r.record_key(&b), good_record);
        let report = retry_held(&r, &dst.store, &dst.blobs).await.expect("retry");
        assert_eq!((report.restored, report.skipped), (1, 0));
        assert!(!has_snapshot_hold(dst.blobs.root()));
        let snap = dst.store.meta().export().await.expect("export");
        assert!(snap.reviews.iter().any(|v| v.content_sha256_hex == b));
        assert!(snap
            .assignments
            .iter()
            .any(|x| x.content_sha256_hex == b && x.definition_id == tag.definition_id));
        assert!(snap
            .reviews
            .iter()
            .any(|v| v.content_sha256_hex == a && v.reviewed_at_unix_ms == 9));
        assert!(
            snap.saved_views.is_empty(),
            "a deleted saved view came back"
        );

        // The hold is gone, so the next pass uploads a snapshot with all of it.
        r.replicate(&dst.store, &dst.blobs, &no_lock)
            .await
            .expect("replicate");
        let up = SnapshotFile::to_snapshot(
            &serde_json::from_slice(&bucket.get(&r.snapshot_key()).expect("snapshot"))
                .expect("json"),
        )
        .expect("snapshot");
        assert!(up.reviews.iter().any(|v| v.content_sha256_hex == b));
        assert!(up.assignments.iter().any(|x| x.content_sha256_hex == b));
    }

    /// A held document uploaded again before the retry is already local, so
    /// the retry does not restore it and does not import its held metadata:
    /// what was set on the new upload stays. The hold is still cleared.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_held_document_uploaded_again_keeps_its_local_metadata() {
        let bucket = Arc::new(MemoryStore::default());
        let r = replica(&bucket);
        let src = local().await;
        add(&src, b"fine", "a.png", 1, true).await;
        let b = add(&src, b"damaged", "b.png", 2, true).await;
        src.store
            .meta()
            .mark_reviewed(&b, 3)
            .await
            .expect("review b");
        let held_note = src
            .store
            .meta()
            .add_note(&b, "held", None, 2)
            .await
            .expect("held note");
        r.replicate(&src.store, &src.blobs, &no_lock)
            .await
            .expect("replicate");
        bucket
            .objects
            .lock()
            .expect("lock")
            .insert(r.record_key(&b), b"not json".to_vec());

        let dst = local().await;
        restore(&r, &dst.store, &dst.blobs).await.expect("restore");
        assert!(has_snapshot_hold(dst.blobs.root()));
        // The user uploads b again, reviews it and adds a note before the next
        // start. The note gets the same id as the held one (both created at 2).
        add(&dst, b"damaged", "b.png", 7, true).await;
        dst.store
            .meta()
            .mark_reviewed(&b, 9)
            .await
            .expect("review b locally");
        let local_note = dst
            .store
            .meta()
            .add_note(&b, "local", None, 2)
            .await
            .expect("local note");

        let report = retry_held(&r, &dst.store, &dst.blobs).await.expect("retry");
        assert_eq!((report.restored, report.skipped), (0, 0));
        assert!(!has_snapshot_hold(dst.blobs.root()));
        assert!(!dst.blobs.root().join(RETRY_RESTORED).exists());
        let snap = dst.store.meta().export().await.expect("export");
        assert!(
            snap.reviews
                .iter()
                .any(|v| v.content_sha256_hex == b && v.reviewed_at_unix_ms == 9),
            "the held review overwrote the local one: {:?}",
            snap.reviews
        );
        assert_eq!(
            local_note.note_id, held_note.note_id,
            "the fixture must collide"
        );
        let notes = dst.store.meta().notes_for(&b).await.expect("notes");
        assert_eq!(
            notes.iter().map(|n| n.text.as_str()).collect::<Vec<_>>(),
            vec!["local"],
            "the held note replaced or joined the local one"
        );
    }

    /// A slow S3 does not hold the document's lock: an upload or delete of the
    /// same document proceeds while the copy's PUT is running. A delete that
    /// lands meanwhile wins: the copy removes what it wrote.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_slow_copy_does_not_hold_the_lock_and_a_delete_meanwhile_wins() {
        let bucket = Arc::new(MemoryStore::default());
        let r = replica(&bucket);
        let src = local().await;
        let a = add(&src, b"slow copy", "a.png", 1, true).await;
        bucket.put_delay_ms.store(300, Ordering::SeqCst);
        let l = lock();
        let copy = r.upload_document(&src.store, &src.blobs, &a, l.clone());
        let delete = async {
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            let held = l.clone().try_lock_owned().expect("free during the S3 PUT");
            src.store.delete(&a).await.expect("delete");
            drop(held);
        };
        let (copied, ()) = tokio::join!(copy, delete);
        assert!(!copied.expect("copy"));
        assert!(!bucket.keys().contains(&r.record_key(&a)));
        assert!(!bucket.keys().contains(&r.original_key(&a)));
    }

    /// The original goes up before its record, and a delete removes the
    /// record before the original.
    #[tokio::test(flavor = "multi_thread")]
    async fn originals_precede_records_and_records_go_first_on_delete() {
        let bucket = Arc::new(MemoryStore::default());
        let r = replica(&bucket);
        let src = local().await;
        let a = add(&src, b"ordered", "a.png", 1, true).await;
        r.upload_document(&src.store, &src.blobs, &a, lock())
            .await
            .expect("upload");
        r.delete_document(&a).await.expect("delete");
        assert_eq!(
            *bucket.log.lock().expect("lock"),
            vec![
                format!("put {}", r.original_key(&a)),
                format!("put {}", r.record_key(&a)),
                format!("delete {}", r.record_key(&a)),
                format!("delete {}", r.original_key(&a)),
            ]
        );
    }

    /// The replicator only adds: a record whose document is not local (a
    /// failed S3 delete, or a damaged local archive) stays in S3.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_replicator_never_deletes_from_s3() {
        let bucket = Arc::new(MemoryStore::default());
        let r = replica(&bucket);
        let src = local().await;
        let a = add(&src, b"kept in s3", "a.png", 1, true).await;
        r.replicate(&src.store, &src.blobs, &no_lock)
            .await
            .expect("replicate");

        let other = local().await;
        add(&other, b"another", "b.png", 2, true).await;
        let report = r
            .replicate(&other.store, &other.blobs, &no_lock)
            .await
            .expect("replicate");
        assert_eq!(report.uploaded, 1);
        assert_eq!(bucket.deletes.load(Ordering::SeqCst), 0);
        assert!(bucket.keys().contains(&r.record_key(&a)));
        assert!(bucket.keys().contains(&r.original_key(&a)));
    }

    /// A failed copy is reported in the backlog and copied by the next pass.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_copy_that_failed_is_made_by_the_next_pass() {
        let bucket = Arc::new(MemoryStore::default());
        let r = replica(&bucket);
        let src = local().await;
        let a = add(&src, b"late copy", "a.png", 1, true).await;
        bucket.down.store(true, Ordering::SeqCst);
        assert!(r
            .upload_document(&src.store, &src.blobs, &a, lock())
            .await
            .is_err());
        bucket.down.store(false, Ordering::SeqCst);
        assert_eq!(r.backlog(&src.store, &src.blobs).await.expect("backlog"), 1);
        r.replicate(&src.store, &src.blobs, &no_lock)
            .await
            .expect("replicate");
        assert_eq!(r.backlog(&src.store, &src.blobs).await.expect("backlog"), 0);
    }

    /// T-A3a: bytes before address. A copy whose PUT fails records no
    /// placement; a confirmed one records the S3 key it wrote; a document
    /// without an original gets none.
    /// Disable: record the placement before the PUT.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_placement_is_recorded_only_after_a_confirmed_put() {
        let bucket = Arc::new(MemoryStore::default());
        let r = replica(&bucket);
        let src = local().await;
        let a = add(&src, b"placed", "a.png", 1, true).await;
        bucket.down.store(true, Ordering::SeqCst);
        assert!(r
            .upload_document(&src.store, &src.blobs, &a, lock())
            .await
            .is_err());
        let meta = src.store.meta();
        assert!(
            meta.placements_of(&a).await.expect("read").is_empty(),
            "no row without the bytes"
        );
        bucket.down.store(false, Ordering::SeqCst);
        r.upload_document(&src.store, &src.blobs, &a, lock())
            .await
            .expect("copy");
        let placed = meta.placements_of(&a).await.expect("read");
        assert_eq!(placed.len(), 1);
        assert_eq!(
            (placed[0].tier.as_str(), placed[0].locator.as_str()),
            ("s3", r.original_key(&a).as_str())
        );
        assert!(
            bucket.keys().contains(&placed[0].locator),
            "the row names an object that exists"
        );

        let b = add(&src, b"no original", "b.png", 2, false).await;
        r.upload_document(&src.store, &src.blobs, &b, lock())
            .await
            .expect("copy");
        assert!(meta.placements_of(&b).await.expect("read").is_empty());
    }

    /// A restore that resumes imports the snapshot it pinned on its first
    /// attempt, not a newer one from S3, and removes the pin when done.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_resumed_restore_imports_the_pinned_snapshot() {
        let bucket = Arc::new(MemoryStore::default());
        let r = replica(&bucket);
        let src = local().await;
        let a = add(&src, b"pinned", "a.png", 1, true).await;
        src.store.meta().mark_reviewed(&a, 2).await.expect("review");
        r.replicate(&src.store, &src.blobs, &no_lock)
            .await
            .expect("replicate");
        let first = bucket.get(&r.snapshot_key()).expect("snapshot");

        src.store
            .meta()
            .mark_unreviewed(&a)
            .await
            .expect("unreview");
        r.upload_snapshot(&src.store, &src.blobs)
            .await
            .expect("snapshot");
        assert_ne!(bucket.get(&r.snapshot_key()).expect("snapshot"), first);

        let dst = local().await;
        std::fs::write(dst.blobs.root().join(RESTORE_MARKER), MARKER_FIRST).expect("marker");
        std::fs::write(dst.blobs.root().join(RESTORE_SNAPSHOT), &first).expect("pin");
        restore(&r, &dst.store, &dst.blobs).await.expect("restore");
        let snap = dst.store.meta().export().await.expect("export");
        assert!(snap.reviews.iter().any(|v| v.content_sha256_hex == a));
        assert!(!dst.blobs.root().join(RESTORE_SNAPSHOT).exists());
        assert!(!dst.blobs.root().join(RESTORE_MARKER).exists());
    }

    /// A pin left behind by a finished restore (marker already removed) is
    /// not reused: a new restore drops it and imports the current snapshot.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_leftover_pin_without_a_marker_is_not_reused() {
        let bucket = Arc::new(MemoryStore::default());
        let r = replica(&bucket);
        let src = local().await;
        let a = add(&src, b"stale pin", "a.png", 1, true).await;
        src.store.meta().mark_reviewed(&a, 2).await.expect("review");
        r.replicate(&src.store, &src.blobs, &no_lock)
            .await
            .expect("replicate");
        let old = bucket.get(&r.snapshot_key()).expect("snapshot");
        src.store
            .meta()
            .mark_unreviewed(&a)
            .await
            .expect("unreview");
        r.upload_snapshot(&src.store, &src.blobs)
            .await
            .expect("snapshot");

        let dst = local().await;
        std::fs::write(dst.blobs.root().join(RESTORE_SNAPSHOT), &old).expect("stale pin");
        restore(&r, &dst.store, &dst.blobs).await.expect("restore");
        let snap = dst.store.meta().export().await.expect("export");
        assert!(!snap.reviews.iter().any(|v| v.content_sha256_hex == a));
        assert!(!dst.blobs.root().join(RESTORE_SNAPSHOT).exists());
    }

    /// A rewrite of the record that fails after the original reached S3
    /// leaves `has_original: false` beside an original in S3. Restore still
    /// brings the original back.
    #[tokio::test(flavor = "multi_thread")]
    async fn restore_uses_an_original_whose_record_was_not_rewritten() {
        let bucket = Arc::new(MemoryStore::default());
        let r = replica(&bucket);
        let src = local().await;
        let bytes: &[u8] = b"original without rewritten record";
        let a = add(&src, bytes, "a.png", 1, false).await;
        r.replicate(&src.store, &src.blobs, &no_lock)
            .await
            .expect("replicate");
        let key = ContentSha256::of(bytes);
        bucket
            .put(&r.original_key(&a), bytes, "application/octet-stream")
            .expect("put");
        src.blobs.put(&key, bytes).expect("backfill");
        assert_eq!(r.backlog(&src.store, &src.blobs).await.expect("backlog"), 0);

        let dst = local().await;
        let report = restore(&r, &dst.store, &dst.blobs).await.expect("restore");
        assert_eq!(report.without_original, 0);
        assert_eq!(dst.blobs.get(&key).expect("get").as_deref(), Some(bytes));
    }

    /// Speicherplatz freigeben: once the local original is freed, copying the
    /// document again (its record is rewritten) keeps `has_original: true`,
    /// because the S3 copy of the original is still there; a restore then
    /// brings the original back.
    /// Disable: drop `s3_placed` from `has_original` in `upload_document`.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_freed_original_keeps_its_record_saying_it_has_one() {
        let bucket = Arc::new(MemoryStore::default());
        let r = replica(&bucket);
        let src = local().await;
        let bytes: &[u8] = b"original freed after its copy";
        let a = add(&src, bytes, "a.png", 1, true).await;
        r.replicate(&src.store, &src.blobs, &no_lock)
            .await
            .expect("replicate");
        let key = ContentSha256::of(bytes);
        src.blobs.delete(&key).expect("free the local copy");
        assert!(r
            .upload_document(&src.store, &src.blobs, &a, lock())
            .await
            .expect("copy again"));
        let record: DocumentRecord =
            serde_json::from_slice(&bucket.get(&r.record_key(&a)).expect("record")).expect("json");
        assert!(record.has_original, "the S3 original is still there");

        let dst = local().await;
        restore(&r, &dst.store, &dst.blobs).await.expect("restore");
        assert_eq!(dst.blobs.get(&key).expect("get").as_deref(), Some(bytes));
    }

    /// A copy waits for a delete holding the document's lock, and then finds
    /// the document gone and writes nothing.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_copy_after_a_delete_writes_nothing() {
        let bucket = Arc::new(MemoryStore::default());
        let r = replica(&bucket);
        let src = local().await;
        let a = add(&src, b"deleted while copying", "a.png", 1, true).await;
        let l = lock();
        let held = l.clone().lock_owned().await;
        let copy = r.upload_document(&src.store, &src.blobs, &a, l.clone());
        let delete = async {
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            src.store.delete(&a).await.expect("delete");
            drop(held);
        };
        let (copied, ()) = tokio::join!(copy, delete);
        // Had the copy not waited for the lock, it would have read the row
        // before the delete and written it to S3.
        assert!(!copied.expect("copy"));
        assert!(bucket.keys().is_empty());
    }

    /// A legacy document already copied without an original gets its original
    /// later (re-upload backfill). If the immediate copy of the backfill
    /// fails, the replicator still uploads the original and rewrites the
    /// record, and a restore then brings the original back.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_backfilled_original_is_copied_and_the_record_rewritten() {
        let bucket = Arc::new(MemoryStore::default());
        let r = replica(&bucket);
        let src = local().await;
        let bytes: &[u8] = b"legacy then backfilled";
        let a = add(&src, bytes, "a.png", 1, false).await;
        r.replicate(&src.store, &src.blobs, &no_lock)
            .await
            .expect("replicate");
        assert!(!bucket.keys().contains(&r.original_key(&a)));
        assert_eq!(r.backlog(&src.store, &src.blobs).await.expect("backlog"), 0);

        src.blobs
            .put(&ContentSha256::of(bytes), bytes)
            .expect("backfill");
        assert_eq!(r.backlog(&src.store, &src.blobs).await.expect("backlog"), 1);
        let report = r
            .replicate(&src.store, &src.blobs, &no_lock)
            .await
            .expect("replicate");
        assert_eq!(report.uploaded, 1);
        assert_eq!(r.backlog(&src.store, &src.blobs).await.expect("backlog"), 0);
        let log = bucket.log.lock().expect("log").clone();
        let orig = log
            .iter()
            .rposition(|l| l == &format!("put {}", r.original_key(&a)));
        let rec = log
            .iter()
            .rposition(|l| l == &format!("put {}", r.record_key(&a)));
        assert!(orig.expect("original put") < rec.expect("record put"));

        let dst = local().await;
        restore(&r, &dst.store, &dst.blobs).await.expect("restore");
        let key = ContentSha256::of(bytes);
        assert_eq!(dst.blobs.get(&key).expect("get").as_deref(), Some(bytes));
    }

    /// Details travel through the S3 snapshot JSON, and a snapshot written
    /// before details existed still loads, with none. Disable: drop `details`
    /// from `from_snapshot` or `to_snapshot`, or the `serde(default)`.
    #[test]
    fn details_survive_the_snapshot_json_and_old_snapshots_still_load() {
        let snapshot = MetaSnapshot {
            details: vec![DetailsRow {
                content_sha256_hex: "h1".into(),
                title: Some("Rechnung".into()),
                created_day: Some("2026-01-31".into()),
                asn: Some(7),
                updated_ms: 5,
            }],
            ..MetaSnapshot::default()
        };
        let json = serde_json::to_string(&SnapshotFile::from_snapshot(&snapshot, 1)).expect("json");
        let back: SnapshotFile = serde_json::from_str(&json).expect("parse");
        assert_eq!(
            back.to_snapshot().expect("snapshot").details,
            snapshot.details
        );

        let mut old: serde_json::Value = serde_json::from_str(&json).expect("value");
        old.as_object_mut().expect("object").remove("details");
        let old: SnapshotFile = serde_json::from_value(old).expect("old snapshot");
        assert!(old.to_snapshot().expect("snapshot").details.is_empty());
    }

    /// Placements round-trip through the snapshot JSON; a snapshot written
    /// before them loads with none.
    /// Disable: drop `placements` from `from_snapshot` or `to_snapshot`, or
    /// the `serde(default)`.
    #[test]
    fn placements_survive_the_snapshot_json() {
        let snapshot = MetaSnapshot {
            placements: vec![PlacementRow {
                content_sha256_hex: "h1".into(),
                tier: "s3".into(),
                locator: "p/originals/h1".into(),
                written_at_unix_ms: 9,
            }],
            ..MetaSnapshot::default()
        };
        let json = serde_json::to_string(&SnapshotFile::from_snapshot(&snapshot, 1)).expect("json");
        let back: SnapshotFile = serde_json::from_str(&json).expect("parse");
        assert_eq!(
            back.to_snapshot().expect("snapshot").placements,
            snapshot.placements
        );
        let mut old: serde_json::Value = serde_json::from_str(&json).expect("value");
        old.as_object_mut().expect("object").remove("placements");
        let old: SnapshotFile = serde_json::from_value(old).expect("old snapshot");
        assert!(old.to_snapshot().expect("snapshot").placements.is_empty());
    }

    /// Deletion decisions round-trip through the snapshot JSON; a snapshot
    /// written before them loads with none.
    /// Disable: drop `deletion_decisions` from `from_snapshot` or
    /// `to_snapshot`, or the `serde(default)`.
    #[test]
    fn deletion_decisions_survive_the_snapshot_json() {
        let snapshot = MetaSnapshot {
            deletion_decisions: vec![DeletionDecisionRow {
                content_sha256_hex: "h1".into(),
                kind: "early_deletion".into(),
                collection: "contract".into(),
                customer: Some("K01".into()),
                filename: Some("c.pdf".into()),
                actor: "oidc:sm".into(),
                roles: "o1:sm.k01".into(),
                reason: "ended".into(),
                decided_at_unix_ms: 9,
            }],
            ..MetaSnapshot::default()
        };
        let json = serde_json::to_string(&SnapshotFile::from_snapshot(&snapshot, 1)).expect("json");
        let back: SnapshotFile = serde_json::from_str(&json).expect("parse");
        assert_eq!(
            back.to_snapshot().expect("snapshot").deletion_decisions,
            snapshot.deletion_decisions
        );
        let mut old: serde_json::Value = serde_json::from_str(&json).expect("value");
        old.as_object_mut()
            .expect("object")
            .remove("deletion_decisions");
        let old: SnapshotFile = serde_json::from_value(old).expect("old snapshot");
        assert!(old
            .to_snapshot()
            .expect("snapshot")
            .deletion_decisions
            .is_empty());
    }

    /// Cold choices round-trip through the snapshot JSON; a snapshot written
    /// before them loads with none, and an unknown tier is skipped.
    /// Disable: drop `cold_choices` from `from_snapshot` or `to_snapshot`, or
    /// the `serde(default)`.
    #[test]
    fn cold_choices_survive_the_snapshot_json() {
        let snapshot = MetaSnapshot {
            cold_choices: vec![ColdChoiceRow {
                collection: Collection::Contract,
                tier: Tier::SharePoint,
                chosen_by: "alice".into(),
                chosen_at_unix_ms: 9,
            }],
            ..MetaSnapshot::default()
        };
        let json = serde_json::to_string(&SnapshotFile::from_snapshot(&snapshot, 1)).expect("json");
        let back: SnapshotFile = serde_json::from_str(&json).expect("parse");
        assert_eq!(
            back.to_snapshot().expect("snapshot").cold_choices,
            snapshot.cold_choices
        );
        let mut newer: serde_json::Value = serde_json::from_str(&json).expect("value");
        newer["cold_choices"][0]["tier"] = "glacier".into();
        let newer: SnapshotFile = serde_json::from_value(newer).expect("newer snapshot");
        assert!(newer
            .to_snapshot()
            .expect("snapshot")
            .cold_choices
            .is_empty());
        let mut old: serde_json::Value = serde_json::from_str(&json).expect("value");
        old.as_object_mut().expect("object").remove("cold_choices");
        let old: SnapshotFile = serde_json::from_value(old).expect("old snapshot");
        assert!(old.to_snapshot().expect("snapshot").cold_choices.is_empty());
    }

    /// Wiki places round-trip through the snapshot JSON; a snapshot written
    /// before them loads with none.
    /// Disable: drop `wiki_places` from `from_snapshot` or `to_snapshot`, or
    /// the `serde(default)`.
    #[test]
    fn wiki_places_survive_the_snapshot_json() {
        let snapshot = MetaSnapshot {
            wiki_places: vec![WikiPlaceRow {
                content_sha256_hex: "h1".into(),
                path: "Handbuch/Onboarding".into(),
                placed_at_unix_ms: 7,
            }],
            ..MetaSnapshot::default()
        };
        let json = serde_json::to_string(&SnapshotFile::from_snapshot(&snapshot, 1)).expect("json");
        let back: SnapshotFile = serde_json::from_str(&json).expect("parse");
        assert_eq!(
            back.to_snapshot().expect("snapshot").wiki_places,
            snapshot.wiki_places
        );
        let mut old: serde_json::Value = serde_json::from_str(&json).expect("value");
        old.as_object_mut().expect("object").remove("wiki_places");
        let old: SnapshotFile = serde_json::from_value(old).expect("old snapshot");
        assert!(old.to_snapshot().expect("snapshot").wiki_places.is_empty());
    }

    /// Collections travel through the S3 snapshot JSON; a snapshot written
    /// before collections existed loads with none (every document in the
    /// archive collection); an unknown spelling fails the restore instead of
    /// landing in the archive. Disable: drop `collections` from
    /// `from_snapshot` or `to_snapshot`, the `serde(default)`, or map an
    /// unknown spelling to `Collection::Archive`.
    #[test]
    fn collections_survive_the_snapshot_json_and_unknown_ones_fail_closed() {
        let snapshot = MetaSnapshot {
            collections: vec![
                CollectionRow {
                    content_sha256_hex: "h1".into(),
                    collection: Collection::Contract,
                    supersedes: None,
                },
                CollectionRow {
                    content_sha256_hex: "h2".into(),
                    collection: Collection::Wiki,
                    supersedes: Some("h1".into()),
                },
            ],
            ..MetaSnapshot::default()
        };
        let json = serde_json::to_string(&SnapshotFile::from_snapshot(&snapshot, 1)).expect("json");
        let back: SnapshotFile = serde_json::from_str(&json).expect("parse");
        assert_eq!(
            back.to_snapshot().expect("snapshot").collections,
            snapshot.collections
        );

        let mut old: serde_json::Value = serde_json::from_str(&json).expect("value");
        old.as_object_mut().expect("object").remove("collections");
        let old: SnapshotFile = serde_json::from_value(old).expect("old snapshot");
        assert!(old.to_snapshot().expect("snapshot").collections.is_empty());

        let unknown = json.replace("\"contract\"", "\"secret-area\"");
        assert_ne!(unknown, json, "the replacement must apply");
        let unknown: SnapshotFile = serde_json::from_str(&unknown).expect("parse");
        assert!(unknown.to_snapshot().is_err());
    }

    /// Notes travel through the S3 snapshot JSON, and a snapshot written
    /// before notes existed still loads, with none. Disable: drop `notes` from
    /// `from_snapshot` or `to_snapshot`, or the `serde(default)`.
    #[test]
    fn notes_survive_the_snapshot_json_and_old_snapshots_still_load() {
        let snapshot = MetaSnapshot {
            notes: vec![
                NoteRow {
                    note_id: 3,
                    content_sha256_hex: "h1".into(),
                    text: "Rückruf vereinbart".into(),
                    author: Some("anna".into()),
                    created_ms: 9,
                },
                NoteRow {
                    note_id: 4,
                    content_sha256_hex: "h1".into(),
                    text: "ohne Autor".into(),
                    author: None,
                    created_ms: 10,
                },
            ],
            ..MetaSnapshot::default()
        };
        let json = serde_json::to_string(&SnapshotFile::from_snapshot(&snapshot, 1)).expect("json");
        let back: SnapshotFile = serde_json::from_str(&json).expect("parse");
        assert_eq!(back.to_snapshot().expect("snapshot").notes, snapshot.notes);

        let mut old: serde_json::Value = serde_json::from_str(&json).expect("value");
        old.as_object_mut().expect("object").remove("notes");
        let old: SnapshotFile = serde_json::from_value(old).expect("old snapshot");
        assert!(old.to_snapshot().expect("snapshot").notes.is_empty());
    }

    /// History travels through the S3 snapshot JSON with its action and actor,
    /// a snapshot written before history existed still loads with none, and
    /// an unknown action is refused rather than dropped. Disable: drop
    /// `history` from `from_snapshot` or `to_snapshot`, or the `serde(default)`.
    #[test]
    fn history_survives_the_snapshot_json_and_old_snapshots_still_load() {
        let snapshot = MetaSnapshot {
            history: vec![
                HistoryRow {
                    entry_id: 7,
                    content_sha256_hex: "h1".into(),
                    at_ms: 9,
                    actor: Some("anna".into()),
                    action: HistoryAction::Assigned,
                    detail: "tag: Strom".into(),
                },
                HistoryRow {
                    entry_id: 8,
                    content_sha256_hex: "h1".into(),
                    at_ms: 10,
                    actor: None,
                    action: HistoryAction::Trashed,
                    detail: String::new(),
                },
            ],
            ..MetaSnapshot::default()
        };
        let json = serde_json::to_string(&SnapshotFile::from_snapshot(&snapshot, 1)).expect("json");
        let back: SnapshotFile = serde_json::from_str(&json).expect("parse");
        assert_eq!(
            back.to_snapshot().expect("snapshot").history,
            snapshot.history
        );

        let mut old: serde_json::Value = serde_json::from_str(&json).expect("value");
        old.as_object_mut().expect("object").remove("history");
        let old: SnapshotFile = serde_json::from_value(old).expect("old snapshot");
        assert_eq!(old.to_snapshot().expect("snapshot").history, Vec::new());

        let bad = json.replace("\"assigned\"", "\"teleported\"");
        assert_ne!(bad, json, "the action string is in the JSON");
        let bad: SnapshotFile = serde_json::from_str(&bad).expect("parse");
        assert!(bad.to_snapshot().is_err());
    }

    /// Saved views travel through the S3 snapshot JSON with their owner (a
    /// view without one keeps `None`), and a snapshot written before saved
    /// views existed still loads, with none. Disable: drop `saved_views` from
    /// `from_snapshot` or `to_snapshot`, or the `serde(default)`.
    #[test]
    fn saved_views_survive_the_snapshot_json_and_old_snapshots_still_load() {
        let snapshot = MetaSnapshot {
            saved_views: vec![
                SavedViewRow {
                    view_id: 3,
                    owner: Some("anna".into()),
                    name: "Offene Rechnungen".into(),
                    query: "tag=2&q=rechnung".into(),
                    created_ms: 9,
                    on_dashboard: true,
                    in_sidebar: false,
                },
                SavedViewRow {
                    view_id: 4,
                    owner: None,
                    name: "Alle".into(),
                    query: String::new(),
                    created_ms: 10,
                    on_dashboard: false,
                    in_sidebar: true,
                },
            ],
            ..MetaSnapshot::default()
        };
        let json = serde_json::to_string(&SnapshotFile::from_snapshot(&snapshot, 1)).expect("json");
        let back: SnapshotFile = serde_json::from_str(&json).expect("parse");
        assert_eq!(
            back.to_snapshot().expect("snapshot").saved_views,
            snapshot.saved_views
        );

        let mut old: serde_json::Value = serde_json::from_str(&json).expect("value");
        old.as_object_mut().expect("object").remove("saved_views");
        let old: SnapshotFile = serde_json::from_value(old).expect("old snapshot");
        assert!(old.to_snapshot().expect("snapshot").saved_views.is_empty());
    }

    /// The trash travels through the S3 snapshot JSON, and a snapshot written
    /// before the trash existed still loads, with none. Disable: drop `trash`
    /// from `from_snapshot` or `to_snapshot`, or the `serde(default)`.
    #[test]
    fn trash_survives_the_snapshot_json_and_old_snapshots_still_load() {
        let snapshot = MetaSnapshot {
            trash: vec![
                TrashRow {
                    content_sha256_hex: "a".repeat(64),
                    trashed_ms: 5,
                    trashed_by: Some("anna".into()),
                },
                TrashRow {
                    content_sha256_hex: "b".repeat(64),
                    trashed_ms: 6,
                    trashed_by: None,
                },
            ],
            ..MetaSnapshot::default()
        };
        let json = serde_json::to_string(&SnapshotFile::from_snapshot(&snapshot, 1)).expect("json");
        let back: SnapshotFile = serde_json::from_str(&json).expect("parse");
        assert_eq!(back.to_snapshot().expect("snapshot").trash, snapshot.trash);

        let mut old: serde_json::Value = serde_json::from_str(&json).expect("value");
        old.as_object_mut().expect("object").remove("trash");
        let old: SnapshotFile = serde_json::from_value(old).expect("old snapshot");
        assert!(old.to_snapshot().expect("snapshot").trash.is_empty());
    }

    /// Workflows travel through the S3 snapshot JSON, and a snapshot written
    /// before workflows existed still loads, with none. Disable: drop
    /// `workflows` from `from_snapshot` or `to_snapshot`, or the
    /// `serde(default)`.
    #[test]
    fn workflows_survive_the_snapshot_json_and_old_snapshots_still_load() {
        let snapshot = MetaSnapshot {
            workflows: vec![WorkflowRow {
                workflow_id: 3,
                name: "Invoices".into(),
                enabled: true,
                sort_order: 2,
                filename_filter: Some("*.pdf".into()),
                match_algorithm: 1,
                match_pattern: "rechnung".into(),
                match_insensitive: true,
                actions: vec![
                    WorkflowAction::Assign(MetaKind::Tag, 4),
                    WorkflowAction::Remove(MetaKind::Correspondent, 1),
                ],
                created_ms: 9,
            }],
            deleted_workflow_ids: vec![1, 2],
            ..MetaSnapshot::default()
        };
        let json = serde_json::to_string(&SnapshotFile::from_snapshot(&snapshot, 1)).expect("json");
        let back: SnapshotFile = serde_json::from_str(&json).expect("parse");
        let back = back.to_snapshot().expect("snapshot");
        assert_eq!(back.workflows, snapshot.workflows);
        assert_eq!(back.deleted_workflow_ids, snapshot.deleted_workflow_ids);

        let mut old: serde_json::Value = serde_json::from_str(&json).expect("value");
        let obj = old.as_object_mut().expect("object");
        obj.remove("workflows");
        obj.remove("deleted_workflow_ids");
        let old: SnapshotFile = serde_json::from_value(old).expect("old snapshot");
        let old = old.to_snapshot().expect("snapshot");
        assert_eq!(old.workflows, Vec::new());
        assert_eq!(old.deleted_workflow_ids, Vec::<u32>::new());
    }

    /// The hold's rejection list reads back what was written, and a line it
    /// cannot read is an error, not an empty list (an empty list would let a
    /// retry restore rows onto another definition). Disable: map a bad line
    /// to an empty list.
    #[test]
    fn hold_rejections_round_trip_and_refuse_bad_lines() {
        let r = ImportRejections {
            storage_paths: vec![0, 4],
            custom_fields: vec![2],
        };
        assert_eq!(parse_rejections(&rejections_text(&r)).ok(), Some(r));
        assert_eq!(parse_rejections("").ok(), Some(ImportRejections::default()));
        for bad in ["path", "path x", "view 1", "path -1"] {
            assert!(parse_rejections(bad).is_err(), "{bad}");
        }
    }

    /// A first restore interrupted after its metadata import resumes with the
    /// decision that import saved. The snapshot has path and field id 0
    /// "Review"/"Notiz" and id 1 "Archive"/"Datum"; locally id 0 is
    /// "Other"/"Andere" and id 1 was "Review"/"Notiz" until the interrupted
    /// import renamed it. That import rejected id 0 and saved the list; the
    /// resumed restore keeps the local id 0. Disable: resume with an empty
    /// list instead of the saved one.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_resumed_restore_keeps_the_saved_rejections() {
        let bucket = Arc::new(MemoryStore::default());
        let r = replica(&bucket);
        let src = local().await;
        add(&src, b"rejections", "a.png", 1, true).await;
        let meta = src.store.meta();
        meta.create_storage_path("Review", "{title}", 1)
            .await
            .expect("path");
        meta.create_storage_path("Archive", "{title}", 1)
            .await
            .expect("path");
        meta.create_custom_field("Notiz", FieldType::Text, 1)
            .await
            .expect("field");
        meta.create_custom_field("Datum", FieldType::Text, 1)
            .await
            .expect("field");
        r.replicate(&src.store, &src.blobs, &no_lock)
            .await
            .expect("replicate");

        // The state the interrupted import left behind.
        let dst = local().await;
        let dmeta = dst.store.meta();
        dmeta
            .create_storage_path("Other", "{title}", 1)
            .await
            .expect("path");
        dmeta
            .create_storage_path("Archive", "{title}", 1)
            .await
            .expect("path");
        dmeta
            .create_custom_field("Andere", FieldType::Text, 1)
            .await
            .expect("field");
        dmeta
            .create_custom_field("Datum", FieldType::Text, 1)
            .await
            .expect("field");
        std::fs::write(dst.blobs.root().join(RESTORE_MARKER), MARKER_FIRST).expect("marker");
        std::fs::write(dst.blobs.root().join(HOLD_REJECTED), "path 0\nfield 0\n").expect("list");
        restore(&r, &dst.store, &dst.blobs).await.expect("restore");

        let paths: Vec<String> = dmeta
            .storage_paths()
            .await
            .expect("paths")
            .into_iter()
            .map(|p| p.name)
            .collect();
        let fields: Vec<String> = dmeta
            .custom_fields()
            .await
            .expect("fields")
            .into_iter()
            .map(|f| f.name)
            .collect();
        assert_eq!(paths, vec!["Other".to_string(), "Archive".to_string()]);
        assert_eq!(fields, vec!["Andere".to_string(), "Datum".to_string()]);
        // Nothing was held, so the list goes with the finished restore.
        assert!(!dst.blobs.root().join(HOLD_REJECTED).exists());
    }

    /// A first restore saves its rejection decision before its import
    /// writes anything. Locally path id 1 holds the name "Review", so the
    /// snapshot's path 0 "Review" is rejected and there is a list to save.
    /// The list cannot be written (a directory holds its temporary name), so
    /// the restore stops, and the snapshot field "Notiz" never reached the
    /// archive. Disable: import first and save the list afterwards.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_first_restore_saves_its_decision_before_importing() {
        let bucket = Arc::new(MemoryStore::default());
        let r = replica(&bucket);
        let src = local().await;
        add(&src, b"decide first", "a.png", 1, true).await;
        let meta = src.store.meta();
        meta.create_storage_path("Review", "{title}", 1)
            .await
            .expect("path");
        meta.create_custom_field("Notiz", FieldType::Text, 1)
            .await
            .expect("field");
        r.replicate(&src.store, &src.blobs, &no_lock)
            .await
            .expect("replicate");

        let dst = local().await;
        let dmeta = dst.store.meta();
        dmeta
            .create_storage_path("Other", "{title}", 1)
            .await
            .expect("path");
        dmeta
            .create_storage_path("Review", "{title}", 1)
            .await
            .expect("path");
        let mut tmp = dst.blobs.root().join(HOLD_REJECTED).into_os_string();
        tmp.push(".tmp");
        std::fs::create_dir(&tmp).expect("dir");
        assert!(restore(&r, &dst.store, &dst.blobs).await.is_err());
        assert_eq!(dmeta.custom_fields().await.expect("fields"), Vec::new());
        assert!(!dst.blobs.root().join(HOLD_REJECTED).exists());
    }

    /// A first restore whose cleanup stops before it removes the marker
    /// keeps its rejection list, and the resumed restore uses it. The
    /// snapshot's path and field id 0 "Review"/"Notiz" clash with local id 1,
    /// so both are rejected, and local id 0 keeps "Other"/"Andere" through
    /// the stop and the resume. Disable: remove the list before the marker.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_cleanup_stopped_before_the_marker_keeps_the_list() {
        let bucket = Arc::new(MemoryStore::default());
        let r = replica(&bucket);
        let src = local().await;
        add(&src, b"stopped cleanup", "a.png", 1, true).await;
        let meta = src.store.meta();
        meta.create_storage_path("Review", "{title}", 1)
            .await
            .expect("path");
        meta.create_custom_field("Notiz", FieldType::Text, 1)
            .await
            .expect("field");
        r.replicate(&src.store, &src.blobs, &no_lock)
            .await
            .expect("replicate");

        let dst = local().await;
        let dmeta = dst.store.meta();
        dmeta
            .create_storage_path("Other", "{title}", 1)
            .await
            .expect("path");
        dmeta
            .create_storage_path("Review", "{title}", 1)
            .await
            .expect("path");
        dmeta
            .create_custom_field("Andere", FieldType::Text, 1)
            .await
            .expect("field");
        dmeta
            .create_custom_field("Notiz", FieldType::Text, 1)
            .await
            .expect("field");
        let stop = |_: &Path| -> Result<(), ReplicaError> {
            Err(ReplicaError::Invalid("stopped before the marker".into()))
        };
        assert!(restore_with(&r, &dst.store, &dst.blobs, &stop)
            .await
            .is_err());
        let root = dst.blobs.root();
        assert!(root.join(RESTORE_MARKER).exists());
        let list = std::fs::read_to_string(root.join(HOLD_REJECTED)).expect("list kept");
        assert_eq!(list, "path 0\nfield 0\n");

        restore(&r, &dst.store, &dst.blobs).await.expect("resume");
        let paths: Vec<String> = dmeta
            .storage_paths()
            .await
            .expect("paths")
            .into_iter()
            .map(|p| p.name)
            .collect();
        let fields: Vec<String> = dmeta
            .custom_fields()
            .await
            .expect("fields")
            .into_iter()
            .map(|f| f.name)
            .collect();
        assert_eq!(paths, vec!["Other".to_string(), "Review".to_string()]);
        assert_eq!(fields, vec!["Andere".to_string(), "Notiz".to_string()]);
        assert!(!root.join(RESTORE_MARKER).exists());
        assert!(!root.join(HOLD_REJECTED).exists());
    }

    /// A first restore that skipped every record leaves a hold and an empty
    /// archive; the next restore is a retry, so a field renamed locally in
    /// between keeps its name. Disable: decide `fresh` from the document
    /// count alone.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_hold_over_an_empty_archive_restores_as_a_retry() {
        let bucket = Arc::new(MemoryStore::default());
        let r = replica(&bucket);
        let src = local().await;
        add(&src, b"held only", "a.png", 1, true).await;
        let meta = src.store.meta();
        let f = meta
            .create_custom_field("Notiz", FieldType::Text, 1)
            .await
            .expect("field");
        r.replicate(&src.store, &src.blobs, &no_lock)
            .await
            .expect("replicate");

        let dst = local().await;
        let dmeta = dst.store.meta();
        let g = dmeta
            .create_custom_field("Notiz", FieldType::Text, 1)
            .await
            .expect("field");
        assert_eq!(g.field_id, f.field_id);
        dmeta
            .rename_custom_field(g.field_id, "Notes")
            .await
            .expect("rename");
        std::fs::write(dst.blobs.root().join(SNAPSHOT_HOLD), "deadbeef\n").expect("hold");
        restore(&r, &dst.store, &dst.blobs).await.expect("restore");
        let names: Vec<String> = dmeta
            .custom_fields()
            .await
            .expect("fields")
            .into_iter()
            .map(|f| f.name)
            .collect();
        assert_eq!(names, vec!["Notes".to_string()]);
    }

    /// A first restore that stopped after removing its marker but before
    /// removing its rejection list leaves the list with nothing held. The
    /// next restore drops it and decides nothing from it: local path id 0
    /// "Other" keeps its name although the stale list does not name it.
    /// (Before the marker is removed the list is still there, which
    /// `a_resumed_restore_keeps_the_saved_rejections` covers.) Both the
    /// start of the next restore and its end remove such a list. Disable:
    /// keep a list that has no hold beside it, at both places.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_list_left_after_the_marker_is_dropped() {
        let bucket = Arc::new(MemoryStore::default());
        let r = replica(&bucket);
        let src = local().await;
        add(&src, b"after marker", "a.png", 1, true).await;
        src.store
            .meta()
            .create_storage_path("Review", "{title}", 1)
            .await
            .expect("path");
        r.replicate(&src.store, &src.blobs, &no_lock)
            .await
            .expect("replicate");

        let dst = local().await;
        add(&dst, b"after marker", "a.png", 1, true).await;
        let dmeta = dst.store.meta();
        dmeta
            .create_storage_path("Other", "{title}", 1)
            .await
            .expect("path");
        std::fs::write(dst.blobs.root().join(HOLD_REJECTED), "field 7\n").expect("list");
        restore(&r, &dst.store, &dst.blobs).await.expect("restore");
        assert!(!dst.blobs.root().join(HOLD_REJECTED).exists());
        let names: Vec<String> = dmeta
            .storage_paths()
            .await
            .expect("paths")
            .into_iter()
            .map(|p| p.name)
            .collect();
        assert_eq!(names, vec!["Other".to_string()]);
    }
}
