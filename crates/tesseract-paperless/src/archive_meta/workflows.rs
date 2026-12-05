//! Workflows: rules that act on a document when it is added, as
//! paperless-ngx's workflows with the "Document Added" trigger do.
//!
//! A workflow has filters and actions. It fires on a newly archived document
//! when every filter it sets holds:
//!
//! - **filename**: a case-insensitive glob over the uploaded file's name
//!   (`*` any run of characters, `?` one character, everything else literal).
//!   paperless-ngx uses `fnmatch`, which also knows `[...]` sets; those are
//!   literal here.
//! - **content**: a matching rule over the recognized text, with
//!   paperless-ngx's algorithms and numbers (see `crate::matching`).
//!   Algorithm `0` (none) means no content filter; auto (`6`) is refused,
//!   since the learned classifier never matches here.
//!
//! A workflow with no filter fires on every document, as in paperless-ngx.
//!
//! Actions assign or remove tags, a correspondent or a document type. Firing
//! workflows run in `sort_order`, then id; their actions run in their own
//! order. Assigning a single-valued kind replaces the document's value, so a
//! later workflow wins.
//!
//! Workflows belong to no document: forgetting or reconciling documents leaves
//! them alone, and a held retry of an import (see [`MetaStore::import_held`])
//! does not write them, for the same reason as saved views.

use std::sync::Arc;

use arrow_array::{
    Array, BooleanArray, Int32Array, Int64Array, RecordBatch, StringArray, UInt32Array, UInt8Array,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef};

use super::{collect, upsert, MetaError, MetaKind, MetaStore};
use crate::store::StoreError;

/// Workflows table name: one row per workflow.
pub const WORKFLOWS_TABLE: &str = "workflows";

/// Longest workflow name, in characters.
pub const MAX_WORKFLOW_NAME_CHARS: usize = 128;

/// Longest filename filter or content pattern, in characters.
pub const MAX_WORKFLOW_PATTERN_CHARS: usize = 512;

/// Most actions one workflow may carry.
pub const MAX_WORKFLOW_ACTIONS: usize = 32;

const WORKFLOW_ID: &str = "workflow_id";
const NAME: &str = "name";
const ENABLED: &str = "enabled";
const SORT_ORDER: &str = "sort_order";
const FILENAME_FILTER: &str = "filename_filter";
const MATCH_ALGORITHM: &str = "match_algorithm";
const MATCH_PATTERN: &str = "match_pattern";
const MATCH_INSENSITIVE: &str = "match_insensitive";
const ACTIONS: &str = "actions";
const CREATED_MS: &str = "created_ms";
/// A deleted workflow stays as a row with this set, so its id is never given
/// to another workflow.
const DELETED: &str = "deleted";

/// Highest matching algorithm a workflow accepts (`5`, fuzzy). Auto (`6`) is
/// the learned classifier, which never matches here, so a workflow with it
/// could never fire.
pub const MAX_WORKFLOW_MATCH_ALGORITHM: u8 = 5;

/// One thing a workflow does to a document.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WorkflowAction {
    /// Assign a definition (replacing the value of a single-valued kind).
    Assign(MetaKind, u32),
    /// Remove a definition from the document.
    Remove(MetaKind, u32),
}

impl WorkflowAction {
    /// The stored spelling: `assign:<kind>:<id>` or `remove:<kind>:<id>`.
    #[must_use]
    pub fn encode(self) -> String {
        match self {
            Self::Assign(k, id) => format!("assign:{}:{id}", k.as_str()),
            Self::Remove(k, id) => format!("remove:{}:{id}", k.as_str()),
        }
    }

    /// Inverse of [`Self::encode`]; `None` for anything else.
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        let mut parts = s.split(':');
        let (verb, kind, id) = (parts.next()?, parts.next()?, parts.next()?);
        if parts.next().is_some() {
            return None;
        }
        let kind = MetaKind::parse(kind)?;
        let id: u32 = id.parse().ok()?;
        match verb {
            "assign" => Some(Self::Assign(kind, id)),
            "remove" => Some(Self::Remove(kind, id)),
            _ => None,
        }
    }
}

/// One workflow, as stored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkflowRow {
    /// Stable id, assigned by [`MetaStore::add_workflow`].
    pub workflow_id: u32,
    /// Display name, unique among workflows.
    pub name: String,
    /// A disabled workflow never fires.
    pub enabled: bool,
    /// Run order: lower first, ties by id.
    pub sort_order: i32,
    /// Case-insensitive filename glob; `None` for no filename filter.
    pub filename_filter: Option<String>,
    /// paperless-ngx matching algorithm number; `0` for no content filter.
    pub match_algorithm: u8,
    /// The content rule's pattern.
    pub match_pattern: String,
    /// Whether the content rule ignores case.
    pub match_insensitive: bool,
    /// What the workflow does, in order.
    pub actions: Vec<WorkflowAction>,
    /// When it was made, milliseconds since the Unix epoch.
    pub created_ms: i64,
}

/// A workflow to store with [`MetaStore::add_workflow`]: everything but the
/// id and the creation time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewWorkflow {
    /// See [`WorkflowRow::name`].
    pub name: String,
    /// See [`WorkflowRow::enabled`].
    pub enabled: bool,
    /// See [`WorkflowRow::sort_order`].
    pub sort_order: i32,
    /// See [`WorkflowRow::filename_filter`].
    pub filename_filter: Option<String>,
    /// See [`WorkflowRow::match_algorithm`].
    pub match_algorithm: u8,
    /// See [`WorkflowRow::match_pattern`].
    pub match_pattern: String,
    /// See [`WorkflowRow::match_insensitive`].
    pub match_insensitive: bool,
    /// See [`WorkflowRow::actions`].
    pub actions: Vec<WorkflowAction>,
}

/// `true` when `name` matches the glob `pattern`, ignoring case. `*` matches
/// any run of characters (including none), `?` exactly one; every other
/// character matches itself. Characters are compared one by one, so `?`
/// matches one character of `name` even where its lowercase form has two.
#[must_use]
pub fn glob_matches(pattern: &str, name: &str) -> bool {
    fn same(a: char, b: char) -> bool {
        a == b || a.to_lowercase().eq(b.to_lowercase())
    }
    let p: Vec<char> = pattern.chars().collect();
    let n: Vec<char> = name.chars().collect();
    // Iterative wildcard match with one backtrack point (the last `*`).
    let (mut pi, mut ni) = (0, 0);
    let mut star: Option<(usize, usize)> = None;
    while ni < n.len() {
        if pi < p.len() && p[pi] != '*' && (p[pi] == '?' || same(p[pi], n[ni])) {
            pi += 1;
            ni += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star = Some((pi, ni));
            pi += 1;
        } else if let Some((sp, sn)) = star {
            pi = sp + 1;
            ni = sn + 1;
            star = Some((sp, sn + 1));
        } else {
            return false;
        }
    }
    p[pi..].iter().all(|&c| c == '*')
}

impl WorkflowRow {
    /// Whether this workflow fires on a document with `filename` and
    /// recognized `text`. A disabled workflow never fires; a set filename
    /// filter fails on a document without a filename.
    #[cfg(feature = "matching")]
    #[must_use]
    pub fn fires(&self, filename: Option<&str>, text: &str) -> bool {
        use crate::matching::{MatchAlgorithm, MatchRule};
        if !self.enabled {
            return false;
        }
        if let Some(glob) = &self.filename_filter {
            match filename {
                Some(f) if glob_matches(glob, f) => {}
                _ => return false,
            }
        }
        match MatchAlgorithm::from_paperless(self.match_algorithm) {
            None => false,
            Some(MatchAlgorithm::None) => true,
            Some(algorithm) => MatchRule {
                algorithm,
                pattern: self.match_pattern.clone(),
                case_insensitive: self.match_insensitive,
            }
            .matches(text),
        }
    }
}

/// The actions of every workflow in `workflows` that fires on the document,
/// in run order (see the module doc).
#[cfg(feature = "matching")]
#[must_use]
pub fn workflow_actions(
    workflows: &[WorkflowRow],
    filename: Option<&str>,
    text: &str,
) -> Vec<WorkflowAction> {
    let mut firing: Vec<&WorkflowRow> = workflows
        .iter()
        .filter(|w| w.fires(filename, text))
        .collect();
    firing.sort_by_key(|w| (w.sort_order, w.workflow_id));
    firing
        .into_iter()
        .flat_map(|w| w.actions.iter().copied())
        .collect()
}

fn check(name: &str, w: &NewWorkflow) -> Result<String, MetaError> {
    let name = name.trim();
    if name.is_empty() || name.chars().count() > MAX_WORKFLOW_NAME_CHARS {
        return Err(MetaError::InvalidWorkflow("name is empty or too long"));
    }
    if w.filename_filter
        .as_ref()
        .is_some_and(|f| f.trim().is_empty() || f.chars().count() > MAX_WORKFLOW_PATTERN_CHARS)
    {
        return Err(MetaError::InvalidWorkflow(
            "filename filter is empty or too long",
        ));
    }
    if w.match_algorithm > MAX_WORKFLOW_MATCH_ALGORITHM {
        return Err(MetaError::InvalidWorkflow(
            "unknown or unusable matching algorithm",
        ));
    }
    if w.match_pattern.chars().count() > MAX_WORKFLOW_PATTERN_CHARS {
        return Err(MetaError::InvalidWorkflow("content pattern is too long"));
    }
    if w.actions.is_empty() || w.actions.len() > MAX_WORKFLOW_ACTIONS {
        return Err(MetaError::InvalidWorkflow(
            "a workflow needs 1 to 32 actions",
        ));
    }
    Ok(name.to_string())
}

pub(super) fn workflows_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new(WORKFLOW_ID, DataType::UInt32, false),
        Field::new(NAME, DataType::Utf8, false),
        Field::new(ENABLED, DataType::Boolean, false),
        Field::new(SORT_ORDER, DataType::Int32, false),
        Field::new(FILENAME_FILTER, DataType::Utf8, true),
        Field::new(MATCH_ALGORITHM, DataType::UInt8, false),
        Field::new(MATCH_PATTERN, DataType::Utf8, false),
        Field::new(MATCH_INSENSITIVE, DataType::Boolean, false),
        Field::new(ACTIONS, DataType::Utf8, false),
        Field::new(CREATED_MS, DataType::Int64, false),
        Field::new(DELETED, DataType::Boolean, false),
    ]))
}

fn workflow_batch(w: &WorkflowRow, deleted: bool) -> Result<RecordBatch, StoreError> {
    workflows_batch(&[w], deleted)
}

/// Several workflows in one batch, so one `upsert` writes them in one commit.
fn workflows_batch(rows: &[&WorkflowRow], deleted: bool) -> Result<RecordBatch, StoreError> {
    let actions: Vec<String> = rows
        .iter()
        .map(|w| {
            w.actions
                .iter()
                .map(|a| a.encode())
                .collect::<Vec<_>>()
                .join(";")
        })
        .collect();
    RecordBatch::try_new(
        workflows_schema(),
        vec![
            Arc::new(UInt32Array::from_iter_values(
                rows.iter().map(|w| w.workflow_id),
            )),
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|w| w.name.as_str()),
            )),
            Arc::new(BooleanArray::from(
                rows.iter().map(|w| w.enabled).collect::<Vec<_>>(),
            )),
            Arc::new(Int32Array::from_iter_values(
                rows.iter().map(|w| w.sort_order),
            )),
            Arc::new(StringArray::from(
                rows.iter()
                    .map(|w| w.filename_filter.as_deref())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(UInt8Array::from_iter_values(
                rows.iter().map(|w| w.match_algorithm),
            )),
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|w| w.match_pattern.as_str()),
            )),
            Arc::new(BooleanArray::from(
                rows.iter().map(|w| w.match_insensitive).collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from_iter_values(
                actions.iter().map(String::as_str),
            )),
            Arc::new(Int64Array::from_iter_values(
                rows.iter().map(|w| w.created_ms),
            )),
            Arc::new(BooleanArray::from(vec![deleted; rows.len()])),
        ],
    )
    .map_err(|_| StoreError::Malformed("workflows batch assembly"))
}

/// Names, decided for a whole import before anything is written: a row
/// clashes with a local workflow that stays (its id is not being replaced) or
/// with an earlier accepted row. Dropping a row keeps its local workflow,
/// whose name may clash with another row, so repeat until nothing changes.
/// The outcome depends only on the snapshot and the workflows that stay, so
/// importing twice decides the same.
fn decide_names(local: &[WorkflowRow], accepted: &mut Vec<WorkflowRow>) {
    loop {
        let before = accepted.len();
        let mut taken: Vec<String> = local
            .iter()
            .filter(|l| !accepted.iter().any(|a| a.workflow_id == l.workflow_id))
            .map(|l| l.name.to_ascii_lowercase())
            .collect();
        accepted.retain(|a| {
            let n = a.name.to_ascii_lowercase();
            if taken.contains(&n) {
                false
            } else {
                taken.push(n);
                true
            }
        });
        if accepted.len() == before {
            break;
        }
    }
}

/// Every stored row with whether it is deleted, in run order.
fn workflows_from_batches(batches: &[RecordBatch]) -> Result<Vec<(WorkflowRow, bool)>, StoreError> {
    let mut out = Vec::new();
    for batch in batches {
        let id = super::typed::<UInt32Array>(batch, WORKFLOW_ID)?;
        let name = super::typed::<StringArray>(batch, NAME)?;
        let enabled = super::typed::<BooleanArray>(batch, ENABLED)?;
        let order = super::typed::<Int32Array>(batch, SORT_ORDER)?;
        let filter = super::typed::<StringArray>(batch, FILENAME_FILTER)?;
        let algorithm = super::typed::<UInt8Array>(batch, MATCH_ALGORITHM)?;
        let pattern = super::typed::<StringArray>(batch, MATCH_PATTERN)?;
        let insensitive = super::typed::<BooleanArray>(batch, MATCH_INSENSITIVE)?;
        let actions = super::typed::<StringArray>(batch, ACTIONS)?;
        let created = super::typed::<Int64Array>(batch, CREATED_MS)?;
        let deleted = super::typed::<BooleanArray>(batch, DELETED)?;
        for i in 0..batch.num_rows() {
            let parsed = actions
                .value(i)
                .split(';')
                .filter(|s| !s.is_empty())
                .map(WorkflowAction::parse)
                .collect::<Option<Vec<_>>>()
                .ok_or(StoreError::Malformed(ACTIONS))?;
            out.push((
                WorkflowRow {
                    workflow_id: id.value(i),
                    name: name.value(i).to_string(),
                    enabled: enabled.value(i),
                    sort_order: order.value(i),
                    filename_filter: (!filter.is_null(i)).then(|| filter.value(i).to_string()),
                    match_algorithm: algorithm.value(i),
                    match_pattern: pattern.value(i).to_string(),
                    match_insensitive: insensitive.value(i),
                    actions: parsed,
                    created_ms: created.value(i),
                },
                deleted.value(i),
            ));
        }
    }
    out.sort_by_key(|(w, _)| (w.sort_order, w.workflow_id));
    Ok(out)
}

impl MetaStore {
    /// Every workflow, in run order.
    ///
    /// # Errors
    /// As [`Self::definitions`].
    pub async fn workflows(&self) -> Result<Vec<WorkflowRow>, StoreError> {
        let batches = collect(&self.workflows, None).await?;
        Ok(workflows_from_batches(&batches)?
            .into_iter()
            .filter_map(|(w, deleted)| (!deleted).then_some(w))
            .collect())
    }

    /// The workflow with this id.
    ///
    /// # Errors
    /// As [`Self::definitions`].
    pub async fn workflow(&self, workflow_id: u32) -> Result<Option<WorkflowRow>, StoreError> {
        let predicate = format!("{WORKFLOW_ID} = {workflow_id}");
        let batches = collect(&self.workflows, Some(predicate)).await?;
        Ok(workflows_from_batches(&batches)?
            .into_iter()
            .find_map(|(w, deleted)| (!deleted).then_some(w)))
    }

    /// Store a new workflow under an id no workflow, deleted or not, has held.
    /// The name is trimmed and
    /// must be unique; every action must name a live definition.
    ///
    /// # Errors
    /// [`MetaError::InvalidWorkflow`] for a refused name, filter, algorithm or
    /// action list, or a taken name; [`MetaError::UnknownDefinition`] for an
    /// action whose definition is missing or retired; [`MetaError::Store`] on
    /// a store failure.
    pub async fn add_workflow(
        &self,
        w: &NewWorkflow,
        now_ms: i64,
    ) -> Result<WorkflowRow, MetaError> {
        let name = check(&w.name, w)?;
        let _write = self.writes.lock().await;
        let existing = self.workflows().await?;
        if existing.iter().any(|e| e.name.eq_ignore_ascii_case(&name)) {
            return Err(MetaError::InvalidWorkflow("name is taken"));
        }
        let defs = self.definitions().await?;
        for a in &w.actions {
            let (WorkflowAction::Assign(kind, id) | WorkflowAction::Remove(kind, id)) = *a;
            if !defs
                .iter()
                .any(|d| d.kind == kind && d.definition_id == id && !d.retired)
            {
                return Err(MetaError::UnknownDefinition {
                    kind,
                    definition_id: id,
                });
            }
        }
        // Deleted workflows count too: their ids are never given out again,
        // so a form loaded before a delete cannot reach a new workflow.
        let next = workflows_from_batches(&collect(&self.workflows, None).await?)?
            .iter()
            .map(|(e, _)| e.workflow_id)
            .max()
            .map_or(Some(1), |m| m.checked_add(1))
            .ok_or(MetaError::InvalidWorkflow("no workflow id is left"))?;
        let row = WorkflowRow {
            workflow_id: next,
            name,
            enabled: w.enabled,
            sort_order: w.sort_order,
            filename_filter: w.filename_filter.as_ref().map(|f| f.trim().to_string()),
            match_algorithm: w.match_algorithm,
            match_pattern: w.match_pattern.clone(),
            match_insensitive: w.match_insensitive,
            actions: w.actions.clone(),
            created_ms: now_ms,
        };
        upsert(
            &self.workflows,
            &[WORKFLOW_ID],
            workflow_batch(&row, false)?,
            workflows_schema(),
        )
        .await?;
        Ok(row)
    }

    /// Turn a workflow on or off. `false` when there is no such workflow, or
    /// when the workflow under this id was created at another time than
    /// `created_ms`. Ids are never reused, so the id alone already names one
    /// workflow; the creation time is a second check on what the page shows.
    ///
    /// # Errors
    /// [`StoreError::Db`] on a read or write failure.
    pub async fn set_workflow_enabled(
        &self,
        workflow_id: u32,
        created_ms: i64,
        enabled: bool,
    ) -> Result<bool, StoreError> {
        let _write = self.writes.lock().await;
        let Some(mut row) = self.workflow(workflow_id).await? else {
            return Ok(false);
        };
        if row.created_ms != created_ms {
            return Ok(false);
        }
        row.enabled = enabled;
        upsert(
            &self.workflows,
            &[WORKFLOW_ID],
            workflow_batch(&row, false)?,
            workflows_schema(),
        )
        .await?;
        Ok(true)
    }

    /// Delete a workflow. Its row stays, marked deleted, so the id is never
    /// given out again. `true` when a workflow was deleted; `false` also when
    /// the workflow under this id was created at another time than
    /// `created_ms` (see [`Self::set_workflow_enabled`]).
    ///
    /// # Errors
    /// [`StoreError::Db`] on a read or delete failure.
    pub async fn delete_workflow(
        &self,
        workflow_id: u32,
        created_ms: i64,
    ) -> Result<bool, StoreError> {
        let _write = self.writes.lock().await;
        let Some(row) = self.workflow(workflow_id).await? else {
            return Ok(false);
        };
        if row.created_ms != created_ms {
            return Ok(false);
        }
        upsert(
            &self.workflows,
            &[WORKFLOW_ID],
            workflow_batch(&row, true)?,
            workflows_schema(),
        )
        .await?;
        Ok(true)
    }

    /// The ids of deleted workflows, ascending (for [`Self::export`]).
    ///
    /// # Errors
    /// [`StoreError::Db`] on a read failure.
    pub(super) async fn deleted_workflow_ids(&self) -> Result<Vec<u32>, StoreError> {
        let mut ids: Vec<u32> = workflows_from_batches(&collect(&self.workflows, None).await?)?
            .into_iter()
            .filter_map(|(w, deleted)| deleted.then_some(w.workflow_id))
            .collect();
        ids.sort_unstable();
        Ok(ids)
    }

    /// Write workflow rows back, under the caller's write lock (part of
    /// [`Self::import`]). Upserts on the id, so importing twice changes
    /// nothing. A row is skipped when [`Self::add_workflow`] would refuse it:
    /// a bad name, filter, algorithm or action list, a name another workflow
    /// already has, or an action whose definition is missing (definitions
    /// are imported first; a retired one counts, since a workflow may outlive
    /// the retirement of a definition it names), or an id a deleted workflow here
    /// held, since deleted ids are never reused. Name clashes are decided for
    /// the whole batch before anything is written, so a second import of the
    /// same snapshot decides the same. Kept rows keep their id and action
    /// order; the name and filename filter are stored trimmed.
    /// `deleted` are the snapshot's deleted ids: each one not already here
    /// is reserved as a deleted row, so a restored archive does not give it
    /// to a new workflow either.
    pub(super) async fn import_workflows_locked(
        &self,
        rows: &[WorkflowRow],
        deleted: &[u32],
    ) -> Result<(), StoreError> {
        let defs = self.definitions().await?;
        let all = workflows_from_batches(&collect(&self.workflows, None).await?)?;
        let mut deleted_ids: Vec<u32> = all
            .iter()
            .filter_map(|(w, deleted)| deleted.then_some(w.workflow_id))
            .collect();
        for &id in deleted {
            if all.iter().any(|(w, _)| w.workflow_id == id) {
                continue;
            }
            let reserved = WorkflowRow {
                workflow_id: id,
                name: String::new(),
                enabled: false,
                sort_order: 0,
                filename_filter: None,
                match_algorithm: 0,
                match_pattern: String::new(),
                match_insensitive: false,
                actions: Vec::new(),
                created_ms: 0,
            };
            upsert(
                &self.workflows,
                &[WORKFLOW_ID],
                workflow_batch(&reserved, true)?,
                workflows_schema(),
            )
            .await?;
            deleted_ids.push(id);
        }
        let local: Vec<WorkflowRow> = all
            .into_iter()
            .filter_map(|(w, deleted)| (!deleted).then_some(w))
            .collect();
        // Every check that does not depend on names, first.
        let mut accepted: Vec<WorkflowRow> = Vec::new();
        for w in rows {
            if deleted_ids.contains(&w.workflow_id)
                || accepted.iter().any(|a| a.workflow_id == w.workflow_id)
            {
                continue;
            }
            let as_new = NewWorkflow {
                name: w.name.clone(),
                enabled: w.enabled,
                sort_order: w.sort_order,
                filename_filter: w.filename_filter.clone(),
                match_algorithm: w.match_algorithm,
                match_pattern: w.match_pattern.clone(),
                match_insensitive: w.match_insensitive,
                actions: w.actions.clone(),
            };
            let Ok(name) = check(&w.name, &as_new) else {
                continue;
            };
            let defined = w.actions.iter().all(|a| {
                let (WorkflowAction::Assign(kind, id) | WorkflowAction::Remove(kind, id)) = *a;
                defs.iter().any(|d| d.kind == kind && d.definition_id == id)
            });
            if !defined {
                continue;
            }
            accepted.push(WorkflowRow {
                name,
                filename_filter: w.filename_filter.as_ref().map(|f| f.trim().to_string()),
                ..w.clone()
            });
        }
        decide_names(&local, &mut accepted);
        // One write for the whole batch: rows can trade names (1 takes 2's
        // name while 2 takes a new one), and writing them one at a time would
        // leave two workflows with one name between the writes, or for good
        // if a later write failed.
        if !accepted.is_empty() {
            let refs: Vec<&WorkflowRow> = accepted.iter().collect();
            upsert(
                &self.workflows,
                &[WORKFLOW_ID],
                workflows_batch(&refs, false)?,
                workflows_schema(),
            )
            .await?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    async fn fresh() -> (tempfile::TempDir, MetaStore) {
        let dir = tempfile::tempdir().expect("tmpdir");
        let uri = dir.path().to_string_lossy().to_string();
        let db = lancedb::connect(&uri).execute().await.expect("connect");
        (dir, MetaStore::open(&db).await.expect("open"))
    }

    fn new(name: &str, actions: Vec<WorkflowAction>) -> NewWorkflow {
        NewWorkflow {
            name: name.into(),
            enabled: true,
            sort_order: 0,
            filename_filter: None,
            match_algorithm: 0,
            match_pattern: String::new(),
            match_insensitive: true,
            actions,
        }
    }

    fn row_of(id: u32, actions: Vec<WorkflowAction>) -> WorkflowRow {
        WorkflowRow {
            workflow_id: id,
            name: format!("w{id}"),
            enabled: true,
            sort_order: 0,
            filename_filter: None,
            match_algorithm: 0,
            match_pattern: String::new(),
            match_insensitive: true,
            actions,
            created_ms: 0,
        }
    }

    #[cfg(feature = "matching")]
    fn row(id: u32, order: i32, actions: Vec<WorkflowAction>) -> WorkflowRow {
        WorkflowRow {
            workflow_id: id,
            name: format!("w{id}"),
            enabled: true,
            sort_order: order,
            filename_filter: None,
            match_algorithm: 0,
            match_pattern: String::new(),
            match_insensitive: true,
            actions,
            created_ms: 0,
        }
    }

    /// `*` and `?` match, case is ignored, other characters are literal.
    /// Disable: make `*` match only one character, or drop the lowercasing.
    #[test]
    fn globs_match_like_fnmatch_without_sets() {
        assert!(glob_matches("*.pdf", "Rechnung.PDF"));
        assert!(glob_matches("inv-??.pdf", "INV-07.pdf"));
        assert!(glob_matches("*rech*", "2025-rechnung-acme.png"));
        assert!(glob_matches("*", ""));
        assert!(!glob_matches("*.pdf", "scan.png"));
        assert!(!glob_matches("inv-??.pdf", "inv-7.pdf"));
        assert!(!glob_matches("[ab].pdf", "a.pdf"), "sets are literal");
        assert!(glob_matches("[ab].pdf", "[AB].pdf"));
    }

    /// `?` takes one character of the name even where its lowercase form is
    /// two (`İ`), and a `*` in the name is not taken by the pattern's `*` as
    /// a literal. Disable: lowercase whole strings before matching, or drop
    /// the `p[pi] != '*'` test.
    #[test]
    fn globs_keep_character_boundaries_and_wildcards() {
        assert!(glob_matches("?.pdf", "İ.pdf"));
        assert!(glob_matches("*.pdf", "*invoice.pdf"));
        assert!(glob_matches("*.pdf", "invoice.pdf"));
        assert!(!glob_matches("?.pdf", "ab.pdf"));
    }

    /// Actions round-trip through their stored spelling; anything else is
    /// refused.
    #[test]
    fn actions_round_trip_and_junk_is_refused() {
        for a in [
            WorkflowAction::Assign(MetaKind::Tag, 3),
            WorkflowAction::Remove(MetaKind::Correspondent, 9),
            WorkflowAction::Assign(MetaKind::DocumentType, 1),
        ] {
            assert_eq!(WorkflowAction::parse(&a.encode()), Some(a));
        }
        for bad in [
            "assign:tag",
            "move:tag:1",
            "assign:colour:1",
            "assign:tag:x",
            "assign:tag:1:2",
        ] {
            assert_eq!(WorkflowAction::parse(bad), None, "{bad}");
        }
    }

    /// A workflow fires only when every filter it sets holds; no filter fires
    /// on everything; a disabled workflow never fires.
    /// Disable: skip the filename check, or treat algorithm 0 as a failed
    /// filter.
    #[cfg(feature = "matching")]
    #[test]
    fn filters_combine_and_no_filter_fires_on_everything() {
        let mut w = row(1, 0, vec![WorkflowAction::Assign(MetaKind::Tag, 1)]);
        assert!(w.fires(None, "anything"), "no filter fires on everything");
        w.filename_filter = Some("*.pdf".into());
        assert!(w.fires(Some("a.PDF"), "x"));
        assert!(!w.fires(Some("a.png"), "x"));
        assert!(!w.fires(None, "x"), "a filename filter needs a filename");
        w.match_algorithm = 1; // any
        w.match_pattern = "rechnung invoice".into();
        assert!(w.fires(Some("a.pdf"), "Ihre Rechnung Nr. 4"));
        assert!(!w.fires(Some("a.pdf"), "Lieferschein"));
        assert!(
            !w.fires(Some("a.png"), "Rechnung"),
            "both filters must hold"
        );
        w.enabled = false;
        assert!(!w.fires(Some("a.pdf"), "Rechnung"));
    }

    /// Firing workflows run in sort order, then id; non-firing ones contribute
    /// nothing.
    /// Disable: drop the sort, or include non-firing workflows.
    #[cfg(feature = "matching")]
    #[test]
    fn actions_come_in_run_order() {
        let a = row(1, 5, vec![WorkflowAction::Assign(MetaKind::Tag, 1)]);
        let b = row(2, 0, vec![WorkflowAction::Assign(MetaKind::Tag, 2)]);
        let mut c = row(3, 0, vec![WorkflowAction::Assign(MetaKind::Tag, 3)]);
        c.filename_filter = Some("*.png".into());
        let got = workflow_actions(&[a, b, c], Some("x.pdf"), "");
        assert_eq!(
            got,
            vec![
                WorkflowAction::Assign(MetaKind::Tag, 2),
                WorkflowAction::Assign(MetaKind::Tag, 1)
            ]
        );
    }

    /// A stored workflow reads back; its name must be unique; its actions must
    /// name live definitions; toggling and deleting work by id.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_workflow_round_trips_and_is_checked() {
        let (_d, s) = fresh().await;
        let tag = s
            .create_definition(MetaKind::Tag, "Rechnung", 1)
            .await
            .expect("tag")
            .definition_id;
        let mut w = new(
            "  Invoices ",
            vec![WorkflowAction::Assign(MetaKind::Tag, tag)],
        );
        w.filename_filter = Some(" *.pdf ".into());
        let got = s.add_workflow(&w, 7).await.expect("add");
        assert_eq!(got.name, "Invoices");
        assert_eq!(got.filename_filter.as_deref(), Some("*.pdf"));
        assert_eq!(s.workflows().await.expect("list"), vec![got.clone()]);
        assert!(matches!(
            s.add_workflow(&new("invoices", w.actions.clone()), 8).await,
            Err(MetaError::InvalidWorkflow(_))
        ));
        assert!(matches!(
            s.add_workflow(
                &new("other", vec![WorkflowAction::Assign(MetaKind::Tag, 999)]),
                8
            )
            .await,
            Err(MetaError::UnknownDefinition { .. })
        ));
        assert!(matches!(
            s.add_workflow(&new("empty", Vec::new()), 8).await,
            Err(MetaError::InvalidWorkflow(_))
        ));
        let mut auto = new("auto", w.actions.clone());
        auto.match_algorithm = 6;
        assert!(matches!(
            s.add_workflow(&auto, 8).await,
            Err(MetaError::InvalidWorkflow(_))
        ));
        assert!(s
            .set_workflow_enabled(got.workflow_id, got.created_ms, false)
            .await
            .expect("toggle"));
        assert!(
            !s.workflow(got.workflow_id)
                .await
                .expect("get")
                .expect("row")
                .enabled
        );
        assert!(!s.set_workflow_enabled(99, 7, true).await.expect("toggle"));
        assert!(s
            .delete_workflow(got.workflow_id, got.created_ms)
            .await
            .expect("delete"));
        assert!(!s
            .delete_workflow(got.workflow_id, got.created_ms)
            .await
            .expect("delete"));
        assert_eq!(s.workflows().await.expect("list"), Vec::new());
    }

    /// Export carries workflows; import writes them back; a held retry does
    /// not, so a workflow deleted locally stays deleted.
    /// Disable: import workflows on the held path too.
    #[tokio::test(flavor = "multi_thread")]
    async fn workflows_survive_export_but_not_a_held_retry() {
        let (_a, src) = fresh().await;
        let tag = src
            .create_definition(MetaKind::Tag, "T", 1)
            .await
            .expect("tag")
            .definition_id;
        src.add_workflow(
            &new("W", vec![WorkflowAction::Remove(MetaKind::Tag, tag)]),
            2,
        )
        .await
        .expect("add");
        let snap = src.export().await.expect("export");
        assert_eq!(snap.workflows.len(), 1);
        let (_b, dst) = fresh().await;
        dst.import_held(
            &snap,
            &HashSet::new(),
            &crate::archive_meta::ImportRejections::default(),
        )
        .await
        .expect("held");
        assert_eq!(dst.workflows().await.expect("list"), Vec::new());
        dst.import(&snap, &HashSet::new()).await.expect("import");
        assert_eq!(dst.workflows().await.expect("list"), snap.workflows);
    }

    /// A workflow deleted and recreated in the same millisecond gets a new id,
    /// so a form loaded before the delete reaches nothing; an import does not
    /// bring the deleted id back. Disable: allocate ids from live rows only,
    /// or let import write over a deleted id.
    #[tokio::test(flavor = "multi_thread")]
    async fn deleted_ids_are_never_reused() {
        let (_d, s) = fresh().await;
        let tag = s
            .create_definition(MetaKind::Tag, "T", 1)
            .await
            .expect("tag")
            .definition_id;
        let w = new("W", vec![WorkflowAction::Assign(MetaKind::Tag, tag)]);
        let old = s.add_workflow(&w, 5).await.expect("add");
        assert!(s
            .delete_workflow(old.workflow_id, old.created_ms)
            .await
            .expect("delete"));
        let new_row = s.add_workflow(&w, 5).await.expect("re-add");
        assert_ne!(new_row.workflow_id, old.workflow_id);
        assert!(!s
            .set_workflow_enabled(old.workflow_id, old.created_ms, false)
            .await
            .expect("stale toggle"));
        assert!(!s
            .delete_workflow(old.workflow_id, old.created_ms)
            .await
            .expect("stale delete"));
        assert_eq!(s.workflows().await.expect("list"), vec![new_row.clone()]);
        let snap = crate::archive_meta::MetaSnapshot {
            definitions: s.definitions().await.expect("defs"),
            workflows: vec![WorkflowRow {
                name: "Revived".into(),
                ..old.clone()
            }],
            ..Default::default()
        };
        s.import(&snap, &HashSet::new()).await.expect("import");
        assert_eq!(s.workflows().await.expect("list"), vec![new_row]);
        assert_eq!(s.workflow(old.workflow_id).await.expect("get"), None);
    }

    /// A workflow naming a definition retired after it was made survives
    /// export and import whole; one naming a missing definition does not.
    /// Disable: require live definitions on import too.
    #[tokio::test(flavor = "multi_thread")]
    async fn import_keeps_workflows_naming_retired_definitions() {
        let (_a, src) = fresh().await;
        let a = src
            .create_definition(MetaKind::Tag, "A", 1)
            .await
            .expect("tag")
            .definition_id;
        let b = src
            .create_definition(MetaKind::Tag, "B", 1)
            .await
            .expect("tag")
            .definition_id;
        let w = src
            .add_workflow(
                &new(
                    "Swap",
                    vec![
                        WorkflowAction::Remove(MetaKind::Tag, a),
                        WorkflowAction::Assign(MetaKind::Tag, b),
                    ],
                ),
                2,
            )
            .await
            .expect("add");
        src.retire_definition(MetaKind::Tag, a)
            .await
            .expect("retire");
        let mut snap = src.export().await.expect("export");
        snap.workflows.push(WorkflowRow {
            name: "Missing".into(),
            ..row_of(
                w.workflow_id + 1,
                vec![WorkflowAction::Assign(MetaKind::Tag, 999)],
            )
        });
        let (_b, dst) = fresh().await;
        dst.import(&snap, &HashSet::new()).await.expect("import");
        assert_eq!(dst.workflows().await.expect("list"), vec![w]);
    }

    /// A restore into a fresh archive keeps the deleted ids reserved: a
    /// workflow created there at the deleted one's millisecond gets a new id,
    /// and both stale actions reach nothing. Disable: leave
    /// `deleted_workflow_ids` out of the export, or do not write them back.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_restore_keeps_deleted_ids_reserved() {
        let (_a, src) = fresh().await;
        let tag = src
            .create_definition(MetaKind::Tag, "T", 1)
            .await
            .expect("tag")
            .definition_id;
        let w = new("W", vec![WorkflowAction::Assign(MetaKind::Tag, tag)]);
        let old = src.add_workflow(&w, 5).await.expect("add");
        assert!(src
            .delete_workflow(old.workflow_id, old.created_ms)
            .await
            .expect("delete"));
        let snap = src.export().await.expect("export");
        assert_eq!(snap.deleted_workflow_ids, vec![old.workflow_id]);

        let (_b, dst) = fresh().await;
        dst.import(&snap, &HashSet::new()).await.expect("import");
        let new_row = dst.add_workflow(&w, 5).await.expect("add");
        assert_ne!(new_row.workflow_id, old.workflow_id);
        assert!(!dst
            .set_workflow_enabled(old.workflow_id, old.created_ms, false)
            .await
            .expect("stale toggle"));
        assert!(!dst
            .delete_workflow(old.workflow_id, old.created_ms)
            .await
            .expect("stale delete"));
        assert_eq!(dst.workflows().await.expect("list"), vec![new_row]);
        assert_eq!(
            dst.export().await.expect("export").deleted_workflow_ids,
            vec![old.workflow_id]
        );
    }

    /// Name clashes are decided before anything is written, so importing
    /// twice gives the same result. Locally (1, Old) and (2, Taken); the
    /// snapshot replaces both with (1, Taken) and (2, Free), which clash with
    /// nothing that stays. Disable: decide each row against the names
    /// written so far.
    #[tokio::test(flavor = "multi_thread")]
    async fn importing_twice_decides_names_the_same() {
        let (_d, s) = fresh().await;
        let tag = s
            .create_definition(MetaKind::Tag, "T", 1)
            .await
            .expect("tag")
            .definition_id;
        let actions = vec![WorkflowAction::Assign(MetaKind::Tag, tag)];
        let one = s
            .add_workflow(&new("Old", actions.clone()), 2)
            .await
            .expect("add");
        let two = s
            .add_workflow(&new("Taken", actions.clone()), 3)
            .await
            .expect("add");
        let mut snap = crate::archive_meta::MetaSnapshot {
            definitions: s.definitions().await.expect("defs"),
            ..Default::default()
        };
        snap.workflows.push(WorkflowRow {
            name: "Taken".into(),
            ..one.clone()
        });
        snap.workflows.push(WorkflowRow {
            name: "Free".into(),
            ..two.clone()
        });
        let names = |rows: Vec<WorkflowRow>| -> Vec<(u32, String)> {
            rows.into_iter().map(|w| (w.workflow_id, w.name)).collect()
        };
        s.import(&snap, &HashSet::new()).await.expect("import");
        let first = names(s.workflows().await.expect("list"));
        assert_eq!(
            first,
            vec![
                (one.workflow_id, "Taken".into()),
                (two.workflow_id, "Free".into())
            ]
        );
        s.import(&snap, &HashSet::new()).await.expect("again");
        assert_eq!(names(s.workflows().await.expect("list")), first);
    }

    /// Workflows that trade names in an import are written in one commit,
    /// so no version of the table holds two workflows with one name.
    /// Disable: upsert the accepted rows one at a time.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_name_swap_is_written_in_one_commit() {
        let (_d, s) = fresh().await;
        let tag = s
            .create_definition(MetaKind::Tag, "T", 1)
            .await
            .expect("tag")
            .definition_id;
        let actions = vec![WorkflowAction::Assign(MetaKind::Tag, tag)];
        let one = s
            .add_workflow(&new("A", actions.clone()), 2)
            .await
            .expect("add");
        let two = s
            .add_workflow(&new("B", actions.clone()), 3)
            .await
            .expect("add");
        let mut snap = crate::archive_meta::MetaSnapshot {
            definitions: s.definitions().await.expect("defs"),
            ..Default::default()
        };
        snap.workflows.push(WorkflowRow {
            name: "B".into(),
            ..one.clone()
        });
        snap.workflows.push(WorkflowRow {
            name: "A".into(),
            ..two.clone()
        });
        let before = s.workflows.version().await.expect("version");
        s.import(&snap, &HashSet::new()).await.expect("import");
        let after = s.workflows.version().await.expect("version");
        assert_eq!(after - before, 1, "one commit for the whole batch");
        let names: Vec<(u32, String)> = s
            .workflows()
            .await
            .expect("list")
            .into_iter()
            .map(|w| (w.workflow_id, w.name))
            .collect();
        assert_eq!(
            names,
            vec![(one.workflow_id, "B".into()), (two.workflow_id, "A".into())]
        );
    }

    /// Import skips a workflow `add_workflow` would refuse, and the id after
    /// the largest possible one is an error, not a wrap. Disable: import
    /// every row as given, or allocate `m + 1`.
    #[tokio::test(flavor = "multi_thread")]
    async fn import_checks_rows_and_ids_do_not_wrap() {
        let (_d, s) = fresh().await;
        let tag = s
            .create_definition(MetaKind::Tag, "T", 1)
            .await
            .expect("tag")
            .definition_id;
        let ok = |id: u32, name: &str| WorkflowRow {
            name: name.into(),
            ..row_of(id, vec![WorkflowAction::Assign(MetaKind::Tag, tag)])
        };
        let mut snap = crate::archive_meta::MetaSnapshot {
            definitions: s.definitions().await.expect("defs"),
            ..Default::default()
        };
        let mut auto = ok(1, "auto");
        auto.match_algorithm = 6;
        snap.workflows.push(auto);
        snap.workflows.push(WorkflowRow {
            actions: Vec::new(),
            ..ok(2, "empty")
        });
        snap.workflows.push(WorkflowRow {
            actions: vec![WorkflowAction::Assign(MetaKind::Tag, 999)],
            ..ok(3, "missing")
        });
        snap.workflows.push(ok(4, " Kept "));
        snap.workflows.push(ok(5, "kept"));
        snap.workflows.push(ok(u32::MAX, "last"));
        s.import(&snap, &HashSet::new()).await.expect("import");
        let got: Vec<(u32, String)> = s
            .workflows()
            .await
            .expect("list")
            .into_iter()
            .map(|w| (w.workflow_id, w.name))
            .collect();
        assert_eq!(got, vec![(4, "Kept".into()), (u32::MAX, "last".into())]);
        assert!(matches!(
            s.add_workflow(
                &new("next", vec![WorkflowAction::Assign(MetaKind::Tag, tag)]),
                9
            )
            .await,
            Err(MetaError::InvalidWorkflow(_))
        ));
    }
}
