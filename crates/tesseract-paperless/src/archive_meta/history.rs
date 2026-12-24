//! Document history: what was done to a document, when and by whom, as
//! paperless-ngx's History tab shows it.
//!
//! Append-only. A row is never changed; rows go only with their document
//! ([`MetaStore::forget_document`], [`MetaStore::reconcile`]). The web layer
//! writes a row after each change it makes, so the history lists what the
//! archive did, not what was asked of it.

use std::collections::HashSet;
use std::sync::Arc;

use arrow_array::{Array, Int64Array, RecordBatch, StringArray, UInt64Array};
use arrow_schema::{DataType, Field, Schema, SchemaRef};

use super::{col, collect, delete_hashes, sql_quote, typed, upsert, MetaStore};
use crate::store::StoreError;

/// History table name: one row per recorded change.
pub const HISTORY_TABLE: &str = "history";

/// Longest detail text kept, in characters; longer text is cut.
pub const MAX_HISTORY_DETAIL_CHARS: usize = 512;

const ENTRY_ID: &str = "entry_id";
const AT_MS: &str = "at_ms";
const ACTOR: &str = "actor";
const ACTION: &str = "action";
const DETAIL: &str = "detail";

/// What happened to a document.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HistoryAction {
    /// The document entered the archive.
    Created,
    /// Title, created day or ASN were set.
    DetailsChanged,
    /// A correspondent, document type or tag was assigned by hand.
    Assigned,
    /// A correspondent, document type or tag was removed.
    Unassigned,
    /// An AUTO suggestion was accepted.
    SuggestionAccepted,
    /// The document was marked reviewed.
    Reviewed,
    /// The reviewed mark was cleared.
    Unreviewed,
    /// The customer was set or cleared.
    CustomerChanged,
    /// A note was added.
    NoteAdded,
    /// A note was deleted.
    NoteDeleted,
    /// The document was moved to the trash.
    Trashed,
    /// The document was taken out of the trash.
    Restored,
    /// The document's text was read again from its original.
    ReadAgain,
}

impl HistoryAction {
    const ALL: [Self; 13] = [
        Self::Created,
        Self::DetailsChanged,
        Self::Assigned,
        Self::Unassigned,
        Self::SuggestionAccepted,
        Self::Reviewed,
        Self::Unreviewed,
        Self::CustomerChanged,
        Self::NoteAdded,
        Self::NoteDeleted,
        Self::Trashed,
        Self::Restored,
        Self::ReadAgain,
    ];

    /// The stored spelling.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Created => "created",
            Self::DetailsChanged => "details",
            Self::Assigned => "assigned",
            Self::Unassigned => "unassigned",
            Self::SuggestionAccepted => "accepted",
            Self::Reviewed => "reviewed",
            Self::Unreviewed => "unreviewed",
            Self::CustomerChanged => "customer",
            Self::NoteAdded => "note_added",
            Self::NoteDeleted => "note_deleted",
            Self::Trashed => "trashed",
            Self::Restored => "restored",
            Self::ReadAgain => "read_again",
        }
    }

    /// Inverse of [`Self::as_str`]; `None` for anything else.
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|a| a.as_str() == s)
    }
}

/// One recorded change.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HistoryRow {
    /// Unique within its document: `max(largest id on the document + 1,
    /// at_ms * 1000)`, assigned under the write lock.
    pub entry_id: u64,
    /// Hex `content_sha256` of the document.
    pub content_sha256_hex: String,
    /// When, milliseconds since the Unix epoch.
    pub at_ms: i64,
    /// Who (the caller's subject), `None` when sign-in is off.
    pub actor: Option<String>,
    /// What.
    pub action: HistoryAction,
    /// The change in words (the new value, the definition's name), at most
    /// [`MAX_HISTORY_DETAIL_CHARS`] characters; may be empty.
    pub detail: String,
}

/// A change to record, before it has an id.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HistoryEvent<'a> {
    /// The document.
    pub hash: &'a str,
    /// Who, `None` when sign-in is off.
    pub actor: Option<&'a str>,
    /// What.
    pub action: HistoryAction,
    /// The change in words; cut to [`MAX_HISTORY_DETAIL_CHARS`].
    pub detail: &'a str,
}

pub(super) fn history_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new(ENTRY_ID, DataType::UInt64, false),
        Field::new(col::HASH, DataType::Utf8, false),
        Field::new(AT_MS, DataType::Int64, false),
        Field::new(ACTOR, DataType::Utf8, true),
        Field::new(ACTION, DataType::Utf8, false),
        Field::new(DETAIL, DataType::Utf8, false),
    ]))
}

fn history_batch(rows: &[HistoryRow]) -> Result<RecordBatch, StoreError> {
    RecordBatch::try_new(
        history_schema(),
        vec![
            Arc::new(UInt64Array::from_iter_values(
                rows.iter().map(|r| r.entry_id),
            )),
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|r| r.content_sha256_hex.as_str()),
            )),
            Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.at_ms))),
            Arc::new(StringArray::from(
                rows.iter().map(|r| r.actor.as_deref()).collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|r| r.action.as_str()),
            )),
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|r| r.detail.as_str()),
            )),
        ],
    )
    .map_err(|_| StoreError::Malformed("history batch assembly"))
}

fn history_from_batches(batches: &[RecordBatch]) -> Result<Vec<HistoryRow>, StoreError> {
    let mut out = Vec::new();
    for batch in batches {
        let id = typed::<UInt64Array>(batch, ENTRY_ID)?;
        let hash = typed::<StringArray>(batch, col::HASH)?;
        let at = typed::<Int64Array>(batch, AT_MS)?;
        let actor = typed::<StringArray>(batch, ACTOR)?;
        let action = typed::<StringArray>(batch, ACTION)?;
        let detail = typed::<StringArray>(batch, DETAIL)?;
        for i in 0..batch.num_rows() {
            out.push(HistoryRow {
                entry_id: id.value(i),
                content_sha256_hex: hash.value(i).to_string(),
                at_ms: at.value(i),
                actor: (!actor.is_null(i)).then(|| actor.value(i).to_string()),
                action: HistoryAction::parse(action.value(i))
                    .ok_or(StoreError::Malformed(ACTION))?,
                detail: detail.value(i).to_string(),
            });
        }
    }
    Ok(out)
}

/// `detail` cut to [`MAX_HISTORY_DETAIL_CHARS`] characters.
fn clip(detail: &str) -> String {
    detail.chars().take(MAX_HISTORY_DETAIL_CHARS).collect()
}

impl MetaStore {
    /// Record changes, one row each, in one write. Several events for one
    /// document get increasing ids in the order given.
    ///
    /// # Errors
    /// [`StoreError::Db`] on a read or write failure.
    pub async fn record_history(
        &self,
        events: &[HistoryEvent<'_>],
        now_ms: i64,
    ) -> Result<(), StoreError> {
        if events.is_empty() {
            return Ok(());
        }
        let _write = self.writes.lock().await;
        let floor = u64::try_from(now_ms).unwrap_or(0).saturating_mul(1000);
        let mut next: std::collections::HashMap<&str, u64> = std::collections::HashMap::new();
        let mut rows = Vec::with_capacity(events.len());
        for e in events {
            let id = if let Some(&n) = next.get(e.hash) {
                n
            } else {
                let max = self
                    .history_for(e.hash)
                    .await?
                    .into_iter()
                    .map(|r| r.entry_id)
                    .max();
                let after = match max {
                    None => 0,
                    Some(m) => m
                        .checked_add(1)
                        .ok_or(StoreError::Malformed("entry_id overflow"))?,
                };
                after.max(floor)
            };
            next.insert(e.hash, id + 1);
            rows.push(HistoryRow {
                entry_id: id,
                content_sha256_hex: e.hash.to_string(),
                at_ms: now_ms,
                actor: e.actor.map(str::to_string),
                action: e.action,
                detail: clip(e.detail),
            });
        }
        upsert(
            &self.history,
            &[col::HASH, ENTRY_ID],
            history_batch(&rows)?,
            history_schema(),
        )
        .await
    }

    /// A document's history, newest first (by time, then id).
    ///
    /// # Errors
    /// As [`Self::definitions`].
    pub async fn history_for(&self, hash: &str) -> Result<Vec<HistoryRow>, StoreError> {
        let predicate = format!("{} = '{}'", col::HASH, sql_quote(hash));
        let batches = collect(&self.history, Some(predicate)).await?;
        let mut rows = history_from_batches(&batches)?;
        sort_newest_first(&mut rows);
        Ok(rows)
    }

    /// Every history row, by document then id.
    ///
    /// # Errors
    /// As [`Self::definitions`].
    pub async fn all_history(&self) -> Result<Vec<HistoryRow>, StoreError> {
        let batches = collect(&self.history, None).await?;
        let mut rows = history_from_batches(&batches)?;
        rows.sort_by(|a, b| {
            a.content_sha256_hex
                .cmp(&b.content_sha256_hex)
                .then_with(|| a.entry_id.cmp(&b.entry_id))
        });
        Ok(rows)
    }

    /// Remove the history of the documents in `dead`, under the caller's
    /// write lock (part of [`Self::reconcile`]).
    pub(super) async fn drop_history_locked(&self, dead: &HashSet<&str>) -> Result<(), StoreError> {
        delete_hashes(&self.history, dead).await
    }

    /// Write history rows back, under the caller's write lock (part of
    /// [`Self::import`]). Rows of documents not in `live_hashes` are skipped,
    /// and a detail over the limit is cut. Upserts on (document, id), so
    /// importing twice changes nothing.
    pub(super) async fn import_history_locked(
        &self,
        rows: &[HistoryRow],
        live_hashes: &HashSet<String>,
    ) -> Result<(), StoreError> {
        let keep: Vec<HistoryRow> = rows
            .iter()
            .filter(|r| live_hashes.contains(&r.content_sha256_hex))
            .map(|r| HistoryRow {
                detail: clip(&r.detail),
                ..r.clone()
            })
            .collect();
        for chunk in keep.chunks(500) {
            upsert(
                &self.history,
                &[col::HASH, ENTRY_ID],
                history_batch(chunk)?,
                history_schema(),
            )
            .await?;
        }
        Ok(())
    }
}

fn sort_newest_first(rows: &mut [HistoryRow]) {
    rows.sort_by(|a, b| {
        b.at_ms
            .cmp(&a.at_ms)
            .then_with(|| b.entry_id.cmp(&a.entry_id))
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn fresh() -> (tempfile::TempDir, MetaStore) {
        let dir = tempfile::tempdir().expect("tmpdir");
        let uri = dir.path().to_string_lossy().to_string();
        let db = lancedb::connect(&uri).execute().await.expect("connect");
        (dir, MetaStore::open(&db).await.expect("open"))
    }

    fn set(hashes: &[&str]) -> HashSet<String> {
        hashes.iter().map(|h| (*h).to_string()).collect()
    }

    fn ev<'a>(hash: &'a str, action: HistoryAction, detail: &'a str) -> HistoryEvent<'a> {
        HistoryEvent {
            hash,
            actor: Some("u"),
            action,
            detail,
        }
    }

    /// Every action round-trips through its stored spelling, and the
    /// spellings are distinct.
    #[test]
    fn every_action_round_trips() {
        let mut seen = HashSet::new();
        for a in HistoryAction::ALL {
            assert_eq!(HistoryAction::parse(a.as_str()), Some(a));
            assert!(seen.insert(a.as_str()), "{} twice", a.as_str());
        }
        assert_eq!(HistoryAction::parse("deleted"), None);
    }

    /// Rows read back newest first; two events for one document in one call
    /// keep their order through increasing ids; other documents are apart.
    /// Disable: give every event the same id (the second overwrites the first).
    #[tokio::test(flavor = "multi_thread")]
    async fn history_reads_back_newest_first() {
        let (_d, s) = fresh().await;
        s.record_history(&[ev("h1", HistoryAction::Created, "a.pdf")], 10)
            .await
            .expect("first");
        s.record_history(
            &[
                ev("h1", HistoryAction::Assigned, "tag: Strom"),
                ev("h1", HistoryAction::Reviewed, ""),
                ev("h2", HistoryAction::Created, "b.pdf"),
            ],
            20,
        )
        .await
        .expect("second");
        let got: Vec<HistoryAction> = s
            .history_for("h1")
            .await
            .expect("h1")
            .into_iter()
            .map(|r| r.action)
            .collect();
        assert_eq!(
            got,
            vec![
                HistoryAction::Reviewed,
                HistoryAction::Assigned,
                HistoryAction::Created
            ]
        );
        assert_eq!(s.history_for("h2").await.expect("h2").len(), 1);
        assert_eq!(s.all_history().await.expect("all").len(), 4);
    }

    /// A row written later in the same millisecond, or with the clock behind,
    /// never takes an existing id.
    #[tokio::test(flavor = "multi_thread")]
    async fn ids_never_collide_on_one_document() {
        let (_d, s) = fresh().await;
        s.record_history(&[ev("h1", HistoryAction::Created, "")], 50)
            .await
            .expect("first");
        s.record_history(&[ev("h1", HistoryAction::Reviewed, "")], 40)
            .await
            .expect("clock behind");
        s.record_history(&[ev("h1", HistoryAction::Unreviewed, "")], 50)
            .await
            .expect("same ms");
        let ids: HashSet<u64> = s
            .history_for("h1")
            .await
            .expect("h1")
            .into_iter()
            .map(|r| r.entry_id)
            .collect();
        assert_eq!(ids.len(), 3);
    }

    /// A long detail is cut, not refused.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_long_detail_is_cut() {
        let (_d, s) = fresh().await;
        let long = "x".repeat(MAX_HISTORY_DETAIL_CHARS + 10);
        s.record_history(&[ev("h1", HistoryAction::DetailsChanged, &long)], 1)
            .await
            .expect("record");
        let row = &s.history_for("h1").await.expect("h1")[0];
        assert_eq!(row.detail.chars().count(), MAX_HISTORY_DETAIL_CHARS);
    }

    /// Forgetting or reconciling a document away drops its history; a live
    /// document keeps its own.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_gone_document_loses_its_history() {
        let (_d, s) = fresh().await;
        s.record_history(
            &[
                ev("h1", HistoryAction::Created, ""),
                ev("h2", HistoryAction::Created, ""),
                ev("h3", HistoryAction::Created, ""),
            ],
            1,
        )
        .await
        .expect("record");
        s.forget_document("h1").await.expect("forget");
        assert_eq!(s.history_for("h1").await.expect("h1"), Vec::new());
        s.reconcile(&set(&["h3"])).await.expect("reconcile");
        assert_eq!(s.history_for("h2").await.expect("h2"), Vec::new());
        assert_eq!(s.history_for("h3").await.expect("h3").len(), 1);
    }

    /// Export carries the history; import restores that of live documents only
    /// and is idempotent.
    #[tokio::test(flavor = "multi_thread")]
    async fn history_survives_export_and_import() {
        let (_a, src) = fresh().await;
        src.record_history(
            &[
                ev("h1", HistoryAction::Created, "a"),
                ev("h1", HistoryAction::NoteAdded, "b"),
                ev("h2", HistoryAction::Created, "c"),
            ],
            7,
        )
        .await
        .expect("record");
        let snap = src.export().await.expect("export");
        assert_eq!(snap.history.len(), 3);
        let (_b, dst) = fresh().await;
        dst.import(&snap, &set(&["h1"])).await.expect("import");
        dst.import(&snap, &set(&["h1"])).await.expect("again");
        assert_eq!(
            dst.all_history().await.expect("all"),
            src.history_for("h1")
                .await
                .expect("h1")
                .into_iter()
                .rev()
                .collect::<Vec<_>>()
        );
    }
}
