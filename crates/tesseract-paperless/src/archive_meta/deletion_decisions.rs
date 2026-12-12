//! Deletion decisions: the record that allows a document to be deleted inside
//! its retention period (report-rs `RPT-DOCSTORE-1`, A3, O-4).
//!
//! A collection's retention period comes from the customer policy, per mode
//! (production, kiosk). Deleting a document for good inside that period needs
//! a decision on record: who (the caller's subject and the role grants they
//! acted under), when, which kind, and why. Two kinds exist:
//!
//! - an early deletion, recorded by someone who may change the document (for a
//!   contract, its customer's service manager);
//! - a migration override, recorded by an admin who may change the whole
//!   collection.
//!
//! # A decision outlives its document
//!
//! The record is what proves the deletion was decided, so it is kept after the
//! document is gone: [`MetaStore::forget_document`] and
//! [`MetaStore::reconcile`] never touch this table, and the export and import
//! carry every row, whether or not its document still exists. A row also keeps
//! what identifies the document once its own row is gone (collection,
//! customer, filename). Rows are never changed or removed.

use std::sync::Arc;

use arrow_array::{Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema, SchemaRef};

use super::{col, collect, sql_quote, typed, upsert, Collection, MetaStore};
use crate::store::StoreError;

/// Deletion decisions table name: one row per recorded decision.
pub const DELETION_DECISIONS_TABLE: &str = "deletion_decisions";

/// Most characters a decision's reason keeps.
pub const MAX_DECISION_REASON_CHARS: usize = 2000;

const KIND: &str = "kind";
const COLLECTION: &str = "collection";
const CUSTOMER: &str = "customer";
const FILENAME: &str = "filename";
const ACTOR: &str = "actor";
const ROLES: &str = "roles";
const REASON: &str = "reason";
const DECIDED_AT: &str = "decided_at_unix_ms";

/// What a decision allows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DecisionKind {
    /// Delete this document before its retention period ends.
    EarlyDeletion,
    /// An admin's override of the retention period, for a migration.
    MigrationOverride,
}

impl DecisionKind {
    /// Every kind, in a fixed order.
    pub const ALL: [DecisionKind; 2] =
        [DecisionKind::EarlyDeletion, DecisionKind::MigrationOverride];

    /// The stored and wire spelling.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::EarlyDeletion => "early_deletion",
            Self::MigrationOverride => "migration_override",
        }
    }

    /// The kind spelled `s`, or `None` for anything else.
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|k| k.as_str() == s)
    }
}

/// One recorded decision.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct DeletionDecisionRow {
    /// The document the decision is about.
    pub content_sha256_hex: String,
    /// The kind's spelling ([`DecisionKind::parse`]); a spelling this build
    /// does not know is kept but allows nothing.
    pub kind: String,
    /// The document's collection when the decision was recorded.
    pub collection: String,
    /// The document's customer then, if it had one.
    pub customer: Option<String>,
    /// The document's filename then, if it had one.
    pub filename: Option<String>,
    /// Who decided: the caller's subject (`oidc:<sub>`).
    pub actor: String,
    /// The role grants the caller acted under, as `org:role_key`, comma-separated.
    pub roles: String,
    /// Why.
    pub reason: String,
    /// When, milliseconds since the Unix epoch.
    pub decided_at_unix_ms: i64,
}

impl DeletionDecisionRow {
    /// The decision's kind, if this build knows it.
    #[must_use]
    pub fn decision_kind(&self) -> Option<DecisionKind> {
        DecisionKind::parse(&self.kind)
    }
}

pub(super) fn deletion_decisions_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new(col::HASH, DataType::Utf8, false),
        Field::new(KIND, DataType::Utf8, false),
        Field::new(COLLECTION, DataType::Utf8, false),
        Field::new(CUSTOMER, DataType::Utf8, true),
        Field::new(FILENAME, DataType::Utf8, true),
        Field::new(ACTOR, DataType::Utf8, false),
        Field::new(ROLES, DataType::Utf8, false),
        Field::new(REASON, DataType::Utf8, false),
        Field::new(DECIDED_AT, DataType::Int64, false),
    ]))
}

fn decisions_from_batches(batches: &[RecordBatch]) -> Result<Vec<DeletionDecisionRow>, StoreError> {
    let mut out = Vec::new();
    for batch in batches {
        let hash = typed::<StringArray>(batch, col::HASH)?;
        let kind = typed::<StringArray>(batch, KIND)?;
        let collection = typed::<StringArray>(batch, COLLECTION)?;
        let customer = typed::<StringArray>(batch, CUSTOMER)?;
        let filename = typed::<StringArray>(batch, FILENAME)?;
        let actor = typed::<StringArray>(batch, ACTOR)?;
        let roles = typed::<StringArray>(batch, ROLES)?;
        let reason = typed::<StringArray>(batch, REASON)?;
        let at = typed::<Int64Array>(batch, DECIDED_AT)?;
        let opt = |a: &StringArray, i: usize| (!a.is_null(i)).then(|| a.value(i).to_string());
        for i in 0..batch.num_rows() {
            out.push(DeletionDecisionRow {
                content_sha256_hex: hash.value(i).to_string(),
                kind: kind.value(i).to_string(),
                collection: collection.value(i).to_string(),
                customer: opt(customer, i),
                filename: opt(filename, i),
                actor: actor.value(i).to_string(),
                roles: roles.value(i).to_string(),
                reason: reason.value(i).to_string(),
                decided_at_unix_ms: at.value(i),
            });
        }
    }
    Ok(out)
}

fn decision_batch(r: &DeletionDecisionRow) -> Result<RecordBatch, StoreError> {
    RecordBatch::try_new(
        deletion_decisions_schema(),
        vec![
            Arc::new(StringArray::from(vec![r.content_sha256_hex.as_str()])),
            Arc::new(StringArray::from(vec![r.kind.as_str()])),
            Arc::new(StringArray::from(vec![r.collection.as_str()])),
            Arc::new(StringArray::from(vec![r.customer.as_deref()])),
            Arc::new(StringArray::from(vec![r.filename.as_deref()])),
            Arc::new(StringArray::from(vec![r.actor.as_str()])),
            Arc::new(StringArray::from(vec![r.roles.as_str()])),
            Arc::new(StringArray::from(vec![r.reason.as_str()])),
            Arc::new(Int64Array::from(vec![r.decided_at_unix_ms])),
        ],
    )
    .map_err(|_| StoreError::Malformed("deletion decisions batch assembly"))
}

/// The upsert key: a row is never changed, so a second write with the same
/// document, kind, actor and moment is the same decision.
const KEY: [&str; 4] = [col::HASH, KIND, ACTOR, DECIDED_AT];

impl MetaStore {
    /// Record a decision. The caller has checked who may record it.
    ///
    /// # Errors
    /// [`StoreError::Malformed`] for an empty actor or reason or a reason over
    /// [`MAX_DECISION_REASON_CHARS`]; otherwise [`StoreError::Db`].
    #[allow(clippy::too_many_arguments)]
    pub async fn record_deletion_decision(
        &self,
        hash: &str,
        kind: DecisionKind,
        collection: Collection,
        customer: Option<&str>,
        filename: Option<&str>,
        actor: &str,
        roles: &str,
        reason: &str,
        now_ms: i64,
    ) -> Result<DeletionDecisionRow, StoreError> {
        let reason = reason.trim();
        if actor.trim().is_empty() || reason.is_empty() {
            return Err(StoreError::Malformed(
                "a decision needs an actor and a reason",
            ));
        }
        if reason.chars().count() > MAX_DECISION_REASON_CHARS {
            return Err(StoreError::Malformed(
                "the reason of a decision is too long",
            ));
        }
        let row = DeletionDecisionRow {
            content_sha256_hex: hash.to_string(),
            kind: kind.as_str().to_string(),
            collection: collection.as_str().to_string(),
            customer: customer.map(str::to_string),
            filename: filename.map(str::to_string),
            actor: actor.to_string(),
            roles: roles.to_string(),
            reason: reason.to_string(),
            decided_at_unix_ms: now_ms,
        };
        let _write = self.writes.lock().await;
        upsert(
            &self.deletion_decisions,
            &KEY,
            decision_batch(&row)?,
            deletion_decisions_schema(),
        )
        .await?;
        Ok(row)
    }

    /// The decisions recorded for `hash`, oldest first.
    ///
    /// # Errors
    /// [`StoreError::Db`] on a store failure.
    pub async fn deletion_decisions_of(
        &self,
        hash: &str,
    ) -> Result<Vec<DeletionDecisionRow>, StoreError> {
        let predicate = format!("{} = '{}'", col::HASH, sql_quote(hash));
        let mut rows =
            decisions_from_batches(&collect(&self.deletion_decisions, Some(predicate)).await?)?;
        rows.sort_by(|a, b| (a.decided_at_unix_ms, &a.kind).cmp(&(b.decided_at_unix_ms, &b.kind)));
        Ok(rows)
    }

    /// Every decision, sorted (for listing and [`Self::export`]).
    ///
    /// # Errors
    /// [`StoreError::Db`] on a store failure.
    pub async fn all_deletion_decisions(&self) -> Result<Vec<DeletionDecisionRow>, StoreError> {
        let mut rows = decisions_from_batches(&collect(&self.deletion_decisions, None).await?)?;
        rows.sort();
        Ok(rows)
    }

    /// Write decisions back, under the caller's write lock (part of
    /// [`Self::import`]). Every row is kept, its document live or not.
    pub(super) async fn import_deletion_decisions_locked(
        &self,
        rows: &[DeletionDecisionRow],
    ) -> Result<(), StoreError> {
        for r in rows {
            upsert(
                &self.deletion_decisions,
                &KEY,
                decision_batch(r)?,
                deletion_decisions_schema(),
            )
            .await?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    async fn fresh() -> (tempfile::TempDir, MetaStore) {
        let dir = tempfile::tempdir().expect("tmpdir");
        let uri = dir.path().to_string_lossy().to_string();
        let db = lancedb::connect(&uri).execute().await.expect("connect");
        (dir, MetaStore::open(&db).await.expect("open"))
    }

    /// A decision is recorded with who, which kind, why and when; it needs a
    /// reason; it outlives its document (forget and reconcile keep it); export
    /// and import carry it even with its document gone.
    /// Disable: drop the decisions table from `forget_document` or
    /// `reconcile`, or from `export`, or filter its import by live hashes.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_decision_outlives_its_document() {
        let (_d, s) = fresh().await;
        assert!(s
            .record_deletion_decision(
                "h1",
                DecisionKind::EarlyDeletion,
                Collection::Contract,
                Some("K01"),
                Some("c.pdf"),
                "oidc:sm",
                "o1:sm.k01",
                "   ",
                1,
            )
            .await
            .is_err());
        let row = s
            .record_deletion_decision(
                "h1",
                DecisionKind::EarlyDeletion,
                Collection::Contract,
                Some("K01"),
                Some("c.pdf"),
                "oidc:sm",
                "o1:sm.k01",
                " contract ended by mutual agreement ",
                5,
            )
            .await
            .expect("record");
        assert_eq!(row.reason, "contract ended by mutual agreement");
        assert_eq!(row.decision_kind(), Some(DecisionKind::EarlyDeletion));

        s.forget_document("h1").await.expect("forget");
        s.reconcile(&HashSet::new()).await.expect("reconcile");
        let kept = s.deletion_decisions_of("h1").await.expect("read");
        assert_eq!(kept, vec![row.clone()], "kept after the document is gone");

        let snap = s.export().await.expect("export");
        assert_eq!(snap.deletion_decisions, vec![row.clone()]);
        let (_e, dst) = fresh().await;
        dst.import(&snap, &HashSet::new()).await.expect("import");
        assert_eq!(dst.all_deletion_decisions().await.expect("read"), vec![row]);
        assert_eq!(DecisionKind::parse("purge"), None);
    }
}
