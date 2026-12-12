//! Cold-store choices: which cold store a collection's originals go to
//! (report-rs `RPT-DOCSTORE-1`, A3, O-2).
//!
//! The customer policy names the stores each collection may use; an operator
//! or admin picks one of them, and this table records the pick with who made it
//! and when. One row per collection; no row means no choice (the originals
//! stay local, apart from the archive's S3 copy, which copies every document).
//!
//! A choice is a setting, not document metadata: it survives a document's
//! deletion, and a restore brings it back with the saved views, not with a
//! held document's metadata.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::{Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema, SchemaRef};

use super::{collect, sql_quote, typed, upsert, Collection, MetaStore, Tier};
use crate::store::StoreError;

/// Cold choices table name: one row per collection with a choice.
pub const COLD_CHOICES_TABLE: &str = "cold_choices";

const COLLECTION: &str = "collection";
const TIER: &str = "tier";
const CHOSEN_BY: &str = "chosen_by";
const CHOSEN_AT: &str = "chosen_at_unix_ms";

/// One collection's cold store, as chosen.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct ColdChoiceRow {
    /// The collection.
    pub collection: Collection,
    /// The store its originals are copied to.
    pub tier: Tier,
    /// Who chose it (the caller's subject).
    pub chosen_by: String,
    /// When, milliseconds since the Unix epoch.
    pub chosen_at_unix_ms: i64,
}

pub(super) fn cold_choices_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new(COLLECTION, DataType::Utf8, false),
        Field::new(TIER, DataType::Utf8, false),
        Field::new(CHOSEN_BY, DataType::Utf8, false),
        Field::new(CHOSEN_AT, DataType::Int64, false),
    ]))
}

/// The rows of `batches`. A row whose collection or tier this build does not
/// know (written by a newer build) is skipped: it is never misread as another
/// store, and this build acts as if no choice were made.
fn choices_from_batches(batches: &[RecordBatch]) -> Result<Vec<ColdChoiceRow>, StoreError> {
    let mut out = Vec::new();
    for batch in batches {
        let collection = typed::<StringArray>(batch, COLLECTION)?;
        let tier = typed::<StringArray>(batch, TIER)?;
        let by = typed::<StringArray>(batch, CHOSEN_BY)?;
        let at = typed::<Int64Array>(batch, CHOSEN_AT)?;
        for i in 0..batch.num_rows() {
            let (Some(c), Some(t)) = (
                Collection::parse(collection.value(i)),
                Tier::parse(tier.value(i)),
            ) else {
                continue;
            };
            out.push(ColdChoiceRow {
                collection: c,
                tier: t,
                chosen_by: by.value(i).to_string(),
                chosen_at_unix_ms: at.value(i),
            });
        }
    }
    Ok(out)
}

fn choice_batch(r: &ColdChoiceRow) -> Result<RecordBatch, StoreError> {
    RecordBatch::try_new(
        cold_choices_schema(),
        vec![
            Arc::new(StringArray::from(vec![r.collection.as_str()])),
            Arc::new(StringArray::from(vec![r.tier.as_str()])),
            Arc::new(StringArray::from(vec![r.chosen_by.as_str()])),
            Arc::new(Int64Array::from(vec![r.chosen_at_unix_ms])),
        ],
    )
    .map_err(|_| StoreError::Malformed("cold choices batch assembly"))
}

impl MetaStore {
    /// Record `tier` as `collection`'s cold store, chosen by `by`; `None`
    /// clears the choice. The caller has checked the choice against the
    /// policy.
    ///
    /// # Errors
    /// [`StoreError::Db`] on a store failure.
    pub async fn set_cold_choice(
        &self,
        collection: Collection,
        tier: Option<Tier>,
        by: &str,
        now_ms: i64,
    ) -> Result<(), StoreError> {
        let _write = self.writes.lock().await;
        let Some(tier) = tier else {
            let predicate = format!("{COLLECTION} = '{}'", sql_quote(collection.as_str()));
            self.cold_choices.delete(&predicate).await?;
            return Ok(());
        };
        upsert(
            &self.cold_choices,
            &[COLLECTION],
            choice_batch(&ColdChoiceRow {
                collection,
                tier,
                chosen_by: by.to_string(),
                chosen_at_unix_ms: now_ms,
            })?,
            cold_choices_schema(),
        )
        .await
    }

    /// Every collection's choice.
    ///
    /// # Errors
    /// [`StoreError::Db`] on a store failure.
    pub async fn cold_choices(&self) -> Result<HashMap<Collection, ColdChoiceRow>, StoreError> {
        Ok(self
            .all_cold_choices()
            .await?
            .into_iter()
            .map(|r| (r.collection, r))
            .collect())
    }

    /// Every choice, sorted (for [`Self::export`]).
    pub(super) async fn all_cold_choices(&self) -> Result<Vec<ColdChoiceRow>, StoreError> {
        let mut rows = choices_from_batches(&collect(&self.cold_choices, None).await?)?;
        rows.sort();
        Ok(rows)
    }

    /// Write choices back, under the caller's write lock (part of a full
    /// [`Self::import`]).
    pub(super) async fn import_cold_choices_locked(
        &self,
        rows: &[ColdChoiceRow],
    ) -> Result<(), StoreError> {
        for r in rows {
            upsert(
                &self.cold_choices,
                &[COLLECTION],
                choice_batch(r)?,
                cold_choices_schema(),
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

    /// One choice per collection: a new choice replaces the old one and
    /// records who made it; clearing removes it; export and a full import
    /// carry it; a forgotten document does not touch it.
    /// Disable: key the upsert on the tier, or drop the choices from export.
    #[tokio::test(flavor = "multi_thread")]
    async fn one_choice_per_collection_survives_export_and_import() {
        let (_d, s) = fresh().await;
        s.set_cold_choice(Collection::Contract, Some(Tier::S3), "alice", 1)
            .await
            .expect("choose");
        s.set_cold_choice(Collection::Contract, Some(Tier::SharePoint), "bob", 2)
            .await
            .expect("again");
        s.set_cold_choice(Collection::Docs, Some(Tier::OneDrive), "bob", 3)
            .await
            .expect("docs");
        s.forget_document("h1").await.expect("forget");
        let choices = s.cold_choices().await.expect("read");
        assert_eq!(choices.len(), 2);
        let c = &choices[&Collection::Contract];
        assert_eq!((c.tier, c.chosen_by.as_str()), (Tier::SharePoint, "bob"));

        let snap = s.export().await.expect("export");
        assert_eq!(snap.cold_choices.len(), 2);
        let (_e, dst) = fresh().await;
        dst.import(&snap, &HashSet::new()).await.expect("import");
        assert_eq!(dst.cold_choices().await.expect("read"), choices);

        s.set_cold_choice(Collection::Contract, None, "carol", 4)
            .await
            .expect("clear");
        assert_eq!(s.cold_choices().await.expect("read").len(), 1);
    }
}
