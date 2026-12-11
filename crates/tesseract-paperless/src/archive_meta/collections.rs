//! Collections: which part of the archive a document belongs to.
//!
//! The archive holds more than scanned paperwork: customer contracts, docs and
//! how-tos, and wiki pages live in it too (report-rs `RPT-DOCSTORE-1`). Each
//! part has its own readers and writers, so a document's collection is, like
//! its customer, an **access fact**: the web crate's policy decides who sees a
//! document from the pair (collection, customer).
//!
//! A document has exactly one collection. [`Collection::Archive`] is the
//! default and is stored as **no row**, so every document that existed before
//! collections reads as `Archive` without a migration, and there is one way to
//! say "archive", not two. Setting `Archive` deletes the row.
//!
//! A stored spelling this build does not know is an error, never `Archive`:
//! reading an unknown collection as the default would hand a document to the
//! archive's readers, which is the wrong direction for an access fact to fail.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_array::{Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema, SchemaRef};

use super::{col, collect, delete_hashes, sql_quote, typed, upsert, MetaStore};
use crate::store::StoreError;

/// Collections table name: one row per document outside the archive collection.
pub const COLLECTIONS_TABLE: &str = "collections";

const COLLECTION: &str = "collection";

/// The part of the archive a document belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Collection {
    /// Scanned and uploaded paperwork: the archive as it was before
    /// collections. The default.
    Archive,
    /// A customer contract.
    Contract,
    /// Docs and how-tos.
    Docs,
    /// Wiki pages and their attachments.
    Wiki,
}

impl Collection {
    /// Every collection, in a fixed order.
    pub const ALL: [Collection; 4] = [
        Collection::Archive,
        Collection::Contract,
        Collection::Docs,
        Collection::Wiki,
    ];

    /// The stored and wire spelling.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Archive => "archive",
            Self::Contract => "contract",
            Self::Docs => "docs",
            Self::Wiki => "wiki",
        }
    }

    /// The collection spelled `s`, or `None` for anything else.
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|c| c.as_str() == s)
    }
}

pub(super) fn collections_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new(col::HASH, DataType::Utf8, false),
        Field::new(COLLECTION, DataType::Utf8, false),
        Field::new(col::ASSIGNED_AT, DataType::Int64, false),
    ]))
}

fn collections_from_batches(
    batches: &[RecordBatch],
) -> Result<Vec<(String, Collection)>, StoreError> {
    let mut out = Vec::new();
    for batch in batches {
        let hash = typed::<StringArray>(batch, col::HASH)?;
        let collection = typed::<StringArray>(batch, COLLECTION)?;
        for i in 0..batch.num_rows() {
            let c = Collection::parse(collection.value(i))
                .ok_or(StoreError::Malformed("unknown collection"))?;
            out.push((hash.value(i).to_string(), c));
        }
    }
    Ok(out)
}

fn collection_batch(hash: &str, c: Collection, now_ms: i64) -> Result<RecordBatch, StoreError> {
    RecordBatch::try_new(
        collections_schema(),
        vec![
            Arc::new(StringArray::from(vec![hash])),
            Arc::new(StringArray::from(vec![c.as_str()])),
            Arc::new(Int64Array::from(vec![now_ms])),
        ],
    )
    .map_err(|_| StoreError::Malformed("collections batch assembly"))
}

impl MetaStore {
    /// Put a document in a collection. [`Collection::Archive`] removes the
    /// row (the default is stored as no row); any other replaces the previous
    /// collection.
    ///
    /// # Errors
    /// [`StoreError::Db`] on a store failure.
    pub async fn set_collection(
        &self,
        hash: &str,
        collection: Collection,
        now_ms: i64,
    ) -> Result<(), StoreError> {
        let _write = self.writes.lock().await;
        let predicate = format!("{} = '{}'", col::HASH, sql_quote(hash));
        if collection == Collection::Archive {
            self.collections.delete(&predicate).await?;
            return Ok(());
        }
        upsert(
            &self.collections,
            &[col::HASH],
            collection_batch(hash, collection, now_ms)?,
            collections_schema(),
        )
        .await?;
        Ok(())
    }

    /// A document's collection; [`Collection::Archive`] when it has no row.
    ///
    /// # Errors
    /// [`StoreError::Malformed`] for a stored spelling this build does not
    /// know; otherwise as [`Self::definitions`].
    pub async fn collection_of(&self, hash: &str) -> Result<Collection, StoreError> {
        let predicate = format!("{} = '{}'", col::HASH, sql_quote(hash));
        let batches = collect(&self.collections, Some(predicate)).await?;
        Ok(collections_from_batches(&batches)?
            .into_iter()
            .next()
            .map_or(Collection::Archive, |(_, c)| c))
    }

    /// Every document outside the archive collection, by hash. A document
    /// that is absent is in [`Collection::Archive`].
    ///
    /// # Errors
    /// As [`Self::collection_of`].
    pub async fn collections(&self) -> Result<HashMap<String, Collection>, StoreError> {
        let batches = collect(&self.collections, None).await?;
        Ok(collections_from_batches(&batches)?.into_iter().collect())
    }

    /// Every collection row, sorted by hash (for [`Self::export`]).
    pub(super) async fn all_collections(&self) -> Result<Vec<(String, Collection)>, StoreError> {
        let batches = collect(&self.collections, None).await?;
        let mut rows = collections_from_batches(&batches)?;
        rows.sort();
        Ok(rows)
    }

    /// Remove the collection rows of the documents in `dead`, under the
    /// caller's write lock (part of [`Self::forget_document`] and
    /// [`Self::reconcile`]).
    pub(super) async fn drop_collections_locked(
        &self,
        dead: &HashSet<&str>,
    ) -> Result<(), StoreError> {
        delete_hashes(&self.collections, dead).await
    }

    /// Write collection rows back, under the caller's write lock (part of
    /// [`Self::import`]). Rows of documents not in `live_hashes` are skipped,
    /// as are `Archive` rows (the default is no row).
    pub(super) async fn import_collections_locked(
        &self,
        rows: &[(String, Collection)],
        live_hashes: &HashSet<String>,
    ) -> Result<(), StoreError> {
        for (hash, c) in rows
            .iter()
            .filter(|(h, c)| live_hashes.contains(h) && *c != Collection::Archive)
        {
            upsert(
                &self.collections,
                &[col::HASH],
                collection_batch(hash, *c, 0)?,
                collections_schema(),
            )
            .await?;
        }
        Ok(())
    }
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

    /// Every spelling round-trips, and nothing else parses.
    /// Disable: let `parse` fall back to `Archive` for an unknown string.
    #[test]
    fn spellings_round_trip_and_unknown_ones_do_not_parse() {
        for c in Collection::ALL {
            assert_eq!(Collection::parse(c.as_str()), Some(c));
        }
        for bad in ["", "Archive", "contracts", "doc", " wiki"] {
            assert_eq!(Collection::parse(bad), None, "{bad:?}");
        }
    }

    /// A document with no row is in the archive; setting a collection moves
    /// it; setting `Archive` removes the row instead of storing the default.
    /// Disable: store `Archive` as a row, or default an absent row to anything
    /// but `Archive`.
    #[tokio::test(flavor = "multi_thread")]
    async fn absent_is_archive_and_archive_is_stored_as_absent() {
        let (_d, s) = fresh().await;
        assert_eq!(
            s.collection_of("h1").await.expect("get"),
            Collection::Archive
        );
        s.set_collection("h1", Collection::Contract, 1)
            .await
            .expect("set");
        s.set_collection("h2", Collection::Wiki, 1)
            .await
            .expect("set");
        assert_eq!(
            s.collection_of("h1").await.expect("get"),
            Collection::Contract
        );
        s.set_collection("h1", Collection::Docs, 2)
            .await
            .expect("replace");
        assert_eq!(s.collection_of("h1").await.expect("get"), Collection::Docs);
        s.set_collection("h1", Collection::Archive, 3)
            .await
            .expect("back to archive");
        assert_eq!(
            s.collection_of("h1").await.expect("get"),
            Collection::Archive
        );
        let all = s.collections().await.expect("all");
        assert_eq!(all.len(), 1, "only h2 keeps a row: {all:?}");
        assert_eq!(all.get("h2"), Some(&Collection::Wiki));
    }

    /// A stored spelling this build does not know fails the read rather than
    /// reading as `Archive`.
    /// Disable: map an unknown spelling to `Archive` in `collections_from_batches`.
    #[tokio::test(flavor = "multi_thread")]
    async fn an_unknown_stored_collection_is_an_error_not_the_archive() {
        let (_d, s) = fresh().await;
        let batch = RecordBatch::try_new(
            collections_schema(),
            vec![
                Arc::new(StringArray::from(vec!["h1"])),
                Arc::new(StringArray::from(vec!["secret-area"])),
                Arc::new(Int64Array::from(vec![0_i64])),
            ],
        )
        .expect("batch");
        upsert(&s.collections, &[col::HASH], batch, collections_schema())
            .await
            .expect("raw write");
        assert!(s.collection_of("h1").await.is_err());
        assert!(s.collections().await.is_err());
    }

    /// Forgetting a document, or reconciling it away, drops its collection row;
    /// a re-upload of the same hash does not inherit it.
    /// Disable: drop the collections delete from `forget_document` or `reconcile`.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_gone_document_loses_its_collection() {
        let (_d, s) = fresh().await;
        s.set_collection("h1", Collection::Contract, 1)
            .await
            .expect("set");
        s.set_collection("h2", Collection::Docs, 1)
            .await
            .expect("set");
        s.forget_document("h1").await.expect("forget");
        assert_eq!(
            s.collection_of("h1").await.expect("get"),
            Collection::Archive
        );
        s.set_collection("h1", Collection::Contract, 2)
            .await
            .expect("re-set");
        s.reconcile(&set(&["h2"])).await.expect("reconcile");
        assert_eq!(
            s.collection_of("h1").await.expect("get"),
            Collection::Archive
        );
        assert_eq!(s.collection_of("h2").await.expect("get"), Collection::Docs);
    }

    /// Export carries every collection row; import restores those of live
    /// documents and nothing else.
    /// Disable: drop the collections line from `export` or `import`.
    #[tokio::test(flavor = "multi_thread")]
    async fn collections_survive_export_and_import() {
        let (_a, src) = fresh().await;
        src.set_collection("h1", Collection::Contract, 1)
            .await
            .expect("set");
        src.set_collection("h2", Collection::Wiki, 1)
            .await
            .expect("set");
        let snap = src.export().await.expect("export");
        assert_eq!(
            snap.collections,
            vec![
                ("h1".to_string(), Collection::Contract),
                ("h2".to_string(), Collection::Wiki)
            ]
        );
        let (_b, dst) = fresh().await;
        dst.import(&snap, &set(&["h1"])).await.expect("import");
        assert_eq!(
            dst.collection_of("h1").await.expect("get"),
            Collection::Contract
        );
        assert_eq!(
            dst.collection_of("h2").await.expect("get"),
            Collection::Archive,
            "a row of a document that is not live is not restored"
        );
    }
}
