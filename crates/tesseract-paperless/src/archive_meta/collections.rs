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
//!
//! # Versions
//!
//! The archive is content-addressed, so a saved edit is a new document with a
//! new hash. A row's `supersedes` names the document it replaced; the documents
//! linked this way are one document's versions, and the one nothing supersedes
//! is its **head**. [`MetaStore::supersede`] adds a version only on top of the
//! head it was based on, under the write lock, so two saves from the same
//! version never both land: the second is told which head it missed. Versions
//! exist only outside the archive collection (the archive's paperwork is not
//! edited), so they need no row of their own.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_array::{Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema, SchemaRef};

use super::{col, collect, delete_hashes, sql_quote, typed, upsert, MetaStore};
use crate::store::StoreError;

/// Collections table name: one row per document outside the archive collection.
pub const COLLECTIONS_TABLE: &str = "collections";

const COLLECTION: &str = "collection";
const SUPERSEDES: &str = "supersedes";

/// One collection row: a document outside the archive collection.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct CollectionRow {
    /// The document.
    pub content_sha256_hex: String,
    /// Its collection; never [`Collection::Archive`].
    pub collection: Collection,
    /// The version this document replaced, if it is a saved edit.
    pub supersedes: Option<String>,
}

/// What [`MetaStore::supersede`] did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Supersede {
    /// The new version is the head.
    Done,
    /// The base is no longer the head: `head` superseded it first. Nothing
    /// was written.
    NotHead {
        /// The current head of the base's versions.
        head: String,
    },
    /// The base is not a document of this collection. Nothing was written.
    BaseOutside,
}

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
        Field::new(SUPERSEDES, DataType::Utf8, true),
    ]))
}

fn collections_from_batches(batches: &[RecordBatch]) -> Result<Vec<CollectionRow>, StoreError> {
    let mut out = Vec::new();
    for batch in batches {
        let hash = typed::<StringArray>(batch, col::HASH)?;
        let collection = typed::<StringArray>(batch, COLLECTION)?;
        let supersedes = typed::<StringArray>(batch, SUPERSEDES)?;
        for i in 0..batch.num_rows() {
            let c = Collection::parse(collection.value(i))
                .ok_or(StoreError::Malformed("unknown collection"))?;
            out.push(CollectionRow {
                content_sha256_hex: hash.value(i).to_string(),
                collection: c,
                supersedes: (!supersedes.is_null(i)).then(|| supersedes.value(i).to_string()),
            });
        }
    }
    Ok(out)
}

fn collection_batch(
    hash: &str,
    c: Collection,
    supersedes: Option<&str>,
    now_ms: i64,
) -> Result<RecordBatch, StoreError> {
    RecordBatch::try_new(
        collections_schema(),
        vec![
            Arc::new(StringArray::from(vec![hash])),
            Arc::new(StringArray::from(vec![c.as_str()])),
            Arc::new(Int64Array::from(vec![now_ms])),
            Arc::new(StringArray::from(vec![supersedes])),
        ],
    )
    .map_err(|_| StoreError::Malformed("collections batch assembly"))
}

impl MetaStore {
    /// Put a document in a collection. [`Collection::Archive`] removes the
    /// row (the default is stored as no row); any other replaces the previous
    /// collection, and the document supersedes nothing.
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
            collection_batch(hash, collection, None, now_ms)?,
            collections_schema(),
        )
        .await?;
        Ok(())
    }

    /// Record `new` as the next version of `base` in `collection`, only if
    /// `base` is a document of that collection and nothing supersedes it yet.
    /// Checked and written under the write lock, so of two saves from the same
    /// base exactly one lands.
    ///
    /// # Errors
    /// As [`Self::collection_of`].
    pub async fn supersede(
        &self,
        base: &str,
        new: &str,
        collection: Collection,
        now_ms: i64,
    ) -> Result<Supersede, StoreError> {
        if collection == Collection::Archive || base == new {
            return Ok(Supersede::BaseOutside);
        }
        let _write = self.writes.lock().await;
        let rows = collections_from_batches(&collect(&self.collections, None).await?)?;
        if !rows
            .iter()
            .any(|r| r.content_sha256_hex == base && r.collection == collection)
        {
            return Ok(Supersede::BaseOutside);
        }
        if rows.iter().any(|r| r.supersedes.as_deref() == Some(base)) {
            return Ok(Supersede::NotHead {
                head: head_in(&rows, base),
            });
        }
        upsert(
            &self.collections,
            &[col::HASH],
            collection_batch(new, collection, Some(base), now_ms)?,
            collections_schema(),
        )
        .await?;
        Ok(Supersede::Done)
    }

    /// Every document some later version supersedes (the documents that are
    /// not heads).
    ///
    /// # Errors
    /// As [`Self::collection_of`].
    pub async fn superseded(&self) -> Result<HashSet<String>, StoreError> {
        let rows = collections_from_batches(&collect(&self.collections, None).await?)?;
        Ok(rows.into_iter().filter_map(|r| r.supersedes).collect())
    }

    /// The head of `hash`'s versions: `hash` itself when nothing supersedes it.
    ///
    /// # Errors
    /// As [`Self::collection_of`].
    pub async fn head_of(&self, hash: &str) -> Result<String, StoreError> {
        let rows = collections_from_batches(&collect(&self.collections, None).await?)?;
        Ok(head_in(&rows, hash))
    }

    /// `hash`'s versions, newest first, starting at the head: the chain of
    /// `supersedes` links walked back from it.
    ///
    /// # Errors
    /// As [`Self::collection_of`].
    pub async fn versions_of(&self, hash: &str) -> Result<Vec<String>, StoreError> {
        let rows = collections_from_batches(&collect(&self.collections, None).await?)?;
        let mut out = vec![head_in(&rows, hash)];
        while let Some(prev) = rows
            .iter()
            .find(|r| Some(&r.content_sha256_hex) == out.last())
            .and_then(|r| r.supersedes.clone())
        {
            // A cycle cannot be written through `supersede`; stop rather than
            // loop if one was imported.
            if out.contains(&prev) {
                break;
            }
            out.push(prev);
        }
        Ok(out)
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
            .map_or(Collection::Archive, |r| r.collection))
    }

    /// Every document outside the archive collection, by hash. A document
    /// that is absent is in [`Collection::Archive`].
    ///
    /// # Errors
    /// As [`Self::collection_of`].
    pub async fn collections(&self) -> Result<HashMap<String, Collection>, StoreError> {
        let batches = collect(&self.collections, None).await?;
        Ok(collections_from_batches(&batches)?
            .into_iter()
            .map(|r| (r.content_sha256_hex, r.collection))
            .collect())
    }

    /// Every collection row, sorted by hash (for [`Self::export`]).
    pub(super) async fn all_collections(&self) -> Result<Vec<CollectionRow>, StoreError> {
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
        rows: &[CollectionRow],
        live_hashes: &HashSet<String>,
    ) -> Result<(), StoreError> {
        for r in rows.iter().filter(|r| {
            live_hashes.contains(&r.content_sha256_hex) && r.collection != Collection::Archive
        }) {
            upsert(
                &self.collections,
                &[col::HASH],
                collection_batch(
                    &r.content_sha256_hex,
                    r.collection,
                    r.supersedes.as_deref(),
                    0,
                )?,
                collections_schema(),
            )
            .await?;
        }
        Ok(())
    }
}

/// The head of `hash`'s versions in `rows`: follow "who supersedes me" until
/// nothing does. Bounded by the row count, so an imported cycle cannot loop.
fn head_in(rows: &[CollectionRow], hash: &str) -> String {
    let mut head = hash.to_string();
    for _ in 0..=rows.len() {
        match rows
            .iter()
            .find(|r| r.supersedes.as_deref() == Some(head.as_str()))
        {
            Some(next) => head.clone_from(&next.content_sha256_hex),
            None => break,
        }
    }
    head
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
                Arc::new(StringArray::from(vec![None::<&str>])),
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
        let row = |h: &str, c| CollectionRow {
            content_sha256_hex: h.to_string(),
            collection: c,
            supersedes: None,
        };
        assert_eq!(
            snap.collections,
            vec![row("h1", Collection::Contract), row("h2", Collection::Wiki)]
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

    /// T-A1d: of two saves from the same base exactly one lands; the second is
    /// told the head it missed and writes nothing. A save on top of the new
    /// head lands. Exports keep the links.
    /// Disable: drop the `supersedes == base` check in `supersede`.
    #[tokio::test(flavor = "multi_thread")]
    async fn two_saves_from_one_base_land_once() {
        let (_d, s) = fresh().await;
        s.set_collection("v1", Collection::Docs, 1)
            .await
            .expect("v1");
        assert_eq!(
            s.supersede("v1", "v2", Collection::Docs, 2)
                .await
                .expect("v2"),
            Supersede::Done
        );
        assert_eq!(
            s.supersede("v1", "v2b", Collection::Docs, 3)
                .await
                .expect("v2b"),
            Supersede::NotHead { head: "v2".into() }
        );
        assert_eq!(
            s.collection_of("v2b").await.expect("get"),
            Collection::Archive
        );
        assert_eq!(
            s.supersede("v2", "v3", Collection::Docs, 4)
                .await
                .expect("v3"),
            Supersede::Done
        );
        assert_eq!(
            s.supersede("v1", "v3b", Collection::Docs, 5)
                .await
                .expect("v3b"),
            Supersede::NotHead { head: "v3".into() },
            "the head is followed through every version"
        );
        assert_eq!(s.head_of("v1").await.expect("head"), "v3");
        assert_eq!(
            s.versions_of("v2").await.expect("versions"),
            vec!["v3".to_string(), "v2".to_string(), "v1".to_string()]
        );
        let superseded = s.superseded().await.expect("superseded");
        assert!(superseded.contains("v1") && superseded.contains("v2"));
        assert!(!superseded.contains("v3"));

        let snap = s.export().await.expect("export");
        let (_e, dst) = fresh().await;
        dst.import(&snap, &set(&["v1", "v2", "v3"]))
            .await
            .expect("import");
        assert_eq!(dst.head_of("v1").await.expect("head"), "v3");
    }

    /// A version is only added to a document of the same collection: not to
    /// another collection's, not to the archive's, not to an unknown one.
    /// Disable: drop the `BaseOutside` check in `supersede`.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_version_needs_a_base_in_its_own_collection() {
        let (_d, s) = fresh().await;
        s.set_collection("c1", Collection::Contract, 1)
            .await
            .expect("c1");
        for (base, c) in [
            ("c1", Collection::Docs),
            ("unknown", Collection::Contract),
            ("c1", Collection::Archive),
        ] {
            assert_eq!(
                s.supersede(base, "new", c, 2).await.expect("supersede"),
                Supersede::BaseOutside,
                "{base} into {c:?}"
            );
        }
        assert_eq!(
            s.collection_of("new").await.expect("get"),
            Collection::Archive
        );
    }
}
