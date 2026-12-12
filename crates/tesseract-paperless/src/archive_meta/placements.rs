//! Placements: where a document's original is kept besides the local blob
//! directory (report-rs `RPT-DOCSTORE-1`, A3, the cold tier).
//!
//! A placement says "the original of this document is at `locator` in `tier`",
//! for example the S3 key `originals/<sha256>` of the archive's S3 copy. The
//! local blob directory is then a cache: an original missing there (or no
//! longer matching its hash) is fetched back from a placement and checked
//! against its hash before it is used.
//!
//! # Order: bytes before address
//!
//! A placement is recorded only after the write it describes was confirmed
//! (S-5 of the ingestion spine). A failed cold write therefore leaves at most
//! an unused object in the store, never a row pointing at nothing.
//!
//! The tier is stored as its spelling. A spelling this build does not know is
//! kept but never read from ([`Tier::parse`] answers `None`), so a newer
//! build's placements survive an older one without being misread.

use std::collections::HashSet;
use std::sync::Arc;

use arrow_array::{Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema, SchemaRef};

use super::{col, collect, delete_hashes, sql_quote, typed, upsert, MetaStore};
use crate::store::StoreError;

/// Placements table name: one row per document and tier.
pub const PLACEMENTS_TABLE: &str = "placements";

const TIER: &str = "tier";
const LOCATOR: &str = "locator";
const WRITTEN_AT: &str = "written_at_unix_ms";

/// A cold store an original can be placed in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Tier {
    /// The archive's S3 copy (`PAPERLESS_S3_*`).
    S3,
    /// A `SharePoint` document library, through Microsoft Graph.
    SharePoint,
    /// A `OneDrive`, through Microsoft Graph.
    OneDrive,
}

impl Tier {
    /// Every tier, in a fixed order.
    pub const ALL: [Tier; 3] = [Tier::S3, Tier::SharePoint, Tier::OneDrive];

    /// The stored spelling.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::S3 => "s3",
            Self::SharePoint => "sharepoint",
            Self::OneDrive => "onedrive",
        }
    }

    /// The tier spelled `s`, or `None` for anything else.
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|t| t.as_str() == s)
    }
}

/// One placement, as stored.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct PlacementRow {
    /// The document.
    pub content_sha256_hex: String,
    /// The tier's spelling ([`Tier::parse`]).
    pub tier: String,
    /// Where the original is in that tier (an S3 key, a Graph item path).
    pub locator: String,
    /// When the write it records was confirmed, milliseconds since the epoch.
    pub written_at_unix_ms: i64,
}

pub(super) fn placements_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new(col::HASH, DataType::Utf8, false),
        Field::new(TIER, DataType::Utf8, false),
        Field::new(LOCATOR, DataType::Utf8, false),
        Field::new(WRITTEN_AT, DataType::Int64, false),
    ]))
}

fn placements_from_batches(batches: &[RecordBatch]) -> Result<Vec<PlacementRow>, StoreError> {
    let mut out = Vec::new();
    for batch in batches {
        let hash = typed::<StringArray>(batch, col::HASH)?;
        let tier = typed::<StringArray>(batch, TIER)?;
        let locator = typed::<StringArray>(batch, LOCATOR)?;
        let at = typed::<Int64Array>(batch, WRITTEN_AT)?;
        for i in 0..batch.num_rows() {
            out.push(PlacementRow {
                content_sha256_hex: hash.value(i).to_string(),
                tier: tier.value(i).to_string(),
                locator: locator.value(i).to_string(),
                written_at_unix_ms: at.value(i),
            });
        }
    }
    Ok(out)
}

fn placement_batch(r: &PlacementRow) -> Result<RecordBatch, StoreError> {
    RecordBatch::try_new(
        placements_schema(),
        vec![
            Arc::new(StringArray::from(vec![r.content_sha256_hex.as_str()])),
            Arc::new(StringArray::from(vec![r.tier.as_str()])),
            Arc::new(StringArray::from(vec![r.locator.as_str()])),
            Arc::new(Int64Array::from(vec![r.written_at_unix_ms])),
        ],
    )
    .map_err(|_| StoreError::Malformed("placements batch assembly"))
}

impl MetaStore {
    /// Record that the original of `hash` is at `locator` in `tier`. Call only
    /// after the write was confirmed. Replaces the document's earlier
    /// placement in the same tier.
    ///
    /// # Errors
    /// [`StoreError::Db`] on a store failure.
    pub async fn set_placement(
        &self,
        hash: &str,
        tier: Tier,
        locator: &str,
        now_ms: i64,
    ) -> Result<(), StoreError> {
        let _write = self.writes.lock().await;
        upsert(
            &self.placements,
            &[col::HASH, TIER],
            placement_batch(&PlacementRow {
                content_sha256_hex: hash.to_string(),
                tier: tier.as_str().to_string(),
                locator: locator.to_string(),
                written_at_unix_ms: now_ms,
            })?,
            placements_schema(),
        )
        .await
    }

    /// Forget the placement of `hash` in `tier` (its object was removed).
    ///
    /// # Errors
    /// [`StoreError::Db`] on a store failure.
    pub async fn drop_placement(&self, hash: &str, tier: Tier) -> Result<(), StoreError> {
        let _write = self.writes.lock().await;
        let predicate = format!(
            "{} = '{}' AND {TIER} = '{}'",
            col::HASH,
            sql_quote(hash),
            tier.as_str()
        );
        self.placements.delete(&predicate).await?;
        Ok(())
    }

    /// The placements of `hash`, oldest first.
    ///
    /// # Errors
    /// [`StoreError::Db`] on a store failure.
    pub async fn placements_of(&self, hash: &str) -> Result<Vec<PlacementRow>, StoreError> {
        let predicate = format!("{} = '{}'", col::HASH, sql_quote(hash));
        let mut rows = placements_from_batches(&collect(&self.placements, Some(predicate)).await?)?;
        rows.sort_by(|a, b| (a.written_at_unix_ms, &a.tier).cmp(&(b.written_at_unix_ms, &b.tier)));
        Ok(rows)
    }

    /// Every placement row, sorted (for [`Self::export`]).
    pub(super) async fn all_placements(&self) -> Result<Vec<PlacementRow>, StoreError> {
        let mut rows = placements_from_batches(&collect(&self.placements, None).await?)?;
        rows.sort();
        Ok(rows)
    }

    /// Remove the placements of the documents in `dead`, under the caller's
    /// write lock (part of [`Self::reconcile`]).
    pub(super) async fn drop_placements_locked(
        &self,
        dead: &HashSet<&str>,
    ) -> Result<(), StoreError> {
        delete_hashes(&self.placements, dead).await
    }

    /// Write placement rows back, under the caller's write lock (part of
    /// [`Self::import`]). Rows of documents not in `live_hashes` are skipped.
    pub(super) async fn import_placements_locked(
        &self,
        rows: &[PlacementRow],
        live_hashes: &HashSet<String>,
    ) -> Result<(), StoreError> {
        for r in rows
            .iter()
            .filter(|r| live_hashes.contains(&r.content_sha256_hex))
        {
            upsert(
                &self.placements,
                &[col::HASH, TIER],
                placement_batch(r)?,
                placements_schema(),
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

    /// One row per document and tier: a second placement in the same tier
    /// replaces the first, another tier adds a row; dropping one tier keeps
    /// the other. Unknown spellings never parse.
    /// Disable: key the upsert on the hash alone.
    #[tokio::test(flavor = "multi_thread")]
    async fn one_placement_per_document_and_tier() {
        let (_d, s) = fresh().await;
        s.set_placement("h1", Tier::S3, "originals/h1", 1)
            .await
            .expect("s3");
        s.set_placement("h1", Tier::S3, "p/originals/h1", 2)
            .await
            .expect("again");
        s.set_placement("h1", Tier::OneDrive, "drive/h1", 3)
            .await
            .expect("onedrive");
        let rows = s.placements_of("h1").await.expect("read");
        let seen: Vec<(&str, &str)> = rows
            .iter()
            .map(|r| (r.tier.as_str(), r.locator.as_str()))
            .collect();
        assert_eq!(
            seen,
            vec![("s3", "p/originals/h1"), ("onedrive", "drive/h1")]
        );
        s.drop_placement("h1", Tier::S3).await.expect("drop");
        assert_eq!(s.placements_of("h1").await.expect("read").len(), 1);
        for t in Tier::ALL {
            assert_eq!(Tier::parse(t.as_str()), Some(t));
        }
        assert_eq!(Tier::parse("S3"), None);
    }

    /// Forget and reconcile drop placements; export carries them and import
    /// restores those of live documents only.
    /// Disable: drop the placements line from `forget_document`, `reconcile`,
    /// `export` or `import`.
    #[tokio::test(flavor = "multi_thread")]
    async fn placements_follow_the_document_lifecycle() {
        let (_d, s) = fresh().await;
        for h in ["h1", "h2", "h3"] {
            s.set_placement(h, Tier::S3, h, 1).await.expect("place");
        }
        s.forget_document("h1").await.expect("forget");
        assert!(
            s.placements_of("h1").await.expect("read").is_empty(),
            "forget drops it"
        );
        s.reconcile(&set(&["h2"])).await.expect("reconcile");
        assert!(
            s.placements_of("h3").await.expect("read").is_empty(),
            "reconcile drops it"
        );
        assert_eq!(s.placements_of("h2").await.expect("read").len(), 1);

        s.set_placement("h4", Tier::S3, "k4", 2)
            .await
            .expect("place");
        let snap = s.export().await.expect("export");
        assert_eq!(snap.placements.len(), 2);
        let (_e, dst) = fresh().await;
        dst.import(&snap, &set(&["h4"])).await.expect("import");
        assert_eq!(
            dst.placements_of("h4").await.expect("read")[0].locator,
            "k4"
        );
        assert_eq!(dst.placements_of("h2").await.expect("read"), Vec::new());
    }
}
