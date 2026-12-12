//! Wiki places: where in the wiki a document sits (report-rs `RPT-DOCSTORE-1`, R3).
//!
//! A place is a path such as `Handbuch/Kunden/Onboarding`. The wiki's tree is
//! the set of paths that hold something; a path's **page** is the `wiki`
//! document placed there first, and every other document placed at the same
//! path, of any collection, is one of its **attachments**. So a contract can be
//! attached to a wiki page without leaving its collection: whoever reads the
//! page sees the contract only if they may read that contract.
//!
//! The place is not an access fact. Who sees a document still comes from its
//! collection and customer alone; a place only says where to show it.
//!
//! A document has at most one place. Storage paths
//! ([`super::fields`]) are not used for this: they are paperless-ngx filing
//! templates rendered per document, not a tree.
//!
//! # Versions
//!
//! A saved edit is a new document. It takes its base's place, placement time
//! included ([`MetaStore::carry_wiki_place`]), so a page stays the page of its
//! path across versions. Superseded versions keep their rows; readers show
//! heads only.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_array::{Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema, SchemaRef};

use super::{col, collect, delete_hashes, sql_quote, typed, upsert, MetaStore};
use crate::store::StoreError;

/// Wiki places table name: one row per placed document.
pub const WIKI_PLACES_TABLE: &str = "wiki_places";

const PATH: &str = "path";
const PLACED_AT: &str = "placed_at_unix_ms";

/// Most segments a wiki path has.
pub const MAX_WIKI_DEPTH: usize = 8;
/// Longest segment of a wiki path, in characters.
pub const MAX_WIKI_SEGMENT_CHARS: usize = 64;

/// One document's place in the wiki.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct WikiPlaceRow {
    /// The document.
    pub content_sha256_hex: String,
    /// Its path, in the form [`normalize_wiki_path`] returns.
    pub path: String,
    /// When it was placed, milliseconds since the Unix epoch. The earliest
    /// `wiki` document at a path is its page.
    pub placed_at_unix_ms: i64,
}

/// `raw` as a wiki path: segments separated by `/`, each trimmed, empty ones
/// dropped. `None` when nothing is left, when there are more than
/// [`MAX_WIKI_DEPTH`] segments, or when a segment is longer than
/// [`MAX_WIKI_SEGMENT_CHARS`] or holds a control character.
#[must_use]
pub fn normalize_wiki_path(raw: &str) -> Option<String> {
    let segments: Vec<&str> = raw
        .split('/')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    let fits =
        |s: &&str| s.chars().count() <= MAX_WIKI_SEGMENT_CHARS && !s.chars().any(char::is_control);
    if segments.is_empty() || segments.len() > MAX_WIKI_DEPTH || !segments.iter().all(fits) {
        return None;
    }
    Some(segments.join("/"))
}

pub(super) fn wiki_places_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new(col::HASH, DataType::Utf8, false),
        Field::new(PATH, DataType::Utf8, false),
        Field::new(PLACED_AT, DataType::Int64, false),
    ]))
}

fn places_from_batches(batches: &[RecordBatch]) -> Result<Vec<WikiPlaceRow>, StoreError> {
    let mut out = Vec::new();
    for batch in batches {
        let hash = typed::<StringArray>(batch, col::HASH)?;
        let path = typed::<StringArray>(batch, PATH)?;
        let at = typed::<Int64Array>(batch, PLACED_AT)?;
        for i in 0..batch.num_rows() {
            out.push(WikiPlaceRow {
                content_sha256_hex: hash.value(i).to_string(),
                path: path.value(i).to_string(),
                placed_at_unix_ms: at.value(i),
            });
        }
    }
    Ok(out)
}

fn place_batch(r: &WikiPlaceRow) -> Result<RecordBatch, StoreError> {
    RecordBatch::try_new(
        wiki_places_schema(),
        vec![
            Arc::new(StringArray::from(vec![r.content_sha256_hex.as_str()])),
            Arc::new(StringArray::from(vec![r.path.as_str()])),
            Arc::new(Int64Array::from(vec![r.placed_at_unix_ms])),
        ],
    )
    .map_err(|_| StoreError::Malformed("wiki places batch assembly"))
}

impl MetaStore {
    /// Place a document at `path` (already normalized), or take it out of the
    /// wiki with `None`. A document moved to another path counts as placed
    /// now; one placed again at the same path keeps its placement time.
    ///
    /// # Errors
    /// [`StoreError::Malformed`] for a path [`normalize_wiki_path`] would not
    /// return; otherwise [`StoreError::Db`] on a store failure.
    pub async fn set_wiki_place(
        &self,
        hash: &str,
        path: Option<&str>,
        now_ms: i64,
    ) -> Result<(), StoreError> {
        let _write = self.writes.lock().await;
        let predicate = format!("{} = '{}'", col::HASH, sql_quote(hash));
        let Some(path) = path else {
            self.wiki_places.delete(&predicate).await?;
            return Ok(());
        };
        if normalize_wiki_path(path).as_deref() != Some(path) {
            return Err(StoreError::Malformed("not a normalized wiki path"));
        }
        let current = places_from_batches(&collect(&self.wiki_places, Some(predicate)).await?)?;
        let placed_at = current
            .into_iter()
            .find(|r| r.path == path)
            .map_or(now_ms, |r| r.placed_at_unix_ms);
        upsert(
            &self.wiki_places,
            &[col::HASH],
            place_batch(&WikiPlaceRow {
                content_sha256_hex: hash.to_string(),
                path: path.to_string(),
                placed_at_unix_ms: placed_at,
            })?,
            wiki_places_schema(),
        )
        .await
    }

    /// Give `new` the place of `base`, placement time included, so a saved
    /// version stays where its base was. Nothing happens when `base` has no
    /// place.
    ///
    /// # Errors
    /// [`StoreError::Db`] on a store failure.
    pub async fn carry_wiki_place(&self, base: &str, new: &str) -> Result<(), StoreError> {
        let _write = self.writes.lock().await;
        let predicate = format!("{} = '{}'", col::HASH, sql_quote(base));
        let Some(row) = places_from_batches(&collect(&self.wiki_places, Some(predicate)).await?)?
            .into_iter()
            .next()
        else {
            return Ok(());
        };
        upsert(
            &self.wiki_places,
            &[col::HASH],
            place_batch(&WikiPlaceRow {
                content_sha256_hex: new.to_string(),
                ..row
            })?,
            wiki_places_schema(),
        )
        .await
    }

    /// Every placed document's row, by hash.
    ///
    /// # Errors
    /// [`StoreError::Db`] on a store failure.
    pub async fn wiki_places(&self) -> Result<HashMap<String, WikiPlaceRow>, StoreError> {
        Ok(self
            .all_wiki_places()
            .await?
            .into_iter()
            .map(|r| (r.content_sha256_hex.clone(), r))
            .collect())
    }

    /// Every wiki place row, sorted (for [`Self::export`]).
    pub(super) async fn all_wiki_places(&self) -> Result<Vec<WikiPlaceRow>, StoreError> {
        let mut rows = places_from_batches(&collect(&self.wiki_places, None).await?)?;
        rows.sort();
        Ok(rows)
    }

    /// Remove the places of the documents in `dead`, under the caller's write
    /// lock (part of [`Self::reconcile`]).
    pub(super) async fn drop_wiki_places_locked(
        &self,
        dead: &HashSet<&str>,
    ) -> Result<(), StoreError> {
        delete_hashes(&self.wiki_places, dead).await
    }

    /// Write place rows back, under the caller's write lock (part of
    /// [`Self::import`]). Rows of documents not in `live_hashes`, and rows
    /// whose path is not normalized, are skipped.
    pub(super) async fn import_wiki_places_locked(
        &self,
        rows: &[WikiPlaceRow],
        live_hashes: &HashSet<String>,
    ) -> Result<(), StoreError> {
        for r in rows.iter().filter(|r| {
            live_hashes.contains(&r.content_sha256_hex)
                && normalize_wiki_path(&r.path).as_deref() == Some(r.path.as_str())
        }) {
            upsert(
                &self.wiki_places,
                &[col::HASH],
                place_batch(r)?,
                wiki_places_schema(),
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

    /// Paths are trimmed and joined; empty, too deep, too long and control
    /// characters are refused.
    /// Disable: drop the depth or the segment-length check.
    #[test]
    fn paths_normalize_and_bad_ones_are_refused() {
        assert_eq!(
            normalize_wiki_path(" Handbuch / Kunden//Onboarding/ ").as_deref(),
            Some("Handbuch/Kunden/Onboarding")
        );
        assert_eq!(normalize_wiki_path("Ä Ö/ü").as_deref(), Some("Ä Ö/ü"));
        let deep = ["a"; MAX_WIKI_DEPTH + 1].join("/");
        let long = "x".repeat(MAX_WIKI_SEGMENT_CHARS + 1);
        for bad in ["", " / /", deep.as_str(), long.as_str(), "a/b\nc"] {
            assert_eq!(normalize_wiki_path(bad), None, "{bad:?}");
        }
        assert!(normalize_wiki_path(&["a"; MAX_WIKI_DEPTH].join("/")).is_some());
        assert!(normalize_wiki_path(&"x".repeat(MAX_WIKI_SEGMENT_CHARS)).is_some());
    }

    /// Placing, moving and removing; re-placing at the same path keeps the
    /// time, moving resets it; a path that is not normalized is refused.
    /// Disable: always write `now_ms` as the placement time.
    #[tokio::test(flavor = "multi_thread")]
    async fn place_move_and_remove() {
        let (_d, s) = fresh().await;
        s.set_wiki_place("h1", Some("a/b"), 10)
            .await
            .expect("place");
        s.set_wiki_place("h1", Some("a/b"), 20)
            .await
            .expect("again");
        assert_eq!(
            s.wiki_places().await.expect("read")["h1"].placed_at_unix_ms,
            10
        );
        s.set_wiki_place("h1", Some("a/c"), 30).await.expect("move");
        let row = &s.wiki_places().await.expect("read")["h1"];
        assert_eq!((row.path.as_str(), row.placed_at_unix_ms), ("a/c", 30));
        assert!(s.set_wiki_place("h2", Some(" a/b"), 1).await.is_err());
        s.set_wiki_place("h1", None, 40).await.expect("remove");
        assert!(s.wiki_places().await.expect("read").is_empty());
    }

    /// A saved version takes its base's place and time; a base without a
    /// place gives none.
    /// Disable: drop the upsert from `carry_wiki_place`.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_version_carries_its_place() {
        let (_d, s) = fresh().await;
        s.set_wiki_place("v1", Some("a"), 5).await.expect("place");
        s.carry_wiki_place("v1", "v2").await.expect("carry");
        s.carry_wiki_place("x", "y")
            .await
            .expect("nothing to carry");
        let places = s.wiki_places().await.expect("read");
        assert_eq!(places["v2"].path, "a");
        assert_eq!(places["v2"].placed_at_unix_ms, 5);
        assert!(!places.contains_key("y"));
    }

    /// Forget and reconcile drop places; export carries them and import
    /// restores those of live documents only.
    /// Disable: drop the wiki-places line from `forget_document`, `reconcile`,
    /// `export` or `import`.
    #[tokio::test(flavor = "multi_thread")]
    async fn places_follow_the_document_lifecycle() {
        let (_d, s) = fresh().await;
        for h in ["h1", "h2", "h3"] {
            s.set_wiki_place(h, Some("p"), 1).await.expect("place");
        }
        s.forget_document("h1").await.expect("forget");
        assert!(
            !s.wiki_places().await.expect("read").contains_key("h1"),
            "forget drops the place on its own"
        );
        s.reconcile(&set(&["h2"])).await.expect("reconcile");
        let left: Vec<String> = s.wiki_places().await.expect("read").into_keys().collect();
        assert_eq!(left, vec!["h2".to_string()]);

        s.set_wiki_place("h3", Some("q"), 2).await.expect("place");
        let snap = s.export().await.expect("export");
        assert_eq!(snap.wiki_places.len(), 2);
        let (_e, dst) = fresh().await;
        dst.import(&snap, &set(&["h3"])).await.expect("import");
        let back = dst.wiki_places().await.expect("read");
        assert_eq!(back.len(), 1);
        assert_eq!(back["h3"].path, "q");
    }
}
