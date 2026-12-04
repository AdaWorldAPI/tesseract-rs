//! Share links: a secret slug that opens one document's file without
//! sign-in, as paperless-ngx's share links do.
//!
//! A link names the document by its hash and one file version (the original
//! upload or the archived PDF). It may expire. The slug is the only secret:
//! whoever holds it can download that file until the link expires, is
//! deleted, or the document is trashed or deleted. The web layer generates the
//! slug; this module only checks its shape, so a short or guessable slug can
//! never be stored.

use std::collections::HashSet;
use std::sync::Arc;

use arrow_array::{Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema, SchemaRef};

use super::{col, collect, delete_hashes, sql_quote, typed, upsert, MetaError, MetaStore};
use crate::store::StoreError;

/// Share links table name: one row per link.
pub const SHARE_LINKS_TABLE: &str = "share_links";

/// Shortest slug accepted, in characters. A slug is the link's only secret.
pub const MIN_SHARE_SLUG_CHARS: usize = 22;

/// Longest slug accepted, in characters.
pub const MAX_SHARE_SLUG_CHARS: usize = 64;

const SLUG: &str = "slug";
const FILE_VERSION: &str = "file_version";
const EXPIRES_MS: &str = "expires_ms";

/// `true` for a slug: [`MIN_SHARE_SLUG_CHARS`] to [`MAX_SHARE_SLUG_CHARS`]
/// ASCII letters and digits. Anything else is refused, so a slug is always
/// safe in a URL path and in an SQL literal.
#[must_use]
pub fn valid_share_slug(slug: &str) -> bool {
    (MIN_SHARE_SLUG_CHARS..=MAX_SHARE_SLUG_CHARS).contains(&slug.len())
        && slug.bytes().all(|b| b.is_ascii_alphanumeric())
}

/// Which file a link serves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShareFileVersion {
    /// The file as it was uploaded.
    Original,
    /// The archived PDF.
    Archive,
}

impl ShareFileVersion {
    /// The stored spelling.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Original => "original",
            Self::Archive => "archive",
        }
    }

    /// Inverse of [`Self::as_str`]; `None` for anything else.
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "original" => Some(Self::Original),
            "archive" => Some(Self::Archive),
            _ => None,
        }
    }
}

/// One share link, as stored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShareLinkRow {
    /// The secret path segment, see [`valid_share_slug`].
    pub slug: String,
    /// Hex `content_sha256` of the shared document.
    pub content_sha256_hex: String,
    /// Who made the link (the caller's subject), `None` when sign-in is off.
    pub owner: Option<String>,
    /// Which file the link serves.
    pub file_version: ShareFileVersion,
    /// When it was made, milliseconds since the Unix epoch.
    pub created_ms: i64,
    /// When it stops working, milliseconds since the Unix epoch; `None` for
    /// never.
    pub expires_ms: Option<i64>,
}

impl ShareLinkRow {
    /// `true` while the link still opens its file at `now_ms`.
    #[must_use]
    pub fn is_live(&self, now_ms: i64) -> bool {
        self.expires_ms.is_none_or(|e| now_ms < e)
    }
}

pub(super) fn share_links_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new(SLUG, DataType::Utf8, false),
        Field::new(col::HASH, DataType::Utf8, false),
        Field::new(col::OWNER, DataType::Utf8, true),
        Field::new(FILE_VERSION, DataType::Utf8, false),
        Field::new(col::CREATED_MS, DataType::Int64, false),
        Field::new(EXPIRES_MS, DataType::Int64, true),
    ]))
}

fn share_link_batch(l: &ShareLinkRow) -> Result<RecordBatch, StoreError> {
    RecordBatch::try_new(
        share_links_schema(),
        vec![
            Arc::new(StringArray::from(vec![l.slug.as_str()])),
            Arc::new(StringArray::from(vec![l.content_sha256_hex.as_str()])),
            Arc::new(StringArray::from(vec![l.owner.as_deref()])),
            Arc::new(StringArray::from(vec![l.file_version.as_str()])),
            Arc::new(Int64Array::from(vec![l.created_ms])),
            Arc::new(Int64Array::from(vec![l.expires_ms])),
        ],
    )
    .map_err(|_| StoreError::Malformed("share links batch assembly"))
}

fn share_links_from_batches(batches: &[RecordBatch]) -> Result<Vec<ShareLinkRow>, StoreError> {
    let mut out = Vec::new();
    for batch in batches {
        let slug = typed::<StringArray>(batch, SLUG)?;
        let hash = typed::<StringArray>(batch, col::HASH)?;
        let owner = typed::<StringArray>(batch, col::OWNER)?;
        let version = typed::<StringArray>(batch, FILE_VERSION)?;
        let created = typed::<Int64Array>(batch, col::CREATED_MS)?;
        let expires = typed::<Int64Array>(batch, EXPIRES_MS)?;
        for i in 0..batch.num_rows() {
            out.push(ShareLinkRow {
                slug: slug.value(i).to_string(),
                content_sha256_hex: hash.value(i).to_string(),
                owner: (!owner.is_null(i)).then(|| owner.value(i).to_string()),
                file_version: ShareFileVersion::parse(version.value(i))
                    .ok_or(StoreError::Malformed(FILE_VERSION))?,
                created_ms: created.value(i),
                expires_ms: (!expires.is_null(i)).then(|| expires.value(i)),
            });
        }
    }
    Ok(out)
}

impl MetaStore {
    /// Store a new link to one document's file. The slug comes from the
    /// caller (the web layer draws it at random); it must pass
    /// [`valid_share_slug`] and must not be taken.
    ///
    /// # Errors
    /// [`MetaError::InvalidShareLink`] for a malformed or taken slug, or an
    /// expiry that is not after `now_ms`; [`MetaError::Store`] on a store
    /// failure.
    pub async fn add_share_link(
        &self,
        slug: &str,
        hash: &str,
        owner: Option<&str>,
        file_version: ShareFileVersion,
        now_ms: i64,
        expires_ms: Option<i64>,
    ) -> Result<ShareLinkRow, MetaError> {
        if !valid_share_slug(slug) {
            return Err(MetaError::InvalidShareLink("slug is malformed"));
        }
        if expires_ms.is_some_and(|e| e <= now_ms) {
            return Err(MetaError::InvalidShareLink("expiry is not in the future"));
        }
        let _write = self.writes.lock().await;
        if self.share_link(slug).await?.is_some() {
            return Err(MetaError::InvalidShareLink("slug is taken"));
        }
        let row = ShareLinkRow {
            slug: slug.to_string(),
            content_sha256_hex: hash.to_string(),
            owner: owner.map(str::to_string),
            file_version,
            created_ms: now_ms,
            expires_ms,
        };
        upsert(
            &self.share_links,
            &[SLUG],
            share_link_batch(&row)?,
            share_links_schema(),
        )
        .await?;
        Ok(row)
    }

    /// The link with this slug, expired or not; `None` for a malformed or
    /// unknown slug.
    ///
    /// # Errors
    /// As [`Self::definitions`].
    pub async fn share_link(&self, slug: &str) -> Result<Option<ShareLinkRow>, StoreError> {
        if !valid_share_slug(slug) {
            return Ok(None);
        }
        let predicate = format!("{SLUG} = '{}'", sql_quote(slug));
        let batches = collect(&self.share_links, Some(predicate)).await?;
        Ok(share_links_from_batches(&batches)?.into_iter().next())
    }

    /// A document's links, oldest first.
    ///
    /// # Errors
    /// As [`Self::definitions`].
    pub async fn share_links_for(&self, hash: &str) -> Result<Vec<ShareLinkRow>, StoreError> {
        let predicate = format!("{} = '{}'", col::HASH, sql_quote(hash));
        let batches = collect(&self.share_links, Some(predicate)).await?;
        let mut rows = share_links_from_batches(&batches)?;
        sort_links(&mut rows);
        Ok(rows)
    }

    /// Every link of every document, oldest first.
    ///
    /// # Errors
    /// As [`Self::definitions`].
    pub async fn all_share_links(&self) -> Result<Vec<ShareLinkRow>, StoreError> {
        let batches = collect(&self.share_links, None).await?;
        let mut rows = share_links_from_batches(&batches)?;
        sort_links(&mut rows);
        Ok(rows)
    }

    /// Delete one link of a document. `true` when a row was removed. A slug
    /// that belongs to another document is NOT removed and gives `false`, as an
    /// unknown slug does.
    ///
    /// # Errors
    /// [`StoreError::Db`] on a read or delete failure.
    pub async fn delete_share_link(&self, hash: &str, slug: &str) -> Result<bool, StoreError> {
        let _write = self.writes.lock().await;
        match self.share_link(slug).await? {
            Some(l) if l.content_sha256_hex == hash => {}
            _ => return Ok(false),
        }
        let predicate = format!("{SLUG} = '{}'", sql_quote(slug));
        self.share_links.delete(&predicate).await?;
        Ok(true)
    }

    /// Remove every link of the documents in `dead`, under the caller's write
    /// lock (part of [`Self::forget_document`] and [`Self::reconcile`]).
    pub(super) async fn drop_share_links_locked(
        &self,
        dead: &HashSet<&str>,
    ) -> Result<(), StoreError> {
        delete_hashes(&self.share_links, dead).await
    }

    /// Write link rows back, under the caller's write lock (part of
    /// [`Self::import`]). A link of a document that is not in `live_hashes` and
    /// a link whose slug does not validate are skipped. Upserts on the slug, so
    /// importing twice changes nothing.
    pub(super) async fn import_share_links_locked(
        &self,
        rows: &[ShareLinkRow],
        live_hashes: &HashSet<String>,
    ) -> Result<(), StoreError> {
        for l in rows
            .iter()
            .filter(|l| live_hashes.contains(&l.content_sha256_hex) && valid_share_slug(&l.slug))
        {
            upsert(
                &self.share_links,
                &[SLUG],
                share_link_batch(l)?,
                share_links_schema(),
            )
            .await?;
        }
        Ok(())
    }
}

fn sort_links(rows: &mut [ShareLinkRow]) {
    rows.sort_by(|a, b| {
        a.created_ms
            .cmp(&b.created_ms)
            .then_with(|| a.slug.cmp(&b.slug))
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    const SLUG_A: &str = "AAAAAAAAAAAAAAAAAAAAAA";
    const SLUG_B: &str = "BBBBBBBBBBBBBBBBBBBBBB";

    async fn fresh() -> (tempfile::TempDir, MetaStore) {
        let dir = tempfile::tempdir().expect("tmpdir");
        let uri = dir.path().to_string_lossy().to_string();
        let db = lancedb::connect(&uri).execute().await.expect("connect");
        (dir, MetaStore::open(&db).await.expect("open"))
    }

    fn set(hashes: &[&str]) -> HashSet<String> {
        hashes.iter().map(|h| (*h).to_string()).collect()
    }

    /// The slug shape: long enough to be a secret, letters and digits only.
    /// Disable: drop the length or the alphabet check.
    #[test]
    fn a_slug_is_long_and_alphanumeric() {
        assert!(valid_share_slug(SLUG_A));
        assert!(valid_share_slug(&"a1".repeat(32)));
        assert!(
            !valid_share_slug(&SLUG_A[1..]),
            "21 characters is too short"
        );
        assert!(
            !valid_share_slug(&"a".repeat(65)),
            "65 characters is too long"
        );
        assert!(!valid_share_slug("AAAAAAAAAAAAAAAAAAAAA'"), "a quote");
        assert!(!valid_share_slug("AAAAAAAAAAAAAAAAAAAAA/"), "a slash");
    }

    /// Expiry is exclusive: a link stops working AT its expiry.
    #[test]
    fn a_link_stops_working_at_its_expiry() {
        let link = ShareLinkRow {
            slug: SLUG_A.into(),
            content_sha256_hex: "h".into(),
            owner: None,
            file_version: ShareFileVersion::Original,
            created_ms: 0,
            expires_ms: Some(100),
        };
        assert!(link.is_live(99));
        assert!(!link.is_live(100));
        assert!(ShareLinkRow {
            expires_ms: None,
            ..link
        }
        .is_live(i64::MAX));
    }

    /// A stored link reads back by slug and by document; a second link with the
    /// same slug, a malformed slug and a past expiry are refused.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_link_round_trips_and_its_slug_is_unique() {
        let (_d, s) = fresh().await;
        let a = s
            .add_share_link(
                SLUG_A,
                "h1",
                Some("u"),
                ShareFileVersion::Archive,
                10,
                Some(500),
            )
            .await
            .expect("add");
        assert_eq!(s.share_link(SLUG_A).await.expect("get"), Some(a.clone()));
        assert_eq!(s.share_links_for("h1").await.expect("for"), vec![a]);
        assert_eq!(s.share_links_for("h2").await.expect("for"), Vec::new());
        for r in [
            s.add_share_link(SLUG_A, "h2", None, ShareFileVersion::Original, 20, None)
                .await,
            s.add_share_link("short", "h2", None, ShareFileVersion::Original, 20, None)
                .await,
            s.add_share_link(SLUG_B, "h2", None, ShareFileVersion::Original, 20, Some(20))
                .await,
        ] {
            assert!(matches!(r, Err(MetaError::InvalidShareLink(_))), "{r:?}");
        }
        assert_eq!(s.all_share_links().await.expect("all").len(), 1);
    }

    /// Deleting needs the link's own document: a slug of another document is
    /// left alone.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_link_is_deleted_only_through_its_document() {
        let (_d, s) = fresh().await;
        s.add_share_link(SLUG_A, "h1", None, ShareFileVersion::Original, 1, None)
            .await
            .expect("add");
        assert!(!s.delete_share_link("h2", SLUG_A).await.expect("delete"));
        assert!(s.share_link(SLUG_A).await.expect("get").is_some());
        assert!(s.delete_share_link("h1", SLUG_A).await.expect("delete"));
        assert!(s.share_link(SLUG_A).await.expect("get").is_none());
    }

    /// Forgetting a document, or reconciling it away, drops its links; links of
    /// live documents stay.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_gone_document_loses_its_links() {
        let (_d, s) = fresh().await;
        for (slug, h) in [(SLUG_A, "h1"), (SLUG_B, "h2")] {
            s.add_share_link(slug, h, None, ShareFileVersion::Original, 1, None)
                .await
                .expect("add");
        }
        s.forget_document("h1").await.expect("forget");
        assert!(s.share_link(SLUG_A).await.expect("get").is_none());
        s.add_share_link(SLUG_A, "h1", None, ShareFileVersion::Original, 2, None)
            .await
            .expect("re-add");
        s.reconcile(&set(&["h2"])).await.expect("reconcile");
        assert!(s.share_link(SLUG_A).await.expect("get").is_none());
        assert!(s.share_link(SLUG_B).await.expect("get").is_some());
    }

    /// Export carries every link; import restores those of live documents with
    /// a valid slug and nothing else.
    #[tokio::test(flavor = "multi_thread")]
    async fn links_survive_export_and_import() {
        let (_a, src) = fresh().await;
        for (slug, h) in [(SLUG_A, "h1"), (SLUG_B, "h2")] {
            src.add_share_link(slug, h, Some("u"), ShareFileVersion::Archive, 3, Some(9))
                .await
                .expect("add");
        }
        let mut snap = src.export().await.expect("export");
        assert_eq!(snap.share_links.len(), 2);
        let mut bad = snap.share_links[0].clone();
        bad.slug = "x".into();
        snap.share_links.push(bad);
        let (_b, dst) = fresh().await;
        dst.import(&snap, &set(&["h1"])).await.expect("import");
        let got = dst.all_share_links().await.expect("all");
        assert_eq!(got, vec![snap.share_links[0].clone()]);
    }
}
