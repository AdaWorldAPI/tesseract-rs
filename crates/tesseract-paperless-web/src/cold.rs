//! The cold tier's read side (report-rs `RPT-DOCSTORE-1`, A3): an original is
//! read from the local blob directory, and when it is missing there, or no
//! longer matches its hash, from a placement
//! (`tesseract_paperless::archive_meta::placements`).
//!
//! What comes back from a placement is used only if it hashes to the document:
//! the store is outside the archive, and its bytes are checked like any other
//! untrusted input. A good copy is written back to the blob directory, so the
//! next read is local again.
//!
//! Readers exist for the S3 copy and for the configured Graph drive (a
//! `SharePoint` library or a `OneDrive`, `crate::graph`); a placement in a tier
//! this build has no reader for is passed over.
//!
//! # The Graph copy
//!
//! [`graph_pass`] copies the originals of the collections whose chosen cold
//! store is this drive to the Graph drive and records each placement once the
//! upload was confirmed (bytes before address). The choice is an operator's or
//! admin's, among the stores [`allowed`] for the collection
//! (`api_collections::choose_cold`, O-2; for the archive collection the switch
//! on the dashboard); a choice that is no longer allowed is not followed. It never deletes from the drive: a copy that persists there
//! is what lets the archive free its own space (Speicherplatz freigeben, as in
//! `OneDrive`, O-4): drop its local original and read it back from the drive,
//! through [`original_bytes`], when the document is opened.
//!
//! # Speicherplatz freigeben
//!
//! [`free_local`] drops a document's local original once a copy persists on
//! the Graph drive (O-4, T-A3e). "Persists" is checked, not taken from the
//! placement row: the copy is downloaded and hashed first, and only a copy
//! that matches frees the local one. The document, its metadata and its search
//! entry stay; it is not a deletion, so retention does not apply. Opening the
//! document later reads it back and keeps it locally again, as `OneDrive` does
//! with a file whose space was freed; free it again to drop it once more.
//!
//! Only a `SharePoint` or `OneDrive` copy frees space. The archive's S3 copy is
//! its backup, not a cold store a user chose, so it never does.

use std::sync::Arc;

use tesseract_paperless::archive_meta::{Collection, Tier};
use tesseract_paperless::blobs::BlobError;
use tesseract_paperless::kv::ContentSha256;

use crate::graph::GraphConfig;
use crate::s3::ObjectStore;
use crate::state::AppState;

/// The Graph drive of the cold tier: its configuration and the store that
/// reaches it.
pub struct GraphCold {
    pub cfg: GraphConfig,
    pub store: Arc<dyn ObjectStore>,
}

/// What one [`graph_pass`] did.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct GraphPassReport {
    pub copied: usize,
    pub failed: usize,
    /// Documents of the chosen collections that have a copy on the drive now.
    pub placed: usize,
}

/// What the last [`graph_pass`] ended with, for the dashboard.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ColdStatus {
    /// When it ended, milliseconds since the Unix epoch.
    pub checked_at_unix_ms: Option<i64>,
    pub report: GraphPassReport,
    /// The class of the last failure in that pass, if there was one.
    pub error: Option<String>,
}

/// Run [`graph_pass`] and keep its outcome for the dashboard.
pub async fn graph_pass_now(state: &AppState) {
    // One pass at a time: the timer and the switch may both start one.
    let _one = state.cold_pass.lock().await;
    let mut last_error = None;
    let (report, error) = match graph_pass(state, &mut last_error).await {
        Ok(r) => (r, last_error),
        Err(e) => (GraphPassReport::default(), Some(e)),
    };
    if report.copied + report.failed > 0 {
        eprintln!(
            "cold: {} copied to the Graph drive, {} failed",
            report.copied, report.failed
        );
    }
    if let Some(e) = &error {
        eprintln!("cold: last failure of this Graph pass: {e}");
    }
    *state
        .cold_status
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = ColdStatus {
        checked_at_unix_ms: Some(crate::ingest::now_unix_ms()),
        report,
        error,
    };
}

/// The cold stores `collection` may use: what the customer policy names for it.
///
/// Without a policy the archive has one collection and every admitted user sees
/// all of it, so there is nobody to ask but the person at the switch: the
/// archive collection may use the drive that is configured.
#[must_use]
pub fn allowed(state: &AppState, collection: Collection) -> Vec<Tier> {
    match (&state.policy, &state.cold_graph) {
        (Some(policy), _) => policy.cold_stores(collection).to_vec(),
        (None, Some(g)) if collection == Collection::Archive => vec![g.cfg.tier],
        (None, _) => Vec::new(),
    }
}

/// The collections whose chosen cold store is `tier` and still [`allowed`].
///
/// # Errors
/// A metadata read failure.
pub async fn collections_for(state: &AppState, tier: Tier) -> Result<Vec<Collection>, String> {
    let choices = state
        .store
        .meta()
        .cold_choices()
        .await
        .map_err(|e| e.to_string())?;
    Ok(choices
        .values()
        .filter(|c| c.tier == tier && allowed(state, c.collection).contains(&tier))
        .map(|c| c.collection)
        .collect())
}

/// Copy the originals of the collections whose chosen cold store is the Graph
/// drive ([`collections_for`]) that have no placement there yet. A failure is counted, kept in `last_error`
/// and retried by the next pass.
///
/// # Errors
/// A metadata read failure before any copy.
pub async fn graph_pass(
    state: &AppState,
    last_error: &mut Option<String>,
) -> Result<GraphPassReport, String> {
    let mut report = GraphPassReport::default();
    let Some(g) = &state.cold_graph else {
        return Ok(report);
    };
    let chosen = collections_for(state, g.cfg.tier).await?;
    if chosen.is_empty() {
        return Ok(report);
    }
    let meta = state.store.meta();
    let collections = meta.collections().await.map_err(|e| e.to_string())?;
    let trashed = meta.trashed().await.map_err(|e| e.to_string())?;
    let hashes = state.store.hashes().await.map_err(|e| e.to_string())?;
    for hash in hashes {
        let c = collections
            .get(&hash)
            .copied()
            .unwrap_or(Collection::Archive);
        if !chosen.contains(&c) || trashed.contains_key(&hash) {
            continue;
        }
        let placed = meta
            .placements_of(&hash)
            .await
            .map_err(|e| e.to_string())?
            .iter()
            .any(|p| p.tier == g.cfg.tier.as_str());
        if placed {
            report.placed += 1;
            continue;
        }
        // Asked again before every upload: a first pass can run for hours, and
        // turning the copy off must stop it, not only the next one.
        if !collections_for(state, g.cfg.tier).await?.contains(&c) {
            continue;
        }
        match copy_to_graph(state, g, c, &hash).await {
            Ok(true) => {
                report.copied += 1;
                report.placed += 1;
            }
            Ok(false) => {}
            Err(e) => {
                report.failed += 1;
                eprintln!("cold: {hash} not copied to {}: {e}", g.cfg.tier.as_str());
                *last_error = Some(e);
            }
        }
    }
    Ok(report)
}

/// Copy one original to the Graph drive and record its placement. The hash
/// lock is held for the local checks only, never across the upload, so a slow
/// drive never holds up an upload or delete; the document is checked again
/// after the upload, and a document deleted meanwhile gets no placement (its
/// copy stays on the drive). `Ok(false)` when there was nothing to copy.
async fn copy_to_graph(
    state: &AppState,
    g: &GraphCold,
    collection: Collection,
    hash: &str,
) -> Result<bool, String> {
    let key = ContentSha256::from_hex(hash).ok_or("not a hash")?;
    let (bytes, row) = {
        let _held = state.hash_lock(&key).lock_owned().await;
        let Some(row) = state.store.get(hash).await.map_err(|e| e.to_string())? else {
            return Ok(false);
        };
        match original_bytes(state, &key).await? {
            Some(b) => (b, row),
            None => return Ok(false),
        }
    };
    let path = g.cfg.original_path(
        collection,
        row.ingested_at_unix_ms,
        row.filename.as_deref(),
        hash,
    );
    let mime = row.mime;
    let store = g.store.clone();
    let put_path = path.clone();
    tokio::task::spawn_blocking(move || store.put(&put_path, &bytes, &mime))
        .await
        .map_err(|e| format!("upload task: {e}"))?
        .map_err(|e| e.to_string())?;
    let _held = state.hash_lock(&key).lock_owned().await;
    if state
        .store
        .get(hash)
        .await
        .map_err(|e| e.to_string())?
        .is_none()
    {
        return Ok(false);
    }
    state
        .store
        .meta()
        .set_placement(hash, g.cfg.tier, &path, crate::ingest::now_unix_ms())
        .await
        .map_err(|e| e.to_string())?;
    Ok(true)
}

/// The original of `key`: local when it is there and intact, else from the
/// first placement that holds bytes with this hash. `None` when there is no
/// local copy and no placement matches. The caller holds the document's hash
/// lock.
///
/// # Errors
/// A local read that fails for a reason other than a missing or damaged
/// blob, a metadata read failure, or a damaged local copy that no placement
/// could replace (it is never served).
pub async fn original_bytes(
    state: &AppState,
    key: &ContentSha256,
) -> Result<Option<Vec<u8>>, String> {
    let blobs = state.blobs.clone();
    let k = *key;
    let local = tokio::task::spawn_blocking(move || blobs.get(&k))
        .await
        .map_err(|e| format!("blob read task: {e}"))?;
    let damaged = match local {
        Ok(Some(bytes)) => return Ok(Some(bytes)),
        Ok(None) => false,
        Err(BlobError::Tampered { .. }) => {
            eprintln!("cold: the local original of {key:?} is damaged; reading a placement");
            true
        }
        Err(e) => return Err(format!("blob read: {e}")),
    };
    let hash = format!("{key:?}");
    let placements = state
        .store
        .meta()
        .placements_of(&hash)
        .await
        .map_err(|e| format!("placements read: {e}"))?;
    for p in placements {
        let read = match Tier::parse(&p.tier) {
            Some(Tier::S3) => match &state.replica {
                Some(replica) => replica
                    .get_object(&p.locator)
                    .await
                    .map_err(|e| e.to_string()),
                None => continue,
            },
            Some(tier) => match &state.cold_graph {
                Some(g) if g.cfg.tier == tier => {
                    let store = g.store.clone();
                    let locator = p.locator.clone();
                    tokio::task::spawn_blocking(move || store.get(&locator))
                        .await
                        .map_err(|e| format!("read task: {e}"))
                        .and_then(|r| r.map_err(|e| e.to_string()))
                }
                _ => continue,
            },
            None => continue,
        };
        let bytes = match read {
            Ok(b) => b,
            Err(e) => {
                eprintln!("cold: {hash} not read from {}: {e}", p.tier);
                continue;
            }
        };
        if ContentSha256::of(&bytes) != *key {
            eprintln!(
                "cold: {hash}: the copy in {} does not match its hash",
                p.tier
            );
            continue;
        }
        let blobs = state.blobs.clone();
        let refill = bytes.clone();
        let k = *key;
        match tokio::task::spawn_blocking(move || blobs.put(&k, &refill)).await {
            Ok(Ok(_)) => {}
            // Served all the same: the bytes are proven; only the cache missed.
            Ok(Err(e)) => eprintln!("cold: {hash}: local copy not refilled: {e}"),
            Err(e) => eprintln!("cold: {hash}: refill task: {e}"),
        }
        return Ok(Some(bytes));
    }
    if damaged {
        return Err(format!(
            "the local original of {hash} is damaged and no placement holds it"
        ));
    }
    Ok(None)
}

/// Whether `hash` has a placement this build can read: an S3 one when the S3
/// copy is configured, a Graph one in the configured drive's tier. Reads only
/// metadata, never the object.
///
/// # Errors
/// A metadata read failure.
pub async fn has_readable_placement(state: &AppState, hash: &str) -> Result<bool, String> {
    let placements = state
        .store
        .meta()
        .placements_of(hash)
        .await
        .map_err(|e| format!("placements read: {e}"))?;
    Ok(placements.iter().any(|p| match Tier::parse(&p.tier) {
        Some(Tier::S3) => state.replica.is_some(),
        Some(tier) => state
            .cold_graph
            .as_ref()
            .is_some_and(|g| g.cfg.tier == tier),
        None => false,
    }))
}

/// Whether the original of `key` can be served: kept locally, or readable
/// from a placement ([`has_readable_placement`]). A failed metadata read
/// answers by the local copy alone.
pub async fn has_original(state: &AppState, key: &ContentSha256) -> bool {
    if state.blobs.contains(key) {
        return true;
    }
    has_readable_placement(state, &format!("{key:?}"))
        .await
        .unwrap_or(false)
}

/// What [`free_local`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FreeOutcome {
    /// The local original was dropped; a checked copy persists on the drive.
    Freed,
    /// There was no local original to drop (already freed, or never kept).
    AlreadyFree,
    /// No copy on the drive could be confirmed: none placed, the drive is not
    /// configured, it could not be read, or its bytes do not match. The local
    /// original is kept.
    NoPersistingCopy,
}

/// Drop the local original of `key` if a copy on the Graph drive is confirmed
/// to hold the same bytes (downloaded and hashed now). The download runs
/// without the hash lock; the document is checked again under it before the
/// local file is removed, so a document deleted meanwhile is left alone.
///
/// # Errors
/// A metadata read failure, or a local file that cannot be removed.
pub async fn free_local(state: &AppState, key: &ContentSha256) -> Result<FreeOutcome, String> {
    if !state.blobs.contains(key) {
        return Ok(FreeOutcome::AlreadyFree);
    }
    let Some(g) = &state.cold_graph else {
        return Ok(FreeOutcome::NoPersistingCopy);
    };
    let hash = format!("{key:?}");
    let placements = state
        .store
        .meta()
        .placements_of(&hash)
        .await
        .map_err(|e| format!("placements read: {e}"))?;
    let Some(placement) = placements
        .into_iter()
        .find(|p| Tier::parse(&p.tier) == Some(g.cfg.tier) && g.cfg.tier != Tier::S3)
    else {
        return Ok(FreeOutcome::NoPersistingCopy);
    };
    let store = g.store.clone();
    let locator = placement.locator.clone();
    let read = tokio::task::spawn_blocking(move || store.get(&locator))
        .await
        .map_err(|e| format!("read task: {e}"))?;
    match read {
        Ok(bytes) if ContentSha256::of(&bytes) == *key => {}
        Ok(_) => {
            eprintln!(
                "cold: {hash}: the copy in {} does not match its hash; local original kept",
                g.cfg.tier.as_str()
            );
            return Ok(FreeOutcome::NoPersistingCopy);
        }
        Err(e) => {
            eprintln!(
                "cold: {hash}: the copy in {} could not be read ({e}); local original kept",
                g.cfg.tier.as_str()
            );
            return Ok(FreeOutcome::NoPersistingCopy);
        }
    }
    let _held = state.hash_lock(key).lock_owned().await;
    if state
        .store
        .get(&hash)
        .await
        .map_err(|e| e.to_string())?
        .is_none()
    {
        return Ok(FreeOutcome::AlreadyFree);
    }
    let blobs = state.blobs.clone();
    let k = *key;
    tokio::task::spawn_blocking(move || blobs.delete(&k))
        .await
        .map_err(|e| format!("delete task: {e}"))?
        .map_err(|e| format!("local original not removed: {e}"))?;
    Ok(FreeOutcome::Freed)
}
