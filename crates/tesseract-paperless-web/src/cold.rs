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
//! admin's, among the stores the customer policy allows the collection
//! (`api_collections::choose_cold`, O-2); a choice the policy no longer allows
//! is not followed. It never deletes from the drive: a copy that persists there
//! is what lets the archive free its own space (Speicherplatz freigeben, as in
//! `OneDrive`, O-4): drop its local original and read it back from the drive,
//! through [`original_bytes`], when the document is opened.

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
}

/// The collections whose chosen cold store is `tier` and still allowed by the
/// policy. Without a policy no collection has a cold store.
///
/// # Errors
/// A metadata read failure.
pub async fn collections_for(state: &AppState, tier: Tier) -> Result<Vec<Collection>, String> {
    let Some(policy) = &state.policy else {
        return Ok(Vec::new());
    };
    let choices = state
        .store
        .meta()
        .cold_choices()
        .await
        .map_err(|e| e.to_string())?;
    Ok(choices
        .values()
        .filter(|c| c.tier == tier && policy.cold_stores(c.collection).contains(&tier))
        .map(|c| c.collection)
        .collect())
}

/// Copy the originals of the collections whose chosen cold store is the Graph
/// drive ([`collections_for`]) that have no placement there yet. A failure is counted and retried by the next pass.
///
/// # Errors
/// A metadata read failure before any copy.
pub async fn graph_pass(state: &AppState) -> Result<GraphPassReport, String> {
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
            continue;
        }
        match copy_to_graph(state, g, &hash).await {
            Ok(true) => report.copied += 1,
            Ok(false) => {}
            Err(e) => {
                report.failed += 1;
                eprintln!("cold: {hash} not copied to {}: {e}", g.cfg.tier.as_str());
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
async fn copy_to_graph(state: &AppState, g: &GraphCold, hash: &str) -> Result<bool, String> {
    let key = ContentSha256::from_hex(hash).ok_or("not a hash")?;
    let bytes = {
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
        match original_bytes(state, &key).await? {
            Some(b) => b,
            None => return Ok(false),
        }
    };
    let path = g.cfg.original_path(hash);
    let store = g.store.clone();
    let put_path = path.clone();
    tokio::task::spawn_blocking(move || store.put(&put_path, &bytes, "application/octet-stream"))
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
