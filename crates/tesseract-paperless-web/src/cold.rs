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
//! Readers exist for the S3 copy today; a placement in a tier this build has no
//! reader for is passed over.

use tesseract_paperless::archive_meta::Tier;
use tesseract_paperless::blobs::BlobError;
use tesseract_paperless::kv::ContentSha256;

use crate::state::AppState;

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
        let bytes = match (Tier::parse(&p.tier), &state.replica) {
            (Some(Tier::S3), Some(replica)) => match replica.get_object(&p.locator).await {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("cold: {hash} not read from {}: {e}", p.tier);
                    continue;
                }
            },
            _ => continue,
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
