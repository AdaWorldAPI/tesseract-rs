//! Retention: whether a document may be deleted for good now (report-rs
//! `RPT-DOCSTORE-1`, A3, O-4, T-A3d).
//!
//! A collection's retention period comes from the customer policy, for the
//! mode this archive runs in ([`crate::customers::Mode`]), and runs from the
//! document's upload. Inside it the document is deleted for good only when a
//! deletion decision for it is on record
//! (`tesseract_paperless::archive_meta::deletion_decisions`). Moving it to the
//! trash is not a deletion and stays allowed; the trash's own delete, emptying
//! it, and the automatic purge all go through [`hold`].
//!
//! Only a decision recorded after the document's current upload counts: once
//! a document is deleted and the same bytes are uploaded again, the earlier
//! decision is about the earlier document.

use tesseract_paperless::archive_meta::Collection;
use tesseract_paperless::store::StoreError;

use crate::state::AppState;

/// One day in milliseconds.
const DAY_MS: i64 = 24 * 60 * 60 * 1000;

/// Whether a document may be deleted for good now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hold {
    /// No retention period holds it (none configured, or it has passed, or
    /// the document is gone).
    Free,
    /// Inside its retention period, and a decision on record allows the
    /// deletion.
    Decided,
    /// Inside its retention period until this moment (milliseconds since the
    /// epoch), and no decision allows the deletion.
    Until(i64),
}

/// When a document of `collection` uploaded at `ingested_ms` leaves its
/// retention period, if the policy names one for this archive's mode.
pub fn retained_until(state: &AppState, collection: Collection, ingested_ms: i64) -> Option<i64> {
    let days = state
        .policy
        .as_ref()?
        .retention_days(collection, state.mode)?;
    Some(ingested_ms.saturating_add(i64::from(days).saturating_mul(DAY_MS)))
}

/// Whether `hash` may be deleted for good at `now_ms`. The caller holds the
/// document's hash lock, so the answer holds until it lets go.
///
/// # Errors
/// A store read failure; the caller then does not delete.
pub async fn hold(state: &AppState, hash: &str, now_ms: i64) -> Result<Hold, StoreError> {
    let Some(row) = state.store.get(hash).await? else {
        return Ok(Hold::Free);
    };
    let meta = state.store.meta();
    let collection = meta.collection_of(hash).await?;
    let Some(until) = retained_until(state, collection, row.ingested_at_unix_ms) else {
        return Ok(Hold::Free);
    };
    if now_ms >= until {
        return Ok(Hold::Free);
    }
    let decided =
        meta.deletion_decisions_of(hash).await?.iter().any(|d| {
            d.decision_kind().is_some() && d.decided_at_unix_ms >= row.ingested_at_unix_ms
        });
    Ok(if decided {
        Hold::Decided
    } else {
        Hold::Until(until)
    })
}

/// `YYYY-MM-DD` (UTC) of a moment in milliseconds, for messages.
pub fn day_of(ms: i64) -> String {
    let (y, m, d) = crate::s3::civil_from_days(ms.div_euclid(DAY_MS));
    format!("{y:04}-{m:02}-{d:02}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn day_of_reads_utc_days() {
        assert_eq!(day_of(0), "1970-01-01");
        assert_eq!(day_of(1_700_000_000_000), "2023-11-14");
        assert_eq!(day_of(-1), "1969-12-31");
    }
}
