//! `VICTORY_STAGING_FREE=1` (off by default): a title texture's staging
//! bytes (its detiled copy in upload memory) go once its host copy holds
//! them, instead of only with the idle staging buffer.
//!
//! A staging buffer is the texture detiled, a third copy beside title
//! memory (tiled) and the host copy on the card, kept so that an unchanged
//! texture is not uploaded again. What tells it unchanged is the check at
//! each submission that samples it (`Staging::refresh`): the write watch, the
//! guards, a digest of title memory, kept in its `last`. None of them reads
//! the detiled bytes: those are read only by the copies into the host copy,
//! and written only by a detiling, which writes every subresource anew. So
//! the bytes go and `last` stays: a texture still unchanged is passed over as
//! before, and one that changed takes a piece of the pool again for the
//! detiling it needed anyway (`Staging::bytes_to_fill`). The staging buffers
//! were let go only when idle (`super::let_go_idle`, 10 s to minutes by the
//! free memory): 2,246 of them, 2.1 GB, at the end of run 24, and blocks of
//! the staging pool held for textures uploaded once.
//!
//! When the bytes may go (the once-a-second sweep, `super::let_go_idle`):
//! - the table alone holds the staging (`Arc::strong_count == 1`): no list
//!   recorded or running names it (a list holds what it recorded an upload
//!   or a check of until its reset, after the card ran it), nor an upload
//!   ahead (held through its fence wait). This is the very rule by which the
//!   sweep lets go of a whole idle staging buffer, its bytes with it; the
//!   sweep holds the table's lock, so no list takes it meanwhile;
//! - its host copy holds them: uploaded and not dirty (a detiling sets
//!   `dirty` under the bytes' lock, which the sweep looks under);
//! - not detiled into for [`QUIET_MS`] and [`QUIET_FRAMES`] (a texture the
//!   title rewrites every few frames keeps its piece);
//! - not a texture made level by level (`crate::tiles`: a held level is
//!   copied again from the bytes about a second later without a detiling).
//!
//! And they are retired (`crate::host::retire`), not dropped: they go back
//! once every submission begun or queued by now has finished, as other
//! objects the host lets go while submissions are in the air.
//!
//! A copy is recorded only from bytes there (a list's upload, a prelude's,
//! an upload ahead); one that found none (never, by the rules above) copies
//! nothing, the host copy is not taken to hold anything, and the next check
//! reads the texture again ([`missed`]).
//!
//! `VICTORY_STAGING_FREE=0` keeps the bytes as before and only says the line
//! (for the other half of an A/B pair). The line, about once a minute:
//! `texture staging (VICTORY_STAGING_FREE)`: staging MB held now, bytes let
//! go after their upload and made again since the start.
//!
//! From zortos293/XSEmu 310df275 + e305cc10 + 02bd26d7 (zortos293,
//! `VICTORY_STAGING_AFTER_UPLOAD`), GPL-3.0-or-later; adapted: freed only
//! while the table alone holds the staging (their own `Arc` of the bytes in
//! each list and the prelude pin to the submission are not needed then), no
//! card detiling in this tree.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;

/// Whether the bytes go after their upload (`VICTORY_STAGING_FREE=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_STAGING_FREE").is_ok_and(|v| v.trim() == "1"))
}

/// Whether the line is said: the switch set, to 1 or 0.
fn said() -> bool {
    static SAID: OnceLock<bool> = OnceLock::new();
    *SAID.get_or_init(|| std::env::var_os("VICTORY_STAGING_FREE").is_some())
}

/// Since the bytes were last detiled into (or made), at least this long and
/// this many frames before they go.
pub(super) const QUIET_MS: u64 = 1000;
pub(super) const QUIET_FRAMES: u64 = 4;

/// Whether a staging buffer the table alone holds lets go of its bytes now:
/// its host copy holds them (`uploaded`, not `dirty`), they were not detiled
/// into lately (`quiet`), and it is not a texture made level by level.
pub(super) fn bytes_go(uploaded: bool, dirty: bool, quiet: bool, on_demand: bool) -> bool {
    uploaded && !dirty && quiet && !on_demand
}

/// Since the start: staging buffers whose bytes went and those bytes; bytes
/// made again for a detiling and their bytes; detilings that could make
/// none (the texture read again later); copies that found none.
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

pub(super) fn made_again(bytes: u64) {
    COUNTS[2].fetch_add(1, Relaxed);
    COUNTS[3].fetch_add(bytes, Relaxed);
}

pub(super) fn not_made() {
    COUNTS[4].fetch_add(1, Relaxed);
}

/// A copy found the staging buffer without bytes: nothing was copied, so
/// the host copy is not taken to hold anything, and the next check reads the
/// texture again and detiles (`dirty`: the next list uploads it).
pub(super) fn missed(staging: &super::Staging) {
    COUNTS[5].fetch_add(1, Relaxed);
    *staging.holds.lock().unwrap_or_else(|e| e.into_inner()) = None;
    staging.lost.store(true, Relaxed);
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| tracing::warn!("VICTORY_STAGING_FREE: a texture upload found its staging bytes gone: not copied, read again"));
}

/// The sweep let go of `n` staging buffers' bytes, `bytes` of them; about
/// once a minute (every 60th sweep) the line.
pub(super) fn swept(n: u64, bytes: u64) {
    if n > 0 {
        COUNTS[0].fetch_add(n, Relaxed);
        COUNTS[1].fetch_add(bytes, Relaxed);
        crate::host::trail(|| format!("sweep: the bytes of {n} staging buffers let go after their upload ({} KiB)", bytes >> 10));
    }
    line();
}

/// The line (see the file), every 60th call.
fn line() {
    static CALLS: AtomicU64 = AtomicU64::new(0);
    if !said() || !CALLS.fetch_add(1, Relaxed).is_multiple_of(60) {
        return;
    }
    let mb = |b: u64| b as f64 / (1u64 << 20) as f64;
    let c = COUNTS.each_ref().map(|n| n.load(Relaxed));
    tracing::info!(
        "texture staging (VICTORY_STAGING_FREE={}): {:.0} MB held now in {} staging buffers; since the start bytes let go after \
         their upload {} ({:.0} MB), made again for a detiling {} ({:.0} MB), could not be made {}, copies that found none {}",
        u8::from(on()),
        mb(super::live_staging_bytes()),
        super::STAGED[0].load(Relaxed),
        c[0],
        mb(c[1]),
        c[2],
        mb(c[3]),
        c[4],
        c[5],
    );
}

/// The line also with the switch off (`VICTORY_STAGING_FREE=0`): the sweep
/// calls it then.
pub(super) fn line_only() {
    if said() {
        line();
    }
}

#[cfg(test)]
mod tests {
    use super::bytes_go;

    /// Uploaded, clean and quiet: they go.
    #[test]
    fn staging_free_goes_once_uploaded_clean_and_quiet() {
        assert!(bytes_go(true, false, true, false));
    }

    /// Never uploaded, or detiled since the last upload: the host copy does
    /// not hold them.
    #[test]
    fn staging_free_stays_while_dirty_or_never_uploaded() {
        assert!(!bytes_go(false, false, true, false));
        assert!(!bytes_go(false, true, true, false));
        assert!(!bytes_go(true, true, true, false));
    }

    /// Detiled into lately: kept.
    #[test]
    fn staging_free_stays_while_lately_detiled() {
        assert!(!bytes_go(true, false, false, false));
    }

    /// Levels on demand copy again from the bytes without a detiling.
    #[test]
    fn staging_free_kept_for_levels_on_demand() {
        assert!(!bytes_go(true, false, true, true));
    }
}
