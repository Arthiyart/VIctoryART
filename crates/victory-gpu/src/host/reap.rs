//! Two opt-in cuts of the per-upload and per-landing driver work, both off
//! by default.
//!
//! - `VICTORY_UPLOAD_RESIDENT=1`: the short-lived staging buffers of
//!   `Host::upload_buffer` and `HostList::upload` are made resident at
//!   creation (`D3D12_HEAP_FLAG_NONE`), without `CREATE_NOT_RESIDENT` and a
//!   `MakeResident()` call each (and, for a list's shared upload buffer, no
//!   wait for its mapping either: only lists recorded after it name it, as
//!   with `VICTORY_UPLOAD_NO_MAP_WAIT`).
//! - `VICTORY_BURY_ASYNC=1`: `bury` leaves the scan of the retired objects
//!   and their drops to a reaper thread that wakes every 16 ms, instead of
//!   the thread that lands flights doing them. It buries synchronously as
//!   before while commit is critical or more than [`most_pending`] retired
//!   objects wait (`VICTORY_BURY_ASYNC_MOST`, 256 unless set, as upstream).
//!
//! From bymsec/victory-rx580 6a174a4 / 33699a5, from ITzNomadic/VIctory
//! ce8f46eb (GPL-3).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// Whether upload and list staging buffers are made resident at creation
/// (`VICTORY_UPLOAD_RESIDENT=1`; off by default).
pub(super) fn upload_resident() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_UPLOAD_RESIDENT");
        if on {
            tracing::info!("upload and list staging buffers made resident at creation (VICTORY_UPLOAD_RESIDENT=1)");
        }
        on
    })
}

/// Whether retired objects are scanned and dropped by the reaper thread
/// (`VICTORY_BURY_ASYNC=1`; off by default).
pub(super) fn bury_async() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_BURY_ASYNC");
        if on {
            tracing::info!(
                most_pending = most_pending(),
                "retired objects dropped by a reaper thread every 16 ms (VICTORY_BURY_ASYNC=1, VICTORY_BURY_ASYNC_MOST)"
            );
        }
        on
    })
}

/// The most retired objects waiting (due or not) under which `bury` leaves
/// them to the reaper (`VICTORY_BURY_ASYNC_MOST`, 256 unless set, as
/// upstream). Here the title retires some 10,000 to 20,000 descriptor
/// references a frame, each waiting the bury lag, so at 256 most landings
/// bury synchronously: the per-frame line counts those fallbacks.
fn most_pending() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_BURY_ASYNC_MOST").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(256)
    })
}

/// The reaper's wake cadence.
const CADENCE: std::time::Duration = std::time::Duration::from_millis(16);

/// Retired objects waiting in `RETIRED`, counted only with [`bury_async`].
static PENDING: AtomicUsize = AtomicUsize::new(0);
/// The newest finished submission `bury` was asked for, for the reaper.
static TARGET: AtomicU64 = AtomicU64::new(0);

/// Since the last frame line: staging buffers made resident at creation
/// (`Host::upload_buffer`, `HostList::upload`), objects the reaper dropped,
/// its passes, and burials done synchronously although
/// [`bury_async`] was on (commit critical, too many waiting).
static STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const UPLOADS: usize = 0;
const LIST_UPLOADS: usize = 1;
const REAPED: usize = 2;
const PASSES: usize = 3;
const FALLBACKS: usize = 4;

/// An upload buffer was made resident at creation.
pub(super) fn upload_made() {
    STATS[UPLOADS].fetch_add(1, Ordering::Relaxed);
}

/// A list's upload buffer was made resident at creation.
pub(super) fn list_upload_made() {
    STATS[LIST_UPLOADS].fetch_add(1, Ordering::Relaxed);
}

/// One object was put in `RETIRED`.
pub(super) fn retired_one() {
    if bury_async() {
        PENDING.fetch_add(1, Ordering::Relaxed);
    }
}

/// `n` objects were taken out of `RETIRED` to be dropped.
pub(super) fn taken(n: usize) {
    if n > 0 && bury_async() {
        let _ = PENDING.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| Some(cur.saturating_sub(n)));
    }
}

/// `bury(finished)` with [`bury_async`]: true when the reaper will do it,
/// false when the caller buries now (off, commit critical, too many waiting,
/// or no reaper thread).
pub(super) fn defer(finished: u64) -> bool {
    bury_async() && defer_on(finished)
}

fn defer_on(finished: u64) -> bool {
    if crate::residency::critical_commit() || PENDING.load(Ordering::Relaxed) > most_pending() {
        STATS[FALLBACKS].fetch_add(1, Ordering::Relaxed);
        return false;
    }
    TARGET.fetch_max(finished, Ordering::Release);
    reaper()
}

/// Starts the reaper thread once; whether it runs.
fn reaper() -> bool {
    static UP: OnceLock<bool> = OnceLock::new();
    *UP.get_or_init(|| {
        std::thread::Builder::new()
            .name("victory-reap".into())
            .spawn(|| {
                let mut seen = 0u64;
                loop {
                    std::thread::sleep(CADENCE);
                    let target = TARGET.load(Ordering::Acquire);
                    // A new target, or objects that were not due at the last
                    // pass may be by now (the lag is taken at each pass).
                    if target == 0 || (target <= seen && PENDING.load(Ordering::Relaxed) == 0) {
                        continue;
                    }
                    seen = target;
                    let _reaping = crate::timeline::span("retired objects reaped");
                    let n = std::panic::catch_unwind(|| super::bury_now(target, None)).unwrap_or(0);
                    STATS[REAPED].fetch_add(n as u64, Ordering::Relaxed);
                    STATS[PASSES].fetch_add(1, Ordering::Relaxed);
                }
            })
            .is_ok()
    })
}

/// For the frame-rate line, when either switch is on.
pub(super) fn line(frames: f64) {
    let resident = upload_resident();
    let reaping = bury_async();
    if !resident && !reaping {
        return;
    }
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    tracing::info!(
        "per frame: staging buffers made resident at creation (VICTORY_UPLOAD_RESIDENT={}) {:.1} uploads, {:.1} list uploads; \
         retired objects dropped by the reaper (VICTORY_BURY_ASYNC={}) {:.0} in {:.1} passes, {:.1} burials done at once \
         (commit critical or over {} waiting), {} waiting now",
        u8::from(resident),
        s[UPLOADS],
        s[LIST_UPLOADS],
        u8::from(reaping),
        s[REAPED],
        s[PASSES],
        s[FALLBACKS],
        most_pending(),
        PENDING.load(Ordering::Relaxed),
    );
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct Flag(Arc<AtomicBool>);
    impl Drop for Flag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    /// What the reaper is handed is dropped, on its thread, once the bury
    /// lag has passed (or by the caller when it falls back).
    #[test]
    fn the_reaper_drops_what_is_due() {
        let lag = super::super::bury_lag();
        let (started, _) = super::super::submissions();
        let at = started + crate::queue::queued() + 1_000;
        let gone = Arc::new(AtomicBool::new(false));
        super::super::retired().push_back((at, super::super::Retired::Any(Box::new(Flag(gone.clone())))));
        if !super::defer_on(at + lag) {
            super::super::bury_now(at + lag, None);
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !gone.load(Ordering::Acquire) && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(gone.load(Ordering::Acquire), "not dropped after the lag");
    }
}
