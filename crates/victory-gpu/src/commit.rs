//! The PC's commit headroom, and what our caches do about it.
//!
//! From ReTerryDavis/ReVIctory 3a4aeb18e (ported by hand, the histories are
//! unrelated; its prelude pool is already here as `VICTORY_PRELUDE_POOL`, its
//! shared windows are not ported).
//!
//! Everything the layer holds counts against the PC's commit limit (its
//! memory plus the page file), the card's own memory too: on the RX 9070
//! XT's driver 1 GiB of buffers in the card's own memory raised the
//! process's private bytes by 1,026 MB and the commit charge by 1,033 MB
//! (upstream `tests/allocator_memory.rs`). When nothing is left to commit
//! every allocation fails, the title's too: upstream's play-20261128-120507
//! had 216 MB left, and the title's file reads failed with
//! ERROR_NO_SYSTEM_RESOURCES.
//!
//! The sweep samples the headroom once a second ([`sample`]):
//! - under the low line (`VICTORY_COMMIT_LOW_MB`; upstream 8192, here unset
//!   = off: a 16 GB PC sits under it for good, and the shorter keeping means
//!   uploads again) host textures keep what is idle for 30 s at most, two
//!   empty blocks of textures stay and one of staging buffers, spare scratch
//!   chunks up to 128 MB, 16 spare batch buffers;
//! - under the floor (`VICTORY_COMMIT_FLOOR_MB`, 4096; left again 2 GiB
//!   above it) the valve ([`pressed`], [`valve`]) lets go of every cache that
//!   can be made again: idle windows of title memory and staging buffers
//!   after 2 s, idle host textures after 3 s, every empty block, spare
//!   scratch chunks, batch buffers and preludes, and the heap's free pages.
//!
//! After a release that gave back less than 128 MB the valve rests for 10 s
//! while more than 1 GiB is left (`VICTORY_COMMIT_BACKOFF`, on unless `0`;
//! from eikkapine/victory-amd ecd57c1d38).
//!
//! `VICTORY_COMMIT_VALVE=1` turns it on (off unless set: it overlaps
//! `crate::residency`, which the launcher turns on, and while engaged it
//! makes things again every second).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

const MIB: u64 = 1 << 20;

/// Whether the headroom is looked at (`VICTORY_COMMIT_VALVE=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COMMIT_VALVE").is_some_and(|v| v != "0"))
}

/// A size in MiB from `name`, or `default` bytes.
fn mib_setting(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok()).map_or(default, |mb| mb * MIB)
}

/// Under this much commit left the caches keep less (`VICTORY_COMMIT_LOW_MB`;
/// unset or 0: never).
fn low_line() -> u64 {
    static BYTES: OnceLock<u64> = OnceLock::new();
    *BYTES.get_or_init(|| mib_setting("VICTORY_COMMIT_LOW_MB", 0))
}

/// Under this much commit left the valve lets go of everything that can be
/// made again (`VICTORY_COMMIT_FLOOR_MB`, 4096).
pub(crate) const FLOOR: u64 = 4 << 30;

fn floor() -> u64 {
    static BYTES: OnceLock<u64> = OnceLock::new();
    *BYTES.get_or_init(|| mib_setting("VICTORY_COMMIT_FLOOR_MB", FLOOR))
}

/// The valve lets go again only this far above the floor.
const AGAIN: u64 = 2 << 30;

static HEADROOM: AtomicU64 = AtomicU64::new(u64::MAX);
static PRESSED: AtomicBool = AtomicBool::new(false);
static LOW_NOW: AtomicBool = AtomicBool::new(false);

fn commit_left() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    (unsafe { GlobalMemoryStatusEx(&mut m) } != 0).then_some(m.ullAvailPageFile)
}

/// Whether the valve is engaged after a sample of `left` bytes, it having
/// been `was`: under `floor`, and until `floor` + [`AGAIN`].
fn next_pressed(was: bool, left: u64, floor: u64) -> bool {
    if was { left < floor + AGAIN } else { left < floor }
}

/// Samples the commit left (the sweep, once a second). A failed query keeps
/// the last state.
pub(crate) fn sample() {
    if !on() {
        return;
    }
    let Some(left) = commit_left() else { return };
    HEADROOM.store(left, Relaxed);
    LOW_NOW.store(left < low_line(), Relaxed);
    let was = PRESSED.load(Relaxed);
    let now = next_pressed(was, left, floor());
    if now != was {
        PRESSED.store(now, Relaxed);
        if !now {
            tracing::info!("commit valve released: {} MB left to commit", left / MIB);
        }
    }
}

fn headroom() -> Option<u64> {
    let left = HEADROOM.load(Relaxed);
    (left != u64::MAX).then_some(left)
}

/// Under the low line (or the floor): the caches keep less.
pub(crate) fn low() -> bool {
    on() && (LOW_NOW.load(Relaxed) || PRESSED.load(Relaxed))
}

/// Under the floor: everything that can be made again goes ([`valve`]),
/// but for a while after a release that gave next to nothing back
/// ([`backing_off`]).
pub(crate) fn pressed() -> bool {
    on() && PRESSED.load(Relaxed) && !backing_off()
}

// From eikkapine/victory-amd ecd57c1d38 (its futile-reclaim back-off, on our
// valve). A PC whose commit settles under the floor for good (a small page
// file) had every cache let go and made again each second, for next to
// nothing back: upstream, with free commit held at 2.3 GB, 10.5 -> 24.4 fps
// with the back-off.

/// A release that gave back less than this was for nothing.
const FUTILE: u64 = 128 * MIB;
/// For this long after one, being under the floor alone is only "low".
const BACKOFF_MS: u64 = 10_000;
/// Under this much left the valve acts whatever came of the last release.
const BACKOFF_FLOOR: u64 = 1 << 30;
static FUTILE_UNTIL_MS: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_COMMIT_BACKOFF` (on unless `0`; only with the valve on).
fn backoff_on() -> bool {
    crate::toggled!("VICTORY_COMMIT_BACKOFF")
}

/// Whether the valve rests after a futile release ([`soften`]).
fn backing_off() -> bool {
    backoff_on()
        && soften(
            crate::host::now_ms() < FUTILE_UNTIL_MS.load(Relaxed),
            headroom().unwrap_or(u64::MAX),
        )
}

/// Whether the valve rests: a release just proved futile and more than
/// [`BACKOFF_FLOOR`] is still left to commit.
fn soften(futile: bool, left: u64) -> bool {
    futile && left >= BACKOFF_FLOOR
}

/// The longest a cache of the card's memory keeps something idle, in
/// milliseconds, given what it would keep it for: 30 s under the low line,
/// 3 s under the floor.
pub(crate) fn card_idle_ms(kept: u64) -> u64 {
    if pressed() {
        kept.min(3_000)
    } else if low() {
        kept.min(30_000)
    } else {
        kept
    }
}

static ENGAGED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static COMPACTED_AT: AtomicU64 = AtomicU64::new(0);
static WAS_ENGAGED: AtomicBool = AtomicBool::new(false);

fn private_bytes() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    c.PagefileUsage as u64
}

/// Gives the process heap's free pages back (`HeapCompact`), at most every
/// ten seconds.
fn compact_heap() {
    let now = crate::host::now_ms();
    let last = COMPACTED_AT.load(Relaxed);
    if last != 0 && now < last + 10_000 {
        return;
    }
    COMPACTED_AT.store(now.max(1), Relaxed);
    use windows_sys::Win32::System::Memory::{GetProcessHeap, HeapCompact};
    // SAFETY: the process heap, which lives as long as the process.
    unsafe { HeapCompact(GetProcessHeap(), 0) };
}

/// Each sweep while [`pressed`]: `release` lets go of the caches the caller
/// owns; then the heap's free pages. Said once when the valve first engages.
pub(crate) fn valve(release: impl FnOnce()) {
    if !(on() && PRESSED.load(Relaxed)) {
        WAS_ENGAGED.store(false, Relaxed);
        return;
    }
    if backing_off() {
        return;
    }
    let before = private_bytes();
    release();
    compact_heap();
    let after = private_bytes();
    let given = before.saturating_sub(after);
    // From eikkapine/victory-amd ecd57c1d38: next to nothing came back.
    if backoff_on() && given < FUTILE {
        let now = crate::host::now_ms();
        if FUTILE_UNTIL_MS.swap(now + BACKOFF_MS, Relaxed) <= now {
            tracing::info!(
                given_mib = given / MIB,
                "commit valve gave next to nothing back: under the floor alone it rests for 10 s (VICTORY_COMMIT_BACKOFF=0: never)"
            );
        }
    }
    ENGAGED[1].fetch_add(1, Relaxed);
    ENGAGED[2].fetch_add(given, Relaxed);
    if !WAS_ENGAGED.swap(true, Relaxed) {
        let n = ENGAGED[0].fetch_add(1, Relaxed) + 1;
        let left = headroom().unwrap_or(0) / MIB;
        tracing::warn!(
            "commit valve engaged ({n} times; VICTORY_COMMIT_VALVE): {left} MB left to commit, under {} MB \
             (VICTORY_COMMIT_FLOOR_MB): every cache that can be made again goes while under {} MB; {} MB \
             private given back at once, {} MB private now",
            floor() / MIB,
            (floor() + AGAIN) / MIB,
            given / MIB,
            after / MIB,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    #[test]
    fn the_valve_engages_under_the_floor_and_lets_go_above_it_with_room() {
        let floor = 4 * GIB;
        assert!(!next_pressed(false, 5 * GIB, floor));
        assert!(!next_pressed(false, floor, floor));
        assert!(next_pressed(false, floor - 1, floor));
        // Engaged: stays so until 2 GiB above the floor.
        assert!(next_pressed(true, 5 * GIB, floor));
        assert!(next_pressed(true, 6 * GIB - 1, floor));
        assert!(!next_pressed(true, 6 * GIB, floor));
    }

    #[test]
    fn the_valve_rests_after_a_futile_release_above_a_floor() {
        assert!(soften(true, 2 * GIB));
        assert!(!soften(false, 2 * GIB));
        assert!(!soften(true, GIB / 2));
        assert!(soften(true, GIB));
    }
}
