//! Waits at the hottest global locks the title's recording threads and the
//! submitting lane take per draw, dispatch and view (`VICTORY_LOCK_STATS=1`;
//! off by default), and the switch for the lighter ways to take some of them
//! (`VICTORY_LOCKS_LIGHT=1`; off by default).
//!
//! With the stats on, a lock is first tried; only when it is held elsewhere
//! is the wait timed. The frame line gives per lock the acquisitions, those
//! that waited and the microseconds waited, per frame. Off, a lock is taken
//! as before (one load of a switch read once).
//!
//! The pattern (read-mostly tables behind a reader-writer lock, no scan
//! under a lock where a count does) is after xcl-dev/xcl 4d6d4a7741 and
//! 51182d0175 (ideas only, no code: the structures differ).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard, TryLockError};

/// The locks counted.
#[derive(Clone, Copy)]
pub(crate) enum L {
    /// `resource::TARGETS_AT` (alias lookups per shader view).
    TargetsAt,
    /// `resource::TEXTURES` (texture made and released; the sweeps).
    Textures,
    /// `draw::PAINTED_AT` (first looks of uploads).
    PaintedAt,
    /// `draw::IN_PLACE_RANGES` (indirect executions in place).
    InPlaceRanges,
    /// `draw::ARGUMENT_COPIES` (indirect batches opened).
    ArgumentCopies,
    /// `texture::HOST_WRITTEN` (per texture slot brought up to date).
    HostWritten,
    /// `texture::STAGING` (staged textures).
    Staging,
    /// `shadow::LOOSE` (windows of title memory).
    Loose,
    /// `shadow::EXACT` (views' own copies).
    Exact,
    /// `descriptor::host::HostHeap`'s dynamic slots (taken once a table, or
    /// a block of tables, by the recording threads; given back by landings).
    // From readmet3xt-lab/foxhound dd2f75f955 (`VICTORY_DYNAMIC_WAIT_COUNT`),
    // counted here with the other hot locks.
    Dynamic,
    /// `descriptor::host::HostHeap`'s queue of textures picked by index (each
    /// shard's, `VICTORY_TEXTURE_SHARDS`): taken for every texture view a
    /// recording thread writes or a draw makes, and by the texture pass.
    HostTextures,
    /// `descriptor::host::HostHeap`'s memory of placed texture views
    /// (`placed`), as a slot's write takes it.
    HostPlaced,
}

const COUNT: usize = 12;
const NAMES: [&str; COUNT] = [
    "TARGETS_AT",
    "TEXTURES",
    "PAINTED_AT",
    "IN_PLACE_RANGES",
    "ARGUMENT_COPIES",
    "HOST_WRITTEN",
    "STAGING",
    "LOOSE",
    "EXACT",
    "DYNAMIC",
    "HOST_TEXTURES",
    "HOST_PLACED",
];

/// Since the last line, per lock: acquisitions, those that waited, and
/// nanoseconds waited.
static WAITS: [[AtomicU64; 3]; COUNT] = [const { [const { AtomicU64::new(0) }; 3] }; COUNT];

/// Whether lock waits are counted (`VICTORY_LOCK_STATS=1`).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LOCK_STATS").is_some_and(|v| v == "1"))
}

/// Whether the lighter ways to take some hot locks are used
/// (`VICTORY_LOCKS_LIGHT=1`): `shadow::exact` finds a copy it has under the
/// readers' lock, `texture::forget` walks `HOST_WRITTEN_AT` only for a
/// texture the host wrote, `draw::in_place_indirect` counts in shards.
pub(crate) fn light() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LOCKS_LIGHT").is_some_and(|v| v == "1"))
}

fn note(which: L, waited: Option<std::time::Instant>) {
    let w = &WAITS[which as usize];
    w[0].fetch_add(1, Relaxed);
    if let Some(began) = waited {
        w[1].fetch_add(1, Relaxed);
        w[2].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
    }
}

/// `m` locked (a poisoned lock is taken as it is), its wait counted.
pub(crate) fn lock<T>(which: L, m: &Mutex<T>) -> MutexGuard<'_, T> {
    if !on() {
        return m.lock().unwrap_or_else(|e| e.into_inner());
    }
    match m.try_lock() {
        Ok(g) => {
            note(which, None);
            g
        }
        Err(TryLockError::Poisoned(e)) => {
            note(which, None);
            e.into_inner()
        }
        Err(TryLockError::WouldBlock) => {
            let began = std::time::Instant::now();
            let g = m.lock().unwrap_or_else(|e| e.into_inner());
            note(which, Some(began));
            g
        }
    }
}

/// `l` locked for reading, its wait counted.
pub(crate) fn read<T>(which: L, l: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    if !on() {
        return l.read().unwrap_or_else(|e| e.into_inner());
    }
    match l.try_read() {
        Ok(g) => {
            note(which, None);
            g
        }
        Err(TryLockError::Poisoned(e)) => {
            note(which, None);
            e.into_inner()
        }
        Err(TryLockError::WouldBlock) => {
            let began = std::time::Instant::now();
            let g = l.read().unwrap_or_else(|e| e.into_inner());
            note(which, Some(began));
            g
        }
    }
}

/// `l` locked for writing, its wait counted.
pub(crate) fn write<T>(which: L, l: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    if !on() {
        return l.write().unwrap_or_else(|e| e.into_inner());
    }
    match l.try_write() {
        Ok(g) => {
            note(which, None);
            g
        }
        Err(TryLockError::Poisoned(e)) => {
            note(which, None);
            e.into_inner()
        }
        Err(TryLockError::WouldBlock) => {
            let began = std::time::Instant::now();
            let g = l.write().unwrap_or_else(|e| e.into_inner());
            note(which, Some(began));
            g
        }
    }
}

/// [`read`] of a lock whose readers are spread (`crate::sharded`): it has no
/// try, so with the stats on an acquisition that took 2 us or more counts as
/// waited for, with its time.
pub(crate) fn read_sharded<T>(which: L, l: &crate::sharded::Sharded<T>) -> crate::sharded::ReadGuard<'_, T> {
    if !on() {
        return l.read();
    }
    let began = std::time::Instant::now();
    let g = l.read();
    note(which, (began.elapsed().as_nanos() >= 2000).then_some(began));
    g
}

/// [`write`] of a lock whose readers are spread, as [`read_sharded`].
pub(crate) fn write_sharded<T>(which: L, l: &crate::sharded::Sharded<T>) -> crate::sharded::WriteGuard<'_, T> {
    if !on() {
        return l.write();
    }
    let began = std::time::Instant::now();
    let g = l.write();
    note(which, (began.elapsed().as_nanos() >= 2000).then_some(began));
    g
}

/// [`read`] of a table read far more often than written
/// (`crate::read_mostly`, `VICTORY_SHADOW_SHARDED`): first tried, as [`read`].
pub(crate) fn read_mostly<T>(
    which: L,
    l: &'static crate::read_mostly::ReadMostly<T>,
) -> crate::read_mostly::ReadGuard<'static, T> {
    if !on() {
        return l.read().unwrap_or_else(|e| e.into_inner());
    }
    if let Some(g) = l.try_read() {
        note(which, None);
        return g;
    }
    let began = std::time::Instant::now();
    let g = l.read().unwrap_or_else(|e| e.into_inner());
    note(which, Some(began));
    g
}

/// [`write`] of a table read far more often than written, as [`read_mostly`].
pub(crate) fn write_mostly<T>(
    which: L,
    l: &'static crate::read_mostly::ReadMostly<T>,
) -> crate::read_mostly::WriteGuard<'static, T> {
    if !on() {
        return l.write().unwrap_or_else(|e| e.into_inner());
    }
    if let Some(g) = l.try_write() {
        note(which, None);
        return g;
    }
    let began = std::time::Instant::now();
    let g = l.write().unwrap_or_else(|e| e.into_inner());
    note(which, Some(began));
    g
}

/// The counts since the last call, per lock: name, acquisitions, waits,
/// nanoseconds waited; zeroed.
fn take() -> Vec<(&'static str, [u64; 3])> {
    NAMES.iter().zip(&WAITS).map(|(&name, w)| (name, [0, 1, 2].map(|i| w[i].swap(0, Relaxed)))).collect()
}

/// With the frame line (stats on): per lock, acquisitions, waits and
/// microseconds waited per frame over `frames`, the locks waited at longest
/// first.
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let mut all = take();
    all.retain(|(_, [n, _, _])| *n > 0);
    if all.is_empty() {
        return;
    }
    all.sort_by_key(|(_, [_, _, ns])| std::cmp::Reverse(*ns));
    let parts: Vec<String> = all
        .iter()
        .map(|(name, [n, w, ns])| {
            format!("{name}: {:.0} taken, {:.1} waited, {:.0} us", *n as f64 / frames, *w as f64 / frames, *ns as f64 / 1000.0 / frames)
        })
        .collect();
    tracing::info!("lock waits per frame (VICTORY_LOCK_STATS; VICTORY_LOCKS_LIGHT={}): {}", u8::from(light()), parts.join("; "));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_held_lock_is_counted_as_waited_for() {
        // `on()` reads the environment once; the counting itself is tested.
        let m = Mutex::new(0u32);
        note(L::Exact, None);
        {
            let _g = m.lock().unwrap();
            let began = std::time::Instant::now();
            note(L::Exact, Some(began));
        }
        let all = take();
        let exact = all.iter().find(|(n, _)| *n == "EXACT").unwrap().1;
        assert_eq!(exact[0], 2);
        assert_eq!(exact[1], 1);
        assert!(take().iter().all(|(_, c)| c[0] == 0));
    }

    #[test]
    fn locks_are_taken_with_the_stats_off_or_on() {
        let m = Mutex::new(1u32);
        *lock(L::Staging, &m) += 1;
        let l = RwLock::new(2u32);
        *write(L::Loose, &l) += 1;
        assert_eq!(*read(L::Loose, &l), 3);
        assert_eq!(*m.lock().unwrap(), 2);
    }
}
