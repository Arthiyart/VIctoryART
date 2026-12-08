//! Idle windows of title memory unpinned from the slots that hold them
//! (`VICTORY_UNPIN_IDLE=1`; off by default: a long-play memory switch).
//!
//! A window outside buffers ([`super::let_go_idle`]) goes only when its
//! host buffer is referenced by the window alone; a title slot made from a
//! buffer view keeps the buffer it views (`HostHeap::kept`), so a window
//! the world streamed in once, and that a slot of the title's heap still
//! shows, stays for as long as the title leaves that slot as it is: read or
//! not. On a PC of 16 GB those are a long play's growing memory.
//!
//! Every 3 s, in the sweep (only with no submission in the air), the
//! windows that
//! - only the table of windows holds (no list not yet reset reads them, no
//!   heap pass keeps their range),
//! - nothing asked for for at least `max(15 s, the sweep's idle time for
//!   the free memory left)` and 4 frames,
//! - and whose host buffer something else references (slots),
//!
//! have the title slots that keep their buffer unmade (null, the buffer
//! retired from the slot): the next sweep lets the window go. Exact: a slot
//! unmade is made again from the same record before anything reads it (the
//! heap side, `crate::descriptor::host` `unpin`, says how); a window asked
//! for while its slots were being unmade has them made again at once.
//!
//! The walk over the heaps' slots takes at most `VICTORY_UNPIN_IDLE_US`
//! (2,000 unless set) of the submitting thread a time, and goes on where it
//! stopped the next time.
//!
//! Its line, every minute with something done: "idle windows unpinned
//! (VICTORY_UNPIN_IDLE) in the last minute: N MB of N windows unpinned
//! (N slots unmade, ...), N MB of N windows let go since".
//!
//! From hingeowl/Darner cde5681a (hingeowl), adapted from
//! ReTerryDavis/ReVIctory 5c47b6d8bc (zeex64; Darner leaves out its
//! `heap_buffer_pass` VirtualQuery probe, which cost p95/p99 there).

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::core::Interface;

use super::{LOOSE, Shadow};

/// Whether it is asked for (`VICTORY_UNPIN_IDLE=1`). Read once.
fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_UNPIN_IDLE");
        if on {
            tracing::info!(
                budget_us = budget_us(),
                "VICTORY_UNPIN_IDLE=1: every 3 s, title slots holding windows of title memory idle for 15 s or more are unmade, so the sweep lets the windows go"
            );
        }
        on
    })
}

/// The most of the submitting thread a walk takes, in microseconds
/// (`VICTORY_UNPIN_IDLE_US`, 2,000 unless set).
fn budget_us() -> u64 {
    static US: OnceLock<u64> = OnceLock::new();
    *US.get_or_init(|| {
        std::env::var("VICTORY_UNPIN_IDLE_US").ok().and_then(|v| v.trim().parse().ok()).filter(|&us| us > 0).unwrap_or(2_000)
    })
}

/// Between walks.
const EVERY_MS: u64 = 3_000;
/// The least a window is idle for.
const LEAST_IDLE_MS: u64 = 15_000;
/// And the frames (as the sweep).
const IDLE_FRAMES: u64 = 4;
/// The most windows taken a walk.
const MOST: usize = 4096;

/// Since the last line: windows unpinned and their bytes, slots unmade,
/// slots left (made by a list's own copy; read this frame), windows
/// unpinned and let go since and their bytes, walks whole,
/// walks cut short, walks not made (submissions in the air), the walks'
/// microseconds.
static STATS: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];
const UNPINNED: usize = 0;
const UNPINNED_BYTES: usize = 1;
const UNMADE: usize = 2;
const UNKEYED: usize = 3;
const FRESH: usize = 4;
const FREED: usize = 5;
const FREED_BYTES: usize = 6;
const WHOLE: usize = 7;
const SHORT: usize = 8;
const IN_AIR: usize = 9;
const MICROS: usize = 10;

/// Windows unpinned and not let go yet: their host buffer (raw COM
/// pointer) and bytes.
static UNPINNED_WINDOWS: Mutex<Option<HashMap<usize, u64>>> = Mutex::new(None);

/// The windows to unpin: held by the table of windows alone, idle for
/// `idle_ms` and [`IDLE_FRAMES`], their buffer referenced by more than the
/// window. Each with its last use.
fn candidates(idle_ms: u64) -> Vec<(Arc<Shadow>, u64)> {
    let map = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    map.values()
        .filter(|s| {
            Arc::strong_count(s) == 1
                && crate::host::long_ago(s.used.load(Ordering::Relaxed), idle_ms, IDLE_FRAMES)
                && crate::host::references(&s.buffer) > 1
        })
        .take(MOST)
        .map(|s| (s.clone(), s.used.load(Ordering::Relaxed)))
        .collect()
}

/// Every [`EVERY_MS`], from the sweep (`crate::host`), by the thread that
/// submits: unpins idle windows (see the module).
pub(crate) fn tick() {
    if !on() {
        return;
    }
    static AT: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = AT.load(Ordering::Relaxed);
    if now < last + EVERY_MS || AT.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let (started, finished) = crate::host::submissions();
    if started > finished {
        STATS[IN_AIR].fetch_add(1, Ordering::Relaxed);
        line(now);
        return;
    }
    let began = std::time::Instant::now();
    let idle_ms = crate::host::ram_idle_ms(crate::host::available_ram()).max(LEAST_IDLE_MS);
    let found = candidates(idle_ms);
    if !found.is_empty() {
        let targets: HashSet<usize> = found.iter().map(|(s, _)| s.buffer.as_raw() as usize).collect();
        let mut windows = HashSet::new();
        let budget = std::time::Duration::from_micros(budget_us());
        let walked = crate::descriptor::host::unpin_idle_buffers(&targets, budget, &mut windows);
        STATS[UNMADE].fetch_add(walked.unmade, Ordering::Relaxed);
        STATS[UNKEYED].fetch_add(walked.unkeyed, Ordering::Relaxed);
        STATS[FRESH].fetch_add(walked.fresh, Ordering::Relaxed);
        STATS[if walked.whole { WHOLE } else { SHORT }].fetch_add(1, Ordering::Relaxed);
        let mut unpinned = UNPINNED_WINDOWS.lock().unwrap_or_else(|e| e.into_inner());
        let unpinned = unpinned.get_or_insert_with(HashMap::new);
        for (shadow, used) in &found {
            let raw = shadow.buffer.as_raw() as usize;
            if !windows.contains(&raw) {
                continue;
            }
            // Asked for, or taken by a list, while its slots were unmade
            // (ours is one hold, the table's the other): made again now.
            if Arc::strong_count(shadow) > 2 || shadow.used.load(Ordering::Relaxed) != *used {
                // (Counted where made: `UNPIN_REMADE`.)
                let _ = crate::descriptor::host::unpin_remake_window(raw);
                continue;
            }
            if unpinned.insert(raw, shadow.len).is_none() {
                STATS[UNPINNED].fetch_add(1, Ordering::Relaxed);
                STATS[UNPINNED_BYTES].fetch_add(shadow.len, Ordering::Relaxed);
            }
        }
        // (A name kept for a window let go without the sweep seeing it.)
        if unpinned.len() > 4 * MOST {
            unpinned.clear();
        }
    }
    // (Our holds go before the sweep looks again.)
    drop(found);
    STATS[MICROS].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    line(now);
}

/// The sweep lets window `shadow` go: counted if it was unpinned.
pub(super) fn freed(shadow: &Shadow) {
    if !on() {
        return;
    }
    let raw = shadow.buffer.as_raw() as usize;
    let mut unpinned = UNPINNED_WINDOWS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(len) = unpinned.as_mut().and_then(|u| u.remove(&raw)) {
        STATS[FREED].fetch_add(1, Ordering::Relaxed);
        STATS[FREED_BYTES].fetch_add(len, Ordering::Relaxed);
    }
}

/// The line, once a minute with something done.
fn line(now: u64) {
    static AT: AtomicU64 = AtomicU64::new(0);
    let last = AT.load(Ordering::Relaxed);
    if last == 0 {
        AT.store(now, Ordering::Relaxed);
        return;
    }
    if now < last + 60_000 || AT.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let s = STATS.each_ref().map(|a| a.swap(0, Ordering::Relaxed));
    let remade = crate::descriptor::host::UNPIN_REMADE.swap(0, Ordering::Relaxed);
    if s.iter().all(|&n| n == 0) && remade == 0 {
        return;
    }
    let mb = |b: u64| b as f64 / (1u64 << 20) as f64;
    tracing::info!(
        "idle windows unpinned (VICTORY_UNPIN_IDLE) in the last minute: {:.1} MB of {} windows unpinned ({} slots unmade; \
         left: {} made by a list's own copy, {} read this frame; {} made again, asked for meanwhile or read by a draw since), \
         {:.1} MB of {} unpinned windows let go; walks: {} whole, {} cut short ({} us each), {} not made (submissions in the air)",
        mb(s[UNPINNED_BYTES]),
        s[UNPINNED],
        s[UNMADE],
        s[UNKEYED],
        s[FRESH],
        remade,
        mb(s[FREED_BYTES]),
        s[FREED],
        s[WHOLE],
        s[SHORT],
        s[MICROS] / (s[WHOLE] + s[SHORT]).max(1),
        s[IN_AIR],
    );
}
