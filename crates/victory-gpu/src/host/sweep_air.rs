//! The sweep beside young flights instead of a settle for it
//! (`VICTORY_SWEEP_IN_AIR=1`; off by default).
//!
//! From ReTerryDavis/ReVIctory ed23e95e85 (Jonas G. Morsch,
//! `VICTORY_SWEEP_IN_AIR`): with the present sent ahead nothing in the air
//! rarely settles of itself, so a sweep due settled every flight first; on
//! an RX 6800 at 4K each such settle made a 50-69 ms frame every ~1.5 s.
//! Here `VICTORY_SWEEP_RIDE=6000` makes them rarer (a sweep due waits up to
//! 6 s for a moment with nothing in the air), but each one still costs the
//! line's thread 36-50 ms (runs t89-base-2, t88-check: "flights in the air
//! settled for one").
//!
//! Why it is exact. What the sweep lets go of (`super::sweep`) is, each:
//! - in a pool only after the lists that used it ran (spare scratch chunks,
//!   idle lists and preludes, batch buffers, read-back buffers, the send and
//!   up-queue memory, snapshot buffers);
//! - or held by no list and no slot (its reference count is the table's
//!   alone: a list holds what it names until its reset, after its last
//!   submission ran) and unused for `IDLE_FRAMES` (4) frames and some
//!   seconds: copies of windows of title memory, of single views, host
//!   copies of textures, texture staging; and those go through `retire`,
//!   which waits for every submission running now, or are staging buffers
//!   no list holds;
//! - or no object at all (memory figures, the residency sample, the video
//!   memory reservation, the pools' empty blocks, whose blocks empty only
//!   once their retired objects were buried).
//! None of it needs nothing in the air. As upstream, as a margin, the sweep
//! runs beside flights only when the oldest in the air began at most two
//! frames ago ([`young`]); else the settle stays the fallback
//! (`VICTORY_SWEEP_RIDE`). Not with `VICTORY_UPCHECK` full (its look at rest
//! needs nothing in the air).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether it is asked for (`VICTORY_SWEEP_IN_AIR=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_SWEEP_IN_AIR"))
}

/// The frame each recent submission began in, by its number (a ring).
const BEGAN_FRAMES: usize = 1024;
static BEGAN_FRAME: [AtomicU64; BEGAN_FRAMES] = [const { AtomicU64::new(0) }; BEGAN_FRAMES];

/// Submission `number` begins in the frame now (with the switch on).
#[inline]
pub(crate) fn began(number: u64) {
    if on() {
        BEGAN_FRAME[(number as usize) % BEGAN_FRAMES].store(crate::frame::current(), Relaxed);
    }
}

/// Whether every submission in the air began at most two frames before
/// `frame`: `started` and `finished` as `super::submissions` gives them,
/// `began` the frame a submission began in.
fn young_of(started: u64, finished: u64, frame: u64, began: impl Fn(u64) -> u64) -> bool {
    if started <= finished {
        return true;
    }
    if started - finished >= BEGAN_FRAMES as u64 {
        return false;
    }
    frame.saturating_sub(began(finished + 1)) <= 2
}

/// Whether every submission in the air began at most two frames ago (and
/// none is so far behind that the ring no longer holds its frame).
pub(crate) fn young() -> bool {
    let (started, finished) = super::submissions();
    young_of(started, finished, crate::frame::current(), |n| BEGAN_FRAME[(n as usize) % BEGAN_FRAMES].load(Relaxed))
}

/// Since the last frame-rate line: sweeps made beside young flights,
/// submissions that found one due with older flights in the air (the
/// settle's turn), and sweeps beside young flights for [`ride_line`].
static STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Whether a sweep due behind flights (with the present sent ahead) is made
/// now beside them, with no settle: the switch on, not `VICTORY_UPCHECK`
/// full, and every flight in the air young ([`young`]).
pub(crate) fn now() -> bool {
    if !on() || super::upcheck::full() {
        return false;
    }
    if young() {
        return true;
    }
    STATS[1].fetch_add(1, Relaxed);
    false
}

/// The sweep made beside young flights ([`now`]), timed as the others for
/// the line of `VICTORY_SWEEP_RIDE`.
pub(crate) fn sweep_timed() {
    let swept = std::time::Instant::now();
    if super::sweep_steps::sweep(true) {
        super::SWEEP_STATS[2].fetch_add(swept.elapsed().as_micros() as u64, Relaxed);
        super::SWEEP_STATS[3].fetch_add(1, Relaxed);
        STATS[0].fetch_add(1, Relaxed);
        STATS[2].fetch_add(1, Relaxed);
    }
}

/// The frame-rate line of `VICTORY_SWEEP_IN_AIR` (the sweeps' own work and
/// the settles are in [`ride_line`]).
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let [air, old] = [0, 1].map(|i| STATS[i].swap(0, Relaxed) as f64 / frames);
    tracing::info!(
        "sweeps beside young flights per frame (VICTORY_SWEEP_IN_AIR): {air:.3} made with no settle; {old:.2} submissions found one due with older flights in the air (settled as VICTORY_SWEEP_RIDE says)"
    );
}

/// The frame-rate line of `VICTORY_SWEEP_RIDE` (`super::sweep_ride`); the
/// sweeps beside young flights are not among those "at a moment with
/// nothing in the air that came by itself".
pub(crate) fn ride_line(frames: f64) {
    let s: Vec<f64> = super::SWEEP_STATS.iter().map(|s| s.swap(0, Relaxed) as f64).collect();
    let air = STATS[2].swap(0, Relaxed) as f64;
    if super::sweep_ride() == 0 && !crate::switch::on("VICTORY_LANE_CLOCK") {
        return;
    }
    tracing::info!(
        "sweeps, per frame (VICTORY_SWEEP_RIDE={}): flights in the air settled for one {:.2} ms ({:.3} settles), the sweeps'          own work {:.2} ms ({:.3} sweeps, {:.3} of them at a moment with nothing in the air that came by itself)",
        super::sweep_ride(),
        s[0] / 1e3 / frames,
        s[1] / frames,
        s[2] / 1e3 / frames,
        s[3] / frames,
        (s[3] - s[1] - air).max(0.0) / frames,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flights_are_young_when_the_oldest_began_two_frames_ago_at_most() {
        let began = |n: u64| n * 10;
        // Nothing in the air.
        assert!(young_of(5, 5, 1000, began));
        assert!(young_of(4, 5, 1000, began));
        // The oldest in the air is 6, begun in frame 60.
        assert!(young_of(8, 5, 60, began));
        assert!(young_of(8, 5, 62, began));
        assert!(!young_of(8, 5, 63, began));
        // Too many in the air for the ring.
        assert!(!young_of(5 + BEGAN_FRAMES as u64, 5, 60, |_| 60));
    }
}
