//! Joins of work spread over threads: the thread that spread it, done with
//! its own share, waits for the others' last pieces.
//!
//! It used to sleep at once on a condition variable (`crate::shadow`'s kept
//! threads, `crate::land`'s pools), and the last helper to finish woke it: a
//! wake on Windows is tens of microseconds, often more while every core is
//! busy, and the submitting thread joins such work a hundred times and more
//! a frame (each flush of refreshes, the fills, the textures, the parts of a
//! long copy, the sends' pairs), the relay a few hundred times (merges).
//!
//! With [`spin_most`] the joining thread waits awake first, up to
//! `VICTORY_JOIN_SPIN_US` microseconds (200 if not given), and sleeps as
//! before only if the others are not done by then. Only the joining thread
//! spins (the helpers sleep as before, `VICTORY_WIDE_SPIN` is theirs), and
//! only once its share is done: the same work, in the same pieces, by the
//! same threads; nothing written differs. `VICTORY_JOIN_SPIN=0`: asleep at
//! once, as before.
//!
//! Counted ([`JOINS`], [`line`]): joins that had to wait, how many of them
//! the spin met, and the time waited, so a run tells what it saved.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Joins of `crate::shadow`'s kept threads (`wide`, `wide_each`).
pub(crate) const WIDE: usize = 0;
/// Joins of `crate::land`'s pools (landing, records, views, under flights).
pub(crate) const LAND: usize = 1;

/// Since the last frame line, per kind of join on all threads, then the
/// submitting thread's joins of either kind: joins that waited, of them those
/// the spin met, nanoseconds waited.
pub(crate) static JOINS: [[AtomicU64; 3]; 3] = [const { [const { AtomicU64::new(0) }; 3] }; 3];

/// [`JOINS`]' row of the submitting thread's joins.
const HERE: usize = 2;

thread_local! {
    /// Whether this thread's joins are counted as the submitting thread's too
    /// ([`Counted`]).
    static COUNTED_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// While it lives, this thread's joins count as the submitting thread's
/// ([`JOINS`]' last row).
pub(crate) struct Counted(bool);

impl Counted {
    pub(crate) fn here() -> Counted {
        Counted(COUNTED_HERE.with(|c| c.replace(true)))
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        let was = self.0;
        COUNTED_HERE.with(|c| c.set(was));
    }
}

/// Whether this thread's joins count as the submitting thread's now
/// ([`Counted`]): for `crate::widehot`, whose batches from it go first.
pub(crate) fn counted_here() -> bool {
    COUNTED_HERE.with(std::cell::Cell::get)
}

/// How long a joining thread waits awake ([`self`]); `None`: not at all.
pub(crate) fn spin_most() -> Option<Duration> {
    #[cfg(windows)]
    let on = crate::toggled!("VICTORY_JOIN_SPIN");
    #[cfg(not(windows))]
    let on = true;
    if !on {
        return None;
    }
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let us = *MOST.get_or_init(|| parse_us(std::env::var("VICTORY_JOIN_SPIN_US").ok().as_deref()));
    (us > 0).then(|| Duration::from_micros(us))
}

/// `VICTORY_JOIN_SPIN_US`: 200 if not given or not a number, at most 5,000.
fn parse_us(value: Option<&str>) -> u64 {
    value.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(200).min(5000)
}

/// Waits awake until `done`, `most` at the longest: whether it came.
pub(crate) fn spin_until(most: Duration, done: impl Fn() -> bool) -> bool {
    let began = Instant::now();
    loop {
        if done() {
            return true;
        }
        if began.elapsed() >= most {
            return done();
        }
        for _ in 0..32 {
            std::hint::spin_loop();
        }
    }
}

/// A join of kind `kind`: returns at once if `done`; else waits awake
/// ([`spin_most`]) and then, if it is still not, calls `sleep`, which
/// returns when it is (the old wait, under its lock). Counted.
pub(crate) fn wait(kind: usize, done: impl Fn() -> bool, sleep: impl FnOnce()) {
    if done() {
        return;
    }
    let began = Instant::now();
    let met = spin_most().is_some_and(|most| spin_until(most, &done));
    if !met {
        sleep();
    }
    let ns = began.elapsed().as_nanos() as u64;
    let count = |row: usize| {
        JOINS[row][0].fetch_add(1, Ordering::Relaxed);
        JOINS[row][1].fetch_add(u64::from(met), Ordering::Relaxed);
        JOINS[row][2].fetch_add(ns, Ordering::Relaxed);
    };
    count(kind);
    if COUNTED_HERE.with(std::cell::Cell::get) {
        count(HERE);
    }
}

/// [`JOINS`] per frame over `frames` (and they start again), for a line.
pub(crate) fn line(frames: f64) -> String {
    let take = |row: usize| JOINS[row].each_ref().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames);
    let [wide, land, here] = [take(WIDE), take(LAND), take(HERE)];
    let part = |[waits, met, ns]: [f64; 3]| format!("{waits:.0} waits ({met:.0} met awake), {:.2} ms", ns / 1e6);
    format!(
        "joins of work spread over threads per frame (VICTORY_JOIN_SPIN={}, {} us): the submitting thread {}; all threads: kept threads {}, pools {}",
        u8::from(spin_most().is_some()),
        spin_most().map_or(0, |d| d.as_micros()),
        part(here),
        part(wide),
        part(land)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    #[test]
    fn the_spin_time_is_200_us_unless_given_and_bounded() {
        assert_eq!(parse_us(None), 200);
        assert_eq!(parse_us(Some("x")), 200);
        assert_eq!(parse_us(Some(" 50 ")), 50);
        assert_eq!(parse_us(Some("0")), 0);
        assert_eq!(parse_us(Some("999999")), 5000);
    }

    #[test]
    fn a_spin_meets_what_comes_in_time_and_gives_up_on_what_does_not() {
        assert!(spin_until(Duration::from_millis(1), || true));
        assert!(!spin_until(Duration::from_micros(50), || false));
        let flag = Arc::new(AtomicBool::new(false));
        let set = flag.clone();
        let helper = std::thread::spawn(move || set.store(true, Ordering::Release));
        // (A second at most: the helper is surely done well before.)
        assert!(spin_until(Duration::from_secs(1), || flag.load(Ordering::Acquire)));
        helper.join().unwrap();
    }

    #[test]
    fn a_join_sleeps_only_when_the_spin_does_not_meet_it() {
        let slept = std::cell::Cell::new(false);
        wait(WIDE, || true, || slept.set(true));
        assert!(!slept.get(), "done at once: no wait at all");
        let flag = AtomicBool::new(false);
        wait(LAND, || flag.load(Ordering::Acquire), || {
            slept.set(true);
            flag.store(true, Ordering::Release);
        });
        // Never done by itself: the old wait is made, and it ends the join.
        assert!(slept.get());
        assert!(flag.load(Ordering::Acquire));
    }

    #[test]
    fn the_submitting_threads_joins_are_counted_apart_while_marked() {
        let before = JOINS[HERE][0].load(Ordering::Relaxed);
        {
            let _here = Counted::here();
            wait(WIDE, || false, || {});
        }
        wait(WIDE, || false, || {});
        // (Other tests may count beside: at least this one.)
        assert!(JOINS[HERE][0].load(Ordering::Relaxed) > before);
        assert!(!COUNTED_HERE.with(std::cell::Cell::get));
    }
}
