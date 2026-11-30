//! The submitting thread's preparing, stage by stage, in every build
//! (`VICTORY_SUBMIT_CLOCK`, on unless `0`).
//!
//! The frame line says how long the thread that prepares submissions works
//! ("preparing", of it the copies and the textures); where the rest goes
//! was told only by diagnostics builds (`split_line`), and the runs that
//! decide what to cut are plain ones. Each `Host::submit` marks where it
//! goes from one stage to the next, as its timeline spans do: two clock
//! readings at each mark, some twenty marks a submission, forty submissions
//! a frame. What is drawn does not change.
//!
//! The line ([`line`]) gives ms per frame for each stage, with how many
//! submissions there were, and the joins of work spread over threads
//! (`crate::join`).

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// The stages, in the order a submission goes through them.
pub(super) const STAGES: [&str; 19] = [
    "the lock and the frame limit",
    "steps given to the card",
    "flights it reads from",
    "the sweep",
    "gathering what to ask about",
    "asking the write watch",
    "title bytes under flights' writes",
    "refreshes ahead",
    "the lists' steps",
    "preludes planned",
    "preludes recorded",
    "fills",
    "the last refreshes",
    "snapshots",
    "copies in the card's memory",
    "waiting for the heaps' records",
    "sending",
    "after sending",
    "copying back (waited for)",
];

pub(super) const LOCK: usize = 0;
pub(super) const CARD_STEPS: usize = 1;
pub(super) const FLIGHTS: usize = 2;
pub(super) const SWEEP: usize = 3;
pub(super) const GATHER: usize = 4;
pub(super) const ASK: usize = 5;
pub(super) const UNDER: usize = 6;
pub(super) const AHEAD: usize = 7;
pub(super) const STEPS: usize = 8;
pub(super) const PRELUDE_PLAN: usize = 9;
pub(super) const PRELUDE_RECORD: usize = 10;
pub(super) const FILLS: usize = 11;
pub(super) const LAST: usize = 12;
pub(super) const SNAPSHOTS: usize = 13;
pub(super) const CARD: usize = 14;
pub(super) const HEAPS: usize = 15;
pub(super) const SENDING: usize = 16;
pub(super) const AFTER: usize = 17;
pub(super) const BACK: usize = 18;

/// Since the last line: nanoseconds per stage, then submissions timed.
static CLOCK: [AtomicU64; STAGES.len() + 1] = [const { AtomicU64::new(0) }; STAGES.len() + 1];

fn on() -> bool {
    crate::toggled!("VICTORY_SUBMIT_CLOCK")
}

/// One submission's clock: the stage it is in, since when. Dropped, the last
/// stage ends. While it lives, this thread's joins count as the submitting
/// thread's (`crate::join`).
pub(super) struct Clock {
    at: Option<(Instant, usize)>,
    _joins: crate::join::Counted,
}

impl Clock {
    pub(super) fn begin() -> Clock {
        let at = on().then(|| {
            CLOCK[STAGES.len()].fetch_add(1, Ordering::Relaxed);
            (Instant::now(), LOCK)
        });
        Clock { at, _joins: crate::join::Counted::here() }
    }

    /// The stage it was in ends; `stage` begins.
    pub(super) fn next(&mut self, stage: usize) {
        if let Some((at, was)) = &mut self.at {
            let now = Instant::now();
            CLOCK[*was].fetch_add(now.duration_since(*at).as_nanos() as u64, Ordering::Relaxed);
            (*at, *was) = (now, stage.min(STAGES.len() - 1));
        }
    }
}

impl Drop for Clock {
    fn drop(&mut self) {
        if let Some((at, was)) = self.at {
            CLOCK[was].fetch_add(at.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }
}

/// What the clock counted, per frame over `frames` (and it starts again):
/// ms per stage, and submissions. `None` while nothing was timed.
fn take(frames: f64) -> Option<(Vec<f64>, f64)> {
    let ns: Vec<u64> = CLOCK.iter().map(|n| n.swap(0, Ordering::Relaxed)).collect();
    let submissions = ns[STAGES.len()];
    if submissions == 0 || frames <= 0.0 {
        return None;
    }
    Some((ns[..STAGES.len()].iter().map(|&n| n as f64 / 1e6 / frames).collect(), submissions as f64 / frames))
}

/// The text of the line, from ms per stage and submissions per frame.
fn text(ms: &[f64], submissions: f64) -> String {
    let all: f64 = ms.iter().sum();
    let parts: Vec<String> = STAGES.iter().zip(ms).filter(|(_, ms)| **ms >= 0.005).map(|(name, ms)| format!("{name} {ms:.2}")).collect();
    format!(
        "the submitting thread by stage, ms per frame (VICTORY_SUBMIT_CLOCK; settles inside the stage they come in): {all:.1} in {submissions:.1} submissions: {}",
        parts.join(", ")
    )
}

/// The clock's line and the joins' line, with the frame lines.
pub(super) fn line(frames: f64) {
    if let Some((ms, submissions)) = take(frames) {
        tracing::info!("{}", text(&ms, submissions));
    }
    tracing::info!("{}", crate::join::line(frames));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_stage_has_a_name_and_the_marks_are_in_range() {
        for stage in [
            LOCK, CARD_STEPS, FLIGHTS, SWEEP, GATHER, ASK, UNDER, AHEAD, STEPS, PRELUDE_PLAN, PRELUDE_RECORD, FILLS, LAST, SNAPSHOTS, CARD, HEAPS, SENDING, AFTER,
            BACK,
        ] {
            assert!(stage < STAGES.len());
        }
        assert_eq!(BACK, STAGES.len() - 1);
    }

    #[test]
    fn the_line_names_the_stages_that_took_time_and_sums_them() {
        let mut ms = vec![0.0; STAGES.len()];
        ms[LOCK] = 15.0;
        ms[STEPS] = 12.5;
        ms[CARD] = 4.25;
        let line = text(&ms, 38.0);
        assert!(line.contains("31.8 in 38.0 submissions"), "{line}");
        assert!(line.contains("the lock and the frame limit 15.00"), "{line}");
        assert!(line.contains("the lists' steps 12.50"), "{line}");
        assert!(line.contains("copies in the card's memory 4.25"), "{line}");
        assert!(!line.contains("snapshots"), "{line}");
    }

    #[test]
    fn a_clock_puts_its_time_in_the_stages_it_went_through() {
        // (Other tests do not submit: the counters are this test's.)
        let mut clock = Clock::begin();
        if clock.at.is_none() {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
        clock.next(CARD);
        std::thread::sleep(std::time::Duration::from_millis(2));
        drop(clock);
        let (ms, submissions) = take(1.0).expect("one submission timed");
        assert_eq!(submissions, 1.0);
        assert!(ms[LOCK] >= 1.5 && ms[CARD] >= 1.5, "{ms:?}");
        assert!(ms.iter().enumerate().all(|(i, &m)| i == LOCK || i == CARD || m == 0.0), "{ms:?}");
        assert!(take(1.0).is_none(), "taken: starts again");
    }
}
