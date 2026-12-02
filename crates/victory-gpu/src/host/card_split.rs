//! What the submitting thread's stage "copies in the card's memory"
//! ([`super::clock::CARD`]) is made of, in every build with the clock
//! (`VICTORY_SUBMIT_CLOCK`).
//!
//! Published (`VICTORY_SUBMIT_SPLIT`, the default), the stage records no
//! copy on the card: the list that sends what changed is recorded by the
//! thread that sends. What it does on the submitting thread is: a settle
//! when the compare's results are half taken; the ranges shaders may write
//! (`crate::picked::declare`, `declared_writes`); the reads through one copy
//! of what flights write through another (`cross::find`, with the line of
//! flights held); the taking of what changed (`Host::card_take`: the dirty
//! ranges, `send::take`'s layout, pairs and long copies begun beside), under
//! the order of the queue; the wait for those copies; the copies at their
//! place in the lists (`Shadow::placed_copy`); and the handing over. Sent
//! here instead, the taking part also holds the list's recording (the
//! clock's stages "the sends" and "the compare" are inside it).
//!
//! The line ([`line`]) gives ms per frame for each part, and what each did:
//! copies, ranges and bytes taken; copies placed and their bytes; the
//! flights' write ranges, refreshes looked at and write ranges tested by
//! `cross::find`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// The parts, in the order a submission goes through them.
const PARTS: [&str; 8] = [
    "settles for the compare's results",
    "the ranges shaders may write",
    "reads of what flights write through another copy",
    "waiting for the order of the queue",
    "taking what changed",
    "waiting for the copies taken beside",
    "copies at their place",
    "the rest, handing over",
];

pub(super) const RESULTS: usize = 0;
pub(super) const DECLARED: usize = 1;
pub(super) const CROSS: usize = 2;
pub(super) const ORDER: usize = 3;
pub(super) const TAKE: usize = 4;
pub(super) const TAKE_WAIT: usize = 5;
pub(super) const PLACED: usize = 6;
pub(super) const REST: usize = 7;

/// The counts, after the parts' nanoseconds: stages timed; copies, ranges
/// and bytes taken; copies placed and their bytes; `cross::find`'s
/// nanoseconds waiting for the line, flights' write ranges, refreshes looked
/// at, of them touching a flight's writes, write ranges tested.
const STAGES: usize = PARTS.len();
pub(super) const TAKEN_COPIES: usize = PARTS.len() + 1;
pub(super) const TAKEN_RANGES: usize = PARTS.len() + 2;
pub(super) const TAKEN_BYTES: usize = PARTS.len() + 3;
pub(super) const PLACED_COPIES: usize = PARTS.len() + 4;
pub(super) const PLACED_BYTES: usize = PARTS.len() + 5;
pub(super) const CROSS_LOCK_NS: usize = PARTS.len() + 6;
pub(super) const CROSS_WRITES: usize = PARTS.len() + 7;
pub(super) const CROSS_STEPS: usize = PARTS.len() + 8;
pub(super) const CROSS_TOUCHING: usize = PARTS.len() + 9;
pub(super) const CROSS_TESTED: usize = PARTS.len() + 10;
const COUNTS: usize = PARTS.len() + 11;

/// Since the last line.
static ALL: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// Adds `n` to count `i`, on the thread that prepares a submission with the
/// clock running only.
pub(super) fn count(i: usize, n: u64) {
    if super::clock::submitting() {
        ALL[i].fetch_add(n, Ordering::Relaxed);
    }
}

/// One stage's split: since when it is in which part. Dropped, the last
/// part ends.
pub(super) struct Split {
    at: Option<(Instant, usize)>,
}

impl Split {
    /// The stage begins, in `part` (nothing timed with the clock off).
    pub(super) fn begin(part: usize) -> Split {
        let at = super::clock::submitting().then(|| {
            ALL[STAGES].fetch_add(1, Ordering::Relaxed);
            (Instant::now(), part)
        });
        Split { at }
    }

    /// The part it was in ends; `part` begins.
    pub(super) fn to(&mut self, part: usize) {
        if let Some((at, was)) = self.at.as_mut() {
            let now = Instant::now();
            ALL[*was].fetch_add(now.duration_since(*at).as_nanos() as u64, Ordering::Relaxed);
            *at = now;
            *was = part;
        }
    }

    /// The stage ends.
    pub(super) fn end(&mut self) {
        if let Some((at, was)) = self.at.take() {
            ALL[was].fetch_add(at.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }
}

impl Drop for Split {
    fn drop(&mut self) {
        self.end();
    }
}

/// The line's text from the counts per frame (`None` with no stage timed).
fn text(c: &[f64; COUNTS]) -> Option<String> {
    if c[STAGES] <= 0.0 {
        return None;
    }
    let ms: f64 = c[..PARTS.len()].iter().sum::<f64>() / 1e6;
    let parts: Vec<String> = PARTS.iter().zip(c).filter(|(_, ns)| **ns >= 5e3).map(|(name, ns)| format!("{name} {:.2}", ns / 1e6)).collect();
    Some(format!(
        "copies in the card's memory on the submitting thread, ms per frame (VICTORY_SUBMIT_CLOCK): {ms:.2} in {:.1} submissions: {}; \
         taken {:.1} copies, {:.0} ranges, {:.2} MB; placed {:.1} copies, {:.1} KB; reads through another copy (VICTORY_CROSS_CARD, \
         VICTORY_CROSS_INDEX={}): {:.2} ms waiting for the line of flights, {:.0} flights' write ranges, {:.0} refreshes looked at, \
         {:.0} touching them, {:.0} write ranges tested",
        c[STAGES],
        parts.join(", "),
        c[TAKEN_COPIES],
        c[TAKEN_RANGES],
        c[TAKEN_BYTES] / (1u64 << 20) as f64,
        c[PLACED_COPIES],
        c[PLACED_BYTES] / 1024.0,
        u8::from(super::cross::index_on()),
        c[CROSS_LOCK_NS] / 1e6,
        c[CROSS_WRITES],
        c[CROSS_STEPS],
        c[CROSS_TOUCHING],
        c[CROSS_TESTED],
    ))
}

/// For the frame-rate line: per frame over `frames`, and it starts again.
pub(super) fn line(frames: f64) {
    let mut c = [0.0; COUNTS];
    for (to, from) in c.iter_mut().zip(&ALL) {
        *to = from.swap(0, Ordering::Relaxed) as f64 / frames.max(1e-9);
    }
    if let Some(text) = text(&c) {
        tracing::info!("{text}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_line_names_every_part_it_timed() {
        let mut c = [0.0; COUNTS];
        assert!(text(&c).is_none());
        c[STAGES] = 22.0;
        c[CROSS] = 2.5e6;
        c[TAKE] = 1.25e6;
        c[PLACED] = 1e3;
        c[TAKEN_BYTES] = 13.0 * (1u64 << 20) as f64;
        c[CROSS_TESTED] = 1234.0;
        let line = text(&c).unwrap_or_default();
        assert!(line.contains("3.75 in 22.0 submissions"), "{line}");
        assert!(line.contains("reads of what flights write through another copy 2.50"), "{line}");
        assert!(line.contains("taking what changed 1.25"), "{line}");
        assert!(!line.contains("copies at their place 0"), "{line}");
        assert!(line.contains("13.00 MB"), "{line}");
        assert!(line.contains("1234 write ranges tested"), "{line}");
    }

    #[test]
    fn split_counts_only_while_a_submission_is_timed() {
        // Not inside a submission: nothing is timed or counted.
        let mut split = Split::begin(TAKE);
        assert!(split.at.is_none());
        split.to(REST);
        split.end();
    }
}
