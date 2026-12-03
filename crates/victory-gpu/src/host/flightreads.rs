//! What a flight of an earlier frame still reads out of a copy with one side
//! is not changed under it by a later frame's refresh (`VICTORY_FLIGHT_READS`,
//! on unless `0`; `=2`: under any flight in the air, not only an earlier
//! frame's).
//!
//! A host copy with one side (a small title buffer's or a window's, in the
//! PC's memory or in card memory the CPU maps; `crate::shadow::card_all` and
//! `crate::shadow` `windows_own` are off) is what the card reads while our
//! refreshes write it: a refresh is a store of the CPU's at the moment the
//! submission is prepared, not a command behind the flights on the queue.
//! With one frame unfinished (`VICTORY_FRAMES_IN_FLIGHT=1`, no lead) the next
//! frame's first submission waits until the frame before has landed, so no
//! refresh of frame N + 1 ever meets a flight of frame N still on the card.
//! With two it does: frame N + 1 is prepared while the card runs frame N, and
//! what its refreshes put into such a copy is read by frame N's draws that
//! have not run yet. That is where the title's next bytes reach a frame
//! already sent:
//!
//! - title memory our own code changed at submission: the title's buffer
//!   copies done on the CPU (`Step::Copy`, and a copy at its place gives
//!   title memory its bytes too, `place::Placed::prepare`), whose
//!   destination another copy with one side holds as well (a window over a
//!   buffer); in the list's order the card would have run them after frame
//!   N's draws ("a value to a buffer, a draw that reads it", `send.rs`,
//!   fixed there for copies with two sides only);
//! - the title's own stores for the next frame into a buffer that frame N
//!   reads through a view of all of it: the title paces its frames by our
//!   frame clock (`crate::frame`: a tick, not the card's progress), so it
//!   may be a frame further ahead of the card than the console would let it
//!   be, and a refresh of frame N + 1 takes the whole view.
//!
//! Bone and cloth buffers changed that way under a skinning pass of frame N
//! give it the next frame's matrices for some of its vertices: a stretched
//! mesh for one frame (ff4: one replay in four with
//! `VICTORY_FRAMES_IN_FLIGHT=2`). The stretch checks never saw it
//! (`VICTORY_UPCOPY_CHECK` looks at bytes sent over what the card *wrote*;
//! these are bytes the card *reads*).
//!
//! What is done: every submission sent ahead notes the ranges its refreshes
//! take of copies with one side (exactly what its draws read: views, vertex
//! and index data, constants), with its fence value and its frame. A refresh
//! that is about to store title bytes into such a copy looks for ranges of
//! flights of an earlier frame that the card has not run; where the bytes
//! there differ from what the copy holds, it waits for the card to have run
//! the last such flight (its fence, not its landing) and then stores. The
//! card has then read what that frame was prepared with, as with one frame
//! unfinished; nothing else changes. A refresh of the same frame is left as
//! before (the order the title's own fences give; `=2` holds those too).
//!
//! Cheap where it has nothing to do: off with one frame unfinished and no
//! lead or early release (`VICTORY_FRAMES_IN_FLIGHT_CLEAN`,
//! `VICTORY_FRAMES_IN_FLIGHT_RANGES`; no flight of an earlier frame is ever
//! in the air then), and a look at an empty list when the card has run the frame before.

use std::collections::VecDeque;
use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// `VICTORY_FLIGHT_READS`: 0 off, 1 flights of an earlier frame (unset), 2
/// every flight in the air.
pub(crate) fn level() -> u8 {
    if !crate::toggled!("VICTORY_FLIGHT_READS") {
        return 0;
    }
    static TWO: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *TWO.get_or_init(|| std::env::var("VICTORY_FLIGHT_READS").is_ok_and(|v| v.trim() == "2")) { 2 } else { 1 }
}

/// Whether reads are noted and refreshes held for them: [`level`] above 0,
/// with submissions sent ahead, and (at 1) frames that may overlap on the
/// card: the present sent ahead and not one frame unfinished with nothing
/// let go before the frame lands.
pub(crate) fn on() -> bool {
    match level() {
        0 => false,
        2 => super::late(),
        _ => {
            super::late_free_present()
                && !(super::flight_limit::limit() == Some(1)
                    && super::flight_limit::lead() == 0
                    && !super::flight_limit::clean()
                    && !super::frame_ranges::on())
        }
    }
}

/// A submission sent ahead and what its refreshes took of copies with one
/// side.
struct Flown {
    /// The host fence's value behind it.
    fence: u64,
    /// The frame it belongs to ([`FRAME`] when it was sent).
    frame: u64,
    /// (copy id, title address, end), sorted and joined per copy.
    reads: Vec<(u64, usize, usize)>,
}

/// The submissions sent ahead with reads noted, in order.
static LOG: RwLock<VecDeque<Flown>> = RwLock::new(VecDeque::new());

/// Presents sent ahead so far: the frame being prepared.
static FRAME: AtomicU64 = AtomicU64::new(0);

/// The highest fence value the card is known to have reached.
static DONE: AtomicU64 = AtomicU64::new(0);

/// Since the last frame-rate line: holds (refreshes that waited), their
/// microseconds, the bytes that differed under a flight's reads, waits given
/// up.
pub(crate) static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Longest a refresh waits for the card before it stores all the same.
const MOST_MS: u32 = 500;

/// `reads` sorted by copy and address, touching ranges of a copy joined.
pub(super) fn normalized(mut reads: Vec<(u64, usize, usize)>) -> Vec<(u64, usize, usize)> {
    reads.retain(|r| r.1 < r.2);
    reads.sort_unstable();
    joined_sorted(reads)
}

/// [`normalized`] sorted by copy and start only (`VICTORY_LINE_REUSE`): the
/// same ranges, since two of a copy with the same start are joined whatever
/// their order (`crate::host::line_reuse`).
pub(super) fn normalized_by_key(mut reads: Vec<(u64, usize, usize)>) -> Vec<(u64, usize, usize)> {
    reads.retain(|r| r.1 < r.2);
    reads.sort_unstable_by_key(|r| (r.0, r.1));
    joined_sorted(reads)
}

/// Sorted `reads` with touching ranges of a copy joined (in place).
fn joined_sorted(mut reads: Vec<(u64, usize, usize)>) -> Vec<(u64, usize, usize)> {
    let mut kept = 0usize;
    for i in 0..reads.len() {
        let r = reads[i];
        match kept.checked_sub(1).map(|k| &mut reads[k]) {
            Some(last) if last.0 == r.0 && r.1 <= last.2 => last.2 = last.2.max(r.2),
            _ => {
                reads[kept] = r;
                kept += 1;
            }
        }
    }
    reads.truncate(kept);
    reads
}

/// The card's fence as far as known, asked again.
fn done_now() -> u64 {
    let done = super::card_fence_done();
    DONE.fetch_max(done, Ordering::AcqRel).max(done)
}

/// A submission was sent ahead with fence value `fence`; `reads` are the
/// ranges its refreshes took of copies with one side (copy id, title
/// address, end). Under the submission lock.
pub(crate) fn flown(fence: u64, reads: Vec<(u64, usize, usize)>) {
    let reads = if super::line_reuse::on() { normalized_by_key(reads) } else { normalized(reads) };
    let frame = FRAME.load(Ordering::Acquire);
    let done = done_now();
    let mut log = LOG.write().unwrap_or_else(|e| e.into_inner());
    while log.front().is_some_and(|f| f.fence <= done) {
        log.pop_front();
    }
    if !reads.is_empty() {
        log.push_back(Flown { fence, frame, reads });
    }
}

/// The present of a frame was sent ahead: what is sent from here on is the
/// next frame's.
pub(crate) fn frame_ends() {
    FRAME.fetch_add(1, Ordering::AcqRel);
}

/// Of `log`, the parts of `[from, to)` of copy `id` that flights not run by
/// fence value `done` read, each with that flight's fence value: at level 1
/// only flights of a frame before `frame`.
fn hits_in(log: &VecDeque<Flown>, id: u64, from: usize, to: usize, frame: u64, done: u64, level: u8) -> Vec<(usize, usize, u64)> {
    let mut hits = Vec::new();
    for f in log {
        if f.fence <= done || (level < 2 && f.frame >= frame) {
            continue;
        }
        // The first range of the copy that ends past `from`.
        let mut i = f.reads.partition_point(|r| (r.0, r.2) <= (id, from));
        while let Some(&(copy, a, b)) = f.reads.get(i) {
            if copy != id || a >= to {
                break;
            }
            let (lo, hi) = (a.max(from), b.min(to));
            if lo < hi {
                hits.push((lo, hi, f.fence));
            }
            i += 1;
        }
    }
    hits
}

/// The parts of `[from, to)` (title addresses) of copy `id` that a flight
/// not yet run by the card reads (see [`hits_in`]), with its fence value.
pub(crate) fn under(id: u64, from: usize, to: usize) -> Vec<(usize, usize, u64)> {
    let level = level();
    if level == 0 || from >= to {
        return Vec::new();
    }
    let frame = FRAME.load(Ordering::Acquire);
    let log = LOG.read().unwrap_or_else(|e| e.into_inner());
    if log.is_empty() {
        return Vec::new();
    }
    let hits = hits_in(&log, id, from, to, frame, DONE.load(Ordering::Acquire), level);
    if hits.is_empty() {
        return hits;
    }
    // The card may have gone on since it was last asked.
    let done = done_now();
    hits.into_iter().filter(|h| h.2 > done).collect()
}

/// A refresh stores `bytes` that differ under the reads of a flight with
/// fence value `fence` (the last such): it waits until the card has run it.
pub(crate) fn hold(fence: u64, bytes: usize) {
    if fence <= done_now() {
        return;
    }
    let waiting = std::time::Instant::now();
    let reached = {
        let _span = crate::timeline::span("a refresh waits for an earlier frame's flight that reads what it changes");
        super::wait_card_fence(fence, MOST_MS)
    };
    if reached {
        DONE.fetch_max(fence, Ordering::AcqRel);
    } else {
        STATS[3].fetch_add(1, Ordering::Relaxed);
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::warn!(fence, "a refresh held for a flight's reads waited {MOST_MS} ms for the card and stored all the same (VICTORY_FLIGHT_READS)");
        }
    }
    STATS[0].fetch_add(1, Ordering::Relaxed);
    STATS[1].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
    STATS[2].fetch_add(bytes as u64, Ordering::Relaxed);
}

/// Since the last frame-rate line, of refreshes of windows in card memory
/// the CPU maps that found flights' reads under them: those that read the
/// window to compare, the bytes they read, their microseconds (the reads
/// and the compare); those that took the parts as changed unread, and
/// their bytes. Memory the CPU reads over the bus, uncached: 1.6 ms for 16
/// KiB the plain way here.
pub(crate) static MAPPED: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// A refresh of a window in card memory the CPU maps found flights' reads
/// over `bytes` of it: compared (since `at`) or taken as changed unread.
pub(crate) fn mapped_looked(compared: bool, bytes: usize, at: Option<std::time::Instant>) {
    if compared {
        MAPPED[0].fetch_add(1, Ordering::Relaxed);
        MAPPED[1].fetch_add(bytes as u64, Ordering::Relaxed);
        MAPPED[2].fetch_add(at.map_or(0, |at| at.elapsed().as_micros() as u64), Ordering::Relaxed);
    } else {
        MAPPED[3].fetch_add(1, Ordering::Relaxed);
        MAPPED[4].fetch_add(bytes as u64, Ordering::Relaxed);
    }
}

/// For the frame-rate line, per frame: [`MAPPED`]'s compares, KB, ms, parts
/// unread, KB.
pub(crate) fn mapped_per_frame(frames: f64) -> [f64; 5] {
    let s = MAPPED.each_ref().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames);
    [s[0], s[1] / 1024.0, s[2] / 1000.0, s[3], s[4] / 1024.0]
}

/// For the frame-rate line: holds, ms, KB, given up, per frame.
pub(crate) fn per_frame(frames: f64) -> [f64; 4] {
    let s = STATS.each_ref().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames);
    [s[0], s[1] / 1000.0, s[2] / 1024.0, s[3]]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn log_of(flown: Vec<(u64, u64, Vec<(u64, usize, usize)>)>) -> VecDeque<Flown> {
        flown.into_iter().map(|(fence, frame, reads)| Flown { fence, frame, reads: normalized(reads) }).collect()
    }

    #[test]
    fn reads_are_sorted_and_joined_per_copy() {
        let reads = normalized(vec![(2, 50, 60), (1, 30, 40), (1, 10, 20), (1, 15, 30), (2, 0, 10), (1, 5, 5), (1, 40, 41)]);
        assert_eq!(reads, vec![(1, 10, 41), (2, 0, 10), (2, 50, 60)]);
    }

    #[test]
    fn only_an_earlier_frames_flights_not_run_hold_a_refresh() {
        // Frame 3 sent fences 10 and 11, frame 4 (being prepared) fence 12.
        let log = log_of(vec![
            (10, 3, vec![(7, 0x1000, 0x1100), (8, 0x1000, 0x2000)]),
            (11, 3, vec![(7, 0x1200, 0x1300)]),
            (12, 4, vec![(7, 0x1000, 0x1400)]),
        ]);
        // Bytes no flight reads: nothing.
        assert!(hits_in(&log, 7, 0x1100, 0x1200, 4, 0, 1).is_empty());
        // Across both of frame 3's ranges: each part with its fence; frame 4's
        // own flight is left to the title's order.
        assert_eq!(hits_in(&log, 7, 0x10f0, 0x1210, 4, 0, 1), vec![(0x10f0, 0x1100, 10), (0x1200, 0x1210, 11)]);
        // Another copy's reads of the same addresses are its own.
        assert_eq!(hits_in(&log, 8, 0x1f00, 0x3000, 4, 0, 1), vec![(0x1f00, 0x2000, 10)]);
        assert!(hits_in(&log, 9, 0, 0x10000, 4, 0, 1).is_empty());
        // The card has run fence 10: only 11 holds.
        assert_eq!(hits_in(&log, 7, 0x1000, 0x1400, 4, 10, 1), vec![(0x1200, 0x1300, 11)]);
        // Everything run: nothing.
        assert!(hits_in(&log, 7, 0x1000, 0x1400, 4, 12, 1).is_empty());
        // Level 2: the same frame's flights hold too.
        assert_eq!(hits_in(&log, 7, 0x1300, 0x1400, 4, 11, 2), vec![(0x1300, 0x1400, 12)]);
        // While frame 3 is still prepared, its own flights do not hold.
        assert!(hits_in(&log, 7, 0x1000, 0x1400, 3, 0, 1).is_empty());
    }

    #[test]
    fn a_range_found_by_its_end_past_the_start() {
        // Ranges of copy 1 before `from` that end at or before it are skipped,
        // one that spans it is found.
        let log = log_of(vec![(5, 0, vec![(1, 0, 10), (1, 20, 100), (1, 200, 300), (2, 0, 1000)])]);
        assert_eq!(hits_in(&log, 1, 10, 20, 1, 0, 1), vec![]);
        assert_eq!(hits_in(&log, 1, 50, 250, 1, 0, 1), vec![(50, 100, 5), (200, 250, 5)]);
        assert_eq!(hits_in(&log, 1, 299, 1000, 1, 0, 1), vec![(299, 300, 5)]);
        assert_eq!(hits_in(&log, 1, 300, 1000, 1, 0, 1), vec![]);
    }
}
