//! Card memory the CPU maps, never read back: fingerprints of what a
//! refresh stored there (`VICTORY_BAR_PRINTS`, off by default).
//!
//! The first rule for title memory that lives in card memory behind the BAR
//! (`D3D12_HEAP_TYPE_GPU_UPLOAD`) is that the CPU writes it and never reads
//! it: reads go over the bus uncached. One place still reads it in every
//! frame. Before a refresh stores title bytes into a window in card memory
//! the CPU maps, where a flight of an earlier frame still reads them,
//! `Shadow::hold_for_flight_reads` compares the title's bytes with the
//! window's to tell whether the store changes what the flight reads (then it
//! waits for the flight). Runs e-base and f-base (base mode, 120 s): 11-13
//! such compares a frame, 28-34 KB, 10.9-17.6 ms a frame of the refreshing
//! threads' time, about 1 ms a compare of 2.7 KB (some 2 MB/s).
//!
//! Here the window's bytes are known without reading them. A window that no
//! shader writes holds what its refreshes stored, nothing else
//! (`crate::shadow`'s other stores into such a window forget what they
//! touch). For each [`LINE`] bytes of the window a 64-bit fingerprint of what
//! the last refresh stored there is kept ([`Prints::record`]; a line a store
//! covers only in part is forgotten, [`Prints::forget`]). The compare then
//! reads only title memory, the lines around the part, and compares their
//! fingerprints ([`Prints::judge`]).
//!
//! What is kept: 8 bytes per 64 of a window, made the first time a refresh
//! of the window meets a flight's reads, for windows of at most
//! [`MOST_BYTES`] (one window is 1 MiB with the small-host launcher's
//! `VICTORY_WINDOW_KB=1024`); counted on the line ([`line`]).
//!
//! What it changes: a line is judged as a whole, so title bytes changed
//! outside the part, in its first or last line, make the part look changed
//! ([`Verdict::Edge`]): those lines alone are compared the old way, reading
//! the window (`VICTORY_BAR_PRINTS=1`), or taken as changed and waited for
//! (`=2`, the card memory is then never read). A line no refresh stored
//! whole since the prints were made is [`Verdict::Unknown`]: the part is
//! compared the old way (`=1`) or taken as changed (`=2`). Two different
//! lines with one fingerprint (about 2^-63) would let a store change bytes
//! under a flight unwaited: what the title's own fences already rule out on
//! the console.

use std::sync::atomic::{AtomicU64, Ordering};

/// The bytes one fingerprint stands for.
pub(crate) const LINE: usize = 64;

/// The biggest window given prints, in bytes (2 MiB of prints).
pub(crate) const MOST_BYTES: usize = 16 << 20;

/// `VICTORY_BAR_PRINTS`: 0 (unset) off, as before; 1 compares answered by
/// the prints, the lines they cannot answer compared by reading the window;
/// 2 the same, those lines taken as changed (the window is never read).
pub(crate) fn level() -> u8 {
    #[cfg(test)]
    if let Some(level) = LEVEL_TEST.get() {
        return level;
    }
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| {
        let level = std::env::var("VICTORY_BAR_PRINTS").ok().and_then(|v| v.trim().parse::<u8>().ok()).unwrap_or(0).min(2);
        if level > 0 {
            tracing::info!(
                level,
                "VICTORY_BAR_PRINTS: windows in card memory the CPU maps are compared by fingerprints of what refreshes stored, \
                 not read (2: never read)"
            );
        }
        level
    })
}

#[cfg(test)]
thread_local! {
    /// Tests: [`level`] on this thread, whatever the variable says.
    pub(crate) static LEVEL_TEST: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// A fingerprint of `bytes`, never 0 (0 is a line not known). Each step is
/// a bijection of the state, so two lines that differ in one 8-byte word
/// never meet; others meet with a chance of about 2^-63.
pub(crate) fn print(bytes: &[u8]) -> u64 {
    const K1: u64 = 0xff51_afd7_ed55_8ccd;
    const K2: u64 = 0xc4ce_b9fe_1a85_ec53;
    let mut h = 0x9e37_79b9_7f4a_7c15 ^ bytes.len() as u64;
    let mut words = bytes.chunks_exact(8);
    for w in &mut words {
        let w = u64::from_le_bytes([w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]]);
        h = (h ^ w).wrapping_mul(K1).rotate_left(29);
    }
    let rest = words.remainder();
    if !rest.is_empty() {
        let mut w = [0u8; 8];
        w[..rest.len()].copy_from_slice(rest);
        h = (h ^ u64::from_le_bytes(w)).wrapping_mul(K2).rotate_left(31);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(K1);
    h ^= h >> 33;
    h = h.wrapping_mul(K2);
    h ^= h >> 33;
    h | 1
}

/// What the prints say of a part of a window against title memory now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    /// Every line around the part holds the title's bytes: nothing changes.
    Same,
    /// A line wholly inside the part holds other bytes: it changes.
    Differs,
    /// Only the first or last line, which reach outside the part, differ:
    /// the bytes inside the part may be the same.
    Edge,
    /// A line around the part was not stored whole since the prints were
    /// made.
    Unknown,
}

/// The fingerprints of one window, a [`LINE`] each, by offset from its
/// start. Written by the refreshes (several threads, distinct ranges), read
/// by the compares; relaxed: a compare racing a store of the same line races
/// on the window's bytes the same way without prints.
pub(crate) struct Prints {
    lines: Box<[AtomicU64]>,
    len: usize,
}

impl Prints {
    /// Prints for a window of `len` bytes, every line not known; `None` for
    /// an empty window or one over [`MOST_BYTES`].
    pub(crate) fn new(len: usize) -> Option<Prints> {
        if len == 0 || len > MOST_BYTES {
            return None;
        }
        let lines = (0..len.div_ceil(LINE)).map(|_| AtomicU64::new(0)).collect::<Box<[_]>>();
        STATS[S_WINDOWS].fetch_add(1, Ordering::Relaxed);
        STATS[S_BYTES].fetch_add((lines.len() * 8) as u64, Ordering::Relaxed);
        Some(Prints { lines, len })
    }

    /// The window's bytes.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// `[from, to)` (offsets in the window) widened to whole lines, the last
    /// one cut at the window's end.
    pub(crate) fn span(&self, from: usize, to: usize) -> (usize, usize) {
        let to = to.min(self.len);
        let from = from.min(to);
        (from / LINE * LINE, to.next_multiple_of(LINE).min(self.len))
    }

    /// The lines `[from, to)` touches are no longer known (before a store
    /// there that [`Prints::record`] will not follow, or before the bytes go
    /// in).
    pub(crate) fn forget(&self, from: usize, to: usize) {
        let to = to.min(self.len);
        if from >= to {
            return;
        }
        for line in &self.lines[from / LINE..to.div_ceil(LINE)] {
            line.store(0, Ordering::Relaxed);
        }
    }

    /// `bytes` were just stored at offset `from`: the lines they hold whole
    /// (a window's last, short line whole to the window's end) are known.
    pub(crate) fn record(&self, from: usize, bytes: &[u8]) {
        let to = (from + bytes.len()).min(self.len);
        let mut line = from.next_multiple_of(LINE);
        while line < to {
            let end = (line + LINE).min(self.len);
            if end > to {
                break;
            }
            self.lines[line / LINE].store(print(&bytes[line - from..end - from]), Ordering::Relaxed);
            line = end;
        }
    }

    /// Whether the part `[from, to)` (offsets) changes if title memory's
    /// bytes `title` are stored over the lines around it; `title` begins at
    /// the first of them (`self.span(from, to).0`) and covers all of them.
    pub(crate) fn judge(&self, from: usize, to: usize, title: &[u8]) -> Verdict {
        let (lo, hi) = self.span(from, to);
        if lo >= hi || title.len() < hi - lo {
            return Verdict::Unknown;
        }
        let (mut edge, mut unknown) = (false, false);
        let mut line = lo;
        while line < hi {
            let end = (line + LINE).min(self.len);
            let kept = self.lines[line / LINE].load(Ordering::Relaxed);
            if kept == 0 {
                unknown = true;
            } else if kept != print(&title[line - lo..end - lo]) {
                if from <= line && end <= to {
                    return Verdict::Differs;
                }
                edge = true;
            }
            line = end;
        }
        match (unknown, edge) {
            (true, _) => Verdict::Unknown,
            (false, true) => Verdict::Edge,
            (false, false) => Verdict::Same,
        }
    }

    /// The pieces of `[from, to)` in its first and last line, the ones
    /// [`Verdict::Edge`] leaves open (joined when they meet).
    pub(crate) fn edges(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let to = to.min(self.len);
        if from >= to {
            return Vec::new();
        }
        let first = (from, to.min((from / LINE + 1) * LINE));
        let last = (from.max((to - 1) / LINE * LINE), to);
        if last.0 <= first.1 { vec![(first.0, last.1)] } else { vec![first, last] }
    }
}

impl Drop for Prints {
    fn drop(&mut self) {
        STATS[S_WINDOWS].fetch_sub(1, Ordering::Relaxed);
        STATS[S_BYTES].fetch_sub((self.lines.len() * 8) as u64, Ordering::Relaxed);
    }
}

/// Windows with prints now and their bytes; then, since the last line:
/// compares (parts) the prints answered, their bytes, of them the ones that
/// changed nothing; parts left to the old compare (read in card memory),
/// their bytes; parts taken as changed unread (`=2`), their bytes; µs spent
/// reading title memory and judging; stores recorded, their bytes.
static STATS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
const S_WINDOWS: usize = 0;
const S_BYTES: usize = 1;
const S_ANSWERED: usize = 2;
const S_ANSWERED_BYTES: usize = 3;
const S_SAME: usize = 4;
const S_READ: usize = 5;
const S_READ_BYTES: usize = 6;
const S_TAKEN: usize = 7;
const S_TAKEN_BYTES: usize = 8;
const S_US: usize = 9;
const S_RECORDED: usize = 10;
const S_RECORDED_BYTES: usize = 11;

/// A part of `bytes` the prints answered: `same` if it changes nothing.
pub(crate) fn answered(bytes: usize, same: bool) {
    STATS[S_ANSWERED].fetch_add(1, Ordering::Relaxed);
    STATS[S_ANSWERED_BYTES].fetch_add(bytes as u64, Ordering::Relaxed);
    if same {
        STATS[S_SAME].fetch_add(1, Ordering::Relaxed);
    }
}

/// A part of `bytes` the prints could not answer: `read` in card memory
/// (the old compare), else taken as changed.
pub(crate) fn unanswered(bytes: usize, read: bool) {
    let (n, b) = if read { (S_READ, S_READ_BYTES) } else { (S_TAKEN, S_TAKEN_BYTES) };
    STATS[n].fetch_add(1, Ordering::Relaxed);
    STATS[b].fetch_add(bytes as u64, Ordering::Relaxed);
}

/// Time spent judging since `at`.
pub(crate) fn judged_since(at: std::time::Instant) {
    STATS[S_US].fetch_add(at.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// A store of `bytes` recorded into prints.
pub(crate) fn recorded(bytes: usize) {
    STATS[S_RECORDED].fetch_add(1, Ordering::Relaxed);
    STATS[S_RECORDED_BYTES].fetch_add(bytes as u64, Ordering::Relaxed);
}

/// The frame-rate line's part, per frame over `frames`; `None` while off.
pub(crate) fn line(frames: f64) -> Option<String> {
    if level() == 0 {
        return None;
    }
    let take = |i: usize| STATS[i].swap(0, Ordering::Relaxed) as f64 / frames.max(1.0);
    let (answered, answered_kb, same) = (take(S_ANSWERED), take(S_ANSWERED_BYTES) / 1024.0, take(S_SAME));
    let (read, read_kb) = (take(S_READ), take(S_READ_BYTES) / 1024.0);
    let (taken, taken_kb) = (take(S_TAKEN), take(S_TAKEN_BYTES) / 1024.0);
    let ms = take(S_US) / 1000.0;
    let (recorded, recorded_mb) = (take(S_RECORDED), take(S_RECORDED_BYTES) / (1024.0 * 1024.0));
    let windows = STATS[S_WINDOWS].load(Ordering::Relaxed);
    let kb = STATS[S_BYTES].load(Ordering::Relaxed) as f64 / 1024.0;
    Some(format!(
        "windows in card memory the CPU maps compared by fingerprints, per frame (VICTORY_BAR_PRINTS={}): {answered:.1} parts \
         answered without reading card memory ({answered_kb:.1} KB not read), {same:.1} of them changing nothing; {read:.1} \
         left to the old compare that reads card memory ({read_kb:.1} KB), {taken:.1} taken as changed unread ({taken_kb:.1} \
         KB); {ms:.2} ms judging; {recorded:.1} stores printed ({recorded_mb:.2} MB); prints kept for {windows} windows \
         ({kb:.0} KB)",
        level()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(len: usize, seed: u8) -> Vec<u8> {
        (0..len).map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed)).collect()
    }

    #[test]
    fn prints_are_never_zero_and_tell_one_word_apart() {
        let a = bytes(LINE, 1);
        assert_ne!(print(&a), 0);
        assert_ne!(print(&[]), 0);
        for i in 0..LINE {
            let mut b = a.clone();
            b[i] ^= 0x80;
            assert_ne!(print(&a), print(&b), "byte {i}");
        }
        // The length counts: a short line and its zero-padded whole differ.
        assert_ne!(print(&a[..60]), print(&[&a[..60], &[0u8; 4][..]].concat()));
    }

    #[test]
    fn windows_over_the_most_get_none() {
        assert!(Prints::new(0).is_none());
        assert!(Prints::new(MOST_BYTES + 1).is_none());
        assert_eq!(Prints::new(100).map(|p| p.len()), Some(100));
    }

    #[test]
    fn a_line_stored_whole_is_judged_against_title_memory() {
        let p = Prints::new(4096).unwrap();
        let title = bytes(4096, 7);
        // Nothing stored yet: not known.
        assert_eq!(p.judge(100, 200, &title[64..256]), Verdict::Unknown);
        p.record(0, &title);
        let (lo, hi) = p.span(100, 200);
        assert_eq!((lo, hi), (64, 256));
        assert_eq!(p.judge(100, 200, &title[lo..hi]), Verdict::Same);
        // A byte inside a line wholly in the part.
        let mut now = title.clone();
        now[150] ^= 1;
        assert_eq!(p.judge(100, 200, &now[lo..hi]), Verdict::Differs);
        // A byte in the first line but outside the part: only an edge.
        let mut now = title.clone();
        now[70] ^= 1;
        assert_eq!(p.judge(100, 200, &now[lo..hi]), Verdict::Edge);
        // A part that is exactly whole lines has no edges to doubt.
        let mut now = title.clone();
        now[64] ^= 1;
        assert_eq!(p.judge(64, 128, &now[64..128]), Verdict::Differs);
    }

    #[test]
    fn a_store_in_part_of_a_line_forgets_it() {
        let p = Prints::new(1024).unwrap();
        let title = bytes(1024, 3);
        p.record(0, &title);
        assert_eq!(p.judge(0, 1024, &title), Verdict::Same);
        // A store of [100, 300): lines 64.. and ..320 are only partly in it.
        p.forget(100, 300);
        p.record(100, &title[100..300]);
        assert_eq!(p.judge(128, 256, &title[128..256]), Verdict::Same, "lines wholly in the store are known again");
        assert_eq!(p.judge(64, 128, &title[64..128]), Verdict::Unknown, "the first line, stored in part");
        assert_eq!(p.judge(256, 320, &title[256..320]), Verdict::Unknown, "the last line, stored in part");
        assert_eq!(p.judge(0, 64, &title[0..64]), Verdict::Same, "untouched lines stay known");
    }

    #[test]
    fn the_short_last_line_of_a_window_is_whole_to_its_end() {
        let p = Prints::new(100).unwrap();
        let title = bytes(100, 9);
        assert_eq!(p.span(70, 90), (64, 100));
        p.record(64, &title[64..100]);
        // The store of [64, 100) holds the short last line whole.
        assert_eq!(p.judge(70, 90, &title[64..100]), Verdict::Same);
        assert_eq!(p.judge(0, 64, &title[0..64]), Verdict::Unknown);
        let mut now = title.clone();
        now[99] ^= 1;
        assert_eq!(p.judge(64, 100, &now[64..100]), Verdict::Differs);
    }

    #[test]
    fn edges_are_the_parts_in_the_first_and_last_line() {
        let p = Prints::new(4096).unwrap();
        assert_eq!(p.edges(100, 300), vec![(100, 128), (256, 300)]);
        assert_eq!(p.edges(100, 120), vec![(100, 120)]);
        assert_eq!(p.edges(100, 150), vec![(100, 150)]);
        assert_eq!(p.edges(64, 192), vec![(64, 192)]);
        assert_eq!(p.edges(64, 320), vec![(64, 128), (256, 320)]);
    }

    #[test]
    fn the_counts_of_the_line_are_per_frame() {
        LEVEL_TEST.set(Some(1));
        let _ = line(1.0);
        answered(2048, true);
        answered(1024, false);
        unanswered(1024, true);
        unanswered(2048, false);
        let l = line(2.0).unwrap();
        assert!(l.contains("1.0 parts answered without reading card memory (1.5 KB not read), 0.5 of them"), "{l}");
        assert!(l.contains("0.5 left to the old compare that reads card memory (0.5 KB), 0.5 taken as changed unread (1.0 KB)"), "{l}");
        LEVEL_TEST.set(None);
    }
}
