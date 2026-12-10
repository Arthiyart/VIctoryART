//! [`super::take`] by words (`VICTORY_TAKE_WORDS=1`, off by default;
//! `VICTORY_TAKE_WORDS=check` or `VICTORY_TAKE_WORDS_CHECK=1`: both ways,
//! compared).
//!
//! The maps of marks are one byte a slot (what the title's patched stores
//! and our own calls write). Taking them one byte at a time loaded and
//! swapped each of the 128 slots of every marked chunk: 1.0-1.7 ms a frame
//! with 66-95k slots told. Here the same bytes are read as
//! 64-bit words (the maps are made of words, [`super::adopt_now`]): a word
//! of 8 slots with no mark is passed over with one load, one with marks is
//! taken with one swap, and a word with all 8 set is a run of 8 at once.
//! The chunk map is read by words too: 8 chunks with no mark, one load.
//!
//! Exact: a slot is taken when its byte was set, as before, each mark
//! cleared by the swap that read it, and the runs come in slot order. A
//! chunk's byte is still cleared before its slots are read, so a mark set
//! meanwhile sets it again (the next taking finds it). Byte stores and word
//! swaps on the same memory are both locked or plain aligned accesses on
//! x86: a byte store lands either before the swap (taken now) or after it
//! (left set for the next taking).
//!
//! Check: the marked slots are first read without clearing them (the old
//! way's slots), then taken by words; a slot the old way saw that the words
//! did not take is counted as missing (and taken all the same: the result is
//! the union), a slot the words took that the first read did not see was
//! marked in between (counted apart, not a fault).
//!
//! From lobomfz/VIctory-xmem 7369f46 (Tim-van-Oudheusden): "8-slot SWAR
//! AtomicU64 take()" (take 0.474 -> 0.129 ms there, RX 7900 XT, Linux).
//!
//! Its line, with renderer port 2's: takings by words, words swapped, full
//! words, and under check slots compared, missing, marked in between.

use std::sync::atomic::{
    AtomicU8, AtomicU64,
    Ordering::{AcqRel, Relaxed},
};

/// How the marked slots are taken.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Mode {
    /// One byte at a time, as before.
    Bytes,
    /// By words.
    Words,
    /// Both, compared.
    Check,
}

/// What `VICTORY_TAKE_WORDS` (and `VICTORY_TAKE_WORDS_CHECK`) say.
fn mode_of(spec: Option<&str>, check: Option<&str>) -> Mode {
    if check.is_some_and(|v| v.trim() == "1") {
        return Mode::Check;
    }
    match spec.map(str::trim) {
        Some("check") => Mode::Check,
        Some(v) if !v.is_empty() && v != "0" => Mode::Words,
        _ => Mode::Bytes,
    }
}

/// The mode, read once.
pub(super) fn mode() -> Mode {
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let m = mode_of(
            std::env::var("VICTORY_TAKE_WORDS").ok().as_deref(),
            std::env::var("VICTORY_TAKE_WORDS_CHECK").ok().as_deref(),
        );
        if m != Mode::Bytes {
            tracing::info!(mode = ?m, "renderer port 2: marked slots taken 8 at a time as words (VICTORY_TAKE_WORDS; from lobomfz/VIctory-xmem 7369f46)");
        }
        m
    })
}

/// Slots of a word (one byte each).
const SLOTS_PER_WORD: usize = 8;

/// A word whose 8 slots are all marked.
const FULL: u64 = 0x0101_0101_0101_0101;

/// Since the last line: takings by words, words swapped, full words; under
/// check: slots compared, missing, marked in between.
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Since the start: slots the words missed (check).
static MISSING_ALL: AtomicU64 = AtomicU64::new(0);

/// Adds slot run `(index, len)` to `runs` (in slot order).
#[inline]
fn push(runs: &mut Vec<(u32, u32)>, index: u32, len: u32) {
    match runs.last_mut() {
        Some((at, n)) if *at + *n == index => *n += len,
        _ => runs.push((index, len)),
    }
}

/// The maps of the marked heap as the words see them.
pub(super) struct Maps<'a> {
    /// The slot map, 8 slots a word, padded to whole chunks.
    pub slot_words: &'a [AtomicU64],
    /// The chunk map, 8 chunks a word.
    pub chunk_words: &'a [AtomicU64],
    /// The chunk map by bytes (the same memory), `chunk_count` of them.
    pub chunks: &'a [AtomicU8],
    /// Slots of the heap.
    pub count: usize,
    /// Slots a chunk stands for.
    pub chunk: usize,
}

/// Takes the marked slots by words into `runs`: how many.
pub(super) fn take(m: &Maps, runs: &mut Vec<(u32, u32)>) -> u64 {
    let words_per_chunk = m.chunk / SLOTS_PER_WORD;
    let count = m.count as u32;
    let (mut n, mut swapped, mut full) = (0u64, 0u64, 0u64);
    for (ci, chunk_word) in m.chunk_words.iter().enumerate() {
        let mut cw = chunk_word.load(Relaxed);
        while cw != 0 {
            let b = (cw.trailing_zeros() >> 3) as usize;
            cw &= !(0xffu64 << (b * 8));
            let c = ci * 8 + b;
            let Some(chunk) = m.chunks.get(c) else { break };
            // Cleared before its slots are read: a mark set meanwhile sets it again.
            chunk.swap(0, AcqRel);
            let base_word = c * words_per_chunk;
            for w in 0..words_per_chunk {
                let Some(sw) = m.slot_words.get(base_word + w) else { break };
                if sw.load(Relaxed) == 0 {
                    continue;
                }
                let mut v = sw.swap(0, AcqRel);
                if v == 0 {
                    continue;
                }
                swapped += 1;
                let base = ((base_word + w) * SLOTS_PER_WORD) as u32;
                if v == FULL && base + SLOTS_PER_WORD as u32 <= count {
                    full += 1;
                    n += SLOTS_PER_WORD as u64;
                    push(runs, base, SLOTS_PER_WORD as u32);
                    continue;
                }
                while v != 0 {
                    let off = v.trailing_zeros() >> 3;
                    v &= !(0xffu64 << (off * 8));
                    let index = base + off;
                    if index < count {
                        n += 1;
                        push(runs, index, 1);
                    }
                }
            }
        }
    }
    COUNTS[0].fetch_add(1, Relaxed);
    COUNTS[1].fetch_add(swapped, Relaxed);
    COUNTS[2].fetch_add(full, Relaxed);
    n
}

/// The marked slots the old way would take, read without clearing them:
/// those set in a chunk whose byte is set.
fn peek(m: &Maps, slots: &[AtomicU8]) -> Vec<u32> {
    let mut out = Vec::new();
    for (c, chunk) in m.chunks.iter().enumerate() {
        if chunk.load(Relaxed) == 0 {
            continue;
        }
        let first = c * m.chunk;
        for (i, slot) in slots[first.min(m.count)..(first + m.chunk).min(m.count)].iter().enumerate() {
            if slot.load(Relaxed) != 0 {
                out.push((first + i) as u32);
            }
        }
    }
    out
}

/// Check: the old way's slots (read first, not cleared), then taken by
/// words; compared; the union into `runs`. How many slots in `runs`.
pub(super) fn take_checked(m: &Maps, slots: &[AtomicU8], runs: &mut Vec<(u32, u32)>) -> u64 {
    let old = peek(m, slots);
    let mut words = Vec::new();
    take(m, &mut words);
    let new: Vec<u32> = words.iter().flat_map(|&(at, len)| at..at + len).collect();
    let (mut missing, mut between) = (0u64, 0u64);
    let mut lost = Vec::new();
    // Both in slot order.
    let (mut i, mut j) = (0, 0);
    let mut union = Vec::with_capacity(new.len().max(old.len()));
    while i < old.len() || j < new.len() {
        match (old.get(i), new.get(j)) {
            (Some(&o), Some(&w)) if o == w => {
                union.push(o);
                i += 1;
                j += 1;
            }
            (Some(&o), Some(&w)) if o < w => {
                missing += 1;
                lost.push(o);
                union.push(o);
                i += 1;
            }
            (Some(_), Some(&w)) => {
                between += 1;
                union.push(w);
                j += 1;
            }
            (Some(&o), None) => {
                missing += 1;
                lost.push(o);
                union.push(o);
                i += 1;
            }
            (None, Some(&w)) => {
                between += 1;
                union.push(w);
                j += 1;
            }
            (None, None) => break,
        }
    }
    if missing > 0 {
        // A slot the words did not take: its mark is still set (cleared only
        // by a taking), cleared now as the old way would have.
        for &s in &lost {
            if let Some(slot) = slots.get(s as usize) {
                slot.store(0, Relaxed);
            }
        }
        if MISSING_ALL.fetch_add(missing, Relaxed) == 0 {
            tracing::warn!(missing, "renderer port 2: marked slots the words did not take (VICTORY_TAKE_WORDS=check); taken all the same");
        }
    }
    COUNTS[3].fetch_add(old.len() as u64, Relaxed);
    COUNTS[4].fetch_add(missing, Relaxed);
    COUNTS[5].fetch_add(between, Relaxed);
    let n = union.len() as u64;
    for s in union {
        push(runs, s, 1);
    }
    n
}

/// With renderer port 2's line: what the words did per frame over `frames`.
pub(super) fn line(frames: f64) {
    if mode() == Mode::Bytes {
        return;
    }
    let [takings, swapped, full, compared, missing, between] = [0, 1, 2, 3, 4, 5].map(|i| COUNTS[i].swap(0, Relaxed));
    tracing::info!(
        "renderer port 2 take by words (VICTORY_TAKE_WORDS={}) per frame: {:.1} takings, {:.0} words swapped, {:.0} of them full (8 slots); check: {:.0} slots compared, {:.2} missing, {:.1} marked in between; since the start {} missing",
        if mode() == Mode::Check { "check" } else { "1" },
        takings as f64 / frames,
        swapped as f64 / frames,
        full as f64 / frames,
        compared as f64 / frames,
        missing as f64 / frames,
        between as f64 / frames,
        MISSING_ALL.load(Relaxed)
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn maps(count: usize, chunk: usize) -> (Vec<AtomicU64>, Vec<AtomicU64>, usize) {
        let chunk_count = count.div_ceil(chunk);
        let slots = (0..chunk_count * chunk / 8).map(|_| AtomicU64::new(0)).collect();
        let chunks = (0..chunk_count.div_ceil(8)).map(|_| AtomicU64::new(0)).collect();
        (slots, chunks, chunk_count)
    }

    fn bytes(words: &[AtomicU64], n: usize) -> &[AtomicU8] {
        assert!(n <= words.len() * 8);
        // SAFETY: the words hold at least `n` bytes, alive as long as they are.
        unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<AtomicU8>(), n) }
    }

    #[test]
    fn mode_reads_the_switch() {
        assert_eq!(mode_of(None, None), Mode::Bytes);
        assert_eq!(mode_of(Some("0"), None), Mode::Bytes);
        assert_eq!(mode_of(Some("1"), None), Mode::Words);
        assert_eq!(mode_of(Some("check"), None), Mode::Check);
        assert_eq!(mode_of(None, Some("1")), Mode::Check);
    }

    #[test]
    fn words_take_what_bytes_took_as_runs_in_order() {
        let count = 1000;
        let (sw, cw, chunk_count) = maps(count, 128);
        let slots = bytes(&sw, count);
        let chunks = bytes(&cw, chunk_count);
        let m = Maps { slot_words: &sw, chunk_words: &cw, chunks, count, chunk: 128 };
        let mark = |s: usize| {
            slots[s].store(1, Relaxed);
            chunks[s / 128].store(1, Relaxed);
        };
        for s in [5, 6, 300, 999] {
            mark(s);
        }
        for s in 16..32 {
            mark(s);
        }
        for s in 120..136 {
            mark(s);
        }
        let mut runs = Vec::new();
        assert_eq!(take(&m, &mut runs), 4 + 16 + 16);
        assert_eq!(runs, [(5, 2), (16, 16), (120, 16), (300, 1), (999, 1)]);
        let mut again = Vec::new();
        assert_eq!(take(&m, &mut again), 0);
        assert!(again.is_empty());
        assert!(slots.iter().all(|s| s.load(Relaxed) == 0));
        assert!(chunks.iter().all(|c| c.load(Relaxed) == 0));
    }

    #[test]
    fn check_takes_the_union_and_counts_nothing_missing() {
        let count = 4096;
        let (sw, cw, chunk_count) = maps(count, 128);
        let slots = bytes(&sw, count);
        let chunks = bytes(&cw, chunk_count);
        let m = Maps { slot_words: &sw, chunk_words: &cw, chunks, count, chunk: 128 };
        let mut seed = 0x1234_5678u32;
        let mut want = std::collections::BTreeSet::new();
        for _ in 0..700 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let s = (seed >> 8) as usize % count;
            slots[s].store(1, Relaxed);
            chunks[s / 128].store(1, Relaxed);
            want.insert(s as u32);
        }
        let before = COUNTS[4].load(Relaxed);
        let mut runs = Vec::new();
        assert_eq!(take_checked(&m, slots, &mut runs), want.len() as u64);
        let got: Vec<u32> = runs.iter().flat_map(|&(a, l)| a..a + l).collect();
        assert_eq!(got, want.into_iter().collect::<Vec<_>>());
        assert_eq!(COUNTS[4].load(Relaxed), before);
    }
}
