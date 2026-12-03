//! Fewer heap calls on the submitting thread (`VICTORY_LINE_REUSE=1`; off
//! by default, unset or 0: as before; `check`: on, and every reused result
//! compared with the one made as before).
//!
//! Why. The in-game sampling profile of the submitting thread (t59, 40 s
//! walking, 40.8 ms frames) has 3.9 ms a frame inside the Windows heap
//! (`RtlAllocateHeap`, `RtlReAllocateHeap`, `RtlFreeHeap`; shown as
//! `RtlSizeHeap`, `RtlGetSuiteMask`, `RtlSetProcessPreferredUILanguages`,
//! `RtlMoveMemory`, nearest exports of the heap's unexported insides, by
//! their callers), plus 0.63 ms rehashing growing tables and 0.65 ms
//! sorting the reads of one-sided copies a submission sends. The largest
//! callers: [`super::fronts_of`] 0.48 ms + 0.19 ms rehash (two tables and
//! three vectors grown from nothing for each of ~40 lists a frame),
//! `join_keys` 0.19 + 0.10 ms, `under_by_steps` 0.08 + 0.10 ms,
//! `one_sided_reads` and `flightreads::flown` 0.09 + 0.65 ms sorting +
//! 0.06 ms.
//!
//! What it does.
//! - The tables that only say where a copy is in a vector being built
//!   (looked up by key, never gone through) are kept per thread and cleared
//!   instead of made and grown again ([`with_places`], [`with_index`]).
//! - The vectors of what a list's steps say ([`super::Fronts`]) are built in
//!   kept vectors and moved out with one allocation of their exact length.
//! - The reads of one-sided copies ([`super::flightreads`]): a range that
//!   overlaps or touches the copy's range just before it is joined to it as
//!   they are gathered (steps refresh the same copy many times on end), and
//!   they are sorted by copy and start only.
//!
//! Why it is exact. A table that is looked up only, never gone through,
//! gives the same answers whatever its capacity and history once cleared.
//! A vector's capacity changes none of its elements. The reads are
//! normalised by `flightreads::normalized` into the union of each copy's
//! ranges, ranges that overlap or touch joined: two ranges of one copy that
//! overlap or touch have that union as their hull, so joining them first
//! leaves the union as it was; and two ranges of one copy with the same
//! start are joined whatever their order (the second starts at most where
//! the first ends), so the end need not be sorted on. `check` compares each
//! with the result made as before and says so once if any differed.

use std::cell::RefCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::ByCopy;

/// `VICTORY_LINE_REUSE`: 0 off, 1 on, 2 on and checked.
fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_LINE_REUSE").as_deref().map(str::trim) {
        Ok("1") => 1,
        Ok("check") => 2,
        _ => 0,
    })
}

/// Whether the switch is on (`1` or `check`).
pub(super) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = IN_TEST.with(|t| t.get()) {
        return on;
    }
    mode() != 0
}

/// Whether results are compared with those made as before.
pub(super) fn checking() -> bool {
    #[cfg(test)]
    if IN_TEST.with(|t| t.get()).is_some() {
        return true;
    }
    mode() == 2
}

#[cfg(test)]
thread_local! {
    /// The switch for this thread's tests (None: as set).
    pub(super) static IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Since the last frame line: tables reused, reads of one-sided copies
/// gathered, those joined to the one before as gathered; checks made,
/// checks that differed (since the start).
pub(super) static STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
pub(super) const S_TABLES: usize = 0;
pub(super) const S_READS: usize = 1;
pub(super) const S_JOINED: usize = 2;
pub(super) const S_CHECKS: usize = 3;
pub(super) const S_DIFFERED: usize = 4;

/// A kept table larger than this many entries is let go after use (one
/// odd submission does not hold its memory for the rest of the run).
const KEEP_MOST: usize = 1 << 16;

thread_local! {
    static INDEX_A: RefCell<ByCopy<usize>> = RefCell::new(ByCopy::default());
    static INDEX_B: RefCell<ByCopy<usize>> = RefCell::new(ByCopy::default());
    static PLACES: RefCell<ByCopy<Option<usize>>> = RefCell::new(ByCopy::default());
}

fn with_kept<T, R>(
    key: &'static std::thread::LocalKey<RefCell<ByCopy<T>>>,
    f: impl FnOnce(&mut ByCopy<T>) -> R,
) -> R {
    if !on() {
        return f(&mut ByCopy::default());
    }
    let mut f = Some(f);
    let done = key
        .try_with(|cell| match cell.try_borrow_mut() {
            Ok(mut table) => {
                table.clear();
                STATS[S_TABLES].fetch_add(1, Relaxed);
                let out = (f.take().expect("once"))(&mut table);
                if table.capacity() > KEEP_MOST {
                    *table = ByCopy::default();
                } else {
                    table.clear();
                }
                Some(out)
            }
            Err(_) => None,
        })
        .ok()
        .flatten();
    match done {
        Some(out) => out,
        // (In use already on this thread, or the thread ending.)
        None => (f.take().expect("once"))(&mut ByCopy::default()),
    }
}

/// Runs `f` with an empty table of copy keys to places, kept per thread
/// when the switch is on (`which` tells apart two used at once).
pub(super) fn with_index<R>(which: bool, f: impl FnOnce(&mut ByCopy<usize>) -> R) -> R {
    if which { with_kept(&INDEX_B, f) } else { with_kept(&INDEX_A, f) }
}

/// [`with_index`] for a table of optional places.
pub(super) fn with_places<R>(f: impl FnOnce(&mut ByCopy<Option<usize>>) -> R) -> R {
    with_kept(&PLACES, f)
}

/// `v` moved into a vector of its exact length (one allocation), `v` left
/// empty with its capacity, for the next use.
pub(super) fn exact<T>(v: &mut Vec<T>) -> Vec<T> {
    let mut out = Vec::with_capacity(v.len());
    out.append(v);
    out
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

/// Vectors kept per thread for [`super::fronts_of`].
#[derive(Default)]
pub(super) struct Scratch {
    pub(super) shadows: Vec<(usize, std::sync::Arc<crate::shadow::Shadow>)>,
    pub(super) asked: Vec<super::sub_spans::Span>,
    pub(super) copies: Vec<(usize, super::sub_spans::Span, bool)>,
}

/// Runs `f` with this thread's kept [`Scratch`], empty, if it is free.
pub(super) fn with_scratch<R>(f: impl FnOnce(Option<&mut Scratch>) -> R) -> R {
    let mut f = Some(f);
    let done = SCRATCH
        .try_with(|cell| match cell.try_borrow_mut() {
            Ok(mut s) => {
                s.shadows.clear();
                s.asked.clear();
                s.copies.clear();
                let out = (f.take().expect("once"))(Some(&mut s));
                // (Nothing kept that holds a copy alive.)
                s.shadows.clear();
                if s.shadows.capacity() > KEEP_MOST {
                    *s = Scratch::default();
                }
                Some(out)
            }
            Err(_) => None,
        })
        .ok()
        .flatten();
    match done {
        Some(out) => out,
        None => (f.take().expect("once"))(None),
    }
}

/// Adds the read `(copy, from, to)` to `reads`, joined to the last one if
/// that is of the same copy and overlaps or touches it: whether it was.
#[inline]
pub(super) fn push_read(reads: &mut Vec<(u64, usize, usize)>, read: (u64, usize, usize)) -> bool {
    if let Some(last) = reads.last_mut()
        && last.0 == read.0
        && read.1 <= last.2
        && last.1 <= read.2
    {
        last.1 = last.1.min(read.1);
        last.2 = last.2.max(read.2);
        return true;
    }
    reads.push(read);
    false
}

/// A check made; `same` whether it found the results equal.
pub(super) fn checked(same: bool, what: &'static str) {
    STATS[S_CHECKS].fetch_add(1, Relaxed);
    if !same {
        let n = STATS[S_DIFFERED].fetch_add(1, Relaxed) + 1;
        if n <= 4 || n.is_power_of_two() {
            tracing::warn!(n, what, "VICTORY_LINE_REUSE=check: a result differed from the one made as before (the one made as before is used)");
        }
    }
}

/// The frame line.
pub(super) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let [tables, reads, joined, checks] = [S_TABLES, S_READS, S_JOINED, S_CHECKS].map(|i| STATS[i].swap(0, Relaxed) as f64 / frames);
    let differed = STATS[S_DIFFERED].load(Relaxed);
    tracing::info!(
        "fewer heap calls on the submitting thread per frame (VICTORY_LINE_REUSE): {tables:.0} tables reused, {reads:.0} reads of \
         one-sided copies gathered, {joined:.0} of them joined to the one before{}",
        if checking() { format!("; {checks:.0} results checked, {differed} differed since the start") } else { String::new() }
    );
}

#[cfg(test)]
mod tests {
    use super::super::{ListFront, Step, flightreads, fronts_of_in, fronts_of_plain, fronts_same, join_keys, join_keys_in, sub_spans};
    use super::{ByCopy, IN_TEST, Scratch, push_read};
    use std::sync::Arc;

    fn rng(mut seed: u64) -> impl FnMut(usize) -> usize {
        move |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n.max(1)
        }
    }

    /// Reads joined as gathered and sorted by copy and start normalise to
    /// what the reads as they were normalise to.
    #[test]
    fn reads_joined_as_gathered_normalise_alike() {
        let mut next = rng(0x2545_f491_4f6c_dd1d);
        for round in 0..2000 {
            let mut plain = Vec::new();
            let mut joined = Vec::new();
            for _ in 0..next(200) {
                let copy = next(6) as u64;
                for _ in 0..1 + next(5) {
                    let from = 0x1000 + next(1 << 12) * 4;
                    let to = from + 1 + next(64) * 4;
                    plain.push((copy, from, to));
                    push_read(&mut joined, (copy, from, to));
                }
            }
            assert!(joined.len() <= plain.len());
            assert_eq!(flightreads::normalized_by_key(joined), flightreads::normalized(plain), "round {round}");
        }
    }

    fn copies(n: usize) -> Vec<Arc<crate::shadow::Shadow>> {
        (0..n)
            .map(|i| {
                let data = Box::leak(vec![0u8; 4096].into_boxed_slice()).as_mut_ptr();
                crate::shadow::Shadow::unbacked(0x1000_0000 + (i as u64) * 0x10_0000, data, 4096, false)
            })
            .collect()
    }

    /// A list's fronts made in kept tables and vectors, one list after
    /// another, are those made as before; and so are their refreshes in front.
    #[test]
    fn fronts_in_kept_tables_are_the_same() {
        IN_TEST.set(Some(true));
        let mut next = rng(0x9e37_79b9_7f4a_7c15);
        for gap in [None, Some(4096)] {
            sub_spans::GAP_IN_TEST.set(Some(gap));
            let mut scratch = Scratch::default();
            for round in 0..300 {
                let all = copies(1 + next(40));
                let mut steps = Vec::new();
                for _ in 0..next(300) {
                    let copy = &all[next(all.len())];
                    let from = 0x1000_0000 + next(1 << 22);
                    steps.push(match next(10) {
                        0 => Step::GpuWrite(copy.clone(), from, next(256)),
                        1 => Step::Copy(from, from + 64, 16),
                        _ => Step::Refresh(copy.clone(), from, next(512)),
                    });
                }
                let cut = next(steps.len() + 1);
                let made = [fronts_of_in(&steps[..cut], &mut scratch), fronts_of_in(&steps[cut..], &mut scratch)];
                let plain = [fronts_of_plain(&steps[..cut]), fronts_of_plain(&steps[cut..])];
                for (m, p) in made.iter().zip(&plain) {
                    assert!(fronts_same(m, p), "round {round}, gap {gap:?}");
                }
                let lists = |f: &[super::super::Fronts; 2]| f.each_ref().map(|f| ListFront { copies: f.front.copies.clone(), ..Default::default() });
                let (a, b) = (lists(&made), lists(&plain));
                let parts: Vec<usize> = if next(2) == 0 { vec![1] } else { vec![] };
                let room = a.iter().map(|f| f.copies.len()).sum();
                let mut at = ByCopy::default();
                at.insert(1, 1);
                at.clear();
                assert_eq!(
                    join_keys_in(a.iter().map(|f| f.copies.as_slice()), &parts, gap, &mut at, room),
                    join_keys(b.iter().map(|f| f.copies.as_slice()), &parts),
                    "round {round}, gap {gap:?}"
                );
            }
        }
        sub_spans::GAP_IN_TEST.set(None);
        IN_TEST.set(None);
    }

    /// Microbenchmark (ignored; `cargo test --release -p victory-gpu
    /// line_reuse_bench -- --ignored --nocapture`): a frame's walk of 40 lists
    /// of 1,000 steps over 120 copies each, and its 20,000 one-sided reads,
    /// as before and with the switch.
    #[test]
    #[ignore]
    fn line_reuse_bench() {
        sub_spans::GAP_IN_TEST.set(Some(None));
        let mut next = rng(0x1234_5678_9abc_def1);
        let all = copies(4500);
        let lists: Vec<Vec<Step>> = (0..40)
            .map(|l| {
                let mut steps = Vec::new();
                while steps.len() < 1000 {
                    let copy = &all[l * 110 + next(120)];
                    for _ in 0..1 + next(8) {
                        let from = 0x1000_0000 + next(1 << 22);
                        steps.push(if next(12) == 0 { Step::GpuWrite(copy.clone(), from, 256) } else { Step::Refresh(copy.clone(), from, 512) });
                    }
                }
                steps
            })
            .collect();
        let mut reads = Vec::new();
        for l in &lists {
            for s in l {
                if let Step::Refresh(c, from, len) = s {
                    reads.push((c.id(), *from, *from + *len));
                }
            }
        }
        let rounds = 200;
        let t = std::time::Instant::now();
        for _ in 0..rounds {
            let f: Vec<_> = lists.iter().map(|l| fronts_of_plain(l)).collect();
            std::hint::black_box(f);
        }
        let plain = t.elapsed().as_secs_f64() * 1e3 / rounds as f64;
        let mut scratch = Scratch::default();
        IN_TEST.set(Some(true));
        let t = std::time::Instant::now();
        for _ in 0..rounds {
            let f: Vec<_> = lists.iter().map(|l| fronts_of_in(l, &mut scratch)).collect();
            std::hint::black_box(f);
        }
        let kept = t.elapsed().as_secs_f64() * 1e3 / rounds as f64;
        // The reads as scattered as the steps above, and as packed as a
        // copy's ranges one after another (each starts where the last ended).
        let mut packed = reads.clone();
        for i in 1..packed.len() {
            if packed[i].0 == packed[i - 1].0 {
                let n = packed[i].2 - packed[i].1;
                packed[i].1 = packed[i - 1].2;
                packed[i].2 = packed[i].1 + n;
            }
        }
        let mut line = format!("fronts of 40 lists: {plain:.3} ms as before, {kept:.3} ms kept");
        for (what, reads) in [("scattered", &reads), ("packed", &packed)] {
            let t = std::time::Instant::now();
            for _ in 0..rounds {
                let mut gathered = Vec::new();
                for &r in reads.iter() {
                    gathered.push(r);
                }
                std::hint::black_box(flightreads::normalized(gathered));
            }
            let rplain = t.elapsed().as_secs_f64() * 1e3 / rounds as f64;
            let t = std::time::Instant::now();
            for _ in 0..rounds {
                let mut joined = Vec::new();
                for &r in reads.iter() {
                    push_read(&mut joined, r);
                }
                std::hint::black_box(flightreads::normalized_by_key(joined));
            }
            let rkept = t.elapsed().as_secs_f64() * 1e3 / rounds as f64;
            line += &format!("; {} {what} one-sided reads gathered and normalised: {rplain:.3} ms as before, {rkept:.3} ms joined", reads.len());
        }
        println!("{line}");
        IN_TEST.set(None);
        sub_spans::GAP_IN_TEST.set(None);
    }
}
