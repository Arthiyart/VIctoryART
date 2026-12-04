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
//!
//! The second round (`VICTORY_LINE_REUSE=2`; `check2`: and checked; `1` and
//! `check` stay as they were). The in-game profile of t69 (40 s walking,
//! 39.4 ms frames, the first round off), heap calls by their first caller of
//! ours (`victory samples --callers victory::_::__rust_ --inclusive`): on the
//! submitting thread 4.0 ms a frame (growing vectors 1.76, allocations 1.32,
//! frees 0.89): `fronts_of` 0.47, `joined_keys` 0.20, `under_by_steps` 0.08
//! (the first round's); the submission's [`super::Batch`] made anew and
//! dropped (`hold_ahead` 0.07, `refresh_front` 0.15, `refresh_spans` 0.09,
//! `fill` 0.06, its drop 0.04), lists taken off (`list::detach_parts` 0.16,
//! `list::detach` 0.10), what parts taken along write (`take_along`'s
//! `join_written` with `declared_writes` 0.16 + 0.08), the journal's notes of
//! a range (`watch` `Held::range`/`Notes::range` 0.18, and 0.07 on each wide
//! thread), the one-sided reads 0.13, the guarded refreshes 0.09, ranges
//! joined 0.06. On each translating thread 1.27 ms: a table's readers
//! (`draw::FreshTable::note_ready`) 0.18 the largest.
//!
//! What it does: the submission's [`super::Batch`] is kept on its thread,
//! emptied, as `VICTORY_BATCH_KEEP=1` keeps it (without that switch's one walk
//! for the spans); a list's parts are taken off into vectors made for all of
//! the submission's lists; what parts write is gathered straight from their
//! steps, without a table and a vector per copy; the reads of one-sided
//! copies, the guarded refreshes and the notes of a range are gathered in
//! vectors kept per thread and moved out (one allocation, of the size a
//! vector grown one at a time ends at);
//! ranges are joined in place; and the first reader of a table a list makes
//! afresh is kept in the table itself, not in a vector of its own.
//!
//! Why it is exact: a vector's capacity changes none of its elements; the
//! [`super::Batch`]'s tables are only looked up and cleared, or kept per key
//! (`retain`, by each key alone), never gone through in their order (as
//! `VICTORY_BATCH_KEEP`); what parts write is joined (`join_ranges`: sorted,
//! those that overlap or touch made one), so the order its ranges are gathered
//! in and a range gathered twice change nothing; a table's readers are the
//! one in place and then those of its vector, in the order they came. `check2`
//! compares what parts write with the walk as before (and makes the first
//! round's checks).

use std::cell::RefCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::ByCopy;

/// `VICTORY_LINE_REUSE`: (level, checked). Level 0 off, 1 the tables and
/// vectors above, 2 those and the second round's ([`lean`]); `check` is level
/// 1 checked, `check2` level 2 checked.
fn mode() -> (u8, bool) {
    static MODE: OnceLock<(u8, bool)> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_LINE_REUSE").as_deref().map(str::trim) {
        Ok("1") => (1, false),
        Ok("2") => (2, false),
        Ok("check") => (1, true),
        Ok("check2") => (2, true),
        _ => (0, false),
    })
}

/// Whether the switch is on (`1`, `2`, `check` or `check2`).
pub(super) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = IN_TEST.with(|t| t.get()) {
        return on;
    }
    mode().0 != 0
}

/// Whether the second round is on too (`VICTORY_LINE_REUSE=2` or `check2`):
/// the heap calls of the submitting thread, the translating threads and the
/// wide pool that the first left (see "The second round" above).
pub(crate) fn lean() -> bool {
    #[cfg(test)]
    if let Some(on) = LEAN_IN_TEST.with(|t| t.get()) {
        return on;
    }
    mode().0 >= 2
}

/// Whether results are compared with those made as before.
pub(super) fn checking() -> bool {
    #[cfg(test)]
    if IN_TEST.with(|t| t.get()).is_some() || LEAN_IN_TEST.with(|t| t.get()).is_some() {
        return true;
    }
    mode().1
}

#[cfg(test)]
thread_local! {
    /// The switch for this thread's tests (None: as set).
    pub(super) static IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// [`lean`] for this thread's tests (None: as set).
    pub(crate) static LEAN_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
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

/// The second round's heap calls avoided since the last frame line (an
/// estimate: the allocations a vector made growing to its length from
/// nothing, less the one it is made with now; a kept table or vector counts
/// one).
pub(crate) static AVOIDED: AtomicU64 = AtomicU64::new(0);

/// The allocations a vector makes growing one at a time from nothing to `n`
/// (room for 4, then doubled).
pub(crate) fn grown(n: usize) -> u64 {
    if n == 0 {
        return 0;
    }
    let (mut room, mut calls) = (4usize, 1u64);
    while room < n {
        room *= 2;
        calls += 1;
    }
    calls
}

thread_local! {
    /// [`AVOIDED`]'s count on this thread not yet added to it (added in
    /// hundreds: no shared counter written by every thread at every call).
    static AVOIDED_HERE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Heap calls avoided ([`AVOIDED`]).
#[inline]
pub(crate) fn avoided(n: u64) {
    if n != 0 {
        let _ = AVOIDED_HERE.try_with(|here| {
            let now = here.get() + n;
            if now >= 256 {
                AVOIDED.fetch_add(now, Relaxed);
                here.set(0);
            } else {
                here.set(now);
            }
        });
    }
}

thread_local! {
    static KEPT_RANGES: RefCell<Vec<(usize, usize)>> = const { RefCell::new(Vec::new()) };
    static KEPT_READS: RefCell<Vec<(u64, usize, usize)>> = const { RefCell::new(Vec::new()) };
    static KEPT_NOTES: RefCell<Vec<(usize, u64)>> = const { RefCell::new(Vec::new()) };
}

/// `fill` run on this thread's kept vector (empty), what it put there moved
/// out into a vector with room for the next power of two (at least 4): one
/// allocation, none for nothing ([`lean`]). A fresh vector if the kept one is
/// in use.
///
/// Why that room: it is the size a vector grown one at a time ends at, so the
/// heap is asked for the sizes it was asked for before, once. Measured
/// (offline microbenchmark, the Windows heap, 8 threads each making
/// vectors of 1-100 ranges): grown 0.32-0.41 us a vector, moved out at its
/// exact length 0.30-0.34 us, at the power of two 0.09-0.10 us (one thread:
/// 0.22-0.25, 0.14-0.18, 0.08-0.16). Vectors over 16 KiB go to the heap's
/// back end whichever way.
fn gathered<T>(key: &'static std::thread::LocalKey<RefCell<Vec<T>>>, fill: impl FnOnce(&mut Vec<T>)) -> Vec<T> {
    let mut fill = Some(fill);
    let kept = key
        .try_with(|cell| match cell.try_borrow_mut() {
            Ok(mut v) => {
                v.clear();
                (fill.take().expect("once"))(&mut v);
                avoided(grown(v.len()).saturating_sub(1));
                let out = if v.is_empty() {
                    Vec::new()
                } else {
                    let mut out = Vec::with_capacity(v.len().next_power_of_two().max(4));
                    out.append(&mut v);
                    out
                };
                if v.capacity() > KEEP_MOST {
                    *v = Vec::new();
                }
                Some(out)
            }
            Err(_) => None,
        })
        .ok()
        .flatten();
    kept.unwrap_or_else(|| {
        let mut v = Vec::new();
        (fill.take().expect("once"))(&mut v);
        v
    })
}

/// [`gathered`] for ranges `(from, to)`.
pub(crate) fn gathered_ranges(fill: impl FnOnce(&mut Vec<(usize, usize)>)) -> Vec<(usize, usize)> {
    gathered(&KEPT_RANGES, fill)
}

/// [`gathered`] for reads `(copy, from, to)`.
pub(crate) fn gathered_reads(fill: impl FnOnce(&mut Vec<(u64, usize, usize)>)) -> Vec<(u64, usize, usize)> {
    gathered(&KEPT_READS, fill)
}

/// [`gathered`] for the journal's notes `(page, asking)`.
pub(crate) fn gathered_notes(fill: impl FnOnce(&mut Vec<(usize, u64)>)) -> Vec<(usize, u64)> {
    gathered(&KEPT_NOTES, fill)
}

/// `ranges` with `more`, sorted and joined where they overlap or touch, in
/// place (as `super::join_ranges`, without a second vector).
pub(crate) fn join_in_place(ranges: &mut Vec<(usize, usize)>, more: impl IntoIterator<Item = (usize, usize)>) {
    ranges.extend(more.into_iter().filter(|r| r.0 < r.1));
    ranges.sort_unstable();
    let mut kept = 0;
    for i in 0..ranges.len() {
        let (from, to) = ranges[i];
        if kept > 0 && from <= ranges[kept - 1].1 {
            ranges[kept - 1].1 = ranges[kept - 1].1.max(to);
        } else {
            ranges[kept] = (from, to);
            kept += 1;
        }
    }
    ranges.truncate(kept);
}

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
    let lean_part = if lean() {
        format!("; heap calls avoided per frame (second round, VICTORY_LINE_REUSE=2): ~{:.0}", AVOIDED.swap(0, Relaxed) as f64 / frames)
    } else {
        String::new()
    };
    tracing::info!(
        "fewer heap calls on the submitting thread per frame (VICTORY_LINE_REUSE): {tables:.0} tables reused, {reads:.0} reads of \
         one-sided copies gathered, {joined:.0} of them joined to the one before{lean_part}{}",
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

    /// `VICTORY_LINE_REUSE=2`: ranges joined in place are those joined into
    /// a second vector, whatever was there before.
    #[test]
    fn ranges_joined_in_place_are_the_same() {
        use super::super::join_ranges;
        use super::LEAN_IN_TEST;
        let mut next = rng(0x5851_f42d_4c95_7f2d);
        for round in 0..5000 {
            let start: Vec<(usize, usize)> = {
                let mut v: Vec<(usize, usize)> = (0..next(6)).map(|_| { let a = next(4000); (a, a + next(300)) }).collect();
                LEAN_IN_TEST.set(Some(false));
                let mut j = Vec::new();
                join_ranges(&mut j, std::mem::take(&mut v));
                j
            };
            let more: Vec<(usize, usize)> = (0..next(40)).map(|_| { let a = next(4000); (a, a + next(300)) }).collect();
            let (mut plain, mut lean) = (start.clone(), start.clone());
            LEAN_IN_TEST.set(Some(false));
            join_ranges(&mut plain, more.clone());
            LEAN_IN_TEST.set(Some(true));
            join_ranges(&mut lean, more.clone());
            let mut direct = start.clone();
            super::join_in_place(&mut direct, more);
            LEAN_IN_TEST.set(None);
            assert_eq!(lean, plain, "round {round}");
            assert_eq!(direct, plain, "round {round}");
        }
    }

    /// `VICTORY_LINE_REUSE=2`'s [`super::super::join_written`]: the ranges
    /// shaders may write gathered straight from the steps and joined are
    /// those of [`super::super::declared_writes`] (per copy, each range once,
    /// in the order met) flattened and joined, with the other writes beside.
    #[test]
    fn writes_gathered_straight_join_alike() {
        use super::super::join_ranges;
        use super::LEAN_IN_TEST;
        let mut next = rng(0x2545_f491_4f6c_dd1d);
        LEAN_IN_TEST.set(Some(false));
        for round in 0..3000 {
            // (copy, address, bytes) as `Step::GpuWrite`s of a few lists,
            // repeated as dispatches repeat them.
            let steps: Vec<(usize, usize, usize)> = (0..next(200)).map(|_| (next(8), 0x1000 + next(1 << 14), next(512))).collect();
            let others: Vec<(usize, usize)> = (0..next(10)).map(|_| { let a = 0x1000 + next(1 << 14); (a, a + next(256)) }).collect();
            // As before: a table of the copies' places, a seen set.
            let mut places: std::collections::HashMap<usize, usize> = Default::default();
            let mut seen = std::collections::HashSet::new();
            let mut back: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
            for &(key, address, len) in &steps {
                if !seen.insert((key, address, len)) {
                    continue;
                }
                let i = *places.entry(key).or_insert_with(|| {
                    back.push((key, Vec::new()));
                    back.len() - 1
                });
                back[i].1.push((address, address + len));
            }
            let mut written: Vec<(usize, usize)> = back.into_iter().flat_map(|(_, r)| r).collect();
            written.extend(others.iter().copied());
            let mut plain = Vec::new();
            join_ranges(&mut plain, written);
            // Straight, in a kept vector, joined in place.
            let lean = super::gathered_ranges(|w| {
                w.extend(steps.iter().map(|&(_, a, l)| (a, a + l)));
                w.extend(others.iter().copied());
                w.retain(|r| r.0 < r.1);
                super::join_in_place(w, std::iter::empty());
            });
            assert_eq!(lean, plain, "round {round}");
            assert!(lean.is_empty() || lean.capacity() == lean.len().next_power_of_two().max(4));
        }
        LEAN_IN_TEST.set(None);
    }

    /// Microbenchmark (ignored; `cargo test --release -p victory-gpu
    /// line_reuse_lean_bench -- --ignored --nocapture`): vectors grown from
    /// nothing as before against gathered in a kept one and moved out, and
    /// ranges joined into a second vector against in place, with the heap
    /// calls each makes (the Windows heap, as in the game), alone and with
    /// 8 threads doing the same beside.
    #[test]
    #[ignore]
    fn line_reuse_lean_bench() {
        use super::super::join_ranges;
        use super::LEAN_IN_TEST;
        let run = |threads: usize| {
            let work = move || {
                let mut next = rng(0x1234_5678 + threads as u64);
                let sizes: Vec<usize> = (0..4000).map(|_| 1 + next(2000)).collect();
                let ranges: Vec<Vec<(usize, usize)>> = (0..200).map(|_| (0..1 + next(600)).map(|_| { let a = next(1 << 20); (a, a + next(4096)) }).collect()).collect();
                let rounds = 20;
                let t = std::time::Instant::now();
                for _ in 0..rounds {
                    for &n in &sizes {
                        let mut v: Vec<(usize, usize)> = Vec::new();
                        for i in 0..n {
                            v.push((i, i + 1));
                        }
                        std::hint::black_box(v);
                    }
                }
                let grow = t.elapsed().as_secs_f64() * 1e6 / (rounds * sizes.len()) as f64;
                let t = std::time::Instant::now();
                for _ in 0..rounds {
                    for &n in &sizes {
                        let v = super::gathered_ranges(|v| {
                            for i in 0..n {
                                v.push((i, i + 1));
                            }
                        });
                        std::hint::black_box(v);
                    }
                }
                let kept = t.elapsed().as_secs_f64() * 1e6 / (rounds * sizes.len()) as f64;
                let calls: f64 = sizes.iter().map(|&n| super::grown(n) as f64).sum::<f64>() / sizes.len() as f64;
                let mut joins = [0f64; 2];
                for (k, lean) in [false, true].into_iter().enumerate() {
                    LEAN_IN_TEST.set(Some(lean));
                    let t = std::time::Instant::now();
                    for _ in 0..rounds {
                        for r in &ranges {
                            let mut j = Vec::new();
                            join_ranges(&mut j, r.iter().copied());
                            std::hint::black_box(j);
                        }
                    }
                    joins[k] = t.elapsed().as_secs_f64() * 1e6 / (rounds * ranges.len()) as f64;
                }
                LEAN_IN_TEST.set(None);
                (grow, kept, calls, joins)
            };
            let handles: Vec<_> = (0..threads).map(|_| std::thread::spawn(work)).collect();
            let all: Vec<_> = handles.into_iter().map(|h| h.join().expect("bench thread")).collect();
            let n = all.len() as f64;
            let mean = |f: &dyn Fn(&(f64, f64, f64, [f64; 2])) -> f64| all.iter().map(f).sum::<f64>() / n;
            println!(
                "{threads} thread(s): a vector of 1-2000 ranges grown as before {:.2} us ({:.1} heap calls), gathered and moved out {:.2} us (1); 200 joins of 1-600 ranges: into a second vector {:.2} us, in place {:.2} us",
                mean(&|r| r.0),
                mean(&|r| r.2),
                mean(&|r| r.1),
                mean(&|r| r.3[0]),
                mean(&|r| r.3[1]),
            );
        };
        run(1);
        run(8);
    }

    /// A kept vector in use on this thread: a fresh one, the same contents.
    #[test]
    fn gathered_inside_gathered_is_the_same() {
        let outer = super::gathered_ranges(|o| {
            let inner = super::gathered_ranges(|i| i.extend([(1, 2), (5, 9)]));
            o.extend(inner.iter().map(|&(a, b)| (a * 10, b * 10)));
            o.push((3, 4));
        });
        assert_eq!(outer, [(10, 20), (50, 90), (3, 4)]);
        assert!(super::gathered_ranges(|_| {}).capacity() == 0);
        assert_eq!(super::grown(0), 0);
        assert_eq!(super::grown(4), 1);
        assert_eq!(super::grown(5), 2);
        assert_eq!(super::grown(1000), 9);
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
