//! A copy's refreshes by sub-ranges (`VICTORY_REFRESH_SPANS=1`; off by
//! default).
//!
//! A submission's refreshes of one host copy were merged from the lowest
//! byte to the highest into one span, and that span was what the
//! submission's one write-watch asking asked about and what was refreshed in
//! front of the steps. Where a copy is big and its refreshes are small and
//! far apart (a heap's buffer views), the asking walked the page tables of
//! the whole span: 4.9 to 7.0 GB a frame, ~0.73 us a MB, to find some 1,400
//! written 4 KiB pages; the submitting thread waited 7 to 8 ms a frame for
//! it.
//!
//! With the switch each copy keeps a small sorted set of the sub-ranges it
//! refreshes ([`Span`]), those closer than the gap (`VICTORY_REFRESH_SPANS_GAP_KB`,
//! by default the asking's own merge gap, `crate::watch::ask_gap_bytes`, at
//! least a 64 KiB page) joined. The asking is of those sub-ranges, and so
//! are the refreshes in front of the steps, those gathered between them and
//! what the batch holds as refreshed ahead: every refresh is of bytes the
//! asking holds, so none falls back to an asking of its own.
//!
//! What stays the same: every refresh step's bytes lie in one of its copy's
//! sub-ranges (a sub-range is the union of refresh steps, widened by gaps).
//! Pages between sub-ranges that the title wrote are not asked about by this
//! submission: their kernel account stays written until an asking that
//! covers them (the next refresh of those bytes finds them), as for the
//! memory between copies today. Sub-ranges of one copy are at least a page
//! apart, so the threads that refresh them two at a time touch no page in
//! common.
//!
//! Off, a [`Span`] is the old span: lowest to highest byte, a refresh of no
//! bytes widening it too; every caller gives the same ranges as before.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::watch::PAGE;

/// The most sub-ranges one copy gives; above this the closest are joined
/// ([`coarsened`]).
pub(super) const MOST: usize = 64;

/// The gap in bytes under which a copy's sub-ranges are joined; `None`: the
/// switch is off (one span per copy, as before).
pub(super) fn gap() -> Option<usize> {
    #[cfg(test)]
    if let Some(forced) = GAP_IN_TEST.get() {
        return forced;
    }
    static GAP: OnceLock<Option<usize>> = OnceLock::new();
    *GAP.get_or_init(|| {
        if !crate::switch::on("VICTORY_REFRESH_SPANS") {
            return None;
        }
        let gap = gap_from(std::env::var("VICTORY_REFRESH_SPANS_GAP_KB").ok().as_deref(), crate::watch::ask_gap_bytes());
        tracing::info!(kib = gap >> 10, "a copy's refreshes by sub-ranges (VICTORY_REFRESH_SPANS, VICTORY_REFRESH_SPANS_GAP_KB)");
        Some(gap)
    })
}

/// `VICTORY_REFRESH_SPANS_GAP_KB`'s value in bytes, `default` when unset or
/// not a number; at least a page either way.
fn gap_from(value: Option<&str>, default: usize) -> usize {
    value.and_then(|v| v.trim().parse::<usize>().ok()).map_or(default, |kib| kib.min(1 << 30) << 10).max(PAGE)
}

#[cfg(test)]
thread_local! {
    /// [`gap`], for this thread's tests.
    pub(super) static GAP_IN_TEST: std::cell::Cell<Option<Option<usize>>> = const { std::cell::Cell::new(None) };
}

/// One copy's refreshed bytes: the span from the lowest to the highest
/// (`lo`, `hi`; `usize::MAX, 0`: none), and with sub-ranges on and two or
/// more of them, the sub-ranges in order, each further than the gap from
/// the next.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Span {
    pub(super) lo: usize,
    pub(super) hi: usize,
    more: Vec<(usize, usize)>,
}

impl Default for Span {
    fn default() -> Span {
        Span::NONE
    }
}

impl Span {
    pub(super) const NONE: Span = Span { lo: usize::MAX, hi: 0, more: Vec::new() };

    /// `[from, to)` alone.
    pub(super) fn of(from: usize, to: usize) -> Span {
        Span { lo: from, hi: to, more: Vec::new() }
    }

    /// `[from, to)` added. Off (`gap` `None`): the span widened, by a range
    /// of no bytes too. On: a range of no bytes reads nothing and adds
    /// nothing.
    pub(super) fn widen(&mut self, from: usize, to: usize, gap: Option<usize>) {
        let Some(gap) = gap else {
            (self.lo, self.hi) = (self.lo.min(from), self.hi.max(to));
            return;
        };
        if from >= to {
            return;
        }
        if self.lo >= self.hi {
            *self = Span::of(from, to);
            return;
        }
        if self.more.is_empty() {
            if from <= self.hi.saturating_add(gap) && self.lo <= to.saturating_add(gap) {
                (self.lo, self.hi) = (self.lo.min(from), self.hi.max(to));
                return;
            }
            self.more.push((self.lo, self.hi));
        }
        insert(&mut self.more, from, to, gap);
        (self.lo, self.hi) = (self.lo.min(from), self.hi.max(to));
        if self.more.len() == 1 {
            self.more.clear();
        }
    }

    /// Everything of `other` added.
    pub(super) fn join(&mut self, other: &Span, gap: Option<usize>) {
        match gap {
            None => {
                if other.lo <= other.hi {
                    self.widen(other.lo, other.hi, None);
                }
            }
            Some(_) => {
                for (from, to) in other.ranges() {
                    self.widen(from, to, gap);
                }
            }
        }
    }

    /// Whether it holds any byte.
    pub(super) fn has_bytes(&self) -> bool {
        self.lo < self.hi
    }

    /// Its ranges in order: the span alone, or the sub-ranges.
    pub(super) fn ranges(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.more.is_empty().then_some((self.lo, self.hi)).into_iter().chain(self.more.iter().copied())
    }

    /// The sub-ranges when there are two or more (empty: the span alone).
    #[cfg(test)]
    pub(super) fn parts(&self) -> &[(usize, usize)] {
        &self.more
    }

    /// The ranges given out for it, in order, if it holds any byte: its
    /// ranges, at most [`MOST`] ([`coarsened`]).
    pub(super) fn each(&self, mut f: impl FnMut(usize, usize)) {
        if !self.has_bytes() {
            return;
        }
        if self.more.len() <= MOST {
            self.ranges().for_each(|(a, b)| f(a, b));
        } else {
            coarsened(&self.more, MOST).into_iter().for_each(|(a, b)| f(a, b));
        }
    }

    /// The ranges given out for it ([`Span::each`]).
    pub(super) fn given(&self) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        self.each(|a, b| out.push((a, b)));
        out
    }
}

/// `[from, to)` into `subs` (in order, each further than `gap` from the
/// next), joined with those it comes within `gap` of.
pub(super) fn insert(subs: &mut Vec<(usize, usize)>, from: usize, to: usize, gap: usize) {
    if from >= to {
        return;
    }
    let i = subs.partition_point(|r| r.1.saturating_add(gap) < from);
    let (mut lo, mut hi) = (from, to);
    let mut j = i;
    while j < subs.len() && subs[j].0 <= hi.saturating_add(gap) {
        (lo, hi) = (lo.min(subs[j].0), hi.max(subs[j].1));
        j += 1;
    }
    subs.splice(i..j, std::iter::once((lo, hi)));
}

/// `subs` (in order, apart) with the closest joined until at most `most`
/// are left: every gap up to the one that leaves `most` goes. The same for
/// the same ranges, whatever order they were added in.
pub(super) fn coarsened(subs: &[(usize, usize)], most: usize) -> Vec<(usize, usize)> {
    if subs.len() <= most.max(1) {
        return subs.to_vec();
    }
    let mut gaps: Vec<usize> = subs.windows(2).map(|w| w[1].0 - w[0].1).collect();
    gaps.sort_unstable();
    // Joining every gap up to this one joins at least `len - most` pairs.
    let bound = gaps[subs.len() - most.max(1) - 1];
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(most);
    for &(a, b) in subs {
        match out.last_mut() {
            Some(last) if a - last.1 <= bound => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// Whether one range of the copy's `parts` (in order, apart; empty: `span`
/// alone) holds `[from, to)`.
pub(super) fn covers(span: (usize, usize), parts: &[(usize, usize)], from: usize, to: usize) -> bool {
    if !(span.0 <= from && to <= span.1) {
        return false;
    }
    if parts.is_empty() {
        return true;
    }
    let at = parts.partition_point(|r| r.1 < to);
    parts.get(at).is_some_and(|r| r.0 <= from && to <= r.1)
}

/// What [`gap`] does to a submission's asking, since the last clock line:
/// askings planned by sub-ranges, the bytes of the copies' spans (what was
/// asked before), the bytes of their sub-ranges (what is asked now), the
/// sub-ranges, the copies cut in two or more, and nanoseconds spent making
/// the ranges.
static ASKED: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Counts one submission's asking by `spans` (every copy's).
pub(super) fn asked<'a>(spans: impl Iterator<Item = &'a Span>, ns: u64) {
    let (mut whole, mut parts, mut n, mut cut) = (0u64, 0u64, 0u64, 0u64);
    for span in spans {
        if !span.has_bytes() {
            continue;
        }
        whole += (span.hi - span.lo) as u64;
        let given = span.given();
        parts += given.iter().map(|r| (r.1 - r.0) as u64).sum::<u64>();
        n += given.len() as u64;
        cut += u64::from(given.len() > 1);
    }
    for (i, v) in [1, whole, parts, n, cut, ns].into_iter().enumerate() {
        ASKED[i].fetch_add(v, Ordering::Relaxed);
    }
}

/// The counters' line, per frame over `frames` (they start again); none
/// when the switch is off or nothing was counted.
pub(super) fn line(frames: f64) {
    let c = ASKED.each_ref().map(|a| a.swap(0, Ordering::Relaxed));
    if gap().is_none() || c[0] == 0 || frames <= 0.0 {
        return;
    }
    let mb = |b: u64| b as f64 / (1 << 20) as f64 / frames;
    tracing::info!(
        "a copy's refreshes by sub-ranges per frame (VICTORY_REFRESH_SPANS): {:.1} askings planned, the copies' spans {:.0} MB, \
         their sub-ranges {:.0} MB ({:.1}%), {:.0} sub-ranges, {:.0} copies cut, {:.3} ms making them",
        c[0] as f64 / frames,
        mb(c[1]),
        mb(c[2]),
        if c[1] == 0 { 100.0 } else { 100.0 * c[2] as f64 / c[1] as f64 },
        c[3] as f64 / frames,
        c[4] as f64 / frames,
        c[5] as f64 / 1e6 / frames,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: Option<usize> = Some(PAGE);

    #[test]
    fn off_it_is_the_old_span() {
        let mut s = Span::NONE;
        s.widen(100, 200, None);
        s.widen(10 << 20, (10 << 20) + 5, None);
        // A refresh of no bytes widens it too.
        s.widen(50, 50, None);
        assert_eq!(s.given(), [(50, (10 << 20) + 5)]);
        let mut t = Span::NONE;
        t.join(&Span::NONE, None);
        assert!(!t.has_bytes());
        t.join(&s, None);
        assert_eq!(t, s);
    }

    #[test]
    fn on_far_ranges_stay_apart_and_near_ones_join() {
        let mut s = Span::NONE;
        s.widen(0, 10, G);
        s.widen(5 * PAGE, 5 * PAGE + 10, G);
        s.widen(5 * PAGE + 20, 5 * PAGE + 30, G);
        s.widen(70, 70, G);
        assert_eq!(s.given(), [(0, 10), (5 * PAGE, 5 * PAGE + 30)]);
        assert_eq!((s.lo, s.hi), (0, 5 * PAGE + 30));
        // One between joins all three.
        s.widen(2 * PAGE, 4 * PAGE, G);
        assert_eq!(s.given(), [(0, 10), (2 * PAGE, 5 * PAGE + 30)]);
        s.widen(PAGE, PAGE + 1, G);
        assert_eq!(s.given(), [(0, 5 * PAGE + 30)]);
        assert!(s.parts().is_empty());
    }

    /// The same ranges in any order give the same sub-ranges, and every
    /// range added lies in one of them.
    #[test]
    fn the_order_does_not_matter_and_every_range_is_held() {
        let mut seed = 0x2545_f491_u64;
        let mut next = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        for _ in 0..2000 {
            let ranges: Vec<(usize, usize)> = (0..1 + next(200))
                .map(|_| {
                    let from = next(400) * (PAGE / 4);
                    (from, from + next(3 * PAGE))
                })
                .collect();
            let mut a = Span::NONE;
            for &(f, t) in &ranges {
                a.widen(f, t, G);
            }
            let mut b = Span::NONE;
            for &(f, t) in ranges.iter().rev() {
                b.widen(f, t, G);
            }
            assert_eq!(a.given(), b.given());
            let given = a.given();
            assert!(given.len() <= MOST);
            assert!(given.windows(2).all(|w| w[0].1 + PAGE < w[1].0));
            for &(f, t) in ranges.iter().filter(|r| r.0 < r.1) {
                assert!(given.iter().any(|g| g.0 <= f && t <= g.1), "{f}..{t} in {given:?}");
                assert!(covers((a.lo, a.hi), a.parts(), f, t));
            }
            // Joined from halves, the same.
            let (h1, h2) = ranges.split_at(ranges.len() / 2);
            let (mut x, mut y) = (Span::NONE, Span::NONE);
            h1.iter().for_each(|&(f, t)| x.widen(f, t, G));
            h2.iter().for_each(|&(f, t)| y.widen(f, t, G));
            x.join(&y, G);
            assert_eq!(x.given(), given);
        }
    }

    #[test]
    fn too_many_are_coarsened_to_the_most() {
        let subs: Vec<(usize, usize)> = (0..200).map(|i| (i * 3 * PAGE + (i % 7) * PAGE, i * 3 * PAGE + (i % 7) * PAGE + 10)).collect();
        let out = coarsened(&subs, MOST);
        assert!(out.len() <= MOST && !out.is_empty());
        for s in &subs {
            assert!(out.iter().any(|o| o.0 <= s.0 && s.1 <= o.1));
        }
    }

    #[test]
    fn covers_looks_in_one_part() {
        let parts = [(0, 10), (100, 200)];
        assert!(covers((0, 200), &parts, 120, 200));
        assert!(!covers((0, 200), &parts, 5, 120));
        assert!(!covers((0, 200), &parts, 20, 30));
        assert!(covers((0, 200), &[], 20, 30));
        assert!(!covers((0, 200), &[], 20, 300));
    }

    #[test]
    fn the_gap_knob_reads_kib() {
        assert_eq!(gap_from(None, 512 << 10), 512 << 10);
        assert_eq!(gap_from(Some("256"), 512 << 10), 256 << 10);
        assert_eq!(gap_from(Some("1"), 512 << 10), PAGE);
        assert_eq!(gap_from(Some("x"), 8 << 20), 8 << 20);
    }
}
