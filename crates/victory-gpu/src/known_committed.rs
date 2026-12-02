//! Title memory known to be committed, remembered instead of asked of the
//! kernel at every look (`VICTORY_COMMITTED_CACHE`, off by default).
//!
//! The idea of xcl-dev/xcl 3e04ddb464 (GPL-3.0-or-later, after its
//! relicensing 06f90c1986: "remember committed source regions instead of
//! asking Windows per submit"), on our own code: xcl's submits asked the
//! kernel which pages of a source were committed (`K32QueryWorkingSetEx`,
//! then `VirtualQuery`) every time, as [`crate::texture::committed`] does
//! here: one `QueryWorkingSetEx` for every 256 pages, which takes the
//! process's working-set lock (the memory manager's, the one our copies and
//! write-watch askings serialize on), and a one-byte read through the kernel
//! for each page not in the working set. It is asked by the refreshes (title
//! destinations of copies, placed buffers and textures), the draws' and the
//! ray-tracing structures' checks, value waits and the memory census, on the
//! submitting thread and the list threads.
//!
//! What is kept: page spans found all there, only inside memory whose whole
//! life passes through the runtime ([`ELIGIBLE`]: the title's reservations,
//! `title_memory_allocated`, and the views of physical pages it maps,
//! `title_memory_view`), so that nothing takes a span away unseen. Only
//! spans that are there are kept, so committing more needs nothing; whatever
//! takes pages away forgets their span, before (no reader trusts it while it
//! goes) and after (nothing a look found meanwhile stays): the title's
//! `VirtualFree` and `XMemFree*` (`title_memory_freed`, then
//! `title_memory_freed_after`), views unmapped (`title_memory_unmapping`, in
//! a change of mapping). A look that overlapped any of those (the counter of
//! forgettings moved, or a change of mapping began or ended,
//! `crate::watch::changes`) keeps nothing.
//!
//! A page the title protects (`VirtualProtect` is not the runtime's) stays
//! counted as there, as the look counts it when the page is in the working
//! set.
//!
//! `VICTORY_COMMITTED_CACHE=1`: on, with its counters; `=count`: off, the
//! looks counted and timed alone (the baseline of the same line). The line
//! (every second, beside the others): "committed looks per frame".

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// 0 off, 1 counted only, 2 on.
pub(crate) fn mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_COMMITTED_CACHE").ok().as_deref().map(str::trim) {
        Some("count") => 1,
        Some(v) if !v.is_empty() && v != "0" => 2,
        _ => 0,
    })
}

const PAGE: usize = 4096;

/// Sorted, disjoint, joined `[lo, hi)` spans.
#[derive(Default)]
struct Spans(Vec<(usize, usize)>);

impl Spans {
    const fn new() -> Self {
        Spans(Vec::new())
    }

    fn covers(&self, lo: usize, hi: usize) -> bool {
        let i = self.0.partition_point(|&(a, _)| a <= lo);
        i > 0 && self.0[i - 1].1 >= hi
    }

    fn insert(&mut self, lo: usize, hi: usize) {
        if lo >= hi {
            return;
        }
        let (mut start, mut end) = (lo, hi);
        // The first span that touches or overlaps `[lo, hi)`.
        let first = self.0.partition_point(|&(_, b)| b < start);
        let mut last = first;
        while last < self.0.len() && self.0[last].0 <= end {
            start = start.min(self.0[last].0);
            end = end.max(self.0[last].1);
            last += 1;
        }
        self.0.splice(first..last, std::iter::once((start, end)));
    }

    fn subtract(&mut self, lo: usize, hi: usize) {
        if lo >= hi || self.0.is_empty() {
            return;
        }
        let first = self.0.partition_point(|&(_, b)| b <= lo);
        let mut last = first;
        let mut kept: Vec<(usize, usize)> = Vec::new();
        while last < self.0.len() && self.0[last].0 < hi {
            let (a, b) = self.0[last];
            if a < lo {
                kept.push((a, lo));
            }
            if b > hi {
                kept.push((hi, b));
            }
            last += 1;
        }
        if first < last {
            self.0.splice(first..last, kept);
        }
    }

    /// The parts of `[lo, hi)` inside these spans.
    fn within(&self, lo: usize, hi: usize) -> Vec<(usize, usize)> {
        let first = self.0.partition_point(|&(_, b)| b <= lo);
        self.0[first..].iter().take_while(|&&(a, _)| a < hi).map(|&(a, b)| (a.max(lo), b.min(hi))).collect()
    }
}

struct State {
    /// Spans found all there ([`remember`]).
    known: Spans,
    /// Where they may be kept: memory the runtime sees go.
    eligible: Spans,
    /// The title's reservations, by start: their bytes, for a free of the
    /// whole of one (no length).
    allocations: BTreeMap<usize, usize>,
    /// Reservations whose release began, for its end
    /// (`title_memory_freed_after`), newest last; a few.
    releasing: Vec<(usize, usize)>,
    /// Moved by every forgetting: a look begun before keeps nothing.
    rev: u64,
}

/// A leaf lock: never held across a system call or another lock.
static STATE: Mutex<State> =
    Mutex::new(State { known: Spans::new(), eligible: Spans::new(), allocations: BTreeMap::new(), releasing: Vec::new(), rev: 0 });

fn state() -> std::sync::MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

fn page_span(at: usize, len: usize) -> (usize, usize) {
    (at & !(PAGE - 1), at.saturating_add(len).saturating_add(PAGE - 1) & !(PAGE - 1))
}

/// Looks answered from what is kept, looks put to the kernel and their
/// nanoseconds, spans kept, looks that kept nothing (raced a forgetting),
/// forgettings: since the last [`line`].
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// The same, since the start (`[1]` and `[2]`: for the average cost of a
/// look, which the line counts the saved time by).
static TOTAL: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Whether all of `[at, at + len)` is known to be there.
pub(crate) fn known(at: usize, len: usize) -> bool {
    let (lo, hi) = page_span(at, len);
    let hit = state().known.covers(lo, hi);
    if hit {
        COUNTS[0].fetch_add(1, Relaxed);
        TOTAL[0].fetch_add(1, Relaxed);
    }
    hit
}

/// What a look takes before it asks the kernel, for [`remember`].
#[derive(Clone, Copy)]
pub(crate) struct Before {
    rev: u64,
    changes: u64,
}

pub(crate) fn before() -> Before {
    Before { rev: state().rev, changes: crate::watch::changes() }
}

/// A look put to the kernel took `ns`.
pub(crate) fn asked(ns: u64) {
    COUNTS[1].fetch_add(1, Relaxed);
    COUNTS[2].fetch_add(ns, Relaxed);
    TOTAL[1].fetch_add(1, Relaxed);
    TOTAL[2].fetch_add(ns, Relaxed);
}

/// `[at, at + len)` was found all there by a look begun at `before`: kept,
/// where it may be, unless something was forgotten or a change of mapping
/// began or ended meanwhile.
pub(crate) fn remember(at: usize, len: usize, before: Before) {
    let changes = crate::watch::changes();
    // (Odd: a change of mapping is under way.)
    if changes != before.changes || changes % 2 == 1 {
        COUNTS[4].fetch_add(1, Relaxed);
        return;
    }
    let (lo, hi) = page_span(at, len);
    let mut s = state();
    if s.rev != before.rev {
        drop(s);
        COUNTS[4].fetch_add(1, Relaxed);
        return;
    }
    let parts = s.eligible.within(lo, hi);
    for (a, b) in parts {
        s.known.insert(a, b);
    }
    drop(s);
    COUNTS[3].fetch_add(1, Relaxed);
}

/// The title reserved `[at, at + len)` through the runtime.
pub(crate) fn allocated(at: usize, len: usize) {
    if mode() != 2 || len == 0 {
        return;
    }
    let (lo, hi) = page_span(at, len);
    let mut s = state();
    s.allocations.insert(at, len);
    s.eligible.insert(lo, hi);
}

/// The runtime mapped a view of physical pages at `[at, at + len)`.
pub(crate) fn viewed(at: usize, len: usize) {
    if mode() != 2 || len == 0 {
        return;
    }
    let (lo, hi) = page_span(at, len);
    state().eligible.insert(lo, hi);
}

/// `[at, at + len)` is about to go, or just went (with no length: the whole
/// reservation at `at`; one not known, everything kept). `gone`: it is no
/// memory of the title's any more (a release, an unmapping), and stops
/// being eligible.
pub(crate) fn forget(at: usize, len: usize, gone: bool) {
    if mode() != 2 {
        return;
    }
    let mut s = state();
    s.rev = s.rev.wrapping_add(1);
    // All of a reservation (with no length, or with all of its own): it
    // goes, and is eligible no more.
    let whole = s.allocations.get(&at).copied().filter(|&n| len == 0 || len >= n);
    // (Its end: the release began with the reservation known.)
    let ending = s.releasing.iter().rposition(|&(a, _)| a == at);
    let (len, gone) = match (len, whole, ending) {
        (_, Some(n), _) => {
            s.allocations.remove(&at);
            if s.releasing.len() >= 64 {
                s.releasing.remove(0);
            }
            s.releasing.push((at, n));
            (n.max(len), true)
        }
        (_, None, Some(i)) => {
            let (_, n) = s.releasing.remove(i);
            (n.max(len), true)
        }
        (0, None, None) => {
            s.known.0.clear();
            drop(s);
            COUNTS[5].fetch_add(1, Relaxed);
            return;
        }
        (len, None, None) => (len, gone),
    };
    let (lo, hi) = page_span(at, len);
    s.known.subtract(lo, hi);
    if gone {
        s.eligible.subtract(lo, hi);
    }
    drop(s);
    COUNTS[5].fetch_add(1, Relaxed);
}

/// The line, every second while the switch says anything.
pub(crate) fn line(frames: f64) {
    let m = mode();
    if m == 0 {
        return;
    }
    let [hits, asks, ns, kept, raced, forgot] = COUNTS.each_ref().map(|n| n.swap(0, Relaxed));
    let (all_asks, all_ns) = (TOTAL[1].load(Relaxed), TOTAL[2].load(Relaxed));
    let each_ns = if all_asks == 0 { 0.0 } else { all_ns as f64 / all_asks as f64 };
    let (spans, eligible_mb) = {
        let s = state();
        (s.known.0.len(), s.eligible.0.iter().map(|&(a, b)| b - a).sum::<usize>() >> 20)
    };
    tracing::info!(
        "committed looks per frame (VICTORY_COMMITTED_CACHE={}): {:.1} put to the kernel, {:.2} ms; {:.1} answered from those \
         kept, ~{:.2} ms saved (at {:.0} us a look); {:.1} kept, {:.1} kept nothing (raced a change), {:.1} forgettings; {} spans \
         kept in {} MB the runtime sees go",
        if m == 2 { "1" } else { "count" },
        asks as f64 / frames,
        ns as f64 / 1e6 / frames,
        hits as f64 / frames,
        hits as f64 * each_ns / 1e6 / frames,
        each_ns / 1e3,
        kept as f64 / frames,
        raced as f64 / frames,
        forgot as f64 / frames,
        spans,
        eligible_mb,
    );
}

#[cfg(test)]
mod tests {
    use super::Spans;

    /// Spans join, are cut, and say what of a range they hold.
    #[test]
    fn spans_join_cut_and_cover() {
        let mut s = Spans::new();
        s.insert(0x1000, 0x3000);
        s.insert(0x5000, 0x6000);
        s.insert(0x3000, 0x4000);
        assert_eq!(s.0, [(0x1000, 0x4000), (0x5000, 0x6000)]);
        assert!(s.covers(0x1000, 0x4000));
        assert!(!s.covers(0x1000, 0x5000));
        s.subtract(0x2000, 0x5800);
        assert_eq!(s.0, [(0x1000, 0x2000), (0x5800, 0x6000)]);
        assert_eq!(s.within(0, 0x5900), [(0x1000, 0x2000), (0x5800, 0x5900)]);
        s.insert(0, 0x10000);
        assert_eq!(s.0, [(0, 0x10000)]);
    }
}
