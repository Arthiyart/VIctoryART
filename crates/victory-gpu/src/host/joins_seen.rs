//! What the submitting thread waits for at the end of a refresh call, seen
//! join by join (with the refreshes' split, `VICTORY_SUBMIT_CLOCK` and
//! `VICTORY_REFRESH_SPLIT`; nothing counted otherwise).
//!
//! The split's line says how long the calling thread stood "waiting for the
//! pool's threads" in a frame's copying (5.42 ms of 12.3 in run t78-check),
//! not for what. This tells:
//! - the final joins (the calling thread done with the call's list, the
//!   pool's queue empty, waiting for the jobs its threads had begun) apart
//!   from the nested ones (the calling thread's own long copy waiting for
//!   its parts on other threads, or a texture's);
//! - at a final join's start, how many of the call's ranges were still
//!   going on other threads, how many of them long copies cut in parts and
//!   how many copies on one thread, and how many of the call's jobs were not
//!   done;
//! - the range that ended last (the one the join waited for): a long copy's
//!   parts, a range copied whole on one thread (how long it ran, its bytes),
//!   a range begun only after the join began (held in a thread's claim of a
//!   chunk), or none at all (the jobs left were late to begin, or between
//!   ranges).
//!
//! Cheap: per range two clock readings and a few stores in a slot of the
//! thread's own; per join a look at 32 slots. Every refresh call of a
//! [`super::Batch`] that spreads over the pool on the submitting thread is
//! seen (with `VICTORY_REFRESH_STEAL` too: its calling thread's stand at the
//! end counts as a final join).

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed, Ordering::Release, Ordering::Acquire};
use std::time::Instant;

fn on() -> bool {
    super::refresh_split::on()
}

const SLOTS: usize = 32;

/// One thread's range of the call being seen.
#[repr(align(128))]
struct Slot {
    /// The call's number while in one of its ranges, 0 otherwise.
    call: AtomicU64,
    begin: AtomicU64,
    /// What it copies: kind in the low 2 bits ([`KIND_WHOLE`], [`KIND_CUT`]),
    /// bytes above.
    kind: AtomicU64,
    /// Its last range: the call, begin, end, kind.
    last_call: AtomicU64,
    last_begin: AtomicU64,
    last_end: AtomicU64,
    last_kind: AtomicU64,
}

const KIND_WHOLE: u64 = 1;
const KIND_CUT: u64 = 2;

static SLOT: [Slot; SLOTS] = [const {
    Slot {
        call: AtomicU64::new(0),
        begin: AtomicU64::new(0),
        kind: AtomicU64::new(0),
        last_call: AtomicU64::new(0),
        last_begin: AtomicU64::new(0),
        last_end: AtomicU64::new(0),
        last_kind: AtomicU64::new(0),
    }
}; SLOTS];

/// The call being seen (0: none), and the last number given.
static CALL: AtomicU64 = AtomicU64::new(0);
static NUMBER: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static MINE: Cell<usize> = const { Cell::new(usize::MAX) };
    /// Whether this thread makes the call being seen.
    static CALLER: Cell<bool> = const { Cell::new(false) };
}

fn mine() -> usize {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    MINE.with(|m| {
        if m.get() == usize::MAX {
            m.set(NEXT.fetch_add(1, Relaxed) as usize % SLOTS);
        }
        m.get()
    })
}

/// ns since the first reading, never 0.
fn now() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_nanos() as u64 + 1
}

/// While it lives, the refresh call this thread makes is seen.
pub(crate) struct Seen(bool);

/// A refresh call's spreading begins on this thread.
pub(crate) fn call() -> Seen {
    if !on() || CALLER.with(Cell::get) {
        return Seen(false);
    }
    CALL.store(NUMBER.fetch_add(1, Relaxed) + 1, Release);
    CALLER.with(|c| c.set(true));
    Seen(true)
}

impl Drop for Seen {
    fn drop(&mut self) {
        if self.0 {
            CALL.store(0, Release);
            CALLER.with(|c| c.set(false));
        }
    }
}

/// `work`, its ranges seen when the call being made is ([`call`]).
pub(crate) fn wrap(work: impl Fn(usize) + Send + Sync + 'static) -> impl Fn(usize) + Send + Sync + 'static {
    let id = if on() { CALL.load(Acquire) } else { 0 };
    move |i| {
        if id == 0 {
            work(i);
            return;
        }
        let s = &SLOT[mine()];
        // (A range inside a range of this thread, a nested join's: the
        // outer one is seen.)
        if s.call.load(Relaxed) != 0 {
            work(i);
            return;
        }
        s.kind.store(0, Relaxed);
        s.begin.store(now(), Relaxed);
        s.call.store(id, Release);
        work(i);
        let end = now();
        s.last_kind.store(s.kind.load(Relaxed), Relaxed);
        s.last_begin.store(s.begin.load(Relaxed), Relaxed);
        s.last_end.store(end, Relaxed);
        s.last_call.store(id, Release);
        s.call.store(0, Release);
    }
}

/// A copy of `bytes` begins in this thread's range, cut in parts for other
/// threads (`cut`) or on this thread alone (`Shadow::take_all`).
pub(crate) fn taking(cut: bool, bytes: usize) {
    if !on() {
        return;
    }
    let s = &SLOT[mine()];
    if s.call.load(Relaxed) != 0 {
        let k = ((bytes as u64) << 2) | if cut { KIND_CUT } else { KIND_WHOLE };
        // (Several copies in one range: the cut one, else the largest.)
        let held = s.kind.load(Relaxed);
        if held & 3 != KIND_CUT && (cut || k > held) {
            s.kind.store(k, Relaxed);
        }
    }
}

/// A join's wait, begun ([`wait_begins`]).
pub(crate) struct Wait {
    at: u64,
    /// The call, 0 for a nested join.
    id: u64,
}

// Per frame: final joins, ns; at their start ranges going, of them cut,
// whole; jobs not done; the last to end by class (cut, whole, begun after,
// none): joins, ns; of the whole ones the range's own ns and bytes; nested
// joins, ns.
const F_N: usize = 0;
const F_NS: usize = 1;
const F_GOING: usize = 2;
const F_CUT: usize = 3;
const F_WHOLE: usize = 4;
const F_LEFT: usize = 5;
const L_N: usize = 6;
const L_NS: usize = 10;
const W_OWN: usize = 14;
const W_BYTES: usize = 15;
const N_N: usize = 16;
const N_NS: usize = 17;
const COUNT: usize = 18;
static COUNTS: [AtomicU64; COUNT] = [const { AtomicU64::new(0) }; COUNT];

const LAST_CUT: usize = 0;
const LAST_WHOLE: usize = 1;
const LAST_AFTER: usize = 2;
const LAST_NONE: usize = 3;

/// A join of the pool's work begins on this thread, `depth` joins deep
/// (1: the call's own), `left` of its jobs not done. Seen only on the
/// thread making a call being seen.
pub(crate) fn wait_begins(depth: u32, left: usize) -> Option<Wait> {
    if !on() || !CALLER.with(Cell::get) {
        return None;
    }
    let at = now();
    if depth >= 2 {
        return Some(Wait { at, id: 0 });
    }
    let id = CALL.load(Acquire);
    if id == 0 {
        return None;
    }
    let (mut going, mut cut, mut whole) = (0, 0, 0);
    for s in &SLOT {
        if s.call.load(Acquire) == id {
            going += 1;
            match s.kind.load(Relaxed) & 3 {
                KIND_CUT => cut += 1,
                KIND_WHOLE => whole += 1,
                _ => {}
            }
        }
    }
    let c = &COUNTS;
    c[F_GOING].fetch_add(going, Relaxed);
    c[F_CUT].fetch_add(cut, Relaxed);
    c[F_WHOLE].fetch_add(whole, Relaxed);
    c[F_LEFT].fetch_add(left as u64, Relaxed);
    Some(Wait { at, id })
}

/// The join begun as `wait` is over.
pub(crate) fn wait_ends(wait: Option<Wait>) {
    let Some(Wait { at, id }) = wait else {
        return;
    };
    let end = now();
    let ns = end.saturating_sub(at);
    let c = &COUNTS;
    if id == 0 {
        c[N_N].fetch_add(1, Relaxed);
        c[N_NS].fetch_add(ns, Relaxed);
        return;
    }
    c[F_N].fetch_add(1, Relaxed);
    c[F_NS].fetch_add(ns, Relaxed);
    // The range of the call that ended last during the wait.
    let mut last: Option<(u64, u64, u64)> = None;
    for s in &SLOT {
        if s.last_call.load(Acquire) != id {
            continue;
        }
        let e = s.last_end.load(Relaxed);
        if e >= at && last.is_none_or(|l| e > l.1) {
            last = Some((s.last_begin.load(Relaxed), e, s.last_kind.load(Relaxed)));
        }
    }
    let class = match last {
        None => LAST_NONE,
        Some((b, _, _)) if b >= at => LAST_AFTER,
        Some((_, _, k)) if k & 3 == KIND_CUT => LAST_CUT,
        Some((b, e, k)) => {
            c[W_OWN].fetch_add(e.saturating_sub(b), Relaxed);
            c[W_BYTES].fetch_add(k >> 2, Relaxed);
            LAST_WHOLE
        }
    };
    c[L_N + class].fetch_add(1, Relaxed);
    c[L_NS + class].fetch_add(ns, Relaxed);
}

fn text(c: &[f64; COUNT]) -> Option<String> {
    if c[F_N] <= 0.0 && c[N_N] <= 0.0 {
        return None;
    }
    let per = |i: usize| if c[F_N] > 0.0 { c[i] / c[F_N] } else { 0.0 };
    let ms = |i: usize| c[i] / 1e6;
    let whole = c[L_N + LAST_WHOLE];
    let (own_us, kib) = if whole > 0.0 { (c[W_OWN] / whole / 1e3, c[W_BYTES] / whole / 1024.0) } else { (0.0, 0.0) };
    Some(format!(
        "the refreshes' joins on the submitting thread per frame (VICTORY_REFRESH_SPLIT): final joins {:.1}, {:.2} ms (at a join's start {:.2} ranges \
         still going on other threads, {:.2} of them long copies cut in parts, {:.2} copies on one thread; {:.2} jobs not done); the last to end: \
         a cut copy's parts {:.1} times, {:.2} ms; a range copied on one thread {:.1} times, {:.2} ms (it ran {own_us:.0} us, {kib:.0} KiB); a range \
         begun after the join began (held in a thread's claim) {:.1} times, {:.2} ms; no range (jobs late to begin or between ranges) {:.1} times, \
         {:.2} ms; nested joins (the thread's own copy waiting for its parts on other threads) {:.1}, {:.2} ms",
        c[F_N],
        ms(F_NS),
        per(F_GOING),
        per(F_CUT),
        per(F_WHOLE),
        per(F_LEFT),
        c[L_N + LAST_CUT],
        ms(L_NS + LAST_CUT),
        whole,
        ms(L_NS + LAST_WHOLE),
        c[L_N + LAST_AFTER],
        ms(L_NS + LAST_AFTER),
        c[L_N + LAST_NONE],
        ms(L_NS + LAST_NONE),
        c[N_N],
        ms(N_NS),
    ))
}

/// The line, once a frame's figures are taken (`frames` since the last).
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let mut c = [0.0; COUNT];
    for (i, v) in c.iter_mut().enumerate() {
        *v = COUNTS[i].swap(0, Relaxed) as f64 / frames;
    }
    if let Some(text) = text(&c) {
        tracing::info!("{text}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_line_says_what_was_waited_for() {
        let mut c = [0.0; COUNT];
        assert!(text(&c).is_none());
        c[F_N] = 10.0;
        c[F_NS] = 3.0e6;
        c[F_GOING] = 20.0;
        c[F_CUT] = 5.0;
        c[F_WHOLE] = 12.0;
        c[F_LEFT] = 30.0;
        c[L_N + LAST_CUT] = 4.0;
        c[L_NS + LAST_CUT] = 2.0e6;
        c[L_N + LAST_WHOLE] = 2.0;
        c[L_NS + LAST_WHOLE] = 0.5e6;
        c[W_OWN] = 600e3;
        c[W_BYTES] = 2.0 * 512.0 * 1024.0;
        c[L_N + LAST_AFTER] = 3.0;
        c[L_NS + LAST_AFTER] = 0.4e6;
        c[L_N + LAST_NONE] = 1.0;
        c[L_NS + LAST_NONE] = 0.1e6;
        c[N_N] = 2.0;
        c[N_NS] = 0.25e6;
        let t = text(&c).unwrap();
        assert!(t.contains("final joins 10.0, 3.00 ms (at a join's start 2.00 ranges still going on other threads, 0.50 of them long copies"), "{t}");
        assert!(t.contains("a cut copy's parts 4.0 times, 2.00 ms"), "{t}");
        assert!(t.contains("a range copied on one thread 2.0 times, 0.50 ms (it ran 300 us, 512 KiB)"), "{t}");
        assert!(t.contains("held in a thread's claim) 3.0 times, 0.40 ms"), "{t}");
        assert!(t.contains("nested joins (the thread's own copy waiting for its parts on other threads) 2.0, 0.25 ms"), "{t}");
    }
}
