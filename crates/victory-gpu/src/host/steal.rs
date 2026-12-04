//! The refreshes' tail taken by whichever thread of the call is free
//! (`VICTORY_REFRESH_STEAL=1`; off by default).
//!
//! Why (run t78-check, walking, `VICTORY_REFRESH_SPLIT`): of the 12.3 ms a
//! frame the submitting thread spends copying "refreshes ahead", it stood
//! 5.42 ms waiting for the wide pool's threads at the ends of the ~17 calls
//! (~320 us a call), while the pool was half used (2.4 threads busy). The
//! copies of 1 MiB and more (7.5 a frame, 29 MB) ran their 256 KiB parts on
//! 1.3 threads in the mean (8.1 ms of wall for 10.4 ms of the threads' own).
//! How a call runs without the switch (`crate::shadow::wide_each`): seven
//! jobs, each claims a chunk of up to 16 ranges at a time and runs it to its
//! end; a long copy met in a range is cut in parts that are queued as seven
//! more jobs at the back of the pool's one queue. So:
//! - the pool's threads look at that queue only once the call's list is out,
//!   and the calling thread only when it is in its final join; once the
//!   seven part jobs are taken from the queue (the copy's own thread takes
//!   the first one, which claims parts until none is left), nobody else can
//!   join that copy: the calling thread, its queue empty, sleeps until the
//!   copy's own thread has copied the rest alone;
//! - a range claimed in a chunk is that thread's even if it has not begun
//!   it: the calling thread waits for it to be begun and done;
//! - a range below 1 MiB is never cut: up to ~450 us on one thread.
//!
//! With the switch the line's refresh calls (`Batch::refresh_spans`,
//! `Batch::refresh_ahead`) go through [`each`]:
//! - The ranges are claimed in the same order and the same chunks as before,
//!   but a chunk is held as a claim others can take from: its owner takes
//!   its ranges from the front, a thread out of work from the back (one
//!   compare-and-swap on a packed pair, no lock).
//! - A copy of [`long`] bytes or more (two parts; `VICTORY_REFRESH_STEAL_KB`
//!   a part, whole 64 KiB pages, 128 unless set) met in a range is cut in
//!   parts on the call's own board ([`cut`]). Its thread, which holds the
//!   copy's lock, copies them in order itself, as one range; a thread of the
//!   call with nothing else to do takes the next ones. No job is queued and
//!   no thread woken for them, unless fewer threads than the pool's are in
//!   the call (then one helper is woken for each missing thread, as the
//!   parts' jobs were before). With its own parts all claimed, the copy's
//!   thread copies parts of the call's other copies until its own last
//!   ones (a part long) are done, then publishes its marks as before.
//! - A thread of the call steals only once the list is out (the tail): until
//!   then each copies its own ranges whole, in order, as before. The pool's
//!   threads leave the call when nothing is left to take (they do not spin);
//!   the calling thread does not leave before the call's last range is done,
//!   and meanwhile it takes whatever comes up (claims, parts of copies that
//!   are cut later), so its final wait is for at most a part or a range of
//!   less than two parts that another thread is in.
//!
//! How this differs from what was set aside:
//! - `VICTORY_REFRESH_BALANCE` (lost, t51/t47): reordered every call
//!   heaviest first from a table of last times, made every thread take
//!   parts of the board before each new claim (all copies cut across threads
//!   from the start of the call, cache-cold, beside the others' copies),
//!   kept every pool thread of a heavy call in it spinning until its last
//!   range was done, and the copy's thread waited idle for its last parts.
//!   Here the order and the chunks are as without the switch, parts move to
//!   other threads only in the tail, claims not yet begun can be taken,
//!   the pool's threads do not spin, the copy's thread works while its last
//!   parts finish, and the calling thread takes work at its join.
//! - `VICTORY_TAKE_PARTS_SMALL` (lost): cut from 256 KiB, but as jobs at the
//!   back of the pool's queue with a wake each, taken only through the
//!   queue as now.
//! - `VICTORY_WIDE_HOT` (lost): the pool kept awake and claims shrunk; no
//!   stealing, parts still through the queue. `VICTORY_COPY_SPREAD` (lost):
//!   every run planned first and spread in one dispatch, the copy's lock let
//!   go. `VICTORY_WIDE_LINE`/`VICTORY_WIDE_THREADS` (lost): the queue's order
//!   and the pool's size. `VICTORY_SIFT_WIDE` (lost): where the stamps are
//!   looked at.
//!
//! Exact: the same refreshes run, each once, each from its claim to its end
//! on one thread under the copy's lock as before; only which thread runs a
//! range claimed but not begun, and which threads copy a long copy's parts
//! (whole pages, apart from each other, as `Shadow::take_all` cuts them
//! now), change. A copy's marks are published only after every part is in
//! (its thread waits for `done == n`). A thread holding a copy's lock only
//! ever takes parts (leaves: no lock, no claim), never a range.
//!
//! Counted (once a frame with the submit clock's lines, [`line`]).

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

/// Whether the switch is on (read once).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_REFRESH_STEAL");
        if on {
            tracing::info!(
                part_kb = part() >> 10,
                "VICTORY_REFRESH_STEAL=1: the refreshes' claims and long copies' parts taken by whichever thread of the call is free, \
                 the submitting thread working until the call's end"
            );
        }
        on
    })
}

const PAGE: usize = crate::watch::PAGE;

/// `VICTORY_REFRESH_STEAL_KB`: a part, whole 64 KiB pages, 64 to 1024 KiB;
/// 128 unless set.
fn parse_part(value: Option<&str>) -> usize {
    let kb = value.and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(128).clamp(64, 1024);
    (kb << 10) / PAGE * PAGE
}

/// A part of a cut copy, bytes ([`parse_part`]).
pub(crate) fn part() -> usize {
    static PART: OnceLock<usize> = OnceLock::new();
    *PART.get_or_init(|| parse_part(std::env::var("VICTORY_REFRESH_STEAL_KB").ok().as_deref()))
}

/// From this many bytes a copy met in a range of [`each`] is cut: two parts.
pub(crate) fn long() -> usize {
    2 * part()
}

/// A cut copy's parts: `work(i)` for every `i < n`, claimed from `next`,
/// counted done in `done`.
struct Parts {
    n: usize,
    next: AtomicUsize,
    done: AtomicUsize,
    /// Lives as long as [`cut`]'s call, which waits for every claimed part.
    work: &'static (dyn Fn(usize) + Sync),
}

impl Parts {
    /// Claims and runs parts until none is left; how many it ran.
    fn run(&self) -> usize {
        let mut ran = 0;
        loop {
            let i = self.next.fetch_add(1, Ordering::AcqRel);
            if i >= self.n {
                break;
            }
            // (Below `n`: the owner waits for this one, `work` lives.)
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (self.work)(i))).is_err() {
                // The owner would wait for it for ever.
                std::process::abort();
            }
            ran += 1;
            self.done.fetch_add(1, Ordering::Release);
        }
        ran
    }

    fn open(&self) -> bool {
        self.next.load(Ordering::Acquire) < self.n
    }
}

/// A job's claim: the ranges `[lo, hi)` it holds and has not begun, packed.
#[repr(align(64))]
struct Held(AtomicU64);

fn pack(lo: usize, hi: usize) -> u64 {
    ((lo as u64) << 32) | hi as u64
}

fn unpack(v: u64) -> (usize, usize) {
    ((v >> 32) as usize, (v & 0xFFFF_FFFF) as usize)
}

/// One call of [`each`].
struct Call {
    n: usize,
    chunk: usize,
    /// The next range nobody claimed.
    next: AtomicUsize,
    /// Each job's claim.
    held: Box<[Held]>,
    /// Ranges being run, and claims being made.
    running: AtomicUsize,
    /// The call's cut copies whose parts are there to take.
    sets: Mutex<Vec<Arc<Parts>>>,
    open: AtomicUsize,
    caller: std::thread::ThreadId,
    work: Box<dyn Fn(usize) + Send + Sync>,
}

thread_local! {
    /// The call whose job this thread runs (null: none).
    static CURRENT: Cell<*const Call> = const { Cell::new(std::ptr::null()) };
    /// Whether this thread is in one of the call's ranges.
    static IN_RANGE: Cell<bool> = const { Cell::new(false) };
}

/// Whether a long copy met here goes on the call's board ([`cut`]): this
/// thread is in a range of [`each`].
pub(crate) fn inside() -> bool {
    IN_RANGE.with(Cell::get) && !CURRENT.with(Cell::get).is_null()
}

impl Call {
    fn run(&self, i: usize) {
        IN_RANGE.with(|r| r.set(true));
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (self.work)(i))).is_err() {
            // The calling thread would wait for it for ever.
            std::process::abort();
        }
        IN_RANGE.with(|r| r.set(false));
    }

    /// The next range of this job's own claim, from its front.
    fn pop(&self, me: usize) -> Option<usize> {
        let held = &self.held[me].0;
        let mut v = held.load(Ordering::SeqCst);
        loop {
            let (lo, hi) = unpack(v);
            if lo >= hi {
                return None;
            }
            match held.compare_exchange_weak(v, pack(lo + 1, hi), Ordering::SeqCst, Ordering::SeqCst) {
                Ok(_) => return Some(lo),
                Err(now) => v = now,
            }
        }
    }

    /// The last range of job `k`'s claim, from its back.
    fn steal_from(&self, k: usize) -> Option<usize> {
        let held = &self.held[k].0;
        let mut v = held.load(Ordering::SeqCst);
        loop {
            let (lo, hi) = unpack(v);
            if lo >= hi {
                return None;
            }
            match held.compare_exchange_weak(v, pack(lo, hi - 1), Ordering::SeqCst, Ordering::SeqCst) {
                Ok(_) => return Some(hi - 1),
                Err(now) => v = now,
            }
        }
    }

    /// A new chunk for job `me` (its claim is empty): its first range, the
    /// rest held.
    fn claim(&self, me: usize) -> Option<usize> {
        let s = self.next.fetch_add(self.chunk, Ordering::SeqCst);
        if s >= self.n {
            return None;
        }
        let e = (s + self.chunk).min(self.n);
        if s + 1 < e {
            self.held[me].0.store(pack(s + 1, e), Ordering::SeqCst);
        }
        Some(s)
    }

    /// A range another job claimed and has not begun.
    fn steal(&self, me: usize) -> Option<usize> {
        let jobs = self.held.len();
        (1..jobs).find_map(|d| self.steal_from((me + d) % jobs))
    }

    /// The parts of a cut copy of the call other than `not`, while there are
    /// any; whether one was open.
    fn help(&self, not: Option<&Arc<Parts>>, by_caller: bool) -> bool {
        if self.open.load(Ordering::Acquire) == 0 {
            return false;
        }
        let set = {
            let sets = self.sets.lock().unwrap_or_else(|e| e.into_inner());
            sets.iter().find(|p| p.open() && not.is_none_or(|not| !Arc::ptr_eq(p, not))).cloned()
        };
        let Some(set) = set else {
            return false;
        };
        let ran = set.run();
        if ran != 0 {
            COUNTS[C_BY_OTHERS].fetch_add(ran as u64, Ordering::Relaxed);
            if by_caller {
                COUNTS[C_BY_CALLER].fetch_add(ran as u64, Ordering::Relaxed);
            }
        }
        true
    }

    /// Every range done: none left to claim, none held, none being run.
    fn done(&self) -> bool {
        // (Claims and holds first, the count of ranges being run last: a
        // thread counts itself running before it takes from a claim.)
        self.next.load(Ordering::SeqCst) >= self.n
            && self.open.load(Ordering::SeqCst) == 0
            && self.held.iter().all(|h| {
                let (lo, hi) = unpack(h.0.load(Ordering::SeqCst));
                lo >= hi
            })
            && self.running.load(Ordering::SeqCst) == 0
    }

    /// One job of the call.
    fn job(call: &Arc<Call>, me: usize) {
        // A job taken from the queue by a join inside one of this thread's
        // ranges: left to the others (this thread may hold a copy's lock).
        if IN_RANGE.with(Cell::get) {
            return;
        }
        let was = CURRENT.with(|c| c.replace(Arc::as_ptr(call)));
        let caller = std::thread::current().id() == call.caller;
        // Its own ranges, in order, as before.
        loop {
            call.running.fetch_add(1, Ordering::SeqCst);
            let Some(i) = call.pop(me).or_else(|| call.claim(me)) else {
                call.running.fetch_sub(1, Ordering::SeqCst);
                break;
            };
            call.run(i);
            call.running.fetch_sub(1, Ordering::SeqCst);
        }
        // The tail: what others claimed and have not begun, parts of long
        // copies; the calling thread until the last range is done.
        let mut idle: Option<(Instant, Option<super::joins_seen::Wait>)> = None;
        let mut turns = 0u32;
        let mut stood = 0u64;
        loop {
            call.running.fetch_add(1, Ordering::SeqCst);
            if let Some(i) = call.steal(me) {
                COUNTS[C_STOLEN].fetch_add(1, Ordering::Relaxed);
                if let Some((at, seen)) = idle.take() {
                    stood += at.elapsed().as_nanos() as u64;
                    super::joins_seen::wait_ends(seen);
                }
                call.run(i);
                call.running.fetch_sub(1, Ordering::SeqCst);
                continue;
            }
            call.running.fetch_sub(1, Ordering::SeqCst);
            if call.help(None, caller) {
                if let Some((at, seen)) = idle.take() {
                    stood += at.elapsed().as_nanos() as u64;
                    super::joins_seen::wait_ends(seen);
                }
                continue;
            }
            if !caller || call.done() {
                break;
            }
            if idle.is_none() {
                idle = Some((Instant::now(), super::joins_seen::wait_begins(1, call.running.load(Ordering::Relaxed))));
                turns = 0;
            }
            turns += 1;
            if turns < 2048 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
        if let Some((at, seen)) = idle.take() {
            stood += at.elapsed().as_nanos() as u64;
            super::joins_seen::wait_ends(seen);
        }
        if caller && stood != 0 {
            COUNTS[C_STOOD].fetch_add(stood, Ordering::Relaxed);
            // (The refreshes' split: what of the copying phase the calling
            // thread stood waiting for the pool's threads.)
            crate::shadow::add_waited_here(stood);
        }
        CURRENT.with(|c| c.set(was));
    }
}

/// `work(i)` for every `i < n`, on the wide pool's threads and this one, in
/// claims as `crate::shadow::wide_each` makes them, the tail taken by
/// whoever is free ([`self`]); returns when all are done.
pub(crate) fn each(n: usize, work: impl Fn(usize) + Send + Sync + 'static) {
    if n < 2 || n >= u32::MAX as usize || crate::widehot::on() {
        crate::shadow::wide_each(n, work);
        return;
    }
    let jobs = (crate::shadow::wide_threads() + 1).min(n);
    let call = Arc::new(Call {
        n,
        chunk: (n / (jobs * 8)).clamp(1, 16),
        next: AtomicUsize::new(0),
        held: (0..jobs).map(|_| Held(AtomicU64::new(0))).collect(),
        running: AtomicUsize::new(0),
        sets: Mutex::new(Vec::new()),
        open: AtomicUsize::new(0),
        caller: std::thread::current().id(),
        work: Box::new(work),
    });
    COUNTS[C_CALLS].fetch_add(1, Ordering::Relaxed);
    let all: Vec<Box<dyn FnOnce() + Send>> = (0..jobs)
        .map(|me| {
            let call = call.clone();
            Box::new(move || Call::job(&call, me)) as Box<dyn FnOnce() + Send>
        })
        .collect();
    crate::shadow::wide_run(all);
}

/// `work(i)` for every `i < n`, the parts of one long copy met in a range of
/// [`each`] ([`inside`]): on this thread, in order, and on the threads of the
/// call that have nothing else; returns when every part is done (their
/// writes seen here). Outside a call: all on this thread.
pub(crate) fn cut(n: usize, work: &(dyn Fn(usize) + Sync)) {
    if n == 0 {
        return;
    }
    let current = CURRENT.with(Cell::get);
    if current.is_null() {
        (0..n).for_each(work);
        return;
    }
    // SAFETY: the job that set `current` holds the call (an `Arc`) until it
    // returns, after this range.
    let call = unsafe { &*current };
    // SAFETY: this returns only once every part claimed below `n` is done
    // (`done == n`), and a part is run only when claimed below `n`; a part
    // that panics aborts. Nothing calls `work` after this returns.
    let work = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), &'static (dyn Fn(usize) + Sync)>(work) };
    let set = Arc::new(Parts { n, next: AtomicUsize::new(0), done: AtomicUsize::new(0), work });
    {
        let mut sets = call.sets.lock().unwrap_or_else(|e| e.into_inner());
        sets.push(set.clone());
        call.open.fetch_add(1, Ordering::SeqCst);
    }
    // Threads of the pool given no job of the call (a call of fewer ranges
    // than threads): one helper woken for each (as the parts' jobs were),
    // for this copy's parts only. The call's own jobs come to its parts once
    // their claims are out.
    let missing = (crate::shadow::wide_threads() + 1).saturating_sub(call.held.len());
    let want = missing.min(n - 1);
    if want != 0 {
        let helpers: Vec<Box<dyn FnOnce() + Send>> = (0..want)
            .map(|_| {
                let set = set.clone();
                Box::new(move || {
                    let ran = set.run();
                    if ran != 0 {
                        COUNTS[C_BY_OTHERS].fetch_add(ran as u64, Ordering::Relaxed);
                        COUNTS[C_BY_HELPERS].fetch_add(ran as u64, Ordering::Relaxed);
                    }
                }) as Box<dyn FnOnce() + Send>
            })
            .collect();
        COUNTS[C_POSTED].fetch_add(want as u64, Ordering::Relaxed);
        crate::shadow::wide_post(helpers);
    }
    set.run();
    {
        let mut sets = call.sets.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(at) = sets.iter().position(|p| Arc::ptr_eq(p, &set)) {
            sets.swap_remove(at);
            call.open.fetch_sub(1, Ordering::SeqCst);
        }
    }
    // Its last parts on other threads (a part long): meanwhile the parts
    // of the call's other cut copies (leaves: no lock, no claim).
    let by_caller = std::thread::current().id() == call.caller;
    let mut turns = 0u32;
    let mut seen = None;
    while set.done.load(Ordering::Acquire) < n {
        if call.help(Some(&set), by_caller) {
            turns = 0;
            continue;
        }
        if turns == 0 && seen.is_none() {
            // (A nested join, for the joins' line.)
            seen = super::joins_seen::wait_begins(2, 0);
        }
        turns += 1;
        if turns < 2048 {
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
    }
    super::joins_seen::wait_ends(seen);
    COUNTS[C_CUT].fetch_add(1, Ordering::Relaxed);
    COUNTS[C_PARTS].fetch_add(n as u64, Ordering::Relaxed);
}

// Per frame, for the line.
const C_CALLS: usize = 0;
const C_STOLEN: usize = 1;
const C_CUT: usize = 2;
const C_PARTS: usize = 3;
/// Parts run by another thread than the copy's (of them by the calling
/// thread, by helpers woken).
const C_BY_OTHERS: usize = 4;
const C_BY_CALLER: usize = 5;
const C_BY_HELPERS: usize = 6;
const C_POSTED: usize = 7;
/// ns the calling thread stood at the calls' ends, nothing left to take.
const C_STOOD: usize = 8;
const C_COUNT: usize = 9;
static COUNTS: [AtomicU64; C_COUNT] = [const { AtomicU64::new(0) }; C_COUNT];

fn text(c: &[f64; C_COUNT]) -> Option<String> {
    if c[C_CALLS] <= 0.0 {
        return None;
    }
    let share = |i: usize| if c[C_PARTS] > 0.0 { 100.0 * c[i] / c[C_PARTS] } else { 0.0 };
    Some(format!(
        "the refreshes' tail per frame (VICTORY_REFRESH_STEAL, parts of {} KiB): {:.1} calls; {:.1} ranges taken from another thread's claim; \
         {:.1} copies cut in {:.0} parts, {:.0}% of them run by other threads than the copy's ({:.0}% by the submitting thread, {:.0}% by the \
         {:.1} helpers woken); the submitting thread stood {:.2} ms at the calls' ends with nothing left to take",
        part() >> 10,
        c[C_CALLS],
        c[C_STOLEN],
        c[C_CUT],
        c[C_PARTS],
        share(C_BY_OTHERS),
        share(C_BY_CALLER),
        share(C_BY_HELPERS),
        c[C_POSTED],
        c[C_STOOD] / 1e6,
    ))
}

/// The line, once a frame's figures are taken (`frames` since the last).
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let mut c = [0.0; C_COUNT];
    for (i, v) in c.iter_mut().enumerate() {
        *v = COUNTS[i].swap(0, Ordering::Relaxed) as f64 / frames;
    }
    if let Some(text) = text(&c) {
        tracing::info!("{text}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    #[test]
    fn claims_pack_and_unpack() {
        assert_eq!(unpack(pack(3, 17)), (3, 17));
        assert_eq!(unpack(pack(0, 0)), (0, 0));
        assert_eq!(unpack(pack(4_000_000, 4_000_001)), (4_000_000, 4_000_001));
    }

    #[test]
    fn parts_are_whole_pages() {
        assert_eq!(parse_part(None), 128 << 10);
        assert_eq!(parse_part(Some("200")), 192 << 10);
        assert_eq!(parse_part(Some("1")), 64 << 10);
        assert_eq!(parse_part(Some("x")), 128 << 10);
        assert_eq!(parse_part(Some("4096")), 1024 << 10);
    }

    /// Every range runs once, whatever its length; the slow ones claimed in
    /// chunks are taken by others.
    #[test]
    fn every_range_runs_once() {
        for n in [2usize, 3, 7, 50, 500, 3000] {
            let seen: Arc<Vec<AtomicUsize>> = Arc::new((0..n).map(|_| AtomicUsize::new(0)).collect());
            let s = seen.clone();
            each(n, move |i| {
                if i % 97 == 5 {
                    std::thread::sleep(std::time::Duration::from_micros(300));
                }
                s[i].fetch_add(1, Ordering::Relaxed);
            });
            assert!(seen.iter().all(|c| c.load(Ordering::Relaxed) == 1), "n {n}");
            assert!(!inside());
        }
    }

    /// Long copies cut inside a call: every part once, all in when `cut`
    /// returns, the board empty afterwards; and a part's work sees the
    /// range's thread inside.
    #[test]
    fn a_cut_copy_is_done_whole() {
        let parts = 48;
        let ranges = 40;
        let done: Arc<Vec<AtomicUsize>> = Arc::new((0..ranges * parts).map(|_| AtomicUsize::new(0)).collect());
        let inside_all = Arc::new(AtomicBool::new(true));
        let (d, ia) = (done.clone(), inside_all.clone());
        each(ranges, move |r| {
            if !inside() {
                ia.store(false, Ordering::Relaxed);
            }
            if r % 3 == 0 {
                let d = &d;
                cut(parts, &|p| {
                    std::hint::black_box((0..2000).sum::<u64>());
                    d[r * parts + p].fetch_add(1, Ordering::Relaxed);
                });
                for p in 0..parts {
                    assert_eq!(d[r * parts + p].load(Ordering::Acquire), 1);
                }
            } else {
                for p in 0..parts {
                    d[r * parts + p].fetch_add(1, Ordering::Relaxed);
                }
            }
        });
        assert!(inside_all.load(Ordering::Relaxed));
        assert!(done.iter().all(|c| c.load(Ordering::Relaxed) == 1));
        assert!(!inside());
    }

    /// A call of two ranges, one a long copy: its parts are run by other
    /// threads too (helpers woken, the call having fewer threads than the
    /// pool), and it is whole when `cut` returns.
    #[test]
    fn a_lone_long_copy_is_shared() {
        let parts = 64;
        let done: Arc<Vec<AtomicUsize>> = Arc::new((0..parts).map(|_| AtomicUsize::new(0)).collect());
        let threads: Arc<Mutex<std::collections::HashSet<std::thread::ThreadId>>> = Arc::default();
        let (d, t) = (done.clone(), threads.clone());
        each(2, move |r| {
            if r == 0 {
                let (d, t) = (&d, &t);
                cut(parts, &|p| {
                    std::thread::sleep(std::time::Duration::from_micros(200));
                    t.lock().unwrap().insert(std::thread::current().id());
                    d[p].fetch_add(1, Ordering::Relaxed);
                });
                assert!(d.iter().all(|c| c.load(Ordering::Acquire) == 1));
            }
        });
        assert!(done.iter().all(|c| c.load(Ordering::Relaxed) == 1));
        assert!(threads.lock().unwrap().len() >= 2, "parts on {} threads", threads.lock().unwrap().len());
    }

    /// Copies of write-watched title memory refreshed through [`each`] (as
    /// `Batch::refresh_spans` does with the switch): a long copy's parts on
    /// the call's board, small copies stolen from claims; every copy holds
    /// what title memory holds after each round.
    #[test]
    fn refreshes_through_the_steal_hold_title_memory() {
        use crate::shadow::Shadow;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const BIG: usize = 6 << 20;
        const SMALL: usize = 48;
        const EACH: usize = PAGE;
        let len = BIG + SMALL * EACH;
        // SAFETY: plain allocations, never given back (the copies stay in the
        // guards).
        let (title, sides) = unsafe {
            (
                VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as usize,
                VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize,
            )
        };
        assert!(title != 0 && sides != 0);
        // SAFETY: the test's own memory.
        unsafe { std::ptr::write_bytes(title as *mut u8, 1, len) };
        let mut copies: Vec<(Arc<Shadow>, usize, usize)> =
            vec![(Shadow::unbacked(title as u64, sides as *mut u8, BIG as u64, false), title, BIG)];
        for i in 0..SMALL {
            let at = BIG + i * EACH;
            // SAFETY: inside the sides' allocation.
            copies.push((Shadow::unbacked((title + at) as u64, unsafe { (sides as *mut u8).add(at) }, EACH as u64, false), title + at, EACH));
        }
        let refresh = |copies: &[(Arc<Shadow>, usize, usize)]| {
            let _one = crate::watch::SUBMITTING.lock().unwrap_or_else(|e| e.into_inner());
            let asked: Vec<(usize, usize)> = copies.iter().filter(|c| !c.0.unwatched()).map(|c| (c.1, c.1 + c.2)).collect();
            crate::watch::ask_once(&asked);
            let spans = copies.to_vec();
            each(spans.len(), move |i| {
                let (shadow, from, n) = &spans[i];
                shadow.update(*from, *n);
            });
            crate::watch::ask_once_end();
        };
        refresh(&copies);
        let cut_before = COUNTS[C_CUT].load(Ordering::Relaxed);
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        for round in 0..24u32 {
            // Writes: most pages of the long copy (runs of MiBs), a few small
            // copies, at random places.
            for _ in 0..400 {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let at = (seed >> 11) as usize % (len / 8) * 8;
                // SAFETY: the test's own memory.
                unsafe { ((title + at) as *mut u64).write_volatile(u64::from(round) << 32 | at as u64) };
            }
            for page in (0..BIG / PAGE).filter(|p| (*p as u32 + round) % 3 != 0) {
                // SAFETY: the test's own memory.
                unsafe { ((title + page * PAGE + 8 * (round as usize % 512)) as *mut u32).write_volatile(round ^ page as u32) };
            }
            refresh(&copies);
            // SAFETY: the test's own memory, nothing writes it now.
            let (t, s) = unsafe { (std::slice::from_raw_parts(title as *const u8, len), std::slice::from_raw_parts(sides as *const u8, len)) };
            if let Some(at) = t.iter().zip(s).position(|(a, b)| a != b) {
                panic!("round {round}: the copy differs from title memory at {at:#x}");
            }
        }
        assert!(COUNTS[C_CUT].load(Ordering::Relaxed) > cut_before, "the long copy was never cut");
    }

    /// Outside a call, `cut` runs every part here.
    #[test]
    fn a_cut_outside_a_call_runs_here() {
        let n = AtomicUsize::new(0);
        cut(5, &|_| {
            n.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(n.load(Ordering::Relaxed), 5);
    }

    /// Offline: a call shaped as a walking frame's (t78: ~60 ranges a call
    /// of which one long copy of ~4 MB and a few of 0.5-0.9 MB, the rest a
    /// few KiB), its memory copied for real at the pool's rates. Prints the
    /// wall of the call with `wide_each` and with the steal. Run with `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn bench_a_call() {
        const CALLS: usize = 400;
        let mut src = vec![1u8; 48 << 20];
        let mut dst = vec![0u8; 48 << 20];
        let (src_at, dst_at) = (src.as_mut_ptr() as usize, dst.as_mut_ptr() as usize);
        // (length, offset)
        let mut sizes = Vec::new();
        let mut at = 0;
        for i in 0..60usize {
            let len: usize = match i {
                9 => 4 << 20,
                21 | 40 => 900 << 10,
                33 => 600 << 10,
                k if k % 7 == 0 => 60 << 10,
                _ => 4 << 10,
            };
            sizes.push((len, at));
            at += len.next_multiple_of(PAGE);
        }
        let sizes = Arc::new(sizes);
        for steal in [false, true] {
            let mut walls = Vec::new();
            for _ in 0..CALLS {
                let (sizes, count) = (sizes.clone(), sizes.len());
                let work = move |i: usize| {
                    let (len, off) = sizes[i];
                    let piece = move |a: usize, b: usize| {
                        // SAFETY: the bench's own buffers; the pieces lie apart.
                        unsafe { std::ptr::copy_nonoverlapping((src_at + off + a) as *const u8, (dst_at + off + a) as *mut u8, b - a) };
                    };
                    if len >= long() && inside() {
                        let n = len.div_ceil(part());
                        cut(n, &|p| piece(p * part(), ((p + 1) * part()).min(len)));
                    } else if len >= 1 << 20 && !inside() {
                        let n = len.div_ceil(256 << 10);
                        crate::shadow::wide_each(n, move |p| piece(p * (256 << 10), ((p + 1) * (256 << 10)).min(len)));
                    } else {
                        piece(0, len);
                    }
                };
                let started = Instant::now();
                if steal {
                    each(count, work);
                } else {
                    crate::shadow::wide_each(count, work);
                }
                walls.push(started.elapsed().as_nanos() as f64 / 1e3);
            }
            walls.sort_by(f64::total_cmp);
            let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
            println!(
                "VICTORY_REFRESH_STEAL={}: a call's wall median {:.0} us, mean {:.0} us, p90 {:.0} us",
                u8::from(steal),
                walls[walls.len() / 2],
                mean(&walls),
                walls[walls.len() * 9 / 10],
            );
        }
        drop((src, dst));
    }
}
