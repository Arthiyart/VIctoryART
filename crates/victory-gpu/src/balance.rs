//! The refreshes' copies balanced over the wide pool's threads
//! (`VICTORY_REFRESH_BALANCE=1`; off by default).
//!
//! Why (runs t41-all-3, t46-base-2, walking, the refreshes' split): "refreshes
//! ahead" is 7.6 ms of the submitting thread's frame in one run and 14.35 ms
//! in another for the same ~52 MB in ~1190 ranges, the threads said 3.6 busy
//! against 2.6, the busiest 1.65x against 2.06x the mean. ~38 MB a frame are
//! the ~10 refreshes of 1 MiB and more that `Shadow::take_all` cuts in 256 KiB
//! parts for the pool, and those parts ran on 2.1-2.3 threads (POOL_NS over
//! POOL_WALL, a true figure): they are queued at the back of the pool's queue
//! by the thread that holds the copy's lock, and the other threads only look
//! at the queue once they are out of the call's own ranges.
//!
//! Measured offline ([`tests::bench`], a call's sizes as walking has them):
//! the old spread is already near even in the threads' own time (the busiest
//! 1.08-1.13x the mean), and the split's figure for the same runs says ~2.0x:
//! it counts each range's whole time on the thread that ran it (the waits for
//! its parts on other threads in, the parts other threads copied out). The
//! 2x of the split's line is mostly that, not the spread; the swing between
//! the runs is the threads' own time for the same bytes (bytes moved 13.9 ms
//! against 20.9 ms, 2.5 against 1.7 GB/s a thread). Offline this switch is
//! no faster (a call's wall at game rates 1.09 ms old, 1.11 with it; with
//! threads taken off their processor ~10% of the time 1.34-1.39 against
//! 1.39-1.47 ms; memcpy 0.21 both). What it does is
//! measured right by its own line, in the game, where the pool's threads share
//! the fast cores with the title's threads and the landings' pools.
//!
//! With the switch, a refresh call's copies (`Batch::refresh_ahead`,
//! `Batch::refresh_spans`, `Batch::flush_all` on the threads) go through
//! [`each`]:
//! - Each range has a weight: what its refresh took the last time it was seen
//!   (a table by copy and offset), or from its length when never seen. The
//!   heavy ones (from [`HEAVY_NS`]) go first, heaviest first, one to a claim;
//!   the light ones after them, in their order, a few to a claim as before.
//! - The pool's threads all take part as soon as the call weighs enough
//!   ([`SPREAD_NS`]), the calling thread too, and they stay until the call's
//!   last range is done.
//! - A refresh of [`long`] bytes or more is cut in parts of [`part`] bytes
//!   (whole 64 KiB pages: `VICTORY_REFRESH_BALANCE_KB`, 128 unless set) that
//!   are put on a board ([`cut`]): the thread that holds the copy's lock
//!   copies parts, and every thread of the call looks at the board before it
//!   claims another range, so the parts are taken first by whoever is free.
//!   The thread that holds the lock waits for the last part (a part long) and
//!   publishes the marks as before.
//!
//! Exact: the same refreshes run, each once, each from the same thread to its
//! end under the copy's lock as before; only the order the threads take them
//! in, and the size of the parts their bytes are copied in, change. The parts
//! are the cuts `take_all` makes already (whole pages, apart from each
//! other), and the copy's marks are published only after every part is in.
//!
//! Counted (once a frame with the submit clock's lines, [`line`]): the calls,
//! their wall, the threads' own time in ranges and parts, how many threads
//! were busy, the busiest against the mean, the largest single range, the
//! copies cut and the share of their parts other threads took.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

/// Whether the switch is on (read once).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_REFRESH_BALANCE");
        if on {
            tracing::info!(part_kb = part() >> 10, "VICTORY_REFRESH_BALANCE=1: refreshes heaviest first, big copies cut for every thread of the call");
        }
        on
    })
}

/// `PAGE`: parts are whole pages of the write watch.
const PAGE: usize = crate::watch::PAGE;

/// `VICTORY_REFRESH_BALANCE_KB`: a part's size, whole 64 KiB pages, from 64
/// to 1024 KiB; 128 unless set.
fn parse_part(value: Option<&str>) -> usize {
    let kb = value.and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(128).clamp(64, 1024);
    (kb << 10) / PAGE * PAGE
}

/// A part of a big copy, bytes ([`parse_part`]).
pub(crate) fn part() -> usize {
    static PART: OnceLock<usize> = OnceLock::new();
    *PART.get_or_init(|| parse_part(std::env::var("VICTORY_REFRESH_BALANCE_KB").ok().as_deref()))
}

/// From this many bytes a refresh's copy is cut in parts: two parts.
pub(crate) fn long() -> usize {
    2 * part()
}

/// A range that weighs this much (ns) or more is heavy: claimed alone,
/// heaviest first.
const HEAVY_NS: u64 = 20_000;

/// A call that weighs this much (ns) or more in all has every thread of the
/// pool: they can take the parts of its big copies.
const SPREAD_NS: u64 = 300_000;

/// The weight of a range never seen: its length at 2 GB/s, at most 4 ms.
fn guess(len: usize) -> u64 {
    (len as u64 / 2).min(4_000_000)
}

// What a range's refresh took the last time, by copy and offset: a tag in the
// high 24 bits, ns in the low 40 (SLOTS is 2^12, the slot's bits). Lossy (two ranges in one slot: the last
// one's), it only orders.
const SLOTS: usize = 4096;
static COST: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];
const NS_BITS: u32 = 40;

fn mix(copy: usize, from: usize) -> u64 {
    ((copy as u64) ^ (from as u64).rotate_left(29)).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

/// The slot from the product's top bits (they depend on every bit of the
/// copy and the offset), the tag (24 bits) from the ones below.
fn slot(key: u64) -> (usize, u64) {
    ((key >> 52) as usize % SLOTS, (key >> 28) & ((1 << (64 - NS_BITS)) - 1))
}

/// The weight of the range of `len` bytes from `from` of the copy at
/// `copy` (its address, as a key): what it took last, or [`guess`].
pub(crate) fn weight(copy: usize, from: usize, len: usize) -> u64 {
    let key = mix(copy, from);
    let (i, tag) = slot(key);
    let held = COST[i].load(Ordering::Relaxed);
    if held != 0 && held >> NS_BITS == tag { held & ((1 << NS_BITS) - 1) } else { guess(len) }
}

/// The key a weight is found by again ([`each`]'s `keys`).
pub(crate) fn key(copy: usize, from: usize) -> u64 {
    mix(copy, from)
}

fn remember(key: u64, ns: u64) {
    let (i, tag) = slot(key);
    COST[i].store((tag << NS_BITS) | ns.clamp(1, (1 << NS_BITS) - 1), Ordering::Relaxed);
}

thread_local! {
    /// Whether this thread is running a range of [`each`] (its big copies
    /// go on the board, [`cut`]).
    static INSIDE: Cell<bool> = const { Cell::new(false) };
}

/// Whether a big copy made here goes on the board ([`cut`]).
pub(crate) fn inside() -> bool {
    INSIDE.with(Cell::get)
}

/// A big copy's parts on the board: `work(i)` for every `i < n`, claimed from
/// `next`, counted done in `done`.
struct Parts {
    n: usize,
    next: AtomicUsize,
    done: AtomicUsize,
    /// Parts other threads than the owner took.
    helped: AtomicUsize,
    /// Lives as long as `cut`'s call, which waits for every claimed part.
    work: &'static (dyn Fn(usize) + Sync),
}

impl Parts {
    /// Claims and runs parts until none is left; returns the time it took,
    /// 0 if it took none.
    fn work(&self, helper: bool) -> u64 {
        let mut at: Option<Instant> = None;
        loop {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            if i >= self.n {
                break;
            }
            at.get_or_insert_with(Instant::now);
            let all = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (self.work)(i)));
            if all.is_err() {
                // The owner would wait for it for ever.
                std::process::abort();
            }
            if helper {
                self.helped.fetch_add(1, Ordering::Relaxed);
            }
            self.done.fetch_add(1, Ordering::Release);
        }
        at.map_or(0, |at| at.elapsed().as_nanos() as u64)
    }
}

/// The big copies whose parts are there to take.
static BOARD: Mutex<Vec<Arc<Parts>>> = Mutex::new(Vec::new());
static ON_BOARD: AtomicUsize = AtomicUsize::new(0);

/// Takes parts of the board while there are any; the time it took.
fn help() -> u64 {
    let mut took = 0;
    while ON_BOARD.load(Ordering::Acquire) != 0 {
        let job = {
            let board = BOARD.lock().unwrap_or_else(|e| e.into_inner());
            board.iter().find(|p| p.next.load(Ordering::Relaxed) < p.n).cloned()
        };
        let Some(job) = job else {
            break;
        };
        took += job.work(true);
    }
    took
}

/// `work(i)` for every `i < n`, the parts of one big copy: on this thread,
/// and on every thread of the calls of [`each`] that looks at the board
/// meanwhile; returns when every part is done (their writes seen here).
pub(crate) fn cut(n: usize, work: &(dyn Fn(usize) + Sync)) {
    if n == 0 {
        return;
    }
    // SAFETY: this call returns only once every part claimed below `n` is
    // done (`done == n`), and a part is only run when claimed below `n`; a
    // part that panics aborts. Nothing calls `work` after this returns.
    let work = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), &'static (dyn Fn(usize) + Sync)>(work) };
    let job = Arc::new(Parts { n, next: AtomicUsize::new(0), done: AtomicUsize::new(0), helped: AtomicUsize::new(0), work });
    {
        let mut board = BOARD.lock().unwrap_or_else(|e| e.into_inner());
        board.push(job.clone());
        ON_BOARD.fetch_add(1, Ordering::Release);
    }
    job.work(false);
    {
        let mut board = BOARD.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(at) = board.iter().position(|p| Arc::ptr_eq(p, &job)) {
            board.swap_remove(at);
            ON_BOARD.fetch_sub(1, Ordering::Release);
        }
    }
    // The last parts others took: a part long at most.
    let mut turns = 0u32;
    while job.done.load(Ordering::Acquire) < n {
        turns += 1;
        if turns < 4096 {
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
    }
    let c = &COUNTS;
    c[C_CUT].fetch_add(1, Ordering::Relaxed);
    c[C_PARTS].fetch_add(n as u64, Ordering::Relaxed);
    c[C_HELPED].fetch_add(job.helped.load(Ordering::Relaxed) as u64, Ordering::Relaxed);
}

/// One call of [`each`]: the ranges' order, where the claims are, the
/// threads' own time.
struct Call {
    /// The heavy ranges first (heaviest first), then the light ones.
    order: Vec<u32>,
    keys: Vec<u64>,
    heavy: usize,
    chunk: usize,
    next_heavy: AtomicUsize,
    next_light: AtomicUsize,
    /// Ranges claimed and not done (and claims being made).
    going: AtomicUsize,
    largest: AtomicU64,
    /// Each job's own time, by job.
    busy: Vec<AtomicU64>,
    work: Box<dyn Fn(usize) + Send + Sync>,
}

impl Call {
    fn run(&self, i: usize) -> u64 {
        let at = Instant::now();
        INSIDE.with(|inside| inside.set(true));
        (self.work)(i);
        INSIDE.with(|inside| inside.set(false));
        let ns = at.elapsed().as_nanos() as u64;
        remember(self.keys[i], ns);
        self.largest.fetch_max(ns, Ordering::Relaxed);
        ns
    }

    /// One thread's part of the call: parts of the board first, then a heavy
    /// range, then light ones, until the call's last range is done.
    fn job(&self, me: usize) {
        let n = self.order.len();
        let mut busy = 0u64;
        let mut idle = 0u32;
        loop {
            busy += help();
            let left = self.next_heavy.load(Ordering::Relaxed) < self.heavy || self.next_light.load(Ordering::Relaxed) < n;
            if left {
                self.going.fetch_add(1, Ordering::AcqRel);
                let h = self.next_heavy.fetch_add(1, Ordering::Relaxed);
                if h < self.heavy {
                    busy += self.run(self.order[h] as usize);
                    self.going.fetch_sub(1, Ordering::AcqRel);
                    idle = 0;
                    continue;
                }
                let s = self.next_light.fetch_add(self.chunk, Ordering::Relaxed);
                if s < n {
                    for k in s..(s + self.chunk).min(n) {
                        busy += self.run(self.order[k] as usize);
                    }
                    self.going.fetch_sub(1, Ordering::AcqRel);
                    idle = 0;
                    continue;
                }
                self.going.fetch_sub(1, Ordering::AcqRel);
            }
            // Nothing left to claim: parts of the ranges still going may come.
            if self.going.load(Ordering::Acquire) == 0 && ON_BOARD.load(Ordering::Acquire) == 0 {
                break;
            }
            idle += 1;
            if idle < 256 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
        self.busy[me].store(busy, Ordering::Relaxed);
    }
}

/// `work(i)` for every `i < keys.len()`, on the wide pool's threads and this
/// one, the heavy ranges first ([`weight`]: `weights[i]`, the range's weight;
/// `keys[i]`, where its time is kept, [`key`]); returns when all are done.
pub(crate) fn each(weights: Vec<u64>, keys: Vec<u64>, work: impl Fn(usize) + Send + Sync + 'static) {
    let n = weights.len();
    debug_assert_eq!(n, keys.len());
    if n == 0 {
        return;
    }
    let total: u64 = weights.iter().sum();
    let pool = crate::shadow::wide_threads() + 1;
    let threads = if total >= SPREAD_NS { pool } else { pool.min(n) };
    if threads < 2 {
        let at = Instant::now();
        for i in 0..n {
            let t = Instant::now();
            work(i);
            remember(keys[i], t.elapsed().as_nanos() as u64);
        }
        counted(at.elapsed().as_nanos() as u64, &[at.elapsed().as_nanos() as u64], 0);
        return;
    }
    // The heavy first, heaviest first; the light after, as they came.
    let mut heavy: Vec<u32> = (0..n as u32).filter(|&i| weights[i as usize] >= HEAVY_NS).collect();
    #[cfg(test)]
    let sort = !tests::UNSORTED.load(Ordering::Relaxed);
    #[cfg(not(test))]
    let sort = true;
    if sort {
        heavy.sort_unstable_by_key(|&i| std::cmp::Reverse(weights[i as usize]));
    }
    let count = heavy.len();
    let mut order = heavy;
    order.extend((0..n as u32).filter(|&i| weights[i as usize] < HEAVY_NS));
    let light = n - count;
    let call = Arc::new(Call {
        order,
        keys,
        heavy: count,
        chunk: (light / (threads * 8)).clamp(1, 16),
        next_heavy: AtomicUsize::new(0),
        next_light: AtomicUsize::new(count),
        going: AtomicUsize::new(0),
        largest: AtomicU64::new(0),
        busy: (0..threads).map(|_| AtomicU64::new(0)).collect(),
        work: Box::new(work),
    });
    let at = Instant::now();
    let jobs: Vec<Box<dyn FnOnce() + Send>> = (0..threads)
        .map(|me| {
            let call = call.clone();
            Box::new(move || call.job(me)) as Box<dyn FnOnce() + Send>
        })
        .collect();
    crate::shadow::wide_run(jobs);
    let wall = at.elapsed().as_nanos() as u64;
    let busy: Vec<u64> = call.busy.iter().map(|b| b.load(Ordering::Relaxed)).collect();
    counted(wall, &busy, call.largest.load(Ordering::Relaxed));
}

// Per frame, for the line.
const C_CALLS: usize = 0;
const C_WALL: usize = 1;
const C_BUSY: usize = 2;
const C_MAX: usize = 3;
const C_THREADS: usize = 4;
const C_LARGEST: usize = 5;
const C_CUT: usize = 6;
const C_PARTS: usize = 7;
const C_HELPED: usize = 8;
const C_COUNT: usize = 9;
static COUNTS: [AtomicU64; C_COUNT] = [const { AtomicU64::new(0) }; C_COUNT];

fn counted(wall: u64, busy: &[u64], largest: u64) {
    let c = &COUNTS;
    let (mut max, mut sum, mut threads) = (0, 0, 0);
    for &b in busy {
        if b != 0 {
            max = max.max(b);
            sum += b;
            threads += 1;
        }
    }
    c[C_CALLS].fetch_add(1, Ordering::Relaxed);
    c[C_WALL].fetch_add(wall, Ordering::Relaxed);
    c[C_BUSY].fetch_add(sum, Ordering::Relaxed);
    c[C_MAX].fetch_add(max, Ordering::Relaxed);
    c[C_THREADS].fetch_add(threads, Ordering::Relaxed);
    c[C_LARGEST].fetch_max(largest, Ordering::Relaxed);
}

fn text(c: &[f64; C_COUNT]) -> Option<String> {
    if c[C_CALLS] <= 0.0 {
        return None;
    }
    let ms = |i: usize| c[i] / 1e6;
    let busy = if c[C_WALL] > 0.0 { c[C_BUSY] / c[C_WALL] } else { 0.0 };
    let imbalance = if c[C_BUSY] > 0.0 && c[C_THREADS] > 0.0 { c[C_MAX] / (c[C_BUSY] * c[C_CALLS] / c[C_THREADS]) } else { 0.0 };
    let helped = if c[C_PARTS] > 0.0 { 100.0 * c[C_HELPED] / c[C_PARTS] } else { 0.0 };
    Some(format!(
        "the refreshes balanced, per frame (VICTORY_REFRESH_BALANCE): {:.1} calls, {:.2} ms of wall, {:.2} ms of the threads' own, {busy:.1} threads busy, \
         the busiest {imbalance:.2}x the mean, the largest range {:.2} ms (in the run); {:.1} big copies cut in {:.0} parts of {} KiB, {helped:.0}% taken by other threads",
        c[C_CALLS],
        ms(C_WALL),
        ms(C_BUSY),
        c[C_LARGEST] / 1e6,
        c[C_CUT],
        c[C_PARTS],
        part() >> 10,
    ))
}

/// The line, once a frame's figures are taken (`frames` since the last).
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let mut c = [0.0; C_COUNT];
    for (i, v) in c.iter_mut().enumerate() {
        let n = COUNTS[i].swap(0, Ordering::Relaxed) as f64;
        // (The largest is the run's, not a sum.)
        *v = if i == C_LARGEST { n } else { n / frames };
    }
    if let Some(text) = text(&c) {
        tracing::info!("{text}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    /// The bench's: the heavy ranges in their order, not heaviest first.
    pub(super) static UNSORTED: AtomicBool = AtomicBool::new(false);

    #[test]
    fn every_range_runs_once_heaviest_first() {
        let n = 500;
        let seen: Arc<Vec<AtomicUsize>> = Arc::new((0..n).map(|_| AtomicUsize::new(0)).collect());
        let weights: Vec<u64> = (0..n).map(|i| if i % 50 == 7 { 1_000_000 + i as u64 } else { 100 }).collect();
        let keys: Vec<u64> = (0..n).map(|i| key(0x1000, i * 4096)).collect();
        let s = seen.clone();
        each(weights, keys, move |i| {
            s[i].fetch_add(1, Ordering::Relaxed);
        });
        assert!(seen.iter().all(|c| c.load(Ordering::Relaxed) == 1));
        // What they took is kept (the table is lossy: most of them).
        let kept = (0..n).filter(|i| i % 50 == 7 && weight(0x1000, i * 4096, 1 << 30) < 1_000_000).count();
        assert!(kept >= 7, "{kept} of 10 kept");
    }

    #[test]
    fn a_big_copy_cut_inside_a_call_is_done_whole() {
        let parts = 64;
        let ranges = 40;
        let done: Arc<Vec<AtomicUsize>> = Arc::new((0..ranges * parts).map(|_| AtomicUsize::new(0)).collect());
        let inside_all = Arc::new(AtomicBool::new(true));
        let d = done.clone();
        let ia = inside_all.clone();
        let weights: Vec<u64> = (0..ranges).map(|i| if i % 4 == 0 { 2_000_000 } else { 30_000 }).collect();
        let keys: Vec<u64> = (0..ranges).map(|i| key(0x2000, i)).collect();
        each(weights, keys, move |r| {
            if !inside() {
                ia.store(false, Ordering::Relaxed);
            }
            let d = &d;
            cut(parts, &|p| {
                std::hint::black_box((0..200).sum::<u64>());
                d[r * parts + p].fetch_add(1, Ordering::Relaxed);
            });
            // Every part is in once `cut` returns.
            for p in 0..parts {
                assert_eq!(d[r * parts + p].load(Ordering::Acquire), 1);
            }
        });
        assert!(inside_all.load(Ordering::Relaxed));
        assert!(done.iter().all(|c| c.load(Ordering::Relaxed) == 1));
        assert!(!inside());
        assert_eq!(ON_BOARD.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn parts_are_whole_pages() {
        assert_eq!(parse_part(None), 128 << 10);
        assert_eq!(parse_part(Some("200")), 192 << 10);
        assert_eq!(parse_part(Some("1")), 64 << 10);
        assert_eq!(parse_part(Some("x")), 128 << 10);
        assert_eq!(parse_part(Some("4096")), 1024 << 10);
    }

    #[test]
    fn the_line_says_the_balance() {
        let mut c = [0.0; C_COUNT];
        assert!(text(&c).is_none());
        c[C_CALLS] = 2.0;
        c[C_WALL] = 4e6;
        c[C_BUSY] = 12e6;
        c[C_THREADS] = 8.0;
        c[C_MAX] = 4e6;
        c[C_LARGEST] = 1.5e6;
        c[C_CUT] = 3.0;
        c[C_PARTS] = 90.0;
        c[C_HELPED] = 45.0;
        let line = text(&c).expect("a line");
        assert!(line.contains("2.0 calls, 4.00 ms of wall, 12.00 ms of the threads' own, 3.0 threads busy, the busiest 1.33x the mean"), "{line}");
        assert!(line.contains("the largest range 1.50 ms"), "{line}");
        assert!(line.contains("3.0 big copies cut in 90 parts"), "{line}");
        assert!(line.contains("50% taken by other threads"), "{line}");
    }

    /// The old spread against this one on a refresh call's sizes as walking
    /// has them (runs t41-all-3, t46-base-2: a frame's ~1190 ranges in ~19
    /// calls, ~38 MB of them in ~10 copies of 1 MiB and more): per call ~60
    /// ranges of 2.8, 9, 56 and 210 KiB, ~200 that copy nothing, and 0 to 2 of
    /// 2-16 MiB, each range ~6 us of journal and notes besides its bytes. The
    /// threads' own time is what each spent copying and in the notes (not
    /// waiting). `cargo test --release -p victory-gpu balance::tests::bench
    /// -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn bench() {
        const KB: usize = 1024;
        const MB: usize = 1 << 20;
        let bigs: [&[usize]; 10] = [&[16 * MB], &[4 * MB, 4 * MB], &[], &[8 * MB], &[4 * MB], &[12 * MB, 2 * MB], &[], &[6 * MB], &[4 * MB], &[2 * MB, 3 * MB]];
        let mut seed = 0x1234_5678u64;
        let mut rand = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        // Calls: (sizes, 0 = copies nothing).
        let mut calls: Vec<Vec<usize>> = Vec::new();
        for big in bigs {
            let mut sizes: Vec<usize> = Vec::new();
            sizes.extend(std::iter::repeat_n(2800, 35));
            sizes.extend(std::iter::repeat_n(9 * KB, 9));
            sizes.extend(std::iter::repeat_n(56 * KB, 14));
            sizes.extend(std::iter::repeat_n(210 * KB, 8));
            sizes.extend(std::iter::repeat_n(0, 200));
            sizes.extend_from_slice(big);
            for i in (1..sizes.len()).rev() {
                sizes.swap(i, rand() as usize % (i + 1));
            }
            calls.push(sizes);
        }
        let room = |s: usize| s.div_ceil(PAGE) * PAGE;
        let most: usize = calls.iter().map(|c| c.iter().map(|&s| room(s)).sum::<usize>()).max().unwrap();
        let src: Arc<Vec<u8>> = Arc::new((0..most).map(|i| i as u8).collect());
        let dst: Arc<Vec<u8>> = Arc::new(vec![1u8; most]);
        // The threads' own time, by thread.
        static OWN: [AtomicU64; 64] = [const { AtomicU64::new(0) }; 64];
        thread_local!(static ME: usize = {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            NEXT.fetch_add(1, Ordering::Relaxed) % 64
        });
        // Each range's whole time, by thread, as the refreshes' split counts
        // its threads (`refresh_split::updated`: a range's `Batch::update`,
        // waits for its parts on other threads in).
        static ITEM: [AtomicU64; 64] = [const { AtomicU64::new(0) }; 64];
        fn own(ns: u64) {
            ME.with(|me| OWN[*me].fetch_add(ns, Ordering::Relaxed));
        }
        fn notes(us: u64) {
            let at = Instant::now();
            while (at.elapsed().as_nanos() as u64) < us * 1000 {
                std::hint::spin_loop();
            }
            own(at.elapsed().as_nanos() as u64);
            stall(us * 1000);
        }
        // 0: bytes copied with memcpy on an idle machine; 1: as the game has
        // them (a thread moves ~1.5 GB/s: title memory, the card's side), and
        // with 1, one chance in 200 for every 50 us of work that the thread is
        // then off its processor 1 ms (the title's threads, the landings'
        // pools), not counted as its own.
        static MODE: AtomicUsize = AtomicUsize::new(0);
        fn copy(src: usize, dst: usize, len: usize) {
            let at = Instant::now();
            if MODE.load(Ordering::Relaxed) >= 1 {
                while (at.elapsed().as_nanos() as u64) < len as u64 * 2 / 3 {
                    std::hint::spin_loop();
                }
            } else {
                // SAFETY: the bench's own buffers, ranges apart.
                unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
            }
            let ns = at.elapsed().as_nanos() as u64;
            own(ns);
            stall(ns);
        }
        fn stall(ns: u64) {
            thread_local!(static SEED: Cell<u64> = Cell::new(0x9E37_79B9 ^ (&SEED as *const _ as u64)));
            if MODE.load(Ordering::Relaxed) != 1 {
                return;
            }
            let r = SEED.with(|s| {
                let mut x = s.get();
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                s.set(x);
                x
            });
            // One chance in 200 for each 50 us of work (~10% of the time off).
            if r % (200 * 50_000) < ns.max(1) {
                let at = Instant::now();
                while at.elapsed().as_micros() < 1000 {
                    std::hint::spin_loop();
                }
            }
        }
        let run = |balanced: bool, sizes: &Vec<usize>| -> (u64, u64, u64, u64, f64) {
            OWN.iter().for_each(|o| o.store(0, Ordering::Relaxed));
            ITEM.iter().for_each(|o| o.store(0, Ordering::Relaxed));
            let mut offsets = Vec::with_capacity(sizes.len());
            let mut at = 0;
            for &s in sizes {
                offsets.push(at);
                at += room(s);
            }
            let ranges: Arc<Vec<(usize, usize)>> = Arc::new(sizes.iter().copied().zip(offsets).collect());
            let (s, d) = (src.as_ptr() as usize, dst.as_ptr() as usize);
            let inner = move |balanced: bool, len: usize, off: usize| {
                if len == 0 {
                    notes(1);
                    return;
                }
                notes(6);
                let (old_long, old_part) = (1 << 20, 256 << 10);
                let (lg, pt) = if balanced { (long(), part()) } else { (old_long, old_part) };
                if len < lg {
                    copy(s + off, d + off, len);
                    return;
                }
                let parts: Vec<(usize, usize)> = (0..len.div_ceil(pt)).map(|k| (k * pt, ((k + 1) * pt).min(len))).collect();
                if balanced {
                    cut(parts.len(), &|k| copy(s + off + parts[k].0, d + off + parts[k].0, parts[k].1 - parts[k].0));
                } else {
                    let parts = Arc::new(parts);
                    crate::shadow::wide_each(parts.len(), move |k| copy(s + off + parts[k].0, d + off + parts[k].0, parts[k].1 - parts[k].0));
                }
            };
            let item = move |balanced: bool, len: usize, off: usize| {
                let at = Instant::now();
                inner(balanced, len, off);
                ME.with(|me| ITEM[*me].fetch_add(at.elapsed().as_nanos() as u64, Ordering::Relaxed));
            };
            let at = Instant::now();
            if balanced {
                let weights: Vec<u64> = ranges.iter().map(|&(len, off)| weight(0x9000, off, len)).collect();
                let keys: Vec<u64> = ranges.iter().map(|&(_, off)| key(0x9000, off)).collect();
                let r = ranges.clone();
                each(weights, keys, move |i| item(true, r[i].0, r[i].1));
            } else {
                let r = ranges.clone();
                crate::shadow::wide_each(r.len(), move |i| item(false, r[i].0, r[i].1));
            }
            let wall = at.elapsed().as_nanos() as u64;
            let (mut max, mut sum, mut n) = (0, 0, 0);
            for o in &OWN {
                let v = o.load(Ordering::Relaxed);
                if v > 0 {
                    max = max.max(v);
                    sum += v;
                    n += 1;
                }
            }
            let (mut imax, mut isum, mut im) = (0, 0, 0);
            for o in &ITEM {
                let v = o.load(Ordering::Relaxed);
                if v > 0 {
                    imax = imax.max(v);
                    isum += v;
                    im += 1;
                }
            }
            (wall, max, sum, n, if isum > 0 { imax as f64 * im as f64 / isum as f64 } else { 0.0 })
        };
        for (mode, balanced) in [(0, 0), (0, 1), (2, 0), (2, 1), (2, 2), (1, 0), (1, 1), (1, 2), (1, 0), (1, 1), (1, 2)] {
            MODE.store(mode, Ordering::Relaxed);
            UNSORTED.store(balanced == 2, Ordering::Relaxed);
            let name = ["old              ", "balanced         ", "balanced unsorted"][balanced];
            let balanced = balanced != 0;
            // Warm (and, balanced, the weights learnt as in a frame before).
            for c in &calls {
                run(balanced, c);
            }
            let (mut wall, mut max, mut sum, mut n, mut k, mut split) = (0u64, 0u64, 0u64, 0u64, 0u64, 0.0f64);
            for _ in 0..20 {
                for c in &calls {
                    let (w, m, s, t, r) = run(balanced, c);
                    split += r;
                    wall += w;
                    max += m;
                    sum += s;
                    n += t;
                    k += 1;
                }
            }
            let mean = sum as f64 / n as f64;
            println!(
                "{} {}: {:.3} ms of wall a call, {:.3} ms of the threads' own, {:.1} threads busy, busiest {:.2}x the mean (by ranges' whole time, as the split counts: {:.2}x)",
                ["memcpy           ", "game-rate, stalls", "game-rate        "][mode],
                name,
                wall as f64 / k as f64 / 1e6,
                sum as f64 / k as f64 / 1e6,
                sum as f64 / wall as f64,
                max as f64 / k as f64 / (mean),
                split / k as f64,
            );
        }
        let _ = dst;
    }
}
