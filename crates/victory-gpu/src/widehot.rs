//! The wide pool kept awake while refreshes come (`VICTORY_WIDE_HOT=1`; off
//! by default): `crate::shadow::wide`, `wide_each`, `wide_each_scoped`,
//! `wide_run` and `copy_all_beside` on threads of their own, in place of the
//! kept threads' queue of boxed jobs.
//!
//! Why (run t38-base-2, walking): the refreshes are 12.85 ms of the
//! submitting thread's frame, in some fifty calls that spread work over the
//! threads (about 250 us each), and the wide pool's jobs waited 82 us each to
//! begin. The kept threads sleep between calls (`VICTORY_WIDE_SPIN` is 0), and
//! a sleeping thread on Windows is running again 50-200 us after it is woken:
//! for the first third of a call the submitting thread worked alone, and the
//! threads woken late took a piece of work just before the end, which the
//! submitting thread then waited for (the joins: 50 waits, 2.7 ms a frame).
//! Measured offline with this module's `dispatch_and_join_latency` test
//! (`cargo test --release -p victory-gpu widehot -- --ignored --nocapture`).
//!
//! What changes, with the switch:
//! - A call is one batch of numbered pieces, claimed from a counter by
//!   whichever thread is free, the caller too ([`Batch`]): one entry in the
//!   queue, not one boxed job per piece, and the caller works only its own
//!   batch (with the old queue, the submitting thread, done with its own jobs,
//!   ran whatever another thread had queued before it waited: a merge of the
//!   relay, a copy given beside).
//! - The submitting thread's batches go to the front of the queue, the other
//!   threads' (the relay's merges, copies given beside) to the back.
//! - Pieces are claimed in shrinking runs (a share of what is left, at most
//!   what `wide_each` took before): the last ones taken are single pieces, so
//!   the busiest thread does not finish long after the others.
//! - The threads stay awake `VICTORY_WIDE_HOT_US` microseconds (300 unless
//!   set, at most 5,000) after their last piece, spinning on one word (with
//!   `pause`, and handing the processor to another ready thread every ~25 us),
//!   and a refresh call wakes them as it begins ([`prime`], from
//!   `crate::host::refresh_split::Call::begin`): they are awake by the time its
//!   sift and its asking ahead are done and its copies are spread.
//! - `VICTORY_WIDE_HOT_CORES=1` (with it): each thread prefers the two logical
//!   processors of one fast core of its own (`crate::cores`), the submitting
//!   thread's own core left out where it has one (`VICTORY_LANE_CORE`).
//!
//! The same pieces of work run, each exactly once, and every call returns only
//! when all of its pieces are done: nothing written differs.
//!
//! Counted ([`line`], on the submit clock's line): batches, pieces, the share
//! the callers ran, how long the first other thread took to begin a batch (the
//! wake latency the switch is about), threads that went to sleep, wakes asked.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Instant;

type Job = Box<dyn FnOnce() + Send>;
type Run = dyn Fn(usize, usize) + Send + Sync;

/// Whether the switch is on (read once, from the environment only: the pool
/// cannot change while copies given beside are not joined yet).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_WIDE_HOT");
        if on {
            tracing::info!(
                us = hot_us(),
                cores = own_cores(),
                threads = threads(),
                "VICTORY_WIDE_HOT=1: the wide pool's threads stay awake while refreshes come, a batch per call"
            );
        }
        on
    })
}

/// `VICTORY_WIDE_HOT_US`: 300 if not given or not a number, at most 5,000.
fn parse_us(value: Option<&str>) -> u64 {
    value.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(300).min(5000)
}

fn hot_us() -> u64 {
    static US: OnceLock<u64> = OnceLock::new();
    *US.get_or_init(|| parse_us(std::env::var("VICTORY_WIDE_HOT_US").ok().as_deref()))
}

/// `VICTORY_WIDE_HOT_CORES=1`: a fast core to each thread.
fn own_cores() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_WIDE_HOT_CORES"))
}

/// As many threads as the old pool kept (`crate::shadow`'s `wide_threads`).
fn threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| std::thread::available_parallelism().map_or(4, |n| n.get() / 4).clamp(2, 6))
}

/// Counters since the last line.
static C: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
const BATCHES: usize = 0;
const PIECES: usize = 1;
const BY_CALLER: usize = 2;
/// Batches some other thread took part in, and the ns from queued to the
/// first one's first claim.
const FIRSTS: usize = 3;
const FIRST_NS: usize = 4;
/// Times a thread of the pool went to sleep, and wakes asked.
const SLEEPS: usize = 5;
const WAKES: usize = 6;
const PRIMES: usize = 7;
/// ns the pool's threads spent awake with nothing to do.
const SPUN_NS: usize = 8;
/// Batches put at the front (the submitting thread's).
const FRONT: usize = 9;
/// Participations of the pool's threads in batches.
const JOINED: usize = 10;

fn count(i: usize, n: u64) {
    C[i].fetch_add(n, Ordering::Relaxed);
}

/// The pieces of one call: run by number, claimed from [`Batch::next`].
pub(crate) struct Batch {
    n: usize,
    /// Most pieces one claim takes.
    most: usize,
    /// Threads that may share it (for the share of what is left a claim takes).
    share: usize,
    next: AtomicUsize,
    done: AtomicUsize,
    run: Box<Run>,
    at: Instant,
    /// Whether a thread of the pool has claimed in it yet.
    seen: AtomicBool,
    lock: Mutex<()>,
    finished: Condvar,
}

impl Batch {
    fn new(n: usize, most: usize, share: usize, run: Box<Run>) -> Arc<Batch> {
        Arc::new(Batch {
            n,
            most: most.max(1),
            share: share.max(1),
            next: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            run,
            at: Instant::now(),
            seen: AtomicBool::new(false),
            lock: Mutex::new(()),
            finished: Condvar::new(),
        })
    }

    /// The next pieces `[lo, hi)` for this thread: a share of what is left,
    /// at least one and at most [`Batch::most`]; `None`: all are taken.
    fn claim(&self) -> Option<(usize, usize)> {
        let seen = self.next.load(Ordering::Relaxed);
        if seen >= self.n {
            return None;
        }
        let take = claim_size(self.n - seen, self.share, self.most);
        let lo = self.next.fetch_add(take, Ordering::Relaxed);
        (lo < self.n).then(|| (lo, (lo + take).min(self.n)))
    }

    /// Runs pieces until none is left to take; how many it ran.
    fn work(&self) -> usize {
        let mut ran = 0;
        while let Some((lo, hi)) = self.claim() {
            (self.run)(lo, hi);
            ran += hi - lo;
            if self.done.fetch_add(hi - lo, Ordering::AcqRel) + (hi - lo) == self.n {
                let _held = self.lock.lock().unwrap_or_else(|e| e.into_inner());
                self.finished.notify_all();
            }
        }
        ran
    }

    fn is_done(&self) -> bool {
        self.done.load(Ordering::Acquire) >= self.n
    }

    fn untaken(&self) -> bool {
        self.next.load(Ordering::Relaxed) < self.n
    }

    /// This thread runs what is left of the batch, then waits until every
    /// piece is done (awake a little first, `crate::join`).
    pub(crate) fn join(&self) {
        if self.is_done() {
            return;
        }
        let ran = self.work();
        count(BY_CALLER, ran as u64);
        crate::join::wait(
            crate::join::WIDE,
            || self.is_done(),
            || {
                let mut held = self.lock.lock().unwrap_or_else(|e| e.into_inner());
                while !self.is_done() {
                    held = self.finished.wait(held).unwrap_or_else(|e| e.into_inner());
                }
            },
        );
    }
}

/// Pieces a claim takes with `left` untaken among `share` threads: half of
/// an even share, at least one, at most `most`.
fn claim_size(left: usize, share: usize, most: usize) -> usize {
    (left / (2 * share.max(1))).clamp(1, most.max(1))
}

struct Pool {
    queue: Mutex<VecDeque<Arc<Batch>>>,
    /// Batches in the queue (some perhaps all taken already): what the awake
    /// threads look at.
    pending: AtomicUsize,
    /// Until when (ns since [`epoch`]) the threads stay awake whatever they did last ([`prime`]).
    hot_until: AtomicU64,
    sleep: Mutex<()>,
    wake: Condvar,
    sleeping: AtomicUsize,
    threads: usize,
}

fn epoch() -> Instant {
    static AT: OnceLock<Instant> = OnceLock::new();
    *AT.get_or_init(Instant::now)
}

fn now_ns() -> u64 {
    epoch().elapsed().as_nanos() as u64
}

impl Pool {
    /// A batch with untaken pieces, left in the queue for the others too.
    fn take(&self) -> Option<Arc<Batch>> {
        if self.pending.load(Ordering::SeqCst) == 0 {
            return None;
        }
        let mut queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        while let Some(front) = queue.front() {
            if front.untaken() {
                return Some(front.clone());
            }
            queue.pop_front();
            self.pending.fetch_sub(1, Ordering::SeqCst);
        }
        None
    }

    /// `batch` queued (at the front if `front`), and up to `wake` sleeping
    /// threads woken.
    fn push(&self, batch: Arc<Batch>, front: bool, wake: usize) {
        {
            let mut queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            if front {
                queue.push_front(batch);
            } else {
                queue.push_back(batch);
            }
            self.pending.fetch_add(1, Ordering::SeqCst);
        }
        count(BATCHES, 1);
        count(FRONT, u64::from(front));
        self.wake(wake);
    }

    /// Up to `wake` sleeping threads woken (nothing asked of the system when
    /// none sleeps: the awake ones see the queue themselves).
    fn wake(&self, wake: usize) {
        let asleep = self.sleeping.load(Ordering::SeqCst);
        if asleep == 0 || wake == 0 {
            return;
        }
        let _held = self.sleep.lock().unwrap_or_else(|e| e.into_inner());
        if wake >= asleep {
            self.wake.notify_all();
        } else {
            (0..wake).for_each(|_| self.wake.notify_one());
        }
        count(WAKES, 1);
    }

    /// A thread of the pool, numbered `i`.
    fn serve(&'static self, i: usize) {
        if own_cores() {
            crate::cores::keep_wide_on_own_core(i);
        } else {
            crate::cores::keep_helper_on_fast_cores("victory-wide");
        }
        let mut priority = crate::cores::Priority::new();
        let hot = hot_us() * 1000;
        let mut last = now_ns();
        loop {
            priority.keep();
            if let Some(batch) = self.take() {
                if !batch.seen.swap(true, Ordering::Relaxed) {
                    count(FIRSTS, 1);
                    count(FIRST_NS, batch.at.elapsed().as_nanos() as u64);
                }
                crate::host::pipe::queued(batch.at.elapsed().as_nanos() as u64);
                let _working = crate::timeline::span("a job for another thread");
                let timed = crate::host::pipe::Timer::begin(crate::host::pipe::WIDE, Some(i));
                let ran = batch.work();
                drop(timed);
                count(PIECES, ran as u64);
                count(JOINED, 1);
                last = now_ns();
                continue;
            }
            // Awake while it is hot: after its last piece, or primed.
            let until = (last + hot).max(self.hot_until.load(Ordering::Relaxed));
            let began = now_ns();
            if began < until {
                let mut turns = 0u32;
                while self.pending.load(Ordering::SeqCst) == 0 && now_ns() < until {
                    for _ in 0..32 {
                        std::hint::spin_loop();
                    }
                    turns += 1;
                    // (~25 us: another ready thread may have the processor.)
                    if turns % 16 == 0 {
                        std::thread::yield_now();
                    }
                }
                count(SPUN_NS, now_ns().saturating_sub(began));
                if self.pending.load(Ordering::SeqCst) > 0 {
                    continue;
                }
            }
            // Asleep until woken. (The count is raised under the lock before
            // the queue is looked at: a push either sees it, and wakes under
            // the lock, or is seen here.)
            let held = self.sleep.lock().unwrap_or_else(|e| e.into_inner());
            self.sleeping.fetch_add(1, Ordering::SeqCst);
            let primed = self.hot_until.load(Ordering::SeqCst) > now_ns();
            if self.pending.load(Ordering::SeqCst) > 0 || primed {
                self.sleeping.fetch_sub(1, Ordering::SeqCst);
                drop(held);
                last = now_ns();
                continue;
            }
            count(SLEEPS, 1);
            let held = self.wake.wait(held).unwrap_or_else(|e| e.into_inner());
            self.sleeping.fetch_sub(1, Ordering::SeqCst);
            drop(held);
            // Woken: there is work, or a call is coming.
            last = now_ns();
        }
    }
}

fn pool() -> &'static Pool {
    static POOL: OnceLock<Pool> = OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let pool = POOL.get_or_init(|| Pool {
        queue: Mutex::new(VecDeque::new()),
        pending: AtomicUsize::new(0),
        hot_until: AtomicU64::new(0),
        sleep: Mutex::new(()),
        wake: Condvar::new(),
        sleeping: AtomicUsize::new(0),
        threads: threads(),
    });
    STARTED.call_once(|| {
        for i in 0..pool.threads {
            let _ = std::thread::Builder::new().name(format!("victory-wide-{i}")).spawn(move || {
                POOL.get().expect("made above").serve(i);
            });
        }
    });
    pool
}

/// A call that spreads work is coming (a refresh call begins): the pool's
/// threads are woken now, and stay awake [`hot_us`] at least. Nothing
/// without the switch.
pub(crate) fn prime() {
    if on() {
        prime_pool();
    }
}

fn prime_pool() {
    let pool = pool();
    pool.hot_until.fetch_max(now_ns() + hot_us() * 1000, Ordering::SeqCst);
    count(PRIMES, 1);
    pool.wake(usize::MAX);
}

/// Whether this thread's batches go first (the submitting thread's).
fn first() -> bool {
    crate::join::counted_here()
}

/// Queues `n` pieces run by `run(lo, hi)` and returns the batch, not waited for.
fn spread(n: usize, most: usize, run: Box<Run>, front: bool, wake: usize) -> Arc<Batch> {
    let pool = pool();
    let batch = Batch::new(n, most, pool.threads + 1, run);
    pool.push(batch.clone(), front, wake);
    batch
}

/// `crate::shadow::wide` with the switch: every job run once, on the pool's
/// threads and on this one; returns when all are done.
pub(crate) fn run_jobs(jobs: Vec<Job>) {
    if jobs.len() < 2 {
        jobs.into_iter().for_each(|job| job());
        return;
    }
    let _wide = crate::timeline::span("work spread over threads");
    let n = jobs.len();
    let batch = spread(n, 1, jobs_run(jobs), first(), n - 1);
    batch.join();
}

/// The jobs as numbered pieces: each number is claimed once, so each job is
/// taken once.
fn jobs_run(jobs: Vec<Job>) -> Box<Run> {
    let slots: Vec<Mutex<Option<Job>>> = jobs.into_iter().map(|job| Mutex::new(Some(job))).collect();
    Box::new(move |lo, hi| {
        for slot in &slots[lo..hi] {
            let job = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
            if let Some(job) = job {
                job();
            }
        }
    })
}

/// `crate::shadow::copy_all_beside`'s jobs with the switch: queued, every
/// thread woken, not waited for; [`Batch::join`] waits (and helps).
pub(crate) fn beside(jobs: Vec<Job>) -> Arc<Batch> {
    let n = jobs.len();
    spread(n, 1, jobs_run(jobs), false, n)
}

/// `crate::shadow::wide_each` with the switch: `work(i)` for every `i < n`.
pub(crate) fn each(n: usize, work: Arc<dyn Fn(usize) + Send + Sync>) {
    if n == 0 {
        return;
    }
    if n == 1 {
        work(0);
        return;
    }
    let _wide = crate::timeline::span("work spread over threads");
    let share = threads() + 1;
    // At most what `wide_each` took at a time before.
    let most = (n / (share * 8)).clamp(1, 16);
    let batch = spread(n, most, Box::new(move |lo, hi| (lo..hi).for_each(|i| work(i))), first(), n - 1);
    batch.join();
}

/// `crate::shadow::wide_each_scoped` with the switch: `work(lo, hi)` for each
/// slice of `grain` numbers of `0..n`.
pub(crate) fn each_scoped<'a>(n: usize, grain: usize, work: &'a (dyn Fn(usize, usize) + Sync + 'a)) {
    let grain = grain.max(1);
    if n == 0 {
        return;
    }
    if n <= grain {
        work(0, n);
        return;
    }
    let slices = n.div_ceil(grain);
    // SAFETY: `join` returns only once every slice has run to its end (each
    // claimed once, `done` counted after it ran), no slice is run after all
    // are claimed, and a slice that panics aborts the process instead of
    // unwinding past this call: no thread uses `work` after it returns.
    let work = unsafe {
        std::mem::transmute::<&'a (dyn Fn(usize, usize) + Sync + 'a), &'static (dyn Fn(usize, usize) + Sync + 'static)>(work)
    };
    let run = Box::new(move |lo: usize, hi: usize| {
        let all = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            for slice in lo..hi {
                work(slice * grain, ((slice + 1) * grain).min(n));
            }
        }));
        if all.is_err() {
            std::process::abort();
        }
    });
    let _wide = crate::timeline::span("work spread over threads");
    let batch = spread(slices, 1, run, first(), slices - 1);
    batch.join();
}

/// [`C`] per frame over `frames` (and they start again), for a line.
pub(crate) fn line(frames: f64) -> String {
    let c: Vec<f64> = C.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64).collect();
    line_text(&c, frames)
}

fn line_text(c: &[f64], frames: f64) -> String {
    let per = |i: usize| c[i] / frames.max(1e-9);
    let pct = |a: f64, b: f64| if b > 0.0 { 100.0 * a / b } else { 0.0 };
    let all = c[PIECES] + c[BY_CALLER];
    format!(
        "the wide pool kept awake per frame (VICTORY_WIDE_HOT, {} us): {:.0} batches ({:.0} first in line), {:.0} pieces ({:.0}% run by the callers), \
         the first other thread began a batch {:.1} us after it was queued ({:.0} batches), {:.0} joins of its threads; \
         {:.0} sleeps, {:.0} wakes asked, {:.0} primes, {:.2} ms awake with nothing to do",
        hot_us(),
        per(BATCHES),
        per(FRONT),
        all / frames.max(1e-9),
        pct(c[BY_CALLER], all),
        if c[FIRSTS] > 0.0 { c[FIRST_NS] / c[FIRSTS] / 1e3 } else { 0.0 },
        per(FIRSTS),
        per(JOINED),
        per(SLEEPS),
        per(WAKES),
        per(PRIMES),
        per(SPUN_NS) / 1e6,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;
    use std::time::Duration;

    #[test]
    fn the_hot_time_is_300_us_unless_given_and_bounded() {
        assert_eq!(parse_us(None), 300);
        assert_eq!(parse_us(Some("x")), 300);
        assert_eq!(parse_us(Some(" 50 ")), 50);
        assert_eq!(parse_us(Some("0")), 0);
        assert_eq!(parse_us(Some("99999")), 5000);
    }

    #[test]
    fn claims_shrink_to_single_pieces_at_the_end() {
        assert_eq!(claim_size(1000, 7, 16), 16);
        assert_eq!(claim_size(100, 7, 16), 7);
        assert_eq!(claim_size(13, 7, 16), 1);
        assert_eq!(claim_size(1, 7, 16), 1);
        assert_eq!(claim_size(0, 7, 16), 1);
        assert_eq!(claim_size(1000, 7, 1), 1);
    }

    #[test]
    fn every_number_is_run_exactly_once() {
        for n in [0usize, 1, 2, 3, 7, 8, 63, 1000, 4097] {
            let hits: Arc<Vec<AtomicU32>> = Arc::new((0..n).map(|_| AtomicU32::new(0)).collect());
            let seen = hits.clone();
            each(n, Arc::new(move |i| {
                seen[i].fetch_add(1, Ordering::Relaxed);
            }));
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1), "n = {n}");
        }
    }

    #[test]
    fn every_job_and_slice_is_run_exactly_once() {
        let hits: Arc<Vec<AtomicU32>> = Arc::new((0..50).map(|_| AtomicU32::new(0)).collect());
        let jobs: Vec<Job> = (0..50)
            .map(|i| {
                let hits = hits.clone();
                Box::new(move || {
                    hits[i].fetch_add(1, Ordering::Relaxed);
                }) as Job
            })
            .collect();
        run_jobs(jobs);
        assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
        let mut marks = vec![0u8; 1001];
        let cells: Vec<AtomicU32> = (0..1001).map(|_| AtomicU32::new(0)).collect();
        each_scoped(1001, 10, &|lo, hi| {
            for c in &cells[lo..hi] {
                c.fetch_add(1, Ordering::Relaxed);
            }
        });
        for (m, c) in marks.iter_mut().zip(&cells) {
            *m = c.load(Ordering::Relaxed) as u8;
        }
        assert!(marks.iter().all(|&m| m == 1));
    }

    #[test]
    fn nested_calls_and_copies_beside_finish() {
        let total = Arc::new(AtomicU32::new(0));
        let outer = total.clone();
        each(8, Arc::new(move |_| {
            let inner = outer.clone();
            each(16, Arc::new(move |_| {
                inner.fetch_add(1, Ordering::Relaxed);
            }));
        }));
        assert_eq!(total.load(Ordering::Relaxed), 128);
        let src: Vec<u8> = (0..(4 << 20)).map(|i| i as u8).collect();
        let mut dst = vec![0u8; src.len()];
        let (s, d) = (src.as_ptr() as usize, dst.as_mut_ptr() as usize);
        let jobs: Vec<Job> = (0..4)
            .map(|k| {
                Box::new(move || {
                    let at = k << 20;
                    // SAFETY: a quarter of each buffer, both alive until joined below.
                    unsafe { std::ptr::copy_nonoverlapping((s + at) as *const u8, (d + at) as *mut u8, 1 << 20) };
                }) as Job
            })
            .collect();
        let batch = beside(jobs);
        batch.join();
        assert!(src == dst);
    }

    #[test]
    fn a_primed_pool_begins_a_batch_soon() {
        prime_pool();
        std::thread::sleep(Duration::from_millis(2));
        prime_pool();
        // The threads are awake: some other thread runs some of 64 pieces of ~20 us.
        let me = std::thread::current().id();
        let others = Arc::new(AtomicU32::new(0));
        let o = others.clone();
        each(64, Arc::new(move |_| {
            if std::thread::current().id() != me {
                o.fetch_add(1, Ordering::Relaxed);
            }
            let at = Instant::now();
            while at.elapsed() < Duration::from_micros(20) {
                std::hint::spin_loop();
            }
        }));
        assert!(others.load(Ordering::Relaxed) > 0);
    }

    #[test]
    fn the_line_reads() {
        let mut c = vec![0.0; C.len()];
        c[BATCHES] = 100.0;
        c[PIECES] = 300.0;
        c[BY_CALLER] = 100.0;
        c[FIRSTS] = 50.0;
        c[FIRST_NS] = 50.0 * 4000.0;
        let line = line_text(&c, 2.0);
        assert!(line.contains("50 batches"), "{line}");
        assert!(line.contains("200 pieces (25% run by the callers)"), "{line}");
        assert!(line.contains("4.0 us after"), "{line}");
    }

    /// Spins `us` microseconds: a piece of work of that length.
    fn busy(us: u64) {
        let at = Instant::now();
        while at.elapsed() < Duration::from_micros(us) {
            std::hint::spin_loop();
        }
    }

    /// Mean wall time of `calls` calls of `call`, each after `gap_us` of the
    /// caller's own work (`before`: run at the start of that gap, as a refresh
    /// call's prime is).
    fn time(calls: usize, gap_us: u64, before: &dyn Fn(), call: &dyn Fn()) -> f64 {
        let mut sum = 0.0;
        for _ in 0..calls {
            before();
            busy(gap_us);
            let at = Instant::now();
            call();
            sum += at.elapsed().as_secs_f64() * 1e6;
        }
        sum / calls as f64
    }

    /// The old pool against this one: dispatch and join of tiny calls, and of
    /// flush-like calls (24 pieces of 20 us: 480 us of work, ~70 us on 7
    /// threads), after the caller's own work between calls.
    #[test]
    #[ignore]
    fn dispatch_and_join_latency() {
        let noop = || {};
        let calls = 300;
        // Warm both pools.
        crate::shadow::wide_each(64, |_| busy(5));
        each(64, Arc::new(|_| busy(5)));
        for (gap, label) in [(2000u64, "2 ms apart (threads asleep)"), (150, "150 us apart"), (20, "20 us apart")] {
            let old_tiny = time(calls, gap, &noop, &|| crate::shadow::wide_each(7, |_| {}));
            let old_flush = time(calls, gap, &noop, &|| crate::shadow::wide_each(24, |_| busy(20)));
            let hot_tiny = time(calls, gap, &noop, &|| each(7, Arc::new(|_| {})));
            let hot_flush = time(calls, gap, &noop, &|| each(24, Arc::new(|_| busy(20))));
            let primed_flush = time(calls, gap, &prime_pool, &|| each(24, Arc::new(|_| busy(20))));
            println!(
                "{label}: tiny call (7 empty pieces) old {old_tiny:.1} us, hot {hot_tiny:.1} us; \
                 flush (24 x 20 us) old {old_flush:.1} us, hot {hot_flush:.1} us, hot primed at the gap's start {primed_flush:.1} us"
            );
        }
        // Many small pieces of uneven length (as refreshes are): 200 pieces, every 16th of 200 us.
        let uneven = |i: usize| busy(if i % 16 == 0 { 200 } else { 10 });
        let old = time(100, 300, &noop, &|| crate::shadow::wide_each(200, uneven));
        let hot = time(100, 300, &prime_pool, &|| each(200, Arc::new(uneven)));
        println!("uneven flush (200 pieces, 5.4 ms of work): old {old:.0} us, hot primed {hot:.0} us (ideal on 7: {:.0} us)", 5400.0 / 7.0);
        // Every logical processor busy beside (as in a frame: the title's
        // threads, the landing pools, the driver): threads that load the
        // processor in bursts of 1 ms with 1 ms off.
        let stop = Arc::new(AtomicBool::new(false));
        let load: Vec<_> = (0..std::thread::available_parallelism().map_or(8, |n| n.get()))
            .map(|_| {
                let stop = stop.clone();
                std::thread::spawn(move || {
                    while !stop.load(Ordering::Relaxed) {
                        busy(1000);
                        std::thread::sleep(Duration::from_millis(1));
                    }
                })
            })
            .collect();
        let old_flush = time(calls, 150, &noop, &|| crate::shadow::wide_each(24, |_| busy(20)));
        let hot_flush = time(calls, 150, &prime_pool, &|| each(24, Arc::new(|_| busy(20))));
        let old = time(100, 300, &noop, &|| crate::shadow::wide_each(200, uneven));
        let hot = time(100, 300, &prime_pool, &|| each(200, Arc::new(uneven)));
        stop.store(true, Ordering::Relaxed);
        load.into_iter().for_each(|t| t.join().unwrap());
        println!(
            "under load (every processor busy half the time): flush (24 x 20 us, 150 us apart) old {old_flush:.1} us, hot primed {hot_flush:.1} us; \
             uneven flush old {old:.0} us, hot primed {hot:.0} us"
        );
        println!("{}", line(1.0));
    }
}
