//! The refreshes' time split, in every build, with the submit clock's lines
//! (`VICTORY_SUBMIT_CLOCK`; `VICTORY_REFRESH_SPLIT=0` leaves this one out).
//!
//! The clock says how long a frame's "refreshes ahead" stage takes (11-14 ms
//! of the submitting thread), not what of it is copying. This splits the
//! wall time of each refresh call of a [`super::Batch`] (`refresh_spans`,
//! `refresh_ahead`, `flush`, `flush_one`) in the parts it goes through:
//! sifting out what copies nothing (stamps, the journal's quick answers),
//! asking the write watch ahead, the copying itself (on the threads or not),
//! the textures' refresh (hash and detile of their staging), and what is
//! left over (the calls' own bookkeeping). Inside the copying, the threads'
//! own time: in the refreshes (`Batch::update`), of it the bytes moved
//! (`Shadow::take_all`, the rest being the journal and the pages' notes),
//! the textures, and the sifting done on the threads; how many threads were
//! busy and how far the busiest was from the mean.
//!
//! A second line says where the bytes' time goes ([`Shadow::take_all`]):
//! on one thread or on the pool (its wall, its threads' own time, their
//! imbalance), by range size, and which way title memory was read (straight
//! from its mapping, or through the kernel), with the ranges a read failed on
//! and that went the slow way.
//!
//! Cheap: a clock reading around each phase of a call, the one around each
//! refresh `Batch::update` takes already, one more around each
//! `take_all` that copies; per range only a count, and one range in
//! [`SAMPLE`] timed. Counters are in sets of their own per thread.
//!
//! From zortos293/XSEmu ed58ff898d, f518cc9be1, 550e6de709, 4027f63cb9,
//! de68b95d72, 88c006ea0b, a87bdabd8f and 94c222e1c9 (the counters): the
//! refreshes' figure split four ways in wall time, the fallbacks counted
//! once where they begin, the copies by range size and on the pool.
//!
//! [`Shadow::take_all`]: crate::shadow::Shadow

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

/// Whether the split is counted (and printed).
pub(crate) fn on() -> bool {
    crate::toggled!("VICTORY_SUBMIT_CLOCK") && crate::toggled!("VICTORY_REFRESH_SPLIT")
}

/// Where a refresh call is in the submission: in front of the steps, the
/// last refreshes, among the steps (before a write, a range given to
/// shaders), outside a submission's clock.
const GROUPS: usize = 4;
const GROUP_NAMES: [&str; GROUPS] = ["ahead", "last", "among the steps", "elsewhere"];
const AHEAD: usize = 0;
const LAST: usize = 1;
const STEPS: usize = 2;
const NONE: usize = 3;

/// One range in this many is timed on one thread (a copy of a few KiB is
/// some hundreds of nanoseconds: a clock reading each would be several %).
const SAMPLE: u32 = 16;

// The wall-time parts of a call, on the thread that makes it (per group).
const W_ALL: usize = 0;
const W_SIFT: usize = 1;
const W_ASK: usize = 2;
const W_POOL: usize = 3;
const W_TEX: usize = 4;
const W_CALLS: usize = 5;
/// Of the copying phases: the busiest thread's own time, all threads', the
/// threads that had any, the phases.
const W_P_MAX: usize = 6;
const W_P_BUSY: usize = 7;
const W_P_THREADS: usize = 8;
const W_P_CALLS: usize = 9;
/// Of the copying phases: the calling thread's wait for the pool's threads
/// (its queue empty, jobs others had begun: `crate::shadow::waited_here`).
const W_P_WAIT: usize = 10;
const W_COUNTS: usize = 11;

static WALL: [[AtomicU64; W_COUNTS]; GROUPS] = [const { [const { AtomicU64::new(0) }; W_COUNTS] }; GROUPS];

// The threads' own time and the bytes, per group (index + group * T_COUNTS).
const T_UPDATE: usize = 0;
const T_TAKE: usize = 1;
const T_TEX: usize = 2;
const T_SIFT: usize = 3;
const T_BYTES: usize = 4;
const T_RUNS: usize = 5;
const T_COUNTS: usize = 6;
// For all groups.
/// A thread's own time in a copying phase (refreshes, textures, sifting).
const BUSY: usize = GROUPS * T_COUNTS;
/// Title memory read straight from its mapping, through the kernel; the
/// ranges a read failed on and that went the slow way (counted once each).
const DIRECT: usize = BUSY + 1;
const KERNEL: usize = BUSY + 2;
const FELL: usize = BUSY + 3;
/// `take_all` on one thread: bytes, ns; on the pool: bytes, wall ns, the
/// threads' own ns, the busiest's, the threads, the pools.
const ONE_BYTES: usize = BUSY + 4;
const ONE_NS: usize = BUSY + 5;
const POOL_BYTES: usize = BUSY + 6;
const POOL_WALL: usize = BUSY + 7;
const POOL_NS: usize = BUSY + 8;
const POOL_MAX: usize = BUSY + 9;
const POOL_THREADS: usize = BUSY + 10;
const POOL_CALLS: usize = BUSY + 11;
/// Ranges by size (to 4 KiB, 16, 64, larger): a count, their bytes, and of
/// those timed their bytes and ns.
const SIZES: usize = BUSY + 12;
const SIZE_COUNTS: usize = 4;
const BUCKETS: usize = 4;
const COUNTERS: usize = SIZES + BUCKETS * SIZE_COUNTS;

/// One thread's set of counters, in lines of its own.
#[repr(align(128))]
struct Bank([AtomicU64; COUNTERS]);

const BANKS: usize = 64;
static BANK: [Bank; BANKS] = [const { Bank([const { AtomicU64::new(0) }; COUNTERS]) }; BANKS];

/// This thread's set.
#[inline]
fn bank() -> usize {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    thread_local!(static MINE: Cell<usize> = const { Cell::new(usize::MAX) });
    MINE.try_with(|mine| {
        if mine.get() == usize::MAX {
            mine.set(NEXT.fetch_add(1, Relaxed) % BANKS);
        }
        mine.get()
    })
    .unwrap_or(0)
}

#[inline]
fn add(i: usize, n: u64) {
    BANK[bank()].0[i].fetch_add(n, Relaxed);
}

/// The group of the call being made (read by the threads it wakes).
static CURRENT: AtomicUsize = AtomicUsize::new(NONE);

#[inline]
fn group() -> usize {
    CURRENT.load(Relaxed).min(NONE)
}

thread_local! {
    /// Calls this thread is inside of (the outermost one counts).
    static DEPTH: Cell<u32> = const { Cell::new(0) };
}

fn ns(at: Instant) -> u64 {
    at.elapsed().as_nanos() as u64
}

/// One refresh call, timed in all: dropped, its wall time is counted.
pub(super) struct Call(Option<(Instant, usize)>);

impl Call {
    pub(super) fn begin() -> Call {
        // A refresh call spreads its copies over the wide pool soon: its
        // threads are woken now (`VICTORY_WIDE_HOT`; nothing without it).
        crate::widehot::prime();
        if !on() || DEPTH.with(|d| d.replace(d.get() + 1)) != 0 {
            return Call(None);
        }
        let group = match super::clock::stage() {
            Some(super::clock::AHEAD_PLAN | super::clock::AHEAD) => AHEAD,
            Some(super::clock::LAST) => LAST,
            Some(_) => STEPS,
            None => NONE,
        };
        CURRENT.store(group, Relaxed);
        Call(Some((Instant::now(), group)))
    }
}

impl Drop for Call {
    fn drop(&mut self) {
        if !on() {
            return;
        }
        DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
        if let Some((at, group)) = self.0 {
            WALL[group][W_ALL].fetch_add(ns(at), Relaxed);
            WALL[group][W_CALLS].fetch_add(1, Relaxed);
            CURRENT.store(NONE, Relaxed);
        }
    }
}

/// A phase of a call (sifting, asking ahead, textures): dropped, its wall
/// time is counted.
pub(super) struct Phase(Option<(Instant, usize, usize)>);

pub(super) const SIFT: usize = W_SIFT;
pub(super) const ASK: usize = W_ASK;
pub(super) const TEXTURES: usize = W_TEX;

/// Phase `what` of the call being made begins.
pub(super) fn phase(what: usize) -> Phase {
    Phase(on().then(|| (Instant::now(), group(), what)))
}

impl Drop for Phase {
    fn drop(&mut self) {
        if let Some((at, group, what)) = self.0 {
            WALL[group][what].fetch_add(ns(at), Relaxed);
        }
    }
}

/// The copying phase of a call: its wall time, and from the threads' sets
/// how many threads it kept busy and the busiest's time.
pub(super) struct Pool(Option<(Instant, usize, Box<[u64; BANKS]>, u64)>);

/// The copying phase of the call being made begins.
pub(super) fn pool() -> Pool {
    Pool(on().then(|| (Instant::now(), group(), Box::new(busy_now()), crate::shadow::waited_here())))
}

fn busy_now() -> [u64; BANKS] {
    std::array::from_fn(|b| BANK[b].0[BUSY].load(Relaxed))
}

impl Drop for Pool {
    fn drop(&mut self) {
        let Some((at, group, before, waited)) = self.0.take() else {
            return;
        };
        let wall = ns(at);
        // (Dropped on the thread that began it: the calling thread's wait.)
        let waited = crate::shadow::waited_here().saturating_sub(waited).min(wall);
        let after = busy_now();
        let (mut max, mut sum, mut threads) = (0u64, 0u64, 0u64);
        for (a, b) in after.iter().zip(before.iter()) {
            let d = a.saturating_sub(*b);
            if d != 0 {
                max = max.max(d);
                sum += d;
                threads += 1;
            }
        }
        let w = &WALL[group];
        w[W_POOL].fetch_add(wall, Relaxed);
        w[W_P_MAX].fetch_add(max, Relaxed);
        w[W_P_BUSY].fetch_add(sum, Relaxed);
        w[W_P_THREADS].fetch_add(threads, Relaxed);
        w[W_P_CALLS].fetch_add(1, Relaxed);
        w[W_P_WAIT].fetch_add(waited, Relaxed);
    }
}

/// A refresh (`Batch::update`) took `nanos` and copied `bytes`.
#[inline]
pub(crate) fn updated(nanos: u64, bytes: usize) {
    if on() {
        let g = group() * T_COUNTS;
        let b = &BANK[bank()].0;
        b[g + T_UPDATE].fetch_add(nanos, Relaxed);
        b[g + T_BYTES].fetch_add(bytes as u64, Relaxed);
        b[BUSY].fetch_add(nanos, Relaxed);
    }
}

/// A clock reading for a texture refreshed on the threads.
#[inline]
pub(super) fn texture_begins() -> Option<Instant> {
    on().then(Instant::now)
}

/// A texture refreshed on the threads, begun at `at`.
#[inline]
pub(super) fn textured(at: Option<Instant>) {
    if let Some(at) = at {
        let nanos = ns(at);
        add(group() * T_COUNTS + T_TEX, nanos);
        add(BUSY, nanos);
    }
}

thread_local! {
    static TURN: Cell<u32> = const { Cell::new(0) };
}

/// A clock reading one time in [`SAMPLE`] on this thread.
#[inline]
pub(crate) fn sample() -> Option<Instant> {
    if !on() {
        return None;
    }
    let turn = TURN.with(|t| {
        let n = t.get().wrapping_add(1);
        t.set(n);
        n
    });
    (turn % SAMPLE == 0).then(Instant::now)
}

/// A look whether a refresh copies nothing, on the threads, timed at `at` if
/// it was sampled ([`sample`]): counted as [`SAMPLE`] of them.
#[inline]
pub(super) fn sifted(at: Option<Instant>) {
    if let Some(at) = at {
        let nanos = ns(at) * u64::from(SAMPLE);
        add(group() * T_COUNTS + T_SIFT, nanos);
        add(BUSY, nanos);
    }
}

/// Title memory of `len` bytes was read straight from its mapping.
#[inline]
pub(crate) fn read_direct(len: usize) {
    if on() {
        add(DIRECT, len as u64);
    }
}

/// Title memory of `len` bytes was read through the kernel.
#[inline]
pub(crate) fn read_kernel(len: usize) {
    if on() {
        add(KERNEL, len as u64);
    }
}

/// The first read of a range failed: it goes the slow way.
#[inline]
pub(crate) fn fell_back() {
    if on() {
        add(FELL, 1);
    }
}

fn bucket(bytes: usize) -> usize {
    const LIMITS: [usize; BUCKETS] = [4 << 10, 16 << 10, 64 << 10, usize::MAX];
    LIMITS.iter().position(|&limit| bytes <= limit).unwrap_or(BUCKETS - 1)
}

/// One range of `bytes` copied by `take_all`, timed at `at` if sampled.
#[inline]
pub(crate) fn run(bytes: usize, at: Option<Instant>) {
    if !on() {
        return;
    }
    let b = &BANK[bank()].0;
    let s = SIZES + bucket(bytes) * SIZE_COUNTS;
    b[s].fetch_add(1, Relaxed);
    b[s + 1].fetch_add(bytes as u64, Relaxed);
    if let Some(at) = at {
        b[s + 2].fetch_add(bytes as u64, Relaxed);
        b[s + 3].fetch_add(ns(at), Relaxed);
    }
}

/// A clock reading for a `take_all`.
#[inline]
pub(crate) fn take_begins() -> Option<Instant> {
    on().then(Instant::now)
}

/// A `take_all` begun at `at` copied `bytes` in `runs` ranges on one thread.
pub(crate) fn took_one(at: Option<Instant>, bytes: usize, runs: usize) {
    let Some(at) = at else {
        return;
    };
    let nanos = ns(at);
    let b = &BANK[bank()].0;
    let g = group() * T_COUNTS;
    b[g + T_TAKE].fetch_add(nanos, Relaxed);
    b[g + T_RUNS].fetch_add(runs as u64, Relaxed);
    b[ONE_BYTES].fetch_add(bytes as u64, Relaxed);
    b[ONE_NS].fetch_add(nanos, Relaxed);
}

/// The threads' own time of one `take_all` on the pool, by thread set.
pub(crate) struct Threads([AtomicU64; BANKS]);

/// For a `take_all` on the pool: where its threads count their time.
pub(crate) fn threads() -> Option<std::sync::Arc<Threads>> {
    on().then(|| std::sync::Arc::new(Threads([const { AtomicU64::new(0) }; BANKS])))
}

impl Threads {
    /// A part of `bytes` copied on this thread, begun at `at`.
    pub(crate) fn part(&self, bytes: usize, at: Instant) {
        let nanos = ns(at);
        self.0[bank()].fetch_add(nanos, Relaxed);
        let b = &BANK[bank()].0;
        let s = SIZES + bucket(bytes) * SIZE_COUNTS;
        b[s].fetch_add(1, Relaxed);
        b[s + 1].fetch_add(bytes as u64, Relaxed);
        b[s + 2].fetch_add(bytes as u64, Relaxed);
        b[s + 3].fetch_add(nanos, Relaxed);
    }
}

/// A `take_all` begun at `at` copied `bytes` in `runs` ranges on the pool,
/// its threads' time in `threads`.
pub(crate) fn took_pool(at: Option<Instant>, bytes: usize, runs: usize, threads: Option<std::sync::Arc<Threads>>) {
    let (Some(at), Some(threads)) = (at, threads) else {
        return;
    };
    let wall = ns(at);
    let (mut max, mut sum, mut n) = (0u64, 0u64, 0u64);
    for t in &threads.0 {
        let d = t.load(Relaxed);
        if d != 0 {
            max = max.max(d);
            sum += d;
            n += 1;
        }
    }
    let b = &BANK[bank()].0;
    let g = group() * T_COUNTS;
    b[g + T_TAKE].fetch_add(wall, Relaxed);
    b[g + T_RUNS].fetch_add(runs as u64, Relaxed);
    b[POOL_BYTES].fetch_add(bytes as u64, Relaxed);
    b[POOL_WALL].fetch_add(wall, Relaxed);
    b[POOL_NS].fetch_add(sum, Relaxed);
    b[POOL_MAX].fetch_add(max, Relaxed);
    b[POOL_THREADS].fetch_add(n, Relaxed);
    b[POOL_CALLS].fetch_add(1, Relaxed);
}

/// What was counted, per frame: the wall parts per group (ms, or counts),
/// the threads' sets (ms, bytes, counts as counted).
struct Taken {
    wall: [[f64; W_COUNTS]; GROUPS],
    banks: [f64; COUNTERS],
}

fn take(frames: f64) -> Option<Taken> {
    let mut wall = [[0.0; W_COUNTS]; GROUPS];
    let mut any = false;
    for (g, row) in WALL.iter().enumerate() {
        for (i, n) in row.iter().enumerate() {
            let n = n.swap(0, Relaxed);
            any |= n != 0;
            wall[g][i] = n as f64 / frames;
        }
    }
    let mut banks = [0.0; COUNTERS];
    for (i, total) in banks.iter_mut().enumerate() {
        let n: u64 = BANK.iter().map(|b| b.0[i].swap(0, Relaxed)).sum();
        any |= n != 0;
        *total = n as f64 / frames;
    }
    (any && frames > 0.0).then_some(Taken { wall, banks })
}

/// The text of the split's line for one group, `stage` the clock's figure
/// for the stage the group is (ms per frame).
fn group_text(t: &Taken, g: usize, stage: Option<f64>) -> Option<String> {
    let w = &t.wall[g];
    let ms = |i: usize| w[i] / 1e6;
    if w[W_ALL] <= 0.0 {
        return None;
    }
    let (all, sift, ask, pool, tex) = (ms(W_ALL), ms(W_SIFT), ms(W_ASK), ms(W_POOL), ms(W_TEX));
    let rest = (all - sift - ask - pool - tex).max(0.0);
    let b = |i: usize| t.banks[g * T_COUNTS + i];
    let (update, take, threads_tex, threads_sift) = (b(T_UPDATE) / 1e6, b(T_TAKE) / 1e6, b(T_TEX) / 1e6, b(T_SIFT) / 1e6);
    let busy = if w[W_POOL] > 0.0 { w[W_P_BUSY] / w[W_POOL] } else { 0.0 };
    // The busiest thread of each phase against the mean of its threads,
    // summed over the phases.
    let imbalance = if w[W_P_BUSY] > 0.0 && w[W_P_THREADS] > 0.0 { w[W_P_MAX] / (w[W_P_BUSY] * w[W_P_CALLS] / w[W_P_THREADS]) } else { 0.0 };
    let stage = stage.map(|s| format!(" (the clock's stage {s:.2})")).unwrap_or_default();
    Some(format!(
        "{name} {all:.2} in {calls:.1} calls{stage}: sifting {sift:.2}, asking ahead {ask:.2}, copying {pool:.2} (the threads' own: refreshes {update:.2}, \
         of them bytes moved {take:.2} and the journal and pages' notes {notes:.2}; textures {threads_tex:.2}; sifting ~{threads_sift:.2}; \
         {busy:.1} threads busy, the busiest {imbalance:.2}x the mean), textures {tex:.2}, bookkeeping {rest:.2}; {mb:.1} MB in {runs:.0} ranges",
        name = GROUP_NAMES[g],
        calls = w[W_CALLS],
        notes = (update - take).max(0.0),
        mb = b(T_BYTES) / 1e6,
        runs = b(T_RUNS),
    ))
}

/// The text of the line that says, of each group's copying phase, what the
/// calling thread (the submitting one, for the refreshes ahead) did: worked
/// (its own refreshes, textures, sifting, and other callers' jobs it ran in
/// its joins) or stood waiting for jobs the pool's threads had begun.
fn caller_text(t: &Taken) -> Option<String> {
    let parts: Vec<String> = (0..GROUPS)
        .filter(|&g| t.wall[g][W_POOL] > 0.0)
        .map(|g| {
            let w = &t.wall[g];
            let (pool, wait) = (w[W_POOL] / 1e6, (w[W_P_WAIT] / 1e6).min(w[W_POOL] / 1e6));
            format!("{} {pool:.2} ms, of it {:.2} working and {wait:.2} waiting for the pool's threads", GROUP_NAMES[g], pool - wait)
        })
        .collect();
    (!parts.is_empty()).then(|| format!("the refreshes' copying on the calling thread per frame (VICTORY_REFRESH_SPLIT): {}", parts.join("; ")))
}

/// The text of the copies' line.
fn copies_text(t: &Taken) -> Option<String> {
    let c = &t.banks;
    let rate = |bytes: f64, ns: f64| if ns > 0.0 { bytes / ns } else { 0.0 };
    let (one, one_ns) = (c[ONE_BYTES], c[ONE_NS]);
    let (pool, wall, pool_ns, max, threads, calls) = (c[POOL_BYTES], c[POOL_WALL], c[POOL_NS], c[POOL_MAX], c[POOL_THREADS], c[POOL_CALLS]);
    if one + pool + c[DIRECT] + c[KERNEL] + c[FELL] <= 0.0 {
        return None;
    }
    // The busiest thread of a pool against its threads' mean, over the pools.
    let imbalance = if pool_ns > 0.0 && threads > 0.0 { max / (pool_ns * calls / threads) } else { 0.0 };
    let mut by = String::new();
    for (k, limit) in ["to 4 KiB", "to 16 KiB", "to 64 KiB", "larger"].iter().enumerate() {
        let s = SIZES + k * SIZE_COUNTS;
        let (count, bytes, timed, timed_ns) = (c[s], c[s + 1], c[s + 2], c[s + 3]);
        if count > 0.0 {
            by.push_str(&format!(", {limit} {count:.0} of {:.1} KiB at {:.1} GB/s", bytes / count / 1024.0, rate(timed, timed_ns)));
        }
    }
    Some(format!(
        "the refreshes' bytes per frame (VICTORY_REFRESH_SPLIT): on one thread {:.1} MB in {:.2} ms ({:.1} GB/s); on the pool {:.1} MB in {:.2} ms of wall \
         over {calls:.1} pools, {:.2} ms of the threads' own ({:.1} GB/s the pool, {:.1} GB/s a thread, {:.1} threads busy, the busiest {imbalance:.2}x the mean); \
         by range size{by}; title memory read, every caller: {:.1} MB straight from its mapping, {:.1} MB through the kernel, {:.0} ranges a read failed on \
         and that went the slow way (VICTORY_SAFE_COPY is {})",
        one / 1e6,
        one_ns / 1e6,
        rate(one, one_ns),
        pool / 1e6,
        wall / 1e6,
        pool_ns / 1e6,
        rate(pool, wall),
        rate(pool, pool_ns),
        if wall > 0.0 { pool_ns / wall } else { 0.0 },
        c[DIRECT] / 1e6,
        c[KERNEL] / 1e6,
        c[FELL],
        if crate::safecopy::on() { "on" } else { "off" },
    ))
}

/// The split's lines, with the clock's: `stages` the clock's "refreshes
/// ahead" and "the last refreshes" (ms per frame), when it timed any.
pub(super) fn line(frames: f64, stages: Option<(f64, f64)>) {
    if !on() || frames <= 0.0 {
        return;
    }
    let Some(t) = take(frames) else {
        return;
    };
    let parts: Vec<String> = (0..GROUPS)
        .filter_map(|g| {
            let stage = match g {
                AHEAD => stages.map(|s| s.0),
                LAST => stages.map(|s| s.1),
                _ => None,
            };
            group_text(&t, g, stage)
        })
        .collect();
    if !parts.is_empty() {
        tracing::info!("the refreshes split, ms per frame (VICTORY_SUBMIT_CLOCK, VICTORY_REFRESH_SPLIT): {}", parts.join("; "));
    }
    if let Some(copies) = copies_text(&t) {
        tracing::info!("{copies}");
    }
    if let Some(caller) = caller_text(&t) {
        tracing::info!("{caller}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty() -> Taken {
        Taken { wall: [[0.0; W_COUNTS]; GROUPS], banks: [0.0; COUNTERS] }
    }

    #[test]
    fn the_parts_add_up_to_the_call() {
        let mut t = empty();
        let w = &mut t.wall[AHEAD];
        w[W_ALL] = 12.0e6;
        w[W_CALLS] = 40.0;
        w[W_SIFT] = 1.0e6;
        w[W_ASK] = 0.5e6;
        w[W_POOL] = 8.0e6;
        w[W_P_BUSY] = 24.0e6;
        w[W_P_THREADS] = 4.0;
        w[W_P_MAX] = 9.0e6;
        w[W_P_CALLS] = 1.0;
        t.banks[AHEAD * T_COUNTS + T_UPDATE] = 20.0e6;
        t.banks[AHEAD * T_COUNTS + T_TAKE] = 15.0e6;
        t.banks[AHEAD * T_COUNTS + T_BYTES] = 44.7e6;
        t.banks[AHEAD * T_COUNTS + T_RUNS] = 900.0;
        let line = group_text(&t, AHEAD, Some(12.5)).expect("a call");
        assert!(line.starts_with("ahead 12.00 in 40.0 calls (the clock's stage 12.50)"), "{line}");
        assert!(line.contains("sifting 1.00, asking ahead 0.50, copying 8.00"), "{line}");
        assert!(line.contains("refreshes 20.00, of them bytes moved 15.00 and the journal and pages' notes 5.00"), "{line}");
        assert!(line.contains("3.0 threads busy, the busiest 1.50x the mean"), "{line}");
        assert!(line.contains("bookkeeping 2.50"), "{line}");
        assert!(line.contains("44.7 MB in 900 ranges"), "{line}");
        assert!(group_text(&t, LAST, None).is_none());
        t.wall[AHEAD][W_P_WAIT] = 2.5e6;
        let caller = caller_text(&t).expect("a copying phase");
        assert!(caller.ends_with("ahead 8.00 ms, of it 5.50 working and 2.50 waiting for the pool's threads"), "{caller}");
    }

    #[test]
    fn the_copies_line_rates_the_sizes_by_what_was_timed() {
        let mut t = empty();
        assert!(copies_text(&t).is_none());
        t.banks[ONE_BYTES] = 10e6;
        t.banks[ONE_NS] = 2e6;
        t.banks[POOL_BYTES] = 30e6;
        t.banks[POOL_WALL] = 3e6;
        t.banks[POOL_NS] = 12e6;
        t.banks[POOL_THREADS] = 8.0;
        t.banks[POOL_MAX] = 3e6;
        t.banks[POOL_CALLS] = 2.0;
        t.banks[SIZES] = 100.0;
        t.banks[SIZES + 1] = 100.0 * 4096.0;
        t.banks[SIZES + 2] = 8192.0;
        t.banks[SIZES + 3] = 4096.0;
        t.banks[DIRECT] = 40e6;
        t.banks[FELL] = 2.0;
        let line = copies_text(&t).expect("copies");
        assert!(line.contains("on one thread 10.0 MB in 2.00 ms (5.0 GB/s)"), "{line}");
        assert!(line.contains("30.0 MB in 3.00 ms of wall over 2.0 pools, 12.00 ms"), "{line}");
        assert!(line.contains("(10.0 GB/s the pool, 2.5 GB/s a thread, 4.0 threads busy, the busiest 1.00x the mean)"), "{line}");
        assert!(line.contains("to 4 KiB 100 of 4.0 KiB at 2.0 GB/s"), "{line}");
        assert!(line.contains("40.0 MB straight from its mapping, 0.0 MB through the kernel, 2 ranges"), "{line}");
        assert_eq!(bucket(4096), 0);
        assert_eq!(bucket(4097), 1);
        assert_eq!(bucket(1 << 20), 3);
    }
}
