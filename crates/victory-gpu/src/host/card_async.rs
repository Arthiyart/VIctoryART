//! A published submission's take of what changed of the copies in the
//! card's memory, finished beside the submitting thread
//! (`VICTORY_CARD_TAKE_ASYNC=1` or `2`; off by default, [`level`]).
//!
//! From Kiloutre/kilo-nvidia bdba3fbec1, 509f3bbea1, 02c2436af5, 78064643bb
//! and c1ab1dec7d (Kiloutre, GPL-3.0; `VICTORY_CARD_COPY_ASYNC=2`), adapted.
//! There a taking thread runs `send::take` and a recording thread records the
//! upload list and runs it on a second queue between two fences, and at 2 the
//! compare is recorded there too: a submission's card copies on the
//! submitting thread went from 11.3 to 6.2 ms a frame, about -1.5 ms a frame
//! (ABBA 4/4). Here, with `VICTORY_SUBMIT_SPLIT` (the default), the thread
//! that sends a published submission records its upload list and its compare
//! already, on the drawing queue, in the submission's place: no second queue
//! and no fences are needed (nor wanted: a high-priority queue fenced against
//! a hung drawing queue can keep the RX 9070 XT from recovering, vesper
//! 5e16afcd7c). What was left on the submitting thread of the stage "copies
//! in the card's memory" is the taking (`Host::card_take`, 0.66 ms a frame
//! in game) and the wait for its long copies (`Own::settle`, "waiting for the
//! copies taken beside", 0.86 ms). This moves what of those only reads the
//! CPU sides off the submitting thread:
//!
//! - 1: the long copies of the take (begun on the kept threads, as before)
//!   are not waited for by the submitting thread right after the take. The
//!   thread that sends the submission waits for them before its list is
//!   closed, as it does already (`Host::card_record`), so the card never
//!   reads the memory before the bytes are in it.
//! - 2: as 1, and the words' pairs (the scatter, on the submitting thread
//!   and the threads under it before) and the long copies are made by a
//!   thread of their own (`victory-card-take`), handed over once the take is
//!   laid out and its memory made on the submitting thread (so a take that
//!   finds no memory still falls back where it did, at once).
//!
//! # Why it is exact
//!
//! What the take reads (the dirty ranges of the CPU sides, numbered under the
//! order of the queue on the submitting thread as before) must be read before
//! anything writes those CPU sides again. On the submitting thread that is:
//! the copies at their place in the lists (`Shadow::placed_copy`, right after
//! the take), and the next submission (its steps, sweep, refreshes, the
//! title's bytes under flights' writes). So:
//! - before the copies at their place, the takes still pending are waited
//!   for if any placed copy overlaps a range taken of the same copy with
//!   bytes other than the side holds there ([`before_placed`]; the ranges
//!   taken are inside the dirty ranges, which are offsets in the copy, and a
//!   copy at its place is known by its title address, made an offset first:
//!   compared as a title address it never overlapped, and t81-check found
//!   403 of 2608 takes not what was taken, about one a frame, with 13 copies
//!   at their place a frame and 0.0 waits before them);
//! - the next submission waits for every take still pending right after it
//!   takes the submission lock, before anything of its own ([`gate`]), as
//!   `VICTORY_REFRESH_EARLY` waits there.
//!
//! Landings write CPU sides beside the submitting thread at any time; they
//! already did while the long copies ran before (between the take and its
//! wait) and leave the ranges of sends numbered after their fetch alone, as
//! before. The early and double refreshes (`early`, `double`), which write
//! CPU sides beside the submitting thread, refuse this, and so do the copy
//! check, the upload check of the long copies (`VICTORY_SEND_TAKE_BESIDE=0`
//! or `check`) and the asking or guarding made ahead (`pipe`).
//!
//! `VICTORY_CARD_TAKE_ASYNC_CHECK=1`: what the take reads is hashed on the
//! submitting thread when it is taken, and what the memory holds is hashed
//! where it is waited for (before the list is closed): a difference means a
//! CPU side was written before its bytes were taken (said, counted in the
//! line; must be 0). It reads upload memory, which is slow. The warning says
//! how many pieces (long copies, a copy's pairs) differ, how many of them the
//! CPU side now holds as the memory does (the side was written between the
//! take and its copy), and the first's title range.

use super::*;
use crate::shadow::Shadow;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize};
use std::sync::{Arc, Condvar, Mutex};

/// `VICTORY_CARD_TAKE_ASYNC`: 0 (off, unset or any other value), 1 (the
/// take's long copies not waited for by the submitting thread), 2 (and the
/// pairs and long copies made by the taking thread).
pub(super) fn level() -> u8 {
    static LEVEL: OnceLock<u8> = OnceLock::new();
    *LEVEL.get_or_init(|| parse(std::env::var("VICTORY_CARD_TAKE_ASYNC").ok().as_deref()))
}

fn parse(v: Option<&str>) -> u8 {
    match v.map(str::trim) {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    }
}

/// `VICTORY_CARD_TAKE_ASYNC_CHECK=1` ([`Expect`]).
pub(super) fn check() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_CARD_TAKE_ASYNC_CHECK"))
}

/// Whether a published submission's take may be left pending: the switch,
/// and nothing that reads the takes otherwise or writes CPU sides beside the
/// submitting thread is on.
pub(super) fn usable() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = level() > 0
            && send::own()
            && send::takes_beside()
            && !upcheck::on()
            && !early::on()
            && !double::on()
            && !pipe::on()
            && !pipe::guard_on();
        if level() > 0 {
            if on {
                tracing::info!(
                    level = level(),
                    "a published submission's take of copies in the card's memory is finished beside the submitting thread \
                     (VICTORY_CARD_TAKE_ASYNC)"
                );
            } else {
                tracing::warn!(
                    "VICTORY_CARD_TAKE_ASYNC is refused: the copy check, VICTORY_SEND_TAKE_BESIDE=0/check, VICTORY_SEND_OWN=0, \
                     the early or double refreshes or the asking made ahead is on"
                );
            }
        }
        on
    })
}

thread_local! {
    /// Whether `send::take` on this thread is a published submission's
    /// whose take may be left pending ([`scope`]).
    static NOW: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// While it lives, `send::take` on this thread may leave its take pending.
pub(super) struct Scope(bool);

pub(super) fn scope(on: bool) -> Scope {
    Scope(NOW.with(|n| n.replace(on)))
}

impl Drop for Scope {
    fn drop(&mut self) {
        NOW.with(|n| n.set(self.0));
    }
}

/// Whether this thread's take is one that may be left pending.
pub(super) fn now() -> bool {
    NOW.with(std::cell::Cell::get)
}

/// Since the last line (nanoseconds unless said): takes left pending; the
/// submitting thread in the stage's taking (from the order of the queue to
/// the copies at their place); at the gate; gates that waited (over 20 us);
/// waits before the copies at their place and their nanoseconds; takes the
/// taking thread made and its nanoseconds; bytes it moved; gates; copies at
/// their place over what was taken that wrote the bytes held already.
pub(super) static STATS: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];
const LEFT: usize = 0;
pub(super) const LINE_NS: usize = 1;
const GATE_NS: usize = 2;
const GATE_WAITED: usize = 3;
const PLACED_WAITS: usize = 4;
const PLACED_NS: usize = 5;
const TAKER_TAKES: usize = 6;
const TAKER_NS: usize = 7;
const TAKER_BYTES: usize = 8;
const GATES: usize = 9;
const PLACED_SAME: usize = 10;

/// Since the start, with the check: takes checked, bytes, takes that differ.
static CHECKED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The line's text, per frame over `frames` (`None` if nothing was left
/// pending).
fn text(s: &[u64; 11], frames: f64, checked: [u64; 3]) -> Option<String> {
    if s[LEFT] == 0 && s[GATES] == 0 {
        return None;
    }
    let ms = |ns: u64| ns as f64 / 1e6 / frames;
    let per = |n: u64| n as f64 / frames;
    let mut text = format!(
        "copies in the card's memory taken beside the submitting thread (VICTORY_CARD_TAKE_ASYNC={}), per frame: {:.1} takes left \
         pending; the submitting thread {:.2} ms in the stage's taking (order, take, waits, copies at their place), {:.2} ms at the next \
         submission's gate ({:.1} of {:.1} waited), {:.2} ms before copies at their place ({:.1} waits, {:.1} over what was taken writing what was held); the taking thread {:.1} takes, \
         {:.2} ms, {:.2} MB",
        level(),
        per(s[LEFT]),
        ms(s[LINE_NS]),
        ms(s[GATE_NS]),
        per(s[GATE_WAITED]),
        per(s[GATES]),
        ms(s[PLACED_NS]),
        per(s[PLACED_WAITS]),
        per(s[PLACED_SAME]),
        per(s[TAKER_TAKES]),
        ms(s[TAKER_NS]),
        s[TAKER_BYTES] as f64 / frames / (1u64 << 20) as f64,
    );
    if check() || checked[0] > 0 {
        text.push_str(&format!(
            "; check since the start: {} takes, {:.1} MB, {} not what was taken (must be 0)",
            checked[0],
            checked[1] as f64 / (1u64 << 20) as f64,
            checked[2]
        ));
    }
    Some(text)
}

/// For the frame-rate line.
pub(super) fn line(frames: f64) {
    let s: [u64; 11] = std::array::from_fn(|i| STATS[i].swap(0, Ordering::Relaxed));
    let checked = std::array::from_fn(|i| CHECKED[i].load(Ordering::Relaxed));
    if let Some(text) = text(&s, frames.max(1e-9), checked) {
        tracing::info!("{text}");
    }
}

/// A take made by the taking thread (2), until it is done.
pub(super) struct Taking {
    done: Mutex<bool>,
    moved: Condvar,
}

impl Taking {
    fn new() -> Taking {
        Taking { done: Mutex::new(false), moved: Condvar::new() }
    }

    fn finish(&self) {
        *self.done.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.moved.notify_all();
    }

    #[cfg(test)]
    fn is_done(&self) -> bool {
        *self.done.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Returns when the bytes are all in the memory.
    pub(super) fn wait(&self) {
        let mut done = self.done.lock().unwrap_or_else(|e| e.into_inner());
        while !*done {
            done = self.moved.wait(done).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// `send::Own`'s hold on a take made by the taking thread: dropped, it waits
/// (before the memory goes).
pub(super) struct Aside(Arc<Taking>);

impl Aside {
    pub(super) fn wait(&self) {
        self.0.wait();
    }

    pub(super) fn taking(&self) -> Arc<Taking> {
        self.0.clone()
    }
}

impl Drop for Aside {
    fn drop(&mut self) {
        self.0.wait();
    }
}

/// What the taking thread is given: the pairs (a copy's CPU side, its short
/// ranges, where their pairs go), the long copies (from, to, bytes), and the
/// copies whose CPU sides they read (held until it is done).
struct Job {
    pairs: Vec<(usize, Vec<(usize, usize)>, usize)>,
    moves: Vec<(usize, usize, usize)>,
    _shadows: Vec<Arc<Shadow>>,
    taking: Arc<Taking>,
}

// SAFETY: addresses of CPU sides (held by `_shadows`) and of the take's
// memory (held by `send::Own`, which waits for the job before it lets it
// go); the copies are free-threaded.
unsafe impl Send for Job {}

/// The pairs of `pairs` written: each word of each short range, as
/// (offset, word), one after another from where the copy's pairs go.
///
/// # Safety
/// The CPU sides and the memory are mapped and hold the ranges; no one
/// writes the ranges meanwhile.
unsafe fn scatter(pairs: &[(usize, Vec<(usize, usize)>, usize)]) {
    for (from, ranges, to) in pairs {
        let mut to = *to as *mut [u32; 2];
        for &(a, b) in ranges {
            for offset in (a..b).step_by(4) {
                // SAFETY: the caller's.
                unsafe {
                    let word = ((from + offset) as *const u32).read_unaligned();
                    to.write([offset as u32, word]);
                    to = to.add(1);
                }
            }
        }
    }
}

fn run(job: Job) {
    let began = std::time::Instant::now();
    #[cfg(test)]
    if MUTANT.load(Ordering::Relaxed) == 1 {
        // Mutant 1: said done before it is.
        job.taking.finish();
        std::thread::sleep(std::time::Duration::from_millis(30));
    }
    // SAFETY: as [`Job`]; the ranges were laid out by `send::take`.
    unsafe { scatter(&job.pairs) };
    let bytes: usize = job.moves.iter().map(|m| m.2).sum();
    // (On the kept threads, this one helping, as the take's long copies.)
    crate::shadow::copy_all_beside(job.moves).join();
    STATS[TAKER_TAKES].fetch_add(1, Ordering::Relaxed);
    STATS[TAKER_NS].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
    STATS[TAKER_BYTES].fetch_add(bytes as u64, Ordering::Relaxed);
    job.taking.finish();
}

/// For the tests: a deliberately broken engine (1: the take is said done
/// before it is made; 2: the gate does not wait).
#[cfg(test)]
pub(super) static MUTANT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The way to the taking thread (made the first time; `None` if it could
/// not be).
fn taker() -> Option<&'static Mutex<std::sync::mpsc::Sender<Job>>> {
    static TAKER: OnceLock<Option<Mutex<std::sync::mpsc::Sender<Job>>>> = OnceLock::new();
    TAKER
        .get_or_init(|| {
            let (to_taker, taking) = std::sync::mpsc::channel::<Job>();
            let spawned = std::thread::Builder::new().name("victory-card-take".into()).spawn(move || {
                for job in taking {
                    let taking = job.taking.clone();
                    if let Err(panic) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(job))) {
                        let text = panic
                            .downcast_ref::<&str>()
                            .map(|s| s.to_string())
                            .or_else(|| panic.downcast_ref::<String>().cloned())
                            .unwrap_or_default();
                        // (Nothing would wake whoever waits for it.)
                        taking.finish();
                        fail(format_args!("the thread taking copies in the card's memory panicked: {text}"));
                    }
                }
            });
            match spawned {
                Ok(_) => Some(Mutex::new(to_taker)),
                Err(e) => {
                    tracing::warn!(error = %e, "no thread to take copies in the card's memory; they are taken as before");
                    None
                }
            }
        })
        .as_ref()
}

/// Whether this take goes to the taking thread (2, the thread made).
pub(super) fn aside_now() -> bool {
    now() && level() >= 2 && taker().is_some()
}

/// `send::take`'s pairs and long copies given to the taking thread
/// ([`aside_now`] said so).
pub(super) fn give(
    pairs: Vec<(usize, Vec<(usize, usize)>, usize)>,
    moves: Vec<(usize, usize, usize)>,
    shadows: Vec<Arc<Shadow>>,
) -> Aside {
    let taking = Arc::new(Taking::new());
    let job = Job { pairs, moves, _shadows: shadows, taking: taking.clone() };
    let Some(taker) = taker() else {
        fail(format_args!("copies in the card's memory given to a taking thread that was never made"));
    };
    if taker.lock().unwrap_or_else(|e| e.into_inner()).send(job).is_err() {
        fail(format_args!("the thread taking copies in the card's memory is gone"));
    }
    Aside(taking)
}

/// A take left pending, waited for at the gate.
pub(super) enum Wait {
    /// The long copies on the kept threads (1).
    Beside(crate::shadow::Beside),
    /// The taking thread's (2).
    Taking(Arc<Taking>),
}

impl Wait {
    fn join(&self) {
        match self {
            Wait::Beside(beside) => beside.join(),
            Wait::Taking(taking) => {
                #[cfg(test)]
                if MUTANT.load(Ordering::Relaxed) == 2 {
                    return;
                }
                taking.wait();
            }
        }
    }
}

/// Takes left pending since the last gate, and how many.
static PENDING: Mutex<Vec<Wait>> = Mutex::new(Vec::new());
static PENDING_N: AtomicUsize = AtomicUsize::new(0);

/// The take `own` is left pending: the submitting thread goes on, the
/// sender waits for it before its list is closed, the next submission at
/// the gate.
pub(super) fn leave(own: &send::Own) {
    if let Some(wait) = own.pending() {
        push(wait);
    }
}

fn push(wait: Wait) {
    STATS[LEFT].fetch_add(1, Ordering::Relaxed);
    let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    pending.push(wait);
    PENDING_N.store(pending.len(), Ordering::Release);
}

/// Every take left pending, waited for: before anything writes CPU sides
/// again on this thread. At once with none.
pub(super) fn gate() {
    if PENDING_N.load(Ordering::Acquire) == 0 {
        return;
    }
    let began = std::time::Instant::now();
    let waits = {
        let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        PENDING_N.store(0, Ordering::Release);
        std::mem::take(&mut *pending)
    };
    for wait in &waits {
        wait.join();
    }
    let ns = began.elapsed().as_nanos() as u64;
    STATS[GATES].fetch_add(1, Ordering::Relaxed);
    STATS[GATE_NS].fetch_add(ns, Ordering::Relaxed);
    if ns > 20_000 {
        STATS[GATE_WAITED].fetch_add(1, Ordering::Relaxed);
    }
}

/// A copy at its place (copy, title address, bytes) as the copy's offsets it
/// writes and its bytes there, as `Shadow::placed_copy` cuts it (nothing if
/// it lies outside the copy).
fn placed_offsets<'a>(shadow: &Shadow, address: usize, bytes: &'a [u8]) -> Option<(usize, &'a [u8])> {
    let (start, len) = shadow.span();
    let (start, end) = (start as usize, (start + len) as usize);
    let from = address.clamp(start, end);
    let to = address.saturating_add(bytes.len()).clamp(from, end);
    (from < to).then(|| (from - start, &bytes[from - address..to - address]))
}

/// Whether a copy at its place (copy, title address, bytes) writes a range
/// taken of the same copy with bytes other than its CPU side holds there now
/// (`dirty`: the take's copies and ranges, as offsets in the copies, in which
/// all it reads lies). The place's title address is made an offset first:
/// compared as it was, a title address against offsets, no copy at its place
/// was ever found to write what was taken (`VICTORY_CARD_TAKE_ASYNC_CHECK`:
/// t81-check, 403 of 2608 takes not what was taken, 0.0 waits here). A copy
/// that writes the bytes the side holds already changes nothing the take
/// reads, and is not waited for (counted).
fn overlaps(placed: &[(Arc<Shadow>, usize, Vec<u8>)], dirty: &[(Arc<Shadow>, Vec<(usize, usize)>)]) -> bool {
    let dirty = || dirty.iter().map(|(s, r)| (Arc::as_ptr(s) as usize, &r[..]));
    placed.iter().any(|(shadow, address, bytes)| {
        let Some((at, bytes)) = placed_offsets(shadow, *address, bytes) else {
            return false;
        };
        let copy = Arc::as_ptr(shadow) as usize;
        if !overlaps_by(std::iter::once((copy, at, bytes.len())), dirty()) {
            return false;
        }
        // (This thread is the one that writes the side here; the taking
        // thread only reads it.)
        if shadow.side_differing(at, bytes) == 0 {
            STATS[PLACED_SAME].fetch_add(1, Ordering::Relaxed);
            return false;
        }
        true
    })
}

/// [`overlaps`] by the copies' addresses.
fn overlaps_by<'a>(placed: impl Iterator<Item = (usize, usize, usize)>, dirty: impl Iterator<Item = (usize, &'a [(usize, usize)])> + Clone) -> bool {
    placed.into_iter().any(|(copy, at, len)| {
        len > 0
            && dirty
                .clone()
                .filter(|(c, _)| *c == copy)
                .any(|(_, ranges)| ranges.iter().any(|&(a, b)| a < at + len && at < b))
    })
}

/// Before the copies at their place: the takes left pending are waited for
/// if one of them writes what this submission's take reads.
pub(super) fn before_placed(placed: &[(Arc<Shadow>, usize, Vec<u8>)], dirty: &[(Arc<Shadow>, Vec<(usize, usize)>)]) {
    if PENDING_N.load(Ordering::Acquire) == 0 || !overlaps(placed, dirty) {
        return;
    }
    let began = std::time::Instant::now();
    gate();
    STATS[PLACED_WAITS].fetch_add(1, Ordering::Relaxed);
    STATS[PLACED_NS].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

const PRIME: u64 = 0x0000_0100_0000_01b3;

/// `len` bytes at `p` folded into `h`, eight at a time (then one by one).
///
/// # Safety
/// `len` readable bytes at `p`.
unsafe fn fold(mut h: u64, p: usize, len: usize) -> u64 {
    let mut at = 0;
    while at + 8 <= len {
        // SAFETY: the caller's.
        let w = unsafe { ((p + at) as *const u64).read_unaligned() };
        h = (h ^ w).wrapping_mul(PRIME);
        at += 8;
    }
    while at < len {
        // SAFETY: the caller's.
        let b = unsafe { ((p + at) as *const u8).read() };
        h = (h ^ u64::from(b)).wrapping_mul(PRIME);
        at += 1;
    }
    h
}

fn fold_word(h: u64, w: u32) -> u64 {
    (h ^ u64::from(w)).wrapping_mul(PRIME)
}

/// With the check: what a take read, hashed when it was taken, piece by
/// piece (each long copy, each copy's pairs), and where it went in the
/// memory; the CPU sides it read (where the side is, its bytes, its title
/// address), to say where a difference lies.
pub(super) struct Expect {
    pieces: Vec<Piece>,
    sides: Vec<(usize, usize, u64)>,
    bytes: u64,
    done: AtomicBool,
}

/// A piece of a take: a long copy (from, to, bytes) or a copy's pairs (its
/// CPU side, its short ranges, where they go), and the hash of what it read.
enum Piece {
    Move { from: usize, to: usize, len: usize, hash: u64 },
    Pairs { from: usize, ranges: Vec<(usize, usize)>, to: usize, hash: u64 },
}

const SEED: u64 = 0xcbf2_9ce4_8422_2325;

/// The words of `ranges` of the CPU side at `from`, hashed.
///
/// # Safety
/// The ranges lie in a mapped CPU side.
unsafe fn hash_words(from: usize, ranges: &[(usize, usize)]) -> u64 {
    let mut h = SEED;
    for &(a, b) in ranges {
        for offset in (a..b).step_by(4) {
            // SAFETY: the caller's.
            let w = unsafe { ((from + offset) as *const u32).read_unaligned() };
            h = fold_word(h, w);
        }
    }
    h
}

/// With the check, for a take that may be left pending: the hash of what it
/// reads now (`moves`: from, to, bytes; `pairs`: a copy's CPU side, its
/// short ranges, where their pairs go; `sides`: the CPU sides it reads, as
/// (where, bytes, title address)).
pub(super) fn expect(
    moves: &[(usize, usize, usize)],
    pairs: &[(usize, Vec<(usize, usize)>, usize)],
    sides: Vec<(usize, usize, u64)>,
) -> Option<Expect> {
    if !check() || !now() {
        return None;
    }
    let mut expect = expect_of(moves, pairs);
    expect.sides = sides;
    Some(expect)
}

fn expect_of(moves: &[(usize, usize, usize)], pairs: &[(usize, Vec<(usize, usize)>, usize)]) -> Expect {
    let mut bytes = 0u64;
    let mut pieces = Vec::with_capacity(moves.len() + pairs.len());
    for &(from, to, len) in moves {
        // SAFETY: a long copy's source, a CPU side the caller holds.
        let hash = unsafe { fold(SEED, from, len) };
        bytes += len as u64;
        pieces.push(Piece::Move { from, to, len, hash });
    }
    for (from, ranges, to) in pairs {
        // SAFETY: inside the copy's CPU side.
        let hash = unsafe { hash_words(*from, ranges) };
        bytes += ranges.iter().map(|&(a, b)| (b - a).div_ceil(4) as u64 * 4).sum::<u64>();
        pieces.push(Piece::Pairs { from: *from, ranges: ranges.clone(), to: *to, hash });
    }
    Expect { pieces, sides: Vec::new(), bytes, done: AtomicBool::new(false) }
}

impl Piece {
    fn hash(&self) -> u64 {
        match self {
            Piece::Move { hash, .. } | Piece::Pairs { hash, .. } => *hash,
        }
    }

    /// What the take's memory holds of it, hashed.
    fn hash_of_memory(&self) -> u64 {
        match self {
            // SAFETY: the take's memory, which the caller holds.
            Piece::Move { to, len, .. } => unsafe { fold(SEED, *to, *len) },
            Piece::Pairs { ranges, to, .. } => {
                let words: usize = ranges.iter().map(|&(a, b)| (b - a).div_ceil(4)).sum();
                let mut h = SEED;
                for i in 0..words {
                    // SAFETY: as above; (offset, word) pairs.
                    let w = unsafe { ((to + i * 8 + 4) as *const u32).read_unaligned() };
                    h = fold_word(h, w);
                }
                h
            }
        }
    }

    /// What the CPU side holds of it now, hashed (diagnostics: the next
    /// submission may be writing it meanwhile).
    fn hash_of_side(&self) -> u64 {
        match self {
            // SAFETY: the CPU side, which the take's holder holds.
            Piece::Move { from, len, .. } => unsafe { fold(SEED, *from, *len) },
            // SAFETY: as above.
            Piece::Pairs { from, ranges, .. } => unsafe { hash_words(*from, ranges) },
        }
    }

    /// Where in its CPU side it begins and ends (offsets from the side's
    /// start `side`).
    fn span_in(&self, side: usize) -> (usize, usize) {
        match self {
            Piece::Move { from, len, .. } => (from - side, from - side + len),
            Piece::Pairs { from, ranges, .. } => {
                let lo = ranges.iter().map(|r| r.0).min().unwrap_or(0);
                let hi = ranges.iter().map(|r| r.1).max().unwrap_or(0);
                (from - side + lo, from - side + hi)
            }
        }
    }

    fn from(&self) -> usize {
        match self {
            Piece::Move { from, .. } | Piece::Pairs { from, .. } => *from,
        }
    }
}

/// What the check found of a take that differs: of its pieces, those that
/// differ; of those, how many the CPU side now holds as the memory does (the
/// side was written between the take and the copy), and the first's title
/// range and kind.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Found {
    pub(super) differ: usize,
    pub(super) side_as_memory: usize,
    pub(super) first: Option<(u64, u64, &'static str)>,
}

impl Expect {
    /// The pieces whose memory is not what was taken.
    fn found(&self) -> Found {
        let mut found = Found::default();
        for piece in &self.pieces {
            let memory = piece.hash_of_memory();
            if memory == piece.hash() {
                continue;
            }
            found.differ += 1;
            let side_now = piece.hash_of_side();
            let kind = if side_now == memory {
                found.side_as_memory += 1;
                "its CPU side was written between the take and its copy"
            } else if side_now == piece.hash() {
                "the memory was written, the CPU side is as taken"
            } else {
                "its CPU side was written, and again since"
            };
            if found.first.is_none() {
                let from = piece.from();
                let (title, a, b) = match self.sides.iter().find(|&&(at, len, _)| from >= at && from < at + len.max(1)) {
                    Some(&(at, _, title)) => {
                        let (a, b) = piece.span_in(at);
                        (title, a, b)
                    }
                    None => (0, 0, 0),
                };
                found.first = Some((title + a as u64, (b - a) as u64, kind));
            }
        }
        found
    }

    /// Once the bytes are all in the memory (the caller waited): whether they
    /// are what was taken. Counted, and said if not (with where, and whether
    /// the CPU side was written between the take and its copy), once per
    /// take.
    pub(super) fn verify(&self) -> bool {
        if self.done.swap(true, Ordering::AcqRel) {
            return true;
        }
        let same = self.pieces.iter().all(|p| p.hash_of_memory() == p.hash());
        CHECKED[0].fetch_add(1, Ordering::Relaxed);
        CHECKED[1].fetch_add(self.bytes, Ordering::Relaxed);
        if !same {
            let n = CHECKED[2].fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                let found = self.found();
                let (address, bytes, kind) = found.first.unwrap_or((0, 0, "none found again"));
                tracing::warn!(
                    n,
                    pieces = self.pieces.len(),
                    differ = found.differ,
                    side_as_memory = found.side_as_memory,
                    "a submission's take of copies in the card's memory is not what its CPU sides held when it was taken \
                     (VICTORY_CARD_TAKE_ASYNC_CHECK); the first at title {address:#x}+{bytes:#x}: {kind}"
                );
            }
        }
        same
    }
}

#[cfg(test)]
mod tests;
