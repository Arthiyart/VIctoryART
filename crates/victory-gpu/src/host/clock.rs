//! The submitting thread's preparing, stage by stage, in every build
//! (`VICTORY_SUBMIT_CLOCK`, on unless `0`).
//!
//! The frame line says how long the thread that prepares submissions works
//! ("preparing", of it the copies and the textures); where the rest goes
//! was told only by diagnostics builds (`split_line`), and the runs that
//! decide what to cut are plain ones. Each `Host::submit` marks where it
//! goes from one stage to the next, as its timeline spans do: two clock
//! readings at each mark, some twenty marks a submission, forty submissions
//! a frame. What is drawn does not change.
//!
//! The line ([`line`]) gives ms per frame for each stage, with how many
//! submissions there were, and the joins of work spread over threads
//! (`crate::join`). A second line ([`asking_line`]) tells what the two
//! costliest stages are made of: the kernel askings of the write watch and
//! the guards' protection changes on the submitting thread (and the askings
//! of the other threads), the waits for other threads' askings, and the
//! refreshes in front of the steps, how many were known to copy nothing.
//!
//! The clock of a submission lives in a thread-local of the thread that
//! prepares it, so what that submission calls can mark a stage too
//! ([`here_from`]), and what it counts can tell whether it is on that thread
//! ([`submitting`]).

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// The stages, in the order a submission goes through them.
pub(super) const STAGES: [&str; 33] = [
    "the lock and the frame limit",
    "steps given to the card",
    "flights it reads from",
    "the sweep",
    "gathering what to ask about",
    "asking the write watch",
    "guarding view memory ahead",
    "title bytes under flights' writes",
    "refreshes ahead: planned",
    "refreshes ahead",
    "the lists' steps",
    "preludes planned",
    "preludes recorded",
    "fills",
    "the last refreshes",
    "snapshots",
    "copies in the card's memory",
    "copies in the card's memory: the sends",
    "copies in the card's memory: the compare",
    "copies in the card's memory: the compare waited for",
    "waiting for the heaps' records",
    "sending",
    "after sending",
    "copying back (waited for)",
    // Finer parts of the stages above (marked from inside them; each is left
    // out of the stage it splits). See [`GIVEN`].
    "the lock and the frame limit: the heaps' refreshes put in",
    "the lock and the frame limit: the asking begun ahead's ranges",
    "gathering what to ask about: lists' steps gone through",
    "guarding view memory ahead: the ranges gathered",
    "guarding view memory ahead: gaps closed",
    "guarding view memory ahead: blocks guarded",
    "guarding view memory ahead: noted and published",
    "title bytes under flights' writes: copies found",
    "title bytes under flights' writes: kept spans",
];

pub(super) const LOCK: usize = 0;
pub(super) const CARD_STEPS: usize = 1;
pub(super) const FLIGHTS: usize = 2;
pub(super) const SWEEP: usize = 3;
pub(super) const GATHER: usize = 4;
pub(super) const ASK: usize = 5;
pub(crate) const GUARD_AHEAD: usize = 6;
pub(crate) const UNDER: usize = 7;
pub(super) const AHEAD_PLAN: usize = 8;
pub(super) const AHEAD: usize = 9;
pub(super) const STEPS: usize = 10;
pub(super) const PRELUDE_PLAN: usize = 11;
pub(super) const PRELUDE_RECORD: usize = 12;
pub(super) const FILLS: usize = 13;
pub(super) const LAST: usize = 14;
pub(super) const SNAPSHOTS: usize = 15;
pub(super) const CARD: usize = 16;
/// Of [`CARD`] (marked from inside it, `Host::card_record`): the list that
/// sends what changed up to the copies' card sides, recorded and sent; the
/// compare of the declared ranges (with `VICTORY_CARD_ASIDE=1` only what is
/// left on this thread: the ranges planned, the list handed over); the wait
/// for the compare recorded beside (`CardAside`).
pub(super) const CARD_SENDS: usize = 17;
pub(super) const CARD_COMPARE: usize = 18;
pub(super) const CARD_JOIN: usize = 19;
pub(super) const HEAPS: usize = 20;
pub(super) const SENDING: usize = 21;
pub(super) const AFTER: usize = 22;
pub(super) const BACK: usize = 23;
/// The finer parts (always on with the clock: two clock readings each), so
/// that what was left unexplained between the known costs is told apart:
/// - [`GIVEN`], of the lock's stage: the refreshes a heap's pass gives the
///   lists that pick from it put among their steps (`HostList::take_given`,
///   `take_coming`, which waits for a pass still running);
/// - [`ASK_RANGES`], of the lock's stage: the walk of the lists' steps for
///   what the asking begun ahead asks about (`asked_ranges`), and its start;
/// - [`GATHER_WALK`], of the gathering: lists gone through step by step on
///   this thread (no fronts kept at their close: `fronts_of`, or the steps);
/// - [`GUARD_RANGES`], [`GUARD_CLOSE`], [`GUARD_KNOWN`], [`GUARD_NOTED`], of
///   the guarding ahead: the walk for the guarded refreshes' ranges, the
///   blocks open in parts closed (`VICTORY_GUARD_CLOSE_GAPS`), the blocks
///   guarded one by one, the pages noted in the journal and published; what
///   is left in the stage is the ranges sifted (bits, journal, guards' lock);
/// - [`UNDER_FIND`], of the title bytes under flights' writes: the walk of
///   the lists' refreshes for copies shaders may be writing
///   (`stale_under_flights`); [`UNDER_KEPT`] the same from the lists' kept
///   fronts (`VICTORY_PICK_FRONTS`). What is left is the compare.
pub(crate) const GIVEN: usize = 24;
pub(crate) const ASK_RANGES: usize = 25;
pub(crate) const GATHER_WALK: usize = 26;
pub(crate) const GUARD_RANGES: usize = 27;
pub(crate) const GUARD_CLOSE: usize = 28;
pub(crate) const GUARD_KNOWN: usize = 29;
pub(crate) const GUARD_NOTED: usize = 30;
pub(crate) const UNDER_FIND: usize = 31;
pub(crate) const UNDER_KEPT: usize = 32;

/// Since the last line: nanoseconds per stage, then submissions timed.
static CLOCK: [AtomicU64; STAGES.len() + 1] = [const { AtomicU64::new(0) }; STAGES.len() + 1];

fn on() -> bool {
    crate::toggled!("VICTORY_SUBMIT_CLOCK")
}

thread_local! {
    /// The clock of the submission this thread prepares: since when it is in
    /// which stage. `None` on other threads (and with the clock off).
    static NOW: Cell<Option<(Instant, usize)>> = const { Cell::new(None) };
    /// `VICTORY_CPU_CLOCK`: this thread's cycles on a processor at the last
    /// mark.
    static CYCLES_AT: Cell<u64> = const { Cell::new(0) };
}

/// `VICTORY_CPU_CLOCK` (`crate::cpuclock`): since the last line, cycles on a
/// processor per stage, beside [`CLOCK`]'s wall time.
static CYCLES: [AtomicU64; STAGES.len()] = [const { AtomicU64::new(0) }; STAGES.len()];

/// `VICTORY_CPU_CLOCK`: the cycles since the last mark go to stage `was`
/// (`None`: only the count starts), and where this thread runs is sampled.
#[inline]
fn cycles_lap(was: Option<usize>) {
    if !crate::cpuclock::on() {
        return;
    }
    let now = crate::cpuclock::cycles();
    let then = CYCLES_AT.with(|c| c.replace(now));
    if let Some(was) = was {
        CYCLES[was].fetch_add(now.saturating_sub(then), Ordering::Relaxed);
    }
    crate::cpuclock::sample_here();
}

/// One submission's clock. Dropped, the last stage ends. While it lives,
/// this thread's joins count as the submitting thread's (`crate::join`),
/// and so do its askings ([`submitting`]).
pub(super) struct Clock {
    /// The clock of a submission this one came inside of (none, as a rule).
    outer: Option<Option<(Instant, usize)>>,
    _joins: crate::join::Counted,
}

impl Clock {
    pub(super) fn begin() -> Clock {
        crate::sample::mark_submitting();
        let outer = on().then(|| {
            CLOCK[STAGES.len()].fetch_add(1, Ordering::Relaxed);
            let outer = NOW.with(|n| n.replace(Some((Instant::now(), LOCK))));
            // (The outer clock's stage ends here: it goes on when this ends.)
            if let Some((at, was)) = outer {
                CLOCK[was].fetch_add(at.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            cycles_lap(outer.map(|(_, was)| was));
            outer
        });
        Clock { outer, _joins: crate::join::Counted::here() }
    }

    /// The stage it was in ends; `stage` begins.
    pub(super) fn next(&mut self, stage: usize) {
        if self.outer.is_some() {
            mark(stage, None);
        }
    }
}

/// The stage this thread's submission is in ends and `stage` begins; only
/// if it is in `from` (`None`: whatever it is in).
fn mark(stage: usize, from: Option<usize>) {
    NOW.with(|n| {
        if let Some((at, was)) = n.get()
            && from.is_none_or(|from| from == was)
        {
            let now = Instant::now();
            CLOCK[was].fetch_add(now.duration_since(at).as_nanos() as u64, Ordering::Relaxed);
            n.set(Some((now, stage.min(STAGES.len() - 1))));
            cycles_lap(Some(was));
        }
    });
}

/// From inside a submission's preparing: if this thread's submission is in
/// stage `from`, it goes on to `stage`.
pub(crate) fn here_from(from: usize, stage: usize) {
    mark(stage, Some(from));
}

/// Dropped, however the scope ends: this thread's submission, if it is in
/// one of `.1`, goes back to `.0` (the stage those were marked from inside
/// of, [`here_from`]).
pub(crate) struct Back(pub(crate) usize, pub(crate) &'static [usize]);

impl Drop for Back {
    fn drop(&mut self) {
        for &inside in self.1 {
            here_from(inside, self.0);
        }
    }
}

impl Drop for Clock {
    fn drop(&mut self) {
        let Some(outer) = self.outer.take() else {
            return;
        };
        NOW.with(|n| {
            if let Some((at, was)) = n.get() {
                CLOCK[was].fetch_add(at.elapsed().as_nanos() as u64, Ordering::Relaxed);
                cycles_lap(Some(was));
            }
            n.set(outer.map(|(_, stage)| (Instant::now(), stage)));
        });
    }
}

/// The stage this thread's submission is in, if it prepares one (for the
/// refreshes' split, `super::refresh_split`).
pub(super) fn stage() -> Option<usize> {
    NOW.with(|n| n.get().map(|(_, stage)| stage))
}

/// Whether this thread prepares a submission now, its clock running.
pub(crate) fn submitting() -> bool {
    NOW.with(|n| n.get().is_some())
}

/// What a submission's askings and refreshes are made of, since the last
/// line ([`asking_line`]).
static ASKS: [AtomicU64; ASK_COUNTS] = [const { AtomicU64::new(0) }; ASK_COUNTS];
const ASK_COUNTS: usize = 50;
/// Kernel askings of the write watch on the submitting thread; their bytes;
/// the 4 KiB pages they found written; their nanoseconds; those refused.
const K_CALLS: usize = 0;
const K_BYTES: usize = 1;
const K_PAGES: usize = 2;
const K_NS: usize = 3;
const K_REFUSED: usize = 4;
/// The same on other threads: askings, nanoseconds.
const O_CALLS: usize = 5;
const O_NS: usize = 6;
/// Nanoseconds the submitting thread waited for other threads' askings of
/// what it asks about.
const HOLD_NS: usize = 7;
/// Protection changes of view memory on the submitting thread, their
/// nanoseconds.
const P_CALLS: usize = 8;
const P_NS: usize = 9;
/// Refreshes in front of the steps: spans, of them known to copy nothing,
/// of those known so from the quiet groups alone (all threads), and the
/// textures with them.
const R_SPANS: usize = 10;
const R_NOTHING: usize = 11;
const R_QUIET: usize = 12;
const R_TEXTURES: usize = 13;
/// The submission's one asking begun on a thread of its own
/// (`VICTORY_ASK_FIRST`, `crate::watch::ask_first`): askings begun; the
/// nanoseconds from begun to that thread starting it; its run; the
/// submitting thread's waits for it (how many found it not made yet, their
/// nanoseconds, and of those the nanoseconds from made to awake).
const F_BEGUN: usize = 14;
const F_QUEUED_NS: usize = 15;
const F_RUN_NS: usize = 16;
const F_WAITS: usize = 17;
const F_WAIT_NS: usize = 18;
const F_WAKE_NS: usize = 19;
/// On that thread: nanoseconds waiting for other threads' askings, and its
/// kernel askings and their nanoseconds (also in the other threads' counts).
const A_HOLD_NS: usize = 20;
const A_CALLS: usize = 21;
const A_NS: usize = 22;
/// The journal taken alone on the submitting and the asking threads: the
/// takings that waited, their nanoseconds.
const J_WAITS: usize = 23;
const J_NS: usize = 24;
/// Submissions' askings with nothing for the kernel, made without holding
/// or noting anything (`VICTORY_ASK_EMPTY_FAST`).
const E_SKIPPED: usize = 25;
/// The asking begun ahead's kernel askings: their bytes, and the 4 KiB pages
/// they found written (what its time goes to: the walk or the resets).
const A_BYTES: usize = 26;
const A_PAGES: usize = 27;
/// After it was waited for, on the submitting thread: askings made again
/// whole (flights were waited for or settled meanwhile) and their
/// nanoseconds; askings for more (ranges it did not hold) and theirs.
const F_AGAIN: usize = 28;
const F_AGAIN_NS: usize = 29;
const F_MORE: usize = 30;
const F_MORE_NS: usize = 31;
/// The askings begun before the lock (`VICTORY_ASK_PRE`,
/// `crate::watch::ask_pre`): begun, of them stopped short by the
/// submission's own, their nanoseconds; their kernel askings, nanoseconds,
/// bytes and 4 KiB pages found written.
const PR_BEGUN: usize = 32;
const PR_CUT: usize = 33;
const PR_RUN_NS: usize = 34;
const PR_CALLS: usize = 35;
const PR_NS: usize = 36;
const PR_BYTES: usize = 37;
const PR_PAGES: usize = 38;
/// The landings' kernel askings (`crate::land`'s notes of blocks put through
/// the title's own address, [`Landing`]): askings, nanoseconds, bytes, 4 KiB
/// pages found written.
const L_CALLS: usize = 39;
const L_NS: usize = 40;
const L_BYTES: usize = 41;
const L_PAGES: usize = 42;
/// Kernel askings begun while one of the other side was in the kernel: the
/// asking thread's (submissions' and before the lock) while a landing's
/// was, their nanoseconds and bytes; the landings' while the asking
/// thread's was, their nanoseconds.
const OA_CALLS: usize = 43;
const OA_NS: usize = 44;
const OA_BYTES: usize = 45;
const OL_CALLS: usize = 46;
const OL_NS: usize = 47;

/// Kernel askings in the kernel now: the asking thread's, the landings'.
static IN_KERNEL: [std::sync::atomic::AtomicU32; 2] = [const { std::sync::atomic::AtomicU32::new(0) }; 2];

/// Which side a kernel asking of this thread is on, for [`IN_KERNEL`].
fn side() -> Option<usize> {
    if LANDING.with(Cell::get) {
        Some(1)
    } else if asker() {
        Some(0)
    } else {
        None
    }
}

/// A kernel asking begins on this thread: its side, and whether one of the
/// other side is in the kernel now. Ended with [`kernel_left`].
pub(crate) fn kernel_entered() -> (Option<usize>, bool) {
    if !on() {
        return (None, false);
    }
    let Some(side) = side() else {
        return (None, false);
    };
    IN_KERNEL[side].fetch_add(1, Ordering::AcqRel);
    (Some(side), IN_KERNEL[1 - side].load(Ordering::Acquire) > 0)
}

/// The kernel asking [`kernel_entered`] told of ended after `ns`, over `bytes`.
pub(crate) fn kernel_left(entered: (Option<usize>, bool), bytes: usize, ns: u64) {
    let (Some(side), other) = entered else {
        return;
    };
    IN_KERNEL[side].fetch_sub(1, Ordering::AcqRel);
    if !other {
        return;
    }
    if side == 0 {
        add(OA_CALLS, 1);
        add(OA_NS, ns);
        add(OA_BYTES, bytes as u64);
    } else {
        add(OL_CALLS, 1);
        add(OL_NS, ns);
    }
}

/// While it lives, this thread's kernel askings are a landing's.
pub(crate) struct Landing(bool);

impl Landing {
    pub(crate) fn begin() -> Landing {
        Landing(LANDING.with(|l| l.replace(true)))
    }
}

impl Drop for Landing {
    fn drop(&mut self) {
        LANDING.with(|l| l.set(self.0));
    }
}

fn add(what: usize, n: u64) {
    ASKS[what].fetch_add(n, Ordering::Relaxed);
}

thread_local! {
    /// Whether this thread makes the submissions' askings begun ahead
    /// (`crate::watch::ask_first`'s thread).
    static ASKER: Cell<bool> = const { Cell::new(false) };
    /// Whether this thread makes an asking begun before the lock now
    /// (`crate::watch::ask_pre`): its kernel askings are counted apart.
    static PRE: Cell<bool> = const { Cell::new(false) };
    /// Whether this thread notes a landing's blocks now ([`Landing`]).
    static LANDING: Cell<bool> = const { Cell::new(false) };
}

/// This thread begins (`true`) or ends an asking begun before the lock.
pub(crate) fn pre_asking(on: bool) {
    PRE.with(|p| p.set(on));
}

/// An asking begun before the lock ran `ns`; `cut`: stopped short by the
/// submission's own asking.
pub(crate) fn pre_ran(ns: u64, cut: bool) {
    if on() {
        add(PR_BEGUN, 1);
        add(PR_CUT, u64::from(cut));
        add(PR_RUN_NS, ns);
    }
}

/// After the asking begun ahead was waited for: made again whole (`again`)
/// or asked for more, in `ns`.
pub(crate) fn first_after(again: bool, ns: u64) {
    if on() {
        add(if again { F_AGAIN } else { F_MORE }, 1);
        add(if again { F_AGAIN_NS } else { F_MORE_NS }, ns);
    }
}

/// This thread makes the submissions' askings begun ahead.
pub(crate) fn mark_asker() {
    ASKER.with(|a| a.set(true));
}

fn asker() -> bool {
    ASKER.with(Cell::get)
}

/// Who makes a kernel asking of the write watch, for the line's split by
/// caller ([`Who`]): the code path that asked, on whatever thread.
pub(crate) mod who {
    /// Not told (none of those below).
    pub(crate) const OTHER: u8 = 0;
    /// A submission's asking (`crate::watch::ask_once`), its ranges close
    /// together asked as runs (`ask_ahead`).
    pub(crate) const SUB_RUNS: u8 = 1;
    /// The same, its ranges that lie alone (`ask_rest`).
    pub(crate) const SUB_ALONE: u8 = 2;
    /// An asking before the lock (`VICTORY_ASK_PRE`).
    pub(crate) const PRE: u8 = 3;
    /// An asking made early for the next submission (`VICTORY_PIPE_ASK`).
    pub(crate) const NEXT: u8 = 4;
    /// A copy's refresh (`crate::shadow`, `writes`/`writes_with`).
    pub(crate) const REFRESH: u8 = 5;
    /// A texture's refresh (`writes_since`).
    pub(crate) const TEXTURE: u8 = 6;
    /// The title's memory records (`crate::memory`).
    pub(crate) const MEMORY: u8 = 7;
    /// A landing's blocks put through the title's address.
    pub(crate) const LANDING: u8 = 8;
    /// A block pulled back by the card (`crate::gpu_owned`).
    pub(crate) const GPU_OWNED: u8 = 9;
    /// `writes` of any other caller.
    pub(crate) const WRITES: u8 = 10;
    /// Several threads' `writes` asked together (`VICTORY_WRITES_COMBINE`).
    pub(crate) const COMBINED: u8 = 11;
    pub(crate) const COUNT: usize = 12;
    pub(crate) const NAMES: [&str; COUNT] = [
        "other",
        "submissions' runs",
        "submissions' ranges alone",
        "before the lock",
        "made early",
        "copies' refreshes",
        "textures",
        "memory records",
        "landings",
        "card-owned blocks",
        "other writes",
        "writes combined",
    ];
}

thread_local! {
    /// Who this thread's kernel askings are made for now ([`Who`]).
    static WHO: Cell<u8> = const { Cell::new(who::OTHER) };
}

/// Who this thread's kernel askings are made for now ([`who`]).
pub(crate) fn who_now() -> u8 {
    WHO.with(Cell::get)
}

/// While it lives, this thread's kernel askings are counted for a caller
/// ([`who`]). [`Who::of`] keeps an outer caller's name (a texture's refresh
/// that goes through `writes` stays a texture's); [`Who::now`] names it
/// whatever was named before.
pub(crate) struct Who(u8);

impl Who {
    pub(crate) fn of(caller: u8) -> Who {
        Who(WHO.with(|w| {
            let was = w.get();
            if was == who::OTHER {
                w.set(caller);
            }
            was
        }))
    }

    pub(crate) fn now(caller: u8) -> Who {
        Who(WHO.with(|w| w.replace(caller)))
    }
}

impl Drop for Who {
    fn drop(&mut self) {
        WHO.with(|w| w.set(self.0));
    }
}

/// Kernel askings by caller ([`who`]), since the last line: askings, of them
/// on the submitting thread, nanoseconds, bytes walked, askings that found
/// (and reset) a page written, 4 KiB pages found written.
static BY_WHO: [[AtomicU64; WHO_COUNTS]; who::COUNT] = [const { [const { AtomicU64::new(0) }; WHO_COUNTS] }; who::COUNT];
const WHO_COUNTS: usize = 6;
const W_CALLS: usize = 0;
const W_SUB: usize = 1;
const W_NS: usize = 2;
const W_BYTES: usize = 3;
const W_RESETS: usize = 4;
const W_PAGES: usize = 5;

/// The split by caller per frame over `frames` (and it starts again), the
/// costliest first; `None` with nothing counted.
fn by_who_text(frames: f64) -> Option<String> {
    let mut all: Vec<(usize, [f64; WHO_COUNTS])> = BY_WHO
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let mut v = [0.0; WHO_COUNTS];
            for (v, c) in v.iter_mut().zip(c) {
                *v = c.swap(0, Ordering::Relaxed) as f64 / frames;
            }
            (i, v)
        })
        .filter(|(_, v)| v[W_CALLS] > 0.0)
        .collect();
    if all.is_empty() || frames <= 0.0 {
        return None;
    }
    all.sort_by(|a, b| b.1[W_NS].total_cmp(&a.1[W_NS]));
    Some(by_who_join(&all))
}

fn by_who_join(all: &[(usize, [f64; WHO_COUNTS])]) -> String {
    let parts: Vec<String> = all
        .iter()
        .map(|(i, v)| {
            format!(
                "{} {:.1} ({:.1} on the submitting thread) {:.2} ms over {:.0} MB, {:.1} resetting {:.0} pages",
                who::NAMES[*i],
                v[W_CALLS],
                v[W_SUB],
                v[W_NS] / 1e6,
                v[W_BYTES] / 1e6,
                v[W_RESETS],
                v[W_PAGES]
            )
        })
        .collect();
    format!("kernel askings of the write watch by caller per frame (VICTORY_SUBMIT_CLOCK): {}", parts.join("; "))
}

/// A kernel asking of `bytes` took `ns`, found `pages` (of 4 KiB) written,
/// or was refused.
pub(crate) fn kernel_asked(bytes: usize, pages: usize, ns: u64, refused: bool) {
    if !on() {
        return;
    }
    {
        let w = &BY_WHO[usize::from(WHO.with(Cell::get)).min(who::COUNT - 1)];
        w[W_CALLS].fetch_add(1, Ordering::Relaxed);
        w[W_SUB].fetch_add(u64::from(submitting()), Ordering::Relaxed);
        w[W_NS].fetch_add(ns, Ordering::Relaxed);
        w[W_BYTES].fetch_add(bytes as u64, Ordering::Relaxed);
        w[W_RESETS].fetch_add(u64::from(pages > 0), Ordering::Relaxed);
        w[W_PAGES].fetch_add(pages as u64, Ordering::Relaxed);
    }
    if LANDING.with(Cell::get) {
        add(L_CALLS, 1);
        add(L_NS, ns);
        add(L_BYTES, bytes as u64);
        add(L_PAGES, pages as u64);
    }
    if PRE.with(Cell::get) {
        add(PR_CALLS, 1);
        add(PR_NS, ns);
        add(PR_BYTES, bytes as u64);
        add(PR_PAGES, pages as u64);
    } else if asker() {
        add(A_CALLS, 1);
        add(A_NS, ns);
        add(A_BYTES, bytes as u64);
        add(A_PAGES, pages as u64);
    }
    if submitting() {
        add(K_CALLS, 1);
        add(K_BYTES, bytes as u64);
        add(K_PAGES, pages as u64);
        add(K_NS, ns);
        add(K_REFUSED, u64::from(refused));
    } else {
        add(O_CALLS, 1);
        add(O_NS, ns);
    }
}

/// This thread waited `ns` for another thread's asking.
pub(crate) fn hold_waited(ns: u64) {
    if on() && submitting() {
        add(HOLD_NS, ns);
    } else if on() && asker() {
        add(A_HOLD_NS, ns);
    }
}

/// The journal's lock, taken alone, was waited for `ns`.
pub(crate) fn journal_waited(ns: u64) {
    if on() && (submitting() || asker()) {
        add(J_WAITS, 1);
        add(J_NS, ns);
    }
}

/// An asking begun ahead was started `queued` ns after it was begun and
/// ran `run` ns.
pub(crate) fn first_ran(queued: u64, run: u64) {
    if on() {
        add(F_BEGUN, 1);
        add(F_QUEUED_NS, queued);
        add(F_RUN_NS, run);
    }
}

/// The submitting thread waited `ns` for an asking begun ahead that was not
/// made yet, `wake` ns of it after it was made.
pub(crate) fn first_waited(ns: u64, wake: u64) {
    if on() {
        add(F_WAITS, 1);
        add(F_WAIT_NS, ns);
        add(F_WAKE_NS, wake);
    }
}

/// A submission's asking found nothing for the kernel and was skipped.
pub(crate) fn asking_skipped() {
    if on() {
        add(E_SKIPPED, 1);
    }
}

/// Tests: protection changes of view memory on any thread, and their ns.
#[cfg(test)]
pub(crate) static PROTECTED_IN_TEST: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// A protection change of view memory took `ns`.
pub(crate) fn protected(ns: u64) {
    #[cfg(test)]
    {
        PROTECTED_IN_TEST[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        PROTECTED_IN_TEST[1].fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
    }
    if on() && submitting() {
        add(P_CALLS, 1);
        add(P_NS, ns);
    }
}

/// Refreshes in front of a submission's steps: `spans`, `textures`, and of
/// the spans those known to copy nothing.
pub(crate) fn refreshes(spans: usize, textures: usize, nothing: usize) {
    if on() {
        add(R_SPANS, spans as u64);
        add(R_TEXTURES, textures as u64);
        add(R_NOTHING, nothing as u64);
    }
}

/// Looks at the quiet groups answered `n` refreshes' questions alone
/// (`crate::watch`, counted a few dozen at a time on each thread).
pub(crate) fn quiet(n: u64) {
    if on() {
        add(R_QUIET, n);
    }
}

/// What the clock counted, per frame over `frames` (and it starts again):
/// ms per stage, and submissions. `None` while nothing was timed.
fn take(frames: f64) -> Option<(Vec<f64>, f64)> {
    let ns: Vec<u64> = CLOCK.iter().map(|n| n.swap(0, Ordering::Relaxed)).collect();
    let submissions = ns[STAGES.len()];
    if submissions == 0 || frames <= 0.0 {
        return None;
    }
    Some((ns[..STAGES.len()].iter().map(|&n| n as f64 / 1e6 / frames).collect(), submissions as f64 / frames))
}

/// The text of the line, from ms per stage and submissions per frame.
fn text(ms: &[f64], submissions: f64) -> String {
    let all: f64 = ms.iter().sum();
    let parts: Vec<String> = STAGES.iter().zip(ms).filter(|(_, ms)| **ms >= 0.005).map(|(name, ms)| format!("{name} {ms:.2}")).collect();
    format!(
        "the submitting thread by stage, ms per frame (VICTORY_SUBMIT_CLOCK; settles inside the stage they come in): {all:.1} in {submissions:.1} submissions: {}",
        parts.join(", ")
    )
}

/// The text of the stages on a processor (`VICTORY_CPU_CLOCK`), from wall
/// and on-processor ms per stage per frame.
fn cpu_text(wall: &[f64], cpu: &[f64]) -> String {
    let (all, all_cpu): (f64, f64) = (wall.iter().sum(), cpu.iter().sum());
    let parts: Vec<String> = STAGES
        .iter()
        .zip(wall.iter().zip(cpu))
        .filter(|(_, (w, _))| **w >= 0.05)
        .map(|(name, (w, c))| format!("{name} {c:.2}/{w:.2}"))
        .collect();
    format!(
        "the submitting thread by stage on a processor, ms per frame, on a processor/wall (VICTORY_CPU_CLOCK; a spin counts as on a          processor): {all_cpu:.1} of {all:.1} ({:.0}%), so {:.1} waiting: {}",
        if all > 0.0 { 100.0 * all_cpu / all } else { 0.0 },
        (all - all_cpu).max(0.0),
        parts.join(", ")
    )
}

/// The text of [`asking_line`], from the counts per frame.
fn asking_text(c: &[f64; ASK_COUNTS]) -> String {
    let mut line = format!(
        "the asking and the refreshes per frame (VICTORY_SUBMIT_CLOCK): on the submitting thread {:.1} kernel askings of the write watch over {:.0} MB \
         ({:.0} pages of 4 KiB found written, {:.1} refused), {:.2} ms in the kernel, {:.2} ms waiting for other threads' askings, \
         {:.1} protection changes of view memory {:.2} ms; other threads {:.1} askings {:.2} ms; refreshes in front {:.0} spans and {:.1} textures, \
         {:.0} known to copy nothing, {:.0} answered by the quiet groups alone (VICTORY_QUIET_GROUPS)",
        c[K_CALLS],
        c[K_BYTES] / 1e6,
        c[K_PAGES],
        c[K_REFUSED],
        c[K_NS] / 1e6,
        c[HOLD_NS] / 1e6,
        c[P_CALLS],
        c[P_NS] / 1e6,
        c[O_CALLS],
        c[O_NS] / 1e6,
        c[R_SPANS],
        c[R_TEXTURES],
        c[R_NOTHING],
        c[R_QUIET],
    );
    if c[F_BEGUN] > 0.0 || c[F_WAITS] > 0.0 {
        line += &format!(
            "; the asking begun ahead (VICTORY_ASK_FIRST): {:.1} begun, {:.2} ms queued, {:.2} ms running ({:.2} of it waiting for other threads' askings, {:.1} kernel askings {:.2} ms over {:.0} MB, {:.0} pages of 4 KiB found written), waited for {:.1} times {:.2} ms by the submitting thread ({:.2} ms of it waking after it was made); after it {:.1} made again whole {:.2} ms, {:.1} asked for more {:.2} ms",
            c[F_BEGUN],
            c[F_QUEUED_NS] / 1e6,
            c[F_RUN_NS] / 1e6,
            c[A_HOLD_NS] / 1e6,
            c[A_CALLS],
            c[A_NS] / 1e6,
            c[A_BYTES] / 1e6,
            c[A_PAGES],
            c[F_WAITS],
            c[F_WAIT_NS] / 1e6,
            c[F_WAKE_NS] / 1e6,
            c[F_AGAIN],
            c[F_AGAIN_NS] / 1e6,
            c[F_MORE],
            c[F_MORE_NS] / 1e6,
        );
    }
    if c[PR_BEGUN] > 0.0 {
        line += &format!(
            "; asked before the lock (VICTORY_ASK_PRE): {:.1} begun, {:.1} stopped short, {:.2} ms running, {:.1} kernel askings {:.2} ms over {:.0} MB, {:.0} pages of 4 KiB found written",
            c[PR_BEGUN],
            c[PR_CUT],
            c[PR_RUN_NS] / 1e6,
            c[PR_CALLS],
            c[PR_NS] / 1e6,
            c[PR_BYTES] / 1e6,
            c[PR_PAGES],
        );
    }
    if c[L_CALLS] > 0.0 || c[OA_CALLS] > 0.0 {
        line += &format!(
            "; the landings' kernel askings {:.1} {:.2} ms over {:.1} MB, {:.0} pages of 4 KiB found written (VICTORY_LAND_ASK_RUNS={}); begun with the other side in the kernel: the asking thread's {:.1} ({:.2} ms over {:.0} MB), the landings' {:.1} ({:.2} ms)",
            c[L_CALLS],
            c[L_NS] / 1e6,
            c[L_BYTES] / 1e6,
            c[L_PAGES],
            u8::from(crate::watch::land_ask_runs()),
            c[OA_CALLS],
            c[OA_NS] / 1e6,
            c[OA_BYTES] / 1e6,
            c[OL_CALLS],
            c[OL_NS] / 1e6,
        );
    }
    if c[J_WAITS] > 0.0 {
        line += &format!("; the journal's lock taken alone waited for {:.1} times {:.2} ms", c[J_WAITS], c[J_NS] / 1e6);
    }
    if c[E_SKIPPED] > 0.0 {
        line += &format!("; {:.1} askings with nothing for the kernel skipped (VICTORY_ASK_EMPTY_FAST)", c[E_SKIPPED]);
    }
    line
}

/// What the asking and the refreshes were made of, per frame over `frames`.
fn asking_line(frames: f64) -> Option<String> {
    let raw: Vec<u64> = ASKS.iter().map(|n| n.swap(0, Ordering::Relaxed)).collect();
    if frames <= 0.0 || raw.iter().all(|&n| n == 0) {
        return None;
    }
    let mut c = [0.0; ASK_COUNTS];
    for (c, n) in c.iter_mut().zip(raw) {
        *c = n as f64 / frames;
    }
    Some(asking_text(&c))
}

/// The clock's line and the joins' line, with the frame lines.
pub(super) fn line(frames: f64) {
    let taken = take(frames);
    if let Some((ms, submissions)) = &taken {
        tracing::info!("{}", text(ms, *submissions));
    }
    // `VICTORY_CPU_CLOCK`: the stages on a processor.
    if crate::cpuclock::on() {
        let cycles: Vec<f64> = CYCLES.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64).collect();
        if let (Some((ms, _)), Some(rate)) = (&taken, crate::cpuclock::cycles_per_ns()) {
            let cpu: Vec<f64> = cycles.iter().map(|c| c / rate / 1e6 / frames).collect();
            tracing::info!("{}", cpu_text(ms, &cpu));
        }
    }
    if let Some(asking) = asking_line(frames) {
        tracing::info!("{asking}");
    }
    if let Some(by_who) = by_who_text(frames) {
        tracing::info!("{by_who}");
    }
    // `VICTORY_WRITES_COMBINE`, `VICTORY_ASK_REST_ONE`.
    crate::watch::combine_writes_line(frames);
    // What `VICTORY_REFRESH_SPANS` asks instead of the copies' spans.
    super::sub_spans::line(frames);
    // What "copies in the card's memory" is made of.
    super::card_split::line(frames);
    // The refreshes' stages split (`VICTORY_REFRESH_SPLIT`).
    super::refresh_split::line(frames, taken.as_ref().map(|(ms, _)| (ms[AHEAD], ms[LAST])));
    // What the submitting thread's joins of the refreshes wait for (with
    // the split), and the refreshes' tail taken (`VICTORY_REFRESH_STEAL`).
    super::joins_seen::line(frames);
    super::steal::line(frames);
    // The refreshes balanced (`VICTORY_REFRESH_BALANCE`).
    crate::balance::line(frames);
    // The lists' steps by kind (`VICTORY_STEPS_SPLIT`), the guarding beside
    // (`VICTORY_GUARD_BESIDE`).
    super::steps_split::line(frames);
    super::steps_split::given_line(frames);
    crate::shadow::beside_own_line(frames);
    super::beside::line(frames);
    tracing::info!("{}", crate::join::line(frames));
    // (`VICTORY_WIDE_LINE`, `VICTORY_WIDE_THREADS`: counted either way.)
    tracing::info!("{}", crate::shadow::wide_line_line(frames));
    // The wide pool kept awake (`VICTORY_WIDE_HOT`).
    if crate::widehot::on() {
        tracing::info!("{}", crate::widehot::line(frames));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_stage_has_a_name_and_the_marks_are_in_range() {
        let marks = [
            LOCK, CARD_STEPS, FLIGHTS, SWEEP, GATHER, ASK, GUARD_AHEAD, UNDER, AHEAD_PLAN, AHEAD, STEPS, PRELUDE_PLAN, PRELUDE_RECORD, FILLS, LAST, SNAPSHOTS, CARD,
            CARD_SENDS, CARD_COMPARE, CARD_JOIN, HEAPS, SENDING, AFTER, BACK, GIVEN, ASK_RANGES, GATHER_WALK, GUARD_RANGES, GUARD_CLOSE, GUARD_KNOWN,
            GUARD_NOTED, UNDER_FIND, UNDER_KEPT,
        ];
        for (i, stage) in marks.into_iter().enumerate() {
            assert_eq!(stage, i, "the marks follow the stages' order");
        }
        assert_eq!(UNDER_KEPT, STAGES.len() - 1);
    }

    #[test]
    fn the_line_names_the_stages_that_took_time_and_sums_them() {
        let mut ms = vec![0.0; STAGES.len()];
        ms[LOCK] = 15.0;
        ms[STEPS] = 12.5;
        ms[CARD] = 4.25;
        let line = text(&ms, 38.0);
        assert!(line.contains("31.8 in 38.0 submissions"), "{line}");
        assert!(line.contains("the lock and the frame limit 15.00"), "{line}");
        assert!(line.contains("the lists' steps 12.50"), "{line}");
        assert!(line.contains("copies in the card's memory 4.25"), "{line}");
        assert!(!line.contains("snapshots"), "{line}");
    }

    #[test]
    fn the_asking_line_says_what_was_counted() {
        let mut c = [0.0; ASK_COUNTS];
        c[K_CALLS] = 12.0;
        c[K_BYTES] = 72e6;
        c[K_NS] = 2.5e6;
        c[P_CALLS] = 9.0;
        c[R_SPANS] = 700.0;
        c[R_NOTHING] = 640.0;
        c[R_QUIET] = 300.0;
        let line = asking_text(&c);
        assert!(line.contains("12.0 kernel askings of the write watch over 72 MB"), "{line}");
        assert!(line.contains("2.50 ms in the kernel"), "{line}");
        assert!(line.contains("9.0 protection changes"), "{line}");
        assert!(line.contains("700 spans"), "{line}");
        assert!(line.contains("640 known to copy nothing, 300 answered by the quiet groups"), "{line}");
        assert!(!line.contains("VICTORY_ASK_FIRST") && !line.contains("journal") && !line.contains("skipped"), "{line}");
        c[F_BEGUN] = 40.0;
        c[F_RUN_NS] = 6.5e6;
        c[A_HOLD_NS] = 4.0e6;
        c[F_WAITS] = 30.0;
        c[F_WAIT_NS] = 6.0e6;
        c[F_WAKE_NS] = 0.5e6;
        c[J_WAITS] = 3.0;
        c[J_NS] = 0.25e6;
        c[E_SKIPPED] = 20.0;
        let line = asking_text(&c);
        assert!(line.contains("40.0 begun"), "{line}");
        assert!(line.contains("6.50 ms running (4.00 of it waiting"), "{line}");
        assert!(line.contains("waited for 30.0 times 6.00 ms"), "{line}");
        assert!(line.contains("0.50 ms of it waking"), "{line}");
        assert!(line.contains("waited for 3.0 times 0.25 ms"), "{line}");
        assert!(line.contains("20.0 askings with nothing for the kernel skipped"), "{line}");
        assert!(!line.contains("VICTORY_ASK_PRE"), "{line}");
        c[A_BYTES] = 900e6;
        c[A_PAGES] = 2500.0;
        c[F_AGAIN] = 1.5;
        c[F_AGAIN_NS] = 0.75e6;
        c[F_MORE] = 4.0;
        c[F_MORE_NS] = 0.5e6;
        c[PR_BEGUN] = 22.0;
        c[PR_CUT] = 3.0;
        c[PR_RUN_NS] = 7.25e6;
        c[PR_CALLS] = 600.0;
        c[PR_NS] = 6.5e6;
        c[PR_BYTES] = 1200e6;
        c[PR_PAGES] = 2000.0;
        let line = asking_text(&c);
        assert!(line.contains("over 900 MB, 2500 pages of 4 KiB found written)"), "{line}");
        assert!(line.contains("after it 1.5 made again whole 0.75 ms, 4.0 asked for more 0.50 ms"), "{line}");
        assert!(line.contains("(VICTORY_ASK_PRE): 22.0 begun, 3.0 stopped short, 7.25 ms running, 600.0 kernel askings 6.50 ms over 1200 MB, 2000 pages"), "{line}");
        assert!(!line.contains("the landings'"), "{line}");
        c[L_CALLS] = 600.0;
        c[L_NS] = 6.0e6;
        c[L_BYTES] = 39.3e6;
        c[L_PAGES] = 5000.0;
        c[OA_CALLS] = 120.0;
        c[OA_NS] = 2.5e6;
        c[OA_BYTES] = 1500e6;
        c[OL_CALLS] = 90.0;
        c[OL_NS] = 1.25e6;
        let line = asking_text(&c);
        assert!(line.contains("the landings' kernel askings 600.0 6.00 ms over 39.3 MB, 5000 pages"), "{line}");
        assert!(line.contains("the asking thread's 120.0 (2.50 ms over 1500 MB), the landings' 90.0 (1.25 ms)"), "{line}");
    }

    #[test]
    fn the_split_by_caller_names_each_caller() {
        let mut a = [0.0; WHO_COUNTS];
        a[W_CALLS] = 300.0;
        a[W_SUB] = 2.0;
        a[W_NS] = 10.2e6;
        a[W_BYTES] = 120e6;
        a[W_RESETS] = 250.0;
        a[W_PAGES] = 900.0;
        let line = by_who_join(&[(usize::from(who::REFRESH), a)]);
        assert!(line.contains("copies' refreshes 300.0 (2.0 on the submitting thread) 10.20 ms over 120 MB, 250.0 resetting 900 pages"), "{line}");
        assert_eq!(who::NAMES.len(), who::COUNT);
        let outer = Who::of(who::TEXTURE);
        {
            let _inner = Who::of(who::WRITES);
            assert_eq!(WHO.with(Cell::get), who::TEXTURE);
            let _forced = Who::now(who::COMBINED);
            assert_eq!(WHO.with(Cell::get), who::COMBINED);
        }
        assert_eq!(WHO.with(Cell::get), who::TEXTURE);
        drop(outer);
        assert_eq!(WHO.with(Cell::get), who::OTHER);
    }

    #[test]
    fn kernel_askings_of_both_sides_are_told_apart() {
        if !on() {
            return;
        }
        // Not on either side: nothing counted.
        assert_eq!(kernel_entered(), (None, false));
        let landing = Landing::begin();
        let entered = kernel_entered();
        assert_eq!(entered, (Some(1), IN_KERNEL[0].load(Ordering::Acquire) > 0));
        kernel_left(entered, 4096, 10);
        drop(landing);
        assert_eq!(kernel_entered(), (None, false));
    }

    #[test]
    fn a_clock_puts_its_time_in_the_stages_it_went_through() {
        // Other tests that ran earlier on this thread may have timed a submission: start clean.
        let _ = take(1.0);
        let mut clock = Clock::begin();
        if clock.outer.is_none() {
            return;
        }
        assert!(submitting());
        std::thread::sleep(std::time::Duration::from_millis(2));
        clock.next(AHEAD_PLAN);
        std::thread::sleep(std::time::Duration::from_millis(2));
        // Marked from inside: only from the stage it names.
        here_from(STEPS, SNAPSHOTS);
        here_from(AHEAD_PLAN, AHEAD);
        std::thread::sleep(std::time::Duration::from_millis(2));
        drop(clock);
        assert!(!submitting());
        let (ms, submissions) = take(1.0).expect("one submission timed");
        assert_eq!(submissions, 1.0);
        assert!(ms[LOCK] >= 1.5 && ms[AHEAD_PLAN] >= 1.5 && ms[AHEAD] >= 1.5, "{ms:?}");
        assert!(ms.iter().enumerate().all(|(i, &m)| i == LOCK || i == AHEAD_PLAN || i == AHEAD || m == 0.0), "{ms:?}");
        assert!(take(1.0).is_none(), "taken: starts again");
    }

    #[test]
    fn the_card_stages_are_split_and_given_back() {
        let mut ms = vec![0.0; STAGES.len()];
        ms[CARD] = 1.0;
        ms[CARD_SENDS] = 2.5;
        ms[CARD_COMPARE] = 1.75;
        let line = text(&ms, 1.0);
        assert!(line.contains("copies in the card's memory 1.00"), "{line}");
        assert!(line.contains("copies in the card's memory: the sends 2.50"), "{line}");
        assert!(line.contains("copies in the card's memory: the compare 1.75"), "{line}");
        assert!(!line.contains("waited for"), "{line}");
        // (No clock on this thread: a `Back` does nothing.)
        drop(Back(CARD, &[CARD_SENDS, CARD_COMPARE]));
        assert!(!submitting());
    }
}
