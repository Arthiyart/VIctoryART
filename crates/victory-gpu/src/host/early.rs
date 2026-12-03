//! The next submission's refreshes made early, beside this one's steps,
//! copies in the card's memory and sending (`VICTORY_REFRESH_EARLY`, off by
//! default).
//!
//! # Why
//!
//! Our line thread works ~33 ms a frame and the card waits for it. Its
//! largest stage is "refreshes ahead of writes" (title memory copied into
//! the copies' CPU sides, 5 to 7 ms a frame), and nothing of it overlaps
//! the submission before: submission N+1's refreshes write CPU sides that
//! N's take (`Host::card_take`: what changed of the CPU sides copied into
//! N's own memory, `send`) and snapshots still read, and N's take comes
//! after N's steps (~4 ms) and with its copies in the card's memory (~2.5
//! ms). That is the line's dependency "D2".
//!
//! # What it does
//!
//! Once a submission's own refreshes ahead are done ([`begin`], on the line
//! thread, before its steps), the refreshes of the next submission in the
//! line (`crate::queue::behind_peek`) are begun on threads of their own
//! (`VICTORY_REFRESH_EARLY_THREADS`, 4 by default, at most 8), for the
//! copies that this submission leaves alone (below). They run while the
//! line thread does this submission's steps, fills, last refreshes,
//! snapshots, take and publishing. The next submission (whichever comes
//! next under the submission lock: [`settle`]) waits for them, if they are
//! not done, right after it takes the lock, before anything of its own.
//!
//! Its own refreshes then run exactly as without the switch, over every
//! range, those done early too. Nothing is taken out of them: a refresh
//! copies what the journal says changed since the copy last took it, so an
//! early one only leaves less for it (its ranges then "copy nothing", known
//! from the journal, the guards' bits or the stamps).
//!
//! # Why it is exact
//!
//! A refresh made early is a refresh of a copy at another moment, as the
//! wide pool's refreshes are already made beside the title's threads, the
//! landings and the faults: the journal's protocol (`crate::watch::writes`:
//! the asking's number taken with the range held, the bytes copied after,
//! what is written after the asking found by a later one, a guard's fault
//! noted at once) holds for it as for them. Whatever writes title memory
//! between the early refresh and the next submission's own (the title's
//! threads, a landing, our steps' writes, which the journal is told of) is
//! found by the next submission's asking and copied by its own refresh, as
//! when it is written between its asking and its refresh today.
//!
//! What must not change is what *this* submission does with the copies the
//! early refreshes write, and what its line thread does in order. So a copy
//! is refreshed early only if, for this submission and the next:
//! - this submission's lists name nothing of its title memory: no step of
//!   theirs (a refresh, a declared write, a title copy's source or
//!   destination, a fill's source, a placed copy, work on host memory)
//!   touches any 64 KiB block of the copy; and none of its steps writes
//!   title memory where that is not known (`Step::Run`: then nothing is
//!   made early). Its steps, last refreshes and snapshots then never read
//!   nor write the copy's CPU side, nor title memory under it.
//! - no shader was ever declared to write it, none may be writing it now
//!   (no flight's range is pending on it), the next submission's lists do
//!   not declare writes to it, no block of it is the card's
//!   (`crate::gpu_owned`), and the heap shows no view of it that shaders
//!   pick (`crate::picked::may_pick`): no declared range, snapshot,
//!   landing, merge, held-back word, compare or "before" of this submission
//!   reads it, and the next submission's refresh would leave out nothing
//!   of it that the early one copies.
//! - it is a copy in the card's memory, write-watched or guarded, not in
//!   place nor a window, and nothing changed of its CPU side that is not
//!   taken yet. It is then *held* (`crate::shadow::early_hold`) until the
//!   next submission begins: this submission's take leaves it (still
//!   touched) for the next take, so what the early refreshes write goes up
//!   with the next submission, as without the switch, and this one sends
//!   nothing of it, as without the switch (it changed nothing of it).
//!
//! The next submission's own steps are as before (its refreshes in front
//! find less to copy). If the next one under the lock is another
//! submission (one the title waits for), it begins by letting go of the
//! held copies too, and its own refreshes refresh what it reads: what the
//! early refreshes wrote then goes up with it, as a refresh of it would.
//!
//! One thing this submission does with copies is decided only in its
//! copies in the card's memory: what shaders write through views picked
//! from the heap ([`picked`]). A copy whose view the heap shows only after
//! the early refreshes were begun may come in it: the early refreshes are
//! waited for, and a range only looked at is left for a later turn (the
//! look misses nothing, it finds later); a declared one (which needs the
//! copy to have been shown before, so is not expected) lets the copy go at
//! once, so that this submission sends what was refreshed of it ahead of
//! its lists, and is counted ("declared").
//!
//! Not with what guards or asks of the next submissions beside the line
//! (`VICTORY_PIPE_ASK`, `VICTORY_PIPE_GUARD`, `VICTORY_GUARD_EARLY`,
//! `VICTORY_GUARD_BESIDE`), the card's own blocks
//! (`VICTORY_GPU_RESIDENT`), the up-copy check, or without sends from a
//! submission's own memory (`send::own`).
//!
//! # Check
//!
//! `VICTORY_REFRESH_EARLY=2`: at the next submission's refreshes in front
//! (if it is the one they were made for), the early ranges' CPU sides are
//! compared with title memory before them (what changed since: the title
//! wrote it after the early refresh, the next refresh copies it) and after
//! them (must be as for any refreshed range), with as many ranges refreshed
//! the ordinary way beside (left out for this submission's sake) after
//! them, as the control.
//!
//! # The line
//!
//! Per frame: what was begun and refused, spans, copies and MB made early,
//! the helpers' wall time (overlapped with the line thread) and their own
//! time, why copies were left out, what the line thread spent choosing and
//! waiting, and the check.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use super::{HostList, Step};
use crate::shadow::Shadow;

/// `VICTORY_REFRESH_EARLY`: 0 off, 1 on, 2 on with the check.
fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| mode_of(std::env::var("VICTORY_REFRESH_EARLY").ok().as_deref()))
}

fn mode_of(v: Option<&str>) -> u8 {
    match v.map(str::trim) {
        None | Some("" | "0") => 0,
        Some("2" | "check") => 2,
        Some(_) => 1,
    }
}

/// Whether the early refreshes are on, and can be.
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        mode() > 0
            && !super::double::on()
            && crate::shadow::cards()
            && super::send::own()
            && !super::pipe::on()
            && !super::pipe::guard_on()
            && !crate::watch::guard_early()
            && super::beside::guard_mode() == 0
            && !crate::gpu_owned::enabled()
            && !super::upcheck::on()
    })
}

/// `VICTORY_REFRESH_EARLY_THREADS`: the helpers.
fn threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| threads_of(std::env::var("VICTORY_REFRESH_EARLY_THREADS").ok().as_deref()))
}

fn threads_of(v: Option<&str>) -> usize {
    v.and_then(|v| v.trim().parse().ok()).unwrap_or(4).clamp(1, 8)
}

/// A refresh made early: the copy, title memory `[from, to)`.
type Span = (Arc<Shadow>, usize, usize);

/// One submission's early refreshes, shared by the helpers.
struct Work {
    spans: Vec<Span>,
    next: AtomicUsize,
    /// Helpers still at it.
    left: Mutex<usize>,
    done: Condvar,
    bytes: AtomicU64,
    /// The helpers' own time, summed.
    busy_ns: AtomicU64,
    began: std::time::Instant,
    /// From `began` to the last helper's end.
    wall_ns: AtomicU64,
}

impl Work {
    /// A helper's part: spans taken in turn until none is left.
    fn run(&self) {
        let started = std::time::Instant::now();
        loop {
            let i = self.next.fetch_add(1, Relaxed);
            let Some((shadow, from, to)) = self.spans.get(i) else {
                break;
            };
            // (A panic leaves the copy as a refresh cut short leaves it: the
            // next submission's own refresh copies what the journal says.)
            let copied = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| shadow.update(*from, *to - *from))).unwrap_or(0);
            self.bytes.fetch_add(copied as u64, Relaxed);
        }
        self.busy_ns.fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        let mut left = self.left.lock().unwrap_or_else(|e| e.into_inner());
        *left -= 1;
        if *left == 0 {
            self.wall_ns.store(self.began.elapsed().as_nanos() as u64, Relaxed);
            self.done.notify_all();
        }
    }

    /// Waits until every helper is done; whether it had to.
    fn wait(&self) -> bool {
        let mut left = self.left.lock().unwrap_or_else(|e| e.into_inner());
        let waited = *left > 0;
        while *left > 0 {
            left = self.done.wait(left).unwrap_or_else(|e| e.into_inner());
        }
        waited
    }
}

/// The helpers, each given every [`Work`] (`None` if they could not be
/// started).
fn helpers() -> Option<&'static Vec<Mutex<std::sync::mpsc::Sender<Arc<Work>>>>> {
    static HELPERS: OnceLock<Option<Vec<Mutex<std::sync::mpsc::Sender<Arc<Work>>>>>> = OnceLock::new();
    HELPERS
        .get_or_init(|| {
            (0..threads())
                .map(|n| {
                    let (send, works) = std::sync::mpsc::channel::<Arc<Work>>();
                    std::thread::Builder::new()
                        .name(format!("victory-early-{n}"))
                        .spawn(move || works.into_iter().for_each(|work| work.run()))
                        .ok()
                        .map(|_| Mutex::new(send))
                })
                .collect()
        })
        .as_ref()
}

/// The early refreshes begun and not yet waited for.
struct Running {
    /// The line's entry they were made for.
    entry: Option<u64>,
    work: Arc<Work>,
    /// The copies held ([`crate::shadow::early_hold`]).
    held: Vec<Arc<Shadow>>,
    /// With the check: ranges refreshed the ordinary way, to compare beside.
    control: Vec<Span>,
}

static RUNNING: Mutex<Option<Running>> = Mutex::new(None);
/// Whether [`RUNNING`] may hold one ([`settle`] looks only then).
static ANY: AtomicBool = AtomicBool::new(false);
/// With the check: the early ranges and the control, until the next
/// submission's refreshes in front.
static CHECKING: Mutex<Option<(Option<u64>, Arc<Work>, Vec<Span>)>> = Mutex::new(None);

/// Counters since the last line.
static C: [AtomicU64; 32] = [const { AtomicU64::new(0) }; 32];
const BEGINS: usize = 0;
const BEGUN: usize = 1;
const REFUSED_RUN: usize = 2;
const REFUSED_NO_ENTRY: usize = 3;
const REFUSED_EMPTY: usize = 4;
const SPANS: usize = 5;
const COPIES: usize = 6;
const BYTES: usize = 7;
const WALL_NS: usize = 8;
const BUSY_NS: usize = 9;
const OUT_WRITTEN: usize = 10;
const OUT_TOUCHED: usize = 11;
const OUT_DIRTY: usize = 12;
const OUT_PICKED: usize = 13;
const OUT_KIND: usize = 14;
const LINE_NS: usize = 15;
const WAIT_NS: usize = 16;
const WAITS: usize = 17;
const PICKED_NS: usize = 18;
const LOOKS_LEFT: usize = 19;
const DECLARED: usize = 20;
const CHECKED: usize = 21;
const BEFORE_BYTES: usize = 22;
const BEFORE_DIFF: usize = 23;
const AFTER_BYTES: usize = 24;
const AFTER_DIFF: usize = 25;
const CONTROL_SPANS: usize = 26;
const CONTROL_BYTES: usize = 27;
const CONTROL_DIFF: usize = 28;
const NOT_CHECKED: usize = 29;
const REFUSED_NO_HELPERS: usize = 30;

/// The 64 KiB blocks of title memory a submission's steps name.
const BLOCK: usize = 64 << 10;

/// `[at, at + len)` widened to whole 64 KiB blocks.
fn blocks(at: usize, len: usize) -> (usize, usize) {
    (at / BLOCK * BLOCK, (at.saturating_add(len)).div_ceil(BLOCK) * BLOCK)
}

/// Sorted, joined where they touch.
fn joined(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    ranges.retain(|r| r.0 < r.1);
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (a, b) in ranges {
        match out.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// Whether `[from, to)` meets one of `sorted` (joined, in order).
fn meets(sorted: &[(usize, usize)], from: usize, to: usize) -> bool {
    let i = sorted.partition_point(|r| r.1 <= from);
    sorted.get(i).is_some_and(|r| r.0 < to)
}

/// The title memory (64 KiB blocks, joined) that `runs`' steps name, or
/// `None` if one of them writes title memory where that is not known.
fn named(runs: &[&HostList]) -> Option<Vec<(usize, usize)>> {
    let mut out = Vec::new();
    for list in runs {
        let deferred = list.deferred();
        for step in &deferred.copies {
            match step {
                Step::Copy(dst, src, len) => {
                    out.push(blocks(*dst, *len));
                    out.push(blocks(*src, *len));
                }
                Step::Fill(_, src, len, _) => out.push(blocks(*src, *len)),
                Step::Refresh(_, at, len) | Step::GpuWrite(_, at, len) => out.push(blocks(*at, *len)),
                Step::Run(_) => return None,
                Step::Host(_, (from, to)) => {
                    if from < to {
                        out.push(blocks(*from, to - from));
                    }
                }
                Step::Texture(_) => {}
                Step::Placed(p) => {
                    out.push(blocks(p.dst, p.len));
                    out.push(blocks(p.src, p.len));
                }
            }
        }
    }
    Some(joined(out))
}

/// The next submission's refreshes, per copy (joined), and the copies its
/// lists declare writes to (by address of the copy).
fn wanted(lists: &[&HostList]) -> (Vec<Span>, std::collections::HashSet<usize>) {
    let mut refreshes: Vec<(usize, Arc<Shadow>, usize, usize)> = Vec::new();
    let mut written = std::collections::HashSet::new();
    for list in lists {
        let deferred = list.deferred();
        for step in &deferred.copies {
            match step {
                Step::Refresh(shadow, at, len) if *len > 0 => refreshes.push((Arc::as_ptr(shadow) as usize, shadow.clone(), *at, *at + *len)),
                Step::GpuWrite(shadow, ..) => {
                    written.insert(Arc::as_ptr(shadow) as usize);
                }
                _ => {}
            }
        }
    }
    refreshes.sort_unstable_by_key(|r| (r.0, r.2));
    let mut spans: Vec<(usize, Span)> = Vec::new();
    for (key, shadow, from, to) in refreshes {
        match spans.last_mut() {
            Some((k, last)) if *k == key && from <= last.2 => last.2 = last.2.max(to),
            _ => spans.push((key, (shadow, from, to))),
        }
    }
    (spans.into_iter().map(|s| s.1).collect(), written)
}

/// Why a copy is left out, if it is.
fn left_out(shadow: &Shadow, written: &std::collections::HashSet<usize>, named: &[(usize, usize)]) -> Option<usize> {
    if written.contains(&(std::ptr::from_ref(shadow) as usize)) || shadow.written() || shadow.writes_pending() {
        return Some(OUT_WRITTEN);
    }
    if !shadow.carded() || shadow.in_place() || shadow.is_window() || shadow.unwatched() || shadow.has_owned() {
        return Some(OUT_KIND);
    }
    if crate::picked::may_pick(shadow.id()) {
        return Some(OUT_PICKED);
    }
    let (start, len) = shadow.span();
    let (from, to) = blocks(start as usize, len as usize);
    if meets(named, from, to) {
        return Some(OUT_TOUCHED);
    }
    None
}

/// On the line thread, once this submission's refreshes ahead are done and
/// before its steps: the next submission's refreshes of the copies this one
/// leaves alone begun on the helpers (see the module).
pub(super) fn begin(runs: &[&HostList]) {
    if !on() {
        return;
    }
    let started = std::time::Instant::now();
    C[BEGINS].fetch_add(1, Relaxed);
    begin_timed(runs);
    C[LINE_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
}

fn begin_timed(runs: &[&HostList]) {
    // (One at a time: the next submission waited for the last.)
    if ANY.load(Relaxed) {
        return;
    }
    let Some(named) = named(runs) else {
        C[REFUSED_RUN].fetch_add(1, Relaxed);
        return;
    };
    let running = crate::queue::behind_running();
    let mut next: Option<(u64, Vec<Span>, std::collections::HashSet<usize>)> = None;
    crate::queue::behind_peek(1, &mut |number, lists| {
        if next.is_none() && Some(number) != running {
            let (spans, written) = wanted(lists);
            next = Some((number, spans, written));
        }
    });
    let Some((entry, candidates, written)) = next else {
        C[REFUSED_NO_ENTRY].fetch_add(1, Relaxed);
        return;
    };
    let check = mode() == 2;
    let mut spans: Vec<Span> = Vec::new();
    let mut held: Vec<Arc<Shadow>> = Vec::new();
    let mut control: Vec<Span> = Vec::new();
    let mut last: Option<(usize, bool)> = None;
    for (shadow, from, to) in candidates {
        let key = Arc::as_ptr(&shadow) as usize;
        // (The spans of a copy come together: it is looked at once.)
        let take = match last {
            Some((k, take)) if k == key => take,
            _ => {
                let why = left_out(&shadow, &written, &named).or_else(|| (!crate::shadow::early_hold(&shadow)).then_some(OUT_DIRTY));
                if let Some(why) = why {
                    C[why].fetch_add(1, Relaxed);
                }
                let take = why.is_none();
                if take {
                    held.push(shadow.clone());
                }
                last = Some((key, take));
                if !take && check && matches!(why, Some(OUT_TOUCHED | OUT_DIRTY)) {
                    control.push((shadow.clone(), from, to));
                }
                take
            }
        };
        if take {
            spans.push((shadow, from, to));
        }
    }
    if spans.is_empty() {
        C[REFUSED_EMPTY].fetch_add(1, Relaxed);
        return;
    }
    let Some(helpers) = helpers().filter(|h| !h.is_empty()) else {
        held.iter().for_each(|s| crate::shadow::early_let_go(s));
        C[REFUSED_NO_HELPERS].fetch_add(1, Relaxed);
        return;
    };
    // The longest first: the helpers end together.
    spans.sort_by_key(|s| std::cmp::Reverse(s.2 - s.1));
    control.truncate(spans.len());
    C[BEGUN].fetch_add(1, Relaxed);
    C[SPANS].fetch_add(spans.len() as u64, Relaxed);
    C[COPIES].fetch_add(held.len() as u64, Relaxed);
    let work = Arc::new(Work {
        spans,
        next: AtomicUsize::new(0),
        left: Mutex::new(helpers.len()),
        done: Condvar::new(),
        bytes: AtomicU64::new(0),
        busy_ns: AtomicU64::new(0),
        began: std::time::Instant::now(),
        wall_ns: AtomicU64::new(0),
    });
    for helper in helpers {
        if helper.lock().unwrap_or_else(|e| e.into_inner()).send(work.clone()).is_err() {
            // (A helper gone: its part is done by the others; it counts as
            // done.)
            work.left_one();
        }
    }
    *RUNNING.lock().unwrap_or_else(|e| e.into_inner()) = Some(Running { entry: Some(entry), work, held, control });
    ANY.store(true, Relaxed);
}

impl Work {
    /// A helper that will not come counts as done.
    fn left_one(&self) {
        let mut left = self.left.lock().unwrap_or_else(|e| e.into_inner());
        *left = left.saturating_sub(1);
        if *left == 0 {
            // (No helper ran: the spans are left undone, which only leaves
            // more for the next submission's own refreshes.)
            self.wall_ns.store(self.began.elapsed().as_nanos() as u64, Relaxed);
            self.done.notify_all();
        }
    }
}

/// At the start of every submission, with the submission lock held: the
/// early refreshes begun by the one before waited for, and their copies
/// let go (the take of this one takes them).
pub(super) fn settle() {
    if !ANY.load(Relaxed) {
        return;
    }
    let Some(running) = RUNNING.lock().unwrap_or_else(|e| e.into_inner()).take() else {
        ANY.store(false, Relaxed);
        return;
    };
    let began = std::time::Instant::now();
    if running.work.wait() {
        C[WAITS].fetch_add(1, Relaxed);
        C[WAIT_NS].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
    }
    crate::shadow::early_release();
    ANY.store(false, Relaxed);
    C[BYTES].fetch_add(running.work.bytes.load(Relaxed), Relaxed);
    C[WALL_NS].fetch_add(running.work.wall_ns.load(Relaxed), Relaxed);
    C[BUSY_NS].fetch_add(running.work.busy_ns.load(Relaxed), Relaxed);
    drop(running.held);
    if mode() == 2 {
        let mut slot = CHECKING.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_some() {
            C[NOT_CHECKED].fetch_add(1, Relaxed);
        }
        *slot = Some((running.entry, running.work, running.control));
    }
}

/// In this submission's copies in the card's memory, the ranges of views
/// picked from the heap known (`crate::picked::declare`), before anything
/// is done with them: one of a copy held for the early refreshes waits for
/// them; looked at only, it is left for a later turn; declared, the copy
/// is let go, so that this submission sends what was refreshed of it.
pub(super) fn picked(picked: &mut crate::picked::Ranges) {
    if !ANY.load(Relaxed) || picked.written.is_empty() && picked.looked.is_empty() {
        return;
    }
    let running = RUNNING.lock().unwrap_or_else(|e| e.into_inner());
    let Some(running) = running.as_ref() else {
        return;
    };
    let held = |s: &Arc<Shadow>| running.held.iter().any(|h| Arc::ptr_eq(h, s));
    if !picked.written.iter().chain(&picked.looked).any(|p| held(&p.0)) {
        return;
    }
    let began = std::time::Instant::now();
    running.work.wait();
    C[PICKED_NS].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
    let before = picked.looked.len();
    picked.looked.retain(|p| !held(&p.0));
    C[LOOKS_LEFT].fetch_add((before - picked.looked.len()) as u64, Relaxed);
    for p in picked.written.iter().filter(|p| held(&p.0)) {
        crate::shadow::early_let_go(&p.0);
        C[DECLARED].fetch_add(1, Relaxed);
    }
}

/// With the check, at the next submission's refreshes in front: `after`
/// false before them, true after them (see the module).
pub(super) fn check_at(after: bool) {
    if mode() != 2 || !on() {
        return;
    }
    let mut slot = CHECKING.lock().unwrap_or_else(|e| e.into_inner());
    let Some((entry, work, control)) = slot.as_ref() else {
        return;
    };
    if crate::queue::behind_running() != *entry {
        if after {
            slot.take();
            C[NOT_CHECKED].fetch_add(1, Relaxed);
        }
        return;
    }
    let compare = |spans: &[Span]| -> (u64, u64) {
        spans.iter().fold((0, 0), |(c, d), (shadow, from, to)| {
            let (compared, differing) = shadow.early_differing(*from, *to);
            (c + compared as u64, d + differing as u64)
        })
    };
    let (compared, differing) = compare(&work.spans);
    if after {
        C[CHECKED].fetch_add(work.spans.len() as u64, Relaxed);
        C[AFTER_BYTES].fetch_add(compared, Relaxed);
        C[AFTER_DIFF].fetch_add(differing, Relaxed);
        let (compared, differing) = compare(control);
        C[CONTROL_SPANS].fetch_add(control.len() as u64, Relaxed);
        C[CONTROL_BYTES].fetch_add(compared, Relaxed);
        C[CONTROL_DIFF].fetch_add(differing, Relaxed);
        slot.take();
    } else {
        C[BEFORE_BYTES].fetch_add(compared, Relaxed);
        C[BEFORE_DIFF].fetch_add(differing, Relaxed);
    }
}

/// The frame line's words.
pub(super) fn line(frames: f64) {
    let c: Vec<f64> = C.iter().map(|n| n.swap(0, Relaxed) as f64).collect();
    if frames <= 0.0 || !on() {
        return;
    }
    tracing::info!("{}", text(&c, frames, mode(), threads(), crate::shadow::early_skipped()));
}

fn text(c: &[f64], frames: f64, mode: u8, threads: usize, skipped: u64) -> String {
    let per = |i: usize| c[i] / frames;
    let ms = |i: usize| c[i] / 1e6 / frames;
    let mb = |i: usize| c[i] / frames / (1 << 20) as f64;
    let mut line = format!(
        "the next submission's refreshes made early per frame (VICTORY_REFRESH_EARLY={mode}, {threads} threads): {:.1} begun of {:.1} submissions \
         (refused: {:.1} a step writes title memory where it is not known, {:.1} no next submission in the line, {:.1} nothing left to do early, {:.1} no helpers); \
         {:.0} ranges of {:.0} copies, {:.2} MB copied early, {:.2} ms overlapped with the line ({:.2} ms of the helpers' own); \
         copies left out: {:.0} written by shaders, {:.0} touched by the submission before, {:.0} changed and not taken, {:.0} with views picked from the heap, {:.0} other kinds; \
         the line spent {:.3} ms choosing and waited {:.3} ms for the helpers ({:.1} times), {:.3} ms at picked views ({:.1} looks left for later, {:.1} declared); \
         takes that left a held copy {skipped} in all",
        per(BEGUN),
        per(BEGINS),
        per(REFUSED_RUN),
        per(REFUSED_NO_ENTRY),
        per(REFUSED_EMPTY),
        per(REFUSED_NO_HELPERS),
        per(SPANS),
        per(COPIES),
        mb(BYTES),
        ms(WALL_NS),
        ms(BUSY_NS),
        per(OUT_WRITTEN),
        per(OUT_TOUCHED),
        per(OUT_DIRTY),
        per(OUT_PICKED),
        per(OUT_KIND),
        ms(LINE_NS),
        ms(WAIT_NS),
        per(WAITS),
        ms(PICKED_NS),
        per(LOOKS_LEFT),
        per(DECLARED),
    );
    if mode == 2 {
        line.push_str(&format!(
            "; check: {:.0} early ranges, before the next submission's refreshes {:.0} bytes of {:.2} MB differ, after them {:.0} of {:.2} MB \
             (control: {:.0} ranges, {:.0} bytes of {:.2} MB), {:.1} not checked (another submission came first)",
            per(CHECKED),
            per(BEFORE_DIFF),
            mb(BEFORE_BYTES),
            per(AFTER_DIFF),
            mb(AFTER_BYTES),
            per(CONTROL_SPANS),
            per(CONTROL_DIFF),
            mb(CONTROL_BYTES),
            per(NOT_CHECKED),
        ));
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switches_read_as_documented() {
        assert_eq!(mode_of(None), 0);
        assert_eq!(mode_of(Some("0")), 0);
        assert_eq!(mode_of(Some("1")), 1);
        assert_eq!(mode_of(Some(" 2")), 2);
        assert_eq!(mode_of(Some("check")), 2);
        assert_eq!(mode_of(Some("yes")), 1);
        assert_eq!(threads_of(None), 4);
        assert_eq!(threads_of(Some("0")), 1);
        assert_eq!(threads_of(Some("99")), 8);
        assert_eq!(threads_of(Some("3")), 3);
    }

    #[test]
    fn blocks_and_meetings() {
        assert_eq!(blocks(0x1_0010, 0x10), (0x1_0000, 0x2_0000));
        assert_eq!(blocks(0x2_0000, 0x1_0000), (0x2_0000, 0x3_0000));
        let named = joined(vec![(0x3_0000, 0x4_0000), (0x1_0000, 0x2_0000), (0x2_0000, 0x2_8000), (5, 5)]);
        assert_eq!(named, vec![(0x1_0000, 0x2_8000), (0x3_0000, 0x4_0000)]);
        assert!(meets(&named, 0x2_7fff, 0x2_9000));
        assert!(!meets(&named, 0x2_8000, 0x3_0000));
        assert!(meets(&named, 0, 0x5_0000));
        assert!(!meets(&named, 0x4_0000, 0x9_0000));
        assert!(!meets(&[], 0, usize::MAX));
    }

    #[test]
    fn the_line_says_per_frame() {
        let mut c = [0.0; 32];
        c[BEGINS] = 40.0;
        c[BEGUN] = 30.0;
        c[SPANS] = 600.0;
        c[BYTES] = 20.0 * (1 << 20) as f64;
        c[WALL_NS] = 8e6;
        c[AFTER_DIFF] = 0.0;
        let line = text(&c, 2.0, 2, 4, 7);
        assert!(line.contains("(VICTORY_REFRESH_EARLY=2, 4 threads): 15.0 begun of 20.0 submissions"), "{line}");
        assert!(line.contains("300 ranges"), "{line}");
        assert!(line.contains("10.00 MB copied early, 4.00 ms overlapped"), "{line}");
        assert!(line.contains("; check: "), "{line}");
        assert!(line.contains("held copy 7 in all"), "{line}");
        assert!(!text(&c, 2.0, 1, 4, 0).contains("check"));
    }

    /// Offline microbenchmark (ignored; `cargo test --release -p
    /// victory-gpu refresh_early_bench -- --ignored --nocapture
    /// --test-threads=1`): what the early refreshes cost the line thread
    /// beside them. The line's steps and copies are mostly moving bytes
    /// (`BENCH_LINE_MB`, 24 by default, copied plain memory to plain memory
    /// in 256 KiB pieces); the early refreshes move a frame's refreshed bytes
    /// (`BENCH_EARLY_MB`, 40 by default, in 1,000 ranges) on
    /// `BENCH_THREADS` (4) helpers. Prints the line's time alone and beside
    /// them, and the helpers' wall time beside the line.
    #[test]
    #[ignore]
    fn refresh_early_bench() {
        let knob = |name: &str, or: usize| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(or);
        let line_len = knob("BENCH_LINE_MB", 24) << 20;
        let early_len = knob("BENCH_EARLY_MB", 40) << 20;
        let helpers = knob("BENCH_THREADS", 4).max(1);
        let frames = knob("BENCH_FRAMES", 30);
        let touch = |v: &mut Vec<u8>| v.iter_mut().step_by(4096).for_each(|b| *b = 1);
        let mut line_src = vec![0u8; line_len];
        let mut line_dst = vec![0u8; line_len];
        touch(&mut line_src);
        touch(&mut line_dst);
        let title: Arc<Vec<u8>> = Arc::new({
            let mut v = vec![2u8; early_len];
            touch(&mut v);
            v
        });
        let line = |src: &[u8], dst: &mut [u8]| -> f64 {
            let t = std::time::Instant::now();
            for (s, d) in src.chunks(256 << 10).zip(dst.chunks_mut(256 << 10)) {
                d.copy_from_slice(s);
            }
            t.elapsed().as_secs_f64() * 1e3
        };
        let median = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        let alone = median((0..frames).map(|_| line(&line_src, &mut line_dst)).collect());
        let ranges = 1000usize;
        let piece = early_len / ranges;
        let mut beside = Vec::new();
        let mut walls = Vec::new();
        for _ in 0..frames {
            let next = Arc::new(AtomicUsize::new(0));
            let began = std::time::Instant::now();
            let threads: Vec<_> = (0..helpers)
                .map(|_| {
                    let (next, title) = (next.clone(), title.clone());
                    std::thread::spawn(move || {
                        let mut side = vec![0u8; piece];
                        loop {
                            let i = next.fetch_add(1, Relaxed);
                            if i >= ranges {
                                break;
                            }
                            side.copy_from_slice(&title[i * piece..(i + 1) * piece]);
                            std::hint::black_box(&side);
                        }
                        began.elapsed().as_secs_f64() * 1e3
                    })
                })
                .collect();
            beside.push(line(&line_src, &mut line_dst));
            walls.push(threads.into_iter().map(|t| t.join().unwrap()).fold(0.0, f64::max));
        }
        println!(
            "refresh_early_bench: the line's {} MB alone {alone:.2} ms, beside {helpers} helpers moving {} MB {:.2} ms; the helpers' wall {:.2} ms",
            line_len >> 20,
            early_len >> 20,
            median(beside),
            median(walls),
        );
    }

    /// The helpers take every span once, however many they are, and the
    /// wait ends when the last is done.
    #[test]
    fn a_work_is_done_once_by_all_helpers() {
        let work = Arc::new(Work {
            spans: Vec::new(),
            next: AtomicUsize::new(0),
            left: Mutex::new(3),
            done: Condvar::new(),
            bytes: AtomicU64::new(0),
            busy_ns: AtomicU64::new(0),
            began: std::time::Instant::now(),
            wall_ns: AtomicU64::new(0),
        });
        let threads: Vec<_> = (0..2)
            .map(|_| {
                let w = work.clone();
                std::thread::spawn(move || w.run())
            })
            .collect();
        work.left_one();
        work.wait();
        threads.into_iter().for_each(|t| t.join().unwrap());
        assert_eq!(*work.left.lock().unwrap(), 0);
        assert!(!work.wait());
    }
}
