//! The copies' CPU sides written for the next submission while this one is
//! prepared and taken (`VICTORY_REFRESH_DOUBLE`, off by default): the next
//! submission's refreshes made early, beside this one's steps, copies in the
//! card's memory and handing over.
//!
//! # Why
//!
//! Our line thread works ~33 ms a frame and the card waits for it; for 60
//! frames a second it must work ~16 ms, so submission N+1's preparation must
//! run beside N's. Its largest stage, "refreshes ahead of writes" (title
//! memory copied into the copies' CPU sides, 5 to 10 ms a frame), could not:
//! N's take (`Host::card_take`, `send::take`) copies what changed of the CPU
//! sides into N's own memory after N's steps, and a refresh of N+1 made
//! before it would put N+1's bytes into N's take. `VICTORY_REFRESH_EARLY`
//! (`early`) went round it by whole copies: only copies N leaves alone, held
//! out of N's take. In game that was 0.05 to 4 MB a frame of ~50, 14 of 19
//! submissions having nothing to do early (~100 copies a frame left out as
//! ever written by shaders, ~100 of other kinds).
//!
//! # What it does: two takes' worth of notes on one side, at the byte
//!
//! A CPU side is one buffer, but what changed of it is now noted for two
//! takes: `dirty` (the take of the submission being prepared, N) and
//! `next` (the take after it, N+1's: `crate::shadow::sides_next`). The early
//! refreshes run on threads of their own (`VICTORY_REFRESH_DOUBLE_THREADS`, 4
//! by default, at most 8) and what they change goes on `next`; once they are
//! all done, at the start of the next submission ([`settle`]), `next` goes on
//! `dirty`, so it goes up with N+1's take, as if N+1's own refreshes had
//! found it.
//!
//! An early refresh never writes what N's take reads: it writes only outside
//! the 4 KiB pages of `dirty` (what N's take is to take) and of what N's take
//! took and may still be reading (`taking`, noted by the take itself under
//! the copy's lock while early refreshes may run, and kept until they are
//! done): `crate::shadow::Shadow::sides_gaps`. Those pages are what N
//! refreshed and changed; N+1's refresh of them finds little new but what
//! the title wrote after N's asking, which N+1's own refresh copies, as
//! without the switch.
//!
//! So N's take takes exactly what it took without the switch: the same
//! ranges (`dirty` holds nothing of the early refreshes), with the same bytes
//! (no early refresh writes a page of them). And N's lists see on the card
//! what they saw without the switch, wherever they read, through views picked
//! from the heap too.
//!
//! # When, and what is left out
//!
//! Two turns, gathered on the line thread once N's own refreshes ahead are
//! done ([`begin`]: N+1's refresh steps, N's steps' title ranges), planned and
//! made on the helpers:
//! 1. at once, beside N's steps, fills and last refreshes: N+1's refreshed
//!    ranges outside every 64 KiB block that N's steps name (a refresh, a
//!    declared write, a title copy's ends, a fill's source, a placed copy,
//!    work on host memory). N's steps then never write what the early
//!    refreshes write, nor refresh it after them (a refresh of N after an
//!    early one would find the journal's notes taken and leave N's take
//!    without what it would have taken). None if one of N's steps writes
//!    title memory where that is not known (`Step::Run`).
//! 2. once N's last refreshes are done ([`flushed`]), beside N's snapshots,
//!    copies in the card's memory and handing over: the rest, but for N's
//!    placed copies' blocks (put into CPU sides after N's take).
//!
//! What the refresh itself leaves out stays out: ranges shaders of flights
//! in the air may write, N's declared writes (in turn 2 they are declared
//! by then; in turn 1 their blocks are left out). What else is left out,
//! by copy: one with no side in the card's memory (the card reads such a
//! side, a window in its memory the CPU maps, or the PC's memory, while
//! early refreshes would write it), in place, unwatched (copied whole by
//! every refresh: an early one only adds), with blocks the card owns, or
//! one found written through views picked from the heap
//! (`crate::picked::may_write`: N declares such writes only in its copies
//! in the card's memory, after the early refreshes began, and N+1's take of
//! title bytes would go up over what N's shaders wrote). One found so only
//! after the turns were planned ([`picked`]): the early refreshes are
//! waited for and what they changed of it goes with N's take, before N's
//! shaders (counted, "declared late"; not expected).
//!
//! The journal's protocol holds for an early refresh as for any refresh made
//! beside the title, the landings and the faults (`crate::watch::writes`):
//! what is written after its look is found by N+1's own asking and copied by
//! N+1's own refresh. A landing leaves out `next`'s ranges as it leaves out
//! `dirty`'s (title bytes still to go up). An early refresh stays on its
//! thread (`crate::shadow::sides_next`; no part on the wide pool), so all it
//! changes is noted on `next`.
//!
//! Not with what guards or asks of the next submissions beside the line
//! (`VICTORY_PIPE_ASK`, `VICTORY_PIPE_GUARD`, `VICTORY_GUARD_EARLY`,
//! `VICTORY_GUARD_BESIDE`), the card's own blocks (`VICTORY_GPU_RESIDENT`),
//! the up-copy check, or without sends from a submission's own memory
//! (`send::own`). With it `VICTORY_REFRESH_EARLY` is off.
//!
//! # Check
//!
//! `VICTORY_REFRESH_DOUBLE=2`:
//! - each early refresh first keeps the CPU side's bytes it may write (up to
//!   64 MB a turn); at N's take, every range taken is compared with them
//!   where it meets them: the bytes as they were before any early refresh
//!   (what the take took without the switch, if nothing else wrote them
//!   since) against the bytes the take reads now. Bytes compared, bytes that
//!   differ, and bytes of the take on what the early refreshes noted changed
//!   (must be 0; checked again when they are all done, against all N took);
//! - at N+1's refreshes in front (if it is the one they were made for), the
//!   early refreshes' ranges compared with title memory after them (as for
//!   any refreshed range: what differs was written after the look).
//! `VICTORY_SEND_TAKE_BESIDE=check` beside it compares each take's memory
//! with the CPU sides it came from once its copies are done.
//!
//! # The line
//!
//! Per frame: turns begun and why not, ranges and MB made early in each
//! turn, what was left out (copies, MB), the helpers' wall time beside the
//! line and their own time, what the line thread spent gathering and
//! waiting, the MB put on `dirty` for N+1, the submissions' own refreshes
//! ahead (ms, with and without a turn before them) and the check.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use super::{HostList, Step};
use crate::shadow::Shadow;

/// `VICTORY_REFRESH_DOUBLE`: 0 off, 1 on, 2 on with the check.
fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| mode_of(std::env::var("VICTORY_REFRESH_DOUBLE").ok().as_deref()))
}

fn mode_of(v: Option<&str>) -> u8 {
    match v.map(str::trim) {
        None | Some("" | "0") => 0,
        Some("2" | "check") => 2,
        Some(_) => 1,
    }
}

/// Whether the early refreshes on two takes' notes are on, and can be.
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        mode() > 0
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

/// `VICTORY_REFRESH_DOUBLE_THREADS`: the helpers.
fn threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| threads_of(std::env::var("VICTORY_REFRESH_DOUBLE_THREADS").ok().as_deref()))
}

fn threads_of(v: Option<&str>) -> usize {
    v.and_then(|v| v.trim().parse().ok()).unwrap_or(4).clamp(1, 8)
}

/// A refresh: the copy, title memory `[from, to)`.
type Span = (Arc<Shadow>, usize, usize);

/// The 64 KiB blocks of title memory a submission's steps name.
const BLOCK: usize = 64 << 10;

/// What the check keeps of the CPU sides, at most, a turn.
const CHECK_MOST: u64 = 64 << 20;

/// `[at, at + len)` widened to whole 64 KiB blocks.
fn blocks(at: usize, len: usize) -> (usize, usize) {
    (at / BLOCK * BLOCK, at.saturating_add(len).div_ceil(BLOCK) * BLOCK)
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

/// `[from, to)` cut by `sorted` (joined, in order): the parts outside them
/// onto `outside`, the parts inside onto `inside`.
fn split(sorted: &[(usize, usize)], from: usize, to: usize, outside: &mut Vec<(usize, usize)>, inside: &mut Vec<(usize, usize)>) {
    let mut at = from;
    let first = sorted.partition_point(|r| r.1 <= from);
    for &(a, b) in &sorted[first..] {
        if a >= to {
            break;
        }
        if a > at {
            outside.push((at, a));
        }
        let (a, b) = (a.max(at), b.min(to));
        if a < b {
            inside.push((a, b));
        }
        at = at.max(b);
        if at >= to {
            break;
        }
    }
    if at < to {
        outside.push((at, to));
    }
}

/// What the line thread gathers for a turn: the helpers plan it.
struct Gathered {
    /// The next submission's refreshes: copy, from, to (as its steps have
    /// them, neighbours of one copy joined).
    wanted: Vec<Span>,
    /// The 64 KiB blocks this submission's steps name (not joined), or
    /// `None` if one of them writes title memory where that is not known.
    named: Option<Vec<(usize, usize)>>,
    /// The blocks of its placed copies (not joined).
    placed: Vec<(usize, usize)>,
}

/// A turn's plan: what each of its two parts refreshes.
struct Plan {
    first: Vec<Span>,
    second: Vec<Span>,
    /// The copies of both (for `next` to go up, [`settle`]).
    copies: Vec<Arc<Shadow>>,
}

/// Why a copy is left out (the counters' places).
fn left_out(shadow: &Shadow) -> Option<usize> {
    if !shadow.carded() {
        return Some(OUT_NOT_CARD);
    }
    if shadow.in_place() || shadow.unwatched() || shadow.has_owned() {
        return Some(OUT_KIND);
    }
    if crate::picked::may_write(shadow.id()) {
        return Some(OUT_PICKED);
    }
    None
}

impl Gathered {
    /// The turn's plan, with the counts of what was left out.
    fn plan(self) -> Plan {
        let started = std::time::Instant::now();
        let Gathered { mut wanted, named, placed } = self;
        let named = named.map(joined);
        let placed = joined(placed);
        wanted.sort_unstable_by_key(|s| (Arc::as_ptr(&s.0) as usize, s.1));
        let (mut first, mut second, mut copies) = (Vec::new(), Vec::new(), Vec::new());
        let mut i = 0;
        while i < wanted.len() {
            // One copy's ranges, joined.
            let key = Arc::as_ptr(&wanted[i].0) as usize;
            let mut ranges = Vec::new();
            while i < wanted.len() && Arc::as_ptr(&wanted[i].0) as usize == key {
                ranges.push((wanted[i].1, wanted[i].2));
                i += 1;
            }
            let shadow = wanted[i - 1].0.clone();
            let ranges = joined(ranges);
            let bytes: u64 = ranges.iter().map(|r| (r.1 - r.0) as u64).sum();
            if let Some(why) = left_out(&shadow) {
                C[why].fetch_add(1, Relaxed);
                C[why + 1].fetch_add(bytes, Relaxed);
                continue;
            }
            copies.push(shadow.clone());
            C[COPIES].fetch_add(1, Relaxed);
            for (from, to) in ranges {
                let (mut out, mut inside) = (Vec::new(), Vec::new());
                match &named {
                    Some(named) => split(named, from, to, &mut out, &mut inside),
                    None => inside.push((from, to)),
                }
                first.extend(out.into_iter().map(|(a, b)| (shadow.clone(), a, b)));
                for (a, b) in inside {
                    let (mut free, mut held) = (Vec::new(), Vec::new());
                    split(&placed, a, b, &mut free, &mut held);
                    C[OUT_PLACED_BYTES].fetch_add(held.iter().map(|r| (r.1 - r.0) as u64).sum(), Relaxed);
                    second.extend(free.into_iter().map(|(a, b)| (shadow.clone(), a, b)));
                }
            }
        }
        // The longest first: the helpers end together.
        first.sort_by_key(|s| std::cmp::Reverse(s.2 - s.1));
        second.sort_by_key(|s| std::cmp::Reverse(s.2 - s.1));
        C[SPANS_1].fetch_add(first.len() as u64, Relaxed);
        C[SPANS_2].fetch_add(second.len() as u64, Relaxed);
        C[PLAN_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        Plan { first, second, copies }
    }
}

/// The second part's gate.
const CLOSED: u8 = 0;
const OPEN: u8 = 1;
const CANCELLED: u8 = 2;

/// One turn, shared by the helpers.
struct Work {
    gathered: Mutex<Option<Gathered>>,
    /// Set by the first helper ([`Work::plan`]).
    plan: OnceLock<Plan>,
    planned: Condvar,
    next: [AtomicUsize; 2],
    gate: Mutex<u8>,
    opened: Condvar,
    /// Helpers still at it.
    left: Mutex<usize>,
    done: Condvar,
    bytes: [AtomicU64; 2],
    gaps: AtomicU64,
    /// Bytes of the spans an early refresh left (pages of `dirty`, `taking`).
    cut: AtomicU64,
    /// The helpers' own time, summed.
    busy_ns: AtomicU64,
    began: std::time::Instant,
    /// From `began` to the last helper's end.
    wall_ns: AtomicU64,
    /// With the check: the CPU side's bytes before each early refresh (copy,
    /// offset, bytes), and the ranges refreshed early.
    before: Mutex<Vec<(Arc<Shadow>, usize, Vec<u8>)>>,
    before_bytes: AtomicU64,
    refreshed: Mutex<Vec<Span>>,
}

impl Work {
    fn new(gathered: Gathered, helpers: usize) -> Work {
        Work {
            gathered: Mutex::new(Some(gathered)),
            plan: OnceLock::new(),
            planned: Condvar::new(),
            next: [AtomicUsize::new(0), AtomicUsize::new(0)],
            gate: Mutex::new(CLOSED),
            opened: Condvar::new(),
            left: Mutex::new(helpers),
            done: Condvar::new(),
            bytes: [AtomicU64::new(0), AtomicU64::new(0)],
            gaps: AtomicU64::new(0),
            cut: AtomicU64::new(0),
            busy_ns: AtomicU64::new(0),
            began: std::time::Instant::now(),
            wall_ns: AtomicU64::new(0),
            before: Mutex::new(Vec::new()),
            before_bytes: AtomicU64::new(0),
            refreshed: Mutex::new(Vec::new()),
        }
    }

    /// The plan, made by the first helper to ask (the others wait for it).
    fn plan(&self) -> &Plan {
        let mut gathered = self.gathered.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(g) = gathered.take() {
            let _ = self.plan.set(g.plan());
            self.planned.notify_all();
        }
        drop(gathered);
        self.plan.get().expect("planned under the lock")
    }

    /// The plan once made; `None` if no helper made it and none will.
    fn plan_wait(&self) -> Option<&Plan> {
        let mut gathered = self.gathered.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(plan) = self.plan.get() {
                return Some(plan);
            }
            if *self.left.lock().unwrap_or_else(|e| e.into_inner()) == 0 {
                return None;
            }
            gathered = self.planned.wait_timeout(gathered, std::time::Duration::from_millis(1)).unwrap_or_else(|e| e.into_inner()).0;
        }
    }

    /// One early refresh: the parts of the span it may write ([`Shadow::sides_gaps`]).
    fn refresh(&self, (shadow, from, to): &Span, part: usize, check: bool) {
        let gaps = shadow.sides_gaps(*from, *to);
        let kept: usize = gaps.iter().map(|g| g.1 - g.0).sum();
        self.cut.fetch_add((to - from).saturating_sub(kept) as u64, Relaxed);
        if gaps.is_empty() {
            return;
        }
        self.gaps.fetch_add(gaps.len() as u64, Relaxed);
        if check {
            let start = shadow.span().0 as usize;
            for &(a, b) in &gaps {
                if self.before_bytes.fetch_add((b - a) as u64, Relaxed) < CHECK_MOST {
                    let bytes = shadow.side_bytes(a - start, b - a);
                    self.before.lock().unwrap_or_else(|e| e.into_inner()).push((shadow.clone(), a - start, bytes));
                }
            }
        }
        // (One look at the journal for the gaps. A panic leaves the copy as
        // a refresh cut short leaves it: the next submission's own refresh
        // copies what the journal says.)
        let copied = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| crate::shadow::sides_next(|| shadow.update_parts(&gaps)))).unwrap_or(0);
        self.bytes[part].fetch_add(copied as u64, Relaxed);
        if check {
            self.refreshed.lock().unwrap_or_else(|e| e.into_inner()).extend(gaps.into_iter().map(|(a, b)| (shadow.clone(), a, b)));
        }
    }

    /// A helper's part: the plan's first part, then, once the gate opens,
    /// its second.
    fn run(&self) {
        let started = std::time::Instant::now();
        let check = mode() == 2;
        let plan = self.plan();
        loop {
            let i = self.next[0].fetch_add(1, Relaxed);
            let Some(span) = plan.first.get(i) else {
                break;
            };
            self.refresh(span, 0, check);
        }
        let mut busy = started.elapsed();
        if !plan.second.is_empty() {
            let mut gate = self.gate.lock().unwrap_or_else(|e| e.into_inner());
            while *gate == CLOSED {
                gate = self.opened.wait(gate).unwrap_or_else(|e| e.into_inner());
            }
            let open = *gate == OPEN;
            drop(gate);
            if open {
                let resumed = std::time::Instant::now();
                loop {
                    let i = self.next[1].fetch_add(1, Relaxed);
                    let Some(span) = plan.second.get(i) else {
                        break;
                    };
                    self.refresh(span, 1, check);
                }
                busy += resumed.elapsed();
            }
        }
        self.busy_ns.fetch_add(busy.as_nanos() as u64, Relaxed);
        self.left_one();
    }

    /// A helper is done (or will not come).
    fn left_one(&self) {
        let mut left = self.left.lock().unwrap_or_else(|e| e.into_inner());
        *left = left.saturating_sub(1);
        if *left == 0 {
            self.wall_ns.store(self.began.elapsed().as_nanos() as u64, Relaxed);
            self.done.notify_all();
            self.planned.notify_all();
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

    /// The second part may begin (`OPEN`) or is not to be made (`CANCELLED`).
    fn gate(&self, to: u8) {
        let mut gate = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        if *gate == CLOSED {
            *gate = to;
        }
        self.opened.notify_all();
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
                        .name(format!("victory-double-{n}"))
                        .spawn(move || works.into_iter().for_each(|work| work.run()))
                        .ok()
                        .map(|_| Mutex::new(send))
                })
                .collect()
        })
        .as_ref()
}

/// The turn begun and not yet settled.
struct Running {
    /// The line's entry it was made for.
    entry: u64,
    work: Arc<Work>,
}

static RUNNING: Mutex<Option<Running>> = Mutex::new(None);
/// Whether [`RUNNING`] may hold one.
static ANY: AtomicBool = AtomicBool::new(false);
/// The copies the take of the submission being prepared took while a turn
/// ran (their `taking` notes go at [`settle`]); with the check, what it took.
static TAKEN: Mutex<Vec<(Arc<Shadow>, Vec<(usize, usize)>)>> = Mutex::new(Vec::new());
/// The submission after a turn: its entry, whether it is the one the turn
/// was made for, and with the check the ranges refreshed early.
static AFTER: Mutex<Option<(u64, Vec<Span>)>> = Mutex::new(None);
/// When the refreshes ahead of the submission being prepared began, and
/// whether a turn came before it.
static AHEAD: Mutex<Option<(std::time::Instant, bool)>> = Mutex::new(None);

/// Counters since the last line.
static C: [AtomicU64; 48] = [const { AtomicU64::new(0) }; 48];
const BEGINS: usize = 0;
const BEGUN: usize = 1;
const REFUSED_NO_ENTRY: usize = 2;
const REFUSED_EMPTY: usize = 3;
const REFUSED_NO_HELPERS: usize = 4;
const RUN_IN_STEPS: usize = 5;
const SPANS_1: usize = 6;
const SPANS_2: usize = 7;
const COPIES: usize = 8;
const BYTES_1: usize = 9;
const BYTES_2: usize = 10;
const GAPS: usize = 11;
const CUT_BYTES: usize = 12;
const WALL_NS: usize = 13;
const BUSY_NS: usize = 14;
const PLAN_NS: usize = 15;
const OUT_NOT_CARD: usize = 16;
// (`OUT_NOT_CARD + 1`: its bytes.)
const OUT_KIND: usize = 18;
const OUT_PICKED: usize = 20;
const OUT_PLACED_BYTES: usize = 22;
const LINE_NS: usize = 23;
const WAIT_NS: usize = 24;
const WAITS: usize = 25;
const CANCELS: usize = 26;
const UP_BYTES: usize = 27;
const UP_COPIES: usize = 28;
const PICKED_NS: usize = 29;
const DECLARED_LATE: usize = 30;
const AHEAD_AFTER_NS: usize = 31;
const AHEAD_AFTER: usize = 32;
const AHEAD_ALONE_NS: usize = 33;
const AHEAD_ALONE: usize = 34;
const CHECK_COMPARED: usize = 35;
const CHECK_DIFFER: usize = 36;
const CHECK_ON_NEXT: usize = 37;
const CHECK_ON_NEXT_ALL: usize = 38;
const CHECK_AFTER_RANGES: usize = 39;
const CHECK_AFTER_BYTES: usize = 40;
const CHECK_AFTER_DIFF: usize = 41;
const CHECK_NOT: usize = 42;
const CHECK_KEPT_BYTES: usize = 43;
const NOT_NEXT: usize = 44;
const FLUSH_NS: usize = 45;

/// The 64 KiB blocks of title memory `runs`' steps name (not joined), with
/// those of their placed copies, or `None` (and the placed ones) if one of
/// them writes title memory where that is not known.
fn named(runs: &[&HostList]) -> (Option<Vec<(usize, usize)>>, Vec<(usize, usize)>) {
    let mut out = Vec::new();
    let mut placed = Vec::new();
    let mut run = false;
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
                Step::Run(_) => run = true,
                Step::Host(_, (from, to)) => {
                    if from < to {
                        out.push(blocks(*from, to - from));
                    }
                }
                Step::Texture(_) => {}
                Step::Placed(p) => {
                    out.push(blocks(p.dst, p.len));
                    out.push(blocks(p.src, p.len));
                    placed.push(blocks(p.dst, p.len));
                    placed.push(blocks(p.src, p.len));
                }
            }
        }
    }
    ((!run).then_some(out), placed)
}

/// The next submission's refreshes, as its steps have them (neighbours of
/// one copy joined).
fn wanted(lists: &[&HostList], out: &mut Vec<Span>) {
    for list in lists {
        let deferred = list.deferred();
        for step in &deferred.copies {
            if let Step::Refresh(shadow, at, len) = step
                && *len > 0
            {
                match out.last_mut() {
                    Some(last) if Arc::ptr_eq(&last.0, shadow) && *at <= last.2 && at + len >= last.1 => {
                        (last.1, last.2) = (last.1.min(*at), last.2.max(at + len));
                    }
                    _ => out.push((shadow.clone(), *at, at + len)),
                }
            }
        }
    }
}

/// On the line thread, once this submission's own refreshes ahead are done
/// and before its steps: the next submission's refreshes begun on the
/// helpers (see the module).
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
    // (One at a time: the next submission settled the last.)
    if ANY.load(Relaxed) {
        return;
    }
    let running = crate::queue::behind_running();
    let mut next: Option<(u64, Vec<Span>)> = None;
    crate::queue::behind_peek(1, &mut |number, lists| {
        if next.is_none() && Some(number) != running {
            let mut spans = Vec::new();
            wanted(lists, &mut spans);
            next = Some((number, spans));
        }
    });
    let Some((entry, wanted)) = next else {
        C[REFUSED_NO_ENTRY].fetch_add(1, Relaxed);
        return;
    };
    if wanted.is_empty() {
        C[REFUSED_EMPTY].fetch_add(1, Relaxed);
        return;
    }
    let Some(helpers) = helpers().filter(|h| !h.is_empty()) else {
        C[REFUSED_NO_HELPERS].fetch_add(1, Relaxed);
        return;
    };
    let (named, placed) = named(runs);
    if named.is_none() {
        C[RUN_IN_STEPS].fetch_add(1, Relaxed);
    }
    C[BEGUN].fetch_add(1, Relaxed);
    let work = Arc::new(Work::new(Gathered { wanted, named, placed }, helpers.len()));
    // (Before any early refresh: the take notes what it takes from here.)
    crate::shadow::sides_active(true);
    *RUNNING.lock().unwrap_or_else(|e| e.into_inner()) = Some(Running { entry, work: work.clone() });
    ANY.store(true, Relaxed);
    for helper in helpers {
        if helper.lock().unwrap_or_else(|e| e.into_inner()).send(work.clone()).is_err() {
            // (A helper gone: its part is done by the others.)
            work.left_one();
        }
    }
}

/// On the line thread, once this submission's last refreshes are done: the
/// turn's second part may begin.
pub(super) fn flushed() {
    if !ANY.load(Relaxed) {
        return;
    }
    let started = std::time::Instant::now();
    if let Some(running) = RUNNING.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
        running.work.gate(OPEN);
    }
    C[FLUSH_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
}

/// In this submission's copies in the card's memory, the ranges of views
/// picked from the heap known (`crate::picked::declare`): a copy declared
/// written that the turn refreshes (found so after it was planned) waits for
/// the helpers, and what they changed of it goes with this take.
pub(super) fn picked(picked: &crate::picked::Ranges) {
    if !ANY.load(Relaxed) || picked.written.is_empty() {
        return;
    }
    let started = std::time::Instant::now();
    let work = match RUNNING.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
        Some(running) => running.work.clone(),
        None => return,
    };
    let Some(plan) = work.plan_wait() else {
        return;
    };
    let mine = |s: &Arc<Shadow>| plan.copies.iter().any(|c| Arc::ptr_eq(c, s));
    if picked.written.iter().any(|p| mine(&p.0)) {
        work.wait();
        for p in picked.written.iter().filter(|p| mine(&p.0)) {
            if p.0.sides_next_up() > 0 {
                C[DECLARED_LATE].fetch_add(1, Relaxed);
            }
        }
    }
    C[PICKED_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
}

/// In this submission's take, right after what changed was taken
/// (`crate::shadow::card_dirty`): the copies taken are noted (their
/// `taking` goes at [`settle`]); with the check, the take compared with
/// the CPU sides as they were before the early refreshes.
pub(super) fn taken(dirty: &[(Arc<Shadow>, Vec<(usize, usize)>)]) {
    if !ANY.load(Relaxed) || dirty.is_empty() {
        return;
    }
    let started = std::time::Instant::now();
    let check = mode() == 2;
    {
        let mut taken = TAKEN.lock().unwrap_or_else(|e| e.into_inner());
        for (shadow, ranges) in dirty.iter().filter(|d| !d.1.is_empty()) {
            taken.push((shadow.clone(), if check { ranges.clone() } else { Vec::new() }));
        }
    }
    if check && let Some(running) = RUNNING.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
        let before = running.work.before.lock().unwrap_or_else(|e| e.into_inner());
        let (mut compared, mut differ, mut on_next) = (0u64, 0u64, 0u64);
        for (shadow, ranges) in dirty {
            let next = shadow.sides_next_ranges();
            on_next += overlap(ranges, &next);
            for (_, at, bytes) in before.iter().filter(|b| Arc::ptr_eq(&b.0, shadow)) {
                for &(a, b) in ranges {
                    let (lo, hi) = (a.max(*at), b.min(at + bytes.len()));
                    if lo < hi {
                        compared += (hi - lo) as u64;
                        differ += shadow.side_differing(lo, &bytes[lo - at..hi - at]) as u64;
                    }
                }
            }
        }
        C[CHECK_COMPARED].fetch_add(compared, Relaxed);
        C[CHECK_DIFFER].fetch_add(differ, Relaxed);
        C[CHECK_ON_NEXT].fetch_add(on_next, Relaxed);
    }
    C[LINE_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
}

/// Bytes `a` and `b` (each joined or not) share.
fn overlap(a: &[(usize, usize)], b: &[(usize, usize)]) -> u64 {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    let (a, b) = (joined(a.to_vec()), joined(b.to_vec()));
    let (mut i, mut j, mut n) = (0, 0, 0u64);
    while i < a.len() && j < b.len() {
        let (lo, hi) = (a[i].0.max(b[j].0), a[i].1.min(b[j].1));
        if lo < hi {
            n += (hi - lo) as u64;
        }
        if a[i].1 < b[j].1 {
            i += 1;
        } else {
            j += 1;
        }
    }
    n
}

/// At the start of every submission, with the submission lock held: the
/// turn begun by the one before waited for, and what it changed put on
/// `dirty` (this submission's take takes it).
pub(super) fn settle() {
    *AHEAD.lock().unwrap_or_else(|e| e.into_inner()) = None;
    if !ANY.load(Relaxed) {
        return;
    }
    let Some(running) = RUNNING.lock().unwrap_or_else(|e| e.into_inner()).take() else {
        ANY.store(false, Relaxed);
        return;
    };
    let began = std::time::Instant::now();
    let work = running.work;
    // (Not flushed: the submission before ended early; its second part is
    // not made.)
    if *work.gate.lock().unwrap_or_else(|e| e.into_inner()) == CLOSED {
        C[CANCELS].fetch_add(1, Relaxed);
        work.gate(CANCELLED);
    }
    if work.wait() {
        C[WAITS].fetch_add(1, Relaxed);
        C[WAIT_NS].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
    }
    crate::shadow::sides_active(false);
    let check = mode() == 2;
    let taken = std::mem::take(&mut *TAKEN.lock().unwrap_or_else(|e| e.into_inner()));
    if check {
        // What the take took against what the early refreshes noted, all
        // of both now.
        let n: u64 = taken.iter().map(|(s, ranges)| overlap(ranges, &s.sides_next_ranges())).sum();
        C[CHECK_ON_NEXT_ALL].fetch_add(n, Relaxed);
    }
    let (mut up, mut copies) = (0u64, 0u64);
    if let Some(plan) = work.plan.get() {
        for shadow in &plan.copies {
            let bytes = shadow.sides_next_up();
            up += bytes;
            copies += u64::from(bytes > 0);
        }
    }
    for (shadow, _) in &taken {
        up += shadow.sides_next_up();
    }
    C[UP_BYTES].fetch_add(up, Relaxed);
    C[UP_COPIES].fetch_add(copies, Relaxed);
    C[BYTES_1].fetch_add(work.bytes[0].load(Relaxed), Relaxed);
    C[BYTES_2].fetch_add(work.bytes[1].load(Relaxed), Relaxed);
    C[GAPS].fetch_add(work.gaps.load(Relaxed), Relaxed);
    C[CUT_BYTES].fetch_add(work.cut.load(Relaxed), Relaxed);
    C[WALL_NS].fetch_add(work.wall_ns.load(Relaxed), Relaxed);
    C[BUSY_NS].fetch_add(work.busy_ns.load(Relaxed), Relaxed);
    if check {
        C[CHECK_KEPT_BYTES].fetch_add(work.before_bytes.load(Relaxed).min(CHECK_MOST), Relaxed);
    }
    let refreshed = std::mem::take(&mut *work.refreshed.lock().unwrap_or_else(|e| e.into_inner()));
    let mut after = AFTER.lock().unwrap_or_else(|e| e.into_inner());
    if after.is_some() {
        C[CHECK_NOT].fetch_add(u64::from(check), Relaxed);
    }
    *after = Some((running.entry, refreshed));
    drop(after);
    ANY.store(false, Relaxed);
    C[LINE_NS].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
}

/// At this submission's refreshes in front: `done` false before them, true
/// after them. Their time, with and without a turn before; with the check,
/// the early refreshes' ranges compared with title memory after them.
pub(super) fn ahead(done: bool) {
    if !on() {
        return;
    }
    if !done {
        let mine = AFTER
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|a| crate::queue::behind_running() == Some(a.0));
        *AHEAD.lock().unwrap_or_else(|e| e.into_inner()) = Some((std::time::Instant::now(), mine));
        return;
    }
    let Some((began, mine)) = AHEAD.lock().unwrap_or_else(|e| e.into_inner()).take() else {
        return;
    };
    let ns = began.elapsed().as_nanos() as u64;
    if mine {
        C[AHEAD_AFTER_NS].fetch_add(ns, Relaxed);
        C[AHEAD_AFTER].fetch_add(1, Relaxed);
    } else {
        C[AHEAD_ALONE_NS].fetch_add(ns, Relaxed);
        C[AHEAD_ALONE].fetch_add(1, Relaxed);
    }
    let Some((entry, refreshed)) = AFTER.lock().unwrap_or_else(|e| e.into_inner()).take() else {
        return;
    };
    if !mine {
        C[NOT_NEXT].fetch_add(1, Relaxed);
    }
    if mode() != 2 {
        return;
    }
    if crate::queue::behind_running() != Some(entry) {
        C[CHECK_NOT].fetch_add(1, Relaxed);
        return;
    }
    let (mut compared, mut differing) = (0u64, 0u64);
    for (shadow, from, to) in &refreshed {
        let (c, d) = shadow.early_differing(*from, *to);
        compared += c as u64;
        differing += d as u64;
    }
    C[CHECK_AFTER_RANGES].fetch_add(refreshed.len() as u64, Relaxed);
    C[CHECK_AFTER_BYTES].fetch_add(compared, Relaxed);
    C[CHECK_AFTER_DIFF].fetch_add(differing, Relaxed);
}

/// The frame line's words.
pub(super) fn line(frames: f64) {
    let c: Vec<f64> = C.iter().map(|n| n.swap(0, Relaxed) as f64).collect();
    if frames <= 0.0 || !on() {
        return;
    }
    tracing::info!("{}", text(&c, frames, mode(), threads()));
}

fn text(c: &[f64], frames: f64, mode: u8, threads: usize) -> String {
    let per = |i: usize| c[i] / frames;
    let ms = |i: usize| c[i] / 1e6 / frames;
    let mb = |i: usize| c[i] / frames / (1 << 20) as f64;
    let each = |ns: usize, n: usize| if c[n] > 0.0 { c[ns] / c[n] / 1e6 } else { 0.0 };
    let mut line = format!(
        "the next submission's refreshes made early on two takes' notes per frame (VICTORY_REFRESH_DOUBLE={mode}, {threads} threads): \
         {:.1} turns of {:.1} submissions (refused: {:.1} no next submission in the line, {:.1} it refreshes nothing, {:.1} no helpers; \
         {:.1} without a first part, a step writes title memory where it is not known; {:.1} second parts not made); \
         {:.0} copies, beside the steps {:.0} ranges {:.2} MB, after the last refreshes {:.0} ranges {:.2} MB copied early, in {:.0} gaps \
         ({:.2} MB of the ranges left as pages the take reads); left out: {:.0} copies {:.2} MB with no side in the card's memory, \
         {:.0} copies {:.2} MB in place, unwatched or with blocks the card owns, {:.0} copies {:.2} MB found written through picked views, \
         {:.2} MB of placed copies' blocks; {:.2} MB of {:.0} copies put on the next take's notes; \
         the helpers {:.2} ms of wall beside the line, {:.2} ms their own ({:.2} planning); \
         the line {:.3} ms gathering and settling, waited {:.3} ms ({:.1} times), {:.3} ms at picked views ({:.1} declared late), {:.3} ms opening; \
         the refreshes ahead {:.3} ms each after a turn made for them ({:.1}), {:.3} ms each otherwise ({:.1}; {:.1} turns another submission came after)",
        per(BEGUN),
        per(BEGINS),
        per(REFUSED_NO_ENTRY),
        per(REFUSED_EMPTY),
        per(REFUSED_NO_HELPERS),
        per(RUN_IN_STEPS),
        per(CANCELS),
        per(COPIES),
        per(SPANS_1),
        mb(BYTES_1),
        per(SPANS_2),
        mb(BYTES_2),
        per(GAPS),
        mb(CUT_BYTES),
        per(OUT_NOT_CARD),
        mb(OUT_NOT_CARD + 1),
        per(OUT_KIND),
        mb(OUT_KIND + 1),
        per(OUT_PICKED),
        mb(OUT_PICKED + 1),
        mb(OUT_PLACED_BYTES),
        mb(UP_BYTES),
        per(UP_COPIES),
        ms(WALL_NS),
        ms(BUSY_NS),
        ms(PLAN_NS),
        ms(LINE_NS),
        ms(WAIT_NS),
        per(WAITS),
        ms(PICKED_NS),
        per(DECLARED_LATE),
        ms(FLUSH_NS),
        each(AHEAD_AFTER_NS, AHEAD_AFTER),
        per(AHEAD_AFTER),
        each(AHEAD_ALONE_NS, AHEAD_ALONE),
        per(AHEAD_ALONE),
        per(NOT_NEXT),
    );
    if mode == 2 {
        line.push_str(&format!(
            "; check: at the takes {:.0} bytes of {:.2} MB taken where early refreshes kept the CPU sides ({:.2} MB kept) differ, \
             {:.0} bytes taken on what early refreshes changed (when taken; {:.0} once they were done; both must be 0); \
             after the next submission's refreshes {:.0} bytes of {:.2} MB of {:.0} early ranges differ from title memory, {:.1} not checked",
            per(CHECK_DIFFER),
            mb(CHECK_COMPARED),
            mb(CHECK_KEPT_BYTES),
            per(CHECK_ON_NEXT),
            per(CHECK_ON_NEXT_ALL),
            per(CHECK_AFTER_DIFF),
            mb(CHECK_AFTER_BYTES),
            per(CHECK_AFTER_RANGES),
            per(CHECK_NOT),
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
    fn ranges_cut_joined_and_shared() {
        assert_eq!(blocks(0x1_0010, 0x10), (0x1_0000, 0x2_0000));
        let named = joined(vec![(0x3_0000, 0x4_0000), (0x1_0000, 0x2_0000), (0x2_0000, 0x2_8000), (5, 5)]);
        assert_eq!(named, vec![(0x1_0000, 0x2_8000), (0x3_0000, 0x4_0000)]);
        let (mut out, mut inside) = (Vec::new(), Vec::new());
        split(&named, 0x8000, 0x5_0000, &mut out, &mut inside);
        assert_eq!(out, vec![(0x8000, 0x1_0000), (0x2_8000, 0x3_0000), (0x4_0000, 0x5_0000)]);
        assert_eq!(inside, vec![(0x1_0000, 0x2_8000), (0x3_0000, 0x4_0000)]);
        let (mut out, mut inside) = (Vec::new(), Vec::new());
        split(&named, 0x1_1000, 0x1_2000, &mut out, &mut inside);
        assert!(out.is_empty());
        assert_eq!(inside, vec![(0x1_1000, 0x1_2000)]);
        let (mut out, mut inside) = (Vec::new(), Vec::new());
        split(&[], 3, 9, &mut out, &mut inside);
        assert_eq!((out, inside), (vec![(3, 9)], vec![]));
        assert_eq!(overlap(&[(0, 10), (20, 30)], &[(5, 25)]), 10);
        assert_eq!(overlap(&[(0, 10)], &[(10, 20)]), 0);
        assert_eq!(overlap(&[(8, 12), (0, 10)], &[(9, 11), (9, 10)]), 2);
        assert_eq!(overlap(&[], &[(0, 1)]), 0);
    }

    /// The plan: a copy with no side in the card's memory is left out; the
    /// others' ranges go to the first part outside the blocks the
    /// submission's steps name, to the second inside them but for placed
    /// copies' blocks; with a step that writes title memory where it is not
    /// known, all to the second.
    #[test]
    fn a_plan_cuts_by_the_blocks_named() {
        let mut room = vec![0u8; 8 * BLOCK];
        let mut other = vec![0u8; BLOCK];
        let card = Shadow::unbacked(0x10_0000, room.as_mut_ptr(), room.len() as u64, true);
        let plain = Shadow::unbacked(0x40_0000, other.as_mut_ptr(), other.len() as u64, false);
        let wanted = || {
            vec![
                (card.clone(), 0x10_0000, 0x12_0000),
                (plain.clone(), 0x40_0000, 0x40_1000),
                (card.clone(), 0x13_0000, 0x18_0000),
                (card.clone(), 0x12_0000, 0x12_8000),
            ]
        };
        let named = vec![blocks(0x11_0010, 0x10), blocks(0x14_0000, 0x2_0000)];
        let placed = vec![blocks(0x15_0000, 0x100)];
        let plan = Gathered { wanted: wanted(), named: Some(named.clone()), placed: placed.clone() }.plan();
        let ranges = |spans: &[Span]| {
            let mut r: Vec<(usize, usize)> = spans.iter().map(|s| (s.1, s.2)).collect();
            r.sort_unstable();
            r
        };
        assert_eq!(plan.copies.len(), 1);
        assert!(Arc::ptr_eq(&plan.copies[0], &card));
        assert_eq!(ranges(&plan.first), vec![(0x10_0000, 0x11_0000), (0x12_0000, 0x12_8000), (0x13_0000, 0x14_0000), (0x16_0000, 0x18_0000)]);
        assert_eq!(ranges(&plan.second), vec![(0x11_0000, 0x12_0000), (0x14_0000, 0x15_0000)]);
        let plan = Gathered { wanted: wanted(), named: None, placed }.plan();
        assert!(plan.first.is_empty());
        assert_eq!(ranges(&plan.second), vec![(0x10_0000, 0x12_8000), (0x13_0000, 0x15_0000), (0x16_0000, 0x18_0000)]);
        drop(room);
        drop(other);
    }

    /// The gate: the second part waits for it, and is not made once
    /// cancelled; the wait ends when every helper is done.
    #[test]
    fn the_second_part_waits_for_the_gate() {
        for (to, made) in [(OPEN, true), (CANCELLED, false)] {
            // (Title memory of the test's own: the refresh reads it.)
            let title = vec![7u8; 2 * BLOCK];
            let mut room = vec![0u8; 2 * BLOCK];
            let at = title.as_ptr() as usize;
            let card = Shadow::unbacked(at as u64, room.as_mut_ptr(), room.len() as u64, true);
            let gathered = Gathered { wanted: vec![(card.clone(), at, at + 0x1000)], named: None, placed: Vec::new() };
            let work = Arc::new(Work::new(gathered, 2));
            let helpers: Vec<_> = (0..2)
                .map(|_| {
                    let w = work.clone();
                    std::thread::spawn(move || w.run())
                })
                .collect();
            assert!(work.plan_wait().is_some());
            std::thread::sleep(std::time::Duration::from_millis(5));
            assert_eq!(*work.left.lock().unwrap(), 2, "the helpers stand at the gate");
            work.gate(to);
            work.wait();
            helpers.into_iter().for_each(|h| h.join().unwrap());
            assert_eq!(work.next[1].load(Relaxed) > 0, made);
            assert!(!work.wait());
            // What the second part refreshed is on the next take's notes,
            // not on this one's.
            assert_eq!(card.take_dirty(), []);
            assert_eq!(!card.sides_next_ranges().is_empty(), made);
            card.sides_next_up();
            drop(room);
            drop(title);
        }
    }

    /// Offline microbenchmark (ignored; `cargo test --release -p victory-gpu
    /// refresh_double_bench -- --ignored --nocapture --test-threads=1`): a
    /// frame's refreshes of the next submission (`BENCH_MB`, 48 by default,
    /// in 1,024 ranges over 64 copies in the card's memory with plain CPU
    /// sides), a quarter of whose pages the take of this one is to take
    /// (`dirty`). Times, as medians of `BENCH_FRAMES` (20):
    /// - the refreshes on the line thread alone, as without the switch;
    /// - the same as early refreshes on `BENCH_THREADS` (4) helpers: their
    ///   wall time, and what the gaps and the notes on `next` cost them;
    /// - the line's own work beside them (`BENCH_LINE_MB`, 24: moving bytes,
    ///   as steps and takes do) against alone;
    /// - putting `next` on `dirty` once they are done (the line, [`settle`]).
    #[test]
    #[ignore]
    fn refresh_double_bench() {
        const P: usize = 4096;
        let knob = |name: &str, or: usize| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(or);
        let total = knob("BENCH_MB", 48) << 20;
        let helpers = knob("BENCH_THREADS", 4).max(1);
        let frames = knob("BENCH_FRAMES", 20).max(1);
        let line_len = knob("BENCH_LINE_MB", 24) << 20;
        let (copies, ranges) = (64usize, 1024usize);
        let per_copy = (total / copies).next_multiple_of(P);
        let range = per_copy / (ranges / copies);
        let mut title = vec![0u8; copies * per_copy + P];
        let base = (title.as_ptr() as usize).next_multiple_of(P);
        let off = base - title.as_ptr() as usize;
        let mut sides: Vec<Vec<u8>> = (0..copies).map(|_| vec![0u8; per_copy]).collect();
        let shadows: Vec<Arc<Shadow>> = sides
            .iter_mut()
            .enumerate()
            .map(|(i, side)| Shadow::unbacked((base + i * per_copy) as u64, side.as_mut_ptr(), per_copy as u64, true))
            .collect();
        let spans: Vec<Span> = shadows
            .iter()
            .enumerate()
            .flat_map(|(i, s)| (0..ranges / copies).map(move |r| (i, r)).map(|(i, r)| (s.clone(), base + i * per_copy + r * range, base + i * per_copy + (r + 1) * range)))
            .collect();
        let median = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        let mut byte = 1u8;
        // The title writes all; this submission's refresh takes a quarter
        // of the pages (its `dirty`), as N's refreshes leave them.
        let mut frame = |title: &mut Vec<u8>| {
            byte = byte.wrapping_add(2).max(1);
            title[off..off + copies * per_copy].fill(byte);
            for s in &shadows {
                s.take_dirty();
                s.sides_next_up();
                s.take_dirty();
                let start = s.span().0 as usize;
                for page in (0..per_copy / P).step_by(4) {
                    s.update(start + page * P, P);
                }
            }
            // (And writes again after it: the next submission's refresh
            // takes these.)
            title[off..off + copies * per_copy].fill(byte.wrapping_add(1));
            byte
        };
        let mut alone = Vec::new();
        for _ in 0..frames {
            frame(&mut title);
            let t = std::time::Instant::now();
            for (s, a, b) in &spans {
                s.update(*a, b - a);
            }
            alone.push(t.elapsed().as_secs_f64() * 1e3);
        }
        let line_src = vec![3u8; line_len];
        let mut line_dst = vec![0u8; line_len];
        let line = |dst: &mut Vec<u8>| -> f64 {
            let t = std::time::Instant::now();
            for (d, s) in dst.chunks_mut(256 << 10).zip(line_src.chunks(256 << 10)) {
                d.copy_from_slice(s);
            }
            std::hint::black_box(&dst);
            t.elapsed().as_secs_f64() * 1e3
        };
        let line_alone = median((0..frames).map(|_| line(&mut line_dst)).collect());
        let (mut walls, mut beside, mut own, mut moved, mut ups) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for _ in 0..frames {
            let value = frame(&mut title);
            let next = Arc::new(AtomicUsize::new(0));
            let copied = Arc::new(AtomicU64::new(0));
            let busy = Arc::new(AtomicU64::new(0));
            let began = std::time::Instant::now();
            let threads: Vec<_> = (0..helpers)
                .map(|_| {
                    let (next, copied, busy, spans) = (next.clone(), copied.clone(), busy.clone(), spans.clone());
                    std::thread::spawn(move || {
                        let t = std::time::Instant::now();
                        loop {
                            let i = next.fetch_add(1, Relaxed);
                            let Some((s, a, b)) = spans.get(i) else {
                                break;
                            };
                            let gaps = s.sides_gaps(*a, *b);
                            copied.fetch_add(crate::shadow::sides_next(|| s.update_parts(&gaps)) as u64, Relaxed);
                        }
                        busy.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
                        began.elapsed().as_secs_f64() * 1e3
                    })
                })
                .collect();
            beside.push(line(&mut line_dst));
            walls.push(threads.into_iter().map(|t| t.join().unwrap()).fold(0.0, f64::max));
            own.push(busy.load(Relaxed) as f64 / 1e6);
            moved.push(copied.load(Relaxed) as f64);
            // The take still takes the quarter, with this frame's bytes as
            // its refresh left them; the rest is on `next`.
            for s in shadows.iter().take(4) {
                let dirty = s.take_dirty();
                assert!(dirty.iter().all(|r| s.side_bytes(r.0, r.1 - r.0).iter().all(|&b| b == value)));
                assert!(s.sides_next_ranges().iter().all(|r| dirty.iter().all(|d| d.1 <= r.0 || d.0 >= r.1)));
            }
            let t = std::time::Instant::now();
            for s in &shadows {
                s.sides_next_up();
            }
            ups.push(t.elapsed().as_secs_f64() * 1e3);
        }
        let mb = median(moved) / (1 << 20) as f64;
        let own = median(own);
        let wall = median(walls);
        println!(
            "refresh_double_bench: {} MB in {ranges} ranges of {copies} copies, a quarter of the pages the take's: on the line alone {:.2} ms ({:.1} GB/s); \
             early on {helpers} helpers {mb:.1} MB in {:.2} ms of wall, {own:.2} ms their own ({:.1} GB/s together); \
             the line's {} MB alone {line_alone:.2} ms, beside them {:.2} ms; putting next on dirty {:.3} ms",
            total >> 20,
            median(alone.clone()),
            total as f64 / median(alone) / 1e6,
            wall,
            mb * (1 << 20) as f64 / wall / 1e6,
            line_len >> 20,
            median(beside),
            median(ups),
        );
        drop(sides);
    }

    #[test]
    fn the_line_says_per_frame() {
        let mut c = [0.0; 48];
        c[BEGINS] = 40.0;
        c[BEGUN] = 30.0;
        c[BYTES_1] = 20.0 * (1 << 20) as f64;
        c[BYTES_2] = 4.0 * (1 << 20) as f64;
        c[WALL_NS] = 8e6;
        c[AHEAD_AFTER_NS] = 9e6;
        c[AHEAD_AFTER] = 3.0;
        let line = text(&c, 2.0, 2, 4);
        assert!(line.contains("(VICTORY_REFRESH_DOUBLE=2, 4 threads): 15.0 turns of 20.0 submissions"), "{line}");
        assert!(line.contains("10.00 MB, after the last refreshes 0 ranges 2.00 MB copied early"), "{line}");
        assert!(line.contains("4.00 ms of wall"), "{line}");
        assert!(line.contains("3.000 ms each after a turn made for them (1.5)"), "{line}");
        assert!(line.contains("; check: "), "{line}");
        assert!(!text(&c, 2.0, 1, 4).contains("check"));
    }
}
