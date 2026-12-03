//! Time on a processor next to wall time, for our threads and the title's
//! (`VICTORY_CPU_CLOCK=1`; off by default: nothing is read or counted).
//!
//! Why. Every clock of ours is wall time (`Instant`): a piece of work that
//! waits inside (a lock, a condition, a page fault served from the disk, a
//! join, a kernel call that sleeps, being preempted by another thread) counts
//! its wait as work. Rounds of cuts in front of a wait only turned into more
//! waiting on it. This tells, per kind of thread, how much of its wall time
//! it was on a processor, and of that how much in the kernel:
//!
//! - pieces timed on a processor: `QueryThreadCycleTime` of the thread itself
//!   at the start and at the end of each piece its wall clock already times:
//!   the line's thread's entries (`crate::queue`'s "that thread worked"), each
//!   list a `VICTORY_THIN` thread translates, and the pipeline clock's pieces
//!   (`crate::host::pipe::Timer`: the wide pool, the asking thread, the
//!   landing pools; that clock is on with `VICTORY_SUBMIT_CLOCK` unless
//!   `VICTORY_PIPE_CLOCK=0`). Cycles are made milliseconds by the rate of
//!   the processor's time-stamp counter against the performance counter
//!   (`QueryThreadCycleTime` counts in the time-stamp counter's units),
//!   measured since the switch was first read;
//! - whole threads: once a frame-rate line, for every thread of the process,
//!   `QueryThreadCycleTime` (on a processor, precise) and `GetThreadTimes`
//!   (user and kernel; Windows charges them by the clock tick, ~15.6 ms, so
//!   they are right over a second of many ticks, not for one piece), summed
//!   by kind of thread (by the thread's name; the title's presenting thread
//!   by its id). The list of threads is made again every 5 s
//!   (`CreateToolhelp32Snapshot`) on the meter's thread;
//! - the submitting thread's stages ([`crate::host::clock`]): the cycles of
//!   each stage beside its wall time (one more `QueryThreadCycleTime` at each
//!   of the clock's marks).
//!
//! A second line says where the threads ran: the logical processor of the
//! line's thread, the `VICTORY_THIN` threads and the title's presenting
//! thread (`GetCurrentProcessorNumberEx`, sampled by each thread at the start
//! of its pieces and at the submit clock's marks), and how often a sample
//! found another of them on the other logical processor of the same core
//! (two threads of one core share its units: each runs slower).
//!
//! Cost (i7-14700F, Windows 11; `cargo test --release -p victory-gpu
//! cpuclock::tests::cost -- --ignored --nocapture`, measured 3 Dec 2026):
//! `QueryThreadCycleTime` of the current thread 155 ns,
//! `GetCurrentProcessorNumberEx` 2.3 ns, `GetThreadTimes` 100 ns (two
//! `Instant` reads: 52 ns). Two cycle reads and one processor sample (with
//! a look at 48 slots) a piece, one cycle read and a sample a clock mark:
//! some 1000-1500 marks and pieces a frame on the line's thread, about
//! 0.2-0.3 ms of its frame; each THIN translation ~0.35 us more. Per
//! frame-rate line on the meter's thread two system calls per thread of the
//! process (~0.05 ms a second), and the thread list again every 5 s.

use std::cell::Cell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn QueryThreadCycleTime(thread: *mut std::ffi::c_void, cycles: *mut u64) -> i32;
    fn GetCurrentProcessorNumberEx(number: *mut ProcessorNumber);
}

/// `PROCESSOR_NUMBER`.
#[repr(C)]
#[derive(Default)]
struct ProcessorNumber {
    group: u16,
    number: u8,
    reserved: u8,
}

/// See the file.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_CPU_CLOCK");
        if on {
            let _ = start();
            tracing::info!("our threads' time on a processor is measured beside their wall time (VICTORY_CPU_CLOCK)");
        }
        on
    })
}

/// The time-stamp counter and the performance counter when it began.
fn start() -> &'static (u64, Instant) {
    static START: std::sync::OnceLock<(u64, Instant)> = std::sync::OnceLock::new();
    // SAFETY: reads the time-stamp counter.
    START.get_or_init(|| (unsafe { std::arch::x86_64::_rdtsc() }, Instant::now()))
}

/// The time-stamp counter's rate, in cycles per nanosecond, since [`start`]
/// (`None` until 0.2 s went by).
pub(crate) fn cycles_per_ns() -> Option<f64> {
    let (tsc, at) = *start();
    let ns = at.elapsed().as_nanos() as f64;
    // SAFETY: reads the time-stamp counter.
    let now = unsafe { std::arch::x86_64::_rdtsc() };
    (ns > 2e8).then(|| now.wrapping_sub(tsc) as f64 / ns)
}

/// This thread's cycles on a processor so far.
#[inline]
pub(crate) fn cycles() -> u64 {
    let mut c = 0u64;
    // SAFETY: the current thread's pseudo handle and a valid out pointer.
    unsafe { QueryThreadCycleTime(-2isize as *mut std::ffi::c_void, &mut c) };
    c
}

/// The kinds of threads.
pub(crate) const LINE: usize = 0;
pub(crate) const THIN: usize = 1;
pub(crate) const WIDE: usize = 2;
pub(crate) const ASK: usize = 3;
pub(crate) const LAND: usize = 4;
pub(crate) const SEND: usize = 5;
pub(crate) const PRESENTER: usize = 6;
pub(crate) const OURS: usize = 7;
pub(crate) const TITLE: usize = 8;
const KINDS: usize = 9;
const NAMES: [&str; KINDS] = [
    "the line's thread",
    "the THIN threads",
    "the wide pool",
    "the asking threads",
    "the landing pools",
    "the sending threads",
    "the title's presenting thread",
    "our other threads",
    "the title's and the driver's other threads",
];
/// What a piece of each kind is, for the line.
const PIECE_NAMES: [&str; KINDS] = ["worked", "translating", "pieces", "askings", "landings", "", "", "", ""];

/// The kind of the thread named `name` (`presenter`: whether it is the
/// title's presenting thread).
fn kind_of(name: &str, presenter: bool) -> usize {
    if presenter {
        return PRESENTER;
    }
    match name {
        "victory-submit" => LINE,
        _ if name.starts_with("victory-list-") => THIN,
        _ if name.starts_with("victory-wide") => WIDE,
        _ if name.starts_with("victory-ask") || name.starts_with("victory-guard-ahead") => ASK,
        _ if name.starts_with("victory-land") || name.starts_with("victory-under") || name.starts_with("victory-records") => LAND,
        _ if name.starts_with("victory-send") || name.starts_with("victory-relay") => SEND,
        _ if name.starts_with("victory") => OURS,
        _ => TITLE,
    }
}

/// Since the last line, per kind: the pieces' wall ns, their cycles, and how
/// many.
static PIECES: [[AtomicU64; 3]; KINDS] = [const { [const { AtomicU64::new(0) }; 3] }; KINDS];

/// A piece of work of a kind of thread, timed (wall and cycles) until
/// dropped; its thread's processor sampled at its start.
pub(crate) struct Piece {
    kind: usize,
    at: Instant,
    cycles: u64,
}

impl Piece {
    /// `None` with the switch off.
    #[inline]
    pub(crate) fn begin(kind: usize) -> Option<Piece> {
        if !on() {
            return None;
        }
        if placed(kind).is_some() {
            KIND_HERE.set(kind as u8);
            sample(kind, true);
        }
        Some(Piece { kind, at: Instant::now(), cycles: cycles() })
    }
}

impl Drop for Piece {
    fn drop(&mut self) {
        let c = cycles().saturating_sub(self.cycles);
        let p = &PIECES[self.kind];
        p[0].fetch_add(self.at.elapsed().as_nanos() as u64, Relaxed);
        p[1].fetch_add(c, Relaxed);
        p[2].fetch_add(1, Relaxed);
        if matches!(self.kind, LINE | THIN) {
            // (Not working now: not a thread a sample can share a core with.)
            unpublish();
        }
    }
}

// Where threads run.

/// The kinds sampled for where they run.
const PLACED: [usize; 3] = [LINE, THIN, PRESENTER];
/// Slots of the sampled threads working now: 0 free or idle, else
/// `1 + logical | (1 + core) << 8 | kind << 16`.
const SLOTS: usize = 48;
static SLOT: [AtomicU32; SLOTS] = [const { AtomicU32::new(0) }; SLOTS];
static NEXT_SLOT: AtomicU32 = AtomicU32::new(0);

thread_local! {
    /// This thread's slot (`u32::MAX`: none yet).
    static MY_SLOT: Cell<u32> = const { Cell::new(u32::MAX) };
    /// The kind this thread's pieces are (`u8::MAX`: none).
    static KIND_HERE: Cell<u8> = const { Cell::new(u8::MAX) };
}

/// Since the last line, per placed kind ([`PLACED`]'s order): samples, of them
/// on a slow core, sharing their core with the line's thread, with a THIN
/// thread, with the presenting thread; then samples by logical processor.
const S_ALL: usize = 0;
const S_SLOW: usize = 1;
const S_WITH: usize = 2;
const S_LP: usize = S_WITH + PLACED.len();
const S_LEN: usize = S_LP + 64;
static SAMPLES: [[AtomicU64; S_LEN]; 3] = [const { [const { AtomicU64::new(0) }; S_LEN] }; 3];

/// Where in [`PLACED`] `kind` is.
fn placed(kind: usize) -> Option<usize> {
    PLACED.iter().position(|&k| k == kind)
}

/// This thread's logical processor (group 0) now.
fn processor() -> Option<usize> {
    let mut n = ProcessorNumber::default();
    // SAFETY: a valid out structure.
    unsafe { GetCurrentProcessorNumberEx(&mut n) };
    (n.group == 0).then_some(usize::from(n.number))
}

/// Samples where this thread of kind `kind` runs; `publish`: it works now (a
/// sample of another can share its core).
fn sample(kind: usize, publish: bool) {
    let Some(at) = placed(kind) else {
        return;
    };
    let Some(lp) = processor() else {
        return;
    };
    let (core, slow) = crate::cores::place_of(lp).map_or((u8::MAX, false), |(c, s)| (c, s));
    let s = &SAMPLES[at];
    s[S_ALL].fetch_add(1, Relaxed);
    s[S_LP + lp % 64].fetch_add(1, Relaxed);
    if slow {
        s[S_SLOW].fetch_add(1, Relaxed);
    }
    let mine = MY_SLOT.with(|m| {
        if m.get() == u32::MAX {
            let n = NEXT_SLOT.fetch_add(1, Relaxed);
            m.set(if (n as usize) < SLOTS { n } else { u32::MAX - 1 });
        }
        m.get()
    });
    if core != u8::MAX {
        let mut with = [false; PLACED.len()];
        for (i, slot) in SLOT.iter().enumerate() {
            if i as u32 == mine {
                continue;
            }
            let v = slot.load(Relaxed);
            if v == 0 {
                continue;
            }
            let (other_lp, other_core, other_kind) = ((v & 0xff) - 1, ((v >> 8) & 0xff).wrapping_sub(1), (v >> 16) as usize);
            if other_core == u32::from(core)
                && other_lp as usize != lp
                && let Some(k) = placed(other_kind)
            {
                with[k] = true;
            }
        }
        for (k, w) in with.iter().enumerate() {
            if *w {
                s[S_WITH + k].fetch_add(1, Relaxed);
            }
        }
    }
    if publish && (mine as usize) < SLOTS && core != u8::MAX {
        let v = (lp as u32 + 1) | (u32::from(core) + 1) << 8 | (kind as u32) << 16;
        SLOT[mine as usize].store(v, Relaxed);
    }
}

/// This thread does not work now.
fn unpublish() {
    let mine = MY_SLOT.with(Cell::get);
    if (mine as usize) < SLOTS {
        SLOT[mine as usize].store(0, Relaxed);
    }
}

/// From a mark of the submit clock: where this thread runs, if its pieces
/// are of a kind sampled.
#[inline]
pub(crate) fn sample_here() {
    let kind = KIND_HERE.with(Cell::get);
    if kind != u8::MAX {
        sample(usize::from(kind), true);
    }
}

/// The title's presenting thread's id (0: not known yet).
static PRESENTER_ID: AtomicU32 = AtomicU32::new(0);

/// At a present of the title's (`present`: its thread is the presenting
/// thread) or a submit call of the title's (sampled only on the presenting
/// thread): where it runs; it counts as working from then on (it mostly is)
/// until it waits for us ([`presenter_waits`]).
pub(crate) fn presenter_here(present: bool) {
    if !on() {
        return;
    }
    // SAFETY: a plain query.
    let me = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    if present {
        PRESENTER_ID.store(me, Relaxed);
    } else if PRESENTER_ID.load(Relaxed) != me {
        return;
    }
    sample(PRESENTER, true);
}

/// The title's presenting thread waits for us (from the waits of
/// `crate::queue`): not working.
pub(crate) fn presenter_waits() {
    if on() {
        unpublish();
    }
}

// The whole threads.

/// A thread followed.
struct Followed {
    id: u32,
    handle: usize,
    kind: usize,
    /// Cycles, kernel and user (100 ns) at the last line.
    last: Option<(u64, u64, u64)>,
}

impl Drop for Followed {
    fn drop(&mut self) {
        // SAFETY: a handle we opened.
        unsafe { windows_sys::Win32::Foundation::CloseHandle(self.handle as _) };
    }
}

#[derive(Default)]
struct Whole {
    threads: Vec<Followed>,
    found: Option<Instant>,
    /// The presenting thread's id when they were classed.
    presenter: u32,
}

static WHOLE: Mutex<Option<Whole>> = Mutex::new(None);

/// The threads of the process, again: new ones opened and classed, gone ones
/// let go.
fn find(whole: &mut Whole) {
    use windows_sys::Win32::Foundation::{INVALID_HANDLE_VALUE, LocalFree};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
    };
    use windows_sys::Win32::System::Threading::{GetCurrentProcessId, GetThreadDescription, OpenThread, THREAD_QUERY_LIMITED_INFORMATION};
    let presenter = PRESENTER_ID.load(Relaxed);
    let mut alive: Vec<u32> = Vec::new();
    // SAFETY: a snapshot of our own, walked with a sized entry; handles opened
    // here are kept in `Followed` (closed when it goes); names freed as asked.
    unsafe {
        let own = GetCurrentProcessId();
        let snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if snapshot == INVALID_HANDLE_VALUE {
            return;
        }
        let mut entry = THREADENTRY32 { dwSize: size_of::<THREADENTRY32>() as u32, ..Default::default() };
        let mut more = Thread32First(snapshot, &mut entry) != 0;
        while more {
            if entry.th32OwnerProcessID == own {
                let id = entry.th32ThreadID;
                alive.push(id);
                if !whole.threads.iter().any(|t| t.id == id) {
                    let handle = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, id);
                    if !handle.is_null() {
                        let mut name = std::ptr::null_mut();
                        let mut text = String::new();
                        if GetThreadDescription(handle, &mut name) >= 0 && !name.is_null() {
                            let len = (0..).take_while(|&i| *name.add(i) != 0).count();
                            text = String::from_utf16_lossy(std::slice::from_raw_parts(name, len));
                            LocalFree(name.cast());
                        }
                        let kind = kind_of(&text, id == presenter && presenter != 0);
                        whole.threads.push(Followed { id, handle: handle as usize, kind, last: None });
                    }
                }
            }
            more = Thread32Next(snapshot, &mut entry) != 0;
        }
        windows_sys::Win32::Foundation::CloseHandle(snapshot);
    }
    whole.threads.retain(|t| alive.contains(&t.id));
    // (The presenting thread is known once it presented.)
    if presenter != whole.presenter {
        for t in &mut whole.threads {
            if t.id == presenter {
                t.kind = PRESENTER;
                t.last = None;
            } else if t.kind == PRESENTER {
                t.kind = TITLE;
                t.last = None;
            }
        }
        whole.presenter = presenter;
    }
    whole.found = Some(Instant::now());
}

/// Per kind since the last line: threads, cycles, kernel and user (100 ns).
fn whole_now() -> [[f64; 4]; KINDS] {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::GetThreadTimes;
    let mut out = [[0.0; 4]; KINDS];
    let mut guard = WHOLE.lock().unwrap_or_else(|e| e.into_inner());
    let whole = guard.get_or_insert_with(Whole::default);
    if whole.found.is_none_or(|at| at.elapsed().as_secs() >= 5) || whole.presenter != PRESENTER_ID.load(Relaxed) {
        find(whole);
    }
    let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let t100 = |t: FILETIME| u64::from(t.dwHighDateTime) << 32 | u64::from(t.dwLowDateTime);
    for t in &mut whole.threads {
        let mut c = 0u64;
        let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
        // SAFETY: a handle we hold open, valid out pointers.
        let ok = unsafe {
            QueryThreadCycleTime(t.handle as _, &mut c) != 0
                && GetThreadTimes(t.handle as _, &mut created, &mut exited, &mut kernel, &mut user) != 0
        };
        if !ok {
            continue;
        }
        let now = (c, t100(kernel), t100(user));
        let o = &mut out[t.kind];
        o[0] += 1.0;
        if let Some((lc, lk, lu)) = t.last {
            o[1] += now.0.saturating_sub(lc) as f64;
            o[2] += now.1.saturating_sub(lk) as f64;
            o[3] += now.2.saturating_sub(lu) as f64;
        }
        t.last = Some(now);
    }
    out
}

/// The lines, per frame over `frames` (the frame-rate line's second).
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let Some(rate) = cycles_per_ns() else {
        return;
    };
    let pieces: Vec<[f64; 3]> = PIECES.iter().map(|p| p.each_ref().map(|n| n.swap(0, Relaxed) as f64)).collect();
    let whole = whole_now();
    tracing::info!("{}", text(&pieces, &whole, rate, frames));
    let samples: Vec<Vec<f64>> = SAMPLES.iter().map(|s| s.iter().map(|n| n.swap(0, Relaxed) as f64).collect()).collect();
    tracing::info!("{}", place_text(&samples));
}

/// The text of the first line.
fn text(pieces: &[[f64; 3]], whole: &[[f64; 4]; KINDS], rate: f64, frames: f64) -> String {
    let cyc_ms = |c: f64| c / rate / 1e6 / frames;
    let pct = |part: f64, all: f64| if all > 0.0 { 100.0 * part / all } else { 0.0 };
    let mut parts = Vec::new();
    for kind in 0..KINDS {
        let (p, w) = (&pieces[kind], &whole[kind]);
        if w[0] == 0.0 && p[2] == 0.0 {
            continue;
        }
        let mut part = format!("{}", NAMES[kind]);
        if p[2] > 0.0 {
            let wall = p[0] / 1e6 / frames;
            let cpu = cyc_ms(p[1]);
            part += &format!(
                ": {} {wall:.2} ms wall in {:.0} pieces, {cpu:.2} on a processor ({:.0}%), so {:.2} waiting inside;",
                PIECE_NAMES[kind],
                p[2] / frames,
                pct(cpu, wall),
                (wall - cpu).max(0.0)
            );
        } else {
            part += ":";
        }
        let (k, u) = (w[2] / 1e4 / frames, w[3] / 1e4 / frames);
        part += &format!(
            " whole threads {:.2} ms on a processor (user {u:.2}, kernel {k:.2}: {:.0}% kernel), {} threads",
            cyc_ms(w[1]),
            pct(k, k + u),
            w[0]
        );
        parts.push(part);
    }
    format!(
        "threads' time on a processor beside wall time, ms per frame (VICTORY_CPU_CLOCK; time-stamp counter {:.3} GHz; user and kernel by \
         the clock tick): {}",
        rate,
        parts.join("; ")
    )
}

/// The text of the second line.
fn place_text(samples: &[Vec<f64>]) -> String {
    let pct = |part: f64, all: f64| if all > 0.0 { 100.0 * part / all } else { 0.0 };
    let names = ["the line's thread", "the THIN threads", "the presenting thread"];
    let mut parts = Vec::new();
    for (at, s) in samples.iter().enumerate() {
        let all = s[S_ALL];
        if all == 0.0 {
            continue;
        }
        let mut lps: Vec<(usize, f64)> = (0..64).map(|i| (i, s[S_LP + i])).filter(|x| x.1 > 0.0).collect();
        lps.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top: Vec<String> = lps.iter().take(8).map(|(i, n)| format!("{i}:{:.0}%", pct(*n, all))).collect();
        parts.push(format!(
            "{} {:.0} samples, {:.0}% on slow cores, its core's other logical processor working for the line's thread {:.1}%, a THIN \
             thread {:.1}%, the presenting thread {:.1}%; logical processors {} ({} in all)",
            names[at],
            all,
            pct(s[S_SLOW], all),
            pct(s[S_WITH], all),
            pct(s[S_WITH + 1], all),
            pct(s[S_WITH + 2], all),
            top.join(" "),
            lps.len()
        ));
    }
    format!("where threads ran, per sample since the last line (VICTORY_CPU_CLOCK): {}", parts.join("; "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinds_by_name() {
        assert_eq!(kind_of("victory-submit", false), LINE);
        assert_eq!(kind_of("victory-list-3", false), THIN);
        assert_eq!(kind_of("victory-wide-0", false), WIDE);
        assert_eq!(kind_of("victory-ask", false), ASK);
        assert_eq!(kind_of("victory-land-2", false), LAND);
        assert_eq!(kind_of("victory-under-1", false), LAND);
        assert_eq!(kind_of("victory-send", false), SEND);
        assert_eq!(kind_of("victory-meter", false), OURS);
        assert_eq!(kind_of("", false), TITLE);
        assert_eq!(kind_of("", true), PRESENTER);
    }

    #[test]
    fn cycles_grow_with_work_not_with_sleep() {
        let a = cycles();
        let mut x = 0u64;
        for i in 0..5_000_000u64 {
            x = x.wrapping_mul(31).wrapping_add(i);
        }
        std::hint::black_box(x);
        let b = cycles();
        std::thread::sleep(std::time::Duration::from_millis(50));
        let c = cycles();
        assert!(b > a);
        // 50 ms asleep: far fewer cycles than 50 ms of work (~1e8 cycles).
        assert!(c - b < 20_000_000, "{}", c - b);
    }

    #[test]
    fn the_line_reads() {
        let mut pieces = vec![[0.0; 3]; KINDS];
        pieces[LINE] = [30e6, 25.0 * 3e6, 10.0];
        let mut whole = [[0.0; 4]; KINDS];
        whole[LINE] = [1.0, 27.0 * 3e6, 5e4, 2e5];
        let t = text(&pieces, &whole, 3.0, 1.0);
        assert!(t.contains("the line's thread: worked 30.00 ms wall in 10 pieces, 25.00 on a processor (83%), so 5.00 waiting inside;"), "{t}");
        assert!(t.contains("whole threads 27.00 ms on a processor (user 20.00, kernel 5.00: 20% kernel), 1 threads"), "{t}");
        let mut s = vec![vec![0.0; S_LEN]; 3];
        s[0][S_ALL] = 10.0;
        s[0][S_WITH + 1] = 2.0;
        s[0][S_LP + 4] = 7.0;
        s[0][S_LP + 5] = 3.0;
        let p = place_text(&s);
        assert!(p.contains("the line's thread 10 samples"), "{p}");
        assert!(p.contains("a THIN thread 20.0%"), "{p}");
        assert!(p.contains("4:70% 5:30%"), "{p}");
    }

    /// The cost of the calls (`--ignored --nocapture`).
    #[test]
    #[ignore]
    fn cost() {
        use windows_sys::Win32::Foundation::FILETIME;
        use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
        let n = 200_000u32;
        let at = Instant::now();
        let mut s = 0u64;
        for _ in 0..n {
            s = s.wrapping_add(cycles());
        }
        let q = at.elapsed().as_nanos() as f64 / f64::from(n);
        let at = Instant::now();
        for _ in 0..n {
            s = s.wrapping_add(processor().unwrap_or(0) as u64);
        }
        let p = at.elapsed().as_nanos() as f64 / f64::from(n);
        let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
        let at = Instant::now();
        for _ in 0..n {
            let (mut a, mut b, mut c, mut d) = (zero, zero, zero, zero);
            // SAFETY: our own thread, valid out pointers.
            unsafe { GetThreadTimes(GetCurrentThread(), &mut a, &mut b, &mut c, &mut d) };
            s = s.wrapping_add(u64::from(d.dwLowDateTime));
        }
        let g = at.elapsed().as_nanos() as f64 / f64::from(n);
        let at = Instant::now();
        for _ in 0..n {
            s = s.wrapping_add(Instant::now().elapsed().as_nanos() as u64);
        }
        let i = at.elapsed().as_nanos() as f64 / f64::from(n);
        std::hint::black_box(s);
        println!(
            "QueryThreadCycleTime (current) {q:.0} ns, GetCurrentProcessorNumberEx {p:.1} ns, GetThreadTimes {g:.0} ns, two Instant reads {i:.0} ns"
        );
    }
}
