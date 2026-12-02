//! The submissions' work as a pipeline over threads: the asking of the next
//! submission made while this one is prepared (`VICTORY_PIPE_ASK`, off by
//! default), and where every thread that does a submission's work spends its
//! time, on which kind of core (`VICTORY_PIPE_CLOCK`, with the submit clock;
//! `=0` leaves it out).
//!
//! # The asking ahead
//!
//! The submitting thread is the frame's limit (39 ms a frame of 42), and of
//! its stages "asking the write watch" is mostly a wait (run f-base: the
//! asking ran 8.5 ms a frame on the thread kept for it, the submitting
//! thread waited 6.5 ms of that): `VICTORY_ASK_FIRST` begins it only when the
//! submission has the lock, a millisecond or two before it is needed. With
//! the switch, once a submission has made its own asking and guarded its
//! view memory, the asking of the next submissions in the line
//! (`VICTORY_PIPE_ASK_DEPTH`, 2 by default, at most 4) is begun on that thread
//! ([`crate::watch::ask_next`]): it runs while this submission refreshes,
//! records and sends. When the next one comes to its asking it finds it made
//! and makes it its standing asking ([`install`]), then asks for what it does
//! not hold (the list of steps done on the card, parts joined to it) as
//! `VICTORY_ASK_FIRST` does. What may come between and how each is taken care
//! of: `crate::watch::next`. A settle of flights since it was begun (counted
//! here, [`settled`]) makes it ask whole, as a wait for flights does.
//!
//! `VICTORY_PIPE_ASK=2`: also refused when any landing came since it was
//! begun (the strictest; for a run that compares pictures).
//!
//! The ranges of a submission in the line are gathered with the line held
//! ([`crate::queue::behind_peek`]): its lists are not ours until then. The
//! time the line is held is on the line ("the line held").
//!
//! # The threads' clock
//!
//! Per frame: the submitting thread's time in submissions, the wide pool's
//! (refreshes, snapshots: `crate::shadow::wide`) per thread with how long its
//! jobs waited to start, the asking thread's, the landing pools'; for each how
//! much ran on a slow core (where the processor has two kinds) and how much
//! on a core another of our counted threads was on at the time (two threads
//! of one core share its units). The question it answers: whether the
//! helpers the submitting thread waits for are slow because they are few,
//! on the wrong cores, or waiting.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

/// `VICTORY_PIPE_ASK`: 0 off, 1 on, 2 on and strict.
fn mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| mode_of(std::env::var("VICTORY_PIPE_ASK").ok().as_deref()))
}

fn mode_of(v: Option<&str>) -> u8 {
    match v.map(str::trim) {
        None | Some("" | "0") => 0,
        Some("2") => 2,
        Some(_) => 1,
    }
}

/// Whether the asking ahead is on (with `VICTORY_ASK_FIRST`, whose thread and
/// waits it uses).
pub(super) fn on() -> bool {
    mode() > 0 && crate::watch::first()
}

/// How many submissions of the line are asked about ahead.
fn depth() -> usize {
    static DEPTH: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *DEPTH.get_or_init(|| depth_of(std::env::var("VICTORY_PIPE_ASK_DEPTH").ok().as_deref()))
}

fn depth_of(v: Option<&str>) -> usize {
    v.and_then(|v| v.trim().parse().ok()).unwrap_or(2).clamp(1, 4)
}

/// Settles of flights (`Host::settle`), ever.
static SETTLES: AtomicU64 = AtomicU64::new(0);

/// Flights were settled, or waited for until none is in the air.
pub(super) fn settled() {
    SETTLES.fetch_add(1, Relaxed);
}

/// The askings begun ahead, by the number of their entry in the line, with
/// [`SETTLES`] when each was begun.
static AHEAD: Mutex<Vec<(u64, crate::watch::NextAsking, u64)>> = Mutex::new(Vec::new());

/// Counters since the last line.
static C: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
const BEGUN: usize = 0;
const STOOD: usize = 1;
const UNTOLD: usize = 2;
const LANDED: usize = 3;
const SETTLED: usize = 4;
const NOTHING: usize = 5;
/// Begun and never used (their entry ran with another, or not next).
const UNUSED: usize = 6;
/// Of those, left by the asking thread before it began them.
const SKIPPED: usize = 7;
const WAITED_NS: usize = 8;
/// Installs that found theirs made already.
const READY: usize = 9;
const QUEUED_NS: usize = 10;
const RAN_NS: usize = 11;
const PEEK_NS: usize = 12;
const PEEKS: usize = 13;
/// Submissions that found no asking begun for them (with the switch).
const MISSED: usize = 14;

/// After a submission's own asking and its guards: the askings of the next
/// submissions in the line begun, those not begun yet.
pub(super) fn begin() {
    if !on() {
        return;
    }
    let running = crate::queue::behind_running();
    let begun: Vec<u64> = AHEAD.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|a| a.0).collect();
    let started = std::time::Instant::now();
    let mut found: Vec<(u64, Vec<(usize, usize)>)> = Vec::new();
    crate::queue::behind_peek(depth(), &mut |number, runs| {
        if Some(number) != running && !begun.contains(&number) {
            found.push((number, super::asked_ranges(runs)));
        }
    });
    C[PEEK_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    C[PEEKS].fetch_add(1, Relaxed);
    if found.is_empty() {
        return;
    }
    let settles = SETTLES.load(Relaxed);
    let mut ahead = AHEAD.lock().unwrap_or_else(|e| e.into_inner());
    for (number, ranges) in found {
        C[BEGUN].fetch_add(1, Relaxed);
        ahead.push((number, crate::watch::ask_next(ranges), settles));
    }
    // (At most a few kept: the oldest go.)
    let most = depth() + 2;
    if ahead.len() > most {
        let gone = ahead.len() - most;
        C[UNUSED].fetch_add(gone as u64, Relaxed);
        ahead.drain(..gone);
    }
}

/// An asking begun ahead for the submission now begun.
pub(super) struct Taken {
    next: crate::watch::NextAsking,
    settles: u64,
}

/// At a submission's start: the asking begun ahead for its entry in the
/// line, if there is one; those of entries before it are let go.
pub(super) fn take() -> Option<Taken> {
    if !on() {
        return None;
    }
    let running = crate::queue::behind_running()?;
    let mut ahead = AHEAD.lock().unwrap_or_else(|e| e.into_inner());
    let (taken, unused) = sort_out(&mut ahead, running);
    C[UNUSED].fetch_add(unused as u64, Relaxed);
    if taken.is_none() {
        C[MISSED].fetch_add(1, Relaxed);
    }
    taken.map(|(next, settles)| Taken { next, settles })
}

/// Of the askings begun ahead (by entry number), the one of entry `running`
/// taken out; those of entries after it kept, in order; those before let go
/// (how many).
fn sort_out<T>(ahead: &mut Vec<(u64, T, u64)>, running: u64) -> (Option<(T, u64)>, usize) {
    let mut taken = None;
    let mut unused = 0;
    let mut kept = Vec::with_capacity(ahead.len());
    for (number, next, settles) in ahead.drain(..) {
        if number == running && taken.is_none() {
            taken = Some((next, settles));
        } else if number > running {
            kept.push((number, next, settles));
        } else {
            unused += 1;
        }
    }
    *ahead = kept;
    (taken, unused)
}

/// Where the submission asked: the asking begun ahead made its standing one,
/// if nothing came between that it does not hold. `false`: nothing stands
/// from it, and the submission asks whole.
pub(super) fn install(taken: Taken) -> bool {
    if taken.next.made() {
        C[READY].fetch_add(1, Relaxed);
    }
    if SETTLES.load(Relaxed) != taken.settles {
        C[WAITED_NS].fetch_add(taken.next.wait(), Relaxed);
        C[SETTLED].fetch_add(1, Relaxed);
        return false;
    }
    let began = std::time::Instant::now();
    let verdict = taken.next.install(mode() == 2);
    C[WAITED_NS].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
    use crate::watch::Installed;
    C[match verdict {
        Installed::Stands => STOOD,
        Installed::Nothing => NOTHING,
        Installed::Untold => UNTOLD,
        Installed::Landed => LANDED,
    }]
    .fetch_add(1, Relaxed);
    verdict == Installed::Stands
}

/// An asking begun ahead ran: how long it was queued, how long it ran.
pub(crate) fn early_ran(queued_ns: u64, ran_ns: u64) {
    C[QUEUED_NS].fetch_add(queued_ns, Relaxed);
    C[RAN_NS].fetch_add(ran_ns, Relaxed);
}

/// An asking begun ahead was let go before the asking thread began it.
pub(crate) fn early_skipped() {
    C[SKIPPED].fetch_add(1, Relaxed);
}

// The threads' clock.

/// Whether the threads are timed: with the submit clock, unless
/// `VICTORY_PIPE_CLOCK=0`.
pub(crate) fn clocked() -> bool {
    crate::toggled!("VICTORY_SUBMIT_CLOCK") && crate::toggled!("VICTORY_PIPE_CLOCK")
}

/// The kinds of threads timed.
pub(crate) const SUBMIT: usize = 0;
pub(crate) const WIDE: usize = 1;
pub(crate) const ASKER: usize = 2;
pub(crate) const LAND: usize = 3;
const KINDS: usize = 4;
const KIND_NAMES: [&str; KINDS] = ["the submitting thread", "the wide pool", "the asking thread", "the landing pools"];

/// Per kind: ns, ns on a slow core, ns on a core shared with another of ours, pieces.
static T: [[AtomicU64; 4]; KINDS] = [const { [const { AtomicU64::new(0) }; 4] }; KINDS];
/// The wide pool per thread (by its number): ns.
const WORKERS: usize = 8;
static W: [AtomicU64; WORKERS] = [const { AtomicU64::new(0) }; WORKERS];
/// The wide pool's jobs: ns from queued to begun, and how many.
static QUEUE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Our counted threads on each core now (by the core's index).
static ON_CORE: [AtomicUsize; 64] = [const { AtomicUsize::new(0) }; 64];

/// A piece of work of a kind of thread, timed until dropped.
pub(crate) struct Timer {
    kind: usize,
    worker: Option<usize>,
    at: std::time::Instant,
    slow: bool,
    core: Option<u8>,
    shared: bool,
}

impl Timer {
    /// `None` with the clock off. `worker`: the wide pool's thread number.
    pub(crate) fn begin(kind: usize, worker: Option<usize>) -> Option<Timer> {
        if !clocked() {
            return None;
        }
        let (slow, core) = crate::cores::now();
        let shared = core.is_some_and(|c| ON_CORE[c as usize % 64].fetch_add(1, Relaxed) > 0);
        Some(Timer { kind, worker, at: std::time::Instant::now(), slow, core, shared })
    }
}

impl Drop for Timer {
    fn drop(&mut self) {
        let ns = self.at.elapsed().as_nanos() as u64;
        if let Some(c) = self.core {
            ON_CORE[c as usize % 64].fetch_sub(1, Relaxed);
        }
        // (Where it ended too: half the time to each look.)
        let (slow_end, _) = crate::cores::now();
        let slow = ns / 2 * u64::from(self.slow) + ns / 2 * u64::from(slow_end);
        let t = &T[self.kind];
        t[0].fetch_add(ns, Relaxed);
        t[1].fetch_add(slow, Relaxed);
        t[2].fetch_add(if self.shared { ns } else { 0 }, Relaxed);
        t[3].fetch_add(1, Relaxed);
        if let Some(w) = self.worker {
            W[w % WORKERS].fetch_add(ns, Relaxed);
        }
    }
}

/// A job of the wide pool waited `ns` from queued to begun.
pub(crate) fn queued(ns: u64) {
    QUEUE[0].fetch_add(ns, Relaxed);
    QUEUE[1].fetch_add(1, Relaxed);
}

/// The frame line's words: the threads' clock, and the asking ahead.
pub(super) fn line(frames: f64) {
    if frames <= 0.0 {
        return;
    }
    if clocked() {
        let t: Vec<[f64; 4]> = T.iter().map(|k| k.each_ref().map(|n| n.swap(0, Relaxed) as f64)).collect();
        let w: Vec<f64> = W.iter().map(|n| n.swap(0, Relaxed) as f64 / 1e6 / frames).collect();
        let q = QUEUE.each_ref().map(|n| n.swap(0, Relaxed) as f64);
        tracing::info!("{}", threads_text(&t, &w, q, frames));
    }
    let c: Vec<f64> = C.iter().map(|n| n.swap(0, Relaxed) as f64).collect();
    if on() {
        tracing::info!("{}", ahead_text(&c, frames, mode(), depth()));
    }
}

fn threads_text(t: &[[f64; 4]], w: &[f64], q: [f64; 2], frames: f64) -> String {
    let pct = |part: f64, all: f64| if all > 0.0 { 100.0 * part / all } else { 0.0 };
    let kinds: Vec<String> = t
        .iter()
        .zip(KIND_NAMES)
        .map(|(k, name)| {
            format!(
                "{name} {:.2} ms in {:.0} pieces ({:.0}% on slow cores, {:.0}% on a core with another of ours)",
                k[0] / 1e6 / frames,
                k[3] / frames,
                pct(k[1], k[0]),
                pct(k[2], k[0])
            )
        })
        .collect();
    let busy: Vec<String> = w.iter().map(|ms| format!("{ms:.2}")).collect();
    let (most, sum, n) = w.iter().fold((0.0f64, 0.0, 0), |(m, s, n), &x| (m.max(x), s + x, n + usize::from(x > 0.0)));
    let mean = if n > 0 { sum / n as f64 } else { 0.0 };
    format!(
        "the pipeline's threads per frame (VICTORY_PIPE_CLOCK): {}; the wide pool by thread {} ms (the busiest {:.2}x the mean), its jobs waited {:.2} ms to begin ({:.1} jobs, {:.0} us each)",
        kinds.join(", "),
        busy.join("/"),
        if mean > 0.0 { most / mean } else { 0.0 },
        q[0] / 1e6 / frames,
        q[1] / frames,
        if q[1] > 0.0 { q[0] / 1e3 / q[1] } else { 0.0 },
    )
}

fn ahead_text(c: &[f64], frames: f64, mode: u8, depth: usize) -> String {
    let per = |i: usize| c[i] / frames;
    let ms = |i: usize| c[i] / 1e6 / frames;
    format!(
        "the next submissions' askings made ahead per frame (VICTORY_PIPE_ASK={mode}, depth {depth}): {:.1} begun, {:.1} stood \
         ({:.1} of them made before they were needed), refused: {:.1} an untold write since, {:.1} a settle of flights since, {:.1} a landing since; \
         {:.1} found nothing to ask; {:.1} not used ({:.1} of them never begun); {:.1} submissions had none; {:.2} ms waited for at the \
         submissions' askings, {:.2} ms queued, {:.2} ms running on the asking thread; the line held {:.3} ms in {:.1} looks",
        per(BEGUN),
        per(STOOD),
        per(READY),
        per(UNTOLD),
        per(SETTLED),
        per(LANDED),
        per(NOTHING),
        per(UNUSED),
        per(SKIPPED),
        per(MISSED),
        ms(WAITED_NS),
        ms(QUEUED_NS),
        ms(RAN_NS),
        ms(PEEK_NS),
        per(PEEKS),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switches_read_as_documented() {
        assert_eq!(mode_of(None), 0);
        assert_eq!(mode_of(Some("0")), 0);
        assert_eq!(mode_of(Some("1")), 1);
        assert_eq!(mode_of(Some(" 2 ")), 2);
        assert_eq!(mode_of(Some("yes")), 1);
        assert_eq!(depth_of(None), 2);
        assert_eq!(depth_of(Some("9")), 4);
        assert_eq!(depth_of(Some("0")), 1);
        assert_eq!(depth_of(Some("3")), 3);
    }

    #[test]
    fn the_lines_say_per_frame() {
        let t = [[20e6, 10e6, 0.0, 44.0], [40e6, 0.0, 20e6, 100.0], [8e6, 0.0, 0.0, 22.0], [0.0; 4]];
        let w = [10.0, 10.0, 5.0, 5.0, 0.0, 0.0, 0.0, 0.0];
        let line = threads_text(&t, &w, [2e6, 100.0], 2.0);
        assert!(line.contains("the submitting thread 10.00 ms in 22 pieces (50% on slow cores, 0% on a core with another of ours)"), "{line}");
        assert!(line.contains("the wide pool 20.00 ms in 50 pieces (0% on slow cores, 50% on a core with another of ours)"), "{line}");
        assert!(line.contains("10.00/10.00/5.00/5.00/0.00"), "{line}");
        assert!(line.contains("(the busiest 1.33x the mean)"), "{line}");
        assert!(line.contains("its jobs waited 1.00 ms to begin (50.0 jobs, 20 us each)"), "{line}");
        let mut c = [0.0; 16];
        c[BEGUN] = 44.0;
        c[STOOD] = 40.0;
        c[UNTOLD] = 2.0;
        c[WAITED_NS] = 3e6;
        let line = ahead_text(&c, 2.0, 1, 2);
        assert!(line.contains("(VICTORY_PIPE_ASK=1, depth 2): 22.0 begun, 20.0 stood"), "{line}");
        assert!(line.contains("refused: 1.0 an untold write since"), "{line}");
        assert!(line.contains("1.50 ms waited for"), "{line}");
    }

    #[test]
    fn a_submission_takes_its_own_asking_and_lets_older_ones_go() {
        let mut ahead = vec![(3, "c", 0), (5, "e", 1), (6, "f", 1), (4, "d", 0)];
        let (taken, unused) = sort_out(&mut ahead, 5);
        assert_eq!(taken, Some(("e", 1)));
        assert_eq!(unused, 2);
        assert_eq!(ahead, vec![(6, "f", 1)]);
        // None for it: the later ones stay.
        let (taken, unused) = sort_out(&mut ahead, 2);
        assert_eq!((taken, unused), (None, 0));
        assert_eq!(ahead.len(), 1);
    }

    /// The timer counts on the right kind and thread, and gives the core back.
    #[test]
    fn a_timer_counts_its_kind() {
        if !clocked() {
            return;
        }
        let before = T[LAND][3].load(Relaxed);
        drop(Timer::begin(LAND, Some(3)));
        assert!(T[LAND][3].load(Relaxed) > before);
        assert!(ON_CORE.iter().all(|n| n.load(Relaxed) < usize::MAX / 2), "a core count went below zero");
    }
}
