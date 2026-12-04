//! Submissions prepared and sent by a thread of ours, in order, instead of by
//! the thread of the title that submits them (`VICTORY_ASYNC_SUBMIT=1`).
//!
//! The idea and the argument are fxceless/victory-fork's, commit f85101b6
//! (GPL-3.0-or-later, as this): a profile had the title's render thread inside
//! `queue::execute` for 202 of 292 ms of a frame while its recording threads
//! and the card stood idle, and the title does nothing with the result of that
//! work: it only has to be done before the lists run, in order. (Here, at
//! 77-79 ms a frame: 58 ms of it in the submit calls, the card idle for 37 ms
//! behind them.) What differs from that commit: one line for all queues, kept
//! in the order of the title's calls; the present stands in it too; nobody but
//! our thread runs what is in it.
//!
//! With the switch a submission's lists are taken from the title's lists (as
//! they are for every flight, `crate::list::detach`) and put in the [`Lane`],
//! with what they wait for, the queues' fence waits and signals, and the
//! presents. [`Lane::serve`], on a thread of ours, takes from it whatever is
//! free to run, the oldest first; within a queue the order is the title's,
//! always. What tells the title that work is done (fence values,
//! bottom-of-pipe writes) is told by the flights as before, when the card has
//! run them: later than the title's call by more than before, never earlier.
//!
//! What the title may do between its submit call and the moment our thread
//! prepares the lists, and why that is all right:
//!
//! - Reset or release the lists and allocators: their host sides, upload
//!   memory and draw state were taken out of them.
//! - Write upload memory, descriptors, constants for later lists: those of
//!   lists submitted are the card's to read until a fence behind them is
//!   reached, on the console as here; no fence behind them is reached before
//!   the lists have run ([`signal`] goes into the line behind them).
//! - Signal, wait, present on the queue: in the line behind them.
//! - Write a fence or a value in memory by the CPU: at once; our thread looks
//!   at what it stands at again ([`wake`], and every millisecond).
//! - Map pages (`CopyPageMappingsBatchX`): at once, as before, where the lists
//!   on the card may be reading them too; the bytes of uploads were read when
//!   the lists were recorded.
//! - Ask for something that has to see earlier submissions done (a read-back,
//!   a fence waited for without an event): [`drain`] first.
//! - Release a texture or a view's memory: what is retired waits for what is
//!   in the line too ([`queued`]).
//!
//! The line is bounded: a present returns when the one before it was shown
//! ([`frames_most`]), and a submission when at most [`runs_most`] are in the
//! line.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use super::This;
use crate::fence::FenceRef;

/// One thing in the line: what it stands at, if it does, and what it does.
pub(super) trait Work: Send {
    /// What has to be met before it goes.
    type Ask;
    fn ask(&self) -> Option<Self::Ask>;
    fn met(ask: &Self::Ask) -> bool;
    /// [`Work::met`] without a wait for anything (the card, flights to land):
    /// `None` if only such a wait can tell (`VICTORY_LANE_LEAN`).
    fn met_known(ask: &Self::Ask) -> Option<bool> {
        Some(Self::met(ask))
    }
    /// Whether it is a present: everything before it goes first, met or not.
    fn shows(&self) -> bool;
    /// Whether it is a submission.
    fn runs(&self) -> bool;
    /// Whether it stands for other work, which takes its place in the line
    /// once it is free to go ([`Work::unfold`]).
    fn folded(&self) -> bool {
        false
    }
    fn unfold(self) -> Vec<Self>
    where
        Self: Sized,
    {
        vec![self]
    }
    /// Waits until a folded one is free to go.
    fn settle(_: &Self::Ask) {}
    /// Takes `next`, what its queue was given behind it, along to be done with
    /// it; or gives it back. Whether it is a submission that was taken.
    fn take_along(&mut self, next: Self) -> Result<bool, Self>
    where
        Self: Sized,
    {
        Err(next)
    }
    /// Does it. `forced`: its wait was not met.
    fn go(self, forced: bool);
    /// Told the number it has in the line when it is put there, or when it
    /// is unfolded into its parts (which keep the number of what they stood
    /// for): `crate::host::pipe`'s askings ahead tell by it which lists were
    /// in the line before an asking was begun.
    fn numbered(&self, _number: u64) {}
    /// Renderer port #7 (`crate::port_journal`, from renderer patch #4): a mark taken when an entry is
    /// put in the line (by the thread that puts it, before the line's lock):
    /// the round of the heaps' records begun after that. 0: none.
    fn mark_now() -> u64 {
        0
    }
    /// A mark taken when a wait goes or is taken along (on our thread): a
    /// round that begins after.
    fn mark_later() -> u64 {
        0
    }
    /// Whether what its queue has behind this wait may have been written
    /// only just before the wait was met (by the CPU, which writes, then
    /// meets the wait): it was met in memory. A wait met by a bottom-of-pipe
    /// write of a flight or of the submission it is taken along with is the
    /// card's order, not the CPU's.
    fn raises(&self) -> bool {
        true
    }
    /// Told just before [`Work::go`] of a submission: the highest mark of
    /// what it is made of and of the waits its queue went past.
    fn marked(&mut self, _mark: u64) {}
    /// What an ask not met stands for (`VICTORY_TITLE_CLOCK`): one of the
    /// `S_` places.
    fn stand(_ask: &Self::Ask) -> usize {
        S_OTHER
    }
    /// Whether `ask` is for lists being translated (cheap: no settle).
    fn translating(_ask: &Self::Ask) -> bool {
        false
    }
    /// Whether the line's thread helps translate the lists it stands at
    /// (`VICTORY_LINE_HELPS`).
    fn helps() -> bool {
        false
    }
    /// The line's thread stands at `asks` (for lists being translated, the
    /// oldest head's first): it translates some of them itself; whether it
    /// did anything ([`Work::helps`]).
    fn help(_asks: &[&Self::Ask]) -> bool {
        false
    }
    /// Whether this entry, once done, meets `ask` (a signal of the fence).
    fn meets(&self, _ask: &Self::Ask) -> bool {
        false
    }
    /// Whether [`Work::looked`] is told anything (`VICTORY_VALUE_WAITS`).
    fn watches() -> bool {
        false
    }
    /// Told after each look at the heads ([`Work::watches`]): each queue's
    /// first entry's number and ask, the number of the one that goes
    /// (`None`: the line stands), how the stand before this look ended (a
    /// `memval::END_` place) and the number the next entry gets.
    fn looked(_heads: &[(u64, Option<&Self::Ask>)], _ready: Option<u64>, _end: u8, _next: u64) {}
    /// The line stood at its last look: whether it polls what it stands at
    /// rather than wait for a wake or the millisecond (`VICTORY_VALUE_WAITS=2`).
    fn poll_begin() -> bool {
        false
    }
    /// [`Work::poll_begin`]: whether something polled is met now.
    fn poll() -> bool {
        false
    }
}

/// What the line's thread stood at, with only waits not met
/// ([`title_clock`]): a fence whose signal is behind flights in the air (the
/// card runs them, then they land); a fence another queue's entry further on
/// in the line signals; a fence nothing has signalled yet (the title's CPU,
/// or a submission not made yet); a memory value; lists being translated; a
/// present behind the rest, or anything else.
const S_FLIGHT: usize = 0;
const S_LINE: usize = 1;
const S_CPU: usize = 2;
const S_VALUE: usize = 3;
const S_LISTS: usize = 4;
const S_OTHER: usize = 5;
const STANDS: usize = 6;

/// What the line stands at now (an `S_` place), set by [`Lane::step`] when it
/// finds nothing free to run.
static STANDING_AT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(S_OTHER);

/// Whether the line stands at lists being translated now, set by
/// [`Lane::step`] whatever the switches (for `crate::list::thin`'s line):
/// 0 not; 1 the oldest head is a submission whose lists are being
/// translated; 2 another head is (the oldest stands at something else).
/// The line's thread waits for the translation in its plain stand (a
/// condition variable woken by `crate::queue::line_moved`), not in
/// `Recording::wait`, so the threads' own count missed it.
static STANDING_LISTS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

struct Entry<W> {
    number: u64,
    queue: usize,
    what: W,
    /// [`Work::mark_now`] when it was put in the line.
    mark: u64,
}

struct State<W> {
    /// In the order of the title's calls, whatever queue they were made on.
    items: VecDeque<Entry<W>>,
    /// The number the next entry gets.
    next: u64,
    /// The queue whose entry is being done now (it is no longer in `items`;
    /// what that queue is given stays behind it all the same).
    running: Option<usize>,
    /// Other queues whose entries were taken out to be done with it
    /// (`VICTORY_JOIN_ACROSS`): what they are given stays behind it too.
    along: Vec<usize>,
    /// Times a look at the line was asked for, and the last of them that a
    /// whole look has followed.
    asked: u64,
    served: u64,
    /// Presents and submissions in the line or being done.
    presents: usize,
    runs: usize,
    /// Per queue, the highest [`Work::mark_later`] of the waits it went past:
    /// what is behind a wait may have been written only before the wait was
    /// met, not before it was put in the line.
    floors: Vec<(usize, u64)>,
}

impl<W> State<W> {
    fn floor(&self, queue: usize) -> u64 {
        self.floors.iter().find(|f| f.0 == queue).map_or(0, |f| f.1)
    }

    fn raise(&mut self, queue: usize, mark: u64) {
        match self.floors.iter_mut().find(|f| f.0 == queue) {
            Some(f) => f.1 = f.1.max(mark),
            None => self.floors.push((queue, mark)),
        }
    }
}

/// See the module's text.
pub(super) struct Lane<W: Work> {
    state: Mutex<State<W>>,
    /// Something to look at.
    work: Condvar,
    /// Something was done, or a look at the line ended.
    moved: Condvar,
}

impl<W: Work> Lane<W> {
    pub(super) const fn new() -> Self {
        Lane {
            state: Mutex::new(State {
                items: VecDeque::new(),
                next: 0,
                running: None,
                along: Vec::new(),
                asked: 0,
                served: 0,
                presents: 0,
                runs: 0,
                floors: Vec::new(),
            }),
            work: Condvar::new(),
            moved: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State<W>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn put(state: &mut State<W>, queue: usize, what: W, mark: u64) {
        state.presents += usize::from(what.shows());
        state.runs += usize::from(what.runs());
        let number = state.next;
        state.next += 1;
        what.numbered(number);
        state.items.push_back(Entry { number, queue, what, mark });
    }

    /// Adds to the end of the line, and has it looked at.
    pub(super) fn push(&self, queue: usize, what: impl IntoIterator<Item = W>) {
        let what: Vec<W> = what.into_iter().collect();
        let mark = if what.iter().any(W::runs) { W::mark_now() } else { 0 };
        let mut state = self.lock();
        for what in what {
            Self::put(&mut state, queue, what, mark);
        }
        state.asked += 1;
        drop(state);
        self.work.notify_one();
    }

    /// Adds `what` if `queue` has anything in the line or being done (or
    /// `always`); else does `now`, with nothing of the queue's able to come
    /// in between.
    pub(super) fn push_behind(&self, queue: usize, always: bool, what: W, now: impl FnOnce()) {
        let mut state = self.lock();
        if always
            || state.running == Some(queue)
            || state.along.contains(&queue)
            || state.items.iter().any(|e| e.queue == queue)
        {
            Self::put(&mut state, queue, what, 0);
        } else {
            now();
        }
        state.asked += 1;
        drop(state);
        self.work.notify_one();
    }

    /// Has the line looked at: something an entry stands at may have moved.
    pub(super) fn wake(&self) {
        let mut state = self.lock();
        if state.items.is_empty() {
            return;
        }
        state.asked += 1;
        drop(state);
        self.work.notify_one();
    }

    /// [`Lane::wake`], if the line is not held now.
    fn poke(&self) {
        let Ok(mut state) = self.state.try_lock() else {
            return;
        };
        if state.items.is_empty() {
            return;
        }
        state.asked += 1;
        drop(state);
        self.work.notify_one();
    }

    /// Waits until everything in the line that is free to run has been done
    /// (what comes in after this call may not be).
    pub(super) fn drain(&self) {
        let folded: Vec<W::Ask> =
            self.lock().items.iter().filter(|e| e.what.folded()).filter_map(|e| e.what.ask()).collect();
        folded.iter().for_each(W::settle);
        let mut state = self.lock();
        if state.items.is_empty() && state.running.is_none() {
            return;
        }
        state.asked += 1;
        let ticket = state.asked;
        self.work.notify_one();
        while state.served < ticket {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Waits until at most `most` presents are in the line.
    pub(super) fn wait_presents(&self, most: usize) {
        let mut state = self.lock();
        while state.presents > most {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Waits until at most `most` submissions are in the line, or what is
    /// left of it stands at something.
    pub(super) fn wait_runs(&self, most: usize) {
        let mut state = self.lock();
        while state.runs > most && state.served < state.asked {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Looks at the line for as long as the process runs.
    fn serve(&self) -> ! {
        let clock = title_clock();
        loop {
            let (asked, limit) = {
                let mut state = self.lock();
                while state.asked == state.served {
                    // (`VICTORY_TITLE_CLOCK`: the time this thread stood with
                    // nothing to do, and with something it could not do yet.)
                    let idle = clock.then(Instant::now);
                    let empty = state.items.is_empty();
                    // (Lists being translated: timed whatever the switches.)
                    let lists = if empty { 0 } else { STANDING_LISTS.load(Relaxed) };
                    let lists_idle = (lists != 0).then(Instant::now);
                    if empty {
                        state = self.work.wait(state).unwrap_or_else(|e| e.into_inner());
                    } else {
                        // It stands at something the CPU may write without
                        // a call of ours.
                        let helps = lists != 0 && W::helps();
                        if helps {
                            crate::list::thin::line_stands(true);
                        }
                        // (`VICTORY_VALUE_WAITS=2`: memory values the title's
                        // CPU may write are polled, the wakes still seen.)
                        let end;
                        (state, end) = if !helps && W::poll_begin() {
                            self.stand_polling(state, memval::poll_most(), W::poll)
                        } else {
                            let (back, out) =
                                self.work.wait_timeout(state, Duration::from_millis(1)).unwrap_or_else(|e| e.into_inner());
                            (back, if out.timed_out() { memval::END_TIMEOUT } else { memval::END_WOKEN })
                        };
                        memval::stand_ended(end);
                        if helps {
                            crate::list::thin::line_stands(false);
                        }
                        if let Some(at) = lists_idle {
                            crate::list::thin::line_stood(lists == 1, at.elapsed());
                        }
                        if let Some(idle) = idle {
                            let us = idle.elapsed().as_micros() as u64;
                            TITLE[T_STANDING].fetch_add(us, Relaxed);
                            let at = STANDING_AT.load(Relaxed).min(STANDS - 1);
                            STOOD[at].fetch_add(us, Relaxed);
                            STOOD[STANDS + at].fetch_add(1, Relaxed);
                            if end == memval::END_TIMEOUT {
                                STOOD[2 * STANDS].fetch_add(1, Relaxed);
                            }
                        }
                        // (Timed out, or a value polled is met: looked at.)
                        if end != memval::END_WOKEN {
                            break;
                        }
                        continue;
                    }
                    if let Some(idle) = idle {
                        TITLE[T_EMPTY].fetch_add(idle.elapsed().as_micros() as u64, Relaxed);
                    }
                }
                (state.asked, state.next)
            };
            let looking = lane_clock().then(Instant::now);
            self.look(limit);
            if let Some(looking) = looking {
                LANE_T[L_LOOK].fetch_add(looking.elapsed().as_nanos() as u64, Relaxed);
                LANE_T[L_LOOKS].fetch_add(1, Relaxed);
            }
            let mut state = self.lock();
            state.served = state.served.max(asked);
            drop(state);
            self.moved.notify_all();
        }
    }

    /// The stand of [`Lane::serve`] with `VICTORY_VALUE_WAITS=2`: rather than
    /// sleep until a wake or the millisecond, polls `met` about every
    /// [`memval::POLL_TICK`] (yielding the processor in between) and looks for
    /// a wake at each tick, for at most `most`. How it ended (a
    /// `memval::END_` place); the line's lock again.
    fn stand_polling<'a>(
        &'a self,
        state: MutexGuard<'a, State<W>>,
        most: Duration,
        met: impl Fn() -> bool,
    ) -> (MutexGuard<'a, State<W>>, u8) {
        let began = Instant::now();
        let asked = state.asked;
        drop(state);
        let end = loop {
            let tick = Instant::now() + memval::POLL_TICK;
            while Instant::now() < tick {
                std::hint::spin_loop();
                std::thread::yield_now();
            }
            // (Held: someone puts something in or wakes the line now.)
            match self.state.try_lock() {
                Ok(state) if state.asked == asked => {}
                _ => break memval::END_WOKEN,
            }
            if met() {
                break memval::END_POLLED;
            }
            if began.elapsed() >= most {
                break memval::END_TIMEOUT;
            }
        };
        memval::polled(began.elapsed(), end);
        (self.lock(), end)
    }

    /// Does what is free to run of the entries before number `limit`.
    pub(super) fn look(&self, limit: u64) {
        while self.step(limit) {}
    }

    /// The parts of `entry`, which stands for them, in place `at`.
    fn unfold(state: &mut State<W>, at: usize, entry: Entry<W>) {
        let (number, queue, runs, mark) = (entry.number, entry.queue, usize::from(entry.what.runs()), entry.mark);
        let parts = entry.what.unfold();
        state.runs -= runs;
        state.runs += parts.iter().filter(|p| p.runs()).count();
        for (i, what) in parts.into_iter().enumerate() {
            what.numbered(number);
            state.items.insert(at + i, Entry { number, queue, what, mark });
        }
    }

    /// `VICTORY_JOIN_ACROSS`: takes the first entry of another queue that
    /// can go with `entry` along (in the line before `reach` and before any
    /// present; not one being translated), the oldest first; whether it did.
    /// Each queue's first entry only, so each queue keeps its order; one
    /// that cannot be taken keeps its queue's place for the rest of this
    /// look.
    fn take_across(&self, entry: &mut Entry<W>, reach: u64, runs: &mut usize, mark: &mut u64, along: &mut Vec<usize>) -> bool {
        let mut tried: Vec<usize> = vec![entry.queue];
        loop {
            let next = {
                let mut state = self.lock();
                let mut seen: Vec<usize> = vec![entry.queue];
                let mut found = None;
                for (at, e) in state.items.iter().enumerate() {
                    if e.number >= reach || e.what.shows() {
                        break;
                    }
                    if seen.contains(&e.queue) {
                        continue;
                    }
                    seen.push(e.queue);
                    if !tried.contains(&e.queue) && !e.what.folded() {
                        found = Some(at);
                        break;
                    }
                }
                let Some(at) = found else {
                    return false;
                };
                let Some(next) = state.items.remove(at) else {
                    return false;
                };
                // What its queue is given from now on stays behind it.
                if !state.along.contains(&next.queue) {
                    state.along.push(next.queue);
                }
                (at, next)
            };
            let (at, Entry { number, queue, what, mark: theirs }) = next;
            tried.push(queue);
            let waits = what.ask().is_some() && what.raises();
            JOIN_COUNT.set(JoinCount::Quiet);
            let took = entry.what.take_along(what);
            JOIN_COUNT.set(JoinCount::Kept);
            match took {
                Ok(run) => {
                    *runs += usize::from(run);
                    *mark = (*mark).max(theirs);
                    if waits {
                        let later = W::mark_later();
                        self.lock().raise(queue, later);
                    }
                    if !along.contains(&queue) {
                        along.push(queue);
                    }
                    JOIN_ACROSS[usize::from(!run)].fetch_add(1, Relaxed);
                    return true;
                }
                Err(what) => {
                    self.lock().items.insert(at, Entry { number, queue, what, mark: theirs });
                    JOIN_ACROSS[2].fetch_add(1, Relaxed);
                }
            }
        }
    }

    /// `VICTORY_JOIN_ARRIVE_US`: with nothing of `queue` in the line, nothing
    /// else in it but translations, and no present, waits for the title's
    /// next entry, at most what is `left` of the time; the reach of the
    /// line then (`Some`) if something came in.
    fn arrival(&self, queue: usize, left: &mut Duration) -> Option<u64> {
        if left.is_zero() {
            return None;
        }
        let began = Instant::now();
        let mut state = self.lock();
        if state.presents > 0 || state.items.iter().any(|e| !e.what.folded()) {
            return None;
        }
        JOIN_ARRIVALS[0].fetch_add(1, Relaxed);
        let before = state.next;
        let (mut came, mut other) = (false, false);
        loop {
            if state.items.iter().any(|e| e.queue == queue && e.number >= before) {
                came = true;
                break;
            }
            // (Something else came: done waiting; looked at as the rest is,
            // `VICTORY_JOIN_ACROSS` may take it.)
            if state.presents > 0 || state.items.iter().any(|e| !e.what.folded()) {
                other = true;
                break;
            }
            let spent = began.elapsed();
            if spent >= *left {
                break;
            }
            let (back, _) = self.work.wait_timeout(state, *left - spent).unwrap_or_else(|e| e.into_inner());
            state = back;
        }
        let reach = state.next;
        drop(state);
        let spent = began.elapsed();
        *left = left.saturating_sub(spent);
        JOIN_ARRIVALS[1].fetch_add(u64::from(came), Relaxed);
        JOIN_ARRIVALS[2].fetch_add(spent.as_micros() as u64, Relaxed);
        (came || other).then_some(reach)
    }

    /// Does one entry: the oldest that is the first of its queue and free to
    /// run. Whether there was one. Only one thread calls this.
    fn step(&self, limit: u64) -> bool {
        if !lane_clock() {
            return self.step_timed(limit, &mut None);
        }
        let began = Instant::now();
        let mut lap = Some(began);
        let did = self.step_timed(limit, &mut lap);
        LANE_T[L_TOTAL].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
        LANE_T[L_STEPS].fetch_add(1, Relaxed);
        if !did {
            LANE_T[L_EMPTY].fetch_add(1, Relaxed);
        }
        did
    }

    /// [`Lane::step`]; `lap` ([`lane_clock`]): when the part being timed began.
    fn step_timed(&self, limit: u64, lap: &mut Option<Instant>) -> bool {
        STANDING_LISTS.store(0, Relaxed);
        // Each queue's first entry, oldest first.
        let mut heads: Vec<(u64, usize, Option<W::Ask>, bool)> = Vec::new();
        // Whether one of them stands for others not known yet.
        let mut folded = false;
        // (`VICTORY_VALUE_WAITS`: how the stand before this look ended, and
        // the number the next entry gets.)
        let end = memval::stand_end();
        let next;
        {
            let state = self.lock();
            next = state.next;
            for e in state.items.iter().take_while(|e| e.number < limit) {
                if !heads.iter().any(|h| h.1 == e.queue) {
                    heads.push((e.number, e.queue, e.what.ask(), e.what.shows()));
                    folded |= e.what.folded();
                }
            }
        }
        lane_lap(lap, L_HEADS);
        let Some(&(first, ..)) = heads.first() else {
            return false;
        };
        // (`VICTORY_TITLE_CLOCK`: the time spent finding out, which settles
        // flights for a memory value not known to be met.)
        let checking = title_clock().then(Instant::now);
        // A present comes behind everything given before it.
        let free = |number: u64, shows: bool| !shows || number == first || !super::forces();
        // ([`lane_clock`]: the checks that took long, which waited for the
        // card inside.)
        let clocked = lap.is_some();
        let met = |ask: &W::Ask| {
            if !clocked {
                return W::met(ask);
            }
            let at = Instant::now();
            let met = W::met(ask);
            let ns = at.elapsed().as_nanos() as u64;
            if ns > 500_000 {
                LANE_T[L_SLOW_METS].fetch_add(1, Relaxed);
                LANE_T[L_SLOW_MET_NS].fetch_add(ns, Relaxed);
            }
            met
        };
        let ready = if lane_lean() {
            // First what is known without a wait; only if nothing is, the
            // heads that a wait for the card would tell, oldest first.
            let known: Vec<Option<bool>> = heads
                .iter()
                .map(|(number, _, ask, shows)| match ask {
                    Some(ask) => W::met_known(ask),
                    None => Some(free(*number, *shows)),
                })
                .collect();
            match heads.iter().zip(&known).find(|(_, k)| **k == Some(true)) {
                Some((head, _)) => {
                    lane_lap(lap, L_MET_KNOWN);
                    Some(head)
                }
                None => {
                    lane_lap(lap, L_MET_KNOWN);
                    let unsure = known.iter().filter(|k| k.is_none()).count() as u64;
                    let full = heads
                        .iter()
                        .zip(&known)
                        .find(|(head, k)| k.is_none() && head.2.as_ref().is_some_and(met))
                        .map(|(head, _)| head);
                    if unsure > 0 && clocked {
                        LANE_T[L_UNSURE_LOOKS].fetch_add(1, Relaxed);
                    }
                    lane_lap(lap, L_MET_WAITED);
                    full
                }
            }
        } else {
            let ready = heads.iter().find(|(number, _, ask, shows)| match ask {
                Some(ask) => met(ask),
                None => free(*number, *shows),
            });
            lane_lap(lap, L_MET_WAITED);
            ready
        };
        if let Some(checking) = checking {
            STOOD[2 * STANDS + 1].fetch_add(checking.elapsed().as_micros() as u64, Relaxed);
        }
        if W::watches() {
            let seen: Vec<(u64, Option<&W::Ask>)> = heads.iter().map(|h| (h.0, h.2.as_ref())).collect();
            W::looked(&seen, ready.map(|h| h.0), end, next);
        }
        if ready.is_none() {
            // (No head is met: each one with an ask stands at it.)
            let lists = |h: &(u64, usize, Option<W::Ask>, bool)| h.2.as_ref().is_some_and(W::translating);
            let at = if heads.first().is_some_and(lists) {
                1
            } else if heads.iter().any(lists) {
                2
            } else {
                0
            };
            STANDING_LISTS.store(at, Relaxed);
            // (`VICTORY_LINE_HELPS`: rather than stand at lists being
            // translated, this thread translates some itself, then looks
            // again. Nothing of the line is held.)
            if at != 0 && W::helps() {
                let asks: Vec<&W::Ask> = heads.iter().filter_map(|h| h.2.as_ref()).filter(|a| W::translating(a)).collect();
                if W::help(&asks) {
                    STANDING_LISTS.store(0, Relaxed);
                    return true;
                }
            }
        }
        if ready.is_none() && checking.is_some() {
            // What the oldest head not met stands for.
            let at = match heads.iter().find_map(|h| h.2.as_ref()) {
                Some(ask) => match W::stand(ask) {
                    S_CPU if self.lock().items.iter().any(|e| e.what.meets(ask)) => S_LINE,
                    at => at,
                },
                None => S_OTHER,
            };
            STANDING_AT.store(at, Relaxed);
        }
        lane_lap(lap, L_OTHER);
        let (number, forced) = match ready {
            Some(head) => (head.0, false),
            None => {
                // Nothing is free to run. With a present in the line the
                // oldest goes on regardless: a wait is not kept across
                // frames (`super::present`). (Not while there is work whose
                // parts are not known: it may be what is waited for.)
                if folded {
                    return false;
                }
                let state = self.lock();
                if !super::forces() || !state.items.iter().any(|e| e.number < limit && e.what.shows()) {
                    return false;
                }
                (first, true)
            }
        };
        let mut entry = {
            let mut state = self.lock();
            let Some(at) = state.items.iter().position(|e| e.number == number) else {
                return false;
            };
            let Some(entry) = state.items.remove(at) else {
                return false;
            };
            state.running = Some(entry.queue);
            entry
        };
        let (shows, mut runs) = (entry.what.shows(), usize::from(entry.what.runs()));
        // The highest mark of what it is made of (renderer port #7).
        let mut mark = entry.mark;
        if entry.what.ask().is_some() && !entry.what.folded() && entry.what.raises() {
            // A wait that goes: what its queue has behind it was written
            // before it was met, which is now at the latest.
            let later = W::mark_later();
            self.lock().raise(entry.queue, later);
        }
        if entry.what.folded() {
            // Its parts take its place: behind everything before it, before
            // everything after it (they share its number; the first of them
            // is found first).
            let mut state = self.lock();
            state.running = None;
            let at = state.items.iter().position(|e| e.number > entry.number).unwrap_or(state.items.len());
            lane_lap(lap, L_OTHER);
            Self::unfold(&mut state, at, entry);
            drop(state);
            lane_lap(lap, L_UNFOLD);
            self.moved.notify_all();
            return true;
        }
        // What follows it in its queue, if that can go with it. (Nobody else
        // takes anything out, and what comes in goes to the end.)
        // (`VICTORY_JOIN_ACROSS`: then other queues' first entries; the end
        // of its own queue is counted once, when nothing more is taken.)
        let across = join_across();
        let arrive = join_arrive();
        if across || arrive.is_some() {
            JOIN_COUNT.set(JoinCount::Kept);
            JOIN_KEPT_END.set(None);
        }
        // The queues of other queues' entries taken along, and the reach of
        // the look at its own queue (`VICTORY_JOIN_ARRIVE_US` widens it to
        // what came in while it waited).
        let mut along: Vec<usize> = Vec::new();
        let mut reach = limit;
        let mut arrive_left = arrive;
        while runs > 0 && !forced {
            let next = {
                let mut state = self.lock();
                let at = state.items.iter().position(|e| e.queue == entry.queue && e.number < reach);
                if at.is_none() && join_why() {
                    join_none_why(&state, entry.queue, reach);
                }
                at.and_then(|at| Some((at, state.items.remove(at)?)))
            };
            let Some((at, next)) = next else {
                join_ended(J_NONE);
                if across && self.take_across(&mut entry, reach, &mut runs, &mut mark, &mut along) {
                    continue;
                }
                if let Some(left) = arrive_left.as_mut()
                    && let Some(to) = self.arrival(entry.queue, left)
                {
                    reach = to;
                    continue;
                }
                break;
            };
            // (Back where it was: parts of one submission share a number.)
            if next.what.folded() {
                let mut free = next.what.ask().is_none_or(|ask| W::met(&ask));
                // (`VICTORY_JOIN_SETTLE_US`: looked at again for a while.
                // Only what comes in is added, at the end: `at` holds.)
                if !free
                    && let Some(most) = join_settle()
                    && let Some(ask) = next.what.ask()
                {
                    let began = Instant::now();
                    while !free && began.elapsed() < most {
                        std::thread::yield_now();
                        free = W::met(&ask);
                    }
                    JOIN_SETTLES[0].fetch_add(1, Relaxed);
                    JOIN_SETTLES[1].fetch_add(u64::from(free), Relaxed);
                    JOIN_SETTLES[2].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
                }
                if !free {
                    join_ended(J_FOLDED);
                }
                let mut state = self.lock();
                if free {
                    lane_lap(lap, L_TAKE);
                    Self::unfold(&mut state, at, next);
                    drop(state);
                    lane_lap(lap, L_UNFOLD);
                    continue;
                }
                state.items.insert(at, next);
                drop(state);
                if across && self.take_across(&mut entry, reach, &mut runs, &mut mark, &mut along) {
                    continue;
                }
                break;
            }
            let Entry { number, queue, what, mark: theirs } = next;
            let waits = what.ask().is_some() && what.raises();
            match entry.what.take_along(what) {
                Ok(run) => {
                    runs += usize::from(run);
                    mark = mark.max(theirs);
                    if waits {
                        let later = W::mark_later();
                        self.lock().raise(queue, later);
                    }
                }
                Err(what) => {
                    self.lock().items.insert(at, Entry { number, queue, what, mark: theirs });
                    if across && self.take_across(&mut entry, reach, &mut runs, &mut mark, &mut along) {
                        continue;
                    }
                    break;
                }
            }
        }
        if across || arrive.is_some() {
            JOIN_COUNT.set(JoinCount::Now);
            if let Some(end) = JOIN_KEPT_END.take() {
                join_end_count(end);
            }
        }
        lane_lap(lap, L_TAKE);
        if runs > 0 {
            let floor = {
                let state = self.lock();
                along.iter().fold(state.floor(entry.queue), |f, &q| f.max(state.floor(q)))
            };
            entry.what.marked(mark.max(floor));
        }
        RUNNING.store(entry.number + 1, Relaxed);
        lane_lap(lap, L_OTHER);
        entry.what.go(forced);
        lane_lap(lap, L_GO);
        RUNNING.store(0, Relaxed);
        {
            let mut state = self.lock();
            state.running = None;
            state.along.clear();
            state.presents -= usize::from(shows);
            state.runs -= runs;
        }
        self.moved.notify_all();
        lane_lap(lap, L_OTHER);
        true
    }
}

type Recordings = std::sync::Arc<[std::sync::Arc<crate::list::thin::Recording>]>;

/// What the title's queues put in the line.
enum Job {
    /// The queue waits for the fence to reach the value.
    Wait(FenceRef, u64),
    /// A part of a submission waits for a memory value.
    Value(crate::list::ValueWait),
    /// A submission, or a part of one: the lists' host sides and the order
    /// they run in.
    Run(usize, Vec<crate::list::Detached>, Vec<usize>),
    /// A submission whose lists are being translated ([`crate::list::thin`]):
    /// the parts of it are known when they are.
    Lists(usize, Recordings),
    /// Parts taken along with a submission ([`crate::host::joins`]): where they
    /// begin in the order, and the signals given behind them.
    Joined(usize, Vec<crate::list::Detached>, Vec<usize>, Vec<usize>, Vec<(FenceRef, u64)>),
    /// A signal of the queue's (the queue).
    Signal(usize, FenceRef, u64),
    /// A frame is shown: the base texture (and optional overlay plane) and the states their lists leave them in.
    Present(
        Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
        Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
        super::Shown,
    ),
}

// SAFETY: D3D12 objects are free-threaded; a job is touched by whoever put it
// in the line and then, once it is taken out, by our thread alone (the flights
// it becomes are handed to other threads the same way).
unsafe impl Send for Job {}

enum Ask {
    Wait(FenceRef, u64),
    Value(crate::list::ValueWait),
    Lists(Recordings),
}

impl Work for Job {
    type Ask = Ask;

    fn ask(&self) -> Option<Ask> {
        match self {
            Job::Wait(fence, value) => Some(Ask::Wait(fence.clone(), *value)),
            Job::Value(wait) => Some(Ask::Value(*wait)),
            Job::Lists(_, lists) => Some(Ask::Lists(lists.clone())),
            _ => None,
        }
    }

    fn folded(&self) -> bool {
        matches!(self, Job::Lists(..))
    }

    fn numbered(&self, number: u64) {
        if let Job::Run(_, lists, _) = self {
            for list in lists {
                list.host().set_lined(number);
            }
        }
    }

    fn unfold(self) -> Vec<Self> {
        let Job::Lists(queue, recordings) = self else {
            return vec![self];
        };
        let lists: Vec<This> = recordings.iter().map(|r| r.back()).collect();
        // When the title submitted them, for the graphics heap's twin
        // (`VICTORY_HEAP_TWIN`). From codefloe.com/TrustNo1/Darner ea36ba9.
        if crate::heap_twin::active() {
            for (r, &l) in recordings.iter().zip(&lists) {
                if let Some(host) = crate::list::host_list(l) {
                    host.heap_twin_seq.store(r.heap_twin_seq.load(std::sync::atomic::Ordering::SeqCst), std::sync::atomic::Ordering::SeqCst);
                }
            }
        }
        let mut jobs = jobs_of(queue as This, &lists);
        // (`VICTORY_FLUSH_SUBMIT_SKIP`: a submission whose every list wrote
        // down nothing but syncs; counted either way.)
        if !recordings.is_empty() && recordings.iter().all(|r| r.only_syncs()) {
            FLUSH[F_SUBMITS].fetch_add(1, Relaxed);
            for job in &mut jobs {
                if let Job::Run(_, taken, _) = job {
                    taken.iter_mut().for_each(crate::list::Detached::set_syncs_only);
                }
            }
        }
        // It stood for one submission not begun.
        let runs = jobs.iter().filter(|j| j.runs()).count() as u64;
        QUEUED.fetch_add(runs, Relaxed);
        QUEUED.fetch_sub(1, Relaxed);
        STATS[RUNS].fetch_add(runs, Relaxed);
        jobs
    }

    fn settle(ask: &Ask) {
        if let Ask::Lists(recordings) = ask {
            recordings.iter().for_each(|r| r.wait());
        }
    }

    fn mark_now() -> u64 {
        if crate::port_journal::on() { crate::descriptor::round_after_now() } else { 0 }
    }

    fn mark_later() -> u64 {
        // (Asked for now: the round runs while the lane does what is before
        // the part behind the wait.)
        if crate::port_journal::on() { crate::descriptor::round_after_now() } else { 0 }
    }

    fn raises(&self) -> bool {
        // (Without the switch no mark is taken: the memory is not read.)
        if !crate::port_journal::on() {
            return true;
        }
        match self {
            Job::Value(wait) => wait.met(),
            _ => true,
        }
    }

    fn marked(&mut self, mark: u64) {
        crate::port_journal::set_mark(mark);
    }

    fn met(ask: &Ask) -> bool {
        match ask {
            Ask::Wait(fence, value) => {
                crate::fence::completed(fence.as_this()) >= *value
                    || (waits_ahead() && crate::host::late_signal_known(fence.as_this(), *value))
            }
            Ask::Value(wait) => super::value_met(wait),
            Ask::Lists(recordings) => recordings.iter().all(|r| r.done()),
        }
    }

    fn met_known(ask: &Ask) -> Option<bool> {
        match ask {
            // (As [`super::value_met`], without `crate::host::late_met`'s
            // settle.)
            Ask::Value(wait) => {
                if wait.met() {
                    Some(true)
                } else if !crate::host::late() {
                    Some(false)
                } else {
                    crate::host::late_met_known(wait)
                }
            }
            _ => Some(Self::met(ask)),
        }
    }

    fn translating(ask: &Ask) -> bool {
        matches!(ask, Ask::Lists(_))
    }

    fn helps() -> bool {
        crate::list::thin::line_helps() > 0
    }

    fn help(asks: &[&Ask]) -> bool {
        let recordings: Vec<&std::sync::Arc<crate::list::thin::Recording>> = asks
            .iter()
            .filter_map(|a| match a {
                Ask::Lists(r) => Some(r.iter()),
                _ => None,
            })
            .flatten()
            .collect();
        !recordings.is_empty() && crate::list::thin::help(&recordings)
    }

    fn stand(ask: &Ask) -> usize {
        match ask {
            Ask::Wait(fence, value) if crate::host::late_signal_known(fence.as_this(), *value) => S_FLIGHT,
            Ask::Wait(..) => S_CPU,
            Ask::Value(_) => S_VALUE,
            Ask::Lists(_) => S_LISTS,
        }
    }

    fn meets(&self, ask: &Ask) -> bool {
        let Ask::Wait(fence, value) = ask else {
            return false;
        };
        match self {
            Job::Signal(_, f, v) => f == fence && v >= value,
            Job::Joined(.., signals) => signals.iter().any(|(f, v)| f == fence && v >= value),
            _ => false,
        }
    }

    fn watches() -> bool {
        memval::on() > 0
    }

    fn looked(heads: &[(u64, Option<&Ask>)], ready: Option<u64>, end: u8, next: u64) {
        let translating = heads.iter().any(|h| h.1.is_some_and(Self::translating));
        let values: Vec<(u64, crate::list::ValueWait)> = heads
            .iter()
            .filter_map(|h| match h.1 {
                Some(Ask::Value(wait)) => Some((h.0, *wait)),
                _ => None,
            })
            .collect();
        let numbers: Vec<u64> = heads.iter().map(|h| h.0).collect();
        memval::looked(&numbers, &values, ready, end, next, translating, value_in_line);
    }

    fn poll_begin() -> bool {
        memval::poll_begin()
    }

    fn poll() -> bool {
        memval::poll()
    }

    fn shows(&self) -> bool {
        matches!(self, Job::Present(..))
    }

    fn runs(&self) -> bool {
        matches!(self, Job::Run(..) | Job::Joined(..) | Job::Lists(..))
    }

    fn take_along(&mut self, next: Job) -> Result<bool, Job> {
        let (most, most_lists) = crate::host::joins();
        if most < 2 {
            join_ended(J_PARTS);
            return Err(next);
        }
        // (`VICTORY_JOIN_KEPT`: a submission not taken anything along yet
        // has nothing kept of it.)
        if matches!(self, Job::Run(..)) {
            JOIN_WRITTEN.with_borrow_mut(|kept| *kept = None);
        }
        // Nothing but waits and signals that a submission may follow.
        let (count, lists, signals) = match self {
            Job::Run(_, lists, order) => (1, (&*lists, &*order), &[][..]),
            Job::Joined(_, lists, order, parts, signals) => (1 + parts.len(), (&*lists, &*order), &signals[..]),
            _ => {
                join_ended(J_OTHER);
                return Err(next);
            }
        };
        let hosts = || lists.1.iter().map(|&i| lists.0[i].host());
        match &next {
            Job::Value(wait) => {
                let mut met = wait.met()
                    || crate::host::late_met_known(wait) == Some(true)
                    || hosts().any(|list| crate::host::will_meet(list, wait));
                // (`VICTORY_JOIN_VALUE_SETTLE`: what only a settle tells,
                // when nothing of the submission writes it.)
                if !met
                    && join_value_settle()
                    && JOIN_COUNT.get() != JoinCount::Quiet
                    && crate::host::late()
                    && crate::host::late_met_known(wait).is_none()
                    && !value_written(wait, &hosts().collect::<Vec<_>>())
                {
                    met = crate::host::late_met(wait);
                    JOIN_VALUE_SETTLES[0].fetch_add(1, Relaxed);
                    JOIN_VALUE_SETTLES[1].fetch_add(u64::from(met), Relaxed);
                }
                memval::joined(met);
                if !met {
                    if join_why() && JOIN_COUNT.get() != JoinCount::Quiet {
                        JOIN_SUB.set(Some(value_why(wait, &hosts().collect::<Vec<_>>())));
                    }
                    join_ended(J_VALUE);
                    return Err(next);
                }
            }
            Job::Wait(fence, value) => {
                if crate::fence::completed(fence.as_this()) < *value
                    && !signals.iter().any(|(f, v)| f == fence && v >= value)
                {
                    // (`VICTORY_WAITS_AHEAD=1`: its signal is behind flights
                    // sent before this submission.)
                    if !(waits_ahead() && crate::host::late_signal_known(fence.as_this(), *value)) {
                        if join_why() {
                            // (As `Lane::step` names what a head stands at.)
                            let ask = Ask::Wait(fence.clone(), *value);
                            let in_line = LANE.lock().items.iter().any(|e| e.what.meets(&ask));
                            join_ended(if in_line { J_WAIT_LINE } else { J_WAIT });
                        }
                        return Err(next);
                    }
                    STATS[AHEAD].fetch_add(1, Relaxed);
                }
            }
            Job::Signal(..) => {}
            Job::Run(_, more, order) => {
                let runs: Vec<&crate::host::HostList> = order.iter().map(|&i| more[i].host()).collect();
                if count >= most || lists.1.len() + runs.len() > most_lists {
                    join_ended(if count >= most { J_PARTS } else { J_LISTS });
                    return Err(next);
                }
                if join_kept() {
                    if !crate::host::joinable_steps(&runs) {
                        join_steps_ended(&runs);
                        return Err(next);
                    }
                    // What the parts ahead write: kept from the last time,
                    // if it was of all of them (the order only grows).
                    let ahead = lists.1.len();
                    let free = JOIN_WRITTEN.with_borrow_mut(|kept| {
                        if kept.as_ref().is_none_or(|k| k.0 != ahead) {
                            let all: Vec<&crate::host::HostList> = hosts().collect();
                            *kept = Some((ahead, crate::host::join_written(&all)));
                            STATS_KEPT[1].fetch_add(1, Relaxed);
                        } else {
                            STATS_KEPT[0].fetch_add(1, Relaxed);
                        }
                        let written = &kept.as_ref().expect("kept above").1;
                        if !crate::host::joinable_against(written, &runs) {
                            join_hazard_ended(written, &runs);
                            return false;
                        }
                        // Taken along: its writes join the rest.
                        let k = kept.as_mut().expect("kept above");
                        crate::host::join_more(&mut k.1, crate::host::join_written(&runs));
                        k.0 = ahead + runs.len();
                        true
                    });
                    if !free {
                        return Err(next);
                    }
                } else if !crate::host::joinable(hosts(), &runs) {
                    if join_why() {
                        if !crate::host::joinable_steps(&runs) {
                            join_steps_ended(&runs);
                        } else {
                            let all: Vec<&crate::host::HostList> = hosts().collect();
                            join_hazard_ended(&crate::host::join_written(&all), &runs);
                        }
                    }
                    return Err(next);
                }
            }
            Job::Present(..) => {
                join_ended(J_PRESENT);
                return Err(next);
            }
            Job::Joined(..) | Job::Lists(..) => {
                join_ended(J_OTHER);
                return Err(next);
            }
        }
        // (A signal held in the line keeps its fence: no placeholder job
        // can stand in for this one while it is taken apart.)
        if let Job::Run(queue, lists, order) = self {
            *self = Job::Joined(*queue, std::mem::take(lists), std::mem::take(order), Vec::new(), Vec::new());
        }
        let Job::Joined(_, lists, order, parts, signals) = self else {
            return Err(next);
        };
        let run = matches!(next, Job::Run(..));
        match next {
            Job::Run(_, more, then) => {
                parts.push(order.len());
                order.extend(then.into_iter().map(|i| i + lists.len()));
                lists.extend(more);
                STATS[JOINED].fetch_add(1, Relaxed);
            }
            Job::Signal(_, fence, value) => signals.push((fence, value)),
            _ => {}
        }
        Ok(run)
    }

    fn go(self, forced: bool) {
        let began = Instant::now();
        // (`VICTORY_CPU_CLOCK`: the entry's work on a processor.)
        let _cpu = crate::cpuclock::Piece::begin(crate::cpuclock::LINE);
        if join_kept() {
            JOIN_WRITTEN.with_borrow_mut(|kept| *kept = None);
        }
        let _doing = crate::timeline::span(match self {
            Job::Run(..) => "the line: a submission",
            Job::Joined(..) => "the line: submissions joined",
            Job::Present(..) => "the line: a present",
            Job::Signal(..) => "the line: a signal",
            _ => "the line: a wait that is met",
        });
        if forced {
            STATS[FORCED].fetch_add(1, Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Forced, 1);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a queue still stood at a wait at a present: it was not met"));
        }
        match self {
            Job::Wait(fence, value) => {
                // Gone before its fence was reached (`VICTORY_WAITS_AHEAD=1`).
                if !forced && crate::fence::completed(fence.as_this()) < value {
                    STATS[AHEAD].fetch_add(1, Relaxed);
                }
            }
            // (A folded one is unfolded, never done.)
            Job::Value(..) | Job::Lists(..) => {}
            Job::Run(queue, lists, order) => {
                let _ = queue;
                #[cfg(feature = "diagnostics")]
                crate::capture::op(queue, || format!("RUN submission of {} lists (its thread's)", order.len()));
                // (`VICTORY_FLUSH_SUBMIT_SKIP`: owed until the next one.)
                if let Some((lists, order, parts)) = flush_skip(queue, lists, order, Vec::new()) {
                    match crate::host::host() {
                        Some(host) => host.execute_parts(lists, order, &parts),
                        None => drop(lists),
                    }
                }
                QUEUED.fetch_sub(1, Relaxed);
            }
            Job::Joined(queue, lists, order, parts, signals) => {
                let _ = queue;
                #[cfg(feature = "diagnostics")]
                crate::capture::op(queue, || {
                    format!("RUN {} parts of submissions in one, {} lists (its thread's)", 1 + parts.len(), order.len())
                });
                let count = 1 + parts.len() as u64;
                // (A signal goes behind it: nothing is owed past it.)
                let run = if signals.is_empty() {
                    flush_skip(queue, lists, order, parts)
                } else {
                    if only_flushes(&lists, &order) {
                        FLUSH[F_ALONE].fetch_add(1, Relaxed);
                    }
                    Some(owed_ahead(lists, order, parts))
                };
                if let Some((lists, order, parts)) = run {
                    match crate::host::host() {
                        Some(host) => host.execute_parts(lists, order, &parts),
                        None => drop(lists),
                    }
                }
                // (A part that had no list is one all the same.)
                QUEUED.fetch_sub(count, Relaxed);
                for (fence, value) in signals {
                    if !crate::host::late_signal(fence.as_this(), value) {
                        crate::fence::set(fence.as_this(), value);
                    }
                }
            }
            Job::Signal(queue, fence, value) => {
                // (`VICTORY_FLUSH_SUBMIT_SKIP`: what its queue owes goes first.)
                pay_owed(Some(queue));
                if !crate::host::late_signal(fence.as_this(), value) {
                    crate::fence::set(fence.as_this(), value);
                }
            }
            Job::Present(texture, overlay, shown) => {
                // (`VICTORY_FLUSH_SUBMIT_SKIP`: nothing owed crosses a present.)
                pay_owed(None);
                if let Some((texture, state)) = texture {
                    // (Where its lists were not translated when the title
                    // presented: the state they left it in.)
                    let state = if state == u32::MAX { texture.state.load(Relaxed) } else { state };
                    let over = overlay.as_ref().map(|(ov, ov_state)| {
                        let st = if *ov_state == u32::MAX { ov.state.load(Relaxed) } else { *ov_state };
                        (&ov.texture, st)
                    });
                    super::show_planes(&texture.texture, state, over, shown);
                }
                QUEUED.fetch_sub(1, Relaxed);
            }
        }
        // (The mark was this submission's alone.)
        crate::port_journal::set_mark(0);
        STATS[BUSY].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    }
}

static LANE: Lane<Job> = Lane::new();

mod memval;

/// Submissions of lists that only flush caches go without a host submission
/// of their own (`VICTORY_FLUSH_SUBMIT_SKIP=1`; off by default: as before).
///
/// From xcl-dev/xcl fb0f23b2 with d6175c83, deac669d, 36d8b366 and 75b71bfd
/// (`XCL_FLUSH_SUBMIT_SKIP`), after ReTerryDavis/ReVIctory 59143e23
/// (`submit_merge.rs`, there 27.8 -> 29.0 fps median, the submitting thread
/// 32-33 -> 29-30 ms a frame; not measured here).
///
/// What the title does: about a tenth of its 50-60 submissions a frame hold
/// one list alone, recorded once at start (a sync that waits, a cache
/// operation), submitted again each frame. Here each such submission that
/// is not taken along by the one before it (`VICTORY_JOIN_PARTS`: a wait not
/// met behind it, a present, the parts' limit) is a host submission of its
/// own, with every fixed cost the line's thread pays for one (the write watch
/// asked, the frame limit, the card's steps, the heaps' records, the sweep,
/// a flight to settle and land), for lists that run empty or with one UAV
/// barrier (`crate::list`'s sync leaves its wait out where nothing wrote).
///
/// With the switch, a line entry whose every list wrote down nothing but its
/// reset, syncs and its close (`crate::list::thin`'s `Recording::only_syncs`,
/// as xcl's per-list byte cleared by every slot outside an allowlist) is not
/// given to the host: its lists are owed, and go first in the next
/// submission the line gives to the host, as a part of their own (so in the
/// same order on the card as before), or by a submission of their own before
/// the next signal of their queue and before any present.
///
/// Why it is exact: such lists read and write no memory, name no upload
/// memory, no descriptor and no resource (a recorded upload, query, barrier,
/// state, copy or work of ours clears the flag), so leaving out the
/// preparation of a submission of them alone leaves nothing out: the next
/// one prepares (asks, refreshes, records the heaps) for everything before
/// its lists run, theirs included, as xcl's next refresh does. Nothing
/// observes them meanwhile: a signal of their queue, which another queue or
/// the title may wait for, goes behind them (xcl's Signal, SignalX), and a
/// present too (PresentX). `CopyPageMappingsBatchX` maps pages at the title's
/// call already, before the line prepares what was submitted earlier, and
/// nothing owed reads a page. Only recordings written down by threads of
/// ours (`VICTORY_THIN=1`, as the launcher has it) are told apart; without it
/// nothing is left out.
fn flush_submit_skip() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_FLUSH_SUBMIT_SKIP"))
}

/// A line entry's lists, the order they run in, and where its parts begin.
type Owing = (Vec<crate::list::Detached>, Vec<usize>, Vec<usize>);

/// [`flush_submit_skip`]: an entry left out, and its queue.
struct Owed {
    queue: usize,
    run: Owing,
}

// SAFETY: as a [`Job`]'s: only the line's thread touches them once owed.
unsafe impl Send for Owed {}

/// [`flush_submit_skip`]'s entries left out, in the line's order.
static OWED: Mutex<Vec<Owed>> = Mutex::new(Vec::new());

/// [`flush_submit_skip`], since the last frame-rate line: the title's
/// submissions whose every list only synced; the line's entries given to the
/// host that were only of such lists (with the switch or without); those left
/// out; those owed that went in front of the next submission, those owed
/// paid at a signal or a present, and the submissions those took.
static FLUSH: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
const F_SUBMITS: usize = 0;
const F_ALONE: usize = 1;
const F_SKIPPED: usize = 2;
const F_ALONG: usize = 3;
const F_PAID: usize = 4;
const F_PAYS: usize = 5;

/// Whether every list `order` runs of `lists` only synced (and it runs one).
fn only_flushes(lists: &[crate::list::Detached], order: &[usize]) -> bool {
    !order.is_empty() && order.iter().all(|&i| lists[i].syncs_only())
}

/// An entry of queue `queue` about to be given to the host: `None` if it is
/// left out and owed ([`flush_submit_skip`]); else what to give, with
/// whatever is owed in front.
fn flush_skip(queue: usize, lists: Vec<crate::list::Detached>, order: Vec<usize>, parts: Vec<usize>) -> Option<Owing> {
    let alone = only_flushes(&lists, &order);
    if alone {
        FLUSH[F_ALONE].fetch_add(1, Relaxed);
    }
    if !flush_submit_skip() {
        return Some((lists, order, parts));
    }
    if alone {
        FLUSH[F_SKIPPED].fetch_add(1, Relaxed);
        OWED.lock().unwrap_or_else(|e| e.into_inner()).push(Owed { queue, run: (lists, order, parts) });
        return None;
    }
    Some(owed_ahead(lists, order, parts))
}

/// What is owed ([`flush_submit_skip`]) in front of an entry given to the
/// host (each a part of its own, in the line's order).
fn owed_ahead(lists: Vec<crate::list::Detached>, order: Vec<usize>, parts: Vec<usize>) -> Owing {
    if !flush_submit_skip() {
        return (lists, order, parts);
    }
    let owed = std::mem::take(&mut *OWED.lock().unwrap_or_else(|e| e.into_inner()));
    if owed.is_empty() {
        return (lists, order, parts);
    }
    FLUSH[F_ALONG].fetch_add(owed.len() as u64, Relaxed);
    let mut run: Owing = (Vec::new(), Vec::new(), Vec::new());
    for o in owed {
        append_part(&mut run, o.run);
    }
    append_part(&mut run, (lists, order, parts));
    run
}

/// What is owed by `queue` (by every queue: `None`) given to the host now, in
/// a submission of its own ([`flush_submit_skip`]): before a signal of the
/// queue, before a present.
fn pay_owed(queue: Option<usize>) {
    if !flush_submit_skip() {
        return;
    }
    let paid: Vec<Owed> = {
        let mut owed = OWED.lock().unwrap_or_else(|e| e.into_inner());
        if owed.is_empty() {
            return;
        }
        let (paid, kept) = std::mem::take(&mut *owed).into_iter().partition(|o| queue.is_none_or(|q| o.queue == q));
        *owed = kept;
        paid
    };
    if paid.is_empty() {
        return;
    }
    FLUSH[F_PAID].fetch_add(paid.len() as u64, Relaxed);
    FLUSH[F_PAYS].fetch_add(1, Relaxed);
    let mut run: Owing = (Vec::new(), Vec::new(), Vec::new());
    for o in paid {
        append_part(&mut run, o.run);
    }
    let (lists, order, parts) = run;
    match crate::host::host() {
        Some(host) => host.execute_parts(lists, order, &parts),
        None => drop(lists),
    }
}

/// `more` (lists, the order they run in, where its parts begin) put behind
/// `run`, beginning a part of its own if `run` runs anything.
fn append_part<T>(run: &mut (Vec<T>, Vec<usize>, Vec<usize>), more: (Vec<T>, Vec<usize>, Vec<usize>)) {
    let (lists, order, parts) = more;
    let (base_lists, base_order) = (run.0.len(), run.1.len());
    if base_order > 0 && !order.is_empty() {
        run.2.push(base_order);
    }
    run.2.extend(parts.into_iter().map(|p| p + base_order));
    run.1.extend(order.into_iter().map(|i| i + base_lists));
    run.0.extend(lists);
}

/// [`flush_submit_skip`]'s part of the frame-rate line.
fn flush_line(frames: f64, runs: f64) {
    let f: Vec<f64> = FLUSH.iter().map(|s| s.swap(0, Relaxed) as f64 / frames).collect();
    tracing::info!(
        "submissions that only flush caches, per frame (VICTORY_FLUSH_SUBMIT_SKIP={}): {:.1} of the title's {:.1} recorded \
         nothing but syncs; {:.1} entries given to the host were of such lists alone, {:.1} left out (their preparing \
         skipped); what they owed went in front of the next submission {:.1} times, at a signal or a present {:.1} times \
         in {:.1} submissions of its own",
        u8::from(flush_submit_skip()),
        f[F_SUBMITS],
        runs,
        f[F_ALONE],
        f[F_SKIPPED],
        f[F_ALONG],
        f[F_PAID],
        f[F_PAYS],
    );
}

/// Whether a part of `lists` (in a submission being taken along) writes
/// where `wait` looks, whatever it writes there.
fn value_written(wait: &crate::list::ValueWait, lists: &[&crate::host::HostList]) -> bool {
    let (address, bytes) = wait.place();
    crate::host::join_written(lists).iter().any(|&(from, to)| from < address + bytes && address < to)
}

/// Whether a submission in the line (not one being translated) writes `wait`'s
/// value at the bottom of the pipe so that it meets it
/// (`VICTORY_VALUE_WAITS`). Takes the line's lock: not while it is held.
fn value_in_line(wait: &crate::list::ValueWait) -> bool {
    LANE.lock().items.iter().any(|e| match &e.what {
        Job::Run(_, l, o) | Job::Joined(_, l, o, ..) => o.iter().any(|&i| crate::host::will_meet(l[i].host(), wait)),
        _ => false,
    })
}

/// [`join_why`]: what writes the value of `wait`, not met for a submission
/// made of `lists` (a `JS_VALUE_` place).
fn value_why(wait: &crate::list::ValueWait, lists: &[&crate::host::HostList]) -> usize {
    if value_written(wait, lists) {
        return JS_VALUE_BATCH;
    }
    if crate::host::late() && crate::host::late_met_known(wait).is_none() {
        return JS_VALUE_AIR;
    }
    let state = LANE.lock();
    let mut translating = false;
    for e in &state.items {
        match &e.what {
            Job::Run(_, l, o) | Job::Joined(_, l, o, ..) => {
                if o.iter().any(|&i| crate::host::will_meet(l[i].host(), wait)) {
                    return JS_VALUE_LINE;
                }
            }
            Job::Lists(..) => translating = true,
            _ => {}
        }
    }
    if translating { JS_VALUE_LISTS } else { JS_VALUE_CPU }
}

/// Whether what the parts of a submission taken along so far write is kept
/// as more are taken along (`VICTORY_JOIN_KEPT=1`; off by default: gathered
/// anew from all of them at each part, as before).
///
/// Why. With `VICTORY_JOIN_PARTS=8` each part looked at to be taken along had
/// [`crate::host::joinable`] go over every step of every part ahead of it
/// (each shader write declared, through a table) to gather what they write:
/// eight parts went over the first one's steps seven times, on the line's
/// thread (`VICTORY_LANE_CLOCK`'s "taking along what follows").
///
/// Why it is exact. What several lists write, as `joinable` gathers it, is
/// the join of the ranges each writes ([`crate::host::join_written`]); the
/// lists of a part taken along are never changed again, and a part is only
/// added to what is kept once it is taken along. What is kept is let go when
/// the submission goes, and when a new one begins to take parts along; it is
/// used only while it holds as many lists as the submission has (else it is
/// gathered anew).
fn join_kept() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_JOIN_KEPT"))
}

thread_local! {
    /// [`join_kept`]: the number of lists in the order of the submission
    /// taking parts along, and what they write.
    static JOIN_WRITTEN: std::cell::RefCell<Option<(usize, Vec<(usize, usize)>)>> = const { std::cell::RefCell::new(None) };
}

/// [`join_kept`], since the last frame-rate line: parts looked at with what
/// is ahead kept, and gathered anew.
static STATS_KEPT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The number of the entry being done, plus one (0: none). Only the line's
/// thread sets it, around each entry it does.
static RUNNING: AtomicU64 = AtomicU64::new(0);

/// The number of the entry the line's thread is doing (`crate::host::pipe`).
pub(super) fn running() -> Option<u64> {
    RUNNING.load(Relaxed).checked_sub(1)
}

impl Lane<Job> {
    /// [`peek`], on this line.
    fn peek(&self, most: usize, f: &mut dyn FnMut(u64, &[&crate::host::HostList])) {
        let mut state = self.lock();
        let mut seen = 0;
        let mut at = 0;
        while at < state.items.len() && seen < most {
            match &state.items[at].what {
                Job::Run(_, lists, order) => {
                    let runs: Vec<&crate::host::HostList> = order.iter().map(|&i| lists[i].host()).collect();
                    if !runs.is_empty() {
                        f(state.items[at].number, &runs);
                    }
                    seen += 1;
                }
                // Translated: its parts take its place, as when it is the
                // first of its queue (`Lane::step`); not yet: what follows
                // is not known.
                Job::Lists(..) => {
                    if !state.items[at].what.ask().is_none_or(|ask| Job::met(&ask)) {
                        break;
                    }
                    let Some(entry) = state.items.remove(at) else {
                        break;
                    };
                    Self::unfold(&mut state, at, entry);
                    continue;
                }
                _ => {}
            }
            at += 1;
        }
    }
}

impl Lane<Job> {
    /// [`peek_still`], on this line.
    fn peek_still(&self, most: usize, f: &mut dyn FnMut(u64, &[&crate::host::HostList])) {
        let state = self.lock();
        let mut seen = 0;
        for entry in &state.items {
            if seen >= most {
                break;
            }
            match &entry.what {
                Job::Run(_, lists, order) => {
                    let runs: Vec<&crate::host::HostList> = order.iter().map(|&i| lists[i].host()).collect();
                    if !runs.is_empty() {
                        f(entry.number, &runs);
                    }
                    seen += 1;
                }
                // Translated to its end: its lists of ours, read where the
                // translation left them (taken out of them only when it is
                // unfolded, which is done with the line held); not
                // unfolded here, that is the line's thread's to do. Not yet
                // translated: what follows it is not looked at.
                Job::Lists(_, recordings) => {
                    if !recordings.iter().all(|r| r.done()) {
                        break;
                    }
                    let runs: Vec<&crate::host::HostList> = recordings.iter().filter_map(|r| crate::list::host_list(r.back())).collect();
                    if !runs.is_empty() {
                        f(entry.number, &runs);
                    }
                    seen += 1;
                }
                _ => {}
            }
        }
    }
}

impl Lane<Job> {
    /// [`peek_cover`], on this line.
    fn peek_cover(&self, most: usize, f: &mut dyn FnMut(u64, &[&crate::host::HostList])) -> Cover {
        let state = self.lock();
        let mut cover = Cover { horizon: state.next, parts: 0, translating: false };
        for entry in &state.items {
            if cover.parts >= most {
                break;
            }
            match &entry.what {
                Job::Run(_, lists, order) => {
                    let runs: Vec<&crate::host::HostList> = order.iter().map(|&i| lists[i].host()).collect();
                    if !runs.is_empty() {
                        f(entry.number, &runs);
                        cover.parts += 1;
                    }
                }
                Job::Lists(_, recordings) => {
                    if !recordings.iter().all(|r| r.done()) {
                        cover.translating = true;
                        break;
                    }
                    let runs: Vec<&crate::host::HostList> = recordings.iter().filter_map(|r| crate::list::host_list(r.back())).collect();
                    if !runs.is_empty() {
                        f(entry.number, &runs);
                        cover.parts += 1;
                    }
                }
                _ => {}
            }
        }
        cover
    }
}

/// What [`peek_cover`] looked at: the number the next entry put in the line
/// will get (every list it was given was put in the line before), the
/// submissions (parts) it gave, and whether it stopped at one whose lists
/// are being translated.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Cover {
    pub(crate) horizon: u64,
    pub(crate) parts: usize,
    pub(crate) translating: bool,
}

/// The number the next entry put in the line will get (`crate::host::pipe`).
pub(super) fn next_number() -> u64 {
    LANE.lock().next
}

/// [`peek_still`] for `crate::host::pipe`'s `VICTORY_LEAD_COVER`: the
/// submissions in the line (at most `most`, translated ones in their lists
/// of ours, not unfolded; one being translated ends the look), with it held,
/// from any thread; and, read under the same hold, the number the next
/// entry will get.
pub(super) fn peek_cover(most: usize, f: &mut dyn FnMut(u64, &[&crate::host::HostList])) -> Cover {
    LANE.peek_cover(most, f)
}

/// [`peek`] that changes nothing in the line (a submission whose lists are
/// still being translated ends the look; one translated is looked at in
/// its lists of ours, not unfolded): for a
/// thread other than the line's (`crate::host::pipe`'s guarding ahead). The
/// line is held while `f` runs, so no entry `f` is given is taken out
/// meanwhile; entries the line's thread has taken out (the one it does,
/// parts it looks at to take along) are not in it.
pub(super) fn peek_still(most: usize, f: &mut dyn FnMut(u64, &[&crate::host::HostList])) {
    LANE.peek_still(most, f);
}

/// The next submissions in the line, with it held: `f` with each one's
/// number and its lists in their order, at most `most` of them; a
/// submission whose lists are being translated, and what follows it, are
/// not looked at. (The lists are the line's until its thread takes them: it
/// is the thread that asks, and takes nothing out meanwhile; others only add
/// to the end, with the line held.)
pub(super) fn peek(most: usize, f: &mut dyn FnMut(u64, &[&crate::host::HostList])) {
    LANE.peek(most, f);
}

/// Submissions and presents in the line that have not been given to the host
/// yet.
static QUEUED: AtomicU64 = AtomicU64::new(0);

/// Since the last frame-rate line: submissions put in the line, presents, the
/// times they found things in it (the sum of their numbers) and the most; what
/// threads of the title waited, in microseconds, for room in the line, at a
/// present, and for a drain, and the drains; what our thread worked; waits
/// not met at a present.
static STATS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
const RUNS: usize = 0;
const PRESENTS: usize = 1;
const DEPTH: usize = 2;
const DEEPEST: usize = 3;
const ROOM: usize = 4;
const AT_PRESENT: usize = 5;
const DRAINING: usize = 6;
const DRAINS: usize = 7;
const BUSY: usize = 8;
const FORCED: usize = 9;
/// Parts prepared together with the one before them.
const JOINED: usize = 10;
/// Fence waits gone, or taken along, before their fence was reached: its
/// signal was behind flights already sent ([`waits_ahead`]).
const AHEAD: usize = 11;

/// Why a submission of the line took nothing more along
/// (`VICTORY_JOIN_WHY=1`; off by default): each submission the line's thread
/// gives to the host ends for one of these, counted since the last frame-rate
/// line, so they sum to the host submissions (forced ones aside).
///
/// Why. With `VICTORY_JOIN_PARTS=8` the title's ~38 submissions a frame went
/// to the host as ~19, and every host submission pays the same fixed costs on
/// the line's thread (the write watch asked, guards, gathering walks, title
/// bytes under flights' writes, steps given to the card, the frame limit,
/// the card steps' plan, publishing): some 10 ms a frame that scale with
/// their number. Which test stops the joins decides what to do about them;
/// this says which, and for the hazards which kind of step met what the
/// parts ahead write ([`crate::host::join_refusal`]).
///
/// Off, nothing is counted nor looked at again.
fn join_why() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_JOIN_WHY"))
}

/// [`join_why`]'s places, and their names for the line.
const J_NONE: usize = 0;
const J_FOLDED: usize = 1;
const J_PARTS: usize = 2;
const J_LISTS: usize = 3;
const J_COPY: usize = 4;
const J_RUN: usize = 5;
const J_HAZARD: usize = 6;
const J_VALUE: usize = 7;
const J_WAIT_LINE: usize = 8;
const J_WAIT: usize = 9;
const J_PRESENT: usize = 10;
const J_OTHER: usize = 11;
const J_KINDS: usize = 12;
const J_NAMES: [&str; J_KINDS] = [
    "nothing of its queue in the line behind it yet",
    "its queue's next submission still being translated",
    "VICTORY_JOIN_PARTS parts reached",
    "VICTORY_JOIN_LISTS lists reached",
    "the next part copies title memory on the CPU",
    "the next part has a step of ours that may write title memory",
    "a step of the next part meets what the parts ahead write",
    "a memory value not met",
    "a fence wait another queue's entry further on in the line signals",
    "a fence wait not signalled yet (the title's CPU, or a submission not made)",
    "a present",
    "another entry (a submission already joined, lists)",
];

/// [`join_why`] since the last frame-rate line: submissions ended by each
/// `J_` place.
static JOIN_ENDS: [AtomicU64; J_KINDS] = [const { AtomicU64::new(0) }; J_KINDS];

/// [`join_why`]: the hazards (`J_HAZARD`) by the kind of step that met what
/// the parts ahead write, as [`crate::host::join_refusal`] names them.
static JOIN_HAZARDS: Mutex<Vec<(&'static str, u64)>> = Mutex::new(Vec::new());

/// How [`join_ended`] counts on the line's thread: at once; kept until the
/// submission is given, the last one standing (`VICTORY_JOIN_ACROSS`,
/// `VICTORY_JOIN_ARRIVE_US`: the end of its own queue may be passed); not at
/// all (another queue's entry looked at, `VICTORY_JOIN_ACROSS`).
#[derive(Clone, Copy, PartialEq)]
enum JoinCount {
    Now,
    Kept,
    Quiet,
}

/// An end of the joins as [`join_ended`] counts it: the `J_` place, the kind
/// of step for a hazard, and the `JS_` place that splits it further.
#[derive(Clone, Copy)]
struct JoinEnd {
    why: usize,
    hazard: Option<&'static str>,
    sub: Option<usize>,
}

thread_local! {
    static JOIN_COUNT: std::cell::Cell<JoinCount> = const { std::cell::Cell::new(JoinCount::Now) };
    static JOIN_KEPT_END: std::cell::Cell<Option<JoinEnd>> = const { std::cell::Cell::new(None) };
}

/// [`join_why`]'s further split of two of the ends (`JS_` places), since the
/// last frame-rate line. For "a memory value not met": a part already in
/// the submission writes it, not as a value known to meet it (a shader, a
/// value that does not); a flight in the air may write it so (it would have
/// to be settled to tell); a submission further on in the line, of another
/// queue, writes a value that meets it; nothing known writes it, with
/// submissions in the line still being translated; nothing known writes it
/// (the title's CPU). For "nothing of its queue in the line": nothing else
/// in the line; another queue's first entry is a submission; other entries
/// only (waits, signals, translations, presents).
const JS_VALUE_BATCH: usize = 0;
const JS_VALUE_AIR: usize = 1;
const JS_VALUE_LINE: usize = 2;
const JS_VALUE_LISTS: usize = 3;
const JS_VALUE_CPU: usize = 4;
const JS_NONE_EMPTY: usize = 5;
const JS_NONE_RUN: usize = 6;
const JS_NONE_OTHER: usize = 7;
const JS_KINDS: usize = 8;
const JS_NAMES: [&str; JS_KINDS] = [
    "value: written by a part in the submission, not as a value known to meet it",
    "value: a flight in the air may write it (not known without a settle)",
    "value: written by another queue's submission further on in the line",
    "value: nothing known writes it, submissions in the line being translated",
    "value: nothing known writes it (the title's CPU)",
    "none: nothing else in the line",
    "none: another queue's first entry is a submission",
    "none: other entries only",
];
static JOIN_SUBS: [AtomicU64; JS_KINDS] = [const { AtomicU64::new(0) }; JS_KINDS];

thread_local! {
    /// The `JS_` place of the next [`join_ended`] on this thread, if any.
    static JOIN_SUB: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Counts `end`.
fn join_end_count(end: JoinEnd) {
    JOIN_ENDS[end.why].fetch_add(1, Relaxed);
    if let Some(sub) = end.sub {
        JOIN_SUBS[sub].fetch_add(1, Relaxed);
    }
    if let Some(kind) = end.hazard {
        let mut all = JOIN_HAZARDS.lock().unwrap_or_else(|e| e.into_inner());
        match all.iter_mut().find(|k| k.0 == kind) {
            Some(k) => k.1 += 1,
            None => all.push((kind, 1)),
        }
    }
}

/// Counts, keeps or drops `end` as [`JOIN_COUNT`] says.
fn join_end(end: JoinEnd) {
    match JOIN_COUNT.get() {
        JoinCount::Now => join_end_count(end),
        JoinCount::Kept => JOIN_KEPT_END.set(Some(end)),
        JoinCount::Quiet => {}
    }
}

/// A submission took nothing more along, for `why` (a `J_` place).
fn join_ended(why: usize) {
    let sub = JOIN_SUB.take();
    if join_why() {
        join_end(JoinEnd { why, hazard: None, sub });
    }
}

/// [`join_why`]: with nothing of `queue` before `reach` in the line, what
/// else is in it (a `JS_` place, for the [`join_ended`] that follows).
fn join_none_why<W: Work>(state: &State<W>, queue: usize, reach: u64) {
    let mut seen: Vec<usize> = Vec::new();
    let mut sub = JS_NONE_EMPTY;
    for e in state.items.iter().take_while(|e| e.number < reach) {
        if e.queue == queue || seen.contains(&e.queue) {
            continue;
        }
        seen.push(e.queue);
        if e.what.runs() && !e.what.folded() {
            sub = JS_NONE_RUN;
            break;
        }
        sub = JS_NONE_OTHER;
    }
    JOIN_SUB.set(Some(sub));
}

/// [`join_why`]: the next part `runs` failed `crate::host::joinable_steps`.
fn join_steps_ended(runs: &[&crate::host::HostList]) {
    if join_why() {
        join_ended(if crate::host::join_has_run(runs) { J_RUN } else { J_COPY });
    }
}

/// [`join_why`]: the next part `runs` met `written`, what the parts ahead
/// write; counted with the kind of its step that did.
fn join_hazard_ended(written: &[(usize, usize)], runs: &[&crate::host::HostList]) {
    if !join_why() || JOIN_COUNT.get() == JoinCount::Quiet {
        return;
    }
    let kind = crate::host::join_refusal(written, runs);
    join_end(JoinEnd { why: J_HAZARD, hazard: Some(kind), sub: None });
}

/// Whether the line's thread takes other queues' first entries along with a
/// submission when its own queue has nothing more it can take
/// (`VICTORY_JOIN_ACROSS=1`; off by default: one queue's entries only, as
/// before).
///
/// Why. With `VICTORY_JOIN_WHY` (t52) the title's ~38 submissions a frame went
/// to the host as 18, each with the fixed costs of a host submission (~0.5 ms
/// of the line's thread); 4 a frame ended because nothing of the queue was
/// in the line yet, and 6 at a memory value not met, which the title's
/// queues meet for each other: a value another queue's submission writes
/// at its bottom of pipe. The line's thread would give the host that
/// submission next on its own anyway (it is the oldest first entry free to
/// go), then the waiting part behind it.
///
/// Why it is exact. The line already runs the title's queues one after the
/// other, in any order that keeps each queue's order and has each entry's
/// wait met before it goes (the module's text). Only a queue's first entry
/// in the line is taken, before any present and not one being translated,
/// by the same [`Work::take_along`] tests as the submission's own queue's
/// (a wait met in memory, by a flight in the air, or by a part already in
/// the submission, which runs before it on the card; a signal given in the
/// submission; parts whose CPU work reads nothing the parts ahead write).
/// What its queue is given meanwhile stays behind it ([`Lane::push_behind`]
/// sees it as being done), its signals go when the submission's do, and the
/// marks of renderer port #7 take its queue's floor too.
fn join_across() -> bool {
    #[cfg(test)]
    if let Some(on) = tests::ACROSS_HERE.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_JOIN_ACROSS");
        if on {
            tracing::info!("other queues' first entries are taken along with a submission (VICTORY_JOIN_ACROSS)");
        }
        on
    }) && crate::host::joins().0 >= 2
}

/// [`join_across`] since the last frame-rate line: submissions taken along,
/// waits and signals taken along, first entries looked at and left.
static JOIN_ACROSS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// How long the line's thread waits for its queue's next submission when
/// nothing of the queue is in the line, before it gives the submission it
/// is taking parts along to the host (`VICTORY_JOIN_ARRIVE_US=<us>`, at most
/// that in all for one submission; off by default, 0: not at all).
///
/// Why. 4 of the 18 host submissions a frame (t52) ended because the title
/// had not given the queue's next submission yet. Only when the line holds
/// nothing else (but translations) and no present: then the line's thread
/// would stand idle after this submission anyway, and the wait only puts
/// the submission later on the card. Measure: the card waits too.
///
/// Why it is exact. Nothing but time: what comes in is taken along, or not,
/// by the same tests as any other (each queue's order kept); anything else
/// that comes in ends the wait.
fn join_arrive() -> Option<Duration> {
    static US: OnceLock<u64> = OnceLock::new();
    let us = *US.get_or_init(|| {
        let us = std::env::var("VICTORY_JOIN_ARRIVE_US").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0).min(5_000);
        if us > 0 {
            tracing::info!("the queue's next submission is waited for up to {us} us to be taken along (VICTORY_JOIN_ARRIVE_US)");
        }
        us
    });
    (us > 0 && crate::host::joins().0 >= 2).then(|| Duration::from_micros(us))
}

/// [`join_arrive`] since the last frame-rate line: waits, those the queue's
/// next entry ended, microseconds spent.
static JOIN_ARRIVALS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Whether a memory value a flight in the air may write in a way not known
/// here has the flights settled, and memory asked, while parts are being
/// taken along, when no part of the submission writes it
/// (`VICTORY_JOIN_VALUE_SETTLE=1`; off by default: the join ends there).
///
/// Why. Such a wait ended the joins; the submission went to the host, then
/// the wait, the line's first entry, settled the flights all the same
/// (`crate::host::late_met`), the submission just given included. Settled
/// before, the wait is for the flights older than the submission only, and
/// the part behind the wait goes with it.
///
/// Why it is exact. As `crate::host::late_met`: the flights landed, memory
/// holds what they wrote; nothing of the submission (which runs first on
/// the card) writes the value, so memory then is what the waiting part
/// would see on the card.
fn join_value_settle() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_JOIN_VALUE_SETTLE"))
}

/// [`join_value_settle`] since the last frame-rate line: settles, those whose
/// value was then met.
static JOIN_VALUE_SETTLES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// How long the line's thread looks again at its queue's next submission
/// that is still being translated before it gives the submission it is
/// taking parts along to the host without it (`VICTORY_JOIN_SETTLE_US=<us>`;
/// off by default, 0: not at all, as before).
///
/// Why. With `VICTORY_THIN=1` a submission's lists are translated on other
/// threads; the line holds an entry that stands for it until they are done.
/// A submission taking parts along stopped at such an entry at once, and the
/// rest of its queue's submissions went to the host on their own, each with
/// the fixed costs of a host submission (~0.5 ms of the line's thread). A
/// translation about to end is worth a short look.
///
/// Why it is exact. Nothing but time: the entry is looked at again (whether
/// its lists are done, as the line always asks) until it is or the time is
/// up, then taken along, or not, by the same tests as any other. Entries
/// come into the line only at its end, and nobody else takes any out, so it
/// goes back where it was if it is not taken.
fn join_settle() -> Option<std::time::Duration> {
    static US: OnceLock<u64> = OnceLock::new();
    let us = *US.get_or_init(|| {
        let us = std::env::var("VICTORY_JOIN_SETTLE_US").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0).min(20_000);
        if us > 0 {
            tracing::info!("submissions being translated are waited for up to {us} us to be taken along (VICTORY_JOIN_SETTLE_US)");
        }
        us
    });
    (us > 0 && crate::host::joins().0 >= 2).then(|| std::time::Duration::from_micros(us))
}

/// [`join_settle`] since the last frame-rate line: looks made, translations
/// that ended in time, microseconds spent.
static JOIN_SETTLES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// [`title_clock`]'s split of the line's thread standing at waits not met,
/// since the last frame-rate line: microseconds by what it stood at (the `S_`
/// places), then the looks by the same, then the looks that ended at the
/// millisecond rather than at a wake, then microseconds spent finding out
/// whether the heads are met ([`Lane::step`]).
static STOOD: [AtomicU64; 2 * STANDS + 2] = [const { AtomicU64::new(0) }; 2 * STANDS + 2];

/// Whether the line's thread clocks its own work outside the entries it does
/// (`VICTORY_LANE_CLOCK=1`; off by default: nothing is measured).
///
/// Why. In steady walking the line's thread worked 33-36 ms of 35-40 ms
/// frames, and about 2 ms of it was in neither the entries' work ("that
/// thread worked", [`Work::go`]) nor its standing ([`title_clock`]):
/// [`Lane::step`]'s finding of each queue's first entry, the checks of what
/// they stand at (which can wait for the card: a memory value not known to
/// be met settles the flights, `crate::host::late_met`), the unfolding of
/// translated submissions into their parts (`crate::list::detach`), the
/// taking along of what follows a submission (`crate::host::joinable` over
/// all the parts taken so far), and the line's locks. This line splits it,
/// in ms per frame, with the looks and steps made.
fn lane_clock() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_LANE_CLOCK"))
}

/// Whether [`Lane::step`] first looks at what it can tell without a wait for
/// the card, and checks heads that only such a wait can tell (a memory value
/// a flight in the air may write in a way not known here, which settles the
/// flights: `crate::host::late_met`) only when no head is free otherwise
/// (`VICTORY_LANE_LEAN=1`; off by default: the heads are checked oldest
/// first, each fully, as before).
///
/// Why. Each check of such a head settles everything in the air, 30-45 ms
/// of the card's and the landings' work, on the line's thread, while another
/// queue's first entry may be free to go: it is prepared first now, and the
/// wait comes, if it still has to, once nothing else can go.
///
/// Why it is exact. The line keeps each queue's order and nothing more; what
/// queues ask of each other they ask by fences and memory values, which are
/// what the heads stand at. A head that is free goes whether an older head of
/// another queue would have been met after a wait or not: it was free before
/// that wait as after. The older head is checked, fully, as soon as no head
/// is free without a wait (the step after), and a present still goes behind
/// everything before it.
fn lane_lean() -> bool {
    #[cfg(test)]
    if let Some(on) = tests::LEAN_HERE.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_LANE_LEAN"))
}

/// [`lane_clock`]'s sums since the last frame-rate line: ns by part of
/// [`Lane::step`], then counts.
static LANE_T: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
/// Finding each queue's first entry (with the line's lock).
const L_HEADS: usize = 0;
/// Checking heads without a wait ([`lane_lean`]).
const L_MET_KNOWN: usize = 1;
/// Checking heads fully (all of them without [`lane_lean`]).
const L_MET_WAITED: usize = 2;
/// Unfolding translated submissions into their parts.
const L_UNFOLD: usize = 3;
/// Taking along what follows a submission.
const L_TAKE: usize = 4;
/// The entries' own work ([`Work::go`]).
const L_GO: usize = 5;
/// The rest: locks, the line's counts, what it stands at.
const L_OTHER: usize = 6;
/// All of [`Lane::step`].
const L_TOTAL: usize = 7;
/// Steps, and those that found nothing to do.
const L_STEPS: usize = 8;
const L_EMPTY: usize = 9;
/// All of [`Lane::look`], and the looks.
const L_LOOK: usize = 10;
const L_LOOKS: usize = 11;
/// Checks of a head that took over 0.5 ms (a wait for the card inside), and
/// their ns.
const L_SLOW_METS: usize = 12;
const L_SLOW_MET_NS: usize = 13;
/// Looks of [`lane_lean`] that found no head free without a wait and some
/// that only a wait could tell.
const L_UNSURE_LOOKS: usize = 14;

/// Adds the time since `lap` to part `part` of [`LANE_T`], and begins the
/// next part ([`lane_clock`]; nothing when `lap` is `None`).
fn lane_lap(lap: &mut Option<Instant>, part: usize) {
    if let Some(at) = lap {
        let now = Instant::now();
        LANE_T[part].fetch_add(now.duration_since(*at).as_nanos() as u64, Relaxed);
        *at = now;
    }
}

/// Whether a queue's wait for a fence goes, with what is behind it, as soon
/// as the fence's signal is behind flights already sent to the card, rather
/// than once those flights have run and landed (`VICTORY_WAITS_AHEAD=1`; off
/// by default: it waits for the fence's value, as before).
///
/// Why. A queue's wait for a fence another queue signals stood in the line
/// until the signal's flight had run on the card and landed: our thread could
/// not prepare what is behind the wait meanwhile, and the card then idled
/// while we did (the line's thread "stood at waits not met"; the split by
/// what it stood at is `VICTORY_TITLE_CLOCK`'s, which this is measured by:
/// its "a fence signalled behind flights in the air" is what this takes away).
///
/// Why it is exact. Every queue of the title runs on the host's one direct
/// queue, in the order flights are sent (the thread that sends them takes
/// them first in, first out): what is behind the wait reaches the card after
/// the work the signal comes behind, which is all a wait on the card asks
/// for, as a wait for a memory value met by a flight's bottom-of-pipe write
/// already goes (`crate::host::late_met_known`). Preparing it while those
/// flights are in the air is what every submission does behind the flights
/// before it: what it reads of title memory that they write waits for them
/// or is taken from them on the card (`crate::host`'s `late_blocked`, card
/// steps), whatever the wait. The title is told the fence's value when the
/// flights land, as before, so it cannot write anything after seeing the
/// fence that the early preparing would miss: what it writes after the fence
/// it sees is behind a wait of its own (a signal from its CPU, a memory value
/// it writes), which still holds the queue. A fence nothing has signalled
/// yet, or one only the title's CPU signals, holds the queue as before.
fn waits_ahead() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAITS_AHEAD").is_some_and(|v| v == "1"))
}

/// Flights landed: what a queue stands at may be met now
/// ([`waits_ahead`]: told by the thread that lands them, not after the
/// helper thread has reset their lists). Never blocks: a line held by
/// another thread is looked at by it, or at the next wake.
pub(super) fn landed() {
    if waits_ahead() && on() {
        LANE.poke();
    }
}

/// How many submissions may be in the line when a submit call returns
/// (`VICTORY_SUBMIT_DEPTH`; 64: about two frames of the title's).
fn runs_most() -> usize {
    // 32 with `crate::host::allocator_cap` (From voidopcode/vilocity 4ea5b295a,
    // from Coldtrain/VIctory-RDNA2-Relay2 7ccc94f); the switch still wins.
    let default = if crate::host::allocator_cap().is_some() { 32 } else { 64 };
    static MOST: OnceLock<Option<usize>> = OnceLock::new();
    MOST.get_or_init(|| number("VICTORY_SUBMIT_DEPTH")).unwrap_or(default).max(1)
}

/// How many presents may be in the line when a present call returns
/// (`VICTORY_SUBMIT_FRAMES`; 1: the frame before is sent, this one may not be;
/// 0: both are).
fn frames_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| number("VICTORY_SUBMIT_FRAMES").unwrap_or(usize::from(crate::host::late_free_present())))
}

/// Whether the line's thread is kept where the present is not sent ahead
/// (`VICTORY_LINE_SETTLED=1`, with `VICTORY_LATE_WAIT=1` or `2`; unset or `0`:
/// not, as before).
///
/// Why: the line was only started with the present sent ahead (stage 3 of
/// `crate::host::late`). The launcher's `VICTORY_LATE_WAIT=2` (stretched
/// skinned meshes at stage 3) therefore turned off, without saying more than
/// one warning at the start, everything that hangs on the line: the line
/// itself, list calls written down and translated by threads of ours
/// (`VICTORY_THIN=1`), parts of submissions prepared together
/// (`VICTORY_JOIN_PARTS`) and the rounds of the heaps' records asked for at the
/// title's submit (renderer port 7). In the logs: 17 preparings a frame with
/// their rounds asked early before (runs up6, m2), 29-30 with "no mark" since
/// (runs k1 to qh4), and every list call translated inside the title's call.
///
/// With the switch the line runs at stages 1 and 2 as well. Its present is
/// then the synchronous one (`Host::execute`: the flights are settled, the
/// copy to the back buffer is waited for), done by the line's thread in its
/// place in the line; the title's present call returns once that present is
/// done (`VICTORY_SUBMIT_FRAMES` is 0 here unless given: the title is not let
/// a frame ahead of what it was shown, as at stage 2 without the line).
fn settled_line() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::host::relay() && std::env::var_os("VICTORY_LINE_SETTLED").is_some_and(|v| v == "1"))
}

fn number(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.trim().parse().ok()
}

thread_local! {
    /// This is the thread that does what is in the line.
    static OURS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether submissions are prepared by a thread of ours
/// (`VICTORY_ASYNC_SUBMIT=1`; needs flights with the present sent ahead, as
/// the relay has them, and lists cut at their waits).
pub(super) fn on() -> bool {
    // Diagnostics: on and off while the title runs (`crate::ab`).
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_ASYNC_SUBMIT") {
        return on && started();
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        (std::env::var_os("VICTORY_ASYNC_SUBMIT").is_some_and(|v| v == "1") || crate::list::thin::wanted()) && started()
    })
}

/// The line is about to be left for the way without it: everything in it is
/// done first. (At a present, by the title's thread that submits.)
#[cfg(feature = "diagnostics")]
pub(super) fn leave() {
    LANE.wait_presents(0);
    LANE.drain();
}

/// Starts the thread, once: whether there is one.
fn started() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if !(crate::host::late_free_present() || settled_line()) || !super::cuts() {
            tracing::warn!("VICTORY_ASYNC_SUBMIT=1 needs the relay and lists cut at their waits: submissions are prepared by the thread that makes them");
            return false;
        }
        let worker = || {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL};
            // SAFETY: this thread's own priority.
            unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
            crate::cores::keep_on_fast_cores("victory-submit");
            OURS.set(true);
            let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| LANE.serve()));
            if ended.is_err() {
                // Nothing would ever be sent again, and the title's thread
                // would stand at its next present for good.
                crate::host::fail(format_args!("the thread that prepares and sends submissions panicked"));
            }
        };
        match std::thread::Builder::new().name("victory-submit".into()).spawn(worker) {
            Ok(_) => {
                tracing::info!(
                    frames = frames_most(),
                    runs = runs_most(),
                    "submissions are prepared and sent by a thread of ours, not by the thread that submits (VICTORY_ASYNC_SUBMIT=1)"
                );
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "no thread to prepare submissions: the threads that make them do");
                false
            }
        }
    })
}

/// Submissions in the line that the host has not begun
/// (`crate::host::retire` waits for them too).
pub(super) fn queued() -> u64 {
    QUEUED.load(Relaxed)
}

/// Something a queue may stand at moved.
pub(super) fn wake() {
    LANE.wake();
}

/// This thread does work the line waits for.
pub(super) fn no_drain_here() {
    OURS.set(true);
}

/// Before something that has to see the submissions made so far sent: they
/// are, as far as they are free to run. Not on our own thread, which is
/// inside one of them.
pub(super) fn drain() {
    if OURS.get() {
        return;
    }
    let began = Instant::now();
    LANE.drain();
    let waited = began.elapsed().as_micros() as u64;
    STATS[DRAINING].fetch_add(waited, Relaxed);
    STATS[DRAINS].fetch_add(1, Relaxed);
    title_blocked(waited);
}

/// A submission of `lists` to queue `this`.
pub(super) fn submit(this: This, lists: &[This]) {
    let _call = TitleCall::begin();
    let queue = this as usize;
    if crate::list::thin::on() {
        let recordings = crate::list::thin::submitted(lists);
        if recordings.is_empty() {
            return;
        }
        let before = QUEUED.fetch_add(1, Relaxed);
        STATS[DEPTH].fetch_add(before, Relaxed);
        STATS[DEEPEST].fetch_max(before + 1, Relaxed);
        LANE.push(queue, [Job::Lists(queue, recordings)]);
        crate::host::pipe::line_grew();
        room(before + 1);
        return;
    }
    let jobs = jobs_of(this, lists);
    let runs = jobs.iter().filter(|j| j.runs()).count() as u64;
    let before = QUEUED.fetch_add(runs, Relaxed);
    STATS[RUNS].fetch_add(runs, Relaxed);
    STATS[DEPTH].fetch_add(before, Relaxed);
    STATS[DEEPEST].fetch_max(before + runs, Relaxed);
    LANE.push(queue, jobs);
    crate::host::pipe::line_grew();
    room(before + runs);
}

/// Waits for room in the line, with `queued` submissions in it.
fn room(queued: u64) {
    if queued > runs_most() as u64 {
        let began = Instant::now();
        let _waiting = crate::timeline::span("a submission waits for room in the line");
        LANE.wait_runs(runs_most());
        let waited = began.elapsed().as_micros() as u64;
        STATS[ROOM].fetch_add(waited, Relaxed);
        title_blocked(waited);
    }
}

/// What a submission of `lists` is in the line.
fn jobs_of(this: This, lists: &[This]) -> Vec<Job> {
    let queue = this as usize;
    // In one piece up to the first list that waits for a memory value, as
    // `super::submit_cut` runs them; the rest part by part.
    let first = lists.iter().position(|&l| crate::list::cut_list(l)).unwrap_or(lists.len());
    #[cfg(feature = "diagnostics")]
    crate::capture::op(queue, || {
        let named: Vec<String> = lists
            .iter()
            .map(|&l| match crate::list::host_list(l) {
                Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                None => format!("title {l:?}"),
            })
            .collect();
        format!(
            "SUBMIT queue kind {} lists {named:?} to the line (the first {first} in one piece)",
            super::queue(this).kind
        )
    });
    let mut jobs: Vec<Job> = Vec::new();
    if first > 0 {
        let (taken, order) = crate::list::detach(&lists[..first]);
        jobs.push(Job::Run(queue, taken, order));
    }
    if first < lists.len() {
        for (waits, taken, order) in crate::list::detach_parts(&lists[first..]) {
            jobs.extend(waits.into_iter().map(Job::Value));
            jobs.push(Job::Run(queue, taken, order));
        }
    }
    jobs
}

/// A signal of queue `this`: behind what it has in the line; if that is
/// nothing, behind the flights in the air, or now.
pub(super) fn signal(this: This, fence: This, value: u64) {
    LANE.push_behind(this as usize, false, Job::Signal(this as usize, FenceRef::hold(fence), value), || {
        if !crate::host::late_signal(fence, value) {
            crate::fence::set(fence, value);
        }
    });
}

/// Queue `this` waits for `fence`: nothing if it has nothing in the line and
/// the fence is there already.
pub(super) fn wait(this: This, fence: This, value: u64) {
    let always = crate::fence::completed(fence) < value;
    LANE.push_behind(this as usize, always, Job::Wait(FenceRef::hold(fence), value), || {});
}

/// A present on queue `this` of `texture`, in the state the lists recorded so
/// far leave it in.
pub(super) fn present(
    this: This,
    texture: Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
    overlay: Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
    shown: super::Shown,
) {
    title_presents();
    QUEUED.fetch_add(1, Relaxed);
    STATS[PRESENTS].fetch_add(1, Relaxed);
    LANE.push(this as usize, [Job::Present(texture, overlay, shown)]);
    let began = Instant::now();
    crate::cpuclock::presenter_waits();
    let _waiting = crate::timeline::span("a present waits for the one before it to be sent");
    // (`VICTORY_LATE_WAIT_FRAMES=0` waits for this frame to land: it is sent first.)
    LANE.wait_presents(if crate::host::late_frames() == Some(0) { 0 } else { frames_most() });
    let waited = began.elapsed().as_micros() as u64;
    STATS[AT_PRESENT].fetch_add(waited, Relaxed);
    title_blocked(waited);
    crate::cpuclock::presenter_here(false);
}

/// Whether the title's presenting thread is clocked against the line's
/// (`VICTORY_TITLE_CLOCK=1`; off by default: nothing is measured).
///
/// Why. With the line (this module; on whenever `VICTORY_THIN=1` with the
/// present sent ahead, as the launcher has it, or `VICTORY_ASYNC_SUBMIT=1`)
/// the title's thread that submits and presents no longer does our
/// preparing: it only waits for the line when the line is full or holds the
/// present before. The frame is then bound by whichever is longer: the line's
/// thread's work, or the title's own frame on its thread (its work, our
/// list-call fronts and fault handlers that run on it, and its own waits
/// for its other threads or for fences behind the card). This line tells
/// which: the title thread's period between presents, its processor time
/// (user and kernel: a thread spinning on a fence counts here too), the
/// time it stood waiting for the line, the time inside our submit calls, and
/// on the line's thread the time it stood with nothing given to it (the
/// title late) or with only waits it could not go past.
fn title_clock() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TITLE_CLOCK").is_some_and(|v| v == "1"))
}

/// [`title_clock`]'s sums since the last frame-rate line, in microseconds
/// (and counts).
static TITLE: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
/// Wall time between the presenting thread's presents.
const T_PERIOD: usize = 0;
/// That thread's processor time between them.
const T_CPU: usize = 1;
/// Of that thread's time, standing for the line (room, the present before, drains).
const T_BLOCKED: usize = 2;
/// Inside our submit calls on that thread (with the waits for room).
const T_IN_SUBMIT: usize = 3;
/// Submissions made by that thread, and by others.
const T_SUBMITS: usize = 4;
const T_OTHERS: usize = 5;
/// The line's thread with nothing in the line, and with only waits not met.
const T_EMPTY: usize = 6;
const T_STANDING: usize = 7;
/// Periods measured.
const T_PERIODS: usize = 8;

/// The presenting thread's id (0: none yet).
static PRESENTER: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

fn this_thread() -> u32 {
    // SAFETY: a plain query.
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
}

/// This thread's processor time so far (user and kernel), in microseconds.
fn thread_cpu() -> u64 {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
    let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
    // SAFETY: our own thread and four valid out pointers.
    unsafe { GetThreadTimes(GetCurrentThread(), &mut created, &mut exited, &mut kernel, &mut user) };
    let us = |t: FILETIME| (u64::from(t.dwHighDateTime) << 32 | u64::from(t.dwLowDateTime)) / 10;
    us(user) + us(kernel)
}

/// A present of the title's: the period and processor time since its last
/// one on this thread.
fn title_presents() {
    // (`VICTORY_CPU_CLOCK`: which thread presents, where it runs.)
    crate::cpuclock::presenter_here(true);
    if !title_clock() {
        return;
    }
    static LAST: Mutex<Option<(u32, Instant, u64)>> = Mutex::new(None);
    let (me, now, cpu) = (this_thread(), Instant::now(), thread_cpu());
    PRESENTER.store(me, Relaxed);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((thread, at, was)) = *last
        && thread == me
    {
        let period = now.duration_since(at).as_micros() as u64;
        // (A load or a pause is no frame.)
        if period < 250_000 {
            TITLE[T_PERIOD].fetch_add(period, Relaxed);
            TITLE[T_CPU].fetch_add(cpu.saturating_sub(was), Relaxed);
            TITLE[T_PERIODS].fetch_add(1, Relaxed);
        }
    }
    *last = Some((me, now, cpu));
}

/// The title's thread stood `waited` us for the line.
fn title_blocked(waited: u64) {
    if title_clock() && this_thread() == PRESENTER.load(Relaxed) {
        TITLE[T_BLOCKED].fetch_add(waited, Relaxed);
    }
}

/// A submit call of the title's, timed on the presenting thread.
struct TitleCall(Option<Instant>);

impl TitleCall {
    fn begin() -> Self {
        crate::cpuclock::presenter_here(false);
        if !title_clock() {
            return TitleCall(None);
        }
        let mine = this_thread() == PRESENTER.load(Relaxed);
        TITLE[if mine { T_SUBMITS } else { T_OTHERS }].fetch_add(1, Relaxed);
        TitleCall(mine.then(Instant::now))
    }
}

impl Drop for TitleCall {
    fn drop(&mut self) {
        if let Some(began) = self.0 {
            TITLE[T_IN_SUBMIT].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
        }
    }
}

/// For the frame-rate line.
pub(super) fn line(frames: f64) {
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Relaxed) as f64).collect();
    let ms = |i: usize| s[i] / 1000.0 / frames;
    tracing::info!(
        "submissions prepared by a thread of ours, per frame (VICTORY_ASYNC_SUBMIT): {:.1} in {:.1} presents, {:.1} in the line \
         when one was added (at most {:.0}); that thread worked {:.1} ms; threads of the title waited {:.1} ms for room in the \
         line, {:.1} ms at presents, {:.1} ms in {:.1} drains; waits not met at a present {:.2}; {:.1} of the \
         submissions were prepared together with the one before them (VICTORY_JOIN_PARTS); {:.1} fence waits went          before their fence was reached, its signal behind flights already sent (VICTORY_WAITS_AHEAD={})",
        s[RUNS] / frames,
        s[PRESENTS] / frames,
        s[DEPTH] / s[RUNS].max(1.0),
        s[DEEPEST],
        ms(BUSY),
        ms(ROOM),
        ms(AT_PRESENT),
        ms(DRAINING),
        s[DRAINS] / frames,
        s[FORCED] / frames,
        s[JOINED] / frames,
        s[AHEAD] / frames,
        u8::from(waits_ahead())
    );
    flush_line(frames, s[RUNS] / frames);
    memval::line(frames);
    if title_clock() {
        let t: Vec<f64> = TITLE.iter().map(|s| s.swap(0, Relaxed) as f64).collect();
        let periods = t[T_PERIODS].max(1.0);
        let per = |i: usize| t[i] / 1000.0 / periods;
        let per_frame = |i: usize| t[i] / 1000.0 / frames;
        let (period, blocked, busy) = (per(T_PERIOD), per_frame(T_BLOCKED), ms(BUSY));
        tracing::info!(
            "the title's presenting thread against the line's, ms per frame (VICTORY_TITLE_CLOCK): {:.1} between its presents, \
             {:.1} of it on a processor, {:.1} standing for the line, so {:.1} not blocked on us ({:.0}%); {:.1} inside our submit \
             calls ({:.1} of its submissions, {:.1} by other threads); the line's thread worked {:.1}, about {:.1} of it overlapped \
             with the title's thread going on, stood {:.1} with the line empty (the title late) and {:.1} at waits not met",
            period,
            per(T_CPU),
            blocked,
            (period - blocked).max(0.0),
            100.0 * (period - blocked).max(0.0) / period.max(0.001),
            per_frame(T_IN_SUBMIT),
            t[T_SUBMITS] / frames,
            t[T_OTHERS] / frames,
            busy,
            (busy - blocked).max(0.0),
            per_frame(T_EMPTY),
            per_frame(T_STANDING)
        );
        let st: Vec<f64> = STOOD.iter().map(|s| s.swap(0, Relaxed) as f64).collect();
        let at = |i: usize| (st[i] / 1000.0 / frames, st[STANDS + i] / frames);
        let [flight, line, cpu, value, lists, other] = [S_FLIGHT, S_LINE, S_CPU, S_VALUE, S_LISTS, S_OTHER].map(at);
        tracing::info!(
            "the line's thread at waits not met, by what it stood at, ms per frame and looks (VICTORY_TITLE_CLOCK): a fence              signalled behind flights in the air (the card, then their landing; VICTORY_WAITS_AHEAD=1 goes past it) {:.2}              ({:.1}), a fence another queue signals further on in the line {:.2} ({:.1}), a fence not signalled yet (the              title's CPU, or a submission not made) {:.2} ({:.1}), a memory value {:.2} ({:.1}), lists being translated              {:.2} ({:.1}), a present behind the rest or other {:.2} ({:.1}); {:.1} looks ended at the millisecond, not              woken; {:.2} ms finding out whether the heads are met (settles for memory values inside)",
            flight.0,
            flight.1,
            line.0,
            line.1,
            cpu.0,
            cpu.1,
            value.0,
            value.1,
            lists.0,
            lists.1,
            other.0,
            other.1,
            st[2 * STANDS] / frames,
            st[2 * STANDS + 1] / 1000.0 / frames
        );
    }
    if lane_clock() {
        let l: Vec<f64> = LANE_T.iter().map(|s| s.swap(0, Relaxed) as f64).collect();
        let ms = |i: usize| l[i] / 1e6 / frames;
        let parts = [L_HEADS, L_MET_KNOWN, L_MET_WAITED, L_UNFOLD, L_TAKE, L_GO, L_OTHER].iter().map(|&i| ms(i)).sum::<f64>();
        tracing::info!(
            "the line's thread outside its entries, ms per frame (VICTORY_LANE_CLOCK; VICTORY_LANE_LEAN={}, VICTORY_JOIN_KEPT={}): \
             looks {:.2} ({:.1} looks), steps {:.2} ({:.1} steps, {:.1} found nothing), of which the entries' work {:.2}; outside \
             it {:.2}: finding the heads {:.2}, checking them without a wait {:.2}, checking them fully {:.2} ({:.2} checks over \
             0.5 ms, {:.2} ms: waits for the card inside; {:.2} looks with only heads a wait could tell), unfolding translated \
             submissions {:.2}, taking along what follows {:.2}, the rest (locks, counts) {:.2}; between looks and steps {:.2}",
            u8::from(lane_lean()),
            u8::from(join_kept()),
            ms(L_LOOK),
            l[L_LOOKS] / frames,
            ms(L_TOTAL),
            l[L_STEPS] / frames,
            l[L_EMPTY] / frames,
            ms(L_GO),
            ms(L_TOTAL) - ms(L_GO),
            ms(L_HEADS),
            ms(L_MET_KNOWN),
            ms(L_MET_WAITED),
            l[L_SLOW_METS] / frames,
            ms(L_SLOW_MET_NS),
            l[L_UNSURE_LOOKS] / frames,
            ms(L_UNFOLD),
            ms(L_TAKE),
            ms(L_OTHER),
            (ms(L_LOOK) - parts).max(0.0),
        );
    }
    if join_why() {
        let ends: Vec<f64> = JOIN_ENDS.iter().map(|s| s.swap(0, Relaxed) as f64).collect();
        let total: f64 = ends.iter().sum();
        let mut by: Vec<(usize, f64)> = ends.iter().copied().enumerate().filter(|e| e.1 > 0.0).collect();
        by.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        let by: Vec<String> = by.iter().map(|&(i, n)| format!("{} {:.2}", J_NAMES[i], n / frames)).collect();
        let mut hazards = std::mem::take(&mut *JOIN_HAZARDS.lock().unwrap_or_else(|e| e.into_inner()));
        hazards.sort_unstable_by_key(|h| std::cmp::Reverse(h.1));
        let hazards: Vec<String> = hazards.iter().map(|(kind, n)| format!("{kind} {:.2}", *n as f64 / frames)).collect();
        let s: Vec<f64> = JOIN_SETTLES.iter().map(|s| s.swap(0, Relaxed) as f64).collect();
        let subs: Vec<String> = JOIN_SUBS
            .iter()
            .enumerate()
            .map(|(i, n)| (i, n.swap(0, Relaxed)))
            .filter(|e| e.1 > 0)
            .map(|(i, n)| format!("{} {:.2}", JS_NAMES[i], n as f64 / frames))
            .collect();
        tracing::info!(
            "joins ended at a memory value not met and with nothing of the queue in the line, by what (VICTORY_JOIN_WHY), per frame: {}",
            if subs.is_empty() { "none".to_string() } else { subs.join(", ") },
        );
        tracing::info!(
            "submissions given to the host ending their joins, per frame (VICTORY_JOIN_WHY; VICTORY_JOIN_PARTS={},              VICTORY_JOIN_LISTS={}): {:.1}, by what ended them: {}; the hazards by the step that met what the parts ahead write: {};              translations waited for (VICTORY_JOIN_SETTLE_US): {:.2} looks, {:.2} ended in time, {:.3} ms",
            crate::host::joins().0,
            crate::host::joins().1,
            total / frames,
            if by.is_empty() { "none".to_string() } else { by.join(", ") },
            if hazards.is_empty() { "none".to_string() } else { hazards.join(", ") },
            s[0] / frames,
            s[1] / frames,
            s[2] / 1000.0 / frames,
        );
    }
    if join_across() || join_arrive().is_some() || join_value_settle() {
        let a: Vec<f64> = JOIN_ACROSS.iter().map(|s| s.swap(0, Relaxed) as f64 / frames).collect();
        let r: Vec<f64> = JOIN_ARRIVALS.iter().map(|s| s.swap(0, Relaxed) as f64).collect();
        let v: Vec<f64> = JOIN_VALUE_SETTLES.iter().map(|s| s.swap(0, Relaxed) as f64 / frames).collect();
        tracing::info!(
            "joins, per frame: other queues' entries taken along (VICTORY_JOIN_ACROSS) {:.2} submissions, {:.2} waits and signals,              {:.2} looked at and left; the queue's next submission waited for (VICTORY_JOIN_ARRIVE_US) {:.2} waits, {:.2} ended by it,              {:.3} ms; values settled for (VICTORY_JOIN_VALUE_SETTLE) {:.2}, {:.2} then met",
            a[0],
            a[1],
            a[2],
            r[0] / frames,
            r[1] / frames,
            r[2] / 1000.0 / frames,
            v[0],
            v[1],
        );
    }
    if join_kept() {
        let k: Vec<f64> = STATS_KEPT.iter().map(|s| s.swap(0, Relaxed) as f64 / frames).collect();
        tracing::info!(
            "parts looked at to be taken along, per frame (VICTORY_JOIN_KEPT): {:.1} with what the parts ahead write kept, {:.1} \
             gathered anew",
            k[0],
            k[1]
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    type Log = Arc<Mutex<Vec<String>>>;

    /// A job of a test: what it stands at, and what it does.
    enum T {
        /// Stands until the fence has the value.
        Wait(usize, u64),
        Run(&'static str, Log),
        /// Runs once the gate is open: a submission that takes long.
        Slow(&'static str, Log, Arc<(Mutex<bool>, Condvar)>),
        Signal(usize, u64, Log),
        Present(&'static str, Log),
        /// Takes others of its kind, waits that are met, and signals along.
        Group(Vec<&'static str>, Log, Vec<(usize, u64)>),
    }

    impl Work for T {
        type Ask = (usize, u64);
        fn ask(&self) -> Option<(usize, u64)> {
            match self {
                &T::Wait(fence, value) => Some((fence, value)),
                _ => None,
            }
        }
        fn met(ask: &(usize, u64)) -> bool {
            // A fence only a wait for the card tells: the wait, then
            // whatever it brought.
            if UNSURE.with_borrow(|u| u.contains(&ask.0)) && crate::fence::completed(ask.0 as This) < ask.1 {
                SETTLES.set(SETTLES.get() + 1);
                if let Some(value) = SETTLE_GIVES.get() {
                    crate::fence::set(ask.0 as This, value);
                }
            }
            crate::fence::completed(ask.0 as This) >= ask.1
        }
        fn met_known(ask: &(usize, u64)) -> Option<bool> {
            let met = crate::fence::completed(ask.0 as This) >= ask.1;
            if !met && UNSURE.with_borrow(|u| u.contains(&ask.0)) { None } else { Some(met) }
        }
        fn shows(&self) -> bool {
            matches!(self, T::Present(..))
        }
        fn runs(&self) -> bool {
            matches!(self, T::Run(..) | T::Slow(..) | T::Group(..))
        }
        fn take_along(&mut self, next: T) -> Result<bool, T> {
            let T::Group(names, _, signals) = self else {
                return Err(next);
            };
            match next {
                T::Group(more, ..) if names.len() < 3 => {
                    names.extend(more);
                    Ok(true)
                }
                T::Wait(f, v) if crate::fence::completed(f as This) >= v || signals.contains(&(f, v)) => Ok(false),
                T::Signal(f, v, _) => {
                    signals.push((f, v));
                    Ok(false)
                }
                other => Err(other),
            }
        }
        fn go(self, forced: bool) {
            match self {
                T::Wait(..) => {
                    if forced {
                        FORCED_HERE.with(|f| f.set(f.get() + 1));
                    }
                }
                T::Run(name, log) | T::Present(name, log) => log.lock().unwrap().push(name.into()),
                T::Slow(name, log, gate) => {
                    let mut open = gate.0.lock().unwrap();
                    while !*open {
                        open = gate.1.wait(open).unwrap();
                    }
                    log.lock().unwrap().push(name.into());
                }
                T::Signal(fence, value, log) => {
                    log.lock().unwrap().push(format!("signal {value}"));
                    crate::fence::set(fence as This, value);
                }
                T::Group(names, log, signals) => {
                    log.lock().unwrap().push(names.join("+"));
                    for (fence, value) in signals {
                        crate::fence::set(fence as This, value);
                    }
                }
            }
        }
        fn mark_now() -> u64 {
            NOW.get()
        }
        fn mark_later() -> u64 {
            LATER.get()
        }
        fn marked(&mut self, mark: u64) {
            let name = match self {
                T::Run(name, _) | T::Slow(name, ..) => name.to_string(),
                T::Group(names, ..) => names.join("+"),
                _ => "?".into(),
            };
            MARKS.with(|m| m.borrow_mut().push((name, mark)));
        }
    }

    thread_local! {
        static FORCED_HERE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
        /// What [`Work::mark_now`] and [`Work::mark_later`] give in a test.
        static NOW: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        static LATER: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        /// The marks submissions were done with, by name.
        static MARKS: std::cell::RefCell<Vec<(String, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
        /// `VICTORY_LANE_LEAN` for a test, on this thread.
        pub(super) static LEAN_HERE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
        /// `VICTORY_JOIN_ACROSS` for a test, on this thread.
        pub(super) static ACROSS_HERE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
        /// Fences only a wait for the card tells ([`Work::met_known`]), the
        /// waits made, and the value such a wait finds.
        static UNSURE: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
        static SETTLES: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
        static SETTLE_GIVES: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
    }

    /// `VICTORY_LANE_LEAN`: a head only a wait for the card tells does not
    /// hold another queue's free head; it is waited for, once, when nothing
    /// else can go. Without the switch the oldest head is checked first,
    /// with its wait.
    #[test]
    fn a_wait_for_the_card_comes_after_what_is_free() {
        for lean in [false, true] {
            LEAN_HERE.set(Some(lean));
            SETTLES.set(0);
            let lane = Lane::new();
            let log: Log = Default::default();
            let f = fence();
            UNSURE.with_borrow_mut(|u| u.push(f));
            SETTLE_GIVES.set(Some(1));
            lane.push(2, [T::Wait(f, 1), T::Run("behind the wait", log.clone())]);
            lane.push(1, [T::Run("free", log.clone())]);
            look(&lane);
            let want = if lean { ["free", "behind the wait"] } else { ["behind the wait", "free"] };
            assert_eq!(*log.lock().unwrap(), want, "lean {lean}");
            assert_eq!(SETTLES.get(), 1, "lean {lean}");
            // Nothing meets it: it is not waited for while another is free,
            // and once nothing else is, once a look.
            SETTLE_GIVES.set(None);
            SETTLES.set(0);
            lane.push(2, [T::Wait(f, 2), T::Run("held", log.clone())]);
            lane.push(1, [T::Run("free 2", log.clone())]);
            look(&lane);
            assert_eq!(log.lock().unwrap().last().unwrap(), "free 2");
            assert_eq!(SETTLES.get(), if lean { 1 } else { 2 }, "lean {lean}");
            crate::fence::set(f as This, 2);
            look(&lane);
            assert_eq!(log.lock().unwrap().last().unwrap(), "held");
            let state = lane.lock();
            assert_eq!((state.presents, state.runs, state.items.len()), (0, 0, 0));
        }
        LEAN_HERE.set(None);
    }

    /// `VICTORY_JOIN_KEPT`: what parts write, joined as they come, is what
    /// all of theirs joined at once is.
    #[test]
    fn ranges_joined_part_by_part_are_those_joined_at_once() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..200 {
            let parts: Vec<Vec<(usize, usize)>> = (0..1 + next() % 6)
                .map(|_| {
                    (0..next() % 12)
                        .map(|_| {
                            let from = (next() % 4096) as usize;
                            (from, from + (next() % 64) as usize)
                        })
                        .collect()
                })
                .collect();
            let mut at_once = Vec::new();
            crate::host::join_more(&mut at_once, parts.concat());
            let mut kept = Vec::new();
            for part in &parts {
                let mut theirs = Vec::new();
                crate::host::join_more(&mut theirs, part.clone());
                crate::host::join_more(&mut kept, theirs);
            }
            assert_eq!(kept, at_once);
        }
    }

    /// Renderer port #7: a submission is done with the mark taken when it
    /// was put in the line, or, behind a wait of its queue, at least the one
    /// taken when that wait went (what is behind a wait may be written only
    /// before it is met); one taken along with others, the highest of all.
    #[test]
    fn a_submission_needs_what_was_written_before_it_and_its_queues_waits() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        NOW.set(5);
        lane.push(1, [run("a")]);
        NOW.set(6);
        lane.push(1, [T::Wait(f, 1), run("b")]);
        look(&lane);
        assert_eq!(MARKS.take(), [("a".to_string(), 5)], "b stands at its wait");
        // The wait is met later; what b reads may have been written just
        // before that.
        LATER.set(9);
        crate::fence::set(f as This, 1);
        look(&lane);
        assert_eq!(MARKS.take(), [("b".to_string(), 9)]);
        // Another queue went past no wait; this one did, for good.
        NOW.set(7);
        lane.push(2, [run("c")]);
        NOW.set(3);
        lane.push(1, [run("d")]);
        look(&lane);
        assert_eq!(MARKS.take(), [("c".to_string(), 7), ("d".to_string(), 9)]);
        // Taken along: a met wait between two parts raises them both.
        let part = |name| T::Group(vec![name], log.clone(), Vec::new());
        NOW.set(10);
        LATER.set(12);
        lane.push(3, [part("x"), T::Wait(f, 1), part("y")]);
        look(&lane);
        assert_eq!(MARKS.take(), [("x+y".to_string(), 12)]);
        // A present is no submission: it is told no mark.
        lane.push(3, [T::Present("present", log.clone())]);
        look(&lane);
        assert!(MARKS.take().is_empty());
        assert_eq!(*log.lock().unwrap(), ["a", "b", "c", "d", "x+y", "present"]);
    }

    /// `VICTORY_VALUE_WAITS=2`'s stand: ends when what it polls is met, when
    /// something is put in the line, or at its longest, whichever is first.
    #[test]
    fn a_polling_stand_ends_at_a_met_value_a_wake_or_its_length() {
        let lane: Lane<T> = Lane::new();
        let log: Log = Default::default();
        lane.push(1, [T::Wait(fence(), 1)]);
        // Met after a few polls.
        let polls = std::sync::atomic::AtomicU32::new(0);
        let began = Instant::now();
        let (held, end) = lane.stand_polling(lane.lock(), Duration::from_secs(5), || polls.fetch_add(1, Relaxed) >= 3);
        drop(held);
        assert_eq!(end, memval::END_POLLED);
        assert!(began.elapsed() < Duration::from_secs(1));
        // Nothing met: its length.
        let (held, end) = lane.stand_polling(lane.lock(), Duration::from_millis(2), || false);
        drop(held);
        assert_eq!(end, memval::END_TIMEOUT);
        // Something put in the line meanwhile.
        std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(Duration::from_millis(5));
                lane.push(2, [T::Run("a", log.clone())]);
            });
            let (held, end) = lane.stand_polling(lane.lock(), Duration::from_secs(5), || false);
            drop(held);
            assert_eq!(end, memval::END_WOKEN);
        });
    }

    fn fence() -> usize {
        let mut f = std::ptr::null();
        assert_eq!(crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut f), super::super::S_OK);
        f as usize
    }

    fn value(f: usize) -> u64 {
        crate::fence::completed(f as This)
    }

    fn look(lane: &Lane<T>) {
        let limit = lane.lock().next;
        lane.look(limit);
    }

    /// `VICTORY_JOIN_ACROSS`: a submission takes another queue's first entry
    /// along when its own queue has nothing it can take, then its own again
    /// (a wait the part taken signals); each queue's order is kept, a queue
    /// whose first entry cannot go is passed over as a whole, nothing goes
    /// past a present, and what the other queue is given meanwhile stays
    /// behind the submission. Off, one queue's entries only.
    #[test]
    fn other_queues_first_entries_are_taken_along() {
        for across in [false, true] {
            ACROSS_HERE.set(Some(across));
            let lane = Lane::new();
            let log: Log = Default::default();
            let part = |name| T::Group(vec![name], log.clone(), Vec::new());
            let (f, h) = (fence(), fence());
            // Queue 1 waits for what queue 2 signals; queue 3 stands at a
            // fence nobody signals, with a part behind it.
            lane.push(1, [part("a1"), T::Wait(f, 1), part("a2")]);
            lane.push(3, [T::Wait(h, 1), part("c1")]);
            lane.push(2, [part("b1"), T::Signal(f, 1, log.clone())]);
            let limit = lane.lock().next;
            assert!(lane.step(limit));
            if across {
                // a1, then b1 and its signal (queue 3 passed over), then a2
                // behind the wait the signal meets.
                assert_eq!(*log.lock().unwrap(), ["a1+b1+a2"]);
                // The signal went with them.
                assert_eq!(value(f), 1);
            } else {
                assert_eq!(*log.lock().unwrap(), ["a1"]);
            }
            look(&lane);
            let got = log.lock().unwrap().clone();
            let at = |name: &str| got.iter().position(|n| n.contains(name)).unwrap_or(usize::MAX);
            assert!(at("a1") <= at("b1") && at("b1") <= at("a2") && at("a2") != usize::MAX, "{got:?}");
            assert_eq!(at("c1"), usize::MAX, "{got:?}");
            crate::fence::set(h as This, 1);
            look(&lane);
            assert!(log.lock().unwrap().iter().any(|n| n == "c1"));
            {
                let state = lane.lock();
                assert!(state.along.is_empty() && state.running.is_none() && state.items.is_empty());
            }
            // Nothing is taken from behind a present.
            log.lock().unwrap().clear();
            lane.push(1, [part("e1")]);
            lane.push(5, [T::Present("shown", log.clone())]);
            lane.push(4, [part("d1")]);
            let limit = lane.lock().next;
            assert!(lane.step(limit));
            assert_eq!(*log.lock().unwrap(), ["e1"]);
            look(&lane);
        }
        ACROSS_HERE.set(None);
    }

    /// `VICTORY_JOIN_ACROSS`: a queue whose entry was taken along has what it
    /// is given while the submission is being done put behind it, not done
    /// at once.
    #[test]
    fn a_queue_taken_along_keeps_what_follows_behind() {
        let lane: Lane<T> = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        lane.lock().along.push(2);
        let mut done = false;
        lane.push_behind(2, false, T::Signal(f, 1, log.clone()), || done = true);
        assert!(!done);
        assert_eq!(lane.lock().items.len(), 1);
    }

    /// A queue's order is kept, a wait for another queue's signal holds only
    /// what is behind it on its own queue, and the oldest goes first.
    #[test]
    fn queues_keep_their_order_and_wait_for_each_others_fences() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        // The compute queue waits for what the graphics queue signals later.
        lane.push(2, [T::Wait(f, 1), run("compute")]);
        lane.push(1, [run("draw 1")]);
        lane.push_behind(1, false, T::Signal(f, 1, log.clone()), || panic!("the queue is not empty"));
        lane.push(1, [run("draw 2")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["draw 1", "signal 1", "compute", "draw 2"]);
        assert_eq!(value(f), 1);
        // Nothing in the line: a signal is at once.
        let mut done = false;
        lane.push_behind(1, false, T::Signal(f, 2, log.clone()), || done = true);
        assert!(done);
    }

    /// A submission takes what follows it in its queue along, up to what it
    /// cannot take, which stays at its place; the counts come out even.
    #[test]
    fn submissions_take_those_behind_them_along() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let part = |name| T::Group(vec![name], log.clone(), Vec::new());
        lane.push(1, [part("a"), T::Wait(f, 0), part("b")]);
        lane.push(2, [part("other queue"), T::Wait(f, 1), part("behind a's signal")]);
        lane.push(1, [T::Signal(f, 1, log.clone()), T::Wait(f, 1), part("c"), part("d")]);
        lane.push(1, [T::Wait(f, 9), part("held"), T::Present("present", log.clone()), part("next frame")]);
        // What came after the look was asked for is not touched.
        let limit = lane.lock().next;
        lane.push(1, [part("later")]);
        lane.look(limit);
        assert_eq!(
            *log.lock().unwrap(),
            ["a+b+c", "other queue+behind a's signal", "d", "held", "present", "next frame"],
            "{:?}",
            lane.lock().items.len()
        );
        look(&lane);
        assert_eq!(log.lock().unwrap().last().unwrap(), "later");
        let state = lane.lock();
        assert_eq!((state.presents, state.runs, state.items.len()), (0, 0, 0));
    }

    /// A wait that nothing meets holds its queue until a present, which
    /// comes behind everything given before it and before what comes after.
    #[test]
    fn a_present_goes_behind_everything_before_it_met_or_not() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        lane.push(2, [T::Wait(f, 9), run("held")]);
        lane.push(1, [run("draw")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["draw"], "the wait holds its queue and no other");
        lane.push(1, [T::Present("present", log.clone())]);
        lane.push(1, [run("next frame")]);
        lane.push(2, [T::Wait(f, 10), run("held again")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["draw", "held", "present", "next frame"]);
        assert_eq!(FORCED_HERE.get(), 1);
        // The second wait is met by a signal of the CPU.
        crate::fence::set(f as This, 10);
        look(&lane);
        assert_eq!(log.lock().unwrap().last().unwrap(), "held again");
        assert_eq!(FORCED_HERE.get(), 1);
        let state = lane.lock();
        assert_eq!((state.presents, state.runs, state.items.len()), (0, 0, 0));
    }

    /// With the thread: a fence behind a submission is not reached before the
    /// submission has been done, presents hold the title back a frame later,
    /// and a drain comes back when everything was done.
    #[test]
    fn the_title_goes_on_and_is_told_in_order() {
        let lane: &'static Lane<T> = Box::leak(Box::new(Lane::new()));
        std::thread::spawn(|| lane.serve());
        let log: Log = Default::default();
        let f = fence();
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        lane.push(1, [T::Slow("slow", log.clone(), gate.clone())]);
        lane.push_behind(1, false, T::Signal(f, 1, log.clone()), || panic!("behind the submission"));
        lane.push(1, [T::Present("present 1", log.clone())]);
        // One present may be in the line: this returns with it there.
        lane.wait_presents(1);
        assert_eq!(value(f), 0);
        assert!(log.lock().unwrap().is_empty());
        // A fence behind a submission being done (no longer in the line).
        while lane.lock().running.is_none() {
            std::thread::yield_now();
        }
        lane.push(1, [T::Run("second", log.clone())]);
        lane.push(1, [T::Present("present 2", log.clone())]);
        let opener = {
            let gate = gate.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(20));
                *gate.0.lock().unwrap() = true;
                gate.1.notify_all();
            })
        };
        lane.wait_presents(1);
        assert!(value(f) == 1, "the first frame was done");
        lane.drain();
        assert_eq!(*log.lock().unwrap(), ["slow", "signal 1", "present 1", "second", "present 2"]);
        opener.join().unwrap();
        // A wait the CPU meets without telling anybody; a drain does not
        // stand at it.
        lane.push(1, [T::Wait(f, 5), T::Run("after the wait", log.clone())]);
        lane.drain();
        assert_eq!(log.lock().unwrap().len(), 5);
        lane.wait_runs(0);
        crate::fence::set(f as This, 5);
        while log.lock().unwrap().len() < 6 {
            std::thread::yield_now();
        }
    }

    /// What a flush-only entry owed goes in front of the next one as parts of
    /// their own, in the line's order, with the order and parts of each kept
    /// (`VICTORY_FLUSH_SUBMIT_SKIP`): as if each had been given to the host
    /// in turn.
    #[test]
    fn what_is_owed_goes_in_front_as_parts_of_its_own() {
        let mut run: (Vec<char>, Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new(), Vec::new());
        // Owed: a flush list alone, then two parts of flush lists (the second
        // named twice).
        append_part(&mut run, (vec!['f'], vec![0], vec![]));
        append_part(&mut run, (vec!['g', 'h'], vec![0, 1, 1], vec![1]));
        // A list that runs nothing adds no part.
        append_part(&mut run, (vec!['x'], vec![], vec![]));
        // The entry given to the host: two parts.
        append_part(&mut run, (vec!['a', 'b', 'c'], vec![2, 0, 1], vec![2]));
        let (lists, order, parts) = run;
        assert_eq!(lists, ['f', 'g', 'h', 'x', 'a', 'b', 'c']);
        let ran: String = order.iter().map(|&i| lists[i]).collect();
        assert_eq!(ran, "fghhcab");
        // Parts begin at g, at the second h, at c and at b.
        assert_eq!(parts, [1, 2, 4, 6]);
        let mut run: (Vec<char>, Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new(), Vec::new());
        append_part(&mut run, (vec!['a', 'b'], vec![0, 1], vec![1]));
        assert_eq!(run, (vec!['a', 'b'], vec![0, 1], vec![1]), "alone, an entry is as it was");
    }
}
