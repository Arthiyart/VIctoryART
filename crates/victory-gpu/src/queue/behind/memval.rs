//! The line's waits for memory values, counted by what could write the value
//! and how the wait ended, and polled while the line stands at them
//! (`VICTORY_VALUE_WAITS`; off by default: neither, as before).
//!
//! `VICTORY_VALUE_WAITS=1` counts. A queue's part behind a wait for a memory
//! value ([`crate::list::ValueWait`], the console's wait for a label) goes
//! when [`super::super::value_met`] says so: memory holds the value, or a
//! flight in the air writes it at the bottom of its pipe (it then goes to the
//! card behind that flight: the wait is passed to the card's order,
//! `crate::host::late_met_known`). Otherwise the line's thread stands, and
//! `VICTORY_TITLE_CLOCK` showed it stand ~0.7 ms a frame on average (up to
//! 3.6) in ~4 looks at such values while walking (t69). This says, per frame,
//! for each value wait at the head of its queue: met at once (in memory, or
//! passed to the card behind a flight's write), or stood for, and then for how
//! long, by what could write the value when the line last looked (nothing
//! known: the title's CPU, or a submission the title has not made yet; lists
//! being translated, which may write it; a submission further on in the line
//! that writes it; flights in the air that may write it in a way not known
//! here, which are settled) and by how the wait ended (memory held it at a look
//! after a stand that timed out: nothing woke the line, so the title's CPU
//! wrote it and the line saw it up to the timeout late; memory held it at a
//! look a wake began; memory held it at a poll; a flight sent meanwhile writes
//! it; it left the heads without being met, at a present). Also the waits met
//! or not when a submission would take what follows along (joins).
//!
//! `VICTORY_VALUE_WAITS=2` also polls. When the line stood at a value that
//! nothing known writes, or that lists being translated may write, it waited
//! on its condition variable for a wake or 1 ms (with the process' 1 ms timer:
//! 1 to 2 ms; offline a 1 ms timed wait at the default timer took 15.5 ms
//! median). A wake comes when the title submits, signals, presents, when
//! translations end and flights land; a value the title's CPU writes in
//! memory wakes nothing, so it was seen at the timeout. Now the thread polls
//! the values about every [`POLL_TICK`] (10 us, yielding the processor in
//! between: offline a sleep of 20-200 us took 500 us, a yield 0.1 us), and
//! looks for a wake at each tick, for at most `VICTORY_VALUE_POLL_US` (1000 by
//! default, the old timeout) before it looks at the line as before.
//!
//! Why it is exact. The poll asks the same question the look asks
//! ([`crate::list::ValueWait::met`]: the value read in memory through the
//! kernel, compared as the wait asks, under its mask), only more often; a
//! poll that finds it met only ends the stand early, and the look that
//! follows decides what goes, as every look does. Nothing goes earlier than a
//! look that sees the value: what the title's CPU wrote before it wrote the
//! value is there when the part behind the wait is prepared.
//!
//! Cost: the line's thread stays on a processor while it stands at such a
//! value (yielding to anything ready there), for at most the poll's length.

use std::cell::RefCell;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use crate::list::ValueWait;

/// `VICTORY_VALUE_WAITS`: 0 off, 1 counts, 2 counts and polls.
pub(super) fn on() -> u8 {
    static ON: OnceLock<u8> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VALUE_WAITS").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// The longest poll of a stand (`VICTORY_VALUE_POLL_US`, 1000 by default).
pub(super) fn poll_most() -> Duration {
    static US: OnceLock<u64> = OnceLock::new();
    Duration::from_micros(*US.get_or_init(|| {
        std::env::var("VICTORY_VALUE_POLL_US").ok().and_then(|v| v.parse().ok()).unwrap_or(1000).clamp(10, 100_000)
    }))
}

/// How often a stand polls.
pub(super) const POLL_TICK: Duration = Duration::from_micros(10);

/// How a stand of the line ended: a wake, its timeout, a poll that found
/// what it stood at met.
pub(super) const END_WOKEN: u8 = 0;
pub(super) const END_TIMEOUT: u8 = 1;
pub(super) const END_POLLED: u8 = 2;

/// How the last stand ended, for the look after it.
static LAST_END: AtomicU8 = AtomicU8::new(END_WOKEN);

/// A stand ended `end` (a `END_` place).
pub(super) fn stand_ended(end: u8) {
    if on() > 0 {
        LAST_END.store(end, Relaxed);
    }
}

/// How the stand before this look ended; the looks after it in the same
/// look at the line were begun by nothing.
pub(super) fn stand_end() -> u8 {
    if on() == 0 {
        return END_WOKEN;
    }
    LAST_END.swap(END_WOKEN, Relaxed)
}

/// What could write a value the line stands at, when it last looked: nothing
/// known (the title's CPU, or a submission not made yet), lists being
/// translated, a submission further on in the line, flights in the air in a
/// way not known here.
const K_NONE: usize = 0;
const K_LISTS: usize = 1;
const K_LINE: usize = 2;
const K_UNSURE: usize = 3;
const KINDS: usize = 4;

/// How a stand at a value ended: memory held it after a timeout, after a
/// wake, at a poll; a flight's write; gone unmet.
const E_TIMEOUT: usize = 0;
const E_WOKEN: usize = 1;
const E_POLLED: usize = 2;
const E_FLIGHT: usize = 3;
const E_GONE: usize = 4;
const ENDS: usize = 5;

// Counts since the last frame-rate line (times in microseconds).
const V_HEADS: usize = 0;
const V_ONCE_MEMORY: usize = 1;
const V_ONCE_FLIGHT: usize = 2;
const V_STOOD: usize = 3;
const V_STOOD_US: usize = 4;
const V_GREW: usize = 5;
const V_JOIN_MET: usize = 6;
const V_JOIN_NOT: usize = 7;
const V_POLLS: usize = 8;
const V_POLL_MET: usize = 9;
const V_POLL_US: usize = 10;
const V_KIND: usize = 11;
const V_KIND_US: usize = V_KIND + KINDS;
const V_END: usize = V_KIND_US + KINDS;
const V_END_US: usize = V_END + ENDS;
const V_COUNT: usize = V_END_US + ENDS;

static STATS: [AtomicU64; V_COUNT] = [const { AtomicU64::new(0) }; V_COUNT];

fn add(i: usize, n: u64) {
    STATS[i].fetch_add(n, Relaxed);
}

/// A value wait at the head of its queue that the line stood at.
struct Stand {
    /// Its entry's number.
    number: u64,
    since: Instant,
    /// The number the next entry got then.
    next: u64,
    wait: ValueWait,
    /// A `K_` place, at the last look.
    kind: usize,
}

/// The line's thread alone looks at these.
static STANDS: Mutex<Vec<Stand>> = Mutex::new(Vec::new());

thread_local! {
    /// The values a stand polls ([`poll_begin`]).
    static POLLED: RefCell<Vec<ValueWait>> = const { RefCell::new(Vec::new()) };
}

fn stands() -> std::sync::MutexGuard<'static, Vec<Stand>> {
    STANDS.lock().unwrap_or_else(|e| e.into_inner())
}

/// After a look at the heads: `numbers` of all of them, `values` those that
/// are value waits, `ready` the one that goes (`None`: the line stands),
/// `end` how the stand before the look ended, `next` the number the next
/// entry gets, `translating` whether a head is lists being translated,
/// `in_line` whether a submission in the line writes a value.
pub(super) fn looked(
    numbers: &[u64],
    values: &[(u64, ValueWait)],
    ready: Option<u64>,
    end: u8,
    next: u64,
    translating: bool,
    in_line: impl Fn(&ValueWait) -> bool,
) {
    let now = Instant::now();
    let mut stands = stands();
    // Gone from the heads without going as a met one (forced at a present).
    stands.retain(|s| {
        if numbers.contains(&s.number) {
            return true;
        }
        let us = now.duration_since(s.since).as_micros() as u64;
        add(V_END + E_GONE, 1);
        add(V_END_US + E_GONE, us);
        false
    });
    for &(number, wait) in values {
        let at = stands.iter().position(|s| s.number == number);
        if ready == Some(number) {
            add(V_HEADS, 1);
            let in_memory = wait.met();
            let Some(at) = at else {
                add(if in_memory { V_ONCE_MEMORY } else { V_ONCE_FLIGHT }, 1);
                continue;
            };
            let s = stands.remove(at);
            let us = now.duration_since(s.since).as_micros() as u64;
            add(V_STOOD, 1);
            add(V_STOOD_US, us);
            add(V_KIND + s.kind, 1);
            add(V_KIND_US + s.kind, us);
            let e = match end {
                _ if !in_memory => E_FLIGHT,
                END_TIMEOUT => E_TIMEOUT,
                END_POLLED => E_POLLED,
                _ => E_WOKEN,
            };
            add(V_END + e, 1);
            add(V_END_US + e, us);
            add(V_GREW, u64::from(next > s.next));
        } else if ready.is_none() {
            let kind = if crate::host::late() && crate::host::late_met_known(&wait).is_none() {
                K_UNSURE
            } else if in_line(&wait) {
                K_LINE
            } else if translating {
                K_LISTS
            } else {
                K_NONE
            };
            match at {
                Some(at) => stands[at].kind = kind,
                None => stands.push(Stand { number, since: now, next, wait, kind }),
            }
        }
    }
}

/// The line stands: whether it polls ([`on`] 2 and it stood at a value that
/// nothing known writes, or that lists being translated may write).
pub(super) fn poll_begin() -> bool {
    if on() < 2 {
        return false;
    }
    let waits: Vec<ValueWait> =
        stands().iter().filter(|s| s.kind == K_NONE || s.kind == K_LISTS).map(|s| s.wait).collect();
    let any = !waits.is_empty();
    POLLED.with_borrow_mut(|p| *p = waits);
    any
}

/// Whether a value polled is met in memory now.
pub(super) fn poll() -> bool {
    POLLED.with_borrow(|p| p.iter().any(ValueWait::met))
}

/// A poll of `spent` ended `end`.
pub(super) fn polled(spent: Duration, end: u8) {
    add(V_POLLS, 1);
    add(V_POLL_US, spent.as_micros() as u64);
    add(V_POLL_MET, u64::from(end == END_POLLED));
}

/// A value wait behind a submission was `met` when the submission would take
/// what follows along.
pub(super) fn joined(met: bool) {
    if on() > 0 {
        add(if met { V_JOIN_MET } else { V_JOIN_NOT }, 1);
    }
}

/// For the frame-rate line.
pub(super) fn line(frames: f64) {
    if on() == 0 {
        return;
    }
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Relaxed) as f64).collect();
    let n = |i: usize| s[i] / frames;
    let ms = |i: usize| s[i] / 1000.0 / frames;
    let kind = |k: usize| (n(V_KIND + k), ms(V_KIND_US + k));
    let end = |e: usize| (n(V_END + e), ms(V_END_US + e));
    let [none, lists, line, unsure] = [K_NONE, K_LISTS, K_LINE, K_UNSURE].map(kind);
    let [timeout, woken, polled, flight, gone] = [E_TIMEOUT, E_WOKEN, E_POLLED, E_FLIGHT, E_GONE].map(end);
    tracing::info!(
        "memory-value waits per frame (VICTORY_VALUE_WAITS={}): {:.1} went as heads of their queue, {:.1} met at once ({:.1} \
         in memory, {:.1} passed to the card behind a flight in the air that writes them), {:.1} after the line stood at them \
         {:.2} ms; stood at by what could write them: nothing known (the title's CPU, or a submission not made yet) {:.2} \
         ({:.2} ms), lists being translated {:.2} ({:.2} ms), a submission further on in the line {:.2} ({:.2} ms), flights \
         in ways not known (settled) {:.2} ({:.2} ms); ended by: memory at a look after the timeout (the title's CPU, seen \
         late) {:.2} ({:.2} ms), memory at a woken look {:.2} ({:.2} ms), memory at a poll {:.2} ({:.2} ms), a flight sent \
         meanwhile writes it {:.2} ({:.2} ms), gone unmet {:.2} ({:.2} ms); the line grew while they stood {:.2}; behind a \
         submission taking what follows along: {:.1} met, {:.2} not; polls (=2, VICTORY_VALUE_POLL_US={}) {:.2}, {:.2} found \
         a value met, {:.2} ms polling",
        on(),
        n(V_HEADS),
        n(V_ONCE_MEMORY) + n(V_ONCE_FLIGHT),
        n(V_ONCE_MEMORY),
        n(V_ONCE_FLIGHT),
        n(V_STOOD),
        ms(V_STOOD_US),
        none.0,
        none.1,
        lists.0,
        lists.1,
        line.0,
        line.1,
        unsure.0,
        unsure.1,
        timeout.0,
        timeout.1,
        woken.0,
        woken.1,
        polled.0,
        polled.1,
        flight.0,
        flight.1,
        gone.0,
        gone.1,
        n(V_GREW),
        n(V_JOIN_MET),
        n(V_JOIN_NOT),
        poll_most().as_micros(),
        n(V_POLLS),
        n(V_POLL_MET),
        ms(V_POLL_US),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A value the line stood at, nothing known writing it, then met in memory
    /// at the look after a timeout: one stand, of the title's CPU, ended late,
    /// with the line grown meanwhile. A head met at its first look stood for
    /// nothing; one gone from the heads unmet is counted gone.
    #[test]
    fn stands_at_values_are_counted_by_writer_and_end() {
        let memory = Box::new(std::sync::atomic::AtomicU32::new(0));
        let wait = ValueWait::of(std::ptr::from_ref(&*memory) as u64, 3, 1);
        let before: Vec<u64> = STATS.iter().map(|s| s.load(Relaxed)).collect();
        let delta = |i: usize| STATS[i].load(Relaxed) - before[i];
        looked(&[7, 5], &[(5, wait)], None, END_WOKEN, 10, false, |_| false);
        memory.store(1, Relaxed);
        looked(&[7, 5], &[(5, wait)], Some(5), END_TIMEOUT, 12, false, |_| false);
        assert_eq!(delta(V_HEADS), 1);
        assert_eq!(delta(V_STOOD), 1);
        assert_eq!(delta(V_KIND + K_NONE), 1);
        assert_eq!(delta(V_END + E_TIMEOUT), 1);
        assert_eq!(delta(V_GREW), 1);
        // Met at once.
        looked(&[8], &[(8, wait)], Some(8), END_WOKEN, 12, false, |_| false);
        assert_eq!(delta(V_ONCE_MEMORY), 1);
        // Written by a submission in the line, then gone unmet.
        let unmet = ValueWait::of(std::ptr::from_ref(&*memory) as u64, 3, 2);
        looked(&[9], &[(9, unmet)], None, END_WOKEN, 13, true, |_| true);
        assert_eq!(stands().iter().find(|s| s.number == 9).map(|s| s.kind), Some(K_LINE));
        looked(&[11], &[], Some(11), END_WOKEN, 14, false, |_| false);
        assert_eq!(delta(V_END + E_GONE), 1);
        assert!(stands().is_empty());
    }
}
