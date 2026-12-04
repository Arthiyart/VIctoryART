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
//! # The guarding ahead
//!
//! `VICTORY_PIPE_GUARD` (off by default): the view memory the next
//! submissions in the line refresh guarded on the asking thread while this
//! one's steps are done ([`guard_next`]); what each submission may run beside
//! the next one's preparation, and why only this: see the switch.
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
/// waits it uses): by `VICTORY_PIPE_ASK` or by `VICTORY_ASK_LEAD`.
pub(super) fn on() -> bool {
    (mode() > 0 || lead() > 0) && crate::watch::first()
}

/// `VICTORY_ASK_LEAD=<n>` (off by default; with `VICTORY_ASK_FIRST`): the
/// askings of the next `n` submissions in the line (1 to 4; any other value
/// not 0: 1) are begun on the asking thread once this submission's refreshes
/// ahead are done ([`begin_lead`]), beside its steps, preludes, fills, copies
/// in the card's memory and sending; not, as with `VICTORY_PIPE_ASK`, once
/// its asking and guarding are done ([`begin`]), beside its refreshes. It
/// takes the place of `VICTORY_PIPE_ASK` (whose begin is then skipped) and of
/// `VICTORY_PIPE_ASK_DEPTH`; `VICTORY_PIPE_ASK=2` still makes the install
/// strict.
///
/// Why: the line thread waits 2.1-3.3 ms a frame (14-16 waits) for the
/// asking `VICTORY_ASK_FIRST` begins as the submission starts (t56-base-3:
/// 4.0 ms running a frame on the asking thread, 2.3 ms of it 85 kernel
/// askings over ~400 MB, finding only 130-260 pages written): a fixed-length
/// dependency begun a few hundred microseconds before it is needed, so any
/// saving in front of it became waiting on it. `VICTORY_PIPE_ASK` began it a
/// whole submission earlier and cut the wait from 5.9 to 2.2 ms, but its
/// askings then ran beside the refreshes ahead (12.4 -> 15.8 ms, old run):
/// the asking spreads its runs over the landing pool (`VICTORY_ASK_SPREAD`)
/// and holds the pages it asks about, while the refreshes copy on the wide
/// pool. Begun after the refreshes ahead instead, it has the rest of this
/// submission (steps 3.8, copies in the card's memory 2.1, preludes, fills:
/// ~6.5 ms a frame) and the next one's start (steps given to the card 1.7,
/// gathering 1.7) to run in: ~10 ms a frame of the line's own work for some
/// 4 ms of asking, never beside the refresh copies of the submission being
/// prepared. Offline (`crate::watch::ask_bench`): an asking beside 8
/// copying threads ran 2.4x slower and slowed the copies 7% (4.5-15% with 4
/// copiers, by the pages it found and reset).
///
/// Why it is exact: only when the asking is begun moves, and later than
/// with `VICTORY_PIPE_ASK`; how it is made, installed or refused is
/// `crate::watch::next`'s, unchanged: the submission was in the line (the
/// title submitted it) before its asking was begun, so what the title wrote
/// for it is seen; what the title writes after is seen by the next asking;
/// our writes while it is pending are noted after it; an untold write or a
/// settle of flights since refuses it and the submission asks whole; a wait
/// for flights makes the asking again whole; what it does not hold (the list
/// of steps done on the card, parts joined along) is asked where the
/// submission asked ([`crate::watch::ask_more`]). Lists still being
/// translated end the look into the line ([`crate::queue::behind_peek`]).
/// Lists the submission joined that were put in the line after its asking
/// was begun are asked whole there, held or not ([`take`]: see
/// `VICTORY_LEAD_COVER`'s "why it is exact", which holds for this too).
fn lead() -> usize {
    static LEAD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *LEAD.get_or_init(|| lead_of(std::env::var("VICTORY_ASK_LEAD").ok().as_deref()))
}

fn lead_of(v: Option<&str>) -> usize {
    match v.map(str::trim) {
        None | Some("" | "0") => 0,
        Some(n) => n.parse::<usize>().unwrap_or(1).clamp(1, 4),
    }
}

/// `VICTORY_LEAD_COVER=<parts>` (off by default; with `VICTORY_ASK_LEAD`,
/// whose begin it changes; `1` or any value not a number: 16 parts, else at
/// most 64): the asking begun ahead is one asking that covers every
/// submission (part) in the line, up to that many (translated ones too, in
/// their lists of ours; one being translated ends the look), not one per
/// entry of the next `n`; and it is begun again, on the asking thread, when
/// the line grows (a submission put in it, lists translated) while the
/// line's thread is past its refreshes ahead and the last look found the
/// line empty or stopped at lists being translated. A submission installs
/// the latest such asking that is made (else the latest), whatever entries
/// it is made of.
///
/// Why: with `VICTORY_ASK_LEAD=1` (t57/t58) 8 of 17.6 submissions a frame
/// found no asking begun for them and fell back to `VICTORY_ASK_FIRST`'s,
/// which the line waited for 6 times a frame for 1.6-1.95 ms, and 4.4
/// askings begun were never used; and the line itself made ~28 more kernel
/// askings a frame than without (0.7-0.9 ms), the `crate::watch::ask_more`
/// of copies whose span the asking begun ahead did not hold whole. The
/// lead was tied to one entry of the line, the first submission the look
/// found: but the line's thread joins several entries into one submission
/// (`VICTORY_JOIN_PARTS`, `VICTORY_JOIN_ACROSS`), takes the first entry
/// that is free to run (not the first in the line: an entry behind a wait
/// of its queue is passed over, and its asking dropped as "older"), cuts
/// one entry into several submissions (`card_steps::cut_for`), and finds
/// the next entry still being translated or not yet put in the line (the
/// title submits the next ones after the line's thread looked: at a frame's
/// start, after a present). The asking of one entry held only that entry's
/// span of each copy: the joined submission's wider span was asked again,
/// whole, on the line. One asking of every part in the line holds the span
/// of any submission the line's thread makes of them, whichever it takes
/// first and however it joins or cuts them; begun again when the line
/// grows, it is there for the first submission of a frame and for one that
/// was not translated yet.
///
/// Why it is exact: what an asking begun ahead answers for a submission is
/// exact for the lists that were in the line before it was begun (the
/// title wrote what they read before it submitted them). Each list is told
/// the number of the line's entry it was put in with (`HostList::lined`,
/// set with the line held) and the asking the number the next entry would
/// get, read with the line held before the asking began ([`Lead`]'s
/// horizon). A submission's lists not known, or put in the line at or after
/// that number, are asked whole where the submission asks (their ranges,
/// held or not: [`crate::watch::ask_more_exact`]); this holds with or
/// without the switch (`VICTORY_ASK_LEAD` and `VICTORY_PIPE_ASK` alone held
/// a range of a list joined after their asking was begun as answered).
/// The rest as before: refused after an untold write or a settle of
/// flights since it was begun, made again whole after a wait for flights,
/// what the asking that stands does not hold asked (with the switch, only
/// the pages it does not hold: what it holds was asked after every list it
/// answers for was in the line). A late look runs only while the line's
/// thread is past its refreshes ahead (between them and the next
/// submission's start), so an asking ahead is still never begun beside the
/// refresh copies of the submission being prepared; a look that comes after
/// the next submission started begins nothing.
fn cover() -> usize {
    static COVER: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *COVER.get_or_init(|| if lead() > 0 { cover_of(std::env::var("VICTORY_LEAD_COVER").ok().as_deref()) } else { 0 })
}

fn cover_of(v: Option<&str>) -> usize {
    match v.map(str::trim) {
        None | Some("" | "0") => 0,
        Some("1") => 16,
        Some(n) => n.parse::<usize>().map_or(16, |n| n.clamp(1, 64)),
    }
}

/// The line's thread is past this submission's refreshes ahead, and the
/// next one has not started ([`begin_lead`] .. [`take`]).
static PAST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// `VICTORY_LEAD_COVER`: the last look did not see the whole line (empty,
/// or it stopped at lists being translated): its growth looks again.
static WANT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Late looks begun since the last submission started (at most [`LATE_MOST`]).
static LATE_LOOKS: AtomicU64 = AtomicU64::new(0);
const LATE_MOST: u64 = 3;
/// The entry the last submission that took was of, plus one.
static LAST_RUNNING: AtomicU64 = AtomicU64::new(0);
/// What the last look found (a `W_` place), since the last take.
static LOOKED: AtomicUsize = AtomicUsize::new(W_NONE);
const W_NONE: usize = 0;
const W_BEGUN: usize = 1;
const W_EMPTY: usize = 2;
const W_TRANSLATING: usize = 3;
const W_KNOWN: usize = 4;

/// `VICTORY_LEAD_COVER`'s askings begun, oldest first.
static LEADS: Mutex<Vec<Lead>> = Mutex::new(Vec::new());

/// An asking begun ahead of every part in the line.
struct Lead {
    next: crate::watch::NextAsking,
    at: std::time::Instant,
    /// The number the next entry put in the line would get when it was
    /// looked at (every list it answers for was put in before).
    horizon: u64,
    settles: u64,
    /// Its look stopped at lists being translated.
    translating: bool,
}

/// The parts' spans kept while they are in the line, by (entry, first list).
type Kept = std::collections::HashMap<(u64, usize), Vec<(usize, super::sub_spans::Span)>>;
static SPANS: Mutex<Option<Kept>> = Mutex::new(None);

/// The line grew (a submission put in it, lists translated): with
/// `VICTORY_LEAD_COVER`, while the line's thread is past its refreshes
/// ahead and the last look did not see the whole line, a look begun on the
/// asking thread. Cheap when not.
pub(crate) fn line_grew() {
    if !PAST.load(Relaxed) || !WANT.load(Relaxed) || cover() == 0 || !on() {
        return;
    }
    if !WANT.swap(false, Relaxed) {
        return;
    }
    if LATE_LOOKS.fetch_add(1, Relaxed) >= LATE_MOST {
        return;
    }
    C[LATE_ASKED].fetch_add(1, Relaxed);
    crate::watch::on_asker(Box::new(|| {
        // (The next submission started meanwhile: nothing begun beside its
        // refreshes.)
        if !PAST.load(std::sync::atomic::Ordering::Acquire) {
            C[LATE_GONE].fetch_add(1, Relaxed);
            return;
        }
        let _ = std::panic::catch_unwind(|| begin_cover(true));
    }));
}

/// `VICTORY_LEAD_COVER`: one asking of every part in the line begun, if the
/// line holds any not covered by the latest; whether one was.
fn begin_cover(late: bool) -> bool {
    let started = std::time::Instant::now();
    let settles = SETTLES.load(Relaxed);
    let mut kept = SPANS.lock().unwrap_or_else(|e| e.into_inner());
    let mut old = kept.take().unwrap_or_default();
    let mut now: Kept = Kept::default();
    let looked = crate::queue::behind_peek_cover(cover(), &mut |number, runs| {
        let key = (number, std::ptr::from_ref(runs[0]) as usize);
        let spans = old.remove(&key).unwrap_or_else(|| super::asked_spans(runs));
        now.insert(key, spans);
    });
    let ranges = super::asked_of_spans(now.values().map(Vec::as_slice));
    *kept = Some(now);
    drop(kept);
    C[PEEK_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    C[PEEKS].fetch_add(1, Relaxed);
    let Some(looked) = looked else {
        return false;
    };
    if looked.translating || looked.parts == 0 {
        WANT.store(true, Relaxed);
    }
    if looked.parts == 0 {
        LOOKED.store(if looked.translating { W_TRANSLATING } else { W_EMPTY }, Relaxed);
        return false;
    }
    let mut leads = LEADS.lock().unwrap_or_else(|e| e.into_inner());
    // (Nothing put in the line since the latest, and it saw all of it.)
    if leads.last().is_some_and(|l| l.horizon == looked.horizon && !l.translating) {
        LOOKED.store(W_KNOWN, Relaxed);
        return false;
    }
    LOOKED.store(W_BEGUN, Relaxed);
    C[BEGUN].fetch_add(1, Relaxed);
    C[COVERED_PARTS].fetch_add(looked.parts as u64, Relaxed);
    if late {
        C[LATE_BEGUN].fetch_add(1, Relaxed);
    }
    leads.push(Lead { next: crate::watch::ask_next(ranges), at: std::time::Instant::now(), horizon: looked.horizon, settles, translating: looked.translating });
    // (At most a few kept: the oldest go.)
    if leads.len() > 3 {
        let gone = leads.len() - 3;
        C[UNUSED].fetch_add(gone as u64, Relaxed);
        C[U_SUPERSEDED].fetch_add(gone as u64, Relaxed);
        leads.drain(..gone);
    }
    true
}

/// `VICTORY_LEAD_COVER`: the latest asking begun that is made, else the
/// latest; those begun before it let go, those after kept.
fn take_cover() -> Option<Lead> {
    let mut leads = LEADS.lock().unwrap_or_else(|e| e.into_inner());
    if leads.is_empty() {
        return None;
    }
    let at = leads.iter().rposition(|l| l.next.made()).unwrap_or(leads.len() - 1);
    let taken = leads.remove(at);
    if at > 0 {
        C[UNUSED].fetch_add(at as u64, Relaxed);
        C[U_SUPERSEDED].fetch_add(at as u64, Relaxed);
        leads.drain(..at);
    }
    Some(taken)
}

/// How many submissions of the line are asked about ahead.
fn depth() -> usize {
    if lead() > 0 {
        return lead();
    }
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
static AHEAD: Mutex<Vec<(u64, Begun, u64)>> = Mutex::new(Vec::new());

/// An asking begun ahead: when, and how many entries of the line ahead of
/// the one the line's thread was doing.
struct Begun {
    next: crate::watch::NextAsking,
    at: std::time::Instant,
    entries: u64,
    /// The number the next entry put in the line would get, read before it
    /// was begun ([`Lead::horizon`]).
    horizon: u64,
}

/// Counters since the last line.
static C: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];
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
/// Of the askings installed: ns from begun to needed (the install), and the
/// entries of the line they were begun ahead (`VICTORY_ASK_LEAD`'s line).
const LEAD_NS: usize = 15;
const LEAD_ENTRIES: usize = 16;
const INSTALLS: usize = 17;
/// Submissions that found none, by why: a later piece of an entry cut into
/// several submissions; askings begun but none for its entry (not with
/// `VICTORY_LEAD_COVER`); no look since the last submission started; the
/// last look found the line empty; it stopped at lists being translated;
/// it found only entries begun already.
const N_PIECE: usize = 18;
const N_OTHER: usize = 19;
const N_UNLOOKED: usize = 20;
const N_EMPTY: usize = 21;
const N_TRANSLATING: usize = 22;
const N_KNOWN: usize = 23;
/// Askings not used, by why: their entry ran before (or with) another, or
/// is still in the line behind a wait; a second asking of one entry number
/// (parts of one submission share it); a later asking took their place
/// (`VICTORY_LEAD_COVER`).
const U_OLDER: usize = 24;
const U_TWICE: usize = 25;
const U_SUPERSEDED: usize = 26;
/// `VICTORY_LEAD_COVER`: late looks asked for, those that came after the
/// next submission started, askings they began; the parts in the line the
/// askings begun covered.
const LATE_ASKED: usize = 27;
const LATE_GONE: usize = 28;
const LATE_BEGUN: usize = 29;
const COVERED_PARTS: usize = 30;
/// Of the submissions that installed one: those with lists put in the line
/// after it was begun, and those lists (asked whole on the line).
const FRESH_SUBS: usize = 31;
const FRESH_LISTS: usize = 32;
const LISTS: usize = 33;
/// The line's askings by the way each submission asked ([`asked`]): count,
/// ns in all, ns of it after the asking ahead or begun first (asking what
/// it does not hold).
const P_LEAD: usize = 34;
const P_REFUSED: usize = 37;
const P_FIRST: usize = 40;
const P_PLAIN: usize = 43;
const COUNTERS: usize = 46;

/// [`asked`]'s ways.
pub(super) const ASKED_LEAD: usize = 0;
pub(super) const ASKED_REFUSED: usize = 1;
pub(super) const ASKED_FIRST: usize = 2;
pub(super) const ASKED_PLAIN: usize = 3;

/// A submission asked the write watch where it does (the line's wait on the
/// asking): by `way` (an `ASKED_` one), `ns` in all, `after_ns` of it
/// asking what the asking ahead or begun first does not hold.
pub(super) fn asked(way: usize, ns: u64, after_ns: u64) {
    if !on() {
        return;
    }
    let at = [P_LEAD, P_REFUSED, P_FIRST, P_PLAIN][way.min(3)];
    C[at].fetch_add(1, Relaxed);
    C[at + 1].fetch_add(ns, Relaxed);
    C[at + 2].fetch_add(after_ns, Relaxed);
}

/// After a submission's own asking and its guards: the askings of the next
/// submissions in the line begun, those not begun yet (not with
/// `VICTORY_ASK_LEAD`: [`begin_lead`]).
pub(super) fn begin() {
    if lead() == 0 {
        begin_now();
    }
}

/// `VICTORY_ASK_LEAD`: after a submission's refreshes ahead (their copies
/// done): the askings of the next submissions in the line begun, those not
/// begun yet.
pub(super) fn begin_lead() {
    if lead() > 0 {
        if cover() > 0 {
            if on() {
                LATE_LOOKS.store(0, Relaxed);
                PAST.store(true, std::sync::atomic::Ordering::Release);
                begin_cover(false);
            }
        } else {
            begin_now();
        }
    }
}

fn begin_now() {
    if !on() {
        return;
    }
    // (Read before the look: every list it finds was put in the line before.)
    let horizon = crate::queue::behind_next();
    let running = crate::queue::behind_running();
    let begun: Vec<u64> = AHEAD.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|a| a.0).collect();
    let started = std::time::Instant::now();
    let mut found: Vec<(u64, Vec<(usize, usize)>)> = Vec::new();
    let mut peeked = 0;
    crate::queue::behind_peek(depth(), &mut |number, runs| {
        peeked += 1;
        if Some(number) != running && !begun.contains(&number) {
            found.push((number, super::asked_ranges(runs)));
        }
    });
    C[PEEK_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    C[PEEKS].fetch_add(1, Relaxed);
    if found.is_empty() {
        LOOKED.store(if peeked == 0 { W_EMPTY } else { W_KNOWN }, Relaxed);
        return;
    }
    LOOKED.store(W_BEGUN, Relaxed);
    let settles = SETTLES.load(Relaxed);
    let mut ahead = AHEAD.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    for (number, ranges) in found {
        C[BEGUN].fetch_add(1, Relaxed);
        let entries = running.map_or(1, |r| number.saturating_sub(r));
        ahead.push((number, Begun { next: crate::watch::ask_next(ranges), at: now, entries, horizon }, settles));
    }
    // (At most a few kept: the oldest go.)
    let most = depth() + 2;
    if ahead.len() > most {
        let gone = ahead.len() - most;
        C[UNUSED].fetch_add(gone as u64, Relaxed);
        C[U_OLDER].fetch_add(gone as u64, Relaxed);
        ahead.drain(..gone);
    }
}

/// An asking begun ahead for the submission now begun.
pub(super) struct Taken {
    next: crate::watch::NextAsking,
    settles: u64,
    at: std::time::Instant,
    entries: u64,
    /// The ranges of the submission's lists that were not in the line
    /// before it was begun: asked whole where the submission asks.
    fresh: Vec<(usize, usize)>,
}

impl Taken {
    /// [`Taken::fresh`], taken out (before [`install`]).
    pub(super) fn fresh(&mut self) -> Vec<(usize, usize)> {
        std::mem::take(&mut self.fresh)
    }
}

/// At a submission's start (of `runs`): the asking begun ahead for it, if
/// there is one (for its entry in the line; with `VICTORY_LEAD_COVER` the
/// latest); those of entries before it are let go.
pub(super) fn take(runs: &[&super::HostList]) -> Option<Taken> {
    if !on() {
        return None;
    }
    // (Each list's entry forgotten whatever comes: it is told again when it
    // is put in the line again.)
    let lined: Vec<Option<u64>> = runs.iter().map(|list| list.take_lined()).collect();
    let running = crate::queue::behind_running()?;
    PAST.store(false, std::sync::atomic::Ordering::Release);
    WANT.store(false, Relaxed);
    let looked = LOOKED.swap(W_NONE, Relaxed);
    let piece = LAST_RUNNING.swap(running + 1, Relaxed) == running + 1;
    let (taken, others) = if cover() > 0 {
        (take_cover().map(|l| (l.next, l.settles, l.at, 0, l.horizon)), false)
    } else {
        let mut ahead = AHEAD.lock().unwrap_or_else(|e| e.into_inner());
        let (taken, unused, twice) = sort_out(&mut ahead, running);
        C[UNUSED].fetch_add(unused as u64, Relaxed);
        C[U_OLDER].fetch_add((unused - twice) as u64, Relaxed);
        C[U_TWICE].fetch_add(twice as u64, Relaxed);
        (taken.map(|(b, settles)| (b.next, settles, b.at, b.entries, b.horizon)), !ahead.is_empty())
    };
    let Some((next, settles, at, entries, horizon)) = taken else {
        C[MISSED].fetch_add(1, Relaxed);
        C[if piece {
            N_PIECE
        } else if others {
            N_OTHER
        } else {
            match looked {
                W_EMPTY => N_EMPTY,
                W_TRANSLATING => N_TRANSLATING,
                W_KNOWN | W_BEGUN => N_KNOWN,
                _ => N_UNLOOKED,
            }
        }]
        .fetch_add(1, Relaxed);
        return None;
    };
    let fresh_lists: Vec<&super::HostList> =
        runs.iter().zip(&lined).filter(|(_, n)| n.is_none_or(|n| n >= horizon)).map(|(list, _)| *list).collect();
    C[LISTS].fetch_add(runs.len() as u64, Relaxed);
    let fresh = if fresh_lists.is_empty() {
        Vec::new()
    } else {
        C[FRESH_SUBS].fetch_add(1, Relaxed);
        C[FRESH_LISTS].fetch_add(fresh_lists.len() as u64, Relaxed);
        super::asked_ranges(&fresh_lists)
    };
    Some(Taken { next, settles, at, entries, fresh })
}

/// Where the submission asked, after its asking ahead stood: what of
/// `ranges` it does not hold asked, and `fresh` ([`Taken::fresh`]) whole.
pub(super) fn ask_after(ranges: &[(usize, usize)], fresh: &[(usize, usize)]) {
    if cover() > 0 || !fresh.is_empty() {
        crate::watch::ask_more_exact(ranges, fresh);
    } else {
        crate::watch::ask_more(ranges);
    }
}

/// Of the askings begun ahead (by entry number), the one of entry `running`
/// taken out; those of entries after it kept, in order; those before let go
/// (how many).
fn sort_out<T>(ahead: &mut Vec<(u64, T, u64)>, running: u64) -> (Option<(T, u64)>, usize, usize) {
    let mut taken = None;
    let mut unused = 0;
    let mut twice = 0;
    let mut kept = Vec::with_capacity(ahead.len());
    for (number, next, settles) in ahead.drain(..) {
        if number == running && taken.is_none() {
            taken = Some((next, settles));
        } else if number > running {
            kept.push((number, next, settles));
        } else {
            unused += 1;
            twice += usize::from(number == running);
        }
    }
    *ahead = kept;
    (taken, unused, twice)
}

/// Where the submission asked: the asking begun ahead made its standing one,
/// if nothing came between that it does not hold. `false`: nothing stands
/// from it, and the submission asks whole.
pub(super) fn install(taken: Taken) -> bool {
    C[INSTALLS].fetch_add(1, Relaxed);
    C[LEAD_NS].fetch_add(taken.at.elapsed().as_nanos() as u64, Relaxed);
    C[LEAD_ENTRIES].fetch_add(taken.entries, Relaxed);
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

// The guarding ahead.

/// `VICTORY_PIPE_GUARD` (off by default; with `VICTORY_ASK_FIRST`, whose
/// thread it uses, and the guarding in one go on the submitting thread, i.e.
/// without `VICTORY_GUARD_EARLY` and `VICTORY_GUARD_BESIDE`): the view memory
/// the next submissions in the line refresh is guarded ahead
/// ([`crate::watch::guard_ahead`]) on the asking thread, while this
/// submission's steps are done; each submission still guards its own in one
/// go where it did, and finds published what was guarded ahead and not
/// written since. `1`: begun once this submission's refreshes ahead are done
/// (beside its steps, fills, copies in the card's memory and sending); `2`:
/// begun once its own guarding is done (beside its refreshes ahead too).
/// `VICTORY_PIPE_GUARD_DEPTH` (2 by default, at most 4): how many
/// submissions of the line (the title's, before they are joined) are looked
/// at.
///
/// Why: "guarding view memory ahead: blocks guarded" is some 3 ms a frame of
/// the submitting thread (t49 runs: 3.0 to 3.2 ms, 255 to 272 protection
/// changes of view memory, 2.3 to 2.5 ms of them in the kernel) and nothing
/// of the submission itself waits for it but its refreshes. The asking
/// thread is idle then: this submission's asking is made, the next one's is
/// not begun yet (the guarding goes before it on the same thread, so the two
/// are never in the kernel side by side, which is what made
/// `VICTORY_GUARD_EARLY` lose).
///
/// Why it is exact: it changes nothing of what a submission sees, only when
/// the guards are put. [`crate::watch::guard_ahead`] notes what was written
/// of a range in the journal, then publishes it, with the range held while
/// it does ([`crate::watch::Askings`]); a block written after that (a
/// fault, a landing, our own write, a remap) is not published any more, and
/// the submission that refreshes it guards it again, in its own guarding in
/// one go (still made, with the ranges of its own lists as they are then:
/// the given refreshes and the list of steps done on the card too) or in
/// the refresh itself ([`crate::watch::writes`]), as for anything written
/// after its guarding today. A range guarded ahead that no submission ends
/// up refreshing (the line joined otherwise, a copy no longer guarded) is
/// guarded memory like any other: its writes fault and are noted. The
/// guarding is thread-safe as it is (faults on the title's threads, and
/// `VICTORY_GUARD_EARLY`, guard beside the submitting thread). The lists
/// looked at are those still in the line, read with it held, which nobody
/// takes out meanwhile ([`crate::queue::behind_peek_still`]). The submitting
/// thread waits for the guarding ahead before its own (so the same blocks
/// are not guarded twice side by side). `VICTORY_REFRESH_CHECK=1` (on in
/// `Play-VIctory.cmd`) compares refreshed copies with title memory: its
/// "differing" counts must not rise with the switch.
fn guard_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| guard_mode_of(std::env::var("VICTORY_PIPE_GUARD").ok().as_deref()))
}

fn guard_mode_of(v: Option<&str>) -> u8 {
    match v.map(str::trim) {
        None | Some("" | "0") => 0,
        Some("2") => 2,
        Some(_) => 1,
    }
}

/// Whether the guarding ahead is on, and where it can be.
pub(super) fn guard_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| guard_mode() > 0 && crate::watch::first() && !crate::watch::guard_early() && super::beside::guard_mode() == 0)
}

/// How many submissions of the line the guarding ahead looks at.
fn guard_depth() -> usize {
    static DEPTH: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *DEPTH.get_or_init(|| depth_of(std::env::var("VICTORY_PIPE_GUARD_DEPTH").ok().as_deref()))
}

/// A guarding ahead: done (however it ended).
struct GuardDone {
    done: std::sync::atomic::AtomicBool,
    lock: Mutex<bool>,
    told: std::sync::Condvar,
}

impl GuardDone {
    fn set(&self) {
        *self.lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.done.store(true, std::sync::atomic::Ordering::Release);
        self.told.notify_all();
    }

    /// Whether it had to wait.
    fn wait(&self) -> bool {
        if self.done.load(std::sync::atomic::Ordering::Acquire) {
            return false;
        }
        let mut done = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        while !*done {
            done = self.told.wait(done).unwrap_or_else(|e| e.into_inner());
        }
        true
    }
}

/// The last guarding ahead begun (those before it were given the same
/// thread before it, and are done when it is).
static GUARD_PENDING: Mutex<Option<std::sync::Arc<GuardDone>>> = Mutex::new(None);

/// Counters of the guarding ahead since the last line.
static G: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
const G_BEGUN: usize = 0;
const G_ENTRIES: usize = 1;
const G_RANGES: usize = 2;
const G_PEEK_NS: usize = 3;
const G_RAN_NS: usize = 4;
const G_QUEUED_NS: usize = 5;
const G_WAITS: usize = 6;
const G_WAIT_NS: usize = 7;
const G_LOOKED: usize = 8;
/// Begun and found nothing in the line to guard.
const G_EMPTY: usize = 9;

/// At point `at` of a submission (1: its refreshes ahead done; 2: its own
/// guarding done): with the switch's value `at`, the guarding of the view
/// memory the next submissions in the line refresh begun on the asking
/// thread.
pub(super) fn guard_next(at: u8) {
    if guard_mode() != at || !guard_on() {
        return;
    }
    let done = std::sync::Arc::new(GuardDone { done: std::sync::atomic::AtomicBool::new(false), lock: Mutex::new(false), told: std::sync::Condvar::new() });
    *GUARD_PENDING.lock().unwrap_or_else(|e| e.into_inner()) = Some(done.clone());
    G[G_BEGUN].fetch_add(1, Relaxed);
    let begun = std::time::Instant::now();
    crate::watch::on_asker(Box::new(move || {
        let started = std::time::Instant::now();
        G[G_QUEUED_NS].fetch_add(started.duration_since(begun).as_nanos() as u64, Relaxed);
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // (The entry the line's thread does now is not in the line.)
            let running = crate::queue::behind_running();
            let mut ranges: Vec<(usize, usize)> = Vec::new();
            let mut entries = 0u64;
            crate::queue::behind_peek_still(guard_depth(), &mut |number, runs| {
                if Some(number) != running {
                    ranges.extend(super::guarded_refreshes(runs));
                    entries += 1;
                }
            });
            G[G_PEEK_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
            G[G_ENTRIES].fetch_add(entries, Relaxed);
            G[G_RANGES].fetch_add(ranges.len() as u64, Relaxed);
            if ranges.is_empty() {
                G[G_EMPTY].fetch_add(1, Relaxed);
            } else {
                crate::watch::guard_ahead(&ranges);
            }
        }));
        G[G_RAN_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        done.set();
    }));
}

/// Before a submission guards its own view memory in one go: the guarding
/// ahead begun last, waited for.
pub(super) fn guard_wait() {
    if !guard_on() {
        return;
    }
    let pending = GUARD_PENDING.lock().unwrap_or_else(|e| e.into_inner()).take();
    G[G_LOOKED].fetch_add(1, Relaxed);
    if let Some(done) = pending {
        let began = std::time::Instant::now();
        if done.wait() {
            G[G_WAITS].fetch_add(1, Relaxed);
            G[G_WAIT_NS].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
        }
    }
}

fn guard_text(g: &[f64], frames: f64, mode: u8, depth: usize) -> String {
    let per = |i: usize| g[i] / frames;
    let ms = |i: usize| g[i] / 1e6 / frames;
    format!(
        "the next submissions' view memory guarded ahead per frame (VICTORY_PIPE_GUARD={mode}, depth {depth}): {:.1} begun, {:.1} submissions of the line \
         looked at, {:.0} ranges, {:.1} found none; on the asking thread {:.2} ms queued, {:.2} ms running ({:.2} of it looking with the line held); \
         the submissions' own guarding waited for it {:.1} times of {:.1}, {:.2} ms",
        per(G_BEGUN),
        per(G_ENTRIES),
        per(G_RANGES),
        per(G_EMPTY),
        ms(G_QUEUED_NS),
        ms(G_RAN_NS),
        ms(G_PEEK_NS),
        per(G_WAITS),
        per(G_LOOKED),
        ms(G_WAIT_NS),
    )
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
const WORKERS: usize = 16;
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
    /// `VICTORY_CPU_CLOCK`: the piece on a processor too.
    _cpu: Option<crate::cpuclock::Piece>,
}

impl Timer {
    /// `None` with the clock off. `worker`: the wide pool's thread number.
    pub(crate) fn begin(kind: usize, worker: Option<usize>) -> Option<Timer> {
        if !clocked() {
            return None;
        }
        let (slow, core) = crate::cores::now();
        let shared = core.is_some_and(|c| ON_CORE[c as usize % 64].fetch_add(1, Relaxed) > 0);
        // (The submitting thread's pieces: `crate::cpuclock` times its entries.)
        let cpu = match kind {
            WIDE => crate::cpuclock::Piece::begin(crate::cpuclock::WIDE),
            ASKER => crate::cpuclock::Piece::begin(crate::cpuclock::ASK),
            LAND => crate::cpuclock::Piece::begin(crate::cpuclock::LAND),
            _ => None,
        };
        Some(Timer { kind, worker, at: std::time::Instant::now(), slow, core, shared, _cpu: cpu })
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
        // (Eight shown at least, as before; more with `VICTORY_WIDE_THREADS`.)
        let shown = crate::shadow::wide_threads().clamp(8, WORKERS);
        let w: Vec<f64> = W.iter().map(|n| n.swap(0, Relaxed) as f64 / 1e6 / frames).take(shown).collect();
        let q = QUEUE.each_ref().map(|n| n.swap(0, Relaxed) as f64);
        tracing::info!("{}", threads_text(&t, &w, q, frames));
    }
    let c: Vec<f64> = C.iter().map(|n| n.swap(0, Relaxed) as f64).collect();
    if on() {
        tracing::info!("{}", ahead_text(&c, frames, mode(), depth(), lead()));
        tracing::info!("{}", ways_text(&c, frames, cover()));
    }
    let g: Vec<f64> = G.iter().map(|n| n.swap(0, Relaxed) as f64).collect();
    if guard_on() {
        tracing::info!("{}", guard_text(&g, frames, guard_mode(), guard_depth()));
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

fn ahead_text(c: &[f64], frames: f64, mode: u8, depth: usize, lead: usize) -> String {
    let per = |i: usize| c[i] / frames;
    let ms = |i: usize| c[i] / 1e6 / frames;
    let each = |i: usize| if c[INSTALLS] > 0.0 { c[i] / c[INSTALLS] } else { 0.0 };
    let switch = if lead > 0 { format!("VICTORY_ASK_LEAD={lead}, begun after the refreshes ahead") } else { format!("VICTORY_PIPE_ASK={mode}, depth {depth}") };
    format!(
        "the next submissions' askings made ahead per frame ({switch}): {:.1} begun, {:.1} stood \
         ({:.1} of them made before they were needed), refused: {:.1} an untold write since, {:.1} a settle of flights since, {:.1} a landing since; \
         {:.1} found nothing to ask; {:.1} not used ({:.1} of them never begun); {:.1} submissions had none; {:.2} ms waited for at the \
         submissions' askings (the line's wait on the asking), {:.2} ms queued, {:.2} ms running on the asking thread; begun {:.2} ms and \
         {:.2} entries of the line ahead of their need on average ({:.1} installs); the line held {:.3} ms in {:.1} looks; \
         the submissions that had none: {:.1} a later piece of an entry cut apart, {:.1} askings begun but not for its entry, \
         {:.1} no look since the submission before started, {:.1} the look found the line empty, {:.1} it stopped at lists being translated, \
         {:.1} it found only entries begun already; not used: {:.1} their entry ran before or with another (or waits behind), \
         {:.1} a second one of an entry, {:.1} a later one took their place; of the installs {:.1} had lists put in the line after \
         it was begun ({:.1} lists of {:.1}, asked whole on the line)",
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
        each(LEAD_NS) / 1e6,
        each(LEAD_ENTRIES),
        per(INSTALLS),
        ms(PEEK_NS),
        per(PEEKS),
        per(N_PIECE),
        per(N_OTHER),
        per(N_UNLOOKED),
        per(N_EMPTY),
        per(N_TRANSLATING),
        per(N_KNOWN),
        per(U_OLDER),
        per(U_TWICE),
        per(U_SUPERSEDED),
        per(FRESH_SUBS),
        per(FRESH_LISTS),
        per(LISTS),
    )
}

fn ways_text(c: &[f64], frames: f64, cover: usize) -> String {
    let per = |i: usize| c[i] / frames;
    let ms = |i: usize| c[i] / 1e6 / frames;
    let all_n = per(P_LEAD) + per(P_REFUSED) + per(P_FIRST) + per(P_PLAIN);
    let all_ms = ms(P_LEAD + 1) + ms(P_REFUSED + 1) + ms(P_FIRST + 1) + ms(P_PLAIN + 1);
    let after_ms = ms(P_LEAD + 2) + ms(P_FIRST + 2);
    let switch = if cover > 0 { format!("VICTORY_LEAD_COVER={cover}") } else { "VICTORY_LEAD_COVER off".to_string() };
    format!(
        "the line's wait on the asking per frame ({switch}): {all_n:.1} submissions {all_ms:.2} ms in all ({after_ms:.2} of it asking \
         what the asking ahead or begun first did not hold); an asking ahead stood {:.1} {:.2} ms ({:.2} after it), refused or made again \
         whole {:.1} {:.2} ms, begun first (VICTORY_ASK_FIRST) {:.1} {:.2} ms ({:.2} after it), asked there and then {:.1} {:.2} ms; \
         looks begun late as the line grew {:.1} ({:.1} after the next submission started), {:.1} askings begun by them, \
         {:.1} parts of the line covered per asking begun",
        per(P_LEAD),
        ms(P_LEAD + 1),
        ms(P_LEAD + 2),
        per(P_REFUSED),
        ms(P_REFUSED + 1),
        per(P_FIRST),
        ms(P_FIRST + 1),
        ms(P_FIRST + 2),
        per(P_PLAIN),
        ms(P_PLAIN + 1),
        per(LATE_ASKED),
        per(LATE_GONE),
        per(LATE_BEGUN),
        if c[BEGUN] > 0.0 { c[COVERED_PARTS] / c[BEGUN] } else { 0.0 },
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
        assert_eq!(lead_of(None), 0);
        assert_eq!(lead_of(Some(" 0 ")), 0);
        assert_eq!(lead_of(Some("1")), 1);
        assert_eq!(lead_of(Some("2")), 2);
        assert_eq!(lead_of(Some("9")), 4);
        assert_eq!(lead_of(Some("on")), 1);
        assert_eq!(cover_of(None), 0);
        assert_eq!(cover_of(Some("0")), 0);
        assert_eq!(cover_of(Some("1")), 16);
        assert_eq!(cover_of(Some("on")), 16);
        assert_eq!(cover_of(Some(" 6 ")), 6);
        assert_eq!(cover_of(Some("999")), 64);
        assert_eq!(guard_mode_of(None), 0);
        assert_eq!(guard_mode_of(Some("0")), 0);
        assert_eq!(guard_mode_of(Some("1")), 1);
        assert_eq!(guard_mode_of(Some(" 2")), 2);
        assert_eq!(guard_mode_of(Some("on")), 1);
    }

    #[test]
    fn the_guard_line_says_per_frame() {
        let mut g = [0.0; 10];
        g[G_BEGUN] = 38.0;
        g[G_ENTRIES] = 70.0;
        g[G_WAITS] = 4.0;
        g[G_LOOKED] = 38.0;
        g[G_WAIT_NS] = 1e6;
        g[G_RAN_NS] = 6e6;
        let line = guard_text(&g, 2.0, 1, 2);
        assert!(line.contains("(VICTORY_PIPE_GUARD=1, depth 2): 19.0 begun, 35.0 submissions"), "{line}");
        assert!(line.contains("3.00 ms running"), "{line}");
        assert!(line.contains("waited for it 2.0 times of 19.0, 0.50 ms"), "{line}");
    }

    /// Offline microbenchmark (ignored; `cargo test --release -p victory-gpu
    /// pipe_guard_bench -- --ignored --nocapture --test-threads=1`): what a
    /// frame's guarding (`BENCH_BLOCKS`, 270 by default, 64 KiB blocks made
    /// read-only, each with a page written since) costs on its own, beside a
    /// thread asking the write watch with reset over 256 MiB (as the asking
    /// thread does), and beside a thread copying plain memory (as the
    /// submitting thread's steps and copies in the card's memory do), and
    /// what the guarding costs that copying thread. The question
    /// `VICTORY_PIPE_GUARD` asks: whether the guarding can run beside the
    /// steps for free, and why it must not run beside the asking.
    #[test]
    #[ignore]
    fn pipe_guard_bench() {
        use std::sync::atomic::AtomicBool;
        use std::sync::Arc;
        use windows_sys::Win32::System::Memory::{
            GetWriteWatch, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READONLY, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const WRITE_WATCH_FLAG_RESET: u32 = 1;
        const KPAGE: usize = 4096;
        const BLOCK: usize = 64 << 10;
        let knob = |name: &str, or: usize| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(or);
        let blocks = knob("BENCH_BLOCKS", 270);
        let frames = knob("BENCH_FRAMES", 60);
        let alloc = |len: usize, watch: bool| -> usize {
            // SAFETY: a new region of the bench's own.
            let p = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_COMMIT | MEM_RESERVE | if watch { MEM_WRITE_WATCH } else { 0 }, PAGE_READWRITE) } as usize;
            assert_ne!(p, 0);
            // SAFETY: just committed.
            unsafe { std::ptr::write_bytes(p as *mut u8, 1, len) };
            p
        };
        let protect = |at: usize, len: usize, how: u32| {
            let mut old = 0;
            // SAFETY: the bench's own memory.
            assert_ne!(unsafe { VirtualProtect(at as *const _, len, how, &mut old) }, 0);
        };
        // The guarded memory: four times the blocks, every fourth guarded.
        let glen = blocks * 4 * BLOCK;
        let g = alloc(glen, false);
        // One frame's guarding: each block opened and written (as a fault
        // leaves it, not timed), then all made read-only (timed).
        let guard_frame = || -> f64 {
            for b in 0..blocks {
                let at = g + b * 4 * BLOCK;
                protect(at, BLOCK, PAGE_READWRITE);
                // SAFETY: just made writable.
                unsafe { ((at + 5 * KPAGE) as *mut u8).write_volatile(2) };
            }
            let t = std::time::Instant::now();
            for b in 0..blocks {
                protect(g + b * 4 * BLOCK, BLOCK, PAGE_READONLY);
            }
            t.elapsed().as_nanos() as f64 / 1e3
        };
        let median = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        let guarding = |frames: usize| median((0..frames).map(|_| guard_frame()).collect());
        // Beside: a thread doing `work` in a loop until stopped; its rate.
        let beside = |work: Arc<dyn Fn() -> usize + Send + Sync>, with_guard: bool| -> (f64, f64) {
            let stop = Arc::new(AtomicBool::new(false));
            let (s, w) = (stop.clone(), work.clone());
            let t = std::thread::spawn(move || {
                let began = std::time::Instant::now();
                let mut units = 0usize;
                while !s.load(Relaxed) {
                    units += w();
                }
                units as f64 / began.elapsed().as_secs_f64()
            });
            std::thread::sleep(std::time::Duration::from_millis(30));
            let us = if with_guard { guarding(frames) } else {
                std::thread::sleep(std::time::Duration::from_millis(300));
                0.0
            };
            stop.store(true, Relaxed);
            (us, t.join().unwrap())
        };
        // The asking: 256 MiB write-watched, a share of its pages written
        // between askings, asked with reset in 2 MiB pieces.
        let wlen = 256usize << 20;
        let w = alloc(wlen, true);
        let ask: Arc<dyn Fn() -> usize + Send + Sync> = Arc::new(move || {
            let mut found = vec![std::ptr::null_mut::<core::ffi::c_void>(); 512];
            for piece in 0..wlen / (2 << 20) {
                let at = w + piece * (2 << 20);
                // (Some pages written, as the title does.)
                for p in (0..512).step_by(37) {
                    // SAFETY: the bench's own region.
                    unsafe { ((at + p * KPAGE) as *mut u8).write_volatile(3) };
                }
                let (mut count, mut gran) = (512usize, 0u32);
                // SAFETY: the answer buffer holds `count` entries.
                unsafe { GetWriteWatch(WRITE_WATCH_FLAG_RESET, at as *const _, 2 << 20, found.as_mut_ptr(), &mut count, &mut gran) };
            }
            wlen >> 20
        });
        // The copying: 32 MiB of plain memory, over and over.
        let clen = 32usize << 20;
        let (src, dst) = (alloc(clen, false), alloc(clen, false));
        let copy: Arc<dyn Fn() -> usize + Send + Sync> = Arc::new(move || {
            // SAFETY: two regions of the bench's own, apart.
            unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, clen) };
            clen >> 20
        });
        // (`BENCH_BUSY`: other threads of the process kept busy throughout,
        // as a walking frame keeps some 27: a protection made narrower is
        // told to every core that runs one of them.)
        let stop_busy = Arc::new(AtomicBool::new(false));
        let busy: Vec<_> = (0..knob("BENCH_BUSY", 0))
            .map(|_| {
                let s = stop_busy.clone();
                std::thread::spawn(move || {
                    let mut v = vec![0u64; 1 << 16];
                    let mut i = 0usize;
                    while !s.load(Relaxed) {
                        v[i & 0xffff] = v[i & 0xffff].wrapping_add(1);
                        i = i.wrapping_add(4099);
                    }
                    std::hint::black_box(&v);
                })
            })
            .collect();
        let alone = guarding(frames);
        let (_, ask_alone) = beside(ask.clone(), false);
        let (with_ask, ask_with) = beside(ask, true);
        let (_, copy_alone) = beside(copy.clone(), false);
        let (with_copy, copy_with) = beside(copy, true);
        println!(
            "pipe_guard_bench ({} busy): {blocks} blocks of 64 KiB made read-only a frame, median of {frames}: alone {alone:.0} us ({:.2} us each); \
             beside a thread asking the write watch {with_ask:.0} us (that thread {ask_alone:.0} -> {ask_with:.0} MB asked/s); \
             beside a thread copying plain memory {with_copy:.0} us (that thread {:.2} -> {:.2} GB/s)",
            knob("BENCH_BUSY", 0),
            alone / blocks as f64,
            copy_alone / 1024.0,
            copy_with / 1024.0,
        );
        stop_busy.store(true, Relaxed);
        busy.into_iter().for_each(|t| t.join().unwrap());
        for (p, len) in [(g, glen), (w, wlen), (src, clen), (dst, clen)] {
            let _ = len;
            // SAFETY: the bench's own regions, no longer used.
            unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
        }
    }

    /// A guarding ahead that is done is not waited for; one that is not is,
    /// until it is.
    #[test]
    fn a_guarding_ahead_is_waited_for_until_done() {
        let done = std::sync::Arc::new(GuardDone { done: std::sync::atomic::AtomicBool::new(false), lock: Mutex::new(false), told: std::sync::Condvar::new() });
        let other = done.clone();
        let t = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(20));
            other.set();
        });
        assert!(done.wait());
        assert!(!done.wait());
        t.join().unwrap();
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
        let mut c = [0.0; COUNTERS];
        c[BEGUN] = 44.0;
        c[STOOD] = 40.0;
        c[UNTOLD] = 2.0;
        c[WAITED_NS] = 3e6;
        let line = ahead_text(&c, 2.0, 1, 2, 0);
        assert!(line.contains("(VICTORY_PIPE_ASK=1, depth 2): 22.0 begun, 20.0 stood"), "{line}");
        assert!(line.contains("refused: 1.0 an untold write since"), "{line}");
        assert!(line.contains("1.50 ms waited for"), "{line}");
        let mut c = [0.0; COUNTERS];
        c[BEGUN] = 34.0;
        c[INSTALLS] = 32.0;
        c[LEAD_NS] = 32.0 * 1.5e6;
        c[LEAD_ENTRIES] = 32.0;
        c[WAITED_NS] = 0.4e6;
        let line = ahead_text(&c, 2.0, 0, 1, 1);
        assert!(line.contains("(VICTORY_ASK_LEAD=1, begun after the refreshes ahead): 17.0 begun"), "{line}");
        assert!(line.contains("0.20 ms waited for at the submissions' askings (the line's wait on the asking)"), "{line}");
        assert!(line.contains("begun 1.50 ms and 1.00 entries of the line ahead of their need on average (16.0 installs)"), "{line}");
        let mut c = [0.0; COUNTERS];
        c[N_EMPTY] = 4.0;
        c[N_TRANSLATING] = 6.0;
        c[FRESH_SUBS] = 2.0;
        c[FRESH_LISTS] = 3.0;
        c[LISTS] = 40.0;
        let line = ahead_text(&c, 2.0, 0, 1, 1);
        assert!(line.contains("2.0 the look found the line empty, 3.0 it stopped at lists being translated"), "{line}");
        assert!(line.contains("of the installs 1.0 had lists put in the line after it was begun (1.5 lists of 20.0"), "{line}");
        let mut c = [0.0; COUNTERS];
        c[P_LEAD] = 20.0;
        c[P_LEAD + 1] = 2e6;
        c[P_LEAD + 2] = 1e6;
        c[P_FIRST] = 10.0;
        c[P_FIRST + 1] = 4e6;
        c[BEGUN] = 10.0;
        c[COVERED_PARTS] = 50.0;
        let line = ways_text(&c, 2.0, 16);
        assert!(line.contains("(VICTORY_LEAD_COVER=16): 15.0 submissions 3.00 ms in all (0.50 of it"), "{line}");
        assert!(line.contains("an asking ahead stood 10.0 1.00 ms (0.50 after it)"), "{line}");
        assert!(line.contains("begun first (VICTORY_ASK_FIRST) 5.0 2.00 ms"), "{line}");
        assert!(line.contains("5.0 parts of the line covered per asking begun"), "{line}");
    }

    #[test]
    fn a_submission_takes_its_own_asking_and_lets_older_ones_go() {
        let mut ahead = vec![(3, "c", 0), (5, "e", 1), (6, "f", 1), (4, "d", 0)];
        let (taken, unused, twice) = sort_out(&mut ahead, 5);
        assert_eq!(taken, Some(("e", 1)));
        assert_eq!((unused, twice), (2, 0));
        assert_eq!(ahead, vec![(6, "f", 1)]);
        // None for it: the later ones stay.
        let (taken, unused, _) = sort_out(&mut ahead, 2);
        assert_eq!((taken, unused), (None, 0));
        assert_eq!(ahead.len(), 1);
        // Two of one entry (parts share its number): the second is not used.
        let mut ahead = vec![(7, "g", 0), (7, "g2", 0), (8, "h", 0)];
        let (taken, unused, twice) = sort_out(&mut ahead, 7);
        assert_eq!(taken, Some(("g", 0)));
        assert_eq!((unused, twice), (1, 1));
        assert_eq!(ahead, vec![(8, "h", 0)]);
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
