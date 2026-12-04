//! Work the submitting thread does while it waits for the submission's
//! asking begun ahead (`VICTORY_ASK_SHADE=1`; `check`: and made again where
//! it was, compared; off by default).
//!
//! Why: the asking of the write watch is begun on its own thread before the
//! steps given to the card are planned (`VICTORY_ASK_FIRST`, on), and the
//! line's thread then stands at it: 3.4 ms a frame in 15.8 of 17.6
//! submissions (t76-base-3: "waited for 15.8 times 3.40 ms by the submitting
//! thread", the asking running 5.42 ms). Everything the line did before the
//! wait only turned into more wait (measured on the frame's critical path); what
//! it does after the wait is on the line's path. Four things it does after
//! the wait depend on nothing the asking finds, only on the lists' steps,
//! which no one changes once the submission has begun (their refreshes given
//! and coming are put in under the lock, before):
//!
//! - the ranges of view memory the steps refresh, guarded in one go after
//!   the asking (`guarded_refreshes`; "guarding view memory ahead: the ranges
//!   gathered", 0.35-0.44 ms a frame);
//! - per copy the span of what the steps refresh, in the order of the first
//!   refresh (`under_hulls`); whether flights' shaders write the copy is asked
//!   later, where it was ("title bytes under flights' writes: copies found",
//!   0.42-0.46 ms);
//! - the lists' kept fronts joined into what is refreshed in front, and the
//!   textures due (`Batch::plan_front_kept`; "refreshes ahead: planned",
//!   0.64 ms with what is left of that stage);
//! - the ranges shaders may write that the steps declare (`declared_writes`,
//!   in "copies in the card's memory: the ranges shaders may write", 0.32 ms
//!   with the views picked).
//!
//! With the switch they are made before the wait and taken where they were
//! made; the wait shrinks by as much (or ends, if the asking was made before
//! they were: counted). What they give is the same, but for two things that
//! were always racing and stay so: a copy whose watch another thread changes
//! between (a guarded copy left out of the guarding in one go is guarded by
//! its own refresh, `crate::watch::guard_ahead`).
//!
//! Exact: each list's number of steps is noted when they are made, and they
//! are taken only if no list's changed; else made again where they were
//! (counted: "let go"). `check` makes each again where it was and compares
//! (the spans refreshed in front against the walk of the steps, as
//! `VICTORY_LIST_FRONTS=check`); what differs is said and the late one taken.
//!
//! Why `check` found "copies under flights' writes" differing (t78-check,
//! 181 times in the run, the other three parts never): not the spans made
//! early, but the check itself. Whether shaders may be writing a copy
//! (`Shadow::writes_pending`) was asked twice, the kept spans first, the
//! walk compared after; in between the landing threads finish flights
//! (`Shadow::copy_back_done`), so a copy pending at the first asking was no
//! longer at the second, and the walk had one copy fewer. Only that way
//! round: shaders' writes are declared on the line's thread alone, after
//! this. Without `check` the answers are asked once, at the old place, as
//! the walk did (a copy done with since is left out by `stale_of` as
//! before). Now the walk is compared with the same answers ("differed" must
//! be 0), and walked again with fresh ones to count those landings
//! ("flights done with between"; they must leave a subset in order, else
//! it differed).
//!
//! The line ([`line`]): submissions, the time made in the shade and by part,
//! the wait left after it, and those that found the asking made already.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use super::*;

/// 0 off, 1 on, 2 `check`.
fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("VICTORY_ASK_SHADE").as_deref().map(str::trim) {
            Ok("1") => 1,
            Ok("check") => 2,
            _ => 0,
        };
        if mode > 0 {
            tracing::info!(
                "work of the steps that needs no asking done while the line waits for the asking begun ahead (VICTORY_ASK_SHADE={})",
                if mode == 2 { "check" } else { "1" }
            );
        }
        mode
    })
}

/// Whether it is on (`1` or `check`).
pub(super) fn on() -> bool {
    mode() > 0
}

/// `VICTORY_ASK_SHADE=check`.
pub(super) fn check() -> bool {
    mode() == 2
}

/// Since the last line (but [`DIFFERED`], since the start).
static STATS: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];
/// Submissions with work made in the shade, and its nanoseconds.
const SHADED: usize = 0;
const SHADE_NS: usize = 1;
/// Of it: the guarded ranges, the copies' spans, the fronts joined, the
/// declared writes.
const GUARD_NS: usize = 2;
const UNDER_NS: usize = 3;
const FRONT_NS: usize = 4;
const DECLARED_NS: usize = 5;
/// Nanoseconds of the wait left after it.
const LEFT_NS: usize = 6;
/// Submissions whose asking was made before the work was.
const MADE: usize = 7;
/// Parts let go (a list's steps changed) and made again where they were.
const LET_GO: usize = 8;
/// `check`: parts compared, and those that differed (since the start).
const COMPARED: usize = 9;
const DIFFERED: usize = 10;
/// Parts taken where they were made before.
const TAKEN: usize = 11;
/// `check`, copies under flights' writes: compares where the same answers
/// gave the same, and only flights done with between the check's two
/// askings told the walk fewer copies ([`check_under`]).
const LANDED: usize = 12;

/// What was made in the shade of one submission's wait.
pub(super) struct Shade {
    /// Each list's steps when it was made.
    lens: Vec<usize>,
    guarded: Option<Vec<(usize, usize)>>,
    under: Option<Vec<(usize, usize, usize)>>,
    front: Option<Option<FrontPlan>>,
    declared: Option<Vec<Declared>>,
}

fn lens(runs: &[&HostList]) -> Vec<usize> {
    runs.iter().map(|list| list.deferred().copies.len()).collect()
}

fn add(i: usize, n: u64) {
    STATS[i].fetch_add(n, Ordering::Relaxed);
}

fn since(t: std::time::Instant) -> u64 {
    t.elapsed().as_nanos() as u64
}

impl Shade {
    /// Made for `runs` (a new part at each of `parts`) before the wait for
    /// `first`: the guarded ranges if `guard`, the copies' spans if `under`,
    /// the kept fronts joined (into `batch`'s textures) if `front`, and the
    /// declared writes.
    pub(super) fn make(
        runs: &[&HostList],
        parts: &[usize],
        batch: &mut Batch,
        guard: bool,
        under: bool,
        front: bool,
        first: &crate::watch::AskedFirst,
    ) -> Shade {
        let began = std::time::Instant::now();
        let mut shade = Shade { lens: lens(runs), guarded: None, under: None, front: None, declared: None };
        // (The fronts first: of the four the most, and their join's tables
        // are kept per thread like the others'.)
        if front {
            let t = std::time::Instant::now();
            let mut planning = crate::timeline::span("the asking's shade: refreshes in front planned");
            shade.front = Some(batch.plan_front_kept(runs, parts, &mut planning));
            drop(planning);
            add(FRONT_NS, since(t));
        }
        if guard {
            let t = std::time::Instant::now();
            shade.guarded = Some(guarded_refreshes(runs));
            add(GUARD_NS, since(t));
        }
        if under {
            let t = std::time::Instant::now();
            shade.under = Some(under_hulls(runs));
            add(UNDER_NS, since(t));
        }
        let t = std::time::Instant::now();
        shade.declared = Some(declared_writes(runs));
        add(DECLARED_NS, since(t));
        add(SHADED, 1);
        add(SHADE_NS, since(began));
        if first.is_made() {
            add(MADE, 1);
        }
        shade
    }

    /// Whether every list's steps are those it was made of.
    fn same(&self, runs: &[&HostList]) -> bool {
        let same = self.lens.len() == runs.len() && runs.iter().zip(&self.lens).all(|(list, &n)| list.deferred().copies.len() == n);
        if !same {
            add(LET_GO, 1);
        }
        same
    }

    /// The guarded ranges made in the shade, if they were and still hold.
    pub(super) fn guarded(&mut self, runs: &[&HostList]) -> Option<Vec<(usize, usize)>> {
        let made = self.guarded.take()?;
        if !self.same(runs) {
            return None;
        }
        add(TAKEN, 1);
        if check() {
            let late = guarded_refreshes(runs);
            let same = late == made;
            checked(same, "the view memory guarded in one go");
            if !same {
                return Some(late);
            }
        }
        Some(made)
    }

    /// The copies' spans made in the shade, if they were and still hold
    /// ([`stale_under_hulls`] compares them with `check`).
    pub(super) fn under(&mut self, runs: &[&HostList]) -> Option<Vec<(usize, usize, usize)>> {
        let made = self.under.take()?;
        if !self.same(runs) {
            return None;
        }
        add(TAKEN, 1);
        Some(made)
    }

    /// The fronts' plan made in the shade (`Some(None)`: they could not be
    /// joined, made again where they were too), if it was and still holds;
    /// one let go gives its textures back to `batch`.
    pub(super) fn front(&mut self, runs: &[&HostList], parts: &[usize], batch: &mut Batch) -> Option<Option<FrontPlan>> {
        let made = self.front.take()?;
        if !self.same(runs) {
            if let Some(plan) = &made {
                batch.untake_due(&plan.due);
            }
            return None;
        }
        add(TAKEN, 1);
        if check()
            && let Some(plan) = &made
        {
            // What the steps give, span for span (`VICTORY_LIST_FRONTS=check`).
            let mut touches = Vec::new();
            for (n, list) in runs.iter().enumerate() {
                if parts.contains(&n) {
                    touches.push(Touch::Part);
                }
                for step in &list.deferred().copies {
                    match step {
                        Step::Refresh(shadow, at, len) => touches.push(Touch::Refresh(std::sync::Arc::as_ptr(shadow) as usize, *at, *at + *len)),
                        Step::GpuWrite(shadow, ..) => touches.push(Touch::Write(std::sync::Arc::as_ptr(shadow) as usize)),
                        _ => {}
                    }
                }
            }
            let by_steps = front_spans(touches.into_iter());
            let same = by_steps.len() == plan.spans.len()
                && by_steps.iter().zip(&plan.spans).all(|(a, b)| a.0 == std::sync::Arc::as_ptr(&b.0) as usize && (a.1, a.2) == (b.1, b.2));
            checked(same, "the refreshes in front");
            if !same {
                batch.untake_due(&plan.due);
                return None;
            }
        }
        Some(made)
    }

    /// The declared writes made in the shade, if they were and still hold.
    pub(super) fn declared(&mut self, runs: &[&HostList]) -> Option<Vec<Declared>> {
        let made = self.declared.take()?;
        if !self.same(runs) {
            return None;
        }
        add(TAKEN, 1);
        if check() {
            let late = declared_writes(runs);
            let same = late.len() == made.len()
                && late.iter().zip(&made).all(|(a, b)| std::sync::Arc::ptr_eq(&a.0, &b.0) && a.1 == b.1);
            checked(same, "the ranges shaders may write");
            if !same {
                return Some(late);
            }
        }
        Some(made)
    }
}

/// What `check` found of the copies under flights' writes kept from the
/// hulls ([`check_under_with`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum UnderCheck {
    /// The walk of the steps gives the same, asked again.
    Same,
    /// The same with the same answers; asked again, flights done with in
    /// between left the walk fewer copies (a subset, in order): harmless.
    Landed,
    /// Not the same: the walk (with the same answers where it could) taken.
    Differs,
}

type Spans = Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>;

fn same_spans(a: &Spans, b: &Spans) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| std::sync::Arc::ptr_eq(&a.0, &b.0) && (a.1, a.2) == (b.1, b.2))
}

/// Whether `few` is `all` with some left out, in order.
fn subset_in_order(few: &Spans, all: &Spans) -> bool {
    let mut rest = all.iter();
    few.iter().all(|a| rest.any(|b| std::sync::Arc::ptr_eq(&a.0, &b.0) && (a.1, a.2) == (b.1, b.2)))
}

/// `check` of the copies under flights' writes: of `hulls` those `pending`
/// keeps ([`under_found_with`], each copy asked once, the answers noted),
/// against the walk of `lists`' steps ([`under_by_steps_with`]) with the
/// same answers, then with fresh ones. What it gives, and what was found.
///
/// SAFETY: as [`under_found_with`]: `lists` hold every copy of `hulls`
/// (they were made of them).
pub(super) unsafe fn check_under_with(
    hulls: &[(usize, usize, usize)],
    lists: &[&[Step]],
    pending: impl Fn(&crate::shadow::Shadow) -> bool,
) -> (Spans, UnderCheck) {
    let answers: std::cell::RefCell<ByCopy<bool>> = Default::default();
    // SAFETY: as the caller says.
    let spans = unsafe {
        under_found_with(hulls, |s| {
            let p = pending(s);
            answers.borrow_mut().insert(s as *const crate::shadow::Shadow as usize, p);
            p
        })
    };
    let walk = |pending: &dyn Fn(&crate::shadow::Shadow) -> bool| {
        let mut places: ByCopy<Option<usize>> = ByCopy::default();
        let mut walked = Vec::new();
        for steps in lists {
            under_by_steps_with(steps, &mut places, &mut walked, pending);
        }
        walked
    };
    // (A copy the hulls lack is asked now: it differs anyway.)
    let answers = answers.into_inner();
    let walked = walk(&|s| answers.get(&(s as *const crate::shadow::Shadow as usize)).copied().unwrap_or_else(|| pending(s)));
    if !same_spans(&walked, &spans) {
        return (walked, UnderCheck::Differs);
    }
    let fresh = walk(&pending);
    if same_spans(&fresh, &spans) {
        (spans, UnderCheck::Same)
    } else if subset_in_order(&fresh, &spans) {
        (spans, UnderCheck::Landed)
    } else {
        // Shaders' writes declared in between: none should be.
        (fresh, UnderCheck::Differs)
    }
}

/// [`check_under_with`] of `runs` with `Shadow::writes_pending`, counted.
pub(super) fn check_under(hulls: &[(usize, usize, usize)], runs: &[&HostList]) -> Spans {
    let deferred: Vec<_> = runs.iter().map(|list| list.deferred()).collect();
    let lists: Vec<&[Step]> = deferred.iter().map(|d| &d.copies[..]).collect();
    // SAFETY: the hulls were made of these steps, unchanged since
    // (`Shade::under`), whose `Arc`s hold the copies while they are borrowed.
    let (spans, found) = unsafe { check_under_with(hulls, &lists, crate::shadow::Shadow::writes_pending) };
    if found == UnderCheck::Landed {
        add(LANDED, 1);
    }
    checked(found != UnderCheck::Differs, "copies under flights' writes");
    spans
}

/// The wait for the asking, after the work, took `ns`.
pub(super) fn waited(ns: u64) {
    add(LEFT_NS, ns);
}

/// `check`: a part made in the shade compared with the same made where it
/// was.
pub(super) fn checked(same: bool, what: &str) {
    add(COMPARED, 1);
    if !same {
        let n = STATS[DIFFERED].fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            tracing::warn!(n, what, "work made while the line waited for the asking differs from the same made where it was (VICTORY_ASK_SHADE=check): the late one is taken");
        }
    }
}

/// The line, over `frames`.
pub(super) fn line(frames: f64) {
    if !on() {
        return;
    }
    let s: Vec<u64> = (0..STATS.len()).map(|i| if i == DIFFERED { STATS[i].load(Ordering::Relaxed) } else { STATS[i].swap(0, Ordering::Relaxed) }).collect();
    let f = |n: u64| n as f64 / frames.max(1e-9);
    let ms = |n: u64| n as f64 / 1e6 / frames.max(1e-9);
    tracing::info!(
        "work done while the line waits for the asking begun ahead, per frame (VICTORY_ASK_SHADE={}): {:.1} submissions, {:.2} ms (refreshes in front planned {:.2}, view memory's guarded ranges {:.2}, copies' spans for flights' writes {:.2}, ranges shaders may write {:.2}); \
         the wait left after it {:.2} ms; {:.1} found the asking made before the work was; {:.1} parts taken, {:.1} let go (steps changed); check: {:.1} compared, {:.2} found flights done with between its two askings of copies under their writes (harmless), {} differed since the start",
        if check() { "check" } else { "1" },
        f(s[SHADED]),
        ms(s[SHADE_NS]),
        ms(s[FRONT_NS]),
        ms(s[GUARD_NS]),
        ms(s[UNDER_NS]),
        ms(s[DECLARED_NS]),
        ms(s[LEFT_NS]),
        f(s[MADE]),
        f(s[TAKEN]),
        f(s[LET_GO]),
        f(s[COMPARED]),
        f(s[LANDED]),
        s[DIFFERED],
    );
}

#[cfg(test)]
mod tests {
    use super::{Step, UnderCheck, check_under_with, hulls_of_steps};
    use crate::host::ByCopy;
    use std::cell::Cell;
    use std::sync::Arc;

    fn copies(n: usize) -> Vec<Arc<crate::shadow::Shadow>> {
        (0..n)
            .map(|i| {
                let data = Box::leak(vec![0u8; 4096].into_boxed_slice()).as_mut_ptr();
                crate::shadow::Shadow::unbacked(0x2000_0000 + (i as u64) * 0x10_0000, data, 4096, false)
            })
            .collect()
    }

    /// Two lists refreshing the copies, some several times, out of order.
    fn lists(all: &[Arc<crate::shadow::Shadow>]) -> Vec<Vec<Step>> {
        let base = |i: usize| 0x2000_0000 + i * 0x10_0000;
        let r = |i: usize, at: usize, len: usize| Step::Refresh(all[i].clone(), base(i) + at, len);
        vec![
            vec![r(0, 0x100, 64), r(1, 0, 32), r(0, 0x40, 16), r(2, 0x800, 256), r(3, 0, 8)],
            vec![r(2, 0x10, 16), r(4, 0x200, 64), r(1, 0x400, 128), r(5, 0, 4)],
        ]
    }

    fn hulls(lists: &[Vec<Step>]) -> Vec<(usize, usize, usize)> {
        let mut at: ByCopy<usize> = ByCopy::default();
        let mut hulls = Vec::new();
        for list in lists {
            hulls_of_steps(list, &mut at, &mut hulls);
        }
        hulls
    }

    /// The cause of t78-check's 181 differences: a flight landing between
    /// the check's two askings of `writes_pending` (on the landing threads,
    /// `Shadow::copy_back_done`) left the walk asked second with fewer
    /// copies. Asked with the same answers, the walk is the same: counted as
    /// landed (harmless), not as differing; what is kept is the first
    /// asking's, a superset, each extra copy left out later by `stale_of`.
    #[test]
    fn a_flight_landing_between_the_askings_is_not_a_difference() {
        let all = copies(6);
        let lists = lists(&all);
        let hulls = hulls(&lists);
        let steps: Vec<&[Step]> = lists.iter().map(|l| &l[..]).collect();
        // Copies 0, 2, 4 pending; after the first round of askings (one per
        // copy, as `under_found_with` makes them), copy 2's flight lands.
        let asked = Cell::new(0usize);
        let pending = |s: &crate::shadow::Shadow| {
            let i = (s.span().0 as usize - 0x2000_0000) >> 20;
            asked.set(asked.get() + 1);
            let landed = asked.get() > hulls.len();
            i % 2 == 0 && !(landed && i == 2)
        };
        // The old check (walk asked afresh) sees it differ.
        // SAFETY: `all` and `lists` hold every copy.
        let kept = unsafe { super::under_found_with(&hulls, pending) };
        let mut places: ByCopy<Option<usize>> = ByCopy::default();
        let mut walked = Vec::new();
        for l in &steps {
            super::under_by_steps_with(l, &mut places, &mut walked, pending);
        }
        assert_eq!(kept.len(), 3);
        assert_eq!(walked.len(), 2, "the second asking finds copy 2 done with");
        // The check now.
        asked.set(0);
        let (spans, found) = unsafe { check_under_with(&hulls, &steps, pending) };
        assert_eq!(found, UnderCheck::Landed);
        assert_eq!(spans.len(), 3);
        assert!(Arc::ptr_eq(&spans[1].0, &all[2]));
        assert_eq!((spans[1].1, spans[1].2), (0x2020_0010, 0x2020_0900));
    }

    /// Answers that do not change: the same.
    #[test]
    fn steady_answers_are_the_same() {
        let all = copies(6);
        let lists = lists(&all);
        let hulls = hulls(&lists);
        let steps: Vec<&[Step]> = lists.iter().map(|l| &l[..]).collect();
        let pending = |s: &crate::shadow::Shadow| ((s.span().0 as usize - 0x2000_0000) >> 20) % 3 != 1;
        // SAFETY: `all` and `lists` hold every copy.
        let (spans, found) = unsafe { check_under_with(&hulls, &steps, pending) };
        assert_eq!(found, UnderCheck::Same);
        assert_eq!(spans.len(), 4);
    }

    /// A copy found pending only at the second asking (writes declared in
    /// between, which the line never does) differs, and the walk is taken;
    /// so do hulls that are not those of the steps.
    #[test]
    fn a_copy_pending_late_or_wrong_hulls_differ() {
        let all = copies(6);
        let lists = lists(&all);
        let hulls = hulls(&lists);
        let steps: Vec<&[Step]> = lists.iter().map(|l| &l[..]).collect();
        let asked = Cell::new(0usize);
        let pending = |s: &crate::shadow::Shadow| {
            let i = (s.span().0 as usize - 0x2000_0000) >> 20;
            asked.set(asked.get() + 1);
            i == 0 || (asked.get() > hulls.len() && i == 5)
        };
        // SAFETY: `all` and `lists` hold every copy.
        let (spans, found) = unsafe { check_under_with(&hulls, &steps, pending) };
        assert_eq!(found, UnderCheck::Differs);
        assert_eq!(spans.len(), 2);
        // Hulls of the first list only (as if a step were put in since).
        let short = self::hulls(&lists[..1]);
        let (spans, found) = unsafe { check_under_with(&short, &steps, |_: &crate::shadow::Shadow| true) };
        assert_eq!(found, UnderCheck::Differs);
        assert_eq!(spans.len(), 6);
    }
}
