//! The asking of a submission still in the line, made while the one before
//! it is prepared (`VICTORY_PIPE_ASK`, `crate::host::pipe`; off by default).
//!
//! A submission's one asking ([`super::ask_once`]) is begun when it has the
//! lock (`VICTORY_ASK_FIRST`), a millisecond or two before its refreshes need
//! it: the submitting thread waited 5-7 ms a frame for it (run f-base: the
//! asking ran 8.5 ms a frame on its thread, 6.5 of it waited for). The next
//! submission is in the line long before that (14 in it on average): its
//! asking can be made while this one copies, records and sends.
//!
//! An asking made early ([`ask_next`]) is made as [`super::ask_once`] makes
//! one, with its pages held ([`super::Askings`]) and what the kernel found
//! noted under a number of its own, but it does not stand: whatever asking
//! stands for the submission being prepared stays as it is. When its own
//! submission comes to where it asked ([`NextAsking::install`]), it is made
//! the standing one with its own number: the journal holds every write the
//! kernel had of its ranges when it was made, and every write noted since.
//!
//! What may come between, and how each is taken care of:
//!
//! - The title's own writes after the asking: the submission was in the line,
//!   so the title submitted it before; what it writes after is seen by the
//!   next asking, as what it writes while the refreshes run is today.
//! - Our writes into title memory told to the journal ([`super::wrote`],
//!   [`super::landing`], the landings' own notes): while an early asking is
//!   pending they are noted even with no asking standing ([`note_ours`]),
//!   with numbers above its own, so the refreshes take them.
//! - Our writes not told (a step of ours, `Step::Run`, which ends the asking
//!   that stands, [`super::ask_once_end`]): every such end is counted
//!   ([`UNTOLD`]); an early asking made before one is not installed, and the
//!   submission asks whole, as before.
//! - Flights waited for or settled (`Host::settle`): the submission makes its
//!   asking again whole, as `VICTORY_ASK_FIRST` does.
//! - `VICTORY_PIPE_ASK=2`: an early asking is not installed either if any
//!   landing came since it was begun ([`LANDINGS`]): the strictest check, for
//!   a run that compares pictures.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use super::*;

/// The ends of a standing asking for writes the journal was not told
/// ([`super::ask_once_end`]), ever.
pub(super) static UNTOLD: AtomicU64 = AtomicU64::new(0);

/// Early askings begun and not yet installed or dropped.
static PENDING: AtomicUsize = AtomicUsize::new(0);

/// Landings told ([`super::landing`]) while an early asking was pending.
static LANDINGS: AtomicU64 = AtomicU64::new(0);

/// Whether an early asking is pending: our writes are noted even with no
/// asking standing. (Tests: one this thread began, so that the notes do not
/// reach the tests beside, which count them.)
pub(super) fn pending() -> bool {
    #[cfg(test)]
    return MINE.get() != 0;
    #[cfg(not(test))]
    return PENDING.load(Ordering::Acquire) != 0;
}

#[cfg(test)]
thread_local! {
    /// Tests: early askings this thread began and has not let go.
    static MINE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// A landing was told: counted for [`NextAsking::install`]'s strict check.
pub(super) fn landed() {
    LANDINGS.fetch_add(1, Ordering::AcqRel);
}

/// Our write into title memory `[at, at + len)` while an early asking is
/// pending and none stands: noted, as [`super::wrote`] notes it under a
/// standing one, with a number of its own (above every early asking's made
/// before), at every address the title shows its pages.
pub(super) fn note_ours(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let mut pages: Vec<(usize, u16)> = (at / PAGE..at.saturating_add(len).div_ceil(PAGE)).map(|p| (p, WHOLE)).collect();
    for (_, others) in elsewhere(at, len) {
        pages.extend(others.into_iter().map(|other| (other / PAGE, WHOLE)));
    }
    pages.sort_unstable();
    pages.dedup_by_key(|p| p.0);
    note_found(&pages);
}

/// What an early asking made: its number and the page ranges it holds;
/// `None` if there was nothing to ask the kernel about.
type Made = Option<(u64, Vec<(usize, usize)>)>;

struct Done {
    made: Mutex<Option<Made>>,
    told: Condvar,
    /// Dropped before it began: it is not made.
    dropped: std::sync::atomic::AtomicBool,
}

/// An asking begun early for a submission in the line ([`ask_next`]).
pub(crate) struct NextAsking {
    done: Arc<Done>,
    /// [`UNTOLD`] and [`LANDINGS`] when it was begun.
    untold: u64,
    landings: u64,
    /// Still counted in [`PENDING`].
    counted: bool,
}

/// Why an early asking was not made the standing one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Installed {
    /// It stands now.
    Stands,
    /// It found nothing to ask the kernel about: nothing stands.
    Nothing,
    /// A write the journal was not told came after it was begun.
    Untold,
    /// A landing came after it was begun (`VICTORY_PIPE_ASK=2`).
    Landed,
}

/// Begins the asking of `ranges` (a submission's, as `super::ask_first` is
/// given them) on the thread kept for the submissions' askings, behind what
/// it was given before; it notes what it finds and does not stand.
pub(crate) fn ask_next(ranges: Vec<(usize, usize)>) -> NextAsking {
    PENDING.fetch_add(1, Ordering::AcqRel);
    #[cfg(test)]
    MINE.set(MINE.get() + 1);
    let untold = UNTOLD.load(Ordering::SeqCst);
    let landings = LANDINGS.load(Ordering::SeqCst);
    let done = Arc::new(Done { made: Mutex::new(None), told: Condvar::new(), dropped: std::sync::atomic::AtomicBool::new(false) });
    let told = done.clone();
    let begun = std::time::Instant::now();
    asker_run(Box::new(move || {
        let started = std::time::Instant::now();
        let made = if told.dropped.load(Ordering::Acquire) {
            crate::host::pipe::early_skipped();
            None
        } else {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| make(&ranges))).unwrap_or(None)
        };
        crate::host::pipe::early_ran(started.saturating_duration_since(begun).as_nanos() as u64, started.elapsed().as_nanos() as u64);
        *told.made.lock().unwrap_or_else(|e| e.into_inner()) = Some(made);
        told.told.notify_all();
    }));
    NextAsking { done, untold, landings, counted: true }
}

/// The asking itself, on the asking thread: [`super::ask_once`]'s two parts
/// under one hold of the pages they ask about, noted under one number taken
/// after both, the standing asking left alone.
fn make(ranges: &[(usize, usize)]) -> Made {
    if !once() {
        return None;
    }
    let mut pieces: Vec<(usize, usize)> = ranges
        .iter()
        .filter(|r| r.0 < r.1 && !published(r.0, r.1) && !refused_as_view(r.0, r.1))
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        .filter(|&(first, last)| !owned(first, last))
        .collect();
    if pieces.is_empty() {
        return None;
    }
    pieces.sort_unstable();
    let gap = ahead_gap();
    // Held: no other asking of these pages (and of those between them that a
    // joined asking walks too) comes between the kernel's answers and their
    // notes. Never everything: the submission being prepared asks beside.
    let _held = Askings::hold(held_pages_within(&pieces.iter().map(|&(a, b)| (a * PAGE, b * PAGE)).collect::<Vec<_>>(), gap));
    // The first part (`ask_ahead_held`): ranges close together, one asking.
    let (mut asked, mut written) = (Vec::new(), Vec::new());
    if pieces.len() >= 2 {
        let mut runs = Vec::new();
        let mut i = 0;
        while i < pieces.len() {
            let first = pieces[i].0;
            let mut last = pieces[i].1;
            let mut k = i + 1;
            while k < pieces.len() && pieces[k].0 <= last + gap && last.max(pieces[k].1) - first <= AHEAD_MAX {
                last = last.max(pieces[k].1);
                k += 1;
            }
            runs.push(i..k);
            i = k;
        }
        for (a, w) in spread_each(runs.len(), |r| {
            let _who = crate::host::clock::Who::of(crate::host::clock::who::NEXT);
            let (mut a, mut w) = (Vec::new(), Vec::new());
            ask_run(&pieces[runs[r].clone()], &mut a, &mut w);
            (a, w)
        }) {
            asked.extend(a);
            written.extend(w);
        }
    }
    // The second part (`ask_rest`): those the first left alone.
    let mut held = Ahead::new();
    held.set(asked.clone());
    let alone: Vec<(usize, usize)> = not_in_another(pieces.iter().copied().filter(|&(first, last)| !held.holds(first, last)).collect());
    let answers = spread_each(alone.len(), |r| {
        let _who = crate::host::clock::Who::of(crate::host::clock::who::NEXT);
        kernel_written(alone[r].0, alone[r].1)
    });
    for (&(first, last), found) in alone.iter().zip(answers) {
        if let Some(pages) = found {
            written.extend(pages);
            asked.push((first, last));
        }
    }
    note_hot(&written);
    // One number for both parts, taken after both were asked (one hold: no
    // other asking of these pages came between them).
    let now = if port_journal() {
        note_shared(&written)
    } else {
        let mut j = journal_mut();
        let now = next_asking();
        for &(page, parts) in &written {
            j.notes.note(page, parts, now);
        }
        now
    };
    (!asked.is_empty()).then_some((now, asked))
}

impl NextAsking {
    /// Until it is made; the nanoseconds waited.
    pub(crate) fn wait(&self) -> u64 {
        let began = std::time::Instant::now();
        let mut made = self.done.made.lock().unwrap_or_else(|e| e.into_inner());
        while made.is_none() {
            made = self.done.told.wait(made).unwrap_or_else(|e| e.into_inner());
        }
        began.elapsed().as_nanos() as u64
    }

    /// Whether it was made already (no wait).
    pub(crate) fn made(&self) -> bool {
        self.done.made.lock().unwrap_or_else(|e| e.into_inner()).is_some()
    }

    /// Made the submission's standing asking, if nothing came between that
    /// it does not hold (waited for first). `strict`: not if a landing came
    /// since it was begun either. Whatever stood before ends.
    pub(crate) fn install(mut self, strict: bool) -> Installed {
        self.wait();
        let made = self.done.made.lock().unwrap_or_else(|e| e.into_inner()).take().flatten();
        let mut j = journal_mut();
        // (Under the journal held alone: an end for an untold write counts
        // itself before it looks whether anything stands, so either it is
        // seen here or it ends what is set here.)
        let verdict = if UNTOLD.load(Ordering::SeqCst) != self.untold {
            Installed::Untold
        } else if strict && LANDINGS.load(Ordering::SeqCst) != self.landings {
            Installed::Landed
        } else if made.is_none() {
            Installed::Nothing
        } else {
            Installed::Stands
        };
        if j.kept {
            set_kept(&mut j, false);
            j.ahead.clear();
        }
        if let (Installed::Stands, Some((now, asked))) = (verdict, made) {
            j.ahead_asked = now;
            j.ahead.set(asked);
            set_kept(&mut j, true);
        }
        drop(j);
        self.uncount();
        verdict
    }

    fn uncount(&mut self) {
        if std::mem::take(&mut self.counted) {
            PENDING.fetch_sub(1, Ordering::AcqRel);
            #[cfg(test)]
            MINE.set(MINE.get().saturating_sub(1));
        }
    }
}

impl Drop for NextAsking {
    fn drop(&mut self) {
        // (Not begun yet: the asking thread leaves it.)
        self.done.dropped.store(true, Ordering::Release);
        self.uncount();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    fn fresh(pages: usize) -> usize {
        // SAFETY: a fresh write-watched allocation, freed by the test.
        let p = unsafe { VirtualAlloc(std::ptr::null(), pages * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
        assert_ne!(p, 0);
        p
    }

    fn free(p: usize) {
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    fn note(page: usize) -> Option<u64> {
        journal().notes.range(page, page + 1).first().map(|n| n.1)
    }

    fn poke(at: usize, v: u8) {
        // SAFETY: committed pages of the test's own allocation.
        unsafe { (at as *mut u8).write_volatile(v) };
    }

    /// What was written before an early asking is noted by it, what we write
    /// while it is pending and nothing stands is noted after it, and once
    /// installed the journal answers its ranges with its number: nothing
    /// written before the install is older than what a refresh would take.
    /// (Other tests end the asking that stands at any time, and count untold
    /// ends: the install is tried until it holds.)
    #[test]
    fn an_early_asking_loses_no_write_once_it_stands() {
        let _one = SUBMITTING.lock().unwrap_or_else(|e| e.into_inner());
        let p = fresh(4);
        let base = p / PAGE;
        let mut stood = false;
        for round in 0..200u8 {
            poke(p + PAGE + 8, round);
            ask_once_end();
            let next = ask_next(vec![(p, p + 2 * PAGE), (p + 3 * PAGE, p + 4 * PAGE)]);
            next.wait();
            let found = note(base + 1).expect("the early asking noted the page written before it");
            // Ours, with nothing standing: noted after the asking.
            poke(p + 3 * PAGE + 16, round);
            wrote(p + 3 * PAGE + 16, 1);
            let ours = note(base + 3).expect("our write was noted while the early asking was pending");
            assert!(ours > found, "{ours} is not after {found}");
            if next.install(false) != Installed::Stands {
                continue;
            }
            let (Some((now, first)), Some((_, second))) = (asked(p, p + 2 * PAGE), asked(p + 3 * PAGE, p + 4 * PAGE)) else {
                // (A test beside ended it.)
                continue;
            };
            assert!(now >= found, "the standing number {now} is older than what the asking found ({found})");
            assert!(second.contains(&(base + 3, ours)), "{second:?}");
            assert!(first.iter().any(|&(page, n)| page == base + 1 && n >= found), "{first:?}");
            ask_once_end();
            stood = true;
            break;
        }
        assert!(stood, "an early asking never stood");
        free(p);
    }

    /// An early asking beside a standing one leaves that one as it is (its
    /// ranges and its number); one made before an untold write is refused.
    #[test]
    fn an_early_asking_leaves_the_standing_one_and_an_untold_write_refuses_it() {
        let _one = SUBMITTING.lock().unwrap_or_else(|e| e.into_inner());
        let (p, q) = (fresh(2), fresh(2));
        let mut looked = false;
        for round in 0..200u8 {
            ask_once(&[(p, p + 2 * PAGE)]);
            let (id, number) = (STANDING.load(Ordering::Acquire), journal().ahead_asked);
            poke(q + 8, round);
            let next = ask_next(vec![(q, q + 2 * PAGE)]);
            next.wait();
            assert!(note(q / PAGE).is_some(), "the early asking noted nothing");
            let j = journal();
            if STANDING.load(Ordering::Acquire) == id && id != 0 {
                assert_eq!(j.ahead_asked, number, "the standing asking's number moved");
                assert!(j.ahead.holds(p / PAGE, p / PAGE + 2), "the standing asking lost its ranges");
                assert!(!j.ahead.holds(q / PAGE, q / PAGE + 1), "the early asking stood before it was installed");
                looked = true;
            }
            drop(j);
            // An untold write (a step of ours) after it was begun.
            ask_once_end();
            assert_eq!(next.install(false), Installed::Untold);
            assert!(!journal().ahead.holds(q / PAGE, q / PAGE + 1), "a refused asking stood");
            if looked {
                break;
            }
        }
        assert!(looked, "the standing asking was always ended by a test beside");
        free(p);
        free(q);
    }

    /// The pipeline end to end, with the title writing all the while: each
    /// "submission" is in the line once the title wrote its value, its asking
    /// is begun while the one before is refreshed, and its refresh (taking a
    /// page whose note is newer than what the copy took, as a copy's refresh
    /// does) always holds at least the value written before it was in the
    /// line, whether its early asking stood or was refused (tests beside end
    /// askings at any time) and a refresh asked for itself.
    #[test]
    fn a_pipeline_of_early_askings_loses_no_write_under_a_writing_title() {
        use std::sync::atomic::AtomicU32;
        let _one = SUBMITTING.lock().unwrap_or_else(|e| e.into_inner());
        let p = fresh(2);
        let value = (p + PAGE + 64) as *mut u32;
        let (submitted, stop) = (Arc::new(AtomicU32::new(0)), Arc::new(std::sync::atomic::AtomicBool::new(false)));
        let title = {
            let (submitted, stop, at) = (submitted.clone(), stop.clone(), value as usize);
            std::thread::spawn(move || {
                let mut v = 0u32;
                while !stop.load(Ordering::Relaxed) {
                    v += 1;
                    // SAFETY: the test's page, alive until this thread is joined.
                    unsafe { (at as *mut u32).write_volatile(v) };
                    submitted.store(v, Ordering::Release);
                    if v % 64 == 0 {
                        std::thread::yield_now();
                    }
                }
            })
        };
        let range = (p, p + 2 * PAGE);
        let page = p / PAGE + 1;
        // The copy: the value it holds and the asking it took the page after.
        let (mut held, mut taken) = (0u32, 0u64);
        let mut refresh = |next: NextAsking, at_least: u32, stood: &mut u32| {
            let installed = next.install(false) == Installed::Stands;
            let answer = if installed { asked(range.0, range.1) } else { None };
            *stood += u32::from(answer.is_some());
            let (now, notes) = answer.unwrap_or_else(|| writes(range.0, range.1, false).expect("write-watched"));
            let note = notes.iter().find(|n| n.0 == page).map_or(0, |n| n.1);
            if note > taken {
                // SAFETY: as above.
                held = unsafe { value.read_volatile() };
                taken = now;
            }
            ask_once_done();
            assert!(held >= at_least, "the copy holds {held}, older than {at_least}, written before its submission was in the line");
        };
        let mut stood = 0;
        let mut before: Option<(u32, NextAsking)> = None;
        for _ in 0..400 {
            let v = submitted.load(Ordering::Acquire);
            let next = ask_next(vec![range]);
            if let Some((at_least, asking)) = before.take() {
                refresh(asking, at_least, &mut stood);
            }
            before = Some((v, next));
        }
        if let Some((at_least, asking)) = before.take() {
            refresh(asking, at_least, &mut stood);
        }
        stop.store(true, Ordering::Relaxed);
        title.join().unwrap();
        assert!(stood > 0, "no early asking ever stood");
        free(p);
    }

    /// `VICTORY_ASK_LEAD`'s case: the title writes a page after a
    /// submission's early asking was made and before its refresh copies;
    /// that refresh, answered by the installed asking, need not take it (it
    /// was written after the submission), but the next submission's asking,
    /// early and installed or made whole, must note it newer than what the
    /// copy took, so the next refresh copies it. (Tests beside end askings
    /// at any time: tried until both stand.)
    #[test]
    fn a_write_between_an_early_asking_and_the_copy_is_caught_by_the_next_asking() {
        let _one = SUBMITTING.lock().unwrap_or_else(|e| e.into_inner());
        let p = fresh(2);
        let range = (p, p + 2 * PAGE);
        let page = p / PAGE + 1;
        let mut checked = 0;
        for round in 0..200u8 {
            ask_once_end();
            let first = ask_next(vec![range]);
            first.wait();
            // The title's write, after the asking was made, before the copy.
            poke(p + PAGE + 32, round);
            if first.install(false) != Installed::Stands {
                continue;
            }
            let Some((taken, _)) = asked(range.0, range.1) else {
                continue;
            };
            // (The copy takes the page as of `taken`.)
            ask_once_done();
            // The next submission: early and installed (the lead), else whole.
            let early = round % 2 == 0;
            let answer = if early {
                let second = ask_next(vec![range]);
                if second.install(false) != Installed::Stands {
                    continue;
                }
                asked(range.0, range.1)
            } else {
                ask_once(&[range]);
                asked(range.0, range.1)
            };
            let Some((now, notes)) = answer else {
                continue;
            };
            let note = notes.iter().find(|n| n.0 == page).map_or(0, |n| n.1);
            assert!(note > taken, "the write after the early asking ({note}) is not newer than what the copy took ({taken}), early {early}");
            assert!(now >= note, "the standing number {now} is older than the note {note}");
            ask_once_done();
            checked += 1;
            if checked >= 4 {
                break;
            }
        }
        assert!(checked > 0, "the next asking never stood");
        free(p);
    }

    /// `VICTORY_ASK_LEAD`'s joined lists: a list put in the line after an
    /// early asking was begun (joined to the submission that installs it)
    /// reads what the title wrote before it submitted it, after the asking:
    /// [`super::ask_more_exact`] asks its range whole although the
    /// installed asking holds it, so the refresh takes that write; and of a
    /// range the asking holds only in part, the pages it does not hold are
    /// asked. (Tests beside end askings at any time: tried until it stands.)
    #[test]
    fn a_list_joined_after_an_early_asking_is_asked_whole() {
        let _one = SUBMITTING.lock().unwrap_or_else(|e| e.into_inner());
        let p = fresh(4);
        let base = p / PAGE;
        let mut checked = false;
        for round in 0..200u8 {
            ask_once_end();
            let early = ask_next(vec![(p, p + 3 * PAGE)]);
            early.wait();
            // The title writes for a list it submits after the asking: in a
            // page the asking holds, and in one it does not.
            poke(p + PAGE + 16, round);
            poke(p + 3 * PAGE + 16, round);
            if early.install(false) != Installed::Stands {
                continue;
            }
            let Some((stood, _)) = asked(p, p + 3 * PAGE) else {
                continue;
            };
            // The submission refreshes all four pages; the joined list the
            // second.
            crate::watch::ask_more_exact(&[(p, p + 4 * PAGE)], &[(p + PAGE, p + 2 * PAGE)]);
            let Some((now, notes)) = asked(p, p + 4 * PAGE) else {
                continue;
            };
            let at = |page: usize| notes.iter().find(|n| n.0 == page).map_or(0, |n| n.1);
            assert!(at(base + 1) > stood, "the joined list's page written after the early asking ({}) is not newer than it ({stood})", at(base + 1));
            assert!(at(base + 3) > stood, "the page the early asking did not hold ({}) is not newer than it ({stood})", at(base + 3));
            assert!(now >= at(base + 1) && now >= at(base + 3), "the standing number {now} is older than its notes");
            ask_once_done();
            checked = true;
            break;
        }
        assert!(checked, "the early asking never stood");
        free(p);
    }

    /// Strict: a landing after it was begun refuses it; dropped before it
    /// began, it is not made, and nothing stays pending.
    #[test]
    fn a_landing_refuses_a_strict_early_asking_and_a_dropped_one_is_not_pending() {
        let _one = SUBMITTING.lock().unwrap_or_else(|e| e.into_inner());
        let p = fresh(2);
        // (An untold end by a test beside is seen first: tried again.)
        let refused = (0..200).any(|_| {
            let next = ask_next(vec![(p, p + 2 * PAGE)]);
            landed();
            let verdict = next.install(true);
            assert!(matches!(verdict, Installed::Landed | Installed::Untold), "{verdict:?}");
            verdict == Installed::Landed
        });
        assert!(refused, "a landing never refused a strict early asking");
        ask_once_end();
        let before = PENDING.load(Ordering::Acquire);
        drop(ask_next(vec![(p, p + 2 * PAGE)]));
        assert!(PENDING.load(Ordering::Acquire) <= before, "a dropped early asking stayed pending");
        // Our write with one pending and nothing standing is noted.
        let next = ask_next(vec![(p, p + PAGE)]);
        next.wait();
        let was = note(p / PAGE + 1);
        poke(p + PAGE + 4, 9);
        landing(p + PAGE + 4, 1);
        assert!(note(p / PAGE + 1) > was, "a landing with an early asking pending was not noted");
        drop(next);
        free(p);
    }
}
