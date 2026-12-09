//! Holes a refresh finds again are held (`VICTORY_HOLES_KEPT`, off by
//! default), and the holes held are looked at in turns
//! (`VICTORY_HOLES_LOOK_EVERY`, 8). Plus, always on, the count of questions
//! to Windows about holes a frame ([`line`]).
//!
//! From ProjectLeonida/mandy branch perf/holes-kept: 742aed0f8 (the counts),
//! de951a03c (`LEONIDA_HOLES_KEPT`), 3e809d4b2 (the held holes looked at once
//! a frame), e857efdff (`LEONIDA_HOLES_LOOK_EVERY`) (enlight3d).
//!
//! Why: a hole found at the first look is held (no question to Windows until
//! the runtime tells of a change there) only if it is a placeholder
//! ([`super::protect_here`]). Any other, and a placeholder whose hold an
//! allocation let go of, is asked about again (`VirtualQuery`) at every
//! refresh of a copy over it, under no lock but on the submitting thread and
//! its helpers: 14,600 questions a frame there, 13.5 ms of guard time and
//! 6.9 % of the submitting thread's preparing (their driving profile).
//!
//! How, exactly:
//! - `1`: a hole found again in a placeholder is held, the first look's rule
//!   applied at the second; `all`: any hole found again (plain reservation,
//!   free); `check`: asked as when off, the holes `all` would hold are noted
//!   only, and one found filled while still noted (nobody told) is counted.
//!   It must read 0 before `all` is trusted.
//! - What lets go of a hold is what lets go of the placeholders' (the
//!   allocation, kernel write, free, remap and unmap hooks). The questions
//!   are asked with the guards' lock not held: those hooks count up [`TOLD`],
//!   and a hole is held only if it did not move since before the questions;
//!   else its region is asked again under the lock first ([`keep_holes`]).
//! - A commit nobody tells of (another view of a reserved section, the
//!   title's own `VirtualAlloc`) is found by the guard, which looks at the
//!   held holes a refresh reads once in [`look_every`] frames, a run of held
//!   holes in the turn of its first block ([`Looks`]); one found filled is let
//!   go of and its bytes are taken by that refresh. The first such fill makes
//!   every held hole looked at every frame for good, with a warning.
//! - What the switch holds is never known by its bits (`PUBLISHED`): a range
//!   over it always reaches the guard ([`super::Guards::publishable`]).

use super::{BLOCK, Bits, BitsOf, Guards, in_word};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, Ordering::Relaxed, Ordering::SeqCst};

/// What `VICTORY_HOLES_KEPT` does with the holes a refresh looks at again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kept {
    /// As before.
    Off,
    /// `1`: a hole found again in a placeholder is held too.
    Placeholders,
    /// `all`: any hole found again is held.
    All,
    /// `check`: asked as when off; the holes `all` would hold are noted
    /// (`Guards::kept`), and one found filled with nobody telling counted.
    Check,
}

/// [`Kept`] by the variable's value: not set or `0`, off; `all`; `check`;
/// any other value, `1`.
fn kept_from(value: Option<&std::ffi::OsStr>) -> Kept {
    let Some(value) = value.filter(|v| *v != "0") else {
        return Kept::Off;
    };
    match value.to_str().map(str::trim) {
        Some(v) if v.eq_ignore_ascii_case("all") => Kept::All,
        Some(v) if v.eq_ignore_ascii_case("check") => Kept::Check,
        _ => Kept::Placeholders,
    }
}

/// `VICTORY_HOLES_KEPT`, read once; off with `VICTORY_KNOWN_HOLES=0`, under
/// which nothing is held.
pub(super) fn mode() -> Kept {
    #[cfg(test)]
    if let Some(kept) = KEPT_IN_TEST.get() {
        return kept;
    }
    static VALUE: std::sync::OnceLock<Kept> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| {
        let kept = if super::known_holes() {
            kept_from(std::env::var_os("VICTORY_HOLES_KEPT").as_deref())
        } else {
            Kept::Off
        };
        if kept != Kept::Off {
            tracing::info!(
                "holes a refresh finds again are held until the runtime tells of a change there (VICTORY_HOLES_KEPT={}), \
                 the held ones looked at once in {} frames (VICTORY_HOLES_LOOK_EVERY)",
                name(kept),
                look_every()
            );
        }
        kept
    })
}

fn name(kept: Kept) -> &'static str {
    match kept {
        Kept::Off => "off",
        Kept::Placeholders => "1",
        Kept::All => "all",
        Kept::Check => "check",
    }
}

/// `VICTORY_HOLES_LOOK_EVERY`: once in how many frames a held hole is looked
/// at; 8 if unset, `0` or `1` every frame. Every frame for good once a hole
/// was found filled with nobody telling ([`EVERY_FRAME`]).
pub(super) fn look_every() -> u64 {
    if every_frame_forced() {
        return 1;
    }
    #[cfg(test)]
    if let Some(every) = LOOK_EVERY_IN_TEST.get() {
        return every;
    }
    static VALUE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| look_every_from(std::env::var_os("VICTORY_HOLES_LOOK_EVERY").as_deref()))
}

/// [`look_every`] by the variable's value: a number, that many frames (`0`
/// as `1`); not set, or anything else, 8.
fn look_every_from(value: Option<&std::ffi::OsStr>) -> u64 {
    value
        .and_then(|v| v.to_str())
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(8, |every| every.max(1))
}

/// Set for good by the first hole the switch held or noted that is found
/// filled with nobody telling ([`untold`]).
static EVERY_FRAME: AtomicBool = AtomicBool::new(false);

fn every_frame_forced() -> bool {
    #[cfg(test)]
    if let Some(forced) = FORCED_IN_TEST.get() {
        return forced;
    }
    EVERY_FRAME.load(Relaxed)
}

/// The held holes are looked at every frame from now on: whether they were
/// not before.
fn force_every_frame() -> bool {
    #[cfg(test)]
    if FORCED_IN_TEST.get().is_some() {
        FORCED_IN_TEST.set(Some(true));
        return true;
    }
    !EVERY_FRAME.swap(true, Relaxed)
}

/// Counted up, with the guards held alone (or before looking at them, by
/// [`super::title_memory_allocated`]), by what the runtime tells that lets
/// go of holes held: allocations, kernel writes, frees, remaps and unmaps.
static TOLD: AtomicU64 = AtomicU64::new(0);

/// See [`TOLD`].
pub(super) fn told() {
    TOLD.fetch_add(1, SeqCst);
}

/// [`TOLD`] now, before a guard's questions.
pub(super) fn told_now() -> u64 {
    TOLD.load(SeqCst)
}

/// Since the last line, always counted: questions to Windows about holes
/// (`VirtualQuery`, [`super::uncommitted_end`]) by refreshes looking at holes
/// again, by first looks, by the look at a hundredth of the held ones;
/// placeholder questions (`NtQueryVirtualMemory`). Then what
/// `VICTORY_HOLES_KEPT` did: blocks held, questions looking at the held holes
/// in their turn, holes found filled with nobody telling, regions asked again
/// under the lock.
static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
pub(super) const REFRESH: usize = 0;
pub(super) const FIRST_LOOK: usize = 1;
pub(super) const HUNDREDTH: usize = 2;
pub(super) const PLACEHOLDER: usize = 3;
const HELD: usize = 4;
pub(super) const LOOKED_AT: usize = 5;
const UNTOLD: usize = 6;
const LOCKED: usize = 7;

/// `n` of [`COUNTS`]' `what`.
pub(super) fn count(what: usize, n: u64) {
    if n != 0 {
        COUNTS[what].fetch_add(n, Relaxed);
    }
}

/// Holes found filled with nobody telling since the start.
static UNTOLD_ALL: AtomicU64 = AtomicU64::new(0);

/// A hole the switch held or noted was found filled with nobody telling: one
/// `all` would have left out until its turn. The held holes are looked at
/// every frame from then on; warned of once.
pub(super) fn untold(block: usize) {
    #[cfg(test)]
    UNTOLD_IN_TEST.set(UNTOLD_IN_TEST.get() + 1);
    count(UNTOLD, 1);
    let untold = UNTOLD_ALL.fetch_add(1, Relaxed) + 1;
    let every = look_every();
    if force_every_frame() {
        tracing::warn!(
            address = format_args!("{:#x}", block * BLOCK),
            untold,
            every,
            "a hole VICTORY_HOLES_KEPT held, or would hold with `all`, was filled with nobody telling: with `all` its \
             bytes are not taken until it is looked at again; the held holes are looked at every frame from now on, \
             not once in VICTORY_HOLES_LOOK_EVERY frames"
        );
    }
}

/// The line, per frame: always the questions about holes; what the switch
/// did while it is on.
pub(crate) fn line(frames: f64) {
    if frames <= 0.0 {
        return;
    }
    let [refresh, first, hundredth, placeholder, held, looked, untold, locked] =
        std::array::from_fn::<f64, 8, _>(|i| COUNTS[i].swap(0, Relaxed) as f64 / frames);
    let kept = mode();
    if kept == Kept::Off {
        tracing::info!(
            "questions about holes per frame: {:.0} ({refresh:.0} by refreshes looking at holes again, {first:.0} by first \
             looks, {hundredth:.0} looking at the held ones in turns; {placeholder:.0} placeholder questions besides); \
             VICTORY_HOLES_KEPT off",
            refresh + first + hundredth
        );
    } else {
        tracing::info!(
            "questions about holes per frame: {:.0} ({refresh:.0} by refreshes looking at holes again, {first:.0} by first \
             looks, {hundredth:.0} looking at the held ones in turns; {placeholder:.0} placeholder questions besides); \
             VICTORY_HOLES_KEPT={}: {held:.0} blocks held, {looked:.0} questions looking at the held blocks (each once in {} \
             frames), {untold:.2} found filled with nobody telling (must be 0; {} since the start), {locked:.1} regions \
             asked again under the lock",
            refresh + first + hundredth,
            name(kept),
            look_every(),
            UNTOLD_ALL.load(Relaxed)
        );
    }
}

/// The blocks whose hole was last found in a plain reservation, or free (no
/// placeholder): with `1`, not asked whether they are placeholders again
/// until the runtime tells of them ([`forget`]).
static PLAIN: Bits = Bits::new();

/// What was noted here of `block` goes: the runtime told of it, or it was
/// found filled.
pub(super) fn forget(block: usize) {
    if PLAIN.any(block, block + 1) {
        PLAIN.clear(block);
    }
}

/// Whether `kept` keeps the hole at `block`, found again in a region that
/// is not committed: with `1` only a placeholder, asked once while it is
/// not known plain ([`PLAIN`]).
pub(super) fn keeps(block: usize, kept: Kept) -> bool {
    match kept {
        Kept::Off => false,
        Kept::All | Kept::Check => true,
        Kept::Placeholders => {
            if PLAIN.any(block, block + 1) {
                return false;
            }
            count(PLACEHOLDER, 1);
            if super::placeholder(block) {
                true
            } else {
                PLAIN.set(block);
                false
            }
        }
    }
}

/// A number a block of the address space (a frame's, [`LOOKED`]), in pieces
/// of [`Bits`]' size made when first needed and never let go.
struct Stamps([AtomicPtr<StampsPiece>; Bits::PIECES]);

/// The numbers of 4 GiB of blocks.
type StampsPiece = [AtomicU32; Stamps::BLOCKS];

impl Stamps {
    const BLOCKS: usize = Bits::WORDS * 64;

    const fn new() -> Stamps {
        Stamps([const { AtomicPtr::new(std::ptr::null_mut()) }; Bits::PIECES])
    }

    /// `block`'s number is `stamp` from now on: whether it was another.
    fn claim(&self, block: usize, stamp: u32) -> bool {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let Some(place) = self.0.get(block / Stamps::BLOCKS) else {
            return false;
        };
        let mut piece = place.load(Acquire);
        if piece.is_null() {
            let made: Box<StampsPiece> = std::iter::repeat_with(|| AtomicU32::new(0))
                .take(Stamps::BLOCKS)
                .collect::<Box<[_]>>()
                .try_into()
                .expect("a piece's length");
            let made = Box::into_raw(made);
            piece = match place.compare_exchange(std::ptr::null_mut(), made, AcqRel, Acquire) {
                Ok(_) => made,
                Err(theirs) => {
                    // SAFETY: made just now, and another thread's is there.
                    drop(unsafe { Box::from_raw(made) });
                    theirs
                }
            };
        }
        // SAFETY: a piece made above, here or by another thread, never freed.
        let number = unsafe { &(*piece)[block % Stamps::BLOCKS] };
        number.load(Relaxed) != stamp && number.swap(stamp, Relaxed) != stamp
    }
}

/// The frame each hole the switch holds was last looked at in, by the
/// refresh that held it or by the first refresh of a frame in its turn that
/// reads it ([`Looks`]).
static LOOKED: Stamps = Stamps::new();

fn frame_number() -> u64 {
    #[cfg(test)]
    {
        FRAME_IN_TEST.get()
    }
    #[cfg(not(test))]
    {
        crate::frame::current()
    }
}

/// Which of the held holes a guard looks at in this frame: those of the
/// held runs whose first block ([`run_start`]) is the frame's number modulo
/// [`look_every`], each once in the frame ([`LOOKED`]).
#[derive(Clone, Copy)]
pub(super) struct Looks {
    /// The frame, as [`LOOKED`] keeps it: never 0.
    pub(super) stamp: u32,
    every: u64,
    turn: u64,
}

impl Looks {
    pub(super) fn now() -> Looks {
        let number = frame_number();
        let every = look_every();
        Looks { stamp: (number % u64::from(u32::MAX)) as u32 + 1, every, turn: number % every }
    }

    fn due(&self, run: usize) -> bool {
        run as u64 % self.every == self.turn
    }
}

/// Of `[first, last)`, the holes the switch holds whose run's turn this
/// frame is and that were not looked at in it, in order: noted looked at
/// now, by the caller, which asks about them.
pub(super) fn held_to_look_at(g: &Guards, first: usize, last: usize, looks: Looks) -> Vec<usize> {
    let mut due = Vec::new();
    let (mut run, mut next) = (usize::MAX, usize::MAX);
    for word in first / 64..last.div_ceil(64) {
        let held = g.held.word(word) & g.kept.word(word) & in_word(word * 64, first, last);
        for block in BitsOf(held).map(|bit| word * 64 + bit) {
            if looks.every > 1 {
                // The same run, or a new one: from its first block, which may
                // be before `first`.
                if block != next {
                    run = run_start(g, block);
                }
                next = block + 1;
                if !looks.due(run) {
                    continue;
                }
            }
            if LOOKED.claim(block, looks.stamp) {
                due.push(block);
            }
        }
    }
    due
}

/// The first block of the run of held holes (`held` and `kept`, one after
/// another) that `block`, one of them, is in.
fn run_start(g: &Guards, block: usize) -> usize {
    let mut end = block;
    while end > 0 {
        let word = (end - 1) / 64;
        let before = end - word * 64;
        let mask = if before == 64 { u64::MAX } else { (1 << before) - 1 };
        let out = !(g.held.word(word) & g.kept.word(word)) & mask;
        if out != 0 {
            return word * 64 + 64 - out.leading_zeros() as usize;
        }
        end = word * 64;
    }
    0
}

/// What a guard's questions found to keep: the block asked about and the
/// block, for [`keep_holes`].
pub(super) struct Keep {
    pub(super) blocks: Vec<(usize, usize)>,
    pub(super) kept: Kept,
    /// [`TOLD`] before the questions.
    pub(super) told: u64,
    pub(super) stamp: u32,
}

/// A block found filled by a guard (no hole any more), with the guards held
/// alone: what the switch held or noted of it goes (counted untold: nobody
/// told), and its hold.
pub(super) fn came(g: &Guards, block: usize) {
    if g.kept.remove(block) {
        untold(block);
    }
    if g.held.remove(block) {
        super::PUBLISHED.clear(block);
    }
    forget(block);
}

/// With the guards held alone: the holes a refresh found again, held as the
/// switch asks (`check`: noted only). Asked with the lock not held: if the
/// runtime told anything since ([`TOLD`]), each region is asked again first,
/// under the lock, where nothing can be told meanwhile.
pub(super) fn keep_holes(g: &Guards, keep: &Keep) {
    if keep.blocks.is_empty() {
        return;
    }
    let again = TOLD.load(SeqCst) != keep.told;
    let (mut asked, mut until) = (usize::MAX, 0);
    for &(at, block) in &keep.blocks {
        if again && at != asked {
            let end = super::uncommitted_end(at);
            count(LOCKED, 1);
            let keeps = end > at && (keep.kept != Kept::Placeholders || super::placeholder(at));
            (asked, until) = (at, if keeps { end } else { at });
        }
        // (Let go of meanwhile, or found filled under the lock.)
        if (again && block >= until) || !g.absent.contains(block) {
            continue;
        }
        g.kept.insert(block);
        if keep.kept == Kept::Check {
            continue;
        }
        // Looked at this frame: by this question.
        LOOKED.claim(block, keep.stamp);
        if g.held.insert(block) {
            count(HELD, 1);
        }
    }
}

#[cfg(test)]
thread_local! {
    pub(super) static KEPT_IN_TEST: std::cell::Cell<Option<Kept>> = const { std::cell::Cell::new(None) };
    pub(super) static UNTOLD_IN_TEST: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static FRAME_IN_TEST: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// 1 unless a test sets another (`None`: the variable's).
    pub(super) static LOOK_EVERY_IN_TEST: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(Some(1)) };
    pub(super) static FORCED_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(Some(false)) };
    /// Questions about holes this thread put ([`super::uncommitted_end`]).
    pub(super) static QUESTIONS_IN_TEST: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
mod tests {
    use super::super::{BLOCK, guard, guards, known_holes, title_memory_allocated, title_memory_unmapping};
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };

    /// The switch for this thread's guards, until dropped.
    struct Here;

    impl Here {
        fn set(kept: Kept, every: u64) -> Here {
            KEPT_IN_TEST.set(Some(kept));
            LOOK_EVERY_IN_TEST.set(Some(every));
            FORCED_IN_TEST.set(Some(false));
            Here
        }
    }

    impl Drop for Here {
        fn drop(&mut self) {
            KEPT_IN_TEST.set(None);
            LOOK_EVERY_IN_TEST.set(Some(1));
            FORCED_IN_TEST.set(Some(false));
        }
    }

    fn questions<R>(f: impl FnOnce() -> R) -> (usize, R) {
        let before = QUESTIONS_IN_TEST.get();
        let got = f();
        (QUESTIONS_IN_TEST.get() - before, got)
    }

    /// Placeholders of a block each.
    fn placeholders(blocks: usize) -> usize {
        use windows_sys::Win32::System::Memory::{MEM_PRESERVE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, VirtualAlloc2};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder, split.
        unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                blocks * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            for block in 0..blocks - 1 {
                assert_ne!(VirtualFree((p + block * BLOCK) as *mut _, BLOCK, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER), 0);
            }
            p
        }
    }

    fn reserved(blocks: usize) -> usize {
        // SAFETY: a fresh reservation.
        let at = unsafe { VirtualAlloc(std::ptr::null(), blocks * BLOCK, MEM_RESERVE, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        at
    }

    fn given_back(at: usize, blocks: usize, each: bool) {
        title_memory_unmapping(at, blocks * BLOCK);
        // SAFETY: the test's own memory.
        unsafe {
            for block in 0..if each { blocks } else { 1 } {
                VirtualFree((at + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
        }
    }

    #[test]
    fn the_holes_kept_switch_is_off_by_default() {
        use std::ffi::OsStr;
        assert_eq!(kept_from(None), Kept::Off);
        assert_eq!(kept_from(Some(OsStr::new("0"))), Kept::Off);
        assert_eq!(kept_from(Some(OsStr::new("1"))), Kept::Placeholders);
        assert_eq!(kept_from(Some(OsStr::new("all"))), Kept::All);
        assert_eq!(kept_from(Some(OsStr::new("check"))), Kept::Check);
        assert_eq!(look_every_from(None), 8);
        assert_eq!(look_every_from(Some(OsStr::new("0"))), 1);
        assert_eq!(look_every_from(Some(OsStr::new("3"))), 3);
        assert_eq!(look_every_from(Some(OsStr::new("x"))), 8);
    }

    /// `1`: a placeholder hole still a hole when a refresh looks again is
    /// held, and the refreshes after put no question about it.
    #[test]
    fn a_hole_found_again_is_held_and_not_asked_again() {
        if !known_holes() {
            return;
        }
        let p = placeholders(3);
        let _here = Here::set(Kept::Placeholders, 1);
        let look = || guard(p, p + 3 * BLOCK).expect("as a view");
        look();
        // Told of an allocation there: what was held is let go of.
        title_memory_allocated(p, 3 * BLOCK);
        let (first, _) = questions(look);
        assert!(first >= 3, "looked at again: {first} questions");
        let (again, written) = questions(look);
        assert_eq!(again, 0, "held since");
        assert!(written.is_empty(), "{written:?}");
        {
            let g = guards();
            assert!((0..3).all(|block| g.held.contains(p / BLOCK + block) && g.kept.contains(p / BLOCK + block)));
            assert!((0..3).all(|block| !g.publishable(p / BLOCK + block)), "never known by its bits");
        }
        given_back(p, 3, true);
        let g = guards();
        assert!((0..3).all(|block| !g.held.contains(p / BLOCK + block) && !g.kept.contains(p / BLOCK + block)));
    }

    /// `all`: a held hole of a plain reservation committed with nobody
    /// telling is found in its run's turn, its bytes taken, counted; held
    /// until then. After it, every held hole is looked at every frame.
    #[test]
    fn a_held_hole_filled_untold_is_found_in_its_turn() {
        if !known_holes() {
            return;
        }
        let r = reserved(2);
        let _here = Here::set(Kept::All, 8);
        let look = || guard(r, r + 2 * BLOCK).expect("as a view");
        FRAME_IN_TEST.set(1);
        look();
        look();
        let run = r / BLOCK;
        assert!(guards().held.contains(run) && guards().kept.contains(run + 1));
        // SAFETY: the test's reservation; nobody told.
        assert!(!unsafe { VirtualAlloc((r + BLOCK) as *const _, BLOCK, MEM_COMMIT, PAGE_READWRITE) }.is_null());
        // SAFETY: committed just now.
        unsafe { ((r + BLOCK) as *mut u8).write(7) };
        let untold = UNTOLD_IN_TEST.get();
        // Frames that are not the run's turn: no question, still held.
        let turn = (run % 8) as u64;
        for frame in 2..10u64 {
            if frame % 8 == turn {
                continue;
            }
            FRAME_IN_TEST.set(frame);
            let (asked, written) = questions(look);
            assert_eq!(asked, 0, "frame {frame}");
            assert!(written.is_empty());
        }
        assert_eq!(UNTOLD_IN_TEST.get(), untold);
        FRAME_IN_TEST.set(16 + turn);
        let (asked, written) = questions(look);
        // (One for the hole still there, whose region ends at the commit; one
        // for the block committed.)
        assert_eq!(asked, 2, "{asked} questions for the run");
        assert!(written.contains(&(run + 1)), "its bytes taken: {written:?}");
        assert_eq!(UNTOLD_IN_TEST.get(), untold + 1);
        assert_eq!(look_every(), 1, "every frame from now on");
        assert!(!guards().held.contains(run + 1));
        given_back(r, 2, false);
    }

    /// `check`: nothing is held; a noted hole filled untold is counted.
    #[test]
    fn check_holds_nothing_and_counts() {
        if !known_holes() {
            return;
        }
        let r = reserved(2);
        let _here = Here::set(Kept::Check, 1);
        let look = || guard(r, r + 2 * BLOCK).expect("as a view");
        look();
        look();
        let run = r / BLOCK;
        {
            let g = guards();
            assert!(g.kept.contains(run) && !g.held.contains(run));
        }
        let (asked, _) = questions(look);
        assert!(asked >= 1, "asked as before");
        // SAFETY: the test's reservation; nobody told.
        assert!(!unsafe { VirtualAlloc(r as *const _, BLOCK, MEM_COMMIT, PAGE_READWRITE) }.is_null());
        let untold = UNTOLD_IN_TEST.get();
        let written = look();
        assert!(written.contains(&run));
        assert_eq!(UNTOLD_IN_TEST.get(), untold + 1);
        given_back(r, 2, false);
    }

    /// An allocation told of while a guard asks: the hole is asked again
    /// under the lock and not held.
    #[test]
    fn a_hole_told_of_meanwhile_is_asked_again_under_the_lock() {
        let r = reserved(2);
        let first = r / BLOCK;
        {
            let g = guards();
            g.absent.insert(first);
            g.absent.insert(first + 1);
        }
        let before = told_now();
        // SAFETY: the test's reservation.
        assert!(!unsafe { VirtualAlloc((r + BLOCK) as *const _, BLOCK, MEM_COMMIT, PAGE_READWRITE) }.is_null());
        told();
        let keep = Keep { blocks: vec![(first, first), (first, first + 1)], kept: Kept::All, told: before, stamp: 1 };
        keep_holes(&guards(), &keep);
        {
            let g = guards();
            assert!(g.held.contains(first), "still a hole");
            assert!(!g.held.contains(first + 1), "filled: not held");
            g.absent.remove(first + 1);
        }
        given_back(r, 2, false);
    }

    /// A run's first block is found back through the words.
    #[test]
    fn a_runs_start_is_found() {
        let g = guards();
        let base = 0x7f00_0000_0000 / BLOCK + 61;
        for block in base..base + 70 {
            g.held.insert(block);
            g.kept.insert(block);
        }
        assert_eq!(run_start(&g, base + 69), base);
        assert_eq!(run_start(&g, base), base);
        for block in base..base + 70 {
            g.held.remove(block);
            g.kept.remove(block);
        }
    }
}
