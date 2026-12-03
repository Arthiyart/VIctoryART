//! Transition-only preludes recorded at the end of the list before them
//! (`VICTORY_PRELUDE_TAIL=1`, or `=2`; off by default, unset or 0).
//!
//! Why. A host list's prelude (`HostList::settle_prelude`) is a list of its
//! own on the drawing queue, between the list before it and its own list:
//! walking runs gave ~221 host lists and 67 preludes a frame, 64 of them
//! holding nothing but state transitions, and ~290 list boundaries a frame
//! at 7-9 us of card gaps each (the GPU split's "gaps between a
//! submission's lists"). A prelude cannot be recorded into its own list
//! (that list was recorded, and closed, by the thread that translated it,
//! before the states it starts from were known), nor moved into an earlier
//! prelude (a list between could use the texture through a descriptor its
//! states do not name, and would see it in the wrong state).
//!
//! What it does. A host list's D3D12 `Close` is left for its submission:
//! everything its close records is recorded at the title's `Close` as
//! before (by the translating thread), only the final `Close` and the
//! allocator handed on wait ([`super::HostList::close`]). At the submission,
//! in the lists' order, a prelude that holds only transitions (no aliasing,
//! no copy into or out of a depth twin, no texture upload) is recorded at
//! the end of the list just before it, which is then closed; the prelude's
//! list is left out. Every other list left open is closed then too, without
//! anything added. Off the submitting thread with `VICTORY_PRELUDE_OFF_LINE`
//! (by the sender, before its `ExecuteCommandLists`), on it otherwise.
//!
//! Why it is exact. The barriers run at the same place on the queue: after
//! every command of the list before, before every command of the list they
//! were for, in the same `ExecuteCommandLists` call (at `=1` a prelude that
//! begins a part of a joined submission, whose call is its own with
//! `VICTORY_ONE_CALL` below 2, stays; `=2` records it at the end of the
//! previous part's call: the same place on the queue, but in the call
//! before, where a texture the list before took by promotion from the
//! common state has not decayed back to it yet: the barrier names the
//! common state as before, a debug-layer message, the same layouts). The states
//! assumed later are unchanged: the moves are added to the states of the
//! list they now end (`HostList::states`: its last state of each texture
//! moved, or the texture added from its state then to its new one), so a
//! later run of that list (named again without a reset) begins from, and
//! leaves, what its recording now does. A list named more than once by the
//! submission takes nothing (an earlier run of it would carry the moves
//! before the state tracking saw them), nor one already closed, nor one
//! whose state of a moved texture is not the one the move starts from
//! (counted, never expected). The GPU profile's prelude stamps go with the
//! moves.
//!
//! Costs and risks. Each list closes on the sender instead of on the
//! translating threads (a driver `Close` a list); a list holds its
//! allocator as recording until its submission, so with
//! `VICTORY_ALLOCATOR_POOL` later lists append to it less and more
//! allocators may be made (memory: watch the allocator census). The
//! prelude's barriers run behind the list before as they did; what goes is
//! the boundary of a list (its start, its stamps with the profile on).
//!
//! The effect: the frame line "lists to the queue (VICTORY_PRELUDE_TAIL)":
//! host lists, preludes left and merged, the refusals by kind, lists and
//! `ExecuteCommandLists` calls per frame (counted with the switch off too,
//! for the before), and the GPU split's gaps.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// `VICTORY_PRELUDE_TAIL`: 0 off; 1 on; 2 also at a part's first.
pub(crate) fn level() -> u32 {
    static LEVEL: OnceLock<u32> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        let level = parse(std::env::var("VICTORY_PRELUDE_TAIL").ok().as_deref());
        if level > 0 {
            tracing::info!(
                "transition-only preludes recorded at the end of the list before them, lists closed at their submission (VICTORY_PRELUDE_TAIL={level}){}",
                if level >= 2 { "; also those that begin a part of a joined submission" } else { "" }
            );
        }
        level
    })
}

fn parse(v: Option<&str>) -> u32 {
    v.and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(0).min(2)
}

/// Whether it is on ([`level`] 1 or 2).
pub(crate) fn on() -> bool {
    level() > 0
}

/// Since the last line.
static STATS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
/// Host lists sent.
const SENT: usize = 0;
/// Preludes that stayed lists of their own.
const LEFT: usize = 1;
/// Preludes recorded at the end of the list before.
const MERGED: usize = 2;
/// Refused: the first list of the submission.
const FIRST: usize = 3;
/// Refused: it begins a part of a joined submission (a call of its own).
const PART: usize = 4;
/// Refused: more than transitions.
const KINDS: usize = 5;
/// Refused: the list before was closed already (or is the same list).
const CLOSED: usize = 6;
/// Refused: the list before is named more than once by the submission.
const TWICE: usize = 7;
/// Refused: the list before's state of a moved texture is not the move's.
const MISMATCH: usize = 8;
/// `ExecuteCommandLists` calls, and the lists in them.
const CALLS: usize = 9;
const LISTS: usize = 10;
/// Microseconds of the closes left for the submission (the thread that
/// sends, or the submitting one).
const CLOSE_US: usize = 11;

/// Why a prelude stays a list of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refused {
    First,
    Part,
    Kinds,
    Closed,
    Twice,
    Mismatch,
}

impl Refused {
    fn stat(self) -> usize {
        match self {
            Refused::First => FIRST,
            Refused::Part => PART,
            Refused::Kinds => KINDS,
            Refused::Closed => CLOSED,
            Refused::Twice => TWICE,
            Refused::Mismatch => MISMATCH,
        }
    }
}

/// Whether the prelude of the submission's list `at` (one that holds only
/// transitions when `transitions_only`) may be recorded at the end of the
/// list before it: not the first, not a part's first (`part_start`) unless
/// `parts` ([`level`] 2), the list before left open (`before_open`, and
/// not this same list, `same`), named once by the submission
/// (`before_once`).
pub(crate) fn may_merge(
    at: usize,
    part_start: bool,
    parts: bool,
    transitions_only: bool,
    before_open: bool,
    same: bool,
    before_once: bool,
) -> Result<(), Refused> {
    if at == 0 {
        return Err(Refused::First);
    }
    if part_start && !parts {
        return Err(Refused::Part);
    }
    if !transitions_only {
        return Err(Refused::Kinds);
    }
    if !before_open || same {
        return Err(Refused::Closed);
    }
    if !before_once {
        return Err(Refused::Twice);
    }
    Ok(())
}

/// The states of the list a prelude's moves now end: each move `(key,
/// from, to, texture)` sets the last state of a texture the list names
/// (which must be `from`), or adds the texture from `from` to `to`. Nothing
/// changes, and false comes back, if a named texture's last state is not
/// `from`.
pub(crate) fn carry<T: Clone, S: std::hash::BuildHasher>(
    states: &mut std::collections::HashMap<usize, (u32, u32, T), S>,
    moves: &[(usize, u32, u32, T)],
) -> bool {
    if moves.iter().any(|(key, from, _, _)| states.get(key).is_some_and(|e| e.1 != *from)) {
        return false;
    }
    for (key, from, to, texture) in moves {
        states.entry(*key).and_modify(|e| e.1 = *to).or_insert_with(|| (*from, *to, texture.clone()));
    }
    true
}

/// A host list was sent (its prelude, if any, settled).
pub(crate) fn sent() {
    STATS[SENT].fetch_add(1, Ordering::Relaxed);
}

/// A prelude stayed a list of its own (`why`: what kept it, `None` with the
/// switch off).
pub(crate) fn left(why: Option<Refused>) {
    STATS[LEFT].fetch_add(1, Ordering::Relaxed);
    if let Some(why) = why {
        STATS[why.stat()].fetch_add(1, Ordering::Relaxed);
    }
}

/// A prelude was recorded at the end of the list before it.
pub(crate) fn merged() {
    STATS[MERGED].fetch_add(1, Ordering::Relaxed);
}

/// An `ExecuteCommandLists` call of `lists` lists (any of ours on the
/// drawing queue for a submission).
pub(crate) fn called(lists: usize) {
    STATS[CALLS].fetch_add(1, Ordering::Relaxed);
    STATS[LISTS].fetch_add(lists as u64, Ordering::Relaxed);
}

/// A close left for the submission took `us`.
pub(crate) fn closed(us: u64) {
    STATS[CLOSE_US].fetch_add(us, Ordering::Relaxed);
}

/// The frame-rate line (once a host list was sent).
pub(crate) fn line(frames: f64) {
    let s: [f64; 12] = std::array::from_fn(|i| STATS[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if s[SENT] == 0.0 {
        return;
    }
    tracing::info!(
        "lists to the queue per frame (VICTORY_PRELUDE_TAIL={}): {:.0} host lists, {:.1} preludes as lists of their own, {:.1} recorded at the end of the list before (kept: first {:.1}, part's first {:.1}, more than transitions {:.1}, list before closed {:.1}, named twice {:.1}, states differ {:.1}); {:.0} lists in {:.1} ExecuteCommandLists calls; closes at submission {:.2} ms",
        level(),
        s[SENT],
        s[LEFT],
        s[MERGED],
        s[FIRST],
        s[PART],
        s[KINDS],
        s[CLOSED],
        s[TWICE],
        s[MISMATCH],
        s[LISTS],
        s[CALLS],
        s[CLOSE_US] / 1000.0,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_reads_a_level() {
        assert_eq!(parse(None), 0);
        assert_eq!(parse(Some("0")), 0);
        assert_eq!(parse(Some("1")), 1);
        assert_eq!(parse(Some(" 2 ")), 2);
        assert_eq!(parse(Some("9")), 2);
        assert_eq!(parse(Some("x")), 0);
    }

    #[test]
    fn what_may_merge() {
        assert_eq!(may_merge(0, false, false, true, true, false, true), Err(Refused::First));
        assert_eq!(may_merge(0, true, true, true, true, false, true), Err(Refused::First));
        assert_eq!(may_merge(3, true, false, true, true, false, true), Err(Refused::Part));
        assert_eq!(may_merge(3, true, true, true, true, false, true), Ok(()));
        assert_eq!(may_merge(3, false, false, false, true, false, true), Err(Refused::Kinds));
        assert_eq!(may_merge(3, false, false, true, false, false, true), Err(Refused::Closed));
        assert_eq!(may_merge(3, false, false, true, true, true, true), Err(Refused::Closed));
        assert_eq!(may_merge(3, false, false, true, true, false, false), Err(Refused::Twice));
        assert_eq!(may_merge(3, false, false, true, true, false, true), Ok(()));
    }

    /// A texture the list names: its last state moves on; one it does not:
    /// added from the move's start. A named one whose last state is not the
    /// move's start: nothing changes.
    #[test]
    fn moves_carry_into_the_states() {
        let mut states: std::collections::HashMap<usize, (u32, u32, &str)> = Default::default();
        states.insert(1, (4, 0x80, "a"));
        assert!(carry(&mut states, &[(1, 0x80, 4, "a"), (2, 0, 0x400, "b")]));
        assert_eq!(states[&1], (4, 4, "a"));
        assert_eq!(states[&2], (0, 0x400, "b"));

        let before = states.clone();
        assert!(!carry(&mut states, &[(3, 0, 4, "c"), (1, 0x80, 0, "a")]));
        assert_eq!(states, before);
    }

    /// A list run again after the moves were carried (named again without a
    /// reset) starts from its first states and ends where the moves did: a
    /// walk of the real states with and without the prelude as a list of
    /// its own ends the same.
    #[test]
    fn the_real_states_end_the_same() {
        // Two lists: A names texture 1 (8 -> 4); B names 1 (from 0x80) and
        // 2 (from 0x400). Real: 1 at 0, 2 at 0.
        type States = std::collections::HashMap<usize, (u32, u32, ())>;
        let a: States = [(1, (8, 4, ()))].into();
        let b: States = [(1, (0x80, 0x80, ())), (2, (0x400, 0x400, ()))].into();
        // A prelude's moves of a list, from the real states (which become
        // its last states).
        let settle = |list: &States, real: &mut [u32; 3]| -> Vec<(usize, u32, u32, ())> {
            let mut moves = Vec::new();
            for (&k, &(first, last, ())) in list {
                if real[k] != first {
                    moves.push((k, real[k], first, ()));
                }
                real[k] = last;
            }
            moves.sort_by_key(|m| m.0);
            moves
        };
        let mut real = [0u32; 3];
        let pa = settle(&a, &mut real);
        let pb = settle(&b, &mut real);
        assert_eq!(pa, [(1, 0, 8, ())]);
        assert_eq!(pb, [(1, 4, 0x80, ()), (2, 0, 0x400, ())]);
        let separate = real;
        // B's prelude carried into A: A run again (a later submission, a
        // fresh real state) needs only its own prelude and ends as A then B
        // did.
        let mut a2 = a.clone();
        assert!(carry(&mut a2, &pb));
        let mut real2 = [0u32; 3];
        let pa2 = settle(&a2, &mut real2);
        assert_eq!(pa2, [(1, 0, 8, ())]);
        assert_eq!(real2[1], separate[1]);
        assert_eq!(real2[2], separate[2]);
    }
}
