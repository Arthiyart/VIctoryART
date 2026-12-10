//! `VICTORY_LIST_REUSE=1` (off by default): the draw states of lists whose
//! submission has run give their collections (roots, targets, viewports,
//! the tables and root views made afresh) to a pool, emptied with their
//! allocations kept, and a list made or submitted takes its next state
//! from it rather than a new one that grows them again. What the old state
//! holds besides goes as before (dropped, or retired with its lag).
//!
//! From Jhonatanx1/RDNA1-RX5700XT 6785ea5 (Jhonatanx1), carried from
//! DanShag/deVIant 45b3d55 (DanShag), itself from CNF Larp build 67a25de
//! (`LARP_OPT_LIST_REUSE`; that source is published without its authors'
//! names). GPL-3.0-or-later. Adapted: the old state is not cleared in place
//! (its dynamic slots and structures keep their retirement lag); only its
//! collections move ([`crate::draw::State::take_spare`]), each kept at 1,024
//! entries at most, 256 spares at most.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::draw::State;

/// The most spare states kept.
const MOST: usize = 256;

static SPARES: std::sync::Mutex<Vec<State>> = std::sync::Mutex::new(Vec::new());

/// Whether states are pooled (`VICTORY_LIST_REUSE=1`).
pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_LIST_REUSE");
        tracing::info!(on, "draw states of run lists pooled with their allocations (VICTORY_LIST_REUSE)");
        on
    })
}

/// Since the start: states taken from the pool, made new, given to it.
static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn count(i: usize) {
    let n = COUNTS[i].fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() && n >= 1024 {
        tracing::info!(
            from_pool = COUNTS[0].load(Ordering::Relaxed),
            made_new = COUNTS[1].load(Ordering::Relaxed),
            given = COUNTS[2].load(Ordering::Relaxed),
            "list draw states taken from the pool, made new, and given back, since the start (VICTORY_LIST_REUSE)"
        );
    }
}

/// A state for a list: from the pool with the switch, else new.
pub(super) fn fresh() -> State {
    if !on() {
        return State::default();
    }
    match SPARES.lock().unwrap_or_else(|e| e.into_inner()).pop() {
        Some(state) => {
            count(0);
            state
        }
        None => {
            count(1);
            State::default()
        }
    }
}

/// `state` (of a list whose submission has run, about to go): its
/// collections to the pool, with the switch and room in it.
pub(super) fn give(state: &mut State) {
    if !on() {
        return;
    }
    let mut spares = SPARES.lock().unwrap_or_else(|e| e.into_inner());
    if spares.len() < MOST {
        spares.push(state.take_spare());
        drop(spares);
        count(2);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn list_reuse_off_makes_new_states_and_keeps_none() {
        // Off unless the variable is set (tests do not set it).
        if super::on() {
            return;
        }
        let mut state = super::fresh();
        super::give(&mut state);
        assert!(super::SPARES.lock().unwrap().is_empty());
    }
}
