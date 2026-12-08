//! Where a loop's iteration limit ([`super::LOOP_LIMIT`]) leaves, and loops that need none.
//!
//! - `VICTORY_LOOP_EXIT=1` ([`crate::emit::loop_exit`]): a loop whose back edge is a latch of
//!   its own (an IR block that only jumps back, reached from one branch whose other side leaves
//!   the loop) is counted in that branch, and the limit leaves through the loop's exit, as a
//!   branch straight back to its header already does, instead of a return from the program
//!   at the latch ([`Lower::abort_block`]). From gamingwithhomie/larp ca64b8f (ambrosia-works,
//!   `LARP_LOOP_EXIT`), ported from codec-d/cool_fox 6becc5fc2; also Vect/veccnf 9969fa6.
//! - `VICTORY_BOUNDED_LOOPS=1` ([`crate::emit::bounded_loops`]): a loop the console code
//!   itself ends below the limit keeps no count at all. From
//!   BosequiousBohai/Native-Runtime-AMD e23dbdf + bfc7303 (local, `VICTORY_OPT_BOUNDED_LOOPS`).

use std::collections::HashSet;

use super::{LOOP_LIMIT, LaneExit, Lower, trips};
use crate::ir::Program;
use crate::structure::Structured;

/// Whether IR block `b` was reached (`rpo` holds `usize::MAX` for the others).
fn reached(rpo: &[usize], b: usize) -> bool {
    rpo.get(b).is_some_and(|&n| n != usize::MAX)
}

/// `VICTORY_LOOP_EXIT`: the loop header `latch` jumps back to, when IR block `latch` is a
/// latch whose only (reached) predecessor is `from` (branching to it or to `other`) and
/// `other` lies outside the loop and is not itself a back edge. `from` then counts the
/// iteration and leaves through `other` at the limit: the loop keeps its one exit, where the
/// latch's own count would add a second one, a return from the program. That return inside
/// each loop made AMD's compiler keep the values of the whole program live through its loops
/// (upstream: CS_Gather_Classified_19 256 VGPRs and spills -> 144, RX 7900 XT).
pub(super) fn folded_latch_of(
    p: &Program,
    st: &Structured,
    rpo: &[usize],
    from: usize,
    latch: usize,
    other: usize,
) -> Option<usize> {
    // (Not where the other side is itself a back edge, "continue" of an outer loop: that
    // edge must keep its own count, which the fold would skip.)
    if !crate::emit::loop_exit()
        || latch == from
        || !reached(rpo, from)
        || !reached(rpo, latch)
        || !reached(rpo, other)
        || rpo[other] <= rpo[from]
        || rpo[latch] <= rpo[from]
    {
        return None;
    }
    let LaneExit::Jump(h) = st.exits[latch] else { return None };
    if h == latch || !reached(rpo, h) || rpo[h] > rpo[latch] {
        return None;
    }
    let preds = |n: usize| p.blocks[n].preds.iter().copied().filter(|&q| reached(rpo, q));
    if preds(latch).any(|q| q != from) {
        return None;
    }
    // the natural loop of the back edge latch -> h (`h` starts inside, so the walk never
    // goes past it)
    let mut inside: HashSet<usize> = [h, latch].into_iter().collect();
    let mut work = vec![latch];
    while let Some(n) = work.pop() {
        for q in preds(n) {
            if inside.insert(q) {
                work.push(q);
            }
        }
    }
    (!inside.contains(&other)).then_some(h)
}

/// Whether latch `latch` (a jump back) has its limit folded into the branch before it
/// ([`folded_latch_of`]): a lane at the limit leaves by the loop's exit, not the program.
pub(super) fn latch_folds(p: &Program, st: &Structured, rpo: &[usize], latch: usize) -> bool {
    if !crate::emit::loop_exit() || !matches!(st.exits[latch], LaneExit::Jump(_)) {
        return false;
    }
    let mut preds = p.blocks[latch].preds.iter().copied().filter(|&q| reached(rpo, q));
    let (Some(from), None) = (preds.next(), preds.next()) else {
        return false;
    };
    let LaneExit::Branch { taken, not_taken, .. } = st.exits[from] else {
        return false;
    };
    let other = match (taken == latch, not_taken == latch) {
        (true, false) => not_taken,
        (false, true) => taken,
        _ => return false,
    };
    folded_latch_of(p, st, rpo, from, latch, other).is_some()
}

/// `VICTORY_BOUNDED_LOOPS`: the trip count of loop `h` where the console code itself ends it
/// below the limit, so it needs no count: one back edge, from a latch whose `s_cbranch_scc`
/// tests an SGPR counter that enters as a constant and steps by constants against a constant
/// ([`trips::constant_trip`]: the console's own compare, never our counter's, which proving
/// itself was the DXGI_ERROR_DEVICE_HUNG fault upstream fixed in bfc7303), the latch's branch
/// not wave-wide (waveAnyTrue/AllTrue), no ray walk, no limit named for the program or the run
/// (`VICTORY_SHADER_LOOP_LIMIT_OF`, `VICTORY_SHADER_LOOP_LIMIT`, `VICTORY_WALK_LIMIT`,
/// `VICTORY_RT_COUNT`), and the cap ([`Lower::loop_cap`]) at least the trip count: with
/// `VICTORY_LOOP_TRIPS` on it is, else only up to 128 (the smallest stage cap). Such a loop
/// never met the limit, so leaving the count out is exact.
pub(super) fn bounded_header(
    p: &Program,
    st: &Structured,
    rpo: &[usize],
    defs: &trips::Defs,
    h: usize,
) -> Option<u32> {
    if !crate::emit::bounded_loops()
        || crate::emit::loop_limit() != LOOP_LIMIT
        || crate::emit::translating_loop_limit().is_some()
        || crate::emit::walk_limit() > 0
        || crate::emit::rt_count()
        || !reached(rpo, h)
    {
        return None;
    }
    let (back, entries): (Vec<usize>, Vec<usize>) = p.blocks[h]
        .preds
        .iter()
        .copied()
        .filter(|&q| reached(rpo, q))
        .partition(|&q| rpo[h] <= rpo[q]);
    let [latch] = back[..] else { return None };
    // (the lowering's branch at the latch is the console's: one side back, one out)
    let LaneExit::Branch { taken, not_taken, .. } = st.exits[latch] else { return None };
    if entries.is_empty() || st.wide.contains(&latch) || (taken == h) == (not_taken == h) {
        return None;
    }
    let n = trips::constant_trip(p, defs, h, latch, &entries)?;
    (Lower::loop_trips() || n <= 1 << 7).then_some(n)
}

impl Lower<'_> {
    /// [`folded_latch_of`] for this lowering: only for a counted header whose loop keeps its
    /// count (not [`Self::bounded`]).
    pub(super) fn folded_latch(&self, from: usize, latch: usize, other: usize) -> Option<usize> {
        let h = folded_latch_of(self.x.p, self.x.st, &self.rpo, from, latch, other)?;
        (self.counters.contains_key(&h) && !self.bounded.contains(&h)).then_some(h)
    }

    /// The jump back from latch `b` to header `t` of a loop whose count the branch before
    /// made (`VICTORY_LOOP_EXIT`): the count goes back to the header's phi from here.
    pub(super) fn latch_back(&mut self, b: usize, t: usize) {
        let next = self.latch_next[&b];
        let c = self.cur;
        self.counters.get_mut(&t).expect("header").1.push((next, c));
    }

    /// A back edge to header `to` of a loop that keeps no count (`VICTORY_BOUNDED_LOOPS`):
    /// its phi takes zero, so nothing reads it and the module leaves it out.
    pub(super) fn uncounted_back(&mut self, to: usize) {
        let (z, c) = (self.s.m.i32(0), self.cur);
        self.counters.get_mut(&to).expect("header").1.push((z, c));
    }
}
