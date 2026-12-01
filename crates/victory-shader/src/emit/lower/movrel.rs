//! M0-relative VGPR moves (`v_movrels_b32`, `v_movreld_b32`, `v_movrelsd_b32`)
//! through a thread's own array: `VICTORY_MOVREL_ARRAY=1`, off by default.
//!
//! Without it each move is a compare and a select per VGPR of its window
//! (`Lower::valu_op`): with `VICTORY_MOVREL_WINDOW=32`, 64 instructions per
//! read and 64 more per write. With it the VGPRs the program's relative moves
//! can reach (the union of their windows) also live in an `alloca` of
//! `[N x i32]` made in the entry block, DXIL's indexable temporary, which the
//! driver's compiler keeps in VGPRs it indexes when it is small. A relative
//! read is one load at a dynamic index, a relative write one store there.
//!
//! The registers stay SSA values everywhere else, and the array holds what
//! they hold at every block boundary and before every relative move: the
//! window's registers written in a block are stored (each register's last
//! value) before a relative move and at the end of the block, the inputs in
//! the window at the entry. A relative write gives each register of its
//! window the array's value back (loads the clean-up drops where nothing
//! reads them). At a join, a register's phi takes the value of the edge it
//! came by, which is what that edge's block left in the array. Stores at the
//! end of a block from which no relative move can be reached are left out.
//!
//! Falls back to the selects for the whole program (the lowering is run
//! again) where a register of the window has no DXIL value when it would be
//! stored, as the selects then refuse the moves themselves; where a relative
//! move is inside a whole-wave section; and where the union of the windows is
//! wider than [`MOST`] registers.

use std::collections::{BTreeMap, HashSet};

use super::super::bitcode::{Bin, V, pred};
use super::{Lower, Stop, Val, Why};
use crate::gfx10::{Fields, Operand};
use crate::ir::{Inst, M0, Reg, Value, relative_span};

#[cfg(test)]
thread_local! {
    /// [`movrel_array`] for the tests of one thread.
    pub(in crate::emit) static TEST_MOVREL_ARRAY: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// Whether M0-relative VGPR moves go through a thread's array
/// (`VICTORY_MOVREL_ARRAY=1`; off by default). Part of the translation: the
/// shader cache keys on it.
pub(crate) fn movrel_array() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_MOVREL_ARRAY.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MOVREL_ARRAY").is_some_and(|v| v == "1"))
}

/// The widest array: past it the moves keep their selects (an array the
/// driver cannot keep in registers goes to scratch memory).
const MOST: u16 = 64;

/// The array of a program's relative moves.
pub(super) struct Array {
    /// The first VGPR it holds.
    lo: u8,
    /// How many it holds.
    n: u16,
    /// The `alloca`.
    ptr: V,
    /// The address of each element (made in the entry block).
    slots: Vec<V>,
    /// By element: the value its register was last given, not stored yet.
    dirty: BTreeMap<u16, Value>,
    /// Values loaded from the array after a relative write (already there).
    synced: HashSet<Value>,
    /// Per IR block: a relative move can follow its end.
    after: Vec<bool>,
}

fn is_movrel(name: &str) -> bool {
    matches!(name, "v_movrels_b32" | "v_movreld_b32" | "v_movrelsd_b32")
}

/// The base VGPR of an indexed source and of an indexed destination.
fn bases(inst: &Inst) -> Option<(Option<u8>, Option<u8>)> {
    let Fields::Valu(v) = &inst.fields else {
        return None;
    };
    let (Some(&Operand::Vector { reg: sreg, .. }), Some(Operand::Vector { reg: dreg, .. })) =
        (v.src.first(), v.dst)
    else {
        return None;
    };
    let name = inst.name();
    Some((
        (name != "v_movreld_b32").then_some(sreg),
        (name != "v_movrels_b32").then_some(dreg),
    ))
}

impl Lower<'_> {
    /// Makes the array (with `movrel_on`, where the program has relative
    /// moves): after the inputs, before the first block.
    pub(super) fn movrel_setup(&mut self) {
        if !self.movrel_on {
            return;
        }
        let p = self.x.p;
        let (mut lo, mut hi) = (u16::MAX, 0u16);
        let mut has = vec![false; p.blocks.len()];
        for (b, block) in p.blocks.iter().enumerate() {
            if self.block[b].is_none() {
                continue;
            }
            for (i, inst) in block.insts.iter().enumerate() {
                if !is_movrel(inst.name()) {
                    continue;
                }
                let inside = self
                    .sections
                    .get(&b)
                    .is_some_and(|s| s.iter().any(|(&start, sec)| start < i && i < sec.end));
                if inside {
                    return;
                }
                let Some((src, dst)) = bases(inst) else {
                    continue;
                };
                for reg in src.into_iter().chain(dst) {
                    let n = relative_span(reg, p.vgprs);
                    if n > 0 {
                        lo = lo.min(u16::from(reg));
                        hi = hi.max(u16::from(reg) + n);
                    }
                }
                has[b] = true;
            }
        }
        if hi <= lo || hi - lo > MOST {
            return;
        }
        // The blocks from which a relative move can be reached.
        let mut reach = has;
        let mut changed = true;
        while changed {
            changed = false;
            for b in 0..p.blocks.len() {
                if !reach[b] && p.blocks[b].exit.successors().iter().any(|&s| reach[s]) {
                    reach[b] = true;
                    changed = true;
                }
            }
        }
        let after = p
            .blocks
            .iter()
            .map(|block| block.exit.successors().iter().any(|&s| reach[s]))
            .collect();
        let n = hi - lo;
        let ty = self.s.m.array(u32::from(n), self.s.t.i32);
        // Block 0 is the function's entry, whatever `counted` put in front of
        // the program's own entry.
        let ptr = self.s.m.alloca(0, ty);
        let slots = (0..n)
            .map(|k| {
                let k = self.s.m.i32(u32::from(k));
                self.s.m.element(0, ptr, k)
            })
            .collect();
        let mut dirty = BTreeMap::new();
        for &(reg, v) in &p.inputs {
            if let Reg::V(r) = reg
                && (lo..hi).contains(&u16::from(r))
            {
                dirty.insert(u16::from(r) - lo, v);
            }
        }
        self.movrel = Some(Array {
            lo: lo as u8,
            n,
            ptr,
            slots,
            dirty,
            synced: HashSet::new(),
            after,
        });
    }

    /// Notes what instructions `start..end` of IR block `b` wrote to the
    /// window's registers.
    pub(super) fn movrel_note(&mut self, b: usize, start: usize, end: usize) -> Result<(), Stop> {
        if self.movrel_failed {
            return Err(Stop::NoArray);
        }
        let p = self.x.p;
        let Some(a) = self.movrel.as_mut() else {
            return Ok(());
        };
        for inst in &p.blocks[b].insts[start..end] {
            for &(reg, v) in &inst.writes {
                if let Reg::V(r) = reg
                    && let Some(k) = u16::from(r).checked_sub(u16::from(a.lo))
                    && k < a.n
                {
                    a.dirty.insert(k, v);
                }
            }
        }
        Ok(())
    }

    /// Stores the window's registers written since the last time; false
    /// (and the lowering must be run again without the array) if one has no
    /// value.
    fn movrel_flush(&mut self) -> bool {
        let Some(a) = self.movrel.as_mut() else {
            return true;
        };
        let dirty = std::mem::take(&mut a.dirty);
        for (k, v) in dirty {
            let Some(a) = self.movrel.as_ref() else { break };
            if a.synced.contains(&v) {
                continue;
            }
            let slot = a.slots[usize::from(k)];
            let Ok(x) = self.i32_of(v) else {
                self.movrel_failed = true;
                return false;
            };
            self.s.m.store(self.cur, slot, x);
        }
        true
    }

    /// At the end of IR block `b` (before its exit).
    pub(super) fn movrel_block_end(&mut self, b: usize) -> Result<(), Stop> {
        if self.movrel_failed {
            return Err(Stop::NoArray);
        }
        let Some(a) = self.movrel.as_mut() else {
            return Ok(());
        };
        if !a.after[b] {
            a.dirty.clear();
            return Ok(());
        }
        if self.movrel_flush() {
            Ok(())
        } else {
            Err(Stop::NoArray)
        }
    }

    /// Whether the program's relative moves go through the array.
    pub(super) fn movrel_in_array(&self) -> bool {
        self.movrel.is_some()
    }

    /// A relative move through the array: the same results as the selects
    /// (an index past the window reads 0 and writes nothing).
    pub(super) fn movrel_op(&mut self, inst: &Inst, guard: Option<V>) -> Result<(), Why> {
        let m0 = self.i32_of(inst.read(Reg::S(M0)).ok_or("M0")?)?;
        let Some((src, dst)) = bases(inst) else {
            return Err("an M0-relative move");
        };
        if !self.movrel_flush() {
            return Err("a register of the relative window without a value");
        }
        let vgprs = self.x.p.vgprs;
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let value = match src {
            Some(sreg) => match relative_span(sreg, vgprs) {
                0 => zero,
                n => {
                    let (inb, at) = self.movrel_index(m0, sreg, n, None);
                    let x = self.s.m.load(c, at);
                    self.s.m.select(c, inb, x, zero)
                }
            },
            None => self.src(inst, 0)?,
        };
        let Some(dreg) = dst else {
            return self.write_i(inst, value, guard);
        };
        let c = self.cur;
        let n = relative_span(dreg, vgprs);
        if n == 0 {
            return Ok(());
        }
        let (inb, at) = self.movrel_index(m0, dreg, n, guard);
        // Past the window (or outside the guard): the element at the base
        // stored back as it is.
        let old = self.s.m.load(c, at);
        let x = self.s.m.select(c, inb, value, old);
        self.s.m.store(c, at, x);
        let first = usize::from(dreg - self.movrel.as_ref().expect("array").lo);
        for k in 0..usize::from(n) {
            let Some(w) = inst.write(Reg::V(dreg + k as u8)) else {
                break;
            };
            let a = self.movrel.as_mut().expect("array");
            a.synced.insert(w);
            let slot = a.slots[first + k];
            let x = self.s.m.load(c, slot);
            self.vals.insert(w, Val::I32(x));
        }
        Ok(())
    }

    /// Whether `m0` is inside the `n` registers from `base` (and `guard`
    /// holds), and the element of `base + m0` then, of `base` otherwise.
    fn movrel_index(&mut self, m0: V, base: u8, n: u16, guard: Option<V>) -> (V, V) {
        let c = self.cur;
        let (lo, ptr) = {
            let a = self.movrel.as_ref().expect("array");
            (a.lo, a.ptr)
        };
        let count = self.s.m.i32(u32::from(n));
        let mut inb = self.s.m.cmp(c, pred::IULT, m0, count);
        if let Some(g) = guard {
            inb = self.s.m.bin(c, Bin::And, inb, g);
        }
        let off = self.s.m.i32(u32::from(base - lo));
        let at = self.s.m.bin(c, Bin::Add, m0, off);
        let at = self.s.m.select(c, inb, at, off);
        (inb, self.s.m.element(c, ptr, at))
    }
}
