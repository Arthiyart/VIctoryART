//! The console's ray-tracing node test, `image_bvh_intersect_ray` and
//! `image_bvh64_intersect_ray`, as inline DXIL: the host has no instruction
//! that tests one ray against one node of the title's own structures.
//!
//! [`crate::bvh`] says what the instruction computes and is the reference:
//! the code made here does the same float operations in the same order
//! (DXIL float operations carry no fast-math flags, so the host may not
//! reorder or fuse them), and the tests in `intersect_tests.rs` run it on
//! the card against the reference.
//!
//! The title's nodes are in title memory, named by address: they are read
//! through the host's copies of title memory ([`Lower::memory`]), one look
//! in its directory per node (two for a 128-byte box node).
//!
//! Shape of the code, under the instruction's lane guard:
//!
//! ```text
//! kind = pointer & 7
//! box (4, 5):  4 child pointers; 24 box floats (kind 5) or 24 halves widened (kind 4);
//!              four slab tests; the sorting network
//! triangle (0-3): the id dword, three vertices at the bytes it names; the watertight test
//! other (6, 7): all ones (-1, as the hardware returns)
//! ```
//!
//! Each lane reads only the dwords its node's kind needs: 28 for a 32-bit
//! box node, 16 for a 16-bit one, 10 for a triangle.

use super::{Attr, Bin, Fields, Inst, Lower, NULL, Operand, Reg, RootType, Term, V, Value, Why, flags, pred};
use crate::bvh;
use crate::resource::BvhNodes;

#[cfg(test)]
thread_local! {
    /// The tests' stand-in for title memory ([`Lower::bvh_memory`]): a
    /// heap slot holding a raw buffer, and the title address of its first
    /// byte. (The card tests have no host to keep copies of title memory
    /// and their directory.)
    pub(in crate::emit) static TEST_MEMORY: std::cell::Cell<Option<(u32, u64)>> =
        const { std::cell::Cell::new(None) };
    /// The tests' way to translate as with `VICTORY_BVH_MISS=1`
    /// ([`bvh_miss`]).
    pub(in crate::emit) static TEST_MISS: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// Where the instruction's node is.
#[derive(Clone, Copy)]
enum NodeAt {
    /// At this byte of a raw buffer of the host.
    Buffer { handle: V, byte: V },
    /// In title memory: the raw view of the host copy holding the node's
    /// first 64 bytes and the node's byte in it ([`Lower::bvh_memory`]),
    /// the node's address, for the second half of a 128-byte node,
    /// whether there is a copy, and with the waterfall
    /// (`VICTORY_MEMORY_WATERFALL`) the heap slot of the copy's view
    /// (From Whiplash-AMD 2026.11.30 (whiplash-amd-source.zip)).
    Memory { handle: V, byte: V, low: V, high: V, mapped: V, slot: Option<V> },
}

/// The ray operands, as floats.
struct Ray {
    extent: V,
    origin: [V; 3],
    direction: [V; 3],
    inverse: [V; 3],
    /// Units in the last place boxes grow by (the descriptor's, 0: none).
    grow: u32,
}

thread_local! {
    /// Whether the program being translated traces shadow rays
    /// ([`occlusion_program`]); set by [`crate::emit::translate`] for each
    /// container. From trustno1-coder/VIctory-NVIDIA 8e53c2c512.
    pub(in crate::emit) static OCCLUSION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Notes whether `container` is a program of the title's shadow rays
/// ([`OCCLUSION`]), before it is translated.
pub(in crate::emit) fn note_program(container: &[u8]) {
    OCCLUSION.set(occlusion_program(container));
}

/// Whether a program's rays are shadow rays: `CS_RaytraceShadows_*` (the
/// `_Mixed` variant, `0873f80dd84a3c5c`, among them). Such a program marks a
/// ray occluded only when its walk ends on a triangle (it writes the ray's
/// entry, with bit 15 set, on a hit and leaves it as it was otherwise), so
/// with [`bvh_miss`] every ray it traces counts as unshadowed: in shade, after
/// the title's filter, a regular grid of white dots on walls, skin and
/// clothes. `VICTORY_SHADOW_RAYS_LIT=1`: as before, its rays miss too.
/// Acts only under [`bvh_miss`] (never with the structure builder on).
/// From trustno1-coder/VIctory-NVIDIA 8e53c2c512.
pub(in crate::emit) fn occlusion_program(container: &[u8]) -> bool {
    const NAME: &[u8] = b"CS_RaytraceShadows";
    !shadow_rays_lit() && container.windows(NAME.len()).any(|w| w == NAME)
}

/// `VICTORY_SHADOW_RAYS_LIT=1`: shadow rays miss every node as other rays do
/// under [`bvh_miss`] ([`occlusion_program`]). Part of the translation: the
/// shader cache keys on it.
fn shadow_rays_lit() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHADOW_RAYS_LIT").is_some_and(|v| v == "1"))
}

/// The pointer a box of a shadow program gives as its one child under
/// [`bvh_miss`] ([`OCCLUSION`]): a triangle (kind 0) one node past the
/// structure's start, and not 0, which the title's walk takes for "no hit".
const OCCLUDER: u32 = 8;

/// Where along the ray the stand-in triangle is hit: just short of the ray's
/// end, so past its start, and never at infinity.
const OCCLUDER_AT: f32 = 0.996;

/// [`OCCLUDER`], for the tests.
#[cfg(test)]
pub(in crate::emit) const OCCLUDER_FOR_TESTS: u32 = OCCLUDER;

/// The lifted shadow ray's query flags ([`Lower::lift_query`]):
/// `RAY_FLAG_FORCE_OPAQUE` (1: the query judges no candidate, every triangle
/// counts) and `RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH` (4: a shadow ray
/// needs any hit, not the nearest). From readmet3xt-lab/foxhound 9280e07e2b
/// (which gives 4 alone).
const LIFT_RAY_FLAGS: u32 = 0x1 | 0x4;

/// A shadow-ray program's node-test answer where the hardware query could be
/// asked ([`Lower::lift_query`]'s rule, for the tests; the emitted code
/// computes the same): a box (`is_box`) enters one child, the synthetic
/// triangle ([`OCCLUDER`]), where the query hit and none where it missed (the
/// walk then ends with no hit); the synthetic triangle, reached only after a
/// box whose query hit, answers the stand-in's hit (`stand_in_t`, just short
/// of the ray's end: any hit is the occlusion answer). Instances and
/// procedural nodes miss. Where the query could not be asked (the host has
/// no top level of its own for the walk's structure) the title's node test
/// answers. From readmet3xt-lab/foxhound f7c1eb4404.
#[cfg(test)]
pub(in crate::emit) fn lift_answer(is_box: bool, is_triangle: bool, hit: bool, stand_in_t: u32) -> [u32; 4] {
    let none = bvh::NONE;
    if is_box {
        return [if hit { OCCLUDER } else { none }, none, none, none];
    }
    if !is_triangle {
        return bvh::MISS.map(f32::to_bits);
    }
    let found = [1.0f32, 0.25, 0.25].map(f32::to_bits);
    [stand_in_t, found[0], found[1], found[2]]
}

/// `VICTORY_BVH_MISS=1` (off by default; from rorodev6/victory-nvidia-megafork
/// 24a479d3): the node test misses every node. While the structure builder is
/// off the structures are never built, and a walk of what lies in their memory
/// is not the console's. Part of the shader cache key when on
/// (`victory-gpu`'s `shader_cache::build`).
///
/// From trustno1-coder/VIctory-NVIDIA 0721b910b: never while the title's own
/// builder runs (`VICTORY_BVH_BUILDER=1`, ray tracing on): then the
/// structures are real and the walk is the title's.
pub(in crate::emit) fn bvh_miss() -> bool {
    #[cfg(test)]
    if TEST_MISS.get() {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_BVH_MISS").is_some_and(|v| v == "1")
            && !std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1")
    })
}

/// `VICTORY_BVH_INACTIVE` (on unless `0`): a ray with a NaN in its origin,
/// direction, inverse direction or extent, or an infinite origin, is left
/// out as the hardware does ([`bvh::inactive`]): a box node returns no child
/// and a triangle the triangle miss. Before, a NaN inverse direction was
/// held to the largest finite float and could enter boxes. From
/// raylitebull's XCL f9fd4bfbc (GPL-3.0-or-later since 06f90c198). Part of
/// the shader cache key.
fn inactive_rays() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_INACTIVE").is_none_or(|v| v != "0"))
}

/// `VICTORY_BVH_GROW` (on unless `0`): boxes are grown by the units in the
/// last place the descriptor's dword 1 asks for (bits 30:23,
/// [`bvh::box_grow`]), when the code makes the descriptor from numbers. From
/// raylitebull's XCL f9fd4bfbc. Part of the shader cache key.
fn box_grow_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_GROW").is_none_or(|v| v != "0"))
}

impl<'a> Lower<'a> {
    /// `image_bvh_intersect_ray` and `image_bvh64_intersect_ray`.
    pub(super) fn bvh(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Image {
            data,
            addr,
            rsrc,
            dmask,
            a16,
            d16,
            tfe,
            lwe,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        if *a16 || *d16 || *tfe || *lwe || *dmask != 0xf {
            return Err("a ray-tracing node test with 16-bit operands or a partial result");
        }
        let wide = inst.name() == "image_bvh64_intersect_ray";
        // Operand VGPRs in order: the node pointer (two dwords in the
        // 64-bit form), the ray's extent, origin, direction and inverse
        // direction.
        let mut regs = Vec::new();
        for a in addr {
            if let Operand::Vector { reg, dwords } = *a {
                regs.extend((0..dwords).map(|k| reg + k));
            }
        }
        if regs.len() != if wide { 12 } else { 11 } {
            return Err("a ray-tracing node test's operands");
        }
        let Operand::Vector { reg: dst, .. } = *data else {
            return Err("a ray-tracing node test's result");
        };
        let site = (b, i);
        let nodes = self
            .x
            .res
            .bvh
            .iter()
            .find(|n| n.0 == site)
            .map(|n| n.1)
            .ok_or("an untracked ray-tracing structure")?;
        let (sort, barycentrics, grow) = match nodes {
            BvhNodes::Resource => (true, true, 0),
            BvhNodes::Memory { word1, word3 } => (
                word1 & bvh::BOX_SORT != 0,
                word3 & bvh::RETURN_BARYCENTRICS != 0,
                if box_grow_on() { bvh::box_grow(word1) } else { 0 },
            ),
        };
        if !barycentrics {
            // Mode 0 returns a triangle id and a hit status in the last two
            // dwords; no program of the title asks for it.
            return Err("a ray-tracing structure that returns triangle ids");
        }
        // Under the memory guard: the lanes a partial DispatchX group keeps for
        // its barriers read nothing and note no fault. From AnyXboxX
        // (LooperSalty) f48280349.
        let guard = self.memory_guard(b, i)?;
        let mut x = Vec::with_capacity(regs.len());
        for &r in &regs {
            let v = inst.read(Reg::V(r)).ok_or("an unread operand")?;
            x.push(self.i32_of(v)?);
        }
        let pointer = x[0];
        let pointer_high = wide.then(|| x[1]);
        let f: Vec<V> = x[1 + usize::from(wide)..]
            .iter()
            .map(|&v| self.as_float(v))
            .collect();
        let ray = Ray {
            extent: f[0],
            origin: [f[1], f[2], f[3]],
            direction: [f[4], f[5], f[6]],
            inverse: [f[7], f[8], f[9]],
            grow,
        };
        // `VICTORY_RT_COUNT=1`: the node test, and a walk begun or stopped
        // short here, counted ([`Lower::rt_count_site`]).
        self.rt_count_site(b, guard);
        let c = self.cur;
        if bvh_miss() {
            // From trustno1-coder/VIctory-NVIDIA 23cd9aa4c (after ac24e23ba's
            // no-hit form): every node missed, and nothing read: a box enters
            // no child, anything else is the triangle miss. Nothing is asked
            // of the directory of title memory: a look there for a node no
            // branch reads cost a directory load per test, and a page without
            // a copy was noted, so that the host made and sent up 64 KiB of
            // the card's memory for it (`take_faults`).
            let (k4, k6) = (self.s.m.i32(4), self.s.m.i32(6));
            let pair = self.s.m.bin(c, Bin::And, pointer, k6);
            let is_box = self.s.m.cmp(c, pred::EQ, pair, k4);
            let none = self.s.m.i32(bvh::NONE);
            if OCCLUSION.get() {
                // From trustno1-coder/VIctory-NVIDIA 8e53c2c512: shadow rays
                // are occluded, as the title's own structures would have them
                // in shade. A box enters one child, a triangle that every
                // triangle test hits just short of the ray's end; instances
                // and procedural nodes are missed. Nothing is read.
                let k7 = self.s.m.i32(7);
                let kind = self.s.m.bin(c, Bin::And, pointer, k7);
                let is_triangle = self.s.m.cmp(c, pred::IULT, kind, k4);
                let at = self.s.m.f32(OCCLUDER_AT.to_bits());
                let t = self.s.m.bin(c, Bin::Mul, ray.extent, at);
                let far = self.s.m.f32(1e38f32.to_bits());
                let near = self.s.m.cmp(c, pred::OLT, t, far);
                let t = self.s.m.select(c, near, t, far);
                let t = self.as_int(t);
                let hit = [1.0f32, 0.25, 0.25].map(|f| self.s.m.i32(f.to_bits()));
                let child = self.s.m.i32(OCCLUDER);
                let boxes = [child, none, none, none];
                let triangle = [t, hit[0], hit[1], hit[2]];
                for k in 0..4 {
                    let miss = self.s.m.i32(bvh::MISS[k].to_bits());
                    let leaf = self.s.m.select(c, is_triangle, triangle[k], miss);
                    let r = self.s.m.select(c, is_box, boxes[k], leaf);
                    self.write(inst, Reg::V(dst + k as u8), r, guard);
                }
                return Ok(());
            }
            for (k, miss) in bvh::MISS.into_iter().enumerate() {
                let miss = self.s.m.i32(miss.to_bits());
                let r = self.s.m.select(c, is_box, none, miss);
                self.write(inst, Reg::V(dst + k as u8), r, guard);
            }
            return Ok(());
        }
        // From ReTerryDavis/ReVIctory 925ac0a32 ([`super::super::bvh_one_fetch`]):
        // the directory is looked at inside the lane guard and for kinds 0 to
        // 5 only; the descriptor's words wait for it.
        // (Never with the miss above: that is without the builder, these
        // forms with it.)
        let one_fetch = super::super::bvh_one_fetch();
        let mut later = None;
        // `VICTORY_HW_RT_LIFT=shadows` ([`Lower::lift_query`]): where the host
        // has a top level of its own for the walk's structure (`asked`), the
        // virtual walk's answers; the title's node test, its look in the
        // directory included, only where not.
        let mut lift: Option<(V, [V; 4])> = None;
        let mut look_guard = guard;
        let at = match nodes {
            BvhNodes::Resource => {
                let src = self
                    .descriptors
                    .get(&(site, false))
                    .copied()
                    .ok_or("an untracked ray-tracing structure")?;
                let handle = self.handle(site, src, false, (11, 0))?;
                // (pointer >> 3) << 6 from the buffer's start.
                let (kind_bits, k3) = (self.s.m.i32(!7), self.s.m.i32(3));
                let byte = self.s.m.bin(c, Bin::And, pointer, kind_bits);
                let byte = self.s.m.bin(c, Bin::Shl, byte, k3);
                Some(NodeAt::Buffer { handle, byte })
            }
            BvhNodes::Memory { .. } => {
                let Operand::Scalar { code, .. } = *rsrc else {
                    return Err("a ray-tracing structure descriptor not in SGPRs");
                };
                let mut words = [pointer; 2];
                for (k, w) in words.iter_mut().enumerate() {
                    let v = inst
                        .read(Reg::S(code + k as u8))
                        .ok_or("an unread operand")?;
                    *w = self.i32_of(v)?;
                }
                if OCCLUSION.get()
                    && crate::emit::walk::lift_shadows()
                    && let Some((slot, dword)) = self.lift_view(inst, code)
                {
                    let (asked, answers) = self.lift_query(slot, dword, pointer, &ray, guard);
                    let c = self.cur;
                    let on = self.s.m.bool(true);
                    let not_asked = self.s.m.bin(c, Bin::Xor, asked, on);
                    look_guard = Some(match guard {
                        Some(g) => self.s.m.bin(c, Bin::And, g, not_asked),
                        None => not_asked,
                    });
                    lift = Some((asked, answers));
                }
                if one_fetch {
                    later = Some(words);
                    None
                } else {
                let (low, high) = self.bvh_address(words[0], words[1], pointer, pointer_high);
                // One look for the node's copy, before the branches: a
                // node is 64 bytes on 64, so its first half lies in one
                // 64 KiB page whatever its kind.
                let (handle, byte, mapped, slot) = self.bvh_memory(low, high, look_guard, Some(true));
                Some(NodeAt::Memory {
                    handle,
                    byte,
                    low,
                    high,
                    mapped,
                    slot,
                })
                }
            }
        };
        let zero = self.s.m.i32(0);
        // From Whiplash-AMD 2026.11.30 (whiplash-amd-source.zip): a walk past its limit
        // ([`Lower::walk_over`], `VICTORY_WALK_LIMIT`): the test is not made
        // (nothing read, no fault noted); no child of a box is entered, no
        // triangle hit, so the walk empties its stack and ends with what it
        // found.
        let (gate_on, outside) = match self.walk_over(b) {
            None => (guard, [zero; 4]),
            Some(over) => {
                let c = self.cur;
                let (k4o, k6o) = (self.s.m.i32(4), self.s.m.i32(6));
                let pair_o = self.s.m.bin(c, Bin::And, pointer, k6o);
                let box_o = self.s.m.cmp(c, pred::EQ, pair_o, k4o);
                let outside: [V; 4] = std::array::from_fn(|k| {
                    let none = self.s.m.i32(bvh::NONE);
                    let miss = self.s.m.i32(bvh::MISS[k].to_bits());
                    self.s.m.select(c, box_o, none, miss)
                });
                let on = self.s.m.bool(true);
                let go = self.s.m.bin(c, Bin::Xor, over, on);
                let gate_on = match guard {
                    Some(g) => self.s.m.bin(c, Bin::And, g, go),
                    None => go,
                };
                (Some(gate_on), outside)
            }
        };
        // The lifted walk's answers where they were asked: the title's test is
        // not made there (From readmet3xt-lab/foxhound 9280e07e2b).
        let (gate_on, outside) = match lift {
            None => (gate_on, outside),
            Some((asked, answers)) => {
                let c = self.cur;
                let on = self.s.m.bool(true);
                let not_asked = self.s.m.bin(c, Bin::Xor, asked, on);
                let gate_on = match gate_on {
                    Some(g) => self.s.m.bin(c, Bin::And, g, not_asked),
                    None => not_asked,
                };
                let outside: [V; 4] = std::array::from_fn(|k| self.s.m.select(c, asked, answers[k], outside[k]));
                (Some(gate_on), outside)
            }
        };
        let gate = self.begin_guarded(gate_on);
        let head = self.cur;
        let (k4, k6, k7) = (self.s.m.i32(4), self.s.m.i32(6), self.s.m.i32(7));
        let kind = self.s.m.bin(head, Bin::And, pointer, k7);
        if one_fetch {
            let results = self.bvh_fetched(at, later, pointer, pointer_high, kind, &ray, sort);
            let results: Vec<(V, V)> = results.into_iter().zip(outside).collect();
            let results = self.end_guarded(gate, &results);
            let results = self.bvh_inactive_results(results, &ray, pointer);
            for (k, &r) in results.iter().enumerate() {
                self.write(inst, Reg::V(dst + k as u8), r, guard);
            }
            return Ok(());
        }
        let at = at.expect("a node without the one fetch");
        // With `VICTORY_MEMORY_WATERFALL=1`: the test in a loop over the
        // lanes' copies (From Whiplash-AMD 2026.11.30 (whiplash-amd-source.zip)).
        let (at, waterfall) = self.bvh_waterfall_begin(at);
        let head = self.cur;
        let pair = self.s.m.bin(head, Bin::And, pointer, k6);
        let is_box = self.s.m.cmp(head, pred::EQ, pair, k4);
        let is_triangle = self.s.m.cmp(head, pred::IULT, kind, k4);
        let (box_block, leaf_block) = (self.s.m.new_block(), self.s.m.new_block());
        let (triangle_block, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s
            .m
            .terminate(head, Term::CondBr(is_box, box_block, leaf_block));
        self.s
            .m
            .terminate(leaf_block, Term::CondBr(is_triangle, triangle_block, join));
        self.cur = box_block;
        let boxes = self.bvh_boxes(at, kind, &ray, sort);
        let box_end = self.cur;
        self.s.m.terminate(box_end, Term::Br(join));
        self.cur = triangle_block;
        let triangle = self.bvh_triangle(at, kind, &ray);
        let triangle_end = self.cur;
        self.s.m.terminate(triangle_end, Term::Br(join));
        self.cur = join;
        // Kinds 6 and 7 (an instance, a procedural primitive): not known
        // what the console returns; the title's programs do not read it.
        // From trustno1-coder/VIctory-NVIDIA a26579867: the hardware returns
        // 0xFFFFFFFF in all four dwords (AMD GPURT IntersectCommon.hlsl:
        // "User defined node. HW returns -1"); a traversal tells such a node
        // by that answer and handles it itself (an instance: the ray goes
        // into the object's structure).
        // `VICTORY_BVH_NODE_ONES=0`: the triangle miss, as before.
        let other = if crate::emit::bvh_node_ones() {
            [u32::MAX; 4].map(|v| self.s.m.i32(v))
        } else {
            bvh::MISS.map(|f| self.s.m.i32(f.to_bits()))
        };
        let i32t = self.s.t.i32;
        let tested: [V; 4] = std::array::from_fn(|k| {
            let phi = self.s.m.phi(join, i32t);
            self.s.m.set_phi(
                phi,
                vec![
                    (boxes[k], box_end),
                    (triangle[k], triangle_end),
                    (other[k], leaf_block),
                ],
            );
            phi
        });
        let tested = self.bvh_waterfall_end(waterfall, tested);
        let results: Vec<(V, V)> = tested.into_iter().zip(outside).collect();
        let results = self.end_guarded(gate, &results);
        let results = self.bvh_inactive_results(results, &ray, pointer);
        for (k, &r) in results.iter().enumerate() {
            self.write(inst, Reg::V(dst + k as u8), r, guard);
        }
        Ok(())
    }

    /// Where a shadow-ray program's node test finds the title's structure
    /// (`VICTORY_HW_RT_LIFT=shadows`): the root slot of the descriptor table
    /// and the dword in it of the structure's view, when dword 0 or 1 of the
    /// test's descriptor (SGPRs from `code`) is made from a scalar load of
    /// four or eight dwords at a fixed place of a table, through the moves
    /// and masks that take its address apart (as the walk census finds it,
    /// `walk/recognize.rs`). `None`: not so found (the title's test stands).
    fn lift_view(&self, inst: &Inst, code: u8) -> Option<(u8, u32)> {
        let p = self.x.p;
        let def = |v: Value| {
            p.blocks.iter().enumerate().find_map(|(b, block)| {
                block.insts.iter().position(|x| x.writes.iter().any(|w| w.1 == v)).map(|i| (b, i))
            })
        };
        for k in 0..2u8 {
            let Some(mut v) = inst.read(Reg::S(code + k)) else { continue };
            for _ in 0..4 {
                let Some((b, i)) = def(v) else { break };
                let d = &p.blocks[b].insts[i];
                match d.name() {
                    "s_load_dwordx4" | "s_load_dwordx8" => {
                        let a = self.scalar.get(&(b, i))?;
                        let rp = self.x.native.layout.get(a.param)?;
                        if rp.root != RootType::Table || a.dynamic.is_some() || a.offset % 4 != 0 {
                            return None;
                        }
                        return Some((rp.slot, a.offset / 4));
                    }
                    "s_and_b32" | "s_or_b32" | "s_mov_b32" | "s_lshr_b64" | "s_lshl_b64" | "s_bfe_u32" | "s_lshr_b32" => {
                        let Fields::Sop { src, .. } = &d.fields else { break };
                        let next = src.iter().find_map(|s| match *s {
                            Operand::Scalar { code, .. } if code != NULL => d.read(Reg::S(code)),
                            _ => None,
                        });
                        match next {
                            Some(w) => v = w,
                            None => break,
                        }
                    }
                    _ => break,
                }
            }
        }
        None
    }

    /// The hardware query of a shadow-ray program's node test, the virtual
    /// one-node walk (`VICTORY_HW_RT_LIFT=shadows`, [`crate::emit::walk::lift_shadows`]).
    /// The host binds its own top level for the title's structure at the
    /// view `slot`/`dword` names as the root SRV `t<SLOT_STRUCTURE>`
    /// (`victory_gpu::dxr::query`), and sets the user-data word
    /// `USER_STRUCTURE` to 1 when it did, 0 when it bound the empty one:
    /// `asked` is that word, never a trace without the host's own structure.
    /// At a box node, for the lanes that run (`guard`) and only where asked,
    /// the test's own ray (origin, direction, its extent as the end; opaque,
    /// any hit) is traced; once a walk, since the box's only child is the
    /// synthetic triangle. The answers where asked are [`lift_answer`]'s.
    /// Starts in the current block and leaves `self.cur` at the block after
    /// it. From readmet3xt-lab/foxhound 9280e07e2b and f7c1eb4404 (there the
    /// top level is compared with the descriptor's address at run time; here
    /// the host binds the one for the view the descriptor is loaded from).
    fn lift_query(&mut self, slot: u8, dword: u32, pointer: V, ray: &Ray, guard: Option<V>) -> (V, [V; 4]) {
        use super::super::rayquery::{COMMITTED_NOTHING, COMMITTED_TRIANGLE_HIT, InlineRay, State};
        use super::super::shader::{SLOT_STRUCTURE, USER_STRUCTURE};
        let word = self.host_word(RootType::Other(USER_STRUCTURE), slot, dword);
        let structure = self.s.structure_handle(SLOT_STRUCTURE);
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let asked = self.s.m.cmp(c, pred::NE, word, zero);
        let (k4, k6, k7) = (self.s.m.i32(4), self.s.m.i32(6), self.s.m.i32(7));
        let pair = self.s.m.bin(c, Bin::And, pointer, k6);
        let is_box = self.s.m.cmp(c, pred::EQ, pair, k4);
        let kind = self.s.m.bin(c, Bin::And, pointer, k7);
        let is_triangle = self.s.m.cmp(c, pred::IULT, kind, k4);
        let at_box = self.s.m.bin(c, Bin::And, asked, is_box);
        let run = match guard {
            Some(g) => self.s.m.bin(c, Bin::And, g, at_box),
            None => at_box,
        };
        let gate = self.begin_guarded(Some(run));
        let head = self.cur;
        let query = self.s.ray_query(head, LIFT_RAY_FLAGS);
        let (mask, t_min) = (self.s.m.i32(0xff), self.s.m.f32(0.0f32.to_bits()));
        let inline = InlineRay {
            flags: zero,
            mask,
            origin: ray.origin,
            t_min,
            direction: ray.direction,
            t_max: ray.extent,
        };
        self.s.trace_ray_inline(head, query, structure, &inline);
        let (walk, after) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(head, Term::Br(walk));
        let more = self.s.ray_query_proceed(walk, query);
        self.s.m.terminate(walk, Term::CondBr(more, walk, after));
        self.cur = after;
        let status = self.s.ray_query_state(after, query, State::CommittedStatus);
        let nothing = self.s.m.i32(COMMITTED_NOTHING);
        let status = self.end_guarded(gate, &[(status, nothing)])[0];
        let c = self.cur;
        let triangle_hit = self.s.m.i32(COMMITTED_TRIANGLE_HIT);
        let found = self.s.m.cmp(c, pred::EQ, status, triangle_hit);
        // The synthetic triangle's hit, as the stand-in's ([`OCCLUSION`]).
        let at = self.s.m.f32(OCCLUDER_AT.to_bits());
        let t = self.s.m.bin(c, Bin::Mul, ray.extent, at);
        let far = self.s.m.f32(1e38f32.to_bits());
        let near = self.s.m.cmp(c, pred::OLT, t, far);
        let t = self.s.m.select(c, near, t, far);
        let t = self.as_int(t);
        let hit = [1.0f32, 0.25, 0.25].map(|f| self.s.m.i32(f.to_bits()));
        let (none, occluder) = (self.s.m.i32(bvh::NONE), self.s.m.i32(OCCLUDER));
        let child = self.s.m.select(c, found, occluder, none);
        let boxes = [child, none, none, none];
        let triangle = [t, hit[0], hit[1], hit[2]];
        let answers = std::array::from_fn(|k| {
            let miss = self.s.m.i32(bvh::MISS[k].to_bits());
            let leaf = self.s.m.select(c, is_triangle, triangle[k], miss);
            self.s.m.select(c, is_box, boxes[k], leaf)
        });
        (asked, answers)
    }

    /// `results` of the node test, or for an inactive ray ([`inactive_rays`],
    /// [`bvh::inactive`]) no child for a box node and the triangle miss for
    /// a triangle (kinds 6 and 7 keep theirs). Made in the current block.
    /// From raylitebull's XCL f9fd4bfbc.
    fn bvh_inactive_results(&mut self, results: Vec<V>, ray: &Ray, pointer: V) -> Vec<V> {
        if !inactive_rays() {
            return results;
        }
        let c = self.cur;
        let mut bad = self.is_nan_f32(ray.extent);
        let (mask, inf) = (self.s.m.i32(0x7fff_ffff), self.s.m.i32(0x7f80_0000));
        for a in 0..3 {
            // Not finite: the exponent all ones.
            let bits = self.as_int(ray.origin[a]);
            let abs = self.s.m.bin(c, Bin::And, bits, mask);
            let o = self.s.m.cmp(c, pred::IUGE, abs, inf);
            let d = self.is_nan_f32(ray.direction[a]);
            let i = self.is_nan_f32(ray.inverse[a]);
            for x in [o, d, i] {
                bad = self.s.m.bin(c, Bin::Or, bad, x);
            }
        }
        let (k4, k6, k7) = (self.s.m.i32(4), self.s.m.i32(6), self.s.m.i32(7));
        let pair = self.s.m.bin(c, Bin::And, pointer, k6);
        let is_box = self.s.m.cmp(c, pred::EQ, pair, k4);
        let kind = self.s.m.bin(c, Bin::And, pointer, k7);
        let is_triangle = self.s.m.cmp(c, pred::IULT, kind, k4);
        let none_box = self.s.m.bin(c, Bin::And, bad, is_box);
        let missed = self.s.m.bin(c, Bin::And, bad, is_triangle);
        let none = self.s.m.i32(bvh::NONE);
        results
            .into_iter()
            .zip(bvh::MISS)
            .map(|(r, m)| {
                let m = self.s.m.i32(m.to_bits());
                let r = self.s.m.select(c, none_box, none, r);
                self.s.m.select(c, missed, m, r)
            })
            .collect()
    }

    /// A box's six coordinates grown outwards by `g` units in the last place
    /// ([`bvh::grow_down`] for the minimum, [`bvh::grow_up`] for the
    /// maximum). From raylitebull's XCL f9fd4bfbc.
    fn bvh_grown_box(&mut self, bx: [V; 6], g: u32) -> [V; 6] {
        if g == 0 {
            return bx;
        }
        std::array::from_fn(|a| self.bvh_grow(bx[a], g, a < 3))
    }

    /// `x` (as a float) moved `g` units in the last place towards +infinity,
    /// or towards -infinity with `down`.
    fn bvh_grow(&mut self, x: V, g: u32, down: bool) -> V {
        let c = self.cur;
        let sign = self.s.m.i32(0x8000_0000);
        let mut u = self.as_int(x);
        if down {
            u = self.s.m.bin(c, Bin::Xor, u, sign);
        }
        let (mask, inf, gv, zero) = (
            self.s.m.i32(0x7fff_ffff),
            self.s.m.i32(0x7f80_0000),
            self.s.m.i32(g),
            self.s.m.i32(0),
        );
        let mag = self.s.m.bin(c, Bin::And, u, mask);
        let finite = self.s.m.cmp(c, pred::IULT, mag, inf);
        let signed = self.s.m.bin(c, Bin::And, u, sign);
        let negative = self.s.m.cmp(c, pred::NE, signed, zero);
        let nonzero = self.s.m.cmp(c, pred::NE, mag, zero);
        let negative = self.s.m.bin(c, Bin::And, negative, nonzero);
        let sum = self.s.m.bin(c, Bin::Add, mag, gv);
        let over = self.s.m.cmp(c, pred::IUGT, sum, inf);
        let up = self.s.m.select(c, over, inf, sum);
        let more = self.s.m.cmp(c, pred::IUGT, mag, gv);
        let less = self.s.m.bin(c, Bin::Sub, mag, gv);
        let stays = self.s.m.bin(c, Bin::Or, less, sign);
        let crossed = self.s.m.bin(c, Bin::Sub, gv, mag);
        let toward = self.s.m.select(c, more, stays, crossed);
        let grown = self.s.m.select(c, negative, toward, up);
        let mut r = self.s.m.select(c, finite, grown, u);
        if down {
            r = self.s.m.bin(c, Bin::Xor, r, sign);
        }
        self.as_float(r)
    }

    /// Title memory at `low`/`high` for a node's bytes: the raw view of the
    /// host copy holding the address and the byte in that view
    /// ([`Lower::memory`]: a page the host has no copy of reads zeros and
    /// is left for the host to fetch, for lanes that run).
    /// With the waterfall ([`Lower::waterfall_here`]) also the heap slot of
    /// the copy's view (From Whiplash-AMD 2026.11.30 (whiplash-amd-source.zip)).
    ///
    /// `near`: with [`Lower::memory_shares`] (`VICTORY_MEMORY_NEAR=1`) the
    /// look of an earlier load of the node's page is taken where there is
    /// one ([`Lower::memory_near`]); `Some(true)`: the code is in no branch
    /// of the instruction's own, and the loads after it may take the node's
    /// page from this look. `None`: a look of its own (the second half of a
    /// node that ends a page). From fxceless/victory-fork f299fba1a0.
    fn bvh_memory(&mut self, low: V, high: V, guard: Option<V>, near: Option<bool>) -> (V, V, V, Option<V>) {
        #[cfg(test)]
        if let Some((slot, base)) = TEST_MEMORY.get() {
            // The buffer at heap slot `slot` holds the bytes from title
            // address `base` on; any other address reads past its end,
            // which is zeros.
            let c = self.cur;
            let slot = self.s.m.i32(slot);
            let handle = self.s.heap_handle(c, slot, false, false, (11, 0));
            let (base_low, base_high) =
                (self.s.m.i32(base as u32), self.s.m.i32((base >> 32) as u32));
            let at = self.s.m.bin(c, Bin::Sub, low, base_low);
            let in_low = self.s.m.cmp(c, pred::IUGE, low, base_low);
            let in_high = self.s.m.cmp(c, pred::EQ, high, base_high);
            let inside = self.s.m.bin(c, Bin::And, in_low, in_high);
            let outside = self.s.m.i32(0xffff_ff00);
            let at = self.s.m.select(c, inside, at, outside);
            return (handle, at, inside, self.waterfall_here().then_some(slot));
        }
        // `VICTORY_MEMORY_NEAR_WATERFALL=1`: the node's look shared as
        // `memory_near` shares it, the waterfall over its slot as below.
        if let Some(record) = near
            && self.waterfall_shares()
        {
            let (slot, byte, mapped) = self.memory_near_slot(low, high, (low, high), guard, record);
            let handle = self.memory_handle_at(slot, true);
            return (handle, byte, mapped, Some(slot));
        }
        if self.waterfall_here() {
            let (slot, byte) = self.memory_slot(low, high, guard, false);
            let mapped = self.page_there.expect("memory says");
            let handle = self.memory_handle_at(slot, true);
            return (handle, byte, mapped, Some(slot));
        }
        if let Some(record) = near
            && self.memory_shares()
        {
            let (handle, byte, mapped) = self.memory_near(low, high, (low, high), guard, record);
            return (handle, byte, mapped, None);
        }
        let (handle, byte) = self.memory(low, high, guard, false);
        let mapped = self.page_there.expect("memory says");
        (handle, byte, mapped, None)
    }

    /// The view at heap slot `slot` of title memory, the wave's
    /// ([`Lower::memory_handle_at`]). From Whiplash-AMD 2026.11.30 (whiplash-amd-source.zip).
    fn bvh_handle(&mut self, slot: V) -> V {
        #[cfg(test)]
        if TEST_MEMORY.get().is_some() {
            return self.s.heap_handle(self.cur, slot, false, false, (11, 0));
        }
        self.memory_handle_at(slot, false)
    }

    /// With the waterfall, for a node in title memory: a loop over the
    /// copies the lanes' nodes are in, entered here; each round the lanes
    /// whose node is in the first one's copy go on with that copy's view as
    /// the wave's. The node with that view, and what
    /// [`Self::bvh_waterfall_end`] needs; `at` as it is otherwise.
    ///
    /// Lanes whose nodes are in one copy go together, once per copy, as the
    /// console's own waterfalls do: with the copy's view known to be the
    /// wave's, the host reads its descriptor once for all the node's loads.
    /// Given the view per lane it read the descriptor again around every
    /// load, in a loop of its own each (most of a trace's time on the card).
    /// The loop holds the test (a body after the loop, entered from its
    /// header, ran once for all lanes with the first lane's view).
    /// From Whiplash-AMD 2026.11.30 (whiplash-amd-source.zip).
    fn bvh_waterfall_begin(&mut self, at: NodeAt) -> (NodeAt, Option<(usize, usize, V)>) {
        let NodeAt::Memory { slot: Some(slot), low, high, byte, mapped, .. } = at else {
            return (at, None);
        };
        let (header, body, latch) = (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
        let c = self.cur;
        self.s.m.terminate(c, Term::Br(header));
        self.s.flags |= flags::WAVE_OPS;
        let i32t = self.s.t.i32;
        let first = self.s.op(header, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[slot]);
        self.s.m.tag(first, crate::emit::bitcode::Tag::Waterfall);
        let mine = self.s.m.cmp(header, pred::EQ, slot, first);
        self.s.m.terminate(header, Term::CondBr(mine, body, latch));
        self.cur = body;
        let handle = self.bvh_handle(first);
        (NodeAt::Memory { handle, byte, low, high, mapped, slot: Some(first) }, Some((header, latch, mine)))
    }

    /// The end of [`Self::bvh_waterfall_begin`]'s loop: each lane's
    /// `results` after it, from the current block.
    fn bvh_waterfall_end(&mut self, loop_: Option<(usize, usize, V)>, results: [V; 4]) -> [V; 4] {
        let Some((header, latch, mine)) = loop_ else {
            return results;
        };
        let exit = self.s.m.new_block();
        let end = self.cur;
        self.s.m.terminate(end, Term::Br(latch));
        let i32t = self.s.t.i32;
        let out = results.map(|r| {
            let (phi, none) = (self.s.m.phi(latch, i32t), self.s.m.undef(i32t));
            self.s.m.set_phi(phi, vec![(r, end), (none, header)]);
            phi
        });
        self.s.m.terminate(latch, Term::CondBr(mine, exit, header));
        self.cur = exit;
        out
    }

    /// The node test with one fetch of the node's first 64 bytes
    /// ([`super::super::bvh_one_fetch`]): from the lane guard's block (`self.cur`),
    /// the four result dwords. `at`: a node in a host buffer; else the
    /// descriptor's first two words (`later`), and the directory is looked at
    /// only for kinds 0 to 5.
    ///
    /// From ReTerryDavis/ReVIctory 925ac0a32.
    #[allow(clippy::too_many_arguments)]
    fn bvh_fetched(
        &mut self,
        at: Option<NodeAt>,
        later: Option<[V; 2]>,
        pointer: V,
        pointer_high: Option<V>,
        kind: V,
        ray: &Ray,
        sort: bool,
    ) -> [V; 4] {
        let head = self.cur;
        let (k4, k6) = (self.s.m.i32(4), self.s.m.i32(6));
        let valid = self.s.m.cmp(head, pred::IULT, kind, k6);
        let (valid_block, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(head, Term::CondBr(valid, valid_block, join));
        self.cur = valid_block;
        let at = match (at, later) {
            (Some(at), _) => at,
            (None, Some(words)) => {
                let (low, high) = self.bvh_address(words[0], words[1], pointer, pointer_high);
                // One look for the node's copy, before the box/triangle
                // branch: a node is 64 bytes on 64, so its first half lies in
                // one 64 KiB page whatever its kind.
                let (handle, byte, mapped, slot) = self.bvh_memory(low, high, None, Some(false));
                NodeAt::Memory { handle, byte, low, high, mapped, slot }
            }
            (None, None) => unreachable!(),
        };
        // With `VICTORY_MEMORY_WATERFALL=1`: the reads and the test in a loop
        // over the lanes' copies (From Whiplash-AMD 2026.11.30 (whiplash-amd-source.zip)).
        let (at, waterfall) = self.bvh_waterfall_begin(at);
        // Boxes (kinds 4, 5) and triangles (0 to 3) both read bytes 0 to 63:
        // all 16 dwords at once, before the lanes part.
        let first = self.bvh_fetch_words(at, 0, 16);
        let branch = self.cur;
        let is_box = self.s.m.cmp(branch, pred::IUGE, kind, k4);
        let (box_block, triangle_block) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(branch, Term::CondBr(is_box, box_block, triangle_block));
        self.cur = box_block;
        // (With the waterfall both go to the loop's own join first.)
        let tested = if waterfall.is_some() { self.s.m.new_block() } else { join };
        let boxes = self.bvh_boxes_fetched(at, &first, kind, ray, sort);
        let box_end = self.cur;
        self.s.m.terminate(box_end, Term::Br(tested));
        self.cur = triangle_block;
        let triangle = self.bvh_triangle_fetched(&first, kind, ray);
        let triangle_end = self.cur;
        self.s.m.terminate(triangle_end, Term::Br(tested));
        let (boxes, triangle, box_end, triangle_end) = if waterfall.is_some() {
            self.cur = tested;
            let i32t = self.s.t.i32;
            let r: [V; 4] = std::array::from_fn(|k| {
                let phi = self.s.m.phi(tested, i32t);
                self.s.m.set_phi(phi, vec![(boxes[k], box_end), (triangle[k], triangle_end)]);
                phi
            });
            let r = self.bvh_waterfall_end(waterfall, r);
            let exit = self.cur;
            self.s.m.terminate(exit, Term::Br(join));
            (r, r, exit, usize::MAX)
        } else {
            (boxes, triangle, box_end, triangle_end)
        };
        self.cur = join;
        // Kinds 6 and 7 (an instance, a procedural primitive): as the test
        // without the one fetch answers them (all ones with
        // `crate::emit::bvh_node_ones`, trustno1-coder/VIctory-NVIDIA
        // a26579867; else the triangle miss). They read nothing here.
        let other = if crate::emit::bvh_node_ones() {
            [u32::MAX; 4].map(|v| self.s.m.i32(v))
        } else {
            bvh::MISS.map(|f| self.s.m.i32(f.to_bits()))
        };
        let i32t = self.s.t.i32;
        std::array::from_fn(|k| {
            let phi = self.s.m.phi(join, i32t);
            self.s.m.set_phi(
                phi,
                if triangle_end == usize::MAX {
                    vec![(boxes[k], box_end), (other[k], head)]
                } else {
                    vec![(boxes[k], box_end), (triangle[k], triangle_end), (other[k], head)]
                },
            );
            phi
        })
    }

    /// `count` dwords of a node from its byte `offset`, aligned to 16 bytes
    /// where the offset is.
    fn bvh_fetch_words(&mut self, at: NodeAt, offset: u32, count: u32) -> Vec<V> {
        let (handle, byte) = match at {
            NodeAt::Buffer { handle, byte } | NodeAt::Memory { handle, byte, .. } => (handle, byte),
        };
        let align = if offset.is_multiple_of(16) { 16 } else { 4 };
        self.raw_load_words(handle, byte, None, offset, count, align)
    }

    /// The 24 box words of a 128-byte node past its first 64 bytes (its
    /// bytes 64-111), and whether their page has a copy (None for a node in
    /// a host buffer). Goes on in another block.
    ///
    /// In title memory the second half is in the first half's page, and so
    /// at 64 bytes on in the same copy, unless the node starts in the last
    /// 64 bytes of a 64 KiB page: only then is the directory looked at
    /// again and another copy's view taken (in a branch the lanes of a node
    /// in one page skip). [`super::super::bvh_page_reuse`] off: always, as before.
    /// From ReTerryDavis/ReVIctory d6b7c52d4.
    fn bvh_second_words(&mut self, at: NodeAt) -> (Vec<V>, Option<V>) {
        let NodeAt::Memory { low, mapped, .. } = at else {
            let second = self.bvh_second_half(at);
            return (self.bvh_node_words(second, None, 0, 12), None);
        };
        if !super::super::bvh_page_reuse() {
            let second = self.bvh_second_half(at);
            let NodeAt::Memory { mapped, .. } = second else { unreachable!() };
            return (self.bvh_node_words(second, None, 0, 12), Some(mapped));
        }
        // Read as if in the same page: right unless the node crosses into
        // the next one, where these reads are replaced below (they stay in
        // the view, or read zeros past its end).
        let near = self.bvh_node_words(at, None, 64, 12);
        let from = self.cur;
        let (page, last) = (self.s.m.i32(0xFFFF), self.s.m.i32(0x1_0000 - 64));
        let within = self.s.m.bin(from, Bin::And, low, page);
        let crosses = self.s.m.cmp(from, pred::IUGE, within, last);
        let (look, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(from, Term::CondBr(crosses, look, join));
        self.cur = look;
        let second = self.bvh_second_half(at);
        let far = self.bvh_node_words(second, None, 0, 12);
        let NodeAt::Memory { mapped: far_mapped, .. } = second else { unreachable!() };
        let look_end = self.cur;
        self.s.m.terminate(look_end, Term::Br(join));
        self.cur = join;
        let i32t = self.s.t.i32;
        let words = near
            .iter()
            .zip(&far)
            .map(|(&n, &f)| {
                let phi = self.s.m.phi(join, i32t);
                self.s.m.set_phi(phi, vec![(n, from), (f, look_end)]);
                phi
            })
            .collect();
        let i1t = self.s.m.type_of(mapped);
        let there = self.s.m.phi(join, i1t);
        self.s.m.set_phi(there, vec![(mapped, from), (far_mapped, look_end)]);
        (words, Some(there))
    }

    /// The second 64 bytes of a 128-byte node: in a page, and in a copy, of
    /// their own maybe. Goes on in another block.
    fn bvh_second_half(&mut self, at: NodeAt) -> NodeAt {
        match at {
            NodeAt::Buffer { handle, byte } => {
                let size = self.s.m.i32(64);
                let byte = self.s.m.bin(self.cur, Bin::Add, byte, size);
                NodeAt::Buffer { handle, byte }
            }
            NodeAt::Memory { low, high, .. } => {
                let (low, high) = self.address_plus(low, high, 64);
                // Every lane in this block runs the instruction.
                let (handle, byte, mapped, slot) = self.bvh_memory(low, high, None, None);
                NodeAt::Memory {
                    handle,
                    byte,
                    low,
                    high,
                    mapped,
                    slot,
                }
            }
        }
    }

    /// `count` dwords of 64 bytes of a node from their byte `base` + `offset`
    /// (`base` computed, `offset` fixed), read four at a time.
    fn bvh_node_words(&mut self, at: NodeAt, base: Option<V>, offset: u32, count: u32) -> Vec<V> {
        let (undef, align) = (self.s.m.undef(self.s.t.i32), self.s.m.i32(4));
        let (handle, start_byte) = match at {
            NodeAt::Buffer { handle, byte } | NodeAt::Memory { handle, byte, .. } => (handle, byte),
        };
        let mut out = Vec::with_capacity(count as usize);
        for start in (0..count).step_by(4) {
            let n = (count - start).min(4);
            let node_byte = offset + 4 * start;
            let mut byte = start_byte;
            let c = self.cur;
            if let Some(b) = base {
                byte = self.s.m.bin(c, Bin::Add, byte, b);
            }
            let k = self.s.m.i32(node_byte);
            let byte = self.s.m.bin(c, Bin::Add, byte, k);
            let mask = self.s.m.i8((1u8 << n) - 1);
            let r = self.s.op(
                c,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                self.s.t.res_ret,
                139,
                &[handle, byte, undef, mask, align],
            );
            for k in 0..n {
                let f = self.s.m.extract(c, r, k);
                out.push(self.as_int(f));
            }
        }
        out
    }

    /// The node's title address, [`bvh::node_address`]: the descriptor's
    /// base (dword 0 and the low byte of dword 1, in 256-byte units) plus
    /// `(pointer >> 3) << 6`.
    fn bvh_address(&mut self, word0: V, word1: V, pointer: V, pointer_high: Option<V>) -> (V, V) {
        let c = self.cur;
        let i64t = self.s.m.int(64);
        let (zero, byte) = (self.s.m.i32(0), self.s.m.i32(0xff));
        let base_high = self.s.m.bin(c, Bin::And, word1, byte);
        let base = self.join64(word0, base_high);
        let k8 = self.s.m.int_const(i64t, 8);
        let base = self.s.m.bin(c, Bin::Shl, base, k8);
        let p = self.join64(pointer, pointer_high.unwrap_or(zero));
        let (k3, k6) = (self.s.m.int_const(i64t, 3), self.s.m.int_const(i64t, 6));
        let p = self.s.m.bin(c, Bin::LShr, p, k3);
        let p = self.s.m.bin(c, Bin::Shl, p, k6);
        let a = self.s.m.bin(c, Bin::Add, base, p);
        self.s.flags |= flags::INT64;
        self.split64(a)
    }

    /// The box test ([`bvh::boxes`]): four result dwords. Starts in the
    /// current block and leaves `self.cur` at the block it ends in.
    fn bvh_boxes(&mut self, at: NodeAt, kind: V, ray: &Ray, sort: bool) -> [V; 4] {
        let head = self.cur;
        let children = self.bvh_node_words(at, None, 0, 4);
        let k5 = self.s.m.i32(5);
        let wide = self.s.m.cmp(head, pred::EQ, kind, k5);
        let (wide_block, half_block) = (self.s.m.new_block(), self.s.m.new_block());
        let join = self.s.m.new_block();
        self.s
            .m
            .terminate(head, Term::CondBr(wide, wide_block, half_block));
        // 32-bit floats: 24 dwords from byte 16.
        self.cur = wide_block;
        let k16 = self.s.m.i32(16);
        let mut words = self.bvh_node_words(at, None, 16, 12);
        let (rest, second_mapped) = self.bvh_second_words(at);
        words.extend(rest);
        let floats: Vec<V> = words.iter().map(|&w| self.as_float(w)).collect();
        // (The look for the second half goes on in another block.)
        let wide_block = self.cur;
        self.s.m.terminate(wide_block, Term::Br(join));
        // 16-bit floats: 24 halves in 12 dwords from byte 16, the low half
        // of a dword first.
        self.cur = half_block;
        let words = self.bvh_node_words(at, None, 16, 12);
        let f32t = self.s.t.f32;
        let mut halves = Vec::with_capacity(24);
        for n in 0..24 {
            let mut h = words[n / 2];
            if n % 2 == 1 {
                h = self.s.m.bin(half_block, Bin::LShr, h, k16);
            }
            // The conversion reads the low 16 bits.
            halves.push(self.s.op(
                half_block,
                "legacyF16ToF32",
                Attr::ReadNone,
                f32t,
                131,
                &[h],
            ));
        }
        self.s.m.terminate(half_block, Term::Br(join));
        self.cur = join;
        // A page that is not there reads zeros, which are a child and a box:
        // no child of it is hit. (The last two boxes of a 128-byte node are in
        // its second half.)
        let there = match (at, second_mapped) {
            (NodeAt::Memory { mapped: first, .. }, Some(last)) => {
                let i1t = self.s.m.type_of(first);
                let mapped = self.s.m.phi(join, i1t);
                self.s
                    .m
                    .set_phi(mapped, vec![(last, wide_block), (first, half_block)]);
                let both = self.s.m.bin(join, Bin::And, first, mapped);
                Some([first, first, both, both])
            }
            _ => None,
        };
        let mut coords = Vec::with_capacity(24);
        for n in 0..24 {
            let phi = self.s.m.phi(join, f32t);
            self.s
                .m
                .set_phi(phi, vec![(floats[n], wide_block), (halves[n], half_block)]);
            coords.push(phi);
        }
        // Boxes grown by the descriptor's units in the last place (From
        // raylitebull's XCL f9fd4bfbc).
        if ray.grow != 0 {
            for n in 0..4 {
                let bx = std::array::from_fn(|k| coords[6 * n + k]);
                let bx = self.bvh_grown_box(bx, ray.grow);
                coords[6 * n..6 * n + 6].copy_from_slice(&bx);
            }
        }
        // The inverse direction held finite ([`bvh::boxes`]).
        let (most, least) = (
            self.s.m.f32(f32::MAX.to_bits()),
            self.s.m.f32((-f32::MAX).to_bits()),
        );
        let inverse = ray.inverse.map(|x| {
            let x = self.binary(35, x, least);
            self.binary(36, x, most)
        });
        let c = join;
        let (none, infinity, fzero) = (
            self.s.m.i32(bvh::NONE),
            self.s.m.f32(f32::INFINITY.to_bits()),
            self.s.m.f32(0),
        );
        let mut ids = [none; 4];
        let mut distances = [infinity; 4];
        for n in 0..4 {
            let bx = &coords[6 * n..6 * n + 6];
            let (mut near, mut far) = ([fzero; 3], [fzero; 3]);
            for a in 0..3 {
                let low = self.s.m.bin(c, Bin::Sub, bx[a], ray.origin[a]);
                let low = self.s.m.bin(c, Bin::Mul, low, inverse[a]);
                let high = self.s.m.bin(c, Bin::Sub, bx[3 + a], ray.origin[a]);
                let high = self.s.m.bin(c, Bin::Mul, high, inverse[a]);
                near[a] = self.binary(36, low, high);
                far[a] = self.binary(35, low, high);
            }
            let enter = self.binary(35, near[0], near[1]);
            let enter = self.binary(35, enter, near[2]);
            let leave = self.binary(36, far[0], far[1]);
            let leave = self.binary(36, leave, far[2]);
            let from = self.binary(35, enter, fzero);
            // Ordered compares: a NaN anywhere is a miss.
            let through = self.s.m.cmp(c, pred::OGE, leave, from);
            let before = self.s.m.cmp(c, pred::OLT, enter, ray.extent);
            let off = self.is_nan_f32(bx[0]);
            let on = self.s.m.bool(true);
            let on = self.s.m.bin(c, Bin::Xor, off, on);
            let hit = self.s.m.bin(c, Bin::And, through, before);
            let hit = self.s.m.bin(c, Bin::And, hit, on);
            let hit = self.bvh_not_inverted(c, bx, hit);
            let child = self.s.m.cmp(c, pred::NE, children[n], none);
            let hit = self.s.m.bin(c, Bin::And, hit, child);
            let hit = match there {
                Some(there) => self.s.m.bin(c, Bin::And, hit, there[n]),
                None => hit,
            };
            ids[n] = self.s.m.select(c, hit, children[n], none);
            distances[n] = self.s.m.select(c, hit, enter, infinity);
        }
        if sort {
            for (a, b) in [(0, 1), (2, 3), (0, 2), (1, 3), (1, 2)] {
                let swap = self.s.m.cmp(c, pred::OLT, distances[b], distances[a]);
                let (da, db) = (distances[a], distances[b]);
                distances[a] = self.s.m.select(c, swap, db, da);
                distances[b] = self.s.m.select(c, swap, da, db);
                let (ia, ib) = (ids[a], ids[b]);
                ids[a] = self.s.m.select(c, swap, ib, ia);
                ids[b] = self.s.m.select(c, swap, ia, ib);
            }
        }
        ids
    }

    /// `hit`, and not an inverted box (a minimum above its maximum on an
    /// axis) when [`bvh::inverted_miss`] asks it missed; `hit` as it is
    /// otherwise. From trustno1-coder/VIctory-NVIDIA #3067, via
    /// ByBogdy/victory-bogdy 34399c776c.
    fn bvh_not_inverted(&mut self, c: usize, bx: &[V], hit: V) -> V {
        if !bvh::inverted_miss() {
            return hit;
        }
        let mut inverted = self.s.m.cmp(c, pred::OGT, bx[0], bx[3]);
        for a in 1..3 {
            let past = self.s.m.cmp(c, pred::OGT, bx[a], bx[3 + a]);
            inverted = self.s.m.bin(c, Bin::Or, inverted, past);
        }
        let yes = self.s.m.bool(true);
        let ordered = self.s.m.bin(c, Bin::Xor, inverted, yes);
        self.s.m.bin(c, Bin::And, hit, ordered)
    }

    /// One box (`[min x, y, z, max x, y, z]`) against the ray, in the current
    /// block: the child if hit (else none) and where the ray enters it (else
    /// infinity; infinity when not sorting).
    /// From ReTerryDavis/ReVIctory 925ac0a32.
    #[allow(clippy::too_many_arguments)]
    fn bvh_test_box(&mut self, bx: [V; 6], child: V, mapped: Option<V>, ray: &Ray, inverse: [V; 3], sort: bool) -> (V, V) {
        // Grown by the descriptor's units in the last place (From
        // raylitebull's XCL f9fd4bfbc).
        let bx = self.bvh_grown_box(bx, ray.grow);
        let c = self.cur;
        let (none, infinity, fzero) = (
            self.s.m.i32(bvh::NONE),
            self.s.m.f32(f32::INFINITY.to_bits()),
            self.s.m.f32(0),
        );
        let (mut near, mut far) = ([fzero; 3], [fzero; 3]);
        for a in 0..3 {
            let low = self.s.m.bin(c, Bin::Sub, bx[a], ray.origin[a]);
            let low = self.s.m.bin(c, Bin::Mul, low, inverse[a]);
            let high = self.s.m.bin(c, Bin::Sub, bx[3 + a], ray.origin[a]);
            let high = self.s.m.bin(c, Bin::Mul, high, inverse[a]);
            near[a] = self.binary(36, low, high);
            far[a] = self.binary(35, low, high);
        }
        let enter = self.binary(35, near[0], near[1]);
        let enter = self.binary(35, enter, near[2]);
        let leave = self.binary(36, far[0], far[1]);
        let leave = self.binary(36, leave, far[2]);
        let from = self.binary(35, enter, fzero);
        // Ordered compares: a NaN anywhere is a miss.
        let through = self.s.m.cmp(c, pred::OGE, leave, from);
        let before = self.s.m.cmp(c, pred::OLT, enter, ray.extent);
        let off = self.is_nan_f32(bx[0]);
        let on = self.s.m.bool(true);
        let on = self.s.m.bin(c, Bin::Xor, off, on);
        let hit = self.s.m.bin(c, Bin::And, through, before);
        let hit = self.s.m.bin(c, Bin::And, hit, on);
        let hit = self.bvh_not_inverted(c, &bx, hit);
        let has_child = self.s.m.cmp(c, pred::NE, child, none);
        let hit = self.s.m.bin(c, Bin::And, hit, has_child);
        let hit = match mapped {
            Some(there) => self.s.m.bin(c, Bin::And, hit, there),
            None => hit,
        };
        let id = self.s.m.select(c, hit, child, none);
        let distance = if sort { self.s.m.select(c, hit, enter, infinity) } else { infinity };
        (id, distance)
    }

    /// [`Lower::bvh_boxes`] of a node whose first 64 bytes are read
    /// (`first`): each box tested as soon as it is there (the first two of a
    /// 32-bit node before its second half is read, a 16-bit node's six halves
    /// at a time), so only the four children (and distances) cross the join.
    /// From ReTerryDavis/ReVIctory 925ac0a32.
    fn bvh_boxes_fetched(&mut self, at: NodeAt, first: &[V], kind: V, ray: &Ray, sort: bool) -> [V; 4] {
        let head = self.cur;
        let (children, words) = (&first[0..4], &first[4..16]);
        // The inverse direction held finite ([`bvh::boxes`]).
        let (most, least) = (
            self.s.m.f32(f32::MAX.to_bits()),
            self.s.m.f32((-f32::MAX).to_bits()),
        );
        let inverse = ray.inverse.map(|x| {
            let x = self.binary(35, x, least);
            self.binary(36, x, most)
        });
        // A page that is not there reads zeros, which are a child and a box:
        // no child of it is hit. (The last two boxes of a 128-byte node are in
        // its second half.)
        let first_mapped = match at {
            NodeAt::Memory { mapped, .. } => Some(mapped),
            NodeAt::Buffer { .. } => None,
        };
        let k5 = self.s.m.i32(5);
        let wide = self.s.m.cmp(head, pred::EQ, kind, k5);
        let (wide_block, half_block, join) = (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(head, Term::CondBr(wide, wide_block, half_block));
        // 32-bit floats: 24 dwords from byte 16.
        self.cur = wide_block;
        let mut wide_hits = Vec::with_capacity(4);
        for n in 0..2 {
            let bx = std::array::from_fn(|k| self.as_float(words[6 * n + k]));
            wide_hits.push(self.bvh_test_box(bx, children[n], first_mapped, ray, inverse, sort));
        }
        // The second 64 bytes only when child 2 or 3 is there: none of a node
        // of two children is hit, and its second half is not read (nor its
        // page looked for, nor a fault noted). From AnyXboxX (LooperSalty)
        // f48280349.
        let from = self.cur;
        let none = self.s.m.i32(bvh::NONE);
        let both_hi = self.s.m.bin(from, Bin::And, children[2], children[3]);
        let has_hi = self.s.m.cmp(from, pred::NE, both_hi, none);
        let (hi_block, hi_join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(from, Term::CondBr(has_hi, hi_block, hi_join));
        self.cur = hi_block;
        let (rest, second_mapped) = self.bvh_second_words(at);
        let both = match (first_mapped, second_mapped) {
            (Some(first), Some(last)) => Some(self.s.m.bin(self.cur, Bin::And, first, last)),
            _ => None,
        };
        let mut hi_hits = Vec::with_capacity(2);
        for n in 0..2 {
            let bx = std::array::from_fn(|k| self.as_float(rest[6 * n + k]));
            hi_hits.push(self.bvh_test_box(bx, children[2 + n], both, ray, inverse, sort));
        }
        let hi_end = self.cur;
        self.s.m.terminate(hi_end, Term::Br(hi_join));
        self.cur = hi_join;
        let infinity = self.s.m.f32(f32::INFINITY.to_bits());
        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
        for (id, distance) in hi_hits {
            let pid = self.s.m.phi(hi_join, i32t);
            self.s.m.set_phi(pid, vec![(id, hi_end), (none, from)]);
            let pd = self.s.m.phi(hi_join, f32t);
            self.s.m.set_phi(pd, vec![(distance, hi_end), (infinity, from)]);
            wide_hits.push((pid, pd));
        }
        let wide_end = self.cur;
        self.s.m.terminate(wide_end, Term::Br(join));
        // 16-bit floats: 24 halves in 12 dwords from byte 16, the low half
        // of a dword first.
        self.cur = half_block;
        let (f32t, k16) = (self.s.t.f32, self.s.m.i32(16));
        let mut half_hits = Vec::with_capacity(4);
        for n in 0..4 {
            let bx = std::array::from_fn(|k| {
                let mut h = words[3 * n + k / 2];
                if k % 2 == 1 {
                    h = self.s.m.bin(half_block, Bin::LShr, h, k16);
                }
                // The conversion reads the low 16 bits.
                self.s.op(half_block, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[h])
            });
            half_hits.push(self.bvh_test_box(bx, children[n], first_mapped, ray, inverse, sort));
        }
        let half_end = self.cur;
        self.s.m.terminate(half_end, Term::Br(join));
        self.cur = join;
        let c = join;
        let i32t = self.s.t.i32;
        let mut ids: [V; 4] = std::array::from_fn(|n| {
            let phi = self.s.m.phi(c, i32t);
            self.s.m.set_phi(phi, vec![(wide_hits[n].0, wide_end), (half_hits[n].0, half_end)]);
            phi
        });
        if sort {
            let mut distances: [V; 4] = std::array::from_fn(|n| {
                let phi = self.s.m.phi(c, f32t);
                self.s.m.set_phi(phi, vec![(wide_hits[n].1, wide_end), (half_hits[n].1, half_end)]);
                phi
            });
            for (a, b) in [(0, 1), (2, 3), (0, 2), (1, 3), (1, 2)] {
                let swap = self.s.m.cmp(c, pred::OLT, distances[b], distances[a]);
                let (da, db) = (distances[a], distances[b]);
                distances[a] = self.s.m.select(c, swap, db, da);
                distances[b] = self.s.m.select(c, swap, da, db);
                let (ia, ib) = (ids[a], ids[b]);
                ids[a] = self.s.m.select(c, swap, ib, ia);
                ids[b] = self.s.m.select(c, swap, ia, ib);
            }
        }
        ids
    }

    /// [`Lower::bvh_triangle`] of a node whose first 64 bytes are read
    /// (`first`): the triangle's three vertices picked among the five there
    /// (12 bytes each) instead of loaded at the bytes the id names.
    /// From ReTerryDavis/ReVIctory 925ac0a32.
    fn bvh_triangle_fetched(&mut self, first: &[V], kind: V, ray: &Ray) -> [V; 4] {
        let c = self.cur;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        // The triangle's byte of the dword at byte 60: which of its
        // vertices barycentric I and J weigh.
        let id = first[15];
        let (k2, k3, k15) = (k(self, 2), k(self, 3), k(self, 15));
        let shift = self.s.m.bin(c, Bin::Shl, kind, k3);
        let id = self.s.m.bin(c, Bin::LShr, id, shift);
        let i = self.s.m.bin(c, Bin::And, id, k3);
        let j = self.s.m.bin(c, Bin::LShr, id, k2);
        let j = self.s.m.bin(c, Bin::And, j, k3);
        let start = self.s.m.bin(c, Bin::Sub, k3, i);
        let start = self.s.m.bin(c, Bin::Sub, start, j);
        let start = self.s.m.bin(c, Bin::And, start, k3);
        // The node's vertices the triangle is made of, four bits each.
        let (k0, k1, k4) = (k(self, 0), k(self, 1), k(self, 4));
        let maps: [V; 4] = std::array::from_fn(|n| k(self, bvh::vertex_map(n as u32)));
        let (is0, is1, is2) = (
            self.s.m.cmp(c, pred::EQ, kind, k0),
            self.s.m.cmp(c, pred::EQ, kind, k1),
            self.s.m.cmp(c, pred::EQ, kind, k2),
        );
        let map = self.s.m.select(c, is2, maps[2], maps[3]);
        let map = self.s.m.select(c, is1, maps[1], map);
        let map = self.s.m.select(c, is0, maps[0], map);
        let mut vertices = Vec::with_capacity(9);
        for n in [start, i, j] {
            let nibble = self.s.m.bin(c, Bin::Shl, n, k2);
            let vertex = self.s.m.bin(c, Bin::LShr, map, nibble);
            let vertex = self.s.m.bin(c, Bin::And, vertex, k15);
            let is = [k1, k2, k3, k4].map(|v| self.s.m.cmp(c, pred::EQ, vertex, v));
            for a in 0..3 {
                let mut w = first[a];
                for (m, &on) in is.iter().enumerate() {
                    w = self.s.m.select(c, on, first[3 * (m + 1) + a], w);
                }
                vertices.push(w);
            }
        }
        self.bvh_triangle_of(&vertices, ray)
    }

    /// The triangle test ([`bvh::triangle`] of [`bvh::triangle_vertices`]):
    /// four result dwords, made in the current block.
    fn bvh_triangle(&mut self, at: NodeAt, kind: V, ray: &Ray) -> [V; 4] {
        let c = self.cur;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        // The triangle's byte of the dword at byte 60: which of its
        // vertices barycentric I and J weigh.
        let id = self.bvh_node_words(at, None, 60, 1)[0];
        let (k2, k3, k12, k15) = (k(self, 2), k(self, 3), k(self, 12), k(self, 15));
        let shift = self.s.m.bin(c, Bin::Shl, kind, k3);
        let id = self.s.m.bin(c, Bin::LShr, id, shift);
        let i = self.s.m.bin(c, Bin::And, id, k3);
        let j = self.s.m.bin(c, Bin::LShr, id, k2);
        let j = self.s.m.bin(c, Bin::And, j, k3);
        let first = self.s.m.bin(c, Bin::Sub, k3, i);
        let first = self.s.m.bin(c, Bin::Sub, first, j);
        let first = self.s.m.bin(c, Bin::And, first, k3);
        // The node's vertices the triangle is made of, four bits each.
        let (k0, k1) = (k(self, 0), k(self, 1));
        let maps: [V; 4] = std::array::from_fn(|n| k(self, bvh::vertex_map(n as u32)));
        let (is0, is1, is2) = (
            self.s.m.cmp(c, pred::EQ, kind, k0),
            self.s.m.cmp(c, pred::EQ, kind, k1),
            self.s.m.cmp(c, pred::EQ, kind, k2),
        );
        let map = self.s.m.select(c, is2, maps[2], maps[3]);
        let map = self.s.m.select(c, is1, maps[1], map);
        let map = self.s.m.select(c, is0, maps[0], map);
        let mut p = Vec::with_capacity(3);
        for n in [first, i, j] {
            let nibble = self.s.m.bin(c, Bin::Shl, n, k2);
            let vertex = self.s.m.bin(c, Bin::LShr, map, nibble);
            let vertex = self.s.m.bin(c, Bin::And, vertex, k15);
            let byte = self.s.m.bin(c, Bin::Mul, vertex, k12);
            let words = self.bvh_node_words(at, Some(byte), 0, 3);
            // Relative to the ray's origin.
            let r: Vec<V> = (0..3)
                .map(|a| {
                    let f = self.as_float(words[a]);
                    self.s.m.bin(c, Bin::Sub, f, ray.origin[a])
                })
                .collect();
            p.push([r[0], r[1], r[2]]);
        }
        self.bvh_triangle_test(p, ray)
    }

    /// The watertight test of the triangle whose nine vertex dwords these
    /// are, in the current block.
    fn bvh_triangle_of(&mut self, vertices: &[V], ray: &Ray) -> [V; 4] {
        let c = self.cur;
        let p = vertices
            .chunks_exact(3)
            .map(|v| {
                // Relative to the ray's origin.
                std::array::from_fn(|a| {
                    let f = self.as_float(v[a]);
                    self.s.m.bin(c, Bin::Sub, f, ray.origin[a])
                })
            })
            .collect();
        self.bvh_triangle_test(p, ray)
    }

    /// The test of the triangle `p` (relative to the ray's origin): the four
    /// result dwords, in the current block.
    fn bvh_triangle_test(&mut self, p: Vec<[V; 3]>, ray: &Ray) -> [V; 4] {
        let c = self.cur;
        // The ray's largest axis z, and x and y after it in an order that
        // keeps the winding.
        let fzero = self.s.m.f32(0);
        let size = ray.direction.map(|d| self.unary(6, d));
        let xy = self.s.m.cmp(c, pred::OGE, size[0], size[1]);
        let xz = self.s.m.cmp(c, pred::OGE, size[0], size[2]);
        let yz = self.s.m.cmp(c, pred::OGE, size[1], size[2]);
        let z0 = self.s.m.bin(c, Bin::And, xy, xz);
        let on = self.s.m.bool(true);
        let not_xy = self.s.m.bin(c, Bin::Xor, xy, on);
        let z1 = self.s.m.bin(c, Bin::And, not_xy, yz);
        // Component (kz + n) % 3 of `q`.
        let pick = |l: &mut Self, q: [V; 3], n: usize| {
            let rest = l.s.m.select(c, z1, q[(1 + n) % 3], q[(2 + n) % 3]);
            l.s.m.select(c, z0, q[n % 3], rest)
        };
        let dz = pick(self, ray.direction, 0);
        let backwards = self.s.m.cmp(c, pred::OLT, dz, fzero);
        // (x, y, z) of `q`: the two after the largest axis, swapped for a
        // ray that runs backwards along it.
        let axes = |l: &mut Self, q: [V; 3]| {
            let (x, y) = (pick(l, q, 1), pick(l, q, 2));
            [
                l.s.m.select(c, backwards, y, x),
                l.s.m.select(c, backwards, x, y),
                pick(l, q, 0),
            ]
        };
        let d = axes(self, ray.direction);
        let sz = pick(self, ray.inverse, 0);
        let sx = self.s.m.bin(c, Bin::Mul, d[0], sz);
        let sy = self.s.m.bin(c, Bin::Mul, d[1], sz);
        let mut sheared = Vec::with_capacity(3);
        for r in p {
            let r = axes(self, r);
            let x = self.s.m.bin(c, Bin::Mul, sx, r[2]);
            let x = self.s.m.bin(c, Bin::Sub, r[0], x);
            let y = self.s.m.bin(c, Bin::Mul, sy, r[2]);
            let y = self.s.m.bin(c, Bin::Sub, r[1], y);
            let z = self.s.m.bin(c, Bin::Mul, sz, r[2]);
            sheared.push((x, y, z));
        }
        let [(ax, ay, az), (bx, by, bz), (cx, cy, cz)] = sheared[..] else {
            unreachable!()
        };
        // p * q - r * s.
        let cross = |l: &mut Self, p: V, q: V, r: V, s: V| {
            let a = l.s.m.bin(c, Bin::Mul, p, q);
            let b = l.s.m.bin(c, Bin::Mul, r, s);
            l.s.m.bin(c, Bin::Sub, a, b)
        };
        let u = cross(self, cx, by, cy, bx);
        let v = cross(self, ax, cy, ay, cx);
        let w = cross(self, bx, ay, by, ax);
        let any = |l: &mut Self, p: u8| {
            let a = l.s.m.cmp(c, p, u, fzero);
            let b = l.s.m.cmp(c, p, v, fzero);
            let d = l.s.m.cmp(c, p, w, fzero);
            let a = l.s.m.bin(c, Bin::Or, a, b);
            l.s.m.bin(c, Bin::Or, a, d)
        };
        let behind = any(self, pred::OLT);
        let before = any(self, pred::OGT);
        let outside = self.s.m.bin(c, Bin::And, behind, before);
        let inside = self.s.m.bin(c, Bin::Xor, outside, on);
        let det = self.s.m.bin(c, Bin::Add, v, w);
        let det = self.s.m.bin(c, Bin::Add, u, det);
        let t = self.s.m.bin(c, Bin::Mul, u, az);
        let t2 = self.s.m.bin(c, Bin::Mul, v, bz);
        let t = self.s.m.bin(c, Bin::Add, t, t2);
        let t2 = self.s.m.bin(c, Bin::Mul, w, cz);
        let t = self.s.m.bin(c, Bin::Add, t, t2);
        // The distance is not negative: the numerator has the
        // denominator's sign (or is 0). Ordered compares: a denominator
        // of 0 or a NaN is a miss.
        let front = self.s.m.cmp(c, pred::OGT, det, fzero);
        let front_ahead = self.s.m.cmp(c, pred::OGE, t, fzero);
        let front = self.s.m.bin(c, Bin::And, front, front_ahead);
        let back = self.s.m.cmp(c, pred::OLT, det, fzero);
        let back_ahead = self.s.m.cmp(c, pred::OLE, t, fzero);
        let back = self.s.m.bin(c, Bin::And, back, back_ahead);
        let ahead = self.s.m.bin(c, Bin::Or, front, back);
        let hit = self.s.m.bin(c, Bin::And, inside, ahead);
        let miss = bvh::MISS.map(|f| self.s.m.f32(f.to_bits()));
        let out = [t, det, v, w];
        std::array::from_fn(|n| {
            let f = self.s.m.select(c, hit, out[n], miss[n]);
            self.as_int(f)
        })
    }
}
