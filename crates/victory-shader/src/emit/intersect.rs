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
//! in its directory per node (and a second look only when a 128-byte box
//! node has children 2 or 3 and straddles a 64 KiB page boundary).
//!
//! Shape of the code, under the instruction's lane guard:
//!
//! ```text
//! kind = pointer & 7
//! box (4, 5):  4 child pointers; 24 box floats (kind 5) or 24 halves widened (kind 4);
//!              four slab tests; the sorting network
//! triangle (0-3): the id dword, three vertices at the bytes it names; the watertight test
//! other (6, 7): a triangle miss
//! ```
//!
//! Each lane reads only the dwords its node's kind needs: 28 for a 32-bit
//! box node, 16 for a 16-bit one, 10 for a triangle.

use super::{Attr, Bin, Cast, Fields, Inst, Lower, Operand, Reg, Term, V, Why, pred};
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
}

/// Where the instruction's node is.
#[derive(Clone, Copy)]
enum NodeAt {
    /// At this byte of a raw buffer of the host.
    Buffer { handle: V, byte: V },
    /// In title memory: the raw view of the host copy holding the node's
    /// first 64 bytes and the node's byte in it ([`Lower::bvh_memory`]),
    /// the node's address, for the second half of a 128-byte node, and
    /// whether there is a copy.
    Memory { handle: V, byte: V, low: V, high: V, mapped: V },
}

/// The ray operands, as floats.
struct Ray {
    extent: V,
    origin: [V; 3],
    direction: [V; 3],
    inverse: [V; 3],
}

/// `VICTORY_BVH_MISS=1` (off by default; from rorodev6/victory-nvidia-megafork
/// 24a479d3): the node test misses every node. While the structure builder is
/// off the structures are never built, and a walk of what lies in their memory
/// is not the console's. Part of the shader cache key when on
/// (`victory-gpu`'s `shader_cache::build`).
fn bvh_miss() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_MISS").is_some_and(|v| v == "1"))
}

/// `VICTORY_BVH_INACTIVE` (on unless `0`): a ray with a NaN in its origin,
/// direction, inverse direction or extent, or an infinite origin, is left
/// out as the hardware does ([`bvh::inactive`]): a box node returns no child
/// and a triangle the triangle miss, and the node is not read. Before, a NaN
/// inverse direction was held to the largest finite float and could enter
/// boxes. From raylitebull's XCL f9fd4bfbc (GPL-3.0-or-later since
/// 06f90c198). Part of the shader cache key.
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

/// `VICTORY_BVH_USER_NODES` (on unless `0`): kinds 6 and 7 (an instance, a
/// procedural primitive) return all ones in the four dwords, as the hardware
/// does (AMD GPURT `IntersectCommon.hlsl`: "User defined node. HW returns
/// -1"); a traversal tells such a node by that answer and handles it itself.
/// `0`: the triangle miss, as before (its first dword, +infinity, is no
/// "none"). From fxceless/victory-fork 9a9091d18. Part of the shader cache
/// key.
fn user_nodes_all_ones() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_USER_NODES").is_none_or(|v| v != "0"))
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
        };
        let mem_words = match nodes {
            BvhNodes::Resource => None,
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
                Some(words)
            }
        };
        let buf_handle = match nodes {
            BvhNodes::Resource => {
                let src = self
                    .descriptors
                    .get(&(site, false))
                    .copied()
                    .ok_or("an untracked ray-tracing structure")?;
                Some(self.handle(site, src, false, (11, 0))?)
            }
            BvhNodes::Memory { .. } => None,
        };
        let zero = self.s.m.i32(0);
        let gate = self.begin_guarded(guard);
        let head = self.cur;
        let (k4, k6, k7) = (self.s.m.i32(4), self.s.m.i32(6), self.s.m.i32(7));
        let kind = self.s.m.bin(head, Bin::And, pointer, k7);
        // Kinds 6 (instance) and 7 (procedural / bvh::NONE = 0xffff_ffff) do
        // not read node memory; skip the directory lookup and fault check so
        // unread or sentinel pointers never read SLOT_MEMORY or write to
        // SLOT_FAULTS.
        let mut reads_node = self.s.m.cmp(head, pred::IULT, kind, k6);
        // An inactive ray reads no node (From raylitebull's XCL f9fd4bfbc).
        let inactive = inactive_rays().then(|| self.bvh_inactive(&ray));
        if let Some(bad) = inactive {
            let on = self.s.m.bool(true);
            let good = self.s.m.bin(head, Bin::Xor, bad, on);
            reads_node = self.s.m.bin(head, Bin::And, reads_node, good);
        }
        let (read_block, box_block) = (self.s.m.new_block(), self.s.m.new_block());
        let (triangle_block, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s
            .m
            .terminate(head, Term::CondBr(reads_node, read_block, join));
        self.cur = read_block;
        let at = match (buf_handle, mem_words) {
            (Some(handle), None) => {
                // (pointer >> 3) << 6 from the buffer's start.
                let (kind_bits, k3) = (self.s.m.i32(!7), self.s.m.i32(3));
                let byte = self.s.m.bin(read_block, Bin::And, pointer, kind_bits);
                let byte = self.s.m.bin(read_block, Bin::Shl, byte, k3);
                NodeAt::Buffer { handle, byte }
            }
            (None, Some(words)) => {
                let (low, high) = self.bvh_address(words[0], words[1], pointer, pointer_high);
                // One look for the node's copy, inside the lane guard and only
                // for kinds 0-5: a node is 64 bytes on 64, so its first half
                // lies in one 64 KiB page whatever its kind.
                let (handle, byte, mapped) = self.bvh_memory(low, high, None);
                NodeAt::Memory {
                    handle,
                    byte,
                    low,
                    high,
                    mapped,
                }
            }
            _ => unreachable!(),
        };
        let read_end = self.cur;
        // Since kind < 6 here, kinds 4-5 are boxes and 0-3 are triangles.
        let is_box = self.s.m.cmp(read_end, pred::IUGE, kind, k4);
        self.s
            .m
            .terminate(read_end, Term::CondBr(is_box, box_block, triangle_block));
        self.cur = box_block;
        // From rorodev6/victory-nvidia-megafork 24a479d3: with
        // `VICTORY_BVH_MISS=1` every node is missed without being read: a box
        // returns no child and a triangle the triangle miss, so a walk ends at
        // its first node.
        let boxes = if bvh_miss() {
            [self.s.m.i32(bvh::NONE); 4]
        } else {
            self.bvh_boxes(at, kind, &ray, sort, grow)
        };
        let box_end = self.cur;
        self.s.m.terminate(box_end, Term::Br(join));
        self.cur = triangle_block;
        let triangle = if bvh_miss() {
            bvh::MISS.map(|f| self.s.m.i32(f.to_bits()))
        } else {
            self.bvh_triangle(at, kind, &ray)
        };
        let triangle_end = self.cur;
        self.s.m.terminate(triangle_end, Term::Br(join));
        self.cur = join;
        // Kinds 6 and 7 (an instance, a procedural primitive): all ones, as
        // the hardware (From fxceless/victory-fork 9a9091d18;
        // `VICTORY_BVH_USER_NODES=0`: the triangle miss). An inactive ray: no
        // child for a box node, the triangle miss for a triangle.
        let miss = bvh::MISS.map(|f| self.s.m.i32(f.to_bits()));
        let ones = self.s.m.i32(bvh::NONE);
        let user = if user_nodes_all_ones() { [ones; 4] } else { miss };
        let mut other = user;
        if let Some(bad) = inactive {
            let is_box = {
                let pair = self.s.m.bin(head, Bin::And, pointer, k6);
                self.s.m.cmp(head, pred::EQ, pair, k4)
            };
            let is_triangle = self.s.m.cmp(head, pred::IULT, kind, k4);
            let none_box = self.s.m.bin(head, Bin::And, bad, is_box);
            let missed = self.s.m.bin(head, Bin::And, bad, is_triangle);
            for k in 0..4 {
                let v = self.s.m.select(head, none_box, ones, user[k]);
                other[k] = self.s.m.select(head, missed, miss[k], v);
            }
        }
        let i32t = self.s.t.i32;
        let mut results = Vec::with_capacity(4);
        for k in 0..4 {
            let phi = self.s.m.phi(join, i32t);
            self.s.m.set_phi(
                phi,
                vec![
                    (boxes[k], box_end),
                    (triangle[k], triangle_end),
                    (other[k], head),
                ],
            );
            results.push((phi, zero));
        }
        let results = self.end_guarded(gate, &results);
        for (k, &r) in results.iter().enumerate() {
            self.write(inst, Reg::V(dst + k as u8), r, guard);
        }
        Ok(())
    }

    /// Title memory at `low`/`high` for a node's bytes: the raw view of the
    /// host copy holding the address and the byte in that view
    /// ([`Lower::memory`]: a page the host has no copy of reads zeros and
    /// is left for the host to fetch, for lanes that run).
    fn bvh_memory(&mut self, low: V, high: V, guard: Option<V>) -> (V, V, V) {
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
            return (handle, at, inside);
        }
        let (handle, byte) = self.memory(low, high, guard, false);
        let mapped = self.page_there.expect("memory says");
        (handle, byte, mapped)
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
                let (handle, byte, mapped) = self.bvh_memory(low, high, None);
                NodeAt::Memory {
                    handle,
                    byte,
                    low,
                    high,
                    mapped,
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
    /// `(pointer >> 3) << 6`, computed in 32-bit halves so shaders that do
    /// not otherwise use 64-bit integers stay free of `flags::INT64`.
    fn bvh_address(&mut self, word0: V, word1: V, pointer: V, pointer_high: Option<V>) -> (V, V) {
        let c = self.cur;
        let i32t = self.s.t.i32;
        let (k3, k8, k24, k29) = (
            self.s.m.i32(3),
            self.s.m.i32(8),
            self.s.m.i32(24),
            self.s.m.i32(29),
        );
        let (byte, kind_mask) = (self.s.m.i32(0xff), self.s.m.i32(!7));
        // base = ((word1 & 0xff) << 32 | word0) << 8
        let base_lo = self.s.m.bin(c, Bin::Shl, word0, k8);
        let base_hi_top = self.s.m.bin(c, Bin::And, word1, byte);
        let base_hi_top = self.s.m.bin(c, Bin::Shl, base_hi_top, k8);
        let base_hi_bot = self.s.m.bin(c, Bin::LShr, word0, k24);
        let base_hi = self.s.m.bin(c, Bin::Or, base_hi_top, base_hi_bot);
        // p = (pointer >> 3) << 6 = (pointer & !7) << 3
        let p_masked = self.s.m.bin(c, Bin::And, pointer, kind_mask);
        let p_lo = self.s.m.bin(c, Bin::Shl, p_masked, k3);
        let p_hi_bot = self.s.m.bin(c, Bin::LShr, pointer, k29);
        let p_hi = match pointer_high {
            Some(hi) => {
                let top = self.s.m.bin(c, Bin::Shl, hi, k3);
                self.s.m.bin(c, Bin::Or, top, p_hi_bot)
            }
            None => p_hi_bot,
        };
        let low = self.s.m.bin(c, Bin::Add, base_lo, p_lo);
        let wrapped = self.s.m.cmp(c, pred::IULT, low, base_lo);
        let carry = self.s.m.cast(c, Cast::ZExt, wrapped, i32t);
        let high = self.s.m.bin(c, Bin::Add, base_hi, p_hi);
        let high = self.s.m.bin(c, Bin::Add, high, carry);
        (low, high)
    }

    /// Whether the ray is inactive ([`bvh::inactive`]): a NaN in its origin,
    /// direction, inverse direction or extent, or an infinite origin. Made in
    /// the current block.
    fn bvh_inactive(&mut self, ray: &Ray) -> V {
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
        bad
    }

    /// `x` (as a float) moved `g` units in the last place towards +infinity,
    /// or towards -infinity with `down` ([`bvh::grow_up`], [`bvh::grow_down`]).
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

    /// The box test ([`bvh::boxes`]): four result dwords. Starts in the
    /// current block and leaves `self.cur` at the block it ends in.
    fn bvh_boxes(&mut self, at: NodeAt, kind: V, ray: &Ray, sort: bool, grow: u32) -> [V; 4] {
        let head = self.cur;
        // Load the entire first 64 bytes (4 children + 12 box dwords) before
        // branching on 32-bit vs 16-bit bounds so mixed warps never read bytes
        // 16..64 twice.
        let children = self.bvh_node_words(at, None, 0, 4);
        let first_words = self.bvh_node_words(at, None, 16, 12);
        let k5 = self.s.m.i32(5);
        let wide = self.s.m.cmp(head, pred::EQ, kind, k5);
        let (wide_block, half_block) = (self.s.m.new_block(), self.s.m.new_block());
        let join = self.s.m.new_block();
        self.s
            .m
            .terminate(head, Term::CondBr(wide, wide_block, half_block));
        // 32-bit floats: bytes 16..64 are boxes 0-1 (already loaded); bytes
        // 64..112 are boxes 2-3, only needed when child 2 or child 3 is
        // present, and stay on the same 64 KiB page (reusing the same heap
        // handle at byte + 64) unless `(low & 0xFFFF) == 0xFFC0`.
        self.cur = wide_block;
        let none = self.s.m.i32(bvh::NONE);
        let fzero = self.s.m.f32(0);
        let f32t = self.s.t.f32;
        let first_floats: Vec<V> = first_words.iter().map(|&w| self.as_float(w)).collect();
        // Since NONE == 0xffff_ffff, both children 2 and 3 are absent iff
        // (children[2] & children[3]) == NONE.
        let both_hi = self.s.m.bin(wide_block, Bin::And, children[2], children[3]);
        let has_hi = self.s.m.cmp(wide_block, pred::NE, both_hi, none);
        let wide_join = self.s.m.new_block();
        let (second_floats, wide_mapped): (Vec<V>, Option<V>) = match at {
            NodeAt::Buffer { .. } => {
                let load_hi = self.s.m.new_block();
                self.s
                    .m
                    .terminate(wide_block, Term::CondBr(has_hi, load_hi, wide_join));
                self.cur = load_hi;
                let words2 = self.bvh_node_words(at, None, 64, 12);
                let floats2: Vec<V> = words2.iter().map(|&w| self.as_float(w)).collect();
                self.s.m.terminate(load_hi, Term::Br(wide_join));
                self.cur = wide_join;
                let phis = (0..12)
                    .map(|n| {
                        let phi = self.s.m.phi(wide_join, f32t);
                        self.s
                            .m
                            .set_phi(phi, vec![(floats2[n], load_hi), (fzero, wide_block)]);
                        phi
                    })
                    .collect();
                (phis, None)
            }
            NodeAt::Memory {
                low,
                mapped: first,
                ..
            } => {
                let check_page = self.s.m.new_block();
                let (same_block, cross_block) = (self.s.m.new_block(), self.s.m.new_block());
                self.s
                    .m
                    .terminate(wide_block, Term::CondBr(has_hi, check_page, wide_join));
                self.cur = check_page;
                let (mask, edge) = (self.s.m.i32(0xFFFF), self.s.m.i32(0xFFC0));
                let within = self.s.m.bin(check_page, Bin::And, low, mask);
                let crosses = self.s.m.cmp(check_page, pred::EQ, within, edge);
                self.s
                    .m
                    .terminate(check_page, Term::CondBr(crosses, cross_block, same_block));
                // Fast path (99.9% of 64B-aligned nodes, 100% of 128B-aligned):
                // same page and same heap handle at +64 bytes.
                self.cur = same_block;
                let same_words = self.bvh_node_words(at, None, 64, 12);
                let same_floats: Vec<V> = same_words.iter().map(|&w| self.as_float(w)).collect();
                self.s.m.terminate(same_block, Term::Br(wide_join));
                // Slow path: node straddles a 64 KiB page boundary.
                self.cur = cross_block;
                let second = self.bvh_second_half(at);
                let cross_words = self.bvh_node_words(second, None, 0, 12);
                let cross_floats: Vec<V> = cross_words.iter().map(|&w| self.as_float(w)).collect();
                let NodeAt::Memory { mapped: last, .. } = second else {
                    unreachable!()
                };
                let cross_end = self.cur;
                self.s.m.terminate(cross_end, Term::Br(wide_join));
                self.cur = wide_join;
                let phis = (0..12)
                    .map(|n| {
                        let phi = self.s.m.phi(wide_join, f32t);
                        self.s.m.set_phi(
                            phi,
                            vec![
                                (same_floats[n], same_block),
                                (cross_floats[n], cross_end),
                                (fzero, wide_block),
                            ],
                        );
                        phi
                    })
                    .collect();
                let i1t = self.s.m.type_of(first);
                let mapped = self.s.m.phi(wide_join, i1t);
                self.s.m.set_phi(
                    mapped,
                    vec![
                        (first, same_block),
                        (last, cross_end),
                        (first, wide_block),
                    ],
                );
                (phis, Some(mapped))
            }
        };
        let mut floats = first_floats;
        floats.extend(second_floats);
        self.s.m.terminate(wide_join, Term::Br(join));
        // 16-bit floats: 24 halves in the 12 dwords already loaded from byte 16,
        // the low half of a dword first.
        self.cur = half_block;
        let k16 = self.s.m.i32(16);
        let mut halves = Vec::with_capacity(24);
        for n in 0..24 {
            let mut h = first_words[n / 2];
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
        let there = match (at, wide_mapped) {
            (NodeAt::Memory { mapped: first, .. }, Some(last)) => {
                let i1t = self.s.m.type_of(first);
                let mapped = self.s.m.phi(join, i1t);
                self.s
                    .m
                    .set_phi(mapped, vec![(last, wide_join), (first, half_block)]);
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
                .set_phi(phi, vec![(floats[n], wide_join), (halves[n], half_block)]);
            coords.push(phi);
        }
        // Boxes grown outwards by the descriptor's units in the last place
        // (From raylitebull's XCL f9fd4bfbc).
        if grow != 0 {
            for (n, x) in coords.iter_mut().enumerate() {
                *x = self.bvh_grow(*x, grow, n % 6 < 3);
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
