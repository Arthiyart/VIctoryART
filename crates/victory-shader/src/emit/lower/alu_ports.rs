//! Three leaner or closer lowerings, each behind its own switch, off by default and
//! part of the shader cache key (`victory-gpu` `shader_cache.rs`):
//!
//! - `VICTORY_NATIVE_BFE=1`: `s_bfe_*` / `v_bfe_*` as DXIL's own bit field extract
//!   (`Ubfe` / `Ibfe`) instead of shifts, a mask and a sign extension.
//!   From VictoryX-dev/VictoryX 48b8b2d (VictoryX-dev, Szabolcs05), #73; its fused
//!   multiply-adds of the same commit are not taken (not exact).
//! - `VICTORY_NORM_FMA=1`: a normalized buffer field (8 to 16 bits) as one product and
//!   one fused multiply-add by a two-float reciprocal, instead of the integer quotient;
//!   and `v_cmp_class_*` with a constant mask as one or two range compares.
//!   From lobomfz/VIctory-xmem a50ebfb (Tim-van-Oudheusden).
//! - `VICTORY_POINT_ROUND=1`: a point sample through an immediate sampler that rounds
//!   (word 0 bit 27 clear) moves up 1/128 of a texel of the level the host reads.
//!   From Layne/larp 9ffcb88 + f5517fb (aptenstudio).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::super::bitcode::{Attr, Bin, Cast, V, pred};
use super::Lower;

fn switch(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| v == "1")
}

/// `VICTORY_NATIVE_BFE=1`. See the module.
pub(super) fn native_bfe() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_NATIVE_BFE.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch("VICTORY_NATIVE_BFE"))
}

/// `VICTORY_NORM_FMA=1`. See the module.
pub(super) fn norm_fma() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_NORM_FMA.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch("VICTORY_NORM_FMA"))
}

/// Whether `VICTORY_NORM_FMA` decodes normalized fields by the product: only on an AMD RDNA
/// host (`set_host_rdna`), whose compiler fuses `dx.op.fmad`; WARP does not (dozens of
/// 8- and 10-bit codes one ulp off in `norm_fma_loads_correctly_rounded_quotients`), and
/// NVIDIA is not known to. The class tests are exact on any host.
pub(super) fn norm_product_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_NORM_FMA.get() {
        return on;
    }
    norm_fma() && super::HOST_RDNA.load(Relaxed)
}

/// `VICTORY_POINT_ROUND=1`. See the module.
pub(super) fn point_round() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_POINT_ROUND.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch("VICTORY_POINT_ROUND"))
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`native_bfe`], for its thread only.
    pub(crate) static TEST_NATIVE_BFE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// A test's choice for [`norm_fma`], for its thread only.
    pub(crate) static TEST_NORM_FMA: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// A test's choice for [`point_round`], for its thread only.
    pub(crate) static TEST_POINT_ROUND: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Sites translated by each switch in this process: native bit field extracts,
/// normalized fields decoded by the product, constant-mask class tests as ranges,
/// point samples moved.
static SITES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn count(k: usize) {
    SITES[k].fetch_add(1, Relaxed);
}

/// A line for the log when one of the switches is on: at the first call, then at most
/// once a minute (the caller logs it after a translation).
pub fn alu_ports_line() -> Option<String> {
    if !(native_bfe() || norm_fma() || point_round()) {
        return None;
    }
    static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if last.is_some_and(|t| t.elapsed().as_secs() < 60) {
        return None;
    }
    *last = Some(std::time::Instant::now());
    let n = SITES.each_ref().map(|s| s.load(Relaxed));
    Some(format!(
        "VICTORY_NATIVE_BFE={} VICTORY_NORM_FMA={} VICTORY_POINT_ROUND={}: so far {} bit field extracts native, \
         {} normalized fields by product, {} class tests as ranges, {} point samples moved",
        u8::from(native_bfe()),
        u8::from(norm_fma()),
        u8::from(point_round()),
        n[0],
        n[1],
        n[2],
        n[3],
    ))
}

/// Whether the console's immediate sampler with words 0 and 2 takes a point sample by
/// rounding its scaled coordinate, from one level: its truncation bit (word 0, bit 27)
/// clear, point magnification and minification (word 2, bits 20-23), and a point mip
/// filter or none (word 2, bits 26-27): a linear one blends two levels, and the move is
/// sized for one. From Layne/larp f5517fb (aptenstudio).
pub(super) fn point_rounds(word0: u32, word2: u32) -> bool {
    word0 & (1 << 27) == 0 && word2 >> 20 & 0xF == 0 && word2 >> 26 & 3 <= 1
}

/// The reciprocal of `2^w - 1` as two floats, the high one rounded and the low one the
/// rest, for [`Lower::norm_product`].
fn norm_halves(w: u32) -> (f32, f32) {
    let inv = 1.0f64 / ((1u64 << w) - 1) as f64;
    let hi = inv as f32;
    (hi, (inv - f64::from(hi)) as f32)
}

/// What [`Lower::norm_product`] computes, on the CPU (the host fuses its multiply-add).
#[cfg(test)]
pub(super) fn norm_product_model(f: f32, w: u32) -> f32 {
    if w <= 1 {
        return f;
    }
    let (hi, lo) = norm_halves(w);
    if w == 2 {
        return f * hi;
    }
    f.mul_add(hi, f * lo)
}

/// A constant-mask class test as compares: on the magnitude (`abs`, when the mask
/// treats both signs alike) or the whole bits, true where the value lies in one of
/// `ranges` (inclusive), or with `negate` where it lies in none of them.
#[derive(Debug, PartialEq)]
pub(super) enum ClassPlan {
    Always(bool),
    Ranges { abs: bool, negate: bool, ranges: Vec<(u32, u32)> },
}

/// The plan for `v_cmp_class` with constant `mask` (bit k tests class k: signalling
/// NaN, quiet NaN, -inf, -normal, -denormal, -0, +0, +denormal, +normal, +inf) on a
/// float of `exp_sh` fraction bits, sign at `sign_sh`; None when the mask tells the two
/// NaNs apart or needs more than two ranges. From lobomfz/VIctory-xmem a50ebfb
/// (Tim-van-Oudheusden), `const_float_class`.
pub(super) fn class_plan(mask: u32, exp_sh: u32, sign_sh: u32, exp_mask: u32) -> Option<ClassPlan> {
    let mask = mask & 0x3FF;
    if mask == 0 || mask == 0x3FF {
        return Some(ClassPlan::Always(mask != 0));
    }
    if !matches!(mask & 3, 0 | 3) {
        return None;
    }
    let sign = 1u32 << sign_sh;
    let abs_max = sign - 1;
    let min_norm = 1u32 << exp_sh;
    let inf = exp_mask << exp_sh;
    let all = if sign_sh == 31 { u32::MAX } else { (sign << 1) - 1 };
    let coalesce = |raw: &[(bool, u32, u32)]| {
        let mut out: Vec<(u32, u32)> = Vec::new();
        for &(_, lo, hi) in raw.iter().filter(|r| r.0) {
            match out.last_mut() {
                Some(last) if last.1 < u32::MAX && last.1 + 1 == lo => last.1 = hi,
                _ => out.push((lo, hi)),
            }
        }
        out
    };
    let positive = |m: u32| {
        [
            (m & 0x040 != 0, 0, 0),
            (m & 0x080 != 0, 1, min_norm - 1),
            (m & 0x100 != 0, min_norm, inf - 1),
            (m & 0x200 != 0, inf, inf),
            (m & 0x003 != 0, inf + 1, abs_max),
        ]
    };
    // Bits 2-5 mirror bits 9-6: both signs alike, a test of the magnitude.
    let symmetric = (0..4).all(|k| (mask >> (2 + k) & 1) == (mask >> (9 - k) & 1));
    let (pos, neg) = if symmetric {
        (coalesce(&positive(mask)), coalesce(&positive(mask ^ 0x3FF)))
    } else {
        let both = |m: u32| {
            let p = positive(m);
            [
                p[0],
                p[1],
                p[2],
                p[3],
                p[4],
                (m & 0x020 != 0, sign, sign),
                (m & 0x010 != 0, sign + 1, sign + min_norm - 1),
                (m & 0x008 != 0, sign + min_norm, sign + inf - 1),
                (m & 0x004 != 0, sign + inf, sign + inf),
                (m & 0x003 != 0, sign + inf + 1, all),
            ]
        };
        (coalesce(&both(mask)), coalesce(&both(mask ^ 0x3FF)))
    };
    let plan = |negate: bool, ranges: Vec<(u32, u32)>| ClassPlan::Ranges { abs: symmetric, negate, ranges };
    if pos.len() == 1 {
        Some(plan(false, pos))
    } else if neg.len() == 1 {
        Some(plan(true, neg))
    } else if pos.len() == 2 {
        Some(plan(false, pos))
    } else if neg.len() == 2 {
        Some(plan(true, neg))
    } else {
        None
    }
}

impl Lower<'_> {
    /// [`Lower::bfe`] as DXIL's `Ubfe` (52) / `Ibfe` (51), which take the width and the
    /// offset's low 5 bits and give 0 for a width of 0 and `a >> off` (arithmetic when
    /// signed) where the field runs past bit 31, as `v_bfe_*` does. Widths from 32 on
    /// (only `s_bfe`'s 7-bit width reaches them) take every bit from the offset: a
    /// select, or nothing when the width is a constant. From VictoryX-dev/VictoryX 48b8b2d.
    pub(super) fn bfe_native(&mut self, a: V, off: V, width: V, signed: bool) -> V {
        count(0);
        let c = self.cur;
        let i32t = self.s.t.i32;
        let op = if signed { 51 } else { 52 };
        let shift = if signed { Bin::AShr } else { Bin::LShr };
        let k31 = self.s.m.i32(31);
        match self.s.m.int_fold(width, 4) {
            Some(0) => self.s.m.i32(0),
            Some(w) if w < 32 => {
                let w = self.s.m.i32(w as u32);
                self.s.op(c, "tertiary.i32", Attr::ReadNone, i32t, op, &[w, off, a])
            }
            Some(_) => {
                let off = self.s.m.bin(c, Bin::And, off, k31);
                self.s.m.bin(c, shift, a, off)
            }
            None => {
                let field = self.s.op(c, "tertiary.i32", Attr::ReadNone, i32t, op, &[width, off, a]);
                let k32 = self.s.m.i32(32);
                let full = self.s.m.cmp(c, pred::IUGE, width, k32);
                let off = self.s.m.bin(c, Bin::And, off, k31);
                let shifted = self.s.m.bin(c, shift, a, off);
                self.s.m.select(c, full, shifted, field)
            }
        }
    }

    /// The float nearest `f / (2^w - 1)` for an integer `f` with `|f| <= 2^w - 1`, `w`
    /// at most 16: `fma(f, hi, f * lo)` with `hi + lo` the reciprocal to about 48 bits,
    /// one rounding (exact for every code of widths 2 to 16, ends and zero included:
    /// `a / d` with `d` odd stays far enough from every float's midpoint; checked by
    /// `norm_product_is_exact_for_every_code`). Relies on the host fusing `dx.op.fmad`,
    /// as AMD's compiler does. From lobomfz/VIctory-xmem a50ebfb (`norm_scale`).
    fn norm_product(&mut self, f: V, w: u32) -> V {
        if w <= 1 {
            return f;
        }
        let c = self.cur;
        let (hi, lo) = norm_halves(w);
        let hi = self.s.m.f32(hi.to_bits());
        if w == 2 {
            return self.s.m.bin(c, Bin::Mul, f, hi);
        }
        let lo = self.s.m.f32(lo.to_bits());
        let low = self.s.m.bin(c, Bin::Mul, f, lo);
        self.fmad(f, hi, low)
    }

    /// An unsigned normalized field of `w` bits (2 to 16), as a float.
    pub(super) fn norm_fma_unorm(&mut self, field: V, w: u32) -> V {
        count(1);
        let f = self.s.m.cast(self.cur, Cast::UiToFp, field, self.s.t.f32);
        self.norm_product(f, w)
    }

    /// A signed normalized field of `w` bits (2 to 17), sign-extended in `s`, as a
    /// float: the lowest code is -1.0, as the one above it.
    pub(super) fn norm_fma_snorm(&mut self, s: V, w: u32) -> V {
        count(1);
        let c = self.cur;
        let top = (1u32 << (w - 1)) - 1;
        let low = self.s.m.i32(top.wrapping_neg());
        let i32t = self.s.t.i32;
        // IMax.
        let s = self.s.op(c, "binary.i32", Attr::ReadNone, i32t, 37, &[s, low]);
        let f = self.s.m.cast(c, Cast::SiToFp, s, self.s.t.f32);
        self.norm_product(f, w - 1)
    }

    /// `v_cmp_class` of the bits `x` (an f32, or an f16 in the low bits) with a constant
    /// mask, as one or two compares; None for the general lowering.
    pub(super) fn class_by_ranges(&mut self, x: V, mask: V, f16: bool) -> Option<V> {
        let (_, mask) = self.s.m.int_k(mask)?;
        let (exp_sh, sign_sh, exp_mask) = if f16 { (10, 15, 0x1F) } else { (23, 31, 0xFF) };
        let plan = class_plan(mask as u32, exp_sh, sign_sh, exp_mask)?;
        count(2);
        let c = self.cur;
        let (abs, negate, ranges) = match plan {
            ClassPlan::Always(b) => return Some(self.s.m.bool(b)),
            ClassPlan::Ranges { abs, negate, ranges } => (abs, negate, ranges),
        };
        let sign = 1u32 << sign_sh;
        let (keep, max) = if abs {
            (sign - 1, sign - 1)
        } else if sign_sh == 31 {
            (u32::MAX, u32::MAX)
        } else {
            ((sign << 1) - 1, (sign << 1) - 1)
        };
        let v = if keep == u32::MAX {
            x
        } else {
            let k = self.s.m.i32(keep);
            self.s.m.bin(c, Bin::And, x, k)
        };
        let mut out: Option<V> = None;
        for (lo, hi) in ranges {
            let t = if lo == hi {
                let k = self.s.m.i32(lo);
                self.s.m.cmp(c, if negate { pred::NE } else { pred::EQ }, v, k)
            } else if lo == 0 {
                let k = self.s.m.i32(hi);
                self.s.m.cmp(c, if negate { pred::IUGT } else { pred::IULE }, v, k)
            } else if hi == max {
                let k = self.s.m.i32(lo);
                self.s.m.cmp(c, if negate { pred::IULT } else { pred::IUGE }, v, k)
            } else {
                let (lo_v, span) = (self.s.m.i32(lo), self.s.m.i32(hi - lo));
                let d = self.s.m.bin(c, Bin::Sub, v, lo_v);
                self.s.m.cmp(c, if negate { pred::IUGT } else { pred::IULE }, d, span)
            };
            out = Some(match out {
                None => t,
                Some(o) => self.s.m.bin(c, if negate { Bin::And } else { Bin::Or }, o, t),
            });
        }
        out
    }

    /// `VICTORY_POINT_ROUND`: moves the spatial coordinates `cs[..spatial]` of a sample
    /// of view `h` through the immediate sampler `words` up 1/128 of a texel of the level
    /// the host reads: the named level `lod` (None: `_lz`, level 0) plus the sampler's
    /// bias, within its min/max LOD, rounded half up (D3D's point mip filter), within the
    /// view's levels; nothing computed when that is level 0 by construction. The console
    /// rounds the scaled coordinate to nearest-even on a 1/64 grid of a texel, then drops
    /// the fraction (Mesa RADV 58f25098); D3D truncates, so u = n * (1 / w) a few ulps
    /// below an edge read the texel before it: the sun shadow's min/max mips
    /// (`CS_MinMaxGenerateMipMaps`) were built one texel off and the tile classifier
    /// called lit 16x16 tiles shadowed. From Layne/larp 9ffcb88 + f5517fb (aptenstudio).
    pub(super) fn point_round_coords(&mut self, h: V, cs: &mut [V], spatial: usize, words: [u32; 4], lod: Option<V>) {
        count(3);
        let c = self.cur;
        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
        let dims = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
        let zero = self.s.m.i32(0);
        let sampler = super::super::StaticSampler::from_words(words);
        let level0 = sampler.max_lod == 0.0 && sampler.min_lod == 0.0
            || lod.is_none() && sampler.mip_lod_bias <= 0.0 && sampler.min_lod == 0.0;
        let mip = if level0 {
            zero
        } else {
            let bias = self.s.m.f32(sampler.mip_lod_bias.to_bits());
            let biased = match lod {
                Some(lod) => self.s.m.bin(c, Bin::Add, lod, bias),
                None => bias,
            };
            let hi = self.s.m.f32(sampler.max_lod.to_bits());
            let lo = self.s.m.f32(sampler.min_lod.to_bits());
            let l = self.binary(36, biased, hi); // min
            let l = self.binary(35, l, lo); // max
            let half = self.s.m.f32(0.5f32.to_bits());
            let l = self.s.m.bin(c, Bin::Add, l, half);
            // The sampler's bounds are not negative: the conversion floors the level.
            let mip = self.s.m.cast(c, Cast::FpToUi, l, i32t);
            let base = self.s.op(c, "getDimensions", Attr::ReadOnly, dims, 72, &[h, zero]);
            let levels = self.s.m.extract(c, base, 3);
            let one = self.s.m.i32(1);
            let last = self.s.m.bin(c, Bin::Sub, levels, one);
            // UMin.
            self.s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[mip, last])
        };
        let d = self.s.op(c, "getDimensions", Attr::ReadOnly, dims, 72, &[h, mip]);
        let step = self.s.m.f32((1.0f32 / 128.0).to_bits());
        for (k, slot) in cs.iter_mut().enumerate().take(spatial) {
            let n = self.s.m.extract(c, d, k as u32);
            let n = self.s.m.cast(c, Cast::UiToFp, n, f32t);
            let by = self.s.m.bin(c, Bin::SDiv, step, n);
            *slot = self.s.m.bin(c, Bin::Add, *slot, by);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every code of every width from 2 to 16, unsigned and signed (the lowest signed
    /// code clamped to -top first, as the lowering does), decodes by the product as the
    /// correctly rounded quotient (the CPU's division of two exact floats), its ends
    /// exactly +-1.0 and zero +0.0. From lobomfz/VIctory-xmem a50ebfb (its exhaustive
    /// check: 0 mismatches).
    #[test]
    fn norm_product_is_exact_for_every_code() {
        let mut checked = 0u64;
        for w in 2..=16u32 {
            let d = (1u32 << w) - 1;
            for a in 0..=d {
                let want = a as f32 / d as f32;
                let got = norm_product_model(a as f32, w);
                assert_eq!(got.to_bits(), want.to_bits(), "unorm w={w} a={a}: {got} want {want}");
                // (A signed zero converts to +0.0: no -0.0 reaches the product.)
                if a > 0 {
                    let neg = norm_product_model(-(a as f32), w);
                    assert_eq!(neg.to_bits(), (-want).to_bits(), "snorm w={} a=-{a}", w + 1);
                }
                checked += 1;
            }
        }
        // Every code of widths 2 to 16: 2^17 - 4.
        assert_eq!(checked, 131_068);
        assert_eq!(norm_product_model(1.0, 1), 1.0);
    }

    /// The class plans give, for every f16 and for f32 bit patterns of every class
    /// (and their neighbours), the bit of the mask for the value's class, for every mask
    /// a plan is made for; masks that tell the NaNs apart get none.
    #[test]
    fn class_plans_match_the_class_of_every_value() {
        let class = |bits: u32, exp_sh: u32, sign_sh: u32, exp_mask: u32| -> u32 {
            let e = bits >> exp_sh & exp_mask;
            let m = bits & ((1 << exp_sh) - 1);
            let neg = bits >> sign_sh & 1 != 0;
            if e == exp_mask && m != 0 {
                return u32::from(m >> (exp_sh - 1) & 1 != 0);
            }
            let t = if e == exp_mask {
                9
            } else if e == 0 {
                if m == 0 { 6 } else { 7 }
            } else {
                8
            };
            if neg { 11 - t } else { t }
        };
        let eval = |plan: &ClassPlan, bits: u32, sign_sh: u32| -> bool {
            match plan {
                ClassPlan::Always(b) => *b,
                ClassPlan::Ranges { abs, negate, ranges } => {
                    let sign = 1u32 << sign_sh;
                    let v = if *abs {
                        bits & (sign - 1)
                    } else if sign_sh == 31 {
                        bits
                    } else {
                        bits & ((sign << 1) - 1)
                    };
                    let inside = ranges.iter().any(|&(lo, hi)| (lo..=hi).contains(&v));
                    inside != *negate
                }
            }
        };
        let f16: Vec<u32> = (0..=0xFFFF).collect();
        let mut f32v = Vec::new();
        for base in [0u32, 1, 0x7F_FFFF, 0x80_0000, 0x3F80_0000, 0x7F7F_FFFF, 0x7F80_0000, 0x7F80_0001, 0x7FBF_FFFF, 0x7FC0_0000, 0x7FFF_FFFF] {
            for sign in [0, 0x8000_0000] {
                f32v.push(base | sign);
            }
        }
        let mut planned = 0;
        for mask in 0..0x400u32 {
            for (values, exp_sh, sign_sh, exp_mask) in [(&f16, 10, 15, 0x1F), (&f32v, 23, 31, 0xFF)] {
                let Some(plan) = class_plan(mask, exp_sh, sign_sh, exp_mask) else {
                    continue;
                };
                planned += 1;
                if let ClassPlan::Ranges { ranges, .. } = &plan {
                    assert!((1..=2).contains(&ranges.len()));
                }
                for &bits in values.iter() {
                    let want = mask >> class(bits, exp_sh, sign_sh, exp_mask) & 1 != 0;
                    assert_eq!(eval(&plan, bits, sign_sh), want, "mask {mask:#x} bits {bits:#x} ({plan:?})");
                }
            }
        }
        assert!(planned > 100, "{planned} plans");
        assert!(class_plan(0x001, 23, 31, 0xFF).is_none());
        assert!(class_plan(0x204, 23, 31, 0xFF).is_some());
    }

    /// An `image_sample_lz` (2D) through an immediate sampler is lowered with one size
    /// query and one division per spatial coordinate only with the switch on and a
    /// sampler that rounds its point samples; on any host, without a GPU. From Layne/larp
    /// 9ffcb88 (its translation test).
    #[cfg(windows)]
    #[test]
    fn point_round_moves_only_rounding_samples() {
        use crate::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
        thread_local! {
            static SEEN: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
        }
        let lowered = |word0: u32, word2: u32, on: bool| {
            let mut words = vec![
                0xBE81_0380, // s_mov_b32 s1, 0
                0xF40C_0400,
                0xFA00_0000, // SRV to s[16:23] from s[0:1]
                0xF408_0300,
                0xFA00_0020, // raw UAV to s[12:15] from s[0:1]+32
            ];
            // Word 1: levels 1.0 to 5.0 (read only with a mip filter).
            for (reg, word) in [(24u32, word0), (25, 0x0050_0100), (26, word2), (27, 0x8000_0000)] {
                words.extend([0xBE80_03FF | reg << 16, word]); // s_mov_b32 sN, literal
            }
            for (reg, value) in [(1u32, 0.25f32), (2, 0.75)] {
                words.extend([0x7E00_02FF | reg << 17, value.to_bits()]); // v_mov_b32 vN, literal
            }
            // image_sample_lz v5, v[1:2], s[16:23], s[24:27] dmask:0x1 dim:2D
            words.extend([0x3C << 26 | 0x27 << 18 | 1 << 8 | 1 << 3, 6 << 21 | 4 << 16 | 5 << 8 | 1]);
            words.push(0x7E1E_0280); // v_mov_b32 v15, 0
            words.extend([0xE070_1000, 0x8003_050F]); // buffer_store_dword v5, v15, s[12:15], 0 offen
            words.push(0xBF81_0000);
            let range = |kind, at, dwords| UsedResource {
                kind,
                root: RootType::Table,
                table_offset_dwords: at,
                lower_bound: 0,
                stride: 0,
                dwords,
                user_data: 0,
                slot: 0,
            };
            let native = NativeProgram {
                stage: HwStage::Cs,
                wave64: false,
                vgprs: 16,
                layout: vec![RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                }],
                used: vec![range(ResourceType::Srv, 0, 8), range(ResourceType::Uav, 8, 4)],
                io: StageIo::Cs(ComputeIo { rsrc2: 2 << 1, threads: [1, 1, 1] }),
                code: words.into_iter().flat_map(u32::to_le_bytes).collect(),
            };
            let was = TEST_POINT_ROUND.replace(Some(on));
            super::super::tests::INSPECT_OFFSETS.set(Some(|m| {
                let dims = m.call_args("dx.op.getDimensions").count();
                let samples = m.call_args("dx.op.sampleLevel.f32").count();
                SEEN.set((dims, samples));
            }));
            SEEN.set((usize::MAX, 0));
            super::super::super::intersect_tests::build_compute_shader(&native).expect("lower");
            TEST_POINT_ROUND.set(was);
            let (dims, samples) = SEEN.get();
            assert_eq!(samples, 1, "one sample lowered");
            dims
        };
        // Size queries beyond those the lowering makes without the switch.
        let clamp = 2 | 2 << 3 | 2 << 6;
        let base = lowered(clamp, 0, false);
        let added = |word0, word2| lowered(word0, word2, true) - base;
        assert_eq!(added(clamp, 0), 1, "rounding point sampler, level 0: one size query");
        assert_eq!(added(clamp | 1 << 27, 0), 0, "truncating sampler");
        assert_eq!(added(clamp, 1 << 20), 0, "linear magnification");
        assert_eq!(added(clamp, 2 << 26), 0, "linear mip filter");
        // A point mip filter with levels 1 to 5 and a bias of 0.5: the level is computed,
        // with the view's level count (two size queries).
        assert_eq!(added(clamp, 1 << 26 | 0x80), 2, "biased point mip");
    }

    #[test]
    fn only_rounding_point_samplers_move() {
        let clamp = 2 | 2 << 3 | 2 << 6;
        assert!(point_rounds(clamp, 0));
        assert!(point_rounds(clamp, 1 << 26), "point mip filter");
        assert!(!point_rounds(clamp | 1 << 27, 0), "truncating sampler");
        assert!(!point_rounds(clamp, 1 << 20), "linear magnification");
        assert!(!point_rounds(clamp, 1 << 22), "linear minification");
        assert!(!point_rounds(clamp, 2 << 26), "linear mip filter");
    }
}
