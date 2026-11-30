//! From eikkapine/victory-amd a5e58c74a1 (port of MJ26gaming/victory-rdna4-linux-rt-MJ26
//! 54437e26; import hook after BackseatDrivers-Unbound/VIctory-AMD-RT).
//!
//! `VICTORY_REHYDRATE_PREP` (on with the builder, `VICTORY_BVH_BUILDER=1`;
//! `=0` turns it off): the executable's calls to unpack packed ray-tracing
//! structures (`XboxBvhBuilder.dll`'s batched rehydrate) go through a wrapper
//! here first, which makes the title memory the unpacking reads ready before
//! the builder records its stages: each structure's geometry (vertex buffer,
//! index buffer, transform, boxes), named by pointers in its build
//! description, which the by-address memory does not see otherwise. A page
//! without a copy reads 0 at a stage that runs once: a static structure
//! unpacked with zero or stale floats for the rest of the run, whose
//! instances get boxes of ~1e34 that every ray walks into.
//!
//! `VICTORY_REHYDRATE_PREP=log` only counts (and in builds with diagnostics
//! logs) what would be made ready and changes nothing. Without the builder
//! nothing is wrapped (unless `=1` or `=log` is set).
//!
//! The wrapper binds in `apps/victory`'s `BuilderWatch` with
//! `Provenance::Title`, between the interposer and the probe.
//!
//! The build descriptions are the standard D3D12 ones
//! (`D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC` with its inputs and
//! `D3D12_RAYTRACING_GEOMETRY_DESC`s). The only addition to them is a bit 15
//! flag in a triangle geometry's vertex stride, which is masked off.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// The builder's DLL as the executable imports it.
pub const DLL: &str = "XboxBvhBuilder.dll";

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Off,
    Log,
    On,
}

/// `VICTORY_REHYDRATE_PREP`'s meaning, given `VICTORY_BVH_BUILDER=1` or not.
fn parse_mode(value: Option<&str>, builder: bool) -> Mode {
    match value.map(str::trim) {
        Some("0") => Mode::Off,
        Some("log") => Mode::Log,
        Some("1") => Mode::On,
        _ if builder => Mode::On,
        _ => Mode::Off,
    }
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        parse_mode(
            std::env::var("VICTORY_REHYDRATE_PREP").ok().as_deref(),
            std::env::var("VICTORY_BVH_BUILDER").is_ok_and(|v| v.trim() == "1"),
        )
    })
}

static ORIGINAL: AtomicUsize = AtomicUsize::new(0);

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS`: type, flags,
/// count, layout, then the descriptions (an array or an array of pointers).
const INPUTS_SIZE: usize = 24;
/// `D3D12_RAYTRACING_GEOMETRY_DESC`.
const GEOMETRY_SIZE: usize = 56;
/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC`: destination,
/// inputs, source, scratch.
const BUILD_DESC_SIZE: usize = 8 + INPUTS_SIZE + 8 + 8;

/// For [`DLL`]'s import `name` bound to `original`: the wrapper to bind
/// instead, when the switch is on and the import is the batched rehydrate.
pub fn wrap(name: &str, original: usize) -> Option<usize> {
    if mode() == Mode::Off || original == 0 {
        return None;
    }
    if !name
        .strip_prefix('?')?
        .starts_with("RehydrateRaytracingAccelerationStructureBatched2X@")
    {
        return None;
    }
    ORIGINAL.store(original, Ordering::Relaxed);
    tracing::info!(name, "rehydrate prep: wrapped");
    Some(rehydrate as Rehydrate as usize)
}

/// A field of type `T` at byte `offset` of `p`.
///
/// # Safety
/// `p + offset` must be readable for `T`.
unsafe fn field<T: Copy>(p: *const u8, offset: usize) -> T {
    // SAFETY: by the caller.
    unsafe { p.add(offset).cast::<T>().read_unaligned() }
}

/// Bytes of an index of DXGI format `format` (0: no index buffer).
fn index_size(format: u32) -> u64 {
    match format {
        // R16_UINT, R16_TYPELESS.
        57 | 53 => 2,
        // R32_UINT, R32_TYPELESS.
        42 | 39 => 4,
        _ => 0,
    }
}

/// The title ranges a structure's unpacking reads, from the inputs at
/// `inputs`.
///
/// # Safety
/// `inputs` points to the title's inputs structure.
unsafe fn ranges(inputs: *const u8, out: &mut Vec<(u64, u64)>) {
    // SAFETY: the inputs structure (24 bytes).
    let (kind, n, layout, descs) = unsafe {
        (
            field::<u32>(inputs, 0),
            field::<u32>(inputs, 8),
            field::<u32>(inputs, 12),
            field::<u64>(inputs, 16) as *const u8,
        )
    };
    // Bottom levels only, laid out as an array or an array of pointers.
    if kind != 1 || layout > 1 || descs.is_null() || n > 4096 {
        return;
    }
    for i in 0..n as usize {
        // SAFETY: the array (or array of pointers) of `n` geometry descriptions.
        let g = unsafe {
            if layout == 0 {
                descs.add(i * GEOMETRY_SIZE)
            } else {
                field::<u64>(descs, i * 8) as *const u8
            }
        };
        if g.is_null() {
            continue;
        }
        // SAFETY: one geometry description.
        match unsafe { field::<u32>(g, 0) } {
            0 => {
                // SAFETY: its triangles part.
                let (transform, ifmt, icount, vcount, ib, vb, stride) = unsafe {
                    (
                        field::<u64>(g, 8),
                        field::<u32>(g, 16),
                        field::<u32>(g, 24),
                        field::<u32>(g, 28),
                        field::<u64>(g, 32),
                        field::<u64>(g, 40),
                        field::<u64>(g, 48),
                    )
                };
                // (Bit 15 of the stride is a flag set by the title; it is not part of the stride.)
                let stride = stride & 0x7FFF;
                if vb != 0 && vcount != 0 {
                    out.push((vb, stride.max(4) * u64::from(vcount)));
                }
                if ib != 0 && icount != 0 {
                    out.push((ib, index_size(ifmt).max(2) * u64::from(icount)));
                }
                if transform != 0 {
                    out.push((transform, 48));
                }
            }
            1 => {
                // SAFETY: its boxes part: count, start, stride.
                let (count, start, stride) =
                    unsafe { (field::<u64>(g, 8), field::<u64>(g, 16), field::<u64>(g, 24)) };
                if start != 0 && count != 0 {
                    out.push((start, stride.max(24).saturating_mul(count)));
                }
            }
            _ => {}
        }
    }
}

static CALLS: AtomicU64 = AtomicU64::new(0);
static ITEMS: AtomicU64 = AtomicU64::new(0);
static MISSING_BEFORE: AtomicU64 = AtomicU64::new(0);
static MISSING_AFTER: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
static SAID: AtomicU64 = AtomicU64::new(0);

type Rehydrate = extern "system" fn(*mut u8, *mut u8, u32, *const u8, *const u64) -> i32;

extern "system" fn rehydrate(
    this: *mut u8,
    list: *mut u8,
    count: u32,
    descs: *const u8,
    extra: *const u64,
) -> i32 {
    if !descs.is_null() && count < 1 << 16 {
        let apply = mode() == Mode::On;
        let mut wanted = Vec::new();
        for i in 0..count as usize {
            wanted.clear();
            // SAFETY: `count` build descriptions; the inputs at byte 8.
            let (dest, inputs) = unsafe {
                let d = descs.add(i * BUILD_DESC_SIZE);
                (field::<u64>(d, 0), d.add(8))
            };
            // SAFETY: as above.
            unsafe { ranges(inputs, &mut wanted) };
            let (before, after, frame) = victory_gpu::prepare_inputs(&wanted, apply);
            MISSING_BEFORE.fetch_add(u64::from(before), Ordering::Relaxed);
            MISSING_AFTER.fetch_add(u64::from(after), Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            if before > 0 && SAID.fetch_add(1, Ordering::Relaxed) < 400 {
                let mut header = [0u8; 8];
                // SAFETY: a title address the title passed as the destination.
                unsafe { std::ptr::copy_nonoverlapping(dest as *const u8, header.as_mut_ptr(), 8) };
                let list: Vec<String> = wanted
                    .iter()
                    .map(|(a, l)| format!("{a:#x}+{l:#x}"))
                    .collect();
                tracing::info!(
                    "rehydrate prep: frame {} dest {dest:#x} header {:#018x}: pages without a copy {before} -> {after}; reads {}",
                    frame,
                    u64::from_le_bytes(header),
                    list.join(" ")
                );
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = (dest, frame);
        }
        ITEMS.fetch_add(u64::from(count), Ordering::Relaxed);
    }
    let calls = CALLS.fetch_add(1, Ordering::Relaxed) + 1;
    if calls.is_power_of_two() || calls % 500 == 0 {
        tracing::info!(
            calls,
            items = ITEMS.load(Ordering::Relaxed),
            pages_missing_before = MISSING_BEFORE.load(Ordering::Relaxed),
            pages_missing_after = MISSING_AFTER.load(Ordering::Relaxed),
            "rehydrate prep: unpack calls so far, and the pages their inputs had no copy of"
        );
    }
    // SAFETY: the builder's own function of this signature, bound before.
    let original: Rehydrate =
        unsafe { std::mem::transmute::<usize, Rehydrate>(ORIGINAL.load(Ordering::Relaxed)) };
    original(this, list, count, descs, extra)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prep_follows_the_builder_unless_told() {
        assert!(parse_mode(None, true) == Mode::On);
        assert!(parse_mode(None, false) == Mode::Off);
        assert!(parse_mode(Some("0"), true) == Mode::Off);
        assert!(parse_mode(Some("log"), true) == Mode::Log);
        assert!(parse_mode(Some(" 1 "), false) == Mode::On);
    }

    #[test]
    fn a_triangle_geometry_names_its_buffers_and_transform() {
        let mut g = [0u8; GEOMETRY_SIZE];
        g[8..16].copy_from_slice(&0x2_0000_3000u64.to_le_bytes());
        g[16..20].copy_from_slice(&57u32.to_le_bytes());
        g[24..28].copy_from_slice(&30u32.to_le_bytes());
        g[28..32].copy_from_slice(&10u32.to_le_bytes());
        g[32..40].copy_from_slice(&0x2_0000_1000u64.to_le_bytes());
        g[40..48].copy_from_slice(&0x2_0000_2000u64.to_le_bytes());
        g[48..56].copy_from_slice(&(12u64 | 0x8000).to_le_bytes());
        let mut inputs = [0u8; INPUTS_SIZE];
        inputs[0..4].copy_from_slice(&1u32.to_le_bytes());
        inputs[8..12].copy_from_slice(&1u32.to_le_bytes());
        inputs[16..24].copy_from_slice(&(g.as_ptr() as u64).to_le_bytes());
        let mut out = Vec::new();
        // SAFETY: both structures are live above.
        unsafe { ranges(inputs.as_ptr(), &mut out) };
        assert_eq!(
            out,
            [(0x2_0000_2000, 120), (0x2_0000_1000, 60), (0x2_0000_3000, 48)]
        );
    }
}
