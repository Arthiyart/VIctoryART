//! Ray tracing off: the compute passes that only serve the title's rays are
//! left out, their pipelines never made.
//!
//! Ray tracing is on with the structure builder (`VICTORY_BVH_BUILDER=1`,
//! the launcher's `-RayTracing`; [`asked_on`], which `builder_runs` asks
//! too) and off without it. Off, the structures hold nothing and no ray
//! hits, and the builder's own stages are dropped at their dispatch
//! (`draw.rs`). The passes below then work on nothing, and on a fresh cache
//! their pipelines stand in the workers' queue before the ones the picture
//! needs (about 1,000 of `CS_RaytracingResolve` alone). With ray tracing on
//! nothing is left out, whatever the switches below say.
//!
//! Left out with ray tracing off:
//! - the programs that shade what the rays hit (`CS_RaytracingResolve`;
//!   `VICTORY_RT_RESOLVE=1` keeps them);
//! - the program that sets rays going for the screen probes
//!   (`CS_ScreenProbes_ActivateRays`; `VICTORY_ACTIVATE_RAYS=1` keeps it);
//! - the programs that pose every animated mesh again for the ray-tracing
//!   structures only (the 30 entry points named `CSComputeSkinning*`; the
//!   picture's own skinning is named otherwise; `VICTORY_RT_SKIN=1` keeps
//!   them). From edsuuu/VI-BR-PORT ab4571df and 1556de82 (same lineage,
//!   GPL-3.0-or-later), where they were the largest share of the card's
//!   time in a cutscene;
//! - only with `VICTORY_RT_TRAVERSAL=0` (off by default, as in the source):
//!   the compute programs that walk the structures (they have a ray and box
//!   test, `image_bvh_intersect_ray` or `image_bvh64_intersect_ray`) and the
//!   ones that sort rays into bins for them ([`RAY_BIN_ENTRIES`]).
//!
//! A pipeline left out has no host pipeline and none is asked for: its
//! dispatch is dropped at once (`make::ready`), as a stage of the builder
//! is, with no wait and nothing queued.
//!
//! Taken from ScarlettPort (github.com/ZigZagBoi1/ScarlettPort, `engine/`,
//! GPL-3.0-or-later): `engine/crates/scarlett-gpu/src/pipeline/ray_tracing.rs`
//! (`omission`, `classify`, `traverses`, the entry names and the test; it
//! names DexNom/ScarlettPort ab34a8b2 as its own source) and `left_out` of
//! its `pipeline/make.rs` (the two programs told by name). Its switches
//! `SCARLETT_RT_RESOLVE` and `SCARLETT_ACTIVATE_RAYS` are the two above;
//! its `SCARLETT_RAY_TRACING=0` is `VICTORY_RT_TRAVERSAL=0` here, since
//! whether ray tracing is on is the builder's switch in this tree. Not
//! taken: its live change of the switch (`SCARLETT_AB`), and leaving out
//! the ray activation with the builder on. Unlike there, a graphics
//! pipeline is never left out.

use super::Shader;
use std::sync::{Arc, OnceLock};
use victory_shader::{Container, FourCC};

/// What a compute program does for ray tracing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Work {
    /// Shades what the rays hit.
    Resolve,
    /// Sets rays going for the screen probes.
    ActivateRays,
    /// Poses animated meshes for the structures.
    Skinning,
    /// Walks the structures.
    Traversal,
    /// Sorts rays into bins for the walk.
    RayBins,
    Other,
}

/// Whether ray tracing is asked for: the structure builder's switch
/// (`VICTORY_BVH_BUILDER=1`, the launcher's `-RayTracing`).
pub(super) fn asked_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1"))
}

/// Which of the passes stay although ray tracing is off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Kept {
    /// `VICTORY_RT_RESOLVE=1`.
    resolve: bool,
    /// `VICTORY_ACTIVATE_RAYS=1`.
    activate: bool,
    /// `VICTORY_RT_SKIN=1`.
    skin: bool,
    /// Not `VICTORY_RT_TRAVERSAL=0`: the walk and the ray bins.
    walk: bool,
}

fn kept() -> Kept {
    static KEPT: OnceLock<Kept> = OnceLock::new();
    *KEPT.get_or_init(|| {
        let is = |name: &str, value: &str| std::env::var_os(name).is_some_and(|v| v == value);
        let kept = Kept {
            resolve: is("VICTORY_RT_RESOLVE", "1"),
            activate: is("VICTORY_ACTIVATE_RAYS", "1"),
            skin: is("VICTORY_RT_SKIN", "1"),
            walk: !is("VICTORY_RT_TRAVERSAL", "0"),
        };
        if !asked_on() {
            tracing::info!(
                resolve = !kept.resolve,
                activate_rays = !kept.activate,
                skinning = !kept.skin,
                traversal_and_ray_bins = !kept.walk,
                "ray tracing is off: these of its compute passes are left out (VICTORY_RT_RESOLVE=1, VICTORY_ACTIVATE_RAYS=1, VICTORY_RT_SKIN=1 keep the first three; VICTORY_RT_TRAVERSAL=0 leaves the last out)"
            );
        }
        kept
    })
}

/// Why a pipeline of `shaders` is left out, if it is: a ray-tracing pass
/// while ray tracing is off.
pub(super) fn omission(shaders: &[Arc<Shader>]) -> Option<&'static str> {
    if asked_on() {
        return None;
    }
    let kept = kept();
    shaders
        .iter()
        .filter(|s| s.stage == "compute")
        .find_map(|s| reason(classify(&s.container, !kept.walk), false, kept))
}

/// Why a program doing `work` is left out, with ray tracing on or off.
fn reason(work: Work, on: bool, kept: Kept) -> Option<&'static str> {
    if on {
        return None;
    }
    match work {
        Work::Resolve if !kept.resolve => Some("a pass that shades ray-tracing hits, left out with ray tracing off"),
        Work::ActivateRays if !kept.activate => Some("the screen probes' ray activation, left out with ray tracing off"),
        Work::Skinning if !kept.skin => Some("a skinning pass for the ray-tracing structures, left out with ray tracing off"),
        Work::Traversal if !kept.walk => Some("a walk of the ray-tracing structures, left out with ray tracing off"),
        Work::RayBins if !kept.walk => Some("a sorting of rays into bins, left out with ray tracing off"),
        _ => None,
    }
}

/// The entry names of the programs that sort rays into bins, as their
/// containers' PSV0 parts begin them.
const RAY_BIN_ENTRIES: [&[u8]; 5] = [
    b"CS_ScreenProbes_EvaluateRayRequests_RayBinning_",
    b"CS_RayBudgeting_Cull_RayBinning_",
    b"CS_ScreenProbes_GenerateRayBins_",
    b"CS_GenerateRayBins_",
    b"CS_GenerateRayBinOffsets_",
];

fn named(container: &[u8], name: &[u8]) -> bool {
    container.windows(name.len()).any(|w| w == name)
}

/// What the compute program in `container` does for ray tracing. The first
/// two kinds are told by the entry name anywhere in the container; the walk
/// and the ray bins, which take parsing the container and decoding its code,
/// only if `walks` asks for them.
fn classify(container: &[u8], walks: bool) -> Work {
    if named(container, b"CS_RaytracingResolve") {
        return Work::Resolve;
    }
    if named(container, b"CS_ScreenProbes_ActivateRays") {
        return Work::ActivateRays;
    }
    if named(container, b"CSComputeSkinning") {
        return Work::Skinning;
    }
    if !walks {
        return Work::Other;
    }
    let Ok(c) = Container::parse(container) else {
        return Work::Other;
    };
    if c.part(FourCC::PSV0).is_some_and(|psv| {
        psv.data
            .split(|b| *b == 0)
            .any(|entry| RAY_BIN_ENTRIES.iter().any(|name| entry.starts_with(name)))
    }) {
        return Work::RayBins;
    }
    let Some(programs) = c
        .part(FourCC::DXIL)
        .and_then(|p| victory_shader::native_programs(p.data).ok())
    else {
        return Work::Other;
    };
    if programs.iter().any(|p| traverses(&p.code)) {
        return Work::Traversal;
    }
    Work::Other
}

fn traverses(code: &[u8]) -> bool {
    // The fast scan excludes programs without either MIMG header. Only the
    // decoder can tell a real instruction from a literal or unreachable data.
    code.chunks_exact(4).any(|bytes| {
        let word = u32::from_le_bytes(bytes.try_into().unwrap());
        word >> 26 == 0x3c && (word >> 18) & 0x7e == 0x66 && word & 1 != 0
    }) && victory_shader::gfx10::decode(code).is_ok_and(|instructions| {
        instructions
            .iter()
            .any(|i| matches!(i.name(), Some("image_bvh_intersect_ray" | "image_bvh64_intersect_ray")))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_executed_bvh_opcodes_identify_a_traversal_shader() {
        let run = |words: &[u32]| traverses(&words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>());
        for header in [0xf198_9f07, 0xf19c_9f07] {
            assert!(run(&[header, 0x020d01, 0x05040302, 0x09080706, 0x000c0b0a, 0xbf810000]));
            assert!(!run(&[0xbe98_03ff, header, 0xbf810000])); // scalar literal
            assert!(!run(&[0xbf810000, header])); // unreachable tail
        }
        assert_eq!(classify(b"not a container", true), Work::Other);
    }

    #[test]
    fn the_two_named_programs_are_told_by_their_entry_names() {
        assert_eq!(classify(b"....CS_RaytracingResolve_Diffuse_17\0....", false), Work::Resolve);
        assert_eq!(classify(b"\0CS_ScreenProbes_ActivateRays\0", false), Work::ActivateRays);
        assert_eq!(classify(b"\0CS_ScreenProbes_TemporalResolve_3\0", false), Work::Other);
        assert_eq!(classify(b"\0CSComputeSkinning_4Bones_2\0", false), Work::Skinning);
        assert_eq!(classify(b"\0CS_PedStandardSkinning_1\0", false), Work::Other);
        // Not asked, the ray bins are not looked for.
        assert_eq!(classify(b"\0CS_GenerateRayBins_1\0", false), Work::Other);
    }

    /// With ray tracing on nothing is left out, whatever the switches; off,
    /// the two named kinds are unless kept, the walk and the bins only when
    /// asked.
    #[test]
    fn nothing_is_left_out_with_ray_tracing_on() {
        let all = [Work::Resolve, Work::ActivateRays, Work::Skinning, Work::Traversal, Work::RayBins, Work::Other];
        let default = Kept { resolve: false, activate: false, skin: false, walk: true };
        let none = Kept { resolve: false, activate: false, skin: false, walk: false };
        let every = Kept { resolve: true, activate: true, skin: true, walk: true };
        for work in all {
            for kept in [default, none, every] {
                assert_eq!(reason(work, true, kept), None);
            }
            assert_eq!(reason(work, false, every), None);
            assert_eq!(reason(work, false, none).is_some(), work != Work::Other);
            assert_eq!(
                reason(work, false, default).is_some(),
                matches!(work, Work::Resolve | Work::ActivateRays | Work::Skinning)
            );
        }
    }

    /// Only a compute stage is looked at (unless this run has ray tracing
    /// on or keeps the pass: then nothing is left out at all).
    #[test]
    fn a_graphics_stage_is_never_left_out() {
        let pixel = super::super::shader("pixel", b"ray-tracing-test CS_RaytracingResolve in a pixel stage");
        assert_eq!(omission(&[pixel]), None);
        let compute = super::super::shader("compute", b"ray-tracing-test CS_RaytracingResolve in a compute stage");
        let expected = reason(Work::Resolve, asked_on(), kept());
        assert_eq!(omission(&[compute]), expected);
    }
}
