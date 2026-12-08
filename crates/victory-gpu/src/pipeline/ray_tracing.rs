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
//! - the programs that copy animated vertices into the structures' arenas
//!   for their update (`CopyForBVHUpdate`, told by `CopyForBVH`), which
//!   only the builder reads (`VICTORY_BVH_COPY=1` keeps them). From
//!   vix0e0e/VIctory-LITE 99099e9bd (`left_out` of its `pipeline/make.rs`;
//!   reverted once there in 1d3507cb6 with two other changes while chasing
//!   a missing scene, then put back);
//! - only with `VICTORY_RT_TRAVERSAL=0` (off by default, as in the source):
//!   the compute programs that walk the structures (they have a ray and box
//!   test, `image_bvh_intersect_ray` or `image_bvh64_intersect_ray`) and the
//!   ones that sort rays into bins for them ([`RAY_BIN_ENTRIES`]).
//!
//! - by shader hash, VIctory-LITE's non-RT cut list ([`CUTS`];
//!   `VICTORY_RT_OFF_CUTS=0` keeps all of them, `VICTORY_RT_OFF_KEEP=<group>[,..]`
//!   keeps the groups named: `bvh`, `probes`, `defrag`, `haze`). From
//!   vix0e0e/VIctory-LITE be4eeeb88 (its `VICTORY_SKIP_PIPELINES` default,
//!   ~40 ms of a GTX 1650's frame, "zero visual loss" there).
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
    /// Copies animated vertices for the structures' update.
    BvhCopy,
    /// Walks the structures.
    Traversal,
    /// Sorts rays into bins for the walk.
    RayBins,
    Other,
}

/// Whether ray tracing is asked for: the structure builder's switch
/// (`VICTORY_BVH_BUILDER=1`, the launcher's `-RayTracing`).
pub(crate) fn asked_on() -> bool {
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
    /// `VICTORY_BVH_COPY=1`.
    copy: bool,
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
            copy: is("VICTORY_BVH_COPY", "1"),
            walk: !is("VICTORY_RT_TRAVERSAL", "0"),
        };
        if !asked_on() {
            tracing::info!(
                resolve = !kept.resolve,
                activate_rays = !kept.activate,
                skinning = !kept.skin,
                bvh_copy = !kept.copy,
                traversal_and_ray_bins = !kept.walk,
                "ray tracing is off: these of its compute passes are left out (VICTORY_RT_RESOLVE=1, VICTORY_ACTIVATE_RAYS=1, VICTORY_RT_SKIN=1, VICTORY_BVH_COPY=1 keep the first four; VICTORY_RT_TRAVERSAL=0 leaves the last out)"
            );
        }
        kept
    })
}

/// For the GPU profile (`crate::host::gpuprof`, `VICTORY_GPU_PROFILE`): the
/// ray-tracing work of a compute program, as [`classify`] tells it (walks
/// decoded too), by a short name; `None` for other programs.
pub(crate) fn profile_work(shader: &Shader) -> Option<&'static str> {
    if shader.stage != "compute" {
        return None;
    }
    match classify(shader.container.bytes(), true) {
        Work::Resolve => Some("rt-resolve"),
        Work::ActivateRays => Some("rt-activate"),
        Work::Skinning => Some("rt-skinning"),
        Work::BvhCopy => Some("bvh-copy"),
        Work::Traversal => Some("rt-walk"),
        Work::RayBins => Some("rt-bins"),
        Work::Other => None,
    }
}

/// For the GPU profile: the entry names a shader's container carries (its
/// PSV0 part's strings that look like identifiers; else the first
/// `CS_`/`VS_`/`PS_`/`MS_`/`AS_` name in its bytes), joined by `/`.
pub(crate) fn profile_entry(shader: &Shader) -> Option<String> {
    entry_names(shader.container.bytes())
}

fn entry_names(container: &[u8]) -> Option<String> {
    let ident = |s: &[u8]| {
        s.len() >= 3
            && s[0].is_ascii_alphabetic()
            && s.iter().all(|b| b.is_ascii_alphanumeric() || *b == b'_')
            && s.contains(&b'_')
    };
    if let Ok(c) = Container::parse(container)
        && let Some(psv) = c.part(FourCC::PSV0)
    {
        let mut names: Vec<&[u8]> = Vec::new();
        for s in psv.data.split(|b| *b == 0) {
            if ident(s) && !names.contains(&s) {
                names.push(s);
            }
        }
        if !names.is_empty() {
            let names: Vec<String> = names.iter().take(2).map(|s| String::from_utf8_lossy(s).into_owned()).collect();
            return Some(names.join("/"));
        }
    }
    for prefix in [b"CS_", b"VS_", b"PS_", b"MS_", b"AS_"] {
        if let Some(at) = container.windows(3).position(|w| w == prefix) {
            let end = container[at..].iter().position(|b| !(b.is_ascii_alphanumeric() || *b == b'_')).unwrap_or(container.len() - at);
            if end > 3 {
                return Some(String::from_utf8_lossy(&container[at..at + end]).into_owned());
            }
        }
    }
    None
}

/// Why a pipeline of `shaders` is left out, if it is: a ray-tracing pass
/// while ray tracing is off.
pub(super) fn omission(shaders: &[Arc<Shader>]) -> Option<&'static str> {
    if asked_on() {
        return None;
    }
    let kept = kept();
    let cuts = cuts();
    shaders.iter().filter(|s| s.stage == "compute").find_map(|s| {
        reason(classify(s.container.bytes(), !kept.walk), false, kept).or_else(|| cut_reason(cut_of(&s.hash)?, false, cuts))
    })
}

/// A group of [`CUTS`]: compute passes VIctory-LITE leaves out with ray
/// tracing off, by container hash.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Cut {
    /// The title's programs that skin, deform or unpack geometry for the
    /// ray-tracing structures only (41, one library): only the structure
    /// builder's stages read what they write (ZigZagBoi1/ScarlettPort
    /// 6795fe4cc measured every reader of their output buffer; same picture,
    /// 118-129 -> 82-83 ms median frame on an RTX 3060). Not the
    /// `CSComputeSkinning*` programs above: these are told by hash. Our runs
    /// x1-x6 bind 8 of them. Visual risk: none known.
    BvhInputs,
    /// Four light-probe passes LITE names `CS_Primary_GatherCopy`,
    /// `GatherVBuffer_WithFar`, `ShadeCopy` and `RegisterAllocationRequests`
    /// (five hashes; credited there to Dathinel/victory-4gb), RT-only there.
    /// Our runs bind four of the five. Visual risk: the name to hash mapping
    /// is LITE's alone (no container of ours names them); they run before the
    /// screen probes' resolve the ambient stand-in (`crate::ambient`) writes
    /// over, so if the stand-in is off (`VICTORY_AMBIENT=0`) what the title
    /// leaves there may change.
    Probes,
    /// `CS_DefragHeap_ComputeRelocations`, the decal heap's relocation step
    /// (02384a60fda6f2d0; foxhound's launcher leaves it out too). Visual risk:
    /// the decal heap is never compacted, so in a long session new decals
    /// (bullet holes, blood, tyre marks) could stop appearing once it is full.
    DecalDefrag,
    /// `CS_IndirectApplyDiffusionInScattering_HeatHaze` (731a39171b568298;
    /// foxhound and vilocity leave it out: blurred blocks over lamps and lit
    /// signs, smearing in motion vectors inside silhouettes). Visual risk:
    /// no heat shimmer, and the in-scattering it applies is gone.
    HeatHaze,
}

/// VIctory-LITE's `VICTORY_SKIP_PIPELINES` default, by group. Not taken:
/// `CS_GenBlurArgs` (vilocity: left out, a shirt went black).
/// From vix0e0e/VIctory-LITE be4eeeb88 (Play-4GB-VRAM.cmd); the 41 geometry
/// inputs are ZigZagBoi1/ScarlettPort 6795fe4cc's `BVH_INPUTS` (engine/,
/// GPL-3.0-or-later).
pub(super) const CUTS: [(Cut, &str, &[&str]); 4] = [
    (
        Cut::BvhInputs,
        "bvh",
        &[
            "023439f44041b689", "1a77e876755eff12", "207bf7d2f14a87e6", "2cb480030989538a", "3cf39f4495b908d0",
            "409e2cddc90b6d0d", "4518151afe8c6c09", "60b09004fef7f2f1", "64fe9fa3cb71d57f", "6b39336022e5e663",
            "71ab19b0a4669299", "75bd00da58a1615c", "77edaab306206e9a", "81dc252c4d183e30", "822e62ded676ef45",
            "827b309e779552d7", "82a2ad6d07417d36", "878933b499cfa14d", "8f9eb68d0c6dd5cf", "904e7a51e3fab26c",
            "90a0692af4320129", "952fd529dd779b27", "96d1ef386a0ddcfb", "9db486cee396e315", "9ffcaff533995118",
            "a567b9ef845fb680", "aff8936db59182b7", "b5a672a450b321e2", "b8e420aac4197681", "c7213dc64c67638b",
            "c7aef9c89f12051f", "c968414adaaeb93d", "ca2c77616107b128", "cb90a66c7fe122aa", "cd34b8dd52ee5c0c",
            "ced45910ad577dcb", "d28b4922384831fe", "d3022ba8427bc72c", "dd24ff46af3ae6ee", "e06a21f3cea46973",
            "f16876929fa64f9f",
        ],
    ),
    (
        Cut::Probes,
        "probes",
        &["ce33eeaaf36bce05", "cfd83392ec9ae408", "3592426e3e9142d8", "4a1a6cda9de2974b", "14264103296aa43a"],
    ),
    (Cut::DecalDefrag, "defrag", &["02384a60fda6f2d0"]),
    (Cut::HeatHaze, "haze", &["731a39171b568298"]),
];

/// The group of [`CUTS`] a shader hash is in.
fn cut_of(hash: &str) -> Option<Cut> {
    CUTS.iter().find(|(_, _, hashes)| hashes.contains(&hash)).map(|(cut, _, _)| *cut)
}

/// Which groups of [`CUTS`] are left out (indexed as [`CUTS`]), from
/// `VICTORY_RT_OFF_CUTS` (on unless `0`) and `VICTORY_RT_OFF_KEEP`.
fn cuts_from(on: bool, keep: &str) -> [bool; CUTS.len()] {
    let keep: Vec<String> = keep.split(',').map(|k| k.trim().to_ascii_lowercase()).collect();
    CUTS.map(|(_, name, _)| on && !keep.iter().any(|k| k == name || k == "all"))
}

fn cuts() -> [bool; CUTS.len()] {
    static CUTS_ON: OnceLock<[bool; CUTS.len()]> = OnceLock::new();
    *CUTS_ON.get_or_init(|| {
        let on = crate::toggled!("VICTORY_RT_OFF_CUTS");
        let cuts = cuts_from(on, &std::env::var("VICTORY_RT_OFF_KEEP").unwrap_or_default());
        if !asked_on() {
            let left: Vec<&str> = CUTS.iter().zip(cuts).filter(|(_, c)| *c).map(|((_, n, _), _)| *n).collect();
            tracing::info!(
                groups = ?left,
                "ray tracing is off: VIctory-LITE's cut passes left out (VICTORY_RT_OFF_CUTS=0 keeps them all; VICTORY_RT_OFF_KEEP=bvh,probes,defrag,haze keeps those named)"
            );
        }
        cuts
    })
}

/// Why a pass of `cut` is left out, with ray tracing on or off.
fn cut_reason(cut: Cut, on: bool, cuts: [bool; CUTS.len()]) -> Option<&'static str> {
    let at = CUTS.iter().position(|(c, _, _)| *c == cut)?;
    if on || !cuts[at] {
        return None;
    }
    Some(match cut {
        Cut::BvhInputs => "geometry input of the ray-tracing structures, left out with ray tracing off",
        Cut::Probes => "an RT-only light-probe pass (VIctory-LITE), left out with ray tracing off",
        Cut::DecalDefrag => "the decal heap's relocation step (VIctory-LITE), left out with ray tracing off",
        Cut::HeatHaze => "the heat haze (VIctory-LITE), left out with ray tracing off",
    })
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
        Work::BvhCopy if !kept.copy => Some("copies vertices for the ray-tracing structures' update, left out with ray tracing off"),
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
    // From vix0e0e/VIctory-LITE 99099e9bd
    if named(container, b"CopyForBVH") {
        return Work::BvhCopy;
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
    fn the_profile_names_a_program_by_its_entry() {
        // Not a container: the first entry-like name in its bytes.
        assert_eq!(entry_names(b"..\0CS_RaytracingResolve_Diffuse_17\0..").as_deref(), Some("CS_RaytracingResolve_Diffuse_17"));
        assert_eq!(entry_names(b"xxPS_Bloom\0").as_deref(), Some("PS_Bloom"));
        assert_eq!(entry_names(b"no name here").as_deref(), None);
        assert_eq!(entry_names(b"CS_").as_deref(), None);
    }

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
        assert_eq!(classify(b"\0CopyForBVHUpdate_2\0", false), Work::BvhCopy);
        // Not asked, the ray bins are not looked for.
        assert_eq!(classify(b"\0CS_GenerateRayBins_1\0", false), Work::Other);
    }

    /// With ray tracing on nothing is left out, whatever the switches; off,
    /// the two named kinds are unless kept, the walk and the bins only when
    /// asked.
    #[test]
    fn nothing_is_left_out_with_ray_tracing_on() {
        let all = [Work::Resolve, Work::ActivateRays, Work::Skinning, Work::BvhCopy, Work::Traversal, Work::RayBins, Work::Other];
        let default = Kept { resolve: false, activate: false, skin: false, copy: false, walk: true };
        let none = Kept { resolve: false, activate: false, skin: false, copy: false, walk: false };
        let every = Kept { resolve: true, activate: true, skin: true, copy: true, walk: true };
        for work in all {
            for kept in [default, none, every] {
                assert_eq!(reason(work, true, kept), None);
            }
            assert_eq!(reason(work, false, every), None);
            assert_eq!(reason(work, false, none).is_some(), work != Work::Other);
            assert_eq!(
                reason(work, false, default).is_some(),
                matches!(work, Work::Resolve | Work::ActivateRays | Work::Skinning | Work::BvhCopy)
            );
        }
    }

    /// LITE's 48 hashes, each in one group; the master switch and the keep
    /// list; nothing with ray tracing on. `CS_GenBlurArgs` is not there.
    #[test]
    fn the_lite_cuts_are_grouped_and_switched() {
        let all: Vec<&str> = CUTS.iter().flat_map(|(_, _, h)| h.iter().copied()).collect();
        assert_eq!(all.len(), 48);
        let mut unique = all.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), 48);
        assert!(all.iter().all(|h| h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit())));
        assert_eq!(CUTS[0].2.len(), 41);
        assert_eq!(cut_of("731a39171b568298"), Some(Cut::HeatHaze));
        assert_eq!(cut_of("02384a60fda6f2d0"), Some(Cut::DecalDefrag));
        assert_eq!(cut_of("e06a21f3cea46973"), Some(Cut::BvhInputs));
        assert_eq!(cut_of("3592426e3e9142d8"), Some(Cut::Probes));
        // The motion blur's (vilocity: CS_GenBlurArgs a black shirt) are not.
        assert_eq!(cut_of("9f3ecb8d133084bf"), None);

        assert_eq!(cuts_from(true, ""), [true; 4]);
        assert_eq!(cuts_from(false, ""), [false; 4]);
        assert_eq!(cuts_from(true, "Haze, defrag"), [true, true, false, false]);
        assert_eq!(cuts_from(true, "all"), [false; 4]);
        for (cut, _, _) in CUTS {
            assert!(cut_reason(cut, false, [true; 4]).is_some());
            assert_eq!(cut_reason(cut, true, [true; 4]), None);
            assert_eq!(cut_reason(cut, false, [false; 4]), None);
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
