//! A stand-in for the indirect light the title traces rays for.
//!
//! With the ray-tracing structure builder off (`crate::pipeline::builder_runs`)
//! the title's rays find nothing. Its program that resolves the diffuse light
//! of its screen probes (`CS_ScreenProbes_TemporalResolve_*`) then leaves the
//! sky's light outdoors, nothing indoors (walls are black where no lamp or
//! sun reaches) and, in blocks of the picture's tiles, what the probes'
//! memory held. Right after that program the light is raised to an estimate
//! and bounded by a multiple of it.
//!
//! That a stand-in can be put there, and in which of the program's images,
//! is beloooo's find (VIctory-Belobug-AMD, 06031237, 4f45ab88, cd9f78ce,
//! GPL-3.0-or-later), which puts a constant there, shaded in creases from the
//! scene's depth. The estimate here is worked out from the frame instead, so
//! it follows the hour, the room and its lamps by itself: the light the
//! visible surfaces send out (the title keeps it for its own screen traces:
//! `CS_CacheScreenSpaceRadiance`, the frame before) is averaged in 64x36
//! cells, and every point gets the mean of the cells weighted by the share of
//! its surroundings they cover, as a directional value (first-order harmonics
//! at 160x90 points, taken between them by depth).
//!
//! What it assumes: what is not on screen sends out what is (with a slow
//! mean of the last seconds, so that turning into a dark corner is not black
//! at once). No occlusion but the creases'.
//!
//! `VICTORY_AMBIENT`:
//! - unset or `0`/`off`: the title's own output.
//! - a number: that share of the estimate (1: all of it).
//! - `estimate:<share>:<least>`: the same, never under the constant
//!   `<least>`. (From edsuuu/VIctory a071066b1.)
//! - `constant:<level>`: the constant, as beloooo's fork has it.
//! - `constant:<level>:<share>`: the constant, or that share of the light
//!   around (the slow mean of what is on screen) where that is more: by day
//!   outdoors a constant fit for a night indoors leaves what the sun does
//!   not reach black (the boat of the first open-world mission). (From
//!   edsuuu/VIctory 031d6e7f2.)
//!
//! The estimate fails when the screen shows little of what lights the place:
//! out of doors, looking down at the road, the screen is dark asphalt and the
//! estimate falls to a fraction of the sky's light, which the title's probes
//! hold whichever way the camera looks; bounding that by four times the
//! estimate made car, road and trucks nearly black. `VICTORY_AMBIENT_TYPICAL`
//! (on unless `0`; estimate mode only) lets the title's own light decide:
//! each frame its resolve's output is tallied at the 160x90 points (four
//! places each, not the sky, not the magenta leftover) and its median taken,
//! its typical light (about 0 indoors, where it leaves black; the sky's light
//! out of doors). Then what it left counts up to `most` times the estimate or
//! its typical light, whichever is more; the estimate is raised by the share
//! of it the typical light does not give (all of it indoors) and at pixels
//! far below the typical light (blocks it left black); the air's bound and
//! the reflections' are never below their multiple of it. Indoors (typical
//! light 0) every pass gives what it gave before. (Hand-ported from
//! ReTerryDavis/ReVIctory 8236863be, with de114c989's quantile,
//! GPL-3.0-or-later.) `VICTORY_RAW_LIGHT=1` (off unless set) tallies the
//! resolve's pre-temporal radiance instead, which holds none of the last
//! frame's raise: see [`raw_light`]. (From ReTerryDavis/ReVIctory 81a5b56a3.)
//!
//! `VICTORY_AMBIENT_KEY=<mean>:<most gain>` (unset: off) raises the stand-in
//! in scenes darker than a key: see [`key`]. (From edsuuu/VIctory 7656395dd.)
//!
//! `VICTORY_AMBIENT_SHADE=<strength>,<radius in metres>` sets the creases.
//!
//! `VICTORY_AMBIENT_SKY=<share>` (unset: off) gives what lies out of doors
//! in shade a floor of the sky's light, which the estimate misses: it only
//! knows what the screen shows, and in the shade of a shed or a tree that is
//! the dark ground and the dark wall, not the sky above the camera; with the
//! title's leftover bounded by four times that, the shade stayed nearly
//! black (run ow2). See [`sky`].
//!
//! The air of a room is lit by the same probes: without rays they hold the
//! sky's light indoors too, a brown veil at sunset. `VICTORY_AMBIENT_AIR`
//! bounds what the air scatters by a multiple of the light around.
//!
//! Reflections are traced too, at half the picture's size: rays the
//! title's screen-space march resolves (`CS_ResolveScreenSpace`) take the
//! light seen on screen; the others go to the structures, find nothing, and
//! `CS_RayMiss` gives each the sky's light from the sky's cube maps (10 to 30
//! against 0.01 to 0.1 for the room the eyes and floors are in, and blue:
//! eyes glow white-blue, glossy surfaces shine). `VICTORY_AMBIENT_SPECULAR`
//! puts in, right after that program, the same estimate taken along the
//! reflected direction ([`Role::Miss`]); the screen-space resolve that comes
//! next still writes what it found over it. On whenever the stand-in above
//! is (share 1, the value trustno1's launcher sets); `0`/`off`: the title's
//! sky. (Hand-ported from trustno1-coder/VIctory-NVIDIA 2db59d48 and
//! 9f6fb779, GPL-3.0-or-later; there it is off unless set.)

use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;

use crate::host::{HostList, host};

/// Programs of the title the stand-in follows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Role {
    /// Resolves the diffuse light (`CS_ScreenProbes_TemporalResolve*`;
    /// `cb`: the checkerboard `_CB` variants, whose diffuse light is at
    /// [`LIGHT_CB`]). // From ReTerryDavis/ReVIctory b1d65e8bd
    Resolve { cb: bool },
    /// Keeps the light visible surfaces send out.
    Radiance,
    /// Adds the lamps' light to what the air scatters (the last program
    /// that writes that volume before it is summed up along the view).
    Air,
    /// Gives the reflection rays that found nothing the sky's light
    /// (`CS_RayMiss`, not `CS_RayMiss_Volumetrics` nor the screen probes').
    Miss,
}

/// The program's part in this, by its name in the container.
pub(crate) fn role(container: &[u8]) -> Option<Role> {
    let has = |name: &[u8]| container.windows(name.len()).any(|w| w == name);
    // (The `_CB` names first: they hold the plain one.) // From
    // ReTerryDavis/ReVIctory b1d65e8bd
    if has(b"CS_ScreenProbes_TemporalResolve_CB") {
        Some(Role::Resolve { cb: true })
    } else if has(b"CS_ScreenProbes_TemporalResolve") {
        Some(Role::Resolve { cb: false })
    } else if has(b"CS_CacheScreenSpaceRadiance") {
        Some(Role::Radiance)
    } else if has(b"CS_AccumulateLocalLightInscatteringVolume") {
        Some(Role::Air)
    } else if is_miss(container) {
        Some(Role::Miss)
    } else {
        None
    }
}

/// `CS_RayMiss_` and the eight hex digits of a variant's hash.
fn is_miss(container: &[u8]) -> bool {
    const NAME: &[u8] = b"CS_RayMiss_";
    container.windows(NAME.len() + 9).any(|w| {
        w.starts_with(NAME) && w[NAME.len()..NAME.len() + 8].iter().all(u8::is_ascii_hexdigit) && w[NAME.len() + 8] == b'_'
    })
}

/// Where the resolve writes the diffuse light (R9G9B9E5 as 32-bit integers)
/// and reads the scene's depth, and where the other writes the light of
/// visible surfaces: root parameter and place in its table, in dwords.
pub(crate) const LIGHT: (u8, u32) = (1, 176);
pub(crate) const DEPTH: (u8, u32) = (0, 464);
/// Where the checkerboard resolves (`CS_ScreenProbes_TemporalResolve_CB_*`,
/// cf76630573822d04 and its `_ReflectiveCaustics` 3b4f6eb5edb79848) write
/// the diffuse light: their [`LIGHT`] holds another image. // From
/// ReTerryDavis/ReVIctory b1d65e8bd
pub(crate) const LIGHT_CB: (u8, u32) = (1, 184);

/// `VICTORY_AMBIENT_LIGHT_CB` (on unless `0`): the checkerboard resolves'
/// stand-in writes the light at [`LIGHT_CB`]. `0`: at [`LIGHT`] as before.
/// // From ReTerryDavis/ReVIctory b1d65e8bd
pub(crate) fn light_cb() -> bool {
    crate::toggled!("VICTORY_AMBIENT_LIGHT_CB")
}

/// Where a resolve of `cb` writes the diffuse light.
pub(crate) fn light_at(cb: bool) -> (u8, u32) {
    if cb && light_cb() { LIGHT_CB } else { LIGHT }
}

/// Where the resolve reads the current frame's diffuse probe radiance before
/// it blends it with its temporal history (an SRV, R9G9B9E5, the picture's
/// size); [`RAW_LIGHT_CB`] for the checkerboard `_CB` variants. That history
/// holds what the stand-in's `raise` wrote the frame before, so the light at
/// [`LIGHT`] is partly our own; this is the title's alone. // From
/// ReTerryDavis/ReVIctory 81a5b56a3
pub(crate) const RAW_LIGHT: (u8, u32) = (1, 120);
pub(crate) const RAW_LIGHT_CB: (u8, u32) = (1, 128);

/// Where a resolve of `cb` reads its pre-temporal radiance.
pub(crate) fn raw_light_at(cb: bool) -> (u8, u32) {
    if cb { RAW_LIGHT_CB } else { RAW_LIGHT }
}

/// `VICTORY_RAW_LIGHT=1` (off unless set and not `0`): the title's typical
/// light (`VICTORY_AMBIENT_TYPICAL`) is tallied from the resolve's
/// pre-temporal radiance ([`RAW_LIGHT`]) instead of its output at [`LIGHT`],
/// which carries the previous frame's `raise` through the temporal history:
/// a `raise -> history -> tally` loop that made brightly lit interiors look
/// sky-lit (a typical light well above 0 indoors) and bounded the estimate
/// by our own last output. Only with `VICTORY_AMBIENT_TYPICAL` in the
/// estimate mode (else nothing is tallied); a resolve without such a view
/// tallies [`LIGHT`] as before. // From ReTerryDavis/ReVIctory 81a5b56a3
/// (there always on, without a switch).
pub(crate) fn raw_light() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_RAW_LIGHT");
        if on && !typical_on() {
            tracing::warn!("VICTORY_RAW_LIGHT does nothing without VICTORY_AMBIENT_TYPICAL=1 in the estimate mode");
        }
        on
    }) && typical_on()
}
/// Where the resolve the prison runs
/// (`CS_ScreenProbes_TemporalResolve_ReflectiveCaustics`, 34fb51b8a0312e82)
/// has the depth plane's view: at [`DEPTH`] it has the stencil plane's (it
/// reads its second channel), which read as depth put every point at the
/// far plane: no normals, creases or cell places. (From ReTerryDavis/
/// ReVIctory f7126d951 and edsuuu 783b2e11d, GPL-3.0-or-later.)
pub(crate) const TRUE_DEPTH: (u8, u32) = (0, 688);

/// `VICTORY_AMBIENT_TRUE_DEPTH` (on unless `0`): the resolve's passes read
/// the depth plane: the view at [`DEPTH`] if it is one, else the view of the
/// same texture's depth plane the program reads elsewhere ([`TRUE_DEPTH`]
/// first; `draw.rs` `ambient_depth`). `0`: the view at [`DEPTH`] whatever
/// it is, as before. (edsuuu 783b2e11d has it off while tried; Vice-Tay
/// fa8fc1d46 + 292adb5, in cbl as d5608c83f, on: "broad areas of
/// almost-black shade cleared" there.)
pub(crate) fn true_depth() -> bool {
    crate::toggled!("VICTORY_AMBIENT_TRUE_DEPTH")
}
pub(crate) const RADIANCE: (u8, u32) = (1, 16);
/// Where the light the air scatters is.
pub(crate) const AIR: (u8, u32) = (1, 32);
/// Where the miss program writes the reflected light (R11G11B10, half the
/// picture's size) and where it reads the depth it is given (a 32-bit depth
/// of the picture's size).
pub(crate) const MISS_LIGHT: (u8, u32) = (1, 104);
pub(crate) const MISS_DEPTH: (u8, u32) = (0, 1000);
/// The miss program's first root constant: which surfaces its rays are of.
pub(crate) const MISS_OPAQUE: u32 = 0;
pub(crate) const MISS_ALPHA: u32 = 1;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Set {
    Off,
    /// The share of the estimate, and the least light it gives (0: none).
    /// // From edsuuu/VIctory a071066b1
    Estimate(f32, f32),
    /// The level, and the share of the light around that takes its place
    /// where that is more (0: none). // From edsuuu/VIctory 031d6e7f2
    Constant(f32, f32),
}

fn parse(set: &str) -> Set {
    let set = set.trim();
    let number = |t: &str| t.trim().parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0);
    let pair = |rest: &str| {
        let (a, b) = rest.split_once(':').unwrap_or((rest, ""));
        (number(a), number(b).unwrap_or(0.0))
    };
    if let Some(rest) = set.strip_prefix("constant:") {
        let (level, share) = pair(rest);
        return level.map_or(Set::Off, |level| Set::Constant(level, share));
    }
    // `estimate:<share>:<least>`: the estimate, never under the constant
    // `<least>` (a room the estimate finds dark keeps the night constant).
    // (From edsuuu/VIctory a071066b1.)
    if let Some(rest) = set.strip_prefix("estimate:") {
        let (level, least) = pair(rest);
        return level.map_or(Set::Off, |level| Set::Estimate(level, least));
    }
    number(set).map_or(Set::Off, |level| Set::Estimate(level, 0.0))
}

/// `VICTORY_AMBIENT_CELLS=full`: the light around is averaged over every
/// texel of each of the 64x36 cells of the kept radiance (10x10 at 640x360),
/// not 5x5 of them: a fluorescent tube one or two texels thin is then counted
/// in every frame, not only when a sample falls on it (which made the
/// estimate flicker as the camera turned). Unset: 5x5, as before. (From
/// edsuuu/VIctory a071066b1.)
fn full_cells() -> bool {
    static SET: OnceLock<bool> = OnceLock::new();
    *SET.get_or_init(|| std::env::var("VICTORY_AMBIENT_CELLS").is_ok_and(|v| v.trim() == "full"))
}

fn set() -> Set {
    static SET: OnceLock<Set> = OnceLock::new();
    *SET.get_or_init(|| match parse(&std::env::var("VICTORY_AMBIENT").unwrap_or_default()) {
        // With the band asked for and no share, the band's level. (From
        // avatarmanz/VIctory 77137b983.)
        Set::Off => rt_band().map_or(Set::Off, |b| Set::Estimate(b.level, 0.0)),
        set => set,
    })
}

/// With ray tracing (`VICTORY_AMBIENT_RT=<least>,<most>[,<level>]`; unset:
/// off, the title's own light whenever the builder runs): the diffuse light
/// the title's resolve leaves is kept between `least` and `most` times the
/// estimate (`level`: the share of the estimate when `VICTORY_AMBIENT` is
/// not set, 0.8). The title's traced light flickers and goes black indoors
/// while the structures its rays walk are partly wrong (avatarmanz's diner
/// of the opening: walls and ceiling black under lit lamps): its detail
/// stays inside the band, its swings and black rooms do not. Only the
/// resolve and the kept radiance take part while the builder runs, not the
/// reflections' and the air's stand-ins. From avatarmanz/VIctory 77137b983.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct Band {
    least: f32,
    most: f32,
    level: f32,
}

pub(crate) fn rt_band() -> Option<Band> {
    static SET: OnceLock<Option<Band>> = OnceLock::new();
    *SET.get_or_init(|| {
        let band = parse_band(&std::env::var("VICTORY_AMBIENT_RT").ok()?)?;
        tracing::info!(least = band.least, most = band.most, level = band.level, "the stand-in keeps the traced indirect light in a band (VICTORY_AMBIENT_RT)");
        Some(band)
    })
}

fn parse_band(set: &str) -> Option<Band> {
    let mut parts = set.split(',').map(|p| p.trim().parse::<f32>().ok().filter(|v| v.is_finite() && *v >= 0.0));
    let least = parts.next().flatten()?;
    let most = parts.next().flatten().unwrap_or(4.0).max(least).max(1e-3);
    let level = parts.next().flatten().filter(|v| *v > 0.0).unwrap_or(0.8);
    Some(Band { least, most, level })
}

/// `VICTORY_AMBIENT_SCRUB` (on unless `0`): the estimate and what the resolve
/// left are cleared of NaN, infinite and negative light per channel, the
/// valid channels kept (`raise`). From tshadofr/Leila aa1c8154b (patch 0024).
fn scrub() -> bool {
    crate::toggled!("VICTORY_AMBIENT_SCRUB")
}

/// Whether the stand-in is on: set, and the title's rays find nothing (or
/// the band is asked for with them, [`rt_band`]).
pub(crate) fn on() -> bool {
    set() != Set::Off && (rt_band().is_some() || !crate::pipeline::builder_runs())
}

/// The band while the builder runs ([`rt_band`]).
fn band_now() -> Option<Band> {
    rt_band().filter(|_| crate::pipeline::builder_runs())
}

/// `VICTORY_AMBIENT_TILED` (on unless `0`): the points' gather shares the
/// cells through group memory, 8x8 points a group, instead of each thread
/// reading all 2,304 from the buffer; the same sums in the same order (only
/// `rcp`/`rsqrt` rounding differs). `0` gives the 8x2 form as before.
/// From vix0e0e/VIctory-LITE 9f9de3100 (its per-list skip of a second
/// gather is not taken: the reflections' gather is from that pass's depth).
fn tiled_gather() -> bool {
    crate::toggled!("VICTORY_AMBIENT_TILED")
}

/// The most the air scatters, as a multiple of the light around
/// (`VICTORY_AMBIENT_AIR=<multiple>`; unset or 0: what the title has).
fn air() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        let set = std::env::var("VICTORY_AMBIENT_AIR").unwrap_or_default();
        set.trim().parse().ok().filter(|v: &f32| v.is_finite() && *v > 0.0).unwrap_or(0.0)
    })
}

/// `VICTORY_AMBIENT_SPECULAR=<share>[,<sky>]`: reflections whose rays found
/// nothing take `share` of the estimate along the reflected direction
/// instead of the sky's light; `sky` (0 to 1, 0 if not given) of them stays
/// the title's sky, made no brighter than the estimate.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Specular {
    share: f32,
    sky: f32,
}

/// The share when the switch is unset: all of the estimate, none of the
/// title's sky (what trustno1's launcher sets: `VICTORY_AMBIENT_SPECULAR=1`
/// in its play.rs and scripts/play-foxhound.ps1).
const SPECULAR_UNSET: Specular = Specular { share: 1.0, sky: 0.0 };

fn parse_specular(set: &str) -> Option<Specular> {
    let mut parts = set.split(',').map(|t| t.trim().parse::<f32>().ok().filter(|v| v.is_finite()));
    let share = parts.next().flatten().filter(|v| *v > 0.0)?;
    let sky = parts.next().flatten().map_or(0.0, |v| v.clamp(0.0, 1.0));
    Some(Specular { share, sky })
}

/// The stand-in for reflections as the switch (`set`; none: unset) and
/// `VICTORY_AMBIENT` (`ambient`) say it: only with the stand-in for the
/// diffuse light on, and then on unless set to `0`, `off` or no share.
fn specular_of(set: Option<&str>, ambient: Set) -> Option<Specular> {
    if ambient == Set::Off {
        return None;
    }
    match set.map(str::trim) {
        None | Some("") => Some(SPECULAR_UNSET),
        Some(set) => parse_specular(set),
    }
}

fn specular() -> Option<Specular> {
    static SET: OnceLock<Option<Specular>> = OnceLock::new();
    *SET.get_or_init(|| specular_of(std::env::var("VICTORY_AMBIENT_SPECULAR").ok().as_deref(), set()))
}

/// Which of the alpha layer's rays the stand-in for reflections follows.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Alpha {
    /// None: left with the title's sky, as water is.
    Never,
    /// Where the miss program is given no depth, the sky bounded by
    /// [`ALPHA_KEPT`] times the light around.
    Bounded,
    /// All, the estimate in the sky's place as for opaque surfaces.
    All,
}

/// How many times the light around the title's sky may be in an alpha-layer
/// reflection before it gives way to the estimate ([`Alpha::Bounded`]).
pub(crate) const ALPHA_KEPT: f32 = 2.0;

/// `VICTORY_AMBIENT_SPECULAR_ALPHA`: the alpha layer's rays too. Its pixels
/// are of transparent surfaces (glass, foam, wakes on water) and the depth
/// read is the opaque one behind them; outdoors on water that is the bottom,
/// the reflected direction is wrong and the estimate dark (trustno1
/// 9f6fb779: dark patches on the water around a boat), so that fork leaves
/// the layer with the sky's light unless this is `1`.
///
/// Left so, every pane of glass in a room shines white-blue with the sky
/// (10 to 30 against 0.01 to 0.1 around it): in the opening cutscene's diner
/// a wall mirror, a man's glasses, a bowl and the glasses on the bar hang in
/// the dark as bright spots (run lt1; half of the miss program's dispatches,
/// 230 of 462 in 10 s, were of this layer and left). Unset, the layer is
/// followed where the program is given no depth (Series S profile: the
/// estimate there is the light around, with no direction and no depth to be
/// wrong), and the sky stays where it is no more than [`ALPHA_KEPT`] times
/// that light, as outdoors: runs lt3 and lt5 against lt1, the spots gone, 0
/// errors, 22.2 to 23.9 fps in the scene at the cell's window against 20.1
/// to 24.6. `1`: the whole layer takes the estimate, with a depth too (run
/// lt2, the same picture in the diner); `0`: none of it, as before (run lt4,
/// the spots back). Not looked at outdoors or on water.
pub(crate) fn specular_alpha() -> Alpha {
    static SET: OnceLock<Alpha> = OnceLock::new();
    *SET.get_or_init(|| specular_alpha_of(std::env::var("VICTORY_AMBIENT_SPECULAR_ALPHA").ok().as_deref()))
}

/// [`specular_alpha`] as `set` says it (none: unset).
fn specular_alpha_of(set: Option<&str>) -> Alpha {
    match set.map(str::trim) {
        Some("1") => Alpha::All,
        Some("0" | "off") => Alpha::Never,
        _ => Alpha::Bounded,
    }
}

/// How many times the estimate the title's own result may keep
/// (`VICTORY_AMBIENT_MOST=<multiple>`, a positive number; 4 when unset or
/// not one). Without rays the title's probes hold the sky's light indoors
/// too: at 4 times the estimate a room looked at towards a window or the
/// sky goes very bright, and a smaller multiple holds it nearer the
/// estimate. (Hand-ported from megafork commit 77e13a97, trustno1-coder;
/// its launcher sets 2, here the 4 that was fixed stays.)
fn most() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| most_of(&std::env::var("VICTORY_AMBIENT_MOST").unwrap_or_default()))
}

/// [`most`] as `set` says it.
fn most_of(set: &str) -> f32 {
    set.trim().parse().ok().filter(|v: &f32| v.is_finite() && *v > 0.0).unwrap_or(4.0)
}

/// How the slow mean of the light around follows the frames
/// (`VICTORY_AMBIENT_SETTLE=<time constant in ms>[,<jump factor>[,<fresh
/// seconds>]]`; unset: 250,3; 0: 0.04 of the way a frame, as before, which is 25
/// frames: 0.8 s at the console's 30 frames a second, 2-4 s at 7-13). Set,
/// it is the same share of the way a second whatever the frame rate, and a
/// change by more than the jump factor (default 3; 0: none) is taken at
/// once. Fresh seconds (default 0: none): for that long after such a jump
/// the light the title's own resolve left is bounded by the estimate, not
/// four times it, rising back to four times by the end.
#[derive(Clone, Copy)]
struct Settle {
    ms: f32,
    jump: f32,
    fresh: f32,
}

fn settle() -> Option<Settle> {
    static SET: OnceLock<Option<Settle>> = OnceLock::new();
    *SET.get_or_init(|| {
        // Default on (250 ms, jump factor 3: reports/LIGHT-POPIN.md); `0`
        // gives the old 0.04 of the way a frame.
        let set = std::env::var("VICTORY_AMBIENT_SETTLE").unwrap_or_else(|_| "250,3".to_owned());
        let mut parts = set.split(',').map(|p| p.trim().parse::<f32>().ok());
        let ms = parts.next().flatten().filter(|v| v.is_finite() && *v > 0.0)?;
        let jump = parts.next().flatten().filter(|v| v.is_finite() && *v >= 0.0).unwrap_or(3.0);
        let fresh = parts.next().flatten().filter(|v| v.is_finite() && *v >= 0.0).unwrap_or(0.0);
        tracing::info!(
            ms,
            jump,
            fresh,
            "the stand-in's mean of the light around settles by the clock (VICTORY_AMBIENT_SETTLE)"
        );
        Some(Settle { ms, jump, fresh })
    })
}

/// The share of the way the slow mean goes at this frame's keeping
/// ([`Role::Radiance`]; the other passes do not read it).
fn follow(role: Role) -> f32 {
    match settle() {
        Some(settle) if role == Role::Radiance => 1.0 - (-frame_ms(role) / settle.ms).exp(),
        _ => 0.04,
    }
}

/// Milliseconds since the last keeping ([`Role::Radiance`], once a frame);
/// the first, and after a pause of over a second, as a frame of 30. Other
/// roles: the last answer.
fn frame_ms(role: Role) -> f32 {
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
    static LAST: AtomicU64 = AtomicU64::new(0);
    static DT: AtomicU32 = AtomicU32::new(0x4204_0000); // 33.0
    if role != Role::Radiance {
        return f32::from_bits(DT.load(Relaxed));
    }
    // (Asked twice in a keeping: the words and the share.)
    static ASKED: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    if ASKED.swap(now, Relaxed) == now {
        return f32::from_bits(DT.load(Relaxed));
    }
    let last = LAST.swap(now, Relaxed);
    let dt = match now.saturating_sub(last) {
        0 => 1.0,
        dt if last == 0 || dt > 1000 => 33.0,
        dt => dt as f32,
    };
    DT.store(dt.to_bits(), Relaxed);
    dt
}

/// The passes' `flags` word: the switches read at run time.
const NEAR_AIR: u32 = 1;
const LEFTOVER: u32 = 2;
const SHEEN_LEFTOVER: u32 = 4;
const DROP_VIOLET: u32 = 8;
const FULL_CELLS: u32 = 16;
/// The key's words (`key_bits`).
const KEY_INSIDE: u32 = 32;
const KEY_AIR: u32 = 64;
const KEY_GEO: u32 = 128;
const KEY_ROOM: u32 = 256;
const TYPICAL: u32 = 512;
/// (`VICTORY_AMBIENT_SKY`, with the stencil plane bound.)
const SKY: u32 = 1024;
/// (`VICTORY_AMBIENT_SKY=<share>:add`: added, as edsuuu/VIctory ba6fd93b8.)
const SKY_ADD: u32 = 2048;
/// The stencil plane is bound (it tells rooms: [`hue`]).
const STENCIL_BOUND: u32 = 4096;
/// [`hue`] acts inside rooms too (`VICTORY_AMBIENT_HUE_INDOORS=1`).
const HUE_INDOORS: u32 = 8192;
/// The band with rays ([`rt_band`]): what the title left is kept between
/// `least` and `most` times the estimate, and nothing else raises it.
const BAND: u32 = 16384;

/// How far the hue of the title's own diffuse light may be from the
/// estimate's before it is dropped (`VICTORY_AMBIENT_HUE`, 0.15 unless set;
/// 0: kept whatever its hue): the largest difference of the two hues, as
/// shares of the sum of the channels. Without the ray-tracing structure
/// builder the screen probes' temporal resolve leaves, in blocks of tiles,
/// what the probes' memory held: slowly changing false colour on diffuse
/// surfaces (teal, cyan, violet low on posts and hulls by the water), which
/// went through `max(was, found)`. Here it acts only out of doors (the
/// stencil plane's "inside a room" bit clear; nowhere without the plane), so
/// that the rooms' tuning stays as it was; `VICTORY_AMBIENT_HUE_INDOORS=1`:
/// everywhere, as upstream.
// From cxchhh/victory-gta6 38e1f91f7
fn hue() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        std::env::var("VICTORY_AMBIENT_HUE")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|v: &f32| v.is_finite() && *v >= 0.0)
            .unwrap_or(0.15)
    })
}

/// `VICTORY_AMBIENT_TYPICAL=1` (off unless set and not `0`): the title's own
/// typical light (the median of what its diffuse resolve left) bounds and
/// gates the estimate (module docs). Only in the estimate mode: the constant
/// replaces the title's light outright. // From ReTerryDavis/ReVIctory 8236863be
///
/// Off by default here: with `VICTORY_AMBIENT_TRUE_DEPTH` it left dark,
/// noisy, banded patches on ceilings, high walls and behind the dormitory's
/// panel (runs dz1/dz2 against dz3, true depth off, and dz4, this off; the
/// user's captures of 2026-11-29), and the room was darker.
fn typical_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_AMBIENT_TYPICAL")) && matches!(set(), Set::Estimate(..))
}

/// `VICTORY_AMBIENT_AIR_NEAR` (on unless `0`): near the camera the air is
/// bound by the lesser of the room's mean light and the surface seen in that
/// direction, not by the room's mean alone (which a menu's text, a lamp or
/// the outdoors of the last seconds raise: a milky veil in dark interiors).
/// (From edsuuu/VIctory 3efc9d44a, a port of trustno1-coder/VIctory-NVIDIA
/// 23e8243c3; there without a switch.)
///
/// `VICTORY_AMBIENT_LEFTOVER=0`: the raise takes only its own estimate, not
/// what the title's resolve left (unwritten tiles can give surfaces lit
/// mostly by the probes a magenta or violet cast for a few frames). On by
/// default: outdoors the resolve can hold the sky's light.
///
/// `VICTORY_AMBIENT_SHEEN_LEFTOVER=0`: the stand-in for reflections writes
/// its estimate alone, keeping none of the title's sky (the sky share of
/// `VICTORY_AMBIENT_SPECULAR` and the alpha layer's bounded sky). On by
/// default. (Both from edsuuu/VIctory 48177f6a0.)
///
/// `VICTORY_AMBIENT_DROP_VIOLET` (on unless `0`): besides the magenta kind
/// (always dropped), the bluer kind of leftover in the title's light (blue
/// over 2.5x green and over red) is dropped before the raise bounds it by
/// luminance, which weighs blue at 0.07 and lets it through: a violet glow
/// on a lit sheet of paper in the prison cell (Series S). The sky keeps
/// green above 0.4x blue, sunsets keep blue low. (From Ahyildiz/nvidiart
/// 4abf99d17 and edsuuu/VIctory 86e24c640, off there.)
fn flags() -> u32 {
    let mut flags = 0;
    if crate::toggled!("VICTORY_AMBIENT_AIR_NEAR") {
        flags |= NEAR_AIR;
    }
    if crate::toggled!("VICTORY_AMBIENT_LEFTOVER") {
        flags |= LEFTOVER;
    }
    if crate::toggled!("VICTORY_AMBIENT_SHEEN_LEFTOVER") {
        flags |= SHEEN_LEFTOVER;
    }
    if crate::toggled!("VICTORY_AMBIENT_DROP_VIOLET") {
        flags |= DROP_VIOLET;
    }
    if full_cells() {
        flags |= FULL_CELLS;
    }
    if typical_on() {
        flags |= TYPICAL;
    }
    flags
}

/// `VICTORY_AMBIENT_KEY=<mean>:<most gain>`: the stand-in is raised by the
/// ratio of `<mean>` to the slow mean of what visible surfaces send out,
/// when that is lower, by at most `<most gain>` (default 8). Unset: no
/// raising. What is raised: the constant of `constant:` (and its share of
/// the light around), the least light of `estimate:<share>:<least>` (as
/// upstream), and, in the plain estimate mode (`VICTORY_AMBIENT=<share>`,
/// our launcher's), the estimate itself (an addition here: upstream raises
/// nothing in that mode). The title's own leftover stays bounded by the
/// estimate before the gain.
///
/// Why: the title's exposure in the prison's halls is pinned at its upper
/// bound (EV -5.5, the same in the lit corridor, the cell and the common
/// room: `PS_CalculateExposure`, its average luminance 41 in the corridor
/// and 5.7 in the common room, edsuuu's capture prisao-d-alvos2), so a room
/// that gets less light than the console's traced light would give it (the
/// common room is lit there by its fluorescent tubes) stays that much darker
/// on screen. The corridor, right with the constant 0.1, has a mean of about
/// 0.19 in the kept radiance; the common room 0.075. The light itself raises
/// the mean, so the gain settles below the ratio it starts at. (From
/// edsuuu/VIctory 7656395dd.)
fn key() -> [f32; 2] {
    static SET: OnceLock<[f32; 2]> = OnceLock::new();
    *SET.get_or_init(|| key_of(&std::env::var("VICTORY_AMBIENT_KEY").unwrap_or_default()))
}

/// [`key`] as `set` says it: the key and the most gain (no key: 0 and 1).
fn key_of(set: &str) -> [f32; 2] {
    let mut parts = set.split(':').take(2).map(|v| v.trim().parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0));
    match (parts.next().flatten(), parts.next().flatten()) {
        (Some(key), most) => [key, most.unwrap_or(8.0)],
        _ => [0.0, 1.0],
    }
}

/// Words after the key's two numbers (`VICTORY_AMBIENT_KEY=0.2:8:inside:air`):
/// `inside` raises only texels the stencil plane marks inside a room (bit 3;
/// an exterior night, and what a window shows, keep their light); `air`
/// keeps the bound on what the air scatters (`VICTORY_AMBIENT_AIR`) where it
/// was without the key (the slow mean it follows includes the added light),
/// so the fog of a hall does not rise with its walls (with the key at 0.2
/// the common room read better but the fog still lay over it: edsuuu's run
/// prisao-s-amb-t8). (From edsuuu/VIctory 783b2e11d; its depth part is
/// `VICTORY_AMBIENT_TRUE_DEPTH` here.)
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
///
/// `geo` divides the key by the slow log-average of the cells' luminance
/// instead of their mean: a few bright windows and tubes pull the mean of a
/// dark hall above a plain corridor's (edsuuu's run prisao-s-amb-t10: the
/// corridor got a gain of 2.1-2.6, the dark common room almost none), as
/// they would fool an exposure meter; the log-average's ratio between the
/// two (0.099 against 0.016) is close to the title's own meter's. (From
/// edsuuu/VIctory 0e4b8ee36.)
///
/// `room` (implies `inside`): the key is measured on the cells the stencil
/// plane marks inside a room only, and the air's hold of `air` acts as much
/// as the screen is inside (the slow share of such cells). A scene with
/// nothing inside then gets nothing of the key: the opening's night street
/// (edsuuu's run intro-s-cand: gain 8 measured on the street, the fog held
/// to an eighth everywhere, the halo of its lamps gone) keeps its fog, while
/// the prison's rooms (about 98% inside) are raised as before. Without a
/// stencil plane found in the resolve, `room` gives no gain. (From
/// edsuuu/VIctory 249c9b577; its `tint` word, 44a4582f8, is not ported.)
struct KeyWords {
    inside: bool,
    air: bool,
    geo: bool,
    room: bool,
}

fn key_words(set: &str) -> KeyWords {
    let words: Vec<&str> = set.split(':').skip(2).map(str::trim).collect();
    let room = words.contains(&"room");
    KeyWords {
        inside: room || words.contains(&"inside"),
        air: words.contains(&"air"),
        geo: words.contains(&"geo"),
        room,
    }
}

/// What of a gain acts on what is not per texel (`room`): as much as the
/// screen is inside. The passes' `gain_whole` does the same.
fn whole_gain(gain: f32, share: f32) -> f32 {
    1.0 + (gain - 1.0) * share.clamp(0.0, 1.0)
}

fn key_flags() -> KeyWords {
    static SET: OnceLock<KeyWords> = OnceLock::new();
    *SET.get_or_init(|| key_words(&std::env::var("VICTORY_AMBIENT_KEY").unwrap_or_default()))
}

/// The key's gain for a measured light: the ratio of the key to it, from 1
/// up to `most` (no key: 1). The passes' `gain_of` does the same.
fn key_gain(key: f32, most: f32, measured: f32) -> f32 {
    if key <= 0.0 {
        return 1.0;
    }
    (key / measured.max(1e-4)).clamp(1.0, most.max(1.0))
}

/// Whether the key's words look at what the stencil plane marks inside a
/// room, or the sky's floor ([`sky`]) needs to: `draw.rs` then finds the
/// resolve's view of it.
pub(crate) fn key_needs_stencil() -> bool {
    (key()[0] > 0.0 && key_flags().inside) || sky_on()
}

/// The `flags` bits of the key's words, for a pass that has (`stencil`) the
/// stencil plane or not: without it `inside` cannot be told and the whole
/// screen is raised.
fn key_bits(stencil: bool) -> u32 {
    if key()[0] <= 0.0 {
        return 0;
    }
    let words = key_flags();
    let mut bits = 0;
    if words.inside && stencil {
        bits |= KEY_INSIDE;
    }
    if words.air {
        bits |= KEY_AIR;
    }
    if words.geo {
        bits |= KEY_GEO;
    }
    // (Read by every pass, the air's too, which has no stencil plane: it
    // reads what the resolve measured.)
    if words.room {
        bits |= KEY_ROOM;
    }
    bits
}

/// `VICTORY_AMBIENT_SKY=<share>` (off unless a positive number; estimate
/// mode, and only where the resolve has a stencil plane): out of doors, the
/// estimate is never under that share of the sky's light. The estimate is
/// the light the screen shows around a point, and out of doors in shade the
/// screen shows the shed's dark wall and the shaded ground, not the sky
/// overhead, which lights such places most; the title's leftover (its probes'
/// sky) is bounded by four times that estimate, so shade under roofs and
/// trees stayed nearly black and flat (run ow2: slow mean 3.7 with the sky,
/// log-average of the cells 0.8, rooms' share 0.14).
///
/// The sky's light is the slow mean of the cells seen at the far plane (kept
/// while too few are on screen; none ever seen: no floor). The floor is that
/// light, half its blue taken out (ground bounce), times the share, times
/// how open the point is (the creases'), times how much its face looks up
/// (1 facing up, 0.625 a wall, 0.25 facing down). It acts on texels the
/// stencil plane does not mark inside a room, and only while the screen is
/// mostly out of doors: the rooms' slow share (as the key's `room` measures
/// it) fades it out from 0.3 to 0.55 (the prison's rooms are 0.6 to 1.0 in
/// runs dz6/dz7, so they get nothing of it). It is a floor of the estimate,
/// not of the bound on the title's leftover: what the title left counts as
/// before.
///
/// `VICTORY_AMBIENT_SKY=<share>:add`: edsuuu's form instead (edsuuu/VIctory
/// ba6fd93b8, same name, found after ours was written): that share of the
/// sky's colour as measured, untinted, is added to the estimate outside
/// rooms (times the opening and `saturate(0.5 + 0.5 n.y)`: 1 up, 0.5 a
/// wall, 0 down), not a floor: brighter where the estimate was already
/// fair. There it rides on `VICTORY_AMBIENT_OUTSIDE` (constant indoors,
/// estimate outdoors), whose part here is the stencil and the rooms' share.
/// (ReTerryDavis/ReVIctory relies on the title's typical light instead,
/// `VICTORY_AMBIENT_TYPICAL`, off here for the dark patches it left with the
/// true depth.)
fn sky() -> f32 {
    sky_setting().0
}

/// Whether the sky's light is added (`:add`) rather than a floor.
fn sky_adds() -> bool {
    sky_setting().1
}

fn sky_setting() -> (f32, bool) {
    static SET: OnceLock<(f32, bool)> = OnceLock::new();
    *SET.get_or_init(|| sky_of(&std::env::var("VICTORY_AMBIENT_SKY").unwrap_or_default()))
}

/// [`sky`] as `set` says it: a positive number (else 0, off), at most 4 (as
/// edsuuu/VIctory ba6fd93b8), and whether `:add` follows.
fn sky_of(set: &str) -> (f32, bool) {
    let (share, word) = set.split_once(':').unwrap_or((set, ""));
    let share = share.trim().parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0).map_or(0.0, |v| v.min(4.0));
    (share, share > 0.0 && word.trim() == "add")
}

/// Whether the sky's floor ([`sky`]) can act: set, in the estimate mode.
fn sky_on() -> bool {
    sky() > 0.0 && matches!(set(), Set::Estimate(..))
}

/// How much of the sky's floor acts while the rooms are that share of the
/// screen (the passes' `outside`): all of it below 0.3, none above 0.55.
#[cfg(test)]
fn outside_share(room_share: f32) -> f32 {
    let t = ((room_share - 0.3) / 0.25).clamp(0.0, 1.0);
    1.0 - t * t * (3.0 - 2.0 * t)
}

/// Strength and radius of the creases' shade.
fn shade() -> [f32; 2] {
    static SET: OnceLock<[f32; 2]> = OnceLock::new();
    *SET.get_or_init(|| {
        let mut shade = [1.0, 0.6];
        let set = std::env::var("VICTORY_AMBIENT_SHADE").unwrap_or_default();
        for (to, v) in shade.iter_mut().zip(set.split(',')) {
            if let Ok(v) = v.trim().parse() {
                *to = v;
            }
        }
        shade
    })
}

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=23, b0), DescriptorTable(SRV(t0)), DescriptorTable(UAV(u0)), UAV(u1), UAV(u2), UAV(u3), DescriptorTable(SRV(t1)), DescriptorTable(SRV(t2))"
#define CX 64
#define CY 36
#define CELLS (CX * CY)
// A room cell counts at most this many times the room's slow log-average
// (lamps in view do not move the key's gain).
#define LAMP_CAP 4.0
// After the cells' places: the slow log-average of their luminance (x, and
// its log in y). (VICTORY_AMBIENT_KEY's `geo`.)
#define GEO (2 * CELLS + 1)
// Then, of the cells inside a room (the stencil plane's bit 3 at their
// centre; VICTORY_AMBIENT_KEY's `room`): the slow log-average of their
// luminance (x, and its log in y), the slow share of the screen they are
// (z); and their slow mean luminance (x of the next).
#define INSIDE (2 * CELLS + 2)
#define INSIDE_MEAN (2 * CELLS + 3)
// Then the sky's light: the slow mean of the cells seen at the far plane
// (rgb; a: 1 once any was seen). (VICTORY_AMBIENT_SKY)
#define SKY_AT (2 * CELLS + 4)
#define PX 160
#define PY 90
// Where in `stats` the title's own light is tallied, in how many octaves,
// and where its median is (VICTORY_AMBIENT_TYPICAL; past the light probe's
// sums, bytes 0 to 15).
#define TALLY 64
#define BINS 32
#define TITLE_AT 192
cbuffer Set : register(b0) {
    float level; float constant; float strength; float radius;
    float near; float tan_y; uint width; uint height;
    float follow; float most; float air; uint probe;
    float jump; float fresh; float dt;
    // Which of the switches read at run time are on (`flags()`).
    uint flags;
    // `constant:<level>:<share>`: the share of the light around that takes
    // the constant's place where it is more (0: none).
    float around;
    // `estimate:<share>:<least>`: the least light the estimate gives.
    float least;
    // VICTORY_AMBIENT_KEY: the key (0: none) and the most gain.
    float key; float most_gain;
    // VICTORY_AMBIENT_SKY: the share of the sky's light that is a floor out
    // of doors (with the SKY flag).
    float sky;
    // VICTORY_AMBIENT_HUE: how far the title's diffuse light's hue may be
    // from the estimate's (0: not looked at).
    float hue;
    // VICTORY_AMBIENT_RT: the band's least (with the BAND flag).
    float band_least;
};
// `flags` bits.
#define NEAR_AIR 1u
#define LEFTOVER 2u
#define SHEEN_LEFTOVER 4u
#define DROP_VIOLET 8u
#define FULL_CELLS 16u
#define KEY_INSIDE 32u
#define KEY_AIR 64u
#define KEY_GEO 128u
#define KEY_ROOM 256u
#define TYPICAL 512u
#define SKY 1024u
#define SKY_ADD 2048u
#define STENCIL_BOUND 4096u
#define HUE_INDOORS 8192u
#define BAND 16384u
Texture2D<float> depth : register(t0);
// The scene's stencil plane (the resolve's view of plane 1): bit 3 "inside
// a room" in its second channel. Bound only with KEY_INSIDE (and the rooms'
// measure, later).
Texture2D<uint2> stencil : register(t1);
// Cells: the light they send out (then, at CELLS, the slow mean), from
// CELLS + 1 on where they are.
RWStructuredBuffer<float4> cells : register(u1);
// Three a point: red, green and blue, each a mean and a direction.
RWStructuredBuffer<float4> points : register(u2);
// For the light probe (`crate::lightprobe`): sampled pixels, and the sums of
// what the title's resolve left, what was found and what was written.
RWByteAddressBuffer stats : register(u3);
static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);

float3 unpack(uint v) {
    return float3(v & 511, (v >> 9) & 511, (v >> 18) & 511) * exp2(float(v >> 27) - 24.0);
}

// Magenta (green far below red and blue) is what the probes' memory held,
// not light.
bool garbage(float3 c) {
    return c.g < 0.5 * min(c.r, c.b) && max(c.r, c.b) > 0.02;
}

// (VICTORY_AMBIENT_TYPICAL) The title's own light, as its last diffuse
// resolve left it: the median on the surfaces seen (0 indoors, where it
// leaves black; out of doors the sky's light, whichever way the camera
// looks). 0 with the switch off. (From ReTerryDavis/ReVIctory 8236863be.)
float title_light() {
    if ((flags & TYPICAL) == 0) return 0.0;
    float t = asfloat(stats.Load(TITLE_AT));
    return t > 0.0 && t < 65504.0 ? t : 0.0;
}

// The octave of a brightness among BINS (0: black, below 2^-16).
uint octave(float l) {
    return l < exp2(-16.0) ? 0 : uint(clamp(floor(log2(l)) + 17.0, 1.0, BINS - 1.0));
}

// How much the stand-in is raised so that a scene whose surfaces send out
// less than `key` on the mean (the slow mean of the kept radiance) gets
// closer to it: the ratio, from 1 up to `most_gain` (no key: 1).
// (VICTORY_AMBIENT_KEY; from edsuuu/VIctory 7656395dd.)
float gain_of(float measured) {
    return clamp(key / max(measured, 1e-4), 1.0, max(most_gain, 1.0));
}
float gain_to_key(float4 mean_now) {
    if (key <= 0.0 || mean_now.a <= 0.0) return 1.0;
    // (`room`: measured on the cells inside a room only; none yet: no gain.
    // From edsuuu/VIctory 249c9b577.)
    if ((flags & KEY_ROOM) != 0) {
        float4 in_room = cells[INSIDE];
        if (in_room.a <= 0.0) return 1.0;
        return gain_of((flags & KEY_GEO) != 0 ? in_room.x : cells[INSIDE_MEAN].x);
    }
    // (`geo`: the log-average instead of the mean. From edsuuu/VIctory
    // 0e4b8ee36.)
    float measured = dot(mean_now.rgb, LUMA);
    if ((flags & KEY_GEO) != 0) {
        float4 geo = cells[GEO];
        if (geo.a <= 0.0) return 1.0;
        measured = geo.x;
    }
    return gain_of(measured);
}
// The gain for what is not per texel (the air's hold): with `room`, as much
// of it as the screen is inside (none on a night street).
float gain_whole(float4 mean_now) {
    float g = gain_to_key(mean_now);
    if ((flags & KEY_ROOM) != 0) {
        float4 in_room = cells[INSIDE];
        g = lerp(1.0, g, in_room.a > 0.0 ? saturate(in_room.z) : 0.0);
    }
    return g;
}
// The same at a texel of the screen: with KEY_INSIDE, 1 where the stencil
// plane does not mark the texel inside a room (an exterior night keeps its
// light; what a window shows of the outside too). (From edsuuu/VIctory
// 783b2e11d.)
float gain_at(float4 mean_now, int2 p) {
    if ((flags & KEY_INSIDE) != 0 && (stencil.Load(int3(p, 0)).y & 8u) == 0u) return 1.0;
    return gain_to_key(mean_now);
}

// The point seen at a texel, in metres from the eye (x right, y up, z away).
float3 seen(int2 p, float2 size) {
    float d = depth.Load(int3(clamp(p, int2(0, 0), int2(size) - 1), 0));
    float z = min(near / max(d, 1e-7), 1000.0);
    float2 ndc = (float2(p) + 0.5) / size * 2.0 - 1.0;
    return float3(ndc.x * tan_y * size.x / size.y * z, -ndc.y * tan_y * z, z);
}

#ifdef KEEP
RWTexture2D<float3> radiance : register(u0);
[RootSignature(RS)]
[numthreads(8, 4, 1)]
void keep(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    radiance.GetDimensions(w, h);
    float3 sum = 0;
    // 5x5 samples of the cell, or (VICTORY_AMBIENT_CELLS=full) every texel
    // of it. (From edsuuu/VIctory a071066b1.)
    uint2 n = (flags & FULL_CELLS) != 0 ? max(uint2(w / CX, h / CY), uint2(1, 1)) : uint2(5, 5);
    for (uint y = 0; y < n.y; y++) for (uint x = 0; x < n.x; x++) {
        uint2 p = uint2((float2(at.xy) + (float2(x, y) + 0.5) / float2(n)) * float2(w, h) / float2(CX, CY));
        float3 c = max(radiance[p], 0.0);
        c = any(isnan(c)) || any(isinf(c)) ? 0.0 : c;
        // Lamps and glints count, but not for everything.
        sum += c / max(1.0, dot(c, LUMA) / 20.0);
    }
    cells[at.y * CX + at.x] = float4(sum / float(n.x * n.y), 1.0);
}
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void mean() {
    // One read of each cell for the mean and the log-average of the
    // luminance (edsuuu/VIctory 0e4b8ee36, 91bc9b2f5).
    float3 sum = 0;
    float logs = 0;
    for (uint i = 0; i < CELLS; i++) {
        float3 c = cells[i].rgb;
        sum += c;
        logs += log(dot(c, LUMA) + 1e-3);
    }
    float4 was = cells[CELLS];
    float3 now = sum / CELLS;
    // (`jump` > 0: a change of more than that factor either way is
    // followed at once, as a new room is.)
    float a = max(dot(now, LUMA), 1e-5), b = max(dot(was.rgb, LUMA), 1e-5);
    bool jumped = jump > 0.0 && max(a / b, b / a) > jump;
    // Its fourth part: seconds since the light around last jumped (from
    // 0.001; 0: nothing kept yet).
    float age = was.a > 0.0 && !jumped ? was.a + dt : 0.001;
    cells[CELLS] = float4(was.a > 0.0 ? lerp(was.rgb, now, jumped ? 1.0 : follow) : now, age);
    // The log-average (geometric mean) of the cells' luminance: it follows
    // the bulk of the picture, not a few windows and tubes (as the title's
    // own meter, a histogram, does), followed slowly in the log (at once
    // where the mean jumped).
    float4 geo_was = cells[GEO];
    float geo_now = logs / CELLS;
    float geo_log = geo_was.a > 0.0 ? lerp(geo_was.y, geo_now, jumped ? 1.0 : follow) : geo_now;
    cells[GEO] = float4(max(exp(geo_log) - 1e-3, 0.0), geo_log, 0.0, 1.0);
}
#endif

#ifdef PLACE
[RootSignature(RS)]
[numthreads(8, 4, 1)]
void place(uint3 at : SV_DispatchThreadID) {
    float2 size = float2(width, height);
    float3 p = seen(int2((float2(at.xy) + 0.5) * size / float2(CX, CY)), size);
    cells[CELLS + 1 + at.y * CX + at.x] = float4(p, p.z * p.z);
}
// (VICTORY_AMBIENT_KEY's `room`) The cells inside a room, by the stencil
// plane at their centre: their slow log-average and mean luminance, and the
// slow share of the screen they are. With none inside the measures keep
// what they were (the next room starts from them) and the share goes to 0.
// (From edsuuu/VIctory 249c9b577.)
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void inside_share() {
    float n = 0, logs = 0, sum = 0;
    for (uint i = 0; i < CELLS; i++) {
        int2 p = int2((float2(i % CX, i / CX) + 0.5) * float2(width, height) / float2(CX, CY));
        if ((stencil.Load(int3(p, 0)).y & 8u) == 0u) continue;
        float l = dot(cells[i].rgb, LUMA);
        n += 1;
        logs += log(l + 1e-3);
        sum += l;
    }
    float4 was = cells[INSIDE];
    float4 mean_was = cells[INSIDE_MEAN];
    float share_now = n / float(CELLS);
    // Lamps in view (a few cells far above the room's light) no longer move
    // the measure, and with it the key's gain: each cell counts at most
    // LAMP_CAP times the slow log-average kept so far (the camera turning past
    // the ceiling's tubes pumped like a nervous auto exposure, 2026-11-29).
    if (was.a > 0.0 && n > 0) {
        float top = LAMP_CAP * max(exp(was.y) - 1e-3, 1e-3);
        n = 0; logs = 0; sum = 0;
        for (uint j = 0; j < CELLS; j++) {
            int2 q = int2((float2(j % CX, j / CX) + 0.5) * float2(width, height) / float2(CX, CY));
            if ((stencil.Load(int3(q, 0)).y & 8u) == 0u) continue;
            float l = min(dot(cells[j].rgb, LUMA), top);
            n += 1;
            logs += log(l + 1e-3);
            sum += l;
        }
    }
    float share = was.a > 0.0 ? lerp(was.z, share_now, follow) : share_now;
    float geo_log = was.y;
    float mean_luma = mean_was.x;
    if (n > 0) {
        geo_log = was.a > 0.0 ? lerp(was.y, logs / n, follow) : logs / n;
        mean_luma = was.a > 0.0 ? lerp(mean_was.x, sum / n, follow) : sum / n;
    }
    // (Valid once a room has been seen: before that the key gives nothing.)
    float seen_one = was.a > 0.0 || n > 0 ? 1.0 : 0.0;
    cells[INSIDE] = float4(max(exp(geo_log) - 1e-3, 0.0), geo_log, share, seen_one);
    cells[INSIDE_MEAN] = float4(mean_luma, 0.0, 0.0, seen_one);
}
// (VICTORY_AMBIENT_SKY) The sky's light: the mean of the cells seen at the
// far plane (their places just worked out, their light the frame before),
// followed slowly; with fewer than 16 such cells (looking down, indoors) it
// keeps what it was.
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void sky_light() {
    float3 sum = 0;
    float n = 0;
    for (uint i = 0; i < CELLS; i++) {
        if (cells[CELLS + 1 + i].z <= 900.0) continue;
        sum += cells[i].rgb;
        n += 1;
    }
    float4 was = cells[SKY_AT];
    if (n < 16.0) return;
    float3 now = sum / n;
    cells[SKY_AT] = float4(was.a > 0.0 ? lerp(was.rgb, now, follow) : now, 1.0);
}
#endif

#ifdef TITLE
// (VICTORY_AMBIENT_TYPICAL) The title's own light: what its resolve left,
// tallied by octaves of brightness at four places around each of the 160x90
// points (not the sky, not the leftover magenta), in `stats` from TALLY;
// then its median at TITLE_AT, with how many places were tallied, and the
// tally cleared for the next frame. (From ReTerryDavis/ReVIctory 8236863be,
// the quantile as de114c989 has it.)
RWTexture2D<uint> light : register(u0);
[RootSignature(RS)]
[numthreads(8, 2, 1)]
void tally(uint3 at : SV_DispatchThreadID) {
    float2 size = float2(width, height);
    float2 cell = size / float2(PX, PY);
    for (uint k = 0; k < 4; k++) {
        int2 p = int2((float2(at.xy) + float2(k & 1, k >> 1) * 0.5 + 0.25) * cell);
        if (seen(p, size).z > 900.0) continue;
        float3 c = unpack(light[p]);
        if (garbage(c)) continue;
        uint ignored;
        stats.InterlockedAdd(TALLY + 4 * octave(dot(c, LUMA)), 1, ignored);
    }
}
// (VICTORY_RAW_LIGHT) The same tally of the resolve's pre-temporal radiance
// (R9G9B9E5 read as floats; root parameter 7), which holds none of what the
// raise wrote the frame before. // From ReTerryDavis/ReVIctory 81a5b56a3
Texture2D<float3> raw_light : register(t2);
[RootSignature(RS)]
[numthreads(8, 2, 1)]
void tally_raw(uint3 at : SV_DispatchThreadID) {
    if (at.x >= PX || at.y >= PY) return;
    float2 size = float2(width, height);
    float2 cell = size / float2(PX, PY);
    for (uint k = 0; k < 4; k++) {
        int2 p = int2((float2(at.xy) + float2(k & 1, k >> 1) * 0.5 + 0.25) * cell);
        if (seen(p, size).z > 900.0) continue;
        float3 c = max(raw_light.Load(int3(clamp(p, int2(0, 0), int2(size) - 1), 0)), 0.0);
        if (any(!(c <= 65504.0)) || garbage(c)) continue;
        uint ignored;
        stats.InterlockedAdd(TALLY + 4 * octave(dot(c, LUMA)), 1, ignored);
    }
}
// The brightness below which that share of what was tallied by octaves
// is, within the octave by the share below it (the lowest is black).
float quantile(uint bins[BINS], float share) {
    uint all = 0;
    for (uint i = 0; i < BINS; i++) all += bins[i];
    float middle = float(all) * share, before = 0.0;
    for (uint j = 0; j < BINS; j++) {
        float n = float(bins[j]);
        if (n > 0.0 && before + n >= middle) {
            return j == 0 ? 0.0 : exp2(float(j) - 17.0 + saturate((middle - before) / n));
        }
        before += n;
    }
    return 0.0;
}
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void typical() {
    uint bins[BINS];
    uint all = 0;
    for (uint i = 0; i < BINS; i++) {
        bins[i] = stats.Load(TALLY + 4 * i);
        all += bins[i];
    }
    // (Fewer than 64 places: the view is sky, or nothing is known.)
    float t = all >= 64 ? quantile(bins, 0.5) : 0.0;
    stats.Store2(TITLE_AT, uint2(asuint(t), all));
    for (uint k = 0; k < BINS; k++) stats.Store(TALLY + 4 * k, 0);
}
#endif

#if defined(GATHER) && defined(GATHER_TILED)
// The same sums, 8x8 points a group sharing each 64 cells through group
// memory, with rcp/rsqrt (VICTORY_AMBIENT_TILED, on unless 0). CELLS is a
// multiple of 64; 20x12 groups cover 160x96 points, the last 6 rows idle.
// From vix0e0e/VIctory-LITE 9f9de3100
groupshared float4 gs_pos[64];
groupshared float3 gs_lum[64];
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void gather(uint3 at : SV_DispatchThreadID, uint tid : SV_GroupIndex) {
    bool active = at.x < PX && at.y < PY;
    float2 size = float2(width, height);
    float3 p = active ? seen(int2((float2(at.xy) + 0.5) * size / float2(PX, PY)), size) : float3(0.0, 0.0, 1.0);
    float r2 = 0.25 + 0.0025 * p.z * p.z;
    float r2_quarter = 0.25 * r2;
    float whole = 0;
    float3 toward = 0, light = 0, red = 0, green = 0, blue = 0;
    for (uint base = 0; base < CELLS; base += 64) {
        gs_pos[tid] = cells[CELLS + 1 + base + tid];
        gs_lum[tid] = cells[base + tid].rgb;
        GroupMemoryBarrierWithGroupSync();
        if (active) {
            for (uint j = 0; j < 64; j++) {
                float4 c = gs_pos[j];
                float3 L = gs_lum[j];
                float3 d = c.xyz - p;
                float dd = dot(d, d);
                float w = c.w * rcp(dd + r2);
                float3 wdir = d * (w * rsqrt(dd + r2_quarter));
                whole += w;
                toward += wdir;
                light += w * L;
                red += L.r * wdir;
                green += L.g * wdir;
                blue += L.b * wdir;
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (!active) return;
    float inv_whole = rcp(max(whole, 1e-6));
    light *= inv_whole;
    toward *= inv_whole;
    uint at0 = (at.y * PX + at.x) * 3;
    points[at0] = float4(red * inv_whole - light.r * toward, light.r);
    points[at0 + 1] = float4(green * inv_whole - light.g * toward, light.g);
    points[at0 + 2] = float4(blue * inv_whole - light.b * toward, light.b);
}
#elif defined(GATHER)
[RootSignature(RS)]
[numthreads(8, 2, 1)]
void gather(uint3 at : SV_DispatchThreadID) {
    float2 size = float2(width, height);
    float3 p = seen(int2((float2(at.xy) + 0.5) * size / float2(PX, PY)), size);
    float r2 = 0.25 + 0.0025 * p.z * p.z;
    float whole = 0;
    float3 toward = 0, light = 0, red = 0, green = 0, blue = 0;
    for (uint i = 0; i < CELLS; i++) {
        float4 c = cells[CELLS + 1 + i];
        float3 L = cells[i].rgb;
        float3 d = c.xyz - p;
        float dd = dot(d, d);
        float w = c.w / (dd + r2);
        float3 dir = d / sqrt(dd + 0.25 * r2);
        whole += w;
        toward += w * dir;
        light += w * L;
        red += w * L.r * dir;
        green += w * L.g * dir;
        blue += w * L.b * dir;
    }
    whole = max(whole, 1e-6);
    light /= whole;
    toward /= whole;
    uint at0 = (at.y * PX + at.x) * 3;
    points[at0] = float4(red / whole - light.r * toward, light.r);
    points[at0 + 1] = float4(green / whole - light.g * toward, light.g);
    points[at0 + 2] = float4(blue / whole - light.b * toward, light.b);
}
#endif

#ifdef AIR
// float4: the volume's fourth channel is kept (a float3 store left it
// undefined where the cap acted, toward the sun: a black sun). (From
// voidopcode/vilocity 59e192326.)
RWTexture3D<float4> scattered : register(u0);
// No more than a multiple of the light around: of the room as the last
// seconds showed it, and of the surface seen in this direction (towards a
// window the air outside may be as bright as the sky is). Near the camera,
// no more than the surface seen in that direction (`NEAR_AIR`).
[RootSignature(RS)]
[numthreads(8, 8, 2)]
void clear_air(uint3 at : SV_DispatchThreadID) {
    uint w, h, d;
    scattered.GetDimensions(w, h, d);
    if (at.x >= w || at.y >= h || at.z >= d) return;
    uint2 q = min(uint2((float2(at.xy) + 0.5) / float2(w, h) * float2(PX, PY)), uint2(PX - 1, PY - 1));
    uint at0 = (q.y * PX + q.x) * 3;
    float3 seen_there = float3(points[at0].w, points[at0 + 1].w, points[at0 + 2].w);
    // (VICTORY_AMBIENT_AIR_NEAR) Near the camera no more than the surface
    // seen there either: the room's mean is raised by a menu's text, a lamp
    // or the outdoors of the last seconds, and the probes' sky light filled
    // dark interiors with a milky veil (trustno1-coder/VIctory-NVIDIA#1395).
    // Towards a bright window it goes from the room's light to the window's
    // as `far` grows. (From edsuuu/VIctory 3efc9d44a.)
    float seen_luma = max(dot(seen_there, LUMA), 0.0);
    float mean_luma = dot(cells[CELLS].rgb, LUMA);
    float near_luma = (flags & NEAR_AIR) != 0 ? min(max(mean_luma, 0.0), seen_luma) : mean_luma;
    float far = float(at.z) / float(d);
    float cap = air * lerp(near_luma, (flags & NEAR_AIR) != 0 ? seen_luma : dot(seen_there, LUMA), far);
    // (VICTORY_AMBIENT_KEY's word `air`) The light the key adds to surfaces
    // does not raise what the air may scatter: the slow mean includes the
    // added light, so it is taken back out by the gain. (From edsuuu/VIctory
    // 783b2e11d.)
    // (`room`: as much as the screen is inside.)
    if ((flags & KEY_AIR) != 0) cap /= gain_whole(cells[CELLS]);
    // (VICTORY_AMBIENT_TYPICAL) Nor less than a multiple of the title's own
    // light: out of doors the sky's, which the screen may not show (0
    // indoors). (From ReTerryDavis/ReVIctory 8236863be.)
    cap = max(cap, air * title_light());
    float4 c = scattered[at];
    // A NaN or infinity in the air is summed along every view ray through
    // it: black or white patches, a black sun (no comparison with a NaN
    // holds, so the cap below let it through). Cleared: no light, and the
    // air clear (1) where what it lets through is bad. (From voidopcode/
    // vilocity bf6894549.)
    uint4 bits = asuint(c) & 0x7f800000u;
    bool rgb_bad = any(bits.rgb == 0x7f800000u);
    bool a_bad = bits.a == 0x7f800000u;
    if (rgb_bad || a_bad) {
        scattered[at] = float4(rgb_bad ? float3(0.0, 0.0, 0.0) : c.rgb, a_bad ? 1.0 : c.a);
        return;
    }
    float has = dot(c.rgb, LUMA);
    if (has > cap) scattered[at] = float4(c.rgb * (cap / has), c.a);
}
#endif

#ifdef REFLECT
RWTexture2D<float3> reflected : register(u0);
// Each texel of the reflections' image (half the picture's size): the light
// the points around send along the reflected direction, as `raise` takes it
// along the normal; `level` is the share, `constant` the share of the
// title's sky kept, made no brighter than that. `width` and `height` are
// the depth's here. (trustno1-coder/VIctory-NVIDIA 2db59d48.)
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void reflect_light(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    reflected.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
    float2 size = float2(width, height);
    int2 p = int2((float2(at.xy) + 0.5) * size / float2(w, h));
    float3 c = seen(p, size);
    // Nothing is reflected by the sky.
    if (c.z >= 999.0) return;
    float3 l = seen(p + int2(-1, 0), size), r = seen(p + int2(1, 0), size);
    float3 u = seen(p + int2(0, -1), size), d = seen(p + int2(0, 1), size);
    float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;
    float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;
    float3 n = normalize(cross(dy, dx) + float3(0, 0, -1e-9));
    if (dot(n, c) > 0.0) n = -n;
    float3 v = normalize(c);
    float3 ray = v - 2.0 * dot(v, n) * n;
    float2 g = (float2(p) + 0.5) / size * float2(PX, PY) - 0.5;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float4 sr = 0, sg = 0, sb = 0;
    float sum = 0;
    for (int k = 0; k < 4; k++) {
        int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(PX, PY) - 1);
        float z = seen(int2((float2(q) + 0.5) * size / float2(PX, PY)), size).z;
        float2 b = float2(k & 1 ? f.x : 1 - f.x, k >> 1 ? f.y : 1 - f.y);
        float wgt = (b.x * b.y + 1e-3) / (0.02 + abs(z - c.z) / c.z);
        uint at0 = (q.y * PX + q.x) * 3;
        sr += wgt * points[at0];
        sg += wgt * points[at0 + 1];
        sb += wgt * points[at0 + 2];
        sum += wgt;
    }
    float3 all = float3(sr.w, sg.w, sb.w) / sum;
    // Radiance from the first moments: three times the direction's share
    // for an even spread of directions, a little less for a smooth image.
    float3 found = all + 2.0 * float3(dot(sr.xyz, ray), dot(sg.xyz, ray), dot(sb.xyz, ray)) / sum;
    found = clamp(found, 0.1 * all, 3.0 * all);
    found = lerp(found, cells[CELLS].rgb, 0.2) * level;
    found = any(isnan(found)) || any(isinf(found)) ? 0.0 : max(found, 0.0);
    // (VICTORY_AMBIENT_SHEEN_LEFTOVER=0) The estimate alone. (From
    // edsuuu/VIctory 48177f6a0.)
    if ((flags & SHEEN_LEFTOVER) == 0) {
        reflected[at.xy] = found;
        return;
    }
    float3 was = reflected[at.xy];
    was = any(isnan(was)) || any(isinf(was)) ? 0.0 : max(was, 0.0);
    float has = dot(was, LUMA);
    // (VICTORY_AMBIENT_TYPICAL: the sky kept up to the title's own typical
    // light too, if more. From ReTerryDavis/ReVIctory 8236863be.)
    was *= min(1.0, max(dot(found, LUMA), title_light()) / max(has, 1e-6));
    reflected[at.xy] = lerp(found, was, constant);
}
// The same where the miss program is given no depth (its place holds a
// 1x1 texture: Series S profile, run m1): no direction to take the light
// along, so each texel takes the light around it, from the points the
// diffuse stand-in last worked out, by its place in the picture.
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void reflect_flat(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    reflected.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
    float2 g = (float2(at.xy) + 0.5) / float2(w, h) * float2(PX, PY) - 0.5;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float3 all = 0;
    for (int k = 0; k < 4; k++) {
        int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(PX, PY) - 1);
        float2 b = float2(k & 1 ? f.x : 1 - f.x, k >> 1 ? f.y : 1 - f.y);
        uint at0 = (q.y * PX + q.x) * 3;
        all += b.x * b.y * float3(points[at0].w, points[at0 + 1].w, points[at0 + 2].w);
    }
    float3 found = lerp(all, cells[CELLS].rgb, 0.2) * level;
    found = any(isnan(found)) || any(isinf(found)) ? 0.0 : max(found, 0.0);
    // (VICTORY_AMBIENT_SHEEN_LEFTOVER=0) The estimate alone. (From
    // edsuuu/VIctory 48177f6a0.)
    if ((flags & SHEEN_LEFTOVER) == 0) {
        reflected[at.xy] = found;
        return;
    }
    float3 was = reflected[at.xy];
    was = any(isnan(was)) || any(isinf(was)) ? 0.0 : max(was, 0.0);
    float has = dot(was, LUMA);
    if (most > 0.0) {
        // The alpha layer (`most` is the bound here): the title's sky as it
        // is while no more than `most` times the light around, as outdoors;
        // the further above, the less of it and the more of the estimate (a
        // room's glass: all estimate).
        float k = min(1.0, most * max(dot(found, LUMA), title_light()) / max(has, 1e-6));
        reflected[at.xy] = lerp(found, was * k, k);
        return;
    }
    was *= min(1.0, max(dot(found, LUMA), title_light()) / max(has, 1e-6));
    reflected[at.xy] = lerp(found, was, constant);
}
#endif

#ifdef RAISE
RWTexture2D<uint> light : register(u0);
uint pack(float3 c) {
    c = clamp(c, 0.0, 65408.0);
    float top = max(c.r, max(c.g, c.b));
    int e = clamp(int(floor(log2(max(top, 1e-9)))) + 16, 0, 31);
    float scale = exp2(float(24 - e));
    if (top * scale >= 511.5) { e = min(e + 1, 31); scale = exp2(float(24 - e)); }
    uint3 m = min(uint3(c * scale + 0.5), 511u);
    return m.r | (m.g << 9) | (m.b << 18) | (uint(e) << 27);
}
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void raise(uint3 at : SV_DispatchThreadID) {
    float2 size = float2(width, height);
    if (at.x >= width || at.y >= height) return;
    int2 p = int2(at.xy);
    float3 c = seen(p, size);
    float3 l = seen(p + int2(-1, 0), size), r = seen(p + int2(1, 0), size);
    float3 u = seen(p + int2(0, -1), size), d = seen(p + int2(0, 1), size);
    float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;
    float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;
    float3 n = normalize(cross(dy, dx) + float3(0, 0, -1e-9));
    if (dot(n, c) > 0.0) n = -n;
    // How open it is (as in beloooo's cd9f78ce).
    float open = 1.0;
    float px = min(radius * size.y / (2.0 * tan_y * c.z), 128.0);
    float noise = frac(52.9829189 * frac(dot(float2(p), float2(0.06711056, 0.00583715))));
    if (strength > 0.0 && px >= 1.5 && c.z < 400.0) {
        float sum = 0.0;
        const int N = 12;
        for (int i = 0; i < N; i++) {
            float a = i * 2.399963 + noise * 6.2831853;
            float2 o = float2(cos(a), sin(a)) * (sqrt((i + 0.5) / N) * px);
            float3 v = seen(p + int2(round(o)), size) - c;
            float vv = dot(v, v);
            float over = dot(v, n) - 0.004 * c.z - 0.005;
            sum += max(over, 0.0) / sqrt(vv + 1e-6) * saturate(1.0 - vv / (radius * radius));
        }
        open = saturate(1.0 - strength * 2.0 * sum / N);
    }
    float3 found;
    if (constant > 0.0) {
        found = float3(1.0, 0.98, 0.94) * constant;
        // A share of the light around, where that is more than the constant.
        // (From edsuuu/VIctory 031d6e7f2.)
        float4 mean_now = cells[CELLS];
        float3 part = around * mean_now.rgb;
        if (around > 0.0 && mean_now.a > 0.0 && dot(part, LUMA) > dot(found, LUMA)) found = part;
        found *= open * gain_at(mean_now, p);
        light[p] = pack(found);
        return;
    }
    // Between the four points around, those at its own depth first; which
    // four is dithered a little.
    float2 g = (float2(p) + 0.5) / size * float2(PX, PY) - 0.5 + (noise - 0.5) * 0.5;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float4 sr = 0, sg = 0, sb = 0;
    float sum = 0;
    for (int k = 0; k < 4; k++) {
        int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(PX, PY) - 1);
        float z = seen(int2((float2(q) + 0.5) * size / float2(PX, PY)), size).z;
        float2 b = float2(k & 1 ? f.x : 1 - f.x, k >> 1 ? f.y : 1 - f.y);
        float w = (b.x * b.y + 1e-3) / (0.02 + abs(z - c.z) / c.z);
        uint at0 = (q.y * PX + q.x) * 3;
        sr += w * points[at0];
        sg += w * points[at0 + 1];
        sb += w * points[at0 + 2];
        sum += w;
    }
    float3 all = float3(sr.w, sg.w, sb.w) / sum;
    found = all + 1.2 * float3(dot(sr.xyz, n), dot(sg.xyz, n), dot(sb.xyz, n)) / sum;
    found = clamp(found, 0.2 * all, 2.5 * all);
    found = lerp(found, cells[CELLS].rgb, 0.2) * level * open;
#ifdef SCRUB_CHANNELS
    // (VICTORY_AMBIENT_SCRUB) A NaN, infinite or negative channel is 0, the
    // others kept (tshadofr/Leila aa1c8154b).
    found = (isnan(found) || isinf(found)) ? 0.0 : max(found, 0.0);
#endif
    // Never under the least light asked for (estimate:<share>:<least>).
    // (From edsuuu/VIctory a071066b1.)
    // (VICTORY_AMBIENT_KEY: the floor raised in darker scenes; without a
    // floor, the estimate itself, below.)
    float gain = gain_at(cells[CELLS], p);
    float3 floor_light = float3(1.0, 0.98, 0.94) * least * open * gain;
    if (dot(found, LUMA) < dot(floor_light, LUMA)) found = floor_light;
    // (The bound on what the title left is the estimate before the sky's
    // floor.)
    float before_sky = dot(found, LUMA);
    // (VICTORY_AMBIENT_SKY) Out of doors, never under a share of the sky's
    // light: the screen does not show the sky overhead, which lights the
    // shade most. Not inside a room, nor while the screen is mostly rooms;
    // as much as the face looks up and as open as the creases leave it.
    // (Nested: `&&` evaluates both sides here, and the stencil plane is
    // bound only with the flag.)
    bool outdoor_texel = false;
    if ((flags & SKY) != 0 && sky > 0.0) outdoor_texel = (stencil.Load(int3(p, 0)).y & 8u) == 0u;
    if (outdoor_texel) {
        float4 s = cells[SKY_AT];
        float4 in_room = cells[INSIDE];
        float outside = 1.0 - smoothstep(0.3, 0.55, in_room.a > 0.0 ? in_room.z : 0.0);
        if (s.a > 0.0 && outside > 0.0) {
            float3 sky_rgb = max(s.rgb, 0.0);
            float3 tint = lerp(sky_rgb, dot(sky_rgb, LUMA) * float3(1.0, 0.98, 0.94), 0.5);
            float up = 0.25 + 0.75 * saturate(0.5 + 0.5 * n.y);
            // (`:add`: edsuuu's form, added and untinted. // From
            // edsuuu/VIctory ba6fd93b8)
            if ((flags & SKY_ADD) != 0) found += sky * sky_rgb * open * saturate(0.5 + 0.5 * n.y) * outside;
            else found = max(found, tint * (sky * up * open * outside));
        }
    }
    // (VICTORY_AMBIENT_LEFTOVER=0) What the resolve left is not read: the
    // estimate alone. (From edsuuu/VIctory 48177f6a0.)
    float3 was = (flags & LEFTOVER) != 0 ? unpack(light[p]) : float3(0.0, 0.0, 0.0);
#ifdef SCRUB_CHANNELS
    // (VICTORY_AMBIENT_SCRUB, as above: what the resolve left.)
    was = (isnan(was) || isinf(was)) ? 0.0 : max(was, 0.0);
#endif
    if (garbage(was)) was = 0.0;
    // (VICTORY_AMBIENT_DROP_VIOLET) And the bluer kind the line above leaves
    // as a faint violet. (From nvidiart 4abf99d17, edsuuu 86e24c640.)
    if ((flags & DROP_VIOLET) != 0 && was.b > 2.5 * was.g && was.b > was.r && was.b > 0.02) was = 0.0;
    // (VICTORY_AMBIENT_HUE) Any other hue of it (teal, cyan, green, in
    // blocks, slowly changing): the title's value is kept only with the hue
    // of the estimate, the light this frame shows. Out of doors only (the
    // stencil plane's room bit clear), unless HUE_INDOORS. (From
    // cxchhh/victory-gta6 38e1f91f7.)
    bool hue_here = false;
    if (hue > 0.0) {
        if ((flags & HUE_INDOORS) != 0) hue_here = true;
        else if ((flags & STENCIL_BOUND) != 0) hue_here = (stencil.Load(int3(p, 0)).y & 8u) == 0u;
    }
    if (hue_here) {
        float ws = was.r + was.g + was.b;
        float fs = found.r + found.g + found.b;
        if (ws > 0.02 && fs > 1e-4) {
            float3 d = abs(was / ws - found / fs);
            if (max(d.r, max(d.g, d.b)) > hue) was = 0.0;
        }
    }
    float left = dot(was, LUMA);
    // What the program left counts as far as it can be true: the sky's light
    // outdoors, not the blocks of other memory.
    // For `fresh` seconds after the light around jumped (a new room) the
    // title's leftover counts for no more than the estimate, then up to
    // `most` times it again: its history holds the place before.
    float ramp = fresh > 0.0 ? saturate(cells[CELLS].a / fresh) : 1.0;
    float bound = fresh > 0.0 ? lerp(1.0, most, ramp) : most;
    float estimate = max(before_sky, 1e-6);
    // (VICTORY_AMBIENT_TYPICAL) The title's own typical light, counted for
    // as much as it can be true (not at first after a jump: its history
    // holds the place before). What it left counts up to `most` times the
    // estimate or that light, whichever is more: out of doors its light is
    // the sky's whichever way the camera looks, while the estimate is only
    // what the screen shows (dark asphalt when looking down). 0 indoors or
    // with the switch off: as before. (From ReTerryDavis/ReVIctory
    // 8236863be.)
    float typical = title_light() * ramp;
    float top = max(estimate * bound, typical * most);
    float has = dot(was, LUMA);
    was *= min(1.0, top / max(has, 1e-6));
    // Raised only where the title's light is missing: by the share of the
    // estimate its typical light does not give (all of it indoors), and at
    // pixels far below its typical light (blocks it left black).
    float lack = saturate(1.0 - typical / estimate);
    float hole = typical > 0.0 ? 1.0 - smoothstep(0.05, 0.25, has / typical) : 1.0;
    // (VICTORY_AMBIENT_KEY in the plain estimate mode: the estimate raised by
    // the key's gain; what the title left stays bounded by the estimate
    // before it.)
    float3 written = max(was, (least > 0.0 ? found : found * gain) * max(lack, hole));
    // (VICTORY_AMBIENT_RT, with rays) Kept between the band's least and
    // most times the estimate, and nothing else raises it. (From
    // avatarmanz/VIctory 77137b983.)
    if ((flags & BAND) != 0) written = max(was, found * band_least);
    light[p] = pack(written);
    if (probe != 0 && (at.x & 15) == 0 && (at.y & 15) == 0) {
        uint ignored;
        stats.InterlockedAdd(0, 1, ignored);
        stats.InterlockedAdd(4, uint(min(left, 1000.0) * 256.0), ignored);
        stats.InterlockedAdd(8, uint(min(dot(found, LUMA), 1000.0) * 256.0), ignored);
        stats.InterlockedAdd(12, uint(min(dot(written, LUMA), 1000.0) * 256.0), ignored);
    }
}
#endif
"#;

/// Bytes of the cells' buffer and of the points'.
const CELLS: u64 = 64 * 36;
const CELL_BYTES: u64 = (2 * CELLS + 5) * 16;
const POINT_BYTES: u64 = 160 * 90 * 48;
/// The passes' root constants, in words (the `Set` buffer).
const WORDS: usize = 23;
/// Where the slow mean is among the cells (float4s).
pub(crate) const CELLS_AT: u32 = CELLS as u32;

struct Pass {
    root: ID3D12RootSignature,
    keep: ID3D12PipelineState,
    mean: ID3D12PipelineState,
    place: ID3D12PipelineState,
    gather: ID3D12PipelineState,
    /// Groups down the points of a `gather` dispatch: 45 of 8x2, or 12 of
    /// 8x8 tiled ([`tiled_gather`]).
    gather_rows: u32,
    tally: ID3D12PipelineState,
    /// (VICTORY_RAW_LIGHT) // From ReTerryDavis/ReVIctory 81a5b56a3
    tally_raw: ID3D12PipelineState,
    typical: ID3D12PipelineState,
    raise: ID3D12PipelineState,
    air: ID3D12PipelineState,
    reflect: ID3D12PipelineState,
    reflect_flat: ID3D12PipelineState,
    inside: ID3D12PipelineState,
    /// (VICTORY_AMBIENT_SKY)
    sky: ID3D12PipelineState,
    cells: ID3D12Resource,
    points: ID3D12Resource,
    stats: ID3D12Resource,
    /// Where the slow mean is copied for the key's log line
    /// ([`report_mean`]).
    readback: ID3D12Resource,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

fn make(device: &ID3D12Device, buffer: impl Fn(u64) -> Option<ID3D12Resource>) -> windows::core::Result<Pass> {
    let mut root: Option<ID3D12RootSignature> = None;
    let mut pipeline = |part: &str, entry| -> windows::core::Result<ID3D12PipelineState> {
        // (VICTORY_AMBIENT_SCRUB: tshadofr/Leila aa1c8154b.)
        let scrub = if scrub() { "#define SCRUB_CHANNELS\n" } else { "" };
        let code = crate::host::compile(&format!("#define {part}\n{scrub}{SOURCE}"), entry, s!("cs_5_1"))?;
        // SAFETY: the root signature is inside the shader; plain creations.
        unsafe {
            if root.is_none() {
                root = Some(device.CreateRootSignature(0, &code)?);
            }
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            };
            device.CreateComputePipelineState(&desc)
        }
    };
    let keep = pipeline("KEEP", s!("keep"))?;
    let mean = pipeline("KEEP", s!("mean"))?;
    let place = pipeline("PLACE", s!("place"))?;
    let tiled = tiled_gather();
    let gather = pipeline(if tiled { "GATHER\n#define GATHER_TILED" } else { "GATHER" }, s!("gather"))?;
    let tally = pipeline("TITLE", s!("tally"))?;
    let tally_raw = pipeline("TITLE", s!("tally_raw"))?;
    let typical = pipeline("TITLE", s!("typical"))?;
    let raise = pipeline("RAISE", s!("raise"))?;
    let air = pipeline("AIR", s!("clear_air"))?;
    let reflect = pipeline("REFLECT", s!("reflect_light"))?;
    let reflect_flat = pipeline("REFLECT", s!("reflect_flat"))?;
    let inside = pipeline("PLACE", s!("inside_share"))?;
    let sky = pipeline("PLACE", s!("sky_light"))?;
    let made = |bytes| buffer(bytes).ok_or_else(windows::core::Error::empty);
    let readback = {
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 256,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a small read-back buffer.
        unsafe {
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut readback,
            )?;
        }
        readback.ok_or_else(windows::core::Error::empty)?
    };
    Ok(Pass {
        readback,
        root: root.ok_or_else(windows::core::Error::empty)?,
        keep,
        mean,
        place,
        gather,
        gather_rows: if tiled { 12 } else { 45 },
        tally,
        tally_raw,
        typical,
        raise,
        air,
        reflect,
        reflect_flat,
        inside,
        sky,
        cells: made(CELL_BYTES)?,
        points: made(POINT_BYTES)?,
        stats: made(256)?,
    })
}

fn pass() -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let host = host()?;
        make(&host.device, |bytes| host.uav_buffer(bytes))
            .inspect_err(|e| tracing::warn!(error = %e, "no stand-in for the indirect light"))
            .ok()
    })
    .as_ref()
}

/// The probe's sums and the cells (with the slow mean), once the passes are
/// made and the stand-in is on.
pub(crate) fn probe_buffers() -> Option<(ID3D12Resource, ID3D12Resource)> {
    if !on() {
        return None;
    }
    pass().map(|p| (p.stats.clone(), p.cells.clone()))
}

fn uav_barrier(list: &ID3D12GraphicsCommandList) {
    let barrier = D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() };
    // SAFETY: an open list; the barrier names no resource.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

/// Whether the light of a frame has been kept: the estimate has something
/// to begin with.
static KEPT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the estimate's points have been worked out (by [`Role::Resolve`]
/// or [`Role::Miss`]): the reflections' pass without a depth reads them.
static GATHERED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// What the passes read and write, as views in the heap the list has set.
pub(crate) struct Views {
    /// The image the title's program just wrote.
    pub(crate) image: D3D12_GPU_DESCRIPTOR_HANDLE,
    /// The scene's depth, for [`Role::Resolve`] and [`Role::Miss`]: the
    /// only roles whose programs read it (none for [`Role::Miss`] where
    /// the title gives its program none). The others bind nothing there; the written image's
    /// view, bound in its place before, is not one a shader may read through
    /// (the debug layer's message 646). (Hand-ported from megafork commit
    /// c05b44b3, Jeremy Goldberg.)
    pub(crate) depth: Option<D3D12_GPU_DESCRIPTOR_HANDLE>,
    /// The scene's stencil plane, for [`Role::Resolve`] when the key's
    /// words need it and the program has one (`draw.rs` `ambient_stencil`).
    pub(crate) stencil: Option<D3D12_GPU_DESCRIPTOR_HANDLE>,
    /// The resolve's pre-temporal radiance ([`RAW_LIGHT`]), for
    /// [`Role::Resolve`] with [`raw_light`] on and such a view found.
    /// // From ReTerryDavis/ReVIctory 81a5b56a3
    pub(crate) raw_light: Option<D3D12_GPU_DESCRIPTOR_HANDLE>,
    /// The size of the image, and how many slices it has.
    pub(crate) size: [u32; 2],
    pub(crate) slices: u32,
    /// The size of the depth (the image's but for [`Role::Miss`]).
    pub(crate) depth_size: [u32; 2],
    /// For [`Role::Miss`] without a depth: how many times the light around
    /// the title's sky may stay ([`ALPHA_KEPT`] for the alpha layer); 0: the
    /// estimate in its place.
    pub(crate) sky_kept: f32,
}

/// For the line every ten seconds: what the stand-in for reflections did.
struct Said {
    /// Dispatches of the miss program it followed, frames they were in,
    /// and those it left as they were: of water (or the alpha layer), and
    /// before a frame's light was kept (or no tables).
    ran: AtomicU64,
    /// Of those, the ones without a depth (the light around, no direction).
    flat: AtomicU64,
    frames: AtomicU64,
    water: AtomicU64,
    not_ready: AtomicU64,
    last_frame: AtomicU64,
    /// Bit 0 opaque surfaces, 1 alpha, 2 water, 3 others.
    layers: AtomicU64,
}

static SAID_MISS: Said = Said {
    ran: AtomicU64::new(0),
    flat: AtomicU64::new(0),
    frames: AtomicU64::new(0),
    water: AtomicU64::new(0),
    not_ready: AtomicU64::new(0),
    last_frame: AtomicU64::new(u64::MAX),
    layers: AtomicU64::new(0),
};

/// What came of a dispatch of the miss program, counted for the line.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum MissNote {
    /// The layer, and whether without a depth.
    Ran(u32, bool),
    Water,
    NotReady,
}

/// Counts what came of a dispatch of the miss program; every ten seconds an
/// info line says it, so a run shows that the stand-in ran and where.
pub(crate) fn note_miss(note: MissNote) {
    use AtomicOrdering::Relaxed;
    let Some(Specular { share, sky }) = specular() else {
        return;
    };
    let s = &SAID_MISS;
    match note {
        MissNote::Ran(layer, flat) => {
            s.ran.fetch_add(1, Relaxed);
            s.flat.fetch_add(u64::from(flat), Relaxed);
            s.layers.fetch_or(1 << layer.min(3), Relaxed);
            let frame = crate::frame::current();
            if s.last_frame.swap(frame, Relaxed) != frame {
                s.frames.fetch_add(1, Relaxed);
            }
        }
        MissNote::Water => {
            s.water.fetch_add(1, Relaxed);
        }
        MissNote::NotReady => {
            s.not_ready.fetch_add(1, Relaxed);
        }
    }
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    let Some(since) = *last else {
        *last = Some(now);
        return;
    };
    if now.duration_since(since).as_secs_f32() < 10.0 {
        return;
    }
    *last = Some(now);
    let layers = s.layers.swap(0, Relaxed);
    let named: Vec<&str> = [(1, "opaque"), (2, "alpha"), (4, "water"), (8, "other")]
        .iter()
        .filter(|(bit, _)| layers & bit != 0)
        .map(|(_, name)| *name)
        .collect();
    tracing::info!(
        "a stand-in for reflections (VICTORY_AMBIENT_SPECULAR={share},{sky}) in the last {:.0} s: \
         {} frames, {} dispatches of CS_RayMiss followed (surfaces: {}), each by an estimate along \
         the reflected direction put in right after it (before CS_ResolveScreenSpace), {} of them without a depth \
         (the light around, no direction); {} of water or the alpha layer \
         and {} before a frame's light was kept or without its image left as the title had them",
        now.duration_since(since).as_secs_f32(),
        s.frames.swap(0, Relaxed),
        s.ran.swap(0, Relaxed),
        if named.is_empty() { "none".to_owned() } else { named.join(", ") },
        s.flat.swap(0, Relaxed),
        s.water.swap(0, Relaxed),
        s.not_ready.swap(0, Relaxed),
    );
}

/// After the title's program of that role, in `list` with the program's view
/// heap set. Replaces the list's compute root signature and pipeline; false
/// if it recorded nothing.
pub(crate) fn after(list: &HostList, role: Role, views: &Views) -> bool {
    use std::sync::atomic::Ordering;
    // With rays (only with the band, [`rt_band`]): the resolve and the kept
    // radiance alone; the title's reflections and air are its own.
    if !matches!(role, Role::Resolve { .. } | Role::Radiance) && crate::pipeline::builder_runs() {
        return false;
    }
    let Some(pass) = pass() else {
        return false;
    };
    list.prof_own(crate::host::gpuprof::Own::Ambient);
    // The share of the estimate, and the constant (for reflections: the
    // share of the title's sky kept).
    // (`around`: the constant's share of the light around; `least`: the
    // estimate's least light.)
    let (level, constant, around, least) = match (role, set(), specular()) {
        (Role::Miss, _, Some(s)) => (s.share, s.sky, 0.0f32, 0.0f32),
        (Role::Miss, _, None) => return false,
        (_, Set::Off, _) => return false,
        (_, Set::Estimate(level, least), _) => (level, 0.0f32, 0.0, least),
        (_, Set::Constant(level, around), _) => (0.0, level, around, 0.0),
    };
    // (Reflections take the estimate with the constant set too: the light
    // is kept for either.)
    let estimate = role == Role::Miss || constant == 0.0;
    if role != Role::Radiance && estimate && !KEPT.load(Ordering::Relaxed) {
        if role == Role::Miss {
            note_miss(MissNote::NotReady);
        }
        return false;
    }
    // The air's bound works with the constant too: the light around (the
    // cells) is kept in both forms, and the points seen are gathered for it
    // below (and it needs a frame's light kept). Without the bound the air
    // held the sky's light indoors: orange clouds in the prison's cells and a
    // brown veil in its halls. // From edsuuu/VIctory 557d2f038
    if role == Role::Air && (air() == 0.0 || !KEPT.load(Ordering::Relaxed) || (constant > 0.0 && !GATHERED.load(Ordering::Relaxed))) {
        return false;
    }
    if role == Role::Miss {
        // Without a depth: the points the diffuse stand-in made.
        if views.depth.is_none() && !GATHERED.load(Ordering::Relaxed) {
            note_miss(MissNote::NotReady);
            return false;
        }
        static RAN: [std::sync::Once; 2] = [std::sync::Once::new(), std::sync::Once::new()];
        RAN[usize::from(views.depth.is_none())].call_once(|| {
            tracing::info!(
                size = ?views.size,
                depth = ?views.depth.map(|_| views.depth_size),
                share = level,
                sky = constant,
                "reflections stand-in: the first pass after CS_RayMiss (VICTORY_AMBIENT_SPECULAR)"
            );
        });
    }
    static SAID: Mutex<u32> = Mutex::new(0);
    {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if *said < 5 {
            *said += 1;
            tracing::info!(?role, size = ?views.size, level, constant, "a stand-in for the indirect light");
        }
    }
    list.keep(&pass.cells);
    list.keep(&pass.points);
    list.keep(&pass.stats);
    let [strength, radius] = shade();
    let floats = [level, constant, strength, radius, 0.1, 0.45];
    let mut words = [0u32; WORDS];
    for (to, v) in words.iter_mut().zip(floats) {
        *to = v.to_bits();
    }
    words[6] = views.depth_size[0];
    words[7] = views.depth_size[1];
    words[8] = follow(role).to_bits();
    let band = band_now();
    words[9] = match (role, band) {
        (Role::Miss, _) => views.sky_kept.max(0.0).to_bits(),
        (_, Some(b)) => b.most.to_bits(),
        _ => most().to_bits(),
    };
    words[10] = air().to_bits();
    words[11] = u32::from(crate::lightprobe::on());
    words[12] = settle().map_or(0.0, |s| s.jump).to_bits();
    words[13] = settle().map_or(0.0, |s| s.fresh).to_bits();
    words[14] = (frame_ms(role) / 1000.0).to_bits();
    words[15] = flags() | key_bits(views.stencil.is_some());
    words[16] = around.to_bits();
    words[17] = least.to_bits();
    let [key, most_gain] = key();
    words[18] = key.to_bits();
    words[19] = most_gain.to_bits();
    // (VICTORY_AMBIENT_SKY: only with the stencil plane, to tell rooms.)
    let sky_floor = sky_on() && views.stencil.is_some();
    if sky_floor {
        words[15] |= SKY;
        if sky_adds() {
            words[15] |= SKY_ADD;
        }
    }
    words[20] = sky().to_bits();
    words[21] = hue().to_bits();
    if let Some(b) = band {
        words[15] |= BAND;
        words[22] = b.least.to_bits();
    }
    if views.stencil.is_some() {
        words[15] |= STENCIL_BOUND;
    }
    static HUE_IN: OnceLock<bool> = OnceLock::new();
    if *HUE_IN.get_or_init(|| crate::switch::on("VICTORY_AMBIENT_HUE_INDOORS")) {
        words[15] |= HUE_INDOORS;
    }
    let l = &list.list;
    // SAFETY: an open list with the heap of the views set; the title's
    // program has just used both views, so their textures are in the states
    // these views need; buffers the list keeps.
    unsafe {
        uav_barrier(l);
        l.SetComputeRootSignature(&pass.root);
        l.SetComputeRoot32BitConstants(0, words.len() as u32, words.as_ptr().cast(), 0);
        if let Some(depth) = views.depth {
            l.SetComputeRootDescriptorTable(1, depth);
        }
        if let Some(stencil) = views.stencil {
            l.SetComputeRootDescriptorTable(6, stencil);
        }
        if let Some(raw) = views.raw_light {
            l.SetComputeRootDescriptorTable(7, raw);
        }
        l.SetComputeRootDescriptorTable(2, views.image);
        l.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(5, pass.stats.GetGPUVirtualAddress());
        let run = |pso: &ID3D12PipelineState, x, y, z| {
            l.SetPipelineState(pso);
            l.Dispatch(x, y, z);
            uav_barrier(l);
        };
        match role {
            Role::Radiance => {
                run(&pass.keep, 8, 9, 1);
                run(&pass.mean, 1, 1, 1);
                KEPT.store(true, Ordering::Relaxed);
                if key > 0.0 || sky_on() {
                    report_mean(list, pass);
                }
            }
            Role::Air => run(&pass.air, views.size[0].div_ceil(8), views.size[1].div_ceil(8), views.slices.div_ceil(2)),
            Role::Resolve { .. } => {
                // (With the constant, only for the air's bound. // From
                // edsuuu/VIctory 557d2f038)
                if constant == 0.0 || air() > 0.0 {
                    run(&pass.place, 8, 9, 1);
                    run(&pass.gather, 20, pass.gather_rows, 1);
                    GATHERED.store(true, Ordering::Relaxed);
                }
                // (VICTORY_AMBIENT_TYPICAL: the title's own light, before the
                // raise writes over it.)
                if constant == 0.0 && typical_on() {
                    // (VICTORY_RAW_LIGHT: of the pre-temporal radiance.)
                    // From ReTerryDavis/ReVIctory 81a5b56a3
                    run(if views.raw_light.is_some() { &pass.tally_raw } else { &pass.tally }, 20, 45, 1);
                    run(&pass.typical, 1, 1, 1);
                }
                // (VICTORY_AMBIENT_KEY's `room`: the rooms on screen measured;
                // VICTORY_AMBIENT_SKY reads their share too.)
                if ((key > 0.0 && key_flags().room) || sky_floor) && views.stencil.is_some() {
                    run(&pass.inside, 1, 1, 1);
                }
                // (VICTORY_AMBIENT_SKY: the sky's light, from the places
                // just worked out.)
                if sky_floor && constant == 0.0 {
                    run(&pass.sky, 1, 1, 1);
                }
                run(&pass.raise, views.size[0].div_ceil(8), views.size[1].div_ceil(8), 1);
            }
            Role::Miss if views.depth.is_some() => {
                // The points afresh, from this frame's depth: the diffuse
                // stand-in makes them later in the frame.
                run(&pass.place, 8, 9, 1);
                run(&pass.gather, 20, pass.gather_rows, 1);
                GATHERED.store(true, Ordering::Relaxed);
                run(&pass.reflect, views.size[0].div_ceil(8), views.size[1].div_ceil(8), 1);
            }
            Role::Miss => run(&pass.reflect_flat, views.size[0].div_ceil(8), views.size[1].div_ceil(8), 1),
        }
    }
    true
}

/// Every 5 s with the key set: a log line with the slow mean of the light
/// around (as the last copy left it, 5 s old) and the gain the key gives for
/// it, then a new copy of the mean (recorded in `list`, after the pass that
/// made it). (From edsuuu/VIctory 783b2e11d.)
fn report_mean(list: &HostList, pass: &Pass) {
    use std::sync::atomic::Ordering::Relaxed;
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    static COPIED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if last.is_some_and(|t| t.elapsed().as_secs_f32() < 5.0) {
            return;
        }
        *last = Some(std::time::Instant::now());
    }
    if COPIED.load(Relaxed) {
        let mut data = std::ptr::null_mut();
        // SAFETY: the copy was recorded 5 s ago and has run; the 256 bytes
        // of the buffer mapped, 20 floats read.
        unsafe {
            if pass.readback.Map(0, None, Some(&mut data)).is_ok() {
                let m = std::slice::from_raw_parts(data.cast::<f32>(), 20).to_vec();
                pass.readback.Unmap(0, None);
                let luma = 0.2126 * m[0] + 0.7152 * m[1] + 0.0722 * m[2];
                let [key, most] = key();
                let words = key_flags();
                let geo = m[4];
                // (`room`: the cells inside a room, and their share.)
                let (room_geo, room_share, room_mean, room_seen) = (m[8], m[10], m[12], m[11] > 0.0);
                let (measured, valid) = match (words.room, words.geo) {
                    (true, true) => (room_geo, room_seen),
                    (true, false) => (room_mean, room_seen),
                    (false, true) => (geo, m[7] > 0.0),
                    (false, false) => (luma, m[3] > 0.0),
                };
                let gain = if valid { key_gain(key, most, measured) } else { 1.0 };
                let air_gain = if words.room { whole_gain(gain, if room_seen { room_share } else { 0.0 }) } else { gain };
                tracing::info!(
                    mean = ?[m[0], m[1], m[2]],
                    luma,
                    geo,
                    key,
                    gain,
                    air_gain,
                    room_share,
                    room_geo,
                    room_mean,
                    inside_only = words.inside,
                    air_hold = words.air,
                    by_geo = words.geo,
                    by_room = words.room,
                    sky = ?[m[16], m[17], m[18]],
                    sky_seen = m[19] > 0.0,
                    sky_share = sky(),
                    sky_adds = sky_adds(),
                    "the indirect light's stand-in: slow mean of the light around and the key's gain (VICTORY_AMBIENT_KEY)"
                );
            }
        }
    }
    list.keep(&pass.readback);
    let l = &list.list;
    // SAFETY: an open list; the mean pass just wrote the cells (promoted to
    // unordered access in this list), the read-back buffer stays a copy
    // destination.
    unsafe {
        l.ResourceBarrier(&[crate::host::transition(
            &pass.cells,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        l.CopyBufferRegion(&pass.readback, 0, &pass.cells, CELLS * 16, 16);
        l.CopyBufferRegion(&pass.readback, 16, &pass.cells, (2 * CELLS + 1) * 16, 16);
        // (The rooms' measures and share, and their mean.)
        l.CopyBufferRegion(&pass.readback, 32, &pass.cells, (2 * CELLS + 2) * 16, 32);
        // (VICTORY_AMBIENT_SKY: the sky's light.)
        l.CopyBufferRegion(&pass.readback, 64, &pass.cells, (2 * CELLS + 4) * 16, 16);
        l.ResourceBarrier(&[crate::host::transition(
            &pass.cells,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )]);
    }
    COPIED.store(true, Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `VICTORY_AMBIENT_MOST`: a positive number, else the 4 it was.
    #[test]
    fn the_most_kept_is_4_unless_a_positive_number_is_set() {
        assert_eq!(most_of(""), 4.0);
        assert_eq!(most_of(" 2 "), 2.0);
        assert_eq!(most_of("1.5"), 1.5);
        assert_eq!(most_of("0"), 4.0);
        assert_eq!(most_of("-1"), 4.0);
        assert_eq!(most_of("inf"), 4.0);
        assert_eq!(most_of("NaN"), 4.0);
        assert_eq!(most_of("many"), 4.0);
    }

    #[test]
    fn specular_settings() {
        assert_eq!(parse_specular(""), None);
        assert_eq!(parse_specular("0"), None);
        assert_eq!(parse_specular("off"), None);
        assert_eq!(parse_specular("1"), Some(Specular { share: 1.0, sky: 0.0 }));
        assert_eq!(parse_specular("0.6, 0.25"), Some(Specular { share: 0.6, sky: 0.25 }));
        assert_eq!(parse_specular("0.6,7"), Some(Specular { share: 0.6, sky: 1.0 }));
        assert_eq!(parse_specular("0.6,x"), Some(Specular { share: 0.6, sky: 0.0 }));
    }

    /// On with the stand-in for the diffuse light unless set off; never
    /// without it.
    #[test]
    fn reflections_stand_in_is_on_with_the_ambient_one() {
        let on = Set::Estimate(0.8, 0.0);
        assert_eq!(specular_of(None, on), Some(Specular { share: 1.0, sky: 0.0 }));
        assert_eq!(specular_of(Some(" "), on), Some(Specular { share: 1.0, sky: 0.0 }));
        assert_eq!(specular_of(None, Set::Constant(0.3, 0.0)), Some(Specular { share: 1.0, sky: 0.0 }));
        assert_eq!(specular_of(Some("0"), on), None);
        assert_eq!(specular_of(Some(" off "), on), None);
        assert_eq!(specular_of(Some("0.5,0.2"), on), Some(Specular { share: 0.5, sky: 0.2 }));
        assert_eq!(specular_of(None, Set::Off), None);
        assert_eq!(specular_of(Some("1"), Set::Off), None);
    }

    /// The alpha layer: bounded where there is no depth unless set.
    #[test]
    fn alpha_layer_settings() {
        assert_eq!(specular_alpha_of(None), Alpha::Bounded);
        assert_eq!(specular_alpha_of(Some("")), Alpha::Bounded);
        assert_eq!(specular_alpha_of(Some(" 1 ")), Alpha::All);
        assert_eq!(specular_alpha_of(Some("0")), Alpha::Never);
        assert_eq!(specular_alpha_of(Some("off")), Alpha::Never);
    }

    #[test]
    fn settings() {
        assert_eq!(parse(""), Set::Off);
        assert_eq!(parse("off"), Set::Off);
        assert_eq!(parse("0"), Set::Off);
        assert_eq!(parse("0.8"), Set::Estimate(0.8, 0.0));
        assert_eq!(parse("estimate:0.8:0.1"), Set::Estimate(0.8, 0.1));
        assert_eq!(parse("estimate:0.8"), Set::Estimate(0.8, 0.0));
        assert_eq!(parse("estimate:x:0.1"), Set::Off);
        assert_eq!(parse("constant:0.3"), Set::Constant(0.3, 0.0));
        assert_eq!(parse("constant:0.1:0.5"), Set::Constant(0.1, 0.5));
        assert_eq!(parse("constant:0.1:x"), Set::Constant(0.1, 0.0));
        assert_eq!(parse("constant:nan"), Set::Off);
    }

    /// `clear_air`'s bound with the near air bound by the surface seen
    /// (`air * lerp(near, seen, far)`), from the light of the room's mean and
    /// of the surface seen in that direction, both as luminance.
    fn air_cap(air: f32, mean: f32, seen: f32, far: f32) -> f32 {
        let near = mean.max(0.0).min(seen.max(0.0));
        air * (near + (seen.max(0.0) - near) * far)
    }

    /// Near the camera the air is no brighter than the surface seen there,
    /// however bright the room's mean (trustno1-coder/VIctory-NVIDIA#1395: a
    /// menu's text or a lamp raised it, and dark interiors got a milky veil);
    /// towards a bright window the bound goes from the room's to the
    /// window's. (From edsuuu/VIctory 3efc9d44a.)
    #[test]
    fn the_near_air_is_bound_by_the_surface_seen() {
        // A white menu over a dark wall: the wall's light, near and far.
        assert!((air_cap(1.5, 0.8, 0.01, 0.0) - 0.015).abs() < 1e-6);
        assert!((air_cap(1.5, 0.8, 0.01, 1.0) - 0.015).abs() < 1e-6);
        // A dark room looking out of a bright window: the room's light near,
        // the window's far.
        assert!((air_cap(1.5, 0.03, 2.0, 0.0) - 0.045).abs() < 1e-6);
        assert!((air_cap(1.5, 0.03, 2.0, 1.0) - 3.0).abs() < 1e-6);
        assert!(air_cap(1.5, 0.03, 2.0, 0.5) < air_cap(1.5, 0.03, 2.0, 1.0));
    }

    /// `VICTORY_AMBIENT_KEY=<mean>[:<most gain>][:words]`. (After edsuuu/
    /// VIctory 7656395dd.)
    #[test]
    fn key_settings() {
        assert_eq!(key_of(""), [0.0, 1.0]);
        assert_eq!(key_of("0"), [0.0, 1.0]);
        assert_eq!(key_of("x:4"), [0.0, 1.0]);
        assert_eq!(key_of("0.2"), [0.2, 8.0]);
        assert_eq!(key_of("0.2:4"), [0.2, 4.0]);
        assert_eq!(key_of(" 0.2 : 8 :room:air:geo"), [0.2, 8.0]);
    }

    /// The key's words and gain. (After edsuuu/VIctory 249c9b577's test.)
    #[test]
    fn key_words_and_gains() {
        assert_eq!(key_words("0.2:8"), KeyWords::default());
        let prison = key_words("0.2:8:inside:air:geo");
        assert!(prison.inside && prison.air && prison.geo && !prison.room);
        // `room` implies `inside`.
        let room = key_words("0.2:8:room:air:geo");
        assert!(room.room && room.inside && room.air && room.geo);
        assert_eq!(key_gain(0.0, 8.0, 0.01), 1.0);
        assert_eq!(key_gain(0.2, 8.0, 0.4), 1.0);
        assert_eq!(key_gain(0.2, 8.0, 0.1), 2.0);
        assert_eq!(key_gain(0.2, 8.0, 0.0002), 8.0);
        // Nothing inside (the opening's street): none of the key on the air.
        assert_eq!(whole_gain(8.0, 0.0), 1.0);
        // A room filling the screen: all of it, as without `room`.
        assert_eq!(whole_gain(8.0, 1.0), 8.0);
        assert_eq!(whole_gain(3.0, 0.5), 2.0);
    }

    /// `VICTORY_AMBIENT_SKY=<share>`, and how much of it acts by the rooms'
    /// share of the screen: all out of doors (run ow2: 0.14), none in the
    /// prison's rooms (runs dz6/dz7: 0.6 to 1.0).
    #[test]
    fn the_sky_floor_is_for_out_of_doors() {
        assert_eq!(sky_of(""), (0.0, false));
        assert_eq!(sky_of("0"), (0.0, false));
        assert_eq!(sky_of("x"), (0.0, false));
        assert_eq!(sky_of("-1"), (0.0, false));
        assert_eq!(sky_of("0:add"), (0.0, false));
        assert_eq!(sky_of(" 0.3 "), (0.3, false));
        assert_eq!(sky_of("0.5:add"), (0.5, true));
        assert_eq!(sky_of("9"), (4.0, false));
        assert_eq!(outside_share(0.0), 1.0);
        assert_eq!(outside_share(0.14), 1.0);
        assert!(outside_share(0.42) > 0.0 && outside_share(0.42) < 1.0);
        for share in [0.6, 0.65, 0.81, 0.98, 1.0] {
            assert_eq!(outside_share(share), 0.0);
        }
        // The pass reads the same bounds, and the sky after the rooms'.
        assert!(SOURCE.contains("1.0 - smoothstep(0.3, 0.55, in_room.a > 0.0 ? in_room.z : 0.0)"));
        assert!(SOURCE.contains("#define SKY_AT (2 * CELLS + 4)"));
        assert_eq!(CELL_BYTES, (2 * CELLS + 5) * 16);
    }

    /// From avatarmanz/VIctory 77137b983.
    #[test]
    fn the_band_with_rays() {
        assert_eq!(parse_band("0.5,1.5"), Some(Band { least: 0.5, most: 1.5, level: 0.8 }));
        assert_eq!(parse_band("1,1,0.6"), Some(Band { least: 1.0, most: 1.0, level: 0.6 }));
        // The top is never under the floor; a missing top is four times.
        assert_eq!(parse_band("2,1"), Some(Band { least: 2.0, most: 2.0, level: 0.8 }));
        assert_eq!(parse_band("0.7"), Some(Band { least: 0.7, most: 4.0, level: 0.8 }));
        assert_eq!(parse_band(""), None);
        assert_eq!(parse_band("x,1"), None);
    }

    #[test]
    fn roles_by_name() {
        assert_eq!(role(b"..CS_ScreenProbes_TemporalResolve_a911b49c_Wrapped.."), Some(Role::Resolve { cb: false }));
        assert_eq!(
            role(b"..CS_ScreenProbes_TemporalResolve_ReflectiveCaustics_a911b49c_Wrapped.."),
            Some(Role::Resolve { cb: false })
        );
        assert_eq!(role(b"..CS_ScreenProbes_TemporalResolve_CB_a1c765aa_Wrapped.."), Some(Role::Resolve { cb: true }));
        assert_eq!(
            role(b"..CS_ScreenProbes_TemporalResolve_CB_ReflectiveCaustics_a1c765aa_Wrapped.."),
            Some(Role::Resolve { cb: true })
        );
        assert_eq!(role(b"..CS_CacheScreenSpaceRadiance_eed2fc35.."), Some(Role::Radiance));
        assert_eq!(role(b"CS_AccumulateLocalLightInscatteringVolume_7e2f5eef"), Some(Role::Air));
        assert_eq!(role(b"..CS_UpdateHistory_1c0ffee5_Wrapped.."), None);
        assert_eq!(role(b"CS_TemporalResolve"), None);
        assert_eq!(role(b"..CS_RayMiss_de6b91a6_Wrapped.."), Some(Role::Miss));
        assert_eq!(role(b"..CS_RayMiss_Volumetrics_3c5d8c00_Wrapped.."), None);
        assert_eq!(role(b"..CS_ScreenProbe_RayMiss_80a88544_Wrapped.."), None);
    }

    /// The resolve the prison runs reads the stencil plane at [`DEPTH`] and
    /// the depth plane at [`TRUE_DEPTH`]. (From ReTerryDavis/ReVIctory
    /// f7126d951; needs the title's containers.)
    #[test]
    #[ignore = "needs the title's containers"]
    fn the_resolve_reads_both_planes() {
        use victory_shader::{Container, FourCC, ResourceType, RootType};
        let folder = std::env::var("VICTORY_TEST_CONTAINERS").unwrap_or_else(|_| r"C:\victory-captures\containers".into());
        let bytes = std::fs::read(format!("{folder}\\34fb51b8a0312e82.cdxil")).expect("the container");
        let c = Container::parse(&bytes).expect("a container");
        let part = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)).expect("a program");
        let used: Vec<_> =
            victory_shader::native_programs(part.data).expect("programs").into_iter().flat_map(|p| p.used).collect();
        let has = |kind: ResourceType, (slot, at): (u8, u32)| {
            used.iter().any(|u| u.kind == kind && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, at))
        };
        assert!(has(ResourceType::Uav, LIGHT));
        assert!(has(ResourceType::Srv, DEPTH), "the stencil plane");
        assert!(has(ResourceType::Srv, TRUE_DEPTH), "the depth plane");
    }

    /// Every pass compiles with the system's compiler, no device needed.
    /// (From ReTerryDavis/ReVIctory f7126d951.)
    #[test]
    fn the_passes_compile() {
        for (part, entry) in [
            ("KEEP", s!("keep")),
            ("KEEP", s!("mean")),
            ("PLACE", s!("place")),
            ("PLACE", s!("inside_share")),
            ("PLACE", s!("sky_light")),
            ("GATHER", s!("gather")),
            ("GATHER\n#define GATHER_TILED", s!("gather")),
            ("TITLE", s!("tally")),
            ("TITLE", s!("tally_raw")),
            ("TITLE", s!("typical")),
            ("RAISE", s!("raise")),
            ("AIR", s!("clear_air")),
            ("REFLECT", s!("reflect_light")),
            ("REFLECT", s!("reflect_flat")),
        ] {
            crate::host::compile(&format!("#define {part}\n{SOURCE}"), entry, s!("cs_5_1"))
                .unwrap_or_else(|e| panic!("{part}: {e}"));
        }
        // The title's own light is tallied and kept past the light probe's
        // sums (bytes 0 to 15), within the 256 bytes of `stats`.
        assert!(SOURCE.contains("#define TALLY 64\n#define BINS 32\n#define TITLE_AT 192\n"));
        // The tiled gather walks the cells 64 at a time and its 20x12 groups
        // of 8x8 cover the 160x90 points.
        assert!(SOURCE.contains("#define CX 64\n#define CY 36\n") && SOURCE.contains("#define PX 160\n#define PY 90\n"));
        const { assert!((64 * 36) % 64 == 0 && 20 * 8 >= 160 && 12 * 8 >= 90) };
        const { assert!(64 >= 16 && 64 + 4 * 32 <= 192 && 192 + 8 <= 256) };
    }

    /// `raise`'s rule with the title's typical light (VICTORY_AMBIENT_TYPICAL):
    /// the luminance written for the title's leftover `has`, the estimate and
    /// the typical light, `most` 4, no `fresh`.
    fn raised(has: f32, estimate: f32, typical: f32) -> f32 {
        let top = (estimate * 4.0).max(typical * 4.0);
        let was = has.min(top);
        let lack = (1.0 - typical / estimate).clamp(0.0, 1.0);
        let hole = if typical > 0.0 {
            let t = ((has / typical - 0.05) / 0.2).clamp(0.0, 1.0);
            1.0 - t * t * (3.0 - 2.0 * t)
        } else {
            1.0
        };
        was.max(estimate * lack.max(hole))
    }

    /// Indoors (typical light 0) as before; out of doors looking down at the
    /// road (estimate a tenth of the sky's light the title holds) the title's
    /// light is kept, not cut to four times the estimate; blocks it left
    /// black are still raised. (After ReTerryDavis/ReVIctory 8236863be.)
    #[test]
    fn the_title_s_typical_light_decides_out_of_doors() {
        // Indoors: max(min(has, 4 e), e).
        assert_eq!(raised(0.0, 0.05, 0.0), 0.05);
        assert_eq!(raised(1.0, 0.05, 0.0), 0.2);
        // Looking down at the road: the sky's light 1.4, the estimate 0.14.
        assert_eq!(raised(1.4, 0.14, 1.4), 1.4);
        assert!(raised(1.4, 0.14, 0.0) < 0.6);
        // A block left black there: the estimate.
        assert!((raised(0.0, 0.14, 1.4) - 0.14).abs() < 1e-6);
        // Garbage far above both: still bounded.
        assert_eq!(raised(100.0, 0.14, 1.4), 5.6);
    }

    /// The passes compile with the system's compiler and the host takes them.
    #[test]
    fn the_passes_build() {
        let Some(host) = host() else {
            return;
        };
        make(&host.device, |bytes| host.uav_buffer(bytes)).expect("the passes");
    }
}
