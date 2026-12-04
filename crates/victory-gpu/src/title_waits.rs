//! The title's full waits on the card: its pipeline syncs (the console's
//! partial flushes and cache actions, `crate::list`'s `sync`) and its
//! enhanced barrier groups (`crate::list`'s `barrier_groups`). Each was
//! recorded as an unordered access barrier on every resource: a legacy
//! barrier that waits for every shader stage of everything before it, and
//! some 850 of them a frame of play (diagnostics runs: 880-900 title waits a
//! frame, 5% of them after nothing that writes).
//!
//! `VICTORY_SCOPED_WAITS` (off unless set; on a card with enhanced barriers):
//! each such wait is a global enhanced barrier that waits only for the kinds
//! of work that may have written since the last wait that covered them
//! (`crate::draw::State::title_wait_scope`, the rule the clamp passes'
//! `VICTORY_CLAMP_ENHANCED` waits already follow): compute shaders when only
//! dispatches ran, every shader stage when draws ran, everything after a
//! copy, clear, resolve, memory write or work of ours. Everything after it
//! still waits for it (sync after: all), as the console's command processor
//! does behind a partial flush: only what it waits for narrows, so draws in
//! flight are no longer drained by a wait between dispatches.
//!
//! - `=1`: any draw since counts as shader work (never narrower than the
//!   stages the legacy barrier is known to wait for when draws ran).
//! - `=2`: only draws whose shaders store count (the clamp passes' rule:
//!   draws that only write render targets and depth are not waited for,
//!   as an unordered access barrier does not order them either).
//! - `=3`: as `=2`, and an enhanced barrier group of the title's waits for
//!   no more than its own records' sync before says (compute shaders alone
//!   for a group between dispatches even when draws that store ran before).
//!
//! `VICTORY_TITLE_WAITS_TEST=drop`: for timing only, the title's syncs and
//! barrier groups record nothing on the card (shaders may read what another
//! has not finished writing): an upper bound of what these waits cost.
//!
//! Both can change while the title runs (`VICTORY_AB=<s>,VICTORY_SCOPED_WAITS`,
//! `VICTORY_AB=<s>,VICTORY_TITLE_WAITS_TEST`, `crate::ab`), to be told apart
//! by the card's time per phase with `VICTORY_GPU_SPLIT=1`: these waits cost
//! the card, not the submitting thread, so no frame time shows them while
//! the frame waits on that thread. `VICTORY_SCOPED_WAITS` named there scopes
//! in its phases by its own value (`2` when unset or `0`); the work of ours
//! recorded at a place in a list is then counted as a write in every phase
//! ([`tracked`]), so that a phase begun inside a recording never scopes
//! narrower than what wrote. Unnamed there, nothing changes.
//!
//! The census line (always, with the frame-rate line): the title's syncs by
//! shape, its barrier groups, how many became card waits, and the scope each
//! needed by what had written since (what `=2` gives them); with `=3` or
//! `VICTORY_WAIT_CENSUS=1` also the scope the groups declare.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use crate::indirect::Lead;

/// What `VICTORY_SCOPED_WAITS` asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// The unordered access barrier on every resource, as before.
    Off,
    /// Scoped; any draw counts as shader work.
    AnyDraw,
    /// Scoped; draws that store count.
    Stores,
    /// As `Stores`, and barrier groups narrowed to what they declare.
    Declared,
}

fn parse_mode(v: Option<&str>) -> Mode {
    match v.map(str::trim) {
        Some("1") => Mode::AnyDraw,
        Some("2") => Mode::Stores,
        Some("3") => Mode::Declared,
        _ => Mode::Off,
    }
}

/// The mode the scoped phases take, read once: the variable's; named in
/// `VICTORY_AB` and unset or `0`, `Stores`. `Off` on a card without
/// enhanced barriers.
fn configured() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mut asked = parse_mode(std::env::var("VICTORY_SCOPED_WAITS").ok().as_deref());
        if asked == Mode::Off && crate::ab::bit("VICTORY_SCOPED_WAITS").is_some() {
            asked = Mode::Stores;
        }
        if asked == Mode::Off {
            return Mode::Off;
        }
        if !enhanced_supported() {
            tracing::warn!("VICTORY_SCOPED_WAITS: the card has no enhanced barriers; the title's waits stay barriers on every resource");
            return Mode::Off;
        }
        tracing::info!(mode = ?asked, "the title's syncs and barrier groups wait only for what may have written since (VICTORY_SCOPED_WAITS)");
        asked
    })
}

/// The mode now: [`configured`], or `Off` in the phases of `VICTORY_AB`
/// that have it off.
pub(crate) fn mode() -> Mode {
    match crate::ab::pick("VICTORY_SCOPED_WAITS") {
        Some(false) => Mode::Off,
        _ => configured(),
    }
}

/// Whether what the scoping reads is kept up in every recording: when the
/// waits may be scoped at some time in the run ([`configured`]), whatever
/// the phase of `VICTORY_AB` now.
#[inline]
pub(crate) fn tracked() -> bool {
    configured() != Mode::Off
}

/// `VICTORY_TITLE_WAITS_TEST=drop`: the title's syncs and barrier groups
/// record nothing (timing only). Named in `VICTORY_AB`: in its phases only.
pub(crate) fn dropped() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    if let Some(on) = crate::ab::pick("VICTORY_TITLE_WAITS_TEST") {
        return on;
    }
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_TITLE_WAITS_TEST").is_ok_and(|v| v.trim() == "drop");
        if on {
            tracing::warn!("VICTORY_TITLE_WAITS_TEST=drop: the title's syncs and barrier groups wait for nothing on the card (timing only: the picture may break)");
        }
        on
    })
}

/// Whether barrier groups are read for the scope they declare: with `=3`
/// (in any phase), or `VICTORY_WAIT_CENSUS=1` for the census alone.
pub(crate) fn reads_declared() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| configured() == Mode::Declared || crate::switch::on("VICTORY_WAIT_CENSUS"))
}

fn enhanced_supported() -> bool {
    crate::host::host().is_some_and(|h| {
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        // SAFETY: a feature structure of its size.
        let known = unsafe {
            h.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS12,
                (&raw mut o).cast(),
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
            )
        };
        known.is_ok() && o.EnhancedBarriersSupported.as_bool()
    })
}

/// Kinds of earlier work a wait covers ([`declared_kinds`]).
pub(crate) const COMPUTE: u8 = 1;
pub(crate) const SHADING: u8 = 2;
pub(crate) const EVERYTHING: u8 = 4;

/// The kinds of work a barrier record's sync before waits for: compute
/// shaders; shader stages (vertex, pixel, ray tracing, all shading); or
/// anything else (all, draws as a whole with their render targets and
/// depth, copies, resolves, clears, indirect arguments, structure builds,
/// split barriers and bits not known).
pub(crate) fn declared_kinds(sync_before: i32) -> u8 {
    if sync_before == D3D12_BARRIER_SYNC_NONE.0 {
        return 0;
    }
    let compute = D3D12_BARRIER_SYNC_COMPUTE_SHADING.0;
    let shading = D3D12_BARRIER_SYNC_VERTEX_SHADING.0
        | D3D12_BARRIER_SYNC_PIXEL_SHADING.0
        | D3D12_BARRIER_SYNC_ALL_SHADING.0
        | D3D12_BARRIER_SYNC_NON_PIXEL_SHADING.0
        | D3D12_BARRIER_SYNC_RAYTRACING.0
        | D3D12_BARRIER_SYNC_INDEX_INPUT.0;
    let mut kinds = 0;
    if sync_before & compute != 0 {
        kinds |= COMPUTE;
    }
    if sync_before & shading != 0 {
        kinds |= SHADING;
    }
    if sync_before & !(compute | shading) != 0 {
        kinds |= EVERYTHING;
    }
    kinds
}

/// The narrowest wait that covers `kinds`.
pub(crate) fn lead_of(kinds: u8) -> Lead {
    if kinds & EVERYTHING != 0 {
        Lead::Everything
    } else if kinds & SHADING != 0 {
        Lead::Shading
    } else {
        Lead::Compute
    }
}

/// How wide a wait is (to compare two).
fn width(lead: Lead) -> u8 {
    match lead {
        Lead::Nothing => 0,
        Lead::Compute => 1,
        Lead::Shading => 2,
        Lead::Everything | Lead::Every => 3,
    }
}

/// The narrower of `pending` (what may have written) and `declared` (what
/// the title says it waits for), and whether it is narrower than
/// `pending`. Work the title cannot know about (`Everything` pending: ours,
/// or a copy we may have made a dispatch) keeps the pending scope.
pub(crate) fn narrowed(pending: Lead, declared: Option<Lead>) -> (Lead, bool) {
    match declared {
        Some(d) if width(pending) < 3 && width(d) < width(pending) => (d, true),
        _ => (pending, false),
    }
}

/// The global enhanced barrier of a scoped title wait: what it waits for
/// before, and everything after it.
pub(crate) fn scoped_global(lead: Lead) -> D3D12_GLOBAL_BARRIER {
    let (sync, access) = match lead {
        Lead::Compute => (D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS),
        Lead::Shading => (D3D12_BARRIER_SYNC_ALL_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS),
        // As `crate::indirect`'s `Lead::Everything`.
        _ => (D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_COMMON),
    };
    D3D12_GLOBAL_BARRIER {
        SyncBefore: sync,
        SyncAfter: D3D12_BARRIER_SYNC_ALL,
        AccessBefore: access,
        AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
    }
}

/// Records the scoped wait `lead` in `list` (the barrier on every resource
/// if the list has no enhanced barriers).
///
/// # Safety
/// An open list.
pub(crate) unsafe fn record(list: &ID3D12GraphicsCommandList, lead: Lead) {
    COUNTS[C::Scoped as usize + width(lead).clamp(1, 3) as usize - 1].fetch_add(1, Relaxed);
    // SAFETY: the caller's.
    unsafe {
        match list.cast::<ID3D12GraphicsCommandList7>() {
            Ok(l7) => {
                let global = scoped_global(lead);
                l7.Barrier(&[D3D12_BARRIER_GROUP {
                    Type: D3D12_BARRIER_TYPE_GLOBAL,
                    NumBarriers: 1,
                    Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &global },
                }]);
            }
            Err(_) => list.ResourceBarrier(&[uav_barrier()]),
        }
    }
}

fn uav_barrier() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }),
        },
    }
}

/// The census's counters, since the last frame-rate line.
#[derive(Clone, Copy)]
pub(crate) enum C {
    /// The title's pipeline syncs.
    Syncs,
    /// Of them, recorded as a wait on the card.
    SyncsWaited,
    /// The title's barrier group calls.
    Groups,
    /// Of them, recorded as a wait on the card.
    GroupsWaited,
    /// Left out: nothing written since the last wait (`VICTORY_QUIET_WAITS`)
    /// or ordering no write (`VICTORY_BARRIER_FILTER`), or dropped.
    LeftOut,
    /// The scope what had written since needed, of the waits recorded:
    /// compute, shading, everything (in this order).
    NeedCompute,
    NeedShading,
    NeedEverything,
    /// Scoped waits recorded ([`record`]): compute, shading, everything.
    Scoped,
    ScopedShading,
    ScopedEverything,
    /// Barrier groups by the scope their records declare: compute,
    /// shading, everything, not readable.
    DeclCompute,
    DeclShading,
    DeclEverything,
    DeclUnknown,
    /// Barrier groups whose declared scope is narrower than what had
    /// written (what `=3` narrows).
    DeclNarrower,
}

const COUNTERS: usize = C::DeclNarrower as usize + 1;
static COUNTS: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];

pub(crate) fn add(c: C) {
    COUNTS[c as usize].fetch_add(1, Relaxed);
}

/// The scope a recorded title wait needed by what had written since.
pub(crate) fn needed(lead: Lead) {
    let at = match lead {
        Lead::Compute => C::NeedCompute,
        Lead::Shading => C::NeedShading,
        _ => C::NeedEverything,
    };
    add(at);
}

/// The scope a barrier group declares (`None`: not readable).
pub(crate) fn declared(lead: Option<Lead>) {
    add(match lead {
        Some(Lead::Compute) => C::DeclCompute,
        Some(Lead::Shading) => C::DeclShading,
        Some(_) => C::DeclEverything,
        None => C::DeclUnknown,
    });
}

/// Sync shapes seen: `(flags << 32 | control) + 1` (0: free), and counts.
const SHAPES: usize = 8;
static SHAPE_KEYS: [AtomicU64; SHAPES] = [const { AtomicU64::new(0) }; SHAPES];
static SHAPE_COUNTS: [AtomicU64; SHAPES] = [const { AtomicU64::new(0) }; SHAPES];
static SHAPE_OTHER: AtomicU64 = AtomicU64::new(0);

/// A pipeline sync of the title's, by its shape.
pub(crate) fn sync_seen(flags: u32, control: u32) {
    add(C::Syncs);
    let key = ((u64::from(flags) << 32) | u64::from(control)).wrapping_add(1).max(1);
    for i in 0..SHAPES {
        let k = SHAPE_KEYS[i].load(Relaxed);
        if k == key {
            SHAPE_COUNTS[i].fetch_add(1, Relaxed);
            return;
        }
        if k == 0 {
            match SHAPE_KEYS[i].compare_exchange(0, key, Relaxed, Relaxed) {
                Ok(_) => {
                    SHAPE_COUNTS[i].fetch_add(1, Relaxed);
                    return;
                }
                Err(now) if now == key => {
                    SHAPE_COUNTS[i].fetch_add(1, Relaxed);
                    return;
                }
                Err(_) => {}
            }
        }
    }
    SHAPE_OTHER.fetch_add(1, Relaxed);
}

/// The title's submissions and their lists by queue type (direct 0,
/// compute 2, copy 3; anything else counted as copy), since the last line.
/// Every one of them runs on the host's one direct queue.
static SUBMITTED: [[AtomicU64; 2]; 3] = [const { [const { AtomicU64::new(0) }; 2] }; 3];

/// A submission of `lists` lists to a title queue of type `kind`.
pub(crate) fn submitted(kind: u32, lists: usize) {
    let at = match kind {
        0 => 0,
        2 => 1,
        _ => 2,
    };
    SUBMITTED[at][0].fetch_add(1, Relaxed);
    SUBMITTED[at][1].fetch_add(lists as u64, Relaxed);
}

/// With the frame-rate line: the census per frame over `frames`. Nothing
/// while the title waited for nothing.
pub(crate) fn line(frames: f64) {
    let queues: [[f64; 2]; 3] = std::array::from_fn(|q| std::array::from_fn(|i| SUBMITTED[q][i].swap(0, Relaxed) as f64 / frames));
    let c: [u64; COUNTERS] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    let shapes: Vec<String> = (0..SHAPES)
        .filter_map(|i| {
            let n = SHAPE_COUNTS[i].swap(0, Relaxed);
            let key = SHAPE_KEYS[i].load(Relaxed).wrapping_sub(1);
            (n > 0).then(|| format!("{:#x}/{:#x} {:.0}", key >> 32, key as u32, n as f64 / frames))
        })
        .collect();
    let other = SHAPE_OTHER.swap(0, Relaxed);
    if c[C::Syncs as usize] + c[C::Groups as usize] == 0 {
        return;
    }
    let f = |i: C| c[i as usize] as f64 / frames;
    let declared = if reads_declared() {
        format!(
            "; barrier groups by the wait their records declare: compute {:.0}, shaders {:.0}, everything {:.0}, not read {:.0}, narrower than what had written {:.0}",
            f(C::DeclCompute),
            f(C::DeclShading),
            f(C::DeclEverything),
            f(C::DeclUnknown),
            f(C::DeclNarrower)
        )
    } else {
        String::new()
    };
    tracing::info!(
        "the title's full waits per frame: {:.0} pipeline syncs (flags/control: {}{}), {:.0} barrier groups; card waits recorded for {:.0} syncs and {:.0} groups, {:.0} left out; by what had written since the last wait they need: compute {:.0}, shaders {:.0}, everything {:.0}; scoped waits recorded (VICTORY_SCOPED_WAITS={:?}): compute {:.0}, shaders {:.0}, everything {:.0}{}; the title's submissions (lists) by queue, all run on the host's one direct queue: direct {:.1} ({:.0}), compute {:.1} ({:.0}), copy {:.1} ({:.0})",
        f(C::Syncs),
        shapes.join(", "),
        if other > 0 { format!(", other {:.0}", other as f64 / frames) } else { String::new() },
        f(C::Groups),
        f(C::SyncsWaited),
        f(C::GroupsWaited),
        f(C::LeftOut),
        f(C::NeedCompute),
        f(C::NeedShading),
        f(C::NeedEverything),
        mode(),
        f(C::Scoped),
        f(C::ScopedShading),
        f(C::ScopedEverything),
        declared,
        queues[0][0],
        queues[0][1],
        queues[1][0],
        queues[1][1],
        queues[2][0],
        queues[2][1]
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modes() {
        assert_eq!(parse_mode(None), Mode::Off);
        assert_eq!(parse_mode(Some("0")), Mode::Off);
        assert_eq!(parse_mode(Some("1")), Mode::AnyDraw);
        assert_eq!(parse_mode(Some("2")), Mode::Stores);
        assert_eq!(parse_mode(Some(" 3")), Mode::Declared);
        assert_eq!(parse_mode(Some("yes")), Mode::Off);
    }

    #[test]
    fn declared_kinds_of_sync_bits() {
        assert_eq!(declared_kinds(D3D12_BARRIER_SYNC_NONE.0), 0);
        assert_eq!(declared_kinds(D3D12_BARRIER_SYNC_COMPUTE_SHADING.0), COMPUTE);
        assert_eq!(declared_kinds(D3D12_BARRIER_SYNC_PIXEL_SHADING.0 | D3D12_BARRIER_SYNC_COMPUTE_SHADING.0), COMPUTE | SHADING);
        assert_eq!(lead_of(declared_kinds(D3D12_BARRIER_SYNC_ALL_SHADING.0)), Lead::Shading);
        for wide in [
            D3D12_BARRIER_SYNC_ALL,
            D3D12_BARRIER_SYNC_DRAW,
            D3D12_BARRIER_SYNC_RENDER_TARGET,
            D3D12_BARRIER_SYNC_DEPTH_STENCIL,
            D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
            D3D12_BARRIER_SYNC_SPLIT,
        ] {
            assert_eq!(lead_of(declared_kinds(wide.0 | D3D12_BARRIER_SYNC_COMPUTE_SHADING.0)), Lead::Everything, "{wide:?}");
        }
    }

    #[test]
    fn narrowing_keeps_what_the_title_cannot_know() {
        assert_eq!(narrowed(Lead::Shading, Some(Lead::Compute)), (Lead::Compute, true));
        assert_eq!(narrowed(Lead::Compute, Some(Lead::Shading)), (Lead::Compute, false));
        assert_eq!(narrowed(Lead::Everything, Some(Lead::Compute)), (Lead::Everything, false));
        assert_eq!(narrowed(Lead::Shading, None), (Lead::Shading, false));
    }

    #[test]
    fn shapes_are_counted_apart() {
        for _ in 0..3 {
            sync_seen(0x100000, 0);
        }
        sync_seen(0xc3c0, 0x8002_0000);
        let find = |flags: u32, control: u32| {
            let key = ((u64::from(flags) << 32) | u64::from(control)) + 1;
            (0..SHAPES).find(|&i| SHAPE_KEYS[i].load(Relaxed) == key).map(|i| SHAPE_COUNTS[i].load(Relaxed))
        };
        assert!(find(0x100000, 0).is_some_and(|n| n >= 3));
        assert!(find(0xc3c0, 0x8002_0000).is_some_and(|n| n >= 1));
    }

    /// Every scoped wait records on a host list and runs, and the debug
    /// layer (where there is one) finds nothing wrong with them.
    #[test]
    fn scoped_waits_record_and_run() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let _ = host.log_messages();
        let Ok(list) = host.new_list() else {
            return;
        };
        for lead in [Lead::Compute, Lead::Shading, Lead::Everything] {
            // SAFETY: an open list.
            unsafe { record(&list.list, lead) };
        }
        list.close();
        assert_eq!(host.log_messages(), None, "the debug layer found an error");
        host.execute(&[&list]);
        list.reset();
    }
}
