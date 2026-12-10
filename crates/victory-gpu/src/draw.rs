//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, topology, targets) is set on the host list as the
//! title sets it.

use std::sync::atomic::{AtomicU64, Ordering};

use victory_shader::resource::RootIndexedView;
use victory_shader::{ResourceType, RootType, UsedResource};

use crate::descriptor::View;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

/// Shader interface metadata shared by every pipeline variant and draw.
pub(crate) struct TablePlan {
    groups: Vec<TableGroup>,
    // Direct entries can interleave slots. Preserve their declaration order
    // when recording resource reads, writes, and transitions.
    direct: Vec<(usize, usize)>,
}

struct TableGroup {
    slot: u8,
    has_cbv: bool,
    has_uav: bool,
    max_dword: u32,
    entries: Vec<UsedResource>,
    indexed: Vec<RootIndexedView>,
    // Descriptor number -> first declaration, matching the bind-time search.
    by_descriptor: Vec<(u32, usize)>,
}

impl TablePlan {
    pub(crate) fn new(used: &[UsedResource], indexed: &[RootIndexedView]) -> Self {
        let mut slots: Vec<_> = used
            .iter()
            .filter(|u| u.root == RootType::Table)
            .map(|u| u.slot)
            .collect();
        slots.sort_unstable();
        slots.dedup();
        let mut groups: Vec<_> = slots
            .iter()
            .map(|&slot| TableGroup {
                slot,
                has_cbv: false,
                has_uav: false,
                max_dword: 0,
                entries: Vec::new(),
                by_descriptor: Vec::new(),
                indexed: indexed.iter().filter(|v| v.table_slot == slot).copied().collect(),
            })
            .collect();
        let mut direct = Vec::new();
        for &u in used.iter().filter(|u| u.root == RootType::Table) {
            let i = slots
                .binary_search(&u.slot)
                .expect("table slot collected from these declarations");
            let group = &mut groups[i];
            group.has_cbv |= u.kind == ResourceType::Cbv;
            group.has_uav |= u.kind == ResourceType::Uav;
            group.max_dword = group.max_dword.max(u.table_offset_dwords);
            direct.push((i, group.entries.len()));
            group
                .by_descriptor
                .push((u.table_offset_dwords / 8, group.entries.len()));
            group.entries.push(u);
        }
        for group in &mut groups {
            group.by_descriptor.sort_unstable();
            group.by_descriptor.dedup_by_key(|item| item.0);
        }
        Self { groups, direct }
    }
}

impl TableGroup {
    fn entry(&self, descriptor: u32) -> Option<&UsedResource> {
        let i = self
            .by_descriptor
            .binary_search_by_key(&descriptor, |item| item.0)
            .ok()?;
        Some(&self.entries[self.by_descriptor[i].1])
    }

    fn needs_snapshot(&self, heap: &crate::descriptor::Heap, host_count: u32, table: u64) -> bool {
        let index_at = |dword: u32| {
            table
                .checked_add(u64::from(dword) * 4)
                .and_then(|end| heap.index(end))
        };
        match index_at(self.max_dword) {
            Some(i) => i >= host_count,
            None => self
                .entries
                .iter()
                .any(|u| index_at(u.table_offset_dwords).is_some_and(|i| i >= host_count)),
        }
    }
}

/// A root argument as the title set it.
#[derive(Debug, Clone, Default)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Constants(Vec<u32>),
    /// A root view's GPU address, and the size the title's setter stored
    /// for it just before the bind (`crate::rootsize`; 0: none).
    View(u64, u64),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

/// Host states of a depth target, and of a texture shaders read.
const DEPTH_WRITE: u32 = 0x10;
const DEPTH_READ: u32 = 0x20;
const SHADER_RESOURCE: u32 = 0x40 | 0x80;

thread_local! {
    /// While a draw is prepared (`State::bind`, then its targets' states):
    /// the depth target the draw only tests (0: none, or one it writes),
    /// and whether a view its shaders read is of that same texture.
    static TESTED_DEPTH: std::cell::Cell<(usize, bool)> =
        const { std::cell::Cell::new((0, false)) };
    /// While a stage's tables are walked (`State::tables`): whether that
    /// stage's shader can store to buffers (`Translated::stores`).
    static STORES: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// While `State::early_textures` runs the texture pass: the
    /// milliseconds and the bytes that run may take, in place of the
    /// pass's own per frame.
    static PASS_BUDGET: std::cell::Cell<Option<(u64, u64, bool)>> = const { std::cell::Cell::new(None) };
}

/// The milliseconds of every frame the pass that uploads textures picked
/// by index takes before a shader that picks by index has asked for it
/// (`VICTORY_EARLY_TEXTURES_MS`, 12; 0: never, as before), and the
/// milliseconds it may take just before a draw of the title's decoration
/// bake (`VICTORY_BAKE_TEXTURES_MS`, 1500; 0: nothing special).
///
/// The pass ran only from the first world frame on, where it met some
/// 24,000 slots at once and needed 60-80 frames for them. The title bakes
/// its characters' skin and decorations into textures of its own while it
/// loads, 159-1,165 frames before that (runs 156-174), with a pixel shader
/// that picks its sources by index: whatever was not on the card then was
/// baked as nothing, once, for the run. On the console a texture is there
/// when its bytes are.
fn early_budgets() -> (u64, u64) {
    static MS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        let ms = |name: &str, default: u64| {
            std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default)
        };
        (ms("VICTORY_EARLY_TEXTURES_MS", 12), ms("VICTORY_BAKE_TEXTURES_MS", 1500))
    })
}

/// The bytes the early pass of a frame may upload (`VICTORY_EARLY_TEXTURES_MB`,
/// 64; LITE's 128 with `VICTORY_EARLY_TEXTURES_MS=35`).
// From vix0e0e/VIctory-LITE f702b8022 (128 MiB / 35 ms early pre-draw pass).
fn early_bytes() -> u64 {
    static MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MB.get_or_init(|| early_mb_from(std::env::var("VICTORY_EARLY_TEXTURES_MB").ok().as_deref())) << 20
}

/// [`early_bytes`] in MiB from what the switch says: 64 unset, 1 to 1,024.
fn early_mb_from(asked: Option<&str>) -> u64 {
    asked.and_then(|v| v.trim().parse::<u64>().ok()).filter(|&mb| mb > 0).map_or(64, |mb| mb.min(1024))
}

/// The due slots a texture pass takes from the queue at most
/// (`VICTORY_TEXTURE_SCAN`, 4,096; 1,024 to 65,536). A pass that ends by
/// time does not reach most of them; one that gets through them all waits
/// for the next pass for the rest (LITE: 16,384).
// From vix0e0e/VIctory-LITE f702b8022 (16,384-slot scan window per pass).
fn scan_window() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| scan_window_from(std::env::var("VICTORY_TEXTURE_SCAN").ok().as_deref()))
}

/// [`scan_window`] from what the switch says.
fn scan_window_from(asked: Option<&str>) -> usize {
    asked.and_then(|v| v.trim().parse::<usize>().ok()).filter(|&n| n > 0).map_or(4096, |n| n.clamp(1024, 1 << 16))
}

/// Whether a draw of the title's bake finds the textures it picks by index
/// as title memory has them at that moment (`VICTORY_BAKE_EXACT=0`: as the
/// pass leaves them, as before). The pass looks at a slot whose memory was
/// written or mapped a frame or two later, by when the rest of it has
/// landed, and at one uploaded whole a few frames later again, for a title
/// that fills memory unnoticed: a bake in between took the bytes from before
/// (another texture's), and what it bakes stays: coloured specks all over
/// the waitress's face for the whole diner scene (run n01), none in other
/// runs. So the pass ahead of a bake takes those slots too, and its uploads
/// wait for title memory that is being remapped (`crate::texture` `BAKING`).
fn bake_exact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BAKE_EXACT").is_none_or(|v| v != "0"))
}

/// Whether a texture found changed with nothing to tell of it is looked at
/// again in the next frame (`VICTORY_RECHECK_SOON=0`: after four, as
/// before).
fn recheck_soon() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RECHECK_SOON").is_none_or(|v| v != "0"))
}

/// Frames ahead the pass before a bake takes slots from that are due only
/// then ([`bake_exact`]): those of notices (1 and 2), and the first looks
/// again ([`RECHECK_FRAMES`]), these at the frame's first bake alone (a
/// look reads 48 KiB, and a frame bakes up to sixteen times).
const BAKE_AHEAD: [u64; 2] = [12, 2];

/// What [`crate::descriptor::host::HostHeap::texture_news`] said when the
/// pass before a bake last served all there was, plus one (0: it did not):
/// until something is new, the next bakes of the frame need no pass.
static BAKE_SERVED: AtomicU64 = AtomicU64::new(0);

/// The pixel shaders of the title's decoration bake (the title:
/// `PS_BakeDecorations_*`), by the first 16 hex digits of their hash as the
/// frame listings print it. They draw into a 256x256 corner of 2048x2048
/// targets and name no texture in a table.
const BAKE_PIXEL_SHADERS: [&str; 4] =
    ["c0a7fe77b1862e10", "0d1575a396dfe513", "b7cfd8dda91ebb6b", "280967ad158cee0b"];

/// Whether a pixel program is one of the bake's by the name in its
/// container too (`VICTORY_BAKE_BY_NAME=1`; off by default: by the four
/// hashes of [`BAKE_PIXEL_SHADERS`] alone).
///
/// The four hashes are `PS_BakeDecorations_0000` and `PS_DecorationBlend_`
/// `0010`, `1000` and `1010`. The opening binds two more, at the frame its
/// first faces are baked (runs ed4 to ed9, frames 1,831 to 2,176):
/// `PS_DecorationBlend_0000` (d126bcae5d5d8d26) and `_0011`
/// (fcee612943c008e0), some twenty binds a run, and their draws get no
/// pass ahead. Found by edsuuu (10ac68f9), who had the cutscene's faces
/// black for it. Here, with it on, those passes uploaded some hundreds of textures
/// a run (bf1, bf3, bf4), and the picture was no better: the waitress's
/// chest black at 100 s (bf1, bf4), her face smudged (bf3), as without (bf6,
/// bf9). Not shown to help, so not on: see [`bake_sources_on`].
fn bake_by_name() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BAKE_BY_NAME").is_some_and(|v| v == "1"))
}

/// Whether `shader` is one of the bake's programs that only its name tells
/// ([`bake_by_name`]), whatever the switch says.
fn bake_named_only(shader: &crate::pipeline::Shader) -> bool {
    shader.bakes && !BAKE_PIXEL_SHADERS.contains(&shader.hash.as_str())
}

/// For the line of what ended the texture passes (`State::heap_textures`),
/// by the kind of pass (the frame's own, early, ahead of a bake): passes
/// that got through all that was due, and those ended by time, bytes, a
/// staging piece refused or put off, commit, the card's room; then the
/// slots due, not reached and uploaded, and the microseconds.
static PASS_ENDS: [[AtomicU64; 10]; 3] = [const { [const { AtomicU64::new(0) }; 10] }; 3];

/// Since the start, for the bake's programs that only their name tells:
/// their draws, those of them that got a pass ahead, those passes that
/// uploaded something, and the textures they uploaded.
static BAKE_NAMED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Whether the pass ahead of a bake draw serves the slots the bake itself
/// picks its textures from first, whatever the card's room, the pass's
/// budget and the staging pool say (`VICTORY_BAKE_SOURCES=1`; off by
/// default: in the queue's order with the rest).
///
/// That pass goes through every due slot of the heap, some 3,500 to 46,000
/// while a scene loads, and ends where an upload gets no staging piece. On
/// a PC with 16 GB that was at once: run bf4, each of the 65 passes told of
/// ended so, most after 0 to 6 uploads. With this on (runs bf5, bf7, bf8,
/// bf10) 700 to 900 of the bakes' own sources were found waiting in the
/// queue at their bake, 200 to 300 of them were uploaded there, 107 to 176
/// in buffers past the full pool (131 to 212 MiB a run); of the rest, run
/// bf10: 504 had their memory mapped in part only with nothing new, 74 were
/// on the card already, 16 else, none unmapped. The picture was no better
/// for it: the waitress's face black at 108 s in bf8, chalk-white at 96 to
/// 112 s in bf10, her shirt dark all scene in bf7; only bf5 was clean. So
/// it stays off: what a bake reads is, more often than not, a texture whose
/// larger levels the title has not mapped yet, and that is not something
/// an upload at the bake mends. The slots are found as edsuuu b3d49db3
/// finds them ([`State::bake_sources`]); `crate::texture`
/// `bake_source_buffer` is the staging side.
///
/// With the pool at 512 MiB (`VICTORY_STAGING_CARD`), run bk3 of 28 Nov:
/// 621 sources found waiting in 240 passes, 30 uploaded there, 87 on the
/// card already, 503 mapped in part with nothing new, no buffer past the
/// pool; one frame of the cell's first shot with the inmate's face black
/// (76 s, gone the next second), none in bk0-bk2 without it; 24.8 fps in the
/// dormitory against 26.85 (one run). Still off. edsuuu's later attempt
/// (`VICTORY_BAKE_ADMIT`, 99e9ec976 to 3d3231d1f) and `VICTORY_BAKE_ROOM`
/// (e0b816a96) give a bake's sources the room the queue's line refuses: no
/// bake pass here was ever refused for room (`refused_for_room=0` in every
/// line of bk0-bk3, cf1, cf2, xd0, xd1, mem0-mem6, tn1, tn2), so neither is
/// ported.
fn bake_sources_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BAKE_SOURCES").is_some_and(|v| v == "1"))
}

thread_local! {
    /// While `State::early_textures` runs the pass ahead of a bake draw:
    /// the title slots that draw picks from ([`bake_sources_on`]).
    static BAKE_SOURCE_SLOTS: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Since the start, for the passes ahead of bake draws ([`bake_sources_on`]):
/// passes that had sources waiting in the queue, those sources, and those of
/// them uploaded there and then.
static BAKE_SOURCES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// And those of them not uploaded: the card's copy was what their memory
/// holds; their memory not mapped; mapped in part with nothing new; else.
static BAKE_SOURCES_LEFT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The records of its decorations a bake reads ([`State::bake_sources`]),
/// from the words of a constant buffer of its: the first and the end record
/// at byte 0x78, if they make a range of at most 256 records.
fn bake_record_range(constants: &[u32]) -> Option<(u32, u32)> {
    const RANGE_AT: usize = 0x78 / 4;
    const MOST_RECORDS: u32 = 256;
    match constants.get(RANGE_AT..RANGE_AT + 2) {
        Some(&[first, end]) if end > first && end - first <= MOST_RECORDS => Some((first, end)),
        _ => None,
    }
}

/// The slot numbers among `words` (each once, in the order they come: the
/// constants' first, at most 1,024): those not 0 that `names_texture` says
/// hold a texture view.
fn bake_candidates(words: Vec<u32>, names_texture: impl Fn(u32) -> bool) -> Vec<u32> {
    const MOST_SOURCES: usize = 1024;
    let mut seen = std::collections::HashSet::new();
    words.into_iter().filter(|&w| w != 0 && seen.insert(w) && names_texture(w)).take(MOST_SOURCES).collect()
}

/// Whether `shader` is a program of the title's decoration bake.
fn bake_shader(shader: &crate::pipeline::Shader) -> bool {
    BAKE_PIXEL_SHADERS.contains(&shader.hash.as_str()) || shader.bakes && bake_by_name()
}

/// Whether a draw with the title pipeline `pipeline` bound gets the pass of
/// its own ahead of a bake ([`State::early_textures`]): written-down lists
/// (`crate::list::thin`) translate such draws at the title's call.
pub(crate) fn bake_pipeline(pipeline: This) -> bool {
    early_budgets().1 > 0 && crate::pipeline::shaders_any(pipeline, bake_shader)
}

/// Since the start: early runs of the texture pass, and those of them
/// made for a bake draw.
pub(crate) static EARLY_TEXTURE_PASSES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Whether a buffer range a shader names through an unordered access view
/// is given to shaders as written (snapshot before the submission, compare
/// and write back after) only if that shader's code can store to buffers.
/// The title binds buffers its shaders only read through such views, and
/// every range declared costs a snapshot and a compare of its bytes: 3.97
/// GB a frame in 31 submissions, 0.49 s of snapshots and 0.28 s of
/// comparing (run 28). On by default; `VICTORY_WRITE_SKIP=0` declares
/// every such range, as before.
fn write_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WRITE_SKIP").is_none_or(|v| v != "0"))
}

/// A run of indirect records clamped in one pass ([`windows`]): the host
/// copy they came from (its number), their kind and stride, the offset of
/// the first in that copy, how many, and the list's scratch buffer that
/// holds them clamped, record `i` at `i * step`.
#[derive(Clone)]
struct Window {
    copy: u64,
    kind: u32,
    stride: u32,
    /// How far apart the records are in the copy, and in the scratch
    /// buffer: what the title walks them by ([`windows`]).
    step: u32,
    base: u64,
    records: u32,
    scratch: ID3D12Resource,
}

/// The most records clamped in one pass ([`windows`]).
const WINDOW_MOST: u64 = 64;

/// Whether indirect draws that read record after record of one argument
/// buffer are clamped a window at a time (`VICTORY_INDIRECT_WINDOW=1`; off
/// by default).
///
/// The title issues its mesh draws one record per call, each from the next
/// slot of the same argument buffer: 3,460 a frame in gameplay, and before
/// each our clamp ran as a compute dispatch of its own between two waits,
/// so the card went from drawing to compute and back for every record. In
/// the timing run of the lit scene (run 79) a shadow draw of next to
/// nothing cost 14-16 microseconds, 4,126 records a frame.
///
/// With the switch, when a draw asks for a record a short step after the
/// one drawn before, the clamp takes that record and the ones that step
/// apart after it (16, then twice as many each time, [`WINDOW_MOST`] at
/// most, never past the buffer) into
/// the list's scratch buffer in one pass, and the draws that follow read
/// their record there with no pass of ours and no barrier (the scratch
/// buffer stays readable as arguments until the next clamp), until one of
/// these: a compute
/// dispatch, a direct draw, an indirect call with a count buffer or more
/// than one record, a draw whose shaders can store to buffers, a record
/// outside the window, another host list.
///
/// The step is the one the title is seen to take, not the stride its
/// command signature names: it draws one record a call, for which the
/// stride means nothing, and the title names 12 bytes (the three
/// words of a mesh dispatch) for records it keeps 32 bytes apart (2,173 of
/// a frame's 3,349 mesh records in run 87's listed frame; 283 are 16
/// apart, which ends a window). Walked by the named stride the window
/// never opened: run 87, with the switch, still clamped 5,068 records a
/// frame one at a time.
///
/// What it costs the guard against garbage records: nothing against a
/// hang (every record is bounded as before and charged to the list's
/// budget as before), but the budget is charged when a window is clamped,
/// so also for records of the window's tail that are never drawn. Those
/// hold garbage in this title (slots of all ones: run 93 spent lists'
/// budgets on them and emptied the draws after), so in a window a record
/// that asks for more than can run is left empty and charges nothing
/// (`crate::indirect::bound_ahead`); a tail record that looks real is
/// charged what it asks, a few thousand of 2^27. And arguments the title's CPU side changes are seen as
/// before, at the next submission.
fn windows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDIRECT_WINDOW").is_some_and(|v| v == "1"))
}

/// Whether indirect executions whose arguments or count lie in title memory
/// the card reads in place (renderer port 1, `VICTORY_PORT_CONSTANTS=1`) are
/// clamped alone, right before they run (`VICTORY_PORT_CONSTANTS_ORDER`; `=0`:
/// in batches and windows as any other).
///
/// A batch or a window clamps records ahead: in the pass recorded where it
/// was opened, before the commands between it and the execution that reads
/// the record. For a host copy that is fine, its bytes are the title's of
/// the submission. Where the card reads the title's memory in place, the
/// records the title's culling passes write between the two are read before
/// they are written: the execution draws the records of an earlier frame,
/// or none. With port 1 on, palms and trees in the boat mission's cutscene
/// were missing for runs of frames while the camera moved (runs pop-5,
/// pop-11 to pop-13), and with ports 1 and 5 off they were not (pop-10;
/// POPIN.md).
/// Whether draws under the console's sample mask (`OMSetSampleMaskX`, which
/// the title fades between an object's levels of detail with) take the
/// pipeline whose pixel shader discards the pixels the mask leaves out.
/// Off unless `VICTORY_SAMPLE_MASK` is set (and not `0`): the plain pipeline
/// draws both fading levels whole, as before. trustno1-coder/VIctory-NVIDIA
/// turned it off by default after it shipped on (4cd064856: single objects
/// came and went as the camera moved), to be A/B'd in game here.
fn sample_mask_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_SAMPLE_MASK"))
}

/// `VICTORY_SAMPLE_MASK_KEPT=1`: the sample mask outlives a graphics pipeline
/// set, as before ProjectLeonida/mandy 599ea355a (off: a graphics pipeline
/// set restores its own, full mask).
#[cfg(windows)]
fn sample_mask_kept() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_SAMPLE_MASK_KEPT"))
}

fn in_place_order() -> bool {
    crate::toggled!("VICTORY_PORT_CONSTANTS_ORDER")
}

/// Whether an in-place execution clamped alone ([`in_place_alone`]) leaves
/// out the wait for every earlier shader write before its clamp when the
/// clamp before it in the same host list was the last thing that waited,
/// and nothing recorded since may have written buffers
/// (`VICTORY_CLAMP_LEAN=1`; off by default).
///
/// Each such clamp is a one-group dispatch between two full waits, and the
/// open world has 2,700 of them a frame (5,800 draws, run x12, Series X)
/// to 4,900 (11,500 draws): every mesh draw of the title's culled
/// geometry waits for the one before it to finish twice. The wait after
/// the clamp stays (the records and the budget need it), and it already
/// covers all that was recorded before it; between it and the next clamp
/// there are only the execution (a pipeline that stores nothing), state
/// setting and draws that store nothing. Anything else (a dispatch, a draw
/// that stores, a copy, a barrier or wait of the title's, query results,
/// a count buffer, a new host list) brings the wait back. One wait a draw
/// instead of two; the clamp of the next draw may run while the last one
/// draws.
fn clamp_lean() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_CLAMP_LEAN");
        if on {
            tracing::info!("in-place indirect executions clamped alone skip the wait before their clamp when nothing wrote since the last one (VICTORY_CLAMP_LEAN=1)");
        }
        on
    })
}

/// With [`in_place_order`]: such executions never in a batch (unset or
/// `VICTORY_PORT_CONSTANTS_ORDER_ALONE=1`: the palms stayed in every frame,
/// run pop-14). `=0`: in a batch opened after the last shader that may
/// write buffers; not enough, the palms still came and went (run pop-15).
fn in_place_alone() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PORT_CONSTANTS_ORDER_ALONE").is_none_or(|v| v != "0"))
}

/// Whether in-place executions clamped alone ([`in_place_alone`]) that
/// follow each other with nothing between them that may write buffers or
/// wait share one clamp pass (`VICTORY_CLAMP_RUN`; on by default, 0 turns
/// it off: run g3 took base mode from 13.8 to 19.2 fps, palms and trees kept).
///
/// The GPU profile of the open world (run g1, Series X, base mode) gave our
/// argument clamps 5.85 ms a frame: 1,909 in-place executions a frame
/// (nearly all mesh draws of the title's culled geometry, from two 1 MiB
/// ranges) each had a one-group dispatch of its own between two full waits,
/// into the one scratch buffer, so every draw waited for the one before it
/// and for its clamp, twice. Batches cannot take them: a batch clamps
/// ahead, at its first execution, and lives on through copies, the title's
/// waits for memory values and dispatches it has not waited for, after
/// which in-place records may be others (`VICTORY_PORT_CONSTANTS_ORDER_ALONE=0`
/// lost palms, run pop-15).
///
/// A run is what [`clamp_lean`] knows: from the clamp of an in-place
/// execution on, while nothing is recorded that may write memory or wait
/// for other work (only the executions, draws whose shaders store nothing,
/// and state setting; anything else, a new host list included, ends it),
/// the next in-place execution's record is what it was at that clamp, after
/// its full wait. So the first execution of a run records the pass (the
/// same wait first), and each one after it until the run ends adds its
/// record to the pass's table ([`crate::indirect::open_run`]), at a place
/// of its own in the batches' scratch buffer, and records nothing of ours:
/// one pass and two barriers for a run where each execution had a pass and
/// four. A record that cannot join (a count buffer, more than one record,
/// a table full at 256, another buffer) opens a run or is clamped alone, as
/// before. Every record comes out as its clamp alone made it, and the
/// list's budget is charged in the same order (the pass is one group that
/// charges its jobs in the order they came, one job each).
fn clamp_run() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::toggled!("VICTORY_CLAMP_RUN");
        if !on {
            tracing::info!("in-place indirect executions are clamped one by one (VICTORY_CLAMP_RUN=0)");
        }
        on
    })
}

/// The run opened last ([`clamp_run`]).
struct Run {
    table: crate::indirect::batch::Table,
    scratch: ID3D12Resource,
    /// Its host list (the address).
    list: usize,
    /// Its host copy (the number).
    copy: u64,
}

/// Since the last line: indirect executions with arguments in place, those
/// clamped alone for it, and the 1 MiB ranges they came from (diagnostics).
static IN_PLACE_INDIRECT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static IN_PLACE_RANGES: std::sync::Mutex<std::collections::BTreeMap<u64, [u64; 3]>> = std::sync::Mutex::new(std::collections::BTreeMap::new());

/// An indirect execution of `kind` with its arguments at `arguments` in place.
fn in_place_indirect(arguments: u64, kind: u32) {
    IN_PLACE_INDIRECT[0].fetch_add(1, Ordering::Relaxed);
    IN_PLACE_INDIRECT[1].fetch_add(u64::from(in_place_order()), Ordering::Relaxed);
    let slot = match kind {
        2 => 1,
        10 => 2,
        _ => 0,
    };
    // (`VICTORY_LOCKS_LIGHT=1`: in the recording thread's shard, merged by
    // the line, so threads do not take turns at one lock per execution.)
    let table = if crate::lockstat::light() { &IN_PLACE_SHARDS[in_place_shard()] } else { &IN_PLACE_RANGES };
    let mut ranges = crate::lockstat::lock(crate::lockstat::L::InPlaceRanges, table);
    ranges.entry(arguments >> 20).or_default()[slot] += 1;
}

/// [`IN_PLACE_RANGES`] split by recording thread (`VICTORY_LOCKS_LIGHT=1`).
static IN_PLACE_SHARDS: [std::sync::Mutex<std::collections::BTreeMap<u64, [u64; 3]>>; 8] =
    [const { std::sync::Mutex::new(std::collections::BTreeMap::new()) }; 8];

/// This thread's shard of [`IN_PLACE_SHARDS`]: threads in turn as they first ask.
fn in_place_shard() -> usize {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    thread_local! {
        static SHARD: usize = (NEXT.fetch_add(1, Ordering::Relaxed) % 8) as usize;
    }
    SHARD.with(|s| *s)
}

/// `into` with the counts of `from` added to it.
fn merge_ranges(into: &mut std::collections::BTreeMap<u64, [u64; 3]>, from: std::collections::BTreeMap<u64, [u64; 3]>) {
    for (mb, n) in from {
        let at = into.entry(mb).or_default();
        for (a, b) in at.iter_mut().zip(n) {
            *a += b;
        }
    }
}

#[cfg(test)]
mod in_place_shard_tests {
    use super::merge_ranges;

    #[test]
    fn shards_merge_into_the_counts_one_table_would_have() {
        let mut into = std::collections::BTreeMap::from([(1u64, [1u64, 0, 2]), (5, [0, 3, 0])]);
        let from = std::collections::BTreeMap::from([(1u64, [2u64, 1, 0]), (7, [0, 0, 4])]);
        merge_ranges(&mut into, from);
        assert_eq!(into, std::collections::BTreeMap::from([(1, [3, 1, 2]), (5, [0, 3, 0]), (7, [0, 0, 4])]));
    }
}

/// With the frame line: indirect executions with arguments in place per
/// frame over `frames`, and the ranges most of them came from.
pub(crate) fn in_place_indirect_line(frames: f64) {
    let [all, alone] = [0, 1].map(|i| IN_PLACE_INDIRECT[i].swap(0, Ordering::Relaxed));
    if all == 0 {
        return;
    }
    let mut ranges = std::mem::take(&mut *IN_PLACE_RANGES.lock().unwrap_or_else(|e| e.into_inner()));
    for shard in &IN_PLACE_SHARDS {
        merge_ranges(&mut ranges, std::mem::take(&mut *shard.lock().unwrap_or_else(|e| e.into_inner())));
    }
    let mut by: Vec<(u64, [u64; 3])> = ranges.into_iter().collect();
    by.sort_by_key(|(_, n)| std::cmp::Reverse(n.iter().sum::<u64>()));
    let top: Vec<String> = by
        .iter()
        .take(6)
        .map(|(mb, n)| format!("{:#x}+1MiB: {:.0} draws {:.0} dispatches {:.0} mesh", mb << 20, n[0] as f64 / frames, n[1] as f64 / frames, n[2] as f64 / frames))
        .collect();
    let lean = crate::indirect::LEAN_CLAMPS.swap(0, Ordering::Relaxed);
    let [runs, joined] = [0, 1].map(|i| crate::indirect::RUNS[i].swap(0, Ordering::Relaxed));
    tracing::info!(
        "renderer port 1: indirect executions with arguments or count in place per frame: {:.0}, of them {:.0} clamped after every shader write before them (VICTORY_PORT_CONSTANTS_ORDER), {:.0} with no wait of their own before the clamp (VICTORY_CLAMP_LEAN), {:.1} run passes and {:.0} executions that read a run's record with no pass of their own (VICTORY_CLAMP_RUN); from {} ranges of 1 MiB, the busiest: {}",
        all as f64 / frames,
        alone as f64 / frames,
        lean as f64 / frames,
        runs as f64 / frames,
        joined as f64 / frames,
        by.len(),
        top.join("; ")
    );
    run_open_line(frames);
}

/// `VICTORY_CLAMP_LEAD_QUIET=1`: a run's or a batch's clamp pass
/// ([`clamp_run`], [`batches`]) leaves out its wait for every shader write
/// before it when one was recorded in the same recording of the host list
/// (a title barrier) with nothing since that may write (a dispatch, a draw
/// that writes, a copy, clear or memory write, anything that waits for
/// other work) and no other clamp pass (each writes the list's budget,
/// which the next pass reads). The scratch buffer's own state change stays.
/// Off by default.
pub(crate) fn clamp_lead_quiet() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_CLAMP_LEAD_QUIET");
        if on {
            tracing::info!("clamp passes leave out their wait before them when a full wait came since the last write and the last pass (VICTORY_CLAMP_LEAD_QUIET=1)");
        }
        on
    })
}

/// `VICTORY_RUN_THROUGH_TEXTURE_BARRIERS=1`: a title barrier made only of
/// transitions of textures with memory of their own (not placed in a heap,
/// nor in memory the title maps itself, nor placed views; no buffer, no
/// aliasing or unordered access barrier, and no wait for buffers added)
/// waits for nothing the indirect arguments are in: a run of clamped
/// records (or a lean clamp) stays open across it
/// ([`State::synced_textures_only`]). Off by default.
pub(crate) fn run_through_texture_barriers() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_RUN_THROUGH_TEXTURE_BARRIERS");
        if on {
            tracing::info!("runs of clamped records stay open across title barriers of textures alone (VICTORY_RUN_THROUGH_TEXTURE_BARRIERS=1)");
        }
        on
    })
}

/// `VICTORY_RUN_THROUGH_QUIET_SYNCS=1`: a title barrier or pipeline sync
/// recorded while a run of clamped records (or a lean clamp) is open, with
/// nothing that writes recorded since its pass (no dispatch, no draw that
/// writes buffers or textures, no copy, clear, resolve or memory write:
/// each of those ends the run or marks it), leaves the run open. Off by
/// default.
///
/// The pass waited for every shader write before it, so the records it
/// clamped are what the memory holds then. Until something writes again in
/// the list, a barrier has no earlier write to make visible: the records
/// an execution after it would read are the ones the pass clamped. A wait
/// for a memory value cuts the list (a new host list: a new run), and
/// other queues and the CPU are ordered with this one only between lists.
/// What [`run_through_texture_barriers`] does for barriers of textures
/// alone, for any barrier that comes when nothing wrote. Each run kept
/// open is a clamp pass less (a wait for every shader write, a dispatch,
/// and the scratch buffer's change, about 10 microseconds of the card's
/// each in the open world: 2.4 ms a frame for 237 passes, run w2-base).
pub(crate) fn run_through_quiet_syncs() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_RUN_THROUGH_QUIET_SYNCS");
        if on {
            tracing::info!("runs of clamped records stay open across title barriers and syncs when nothing wrote since their pass (VICTORY_RUN_THROUGH_QUIET_SYNCS=1)");
        }
        on
    })
}

/// Why a run's pass was opened ([`RUN_OPENED`]): the first in its host
/// list, or what ended the run before it.
const RUN_FRESH: u8 = 0;
/// A compute dispatch (it may write the arguments).
const RUN_DISPATCH: u8 = 1;
/// A draw whose shaders store to buffers (or a light probe).
const RUN_STORE: u8 = 2;
/// A buffer copy, or anything else that may write memory or wait for
/// other work.
const RUN_COPY: u8 = 3;
/// A title barrier or pipeline sync after something wrote.
const RUN_SYNC: u8 = 4;
/// A title barrier or pipeline sync with nothing written since the pass:
/// what [`run_through_quiet_syncs`] keeps the run open across.
const RUN_SYNC_QUIET: u8 = 5;
/// A clamp alone or a batch's draw in between.
const RUN_ALONE: u8 = 6;
/// The run's table was full, or the record is in another copy.
const RUN_OTHER: u8 = 7;

/// Since the last frame line: run passes by why they were opened
/// ([`RUN_FRESH`] ...), and title barriers and syncs a run stayed open
/// across ([`run_through_quiet_syncs`]).
static RUN_OPENED: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
static RUN_THROUGH_SYNCS: AtomicU64 = AtomicU64::new(0);

/// With the frame line: [`RUN_OPENED`] per frame over `frames`.
fn run_open_line(frames: f64) {
    let n: [f64; 8] = std::array::from_fn(|i| RUN_OPENED[i].swap(0, Ordering::Relaxed) as f64 / frames);
    let kept = RUN_THROUGH_SYNCS.swap(0, Ordering::Relaxed) as f64 / frames;
    if n.iter().sum::<f64>() + kept == 0.0 {
        return;
    }
    tracing::info!(
        "clamp run passes opened per frame, by what ended the run before: {:.1} first in their host list, {:.1} a dispatch, {:.1} a draw that stores to buffers, {:.1} a copy or other write or wait, {:.1} a title barrier or sync after a write, {:.1} a title barrier or sync with nothing written since the pass, {:.1} a clamp alone or batch between, {:.1} a full table or another copy; {:.1} title barriers or syncs a run stayed open across (VICTORY_RUN_THROUGH_QUIET_SYNCS: {})",
        n[0],
        n[1],
        n[2],
        n[3],
        n[4],
        n[5],
        n[6],
        n[7],
        kept,
        if run_through_quiet_syncs() { "on" } else { "off" },
    );
}

/// [`State::since_wait`]: a draw whose shaders write.
const DREW: u8 = 1;
/// [`State::since_wait`]: a copy, clear, resolve, memory write, a wait for
/// other work, or a recording begun (what came before it is not known).
const OTHER_WRITE: u8 = 2;

/// The enhanced wait before a clamp pass for what may have written since
/// the last full wait ([`State::since_wait`]): compute dispatches alone,
/// shaders of every stage, or anything.
fn lead_for(since_wait: u8) -> crate::indirect::Lead {
    use crate::indirect::Lead;
    if since_wait & OTHER_WRITE != 0 {
        Lead::Everything
    } else if since_wait & DREW != 0 {
        Lead::Shading
    } else {
        Lead::Compute
    }
}

/// Since the last frame line: clamp passes recorded with no wait before
/// them ([`clamp_lead_quiet`]); title barriers of textures alone that left
/// runs open ([`run_through_texture_barriers`]), and of them those that
/// found a run (or a lean clamp) open; transitions back to common left out
/// as lists closed (`crate::host`'s `VICTORY_CLOSE_NO_COMMON`); clamp passes
/// whose wait before them was an enhanced barrier narrower than every
/// shader write (`crate::indirect::enhanced_leads`); submissions split
/// because they named a list twice (`VICTORY_CLOSE_NO_COMMON`).
pub(crate) static CARD_CUTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// With the frame line: [`CARD_CUTS`] per frame over `frames`. Nothing
/// while none of their switches is on.
pub(crate) fn card_cut_line(frames: f64) {
    let [quiet, through, kept, close, enhanced, split] = std::array::from_fn(|i| CARD_CUTS[i].swap(0, Ordering::Relaxed));
    let [after, before] = std::array::from_fn(|i| crate::indirect::SCRATCH_ENHANCED[i].swap(0, Ordering::Relaxed));
    if crate::indirect::enhanced_scratch() {
        tracing::info!(
            "clamp scratch state changes as enhanced buffer barriers per frame (VICTORY_CLAMP_SCRATCH_ENHANCED=1): {:.1} after clamp passes (compute alone waited for, draws in flight not drained), {:.1} before them",
            after as f64 / frames,
            before as f64 / frames,
        );
    }
    if !(clamp_lead_quiet() || run_through_texture_barriers() || crate::host::close_no_common() || crate::indirect::enhanced_leads()) {
        return;
    }
    tracing::info!(
        "card barriers saved per frame: {:.1} clamp passes with no wait before them (VICTORY_CLAMP_LEAD_QUIET), {:.1} title barriers of textures alone gone through ({:.1} with a run kept open; VICTORY_RUN_THROUGH_TEXTURE_BARRIERS), {:.1} transitions back to common left out at close ({:.2} submissions split for a list named twice; VICTORY_CLOSE_NO_COMMON), {:.1} clamp passes after a narrower enhanced wait (VICTORY_CLAMP_ENHANCED)",
        quiet as f64 / frames,
        through as f64 / frames,
        kept as f64 / frames,
        close as f64 / frames,
        split as f64 / frames,
        enhanced as f64 / frames,
    );
}

/// Whether indirect executions of one record are clamped in batches
/// (`crate::indirect::batch`; `VICTORY_INDIRECT_BATCH=0`: each on its own,
/// or in windows ([`windows`])).
///
/// A frame of gameplay has 4,809 indirect executions (a capture: 3,523 mesh
/// draws, 948 dispatches, 338 draws), and with the windows still 2,355
/// clamps: each a dispatch between two full waits, with the scratch buffer
/// moved twice. The replayed frame's 84.6 ms are 75.3 ms with the clamps in
/// 133 passes, and 77.7 ms in the 980 of this.
///
/// A batch is opened by the first execution after a point where arguments
/// may have changed, and all executions up to the next such point read
/// theirs from it, each exactly the record it asks for (windows guess which
/// are next, and clamp what they do not know). Arguments in buffers change
/// by dispatches and by draws whose shaders store to buffers; those end the
/// batch, so the record an execution reads is clamped after all that was
/// recorded before it, and the pass waits for all of it, exactly as the
/// clamp of its own did. Between two executions of a batch is no wait of
/// ours: there is nothing between them to wait for but draws that store to
/// no buffer.
///
/// `VICTORY_INDIRECT_BATCH=2`: a dispatch does not end the batch before the
/// title waits for it (a barrier, or a pipeline sync) or draws: what a
/// dispatch writes is not there for a later command without a wait, and
/// dispatches the title runs side by side (its tile classes, up to 92 at a
/// time) are not held up by waits of ours. Off: whether the title has ways
/// to wait that do not pass through its lists' methods is not known.
///
/// `VICTORY_INDIRECT_BATCH=4`: a batch ends at a dispatch or draw whose
/// shaders store to buffers only if some store of its code could land
/// outside the views its bind declares ([`stores_declared`]: by address,
/// scalar stores, code not known, views picked from the heap unless
/// [`heap_reads_declared`], a view not at a fixed place of a table entry of
/// unordered access or around a root view, a table its bind did not go
/// through ([`State::views_untold`]), the structure builder). Past the
/// others it stays open, and a record is read from it unless a range
/// declared written by a shader bound since the batch's pass touches the
/// record ([`HostList::shaders_wrote_since`]): then it is clamped in a new
/// batch, behind that shader. A list is told of every buffer view a storing
/// shader gets for unordered access at each bind of it (tables with such a
/// view are gone through at every bind, root views are declared at every
/// bind: `crate::shadow::Shadow::shader_writes`), so the ranges kept since a
/// pass are those of the shaders recorded behind it: a record outside them
/// is as the pass read it. Copies end the batch in every setting, as before;
/// so does a title barrier or sync only where a record's own address does
/// not decide (0, 1, 2). The line `indirect clamps per frame` says the
/// clamp passes, the batches and what ended them.
///
/// From ProjectLeonida/mandy 6b4a4fe612 (LEONIDA_INDIRECT_BATCH=4; after
/// bfd6e580f's level 3, by what was declared since the list's reset). There,
/// standing at the waterside save on an RTX 4060 Ti, 1,150 batch passes a
/// frame with 1, 900 to 1,000 with 4 (780 to 840 ended by programs that pick
/// views from the heap), and with [`heap_reads_declared`] (3bf15b5e0) 175 to
/// 186: the card -3.67 +-0.43 ms a frame, the frame's median -2.11 +-0.69.
fn batches() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_INDIRECT_BATCH").as_deref() {
        Ok("0") => 0,
        Ok("2") => 2,
        Ok("4") => 4,
        _ => 1,
    })
}

/// Whether lists keep what their shaders may write since their open batch's
/// pass ([`HostList::shaders_write`]): with `VICTORY_INDIRECT_BATCH=4`.
pub(crate) fn batch_spans() -> bool {
    batches() == 4
}

/// Whether a program that picks buffer views from the heap by an index it
/// computes keeps a batch of indirect records open past it when every store
/// it makes goes through views its bind declares ([`stores_declared`],
/// `VICTORY_INDIRECT_BATCH=4`): `VICTORY_BATCH_HEAP_READS=1` (off by
/// default: any such program ends the batch). `crate::pipeline::stores_bound`
/// already says no of every store through a view it did not find at a fixed
/// place of a table or around a root view, a view picked from the heap among
/// them, so what the extra rule leaves out is only programs that read
/// through such views (upstream the 934 `CS_RaytracingResolve` dispatches a
/// frame, whose material data is bindless, each of which ended the batch the
/// next one read its record from).
///
/// From ProjectLeonida/mandy de4e4dc6d and 3bf15b5e0
/// (LEONIDA_BATCH_HEAP_READS, on there: 928 batch passes a frame become 175
/// to 186, 8 of them ended for stores not declared; the card -3.67 +-0.43
/// ms a frame, the frame's median -2.11 +-0.69, RTX 4060 Ti 16 GB).
fn heap_reads_declared() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_BATCH_HEAP_READS"))
}

/// Why [`stores_declared`] said no ([`BATCH_UNDECLARED`]).
const UNDECLARED_BUILDER: usize = 0;
const UNDECLARED_ADDRESS: usize = 1;
const UNDECLARED_PAST_VIEWS: usize = 2;
const UNDECLARED_HEAP: usize = 3;
const UNDECLARED_UNBOUND: usize = 4;
const UNDECLARED_UNTOLD: usize = 5;

/// Whether all that the shaders of `p` can store to buffers goes through
/// views bound to it, which a list is told of at every bind
/// (`crate::shadow::Shadow::shader_writes`): no stage that stores does so
/// otherwise than through a buffer view
/// (`crate::pipeline::Translated::stores_past_views`) or picks its views
/// from the heap by a number it computes (unless [`heap_reads_declared`]:
/// what it writes through one of those is declared nowhere), and every
/// store of every stage goes through a table entry or root view that the
/// bind declares (`crate::pipeline::stores_bound`: not a view picked per
/// lane, at an offset the program computes or past the first of a range; no
/// until a thread of its own has looked). `builder`: it is the structure
/// builder's, whose stores are not declared while it is quarantined. `Err`:
/// why not ([`UNDECLARED_BUILDER`] and the others). From
/// ProjectLeonida/mandy 6b4a4fe612 and de4e4dc6d (`stores_declared`).
fn stores_declared(p: &HostPipeline, builder: bool) -> Result<(), usize> {
    if builder {
        return Err(UNDECLARED_BUILDER);
    }
    let heap_reads = heap_reads_declared();
    for stage in &p.stages {
        let t = stage.translated();
        if !t.stores {
            continue;
        }
        if t.stores_by_address {
            return Err(UNDECLARED_ADDRESS);
        }
        if t.stores_past_views {
            return Err(UNDECLARED_PAST_VIEWS);
        }
        if !heap_reads && t.host.root_srvs.contains(&victory_shader::emit::SLOT_STRIDES) {
            return Err(UNDECLARED_HEAP);
        }
        if !crate::pipeline::stores_bound(&stage.shader, t) {
            return Err(UNDECLARED_UNBOUND);
        }
    }
    Ok(())
}

/// Since the last line ([`batch_why_line`]): batch passes opened; batches
/// ended by a shader that stores (0, 1, and 2 at the title's next wait or
/// draw: [`BATCH_SYNC`], [`BATCH_DRAW`]), by one whose stores are not all
/// declared (4), by a copy, for a record declared written since the pass
/// (4), for a full table or another source; executions read from an open
/// batch; ended at a title wait after shaders that store (0, 1, 2), at a new
/// host list, at a draw after dispatches (2), for arguments read in place
/// and in order; records clamped alone or in windows.
static BATCH_WHY: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
const BATCH_OPENED: usize = 0;
const BATCH_STORED: usize = 1;
const BATCH_UNDECLARED_ALL: usize = 2;
const BATCH_COPIED: usize = 3;
const BATCH_WRITTEN: usize = 4;
const BATCH_FULL: usize = 5;
const BATCH_READ: usize = 6;
const BATCH_SYNC: usize = 7;
const BATCH_LIST: usize = 8;
const BATCH_DRAW: usize = 9;
const BATCH_IN_PLACE: usize = 10;
const BATCH_ALONE: usize = 11;

/// Batches ended for stores not all declared, by why ([`stores_declared`]).
static BATCH_UNDECLARED: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

fn batch_count(what: usize) {
    BATCH_WHY[what].fetch_add(1, Ordering::Relaxed);
}

/// The line of indirect clamps, every second (with batches on): clamp
/// passes per frame, batch passes, what ended batches and how many
/// executions read from an open one ([`BATCH_WHY`]), and with
/// `VICTORY_INDIRECT_BATCH=4` the shaders looked at by
/// `crate::pipeline::stores_bound`.
pub(crate) fn batch_why_line(frames: f64) {
    let n = BATCH_WHY.each_ref().map(|a| a.swap(0, Ordering::Relaxed) as f64 / frames);
    let u = BATCH_UNDECLARED.each_ref().map(|a| a.swap(0, Ordering::Relaxed) as f64 / frames);
    let said = crate::pipeline::BOUND_SAID.each_ref().map(|a| a.swap(0, Ordering::Relaxed));
    if batches() == 0 || n.iter().all(|&v| v == 0.0) {
        return;
    }
    tracing::info!(
        "indirect clamps per frame (VICTORY_INDIRECT_BATCH={}, VICTORY_BATCH_HEAP_READS={}): {:.0} clamp passes ({:.0} batch passes, \
         {:.0} alone or in windows), {:.0} executions read from an open batch; batches ended by a storing shader {:.0}, by one whose \
         stores are not all declared {:.0} (builder {:.0}, by address {:.0}, scalar stores or code not known {:.0}, views picked from \
         the heap {:.0}, a view not declared at its bind or not looked at yet {:.0}, a table its bind did not go through {:.0}), by a \
         copy {:.0}, for a record declared written since the pass {:.0}, for a full table or another source {:.0}, at a title wait \
         after stores {:.0}, at a draw after dispatches {:.0}, at a new host list {:.0}, for arguments in place and in order {:.0}; \
         shaders looked at since: {} store through bound views alone, {} not",
        batches(),
        u8::from(heap_reads_declared()),
        n[BATCH_OPENED] + n[BATCH_ALONE],
        n[BATCH_OPENED],
        n[BATCH_ALONE],
        n[BATCH_READ],
        n[BATCH_STORED],
        n[BATCH_UNDECLARED_ALL],
        u[UNDECLARED_BUILDER],
        u[UNDECLARED_ADDRESS],
        u[UNDECLARED_PAST_VIEWS],
        u[UNDECLARED_HEAP],
        u[UNDECLARED_UNBOUND],
        u[UNDECLARED_UNTOLD],
        n[BATCH_COPIED],
        n[BATCH_WRITTEN],
        n[BATCH_FULL],
        n[BATCH_SYNC],
        n[BATCH_DRAW],
        n[BATCH_LIST],
        n[BATCH_IN_PLACE],
        said[0],
        said[1],
    );
}

/// Whether a full wait of the title's (a barrier on buffers, a pipeline
/// sync or barrier group) is left out when nothing that writes was recorded
/// in the host list since the last one (`VICTORY_QUIET_WAITS=1`; off by
/// default). From trustno1-coder/VIctory-NVIDIA ccf92026aa (101Leafy), for
/// the title's own waits only: the waits that open our clamp passes stay.
///
/// The title waits after each of its compute passes, often two or three
/// times in a row with nothing between, each a drain of the card. What
/// writes: dispatches, draws whose shaders store to buffers or textures,
/// copies, clears, resolves and memory writes. Draws that only write render
/// targets and depth are not waited for by these. The first wait in each
/// host list is always kept.
fn quiet_waits() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUIET_WAITS").is_some_and(|v| v == "1"))
}

/// The records clamped by the pass opened last ([`batches`]).
struct Batch {
    table: crate::indirect::batch::Table,
    scratch: ID3D12Resource,
    /// Dispatches since, which may have written arguments
    /// (`VICTORY_INDIRECT_BATCH=2`; with 4, shaders whose stores are all
    /// declared).
    wrote: bool,
}

/// The host copies arguments were read from last: what a batch opens with,
/// as the executions after the first may read theirs from another one.
static ARGUMENT_COPIES: std::sync::Mutex<Vec<std::sync::Weak<crate::shadow::Shadow>>> = std::sync::Mutex::new(Vec::new());

/// [`ARGUMENT_COPIES`] that live, and `first` put in front of them.
fn argument_copies(first: &std::sync::Arc<crate::shadow::Shadow>) -> Vec<(u64, ID3D12Resource)> {
    let mut copies = crate::lockstat::lock(crate::lockstat::L::ArgumentCopies, &ARGUMENT_COPIES);
    let live: Vec<_> = copies.iter().filter_map(std::sync::Weak::upgrade).filter(|s| s.id() != first.id()).collect();
    *copies = std::iter::once(first)
        .chain(&live)
        .take(crate::indirect::batch::SOURCES)
        .map(std::sync::Arc::downgrade)
        .collect();
    live.iter().map(|s| (s.id(), s.buffer.clone())).collect()
}

/// A shader resource view a list brought up to date ([`readable`]): its
/// record words, the depth target the draw tested then, the list's
/// [`HostList::write_epoch`] then, and whether the view showed that target.
/// While the record and the epoch are the same, [`readable`] of it again
/// does nothing new. (After RAZDA4A-XEN 491bbc738 `SrvReadableCache`,
/// GPL-3.0-or-later.)
#[derive(Clone, Copy, Default)]
struct SrvReadable {
    words: [u32; 3],
    tested: usize,
    epoch: u64,
    depth: bool,
    /// What [`readable`] answered.
    settled: bool,
}

/// What one title list has set, and what its host list was last given.
#[derive(Default)]
pub(crate) struct State {
    pipeline: usize,
    /// `OMSetSampleMaskX`'s mask when it leaves samples out (`None`: all).
    /// A list's Reset returns it to `None` ([`State::reset`] starts from the
    /// default). From trustno1-coder/VIctory-NVIDIA 0938dd9b0.
    sample_mask: Option<u64>,
    /// View heap, sampler heap.
    heaps: [usize; 2],
    graphics: Vec<Root>,
    compute: Vec<Root>,
    vertex: [VertexView; 32],
    index: IndexView,
    /// Bound render target and depth resources, for their host states.
    targets: Vec<usize>,
    depth: usize,
    /// The host state the bound depth view needs ([`depth_state`]).
    depth_state: u32,
    /// The title's primitive topology (the host's may differ).
    topology: u32,
    /// What the title set that goes straight onto the host list, kept for
    /// the host list that continues this one after a cut ([`State::replay`]):
    /// whether a topology was set, the render target and depth handles, the
    /// viewports, the scissors, the blend factor and the stencil reference.
    topology_set: bool,
    target_handles: Vec<u64>,
    depth_handle: u64,
    targets_set: bool,
    /// The render target views and the depth view the host list has, once
    /// it has any ([`State::set_targets`]): per view the host texture (0:
    /// a null view) and what its descriptor says.
    host_targets: Option<(Vec<TargetKey>, Option<TargetKey>)>,
    /// The formats of the views [`State::set_targets`] bound on the host
    /// list (eight render targets, then depth): a draw's pipeline is one for
    /// them (`crate::pipeline::host_pipeline_for`, `VICTORY_TARGET_VARIANTS`).
    target_formats: crate::pipeline::host::TargetFormats,
    viewports: Vec<D3D12_VIEWPORT>,
    scissors: Vec<RECT>,
    blend: Option<[f32; 4]>,
    stencil: Option<u32>,
    depth_bounds: Option<[f32; 2]>,
    /// The indirect records clamped last, if later draws may still read
    /// them ([`windows`]).
    window: Option<Window>,
    /// The records clamped in a batch, if later executions may still read
    /// them ([`batches`]).
    batch: Option<Batch>,
    /// The last bind left a buffer view of unordered access of a storing
    /// stage's tables or root views undeclared (no table, heap or host heap
    /// for it, no view, a table too big, a root view past its declared
    /// range): what it writes there was declared nowhere
    /// (`VICTORY_INDIRECT_BATCH=4`, [`State::stores_told`]). From
    /// ProjectLeonida/mandy 6b4a4fe612.
    views_untold: bool,
    /// Nothing that writes through shaders, copies or clears was recorded
    /// in this host list since the title's last full wait ([`quiet_waits`]).
    quiet: bool,
    /// The host list (its address) in which an in-place execution was last
    /// clamped alone with nothing that may write buffers recorded since its
    /// clamp's full wait ([`clamp_lean`]); `None` once something may have.
    lean_after: Option<usize>,
    /// Why `lean_after` was last cleared ([`RUN_OPENED`]'s reasons).
    lean_why: u8,
    /// Something that writes (a draw that writes, a copy, clear, resolve or
    /// memory write) was recorded since the last run pass or lean clamp:
    /// a title barrier after it may make writes visible
    /// ([`run_through_quiet_syncs`]).
    pass_wrote: bool,
    /// The run opened last ([`clamp_run`]): later in-place executions read
    /// their records from it while `lean_after` names its host list.
    run: Option<Run>,
    /// The host list (its address) in which a wait for every shader write
    /// was recorded with nothing since that may write (a shader, copy,
    /// clear or memory write) and no clamp pass (they write the budget):
    /// the next pass may leave out its own wait before it
    /// ([`clamp_lead_quiet`]).
    lead_clean: Option<usize>,
    /// What may have written in this host list since the last full wait
    /// other than compute dispatches ([`DREW`], [`OTHER_WRITE`]): the scope
    /// of an enhanced wait before a clamp pass
    /// ([`crate::indirect::enhanced_leads`]).
    since_wait: u8,
    /// A draw of any kind was recorded since the last wait that covered
    /// shader stages (`crate::title_waits`, `VICTORY_SCOPED_WAITS=1`).
    drew_any: bool,
    /// The user data bound last, of the last stage that has some (for the
    /// report of a removed device, `crate::host::indirects`).
    #[cfg(feature = "diagnostics")]
    user: Vec<u32>,
    /// The tables the last bind made afresh for a program the stand-in for
    /// the indirect light follows (`crate::ambient`): root parameter, bytes
    /// into the view heap.
    ambient_tables: Vec<(u8, u32)>,
    /// What the host list has: pipeline, root signature, heaps.
    host_pipeline: usize,
    /// Graphics, compute.
    host_roots: [usize; 2],
    host_heaps: [usize; 2],
    host_heaps_set: bool,
    /// Tables made afresh in this list: (table, slot count, contents) → first
    /// dynamic slot.
    fresh_tables: std::collections::HashMap<(u64, u32, u64), FreshTable, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// With `VICTORY_SRV_CACHE=1` ([`crate::host::srv_cache`]): shader
    /// resource views this list brought up to date ([`readable`]), by record
    /// words, one place each of 256 ([`SrvReadable`]).
    srv_readable: Option<Box<[SrvReadable; 256]>>,
    /// With `VICTORY_TABLES_MEMO`: the table entries this list brought up
    /// to date, one place each of [`MEMO_SLOTS`] ([`EntryMemo`]).
    tables_memo: Option<Box<[MemoSlot]>>,
    /// The dynamic slots the list holds: title heap, its host heap's
    /// identity ([`crate::descriptor::host::HostHeap::id`]), first, count;
    /// given back when the list has run, is reset or released.
    dynamic: Vec<(usize, u64, u32, u32)>,
    /// The block of them the list's tables are taken from now
    /// ([`State::take_slots`]): its place in `dynamic`, and its next free
    /// slot.
    block: Option<(usize, u32)>,
    /// Root SRVs bound as one-view tables in this list: (title heap, title
    /// address; 0 for none) → dynamic slot, and the host copy the slot
    /// shows: later draws of the list bring that one up to date, whatever
    /// copy the address would find by then (`shadow.rs` `tails`).
    root_srv_slots: std::collections::HashMap<(usize, u64), RootSlot, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// Root UAVs bound as one-view tables in this list, likewise.
    root_uav_slots: std::collections::HashMap<(usize, u64), RootSlot, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// The list ran and its dynamic slots were given back.
    tables_gone: bool,
    /// This recording, for [`crate::descriptor::host::HostHeap::make_listed`]
    /// (0: it has none yet).
    recording: u64,
    /// This recording, for the host's ray-tracing structures
    /// ([`State::structures_mark`]; 0: none asked yet).
    structures_mark: u64,
    /// The host structures this recording's draws and dispatches read
    /// (`crate::dxr::query`), held as long as the state: until the list has
    /// run or is reset.
    structures_held: Vec<crate::dxr::query::Hold>,
    /// Where the bound targets were last made render targets and the depth
    /// target given its state ([`State::bind`]): the host list, its
    /// [`HostList::state_moves`] after that, and the depth state asked.
    /// While the list's tracked states have not moved since, asking again
    /// would record nothing. `None` after `set_targets` or a reset.
    targets_synced: Option<(usize, u64, u32)>,
    /// What [`State::heap_buffers`] (0) and [`State::heap_strides`] (1)
    /// gave last (`VICTORY_HEAP_TABLES_CACHE`, [`heap_tables`]).
    heap_tables: [std::cell::Cell<heap_tables::Entry>; 2],
}

/// Whether [`State::bind`] skips asking for the targets' states when the
/// list's tracked states have not moved since it last asked
/// (`VICTORY_TARGET_SYNC_CACHE=0`: asks for every draw, as before).
/// After trustno1-coder/VIctory-NVIDIA d30ce3609, keyed by the list's state
/// moves rather than by barriers, so twin copies and depth plane passes
/// recorded between draws are seen.
fn target_sync_cache() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_TARGET_SYNC_CACHE").as_deref() != Ok("0"))
}

/// The most entries a spare state's collection keeps room for
/// ([`State::take_spare`]): a list of the opening cutscene makes 12,500
/// tables, and up to 256 spares wait.
const SPARE_MOST: usize = 1024;

impl Drop for State {
    fn drop(&mut self) {
        // From ReTerryDavis/ReVIctory 925ac0a32: the heaps' lock once.
        crate::descriptor::release_dynamic_batch(&self.dynamic);
    }
}

impl State {
    /// The list's submission has run (submissions are waited for): the
    /// dynamic slots its tables were made in are given back, not kept
    /// until the title resets the list. A frame of the opening cutscene
    /// asks for 12,500 tables; held until the resets they ran the 131,072
    /// slots out, and up to 4,900 draws a frame went without their tables.
    /// shortcut: a list the title runs a second time without a reset then
    /// reads slots others may have taken (logged once).
    pub(crate) fn tables_done(&mut self) {
        if self.tables_gone && self.dynamic.is_empty() {
            return;
        }
        if self.tables_gone {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a list ran again after its descriptor tables were given back"));
        }
        // From ReTerryDavis/ReVIctory 925ac0a32: the heaps' lock once.
        crate::descriptor::release_dynamic_batch(&self.dynamic);
        self.dynamic.clear();
        self.block = None;
        self.fresh_tables.clear();
        self.recording = 0;
        self.root_srv_slots.clear();
        self.root_uav_slots.clear();
        self.tables_gone = true;
    }

    /// [`State::tables_done`], the dynamic slots moved into `out` rather
    /// than given back: a landing gives back those of all its lists at once
    /// (`VICTORY_BATCH_FREE=1`, [`crate::descriptor::batch_free`]).
    // From bymsec/victory-rx580 ed4af0b, from ITzNomadic/VIctory ce8f46eb (GPL-3)
    pub(crate) fn drain_tables(&mut self, out: &mut Vec<(usize, u64, u32, u32)>) {
        if self.tables_gone && self.dynamic.is_empty() {
            return;
        }
        if self.tables_gone {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a list ran again after its descriptor tables were given back"));
        }
        out.append(&mut self.dynamic);
        self.block = None;
        self.fresh_tables.clear();
        self.recording = 0;
        self.root_srv_slots.clear();
        self.root_uav_slots.clear();
        self.tables_gone = true;
    }

    /// `n` consecutive dynamic slots of `host` (the host heap of the title
    /// heap at `heap`) for a table of this list, held with its others. With
    /// [`table_block`]: the next ones of the list's block, else the first of
    /// a new block (what of it is free; the old block's unused end is given
    /// back). Taken table by table from the whole heap and given back list by
    /// list, in whatever order the lists ran, the slots lay in pieces:
    /// vilocity saw 45,000 of 262,144 free and tables of 130 to 258 refused
    /// (issue 23). Blocks are given back whole.
    // From voidopcode/vilocity d52fdcb5f (issue 23)
    pub(crate) fn take_slots(&mut self, heap: usize, host: &crate::descriptor::host::HostHeap, n: u32) -> Option<u32> {
        if let Some((i, next)) = self.block {
            let (h, id, first, len) = self.dynamic[i];
            if (h, id) == (heap, host.id()) {
                if next + n <= first + len {
                    self.block = Some((i, next + n));
                    return Some(next);
                }
                if next < first + len {
                    host.release(next, first + len - next);
                    self.dynamic[i].3 = next - first;
                }
            }
            // (A block of another heap is given back whole with the list's slots.)
            self.block = None;
        }
        let want = table_block().max(n);
        let (first, len) = host.dynamic_run(n, want)?;
        if len > n {
            self.block = Some((self.dynamic.len(), first + n));
        }
        self.dynamic.push((heap, host.id(), first, len));
        Some(first)
    }

    /// The list is closed: no table is taken any more, and its block's
    /// unused end is given back.
    pub(crate) fn closed(&mut self) {
        if let Some((i, next)) = self.block.take() {
            let (heap, id, first, len) = &mut self.dynamic[i];
            if next < *first + *len {
                crate::descriptor::release_dynamic(*heap, *id, next, *first + *len - next);
                *len = next - *first;
            }
        }
    }
}

/// Dynamic slots a list takes at a time for its descriptor tables
/// ([`State::take_slots`]): `VICTORY_TABLE_BLOCK` (0, the default: each
/// table its own run, as before; vilocity takes 1024).
pub(crate) fn table_block() -> u32 {
    static BLOCK: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *BLOCK.get_or_init(|| std::env::var("VICTORY_TABLE_BLOCK").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// An experiment on the title's scissor rectangles (`VICTORY_SCISSOR_TEST=full`):
/// they are all widened to the whole target. The title's room at
/// the start of the prologue lost its walls in five runs of seven, and in
/// those runs the player's body and the world outside were cut by one
/// rectangle around the window (run 85, frame 2046): one run with this on
/// says whether the walls are drawn and cut away by such a rectangle, or
/// not drawn at all. Off by default: a rectangle the title sets is part of
/// its picture.
fn scissor_test() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SCISSOR_TEST").as_deref() == Ok("full"))
}

/// An experiment on mesh draws (`VICTORY_MESH_TEST`): 1 for `skip` (none
/// is issued), 2 for `scissor` (each runs its shaders but rasterises one
/// pixel), 0 otherwise. It tells a card hung by a mesh shader from one hung
/// by what the shader's triangles cover.
fn mesh_test() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_MESH_TEST").as_deref() {
        Ok("skip") => 1,
        Ok("scissor") => 2,
        _ => 0,
    })
}

/// `VICTORY_MESH_TEST=keep:<hex digits>[:<hex digits>]`: only the mesh
/// draws whose mesh shader's hash ends in one of the first digits (and
/// whose digit before it is one of the second, if given) are issued: a
/// search for the shaders that stop the card.
fn mesh_kept(pipeline: usize) -> bool {
    static KEEP: std::sync::OnceLock<Option<(String, String)>> = std::sync::OnceLock::new();
    let Some((last, before)) = KEEP.get_or_init(|| {
        let value = std::env::var("VICTORY_MESH_TEST").ok()?;
        let mut parts = value.strip_prefix("keep:")?.split(':');
        Some((parts.next()?.to_owned(), parts.next().unwrap_or("").to_owned()))
    }) else {
        return true;
    };
    let Some(p) = crate::pipeline::host_pipeline(pipeline as This) else {
        return true;
    };
    let Some(at) = p.name.find("mesh ") else {
        return true;
    };
    let hash = p.name[at + 5..].as_bytes();
    if hash.len() < 16 {
        return true;
    }
    last.as_bytes().contains(&hash[15]) && (before.is_empty() || before.as_bytes().contains(&hash[14]))
}

/// Draws recorded on the host GPU since the last frame line.
static DRAWN: AtomicU64 = AtomicU64::new(0);

/// Draws run on the host so far.
pub(crate) fn drawn() -> u64 {
    DRAWN.load(Ordering::Relaxed)
}

/// The draws traced since the last present (diagnostics builds, with
/// debug logging for this module): logged when the frame comes out black.
#[cfg(feature = "diagnostics")]
static FRAME: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The draws traced since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn take_frame() -> Vec<String> {
    std::mem::take(&mut *FRAME.lock().unwrap_or_else(|e| e.into_inner()))
}

/// The draws dropped since [`take_dropped`].
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn dropped_now() -> u64 {
    DROPPED.load(Ordering::Relaxed)
}

/// Draws, mesh dispatches and dispatches recorded but not run on the host
/// (no host pipeline) since the last call.
pub(crate) fn take_dropped() -> u64 {
    DROPPED.swap(0, Ordering::Relaxed)
}
/// A root SRV's dynamic slot in a list, and the host copy it shows.
type RootSlot = (u32, Option<std::sync::Arc<crate::shadow::Shadow>>);

/// Buffer views of the heap whose slot showed another host buffer than
/// the copy the pass brought up to date for them, since the start
/// (diagnostics; for the memory line). It stays 0 while the pass and the
/// slots agree; with `VICTORY_VIEW_EXTENT=0` it counts the views that were
/// read stale.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_VIEWS_ELSEWHERE: AtomicU64 = AtomicU64::new(0);
/// Passes over the view heap's buffer views for shaders that pick them by
/// index ([`State::heap_buffers`]), and the microseconds they took.
pub(crate) static HEAP_BUFFER_PASSES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_BUFFER_MICROS: AtomicU64 = AtomicU64::new(0);
/// Of the passes, nanoseconds since the last frame line: looking at slots,
/// the spans and refreshes of their copies, the texture side.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_SPLIT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Passes after which every buffer slot of the heap was looked at again.
const HEAP_ROUND: u64 = 16;

/// Whether the slots looked at again for no write are a part of them at
/// every pass, each slot at every sixteenth (`VICTORY_HEAP_SPREAD=0`: all of
/// them at every sixteenth pass, as before).
///
/// All at once was some 115 ms on a thread that records the frame, every
/// sixteenth frame (72,000 slots; run record-1: 11 ms a pass in the lines
/// without such a pass, 22 in those of ten frames with one). A slot is
/// looked at as often as before.
fn heap_spread() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SPREAD").is_none_or(|v| v != "0"))
}

/// The host copy and range the buffer view of each of a heap's slots reads
/// ([`State::heap_buffers`]), by slot.
/// The slots with a range packed together, so that a pass goes over those
/// alone (after trustno1-coder/VIctory-NVIDIA bf8f3dc0b).
struct HeapRanges<T> {
    /// Per slot, where its range is in `dense` (`u32::MAX`: none).
    index: Vec<u32>,
    /// The slots with a range, and the range.
    dense: Vec<(u32, (T, u64, u64))>,
}

impl<T> Default for HeapRanges<T> {
    fn default() -> Self {
        Self { index: Vec::new(), dense: Vec::new() }
    }
}

/// Whether the heap buffer pass runs once a frame for each view heap a list
/// binds, not once for all of them, and a list holds each heap's table of
/// strides by its own key (`VICTORY_SWEEP_PER_HEAP=1`, from codec-d/cool_fox
/// c64fc9b4; off by default).
fn sweep_per_heap() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SWEEP_PER_HEAP").is_some_and(|v| v == "1"))
}

/// What the heap buffer pass keeps of a view heap, on the heap
/// ([`crate::descriptor::host::HostHeap`]), so that a heap made where one was
/// let go starts afresh (codec-d/cool_fox c64fc9b4).
pub(crate) struct BufferSweep {
    passes: u64,
    ranges: SweepState<crate::shadow::Shadow>,
    // Last refresh frame and covered interval for throttled, unwatched copies.
    unwatched: std::collections::HashMap<u64, (u64, u64, u64)>,
    /// The host copies the last pass found, to size the next one's map.
    last_spans: usize,
}

impl Default for BufferSweep {
    fn default() -> Self {
        Self { passes: 0, ranges: SweepState::new(index_heap_spans()), unwatched: Default::default(), last_spans: 0 }
    }
}

/// The parts of a round ([`HEAP_ROUND`]).
const PARTS: usize = HEAP_ROUND as usize;

/// A copy and the span of it that ranges cover.
type Span<T> = (std::sync::Arc<T>, u64, u64);

/// A copy's address, as [`crate::host::ByCopy`] wants it.
fn copy_key<T>(copy: &std::sync::Arc<T>) -> usize {
    std::sync::Arc::as_ptr(copy) as usize
}

mod heap_sweep;
mod heap_tables;
#[cfg(test)]
mod heap_sweep_tests;
mod state_dedup;

/// Whether unchanged fixed-function state calls are skipped
/// (`VICTORY_STATE_DEDUP`, [`state_dedup`]).
pub(crate) fn state_dedup() -> bool {
    state_dedup::on()
}

/// Those calls skipped and looked at since the last call.
pub(crate) fn state_dedup_take() -> [u64; 2] {
    state_dedup::take()
}

/// Whether a state call of the title is skipped: `same` (it sets what the
/// host list has) with `VICTORY_STATE_DEDUP` on; counted.
fn state_unchanged(same: impl FnOnce() -> bool) -> bool {
    if !state_dedup::on() {
        return false;
    }
    let skip = same();
    state_dedup::count(skip);
    skip
}

/// Whether each host copy's span over a heap's buffer views is kept up to
/// date as its slots change (`heap_sweep::IndexedSweep`), instead of made
/// again from every slot's range at every pass. Same spans
/// (`heap_sweep_tests`). Upstream, by turns standing: the frame's median
/// -1.6 ms on an RTX 4060 Ti, -4.8 ms walking on an RX 6800 (Series X).
/// On unless `VICTORY_INDEX_HEAP_SPANS=0`. From ProjectLeonida/mandy
/// d367675c7 (on in its launcher).
fn index_heap_spans() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDEX_HEAP_SPANS").is_none_or(|v| v != "0"))
}

/// The ranges a heap's slots show, kept as every slot's ([`HeapRanges`]) or
/// with each copy's span kept up to date ([`index_heap_spans`]). From
/// ProjectLeonida/mandy d367675c7.
enum SweepState<T> {
    Legacy(HeapRanges<std::sync::Arc<T>>),
    Indexed(heap_sweep::IndexedSweep<T>),
}

impl<T> SweepState<T> {
    fn new(indexed: bool) -> Self {
        if indexed { Self::Indexed(Default::default()) } else { Self::Legacy(Default::default()) }
    }

    fn clear(&mut self) {
        match self {
            Self::Legacy(sweep) => sweep.clear(),
            Self::Indexed(sweep) => sweep.clear(),
        }
    }

    /// The slots of part `part` are looked at again in this pass: those not
    /// set again before [`SweepState::snapshot`] show nothing.
    fn forget_part(&mut self, part: u32) {
        match self {
            Self::Legacy(sweep) => sweep.forget_part(part, PARTS as u32),
            Self::Indexed(sweep) => sweep.forget_part(part),
        }
    }

    fn set(&mut self, slot: u32, range: Option<Span<T>>) {
        match self {
            Self::Legacy(sweep) => sweep.set(slot, range),
            Self::Indexed(sweep) => sweep.set(slot, range),
        }
    }

    /// Per copy, the span its slots' ranges cover. `capacity`: copies
    /// expected (the last pass's).
    fn snapshot(&mut self, capacity: usize) -> SweepSnapshot<'_, T> {
        match self {
            Self::Legacy(sweep) => {
                let mut spans: crate::host::ByCopy<Span<T>> =
                    std::collections::HashMap::with_capacity_and_hasher(capacity, Default::default());
                let mut views = 0u32;
                for (copy, from, to) in sweep.ranges() {
                    views += 1;
                    let span = spans.entry(copy_key(copy)).or_insert_with(|| (copy.clone(), *from, *to));
                    span.1 = span.1.min(*from);
                    span.2 = span.2.max(*to);
                }
                SweepSnapshot::Legacy { spans, views }
            }
            Self::Indexed(sweep) => {
                sweep.finish();
                SweepSnapshot::Indexed(sweep)
            }
        }
    }
}

/// The spans of a pass, one per live copy (in no particular order).
enum SweepSnapshot<'a, T> {
    Legacy { spans: crate::host::ByCopy<Span<T>>, views: u32 },
    Indexed(&'a heap_sweep::IndexedSweep<T>),
}

impl<T> SweepSnapshot<'_, T> {
    /// Copies, and slots that show something.
    fn counts(&self) -> (usize, u32) {
        match self {
            Self::Legacy { spans, views } => (spans.len(), *views),
            Self::Indexed(sweep) => (sweep.len(), sweep.views()),
        }
    }

    fn for_each(&self, visit: impl FnMut(&Span<T>)) {
        match self {
            Self::Legacy { spans, .. } => spans.values().for_each(visit),
            Self::Indexed(sweep) => sweep.values().for_each(visit),
        }
    }
}

impl<T> HeapRanges<T> {
    /// Forgets every slot's range.
    fn clear(&mut self) {
        self.index.fill(u32::MAX);
        self.dense.clear();
    }

    fn remove(&mut self, slot: usize) {
        let Some(at) = self.index.get_mut(slot) else {
            return;
        };
        if *at == u32::MAX {
            return;
        }
        let at = std::mem::replace(at, u32::MAX) as usize;
        self.dense.swap_remove(at);
        if let Some(&(moved, _)) = self.dense.get(at) {
            self.index[moved as usize] = at as u32;
        }
    }

    fn set(&mut self, slot: u32, range: Option<(T, u64, u64)>) {
        let at = slot as usize;
        let Some(range) = range else {
            self.remove(at);
            return;
        };
        if at >= self.index.len() {
            self.index.resize(at + 1, u32::MAX);
        }
        match self.index[at] {
            u32::MAX => {
                self.index[at] = self.dense.len() as u32;
                self.dense.push((slot, range));
            }
            i => self.dense[i as usize].1 = range,
        }
    }

    /// Forgets the slots of one of `parts` parts
    /// (`HostHeap::buffer_slots_of`).
    fn forget_part(&mut self, part: u32, parts: u32) {
        for slot in (part as usize..self.index.len()).step_by(parts as usize) {
            self.remove(slot);
        }
    }

    /// The ranges, in no particular order.
    fn ranges(&self) -> impl Iterator<Item = &(T, u64, u64)> {
        self.dense.iter().map(|(_, r)| r)
    }

    #[cfg(test)]
    fn is_none(&self, slot: u32) -> bool {
        self.index.get(slot as usize).is_none_or(|&at| at == u32::MAX)
    }
}

#[cfg(test)]
mod heap_range_tests {
    use super::{HEAP_ROUND, HeapRanges};

    /// Round by round every slot is looked at again once, whatever was
    /// written between, and what a slot holds is what was found last.
    #[test]
    fn every_slot_is_looked_at_again_in_a_round() {
        const SLOTS: u32 = 1000;
        let mut ranges = HeapRanges::default();
        ranges.set(7, None);
        assert_eq!(ranges.ranges().count(), 0);
        for slot in (0..SLOTS).step_by(3) {
            ranges.set(slot, Some(((), 0, 1)));
        }
        let parts = HEAP_ROUND as u32;
        for pass in 1..=HEAP_ROUND {
            let part = (pass % HEAP_ROUND) as u32;
            ranges.forget_part(part, parts);
            for slot in (0..SLOTS).step_by(3).filter(|slot| slot % parts == part) {
                assert!(ranges.is_none(slot), "slot {slot} not forgotten");
                ranges.set(slot, Some(((), pass, pass)));
            }
            assert_eq!(ranges.ranges().count(), SLOTS.div_ceil(3) as usize);
        }
        assert!(ranges.ranges().all(|r| r.1 != 0), "a slot not looked at in a round");
        ranges.set(3, None);
        assert_eq!(ranges.ranges().count(), SLOTS.div_ceil(3) as usize - 1);
    }

    /// The spans of 4,400 copies from the ranges of 72,000 slots, as a pass
    /// makes them, by slot and from the table they were in. Run with
    /// `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn spans_of_a_pass() {
        use std::collections::HashMap;
        use std::sync::Arc;
        let copies: Vec<Arc<u64>> = (0..4400).map(Arc::new).collect();
        let (mut table, mut slots) = (HashMap::new(), HeapRanges::default());
        for slot in 0..72_000u32 {
            let copy = &copies[slot as usize * 7919 % 4400];
            table.insert(slot, (copy.clone(), u64::from(slot), u64::from(slot) + 64));
            slots.set(slot, Some((copy.clone(), u64::from(slot), u64::from(slot) + 64)));
        }
        fn join<S: std::hash::BuildHasher + Default>(ranges: &mut dyn Iterator<Item = &(Arc<u64>, u64, u64)>) -> usize {
            let mut spans: HashMap<usize, (Arc<u64>, u64, u64), S> = HashMap::default();
            for (copy, from, to) in ranges {
                let span = spans.entry(Arc::as_ptr(copy) as usize).or_insert_with(|| (copy.clone(), *from, *to));
                span.1 = span.1.min(*from);
                span.2 = span.2.max(*to);
            }
            spans.len()
        }
        let best = |f: &mut dyn FnMut() -> usize| {
            (0..30)
                .map(|_| {
                    let t = std::time::Instant::now();
                    assert_eq!(f(), 4400);
                    t.elapsed().as_secs_f64() * 1e3
                })
                .fold(f64::MAX, f64::min)
        };
        println!(
            "{:.2} ms from the table, {:.2} ms by slot",
            best(&mut || join::<std::hash::RandomState>(&mut table.values())),
            best(&mut || join::<std::hash::BuildHasherDefault<crate::host::AddressHash>>(&mut slots.ranges())),
        );
    }
}

/// Textures brought up to date for shaders that pick them by index
/// ([`State::heap_textures`]), the bytes of their memory, and the slots
/// still waiting.
pub(crate) static HEAP_TEXTURES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURE_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_WAITING: AtomicU64 = AtomicU64::new(0);
/// Passes that made no texture because the card had no room
/// (`crate::resource::room`), for the memory line.
pub(crate) static HEAP_TEXTURES_FULL: AtomicU64 = AtomicU64::new(0);

/// Textures a pass makes from their small levels for want of room at most
/// (`crate::resource::make_small`; 256 KiB each at most by default).
// From cxchhh/victory-gta6 9bbd30e1f
const SMALL_PER_PASS: u32 = 512;

/// Bytes (whole console layouts) of textures made small that a pass with room
/// lets grow to their levels at most (`crate::resource::grow_small`).
const GROW_PER_PASS: u64 = 64 << 20;
/// Free bytes of the texture pool kept when copies made small grow there with
/// the card short of room (`grow_small`).
const GROW_KEEP_FREE: u64 = 512 << 20;

/// Frames after a whole upload of a texture picked by index at which its
/// memory is looked at again, each counted from the look before.
const RECHECK_FRAMES: [u64; 5] = [4, 12, 40, 120, 400];

/// [`RECHECK_FRAMES`] of a texture whose pages the title shows at other
/// addresses too ([`recheck_aliased`]).
const RECHECK_ALIASED_FRAMES: [u64; 8] = [1, 1, 2, 4, 12, 40, 120, 400];

/// Whether a texture picked by index whose pages the title shows at other
/// addresses too (`crate::inplace::shown_elsewhere`) is looked at again
/// sooner after its upload: 1, 1, 2 and 4 frames, then as any other
/// (`VICTORY_RECHECK_ALIASED`, on; `0`: 4 frames first, as before). What the
/// title writes through the other address is told of there alone: all of
/// the 206 textures the open-world run ow2 logged as changed after their
/// upload with nothing to tell of it had such pages (6,000 such changes in
/// three minutes, most found 4 frames after the upload), each shown with the
/// bytes its memory held before (another texture's) until then. After
/// crossducking/RAZDA4A-XEN 75333d7b (aliased textures checked sooner).
fn recheck_aliased() -> bool {
    crate::toggled!("VICTORY_RECHECK_ALIASED")
}

/// The frames to wait before each look again at the texture whose levels
/// lie at `at`, `len` bytes ([`RECHECK_FRAMES`] or, aliased,
/// [`RECHECK_ALIASED_FRAMES`]).
fn recheck_frames(at: u64, len: u64) -> &'static [u64] {
    if recheck_aliased() && crate::inplace::any_shown_elsewhere(at as usize & !0xffff, (at + len) as usize) {
        &RECHECK_ALIASED_FRAMES
    } else {
        &RECHECK_FRAMES
    }
}

/// The look count of a slot a look found changed with nothing told of it
/// ([`painted_every`]): looked at again every so many frames for good, not by
/// [`recheck_frames`]. From ProjectLeonida/mandy 8fb974878
const PAINTED: u8 = u8::MAX;

/// How many frames apart a texture picked by index is looked at once a look
/// found it changed with nothing to tell of it (`VICTORY_PAINTED_EVERY=<frames>`,
/// 8 unless said, at most 120; 0: as before, by [`recheck_frames`] and then
/// done with).
///
/// Such a texture is one the title paints through another view of its pages
/// (mandy: all of 191 in a run had blocks shown elsewhere): changed again and
/// again 13 to 53 frames after its upload, and between looks shown as it was
/// up to 40 frames before; past the schedule it was not looked at again until
/// the title wrote its slot anew. A look reads 48 KiB.
/// From ProjectLeonida/mandy 8fb974878 (after trustno1-coder/VIctory-NVIDIA
/// cbf5d68d and 76db3ec3, Chris James, GPL-3.0).
fn painted_every() -> u64 {
    static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        std::env::var("VICTORY_PAINTED_EVERY").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8).min(120)
    })
}

/// The memory (start addresses) of textures a look found painted, with
/// [`painted_every`]: one uploaded there again starts at that pace, under
/// whatever slot (the mark was a slot's, and a slot written again lost it).
/// At most [`PAINTED_AT_MOST`] addresses; memory used again for another
/// texture costs that one a look every few frames.
/// From ProjectLeonida/mandy 8fb974878
/// (Read for every upload's first look, written for a look that found one
/// painted: behind a reader-writer lock.)
static PAINTED_AT: std::sync::RwLock<Option<std::collections::HashSet<u64>>> = std::sync::RwLock::new(None);

const PAINTED_AT_MOST: usize = 4096;

/// `at` holds a texture a look found painted ([`PAINTED_AT`]).
fn painted_at(at: u64) {
    let mut set = crate::lockstat::write(crate::lockstat::L::PaintedAt, &PAINTED_AT);
    let set = set.get_or_insert_with(Default::default);
    if set.len() >= PAINTED_AT_MOST {
        set.clear();
    }
    set.insert(at);
}

/// The wait and look count of an upload's first look: at [`painted_every`]'s
/// pace for memory found painted before ([`PAINTED_AT`]), else as given.
fn first_look(at: u64, wait: u64, looks: u8) -> (u64, u8) {
    if painted_every() > 0
        && crate::lockstat::read(crate::lockstat::L::PaintedAt, &PAINTED_AT).as_ref().is_some_and(|set| set.contains(&at))
    {
        (wait.min(painted_every()), PAINTED)
    } else {
        (wait, looks)
    }
}

/// After a look that found a texture as it was: the wait and look count of
/// the next look, or none (done with). A painted one ([`PAINTED`]) keeps
/// [`painted_every`]'s pace for good.
fn next_look(looks: u8, frames: &[u64]) -> Option<(u64, u8)> {
    if looks == PAINTED && painted_every() > 0 {
        return Some((painted_every(), PAINTED));
    }
    frames.get(usize::from(looks) + 1).map(|&wait| (wait, looks + 1))
}

/// Looks at uploaded textures picked by index that found the memory as it
/// was, and that found it changed (uploaded again), since the start.
pub(crate) static HEAP_TEXTURES_RECHECKED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Uploads of textures already on the card made while it had no room for
/// new ones, since the start.
pub(crate) static HEAP_TEXTURES_REUPLOADED_FULL: AtomicU64 = AtomicU64::new(0);

/// Textures the room line refused that were made in a free piece of a
/// texture block all the same (`crate::pool::room_in_blocks`), since the
/// start (from edsuuu/VI-BR-PORT c174c244b).
pub(crate) static HEAP_TEXTURES_IN_GAPS: AtomicU64 = AtomicU64::new(0);

/// Whether the texture title slot `index` of `heap` views had no host copy
/// and has one made now in a free piece of a texture block that holds
/// textures already (`crate::pool::in_gaps`), which takes no more of the
/// card's memory. A texture with a host copy is left as the room line says;
/// so is a view of no texture the title fills.
#[cfg(windows)]
fn made_in_gap(heap: &crate::descriptor::Heap, index: u32) -> bool {
    let view = heap.handle(index).and_then(crate::descriptor::view);
    let wanted = view.as_ref().and_then(crate::descriptor::host::placed_texture).or(view);
    let Some(View::Shader(wanted, _)) = wanted else {
        return false;
    };
    let wanted = wanted as This;
    if !crate::resource::title_fills(wanted) || crate::resource::made_copy(wanted).is_some() {
        return false;
    }
    let (made, _) = crate::pool::in_gaps(|| crate::resource::host_resource(wanted).is_some());
    made
}

/// Whether a pass over the textures picked by index on a full card holds
/// back the slots that need a new host copy (`VICTORY_FULL_CARD_PASS=0`:
/// no, as before: they stay due, each pass looks at the same ones again
/// and stops at the 257th). Held back, such a slot is looked at again
/// after about four seconds or as soon as the card has room, and the pass
/// goes on to the slots behind it: the ones whose host copy exists and
/// only wants bringing up to date, and the ones whose memory went (letting
/// their host copies go is what makes room). What is uploaded while the
/// card has room is the same either way.
fn full_card_pass() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FULL_CARD_PASS").is_none_or(|v| v != "0"))
}

/// Whether a texture that has its host copy is still brought up to date
/// while the card has no room for new ones (`VICTORY_REUPLOAD_WHEN_FULL=0`:
/// no).
fn reupload_when_full() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REUPLOAD_WHEN_FULL").is_none_or(|v| v != "0"))
}

/// Whether textures picked by index are looked at again after their upload
/// (`VICTORY_HEAP_RECHECK=0`: no).
fn heap_recheck() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_RECHECK").is_none_or(|v| v != "0"))
}
/// Times a placed texture's slot was passed over because its memory is not
/// mapped.
pub(crate) static HEAP_TEXTURES_SAME: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_AWAY: AtomicU64 = AtomicU64::new(0);
/// Slots the pass found up to date already: their texture is uploaded by
/// the draws that read it through a table (it has a staging buffer).
pub(crate) static HEAP_TEXTURES_TABLED: AtomicU64 = AtomicU64::new(0);
/// Slots the pass left due because nothing could be uploaded: no host
/// texture could be made; no staging buffer was made, with nothing else to
/// tell of it (`crate::texture::staged`).
static HEAP_TEXTURES_UNMADE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Counts one of [`HEAP_TEXTURES_UNMADE`] and says so, now and then.
fn heap_texture_unmade(which: usize, slot: u32) {
    let n = HEAP_TEXTURES_UNMADE[which].fetch_add(1, Ordering::Relaxed) + 1;
    if n == 1 || n.is_multiple_of(1000) {
        tracing::warn!(
            slot,
            no_host_texture = HEAP_TEXTURES_UNMADE[0].load(Ordering::Relaxed),
            no_staging = HEAP_TEXTURES_UNMADE[1].load(Ordering::Relaxed),
            "a texture picked by index could not be uploaded (out of memory?): its slot stays due"
        );
    }
}
/// The queue of textures picked by index at the last pass
/// (`TextureQueue::census`): slots in it, due, waiting for their memory,
/// uploaded in part, and the frames the oldest due one has waited.
pub(crate) static HEAP_TEXTURES_QUEUE: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Since the start: looks at a slot uploaded in part that found no more of
/// its memory mapped; uploads of textures not all mapped; and of those,
/// the ones whose first page was not there (asked by the first page alone,
/// as before, they counted as not there at all).
pub(crate) static HEAP_TEXTURES_PARTLY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// Marks the last traced draw as not run on the host.
#[cfg(feature = "diagnostics")]
fn dropped(pipeline: usize) {
    crate::pipeline::note_drop(pipeline as This);
    if let Some(last) = FRAME.lock().unwrap_or_else(|e| e.into_inner()).last_mut() {
        last.push_str(" DROPPED");
    }
}

/// Dispatches run on the host so far.
static DISPATCHED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn dispatched() -> u64 {
    DISPATCHED.load(Ordering::Relaxed)
}

/// What a render target or depth view of the host is made from: the host
/// texture, and [`crate::descriptor::RtvRecord::key`].
type TargetKey = (usize, (usize, [u32; 7]));

/// The host address of a root view: its buffer's host copy, or for a
/// constant buffer not 256-byte aligned there (the console needs 16) a
/// copy in upload memory.
/// shortcut: a root view has no size; constant buffers are taken as 64 KiB
/// (cut at their buffer's end), other views as all that is left of their
/// buffer. (They were taken as 1 MiB: 1,452 of the 2,021 mesh vertex
/// streams of a cutscene frame reach further, and what lay past the first
/// megabyte was never brought up to date - meshes without bodies, exploded
/// triangles. `VICTORY_ROOT_VIEW_MB` sets a limit again.) A shader
/// resource view the title's setter sized (`size`, `VICTORY_ROOT_EXACT`) is
/// found with that length and refreshed for it alone (`crate::rootsize`).
fn root_view(list: &HostList, address: u64, srv: bool, size: u64) -> Option<u64> {
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let limit = *LIMIT.get_or_init(|| {
        std::env::var("VICTORY_ROOT_VIEW_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(u64::MAX, |mb| mb << 20)
    });
    // (`VICTORY_STREAM_BOUND`: a shader resource view up to the next texture.)
    let sized = srv && size != 0 && crate::rootsize::exact();
    let shadow = if sized {
        crate::shadow::find(address, size).or_else(|| crate::shadow::find_stream(address))?
    } else if srv {
        crate::shadow::find_stream(address)?
    } else {
        crate::shadow::find(address, 1)?
    };
    let len = shadow
        .left(address)
        .min(if srv { limit } else { 1 << 16 });
    let len = if srv { crate::rootsize::length(size, shadow.left(address), len) } else { len };
    let gpu = shadow.gpu(address);
    if srv || gpu % 256 == 0 {
        shadow.refresh(list, address, len);
        shadow.used_as(if srv { crate::volume::SRV } else { crate::volume::CONSTANT });
        #[cfg(feature = "diagnostics")]
        crate::book::root(gpu, len);
        return Some(gpu);
    }
    list.fill_scratch(address as *const u8, len)
}

// From edsuuu/VI-BR-PORT 1dd5a9cab
/// Constant views of descriptor tables since the last frame line, while
/// [`direct_constants`] is on: bound on the title memory's host copy
/// ([`direct_constant`]), and filled into upload memory at submission.
static CONSTANT_VIEWS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether a table's constant view is bound on the host copy of the title
/// memory it names, as a root constant view is ([`root_view`]), instead of
/// filled into upload memory at submission (`VICTORY_DIRECT_CONSTANTS=1`;
/// off unless set). A fill reads title memory on the CPU when the list is
/// submitted; where a flight's shaders write those bytes the submission
/// settles for it first (`host::blocked_by`, "a fill of upload memory"),
/// unless the card does the fill (`VICTORY_CARD_STEPS`). On the copy the
/// view reads, when the draw runs and in the queue's order, the title's
/// bytes (the range is refreshed before the list runs) and what shaders
/// queued before it wrote.
fn direct_constants() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_DIRECT_CONSTANTS"))
}

/// The buffer and host GPU address a table's constant view of `size` bytes
/// at title address `address` reads on the title memory's host copy, its
/// range refreshed before the list runs; `None`: it is filled, as before
/// ([`direct_constants`] off, no host copy of it, a place in the copy not
/// on 256 bytes (the console asks 16), or a rounded size past the copy's
/// end).
fn direct_constant(list: &HostList, address: u64, size: u32) -> Option<(ID3D12Resource, u64)> {
    if !direct_constants() {
        return None;
    }
    let direct = (|| {
        if size == 0 || size > 1 << 16 {
            return None;
        }
        let shadow = crate::shadow::find(address, u64::from(size))?;
        let gpu = shadow.gpu(address);
        let rounded = u64::from(size.next_multiple_of(256));
        if !gpu.is_multiple_of(256) || shadow.left(address) < rounded {
            return None;
        }
        shadow.refresh(list, address, rounded);
        shadow.used_as(crate::volume::CONSTANT);
        #[cfg(feature = "diagnostics")]
        crate::book::root(gpu, rounded);
        Some((shadow.buffer.clone(), gpu))
    })();
    CONSTANT_VIEWS[usize::from(direct.is_none())].fetch_add(1, Ordering::Relaxed);
    direct
}

/// The frame line's table constant views, while [`direct_constants`] is
/// on: bound on the host copy, filled.
pub(crate) fn constant_views_line(frames: f64) {
    if !direct_constants() {
        return;
    }
    let [direct, filled] = [0, 1].map(|i| CONSTANT_VIEWS[i].swap(0, Ordering::Relaxed) as f64 / frames);
    tracing::info!(
        "table constant views per frame (VICTORY_DIRECT_CONSTANTS): {direct:.0} bound on the host copy of title memory, \
         {filled:.0} filled into upload memory at submission"
    );
}

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// Whether a shader view's description (D3D12_SHADER_RESOURCE_VIEW_DESC's
/// words, the host's formats) is of a depth-stencil texture's stencil plane:
/// formats X32_TYPELESS_G8X24_UINT, X24_TYPELESS_G8_UINT, or a 2D view of
/// plane 1. (Its union starts at word 4, so a 2D view's plane is word 6.)
fn stencil_view(d: &[u32]) -> bool {
    matches!(crate::resource::pc_format(d[0]), 22 | 47) || (d[1] == 4 && d[6] == 1)
}

/// Whether `depth` is a 2D view of the depth plane of the subresources the
/// stencil-plane view `stencil` shows (both of one texture: the caller's
/// check): plane 0, a format that reads that plane's depth into red
/// (R32_FLOAT_X8X24_TYPELESS or R32_FLOAT for X32_TYPELESS_G8X24_UINT,
/// R24_UNORM_X8_TYPELESS for X24_TYPELESS_G8_UINT), red not swizzled, the
/// same levels. // From TaynanGT/Vice-Tay 292adb5 (`is_depth_companion`)
fn depth_companion(stencil: &[u32; 10], depth: &[u32; 10]) -> bool {
    const TEXTURE_2D: u32 = 4;
    let format = |d: &[u32; 10]| crate::resource::pc_format(d[0]);
    let reads_depth = match format(stencil) {
        22 => matches!(format(depth), 21 | 41),
        47 => format(depth) == 46,
        _ => matches!(format(depth), 21 | 41 | 46),
    };
    stencil_view(stencil)
        && !stencil_view(depth)
        && reads_depth
        && stencil[1] == TEXTURE_2D
        && depth[1] == TEXTURE_2D
        && depth[6] == 0
        && depth[2] & 7 == 0
        && stencil[4..6] == depth[4..6]
}

fn set(roots: &mut Vec<Root>, slot: u32, root: Root) {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    roots[slot] = root;
}

/// The pass over the buffer views of `heap` that shaders pick by index
/// ([`State::heap_buffers`]): their host slots are made, and the host copies
/// they show are to be refreshed.
fn heap_buffer_pass(heap: &crate::descriptor::Heap, host: &crate::descriptor::host::HostHeap, frame: u64) -> Vec<crate::host::aside::Refresh> {
    let started = std::time::Instant::now();
    // Per host heap: the host copy and range each slot's buffer view
    // reads, kept from pass to pass. Only the slots written since the
    // last pass are looked at again (83,000 slots a pass otherwise, 0.1 s
    // at best); all of them every 16 passes, because a view of a
    // released resource goes stale without a write, and a slot written
    // before its memory had a host copy is only made then.
    let mut kept = host.buffer_sweep.lock().unwrap_or_else(|e| e.into_inner());
    let BufferSweep { passes, ranges, unwatched, last_spans } = &mut *kept;
    let changed = host.buffer_changes();
    let all = *passes == 0 || (*passes % HEAP_ROUND == 0 && !heap_spread());
    let slots = if all {
        ranges.clear();
        host.buffer_slots()
    } else if heap_spread() {
        // The written ones, and this pass's part of the others.
        let part = (*passes % HEAP_ROUND) as u32;
        ranges.forget_part(part);
        let mut slots = host.buffer_slots_of::<{ HEAP_ROUND as u32 }>(part);
        slots.extend(changed);
        slots
    } else {
        changed
    };
    *passes += 1;
    // Whether the device was there before the pass: a view that removes
    // it is named below.
    static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let alive = !GONE.load(Ordering::Relaxed) && crate::descriptor::host::device_removed().is_none();
    let mut unordered = Vec::new();
    /// The title's heap, for the threads that look.
    struct Shared<'a>(&'a crate::descriptor::Heap);
    // SAFETY: a heap is free-threaded (its methods are called by any thread of
    // the title's), and it lives until all of them have looked.
    unsafe impl Sync for Shared<'_> {}
    impl Shared<'_> {
        fn handle(&self, index: u32) -> Option<u64> {
            self.0.handle(index)
        }
    }
    let heap = Shared(heap);
    // What a slot of the title's shows: its copy and range, and whether it is
    // an unordered view.
    let look = |index: u32| {
        // A draw's table's: the draw brings what it reads up to date.
        if host.copied_tabled(index, frame) {
            return None;
        }
        let view = host.mirror_for_pass(index, heap.handle(index)?)?;
        // The copy the slot shows (`buffer_copy`), not the one the
        // view's range alone would find.
        let (shadow, address, len) = crate::descriptor::host::buffer_copy(&view)?;
        #[cfg(feature = "diagnostics")]
        if host.shows(index, &shadow.buffer) == Some(false) {
            HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
        }
        let written = crate::picked::on() && view_kind(&view) == Some(ResourceType::Uav);
        Some(((shadow, address, address + len), written))
    };
    // Some slots at a time, on several threads.
    const AT_A_TIME: usize = 256;
    let parts: Vec<&[u32]> = slots.chunks(AT_A_TIME).collect();
    let found: Vec<std::sync::OnceLock<Vec<_>>> = parts.iter().map(|_| Default::default()).collect();
    crate::land::each_view(false, parts.len(), &|n| {
        let looked: Vec<_> = parts[n].iter().map(|&index| (index, look(index))).collect();
        // (After each piece while the device lives: a cheap query.)
        if alive
            && let Some(why) = crate::descriptor::host::device_removed()
            && !GONE.swap(true, Ordering::Relaxed)
        {
            let last: Vec<String> = parts[n]
                .iter()
                .filter_map(|&i| crate::descriptor::view(heap.handle(i)?).map(|v| format!("{i}: {v:?}")))
                .map(|s| s.chars().take(200).collect())
                .collect();
            tracing::error!(why, "the host device went while buffer views of the heap were made; perhaps one of: {last:#?}");
            crate::host::log_removal_context();
        }
        let _ = found[n].set(looked);
    });
    for (index, shows) in found.into_iter().filter_map(std::sync::OnceLock::into_inner).flatten() {
        let range = shows.map(|(range, written)| {
            if written {
                unordered.push(range.clone());
            }
            range
        });
        ranges.set(index, range);
    }
    if crate::picked::on() {
        crate::picked::shown(unordered, all);
    }
    #[cfg(feature = "diagnostics")]
    let looked = std::time::Instant::now();
    // Per host copy, the span its picked views cover (kept up to date with
    // `VICTORY_INDEX_HEAP_SPANS`; From ProjectLeonida/mandy d367675c7).
    let spans = ranges.snapshot(*last_spans);
    let (copies, views) = spans.counts();
    *last_spans = copies;
    let mut bytes = 0u64;
    // Memory that is not write-watched is copied whole by every refresh.
    // It was once refreshed only every 120 frames (unmapped pages read
    // one by one cost 14 GB a frame in run 11, before they were
    // remembered): streamed geometry then drew from stale buffers, and
    // the garbage ended runs (the card stopped answering 14-90 frames
    // into the opening cutscene; with every frame it ran on). The pass
    // costs some 30 ms a frame this way.
    static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let every = *EVERY.get_or_init(|| {
        std::env::var("VICTORY_UNWATCHED_FRAMES").ok().and_then(|v| v.parse().ok()).unwrap_or(1)
    });
    let mut found = Vec::with_capacity(copies);
    if every > 1 {
        let mut next_unwatched = std::collections::HashMap::with_capacity(unwatched.len());
        spans.for_each(|&(ref shadow, from, to)| {
            bytes += to - from;
            if shadow.unwatched() {
                let id = shadow.id();
                if let Some(&(last, low, high)) = unwatched.get(&id)
                    && frame >= last && frame - last < every && low <= from && to <= high
                {
                    next_unwatched.insert(id, (last, low, high));
                    return;
                }
                next_unwatched.insert(id, (frame, from, to));
            }
            let end = to.min(from + shadow.left(from));
            found.push((shadow.clone(), from, end));
        });
        *unwatched = next_unwatched;
    } else {
        // (Nothing is held back: what was is forgotten, as before.)
        unwatched.clear();
        spans.for_each(|&(ref shadow, from, to)| {
            bytes += to - from;
            let end = to.min(from + shadow.left(from));
            found.push((shadow.clone(), from, end));
        });
    }
    drop(spans);
    drop(kept);
    #[cfg(feature = "diagnostics")]
    let refreshed = std::time::Instant::now();
    crate::watch::look_at_holes();
    #[cfg(feature = "diagnostics")]
    for (sum, time) in HEAP_SPLIT.iter().zip([looked - started, refreshed - looked]) {
        sum.fetch_add(time.as_nanos() as u64, Ordering::Relaxed);
    }
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    // The first pass and every growth of the set by half.
    let seen = LOGGED.load(Ordering::Relaxed);
    if u64::from(views) > seen + seen / 2 {
        LOGGED.store(u64::from(views), Ordering::Relaxed);
        tracing::info!(
            slots = slots.len(),
            views,
            copies,
            mb = bytes >> 20,
            ms = started.elapsed().as_millis(),
            "buffer views of the heap made ready for shaders that pick them by index"
        );
    }
    found
}

impl State {
    pub(crate) fn reset(&mut self, pipeline: This) {
        // As `*self = State::default()`, keeping the allocations of the
        // collections a list fills again (after trustno1-coder/VIctory-NVIDIA
        // d30ce3609). Every other field is the default's.
        // From ReTerryDavis/ReVIctory 925ac0a32: the heaps' lock once.
        crate::descriptor::release_dynamic_batch(&self.dynamic);
        self.dynamic.clear();
        let mut fresh = self.take_collections(usize::MAX);
        fresh.dynamic = std::mem::take(&mut self.dynamic);
        // (Kept: what it remembers is of another epoch of the list from
        // here on, so it is never found again.)
        fresh.tables_memo = self.tables_memo.take();
        fresh.pipeline = pipeline as usize;
        *self = fresh;
    }

    /// A default state holding this one's collections a list fills again,
    /// emptied, their allocations kept (those over `most` entries shrunk
    /// to it). What is left here (dynamic slots, structures held, the
    /// rest) goes with this state as before.
    fn take_collections(&mut self, most: usize) -> State {
        let mut fresh = State::default();
        macro_rules! reuse {
            ($($field:ident),*) => {$(
                fresh.$field = std::mem::take(&mut self.$field);
                fresh.$field.clear();
                if fresh.$field.capacity() > most {
                    fresh.$field.shrink_to(most);
                }
            )*};
        }
        reuse!(
            graphics,
            compute,
            targets,
            target_handles,
            viewports,
            scissors,
            ambient_tables,
            fresh_tables,
            root_srv_slots,
            root_uav_slots
        );
        #[cfg(feature = "diagnostics")]
        reuse!(user);
        fresh
    }

    /// A cleared state for a list made or detached later, with this one's
    /// collections (`VICTORY_LIST_REUSE`, `crate::list::spare`): this one
    /// keeps the rest and goes as before (dropped or retired).
    pub(crate) fn take_spare(&mut self) -> State {
        self.take_collections(SPARE_MOST)
    }

    /// A number of this recording of the title list, no other recording's
    /// (a reset or a submission starts a new state): the host's structures
    /// built at a place of the list are read by what is recorded after them
    /// in the same recording ([`crate::dxr::in_recording`]).
    pub(crate) fn structures_mark(&mut self) -> u64 {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        if self.structures_mark == 0 {
            self.structures_mark = NEXT.fetch_add(1, Ordering::Relaxed);
        }
        self.structures_mark
    }

    /// The title's topology; console-only ones become host lists (see
    /// [`crate::primitive`]).
    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) {
        if state_unchanged(|| self.topology_set && self.topology == topology) {
            return;
        }
        self.topology = topology;
        self.topology_set = true;
        Self::topology_on(list, topology);
    }

    /// `topology` on the host list.
    fn topology_on(list: &HostList, topology: u32) {
        let host = match topology {
            RECTANGLES => 4,
            TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => {
                once!(topology, "console topology drawn as a triangle list");
                4
            }
            t => t,
        };
        // SAFETY: an open list.
        unsafe {
            list.list
                .quiet()
                .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(host as i32))
        };
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        self.pipeline = pipeline as usize;
        // From ProjectLeonida/mandy 599ea355a: a graphics pipeline set brings its own sample
        // mask back (the console's mask of `OMSetSampleMaskX` lasts until the next graphics
        // pipeline; the title sets it again after the pipeline where it wants one). Kept across
        // it, draws of the next pipelines took their masked twin and lost a quarter to three
        // quarters of their pixels in a quad pattern. A compute pipeline set leaves it.
        // Matters only with `VICTORY_SAMPLE_MASK`; `VICTORY_SAMPLE_MASK_KEPT=1`: kept across
        // pipeline sets, as before.
        #[cfg(windows)]
        if self.sample_mask.is_some() && !sample_mask_kept() && crate::pipeline::is_graphics(pipeline) {
            self.sample_mask = None;
        }
    }

    /// `OMSetSampleMaskX(mask)`: the mask later draws are made under
    /// ([`State::pixel_mask`]). From trustno1-coder/VIctory-NVIDIA 0938dd9b0.
    pub(crate) fn set_sample_mask(&mut self, mask: u64) {
        self.sample_mask = (mask != u64::MAX).then_some(mask);
    }

    /// The pixels of each 2x2 quad the sample mask keeps, as the masked
    /// pixel shaders read them (`victory_shader::emit::USER_PIXEL_MASK`):
    /// bit `i` is sample 0 of pixel `i` (16 mask bits a pixel). `None` when
    /// it keeps all four.
    fn pixel_mask(&self) -> Option<u32> {
        let mask = self.sample_mask?;
        let pixels = (0..4).fold(0, |m, i| m | (((mask >> (16 * i)) & 1) as u32) << i);
        (pixels != 0xf).then_some(pixels)
    }

    /// A host compute library bound its own pipeline, root signature and heaps.
    pub(crate) fn external_compute(&mut self) {
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [usize::MAX; 2];
        self.host_heaps_set = false;
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        self.heaps = [0; 2];
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                self.heaps[usize::from(samplers)] = h as usize;
            }
        }
    }

    fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        set(self.roots(compute), slot, Root::Table(handle));
    }

    /// `size`: of a root shader resource view, what the title's setter
    /// stored for it (`crate::rootsize`; 0: none, and for other views).
    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64, size: u64) {
        set(self.roots(compute), slot, Root::View(address, size));
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let roots = self.roots(compute);
        let s = slot as usize;
        if !matches!(roots.get(s), Some(Root::Constants(_))) {
            set(roots, slot, Root::Constants(Vec::new()));
        }
        if let Root::Constants(c) = &mut roots[s] {
            let end = offset as usize + values.len();
            if c.len() < end {
                c.resize(end, 0);
            }
            c[offset as usize..end].copy_from_slice(values);
        }
    }

    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        for (i, v) in views.iter().enumerate() {
            if let Some(slot) = self.vertex.get_mut(start as usize + i) {
                *slot = *v;
            }
        }
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        for slot in self.vertex.iter_mut().skip(start as usize).take(count as usize) {
            *slot = VertexView::default();
        }
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        self.index = view.copied().unwrap_or_default();
    }

    /// Render targets and depth, set on the host list at once, unless it has
    /// the same ones already: the title sets the same targets again and
    /// again, each time a host view per target and a call of the driver
    /// (25,662 times in a frame of another fork). `VICTORY_BIND_CACHE=0`
    /// sets them every time.
    pub(crate) fn set_targets(&mut self, list: &HostList, handles: &[u64], depth: u64) {
        let Some(host) = crate::host::host() else {
            return;
        };
        self.target_handles.clear();
        self.target_handles.extend_from_slice(handles);
        self.depth_handle = depth;
        self.targets_set = true;
        self.targets_synced = None;
        self.targets.clear();
        let mut views = Vec::with_capacity(handles.len());
        let mut keys = Vec::with_capacity(handles.len());
        // The formats of the host views, for the draws' pipelines.
        let mut formats = [0u32; 9];
        for &h in handles {
            let Some(record) = crate::descriptor::rtv_record(h) else {
                once!(
                    handle = format_args!("{h:#x}"),
                    "render target without a recorded view"
                );
                continue;
            };
            let Some(texture) = crate::resource::host_resource(record.resource) else {
                // A typed null view (or a target without a host copy) still
                // takes its slot: left out, the next live target would move
                // into it and the pixel shader's outputs reach the wrong
                // targets.
                // shortcut: a view without a description or a format has no
                // null view to stand for it and is left out, as before.
                let null = record
                    .desc()
                    .filter(|d| d.Format.0 != 0 && d.ViewDimension.0 != 0);
                if let Some(desc) = null {
                    if views.len() < 8 {
                        formats[views.len()] = desc.Format.0 as u32;
                    }
                    views.push((None, Some(desc)));
                    keys.push((0, record.key()));
                }
                continue;
            };
            self.targets.push(record.resource as usize);
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            let desc = record.desc();
            if views.len() < 8 {
                formats[views.len()] = bound_format(texture, desc.as_ref().map(|d| d.Format));
            }
            views.push((Some(texture), desc));
            keys.push((texture.as_raw() as usize, record.key()));
        }
        self.depth = 0;
        self.depth_state = DEPTH_WRITE;
        let dsv = crate::descriptor::dsv_record(depth).and_then(|record| {
            let texture = crate::resource::host_resource(record.resource)?;
            self.depth = record.resource as usize;
            let desc = record.depth_desc();
            self.depth_state = depth_state(texture, desc.as_ref());
            formats[8] = bound_format(texture, desc.as_ref().map(|d| d.Format));
            if crate::resource::depth_and_unordered(record.resource) {
                crate::resource::DEPTH_UNORDERED[1].fetch_add(1, Ordering::Relaxed);
            }
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            Some((texture, record))
        });
        self.target_formats = formats;
        let now = (keys, dsv.as_ref().map(|(texture, record)| (texture.as_raw() as usize, record.key())));
        static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *CACHE.get_or_init(|| std::env::var("VICTORY_BIND_CACHE").map_or(true, |v| v != "0"))
            && self.host_targets.as_ref() == Some(&now)
        {
            return;
        }
        self.host_targets = Some(now);
        // (D3D12 binds at most 8 render targets: on the stack.)
        let mut stack = [D3D12_CPU_DESCRIPTOR_HANDLE::default(); 8];
        let heap_rtvs: Vec<D3D12_CPU_DESCRIPTOR_HANDLE>;
        let rtvs: &[D3D12_CPU_DESCRIPTOR_HANDLE] = if views.len() <= stack.len() {
            for (to, (texture, desc)) in stack.iter_mut().zip(views.iter()) {
                *to = host.rtv(*texture, desc.as_ref());
            }
            &stack[..views.len()]
        } else {
            heap_rtvs = views.iter().map(|(texture, desc)| host.rtv(*texture, desc.as_ref())).collect();
            &heap_rtvs
        };
        let dsv = dsv.map(|(texture, record)| host.dsv(texture, record.depth_desc().as_ref()));
        // SAFETY: an open list; the views were just made.
        unsafe {
            list.list.quiet().OMSetRenderTargets(
                rtvs.len() as u32,
                (!rtvs.is_empty()).then_some(rtvs.as_ptr()),
                false,
                dsv.as_ref().map(std::ptr::from_ref),
            )
        };
    }

    /// Viewports, scissors, the blend factor and the stencil reference: set
    /// on the host list at once, and kept for [`State::replay`].
    pub(crate) fn set_viewports(&mut self, list: &HostList, viewports: &[D3D12_VIEWPORT]) {
        #[cfg(feature = "diagnostics")]
        if let Some(v) = viewports.first() {
            crate::host::spans::viewport(v.Width as u32, v.Height as u32);
        }
        if state_unchanged(|| state_dedup::viewports_same(&self.viewports, viewports)) {
            return;
        }
        self.viewports.clear();
        self.viewports.extend_from_slice(viewports);
        crate::draw::viewports(list, viewports);
    }

    pub(crate) fn set_scissors(&mut self, list: &HostList, rects: &[RECT]) {
        if state_unchanged(|| state_dedup::rects_same(&self.scissors, rects)) {
            return;
        }
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
        self.scissors_on(list);
    }

    /// The kept scissors on the host list (widened with `SCISSOR_TEST`).
    fn scissors_on(&self, list: &HostList) {
        let rects = &self.scissors[..];
        if scissor_test() {
            // The experiment: every rectangle the title sets is widened to
            // the largest target there is, so nothing is cut by one. What
            // the listing shows (`op_text`) stays the title's own.
            let full = RECT {
                left: 0,
                top: 0,
                right: 16384,
                bottom: 16384,
            };
            crate::draw::scissors(list, &vec![full; rects.len()]);
            return;
        }
        crate::draw::scissors(list, rects);
    }

    pub(crate) fn set_blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) {
        if state_unchanged(|| state_dedup::blend_same(self.blend, factor)) {
            return;
        }
        self.blend = factor.copied();
        crate::draw::blend_factor(list, factor);
    }

    pub(crate) fn set_stencil_ref(&mut self, list: &HostList, reference: u32) {
        if state_unchanged(|| self.stencil == Some(reference)) {
            return;
        }
        self.stencil = Some(reference);
        crate::draw::stencil_ref(list, reference);
    }

    pub(crate) fn set_depth_bounds(&mut self, list: &HostList, min: f32, max: f32) {
        if state_unchanged(|| self.depth_bounds.is_some_and(|kept| state_dedup::floats_eq(&kept, &[min, max]))) {
            return;
        }
        self.depth_bounds = Some([min, max]);
        crate::draw::depth_bounds(list, min, max);
    }

    /// `list` is a new host list that continues the title's list (it was
    /// cut at a wait for a memory value, `crate::list::cut`): a new host
    /// list has nothing set, so what the title set so far is set again.
    /// The pipeline, the root signatures and the heaps are set by the next
    /// draw or dispatch (`bind`, which is told here that the host list has
    /// none); root arguments, vertex and index buffers are set by every
    /// draw anyway. The dynamic descriptor slots and the tables made in
    /// them stay: the parts before the cut have not run yet, and they are
    /// given back when the title's list is reset.
    /// shortcut: the render target views are made again from the handles'
    /// descriptors as they are now, not as they were when the title set
    /// the targets (a descriptor rewritten in between names another view).
    pub(crate) fn replay(&mut self, list: &HostList) {
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        self.host_heaps_set = false;
        // (Set again whatever it was: the new host list has none of it.)
        if self.topology_set {
            Self::topology_on(list, self.topology);
        }
        self.host_targets = None;
        if self.targets_set {
            let handles = std::mem::take(&mut self.target_handles);
            self.set_targets(list, &handles, self.depth_handle);
        }
        if !self.viewports.is_empty() {
            crate::draw::viewports(list, &self.viewports);
        }
        if !self.scissors.is_empty() {
            self.scissors_on(list);
        }
        if let Some(factor) = self.blend {
            crate::draw::blend_factor(list, Some(&factor));
        }
        if let Some(reference) = self.stencil {
            crate::draw::stencil_ref(list, reference);
        }
        if let Some([min, max]) = self.depth_bounds {
            crate::draw::depth_bounds(list, min, max);
        }
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value.
    fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some(heap) => (handle - heap.start) as u32,
                None => {
                    once!(
                        handle = format_args!("{handle:#x}"),
                        "descriptor table outside the bound heaps"
                    );
                    0
                }
            },
            (Some(Root::Constants(c)), RootType::Constants) => {
                c.get(dword as usize).copied().unwrap_or(0)
            }
            // The host's own ([`Self::host_word`]): no root argument.
            (_, RootType::Other(_)) => 0,
            _ => {
                once!(
                    slot,
                    ?root,
                    "a shader reads a root argument the title did not set"
                );
                0
            }
        }
    }

    /// A user-data dword the host computes for a translated shader
    /// (`victory_shader::emit::USER_MEMORY_BASE`, `USER_VIEW_ADDRESS`).
    fn host_word(
        &self,
        compute: bool,
        kind: u32,
        slot: u8,
        dword: u32,
        memory: Option<&crate::memory::Ready>,
    ) -> u32 {
        use victory_shader::emit::{USER_MEMORY_BASE, USER_ROOT_ADDRESS, USER_VIEW_ADDRESS, USER_VIEW_BIAS};
        if kind == USER_MEMORY_BASE {
            return memory.map_or(0, |m| m.base);
        }
        // Only the sample mask's twin asks for it (0938dd9b0).
        if kind == victory_shader::emit::USER_PIXEL_MASK {
            return self.pixel_mask().unwrap_or(0xf);
        }
        // All of every group, unless the dispatch says otherwise.
        if kind == victory_shader::emit::USER_DISPATCH_THREADS_X {
            return 0;
        }
        // Set where the structure is bound (`bind`); the shader reads nothing.
        if kind == victory_shader::emit::USER_STRUCTURE {
            return 0;
        }
        if kind == USER_ROOT_ADDRESS || kind == USER_ROOT_ADDRESS + 1 {
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address, _)) if kind == USER_ROOT_ADDRESS => address as u32,
                Some(&Root::View(address, _)) => (address >> 32) as u32,
                _ => 0,
            };
        }
        if kind == USER_VIEW_BIAS {
            // The view begins on 16 bytes of the copy the address finds
            // (`root_uav`, `root_srv_table`).
            // shortcut: found again here, not taken from the list's slot.
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address, _)) => crate::shadow::find(address, 1).map_or(0, |s| {
                    // SAFETY: a live buffer.
                    let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                    ((s.gpu(address) - base) & 15) as u32
                }),
                _ => 0,
            };
        }
        if kind != USER_VIEW_ADDRESS && kind != USER_VIEW_ADDRESS + 1 {
            once!(kind, "a shader reads a host value this build does not know");
            return 0;
        }
        let address = self.view_address(compute, slot, dword);
        if address == 0 {
            // The first few say what lies there instead.
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                let view = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4),
                    _ => None,
                };
                tracing::warn!(slot, dword, ?view, "a shader takes the address of a buffer view that is not there: it reads 0");
            }
        }
        if kind == USER_VIEW_ADDRESS {
            address as u32
        } else {
            (address >> 32) as u32
        }
    }

    /// The title address the view at dword `dword` of the table in root
    /// slot `slot` starts at, 0 without one.
    fn view_address(&self, compute: bool, slot: u8, dword: u32) -> u64 {
        match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4)
                .and_then(|view| crate::descriptor::host::view_address(&view))
                .unwrap_or(0),
            _ => 0,
        }
    }

    /// For a shader that reads title memory by address
    /// ([`crate::memory`]): its directory, fault notes and view slots,
    /// with the pages made ready of the root views the list has set and of
    /// the views whose addresses it takes (`t`: the ray-tracing structures
    /// it walks).
    fn memory_ready(
        &self,
        list: &HostList,
        t: &crate::pipeline::Translated,
        compute: bool,
        use_: crate::memory::Use,
    ) -> Option<crate::memory::Ready> {
        let heap = match self.heaps[0] {
            0 => None,
            h => crate::descriptor::heap(h as This).host(),
        }?;
        let (mut addresses, mut constants) = (Vec::new(), Vec::new());
        // (What it may write: its root views of unordered access.)
        let written: Vec<u64> = t
            .used
            .iter()
            .filter(|u| u.kind == ResourceType::Uav && u.root == RootType::Descriptor)
            .filter_map(|u| match self.roots_ref(compute).get(usize::from(u.slot)) {
                Some(&Root::View(address, _)) => Some(address),
                _ => None,
            })
            .collect();
        for root in self.roots_ref(compute) {
            match root {
                // (Of a program that only walks structures, the structures'
                // views below: its root views are constants and tables.)
                Root::View(address, _) if use_ != crate::memory::Use::Reads => addresses.push(*address),
                Root::Constants(values) => constants.extend_from_slice(values),
                _ => {}
            }
        }
        for u in &t.host.user_data {
            if u.root == RootType::Other(victory_shader::emit::USER_VIEW_ADDRESS) {
                addresses.push(self.view_address(compute, u.slot, u.dword));
            }
        }
        crate::memory::ready(list, heap, &addresses, &written, &constants, use_, t.threads)
    }

    /// The bound heap holding `handle`.
    fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.index(handle).is_some())
    }

    /// Brings the host list up to date for a draw; false if the draw cannot
    /// run on the host.
    fn prepare(&mut self, list: &HostList, indexed: bool) -> bool {
        self.prepare_for(list, indexed, false)
    }

    /// As [`State::prepare`], for draws (`mesh` false) or mesh dispatches.
    fn prepare_for(&mut self, list: &HostList, indexed: bool, mesh: bool) -> bool {
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            return false;
        }
        // Under a sample mask that leaves pixels out (`VICTORY_SAMPLE_MASK`):
        // the pipeline whose pixel shader discards them, once made (the plain
        // one meanwhile). From trustno1-coder/VIctory-NVIDIA 0938dd9b0.
        let masked = self
            .pixel_mask()
            .filter(|_| sample_mask_on())
            .and_then(|_| crate::pipeline::host_pipeline_masked(self.pipeline as This, &self.target_formats));
        let Some(p) = masked.or_else(|| crate::pipeline::host_pipeline_for(self.pipeline as This, &self.target_formats))
        else {
            return false;
        };
        if p.compute || p.mesh != mesh {
            once!(mesh, "a draw or mesh dispatch with another kind of pipeline");
            return false;
        }
        if p.rects && self.topology != RECTANGLES {
            // Its geometry stage would turn each triangle into a rectangle.
            once!("a rectangle pipeline drawn with another topology");
        }
        if !self.bind(list, p, false) {
            return false;
        }
        let l = &list.list;
        // Vertex buffers the input layout reads.
        let mut views = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
        let mut count = 0;
        for (slot, (view, &v)) in views.iter_mut().zip(&self.vertex).enumerate() {
            if p.slots & 1 << slot == 0 {
                continue;
            }
            count = slot + 1;
            if v.address == 0 || v.size == 0 {
                continue;
            }
            let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                continue;
            };
            if crate::host::upcheck::on() {
                crate::host::upcheck::kind("vertex");
            }
            shadow.refresh(list, v.address, u64::from(v.size));
            shadow.used_as(crate::volume::VERTEX);
            *view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size.min(u32::try_from(shadow.left(v.address)).unwrap_or(u32::MAX)),
                StrideInBytes: v.stride,
            };
        }
        // SAFETY: an open list; the views name live host buffers.
        unsafe {
            if count > 0 {
                l.IASetVertexBuffers(0, Some(&views[..count]));
            }
        }
        if indexed {
            let v = self.index;
            let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                return false;
            };
            if crate::host::upcheck::on() {
                crate::host::upcheck::kind("index");
            }
            shadow.refresh(list, v.address, u64::from(v.size));
            shadow.used_as(crate::volume::INDEX);
            let view = D3D12_INDEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size.min(u32::try_from(shadow.left(v.address)).unwrap_or(u32::MAX)),
                Format: DXGI_FORMAT(v.format as i32),
            };
            // SAFETY: an open list; the view names a live host buffer.
            unsafe { l.IASetIndexBuffer(Some(&view)) };
        }
        const RENDER_TARGET: u32 = 0x4;
        let list_key = std::ptr::from_ref(list) as usize;
        let moves = list.state_moves();
        let synced = self
            .targets_synced
            .filter(|&(l, m, _)| target_sync_cache() && l == list_key && m == moves);
        if synced.is_none() {
            for &t in &self.targets {
                crate::list::ensure_state(list, t as This, RENDER_TARGET);
            }
        }
        let mut depth_asked = 0;
        if self.depth != 0 {
            // A depth texture shaders also write: what they wrote, first.
            list.twin_use(self.depth as This, false, true);
            // A view that writes neither plane keeps the texture readable:
            // the depth read state, together with the shader read states
            // if this draw's shaders read the same texture (the write state
            // put it out of the state those views need, and a move to it
            // and back for every such draw).
            let state = if self.depth_state == DEPTH_READ {
                let (tested, read) = TESTED_DEPTH.get();
                if read && tested == self.depth {
                    DEPTH_READ | SHADER_RESOURCE
                } else {
                    DEPTH_READ
                }
            } else {
                DEPTH_WRITE
            };
            // (`twin_use` may have moved it: then the moves differ.)
            if synced.is_none_or(|(_, m, asked)| asked != state || list.state_moves() != m) {
                crate::list::ensure_state(list, self.depth as This, state);
            }
            depth_asked = state;
        }
        self.targets_synced = Some((list_key, list.state_moves(), depth_asked));
        true
    }

    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    /// False if the draw or dispatch must not run: a root SRV it reads
    /// could not be given a view.
    pub(crate) fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        // What the dynamic slots made from here on show is this list's to keep
        // (`crate::descriptor::host::keep_by_list`, ProjectLeonida/mandy 9899a9801).
        let _keeping = crate::descriptor::host::keeping(list);
        // (What this bind leaves undeclared, `VICTORY_INDIRECT_BATCH=4`.)
        self.views_untold = false;
        if crate::host::upcheck::on() {
            crate::host::upcheck::user(&p.name);
        }
        if tables_memo() != MemoMode::Off {
            memo_count(MEMO_BINDS, 1);
        }
        // GPU profile: what binding records is this pipeline's group.
        list.prof_title(self.pipeline as This, p, None);
        // A depth plane's pass recorded since the last draw (a copy out of
        // a depth texture, `crate::host::plane_early`) replaced the list's
        // state: the title's again, first.
        if list.plane_recorded() {
            self.replay(list);
        }
        let bound = self.bind_once(list, p, compute);
        // Recorded while this one's views were made ready: the heap, root
        // signature and pipeline just set are gone, and so are the title's
        // targets. All of it again; the plane is up to date now, so the
        // second time records no pass.
        let bound = if list.plane_recorded() {
            self.replay(list);
            self.bind_once(list, p, compute)
        } else {
            bound
        };
        // GPU profile: the call itself (a pass of ours recorded while binding
        // had a group of its own).
        if bound {
            let op = if compute { crate::host::gpuprof::Op::Dispatch } else { crate::host::gpuprof::Op::Draw };
            list.prof_title(self.pipeline as This, p, Some(op));
        }
        bound
    }

    fn bind_once(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        let l = &list.list;
        // Textures picked by index, before anything asks for them.
        self.early_textures(list, p, compute);
        if crate::host::walls_trace() {
            self.walls_census(p, compute);
        }
        // A list without a view heap: one of the title's for the views the
        // host itself puts into heap slots.
        if self.heaps[0] == 0
            && p.stages.iter().any(|s| !s.root_uavs.is_empty() || !s.root_srvs.is_empty())
            && let Some(heap) = crate::descriptor::lent_heap()
        {
            once!("a dispatch without a view heap that needs one gets the title's");
            self.heaps[0] = heap;
        }
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them, with both a view heap and a sampler heap bound.
        // (`VICTORY_FALLBACK_HEAPS=1`, codec-d/cool_fox 641835a4: a host
        // heap of one slot for one the title did not set; else only those it
        // set, as before.)
        let fallback = crate::host::fallback_heaps();
        if (fallback && !self.host_heaps_set) || self.host_heaps != self.heaps {
            let mut view_heap: Option<ID3D12DescriptorHeap> = None;
            let mut sampler_heap: Option<ID3D12DescriptorHeap> = None;
            for &h in &self.heaps {
                if h == 0 {
                    continue;
                }
                let title_heap = crate::descriptor::heap(h as This);
                if let Some(host_heap) = title_heap.host() {
                    if title_heap.samplers() {
                        sampler_heap = Some(host_heap.heap.clone());
                    } else {
                        view_heap = Some(host_heap.heap.clone());
                    }
                }
            }
            if fallback && view_heap.is_none() {
                view_heap = crate::host::host().and_then(|h| h.fallback_view_heap().cloned());
            }
            if fallback && sampler_heap.is_none() {
                sampler_heap = crate::host::host().and_then(|h| h.fallback_sampler_heap().cloned());
            }
            let mut heaps: [Option<ID3D12DescriptorHeap>; 2] = [None, None];
            let mut n_heaps = 0;
            if let Some(h) = view_heap {
                list.keep(&h);
                heaps[n_heaps] = Some(h);
                n_heaps += 1;
            }
            if let Some(h) = sampler_heap {
                list.keep(&h);
                heaps[n_heaps] = Some(h);
                n_heaps += 1;
            }
            if n_heaps > 0 {
                // SAFETY: an open list and shader-visible heaps.
                unsafe { l.SetDescriptorHeaps(&heaps[..n_heaps]) };
            }
            self.host_heaps = self.heaps;
            self.host_heaps_set = true;
            self.host_roots = [0; 2];
        }
        // The depth target a draw only tests, for the views of it that the
        // draw's shaders read (`readable`).
        let tested = if !compute && self.depth_state == DEPTH_READ {
            self.depth
        } else {
            0
        };
        TESTED_DEPTH.set((tested, false));
        let root = p.root.as_raw() as usize;
        if self.host_roots[usize::from(compute)] != root {
            // SAFETY: an open list and a live root signature.
            unsafe {
                if compute {
                    l.SetComputeRootSignature(&p.root);
                } else {
                    l.SetGraphicsRootSignature(&p.root);
                }
            }
            self.host_roots[usize::from(compute)] = root;
        }
        // By host object: a title pipeline released and another made at its
        // address is another host pipeline (the list keeps the old one).
        if self.host_pipeline != p.pso.as_raw() as usize {
            // SAFETY: an open list and a live pipeline.
            unsafe { l.SetPipelineState(&p.pso) };
            self.host_pipeline = p.pso.as_raw() as usize;
            // The title may release the pipeline before it submits the list.
            list.bind_pipeline(&p.name, &p.pso, &p.root);
        }
        for stage in &p.stages {
            let t = stage.translated();
            STORES.set(t.stores);
            if t.stores && crate::picked::on() && crate::picked::picks(&stage.shader, &t.picks) {
                crate::picked::runs_in(list);
            }
            let made = self.tables(list, &t.tables, compute);
            STORES.set(true);
            if made.iter().any(|m| m.1 == u32::MAX) {
                once!("a draw whose descriptor table found no free slots is dropped");
                return false;
            }
            if stage.shader.ambient.is_some() || stage.shader.probe.is_some() {
                self.ambient_tables.clear();
                self.ambient_tables.extend(made.iter().copied());
            }
            // What the shader stores through root views and raw addresses is
            // copied back into title memory afterwards.
            let writes = (t.stores || !write_skip())
                && !crate::pipeline::builder_quarantined(self.pipeline as This);
            // Title memory by address: what the shader finds it by.
            let memory = if t.host.root_srvs.contains(&victory_shader::emit::SLOT_MEMORY) {
                // Only through a store by address: what it stores through
                // views is declared with them.
                let use_ = if crate::pipeline::is_builder(self.pipeline as This) || writes && t.stores_by_address {
                    crate::memory::Use::Builds { back: writes }
                } else {
                    crate::memory::Use::Reads
                };
                let Some(ready) = self.memory_ready(list, t, compute, use_) else {
                    once!("a shader that reads title memory by address without a view heap to hold its views: the draw is dropped");
                    return false;
                };
                Some(ready)
            } else {
                None
            };
            // The host's structure where a ray query of the translation
            // reads the title's (`VICTORY_RT_QUERY`, `crate::dxr::query`).
            // From edsuuu/VI-BR-PORT fdc2a2bad (the shader's user data is
            // searched only for a stage whose root signature has the slot).
            let asked = stage.structure.and_then(|param| crate::dxr::query::asked(&t.host).map(|a| (param, a)));
            let structure = match asked {
                Some((param, (slot, dword))) => {
                    let view = self.view_address(compute, slot, dword);
                    let mark = self.structures_mark();
                    let Some(mut bound) = crate::dxr::query::bind(view, mark) else {
                        once!("a program that asks for the host's ray-tracing structure gets none: the draw is dropped");
                        return false;
                    };
                    if let Some(hold) = bound.hold.take() {
                        self.structures_held.push(hold);
                    }
                    Some((param, bound))
                }
                _ => None,
            };
            if let Some((param, dwords)) = stage.user_data {
                // (A root signature holds 64 dwords.)
                let mut room = [0u32; 64];
                let mut more = Vec::new();
                let values: &mut [u32] = match room.get_mut(..dwords as usize) {
                    Some(values) => values,
                    None => {
                        more.resize(dwords as usize, 0);
                        &mut more
                    }
                };
                for u in &t.host.user_data {
                    if u.root == RootType::Other(victory_shader::emit::USER_STRUCTURE) {
                        // 1: the host's own top level; 0: the empty one.
                        values[u.index as usize] = structure.as_ref().map_or(0, |(_, b)| u32::from(b.own));
                        continue;
                    }
                    if let RootType::Other(kind) = u.root {
                        values[u.index as usize] =
                            self.host_word(compute, kind, u.slot, u.dword, memory.as_ref());
                        continue;
                    }
                    let fresh = made
                        .iter()
                        .find(|m| m.0 == u.slot && u.root == RootType::Table);
                    values[u.index as usize] = match fresh {
                        Some(&(_, offset)) => offset,
                        None => self.user_value(compute, u.slot, u.root, u.dword),
                    };
                }
                #[cfg(feature = "diagnostics")]
                {
                    self.user.clear();
                    self.user.extend_from_slice(values);
                }
                // SAFETY: an open list; `values` covers the parameter.
                unsafe {
                    if compute {
                        l.SetComputeRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                    } else {
                        l.SetGraphicsRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                    }
                }
            }
            for (views, srv) in [(&stage.root_cbvs, false), (&stage.root_srvs, true)] {
                for (at, &(slot, param)) in views.iter().enumerate() {
                    if srv && slot == victory_shader::emit::SLOT_MEMORY {
                        // Ours: the directory of title memory by address.
                        if let Some(m) = &memory {
                            // SAFETY: an open list; the directory lives as
                            // long as the process and the list holds it.
                            unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, m.directory);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, m.directory);
                                }
                            }
                        }
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_STRIDES {
                        // Ours, not the title's: the shader picks buffers
                        // from the view heap by an index it computes.
                        match self.heap_buffers(list) {
                            // SAFETY: an open list; the table lives as long
                            // as the heap the list holds.
                            Some(gpu) => unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, gpu);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, gpu);
                                }
                            },
                            None => once!("a shader picks buffers from a view heap that is not set"),
                        }
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_TABLE_STRIDES {
                        // Ours: the same table, for words of slots already
                        // made (a raw twin's bias): no sweep of the heap.
                        // From ProjectLeonida/mandy 1bb188cf5
                        match self.heap_strides(list) {
                            // SAFETY: an open list; the table lives as long
                            // as the heap the list holds.
                            Some(gpu) => unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, gpu);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, gpu);
                                }
                            },
                            None => once!("a shader reads raw twins' bias without a view heap set"),
                        }
                        continue;
                    }
                    let tabled = srv && crate::pipeline::host::bounded_root_srvs();
                    let Some(&Root::View(address, size)) = self.roots_ref(compute).get(usize::from(slot))
                    else {
                        once!(slot, "a shader reads a root view the title did not set");
                        // A table left unset is undefined: a null view.
                        if tabled && !self.root_srv_table(list, None, param, compute, false, 0) {
                            return false;
                        }
                        continue;
                    };
                    // The shader adds the bytes a raw view begins early by
                    // (known with the pipeline, not asked of its user data at
                    // every draw: vilocity 10b81fc5b, after mandy cce1184).
                    let biased = srv && stage.root_srv_biased(at);
                    if tabled {
                        if !self.root_srv_table(list, Some(address), param, compute, biased, size) {
                            return false;
                        }
                        continue;
                    }
                    let Some(mut gpu) = root_view(list, address, srv, if srv { size } else { 0 }) else {
                        continue;
                    };
                    if biased {
                        gpu -= u64::from(self.host_word(
                            compute,
                            victory_shader::emit::USER_VIEW_BIAS,
                            slot,
                            0,
                            None,
                        ));
                    }
                    // SAFETY: an open list; the address is in live memory.
                    unsafe {
                        match (compute, srv) {
                            (false, false) => l.SetGraphicsRootConstantBufferView(param, gpu),
                            (false, true) => l.SetGraphicsRootShaderResourceView(param, gpu),
                            (true, false) => l.SetComputeRootConstantBufferView(param, gpu),
                            (true, true) => l.SetComputeRootShaderResourceView(param, gpu),
                        }
                    }
                }
            }
            for &(slot, param) in &stage.root_uavs {
                if slot == victory_shader::emit::SLOT_FAULTS {
                    // Ours: where shaders note the pages they found empty.
                    if let Some(m) = &memory {
                        // SAFETY: an open list; the buffer lives as long as
                        // the process and the list holds it.
                        unsafe {
                            if compute {
                                l.SetComputeRootUnorderedAccessView(param, m.faults);
                            } else {
                                l.SetGraphicsRootUnorderedAccessView(param, m.faults);
                            }
                        }
                    }
                    continue;
                }
                let address = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::View(address, _)) => Some(address),
                    _ => {
                        once!(slot, "a shader writes through a root view the title did not set");
                        None
                    }
                };
                // (A storing stage's root view left undeclared: the builder
                // quarantined. `VICTORY_INDIRECT_BATCH=4`.)
                if t.stores && !writes {
                    self.views_untold = true;
                }
                if !self.root_uav(list, address, param, compute, writes) {
                    return false;
                }
            }
            if let Some((param, bound)) = &structure {
                // SAFETY: an open list; the structure is built before the
                // list runs and held while it may (`crate::dxr::query`).
                unsafe {
                    if compute {
                        l.SetComputeRootShaderResourceView(*param, bound.gpu);
                    } else {
                        l.SetGraphicsRootShaderResourceView(*param, bound.gpu);
                    }
                }
            }
        }
        // Depth textures it writes through unordered access: their colour
        // twins hold what they lack from here on.
        list.twins_written();
        true
    }

    /// Binds a root UAV: a raw unordered access view of the title buffer's
    /// host copy from `address` on, as a one-view table (a null view
    /// without an address, without a host copy shaders can write, or at an
    /// address not on 16 bytes), or as a root descriptor with
    /// `VICTORY_ROOT_SRV_DIRECT=1` (the dispatch is dropped then if there
    /// is nothing to bind). With `writes`, what the shader stored is copied
    /// back into title memory when the list has run. False if the draw
    /// must be dropped.
    /// shortcut: a root view has no size: the view, the refresh and the
    /// copy back cover all that is left of the title's buffer
    /// (`VICTORY_ROOT_UAV_MB` sets a limit for all three).
    fn root_uav(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        writes: bool,
    ) -> bool {
        const UNORDERED: i32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
        static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let limit = *LIMIT.get_or_init(|| {
            std::env::var("VICTORY_ROOT_UAV_MB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map_or(u64::MAX, |mb| mb << 20)
        });
        let find = |a: u64| {
            let s = crate::shadow::find(a, 1)?;
            // SAFETY: a live buffer.
            let flags = unsafe { s.buffer.GetDesc() }.Flags;
            if flags.0 & UNORDERED == 0 {
                once!("a root UAV of a buffer whose host copy shaders cannot write");
                return None;
            }
            Some(s)
        };
        // (The pipeline taken out: the closure holds no borrow of `self`,
        // which `State::take_slots` takes.)
        let pipeline = self.pipeline;
        let ready = |a: u64, s: &std::sync::Arc<crate::shadow::Shadow>| {
            let len = s.left(a).min(limit);
            s.refresh(list, a, len);
            s.used_as(crate::volume::UAV);
            if writes {
                s.shader_writes(list, a, len, pipeline);
            }
        };
        if !crate::pipeline::host::bounded_root_srvs() {
            let Some((a, s)) = address.and_then(|a| Some((a, find(a)?))) else {
                once!("a root UAV with nothing to bind: the draw is dropped");
                return false;
            };
            // A root descriptor has no size: stores past the declared range
            // land in the copy all the same (`VICTORY_INDIRECT_BATCH=4`).
            if writes && limit < s.left(a) {
                self.views_untold = true;
            }
            ready(a, &s);
            // From the 16 bytes below: the shader adds the rest.
            // SAFETY: a live buffer.
            let base = unsafe { s.buffer.GetGPUVirtualAddress() };
            let gpu = base + ((s.gpu(a) - base) & !15);
            // SAFETY: an open list; the address is in a live buffer.
            unsafe {
                if compute {
                    list.list.SetComputeRootUnorderedAccessView(param, gpu);
                } else {
                    list.list.SetGraphicsRootUnorderedAccessView(param, gpu);
                }
            }
            return true;
        }
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("a root UAV without a bound view heap: the draw is dropped");
            return false;
        };
        let key = (std::ptr::from_ref(heap) as usize, address.unwrap_or(0));
        // (A slot kept for the address: its copy borrowed, not cloned.)
        let index = if let Some(&(index, ref shadow)) = self.root_uav_slots.get(&key) {
            if let Some((a, s)) = address.zip(shadow.as_ref()) {
                ready(a, s);
            }
            index
        } else {
            let shadow = address.and_then(|a| find(a).map(|s| (a, s)));
            let Some(index) = self.take_slots(key.0, host, 1) else {
                return false;
            };
            if let Some((a, s)) = &shadow {
                // SAFETY: a live buffer.
                let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                let offset = s.gpu(*a) - base;
                // Raw views start on 16 bytes: from the 16 bytes
                // below, and the shader adds the rest to its offsets
                // (`victory_shader::emit::USER_VIEW_BIAS`). (An address
                // not on 16 bytes got a null view at first: the
                // builder's counters are at such addresses.)
                let bias = offset & 15;
                host.raw_uav_at(index, &s.buffer, offset - bias, s.left(*a).min(limit) + bias);
                ready(*a, s);
            } else {
                host.null_raw_uav_at(index);
            }
            self.root_uav_slots.insert(key, (index, shadow.map(|(_, s)| s)));
            index
        };
        let handle = host.gpu_handle(index);
        // SAFETY: an open list; the slot is in the bound view heap.
        unsafe {
            if compute {
                list.list.SetComputeRootDescriptorTable(param, handle);
            } else {
                list.list.SetGraphicsRootDescriptorTable(param, handle);
            }
        }
        true
    }

    /// Binds a root SRV as a one-view table
    /// ([`crate::pipeline::host::bounded_root_srvs`]): a raw view of the
    /// title buffer's host copy from `address` to the copy's end, or a null
    /// view (no address, no host copy, or an address not on 16 bytes). One
    /// dynamic slot per address per list, given back with the list's
    /// others. False if no slot could be had or no view heap is bound.
    /// `size`: the title's setter's (`crate::rootsize`; 0: none): with
    /// `VICTORY_ROOT_EXACT` the copy is found with that length and only that
    /// much refreshed (the view still runs to the copy's end).
    fn root_srv_table(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        biased: bool,
        size: u64,
    ) -> bool {
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("a root SRV without a bound view heap: the draw is dropped");
            return false;
        };
        // A view that begins early is another view than one that does not
        // (title addresses stay below bit 63).
        let key = (
            std::ptr::from_ref(heap) as usize,
            address.unwrap_or(0) | u64::from(biased) << 63,
        );
        // As for root descriptors (`root_view`): all that is left of the
        // buffer is brought up to date. The first 1 MiB only left what lay
        // past it stale (most mesh vertex streams reach further). (A slot
        // kept for the address: its copy borrowed, not cloned.)
        let index = if let Some(&(index, ref shadow)) = self.root_srv_slots.get(&key) {
            if let Some((a, s)) = address.zip(shadow.as_ref()) {
                s.refresh(list, a, crate::rootsize::length(size, s.left(a), s.left(a)));
                s.used_as(crate::volume::SRV);
            }
            index
        } else {
            // (`VICTORY_STREAM_BOUND`: up to the next texture. `VICTORY_ROOT_EXACT`:
            // a sized view with its length.)
            let sized = size != 0 && crate::rootsize::exact();
            let shadow = address.and_then(|a| {
                let s = if sized { crate::shadow::find(a, size).or_else(|| crate::shadow::find_stream(a)) } else { crate::shadow::find_stream(a) };
                s.map(|s| (a, s))
            });
            let Some(index) = self.take_slots(key.0, host, 1) else {
                return false;
            };
            match &shadow {
                Some((a, s)) => {
                    // SAFETY: a live buffer.
                    let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                    let offset = s.gpu(*a) - base;
                    if biased {
                        // From the 16 bytes below; the shader adds the
                        // rest (`victory_shader::emit::USER_VIEW_BIAS`).
                        let bias = offset & 15;
                        host.raw_at(index, &s.buffer, offset - bias, s.left(*a) + bias);
                    } else if offset.is_multiple_of(16) {
                        host.raw_at(index, &s.buffer, offset, s.left(*a));
                    } else {
                        // Raw views start on 16 bytes; one from the
                        // aligned start would shift every read.
                        once!(
                            address = format_args!("{a:#x}"),
                            "a root SRV not on 16 bytes reads zeros"
                        );
                        host.null_raw_at(index);
                    }
                    s.refresh(list, *a, crate::rootsize::length(size, s.left(*a), s.left(*a)));
                    s.used_as(crate::volume::SRV);
                }
                None => host.null_raw_at(index),
            }
            self.root_srv_slots.insert(key, (index, shadow.map(|(_, s)| s)));
            index
        };
        let handle = host.gpu_handle(index);
        // SAFETY: an open list; the slot is in the bound view heap.
        unsafe {
            if compute {
                list.list.SetComputeRootDescriptorTable(param, handle);
            } else {
                list.list.SetGraphicsRootDescriptorTable(param, handle);
            }
        }
        true
    }

    /// The GPU address of the bound view heap's table of strides, without
    /// [`State::heap_buffers`]'s sweep: for a shader that reads only words of
    /// slots made already (`victory_shader::emit::SLOT_TABLE_STRIDES`).
    /// From ProjectLeonida/mandy 1bb188cf5
    fn heap_strides(&self, list: &HostList) -> Option<u64> {
        self.remembered_table(1, list, |s| s.heap_strides_slow(list))
    }

    /// [`State::heap_buffers`] (`i` 0) or [`State::heap_strides`] (1), the
    /// address given last for the same host list, recording and heaps
    /// given back without the slow path (`VICTORY_HEAP_TABLES_CACHE`; with
    /// `=check` the slow path runs too and is compared).
    fn remembered_table(&self, i: usize, list: &HostList, slow: impl FnOnce(&Self) -> Option<u64>) -> Option<u64> {
        let mode = heap_tables::mode();
        if mode == heap_tables::Mode::Off {
            return slow(self);
        }
        let (at, resets) = (std::ptr::from_ref(list) as usize, list.resets());
        if let Some(gpu) = self.heap_tables[i].get().hit(at, resets, self.heaps) {
            heap_tables::hit();
            if mode == heap_tables::Mode::On {
                return Some(gpu);
            }
            // Both paths keep the table under this key: a list that has not
            // seen it would have done the work the memory left out.
            let seen = list.used(gpu as usize | 2);
            let found = slow(self);
            if !seen || found != Some(gpu) {
                heap_tables::differed(gpu, found);
            }
            return found;
        }
        heap_tables::missed();
        let found = slow(self);
        if let Some(gpu) = found {
            self.heap_tables[i].set(heap_tables::Entry::new(at, resets, self.heaps, gpu));
        }
        found
    }

    fn heap_strides_slow(&self, list: &HostList) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        // The list may outlive the title's heap object, which owns the table.
        // (Tag bit 1: distinct from `heap_buffers`'s `| 1` and title pointers.)
        if list.first_use(gpu as usize | 2)
            && let Some(buffer) = host.strides_buffer()
        {
            list.keep(buffer);
        }
        Some(gpu)
    }

    /// For a shader that picks buffers from the view heap by an index it
    /// computes (SM 6.6 dynamic resources): the GPU address of the heap's
    /// table of element strides, with every buffer view of the heap given
    /// its host slot and its memory brought up to date when `list` is
    /// submitted. Tables tell us which views a draw reads; nothing tells
    /// us which of the heap's a computed index names, so all of them are
    /// made ready, once per list.
    /// shortcut: the buffers are read, not written: what such a shader
    /// writes through a picked unordered access view stays in the host
    /// copy. A list refreshes them where it first runs such a shader;
    /// title writes recorded later in the same list are not seen.
    fn heap_buffers(&self, list: &HostList) -> Option<u64> {
        self.remembered_table(0, list, |s| s.heap_buffers_slow(list))
    }

    fn heap_buffers_slow(&self, list: &HostList) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        // One key per list, as textures have: no title resource is there.
        // (`VICTORY_SWEEP_PER_HEAP=1`, codec-d/cool_fox c64fc9b4: one per
        // heap's table of strides, whose GPU address is aligned; tagged so it
        // is not a title resource's.)
        const ONCE: usize = usize::MAX - 0x5e;
        let per_heap = sweep_per_heap();
        if !list.first_use(if per_heap { gpu as usize | 1 } else { ONCE }) {
            // The pass is once per list, but the table read here must live
            // as long as the list: a second view heap bound after the list's
            // first pass has a table of its own, which nothing else keeps
            // (freed while the list is on the card: strides read from freed
            // memory). Per heap, its first use above already took the keep
            // below. Keyed as `heap_strides`'s keep: the same table, kept
            // once. From gamingwithhomie/larp a3eef66 (yyc160): a pure
            // lifetime fix, nothing else changes, so always on.
            if !per_heap
                && list.first_use(gpu as usize | 2)
                && let Some(buffer) = host.strides_buffer()
            {
                list.keep(buffer);
                once!("a list keeps the table of strides of a second view heap bound after its heap pass (larp a3eef66)");
            }
            return Some(gpu);
        }
        // From ReTerryDavis/ReVIctory b2a3e09a1: the refreshes of the pass go
        // to the first such list submitted in a frame, whichever began it
        // (`VICTORY_SWEEP_FIRST`). Before the frame's test below: a list that
        // finds the pass begun (or only makes the textures written since,
        // `VICTORY_TEXTURES_AT_ONCE`) picks all the same.
        if !per_heap && crate::host::aside::on() && crate::host::aside::sweep_first() {
            list.picks_from(std::ptr::from_ref(heap) as usize);
        }
        // The list may outlive the title's heap object, which owns the table.
        // (Keyed as `heap_strides`'s keep, so the late keep above and that
        // one do not keep it twice.)
        if list.first_use(gpu as usize | 2)
            && let Some(buffer) = host.strides_buffer()
        {
            list.keep(buffer);
        }
        // The pass itself once per frame: per list it ran up to 51 times a
        // frame over 81,000 views and 4,100 host copies, 18 s of every
        // frame (2026-11-24, run 11).
        // shortcut: what the title writes into such buffers between lists
        // of one frame is seen a frame late.
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        let frame = crate::frame::current();
        let last = if per_heap { &host.buffer_frame } else { &FRAME };
        // From ReTerryDavis/ReVIctory dddc21cba (adapted): slots a round of
        // the heaps' records wrote after this frame's pass had begun are made
        // by the next list that picks, not the next frame's
        // (`VICTORY_TEXTURES_AT_ONCE`).
        let fresh = crate::descriptor::host::fresh_wanted(std::ptr::from_ref(heap) as usize);
        if last.swap(frame, Ordering::Relaxed) == frame {
            if fresh {
                crate::descriptor::host::fresh_ran();
                let _stage = crate::timeline::span("the heap pass: textures written since");
                self.heap_textures(list, heap, host);
            }
            return Some(gpu);
        }
        let started = std::time::Instant::now();
        let mut stage = crate::timeline::span("the heap pass: begun, or done here");
        if crate::host::aside::on() {
            let at = std::ptr::from_ref(heap) as usize;
            list.refreshes_coming(at, move || {
                crate::descriptor::with_heap(at, |heap| {
                    // The list retains the original stride buffer. A newly
                    // allocated heap at the same CPU address has another one.
                    heap.host()
                        .filter(|h| !per_heap || h.strides_gpu() == Some(gpu))
                        .map(|h| heap_buffer_pass(heap, h, frame))
                })
                    .flatten()
                    .unwrap_or_default()
            });
        } else {
            for (shadow, from, to) in heap_buffer_pass(heap, host, frame) {
                shadow.refresh(list, from, to - from);
                shadow.used_as(crate::volume::HEAP);
            }
        }
        #[cfg(feature = "diagnostics")]
        let refreshed = std::time::Instant::now();
        stage.next("the heap pass: textures");
        self.heap_textures(list, heap, host);
        stage.end();
        #[cfg(feature = "diagnostics")]
        HEAP_SPLIT[2].fetch_add(refreshed.elapsed().as_nanos() as u64, Ordering::Relaxed);
        HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
        HEAP_BUFFER_MICROS.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        Some(gpu)
    }

    /// Runs the pass that uploads textures picked by index
    /// ([`State::heap_textures`]) where nothing has asked for it yet
    /// ([`early_budgets`]): once a frame for a few milliseconds, at the
    /// frame's first draw with a view heap set, and with a larger budget
    /// of its own before every draw whose pixel shader is one of the
    /// title's bake programs. The uploads are recorded into `list` ahead
    /// of the draw being bound, as the world's pass records them.
    /// The title slots a draw of the title's bake can pick textures from
    /// (edsuuu b3d49db3, 533c9cfe, 082ebaf3).
    ///
    /// The bake programs name no texture in a table: the skin's own texture
    /// is a heap slot named in the constants at table 1, and each
    /// decoration's textures are slots named in its record of the structured
    /// buffer at table 1 (304 bytes a record; frame 2181 of run ed4: 1,216
    /// bytes, four records), the records from the one the constants hold at
    /// 0x78 to the one at 0x7c. So: every word of the draw's constants (root
    /// and table) and of the records of the pixel stage's buffers that is
    /// the number of a slot holding a texture view. A word that is a slot
    /// number by chance costs one look at that slot.
    fn bake_sources(&self, p: &HostPipeline, heap: &crate::descriptor::Heap) -> Vec<u32> {
        const MOST_BYTES: u64 = 64 << 10;
        let read = |address: u64, len: u64, words: &mut Vec<u32>| {
            let mut bytes = vec![0u8; (len.min(MOST_BYTES) as usize) & !3];
            if !bytes.is_empty() && crate::host::read_into(address as *const u8, &mut bytes) {
                words.extend(bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])));
            }
        };
        let roots = self.roots_ref(false);
        let entry = |slot: u8, dwords: u32| -> Option<View> {
            let Some(Root::Table(table)) = roots.get(usize::from(slot)) else {
                return None;
            };
            crate::descriptor::view(table + u64::from(dwords) * 4)
        };
        let mut words = Vec::new();
        // (Vertex or mesh stage, then the pixel stage: the one that samples.)
        let last = p.stages.len().saturating_sub(1);
        for (i, stage) in p.stages.iter().enumerate() {
            let t = stage.translated();
            // Constants first: they say which records the buffers' are.
            let mut range = None;
            for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind == ResourceType::Cbv) {
                let Some(View::Constant(address, size)) = entry(u.slot, u.table_offset_dwords) else {
                    continue;
                };
                let from = words.len();
                read(address, u64::from(size), &mut words);
                range = bake_record_range(&words[from..]).or(range);
            }
            for u in t.used.iter().filter(|u| u.root == RootType::Constants) {
                if let Some(Root::Constants(constants)) = roots.get(usize::from(u.slot)) {
                    words.extend_from_slice(constants);
                }
            }
            // The pixel stage's buffers alone: a mesh stage's are vertices and
            // meshlets, whose small integers would name slots by the hundred.
            if i != last {
                continue;
            }
            for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind == ResourceType::Srv) {
                let Some((address, len)) =
                    entry(u.slot, u.table_offset_dwords).as_ref().and_then(crate::descriptor::host::buffer_range)
                else {
                    continue;
                };
                let stride = u64::from(u.stride);
                match range {
                    Some((first, end)) if stride > 0 && u64::from(end) * stride <= len => {
                        read(address + u64::from(first) * stride, u64::from(end - first) * stride, &mut words);
                    }
                    _ => read(address, len, &mut words),
                }
            }
        }
        bake_candidates(words, |w| {
            heap.handle(w)
                .and_then(crate::descriptor::view)
                .as_ref()
                .is_some_and(crate::descriptor::host::is_texture_view)
        })
    }

    fn early_textures(&self, list: &HostList, p: &HostPipeline, compute: bool) {
        let (early_ms, bake_ms) = early_budgets();
        if compute || (early_ms == 0 && bake_ms == 0) {
            return;
        }
        let bake = bake_ms > 0 && p.stages.iter().any(|s| bake_shader(&s.shader));
        // A bake program that only its name tells ([`bake_by_name`]): its
        // draws are counted with the switch off too, to say what went
        // without a pass.
        let named = bake_ms > 0 && p.stages.iter().any(|s| bake_named_only(&s.shader));
        if named {
            let draws = BAKE_NAMED[0].fetch_add(1, Ordering::Relaxed) + 1;
            if draws.is_power_of_two() {
                let [slots, due, ..] = HEAP_TEXTURES_QUEUE.each_ref().map(|c| c.load(Ordering::Relaxed));
                let [_, passes, uploading, uploaded] = BAKE_NAMED.each_ref().map(|c| c.load(Ordering::Relaxed));
                tracing::info!(
                    frame = crate::frame::current(),
                    draws,
                    program = %p.stages.iter().find(|s| bake_named_only(&s.shader)).map_or("", |s| s.shader.hash.as_str()),
                    passes_ahead = passes,
                    passes_that_uploaded = uploading,
                    textures_they_uploaded = uploaded,
                    queued_at_the_last_pass = slots,
                    due_at_the_last_pass = due,
                    by_name = bake_by_name(),
                    "a draw of a decoration bake program that only its name tells (VICTORY_BAKE_BY_NAME=1: a pass ahead of it)"
                );
            }
        }
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        // The milliseconds this frame's bake draws have taken so far: a
        // frame has several, and together they get `bake_ms`.
        static BAKED_MS: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        // (`VICTORY_THIN_LEAN`: written only by the first draw of a frame,
        // not by every draw of every thread: the same `first`.)
        let first = if crate::list::lean() && FRAME.load(Ordering::Relaxed) == frame {
            false
        } else {
            FRAME.swap(frame, Ordering::Relaxed) != frame
        };
        if first {
            BAKED_MS.store(0, Ordering::Relaxed);
        }
        let left = bake_ms.saturating_sub(BAKED_MS.load(Ordering::Relaxed));
        let budget = if bake && left > 0 {
            // What a bake may read must be there now: up to 2 GiB.
            (left, 2 << 30)
        } else if first && early_ms > 0 {
            (early_ms, early_bytes())
        } else {
            return;
        };
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return;
        };
        let Some(host) = heap.host() else {
            return;
        };
        let bake = bake && left > 0;
        if bake && !first && bake_exact() {
            let (writes, noted) = host.texture_news();
            if !noted && BAKE_SERVED.load(Ordering::Relaxed) == writes + 1 {
                return;
            }
        }
        let n = EARLY_TEXTURE_PASSES[usize::from(bake)].fetch_add(1, Ordering::Relaxed) + 1;
        if bake && n.is_power_of_two() {
            let [slots, due, ..] = HEAP_TEXTURES_QUEUE.each_ref().map(|c| c.load(Ordering::Relaxed));
            tracing::info!(
                frame,
                bakes = n,
                queued_at_the_last_pass = slots,
                due_at_the_last_pass = due,
                uploaded_so_far = HEAP_TEXTURES.load(Ordering::Relaxed),
                "a draw of the title's decoration bake: textures picked by index are uploaded first (VICTORY_BAKE_TEXTURES_MS=0: not)"
            );
        }
        let began = std::time::Instant::now();
        let before = HEAP_TEXTURES.load(Ordering::Relaxed);
        PASS_BUDGET.set(Some((budget.0, budget.1, bake)));
        crate::texture::BAKING.set(bake && bake_exact());
        if bake && bake_exact() && bake_sources_on() {
            let sources = self.bake_sources(p, heap);
            BAKE_SOURCE_SLOTS.with_borrow_mut(|slots| *slots = sources);
        }
        self.heap_textures(list, heap, host);
        BAKE_SOURCE_SLOTS.with_borrow_mut(Vec::clear);
        crate::texture::BAKE_SOURCE.set(false);
        crate::texture::BAKING.set(false);
        PASS_BUDGET.set(None);
        if bake {
            BAKED_MS.fetch_add(began.elapsed().as_millis() as u64, Ordering::Relaxed);
        }
        if bake && named {
            let uploaded = HEAP_TEXTURES.load(Ordering::Relaxed).saturating_sub(before);
            BAKE_NAMED[1].fetch_add(1, Ordering::Relaxed);
            if uploaded > 0 {
                BAKE_NAMED[2].fetch_add(1, Ordering::Relaxed);
                BAKE_NAMED[3].fetch_add(uploaded, Ordering::Relaxed);
                // The first sixteen, then every sixteenth: which frames a
                // bake of these would have read textures that were not there.
                let n = BAKE_NAMED[2].load(Ordering::Relaxed);
                if n <= 16 || n % 16 == 0 {
                    tracing::info!(
                        frame,
                        uploaded,
                        ms = began.elapsed().as_millis() as u64,
                        passes_that_uploaded = n,
                        "the pass ahead of a bake draw that only its name tells uploaded textures the draw may pick (VICTORY_BAKE_BY_NAME)"
                    );
                }
            }
        }
    }

    /// The queue's side of the card accounting line
    /// (`crate::resource::card_accounting`, which says what the line
    /// holds): the slots that are due, by what their texture has on the
    /// card. Off unless `VICTORY_CARD_ACCOUNTING=1`; then at the first pass
    /// that finds the card without room, and every five seconds after it.
    /// Nothing is made, uploaded or counted as used here. For 18,000 due
    /// slots: 18,000 looks at a title slot and at the texture it views, a
    /// lock each, some milliseconds of the thread that records the frame.
    fn card_accounting(
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        frame: u64,
        room: bool,
    ) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ACCOUNTING").is_some_and(|v| v == "1")) {
            return;
        }
        // When the next line is due (0: none yet, the card has had room).
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms().max(1);
        let next = NEXT.load(Ordering::Relaxed);
        // (With levels on demand the card may never be without room: the
        // lines then start with the first texture made that way.)
        let by_level = crate::tiles::STATS[4].load(Ordering::Relaxed) > 0;
        let due_now = if next == 0 { !room || by_level } else { now >= next };
        if !due_now || NEXT.compare_exchange(next, now + 5000, Ordering::Relaxed, Ordering::Relaxed).is_err() {
            return;
        }
        // Due slots; of them uploaded before; of them viewing nothing the
        // title fills; and the textures (each once) whose host copy is
        // alive, with their bytes on the card.
        let mut due = [0u64; 5];
        // Textures (each once) that never had a host copy, and ones whose
        // host copy was let go: where their memory is, and its bytes.
        let (mut never, mut gone) = (Vec::new(), Vec::new());
        let mut seen = std::collections::BTreeSet::new();
        for (index, uploaded) in host.texture_slots_all_due(frame) {
            due[0] += 1;
            due[1] += u64::from(uploaded);
            let state = match heap.handle(index).and_then(crate::descriptor::view) {
                Some(View::Placed(false, resource, desc)) if resource[0] != 1 => {
                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    match crate::resource::placed_known(address, &resource) {
                        Some(texture) => crate::resource::copy_state(texture),
                        // No title texture was made for it: the pass never
                        // got as far as making one.
                        None => Some((0, crate::resource::placed_bytes(&resource).unwrap_or(0), address)),
                    }
                }
                Some(View::Shader(object, _)) if crate::resource::title_fills(object as This) => {
                    crate::resource::copy_state(object as This)
                }
                _ => None,
            };
            let Some((state, bytes, memory)) = state else {
                due[2] += 1;
                continue;
            };
            if !seen.insert(memory) {
                continue;
            }
            match state {
                2 => {
                    due[3] += 1;
                    due[4] += bytes;
                }
                1 => gone.push((memory, bytes)),
                _ => never.push((memory, bytes)),
            }
        }
        crate::resource::card_accounting(room, due, never, gone);
    }

    /// The texture side of [`State::heap_buffers`]: textures the title fills
    /// itself (streamed pages, layout-library copies) whose views sit in the
    /// view heap are created (placed textures have no host texture until
    /// something reads them) and uploaded, as a table read would do, for
    /// shaders that pick them by a computed index. Within a budget of bytes
    /// per frame and in all; the rest waits for later lists and frames.
    /// The most recently written slots first (`TextureQueue::due`); slots
    /// draws read through tables are not in the queue.
    /// shortcut: uploaded once, and again only when the title rewrites the
    /// slot. A placed texture not all mapped yet is uploaded with what is
    /// there and looked at again (1, 2, 4, ... frames later, at most about
    /// a second): uploaded again when more of it is mapped. Pages mapped
    /// in place of others, and contents changed with no descriptor write,
    /// are missed (hook the page-mapping events for those).
    /// `VICTORY_HEAP_TEXTURES=0` turns it off.
    fn heap_textures(
        &self,
        list: &HostList,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
    ) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_TEXTURES").is_none_or(|v| v != "0")) {
            return;
        }
        let memory = crate::host::host().and_then(|h| h.video_memory());
        // `VICTORY_TEXTURE_STAGE_MB` sets it: a backlog of tens of thousands of
        // textures (a scene's first minutes) then drains in fewer frames.
        static PER_FRAME_MB: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        let asked = *PER_FRAME_MB.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_STAGE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok())
        });
        let per_frame = match asked {
            Some(mb) => mb << 20,
            None => {
                let base = staging_budget_per_frame(memory.map(|[budget, ..]| budget));
                // (`VICTORY_RESIDENCY=1` with 32 GiB of RAM or less: 128 MiB.)
                if crate::residency::limited_host_ram() { base.min(128 << 20) } else { base }
            }
        };
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        static SPENT: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        if FRAME.swap(frame, Ordering::Relaxed) != frame {
            SPENT.store(0, Ordering::Relaxed);
        }
        // No more of them are made while the card has no room
        // (`resource::room`): by what is alive now, not by what was ever
        // staged (4 GB in all, after which later textures stayed empty for
        // the run). The ones nothing names any more are let go, which
        // makes room again: so the slots are still looked at (the pass
        // returned here, and a slot whose texture had been streamed out
        // kept its host copy for as long as the card was full).
        let mut room = crate::resource::room(memory);
        // Bytes uploaded by this pass since the card was last asked
        // whether it has room: asked again every 32 MiB (a pass may upload
        // 192 MB and more, and one asking a pass let the queue run some
        // 400 MB past its line while the world loaded: run 193).
        let mut since_asked = 0u64;
        if !room {
            HEAP_TEXTURES_FULL.fetch_add(1, Ordering::Relaxed);
            once!("textures picked by index: the card has no room for more; they wait");
        }
        let mut refused = 0;
        // Textures made from their small levels this pass for want of room
        // (`resource::make_small`), at most `SMALL_PER_PASS`.
        // From cxchhh/victory-gta6 9bbd30e1f
        let mut small_made = 0u32;
        // Room again: the slots held back while the card was full are due
        // now (`full_card_pass`).
        if room {
            host.texture_slots_room(frame);
            // And the textures made small for want of room get their levels,
            // a part each pass (their copies are made at the next pass; the
            // queue asks for room every 32 MiB).
            crate::resource::grow_small(GROW_PER_PASS);
        } else if crate::resource::grow_room(memory)
            && let Some(free) = crate::pool::texture_room().checked_sub(GROW_KEEP_FREE).filter(|&f| f > 0)
        {
            // (Under `VICTORY_GROW_PERCENT` of the budget: cxchhh 861a63eac.)
            // No room on the card, but blocks of the texture pool that are
            // already the card's stand partly free: copies grown there take
            // no more of it, and the small ones they replace go back there.
            crate::resource::grow_small(free.min(GROW_PER_PASS));
        }
        // Slots whose texture's memory the runtime mapped, unmapped or
        // wrote since the last pass are due again.
        host.texture_slots_remapped(frame);
        host.texture_slots_short(frame);
        // The slots of textures whose first level with memory (levels on
        // demand), or whose host copy for one with more levels, changed since
        // the last pass are made again from it; those whose new view's upload
        // has run are made from that.
        host.texture_views_remade();
        host.texture_slots_flip();
        // And with room, the textures whose upload left a held level
        // without the card's memory are uploaded again.
        if room {
            host.texture_slots_waiting(frame);
        }
        let baking = crate::texture::BAKING.get();
        let (mut due, census) = host.texture_slots_due(frame, if baking { 1 << 16 } else { scan_window() });
        // (Those that are due later after all that are due.)
        let on_time = due.len();
        if baking {
            let known: std::collections::HashSet<u32> = due.iter().map(|&(index, _)| index).collect();
            static AHEAD: AtomicU64 = AtomicU64::new(u64::MAX);
            let again = AHEAD.swap(frame, Ordering::Relaxed) == frame;
            let (ahead, _) = host.texture_slots_due(frame + BAKE_AHEAD[usize::from(again)], 1 << 16);
            due.extend(ahead.into_iter().filter(|(index, _)| !known.contains(index)));
        }
        // The slots the bake itself picks from, first ([`bake_sources_on`]):
        // those of them that wait in the queue, due now or later.
        let sources: std::collections::HashSet<u32> = if baking {
            let named = BAKE_SOURCE_SLOTS.with_borrow(Vec::clone);
            let waiting = if named.is_empty() { Vec::new() } else { host.texture_slots_waiting_of(&named) };
            let first: std::collections::HashSet<u32> = waiting.iter().map(|&(index, _)| index).collect();
            if !first.is_empty() {
                due.retain(|(index, _)| !first.contains(index));
                due.splice(0..0, waiting);
            }
            first
        } else {
            std::collections::HashSet::new()
        };
        // What the pass came to for each of them: uploaded; the card's copy
        // already what its memory holds; its memory not mapped; mapped in
        // part with nothing new; anything else (no texture or no staging to
        // be had, a texture of the host's own).
        let source_counts = || {
            [
                HEAP_TEXTURES.load(Ordering::Relaxed),
                HEAP_TEXTURES_SAME.load(Ordering::Relaxed) + HEAP_TEXTURES_RECHECKED[0].load(Ordering::Relaxed),
                HEAP_TEXTURES_AWAY.load(Ordering::Relaxed),
                HEAP_TEXTURES_PARTLY[0].load(Ordering::Relaxed),
            ]
        };
        let source_came_to = |before: [u64; 4], outcomes: &mut [u64; 5]| {
            let now = source_counts();
            let which = (0..4).find(|&i| now[i] != before[i]).unwrap_or(4);
            outcomes[which] += 1;
        };
        let mut source_outcomes = [0u64; 5];
        let mut source_at = None;
        HEAP_TEXTURES_WAITING.store(census[0], Ordering::Relaxed);
        for (count, now) in HEAP_TEXTURES_QUEUE.iter().zip(census) {
            count.store(now, Ordering::Relaxed);
        }
        // Where the card's memory is, and what the due slots would need
        // (`VICTORY_CARD_ACCOUNTING=1`; a line when the card first has no
        // room, and every five seconds after it).
        Self::card_accounting(heap, host, frame, room);
        // The frames in about four seconds, between 16 and 256: how long a
        // slot with nothing to upload waits at most for its next look. In
        // frames alone it was 120: four minutes at the opening cutscene's
        // half a frame per second, while the title streams by the clock.
        // (About a second before the runtime told of the memory it maps:
        // the looks are now only for what that does not tell.)
        static PASSED: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms();
        let took = now.saturating_sub(PASSED.swap(now, Ordering::Relaxed)).max(1);
        // (`took` is since the last pass, of any heap and list: several a
        // frame, so this was often 256 frames, 13-18 s at 14-20 frames a
        // second; `VICTORY_TEXTURE_LOOK_MS` counts by the frame's time.)
        let most = match look_ms() {
            Some(ms) => (ms / frame_ms(frame, now)).clamp(1, 256),
            None => (4000 / took).clamp(16, 256),
        };
        // What a table entry of a texture a shader samples says.
        let sampled = UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        };
        // Also within a time per pass: the pass runs on a thread that
        // records the frame, and making and staging 192 MB of textures took
        // 1.6-2.2 s of each of the world's first twenty frames (run 20).
        // The rest waits for the next frames, as it does past the bytes.
        static SPAN_MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let span = std::time::Duration::from_millis(*SPAN_MS.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_STAGE_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(250)
        }));
        // A backlog (a scene's first minutes: 22,000 slots due, 2-3 minutes of black
        // surfaces at 192 MB a frame) gets three times the bytes and the time until it
        // drains; `VICTORY_TEXTURE_CATCHUP=0` keeps the plain budget.
        static CATCHUP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let catchup = *CATCHUP.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_CATCHUP").is_none_or(|v| v != "0"));
        let catching_up = catchup && on_time >= 1024;
        let (per_frame, span) = if catching_up { (per_frame * 3, span * 3) } else { (per_frame, span) };
        // A run made early (`State::early_textures`) has a budget of its
        // own: its bytes on top of what the frame has spent so far.
        // (Not `most`: that is the longest wait between looks, used below.)
        let (span, bytes_at_most) = match PASS_BUDGET.get() {
            Some((ms, bytes, _)) => {
                (std::time::Duration::from_millis(ms), SPENT.load(Ordering::Relaxed).saturating_add(bytes))
            }
            None => (span, per_frame),
        };
        // (`VICTORY_RESIDENCY=1`, codec-d/cool_fox: the frame's ceiling while
        // the system is short of memory, after the catch-up and early budgets;
        // not for a bake, which samples its textures at once.)
        let required = PASS_BUDGET.get().is_some_and(|(_, _, bake)| bake);
        // From vix0e0e/VIctory-LITE 9f9de3100: with free commit critical the
        // ceiling holds even when `VICTORY_TEXTURE_STAGE_MB` was set, so a
        // low-RAM PC does not hit E_OUTOFMEMORY (0x8007000E) allocating or
        // closing a list (`VICTORY_STAGE_MB_CRITICAL=0`: the set budget
        // always wins, as before).
        let critical = crate::residency::critical_commit();
        let asked_wins = asked.is_some() && !(critical && crate::toggled!("VICTORY_STAGE_MB_CRITICAL"));
        let bytes_at_most = if required || asked_wins {
            bytes_at_most
        } else {
            crate::residency::prefetch_limit(
                bytes_at_most,
                crate::residency::pressured(),
                critical,
                crate::residency::limited_host_ram(),
                crate::texture::live_staging_bytes(),
            )
        };
        // From trustno1-coder/VIctory-NVIDIA 64d4931b3 (also voidopcode
        // f72092a2b): a frame's runs of the pass (its own and the early ones,
        // not those before a bake) within `VICTORY_TEXSPK_PASS_MS` together
        // ([`texspk_pass_ms`]).
        let frame_pass = !required && !baking;
        let span = match texspk_pass_ms() {
            Some(cap) if frame_pass => {
                if PASS_FRAME.swap(frame, Ordering::Relaxed) != frame {
                    PASS_FRAME_NANOS.store(0, Ordering::Relaxed);
                }
                // A backlog gets its catch-up here too (`VICTORY_TEXSPK_CATCHUP`).
                let cap = if catching_up { cap.saturating_mul(u64::from(texspk_catchup())).min(1000) } else { cap };
                pass_span_left(span, cap, PASS_FRAME_NANOS.load(Ordering::Relaxed))
            }
            _ => span,
        };
        let began = std::time::Instant::now();
        BAKE_SERVED.store(0, Ordering::Relaxed);
        let mut served = true;
        // For the line of a bake's pass that left slots as they were (below):
        // how many were due, how many it did not reach and what ended it, and
        // those it reached and left: memory not mapped, mapped in part with
        // nothing new, no host texture or no staging buffer to be had.
        let all = due.len();
        let uploaded_before = HEAP_TEXTURES.load(Ordering::Relaxed);
        let mut left = (0, "");
        let mut passed = [0u32; 3];
        for (at, (index, write)) in due.into_iter().enumerate() {
            // (What the slot before, a source, came to.)
            if let Some(before) = source_at.take() {
                source_came_to(before, &mut source_outcomes);
            }
            let source = sources.contains(&index);
            crate::texture::BAKE_SOURCE.set(source);
            if source {
                source_at = Some(source_counts());
            }
            let out_of_bytes = SPENT.load(Ordering::Relaxed) >= bytes_at_most;
            if !source && (out_of_bytes || began.elapsed() > span) {
                served = false;
                left = (all - at, if out_of_bytes { "bytes" } else { "time" });
                break;
            }
            // A placed texture whose memory is not mapped (not streamed in
            // yet, or streamed out again: the heap keeps tens of thousands
            // of such views) gets no host texture; looked at again soon (a
            // title writes a texture's view before its pages are mapped,
            // and the pass runs early in a frame). One of which some is
            // mapped (a texture streaming in: its smaller mips lie at the
            // start of its memory and arrive first) is uploaded with what
            // is there, and again when more is. (It was uploaded again
            // every 120 frames, changed or not; and asked by its first
            // page alone, one whose first page is the one missing counted
            // as not there.)
            // A slot uploaded whole is looked at again a few times
            // (`RECHECK_FRAMES`): the title writes a texture's view, and
            // may fill the texture's memory itself only afterwards, with
            // no descriptor write and nothing from the runtime to tell of
            // it. The host copy then kept what the memory held at the
            // first look for the rest of the run. The look reads 48 KiB;
            // only a changed texture is uploaded again.
            // `VICTORY_HEAP_RECHECK=0`: uploaded once, as before.
            // One found changed by such a look is looked at in the next frame
            // again: the textures left that change unnoticed are ones the
            // title paints all the time through another view of their pages
            // (all their blocks are shown at other addresses too), and each
            // was shown four frames late, over and over.
            let mut again_in = RECHECK_FRAMES[0];
            let mut found_changed = false;
            // The look count the upload's first look starts from ([`PAINTED`]).
            let mut looks_next = 0;
            if let Some((at, len, print, looks, uploaded)) = host.texture_slot_checked(index) {
                if crate::texture::fingerprint(at, len) == print {
                    HEAP_TEXTURES_RECHECKED[0].fetch_add(1, Ordering::Relaxed);
                    // (A texture found painted keeps its pace for good:
                    // From ProjectLeonida/mandy 8fb974878.)
                    match next_look(looks, recheck_frames(at, len)) {
                        Some((wait, looks)) => {
                            host.texture_slot_recheck(index, write, frame + wait, (at, len), print, looks, uploaded)
                        }
                        None => host.texture_slot_done(index, write, None),
                    }
                    continue;
                }
                if recheck_soon() {
                    again_in = 1;
                }
                // Painted through another view: looked at on a steady beat
                // from now on, at that memory under any slot
                // ([`painted_every`]; the next look still comes at once).
                // From ProjectLeonida/mandy 8fb974878
                if painted_every() > 0 {
                    looks_next = PAINTED;
                    again_in = again_in.min(painted_every());
                    painted_at(at);
                }
                found_changed = true;
                let n = HEAP_TEXTURES_RECHECKED[1].fetch_add(1, Ordering::Relaxed);
                if n < 200 || n.is_multiple_of(1000) {
                    // Whether its pages are the title's at other addresses
                    // too: what is written there is told of there alone.
                    let elsewhere = crate::inplace::shown_elsewhere(at as usize & !0xffff, (at + len) as usize);
                    let first = heap.handle(index).and_then(crate::descriptor::view).map_or(0, |view| match view {
                        View::Placed(false, _, desc) => crate::resource::first_mip(&desc),
                        _ => 0,
                    });
                    tracing::warn!(
                        first_level = first,
                        blocks_shown_elsewhere = elsewhere.len(),
                        slot = index,
                        address = format_args!("{at:#x}"),
                        bytes = len,
                        frames_after_upload = frame.saturating_sub(uploaded),
                        looks,
                        changed = n + 1,
                        "a texture picked by index changed after its upload with nothing to tell of it: uploaded again"
                    );
                }
            }
            let mut partly = None;
            let mut there = None;
            if let Some(View::Placed(false, resource, desc)) = heap.handle(index).and_then(crate::descriptor::view) {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let first = crate::resource::first_mip(&desc);
                let len = crate::resource::placed_bytes_from(&resource, first).unwrap_or(1);
                let mapped = crate::texture::mapped_bytes(address as *const u8, len as usize);
                if mapped == 0 {
                    passed[0] += 1;
                    HEAP_TEXTURES_AWAY.fetch_add(1, Ordering::Relaxed);
                    // Streamed out: what the slot showed is let go.
                    host.texture_slot_gone(index);
                    host.texture_slot_later(index, write, frame, most);
                    continue;
                }
                host.texture_slot_here(index);
                there = Some(mapped);
                if mapped < len {
                    if mapped <= host.texture_slot_mapped(index) {
                        passed[1] += 1;
                        HEAP_TEXTURES_PARTLY[0].fetch_add(1, Ordering::Relaxed);
                        host.texture_slot_later(index, write, frame, most);
                        continue;
                    }
                    if !crate::texture::committed(address as *const u8, 1) {
                        HEAP_TEXTURES_PARTLY[2].fetch_add(1, Ordering::Relaxed);
                    }
                    partly = Some(mapped);
                }
            }
            // A texture object the host renders to or writes holds the
            // host's own contents: nothing to bring up to date, and this
            // pass is no use of it (its host copy is made when something
            // uses it, and its slots then: `descriptor::make_waiting`).
            if let Some(View::Shader(object, _)) = heap.handle(index).and_then(crate::descriptor::view)
                && crate::resource::buffer_bytes(object as This).is_none()
                && !crate::resource::title_fills(object as This)
            {
                host.texture_slot_done(index, write, None);
                continue;
            }
            // From here on a host texture is made: not without room. The
            // slot stays due.
            // Not so a slot already made from this very view: its host
            // texture exists, and uploading it again takes none of the
            // card's memory. It was refused all the same, so a texture the
            // title filled after its first upload kept its empty host copy
            // from the moment the card reached the line, which is the first
            // world frame in eight launches of nine: the same slots were
            // found changed again at every pass and never uploaded (run
            // 179: 33,000 such findings), and the main character's face
            // had its colour only in the launches that entered the world
            // under the line. `VICTORY_REUPLOAD_WHEN_FULL=0`: refused, as
            // before.
            if !room && !source {
                let has_its_texture = reupload_when_full()
                    && heap.handle(index).is_some_and(|handle| host.texture_slot_made_from(index, handle));
                // Nor one without a host copy whose copy is made now in a gap
                // of a texture block that holds textures already: no more of
                // the card's memory (`VICTORY_ROOM_IN_BLOCKS=1`; from
                // edsuuu/VI-BR-PORT c174c244b).
                let in_gap = !has_its_texture && crate::pool::room_in_blocks() && made_in_gap(heap, index);
                // A new texture the title fills is made from its small levels
                // instead of waiting (`resource::make_small`): its slot shows
                // it, blurred, not the neutral texture or the texture it
                // showed before (black surfaces indoors); it grows when there
                // is room. From cxchhh/victory-gta6 9bbd30e1f.
                let small = !(has_its_texture || in_gap)
                    && if small_made >= SMALL_PER_PASS {
                        crate::resource::SMALL_WHY[7].fetch_add(1, Ordering::Relaxed);
                        false
                    } else if !crate::resource::small_room(memory) {
                        crate::resource::SMALL_WHY[8].fetch_add(1, Ordering::Relaxed);
                        false
                    } else {
                        match heap.handle(index).and_then(crate::descriptor::view) {
                            Some(View::Shader(object, _)) => crate::resource::make_small(object as This),
                            // A texture placed in the title's heap (what the
                            // title streams in, a face's skin among them):
                            // its resource, as `placed_texture` finds it.
                            Some(View::Placed(false, resource, desc)) if resource[0] != 1 => {
                                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                                crate::resource::texture_at(address, &resource).is_some_and(crate::resource::make_small)
                            }
                            ref other => {
                                crate::resource::SMALL_WHY[9].fetch_add(1, Ordering::Relaxed);
                                let kind = match other {
                                    None => 0,
                                    Some(View::Placed(false, ..)) => 1,
                                    Some(View::Unordered(..) | View::Placed(true, ..)) => 2,
                                    Some(_) => 3,
                                };
                                crate::resource::SMALL_NO_VIEW[kind].fetch_add(1, Ordering::Relaxed);
                                false
                            }
                        }
                    };
                if small {
                    small_made += 1;
                } else if !(has_its_texture || in_gap) {
                    refused += 1;
                    // Grey, not black, while held back (`VICTORY_HELD_GREY`).
                    if let Some(handle) = heap.handle(index) {
                        host.texture_slot_grey(index, handle);
                    }
                    if full_card_pass() {
                        // Held back for the frames of about four seconds
                        // (`most`), or until the card has room; the pass
                        // goes on, within a count that bounds one pass.
                        host.texture_slot_held(index, write, frame + most);
                        if refused > 1024 {
                            left = (all - at, "card without room");
                            break;
                        }
                    } else if refused > 256 {
                        left = (all - at, "card without room");
                        break;
                    }
                    continue;
                }
                if in_gap {
                    let n = HEAP_TEXTURES_IN_GAPS.fetch_add(1, Ordering::Relaxed) + 1;
                    if n == 1 || n.is_multiple_of(500) {
                        tracing::info!(
                            so_far = n,
                            slot = index,
                            baking,
                            "a texture past the room line is made in a free piece of a texture block that holds textures (VICTORY_ROOM_IN_BLOCKS=1)"
                        );
                    }
                }
                let n = HEAP_TEXTURES_REUPLOADED_FULL.fetch_add(u64::from(has_its_texture), Ordering::Relaxed) + 1;
                if has_its_texture && (n == 1 || n.is_multiple_of(500)) {
                    tracing::info!(
                        so_far = n,
                        slot = index,
                        "a texture already on the card is brought up to date although the card has no room for new ones"
                    );
                }
            }
            // (`VICTORY_RESIDENCY=1`: no new host texture or staging while
            // commit is short; after the unmapped slots above were let go.)
            if !crate::residency::admit_texture_pass(required) {
                served = false;
                left = (all - at, "commit short");
                break;
            }
            // A slot that shows the texture by an earlier view of it (one
            // from another level) goes on doing so until the upload of what
            // the new one shows has run.
            let shows_other = !baking
                && crate::resource::held_only()
                && heap.handle(index).is_some_and(|handle| host.texture_slot_shows_other(index, handle));
            // A slot that shows nothing of it yet, or something else, shows it
            // when the upload has run too.
            let new_to_slot = heap.handle(index).is_some_and(|handle| !host.texture_slot_made_from(index, handle));
            let late = !shows_other && !baking && crate::descriptor::host::show_after() && new_to_slot;
            // Else (`VICTORY_SHOW_AFTER` off, or baking) it shows it at once,
            // but only once the upload is recorded: made before that, a slot
            // whose staging buffer was then refused or put off (the pass
            // stops below and the slot stays due) showed the new, empty host
            // texture in place of what it showed, black until the retry.
            // (A slot made from this view already is made as before.)
            let made_later = !shows_other && !late && new_to_slot;
            // The view and the record it came from are read once: a flip
            // that shows the slot later refers to that record, not to one the
            // title wrote to the slot meanwhile. From Vice-Tay 4d6a744.
            let (view, upload_key) = match heap.handle(index) {
                Some(handle) if shows_other || late || made_later => crate::descriptor::host::view_and_key(handle),
                Some(handle) => (host.mirror(index, handle, true), 0),
                None => (None, 0),
            };
            let at_once = || {
                if (late || made_later)
                    && let Some(handle) = heap.handle(index)
                {
                    let _ = host.mirror(index, handle, true);
                }
            };
            let placed = view.as_ref().and_then(crate::descriptor::host::placed_texture);
            let resource = match placed.as_ref().or(view.as_ref()) {
                Some(&View::Shader(resource, _)) => resource as This,
                _ => {
                    at_once();
                    host.texture_slot_done(index, write, None);
                    continue;
                }
            };
            let texture = crate::resource::host_resource(resource);
            // No host texture could be made (out of memory): nothing was
            // uploaded, and the slot stays due, looked at again after 1, 2,
            // 4, ... frames. (Taken for a render target's, it was marked up
            // to date, and not looked at again until the title wrote it.)
            if texture.is_none() {
                // (A view of a buffer has no host texture and never will,
                // unless a texture is placed in its memory later: looked at
                // again like the others, but no failure to tell of. Run
                // diag1: 175,000 such tellings for some 780 slots, with no
                // allocation refused.)
                if crate::resource::buffer_bytes(resource).is_none() {
                    passed[2] += 1;
                    heap_texture_unmade(0, index);
                } else {
                    static OF_BUFFERS: AtomicU64 = AtomicU64::new(0);
                    let n = OF_BUFFERS.fetch_add(1, Ordering::Relaxed) + 1;
                    if n == 1 || n.is_multiple_of(50_000) {
                        tracing::info!(slot = index, so_far = n, "a slot picked by index views a buffer: no texture to upload");
                    }
                }
                host.texture_slot_later(index, write, frame, most);
                continue;
            }
            let title_fills = texture.is_some_and(crate::texture::title_written);
            if !title_fills {
                at_once();
                // a render target, a depth or unordered access texture: the host's own
                host.texture_slot_done(index, write, None);
                continue;
            }
            // A texture that has a staging buffer now is one draws read
            // through a table: they upload it, and check it at every
            // submission that samples it.
            let tabled = crate::texture::is_staged(resource);
            // The host copy holds these very bytes: nothing to upload.
            let first = match (&placed, &view) {
                (Some(_), Some(View::Placed(_, _, desc))) => crate::resource::first_mip(desc),
                _ => 0,
            };
            let same = !tabled && crate::texture::unchanged(resource, first);
            if same {
                HEAP_TEXTURES_SAME.fetch_add(1, Ordering::Relaxed);
                if shows_other && let Some(handle) = heap.handle(index) {
                    let _ = host.mirror(index, handle, true);
                }
                // Its bytes are in, or on the way there in a list before.
                if late && texture.is_some_and(crate::pool::fresh) && !crate::texture::ahead::there(resource) {
                    if let Some(handle) = heap.handle(index) {
                        host.texture_slot_show_after(list, index, handle, upload_key);
                    }
                } else {
                    at_once();
                }
                let again = partly.map(|mapped| (frame + 1, mapped));
                let memory = if again.is_none() && heap_recheck() { crate::texture::title_span(resource, first) } else { None };
                match memory {
                    Some((at, len)) => {
                        let print = crate::texture::fingerprint(at, len);
                        let again_in = again_in.min(recheck_frames(at, len)[0]);
                        // From ProjectLeonida/mandy 8fb974878
                        let (wait, looks) = first_look(at, again_in, looks_next);
                        host.texture_slot_recheck(index, write, frame + wait, (at, len), print, looks, frame);
                    }
                    None => host.texture_slot_done(index, write, again),
                }
                continue;
            }
            // The first upload of a texture no list has used: on a queue of
            // its own, and the slot shows it as soon as that has run.
            let ahead = if late && !tabled && texture.is_some_and(crate::pool::fresh) {
                crate::texture::ahead::take(resource, first, there.filter(|_| partly.is_none()).unwrap_or(u64::MAX))
            } else {
                None
            };
            if let Some(ahead) = &ahead {
                use crate::texture::ahead::Taken;
                let (Taken::New(job) | Taken::Known(job)) = ahead;
                if let Some(handle) = heap.handle(index) {
                    host.texture_slot_show_ahead(job, index, handle, upload_key);
                }
                if let Taken::New(job) = ahead {
                    crate::texture::ahead::send(job);
                }
            }
            let late = late && ahead.is_none();
            // Whether this list asked to bring the texture up to date before
            // (another slot of it, in this pass): then it records that upload,
            // and no staging buffer is made for this slot.
            let asked_before = list.used(resource as usize);
            if let Some(view) = &view
                && ahead.is_none()
            {
                // (What was found mapped of it a moment ago is not asked
                // again, unless the host copy may need more.)
                crate::texture::PICKING.set(Some(there.filter(|_| partly.is_none()).unwrap_or(u64::MAX)));
                let _ = crate::residency::take_staging_deferred();
                if crate::upstat::on() {
                    use crate::upstat::{MORE_MAPPED, NEW_TO_SLOT, PARTLY, RECHECK, SLOT};
                    let why = host.texture_slot_why(index);
                    let cause = if found_changed {
                        RECHECK
                    } else if why != 0 {
                        SLOT + why
                    } else if partly.is_some() {
                        if host.texture_slot_mapped(index) > 0 { MORE_MAPPED } else { PARTLY }
                    } else {
                        SLOT
                    };
                    crate::upstat::CAUSE.set(cause | if new_to_slot { NEW_TO_SLOT } else { 0 });
                }
                readable(list, sampled.kind, view);
                crate::texture::PICKING.set(None);
            }
            // A staging buffer refused or put off (`crate::residency`) leaves
            // the slot due: marking it served would lose its only retry.
            if ahead.is_none()
                && (crate::residency::take_staging_deferred() || crate::residency::upload_refused())
            {
                served = false;
                left = (all - at, "staging refused or put off");
                break;
            }
            let staged = crate::texture::staged(resource, there.is_none());
            // No staging buffer, and none of the reasons there is no need of
            // one (an upload ahead, which has its own; a table's texture; the
            // list's upload asked for by another slot; a texture the host
            // wrote, or one aliasing such): the upload buffer could not be
            // had (out of memory, which nothing else tells of), and nothing
            // was uploaded. It was counted as uploaded whole and the slot as
            // up to date, not looked at again until the title wrote its view:
            // black for good. It stays due, looked at again after 1, 2, 4,
            // ... frames, and shows what it showed meanwhile (nothing is
            // flipped or made below).
            if staged.is_none()
                && ahead.is_none()
                && !tabled
                && !asked_before
                && !crate::texture::host_wrote(resource as usize)
                && !crate::resource::has_alias(resource)
            {
                passed[2] += 1;
                heap_texture_unmade(1, index);
                host.texture_slot_later(index, write, frame, most);
                continue;
            }
            // The upload is recorded: a slot shown at once is made now.
            if made_later {
                at_once();
            }
            if let Some((since, waited, away)) = host.texture_slot_since(index) {
                use crate::texlate::{Kind, note};
                note(if waited { Kind::Waited } else { Kind::Ready }, since);
                note(Kind::Noticed, away);
            }
            if shows_other && let Some(handle) = heap.handle(index) {
                host.texture_slot_flip(list, index, handle, upload_key);
            }
            if late && let Some(handle) = heap.handle(index) {
                host.texture_slot_show_after(list, index, handle, upload_key);
            }
            #[cfg(feature = "diagnostics")]
            if crate::book::on()
                && let Some(texture) = texture.filter(|t| crate::pool::fresh(t))
            {
                use windows::core::Interface;
                let raw = texture.as_raw() as usize;
                let asked = crate::host::submissions();
                list.defer_host(move || {
                    let (started, finished) = crate::host::submissions();
                    crate::book::note(raw, || {
                        format!(
                            "; upload for slot {index} recorded at submissions {asked:?}, sent as submission {started} (finished {finished}) at {:.3} s",
                            crate::host::now_ms() as f64 / 1e3
                        )
                    });
                });
            }
            // A texture view the host refuses removes the device: name it.
            static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !GONE.load(Ordering::Relaxed)
                && let Some(why) = crate::descriptor::host::device_removed()
            {
                GONE.store(true, Ordering::Relaxed);
                let text: String = format!("{view:?}").chars().take(300).collect();
                tracing::error!(why, slot = index, "the host device went while textures picked by index were made ready; last: {text}");
                crate::host::log_removal_context();
                return;
            }
            // (None here: one of the reasons above, with nothing staged.)
            let (bytes, whole) = staged.unwrap_or((0, true));
            // Not all of it there: looked at again next frame, and from
            // then on as a slot with nothing new (a placed texture: until
            // more of it is mapped; a texture object at an address the
            // title mapped: again in 120 frames, as before).
            let again = match partly {
                Some(mapped) => Some((frame + 1, mapped)),
                None => (!whole).then_some((frame + 120, 0)),
            };
            if again.is_some() {
                HEAP_TEXTURES_PARTLY[1].fetch_add(1, Ordering::Relaxed);
            }
            if tabled {
                // Nothing was staged here, so nothing is counted or spent,
                // and the staging buffer stays: taking it away made the
                // next draw that reads the texture through a table stage,
                // detile and upload all of it once more.
                HEAP_TEXTURES_TABLED.fetch_add(1, Ordering::Relaxed);
                host.texture_slot_done(index, write, again);
                continue;
            }
            // Uploaded: the list holds the staging buffer until it has run;
            // a table read, or the next look at a texture not all mapped
            // yet, makes it anew. (Kept for those until now: every partly
            // streamed texture of the heap held a staging buffer of its full
            // size for good.)
            let memory = if again.is_none() && heap_recheck() {
                crate::texture::staged_memory(resource)
            } else {
                None
            };
            crate::texture::unstage(resource);
            SPENT.fetch_add(bytes, Ordering::Relaxed);
            since_asked += bytes;
            if room && since_asked >= 32 << 20 {
                since_asked = 0;
                room = crate::resource::room(crate::host::host().and_then(|h| h.video_memory()));
            }
            HEAP_TEXTURE_BYTES.fetch_add(bytes, Ordering::Relaxed);
            HEAP_TEXTURES.fetch_add(1, Ordering::Relaxed);
            match memory {
                // Whole and uploaded: looked at again (see above).
                Some((at, len)) => {
                    let print = crate::texture::fingerprint(at, len);
                    let again_in = again_in.min(recheck_frames(at, len)[0]);
                    // From ProjectLeonida/mandy 8fb974878
                    let (wait, looks) = first_look(at, again_in, looks_next);
                    host.texture_slot_recheck(index, write, frame + wait, (at, len), print, looks, frame);
                }
                None => host.texture_slot_done(index, write, again),
            }
        }
        crate::texture::BAKE_SOURCE.set(false);
        if let Some(before) = source_at.take() {
            source_came_to(before, &mut source_outcomes);
        }
        // What ended the passes, every five seconds (`PASS_ENDS`): the queue
        // holds tens of thousands of due slots through a cutscene, and this
        // says which bound keeps a pass from them.
        {
            let kind = match PASS_BUDGET.get() {
                None => 0,
                Some((_, _, false)) => 1,
                Some((_, _, true)) => 2,
            };
            let end = match left.1 {
                "" => 0,
                "time" => 1,
                "bytes" => 2,
                "staging refused or put off" => 3,
                "commit short" => 4,
                _ => 5,
            };
            let add = |i: usize, n: u64| PASS_ENDS[kind][i].fetch_add(n, Ordering::Relaxed);
            add(end, 1);
            add(6, all as u64);
            add(7, left.0 as u64);
            add(8, HEAP_TEXTURES.load(Ordering::Relaxed).saturating_sub(uploaded_before));
            add(9, began.elapsed().as_micros() as u64);
            static SAID_MS: AtomicU64 = AtomicU64::new(0);
            let now = crate::host::now_ms();
            let said = SAID_MS.load(Ordering::Relaxed);
            if now >= said + 5000 && SAID_MS.compare_exchange(said, now, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
                let line = |k: usize| {
                    let v: Vec<u64> = PASS_ENDS[k].iter().map(|c| c.swap(0, Ordering::Relaxed)).collect();
                    format!(
                        "{} passes: {} got through, ended by time {}, bytes {}, staging {}, commit {}, room {}; due {}, not reached {}, uploaded {}, {} ms",
                        v[..6].iter().sum::<u64>(),
                        v[0],
                        v[1],
                        v[2],
                        v[3],
                        v[4],
                        v[5],
                        v[6],
                        v[7],
                        v[8],
                        v[9] / 1000
                    )
                };
                tracing::info!(
                    frame,
                    "what ended the texture passes of the last five seconds: the frame's own, {}; early, {}; ahead of bakes, {}; staging pool {} MiB",
                    line(0),
                    line(1),
                    line(2),
                    crate::pool::memory()[1]
                );
            }
        }
        if !sources.is_empty() {
            let sources_uploaded = source_outcomes[0];
            let n = BAKE_SOURCES[0].fetch_add(1, Ordering::Relaxed) + 1;
            let waiting = BAKE_SOURCES[1].fetch_add(sources.len() as u64, Ordering::Relaxed) + sources.len() as u64;
            let uploaded = BAKE_SOURCES[2].fetch_add(sources_uploaded, Ordering::Relaxed) + sources_uploaded;
            let so: Vec<u64> = BAKE_SOURCES_LEFT
                .iter()
                .zip(&source_outcomes[1..])
                .map(|(total, one)| total.fetch_add(*one, Ordering::Relaxed) + one)
                .collect();
            let left = source_outcomes[2] + source_outcomes[3] + source_outcomes[4];
            if n <= 64 || n.is_power_of_two() || (left > 0 && n % 8 == 0) {
                let [buffers, bytes] = crate::texture::BAKE_SOURCE_BUFFERS.each_ref().map(|c| c.load(Ordering::Relaxed));
                tracing::info!(
                    frame,
                    waiting = sources.len(),
                    uploaded = sources_uploaded,
                    already_there = source_outcomes[1],
                    memory_not_mapped = source_outcomes[2],
                    mapped_in_part_nothing_new = source_outcomes[3],
                    else_left = source_outcomes[4],
                    passes_so = n,
                    already_there_so = so[0],
                    memory_not_mapped_so = so[1],
                    mapped_in_part_so = so[2],
                    else_left_so = so[3],
                    waiting_so = waiting,
                    uploaded_so = uploaded,
                    buffers_past_the_pool_so = buffers,
                    their_mb_so = bytes >> 20,
                    "a decoration bake's own sources waited in the queue: served first, ahead of the bake (VICTORY_BAKE_SOURCES=1)"
                );
            }
        }
        if baking && served {
            BAKE_SERVED.store(host.texture_news().0 + 1, Ordering::Relaxed);
        }
        if frame_pass && texspk_pass_ms().is_some() {
            PASS_FRAME_NANOS.fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        // What a bake samples and does not find on the card is baked as
        // nothing until the title bakes it again: the log says when the pass
        // ahead of one did not bring every due slot up to date, and why
        // (after edsuuu 66b0b721; slots whose memory is not mapped at all are
        // counted and not told of alone: the heap keeps thousands of those).
        if baking && (!served || refused > 0 || passed[1] > 0 || passed[2] > 0) {
            static LEFT: AtomicU64 = AtomicU64::new(0);
            let n = LEFT.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 64 || n.is_power_of_two() {
                tracing::info!(
                    frame,
                    due = all,
                    not_reached = left.0,
                    ended_by = left.1,
                    refused_for_room = refused,
                    memory_not_mapped = passed[0],
                    mapped_in_part_nothing_new = passed[1],
                    no_host_texture_or_staging = passed[2],
                    uploaded = HEAP_TEXTURES.load(Ordering::Relaxed).saturating_sub(uploaded_before),
                    ms = began.elapsed().as_millis() as u64,
                    passes_so = n,
                    "the pass ahead of a bake draw left due textures as they were: the bake may sample what is not on the card"
                );
            }
        }
    }

    /// For the frame listing, after a dropped dispatch's line: its group
    /// counts and the compute root arguments it was recorded with (root
    /// constants as hex dwords, root views with the title buffer they
    /// point into). A program that does not translate has no bindings to
    /// list; these say which memory it would have read and written (the
    /// ray-tracing structure builder passes its buffers this way).
    #[cfg(feature = "diagnostics")]
    fn list_dropped_roots(&self, groups: [u32; 3]) {
        crate::capture::op(0, || {
            use std::fmt::Write;
            let [x, y, z] = groups;
            let mut text = format!("  its roots ({x}x{y}x{z}):");
            for (slot, root) in self.compute.iter().enumerate() {
                match root {
                    Root::None => {}
                    Root::Table(a) => {
                        let _ = write!(text, " {slot}=table {a:#x}");
                    }
                    Root::Constants(v) => {
                        let _ = write!(text, " {slot}=constants {:x?}", &v[..v.len().min(48)]);
                    }
                    Root::View(a, _) => {
                        let _ = write!(text, " {slot}=view {a:#x}");
                        match crate::shadow::extent(*a) {
                            Some((start, len)) => {
                                let _ = write!(text, " in buffer {start:#x}+{len:#x}");
                            }
                            None => text.push_str(" in no buffer"),
                        }
                    }
                }
            }
            text
        });
    }

    /// Runs a dispatch on the host.
    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32, flags: u32) {
        // It may write the arguments a window holds clamped.
        self.window = None;
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            crate::list::bump(&DROPPED);
            crate::pipeline::note_drop(self.pipeline as This);
            return;
        }
        // The water's tiled light, left out in frames without water
        // (`VICTORY_WATER_LIGHT`). From edsuuu/VI-BR-PORT 8cb9a0d74.
        if crate::pipeline::skips_water_light(self.pipeline as This) {
            once!("the water's tiled light is left out in frames that draw no water (VICTORY_WATER_LIGHT=auto, the default; =1 always runs it)");
            return;
        }
        // The ray-tracing structure builder's stages run all or none.
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            crate::list::bump(&DROPPED);
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_why("a stage of the ray-tracing structure builder, which is off".to_owned());
                self.list_dropped_roots([x, y, z]);
            }
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            once!(
                pipeline = format_args!("{:#x}", self.pipeline),
                "a dispatch without a host pipeline dropped"
            );
            crate::list::bump(&DROPPED);
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_drop(self.pipeline as This);
                self.list_dropped_roots([x, y, z]);
            }
            return;
        };
        if !p.compute {
            once!("a dispatch with a graphics pipeline");
            return;
        }
        if !self.bind(list, p, true) {
            crate::list::bump(&DROPPED);
            // A stage of the structure builder that cannot be bound is a
            // dropped stage: the others stop too.
            if crate::pipeline::is_builder(self.pipeline as This) {
                crate::pipeline::builder_rests("one of its dispatches could not be bound");
            }
            return;
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| self.op_text(format!("dispatch {x}x{y}x{z}"), true));
        // `VICTORY_LOG_DISPATCH=<hash>[,<hash>..]`: every dispatch of those
        // programs with its views and constants, frame after frame (what a
        // temporal pass is given from one frame to the next).
        #[cfg(feature = "diagnostics")]
        {
            static ASKED: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
            let asked = ASKED.get_or_init(|| {
                std::env::var("VICTORY_LOG_DISPATCH")
                    .unwrap_or_default()
                    .split(',')
                    .map(|h| h.trim().to_owned())
                    .filter(|h| !h.is_empty())
                    .collect()
            });
            if !asked.is_empty()
                && let Some(s) = p.stages.first()
                && asked.contains(&s.shader.hash)
            {
                tracing::info!(
                    frame = crate::queue::presented() + 1,
                    text = self.op_text(format!("dispatch {x}x{y}x{z}"), true),
                    "dispatch asked about"
                );
            }
        }
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_builder(self.pipeline as This) {
            crate::capture::op(list as *const _ as usize, || format!("builder {}", p.name));
            self.list_dropped_roots([x, y, z]);
        }
        // Counted in threads: whole groups of them, and the program is told
        // how many of the last one run, where it asks (its `bind` set that to
        // all of them).
        let size = (flags & THREAD_DIMENSIONS != 0 && thread_dimensions())
            .then(|| p.stages.first().and_then(|s| s.translated().threads))
            .flatten();
        let threads = [x, y, z];
        let [x, y, z] = size.map_or(threads, |size| dispatch_groups(threads, size));
        if size.is_some() {
            if !crate::pipeline::is_builder(self.pipeline as This) {
                once!(pipeline = p.name, "a dispatch counted in threads that is not the structure builder's");
            }
            if let Some((param, word)) = compute_word(p, victory_shader::emit::USER_DISPATCH_THREADS_X) {
                // SAFETY: an open list; the root signature has the word.
                unsafe { list.list.SetComputeRoot32BitConstant(param, threads[0], word) };
            }
        }
        // From Whiplash-AMD 2026.11.30 (whiplash-amd-source.zip): a stage of
        // the structure builder reads what the stage before it stored (the
        // header's offsets, counters in scratch memory), and the console's
        // own code between them is not a call the host sees: with no barrier
        // the host card may run two stages at once ([`builder_barrier`]). The
        // first dispatch after the builder's waits for it the same way.
        // With `VICTORY_BVH_BARRIER=2` a builder dispatch keeps it only where
        // it depends on one before it ([`crate::bvh_barrier`]).
        if builder_barrier() {
            static AFTER_BUILDER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let builder = crate::pipeline::is_builder(self.pipeline as This);
            let key = std::ptr::from_ref(list) as usize;
            if builder || AFTER_BUILDER.load(Ordering::Relaxed) == key {
                let wait = !builder || !crate::bvh_barrier::narrow() || {
                    let (named, written) = self.builder_addresses(p);
                    crate::bvh_barrier::wait(key, self.pipeline as usize, &named, &written)
                };
                let barrier = D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                            pResource: std::mem::ManuallyDrop::new(None),
                        }),
                    },
                };
                if wait {
                    // SAFETY: an open list; a barrier that names no resource.
                    unsafe { list.list.ResourceBarrier(&[barrier]) };
                }
                AFTER_BUILDER.store(if builder { key } else { 0 }, Ordering::Relaxed);
            }
        }
        // SAFETY: an open list with everything set.
        unsafe { list.list.Dispatch(x, y, z) };
        self.dispatch_wrote(p);
        crate::list::bump(&DISPATCHED);
        // From edsuuu/VI-BR-PORT 8543bcab6
        crate::rtcalls::dispatched(p, Some([x, y, z]));
        // `VICTORY_COMPUTE_NAMES=1`: each program's first dispatch, by the
        // hash its "compute program" line names it with.
        {
            static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            static SEEN: std::sync::Mutex<Option<std::collections::HashSet<String>>> = std::sync::Mutex::new(None);
            if *ON.get_or_init(|| std::env::var_os("VICTORY_COMPUTE_NAMES").is_some_and(|v| v == "1"))
                && let Some(s) = p.stages.first()
                && SEEN
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get_or_insert_with(Default::default)
                    .insert(s.shader.hash.clone())
            {
                tracing::info!(hash = s.shader.hash, groups = ?[x, y, z], "compute program dispatched");
            }
        }
        if let Some(role) = p.stages.first().and_then(|s| s.shader.ambient)
            && crate::ambient::on()
            && self.ambient(list, p, role)
        {
            self.host_pipeline = 0;
            self.host_roots[1] = 0;
        }
        if p.stages.first().is_some_and(|s| s.shader.probe.is_some()) {
            self.light_probe(list, p, true);
        }
    }

    /// The stand-in for the indirect light after a dispatch of `p`
    /// (`crate::ambient`). Whether it recorded anything.
    fn ambient(&self, list: &HostList, p: &HostPipeline, role: crate::ambient::Role) -> bool {
        use crate::ambient::{AIR, DEPTH, RADIANCE, Role, Views};
        let Some(t) = p.stages.first().map(|s| s.translated()) else {
            return false;
        };
        if role == Role::Miss {
            return self.ambient_miss(list, p, t);
        }
        let entry = |kind: ResourceType, at: (u8, u32)| self.table_view(t, true, kind, at);
        let at = match role {
            // (The checkerboard variants' light is at LIGHT_CB.) // From
            // ReTerryDavis/ReVIctory b1d65e8bd
            Role::Resolve { cb } => crate::ambient::light_at(cb),
            Role::Radiance => RADIANCE,
            Role::Air | Role::Miss => AIR,
        };
        let Some((of, image)) = entry(ResourceType::Uav, at) else {
            once!(?role, "no stand-in for the indirect light: other tables (the image written)");
            return false;
        };
        // Only the resolve reads the depth: a view a shader reads through,
        // of the image's size. The other roles had the written image's view
        // bound in its place, which is not one (the debug layer's message
        // 646). (Hand-ported from megafork commit c05b44b3, Jeremy Goldberg.)
        let resolve = matches!(role, Role::Resolve { .. });
        let depth = match role {
            Role::Resolve { .. } => {
                // The depth plane, not the stencil's view the resolve has at
                // DEPTH (VICTORY_AMBIENT_TRUE_DEPTH); found nowhere, the view
                // at DEPTH as before. // From TaynanGT/Vice-Tay 292adb5,
                // ReTerryDavis/ReVIctory f7126d951, edsuuu 783b2e11d
                let found = if crate::ambient::true_depth() {
                    let found = self.ambient_depth(t);
                    if found.is_none() {
                        once!(?role, "stand-in for the indirect light: no view of the depth plane found, the view at DEPTH taken");
                    }
                    found
                } else {
                    None
                };
                let Some((seen, depth)) = found.or_else(|| entry(ResourceType::Srv, DEPTH)) else {
                    once!(?role, "no stand-in for the indirect light: other tables (the depth read)");
                    return false;
                };
                if (seen.Width, seen.Height) != (of.Width, of.Height) {
                    once!(?role, "no stand-in for the indirect light: a depth of another size");
                    return false;
                }
                Some(depth)
            }
            Role::Radiance | Role::Air | Role::Miss => None,
        };
        // (R32_UINT holding R9G9B9E5; R11G11B10_FLOAT.)
        let format = if resolve { 42 } else { 26 };
        let volume = of.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        if of.Format.0 != format || volume != (role == Role::Air) {
            once!(?role, format = of.Format.0, "no stand-in for the indirect light: another image");
            return false;
        }
        // The stencil plane, for the ambient key's words that look at what is
        // inside a room (`crate::ambient::key_needs_stencil`). // From
        // edsuuu/VIctory 783b2e11d
        let stencil = if resolve && crate::ambient::key_needs_stencil() {
            let found = self.ambient_stencil(t);
            if found.is_none() {
                once!(?role, "ambient key: no view of the stencil plane in the resolve; its words inside/room act on the whole screen or not at all");
            }
            found
        } else {
            None
        };
        // The resolve's pre-temporal radiance, for the typical light's tally
        // (VICTORY_RAW_LIGHT): a 2D R9G9B9E5 view of the image's size, else
        // the tally reads the written light as before. // From
        // ReTerryDavis/ReVIctory 81a5b56a3
        let raw_light = match role {
            Role::Resolve { cb } if crate::ambient::raw_light() => {
                let found = entry(ResourceType::Srv, crate::ambient::raw_light_at(cb))
                    .filter(|(d, _)| {
                        d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                            && d.Format.0 == 67
                            && (d.Width, d.Height) == (of.Width, of.Height)
                    })
                    .map(|(_, h)| h);
                if found.is_none() {
                    once!(?role, "VICTORY_RAW_LIGHT: no pre-temporal radiance view in the resolve; the written light tallied");
                }
                found
            }
            _ => None,
        };
        crate::ambient::after(list, role, &Views {
            image,
            depth,
            stencil,
            raw_light,
            size: [of.Width as u32, of.Height],
            slices: u32::from(of.DepthOrArraySize),
            depth_size: [of.Width as u32, of.Height],
            sky_kept: 0.0,
        })
    }

    /// The view of the scene's depth plane the diffuse resolve reads, for the
    /// stand-in (`crate::ambient::true_depth`). The view at
    /// `crate::ambient::DEPTH` if it is one (a variant of the program with
    /// its depth there); if it is a view of a stencil plane (the resolve the
    /// prison runs, 34fb51b8a0312e82: its depth plane is at
    /// `crate::ambient::TRUE_DEPTH`), the view the program reads elsewhere of
    /// the same texture's depth plane, that place first. Matched by texture,
    /// format and plane rather than by place alone, since other variants
    /// (the Series S profile's among them) may lay their tables out
    /// otherwise. `None`: neither. (After TaynanGT/Vice-Tay 292adb5,
    /// GPL-3.0-or-later; the place from ReTerryDavis/ReVIctory f7126d951.)
    fn ambient_depth(&self, t: &crate::pipeline::Translated) -> Option<(D3D12_RESOURCE_DESC, D3D12_GPU_DESCRIPTOR_HANDLE)> {
        use crate::ambient::{DEPTH, TRUE_DEPTH};
        let read = |at: (u8, u32)| {
            t.used.iter().any(|u| u.kind == ResourceType::Srv && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == at)
        };
        let bound = |at: (u8, u32)| -> Option<View> {
            if !read(at) {
                return None;
            }
            let Some(Root::Table(table)) = self.roots_ref(true).get(usize::from(at.0)) else {
                return None;
            };
            crate::descriptor::view(table.checked_add(u64::from(at.1) * 4)?)
        };
        match bound(DEPTH)? {
            View::Shader(_, desc) if !desc.is_some_and(|d| stencil_view(&d)) => {
                self.table_view(t, true, ResourceType::Srv, DEPTH)
            }
            View::Shader(texture, Some(stencil)) if texture != 0 => {
                let others = t
                    .used
                    .iter()
                    .filter(|u| u.kind == ResourceType::Srv && u.root == RootType::Table)
                    .map(|u| (u.slot, u.table_offset_dwords))
                    .filter(|at| *at != DEPTH && *at != TRUE_DEPTH);
                let at = std::iter::once(TRUE_DEPTH).chain(others).find(|&at| {
                    matches!(bound(at), Some(View::Shader(r, Some(d))) if r == texture && depth_companion(&stencil, &d))
                })?;
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| tracing::info!(?at, "stand-in for the indirect light: the resolve's depth plane read there"));
                self.table_view(t, true, ResourceType::Srv, at)
            }
            _ => None,
        }
    }

    /// The view of the scene's stencil plane the diffuse resolve has at
    /// `crate::ambient::DEPTH` (the resolve the prison runs, 34fb51b8a0312e82),
    /// for the ambient key's `inside` and `room` words; `None` if the view
    /// there is not of a stencil plane. (After edsuuu/VIctory 783b2e11d,
    /// which takes the view there unchecked.)
    fn ambient_stencil(&self, t: &crate::pipeline::Translated) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        use crate::ambient::DEPTH;
        let read = t
            .used
            .iter()
            .any(|u| u.kind == ResourceType::Srv && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == DEPTH);
        if !read {
            return None;
        }
        let Some(Root::Table(table)) = self.roots_ref(true).get(usize::from(DEPTH.0)) else {
            return None;
        };
        match crate::descriptor::view(table.checked_add(u64::from(DEPTH.1) * 4)?)? {
            View::Shader(texture, Some(d)) if texture != 0 && stencil_view(&d) => {
                self.table_view(t, true, ResourceType::Srv, DEPTH).map(|(_, handle)| handle)
            }
            _ => None,
        }
    }

    /// The stand-in for reflections after a dispatch of the miss program `p`
    /// (`crate::ambient`, `Role::Miss`; hand-ported from trustno1-coder/
    /// VIctory-NVIDIA 2db59d48 and 9f6fb779). Whether it recorded anything.
    ///
    /// What it looks at it only looks at ([`State::peek_view`]): making the
    /// host copies of all the program's textures and asking for their first
    /// levels at every dispatch, as a first port did, halved the frame rate
    /// (run m1). The usual places are looked at at each dispatch; the others
    /// of the tables once per program (and once more every 600 dispatches
    /// while no depth is known there), and remembered.
    fn ambient_miss(&self, list: &HostList, p: &HostPipeline, t: &crate::pipeline::Translated) -> bool {
        use crate::ambient::{ALPHA_KEPT, Alpha, MISS_ALPHA, MISS_DEPTH, MISS_LIGHT, MISS_OPAQUE, MissNote, Role, Views};
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_TYPELESS,
            DXGI_FORMAT_R32G8X24_TYPELESS,
        };
        // Which surfaces the program's rays are of (its first root
        // constant): water's reflections are left as they are (the depth
        // here is of what lies under it); the alpha layer's are followed
        // where the program has no depth (the sky bounded), with one too if
        // VICTORY_AMBIENT_SPECULAR_ALPHA=1, never if 0
        // (`crate::ambient::specular_alpha`).
        let alpha = crate::ambient::specular_alpha();
        let layer = t
            .used
            .iter()
            .find(|u| u.root == RootType::Constants)
            .and_then(|u| match self.roots_ref(true).get(usize::from(u.slot)) {
                Some(Root::Constants(c)) => c.first().copied(),
                _ => None,
            })
            .unwrap_or(u32::MAX);
        if !(layer == MISS_OPAQUE || (alpha != Alpha::Never && layer == MISS_ALPHA)) {
            crate::ambient::note_miss(MissNote::Water);
            return false;
        }
        let peek = |kind: ResourceType, at: (u8, u32)| self.peek_view(t, kind, at).and_then(|(found, _, _)| found);
        // The rays' image: 2D, R11G11B10.
        let rays = |d: &D3D12_RESOURCE_DESC| d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.Format.0 == 26;
        // The picture's depth: 2D, 32-bit, twice the rays' image each way,
        // and not a view of a stencil plane.
        let deep = |d: &D3D12_RESOURCE_DESC, of: &D3D12_RESOURCE_DESC| {
            d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                && matches!(
                    d.Format,
                    DXGI_FORMAT_R32_TYPELESS
                        | DXGI_FORMAT_R32_FLOAT
                        | DXGI_FORMAT_D32_FLOAT
                        | DXGI_FORMAT_R32G8X24_TYPELESS
                        | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
                )
                && d.Width.abs_diff(of.Width * 2) <= 1
                && u64::from(d.Height).abs_diff(u64::from(of.Height) * 2) <= 1
        };
        let depth_at = |at: (u8, u32), of: &D3D12_RESOURCE_DESC| match self.peek_view(t, ResourceType::Srv, at) {
            Some((Some((d, handle)), _, false)) if deep(&d, of) => Some((d, handle)),
            _ => None,
        };
        // Other places of the tables than the usual ones, per program: the
        // image's, the depth's, and the dispatches since they were looked for.
        type Places = (Option<(u8, u32)>, Option<(u8, u32)>, u32);
        static OTHER: std::sync::Mutex<Vec<(String, Places)>> = std::sync::Mutex::new(Vec::new());
        let other = |usual: Option<&D3D12_RESOURCE_DESC>| -> Places {
            let mut other = OTHER.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((_, places)) = other.iter_mut().find(|(name, _)| *name == p.name) {
                places.2 += 1;
                if places.1.is_some() || places.2 % 600 != 0 {
                    return *places;
                }
            }
            let places_of = |kind: ResourceType| {
                t.used
                    .iter()
                    .filter(move |u| u.kind == kind && u.root == RootType::Table)
                    .map(|u| (u.slot, u.table_offset_dwords))
            };
            let image = places_of(ResourceType::Uav).find(|at| peek(ResourceType::Uav, *at).is_some_and(|(d, _)| rays(&d)));
            let of = usual.copied().or_else(|| image.and_then(|at| peek(ResourceType::Uav, at)).map(|(d, _)| d));
            let depth = of.and_then(|of| places_of(ResourceType::Srv).find(|at| depth_at(*at, &of).is_some()));
            let places = (image, depth, 0);
            if let Some((_, old)) = other.iter_mut().find(|(name, _)| *name == p.name) {
                *old = places;
            } else if other.len() < 64 {
                other.push((p.name.clone(), places));
            }
            places
        };
        // Said once per program and thing missing (16 lines at most), with
        // what its tables hold, so one run names the places.
        let tables = |missing: &str| {
            static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
            let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            let key = format!("{} {missing}", p.name);
            if seen.len() >= 16 || seen.contains(&key) {
                return;
            }
            seen.push(key);
            let held: Vec<String> = t
                .used
                .iter()
                .filter(|u| u.root == RootType::Table && matches!(u.kind, ResourceType::Uav | ResourceType::Srv))
                .map(|u| {
                    let at = (u.slot, u.table_offset_dwords);
                    match self.peek_view(t, u.kind, at) {
                        Some((Some((d, _)), kind, stencil)) => format!(
                            "{:?}{:?} {kind} {}x{}x{} f{} dim{} mips{}{}",
                            u.kind,
                            at,
                            d.Width,
                            d.Height,
                            d.DepthOrArraySize,
                            d.Format.0,
                            d.Dimension.0,
                            d.MipLevels,
                            if stencil { " stencil" } else { "" }
                        ),
                        Some((None, kind, _)) => format!("{:?}{:?} {kind}", u.kind, at),
                        None => format!("{:?}{:?} no table", u.kind, at),
                    }
                })
                .collect();
            tracing::info!(
                program = %p.name,
                missing,
                tables = %held.join("; "),
                "reflections stand-in: CS_RayMiss dispatched, but its rays' image or depth was not found where looked for"
            );
        };
        let usual = peek(ResourceType::Uav, MISS_LIGHT).filter(|(d, _)| rays(d));
        let image = usual.or_else(|| other(None).0.and_then(|at| peek(ResourceType::Uav, at)).filter(|(d, _)| rays(d)));
        let Some((of, image)) = image else {
            crate::ambient::note_miss(MissNote::NotReady);
            tables("image");
            return false;
        };
        let depth = depth_at(MISS_DEPTH, &of).or_else(|| other(Some(&of)).1.and_then(|at| depth_at(at, &of)));
        if depth.is_none() {
            // The pass goes on without one: the light around, no direction.
            tables("depth (the pass runs without one: the light around, no direction)");
        }
        // The alpha layer unset: only without a depth, the sky bounded.
        let bounded = layer == MISS_ALPHA && alpha == Alpha::Bounded;
        if bounded && depth.is_some() {
            crate::ambient::note_miss(MissNote::Water);
            return false;
        }
        let ran = crate::ambient::after(list, Role::Miss, &Views {
            image,
            depth: depth.map(|(_, handle)| handle),
            stencil: None,
            raw_light: None,
            size: [of.Width as u32, of.Height],
            slices: 1,
            depth_size: depth.map_or([of.Width as u32, of.Height], |(d, _)| [d.Width as u32, d.Height]),
            sky_kept: if bounded { ALPHA_KEPT } else { 0.0 },
        });
        if ran {
            crate::ambient::note_miss(MissNote::Ran(layer, depth.is_none()));
        }
        ran
    }

    /// What a compute shader of the bound pipeline reads or writes through a
    /// table at (root parameter, dwords into the table), looked at only: no
    /// host copy is made and no level asked for (`table_view` does both).
    /// The host texture's description and the view's place in the bound view
    /// heap if the view is of the kind asked for and its texture is made;
    /// what kind of view the title put there; and whether it is a view of a
    /// depth-stencil texture's stencil plane (formats X32_TYPELESS_G8X24_UINT,
    /// X24_TYPELESS_G8_UINT, or a 2D view of plane 1: no depth). `None`: no
    /// such place, or no table bound.
    fn peek_view(
        &self,
        t: &crate::pipeline::Translated,
        kind: ResourceType,
        (slot, offset): (u8, u32),
    ) -> Option<(Option<(D3D12_RESOURCE_DESC, D3D12_GPU_DESCRIPTOR_HANDLE)>, String, bool)> {
        let heap = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This).host()).flatten()?;
        t.used.iter().find(|u| {
            u.kind == kind && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
        })?;
        let Some(Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
            return None;
        };
        // (The description's words are D3D12_SHADER_RESOURCE_VIEW_DESC's: its
        // union starts at word 4, so a 2D view's plane is word 6.)
        let stencil = |d: &[u32]| stencil_view(d);
        let view = crate::descriptor::view(table + u64::from(offset) * 4);
        let (resource, what, stencil) = match (&view, kind) {
            (Some(View::Shader(r, d)), ResourceType::Srv) => (Some(*r as This), "view".to_owned(), d.is_some_and(|d| stencil(&d))),
            (Some(View::Unordered(r, ..)), ResourceType::Uav) => (Some(*r as This), "written".to_owned(), false),
            // A view of a texture the title placed in its memory: its
            // resource, if one was made for it.
            (Some(View::Placed(false, resource, desc)), ResourceType::Srv) => {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let made = crate::resource::texture_at_made(address, resource);
                let what = format!(
                    "placed{} {:x?}",
                    if made.is_some() { "" } else { " (no resource made)" },
                    &resource[..8]
                );
                (made, what, stencil(&desc[..10]))
            }
            (Some(View::Shader(..)), _) => (None, "a view read, not written".to_owned(), false),
            (Some(View::Unordered(..)), _) => (None, "a view written, not read".to_owned(), false),
            (Some(View::Placed(true, ..)), _) => (None, "placed, written".to_owned(), false),
            (Some(View::Placed(false, resource, _)), _) => (None, format!("placed {:x?}", &resource[..8]), false),
            (Some(_), _) => (None, "another kind of view".to_owned(), false),
            (None, _) => (None, "no view".to_owned(), false),
        };
        let start = match self.ambient_tables.iter().find(|m| m.0 == slot) {
            Some(m) => m.1,
            None => self.user_value(true, slot, RootType::Table, 0),
        };
        let found = resource.filter(|r| !r.is_null()).and_then(crate::resource::made_copy).map(|host| {
            // SAFETY: a live resource.
            let desc = unsafe { host.texture.GetDesc() };
            (desc, heap.gpu_handle((start + offset * 4) / 32))
        });
        let what = if found.is_none() && resource.is_some() { format!("{what} (no host copy)") } else { what };
        Some((found, what, stencil))
    }

    /// The view a shader of the bound pipeline reads through a table, at
    /// (root parameter, dwords into the table): its texture's or buffer's
    /// description and its place in the bound view heap. Tables made afresh
    /// for the draw are found where they were made (`ambient_tables`).
    fn table_view(
        &self,
        t: &crate::pipeline::Translated,
        compute: bool,
        kind: ResourceType,
        (slot, offset): (u8, u32),
    ) -> Option<(D3D12_RESOURCE_DESC, D3D12_GPU_DESCRIPTOR_HANDLE)> {
        let heap = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This).host()).flatten()?;
        t.used.iter().find(|u| {
            u.kind == kind && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
        })?;
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return None;
        };
        // (The view the title put there is of the kind asked for: megafork
        // commit c05b44b3.)
        let resource = match (kind, crate::descriptor::view(table + u64::from(offset) * 4)?) {
            (ResourceType::Srv, View::Shader(r, _)) | (ResourceType::Uav, View::Unordered(r, ..)) => r,
            _ => return None,
        };
        let start = match self.ambient_tables.iter().find(|m| m.0 == slot) {
            Some(m) => m.1,
            None => self.user_value(compute, slot, RootType::Table, 0),
        };
        let host = crate::resource::host_resource(resource as This)?;
        // SAFETY: a live resource.
        let desc = unsafe { host.GetDesc() };
        Some((desc, heap.gpu_handle((start + offset * 4) / 32)))
    }

    /// The place in the bound view heap of the view a shader of the bound
    /// pipeline reads through a table at (root parameter, dwords into the
    /// table), whatever it views (buffers too).
    fn table_handle(
        &self,
        t: &crate::pipeline::Translated,
        compute: bool,
        kind: ResourceType,
        (slot, offset): (u8, u32),
    ) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        let heap = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This).host()).flatten()?;
        t.used.iter().find(|u| {
            u.kind == kind && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
        })?;
        let start = match self.ambient_tables.iter().find(|m| m.0 == slot) {
            Some(m) => m.1,
            None => self.user_value(compute, slot, RootType::Table, 0),
        };
        Some(heap.gpu_handle((start + offset * 4) / 32))
    }

    /// The light probe after a draw or dispatch (`crate::lightprobe`).
    fn light_probe(&mut self, list: &HostList, p: &HostPipeline, compute: bool) {
        use crate::lightprobe::{AVERAGE, BEFORE, LUX_IN, LUX_OUT, Role};
        let Some(stage) = p.stages.iter().find(|s| s.shader.probe.is_some()) else {
            return;
        };
        let t = stage.translated();
        let done = match (stage.shader.probe, compute) {
            (Some(Role::Exposure), false) => match (
                self.table_handle(t, false, ResourceType::Srv, AVERAGE),
                self.table_handle(t, false, ResourceType::Srv, BEFORE),
            ) {
                (Some(a), Some(b)) => crate::lightprobe::after_exposure(list, a, b),
                _ => {
                    once!("light probe: the exposure program's inputs are not where they were");
                    false
                }
            },
            (Some(Role::Lux), true) => match (
                self.table_handle(t, true, ResourceType::Srv, LUX_IN),
                self.table_handle(t, true, ResourceType::Uav, LUX_OUT),
            ) {
                (Some(a), Some(b)) => crate::lightprobe::after_lux(list, a, b),
                _ => {
                    once!("light probe: the lux program's views are not where they were");
                    false
                }
            },
            _ => false,
        };
        if done {
            self.host_pipeline = 0;
            self.host_roots[1] = 0;
        }
    }

    /// What a draw or dispatch runs, for the device-removed report
    /// (diagnostics): the pipeline, then per stage the user data it gets
    /// (with the view at that heap index, if one is), the host addresses
    /// of its root views and the views its tables name.
    #[cfg(feature = "diagnostics")]
    fn op_text(&self, kind: String, compute: bool) -> String {
        use std::fmt::Write;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return kind;
        };
        let mut text = format!("{kind} {}", p.name);
        // What it draws into (a dispatch writes through its views below).
        if !compute {
            let described = |t: usize| {
                crate::resource::host_made(t as This).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{t:#x} {}x{} f{}", d.Width, d.Height, d.Format.0)
                })
            };
            let targets: Vec<String> = self.targets.iter().filter_map(|&t| described(t)).collect();
            let _ = write!(text, " targets {targets:?} depth {:?} state [{}]", described(self.depth), p.state);
            // The title's scissor and viewport at this draw (the first of
            // each): the title draws what it sees through a
            // portal (a window, from inside a room) under the portal's
            // rectangle, and the listing did not say which draws those are.
            if let Some(r) = self.scissors.first() {
                let _ = write!(text, " scissor [{} {} {} {}]", r.left, r.top, r.right, r.bottom);
            }
            if let Some(v) = self.viewports.first() {
                let _ = write!(
                    text,
                    " viewport [{} {} {} {} depth {}..{}]",
                    v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth
                );
            }
        }
        let views = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten();
        for stage in &p.stages {
            let t = stage.translated();
            let _ = write!(text, " | {}:", stage.shader.hash);
            for u in &t.host.user_data {
                let v = match u.root {
                    RootType::Other(kind) => self.host_word(compute, kind, u.slot, u.dword, None),
                    _ => self.user_value(compute, u.slot, u.root, u.dword),
                };
                let _ = write!(text, " u{}={v:#x}", u.index);
                let index = if u.root == RootType::Table { v / 32 } else { v };
                if let Some(slot) = views.and_then(|h| h.describe_slot(index)) {
                    let _ = write!(text, " [heap {index}: {slot}]");
                }
            }
            for &(slot, _) in stage.root_cbvs.iter().chain(&stage.root_srvs).chain(&stage.root_uavs) {
                if let Some(Root::View(address, _)) = self.roots_ref(compute).get(usize::from(slot)) {
                    let host = crate::shadow::find(*address, 1)
                        .map(|s| (s.gpu(*address), s.left(*address)));
                    let _ = write!(text, " root{slot}={address:#x} host {host:#x?}");
                }
            }
        }
        let _ = write!(text, " tables {:?}", self.reads(compute));
        if !compute && !list_slots().is_empty() {
            text.push_str(&self.slots_text());
        }
        text
    }

    /// For the frame listing, after a draw whose shader `VICTORY_LIST_SLOTS`
    /// names: the heap slots it will pick textures from by index, and what
    /// the title and the host hold there (one `~slot` line each), with the
    /// words they were read from (`~raw` lines, to decode offline what is
    /// not decoded here).
    ///
    /// Where the slots are, for the title's character shaders
    /// (`PS_DeferredPedTexturedNC`, from their native code): in the small
    /// buffers and constants of the draw's own table (every word of those
    /// that names a texture view gets a line); in the material record, at
    /// the byte offset the draw's constants (table 1, dword 56) hold at
    /// 0x1c, of the buffer at table 0, dword 160; and in the record at the
    /// byte offset the second root constant holds of the buffer at table 0,
    /// dword 688. A word that is a small number by chance and names a
    /// texture gets a line too.
    #[cfg(feature = "diagnostics")]
    fn slots_text(&self) -> String {
        use std::fmt::Write;
        const MATERIALS: u32 = 160;
        const GLOBAL: u32 = 688;
        const DRAW_CONSTANTS: u32 = 56;
        let wanted = list_slots();
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return String::new();
        };
        let Some(stage) = p.stages.iter().find(|s| wanted.iter().any(|w| s.shader.hash.starts_with(w.as_str())))
        else {
            return String::new();
        };
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return String::new();
        };
        let t = stage.translated();
        let mut text = String::new();
        let entry = |slot: u8, dwords: u32| -> Option<View> {
            let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(slot)) else {
                return None;
            };
            crate::descriptor::view(table + u64::from(dwords) * 4)
        };
        let mut material = None;
        for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
            let label = format!("s{}+{}", u.slot, u.table_offset_dwords);
            let Some(view) = entry(u.slot, u.table_offset_dwords) else {
                let _ = write!(text, "\n    ~table {label} no view");
                continue;
            };
            let range = match &view {
                View::Constant(address, size) => Some((*address, u64::from(*size))),
                other => crate::descriptor::host::buffer_range(other),
            };
            match range {
                // A small buffer or constants: its words.
                Some((address, len)) if len <= 2048 => {
                    Self::slot_words(&mut text, heap, &label, address, len as usize);
                    if u.slot == 1 && u.table_offset_dwords == DRAW_CONSTANTS && len >= 0x20 {
                        let mut word = [0u8; 4];
                        if crate::host::read_into((address + 0x1c) as *const u8, &mut word) {
                            material = Some(u32::from_le_bytes(word));
                        }
                    }
                }
                Some(_) => {}
                // A texture read through the table: the title slot it sits in.
                None => {
                    let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(u.slot)) else {
                        continue;
                    };
                    match heap.index(table + u64::from(u.table_offset_dwords) * 4) {
                        Some(index) => text.push_str(&Self::slot_line(heap, &format!("table:{label}"), 0, index)),
                        None => {
                            let _ = write!(text, "\n    ~table {label} title=[{}]", view_state(Some(&view)));
                        }
                    }
                }
            }
        }
        let uses = |slot: u8, dwords: u32| {
            t.used.iter().any(|u| u.root == RootType::Table && u.slot == slot && u.table_offset_dwords == dwords)
        };
        if let Some(at) = material
            && uses(0, MATERIALS)
            && let Some((base, len)) = entry(0, MATERIALS).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~material record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "M", base + at, 64);
            }
            if at + 1936 + 512 <= len {
                Self::slot_words(&mut text, heap, "M+1936", base + at + 1936, 512);
            }
        }
        if uses(0, GLOBAL)
            && let Some(slot) = t.used.iter().find(|u| u.root == RootType::Constants).map(|u| u.slot)
            && let Some(Root::Constants(words)) = self.roots_ref(false).get(usize::from(slot))
            && let Some(&at) = words.get(1)
            && let Some((base, len)) = entry(0, GLOBAL).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~root constants {words:08x?}: record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "G", base + at, 64);
            }
        }
        text
    }

    /// Up to 512 bytes of title memory at `address` as hex words (a `~raw`
    /// line), and a `~slot` line for every word of them that names a
    /// texture view in `heap`.
    #[cfg(feature = "diagnostics")]
    fn slot_words(text: &mut String, heap: &crate::descriptor::Heap, label: &str, address: u64, len: usize) {
        use std::fmt::Write;
        let mut bytes = vec![0u8; len.min(512) & !3];
        if bytes.is_empty() || !crate::host::read_into(address as *const u8, &mut bytes) {
            let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}: unreadable");
            return;
        }
        let words: Vec<u32> =
            bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
        let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}:");
        for w in &words {
            let _ = write!(text, " {w:08x}");
        }
        for (i, &index) in words.iter().enumerate() {
            let names = index != 0
                && heap
                    .handle(index)
                    .and_then(crate::descriptor::view)
                    .as_ref()
                    .is_some_and(crate::descriptor::host::is_texture_view);
            if names {
                text.push_str(&Self::slot_line(heap, label, i * 4, index));
            }
        }
    }

    /// One `~slot` line: where the slot number was read (`from`, byte
    /// `at`), what the title's heap holds in slot `index` with the state
    /// of that texture ([`view_state`]), what the host slot was made from,
    /// and what the queue of textures picked by index knows of it.
    #[cfg(feature = "diagnostics")]
    fn slot_line(heap: &crate::descriptor::Heap, from: &str, at: usize, index: u32) -> String {
        let title = heap.handle(index).and_then(crate::descriptor::view);
        let host: String = heap
            .host()
            .and_then(|h| h.describe_slot(index))
            .unwrap_or_else(|| "none".into())
            .chars()
            .take(90)
            .collect();
        let queue = match heap.host() {
            Some(h) => h.texture_slot_state(index, crate::frame::current()),
            None => "no host heap".into(),
        };
        format!(
            "\n    ~slot from={from}+{at:#x} slot={index} title=[{}] host=[{host}] queue=[{queue}]",
            view_state(title.as_ref())
        )
    }

    /// A mesh draw under `VICTORY_MESH_TEST=scissor` rasterises one pixel:
    /// the scissors before it (`on`), the title's after it.
    fn mesh_scissor(&self, list: &HostList, on: bool) {
        if mesh_test() != 2 {
            return;
        }
        if on {
            let one = RECT { left: 0, top: 0, right: 1, bottom: 1 };
            crate::draw::scissors(list, &vec![one; self.scissors.len().max(1)]);
        } else if !self.scissors.is_empty() {
            crate::draw::scissors(list, &self.scissors);
        }
    }

    /// Runs a mesh dispatch of `x` groups on the host (the title's mesh
    /// programs are one-dimensional).
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, x: u32) {
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", x, 0);
        let ran = mesh_test() != 1
            && mesh_kept(self.pipeline)
            && self.prepare_for(list, false, true)
            && match list.list.cast::<ID3D12GraphicsCommandList6>() {
                Ok(l6) => {
                    #[cfg(feature = "diagnostics")]
                    list.note_op(|| self.op_text(format!("mesh {x}"), false));
                    self.mesh_scissor(list, true);
                    #[cfg(feature = "diagnostics")]
                    if let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) {
                        list.ran_indirect(p.pso.as_raw() as usize, &p.name, crate::host::indirects::DIRECT, x, &self.user);
                    }
                    // (The host takes 65,535 groups in a dimension: more is
                    // undefined there.)
                    if x > 65_535 {
                        once!(x, "a mesh dispatch of more groups than the host takes: cut");
                    }
                    // SAFETY: an open list with everything set.
                    unsafe { l6.DispatchMesh(x.min(65_535), 1, 1) };
                    self.drew(list, crate::pipeline::host_pipeline(self.pipeline as This));
                    self.mesh_scissor(list, false);
                    crate::list::bump(&DRAWN);
                    true
                }
                Err(_) => false,
            };
        if !ran {
            list.taint_queries();
            crate::list::bump(&DROPPED);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// The walls trace (`crate::host::walls_trace`): one log line per
    /// frame with the draws of its main pass (four or more colour targets)
    /// by scissor rectangle, and how often each of the title's culling
    /// programs was dispatched. The title clips what it draws
    /// through a window or door to that opening's rectangle while it holds
    /// the camera to be in a room (run 182, frame 1529: 1,386 draws under
    /// `531 0 1789 1337`); in a launch without the room's walls the same
    /// shot has no such rectangle (run 187, frame 1414). The line shows
    /// the frame in which that changes.
    fn walls_census(&self, p: &HostPipeline, compute: bool) {
        const CULL: [(&str, &str); 9] = [
            ("55679a0547649d0b", "tree"),
            ("89d08e561897d4e5", "tree_imposter"),
            ("9209777e8face9dd", "grass"),
            ("17af15c4015cb4b6", "prop"),
            ("fdd56d97a806bcca", "prop_nocull"),
            ("42f717f1b4d18e94", "simple"),
            ("1c4b3c0547e3e6fa", "slod"),
            ("9146291b38ea9ce1", "meshlet_args"),
            ("42683eebec081520", "depth_pyramid_cpu_occlusion"),
        ];
        type Census = (u64, std::collections::BTreeMap<[i32; 4], u32>, [u32; 9]);
        static CENSUS: std::sync::Mutex<Census> =
            std::sync::Mutex::new((u64::MAX, std::collections::BTreeMap::new(), [0; 9]));
        let frame = crate::frame::current();
        let mut census = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
        if census.0 != frame {
            let draws: u32 = census.1.values().sum();
            if draws > 0 {
                let mut rects: Vec<([i32; 4], u32)> = census.1.iter().map(|(r, n)| (*r, *n)).collect();
                rects.sort_unstable_by_key(|r| std::cmp::Reverse(r.1));
                let scissors: Vec<String> = rects
                    .iter()
                    .take(5)
                    .map(|(r, n)| format!("{} {} {} {} x{n}", r[0], r[1], r[2], r[3]))
                    .collect();
                let counts = census.2;
                let culling: Vec<String> = CULL
                    .iter()
                    .zip(counts)
                    .filter(|(_, n)| *n > 0)
                    .map(|(c, n)| format!("{}={n}", c.1))
                    .collect();
                tracing::info!(
                    frame = census.0,
                    main_pass_draws = draws,
                    rectangles = rects.len(),
                    scissors = ?scissors,
                    culling = ?culling,
                    "walls trace: the frame's main pass by scissor rectangle, and its culling dispatches"
                );
            }
            census.0 = frame;
            census.1.clear();
            census.2 = [0; 9];
        }
        if compute {
            for (i, c) in CULL.iter().enumerate() {
                if p.stages.iter().any(|s| s.shader.hash.as_str() == c.0) {
                    census.2[i] += 1;
                }
            }
        } else if self.targets.iter().filter(|&&t| t != 0).count() >= 4 {
            let r = self.scissors.first().map_or([0; 4], |r| [r.left, r.top, r.right, r.bottom]);
            *census.1.entry(r).or_insert(0) += 1;
        }
    }

    fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        if compute {
            &self.compute
        } else {
            &self.graphics
        }
    }

    /// Whether everything `readable` and the slot needed was there
    /// ([`readable`]'s answer; false without a view).
    fn table_entry(
        &mut self,
        list: &HostList,
        kind: ResourceType,
        host: &crate::descriptor::host::HostHeap,
        index: u32,
        handle: u64,
        frame: u64,
    ) -> bool {
        if let Some(view) = host.mirror(index, handle, true) {
            let settled = if kind == ResourceType::Srv && crate::host::srv_cache() {
                // SAFETY: a descriptor slot in title memory.
                let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
                self.readable_srv(list, words, &view)
            } else {
                readable(list, kind, &view)
            };
            // Up to date by this draw: not the texture pass's to make.
            host.tabled_in(index, crate::descriptor::host::is_texture_view(&view), frame);
            return settled;
        }
        self.untold(kind);
        false
    }

    /// A view of `kind` the walk of a stage's tables did not go through:
    /// with a storing stage, one of unordered access leaves what it writes
    /// declared nowhere ([`State::views_untold`]).
    fn untold(&mut self, kind: ResourceType) {
        if kind == ResourceType::Uav && STORES.get() {
            self.views_untold = true;
        }
    }

    /// [`State::table_entry`] of a table entry not made afresh, left out
    /// when this list did exactly it before and nothing it depends on changed
    /// since (`VICTORY_TABLES_MEMO`, [`EntryMemo`]).
    #[allow(clippy::too_many_arguments)]
    fn direct_entry(
        &mut self,
        list: &HostList,
        kind: ResourceType,
        host: &crate::descriptor::host::HostHeap,
        index: u32,
        handle: u64,
        frame: u64,
        mode: MemoMode,
    ) {
        if !mode.memo() || !memo_kind(kind) {
            if mode != MemoMode::Off {
                memo_count(MEMO_PASSED, 1);
            }
            self.table_entry(list, kind, host, index, handle, frame);
            return;
        }
        // SAFETY: a descriptor slot in title memory.
        let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let probe = EntryMemo {
            handle,
            words,
            kind: kind_code(kind),
            host: std::ptr::from_ref(host) as usize,
            index,
            list: std::ptr::from_ref(list) as usize,
            epoch: memo_epoch(list, mode),
            tested: TESTED_DEPTH.get().0,
            frame: frame as u32,
            views: crate::descriptor::views_changes(),
        };
        self.memo_entry(list, probe, host.quick_key(index), mode, |state| {
            state.table_entry(list, kind, host, index, handle, frame)
        }, || host.quick_key(index));
    }

    /// [`readable`] of table entry `handle` of a table made afresh before in
    /// this list, read as `kind`, left out as in [`State::direct_entry`]
    /// (no slot of the title's is made here: nothing but what `readable`
    /// depends on).
    fn fresh_entry(&mut self, list: &HostList, kind: ResourceType, handle: u64, frame: u64, mode: MemoMode) {
        let work = |state: &mut State| {
            let Some(view) = crate::descriptor::view(handle) else {
                state.untold(kind);
                return false;
            };
            if crate::host::srv_cache() && kind == ResourceType::Srv {
                // SAFETY: a descriptor slot in title memory.
                let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
                state.readable_srv(list, words, &view)
            } else {
                readable(list, kind, &view)
            }
        };
        if !mode.memo() || !memo_kind(kind) {
            if mode != MemoMode::Off {
                memo_count(MEMO_PASSED, 1);
            }
            work(self);
            return;
        }
        // SAFETY: a descriptor slot in title memory.
        let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let probe = EntryMemo {
            handle,
            words,
            kind: kind_code(kind) | FRESH_KIND,
            host: 0,
            index: 0,
            list: std::ptr::from_ref(list) as usize,
            epoch: memo_epoch(list, mode),
            tested: TESTED_DEPTH.get().0,
            frame: frame as u32,
            views: 0,
        };
        self.memo_entry(list, probe, None, mode, work, || None);
    }

    /// The memo itself: `work` (which answers whether all it needed was
    /// there) unless `probe` is what this list remembers at the place and,
    /// for a slot of the title's (`probe.host` not 0), `quick` is the key of
    /// the record. With `MemoMode::Check` the work is done all the same and
    /// what it recorded compared ([`HostList::recorded_probe`], the slot's
    /// key by `quick_now`, the depth target read).
    fn memo_entry(
        &mut self,
        list: &HostList,
        probe: EntryMemo,
        quick: Option<u64>,
        mode: MemoMode,
        work: impl FnOnce(&mut State) -> bool,
        quick_now: impl Fn() -> Option<u64>,
    ) {
        let at = memo_at(probe.handle);
        let memo = self.tables_memo.get_or_insert_with(|| vec![MemoSlot::default(); MEMO_SLOTS].into_boxed_slice());
        let slot = memo[at];
        let hit = memo_hit(&slot, &probe, quick);
        let tested = TESTED_DEPTH.get();
        if hit && mode != MemoMode::Check {
            if slot.depth {
                TESTED_DEPTH.set((tested.0, true));
            }
            memo_count(MEMO_HITS, 1);
            return;
        }
        let before = (hit && mode == MemoMode::Check).then(|| (list.recorded_probe(), quick_now()));
        TESTED_DEPTH.set((tested.0, false));
        let settled = work(self);
        let depth = TESTED_DEPTH.get().1;
        TESTED_DEPTH.set((tested.0, tested.1 || depth));
        if let Some((was, quick_was)) = before {
            memo_count(MEMO_HITS, 1);
            let now = list.recorded_probe();
            let quick_is = quick_now();
            if was != now || quick_was != quick_is || depth != slot.depth || !settled {
                memo_count(MEMO_MISMATCHES, 1);
                static SAID: AtomicU64 = AtomicU64::new(0);
                if SAID.fetch_add(1, Ordering::Relaxed) < 20 {
                    tracing::warn!(
                        handle = format_args!("{:#x}", probe.handle),
                        kind = probe.kind,
                        ?was,
                        ?now,
                        ?quick_was,
                        ?quick_is,
                        depth,
                        remembered_depth = slot.depth,
                        settled,
                        "tables memo (VICTORY_TABLES_MEMO=check): an entry it would have left out recorded something \
                         ([epoch, state moves, steps, first uses, refreshed, declared written])"
                    );
                }
            }
        } else {
            memo_count(MEMO_MISSES, 1);
        }
        let memo = self.tables_memo.get_or_insert_with(|| vec![MemoSlot::default(); MEMO_SLOTS].into_boxed_slice());
        memo[at] = if settled {
            // (The epoch as it is now: what this changed itself it need not
            // do again. The count of freed views as it was before: a view
            // freed meanwhile is seen at the next look.)
            MemoSlot { key: EntryMemo { epoch: memo_epoch(list, mode), ..probe }, depth }
        } else {
            memo_count(MEMO_UNSETTLED, 1);
            MemoSlot::default()
        };
    }

    /// [`readable`] of shader resource view `view`, recorded as `words`,
    /// unless this list did it since its [`HostList::write_epoch`] last
    /// moved on, for the same depth target tested ([`SrvReadable`]). Whether
    /// all it needed was there ([`readable`]).
    fn readable_srv(&mut self, list: &HostList, words: [u32; 3], view: &View) -> bool {
        let (tested, read) = TESTED_DEPTH.get();
        let epoch = list.write_epoch();
        let at = ((words[1] ^ words[2].rotate_left(7)) as usize) & 255;
        let cache = self.srv_readable.get_or_insert_with(|| Box::new([SrvReadable::default(); 256]));
        let e = cache[at];
        if e.words == words && e.tested == tested && e.epoch == epoch {
            if e.depth {
                TESTED_DEPTH.set((tested, true));
            }
            return e.settled;
        }
        TESTED_DEPTH.set((tested, false));
        let settled = readable(list, ResourceType::Srv, view);
        let depth = TESTED_DEPTH.get().1;
        TESTED_DEPTH.set((tested, read || depth));
        // (The epoch as it is now: what this changed itself it need not do
        // again.)
        cache[at] = SrvReadable { words, tested, epoch: list.write_epoch(), depth, settled };
        settled
    }

    /// The descriptors a shader reads through tables. Tables holding a
    /// constant buffer are made afresh for the draw in dynamic slots, with
    /// the constant data copied to upload memory when the list is
    /// submitted: the host wants constant buffers 256-byte aligned, the
    /// console only 16. Returns those tables' new byte offsets by root
    /// parameter; the other tables' slots are made from the title's.
    ///
    /// Within a list, the same table holding the same descriptors is made
    /// once: its constant data is copied at submission either way, and the
    /// big tables the world binds would otherwise take hundreds of slots per
    /// draw, wrapping the dynamic slots onto lists not yet submitted.
    pub(crate) fn tables(
        &mut self,
        list: &HostList,
        plan: &TablePlan,
        compute: bool,
    ) -> Few<(u8, u32), 16> {
        let mode = tables_memo();
        if mode == MemoMode::Off {
            let made = self.tables_walk(list, plan, compute, mode);
            // The list views' copies of the draw's tables, in one call
            // (`VICTORY_LIST_COPIES_BATCHED`; nothing to do without).
            crate::descriptor::host::flush_list_copies();
            return made;
        }
        let started = std::time::Instant::now();
        let made = self.tables_walk(list, plan, compute, mode);
        crate::descriptor::host::flush_list_copies();
        memo_walked(started.elapsed().as_nanos() as u64);
        made
    }

    /// [`State::tables`], with the tables memo's `mode`.
    fn tables_walk(
        &mut self,
        list: &HostList,
        plan: &TablePlan,
        compute: bool,
        mode: MemoMode,
    ) -> Few<(u8, u32), 16> {
        let mut fresh = [0u64; 4];
        let selected_slot = |mask: &[u64; 4], slot: u8| mask[usize::from(slot / 64)] & (1u64 << (slot % 64)) != 0;
        for group in &plan.groups {
            let slot = group.slot;
            let needs_snapshot = group.has_cbv
                || match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::Table(table)) => self.heap_of(table).is_some_and(|heap| {
                        heap.host()
                            .is_some_and(|host| group.needs_snapshot(heap, host.count(), table))
                    }),
                    _ => false,
                };
            if needs_snapshot {
                fresh[usize::from(slot / 64)] |= 1u64 << (slot % 64);
            }
        }
        // From ReTerryDavis/ReVIctory 925ac0a32: the table's heap found once
        // per table rather than once per entry, and the frame read once.
        let frame = crate::frame::current();
        let mut last: (usize, Option<(u64, &'static crate::descriptor::Heap)>) = (usize::MAX, None);
        for &(g, e) in &plan.direct {
            let group = &plan.groups[g];
            if selected_slot(&fresh, group.slot) {
                continue;
            }
            if last.0 != g {
                let resolved = match self.roots_ref(compute).get(usize::from(group.slot)) {
                    Some(&Root::Table(table)) => self.heap_of(table).map(|heap| (table, heap)),
                    _ => None,
                };
                last = (g, resolved);
            }
            let Some((table, heap)) = last.1 else {
                self.untold(group.entries[e].kind);
                continue;
            };
            let u = &group.entries[e];
            let handle = table + u64::from(u.table_offset_dwords) * 4;
            // (An entry past the table's heap: as before, whichever heap holds it.)
            let heap = if heap.index(handle).is_some() { Some(heap) } else { self.heap_of(handle) };
            let Some(heap) = heap else {
                self.untold(u.kind);
                continue;
            };
            let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
                self.untold(u.kind);
                continue;
            };
            self.direct_entry(list, u.kind, host, index, handle, frame, mode);
        }
        let mut made = Few::default();
        for group in &plan.groups {
            let slot = group.slot;
            if !selected_slot(&fresh, slot) {
                continue;
            }
            // (A table of unordered access views not gone through,
            // `VICTORY_INDIRECT_BATCH=4`.)
            let untold = group.has_uav && STORES.get();
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                self.views_untold |= untold;
                continue;
            };
            let entries = &group.entries;
            let Some(heap) = self.heap_of(table) else {
                self.views_untold |= untold;
                continue;
            };
            if heap.samplers() || (table - heap.start) % 32 != 0 {
                self.views_untold |= untold;
                continue;
            }
            let Some(host) = heap.host() else {
                self.views_untold |= untold;
                continue;
            };
            let mut selected: Few<u32, 16> = Few::default();
            for index in &group.indexed {
                let constant = self.user_value(
                    compute,
                    index.constant_slot,
                    RootType::Constants,
                    index.constant_dword,
                );
                // The shader adds i32 byte offsets and shifts by 5.
                selected.push(index.byte_offset.wrapping_add(constant << index.shift) / 32);
            }
            if selected.len() > 1 {
                selected.sort_unstable();
                selected.dedup();
            }
            let n = (group.max_dword / 8).max(selected.last().copied().unwrap_or(0)) + 1;
            let last = table.checked_add(u64::from(n - 1) * 32);
            if n > crate::descriptor::host::DYNAMIC
                || last.and_then(|handle| heap.index(handle)).is_none()
            {
                once!(slot, n, "fresh descriptor table exceeds the available span");
                self.views_untold |= untold;
                continue;
            }
            // The table and what its entries hold (record words).
            let key = {
                let mut h = RecordHash::default();
                for k in 0..n {
                    let at = table + u64::from(k) * 32;
                    // SAFETY: a descriptor slot in title memory.
                    h.add(unsafe { (at as *const [u32; 3]).read_unaligned() });
                }
                (table, n, h.0)
            };
            // Who reads of it, and as what, as far as [`readable`] goes by it.
            let reader = ReadyReader {
                plan: std::ptr::from_ref(plan) as usize,
                tested_depth: TESTED_DEPTH.get().0,
                direct_len: plan.direct.len(),
                stores: STORES.get(),
                depth: false,
            };
            if let Some(known) = self.fresh_tables.get_mut(&key) {
                let first = known.first;
                // This reader had it brought up to date, and nothing in the
                // list changed since: nothing to do again.
                let once = ready_once() && selected.is_empty() && !group.has_uav;
                if once && let Some(depth) = known.find_ready(list.write_epoch(), &reader) {
                    if depth {
                        TESTED_DEPTH.set((reader.tested_depth, true));
                    }
                    made.push((slot, first * 32));
                    continue;
                }
                let depth_before = TESTED_DEPTH.get();
                TESTED_DEPTH.set((depth_before.0, false));
                let cached = crate::host::srv_cache();
                for u in entries.iter().filter(|u| u.kind != ResourceType::Cbv) {
                    let handle = table + u64::from(u.table_offset_dwords) * 4;
                    self.fresh_entry(list, u.kind, handle, frame, mode);
                }
                for &k in selected.iter() {
                    if group.entry(k).is_some() {
                        continue;
                    }
                    let handle = table + u64::from(k) * 32;
                    if let Some(view) = crate::descriptor::view(handle)
                        && let Some(kind) = view_kind(&view)
                    {
                        if cached && kind == ResourceType::Srv {
                            // SAFETY: a descriptor slot in title memory.
                            let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
                            self.readable_srv(list, words, &view);
                        } else {
                            readable(list, kind, &view);
                        }
                    }
                }
                let depth = TESTED_DEPTH.get().1;
                TESTED_DEPTH.set((depth_before.0, depth_before.1 || depth));
                if once && let Some(known) = self.fresh_tables.get_mut(&key) {
                    // (The epoch as it is now: what this changed itself it
                    // need not do again.)
                    known.note_ready(list.write_epoch(), reader, depth);
                }
                made.push((slot, first * 32));
                continue;
            }
            let Some(first) = self.take_slots(std::ptr::from_ref(heap) as usize, host, n) else {
                // No room: the draw must not run with the title's own
                // offsets (slots never made for it); `bind` drops it.
                made.push((slot, u32::MAX));
                continue;
            };
            self.fresh_tables.insert(key, FreshTable { first, epoch: 0, first_ready: None, ready: Vec::new() });
            // The title's own slots of this table: what the draw reads of
            // them it brings up to date here, in the dynamic slots.
            let title_first = heap.index(table).filter(|first| first + n <= host.count());
            // They are such a table's, whatever they hold. (Of a big one,
            // which may lie over slots shaders pick by index, only the ones
            // the shader names.)
            if let Some(title) = title_first {
                for k in (0..n).filter(|&k| n <= 64 || group.entry(k).is_some()) {
                    host.slot_tabled(title + k);
                }
            }
            let list_views = crate::descriptor::host::list_views();
            if self.recording == 0 {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                self.recording = NEXT.fetch_add(1, Ordering::Relaxed);
            }
            let recording = self.recording;
            // The whole range: a shader may index past the entries its
            // used-resource list names (descriptor arrays).
            for k in 0..n {
                let index = first + k;
                // A view this list has made before: its descriptor copied,
                // and nothing more if nothing changed in the list since.
                if list_views
                    && let Some(words) = crate::descriptor::record_at(table + u64::from(k) * 32)
                    && let Some(mut listed) = host.make_listed(recording, words, index)
                {
                    let kind = group
                        .entry(k)
                        .map(|u| u.kind)
                        .or_else(|| selected.binary_search(&k).ok().and(listed.kind));
                    let was = (listed.ready, listed.tabled);
                    if let Some(kind) = kind {
                        let tested = TESTED_DEPTH.get();
                        if kind == ResourceType::Srv && listed.ready.0 == list.write_epoch() && listed.ready.1 == tested.0 {
                            if listed.ready.2 {
                                TESTED_DEPTH.set((tested.0, true));
                            }
                        } else if let Some(view) = crate::descriptor::host::listed_view(recording, words) {
                            TESTED_DEPTH.set((tested.0, false));
                            readable(list, kind, &view);
                            let depth = TESTED_DEPTH.get().1;
                            TESTED_DEPTH.set((tested.0, tested.1 || depth));
                            if kind == ResourceType::Srv {
                                listed.ready = (list.write_epoch(), tested.0, depth);
                            }
                        } else {
                            self.untold(kind);
                        }
                    }
                    if let Some(title) = title_first
                        && listed.texture
                        && listed.tabled != Some((title + k, kind.is_some()))
                    {
                        listed.tabled = Some((title + k, kind.is_some()));
                        host.texture_slot_tabled(title + k, kind.is_some());
                        if kind.is_some() {
                            host.mirror_after(list, title + k, table + u64::from(k) * 32);
                        }
                    }
                    if was != (listed.ready, listed.tabled) {
                        crate::descriptor::host::note_listed(recording, words, listed);
                    }
                    continue;
                }
                let used = group.entry(k);
                match crate::descriptor::view(table + u64::from(k) * 32) {
                    Some(View::Constant(address, size)) => {
                        // Renderer port 5: title memory in place is the
                        // card's to read where it is; nothing is copied.
                        if crate::port_cbv::in_place_on() {
                            match crate::shadow::find(address, u64::from(size)).filter(|s| s.in_place()) {
                                Some(shadow) => {
                                    if host.constant_raw_at(index, &shadow.buffer, shadow.gpu(address), size) {
                                        crate::port_cbv::in_place(size);
                                        continue;
                                    }
                                    crate::port_cbv::copied(false);
                                }
                                None => crate::port_cbv::copied(true),
                            }
                        }
                        // On the host copy of the title memory, read when
                        // the draw runs, in the queue's order
                        // (`VICTORY_DIRECT_CONSTANTS=1`).
                        // From edsuuu/VI-BR-PORT 1dd5a9cab
                        if let Some((buffer, gpu)) = direct_constant(list, address, size) {
                            host.constant_at(index, &buffer, gpu, size);
                            continue;
                        }
                        let Some((buffer, gpu, to)) = list.scratch_held(u64::from(size)) else {
                            host.make_null(index);
                            continue;
                        };
                        let slot = (std::ptr::from_ref(heap) as usize, index);
                        list.defer_constants(to, address as *const u8, size as usize, slot);
                        host.constant_at(index, &buffer, gpu, size);
                    }
                    Some(view) => {
                        host.make_at(index, &view);
                        let kind = used.map(|u| u.kind).or_else(|| {
                            selected.binary_search(&k).ok().and_then(|_| view_kind(&view))
                        });
                        if let Some(kind) = kind {
                            readable(list, kind, &view);
                        }
                        // The title's slot is a table's: out of the queue
                        // of textures picked by index if the draw read it
                        // (its texture is up to date now), and made in
                        // place as the texture pass would have made it,
                        // for a shader that picks it by index all the same.
                        if let Some(title) = title_first
                            && crate::descriptor::host::is_texture_view(&view)
                        {
                            host.texture_slot_tabled(title + k, kind.is_some());
                            if kind.is_some() {
                                host.mirror_after(list, title + k, table + u64::from(k) * 32);
                            }
                        }
                    }
                    None => {
                        host.make_null(index);
                        if used.is_some() {
                            once!(slot, "a table entry without a view");
                        }
                    }
                }
            }
            made.push((slot, first * 32));
        }
        made
    }

    /// The first draws, at debug level: what they bind and read
    /// (diagnostics builds).
    #[cfg(feature = "diagnostics")]
    fn trace(&self, kind: &str, count: u32, first: u32) {
        static TRACED: AtomicU64 = AtomicU64::new(0);
        if !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let listed = crate::capture::listed(crate::queue::presented() + 1);
        let logged = listed || TRACED.fetch_add(1, Ordering::Relaxed) < 64;
        let targets: Vec<String> = self
            .targets
            .iter()
            .filter_map(|&t| crate::resource::host_made(t as This))
            .map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!("{}x{} f{}", d.Width, d.Height, d.Format.0)
            })
            .collect();
        let v = self.vertex[0];
        let line = format!(
            "{kind} {count} from {first} topology {} pipeline {:#x} targets {targets:?} vb {:#x}+{} stride {} reads {:?}",
            self.topology,
            self.pipeline,
            v.address,
            v.size,
            v.stride,
            self.reads(false)
        );
        if logged {
            tracing::debug!("draw {line}");
        }
        let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
        if frame.len() < 256 {
            frame.push(line);
        }
    }

    /// What a draw's shaders read, one line per used resource (diagnostics
    /// builds).
    #[cfg(feature = "diagnostics")]
    fn reads(&self, compute: bool) -> Vec<String> {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return vec!["no host pipeline".into()];
        };
        let mut out = Vec::new();
        for stage in &p.stages {
            let t = stage.translated();
            for u in &t.used {
                let what = match (u.root, self.roots_ref(compute).get(usize::from(u.slot))) {
                    (RootType::Table, Some(Root::Table(table))) => {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        describe(crate::descriptor::view(handle).as_ref())
                    }
                    (root, _) => format!("{root:?}"),
                };
                out.push(format!(
                    "{} {:?} s{}+{}: {what}",
                    stage.shader.hash, u.kind, u.slot, u.table_offset_dwords
                ));
            }
        }
        out
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("draw", vertices, first);
        let ready = self.prepare(list, false);
        // A pipeline with the rectangle geometry stage draws the title's
        // vertices as they are; any other gets its rectangles expanded.
        let rects = self.topology == RECTANGLES && !self.completes_rects();
        let ran = ready && (!rects || self.rectangles(list, vertices, first));
        if ran {
            // Rectangles were expanded into their own vertex buffers.
            let (count, from) = if rects {
                (vertices / 3 * 6, 0)
            } else {
                (vertices, first)
            };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("draw {count}x{instances}"), false));
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawInstanced(count, instances, from, first_instance)
            };
            self.drew(list, crate::pipeline::host_pipeline(self.pipeline as This));
            crate::list::bump(&DRAWN);
        }
        if !ran {
            list.taint_queries();
            crate::list::bump(&DROPPED);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// Whether the bound pipeline completes rectangles itself, in the
    /// geometry stage rectangle pipelines get (`HostPipeline::rects`).
    fn completes_rects(&self) -> bool {
        crate::pipeline::host_pipeline(self.pipeline as This).is_some_and(|p| p.rects)
    }

    /// Binds vertex buffers holding the rectangles of vertices `first..first
    /// + count` as triangles, made when the list is submitted.
    fn rectangles(&self, list: &HostList, count: u32, first: u32) -> bool {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        let rects = u64::from(count / 3);
        for slot in 0..32 {
            let elements: Vec<(u32, u32)> = p
                .inputs
                .iter()
                .filter(|e| e.slot == slot && !e.per_instance)
                .map(|e| (e.offset, e.format))
                .collect();
            if elements.is_empty() {
                continue;
            }
            let v = self.vertex[slot as usize];
            let stride = u64::from(v.stride);
            let from = v.address + u64::from(first) * stride;
            if v.address == 0
                || stride == 0
                || !vertices_fit(first, count, stride, u64::from(v.size))
                || crate::shadow::find(from, rects * 3 * stride).is_none()
            {
                once!(slot, "rectangle vertices outside their buffer");
                return false;
            }
            // A piece's address (`VICTORY_PIECES`) is no memory: its system copy is read.
            let from = crate::pieces::readable(from, rects * 3 * stride, crate::pieces::Reader::Rects);
            let Some((gpu, to)) = list.scratch(rects * 6 * stride) else {
                return false;
            };
            let (from, to, stride) = (from as usize, to as usize, stride as usize);
            let n = rects as usize;
            list.defer_host_read(from, n * 3 * stride, move || {
                // The vertices are read through the kernel, at submission; in
                // place only if that fails, with no change of mapping under
                // the read (see `crate::watch::title_memory_reading`): while
                // the world streams a change is under way most of the time,
                // and this is the thread that submits.
                let mut read = vec![0u8; n * 3 * stride];
                let held = (!crate::host::read_into(from as *const u8, &mut read)).then(crate::watch::title_memory_reading);
                // SAFETY: the vertices lie in a title buffer (checked when
                // recorded) and the scratch memory is the list's.
                let (src, dst) = unsafe {
                    (
                        if held.is_some() { std::slice::from_raw_parts(from as *const u8, n * 3 * stride) } else { &read[..] },
                        std::slice::from_raw_parts_mut(to as *mut u8, n * 6 * stride),
                    )
                };
                crate::primitive::expand_rects(src, dst, stride, &elements);
            });
            let view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: gpu,
                SizeInBytes: (rects * 6 * stride as u64) as u32,
                StrideInBytes: v.stride,
            };
            // SAFETY: an open list; the view names live scratch memory.
            unsafe { list.list.IASetVertexBuffers(slot, Some(&[view])) };
        }
        true
    }

    pub(crate) fn draw_indexed(
        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("indexed", indices, first);
        // Indexed rectangles are drawn by the rectangle geometry stage
        // alone (nothing expands them on the CPU).
        let lost = self.topology == RECTANGLES && !self.completes_rects();
        if lost {
            once!("indexed rectangles not drawn");
        }
        let ran = !lost && self.prepare(list, true);
        if ran {
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("indexed {indices}x{instances}"), false));
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawIndexedInstanced(indices, instances, first, base, first_instance)
            };
            self.drew(list, crate::pipeline::host_pipeline(self.pipeline as This));
            crate::list::bump(&DRAWN);
        }
        if !ran {
            list.taint_queries();
            crate::list::bump(&DROPPED);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }
}

impl State {
    /// Shaders that can write buffers were recorded: arguments may be others
    /// from here on.
    fn buffers_written(&mut self) {
        self.end_lean(RUN_DISPATCH);
        self.quiet = false;
        self.lead_clean = None;
        match &mut self.batch {
            Some(batch) if batches() == 2 => batch.wrote = true,
            batch => {
                if batch.take().is_some() {
                    batch_count(BATCH_STORED);
                }
            }
        }
    }

    /// [`State::buffers_written`] for a dispatch of `p`: with
    /// `VICTORY_INDIRECT_BATCH=4` the open batch stays open past it if all
    /// it can store is declared ([`State::stores_told`]).
    fn dispatch_wrote(&mut self, p: &HostPipeline) {
        if batches() != 4 {
            return self.buffers_written();
        }
        self.end_lean(RUN_DISPATCH);
        self.quiet = false;
        self.lead_clean = None;
        self.stores_told(p);
    }

    /// With `VICTORY_INDIRECT_BATCH=4`: a dispatch or draw of `p` was
    /// recorded whose shaders may store to buffers. Whether the open batch
    /// stays open past it: only if all it can store goes through views the
    /// list was told of when it was bound ([`stores_declared`]), and the
    /// bind went through all of them ([`State::views_untold`]); what it may
    /// have written is then known by address when a record is asked for
    /// ([`HostList::shaders_wrote_since`]). From ProjectLeonida/mandy
    /// 6b4a4fe612 (`stores_told`).
    fn stores_told(&mut self, p: &HostPipeline) {
        let declared = if self.views_untold {
            Err(UNDECLARED_UNTOLD)
        } else {
            stores_declared(p, crate::pipeline::is_builder(self.pipeline as This))
        };
        match declared {
            Ok(()) => {
                if let Some(batch) = &mut self.batch {
                    batch.wrote = true;
                }
            }
            Err(why) => {
                if self.batch.take().is_some() {
                    batch_count(BATCH_UNDECLARED_ALL);
                    BATCH_UNDECLARED[why].fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }

    /// A draw with the pipeline `p` was recorded (as [`State::buffers_written`]
    /// if its shaders can store to buffers).
    fn drew(&mut self, list: &HostList, p: Option<&HostPipeline>) {
        self.drew_any = true;
        if p.is_none_or(|p| p.stages.iter().any(|stage| stage.translated().stores)) {
            // (With `VICTORY_INDIRECT_BATCH=4` a known pipeline's stores are
            // told apart by address, if they are all declared.)
            match p {
                Some(p) if batches() == 4 => self.stores_told(p),
                _ => {
                    if self.batch.take().is_some() {
                        batch_count(BATCH_STORED);
                    }
                }
            }
            self.end_lean(RUN_STORE);
            self.dirty(DREW);
        }
        if p.is_none_or(|p| p.stages.iter().any(|stage| stage.translated().writes)) {
            self.quiet = false;
            self.dirty(DREW);
        }
        if let Some(p) = p
            && p.stages.iter().any(|s| s.shader.probe.is_some())
        {
            self.end_lean(RUN_STORE);
            self.quiet = false;
            self.dirty(OTHER_WRITE);
            self.light_probe(list, p, false);
        }
    }

    /// A buffer was copied to: what was clamped of it ahead is clamped anew.
    pub(crate) fn copied(&mut self) {
        self.window = None;
        if self.batch.take().is_some() {
            batch_count(BATCH_COPIED);
        }
        self.end_lean(RUN_COPY);
        self.quiet = false;
        self.dirty(OTHER_WRITE);
    }

    /// Something was recorded that may write memory the card reads
    /// arguments from, or that waits for other work: the next in-place
    /// clamp waits before it ([`clamp_lean`]). (Counted as a write for
    /// [`quiet_waits`] too.)
    pub(crate) fn lean_broken(&mut self) {
        self.end_lean(RUN_COPY);
        self.quiet = false;
        self.dirty(OTHER_WRITE);
    }

    /// A copy, clear, resolve or memory write was recorded ([`quiet_waits`]).
    pub(crate) fn wrote(&mut self) {
        self.quiet = false;
        self.dirty(OTHER_WRITE);
    }

    /// Whether a full wait of the title's recorded now in `list` has
    /// anything to wait for, or is kept anyway ([`quiet_waits`]). The first
    /// in each host list is always kept.
    pub(crate) fn wait_needed(&mut self, list: &HostList) -> bool {
        if list.first_use(Self::QUIET_USE) {
            self.quiet = false;
        }
        let needed = !self.quiet;
        self.quiet = true;
        #[cfg(feature = "diagnostics")]
        if !needed {
            crate::copystat::add(crate::copystat::C::WaitsQuiet, 1);
        }
        needed || !quiet_waits()
    }

    /// Whether anything that writes was recorded in `list` since the
    /// title's last full wait, without counting one ([`crate::list::uav_fold`]).
    pub(crate) fn wrote_since_wait(&mut self, list: &HostList) -> bool {
        if list.first_use(Self::QUIET_USE) {
            self.quiet = false;
        }
        !self.quiet
    }

    /// A full wait of the title's was recorded ([`crate::list::uav_fold`]).
    pub(crate) fn waited(&mut self) {
        self.quiet = true;
    }

    /// [`HostList::first_use`] key of [`quiet_waits`].
    const QUIET_USE: usize = usize::MAX - 0x7b;

    /// [`HostList::first_use`] key of [`clamp_lead_quiet`].
    const LEAD_USE: usize = usize::MAX - 0x7c;

    /// [`HostList::first_use`] key of [`State::since_wait`].
    const SINCE_USE: usize = usize::MAX - 0x7d;

    /// Something other than a compute dispatch that may write was recorded:
    /// [`DREW`] or [`OTHER_WRITE`]. (A dispatch only clears `lead_clean`.)
    fn dirty(&mut self, what: u8) {
        self.lead_clean = None;
        self.since_wait |= what;
        self.pass_wrote = true;
    }

    /// Nothing clamped before may be read from here on (`lean_after` is
    /// cleared), for `why` ([`RUN_OPENED`]'s reasons, kept for the next run
    /// pass if a run or lean clamp was open).
    fn end_lean(&mut self, why: u8) {
        if self.lean_after.take().is_some() {
            self.lean_why = why;
        }
    }

    /// A run's pass or a lean clamp was recorded, and `lean_after` set: no
    /// write since it yet ([`run_through_quiet_syncs`]).
    fn lean_begun(&mut self) {
        self.pass_wrote = false;
    }

    /// A wait for every shader write (and every resource) was recorded in
    /// `list` ([`clamp_lead_quiet`], [`crate::indirect::enhanced_leads`]).
    pub(crate) fn full_wait_recorded(&mut self, list: &HostList) {
        let _ = list.first_use(Self::LEAD_USE);
        let _ = list.first_use(Self::SINCE_USE);
        self.lead_clean = Some(std::ptr::from_ref(list) as usize);
        self.since_wait = 0;
        self.drew_any = false;
    }

    /// What a full wait of the title's recorded now in `list` has to wait
    /// for (`crate::title_waits`): the kinds of work that may have written
    /// since the last wait that covered them, as for a clamp pass
    /// ([`lead_for`]); with `any_draw`, any draw since counts as shader
    /// work. A new recording: what came before it is not known.
    pub(crate) fn title_wait_scope(&mut self, list: &HostList, any_draw: bool) -> crate::indirect::Lead {
        use crate::indirect::Lead;
        if list.first_use(Self::SINCE_USE) {
            self.since_wait = OTHER_WRITE;
            self.drew_any = true;
        }
        match lead_for(self.since_wait) {
            Lead::Compute if any_draw && self.drew_any => Lead::Shading,
            lead => lead,
        }
    }

    /// A title wait narrower than what may have written was recorded
    /// (`crate::title_waits`, `VICTORY_SCOPED_WAITS=3`): what it covers is
    /// waited for, the rest stays to be.
    pub(crate) fn narrow_wait_recorded(&mut self, lead: crate::indirect::Lead) {
        use crate::indirect::Lead;
        self.lead_clean = None;
        match lead {
            Lead::Shading => {
                self.since_wait &= !DREW;
                self.drew_any = false;
            }
            Lead::Everything | Lead::Every => {
                self.since_wait = 0;
                self.drew_any = false;
            }
            Lead::Compute | Lead::Nothing => {}
        }
    }

    /// Work of ours recorded at a place in the list (`crate::list`'s
    /// `external`) may have written anything (`crate::title_waits`).
    pub(crate) fn external_wrote(&mut self) {
        self.quiet = false;
        self.dirty(OTHER_WRITE);
    }

    /// What a clamp pass recorded now in `list` waits for before it: nothing
    /// ([`clamp_lead_quiet`]), only the kinds of work that may have written
    /// since the last full wait (enhanced barriers,
    /// [`crate::indirect::enhanced_leads`]), or every shader write (a
    /// barrier on every resource, as before). Then
    /// [`State::clamp_recorded`] once the pass is recorded.
    fn pass_lead(&mut self, list: &HostList) -> crate::indirect::Lead {
        use crate::indirect::Lead;
        if self.lead_quiet(list) {
            return Lead::Nothing;
        }
        if !crate::indirect::enhanced_leads() {
            return Lead::Every;
        }
        // A new recording: what came before it in the call is not known.
        if list.first_use(Self::SINCE_USE) {
            self.since_wait = OTHER_WRITE;
        }
        lead_for(self.since_wait)
    }

    /// Whether the clamp pass recorded next in `list` may leave out its
    /// wait before it ([`clamp_lead_quiet`]): a full wait was recorded in
    /// this recording of the list, and nothing that may write, and no other
    /// clamp, came since.
    fn lead_quiet(&mut self, list: &HostList) -> bool {
        if list.first_use(Self::LEAD_USE) {
            self.lead_clean = None;
        }
        clamp_lead_quiet() && self.lead_clean == Some(std::ptr::from_ref(list) as usize)
    }

    /// A clamp pass was recorded (it writes the list's budget), having
    /// waited before it for `lead`: the next one waits for it.
    fn clamp_recorded(&mut self, lead: crate::indirect::Lead) {
        use crate::indirect::Lead;
        self.lead_clean = None;
        match lead {
            Lead::Nothing => {
                CARD_CUTS[0].fetch_add(1, Ordering::Relaxed);
            }
            Lead::Every | Lead::Everything => {
                self.since_wait = 0;
                self.drew_any = false;
            }
            Lead::Shading => {
                CARD_CUTS[4].fetch_add(1, Ordering::Relaxed);
                self.since_wait &= !DREW;
                self.drew_any = false;
            }
            Lead::Compute => {
                CARD_CUTS[4].fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// A title barrier that waits for nothing: transitions of textures of
    /// their own memory alone ([`run_through_texture_barriers`]). What
    /// [`State::synced`] does, but a run (or a lean clamp) stays open: no
    /// write came since its pass (those end it themselves), and the
    /// barrier makes nothing the arguments may be visible.
    pub(crate) fn synced_textures_only(&mut self) {
        if self.lean_after.is_some() {
            CARD_CUTS[2].fetch_add(1, Ordering::Relaxed);
        }
        CARD_CUTS[1].fetch_add(1, Ordering::Relaxed);
        // (Not with 4: there an execution's own record says whether the
        // batch has it.)
        if batches() != 4 && self.batch.as_ref().is_some_and(|b| b.wrote) {
            self.batch = None;
            batch_count(BATCH_SYNC);
        }
    }

    /// The title waits for earlier work (a barrier or a pipeline sync).
    /// With [`run_through_quiet_syncs`], an open run stays open if nothing
    /// wrote since its pass.
    pub(crate) fn synced(&mut self) {
        let quiet = self.lean_after.is_some() && !self.pass_wrote;
        if quiet && run_through_quiet_syncs() {
            RUN_THROUGH_SYNCS.fetch_add(1, Ordering::Relaxed);
        } else {
            self.end_lean(if quiet { RUN_SYNC_QUIET } else { RUN_SYNC });
        }
        // (Not with 4: there an execution's own record says whether the
        // batch has it.)
        if batches() != 4 && self.batch.as_ref().is_some_and(|b| b.wrote) {
            self.batch = None;
            batch_count(BATCH_SYNC);
        }
    }

    /// Where the clamped record of `kind` at `arguments` (`len` bytes) of
    /// the copy `args` is, from the open batch or a new one ([`batches`]).
    /// `None` if it cannot be clamped in one.
    fn batched(
        &mut self,
        list: &HostList,
        args: &std::sync::Arc<crate::shadow::Shadow>,
        arguments: u64,
        kind: u32,
        len: u64,
    ) -> Option<(ID3D12Resource, u64)> {
        const BATCH_USE: usize = usize::MAX - 0x78;
        const DISPATCH: u32 = 2;
        let mode = batches();
        // Another host list, or this one after its reset ([`windows`]).
        if list.first_use(BATCH_USE) && self.batch.take().is_some() {
            batch_count(BATCH_LIST);
        }
        // A draw after dispatches waits for them. (As a title wait did,
        // whatever `run_through_quiet_syncs` says: a batch pass may follow.)
        // With 4 the record's own address says whether the batch has it.
        if kind != DISPATCH {
            self.end_lean(RUN_ALONE);
            if mode != 4 && self.batch.as_ref().is_some_and(|b| b.wrote) {
                self.batch = None;
                batch_count(BATCH_DRAW);
            }
        }
        let (id, offset) = (args.id(), args.offset(arguments));
        if let Some(b) = &mut self.batch {
            // (With 4: a shader bound since the batch's pass may write the
            // record: it is clamped in a new batch, behind that shader.)
            if mode == 4 && list.shaders_wrote_since(arguments, len) {
                batch_count(BATCH_WRITTEN);
            } else if let Some(at) = b.table.place(id, offset, kind) {
                batch_count(BATCH_READ);
                return Some((b.scratch.clone(), at));
            } else {
                batch_count(BATCH_FULL);
            }
        }
        self.batch = None;
        let lead = self.pass_lead(list);
        let (mut table, scratch) = crate::indirect::open_batch(list, (id, &args.buffer), &argument_copies(args), lead)?;
        self.clamp_recorded(lead);
        self.host_pipeline = 0;
        self.host_roots[1] = 0;
        // What shaders are bound to write is kept from this pass on (with 4:
        // the execution itself is bound after this, and what it writes is
        // another execution's record).
        if mode == 4 {
            list.batch_opened();
        }
        batch_count(BATCH_OPENED);
        let at = table.place(id, offset, kind)?;
        self.batch = Some(Batch { table, scratch: scratch.clone(), wrote: false });
        Some((scratch, at))
    }

    /// Where the clamped record of `kind` at `arguments` of the in-place
    /// copy `args` is, from the run open in `list` or a new one
    /// ([`clamp_run`]). `None` if it cannot be clamped in one: then it is
    /// clamped alone.
    fn run_placed(
        &mut self,
        list: &HostList,
        args: &std::sync::Arc<crate::shadow::Shadow>,
        arguments: u64,
        kind: u32,
    ) -> Option<(ID3D12Resource, u64)> {
        // Another host list, or this one after its reset.
        const RUN_USE: usize = usize::MAX - 0x7a;
        let fresh = list.first_use(RUN_USE);
        let list_key = std::ptr::from_ref(list) as usize;
        let (id, offset) = (args.id(), args.offset(arguments));
        // Nothing that may write or wait since the run's pass (or the last
        // execution that joined it, which ends its own reach as the clamp
        // alone did): `lean_after` is cleared by all of that, and set again
        // only here or by a clamp alone, which ends the run.
        if !fresh
            && self.lean_after == Some(list_key)
            && let Some(run) = &mut self.run
            && run.list == list_key
            && run.copy == id
            && let Some(at) = run.table.place(id, offset, kind)
        {
            crate::indirect::RUNS[1].fetch_add(1, Ordering::Relaxed);
            return Some((run.scratch.clone(), at));
        }
        // Why a pass is needed (counted once it is recorded).
        let why = if fresh {
            RUN_FRESH
        } else if self.lean_after != Some(list_key) {
            self.lean_why
        } else if self.run.as_ref().is_none_or(|r| r.list != list_key) {
            RUN_ALONE
        } else {
            RUN_OTHER
        };
        self.run = None;
        // What the pass cannot read is clamped alone, with no pass for nothing.
        crate::indirect::batch::words(kind)?;
        u32::try_from(offset).ok().filter(|o| o.is_multiple_of(4))?.checked_add(32)?;
        let lead = self.pass_lead(list);
        let (mut table, scratch) = crate::indirect::open_run(list, (id, &args.buffer), lead)?;
        self.clamp_recorded(lead);
        self.host_pipeline = 0;
        self.host_roots[1] = 0;
        let at = table.place(id, offset, kind);
        RUN_OPENED[usize::from(why)].fetch_add(1, Ordering::Relaxed);
        // The pass waited for every shader write before it: what it reads
        // stays the title's until something may write again.
        self.lean_after = Some(list_key);
        self.lean_begun();
        self.run = Some(Run { table, scratch: scratch.clone(), list: list_key, copy: id });
        at.map(|at| (scratch, at))
    }

    /// Indirect execution of a one-argument signature of `kind` (PC
    /// numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch) with
    /// records `stride` bytes apart at title address `arguments`, and the
    /// record count at `count` if the title gives one: the GPU reads them
    /// from the buffer's host copy, where earlier dispatches may have
    /// written them. False if it cannot run on the host.
    ///
    /// An indirect dispatch of the structure builder that is dropped while
    /// the builder runs is a dropped stage: the builder rests, as for a
    /// direct dispatch that cannot be bound (its later stages would compute
    /// store offsets from what this one never wrote). From
    /// cxchhh/victory-gta6 2c66af21a (there the builder is turned off).
    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        shape: (u32, u32, u32),
        arguments: u64,
        count: Option<u64>,
    ) -> bool {
        let builder = crate::pipeline::is_builder(self.pipeline as This);
        if builder && !crate::pipeline::builder_runs() {
            return false;
        }
        let ran = self.execute_indirect_inner(list, shape, arguments, count);
        if !ran && builder && crate::toggled!("VICTORY_BVH_INDIRECT_REST") {
            crate::pipeline::builder_rests("one of its indirect dispatches was dropped");
        }
        ran
    }

    fn execute_indirect_inner(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        arguments: u64,
        count: Option<u64>,
    ) -> bool {
        // GPU profile: the clamp of the arguments is ours.
        list.prof_own(crate::host::gpuprof::Own::Clamp);
        // Skip before the argument clamp can mutate the indirect buffer.
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        }
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            return false;
        }
        // From edsuuu/VI-BR-PORT 8cb9a0d74.
        if crate::pipeline::skips_water_light(self.pipeline as This) {
            return false;
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        #[cfg(feature = "diagnostics")]
        let why = |what: &str| crate::pipeline::note_why(format!("indirect kind {kind}: {what}"));
        #[cfg(not(feature = "diagnostics"))]
        let why = |_: &str| {};
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        };
        // Indirect rectangles (the title's tiled lighting, 256
        // indirect draws a frame, makes their corners from the vertex
        // number) are completed by the pipeline's geometry stage: the
        // arguments stay the title's, three vertices a rectangle. They
        // cannot be expanded on the CPU, which does not know their count.
        // shortcut: in a pipeline without that stage, a rectangle with no
        // per-vertex inputs is drawn as its first triangle (three vertices,
        // half of it), and one with vertex buffers is not drawn.
        let made_rects = !p.rects
            && kind == DRAW
            && self.topology == RECTANGLES
            && !p.inputs.iter().any(|e| !e.per_instance);
        if made_rects {
            once!("indirect rectangles without vertex inputs drawn as their first triangle");
        }
        let matches_kind = match kind {
            DRAW | INDEXED => {
                (self.topology != RECTANGLES || made_rects || p.rects) && !p.compute && !p.mesh
            }
            MESH => !p.compute && p.mesh,
            DISPATCH => p.compute,
            _ => false,
        };
        if !matches_kind {
            why(&format!(
                "pipeline mismatch (compute {}, mesh {}, topology {})",
                p.compute, p.mesh, self.topology
            ));
            return false;
        }
        let len = u64::from(stride) * u64::from(max.max(1));
        let Some(args) = crate::shadow::find_any(arguments, len) else {
            why("arguments outside title buffers");
            return false;
        };
        let counter = match count {
            Some(at) => match crate::shadow::find_any(at, 4) {
                Some(s) => Some((s, at)),
                None => {
                    why("count outside title buffers");
                    return false;
                }
            },
            None => None,
        };
        let Some(signature) = matches!(kind, DRAW | INDEXED | DISPATCH | MESH)
            .then(|| host_signature(kind, stride))
            .flatten()
        else {
            why("no host signature");
            return false;
        };
        if kind == MESH && (mesh_test() == 1 || !mesh_kept(self.pipeline)) {
            why("mesh draws are switched off (VICTORY_MESH_TEST=skip)");
            return false;
        }
        // Renderer port 1: arguments (or their count) in the title's memory
        // read in place ([`in_place_order`]): clamped alone, right before
        // their execution, after a wait for every earlier shader write.
        let in_place = args.in_place() || counter.as_ref().is_some_and(|(s, _)| s.in_place());
        if in_place {
            in_place_indirect(arguments, kind);
        }
        let ordered = in_place && in_place_order();
        // Alone (`VICTORY_PORT_CONSTANTS_ORDER_ALONE=1`): no batch at all.
        // Else a batch that a shader writing buffers was recorded after is
        // not used: a new one is opened here, after it (what
        // `VICTORY_INDIRECT_BATCH=1` does for every batch).
        let alone = ordered && in_place_alone();
        if ordered {
            if (alone || self.batch.as_ref().is_some_and(|b| b.wrote)) && self.batch.take().is_some() {
                batch_count(BATCH_IN_PLACE);
            }
            self.window = None;
        }
        // One record without a count: clamped in a batch (`batches`).
        let batch = if !alone && batches() > 0 && max == 1 && count.is_none() {
            args.refresh(list, arguments, len);
            self.batched(list, &args, arguments, kind, len)
        } else {
            None
        };
        // In place and alone: in a run with the executions before it
        // (`clamp_run`).
        let batch = match batch {
            None if alone && clamp_run() && max == 1 && count.is_none() => {
                args.refresh(list, arguments, len);
                self.run_placed(list, &args, arguments, kind)
            }
            batch => batch,
        };
        if batch.is_some() {
            self.window = None;
        }
        // A window of records clamped in one pass (`windows`): for single
        // records without a count buffer, drawn by shaders that store to no
        // buffer. Anything else ends the window: it uses the scratch buffer
        // or may write the arguments.
        const WINDOW_USE: usize = usize::MAX - 0x77;
        let offset = args.offset(arguments);
        let windowed = windows()
            && !ordered
            && kind != DISPATCH
            && max == 1
            && count.is_none()
            && !p.stages.iter().any(|stage| stage.translated().stores);
        // Another host list (a new one after a cut, or this one after its
        // reset) has another scratch buffer, or this one's with old bytes.
        if !windowed || list.first_use(WINDOW_USE) {
            self.window = None;
        }
        let same = |w: &Window| w.copy == args.id() && w.kind == kind && w.stride == stride;
        let hit = self
            .window
            .as_ref()
            .filter(|w| same(w) && offset >= w.base)
            .filter(|w| (offset - w.base) % u64::from(w.step) == 0 && (offset - w.base) / u64::from(w.step) < u64::from(w.records))
            .map(|w| (w.scratch.clone(), offset - w.base));
        let (bounded, at) = match batch.or(hit) {
            Some(hit) => hit,
            None => {
                // A record a short step after the last window's last one
                // (the same step as that window's, if it had one): the
                // title walks the buffer, so the ones that step apart
                // after it are clamped with it.
                let (step, records) = match &self.window {
                    Some(w) if windowed && same(w) => {
                        let last = w.base + u64::from(w.records - 1) * u64::from(w.step);
                        let step = offset.saturating_sub(last);
                        let walks = step >= u64::from(stride)
                            && step <= 256
                            && step % 4 == 0
                            && (w.records == 1 || step == u64::from(w.step));
                        if walks {
                            let fit = (args.left(arguments) / step).min(WINDOW_MOST) as u32;
                            (step as u32, (if w.records == 1 { 16 } else { w.records * 2 }).min(fit).max(1))
                        } else {
                            (stride, max)
                        }
                    }
                    _ => (stride, max),
                };
                args.refresh(list, arguments, len.max(u64::from(step) * u64::from(records)));
                args.used_as(crate::volume::ARGS);
                if let Some((s, at)) = &counter {
                    s.refresh(list, *at, 4);
                }
                // Bounded first: the clamp binds a compute pipeline of its
                // own and copies clamped active records into a scratch
                // buffer at offset 0.
                let count_arg = counter.as_ref().map(|(s, at)| (&s.buffer, s.offset(*at)));
                // More than the record asked for: a window clamped ahead,
                // whose unfilled slots must not spend the list's budget.
                // `VICTORY_CLAMP_LEAN`: the wait before the clamp is left out
                // when the last clamp of this host list was an in-place one
                // alone and nothing that may write buffers came since.
                const LEAN_USE: usize = usize::MAX - 0x79;
                let fresh_list = list.first_use(LEAN_USE);
                let list_key = std::ptr::from_ref(list) as usize;
                // (Not after a run's pass, which leaves out the full wait
                // after it that this one leaning would need: with runs on, a
                // clamp alone keeps its wait before it.)
                let lean = clamp_lean() && !clamp_run() && alone && counter.is_none() && !fresh_list && self.lean_after == Some(list_key);
                // A clamp alone ends the run: what comes after it reads
                // records clamped no earlier than this.
                self.run = None;
                let bounded = if windowed && records > 1 {
                    crate::indirect::bound_ahead(list, (&args.buffer, offset), (kind, step, records))
                } else {
                    crate::indirect::bound_lead(list, (&args.buffer, offset), count_arg, (kind, step, records), !lean)
                };
                // (It writes the list's budget: the next pass waits for it.)
                if bounded.is_some() {
                    self.lead_clean = None;
                    batch_count(BATCH_ALONE);
                }
                // Its full wait after it covers all recorded before; the
                // execution and what comes after it may break that again.
                let lean_now = (clamp_lean() && alone && bounded.is_some()).then_some(list_key);
                if lean_now.is_some() {
                    self.lean_after = lean_now;
                    self.lean_begun();
                } else {
                    self.end_lean(RUN_ALONE);
                }
                let Some(bounded) = bounded else {
                    self.window = None;
                    why("not bounded (no clamp, or arguments not 4-byte aligned)");
                    return false;
                };
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
                self.window = windowed.then(|| Window {
                    copy: args.id(),
                    kind,
                    stride,
                    step,
                    base: offset,
                    records,
                    scratch: bounded.clone(),
                });
                (bounded, 0)
            }
        };
        let ran = match kind {
            DRAW | INDEXED => self.prepare(list, kind == INDEXED),
            MESH => self.prepare_for(list, false, true),
            DISPATCH => self.bind(list, p, true),
            _ => false,
        };
        if !ran {
            why("prepare failed");
            return false;
        }
        list.prof_indirect();
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            self.op_text(format!("indirect kind {kind} max {max} at {arguments:#x}"), kind == DISPATCH)
        });
        #[cfg(feature = "diagnostics")]
        list.ran_indirect(p.pso.as_raw() as usize, &p.name, kind, max, &self.user);
        if kind == MESH {
            self.mesh_scissor(list, true);
        }
        // SAFETY: an open list with everything set; the scratch buffer and
        // host copies are kept alive by the list, and the signature is cached.
        unsafe {
            list.list.ExecuteIndirect(
                signature,
                max,
                &bounded,
                at,
                counter.as_ref().map(|(s, _)| &s.buffer),
                counter.as_ref().map_or(0, |(s, at)| s.offset(*at)),
            )
        };
        if kind == MESH {
            self.mesh_scissor(list, false);
        }
        if kind == DISPATCH {
            self.dispatch_wrote(p);
        } else {
            self.drew(list, Some(p));
        }
        // The stand-in for reflections after the program that gives rays
        // that found nothing the sky (`crate::ambient`, `Role::Miss`), when
        // the title dispatches it with indirect arguments.
        if kind == DISPATCH
            && let Some(role @ crate::ambient::Role::Miss) = p.stages.first().and_then(|s| s.shader.ambient)
            && crate::ambient::on()
            && self.ambient(list, p, role)
        {
            self.host_pipeline = 0;
            self.host_roots[1] = 0;
        }
        // The scratch buffer stays readable as arguments: the next draw of
        // the window reads it with no barrier, and the next clamp moves it
        // back (`crate::indirect`).
        if kind == DISPATCH {
            crate::list::bump(&DISPATCHED);
            // From edsuuu/VI-BR-PORT 8543bcab6
            crate::rtcalls::dispatched(p, None);
        } else {
            crate::list::bump(&DRAWN);
        }
        true
    }
}

/// `DispatchX`: the counts are threads (the console's dispatch initiator bit
/// "use thread dimensions"; DexNom/VIctory bc3cd4b0). Taken for groups, a
/// rehydration stage of the structure builder ran up to 64 times its threads
/// and stored over the structures after its own (runs light-1 to light-9).
const THREAD_DIMENSIONS: u32 = 0x20;

/// `VICTORY_THREAD_DIMENSIONS=0`: such counts are taken for groups, as before.
fn thread_dimensions() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_THREAD_DIMENSIONS").is_none_or(|v| v != "0"))
}

/// Whether the structure builder's dispatches are kept apart by a barrier:
/// `VICTORY_BVH_BARRIER=1`, off by default. Without it the stage that
/// answers a structure's compacted size could read the structure's header
/// before the stage building it had stored its node count: the title sized
/// the clone's target from the smaller answer and the clone, which copies
/// the node count the header holds by then, ran over the structures behind
/// it (the room speckled and darkened indoors). Whiplash measured: clones
/// longer than their target 165 of 1,543 -> 56 of 975, the frame rate the
/// same within run variance; with `VICTORY_SLOT_COPY_LATE=1` as well, 0.
/// Only builder dispatches (and the one after them) take it, so it is inert
/// while the builder is off. From Whiplash-AMD 2026.11.30
/// (whiplash-amd-source.zip).
///
/// `VICTORY_BVH_BARRIER=2`: a builder dispatch keeps its barrier only where
/// it depends on a dispatch before it, by the builder's calls the
/// interposer marks in the list and the addresses the dispatches name
/// ([`crate::bvh_barrier`]); the dispatch after the builder's keeps its own.
fn builder_barrier() -> bool {
    crate::bvh_barrier::mode() != 0
}

impl State {
    /// The title addresses a dispatch of the structure builder names, as
    /// [`State::memory_ready`] and `crate::memory::ready` read them: its
    /// root views, and the addresses its root constants hold (a pair, low
    /// dword then bits 32 to 39, or one in 256-byte units); and of them
    /// those it may write: its root views of unordered access and the
    /// constants' addresses (how the program uses those is not known).
    /// For [`crate::bvh_barrier::wait`].
    fn builder_addresses(&self, p: &crate::pipeline::host::HostPipeline) -> (Vec<u64>, Vec<u64>) {
        let roots = self.roots_ref(true);
        let mut written: Vec<u64> = p
            .stages
            .first()
            .map(|s| s.translated())
            .map(|t| {
                t.used
                    .iter()
                    .filter(|u| u.kind == ResourceType::Uav && u.root == RootType::Descriptor)
                    .filter_map(|u| match roots.get(usize::from(u.slot)) {
                        Some(&Root::View(address, _)) => Some(address),
                        _ => None,
                    })
                    .collect()
            })
            .unwrap_or_default();
        let mut named = Vec::new();
        for root in roots {
            match root {
                Root::View(address, _) => named.push(*address),
                Root::Constants(values) => {
                    for (i, &c) in values.iter().enumerate() {
                        if let Some(&high) = values.get(i + 1)
                            && (1..=0x1F).contains(&high)
                            && c >= 0x1_0000
                        {
                            let at = u64::from(c) | u64::from(high) << 32;
                            named.push(at);
                            written.push(at);
                        }
                        if (0x0100_0000..0x2000_0000).contains(&c) {
                            let at = u64::from(c) << 8;
                            named.push(at);
                            written.push(at);
                        }
                    }
                }
                _ => {}
            }
        }
        named.extend_from_slice(&written);
        (named, written)
    }
}

/// The groups of `size` threads that hold `threads`.
fn dispatch_groups(threads: [u32; 3], size: [u32; 3]) -> [u32; 3] {
    std::array::from_fn(|i| threads[i].div_ceil(size[i]))
}

/// Where a compute pipeline's user data has a word the host computes: the
/// root parameter and the dword in it.
fn compute_word(p: &HostPipeline, kind: u32) -> Option<(u32, u32)> {
    let stage = p.stages.first().filter(|_| p.compute)?;
    let (param, _) = stage.user_data?;
    let word = stage.translated().host.user_data.iter().find(|u| u.root == RootType::Other(kind))?;
    Some((param, word.index))
}

#[cfg(test)]
mod thread_tests {
    use super::*;

    #[test]
    fn threads_are_counted_in_the_programs_groups() {
        assert_eq!(dispatch_groups([8847, 1, 1], [64, 1, 1]), [139, 1, 1]);
        assert_eq!(dispatch_groups([74, 1, 1], [64, 1, 1]), [2, 1, 1]);
        assert_eq!(dispatch_groups([32, 1, 1], [32, 1, 1]), [1, 1, 1]);
        assert_eq!(dispatch_groups([0, 12, 9], [64, 4, 4]), [0, 3, 3]);
    }
}

/// The host command signature for one argument of `kind` with records
/// `stride` bytes apart (no root arguments, so no root signature), made
/// once and kept for the run; each thread remembers those it asked for, so
/// an indirect execution takes no lock and no reference (after
/// trustno1-coder/VIctory-NVIDIA 0a68f4acc).
fn host_signature(kind: u32, stride: u32) -> Option<&'static ID3D12CommandSignature> {
    type Entry = ((u32, u32), &'static ID3D12CommandSignature);
    thread_local! {
        static ASKED: std::cell::RefCell<Vec<Entry>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let key = (kind, stride);
    if let Ok(Some(s)) = ASKED.try_with(|asked| asked.borrow().iter().find_map(|&(k, s)| (k == key).then_some(s))) {
        return Some(s);
    }
    let signature = made_signature(kind, stride)?;
    let _ = ASKED.try_with(|asked| asked.borrow_mut().push((key, signature)));
    Some(signature)
}

/// [`host_signature`]'s, from the ones made for every thread.
fn made_signature(kind: u32, stride: u32) -> Option<&'static ID3D12CommandSignature> {
    static MADE: std::sync::Mutex<Vec<((u32, u32), &'static ID3D12CommandSignature)>> =
        std::sync::Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, s)) = made.iter().find(|(k, _)| *k == (kind, stride)) {
        return Some(s);
    }
    let argument = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
        ..Default::default()
    };
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride,
        NumArgumentDescs: 1,
        pArgumentDescs: &argument,
        NodeMask: 0,
    };
    let mut signature: Option<ID3D12CommandSignature> = None;
    // SAFETY: a description of one argument; no root arguments.
    let result = unsafe {
        crate::host::host()?.device.CreateCommandSignature(
            &desc,
            None::<&ID3D12RootSignature>,
            &mut signature,
        )
    };
    if let Err(e) = result {
        once!(error = %e, kind, stride, "host command signature refused");
        return None;
    }
    // (Kept for the run, as before: a few of them.)
    let signature: &'static ID3D12CommandSignature = Box::leak(Box::new(signature?));
    made.push(((kind, stride), signature));
    Some(signature)
}

/// Gets what a shader reads or writes through a view ready: buffer data
/// copied, textures moved to the state they need.
pub(crate) fn view_kind(view: &View) -> Option<ResourceType> {
    match view {
        View::Shader(..) | View::Placed(false, ..) => Some(ResourceType::Srv),
        View::Unordered(..) | View::Placed(true, ..) => Some(ResourceType::Uav),
        _ => None,
    }
}

/// The host state a depth view needs of its texture: the read state if the
/// view writes no plane the format has (the title's read-only flags), else
/// the write state.
/// shortcut: whole textures have one state, so a view that writes one of
/// two planes counts as writing.
/// The format of a host view of `texture` whose description names
/// `described` (none without a description): that one, or the texture's
/// own, which is what the host gives a view without a format
/// (fxceless a35c557, `VICTORY_TARGET_VARIANTS`).
fn bound_format(texture: &ID3D12Resource, described: Option<DXGI_FORMAT>) -> u32 {
    match described {
        Some(format) if format.0 != 0 => format.0 as u32,
        // SAFETY: a live texture.
        _ => unsafe { texture.GetDesc() }.Format.0 as u32,
    }
}

fn depth_state(texture: &ID3D12Resource, desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>) -> u32 {
    // D16_UNORM and D32_FLOAT: depth formats without a stencil plane.
    const ONE_PLANE: [i32; 2] = [55, 40];
    let Some(desc) = desc else {
        return DEPTH_WRITE;
    };
    let format = if desc.Format.0 == 0 {
        // SAFETY: a live texture; a view without a format has its own.
        unsafe { texture.GetDesc() }.Format.0
    } else {
        desc.Format.0
    };
    let mut needed = D3D12_DSV_FLAG_READ_ONLY_DEPTH.0;
    if !ONE_PLANE.contains(&format) {
        needed |= D3D12_DSV_FLAG_READ_ONLY_STENCIL.0;
    }
    if desc.Flags.0 & needed == needed {
        DEPTH_READ
    } else {
        DEPTH_WRITE
    }
}

/// A few things, up to `N` of them without memory of the heap: what a draw's
/// tables are gone through with, some six lists a stage.
pub(crate) struct Few<T, const N: usize> {
    few: [T; N],
    len: usize,
    /// All of them, if they are more.
    many: Vec<T>,
}

impl<T: Copy + Default, const N: usize> Default for Few<T, N> {
    fn default() -> Self {
        Few { few: [T::default(); N], len: 0, many: Vec::new() }
    }
}

impl<T: Copy, const N: usize> Few<T, N> {
    fn push(&mut self, what: T) {
        if self.many.is_empty() && self.len < N {
            self.few[self.len] = what;
            self.len += 1;
        } else {
            if self.many.is_empty() {
                self.many.extend_from_slice(&self.few);
            }
            self.many.push(what);
        }
    }

    /// As `Vec::dedup`; back on the stack if they fit.
    fn dedup(&mut self)
    where
        T: PartialEq,
    {
        if self.many.is_empty() {
            if self.len <= 1 {
                return;
            }
            let mut write = 1;
            for read in 1..self.len {
                if self.few[read] != self.few[write - 1] {
                    self.few[write] = self.few[read];
                    write += 1;
                }
            }
            self.len = write;
        } else {
            self.many.dedup();
            if self.many.len() <= N {
                let n = self.many.len();
                self.few[..n].copy_from_slice(&self.many);
                self.len = n;
                self.many.clear();
            }
        }
    }
}

impl<T, const N: usize> std::ops::Deref for Few<T, N> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        if self.many.is_empty() { &self.few[..self.len] } else { &self.many }
    }
}

impl<T, const N: usize> std::ops::DerefMut for Few<T, N> {
    fn deref_mut(&mut self) -> &mut [T] {
        if self.many.is_empty() { &mut self.few[..self.len] } else { &mut self.many }
    }
}

/// A table made afresh in dynamic slots, in a list ([`State::tables`]).
struct FreshTable {
    first: u32,
    /// The list's epoch ([`HostList::epoch`]) at which all its entries that
    /// these readers (a stage's list of what it reads, whether it stores, the
    /// tested depth target) read were brought up to date, and whether that read the
    /// tested depth target.
    epoch: u64,
    /// With `VICTORY_LINE_REUSE=2` ([`crate::host::line_reuse::lean`]): the
    /// first of the epoch's readers, kept here, `ready` the rest: most tables
    /// have one (each was a vector's allocation, 0.18 ms a frame on each
    /// translating thread in the t69 profile). The readers are this one, then
    /// those of `ready`, in that order.
    first_ready: Option<ReadyReader>,
    ready: Vec<ReadyReader>,
}

/// A reader of a [`FreshTable`] ([`State::tables`]): its plan, the plan's
/// direct entries, whether it stores, the tested depth target; and whether
/// what it read read that target.
#[derive(Clone, Copy)]
struct ReadyReader {
    plan: usize,
    tested_depth: usize,
    direct_len: usize,
    stores: bool,
    depth: bool,
}

impl ReadyReader {
    fn same_reader(&self, other: &Self) -> bool {
        self.plan == other.plan
            && self.direct_len == other.direct_len
            && self.stores == other.stores
            && self.tested_depth == other.tested_depth
    }
}

impl FreshTable {
    /// Whether `reader` had the table brought up to date at `epoch`, and
    /// then whether that read the tested depth target.
    fn find_ready(&self, epoch: u64, reader: &ReadyReader) -> Option<bool> {
        if self.epoch != epoch {
            return None;
        }
        self.first_ready.iter().chain(&self.ready).find(|r| r.same_reader(reader)).map(|r| r.depth)
    }

    /// `reader` had the table brought up to date at `epoch` (the first 16
    /// readers of an epoch are remembered).
    fn note_ready(&mut self, epoch: u64, mut reader: ReadyReader, depth: bool) {
        if self.epoch != epoch {
            self.epoch = epoch;
            self.first_ready = None;
            self.ready.clear();
        }
        if usize::from(self.first_ready.is_some()) + self.ready.len() < 16 {
            reader.depth = depth;
            // (`VICTORY_LINE_REUSE=2`: the first one in place, before the
            // others in their order.)
            if self.first_ready.is_none() && self.ready.is_empty() && crate::host::line_reuse::lean() {
                crate::host::line_reuse::avoided(u64::from(self.ready.capacity() == 0));
                self.first_ready = Some(reader);
            } else {
                self.ready.push(reader);
            }
        }
    }
}

/// Whether a table a list reads again, with nothing changed in the list
/// since, is left as it is (`VICTORY_READY_ONCE=0`: every entry is gone
/// through again at every draw).
fn ready_once() -> bool {
    crate::toggled!("VICTORY_READY_ONCE")
}

/// `VICTORY_TABLES_MEMO`: the tables memo. Off by default.
///
/// Why: every draw and dispatch walks the descriptors its shaders read
/// through tables (`State::tables`, 24 of the 33 ms a frame a translating
/// thread spends per frame in the profile of run t59, ~3.2 us of 4.1 per
/// call): per entry the title's record is read, the host slot asked for
/// (`HostHeap::mirror`: the view looked up behind the views' lock and
/// copied), and what it shows brought up to date (`readable`: the buffer's
/// host copy found and its range refreshed, the texture found, uploaded,
/// put in its state, the slot stamped for the texture pass). Draw after
/// draw of a list reads the same entries, and most of the time all of that
/// finds everything as it left it.
///
/// With the switch, a list remembers each entry it brought up to date (one
/// place each of [`MEMO_SLOTS`] by the record's address, [`EntryMemo`]):
/// the record's words, how it was read, the host slot, the list's epoch
/// after it, the depth target tested, the frame, and the count of views
/// freed ([`crate::descriptor::views_changes`]). An entry found so again is
/// left out whole, when also the host slot is still made from that very
/// record ([`crate::descriptor::host::HostHeap::quick_key`], what `mirror`'s
/// own quick answer goes by). What it rests on is what the list caches of
/// `draw.rs` already rest on (`VICTORY_READY_ONCE`, on by default, leaves a
/// fresh table's entries out the same way): while the list's epoch stands
/// still, no texture's state moved, no step that writes title memory came
/// (so no range refreshed must be refreshed again: a joined copy moves the
/// epoch too while the memo is on), no twin was written; the refreshes,
/// uploads and slot stamps the entry asked for are asked once a list or a
/// frame. Entries read for unordered access (which declare writes) are
/// always gone through, and so is an entry whose buffer copy or texture was
/// not there (asked again, it might be), and a view placed over a texture
/// the host writes (an alias copy, `crate::texture::alias`): the copy is
/// made again at each read once the source is back in its written state,
/// and draws writing the source in that state move nothing the memo goes by
/// (check run t60: ~1 mismatch a frame, 4 state moves each, all such views).
///
/// - `1`: by [`HostList::write_epoch`] (with `VICTORY_SRV_CACHE` off, the
///   list's epoch: the first use of any texture moves it on).
/// - `2`: by the epoch `VICTORY_SRV_CACHE` keeps (the first use of a
///   texture in read-only states leaves it: a texture read for the first
///   time was in none of the entries remembered), without the rest of that
///   switch ([`HostList::write_epoch_lean`]).
/// - `check`: as `2`, but an entry it would leave out is gone through all the
///   same, and whatever that recorded (the list's epoch, state moves, steps,
///   first uses, refreshed or written ranges, the host slot's key, the depth
///   target read) is counted as a mismatch and the first 20 logged.
/// - `count`: off, but the walks are timed and counted for the line.
///
/// The line (with the others every few seconds): "tables memo
/// (VICTORY_TABLES_MEMO): per frame N binds, N table walks, ... us per
/// walk; N entries left out, N gone through, N passed by, N not remembered,
/// N mismatches".
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum MemoMode {
    Off,
    Count,
    On,
    Lean,
    Check,
}

impl MemoMode {
    /// Whether entries are remembered (and, but checking, left out).
    fn memo(self) -> bool {
        matches!(self, MemoMode::On | MemoMode::Lean | MemoMode::Check)
    }

    fn parse(asked: Option<&str>) -> MemoMode {
        match asked.map(str::trim) {
            Some("1") => MemoMode::On,
            Some("2") => MemoMode::Lean,
            Some("check") => MemoMode::Check,
            Some("count") => MemoMode::Count,
            _ => MemoMode::Off,
        }
    }
}

fn tables_memo() -> MemoMode {
    static MODE: std::sync::OnceLock<MemoMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = MemoMode::parse(std::env::var("VICTORY_TABLES_MEMO").ok().as_deref());
        if mode != MemoMode::Off {
            tracing::info!(?mode, "tables memo (VICTORY_TABLES_MEMO)");
        }
        mode
    })
}

/// Whether the tables memo remembers entries ([`tables_memo`]).
pub(crate) fn tables_memo_on() -> bool {
    tables_memo().memo()
}

/// Whether the tables memo goes by the lean epoch ([`tables_memo`] `2` or
/// `check`): the first use of a texture in read-only states does not move
/// [`HostList::write_epoch_lean`] on.
pub(crate) fn tables_memo_lean() -> bool {
    matches!(tables_memo(), MemoMode::Lean | MemoMode::Check)
}

/// The epoch the memo goes by in `mode`.
fn memo_epoch(list: &HostList, mode: MemoMode) -> u64 {
    if mode == MemoMode::On { list.write_epoch() } else { list.write_epoch_lean() }
}

/// Places of the tables memo, per list (a power of two): by the record's
/// slot, so a table's entries (32 bytes apart) take places one after the
/// other.
const MEMO_SLOTS: usize = 512;

/// A table entry a list brought up to date ([`tables_memo`]): the record's
/// address and words, how it was read ([`kind_code`]), the host heap (its
/// address; 0 for a table made afresh, whose slots are the list's) and
/// slot, the list and its epoch then, the depth target tested, the frame,
/// and [`crate::descriptor::views_changes`] before.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
struct EntryMemo {
    handle: u64,
    words: [u32; 3],
    kind: u8,
    index: u32,
    host: usize,
    list: usize,
    epoch: u64,
    tested: usize,
    frame: u32,
    views: u64,
}

/// A place of the memo: the entry, and whether bringing it up to date read
/// the depth target tested.
#[derive(Clone, Copy, Default)]
struct MemoSlot {
    key: EntryMemo,
    depth: bool,
}

/// [`EntryMemo::kind`] of an entry of a table made afresh.
const FRESH_KIND: u8 = 0x80;

fn kind_code(kind: ResourceType) -> u8 {
    match kind {
        ResourceType::Srv => 1,
        ResourceType::Sampler => 2,
        ResourceType::Cbv => 3,
        ResourceType::Uav => 4,
        ResourceType::Other(k) => 8 | (k & 0x3f),
    }
}

/// Whether entries read as `kind` may be left out: not unordered access
/// (it declares what shaders write) nor constant buffers (made afresh).
fn memo_kind(kind: ResourceType) -> bool {
    !matches!(kind, ResourceType::Uav | ResourceType::Cbv)
}

fn memo_at(handle: u64) -> usize {
    const { assert!(MEMO_SLOTS.is_power_of_two()) };
    (handle >> 5) as usize & (MEMO_SLOTS - 1)
}

/// The key of the record `words` names, as a host slot made from it keeps
/// it (`HostHeap::mirror`).
fn record_key([_, i, generation]: [u32; 3]) -> u64 {
    u64::from(generation) << 32 | u64::from(i)
}

/// Whether `probe` may be left out: remembered as it is, and of a title
/// slot (`host` not 0), one whose record names a view and that is still
/// made from that record (`quick`, the slot's key).
fn memo_hit(slot: &MemoSlot, probe: &EntryMemo, quick: Option<u64>) -> bool {
    if probe.handle == 0 || slot.key != *probe {
        return false;
    }
    probe.host == 0 || probe.words[0] == crate::descriptor::VIEW_TAG && quick == Some(record_key(probe.words))
}

/// The memo's counts ([`tables_memo_line`]): binds, walks, nanoseconds
/// walking, entries left out, gone through, passed by (not remembered:
/// their kind, or the memo off), mismatches found by the check.
const MEMO_BINDS: usize = 0;
const MEMO_WALKS: usize = 1;
const MEMO_NS: usize = 2;
const MEMO_HITS: usize = 3;
const MEMO_MISSES: usize = 4;
const MEMO_PASSED: usize = 5;
const MEMO_MISMATCHES: usize = 6;
/// Entries gone through and not remembered: something they needed was not
/// there, or they read an alias copy ([`readable`]).
const MEMO_UNSETTLED: usize = 7;
static MEMO_COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

thread_local! {
    /// This thread's memo counts, added to [`MEMO_COUNTS`] every 256 walks
    /// (the shared line stays out of every entry's way).
    static MEMO_LOCAL: std::cell::Cell<[u64; 8]> = const { std::cell::Cell::new([0; 8]) };
}

fn memo_count(what: usize, n: u64) {
    MEMO_LOCAL.with(|local| {
        let mut counts = local.get();
        counts[what] += n;
        local.set(counts);
    });
}

/// A walk of `ns` nanoseconds ([`State::tables`]); the counts go out every
/// 256.
fn memo_walked(ns: u64) {
    MEMO_LOCAL.with(|local| {
        let mut counts = local.get();
        counts[MEMO_WALKS] += 1;
        counts[MEMO_NS] += ns;
        if counts[MEMO_WALKS] >= 256 {
            for (shared, &n) in MEMO_COUNTS.iter().zip(&counts) {
                if n != 0 {
                    shared.fetch_add(n, Ordering::Relaxed);
                }
            }
            counts = [0; 8];
        }
        local.set(counts);
    });
}

/// The tables memo's line ([`tables_memo`]), per frame over `frames`.
pub(crate) fn tables_memo_line(frames: f64) {
    if tables_memo() == MemoMode::Off || frames <= 0.0 {
        return;
    }
    let [binds, walks, ns, hits, misses, passed, mismatches, unsettled] =
        std::array::from_fn::<u64, 8, _>(|i| MEMO_COUNTS[i].swap(0, Ordering::Relaxed));
    let per = |n: u64| n as f64 / frames;
    let entries = hits + misses;
    tracing::info!(
        "tables memo (VICTORY_TABLES_MEMO={:?}): per frame {:.0} binds, {:.0} table walks, {:.1} ms walking ({:.2} us per walk, \
         all threads); {:.0} entries left out, {:.0} gone through ({:.1}% left out), {:.0} passed by, {:.0} not remembered (missing or alias copies), {:.2} mismatches{}",
        tables_memo(),
        per(binds),
        per(walks),
        ns as f64 / 1e6 / frames,
        if walks == 0 { 0.0 } else { ns as f64 / 1e3 / walks as f64 },
        per(hits),
        per(misses),
        if entries == 0 { 0.0 } else { hits as f64 * 100.0 / entries as f64 },
        per(passed),
        per(unsettled),
        per(mismatches),
        if tables_memo() == MemoMode::Check { " (check: left out = would be; all gone through)" } else { "" }
    );
}

/// A hash of records' words: 64 bits, two multiplications a record. (The
/// standard library's took 3 % of the recording threads' time.)
#[derive(Default)]
struct RecordHash(u64);

impl RecordHash {
    fn add(&mut self, [a, b, c]: [u32; 3]) {
        let fold = |x: u64, y: u64| {
            let p = u128::from(x) * u128::from(y);
            p as u64 ^ (p >> 64) as u64
        };
        let words = u64::from(a) << 32 | u64::from(b);
        let first = fold(self.0 ^ words ^ 0x2d35_8dcc_aa6c_78a5, 0x8bb8_4b93_962e_acc9 ^ u64::from(c));
        self.0 = fold(first ^ 0x4b33_a62e_d433_d4a3, 0x4d5a_2da5_1de1_aa47 ^ self.0.rotate_left(23)) ^ first;
    }
}

/// Brings what `view` shows up to date for a draw that reads it as `kind`.
/// Whether everything it needed was there: false if a buffer view found no
/// host copy, a view of placed memory no texture or buffer copy, or a
/// texture view no host texture (asked again, it might find one; the tables
/// memo, `VICTORY_TABLES_MEMO`, then remembers nothing).
fn readable(list: &HostList, kind: ResourceType, view: &View) -> bool {
    const UNORDERED_ACCESS: u32 = 0x8;
    let mut settled = true;
    let placed = crate::descriptor::host::placed_texture(view);
    let view = placed.as_ref().unwrap_or(view);
    // Buffer views read title memory: their range is copied at submission;
    // what shaders write through unordered access goes back to it after.
    let copied = crate::descriptor::host::buffer_copy(view);
    // (Asked only for the memo: off, nothing more is looked up.)
    let asked = tables_memo_on();
    if asked && copied.is_none() {
        settled = match view {
            View::Placed(..) | View::Constant(..) => false,
            View::Shader(resource, _) | View::Unordered(resource, _, _) => {
                crate::resource::buffer_bytes(*resource as This).is_none()
            }
            View::Sampler(_) | View::ConsoleSampler(_) => true,
        };
    }
    if let Some((shadow, address, len)) = copied {
        shadow.refresh(list, address, len);
        shadow.used_as(match kind {
            ResourceType::Uav => crate::volume::UAV,
            ResourceType::Cbv => crate::volume::CONSTANT,
            _ => crate::volume::SRV,
        });
        if kind == ResourceType::Uav {
            // A shader that cannot store to buffers leaves the range as
            // the title has it: nothing to find afterwards.
            if STORES.get() || !write_skip() {
                shadow.shader_writes(list, address, len, 0);
            } else {
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, len);
                }
            }
        }
    }
    match (view, kind) {
        (View::Shader(resource, _), ResourceType::Srv) => {
            // A view the title placed, in another format, in the memory of
            // a texture the host writes: that texture's texels, copied on
            // the host (title memory does not have them).
            let alias = crate::resource::alias_of(*resource as This);
            // Never left out by the tables memo: the copy is made again at
            // every read after the source went back to being written (its
            // target or unordered state), and draws that write the source in
            // that state move neither the list's epoch nor any state; only
            // asking again finds it stale (`VICTORY_TABLES_MEMO=check`, run
            // t60: 4 state moves per mismatch, all of alias views).
            if alias.is_some() {
                settled = false;
            }
            let aliased = alias.is_some_and(|source| crate::texture::alias(list, *resource as This, source.get()));
            let copy = if aliased { None } else { crate::resource::host_copy(*resource as This) };
            if asked && !aliased && copy.is_none() && settled {
                // (A buffer's shader view has no host texture.)
                settled = crate::resource::buffer_bytes(*resource as This).is_some();
            }
            if let Some(t) = copy
                && t.flags() & 0x7 == 0
            {
                // (A texture the title writes: no target, depth or unordered
                // access, `crate::texture::title_written`.)
                // Of a texture the title placed, the levels the view shows.
                let first = match (&placed, view) {
                    (Some(_), View::Shader(_, Some(desc))) => crate::resource::first_mip(desc),
                    _ => 0,
                };
                crate::texture::upload_from(list, *resource as This, first);
            }
            // A depth texture shaders also write: what they wrote, first.
            list.twin_use(*resource as This, false, false);
            // The depth target the draw only tests is read in both ways at
            // once: both read states, which its preparation asks for too.
            let (tested, _) = TESTED_DEPTH.get();
            let state = if tested != 0 && tested == *resource {
                TESTED_DEPTH.set((tested, true));
                DEPTH_READ | SHADER_RESOURCE
            } else {
                SHADER_RESOURCE
            };
            crate::list::ensure_state(list, *resource as This, state);
            #[cfg(feature = "diagnostics")]
            if tracing::enabled!(tracing::Level::DEBUG)
                && let Some(t) = crate::resource::host_resource(*resource as This)
            {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                if d.Flags.0 & 7 == 0 {
                    tracing::debug!(
                        resource = format_args!("{resource:#x}"),
                        ?d,
                        "a shader reads a texture the title fills"
                    );
                }
            }
        }
        (View::Unordered(resource, _, _), ResourceType::Uav) => {
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(*resource as This);
            // Some compute-written textures are also read by the title CPU.
            list.texture_written(*resource as This);
            // Unordered access to a depth texture is its colour twin's.
            if !list.twin_use(*resource as This, true, true) {
                crate::list::ensure_state(list, *resource as This, UNORDERED_ACCESS);
            }
        }
        _ => {}
    }
    settled
}

/// The pixel shaders whose draws get their slots listed
/// ([`State::slots_text`]): `VICTORY_LIST_SLOTS`, hash prefixes separated
/// by commas. None by default.
#[cfg(feature = "diagnostics")]
fn list_slots() -> &'static [String] {
    static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        std::env::var("VICTORY_LIST_SLOTS")
            .unwrap_or_default()
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect()
    })
}

/// A fingerprint of the 4 KiB of title memory at `at` (FNV-1a, 64 bits; of
/// 4 KiB of zeros it is always the same value, which `slots.py` knows), or
/// "unreadable".
#[cfg(feature = "diagnostics")]
fn print_4k(at: u64) -> String {
    let mut bytes = [0u8; 4096];
    if at == 0 || !crate::host::read_into(at as *const u8, &mut bytes) {
        return "unreadable".into();
    }
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for b in bytes {
        hash = (hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// The `bytes` of title memory at `at`: how many are mapped, and the
/// fingerprints of the first and the last 4 KiB (a texture's smallest
/// levels lie first, its largest last).
#[cfg(feature = "diagnostics")]
fn memory_state(at: u64, bytes: u64) -> String {
    let mapped = crate::texture::mapped_bytes(at as *const u8, bytes as usize);
    let last = at + bytes.saturating_sub(4096);
    format!("memory={at:#x} mapped={mapped}/{bytes} first4k={} last4k={}", print_4k(at), print_4k(last))
}

/// Title texture `this` for the frame listing: its size, whether it has a
/// host copy (not made here), its staging buffer's state, whether the host
/// copied into it, and its memory ([`memory_state`]).
#[cfg(feature = "diagnostics")]
fn texture_state(this: This) -> String {
    let Some((at, desc)) = crate::resource::texture_memory(this) else {
        return "not a texture".into();
    };
    // SAFETY: 56 bytes in the description's layout.
    let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
    let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
    let staged = match crate::texture::staged_state(this) {
        Some((uploaded, dirty)) => format!("staged=yes uploaded={uploaded} dirty={dirty}"),
        None => "staged=no".into(),
    };
    format!(
        "{}x{} f{} levels={} host_copy={} {staged} host_written={} title_fills={} {}",
        u64::from(words[4]) | u64::from(words[5]) << 32,
        words[6],
        words[8],
        words[7] >> 16,
        crate::resource::host_made(this).is_some(),
        crate::texture::host_wrote(this as usize),
        crate::resource::title_fills(this),
        memory_state(at as u64, bytes)
    )
}

/// A view of the title's heap for the frame listing: a texture with its
/// state ([`texture_state`]; a placed one that has no resource yet with
/// its memory alone), anything else in a few words.
#[cfg(feature = "diagnostics")]
fn view_state(view: Option<&View>) -> String {
    match view {
        None => "no view".into(),
        Some(View::Placed(false, r, d)) if r[0] != 1 => {
            let address = u64::from(d[10]) | u64::from(d[11]) << 32;
            let state = match crate::resource::texture_at_made(address, r) {
                Some(this) => texture_state(this),
                None => format!(
                    "{}x{} f{} levels={} resource=none {}",
                    u64::from(r[4]) | u64::from(r[5]) << 32,
                    r[6],
                    r[8],
                    r[7] >> 16,
                    memory_state(address, crate::resource::placed_bytes(r).unwrap_or(0))
                ),
            };
            // (Last, so that readers of the older lines still find
            // theirs: the level the view starts at, and how many it shows.)
            format!("placed texture view_format={} {state} view_levels={}+{}", d[0], d[4], d[5] as i32)
        }
        Some(View::Shader(r, d)) if crate::resource::texture_memory(*r as This).is_some() => {
            format!(
                "texture object {r:#x} view_format={} {} view_levels={}",
                d.as_ref().map_or(0, |d| d[0]),
                texture_state(*r as This),
                d.as_ref().map_or("all".to_owned(), |d| format!("{}+{}", d[4], d[5] as i32))
            )
        }
        Some(v) => format!("{v:?}").chars().take(80).collect(),
    }
}

/// A view in a few words (diagnostics builds).
#[cfg(feature = "diagnostics")]
fn describe(view: Option<&View>) -> String {
    let texture = |r: This| {
        crate::resource::host_made(r).map(|t| {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            format!("{}x{} f{} flags {:#x} of {r:?}", d.Width, d.Height, d.Format.0, d.Flags.0)
        })
    };
    match view {
        None => "no view".into(),
        Some(v @ View::Shader(r, _)) => texture(*r as This)
            .unwrap_or_else(|| format!("buffer {:?}", crate::descriptor::host::buffer_range(v))),
        Some(v @ View::Unordered(r, ..)) => match texture(*r as This) {
            Some(t) => format!("uav texture {t}"),
            None => format!(
                "uav resource {r:#x} buffer {:?}",
                crate::descriptor::host::buffer_range(v)
            ),
        },
        Some(View::Placed(u, r, d)) => format!(
            "placed uav={u} dim {} {}x{} f{} layout {:#x} at {:#x}",
            r[0],
            u64::from(r[4]) | u64::from(r[5]) << 32,
            r[6],
            r[8],
            r[11],
            u64::from(d[10]) | u64::from(d[11]) << 32
        ),
        // `VICTORY_CAPTURE_CBV_FULL=1`: every value of a constant buffer of
        // up to 1024 bytes (a temporal pass's matrices and jitter).
        Some(View::Constant(address, size))
            if *size >= 16
                && *size <= 1024
                && crate::switch::on("VICTORY_CAPTURE_CBV_FULL")
                && crate::texture::committed(*address as *const u8, *size as usize) =>
        {
            // SAFETY: `size` committed bytes of title memory.
            let v = unsafe { std::slice::from_raw_parts(*address as *const u8, *size as usize) };
            let v: Vec<f32> = v
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            format!("Constant({address:#x}, {size}) {v:?}")
        }
        // The first four values, as a colour rectangle's constants are.
        Some(View::Constant(address, size))
            if *size >= 16 && crate::texture::committed(*address as *const u8, 16) =>
        {
            // SAFETY: 16 committed bytes of title memory.
            let v = unsafe { (*address as *const [f32; 4]).read_unaligned() };
            format!("Constant({address:#x}, {size}) {v:?}")
        }
        Some(v) => format!("{v:?}").chars().take(60).collect(),
    }
}

/// The console's own primitive topologies.
const TRIANGLE_FAN: u32 = 6;
const RECTANGLES: u32 = 17;
const LINE_LOOP: u32 = 18;
const QUADS: u32 = 19;
const QUAD_STRIP: u32 = 20;

/// Fixed-function state, straight onto the host list.
pub(crate) fn viewports(list: &HostList, viewports: &[D3D12_VIEWPORT]) {
    // SAFETY: an open list.
    unsafe { list.list.quiet().RSSetViewports(viewports) };
}

pub(crate) fn scissors(list: &HostList, rects: &[RECT]) {
    // SAFETY: an open list.
    unsafe { list.list.quiet().RSSetScissorRects(rects) };
}

pub(crate) fn blend_factor(list: &HostList, factor: Option<&[f32; 4]>) {
    // SAFETY: an open list.
    unsafe { list.list.quiet().OMSetBlendFactor(factor) };
}

pub(crate) fn stencil_ref(list: &HostList, reference: u32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || format!("STENCIL REF {reference:#x}"));
    // SAFETY: an open list.
    unsafe { list.list.quiet().OMSetStencilRef(reference) };
}

pub(crate) fn depth_bounds(list: &HostList, min: f32, max: f32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        format!("DEPTH BOUNDS {min}..{max}")
    });
    if !crate::host::host().is_some_and(|h| h.depth_bounds()) {
        return;
    }
    // With `VICTORY_STATE_DEDUP` the list's interface kept once (larp 54bf91a).
    if state_dedup::on() {
        if let Some(l1) = list.list.quiet1() {
            // SAFETY: an open list on a device that supports depth bounds.
            unsafe { l1.OMSetDepthBounds(min, max) };
        }
        return;
    }
    if let Ok(l1) = list.list.quiet().cast::<ID3D12GraphicsCommandList1>() {
        // SAFETY: an open list on a device that supports depth bounds.
        unsafe { l1.OMSetDepthBounds(min, max) };
    }
}

/// The longest wait, in milliseconds, between two looks at a texture slot
/// whose memory is not there yet (`VICTORY_TEXTURE_LOOK_MS`; unset: about
/// four seconds counted in passes, as before). The looks back off 1, 2, 4,
/// ... frames up to it. Measured (run light-22, `crate::texlate`): from
/// the last look that found a slot's memory away to its upload, half under
/// 0.5 s but nine in ten under 32 s: the memory had come long before.
fn look_ms() -> Option<u64> {
    static MS: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        let ms = std::env::var("VICTORY_TEXTURE_LOOK_MS").ok()?.trim().parse::<u64>().ok().filter(|&ms| ms > 0)?;
        tracing::info!(ms, "texture slots waiting for their memory are looked at at least this often (VICTORY_TEXTURE_LOOK_MS)");
        Some(ms)
    })
}

/// The milliseconds of a frame lately (a mean over the last frames), from
/// the pass's frame number and clock.
fn frame_ms(frame: u64, now: u64) -> u64 {
    use std::sync::Mutex;
    static LAST: Mutex<(u64, u64, f64)> = Mutex::new((0, 0, 50.0));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let (was_frame, was_ms, mean) = *last;
    if frame > was_frame {
        if was_frame != 0 {
            let each = now.saturating_sub(was_ms) as f64 / (frame - was_frame) as f64;
            last.2 = mean * 0.9 + each.clamp(1.0, 2000.0) * 0.1;
        }
        last.0 = frame;
        last.1 = now;
    }
    (last.2 as u64).max(1)
}

/// Per-frame texture staging byte budget scaled from the adapter's local VRAM
/// budget (`None` keeps the 192 MiB 12 GiB baseline).
fn staging_budget_per_frame(vram_budget: Option<u64>) -> u64 {
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    match vram_budget {
        Some(budget) if budget <= 6 * GIB => 96 * MIB,
        Some(budget) if budget >= 20 * GIB => 384 * MIB,
        Some(budget) if budget > 12 * GIB => 256 * MIB,
        _ => 192 * MIB,
    }
}

/// The frame [`PASS_FRAME_NANOS`] counts for, and the nanoseconds its runs
/// of the pass over textures picked by index took ([`texspk_pass_ms`]).
/// From trustno1-coder/VIctory-NVIDIA 64d4931b3 (GPL-3.0-or-later).
static PASS_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
static PASS_FRAME_NANOS: AtomicU64 = AtomicU64::new(0);

/// The milliseconds a frame's runs of the pass over textures picked by index
/// take together at most (`VICTORY_TEXSPK_PASS_MS=<n>`, 1 to 1000; unset or
/// 0: each run within `VICTORY_TEXTURE_STAGE_MS` or its early budget alone,
/// as before). The slots left wait for the next frame's runs, as those past a
/// run's time do now; runs before a bake keep their own budget.
///
/// From trustno1-coder/VIctory-NVIDIA 64d4931b3 (voidopcode/vilocity
/// f72092a2b is the same port under another name). There, walking through
/// the world, the pass took 2.2-2.7 s of each 5 s in stretches of frames over
/// 50 ms; with 8 ms (RTX 4090) the mean went from 39.4 to 47.0 fps. Here
/// (ow2 run, open world, ~16 fps) the frame's own and early runs took
/// 1.3-1.7 s of each 5 s, about 18 ms a frame. What changes for the picture:
/// a texture picked by index may show a frame or more later in a burst.
fn texspk_pass_ms() -> Option<u64> {
    static MS: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_TEXSPK_PASS_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&ms| ms > 0)
            .map(|ms| ms.min(1000))
    })
}

/// How many times [`texspk_pass_ms`]' cap a frame's runs may take while the
/// pass catches up on a backlog (`VICTORY_TEXTURE_CATCHUP`: 1,024 slots due
/// or more), `VICTORY_TEXSPK_CATCHUP=<n>` (1 to 8; unset: 3 on Series X, as
/// the catch-up's own time, 1 on Series S; 0 or 1: the plain cap, as before).
///
/// The catch-up gives a backlog three times the run's time, and the cap
/// then took it all back: with `VICTORY_TEXSPK_PASS_MS=8` (the launcher's)
/// a frame's runs had 8 ms backlog or not. On the Series X profile (runs
/// x1-x3, the open-world save) the frame rate is 9-14 against 18 on Series
/// S (run r8g, same save): 0.9-1.0 s of pass a five seconds against 1.5,
/// about 1,100 uploads in both, but 25,000 slots reached against 159,000.
/// The due slots came to 57,000-79,000 (the oldest written 680 to 1,980
/// frames before) against 14,000, and the textures they wait for showed
/// nothing: black ceilings, floors, walls and faces.
// From the catch-up above and trustno1-coder/VIctory-NVIDIA 64d4931b3 (the
// cap); the factor is ours.
fn texspk_catchup() -> u32 {
    static FACTOR: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *FACTOR.get_or_init(|| {
        texspk_catchup_from(
            std::env::var("VICTORY_TEXSPK_CATCHUP").ok().and_then(|v| v.trim().parse::<u32>().ok()),
            crate::console::current() == crate::console::Console::SeriesX,
        )
    })
}

/// [`texspk_catchup`] from what `VICTORY_TEXSPK_CATCHUP` says; unset, 3 on
/// the Series X profile and 1 (the plain cap) on Series S, whose frame rate
/// kept up.
fn texspk_catchup_from(asked: Option<u32>, series_x: bool) -> u32 {
    match asked {
        Some(n) => n.clamp(1, 8),
        None if series_x => 3,
        None => 1,
    }
}

/// A run's time within the frame's cap of `cap_ms` milliseconds when the
/// frame's runs took `spent_ns` nanoseconds already: no more than `span`.
fn pass_span_left(span: std::time::Duration, cap_ms: u64, spent_ns: u64) -> std::time::Duration {
    let cap = std::time::Duration::from_millis(cap_ms);
    span.min(cap.saturating_sub(std::time::Duration::from_nanos(spent_ns)))
}

/// Whether the vertex range `[first, first + count)` fits a buffer of `size`
/// bytes at `stride` bytes per vertex. The sum is taken in u64: added in u32,
/// `first + count` wraps, and a wrapped range would pass for a huge draw.
/// From larpcity/larp fab4a9d (amazedturnip).
fn vertices_fit(first: u32, count: u32, stride: u64, size: u64) -> bool {
    let last = u64::from(first) + u64::from(count);
    last.checked_mul(stride).is_some_and(|len| len <= size)
}

#[cfg(test)]
mod tests {
    use super::{
        depth_companion, early_mb_from, pass_span_left, scan_window_from, staging_budget_per_frame, stencil_view,
        texspk_catchup_from, vertices_fit,
    };

    /// From larpcity/larp fab4a9d (amazedturnip): a near-max `first` plus a
    /// small `count` wrapped in u32 and passed the guard; now refused.
    #[test]
    fn rectangles_vertices_fit_refuses_wrapping_range() {
        let (first, count, stride, size) = (0xFFFF_FFF0u32, 0x20u32, 4u64, 4096u64);
        assert_eq!(u64::from(first.wrapping_add(count)) * stride, 64, "the old wrapped product fit");
        assert!(!vertices_fit(first, count, stride, size), "a range that wraps in u32 is refused");
        assert!(vertices_fit(100, 300, 16, 6400), "in-range draws keep passing");
    }

    /// `VICTORY_TEXTURE_SCAN` and `VICTORY_EARLY_TEXTURES_MB` (from
    /// vix0e0e/VIctory-LITE f702b8022): unset as before, held in range.
    #[test]
    fn the_scan_window_and_early_bytes_are_asked() {
        assert_eq!(scan_window_from(None), 4096);
        assert_eq!(scan_window_from(Some("16384")), 16384);
        assert_eq!(scan_window_from(Some("10")), 1024);
        assert_eq!(scan_window_from(Some("1000000")), 1 << 16);
        assert_eq!(scan_window_from(Some("0")), 4096);
        assert_eq!(early_mb_from(None), 64);
        assert_eq!(early_mb_from(Some("128")), 128);
        assert_eq!(early_mb_from(Some("5000")), 1024);
    }

    /// A backlog's catch-up multiplies the texture pass cap: three times on
    /// Series X unless told, the plain cap on Series S; what is asked is
    /// held to 1-8.
    #[test]
    fn the_texspk_cap_catches_up_on_series_x() {
        assert_eq!(texspk_catchup_from(None, true), 3);
        assert_eq!(texspk_catchup_from(None, false), 1);
        assert_eq!(texspk_catchup_from(Some(0), true), 1);
        assert_eq!(texspk_catchup_from(Some(5), false), 5);
        assert_eq!(texspk_catchup_from(Some(40), true), 8);
    }

    /// A frame's runs of the texture pass share the cap; a run never gets
    /// more than its own time. (From trustno1-coder/VIctory-NVIDIA 64d4931b3.)
    #[test]
    fn a_frames_pass_runs_share_the_texspk_cap() {
        use std::time::Duration;
        let ms = Duration::from_millis;
        assert_eq!(pass_span_left(ms(16), 8, 0), ms(8));
        assert_eq!(pass_span_left(ms(4), 8, 0), ms(4));
        assert_eq!(pass_span_left(ms(16), 8, 5_000_000), ms(3));
        assert_eq!(pass_span_left(ms(16), 8, 9_000_000), Duration::ZERO);
    }

    /// A stencil-plane view takes only the depth plane of the same levels as
    /// its companion. (After TaynanGT/Vice-Tay 292adb5's test.)
    #[test]
    fn the_stencil_view_takes_its_matching_depth_plane() {
        let stencil = [22, 4, 5768, 0, 0, 1, 1, 0, 0, 0];
        assert!(stencil_view(&stencil));
        let mut depth = stencil;
        depth[0] = 21;
        depth[6] = 0;
        assert!(!stencil_view(&depth));
        assert!(!depth_companion(&stencil, &stencil));
        assert!(depth_companion(&stencil, &depth));
        // R32_FLOAT reads plane 0 as well; R24_UNORM_X8 is another texture's.
        depth[0] = 41;
        assert!(depth_companion(&stencil, &depth));
        depth[0] = 46;
        assert!(!depth_companion(&stencil, &depth));
        depth[0] = 21;
        // Another level, another plane, or red from elsewhere: no.
        depth[4] = 1;
        assert!(!depth_companion(&stencil, &depth));
        depth[4] = 0;
        depth[6] = 1;
        assert!(!depth_companion(&stencil, &depth));
        depth[6] = 0;
        depth[2] = 5768 | 1;
        assert!(!depth_companion(&stencil, &depth));
        // 24-bit depth (and the console's 16-bit, through pc_format).
        let stencil = [120, 4, 5768, 0, 0, 1, 1, 0, 0, 0];
        let depth = [119, 4, 5768, 0, 0, 1, 0, 0, 0, 0];
        assert!(depth_companion(&stencil, &depth));
    }

    #[test]
    fn staging_budget_scales_with_vram_budget() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        assert_eq!(staging_budget_per_frame(None), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(4 * GIB)), 96 * MIB);
        assert_eq!(staging_budget_per_frame(Some(6 * GIB)), 96 * MIB);
        assert_eq!(staging_budget_per_frame(Some(8 * GIB)), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(12 * GIB)), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(13 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(14 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(16 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(20 * GIB)), 384 * MIB);
        assert_eq!(staging_budget_per_frame(Some(24 * GIB)), 384 * MIB);
        assert_eq!(staging_budget_per_frame(Some(32 * GIB)), 384 * MIB);
    }
}

#[cfg(test)]
mod tables_memo_tests {
    use super::{EntryMemo, FRESH_KIND, MEMO_SLOTS, MemoMode, MemoSlot, memo_at, memo_hit, record_key};
    use crate::descriptor::VIEW_TAG;

    fn entry() -> EntryMemo {
        EntryMemo {
            handle: 0x1_0000_0040,
            words: [VIEW_TAG, 17, 3],
            kind: 1,
            index: 2,
            host: 0x5000,
            list: 0x6000,
            epoch: 41,
            tested: 0,
            frame: 9,
            views: 77,
        }
    }

    /// An entry is left out only when all it was remembered with is the
    /// same and its host slot is still made from that record.
    #[test]
    fn an_entry_is_left_out_only_as_it_was_left() {
        let probe = entry();
        let slot = MemoSlot { key: probe, depth: false };
        let key = record_key(probe.words);
        assert_eq!(key, 3 << 32 | 17);
        assert!(memo_hit(&slot, &probe, Some(key)));
        // The slot remade from another record, made null, or not asked.
        assert!(!memo_hit(&slot, &probe, Some(key + 1)));
        assert!(!memo_hit(&slot, &probe, Some(0)));
        assert!(!memo_hit(&slot, &probe, None));
        // Anything else that moved on.
        let changes: [fn(&mut EntryMemo); 10] = [
            |e| e.handle += 32,
            |e| e.words[1] += 1,
            |e| e.words[2] += 1,
            |e| e.kind = 2,
            |e| e.index += 1,
            |e| e.host += 8,
            |e| e.list += 8,
            |e| e.epoch += 1,
            |e| e.tested = 0x9000,
            |e| e.views += 1,
        ];
        for (n, change) in changes.iter().enumerate() {
            let mut moved = probe;
            change(&mut moved);
            let quick = Some(record_key(moved.words));
            assert!(!memo_hit(&slot, &moved, quick), "change {n} is seen");
        }
        let mut next_frame = probe;
        next_frame.frame += 1;
        assert!(!memo_hit(&slot, &next_frame, Some(key)), "a new frame");
    }

    /// A record that names no view is never left out, nor an empty place.
    #[test]
    fn records_without_a_view_and_empty_places_are_gone_through() {
        let mut probe = entry();
        probe.words[0] = 0;
        let slot = MemoSlot { key: probe, depth: false };
        assert!(!memo_hit(&slot, &probe, Some(record_key(probe.words))));
        let empty = MemoSlot::default();
        assert!(!memo_hit(&empty, &EntryMemo::default(), Some(0)));
        assert!(!memo_hit(&empty, &EntryMemo::default(), None));
    }

    /// An entry of a table made afresh (no title slot) goes by what it was
    /// remembered with alone.
    #[test]
    fn a_fresh_tables_entry_needs_no_slot() {
        let mut probe = entry();
        probe.host = 0;
        probe.index = 0;
        probe.views = 0;
        probe.kind |= FRESH_KIND;
        let slot = MemoSlot { key: probe, depth: true };
        assert!(memo_hit(&slot, &probe, None));
        let mut moved = probe;
        moved.epoch += 1;
        assert!(!memo_hit(&slot, &moved, None));
    }

    /// A table's entries take places one after the other, wrapping.
    #[test]
    fn a_tables_entries_take_places_in_turn() {
        let base = 0x2_0000_0000u64;
        let places: Vec<usize> = (0..MEMO_SLOTS as u64).map(|k| memo_at(base + k * 32)).collect();
        let mut sorted = places.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), MEMO_SLOTS);
        assert_eq!(memo_at(base), memo_at(base + MEMO_SLOTS as u64 * 32));
    }

    #[test]
    fn the_switch_reads_its_values() {
        assert_eq!(MemoMode::parse(None), MemoMode::Off);
        assert_eq!(MemoMode::parse(Some("0")), MemoMode::Off);
        assert_eq!(MemoMode::parse(Some("1")), MemoMode::On);
        assert_eq!(MemoMode::parse(Some(" 2 ")), MemoMode::Lean);
        assert_eq!(MemoMode::parse(Some("check")), MemoMode::Check);
        assert_eq!(MemoMode::parse(Some("count")), MemoMode::Count);
        assert!(MemoMode::Check.memo() && MemoMode::On.memo() && MemoMode::Lean.memo());
        assert!(!MemoMode::Off.memo() && !MemoMode::Count.memo());
    }
}

#[cfg(test)]
mod record_hash_tests {
    use super::{Few, RecordHash};

    #[test]
    fn a_few_things_are_kept_in_order_however_many() {
        for n in 0..10u32 {
            let mut few: Few<u32, 4> = Few::default();
            (0..n).for_each(|i| few.push(n - i));
            assert_eq!(few.to_vec(), (0..n).map(|i| n - i).collect::<Vec<_>>());
            few.sort_unstable();
            assert_eq!(few.to_vec(), (1..=n).collect::<Vec<_>>());
        }
    }

    #[test]
    fn records_that_differ_hash_apart() {
        let of = |records: &[[u32; 3]]| {
            let mut h = RecordHash::default();
            records.iter().for_each(|r| h.add(*r));
            h.0
        };
        let mut seen = std::collections::HashSet::new();
        // One record, one word or two of it different; runs of zeros; order.
        for a in 0..64u32 {
            for b in 0..64u32 {
                for c in [0, 1, 0x8000_0000, u32::MAX] {
                    assert!(seen.insert(of(&[[a, b, c]])));
                    assert!(seen.insert(of(&[[1, 2, 3], [a, b, c]])));
                    assert!(seen.insert(of(&[[a, b, c], [1, 2, 3], [0, 0, 0]])));
                }
            }
        }
        assert!(seen.insert(of(&[])));
        // (One record of zeros is among the above.)
        let zeros: Vec<u64> = (2..100).map(|n| of(&vec![[0; 3]; n])).collect();
        assert!(zeros.iter().all(|h| seen.insert(*h)));
    }
}

/// `VICTORY_LIST_REUSE`: a spare state has the collections, emptied, their
/// room kept up to `SPARE_MOST`; the old state keeps its dynamic slots.
#[cfg(test)]
mod list_reuse_tests {
    #[test]
    fn list_reuse_take_spare_moves_emptied_collections() {
        let mut s = super::State::default();
        s.pipeline = 0x1234;
        s.heaps = [0x10, 0x20];
        s.targets.extend([1, 2, 3]);
        s.viewports.reserve(8);
        s.target_handles.reserve(super::SPARE_MOST * 4);
        let room = s.targets.capacity();
        let spare = s.take_spare();
        assert_eq!(spare.pipeline, 0);
        assert_eq!(spare.heaps, [0, 0]);
        assert!(spare.targets.is_empty());
        assert_eq!(spare.targets.capacity(), room);
        assert!(spare.viewports.capacity() >= 8);
        assert!(spare.target_handles.capacity() <= super::SPARE_MOST * 2, "a big one is shrunk");
        assert!(s.targets.is_empty(), "moved out");
        assert_eq!(s.heaps, [0x10, 0x20], "the rest stays");
    }
}

#[cfg(test)]
mod zero_alloc_tests {
    use super::{Few, FreshTable, ReadyReader};

    #[test]
    fn fresh_table_readers_match_and_clear_by_epoch() {
        // (Its vector as without `VICTORY_LINE_REUSE=2`, whatever is set.)
        crate::host::line_reuse::LEAN_IN_TEST.set(Some(false));
        let mut table = FreshTable { first: 10, epoch: 0, first_ready: None, ready: Vec::new() };
        let r = |plan: usize, direct_len: usize, stores: bool, tested_depth: usize| ReadyReader {
            plan,
            tested_depth,
            direct_len,
            stores,
            depth: false,
        };
        let (r0, r1, r2, r3) = (r(0x1000, 4, false, 0), r(0x1000, 4, true, 0), r(0x1000, 5, false, 0), r(0x1000, 4, false, 0xdead));
        assert_eq!(table.find_ready(1, &r0), None);
        table.note_ready(1, r0, false);
        assert_eq!(table.find_ready(1, &r0), Some(false));
        assert_eq!(table.find_ready(1, &ReadyReader { depth: true, ..r0 }), Some(false));
        assert_eq!(table.find_ready(1, &r1), None);
        assert_eq!(table.find_ready(1, &r2), None);
        assert_eq!(table.find_ready(1, &r3), None);
        table.note_ready(1, r2, true);
        assert_eq!(table.find_ready(1, &r2), Some(true));
        for i in 0..20usize {
            table.note_ready(1, r(0x2000 + i, 1, false, 0), false);
        }
        assert_eq!(table.ready.len(), 16);
        assert_eq!(table.find_ready(2, &r0), None);
        table.note_ready(2, r3, true);
        assert_eq!(table.ready.len(), 1);
        assert_eq!(table.find_ready(2, &r3), Some(true));
        assert_eq!(table.find_ready(1, &r3), None);
        crate::host::line_reuse::LEAN_IN_TEST.set(None);
    }

    /// `VICTORY_LINE_REUSE=2`: a table whose first reader is kept in place
    /// finds what one with all of them in its vector finds, epoch by epoch.
    #[test]
    fn fresh_table_first_reader_in_place_finds_the_same() {
        use crate::host::line_reuse::LEAN_IN_TEST;
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        let mut plain = FreshTable { first: 0, epoch: 0, first_ready: None, ready: Vec::new() };
        let mut lean = FreshTable { first: 0, epoch: 0, first_ready: None, ready: Vec::new() };
        let mut epoch = 1;
        for _ in 0..20_000 {
            if next(8) == 0 {
                epoch += 1;
            }
            let reader = ReadyReader { plan: next(6), tested_depth: next(2), direct_len: next(3), stores: next(2) == 0, depth: false };
            let depth = next(2) == 0;
            let found = plain.find_ready(epoch, &reader);
            assert_eq!(lean.find_ready(epoch, &reader), found);
            if found.is_none() {
                LEAN_IN_TEST.set(Some(false));
                plain.note_ready(epoch, reader, depth);
                LEAN_IN_TEST.set(Some(true));
                lean.note_ready(epoch, reader, depth);
                LEAN_IN_TEST.set(None);
            }
            assert_eq!(plain.ready.len(), usize::from(lean.first_ready.is_some()) + lean.ready.len());
        }
        assert!(plain.first_ready.is_none());
    }

    #[test]
    fn few_dedup_is_vec_dedup() {
        let cases: [&[u32]; 7] = [&[], &[9], &[1, 1, 2, 2], &[1, 2, 3, 4], &[1, 1, 2, 3, 4, 4, 5], &[1, 1, 2, 3, 4], &[7; 7]];
        for case in cases {
            let mut few: Few<u32, 4> = Few::default();
            for &x in case {
                few.push(x);
            }
            few.dedup();
            let mut want = case.to_vec();
            want.dedup();
            assert_eq!(&*few, &want[..], "{case:?}");
            assert_eq!(few.many.is_empty(), want.len() <= 4, "{case:?}");
            few.push(99);
            want.push(99);
            assert_eq!(&*few, &want[..], "{case:?} then a push");
        }
    }
}

/// From trustno1-coder/VIctory-NVIDIA 0938dd9b0 and 4316d4649.
#[cfg(test)]
mod sample_mask_tests {
    use super::State;

    /// Each pixel of a quad keeps its sample 0 bit; a mask of all samples
    /// (or of all four pixels) is no mask; a list's Reset clears it.
    #[test]
    fn the_sample_mask_picks_pixels_of_each_quad_and_a_reset_clears_it() {
        let mut state = State::default();
        assert_eq!(state.pixel_mask(), None);
        state.set_sample_mask(0xffff_ffff_ffff_0000);
        assert_eq!(state.pixel_mask(), Some(0b1110));
        state.set_sample_mask(0xffff_ffff_0000_ffff);
        assert_eq!(state.pixel_mask(), Some(0b1101));
        state.set_sample_mask(0x0001_0000_0000_0001);
        assert_eq!(state.pixel_mask(), Some(0b1001));
        state.set_sample_mask(u64::MAX);
        assert_eq!(state.pixel_mask(), None, "a mask of all samples is no mask");
        state.set_sample_mask(0x0001_0001_0001_0001);
        assert_eq!(state.pixel_mask(), None, "sample 0 of every pixel: all four pixels");
        state.set_sample_mask(0x0000_0000_0000_ffff);
        state.reset(std::ptr::null());
        assert_eq!(state.pixel_mask(), None, "a list's Reset returns the sample mask to all samples");
    }
}

#[cfg(test)]
mod card_cut_tests {
    use super::*;
    use crate::indirect::Lead;

    /// The enhanced wait before a clamp pass covers what may have written
    /// since the last full wait (`VICTORY_CLAMP_ENHANCED`).
    #[test]
    fn the_enhanced_lead_covers_what_wrote() {
        assert_eq!(lead_for(0), Lead::Compute);
        assert_eq!(lead_for(DREW), Lead::Shading);
        assert_eq!(lead_for(OTHER_WRITE), Lead::Everything);
        assert_eq!(lead_for(DREW | OTHER_WRITE), Lead::Everything);
    }

    /// Anything that may write, and every clamp pass, ends what lets the
    /// next pass leave its wait out (`VICTORY_CLAMP_LEAD_QUIET`); only
    /// dispatches leave the enhanced scope at compute.
    #[test]
    fn writes_and_clamps_end_a_quiet_lead() {
        let key = 0x1234usize;
        let mut s = State::default();
        let clean = |s: &mut State| {
            s.lead_clean = Some(key);
            s.since_wait = 0;
        };
        clean(&mut s);
        s.buffers_written();
        assert_eq!((s.lead_clean, s.since_wait), (None, 0), "a dispatch: compute alone");
        clean(&mut s);
        s.dirty(DREW);
        assert_eq!((s.lead_clean, s.since_wait), (None, DREW), "a draw that may write");
        for write in [State::copied, State::lean_broken, State::wrote] {
            clean(&mut s);
            write(&mut s);
            assert_eq!((s.lead_clean, s.since_wait), (None, OTHER_WRITE));
        }
        clean(&mut s);
        s.clamp_recorded(Lead::Nothing);
        assert_eq!(s.lead_clean, None, "a pass writes the budget the next one reads");
        s.since_wait = DREW | OTHER_WRITE;
        s.clamp_recorded(Lead::Shading);
        assert_eq!(s.since_wait, OTHER_WRITE);
        s.clamp_recorded(Lead::Everything);
        assert_eq!(s.since_wait, 0);
        s.since_wait = DREW;
        s.clamp_recorded(Lead::Every);
        assert_eq!(s.since_wait, 0, "a wait on every resource waits for all");
    }

    /// A barrier of textures alone keeps a run open; any other wait of the
    /// title's ends it (`VICTORY_RUN_THROUGH_TEXTURE_BARRIERS`).
    #[test]
    fn texture_barriers_keep_a_run_open() {
        let mut s = State::default();
        s.lean_after = Some(1);
        s.synced_textures_only();
        assert_eq!(s.lean_after, Some(1));
        s.synced();
        assert_eq!(s.lean_after, None);
    }

    /// What ends a run is kept for the next pass's count, and a title wait
    /// with nothing written since the pass is told apart from one after a
    /// write (`VICTORY_RUN_THROUGH_QUIET_SYNCS`, off in tests).
    #[test]
    fn a_run_end_keeps_its_reason() {
        let open = |s: &mut State| {
            s.lean_after = Some(1);
            s.lean_begun();
        };
        let mut s = State::default();
        open(&mut s);
        s.synced();
        assert_eq!((s.lean_after, s.lean_why), (None, RUN_SYNC_QUIET), "nothing wrote since the pass");
        open(&mut s);
        s.wrote();
        assert_eq!(s.lean_after, Some(1), "a texture write keeps the run");
        s.synced();
        assert_eq!((s.lean_after, s.lean_why), (None, RUN_SYNC), "a wait after a write");
        open(&mut s);
        s.buffers_written();
        assert_eq!(s.lean_why, RUN_DISPATCH);
        // Only the first end counts: a later one finds the run gone.
        s.copied();
        assert_eq!(s.lean_why, RUN_DISPATCH);
        open(&mut s);
        s.lean_broken();
        assert_eq!(s.lean_why, RUN_COPY);
    }
}

/// `VICTORY_INDIRECT_BATCH=4`: what a list keeps of what its shaders may
/// write since its open batch's pass. From ProjectLeonida/mandy 6b4a4fe612.
#[cfg(test)]
mod batch_spans_tests {
    /// A record a culling pass was bound to before the pass is read from the
    /// batch, one a shader is bound to behind the pass is not, and the next
    /// batch begins with nothing.
    #[test]
    fn what_shaders_may_write_is_kept_since_the_pass() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let Ok(list) = host.new_list() else {
            return;
        };
        // A culling pass at the list's start, bound to an argument buffer of 64 records.
        list.shaders_write(0x1000, 64 * 32);
        assert!(list.shaders_wrote_since(0x1000 + 5 * 32, 12));
        // A batch is opened behind it: its pass reads the records as that pass left them.
        list.batch_opened();
        assert!(!list.shaders_wrote_since(0x1000 + 5 * 32, 12), "4 reads it from the batch");
        // A skinning pass behind the batch's pass, bound to other memory: nothing changes.
        list.shaders_write(0x9000, 4096);
        assert!(!list.shaders_wrote_since(0x1000 + 5 * 32, 12));
        // A pass bound to records 8 to 15: those are clamped behind it, the others are not.
        list.shaders_write(0x1000 + 8 * 32, 8 * 32);
        assert!(list.shaders_wrote_since(0x1000 + 8 * 32, 12));
        assert!(list.shaders_wrote_since(0x1000 + 15 * 32, 12));
        assert!(list.shaders_wrote_since(0x1000 + 7 * 32 + 24, 12), "a record that reaches into the range");
        assert!(!list.shaders_wrote_since(0x1000 + 7 * 32, 12));
        assert!(!list.shaders_wrote_since(0x1000 + 16 * 32, 12));
        // The batch opened for one of them begins with nothing declared.
        list.batch_opened();
        assert!(!list.shaders_wrote_since(0x1000 + 8 * 32, 12));
        // A reset list has nothing.
        list.shaders_write(0x1000, 64);
        list.close();
        list.reset();
        assert!(!list.shaders_wrote_since(0x1000, 64));
    }

    /// The switches are off by default: batches as before, no ranges kept.
    #[test]
    fn level_four_is_off_by_default() {
        if std::env::var_os("VICTORY_INDIRECT_BATCH").is_none() {
            assert_eq!(super::batches(), 1);
            assert!(!super::batch_spans());
        }
    }

    /// With 4 a storing dispatch whose bind left a view undeclared ends the
    /// batch; the state's flag is set only for a storing stage's views of
    /// unordered access.
    #[test]
    fn an_untold_view_is_only_one_a_storing_stage_writes() {
        use victory_shader::native::ResourceType;
        let mut s = super::State::default();
        super::STORES.set(false);
        s.untold(ResourceType::Uav);
        assert!(!s.views_untold);
        super::STORES.set(true);
        s.untold(ResourceType::Srv);
        assert!(!s.views_untold);
        s.untold(ResourceType::Uav);
        assert!(s.views_untold);
    }
}

/// From gamingwithhomie/larp a3eef66 (yyc160): the table of strides of every
/// view heap a list's shaders pick buffers from is kept by the list, a second
/// heap bound after the list's heap pass included.
#[cfg(all(test, windows))]
mod strides_kept_tests {
    use super::State;
    use windows::core::Interface;

    /// The object's reference count (an `AddRef` and a `Release`).
    fn refs(object: &windows::Win32::Graphics::Direct3D12::ID3D12Resource) -> u32 {
        // SAFETY: a live object; the count is put back at once.
        unsafe {
            let vtable = object.vtable();
            (vtable.base__.base__.base__.base__.AddRef)(object.as_raw());
            (vtable.base__.base__.base__.base__.Release)(object.as_raw())
        }
    }

    #[test]
    fn every_rebound_stride_table_is_kept_by_the_list() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let Ok(list) = host.new_list() else {
            return;
        };
        let heaps = [crate::descriptor::test_view_heap(), crate::descriptor::test_view_heap()];
        let tables: Vec<_> = heaps
            .iter()
            .map(|&h| crate::descriptor::heap(h).host().expect("a host heap"))
            .collect();
        let before: Vec<u32> = tables.iter().map(|t| refs(t.strides_buffer().unwrap())).collect();
        let mut state = Box::<State>::default();
        for (&h, table) in heaps.iter().zip(&tables) {
            state.set_heaps(&[h]);
            assert_eq!(state.heap_buffers(&list), table.strides_gpu());
            // Asked again in the same list: kept once.
            assert_eq!(state.heap_buffers(&list), table.strides_gpu());
        }
        for (table, before) in tables.iter().zip(&before) {
            assert_eq!(refs(table.strides_buffer().unwrap()), before + 1, "kept by the list, once");
        }
    }
}
