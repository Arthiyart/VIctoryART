//! Title memory by address, for translated shaders that read and write
//! through raw 40-bit addresses (`victory_shader::emit::SLOT_MEMORY`: the
//! console's ray-tracing structure builder and the programs that walk its
//! structures; the structures themselves lie in plain title memory, in no
//! buffer object).
//!
//! A 64 KiB page in a title buffer that holds all of it is in that buffer's
//! copy ([`crate::shadow`]), which every other access uses. A page outside
//! buffers has a page of its own in an **arena**: memory of ours with a copy
//! on the card ([`crate::shadow::by_address`]). The streamed structures lie
//! anywhere between other data (6.6 GB of title memory in 4 MiB windows, run
//! light-1; 8 GB in windows of 256 KiB, light-2), so a page is what is kept.
//!
//! This module keeps what a shader needs to find the pages:
//!
//! - the **directory**: per 64 KiB page of title address space the number
//!   of the copy that holds the page (0: none) and the page's byte offset
//!   in it; one for all lists, entries only ever go from empty to filled.
//!   The CPU writes it in memory of its own and shaders read a copy of that
//!   on the card, brought up to date as title memory is (over the bus, every
//!   step of every ray waited for it);
//! - per view heap a run of slots with a raw unordered access view of each
//!   numbered copy (slot 0 of the run: a null view, for pages without a
//!   copy);
//! - the **faults**: the page numbers shaders found empty, read back here
//!   once a frame, so the pages are there from the next frame on. A pointer a
//!   shader takes out of memory cannot be known before it runs.
//!
//! **A page that is not there when a shader touches it is a lost access**:
//! the read gives 0, the store is dropped, and the fault note only helps
//! the next frame. For the structure builder that is the same as a dropped
//! stage, so before one of its dispatches the host makes ready what it can
//! see the dispatch name:
//!
//! - 256 KiB from each root view outside buffers, and where title memory has a
//!   packed ("dehydrated") structure there, all of it: the title ships its
//!   structures packed, and the builder's rehydration stages unpack each in
//!   place once it is streamed in;
//! - 4 MiB from each unordered access view outside buffers (structures built);
//! - the page of each pair of root constants that is a title address and of
//!   each root constant that is one in 256-byte units;
//! - the first page of every structure a list's upload memory names
//!   (a top-level build's instances).
//!
//! **What comes back to title memory**: what the builder stores in title
//! buffers of at most [`BACK`] bytes it names (the sizes the title reads to
//! make a structure smaller). Structures and scratch memory stay on the card
//! (the first whole run of the builder wrote garbage over the title's
//! objects). So an arena's page is the only place a structure is whole, and
//! title memory must not go over it: of a page the title wrote only the
//! dwords that changed since they were last taken go up. A packed structure
//! goes up whole when the builder comes to it, whatever is known of it: the
//! same bytes streamed in again do not differ from those last taken, and the
//! card holds them unpacked (run light-3: a quarter of the structures
//! unpacked a second time, into garbage all over their neighbours).
//!
//! **Stores are bounded**: a structure the builder misreads makes it store
//! anywhere. Pages of title buffers take its stores only once one of its
//! dispatches was given that buffer as an unordered access view (its scratch
//! memory, its results); what else a store reaches is an arena's.
//!
//! A packed structure is gone when title memory has no header of it any more
//! (looked at over [`SWEEP`] frames); the pages it alone has are given back.
//!
//! Pages taken by a fault are kept under a byte budget
//! (`VICTORY_RT_FAULT_MB`, from trustno1-coder/VIctory-NVIDIA 43ae63fdc): the
//! oldest that no structure owns and no shader has looked at lately go back
//! first, so later faults can still be mapped. `VICTORY_RT_FAULT_KEEP=0`
//! keeps the old, once-only budget.
//!
//! shortcut: a page held for anything else is kept for the rest of the run.
//! shortcut: pages a list does not name are looked at again in turn, over
//! [`SWEEP`] frames.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex, OnceLock};

use victory_shader::emit::{MEMORY_FAULTS, MEMORY_PAGES, MEMORY_READ_ONLY, RT_COUNTS};
use windows::Win32::Graphics::Direct3D12::*;

use crate::descriptor::host::HostHeap;
use crate::host::{HostList, host};
use crate::shadow::Shadow;

/// Copies that can be numbered (the run of heap slots is one longer).
const COPIES: u32 = (1 << 12) - 1;
/// A directory page.
const PAGE: u64 = 1 << 16;
/// An arena's bytes.
const ARENA: u64 = 64 << 20;
/// Arenas in one pool ([`one_arena`]): 32 of 64 MiB, 2 GiB.
const POOL_CHUNKS: usize = 32;
const POOL_BYTES: u64 = ARENA * POOL_CHUNKS as u64;

/// Whether arenas are chunks of reserved buffers of 2 GiB, memory mapped in
/// 64 MiB at a time (`VICTORY_BVH_ONE_ARENA`, on with the structure builder;
/// `0`: a buffer of its own per arena, as before). A pool's arenas are one
/// view, in one slot of the heap: a wave whose lanes read nodes in several
/// arenas took a descriptor waterfall over their views for each node (AMD).
/// Off without the builder. From ReTerryDavis/ReVIctory 925ac0a32.
fn one_arena() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::pipeline::ray_tracing::asked_on() && crate::toggled!("VICTORY_BVH_ONE_ARENA"))
}

/// Whether the arenas of a pool nothing changed in for a few frames, and
/// the directory, are not brought up to date ([`Memory::bring_up`]: each
/// refresh of a 64 MiB arena asked the kernel about its writes, ~12 ms a
/// frame of the submitting thread in a steady ray-traced scene upstream)
/// (`VICTORY_ARENA_COLD_SKIP`, on with the builder; `0`: all of them every
/// time, as before). Of pooled arenas only ([`one_arena`]). From
/// ReTerryDavis/ReVIctory 925ac0a32.
fn cold_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::pipeline::ray_tracing::asked_on() && crate::toggled!("VICTORY_ARENA_COLD_SKIP"))
}

/// Whether, once no more pages are taken from faults ([`FAULTS_ALL`], with
/// `VICTORY_RT_FAULT_KEEP=0` alone: recycled faulted pages never stop),
/// shaders note them in a buffer of the card's own memory nobody reads
/// instead of over the bus (`VICTORY_FAULT_SINK`, on with the builder; `0`:
/// read and logged every frame as before). From ReTerryDavis/ReVIctory
/// 925ac0a32.
fn fault_sink() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::pipeline::ray_tracing::asked_on() && crate::toggled!("VICTORY_FAULT_SINK"))
}

/// Dwords of the faults buffer: the page notes, and past them the walk
/// counts (`VICTORY_RT_COUNT=1`, [`RT_COUNTS`]), which page notes never
/// reach.
const FAULT_DWORDS: u32 = MEMORY_FAULTS + RT_COUNTS;

/// `VICTORY_RT_COUNT=1`: the walk counts the shaders added since the
/// frame-rate line last took them ([`rt_count_line`]), in the order of
/// `victory_shader::emit::RT_STARTED` and the others.
static RT_COUNTED: [std::sync::atomic::AtomicU64; RT_COUNTS as usize] =
    [const { std::sync::atomic::AtomicU64::new(0) }; RT_COUNTS as usize];

/// `VICTORY_RT_COUNT=1`: the walk counts per frame since the last call
/// (`frames` frames went by), a line of its own for the log; `None` without
/// the switch. Rays started, node tests (the average depth of a walk: node
/// tests a ray), the deepest walk since the last line, walks that reached
/// [`victory_shader::emit::RT_DEEP_TURNS`] turns, walks stopped short at
/// `VICTORY_WALK_LIMIT` or the loop limit, walks left and those with a hit
/// (walks the recognizer reads).
pub(crate) fn rt_count_line(frames: f64) -> Option<String> {
    use std::sync::atomic::Ordering;
    use victory_shader::emit::{RT_DEEP, RT_DEEPEST, RT_ENDED, RT_HITS, RT_STARTED, RT_STOPPED, RT_TESTS};
    if !victory_shader::emit::rt_count() {
        return None;
    }
    let take = |k: u32| RT_COUNTED[k as usize].swap(0, Ordering::Relaxed);
    let counts: [u64; 6] = [RT_STARTED, RT_TESTS, RT_DEEP, RT_STOPPED, RT_ENDED, RT_HITS].map(take);
    let deepest = take(RT_DEEPEST);
    Some(rt_count_text(counts, deepest, frames, victory_shader::emit::walk_limit()))
}

/// The text of [`rt_count_line`]: `counts` are the totals of rays started,
/// node tests, deep walks, walks stopped short, walks left and those with a
/// hit over `frames` frames; `deepest` the most turns one walk made;
/// `limit` the walk limit (0: the loop limit).
fn rt_count_text(counts: [u64; 6], deepest: u64, frames: f64, limit: u32) -> String {
    let per = |n: u64| n as f64 / frames.max(1.0);
    let [started, tests, deep, stopped, ended, hits] = counts.map(per);
    let limit = match limit {
        0 => "the loop limit".to_owned(),
        n => format!("VICTORY_WALK_LIMIT={n}"),
    };
    format!(
        "ray walks per frame (VICTORY_RT_COUNT): {started:.0} rays started, {tests:.0} node tests, \
         depth {:.1} node tests a ray on average, deepest walk {deepest} turns, \
         {deep:.0} walks of {} turns or more, {stopped:.0} walks stopped short at {limit} ({:.3}% of rays), \
         {ended:.0} recognized walks left, {hits:.0} with a hit",
        tests / started.max(1.0),
        victory_shader::emit::RT_DEEP_TURNS,
        100.0 * stopped / started.max(1.0)
    )
}

/// What is compared at a time.
const PIECE: usize = 4096;
/// Pages held, at most (3 GiB).
const MOST: usize = 3 << 14;
/// Pages of title memory with small title buffers in them, at most.
const WINDOWS: usize = 512;
/// The biggest packed structure taken for one.
const PACKED: u64 = 64 << 20;
/// For so many frames what a page holds may still be on its way.
const YOUNG: u64 = 4;
/// Free pages there are, at least, when a list is recorded.
const SPARE: usize = 1024;
/// A packed structure not named for so many frames is another one.
const AGAIN: u64 = 8;
/// From a root view; from one that is written (a structure being built).
const VIEW: u64 = 256 << 10;
const BUILT: u64 = 4 << 20;

/// What is readied from a view the builder writes (a structure being
/// built): [`BUILT`], or `VICTORY_BUILT_MB`. From Whiplash-AMD 2026.11.30 (whiplash-amd-source.zip).
fn built() -> u64 {
    static SET: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *SET.get_or_init(|| std::env::var("VICTORY_BUILT_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).map_or(BUILT, |mb| mb << 20))
}
/// The biggest title buffer whose builder results come back.
const BACK: u64 = 256 << 10;
/// Pages taken from the faults in one frame, at most: a ray in a structure
/// that is not right goes anywhere, and 2,048 a frame took all the pages
/// there are in the first seconds (run light-4).
const FAULTS: usize = 128;
/// The once-only budget, when recycling is switched off.
const FAULTS_ALL: usize = 2048;

// From Whiplash-AMD 2026.11.30 (whiplash-amd-source.zip): the switches below,
// all off by default (unset: as before). They act only on title memory by
// address, which only the structure builder and the programs that trace rays
// use: inert while the builder is off but for the traces' faults.

/// Whether the index and vertex buffers the builder's leaf unpacking stage
/// reads are made ready before it runs: `VICTORY_BVH_GEOMETRY=1`, off by
/// default (see where [`geometry_records`] is used in [`ready`]).
fn geometry_ready() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_GEOMETRY").is_some_and(|v| v == "1"))
}

/// The geometry records at `table` in title memory, while they look like
/// D3D12 triangle records (48 bytes: transform, index format, vertex
/// format, index count, vertex count, index buffer, vertex buffer, stride;
/// the leaf stage's third view): each one's index buffer and its bytes (0
/// without one) and vertex buffer and its bytes.
fn geometry_records(table: u64) -> Vec<(u64, u64, u64, u64)> {
    const RECORD: usize = 48;
    const MOST: usize = 1024;
    let title = |a: u64| (1 << 32..1 << 40).contains(&a);
    let mut out = Vec::new();
    let mut bytes = [0u8; RECORD];
    for i in 0..MOST {
        crate::host::copy_mapped(bytes.as_mut_ptr(), (table as usize + i * RECORD) as *const u8, RECORD, false);
        out.extend(geometry_record(&bytes, title));
        if out.len() <= i {
            break;
        }
    }
    out
}

/// One geometry record of [`geometry_records`]: `None` past the last
/// (`title`: whether an address is the title's).
fn geometry_record(bytes: &[u8; 48], title: impl Fn(u64) -> bool) -> Option<(u64, u64, u64, u64)> {
    const BIGGEST: u64 = 64 << 20;
    let d = |at: usize| u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
    let q = |at: usize| u64::from(d(at)) | u64::from(d(at + 4)) << 32;
    let (index_format, indices, vertices) = (d(8), u64::from(d(16)), u64::from(d(20)));
    let (ib, vb, stride) = (q(24), q(32), q(40));
    // The title's records carry the console's own format codes (0x35 for
    // its 16-bit indices); the program takes 42 (R32_UINT) for 32-bit
    // indices and any other for 16-bit ones. A record past the last has
    // no buffers.
    let index_size = match (index_format, ib) {
        (_, 0) => 0,
        (42, _) => 4,
        _ => 2,
    };
    if !title(vb)
        || !(4..=256).contains(&stride)
        || vertices == 0
        || vertices >= 1 << 24
        || indices >= 1 << 26
        || (index_size > 0 && (!title(ib) || indices == 0))
    {
        return None;
    }
    let ib_len = (indices * index_size).min(BIGGEST);
    let vb_len = (vertices * stride).min(BIGGEST);
    Some((if index_size > 0 { ib } else { 0 }, if index_size > 0 { ib_len } else { 0 }, vb, vb_len))
}

/// The slots the builder was asked structures' compacted sizes into (8-byte
/// aligned addresses), for [`is_size_slot`].
static SIZE_SLOTS: std::sync::RwLock<Option<std::collections::HashSet<u64>>> = std::sync::RwLock::new(None);

fn note_size_slot(slot: u64) {
    let mut set = SIZE_SLOTS.write().unwrap_or_else(|e| e.into_inner());
    let set = set.get_or_insert_with(Default::default);
    if set.len() > 1 << 16 {
        set.clear();
    }
    set.insert(slot & !7);
}

/// Whether `[at, at + len)` holds a slot the builder was asked a
/// structure's compacted size into (only with [`slot_copies_late`]).
///
/// The title copies each answer into read-back memory with a buffer copy
/// behind the dispatch that writes it, and reads it there once told the
/// submission ran. A copy into memory without a host copy is done at
/// submission, on the CPU, before any dispatch of the submission ran: the
/// title read the slot's previous answer, sized the clone's target from it,
/// and the clone (which copies the size the structure has) ran over the
/// structures behind its target. Such copies are made once the list has run.
pub(crate) fn is_size_slot(at: u64, len: u64) -> bool {
    if len == 0 || len > 4096 || !slot_copies_late() {
        return false;
    }
    let set = SIZE_SLOTS.read().unwrap_or_else(|e| e.into_inner());
    let Some(set) = set.as_ref() else { return false };
    (at & !7..at + len).step_by(8).any(|a| set.contains(&a))
}

/// Whether copies out of size slots are made once their list has run
/// ([`is_size_slot`]): `VICTORY_SLOT_COPY_LATE=1`, off by default (at
/// submission, as before).
fn slot_copies_late() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SLOT_COPY_LATE").is_some_and(|v| v == "1"))
}

/// Whether both sides of a compaction copy of a structure over 4 MiB are
/// readied whole ([`Memory::size_of_copy`]): `VICTORY_BVH_COPY_WHOLE=1`, off
/// by default (up to 64 MiB a side).
fn copies_whole() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_COPY_WHOLE").is_some_and(|v| v == "1"))
}

/// Frames over which every page is looked at once.
const SWEEP: usize = 128;
/// The faulted pages' budget in MiB when none is given (upstream 1024; half
/// here, for a PC of 16 GB: the arenas are memory of ours too).
const FAULT_MB: u64 = 512;

/// The number of pages `VICTORY_RT_FAULT_MB` asks for ([`FAULT_MB`] by
/// default).
fn fault_pages(value: Option<&str>) -> usize {
    let mb = value.and_then(|v| v.trim().parse::<u64>().ok()).filter(|&n| n > 0).unwrap_or(FAULT_MB);
    (mb.saturating_mul(1 << 20) / PAGE) as usize
}

fn fault_limit() -> usize {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| fault_pages(std::env::var("VICTORY_RT_FAULT_MB").ok().as_deref()))
}

/// Whether faulted pages are recycled under a budget. `=0` keeps the old,
/// once-only budget ([`FAULTS_ALL`]).
fn recycle_faults(value: Option<&str>) -> bool {
    value.is_none_or(|v| v.trim() != "0")
}

fn fault_recycle() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| recycle_faults(std::env::var("VICTORY_RT_FAULT_KEEP").ok().as_deref()))
}

/// [`SWEEP`], or `VICTORY_BVH_SWEEP=<frames>`. From Whiplash-AMD 2026.11.30 (whiplash-amd-source.zip).
fn sweep() -> usize {
    static SET: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *SET.get_or_init(|| {
        let n = std::env::var("VICTORY_BVH_SWEEP").ok().and_then(|v| v.trim().parse().ok()).filter(|&n: &usize| n > 0).unwrap_or(SWEEP);
        if n != SWEEP {
            tracing::info!(frames = n, "title memory by address: every held page looked at again over so many frames");
        }
        n
    })
}

/// What a numbered copy is ([`Memory::kinds`]): a pool's view, a title
/// buffer's copy, a window of title memory itself (a small buffer's results
/// come back), an arena of its own, or a number given back.
const KIND_POOL: u8 = 0;
const KIND_BUFFER: u8 = 1;
const KIND_WINDOW: u8 = 2;
const KIND_ARENA: u8 = 3;
const KIND_FREE: u8 = 4;

/// Frames nothing may have named a copy for before its number is given back
/// ([`orphaned`]), and frames a number given back waits, with the
/// submissions running then, before its slots show nothing and it may be
/// numbered again ([`reusable`]).
const ORPHAN_IDLE: u64 = 16;
const ORPHAN_QUIET: u64 = 16;

/// Whether numbered copies only this module still holds give their numbers
/// back (`VICTORY_MEMORY_ORPHANS=1`; off by default: a number is for the
/// whole run, as before).
///
/// Why. A copy given a number ([`Memory::number`]) was held here for the rest
/// of the run: when the title released its buffer, the copy (its host side,
/// its card side) stayed alive, every list that reads title memory by address
/// still refreshed it ([`Memory::bring_up`] goes over every numbered copy,
/// so that cost grows with the time played), and after 4,095 numbers the
/// next copy got none ("no number left ... its pages read zeros").
///
/// What it does. Once a frame a copy of a title buffer or a window that only
/// this module holds (the buffer table let it go: its title buffer was
/// released or has another copy now; no list that is not reset holds it) and
/// that nothing named for [`ORPHAN_IDLE`] frames loses its number: the
/// directory's entries that named it are emptied (a shader that reaches one
/// notes a fault, and the page gets the copy that answers for that memory
/// now), it is no longer brought up, and it is let go once the submissions
/// running now have finished (`crate::host::retire`). Its slots keep their
/// view until [`ORPHAN_QUIET`] frames have passed and every submission begun
/// when it lost its number has finished; only then do they show nothing
/// (each heap when it is next used) and may the number go to another copy,
/// and only when all 4,095 are out: a shader in flight never reads a number
/// that changed under it. The lists' bring-ups are made again when a number
/// is given to another copy.
///
/// The line once a minute (with or without the switch) says how many copies
/// are numbered and their bytes, how many only this module holds, and what
/// was given back.
///
/// From gamingwithhomie/larp 4778214 (#468, `LARP_MEMORY_ORPHANS`; off there
/// too, its tree gave numbers back already, this one never did): rewritten
/// for this tree, with the quiet time and the heaps' slots added here.
fn orphans_go() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MEMORY_ORPHANS").is_some_and(|v| v == "1"))
}

/// Whether a numbered copy of `kind` loses its number: a title buffer's copy
/// or a window, only this module holds it (`holders`, the strong count of
/// its `Arc`, is 1), and nothing named it for [`ORPHAN_IDLE`] frames.
fn orphaned(kind: u8, holders: usize, named: u64, now: u64) -> bool {
    (kind == KIND_BUFFER || kind == KIND_WINDOW) && holders == 1 && named.saturating_add(ORPHAN_IDLE) <= now
}

/// Whether a number given back in frame `freed`, when submissions up to
/// `started` had begun, may show nothing now (frame `now`, submissions up to
/// `finished` done): [`ORPHAN_QUIET`] frames later and all of those finished.
fn reusable(freed: u64, started: u64, now: u64, finished: u64) -> bool {
    freed.saturating_add(ORPHAN_QUIET) <= now && finished >= started
}

/// Copies given back since the start, and their bytes; numbers given to
/// another copy; numbers whose slots show nothing now.
static ORPHANS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What [`Memory::orphans`] took, let go with [`MEMORY`] unlocked (a copy's
/// drop takes other locks): each once the submissions running now finished.
struct LetGo(Vec<Arc<Shadow>>);

impl Drop for LetGo {
    fn drop(&mut self) {
        for shadow in self.0.drain(..) {
            crate::host::retire(shadow);
        }
    }
}

/// What a draw or dispatch does with title memory by address.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Use {
    Reads,
    /// Stores by address, as the structure builder; `back`: its results in
    /// small title buffers come back.
    Builds { back: bool },
}

/// A page of title memory in an arena.
struct Held {
    /// Where in the arena's memory (ours, the CPU's), and its place there
    /// for shaders: the slot of its view (in `views`), the byte in that
    /// view; its chunk of a pool (in `chunks`) if pooled; the arena's copy.
    at: usize,
    slot: usize,
    gpu_offset: u64,
    chunk: Option<usize>,
    shadow: Arc<Shadow>,
    /// The write-watch asking after which it was last taken (0: never).
    taken: u64,
    /// The frame it was last looked at in, and the one it came in.
    looked: u64,
    born: u64,
    /// Packed structures that have bytes in it, and whether it is held for
    /// them alone.
    owners: u32,
    theirs: bool,
}

/// A reserved buffer of [`POOL_BYTES`] whose [`ARENA`]-sized chunks get
/// memory one at a time, all one view in slot `slot` ([`one_arena`]).
struct ArenaPool {
    buffer: ID3D12Resource,
    slot: usize,
    next_chunk: usize,
    /// The memory mapped in it, kept as long as the pool.
    _heaps: Vec<ID3D12Heap>,
}

/// An arena that is a chunk of an [`ArenaPool`]: the last frame something
/// changed in it, and its free pages ([`cold_skip`]).
struct ArenaChunk {
    shadow: Arc<Shadow>,
    dirty_frame: u64,
    free_pages: u32,
}

/// A free page of an arena, as [`Held`] has it.
struct FreePage {
    slot: usize,
    gpu_offset: u64,
    chunk: Option<usize>,
    at: usize,
    shadow: Arc<Shadow>,
}

/// A packed structure the builder came to.
struct Packed {
    /// The frame it last did.
    frame: u64,
    len: u64,
    /// Its first two dwords in title memory.
    header: u64,
}

struct Memory {
    /// The CPU's entries (number, offset), and the copy shaders read.
    directory: (*mut u32, Arc<Shadow>),
    faults: (ID3D12Resource, *mut u32, u64),
    /// Where shaders note faults once no more are taken ([`fault_sink`]).
    fault_sink: Option<(ID3D12Resource, u64)>,
    /// `VICTORY_RT_COUNT=1`: the walk counts' running totals as last read
    /// ([`Memory::take_rt_counts`]).
    rt_seen: [u32; RT_COUNTS as usize],
    /// Copy `n` is `views[n - 1]`: the buffer of its view and its bytes
    /// (None: a number given back, [`orphans_go`]).
    views: Vec<Option<(ID3D12Resource, u64)>>,
    /// Per view, its copy (None: a pool's, whose chunks are `chunks`, or a
    /// number given back).
    slot_shadows: Vec<Option<Arc<Shadow>>>,
    /// Per view: what it is (`KIND_*`), the frame it was last named in, and
    /// a page it was given for outside its copy's span (a window), if any.
    kinds: Vec<u8>,
    named: Vec<u64>,
    window_page: Vec<Option<u64>>,
    /// Numbers given back ([`orphans_go`]): the frame and the submissions
    /// begun then; those whose slots show nothing now; the numbers whose
    /// slots changed, in order (each heap catches up, `heap_seen`); numbers
    /// given to another copy since the start.
    quieting: VecDeque<(usize, u64, u64)>,
    spare_numbers: Vec<usize>,
    rewrites: Vec<u32>,
    heap_seen: HashMap<usize, usize>,
    reused: u64,
    /// The directory changed for a number given back: brought up by the
    /// next list whatever [`cold_skip`] says.
    directory_owed: bool,
    /// The pools ([`one_arena`]) and their chunks.
    pools: Vec<ArenaPool>,
    chunks: Vec<ArenaChunk>,
    /// The last frame the directory changed in ([`cold_skip`]).
    directory_dirty_frame: u64,
    /// And the frame each 64 KiB of it changed in (`VICTORY_DIR_CHUNKS`).
    dir_chunks: dir_chunks::DirChunks,
    /// Goes up when the directory or a chunk turns dirty in a frame: lists
    /// bring the copies up again ([`ready`]).
    dirty_epoch: u64,
    /// Places of title buffers' copies among `views`.
    numbers: HashMap<usize, usize>,
    /// Arenas: their copy, address.
    arenas: Vec<(Arc<Shadow>, usize)>,
    /// By title page.
    pages: HashMap<u64, Held>,
    /// Their numbers in the order they came, and where the sweep is.
    order: Vec<u64>,
    sweep: usize,
    /// Windows of title memory itself ([`Memory::map`]).
    windows: usize,
    /// Packed structures the builder came to: the frame it last did.
    packed: HashMap<u64, Packed>,
    /// Their addresses in the order they came, and where the sweep is.
    packed_order: Vec<u64>,
    packed_sweep: usize,
    /// Places of pages that are free.
    free: Vec<FreePage>,
    /// Copies of title buffers the builder may store in.
    open: std::collections::HashSet<usize>,
    /// Pages still held after a fault.
    fault_held: Faults,
    /// Structures whose compacted size the builder was asked for: where the
    /// size goes ([`Memory::size_of_copy`], `VICTORY_BVH_COPY_WHOLE`). From
    /// Whiplash-AMD 2026.11.30 (whiplash-amd-source.zip).
    size_slots: HashMap<u64, u64>,
    /// Per host view heap (by address): the first slot of its run, and how
    /// many copies have their view there.
    heaps: HashMap<usize, (u32, u32)>,
    /// The frame the faults were last read in.
    frame: u64,
    /// Pages asked for this frame that are not the title's memory.
    refused: std::collections::HashSet<u64>,
    /// A page of title memory at a time ([`Memory::bring`]: one copy of it,
    /// not 16 of 4 KiB; From ReTerryDavis/ReVIctory 925ac0a32).
    bring_buf: Box<[u8; PAGE as usize]>,
    stats: Stats,
    #[cfg(feature = "diagnostics")]
    dump: dump::Dump,
    #[cfg(feature = "diagnostics")]
    trace: trace::Trace,
}

/// Since the last report.
#[derive(Default)]
struct Stats {
    from: Option<(std::time::Instant, u64)>,
    uses: [u64; 2],
    faults: u64,
    unknown: u64,
    back: u64,
    /// Pages looked at, bytes that changed, packed structures sent.
    looked: u64,
    changed: u64,
    packed: u64,
    packed_bytes: u64,
    gone: u64,
    /// Pages that came for an address in constants, a written view, another
    /// view, a structure named in upload memory.
    came: [u64; 4],
    micros: u64,
    /// Looks put off while another asking held the range (`VICTORY_MEMORY_NO_WAIT`).
    put_off: u64,
    /// Geometry records whose index and vertex buffers were made ready for
    /// the leaf unpacking stage (`VICTORY_BVH_GEOMETRY`). From Whiplash-AMD
    /// 2026.11.30 (whiplash-amd-source.zip).
    geometry: u64,
    /// Copies of structures over 4 MiB readied whole (`VICTORY_BVH_COPY_WHOLE`).
    copies_sized: u64,
}

/// Pages taken from faults and still held. The order is only a hint: a page
/// given back with its packed structure leaves a stale entry, and one that is
/// protected goes to the back for the next pass.
#[derive(Default)]
struct Faults {
    live: HashSet<u64>,
    order: VecDeque<u64>,
}

impl Faults {
    fn add(&mut self, page: u64) {
        if self.live.insert(page) {
            self.order.push_back(page);
        }
    }

    fn forgot(&mut self, page: u64) {
        self.live.remove(&page);
    }

    fn len(&self) -> usize {
        self.live.len()
    }

    /// The oldest pages to let go while over `limit`, leaving the protected
    /// ones in the ring. Each page is looked at at most once per call.
    fn retire(&mut self, limit: usize, mut protected: impl FnMut(u64) -> bool) -> Vec<u64> {
        let mut gone = Vec::new();
        for _ in 0..self.order.len() {
            if self.live.len() <= limit {
                break;
            }
            let Some(page) = self.order.pop_front() else { break };
            if !self.live.contains(&page) {
                continue;
            }
            if protected(page) {
                self.order.push_back(page);
                continue;
            }
            self.live.remove(&page);
            gone.push(page);
        }
        gone
    }
}

// SAFETY: the mappings are of memory the struct owns; all access is under
// the mutex.
unsafe impl Send for Memory {}

static MEMORY: Mutex<Option<Memory>> = Mutex::new(None);

/// From trustno1-coder/VIctory-NVIDIA 5dcb18297 (log only): timings for the
/// "title memory by address" line, taken (swapped to 0) when it is written:
/// calls of [`ready`] and the nanoseconds in them; the calls that found
/// [`MEMORY`] locked and the nanoseconds they waited for it (the clock is
/// read for the wait only when the lock is not free at once); the arenas
/// tried ([`Memory::another`]) and their nanoseconds; the deferred
/// [`Memory::land`] calls at submissions, with their own wait for the lock;
/// the [`Memory::bring_up`] calls (refreshes of every copy recorded into a
/// list) and their nanoseconds.
// `VICTORY_DIR_CHUNKS`: the directory brought up by the parts of it changed.
mod dir_chunks;

mod timing {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    pub(super) static READY: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    pub(super) static WAIT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    pub(super) static ANOTHER: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    pub(super) static LAND: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    pub(super) static BRING_UP: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    /// [`super::Memory::land`]'s look whether its page is there, and of
    /// those looks the ones the card's blocks answered
    /// ([`super::land_table_first`]).
    pub(super) static PROBE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    pub(super) static BY_TABLE: AtomicU64 = AtomicU64::new(0);

    /// Counts a call into `what` and its nanoseconds when it is dropped.
    pub(super) struct Timed(&'static [AtomicU64; 2], std::time::Instant);

    impl Timed {
        pub(super) fn new(what: &'static [AtomicU64; 2]) -> Timed {
            Timed(what, std::time::Instant::now())
        }
    }

    impl Drop for Timed {
        fn drop(&mut self) {
            self.0[0].fetch_add(1, Relaxed);
            self.0[1].fetch_add(self.1.elapsed().as_nanos() as u64, Relaxed);
        }
    }

    /// `(calls, nanoseconds)` of `what` since it was last taken.
    pub(super) fn take(what: &[AtomicU64; 2]) -> (u64, u64) {
        (what[0].swap(0, Relaxed), what[1].swap(0, Relaxed))
    }
}

/// [`MEMORY`], locked; the wait counted in [`timing::WAIT`] when it was not
/// free at once.
fn lock_memory() -> std::sync::MutexGuard<'static, Option<Memory>> {
    match MEMORY.try_lock() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let _waited = timing::Timed::new(&timing::WAIT);
            MEMORY.lock().unwrap_or_else(|e| e.into_inner())
        }
    }
}

/// What a draw binds.
pub(crate) struct Ready {
    pub(crate) directory: u64,
    pub(crate) faults: u64,
    /// The view heap slot of the null view; copy `n`'s view is `n` further.
    pub(crate) base: u32,
}

impl Memory {
    fn new() -> Option<Memory> {
        let host = host()?;
        let bytes = u64::from(MEMORY_PAGES) * 8;
        // Zeroed, and watched for writes as the title's memory is.
        let entries = crate::upload::reserve(bytes as usize)?;
        let directory = crate::shadow::by_address(entries as u64, bytes)?;
        // Ours alone to write ([`fill`]): with `VICTORY_MEMORY_OWNED=1` its
        // writes are told, not asked for (trustno1-coder/VIctory-NVIDIA
        // 59e7a0133).
        crate::watch::own(entries, bytes as usize);
        crate::host::name(&directory.buffer, || "title memory by address: directory".into());
        let (faults, data) = host.shared_buffer(u64::from(FAULT_DWORDS) * 4)?;
        crate::host::name(&faults, || "title memory by address: faults".into());
        // SAFETY: a fresh mapping of at least that many bytes.
        unsafe { std::ptr::write_bytes(data, 0, FAULT_DWORDS as usize * 4) };
        // SAFETY: a live buffer.
        let gpu = unsafe { faults.GetGPUVirtualAddress() };
        tracing::info!("title memory by address: a shader reads or writes through raw addresses");
        let mut m = Memory {
            directory: (entries as *mut u32, directory),
            faults: (faults, data.cast::<u32>(), gpu),
            fault_sink: None,
            rt_seen: [0; RT_COUNTS as usize],
            views: Vec::new(),
            slot_shadows: Vec::new(),
            kinds: Vec::new(),
            named: Vec::new(),
            window_page: Vec::new(),
            quieting: VecDeque::new(),
            spare_numbers: Vec::new(),
            rewrites: Vec::new(),
            heap_seen: HashMap::new(),
            reused: 0,
            directory_owed: false,
            pools: Vec::new(),
            chunks: Vec::new(),
            directory_dirty_frame: 0,
            dir_chunks: dir_chunks::DirChunks::new(),
            dirty_epoch: 0,
            numbers: HashMap::new(),
            arenas: Vec::new(),
            pages: HashMap::new(),
            order: Vec::new(),
            sweep: 0,
            windows: 0,
            packed: HashMap::new(),
            packed_order: Vec::new(),
            packed_sweep: 0,
            free: Vec::new(),
            open: Default::default(),
            fault_held: Faults::default(),
            size_slots: HashMap::new(),
            heaps: HashMap::new(),
            frame: u64::MAX,
            refused: Default::default(),
            bring_buf: Box::new([0; PAGE as usize]),
            stats: Stats::default(),
            #[cfg(feature = "diagnostics")]
            dump: Default::default(),
            #[cfg(feature = "diagnostics")]
            trace: Default::default(),
        };
        // The first pool first: its view is copy 1, the first slot after the
        // null view (no memory until arenas come).
        if one_arena() {
            m.pool();
        }
        Some(m)
    }

    /// Another pool ([`one_arena`]), if a slot and a reserved buffer are left.
    fn pool(&mut self) -> Option<usize> {
        if self.views.len() >= COPIES as usize {
            return None;
        }
        let buffer = host()?.reserved_uav_buffer(POOL_BYTES)?;
        let n = self.pools.len();
        crate::host::name(&buffer, || format!("title memory by address: arena pool {n}"));
        let slot = self.views.len();
        self.views.push(Some((buffer.clone(), POOL_BYTES)));
        self.slot_shadows.push(None);
        self.kinds.push(KIND_POOL);
        self.named.push(self.frame);
        self.window_page.push(None);
        self.pools.push(ArenaPool { buffer, slot, next_chunk: 0, _heaps: Vec::new() });
        tracing::info!(
            pool = n,
            slot,
            mb = POOL_BYTES >> 20,
            "title memory by address: a pool of arenas, one view (VICTORY_BVH_ONE_ARENA=0: a view per arena)"
        );
        Some(n)
    }

    /// Where shaders note faults: once no more pages are taken from them,
    /// with [`fault_sink`], a buffer of the card's own nobody reads.
    fn faults_gpu(&mut self) -> u64 {
        // Only with the once-only budget (`VICTORY_RT_FAULT_KEEP=0`): pages
        // recycled under a budget (the default) are taken from faults for
        // the whole run, so faults are always read.
        if fault_sink() && !fault_recycle() && !victory_shader::emit::rt_count() && self.fault_held.len() >= FAULTS_ALL {
            if self.fault_sink.is_none()
                && let Some(host) = host()
                && let Some(buffer) = host.uav_buffer(u64::from(FAULT_DWORDS) * 4)
            {
                crate::host::name(&buffer, || "title memory by address: faults nobody reads".into());
                // SAFETY: a live buffer.
                let gpu = unsafe { buffer.GetGPUVirtualAddress() };
                self.fault_sink = Some((buffer, gpu));
            }
            if let Some((_, gpu)) = &self.fault_sink {
                return *gpu;
            }
        }
        self.faults.2
    }

    /// The directory's entries of pages `[first, last]` changed this frame
    /// ([`cold_skip`]; by its 64 KiB parts with `VICTORY_DIR_CHUNKS`, a part
    /// that turns changed bringing the copies up again as the first change
    /// of a frame does).
    fn mark_directory_dirty(&mut self, first: u64, last: u64) {
        let part = dir_chunks::mode() != dir_chunks::Mode::Off && self.dir_chunks.mark(first, last, self.frame);
        if self.directory_dirty_frame != self.frame || part {
            self.directory_dirty_frame = self.frame;
            self.dirty_epoch = self.dirty_epoch.wrapping_add(1);
        }
    }

    /// The pooled arena `chunk` changed this frame ([`cold_skip`]).
    fn mark_chunk_dirty(&mut self, chunk: Option<usize>) {
        if let Some(c) = chunk.and_then(|c| self.chunks.get_mut(c))
            && c.dirty_frame != self.frame
        {
            c.dirty_frame = self.frame;
            self.dirty_epoch = self.dirty_epoch.wrapping_add(1);
        }
    }

    /// A free page, counted off its chunk's.
    fn pop_free(&mut self) -> Option<FreePage> {
        let page = self.free.pop()?;
        if let Some(c) = page.chunk.and_then(|c| self.chunks.get_mut(c)) {
            c.free_pages = c.free_pages.saturating_sub(1);
        }
        Some(page)
    }

    /// The directory's entry of `page`.
    fn entry(&self, page: u64) -> *mut u32 {
        debug_assert!(page < u64::from(MEMORY_PAGES));
        // SAFETY: inside the directory.
        unsafe { self.directory.0.add(page as usize * 2) }
    }

    /// The place in `views` of the copy that holds `page`, if one does.
    fn copy_of(&self, page: u64) -> Option<usize> {
        if page >= u64::from(MEMORY_PAGES) {
            return None;
        }
        // SAFETY: an entry of the directory.
        ((unsafe { self.entry(page).read() } & !MEMORY_READ_ONLY) as usize).checked_sub(1)
    }

    /// Whether `page` can be given a place: in the directory, not turned down
    /// this frame, and the title's GPU memory. (A shader's pointer, or a
    /// constant taken for an address, may be anything.)
    fn possible(&mut self, page: u64) -> bool {
        // Not the last entry: addresses past the directory read it, and it
        // stays empty.
        if page < 0x1_0000 || page >= u64::from(MEMORY_PAGES) - 1 || self.refused.contains(&page) {
            return false;
        }
        let at = (page * PAGE) as usize;
        let _who = crate::host::clock::Who::of(crate::host::clock::who::MEMORY);
        let ours = crate::texture::committed(at as *const u8, PAGE as usize)
            && crate::watch::writes(at, at + PAGE as usize, true).is_some();
        if !ours {
            self.refused.insert(page);
            self.stats.unknown += 1;
        }
        ours
    }

    /// Gives a copy of `kind` a number, if one is left: a new one, or, once
    /// all are out, one given back ([`orphans_go`]) whose slots show nothing
    /// now.
    fn number(&mut self, shadow: Arc<Shadow>, kind: u8) -> Option<usize> {
        let key = Arc::as_ptr(&shadow) as usize;
        if let Some(&n) = self.numbers.get(&key) {
            self.named[n] = self.frame;
            return Some(n);
        }
        let again = self.views.len() >= COPIES as usize;
        if again && self.spare_numbers.is_empty() {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(COPIES, "title memory by address: no number left for another copy; its pages read zeros"));
            return None;
        }
        // SAFETY: a live buffer.
        let flags = unsafe { shadow.buffer.GetDesc() }.Flags;
        if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
            return None;
        }
        let len = shadow.span().1;
        let view = Some((shadow.buffer.clone(), len));
        let n = match again.then(|| self.spare_numbers.pop()).flatten() {
            Some(n) => {
                // Its slots show nothing (every heap used lately caught up,
                // and none in flight reads it): each shows the new view from
                // its next use on, before anything is recorded with it.
                self.views[n] = view;
                self.slot_shadows[n] = Some(shadow);
                self.kinds[n] = kind;
                self.named[n] = self.frame;
                self.window_page[n] = None;
                self.rewrites.push(n as u32);
                self.reused += 1;
                ORPHANS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                n
            }
            None => {
                self.views.push(view);
                self.slot_shadows.push(Some(shadow));
                self.kinds.push(kind);
                self.named.push(self.frame);
                self.window_page.push(None);
                self.views.len() - 1
            }
        };
        self.numbers.insert(key, n);
        Some(n)
    }

    /// Once a frame ([`orphans_go`]): the numbers of copies only this module
    /// holds are given back, their copies go to `let_go`; numbers given back
    /// long enough ago show nothing from now on and may be numbered again.
    fn orphans(&mut self, let_go: &mut Vec<Arc<Shadow>>) {
        let (_, finished) = crate::host::submissions();
        while let Some(&(n, freed, started)) = self.quieting.front() {
            if !reusable(freed, started, self.frame, finished) {
                break;
            }
            self.quieting.pop_front();
            self.views[n] = None;
            self.rewrites.push(n as u32);
            self.spare_numbers.push(n);
            ORPHANS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let now = self.frame;
        let gone: Vec<usize> = (0..self.slot_shadows.len())
            .filter(|&n| {
                self.slot_shadows[n]
                    .as_ref()
                    .is_some_and(|shadow| orphaned(self.kinds[n], Arc::strong_count(shadow), self.named[n], now))
            })
            .collect();
        if gone.is_empty() {
            return;
        }
        // (Those the title made and the host has not begun get the next numbers.)
        let started = crate::host::submissions().0 + crate::queue::queued();
        for n in gone {
            let Some(shadow) = self.slot_shadows[n].take() else { continue };
            self.numbers.remove(&(Arc::as_ptr(&shadow) as usize));
            self.open.remove(&n);
            if self.kinds[n] == KIND_WINDOW {
                self.windows = self.windows.saturating_sub(1);
            }
            self.kinds[n] = KIND_FREE;
            let (first, len) = shadow.span();
            let pages = (first / PAGE..(first + len).div_ceil(PAGE)).chain(self.window_page[n].take());
            for page in pages {
                if self.copy_of(page) == Some(n) {
                    // SAFETY: an entry of the directory (`copy_of` read it), under the mutex.
                    unsafe {
                        self.entry(page).write_volatile(0);
                        self.entry(page).add(1).write_volatile(0);
                    }
                    crate::watch::owner_told(self.entry(page) as usize, 8);
                    self.mark_directory_dirty(page, page);
                }
            }
            ORPHANS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            ORPHANS[1].fetch_add(len, std::sync::atomic::Ordering::Relaxed);
            self.quieting.push_back((n, now, started));
            let_go.push(shadow);
        }
        self.directory_owed = true;
    }

    /// Once a minute, with or without [`orphans_go`]: the numbered copies by
    /// kind and their bytes, those only this module holds, and what was
    /// given back.
    fn numbers_line(&self) {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let now = crate::host::now_ms();
        let next = NEXT.load(std::sync::atomic::Ordering::Relaxed);
        if now < next {
            return;
        }
        NEXT.store(now + 60_000, std::sync::atomic::Ordering::Relaxed);
        // Per kind: numbers and bytes; then idle and held by this module alone.
        let mut by = [[0u64; 2]; 4];
        let (mut idle, mut alone) = ([0u64; 2], [0u64; 2]);
        for n in 0..self.views.len() {
            let Some((_, len)) = &self.views[n] else { continue };
            if self.kinds[n] == KIND_FREE {
                continue;
            }
            let kind = usize::from(self.kinds[n]);
            by[kind][0] += 1;
            by[kind][1] += len;
            if self.named[n].saturating_add(ORPHAN_IDLE) <= self.frame {
                idle[0] += 1;
                idle[1] += len;
            }
            if let Some(shadow) = &self.slot_shadows[n]
                && Arc::strong_count(shadow) == 1
                && (self.kinds[n] == KIND_BUFFER || self.kinds[n] == KIND_WINDOW)
            {
                alone[0] += 1;
                alone[1] += len;
            }
        }
        let [given, given_bytes, reused, quiet] = [0, 1, 2, 3].map(|i| ORPHANS[i].load(std::sync::atomic::Ordering::Relaxed));
        tracing::info!(
            "title memory by address, numbered copies: {} of {} numbers out; title buffers' copies {} ({} MB), windows {} ({} MB), arenas {} ({} MB), pools {} ({} MB); \
             named by none for {} frames {} ({} MB); held by this module alone {} ({} MB); given back so far {} ({} MB), {} of them quiet, {} waiting, \
             {} numbers spare, {} given to another copy (VICTORY_MEMORY_ORPHANS={})",
            self.views.len() - self.spare_numbers.len() - self.quieting.len(),
            COPIES,
            by[1][0],
            by[1][1] >> 20,
            by[2][0],
            by[2][1] >> 20,
            by[3][0],
            by[3][1] >> 20,
            by[0][0],
            by[0][1] >> 20,
            ORPHAN_IDLE,
            idle[0],
            idle[1] >> 20,
            alone[0],
            alone[1] >> 20,
            given,
            given_bytes >> 20,
            quiet,
            self.quieting.len(),
            self.spare_numbers.len(),
            reused,
            u8::from(orphans_go()),
        );
    }

    /// Gives `page` a place, if it has none and the memory is the title's;
    /// whether it has one then.
    fn map(&mut self, page: u64) -> bool {
        if let Some(n) = self.copy_of(page) {
            if let Some(named) = self.named.get_mut(n) {
                *named = self.frame;
            }
            return true;
        }
        if !self.possible(page) {
            return false;
        }
        let start = page * PAGE;
        if crate::shadow::in_buffer(start, PAGE).is_some() {
            let Some(shadow) = crate::shadow::find(start, PAGE) else {
                return false;
            };
            let fresh = !self.numbers.contains_key(&(Arc::as_ptr(&shadow) as usize));
            let Some(n) = self.number(shadow.clone(), KIND_BUFFER) else {
                return false;
            };
            // Every page the copy holds whole, not only the one asked for.
            // shortcut: a page of a title buffer inside this one that has a
            // copy of its own is given this copy too.
            if fresh {
                let (first, len) = shadow.span();
                let mut at = first.next_multiple_of(PAGE);
                while at + PAGE <= first + len && at / PAGE < u64::from(MEMORY_PAGES) - 1 {
                    let entry = self.entry(at / PAGE);
                    // SAFETY: an entry of the directory.
                    if unsafe { entry.read() } == 0 {
                        close(entry, n, at - first);
                        self.mark_directory_dirty(at / PAGE, at / PAGE);
                    }
                    at += PAGE;
                }
            }
            // SAFETY: as above.
            if unsafe { self.entry(page).read() } == 0 {
                close(self.entry(page), n, start - shadow.span().0);
                self.mark_directory_dirty(page, page);
            }
            return true;
        }
        // Small title buffers in it: what the builder stores in them comes
        // back, so title memory itself.
        if self.windows < WINDOWS && crate::shadow::small_buffer_in(start, PAGE, BACK) {
            if let Some(shadow) = crate::shadow::by_address(start, PAGE)
                && let Some(n) = self.number(shadow, KIND_WINDOW)
            {
                self.windows += 1;
                self.window_page[n] = Some(page);
                fill(self.entry(page), n, 0);
                self.mark_directory_dirty(page, page);
                return true;
            }
            return false;
        }
        if self.pages.len() >= MOST {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(MOST, "title memory by address: no more pages are taken; others read zeros"));
            return false;
        }
        if let Some(free) = self.pop_free() {
            self.hold(page, free);
            return true;
        }
        if !self.another() {
            return false;
        }
        let Some(free) = self.pop_free() else {
            return false;
        };
        self.hold(page, free);
        true
    }

    /// An arena at `at` as the next chunk of a pool ([`one_arena`]): its
    /// view's slot, its place in the view, its chunk and its copy. None
    /// without pools, or where the memory could not be made (a buffer of its
    /// own then).
    fn another_pooled(&mut self, at: usize) -> Option<(usize, u64, Option<usize>, Arc<Shadow>)> {
        if !one_arena() {
            return None;
        }
        let n = match self.pools.iter().position(|p| p.next_chunk < POOL_CHUNKS) {
            Some(n) => n,
            None => self.pool()?,
        };
        let (offset, slot) = (self.pools[n].next_chunk as u64 * ARENA, self.pools[n].slot);
        let (shadow, heap) = crate::shadow::by_address_in(at as u64, ARENA, &self.pools[n].buffer, offset)?;
        let pool = &mut self.pools[n];
        pool.next_chunk += 1;
        pool._heaps.push(heap);
        let chunk = self.chunks.len();
        self.chunks.push(ArenaChunk { shadow: shadow.clone(), dirty_frame: self.frame, free_pages: (ARENA / PAGE) as u32 });
        self.dirty_epoch = self.dirty_epoch.wrapping_add(1);
        Some((slot, offset, Some(chunk), shadow))
    }

    /// Another arena's pages.
    ///
    /// With [`arena_backoff`], after one that could not be made no other is
    /// tried before the next frame (from edsuuu/VI-BR-PORT ea3518362).
    fn another(&mut self) -> bool {
        let frame = crate::frame::current();
        if arena_backoff() && !ARENA_FAILED.may_try(frame) {
            return false;
        }
        let _timed = timing::Timed::new(&timing::ANOTHER);
        let arenas = self.arenas.len();
        let failed = |why: usize| {
            if arena_backoff() {
                ARENA_FAILED.failed(frame);
            }
            let times = ARENA_FAILED.count(why);
            if times.is_power_of_two() {
                tracing::warn!(
                    arenas,
                    times,
                    backoff = arena_backoff(),
                    "title memory by address: no other arena ({}; VICTORY_ARENA_BACKOFF=1 tries none again in the frame)",
                    ["the address range has no room for one", "its copy could not be made"][why]
                );
            }
        };
        let Some(at) = crate::upload::reserve(ARENA as usize) else {
            failed(0);
            return false;
        };
        // Written here alone ([`Memory::bring`], [`Memory::take`]), and every
        // write told: with `VICTORY_MEMORY_OWNED=1` the kernel is not asked
        // about 64 MiB for each list that brings the arenas up to date.
        crate::watch::own(at, ARENA as usize);
        let (slot, offset, chunk, shadow) = match self.another_pooled(at) {
            Some(pooled) => pooled,
            None => {
                let Some(shadow) = crate::shadow::by_address(at as u64, ARENA) else {
                    failed(1);
                    crate::watch::disown(at);
                    return false;
                };
                let Some(slot) = self.number(shadow.clone(), KIND_ARENA) else {
                    failed(1);
                    crate::watch::disown(at);
                    return false;
                };
                (slot, 0, None, shadow)
            }
        };
        self.arenas.push((shadow.clone(), at));
        // The lowest first.
        self.free.extend((0..(ARENA / PAGE) as usize).rev().map(|i| FreePage {
            slot,
            gpu_offset: offset + i as u64 * PAGE,
            chunk,
            at: at + i * PAGE as usize,
            shadow: shadow.clone(),
        }));
        true
    }

    /// `page` is held at the free page `free`.
    fn hold(&mut self, page: u64, free: FreePage) {
        let (slot, gpu_offset) = (free.slot, free.gpu_offset);
        let held = Held {
            at: free.at,
            slot,
            gpu_offset,
            chunk: free.chunk,
            shadow: free.shadow,
            taken: 0,
            looked: u64::MAX,
            born: self.frame,
            owners: 0,
            theirs: false,
        };
        self.pages.insert(page, held);
        self.order.push(page);
        fill(self.entry(page), slot, gpu_offset);
        self.mark_directory_dirty(page, page);
    }

    /// Gives `page`'s arena place back and clears its directory entry.
    fn release(&mut self, page: u64) {
        self.fault_held.forgot(page);
        let Some(held) = self.pages.remove(&page) else { return };
        if let Some(c) = held.chunk.and_then(|c| self.chunks.get_mut(c)) {
            c.free_pages += 1;
        }
        self.free.push(FreePage { slot: held.slot, gpu_offset: held.gpu_offset, chunk: held.chunk, at: held.at, shadow: held.shadow });
        // SAFETY: an entry of the directory, under the mutex.
        unsafe { self.entry(page).write_volatile(0) };
        crate::watch::owner_told(self.entry(page) as usize, 8);
        self.mark_directory_dirty(page, page);
    }

    /// The packed structure at `address` is gone: the pages it alone had are
    /// given back.
    fn gone(&mut self, address: u64) {
        let Some(packed) = self.packed.remove(&address) else { return };
        for page in address / PAGE..=(address + packed.len - 1) / PAGE {
            let Some(held) = self.pages.get_mut(&page) else { continue };
            held.owners = held.owners.saturating_sub(1);
            if held.owners == 0 && held.theirs {
                self.release(page);
            }
        }
        self.stats.gone += 1;
    }

    /// Faulted pages the builder may still store to stay: those of a packed
    /// structure, and ones taken or looked at in the last [`YOUNG`] frames.
    /// The rest go back oldest first until the budget is met.
    fn retire_faults(&mut self) {
        let frame = self.frame;
        let pages = &self.pages;
        let gone = self.fault_held.retire(fault_limit(), |page| {
            pages.get(&page).is_some_and(|held| {
                held.owners != 0
                    || held.theirs
                    || held.born.saturating_add(YOUNG) >= frame
                    || held.looked.saturating_add(YOUNG) >= frame
            })
        });
        for page in gone {
            self.release(page);
        }
    }

    /// The packed structure at `address` gave way to another one at the same
    /// address ([`Memory::land`]): as [`Memory::gone`], but its pages stay
    /// where they are, and the new structure takes them as they are.
    ///
    /// From trustno1-coder/VIctory-NVIDIA 49269a799. Given back and placed
    /// again, they would go to other places in the arenas (the free list
    /// hands them out last-in first), while the submission that lands the
    /// new structure has asked the write watch already: the card's directory
    /// would still name the old places when the builder unpacks the new
    /// structure there, and its packed bytes would go up to the new places,
    /// where nothing unpacks them again. Rays then walk packed bytes as nodes
    /// until their iteration limit: frames of seconds, for as long as such a
    /// structure stays in the scene. `VICTORY_BVH_KEEP_REPLACED=0`: given
    /// back, as before.
    fn replaced(&mut self, address: u64) {
        if !crate::toggled!("VICTORY_BVH_KEEP_REPLACED") {
            return self.gone(address);
        }
        let Some(packed) = self.packed.remove(&address) else { return };
        for page in address / PAGE..=(address + packed.len - 1) / PAGE {
            if let Some(held) = self.pages.get_mut(&page) {
                held.owners = held.owners.saturating_sub(1);
            }
        }
        self.stats.gone += 1;
    }

    /// Whether the packed structure at `address` is still in title memory.
    fn there(&self, address: u64) -> bool {
        let mut header = [0u8; 8];
        crate::texture::committed(address as *const u8, 8) && {
            crate::host::copy_mapped(header.as_mut_ptr(), address as *const u8, 8, false);
            self.packed.get(&address).is_some_and(|p| p.header == u64::from_le_bytes(header))
        }
    }

    /// Looks at some of the pages and packed structures again.
    fn look_again(&mut self) {
        for _ in 0..self.order.len().div_ceil(sweep()) {
            self.sweep = (self.sweep + 1) % self.order.len();
            let page = self.order[self.sweep];
            if self.pages.contains_key(&page) {
                self.bring(page, page + 1);
            } else {
                self.order.swap_remove(self.sweep);
                if self.order.is_empty() {
                    break;
                }
            }
        }
        for _ in 0..self.packed_order.len().div_ceil(sweep()) {
            self.packed_sweep = (self.packed_sweep + 1) % self.packed_order.len();
            let address = self.packed_order[self.packed_sweep];
            if !self.packed.contains_key(&address) {
                self.packed_order.swap_remove(self.packed_sweep);
                if self.packed_order.is_empty() {
                    break;
                }
            } else if !self.there(address) {
                self.gone(address);
            }
        }
    }

    /// A dispatch of the builder was given `address` to write: if it is in a
    /// title buffer's copy, stores by address reach that from here on.
    fn opens(&mut self, address: u64) {
        let Some(n) = self.map(address / PAGE).then(|| self.copy_of(address / PAGE)).flatten() else {
            return;
        };
        if self.pages.contains_key(&(address / PAGE)) || !self.open.insert(n) {
            return;
        }
        let Some(shadow) = self.slot_shadows.get(n).cloned().flatten() else {
            return;
        };
        // (Its pages hold what the CPU writes beside the builder's scratch.)
        shadow.keep_stores();
        let (first, len) = shadow.span();
        tracing::info!(
            start = format_args!("{first:#x}"),
            len,
            "title memory by address: the structure builder may store in a title buffer"
        );
        for page in first.div_ceil(PAGE)..(first + len) / PAGE {
            if self.copy_of(page) == Some(n) {
                fill(self.entry(page), n, page * PAGE - first);
                self.mark_directory_dirty(page, page);
            }
        }
    }

    /// [`Memory::map`] of the pages of `[address, address + len)`, up to the
    /// first that is not the title's, and what the title wrote there since
    /// they were taken goes into the arenas.
    fn ready(&mut self, address: u64, len: u64) {
        let first = address / PAGE;
        let mut end = first;
        while end * PAGE < address + len && self.map(end) {
            end += 1;
        }
        self.bring(first, end);
    }

    /// Takes the pages `[first, end)` that are in arenas from title memory
    /// where it wrote them.
    fn bring(&mut self, first: u64, end: u64) {
        // Once a frame: the builder names the same pages list after list.
        let frame = self.frame;
        if !(first..end).any(|page| self.pages.get(&page).is_some_and(|h| h.looked != frame)) {
            return;
        }
        // From trustno1-coder/VIctory-NVIDIA e555130b0: not while a
        // submission asks the write watch (`VICTORY_MEMORY_NO_WAIT=1`): every
        // recording thread waits on the mutex. The pages keep what they last
        // took and a later draw looks again. A page never taken waits.
        let never = (first..end).any(|page| self.pages.get(&page).is_some_and(|h| h.looked != frame && h.taken == 0));
        if !never && no_wait() && crate::watch::would_wait((first * PAGE) as usize, (end * PAGE) as usize, true) {
            self.stats.put_off += 1;
            return;
        }
        let started = std::time::Instant::now();
        let answer = {
            let _who = crate::host::clock::Who::of(crate::host::clock::who::MEMORY);
            crate::watch::writes((first * PAGE) as usize, (end * PAGE) as usize, true)
        };
        for page in first..end {
            let Some(held) = self.pages.get_mut(&page) else {
                continue;
            };
            if held.looked == frame {
                continue;
            }
            held.looked = frame;
            self.stats.looked += 1;
            let wrote = answer
                .as_ref()
                .map(|(_, w)| w.binary_search_by_key(&(page as usize), |w| w.0).map_or(0, |i| w[i].1));
            let now = answer.as_ref().map_or(1, |a| a.0);
            let stale = held.taken == 0 || wrote.is_none_or(|w| w > held.taken);
            if !stale {
                continue;
            }
            let never = std::mem::replace(&mut held.taken, now.max(1)) == 0;
            let (held_at, chunk, shadow) = (held.at, held.chunk, held.shadow.clone());
            let base = held_at - shadow.span().0 as usize;
            // The whole page at once (pages that are not there read as
            // zeros; From ReTerryDavis/ReVIctory 925ac0a32), compared a piece
            // at a time.
            crate::host::copy_mapped(self.bring_buf.as_mut_ptr(), (page * PAGE) as *const u8, PAGE as usize, false);
            // The pieces that took something: from the first to past the last.
            let mut wrote = (usize::MAX, 0);
            for piece in (0..PAGE as usize).step_by(PIECE) {
                let title: &[u8; PIECE] = self.bring_buf[piece..piece + PIECE].try_into().expect("a piece");
                // SAFETY: a page of an arena of ours, under the mutex.
                let ours = unsafe { std::slice::from_raw_parts_mut((held_at + piece) as *mut u8, PIECE) };
                let changed = merge(title, ours, never);
                if changed != 0 {
                    wrote = (wrote.0.min(piece), piece + PIECE);
                }
                self.stats.changed += changed as u64 * 4;
            }
            if wrote.0 < wrote.1 {
                crate::watch::owner_told(held_at + wrote.0, wrote.1 - wrote.0);
            }
            if never {
                shadow.resend(base, base + PAGE as usize);
            }
            if never || wrote.0 < wrote.1 {
                self.mark_chunk_dirty(chunk);
            }
        }
        self.stats.micros += started.elapsed().as_micros() as u64;
    }

    /// The bytes of a packed structure title memory has at `address` by now,
    /// and its first two dwords.
    fn packed_at(&self, address: u64) -> Option<(u64, u64)> {
        if address & 0xFF != 0 {
            return None;
        }
        let mut header = [0u8; 8];
        crate::host::copy_mapped(header.as_mut_ptr(), address as *const u8, 8, false);
        let header = u64::from_le_bytes(header);
        Some((packed_len(header)?, header))
    }

    /// At the submission of a list whose builder dispatch was given `address`
    /// outside buffers, in the order of its copies: what title memory has
    /// there now goes up. When the dispatch is recorded it may not be there
    /// yet: the title's queue waits for its streaming. (Nothing is asked of
    /// the write watch here: the submission's asking stands.)
    fn land(&mut self, address: u64) {
        let page = address / PAGE;
        let there = {
            let _timed = timing::Timed::new(&timing::PROBE);
            land_page_there(page * PAGE)
        };
        if !there {
            return;
        }
        let Some((len, header)) = self.packed_at(address) else {
            // Anything else: what came since its page was first taken.
            for page in page..=(address + VIEW - 1) / PAGE {
                if self.pages.get(&page).is_some_and(|h| h.born + YOUNG >= self.frame) {
                    self.take(page, 0, PAGE as usize, false);
                }
            }
            return;
        };
        if let Some(known) = self.packed.get_mut(&address) {
            let soon = known.frame + AGAIN >= self.frame;
            known.frame = self.frame;
            if known.header == header && soon {
                return;
            }
            if known.header != header {
                self.replaced(address);
            }
        }
        let last = (address + len - 1) / PAGE;
        if !self.packed.contains_key(&address) {
            self.packed.insert(address, Packed { frame: self.frame, len, header });
            self.packed_order.push(address);
            for page in page..=last {
                let new = self.copy_of(page).is_none();
                if new && !self.place(page) {
                    continue;
                }
                if let Some(held) = self.pages.get_mut(&page) {
                    held.owners += 1;
                    held.theirs |= new;
                }
            }
            self.stats.packed_bytes += len;
        }
        for page in page..=last {
            let from = address.max(page * PAGE) - page * PAGE;
            let to = (address + len).min((page + 1) * PAGE) - page * PAGE;
            self.take(page, from as usize, to as usize, true);
        }
        self.stats.packed += 1;
    }

    /// A place in an arena for a page of committed title memory, at a
    /// submission: only one there is already (the list brings up the arenas
    /// it knew when it was recorded).
    fn place(&mut self, page: u64) -> bool {
        if page < 0x1_0000
            || page >= u64::from(MEMORY_PAGES) - 1
            || !crate::texture::committed((page * PAGE) as *const u8, PAGE as usize)
            || crate::shadow::in_buffer(page * PAGE, PAGE).is_some()
        {
            return false;
        }
        let Some(free) = self.pop_free() else {
            return false;
        };
        self.hold(page, free);
        // (`fill` told the directory's write when it is owned.)
        crate::watch::owner_wrote(self.entry(page) as usize, 8);
        self.take(page, 0, PAGE as usize, true);
        true
    }

    /// Bytes `from..to` of `page` from title memory into its arena's page, at
    /// a submission; `whole`: sent whether they differ from those last taken
    /// or not.
    fn take(&mut self, page: u64, from: usize, to: usize, whole: bool) {
        let Some(held) = self.pages.get(&page) else { return };
        let (held_at, chunk, shadow) = (held.at, held.chunk, held.shadow.clone());
        let base = held_at - shadow.span().0 as usize;
        let mut title = [0u8; PIECE];
        let mut at = from;
        let mut wrote = whole;
        while at < to {
            let n = (PIECE - at % PIECE).min(to - at);
            crate::host::copy_mapped(title.as_mut_ptr(), (page as usize * PAGE as usize + at) as *const u8, n, false);
            // SAFETY: a page of an arena of ours, under the mutex.
            let ours = unsafe { std::slice::from_raw_parts_mut((held_at + at) as *mut u8, n) };
            if *ours != title[..n] {
                ours.copy_from_slice(&title[..n]);
                crate::watch::owner_wrote(held_at + at, n);
                wrote = true;
            }
            at += n;
        }
        if whole {
            shadow.resend(base + from, base + to);
        }
        if wrote {
            self.mark_chunk_dirty(chunk);
        }
    }

    /// `VICTORY_RT_COUNT=1`: what the walks counted since the last frame
    /// (running totals the shaders add to and nobody clears: a total read
    /// while the card adds is taken whole the next frame), added to
    /// [`RT_COUNTED`] for the frame-rate line.
    fn take_rt_counts(&mut self) {
        if !victory_shader::emit::rt_count() {
            return;
        }
        for (k, seen) in self.rt_seen.iter_mut().enumerate() {
            // SAFETY: inside the faults' mapping ([`FAULT_DWORDS`]); the GPU
            // may be adding to it.
            let at = unsafe { self.faults.1.add(MEMORY_FAULTS as usize + k) };
            if k == victory_shader::emit::RT_DEEPEST as usize {
                // A maximum, not a running total: taken, and set back to 0
                // (a raise the card makes in between may be lost: only a
                // diagnostic).
                // SAFETY: as above; the mapping is the host's to write too.
                let most = unsafe {
                    let most = at.read_volatile();
                    at.write_volatile(0);
                    most
                };
                RT_COUNTED[k].fetch_max(u64::from(most), std::sync::atomic::Ordering::Relaxed);
                continue;
            }
            // SAFETY: as above.
            let now = unsafe { at.read_volatile() };
            let added = now.wrapping_sub(*seen);
            *seen = now;
            RT_COUNTED[k].fetch_add(u64::from(added), std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// The pages shaders found empty since the last frame.
    fn take_faults(&mut self) {
        // Shaders note them where nobody reads ([`fault_sink`]): no page is
        // taken from them any more.
        if self.fault_sink.is_some() {
            return;
        }
        let mut pages = Vec::new();
        for i in 1..MEMORY_FAULTS as usize {
            // SAFETY: inside the faults' mapping; the GPU may be writing,
            // a number missed now is written again next frame.
            let at = unsafe { self.faults.1.add(i) };
            // SAFETY: as above.
            let page = unsafe { at.read_volatile() };
            if page != 0 {
                pages.push(u64::from(page));
                // SAFETY: as above.
                unsafe { at.write_volatile(0) };
            }
        }
        if pages.is_empty() {
            return;
        }
        pages.sort_unstable();
        let mut made = 0;
        let recycle = fault_recycle();
        let limit = if recycle { fault_limit() } else { FAULTS_ALL };
        for &page in &pages {
            if made < FAULTS && self.fault_held.len() < limit && self.copy_of(page).is_none() && self.map(page) {
                made += 1;
                if recycle {
                    if self.pages.contains_key(&page) {
                        self.fault_held.add(page);
                    }
                } else {
                    // The old count: every page made.
                    self.fault_held.add(page);
                    self.bring(page, page + 1);
                }
            }
            // A page may be faulted again before what it holds is on the
            // card. What the title wrote since it was taken goes up here.
            if recycle && self.pages.contains_key(&page) {
                self.bring(page, page + 1);
            }
        }
        if recycle {
            self.retire_faults();
        }
        self.stats.faults += pages.len() as u64;
        // Each is an access that read 0 or was dropped.
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let said = SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if said < 40 || said.is_multiple_of(100) {
            let some: Vec<String> = pages
                .iter()
                .step_by(pages.len().div_ceil(12))
                .map(|&p| format!("{:#x}", p * PAGE))
                .collect();
            tracing::warn!(
                frame = self.frame,
                pages = pages.len(),
                made,
                held = self.pages.len(),
                ?some,
                "title memory by address: shaders touched pages that had no copy (those accesses read 0 or were dropped); those that are the title's are there now"
            );
        }
    }

    /// The structures named in a list's upload memory around `address`
    /// (instances of a top-level build: a structure's address is their last
    /// 8 bytes): the first page of each.
    fn named_in_upload(&mut self, address: u64) {
        let Some((from, len)) = crate::upload::block(address as usize) else {
            return;
        };
        // SAFETY: the block is handed out and stays mapped; the title wrote
        // it before it recorded the dispatch.
        let words = unsafe { std::slice::from_raw_parts(from as *const u64, len / 8) };
        // Not the pages that have a place and were looked at this frame
        // already, nor any twice (From ReTerryDavis/ReVIctory 925ac0a32: no
        // set of them hashed per list).
        let frame = self.frame;
        let mut pages: Vec<u64> = words
            .iter()
            .filter(|&&word| word & 0xFF == 0 && (1 << 32..1 << 37).contains(&word))
            .map(|&word| word / PAGE)
            .filter(|&page| self.copy_of(page).is_none() || self.pages.get(&page).is_some_and(|h| h.looked != frame))
            .collect();
        pages.sort_unstable();
        pages.dedup();
        for page in pages {
            if self.map(page) {
                self.bring(page, page + 1);
            }
        }
    }

    /// A small title buffer whose results come back, if its pages are
    /// windows of title memory itself (or a copy of the buffer's own).
    fn small(&mut self, list: &HostList, start: u64, len: u64) {
        let mut at = start;
        while at < start + len {
            let page = at / PAGE;
            let n = ((page + 1) * PAGE).min(start + len) - at;
            self.map(page);
            if let Some(k) = self.copy_of(page)
                && !self.pages.contains_key(&page)
                && let Some(shadow) = self.slot_shadows.get(k).cloned().flatten()
            {
                shadow.used_as(crate::volume::ADDR);
                shadow.refresh(list, at, n);
                shadow.shader_writes(list, at, n, 1);
                self.stats.back += 1;
            }
            at += n;
        }
    }

    /// Every copy is brought up to date when `list` is submitted, after what
    /// it deferred so far (once until a copy of the title's intervenes).
    ///
    /// With [`cold_skip`] not the pooled arenas nothing changed in for some
    /// frames, nor the directory: each refresh asked the kernel about the
    /// writes to all 64 MiB. `land`: the list's submission takes title memory
    /// into arenas ([`Memory::land`]): the directory, and the chunks with
    /// free pages it may take, are brought up too.
    fn bring_up(&mut self, list: &HostList, land: bool) {
        let _timed = timing::Timed::new(&timing::BRING_UP);
        // (Frames a list recorded in one may be submitted in.)
        const DIRTY_WINDOW: u64 = YOUNG + 4;
        let skip = cold_skip();
        // (A number given back: brought up whenever it came, [`orphans_go`].)
        let owed = std::mem::take(&mut self.directory_owed);
        if !skip || land || owed || self.frame <= self.directory_dirty_frame.saturating_add(DIRTY_WINDOW) {
            let (start, len) = self.directory.1.span();
            self.directory.1.used_as(crate::volume::ADDR);
            // (`VICTORY_DIR_CHUNKS`: the parts changed within the window
            // alone; a number given back and a landing, whole as before.)
            match dir_chunks::mode() {
                dir_chunks::Mode::On if skip && !land && !owed => {
                    dir_chunks::count(dir_chunks::BY_PARTS, 1);
                    let directory = &self.directory.1;
                    self.dir_chunks.for_each_run(self.frame, len, |off, part| {
                        dir_chunks::count(dir_chunks::RUNS, 1);
                        dir_chunks::count(dir_chunks::KIB, part >> 10);
                        directory.refresh(list, start + off, part);
                    });
                }
                mode => {
                    if mode == dir_chunks::Mode::Check && skip && !land && !owed {
                        self.dir_chunks.check(start, len, self.frame);
                    }
                    if mode != dir_chunks::Mode::Off {
                        dir_chunks::count(dir_chunks::WHOLE, 1);
                    }
                    self.directory.1.refresh(list, start, len);
                }
            }
        }
        for shadow in self.slot_shadows.iter().flatten() {
            let (start, len) = shadow.span();
            shadow.used_as(crate::volume::ADDR);
            shadow.refresh(list, start, len);
        }
        for chunk in &self.chunks {
            if !skip || (land && chunk.free_pages > 0) || self.frame <= chunk.dirty_frame.saturating_add(DIRTY_WINDOW) {
                let (start, len) = chunk.shadow.span();
                chunk.shadow.used_as(crate::volume::ADDR);
                chunk.shadow.refresh(list, start, len);
            }
        }
    }

    /// Every ten seconds or so, what was used.
    /// The size of a structure the builder copies (compacts) from `from`: what
    /// the title read for it from the slot its size was asked into, if that
    /// is a size over 4 MiB and under 64 MiB. The copy wrote it whole: past
    /// the 4 MiB readied from a written view its stores were dropped and the
    /// structure stood cut off (Whiplash run bt: of 937 structures 17 were
    /// over 4 MiB, up to 48 MiB). From Whiplash-AMD 2026.11.30 (whiplash-amd-source.zip).
    fn size_of_copy(&self, from: u64) -> Option<u64> {
        if from < 1 << 32 || crate::shadow::in_buffer(from, 1).is_some() {
            return None;
        }
        let slot = *self.size_slots.get(&from)?;
        let mut b = [0u8; 8];
        crate::host::copy_mapped(b.as_mut_ptr(), slot as *const u8, 8, false);
        let len = u64::from_le_bytes(b);
        (BUILT < len && len <= 64 << 20).then_some(len)
    }

    fn report(&mut self) {
        let now = std::time::Instant::now();
        let (since, frame) = *self.stats.from.get_or_insert((now, self.frame));
        if now.duration_since(since).as_secs_f64() < 10.0 {
            return;
        }
        let frames = self.frame.wrapping_sub(frame).max(1) as f64;
        let s = std::mem::take(&mut self.stats);
        dir_chunks::line(frames);
        let ms = |(_, nanos): (u64, u64)| nanos as f64 / 1e6 / frames;
        let calls = |(calls, _): (u64, u64)| calls as f64 / frames;
        let (ready, wait, another, land, bring_up) = (
            timing::take(&timing::READY),
            timing::take(&timing::WAIT),
            timing::take(&timing::ANOTHER),
            timing::take(&timing::LAND),
            timing::take(&timing::BRING_UP),
        );
        // From Whiplash-AMD 2026.11.30 (whiplash-amd-source.zip): what its switches did.
        if s.geometry > 0 || s.copies_sized > 0 {
            tracing::info!(
                geometry = s.geometry,
                copies_sized = s.copies_sized,
                "title memory by address: since the last line, geometry records whose buffers were made ready, and big structures' copies readied whole"
            );
        }
        tracing::info!(
            "title memory by address: {} pages ({} MB) in {} arenas ({} pools), {} views in all; per frame {:.0} dispatches that read, {:.0} that build, \
             {:.1} pages that had no copy, {:.1} pages turned down, {:.1} results brought back; {:.0} pages looked at, {:.1} KB changed, \
             {:.1} packed structures ({} there), {:.2} ms, {:.1} looks put off; {} windows; since the last line {} KB of packed structures came and {} of them went, \
             and pages for constants {}, views written {}, others {}, upload memory {}, faults in all {}; \
             timings per frame: {:.3} ms in ready over {:.0} calls, of it {:.3} ms waiting for the lock ({:.1} waits), \
             {:.3} ms making arenas ({:.2} tried), {:.3} ms in bring-ups ({:.1}), {:.3} ms landing at submissions ({:.0})",
            self.pages.len(),
            (self.pages.len() as u64 * PAGE) >> 20,
            self.arenas.len(),
            self.pools.len(),
            self.views.len(),
            s.uses[0] as f64 / frames,
            s.uses[1] as f64 / frames,
            s.faults as f64 / frames,
            s.unknown as f64 / frames,
            s.back as f64 / frames,
            s.looked as f64 / frames,
            s.changed as f64 / 1024.0 / frames,
            s.packed as f64 / frames,
            self.packed.len(),
            s.micros as f64 / 1000.0 / frames,
            s.put_off as f64 / frames,
            self.windows,
            s.packed_bytes >> 10,
            s.gone,
            s.came[0],
            s.came[1],
            s.came[2],
            s.came[3],
            self.fault_held.len(),
            ms(ready),
            calls(ready),
            ms(wait),
            calls(wait),
            ms(another),
            calls(another),
            ms(bring_up),
            calls(bring_up),
            ms(land),
            calls(land)
        );
        let probe = timing::take(&timing::PROBE);
        let by_table = timing::BY_TABLE.swap(0, std::sync::atomic::Ordering::Relaxed);
        tracing::info!(
            "title memory by address: landing's look whether a structure's page is there, per frame: {:.1} looks, {:.4} ms, {:.1} answered by the card's blocks (VICTORY_LAND_TABLE_FIRST={})",
            calls(probe),
            ms(probe),
            by_table as f64 / frames,
            u8::from(land_table_first()),
        );
        self.stats.from = Some((now, self.frame));
    }
}

/// Whether the page of 64 KiB at `start` is there for [`Memory::land`]: all
/// of it committed and readable ([`crate::texture::committed`]), or, with
/// [`land_table_first`], a block the card owns (`crate::gpu_owned`) first.
fn land_page_there(start: u64) -> bool {
    if land_table_first() && crate::gpu_owned::is_owned_block(start as usize / crate::gpu_owned::BLOCK) {
        timing::BY_TABLE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return true;
    }
    crate::texture::committed(start as *const u8, PAGE as usize)
}

/// Whether [`Memory::land`] asks the card's own table of blocks
/// (`crate::gpu_owned`, `VICTORY_RECOMP_READBACK`) whether its page is there
/// before the kernel (`VICTORY_LAND_TABLE_FIRST=1`; off by default).
///
/// From lobomfz/VIctory-xmem 76eddb856d (Mateo Zariquiey, no switch
/// upstream): there a page on the card is not in the working set, and
/// `committed` read a byte of each of its 16 kernel pages over the bus:
/// 56 us a call, copies 8.3 -> 0.45 ms a frame with ray tracing (RX 9070).
/// Here `committed` asks the kernel's working set first and passes an owned
/// block's pages without the read (`crate::texture`'s `readable`), and what
/// is known to be there is not asked again (`VICTORY_COMMITTED_CACHE`): the
/// whole landing took 0.04-0.27 ms a frame (run t95-base-2, "landing at
/// submissions"). What is left is one kernel question per landing on an
/// owned block: the line "landing's look whether a structure's page is
/// there" says how much.
///
/// Why it is exact. A memory page is a block of `crate::gpu_owned` (both
/// 64 KiB, aligned), and `readable` counts each kernel page of an owned
/// block as there whatever the working set says: `committed` answers yes for
/// it, as this does without the question. Not with
/// `VICTORY_COMMITTED_QUERY=1` (`VirtualQuery`, whose answer may differ).
fn land_table_first() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::switch::on("VICTORY_LAND_TABLE_FIRST") && std::env::var_os("VICTORY_COMMITTED_QUERY").is_none_or(|v| v != "1")
    })
}

/// Whether, after an arena could not be made ([`Memory::another`]), none is
/// tried again in the same frame (`VICTORY_ARENA_BACKOFF=1`; off: at every
/// ask, as before).
///
/// The builder asks for arenas at every dispatch while the spare pages are
/// few, thousands of times a frame, and each ask searched the address range
/// below 2^37 in the kernel again once it was full (30 s frames on an RTX
/// 4090 upstream). With it the frame goes on with the pages it has; their
/// lack is the same, found once. From edsuuu/VI-BR-PORT ea3518362 (after
/// neverresetbr/ICONIC-GDK-NVIDIA).
fn arena_backoff() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_ARENA_BACKOFF"))
}

/// [`Memory::another`]'s failures: the frame of the last one (with
/// [`arena_backoff`]) and how many there were of each kind, for the log.
struct ArenaFailed {
    frame: std::sync::atomic::AtomicU64,
    times: [std::sync::atomic::AtomicU64; 2],
}

impl ArenaFailed {
    const fn new() -> ArenaFailed {
        ArenaFailed {
            frame: std::sync::atomic::AtomicU64::new(u64::MAX),
            times: [const { std::sync::atomic::AtomicU64::new(0) }; 2],
        }
    }

    /// Whether an arena may be tried in `frame`: none failed in it.
    fn may_try(&self, frame: u64) -> bool {
        self.frame.load(std::sync::atomic::Ordering::Relaxed) != frame
    }

    /// One failed in `frame`.
    fn failed(&self, frame: u64) {
        self.frame.store(frame, std::sync::atomic::Ordering::Relaxed);
    }

    /// Counts a failure of kind `why`: how many there were of it.
    fn count(&self, why: usize) -> u64 {
        self.times[why].fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
    }
}

static ARENA_FAILED: ArenaFailed = ArenaFailed::new();

/// A list with this key ([`HostList::used`]) asks the builder for sizes.
const SIZES: usize = usize::MAX - (9 << 33);

/// Whether a submission that asks for the sizes of structures is waited for,
/// and landed, before the title goes on (`VICTORY_BVH_SIZES_WAIT=1`; off).
///
/// Off: it does not help. In run light-15, with it, 33 of 154 copies had the
/// slot's old size still (all of them recorded one frame after the size was
/// asked for) against 53 of 230 in light-11, 48 of 275 dynamic structures
/// were good, and the title asks in every frame, so every frame waits (109 ms
/// against 90). The title reads the slot before our submission of the asking
/// list is through, or reads it for another purpose; not known.
///
/// The title asks for a new structure's compacted size (a program of one
/// thread stores it into a small buffer), reads it a frame or two later
/// without looking whether it is there, takes memory of that size and copies
/// the structure into it. With submissions that land up to two frames late it
/// read what the slot held before, some other structure's size, and the copy
/// wrote over its neighbours: of 230 such copies of run light-11, 99 were
/// asked for two frames earlier and landed in that frame, none of those with
/// the right size.
/// `VICTORY_MEMORY_NO_WAIT=1` (off by default): a page look is put off while
/// a submission asks the write watch about its range (trustno1-coder/
/// VIctory-NVIDIA e555130b0).
fn no_wait() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MEMORY_NO_WAIT").is_some_and(|v| v == "1"))
}

fn sizes_wait() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_SIZES_WAIT").is_some_and(|v| v == "1"))
}

/// Whether a dispatch of the builder is its program of a structure's size:
/// one thread, the structure's address and what to store (1: the compacted
/// size) as constants, a small title buffer to store into.
fn asks_size(written: &[u64], constants: &[u32], threads: Option<[u32; 3]>) -> bool {
    threads == Some([1, 1, 1])
        && matches!(*constants, [_, hi, 1..=3, ..] if (1..0x20).contains(&hi))
        && written.first().is_some_and(|&at| crate::shadow::in_buffer(at, 1).is_some_and(|b| b.1 <= BACK))
}

/// The 4 KiB pages the builder's programs of a size store in
/// (`VICTORY_BVH_SIZE_COPY=1`, `crate::host::place::late_size_copy`; from
/// trustno1-coder/VIctory-NVIDIA 1788f1117).
static SIZE_PAGES: Mutex<std::collections::BTreeSet<u64>> = Mutex::new(std::collections::BTreeSet::new());

fn size_page(at: u64) {
    SIZE_PAGES.lock().unwrap_or_else(|e| e.into_inner()).insert(at / 4096);
}

/// Whether `[at, at + len)` lies in pages the builder's programs of a size
/// store in.
pub(crate) fn in_size_pages(at: u64, len: u64) -> bool {
    let pages = SIZE_PAGES.lock().unwrap_or_else(|e| e.into_inner());
    len > 0 && (at / 4096..=(at + len - 1) / 4096).all(|p| pages.contains(&p))
}

/// Whether one of `lists` asks for sizes.
pub(crate) fn asked_sizes<'a>(lists: impl Iterator<Item = &'a HostList>) -> bool {
    let mut lists = lists;
    let asked = sizes_wait() && lists.any(|l| l.used(SIZES));
    if asked {
        static TIMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = TIMES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n.is_power_of_two() || n.is_multiple_of(100) {
            tracing::info!(n, frame = crate::frame::current(), "submissions that ask for structures' sizes, waited for");
        }
    }
    asked
}

/// Where the shaders that find title memory by address find `address`: the
/// buffer of the copy holding its 64 KiB page, the byte offset of `address`
/// in that buffer, and whether the copy is one of our arenas (whose pages
/// the card alone holds whole: what shaders store there comes back nowhere).
/// `None` if its page has no place. For the host's own ray tracing
/// (`crate::dxr`): the console's structures read back to be walked on the
/// CPU, and vertex data only the card holds.
pub(crate) fn home(address: u64) -> Option<(ID3D12Resource, u64, bool)> {
    let guard = MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    let m = guard.as_ref()?;
    let page = address / PAGE;
    let n = m.copy_of(page)?;
    // SAFETY: an entry of the directory, under the mutex.
    let offset = u64::from(unsafe { m.entry(page).add(1).read() });
    match m.slot_shadows.get(n)? {
        Some(shadow) => {
            let at = shadow.offset(shadow.span().0 + offset) + address % PAGE;
            let arena = m.arenas.iter().any(|(k, _)| Arc::ptr_eq(k, shadow));
            Some((shadow.buffer.clone(), at, arena))
        }
        // A pool of arenas ([`one_arena`]): the entry's offset is in the
        // pool's buffer, chunk and all.
        None => Some((m.views.get(n)?.as_ref()?.0.clone(), offset + address % PAGE, true)),
    }
}

/// `VICTORY_MEMORY_OWNED_CHECK=1`, diagnostics: what the memory of ours at
/// `at` (a 4 KiB page of the directory or of an arena) is to this module,
/// for the check's warning of a write nobody told. Never waits for the
/// mutex: "busy" then.
pub(crate) fn describe_owned(at: usize) -> String {
    let Ok(guard) = MEMORY.try_lock() else {
        return "title memory by address busy".into();
    };
    let Some(m) = guard.as_ref() else {
        return "no title memory by address".into();
    };
    let page4 = at & !4095;
    let directory = m.directory.0 as usize;
    let directory_len = MEMORY_PAGES as usize * 8;
    if (directory..directory + directory_len).contains(&page4) {
        // 512 entries of 8 bytes: 32 MiB of title address space.
        let first = (page4 - directory) / 8;
        let filled = (first..first + 512)
            .filter(|&e| {
                // SAFETY: inside the directory (the page is whole in it); it
                // was found written, so it is in memory: read, never written.
                let number = unsafe { m.directory.0.add(e * 2).read_volatile() };
                number != 0
            })
            .count();
        return format!(
            "directory +{:#x}: entries of title {:#x}..{:#x}, {filled} of 512 filled",
            page4 - directory,
            first as u64 * PAGE,
            (first as u64 + 512) * PAGE
        );
    }
    for (i, &(_, arena)) in m.arenas.iter().enumerate() {
        if !(arena..arena + ARENA as usize).contains(&page4) {
            continue;
        }
        let place = page4 & !(PAGE as usize - 1);
        let piece = page4 - place;
        return match m.pages.iter().find(|(_, h)| h.at == place) {
            Some((page, h)) => format!(
                "arena {i} +{:#x} (piece +{piece:#x} of title page {:#x}): taken after asking {}, came in frame {}, looked at in \
                 frame {}, {} packed owners{}, frame now {}",
                page4 - arena,
                page * PAGE,
                h.taken,
                h.born,
                h.looked,
                h.owners,
                if h.theirs { " (held for them)" } else { "" },
                m.frame
            ),
            None => format!("arena {i} +{:#x}: a free place (no title page held there)", page4 - arena),
        };
    }
    "not title memory by address's".into()
}

/// [`fill`] of a page stores by address do not reach.
fn close(entry: *mut u32, n: usize, offset: u64) {
    fill(entry, n | MEMORY_READ_ONLY as usize, offset);
}

/// The offset first: a shader that sees the number sees it too.
fn fill(entry: *mut u32, n: usize, offset: u64) {
    // SAFETY: an entry of the directory, under the mutex.
    unsafe {
        entry.add(1).write_volatile(offset as u32);
        entry.write_volatile(n as u32 + 1);
    }
    crate::watch::owner_told(entry as usize, 8);
}

/// The bytes of a packed structure whose first two dwords these are: the
/// version (6) with the marks of a bottom level and of one that is packed,
/// and its size unpacked in 64-byte nodes.
fn packed_len(header: u64) -> Option<u64> {
    let (version, nodes) = (header as u32, header >> 32);
    let marks = version >> 16;
    // The header counts its nodes of 64 bytes without the last one: the
    // builder's own program of a structure's size stores one more.
    let len = (nodes + 1) * 64;
    (version & 0xFFFF == 6 && marks & 0x8100 == 0x8100 && nodes > 0 && len <= PACKED).then_some(len)
}

/// Puts what `title` holds into `ours` (what was last taken): the dwords that
/// differ. How many.
fn merge(title: &[u8; PIECE], ours: &mut [u8], never: bool) -> usize {
    if never {
        ours.copy_from_slice(title);
        return PIECE / 4;
    }
    if ours == title {
        return 0;
    }
    let mut changed = 0;
    for (t, o) in title.chunks_exact(4).zip(ours.chunks_exact_mut(4)) {
        if t != o {
            o.copy_from_slice(t);
            changed += 1;
        }
    }
    changed
}

// From eikkapine/victory-amd a5e58c74a1 (after MJ26gaming 54437e26).
/// The title asked the structure builder to unpack packed structures whose
/// unpacking reads these title ranges (their geometry: vertices, indices,
/// transforms, boxes; `victory_hle::rehydrate_prep`). With `apply` they are
/// made ready now, before the builder records its stages: those read them
/// by address through pointers in their inputs, which nothing else here
/// sees, and a page without a copy reads 0 at a stage that runs once (static
/// structures unpacked with zero or stale floats for the rest of the run).
/// Returns the pages without a copy before, and after, and the frame.
pub fn prepare_inputs(ranges: &[(u64, u64)], apply: bool) -> (u32, u32, u64) {
    let mut guard = MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    let Some(m) = guard.as_mut() else {
        return (0, 0, 0);
    };
    let missing = |m: &Memory, at: u64, len: u64| {
        (at / PAGE..=(at + len - 1) / PAGE)
            .filter(|&p| m.copy_of(p).is_none())
            .count() as u32
    };
    let (mut before, mut after) = (0, 0);
    for &(at, len) in ranges {
        if len == 0 || at < 1 << 32 {
            continue;
        }
        let len = len.min(PACKED);
        if at.checked_add(len).is_none() {
            continue;
        }
        before += missing(m, at, len);
        if apply {
            m.ready(at, len);
        }
        after += missing(m, at, len);
    }
    (before, after, m.frame)
}

/// Before a draw whose shader reads title memory by address: what its
/// root arguments name is made ready (`addresses`: its root views, of them
/// `written` those it writes; `constants`: its root constants, see the
/// module), every numbered copy
/// has its view in `heap`'s run and is brought up to date when `list` is
/// submitted. None if the host cannot hold it; the draw is then dropped.
pub(crate) fn ready(
    list: &HostList,
    heap: &HostHeap,
    addresses: &[u64],
    written: &[u64],
    constants: &[u32],
    use_: Use,
    threads: Option<[u32; 3]>,
) -> Option<Ready> {
    let _timed = timing::Timed::new(&timing::READY);
    // Declared before the guard: dropped after it ([`LetGo`]).
    let mut let_go = LetGo(Vec::new());
    let mut guard = lock_memory();
    if guard.is_none() {
        *guard = Memory::new();
    }
    let m = guard.as_mut()?;
    let frame = crate::frame::current();
    if m.frame != frame {
        m.frame = frame;
        m.dir_chunks.prune(frame);
        m.refused.clear();
        m.take_faults();
        m.take_rt_counts();
        m.look_again();
        m.report();
        if orphans_go() {
            m.orphans(&mut let_go.0);
        }
        m.numbers_line();
        #[cfg(feature = "diagnostics")]
        m.trace.look(frame);
    }
    #[cfg(feature = "diagnostics")]
    if use_ != Use::Reads {
        m.trace.dispatch(frame, list, addresses, written, constants, threads);
    }
    let builds = use_ != Use::Reads;
    if builds && sizes_wait() && asks_size(written, constants, threads) {
        list.first_use(SIZES);
    }
    if builds && crate::host::place::by_address_sources() && asks_size(written, constants, threads) {
        size_page(written[0]);
    }
    // From Whiplash-AMD 2026.11.30 (whiplash-amd-source.zip): the slots the
    // builder answers compacted sizes into (`VICTORY_SLOT_COPY_LATE`,
    // `VICTORY_BVH_COPY_WHOLE`), the big compaction copies readied whole, and
    // the geometry of the leaf unpacking stage (`VICTORY_BVH_GEOMETRY`).
    if builds
        && slot_copies_late()
        && asks_size(written, constants, threads)
        && let [_, _, 1, ..] = *constants
        && let Some(&slot) = written.first()
    {
        note_size_slot(slot);
    }
    if builds
        && copies_whole()
        && asks_size(written, constants, threads)
        && let [lo, hi, 1, ..] = *constants
        && let Some(&slot) = written.first()
    {
        if m.size_slots.len() > 1 << 16 {
            m.size_slots.clear();
        }
        m.size_slots.insert(u64::from(lo) | u64::from(hi) << 32, slot);
    }
    if builds
        && copies_whole()
        && threads == Some([32, 1, 1])
        && let [from, to] = *written
        && let Some(len) = m.size_of_copy(from)
        && list.first_use(usize::MAX - (7 << 33) - (to >> 2 & 0x7FFF_FFFF) as usize)
    {
        m.ready(from, len);
        m.ready(to, len);
        m.stats.copies_sized += 1;
    }
    // The builder's stage that unpacks a streamed structure's leaves (groups
    // of 1,024 threads, 2,048 leaves a group): it reads each triangle's
    // indices and corners from the title's own index and vertex buffers,
    // through 48-byte geometry records (as D3D12's triangles). No view names
    // those buffers, so in the builder's first frames, when it unpacks
    // hundreds of structures, most of their pages had no copy: the reads gave
    // 0, the corners came out at one point, and the unpacking is not done
    // again (Whiplash's house scene: 498 of 1,805 structures, the house's
    // walls and floors among them, with most leaves so; rays went through
    // them). The records are the title's CPU's: what they name is made ready
    // here ([`geometry_ready`]). (Its constants: three zeros, the count, the
    // three axes' scales, 1.)
    if builds
        && threads == Some([1024, 1, 1])
        && geometry_ready()
        && let [0, 0, 0, _, _, _, _, 1, ..] = *constants
    {
        for &table in addresses {
            if !(1 << 32..1 << 40).contains(&table)
                || table & 7 != 0
                || !list.first_use(usize::MAX - (3 << 26) - (table / PAGE) as usize)
            {
                continue;
            }
            for (ib, ib_len, vb, vb_len) in geometry_records(table) {
                if ib_len > 0 {
                    m.ready(ib, ib_len);
                }
                m.ready(vb, vb_len);
                m.stats.geometry += 1;
            }
        }
    }
    while builds && m.free.len() < SPARE && m.pages.len() + m.free.len() < MOST && m.another() {}
    m.stats.uses[usize::from(builds)] += 1;
    // Once per list and page named: the builder dispatches hundreds of times
    // a frame with the same arguments.
    const READ: usize = usize::MAX - 0x6d;
    let named = |kind: usize, at: u64| list.first_use(usize::MAX - (kind << 26) - (at / PAGE) as usize);
    // A title address in two constants (low dword, then bits 32 to 39), or
    // in one in 256-byte units (the builder's alone). A constant that only
    // looks like one names memory nothing reads; one that is not the title's
    // memory is refused.
    let held = |m: &Memory| m.pages.len() as u64;
    let before = held(m);
    for (i, &c) in constants.iter().enumerate() {
        if let Some(&high) = constants.get(i + 1)
            && (1..=0x1F).contains(&high)
            && c >= 0x1_0000
        {
            let at = u64::from(c) | u64::from(high) << 32;
            if named(1, at) {
                m.ready(at, 1);
            }
        }
        if builds && (0x0100_0000..0x2000_0000).contains(&c) {
            let at = u64::from(c) << 8;
            if named(1, at) {
                m.ready(at, 1);
            }
        }
    }
    let mut came = [held(m) - before, 0, 0, 0];
    for &at in addresses.iter().filter(|&&a| a >= 1 << 32) {
        // The title buffer it is in, looked for once.
        let mut in_buffer: Option<Option<(u64, u64)>> = None;
        let mut buffer = || *in_buffer.get_or_insert_with(|| crate::shadow::in_buffer(at, 1));
        // (Several structures to a page.)
        let mut packed = false;
        if builds
            && list.first_use(usize::MAX - (3 << 33) - (at >> 8) as usize)
            && buffer().is_none()
            && m.possible(at / PAGE)
        {
            // What it needs, as far as it is known now; the rest when the
            // list is submitted ([`Memory::land`]).
            if let Some((len, _)) = m.packed_at(at) {
                packed = true;
                for page in at / PAGE..=(at + len - 1) / PAGE {
                    let new = m.copy_of(page).is_none();
                    if m.map(page)
                        && new
                        && let Some(held) = m.pages.get_mut(&page)
                    {
                        held.theirs = true;
                    }
                }
                m.bring(at / PAGE, (at + len - 1) / PAGE + 1);
            }
            // The arenas `land` may take into at the submission, brought up
            // by it ([`cold_skip`]).
            let land_len = m.packed.get(&at).map_or(VIEW, |p| p.len);
            for page in at / PAGE..=(at + land_len.saturating_sub(1)) / PAGE {
                let chunk = m.pages.get(&page).and_then(|h| h.chunk);
                m.mark_chunk_dirty(chunk);
            }
            list.defer_host(move || {
                let _timed = timing::Timed::new(&timing::LAND);
                if let Some(m) = MEMORY.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                    m.land(at);
                }
            });
            m.bring_up(list, true);
        }
        if builds && written.contains(&at) && list.first_use(usize::MAX - (4 << 33) - (at >> 2 & 0x7FFF_FFFF) as usize) {
            if let Some((start, len)) = buffer()
                && len <= BACK
                && use_ == (Use::Builds { back: true })
                && list.first_use(usize::MAX - (5 << 33) - (start >> 2 & 0x7FFF_FFFF) as usize)
            {
                m.small(list, start, len);
            }
            m.opens(at);
            if !packed && buffer().is_none() {
                #[cfg(feature = "diagnostics")]
                {
                    let built = m.dump.built.entry(at).or_insert((frame, frame, 0));
                    (built.1, built.2) = (frame, built.2 + 1);
                }
                let before = held(m);
                m.ready(at, built());
                came[1] += held(m).saturating_sub(before);
            }
        }
        if packed || !named(2, at) {
            continue;
        }
        let before = held(m);
        match buffer() {
            Some(_) => {
                m.ready(at, 1);
                m.named_in_upload(at);
                came[3] += held(m).saturating_sub(before);
            }
            None => {
                m.ready(at, if builds { VIEW } else { PAGE });
                came[2] += held(m).saturating_sub(before);
            }
        }
    }
    for (sum, n) in m.stats.came.iter_mut().zip(came) {
        *sum += n;
    }
    let key = std::ptr::from_ref(heap) as usize;
    // Slots held for the heap's life keep what they show themselves, not the
    // list that binds now (`crate::descriptor::host::keep_by_list`).
    let _not_keeping = crate::descriptor::host::not_keeping();
    let (base, made, had) = match m.heaps.get(&key) {
        Some(&(base, made)) => (base, made, true),
        None => {
            // Held for the heap's life: not given back with a list's slots.
            let base = heap.dynamic(COPIES + 1)?;
            // Every slot of the run: a number shows no view of another kind.
            for n in 0..=COPIES {
                heap.null_raw_uav_at(base + n);
            }
            (base, 0, false)
        }
    };
    let views = m.views.len() as u32;
    for (n, view) in m.views.iter().enumerate().skip(made as usize) {
        if let Some((buffer, len)) = view {
            heap.raw_uav_at(base + 1 + n as u32, buffer, 0, *len);
        }
    }
    if !had || made < views {
        m.heaps.insert(key, (base, views));
    }
    // Slots whose number was given back or given to another copy since this
    // heap was last used ([`orphans_go`]; none without it). A new run
    // shows every view as it is now.
    let seen = if had { m.heap_seen.get(&key).copied().unwrap_or(0) } else { m.rewrites.len() };
    for &n in m.rewrites.get(seen..).unwrap_or_default() {
        let n = n as usize;
        if n >= made as usize {
            // (Written above, as it is now.)
            continue;
        }
        match &m.views[n] {
            Some((buffer, len)) => heap.raw_uav_at(base + 1 + n as u32, buffer, 0, *len),
            None => heap.null_raw_uav_at(base + 1 + n as u32),
        }
    }
    if seen != m.rewrites.len() || !had {
        m.heap_seen.insert(key, m.rewrites.len());
    }
    // Every copy by every list that has come to by-address memory, whoever
    // numbered it: an arena another list made while this one was being
    // recorded was brought up to date by that list's submission alone, which
    // may run after this one's (structures unpacked from zeros, and then
    // written over by the arena's first upload: in frames that stream much in
    // half of them, run light-8).
    let first_read = list.first_use(READ);
    // Again when a copy came (a view, or a pool's chunk), and with
    // `cold_skip` when one turned dirty (From ReTerryDavis/ReVIctory
    // 925ac0a32): a copy skipped before it did would not be brought up.
    // (A number given to another copy: the bring-ups are made again.)
    let copies = m.views.len() + m.chunks.len() + (m.reused as usize).wrapping_mul(COPIES as usize + 1);
    let bring_key = if m.reused > 0 {
        copies.wrapping_mul(1_000_003).wrapping_add(m.dirty_epoch as usize) & 0x7FFF_FFFF
    } else if cold_skip() {
        copies.wrapping_mul(1_000_003).wrapping_add(m.dirty_epoch as usize) & 0x7FFF_FFFF
    } else {
        copies
    };
    if list.first_use(usize::MAX - (6 << 33) - bring_key) {
        m.bring_up(list, false);
    }
    let faults = m.faults_gpu();
    if first_read {
        list.keep(&m.faults.0);
        if let Some((sink, _)) = &m.fault_sink {
            list.keep(sink);
        }
        #[cfg(feature = "diagnostics")]
        m.dump(list, addresses);
    }
    #[cfg(feature = "diagnostics")]
    if use_ == Use::Reads {
        m.dump.walked(addresses);
    }
    let directory = &m.directory.1;
    Some(Ready {
        directory: directory.gpu(directory.span().0),
        faults,
        base,
    })
}

/// `VICTORY_BVH_TRACE=1`: the sizes the builder is asked for (its program of
/// one thread that stores a structure's compacted size) and when title memory
/// has them, and the copies to a place of that size.
#[cfg(feature = "diagnostics")]
mod trace {
    use super::*;

    #[derive(Default)]
    pub(super) struct Trace {
        /// Frame, where the size goes, the structure, what title memory had.
        asked: Vec<(u64, u64, u64, u64)>,
        /// By structure, what its size was when last seen to change.
        sizes: HashMap<u64, (u64, u64)>,
        said: u32,
    }

    fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_TRACE").is_some_and(|v| v == "1"))
    }

    fn value(at: u64) -> u64 {
        let mut b = [0u8; 8];
        crate::host::copy_mapped(b.as_mut_ptr(), at as *const u8, 8, false);
        u64::from_le_bytes(b)
    }

    impl Trace {
        fn say(&mut self, text: String) {
            self.said += 1;
            if self.said < 6000 {
                tracing::info!("bvh trace: {text}");
            }
        }

        pub(super) fn look(&mut self, frame: u64) {
            if !on() {
                return;
            }
            let mut gone = Vec::new();
            for i in 0..self.asked.len() {
                let (then, at, structure, was) = self.asked[i];
                let now = value(at);
                if now != was {
                    self.sizes.insert(structure, (now, frame));
                    gone.push(i);
                    self.say(format!("frame {frame}: size of {structure:#x} at {at:#x} asked in {then}: {was:#x} -> {now:#x}"));
                } else if frame > then + 60 {
                    gone.push(i);
                    self.say(format!("frame {frame}: size of {structure:#x} at {at:#x} asked in {then}: still {was:#x}"));
                }
            }
            for i in gone.into_iter().rev() {
                self.asked.swap_remove(i);
            }
        }

        pub(super) fn dispatch(
            &mut self,
            frame: u64,
            list: &HostList,
            addresses: &[u64],
            written: &[u64],
            constants: &[u32],
            threads: Option<[u32; 3]>,
        ) {
            if !on() {
                return;
            }
            let _ = addresses;
            let list = std::ptr::from_ref(list) as usize & 0xFFFF_FFFF;
            if threads == Some([1, 1, 1])
                && let [lo, hi, mode, ..] = *constants
                && (1..=3).contains(&mode)
                && hi < 0x20
                && let Some(&at) = written.first()
                && crate::shadow::in_buffer(at, 1).is_some_and(|b| b.1 <= BACK)
            {
                let structure = u64::from(lo) | u64::from(hi) << 32;
                let was = value(at);
                self.say(format!("frame {frame} list {list:x}: asks mode {mode} of {structure:#x} to {at:#x}, there {was:#x}"));
                if mode == 1 {
                    self.asked.push((frame, at, structure, was));
                }
            } else if threads == Some([32, 1, 1])
                && let [from, to] = *written
                && [from, to].iter().all(|&a| a >= 1 << 32 && crate::shadow::in_buffer(a, 1).is_none())
            {
                let known = self.sizes.get(&from).copied();
                self.say(format!("frame {frame} list {list:x}: copies {from:#x} to {to:#x} constants {:x?}, its size was {known:x?}", &constants[..constants.len().min(4)]));
            }
        }
    }
}

/// `VICTORY_MEMORY_DUMP=<folder>`: when a file `go` appears there, the arenas
/// as the card holds them are copied out and written (`arena-<n>.bin`), with
/// `pages.txt` (title page, arena, offset) and the structures the walking
/// programs were given: to look at the structures offline.
#[cfg(feature = "diagnostics")]
mod dump {
    use super::*;

    #[derive(Default)]
    pub(super) struct Dump {
        walked: std::collections::BTreeSet<u64>,
        /// Views the builder was given to write outside buffers: the first
        /// and the last frame, how often.
        pub(super) built: std::collections::BTreeMap<u64, (u64, u64, u64)>,
        /// The frame it is written at, and the copies.
        due: Option<(u64, Vec<(ID3D12Resource, usize)>)>,
        done: bool,
    }

    impl Dump {
        pub(super) fn walked(&mut self, addresses: &[u64]) {
            if !self.done && self.walked.len() < 64 {
                self.walked.extend(addresses);
            }
        }
    }

    fn folder() -> Option<&'static std::path::PathBuf> {
        static FOLDER: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
        FOLDER.get_or_init(|| std::env::var_os("VICTORY_MEMORY_DUMP").map(Into::into)).as_ref()
    }

    fn turn(buffer: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    // SAFETY: the same pointer, not counted; the barrier is
                    // used while the buffer lives.
                    pResource: unsafe { std::mem::transmute_copy(buffer) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        }
    }

    impl Memory {
        /// At a list's first use: the copies are recorded into it.
        pub(super) fn dump(&mut self, list: &HostList, _: &[u64]) {
            let Some(folder) = folder() else { return };
            if let Some((due, _)) = &self.dump.due {
                if self.frame < *due {
                    return;
                }
                let copies = self.dump.due.take().map(|d| d.1).unwrap_or_default();
                let mut text = String::new();
                for a in &self.dump.walked {
                    text += &format!("walked {a:#x}\n");
                }
                for (a, (first, last, n)) in &self.dump.built {
                    text += &format!("built {a:#x} {first} {last} {n}\n");
                }
                for (a, p) in &self.packed {
                    text += &format!("packed {a:#x} {} {}\n", p.len, p.frame);
                }
                text += &format!("frame {}\n", self.frame);
                for (page, held) in &self.pages {
                    let Some(arena) = self.arenas.iter().position(|a| Arc::ptr_eq(&a.0, &held.shadow)) else {
                        continue;
                    };
                    let at = held.at - self.arenas[arena].1;
                    text += &format!("{:#x} {arena} {at:#x}\n", page * PAGE);
                }
                let _ = std::fs::write(folder.join("pages.txt"), text);
                for (n, (_, data)) in copies.iter().enumerate() {
                    // SAFETY: a mapping of an arena's bytes; the copies ran
                    // frames ago.
                    let bytes = unsafe { std::slice::from_raw_parts(*data as *const u8, ARENA as usize) };
                    let _ = std::fs::write(folder.join(format!("arena-{n}.bin")), bytes);
                }
                tracing::info!(arenas = copies.len(), "title memory by address: the arenas are written out");
                return;
            }
            if self.dump.done || !folder.join("go").exists() {
                return;
            }
            self.dump.done = true;
            let Some(host) = host() else { return };
            let mut copies = Vec::new();
            for (shadow, _) in &self.arenas {
                let (buffer, offset) = (&shadow.buffer, shadow.card_offset());
                let Some((to, data)) = host.shared_buffer(ARENA) else { break };
                // SAFETY: an open list; live buffers of those sizes. The list
                // has not used the arena yet.
                unsafe {
                    list.list.ResourceBarrier(&[turn(buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                    list.list.CopyBufferRegion(&to, 0, buffer, offset, ARENA);
                    list.list.ResourceBarrier(&[turn(buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
                }
                list.keep(&to);
                copies.push((to, data as usize));
            }
            self.dump.due = Some((self.frame + 12, copies));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A numbered copy another holder still has (the buffer table, a list
    /// not yet reset) keeps its number however long nothing named it; so do
    /// pools and arenas, and one named lately.
    #[test]
    fn a_numbered_copy_keeps_its_number_while_held_or_named() {
        for holders in [2, 3, 64] {
            assert!(!orphaned(KIND_BUFFER, holders, 0, u64::from(u32::MAX)), "{holders} holders");
            assert!(!orphaned(KIND_WINDOW, holders, 0, u64::from(u32::MAX)), "{holders} holders");
        }
        for kind in [KIND_POOL, KIND_ARENA, KIND_FREE] {
            assert!(!orphaned(kind, 1, 0, u64::from(u32::MAX)), "kind {kind}");
        }
        let named = 100;
        for now in named..named + ORPHAN_IDLE {
            assert!(!orphaned(KIND_BUFFER, 1, named, now), "named in frame {named}, frame {now}");
        }
        assert!(orphaned(KIND_BUFFER, 1, named, named + ORPHAN_IDLE));
        assert!(orphaned(KIND_WINDOW, 1, named, named + 10 * ORPHAN_IDLE));
        // Named in a frame after the one asked about: not idle.
        assert!(!orphaned(KIND_BUFFER, 1, named, named - 1));
    }

    /// A number given back shows nothing, and may be numbered again, only
    /// after the quiet frames and once every submission begun when it was
    /// given back has finished.
    #[test]
    fn a_number_given_back_waits_for_frames_and_submissions() {
        let (freed, started) = (500, 9_000);
        assert!(!reusable(freed, started, freed, started), "the same frame");
        assert!(!reusable(freed, started, freed + ORPHAN_QUIET - 1, started), "too soon");
        assert!(!reusable(freed, started, freed + ORPHAN_QUIET, started - 1), "a submission still running");
        assert!(reusable(freed, started, freed + ORPHAN_QUIET, started));
        assert!(reusable(freed, started, freed + 1_000, started + 50));
    }

    /// A D3D12-like triangle record gives its index and vertex buffers; one
    /// past the last (no vertex buffer) ends the records.
    #[test]
    fn a_geometry_record_names_its_buffers_and_an_empty_one_ends_them() {
        let title = |a: u64| (1 << 32..1 << 40).contains(&a);
        let mut r = [0u8; 48];
        let mut put = |at: usize, v: u32| r[at..at + 4].copy_from_slice(&v.to_le_bytes());
        put(8, 0x35); // the console's 16-bit indices
        put(16, 300); // indices
        put(20, 100); // vertices
        put(24, 0x1000); // index buffer, low
        put(28, 0x2); // high: 0x2_0000_1000
        put(32, 0x8000);
        put(36, 0x3); // vertex buffer 0x3_0000_8000
        put(40, 12); // stride
        assert_eq!(geometry_record(&r, title), Some((0x2_0000_1000, 600, 0x3_0000_8000, 1200)));
        assert_eq!(geometry_record(&[0u8; 48], title), None);
    }

    /// After a failure no arena is tried again in that frame, and is in the
    /// next; the failures of each kind are counted apart (from
    /// edsuuu/VI-BR-PORT ea3518362).
    #[test]
    fn a_failed_arena_waits_for_the_next_frame() {
        let failed = ArenaFailed::new();
        assert!(failed.may_try(0) && failed.may_try(7));
        failed.failed(7);
        assert!(!failed.may_try(7));
        assert!(failed.may_try(8));
        failed.failed(8);
        assert!(!failed.may_try(8) && failed.may_try(9));
        assert_eq!((failed.count(0), failed.count(0), failed.count(1)), (1, 2, 1));
    }

    /// A timed call is counted once with its time, and taking the numbers
    /// leaves them at zero for the next line.
    #[test]
    fn timings_are_taken_once() {
        use std::sync::atomic::AtomicU64;
        static WHAT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
        drop(timing::Timed::new(&WHAT));
        {
            let _timed = timing::Timed::new(&WHAT);
            std::hint::black_box(0);
        }
        let (calls, _nanos) = timing::take(&WHAT);
        assert_eq!(calls, 2);
        assert_eq!(timing::take(&WHAT), (0, 0));
    }

    #[test]
    fn a_piece_takes_what_changed() {
        let mut title = [7u8; PIECE];
        let mut ours = vec![0u8; PIECE];
        assert_eq!(merge(&title, &mut ours, true), PIECE / 4);
        assert_eq!(ours, title);
        assert_eq!(merge(&title, &mut ours, false), 0);
        // A dword of it.
        title[41] = 8;
        assert_eq!(merge(&title, &mut ours, false), 1);
        assert_eq!(ours, title);
    }

    /// The walk counter's line: totals per frame, the average depth, the
    /// deepest walk as it was taken (not per frame), and the limit named.
    #[test]
    fn the_walk_counter_line_gives_depths_per_frame() {
        let line = super::rt_count_text([2000, 96_000, 10, 4, 1200, 300], 1024, 2.0, 1024);
        assert!(line.starts_with("ray walks per frame (VICTORY_RT_COUNT): 1000 rays started, 48000 node tests"), "{line}");
        assert!(line.contains("depth 48.0 node tests a ray on average"), "{line}");
        assert!(line.contains("deepest walk 1024 turns"), "{line}");
        assert!(line.contains("5 walks of 128 turns or more"), "{line}");
        assert!(line.contains("2 walks stopped short at VICTORY_WALK_LIMIT=1024 (0.200% of rays)"), "{line}");
        assert!(line.contains("600 recognized walks left, 150 with a hit"), "{line}");
        let none = super::rt_count_text([0; 6], 0, 0.0, 0);
        assert!(none.contains("0 rays started") && none.contains("the loop limit"), "{none}");
    }

    #[test]
    fn fault_budget_and_switch_have_sane_defaults() {
        // From trustno1-coder/VIctory-NVIDIA 43ae63fdc (512 MiB here).
        assert_eq!(fault_pages(None), 8 << 10);
        assert_eq!(fault_pages(Some(" 2 ")), 32);
        assert_eq!(fault_pages(Some("0")), 8 << 10);
        assert_eq!(fault_pages(Some("nope")), 8 << 10);
        assert!(recycle_faults(None));
        assert!(recycle_faults(Some("1")));
        assert!(!recycle_faults(Some(" 0 ")));
    }

    #[test]
    fn the_oldest_idle_fault_pages_go_back_first() {
        let mut held = Faults::default();
        for page in 1..=4 {
            held.add(page);
        }
        let gone = held.retire(2, |page| page == 2);
        assert_eq!(gone, [1, 3]);
        assert_eq!(held.len(), 2);
        assert!(held.live.contains(&2) && held.live.contains(&4));
        // A page given back with its packed structure is not counted twice.
        held.forgot(4);
        held.add(5);
        let gone = held.retire(1, |page| page == 5);
        assert_eq!(gone, [2]);
        assert_eq!(held.len(), 1);
        assert!(held.live.contains(&5));
    }

    #[test]
    fn a_packed_structure_is_known_by_its_header() {
        let header = |version: u32, nodes: u32| u64::from(version) | u64::from(nodes) << 32;
        assert_eq!(packed_len(header(0x8102_0006, 0x9a1a)), Some(0x9a1b * 64));
        // Unpacked, a top level, another version, no size, too big.
        assert_eq!(packed_len(header(0x8002_0006, 0x9a1a)), None);
        assert_eq!(packed_len(header(0x0000_0006, 5)), None);
        assert_eq!(packed_len(header(0x8102_0007, 5)), None);
        assert_eq!(packed_len(header(0x8102_0006, 0)), None);
        assert_eq!(packed_len(header(0x8102_0006, 1 << 21)), None);
    }

    /// Chunks of a reserved pool with memory mapped at 0, 64 MiB and
    /// 1280 MiB take copies and a shader's stores through a root view at
    /// their offset, and give them back (From ReTerryDavis/ReVIctory
    /// 925ac0a32, `reserved_arena_pool_maps_chunks_and_copies_roundtrip`).
    #[test]
    fn a_pools_chunks_take_copies_and_stores_at_their_offsets() {
        use windows::core::Interface;
        let Some(host) = host() else { return };
        let Some(reserved) = host.reserved_uav_buffer(POOL_BYTES) else { return };
        let tile = 64u64 << 10;
        let (off0, off1, off20) = (0, ARENA, 20 * ARENA);
        let heaps: Vec<ID3D12Heap> = [off0, off1, off20]
            .iter()
            .map(|&off| host.map_buffer_tiles(&reserved, off, tile).expect("tiles"))
            .collect();
        let (src, src_ptr) = host.shared_buffer(256).expect("upload");
        let (dst, dst_ptr) = host.shared_buffer(256).expect("readback");
        const WRITE: &str = r#"
#define RS "UAV(u0)"
RWByteAddressBuffer card : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    card.Store(0u, 0xCAFEBABEu);
    card.Store(4u, 0x12345678u);
}
"#;
        let code = crate::host::compile(WRITE, windows::core::s!("main"), windows::core::s!("cs_5_1")).expect("compile");
        // And through a view of the whole pool in a heap, as shaders read
        // arenas: past 1 GiB of it.
        const WRITE_VIEW: &str = r#"
#define RS "DescriptorTable(UAV(u0))"
RWByteAddressBuffer pool : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    pool.Store(0x50000010u, 0xD00DFEEDu);
}
"#;
        let code_view = crate::host::compile(WRITE_VIEW, windows::core::s!("main"), windows::core::s!("cs_5_1")).expect("compile");
        // SAFETY: fresh mappings of 256 bytes.
        unsafe {
            std::ptr::write_bytes(src_ptr, 0xA5, 64);
            std::ptr::write_bytes(src_ptr.add(64), 0x5A, 64);
            std::ptr::write_bytes(dst_ptr, 0, 256);
        }
        let turn = |before, after| D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    // SAFETY: the same pointer, not counted; used while the
                    // buffer lives.
                    pResource: unsafe { std::mem::transmute_copy(&reserved) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        };
        // SAFETY: a live device and queue; the reserved buffer's tiles that
        // are used have memory.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).unwrap();
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                    ..Default::default()
                })
                .unwrap();
            let alloc: ID3D12CommandAllocator = host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            list.CopyBufferRegion(&reserved, off0, &src, 0, 64);
            list.CopyBufferRegion(&reserved, off1, &src, 64, 64);
            list.ResourceBarrier(&[turn(D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            list.SetComputeRootUnorderedAccessView(0, reserved.GetGPUVirtualAddress() + off1);
            list.Dispatch(1, 1, 1);
            list.SetComputeRootUnorderedAccessView(0, reserved.GetGPUVirtualAddress() + off20);
            list.Dispatch(1, 1, 1);
            let root_view: ID3D12RootSignature = host.device.CreateRootSignature(0, &code_view).unwrap();
            let pso_view: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root_view),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code_view.as_ptr().cast(), BytecodeLength: code_view.len() },
                    ..Default::default()
                })
                .unwrap();
            let views: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .unwrap();
            let view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        FirstElement: 0,
                        NumElements: (POOL_BYTES / 4) as u32,
                        StructureByteStride: 0,
                        CounterOffsetInBytes: 0,
                        Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    },
                },
            };
            host.device.CreateUnorderedAccessView(&reserved, None::<&ID3D12Resource>, Some(&view), views.GetCPUDescriptorHandleForHeapStart());
            list.SetDescriptorHeaps(&[Some(views.clone())]);
            list.SetComputeRootSignature(&root_view);
            list.SetPipelineState(&pso_view);
            list.SetComputeRootDescriptorTable(0, views.GetGPUDescriptorHandleForHeapStart());
            list.Dispatch(1, 1, 1);
            list.ResourceBarrier(&[turn(D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.CopyBufferRegion(&dst, 0, &reserved, off0, 64);
            list.CopyBufferRegion(&dst, 64, &reserved, off1, 64);
            list.CopyBufferRegion(&dst, 128, &reserved, off20, 64);
            list.Close().unwrap();
            let cmd: ID3D12CommandList = list.cast().unwrap();
            host.queue().ExecuteCommandLists(&[Some(cmd)]);
            let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            host.queue().Signal(&fence, 1).unwrap();
            if fence.GetCompletedValue() < 1 {
                fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
            }
            let out = std::slice::from_raw_parts(dst_ptr, 192);
            assert!(out[..64].iter().all(|&b| b == 0xA5), "chunk 0's copy");
            assert_eq!(u32::from_le_bytes(out[64..68].try_into().unwrap()), 0xCAFE_BABE, "chunk 1's store, word 0");
            assert_eq!(u32::from_le_bytes(out[68..72].try_into().unwrap()), 0x1234_5678, "chunk 1's store, word 1");
            assert!(out[72..128].iter().all(|&b| b == 0x5A), "chunk 1's copy past the stores");
            assert_eq!(u32::from_le_bytes(out[128..132].try_into().unwrap()), 0xCAFE_BABE, "chunk 20's store, word 0");
            assert_eq!(u32::from_le_bytes(out[132..136].try_into().unwrap()), 0x1234_5678, "chunk 20's store, word 1");
            assert_eq!(u32::from_le_bytes(out[144..148].try_into().unwrap()), 0xD00D_FEED, "chunk 20's store through the pool's view");
        }
        drop((heaps, reserved));
    }
}
