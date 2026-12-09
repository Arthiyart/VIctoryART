//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

#[cfg(windows)]
mod alias_pool;
#[cfg(windows)]
mod alive;
#[cfg(windows)]
mod arena;
#[cfg(windows)]
pub mod bvh_barrier;
#[cfg(windows)]
mod ambient;
#[cfg(windows)]
mod lightprobe;
#[cfg(windows)]
mod lockstat;
#[cfg(windows)]
mod texlate;
#[cfg(windows)]
mod texstore;
#[cfg(all(windows, feature = "diagnostics"))]
mod capture;
#[cfg(windows)]
mod compose;
pub mod console;
#[cfg(windows)]
mod commit;
#[cfg(windows)]
mod compilemem;
#[cfg(windows)]
mod memguard;
#[cfg(all(windows, feature = "diagnostics"))]
mod copystat;
#[cfg(all(windows, feature = "diagnostics"))]
mod faultbook;
// The copies' census (`VICTORY_COPY_CENSUS`).
#[cfg(windows)]
mod census;
// Where the card reads title buffers from (`VICTORY_CARD_READS`).
#[cfg(windows)]
mod card_reads;
#[cfg(windows)]
mod cores;
pub mod descriptor;
pub mod device;
#[cfg(windows)]
mod draw;
#[cfg(windows)]
pub mod dxr;
pub mod dxgi;
#[cfg(windows)]
pub mod external;
pub mod fence;
pub mod frame;
// From ProjectLeonida/mandy bd06eb904
#[cfg_attr(not(windows), allow(dead_code))]
mod smooth;
#[cfg(windows)]
pub mod framegen;
#[cfg(all(windows, feature = "diagnostics"))]
mod book;
#[cfg(windows)]
pub mod dxr_sizes;
#[cfg(windows)]
mod host;
#[cfg(windows)]
mod gpu_owned;
#[cfg(windows)]
mod indirect;
#[cfg(windows)]
mod inplace;
// Title memory known to be committed (`VICTORY_COMMITTED_CACHE`); the idea
// of xcl-dev/xcl 3e04ddb464.
#[cfg(windows)]
mod known_committed;
#[cfg(windows)]
mod port;
#[cfg(windows)]
mod port_cbv;
#[cfg(windows)]
pub mod port_descriptors;
#[cfg(windows)]
mod port_journal;
// GPU memory by the title's CPU access (VICTORY_RECOMP_READBACK). From
// ReTerryDavis/ReVIctory ee24708fee.
#[cfg(windows)]
pub mod recomp_mem;
// Root shader resource views at the title's size (`VICTORY_ROOT_EXACT`).
pub mod rootsize;
// Streamed chunks final from placement to release (`VICTORY_FINALS`). From
// Voidopcode/Vilocity c850f3510f.
#[cfg(windows)]
pub mod finals;
// Streamed buffers as write-once pieces of our own card buffers (`VICTORY_PIECES`). From
// TrustNo1/Darner 99d6074, c03b879, fe03066 (Lucid), after CNF-Larp (recklessfish).
#[cfg(windows)]
pub mod pieces;
#[cfg(windows)]
mod join;
#[cfg(windows)]
mod widehot;
#[cfg(windows)]
mod balance;
#[cfg(all(windows, test))]
mod card_bench;
#[cfg(all(windows, test))]
mod thin_bench;
mod sharded;
// From Androtim/MiniVI 5bfc066cdd (`VICTORY_SHADOW_SHARDED`, `VICTORY_PLACED_SEEN`).
mod read_mostly;
#[cfg(windows)]
mod land;
// The graphics heap's twin in the card's memory (`VICTORY_HEAP_TWIN`).
#[cfg(windows)]
mod heap_twin;

/// With `VICTORY_HEAP_TWIN=1`: whether a 32-bit reservation of allocation
/// type `kind` and `size` bytes is the title's graphics heap, which `xmem`
/// then makes private memory (false: reserved as always; always false
/// without the switch, or on a card the AMD guard keeps the twin from).
#[cfg(windows)]
pub fn heap_twin_wanted(kind: u32, size: usize) -> bool {
    heap_twin::wanted(kind, size)
}

/// The title's graphics heap is private memory the kernel watches at
/// `[at, at + len)` (`xmem`, [`heap_twin_wanted`]): its twin is made.
#[cfg(windows)]
pub fn title_heap_private(at: usize, len: usize) {
    heap_twin::heap_private(at, len);
}
pub mod list;
pub mod object;
pub mod pipeline;
#[cfg(windows)]
mod picked;
#[cfg(windows)]
mod pool;
#[cfg(all(windows, feature = "diagnostics"))]
mod popwatch;
#[cfg(windows)]
mod primitive;
pub mod query;
pub mod queue;
#[cfg(all(windows, feature = "diagnostics"))]
pub mod replay;
// Why refreshes send bytes that did not change (`VICTORY_RESEND_CENSUS`).
#[cfg(windows)]
mod resend;
#[cfg(windows)]
mod residency;
// From gamingwithhomie/larp 6308c71d9b and fxceless/blackbebec 7a3a9b4553 (`VICTORY_RESIDENCY_TIERS`).
#[cfg(windows)]
mod residency_tiers;
pub mod resource;
pub mod root;
#[cfg(windows)]
pub mod rtcalls;
mod safecopy;
#[cfg(windows)]
mod sampler;
// The in-process stack sampler (`VICTORY_SAMPLE`).
#[cfg(windows)]
pub mod sample;
#[cfg(windows)]
pub mod shader_cache;
#[cfg(windows)]
mod memory;
#[cfg(windows)]
mod shadow;
#[cfg(windows)]
mod prints;
#[cfg(windows)]
mod bar_mirror;
#[cfg(windows)]
mod tiles;
#[cfg(windows)]
mod title_waits;
pub mod signature;
mod switch;
// (In plain release builds too: `VICTORY_AB` of the card-side switches.)
#[cfg(windows)]
mod ab;
#[cfg(windows)]
mod tdr;
#[cfg(windows)]
mod texture;
pub mod timeline;
#[cfg(windows)]
pub mod titlewrite;
#[cfg(windows)]
mod trim;
#[cfg(windows)]
mod upload;
#[cfg(windows)]
mod upstat;
#[cfg(windows)]
mod watch;
// What the copies move, copy by copy (`VICTORY_VOLUME`).
#[cfg(windows)]
mod volume;
#[cfg(windows)]
mod texback;
// From edsuuu/VI-BR-PORT 8cb9a0d74.
mod water;
#[cfg(windows)]
mod wc;
#[cfg(windows)]
mod wset;
// What memory pressure costs, and our memory by category (`VICTORY_MEM_LINE`).
#[cfg(windows)]
mod memline;
// Threads' time on a processor beside wall time (`VICTORY_CPU_CLOCK`).
#[cfg(windows)]
mod cpuclock;
#[cfg(windows)]
pub use wc::{title_memory_is_write_combined, title_memory_write_combined};

#[cfg(windows)]
pub use host::on_failure;
// From eikkapine/victory-amd a5e58c74a1 (`VICTORY_REHYDRATE_PREP`).
#[cfg(windows)]
pub use memory::prepare_inputs;
#[cfg(windows)]
pub use host::RAM_CENSUS;
/// Lets go of the idle upload scratch chunks, giving their committed memory
/// back to Windows; returns the bytes freed. Called before retrying a commit
/// of title memory that failed.
// From trustno1 b03c8817d.
#[cfg(windows)]
pub use host::trim_spare_chunks;

/// The default of an on/off switch that follows the host's RAM: the value
/// set decides (`0` off, anything else on), else on with 20 GiB of RAM or
/// less. For the switches of other crates.
#[cfg(windows)]
pub fn on_small_host(name: &str) -> bool {
    residency::on_small_host(name)
}

/// Whether `switch` is on now, if it is one of those `VICTORY_AB` turns on and
/// off while the title runs (`ab`).
#[cfg(all(windows, feature = "diagnostics"))]
pub fn switched(switch: &str) -> Option<bool> {
    ab::pick(switch)
}

/// What the frame is at (`copystat::phase`), for the sampling profiler.
#[cfg(all(windows, feature = "diagnostics"))]
pub fn frame_phase() -> u32 {
    copystat::phase()
}

/// Frames the title has begun (its frame waits that ended), for logs.
pub fn frames_begun() -> u64 {
    frame::current()
}

/// Draws run on the host so far, for `victory_hle::world_entered` (the
/// skip-intro switch tells the 3D world from startup screens by them).
pub fn draws_run() -> u64 {
    draw::drawn()
}
#[cfg(windows)]
pub use inplace::{title_memory_freeing, title_memory_section, title_memory_section_gone, title_memory_view};
#[cfg(windows)]
pub use shadow::{title_memory_gpu_readonly, title_memory_gpu_writable, title_memory_protection};
#[cfg(windows)]
pub use arena::arena_reserved;

/// The title reserved `[at, at + len)` with these `XMemVirtualAlloc`
/// arguments (`xmem`, the title's own, before the console bits are taken
/// off): noted if it is its alias pool (`VICTORY_ALIAS_POOL`,
/// [`alias_pool`]). From Voidopcode/Vilocity 26eee6279c.
#[cfg(windows)]
pub fn title_memory_reserved(at: usize, len: usize, kind: u32, flags: u64, protect: u32) {
    alias_pool::reserved(at, len, kind, flags, protect);
}
#[cfg(windows)]
pub use watch::{
    kernel_writing, title_memory_allocated, title_memory_freed, title_memory_freed_after, title_memory_reading, title_memory_remapped,
    title_memory_remapping, title_memory_remapping_of, title_memory_splitting, title_memory_unmapping, title_memory_written,
    writing as kernel_will_write,
};
