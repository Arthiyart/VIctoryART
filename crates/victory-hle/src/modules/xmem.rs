//! `xmem.dll`: console memory, served from host memory. The GPU side works
//! from CPU addresses (unified memory), so memory types and bandwidth
//! classes change nothing here; what constrains addresses (alignment,
//! 2 MiB pages, address-bit limits) is honoured.
#![allow(non_snake_case)]
// Title code calls these through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc, dealloc};
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};

use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_COMMITMENT_LIMIT, HANDLE, INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT, MEM_EXTENDED_PARAMETER,
    MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE,
    MEM_RESERVE_PLACEHOLDER, MEM_RESET, MEMORY_BASIC_INFORMATION, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile3,
    MemExtendedParameterAddressRequirements, PAGE_NOACCESS, PAGE_READWRITE, SEC_COMMIT,
    SEC_RESERVE, UnmapViewOfFile2, VirtualAlloc, VirtualAlloc2, VirtualFree, VirtualQueryEx,
};
use windows_sys::Win32::System::ProcessStatus::{
    K32GetPerformanceInfo, K32GetProcessMemoryInfo, PERFORMANCE_INFORMATION,
    PROCESS_MEMORY_COUNTERS,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;
use windows_sys::core::BOOL;

use crate::{HleModule, hle_export};

const MIB: usize = 1 << 20;

/// Whether we run under Wine (its ntdll exports `wine_get_version`).
pub(crate) fn on_wine() -> bool {
    static WINE: LazyLock<bool> = LazyLock::new(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: plain lookups in ntdll, always loaded.
        unsafe {
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
        }
    });
    *WINE
}

/// Standard memory the title has handed to the system.
static TRANSFERRED: AtomicUsize = AtomicUsize::new(0);

// Console additions to the host's flags.
/// 2 MiB pages; the host reads this bit as large pages, which need a
/// privilege.
const PAGES_2M: u32 = 0x2000_0000;
/// With `PAGES_2M`: 64 KiB pages; the host reads it as AWE memory.
const PAGES_64K_BIT: u32 = 0x40_0000;
const PAGES_64K: u32 = PAGES_2M | PAGES_64K_BIT;
/// The host's protection constants and `PAGE_GUARD`. Above them the console
/// adds GPU access bits (0x800-0x40000). Write-combining and uncached are
/// dropped too: our GPU side reads this memory through the CPU.
const HOST_PROTECTION: u32 = 0x1ff;
/// The console's GPU page protection bits (`winnt.h`, GDK). Memory with a
/// read-only one and neither writable one cannot be stored to by shaders on
/// the console ([`note_gpu_protection`]). `PAGE_GRAPHICS_NOACCESS` comes
/// with `PAGE_NOACCESS` on empty placeholder reservations before the title
/// replaces their parts.
const PAGE_GRAPHICS_NOACCESS: u32 = 0x800;
const PAGE_GRAPHICS_READONLY: u32 = 0x1000;
const PAGE_GRAPHICS_READWRITE: u32 = 0x2000;
const PAGE_GRAPHICS_EXECUTE: u32 = 0x4000;
const PAGE_GRAPHICS_EXECUTE_READ: u32 = 0x8000;
const PAGE_GRAPHICS_EXECUTE_READWRITE: u32 = 0x1_0000;
const PAGE_GRAPHICS_RO_MASK: u32 = PAGE_GRAPHICS_READONLY | PAGE_GRAPHICS_EXECUTE | PAGE_GRAPHICS_EXECUTE_READ;
const PAGE_GRAPHICS_RW_MASK: u32 = PAGE_GRAPHICS_READWRITE | PAGE_GRAPHICS_EXECUTE_READWRITE;

/// `[at, at + size)` widened to the whole 4 KiB pages the host's protection
/// applies to.
fn page_aligned_range(at: usize, size: usize) -> Option<(usize, usize)> {
    const HOST_PAGE: usize = 4096;
    if at == 0 || size == 0 {
        return None;
    }
    let start = at & !(HOST_PAGE - 1);
    let end = at.checked_add(size)?.checked_next_multiple_of(HOST_PAGE)?;
    Some((start, end - start))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GpuProtection {
    ReadOnly,
    /// GPU-writable, or no GPU bits at all (a plain re-commit): whatever was
    /// noted read-only there is forgotten.
    Clear,
    /// Only `PAGE_GRAPHICS_NOACCESS` (a placeholder): nothing changes.
    Keep,
}

fn classify_gpu_protection(asked: u32) -> GpuProtection {
    if asked & PAGE_GRAPHICS_RO_MASK != 0 && asked & PAGE_GRAPHICS_RW_MASK == 0 {
        GpuProtection::ReadOnly
    } else if asked & PAGE_GRAPHICS_RW_MASK != 0 || asked & (PAGE_GRAPHICS_NOACCESS | PAGE_GRAPHICS_RO_MASK) == 0 {
        GpuProtection::Clear
    } else {
        GpuProtection::Keep
    }
}

/// Tells the GPU side which title memory shaders cannot write
/// (`victory_gpu::title_memory_gpu_readonly`): their declared writes over it
/// are left out (`VICTORY_GPU_RO_SKIP`).
fn note_gpu_protection(at: usize, size: usize, asked: u32) {
    let Some((at, size)) = page_aligned_range(at, size) else {
        return;
    };
    // From trustno1-coder/VIctory-NVIDIA c4a7a7be4e: the memory class.
    victory_gpu::title_memory_protection(at, size, asked);
    match classify_gpu_protection(asked) {
        GpuProtection::ReadOnly => victory_gpu::title_memory_gpu_readonly(at, size),
        GpuProtection::Clear => victory_gpu::title_memory_gpu_writable(at, size),
        GpuProtection::Keep => {}
    }
}
/// XMem flags of memory both processors reach: all of ours.
const GRAPHICS: u64 = 3;
/// XMem flag bit of 32-bit graphics memory.
const ADDRESS_32BIT: u64 = 4;
/// The host's write watching (not in windows-sys' memory module).
const MEM_WRITE_WATCH: u32 = 0x20_0000;

// From trustno1-coder/VIctory-NVIDIA 0ee9f6cfbf
/// Whether the title's reservations in its window are placed at an address
/// our own walk of the window found ([`reserve_first_fit`]), not by the
/// system's search (`VICTORY_XMEM_OWN_SEARCH=0`: the system's, as before).
/// On a second start with a saved pipeline library, its pipelines starting
/// early beside the title's 3.9 GB placeholder, the system's search for that
/// placeholder ran 27 s in the kernel (`nt!RtlFindClearBitsEx` under
/// `MiFindEmptyAddressRange`) holding the process's address-space lock; the
/// graphics kernel's memory manager (`dxgmms2`), waiting for that lock under
/// its own, held up every program's GPU allocations behind it, and the PC
/// needed its power button (a kernel dump, trustno1-coder/VIctory-NVIDIA#3765,
/// also #2737). A walk of the regions (`VirtualQueryEx`, a few hundred) holds
/// no lock that long, and an address given to the system is not searched for:
/// with it, the same saved library started twice on the reporter's PC.
fn own_search() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var_os("VICTORY_XMEM_OWN_SEARCH").is_some_and(|v| v == "0");
        tracing::info!(
            on,
            "the title's reservations in its window are placed by our own walk of it, not the system's search (VICTORY_XMEM_OWN_SEARCH=0: the system's)"
        );
        on
    })
}

/// The first address from `from` at which `size` bytes, `align`ed (64 KiB at
/// least, the allocation granularity), fit inside one free region of
/// `regions` (start, length, free; in address order) and end by `highest`
/// (the window's last address, inclusive). Regions are read only as far as
/// the first that holds it.
fn first_fit(
    regions: impl IntoIterator<Item = (usize, usize, bool)>,
    from: usize,
    highest: usize,
    size: usize,
    align: usize,
) -> Option<usize> {
    let align = align.max(64 << 10).next_power_of_two();
    let limit = highest.saturating_add(1);
    regions.into_iter().filter(|&(_, _, free)| free).find_map(|(start, len, _)| {
        let end = start.saturating_add(len).min(limit);
        let at = start.max(from).checked_add(align - 1)? & !(align - 1);
        (at < end && end - at >= size).then_some(at)
    })
}

/// This process's regions of addresses from `from` up to `highest`: start,
/// length and whether free, in address order, each asked for as it is read.
fn regions(from: usize, highest: usize) -> impl Iterator<Item = (usize, usize, bool)> {
    const MEM_FREE: u32 = 0x1_0000;
    let mut at = from;
    std::iter::from_fn(move || {
        if at > highest {
            return None;
        }
        // SAFETY: plain data, filled by the call.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: `info` is an out-parameter of the right size.
        let n = unsafe {
            VirtualQueryEx(GetCurrentProcess(), at as *const c_void, &mut info, size_of::<MEMORY_BASIC_INFORMATION>())
        };
        let start = info.BaseAddress as usize;
        let next = start.saturating_add(info.RegionSize);
        if n == 0 || info.RegionSize == 0 || next <= at {
            return None;
        }
        at = next;
        Some((start, info.RegionSize, info.State == MEM_FREE))
    })
}

/// Reserves (or reserves and commits, as `kind` says) `size` bytes in
/// [`lowest`, `highest`] at the first place [`first_fit`] finds there, the
/// address given to the system so that it searches nothing. Tried a few
/// times, further on each time, as another thread may take the place between
/// the walk and the call; `None` when nothing fits or every try was refused
/// (the system's own search is asked then).
fn reserve_first_fit(
    lowest: usize,
    highest: usize,
    size: usize,
    align: usize,
    kind: u32,
    protect: u32,
) -> Option<*mut c_void> {
    let step = align.max(64 << 10).next_power_of_two();
    // Not from 0 (the 32-bit window's start): a null address is the system's
    // to choose, anywhere.
    let mut from = lowest.max(step);
    for _ in 0..4 {
        let at = first_fit(regions(from, highest), from, highest, size, align)?;
        // SAFETY: a free range of our own addresses, as the walk just found
        // it; the system refuses it if it has been taken since.
        let got = unsafe { VirtualAlloc2(GetCurrentProcess(), at as *const c_void, size, kind, protect, std::ptr::null_mut(), 0) };
        if !got.is_null() {
            return Some(got);
        }
        from = at.saturating_add(step);
    }
    None
}

/// The addresses XMem `flags` allow, first and last: the low 4 GiB for
/// 32-bit memory; else from 4 GiB (kept for 32-bit requests, which the
/// title's big pools would otherwise crowd out) up to 46 down to 40 bits
/// from the field at bit 12, or 40 bits without one: the console keeps
/// title memory there, and its ray-tracing structures must be (
/// the title's BVH builder refuses one above; the title asks for its GPU heap
/// with no field). Decision 0001.
fn address_range(flags: u64) -> (usize, usize) {
    let bits = match (flags & ADDRESS_32BIT, flags >> 12 & 7) {
        (0, 0) => 40,
        (0, field) => 47 - field,
        _ => return (0, u32::MAX as usize),
    };
    (1 << 32, (1 << bits) - 1)
}

/// `VICTORY_HEAP_TWIN=1` (`victory_gpu::heap_twin_wanted`): the title's
/// 32-bit graphics heap (one reservation of kind 0x42000 below 4 GiB, later
/// split into five parts, each given physical pages) is plain private memory
/// below 4 GiB that the kernel watches for writes, committed at once. The
/// title's splits, joins and page mappings in it are answered without doing
/// anything, and the physical pages it gives for it stay unused (never
/// mapped: their sections commit nothing for them; `victory-gpu`'s
/// `heap_twin` names the risks). Without the switch nothing here runs and
/// the heap is reserved as always. From codefloe.com/TrustNo1/Darner ea36ba9
/// (`DARNER_HEAP_TWIN`).
///
/// The heap's range, `[start, end)` (end 0: none).
static PRIVATE_HEAP: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];

/// Whether `[at, at + len)` lies in the private heap ([`PRIVATE_HEAP`]).
fn in_private_heap(at: usize, len: usize) -> bool {
    let end = PRIVATE_HEAP[1].load(Ordering::Relaxed);
    end != 0 && at >= PRIVATE_HEAP[0].load(Ordering::Relaxed) && at.saturating_add(len) <= end
}

/// [`PRIVATE_HEAP`]: the heap, `size` bytes below 4 GiB (`None`: refused,
/// the heap is reserved as always).
fn private_heap(size: usize) -> Option<usize> {
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: 0x1_0000 as *mut c_void,
        HighestEndingAddress: u32::MAX as usize as *mut c_void,
        Alignment: 0,
    };
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    // SAFETY: a new allocation; the parameter points at `requirements`,
    // which outlives the call.
    let at = unsafe {
        VirtualAlloc2(GetCurrentProcess(), std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE, &mut parameter, 1)
    } as usize;
    if at == 0 {
        tracing::warn!(size, error = %std::io::Error::last_os_error(), "the title's graphics heap as private memory refused: reserved as always (VICTORY_HEAP_TWIN)");
        return None;
    }
    PRIVATE_HEAP[0].store(at, Ordering::Relaxed);
    PRIVATE_HEAP[1].store(at + size, Ordering::Relaxed);
    victory_gpu::title_memory_allocated(at, size);
    victory_gpu::RAM_CENSUS[1].fetch_add(size as u64, Ordering::Relaxed);
    victory_gpu::title_heap_private(at, size);
    tracing::info!(
        at = format_args!("{at:#x}"),
        mb = size >> 20,
        "the title's graphics heap is private memory the kernel watches for writes, committed (RAM as touched, as its section pages were) (VICTORY_HEAP_TWIN)"
    );
    Some(at)
}

pub extern "system" fn XMemVirtualAlloc(
    base: *mut c_void,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
) -> *mut c_void {
    // The title's graphics heap as private memory ([`private_heap`]; only
    // with `VICTORY_HEAP_TWIN=1`).
    if base.is_null()
        && flags & ADDRESS_32BIT != 0
        && PRIVATE_HEAP[1].load(Ordering::Relaxed) == 0
        && victory_gpu::heap_twin_wanted(kind, size)
        && let Some(at) = private_heap(size)
    {
        if let Some((page_at, page_size)) = page_aligned_range(at, size) {
            victory_gpu::title_memory_gpu_writable(page_at, page_size);
        }
        note_gpu_protection(at, size, protect);
        note_protection(protect, kind, flags, at, size);
        return at as *mut c_void;
    }
    // One of its parts made: already there (its protection is noted, as for
    // a part of a placeholder below).
    if !base.is_null() && kind & MEM_REPLACE_PLACEHOLDER != 0 && in_private_heap(base as usize, size) {
        note_gpu_protection(base as usize, size, protect);
        if protect & 0x400 != 0 && wc_placeholder() {
            victory_gpu::title_memory_write_combined(base as usize, size);
        }
        return base;
    }
    // (The title's own kind, for the alias pool below.)
    let asked_kind = kind;
    let (lowest, highest) = address_range(flags);
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: lowest as *mut c_void,
        HighestEndingAddress: highest as *mut c_void,
        Alignment: if kind & (PAGES_2M | PAGES_64K_BIT) == PAGES_2M {
            2 * MIB
        } else {
            0
        },
    };
    let asked = protect;
    let mut protect = match protect & HOST_PROTECTION {
        0 => PAGE_NOACCESS,
        p => p,
    };
    // A reservation of 64 KiB pages takes physical pages later
    // (`XMemMapPhysicalPages`); on the host only a placeholder can.
    // shortcut: committing part of such a reservation later would fail
    // (the title's 23 calls never do); replace that part of the
    // placeholder then.
    let placeholder = kind & PAGES_64K == PAGES_64K && kind & MEM_COMMIT == 0;
    if placeholder {
        if kind & MEM_REPLACE_PLACEHOLDER != 0 {
            // Part of a placeholder the title split: it stays one. Its GPU
            // protection is still noted: the world's 174 MB buffer lies over
            // parts the GPU only reads and parts it writes.
            if !base.is_null() {
                note_gpu_protection(base as usize, size, asked);
            }
            // Its write-combined parts are said too (the 32-bit graphics
            // heap's 0x8404 and 0x2404 parts), as for a whole allocation
            // below (`VICTORY_WC_PLACEHOLDER=0`: not said, as before). From
            // ProjectLeonida/mandy f85d1790a7.
            if !base.is_null() && asked & 0x400 != 0 && wc_placeholder() {
                victory_gpu::title_memory_write_combined(base as usize, size);
            }
            return base;
        }
        protect = PAGE_NOACCESS;
    }
    let mut kind = kind & !(PAGES_2M | PAGES_64K_BIT);
    if placeholder {
        kind |= MEM_RESERVE | MEM_RESERVE_PLACEHOLDER;
    }
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    // Address requirements apply to reservations at an address of our choice.
    let constrained = base.is_null();
    // A reservation at an address of the title's own is watched too, with
    // `VICTORY_WATCH_LARGE_XMEM=1` (placeholder operations and requests that
    // already ask for watching are left as asked). From edsuuu 39e18efaf.
    let watch_placement = watch_large()
        && !constrained
        && kind & MEM_RESERVE != 0
        && kind & (MEM_RESERVE_PLACEHOLDER | MEM_REPLACE_PLACEHOLDER | MEM_WRITE_WATCH) == 0;
    if constrained {
        kind |= MEM_RESERVE;
    }
    // The GPU side copies only the pages the title wrote since its last
    // copy (`victory_gpu`, decision 0007); placeholders cannot be
    // watched (their physical-page views are copied whole).
    if watch_placement || constrained && kind & MEM_RESERVE_PLACEHOLDER == 0 {
        kind |= MEM_WRITE_WATCH;
    }
    const MEM_TOP_DOWN: u32 = 0x10_0000;
    let align = requirements.Alignment;
    let mut allocate = |kind: u32| {
        // In the window, at the place our own walk of it found (see
        // [`own_search`]); from its top, as the system finds it.
        if constrained
            && kind & MEM_TOP_DOWN == 0
            && own_search()
            && let Some(at) = reserve_first_fit(lowest, highest, size, align, kind, protect)
        {
            return at;
        }
        // SAFETY: the title's own arguments, cleaned of console bits; the
        // parameter points at `requirements`, which outlives the call.
        unsafe {
            VirtualAlloc2(
                GetCurrentProcess(),
                base,
                size,
                kind,
                protect,
                if constrained {
                    &mut parameter
                } else {
                    std::ptr::null_mut()
                },
                constrained.into(),
            )
        }
    };
    let mut at = allocate(kind);
    if at.is_null() && watch_placement {
        // The title's placement stays usable if the host refuses to watch it.
        kind &= !MEM_WRITE_WATCH;
        at = allocate(kind);
        if !at.is_null() {
            tracing::warn!(size, at = format_args!("{at:p}"), "XMemVirtualAlloc placement taken unwatched");
        }
    }
    if at.is_null() {
        let error = std::io::Error::last_os_error();
        if kind & MEM_COMMIT != 0 {
            commit_refused(size, "virtual memory", error);
        } else {
            tracing::warn!(
                size,
                kind = format_args!("{kind:#x}"),
                flags = format_args!("{flags:#x}"),
                %error,
                "XMemVirtualAlloc refused"
            );
        }
    }
    if base.is_null() {
        tracing::debug!(
            size,
            kind = format_args!("{kind:#x}"),
            flags = format_args!("{flags:#x}"),
            at = format_args!("{at:p}"),
            "XMemVirtualAlloc"
        );
    }
    if !at.is_null() && !placeholder {
        victory_gpu::title_memory_allocated(at as usize, size);
    }
    // (Its own memory, if the title is told that: `VICTORY_TITLE_MEMORY=title`.)
    if !at.is_null() {
        told::reserved(at as usize, size, kind);
    }
    // The title's big GPU arena, uploaded on write if asked
    // (`VICTORY_ARENA_UPLOAD=1`, `victory_gpu::arena`). From
    // SandBar-developer/VIctory-SandBar ba56603ec8.
    if !at.is_null() && placeholder && kind & MEM_RESERVE_PLACEHOLDER != 0 {
        victory_gpu::arena_reserved(at as usize, size, asked);
    }
    // The title's alias pool of one-pass resources (`VICTORY_ALIAS_POOL`).
    // From Voidopcode/Vilocity 26eee6279c.
    if !at.is_null() && base.is_null() {
        victory_gpu::title_memory_reserved(at as usize, size, asked_kind, flags, asked);
    }
    if !at.is_null() && kind & MEM_COMMIT != 0 {
        victory_gpu::RAM_CENSUS[1].fetch_add(size as u64, Ordering::Relaxed);
    }
    // (Grand Theft Auto VI asks for its 32-bit heap with kind 0x42000,
    // without the 64 KiB page bits: not `placeholder` above, though the host
    // makes a placeholder of it all the same.)
    if !at.is_null() && constrained && kind & MEM_COMMIT == 0 && flags & ADDRESS_32BIT != 0 {
        LOW_RESERVATIONS.lock().unwrap_or_else(|e| e.into_inner()).push((at as usize, size));
    }
    if !at.is_null() {
        // A fresh reservation: nothing noted earlier at its addresses holds.
        if kind & MEM_RESERVE != 0
            && let Some((page_at, page_size)) = page_aligned_range(at as usize, size)
        {
            victory_gpu::title_memory_gpu_writable(page_at, page_size);
        }
        note_gpu_protection(at as usize, size, asked);
    }
    note_protection(asked, kind, flags, at as usize, size);
    // Write-combined: memory the title's CPU writes and is not meant to read
    // (`VICTORY_WC_NO_BACK`).
    if !at.is_null() && asked & 0x400 != 0 {
        victory_gpu::title_memory_write_combined(at as usize, size);
    }
    at
}

/// What the title asks its memory to be (the console's protection, with the
/// bits that say how each processor reaches it: 0x200 uncached, 0x400
/// write-combined, 0x800 and on the GPU's): said for the 1st, 2nd, 4th.. time of
/// each, with how much so far. (For placing it: memory the CPU reaches
/// uncached or write-combined is memory it does not read.)
fn note_protection(protect: u32, kind: u32, flags: u64, at: usize, size: usize) {
    type Seen = std::collections::HashMap<(u32, u32, u64), (u64, usize)>;
    static SEEN: std::sync::Mutex<Option<Seen>> = std::sync::Mutex::new(None);
    let (n, bytes) = {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let e = seen.get_or_insert_with(Default::default).entry((protect, kind, flags)).or_default();
        *e = (e.0 + 1, e.1 + size);
        *e
    };
    if n.is_power_of_two() {
        tracing::info!(
            "title memory asked for as protection {protect:#x}, kind {kind:#x}, flags {flags:#x}: {n} times, {} MB, last {at:#x}+{size:#x}",
            bytes >> 20
        );
    }
}

/// `MEMORY_BASIC_INFORMATION` (the console's first 0x30 bytes are the
/// same), then the XMem flags and tag.
#[repr(C)]
pub struct BasicInformation {
    host: MEMORY_BASIC_INFORMATION,
    flags: u64,
    tag_code: u32,
    tag: [u8; 4],
}

// shortcut: every committed page reports graphics memory and no tag, since
// all of it is GPU-reachable here (the title's BVH builder, the
// only caller, wants graphics memory); remember the flags of
// `XMemVirtualAlloc` regions if a title tells CPU-only memory apart.
pub extern "system" fn XMemVirtualQuery(
    process: HANDLE,
    address: *const c_void,
    out: *mut BasicInformation,
) -> BOOL {
    let size = size_of::<MEMORY_BASIC_INFORMATION>();
    // SAFETY: the title passes room for the whole structure; the host
    // fails on a null one.
    unsafe {
        if VirtualQueryEx(process, address, out.cast(), size) == 0 {
            return 0;
        }
        let info = &mut *out;
        info.flags = if info.host.State == MEM_COMMIT {
            GRAPHICS
        } else {
            0
        };
        info.tag_code = 0;
        info.tag = [0; 4];
    }
    1
}

// `XMemAlloc` attributes: alignment as log2 (5 bits at 24, 4 bytes and up
// from 2), then the memory type, then bit 33: a 32-bit address.
const ALIGNMENT_SHIFT: u64 = 24;
const ALLOC_32BIT: u64 = 1 << 33;
/// Our block header: the block's size and alignment, just below the
/// pointer handed out.
const HEADER: usize = 2 * size_of::<usize>();

/// [`XMemAllocDefault`]: the size from which a block is pages of its own,
/// the largest alignment such pages serve (the system's granule), the mark
/// of such a block in its header's size, and how many were made.
const WATCHED_FROM: usize = 1 << 20;
const WATCHED_ALIGN: usize = 64 << 10;
const WATCHED_BIT: usize = 1 << (usize::BITS - 1);
static WATCHED_MADE: AtomicU64 = AtomicU64::new(0);

fn watched_alloc() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var_os("VICTORY_WATCHED_ALLOC").is_none_or(|v| v != "0"));
    *ON
}

/// `VICTORY_WATCH_LARGE_XMEM=1` (off by default): the write-watched blocks of
/// [`XMemAllocDefault`] come from a reservation inside `address_range(0)`
/// (below 2^40, above the low 4 GiB), at any alignment, noted to the GPU side
/// as title memory; and the title's reservations at an address of its own
/// are write-watched too. From edsuuu 39e18efaf (after
/// trustno1-coder/VIctory-NVIDIA #1038, on by default there).
/// Whether the write-combined parts of a split placeholder are said to the
/// GPU side (`VICTORY_WC_PLACEHOLDER`, on unless `0`). Only what reads the
/// registry sees it: the frame line's counts and, opted in,
/// `VICTORY_WC_NO_BACK`, which then leaves those parts' shader writes on the
/// card too.
fn wc_placeholder() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var_os("VICTORY_WC_PLACEHOLDER").is_none_or(|v| v != "0"));
    *ON
}

fn watch_large() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var_os("VICTORY_WATCH_LARGE_XMEM").is_some_and(|v| v == "1"));
    *ON
}

/// A committed, write-watched reservation for `layout` inside
/// `address_range(0)`. From edsuuu 39e18efaf.
fn watched_reservation(layout: Layout) -> *mut c_void {
    let (lowest, highest) = address_range(0);
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: lowest as *mut c_void,
        HighestEndingAddress: highest as *mut c_void,
        Alignment: if layout.align() > WATCHED_ALIGN { layout.align() } else { 0 },
    };
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    // SAFETY: the host chooses an address within `requirements`, which
    // outlives the call via `parameter`.
    unsafe {
        VirtualAlloc2(
            GetCurrentProcess(),
            std::ptr::null_mut(),
            layout.size().next_multiple_of(WATCHED_ALIGN),
            MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
            PAGE_READWRITE,
            &mut parameter,
            1,
        )
    }
}

fn layout(size: usize, attributes: u64) -> Option<Layout> {
    // An alignment of at least 16 leaves room for the header.
    let align = 1usize << (attributes >> ALIGNMENT_SHIFT & 0x1f).max(4);
    Layout::from_size_align(size.checked_add(align)?, align).ok()
}

type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
type FreeRoutine = extern "system" fn(*mut c_void, u64);

/// The allocation and free routines the title's exe exports as
/// `__XMemAllocationHooks__` (the title does): `XMemAlloc` and
/// `XMemFree` call them, for the title's own calls and its middleware's;
/// the `…Default` exports do not.
fn hooks() -> [usize; 2] {
    static AT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let at = match AT.get() {
        Some(&at) => at,
        // Looked up once the title is mapped, which is before it runs.
        None => match crate::runtime::main_image() {
            Some(base) => *AT.get_or_init(|| {
                use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
                // SAFETY: a mapped image and a NUL-terminated name.
                let at = unsafe {
                    GetProcAddress(base as _, c"__XMemAllocationHooks__".as_ptr().cast())
                }
                .map_or(0, |f| f as usize);
                tracing::info!(found = at != 0, "xmem allocation hooks");
                at
            }),
            None => 0,
        },
    };
    if at == 0 {
        return [0; 2];
    }
    // SAFETY: the export is two routine pointers.
    unsafe { (at as *const [usize; 2]).read() }
}

/// The title's general allocator, for middleware too: its hook if it has
/// one, else [`XMemAllocDefault`].
pub extern "system" fn XMemAlloc(size: usize, attributes: u64) -> *mut c_void {
    match hooks()[0] {
        0 => XMemAllocDefault(size, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let alloc: AllocRoutine = unsafe { std::mem::transmute(hook) };
            alloc(size, attributes)
        }
    }
}

/// See [`XMemAlloc`].
pub extern "system" fn XMemFree(address: *mut c_void, attributes: u64) {
    match hooks()[1] {
        0 => XMemFreeDefault(address, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let free: FreeRoutine = unsafe { std::mem::transmute(hook) };
            free(address, attributes)
        }
    }
}

/// The system allocator behind [`XMemAlloc`].
pub extern "system" fn XMemAllocDefault(size: usize, attributes: u64) -> *mut c_void {
    alloc_default(size, attributes, watch_large())
}

/// [`XMemAllocDefault`]; `large`: [`watch_large`]'s way for its watched
/// blocks.
fn alloc_default(size: usize, attributes: u64, large: bool) -> *mut c_void {
    if attributes & ALLOC_32BIT != 0 {
        return XMemVirtualAlloc(
            std::ptr::null_mut(),
            size,
            MEM_RESERVE | MEM_COMMIT,
            GRAPHICS | ADDRESS_32BIT,
            PAGE_READWRITE,
        );
    }
    let Some(layout) = layout(size, attributes) else {
        return std::ptr::null_mut();
    };
    // shortcut: the host heap's addresses lie above 2^40, unlike the
    // console's; nothing seen builds ray-tracing structures in this memory
    // (the title uses its GPU heap). Sub-allocate from a
    // reservation below 2^40 if one does.
    // From a megabyte up: pages of its own that the system watches for
    // writes, as the title's own reservations are (`XMemVirtualAlloc`). The
    // GPU side copies only the pages written since its last copy of a buffer
    // in watched memory; a buffer in the host heap's memory it copied whole
    // at every refresh (run diag11: a committed buffer of 21 MB twice a
    // frame, 42 MB and 4.5 ms of the submitting thread).
    // `VICTORY_WATCHED_ALLOC=0`: from the host heap, as before.
    if size >= WATCHED_FROM && (large || layout.align() <= WATCHED_ALIGN && watched_alloc()) {
        let block = if large {
            // From edsuuu 39e18efaf (`VICTORY_WATCH_LARGE_XMEM=1`).
            let block = watched_reservation(layout);
            if !block.is_null() {
                victory_gpu::title_memory_allocated(block as usize, layout.size());
            }
            block
        } else {
            // SAFETY: a plain allocation of committed, zeroed pages.
            unsafe {
                VirtualAlloc(std::ptr::null(), layout.size(), MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
            }
        }
        .cast::<u8>();
        if !block.is_null() {
            told::HEAP_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
            let n = WATCHED_MADE.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                tracing::info!(mb = size >> 20, so_far = n, "XMemAllocDefault: write-watched pages of their own (VICTORY_WATCHED_ALLOC)");
            }
            // SAFETY: as below; the size's top bit says where it came from.
            unsafe {
                let user = block.add(layout.align());
                user.sub(HEADER).cast::<[usize; 2]>().write([layout.size() | WATCHED_BIT, layout.align()]);
                return user.cast();
            }
        }
    }
    // SAFETY: the layout has a non-zero size.
    let block = unsafe { alloc(layout) };
    if block.is_null() {
        tracing::warn!(size, "XMemAllocDefault: the host heap is out of memory");
        return block.cast();
    }
    told::HEAP_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
    // SAFETY: the block holds the alignment (at least the header) and then
    // `size` bytes.
    unsafe {
        let user = block.add(layout.align());
        user.sub(HEADER)
            .cast::<[usize; 2]>()
            .write([layout.size(), layout.align()]);
        user.cast()
    }
}

/// Frees what [`XMemAllocDefault`] returned, given the same attributes.
pub extern "system" fn XMemFreeDefault(address: *mut c_void, attributes: u64) {
    if address.is_null() {
        return;
    }
    // SAFETY: the address came from `XMemAlloc` with these attributes: a
    // whole reservation, or a header-prefixed block.
    unsafe {
        if attributes & ALLOC_32BIT != 0 {
            // A whole reservation of the title's (`XMemVirtualAlloc`): what
            // the GPU side noted of it goes first, as for the title's own
            // `VirtualFree` (`title_virtual_free`). From
            // ZigZagBoi1/ScarlettPort 745d6f36 (`engine/`, GPL-3.0-or-later).
            victory_gpu::title_memory_freed(address as usize, 0);
            told::release(address as usize, || VirtualFree(address, 0, MEM_RELEASE) != 0);
            victory_gpu::title_memory_freed_after(address as usize, 0);
            return;
        }
        let user = address.cast::<u8>();
        let [size, align] = user.sub(HEADER).cast::<[usize; 2]>().read();
        told::HEAP_BYTES.fetch_sub(size & !WATCHED_BIT, Ordering::Relaxed);
        if size & WATCHED_BIT != 0 {
            if watch_large() {
                victory_gpu::title_memory_freed(user.sub(align) as usize, size & !WATCHED_BIT);
            }
            VirtualFree(user.sub(align).cast(), 0, MEM_RELEASE);
            if watch_large() {
                victory_gpu::title_memory_freed_after(user.sub(align) as usize, size & !WATCHED_BIT);
            }
            return;
        }
        dealloc(
            user.sub(align),
            Layout::from_size_align_unchecked(size, align),
        );
    }
}

/// A retail console has no tools memory.
pub extern "system" fn XMemIsToolsMemAvailable() -> BOOL {
    0
}

// Physical pages: on the console, 64 KiB frames a title maps into its own
// reservations, at more than one address if it likes. Here each allocation
// is a pagefile-backed section, its pages are 64 KiB slices of it, and a
// mapping is a view of consecutive slices in place of a host placeholder.

const PAGE: usize = 64 << 10;

struct Section {
    handle: HANDLE,
    pages: usize,
    /// A view of the whole section, kept ([`Section::window`]); 0 if the
    /// host gave none.
    window: std::sync::OnceLock<usize>,
    /// A bit per page: committed, as far as [`Section::window`] asked.
    committed: Box<[std::sync::atomic::AtomicU64]>,
    /// The number first given to the section's page 0 (page `k`'s is
    /// `first_page + k * FRAMES` until [`arrange`] or [`arrange_hot`]
    /// exchange slices; [`Pages::moved`] keeps the others); 0 until known.
    first_page: AtomicUsize,
    /// Views of the section mapped now, counted only with
    /// `VICTORY_SECTION_BIG` or `VICTORY_SECTION_STATS` ([`sections`]).
    views: AtomicUsize,
}

impl Section {
    /// Where bytes of `n` pages from page `index` on can be written,
    /// whether or not the pages are mapped anywhere, committed.
    ///
    /// Every DirectStorage write mapped a view of its pages, committed it,
    /// faulted each of its 4 KiB pages in and unmapped it again, all of it
    /// under the process's one address-space lock, with 24 workers, the
    /// title's own mapping calls (about 100,000 views of one page) and our
    /// guards asking for the same lock. One view of the section, kept,
    /// costs that once per page.
    /// `VICTORY_SECTION_WINDOW=0`: a view for each write, as before.
    fn window(&self, index: usize, n: usize) -> Option<usize> {
        use std::sync::atomic::Ordering;
        use windows_sys::Win32::System::Memory::{FILE_MAP_WRITE, MapViewOfFile};
        static ON: LazyLock<bool> =
            LazyLock::new(|| std::env::var_os("VICTORY_SECTION_WINDOW").is_none_or(|v| v != "0"));
        if !*ON || index + n > self.pages {
            return None;
        }
        let base = *self.window.get_or_init(|| {
            // SAFETY: the whole of a section we own.
            unsafe { MapViewOfFile(self.handle, FILE_MAP_WRITE, 0, 0, self.pages * PAGE) }.Value as usize
        });
        if base == 0 {
            return None;
        }
        let missing = |page: usize| self.committed[page / 64].load(Ordering::Acquire) >> (page % 64) & 1 == 0;
        let mut page = index;
        while page < index + n {
            if !missing(page) {
                page += 1;
                continue;
            }
            let run = (page..index + n).take_while(|&p| missing(p)).count();
            if run == 0 {
                continue; // another worker committed it meanwhile
            }
            if !commit(base + page * PAGE, run * PAGE) {
                return None;
            }
            for p in page..page + run {
                self.committed[p / 64].fetch_or(1 << (p % 64), Ordering::AcqRel);
            }
            page += run;
        }
        Some(base + index * PAGE)
    }
}

impl Section {
    /// Commits the pages from `index` on that a view at `base` shows, unless
    /// all of them are ([`lean`]): committed for one view is for all.
    fn commit_shown(&self, index: usize, base: usize, len: usize) -> bool {
        use std::sync::atomic::Ordering;
        let pages = index..(index + len / PAGE).min(self.pages);
        let bit = |p: usize| (&self.committed[p / 64], 1 << (p % 64));
        let done = || {
            pages.clone().all(|p| {
                let (word, bit) = bit(p);
                word.load(Ordering::Acquire) & bit != 0
            })
        };
        if lean() && done() {
            return true;
        }
        if !counted(Call::Commit, || commit(base, len)) {
            return false;
        }
        // For the RAM census line: the pages committed now for the first time.
        let mut new = 0;
        for p in pages {
            let (word, bit) = bit(p);
            new += u64::from(word.fetch_or(bit, Ordering::AcqRel) & bit == 0);
        }
        victory_gpu::RAM_CENSUS[0].fetch_add(new * PAGE as u64, Ordering::Relaxed);
        true
    }
}

// SAFETY: a section handle may be used from any thread.
unsafe impl Send for Section {}
// SAFETY: as above.
unsafe impl Sync for Section {}

impl Section {
    /// A section kept when it was let go ([`kept`]), as a new one shows it:
    /// its committed pages zeroed through its window.
    /// From trustno1-coder/VIctory-NVIDIA 46a3f4be4e.
    fn reused(k: kept::Kept) -> Self {
        let mut zeroed = 0;
        for (first, n) in kept::runs(&k.committed, k.pages) {
            // SAFETY: committed pages of the section's own view, which no
            // one else names (it was kept once nothing held it).
            unsafe { std::ptr::write_bytes((k.window + first * PAGE) as *mut u8, 0, n * PAGE) };
            zeroed += n * PAGE;
        }
        kept::count(kept::REUSED, 1);
        kept::count(kept::ZEROED, zeroed as u64);
        Self {
            handle: k.handle,
            pages: k.pages,
            window: std::sync::OnceLock::from(k.window),
            committed: k.committed,
            first_page: AtomicUsize::new(0),
            views: AtomicUsize::new(0),
        }
    }
}

impl Drop for Section {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::UnmapViewOfFile;
        // Kept for the next allocation of as many pages (`VICTORY_SECTION_KEEP`):
        // what the GPU side noted of it goes now, as for a section let go.
        // From trustno1-coder/VIctory-NVIDIA 46a3f4be4e.
        if kept::limit() != 0
            && !on_wine()
            && let Some(&base) = self.window.get()
            && base != 0
        {
            victory_gpu::title_memory_section_gone(self.handle as usize);
            kept::put(kept::Kept {
                handle: std::mem::replace(&mut self.handle, std::ptr::null_mut()),
                pages: self.pages,
                window: base,
                committed: std::mem::take(&mut self.committed),
                at: std::time::Instant::now(),
            });
            return;
        }
        if let Some(&base) = self.window.get()
            && base != 0
        {
            // SAFETY: our view; whoever writes through it holds the section.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: base as *mut c_void,
                })
            };
        }
        victory_gpu::title_memory_section_gone(self.handle as usize);
        let committed: u64 = self.committed.iter().map(|w| u64::from(w.load(Ordering::Relaxed).count_ones())).sum();
        victory_gpu::RAM_CENSUS[2].fetch_add(committed * PAGE as u64, Ordering::Relaxed);
        // SAFETY: our handle; views keep the section alive on their own.
        unsafe { CloseHandle(self.handle) };
    }
}

/// Freed physical-page sections kept for the next allocation of as many
/// pages (`VICTORY_SECTION_KEEP=<MB>`; off by default, 0: off).
/// From trustno1-coder/VIctory-NVIDIA 46a3f4be4e.
///
/// Why: every `XMemAllocatePhysicalPages` made a section, a view of all of it
/// for DirectStorage's writes ([`Section::window`]), committed its pages and
/// faulted each in (the kernel zeroing it); the last
/// `XMemFreePhysicalPages` of its pages unmapped that view, tearing down
/// every page of it and flushing every core's TLB, all under the process's
/// address-space and working-set locks the submitting thread's write-watch
/// asks wait for. A title that streams frees and allocates pages of the same
/// sizes over and over.
///
/// Why it is safe: a section is kept only once nothing holds it (the last
/// [`Slice`] went: no page number, title view or write window of ours names
/// it), and the GPU side is told it is gone then, as when it is let go (a
/// handle's number given again is what it already expects of Windows). A
/// kept one given out again is zeroed first, as far as it was committed,
/// through its own view: what a new section shows (the rest stays
/// uncommitted, zeros when committed). Only sections with a window are kept
/// (not under Wine); at most the limit's bytes, the oldest let go first,
/// none older than [`kept::MOST_AGE`].
///
/// What it costs: the kept sections' committed pages stay the process's
/// (RAM and commit) for up to 20 s; with 16 GB keep the limit small.
mod sections;

/// What the title is told it uses (`VICTORY_TITLE_MEMORY`).
mod told;

mod kept {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};

    use super::PAGE;

    pub(super) struct Kept {
        pub handle: HANDLE,
        pub pages: usize,
        /// The view of the whole section, mapped.
        pub window: usize,
        /// Its committed pages, a bit each.
        pub committed: Box<[AtomicU64]>,
        pub at: Instant,
    }

    // SAFETY: a section handle and a view of ours, usable from any thread.
    unsafe impl Send for Kept {}

    impl Kept {
        /// Lets it go: the view, the handle.
        fn release(self) {
            use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
            let committed: u64 = self.committed.iter().map(|w| u64::from(w.load(Ordering::Relaxed).count_ones())).sum();
            victory_gpu::RAM_CENSUS[2].fetch_add(committed * PAGE as u64, Ordering::Relaxed);
            // SAFETY: our view and handle, named by nothing else any more.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: self.window as *mut _ });
                CloseHandle(self.handle);
            }
            count(LET_GO, 1);
        }
    }

    /// A kept one older than this is let go at the next look.
    pub(super) const MOST_AGE: Duration = Duration::from_secs(20);

    static KEPT: Mutex<Vec<Kept>> = Mutex::new(Vec::new());

    /// Counts since the start: kept, given out again, bytes zeroed for that,
    /// allocations that found none of their size, let go.
    pub(super) const KEPT_N: usize = 0;
    pub(super) const REUSED: usize = 1;
    pub(super) const ZEROED: usize = 2;
    pub(super) const MISSED: usize = 3;
    pub(super) const LET_GO: usize = 4;
    static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

    /// Adds to a count, and logs them all every 10 s.
    pub(super) fn count(what: usize, n: u64) {
        COUNTS[what].fetch_add(n, Ordering::Relaxed);
        static SAID: Mutex<Option<Instant>> = Mutex::new(None);
        let Ok(mut said) = SAID.try_lock() else { return };
        let now = Instant::now();
        let said = said.get_or_insert(now);
        if now.duration_since(*said) < Duration::from_secs(10) {
            return;
        }
        *said = now;
        let [kept, reused, zeroed, missed, gone] = [0, 1, 2, 3, 4].map(|i| COUNTS[i].load(Ordering::Relaxed));
        let held: usize = KEPT.try_lock().map_or(0, |k| k.iter().map(|k| k.pages * PAGE).sum());
        tracing::info!(
            "freed sections kept (VICTORY_SECTION_KEEP), since the start: kept {kept}, given out again {reused} ({} MB zeroed), \
             allocations that found none of their size {missed}, let go {gone}; {} MB kept now",
            zeroed >> 20,
            held >> 20
        );
    }

    /// The bytes kept at most; 0: none are.
    pub(super) fn limit() -> usize {
        static LIMIT: AtomicU64 = AtomicU64::new(u64::MAX);
        let mut l = LIMIT.load(Ordering::Relaxed);
        if l == u64::MAX {
            l = std::env::var("VICTORY_SECTION_KEEP").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0) << 20;
            if LIMIT.swap(l, Ordering::Relaxed) == u64::MAX && l != 0 {
                tracing::info!(
                    mb = l >> 20,
                    "freed physical-page sections are kept for the next allocation of as many pages (VICTORY_SECTION_KEEP)"
                );
            }
        }
        l as usize
    }

    /// Which of `kept` go (too old, or to make room for `add` bytes under
    /// `limit`): their indices, oldest first. `kept`: (bytes, age) in the
    /// order they were kept, oldest first.
    pub(super) fn to_let_go(kept: &[(usize, Duration)], add: usize, limit: usize) -> Vec<usize> {
        let mut total: usize = kept.iter().map(|k| k.0).sum::<usize>() + add;
        let mut out = Vec::new();
        for (i, &(bytes, age)) in kept.iter().enumerate() {
            if age > MOST_AGE || total > limit {
                total -= bytes;
                out.push(i);
            }
        }
        out
    }

    /// Takes out what goes, by [`to_let_go`].
    fn trim(kept: &mut Vec<Kept>, add: usize) -> Vec<Kept> {
        let now = Instant::now();
        let shape: Vec<(usize, Duration)> = kept.iter().map(|k| (k.pages * PAGE, now - k.at)).collect();
        let mut gone = Vec::new();
        for i in to_let_go(&shape, add, limit()).into_iter().rev() {
            gone.push(kept.remove(i));
        }
        gone
    }

    /// Keeps `section` (or lets it go, if it alone is over the limit).
    pub(super) fn put(section: Kept) {
        let bytes = section.pages * PAGE;
        if bytes > limit() {
            section.release();
            return;
        }
        let gone = {
            let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
            let gone = trim(&mut kept, bytes);
            kept.push(section);
            gone
        };
        count(KEPT_N, 1);
        // (Without the lock: an unmapping is long.)
        gone.into_iter().for_each(Kept::release);
    }

    /// A kept section of `pages` pages, the newest; `None` if there is none.
    pub(super) fn take(pages: usize) -> Option<Kept> {
        let (found, gone) = {
            let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
            let gone = trim(&mut kept, 0);
            let found = kept.iter().rposition(|k| k.pages == pages).map(|i| kept.remove(i));
            (found, gone)
        };
        gone.into_iter().for_each(Kept::release);
        if found.is_none() {
            count(MISSED, 1);
        }
        found
    }

    /// The runs of set bits among the first `pages` of `bits`: (first, count).
    pub(super) fn runs(bits: &[AtomicU64], pages: usize) -> Vec<(usize, usize)> {
        let set = |p: usize| bits[p / 64].load(Ordering::Acquire) >> (p % 64) & 1 != 0;
        let mut out: Vec<(usize, usize)> = Vec::new();
        for p in 0..pages.min(bits.len() * 64) {
            if set(p) {
                match out.last_mut() {
                    Some((first, n)) if *first + *n == p => *n += 1,
                    _ => out.push((p, 1)),
                }
            }
        }
        out
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn the_oldest_go_to_make_room_and_the_too_old_always() {
            let s = Duration::from_secs(1);
            // 3 kept of 10 bytes each, under a limit of 30: adding 10 lets the oldest go.
            assert_eq!(to_let_go(&[(10, 3 * s), (10, 2 * s), (10, s)], 10, 30), vec![0]);
            // Adding nothing: all stay.
            assert!(to_let_go(&[(10, 3 * s), (10, 2 * s), (10, s)], 0, 30).is_empty());
            // Adding 15: the two oldest go.
            assert_eq!(to_let_go(&[(10, 3 * s), (10, 2 * s), (10, s)], 15, 30), vec![0, 1]);
            // Too old goes, whatever the room.
            assert_eq!(to_let_go(&[(10, MOST_AGE + s), (10, s)], 0, 1000), vec![0]);
        }

        #[test]
        fn runs_follow_the_committed_bits() {
            let bits: Vec<AtomicU64> = vec![AtomicU64::new(0b1011 | 1 << 63), AtomicU64::new(0b1)];
            assert_eq!(runs(&bits, 128), vec![(0, 2), (3, 1), (63, 2)]);
            // Only the section's pages count.
            assert_eq!(runs(&bits, 2), vec![(0, 2)]);
            assert!(runs(&[AtomicU64::new(0)], 64).is_empty());
        }
    }
}

/// Where a page lives, or what a view starts with: a section and a page
/// index in it.
#[derive(Clone)]
struct Slice {
    section: Arc<Section>,
    index: usize,
}

#[derive(Default)]
struct Physical {
    /// Mapped views by address: their length and what they show.
    views: BTreeMap<usize, (usize, Slice)>,
    /// Placeholders that are some view's own, left by its unmapping: address
    /// and length. The title may have joined one with others since.
    holes: HashMap<usize, usize>,
}

impl Slice {
    /// Whether both are the same page of the same section.
    fn same_as(&self, other: &Slice) -> bool {
        Arc::ptr_eq(&self.section, &other.section) && self.index == other.index
    }
}

impl Physical {
    /// Whether a view shows any of `[base, base + len)`. Views do not
    /// overlap: the last one that starts before the end decides.
    fn shows_any(&self, base: usize, len: usize) -> bool {
        len != 0
            && self
                .views
                .range(..base.saturating_add(len))
                .next_back()
                .is_some_and(|(at, (size, _))| at + size > base)
    }

    /// What the page at `at` shows.
    fn slice_at(&self, at: usize) -> Option<Slice> {
        self.views
            .range(..=at)
            .next_back()
            .filter(|(base, (size, _))| at < *base + size)
            .map(|(base, (_, s))| Slice {
                index: s.index + (at - base) / PAGE,
                section: s.section.clone(),
            })
    }
}

/// The title's pages by number.
struct Pages {
    next_page: usize,
    pages: HashMap<usize, Slice>,
    /// Who was given a slice by [`arrange`] or [`arrange_hot`]: (section,
    /// as `Arc::as_ptr`, and slice index) to page number. Checked against
    /// [`Pages::pages`] on each look ([`slice_owner`]): an entry of a page
    /// freed since, or of a section gone, names nobody.
    moved: HashMap<(usize, usize), usize>,
}

/// The first page number given out; 0 stays unused.
const FIRST_PAGE: usize = 0x10_0000;
/// Numbers from here on do not survive the title's 21-bit `number >> 4`
/// ([`FRAMES`]). trustno1 108a8971
/// (avatarmanz/VIctory-7900XTX#316).
const PAGE_LIMIT: usize = 1 << 25;

impl Pages {
    /// The first of `n` numbers, [`FRAMES`] apart, for new pages: after the
    /// last given while they fit the title's 21 bits (as before), then the
    /// lowest run of `n` freed ones. `None` if there is no such run.
    fn take(&mut self, n: usize) -> Option<usize> {
        let len = n.checked_mul(FRAMES)?;
        let end = self.next_page.checked_add(len);
        if let Some(end) = end.filter(|&end| end <= PAGE_LIMIT) {
            let first = self.next_page;
            self.next_page = end;
            return Some(first);
        }
        static REUSING: std::sync::Once = std::sync::Once::new();
        REUSING.call_once(|| {
            tracing::info!("page numbers reach the title's 21 bits: freed ones given again");
        });
        let mut used: Vec<usize> = self.pages.keys().copied().collect();
        used.sort_unstable();
        free_run(used, len)
    }
}

/// The lowest `start` from [`FIRST_PAGE`] where `len` (a multiple of
/// [`FRAMES`]) numbers up to [`PAGE_LIMIT`] are all outside `used`
/// (sorted).
fn free_run(used: impl IntoIterator<Item = usize>, len: usize) -> Option<usize> {
    let mut start = FIRST_PAGE;
    for at in used.into_iter().chain([PAGE_LIMIT]) {
        if at.checked_sub(start).is_some_and(|gap| gap >= len) {
            return Some(start);
        }
        start = start.max(at.checked_add(FRAMES)?);
    }
    None
}

/// Where the title sees its pages: [`Physical::views`] the other way.
/// Locked apart from them, and only for a moment ([`PAGES`]).
#[derive(Default)]
struct Shown {
    /// The addresses that show a page, by the page's section and index.
    /// Views of more than [`SHORT`] pages are in `long`.
    pages: HashMap<(usize, usize), Vec<usize>>,
    /// Address, bytes, section, first page.
    long: Vec<(usize, usize, usize, usize)>,
}

/// Pages of a view noted page by page in [`Shown::pages`].
const SHORT: usize = 64;

/// Taken after [`PHYSICAL`] where both are.
static SHOWN: LazyLock<RwLock<Shown>> = LazyLock::new(Default::default);

fn shown_mut() -> RwLockWriteGuard<'static, Shown> {
    SHOWN.write().unwrap_or_else(|e| e.into_inner())
}

impl Shown {
    fn note(&mut self, base: usize, len: usize, slice: &Slice) {
        let section = Arc::as_ptr(&slice.section) as usize;
        if len / PAGE > SHORT {
            self.long.push((base, len, section, slice.index));
            return;
        }
        for k in 0..len / PAGE {
            self.pages.entry((section, slice.index + k)).or_default().push(base + k * PAGE);
        }
    }

    fn forget(&mut self, base: usize, len: usize, slice: &Slice) {
        if len / PAGE > SHORT {
            self.long.retain(|view| view.0 != base);
            return;
        }
        let section = Arc::as_ptr(&slice.section) as usize;
        for k in 0..len / PAGE {
            let key = (section, slice.index + k);
            if let Some(at) = self.pages.get_mut(&key) {
                at.retain(|&at| at != base + k * PAGE);
                if at.is_empty() {
                    self.pages.remove(&key);
                }
            }
        }
    }

    /// Where the title sees the page at `slice`: addresses and bytes.
    fn at(&self, slice: &Slice) -> Vec<(usize, usize)> {
        let section = Arc::as_ptr(&slice.section) as usize;
        let mut out: Vec<(usize, usize)> =
            self.pages.get(&(section, slice.index)).into_iter().flatten().map(|&at| (at, PAGE)).collect();
        for &(base, len, of, index) in &self.long {
            if of == section && (index..index + len / PAGE).contains(&slice.index) {
                out.push((base + (slice.index - index) * PAGE, PAGE));
            }
        }
        out
    }
}

/// See [`pages_written`].
pub(crate) fn stream_notice() -> bool {
    static ON: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("VICTORY_STREAM_NOTICE").is_none_or(|v| v != "0"));
    *ON
}

/// The views, changed by the title's mapping calls; held for as long as
/// those take (the host maps, commits and unmaps under it).
static PHYSICAL: LazyLock<Mutex<Physical>> = LazyLock::new(Default::default);

fn physical() -> MutexGuard<'static, Physical> {
    PHYSICAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title's pages. Apart from the views: DirectStorage looks pages up at
/// every request, from 24 workers, and used to wait there for the title's
/// mapping calls (12,000 waits of 1 to 170 ms in a load of 90 s). Written
/// only where the title allocates or frees pages. Taken after [`PHYSICAL`]
/// where both are.
static PAGES: LazyLock<RwLock<Pages>> = LazyLock::new(|| {
    RwLock::new(Pages {
        // Page numbers are opaque to titles.
        next_page: FIRST_PAGE,
        pages: HashMap::new(),
        moved: HashMap::new(),
    })
});

fn page_table() -> RwLockReadGuard<'static, Pages> {
    PAGES.read().unwrap_or_else(|e| e.into_inner())
}

fn page_table_mut() -> RwLockWriteGuard<'static, Pages> {
    PAGES.write().unwrap_or_else(|e| e.into_inner())
}

/// The most pages of one section: `VICTORY_SECTION_MB=<MiB>` makes an
/// allocation of sections of that many MiB at most (unset: 16; 0 or not a
/// number: all its pages in one section, as before).
///
/// The title asks for its 6.1 GiB of pages in one call and maps them a
/// 64 KiB page at a time: one section with views by the hundred thousand.
/// As the projects that found it tell it, the host keeps with each section
/// the list of its views, and what moves a section's 4 KiB pages (the
/// worker that gathers large pages, trimming) walks that list for each
/// page, holding the section's lock, which every map and unmap of the
/// title's needs to add or take away a view. mandy measured it with 16 MiB
/// (RTX 4060 Ti, Series X profile, walking and turning, 4 minutes each
/// way): title memory held for mapping changes 43.2 -> 8.9 ms a frame, mean
/// frame 111.6 -> 94.4 ms; 2 MiB measured the same.
///
/// What goes by sections sees more of them, and nothing else changes: the
/// bytes and every address are as before, and so is commit (each section
/// is `SEC_RESERVE`, its pages committed when first mapped or written). A
/// run of pages for a mapping or a write ends at a section's end as it did
/// at an allocation's ([`runs`]), so a mapping of the title's over a bound
/// is a view a section, and a DirectStorage destination over one gets no
/// window in place ([`page_window`]) and is written run by run
/// ([`write_physical`]). Each section has its own whole views
/// ([`Section::window`], and the GPU side's `inplace::beside`), and a range
/// over a bound is in none.
///
/// Not with renderer port 1 (`VICTORY_PORT_CONSTANTS=1`), whose 32-bit
/// heap must be one stretch of one section ([`arrange`]), nor under Wine,
/// where a section is a sparse file with no such list. With
/// `VICTORY_SECTION_BIG=1` only allocations over 256 MiB are cut, and that
/// works with renderer port 1 ([`sections`]); it goes first.
///
/// `n`: the pages of the allocation.
// From ProjectLeonida/mandy 9fc4f4f6c (and d1bd464d7: 16 MiB, as its
// launcher sets it); cxchhh/victory-gta6 65c708f1c carries the same switch.
fn section_pages(n: usize) -> usize {
    #[cfg(test)]
    {
        if let Some((most, whole)) = TEST_SECTION_BIG.get() {
            return sections::pages_for(n, most, sections::whole_up_to(whole));
        }
        // Tests keep one section an allocation unless they ask.
        TEST_SECTION_PAGES.get().unwrap_or(usize::MAX)
    }
    #[cfg(not(test))]
    {
        if let Some(most) = sections::big() {
            return sections::pages_for(n, most, sections::whole_up_to(sections::ONE_SECTION));
        }
        static PAGES: LazyLock<usize> = LazyLock::new(|| {
            let pages = pages_per_section(std::env::var("VICTORY_SECTION_MB").ok().as_deref());
            if pages == usize::MAX || on_wine() {
                return usize::MAX;
            }
            if port_on() {
                tracing::warn!(
                    "VICTORY_SECTION_MB is left out with VICTORY_PORT_CONSTANTS=1: renderer port 1 needs its 32-bit heap in one section"
                );
                return usize::MAX;
            }
            tracing::info!(
                mb = pages * PAGE / MIB,
                "physical pages: an allocation is made of sections of at most this many MiB (VICTORY_SECTION_MB; 0: one section, as before)"
            );
            pages
        });
        *PAGES
    }
}

/// MiB of a section when `VICTORY_SECTION_MB` is unset.
const SECTION_MB_DEFAULT: usize = 16;

/// [`section_pages`] for a value of `VICTORY_SECTION_MB`: whole MiB.
fn pages_per_section(mb: Option<&str>) -> usize {
    let mb = match mb {
        None => SECTION_MB_DEFAULT,
        Some(mb) => mb.trim().parse::<usize>().unwrap_or(0),
    };
    match mb.saturating_mul(MIB / PAGE) {
        0 => usize::MAX,
        pages => pages,
    }
}

#[cfg(test)]
thread_local! {
    /// A test's [`section_pages`], for its thread only.
    static TEST_SECTION_PAGES: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    /// A test's `VICTORY_SECTION_BIG`: pages of a section, and the most
    /// pages an allocation has and stays one ([`sections::pages_for`]).
    static TEST_SECTION_BIG: std::cell::Cell<Option<(usize, usize)>> = const { std::cell::Cell::new(None) };
}

/// `count` is in and out (pages wanted, pages given); all or nothing here.
pub extern "system" fn XMemAllocatePhysicalPages(
    flags: u64,
    count: *mut usize,
    pages: *mut usize,
) -> BOOL {
    if count.is_null() || pages.is_null() {
        return 0;
    }
    // SAFETY: checked non-null.
    let n = unsafe { *count };
    if n.checked_mul(PAGE).is_none_or(|size| size == 0) {
        return 0;
    }
    // Pagefile-backed sections of `n` pages in all ([`section_pages`] each
    // at most), their pages committed when first mapped or written
    // (`commit`): the title asks for 6.1 GiB at once, which a busy host
    // often cannot commit (error 1450).
    // From ProjectLeonida/mandy 9fc4f4f6c
    let per = section_pages(n).clamp(1, n);
    let mut sections: Vec<Arc<Section>> = Vec::with_capacity(n.div_ceil(per));
    for first in (0..n).step_by(per) {
        let here = per.min(n - first);
        let size = here * PAGE;
        // One kept when it was let go, of as many pages (`VICTORY_SECTION_KEEP`).
        // From trustno1-coder/VIctory-NVIDIA 46a3f4be4e.
        if kept::limit() != 0
            && !on_wine()
            && let Some(k) = kept::take(here)
        {
            sections.push(Arc::new(Section::reused(k)));
            continue;
        }
        // SAFETY: plain section creation.
        let handle = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                // Under Wine a committed section is a sparse file, free until
                // touched, and committing a reserved one page by page costs a
                // wineserver request each that scans every range committed so
                // far: commit it whole there.
                PAGE_READWRITE | if on_wine() { SEC_COMMIT } else { SEC_RESERVE },
                (size as u64 >> 32) as u32,
                size as u32,
                std::ptr::null(),
            )
        };
        if handle.is_null() {
            // (Read before the sections made so far close, with `sections`.)
            let error = std::io::Error::last_os_error();
            tracing::warn!(n, %error, "XMemAllocatePhysicalPages failed");
            // SAFETY: checked non-null.
            unsafe { count.write(0) };
            return 0;
        }
        sections.push(Arc::new(Section {
            handle,
            pages: here,
            window: std::sync::OnceLock::new(),
            committed: (0..here.div_ceil(64)).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
            first_page: AtomicUsize::new(0),
            views: AtomicUsize::new(0),
        }));
    }
    tracing::debug!(
        n,
        sections = sections.len(),
        flags = format_args!("{flags:#x}"),
        "XMemAllocatePhysicalPages"
    );
    // For the GPU side's in-place census: only a committed section can be
    // opened as a host heap.
    for section in &sections {
        victory_gpu::title_memory_section(section.handle as usize, (section.pages * PAGE) as u64, on_wine());
    }
    if sections::stats_on() {
        sections::made(&sections);
    }
    let mut table = page_table_mut();
    let Some(first) = table.take(n) else {
        drop(table);
        // The title keeps 21 bits of a number (`FRAMES`).
        tracing::warn!(n, "XMemAllocatePhysicalPages: out of page numbers");
        // SAFETY: checked non-null. The sections go with `sections`.
        unsafe { count.write(0) };
        return 0;
    };
    for (k, section) in sections.iter().enumerate() {
        section.first_page.store(first + k * per * FRAMES, Ordering::Relaxed);
    }
    for index in 0..n {
        let slice = Slice {
            section: sections[index / per].clone(),
            index: index % per,
        };
        table.pages.insert(first + index * FRAMES, slice);
    }
    // Title memory is touched without our locks: a fault there may wait for
    // a mapping call, which takes them.
    drop(table);
    for index in 0..n {
        // SAFETY: the title passes room for `n` page numbers.
        unsafe { pages.add(index).write(first + index * FRAMES) };
    }
    told::PHYSICAL_BYTES.fetch_add(n * PAGE, Ordering::Relaxed);
    1
}

/// Page numbers count 4 KiB frames, so a 64 KiB page's is a multiple of
/// 16: the title keeps them as 21-bit `number >> 4` and rebuilds
/// them with `<< 4` (128 GiB of pages at most).
const FRAMES: usize = PAGE >> 12;

/// Pages still mapped stay readable through their views until unmapped.
pub extern "system" fn XMemFreePhysicalPages(n: usize, pages: *const usize) -> BOOL {
    if pages.is_null() {
        return 0;
    }
    // SAFETY: the title passes `n` page numbers.
    let numbers = unsafe { std::slice::from_raw_parts(pages, n) }.to_vec();
    let mut table = page_table_mut();
    // Dropped without the lock: the last page of a section unmaps its window.
    let gone: Vec<Slice> = numbers.iter().filter_map(|number| table.pages.remove(number)).collect();
    drop(table);
    told::PHYSICAL_BYTES.fetch_sub(gone.len() * PAGE, Ordering::Relaxed);
    if freed_reset() && !gone.is_empty() && !on_wine() {
        reset_freed(&gone);
    }
    drop(gone);
    1
}

/// Whether the RAM of freed physical pages that nothing shows any more is
/// given back to Windows with `MEM_RESET` (`VICTORY_FREED_RESET`; unset: on
/// with 20 GiB of RAM or less). Such a page's section lives on while other
/// pages of it do, and Windows kept its contents, writing them to the
/// pagefile when RAM ran short: on a 16 GB host with 50-600 MB of RAM free
/// that is paging for bytes nobody reads again.
// From vix0e0e/VIctory-LITE e66dcc254 (after RAZDA4A-XEN 7e9c3b90).
fn freed_reset() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| victory_gpu::on_small_host("VICTORY_FREED_RESET"));
    *ON
}

/// [`freed_reset`]: each freed page committed in its section's window and
/// shown at no address of the title's; returns how many.
// From vix0e0e/VIctory-LITE e66dcc254 (after RAZDA4A-XEN 7e9c3b90).
fn reset_freed(gone: &[Slice]) -> u64 {
    let mut n = 0;
    let shown = SHOWN.read().unwrap_or_else(|e| e.into_inner());
    for slice in gone {
        let Some(&base) = slice.section.window.get() else { continue };
        if base == 0
            || slice.section.committed[slice.index / 64].load(Ordering::Acquire) >> (slice.index % 64) & 1 == 0
            || !shown.at(slice).is_empty()
        {
            continue;
        }
        // SAFETY: a committed page of our own view of the section; its number
        // is gone from the table and no view of the title's shows it, so
        // nothing reads its bytes again: a slice is given a number again only
        // fresh, without its commit bit (`arrange`), and this one has it.
        unsafe { VirtualAlloc((base + slice.index * PAGE) as *const c_void, PAGE, MEM_RESET, PAGE_READWRITE) };
        n += 1;
    }
    FREED_RESET.fetch_add(n, Ordering::Relaxed);
    n
}

/// Pages [`reset_freed`] gave back since the start.
static FREED_RESET: AtomicU64 = AtomicU64::new(0);

/// A view of our own on consecutive slices of one section, committed and
/// writable, unmapped when dropped.
struct View {
    at: MEMORY_MAPPED_VIEW_ADDRESS,
    len: usize,
}

impl View {
    /// Maps `n` slices from `slice` on.
    fn map(slice: &Slice, n: usize) -> Option<View> {
        use windows_sys::Win32::System::Memory::{FILE_MAP_WRITE, MapViewOfFile};
        let (offset, len) = ((slice.index * PAGE) as u64, n * PAGE);
        // SAFETY: slices of a section we own; the view is ours until dropped.
        let at = unsafe {
            MapViewOfFile(
                slice.section.handle,
                FILE_MAP_WRITE,
                (offset >> 32) as u32,
                offset as u32,
                len,
            )
        };
        if at.Value.is_null() {
            tracing::warn!(error = %std::io::Error::last_os_error(), n, "physical pages not mapped for a write");
            return None;
        }
        let view = View { at, len };
        if !commit(at.Value as usize, len) {
            tracing::warn!(error = %std::io::Error::last_os_error(), n, "physical pages not committed for a write");
            return None;
        }
        // Written now: never a fresh slice again, which [`arrange`] and
        // [`arrange_hot`] would exchange. From monte-alt/vesper 1c8e01205a.
        for p in slice.index..(slice.index + n).min(slice.section.pages) {
            slice.section.committed[p / 64].fetch_or(1 << (p % 64), Ordering::AcqRel);
        }
        Some(view)
    }

    fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: the view holds `len` committed read-write bytes, ours
        // alone while `self` lives (other views of the slices only alias
        // them, as the console's do).
        unsafe { std::slice::from_raw_parts_mut(self.at.Value.cast(), self.len) }
    }
}

impl Drop for View {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::UnmapViewOfFile;
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(self.at) };
    }
}

/// The pages behind bytes `[offset, offset + len)` of `pages` (64 KiB
/// each), as runs of consecutive slices of one section: each run's first
/// slice and its length in pages. One look at the page table. `None`
/// if a page is unknown or `pages` ends early.
fn runs(pages: &[usize], offset: usize, len: usize) -> Option<Vec<(Slice, usize)>> {
    let end = offset.checked_add(len)?;
    let pages = pages.get(offset / PAGE..end.div_ceil(PAGE))?;
    let table = page_table();
    let mut runs: Vec<(Slice, usize)> = Vec::new();
    for page in pages {
        let Some(slice) = table.pages.get(page) else {
            tracing::warn!(page, offset, len, "a physical page the title does not own (any more)");
            return None;
        };
        match runs.last_mut() {
            Some((first, n))
                if Arc::ptr_eq(&first.section, &slice.section)
                    && slice.index == first.index + *n =>
            {
                *n += 1;
            }
            _ => runs.push((slice.clone(), 1)),
        }
    }
    Some(runs)
}

/// Whether the title owns every page under bytes `[offset, offset + len)`.
pub(crate) fn pages_known(pages: &[usize], offset: usize, len: usize) -> bool {
    let table = page_table();
    pages
        .get(offset / PAGE..(offset + len).div_ceil(PAGE))
        .is_some_and(|pages| pages.iter().all(|page| table.pages.contains_key(page)))
}

/// Where the title sees the pages under bytes `[offset, offset + len)` now,
/// in order (for the streaming trace: whether that changed while a request
/// wrote them).
pub(crate) fn pages_shown(pages: &[usize], offset: usize, len: usize) -> Vec<(usize, usize)> {
    let numbers = pages.get(offset / PAGE..(offset + len).div_ceil(PAGE)).unwrap_or_default();
    let slices: Vec<Slice> = {
        let table = page_table();
        numbers.iter().filter_map(|n| table.pages.get(n)).cloned().collect()
    };
    let shown = SHOWN.read().unwrap_or_else(|e| e.into_inner());
    let mut at: Vec<(usize, usize)> = slices.iter().flat_map(|slice| shown.at(slice)).collect();
    at.sort_unstable();
    at
}

/// Copies `data` into physical pages, from `offset` bytes into the first,
/// whether or not they are mapped anywhere (DirectStorage destinations).
/// One view per run of consecutive pages, not one per page: each view
/// costs a map, a commit and an unmap (which flushes every core's TLB).
/// False if a page is unknown or the host fails.
pub(crate) fn write_physical(pages: &[usize], offset: usize, data: &[u8]) -> bool {
    let Some(runs) = runs(pages, offset, data.len()) else {
        return false;
    };
    let (mut within, mut done) = (offset % PAGE, 0);
    for (slice, n) in &runs {
        let k = (n * PAGE - within).min(data.len() - done);
        if let Some(at) = slice.section.window(slice.index, *n) {
            // SAFETY: committed bytes of the section's view, which `runs`
            // holds; the title's other uses of them race as on the console.
            unsafe { std::ptr::copy_nonoverlapping(data[done..].as_ptr(), (at + within) as *mut u8, k) };
        } else {
            let Some(mut view) = View::map(slice, *n) else {
                return false;
            };
            view.bytes()[within..within + k].copy_from_slice(&data[done..done + k]);
        }
        (within, done) = (0, done + k);
    }
    true
}

/// Bytes `[offset, offset + len)` of physical pages, writable in place
/// until dropped: DirectStorage decodes into it instead of a buffer it
/// would then copy.
pub(crate) struct PageWindow {
    view: Window,
    within: usize,
    len: usize,
}

enum Window {
    /// In the section's own view, which the section holds.
    Kept(usize, #[expect(dead_code, reason = "held for the view")] Arc<Section>),
    Own(View),
}

impl PageWindow {
    pub(crate) fn bytes(&mut self) -> &mut [u8] {
        let (within, len) = (self.within, self.len);
        match &mut self.view {
            // SAFETY: committed bytes of the section's view, ours alone as
            // far as the runtime goes (other views alias them, as the
            // console's do).
            Window::Kept(at, _) => unsafe { std::slice::from_raw_parts_mut((*at + within) as *mut u8, len) },
            Window::Own(view) => &mut view.bytes()[within..within + len],
        }
    }
}

/// A window on bytes `[offset, offset + len)` of `pages` when they are
/// consecutive pages of one allocation (how titles usually hand them out);
/// `None` otherwise (pages of several allocations, out of order, or
/// unknown, or a host failure), which `write_physical` then handles or
/// reports.
pub(crate) fn page_window(pages: &[usize], offset: usize, len: usize) -> Option<PageWindow> {
    let runs = runs(pages, offset, len)?;
    let [(slice, n)] = runs.as_slice() else {
        return None;
    };
    let view = match slice.section.window(slice.index, *n) {
        Some(at) => Window::Kept(at, slice.section.clone()),
        None => Window::Own(View::map(slice, *n)?),
    };
    Some(PageWindow {
        view,
        within: offset % PAGE,
        len,
    })
}

/// The title addresses that show bytes `[offset, offset + len)` of `pages`
/// now, byte for byte, as runs (address, bytes) in address order: a write
/// to the pages through a view of our own ([`page_window`],
/// [`write_physical`]) lands there too, and nothing that watches those
/// addresses sees it. Empty if no view shows them. Byte for byte, not by
/// whole pages: the title packs several small textures into one page and
/// fills each with a request of its own.
pub(crate) fn shown_at(pages: &[usize], offset: usize, len: usize) -> Vec<(usize, usize)> {
    let Some(end) = offset.checked_add(len) else {
        return Vec::new();
    };
    let first = offset / PAGE;
    let Some(touched) = pages.get(first..end.div_ceil(PAGE)) else {
        return Vec::new();
    };
    let slices: Vec<Option<Slice>> = {
        let table = page_table();
        touched.iter().map(|page| table.pages.get(page).cloned()).collect()
    };
    let mut pieces: Vec<(usize, usize)> = Vec::new();
    {
        let shown = SHOWN.read().unwrap_or_else(|e| e.into_inner());
        for (i, slice) in slices.iter().enumerate() {
            let Some(slice) = slice else { continue };
            // The bytes of this page that the write covers.
            let lo = if i == 0 { offset % PAGE } else { 0 };
            let hi = (end - (first + i) * PAGE).min(PAGE);
            pieces.extend(shown.at(slice).into_iter().map(|(at, _)| (at + lo, hi - lo)));
        }
    }
    pieces.sort_unstable();
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (at, bytes) in pieces {
        match runs.last_mut() {
            Some((start, n)) if *start + *n == at => *n += bytes,
            _ => runs.push((at, bytes)),
        }
    }
    runs
}

/// DirectStorage is about to put bytes `[offset, offset + len)` of `pages`
/// into memory through a view of our own: what is final where the title sees
/// them ends first (`victory_gpu::finals`, `VICTORY_FINALS`; nothing looked
/// up while nothing is final).
pub(crate) fn pages_writing(pages: &[usize], offset: usize, len: usize) {
    if len == 0 || !victory_gpu::finals::any() {
        return;
    }
    for (at, bytes) in shown_at(pages, offset, len) {
        victory_gpu::finals::written(at, bytes);
    }
}

/// DirectStorage has put bytes `[offset, offset + len)` of `pages` into
/// memory, through a view of our own: the GPU side is told where the title
/// sees them, so that what it copied there before they arrived (a texture
/// uploaded when its view was written holds whatever the pages held then)
/// is copied again. Call when the bytes are there.
/// `VICTORY_STREAM_NOTICE=0`: not told; what is then done is
/// `VICTORY_PAGE_WRITES`' to say (`victory_gpu::title_memory_written`).
pub(crate) fn pages_written(pages: &[usize], offset: usize, len: usize) {
    if len == 0 {
        return;
    }
    for (at, bytes) in shown_at(pages, offset, len) {
        if stream_notice() {
            victory_gpu::kernel_will_write(at, bytes);
        } else {
            victory_gpu::title_memory_written(at, bytes, true);
        }
    }
}

/// What the title's mapping calls cost since the last asking, for the
/// streaming log, counted only while that log is on: calls, pages,
/// milliseconds in all, the longest one's and waiting for the lock; the same
/// of the GPU's page-mapping copies ([`map_alias`]; calls and milliseconds);
/// and by system call (unmap, split, map, commit) how many and their
/// milliseconds.
static MAPPING: [std::sync::atomic::AtomicU64; 15] = [const { std::sync::atomic::AtomicU64::new(0) }; 15];

pub(crate) fn map_costs() -> Option<String> {
    let n: [u64; 15] = std::array::from_fn(|i| MAPPING[i].swap(0, Ordering::Relaxed));
    let time = |i: usize| matches!(i, 2 | 3 | 4 | 6 | 8 | 10 | 12 | 14);
    (n[0] + n[5] > 0).then(|| {
        let all: Vec<String> = n
            .iter()
            .enumerate()
            .map(|(i, &n)| if time(i) { n / 1_000_000 } else { n })
            .map(|n| n.to_string())
            .collect();
        all.join("\t")
    })
}

/// The system calls that change a mapping, as [`MAPPING`] counts them.
#[derive(Clone, Copy)]
enum Call {
    Unmap = 7,
    Split = 9,
    Map = 11,
    Commit = 13,
}

/// Runs `f`, a system call, and counts it while the streaming log is on.
fn counted<T>(call: Call, f: impl FnOnce() -> T) -> T {
    if !super::dstorage::stream_log::on() {
        return f();
    }
    let started = std::time::Instant::now();
    let done = f();
    MAPPING[call as usize].fetch_add(1, Ordering::Relaxed);
    MAPPING[call as usize + 1].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    done
}

/// Counts a mapping call when dropped.
struct Costed {
    started: std::time::Instant,
    /// `None`: a copy of mappings.
    pages: Option<usize>,
    waited: u64,
}

impl Costed {
    fn begin(pages: Option<usize>) -> Option<Costed> {
        super::dstorage::stream_log::on().then(|| Costed { started: std::time::Instant::now(), pages, waited: 0 })
    }
}

impl Drop for Costed {
    fn drop(&mut self) {
        let ns = self.started.elapsed().as_nanos() as u64;
        let Some(pages) = self.pages else {
            MAPPING[5].fetch_add(1, Ordering::Relaxed);
            MAPPING[6].fetch_add(ns, Ordering::Relaxed);
            return;
        };
        for (i, n) in [1, pages as u64, ns].into_iter().enumerate() {
            MAPPING[i].fetch_add(n, Ordering::Relaxed);
        }
        MAPPING[3].fetch_max(ns, Ordering::Relaxed);
        MAPPING[4].fetch_add(self.waited, Ordering::Relaxed);
    }
}

/// Whether a mapping change asks the host only for what it needs: no split
/// of a placeholder that is already the view's own, no commit of section
/// pages that are committed (`VICTORY_MAP_LEAN=0`: both every time, as
/// before).
///
/// All of the title's streaming goes through one thread, which maps the
/// pages of a batch and then submits it. Each call waits for the process's
/// one address-space lock, behind the guards' and the driver's: 200 to 400
/// us a page in the world against 10 in a menu, 2 to 4 s of every 5 s of
/// that thread (runs stream-1 and -2; all six stacks taken of it in the
/// opening were in these calls), so that models came as fast as their pages
/// could be mapped. A page took up to four calls (unmap, split, map,
/// commit), twice: the title maps a page into its pool and then has the GPU
/// map it into its tiled heap.
fn lean() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var_os("VICTORY_MAP_LEAN").is_none_or(|v| v != "0"));
    *ON
}

/// The title's streaming thread runs below normal priority, as do sixteen
/// workers of ours when pipelines are made; on the console nothing else
/// wants its core. Called where that thread maps and submits: lifts a
/// thread that is below normal to above it (`VICTORY_STREAM_PRIORITY=0`:
/// left as the title set it).
pub(crate) fn lift_thread() {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
    };
    static ON: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("VICTORY_STREAM_PRIORITY").is_none_or(|v| v != "0"));
    if !*ON {
        return;
    }
    // SAFETY: plain calls on this thread.
    unsafe {
        let thread = GetCurrentThread();
        if matches!(GetThreadPriority(thread), -2..0) {
            SetThreadPriority(thread, THREAD_PRIORITY_ABOVE_NORMAL);
        }
    }
}

/// Renderer port 1 (`VICTORY_PORT_CONSTANTS=1`; the GPU side's half is
/// `victory_gpu`'s `port`): read here for xmem's part, [`arrange`].
fn port_on() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var("VICTORY_PORT_CONSTANTS").is_ok_and(|v| v.trim() == "1"));
    *ON
}

/// The title's reservations of 64 KiB pages for 32-bit graphics memory:
/// base and bytes (one, of 185 MB, in Grand Theft Auto VI).
static LOW_RESERVATIONS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// Pages given another place in their section so far by [`arrange`], and
/// the times it found a page that was not fresh.
static ARRANGED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Before `pages` are mapped at `base`: if `base` lies in a 32-bit graphics
/// reservation ([`LOW_RESERVATIONS`]) whose pages are all one section of
/// the same size, the page numbers are given the slices of that section in
/// the reservation's address order (each page at its offset in the
/// reservation), so that the reservation becomes one stretch of the section
/// and the GPU side can open it as one heap.
///
/// Grand Theft Auto VI takes all the pages of its 185 MB heap in one call
/// and maps its five pieces in another order than their addresses (run
/// port1-1: "Scattered"). Only fresh slices are exchanged: never mapped,
/// never written (no commit bit), so every page still reads as zeros and
/// which slice a number names is not observable by the title.
fn arrange(base: usize, pages: &[usize]) {
    let Some((first, bytes)) = LOW_RESERVATIONS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .copied()
        .find(|&(at, len)| at <= base && base + pages.len() * PAGE <= at + len)
    else {
        return;
    };
    let mut table = page_table_mut();
    let Some(section) = pages.first().and_then(|p| table.pages.get(p)).map(|s| s.section.clone()) else {
        return;
    };
    if section.pages * PAGE < bytes
        || !pages.iter().all(|p| table.pages.get(p).is_some_and(|s| Arc::ptr_eq(&s.section, &section)))
    {
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 4 {
            tracing::warn!(
                at = format_args!("{base:#x}"),
                pages = pages.len(),
                section_pages = section.pages,
                reservation = bytes / PAGE,
                "renderer port 1: pages mapped into the 32-bit heap are not of one section as big as it: left where they are"
            );
        }
        return;
    }
    let fresh = |index: usize| section.committed[index / 64].load(Ordering::Acquire) >> (index % 64) & 1 == 0;
    // Which number has which slice of the section.
    let mut owner: HashMap<usize, usize> = table
        .pages
        .iter()
        .filter(|(_, s)| Arc::ptr_eq(&s.section, &section))
        .map(|(&number, s)| (s.index, number))
        .collect();
    let mut moved = 0u64;
    for (i, number) in pages.iter().enumerate() {
        let want = (base - first) / PAGE + i;
        let Some(have) = table.pages.get(number).map(|s| s.index) else {
            continue;
        };
        if have == want {
            continue;
        }
        if !fresh(have) || !fresh(want) {
            ARRANGED[1].fetch_add(1, Ordering::Relaxed);
            continue;
        }
        let key = Arc::as_ptr(&section) as usize;
        if let Some(other) = owner.get(&want).copied()
            && let Some(slice) = table.pages.get_mut(&other)
        {
            slice.index = have;
            owner.insert(have, other);
            table.moved.insert((key, have), other);
        } else {
            // Nobody has `want` (any more): `have` is nobody's either once
            // `number` leaves it, or a later page moved to `have` would give
            // `number` its slice again. From ahmetbagci fddf8c795e.
            owner.remove(&have);
        }
        if let Some(slice) = table.pages.get_mut(number) {
            slice.index = want;
        }
        table.moved.insert((key, want), *number);
        owner.insert(want, *number);
        moved += 1;
    }
    if moved > 0 {
        let all = ARRANGED[0].fetch_add(moved, Ordering::Relaxed) + moved;
        tracing::info!(
            at = format_args!("{base:#x}"),
            pages = pages.len(),
            moved,
            all,
            not_fresh = ARRANGED[1].load(Ordering::Relaxed),
            "renderer port 1: the title's 32-bit graphics pages given their section's slices in address order"
        );
    }
}

/// `VICTORY_ARRANGE_HOT=1` (off by default; with `VICTORY_PORT_HOT_ONLY`):
/// the title's pages mapped into a range that names get, in their section,
/// the slices of one run reserved for the range, each page the slice at the
/// run's start plus its address's offset in the range by pages
/// ([`arrange_hot`]). Hot memory in place (`victory_gpu`'s `port`) takes
/// only a buffer that is one stretch of a section, and the title maps its
/// buffers a page at a time from pages it keeps in a list of its own: a
/// 50 MiB buffer showed slices from all over its section.
///
/// The ranges are read as `VICTORY_PORT_HOT_ONLY`'s (`0x<start>+<MiB>` or
/// `0x<start>-0x<end>`, comma separated); its memory classes are no
/// addresses and are passed over here.
// After monte-alt/vesper 1c8e01205a (`VESPER_PORT_EXPAND`'s
// `arrange_fresh_run` / `find_fresh_run`), which coalesces one call of two
// pages or more; the title's calls are of one page, hence slots by address.
fn hot() -> Option<&'static Mutex<Hot>> {
    static HOT: LazyLock<Option<Mutex<Hot>>> = LazyLock::new(|| {
        if !std::env::var("VICTORY_ARRANGE_HOT").is_ok_and(|v| v.trim() == "1") {
            return None;
        }
        let ranges = std::env::var("VICTORY_PORT_HOT_ONLY").map(|v| hot_ranges(&v)).unwrap_or_default();
        if ranges.is_empty() {
            tracing::warn!("VICTORY_ARRANGE_HOT=1 without ranges in VICTORY_PORT_HOT_ONLY: no page is given another slice");
            return None;
        }
        tracing::info!(
            ranges = ranges.iter().map(|(a, b)| format!("{a:#x}-{b:#x}")).collect::<Vec<_>>().join(","),
            "hot memory (VICTORY_ARRANGE_HOT=1): pages mapped into these ranges get slices of one run of their section, in address order"
        );
        Some(Mutex::new(Hot::new(&ranges)))
    });
    HOT.as_ref()
}

/// The ranges of a `VICTORY_PORT_HOT_ONLY` value, `[start, end)`, written
/// as `victory_gpu`'s `inplace::Only::parse` reads them; memory class names
/// are passed over, what is neither is said.
fn hot_ranges(value: &str) -> Vec<(usize, usize)> {
    const CLASSES: [&str; 6] = ["wc", "coherent", "noncoherent", "cpu-only", "gpu-ro", "unknown"];
    let hex = |v: &str| usize::from_str_radix(v.trim().trim_start_matches("0x").trim_start_matches("0X"), 16).ok();
    let mut ranges = Vec::new();
    for item in value.split(',').map(str::trim).filter(|i| !i.is_empty()) {
        if CLASSES.contains(&item) {
            continue;
        }
        let range = if let Some((a, mib)) = item.split_once('+') {
            hex(a).zip(mib.trim().parse::<usize>().ok()).map(|(a, m)| (a, a.saturating_add(m.saturating_mul(MIB))))
        } else if let Some((a, b)) = item.split_once('-') {
            hex(a).zip(hex(b))
        } else {
            None
        };
        match range {
            Some((a, b)) if a < b => ranges.push((a, b)),
            _ => tracing::warn!(item, "VICTORY_ARRANGE_HOT: neither a memory class nor a range in VICTORY_PORT_HOT_ONLY, left out"),
        }
    }
    ranges
}

/// [`hot`]'s ranges and what was done in each.
struct Hot {
    ranges: Vec<HotRange>,
}

struct HotRange {
    /// `[start, end)`, `start` down to a page.
    start: usize,
    end: usize,
    /// The run reserved in each section that gave the range a page: its
    /// first slice, or `None` where the section had no fresh run as long
    /// (not looked for again). The `Weak` keeps the address from naming
    /// another section.
    runs: Vec<(std::sync::Weak<Section>, Option<usize>)>,
    /// Slices given, runs reserved; pages left where they were because no
    /// run was found, because the page's slice or its place was not fresh.
    arranged: u64,
    reserved: u64,
    no_run: u64,
    not_fresh: u64,
    /// Events (all of the above but `reserved`) when last said.
    said: u64,
}

impl Hot {
    fn new(ranges: &[(usize, usize)]) -> Hot {
        Hot {
            ranges: ranges
                .iter()
                .map(|&(a, b)| HotRange {
                    start: a & !(PAGE - 1),
                    end: b,
                    runs: Vec::new(),
                    arranged: 0,
                    reserved: 0,
                    no_run: 0,
                    not_fresh: 0,
                    said: 0,
                })
                .collect(),
        }
    }

    /// Slices `(first, n)` of the runs reserved in `section`, any range.
    fn reserved_in(&self, section: &Arc<Section>) -> Vec<(usize, usize)> {
        let key = Arc::as_ptr(section);
        self.ranges
            .iter()
            .flat_map(|r| {
                let n = (r.end - r.start).div_ceil(PAGE);
                r.runs.iter().filter(move |(w, _)| w.as_ptr() == key).filter_map(move |(_, s)| s.map(|s| (s, n)))
            })
            .collect()
    }
}

impl HotRange {
    /// The info line: with `why`, or when the events doubled since.
    fn say(&mut self, why: &str) {
        let events = self.arranged + self.no_run + self.not_fresh;
        if why.is_empty() && events < (self.said * 2).max(1) {
            return;
        }
        self.said = events;
        tracing::info!(
            range = format_args!("{:#x}-{:#x}", self.start, self.end),
            arranged = self.arranged,
            runs = self.reserved,
            no_fresh_run = self.no_run,
            not_fresh = self.not_fresh,
            "hot memory (VICTORY_ARRANGE_HOT=1): pages given their place in the range's run{why}"
        );
    }
}

/// Whether `section`'s slice `index` is fresh: never mapped, never written
/// (no commit bit), so that it reads as zeros wherever it goes.
fn slice_fresh(section: &Section, index: usize) -> bool {
    section.committed[index / 64].load(Ordering::Acquire) >> (index % 64) & 1 == 0
}

/// The last run of `need` fresh slices of `section` outside the `(first,
/// n)` of `exclude`, from the section's end (the title hands its pages out
/// from the start, as far as runs tell: the last are the least likely to
/// be mapped by the time the range wants them). Its first slice.
// After monte-alt/vesper 1c8e01205a (`find_fresh_run`).
fn find_fresh_run(section: &Section, need: usize, exclude: &[(usize, usize)]) -> Option<usize> {
    if need == 0 || need > section.pages {
        return None;
    }
    let mut len = 0;
    for index in (0..section.pages).rev() {
        if slice_fresh(section, index) && !exclude.iter().any(|&(first, n)| first <= index && index < first + n) {
            len += 1;
            if len == need {
                return Some(index);
            }
        } else {
            len = 0;
        }
    }
    None
}

/// The page number that has `section`'s slice `index`, if one has: the
/// number it was first given, or the one [`Pages::moved`] says, each as far
/// as [`Pages::pages`] agrees.
fn slice_owner(table: &Pages, section: &Arc<Section>, index: usize) -> Option<usize> {
    let has = |number: usize| table.pages.get(&number).is_some_and(|s| Arc::ptr_eq(&s.section, section) && s.index == index);
    let first = section.first_page.load(Ordering::Relaxed);
    let natural = first + index * FRAMES;
    if first != 0 && has(natural) {
        return Some(natural);
    }
    table.moved.get(&(Arc::as_ptr(section) as usize, index)).copied().filter(|&n| has(n))
}

/// [`hot`]: [`arrange_hot`] for each (address, pages) about to be mapped.
/// Called under [`PHYSICAL`]'s lock.
fn hot_slots(calls: &[(usize, &[usize])]) {
    let Some(hot) = hot() else { return };
    let low: Vec<(usize, usize)> = if port_on() {
        LOW_RESERVATIONS.lock().unwrap_or_else(|e| e.into_inner()).clone()
    } else {
        Vec::new()
    };
    let mut hot = hot.lock().unwrap_or_else(|e| e.into_inner());
    let mut table = page_table_mut();
    for &(base, pages) in calls {
        arrange_hot(&mut table, &mut hot, base, pages, &low);
    }
}

/// Before `pages` are mapped at `base`: each page whose address lies in a
/// range of `hot` (and in none of `low`, the 32-bit heap to which
/// [`arrange`] gives its own order) is given, in its section, the slice at
/// the range's run start plus the address's offset in the range by pages,
/// the run reserved the first time the range has a page of that section.
/// The number that had that slice gets the page's former one. Only fresh
/// slices are exchanged (never mapped, never written), so which slice a
/// number names is not observable by the title; a page mapped already (the
/// same pages mapped again, at another address too) is not fresh and keeps
/// the slice it has, as does a page whose place has been mapped or written.
fn arrange_hot(table: &mut Pages, hot: &mut Hot, base: usize, pages: &[usize], low: &[(usize, usize)]) {
    // 32-bit graphics memory of renderer port 1 ([`arrange`]) has slices
    // from the first on, as many as its reservation's pages.
    let low_slices = low.iter().map(|r| r.1.div_ceil(PAGE)).max().unwrap_or(0);
    for (i, &number) in pages.iter().enumerate() {
        let at = base + i * PAGE;
        if low.iter().any(|&(a, len)| a <= at && at < a + len) {
            continue;
        }
        let Some(r) = hot.ranges.iter().position(|r| r.start <= at && at < r.end) else {
            continue;
        };
        let Some(Slice { section, index: have }) = table.pages.get(&number).cloned() else {
            continue;
        };
        let key = Arc::as_ptr(&section);
        let run = match hot.ranges[r].runs.iter().find(|(w, _)| w.as_ptr() == key) {
            Some(&(_, run)) => run,
            None => {
                let need = (hot.ranges[r].end - hot.ranges[r].start).div_ceil(PAGE);
                let mut exclude = hot.reserved_in(&section);
                if low_slices > 0 {
                    exclude.push((0, low_slices));
                }
                let run = find_fresh_run(&section, need, &exclude);
                let range = &mut hot.ranges[r];
                range.runs.push((Arc::downgrade(&section), run));
                match run {
                    Some(first) => {
                        range.reserved += 1;
                        range.say(&format!(": a run reserved, slices {first}.. of {}", section.pages));
                    }
                    None => range.say(&format!(": no run of {need} fresh slices in a section of {}", section.pages)),
                }
                run
            }
        };
        let range = &mut hot.ranges[r];
        let Some(first) = run else {
            range.no_run += 1;
            range.say("");
            continue;
        };
        let want = first + (at - range.start) / PAGE;
        if have == want {
            continue;
        }
        if want >= section.pages || !slice_fresh(&section, have) || !slice_fresh(&section, want) {
            range.not_fresh += 1;
            range.say("");
            continue;
        }
        let key = key as usize;
        if let Some(other) = slice_owner(table, &section, want) {
            if let Some(slice) = table.pages.get_mut(&other) {
                slice.index = have;
            }
            table.moved.insert((key, have), other);
        }
        if let Some(slice) = table.pages.get_mut(&number) {
            slice.index = want;
        }
        table.moved.insert((key, want), number);
        range.arranged += 1;
        range.say("");
    }
}

/// Maps `n` pages at `address`, in place of what is mapped there; null
/// `pages` unmaps. Returns `address`, or null if a page or the host fails.
pub extern "system" fn XMemMapPhysicalPages(
    address: *mut c_void,
    n: usize,
    pages: *const usize,
) -> *mut c_void {
    let base = address as usize;
    // In the private graphics heap ([`private_heap`], `VICTORY_HEAP_TWIN`):
    // its memory stays, the physical pages the title gives for it stay
    // unused.
    if in_private_heap(base, n.saturating_mul(PAGE)) {
        return address;
    }
    // Read before any lock is taken: a fault in title memory may wait for
    // the mapping call that holds them.
    // SAFETY: the title passes `n` page numbers, or null.
    let pages = (!pages.is_null()).then(|| unsafe { std::slice::from_raw_parts(pages, n) }.to_vec());
    let mut costed = Costed::begin(Some(n));
    let _called = victory_gpu::timeline::span("the title's XMemMapPhysicalPages");
    let _busy = Busy::begin();
    let mut physical = physical();
    if let Some(costed) = &mut costed {
        costed.waited = costed.started.elapsed().as_nanos() as u64;
    }
    // Under the lock of the mappings: two calls must not both find a slice
    // fresh and give it away before either maps (and so commits) it.
    // From monte-alt/vesper 2b850a4637.
    if let Some(pages) = &pages {
        if port_on() {
            arrange(base, pages);
        }
        hot_slots(&[(base, pages)]);
    }
    // From edsuuu/VI-BR-PORT d3fbbee60: the slices are looked up before
    // the unmapping, to pass the call over when they show already.
    let slices: Option<Vec<Option<Slice>>> = pages.as_ref().map(|pages| {
        let table = page_table();
        pages.iter().map(|page| table.pages.get(page).cloned()).collect()
    });
    if map_skip() && shows_already(&physical, base, n, slices.as_deref()) {
        MAP_SKIPPED.fetch_add(n as u64, Ordering::Relaxed);
        return address;
    }
    // Until the pages are mapped again: `unmap` takes whole views away and
    // maps what stays of them again, and a mapped view is a reservation
    // until it is committed. A read of title memory in place must not fall
    // into that gap (`victory_gpu::title_memory_remapping`). The gap is
    // said: reads in place of other memory go on beside it
    // (ProjectLeonida/mandy 8f54f8371).
    let touched = views_of(&physical, (0..n).map(|k| base + k * PAGE));
    let _changing = victory_gpu::title_memory_remapping_of(&touched);
    unmap(&mut physical, base, n * PAGE);
    let (Some(pages), Some(slices)) = (pages, slices) else {
        return address;
    };
    let mut i = 0;
    while i < n {
        let Some(first) = slices[i].clone() else {
            tracing::warn!(page = pages[i], "XMemMapPhysicalPages: unknown page");
            return std::ptr::null_mut();
        };
        // One view per run of consecutive slices of one section.
        let run = 1 + slices[i + 1..]
            .iter()
            .zip(1..)
            .take_while(|&(slice, k)| {
                slice.as_ref().is_some_and(|s| {
                    Arc::ptr_eq(&s.section, &first.section) && s.index == first.index + k
                })
            })
            .count();
        if !map(&mut physical, base + i * PAGE, run * PAGE, first) {
            return std::ptr::null_mut();
        }
        i += run;
    }
    address
}

/// One page at each address; null `pages`, or a page number 0, unmaps
/// (the title passes 0 for addresses to clear).
pub extern "system" fn XMemMapPhysicalPagesScatter(
    addresses: *const *mut c_void,
    n: usize,
    pages: *const usize,
) -> BOOL {
    if addresses.is_null() {
        return 0;
    }
    // All in the private graphics heap ([`private_heap`],
    // `VICTORY_HEAP_TWIN`): nothing to map. Some: page by page below, where
    // those are passed over.
    let mut some_private = false;
    if PRIVATE_HEAP[1].load(Ordering::Relaxed) != 0 {
        // SAFETY: the title passes `n` addresses.
        let private = (0..n).filter(|&i| in_private_heap(unsafe { *addresses.add(i) } as usize, PAGE)).count();
        if private == n {
            return 1;
        }
        some_private = private > 0;
    }
    lift_thread();
    if side_by_side() > 1 && n > 1 && !some_private {
        // Read before any lock is taken, as in `XMemMapPhysicalPages`.
        let wanted: Vec<(usize, usize)> = (0..n)
            // SAFETY: the title passes `n` addresses and, unless null, `n` pages.
            .map(|i| unsafe { (*addresses.add(i) as usize, if pages.is_null() { 0 } else { *pages.add(i) }) })
            .collect();
        if wanted.iter().all(|w| w.0 % PAGE == 0) {
            return scatter(&wanted).into();
        }
    }
    for i in 0..n {
        // SAFETY: the title passes `n` addresses and, unless null, `n` pages.
        let (address, page) = unsafe {
            (
                *addresses.add(i),
                if pages.is_null() || *pages.add(i) == 0 {
                    std::ptr::null()
                } else {
                    pages.add(i)
                },
            )
        };
        if XMemMapPhysicalPages(address, 1, page).is_null() {
            return 0;
        }
    }
    1
}

/// Maps the physical pages shown at `[from, from + len)` at `to` as well,
/// in place of what `to` shows; `from` 0 unmaps. The GPU's page-mapping
/// copies (`victory_gpu`, queue `CopyPageMappingsBatchX`):
/// the title maps pages into a pool view, then has the GPU map them into its tiled
/// heap. Page by page; false if a source page is not mapped physical memory.
pub fn map_alias(to: u64, from: u64, len: u64) -> bool {
    let (to, from, len) = (to as usize, from as usize, len as usize);
    let _costed = Costed::begin(None);
    let _busy = Busy::begin();
    let mut physical = physical();
    // From edsuuu/VI-BR-PORT d3fbbee60.
    if map_skip() && aliased_already(&physical, to, from, len) {
        MAP_SKIPPED.fetch_add(len.div_ceil(PAGE) as u64, Ordering::Relaxed);
        return true;
    }
    // As in `XMemMapPhysicalPages`: no read in place meets the gap. The gap
    // is said: reads in place of other memory go on beside it.
    let touched = views_of(&physical, (to..to + len).step_by(PAGE));
    let _changing = victory_gpu::title_memory_remapping_of(&touched);
    unmap(&mut physical, to, len);
    for k in (0..len).step_by(PAGE) {
        if from == 0 {
            break;
        }
        let at = from + k;
        let Some(slice) = physical.slice_at(at) else {
            return false;
        };
        if !map(&mut physical, to + k, PAGE, slice) {
            return false;
        }
    }
    true
}

/// [`map_alias`] of many ranges, in order.
pub fn map_aliases(ranges: &[(u64, u64, u64)]) -> bool {
    let _costed = Costed::begin(None);
    lift_thread();
    if side_by_side() <= 1 {
        return ranges.iter().all(|&(to, from, len)| map_alias(to, from, len));
    }
    // By the page: the address, and the one whose page it is to show.
    let pages: Vec<(usize, Option<usize>)> = ranges
        .iter()
        .flat_map(|&(to, from, len)| {
            (0..len as usize).step_by(PAGE).map(move |k| (to as usize + k, (from != 0).then_some(from as usize + k)))
        })
        .collect();
    if pages.iter().any(|p| p.0 % PAGE != 0 || p.1.is_some_and(|from| from % PAGE != 0)) {
        return ranges.iter().all(|&(to, from, len)| map_alias(to, from, len));
    }
    let mut ok = true;
    let mut at = 0;
    while at < pages.len() {
        let _busy = Busy::begin();
        let mut physical = physical();
        let mut ops: Vec<Op> = Vec::new();
        let mut touched = std::collections::HashSet::new();
        for &(to, from) in &pages[at..] {
            // A page the group changes already, or one it would be mapped
            // from: after it.
            if ops.len() == GROUP || touched.contains(&to) || from.is_some_and(|from| touched.contains(&from)) {
                break;
            }
            let slice = from.map(|from| physical.slice_at(from));
            ok &= !matches!(slice, Some(None));
            touched.insert(to);
            ops.push(Op::new(to, slice.flatten()));
            at += 1;
        }
        // The gap is said (ProjectLeonida/mandy 8f54f8371).
        let touched = views_of(&physical, ops.iter().map(|op| op.at));
        let _changing = victory_gpu::title_memory_remapping_of(&touched);
        ok &= change(&mut physical, ops);
    }
    ok
}

/// Maps (page number not 0) or unmaps each address; false if a page is not
/// the title's or the host refuses one.
fn scatter(wanted: &[(usize, usize)]) -> bool {
    let mut ok = true;
    let mut at = 0;
    while at < wanted.len() {
        let _busy = Busy::begin();
        let mut costed = Costed::begin(None);
        let mut ops: Vec<Op> = Vec::new();
        let mut physical = physical();
        if let Some(costed) = &mut costed {
            costed.waited = costed.started.elapsed().as_nanos() as u64;
        }
        // Under the lock of the mappings, as in `XMemMapPhysicalPages`: the
        // group's pages (some may go in the next group: they keep their
        // slices until mapped all the same).
        if hot().is_some() {
            let group: Vec<(usize, [usize; 1])> =
                wanted[at..].iter().take(GROUP).filter(|w| w.1 != 0).map(|&(to, page)| (to, [page])).collect();
            let calls: Vec<(usize, &[usize])> = group.iter().map(|(to, page)| (*to, &page[..])).collect();
            hot_slots(&calls);
        }
        {
            let table = page_table();
            let mut touched = std::collections::HashSet::new();
            for &(to, page) in &wanted[at..] {
                if ops.len() == GROUP || !touched.insert(to) {
                    break;
                }
                let slice = table.pages.get(&page).cloned();
                if page != 0 && slice.is_none() {
                    tracing::warn!(page, "XMemMapPhysicalPagesScatter: unknown page");
                    ok = false;
                }
                ops.push(Op::new(to, slice));
                at += 1;
            }
        }
        if let Some(costed) = &mut costed {
            costed.pages = Some(ops.len());
        }
        // The gap is said (ProjectLeonida/mandy 8f54f8371).
        let touched = views_of(&physical, ops.iter().map(|op| op.at));
        let _changing = victory_gpu::title_memory_remapping_of(&touched);
        ok &= change(&mut physical, ops);
    }
    ok
}

/// Pages changed under the locks at once.
const GROUP: usize = 64;

/// What changing the mapping of the pages at `pages` may take away for its
/// moment (first byte, past the last): each page, and the whole of the view
/// it lies in ([`unmap`] unmaps a view to take a page out of it and maps the
/// rest again). From ProjectLeonida/mandy 8f54f8371.
fn views_of(physical: &Physical, pages: impl Iterator<Item = usize>) -> Vec<(usize, usize)> {
    pages
        .map(|at| {
            let view = physical.views.range(..=at).next_back().filter(|(base, (size, _))| at < **base + *size);
            match view {
                Some((base, (size, _))) => (*base, (*base + *size).max(at + PAGE)),
                None => (at, at + PAGE),
            }
        })
        .collect()
}

/// Whether every mapping call passes over pages that show already what it
/// asks of them, and an unmapping where nothing is mapped
/// (`VICTORY_MAP_SKIP=1`; off unless set: they are unmapped and mapped
/// again, as before). From edsuuu/VI-BR-PORT d3fbbee60 (its
/// `VICTORY_MAP_SAME` paths and stall-line count have no counterpart here;
/// the pages passed over are counted in [`MAP_SKIPPED`]).
///
/// The launcher maps with one thread (`VICTORY_MAP_THREADS=1`): every page
/// of the title's scatter and of the GPU's page-mapping copies is a call of
/// its own (the title maps each page it streams twice, into its CPU view of
/// the tiled heap by the scatter and into the GPU's through the pool by the
/// copies). Each takes the views' lock and the change of mapping alone,
/// which waits for the reads of title memory in place under way; tells the
/// GPU side twice, each time taking the guards' lock alone behind the
/// title's write faults and the refreshes that hold it shared; and makes two
/// to four host calls that queue for the process's address-space lock behind
/// every protection change of the guards. In the city that came to calls of
/// 15 to 70 ms, and 1.5 s once, while the frame waited for them (the stall
/// line: the title's mapping calls of the longest frames about equal to "the
/// rest" of them). A page that shows its slice already needs none of it: the
/// bytes are the same, and the guards on them stay right, where mapping
/// again would make them read-write and their copies look at them again.
fn map_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(test)]
    if MAP_SKIP_IN_TESTS.get() {
        return true;
    }
    *ON.get_or_init(|| std::env::var_os("VICTORY_MAP_SKIP").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// Turns [`map_skip`] on for this thread's calls, whatever the
    /// environment says.
    static MAP_SKIP_IN_TESTS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether `[base, base + n pages)` shows already what a mapping call asks
/// of it: each page the slice named for it (`slices`, by the page table;
/// one not known is not), or, for an unmapping (`None`), nothing at all.
fn shows_already(physical: &Physical, base: usize, n: usize, slices: Option<&[Option<Slice>]>) -> bool {
    match slices {
        None => !physical.shows_any(base, n * PAGE),
        Some(slices) => slices.iter().enumerate().all(|(k, want)| {
            want.as_ref().is_some_and(|want| physical.slice_at(base + k * PAGE).is_some_and(|have| have.same_as(want)))
        }),
    }
}

/// Whether `[to, to + len)` shows already what [`map_alias`] would map
/// there: page by page what `[from, from + len)` shows, or, with `from` 0,
/// nothing at all. A source page not mapped is not passed over (the call
/// fails there, as before).
fn aliased_already(physical: &Physical, to: usize, from: usize, len: usize) -> bool {
    if from == 0 {
        return !physical.shows_any(to, len);
    }
    (0..len).step_by(PAGE).all(|k| match (physical.slice_at(from + k), physical.slice_at(to + k)) {
        (Some(want), Some(have)) => have.same_as(&want),
        _ => false,
    })
}

/// Pages passed over by [`map_skip`] since the start.
pub(crate) static MAP_SKIPPED: AtomicU64 = AtomicU64::new(0);

/// How many threads map a group of pages side by side (`VICTORY_MAP_THREADS`;
/// 8 unless set; 1: the caller alone, a page after the other; `auto`: 1 while
/// mapping takes little of the time, [`WIDE`] while the title streams as fast
/// as its pages are mapped, [`Busy`]).
///
/// shortcut: `auto` is not the default. The intro's diner was there in time
/// with it (one run, textures-d3), but in the dorm, where each call takes 0.3
/// ms of something that only one at a time gets (until a step of the mission,
/// after which it takes 0.01), 16 threads map no more pages than one, and the
/// groups hold the mapping lock: 260 ms a frame against 125 (textures-d4, -d2).
///
/// Mapping and unmapping a view wait for a lock that every protection change
/// of a view takes too, and our guards make 100,000 of those a second, from
/// many threads, in the world: 0.2 to 4 ms a page. One thread stands in that
/// queue once at a time. In a bench (60,000 views, five threads changing
/// protections) one thread mapped 1,500 pages a second, eight 30,000.
fn side_by_side() -> usize {
    // Diagnostics: 1 and 8 by turns.
    #[cfg(all(windows, feature = "diagnostics"))]
    if let Some(on) = victory_gpu::switched("VICTORY_MAP_THREADS") {
        return if on { 8 } else { 1 };
    }
    match asked_threads() {
        Some(n) => n,
        None if BUSY.2.load(Ordering::Relaxed) => WIDE,
        None => 1,
    }
}

/// Threads while the title streams fast: they stand in the host's queue side
/// by side, each for a millisecond or two a page in the world's first seconds.
const WIDE: usize = 16;

/// `VICTORY_MAP_THREADS` as a number; `None`: by how much there is to map.
fn asked_threads() -> Option<usize> {
    static ASKED: LazyLock<Option<usize>> = LazyLock::new(|| {
        match std::env::var("VICTORY_MAP_THREADS") {
            Ok(v) if v.trim() == "auto" => None,
            v => Some(v.ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8).clamp(1, 32)),
        }
    });
    *ASKED
}

/// Of the window under way: when it began, the nanoseconds spent mapping in
/// it; and whether the last one was busy.
static BUSY: (Mutex<Option<std::time::Instant>>, AtomicU64, std::sync::atomic::AtomicBool) =
    (Mutex::new(None), AtomicU64::new(0), std::sync::atomic::AtomicBool::new(false));

/// Counts the time a mapping call of the title's takes, as long as it lives.
/// More than a quarter of a window, and the calls are what loading waits for
/// (one thread of the title's makes them); less than a twentieth, they are
/// not any more.
struct Busy(std::time::Instant);

impl Busy {
    fn begin() -> Busy {
        Busy(std::time::Instant::now())
    }
}

/// Whether mapping is busy after a window of `window` with `spent` in it.
fn busy_after(was: bool, spent: std::time::Duration, window: std::time::Duration) -> bool {
    spent * if was { 20 } else { 4 } > window
}

impl Drop for Busy {
    fn drop(&mut self) {
        const WINDOW: std::time::Duration = std::time::Duration::from_millis(250);
        let now = std::time::Instant::now();
        if sections::stats_on() {
            sections::mapped((now - self.0).as_nanos() as u64);
        }
        let all = BUSY.1.fetch_add((now - self.0).as_nanos() as u64, Ordering::Relaxed) + (now - self.0).as_nanos() as u64;
        let mut began = BUSY.0.lock().unwrap_or_else(|e| e.into_inner());
        let window = now - *began.get_or_insert(self.0);
        if window < WINDOW {
            return;
        }
        *began = Some(now);
        BUSY.1.store(0, Ordering::Relaxed);
        let was = BUSY.2.load(Ordering::Relaxed);
        let is = busy_after(was, std::time::Duration::from_nanos(all), window);
        if was != is {
            BUSY.2.store(is, Ordering::Relaxed);
            static SAID: AtomicU64 = AtomicU64::new(0);
            if asked_threads().is_none() && SAID.fetch_add(1, Ordering::Relaxed) < 200 {
                tracing::info!(
                    "title pages are mapped by {} (VICTORY_MAP_THREADS): {:.0} ms of the last {:.0} ms went into mapping calls",
                    if is { "several threads" } else { "the caller alone" },
                    all as f64 / 1e6,
                    window.as_secs_f64() * 1e3
                );
            }
        }
    }
}

/// A page of address space to unmap and, with a slice, map anew.
struct Op {
    at: usize,
    slice: Option<Slice>,
    /// A view of this page alone is there, to be unmapped.
    had: bool,
    /// The placeholder is the page's own (or will be, after the unmapping).
    own: bool,
}

impl Op {
    fn new(at: usize, slice: Option<Slice>) -> Op {
        Op { at, slice, had: false, own: false }
    }

    /// The system calls; whether the host did as asked.
    fn run(&self) -> bool {
        if self.had {
            // SAFETY: a view we mapped; it becomes a placeholder again.
            let gone = counted(Call::Unmap, || unsafe {
                UnmapViewOfFile2(
                    GetCurrentProcess(),
                    MEMORY_MAPPED_VIEW_ADDRESS { Value: self.at as *mut c_void },
                    MEM_PRESERVE_PLACEHOLDER,
                )
            });
            if gone == 0 {
                return false;
            }
        }
        let Some(slice) = &self.slice else {
            return true;
        };
        show(self.at, PAGE, slice, self.own, true)
    }
}

/// Does `ops`, each of another page, side by side: first what is noted of
/// the pages goes, then the system calls, then what is there now is noted.
/// With [`PHYSICAL`] and the change of mapping (`title_memory_remapping`)
/// held.
fn change(physical: &mut Physical, mut ops: Vec<Op>) -> bool {
    for op in &mut ops {
        let there = physical
            .views
            .range(..=op.at)
            .next_back()
            .filter(|(base, view)| op.at < **base + view.0)
            .map(|(base, view)| (*base, view.0));
        match there {
            Some((base, PAGE)) if base == op.at => {
                if let Some((size, slice)) = physical.views.remove(&op.at) {
                    shown_mut().forget(op.at, size, &slice);
                    if sections::stats_on() {
                        sections::viewed(&slice.section, false);
                    }
                }
                victory_gpu::title_memory_unmapping(op.at, PAGE);
                physical.holes.remove(&op.at);
                (op.had, op.own) = (true, lean());
            }
            // Part of a larger view.
            Some(_) => {
                unmap(physical, op.at, PAGE);
            }
            None => {}
        }
        if op.had {
            continue;
        }
        op.own = physical.holes.remove(&op.at) == Some(PAGE) && lean();
        if op.slice.is_some() && !op.own {
            // Cut out of a larger placeholder here, not side by side: a
            // thread that maps a piece while others cut the same one can
            // fail.
            split(op.at, PAGE);
            op.own = true;
        }
    }
    let done = pool::all(ops);
    let mut ok = true;
    for (op, done) in done {
        match op.slice {
            Some(slice) if done => {
                // As in `map`.
                shown_mut().note(op.at, PAGE, &slice);
                victory_gpu::title_memory_remapped(op.at, PAGE);
                victory_gpu::title_memory_view(op.at, PAGE, slice.section.handle as usize, (slice.index * PAGE) as u64);
                if sections::stats_on() {
                    sections::viewed(&slice.section, true);
                }
                if let Some((_, was)) = physical.views.insert(op.at, (PAGE, slice))
                    && sections::stats_on()
                {
                    sections::viewed(&was.section, false);
                }
            }
            None if op.had && done => {
                physical.holes.insert(op.at, PAGE);
            }
            _ => ok &= done,
        }
    }
    ok
}

/// The threads that do the system calls of [`change`].
mod pool {
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex, OnceLock};

    use super::{Op, side_by_side};

    struct Batch {
        ops: Vec<(Op, AtomicBool)>,
        next: AtomicUsize,
        /// Ops not done yet.
        left: AtomicUsize,
        over: (Mutex<bool>, Condvar),
    }

    impl Batch {
        /// Does ops until none is left to begin.
        fn work(&self) {
            loop {
                let i = self.next.fetch_add(1, Ordering::Relaxed);
                let Some((op, done)) = self.ops.get(i) else {
                    return;
                };
                done.store(op.run(), Ordering::Release);
                if self.left.fetch_sub(1, Ordering::AcqRel) == 1 {
                    *self.over.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
                    self.over.1.notify_all();
                }
            }
        }
    }

    struct Pool {
        batches: Mutex<VecDeque<Arc<Batch>>>,
        more: Condvar,
    }

    fn pool() -> &'static Pool {
        static POOL: OnceLock<Pool> = OnceLock::new();
        static STARTED: std::sync::Once = std::sync::Once::new();
        let pool = POOL.get_or_init(|| Pool { batches: Mutex::default(), more: Condvar::new() });
        STARTED.call_once(|| {
            let started = (1..super::asked_threads().unwrap_or(super::WIDE).max(side_by_side()))
                .filter(|i| std::thread::Builder::new().name(format!("mapping {i}")).spawn(|| serve(pool)).is_ok())
                .count();
            tracing::info!(started, "threads that map pages side by side (VICTORY_MAP_THREADS=1: none)");
        });
        pool
    }

    fn serve(pool: &Pool) {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
        };
        // SAFETY: a plain call on our own thread.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
        let mut batches = pool.batches.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let Some(batch) = batches.front().cloned() else {
                batches = pool.more.wait(batches).unwrap_or_else(|e| e.into_inner());
                continue;
            };
            if batch.next.load(Ordering::Relaxed) >= batch.ops.len() {
                // All begun: nobody needs to see it any more.
                if batches.front().is_some_and(|b| Arc::ptr_eq(b, &batch)) {
                    batches.pop_front();
                }
                continue;
            }
            drop(batches);
            batch.work();
            batches = pool.batches.lock().unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Runs `ops`; each with whether the host did it.
    pub(super) fn all(ops: Vec<Op>) -> Vec<(Op, bool)> {
        // Waking the others takes longer than a few quick calls.
        if ops.len() < 3 {
            return ops
                .into_iter()
                .map(|op| {
                    let done = op.run();
                    (op, done)
                })
                .collect();
        }
        let n = ops.len();
        let batch = Arc::new(Batch {
            ops: ops.into_iter().map(|op| (op, AtomicBool::new(false))).collect(),
            next: AtomicUsize::new(0),
            left: AtomicUsize::new(n),
            over: Default::default(),
        });
        let pool = pool();
        pool.batches.lock().unwrap_or_else(|e| e.into_inner()).push_back(batch.clone());
        if n > side_by_side() {
            pool.more.notify_all();
        } else {
            (1..n).for_each(|_| pool.more.notify_one());
        }
        batch.work();
        let mut over = batch.over.0.lock().unwrap_or_else(|e| e.into_inner());
        while !*over {
            over = batch.over.1.wait(over).unwrap_or_else(|e| e.into_inner());
        }
        drop(over);
        // No worker changes it any more (one may still hold it for a moment).
        batch
            .ops
            .iter()
            .map(|(op, done)| {
                let op = Op { at: op.at, slice: op.slice.clone(), had: op.had, own: op.own };
                (op, done.load(Ordering::Acquire))
            })
            .collect()
    }
}

/// Maps `slice` and the slices after it over `[base, base + len)`: one
/// placeholder, or several that follow on. A view takes the place of
/// exactly one placeholder, and pages mapped one by one before left one
/// each: the host refused the run over them and the title got null. Those
/// are joined first (`MEM_COALESCE_PLACEHOLDERS`); where the host will not
/// join them (several reservations), the run goes in a page at a time.
/// Needed with sections of a few MiB ([`section_pages`]): a run over a
/// section's end is two views, which leave two placeholders, and the next
/// run there may lie inside one section.
// From ProjectLeonida/mandy acb39ee5c (there from Op-lite/OP-lite e5e7120).
fn map(physical: &mut Physical, base: usize, len: usize, slice: Slice) -> bool {
    let own = physical.holes.remove(&base) == Some(len) && lean();
    if show(base, len, &slice, own, len <= PAGE) {
        note_view(physical, base, len, slice);
        return true;
    }
    if len <= PAGE {
        return false;
    }
    const MEM_COALESCE_PLACEHOLDERS: u32 = 1;
    static JOINED: AtomicU64 = AtomicU64::new(0);
    if JOINED.fetch_add(1, Ordering::Relaxed) < 4 {
        tracing::info!(
            address = format_args!("{base:#x}"),
            pages = len / PAGE,
            "a run of physical pages did not fit one placeholder: those under it are joined first"
        );
    }
    // The run's ends cut out of what holds them, then all between joined.
    split(base, PAGE);
    split(base + len - PAGE, PAGE);
    // SAFETY: acts only on placeholders (it fails where a view is mapped).
    unsafe { VirtualFree(base as *mut c_void, len, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) };
    // Whichever of them were views' own are one placeholder now.
    for at in (base..base + len).step_by(PAGE) {
        physical.holes.remove(&at);
    }
    if show(base, len, &slice, false, false) {
        note_view(physical, base, len, slice);
        return true;
    }
    for k in (0..len).step_by(PAGE) {
        let page = Slice { index: slice.index + k / PAGE, section: slice.section.clone() };
        if !show(base + k, PAGE, &page, false, true) {
            unmap(physical, base, k);
            return false;
        }
        note_view(physical, base + k, PAGE, page);
    }
    true
}

/// What follows a view's mapping ([`map`]): it is noted, and told.
fn note_view(physical: &mut Physical, base: usize, len: usize, slice: Slice) {
    // Noted before the GPU side is told: bytes DirectStorage put in earlier,
    // without notice at these addresses ([`pages_written`]), are there by
    // the time the copies of them go.
    shown_mut().note(base, len, &slice);
    // New contents, read-write: the GPU side's copies no longer guard it.
    victory_gpu::title_memory_remapped(base, len);
    // What the range shows now, for the GPU side's in-place census.
    victory_gpu::title_memory_view(base, len, slice.section.handle as usize, (slice.index * PAGE) as u64);
    if sections::stats_on() {
        sections::viewed(&slice.section, true);
    }
    if let Some((_, was)) = physical.views.insert(base, (len, slice))
        && sections::stats_on()
    {
        sections::viewed(&was.section, false);
    }
}

/// Cuts `[base, base + len)` out of the placeholder it is in (which fails
/// harmlessly when the range is the whole placeholder).
fn split(base: usize, len: usize) {
    // SAFETY: acts only on a placeholder.
    counted(Call::Split, || unsafe {
        VirtualFree(
            base as *mut c_void,
            len,
            MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
        )
    });
}

/// The system calls of [`map`]; `own`: the placeholder at `base` is `len`
/// long already; `loud`: a refusal is said (not where the caller tries
/// another way).
fn show(base: usize, len: usize, slice: &Slice, own: bool, loud: bool) -> bool {
    let map_view = || {
        // SAFETY: maps the section over a placeholder; acts only on one.
        counted(Call::Map, || unsafe {
            MapViewOfFile3(
                slice.section.handle,
                GetCurrentProcess(),
                base as *const c_void,
                (slice.index * PAGE) as u64,
                len,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        })
    };
    let mut view = if own { map_view() } else { MEMORY_MAPPED_VIEW_ADDRESS { Value: std::ptr::null_mut() } };
    if view.Value as usize != base {
        split(base, len);
        view = map_view();
    }
    if view.Value as usize != base {
        if loud {
            tracing::warn!(
                address = format_args!("{base:#x}"),
                len,
                error = %std::io::Error::last_os_error(),
                "mapping physical pages failed (not a placeholder?)"
            );
        }
        return false;
    }
    if !slice.section.commit_shown(slice.index, base, len) {
        // SAFETY: the view just mapped, back to a placeholder.
        unsafe { UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER) };
        return false;
    }
    true
}

/// Commits the section pages a view shows (once per page, whichever view).
fn commit(base: usize, len: usize) -> bool {
    if on_wine() {
        return true; // sections are committed whole there
    }
    // SAFETY: `[base, base + len)` is a view of a reserved section.
    if !unsafe { VirtualAlloc(base as *const c_void, len, MEM_COMMIT, PAGE_READWRITE) }.is_null() {
        return true;
    }
    // From trustno1 b03c8817d: at the commit limit (16 GB systems streaming
    // core_restofworld.rpf), the title would get a null and fault on it a
    // couple of seconds later. Let go of the spare upload scratch chunks first
    // (committed memory Windows can hand out again) and retry once.
    // `VICTORY_COMMIT_RETRY=0` reports the refusal at once, as before.
    static RETRY: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("VICTORY_COMMIT_RETRY").is_none_or(|v| v != "0"));
    if *RETRY {
        let error = std::io::Error::last_os_error();
        let freed = victory_gpu::trim_spare_chunks();
        // SAFETY: as above.
        if freed > 0 && !unsafe { VirtualAlloc(base as *const c_void, len, MEM_COMMIT, PAGE_READWRITE) }.is_null() {
            static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !LOGGED.swap(true, Ordering::Relaxed) {
                tracing::info!(freed_mb = freed >> 20, "physical pages committed after the spare scratch was freed");
            }
            return true;
        }
        if freed == 0 {
            commit_refused(len, "physical pages", error);
            return false;
        }
    }
    commit_refused(len, "physical pages", std::io::Error::last_os_error());
    false
}

/// Reports memory the host would not give: at the Windows commit limit to
/// `crashes.log`, since the title usually faults soon after on the null it
/// gets; otherwise as a warning.
fn commit_refused(len: usize, what: &str, error: std::io::Error) {
    if error.raw_os_error() == Some(ERROR_COMMITMENT_LIMIT as i32) {
        let mut info = PERFORMANCE_INFORMATION {
            cb: size_of::<PERFORMANCE_INFORMATION>() as u32,
            ..Default::default()
        };
        // SAFETY: the buffer and size describe a writable PERFORMANCE_INFORMATION.
        let queried = unsafe { K32GetPerformanceInfo(&mut info, info.cb) } != 0;
        victory_loader::log_crash(&commit_limit_message(
            len,
            what,
            &error,
            queried.then_some(&info),
        ));
    } else {
        tracing::warn!(len, %error, "committing {what} failed");
    }
}

fn commit_limit_message(
    len: usize,
    what: &str,
    error: &std::io::Error,
    info: Option<&PERFORMANCE_INFORMATION>,
) -> String {
    let mut message = format!(
        "VIctory: Windows commit limit reached while committing {len} bytes of {what}: {error}.\n"
    );
    if let Some(info) = info {
        use std::fmt::Write;

        let committed = info.CommitTotal * info.PageSize / MIB;
        let limit = info.CommitLimit * info.PageSize / MIB;
        let _ = writeln!(
            message,
            "System commit: {committed} MiB of {limit} MiB in use."
        );
    }
    message.push_str(
        "Close other applications or increase the Windows paging file size, then retry.\n",
    );
    message
}

/// Returns `[base, base + len)` to placeholders; views reaching past it
/// are mapped again outside it.
fn unmap(physical: &mut Physical, base: usize, len: usize) {
    // No bytes: no view to return. The search below would still find the
    // view holding `base` and cut it in two there, and its range of views
    // starting inside would run backwards (which `BTreeMap` panics on).
    if len == 0 {
        return;
    }
    let end = base + len;
    // Views do not overlap: the one holding `base`, then those starting
    // inside (the GPU's page mappings make one view per page).
    let first = physical
        .views
        .range(..=base)
        .next_back()
        .filter(|(at, (size, _))| *at + size > base)
        .map(|(at, _)| *at);
    let hit: Vec<usize> = first
        .into_iter()
        .chain(physical.views.range(base + 1..end).map(|(at, _)| *at))
        .collect();
    for at in hit {
        let Some((size, slice)) = physical.views.remove(&at) else {
            continue;
        };
        if sections::stats_on() {
            sections::viewed(&slice.section, false);
        }
        shown_mut().forget(at, size, &slice);
        if at < base || at + size > end {
            // Parts of it stay, and are mapped again below.
            victory_gpu::title_memory_splitting(at, size);
        }
        victory_gpu::title_memory_unmapping(at, size);
        // SAFETY: a view we mapped; it becomes a placeholder again.
        let gone = counted(Call::Unmap, || unsafe {
            UnmapViewOfFile2(
                GetCurrentProcess(),
                MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: at as *mut c_void,
                },
                MEM_PRESERVE_PLACEHOLDER,
            )
        });
        if gone != 0 && at >= base && at + size <= end {
            physical.holes.insert(at, size);
        }
        if at < base {
            map(physical, at, base - at, slice.clone());
        }
        if at + size > end {
            let index = slice.index + (end - at) / PAGE;
            map(physical, end, at + size - end, Slice { index, ..slice });
        }
    }
}

/// The oldest layout we know; newer titles pass other flag values (Minecraft
/// 0x20000001) and read the same leading fields.
#[repr(C)]
#[derive(Debug, Default)]
pub struct WorkingSet {
    pub title_limit: usize,
    pub title_used: usize,
    pub tools_limit: usize,
    pub tools_used: usize,
    pub stack_used: u32,
    pub physical_pages: u32,
    pub gpu_optimal_limit: usize,
    pub gpu_optimal_used: usize,
    pub tools_gpu_optimal_limit: usize,
    pub tools_gpu_optimal_used: usize,
    pub kernel_pool_used: u32,
    pub kernel_pool_limit: u32,
}

/// The title's budget and our process's commit as what it uses. No tools
/// memory: a retail console.
// shortcut: all fields are filled whatever the flags ask for, and use is
// not split by bandwidth class (GPU-optimal use reads 0); track
// allocations per class if a title budgets from that field.
pub extern "system" fn XMemGetWorkingSetStatistics(_which: u32, out: *mut WorkingSet) -> BOOL {
    if out.is_null() {
        return 0;
    }
    let mut counters = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
    let (gpu_optimal, standard) = victory_gpu::console::current().title_memory();
    let title_limit = gpu_optimal + standard - TRANSFERRED.load(Ordering::Relaxed);
    // What the title is told it uses (`VICTORY_TITLE_MEMORY`, [`told`]):
    // unset, the process's commit, as before.
    let process = counters.PagefileUsage;
    let private_heap = PRIVATE_HEAP[1].load(Ordering::Relaxed).saturating_sub(PRIVATE_HEAP[0].load(Ordering::Relaxed));
    let (title_used, own) = told::told(process, title_limit, private_heap);
    let stats = WorkingSet {
        title_limit,
        title_used,
        gpu_optimal_limit: gpu_optimal,
        ..Default::default()
    };
    told::say(_which, title_limit, title_used, own, process);
    // What the title is told, logged at the first asking and at every
    // 1,024th: "used" is all the process has committed, the layer's own
    // memory and the card's included (27 GB in run 60's gameplay against a
    // limit of 13.5 GB). A title that budgets its streaming from these two
    // figures believes it is far over its limit (`VICTORY_TITLE_MEMORY=title`
    // tells it its own memory, `cap` the commit held to 85 % of the limit;
    // the line of [`told::say`], once a minute, shows what it was told).
    static ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let asked = ASKED.fetch_add(1, Ordering::Relaxed);
    if asked.is_multiple_of(1024) {
        tracing::info!(
            asked = asked + 1,
            which = _which,
            limit_mb = stats.title_limit >> 20,
            used_mb = stats.title_used >> 20,
            "the title asks how much memory it uses"
        );
    }
    // SAFETY: checked non-null; the title passes room for the structure.
    unsafe { out.write(stats) };
    1
}

/// Hands title memory (standard, in 2 MiB pages) to the system. The other
/// transfers involve tools memory, which a retail console has none of.
pub extern "system" fn XMemTransferMemory(kind: u32, size: usize) -> BOOL {
    const TITLE_TO_SYSTEM: u32 = 0;
    tracing::info!(kind, size, "XMemTransferMemory");
    if size == 0 {
        return 1;
    }
    let Some(size) = size.checked_next_multiple_of(2 * MIB) else {
        return 0;
    };
    let standard = victory_gpu::console::current().title_memory().1;
    let moved = kind == TITLE_TO_SYSTEM
        && TRANSFERRED
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |t| {
                t.checked_add(size).filter(|&t| t <= standard)
            })
            .is_ok();
    moved.into()
}

/// The title's own `VirtualFree`. What the GPU side noted of the memory goes
/// first: the address may be other memory's the moment it is free.
extern "system" fn title_virtual_free(address: *mut c_void, size: usize, kind: u32) -> BOOL {
    const MEM_COALESCE_PLACEHOLDERS: u32 = 1;
    // The title splitting or joining its graphics heap where it is private
    // memory ([`private_heap`], `VICTORY_HEAP_TWIN`): nothing to split.
    if kind & (MEM_PRESERVE_PLACEHOLDER | MEM_COALESCE_PLACEHOLDERS) != 0 && in_private_heap(address as usize, size) {
        return 1;
    }
    // Splitting and joining placeholders changes nothing they show.
    if kind & (MEM_PRESERVE_PLACEHOLDER | MEM_COALESCE_PLACEHOLDERS) == 0 {
        victory_gpu::title_memory_freed(address as usize, size);
    }
    // SAFETY: the title's own arguments.
    let free = || unsafe { VirtualFree(address, size, kind) };
    // (A reservation released is forgotten, if the title is told its own
    // memory: `VICTORY_TITLE_MEMORY=title`.)
    let ok = if kind & MEM_RELEASE != 0 {
        let mut ok = 0;
        told::release(address as usize, || {
            ok = free();
            ok != 0
        });
        ok
    } else {
        free()
    };
    // (What a look found there while it went is forgotten too:
    // `VICTORY_COMMITTED_CACHE`.)
    if kind & (MEM_PRESERVE_PLACEHOLDER | MEM_COALESCE_PLACEHOLDERS) == 0 {
        victory_gpu::title_memory_freed_after(address as usize, size);
    }
    // Joined placeholders are empty again: no GPU protection is left.
    if ok != 0
        && kind & MEM_COALESCE_PLACEHOLDERS != 0
        && let Some((page_at, page_size)) = page_aligned_range(address as usize, size)
    {
        victory_gpu::title_memory_gpu_writable(page_at, page_size);
    }
    ok
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "xmem",
        dlls: &["xmem.dll", "kernel32.dll", "kernelbase.dll", "api-ms-win-core-memory-*"],
        exports: vec![
            crate::HleExport { name: "VirtualFree", address: title_virtual_free as *const () as usize },
            hle_export!(XMemAlloc),
            hle_export!(XMemFree),
            hle_export!(XMemAllocDefault),
            hle_export!(XMemFreeDefault),
            hle_export!(XMemIsToolsMemAvailable),
            hle_export!(XMemAllocatePhysicalPages),
            hle_export!(XMemFreePhysicalPages),
            hle_export!(XMemMapPhysicalPages),
            hle_export!(XMemMapPhysicalPagesScatter),
            hle_export!(XMemVirtualAlloc),
            hle_export!(XMemVirtualQuery),
            hle_export!(XMemGetWorkingSetStatistics),
            hle_export!(XMemTransferMemory),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn query(address: *const c_void) -> BasicInformation {
        // SAFETY: plain data; zero is a valid value.
        let mut info: BasicInformation = unsafe { std::mem::zeroed() };
        // SAFETY: a pseudo handle needs no closing.
        let process = unsafe { GetCurrentProcess() };
        assert_eq!(XMemVirtualQuery(process, address, &mut info), 1);
        info
    }

    /// The first free region that holds the size from an aligned start, in
    /// the window: taken regions and gaps too small are passed over, the
    /// start is aligned up, and nothing past the window's end is used.
    #[test]
    fn our_own_search_takes_the_first_aligned_room_in_the_window() {
        const M2: usize = 2 << 20;
        let regions = [
            (0x1_0000_0000, 0x1000_0000, false), // taken
            (0x1_1000_0000, 0x10_0000, true),    // 1 MiB free: too small
            (0x1_1010_0000, 0x1000_0000, false), // taken
            (0x1_2010_0000, 0x4000_0000, true),  // 1 GiB free, not 2 MiB aligned
        ];
        let fit = |from, highest, size, align| first_fit(regions, from, highest, size, align);
        // 64 KiB (or no alignment asked): the second free region, at its start.
        assert_eq!(fit(0x1_0000_0000, usize::MAX, 0x2000_0000, PAGE), Some(0x1_2010_0000));
        assert_eq!(fit(0x1_0000_0000, usize::MAX, 0x2000_0000, 0), Some(0x1_2010_0000));
        // 2 MiB: its start rounded up.
        assert_eq!(fit(0x1_0000_0000, usize::MAX, 0x2000_0000, M2), Some(0x1_2020_0000));
        // The 1 MiB gap holds 512 KiB.
        assert_eq!(fit(0x1_0000_0000, usize::MAX, 0x8_0000, PAGE), Some(0x1_1000_0000));
        // Bigger than any free region: nothing.
        assert_eq!(fit(0x1_0000_0000, usize::MAX, 0x8000_0000, PAGE), None);
        // A window that ends inside the free region: only what fits before its end.
        assert_eq!(fit(0x1_0000_0000, 0x1_2010_0000 + 0x2000_0000 - 1, 0x2000_0000, PAGE), Some(0x1_2010_0000));
        assert_eq!(fit(0x1_0000_0000, 0x1_2010_0000 + 0x1000_0000 - 1, 0x2000_0000, PAGE), None);
        // Searching on from further in (a retry): past the first place.
        assert_eq!(fit(0x1_2010_0000 + PAGE, usize::MAX, 0x2000_0000, PAGE), Some(0x1_2011_0000));
    }

    /// On this process's own addresses: a reservation lands in the window,
    /// aligned, at the first room the walk finds, and one made after it at
    /// that room is placed elsewhere. A window with no room gives nothing
    /// (the system's search is asked then).
    #[test]
    fn our_own_search_places_reservations_in_the_window() {
        const M2: usize = 2 << 20;
        let (lowest, highest) = address_range(0);
        let release = |p: *mut c_void| {
            // SAFETY: a reservation of this test's, nothing in it.
            assert!(unsafe { VirtualFree(p, 0, MEM_RELEASE) } != 0);
        };
        let reserve = |size| reserve_first_fit(lowest, highest, size, M2, MEM_RESERVE, PAGE_NOACCESS);
        let a = reserve(8 * M2).expect("room in the title's window");
        let at = a as usize;
        assert!(at >= lowest && at + 8 * M2 - 1 <= highest && at.is_multiple_of(M2), "{at:#x}");
        // The walk sees it taken: a window that is only `a` has no room.
        assert_eq!(regions(at, at).next(), Some((at, 8 * M2, false)));
        assert!(reserve_first_fit(at, at + 8 * M2 - 1, M2, M2, MEM_RESERVE, PAGE_NOACCESS).is_none());
        let b = reserve(8 * M2).expect("more room in the title's window");
        assert!(b as usize >= at + 8 * M2 || (b as usize) + 8 * M2 <= at, "{b:p} overlaps {a:p}");
        release(b);
        release(a);
    }

    #[test]
    fn alloc_honours_alignment_and_frees() {
        for (field, align) in [(0, 16), (4, 16), (0xc, 4096), (0x10, 64 * 1024)] {
            let attributes = field << ALIGNMENT_SHIFT | 1 << 29; // a graphics type
            let p = XMemAlloc(100, attributes);
            assert!(!p.is_null());
            assert_eq!(p as usize % align, 0, "field {field:#x}");
            // SAFETY: 100 bytes were allocated.
            unsafe { p.cast::<u8>().write_bytes(0xab, 100) };
            XMemFree(p, attributes);
        }
        let p = XMemAlloc(4096, ALLOC_32BIT);
        assert!(!p.is_null() && (p as usize) < 1 << 32);
        XMemFree(p, ALLOC_32BIT);
    }

    /// `VICTORY_WATCH_LARGE_XMEM=1`'s blocks: inside `address_range(0)`, at
    /// alignments up to 2 MiB, write-watched, released whole. Adapted from
    /// edsuuu 39e18efaf to this tree's header.
    #[test]
    fn large_default_allocations_come_watched_from_the_title_range() {
        use windows_sys::Win32::System::Memory::{GetWriteWatch, MEM_FREE};

        let size = MIB + 17;
        let (lowest, highest) = address_range(0);
        for (field, align) in [(0u64, 16usize), (16, 64 << 10), (21, 2 * MIB)] {
            let attributes = field << ALIGNMENT_SHIFT;
            let p = alloc_default(size, attributes, true);
            assert!(!p.is_null(), "field {field:#x}");
            assert_eq!(p as usize % align, 0, "field {field:#x}");
            // SAFETY: a block from `alloc_default` carries this header.
            let [bytes, block_align] = unsafe { p.cast::<u8>().sub(HEADER).cast::<[usize; 2]>().read() };
            assert_ne!(bytes & WATCHED_BIT, 0, "field {field:#x}");
            assert_eq!((bytes & !WATCHED_BIT) - block_align, size);
            // SAFETY: the first and last bytes of the allocation.
            unsafe {
                p.cast::<u8>().write(0xab);
                p.cast::<u8>().add(size - 1).write(0xcd);
            }
            let base = query(p).host.AllocationBase;
            assert!(base as usize >= lowest && p as usize + size - 1 <= highest, "field {field:#x} base {base:p}");
            let last = p as usize + size - 1;
            let from = (p as usize) & !(PAGE - 1);
            let to = (last + 1).next_multiple_of(PAGE);
            let (mut found, mut count, mut granularity) = ([0usize; 4], 4, 0);
            // SAFETY: the output has room for `count` addresses.
            let result = unsafe {
                GetWriteWatch(0, from as *const _, to - from, found.as_mut_ptr().cast(), &mut count, &mut granularity)
            };
            assert_eq!(result, 0, "field {field:#x}");
            let granularity = granularity as usize;
            for at in [p as usize, last] {
                assert!(found[..count].contains(&(at / granularity * granularity)), "field {field:#x}");
            }
            XMemFreeDefault(p, attributes);
            assert_eq!(query(base).host.State, MEM_FREE, "field {field:#x}");
        }
    }

    #[test]
    fn virtual_alloc_meets_console_constraints() {
        const GPU_READ_WRITE: u32 = 0x2000;
        let p = XMemVirtualAlloc(
            std::ptr::null_mut(),
            4 * MIB,
            PAGES_2M | MEM_RESERVE | MEM_COMMIT,
            GRAPHICS | 7 << 12, // 40-bit addresses
            PAGE_READWRITE | GPU_READ_WRITE,
        );
        assert!(!p.is_null());
        assert_eq!(p as usize % (2 * MIB), 0);
        assert!((p as usize) < 1 << 40);
        let info = query(p);
        assert_eq!(info.host.State, MEM_COMMIT);
        assert_eq!(info.host.Protect, PAGE_READWRITE);
        assert_eq!(info.flags & GRAPHICS, GRAPHICS);
        // Write-watched, for the GPU side's copies.
        let (mut found, mut count, mut granularity) = ([0usize; 4], 4, 0);
        // SAFETY: room for `count` addresses.
        let watched = unsafe {
            windows_sys::Win32::System::Memory::GetWriteWatch(
                0,
                p,
                4 * MIB,
                found.as_mut_ptr().cast(),
                &mut count,
                &mut granularity,
            )
        };
        assert_eq!(watched, 0);
        // SAFETY: our own reservation.
        assert_ne!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 0);
        assert_eq!(query(p).flags, 0);
        // No address field: above the 32-bit range and below 2^40, where
        // the console keeps it.
        let p = XMemVirtualAlloc(
            std::ptr::null_mut(),
            16 << 30,
            MEM_RESERVE,
            GRAPHICS,
            PAGE_NOACCESS,
        );
        assert!(!p.is_null() && (p as usize) >= 1 << 32, "{p:p}");
        assert!((p as usize) + (16 << 30) <= 1 << 40, "{p:p}");
        // SAFETY: our own reservation.
        assert_ne!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 0);
    }

    #[test]
    fn transfers_shrink_the_title_budget() {
        let mut before = WorkingSet::default();
        assert_eq!(XMemGetWorkingSetStatistics(0x2000_0001, &mut before), 1);
        assert!(before.title_used > 0);
        assert_eq!(XMemTransferMemory(0, 128 * MIB - 1), 1);
        assert_eq!(XMemTransferMemory(2, MIB), 0, "no tools memory");
        let standard = victory_gpu::console::current().title_memory().1;
        assert_eq!(XMemTransferMemory(0, standard), 0, "over budget");
        let mut after = WorkingSet::default();
        XMemGetWorkingSetStatistics(0x2000_0001, &mut after);
        assert_eq!(before.title_limit - after.title_limit, 128 * MIB);
    }

    #[test]
    fn statistics_have_the_console_layout() {
        assert_eq!(size_of::<WorkingSet>(), 0x50);
        assert_eq!(size_of::<BasicInformation>(), 0x40);
        assert_eq!(std::mem::offset_of!(WorkingSet, gpu_optimal_limit), 0x28);
    }

    #[test]
    fn commit_limit_report_includes_request_and_system_commit() {
        let error = std::io::Error::from_raw_os_error(ERROR_COMMITMENT_LIMIT as i32);
        let info = PERFORMANCE_INFORMATION {
            CommitTotal: 512,
            CommitLimit: 768,
            PageSize: 4096,
            ..Default::default()
        };
        let report = commit_limit_message(4 * MIB, "physical pages", &error, Some(&info));
        assert!(report.contains("4194304 bytes of physical pages"));
        assert!(report.contains("2 MiB of 3 MiB in use"));
        let fallback = commit_limit_message(4 * MIB, "virtual memory", &error, None);
        assert!(fallback.contains("4194304 bytes of virtual memory"));
        for report in [&report, &fallback] {
            assert!(report.contains("os error 1455"));
            assert!(report.contains("Windows paging file size"));
        }
        assert!(!fallback.contains("System commit:"));
    }

    #[test]
    fn the_32_bit_heap_gets_its_slices_in_address_order() {
        // As the title's heap: a 32-bit reservation of 64 KiB pages, all of
        // its pages from one call, mapped piece by piece in another order.
        // The title's own kind: reserve and 0x40000, no 64 KiB page bits.
        let base = XMemVirtualAlloc(std::ptr::null_mut(), 4 * PAGE, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, GRAPHICS | ADDRESS_32BIT, PAGE_NOACCESS);
        assert!(!base.is_null() && (base as usize) < 1 << 32);
        assert!(LOW_RESERVATIONS.lock().unwrap().iter().any(|r| r.0 == base as usize), "the reservation is known");
        let pages = allocate(4);
        let index = |number: usize| page_table().pages.get(&number).map(|s| s.index);
        let at = |page: usize| base.wrapping_byte_add(page * PAGE);
        // The last two pages' place first, from the array's start.
        arrange(at(2) as usize, &pages[..2]);
        assert_eq!(XMemMapPhysicalPages(at(2), 2, pages.as_ptr()), at(2));
        arrange(base as usize, &pages[2..]);
        assert_eq!(XMemMapPhysicalPages(base, 2, pages[2..].as_ptr()), base);
        assert_eq!([index(pages[0]), index(pages[1]), index(pages[2]), index(pages[3])], [Some(2), Some(3), Some(0), Some(1)]);
        // Mapped already: nothing moves any more.
        arrange(base as usize, &pages[..2]);
        assert_eq!(index(pages[0]), Some(2));
        // SAFETY: mapped read-write.
        unsafe { at(3).cast::<u32>().write(7) };
        assert_eq!(XMemMapPhysicalPages(base, 4, std::ptr::null()), base);
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
    }

    // From ahmetbagci fddf8c795e.
    #[test]
    fn arrange_clears_stale_owner_when_target_slice_is_unowned() {
        let base = XMemVirtualAlloc(std::ptr::null_mut(), 4 * PAGE, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, GRAPHICS | ADDRESS_32BIT, PAGE_NOACCESS);
        assert!(!base.is_null() && (base as usize) < 1 << 32);
        let pages = allocate(4);
        let index = |number: usize| page_table().pages.get(&number).map(|s| s.index);
        let at = |page: usize| base.wrapping_byte_add(page * PAGE);
        // Slice 1 freed: `want = 1` has no owner in the section.
        assert_eq!(XMemFreePhysicalPages(1, &pages[1]), 1);
        // `pages[2]` from slice 2 to 1 leaves slice 2 unowned; moving
        // `pages[3]` from 3 to 2 next must not give `pages[2]` slice 2 again.
        arrange(at(1) as usize, &pages[2..]);
        assert_eq!([index(pages[2]), index(pages[3])], [Some(1), Some(2)]);
        assert_eq!(XMemFreePhysicalPages(1, &pages[0]), 1);
        assert_eq!(XMemFreePhysicalPages(2, pages[2..].as_ptr()), 1);
    }

    #[test]
    fn hot_ranges_are_read_as_the_hot_memory_switch_writes_them() {
        assert_eq!(
            hot_ranges("wc, 0x10000+2, 0x40000-0x50000, nonsense, 0x9-0x1"),
            [(0x10000, 0x10000 + (2 << 20)), (0x40000, 0x50000)]
        );
        assert!(hot_ranges("coherent").is_empty());
    }

    /// Pages mapped one at a time into a hot range, from the title's own
    /// order, get consecutive slices of one run in address order; a page
    /// written, or mapped already, keeps its slice.
    #[test]
    fn hot_range_pages_get_slices_of_one_run_in_address_order() {
        let pages = allocate(8);
        let slice = |number: usize| page_table().pages.get(&number).cloned().expect("known page");
        let index = |number: usize| slice(number).index;
        let section = slice(pages[0]).section;
        // Two ranges of the address space (never mapped here), 4 and 2 pages.
        let (a, b) = (0x7100_0000_0000usize, 0x7200_0000_0000usize);
        let mut hot = Hot::new(&[(a, a + 4 * PAGE), (b + 1, b + 2 * PAGE)]);
        let one = |hot: &mut Hot, at: usize, page: usize| arrange_hot(&mut page_table_mut(), hot, at, &[page], &[]);
        // The title's order: pages 5, 1, 6, 2 at the range's four places.
        for (k, &p) in [pages[5], pages[1], pages[6], pages[2]].iter().enumerate() {
            one(&mut hot, a + k * PAGE, p);
        }
        // The run from the section's end: slices 4..8, in address order.
        assert_eq!([index(pages[5]), index(pages[1]), index(pages[6]), index(pages[2])], [4, 5, 6, 7]);
        assert_eq!((hot.ranges[0].reserved, hot.ranges[0].arranged), (1, 3)); // page 6 had slice 6
        // Each slice still has one number (page 4 had slice 4, then 5: its
        // owner the second time was found through `Pages::moved`).
        let mut seen: Vec<usize> = pages.iter().map(|&p| index(p)).collect();
        seen.sort_unstable();
        assert_eq!(seen, (0..8).collect::<Vec<_>>());
        assert!(pages.iter().all(|&p| Arc::ptr_eq(&slice(p).section, &section)));
        // Mapped again at the same place: nothing moves.
        one(&mut hot, a + PAGE, pages[1]);
        assert_eq!(index(pages[1]), 5);
        // Page 0 written: not fresh, it stays where it is.
        assert!(write_physical(&[pages[0]], 0, &[1]));
        let before = index(pages[0]);
        // The second range's run: fresh slices outside 4..8 from the end.
        one(&mut hot, b + PAGE, pages[0]);
        assert_eq!(index(pages[0]), before);
        assert_eq!((hot.ranges[1].reserved, hot.ranges[1].not_fresh, hot.ranges[1].arranged), (1, 1, 0));
        // The first range's pages mapped again at the second range (an
        // alias): written by then, they keep the first range's order.
        assert!(write_physical(&[pages[5]], 0, &[1]));
        one(&mut hot, b, pages[5]);
        assert_eq!(index(pages[5]), 4);
        // A range longer than the section: no run, left as it is.
        let mut big = Hot::new(&[(a, a + 9 * PAGE)]);
        one(&mut big, a, pages[3]);
        assert_eq!((big.ranges[0].reserved, big.ranges[0].no_run), (0, 1));
        assert_eq!(XMemFreePhysicalPages(8, pages.as_ptr()), 1);
    }

    #[test]
    fn page_numbers_freed_are_given_again_past_the_title_s_21_bits() {
        let mut table = Pages {
            next_page: PAGE_LIMIT - 2 * FRAMES,
            pages: HashMap::new(),
            moved: HashMap::new(),
        };
        // The last numbers that fit, as before.
        assert_eq!(table.take(2), Some(PAGE_LIMIT - 2 * FRAMES));
        assert_eq!(table.next_page, PAGE_LIMIT);
        // Then the lowest free run, still packed into 21 bits.
        assert_eq!(table.take(3), Some(FIRST_PAGE));
        assert_eq!(table.take(usize::MAX), None);
        let f = |k: usize| FIRST_PAGE + k * FRAMES;
        assert_eq!(free_run([f(0), f(1), f(3)], FRAMES), Some(f(2)));
        assert_eq!(free_run([f(0), f(1), f(3)], 2 * FRAMES), Some(f(4)));
        assert_eq!(free_run([], PAGE_LIMIT - FIRST_PAGE), Some(FIRST_PAGE));
        assert_eq!(free_run([f(0)], PAGE_LIMIT - FIRST_PAGE), None);
        assert_eq!(free_run([], PAGE_LIMIT - FIRST_PAGE + FRAMES), None);
        let p = free_run([PAGE_LIMIT - FRAMES], FRAMES).unwrap();
        assert_eq!((p >> 4 & 0x1f_ffff) << 4, p);
    }

    /// Only a freed page that was committed and that no view of the title's
    /// shows is reset ([`reset_freed`]).
    // From vix0e0e/VIctory-LITE e66dcc254
    #[test]
    fn freed_pages_are_reset_only_when_committed_and_unshown() {
        let pages = allocate(3);
        // Page 0 written (committed in the section's window), page 1 mapped
        // (committed and shown), page 2 never touched.
        assert!(write_physical(&pages[..1], 0, &[5]));
        let base = XMemVirtualAlloc(std::ptr::null_mut(), PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!base.is_null());
        assert_eq!(XMemMapPhysicalPages(base, 1, pages[1..2].as_ptr()), base);
        // SAFETY: mapped read-write.
        unsafe { base.cast::<u8>().write(3) };
        let slices: Vec<Slice> = pages.iter().filter_map(|p| page_table().pages.get(p).cloned()).collect();
        assert_eq!(slices.len(), 3);
        if slices[0].section.window.get().is_some_and(|&w| w != 0) {
            assert_eq!(reset_freed(&slices), 1, "the written page alone");
        }
        drop(slices);
        assert_eq!(XMemMapPhysicalPages(base, 1, std::ptr::null()), base);
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    #[test]
    fn physical_pages_map_alias_and_unmap() {
        let mut pages = [0usize; 3];
        let mut n = 3;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        assert_eq!(n, 3);
        // Packed into 21 bits as `number >> 4`, as the title keeps them.
        for p in pages {
            assert_eq!((p >> 4 & 0x1f_ffff) << 4, p);
        }
        // Reservations of 64 KiB pages, as titles make them for mapping.
        let reserve = || {
            XMemVirtualAlloc(
                std::ptr::null_mut(),
                3 * PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            )
        };
        let (a, b) = (reserve(), reserve());
        assert!(!a.is_null() && !b.is_null());
        let at = |p: *mut c_void, page: usize| p.wrapping_byte_add(page * PAGE);
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);

        // The same page at a second address shows the same bytes.
        assert_eq!(
            XMemMapPhysicalPages(at(b, 1), 1, pages[2..].as_ptr()),
            at(b, 1)
        );
        // SAFETY: both pages are mapped read-write.
        unsafe {
            at(a, 2).cast::<u8>().write(7);
            assert_eq!(at(b, 1).cast::<u8>().read(), 7);
            a.cast::<u8>().write(1);
        }
        // Writes into pages (DirectStorage's) show through their views.
        assert!(write_physical(&pages[2..], 1, &[9]));
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { at(b, 1).cast::<u8>().add(1).read() }, 9);

        // Unmapping the middle page keeps its neighbours.
        assert_eq!(
            XMemMapPhysicalPages(at(a, 1), 1, std::ptr::null()),
            at(a, 1)
        );
        assert_eq!(query(at(a, 1)).host.State, MEM_RESERVE);
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(query(at(a, 2)).host.State, MEM_COMMIT);
        // SAFETY: still mapped.
        assert_eq!(unsafe { at(a, 2).cast::<u8>().read() }, 7);

        // A scattered page lands in the hole.
        let addresses = [at(a, 1)];
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses.as_ptr(), 1, pages.as_ptr()),
            1
        );
        // SAFETY: page 0 is now mapped at both `a` and `a + PAGE`.
        assert_eq!(unsafe { at(a, 1).cast::<u8>().read() }, 1);
        // Page number 0 unmaps.
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses.as_ptr(), 1, [0usize].as_ptr()),
            1
        );
        assert_eq!(query(at(a, 1)).host.State, MEM_RESERVE);
        // The GPU's page-mapping copy: what `a + 2 pages` shows, at `b`.
        assert!(map_alias(b as u64, at(a, 2) as u64, PAGE as u64));
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { b.cast::<u8>().read() }, 7);
        assert!(map_alias(b as u64, 0, PAGE as u64));
        assert_eq!(query(b).host.State, MEM_RESERVE);
        assert!(!map_alias(b as u64, at(a, 1) as u64, PAGE as u64));
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
        assert_eq!(XMemIsToolsMemAvailable(), 0);
    }

    /// A thread that reads a mapped page in place, as the GPU side reads a
    /// texture, never meets the moment in which the runtime has taken the
    /// page's view away to map it again: mapping the same pages at the same
    /// address unmaps the view and maps a new one, and without the lock the
    /// reader faults on a page "reserved, never committed" (the crashes of
    /// runs 71 and 74).
    #[test]
    fn a_read_in_place_never_meets_the_gap_of_a_remapping() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let mut pages = [0usize; 3];
        let mut n = 3;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            3 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        // SAFETY: mapped read-write.
        unsafe { a.cast::<u8>().write(1) };
        let first = a as usize;
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let reader = {
            let stop = stop.clone();
            std::thread::spawn(move || {
                let mut reads = 0u64;
                // (Once at least: the mapping thread may be done before this
                // one's first turn.)
                while reads == 0 || !stop.load(Ordering::Relaxed) {
                    let _reading = victory_gpu::title_memory_reading();
                    // SAFETY: the page is mapped whenever no change of
                    // mapping is under way, and none is while `_reading`
                    // is held.
                    assert_eq!(unsafe { (first as *const u8).read_volatile() }, 1);
                    reads += 1;
                }
                reads
            })
        };
        for _ in 0..2000 {
            // The same pages at the same address: the view goes and comes
            // back, with the same bytes.
            assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        }
        stop.store(true, Ordering::Relaxed);
        assert!(reader.join().expect("the reader never faulted") > 0);
        assert_eq!(XMemMapPhysicalPages(a, 3, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    /// A title thread that reads and writes a page of a view while other
    /// pages of the view are unmapped and mapped again, as the console lets
    /// it: the page was never given up.
    #[test]
    fn a_title_thread_goes_on_using_the_rest_of_a_view() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let pages = allocate(4);
        for _ in 0..200 {
            // A new reservation each time: the pieces of a view cut up stay
            // cut up.
            let a = XMemVirtualAlloc(
                std::ptr::null_mut(),
                4 * PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            );
            assert!(!a.is_null());
            assert_eq!(XMemMapPhysicalPages(a, 4, pages.as_ptr()), a);
            let (first, stop) = (a as usize, AtomicBool::new(false));
            // SAFETY: mapped read-write.
            unsafe { (first as *mut u64).write_volatile(0) };
            std::thread::scope(|s| {
                let title = s.spawn(|| {
                    let mut n = 0u64;
                    // SAFETY (the block): the first page is the title's all
                    // the time; a fault would end the process.
                    unsafe {
                        while !stop.load(Ordering::Relaxed) {
                            assert_eq!((first as *const u64).read_volatile(), n);
                            n += 1;
                            (first as *mut u64).write_volatile(n);
                        }
                    }
                    n
                });
                // SAFETY: as above.
                while !title.is_finished() && unsafe { (first as *const u64).read_volatile() } < 100 {}
                for page in [3, 2, 1] {
                    let at = a.wrapping_byte_add(page * PAGE);
                    assert_eq!(XMemMapPhysicalPages(at, 1, std::ptr::null()), at);
                    assert_eq!(XMemMapPhysicalPages(at, 1, pages[page..].as_ptr()), at);
                }
                stop.store(true, Ordering::Relaxed);
                assert!(title.join().expect("the title's thread never faulted") > 0);
            });
            assert_eq!(XMemMapPhysicalPages(a, 4, std::ptr::null()), a);
        }
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
    }

    /// Many pages in one call: mapped, moved over each other's addresses,
    /// given twice in one list, copied by the GPU's mappings and unmapped.
    #[test]
    fn a_scatter_of_many_pages_is_what_one_after_the_other_is() {
        const N: usize = 200;
        let pages = allocate(N);
        let a = XMemVirtualAlloc(std::ptr::null_mut(), 2 * N * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
        let at = |k: usize| (a + k * PAGE) as *mut c_void;
        let first = |k: usize| at(k).cast::<u64>();
        for round in 0..4_usize {
            // Every address shows another page each round.
            let to: Vec<*mut c_void> = (0..N).map(|i| at((i + 7 * round) % N)).collect();
            assert_eq!(XMemMapPhysicalPagesScatter(to.as_ptr(), N, pages.as_ptr()), 1);
            for i in 0..N {
                // SAFETY: mapped read-write.
                unsafe {
                    if round > 0 {
                        assert_eq!(first((i + 7 * round) % N).read(), (1000 * (round - 1) + i) as u64);
                    }
                    first((i + 7 * round) % N).write((1000 * round + i) as u64);
                }
            }
        }
        // The GPU's copies of the mappings, in ranges and one by one; a page
        // mapped from one the same call has mapped shows the same.
        let half = (N / 2 * PAGE) as u64;
        let (from, to) = (a as u64, at(N) as u64);
        assert!(map_aliases(&[(to, from, half), (to + half, to, half)]));
        for k in 0..N / 2 {
            // SAFETY: mapped read-write.
            unsafe {
                assert_eq!(first(N + k).read(), first(k).read());
                assert_eq!(first(N + N / 2 + k).read(), first(k).read());
                first(N + k).write(5);
                assert_eq!(first(k).read(), 5);
            }
        }
        // An address twice: the last one counts; page 0 unmaps.
        let to = [at(0), at(1), at(0), at(2), at(3), at(0)];
        let what = [pages[5], pages[6], 0, 0, pages[7], pages[8]];
        assert_eq!(XMemMapPhysicalPagesScatter(to.as_ptr(), 6, what.as_ptr()), 1);
        assert_eq!(query(at(2)).host.State, MEM_RESERVE);
        // SAFETY: mapped read-write; the same page at both.
        unsafe {
            first(0).write(77);
            assert_eq!(XMemMapPhysicalPagesScatter([at(2), at(4), at(6)].as_ptr(), 3, [pages[8]; 3].as_ptr()), 1);
            assert_eq!((first(2).read(), first(4).read(), first(6).read()), (77, 77, 77));
        }
        // A page the title does not own.
        assert_eq!(XMemMapPhysicalPagesScatter([at(0), at(1)].as_ptr(), 2, [pages[0], 1].as_ptr()), 0);
        // All gone, also parts of a larger view.
        assert_eq!(XMemMapPhysicalPages(at(0), 4, std::ptr::null()), at(0));
        // SAFETY: placeholders of ours, nothing mapped in them.
        unsafe { VirtualFree(at(0), 4 * PAGE, MEM_RELEASE | 1 /* MEM_COALESCE_PLACEHOLDERS */) };
        assert_eq!(XMemMapPhysicalPages(at(0), 4, pages.as_ptr()), at(0));
        assert!(map_aliases(&[(a as u64, 0, (2 * N * PAGE) as u64)]));
        assert!((0..2 * N).all(|k| query(at(k)).host.State == MEM_RESERVE));
        assert!(physical().views.range(a..a + 2 * N * PAGE).next().is_none());
        assert_eq!(XMemFreePhysicalPages(N, pages.as_ptr()), 1);
    }

    /// Pages keep what they hold however often they are mapped, moved and
    /// unmapped without a commit or a split of their own.
    #[test]
    fn pages_mapped_again_hold_what_they_held() {
        let pages = allocate(3);
        let a = XMemVirtualAlloc(std::ptr::null_mut(), 8 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!a.is_null());
        let at = |k: usize| a.wrapping_byte_add(k * PAGE);
        for round in 0..6_usize {
            for (k, page) in pages.iter().enumerate() {
                let to = at((round + 2 * k) % 8);
                assert_eq!(XMemMapPhysicalPages(to, 1, page), to);
                let first = to.cast::<u64>();
                // SAFETY: mapped read-write; the far end of the page too.
                unsafe {
                    if round > 0 {
                        assert_eq!(first.read(), (round * 16 + k - 16) as u64);
                        assert_eq!(first.add(PAGE / 8 - 1).read(), k as u64);
                    }
                    first.write((round * 16 + k) as u64);
                    first.add(PAGE / 8 - 1).write(k as u64);
                }
            }
            for k in 0..pages.len() {
                let to = at((round + 2 * k) % 8);
                assert_eq!(XMemMapPhysicalPages(to, 1, std::ptr::null()), to);
                assert_eq!(query(to).host.State, MEM_RESERVE);
            }
            // The title joins what it unmapped: the next view splits it anew.
            if round == 3 {
                // SAFETY: placeholders of ours, nothing mapped in them.
                unsafe {
                    VirtualFree(a, 8 * PAGE, MEM_RELEASE | 1 /* MEM_COALESCE_PLACEHOLDERS */)
                };
            }
        }
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    /// With `VICTORY_MAP_SKIP`, a page asked to show what it shows already
    /// is left as it is (a protection set on it stays, where mapping again
    /// makes it read-write), an unmapping of nothing does nothing, and every
    /// other page is mapped and unmapped as before, by both the title's
    /// calls and the GPU's page-mapping copies.
    #[test]
    fn pages_that_show_what_they_are_asked_to_are_passed_over() {
        use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
        let protect = |at: *mut c_void, protection: u32| {
            let mut old = 0;
            // SAFETY: a mapped page of the test's own.
            assert_ne!(unsafe { VirtualProtect(at, PAGE, protection, &mut old) }, 0);
        };
        let pages = allocate(3);
        let a = XMemVirtualAlloc(std::ptr::null_mut(), 4 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        let b = XMemVirtualAlloc(std::ptr::null_mut(), 2 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!a.is_null() && !b.is_null());
        let at = |p: *mut c_void, k: usize| p.wrapping_byte_add(k * PAGE);
        assert_eq!(XMemMapPhysicalPages(a, 2, pages.as_ptr()), a);
        // SAFETY: mapped read-write.
        unsafe { a.cast::<u8>().write(3) };

        // Off: the same pages are mapped again, read-write.
        protect(a, PAGE_READONLY);
        assert_eq!(XMemMapPhysicalPages(a, 1, pages.as_ptr()), a);
        assert_eq!(query(a).host.Protect, PAGE_READWRITE);

        MAP_SKIP_IN_TESTS.set(true);
        // The same pages, whole or one of a view of two: left as they are.
        protect(a, PAGE_READONLY);
        assert_eq!(XMemMapPhysicalPages(a, 1, pages.as_ptr()), a);
        assert_eq!(query(a).host.Protect, PAGE_READONLY);
        assert_eq!(XMemMapPhysicalPages(at(a, 1), 1, pages[1..].as_ptr()), at(a, 1));
        // SAFETY: still mapped, read-only.
        assert_eq!(unsafe { a.cast::<u8>().read() }, 3);
        protect(a, PAGE_READWRITE);
        // Another page there is mapped: it shows the other page's bytes.
        assert_eq!(XMemMapPhysicalPages(a, 1, pages[2..].as_ptr()), a);
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { a.cast::<u8>().read() }, 0);
        // An unmapping of nothing, then of something.
        assert_eq!(XMemMapPhysicalPages(at(a, 3), 1, std::ptr::null()), at(a, 3));
        assert_eq!(query(at(a, 3)).host.State, MEM_RESERVE);
        assert_eq!(XMemMapPhysicalPages(a, 1, std::ptr::null()), a);
        assert_eq!(query(a).host.State, MEM_RESERVE);
        // A page not known is not passed over: the call fails.
        assert!(XMemMapPhysicalPages(a, 1, [1usize].as_ptr()).is_null());

        // The GPU's copies: what `a + 1 page` shows, at `b`, once mapped and
        // then passed over; then an unmapping, and one of nothing.
        assert!(map_alias(b as u64, at(a, 1) as u64, PAGE as u64));
        protect(b, PAGE_READONLY);
        assert!(map_alias(b as u64, at(a, 1) as u64, PAGE as u64));
        assert_eq!(query(b).host.Protect, PAGE_READONLY);
        protect(b, PAGE_READWRITE);
        assert!(map_alias(b as u64, 0, PAGE as u64));
        assert_eq!(query(b).host.State, MEM_RESERVE);
        assert!(map_alias(b as u64, 0, PAGE as u64));
        // A source not mapped fails, as before.
        assert!(!map_alias(b as u64, a as u64, PAGE as u64));
        MAP_SKIP_IN_TESTS.set(false);

        assert_eq!(XMemMapPhysicalPages(at(a, 1), 1, std::ptr::null()), at(a, 1));
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    #[test]
    fn mapping_no_pages_changes_nothing() {
        let pages = allocate(2);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            2 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 2, pages.as_ptr()), a);
        // SAFETY: both pages are mapped read-write.
        unsafe { a.cast::<u8>().write(5) };
        let second = a.wrapping_byte_add(PAGE);

        // A count of 0 at the start of a view, inside it and past it: with
        // pages, without (an unmap), and as the GPU's page-mapping copy.
        for at in [a, second, a.wrapping_byte_add(2 * PAGE)] {
            assert_eq!(XMemMapPhysicalPages(at, 0, pages.as_ptr()), at);
            assert_eq!(XMemMapPhysicalPages(at, 0, std::ptr::null()), at);
            assert!(map_alias(at as u64, a as u64, 0));
            assert!(map_alias(at as u64, 0, 0));
        }

        // The view is still the one view it was.
        let view = physical().views.get(&(a as usize)).map(|v| v.0);
        assert_eq!(view, Some(2 * PAGE));
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(query(second).host.State, MEM_COMMIT);
        // SAFETY: still mapped.
        assert_eq!(unsafe { a.cast::<u8>().read() }, 5);

        // A count of 1 still unmaps that page alone.
        assert_eq!(XMemMapPhysicalPages(second, 1, std::ptr::null()), second);
        assert_eq!(query(second).host.State, MEM_RESERVE);
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(XMemMapPhysicalPages(a, 1, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }

    /// What a title that maps and unmaps pages all the time costs the
    /// workers that write others: 24 threads look pages up, fill one and
    /// tell of it, as a request does, while one maps.
    /// `cargo test --release -p victory-hle --lib map_bench -- --ignored --nocapture`
    #[test]
    #[ignore = "a benchmark"]
    fn map_bench() {
        use std::sync::atomic::AtomicU64;
        use std::time::{Duration, Instant};
        let pages = allocate(1024);
        let a = XMemVirtualAlloc(std::ptr::null_mut(), 1024 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
        for mapping in [false, true] {
            let (done, waited, worst, maps) =
                (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
            let until = Instant::now() + Duration::from_secs(3);
            std::thread::scope(|s| {
                if mapping {
                    s.spawn(|| {
                        let at: Vec<*mut c_void> = (0..256).map(|i| (a + i * PAGE) as *mut c_void).collect();
                        while Instant::now() < until {
                            assert_eq!(XMemMapPhysicalPagesScatter(at.as_ptr(), 256, pages.as_ptr()), 1);
                            assert_eq!(XMemMapPhysicalPagesScatter(at.as_ptr(), 256, std::ptr::null()), 1);
                            maps.fetch_add(512, Ordering::Relaxed);
                        }
                    });
                }
                for t in 0..24 {
                    let (pages, done, waited, worst) = (&pages, &done, &waited, &worst);
                    s.spawn(move || {
                        let mut i = 256 + t * 16;
                        while Instant::now() < until {
                            let page = &pages[i..=i];
                            i = if i == 256 + t * 16 + 15 { 256 + t * 16 } else { i + 1 };
                            let began = Instant::now();
                            assert!(pages_known(page, 0, PAGE));
                            let mut window = page_window(page, 0, PAGE).unwrap();
                            let looked = began.elapsed();
                            window.bytes().fill(t as u8);
                            let began = Instant::now();
                            pages_written(page, 0, PAGE);
                            let took = (looked + began.elapsed()).as_nanos() as u64;
                            waited.fetch_add(took, Ordering::Relaxed);
                            worst.fetch_max(took, Ordering::Relaxed);
                            done.fetch_add(1, Ordering::Relaxed);
                        }
                    });
                }
            });
            let n = done.load(Ordering::Relaxed).max(1);
            println!(
                "mapping {mapping}: {:.0} requests/s, {:.1} us of each on lookups and notices (worst {:.1} ms); {:.0} maps/s",
                n as f64 / 3.0,
                waited.load(Ordering::Relaxed) as f64 / n as f64 / 1e3,
                worst.load(Ordering::Relaxed) as f64 / 1e6,
                maps.load(Ordering::Relaxed) as f64 / 3.0
            );
        }
        assert_eq!(XMemFreePhysicalPages(1024, pages.as_ptr()), 1);
    }

    /// `n` pages of one new allocation.
    fn allocate(n: usize) -> Vec<usize> {
        let (mut pages, mut given) = (vec![0; n], n);
        assert_eq!(
            XMemAllocatePhysicalPages(0, &mut given, pages.as_mut_ptr()),
            1
        );
        assert_eq!(given, n);
        pages
    }

    /// The bytes of one page, through a view of our own.
    fn page_bytes(page: usize) -> Vec<u8> {
        let slice = page_table().pages.get(&page).cloned().expect("known page");
        View::map(&slice, 1).expect("mapped").bytes().to_vec()
    }

    /// Four pages mapped one by one, then at one stretch: one view in place
    /// of the four placeholders their views left (joined first).
    // From ProjectLeonida/mandy acb39ee5c
    #[test]
    fn consecutive_pages_replace_separate_placeholders() {
        let pages = allocate(4);
        let base = XMemVirtualAlloc(std::ptr::null_mut(), 4 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!base.is_null());
        let at = |page: usize| base.wrapping_byte_add(page * PAGE);
        for (index, page) in pages.iter().enumerate() {
            assert_eq!(XMemMapPhysicalPages(at(index), 1, page), at(index));
            // SAFETY: a live, writable view of this page.
            unsafe { at(index).cast::<u8>().write(index as u8 + 1) };
        }
        assert_eq!(XMemMapPhysicalPages(base, 4, pages.as_ptr()), base, "one view over four placeholders");
        assert_eq!(physical().views.get(&(base as usize)).map(|v| v.0), Some(4 * PAGE), "one view");
        for index in 0..4 {
            // SAFETY: the run was mapped above.
            assert_eq!(unsafe { at(index).cast::<u8>().read() }, index as u8 + 1);
        }
        assert_eq!(XMemMapPhysicalPages(base, 4, std::ptr::null()), base);
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
    }

    #[test]
    fn section_sizes_come_from_the_switch() {
        // From ProjectLeonida/mandy 9fc4f4f6c (unset: 16 MiB here, as
        // mandy's launcher d1bd464d7 sets it).
        assert_eq!(pages_per_section(None), 256);
        assert_eq!(pages_per_section(Some("0")), usize::MAX);
        assert_eq!(pages_per_section(Some("off")), usize::MAX);
        assert_eq!(pages_per_section(Some("2")), 32);
        assert_eq!(pages_per_section(Some(" 16 ")), 256);
    }

    /// (`VICTORY_SECTION_MB`) An allocation of more pages than a section
    /// holds is several sections: mapped at one stretch it is a view a
    /// section, and the bytes are in the pages their numbers say, whichever
    /// side of a cut; a DirectStorage write over the cut shows through the
    /// views, with no window in place over it; the page behind the cut
    /// shows at a second address too; and a run inside one section maps
    /// over the two placeholders the cut's views left.
    // From ProjectLeonida/mandy 9fc4f4f6c
    #[test]
    fn a_large_allocation_is_several_sections() {
        let was = TEST_SECTION_PAGES.replace(Some(16));
        let per = section_pages(usize::MAX);
        let n = per + 3;
        let pages = allocate(n);
        let lengths: Vec<usize> = runs(&pages, 0, n * PAGE).expect("known pages").iter().map(|&(_, n)| n).collect();
        assert_eq!(lengths, vec![per, 3]);
        let base = XMemVirtualAlloc(std::ptr::null_mut(), 4 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!base.is_null());
        let at = |page: usize| base.wrapping_byte_add(page * PAGE).cast::<u8>();
        let cut = &pages[per - 2..per + 2];
        assert_eq!(XMemMapPhysicalPages(base, 4, cut.as_ptr()), base);
        let views = |n: usize| -> Vec<usize> {
            let physical = physical();
            physical.views.range(base as usize..base as usize + n * PAGE).map(|(_, v)| v.0 / PAGE).collect()
        };
        assert_eq!(views(4), vec![2, 2], "a view a section");
        for page in 0..4 {
            // SAFETY: mapped read-write.
            unsafe {
                at(page).write(10 + page as u8);
                at(page).add(PAGE - 1).write(20 + page as u8);
            }
            let bytes = page_bytes(cut[page]);
            assert_eq!((bytes[0], bytes[PAGE - 1]), (10 + page as u8, 20 + page as u8), "page {page}");
        }
        assert!(write_physical(&cut[1..], PAGE - 2, &[1, 2, 3, 4]));
        // SAFETY: mapped.
        let seen = unsafe { [at(1).add(PAGE - 2).read(), at(1).add(PAGE - 1).read(), at(2).read(), at(2).add(1).read()] };
        assert_eq!(seen, [1, 2, 3, 4]);
        assert!(page_window(&cut[1..3], 0, 2 * PAGE).is_none(), "no window in place over a cut");
        assert!(page_window(&cut[..2], 0, 2 * PAGE).is_some());
        let other = XMemVirtualAlloc(std::ptr::null_mut(), PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(map_alias(other as u64, at(2) as u64, PAGE as u64));
        // SAFETY: mapped.
        assert_eq!(unsafe { other.cast::<u8>().read() }, 3);
        assert!(map_alias(other as u64, 0, PAGE as u64));
        // Four pages of the first section where the cut's two views were.
        assert_eq!(XMemMapPhysicalPages(base, 4, pages.as_ptr()), base);
        assert_eq!(views(4), vec![4], "one view over the two placeholders");
        assert_eq!(XMemMapPhysicalPages(base, 4, std::ptr::null()), base);
        assert_eq!(XMemFreePhysicalPages(n, pages.as_ptr()), 1);
        TEST_SECTION_PAGES.set(was);
    }

    /// (`VICTORY_SECTION_BIG`) Only an allocation over the whole size is
    /// cut; one no bigger than a 32-bit graphics reservation stays one
    /// section, and renderer port 1's arrangement gives it its slices in
    /// address order as with one section an allocation. Views are counted
    /// per section.
    // After ReTerryDavis/ReVIctory 054bf1e925 (FeelsGoodMan2).
    #[test]
    fn big_allocations_alone_are_cut_and_the_32_bit_heap_stays_one_section() {
        let was = TEST_SECTION_BIG.replace(Some((4, 8)));
        let sections_of = |pages: &[usize]| -> Vec<usize> {
            let table = page_table();
            let mut seen: Vec<(usize, usize)> = Vec::new();
            for page in pages {
                let at = Arc::as_ptr(&table.pages[page].section) as usize;
                match seen.last_mut() {
                    Some((last, n)) if *last == at => *n += 1,
                    _ => seen.push((at, 1)),
                }
            }
            seen.into_iter().map(|(_, n)| n).collect()
        };
        // Small: one section. Big: sections of 4 pages, numbers as before.
        let small = allocate(8);
        assert_eq!(sections_of(&small), vec![8]);
        let big = allocate(11);
        assert_eq!(sections_of(&big), vec![4, 4, 3]);
        assert!(big.windows(2).all(|w| w[1] == w[0] + FRAMES), "numbers follow on as before");
        // Mapped over a cut: a view a section, each counted, bytes where the numbers say.
        let base = XMemVirtualAlloc(std::ptr::null_mut(), 4 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!base.is_null());
        let cut = &big[2..6];
        assert_eq!(XMemMapPhysicalPages(base, 4, cut.as_ptr()), base);
        let views = |page: usize| page_table().pages[&page].section.views.load(Ordering::Relaxed);
        assert_eq!((views(cut[0]), views(cut[3])), (1, 1));
        for k in 0..4 {
            // SAFETY: mapped read-write.
            unsafe { base.wrapping_byte_add(k * PAGE).cast::<u8>().write(30 + k as u8) };
            assert_eq!(page_bytes(cut[k])[0], 30 + k as u8, "page {k}");
        }
        assert_eq!(XMemMapPhysicalPages(base, 4, std::ptr::null()), base);
        assert_eq!((views(cut[0]), views(cut[3])), (0, 0));
        assert_eq!(XMemFreePhysicalPages(11, big.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(8, small.as_ptr()), 1);

        // The 32-bit heap: a reservation of 12 pages, more than the whole
        // size, and all its pages from one call: one section all the same.
        let heap = XMemVirtualAlloc(std::ptr::null_mut(), 12 * PAGE, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, GRAPHICS | ADDRESS_32BIT, PAGE_NOACCESS);
        assert!(!heap.is_null() && (heap as usize) < 1 << 32);
        let pages = allocate(12);
        assert_eq!(sections_of(&pages), vec![12], "the heap's pages are one section");
        let at = |page: usize| heap.wrapping_byte_add(page * PAGE);
        // Its pieces mapped in another order than their addresses.
        arrange(at(8) as usize, &pages[..4]);
        assert_eq!(XMemMapPhysicalPages(at(8), 4, pages.as_ptr()), at(8));
        arrange(heap as usize, &pages[4..]);
        assert_eq!(XMemMapPhysicalPages(heap, 8, pages[4..].as_ptr()), heap);
        let index = |number: usize| page_table().pages[&number].index;
        let order: Vec<usize> = pages.iter().map(|&p| index(p)).collect();
        assert_eq!(order, vec![8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7], "slices in address order");
        assert_eq!(XMemMapPhysicalPages(heap, 12, std::ptr::null()), heap);
        assert_eq!(XMemFreePhysicalPages(12, pages.as_ptr()), 1);
        TEST_SECTION_BIG.set(was);
    }

    #[test]
    fn runs_group_consecutive_pages_of_one_allocation() {
        let (a, b) = (allocate(3), allocate(1));
        let lengths = |pages: &[usize], offset, len| {
            runs(pages, offset, len).map(|r| r.iter().map(|&(_, n)| n).collect::<Vec<_>>())
        };
        assert_eq!(lengths(&a, 0, 3 * PAGE), Some(vec![3]));
        // Only the pages the bytes reach.
        assert_eq!(lengths(&a, PAGE + 5, 10), Some(vec![1]));
        assert_eq!(lengths(&a, PAGE - 1, 2), Some(vec![2]));
        assert_eq!(lengths(&a, 0, 0), Some(vec![]));
        // Out of order, or across allocations: one run each.
        assert_eq!(
            lengths(&[a[0], a[2], a[1]], 0, 3 * PAGE),
            Some(vec![1, 1, 1])
        );
        assert_eq!(lengths(&[a[1], a[2], b[0]], 0, 3 * PAGE), Some(vec![2, 1]));
        // A slice that follows on in another section starts a run.
        assert_eq!(lengths(&[b[0], a[1]], 0, 2 * PAGE), Some(vec![1, 1]));
        // Too few pages for the bytes, or an unknown one.
        assert_eq!(lengths(&a, 0, 3 * PAGE + 1), None);
        assert_eq!(lengths(&[a[0], 0x10], 0, 2 * PAGE), None);
        assert_eq!(lengths(&a, usize::MAX, 2), None);
        assert_eq!(XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    #[test]
    fn writes_cross_runs_and_allocations() {
        let (a, b) = (allocate(2), allocate(1));
        let pages = [a[0], a[1], b[0]];
        let data: Vec<u8> = (0..2 * PAGE + 64).map(|i| (i * 7 % 251) as u8).collect();
        let offset = PAGE - 32;
        // Past the third page: the second run is too short.
        assert!(!write_physical(&pages, offset, &data));
        assert!(write_physical(&pages, offset, &data[..2 * PAGE]));
        let seen: Vec<u8> = pages.iter().flat_map(|&p| page_bytes(p)).collect();
        assert!(seen[..offset].iter().all(|&b| b == 0), "before the offset");
        assert_eq!(seen[offset..offset + 2 * PAGE], data[..2 * PAGE]);
        assert!(seen[offset + 2 * PAGE..].iter().all(|&b| b == 0), "after");
        assert!(
            !write_physical(&[a[0], 0x10], 0, &data[..PAGE + 1]),
            "unknown page"
        );
        assert_eq!(XMemFreePhysicalPages(2, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    /// Pages say where the title has them mapped, byte for byte (after
    /// fork PR #571's test; its runs are whole pages).
    #[test]
    fn pages_say_where_they_are_mapped() {
        let pages = allocate(3);
        let reserve = |n: usize| {
            let at = XMemVirtualAlloc(std::ptr::null_mut(), n * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
            assert!(!at.is_null());
            at
        };
        // `b` keeps a page unmapped at either end, so that no run at `b`
        // ever touches one at `a`, wherever the host puts the two.
        let (a, b) = (reserve(3), reserve(4));
        assert!(shown_at(&pages, 0, 3 * PAGE).is_empty(), "mapped nowhere");
        // All three at `a`; the last two at `b`, from its second page on.
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        let second = b.wrapping_byte_add(PAGE);
        assert_eq!(XMemMapPhysicalPages(second, 2, pages[1..].as_ptr()), second);
        let (a, second) = (a as usize, second as usize);
        let sorted = |mut runs: Vec<(usize, usize)>| {
            runs.sort_unstable();
            runs
        };
        assert_eq!(shown_at(&pages, 0, PAGE), vec![(a, PAGE)]);
        // A request for part of a page names those bytes alone.
        assert_eq!(shown_at(&pages, 0x4000, 0x3000), vec![(a + 0x4000, 0x3000)]);
        // Across two pages, shown at two addresses each: one run at each.
        assert_eq!(
            shown_at(&pages, PAGE + 1, PAGE),
            sorted(vec![(a + PAGE + 1, PAGE), (second + 1, PAGE)])
        );
        // A page unmapped in the middle of a view: the rest still shows.
        let middle = (a + PAGE) as *mut c_void;
        assert_eq!(XMemMapPhysicalPages(middle, 1, std::ptr::null()), middle);
        assert_eq!(
            shown_at(&pages, 0, 3 * PAGE),
            sorted(vec![(a, PAGE), (a + 2 * PAGE, PAGE), (second, 2 * PAGE)])
        );
        // Too few pages for the bytes: nothing (the write fails too).
        assert!(shown_at(&pages, 0, 3 * PAGE + 1).is_empty());
        for (at, n) in [(a, 3), (second, 2)] {
            let at = at as *mut c_void;
            assert_eq!(XMemMapPhysicalPages(at, n, std::ptr::null()), at);
        }
        assert!(shown_at(&pages, 0, 3 * PAGE).is_empty());
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    #[test]
    fn mapping_is_busy_from_a_quarter_of_the_time_to_a_twentieth() {
        let ms = std::time::Duration::from_millis;
        assert!(!busy_after(false, ms(60), ms(250)) && busy_after(false, ms(70), ms(250)));
        assert!(busy_after(true, ms(15), ms(250)) && !busy_after(true, ms(12), ms(250)));
        // A window without a call, then one short one.
        assert!(!busy_after(true, ms(5), ms(4000)));
    }

    #[test]
    fn page_windows_cover_one_run_in_place() {
        let (a, b) = (allocate(3), allocate(1));
        let mut window = page_window(&a, PAGE + 3, PAGE).expect("one run");
        assert_eq!(window.bytes().len(), PAGE);
        window.bytes().fill(0x5a);
        drop(window);
        let (second, third) = (page_bytes(a[1]), page_bytes(a[2]));
        assert!(second[..3].iter().all(|&b| b == 0));
        assert!(second[3..].iter().all(|&b| b == 0x5a));
        assert!(third[..3].iter().all(|&b| b == 0x5a));
        assert!(third[3..].iter().all(|&b| b == 0));
        // Several runs, or an unknown page: no window.
        assert!(page_window(&[a[0], b[0]], 0, PAGE + 1).is_none());
        assert!(page_window(&[a[1], a[0]], 0, PAGE + 1).is_none());
        assert!(page_window(&[0x10], 0, 1).is_none());
        // One page of several is still one run.
        assert!(page_window(&[a[0], b[0]], 0, PAGE).is_some());
        assert_eq!(XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    #[test]
    fn gpu_protection_covers_whole_host_pages() {
        assert_eq!(page_aligned_range(0, 0x1000), None);
        assert_eq!(page_aligned_range(0x1_0000, 0), None);
        assert_eq!(page_aligned_range(0x1_0000, 0x1000), Some((0x1_0000, 0x1000)));
        assert_eq!(page_aligned_range(0x1_0123, 1), Some((0x1_0000, 0x1000)));
        assert_eq!(page_aligned_range(0x1_0f00, 0x200), Some((0x1_0000, 0x2000)));
        assert_eq!(page_aligned_range(usize::MAX - 0x10, 0x100), None);
    }

    #[test]
    fn gpu_protection_read_only_only_without_a_writable_bit() {
        assert_eq!(classify_gpu_protection(PAGE_READWRITE | PAGE_GRAPHICS_READONLY), GpuProtection::ReadOnly);
        assert_eq!(classify_gpu_protection(PAGE_READWRITE | PAGE_GRAPHICS_EXECUTE_READ), GpuProtection::ReadOnly);
        assert_eq!(classify_gpu_protection(PAGE_READWRITE | PAGE_GRAPHICS_READWRITE), GpuProtection::Clear);
        assert_eq!(classify_gpu_protection(PAGE_READWRITE | PAGE_GRAPHICS_EXECUTE_READWRITE), GpuProtection::Clear);
        assert_eq!(
            classify_gpu_protection(PAGE_READWRITE | PAGE_GRAPHICS_READONLY | PAGE_GRAPHICS_READWRITE),
            GpuProtection::Clear
        );
        assert_eq!(classify_gpu_protection(PAGE_READWRITE), GpuProtection::Clear);
        assert_eq!(classify_gpu_protection(PAGE_NOACCESS | PAGE_GRAPHICS_NOACCESS), GpuProtection::Keep);
    }

    /// The write-combined parts of a split placeholder are said to the GPU
    /// side, and forgotten when the reservation is released at its start.
    /// From ProjectLeonida/mandy f85d1790a7.
    #[test]
    fn placeholder_parts_are_said_write_combined_until_released() {
        let base = XMemVirtualAlloc(std::ptr::null_mut(), 4 * PAGE, MEM_RESERVE | PAGES_64K, GRAPHICS | ADDRESS_32BIT, PAGE_NOACCESS);
        assert!(!base.is_null());
        let at = |page: usize| base.wrapping_byte_add(page * PAGE);
        // CPU read-write; write-combined, GPU read-only; write-combined, GPU
        // read-write; cached, GPU read-write.
        for (page, protect) in [0x1004u32, 0x8404, 0x2404, 0x2004].into_iter().enumerate() {
            let p = XMemVirtualAlloc(at(page), PAGE, MEM_RESERVE | MEM_REPLACE_PLACEHOLDER | PAGES_64K, GRAPHICS | ADDRESS_32BIT, protect);
            assert_eq!(p, at(page));
        }
        let wc = |page: usize| victory_gpu::title_memory_is_write_combined(at(page) as usize, PAGE);
        assert_eq!((0..4).map(wc).collect::<Vec<_>>(), [false, true, true, false]);
        assert_ne!(title_virtual_free(base, 0, MEM_RELEASE), 0);
        assert_eq!((0..4).map(wc).collect::<Vec<_>>(), [false; 4], "forgotten with the reservation");
    }
}
