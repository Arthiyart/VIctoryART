//! Renderer port #1: the title's 32-bit graphics heap as the card's own
//! memory (`VICTORY_PORT_CONSTANTS`, off by default).
//!
//! What the title does (game_scarlett_master.exe, the routine at image
//! +0x1e86440, reached at its start): one `XMemVirtualAlloc` of the five
//! sizes it is given together (kind 0x42000: a reservation of 64 KiB
//! pages, flags 7: graphics memory below 4 GiB, 185 MB at 0x34310000 in
//! every run so far), split into five placeholders (`VirtualFree` with
//! `MEM_PRESERVE_PLACEHOLDER`), each turned into graphics memory of its own
//! protection (`XMemVirtualAlloc`, kind 0x20406000, flags 0x27); then ONE
//! `XMemAllocatePhysicalPages` for all their pages and five
//! `XMemMapPhysicalPages`, in order, each from the next page of that one
//! array. `xmem` makes one section of all the pages, so the whole
//! reservation is one stretch of one section: views that follow one
//! another in memory and in the section alike. The title's 174 MB buffer at
//! 0x34e10000 (where its ring of constants lies, and what the skinning
//! passes write through one view of all of it) is in it; it is never
//! tile-mapped (`CopyPageMappings` maps the GPU heap's pages, not these).
//!
//! What the layer did with it: a host copy in the card's memory, the title's
//! writes found and sent up (17 MB a frame in ~600 pieces), what shaders
//! wrote fetched back and merged, and every constant buffer read out of it
//! (~6,000 fills a frame) either waited for flights or done on the card
//! from the copy.
//!
//! What is done here instead: the stretch is mapped once more, at an
//! address of ours (a view of the same section: the same physical pages),
//! and opened as a host heap there (`OpenExistingHeapFromAddress1`); title
//! buffers and windows of title memory in it are buffers placed in that
//! heap ([`crate::shadow::Shadow`]'s in-place form): the card reads and
//! writes the title's bytes where the title wrote them. Nothing is tracked,
//! sent up, fetched back or compared for it, and no compare or hash pass
//! of ours ever runs over it (they are for copies in the card's memory:
//! one such pass over memory shared with the PC removed the device on
//! another tree). No tile mapping is ever made into this heap (that removes
//! the device).
//!
//! Why our own view: a heap opened from an address holds the pages it was
//! opened on: the title could not unmap, decommit or protect them while it
//! stands. Opened on our view, the title's own views stay free to change.
//! When the title maps other pages at such an address, what is in place
//! there is let go (`crate::inplace::title_memory_freeing`) and the region
//! forgotten; the view of ours stays (shortcut: it is never unmapped, a
//! few hundred MB of address space at most).
//!
//! What it assumes: the CPU steps of ours that read this memory at
//! submission (fills of constant buffers, the title's buffer copies done on
//! the CPU) read what the title's CPU wrote, not what a submission still in
//! the air writes there: in place nothing tells the flights' writes, so
//! nothing waits for them. The title's constants are its CPU's; how many
//! such steps there are is on the frame-rate line ([`log`]).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;
use windows_sys::Win32::System::Memory as mem;

use crate::inplace::{Placed, cover, stretch};

const K64: u64 = 64 << 10;

/// The ported memory lies below this: the title's graphics memory for
/// 32-bit addresses, which only that heap is.
const LOW: u64 = 1 << 32;

/// The most bytes of one region: its pages are locked into the PC's memory
/// while the heap stands.
const MOST: u64 = 512 << 20;

/// `VICTORY_PORT_CONSTANTS`: `1` turns renderer port #1 on (title buffers
/// and windows of title memory in the title's 32-bit graphics memory, view
/// memory that is one stretch of a section, used in place); unset or
/// anything else: off, everything as before.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // Read once, here: the switch of renderer port #1.
    *ON.get_or_init(|| std::env::var("VICTORY_PORT_CONSTANTS").is_ok_and(|v| v.trim() == "1"))
}

/// A stretch of title memory opened as a heap through a view of ours.
struct Region {
    start: u64,
    end: u64,
    heap: ID3D12Heap,
    /// A hot region's view ([`hot_on`]): made for it alone, unmapped once
    /// the region and everything placed in it are gone. `None` below 4 GiB
    /// (that view stays mapped for good). After `heap`, so it goes after it.
    view: Option<Arc<OwnView>>,
}

// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Region {}

/// A view of ours of title pages, made for one hot region ([`hot_on`]).
/// Unmapped when the last holder goes: the region, and every in-place copy
/// placed in its heap (`crate::shadow::Shadow`'s last field), after the
/// heap and the buffers have been released. A heap opened from an address
/// holds its pages while it stands, and the unmapping fails then: such a
/// view is left mapped, and counted.
struct OwnView(usize);

impl Drop for OwnView {
    fn drop(&mut self) {
        // SAFETY: our own view, mapped in `open_hot_region`; nothing of ours
        // reads it.
        let ok = unsafe { mem::UnmapViewOfFile(mem::MEMORY_MAPPED_VIEW_ADDRESS { Value: self.0 as *mut _ }) } != 0;
        HOT[if ok { H_UNMAPPED } else { H_KEPT }].fetch_add(1, Ordering::Relaxed);
    }
}

static REGIONS: Mutex<Vec<Region>> = Mutex::new(Vec::new());

/// The lowest start and highest end of every region (both 0: none), for a
/// quick look on the paths that run thousands of times a frame.
static BOUNDS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Since the start: regions opened, their bytes; title buffers and windows
/// placed; refused because the memory is not one stretch of a section,
/// not committed, refused by the host; regions forgotten because the title
/// mapped other pages there. Then, since the last line: fills read out of
/// ported memory on the CPU, their bytes, buffer copies on the CPU that
/// touch it, their bytes.
static STATS: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];

/// Whether `[at, at + len)` may be ported: in the title's 32-bit graphics
/// memory.
pub(crate) fn wanted(at: u64, len: u64) -> bool {
    on() && at.checked_add(len).is_some_and(|end| end <= LOW && len > 0)
}

// Hot memory above 4 GiB (`VICTORY_PORT_HOT=1`, off by default).
//
// The copies' census (`VICTORY_COPY_CENSUS=1`) of a drive in base mode:
// ~80 MB copied per frame, 60 of them into buffers in the card's memory
// (write-combined title memory above 4 GiB: buffers of 1-24 MB, one MiB of
// them refreshed and copied up to 14 times a frame), and of the sampled
// bytes copied 0-2% held another value. These are the title's rings: its
// CPU writes them, the card reads them about once. Each refresh is a write
// watch asking, a CPU copy, and for a card copy a copy on the card.
//
// Here such a buffer (or window) is used in place as the title's 32-bit
// heap is: its pages are mapped once more at an address of ours and opened
// as a host heap there, the buffer placed in it. The card reads the bytes
// over the bus where the title wrote them; nothing is asked, copied, sent
// up or fetched back. Unlike below 4 GiB the view holds the buffer's pages
// alone, never the whole stretch (opening locks the pages into the PC's
// memory, and the stretches up there are the title's page pool, GBs), and
// it is unmapped once nothing holds it (the title remaps page-pool memory).
//
// `VICTORY_INPLACE` never reached these: buffers in the card's memory are
// left out of it (`shadow::make_copy`'s `big`), and it takes private memory
// alone, not views.
//
// Idea from Vesper (monte-alt/vesper, `VESPER_INPLACE_HOT`); written here
// from the idea, not from its code.
//
// What it assumes: as port 1 (above), and that the title does not rewrite
// such memory while a frame in flight still reads it (its own fences say
// when the card is done, as on the console). A copy taken at submission
// hid that; in place nothing does.

/// `VICTORY_PORT_HOT`: `1` puts hot title memory above 4 GiB in place
/// (buffers and windows that [`hot_wanted`] takes); unset or `0`: off.
pub(crate) fn hot_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_PORT_HOT"))
}

/// The most bytes in hot regions at once (`VICTORY_PORT_HOT_MB`, 256): their
/// pages are locked into the PC's memory while a region stands.
fn hot_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| std::env::var("VICTORY_PORT_HOT_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(256) << 20)
}

/// The largest buffer or window put in place hot (`VICTORY_PORT_HOT_MAX_MB`,
/// 32): a bigger one is likelier read many times a frame, which in place is
/// over the bus each time.
fn hot_largest() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| std::env::var("VICTORY_PORT_HOT_MAX_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(32) << 20)
}

/// `VICTORY_PORT_HOT_ONLY`: memory classes and ranges, written as
/// `VICTORY_INPLACE_ONLY` is (`crate::inplace::Only`); a buffer or window is
/// taken if its class is named or it touches a named range (the census
/// names MiB, which buffers straddle). Unset: nothing is taken
/// ([`hot_wanted`]).
fn hot_only() -> Option<&'static crate::inplace::Only> {
    static ONLY: std::sync::OnceLock<Option<crate::inplace::Only>> = std::sync::OnceLock::new();
    ONLY.get_or_init(|| std::env::var("VICTORY_PORT_HOT_ONLY").ok().and_then(|v| crate::inplace::Only::parse(&v))).as_ref()
}

/// Bytes in hot regions now.
static HOT_BYTES: AtomicU64 = AtomicU64::new(0);

/// Hot regions since the start: opened, buffers and windows placed, turned
/// down over [`hot_most`], not one stretch of a section, refused (not
/// committed, the host, no buffer), views unmapped, views left mapped (the
/// unmapping failed), regions forgotten. [`H_ASKED`]: since the last line,
/// asks taken by [`hot_wanted`].
static HOT: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
/// Turned down: pages shown at other addresses too.
const H_ALIASED: usize = 9;
const H_OPENED: usize = 0;
const H_PLACED: usize = 1;
const H_OVER: usize = 2;
const H_NOT_VIEW: usize = 3;
const H_REFUSED: usize = 4;
const H_UNMAPPED: usize = 5;
const H_KEPT: usize = 6;
const H_ASKED: usize = 7;
const H_FORGOTTEN: usize = 8;

/// Whether `[at, at + len)` is hot memory to put in place ([`hot_on`]):
/// above 4 GiB, no bigger than [`hot_largest`], and taken by
/// [`hot_only`].
///
/// Run g16 (no list: every write-combined buffer, first come) put 112
/// buffers, 145 MB, in place, most of them small ones made while the world
/// loaded, not the rings the census names; the load took longer and the
/// title drew 11,000 draws a frame where it draws 1,500. Without a list
/// nothing is taken now, and windows never are (loose memory other copies
/// may overlap; buffers are what the census names).
fn hot_wanted(at: u64, len: u64, window: bool) -> bool {
    if !hot_on() || window || len == 0 || at < LOW || len > hot_largest() {
        return false;
    }
    let Some(only) = hot_only() else {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::warn!("VICTORY_PORT_HOT=1 without VICTORY_PORT_HOT_ONLY: nothing is put in place (name the census's MiB)"));
        return false;
    };
    only.touches(at, len, crate::shadow::class_at(at))
}

/// Title memory `[start, start + len)` in place, if [`wanted`] and the
/// memory is one stretch of a section: a buffer placed in the region's
/// heap; or, with [`hot_on`], hot memory above 4 GiB ([`hot_wanted`]).
/// `None` leaves the caller to do what it did before.
pub(crate) fn place_for(start: u64, len: u64, window: bool) -> Option<Placed> {
    if !wanted(start, len) {
        return if hot_wanted(start, len, window) { hot_place_for(start, len, window) } else { None };
    }
    let host = crate::host::host()?;
    match place_in(&host.device, start, len) {
        Ok(placed) => {
            crate::inplace::counted(window, len);
            let n = STATS[2].fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 32 || n.is_power_of_two() {
                tracing::info!(
                    start = format_args!("{start:#x}"),
                    len,
                    window,
                    "renderer port 1: title memory in place, read and written by the card where the title has it"
                );
            }
            Some(placed)
        }
        Err((at, why)) => {
            let n = STATS[at].fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                tracing::warn!(start = format_args!("{start:#x}"), len, window, why, "renderer port 1: title memory not in place, a copy as before");
            }
            None
        }
    }
}

/// [`place_for`]'s work: the region holding the pages of `[start, start +
/// len)`, opened if none does, and a buffer placed in it. `Err` with the
/// statistic to count and why.
pub(crate) fn place_in(device: &ID3D12Device, start: u64, len: u64) -> Result<Placed, (usize, String)> {
    let at = start & !(K64 - 1);
    let end = (start + len.max(1)).next_multiple_of(K64);
    let mut regions = REGIONS.lock().unwrap_or_else(|e| e.into_inner());
    let i = match regions.iter().position(|r| r.start <= at && end <= r.end) {
        Some(i) => i,
        None => {
            let region = open_region(device, at, end)?;
            regions.push(region);
            let n = regions.len() - 1;
            let r = &regions[n];
            STATS[0].fetch_add(1, Ordering::Relaxed);
            STATS[1].fetch_add(r.end - r.start, Ordering::Relaxed);
            bounds(&regions);
            n
        }
    };
    let region = &regions[i];
    let buffer = crate::inplace::place(device, &region.heap, at - region.start, end - at).map_err(|e| (6, format!("no buffer placed in the region: {e}")))?;
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() } + (start - at);
    Ok(Placed { buffer, heap: region.heap.clone(), gpu, bias: start - at, view: None })
}

/// [`place_for`] of hot memory ([`hot_wanted`]): in a hot region, opened on
/// a view of ours of its pages alone if no region holds it yet.
fn hot_place_for(start: u64, len: u64, window: bool) -> Option<Placed> {
    HOT[H_ASKED].fetch_add(1, Ordering::Relaxed);
    let at = start & !(K64 - 1);
    let end = (start + len).next_multiple_of(K64);
    // View memory alone (known from the runtime without asking Windows):
    // private memory would be opened on the title's own pages, which it
    // then could not free or protect.
    if stretch(at as usize, (end - at) as usize).is_none() {
        HOT[H_NOT_VIEW].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    // Pages the title shows at other addresses too: what shaders write in
    // place reaches them with nothing noted (no landing, no journal note),
    // so a copy, window or texture made at another address would keep the
    // old bytes. Left as copies.
    if crate::inplace::any_shown_elsewhere(at as usize, end as usize) {
        HOT[H_ALIASED].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let host = crate::host::host()?;
    match hot_place_in(&host.device, start, len) {
        Ok(placed) => {
            crate::inplace::counted(window, len);
            let n = HOT[H_PLACED].fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 32 || n.is_power_of_two() {
                tracing::info!(
                    start = format_args!("{start:#x}"),
                    len,
                    window,
                    "renderer port 1, hot memory (VICTORY_PORT_HOT=1): title memory above 4 GiB in place, read by the card where the title wrote it"
                );
            }
            Some(placed)
        }
        Err((stat, why)) => {
            let n = HOT[stat].fetch_add(1, Ordering::Relaxed) + 1;
            if stat != H_OVER && (n <= 8 || n.is_power_of_two()) {
                tracing::warn!(start = format_args!("{start:#x}"), len, window, why, "renderer port 1, hot memory: not in place, a copy as before");
            }
            None
        }
    }
}

/// [`hot_place_for`]'s work: the region holding `[start, start + len)`,
/// opened on its 64 KiB pages alone if none does, and a buffer placed in
/// it. `Err` with the [`HOT`] statistic to count and why.
fn hot_place_in(device: &ID3D12Device, start: u64, len: u64) -> Result<Placed, (usize, String)> {
    let at = start & !(K64 - 1);
    let end = (start + len.max(1)).next_multiple_of(K64);
    let mut regions = REGIONS.lock().unwrap_or_else(|e| e.into_inner());
    let i = match regions.iter().position(|r| r.view.is_some() && r.start <= at && end <= r.end) {
        Some(i) => i,
        None => {
            if HOT_BYTES.load(Ordering::Relaxed) + (end - at) > hot_most() {
                return Err((H_OVER, "over VICTORY_PORT_HOT_MB".to_owned()));
            }
            let region = open_hot_region(device, at, end)?;
            HOT_BYTES.fetch_add(end - at, Ordering::Relaxed);
            HOT[H_OPENED].fetch_add(1, Ordering::Relaxed);
            regions.push(region);
            bounds(&regions);
            regions.len() - 1
        }
    };
    let region = &regions[i];
    let buffer = crate::inplace::place(device, &region.heap, at - region.start, end - at).map_err(|e| (H_REFUSED, format!("no buffer placed in the region: {e}")))?;
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() } + (start - at);
    let view = region.view.clone().map(|v| v as Arc<dyn std::any::Any + Send + Sync>);
    Ok(Placed { buffer, heap: region.heap.clone(), gpu, bias: start - at, view })
}

/// Opens `[at, end)` (64 KiB aligned, in one stretch of a section) as a heap
/// through a view of ours of those pages alone.
fn open_hot_region(device: &ID3D12Device, at: u64, end: u64) -> Result<Region, (usize, String)> {
    let Some((first, _, section, offset)) = stretch(at as usize, (end - at) as usize) else {
        return Err((H_NOT_VIEW, "not one stretch of a section".to_owned()));
    };
    let offset = offset + (at - first as u64);
    if !offset.is_multiple_of(K64) {
        return Err((H_NOT_VIEW, format!("the section offset {offset:#x} is not on 64 KiB")));
    }
    let bytes = end - at;
    // SAFETY: the section of a view the title has; the runtime keeps its
    // handle open while a view of it is there, and the range is inside it.
    let view = unsafe { mem::MapViewOfFile(section as _, mem::FILE_MAP_WRITE, (offset >> 32) as u32, offset as u32, bytes as usize) }.Value as usize;
    if view == 0 {
        return Err((H_REFUSED, format!("no view of the pages: {}", std::io::Error::last_os_error())));
    }
    // From here the view is unmapped when this goes, unless a region keeps it.
    let view = Arc::new(OwnView(view));
    if !committed(view.0, bytes as usize) {
        return Err((H_REFUSED, "pages not committed".to_owned()));
    }
    match crate::inplace::open(device, crate::inplace::From::Part(view.0, bytes as usize)) {
        Ok(heap) => Ok(Region { start: at, end, heap, view: Some(view) }),
        Err(e) => Err((H_REFUSED, format!("refused by the host: {e}"))),
    }
}

/// Opens the stretch around `[at, end)` (64 KiB aligned) as a heap through
/// a view of ours of the same pages.
fn open_region(device: &ID3D12Device, at: u64, end: u64) -> Result<Region, (usize, String)> {
    let Some((first, bytes, section, offset)) = stretch(at as usize, (end - at) as usize) else {
        return Err((3, format!("not one stretch of a section: {:?}", cover(at as usize, (end - at) as usize))));
    };
    // The whole stretch, kept to what may be ported: the next buffer in it
    // finds the region made.
    let (mut first, mut bytes, mut offset) = (first as u64, bytes as u64, offset);
    if first < LOW && first + bytes > LOW {
        bytes = LOW.saturating_sub(first);
    }
    if bytes > MOST {
        // Only what was asked for.
        offset += at - first;
        (first, bytes) = (at, end - at);
    }
    if bytes > MOST {
        return Err((3, format!("{bytes:#x} bytes, over the most of a region")));
    }
    if first > at || first + bytes < end || offset % K64 != 0 {
        return Err((3, format!("the stretch {first:#x}+{bytes:#x} does not hold it")));
    }
    // SAFETY: the section of a view the title has; the runtime keeps its
    // handle open while a view of it is there, and the range is inside it.
    let view = unsafe { mem::MapViewOfFile(section as _, mem::FILE_MAP_WRITE, (offset >> 32) as u32, offset as u32, bytes as usize) }.Value as usize;
    if view == 0 {
        return Err((5, format!("no view of the stretch: {}", std::io::Error::last_os_error())));
    }
    let unmap = || {
        // SAFETY: our own view, nothing opened on it.
        unsafe { mem::UnmapViewOfFile(mem::MEMORY_MAPPED_VIEW_ADDRESS { Value: view as *mut _ }) };
    };
    if !committed(view, bytes as usize) {
        unmap();
        return Err((4, "pages of the stretch are not committed".to_owned()));
    }
    match crate::inplace::open(device, crate::inplace::From::Part(view, bytes as usize)) {
        Ok(heap) => {
            tracing::info!(
                start = format_args!("{first:#x}"),
                bytes,
                section = format_args!("{section:#x}"),
                offset = format_args!("{offset:#x}"),
                view = format_args!("{view:#x}"),
                "renderer port 1: a stretch of the title's graphics memory opened as a host heap through a view of ours"
            );
            // shortcut: the view stays mapped for good (the heap holds its
            // pages while anything names it).
            Ok(Region { start: first, end: first + bytes, heap, view: None })
        }
        Err(e) => {
            unmap();
            Err((5, format!("refused by the host: {e}")))
        }
    }
}

/// Whether every page of `[at, at + len)` is committed.
fn committed(at: usize, len: usize) -> bool {
    let mut here = at;
    while here < at + len {
        // SAFETY: plain data filled in by the query.
        let mut info: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { mem::VirtualQuery(here as *const _, &mut info, size_of_val(&info)) } == 0 || info.State != mem::MEM_COMMIT {
            return false;
        }
        here = (info.BaseAddress as usize).saturating_add(info.RegionSize);
    }
    true
}

fn bounds(regions: &[Region]) {
    let lo = regions.iter().map(|r| r.start).min().unwrap_or(0);
    let hi = regions.iter().map(|r| r.end).max().unwrap_or(0);
    BOUNDS[0].store(lo, Ordering::Relaxed);
    BOUNDS[1].store(hi, Ordering::Relaxed);
}

/// The title maps other pages at `[at, at + len)`: the regions over it are
/// forgotten (what is placed in them is let go by the caller).
pub(crate) fn forget(at: usize, len: usize) {
    let (at, end) = (at as u64, (at as u64).saturating_add(len as u64));
    if BOUNDS[1].load(Ordering::Relaxed) <= at || BOUNDS[0].load(Ordering::Relaxed) >= end {
        return;
    }
    let mut regions = REGIONS.lock().unwrap_or_else(|e| e.into_inner());
    let before = regions.len();
    regions.retain(|r| {
        let keep = r.end <= at || r.start >= end;
        if !keep && r.view.is_some() {
            HOT_BYTES.fetch_sub(r.end - r.start, Ordering::Relaxed);
            HOT[H_FORGOTTEN].fetch_add(1, Ordering::Relaxed);
        }
        keep
    });
    STATS[7].fetch_add((before - regions.len()) as u64, Ordering::Relaxed);
    bounds(&regions);
}

/// Whether `[at, at + len)` touches ported memory (a quick look).
pub(crate) fn touches(at: usize, len: usize) -> bool {
    let hi = BOUNDS[1].load(Ordering::Relaxed);
    hi != 0 && (at as u64) < hi && (at as u64).saturating_add(len as u64) > BOUNDS[0].load(Ordering::Relaxed)
}

/// A fill of upload memory read `len` bytes at `src` on the CPU.
pub(crate) fn filled(src: usize, len: usize) {
    if touches(src, len) {
        STATS[9].fetch_add(1, Ordering::Relaxed);
        STATS[10].fetch_add(len as u64, Ordering::Relaxed);
    }
}

/// A title buffer copy was done on the CPU.
pub(crate) fn copied(dst: usize, src: usize, len: usize) {
    if touches(dst, len) || touches(src, len) {
        STATS[11].fetch_add(1, Ordering::Relaxed);
        STATS[12].fetch_add(len as u64, Ordering::Relaxed);
    }
}

/// For the frame-rate line: what is in place, and what of ours read or
/// wrote it on the CPU per frame.
pub(crate) fn log(frames: f64) {
    if hot_on() {
        let h: Vec<u64> = HOT.iter().map(|s| s.load(Ordering::Relaxed)).collect();
        tracing::info!(
            "renderer port 1, hot memory (VICTORY_PORT_HOT=1): {} MB in hot regions now (VICTORY_PORT_HOT_MB {}); since the start {} regions opened, \
             {} buffers and windows placed, {} regions forgotten (other pages mapped there), views {} unmapped and {} left mapped; turned down: \
             {} over the budget, {} not one stretch of a section, {} shown at other addresses too, {} refused; {:.1} asks per frame",
            HOT_BYTES.load(Ordering::Relaxed) >> 20,
            hot_most() >> 20,
            h[H_OPENED],
            h[H_PLACED],
            h[H_FORGOTTEN],
            h[H_UNMAPPED],
            h[H_KEPT],
            h[H_OVER],
            h[H_NOT_VIEW],
            h[H_ALIASED],
            h[H_REFUSED],
            HOT[H_ASKED].swap(0, Ordering::Relaxed) as f64 / frames,
        );
    }
    if !on() {
        return;
    }
    let s: Vec<u64> = STATS.iter().map(|s| s.load(Ordering::Relaxed)).collect();
    let per: Vec<f64> = STATS[9..].iter().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    tracing::info!(
        "renderer port 1 (VICTORY_PORT_CONSTANTS=1): {} regions of the title's graphics memory in place ({} MB), {} title buffers and windows placed in them \
         (no host copy, nothing sent up or fetched back for them); per frame on the CPU: {:.0} fills read out of them ({:.1} KB), {:.1} buffer copies \
         touching them ({:.1} KB); since the start refused: {} not one stretch of a section, {} not committed, {} by the host, {} no buffer; {} regions \
         forgotten (other pages mapped there)",
        s[0],
        s[1] >> 20,
        s[2],
        per[0],
        per[1] / 1024.0,
        per[2],
        per[3] / 1024.0,
        s[3],
        s[4],
        s[5],
        s[6],
        s[7],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only the title's 32-bit memory is asked for.
    #[test]
    fn only_memory_below_4_gib_is_wanted_with_the_switch() {
        // The switch is read once from the environment; tests do not set
        // it, so nothing is wanted.
        if !on() {
            assert!(!wanted(0x3431_0000, 0x1000));
        }
        let low = |at: u64, len: u64| at.checked_add(len).is_some_and(|end| end <= LOW && len > 0);
        assert!(low(0x34e1_0000, 0xae0_0000));
        assert!(!low(0xffff_0000, 0x2_0000));
        assert!(!low(0xe_1c80_0000, 0x1000));
        assert!(!low(u64::MAX, 2));
    }

    /// A stretch of a reserved section, mapped as `xmem` maps physical
    /// pages (views of consecutive pages in turn, committed), is opened
    /// through a view of ours: the card reads the bytes the title's views
    /// show, at the buffer's offset, and its writes show in them; a second
    /// buffer in the stretch is placed in the same region.
    #[test]
    fn warp_a_stretch_of_a_reserved_section_is_used_in_place_through_a_view_of_ours() {
        let _turn = crate::indirect::tests::warp_turn();
        let Some(device) = crate::inplace::tests::warp() else { return };
        if windows::core::Interface::cast::<ID3D12Device13>(&device).is_err() {
            return;
        }
        const K: usize = 64 << 10;
        // SAFETY (the whole test): the section, placeholder and views made
        // here.
        unsafe {
            let process = windows_sys::Win32::System::Threading::GetCurrentProcess();
            let section = mem::CreateFileMappingW(
                windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE,
                std::ptr::null(),
                mem::PAGE_READWRITE | mem::SEC_RESERVE,
                0,
                8 * K as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let hole = mem::VirtualAlloc2(process, std::ptr::null(), 8 * K, mem::MEM_RESERVE | mem::MEM_RESERVE_PLACEHOLDER, mem::PAGE_NOACCESS, std::ptr::null_mut(), 0)
                .cast::<u8>();
            assert!(!hole.is_null());
            // Two views, pages 0..3 and 3..8 of the section, in turn.
            mem::VirtualFree(hole.cast(), 3 * K, mem::MEM_RELEASE | mem::MEM_PRESERVE_PLACEHOLDER);
            let mut views = Vec::new();
            for (page, n) in [(0usize, 3usize), (3, 5)] {
                let view = mem::MapViewOfFile3(section, process, hole.add(page * K).cast(), (page * K) as u64, n * K, mem::MEM_REPLACE_PLACEHOLDER, mem::PAGE_READWRITE, std::ptr::null_mut(), 0);
                assert!(!view.Value.is_null(), "{}", std::io::Error::last_os_error());
                assert!(!mem::VirtualAlloc(view.Value, n * K, mem::MEM_COMMIT, mem::PAGE_READWRITE).is_null());
                crate::inplace::title_memory_view(view.Value as usize, n * K, section as usize, (page * K) as u64);
                views.push(view);
            }
            let base = hole as u64;
            let (start, len) = (base + K as u64 + 0x40, 5 * K as u64);
            let placed = place_in(&device, start, len).unwrap_or_else(|e| panic!("not placed: {e:?}"));
            assert_eq!(placed.bias, 0x40);
            let mut rig = crate::inplace::Rig::new(&device).unwrap();
            for (i, b) in std::slice::from_raw_parts_mut(start as *mut u8, len as usize).iter_mut().enumerate() {
                *b = (i * 7 + 3) as u8;
            }
            let got = rig.fetch(&placed.buffer, placed.bias, len as usize).unwrap();
            assert!(got == std::slice::from_raw_parts(start as *const u8, len as usize), "the card reads the title's bytes, across both views");
            rig.store(&placed.buffer, placed.bias + 3 * K as u64, &[0x5a; 256]).unwrap();
            assert!(std::slice::from_raw_parts((start + 3 * K as u64) as *const u8, 256).iter().all(|&b| b == 0x5a), "the card's write shows in the title's view");
            // Another buffer in the same stretch: the same region.
            let regions = REGIONS.lock().unwrap().len();
            let second = place_in(&device, base + 6 * K as u64, 100).unwrap_or_else(|e| panic!("not placed: {e:?}"));
            assert_eq!(REGIONS.lock().unwrap().len(), regions, "one region for the stretch");
            assert_eq!(second.bias, 0);
            // The title's views may change under the heap.
            drop((placed, second));
            forget(base as usize, 8 * K);
            for view in views {
                assert!(mem::UnmapViewOfFile2(process, view, mem::MEM_PRESERVE_PLACEHOLDER) != 0, "the title's own view can be unmapped");
            }
            crate::inplace::views_gone(base as usize, 8 * K);
            mem::VirtualFree(hole.cast(), 0, mem::MEM_RELEASE);
            mem::VirtualFree(hole.add(3 * K).cast(), 0, mem::MEM_RELEASE);
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    /// Hot memory (`VICTORY_PORT_HOT`): a buffer in a stretch of a section
    /// is opened on a view of its own pages alone, not the stretch; the card
    /// reads the title's bytes and its writes show in them; a window inside
    /// it shares the region; once the region is forgotten and both are let
    /// go, the view of ours is unmapped and the budget given back.
    #[test]
    fn warp_hot_memory_is_opened_on_its_own_pages_and_the_view_goes_with_it() {
        let _turn = crate::indirect::tests::warp_turn();
        let Some(device) = crate::inplace::tests::warp() else { return };
        if windows::core::Interface::cast::<ID3D12Device13>(&device).is_err() {
            return;
        }
        const K: usize = 64 << 10;
        // SAFETY (the whole test): the section, placeholder and view made
        // here.
        unsafe {
            let process = windows_sys::Win32::System::Threading::GetCurrentProcess();
            let section = mem::CreateFileMappingW(
                windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE,
                std::ptr::null(),
                mem::PAGE_READWRITE | mem::SEC_RESERVE,
                0,
                8 * K as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let hole = mem::VirtualAlloc2(process, std::ptr::null(), 8 * K, mem::MEM_RESERVE | mem::MEM_RESERVE_PLACEHOLDER, mem::PAGE_NOACCESS, std::ptr::null_mut(), 0)
                .cast::<u8>();
            assert!(!hole.is_null());
            let view = mem::MapViewOfFile3(section, process, hole.cast(), 0, 8 * K, mem::MEM_REPLACE_PLACEHOLDER, mem::PAGE_READWRITE, std::ptr::null_mut(), 0);
            assert!(!view.Value.is_null(), "{}", std::io::Error::last_os_error());
            assert!(!mem::VirtualAlloc(view.Value, 8 * K, mem::MEM_COMMIT, mem::PAGE_READWRITE).is_null());
            crate::inplace::title_memory_view(view.Value as usize, 8 * K, section as usize, 0);
            let base = hole as u64;
            let (start, len) = (base + 2 * K as u64 + 0x100, 3 * K as u64);
            let (bytes_before, unmapped_before) = (HOT_BYTES.load(Ordering::Relaxed), HOT[H_UNMAPPED].load(Ordering::Relaxed));
            let placed = hot_place_in(&device, start, len).unwrap_or_else(|e| panic!("not placed: {e:?}"));
            assert_eq!(placed.bias, 0x100);
            assert!(placed.view.is_some(), "the view goes with the copy");
            assert_eq!(HOT_BYTES.load(Ordering::Relaxed) - bytes_before, 4 * K as u64, "the buffer's pages alone, not the stretch");
            let mut rig = crate::inplace::Rig::new(&device).unwrap();
            for (i, b) in std::slice::from_raw_parts_mut(start as *mut u8, len as usize).iter_mut().enumerate() {
                *b = (i * 5 + 1) as u8;
            }
            let got = rig.fetch(&placed.buffer, placed.bias, len as usize).unwrap();
            assert!(got == std::slice::from_raw_parts(start as *const u8, len as usize), "the card reads the title's bytes");
            rig.store(&placed.buffer, placed.bias + K as u64, &[0xa5; 128]).unwrap();
            assert!(std::slice::from_raw_parts((start + K as u64) as *const u8, 128).iter().all(|&b| b == 0xa5), "the card's write shows in the title's view");
            // A window inside it: the same region.
            let regions = REGIONS.lock().unwrap().len();
            let window = hot_place_in(&device, base + 3 * K as u64, 100).unwrap_or_else(|e| panic!("not placed: {e:?}"));
            assert_eq!(REGIONS.lock().unwrap().len(), regions, "one region");
            drop(rig);
            forget(base as usize, 8 * K);
            assert_eq!(HOT_BYTES.load(Ordering::Relaxed), bytes_before, "the budget is given back");
            assert_eq!(HOT[H_UNMAPPED].load(Ordering::Relaxed), unmapped_before, "still held by what was placed");
            drop(placed);
            drop(window);
            assert_eq!(HOT[H_UNMAPPED].load(Ordering::Relaxed), unmapped_before + 1, "unmapped with the last holder");
            assert!(mem::UnmapViewOfFile2(process, view, mem::MEM_PRESERVE_PLACEHOLDER) != 0, "the title's own view can be unmapped");
            crate::inplace::views_gone(base as usize, 8 * K);
            mem::VirtualFree(hole.cast(), 0, mem::MEM_RELEASE);
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    /// The census names MiB; a hot buffer straddling one is taken.
    #[test]
    fn hot_only_ranges_take_what_overlaps_them() {
        let only = crate::inplace::Only::parse("0xfc8100000+1").unwrap();
        // A 1.5 MB buffer at 0xfc7f90000 holds part of that MiB.
        assert!(only.touches(0xf_c7f9_0000, 0x18_0000, 0));
        assert!(!only.takes(0xf_c7f9_0000, 0x18_0000, 0));
        assert!(!only.touches(0xf_c820_0000, 0x1000, 0), "past the MiB");
        assert!(!only.touches(0xf_c7f0_0000, 0x10_0000, 0), "ends where it begins");
        let wc = crate::inplace::Only::parse("wc").unwrap();
        assert!(wc.touches(0x10_0000_0000, 0x1000, crate::shadow::mem_class::WRITE_COMBINED));
    }
}
