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
    /// A hot region's pages: the section's handle and the offset of
    /// `start`'s page in it (the same pages at other addresses of the
    /// title's are found by these, [`share_for`]). `None` below 4 GiB.
    section: Option<(usize, u64)>,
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
/// memory, or in the graphics heap's twin (`crate::heap_twin`, whether or
/// not the port is on; never without `VICTORY_HEAP_TWIN=1`).
pub(crate) fn wanted(at: u64, len: u64) -> bool {
    on() && at.checked_add(len).is_some_and(|end| end <= LOW && len > 0) || len > 0 && crate::heap_twin::contains(at, len)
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
        // The pages of a hot buffer in place, seen at another address
        // (`VICTORY_PORT_HOT_SHARE=1`): placed in the same heap.
        if let Some(placed) = share_for(start, len, window) {
            return Some(placed);
        }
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
    // In the graphics heap's twin in the card's memory (`crate::heap_twin`,
    // `VICTORY_HEAP_TWIN=1`): placed there, not in a heap opened on the
    // title's pages. From codefloe.com/TrustNo1/Darner ea36ba9.
    if crate::heap_twin::contains(at, end - at) {
        return crate::heap_twin::place(device, at, end, start).map_err(|e| (6, format!("no buffer placed in the heap's twin: {e}")));
    }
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
    Ok(Placed { buffer, heap: region.heap.clone(), gpu, bias: start - at, view: None, shared: false })
}

/// `VICTORY_PORT_HOT_ALIASED`: `1` lets hot memory ([`hot_on`]) that is one
/// stretch of a section go in place though the title shows its pages at
/// other addresses too, when none of those is a destination of the GPU's
/// page-mapping copies ([`alias_mapped`]) and no page is shown in more than
/// `crate::watch::MANY_VIEWS` places; what shaders are declared to write
/// there is then noted written at every address of its pages once the
/// submission ran ([`wrote_in_place`]). Unset or `0`: such memory is left
/// as copies, as before.
///
/// After monte-alt/vesper 94799de91c (`exclude_alias`: the destinations of
/// `map_alias` kept as merged ranges and kept out of port 1); the notes of
/// the shaders' writes are ours.
pub(crate) fn hot_aliased_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| hot_on() && crate::switch::on("VICTORY_PORT_HOT_ALIASED"))
}

/// The destinations of the GPU's page-mapping copies (`map_alias` in the
/// runtime: pool pages mapped into the title's tiled heap), as merged
/// `[start, end)` ranges by start; kept for good (an address once a
/// destination stays one: the title streams into the same heap). Kept only
/// with [`hot_aliased_on`].
static ALIAS_DESTS: Mutex<std::collections::BTreeMap<u64, u64>> = Mutex::new(std::collections::BTreeMap::new());
/// The lowest start and highest end of [`ALIAS_DESTS`] (0, 0: none).
static ALIAS_DEST_BOUNDS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The GPU's page-mapping copies map pages at `[to, to + len)` (a source
/// given, not an unmapping): noted for [`hot_aliased_on`].
pub(crate) fn alias_mapped(to: u64, len: u64) {
    if !hot_aliased_on() || len == 0 {
        return;
    }
    note_alias_dest(to, len);
}

fn note_alias_dest(to: u64, len: u64) {
    let Some(end) = to.checked_add(len) else { return };
    let mut map = ALIAS_DESTS.lock().unwrap_or_else(|e| e.into_inner());
    if map.range(..=to).next_back().is_some_and(|(_, &b)| b >= end) {
        return;
    }
    let (mut lo, mut hi) = (to, end);
    if let Some((&a, &b)) = map.range(..=to).next_back()
        && b >= lo
    {
        lo = a;
        hi = hi.max(b);
        map.remove(&a);
    }
    while let Some((&a, &b)) = map.range(lo..=hi).next() {
        hi = hi.max(b);
        map.remove(&a);
    }
    map.insert(lo, hi);
    ALIAS_DEST_BOUNDS[0].store(map.first_key_value().map_or(0, |(&a, _)| a), Ordering::Relaxed);
    ALIAS_DEST_BOUNDS[1].store(map.last_key_value().map_or(0, |(_, &b)| b), Ordering::Relaxed);
}

/// Whether a byte of `[at, at + len)` was a destination of the GPU's
/// page-mapping copies ([`alias_mapped`]).
fn alias_dest(at: u64, len: u64) -> bool {
    let end = at.saturating_add(len.max(1));
    let hi = ALIAS_DEST_BOUNDS[1].load(Ordering::Relaxed);
    if hi == 0 || at >= hi || end <= ALIAS_DEST_BOUNDS[0].load(Ordering::Relaxed) {
        return false;
    }
    let map = ALIAS_DESTS.lock().unwrap_or_else(|e| e.into_inner());
    map.range(..end).next_back().is_some_and(|(_, &b)| b > at)
}

/// What the views say of the 64 KiB pages `[at, end)` of a hot buffer:
/// for the line of a refusal and for [`hot_aliased_on`]'s choice.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Survey {
    /// Runs of one section, page by page (a page no view shows ends one).
    runs: usize,
    /// Pages shown at other addresses too.
    aliased: usize,
    /// Pages shown in more than `MANY_VIEWS` places.
    many: usize,
    /// Pages (their own address or another of theirs) that were a
    /// destination of the GPU's page-mapping copies.
    dest: usize,
    /// The first page shown elsewhere, an address it is shown at, and
    /// whether that one was a page-mapping destination.
    first: Option<(u64, u64, bool)>,
    /// Whether the journal knows no write to any of the pages.
    fresh: bool,
}

/// [`Survey`] of the 64 KiB pages `[at, end)` as the title's views are now.
fn survey(at: u64, end: u64) -> Survey {
    let mut s = Survey { fresh: true, ..Survey::default() };
    let mut last: Option<(usize, u64)> = None;
    for page in (at..end).step_by(K64 as usize) {
        match cover(page as usize, K64 as usize) {
            crate::inplace::Cover::Run(section, offset) => {
                if last != Some((section, offset.wrapping_sub(K64))) {
                    s.runs += 1;
                }
                last = Some((section, offset));
            }
            _ => last = None,
        }
        if crate::watch::last_write(page as usize / crate::watch::PAGE) != 0 {
            s.fresh = false;
        }
        let shown = crate::inplace::pages_of(page as usize);
        let own_dest = alias_dest(page, K64);
        let others: Vec<u64> = shown.iter().map(|&p| p as u64).filter(|&p| p != page).collect();
        let other_dest = others.iter().any(|&p| alias_dest(p, K64));
        s.dest += usize::from(own_dest || other_dest);
        if others.is_empty() {
            continue;
        }
        s.aliased += 1;
        s.many += usize::from(shown.len() > crate::watch::MANY_VIEWS);
        if s.first.is_none() {
            s.first = Some((page, others[0], alias_dest(others[0], K64)));
        }
    }
    s
}

/// Whether [`hot_aliased_on`] lets memory with this [`Survey`] go in place:
/// no page shown in very many places (their other addresses are not all
/// known to the notes), and no page-mapping destination among its pages or
/// their other addresses (the title's tiled heap: textures placed over
/// pages streamed in, which our notes do not reach).
fn aliased_ok(s: &Survey) -> bool {
    s.many == 0 && s.dest == 0
}

/// Hot buffers ([`hot_aliased_on`]) placed though their pages are shown at
/// other addresses too, by start: their bytes. What shaders write in them is
/// noted ([`wrote_in_place`]); `crate::shadow::Shadow` asks
/// [`writes_noted`] when it is made.
static NOTED: Mutex<std::collections::BTreeMap<u64, u64>> = Mutex::new(std::collections::BTreeMap::new());

/// Whether what shaders write in the buffer placed at `[start, start +
/// len)` is to be noted ([`wrote_in_place`]).
pub(crate) fn writes_noted(start: u64, len: u64) -> bool {
    if !hot_aliased_on() {
        return false;
    }
    NOTED.lock().unwrap_or_else(|e| e.into_inner()).get(&start).is_some_and(|&n| n == len)
}

/// [`hot_aliased_on`]: since the start, buffers placed with pages shown
/// elsewhere, their bytes; refused for a page-mapping destination, for a
/// page in very many views. Since the last line: notes made, their bytes,
/// declared ranges taken as the whole buffer (not known, or past its end),
/// and other addresses of a page left out (in very many views by now).
static ALIASED: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
const A_PLACED: usize = 0;
const A_BYTES: usize = 1;
const A_DEST: usize = 2;
const A_MANY: usize = 3;
const A_NOTES: usize = 4;
const A_NOTED: usize = 5;
const A_WHOLE: usize = 6;
const A_MISSED: usize = 7;

/// A declared range of shaders' writes into such a buffer that is not known
/// or runs past it: the whole buffer is noted ([`wrote_in_place`]).
pub(crate) fn noted_whole() {
    ALIASED[A_WHOLE].fetch_add(1, Ordering::Relaxed);
}

/// After a submission ran: shaders were declared to write `ranges`
/// (`(address, end)`) of the buffer placed at `[start, start + len)`, in
/// place, through a view of ours. Nothing faulted and nothing was compared:
/// the pages are noted written by shaders beside the title's views
/// (`crate::watch::landed_beside`), here and at every other address of
/// their pages, so the copies, windows and textures there take them again.
/// (Noted whole: what in the range the shaders changed is not known.)
pub(crate) fn wrote_in_place(start: u64, len: u64, ranges: &[(usize, usize)]) {
    let (lo, hi) = (start as usize, (start + len) as usize);
    let mut spans: Vec<(usize, usize)> = ranges.iter().map(|&(a, b)| (a.max(lo), b.min(hi))).filter(|(a, b)| a < b).collect();
    if spans.is_empty() {
        return;
    }
    spans.sort_unstable();
    let mut joined: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
    for (a, b) in spans {
        match joined.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => joined.push((a, b)),
        }
    }
    let bytes: usize = joined.iter().map(|(a, b)| b - a).sum();
    if hot_share_on() {
        // Only where a copy holds the bytes ([`wrote_shared`]).
        wrote_shared(start, len, &joined);
        ALIASED[A_NOTES].fetch_add(1, Ordering::Relaxed);
        ALIASED[A_NOTED].fetch_add(bytes as u64, Ordering::Relaxed);
        return;
    }
    // The other addresses: `landed_beside` finds them itself while all the
    // views of a page are guarded together (`VICTORY_VIEW_GUARD`, on unless
    // 0); else they are named here.
    let mut all: Vec<(usize, usize)> = joined.iter().map(|&(a, b)| (a, b - a)).collect();
    let k = K64 as usize;
    for &(a, b) in &joined {
        for page in (a / k * k..b).step_by(k) {
            let shown = crate::inplace::pages_of(page);
            if shown.len() > crate::watch::MANY_VIEWS {
                ALIASED[A_MISSED].fetch_add((shown.len() - 1) as u64, Ordering::Relaxed);
                continue;
            }
            if crate::watch::view_guard() {
                continue;
            }
            let (from, to) = (a.max(page), b.min(page + k));
            for other in shown.into_iter().filter(|&p| p != page) {
                all.push((other + (from - page), to - from));
            }
        }
    }
    let mut pages: Vec<usize> = all.iter().flat_map(|&(at, n)| at / 4096..(at + n).div_ceil(4096)).collect();
    pages.sort_unstable();
    pages.dedup();
    crate::watch::landed_beside(&pages, &all);
    ALIASED[A_NOTES].fetch_add(1, Ordering::Relaxed);
    ALIASED[A_NOTED].fetch_add(bytes as u64, Ordering::Relaxed);
}

// Hot memory shared at its other addresses (`VICTORY_PORT_HOT_SHARE=1`).
//
// With `VICTORY_PORT_HOT_ALIASED=1` a hot buffer goes in place though the
// title shows its pages at other addresses too (a CPU view and a GPU view of
// one section). The title buffers and windows at those other addresses
// still got copies of their own, and what shaders wrote in place was noted
// at every address of the pages: each copy there took it again, 133 MB a
// frame in one drive (6 buffers, 140 MB, in place), and the refreshes ahead
// went from 12 to 17 ms a frame.
//
// Here such a buffer or window, if all its pages lie in a hot region (the
// same section, the same offsets), is a buffer placed in that region's heap
// at the right offset: the same memory the card already reads in place, no
// copy. And what shaders write in place is noted only where a copy still
// holds the bytes (a title buffer's or window's copy made before, a view's
// own copy, which cannot be placed off 64 KiB, another copy on the card, a
// texture); nowhere else.

/// `VICTORY_PORT_HOT_SHARE`: `1` (with [`hot_aliased_on`]) puts title
/// buffers and windows whose pages all lie in a hot region, seen at another
/// address, in that region's heap ([`share_for`]), and notes what shaders
/// write in place only where a copy holds the bytes ([`wrote_shared`]).
/// Unset or `0`: as before (copies there, every address noted).
pub(crate) fn hot_share_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| hot_aliased_on() && crate::switch::on("VICTORY_PORT_HOT_SHARE"))
}

/// What holds bytes noted in [`wrote_shared`]: a title buffer's copy, a
/// window's, a view's own (`crate::shadow::exact`), another copy on the
/// card (by address), a texture's staging.
pub(crate) const HELD_BUFFER: usize = 0;
pub(crate) const HELD_WINDOW: usize = 1;
pub(crate) const HELD_VIEW: usize = 2;
pub(crate) const HELD_CARD: usize = 3;
pub(crate) const HELD_TEXTURE: usize = 4;
const HELD_KINDS: usize = 5;

/// Placed by [`share_for`] and alive, by (start, bytes): how many.
static SHARES: Mutex<std::collections::BTreeMap<(u64, u64), usize>> = Mutex::new(std::collections::BTreeMap::new());
/// Of [`SHARES`]: how many, their bytes.
static SHARE_LIVE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// [`hot_share_on`]: since the start, placed at another address, their
/// bytes; left as copies (only partly over a hot region's pages); turned
/// down (a page-mapping destination, refused by the host); idle copies let
/// go to be placed so ([`wrote_shared`]). Since the last line: bytes not
/// noted because a placed buffer serves them, because nothing holds them;
/// bytes still noted, and by what holds them ([`HELD_BUFFER`]...).
static SHARE: [AtomicU64; 8 + HELD_KINDS] = [const { AtomicU64::new(0) }; 8 + HELD_KINDS];
const S_MADE: usize = 0;
const S_MADE_BYTES: usize = 1;
const S_PARTLY: usize = 2;
const S_REFUSED: usize = 3;
const S_RETIRED: usize = 4;
const S_SERVED: usize = 5;
const S_IDLE: usize = 6;
const S_NOTED: usize = 7;
const S_HELD: usize = 8;

/// Where `[at, end)` (64 KiB pages, the section `section` from `offset`)
/// lies against the hot regions, given as (start, end, section, offset of
/// start) or `None` for a region of another kind, by index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Over {
    /// In no region's pages.
    Nowhere,
    /// At a region's own addresses: its buffer's path, not a share.
    Own,
    /// Some pages in a region, not all.
    Partly,
    /// All in region `.0`'s pages, `.1` bytes into its heap.
    Inside(usize, u64),
}

fn over_regions(regions: impl IntoIterator<Item = Option<(u64, u64, usize, u64)>>, at: u64, end: u64, section: usize, offset: u64) -> Over {
    let bytes = end - at;
    let mut found = Over::Nowhere;
    for (i, region) in regions.into_iter().enumerate() {
        let Some((start, stop, s, from)) = region else { continue };
        let to = from + (stop - start);
        if s != section || offset >= to || offset + bytes <= from {
            continue;
        }
        if start <= at && end <= stop && at - start == offset - from {
            return Over::Own;
        }
        if from <= offset && offset + bytes <= to {
            if !matches!(found, Over::Inside(..)) {
                found = Over::Inside(i, offset - from);
            }
        } else if found == Over::Nowhere {
            found = Over::Partly;
        }
    }
    found
}

/// Where the title memory `[start, start + len)` lies against the hot
/// regions ([`Over`]), by the title's views as they are now; with the
/// region's heap and view when [`Over::Inside`].
fn share_over(start: u64, len: u64) -> (Over, Option<(ID3D12Heap, Option<Arc<OwnView>>, u64)>) {
    let Some(stop) = start.checked_add(len.max(1)) else { return (Over::Nowhere, None) };
    let (at, end) = (start & !(K64 - 1), stop.next_multiple_of(K64));
    let crate::inplace::Cover::Run(section, offset) = cover(at as usize, (end - at) as usize) else {
        return (Over::Nowhere, None);
    };
    if !offset.is_multiple_of(K64) {
        return (Over::Nowhere, None);
    }
    let regions = REGIONS.lock().unwrap_or_else(|e| e.into_inner());
    let over = over_regions(regions.iter().map(|r| r.view.as_ref().and(r.section).map(|(s, o)| (r.start, r.end, s, o))), at, end, section, offset);
    match over {
        Over::Inside(i, heap_offset) => (over, Some((regions[i].heap.clone(), regions[i].view.clone(), heap_offset))),
        _ => (over, None),
    }
}

/// [`hot_share_on`]: the title memory `[start, start + len)` (a title
/// buffer, or a window with `window`) in place, if all its pages are those
/// of a hot region seen at another address: a buffer placed in that
/// region's heap at their offset, the same memory the card reads in place
/// there. `None` (the caller goes on as before) if it is not, only in part
/// (counted), a destination of the GPU's page-mapping copies, or the host
/// refused.
fn share_for(start: u64, len: u64, window: bool) -> Option<Placed> {
    if !hot_share_on() || len == 0 || BOUNDS[1].load(Ordering::Relaxed) == 0 {
        return None;
    }
    let (over, found) = share_over(start, len);
    let (heap, view, heap_offset) = match (over, found) {
        (Over::Inside(..), Some(found)) => found,
        (Over::Partly, _) => {
            SHARE[S_PARTLY].fetch_add(1, Ordering::Relaxed);
            return None;
        }
        _ => return None,
    };
    let at = start & !(K64 - 1);
    let bytes = (start + len).next_multiple_of(K64) - at;
    // Pages the tiled heap is mapped over: what the title shows there is not
    // what its views say.
    if alias_dest(at, bytes) {
        SHARE[S_REFUSED].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let host = crate::host::host()?;
    let buffer = match crate::inplace::place(&host.device, &heap, heap_offset, bytes) {
        Ok(buffer) => buffer,
        Err(e) => {
            let n = SHARE[S_REFUSED].fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                tracing::warn!(start = format_args!("{start:#x}"), len, window, error = %e, "renderer port 1, hot memory shared (VICTORY_PORT_HOT_SHARE=1): not placed, a copy as before");
            }
            return None;
        }
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() } + (start - at);
    crate::inplace::counted(window, len);
    *SHARES.lock().unwrap_or_else(|e| e.into_inner()).entry((start, len)).or_insert(0) += 1;
    SHARE_LIVE[0].fetch_add(1, Ordering::Relaxed);
    SHARE_LIVE[1].fetch_add(len, Ordering::Relaxed);
    SHARE[S_MADE_BYTES].fetch_add(len, Ordering::Relaxed);
    let n = SHARE[S_MADE].fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 16 || n.is_power_of_two() {
        tracing::info!(
            start = format_args!("{start:#x}"),
            len,
            window,
            heap_offset = format_args!("{heap_offset:#x}"),
            "renderer port 1, hot memory shared (VICTORY_PORT_HOT_SHARE=1): the pages of a hot buffer in place, seen at another address, placed in its heap (no copy)"
        );
    }
    let view = view.map(|v| v as Arc<dyn std::any::Any + Send + Sync>);
    Some(Placed { buffer, heap, gpu, bias: start - at, view, shared: true })
}

/// Whether [`share_for`] would place `[start, start + len)` now (all its
/// pages in a hot region seen at another address).
pub(crate) fn could_share(start: u64, len: u64) -> bool {
    hot_share_on() && BOUNDS[1].load(Ordering::Relaxed) != 0 && matches!(share_over(start, len).0, Over::Inside(..))
}

/// What [`share_for`] placed is gone (`crate::shadow::Shadow`'s drop).
pub(crate) fn share_gone(start: u64, len: u64) {
    let mut shares = SHARES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(n) = shares.get_mut(&(start, len)) {
        *n -= 1;
        if *n == 0 {
            shares.remove(&(start, len));
        }
        SHARE_LIVE[0].fetch_sub(1, Ordering::Relaxed);
        SHARE_LIVE[1].fetch_sub(len, Ordering::Relaxed);
    }
}

/// Sorted `[start, end)` ranges, those that touch or overlap made one.
fn merged(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.retain(|(a, b)| a < b);
    ranges.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for (a, b) in ranges {
        match out.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// Bytes of `[a, b)` inside the (merged, sorted) `ranges`.
fn bytes_inside(a: u64, b: u64, ranges: &[(u64, u64)]) -> u64 {
    ranges.iter().map(|&(x, y)| b.min(y).saturating_sub(a.max(x))).sum()
}

/// The parts of `[a, b)` that copies hold (`held`: their `[start, end)` and
/// kind, [`HELD_BUFFER`]...), merged, each with the kind of the first copy
/// (by start, then kind) it was made from.
fn held_parts(a: u64, b: u64, mut held: Vec<(u64, u64, usize)>) -> Vec<(u64, u64, usize)> {
    held.retain(|&(x, y, _)| x < b && a < y);
    held.sort_unstable();
    let mut out: Vec<(u64, u64, usize)> = Vec::with_capacity(held.len());
    for (x, y, kind) in held {
        let (x, y) = (x.max(a), y.min(b));
        match out.last_mut() {
            Some(last) if x <= last.1 => last.1 = last.1.max(y),
            _ => out.push((x, y, kind)),
        }
    }
    out
}

/// [`wrote_in_place`] with [`hot_share_on`]: shaders wrote `joined` (merged
/// `(address, end)` ranges) of the buffer in place at `[start, start +
/// len)`. Every address of those bytes (here, and the other addresses of
/// their pages) is looked at: where a copy holds them they are noted
/// (`crate::watch::landed_at`), for that copy's bytes alone; where a buffer
/// placed in place serves them ([`share_for`], or this buffer), or nothing
/// holds them, nothing is noted (a copy made later takes the bytes as they
/// are then). Placed textures there are told all the same
/// (`crate::descriptor::host::remapped`). Copies of title buffers there that
/// nothing holds and that could be placed now are let go, to be placed the
/// next time they are asked for.
fn wrote_shared(start: u64, len: u64, joined: &[(usize, usize)]) {
    let k = K64 as usize;
    let mut spans: Vec<(u64, u64)> = joined.iter().map(|&(a, b)| (a as u64, b as u64)).collect();
    for &(a, b) in joined {
        for page in (a / k * k..b).step_by(k) {
            let shown = crate::inplace::pages_of(page);
            if shown.len() > crate::watch::MANY_VIEWS {
                ALIASED[A_MISSED].fetch_add((shown.len() - 1) as u64, Ordering::Relaxed);
                continue;
            }
            let (from, to) = (a.max(page), b.min(page + k));
            for other in shown.into_iter().filter(|&p| p != page) {
                spans.push(((other + (from - page)) as u64, (other + (to - page)) as u64));
            }
        }
    }
    let spans = merged(spans);
    // What placed buffers serve: this one, and those placed at other
    // addresses of hot pages.
    let served: Vec<(u64, u64)> = {
        let shares = SHARES.lock().unwrap_or_else(|e| e.into_inner());
        let mut served: Vec<(u64, u64)> = shares.keys().map(|&(s, n)| (s, s + n)).collect();
        served.push((start, start + len));
        merged(served)
    };
    let mut notes: Vec<(usize, usize)> = Vec::new();
    let mut held_bytes = [0u64; HELD_KINDS];
    let (mut noted, mut by_placed, mut by_none) = (0u64, 0u64, 0u64);
    for &(a, b) in &spans {
        let mut held = crate::shadow::copies_in(a, b);
        held.extend(crate::texture::staged_in(a, b).into_iter().map(|(x, y)| (x, y, HELD_TEXTURE)));
        let buffer_copies = held.iter().any(|&(_, _, kind)| kind == HELD_BUFFER);
        let parts = held_parts(a, b, held);
        let mut kept = 0u64;
        for &(x, y, kind) in &parts {
            notes.push((x as usize, (y - x) as usize));
            held_bytes[kind] += y - x;
            kept += y - x;
        }
        noted += kept;
        // Not noted: served by a placed buffer, or by nothing.
        let placed = bytes_inside(a, b, &served).saturating_sub(parts.iter().map(|&(x, y, _)| bytes_inside(x, y, &served)).sum());
        by_placed += placed;
        by_none += (b - a - kept).saturating_sub(placed);
        // A placed texture there changes with no descriptor written
        // (`landed_at` says it for the noted parts).
        if parts.is_empty() {
            crate::descriptor::host::remapped(a as usize, (b - a) as usize);
        } else {
            let mut at = a;
            for &(x, y, _) in &parts {
                if at < x {
                    crate::descriptor::host::remapped(at as usize, (x - at) as usize);
                }
                at = y;
            }
            if at < b {
                crate::descriptor::host::remapped(at as usize, (b - at) as usize);
            }
        }
        if buffer_copies {
            let gone = crate::shadow::let_go_idle_copies(a, b, could_share);
            SHARE[S_RETIRED].fetch_add(gone, Ordering::Relaxed);
        }
    }
    if !notes.is_empty() {
        let mut pages: Vec<usize> = notes.iter().flat_map(|&(at, n)| at / 4096..(at + n).div_ceil(4096)).collect();
        pages.sort_unstable();
        pages.dedup();
        crate::watch::landed_at(&pages, &notes);
    }
    SHARE[S_SERVED].fetch_add(by_placed, Ordering::Relaxed);
    SHARE[S_IDLE].fetch_add(by_none, Ordering::Relaxed);
    SHARE[S_NOTED].fetch_add(noted, Ordering::Relaxed);
    for (kind, n) in held_bytes.into_iter().enumerate() {
        SHARE[S_HELD + kind].fetch_add(n, Ordering::Relaxed);
    }
}

/// The refusals of hot buffers said so far, by start and bytes: each once.
static SAID: Mutex<Option<std::collections::HashSet<(u64, u64)>>> = Mutex::new(None);

/// A hot buffer is not put in place (`why`): said once per buffer, with
/// what the views say of its pages.
fn say_refused(start: u64, len: u64, at: u64, end: u64, why: &str) {
    {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        let said = said.get_or_insert_with(Default::default);
        if said.len() >= 4096 || !said.insert((start, len)) {
            return;
        }
    }
    let s = survey(at, end);
    let kind = match cover(at as usize, (end - at) as usize) {
        crate::inplace::Cover::None => "none",
        crate::inplace::Cover::Holes => "holes",
        crate::inplace::Cover::Scattered => "scattered",
        crate::inplace::Cover::Run(..) => "run",
    };
    let (alias_page, alias_at, alias_is_dest) = match s.first {
        Some((page, other, dest)) => (format!("{page:#x}"), format!("{other:#x}"), dest),
        None => ("-".to_owned(), "-".to_owned(), false),
    };
    tracing::info!(
        start = format_args!("{start:#x}"),
        len,
        why,
        cover = kind,
        section_runs = s.runs,
        aliased_pages = s.aliased,
        many_view_pages = s.many,
        page_mapping_dest_pages = s.dest,
        alias_page,
        alias_at,
        alias_is_page_mapping_dest = alias_is_dest,
        fresh = s.fresh,
        "renderer port 1, hot memory: a buffer not put in place (said once per buffer)"
    );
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
        say_refused(start, len, at, end, "not one stretch of a section");
        return None;
    }
    // Pages the title shows at other addresses too: what shaders write in
    // place reaches them with nothing noted (no landing, no journal note),
    // so a copy, window or texture made at another address would keep the
    // old bytes. Left as copies; with `VICTORY_PORT_HOT_ALIASED=1` put in
    // place where the notes reach every other address ([`aliased_ok`]),
    // and what shaders write there noted ([`wrote_in_place`]).
    let mut aliased = false;
    let pages = ((end - at) / K64) as usize;
    let alone = || crate::inplace::shown_anywhere_else(at as usize, end as usize, pages * crate::watch::MANY_VIEWS).is_some_and(|o| o.is_empty());
    if hot_aliased_on() && !alone() {
        let s = survey(at, end);
        if !aliased_ok(&s) {
            HOT[H_ALIASED].fetch_add(1, Ordering::Relaxed);
            ALIASED[if s.many != 0 { A_MANY } else { A_DEST }].fetch_add(1, Ordering::Relaxed);
            say_refused(
                start,
                len,
                at,
                end,
                if s.many != 0 { "pages shown in very many places" } else { "pages shown where the GPU's page-mapping copies map" },
            );
            return None;
        }
        aliased = s.aliased != 0;
    } else if crate::inplace::any_shown_elsewhere(at as usize, end as usize) {
        HOT[H_ALIASED].fetch_add(1, Ordering::Relaxed);
        say_refused(start, len, at, end, "shown at other addresses too");
        return None;
    }
    let host = crate::host::host()?;
    match hot_place_in(&host.device, start, len) {
        Ok(placed) => {
            crate::inplace::counted(window, len);
            if hot_aliased_on() {
                let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
                if aliased {
                    noted.insert(start, len);
                    ALIASED[A_PLACED].fetch_add(1, Ordering::Relaxed);
                    ALIASED[A_BYTES].fetch_add(len, Ordering::Relaxed);
                    tracing::info!(
                        start = format_args!("{start:#x}"),
                        len,
                        "renderer port 1, hot memory (VICTORY_PORT_HOT_ALIASED=1): a buffer shown at other addresses too put in place; its shaders' writes are noted at all of them"
                    );
                } else {
                    noted.remove(&start);
                }
            }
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
            say_refused(start, len, at, end, &why);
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
    Ok(Placed { buffer, heap: region.heap.clone(), gpu, bias: start - at, view, shared: false })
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
        Ok(heap) => Ok(Region { start: at, end, heap, view: Some(view), section: Some((section, offset)) }),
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
            Ok(Region { start: first, end: first + bytes, heap, view: None, section: None })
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
    crate::heap_twin::log(frames);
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
    if hot_aliased_on() {
        let a: Vec<u64> = ALIASED.iter().map(|s| s.load(Ordering::Relaxed)).collect();
        let per: Vec<f64> = ALIASED[A_NOTES..].iter().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        tracing::info!(
            "renderer port 1, hot memory shown at other addresses too (VICTORY_PORT_HOT_ALIASED=1): since the start {} buffers placed aliased ({} MB), \
             turned down {} for a page-mapping destination and {} for pages in very many views; per frame {:.1} notes of shaders' writes ({:.2} MB), \
             {:.1} declared ranges taken as the whole buffer (not known or past its end), {:.1} other addresses left out (pages now in very many views)",
            a[A_PLACED],
            a[A_BYTES] >> 20,
            a[A_DEST],
            a[A_MANY],
            per[0],
            per[1] / 1e6,
            per[2],
            per[3],
        );
    }
    if hot_share_on() {
        let s: Vec<u64> = SHARE[..S_SERVED].iter().map(|s| s.load(Ordering::Relaxed)).collect();
        let mb: Vec<f64> = SHARE[S_SERVED..].iter().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames / 1e6).collect();
        let held = |kind: usize| mb[S_HELD - S_SERVED + kind];
        tracing::info!(
            "renderer port 1, hot memory shared at its other addresses (VICTORY_PORT_HOT_SHARE=1): {} title buffers and windows at other addresses served by \
             the placed memory now ({} MB), {} placed so since the start ({} MB), {} left as copies (only partly over a hot buffer's pages), {} turned down \
             (page-mapping destination or the host), {} idle copies let go to be placed so; per frame: notes avoided {:.2} MB ({:.2} MB served by placed \
             memory, {:.2} MB where no copy holds them), notes still made {:.2} MB, for what holds them: {:.2} MB title buffers' copies, {:.2} MB windows' \
             copies, {:.2} MB views' own copies, {:.2} MB other copies on the card, {:.2} MB textures",
            SHARE_LIVE[0].load(Ordering::Relaxed),
            SHARE_LIVE[1].load(Ordering::Relaxed) >> 20,
            s[S_MADE],
            s[S_MADE_BYTES] >> 20,
            s[S_PARTLY],
            s[S_REFUSED],
            s[S_RETIRED],
            mb[0] + mb[1],
            mb[0],
            mb[1],
            mb[2],
            held(HELD_BUFFER),
            held(HELD_WINDOW),
            held(HELD_VIEW),
            held(HELD_CARD),
            held(HELD_TEXTURE),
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

    /// Page-mapping destinations are kept as merged ranges, and a byte of
    /// one is found.
    #[test]
    fn page_mapping_destinations_merge_and_are_found() {
        // Far from anything a test maps.
        let base = 0x7e00_0000_0000u64;
        note_alias_dest(base, K64);
        note_alias_dest(base + 2 * K64, K64);
        assert!(alias_dest(base, 1));
        assert!(!alias_dest(base + K64, K64), "the gap between two");
        note_alias_dest(base + K64 / 2, K64);
        assert!(alias_dest(base + K64, 0x100), "the first one grown");
        assert!(!alias_dest(base + K64 + K64 / 2, 0x100), "a gap left");
        assert_eq!(ALIAS_DESTS.lock().unwrap().range(base..base + 4 * K64).count(), 2);
        note_alias_dest(base + K64, K64);
        assert!(alias_dest(base + K64 + K64 / 2, 0x100), "joined over the gap");
        assert!(alias_dest(base + 2 * K64 + K64 - 1, 1));
        assert!(!alias_dest(base + 3 * K64, K64), "past the end");
        let map = ALIAS_DESTS.lock().unwrap();
        assert_eq!(map.range(base..base + 4 * K64).count(), 1, "one merged range");
    }

    /// The choice of `VICTORY_PORT_HOT_ALIASED`: pages shown at a second
    /// view of the same section go in place unless a page is shown in very
    /// many places or one of its addresses was a page-mapping destination.
    #[test]
    fn aliased_hot_memory_is_taken_unless_a_destination_or_in_very_many_views() {
        assert!(aliased_ok(&Survey { runs: 1, aliased: 3, first: Some((0, 1, false)), ..Survey::default() }));
        assert!(!aliased_ok(&Survey { runs: 1, aliased: 3, many: 1, ..Survey::default() }));
        assert!(!aliased_ok(&Survey { runs: 1, aliased: 3, dest: 1, ..Survey::default() }));
        const K: usize = 64 << 10;
        // SAFETY (the whole test): the section and views made here.
        unsafe {
            let section = mem::CreateFileMappingW(
                windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE,
                std::ptr::null(),
                mem::PAGE_READWRITE | mem::SEC_COMMIT,
                0,
                4 * K as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            // The CPU's view of the four pages and a second view of the last
            // two (as the title shows a buffer to its CPU and to the GPU).
            let cpu = mem::MapViewOfFile(section, mem::FILE_MAP_WRITE, 0, 0, 4 * K).Value as usize;
            let gpu = mem::MapViewOfFile(section, mem::FILE_MAP_WRITE, 0, 2 * K as u32, 2 * K).Value as usize;
            assert!(cpu != 0 && gpu != 0);
            crate::inplace::title_memory_view(cpu, 4 * K, section as usize, 0);
            crate::inplace::title_memory_view(gpu, 2 * K, section as usize, 2 * K as u64);
            let s = survey(cpu as u64, (cpu + 4 * K) as u64);
            assert_eq!(s.runs, 1, "one run of the section");
            assert_eq!(s.aliased, 2, "the last two pages are shown elsewhere");
            assert_eq!(s.first, Some(((cpu + 2 * K) as u64, gpu as u64, false)));
            assert_eq!((s.many, s.dest), (0, 0));
            assert!(aliased_ok(&s));
            // The second view becomes a page-mapping destination: refused.
            note_alias_dest((gpu + K) as u64, K as u64);
            let s = survey(cpu as u64, (cpu + 4 * K) as u64);
            assert_eq!(s.dest, 1);
            assert!(!aliased_ok(&s));
            // The first two pages alone have no other address.
            let s = survey(cpu as u64, (cpu + 2 * K) as u64);
            assert_eq!((s.aliased, s.dest), (0, 0));
            crate::inplace::views_gone(cpu, 4 * K);
            crate::inplace::views_gone(gpu, 2 * K);
            mem::UnmapViewOfFile(mem::MEMORY_MAPPED_VIEW_ADDRESS { Value: cpu as *mut _ });
            mem::UnmapViewOfFile(mem::MEMORY_MAPPED_VIEW_ADDRESS { Value: gpu as *mut _ });
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    /// `VICTORY_PORT_HOT_SHARE`: memory at another address of a hot
    /// region's pages is placed in that region's heap at their offset when
    /// all its pages are the region's; at the region's own addresses it is
    /// the region's buffer's path; partly over, a copy as before.
    #[test]
    fn memory_seen_elsewhere_is_shared_only_when_all_its_pages_are_a_regions() {
        const S: usize = 0x40;
        // A hot region at 0xfdce40000, 4 pages from section offset 0x100000;
        // a port-1 region (no section); another section's region.
        let regions = [
            Some((0xf_dce4_0000, 0xf_dce8_0000, S, 0x10_0000)),
            None,
            Some((0xf_a8e8_0000, 0xf_a8ea_0000, S + 1, 0x10_0000)),
        ];
        let over = |at: u64, end: u64, section: usize, offset: u64| over_regions(regions, at, end, section, offset);
        // The GPU view of the same pages at 0xff6460000: the last two pages.
        assert_eq!(over(0xf_f646_0000, 0xf_f648_0000, S, 0x12_0000), Over::Inside(0, 0x2_0000));
        // All four.
        assert_eq!(over(0xf_f646_0000, 0xf_f64a_0000, S, 0x10_0000), Over::Inside(0, 0));
        // At the region's own addresses.
        assert_eq!(over(0xf_dce5_0000, 0xf_dce7_0000, S, 0x11_0000), Over::Own);
        // One page past the region's pages.
        assert_eq!(over(0xf_f646_0000, 0xf_f64a_0000, S, 0x12_0000), Over::Partly);
        // One page before them.
        assert_eq!(over(0xf_f646_0000, 0xf_f648_0000, S, 0xf_0000), Over::Partly);
        // Other pages of the section, another section.
        assert_eq!(over(0xf_f646_0000, 0xf_f648_0000, S, 0x20_0000), Over::Nowhere);
        assert_eq!(over(0xf_f646_0000, 0xf_f648_0000, S + 2, 0x10_0000), Over::Nowhere);
        // The other section's region, seen elsewhere.
        assert_eq!(over(0xf_dfbf_0000, 0xf_dfc1_0000, S + 1, 0x10_0000), Over::Inside(2, 0));
        // Partly over one region and all inside another: inside wins.
        let two = [Some((0x1000_0000, 0x1002_0000, S, 0)), Some((0x2000_0000, 0x2008_0000, S, 0))];
        assert_eq!(over_regions(two, 0x3000_0000, 0x3004_0000, S, 0), Over::Inside(1, 0));
    }

    /// `VICTORY_PORT_HOT_SHARE`: what shaders wrote is noted only where
    /// copies hold it, each run of copies once, with the kind of its first.
    #[test]
    fn shared_writes_are_noted_only_where_copies_hold_them() {
        assert_eq!(merged(vec![(5, 9), (0, 2), (2, 4), (8, 12), (20, 20)]), vec![(0, 4), (5, 12)]);
        assert_eq!(bytes_inside(0, 100, &[(10, 20), (90, 120)]), 20);
        assert_eq!(bytes_inside(15, 95, &[(10, 20), (90, 120)]), 10);
        let held = vec![
            (0x900, 0x1100, HELD_WINDOW),
            (0x1000, 0x1800, HELD_BUFFER),
            (0x1000, 0x1800, HELD_CARD),
            (0x3000, 0x3100, HELD_VIEW),
            (0x5000, 0x6000, HELD_TEXTURE),
        ];
        assert_eq!(
            held_parts(0x1000, 0x4000, held),
            vec![(0x1000, 0x1800, HELD_WINDOW), (0x3000, 0x3100, HELD_VIEW)],
            "clipped to the span, joined, the texture outside it left out"
        );
        let held = vec![(0x1000, 0x1800, HELD_CARD), (0x1000, 0x1800, HELD_BUFFER)];
        assert_eq!(held_parts(0, 0x4000, held), vec![(0x1000, 0x1800, HELD_BUFFER)], "a buffer's copy before the same one on the card");
        assert!(held_parts(0, 0x1000, vec![(0x1000, 0x2000, HELD_BUFFER)]).is_empty());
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
