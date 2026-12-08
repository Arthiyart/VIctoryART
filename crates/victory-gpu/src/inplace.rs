//! Title memory as the card's own memory: a host heap opened on memory
//! the title already has, and a buffer placed in it, so that shaders read
//! and write the title's bytes themselves and no host copy stands between
//! (the console's one memory). This file holds the two openings Direct3D
//! has, a probe that says what this PC's driver makes of them
//! (`VICTORY_INPLACE_PROBE`), and a census of which title memory could be
//! opened.
//!
//! What the Direct3D runtime and the kernel answer, measured on this PC
//! with the software adapter (the rules are theirs, not the adapter's;
//! what the card's driver adds is what the probe is for):
//!
//! - `OpenExistingHeapFromAddress` takes the base address of a whole
//!   `VirtualAlloc` allocation and nothing inside it; every page must be
//!   committed and have one protection. Opening locks every page into the
//!   PC's memory at once (256 MiB never touched: 70 ms and 256 MB of
//!   working set).
//! - `OpenExistingHeapFromAddress1` (`ID3D12Device13`) takes any committed
//!   part of an allocation, with the same rule for its pages; parts may
//!   overlap, and the whole may be opened beside them. It also takes a
//!   committed view of a section.
//! - `OpenExistingHeapFromFileMapping` takes a section made with
//!   `SEC_COMMIT` and refuses one made with `SEC_RESERVE` (how `xmem`
//!   makes the title's page pool today). The heap is the section, not a
//!   view of it: views may be unmapped, mapped elsewhere or made
//!   read-only, and the section's handle closed, with the heap alive.
//!   Opening it locks nothing (256 MiB: 0.2 ms, no working set).
//! - The heap is a custom heap in the PC's memory (write-back pages, pool
//!   L0), shared and cross-adapter shared, 64 KiB aligned. A buffer in it
//!   must have `ALLOW_CROSS_ADAPTER`; unordered access beside it is taken.
//!   A texture must be row-major with one level. Tile mappings into such
//!   a heap are refused and REMOVE THE DEVICE: never call them.
//! - While a heap opened from an address stands, the title cannot
//!   decommit, release or protect the pages in it (`VirtualFree` and
//!   `VirtualProtect` fail with error 87), nor unmap a view in it. Pages
//!   outside the opened part are free to change.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::{Interface, s};
use windows_sys::Win32::System::Memory as mem;

/// The unit heaps and placed buffers are cut on, and the console's page.
const K64: usize = 64 << 10;
/// The host's write watching (not in windows-sys' memory module).
const MEM_WRITE_WATCH: u32 = 0x20_0000;

/// `VICTORY_INPLACE_PROBE`: 0 (unset) nothing; 1 the probe on memory of
/// its own at the first sweep, and the census 30 and 150 seconds later;
/// 2 also opens one part of the title's own memory for a moment at the
/// first census.
pub(crate) fn probe_level() -> u8 {
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| std::env::var("VICTORY_INPLACE_PROBE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// `VICTORY_INPLACE`: 0 (unset) off. 1: a window of title memory outside
/// buffers that lies in private memory committed whole is not copied: a
/// part of the title's allocation is opened as a host heap and the window
/// is a buffer placed over it ([`place_for`]). 2: title buffers too,
/// except the big ones in the card's memory (those named with
/// `VICTORY_INPLACE_BIG`, [`place_big`], at 1 or 2).
///
/// What stage 1 covers is private memory (`XMemVirtualAlloc`'s). View
/// memory (the page pool) is turned down here: its section is made
/// reserved, which the host refuses, and what a view shows changes when
/// the title maps pages.
///
/// What it assumes, for 2: nothing reads title memory that a submission
/// not yet run writes through such a buffer. With every submission waited
/// for (the default) that holds; with `VICTORY_LATE_WAIT` it does not,
/// since the flights' rules know shader writes only by the ranges copies
/// declare. Do not combine 2 with late wait, unless
/// `VICTORY_INPLACE_BIG_RELAY=1` ([`big_relay_on`]) declares them.
///
/// shortcut: while a window is in place the title cannot decommit, free
/// or protect its pages (the call fails with error 87; the probe shows
/// it). The title's heaps are allocated once and kept, and nothing of the
/// kind was seen; [`title_memory_freeing`] is there for the runtime to
/// call before such a call once it takes them over.
pub(crate) fn level() -> u8 {
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| std::env::var("VICTORY_INPLACE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// The most title memory in place at once, in bytes
/// (`VICTORY_INPLACE_MB`, 4096): opening locks the pages into the PC's
/// memory, also those the title never touched.
fn most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| std::env::var("VICTORY_INPLACE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(4096) << 20)
}

/// In place now: windows and their bytes, title buffers and their bytes;
/// then, since the start: asks turned down because the memory is a view
/// or not private memory committed whole, because the host refused,
/// because of [`most`]; and what was let go because its memory changed.
/// [8]: asks left out by [`only`].
static STATS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

/// What `VICTORY_INPLACE_ONLY` lets [`place_for`] take: memory classes
/// (`crate::shadow::mem_class::NAMES`) and ranges of title memory.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct Only {
    classes: [bool; crate::shadow::mem_class::COUNT],
    /// `[start, end)`.
    ranges: Vec<(u64, u64)>,
}

impl Only {
    /// The value: a comma list of class names (`wc`, `coherent`,
    /// `noncoherent`, `cpu-only`, `gpu-ro`, `unknown`), of ranges as
    /// `0x<start>+<MiB>` or `0x<start>-0x<end>`. `None` if it names nothing
    /// (everything is taken, as before); what cannot be read is said and
    /// left out.
    pub(crate) fn parse(value: &str) -> Option<Only> {
        let mut only = Only::default();
        for item in value.split(',').map(str::trim).filter(|i| !i.is_empty()) {
            if let Some(c) = crate::shadow::mem_class::NAMES.iter().position(|n| *n == item) {
                only.classes[c] = true;
                continue;
            }
            let hex = |v: &str| u64::from_str_radix(v.trim().trim_start_matches("0x").trim_start_matches("0X"), 16).ok();
            let range = if let Some((a, mib)) = item.split_once('+') {
                hex(a).zip(mib.trim().parse::<u64>().ok()).map(|(a, m)| (a, a.saturating_add(m << 20)))
            } else if let Some((a, b)) = item.split_once('-') {
                hex(a).zip(hex(b))
            } else {
                None
            };
            match range {
                Some((a, b)) if a < b => only.ranges.push((a, b)),
                _ => tracing::warn!(item, "VICTORY_INPLACE_ONLY: neither a memory class nor a range, left out"),
            }
        }
        (only.classes.iter().any(|&c| c) || !only.ranges.is_empty()).then_some(only)
    }

    /// Whether `[start, start + len)`, of memory class `class`, is taken: its
    /// class is named, or one named range holds all of it.
    pub(crate) fn takes(&self, start: u64, len: u64, class: usize) -> bool {
        let end = start.saturating_add(len.max(1));
        self.classes.get(class).copied().unwrap_or(false) || self.ranges.iter().any(|&(a, b)| a <= start && end <= b)
    }

    /// As [`Only::takes`], with a range taking whatever overlaps it
    /// (`crate::port`'s hot memory: the census names MiB, and the buffers
    /// holding them straddle their bounds).
    pub(crate) fn touches(&self, start: u64, len: u64, class: usize) -> bool {
        let end = start.saturating_add(len.max(1));
        self.classes.get(class).copied().unwrap_or(false) || self.ranges.iter().any(|&(a, b)| a < end && start < b)
    }

    /// Whether `[start, start + len)` overlaps a named range; classes are
    /// not looked at ([`place_big`]: big buffers are taken by name only).
    pub(crate) fn touches_range(&self, start: u64, len: u64) -> bool {
        let end = start.saturating_add(len.max(1));
        self.ranges.iter().any(|&(a, b)| a < end && start < b)
    }
}

/// `VICTORY_INPLACE_ONLY` (with `VICTORY_INPLACE`): only the windows (and,
/// at 2, title buffers) it names are put in place ([`Only::parse`]); unset
/// or naming nothing: all that can be, as before.
///
/// What it is for: in place the card reads the title's bytes over the bus
/// each time a draw reads them, instead of a copy refreshed once a submission
/// from what the title wrote. That pays where the title rewrites the bytes
/// every frame and the card reads them about once (the copy took them over
/// the bus anyway, after a CPU copy, a write watch and, for card copies, a
/// copy on the card), and costs where the card reads bytes that hold still
/// many times. The copies' census (`VICTORY_COPY_CENSUS=1`, `crate::census`)
/// says which MiB are copied the most and writes the value that names them.
fn only() -> Option<&'static Only> {
    static ONLY: std::sync::OnceLock<Option<Only>> = std::sync::OnceLock::new();
    ONLY.get_or_init(|| {
        let only = std::env::var("VICTORY_INPLACE_ONLY").ok().and_then(|v| Only::parse(&v));
        if let Some(o) = &only {
            tracing::info!(
                classes = crate::shadow::mem_class::NAMES.iter().zip(o.classes).filter(|(_, c)| *c).map(|(n, _)| *n).collect::<Vec<_>>().join(","),
                ranges = o.ranges.len(),
                "VICTORY_INPLACE_ONLY: only these windows and buffers are put in place"
            );
        }
        only
    })
    .as_ref()
}

/// A buffer placed over title memory, and its heap.
pub(crate) struct Placed {
    pub(crate) buffer: ID3D12Resource,
    pub(crate) heap: ID3D12Heap,
    /// The host GPU address of the title memory's first byte.
    pub(crate) gpu: u64,
    /// Bytes from the buffer's first byte to the title memory's first.
    pub(crate) bias: u64,
    /// What must outlive the heap and the buffer, if anything: a view of
    /// ours the heap was opened on, unmapped when the last holder goes
    /// (`crate::port`'s hot regions).
    pub(crate) view: Option<std::sync::Arc<dyn std::any::Any + Send + Sync>>,
    /// Placed at another address of a hot buffer's pages, in the heap of
    /// that buffer's region (`crate::port::share_for`).
    pub(crate) shared: bool,
}

/// Opens the 64 KiB pages that hold title memory `[start, start + len)`
/// as a heap of their own and places one buffer over all of them. `Err`
/// with nothing if the memory is not private memory committed whole
/// (nothing was asked of the host), with the host's error if it refused.
pub(crate) fn place_part(device: &ID3D12Device, start: u64, len: u64) -> Result<Placed, Option<windows::core::Error>> {
    let at = start & !(K64 as u64 - 1);
    let bytes = (start + len.max(1)).next_multiple_of(K64 as u64) - at;
    if !private_whole(at as usize, bytes as usize) {
        return Err(None);
    }
    let heap = open(device, From::Part(at as usize, bytes as usize)).map_err(Some)?;
    let buffer = place(device, &heap, 0, bytes).map_err(Some)?;
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() } + (start - at);
    Ok(Placed { buffer, heap, gpu, bias: start - at, view: None, shared: false })
}

/// Title memory `[start, start + len)` in place, for a window outside
/// buffers or a title buffer, if [`level`] asks for it and the memory can
/// be opened; `None` leaves the caller to make a copy, as before.
pub(crate) fn place_for(start: u64, len: u64, window: bool) -> Option<Placed> {
    let placed = place_for_inner(start, len, window);
    // A window over a big buffer in place ([`place_big`]) that stays a copy
    // does not see what the card writes there: said, not mended.
    if placed.is_none() && window && BIG_STATS[B_NOW].load(Ordering::Relaxed) > 0 && big_holding(start, len, false) {
        let n = BIG_STATS[B_WINDOWS].fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            tracing::warn!(
                start = format_args!("{start:#x}"),
                len,
                "VICTORY_INPLACE_BIG: a window over a big buffer in place stays a copy: it does not see what shaders write there"
            );
        }
    }
    placed
}

fn place_for_inner(start: u64, len: u64, window: bool) -> Option<Placed> {
    if level() < if window { 1 } else { 2 } {
        return None;
    }
    // Only what `VICTORY_INPLACE_ONLY` names, if it names anything.
    if let Some(only) = only()
        && !only.takes(start, len, crate::shadow::class_at(start))
    {
        STATS[8].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    // View memory: known from the runtime without asking Windows.
    if cover(start as usize, len as usize) != Cover::None {
        STATS[4].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    if STATS[1].load(Ordering::Relaxed) + STATS[3].load(Ordering::Relaxed) + len > most() {
        STATS[6].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let host = crate::host::host()?;
    match place_part(&host.device, start, len) {
        Ok(placed) => {
            let at = if window { 0 } else { 2 };
            STATS[at].fetch_add(1, Ordering::Relaxed);
            STATS[at + 1].fetch_add(len, Ordering::Relaxed);
            relay_placed(&placed, start, len, false);
            Some(placed)
        }
        Err(None) => {
            STATS[4].fetch_add(1, Ordering::Relaxed);
            None
        }
        Err(Some(e)) => {
            if STATS[5].fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(start = format_args!("{start:#x}"), len, error = %e, "title memory not opened in place: a copy instead");
            }
            None
        }
    }
}

/// Something placed elsewhere (`crate::port`) in the same form: counted as
/// [`place_for`] counts, so that [`gone`] takes it off again.
pub(crate) fn counted(window: bool, bytes: u64) {
    let at = if window { 0 } else { 2 };
    STATS[at].fetch_add(1, Ordering::Relaxed);
    STATS[at + 1].fetch_add(bytes, Ordering::Relaxed);
}

/// What [`place_for`] gave is gone.
pub(crate) fn gone(window: bool, bytes: u64) {
    let at = if window { 0 } else { 2 };
    STATS[at].fetch_sub(1, Ordering::Relaxed);
    STATS[at + 1].fetch_sub(bytes, Ordering::Relaxed);
}

/// `VICTORY_INPLACE_BIG=1` (off by default; with `VICTORY_INPLACE` at 1 or
/// 2 and `VICTORY_INPLACE_ONLY` naming ranges): a big title buffer that
/// `crate::shadow` would put in the card's memory (`cards`' size rule) is
/// put in place instead ([`place_big`]) if it overlaps a range
/// `VICTORY_INPLACE_ONLY` names (a class alone never takes one), is no
/// bigger than [`big_most`], and nothing else holds a copy of its bytes.
///
/// What it is for: a buffer the title rewrites every frame and the card
/// reads about once, kept on the card at the price of a refresh, an upload
/// and a compare of what shaders wrote each frame (the copies' census names
/// it, `crate::census`). In place none of that runs; the card reads the
/// bytes over the bus where the title wrote them.
///
/// What it costs, beside [`level`]'s: the buffer's pages are locked into
/// the PC's memory while it stands (all of them, at once), and the title
/// cannot free or protect them meanwhile. Not with `VICTORY_LATE_WAIT`
/// (or the relay): a flight still in the air writes the title's bytes;
/// unless [`big_relay_on`] says how.
fn big_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_INPLACE_BIG"))
}

/// `VICTORY_INPLACE_BIG_RELAY=1` (off by default; with [`big_on`]): big
/// buffers ([`place_big`], [`place_inside_big`]) and what [`place_for`]
/// places are put in place with `VICTORY_LATE_WAIT` or the relay on too, and
/// then treated as the copies' flights treat a copy, less the copying.
///
/// What the relay does with a copy, and what of it a buffer in place lacks:
/// a flight's shaders write the copy, and the title's bytes stay as they
/// were until the flight lands (its writes merged, the ranges done with,
/// then its bottom-of-pipe writes and fences told, in the line's order).
/// Meanwhile what the next submissions read on the CPU at preparing (a title
/// buffer copy, a fill of upload memory, a texture, a step of ours) waits
/// for the flights that declared that memory written (`crate::host::late`,
/// point 2), and our CPU's stores into title memory at preparing reach the
/// copy only at its next refresh, never a flight in the air. In place,
/// nothing is declared (nothing to copy back), so nothing waits: a step
/// read the bytes before the flight's shaders wrote them; and a store went
/// at once to the memory a flight in the air still reads.
///
/// The rule, then, for title memory in place under the relay:
///
/// 1. its shader writes are declared as a copy's are (the shadow notes
///    writes, `Shadow::declare_in_place`): each flight carries them, they
///    join the line's written memory, and the CPU reads of point 2 that
///    touch them wait for those flights as they do for a copy's (`relay`
///    stage 2: those flights alone). `crate::host` steps done on the card
///    find no host copy to read from and wait too.
/// 2. a flight's declared ranges land with nothing to copy or compare
///    (`relay_hand_back` and `hand_back` leave buffers in place out);
///    `Shadow::copy_back_done` notes the pages written by shaders
///    (`crate::port::wrote_in_place`), so the copies, windows and textures
///    at the same addresses take them again, as for a copy's landing.
/// 3. a store of our CPU at preparing into it that changes its bytes (a
///    title buffer copy done on the CPU, a copy at its place) waits until
///    the card has run every flight sent (`crate::host::frameholds`,
///    [`relay_hold`]): one of them may still read the old bytes, as a copy's
///    flight would have.
///
/// What the title's own CPU does is left as on the console's one memory:
/// it sees what the card writes as soon as the card writes it (it is told
/// that a flight is done only once it has landed, as before), and the card
/// sees what it writes at once.
pub(crate) fn big_relay_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_INPLACE_BIG_RELAY");
        if on && !big_on() {
            tracing::warn!("VICTORY_INPLACE_BIG_RELAY=1 without VICTORY_INPLACE_BIG=1: nothing is put in place under the relay");
        }
        on && big_on()
    })
}

/// Whether what is placed here now is under [`big_relay_on`]'s rule.
fn relay_rule() -> bool {
    big_relay_on() && crate::host::late()
}

/// `VICTORY_INPLACE_BIG_RELAY_HOLD`, [`big_relay_on`]'s point 3: 2 (unset)
/// a store waits for every flight sent, 1 for every flight of an earlier
/// frame (as renderer port 1's memory, `VICTORY_INPLACE_WRITES_HELD=1`), 0
/// not at all.
pub(crate) fn relay_hold() -> u8 {
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| match std::env::var("VICTORY_INPLACE_BIG_RELAY_HOLD").as_deref().map(str::trim) {
        Ok("0") => 0,
        Ok("1") => 1,
        _ => 2,
    })
}

/// Buffers placed under [`big_relay_on`]'s rule whose shadow is not made
/// yet, by the buffer's interface pointer ([`writes_noted`] takes them).
static NOTE_NEXT: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// Title memory in place under the rule now, `[start, end)` each and
/// whether a big buffer (the same may stand twice while an old one is
/// retired).
static RELAY: std::sync::RwLock<Vec<(u64, u64, bool)>> = std::sync::RwLock::new(Vec::new());

/// [`big_relay_on`]'s counts: in place under the rule now, and their bytes;
/// of them big buffers, and their bytes; then, since the last line:
/// submissions that waited for flights writing such memory, their µs, of
/// those the ones only such memory held up; stores held, their µs.
static RELAY_STATS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
const R_NOW: usize = 0;
const R_BYTES: usize = 1;
const R_BIG: usize = 2;
const R_BIG_BYTES: usize = 3;
const R_WAITS: usize = 4;
const R_WAIT_US: usize = 5;
const R_ALONE: usize = 6;
const R_HOLDS: usize = 7;
const R_HOLD_US: usize = 8;
/// Since the start: placed under the rule.
const R_PLACED: usize = 9;

/// `placed` (title memory `[start, start + len)`) was just placed here: under
/// [`big_relay_on`]'s rule it is noted for its shadow and for the waits.
fn relay_placed(placed: &Placed, start: u64, len: u64, big: bool) {
    if relay_rule() {
        relay_note(placed.buffer.as_raw() as usize, start, len, big);
    }
}

/// [`relay_placed`] of the buffer `raw`.
fn relay_note(raw: usize, start: u64, len: u64, big: bool) {
    NOTE_NEXT.lock().unwrap_or_else(|e| e.into_inner()).push(raw);
    RELAY.write().unwrap_or_else(|e| e.into_inner()).push((start, start + len, big));
    RELAY_STATS[R_NOW].fetch_add(1, Ordering::Relaxed);
    RELAY_STATS[R_BYTES].fetch_add(len, Ordering::Relaxed);
    RELAY_STATS[R_PLACED].fetch_add(1, Ordering::Relaxed);
    if big {
        RELAY_STATS[R_BIG].fetch_add(1, Ordering::Relaxed);
        RELAY_STATS[R_BIG_BYTES].fetch_add(len, Ordering::Relaxed);
    }
}

/// Asked by `crate::shadow` as it makes the shadow of a buffer placed over
/// title memory: whether its shader writes are declared and noted
/// ([`big_relay_on`]'s points 1 and 2). Each placed buffer is answered once.
pub(crate) fn writes_noted(buffer: &ID3D12Resource) -> bool {
    RELAY_STATS[R_NOW].load(Ordering::Relaxed) > 0 && take_noted(buffer.as_raw() as usize)
}

/// [`writes_noted`] of the buffer `raw`.
fn take_noted(raw: usize) -> bool {
    let mut next = NOTE_NEXT.lock().unwrap_or_else(|e| e.into_inner());
    match next.iter().position(|&b| b == raw) {
        Some(i) => {
            next.swap_remove(i);
            true
        }
        None => false,
    }
}

/// Title memory in place at `[start, start + len)` is gone: if it stood
/// under [`big_relay_on`]'s rule, it no longer does.
fn relay_gone(start: u64, len: u64) {
    if RELAY_STATS[R_NOW].load(Ordering::Relaxed) == 0 {
        return;
    }
    let mut relay = RELAY.write().unwrap_or_else(|e| e.into_inner());
    if let Some(i) = relay.iter().position(|&(a, b, _)| (a, b) == (start, start + len)) {
        let (.., big) = relay.swap_remove(i);
        RELAY_STATS[R_NOW].fetch_sub(1, Ordering::Relaxed);
        RELAY_STATS[R_BYTES].fetch_sub(len, Ordering::Relaxed);
        if big {
            RELAY_STATS[R_BIG].fetch_sub(1, Ordering::Relaxed);
            RELAY_STATS[R_BIG_BYTES].fetch_sub(len, Ordering::Relaxed);
        }
    }
}

/// The title memory in place under [`big_relay_on`]'s rule, as `[start,
/// end)` ranges in order, joined; empty if none.
pub(crate) fn relay_ranges() -> Vec<(usize, usize)> {
    if RELAY_STATS[R_NOW].load(Ordering::Relaxed) == 0 {
        return Vec::new();
    }
    let mut ranges: Vec<(usize, usize)> = RELAY.read().unwrap_or_else(|e| e.into_inner()).iter().map(|&(a, b, _)| (a as usize, b as usize)).collect();
    join(&mut ranges);
    ranges
}

/// `ranges` in order, joined where they overlap or touch.
fn join(ranges: &mut Vec<(usize, usize)>) {
    ranges.retain(|r| r.0 < r.1);
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for &(a, b) in ranges.iter() {
        match out.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    *ranges = out;
}

/// Whether `[at, at + len)` touches title memory in place under
/// [`big_relay_on`]'s rule.
pub(crate) fn relay_touches(at: usize, len: usize) -> bool {
    if RELAY_STATS[R_NOW].load(Ordering::Relaxed) == 0 || len == 0 {
        return false;
    }
    let (at, end) = (at as u64, (at as u64).saturating_add(len as u64));
    RELAY.read().unwrap_or_else(|e| e.into_inner()).iter().any(|&(a, b, _)| a < end && at < b)
}

/// `a` and `b` (each in order, joined): where they overlap, and what of `a`
/// lies outside `b`, both in order.
pub(crate) fn split_ranges(a: &[(usize, usize)], b: &[(usize, usize)]) -> (Vec<(usize, usize)>, Vec<(usize, usize)>) {
    let (mut both, mut rest) = (Vec::new(), Vec::new());
    for &(from, to) in a {
        let mut at = from;
        let first = b.partition_point(|r| r.1 <= from);
        for &(lo, hi) in b[first..].iter().take_while(|r| r.0 < to) {
            if at < lo {
                rest.push((at, lo));
            }
            let (x, y) = (lo.max(at), hi.min(to));
            if x < y {
                both.push((x, y));
            }
            at = at.max(hi);
        }
        if at < to {
            rest.push((at, to));
        }
    }
    (both, rest)
}

/// A submission waited `us` µs for flights that write title memory in place
/// under [`big_relay_on`]'s rule; `alone`: nothing else it read was written
/// by flights in the air.
pub(crate) fn relay_waited(us: u64, alone: bool) {
    RELAY_STATS[R_WAITS].fetch_add(1, Ordering::Relaxed);
    RELAY_STATS[R_WAIT_US].fetch_add(us, Ordering::Relaxed);
    RELAY_STATS[R_ALONE].fetch_add(u64::from(alone), Ordering::Relaxed);
}

/// A store into such memory was held `us` µs ([`relay_hold`]).
pub(crate) fn relay_held(us: u64) {
    RELAY_STATS[R_HOLDS].fetch_add(1, Ordering::Relaxed);
    RELAY_STATS[R_HOLD_US].fetch_add(us, Ordering::Relaxed);
}

/// The biggest buffer [`place_big`] takes, in bytes
/// (`VICTORY_INPLACE_BIG_MAX_MB`, 128).
fn big_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| std::env::var("VICTORY_INPLACE_BIG_MAX_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(128) << 20)
}

/// Big buffers in place now: `[start, end)` each (the same one may stand
/// twice while an old copy of a buffer made again is retired).
static BIG: std::sync::Mutex<Vec<(u64, u64)>> = std::sync::Mutex::new(Vec::new());

/// [`place_big`]'s counts: big buffers in place now and their bytes; since
/// the start: placed, turned down (named, but not placed), title buffers
/// inside a big one placed with it ([`place_inside_big`]), windows over one
/// left as copies.
static BIG_STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
const B_NOW: usize = 0;
const B_BYTES: usize = 1;
const B_PLACED: usize = 2;
const B_REFUSED: usize = 3;
const B_INSIDE: usize = 4;
const B_WINDOWS: usize = 5;

/// Whether a big buffer in place holds `[start, start + len)`: all of it
/// (`whole`, and not that very buffer), or any of it.
fn big_holding(start: u64, len: u64, whole: bool) -> bool {
    let end = start.saturating_add(len.max(1));
    BIG.lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|&(a, b)| if whole { a <= start && end <= b && (a, b) != (start, end) } else { a < end && start < b })
}

/// A big title buffer `[start, start + len)` in place, if
/// [`big_on`] and it may be (the type's header and [`big_on`] say when);
/// `None` leaves the caller to put it in the card's memory, as before.
/// `copy_over` says what host copy already holds some of its bytes, if
/// one does (asked only of a buffer that is named): what shaders write in
/// place reaches such a copy with nothing noted, so it is turned down.
/// Each named buffer is said once, placed or not, with why.
pub(crate) fn place_big(start: u64, len: u64, copy_over: impl FnOnce() -> Option<&'static str>) -> Option<Placed> {
    if !big_on() || level() == 0 {
        return None;
    }
    // Ranges named, never a class alone: a big buffer is the card's best
    // kept, and only the census knows which are rewritten every frame.
    if !only().is_some_and(|o| o.touches_range(start, len)) {
        static SAID: std::sync::Once = std::sync::Once::new();
        if only().is_none() {
            SAID.call_once(|| tracing::warn!("VICTORY_INPLACE_BIG=1 without ranges in VICTORY_INPLACE_ONLY: no big buffer is put in place (name the census's MiB)"));
        }
        return None;
    }
    let at = start & !(K64 as u64 - 1);
    let bytes = (start + len.max(1)).next_multiple_of(K64 as u64) - at;
    let refused: Option<std::borrow::Cow<'static, str>> = if bytes > big_most() {
        Some(format!("bigger than VICTORY_INPLACE_BIG_MAX_MB ({} MiB)", big_most() >> 20).into())
    } else if crate::host::late() && !big_relay_on() {
        Some("VICTORY_LATE_WAIT (or the relay) is on: a flight in the air would write the title's bytes unseen (VICTORY_INPLACE_BIG_RELAY=1 declares them)".into())
    } else if cover(start as usize, len as usize) != Cover::None {
        Some("view memory (the page pool), not private memory".into())
    } else if any_shown_elsewhere(at as usize, (at + bytes) as usize) {
        Some("pages shown at other addresses too".into())
    } else if let Some(copy) = copy_over() {
        Some(format!("another host copy holds some of it ({copy}): it would not see what shaders write in place").into())
    } else if STATS[1].load(Ordering::Relaxed) + STATS[3].load(Ordering::Relaxed) + len > most() {
        Some("over VICTORY_INPLACE_MB".into())
    } else if !private_whole(at as usize, bytes as usize) {
        Some("not private read-write memory committed whole".into())
    } else {
        None
    };
    let host = if refused.is_none() { crate::host::host() } else { None };
    let result = match (refused, host) {
        (Some(why), _) => Err(why),
        (None, None) => Err("no host device yet".into()),
        (None, Some(host)) => place_part(&host.device, start, len).map_err(|e| match e {
            None => "not private read-write memory committed whole".into(),
            Some(e) => format!("refused by the host: {e}").into(),
        }),
    };
    match result {
        Ok(placed) => {
            counted(false, len);
            BIG.lock().unwrap_or_else(|e| e.into_inner()).push((start, start + len));
            BIG_STATS[B_NOW].fetch_add(1, Ordering::Relaxed);
            BIG_STATS[B_BYTES].fetch_add(len, Ordering::Relaxed);
            BIG_STATS[B_PLACED].fetch_add(1, Ordering::Relaxed);
            relay_placed(&placed, start, len, true);
            tracing::info!(
                start = format_args!("{start:#x}"),
                len,
                locked_mb = bytes >> 20,
                relay = relay_rule(),
                "VICTORY_INPLACE_BIG: big title buffer in place (no card copy, no refresh, no upload, no compare-back); its pages stay locked while it stands"
            );
            Some(placed)
        }
        Err(why) => {
            BIG_STATS[B_REFUSED].fetch_add(1, Ordering::Relaxed);
            tracing::warn!(start = format_args!("{start:#x}"), len, why = %why, "VICTORY_INPLACE_BIG: big title buffer not in place, in the card's memory as before");
            None
        }
    }
}

/// A title buffer `[start, start + len)` inside a big buffer in place
/// ([`place_big`]), in place on the same pages, whatever [`level`],
/// `VICTORY_INPLACE_ONLY` and [`most`] say: a copy of it would not see what
/// shaders write through the big one, nor the big one what they write
/// through the copy. `None` if no big one holds it (or the host refused:
/// then said, the copy made as before).
pub(crate) fn place_inside_big(start: u64, len: u64) -> Option<Placed> {
    if BIG_STATS[B_NOW].load(Ordering::Relaxed) == 0 || !big_holding(start, len, true) {
        return None;
    }
    let host = crate::host::host()?;
    match place_part(&host.device, start, len) {
        Ok(placed) => {
            counted(false, len);
            relay_placed(&placed, start, len, false);
            let n = BIG_STATS[B_INSIDE].fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                tracing::info!(start = format_args!("{start:#x}"), len, "VICTORY_INPLACE_BIG: a title buffer inside a big one in place is in place with it");
            }
            Some(placed)
        }
        Err(e) => {
            tracing::warn!(
                start = format_args!("{start:#x}"),
                len,
                error = e.map(|e| e.to_string()).unwrap_or_else(|| "not private memory committed whole".into()),
                "VICTORY_INPLACE_BIG: a title buffer inside a big one in place could not be: a copy, which does not see what shaders write there"
            );
            None
        }
    }
}

/// Title memory in place at `[start, start + len)` is gone (with [`gone`]):
/// if it was a big buffer ([`place_big`]), it no longer is.
pub(crate) fn big_gone(start: u64, len: u64) {
    relay_gone(start, len);
    if BIG_STATS[B_NOW].load(Ordering::Relaxed) == 0 {
        return;
    }
    let mut big = BIG.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(i) = big.iter().position(|&r| r == (start, start + len)) {
        big.swap_remove(i);
        BIG_STATS[B_NOW].fetch_sub(1, Ordering::Relaxed);
        BIG_STATS[B_BYTES].fetch_sub(len, Ordering::Relaxed);
    }
}

/// Title memory `[at, at + len)` is about to show something else, or the
/// title is about to decommit, free or protect it: what is in place there
/// is let go (the tables forget it; its heap goes when the last list and
/// slot that hold it do). Called for memory the runtime maps anew; for
/// the runtime to call before the title's own `VirtualFree` once it takes
/// that call over.
pub fn title_memory_freeing(at: usize, len: usize) {
    // Renderer port 1's regions there: no longer what the title shows.
    crate::port::forget(at, len);
    if STATS[0].load(Ordering::Relaxed) + STATS[2].load(Ordering::Relaxed) == 0 {
        return;
    }
    let gone = crate::shadow::in_place_let_go(at as u64, len as u64);
    STATS[7].fetch_add(gone, Ordering::Relaxed);
}

/// The line of what is in place, every ten seconds while [`level`] is on.
fn say() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now < last + 10_000 || LAST.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let s: Vec<u64> = STATS.iter().map(|s| s.load(Ordering::Relaxed)).collect();
    tracing::info!(
        "title memory in place: {} windows {} MB, {} title buffers {} MB (no copy, no refresh, no copy-back); turned down: {} view memory or not private memory committed whole, \
         {} refused by the host, {} over VICTORY_INPLACE_MB, {} not named by VICTORY_INPLACE_ONLY; {} let go because their memory changed",
        s[0],
        s[1] >> 20,
        s[2],
        s[3] >> 20,
        s[4],
        s[5],
        s[6],
        s[8],
        s[7]
    );
    if big_on() {
        let b: Vec<u64> = BIG_STATS.iter().map(|s| s.load(Ordering::Relaxed)).collect();
        tracing::info!(
            "title memory in place, VICTORY_INPLACE_BIG: {} big buffers {} MB in place now (pages locked), {} placed and {} turned down since the start; \
             {} title buffers inside them placed with them; {} windows over them left as copies (they do not see what shaders write there)",
            b[B_NOW],
            b[B_BYTES] >> 20,
            b[B_PLACED],
            b[B_REFUSED],
            b[B_INSIDE],
            b[B_WINDOWS]
        );
    }
    if big_relay_on() {
        let r: Vec<u64> = RELAY_STATS.iter().map(|s| s.load(Ordering::Relaxed)).collect();
        for i in [R_WAITS, R_WAIT_US, R_ALONE, R_HOLDS, R_HOLD_US] {
            RELAY_STATS[i].fetch_sub(r[i], Ordering::Relaxed);
        }
        tracing::info!(
            "title memory in place under the relay (VICTORY_INPLACE_BIG_RELAY=1, late wait {}): {} in place now, {} MB, of them {} big buffers {} MB; {} placed since the start; \
             in the last 10 s: {} submissions waited for flights that write it, {:.1} ms ({} held up by it alone), {} stores into it held for flights (VICTORY_INPLACE_BIG_RELAY_HOLD={}), {:.1} ms",
            crate::host::late(),
            r[R_NOW],
            r[R_BYTES] >> 20,
            r[R_BIG],
            r[R_BIG_BYTES] >> 20,
            r[R_PLACED],
            r[R_WAITS],
            r[R_WAIT_US] as f64 / 1000.0,
            r[R_ALONE],
            r[R_HOLDS],
            relay_hold(),
            r[R_HOLD_US] as f64 / 1000.0,
        );
    }
}

/// What a heap is opened on.
pub(crate) enum From {
    /// A whole `VirtualAlloc` allocation, by its base address.
    Region(usize),
    /// A committed part of one: address and bytes.
    Part(usize, usize),
    /// A section made with `SEC_COMMIT`, by its handle.
    Section(usize),
}

/// Opens a heap on memory the process has.
pub(crate) fn open(device: &ID3D12Device, from: From) -> windows::core::Result<ID3D12Heap> {
    // While the heap stands no protection there may change: what is sealed
    // there is opened first, and sealed no more (`VICTORY_ASK_SEAL`).
    match &from {
        From::Region(at) => crate::watch::seal_exclude(*at, 0),
        From::Part(at, bytes) => crate::watch::seal_exclude(*at, *bytes),
        From::Section(_) => {}
    }
    // SAFETY: the calls take an address or a handle and check both
    // themselves; a refusal is an error code.
    unsafe {
        match from {
            From::Region(at) => device.cast::<ID3D12Device3>()?.OpenExistingHeapFromAddress(at as *const c_void),
            From::Part(at, bytes) => device.cast::<ID3D12Device13>()?.OpenExistingHeapFromAddress1(at as *const c_void, bytes),
            From::Section(handle) => device.cast::<ID3D12Device3>()?.OpenExistingHeapFromFileMapping(HANDLE(handle as *mut c_void)),
        }
    }
}

fn buffer_desc(size: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    }
}

/// A buffer of `size` bytes at `offset` (a multiple of 64 KiB) of an
/// opened heap, which shaders may read and write, in the common state.
pub(crate) fn place(device: &ID3D12Device, heap: &ID3D12Heap, offset: u64, size: u64) -> windows::core::Result<ID3D12Resource> {
    let mut placed: Option<ID3D12Resource> = None;
    // The heap is cross-adapter shared, so the buffer must say so too.
    let flags = D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    // SAFETY: plain creation in a live heap.
    unsafe { device.CreatePlacedResource(heap, offset, &buffer_desc(size, flags), D3D12_RESOURCE_STATE_COMMON, None, &mut placed)? };
    placed.ok_or_else(windows::core::Error::empty)
}

// The title's views of its physical pages, as the runtime maps them: the
// census needs them to say which view memory is one run of a section (one
// placed buffer could show it) and which is scattered pages.

struct Views {
    /// By address: bytes, the section's handle, the offset in it.
    views: BTreeMap<usize, (usize, usize, u64)>,
    /// By section and byte offset of a 64 KiB page: the address of that
    /// page in every view that shows it. A write through one view of a
    /// page is a write of the bytes every other view shows
    /// (`crate::watch` guards them all).
    pages: BTreeMap<(usize, u64), Vec<usize>>,
    /// Of those, how many are shown more than once.
    pages_twice: usize,
    // From cxchhh/victory-gta6 65c708f1c
    /// Sections by handle: bytes, and whether made committed. (After
    /// vilocity 0f44a1706: a map, as [`Views::whole`]:
    /// with `VICTORY_SECTION_MB` a request is thousands of sections.)
    sections: BTreeMap<usize, (u64, bool)>,
    /// Our own view of a whole section, by its handle (0: the host gave
    /// none), made when first asked for ([`beside`]) and kept.
    whole: BTreeMap<usize, usize>,
}

/// Read by many threads at once (write faults, landings), changed when the
/// runtime maps or unmaps.
static VIEWS: std::sync::RwLock<Views> = std::sync::RwLock::new(Views {
    views: BTreeMap::new(),
    pages: BTreeMap::new(),
    pages_twice: 0,
    sections: BTreeMap::new(),
    whole: BTreeMap::new(),
});

fn views() -> std::sync::RwLockReadGuard<'static, Views> {
    VIEWS.read().unwrap_or_else(|e| e.into_inner())
}

fn views_mut() -> std::sync::RwLockWriteGuard<'static, Views> {
    VIEWS.write().unwrap_or_else(|e| e.into_inner())
}

/// The runtime made a section of `bytes` for physical pages; `committed`
/// if with `SEC_COMMIT` (only such a section can be opened as a heap).
pub fn title_memory_section(section: usize, bytes: u64, committed: bool) {
    let mut v = views_mut();
    // A handle's number given out again: the view was of the section that
    // had it before (it stays mapped: someone may be writing through it).
    v.whole.remove(&section);
    v.sections.insert(section, (bytes, committed));
}

/// The runtime lets go of a section, and of its handle: no view the title
/// sees is of it any more, and [`beside`]'s view goes.
pub fn title_memory_section_gone(section: usize) {
    let whole = {
        views_mut().whole.remove(&section)
    };
    if let Some(base) = whole.filter(|&base| base != 0) {
        // SAFETY: a view of ours. Who writes through it found the section
        // in a view the title saw and holds off its unmapping
        // (`crate::watch::title_memory_reading`), which came before this.
        unsafe { mem::UnmapViewOfFile(mem::MEMORY_MAPPED_VIEW_ADDRESS { Value: base as *mut c_void }) };
    }
}

/// The runtime mapped `[at, at + len)` as a view of `section` from
/// `offset` on. Call after [`crate::title_memory_remapped`] of the range.
pub fn title_memory_view(at: usize, len: usize, section: usize, offset: u64) {
    crate::known_committed::viewed(at, len);
    {
        let mut v = views_mut();
        v.views.insert(at, (len, section, offset));
        for k in 0..len.div_ceil(K64) {
            let shown = v.pages.entry((section, offset + (k * K64) as u64)).or_default();
            shown.push(at + k * K64);
            let twice = shown.len() == 2;
            v.pages_twice += usize::from(twice);
        }
    }
    // This view is writable from now on: a guard over the same bytes at
    // another view must look at them again, and the pages are noted written
    // there (`crate::watch`).
    crate::watch::views_mapped(section, offset, len);
}

/// What `[at, at + len)` showed is gone ([`crate::title_memory_remapped`]):
/// the views that touch it are forgotten (the runtime tells again those it
/// maps anew).
pub(crate) fn views_gone(at: usize, len: usize) {
    let mut v = views_mut();
    if v.views.is_empty() {
        return;
    }
    let end = at.saturating_add(len);
    let first = v.views.range(..=at).next_back().filter(|(base, view)| *base + view.0 > at).map(|(base, _)| *base);
    let gone: Vec<usize> = first.into_iter().chain(v.views.range(at.saturating_add(1)..end).map(|(base, _)| *base)).collect();
    for base in gone {
        let Some((bytes, section, offset)) = v.views.remove(&base) else {
            continue;
        };
        for k in 0..bytes.div_ceil(K64) {
            let key = (section, offset + (k * K64) as u64);
            if let Some(pages) = v.pages.get_mut(&key) {
                let page = base + k * K64;
                let before = pages.len();
                pages.retain(|&shown| shown != page);
                let after = pages.len();
                if after == 0 {
                    v.pages.remove(&key);
                }
                v.pages_twice = v.pages_twice.saturating_sub(usize::from(before >= 2 && after < 2));
            }
        }
    }
}

/// The view of physical pages that holds `at`: its address and bytes, as
/// the runtime told of it ([`title_memory_view`]). One view is one mapping
/// of the host's, so a change of protection over pages of one view is one
/// call, and over two it fails (`crate::watch`'s `VICTORY_GUARD_MERGE`).
/// From trustno1-coder/VIctory-NVIDIA 80c05dd8ab.
pub(crate) fn view_span(at: usize) -> Option<(usize, usize)> {
    views().views.range(..=at).next_back().filter(|(base, view)| at < **base + view.0).map(|(&base, view)| (base, view.0))
}

/// The address of the first view the runtime told of that begins after `at`.
/// From trustno1-coder/VIctory-NVIDIA 80c05dd8ab.
pub(crate) fn view_after(at: usize) -> Option<usize> {
    views().views.range(at.saturating_add(1)..).next().map(|(&base, _)| base)
}

/// The 64 KiB pages of `[start, end)` that the title shows at other
/// addresses too, in address order, each with those; not the ones it shows
/// in very many views (`crate::watch::MANY_VIEWS`).
pub(crate) fn shown_elsewhere(start: usize, end: usize) -> Vec<(usize, Vec<usize>)> {
    shown_elsewhere_or_many(start, end, None)
}

/// [`shown_elsewhere`]; and the pages it leaves out for being shown in more
/// than `crate::watch::MANY_VIEWS` views added to `many`, when given: their
/// other views are never made read-only, so a block of one is never clean
/// (`crate::watch`'s cover; from lobomfz/VIctory-xmem 009e892, Luxuride).
pub(crate) fn shown_elsewhere_or_many(start: usize, end: usize, mut many: Option<&mut Vec<usize>>) -> Vec<(usize, Vec<usize>)> {
    let v = views();
    let mut out = Vec::new();
    if start >= end || v.pages_twice == 0 {
        return out;
    }
    let first = v.views.range(..=start).next_back().filter(|(base, view)| *base + view.0 > start).map(|(base, _)| *base);
    for (&base, &(bytes, section, offset)) in v.views.range(first.unwrap_or(start)..end) {
        let from = start.max(base) & !(K64 - 1);
        for page in (from..end.min(base + bytes)).step_by(K64) {
            let Some(shown) = v.pages.get(&(section, offset + (page - base) as u64)) else {
                continue;
            };
            if (2..=crate::watch::MANY_VIEWS).contains(&shown.len()) {
                out.push((page, shown.iter().copied().filter(|&at| at != page).collect()));
            } else if shown.len() > crate::watch::MANY_VIEWS
                && let Some(many) = many.as_deref_mut()
            {
                many.push(page);
            }
        }
    }
    out
}

/// The 64 KiB pages at other addresses that show a page of `[start, end)`,
/// however many views show it (unlike [`shown_elsewhere`]), added to `out`
/// as (address, end). For the frame limit by ranges
/// (`VICTORY_FRAMES_IN_FLIGHT_RANGES`): a landing through one of them writes
/// what is read through another.
pub(crate) fn alias_spans(start: usize, end: usize, out: &mut Vec<(usize, usize)>) {
    let v = views();
    if start >= end || v.pages_twice == 0 {
        return;
    }
    let first = v.views.range(..=start).next_back().filter(|(base, view)| *base + view.0 > start).map(|(base, _)| *base);
    for (&base, &(bytes, section, offset)) in v.views.range(first.unwrap_or(start)..end) {
        let from = start.max(base) & !(K64 - 1);
        for page in (from..end.min(base + bytes)).step_by(K64) {
            if let Some(shown) = v.pages.get(&(section, offset + (page - base) as u64))
                && shown.len() >= 2
            {
                out.extend(shown.iter().filter(|&&at| at != page).map(|&at| (at, at + K64)));
            }
        }
    }
}

/// Whether one of the 64 KiB pages of `[start, end)` is one
/// [`shown_elsewhere`] gives, without making the list.
pub(crate) fn any_shown_elsewhere(start: usize, end: usize) -> bool {
    let v = views();
    if start >= end || v.pages_twice == 0 {
        return false;
    }
    let first = v.views.range(..=start).next_back().filter(|(base, view)| *base + view.0 > start).map(|(base, _)| *base);
    for (&base, &(bytes, section, offset)) in v.views.range(first.unwrap_or(start)..end) {
        let from = start.max(base) & !(K64 - 1);
        for page in (from..end.min(base + bytes)).step_by(K64) {
            if v.pages.get(&(section, offset + (page - base) as u64)).is_some_and(|shown| (2..=crate::watch::MANY_VIEWS).contains(&shown.len())) {
                return true;
            }
        }
    }
    false
}

/// The 64 KiB pages at other addresses that show a page of `[start, end)`,
/// however many views show it (unlike [`shown_elsewhere`]); `None` if they are
/// more than `most`. From ProjectLeonida/mandy 1d22590b9.
pub(crate) fn shown_anywhere_else(start: usize, end: usize, most: usize) -> Option<Vec<usize>> {
    let v = views();
    let mut out = Vec::new();
    if start >= end || v.pages_twice == 0 {
        return Some(out);
    }
    let first = v.views.range(..=start).next_back().filter(|(base, view)| *base + view.0 > start).map(|(base, _)| *base);
    for (&base, &(bytes, section, offset)) in v.views.range(first.unwrap_or(start)..end) {
        let from = start.max(base) & !(K64 - 1);
        for page in (from..end.min(base + bytes)).step_by(K64) {
            let Some(shown) = v.pages.get(&(section, offset + (page - base) as u64)) else {
                continue;
            };
            if shown.len() < 2 {
                continue;
            }
            if out.len() + shown.len() - 1 > most {
                return None;
            }
            out.extend(shown.iter().copied().filter(|&at| at != page));
        }
    }
    Some(out)
}

/// The address of the 64 KiB page shown at `page` in every title view that
/// shows it, `page`'s own address included; empty if `page` is not a view.
pub(crate) fn pages_of(page: usize) -> Vec<usize> {
    let v = views();
    let Some((&base, &(bytes, section, offset))) = v.views.range(..=page).next_back() else {
        return Vec::new();
    };
    let within = page.wrapping_sub(base);
    if within >= bytes || !within.is_multiple_of(K64) {
        return Vec::new();
    }
    v.pages.get(&(section, offset + within as u64)).cloned().unwrap_or_default()
}

/// Whether a 64 KiB page of `[start, end)` is shown at another address too,
/// however many views show it (unlike [`shown_elsewhere`]): a block the card
/// owns ([`crate::gpu_owned`]) must have no other writable address.
/// From RedLightDOWN/VIvidia 0c14ae5eff.
pub(crate) fn has_aliases(start: usize, end: usize) -> bool {
    let v = views();
    if start >= end || v.pages_twice == 0 {
        return false;
    }
    let first = v.views.range(..=start).next_back().filter(|(base, view)| *base + view.0 > start).map(|(base, _)| *base);
    for (&base, &(bytes, section, offset)) in v.views.range(first.unwrap_or(start)..end) {
        let from = start.max(base) & !(K64 - 1);
        for page in (from..end.min(base + bytes)).step_by(K64) {
            if v.pages.get(&(section, offset + (page - base) as u64)).is_some_and(|shown| shown.len() >= 2) {
                return true;
            }
        }
    }
    false
}

/// [`views_of_section`] with the pages shown in very many views too.
/// From RedLightDOWN/VIvidia 0c14ae5eff.
pub(crate) fn all_views_of_section(section: usize, offset: u64, len: usize) -> Vec<(usize, usize)> {
    if len == 0 {
        return Vec::new();
    }
    let v = views();
    let end = offset.saturating_add(len as u64);
    let mut pages: Vec<usize> = Vec::new();
    let mut at = offset - offset % K64 as u64;
    while at < end {
        if let Some(shown) = v.pages.get(&(section, at)) {
            pages.extend(shown.iter().copied());
        }
        match at.checked_add(K64 as u64) {
            Some(next) => at = next,
            None => break,
        }
    }
    pages.sort_unstable();
    pages.dedup();
    let mut runs: Vec<(usize, usize)> = Vec::with_capacity(pages.len());
    for page in pages {
        match runs.last_mut() {
            Some((first, bytes)) if *first + *bytes == page => *bytes += K64,
            _ => runs.push((page, K64)),
        }
    }
    runs
}

/// The title views that show any of the physical bytes `[offset, offset +
/// len)` of `section`, as `(address, bytes)` ranges in address order; not
/// those of a page shown in very many views (`MANY_VIEWS`).
pub(crate) fn views_of_section(section: usize, offset: u64, len: usize) -> Vec<(usize, usize)> {
    if len == 0 {
        return Vec::new();
    }
    let v = views();
    let end = offset.saturating_add(len as u64);
    let mut pages: Vec<usize> = Vec::new();
    let mut at = offset - offset % K64 as u64;
    while at < end {
        if let Some(shown) = v.pages.get(&(section, at))
            && shown.len() <= crate::watch::MANY_VIEWS
        {
            pages.extend(shown.iter().copied());
        }
        match at.checked_add(K64 as u64) {
            Some(next) => at = next,
            None => break,
        }
    }
    pages.sort_unstable();
    pages.dedup();
    let mut runs: Vec<(usize, usize)> = Vec::with_capacity(pages.len());
    for page in pages {
        match runs.last_mut() {
            Some((first, bytes)) if *first + *bytes == page => *bytes += K64,
            _ => runs.push((page, K64)),
        }
    }
    runs
}

/// How many bytes of `[at, at + len)` views of physical pages show; `None`
/// if no view touches it (nothing is mapped there, or memory of another
/// kind). The runtime's own record of what it mapped: no question to the
/// host.
pub(crate) fn shown_bytes(at: usize, len: usize) -> Option<u64> {
    let end = at.saturating_add(len);
    let v = views();
    let first = v.views.range(..=at).next_back();
    let rest = v.views.range(at.saturating_add(1)..end.max(at.saturating_add(1)));
    let (mut there, mut any) = (0u64, false);
    for (&base, view) in first.into_iter().chain(rest) {
        let (from, to) = (base.max(at), base.saturating_add(view.0).min(end));
        if from < to {
            there += (to - from) as u64;
            any = true;
        }
    }
    any.then_some(there)
}

/// For each of `addresses`, whether a view of physical pages shows it, with
/// one look at the views for all (`crate::wset`'s working-set watch).
pub(crate) fn shown_each(addresses: &[usize]) -> Vec<bool> {
    let v = views();
    addresses.iter().map(|&at| v.views.range(..=at).next_back().is_some_and(|(&base, view)| base.saturating_add(view.0) > at)).collect()
}

/// For each of `addresses`, whether it lies in one of our own views of a
/// whole section ([`beside`]), with one look at the views for all
/// (`crate::wset`'s working-set watch).
pub(crate) fn ours_each(addresses: &[usize]) -> Vec<bool> {
    let v = views();
    if v.whole.is_empty() {
        return vec![false; addresses.len()];
    }
    let ours: BTreeMap<usize, usize> = v
        .whole
        .iter()
        .filter(|&(_, &base)| base != 0)
        .filter_map(|(section, &base)| v.sections.get(section).map(|&(bytes, _)| (base, bytes as usize)))
        .collect();
    addresses.iter().map(|&at| ours.range(..=at).next_back().is_some_and(|(&base, &bytes)| at < base.saturating_add(bytes))).collect()
}

/// What of `[at, at + len)` views of physical pages show, in order, pieces
/// that touch as one: (address, bytes). Empty: nothing, or memory of another
/// kind.
pub(crate) fn shown_runs(at: usize, len: usize) -> Vec<(usize, usize)> {
    let end = at.saturating_add(len);
    let v = views();
    let first = v.views.range(..=at).next_back();
    let rest = v.views.range(at.saturating_add(1)..end.max(at.saturating_add(1)));
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (&base, view) in first.into_iter().chain(rest) {
        let (from, to) = (base.max(at), base.saturating_add(view.0).min(end));
        if from >= to {
            continue;
        }
        match runs.last_mut() {
            Some((run, bytes)) if *run + *bytes == from => *bytes += to - from,
            _ => runs.push((from, to - from)),
        }
    }
    runs
}

/// How the views cover `[at, at + len)`.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(crate) enum Cover {
    /// No view holds its first byte.
    None,
    /// Views hold a part of it only.
    Holes,
    /// Views hold all of it, from more than one place.
    Scattered,
    /// All of it is one run of one section: the section and the offset of
    /// `at` in it.
    Run(usize, u64),
}

fn cover_in(views: &BTreeMap<usize, (usize, usize, u64)>, at: usize, len: usize) -> Cover {
    let end = at + len.max(1);
    let Some((&base, &(bytes, section, offset))) = views.range(..=at).next_back().filter(|(base, view)| *base + view.0 > at) else {
        return Cover::None;
    };
    let first = (section, offset + (at - base) as u64);
    let (mut reached, mut one) = (base + bytes, true);
    while reached < end {
        let Some(&(bytes, s, o)) = views.get(&reached) else {
            return Cover::Holes;
        };
        one &= s == first.0 && o == first.1 + (reached - at) as u64;
        reached += bytes;
    }
    if one { Cover::Run(first.0, first.1) } else { Cover::Scattered }
}

/// [`Cover`] of `[at, at + len)` by the title's views as they are now.
pub(crate) fn cover(at: usize, len: usize) -> Cover {
    cover_in(&views().views, at, len)
}

/// The whole stretch of views around `[at, at + len)` that follow one
/// another in memory and in one section alike, if the range is one run of a
/// section ([`Cover::Run`]): its first address, its bytes, the section and
/// the offset of its first byte in it.
pub(crate) fn stretch(at: usize, len: usize) -> Option<(usize, usize, usize, u64)> {
    let v = views();
    stretch_in(&v.views, at, len)
}

fn stretch_in(views: &BTreeMap<usize, (usize, usize, u64)>, at: usize, len: usize) -> Option<(usize, usize, usize, u64)> {
    let Cover::Run(section, offset) = cover_in(views, at, len) else {
        return None;
    };
    // Every view of the stretch has the same address less section offset.
    let delta = at as i128 - offset as i128;
    let follows = |a: usize, s: usize, o: u64| s == section && a as i128 - o as i128 == delta;
    let (&first, &(n, _, _)) = views.range(..=at).next_back()?;
    let mut start = first;
    for (&a, &(n, s, o)) in views.range(..first).rev() {
        if a + n != start || !follows(a, s, o) {
            break;
        }
        start = a;
    }
    let mut stop = first + n;
    for (&a, &(n, s, o)) in views.range(first + 1..) {
        if a != stop || !follows(a, s, o) {
            break;
        }
        stop = a + n;
    }
    Some((start, stop - start, section, (start as i128 - delta) as u64))
}

/// Another address of the title memory `[at, at + len)`, if it is a view of
/// the title's pages, all of it one run of a section: in a view of ours of
/// the whole section, which is never guarded (`crate::watch`) nor changed.
///
/// The section's pages are reserved and the runtime commits each before it
/// shows it, which holds for every view of the section. The caller holds
/// `crate::watch::title_memory_reading`: until it lets go the title sees
/// the same pages at `at`.
pub(crate) fn beside(at: usize, len: usize) -> Option<usize> {
    let known = {
        let v = views();
        let Cover::Run(section, offset) = cover_in(&v.views, at, len) else {
            return None;
        };
        v.whole.get(&section).map(|&base| (base, offset))
    };
    if let Some((base, offset)) = known {
        return (base != 0).then(|| base + offset as usize);
    }
    let mut v = views_mut();
    let Cover::Run(section, offset) = cover_in(&v.views, at, len) else {
        return None;
    };
    let base = match v.whole.get(&section) {
        Some(&base) => base,
        None => {
            let &(bytes, _) = v.sections.get(&section)?;
            // SAFETY: the whole of a section the runtime made; a view the
            // title sees is of it, so its handle is open.
            let base = unsafe { mem::MapViewOfFile(section as _, mem::FILE_MAP_WRITE, 0, 0, bytes as usize) }.Value as usize;
            if base == 0 {
                tracing::warn!(error = %std::io::Error::last_os_error(), "no view of the title's pages beside its own");
            }
            v.whole.insert(section, base);
            base
        }
    };
    (base != 0).then(|| base + offset as usize)
}

/// Our own address of the 64 KiB page the title sees at `page` ([`beside`]),
/// and every address the title sees it at (0: no more); `None` if the page is
/// in no view of a section, or in very many. While the caller holds
/// `crate::watch::title_memory_reading`.
pub(crate) fn beside_page(page: usize) -> Option<(usize, [usize; 8])> {
    for asked in [false, true] {
        {
            let v = views();
            let (&base, &(bytes, section, offset)) = v.views.range(..=page).next_back()?;
            let within = page.wrapping_sub(base);
            if within >= bytes || !within.is_multiple_of(K64) {
                return None;
            }
            let offset = offset + within as u64;
            if let Some(&whole) = v.whole.get(&section) {
                let mut shown = [0; 8];
                let all = v.pages.get(&(section, offset))?;
                shown.get_mut(..all.len())?.copy_from_slice(all);
                return (whole != 0).then(|| (whole + offset as usize, shown));
            }
        }
        if asked || beside(page, K64).is_none() {
            return None;
        }
    }
    None
}

/// Whether `[at, at + len)` is private memory, all committed and
/// read-write: what [`From::Part`] takes. One question to Windows (it
/// walks the page tables to the end of the pages that share the first
/// one's state: a millisecond in the title's big blocks, so ask when a
/// copy is made, not when it is used).
pub(crate) fn private_whole(at: usize, len: usize) -> bool {
    // SAFETY: plain data filled in by the query.
    let mut info: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { mem::VirtualQuery(at as *const c_void, &mut info, size_of_val(&info)) };
    n != 0
        && info.State == mem::MEM_COMMIT
        && info.Type == mem::MEM_PRIVATE
        && info.Protect == mem::PAGE_READWRITE
        && (info.BaseAddress as usize).saturating_add(info.RegionSize) >= at.saturating_add(len)
}

fn hr<T>(result: &windows::core::Result<T>) -> String {
    match result {
        Ok(_) => "ok".to_owned(),
        Err(e) => format!("REFUSED {:#010x} ({})", e.code().0, e.message().trim()),
    }
}

/// A queue, a list and a fence of the probe's own on `device`: nothing of
/// the host's submissions is touched.
pub(crate) struct Rig {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    done: u64,
    event: HANDLE,
}

impl Drop for Rig {
    fn drop(&mut self) {
        // SAFETY: our event.
        unsafe {
            let _ = windows::Win32::Foundation::CloseHandle(self.event);
        }
    }
}

impl Rig {
    pub(crate) fn new(device: &ID3D12Device) -> windows::core::Result<Rig> {
        // SAFETY: plain creation of objects of our own.
        unsafe {
            let queue: ID3D12CommandQueue =
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })?;
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
            list.Close()?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let event = CreateEventW(None, false, false, None)?;
            Ok(Rig { device: device.clone(), queue, allocator, list, fence, done: 0, event })
        }
    }

    /// Records with `record`, runs it and waits (ten seconds at most).
    fn run(&mut self, record: impl FnOnce(&ID3D12GraphicsCommandList)) -> windows::core::Result<()> {
        // SAFETY: our own list and queue, one run at a time.
        unsafe {
            self.allocator.Reset()?;
            self.list.Reset(&self.allocator, None)?;
            record(&self.list);
            self.list.Close()?;
            self.queue.ExecuteCommandLists(&[Some(self.list.cast()?)]);
            self.done += 1;
            self.queue.Signal(&self.fence, self.done)?;
            self.fence.SetEventOnCompletion(self.done, self.event)?;
            if WaitForSingleObject(self.event, 10_000).0 != 0 {
                return Err(windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL));
            }
            self.device.GetDeviceRemovedReason()
        }
    }

    fn committed(&self, kind: D3D12_HEAP_TYPE, size: u64, state: D3D12_RESOURCE_STATES) -> windows::core::Result<ID3D12Resource> {
        let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        unsafe {
            self.device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer_desc(size, D3D12_RESOURCE_FLAG_NONE), state, None, &mut buffer)?
        };
        buffer.ok_or_else(windows::core::Error::empty)
    }

    /// What the GPU reads of `size` bytes of `resource` from `offset`.
    pub(crate) fn fetch(&mut self, resource: &ID3D12Resource, offset: u64, size: usize) -> windows::core::Result<Vec<u8>> {
        let back = self.committed(D3D12_HEAP_TYPE_READBACK, size as u64, D3D12_RESOURCE_STATE_COPY_DEST)?;
        // SAFETY: two live buffers, the range inside both.
        self.run(|list| unsafe { list.CopyBufferRegion(&back, 0, resource, offset, size as u64) })?;
        let mut data = std::ptr::null_mut();
        // SAFETY: the mapping holds `size` bytes until unmapped.
        unsafe {
            back.Map(0, None, Some(&mut data))?;
            let bytes = std::slice::from_raw_parts(data.cast::<u8>(), size).to_vec();
            back.Unmap(0, None);
            Ok(bytes)
        }
    }

    /// The GPU writes `bytes` at `offset` of `resource` (a copy).
    pub(crate) fn store(&mut self, resource: &ID3D12Resource, offset: u64, bytes: &[u8]) -> windows::core::Result<()> {
        let up = self.committed(D3D12_HEAP_TYPE_UPLOAD, bytes.len() as u64, D3D12_RESOURCE_STATE_GENERIC_READ)?;
        let mut data = std::ptr::null_mut();
        // SAFETY: the mapping holds the buffer's bytes until unmapped.
        unsafe {
            up.Map(0, None, Some(&mut data))?;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), data.cast::<u8>(), bytes.len());
            up.Unmap(0, None);
        }
        // SAFETY: two live buffers, the range inside both.
        self.run(|list| unsafe { list.CopyBufferRegion(resource, offset, &up, 0, bytes.len() as u64) })
    }

    /// A compute shader stores, through a root unordered-access view at
    /// `gpu`, the sum of the buffer's first two words in its third.
    fn shade(&mut self, gpu: u64) -> windows::core::Result<()> {
        const SOURCE: &str = "#define RS \"UAV(u0)\"\nRWByteAddressBuffer b : register(u0);\n[RootSignature(RS)]\n[numthreads(1, 1, 1)]\nvoid main() { b.Store(8, b.Load(0) + b.Load(4)); }\n";
        let mut code: Option<ID3DBlob> = None;
        // SAFETY: the source and names live through the call; then the
        // blob's own bytes, which hold the root signature too.
        let (root, pso): (ID3D12RootSignature, ID3D12PipelineState) = unsafe {
            D3DCompile(SOURCE.as_ptr().cast(), SOURCE.len(), s!("inplace"), None, None, s!("main"), s!("cs_5_1"), 0, 0, &mut code, None)?;
            let code = code.ok_or_else(windows::core::Error::empty)?;
            let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
            let root: ID3D12RootSignature = self.device.CreateRootSignature(0, bytes)?;
            let pso = self.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
                ..Default::default()
            })?;
            (root, pso)
        };
        // SAFETY: an open list of ours; the view names a live buffer.
        self.run(|list| unsafe {
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            list.SetComputeRootUnorderedAccessView(0, gpu);
            list.Dispatch(1, 1, 1);
        })
    }

    /// Milliseconds the card takes to copy `bytes` of `from` into its own
    /// memory, the best of three.
    fn copy_ms(&mut self, from: &ID3D12Resource, bytes: u64) -> windows::core::Result<f64> {
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut to: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        unsafe {
            self.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer_desc(bytes, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_COMMON, None, &mut to)?
        };
        let to = to.ok_or_else(windows::core::Error::empty)?;
        let mut best = f64::MAX;
        for _ in 0..3 {
            let started = std::time::Instant::now();
            // SAFETY: two live buffers of `bytes` bytes or more.
            self.run(|list| unsafe { list.CopyBufferRegion(&to, 0, from, 0, bytes) })?;
            best = best.min(started.elapsed().as_secs_f64() * 1000.0);
        }
        Ok(best)
    }
}

fn fill(at: *mut u8, len: usize, seed: u8) {
    for i in 0..len {
        // SAFETY: the caller's own committed memory of `len` bytes.
        unsafe { at.add(i).write((i as u8).wrapping_mul(31).wrapping_add(seed)) };
    }
}

fn same(at: *const u8, bytes: &[u8]) -> bool {
    // SAFETY: the caller's own committed memory of that length.
    unsafe { std::slice::from_raw_parts(at, bytes.len()) == bytes }
}

/// The process's working set in MB.
fn working_set_mb() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    let mut counters = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(windows_sys::Win32::System::Threading::GetCurrentProcess(), &mut counters, counters.cb) };
    counters.WorkingSetSize as u64 >> 20
}

/// What the probe found. The lines are the whole account; the flags are
/// what the stages build on.
#[derive(Default)]
pub(crate) struct Probe {
    pub(crate) lines: Vec<String>,
    /// A part of private, write-watched memory opens, a buffer in it shows
    /// the memory's bytes to the GPU, also those the CPU wrote afterwards.
    pub(crate) part_reads: bool,
    /// What the GPU writes there (a copy, and a shader through unordered
    /// access) the CPU reads at the memory's address.
    pub(crate) part_writes: bool,
    /// The same two for a committed section, through a view of it.
    pub(crate) section_reads: bool,
    pub(crate) section_writes: bool,
    /// The section's heap outlives the view: the GPU's write with no view
    /// mapped shows in a view mapped afterwards.
    pub(crate) section_outlives_views: bool,
    /// A section made with `SEC_RESERVE` (as `xmem` makes the page pool)
    /// was refused.
    pub(crate) reserved_section_refused: bool,
}

/// Tries the openings on memory of the probe's own, made the way `xmem`
/// makes title memory, with a queue of its own on `device`; `memory`
/// gives the card's memory account (`Host::video_memory`) where there is
/// one. Nothing of the title's is touched. `mb` is the size of the cost
/// measurement (0 leaves it out).
pub(crate) fn probe(device: &ID3D12Device, memory: &dyn Fn() -> Option<[u64; 4]>, mb: usize) -> Probe {
    let mut p = Probe::default();
    let mut rig = match Rig::new(device) {
        Ok(rig) => rig,
        Err(e) => {
            p.lines.push(format!("no queue of its own: {e}"));
            return p;
        }
    };
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: a plain query that fills our structure.
    let _ = unsafe { device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut options).cast(), size_of_val(&options) as u32) };
    p.lines.push(format!(
        "the device: ID3D12Device3 {}, ID3D12Device13 {} (parts of an allocation); cross-adapter row-major textures {}; heap tier {}",
        device.cast::<ID3D12Device3>().is_ok(),
        device.cast::<ID3D12Device13>().is_ok(),
        options.CrossAdapterRowMajorTextureSupported.as_bool(),
        options.ResourceHeapTier.0
    ));
    // SAFETY: memory of the probe's own, made and released here; every
    // address used lies inside it.
    unsafe {
        private(&mut p, &mut rig);
        section(&mut p, &mut rig);
        if mb > 0 {
            cost(&mut p, &mut rig, memory, mb);
        }
    }
    p.lines.push(format!(
        "VERDICT: private memory in place: reads {}, writes {}; the page pool's section in place: reads {}, writes {}, whatever the views do {}; \
         a reserved section is refused {} (the pool must be made committed to be opened)",
        p.part_reads, p.part_writes, p.section_reads, p.section_writes, p.section_outlives_views, p.reserved_section_refused
    ));
    p
}

fn describe(heap: &ID3D12Heap) -> String {
    // SAFETY: a plain query.
    let d = unsafe { heap.GetDesc() };
    format!(
        "heap of {} KiB: type {} (4 = custom), CPU pages {} (3 = write-back), pool {} (1 = the PC's memory), alignment {}, flags {:#x} (0x1 shared, 0x20 cross-adapter, 0x200 write watch, 0x400 shader atomics)",
        d.SizeInBytes >> 10,
        d.Properties.Type.0,
        d.Properties.CPUPageProperty.0,
        d.Properties.MemoryPoolPreference.0,
        d.Alignment,
        d.Flags.0
    )
}

/// Private memory, reserved as `xmem` reserves the title's heaps
/// (committed, read-write, write-watched): a part of it opened.
unsafe fn private(p: &mut Probe, rig: &mut Rig) {
    const SIZE: usize = 64 * K64;
    // SAFETY (the whole function): the allocation below, `SIZE` bytes.
    unsafe {
        let base = mem::VirtualAlloc(std::ptr::null(), SIZE, mem::MEM_RESERVE | mem::MEM_COMMIT | MEM_WRITE_WATCH, mem::PAGE_READWRITE).cast::<u8>();
        if base.is_null() {
            p.lines.push("private memory: none to try with".to_owned());
            return;
        }
        // The part: 16 pages from the 16th on.
        let (at, bytes) = (base.add(16 * K64), 16 * K64);
        let whole = open(&rig.device, From::Region(base as usize));
        p.lines.push(format!("private memory, the whole allocation (OpenExistingHeapFromAddress): {}", hr(&whole)));
        drop(whole);
        let opened = open(&rig.device, From::Part(at as usize, bytes));
        p.lines.push(format!("private memory, a part of it (OpenExistingHeapFromAddress1): {}", hr(&opened)));
        if let Ok(heap) = &opened {
            p.lines.push(format!("  {}", describe(heap)));
            let placed = place(&rig.device, heap, K64 as u64, 4 * K64 as u64);
            p.lines.push(format!("  a buffer placed in it (cross-adapter, unordered access): {}", hr(&placed)));
            if let Ok(buffer) = &placed {
                let memory = at.add(K64);
                fill(memory, 4 * K64, 1);
                let first = rig.fetch(buffer, 0, 4 * K64).is_ok_and(|got| same(memory, &got));
                fill(memory, 4 * K64, 77);
                let second = rig.fetch(buffer, 0, 4 * K64).is_ok_and(|got| same(memory, &got));
                p.part_reads = first && second;
                p.lines.push(format!("  the GPU reads the memory's bytes: {first}; and those the CPU wrote afterwards, with no call in between: {second}"));
                mem::ResetWriteWatch(base.cast(), SIZE);
                let new: Vec<u8> = (0..K64).map(|i| (i as u8) ^ 0x5a).collect();
                let copied = rig.store(buffer, 4096, &new).is_ok() && same(memory.add(4096), &new);
                let (mut found, mut count, mut granularity) = ([0usize; 64], 64usize, 0u32);
                let watched = mem::GetWriteWatch(0, base.cast(), SIZE, found.as_mut_ptr().cast(), &mut count, &mut granularity) == 0;
                memory.cast::<[u32; 3]>().write([40, 2, 0]);
                let shaded = rig.shade(buffer.GetGPUVirtualAddress());
                let shader = shaded.is_ok() && memory.cast::<[u32; 3]>().read()[2] == 42;
                p.part_writes = copied && shader;
                p.lines.push(format!(
                    "  the CPU reads at the memory's address what the GPU wrote: by a copy {copied}; by a shader through unordered access {shader} ({}); \
                     write watching saw {} of the copy's 16 pages{}",
                    hr(&shaded),
                    if watched { count } else { 0 },
                    if watched { "" } else { " (the asking failed)" }
                ));
            }
            // What the title can still do with the pages while the heap stands.
            let mut old = 0;
            let protect_in = mem::VirtualProtect(at.add(8 * K64).cast(), K64, mem::PAGE_READONLY, &mut old) != 0;
            if protect_in {
                mem::VirtualProtect(at.add(8 * K64).cast(), K64, mem::PAGE_READWRITE, &mut old);
            }
            let decommit_in = mem::VirtualFree(at.add(9 * K64).cast(), K64, mem::MEM_DECOMMIT) != 0;
            let decommit_out = mem::VirtualFree(base.add(40 * K64).cast(), K64, mem::MEM_DECOMMIT) != 0;
            p.lines.push(format!(
                "  with the heap standing, the title's own calls: read-only inside the part {protect_in}, decommit inside {decommit_in}, decommit outside {decommit_out} \
                 (false inside means the heap must go before the title frees or guards those pages)"
            ));
            drop(placed);
        }
        drop(opened);
        let freed = mem::VirtualFree(base.cast(), 0, mem::MEM_RELEASE) != 0;
        p.lines.push(format!("  released after the heap went: {freed}"));
    }
}

/// A section and a view of it in a placeholder, as `xmem` maps physical
/// pages: reserved (as it is made today) and committed.
unsafe fn section(p: &mut Probe, rig: &mut Rig) {
    const SIZE: usize = 32 * K64;
    // SAFETY (the whole function): the sections, placeholder and views
    // made below.
    unsafe {
        let process = windows_sys::Win32::System::Threading::GetCurrentProcess();
        let invalid = windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        let reserved = mem::CreateFileMappingW(invalid, std::ptr::null(), mem::PAGE_READWRITE | mem::SEC_RESERVE, 0, SIZE as u32, std::ptr::null());
        if !reserved.is_null() {
            let opened = open(&rig.device, From::Section(reserved as usize));
            p.reserved_section_refused = opened.is_err();
            p.lines.push(format!("a section made reserved, as the page pool is today (OpenExistingHeapFromFileMapping): {}", hr(&opened)));
            drop(opened);
            windows_sys::Win32::Foundation::CloseHandle(reserved);
        }
        let handle = mem::CreateFileMappingW(invalid, std::ptr::null(), mem::PAGE_READWRITE | mem::SEC_COMMIT, 0, SIZE as u32, std::ptr::null());
        let hole = mem::VirtualAlloc2(process, std::ptr::null(), SIZE, mem::MEM_RESERVE | mem::MEM_RESERVE_PLACEHOLDER, mem::PAGE_NOACCESS, std::ptr::null_mut(), 0).cast::<u8>();
        if handle.is_null() || hole.is_null() {
            p.lines.push("a committed section: none to try with".to_owned());
            return;
        }
        // Pages 4..12 of the section at the placeholder's start.
        mem::VirtualFree(hole.cast(), 8 * K64, mem::MEM_RELEASE | mem::MEM_PRESERVE_PLACEHOLDER);
        let view = mem::MapViewOfFile3(handle, process, hole.cast(), (4 * K64) as u64, 8 * K64, mem::MEM_REPLACE_PLACEHOLDER, mem::PAGE_READWRITE, std::ptr::null_mut(), 0);
        let opened = open(&rig.device, From::Section(handle as usize));
        p.lines.push(format!("a section made committed (OpenExistingHeapFromFileMapping): {}", hr(&opened)));
        let mut unmapped = false;
        if let (Ok(heap), false) = (&opened, view.Value.is_null()) {
            p.lines.push(format!("  {}", describe(heap)));
            // The section's page 5 is the view's second page.
            let placed = place(&rig.device, heap, 5 * K64 as u64, 2 * K64 as u64);
            p.lines.push(format!("  a buffer placed at the section's offset of a view's pages: {}", hr(&placed)));
            if let Ok(buffer) = &placed {
                let memory = hole.add(K64);
                fill(memory, 2 * K64, 3);
                p.section_reads = rig.fetch(buffer, 0, 2 * K64).is_ok_and(|got| same(memory, &got));
                let new: Vec<u8> = (0..K64).map(|i| (i as u8) ^ 0x33).collect();
                p.section_writes = rig.store(buffer, 0, &new).is_ok() && same(memory, &new);
                // The guard of `watch.rs`: the view read-only.
                let mut old = 0;
                let guarded = mem::VirtualProtect(memory.cast(), K64, mem::PAGE_READONLY, &mut old) != 0;
                let new: Vec<u8> = (0..K64).map(|i| (i as u8) ^ 0x44).collect();
                let through = rig.store(buffer, 0, &new).is_ok() && same(memory, &new);
                // The view goes; the GPU writes; another view shows it.
                unmapped = mem::UnmapViewOfFile2(process, view, mem::MEM_PRESERVE_PLACEHOLDER) != 0;
                let new: Vec<u8> = (0..K64).map(|i| (i as u8) ^ 0x55).collect();
                let stored = rig.store(buffer, 0, &new).is_ok();
                let other = mem::MapViewOfFile(handle, mem::FILE_MAP_WRITE, 0, (5 * K64) as u32, K64);
                p.section_outlives_views = unmapped && stored && !other.Value.is_null() && same(other.Value.cast(), &new);
                p.lines.push(format!(
                    "  the GPU reads the view's bytes {}; the CPU reads through the view what the GPU wrote {}; the view made read-only under the heap {guarded}, \
                     and the GPU writes it all the same {through}; the view unmapped under the heap {unmapped}, the GPU's write then shows in a view mapped afterwards {}",
                    p.section_reads, p.section_writes, p.section_outlives_views
                ));
                if !other.Value.is_null() {
                    mem::UnmapViewOfFile(other);
                }
            }
        }
        drop(opened);
        if !unmapped && !view.Value.is_null() {
            mem::UnmapViewOfFile2(process, view, mem::MEM_PRESERVE_PLACEHOLDER);
        }
        windows_sys::Win32::Foundation::CloseHandle(handle);
        // The placeholder was split in two: each half is released.
        mem::VirtualFree(hole.cast(), 0, mem::MEM_RELEASE);
        mem::VirtualFree(hole.add(8 * K64).cast(), 0, mem::MEM_RELEASE);
    }
}

/// What opening costs, on `mb` MB each of private memory never touched
/// and of a committed section never touched: the time, the working set,
/// the card's account of the PC's memory shared with it; and how fast the
/// card copies out of such a heap against a shared buffer of today's kind.
unsafe fn cost(p: &mut Probe, rig: &mut Rig, memory: &dyn Fn() -> Option<[u64; 4]>, mb: usize) {
    let bytes = mb << 20;
    let shared = || memory().map_or(0, |m| m[3] >> 20);
    let ms = |speed: Option<f64>| speed.map_or("?".to_owned(), |ms| format!("{ms:.1}"));
    // SAFETY (the whole function): the allocation and the section below.
    unsafe {
        let base = mem::VirtualAlloc(std::ptr::null(), bytes, mem::MEM_RESERVE | mem::MEM_COMMIT | MEM_WRITE_WATCH, mem::PAGE_READWRITE).cast::<u8>();
        if !base.is_null() {
            let (set, account, started) = (working_set_mb(), shared(), std::time::Instant::now());
            let opened = open(&rig.device, From::Part(base as usize, bytes));
            let took = started.elapsed().as_secs_f64() * 1000.0;
            let placed = opened.as_ref().ok().and_then(|heap| place(&rig.device, heap, 0, bytes as u64).ok());
            let speed = placed.as_ref().and_then(|buffer| rig.copy_ms(buffer, bytes as u64).ok());
            p.lines.push(format!(
                "cost, {mb} MB of private memory never touched: {}; opened in {took:.1} ms; working set {set} -> {} MB; shared with the card {account} -> {} MB; \
                 the card copies it out in {} ms",
                hr(&opened),
                working_set_mb(),
                shared(),
                ms(speed)
            ));
            drop((placed, opened));
            mem::VirtualFree(base.cast(), 0, mem::MEM_RELEASE);
        }
        let invalid = windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        let handle = mem::CreateFileMappingW(invalid, std::ptr::null(), mem::PAGE_READWRITE | mem::SEC_COMMIT, (bytes as u64 >> 32) as u32, bytes as u32, std::ptr::null());
        if !handle.is_null() {
            let (set, account, started) = (working_set_mb(), shared(), std::time::Instant::now());
            let opened = open(&rig.device, From::Section(handle as usize));
            let took = started.elapsed().as_secs_f64() * 1000.0;
            let (set_opened, account_opened) = (working_set_mb(), shared());
            let placed = opened.as_ref().ok().and_then(|heap| place(&rig.device, heap, 0, bytes as u64).ok());
            let speed = placed.as_ref().and_then(|buffer| rig.copy_ms(buffer, bytes as u64).ok());
            p.lines.push(format!(
                "cost, {mb} MB of a committed section never touched: {}; opened in {took:.1} ms; working set {set} -> {set_opened} -> after the card read all of it {} MB; \
                 shared with the card {account} -> {account_opened} -> {} MB; the card copies it out in {} ms",
                hr(&opened),
                working_set_mb(),
                shared(),
                ms(speed)
            ));
            drop((placed, opened));
            windows_sys::Win32::Foundation::CloseHandle(handle);
        }
        // Today's kind of host copy, for the comparison.
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let made = rig.device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &buffer_desc(bytes as u64, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut buffer,
        );
        if let (Ok(()), Some(buffer)) = (made, buffer) {
            let speed = rig.copy_ms(&buffer, bytes as u64).ok();
            p.lines.push(format!("cost, for comparison: the card copies {mb} MB out of a shared buffer of today's kind in {} ms", ms(speed)));
        }
    }
}

// The census: which of the title memory that has host copies today could
// be opened, and by which opening.

/// Counts and bytes by kind, in the order of [`KINDS`].
#[derive(Default, Clone, Copy)]
struct Tally([(u64, u64); 6]);

const KINDS: [&str; 6] = [
    "private, committed whole (a part can be opened)",
    "view memory, one run of a section (one placed buffer)",
    "view memory, scattered pages",
    "view memory with unmapped pages",
    "private but not committed whole, or guarded",
    "other",
];

fn kind_of(at: usize, len: usize, known: &mut Vec<(usize, usize)>) -> usize {
    match cover(at, len) {
        Cover::Run(..) => return 1,
        Cover::Scattered => return 2,
        Cover::Holes => return 3,
        Cover::None => {}
    }
    let end = at + len;
    if known.iter().any(|&(from, to)| from <= at && end <= to) {
        return 0;
    }
    // SAFETY: plain data filled in by the query.
    let mut info: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { mem::VirtualQuery(at as *const c_void, &mut info, size_of_val(&info)) };
    if n == 0 {
        return 5;
    }
    let reach = (info.BaseAddress as usize).saturating_add(info.RegionSize);
    if info.Type == mem::MEM_PRIVATE && info.State == mem::MEM_COMMIT && info.Protect == mem::PAGE_READWRITE {
        known.push((info.BaseAddress as usize, reach));
        return if reach >= end { 0 } else { 4 };
    }
    match info.Type {
        mem::MEM_PRIVATE => 4,
        mem::MEM_MAPPED => 3,
        _ => 5,
    }
}

/// The census lines for `spans` (start, bytes, whether a window outside
/// buffers).
fn census_of(spans: &[(u64, u64, bool)]) -> Vec<String> {
    let mut known = Vec::new();
    let (mut buffers, mut windows) = (Tally::default(), Tally::default());
    for &(start, len, window) in spans {
        let kind = kind_of(start as usize, len as usize, &mut known);
        let tally = if window { &mut windows } else { &mut buffers };
        tally.0[kind].0 += 1;
        tally.0[kind].1 += len;
    }
    let mut lines = Vec::new();
    for (name, tally) in [("title buffers", buffers), ("windows outside buffers", windows)] {
        let all = tally.0.iter().fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        lines.push(format!("census, {name}: {} of {} MB", all.0, all.1 >> 20));
        for (kind, &(n, bytes)) in KINDS.iter().zip(&tally.0) {
            if n > 0 {
                lines.push(format!("census,   {kind}: {n} of {} MB", bytes >> 20));
            }
        }
    }
    let v = views();
    let (count, bytes) = (v.views.len(), v.views.values().map(|view| view.0 as u64).sum::<u64>());
    let pages = v.views.values().filter(|view| view.0 == K64).count();
    let big = v.views.values().map(|view| view.0).max().unwrap_or(0);
    lines.push(format!(
        "census, the title's views of physical pages: {count} of {} MB; {pages} of them one 64 KiB page; the longest {} MB",
        bytes >> 20,
        big >> 20
    ));
    // Sections alike in one line (`VICTORY_SECTION_MB`: thousands of them);
    // one of a kind reads as before.
    let mut alike: BTreeMap<(u64, bool), usize> = BTreeMap::new();
    for &section in v.sections.values() {
        *alike.entry(section).or_default() += 1;
    }
    for ((bytes, committed), count) in alike {
        lines.push(format!(
            "census, {} of {} MB, {}",
            if count == 1 { "a section".to_string() } else { format!("{count} sections") },
            bytes >> 20,
            if committed { "committed: it can be opened as one heap" } else { "reserved: refused as a heap until it is made with SEC_COMMIT" }
        ));
    }
    lines
}

/// With [`probe_level`] 2: one part of the title's own private memory
/// (the start of the biggest such title buffer, 4 MiB at most) is opened
/// for a moment, a buffer placed, 64 KiB read by the GPU and compared
/// with what the CPU reads there (the title may be writing it meanwhile:
/// the count of equal bytes is given), and all of it released. While the
/// heap stands (milliseconds) a `VirtualFree` of the title's on those
/// pages would fail.
fn real_part(spans: &[(u64, u64, bool)]) -> Vec<String> {
    let Some(host) = crate::host::host() else {
        return Vec::new();
    };
    let mut known = Vec::new();
    let found = spans
        .iter()
        .filter(|s| !s.2 && s.1 >= 2 * K64 as u64)
        .filter(|s| kind_of(s.0 as usize, s.1 as usize, &mut known) == 0)
        .max_by_key(|s| s.1);
    let Some(&(start, len, _)) = found else {
        return vec!["the title's memory: no title buffer in private, committed memory to try".to_owned()];
    };
    let at = (start as usize).next_multiple_of(K64);
    let bytes = ((start + len) as usize).saturating_sub(at).min(4 << 20) & !(K64 - 1);
    if bytes == 0 || !private_whole(at, bytes) {
        return vec!["the title's memory: the buffer found holds no whole 64 KiB page that is still committed".to_owned()];
    }
    let mut lines = Vec::new();
    let (set, started) = (working_set_mb(), std::time::Instant::now());
    let opened = open(&host.device, From::Part(at, bytes));
    lines.push(format!(
        "the title's memory, {} KiB at {at:#x} (of the title buffer {start:#x}+{len:#x}): {}; in {:.1} ms; working set {set} -> {} MB",
        bytes >> 10,
        hr(&opened),
        started.elapsed().as_secs_f64() * 1000.0,
        working_set_mb()
    ));
    if let Ok(heap) = &opened {
        let placed = place(&host.device, heap, 0, bytes as u64);
        lines.push(format!("  a buffer placed over it: {}", hr(&placed)));
        if let (Ok(buffer), Ok(mut rig)) = (&placed, Rig::new(&host.device)) {
            let mut before = vec![0u8; K64];
            crate::host::copy_mapped(before.as_mut_ptr(), at as *const u8, K64, false);
            let got = rig.fetch(buffer, 0, K64);
            let mut after = vec![0u8; K64];
            crate::host::copy_mapped(after.as_mut_ptr(), at as *const u8, K64, false);
            match got {
                Ok(got) => {
                    let equal = (0..K64).filter(|&i| got[i] == before[i] || got[i] == after[i]).count();
                    let zeros = got.iter().filter(|&&b| b == 0).count();
                    lines.push(format!(
                        "  the GPU read 64 KiB of the title's own bytes: {equal} of {K64} equal to what the CPU read just before or just after ({zeros} of them zero)"
                    ));
                }
                Err(e) => lines.push(format!("  the GPU's read failed: {e}")),
            }
        }
    }
    lines
}

/// Called once a second by the thread that submits, before a submission
/// (`host::sweep`): with [`probe_level`], the probe at the first call, the
/// census (on a thread of its own: it asks Windows about every copy) 30
/// and 150 seconds later.
pub(crate) fn tick() {
    if level() > 0 {
        say();
    }
    if probe_level() == 0 {
        return;
    }
    static STARTED: AtomicU64 = AtomicU64::new(0);
    static DONE: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms().max(1);
    let started = match STARTED.compare_exchange(0, now, Ordering::Relaxed, Ordering::Relaxed) {
        Ok(_) => {
            let Some(host) = crate::host::host() else {
                return;
            };
            let mb = std::env::var("VICTORY_INPLACE_PROBE_MB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(64usize);
            let took = std::time::Instant::now();
            let probe = probe(&host.device, &|| host.video_memory(), mb.min(1024));
            for line in &probe.lines {
                tracing::info!("in place probe: {line}");
            }
            tracing::info!("in place probe: took {:.0} ms", took.elapsed().as_secs_f64() * 1000.0);
            now
        }
        Err(started) => started,
    };
    let due = match DONE.load(Ordering::Relaxed) {
        0 => now >= started + 30_000,
        1 => now >= started + 150_000,
        _ => false,
    };
    if due {
        let which = DONE.fetch_add(1, Ordering::Relaxed);
        std::thread::spawn(move || {
            let spans = crate::shadow::spans();
            for line in census_of(&spans) {
                tracing::info!("in place {line}");
            }
            if which == 0 && probe_level() >= 2 {
                for line in real_part(&spans) {
                    tracing::info!("in place probe: {line}");
                }
            }
        });
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// `VICTORY_INPLACE_ONLY`: classes and ranges, either way of writing a
    /// range; a range holds all of what is asked or takes none of it.
    #[test]
    fn only_takes_named_classes_and_what_named_ranges_hold() {
        use crate::shadow::mem_class::{COHERENT, WRITE_COMBINED};
        assert_eq!(Only::parse(""), None);
        assert_eq!(Only::parse(" , nonsense"), None);
        let only = Only::parse("wc, 0xd4a000000+2,0xe00000000-0xe00100000").unwrap();
        assert!(only.takes(0x1000, 0x100, WRITE_COMBINED));
        assert!(!only.takes(0x1000, 0x100, COHERENT));
        assert!(only.takes(0xd4a00_0000, 1 << 20, COHERENT));
        assert!(only.takes(0xd4a10_0000, 1 << 20, COHERENT));
        assert!(!only.takes(0xd4a10_0000, 2 << 20, COHERENT), "past the named range's end");
        assert!(only.takes(0xe0000_0000, 1 << 20, COHERENT));
        assert!(!only.takes(0xe0000_0000 - 1, 2, COHERENT));
        let only = Only::parse("0x1000-0x800").map(|o| o.ranges.len());
        assert_eq!(only, None, "an empty range is left out");
    }

    /// `VICTORY_INPLACE_BIG` takes a big buffer by a named range it
    /// overlaps, never by its class: the census's suggested value names the
    /// first MiB, which the 90 MiB buffer straddles.
    #[test]
    fn big_buffers_are_taken_by_named_ranges_alone() {
        let only = Only::parse("wc,0xd60700000+1").unwrap();
        assert!(only.touches_range(0xd_6076_0000, 0x5a0_0000));
        assert!(!only.touches_range(0xd_6080_0000, 0x5a0_0000), "starts past the range");
        assert!(!only.touches_range(0x10_0000_0000, 1 << 20), "a class does not take it");
        assert!(!Only::parse("wc").unwrap().touches_range(0xd_6076_0000, 0x5a0_0000));
    }

    /// What flights write splits into what lies in memory in place under
    /// the relay and the rest, each byte in one of the two.
    #[test]
    fn written_memory_splits_into_in_place_and_the_rest() {
        let b = [(100usize, 200usize), (300, 400)];
        assert_eq!(split_ranges(&[(0, 50)], &b), (vec![], vec![(0, 50)]));
        assert_eq!(split_ranges(&[(150, 160)], &b), (vec![(150, 160)], vec![]));
        assert_eq!(split_ranges(&[(50, 350)], &b), (vec![(100, 200), (300, 350)], vec![(50, 100), (200, 300)]));
        assert_eq!(split_ranges(&[(0, 1000), (1200, 1300)], &b), (vec![(100, 200), (300, 400)], vec![(0, 100), (200, 300), (400, 1000), (1200, 1300)]));
        assert_eq!(split_ranges(&[(200, 300)], &b), (vec![], vec![(200, 300)]), "touching ends are not inside");
        assert_eq!(split_ranges(&[(10, 20)], &[]), (vec![], vec![(10, 20)]));
        let mut r = vec![(5usize, 9usize), (1, 3), (3, 4), (8, 12), (20, 20)];
        join(&mut r);
        assert_eq!(r, vec![(1, 4), (5, 12)]);
    }

    /// Memory placed under the relay's rule: its buffer is answered once as
    /// noting its writes (a buffer placed otherwise never), its range is
    /// what stores and reads look at while it stands, and it is let go by
    /// its range.
    #[test]
    fn memory_in_place_under_the_relay_is_noted_once_and_let_go() {
        // Addresses and pointers no other test uses.
        let (start, len, raw) = (0x7f3a_0000_0000u64, 0x5a0_0000u64, 0x7f3a_dead_0000usize);
        assert!(!take_noted(raw));
        relay_note(raw, start, len, true);
        assert!(take_noted(raw), "its shadow notes its writes");
        assert!(!take_noted(raw), "once");
        assert!(relay_touches(start as usize + 0x100, 4));
        assert!(relay_touches(start as usize - 4, 8));
        assert!(!relay_touches((start + len) as usize, 64), "past its end");
        assert!(!relay_touches(start as usize, 0));
        assert!(relay_ranges().contains(&(start as usize, (start + len) as usize)));
        relay_gone(start, len - 1);
        assert!(relay_touches(start as usize, 4), "another range is not it");
        relay_gone(start, len);
        assert!(!relay_touches(start as usize, 4));
        assert!(!relay_ranges().iter().any(|&(a, _)| a == start as usize));
    }

    /// Views as the runtime tells them: a range inside one view, or over
    /// views that continue each other in one section, is one run; over
    /// views from elsewhere it is scattered; over a gap it has holes.
    #[test]
    fn the_views_say_how_much_of_a_range_is_there() {
        const K64: usize = 64 << 10;
        // Addresses nothing has: only the record is asked.
        let at = 0x7ff1_0000_0000_usize;
        for (block, blocks) in [(0, 1), (1, 1), (4, 2)] {
            super::title_memory_view(at + block * K64, blocks * K64, 7, 0);
        }
        let shown = |from: usize, len: usize| super::shown_bytes(at + from, len);
        assert_eq!(shown(0, 8 * K64), Some(4 * K64 as u64));
        assert_eq!(shown(100, K64), Some(K64 as u64));
        assert_eq!(shown(K64 + 100, 2 * K64), Some(K64 as u64 - 100));
        assert_eq!(shown(5 * K64 + 1, 10), Some(10));
        assert_eq!(shown(2 * K64, 2 * K64), None);
        assert_eq!(shown(6 * K64, 2 * K64), None);
        // The same as runs: views that touch are one, cut to the range.
        let runs = |from: usize, len: usize| super::shown_runs(at + from, len);
        assert_eq!(runs(0, 8 * K64), vec![(at, 2 * K64), (at + 4 * K64, 2 * K64)]);
        assert_eq!(runs(100, K64), vec![(at + 100, K64)]);
        assert_eq!(runs(5 * K64 + 1, 10), vec![(at + 5 * K64 + 1, 10)]);
        assert_eq!(runs(2 * K64, 2 * K64), vec![]);
        super::views_gone(at + K64, K64);
        assert_eq!(shown(0, 2 * K64), Some(K64 as u64));
        assert_eq!(runs(0, 2 * K64), vec![(at, K64)]);
        super::views_gone(at, 8 * K64);
        assert_eq!(shown(0, 8 * K64), None);
    }

    #[test]
    fn views_say_what_one_placed_buffer_could_show() {
        let mut views = BTreeMap::new();
        let at = 0x7_0000_0000usize;
        views.insert(at, (4 * K64, 9, 16 * K64 as u64));
        // Continues the first in the section.
        views.insert(at + 4 * K64, (2 * K64, 9, 20 * K64 as u64));
        // Follows in address, from elsewhere in the section.
        views.insert(at + 6 * K64, (K64, 9, 3 * K64 as u64));
        // After a gap of one page.
        views.insert(at + 8 * K64, (K64, 9, 4 * K64 as u64));
        assert_eq!(cover_in(&views, at + K64, 2 * K64), Cover::Run(9, 17 * K64 as u64));
        assert_eq!(cover_in(&views, at + K64, 5 * K64), Cover::Run(9, 17 * K64 as u64));
        assert_eq!(cover_in(&views, at, 7 * K64), Cover::Scattered);
        assert_eq!(cover_in(&views, at + 6 * K64, 3 * K64), Cover::Holes);
        assert_eq!(cover_in(&views, at + 7 * K64, K64), Cover::None);
        assert_eq!(cover_in(&views, at - K64, 2 * K64), Cover::None);
    }

    /// The stretch around a run: views on both sides that follow in memory
    /// and in the section, up to a view from elsewhere or a gap.
    #[test]
    fn a_stretch_is_the_views_around_a_run_that_follow_in_the_section() {
        let mut views = BTreeMap::new();
        let at = 0x7_2000_0000usize;
        // From elsewhere in the section, just below.
        views.insert(at - K64, (K64, 9, 40 * K64 as u64));
        for (k, n) in [(0usize, 2usize), (2, 3), (5, 1)] {
            views.insert(at + k * K64, (n * K64, 9, ((10 + k) * K64) as u64));
        }
        // Next in memory, of another section; then a gap.
        views.insert(at + 6 * K64, (K64, 8, 16 * K64 as u64));
        views.insert(at + 8 * K64, (K64, 9, 18 * K64 as u64));
        let whole = Some((at, 6 * K64, 9, 10 * K64 as u64));
        assert_eq!(stretch_in(&views, at + 3 * K64 + 5, 10), whole);
        assert_eq!(stretch_in(&views, at, 6 * K64), whole);
        assert_eq!(stretch_in(&views, at + 5 * K64, 2 * K64), None, "into the other section");
        assert_eq!(stretch_in(&views, at + 6 * K64, K64), Some((at + 6 * K64, K64, 8, 16 * K64 as u64)));
        assert_eq!(stretch_in(&views, at + 7 * K64, K64), None, "the gap");
    }

    /// A page of a section shown at two addresses is shown elsewhere from
    /// both, and the quick question says what the list does.
    #[test]
    fn a_page_shown_twice_is_shown_elsewhere() {
        let (a, b) = (0x7_6000_0000usize, 0x7_6100_0000usize);
        title_memory_view(a, 2 * K64, 78, 0);
        assert!(!any_shown_elsewhere(a, a + 2 * K64));
        title_memory_view(b, K64, 78, K64 as u64);
        for (from, to) in [(a, a + 2 * K64), (a + K64, a + K64 + 10), (a, a + K64), (b, b + K64)] {
            assert_eq!(any_shown_elsewhere(from, to), !shown_elsewhere(from, to).is_empty(), "{from:#x}..{to:#x}");
        }
        assert!(any_shown_elsewhere(a, a + 2 * K64));
        assert!(any_shown_elsewhere(b, b + K64));
        assert!(!any_shown_elsewhere(a, a + K64), "the first page is shown at one address");
        views_gone(a, 2 * K64);
        views_gone(b, K64);
        assert!(!any_shown_elsewhere(b, b + K64));
    }

    /// What the runtime forgets when memory is mapped anew.
    #[test]
    fn remapped_memory_forgets_its_views() {
        let at = 0x7_4000_0000usize;
        title_memory_view(at, 4 * K64, 77, 0);
        title_memory_view(at + 4 * K64, K64, 77, 4 * K64 as u64);
        assert_eq!(cover(at, 5 * K64), Cover::Run(77, 0));
        // One page inside the first view goes: the whole view is forgotten
        // (the runtime maps and tells again what stays of it).
        views_gone(at + K64, K64);
        assert_eq!(cover(at, K64), Cover::None);
        assert_eq!(cover(at + 4 * K64, K64), Cover::Run(77, 4 * K64 as u64));
        views_gone(at + 4 * K64, K64);
        assert_eq!(cover(at + 4 * K64, K64), Cover::None);
    }

    /// Only private memory committed whole, read-write, is taken for a part.
    #[test]
    fn only_private_memory_committed_whole_is_a_part() {
        // SAFETY: an allocation of the test's own.
        unsafe {
            let base = mem::VirtualAlloc(std::ptr::null(), 8 * K64, mem::MEM_RESERVE, mem::PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            assert!(!private_whole(base as usize, K64), "reserved only");
            mem::VirtualAlloc(base.cast(), 4 * K64, mem::MEM_COMMIT, mem::PAGE_READWRITE);
            assert!(private_whole(base as usize, 4 * K64));
            assert!(private_whole(base as usize + K64, 2 * K64));
            assert!(!private_whole(base as usize, 5 * K64), "reaches into the reserved half");
            let mut old = 0;
            mem::VirtualProtect(base.cast(), K64, mem::PAGE_READONLY, &mut old);
            assert!(!private_whole(base as usize, 2 * K64), "a guarded page");
            mem::VirtualFree(base.cast(), 0, mem::MEM_RELEASE);
        }
    }

    pub(crate) fn warp() -> Option<ID3D12Device> {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Dxgi::*;
        // SAFETY: plain DXGI queries and device creation on the software
        // adapter; a card is never opened.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
            let adapter: IDXGIAdapter = factory.EnumWarpAdapter().ok()?;
            let desc = adapter.cast::<IDXGIAdapter1>().ok()?.GetDesc1().ok()?;
            if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
                return None;
            }
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
            device
        }
    }

    /// The probe, whole, on the software adapter: the same calls the card
    /// gets. The runtime's and the kernel's rules hold there; the card's
    /// driver is what a run with `VICTORY_INPLACE_PROBE=1` adds.
    #[test]
    fn warp_probe_opens_title_like_memory_and_the_gpu_sees_its_bytes() {
        let _turn = crate::indirect::tests::warp_turn();
        let Some(device) = warp() else { return };
        if device.cast::<ID3D12Device13>().is_err() {
            eprintln!("no ID3D12Device13 here: parts of an allocation cannot be opened");
            return;
        }
        let probe = probe(&device, &|| None, 4);
        for line in &probe.lines {
            eprintln!("in place probe: {line}");
        }
        assert!(probe.part_reads, "the GPU reads private memory in place");
        assert!(probe.part_writes, "GPU writes land in private memory");
        assert!(probe.section_reads && probe.section_writes, "a committed section in place");
        assert!(probe.section_outlives_views, "the section's heap does not depend on views");
        assert!(probe.reserved_section_refused, "a reserved section is refused");
    }

    /// Stage 1's own call on the software adapter: a title buffer that
    /// begins and ends off the 64 KiB lines is placed over its pages, the
    /// GPU reads the buffer's bytes at the offset the views use, and its
    /// write lands at the title's address. Memory that is not committed
    /// whole is turned down without asking the host.
    #[test]
    fn warp_a_title_buffer_in_place_shows_its_bytes_at_its_offset() {
        let _turn = crate::indirect::tests::warp_turn();
        let Some(device) = warp() else { return };
        if device.cast::<ID3D12Device13>().is_err() {
            return;
        }
        // SAFETY: an allocation of the test's own.
        unsafe {
            let base = mem::VirtualAlloc(std::ptr::null(), 8 * K64, mem::MEM_RESERVE | mem::MEM_COMMIT | MEM_WRITE_WATCH, mem::PAGE_READWRITE).cast::<u8>();
            let (start, len) = (base as u64 + K64 as u64 + 0x1230, 2 * K64 as u64 + 5);
            let placed = place_part(&device, start, len).unwrap_or_else(|e| panic!("not placed: {e:?}"));
            assert_eq!(placed.bias, 0x1230);
            assert_eq!(placed.gpu, placed.buffer.GetGPUVirtualAddress() + 0x1230);
            assert_eq!(placed.buffer.GetDesc().Width, 3 * K64 as u64, "the pages that hold the buffer");
            let mut rig = Rig::new(&device).unwrap();
            fill(start as *mut u8, len as usize, 7);
            let got = rig.fetch(&placed.buffer, placed.bias, len as usize).unwrap();
            assert!(same(start as *const u8, &got), "the GPU reads the title buffer's bytes");
            rig.store(&placed.buffer, placed.bias + 16, &[0xa5; 64]).unwrap();
            assert!(same((start + 16) as *const u8, &[0xa5; 64]), "the GPU's write is at the title's address");
            drop(placed);
            // Half of it decommitted: turned down, the host not asked.
            // The heap lets go of the pages a moment after its last
            // reference, if the adapter is busy with other tests' work.
            let gone = (0..500).any(|_| {
                let done = mem::VirtualFree(base.add(2 * K64).cast(), K64, mem::MEM_DECOMMIT) != 0;
                if !done {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                done
            });
            assert!(gone, "the heap keeps the pages");
            assert!(matches!(place_part(&device, start, len), Err(None)));
            mem::VirtualFree(base.cast(), 0, mem::MEM_RELEASE);
        }
    }

    /// The census names each kind of memory.
    #[test]
    fn census_tells_private_memory_from_views() {
        // SAFETY: an allocation of the test's own.
        unsafe {
            let base = mem::VirtualAlloc(std::ptr::null(), 8 * K64, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) as u64;
            let view = 0x7_8000_0000u64;
            title_memory_view(view as usize, 2 * K64, 5, 0);
            title_memory_view(view as usize + 2 * K64, K64, 5, 9 * K64 as u64);
            let lines = census_of(&[(base, 2 * K64 as u64, false), (base + 4 * K64 as u64, K64 as u64, true), (view, K64 as u64, true), (view, 3 * K64 as u64, false)]);
            let text = lines.join("\n");
            assert!(text.contains("census, title buffers: 2 of"), "{text}");
            assert!(text.contains("census,   private, committed whole (a part can be opened): 1 of"), "{text}");
            assert!(text.contains("census,   view memory, scattered pages: 1 of"), "{text}");
            assert!(text.contains("census,   view memory, one run of a section (one placed buffer): 1 of"), "{text}");
            views_gone(view as usize, 3 * K64);
            mem::VirtualFree(base as *mut c_void, 0, mem::MEM_RELEASE);
        }
    }
}
