//! The title's write-combined memory, and shader writes left on the card
//! there (`VICTORY_WC_NO_BACK`).
//!
//! The registry of write-combined regions and the switch are brought over
//! from the trustno1 fork (commits 50c15a14 and 2f81d0c8, same licence); the
//! counts by size of the declared range and the lists of `VICTORY_WC_STAT`
//! are this tree's.

use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// Title memory the title asked for write-combined (the console's 0x400
/// protection bit), as `[start, end)` and the start of the allocation
/// ([`title_memory_write_combined`]).
static WRITE_COMBINED: RwLock<Vec<(u64, u64, u64)>> = RwLock::new(Vec::new());

/// The title asked for `[at, at + len)` write-combined: its CPU writes the
/// memory and is not meant to read it (reads of such memory are uncached on
/// the console).
///
/// The region is kept with the start of the host allocation it lies in: a
/// part of a placeholder the title split (`MEM_REPLACE_PLACEHOLDER`) stays
/// in the one host reservation, and goes when that is released at its start
/// (`len` 0 in [`freed`]). From ProjectLeonida/mandy f85d1790a7.
pub fn title_memory_write_combined(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let base = allocation_base(at);
    let mut all = WRITE_COMBINED.write().unwrap_or_else(|e| e.into_inner());
    all.push((at as u64, (at + len) as u64, base as u64));
}

/// The start of the host allocation `at` lies in; `at` itself if none.
fn allocation_base(at: usize) -> usize {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    match info.AllocationBase as usize {
        base if n != 0 && base != 0 && base <= at => base,
        _ => at,
    }
}

/// Whether all of `[at, at + len)` lies in one region the title asked
/// write-combined (for tests of the title's side).
#[doc(hidden)]
pub fn title_memory_is_write_combined(at: usize, len: usize) -> bool {
    is_write_combined(at as u64, len as u64)
}

/// The title frees or decommits `[at, at + len)` (`len` 0: the allocation at
/// `at`): it is write-combined no more. A region is cut, not forgotten whole
/// (the title's are 1.3 and 1.8 GB).
pub(crate) fn freed(at: usize, len: usize) {
    let (at, end) = (at as u64, at.saturating_add(len) as u64);
    let mut all = WRITE_COMBINED.write().unwrap_or_else(|e| e.into_inner());
    if all.is_empty() {
        return;
    }
    let mut rest = Vec::with_capacity(all.len() + 1);
    for &(from, to, base) in all.iter() {
        if len == 0 {
            if base != at {
                rest.push((from, to, base));
            }
        } else if to <= at || from >= end {
            rest.push((from, to, base));
        } else {
            if from < at {
                rest.push((from, at, base));
            }
            if end < to {
                rest.push((end, to, base));
            }
        }
    }
    *all = rest;
}

/// Whether all of `[start, start + len)` lies in one write-combined region.
pub(crate) fn is_write_combined(start: u64, len: u64) -> bool {
    let all = WRITE_COMBINED.read().unwrap_or_else(|e| e.into_inner());
    all.iter().any(|&(from, to, _)| from <= start && start + len <= to)
}

/// Whether the write-combined part of a copy that mixes write-combined and
/// other title memory is left on the card too (`VICTORY_WC_SUBRANGE_NO_BACK=1`;
/// off by default): of shader writes declared in such a copy, each stretch
/// of [`min_range`] bytes or more that lies in write-combined memory is not
/// compared, fetched or merged into title memory, as [`no_back`] does for a
/// declared range all of whose memory is write-combined (that rule, and its
/// risks, below). The rest of the range is copied back as before. Copies
/// all of whose memory is write-combined are left to [`no_back`]; with
/// `VICTORY_UNIFIED_BACK` the classes decide, as before.
///
/// From ProjectLeonida/mandy a803c35c3 and f85d1790a (`LEONIDA_WC_SUBRANGE_NO_BACK`,
/// by hardly-relevant, on by default there since a803c35c3 by NotRexed;
/// also Tamiami 51fbf718b). Their copy the compares behind submissions go
/// over most, 147 MB of the 32-bit graphics heap four times a frame, spans
/// its 47 MB write-combined part (0x2404) and its 100 MB cached one; the
/// whole-range rule never took it. Standing, by turns of 4 s (their run
/// d317, RTX 4060 Ti): the card -0.99 ms a frame, the submitting thread
/// -0.99 ms, the frame's median -0.68 ms; nothing torn in a recorded tour.
/// Here the stretch must be [`min_range`] bytes or more (this tree's floor
/// is on the declared range, not the copy: small write-combined results the
/// title reads back, such as the exposure, stay copied back).
pub(crate) fn subrange_no_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_WC_SUBRANGE_NO_BACK"))
}

/// The stretches of `[start, end)` that lie in write-combined memory, merged
/// and cut to it, each `min` bytes or more, in order ([`subrange_no_back`]).
pub(crate) fn parts_in(start: u64, end: u64, min: u64) -> Vec<(u64, u64)> {
    if start >= end {
        return Vec::new();
    }
    let all = WRITE_COMBINED.read().unwrap_or_else(|e| e.into_inner());
    let mut clipped: Vec<(u64, u64)> = all
        .iter()
        .filter(|&&(from, to, _)| from < end && to > start)
        .map(|&(from, to, _)| (from.max(start), to.min(end)))
        .collect();
    drop(all);
    clipped.sort_unstable();
    let mut parts: Vec<(u64, u64)> = Vec::with_capacity(clipped.len());
    for (a, b) in clipped {
        match parts.last_mut() {
            Some(prev) if a <= prev.1 => prev.1 = prev.1.max(b),
            _ => parts.push((a, b)),
        }
    }
    parts.retain(|&(a, b)| b - a >= min.max(1));
    parts
}

/// `[start, end)` without `parts` (in order, inside it), in order.
pub(crate) fn without(start: u64, end: u64, parts: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut out = Vec::with_capacity(parts.len() + 1);
    let mut at = start;
    for &(a, b) in parts {
        if a > at {
            out.push((at, a.min(end)));
        }
        at = at.max(b);
        if at >= end {
            break;
        }
    }
    if at < end {
        out.push((at, end));
    }
    out
}

/// Since the last frame line ([`subrange_no_back`]): declared ranges cut,
/// bytes left on the card, bytes of them still copied back.
static SUBRANGE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// A declared range of `declared` bytes was cut: `left` bytes stay on the
/// card.
pub(crate) fn subrange_left(declared: u64, left: u64) {
    SUBRANGE[0].fetch_add(1, Ordering::Relaxed);
    SUBRANGE[1].fetch_add(left, Ordering::Relaxed);
    SUBRANGE[2].fetch_add(declared - left, Ordering::Relaxed);
}

fn subrange_line(frames: f64) {
    if !subrange_no_back() {
        return;
    }
    let [n, left, kept] = [0, 1, 2].map(|i| SUBRANGE[i].swap(0, Ordering::Relaxed) as f64 / frames);
    tracing::info!(
        "write-combined parts of mixed copies left on the card per frame (VICTORY_WC_SUBRANGE_NO_BACK, stretches of {} KB and more):          {n:.1} declared ranges cut, {:.2} MB left on the card, {:.2} MB of them still copied back",
        min_range() >> 10,
        left / 1e6,
        kept / 1e6
    );
}

/// Whether what shaders write into copies in the card's memory of
/// write-combined title memory stays on the card: not hashed, compared,
/// fetched or merged into title memory (`VICTORY_WC_NO_BACK=1`; off by
/// default, see the risks).
///
/// The write-back of shader writes keeps title memory the newest for the
/// title's CPU. Write-combined memory is what the CPU writes and the card
/// reads; the title asks for 1.3 and 1.8 GB of it (protection 0x2404).
///
/// What it risks:
/// - The title's CPU reading what shaders wrote there reads older bytes
///   (the trustno1 fork's cutscenes went near black with every copy left:
///   small results the title reads back; hence [`min_range`]). Nothing here
///   counts such reads: no counter can tell them.
/// - The title's CPU does write in the pages of such ranges (run wb2: 3.8 MB
///   a frame taken over them in 30 takings). Sent whole, a page takes back
///   what shaders wrote in the same 4 KiB (`VICTORY_WC_NO_BACK=2`, as in the
///   fork). With 1 the copy sends only the dwords the title changed
///   ([`dwords`], `Shadow::keep_stores`): what it cannot know is the title
///   writing a value over the same value where a shader wrote in between.
/// - Another host copy of the same bytes (a texture placed there, a buffer
///   copy done on the CPU) does not see what shaders wrote.
pub(crate) fn no_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WC_NO_BACK").is_some_and(|v| v == "1" || v == "2"))
}

/// Whether a copy with a range left on the card sends up only the dwords
/// the title changed (`VICTORY_WC_NO_BACK=1`; 2: its written pages whole).
pub(crate) fn dwords() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WC_NO_BACK").is_none_or(|v| v != "2"))
}

/// The smallest declared range [`no_back`] leaves on the card, in bytes
/// (`VICTORY_WC_NO_BACK_MIN_KB`, 1024 unset). The declared range, not the
/// copy as in the trustno1 fork: with `VICTORY_WINDOW_KB=1024` every copy
/// here is a window of 1 MiB.
///
/// `VICTORY_WC_NO_BACK_MIN_BYTES` takes precedence (From
/// trustno1-coder/VIctory-NVIDIA 44c473be93): what the title reads back
/// from write-combined memory (the exposure) lies in ranges of 64 to 256
/// bytes; a floor of 64 overexposed their opening, 256 or 1024 kept it
/// right.
pub(crate) fn min_range() -> u64 {
    static MIN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        if let Some(bytes) = std::env::var("VICTORY_WC_NO_BACK_MIN_BYTES").ok().and_then(|v| v.trim().parse::<u64>().ok()) {
            return bytes;
        }
        std::env::var("VICTORY_WC_NO_BACK_MIN_KB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(1024) * 1024
    })
}

/// Whether the lists of `VICTORY_WC_STAT=1` are kept (the declared ranges
/// and the blocks landed in, the largest said with the frame line).
fn stat() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WC_STAT").is_some_and(|v| v == "1"))
}

/// Size classes of declared ranges: under 4 KiB, 64 KiB, 1 MiB, and above.
const CLASSES: usize = 4;

fn class(len: u64) -> usize {
    match len {
        0..0x1000 => 0,
        0x1000..0x1_0000 => 1,
        0x1_0000..0x10_0000 => 2,
        _ => 3,
    }
}

/// Since the last frame line, by write-combined or not and size class:
/// ranges declared written by shaders, and their bytes.
static DECLARED: [[[AtomicU64; 2]; CLASSES]; 2] = [const { [const { [const { AtomicU64::new(0) }; 2] }; CLASSES] }; 2];
/// Likewise: bytes put into title memory (write-combined or not), pieces.
static LANDED: [[AtomicU64; 2]; 2] = [const { [const { AtomicU64::new(0) }; 2] }; 2];
/// Likewise: ranges left on the card and their bytes ([`no_back`]).
static LEFT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The ranges left on the card so far ([`no_back`]), each once.
static LEFT_RANGES: RwLock<Vec<(u64, u64)>> = RwLock::new(Vec::new());
/// Since the last frame line: bytes of title memory taken into copies (to go
/// up) over ranges left on the card, and the takings. What the title's CPU
/// writes there goes over what shaders wrote in the same 4 KiB.
static SENT_OVER: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A refresh takes title memory `[from, to)` into a copy: counted if it
/// lies over a range left on the card.
pub(crate) fn sent_over(from: usize, to: usize) {
    if !no_back() {
        return;
    }
    let (from, to) = (from as u64, to as u64);
    let left = LEFT_RANGES.read().unwrap_or_else(|e| e.into_inner());
    let over: u64 = left.iter().map(|&(a, e)| to.min(e).saturating_sub(from.max(a))).max().unwrap_or(0);
    if over > 0 {
        SENT_OVER[0].fetch_add(over, Ordering::Relaxed);
        SENT_OVER[1].fetch_add(1, Ordering::Relaxed);
    }
}

type Ranges = std::collections::HashMap<(u64, u64), (u64, bool, bool)>;
/// `VICTORY_WC_STAT`: declared ranges (address, bytes): times, whether
/// write-combined, whether the copy is a window.
static RANGES: std::sync::Mutex<Option<Ranges>> = std::sync::Mutex::new(None);
/// `VICTORY_WC_STAT`: bytes put into title memory by 64 KiB block.
static BLOCKS: std::sync::Mutex<Option<std::collections::HashMap<u64, u64>>> = std::sync::Mutex::new(None);

/// Shaders are declared to write `[address, address + len)` of a copy in the
/// card's memory (`window`: a window of title memory, not a title buffer):
/// whether it is left on the card ([`no_back`]).
pub(crate) fn leave(address: u64, len: u64, window: bool) -> bool {
    let wc = is_write_combined(address, len);
    let d = &DECLARED[usize::from(wc)][class(len)];
    d[0].fetch_add(1, Ordering::Relaxed);
    d[1].fetch_add(len, Ordering::Relaxed);
    if stat() {
        let mut ranges = RANGES.lock().unwrap_or_else(|e| e.into_inner());
        let e = ranges.get_or_insert_with(Default::default).entry((address, len)).or_insert((0, wc, window));
        e.0 += 1;
    }
    let leave = wc && no_back() && len >= min_range();
    if leave {
        LEFT[0].fetch_add(1, Ordering::Relaxed);
        LEFT[1].fetch_add(len, Ordering::Relaxed);
        let range = (address, address + len);
        if !LEFT_RANGES.read().unwrap_or_else(|e| e.into_inner()).contains(&range) {
            let mut left = LEFT_RANGES.write().unwrap_or_else(|e| e.into_inner());
            if !left.contains(&range) && left.len() < 4096 {
                left.push(range);
            }
        }
    }
    leave
}

/// `bytes` of what shaders wrote were put into title memory in the piece at
/// `title`.
pub(crate) fn landed(title: usize, bytes: u64) {
    if bytes == 0 {
        return;
    }
    let l = &LANDED[usize::from(is_write_combined(title as u64, 1))];
    l[0].fetch_add(bytes, Ordering::Relaxed);
    l[1].fetch_add(1, Ordering::Relaxed);
    if stat() {
        let mut blocks = BLOCKS.lock().unwrap_or_else(|e| e.into_inner());
        *blocks.get_or_insert_with(Default::default).entry(title as u64 >> 16).or_default() += bytes;
    }
}

// ---------------------------------------------------------------------------
// Landings and card compares left out over write-combined title memory
// (`VICTORY_SKIP_WC_LAND`, `VICTORY_SKIP_WC_COMPARE`). From
// bymsec/victory-rx580 f06c9e4 / f2341cb (GPL-3), on this tree's registry
// above (the fork kept one of its own, with the uncached bit 0x200 too).
//
// Where `VICTORY_WC_NO_BACK` decides when a range is declared (and keeps
// ranges under 1 MiB coming back), these decide at the landing: a piece of
// a declared range found changed is not put into title memory when it lies
// wholly in write-combined memory, and with the compare switch the card does
// not hash or compare such ranges at all.
//
// Does the title read write-combined memory the card wrote? On the console
// such memory is the CPU's to write and the GPU's to read: a CPU read of it
// is uncached (slow), not forbidden, so a title may still read small results
// there. It does: the trustno1 fork's cutscenes went near black with every
// write-combined range left on the card (the exposure, read back from ranges
// of 64 to 256 bytes, see `min_range`). Hence [`skip_floor`]: declared
// ranges shorter than it land as before (4 KiB unset; 0 is the fork's
// behaviour, where every such range is left out). What stays at risk:
// - a read by the title's CPU of a larger range the card wrote there gets
//   the bytes from before;
// - a refresh of a page the title's CPU wrote in sends the title's older
//   bytes up over what the card wrote (copies in the card's memory send only
//   the dwords the title changed once a range was left out,
//   `Shadow::keep_stores`; a copy in the PC's memory, with
//   `VICTORY_SKIP_WC_LAND=2`, has no such guard);
// - another host copy of the same bytes (a texture placed there, a buffer
//   copy done on the CPU from title memory) sees the older bytes.
//
// (The fork's landing check for copies in the PC's memory added the copy's
// start to declared ranges that are already title addresses, so it never
// left anything out there: what it measured is the card's side. Here that
// side is `VICTORY_SKIP_WC_LAND=1`, the PC's copies `=2`, with the
// addresses as they are.)
// ---------------------------------------------------------------------------

/// `VICTORY_SKIP_WC_LAND`: 0 (unset) lands everything; 1 leaves out pieces of
/// copies in the card's memory wholly in write-combined memory; 2 also the
/// spans of copies in the PC's memory looked through for the landing.
pub(crate) fn skip_land() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| parse_skip_land(std::env::var("VICTORY_SKIP_WC_LAND").ok().as_deref()))
}

fn parse_skip_land(v: Option<&str>) -> u8 {
    match v.map(str::trim) {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    }
}

/// `VICTORY_SKIP_WC_COMPARE=1` (with `VICTORY_SKIP_WC_LAND` 1 or 2): the
/// declared ranges of copies in the card's memory whose 64 KiB pieces lie
/// wholly in write-combined memory are not hashed and compared on the card
/// (they would not be landed anyway). Off unset (on by default with the
/// landing switch in the fork).
pub(crate) fn skip_compare() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    skip_land() >= 1 && *ON.get_or_init(|| std::env::var_os("VICTORY_SKIP_WC_COMPARE").is_some_and(|v| v == "1"))
}

/// `VICTORY_SKIP_WC_MIN_BYTES` (4096 unset): declared ranges shorter than
/// this land as before (the title reads small results back from such
/// memory). 0: as in the fork, none.
pub(crate) fn skip_floor() -> usize {
    static MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("VICTORY_SKIP_WC_MIN_BYTES").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(4096)
    })
}

/// Whether the counts below are kept: a switch is on, or `VICTORY_WC_STAT=1`
/// (nothing is looked up otherwise).
fn skip_counting() -> bool {
    skip_land() != 0 || stat()
}

/// Since the last frame line, bytes: spans of copies in the PC's memory
/// looked through for the landing, of them wholly write-combined, left out;
/// pieces fetched from copies in the card's memory, of them wholly
/// write-combined, left out; declared ranges whose card compare was left
/// out. And the number of those ranges.
static SKIP: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
const SCAN: usize = 0;
const SCAN_WC: usize = 1;
const SCAN_LEFT: usize = 2;
const FETCH: usize = 3;
const FETCH_WC: usize = 4;
const FETCH_LEFT: usize = 5;
const COMPARE_LEFT: usize = 6;
const COMPARE_RANGES: usize = 7;

fn skip_count(which: usize, n: usize) {
    SKIP[which].fetch_add(n as u64, Ordering::Relaxed);
}

/// Whether a span to land (`[from, to)`, title addresses, of a declared
/// range or ranges joined, `len` bytes declared) lies wholly in
/// write-combined memory and is left out with `mode` and `floor`.
fn left_out(from: usize, to: usize, declared: usize, mode_on: bool, floor: usize) -> bool {
    mode_on && to > from && declared >= floor && is_write_combined(from as u64, (to - from) as u64)
}

/// [`crate::host`]'s landing of a copy in the PC's memory: whether the span
/// `[from, to)` (title addresses) is looked through and landed.
pub(crate) fn land_pc_span(from: usize, to: usize) -> bool {
    if !skip_counting() || to <= from {
        return true;
    }
    let wc = is_write_combined(from as u64, (to - from) as u64);
    skip_count(SCAN, to - from);
    if wc {
        skip_count(SCAN_WC, to - from);
    }
    if wc && left_out(from, to, to - from, skip_land() >= 2, skip_floor()) {
        skip_count(SCAN_LEFT, to - from);
        return false;
    }
    true
}

/// [`crate::host`]'s fetch from a copy in the card's memory: whether the
/// piece `[title, title + len)` of a declared range of `declared` bytes is
/// fetched and landed. One left out has the copy send up only the dwords the
/// title changes from here on (`Shadow::keep_stores`): a whole page would
/// take back what the card wrote beside them.
pub(crate) fn land_card_piece(shadow: &crate::shadow::Shadow, title: usize, len: usize, declared: usize) -> bool {
    if !skip_counting() || len == 0 {
        return true;
    }
    let wc = is_write_combined(title as u64, len as u64);
    skip_count(FETCH, len);
    if wc {
        skip_count(FETCH_WC, len);
    }
    if wc && left_out(title, title + len, declared, skip_land() >= 1, skip_floor()) {
        skip_count(FETCH_LEFT, len);
        shadow.keep_stores();
        return false;
    }
    true
}

/// Whether every 64 KiB piece (title addresses, as the card's are) that the
/// declared range `[from, to)` touches inside the copy `[start, start + len)`
/// lies wholly in write-combined memory: then its bytes, piece-aligned.
fn compare_left_span(start: usize, len: usize, from: usize, to: usize) -> Option<usize> {
    const PIECE: usize = 1 << 16;
    let end = start.saturating_add(len);
    let (lo, hi) = (from.max(start), to.min(end));
    if lo >= hi {
        return None;
    }
    let p_lo = (lo & !(PIECE - 1)).max(start);
    let p_hi = hi.next_multiple_of(PIECE).min(end);
    is_write_combined(p_lo as u64, (p_hi - p_lo) as u64).then_some(p_hi - p_lo)
}

/// [`crate::host`]'s card compare: the declared ranges (title addresses) of
/// copies in the card's memory, less those [`skip_compare`] leaves out.
/// Copies left with no range go.
pub(crate) fn compare_kept(declared: &mut Vec<(std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)>) {
    if !skip_compare() {
        return;
    }
    let floor = skip_floor();
    for (shadow, ranges) in declared.iter_mut() {
        let (start, len) = shadow.span();
        let before = ranges.len();
        ranges.retain(|&(from, to)| {
            if to.saturating_sub(from) < floor {
                return true;
            }
            match compare_left_span(start as usize, len as usize, from, to) {
                Some(bytes) => {
                    skip_count(COMPARE_LEFT, bytes);
                    skip_count(COMPARE_RANGES, 1);
                    false
                }
                None => true,
            }
        });
        if ranges.len() != before {
            shadow.keep_stores();
        }
    }
    declared.retain(|(_, ranges)| !ranges.is_empty());
}

/// The frame line's part for the switches above.
fn skip_line(frames: f64) {
    let b: Vec<f64> = SKIP.iter().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if b.iter().all(|&x| x == 0.0) {
        return;
    }
    let mb = |x: f64| x / 1e6;
    tracing::info!(
        "write-combined title memory at the landing per frame (VICTORY_SKIP_WC_LAND={}, VICTORY_SKIP_WC_COMPARE={}, ranges under {} \
         bytes kept): copies in the PC's memory looked through {:.2} MB, {:.2} MB of it write-combined, left out {:.2} MB; pieces \
         fetched from copies in the card's memory {:.2} MB, {:.2} MB of it write-combined, left out {:.2} MB; card compares left out \
         {:.2} MB in {:.1} ranges",
        skip_land(),
        u8::from(skip_compare()),
        skip_floor(),
        mb(b[SCAN]),
        mb(b[SCAN_WC]),
        mb(b[SCAN_LEFT]),
        mb(b[FETCH]),
        mb(b[FETCH_WC]),
        mb(b[FETCH_LEFT]),
        mb(b[COMPARE_LEFT]),
        b[COMPARE_RANGES],
    );
}

/// The frame line's part.
pub(crate) fn line(frames: f64) {
    skip_line(frames);
    subrange_line(frames);
    let take = |a: &AtomicU64| a.swap(0, Ordering::Relaxed) as f64 / frames;
    let declared = [0, 1].map(|wc| [0, 1, 2, 3].map(|c| [take(&DECLARED[wc][c][0]), take(&DECLARED[wc][c][1]) / 1e6]));
    let landed = [0, 1].map(|wc| [take(&LANDED[wc][0]) / 1e6, take(&LANDED[wc][1])]);
    let left = [take(&LEFT[0]), take(&LEFT[1]) / 1e6];
    let over = [take(&SENT_OVER[0]) / 1e6, take(&SENT_OVER[1])];
    let left_ranges = LEFT_RANGES.read().unwrap_or_else(|e| e.into_inner()).len();
    let any: f64 = declared.iter().flatten().map(|d| d[0]).sum();
    if any == 0.0 {
        return;
    }
    let say = |d: &[[f64; 2]; CLASSES]| {
        format!(
            "{:.0} under 4 KiB ({:.2} MB), {:.0} under 64 KiB ({:.1} MB), {:.0} under 1 MiB ({:.1} MB), {:.0} larger ({:.1} MB)",
            d[0][0], d[0][1], d[1][0], d[1][1], d[2][0], d[2][1], d[3][0], d[3][1]
        )
    };
    tracing::info!(
        "shader writes declared in copies in the card's memory per frame, by the range's size: in the title's write-combined \
         memory {}; elsewhere {}; put into title memory: {:.2} MB in {:.0} pieces in write-combined memory, {:.2} MB in {:.0} \
         elsewhere; left on the card (VICTORY_WC_NO_BACK={}, ranges of {} KB and more): {:.0} ranges, {:.1} MB declared,          {left_ranges} different ranges so far; title memory taken over them (the title's CPU wrote in their pages): {:.3} MB          in {:.1} takings",
        say(&declared[1]),
        say(&declared[0]),
        landed[1][0],
        landed[1][1],
        landed[0][0],
        landed[0][1],
        if !no_back() { 0 } else if dwords() { 1 } else { 2 },
        min_range() >> 10,
        left[0],
        left[1],
        over[0],
        over[1]
    );
    if !stat() {
        return;
    }
    let ranges = RANGES.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let blocks = BLOCKS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    // Bytes landed in the blocks a range holds or touches (a block counts
    // for every range in it: a guide, not a sum).
    let landed_in = |at: u64, len: u64| -> u64 { (at >> 16..=(at + len.max(1) - 1) >> 16).filter_map(|b| blocks.get(&b)).sum() };
    let mut all: Vec<_> = ranges.into_iter().collect();
    all.sort_by_key(|&((at, len), _)| (std::cmp::Reverse(len), at));
    let mut out = String::new();
    for &((at, len), (times, wc, window)) in all.iter().take(24) {
        out += &format!(
            " {at:#x}+{len:#x}{}{} {:.1}x {:.2} MB landed in its blocks;",
            if wc { " wc" } else { "" },
            if window { " window" } else { "" },
            times as f64 / frames,
            landed_in(at, len) as f64 / 1e6 / frames
        );
    }
    tracing::info!("VICTORY_WC_STAT: {} ranges declared since the last line, the largest (times a frame):{out}", all.len());
    // By 1 MiB of title memory.
    let mut by_mib: std::collections::HashMap<u64, u64> = Default::default();
    for (&b, &n) in &blocks {
        *by_mib.entry(b >> 4).or_default() += n;
    }
    let mut most: Vec<_> = by_mib.into_iter().collect();
    most.sort_by_key(|&(at, n)| (std::cmp::Reverse(n), at));
    let mut out = String::new();
    for &(mib, n) in most.iter().take(24) {
        let at = mib << 20;
        // The declared ranges that touch it: how many, and the smallest and largest.
        let mut touching = all.iter().filter(|&&((a, l), _)| a < at + (1 << 20) && a + l > at).map(|&((_, l), _)| l);
        let first = touching.next().unwrap_or(0);
        let (n_ranges, lo, hi) = touching.fold((u64::from(first > 0), first, first), |(n, lo, hi), l| (n + 1, lo.min(l), hi.max(l)));
        out += &format!(
            " {at:#x}{} {:.2} MB ({n_ranges} ranges of {lo:#x} to {hi:#x});",
            if is_write_combined(at, 1 << 20) { " wc" } else { "" },
            n as f64 / 1e6 / frames
        );
    }
    tracing::info!("VICTORY_WC_STAT: MiB of title memory with the most bytes landed per frame, of {}:{out}", most.len());
}

#[cfg(test)]
mod skip_tests {
    use super::{compare_left_span, freed, left_out, parse_skip_land, title_memory_write_combined};

    /// From bymsec/victory-rx580 f2341cb (GPL-3): a declared range is left
    /// out of the compare only when every 64 KiB piece it touches in the
    /// copy is write-combined.
    #[test]
    fn compare_left_out_only_over_whole_write_combined_pieces() {
        // Addresses of their own: other tests share the registry.
        let base = 0x7f10_0000_0000usize;
        title_memory_write_combined(base, 0x2_0000);
        // Wholly inside (a copy starting inside the region, not aligned):
        // from the copy's start to the end of the piece, 0xff00 (the fork's
        // test said 0x1_0000).
        assert_eq!(compare_left_span(base + 0x100, 0x1_0000, base + 0x200, base + 0x5000), Some(0xff00));
        // A piece reaching before the region is not left out.
        assert_eq!(compare_left_span(base - 0x1_0000, 0x3_0000, base - 0x100, base + 0x1000), None);
        // The write-combined piece of a mixed copy is.
        assert_eq!(compare_left_span(base - 0x1_0000, 0x3_0000, base + 0x100, base + 0x2000), Some(0x1_0000));
        // A range outside the copy says nothing.
        assert_eq!(compare_left_span(base, 0x1000, base + 0x8000, base + 0x9000), None);
        // A piece reaching past the region's end is not left out.
        assert_eq!(compare_left_span(base, 0x4_0000, base + 0x1_0000, base + 0x2_0100), None);
        freed(base, 0x2_0000);
        assert_eq!(compare_left_span(base, 0x2_0000, base, base + 0x1000), None, "the region let go");
    }

    /// A landing is left out only with the switch, over write-combined
    /// memory alone, for declared ranges of the floor and more.
    #[test]
    fn landing_left_out_with_switch_floor_and_memory() {
        let base = 0x7f20_0000_0000usize;
        title_memory_write_combined(base, 0x10_0000);
        assert!(left_out(base, base + 0x1_0000, 0x1_0000, true, 4096));
        assert!(!left_out(base, base + 0x1_0000, 0x1_0000, false, 4096), "switch off");
        assert!(!left_out(base, base + 0x100, 0x100, true, 4096), "a small read-back lands");
        assert!(left_out(base, base + 0x100, 0x100, true, 0), "the fork's floor of none");
        assert!(!left_out(base + 0xf_8000, base + 0x10_8000, 0x1_0000, true, 0), "past the region");
        assert!(!left_out(base - 0x1000, base + 0x1000, 0x2000, true, 0), "before the region");
        assert!(!left_out(base, base, 0, true, 0), "empty");
        freed(base, 0);
    }

    #[test]
    fn skip_land_values() {
        assert_eq!(parse_skip_land(None), 0);
        assert_eq!(parse_skip_land(Some("0")), 0);
        assert_eq!(parse_skip_land(Some("1")), 1);
        assert_eq!(parse_skip_land(Some(" 2 ")), 2);
        assert_eq!(parse_skip_land(Some("yes")), 0);
    }
}

#[cfg(test)]
mod tests {
    use super::{freed, is_write_combined, parts_in, title_memory_write_combined, without};

    /// `VICTORY_WC_SUBRANGE_NO_BACK`: the write-combined stretches of a mixed
    /// range, merged and cut to it, those under the floor left out; the
    /// rest is what is copied back, and the two make the range.
    #[test]
    fn write_combined_parts_of_a_mixed_range() {
        // Addresses of their own: other tests share the registry.
        let base = 0x7f30_0000_0000usize;
        let b = base as u64;
        // Two touching regions (one stretch), a gap, a small region.
        title_memory_write_combined(base + 0x10_0000, 0x10_0000);
        title_memory_write_combined(base + 0x20_0000, 0x8_0000);
        title_memory_write_combined(base + 0x40_0000, 0x1000);
        let parts = parts_in(b, b + 0x50_0000, 0x1_0000);
        assert_eq!(parts, vec![(b + 0x10_0000, b + 0x28_0000)], "merged; the small one under the floor");
        assert_eq!(parts_in(b, b + 0x50_0000, 0x1000).len(), 2, "the small one at its floor");
        // Cut to the range.
        assert_eq!(parts_in(b + 0x18_0000, b + 0x30_0000, 0), vec![(b + 0x18_0000, b + 0x28_0000)]);
        // Under the floor once cut.
        assert!(parts_in(b + 0x27_f000, b + 0x30_0000, 0x2000).is_empty());
        assert!(parts_in(b, b + 0x10_0000, 0).is_empty(), "none of it");
        let rest = without(b, b + 0x50_0000, &parts);
        assert_eq!(rest, vec![(b, b + 0x10_0000), (b + 0x28_0000, b + 0x50_0000)]);
        assert!(without(b + 0x10_0000, b + 0x28_0000, &parts).is_empty(), "all of it");
        assert_eq!(without(b, b + 0x1000, &[]), vec![(b, b + 0x1000)]);
        let total: u64 = rest.iter().chain(&parts).map(|&(x, y)| y - x).sum();
        assert_eq!(total, 0x50_0000);
        freed(base + 0x10_0000, 0x40_0000);
        assert!(parts_in(b, b + 0x50_0000, 0).is_empty(), "let go");
    }

    /// A range counts as write-combined only inside one such region; a part
    /// let go is cut out of it, the allocation released is forgotten.
    #[test]
    fn write_combined_regions() {
        // Addresses of their own: other tests share the registry.
        let base = 0x7f00_0000_0000usize;
        title_memory_write_combined(base, 0x100_0000);
        assert!(is_write_combined(base as u64, 0x1000));
        assert!(is_write_combined(base as u64 + 0xff_f000, 0x1000));
        assert!(!is_write_combined(base as u64 + 0xff_f000, 0x2000), "past its end");
        assert!(!is_write_combined(base as u64 - 0x1000, 0x2000), "before its start");
        freed(base + 0x10_0000, 0x1000);
        assert!(!is_write_combined(base as u64 + 0x10_0000, 0x1000), "the part decommitted");
        assert!(is_write_combined(base as u64, 0x1000), "the rest stays");
        assert!(is_write_combined(base as u64 + 0x10_1000, 0x1000), "the rest stays");
        let other = base + 0x1000_0000;
        title_memory_write_combined(other, 0x10_0000);
        freed(other, 0);
        assert!(!is_write_combined(other as u64, 0x1000), "the allocation released");
    }
}
