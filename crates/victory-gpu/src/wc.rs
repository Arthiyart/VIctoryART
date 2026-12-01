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

/// The frame line's part.
pub(crate) fn line(frames: f64) {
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
mod tests {
    use super::{freed, is_write_combined, title_memory_write_combined};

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
