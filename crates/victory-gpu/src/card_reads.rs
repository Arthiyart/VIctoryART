//! Where the card reads the title's buffers from (`VICTORY_CARD_READS=1`,
//! off by default): per frame, the bytes the title's draws and dispatches
//! are given of host copies (views, root views, vertices, indices, the
//! ranges [`crate::shadow::Shadow::refresh`] is asked for), by the memory
//! the buffer the card reads really lies in, and the copies in the PC's
//! memory that are given the most.
//!
//! Why: the card is ~77% busy at ~31 ms a walking frame, and a cut of a
//! fifth of the translated shaders' instructions took only 1.5 ms off it:
//! it is not bound by its arithmetic. A buffer in the PC's memory is read
//! over the bus, a microsecond or more for each line not in the card's
//! cache, with the bus's bandwidth shared with our copies. Several paths
//! put a copy there: title memory used in place (`VICTORY_PORT_CONSTANTS`'s
//! 32-bit graphics heap, 185 MB, where the skinning passes write and the
//! skinned draws read; `VICTORY_PORT_HOT`, `VICTORY_INPLACE`), windows past
//! the room of card memory the CPU maps (`VICTORY_WINDOWS_BAR_MB`, 92% of
//! the budget), title buffers past the card copies' bound
//! (`VICTORY_CARD_BUFFERS_MB`, 80% of the budget), copies by address past
//! `VICTORY_MEMORY_CARD_MB`. The copies' census (`VICTORY_COPY_CENSUS`)
//! sorts by how a copy is kept, not by where the card reads it (a copy
//! "with two sides" whose card side fell back to the PC's memory counts as
//! a card copy there), and costs a lock per refresh.
//!
//! Here the place is asked of the buffer itself, once per copy
//! (`ID3D12Resource::GetHeapProperties`): a default heap or one in the
//! card's pool (`L1`), or card memory the CPU maps (`GPU_UPLOAD`), is the
//! card's; upload, read-back and custom heaps in `L0`, and every buffer
//! placed on title memory in place, are the PC's. A reserved buffer (pools
//! of copies by address, tiles of the card's memory) is the card's.
//!
//! What it counts is what the lists *name* (a root view counts the rest of
//! its buffer, as its refresh does), not what the shaders fetch; asks are
//! counted before a list's own repeats are left out. It is a map of where
//! the reads go, and of which copies to move to the card's memory.
//!
//! Cost when on: two relaxed atomic adds per ask, and for an ask of a copy
//! in the PC's memory a short lock on a map of those copies.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The card's own memory (default heap, pool `L1`, reserved tiles).
pub(crate) const CARD: u8 = 0;
/// Card memory the CPU maps (`GPU_UPLOAD`, through the BAR): the card
/// reads it as its own.
pub(crate) const CARD_MAPPED: u8 = 1;
/// The PC's memory, title memory used in place (a heap opened on it).
pub(crate) const PC_IN_PLACE: u8 = 2;
/// The PC's memory, a buffer of ours there (upload, read-back, custom `L0`).
pub(crate) const PC: u8 = 3;
const PLACES: usize = 4;
const NAMES: [&str; PLACES] = ["card", "card memory the CPU maps", "PC memory in place", "PC memory, ours"];

/// The PC copies said on the line.
const TOP: usize = 8;

/// `VICTORY_CARD_READS=1`: counted, and the line written.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_CARD_READS"))
}

/// Since the last line, by place: asks, bytes.
static ASKS: [[AtomicU64; 2]; PLACES] = [const { [const { AtomicU64::new(0) }; 2] }; PLACES];

/// What is known of one copy in the PC's memory, since the last line.
struct PcCopy {
    start: u64,
    len: u64,
    window: bool,
    place: u8,
    asks: u64,
    bytes: u64,
}

/// Since the last line: the copies in the PC's memory asked for, by number.
static PC_COPIES: Mutex<Option<HashMap<u64, PcCopy>>> = Mutex::new(None);

/// The place of a buffer from its heap's properties (`None`: no heap of
/// its own to ask, a reserved buffer: the card's).
pub(crate) fn place_of(heap: Option<(i32, i32)>) -> u8 {
    use windows::Win32::Graphics::Direct3D12::*;
    let Some((kind, pool)) = heap else {
        return CARD;
    };
    match kind {
        k if k == D3D12_HEAP_TYPE_DEFAULT.0 => CARD,
        k if k == D3D12_HEAP_TYPE_GPU_UPLOAD.0 => CARD_MAPPED,
        k if k == D3D12_HEAP_TYPE_CUSTOM.0 && pool == D3D12_MEMORY_POOL_L1.0 => CARD,
        _ => PC,
    }
}

/// A list was given `len` bytes of copy number `id` (title memory
/// `[start, start + span)`, a window or a title buffer), which lies in
/// `place`.
pub(crate) fn asked(place: u8, id: u64, (start, span): (u64, u64), window: bool, len: u64) {
    let p = usize::from(place).min(PLACES - 1);
    ASKS[p][0].fetch_add(1, Relaxed);
    ASKS[p][1].fetch_add(len, Relaxed);
    if place >= PC_IN_PLACE {
        let mut all = PC_COPIES.lock().unwrap_or_else(|e| e.into_inner());
        let c = all
            .get_or_insert_with(HashMap::new)
            .entry(id)
            .or_insert(PcCopy { start, len: span, window, place, asks: 0, bytes: 0 });
        c.asks += 1;
        c.bytes += len;
    }
}

/// The line, with the frame-rate lines.
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let mut places = Vec::new();
    let mut all = 0u64;
    let mut pc = 0u64;
    for (p, name) in NAMES.iter().enumerate() {
        let (asks, bytes) = (ASKS[p][0].swap(0, Relaxed), ASKS[p][1].swap(0, Relaxed));
        all += bytes;
        if p >= usize::from(PC_IN_PLACE) {
            pc += bytes;
        }
        places.push(format!("{name} {:.1} MB in {:.0} asks", bytes as f64 / frames / 1e6, asks as f64 / frames));
    }
    let copies = PC_COPIES.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let n = copies.len();
    let mut copies: Vec<PcCopy> = copies.into_values().collect();
    copies.sort_unstable_by(|a, b| b.bytes.cmp(&a.bytes).then(a.start.cmp(&b.start)));
    let top: Vec<String> = copies
        .iter()
        .take(TOP)
        .map(|c| {
            format!(
                "{:#x}+{} KiB ({}, {}): {:.2} MB in {:.0} asks",
                c.start,
                c.len >> 10,
                if c.window { "window" } else { "buffer" },
                if c.place == PC_IN_PLACE { "in place" } else { "ours" },
                c.bytes as f64 / frames / 1e6,
                c.asks as f64 / frames
            )
        })
        .collect();
    tracing::info!(
        "where the card reads title buffers from, per frame (VICTORY_CARD_READS=1; bytes the lists name, not bytes fetched): [{}]; \
         over the bus {:.1} MB of {:.1} ({:.0}%), {} copies in the PC's memory named since the last line; those named the most: [{}]",
        places.join(", "),
        pc as f64 / frames / 1e6,
        all as f64 / frames / 1e6,
        if all == 0 { 0.0 } else { pc as f64 * 100.0 / all as f64 },
        n,
        top.join(", ")
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D12::*;

    #[test]
    fn places_by_heap() {
        assert_eq!(place_of(None), CARD);
        assert_eq!(place_of(Some((D3D12_HEAP_TYPE_DEFAULT.0, 0))), CARD);
        assert_eq!(place_of(Some((D3D12_HEAP_TYPE_GPU_UPLOAD.0, 0))), CARD_MAPPED);
        assert_eq!(place_of(Some((D3D12_HEAP_TYPE_UPLOAD.0, 0))), PC);
        assert_eq!(place_of(Some((D3D12_HEAP_TYPE_READBACK.0, 0))), PC);
        assert_eq!(place_of(Some((D3D12_HEAP_TYPE_CUSTOM.0, D3D12_MEMORY_POOL_L0.0))), PC);
        assert_eq!(place_of(Some((D3D12_HEAP_TYPE_CUSTOM.0, D3D12_MEMORY_POOL_L1.0))), CARD);
    }
}
