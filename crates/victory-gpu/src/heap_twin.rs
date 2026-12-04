//! The title's 32-bit graphics heap as private memory with a write-only twin
//! in the card's memory (`VICTORY_HEAP_TWIN=1`; experimental, off by
//! default).
//!
//! From codefloe.com/TrustNo1/Darner ea36ba9 (trustno1-coder, from a
//! contributor's "scarlett" performance branch; `DARNER_HEAP_TWIN`), with
//! Ondra97's follow-ups ef01f05 (unstamped askings joined) and 595c42e (old
//! write epochs left out while collecting), and the AMD device-loss guard of
//! 1cc3562 / cb9418a (`DARNER_AMD_LOSS_GUARD`). Adapted to this tree: the
//! heap is recognised by its shape (no build table here, [`Layout`]), a check
//! mode ([`check_kb`]), and the guard as a refusal of the twin itself.
//!
//! Off, nothing here runs: the heap is reserved and mapped as before
//! (`xmem`), and every function below returns at its first line ([`active`]
//! is false, [`wanted`] is false).
//!
//! On, `xmem` makes the title's 32-bit graphics heap (kind 0x42000, flags 7,
//! 185 MB: see `crate::port`'s notes) one block of plain private memory below
//! 4 GiB that the kernel watches for writes, committed at once, instead of
//! views of a section. The title's later splits and page mappings in it are
//! answered without doing anything. Its parts after the first two (the
//! transient pool, the per-frame arenas and the constant heaps: the title's
//! 174 MB buffer, which shaders read and write through one view of all of
//! it) get a twin of the same size in the card's memory the CPU maps (a GPU
//! upload heap behind the resizable BAR), at the same offsets. Title buffers
//! and windows there are placed in the twin (`crate::port::place_in`, in
//! place of renderer port #1's heap opened on the title's pages): the card
//! reads and writes the twin, the CPU's side stays the title's own memory,
//! and draws ask for no refresh of it. Before each host submission the 4 KiB
//! parts the CPU wrote since the last sync are copied up ([`sync`]): one
//! write-only stream, the CPU never reads the card's memory. A thread of
//! ours ([`ahead`]) does the same as the title submits, so that most of our
//! submissions find their part done.
//!
//! What it changes against renderer port #1 (`VICTORY_PORT_CONSTANTS=1`, on
//! in `Play-VIctory.cmd`): with port #1 the card reads and writes the
//! title's pages in the PC's memory over the bus, nothing is tracked and the
//! title's writes there take no fault. With the twin the card reads its own
//! memory, at the price of the kernel's write watch on the title's writes
//! (a soft fault on the first write of each 4 KiB part after each asking:
//! 0.41-0.43 us each on this PC, `twinbench`), one asking of the kernel per
//! sync (0.12 ms for the clean 174 MB, 0.5 ms with 4,000 parts written, 1.1
//! ms with 16,000) and the copies (10 GB/s into the GPU upload heap, as into
//! plain memory). Without port #1 it also removes the guards and refreshes of
//! those 174 MB (Darner's author: ~87,000 write faults per 10 s, 71 -> 59 ms
//! a frame on an RTX 5080).
//!
//! Known risks, the assumptions the twin relies on (a run that breaks one
//! shows a wrong picture, not a crash):
//! 1. The title does not rewrite bytes a list it submitted still reads (the
//!    console's rule). Our submissions run behind the title's; a sync for
//!    one of them copies what the title wrote since, newer than what that
//!    list was recorded against.
//! 2. A 4 KiB part the CPU writes holds no bytes that shaders wrote and that
//!    are read later: the CPU's part is copied over them.
//! 3. Nothing on the CPU needs what shaders wrote in the heap: it stays in
//!    the twin and is never copied back (no landing, as for port #1's
//!    memory in place, but here the title's pages never get it).
//! 4. The heap's physical pages from the title are left unused (never
//!    mapped, so never committed), its placeholder splits and joins and its
//!    page mappings do nothing (`xmem`): the title must not rely on two views
//!    of the same pages in it.
//! 5. The host device exists when the title reserves the heap (it is made
//!    then if not), and the driver offers GPU upload heaps (a resizable BAR).
//!    Without either the heap is still private memory, and its copies are
//!    made as for any other memory.
//! 6. The twin's 174 MB of the card's memory are not counted by the card
//!    budget (`crate::residency`). It takes no PC memory: the private heap
//!    takes the RAM the title's section pages took (as the title touches
//!    it), and the section pages are never mapped.
//!
//! `VICTORY_HEAP_TWIN_CHECK=<KB>` ([`check_kb`]) compares, after each sync
//! of a submission, that many KB of the twin (a rotating window over the
//! parts the card reads) with the title's bytes, reading the card's memory
//! (~70 MB/s on this PC: 64 KB is ~0.9 ms a submission), and counts the 4 KiB
//! parts that differ: those the title wrote since the sync's asking (the
//! next sync takes them) apart from those not explained (a shader wrote the
//! twin there, risk 2 and 3, or a write was missed).

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed, Ordering::SeqCst};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

/// `VICTORY_HEAP_TWIN=1`, read once (not switched while the title runs: the
/// heap is made once). Unset or anything else: off, everything as before.
pub(crate) fn asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_HEAP_TWIN").is_ok_and(|v| v.trim() == "1"))
}

/// How the title asks for its graphics heap: one reservation below 4 GiB of
/// `total` bytes with allocation type `kind`, later split into parts whose
/// first `prefix` bytes (the heap's first two parts, 10 MB and 1 MB) stay
/// without a twin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Layout {
    pub(crate) total: usize,
    pub(crate) prefix: usize,
    pub(crate) kind: u32,
}

/// The heap of game_scarlett_master.exe (every run so far: 185 MB, kind
/// 0x42000, flags 7; the 174 MB buffer from +0xb00000, `crate::port`'s
/// notes and the log's "title memory in place" line).
const KNOWN: Layout = Layout { total: 0xb90_0000, prefix: 0xb0_0000, kind: 0x4_2000 };

static LAYOUT: OnceLock<Layout> = OnceLock::new();

/// The heap of the build that runs, if another than [`KNOWN`] (before the
/// title runs).
#[allow(dead_code)]
pub(crate) fn set_layout(layout: Layout) {
    let _ = LAYOUT.set(layout);
}

/// `VICTORY_HEAP_TWIN_LAYOUT=<total>,<prefix>,<kind>` (hex, `0x` optional):
/// another build's heap; unset: [`KNOWN`].
fn layout() -> Layout {
    *LAYOUT.get_or_init(|| {
        let Ok(v) = std::env::var("VICTORY_HEAP_TWIN_LAYOUT") else { return KNOWN };
        match parse_layout(&v) {
            Some(l) => l,
            None => {
                tracing::warn!(value = v, "VICTORY_HEAP_TWIN_LAYOUT not understood (<total>,<prefix>,<kind> in hex): the known heap is used");
                KNOWN
            }
        }
    })
}

fn parse_layout(v: &str) -> Option<Layout> {
    let hex = |s: &str| usize::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
    let mut it = v.split(',');
    let (total, prefix, kind) = (hex(it.next()?)?, hex(it.next()?)?, hex(it.next()?)?);
    let page = 64 << 10;
    (it.next().is_none()
        && prefix < total
        && total <= u32::MAX as usize
        && total.is_multiple_of(page)
        && prefix.is_multiple_of(page)
        && u32::try_from(kind).is_ok())
    .then_some(Layout { total, prefix, kind: kind as u32 })
}

/// Whether a 32-bit reservation of allocation type `kind` and `size` bytes
/// is the heap to make private: asked for, the layout's shape, and the card
/// not one the AMD guard keeps the twin from ([`amd_guarded`], asked only
/// then: the host device is made at that point if it is not yet).
pub(crate) fn wanted(kind: u32, size: usize) -> bool {
    if !asked() {
        return false;
    }
    let l = layout();
    l.kind == kind && l.total == size && allowed()
}

/// The layout, once [`wanted`] said yes to a heap of it.
fn wanted_layout() -> Option<Layout> {
    (asked() && allowed()).then(layout)
}

/// [`amd_guarded`]'s answer, once.
fn allowed() -> bool {
    static ALLOWED: OnceLock<bool> = OnceLock::new();
    *ALLOWED.get_or_init(|| match amd_guarded() {
        Some(card) => {
            tracing::warn!(
                card,
                "VICTORY_HEAP_TWIN left off on this AMD card: RX 5000-7000 cards lost the device with GPU upload heaps \
                 (Darner's DARNER_AMD_LOSS_GUARD notes); VICTORY_HEAP_TWIN_AMD_GUARD=0 to try it anyway"
            );
            false
        }
        None => true,
    })
}

/// `VICTORY_HEAP_TWIN_AMD_GUARD` (on unless `0`): the twin is refused on an
/// AMD card of the RX 5000, 6000 or 7000 series (RDNA 1-3). On Darner,
/// AMD cards with GPU upload heaps lost the device: an RX 6700 XT with the
/// resizable BAR in 3 of 4 runs, an RX 7700 XT while loading, losses at the
/// world-load burst on an RX 6950 XT (1cc3562, cb9418a). An RX 9000 card
/// (RDNA 4, this PC's RX 9070 XT) is not guarded. The card's name, if
/// guarded.
fn amd_guarded() -> Option<String> {
    if std::env::var("VICTORY_HEAP_TWIN_AMD_GUARD").is_ok_and(|v| v.trim() == "0") {
        return None;
    }
    let host = crate::host::host()?;
    let (vendor, name) = adapter_of(&host.device)?;
    guarded_card(vendor, &name).then_some(name)
}

/// The vendor and name of `device`'s adapter.
fn adapter_of(device: &ID3D12Device) -> Option<(u32, String)> {
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter1, IDXGIFactory4};
    // SAFETY: plain queries.
    let desc = unsafe {
        CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|f| f.EnumAdapterByLuid::<IDXGIAdapter1>(device.GetAdapterLuid()))
            .and_then(|a| a.GetDesc1())
            .ok()?
    };
    let name = String::from_utf16_lossy(&desc.Description).trim_end_matches('\0').to_owned();
    Some((desc.VendorId, name))
}

/// Whether an adapter of `vendor` named `name` is one [`amd_guarded`] keeps
/// the twin from: AMD's, an RX 5xxx, 6xxx or 7xxx.
fn guarded_card(vendor: u32, name: &str) -> bool {
    if vendor != 0x1002 {
        return false;
    }
    let upper = name.to_ascii_uppercase();
    let Some(at) = upper.find("RX ") else { return false };
    let digits: String = upper[at + 3..].chars().take_while(char::is_ascii_digit).collect();
    digits.len() == 4 && matches!(digits.as_bytes()[0], b'5' | b'6' | b'7')
}

struct Twin {
    /// Title memory `[start, end)`.
    start: usize,
    end: usize,
    /// The twin mapped for the CPU (written, never read but by the check).
    mapped: usize,
    /// The buffer over all of it, mapped for good.
    _buffer: ID3D12Resource,
    heap: ID3D12Heap,
    /// Of each [`CHUNK`]: whether the card reads it (a title buffer or
    /// window is placed there, [`note_used`]). Only those are asked about and
    /// kept up to date; the kernel keeps the others' written pages until
    /// they are.
    used: Vec<AtomicBool>,
    /// Of each chunk: the asking (`crate::watch`) up to which the twin holds
    /// the CPU's writes.
    after: Mutex<Vec<u64>>,
}

// SAFETY: D3D12 objects are free-threaded; `mapped` is an address.
unsafe impl Send for Twin {}
// SAFETY: as above.
unsafe impl Sync for Twin {}

/// The unit the twin keeps up to date (2 MiB).
const CHUNK: usize = 2 << 20;
/// Chunks one piece of a sync holds at most (32 MiB): the pieces go to
/// threads of ours, each asked of the kernel and copied up on its own.
const PIECE: usize = 16;

static TWIN: OnceLock<Twin> = OnceLock::new();
/// The twin's `[start, end)` for the quick look on hot paths (end 0: none).
static RANGE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Since the last line: [`S_SYNCS`] syncs of submissions made, ...
static STATS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
/// Syncs of submissions made (not left out).
const S_SYNCS: usize = 0;
/// 4 KiB parts copied up (by any sync).
const S_PARTS: usize = 1;
/// Microseconds of submissions' syncs (with waiting for the lock).
const S_SYNC_US: usize = 2;
/// Askings the kernel could not answer.
const S_REFUSED: usize = 3;
/// Microseconds asking the write watch (any sync).
const S_ASK_US: usize = 4;
/// Syncs of submissions left out (covered).
const S_COVERED: usize = 5;
/// Microseconds copying (any sync).
const S_COPY_US: usize = 6;
/// Syncs of submissions found covered once they had the lock.
const S_COVERED_LATE: usize = 7;
/// Syncs ahead, their microseconds.
const S_AHEAD: usize = 8;
const S_AHEAD_US: usize = 9;
/// Bytes written through by steps of ours.
const S_THROUGH: usize = 10;
/// Check: 4 KiB parts compared, differing and written since, differing
/// and not explained, microseconds.
const S_CHECKED: usize = 11;
const S_DIFF_NEWER: usize = 12;
const S_DIFF_OTHER: usize = 13;
const S_CHECK_US: usize = 14;
/// Microseconds submissions waited for the sync lock.
const S_LOCK_US: usize = 15;

/// Whether the twin is made.
#[inline]
pub(crate) fn active() -> bool {
    RANGE[1].load(Relaxed) != 0
}

/// Whether `[at, at + len)` lies in `[start, end)`.
#[inline]
fn inside(start: u64, end: u64, at: u64, len: u64) -> bool {
    end != 0 && at >= start && at.checked_add(len).is_some_and(|e| e <= end)
}

/// The twin holding `[at, at + len)`.
#[inline]
fn of(at: u64, len: u64) -> Option<&'static Twin> {
    if !inside(RANGE[0].load(Relaxed), RANGE[1].load(Relaxed), at, len) {
        return None;
    }
    TWIN.get()
}

/// Whether `[at, at + len)` lies in the twinned memory.
#[inline]
pub(crate) fn contains(at: u64, len: u64) -> bool {
    active() && inside(RANGE[0].load(Relaxed), RANGE[1].load(Relaxed), at, len)
}

/// The title's heap is private memory at `[at, at + len)` (`xmem`): the twin
/// of its parts after the layout's prefix is made.
pub(crate) fn heap_private(at: usize, len: usize) {
    let Some(layout) = wanted_layout() else { return };
    if len <= layout.prefix {
        return;
    }
    if let Err(why) = make(at + layout.prefix, at + len) {
        tracing::warn!(why, "no twin of the title's graphics heap: its copies are made as for other memory (VICTORY_HEAP_TWIN)");
    }
}

fn make(start: usize, end: usize) -> Result<(), String> {
    let host = crate::host::host().ok_or("no host device")?;
    if !host.mapped_card_memory() {
        return Err("the driver has no GPU upload heaps".into());
    }
    if !crate::watch::can_track(start, end, false) {
        return Err("the kernel does not watch its writes".into());
    }
    let len = end - start;
    // (A heap's memory starts zeroed, as the title's fresh memory is.)
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: len as u64,
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_GPU_UPLOAD, ..Default::default() },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    unsafe { host.device.CreateHeap(&desc, &mut heap) }.map_err(|e| format!("no GPU upload heap of {} MB: {e}", len >> 20))?;
    let heap = heap.ok_or("no heap")?;
    let buffer = place_plain(&host.device, &heap, 0, len as u64).map_err(|e| format!("no buffer: {e}"))?;
    let mut data: *mut std::ffi::c_void = std::ptr::null_mut();
    let none = D3D12_RANGE { Begin: 0, End: 0 };
    // SAFETY: a live buffer in a CPU-visible heap.
    unsafe { buffer.Map(0, Some(&none), Some(&mut data)) }.map_err(|e| format!("not mapped: {e}"))?;
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    crate::host::name(&buffer, || format!("twin of the title's graphics heap {start:#x}+{len:#x}"));
    let chunks = len.div_ceil(CHUNK);
    let twin = Twin {
        start,
        end,
        mapped: data as usize,
        _buffer: buffer,
        heap,
        used: (0..chunks).map(|_| AtomicBool::new(false)).collect(),
        after: Mutex::new(vec![0; chunks]),
    };
    if TWIN.set(twin).is_err() {
        return Err("a twin is made already".into());
    }
    RANGE[0].store(start as u64, SeqCst);
    RANGE[1].store(end as u64, SeqCst);
    ahead();
    tracing::info!(
        start = format_args!("{start:#x}"),
        card_mb = len >> 20,
        pc_mb = 0,
        gpu = format_args!("{gpu:#x}"),
        check_kb = check_kb(),
        "the title's graphics heap: a twin in the card's memory (GPU upload heap, not counted in the card budget), \
         written by the CPU before submissions; no PC memory beyond what the heap took (VICTORY_HEAP_TWIN)"
    );
    Ok(())
}

/// The title's submissions, counted ([`title_submits`]), and the count when
/// the last complete sync began: what the title wrote before a submission
/// counted up to it is in the twin.
static SEQ: AtomicU64 = AtomicU64::new(0);
static SYNCED: AtomicU64 = AtomicU64::new(0);

/// The title submits `lists`: each host list is stamped with the count, so
/// that its host submission knows whether a sync since covered what the
/// title wrote before it.
pub(crate) fn title_submits(lists: &[crate::object::This]) {
    if !active() {
        return;
    }
    let seq = SEQ.fetch_add(1, SeqCst) + 1;
    WAKE.1.notify_one();
    // (Lists translated by threads of ours, `VICTORY_THIN`, have no host
    // list yet: their recordings take the count, [`stamp`].)
    for &l in lists {
        if let Some(host) = crate::list::host_list(l) {
            host.heap_twin_seq.store(seq, SeqCst);
        }
    }
}

/// The count of the title's submissions now (0: no twin), for a recording
/// submitted just now ([`title_submits`] counted it).
pub(crate) fn stamp() -> u64 {
    if active() { SEQ.load(SeqCst) } else { 0 }
}

/// Steps of ours wrote title memory since the last sync, maybe in the twin.
static OURS: AtomicBool = AtomicBool::new(false);

/// A step of ours wrote `len` bytes of title memory at `at` (`len` of
/// `usize::MAX`: somewhere): the next sync is not left out.
pub(crate) fn ours(at: usize, len: usize) {
    if active() && (len == usize::MAX || contains(at as u64, len as u64)) {
        OURS.store(true, SeqCst);
    }
}

/// The count a host submission of `runs` needs covered: the latest of their
/// stamps (0: unknown, a sync is made).
pub(crate) fn needed(runs: &[&crate::host::HostList]) -> u64 {
    if !active() {
        return 0;
    }
    runs.iter().map(|r| r.heap_twin_seq.load(SeqCst)).max().unwrap_or(0)
}

/// Whether a sync can be left out: none of our steps wrote since, the
/// submission's stamp is known and a sync begun after it was complete.
fn covered(ours: bool, needed: u64, synced: u64) -> bool {
    !ours && needed != 0 && synced >= needed
}

/// Before a host submission that needs `needed` ([`needed`]): the 4 KiB
/// parts of twinned memory the CPU wrote since the last sync are copied up,
/// unless a sync begun after the title submitted them covered it.
pub(crate) fn sync(needed: u64) {
    if !active() {
        return;
    }
    let ours = OURS.swap(false, SeqCst);
    if covered(ours, needed, SYNCED.load(SeqCst)) {
        STATS[S_COVERED].fetch_add(1, Relaxed);
        return;
    }
    let started = std::time::Instant::now();
    // One sync at a time: the one ahead ([`ahead`]) may be covering these.
    let _one = SYNC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    STATS[S_LOCK_US].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    if covered(ours, needed, SYNCED.load(SeqCst)) {
        STATS[S_COVERED_LATE].fetch_add(1, Relaxed);
    } else {
        // A submission without a title stamp still needs a sync. With no
        // pending write of ours, one asking per run of chunks is tried
        // (Ondra97, Darner ef01f05).
        let most = if !ours && needed == 0 { None } else { Some(PIECE) };
        sync_all(true, most);
        STATS[S_SYNCS].fetch_add(1, Relaxed);
        if check_kb() > 0 {
            check();
        }
    }
    STATS[S_SYNC_US].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
}

/// One sync at a time.
static SYNC_LOCK: Mutex<()> = Mutex::new(());
/// Wakes [`ahead`] when the title submits.
static WAKE: (Mutex<()>, std::sync::Condvar) = (Mutex::new(()), std::sync::Condvar::new());

/// The twin brought up to date; `parallel`: by threads of ours. False if
/// the kernel could not answer for some of it.
fn sync_all(parallel: bool, most: Option<usize>) -> bool {
    // (Taken before the kernel is asked: what the title wrote before these
    // submissions is in its answer.)
    let seq = SEQ.load(SeqCst);
    let Some(t) = TWIN.get() else { return true };
    let all = sync_one(t, parallel, most);
    if all {
        SYNCED.fetch_max(seq, SeqCst);
    }
    all
}

/// A thread of ours syncing the twin as the title submits, ahead of our
/// submissions (which run behind the title's): those then find theirs
/// covered ([`sync`]).
fn ahead() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("victory-heap-twin".into()).spawn(|| {
            loop {
                {
                    let mut g = WAKE.0.lock().unwrap_or_else(|e| e.into_inner());
                    while SEQ.load(SeqCst) <= SYNCED.load(SeqCst) {
                        g = WAKE.1.wait_timeout(g, std::time::Duration::from_millis(50)).unwrap_or_else(|e| e.into_inner()).0;
                    }
                }
                let started = std::time::Instant::now();
                let all = {
                    let _one = SYNC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                    sync_all(false, serial_piece())
                };
                STATS[S_AHEAD].fetch_add(1, Relaxed);
                STATS[S_AHEAD_US].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
                // (The kernel did not answer: not again at once, the
                // submissions' own syncs ask in the meantime.)
                if !all {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
            }
        });
    });
}

/// `VICTORY_HEAP_TWIN_AHEAD_PIECE=<chunks of 2 MiB>`: the thread ahead asks
/// the twin's runs in pieces of at most that many chunks (unset: whole runs).
/// Shorter calls hold the address space's lock for less at a time (Darner's
/// `DARNER_TWIN_AHEAD_PIECE`); what is found and reset is the same.
fn serial_piece() -> Option<usize> {
    static PIECE_CHUNKS: OnceLock<Option<usize>> = OnceLock::new();
    *PIECE_CHUNKS.get_or_init(|| {
        let n = std::env::var("VICTORY_HEAP_TWIN_AHEAD_PIECE").ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|&n| n > 0);
        if let Some(n) = n {
            tracing::info!(chunks = n, "the heap twin's askings ahead cut at {n} chunks of 2 MiB (VICTORY_HEAP_TWIN_AHEAD_PIECE)");
        }
        n
    })
}

/// The chunks of a twin from `start` with `chunks` of them that hold
/// `[at, at + len)` (a `len` of 0 counts as one byte), as `first..=last`.
fn chunk_span(start: usize, chunks: usize, at: usize, len: usize) -> (usize, usize) {
    let len = len.max(1);
    let first = (at - start) / CHUNK;
    let last = ((at + len - 1 - start) / CHUNK).min(chunks - 1);
    (first, last)
}

/// The card reads `[at, at + len)` from now on: its chunks are kept up to
/// date.
pub(crate) fn note_used(at: u64, len: u64) {
    let Some(t) = of(at, len.max(1)) else { return };
    let (first, last) = chunk_span(t.start, t.used.len(), at as usize, len as usize);
    for used in &t.used[first..=last] {
        used.store(true, SeqCst);
    }
}

/// The runs of used chunks among `n` (`used(c)`), cut at `most` chunks each
/// (`None`: not cut), as `(first, end)`.
fn pieces(n: usize, used: impl Fn(usize) -> bool, most: Option<usize>) -> Vec<(usize, usize)> {
    let mut pieces = Vec::new();
    let mut c = 0;
    while c < n {
        if !used(c) {
            c += 1;
            continue;
        }
        let first = c;
        while c < n && most.is_none_or(|m| c - first < m) && used(c) {
            c += 1;
        }
        pieces.push((first, c));
    }
    pieces
}

/// Notes in `after` the askings the pieces were brought up to (0: the
/// kernel did not answer, left as it was); whether all were.
fn advance(after: &mut [u64], pieces: &[(usize, usize)], done: &[u64]) -> bool {
    let mut all = true;
    for (&(first, end), &now) in pieces.iter().zip(done) {
        match now {
            0 => all = false,
            now => after[first..end].iter_mut().for_each(|a| *a = now),
        }
    }
    all
}

/// [`sync`] of the twin, run by run of used chunks; false if the kernel
/// could not answer for some of it.
fn sync_one(t: &Twin, parallel: bool, most: Option<usize>) -> bool {
    let mut after = t.after.lock().unwrap_or_else(|e| e.into_inner());
    let joined = parallel && most.is_none() && can_join(&after);
    let most = if parallel && !joined { Some(PIECE) } else { most };
    let pieces = pieces(t.used.len(), |c| t.used[c].load(SeqCst), most);
    let done: Vec<AtomicU64> = pieces.iter().map(|_| AtomicU64::new(0)).collect();
    let seen: &[u64] = &after;
    let one = |k: usize| {
        let (first, end) = pieces[k];
        let since = seen[first..end].iter().copied().min().unwrap_or(0);
        let (from, to) = (t.start + first * CHUNK, (t.start + end * CHUNK).min(t.end));
        if let Some(now) = sync_run(t, from, to, since) {
            let now = if joined { now.max(since) } else { now };
            done[k].store(now, SeqCst);
        }
    };
    if parallel && pieces.len() > 1 {
        crate::land::each_view(false, pieces.len(), &one);
    } else {
        (0..pieces.len()).for_each(one);
    }
    let done: Vec<u64> = done.iter().map(|d| d.load(SeqCst)).collect();
    let all = advance(&mut after, &pieces, &done);
    if joined && !all {
        // A wide asking may be refused where smaller ones can make progress.
        drop(after);
        return sync_one(t, parallel, Some(PIECE));
    }
    all
}

/// A joined range uses one prior asking. Mixing them could replay an old
/// CPU write over data written by shaders since (Ondra97, Darner ef01f05).
fn can_join(after: &[u64]) -> bool {
    after.len() > PIECE && after.windows(2).all(|pair| pair[0] == pair[1])
}

/// The byte ranges to copy for written `pages` (64 KiB page numbers, each
/// with its written 4 KiB parts in `parts`, a bit each), joined where they
/// follow one another and cut to `[from, to)`.
fn copy_runs(pages: &[usize], parts: &[u16], from: usize, to: usize) -> Vec<(usize, usize)> {
    let page = crate::watch::PAGE;
    let part = page / 16;
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (&p, &mask) in pages.iter().zip(parts) {
        for k in (0..16).filter(|k| mask >> k & 1 != 0) {
            let at = p * page + k * part;
            match runs.last_mut() {
                Some((_, e)) if *e == at => *e = at + part,
                _ => runs.push((at, at + part)),
            }
        }
    }
    runs.into_iter().map(|(a, b)| (a.max(from), b.min(to))).filter(|(a, b)| b > a).collect()
}

/// Copies up what the CPU wrote in `[from, to)` of the twin since asking
/// `since`; the asking it stands under now (`None`: the kernel could not
/// answer).
fn sync_run(t: &Twin, from: usize, to: usize, since: u64) -> Option<u64> {
    let asking = std::time::Instant::now();
    let Some((now, pages)) = crate::watch::writes_after(from, to, false, since) else {
        STATS[S_REFUSED].fetch_add(1, Relaxed);
        return None;
    };
    // Of each page, the 4 KiB parts written since (the kernel's unit).
    let parts = crate::watch::parts_written(&pages.iter().map(|&(p, _)| (p, since)).collect::<Vec<_>>());
    STATS[S_ASK_US].fetch_add(asking.elapsed().as_micros() as u64, Relaxed);
    let copying = std::time::Instant::now();
    let pages: Vec<usize> = pages.iter().map(|&(p, _)| p).collect();
    let mut copied = 0u64;
    for (a, b) in copy_runs(&pages, &parts, from, to) {
        // SAFETY: the title's committed private memory and the twin, mapped,
        // at the same offset; `[a, b)` lies in `[t.start, t.end)`.
        unsafe { std::ptr::copy_nonoverlapping(a as *const u8, (t.mapped + (a - t.start)) as *mut u8, b - a) };
        copied += (b - a).div_ceil(4096) as u64;
    }
    STATS[S_PARTS].fetch_add(copied, Relaxed);
    STATS[S_COPY_US].fetch_add(copying.elapsed().as_micros() as u64, Relaxed);
    Some(now)
}

/// A step of ours copied `len` bytes into title memory at `at`: the same
/// bytes go into the twin now, if it has them.
pub(crate) fn wrote_through(at: usize, len: usize) {
    let Some(t) = of(at as u64, len as u64) else { return };
    // SAFETY: the title's memory just written and the twin at the same offset.
    unsafe { std::ptr::copy_nonoverlapping(at as *const u8, (t.mapped + (at - t.start)) as *mut u8, len) };
    STATS[S_THROUGH].fetch_add(len as u64, Relaxed);
}

/// `VICTORY_HEAP_TWIN_CHECK=<KB>`: after each sync of a submission, that
/// many KB of the twin compared with the title's bytes ([`check`]); `1`
/// means 64; unset or 0: no check.
pub(crate) fn check_kb() -> usize {
    static KB: OnceLock<usize> = OnceLock::new();
    *KB.get_or_init(|| match std::env::var("VICTORY_HEAP_TWIN_CHECK").ok().and_then(|v| v.trim().parse::<usize>().ok()) {
        Some(1) => 64,
        Some(kb) => kb.min(16 << 10),
        None => 0,
    })
}

/// Where the next [`check`] begins, bytes into the twin.
static CHECK_AT: AtomicUsize = AtomicUsize::new(0);

/// [`check_kb`]'s compare, with the sync lock held: the next window of
/// used chunks, 4 KiB part by part. A part that differs and whose page the
/// title wrote after the sync's asking (the kernel says so without being
/// reset, or the journal noted it since) is newer in the title; any other is
/// not explained.
fn check() {
    let Some(t) = TWIN.get() else { return };
    let started = std::time::Instant::now();
    let len = t.end - t.start;
    let budget = check_kb() << 10;
    let after = t.after.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let mut tmp = vec![0u8; 4096];
    let (mut checked, mut newer, mut other) = (0u64, 0u64, 0u64);
    let mut at = CHECK_AT.load(Relaxed) % len;
    let mut looked = 0;
    let mut said = 0;
    // (At most once round the twin, past chunks the card does not read.)
    let mut steps = len.div_ceil(4096);
    while looked < budget && steps > 0 {
        steps -= 1;
        let c = at / CHUNK;
        if !t.used[c].load(Relaxed) {
            at = ((c + 1) * CHUNK) % len;
            continue;
        }
        let part = 4096.min(t.end - (t.start + at));
        // SAFETY: the twin is mapped for good; `[at, at + part)` lies in it.
        unsafe { std::ptr::copy_nonoverlapping((t.mapped + at) as *const u8, tmp.as_mut_ptr(), part) };
        // SAFETY: the title's committed private memory.
        let title = unsafe { std::slice::from_raw_parts((t.start + at) as *const u8, part) };
        checked += 1;
        if tmp[..part] != *title {
            let address = t.start + at;
            let page = address / crate::watch::PAGE;
            if written_since_reset(address) || crate::watch::last_write(page) > after[c] {
                newer += 1;
            } else {
                other += 1;
                if said < 2 && NOT_EXPLAINED_SAID.fetch_add(1, Relaxed) < 16 {
                    said += 1;
                    let first = tmp[..part].iter().zip(title).position(|(a, b)| a != b).unwrap_or(0);
                    tracing::warn!(
                        address = format_args!("{:#x}", address + first),
                        "the heap twin differs from the title's bytes where no CPU write since is known: a shader wrote the twin, \
                         or a write was missed (VICTORY_HEAP_TWIN_CHECK)"
                    );
                }
            }
        }
        at = (at + part) % len;
        looked += part;
    }
    CHECK_AT.store(at, Relaxed);
    STATS[S_CHECKED].fetch_add(checked, Relaxed);
    STATS[S_DIFF_NEWER].fetch_add(newer, Relaxed);
    STATS[S_DIFF_OTHER].fetch_add(other, Relaxed);
    STATS[S_CHECK_US].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
}

static NOT_EXPLAINED_SAID: AtomicU64 = AtomicU64::new(0);

/// Whether the kernel's write watch says the 4 KiB part at `address` was
/// written since its last reset (asked without resetting it).
fn written_since_reset(address: usize) -> bool {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    let at = address & !4095;
    let mut found = [std::ptr::null_mut::<std::ffi::c_void>(); 1];
    let mut count = 1usize;
    let mut granularity = 0u32;
    // SAFETY: an answer buffer of one entry; private write-watched memory.
    let failed = unsafe { GetWriteWatch(0, at as *const _, 4096, found.as_mut_ptr(), &mut count, &mut granularity) } != 0;
    !failed && count > 0
}

/// For the frame-rate line.
pub(crate) fn log(frames: f64) {
    if !active() {
        return;
    }
    let s = STATS.each_ref().map(|s| s.swap(0, Relaxed) as f64 / frames);
    tracing::info!(
        "heap twin (VICTORY_HEAP_TWIN=1) per frame: {:.0} 4 KiB parts synced ({:.1} MB; each a title write the kernel's write watch \
         caught, a guard fault on view memory without port 1), {:.2} ms copying, {:.2} ms asking the write watch; submissions: \
         {:.1} syncs made ({:.2} ms on the submitting threads, {:.2} of it waiting for the lock), {:.1} left out (covered), {:.1} found \
         covered once waited for; ahead: {:.1} syncs, {:.2} ms; {:.1} askings refused; {:.1} KB written through by steps of ours",
        s[S_PARTS],
        s[S_PARTS] * 4096.0 / (1 << 20) as f64,
        s[S_COPY_US] / 1000.0,
        s[S_ASK_US] / 1000.0,
        s[S_SYNCS],
        s[S_SYNC_US] / 1000.0,
        s[S_LOCK_US] / 1000.0,
        s[S_COVERED],
        s[S_COVERED_LATE],
        s[S_AHEAD],
        s[S_AHEAD_US] / 1000.0,
        s[S_REFUSED],
        s[S_THROUGH] / 1024.0,
    );
    if check_kb() > 0 {
        tracing::info!(
            "heap twin check (VICTORY_HEAP_TWIN_CHECK={} KB) per frame: {:.0} parts of 4 KiB compared, {:.1} differ written since \
             (taken next sync), {:.2} differ NOT explained (shader wrote the twin, or a write missed), {:.2} ms",
            check_kb(),
            s[S_CHECKED],
            s[S_DIFF_NEWER],
            s[S_DIFF_OTHER],
            s[S_CHECK_US] / 1000.0,
        );
    }
}

/// A buffer over `size` bytes of `heap` from `offset`, which shaders may
/// read and write.
fn place_plain(device: &ID3D12Device, heap: &ID3D12Heap, offset: u64, size: u64) -> windows::core::Result<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut placed: Option<ID3D12Resource> = None;
    // SAFETY: plain creation in a live heap.
    unsafe { device.CreatePlacedResource(heap, offset, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut placed)? };
    placed.ok_or_else(windows::core::Error::empty)
}

/// A buffer over title memory `[at, end)` (64 KiB aligned) in the twin, for
/// the title memory from `start` (`crate::port::place_in`): the card reads
/// and writes the twin there.
pub(crate) fn place(device: &ID3D12Device, at: u64, end: u64, start: u64) -> windows::core::Result<crate::inplace::Placed> {
    let t = of(at, end - at).ok_or_else(windows::core::Error::empty)?;
    // (The card reads it from now on: its twin is kept up to date there.)
    note_used(at, end - at);
    let buffer = place_plain(device, &t.heap, at - t.start as u64, end - at)?;
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() } + (start - at);
    Ok(crate::inplace::Placed { buffer, heap: t.heap.clone(), gpu, bias: start - at, view: None, shared: false })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn joining_a_large_range_requires_one_prior_asking() {
        assert!(!can_join(&[41; PIECE]));
        let mut epochs = [41; PIECE + 1];
        assert!(can_join(&epochs));
        epochs[PIECE] = 42;
        assert!(!can_join(&epochs));
        epochs[PIECE] = 0;
        assert!(!can_join(&epochs));
    }

    #[test]
    fn off_unless_made() {
        // Nothing is made in a test: the twin is not there, and every hot
        // path's look says so.
        assert!(!active());
        assert!(!contains(0x1000_0000, 0x100));
        assert_eq!(stamp(), 0);
        assert_eq!(needed(&[]), 0);
        sync(0);
        ours(0, usize::MAX);
        assert!(!OURS.load(SeqCst));
        wrote_through(0x1000_0000, 16);
    }

    #[test]
    fn ranges_inside() {
        assert!(inside(0x1000, 0x3000, 0x1000, 0x2000));
        assert!(inside(0x1000, 0x3000, 0x2fff, 1));
        assert!(!inside(0x1000, 0x3000, 0x2fff, 2));
        assert!(!inside(0x1000, 0x3000, 0xfff, 1));
        // An end of 0: no twin.
        assert!(!inside(0, 0, 0, 0));
        // No wrap past the top.
        assert!(!inside(0x1000, u64::MAX, u64::MAX - 1, 4));
    }

    #[test]
    fn chunks_of_a_range() {
        let start = 0x1000_0000;
        assert_eq!(chunk_span(start, 8, start, 0), (0, 0));
        assert_eq!(chunk_span(start, 8, start, CHUNK), (0, 0));
        assert_eq!(chunk_span(start, 8, start, CHUNK + 1), (0, 1));
        assert_eq!(chunk_span(start, 8, start + CHUNK - 1, 2), (0, 1));
        // Cut to the last chunk (a twin whose end is not a whole chunk).
        assert_eq!(chunk_span(start, 2, start + CHUNK, 4 * CHUNK), (1, 1));
    }

    #[test]
    fn runs_of_used_chunks() {
        let used = [false, true, true, true, false, true, false, false, true, true];
        let at = |c: usize| used[c];
        assert_eq!(pieces(used.len(), at, None), vec![(1, 4), (5, 6), (8, 10)]);
        assert_eq!(pieces(used.len(), at, Some(2)), vec![(1, 3), (3, 4), (5, 6), (8, 10)]);
        assert!(pieces(4, |_| false, None).is_empty());
        assert_eq!(pieces(3, |_| true, Some(1)), vec![(0, 1), (1, 2), (2, 3)]);
    }

    #[test]
    fn askings_advance_only_where_answered() {
        let mut after = vec![3; 6];
        assert!(!advance(&mut after, &[(0, 2), (3, 5)], &[9, 0]));
        assert_eq!(after, vec![9, 9, 3, 3, 3, 3]);
        assert!(advance(&mut after, &[(2, 6)], &[11]));
        assert_eq!(after, vec![9, 9, 11, 11, 11, 11]);
    }

    #[test]
    fn written_parts_become_joined_copies() {
        let page = crate::watch::PAGE;
        let part = page / 16;
        // Page 2: parts 0, 1 and 15; page 3: part 0 (follows page 2's last).
        let runs = copy_runs(&[2, 3], &[0b1000_0000_0000_0011, 1], 0, usize::MAX);
        assert_eq!(runs, vec![(2 * page, 2 * page + 2 * part), (2 * page + 15 * part, 3 * page + part)]);
        // Cut to the asked range, and an empty cut left out.
        let runs = copy_runs(&[2], &[u16::MAX], 2 * page + part / 2, 2 * page + part);
        assert_eq!(runs, vec![(2 * page + part / 2, 2 * page + part)]);
        assert!(copy_runs(&[2], &[1], 3 * page, 4 * page).is_empty());
        assert!(copy_runs(&[2], &[0], 0, usize::MAX).is_empty());
    }

    #[test]
    fn a_sync_is_left_out_only_when_covered() {
        assert!(covered(false, 5, 5));
        assert!(covered(false, 5, 7));
        assert!(!covered(false, 5, 4));
        // A step of ours wrote: made.
        assert!(!covered(true, 5, 9));
        // Stamp unknown: made.
        assert!(!covered(false, 0, 9));
    }

    #[test]
    fn the_amd_guard_takes_rdna_one_to_three_only() {
        assert!(guarded_card(0x1002, "AMD Radeon RX 6700 XT"));
        assert!(guarded_card(0x1002, "AMD Radeon RX 7900 GRE"));
        assert!(guarded_card(0x1002, "AMD Radeon(TM) RX 5700"));
        assert!(guarded_card(0x1002, "Radeon RX 6950 XT"));
        assert!(!guarded_card(0x1002, "AMD Radeon RX 9070 XT"));
        assert!(!guarded_card(0x1002, "AMD Radeon RX 580 Series"));
        assert!(!guarded_card(0x1002, "AMD Radeon(TM) Graphics"));
        assert!(!guarded_card(0x10de, "NVIDIA GeForce RTX 5080"));
    }

    #[test]
    fn layouts_parse_and_check() {
        assert_eq!(parse_layout("b900000,b00000,42000"), Some(KNOWN));
        assert_eq!(parse_layout("0xb900000, 0xb00000, 0x42000"), Some(KNOWN));
        // Prefix not below the total, not whole 64 KiB pages, too many fields.
        assert_eq!(parse_layout("b00000,b00000,42000"), None);
        assert_eq!(parse_layout("b900001,b00000,42000"), None);
        assert_eq!(parse_layout("b900000,b00000,42000,1"), None);
        assert_eq!(parse_layout("nope"), None);
    }

    /// The check's peek: a write after a reset is seen, and the peek does
    /// not reset (a second peek still sees it).
    #[test]
    fn the_check_peeks_without_resetting() {
        use windows_sys::Win32::System::Memory::{GetWriteWatch, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        // SAFETY: a fresh private allocation of ours, released at the end.
        unsafe {
            let p = VirtualAlloc(std::ptr::null(), 64 << 10, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as *mut u8;
            assert!(!p.is_null());
            let mut found = [std::ptr::null_mut::<std::ffi::c_void>(); 16];
            let (mut count, mut g) = (16usize, 0u32);
            GetWriteWatch(1, p.cast(), 64 << 10, found.as_mut_ptr(), &mut count, &mut g);
            assert!(!written_since_reset(p as usize + 8192));
            p.add(8192 + 5).write_volatile(1);
            assert!(written_since_reset(p as usize + 8192));
            assert!(written_since_reset(p as usize + 8192));
            assert!(!written_since_reset(p as usize));
            VirtualFree(p.cast(), 0, MEM_RELEASE);
        }
    }
}
