//! The process's working set and the CPU sides of host copies in it.
//!
//! In game the process took ~4,600-5,200 page faults a frame
//! (`VICTORY_FAULT_COUNT=1`), and the refreshes compared title memory with
//! the CPU sides of copies at 2.3 GB/s. Nothing held those sides in memory:
//! plain memory (`crate::shadow::plain_sides`) and the write-back buffers
//! shared with the card can leave the working set, and each touch after
//! that is a fault (soft from the standby or modified list, hard from the
//! page file). Here, all off by default:
//!
//! - `VICTORY_FAULT_COUNT=2`: beside the count of `=1`, a breakdown on each
//!   frame-rate line ([`breakdown_line`]): working set, its limits, free
//!   memory, the faults our own handler took (`crate::watch::HANDLER`), and
//!   a sample of the pages of the CPU sides (by kind) and of the title
//!   memory they copy, asked of the kernel (`QueryWorkingSetEx`, which
//!   touches nothing): how many are in the working set, and where the
//!   others are.
//!   It also says, per frame, why our own copies failed
//!   (`crate::safecopy::note_failed`: by routine, read, write or guard page,
//!   and the handler's time on them), the slow ways `crate::host::copy_mapped`
//!   took after them (and their time, and `VirtualQuery`'s), the CPU sides
//!   made and let go, and with `VICTORY_SIDES_PREFAULT=1` the pages written
//!   ahead (`crate::shadow::sides_prefault`).
//! - `VICTORY_FAULT_COUNT=3`: all of `=2`, and the kernel's working-set
//!   watch (`InitializeProcessForWsWatch`, `GetWsChangesEx`, read by a thread
//!   of its own every few ms): each page fault that brought a page into the
//!   working set (not the ones our handler takes, which bring none), with the
//!   address and the code that faulted. Said per frame: by kind of address
//!   (CPU sides by kind, title memory in views, images, and what was "other":
//!   write-watched title memory, our views of title pages, read-back,
//!   upload, shared and card-mapped heaps of ours, other write-combined,
//!   mapped and private memory; each with its places and threads), by module of
//!   the code (and the places that fault most, as module + offset), and by
//!   thread (its name). The watch cannot be turned off once on.
//! - `VICTORY_WORKING_SET_MB=N`: a hard minimum working set of N MB, set at
//!   start (`SetProcessWorkingSetSizeEx`, `QUOTA_LIMITS_HARDWS_MIN_ENABLE`),
//!   at most half the PC's memory; success or failure logged.
//! - `VICTORY_LOCK_SIDES=1`: the CPU sides of host copies are locked in
//!   memory (`VirtualLock`) when made and unlocked when they go, up to
//!   `VICTORY_LOCK_SIDES_MB` (1024 unless set; within the minimum above,
//!   less a margin, when it is set, else a soft minimum is raised to hold
//!   them). What does not fit, or fails, is counted and left unlocked.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// The kernel's page.
const PAGE: u64 = 4096;
/// Room kept in a minimum working set beyond what is locked: the kernel
/// wants some for the process itself, and the rest of it still faults.
const MARGIN_MB: u64 = 64;
/// The default most locked (`VICTORY_LOCK_SIDES_MB`).
const LOCK_DEFAULT_MB: u64 = 1024;
/// Pages sampled at most per kind per line.
const SAMPLED: u64 = 4096;

/// What a CPU side of a host copy is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// Plain memory of the process (`VirtualAlloc`).
    Plain = 0,
    /// A buffer of its own, write-back, shared with the card.
    Shared = 1,
    /// A buffer placed in a block of the small pool (`crate::pool::small`;
    /// told by its size).
    Small = 2,
}

const KINDS: [(Kind, &str); 3] = [(Kind::Plain, "plain sides"), (Kind::Shared, "shared buffers"), (Kind::Small, "small pool")];

/// `VICTORY_*_MB`'s value: a whole number of MB above 0, else none.
fn parse_mb(value: Option<&str>) -> Option<u64> {
    value.and_then(|v| v.trim().parse::<u64>().ok()).filter(|&mb| mb > 0)
}

/// `VICTORY_LOCK_SIDES_MB`'s value: as [`parse_mb`], [`LOCK_DEFAULT_MB`]
/// when unset or not a number; `0` locks nothing.
fn lock_cap_mb(value: Option<&str>) -> u64 {
    match value.map(str::trim) {
        Some("0") => 0,
        v => parse_mb(v).unwrap_or(LOCK_DEFAULT_MB),
    }
}

/// The minimum asked, at most half of `total_mb` (the PC's memory; 0 when
/// unknown: as asked).
fn clamp_ws_mb(want_mb: u64, total_mb: u64) -> u64 {
    if total_mb == 0 { want_mb } else { want_mb.min(total_mb / 2) }
}

/// The bytes that may be locked: the cap, within a set minimum less
/// [`MARGIN_MB`].
fn lock_budget(cap_mb: u64, ws_min_mb: Option<u64>) -> u64 {
    let mb = match ws_min_mb {
        Some(min) => cap_mb.min(min.saturating_sub(MARGIN_MB)),
        None => cap_mb,
    };
    mb << 20
}

/// Takes `n` bytes of `cap` in `used`, if they fit.
fn reserve(used: &AtomicU64, cap: u64, n: u64) -> bool {
    used.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |u| u.checked_add(n).filter(|&t| t <= cap)).is_ok()
}

/// `len` bytes from `at`, in whole kernel pages.
fn page_span(at: usize, len: u64) -> u64 {
    let first = at as u64 / PAGE;
    let end = (at as u64 + len.max(1)).div_ceil(PAGE);
    (end - first) * PAGE
}

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// `VICTORY_FAULT_COUNT`: 0 off, 2 with the breakdown, 3 with it and the
/// working-set watch, else 1.
pub(crate) fn fault_mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| match env("VICTORY_FAULT_COUNT").as_deref().map(str::trim) {
        None | Some("0") => 0,
        Some("2") => 2,
        Some("3") => 3,
        Some(_) => 1,
    })
}

fn lock_sides() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_LOCK_SIDES"))
}

/// Whether sides are noted at all.
fn tracking() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| fault_mode() >= 2 || lock_sides() || crate::memline::on())
}

/// For the memory line (`VICTORY_MEM_LINE`): a sample of at most
/// `most` pages of the plain CPU sides; of them, how many are in the
/// working set, and how many of those hold zeros only (a side is a
/// full-size copy of its title buffer: pages the title never wrote still
/// take a page here once copied). Pages, pages in the working set, zero
/// pages among them, the sides' bytes. The sides are held (not let go)
/// while their pages are read; only pages in the working set are read,
/// so the sample brings none in.
pub(crate) fn plain_zero_sample(most: u64) -> [u64; 4] {
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let sides = SIDES.lock().unwrap_or_else(|e| e.into_inner());
    let ranges: Vec<(usize, u64)> = sides.iter().filter(|(_, s)| s.kind == Kind::Plain).map(|(&at, s)| (at, s.len)).collect();
    let bytes: u64 = ranges.iter().map(|r| r.1).sum();
    let pages: u64 = ranges.iter().map(|&(a, l)| page_span(a, l) / PAGE).sum();
    let picked = sample_pages(&ranges, pages.div_ceil(most.max(1)));
    let mut info: Vec<PSAPI_WORKING_SET_EX_INFORMATION> = picked
        .iter()
        .map(|&p| PSAPI_WORKING_SET_EX_INFORMATION { VirtualAddress: p as *mut _, ..Default::default() })
        .collect();
    if info.is_empty() {
        return [0, 0, 0, bytes];
    }
    let cb = (info.len() * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32;
    // SAFETY: our own process; the array of the given size. Nothing is touched.
    if unsafe { K32QueryWorkingSetEx(GetCurrentProcess(), info.as_mut_ptr().cast(), cb) } == 0 {
        return [0, 0, 0, bytes];
    }
    let (mut valid, mut zero) = (0u64, 0u64);
    for i in &info {
        // SAFETY: the plain flags of the union.
        if unsafe { i.VirtualAttributes.Flags } & 1 == 0 {
            continue;
        }
        valid += 1;
        let page = i.VirtualAddress as *const u64;
        // SAFETY: a page of a plain side, committed and alive while `sides`
        // is locked (a copy leaves the notes, `side_gone`, before its side is
        // freed); read as volatile words, as other threads may be writing it.
        let all_zero = (0..PAGE as usize / 8).all(|w| unsafe { page.add(w).read_volatile() } == 0);
        zero += u64::from(all_zero);
    }
    drop(sides);
    [info.len() as u64, valid, zero, bytes]
}

/// The PC's memory in MB, 0 if unknown.
fn total_mb() -> u64 {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut s = MEMORYSTATUSEX { dwLength: size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
    // SAFETY: a sized structure.
    if unsafe { GlobalMemoryStatusEx(&mut s) } == 0 { 0 } else { s.ullTotalPhys >> 20 }
}

/// The working set's limits: minimum, maximum, flags.
fn limits() -> Option<(usize, usize, u32)> {
    use windows_sys::Win32::System::Memory::GetProcessWorkingSetSizeEx;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let (mut min, mut max, mut flags) = (0usize, 0usize, 0u32);
    // SAFETY: our own process and plain outputs.
    (unsafe { GetProcessWorkingSetSizeEx(GetCurrentProcess(), &mut min, &mut max, &mut flags) } != 0).then_some((min, max, flags))
}

/// Sets the minimum to `min_mb`, hard or soft; the error code if refused.
fn set_minimum(min_mb: u64, hard: bool) -> Result<(), u32> {
    use windows_sys::Win32::Foundation::GetLastError;
    use windows_sys::Win32::System::Memory::{
        QUOTA_LIMITS_HARDWS_MAX_DISABLE, QUOTA_LIMITS_HARDWS_MIN_DISABLE, QUOTA_LIMITS_HARDWS_MIN_ENABLE, SetProcessWorkingSetSizeEx,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let min = usize::try_from(min_mb << 20).map_err(|_| 0u32)?;
    // The maximum must lie above; it is not enforced (`MAX_DISABLE`).
    let max = limits().map_or(0, |l| l.1).max(min + (512 << 20));
    let flags = QUOTA_LIMITS_HARDWS_MAX_DISABLE | if hard { QUOTA_LIMITS_HARDWS_MIN_ENABLE } else { QUOTA_LIMITS_HARDWS_MIN_DISABLE };
    // SAFETY: our own process.
    if unsafe { SetProcessWorkingSetSizeEx(GetCurrentProcess(), min, max, flags) } != 0 {
        Ok(())
    } else {
        // SAFETY: plain call.
        Err(unsafe { GetLastError() })
    }
}

/// The bytes sides may lock ([`lock_budget`]), set by [`start`].
static LOCK_CAP: AtomicU64 = AtomicU64::new(0);
/// Bytes locked now; sides locked, refused for the cap, failed to lock.
static LOCKED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Once, when the host is made (and before any side is locked): the
/// minimum of `VICTORY_WORKING_SET_MB`, and the room for locked sides.
pub(crate) fn start() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        if fault_mode() >= 3 {
            watch::start();
        }
        let total = total_mb();
        let asked = parse_mb(env("VICTORY_WORKING_SET_MB").as_deref());
        let mut min_set = None;
        if let Some(want) = asked {
            let mb = clamp_ws_mb(want, total);
            match set_minimum(mb, true) {
                Ok(()) => {
                    tracing::info!(
                        "working set: hard minimum of {mb} MB set (VICTORY_WORKING_SET_MB={want}; PC memory {total} MB; limits now {:?})",
                        limits().map(|(a, b, f)| (a >> 20, b >> 20, f))
                    );
                    min_set = Some(mb);
                }
                Err(code) => tracing::warn!(
                    "working set: could not set a hard minimum of {mb} MB (VICTORY_WORKING_SET_MB={want}): error {code} \
                     (1314: the privilege to raise the working set is missing; 1450: not enough memory free)"
                ),
            }
        }
        if !lock_sides() {
            return;
        }
        let cap_mb = lock_cap_mb(env("VICTORY_LOCK_SIDES_MB").as_deref());
        let mut budget = lock_budget(cap_mb, min_set);
        if min_set.is_none() && budget > 0 {
            // `VirtualLock` holds no more than the minimum allows: a soft
            // one is raised to hold what may be locked.
            let mb = clamp_ws_mb((budget >> 20) + MARGIN_MB, total);
            match set_minimum(mb, false) {
                Ok(()) => budget = lock_budget(cap_mb, Some(mb)),
                Err(code) => {
                    tracing::warn!("locked sides: could not raise the soft working-set minimum to {mb} MB: error {code}; locks will likely fail");
                }
            }
        }
        LOCK_CAP.store(budget, Ordering::Relaxed);
        tracing::info!("locked sides (VICTORY_LOCK_SIDES=1): up to {} MB of CPU sides of host copies locked in memory", budget >> 20);
    });
}

/// A side noted.
struct Side {
    len: u64,
    title: u64,
    kind: Kind,
    /// Bytes locked (whole pages), 0 if not.
    locked: u64,
}

static SIDES: Mutex<BTreeMap<usize, Side>> = Mutex::new(BTreeMap::new());

/// Sides noted since the start: made, their bytes, let go, their bytes.
static CHURN: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

thread_local! {
    /// The side `crate::shadow::cpu_side` made last on this thread, waiting
    /// for its copy ([`side_made`]).
    static PENDING: Cell<Option<(usize, Kind)>> = const { Cell::new(None) };
}

/// What a CPU mapping of a D3D12 buffer of ours is, for the working-set
/// watch's sorting of faulting addresses (`VICTORY_FAULT_COUNT=3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Heap {
    /// A read-back heap (`D3D12_HEAP_TYPE_READBACK`).
    ReadBack = 0,
    /// An upload heap (`D3D12_HEAP_TYPE_UPLOAD`), its own or a small pool's block.
    Upload = 1,
    /// A custom write-back heap in the PC's memory (shared buffers: the
    /// relay's fetch buffer, the small pool's shared blocks).
    Shared = 2,
    /// Card memory the CPU maps (`D3D12_HEAP_TYPE_GPU_UPLOAD`).
    Card = 3,
}

/// Whether the working-set watch is on (`VICTORY_FAULT_COUNT=3`): mapped
/// heaps are noted only then.
pub(crate) fn watching() -> bool {
    fault_mode() >= 3
}

/// `len` bytes at `data` are a CPU mapping of a buffer of kind `heap`
/// (noted only while [`watching`]; what a mapping that went leaves behind is
/// told from memory reused at its address by the allocation it lies in).
pub(crate) fn heap_mapped(data: *const u8, len: u64, heap: Heap) {
    if watching() && !data.is_null() && len > 0 {
        watch::heap_mapped(data as usize, len as usize, heap);
    }
}

/// Whether the small pool places a shared buffer of `size` bytes.
pub(crate) fn small_kind(size: u64) -> Kind {
    if crate::pool::small::places(size) { Kind::Small } else { Kind::Shared }
}

/// A CPU side made at `data`, of `kind`, for a copy about to be made.
pub(crate) fn side_pending(data: *mut u8, kind: Kind) {
    if tracking() {
        PENDING.with(|p| p.set(Some((data as usize, kind))));
    }
}

/// The copy of title memory `[title, title + len)` whose CPU side is at
/// `data` is made: noted if its side was ([`side_pending`]), and locked
/// with `VICTORY_LOCK_SIDES`.
pub(crate) fn side_made(data: *mut u8, len: u64, title: u64) {
    if !tracking() {
        return;
    }
    let at = data as usize;
    let Some((_, kind)) = PENDING.with(|p| p.take()).filter(|p| p.0 == at && at != 0) else {
        return;
    };
    CHURN[0].fetch_add(1, Ordering::Relaxed);
    CHURN[1].fetch_add(len, Ordering::Relaxed);
    let mut locked = 0;
    if lock_sides() {
        start();
        let span = page_span(at, len);
        if !reserve(&LOCKED[0], LOCK_CAP.load(Ordering::Relaxed), span) {
            LOCKED[2].fetch_add(1, Ordering::Relaxed);
        } else {
            use windows_sys::Win32::System::Memory::VirtualLock;
            // SAFETY: the side's own bytes, alive until `side_gone`.
            if unsafe { VirtualLock(data.cast(), len.max(1) as usize) } != 0 {
                locked = span;
                LOCKED[1].fetch_add(1, Ordering::Relaxed);
            } else {
                LOCKED[0].fetch_sub(span, Ordering::Relaxed);
                if LOCKED[3].fetch_add(1, Ordering::Relaxed) == 0 {
                    // SAFETY: plain call.
                    let code = unsafe { windows_sys::Win32::Foundation::GetLastError() };
                    tracing::warn!("locked sides: VirtualLock of {} KiB ({kind:?}) failed: error {code} (1453: past the working-set minimum); counted from here", len >> 10);
                }
            }
        }
    }
    SIDES.lock().unwrap_or_else(|e| e.into_inner()).insert(at, Side { len, title, kind, locked });
}

/// The copy whose CPU side is at `data` goes (before its side is freed).
pub(crate) fn side_gone(data: *mut u8) {
    if !tracking() {
        return;
    }
    let Some(side) = SIDES.lock().unwrap_or_else(|e| e.into_inner()).remove(&(data as usize)) else {
        return;
    };
    CHURN[2].fetch_add(1, Ordering::Relaxed);
    CHURN[3].fetch_add(side.len, Ordering::Relaxed);
    if side.locked != 0 {
        use windows_sys::Win32::System::Memory::VirtualUnlock;
        // SAFETY: locked by `side_made`, not freed yet.
        unsafe { VirtualUnlock(data.cast(), side.len.max(1) as usize) };
        LOCKED[0].fetch_sub(side.locked, Ordering::Relaxed);
    }
}

/// Of sampled pages: in the working set, locked there; out of it and on
/// the standby list (resident), on the modified list, in the page file,
/// nowhere yet (never touched, or the kernel does not say).
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
struct Sample {
    pages: u64,
    valid: u64,
    locked: u64,
    standby: u64,
    modified: u64,
    paged: u64,
    nowhere: u64,
}

impl Sample {
    /// Adds a page's `PSAPI_WORKING_SET_EX_BLOCK` flags. Valid: bit 0,
    /// Locked: bit 22. Not valid (the kernel's layout since Windows 10):
    /// Location bits 22-23 (1 resident, 2 page file), ModifiedList bit 27.
    fn add(&mut self, flags: usize) {
        self.pages += 1;
        if flags & 1 != 0 {
            self.valid += 1;
            if flags >> 22 & 1 != 0 {
                self.locked += 1;
            }
        } else if flags >> 27 & 1 != 0 {
            self.modified += 1;
        } else {
            match flags >> 22 & 3 {
                1 => self.standby += 1,
                2 => self.paged += 1,
                _ => self.nowhere += 1,
            }
        }
    }

    fn text(&self, name: &str, bytes: u64) -> String {
        let pct = |n: u64| if self.pages == 0 { 0.0 } else { n as f64 * 100.0 / self.pages as f64 };
        format!(
            "{name} ({:.0} MB, {} pages sampled): {:.1}% in the working set ({:.1}% locked), out of it {:.1}% standby, {:.1}% modified list, \
             {:.1}% page file, {:.1}% not there yet",
            bytes as f64 / 1e6,
            self.pages,
            pct(self.valid),
            pct(self.locked),
            pct(self.standby),
            pct(self.modified),
            pct(self.paged),
            pct(self.nowhere),
        )
    }
}

/// Addresses of every `stride`-th page of the ranges, counted across them.
fn sample_pages(ranges: &[(usize, u64)], stride: u64) -> Vec<usize> {
    let stride = stride.max(1);
    let mut out = Vec::new();
    let mut seen = 0u64;
    for &(at, len) in ranges {
        let first = at as u64 / PAGE;
        let n = page_span(at, len) / PAGE;
        let mut k = (stride - seen % stride) % stride;
        while k < n {
            out.push(((first + k) * PAGE) as usize);
            k += stride;
        }
        seen += n;
    }
    out
}

/// Asks the kernel about `pages`.
fn query(pages: &[usize]) -> Sample {
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut info: Vec<PSAPI_WORKING_SET_EX_INFORMATION> = pages
        .iter()
        .map(|&p| PSAPI_WORKING_SET_EX_INFORMATION { VirtualAddress: p as *mut _, ..Default::default() })
        .collect();
    let mut s = Sample::default();
    if info.is_empty() {
        return s;
    }
    let cb = (info.len() * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32;
    // SAFETY: our own process; the array of the given size. Nothing is touched.
    if unsafe { K32QueryWorkingSetEx(GetCurrentProcess(), info.as_mut_ptr().cast(), cb) } == 0 {
        return s;
    }
    for i in &info {
        // SAFETY: the plain flags of the union.
        s.add(unsafe { i.VirtualAttributes.Flags });
    }
    s
}

fn sampled(ranges: &[(usize, u64)]) -> (Sample, u64) {
    let pages: u64 = ranges.iter().map(|&(a, l)| page_span(a, l) / PAGE).sum();
    (query(&sample_pages(ranges, pages.div_ceil(SAMPLED))), ranges.iter().map(|r| r.1).sum())
}

/// With `VICTORY_FAULT_COUNT=2`: the breakdown, over `frames` frames.
pub(crate) fn breakdown_line(frames: f64) {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX};
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if fault_mode() < 2 || frames <= 0.0 {
        return;
    }
    if fault_mode() >= 3 {
        watch::start();
        watch::line(frames);
    }
    copies_line(frames);
    let mut c = PROCESS_MEMORY_COUNTERS_EX { cb: size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32, ..Default::default() };
    // SAFETY: our own process and a sized structure.
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut c).cast(), c.cb) } != 0;
    let mut m = MEMORYSTATUSEX { dwLength: size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
    // SAFETY: a sized structure.
    unsafe { GlobalMemoryStatusEx(&mut m) };
    static LAST_WS: AtomicU64 = AtomicU64::new(0);
    let ws = c.WorkingSetSize as u64;
    let last_ws = LAST_WS.swap(ws, Ordering::Relaxed);
    let (min, max, flags) = limits().unwrap_or_default();
    let h = crate::watch::handler_counts();
    static LAST_H: Mutex<[u64; 5]> = Mutex::new([0; 5]);
    let dh = {
        let mut last = LAST_H.lock().unwrap_or_else(|e| e.into_inner());
        let d = [0, 1, 2, 3, 4].map(|i| h[i].saturating_sub(last[i]) as f64 / frames);
        *last = h;
        d
    };
    if ok {
        tracing::info!(
            "working set (VICTORY_FAULT_COUNT=2): {} MB ({:+} MB since the last line, peak {} MB), private {} MB, limits {}-{} MB (flags {flags:#x}); \
             PC: {} MB free of {} MB ({}% in use), {} MB of commit free; our fault handler per frame: {:.0} faults, {:.0} guarded blocks opened, \
             {:.0} title writes stored, {:.0} our copies failed, {:.0} guard pages set again",
            ws >> 20,
            (ws as i64 - last_ws as i64) >> 20,
            c.PeakWorkingSetSize >> 20,
            c.PrivateUsage >> 20,
            min >> 20,
            max >> 20,
            m.ullAvailPhys >> 20,
            m.ullTotalPhys >> 20,
            m.dwMemoryLoad,
            m.ullAvailPageFile >> 20,
            dh[0],
            dh[1],
            dh[2],
            dh[3],
            dh[4],
        );
    }
    // The sample: snapshots of the ranges, then the kernel asked without the lock.
    let (mut by_kind, mut titles): ([Vec<(usize, u64)>; 3], Vec<(usize, u64)>) = Default::default();
    for (&at, side) in SIDES.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        by_kind[side.kind as usize].push((at, side.len));
        titles.push((side.title as usize, side.len));
    }
    let mut parts = Vec::new();
    for (kind, name) in KINDS {
        let ranges = &by_kind[kind as usize];
        if !ranges.is_empty() {
            let (s, bytes) = sampled(ranges);
            parts.push(s.text(name, bytes));
        }
    }
    if !titles.is_empty() {
        titles.sort_unstable();
        let (s, bytes) = sampled(&titles);
        parts.push(s.text("title memory they copy", bytes));
    }
    if lock_sides() {
        parts.push(format!(
            "locked: {:.0} MB of {} MB ({} sides locked, {} left over the cap, {} failed)",
            LOCKED[0].load(Ordering::Relaxed) as f64 / 1e6,
            LOCK_CAP.load(Ordering::Relaxed) >> 20,
            LOCKED[1].load(Ordering::Relaxed),
            LOCKED[2].load(Ordering::Relaxed),
            LOCKED[3].load(Ordering::Relaxed),
        ));
    }
    if !parts.is_empty() {
        tracing::info!("pages of host copies' CPU sides and title memory (VICTORY_FAULT_COUNT=2): {}", parts.join("; "));
    }
}

/// The counts [`copies_line`] says, flat: our copies' failures by routine and
/// kind and the handler's ns on them, `copy_mapped`'s slow ways, the sides
/// made and let go, the pages written ahead.
fn copies_counts() -> Vec<u64> {
    let (failed, ns) = crate::safecopy::failed_counts();
    let mut all: Vec<u64> = failed.iter().flatten().copied().collect();
    all.push(ns);
    all.extend(crate::host::fallback_counts());
    all.extend(CHURN.each_ref().map(|n| n.load(Ordering::Relaxed)));
    all.extend(crate::shadow::prefault_counts());
    all
}

/// With `VICTORY_FAULT_COUNT=2`: why our copies failed and what that cost,
/// the sides made and let go, the pages written ahead; per frame.
fn copies_line(frames: f64) {
    let now = copies_counts();
    static LAST: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    let d: Vec<f64> = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let d = now.iter().enumerate().map(|(i, &n)| n.saturating_sub(last.get(i).copied().unwrap_or(0)) as f64 / frames).collect();
        *last = now;
        d
    };
    let (routines, kinds) = (crate::safecopy::ROUTINES, crate::safecopy::KINDS);
    let failed = routines.len() * kinds.len();
    let mut by = Vec::new();
    for (r, name) in routines.iter().enumerate() {
        let row = &d[r * kinds.len()..(r + 1) * kinds.len()];
        if row.iter().any(|&n| n > 0.0) {
            let parts: Vec<String> = kinds.iter().zip(row).filter(|(_, n)| **n > 0.0).map(|(k, n)| format!("{n:.1} {k}")).collect();
            by.push(format!("{name}: {}", parts.join(", ")));
        }
    }
    let total: f64 = d[..failed].iter().sum();
    let f = &d[failed + 1..failed + 7];
    let c = &d[failed + 7..failed + 11];
    let p = &d[failed + 11..failed + 15];
    let mut line = format!(
        "our copies per frame (VICTORY_FAULT_COUNT=2): {total:.1} failed ({}), {:.0} us of the fault handler on them; \
         copy_mapped's slow way after a failed copy: {:.1} reads of title memory in {:.2} ms, {:.1} writes into it in {:.2} ms, \
         {:.1} VirtualQuery in {:.2} ms; CPU sides made {:.1} ({:.1} MB), let go {:.1} ({:.1} MB)",
        if by.is_empty() { "none".to_string() } else { by.join("; ") },
        d[failed] / 1e3,
        f[0],
        f[2] / 1e6,
        f[1],
        f[3] / 1e6,
        f[4],
        f[5] / 1e6,
        c[0],
        c[1] / 1e6,
        c[2],
        c[3] / 1e6,
    );
    if crate::shadow::sides_prefault() {
        line += &format!(
            "; pages of plain sides written ahead (VICTORY_SIDES_PREFAULT=1): {:.0} given to the thread, {:.0} written in {:.2} ms, {:.0} left out (queue full)",
            p[0],
            p[1],
            p[2] / 1e6,
            p[3]
        );
    }
    tracing::info!("{line}");
}

/// `VICTORY_FAULT_COUNT=3`: the kernel's working-set watch, read on a thread
/// of its own, the faults it reports sorted out here.
mod watch {
    use super::{Heap, Kind, SIDES};
    use std::collections::{BTreeMap, HashMap};
    use std::sync::{Mutex, OnceLock};
    use windows_sys::Win32::System::ProcessStatus::PSAPI_WS_WATCH_INFORMATION_EX;

    /// Kinds of faulting address: the sides' kinds, title memory in views,
    /// an image (code or data of a module), and from [`FIRST_OTHER`] on what
    /// the line called "other" before, told apart by the kernel's record of
    /// the allocation ([`region`]) and our own of mapped heaps:
    /// - title memory the kernel write-watches (private, `MEM_WRITE_WATCH`:
    ///   each asking of its written pages resets them, and the next write to
    ///   each page faults again, read or not);
    /// - our own views of the title's pages (`crate::inplace::beside`, where
    ///   landings write title views);
    /// - mapped heaps of ours: read-back, upload, shared (custom write-back),
    ///   card memory mapped ([`Heap`]);
    /// - other write-combined memory, other mapped memory (views of sections,
    ///   files), other private memory (our own heaps and allocations), and
    ///   what the kernel could not say.
    const VA_NAMES: [&str; 15] = [
        "plain sides",
        "shared buffers",
        "small pool",
        "title memory in views",
        "images",
        "title memory write-watched",
        "our views of title pages",
        "read-back heaps",
        "upload heaps",
        "shared heaps",
        "card memory mapped",
        "other write-combined",
        "other mapped",
        "other private",
        "unknown",
    ];
    const TITLE: usize = 3;
    const IMAGE: usize = 4;
    const FIRST_OTHER: usize = 5;
    const WATCHED: usize = 5;
    const OURS: usize = 6;
    /// The first of the heaps, in [`Heap`]'s order.
    const HEAPS: usize = 7;
    const WRITE_COMBINED: usize = 11;
    const MAPPED: usize = 12;
    const PRIVATE: usize = 13;
    const UNKNOWN: usize = 14;

    #[derive(Default)]
    struct Seen {
        faults: u64,
        lost: u64,
        by_va: [u64; VA_NAMES.len()],
        /// Faulting code by place, and by thread.
        by_pc: HashMap<usize, u64>,
        by_thread: HashMap<usize, u64>,
        /// Of the faults at "other" addresses (from [`FIRST_OTHER`] on), by
        /// code place; and by kind of address and code place.
        other_pc: HashMap<usize, u64>,
        kind_pc: HashMap<(usize, usize), u64>,
        /// Of those, by kind of address and thread.
        kind_thread: HashMap<(usize, usize), u64>,
    }

    static SEEN: Mutex<Option<Seen>> = Mutex::new(None);

    /// Mapped heaps of ours by first byte: bytes, kind, and the base of the
    /// allocation the mapping lay in when noted (a mapping whose allocation
    /// is no longer there is not taken).
    static HEAPS_MAPPED: Mutex<BTreeMap<usize, (usize, Heap, usize)>> = Mutex::new(BTreeMap::new());

    /// What the kernel says of the memory at an address: the base of its
    /// allocation, `MEM_PRIVATE`/`MEM_MAPPED`/`MEM_IMAGE`, the protection,
    /// and whether the allocation is write-watched.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(super) struct Region {
        pub(super) base: usize,
        pub(super) kind: u32,
        pub(super) protect: u32,
        /// Whether the kernel write-watches the allocation (`MEM_WRITE_WATCH`).
        pub(super) watched: bool,
    }

    /// [`Region`] of the memory at `at`; `None` if not committed. Whether it
    /// is write-watched is asked of `GetWriteWatch` for its page, without the
    /// flag that resets: it changes nothing, and fails for memory not watched.
    pub(super) fn region(at: usize) -> Option<Region> {
        use windows_sys::Win32::System::Memory::{GetWriteWatch, MEM_COMMIT, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, VirtualQuery};
        let mut m: MEMORY_BASIC_INFORMATION = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: a valid out pointer of the right size.
        if unsafe { VirtualQuery(at as *const _, &mut m, size_of_val(&m)) } == 0 || m.State != MEM_COMMIT {
            return None;
        }
        let watched = m.Type == MEM_PRIVATE && {
            let (mut found, mut count, mut granularity) = ([0usize; 1], 1usize, 0u32);
            // SAFETY: our own memory; out arrays of the sizes given.
            unsafe { GetWriteWatch(0, (at & !0xfff) as *const _, 4096, found.as_mut_ptr().cast(), &mut count, &mut granularity) == 0 }
        };
        Some(Region { base: m.AllocationBase as usize, kind: m.Type, protect: m.Protect, watched })
    }

    /// The kind ([`VA_NAMES`]) of an address that is no side, title view or
    /// image: `ours` whether it is in our own view of title pages, `heap` the
    /// mapped heap of ours noted there (with the allocation it lay in), and
    /// what the kernel says of it.
    pub(super) fn other_kind(ours: bool, heap: Option<(Heap, usize)>, region: Option<Region>) -> usize {
        use windows_sys::Win32::System::Memory::{MEM_MAPPED, PAGE_WRITECOMBINE};
        if ours {
            return OURS;
        }
        let Some(r) = region else {
            return UNKNOWN;
        };
        if let Some((heap, base)) = heap
            && base == r.base
        {
            return HEAPS + heap as usize;
        }
        if r.watched {
            WATCHED
        } else if r.protect & PAGE_WRITECOMBINE != 0 {
            WRITE_COMBINED
        } else if r.kind == MEM_MAPPED {
            MAPPED
        } else {
            PRIVATE
        }
    }

    /// See [`super::heap_mapped`].
    pub(super) fn heap_mapped(at: usize, len: usize, heap: Heap) {
        let base = region(at).map_or(0, |r| r.base);
        let mut all = HEAPS_MAPPED.lock().unwrap_or_else(|e| e.into_inner());
        // What was noted over these bytes before is gone (the notes do not
        // overlap: only the last one before `at` can reach into them).
        let before = all.range(..at).next_back().filter(|&(&from, &(n, _, _))| from + n > at).map(|(&from, _)| from);
        let gone: Vec<usize> = before.into_iter().chain(all.range(at..at.saturating_add(len)).map(|(&from, _)| from)).collect();
        for from in gone {
            all.remove(&from);
        }
        all.insert(at, (len, heap, base));
    }

    /// The mapped heap noted at `at`, with the base of its allocation then.
    fn heap_at(all: &BTreeMap<usize, (usize, Heap, usize)>, at: usize) -> Option<(Heap, usize)> {
        let (&from, &(len, heap, base)) = all.range(..=at).next_back()?;
        (at < from + len).then_some((heap, base))
    }

    /// The modules: (first byte, past the last, name), by address.
    static MODULES: Mutex<Vec<(usize, usize, String)>> = Mutex::new(Vec::new());

    fn load_modules() {
        use windows_sys::Win32::Foundation::HMODULE;
        use windows_sys::Win32::System::ProcessStatus::{K32EnumProcessModules, K32GetModuleBaseNameW, K32GetModuleInformation, MODULEINFO};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut handles: Vec<HMODULE> = vec![std::ptr::null_mut(); 1024];
        let mut needed = 0u32;
        // SAFETY: our own process; the array of the size given.
        let ok = unsafe {
            K32EnumProcessModules(GetCurrentProcess(), handles.as_mut_ptr(), (handles.len() * size_of::<HMODULE>()) as u32, &mut needed)
        };
        if ok == 0 {
            return;
        }
        handles.truncate((needed as usize / size_of::<HMODULE>()).min(handles.len()));
        let mut out = Vec::with_capacity(handles.len());
        for h in handles {
            let mut info: MODULEINFO = unsafe { std::mem::zeroed() };
            let mut name = [0u16; 260];
            // SAFETY: a module of our own process; sized outputs.
            let (got, len) = unsafe {
                (
                    K32GetModuleInformation(GetCurrentProcess(), h, &mut info, size_of::<MODULEINFO>() as u32),
                    K32GetModuleBaseNameW(GetCurrentProcess(), h, name.as_mut_ptr(), name.len() as u32),
                )
            };
            if got != 0 {
                let base = info.lpBaseOfDll as usize;
                out.push((base, base + info.SizeOfImage as usize, String::from_utf16_lossy(&name[..len as usize])));
            }
        }
        out.sort_unstable_by_key(|m| m.0);
        *MODULES.lock().unwrap_or_else(|e| e.into_inner()) = out;
    }

    /// The module holding `at`, as (index into `modules`).
    fn module_of(modules: &[(usize, usize, String)], at: usize) -> Option<usize> {
        let i = modules.partition_point(|m| m.0 <= at).checked_sub(1)?;
        (at < modules[i].1).then_some(i)
    }

    /// `at` as module + offset, "kernel" for the kernel's code, "no module"
    /// (the title's code, code made at run time) for the rest.
    fn place(modules: &[(usize, usize, String)], at: usize) -> String {
        if at >= 1 << 47 {
            return "kernel".into();
        }
        match module_of(modules, at) {
            Some(i) => format!("{}+{:#x}", modules[i].2, at - modules[i].0),
            None => format!("no module {at:#x}"),
        }
    }

    fn module_name(modules: &[(usize, usize, String)], at: usize) -> String {
        if at >= 1 << 47 {
            return "kernel".into();
        }
        module_of(modules, at).map_or_else(|| "no module (title code, code made at run time)".into(), |i| modules[i].2.clone())
    }

    /// A thread's name (`GetThreadDescription`), or its id.
    fn thread_name(id: usize) -> String {
        use windows_sys::Win32::Foundation::{CloseHandle, LocalFree};
        use windows_sys::Win32::System::Threading::{GetThreadDescription, OpenThread, THREAD_QUERY_LIMITED_INFORMATION};
        // SAFETY: a handle of our own, closed below.
        let h = unsafe { OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, id as u32) };
        if h.is_null() {
            return format!("thread {id} (gone)");
        }
        let mut text: windows_sys::core::PWSTR = std::ptr::null_mut();
        // SAFETY: the handle; the text is the system's, freed below.
        let name = unsafe {
            let ok = GetThreadDescription(h, &mut text) >= 0 && !text.is_null();
            let mut name = String::new();
            if ok {
                let len = (0..).take_while(|&i| *text.add(i) != 0).count();
                name = String::from_utf16_lossy(std::slice::from_raw_parts(text, len));
                LocalFree(text.cast());
            }
            CloseHandle(h);
            name
        };
        if name.is_empty() { format!("thread {id}") } else { format!("{name} ({id})") }
    }

    /// Sorts out a batch of faults (address, code, thread).
    fn note(batch: &[PSAPI_WS_WATCH_INFORMATION_EX], lost: u64) {
        let vas: Vec<usize> = batch.iter().map(|e| e.BasicInfo.FaultingVa as usize & !0xfff).collect();
        let mut kinds: Vec<usize> = vec![usize::MAX; vas.len()];
        {
            let sides = SIDES.lock().unwrap_or_else(|e| e.into_inner());
            for (k, &va) in kinds.iter_mut().zip(&vas) {
                if let Some((&at, side)) = sides.range(..=va).next_back()
                    && va < at + side.len as usize
                {
                    *k = match side.kind {
                        Kind::Plain => 0,
                        Kind::Shared => 1,
                        Kind::Small => 2,
                    };
                }
            }
        }
        let rest: Vec<usize> = kinds.iter().zip(&vas).filter(|(k, _)| **k == usize::MAX).map(|(_, &va)| va).collect();
        let shown = crate::inplace::shown_each(&rest);
        let modules = MODULES.lock().unwrap_or_else(|e| e.into_inner());
        let mut shown = shown.into_iter();
        for (k, &va) in kinds.iter_mut().zip(&vas) {
            if *k == usize::MAX {
                *k = if shown.next().unwrap_or(false) {
                    TITLE
                } else if module_of(&modules, va).is_some() {
                    IMAGE
                } else {
                    usize::MAX
                };
            }
        }
        drop(modules);
        // The rest, told apart (the kernel asked once per 64 KiB block of a
        // batch: the title's allocations are made of whole such blocks).
        let rest: Vec<usize> = kinds.iter().zip(&vas).filter(|(k, _)| **k == usize::MAX).map(|(_, &va)| va).collect();
        if !rest.is_empty() {
            let ours = crate::inplace::ours_each(&rest);
            let heaps: Vec<Option<(Heap, usize)>> = {
                let all = HEAPS_MAPPED.lock().unwrap_or_else(|e| e.into_inner());
                rest.iter().map(|&va| if all.is_empty() { None } else { heap_at(&all, va) }).collect()
            };
            let mut regions: HashMap<usize, Option<Region>> = HashMap::new();
            let mut told = rest.iter().zip(ours).zip(heaps).map(|((&va, ours), heap)| {
                let region = if ours { None } else { *regions.entry(va >> 16).or_insert_with(|| region(va)) };
                other_kind(ours, heap, region)
            });
            for k in kinds.iter_mut().filter(|k| **k == usize::MAX) {
                *k = told.next().unwrap_or(UNKNOWN);
            }
        }
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let seen = seen.get_or_insert_with(Seen::default);
        seen.faults += batch.len() as u64;
        seen.lost += lost;
        for (e, &k) in batch.iter().zip(&kinds) {
            seen.by_va[k] += 1;
            let pc = e.BasicInfo.FaultingPc as usize;
            *seen.by_pc.entry(pc).or_default() += 1;
            *seen.by_thread.entry(e.FaultingThreadId).or_default() += 1;
            if k >= FIRST_OTHER {
                *seen.other_pc.entry(pc).or_default() += 1;
                *seen.kind_pc.entry((k, pc)).or_default() += 1;
                *seen.kind_thread.entry((k, e.FaultingThreadId)).or_default() += 1;
            }
        }
    }

    /// Starts the watch and its thread, once; said if refused.
    pub(super) fn start() {
        static ONCE: OnceLock<()> = OnceLock::new();
        ONCE.get_or_init(|| {
            use windows_sys::Win32::System::ProcessStatus::K32InitializeProcessForWsWatch;
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
            // SAFETY: our own process.
            if unsafe { K32InitializeProcessForWsWatch(GetCurrentProcess()) } == 0 {
                // SAFETY: plain call.
                let code = unsafe { windows_sys::Win32::Foundation::GetLastError() };
                tracing::warn!("working-set watch (VICTORY_FAULT_COUNT=3) refused: error {code}");
                return;
            }
            load_modules();
            let spawned = std::thread::Builder::new().name("victory fault watch".into()).spawn(poll);
            match spawned {
                Ok(_) => tracing::info!("working-set watch on (VICTORY_FAULT_COUNT=3): page faults that bring a page in are sorted out on each frame-rate line"),
                Err(e) => tracing::warn!("working-set watch: no thread ({e})"),
            }
        });
    }

    /// Reads the watch every few ms, for good.
    fn poll() {
        use windows_sys::Win32::Foundation::{ERROR_INSUFFICIENT_BUFFER, ERROR_NO_MORE_ITEMS, GetLastError};
        use windows_sys::Win32::System::ProcessStatus::K32GetWsChangesEx;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut buf: Vec<PSAPI_WS_WATCH_INFORMATION_EX> = vec![PSAPI_WS_WATCH_INFORMATION_EX::default(); 1 << 14];
        let mut last_modules = std::time::Instant::now();
        loop {
            std::thread::sleep(std::time::Duration::from_millis(4));
            if last_modules.elapsed().as_secs() >= 5 {
                load_modules();
                last_modules = std::time::Instant::now();
            }
            let mut cb = (buf.len() * size_of::<PSAPI_WS_WATCH_INFORMATION_EX>()) as u32;
            // SAFETY: our own process; the buffer of `cb` bytes.
            let ok = unsafe { K32GetWsChangesEx(GetCurrentProcess(), buf.as_mut_ptr(), &mut cb) } != 0;
            if !ok {
                // SAFETY: plain call.
                match unsafe { GetLastError() } {
                    ERROR_NO_MORE_ITEMS => {}
                    ERROR_INSUFFICIENT_BUFFER => {
                        // (What did not fit is lost: room for next time.)
                        let want = (cb as usize / size_of::<PSAPI_WS_WATCH_INFORMATION_EX>()).clamp(buf.len() * 2, 1 << 20);
                        buf.resize(want, PSAPI_WS_WATCH_INFORMATION_EX::default());
                    }
                    _ => {}
                }
                continue;
            }
            // The list ends with an entry of no code address; its address
            // field, if not 0, is how many the kernel lost.
            let n = buf.iter().position(|e| e.BasicInfo.FaultingPc.is_null()).unwrap_or(buf.len());
            let lost = buf.get(n).map_or(0, |e| e.BasicInfo.FaultingVa as u64);
            note(&buf[..n], lost);
        }
    }

    /// The watch's line, over `frames` frames.
    pub(super) fn line(frames: f64) {
        let Some(seen) = SEEN.lock().unwrap_or_else(|e| e.into_inner()).take() else {
            return;
        };
        let modules = MODULES.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let per = |n: u64| n as f64 / frames;
        let top = |map: &HashMap<usize, u64>, n: usize| {
            let mut v: Vec<(usize, u64)> = map.iter().map(|(&k, &c)| (k, c)).collect();
            v.sort_unstable_by(|a, b| b.1.cmp(&a.1));
            v.truncate(n);
            v
        };
        let mut by_module: HashMap<String, u64> = HashMap::new();
        for (&pc, &c) in &seen.by_pc {
            *by_module.entry(module_name(&modules, pc)).or_default() += c;
        }
        let mut modules_sorted: Vec<(String, u64)> = by_module.into_iter().collect();
        modules_sorted.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        modules_sorted.truncate(6);
        let va: Vec<String> = VA_NAMES.iter().zip(seen.by_va).map(|(name, n)| format!("{name} {:.0}", per(n))).collect();
        let fmt_places = |v: Vec<(usize, u64)>| v.into_iter().map(|(pc, c)| format!("{} {:.0}", place(&modules, pc), per(c))).collect::<Vec<_>>().join(", ");
        tracing::info!(
            "page faults that brought a page in, per frame (VICTORY_FAULT_COUNT=3, working-set watch): {:.0} ({:.0} lost by the kernel); \
             by address: {}; by code: {}; most faulting places: {}; of the \"other\" addresses, by place: {}; by thread: {}",
            per(seen.faults),
            per(seen.lost),
            va.join(", "),
            modules_sorted.iter().map(|(m, c)| format!("{m} {:.0}", per(*c))).collect::<Vec<_>>().join(", "),
            fmt_places(top(&seen.by_pc, 8)),
            fmt_places(top(&seen.other_pc, 6)),
            top(&seen.by_thread, 6).into_iter().map(|(id, c)| format!("{} {:.0}", thread_name(id), per(c))).collect::<Vec<_>>().join(", "),
        );
        // Each kind of "other" address that faulted: where, and on which threads.
        let mut kinds: Vec<String> = Vec::new();
        for k in FIRST_OTHER..VA_NAMES.len() {
            if seen.by_va[k] == 0 {
                continue;
            }
            let of = |map: &HashMap<(usize, usize), u64>| -> HashMap<usize, u64> {
                map.iter().filter(|((kind, _), _)| *kind == k).map(|(&(_, at), &c)| (at, c)).collect()
            };
            let threads = top(&of(&seen.kind_thread), 3).into_iter().map(|(id, c)| format!("{} {:.0}", thread_name(id), per(c))).collect::<Vec<_>>();
            kinds.push(format!("{} {:.0} (at {}; on {})", VA_NAMES[k], per(seen.by_va[k]), fmt_places(top(&of(&seen.kind_pc), 3)), threads.join(", ")));
        }
        if !kinds.is_empty() {
            tracing::info!("page faults that brought a page in at \"other\" addresses, per frame, by kind (VICTORY_FAULT_COUNT=3): {}", kinds.join("; "));
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn places_are_found_in_modules() {
            let modules = vec![(0x1000, 0x2000, "a.dll".to_string()), (0x5000, 0x9000, "b.exe".to_string())];
            assert_eq!(module_of(&modules, 0x1000), Some(0));
            assert_eq!(module_of(&modules, 0x1fff), Some(0));
            assert_eq!(module_of(&modules, 0x2000), None);
            assert_eq!(module_of(&modules, 0x500), None);
            assert_eq!(module_of(&modules, 0x8000), Some(1));
            assert_eq!(place(&modules, 0x5010), "b.exe+0x10");
            assert_eq!(place(&modules, 0xffff_8000_0000_0000), "kernel");
        }

        /// The watch, on our own process: a fresh page written is reported
        /// with its address.
        #[test]
        fn the_watch_sees_a_fresh_page() {
            use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
            use windows_sys::Win32::System::ProcessStatus::{K32GetWsChangesEx, K32InitializeProcessForWsWatch};
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
            // SAFETY: our own process and allocation; sized buffers.
            unsafe {
                if K32InitializeProcessForWsWatch(GetCurrentProcess()) == 0 {
                    return;
                }
                let mut buf = vec![PSAPI_WS_WATCH_INFORMATION_EX::default(); 1 << 16];
                let mut cb = (buf.len() * size_of::<PSAPI_WS_WATCH_INFORMATION_EX>()) as u32;
                K32GetWsChangesEx(GetCurrentProcess(), buf.as_mut_ptr(), &mut cb);
                let p = VirtualAlloc(std::ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as *mut u8;
                assert!(!p.is_null());
                p.write_volatile(1);
                let mut cb = (buf.len() * size_of::<PSAPI_WS_WATCH_INFORMATION_EX>()) as u32;
                let ok = K32GetWsChangesEx(GetCurrentProcess(), buf.as_mut_ptr(), &mut cb) != 0;
                let n = buf.iter().position(|e| e.BasicInfo.FaultingPc.is_null()).unwrap_or(0);
                let seen = ok && buf[..n].iter().any(|e| e.BasicInfo.FaultingVa as usize & !0xfff == p as usize);
                VirtualFree(p.cast(), 0, MEM_RELEASE);
                assert!(seen, "the fresh page's fault was not reported");
            }
        }

        /// The kinds of "other" address: write-watched private memory (the
        /// title's), plain private memory, a view of a section, a mapped heap
        /// noted where its allocation still is, and one whose allocation went.
        #[test]
        fn other_addresses_are_told_apart() {
            use windows_sys::Win32::System::Memory::{
                CreateFileMappingW, FILE_MAP_WRITE, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
                PAGE_READWRITE, UnmapViewOfFile, VirtualAlloc, VirtualFree,
            };
            const MEM_WRITE_WATCH: u32 = 0x20_0000;
            const N: usize = 16 << 12;
            let kind_of = |at: usize, heap: Option<(Heap, usize)>| other_kind(false, heap, region(at));
            // SAFETY: our own allocations, freed below.
            unsafe {
                let watched = VirtualAlloc(std::ptr::null(), N, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as usize;
                let plain = VirtualAlloc(std::ptr::null(), N, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
                let section = CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, N as u32, std::ptr::null());
                assert!(watched != 0 && plain != 0 && !section.is_null());
                let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, N).Value as usize;
                assert_ne!(view, 0);
                assert_eq!(VA_NAMES[kind_of(watched + 4096, None)], "title memory write-watched");
                assert_eq!(VA_NAMES[kind_of(plain + 4096, None)], "other private");
                assert_eq!(VA_NAMES[kind_of(view + 4096, None)], "other mapped");
                assert_eq!(VA_NAMES[other_kind(true, None, None)], "our views of title pages");
                assert_eq!(VA_NAMES[kind_of(plain, Some((Heap::ReadBack, plain)))], "read-back heaps");
                assert_eq!(VA_NAMES[kind_of(plain, Some((Heap::Upload, plain)))], "upload heaps");
                // Noted in an allocation that is not the one there now.
                assert_eq!(VA_NAMES[kind_of(plain, Some((Heap::Shared, watched)))], "other private");
                // Through the record of mapped heaps.
                heap_mapped(plain + 8192, 4096, Heap::Card);
                let noted = heap_at(&HEAPS_MAPPED.lock().unwrap(), plain + 8192 + 100);
                assert_eq!(VA_NAMES[kind_of(plain + 8192, noted)], "card memory mapped");
                assert_eq!(heap_at(&HEAPS_MAPPED.lock().unwrap(), plain + 4096), None);
                heap_mapped(plain + 4096, 8192, Heap::Shared);
                assert_eq!(heap_at(&HEAPS_MAPPED.lock().unwrap(), plain + 8192), Some((Heap::Shared, plain)));
                assert_eq!(VA_NAMES[other_kind(false, None, None)], "unknown");
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view as *mut _ });
                windows_sys::Win32::Foundation::CloseHandle(section);
                VirtualFree(watched as *mut _, 0, MEM_RELEASE);
                VirtualFree(plain as *mut _, 0, MEM_RELEASE);
                HEAPS_MAPPED.lock().unwrap().clear();
            }
        }

        /// Which accesses the watch reports (ignored: a measurement, run alone
        /// with `--ignored --nocapture`): each kind of memory the landings
        /// write, its pages all there, read once and then written once.
        #[test]
        #[ignore]
        fn which_accesses_the_watch_reports() {
            use windows_sys::Win32::System::Memory::{
                CreateFileMappingW, FILE_MAP_WRITE, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_MAPPED_VIEW_ADDRESS,
                MapViewOfFile, PAGE_READONLY, PAGE_READWRITE, ResetWriteWatch, SEC_RESERVE, UnmapViewOfFile, VirtualAlloc, VirtualFree,
                VirtualProtect, VirtualUnlock,
            };
            use windows_sys::Win32::System::ProcessStatus::{K32GetWsChangesEx, K32InitializeProcessForWsWatch};
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
            const N: usize = 256;
            const MEM_WRITE_WATCH: u32 = 0x20_0000;
            const P: usize = 4096;
            let mut buf = vec![PSAPI_WS_WATCH_INFORMATION_EX::default(); 1 << 16];
            // Reports since the last call that fall in `[at, at + N pages)`, and lost.
            let mut drain = |at: usize| -> (usize, u64) {
                let mut cb = (buf.len() * size_of::<PSAPI_WS_WATCH_INFORMATION_EX>()) as u32;
                // SAFETY: our own process; the buffer of `cb` bytes.
                let ok = unsafe { K32GetWsChangesEx(GetCurrentProcess(), buf.as_mut_ptr(), &mut cb) } != 0;
                if !ok {
                    return (0, 0);
                }
                let n = buf.iter().position(|e| e.BasicInfo.FaultingPc.is_null()).unwrap_or(buf.len());
                let lost = buf.get(n).map_or(0, |e| e.BasicInfo.FaultingVa as u64);
                (buf[..n].iter().filter(|e| (at..at + N * P).contains(&(e.BasicInfo.FaultingVa as usize))).count(), lost)
            };
            // SAFETY: our own memory throughout.
            unsafe {
                if K32InitializeProcessForWsWatch(GetCurrentProcess()) == 0 {
                    return;
                }
                let pass = |at: usize, write: bool| {
                    for k in 0..N {
                        let p = (at + k * P) as *mut u32;
                        if write { p.write_volatile(p.read_volatile().wrapping_add(1)) } else { std::hint::black_box(p.read_volatile()); }
                    }
                };
                let report = |what: &str, at: usize, drain: &mut dyn FnMut(usize) -> (usize, u64)| {
                    drain(at);
                    pass(at, false);
                    let r = drain(at);
                    pass(at, true);
                    let w = drain(at);
                    pass(at, false);
                    pass(at, true);
                    let again = drain(at);
                    println!("{what}: {N} pages read {} (lost {}), then written {} (lost {}), both again {}", r.0, r.1, w.0, w.1, again.0);
                };
                let mut old = 0;
                // Private memory, written-watched, its watch reset (a refresh's asking).
                let a = VirtualAlloc(std::ptr::null(), N * P, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as usize;
                pass(a, true);
                report("private, plain", a, &mut drain);
                ResetWriteWatch(a as *const _, N * P);
                report("private, write watch reset", a, &mut drain);
                VirtualProtect(a as *const _, N * P, PAGE_READONLY, &mut old);
                VirtualProtect(a as *const _, N * P, PAGE_READWRITE, &mut old);
                report("private, made read-only and writable again", a, &mut drain);
                VirtualUnlock(a as *const _, N * P);
                report("private, out of the working set", a, &mut drain);
                VirtualFree(a as *mut _, 0, MEM_RELEASE);
                // A section with pages committed as the title's are, a view
                // the title sees and one of ours.
                let s = CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE | SEC_RESERVE, 0, (N * P) as u32, std::ptr::null());
                assert!(!s.is_null());
                let title = MapViewOfFile(s, FILE_MAP_WRITE, 0, 0, N * P).Value as usize;
                VirtualAlloc(title as *const _, N * P, MEM_COMMIT, PAGE_READWRITE);
                pass(title, true);
                let ours = MapViewOfFile(s, FILE_MAP_WRITE, 0, 0, N * P).Value as usize;
                report("our view of a section, new", ours, &mut drain);
                report("our view of a section, again", ours, &mut drain);
                VirtualProtect(title as *const _, N * P, PAGE_READONLY, &mut old);
                report("our view while the title's is read-only", ours, &mut drain);
                VirtualProtect(title as *const _, N * P, PAGE_READWRITE, &mut old);
                report("the title's view made read-only and writable again", title, &mut drain);
                VirtualUnlock(ours as *const _, N * P);
                report("our view, out of the working set", ours, &mut drain);
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: ours as *mut _ });
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: title as *mut _ });
                windows_sys::Win32::Foundation::CloseHandle(s);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mb_values_are_whole_numbers_above_zero() {
        assert_eq!(parse_mb(None), None);
        assert_eq!(parse_mb(Some("")), None);
        assert_eq!(parse_mb(Some("0")), None);
        assert_eq!(parse_mb(Some("-5")), None);
        assert_eq!(parse_mb(Some("abc")), None);
        assert_eq!(parse_mb(Some(" 2048 ")), Some(2048));
    }

    #[test]
    fn the_lock_cap_is_1024_unless_set_and_0_locks_nothing() {
        assert_eq!(lock_cap_mb(None), 1024);
        assert_eq!(lock_cap_mb(Some("x")), 1024);
        assert_eq!(lock_cap_mb(Some("0")), 0);
        assert_eq!(lock_cap_mb(Some("512")), 512);
    }

    #[test]
    fn the_minimum_is_at_most_half_the_memory() {
        assert_eq!(clamp_ws_mb(12000, 16 * 1024), 8 * 1024);
        assert_eq!(clamp_ws_mb(2048, 16 * 1024), 2048);
        assert_eq!(clamp_ws_mb(2048, 0), 2048);
    }

    #[test]
    fn locks_stay_within_the_cap_and_the_minimum() {
        assert_eq!(lock_budget(1024, None), 1024 << 20);
        assert_eq!(lock_budget(1024, Some(4096)), 1024 << 20);
        assert_eq!(lock_budget(1024, Some(512)), (512 - MARGIN_MB) << 20);
        assert_eq!(lock_budget(1024, Some(32)), 0);
        assert_eq!(lock_budget(0, Some(4096)), 0);
    }

    #[test]
    fn reserving_never_passes_the_cap() {
        let used = AtomicU64::new(0);
        assert!(reserve(&used, 10 << 20, 6 << 20));
        assert!(!reserve(&used, 10 << 20, 5 << 20));
        assert!(reserve(&used, 10 << 20, 4 << 20));
        assert_eq!(used.load(Ordering::Relaxed), 10 << 20);
        assert!(!reserve(&used, 10 << 20, 1));
        assert!(!reserve(&used, u64::MAX, u64::MAX));
    }

    #[test]
    fn spans_are_whole_pages() {
        assert_eq!(page_span(0, 1), PAGE);
        assert_eq!(page_span(0, PAGE), PAGE);
        assert_eq!(page_span(100, PAGE), 2 * PAGE);
        assert_eq!(page_span(PAGE as usize, 0), PAGE);
    }

    #[test]
    fn samples_take_every_stride_th_page_across_ranges() {
        let ranges = [(0usize, 3 * PAGE), (0x10_0000, 4 * PAGE)];
        assert_eq!(sample_pages(&ranges, 1).len(), 7);
        let two = sample_pages(&ranges, 2);
        assert_eq!(two, vec![0, 2 * PAGE as usize, 0x10_0000 + PAGE as usize, 0x10_0000 + 3 * PAGE as usize]);
        assert_eq!(sample_pages(&ranges, 100), vec![0]);
    }

    #[test]
    fn flags_say_where_a_page_is() {
        let mut s = Sample::default();
        s.add(1);
        s.add(1 | 1 << 22);
        s.add(1 << 22);
        s.add(2 << 22);
        s.add(1 << 27 | 1 << 22);
        s.add(0);
        assert_eq!(s, Sample { pages: 6, valid: 2, locked: 1, standby: 1, modified: 1, paged: 1, nowhere: 1 });
    }

    /// Our own pages: touched ones are in the working set, and locking one
    /// shows it locked.
    #[test]
    fn the_kernel_says_our_touched_pages_are_there() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualLock, VirtualUnlock};
        // SAFETY: an allocation of our own, touched, queried, freed.
        unsafe {
            let p = VirtualAlloc(std::ptr::null(), 4 * PAGE as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as *mut u8;
            assert!(!p.is_null());
            p.write_volatile(1);
            let s = query(&[p as usize]);
            assert_eq!((s.pages, s.valid), (1, 1));
            if VirtualLock(p.cast(), PAGE as usize) != 0 {
                assert_eq!(query(&[p as usize]).locked, 1);
                VirtualUnlock(p.cast(), PAGE as usize);
            }
            VirtualFree(p.cast(), 0, MEM_RELEASE);
        }
    }
}

#[cfg(test)]
mod zero_sample_tests {
    use super::*;

    /// Pages of a plain side in the working set are told apart: written
    /// with other bytes, written with zeros, never touched (not sampled as
    /// in the working set, and not read).
    #[test]
    fn zero_pages_of_plain_sides_are_counted() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const PAGES: usize = 16;
        let len = PAGES * PAGE as usize;
        // SAFETY: a plain allocation of our own, freed below.
        let data = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as *mut u8;
        assert!(!data.is_null());
        for page in 0..12 {
            // SAFETY: within the allocation.
            unsafe { data.add(page * PAGE as usize + 100).write_volatile(if page < 8 { 7 } else { 0 }) };
        }
        let at = data as usize;
        SIDES.lock().unwrap().insert(at, Side { len: len as u64, title: 0, kind: Kind::Plain, locked: 0 });
        let [sampled, valid, zero, bytes] = plain_zero_sample(1 << 20);
        SIDES.lock().unwrap().remove(&at);
        // SAFETY: ours, out of the notes.
        unsafe { VirtualFree(data.cast(), 0, MEM_RELEASE) };
        // (Other tests may note sides of their own meanwhile: at least ours.)
        assert!(sampled >= PAGES as u64 && bytes >= len as u64, "{sampled} {bytes}");
        assert!(valid >= 12 && zero >= 4, "valid {valid} zero {zero}");
    }
}
