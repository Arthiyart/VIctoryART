//! Host-memory admission for speculative texture work and reusable upload storage.
//!
//! From codec-d/cool_fox (641835a4, fabb872a, c64fc9b4, 08e4574d, e94d277a; the
//! values of the last). Only with `VICTORY_RESIDENCY=1` ([`on`]): the memory
//! of the system is then asked once a second; below 3 GiB of free RAM or 4 GiB
//! of commit (out again above 5 / 6) texture prefetch is limited to 64 MiB a
//! frame and idle scratch and staging blocks are let go; below 1.5 GiB of
//! commit to 16 MiB; the texture pass stops below 512 MiB of commit, new
//! staging blocks for textures picked by index below 1 GiB. With 32 GiB of RAM
//! or less (or `VICTORY_RESIDENCY_LIMITED=1`) the budgets of a smaller PC.
//! Off, nothing here changes anything, except that for 500 ms after the card
//! refused memory (E_OUTOFMEMORY) the texture pass stops ([`upload_refused`]).
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

const MIB: u64 = 1 << 20;

/// `VICTORY_RESIDENCY=1`: the memory budgets of this module (off by default).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RESIDENCY").is_some_and(|v| v == "1"))
}
const GIB: u64 = 1 << 30;
static PRESSURED: AtomicBool = AtomicBool::new(false);
static HEADROOM: AtomicU64 = AtomicU64::new(u64::MAX);

pub(crate) fn memory_status() -> Option<MEMORYSTATUSEX> {
    // SAFETY: the API initializes the fields of a correctly sized structure.
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status)
}

// The texture sweep may run for seconds inside a single submitted frame.
static NEXT_COMMIT_SAMPLE: AtomicU64 = AtomicU64::new(0);
static AVAILABLE_COMMIT: AtomicU64 = AtomicU64::new(u64::MAX);
static RETRY_UPLOAD_AT: AtomicU64 = AtomicU64::new(0);

pub(crate) fn allocation_error(error: &windows::core::Error) {
    if error.code() == windows::Win32::Foundation::E_OUTOFMEMORY {
        RETRY_UPLOAD_AT.fetch_max(crate::host::coarse_ms().saturating_add(500), Ordering::Relaxed);
    }
}

thread_local! {
    static STAGING_DEFERRED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn note_staging_deferred() {
    STAGING_DEFERRED.set(true);
}

pub(crate) fn take_staging_deferred() -> bool {
    STAGING_DEFERRED.replace(false)
}

pub(crate) fn upload_refused() -> bool {
    crate::host::coarse_ms() < RETRY_UPLOAD_AT.load(Ordering::Relaxed)
}

/// What is left of the budget Windows gives this process in the PC's memory
/// shared with the card (`u64::MAX` before the device exists).
///
/// Upload and shared buffers, and whatever the system moves off a full card,
/// live there, and Windows caps it at half of the PC's RAM: 7.9 GiB on a
/// 16 GiB host. A world load there filled it (7.7 GiB in use) while 10 GiB of
/// Windows commit was still free, and every allocation after that failed
/// with `E_OUTOFMEMORY` until a host list could not be made and the run
/// ended. Commit alone never saw it coming.
fn shared_gpu_headroom() -> u64 {
    crate::host::host_if_made()
        .and_then(|host| host.video_memory())
        .map_or(u64::MAX, |[_, _, budget, used]| budget.saturating_sub(used))
}

fn sample_commit(now: u64) -> u64 {
    let next = NEXT_COMMIT_SAMPLE.load(Ordering::Relaxed);
    if now >= next
        && NEXT_COMMIT_SAMPLE
            .compare_exchange(next, now.saturating_add(32), Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        && let Some(status) = memory_status()
    {
        AVAILABLE_COMMIT.store(status.ullAvailPageFile.min(shared_gpu_headroom()), Ordering::Relaxed);
    }
    AVAILABLE_COMMIT.load(Ordering::Relaxed)
}

fn has_upload_reserve(commit: u64, bake: bool) -> bool {
    // Keep a protective floor against Rust/game OOM aborts without starving
    // bindless world textures or one-shot ped decoration bakes when steady-state
    // commit headroom sits in the 1-4 GiB range on 32 GiB hosts.
    commit >= if bake { 256 * MIB } else { 512 * MIB }
}

fn has_growth_reserve(commit: u64, bake: bool) -> bool {
    // Growing a fresh 64 MiB upload block for speculative bindless prefetch
    // requires more headroom than reusing slices already committed inside the
    // staging pool.
    commit >= if bake { 256 * MIB } else { 1024 * MIB }
}

/// Leave commit for game allocations and submissions already in flight while
/// still letting bindless textures and one-shot material bakes upload.
pub(crate) fn admit_texture_pass(bake: bool) -> bool {
    let now = crate::host::coarse_ms();
    if now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) {
        return false;
    }
    if !on() {
        return true;
    }
    has_upload_reserve(sample_commit(now), bake)
}

/// Whether the staging allocator may commit a brand-new OS upload buffer
/// (reusing existing free ranges in already-committed pool blocks stays open
/// whenever `admit_texture_pass` is true).
pub(crate) fn allow_staging_growth(bake: bool) -> bool {
    if !on() {
        return true;
    }
    let now = crate::host::coarse_ms();
    if now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) {
        return false;
    }
    has_growth_reserve(sample_commit(now), bake)
}

pub(crate) fn limited_host_ram() -> bool {
    static LIMITED: OnceLock<bool> = OnceLock::new();
    *LIMITED.get_or_init(|| {
        on() && (std::env::var_os("VICTORY_RESIDENCY_LIMITED").is_some_and(|v| v == "1")
            || memory_status().is_some_and(|s| s.ullTotalPhys <= 32 * GIB))
    })
}

/// PCs with 20 GiB of RAM or less, the launcher's line for its capped-host
/// switches (`Play-VIctory.cmd`), read whatever `VICTORY_RESIDENCY` says.
/// Windows lets a card share at most half of the RAM, and our own caches
/// add up past what is left for the title there. Defaults sized by it keep
/// their switch; RAM that cannot be read is not small. (After
/// trustno1-coder/VIctory-NVIDIA 158d3177a, whose line is 24 GiB.)
pub(crate) fn small_host_ram() -> bool {
    static SMALL: OnceLock<bool> = OnceLock::new();
    *SMALL.get_or_init(|| memory_status().is_some_and(|s| s.ullTotalPhys <= 20 * GIB))
}

/// The default of an on/off switch that follows [`small_host_ram`]: the
/// value set decides (`0` off, anything else on), else on for a small host.
pub(crate) fn on_small_host(name: &str) -> bool {
    on_small_host_with(small_host_ram(), std::env::var_os(name).as_deref())
}

fn on_small_host_with(small: bool, set: Option<&std::ffi::OsStr>) -> bool {
    set.map_or(small, |v| v != "0")
}

#[cfg(test)]
fn next_pressure(was: bool, physical: u64, commit: u64) -> bool {
    next_pressure_for_host(was, physical, commit, 0)
}

/// `VICTORY_PRESSURE_SMALL=1` (off by default): on a host with 20 GiB of RAM
/// or less, pressure begins at 768 MiB of free physical memory or 2 GiB of
/// commit and ends at 1.25 GiB and 3 GiB, instead of 3/4 GiB and 5/6 GiB.
/// (The thresholds are RAZDA4A-XEN's `next_pressure_for_host`.) Why: on a
/// 16 GB host the latch goes on in the menus (runs pf1, pf3: frame ~1720,
/// 2.9 GiB free) and never goes off, 5 GiB free being more than such a host
/// has with the title loaded.
fn small_host() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PRESSURE_SMALL").is_some_and(|v| v == "1"))
}

/// `VICTORY_PRESSURE_TRIMS=0`: under pressure the once-a-second sweep does
/// not let go of the spare scratch chunks, and the texture and staging pools
/// keep the spares they keep without pressure (the prefetch limit stays).
/// For measuring what those trims cost; unset: as before.
pub(crate) fn trims() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PRESSURE_TRIMS").is_none_or(|v| v != "0"))
}

/// [`next_pressure`] for a host with `total` bytes of RAM (0: not known).
fn next_pressure_for_host(was: bool, physical: u64, commit: u64, total: u64) -> bool {
    if total > 0 && total <= 20 * GIB {
        return if was { physical < 1280 * MIB || commit < 3 * GIB } else { physical <= 768 * MIB || commit <= 2 * GIB };
    }
    if was {
        physical < 5 * GIB || commit < 6 * GIB
    } else {
        physical <= 3 * GIB || commit <= 4 * GIB
    }
}

/// Below this much of the PC's memory available, the process's working set is
/// emptied ([`trim`]): `VICTORY_TRIM_BELOW_MB` (unset or 0: never; Leila takes
/// 8192 unless set). From tshadofr/Leila aa1c8154b (its patch 0012), off here
/// by default: on a 16 GB PC that line is crossed for the whole run, and what
/// a trim takes out comes back by page faults.
fn trim_below() -> u64 {
    static BELOW: OnceLock<u64> = OnceLock::new();
    *BELOW.get_or_init(|| std::env::var("VICTORY_TRIM_BELOW_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).map_or(0, |mb| mb * MIB))
}

/// Seconds at least between two trims.
const TRIM_EVERY_S: u64 = 30;
/// How much the working set grows from what came back after a trim before
/// the next.
const TRIM_GROWTH: u64 = 2 * GIB;

/// Whether a trim goes a piece at a time ([`trim_gently`]; `VICTORY_TRIM_GENTLE=0`:
/// the whole working set in one call).
fn gently() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TRIM_GENTLE").is_none_or(|v| v != "0"))
}

/// Takes the pages of the process's memory out of its working set a piece
/// at a time, pausing between pieces: everything committed but programs and
/// libraries, write-combined memory (buffers shared with the card) and
/// guarded pages (the write watch's). Returns the calls made.
///
/// Leila: one call emptying the working set took 1-2 s, the process's page
/// faults waiting all that time. `VirtualUnlock` of pages that are not
/// locked takes them out of the working set; asked for 16 MiB at a time,
/// with a pause of 2 ms after every 64 MiB or 256 calls, no thread waits
/// long. From tshadofr/Leila aa1c8154b.
fn trim_gently() -> u64 {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_IMAGE, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_WRITECOMBINE, VirtualQuery, VirtualUnlock,
    };
    const PIECE: usize = 16 << 20;
    const PAUSE_BYTES: usize = 64 << 20;
    const PAUSE_CALLS: u64 = 256;
    let mut regions: Vec<(usize, usize)> = Vec::new();
    let mut at = 0usize;
    loop {
        // SAFETY: plain data filled in by the query.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { VirtualQuery(at as *const _, &mut m, size_of_val(&m)) } == 0 {
            break;
        }
        let (base, len) = (m.BaseAddress as usize, m.RegionSize);
        // (`& 0xff > 1`: not PAGE_NOACCESS.)
        if m.State == MEM_COMMIT
            && m.Type != MEM_IMAGE
            && m.Protect & (PAGE_WRITECOMBINE | PAGE_GUARD) == 0
            && m.Protect & 0xff > 1
        {
            regions.push((base, len));
        }
        match base.checked_add(len) {
            Some(next) if next > at => at = next,
            _ => break,
        }
    }
    let (mut calls, mut since_bytes, mut since_calls) = (0u64, 0usize, 0u64);
    for (base, len) in regions {
        let mut from = base;
        while from < base + len {
            let n = PIECE.min(base + len - from);
            // SAFETY: committed pages of ours; they leave the working set
            // only (they are not locked, so the call "fails" as documented).
            unsafe { VirtualUnlock(from as *const _, n) };
            calls += 1;
            since_calls += 1;
            since_bytes += n;
            from += n;
            if since_bytes >= PAUSE_BYTES || since_calls >= PAUSE_CALLS {
                std::thread::sleep(std::time::Duration::from_millis(2));
                (since_bytes, since_calls) = (0, 0);
            }
        }
    }
    calls
}

/// The process's working set, in bytes (0 if not known).
fn working_set() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: plain data the call fills in, of the size given.
    unsafe {
        let mut c: PROCESS_MEMORY_COUNTERS = std::mem::zeroed();
        c.cb = size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
        if K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) == 0 {
            return 0;
        }
        c.WorkingSetSize as u64
    }
}

/// Gives the pages of the process back to the system while the PC is short
/// of memory ([`trim_below`]), on a thread of its own (started once, by
/// [`refresh`]): at most once in [`TRIM_EVERY_S`] and only after the working
/// set grew [`TRIM_GROWTH`] since the last trim. Most of what the process
/// holds is touched once while loading and streaming; Windows itself takes
/// such pages back only when it is nearly out of memory. Leila, run mem-trim
/// on a 32 GB PC: 6 GB more free after a trim, the frame rate unchanged
/// (27.4-27.6 fps). From tshadofr/Leila aa1c8154b.
fn trim() {
    use windows_sys::Win32::System::ProcessStatus::K32EmptyWorkingSet;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let below = trim_below();
    let mut last: Option<std::time::Instant> = None;
    let mut kept = 0u64;
    loop {
        std::thread::sleep(std::time::Duration::from_secs(2));
        let Some(status) = memory_status() else { continue };
        if status.ullAvailPhys >= below || last.is_some_and(|t| t.elapsed().as_secs() < TRIM_EVERY_S) {
            continue;
        }
        let set = working_set();
        if set < kept + TRIM_GROWTH {
            continue;
        }
        let started = std::time::Instant::now();
        let frame = crate::frame::current();
        let (ok, calls) = if gently() {
            (true, trim_gently())
        } else {
            // SAFETY: our own process; pages leave the working set only.
            (unsafe { K32EmptyWorkingSet(GetCurrentProcess()) } != 0, 1)
        };
        let ms = started.elapsed().as_millis() as u64;
        let frames = crate::frame::current().saturating_sub(frame);
        last = Some(std::time::Instant::now());
        std::thread::sleep(std::time::Duration::from_secs(5));
        kept = working_set();
        let after = memory_status().map_or(0, |s| s.ullAvailPhys);
        tracing::info!(
            ok,
            ms,
            calls,
            frames,
            working_set_before_mib = set >> 20,
            working_set_5s_after_mib = kept >> 20,
            available_before_mib = status.ullAvailPhys >> 20,
            available_after_mib = after >> 20,
            "working set emptied: the PC was short of memory (VICTORY_TRIM_BELOW_MB, 0: never)"
        );
    }
}

/// Called by the once-per-second submission sweep. A failed sample keeps the last good state.
pub(crate) fn refresh() {
    // From tshadofr/Leila aa1c8154b: the trimming thread, with VICTORY_TRIM_BELOW_MB.
    static TRIMMER: std::sync::Once = std::sync::Once::new();
    TRIMMER.call_once(|| {
        if trim_below() > 0 {
            let _ = std::thread::Builder::new().name("victory-trim".into()).stack_size(64 << 10).spawn(trim);
        }
    });
    if !on() {
        return;
    }
    let Some(status) = memory_status() else { return };
    let shared = shared_gpu_headroom();
    let (physical, commit) = (status.ullAvailPhys, status.ullAvailPageFile.min(shared));
    HEADROOM.store(physical.min(commit), Ordering::Relaxed);
    let was = pressured();
    let pressure = next_pressure_for_host(was, physical, commit, if small_host() { status.ullTotalPhys } else { 0 });
    if pressure != was {
        PRESSURED.store(pressure, Ordering::Relaxed);
        if pressure {
            tracing::warn!(
                pid = std::process::id(),
                frame = crate::frame::current(),
                physical_free_mib = physical >> 20,
                available_commit_mib = commit >> 20,
                shared_gpu_free_mib = if shared == u64::MAX { -1 } else { (shared >> 20) as i64 },
                buffer_mirror_span_mib = crate::shadow::live_span_bytes() >> 20,
                texture_staging_mib = crate::texture::live_staging_bytes() >> 20,
                spare_scratch_mib = crate::host::ALIVE[4].load(Ordering::Relaxed) >> 20,
                game_filled_gpu_texture_mib = crate::resource::KINDS[1].load(Ordering::Relaxed) >> 20,
                "host memory pressure: limiting texture prefetch and idle upload storage"
            );
        } else {
            tracing::info!(physical_free_mib = physical >> 20, available_commit_mib = commit >> 20, "host memory pressure cleared");
        }
    }
}

pub(crate) fn headroom() -> Option<u64> {
    let bytes = HEADROOM.load(Ordering::Relaxed);
    (bytes != u64::MAX).then_some(bytes)
}

pub(crate) fn pressured() -> bool {
    PRESSURED.load(Ordering::Relaxed)
}

/// True when OS commit headroom is critically low (< 1.5 GiB) or an allocation
/// just failed with `E_OUTOFMEMORY`, requiring emergency throttling.
pub(crate) fn critical_commit() -> bool {
    if !on() {
        return false;
    }
    let now = crate::host::coarse_ms();
    now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) || sample_commit(now) < 1536 * MIB
}

/// A soft per-frame admission limit. A single texture can cross it. The
/// queue retains unserved slots so they can be retried on later frames.
pub(crate) fn prefetch_limit(bytes: u64, pressure: bool, critical: bool, limited: bool, staging: u64) -> u64 {
    if critical {
        bytes.min(16 << 20)
    } else if pressure || (limited && staging >= GIB) {
        bytes.min(64 << 20)
    } else {
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bake_and_lookahead_leave_room_for_live_game_allocations() {
        for (commit, bake, lookahead, growth) in [
            (128 * MIB, false, false, false),
            (256 * MIB, true, false, false),
            (512 * MIB, true, true, false),
            (768 * MIB, true, true, false),
            (1024 * MIB, true, true, true),
        ] {
            assert_eq!(has_upload_reserve(commit, true), bake);
            assert_eq!(has_upload_reserve(commit, false), lookahead);
            assert_eq!(has_growth_reserve(commit, false), growth);
        }
    }

    #[test]
    fn either_constraint_enters_pressure_and_both_must_recover() {
        assert!(next_pressure(false, 12 * GIB, 4 * GIB));
        assert!(next_pressure(false, 3 * GIB, 16 * GIB));
        assert!(next_pressure(true, 4 * GIB, 7 * GIB));
        assert!(next_pressure(true, 6 * GIB, 5 * GIB));
        assert!(!next_pressure(true, 5 * GIB, 6 * GIB));
        assert!(!next_pressure(false, 4 * GIB, 5 * GIB));
        // A host of 16 GiB (`VICTORY_PRESSURE_SMALL=1`): later in, earlier out.
        assert!(!next_pressure_for_host(false, GIB, 5 * GIB, 16 * GIB));
        assert!(next_pressure_for_host(false, 700 * MIB, 5 * GIB, 16 * GIB));
        assert!(next_pressure_for_host(false, 4 * GIB, 2 * GIB, 16 * GIB));
        assert!(next_pressure_for_host(true, GIB, 5 * GIB, 16 * GIB));
        assert!(!next_pressure_for_host(true, 1280 * MIB, 3 * GIB, 16 * GIB));
        assert!(next_pressure_for_host(true, 4 * GIB, 5 * GIB, 64 * GIB));
    }

    #[test]
    fn a_small_host_switch_is_on_by_host_size_unless_set() {
        use std::ffi::OsStr;
        assert!(on_small_host_with(true, None));
        assert!(!on_small_host_with(false, None));
        assert!(!on_small_host_with(true, Some(OsStr::new("0"))));
        assert!(on_small_host_with(false, Some(OsStr::new("1"))));
    }

    #[test]
    fn prefetch_respects_existing_budgets_and_resumes_after_recovery() {
        assert_eq!(prefetch_limit(512 << 20, false, false, true, GIB), 64 << 20);
        assert_eq!(prefetch_limit(512 << 20, false, false, true, GIB - 1), 512 << 20);
        assert_eq!(prefetch_limit(512 << 20, false, false, false, 2 * GIB), 512 << 20);
        assert_eq!(prefetch_limit(0, true, true, false, 0), 0);
        assert_eq!(prefetch_limit(8 << 20, true, true, false, 0), 8 << 20);
        assert_eq!(prefetch_limit(512 << 20, true, false, false, 0), 64 << 20);
        assert_eq!(prefetch_limit(512 << 20, true, true, false, 0), 16 << 20);
        assert_eq!(prefetch_limit(192 << 20, false, false, false, 0), 192 << 20);
    }
}
