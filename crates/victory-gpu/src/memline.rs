//! What memory pressure costs, and our own memory by category, on each
//! frame-rate line (`VICTORY_MEM_LINE=1`, off by default; cheap: a few
//! system queries once a line, nothing on the frame's path).
//!
//! On a PC of 16 GB the title's run has 0.3-1.5 GB free and the process a
//! working set of 10-11 GB; `VICTORY_FAULT_COUNT=1` counts the process's
//! page faults, soft and hard alike. This line tells them apart:
//!
//! - the process's hard faults (`SystemProcessInformation`'s
//!   `HardFaultCount`: a page read from the disk, the page file or a mapped
//!   file) against all of its faults;
//! - the PC's faults by kind (`SystemPerformanceInformation`, all
//!   processes, the title's run most of it): demand-zero (fresh memory, the
//!   kernel zeroing a page: what blocks made and let go cost), transition
//!   (a page taken back from the standby or modified list: what the
//!   system's trimming of the working set costs), copy-on-write, pages
//!   read from the disk and in how many reads, and pages written out to
//!   the page file;
//! - the process's CPU time in the kernel (where faults are handled) and in
//!   user mode, per frame;
//!
//! and our memory by category: the working set (and its private part), the
//! commit, the title's memory (physical pages, virtual commits), the plain
//! CPU sides of copies on the card, the host copies of title buffers, the
//! lists' upload memory, the texture staging, the copies on the card, the
//! process heaps (the driver's memory, compiled pipelines and our own small
//! allocations live there), the big blocks of our allocator
//! (`victory_core::bigalloc`: alive, kept for reuse, made and reused per
//! frame with the first-touch faults the made ones cost at most), the
//! card's memory and the PC's shared with it, and the host lists alive.
//!
//! A third line, "memory by subsystem", splits what the two above leave
//! whole: the process heaps one by one (the process's own heap holds our
//! allocations and the C runtime's of the driver's DLLs; others are the
//! driver's and the system's), the shader containers and their
//! translations' host code (held, let go and read again with
//! `VICTORY_DXIL_DROP`), the host pipelines made and loaded, what
//! `VICTORY_HEAP_TRIM` gave back, and a sample of the plain CPU sides'
//! pages: in the working set, and of those all zeros (what a side holds of
//! title memory the title never wrote).
//!
//! `VICTORY_HEAP_TRIM=<seconds>` (off by default; 0 off): every that many
//! seconds, on the meter's thread, the heaps' free memory is given back to
//! the system: `HeapSetInformation(HeapOptimizeResources)` for every heap
//! with a low-fragmentation front (their caches emptied, free pages
//! decommitted) and `HeapCompact` of the process heap. Heaps of others made
//! without serialisation are left alone (they cannot have that front, and
//! only the process heap is compacted). Each trim takes the heaps' locks
//! for its time: said on the line with the MB given back.

use std::sync::Mutex;
use std::sync::atomic::Ordering;

/// `NtQuerySystemInformation`'s classes used here.
const SYSTEM_PERFORMANCE_INFORMATION: u32 = 2;
const SYSTEM_PROCESS_INFORMATION: u32 = 5;
/// `STATUS_INFO_LENGTH_MISMATCH`.
const LENGTH_MISMATCH: i32 = 0xC000_0004_u32 as i32;

#[link(name = "ntdll", kind = "raw-dylib")]
unsafe extern "system" {
    fn NtQuerySystemInformation(class: u32, info: *mut std::ffi::c_void, length: u32, returned: *mut u32) -> i32;
}

/// See the file.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_MEM_LINE"))
}

/// `NtQuerySystemInformation(class)` into `buffer`, grown until it fits;
/// the bytes filled in.
fn query(class: u32, buffer: &mut Vec<u8>) -> Option<usize> {
    if buffer.len() < 4096 {
        buffer.resize(4096, 0);
    }
    for _ in 0..8 {
        let mut returned = 0u32;
        // SAFETY: a buffer of the length given; the call writes within it.
        let status =
            unsafe { NtQuerySystemInformation(class, buffer.as_mut_ptr().cast(), buffer.len() as u32, &mut returned) };
        if status >= 0 {
            return Some((returned as usize).min(buffer.len()));
        }
        if status != LENGTH_MISMATCH {
            return None;
        }
        // Processes come and go between two calls: some room more.
        let want = (returned as usize).max(buffer.len() * 2) + (64 << 10);
        buffer.resize(want, 0);
    }
    None
}

fn u32_at(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
}

fn u64_at(bytes: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(bytes.get(at..at + 8)?.try_into().ok()?))
}

/// Of one process, from `SYSTEM_PROCESS_INFORMATION` (x64 layout).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Process {
    hard_faults: u32,
    faults: u32,
    working_set_private: u64,
    working_set: u64,
}

/// The entry of process `pid` in a `SystemProcessInformation` answer.
fn process_entry(bytes: &[u8], pid: u32) -> Option<Process> {
    // Offsets of `SYSTEM_PROCESS_INFORMATION` on x64.
    const NEXT: usize = 0x00;
    const WS_PRIVATE: usize = 0x08;
    const HARD_FAULTS: usize = 0x10;
    const PID: usize = 0x50;
    const FAULTS: usize = 0x80;
    const WS: usize = 0x90;
    let mut at = 0usize;
    loop {
        let entry = bytes.get(at..)?;
        if u64_at(entry, PID)? == u64::from(pid) {
            return Some(Process {
                hard_faults: u32_at(entry, HARD_FAULTS)?,
                faults: u32_at(entry, FAULTS)?,
                working_set_private: u64_at(entry, WS_PRIVATE)?,
                working_set: u64_at(entry, WS)?,
            });
        }
        let next = u32_at(entry, NEXT)? as usize;
        if next == 0 {
            return None;
        }
        at += next;
    }
}

/// The PC's counts, from `SYSTEM_PERFORMANCE_INFORMATION` (pages, since the
/// start of Windows; they wrap at 2^32).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct System {
    available_pages: u32,
    committed_pages: u32,
    commit_limit_pages: u32,
    faults: u32,
    copy_on_write: u32,
    transition: u32,
    demand_zero: u32,
    page_reads: u32,
    page_read_ios: u32,
    dirty_pages_written: u32,
    mapped_pages_written: u32,
}

fn system_counts(bytes: &[u8]) -> Option<System> {
    Some(System {
        available_pages: u32_at(bytes, 44)?,
        committed_pages: u32_at(bytes, 48)?,
        commit_limit_pages: u32_at(bytes, 52)?,
        faults: u32_at(bytes, 60)?,
        copy_on_write: u32_at(bytes, 64)?,
        transition: u32_at(bytes, 68)?,
        demand_zero: u32_at(bytes, 76)?,
        page_reads: u32_at(bytes, 80)?,
        page_read_ios: u32_at(bytes, 84)?,
        dirty_pages_written: u32_at(bytes, 96)?,
        mapped_pages_written: u32_at(bytes, 104)?,
    })
}

/// The process's CPU time in the kernel and in user mode, in 100 ns units.
fn process_times() -> Option<(u64, u64)> {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
    let mut t = [FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 }; 4];
    let [create, exit, kernel, user] = &mut t;
    // SAFETY: our own process; four structures the call fills in.
    if unsafe { GetProcessTimes(GetCurrentProcess(), create, exit, kernel, user) } == 0 {
        return None;
    }
    let ticks = |f: &FILETIME| (u64::from(f.dwHighDateTime) << 32) | u64::from(f.dwLowDateTime);
    Some((ticks(&t[2]), ticks(&t[3])))
}

/// The process heaps: how many, bytes committed and allocated in them.
fn heaps() -> (u64, u64, u64) {
    use windows_sys::Win32::System::Memory::{GetProcessHeaps, HEAP_SUMMARY, HeapSummary};
    // SAFETY: asks for the count only.
    let n = unsafe { GetProcessHeaps(0, std::ptr::null_mut()) } as usize;
    let mut handles = vec![std::ptr::null_mut(); n + 16];
    // SAFETY: room for the handles given.
    let got = (unsafe { GetProcessHeaps(handles.len() as u32, handles.as_mut_ptr()) } as usize).min(handles.len());
    let (mut committed, mut allocated) = (0u64, 0u64);
    for &heap in &handles[..got] {
        let mut s = HEAP_SUMMARY { cb: size_of::<HEAP_SUMMARY>() as u32, ..Default::default() };
        // SAFETY: a heap of the process; a sized structure.
        if unsafe { HeapSummary(heap, 0, &mut s) } != 0 {
            committed += s.cbCommitted as u64;
            allocated += s.cbAllocated as u64;
        }
    }
    (got as u64, committed, allocated)
}

/// The process heaps: for each, whether it is the process heap, bytes
/// committed and allocated; the biggest committed first.
fn heap_list() -> Vec<(bool, u64, u64)> {
    use windows_sys::Win32::System::Memory::{GetProcessHeap, GetProcessHeaps, HEAP_SUMMARY, HeapSummary};
    // SAFETY: asks for the count only.
    let n = unsafe { GetProcessHeaps(0, std::ptr::null_mut()) } as usize;
    let mut handles = vec![std::ptr::null_mut(); n + 16];
    // SAFETY: room for the handles given.
    let got = (unsafe { GetProcessHeaps(handles.len() as u32, handles.as_mut_ptr()) } as usize).min(handles.len());
    // SAFETY: plain call.
    let process = unsafe { GetProcessHeap() };
    let mut out: Vec<(bool, u64, u64)> = handles[..got]
        .iter()
        .filter_map(|&heap| {
            let mut s = HEAP_SUMMARY { cb: size_of::<HEAP_SUMMARY>() as u32, ..Default::default() };
            // SAFETY: a heap of the process; a sized structure.
            (unsafe { HeapSummary(heap, 0, &mut s) } != 0).then_some((heap == process, s.cbCommitted as u64, s.cbAllocated as u64))
        })
        .collect();
    out.sort_unstable_by(|a, b| b.1.cmp(&a.1));
    out
}

/// `VICTORY_HEAP_TRIM`'s seconds (see the file), `None` off.
fn heap_trim_s() -> Option<u64> {
    static S: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        let s = std::env::var("VICTORY_HEAP_TRIM").ok().and_then(|v| v.trim().parse::<u64>().ok()).filter(|&s| s > 0);
        if let Some(s) = s {
            tracing::info!("VICTORY_HEAP_TRIM={s}: the heaps' free memory is given back every {s} s");
        }
        s
    })
}

/// Of [`heap_trim`] since the start: trims, bytes of commit given back,
/// microseconds.
static TRIMS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// With `VICTORY_HEAP_TRIM`: the trim if it is due (called each second on
/// the meter's thread).
pub(crate) fn heap_trim() {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    let Some(secs) = heap_trim_s() else {
        return;
    };
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Relaxed);
    if last != 0 && now < last + secs * 1000 {
        return;
    }
    LAST.store(now.max(1), Relaxed);
    let (before, after, us) = trim_now();
    TRIMS[0].fetch_add(1, Relaxed);
    TRIMS[1].fetch_add(before.saturating_sub(after), Relaxed);
    TRIMS[2].fetch_add(us, Relaxed);
    tracing::info!(
        "heaps trimmed (VICTORY_HEAP_TRIM): the process's private commit {} -> {} MB in {:.1} ms",
        before >> 20,
        after >> 20,
        us as f64 / 1000.0
    );
}

/// The process's private commit (bytes).
fn private_commit() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    c.PagefileUsage as u64
}

/// One trim (see the file): the private commit before and after, and its
/// microseconds.
fn trim_now() -> (u64, u64, u64) {
    use windows_sys::Win32::System::Memory::{GetProcessHeap, HeapCompact, HeapOptimizeResources, HeapSetInformation};
    /// `HEAP_OPTIMIZE_RESOURCES_INFORMATION`.
    #[repr(C)]
    struct Optimize {
        version: u32,
        flags: u32,
    }
    let before = private_commit();
    let at = std::time::Instant::now();
    let info = Optimize { version: 1, flags: 0 };
    // SAFETY: every heap with a low-fragmentation front (the null handle);
    // a sized structure of the documented layout.
    unsafe { HeapSetInformation(std::ptr::null_mut(), HeapOptimizeResources, (&raw const info).cast(), size_of::<Optimize>()) };
    // SAFETY: the process heap, serialised, alive as long as the process.
    unsafe { HeapCompact(GetProcessHeap(), 0) };
    let us = at.elapsed().as_micros() as u64;
    (before, private_commit(), us)
}

/// The third line: memory by subsystem (see the file).
fn subsystem_line() {
    use std::sync::atomic::Ordering::Relaxed;
    let mb = |b: u64| b as f64 / (1 << 20) as f64;
    let heaps = heap_list();
    let heap_text = heaps
        .iter()
        .take(6)
        .map(|&(process, c, a)| format!("{}{:.0}/{:.0}", if process { "process heap " } else { "" }, mb(c), mb(a)))
        .collect::<Vec<_>>()
        .join(", ");
    let kept = crate::pipeline::kept();
    let dxil = crate::pipeline::DXIL.each_ref().map(|n| n.load(Relaxed));
    let [made, loaded, distinct] = crate::pipeline::host_pipeline_counts();
    let [sampled, valid, zero, side_bytes] = crate::wset::plain_zero_sample(2048);
    let pct = |n: u64, of: u64| if of == 0 { 0.0 } else { n as f64 * 100.0 / of as f64 };
    let trims = TRIMS.each_ref().map(|n| n.load(Relaxed));
    // `VICTORY_SIDE_ZEROS` (`crate::shadow::side_zeros`): what it kept out.
    let zeros = if crate::shadow::side_zeros() != 0 {
        let (clear, [copies, left, sent, misses, marked]) = crate::shadow::side_zero_counts();
        format!(
            "; VICTORY_SIDE_ZEROS={}: pages never stored {:.0} (kept out of memory unless read), since the last line pages left out              {left} (by whole copies {copies}), sent up as zeros {:.1}, pages marked stored {marked}, check misses {misses}",
            crate::shadow::side_zeros(),
            mb(clear),
            mb(sent),
        )
    } else {
        String::new()
    };
    let ours = victory_core::oom::count::alive()
        .map_or("not counted (VICTORY_HEAP_COUNT=1 counts it)".to_owned(), |(b, n)| format!("{:.0} in {n} blocks", b as f64 / (1 << 20) as f64));
    tracing::info!(
        "memory by subsystem (MB, VICTORY_MEM_LINE): heaps committed/allocated, biggest first: {heap_text} ({} heaps); our own \
         blocks under 1 MiB in the heap {ours}; shader containers {} {:.0}, translations {} {:.0} (host code held now {:.0}; \
         VICTORY_DXIL_DROP: let go {} {:.0}, read again {} {:.0} in {:.0} ms, differing or failed {}); host pipelines compiled \
         {made}, loaded from the library {loaded}, title graphics pipelines {distinct}; VICTORY_HEAP_TRIM: {} trims gave back {:.0} \
         in {:.0} ms; plain CPU sides {:.0}: of {sampled} pages sampled {:.1}% in the working set, {:.1}% of those all zeros (~{:.0} MB){zeros}",
        heaps.len(),
        kept[0],
        mb(kept[1]),
        kept[2],
        mb(kept[3]),
        mb(dxil[0]),
        dxil[1],
        mb(dxil[2]),
        dxil[3],
        mb(dxil[4]),
        dxil[5] as f64 / 1e6,
        dxil[6],
        trims[0],
        mb(trims[1]),
        trims[2] as f64 / 1e3,
        mb(side_bytes),
        pct(valid, sampled),
        pct(zero, valid),
        mb(side_bytes) * pct(valid, sampled) / 100.0 * pct(zero, valid) / 100.0,
    );
}

/// What the last line saw, for the differences per frame.
#[derive(Default)]
struct Last {
    process: Option<Process>,
    system: Option<System>,
    times: Option<(u64, u64)>,
    big: Option<victory_core::bigalloc::Stats>,
    /// `SystemProcessInformation`'s answer, kept for the next.
    buffer: Vec<u8>,
}

static LAST: Mutex<Option<Last>> = Mutex::new(None);

/// Per frame over `frames`, from two counts that wrap at 2^32.
fn per32(now: u32, then: u32, frames: f64) -> f64 {
    f64::from(now.wrapping_sub(then)) / frames
}

/// The two lines, over `frames` frames since the last (the first line only
/// takes its counts).
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let mut guard = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let last = guard.get_or_insert_with(Last::default);
    let pid = std::process::id();
    let mut buffer = std::mem::take(&mut last.buffer);
    let process = query(SYSTEM_PROCESS_INFORMATION, &mut buffer).and_then(|n| process_entry(&buffer[..n], pid));
    last.buffer = buffer;
    let mut perf = vec![0u8; 4096];
    let system = query(SYSTEM_PERFORMANCE_INFORMATION, &mut perf).and_then(|n| system_counts(&perf[..n]));
    let times = process_times();
    let big = victory_core::bigalloc::stats();
    let mb = |b: u64| b >> 20;
    if let (Some(p), Some(lp), Some(s), Some(ls)) = (process, last.process, system, last.system) {
        let (all, hard) = (per32(p.faults, lp.faults, frames), per32(p.hard_faults, lp.hard_faults, frames));
        let (kernel_ms, user_ms) = match (times, last.times) {
            (Some((k, u)), Some((lk, lu))) => (k.saturating_sub(lk) as f64 / 1e4 / frames, u.saturating_sub(lu) as f64 / 1e4 / frames),
            _ => (0.0, 0.0),
        };
        tracing::info!(
            "memory pressure per frame (VICTORY_MEM_LINE): page faults of the process {:.0} ({:.0} hard, from the disk; {:.0} soft); \
             the PC's (all processes): demand-zero {:.0}, transition {:.0}, copy-on-write {:.0}, pages read from the disk {:.0} in \
             {:.1} reads, pages written to the page file {:.0} and to mapped files {:.0}; the process's CPU in the kernel {:.2} ms, in \
             user mode {:.2} ms; the PC's memory free {} MB, committed {} of {} MB",
            all,
            hard,
            (all - hard).max(0.0),
            per32(s.demand_zero, ls.demand_zero, frames),
            per32(s.transition, ls.transition, frames),
            per32(s.copy_on_write, ls.copy_on_write, frames),
            per32(s.page_reads, ls.page_reads, frames),
            per32(s.page_read_ios, ls.page_read_ios, frames),
            per32(s.dirty_pages_written, ls.dirty_pages_written, frames),
            per32(s.mapped_pages_written, ls.mapped_pages_written, frames),
            kernel_ms,
            user_ms,
            mb(u64::from(s.available_pages) << 12),
            mb(u64::from(s.committed_pages) << 12),
            mb(u64::from(s.commit_limit_pages) << 12),
        );
    }
    // Our memory by category.
    let private = crate::host::ram_sample().map_or(0, |s| s.1);
    let census = |i: usize| crate::host::RAM_CENSUS[i].load(Ordering::Relaxed);
    let alive = |i: usize| crate::host::ALIVE[i].load(Ordering::Relaxed);
    let [plain, copies] = crate::shadow::ram_census();
    let (heap_n, heap_committed, heap_allocated) = heaps();
    let video = crate::host::host().and_then(|h| h.video_memory()).unwrap_or_default();
    let (made, made_mb, reused, reused_mb) = match last.big {
        Some(lb) => (
            big.made.saturating_sub(lb.made) as f64 / frames,
            big.made_bytes.saturating_sub(lb.made_bytes) as f64 / frames / (1 << 20) as f64,
            big.reused.saturating_sub(lb.reused) as f64 / frames,
            big.reused_bytes.saturating_sub(lb.reused_bytes) as f64 / frames / (1 << 20) as f64,
        ),
        None => (0.0, 0.0, 0.0, 0.0),
    };
    tracing::info!(
        "our memory (MB, VICTORY_MEM_LINE): working set {} (private {}), committed {}; title memory: physical pages {}, virtual \
         commits {}; plain CPU sides of copies on the card {}; host copies of title buffers {}; lists' scratch chunks {} ({} kept \
         spare), lists' other uploads {}; texture staging {}; buffer copies on the card and windows {}; process heaps committed {} \
         ({} allocated, {} heaps); big blocks alive {}, kept for reuse {} of {} (VICTORY_BIG_REUSE_MB); per frame big blocks made \
         {:.1} ({:.1} MB, at most {:.0} first-touch faults), reused {:.1} ({:.1} MB); the card {} in use of {}, the PC's memory \
         shared with it {}; host lists alive {}",
        mb(process.map_or(0, |p| p.working_set)),
        mb(process.map_or(0, |p| p.working_set_private)),
        mb(private),
        mb(census(0).saturating_sub(census(2))),
        mb(census(1).saturating_sub(census(3))),
        mb(plain),
        mb(copies),
        mb(alive(2)),
        mb(alive(4)),
        mb(alive(7)),
        mb(crate::texture::live_staging_bytes()),
        mb(crate::shadow::live_span_bytes()),
        mb(heap_committed),
        mb(heap_allocated),
        heap_n,
        mb(big.alive_bytes),
        mb(big.kept_bytes),
        mb(big.cap),
        made,
        made_mb,
        made_mb * 256.0,
        reused,
        reused_mb,
        mb(video[1]),
        mb(video[0]),
        mb(video[3]),
        alive(0),
    );
    // Every fifth line: the third (it samples sides' pages and walks the heaps).
    static LINES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if LINES.fetch_add(1, Ordering::Relaxed) % 5 == 0 {
        subsystem_line();
    }
    last.process = process.or(last.process);
    last.system = system.or(last.system);
    last.times = times.or(last.times);
    last.big = Some(big);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// This process's entry is found, and its offsets read what the
    /// documented calls say: the page faults at least as many as a moment
    /// before, the working set near `GetProcessMemoryInfo`'s.
    #[test]
    fn the_process_entry_reads_this_process() {
        use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut c = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
        // SAFETY: our own process and a sized structure.
        assert_ne!(unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) }, 0);
        let mut buffer = Vec::new();
        let n = query(SYSTEM_PROCESS_INFORMATION, &mut buffer).expect("the process list");
        let p = process_entry(&buffer[..n], std::process::id()).expect("this process in the list");
        assert!(p.faults >= c.PageFaultCount, "faults {} < {}", p.faults, c.PageFaultCount);
        assert!(p.hard_faults <= p.faults);
        assert!(p.working_set > 0 && p.working_set_private <= p.working_set);
        let ws = c.WorkingSetSize as u64;
        assert!(p.working_set.abs_diff(ws) < 64 << 20, "working set {} against {}", p.working_set, ws);
        assert_eq!(process_entry(&buffer[..n], u32::MAX - 3), None);
    }

    /// The PC's counts read what `GlobalMemoryStatusEx` says: the memory
    /// free and the commit limit, near enough; the fault kinds within all.
    #[test]
    fn the_system_counts_read_the_pc() {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        let mut buffer = Vec::new();
        let n = query(SYSTEM_PERFORMANCE_INFORMATION, &mut buffer).expect("the performance counts");
        let s = system_counts(&buffer[..n]).expect("long enough");
        let mut m = MEMORYSTATUSEX { dwLength: size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
        // SAFETY: a sized structure.
        assert_ne!(unsafe { GlobalMemoryStatusEx(&mut m) }, 0);
        let limit = u64::from(s.commit_limit_pages) << 12;
        assert!(limit.abs_diff(m.ullTotalPageFile) < 512 << 20, "commit limit {limit} against {}", m.ullTotalPageFile);
        let free = u64::from(s.available_pages) << 12;
        assert!(free.abs_diff(m.ullAvailPhys) < 1 << 30, "free {free} against {}", m.ullAvailPhys);
        assert!(s.committed_pages <= s.commit_limit_pages);
        // Fresh pages touched: demand-zero faults counted.
        let n0 = s.demand_zero;
        let block = vec![1u8; 8 << 20];
        std::hint::black_box(&block);
        let n = query(SYSTEM_PERFORMANCE_INFORMATION, &mut buffer).unwrap();
        let after = system_counts(&buffer[..n]).unwrap();
        assert!(after.demand_zero.wrapping_sub(n0) > 0);
    }

    #[test]
    fn counts_per_frame_wrap() {
        assert_eq!(per32(10, u32::MAX - 9, 2.0), 10.0);
        assert_eq!(per32(300, 100, 4.0), 50.0);
    }

    /// The process heaps are found and summed.
    #[test]
    fn the_heaps_are_summed() {
        let (n, committed, allocated) = heaps();
        assert!(n >= 1);
        assert!(committed >= allocated && committed > 0);
    }
}

#[cfg(test)]
mod trim_tests {
    use super::*;

    /// The heaps are listed with the process heap among them, biggest first.
    #[test]
    fn heaps_are_listed_with_the_process_heap() {
        let list = heap_list();
        assert!(list.iter().any(|h| h.0), "the process heap is listed");
        assert!(list.windows(2).all(|w| w[0].1 >= w[1].1));
        assert!(list.iter().all(|h| h.1 >= h.2));
    }

    /// A trim gives back what blocks let go left committed in the process
    /// heap (measured: the numbers are printed with `--nocapture`).
    #[test]
    fn a_trim_gives_back_freed_heap_memory() {
        use windows_sys::Win32::System::Memory::{GetProcessHeap, HeapAlloc, HeapFree};
        // SAFETY: plain call.
        let heap = unsafe { GetProcessHeap() };
        const N: usize = 60_000;
        const SIZE: usize = 3000;
        // SAFETY: blocks of the process heap, written and freed here.
        let blocks: Vec<usize> = (0..N)
            .map(|_| unsafe {
                let p = HeapAlloc(heap, 0, SIZE) as *mut u8;
                assert!(!p.is_null());
                p.write_bytes(1, SIZE);
                p as usize
            })
            .collect();
        let held = private_commit();
        for p in blocks {
            // SAFETY: a block of ours from that heap.
            unsafe { HeapFree(heap, 0, p as *const _) };
        }
        let (before, after, us) = trim_now();
        println!(
            "heap trim: {} MB committed with the blocks, {} MB after their release, {} MB after the trim, {:.2} ms",
            held >> 20,
            before >> 20,
            after >> 20,
            us as f64 / 1000.0
        );
        assert!(after <= before + (8 << 20));
    }
}
