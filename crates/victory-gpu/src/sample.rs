//! An in-process sampling profiler that needs no administrator rights
//! (`VICTORY_SAMPLE=1`, off by default): where chosen threads of ours spend
//! their time, function by function, during a window of the run.
//!
//! A thread of its own, at high priority, wakes every `VICTORY_SAMPLE_US`
//! microseconds (default 1000) and, for each target thread in turn, suspends
//! it, reads its registers, unwinds its stack with the x64 unwind data of the
//! loaded modules (`RtlVirtualUnwind`, at most [`DEPTH`] frames) into an array
//! on the sampler's own stack, and resumes it. Only then is the stack copied
//! into a buffer reserved before the window opens.
//!
//! Switches:
//! - `VICTORY_SAMPLE=1`: on.
//! - `VICTORY_SAMPLE_US`: the interval, microseconds (default 1000, at least 100).
//! - `VICTORY_SAMPLE_AFTER_S`: when the window opens, seconds after the title
//!   starts (default 95: the open world).
//! - `VICTORY_SAMPLE_FOR_S`: how long it lasts, seconds (default 30).
//! - `VICTORY_SAMPLE_THREADS`: comma list of thread-name prefixes (`title`: the
//!   title's own named threads); `submit`
//!   stands for the threads that prepare submissions (those that begin a
//!   `Host::submit`, `host::clock`). Default `submit,victory-relay,victory-land`.
//!   Other useful names: `victory-submit` (`VICTORY_ASYNC_SUBMIT=1`),
//!   `victory-send`, `victory-card`, `victory-wide`.
//! - `VICTORY_SAMPLE_OUT`: the file written (or a folder to write it in).
//!   Default `%LOCALAPPDATA%\VIctory\samples\samples-<unix seconds>.txt`.
//! - `VICTORY_SAMPLE_MB`: the buffer reserved for raw stacks (default 64).
//!   Pages are committed by Windows as they are written; when it is full the
//!   rest of the window's samples are counted as dropped.
//!
//! The file is text (format in [`Profile`]): the window, the frames the
//! title began in it, every loaded module with its base, size and path, the
//! threads with their sample counts, and the stacks counted. `victory samples
//! <file>` names the addresses with the symbol files beside the modules
//! (dbghelp) and prints, per thread, the functions by self and by inclusive
//! samples (`report`).
//!
//! What is safe while a thread is suspended: it may hold the process heap's
//! lock, the loader lock, a Rust lock of ours, the dynamic function tables'
//! lock... so the sampler, between `SuspendThread` and `ResumeThread`, makes
//! only system calls that take no user-mode lock (`GetThreadContext`), reads
//! memory (the thread's stack, the modules' unwind tables, a table of
//! modules built beforehand) and writes to arrays on its own stack. It does
//! not call `RtlLookupFunctionEntry` (which may take the dynamic function
//! tables' lock, and the loader's inverted table lock on some Windows
//! versions): function entries are found by a binary search in each
//! module's own exception directory, read from a table made while no thread
//! is held. `RtlVirtualUnwind` itself only decodes unwind data and reads the
//! stack. Modules are held loaded (a reference each) while the table names
//! them; it is made again every second, outside any hold, so modules loaded
//! later are found too. Code outside any module (the title's image, mapped by
//! our loader without a function table, and generated thunks) ends a stack:
//! the frames kept are ours and the system's, from the leaf down to the
//! first such frame, which is where the time of our functions is told.
//!
//! Cost: each sample holds the thread some microseconds (the hold is
//! measured and logged at the end), and the sampler takes part of one core.
//! With the default threads at 1 ms, expect a few percent fewer frames per
//! second; the goal is where the time goes, not how much there is.

mod report;

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::{Duration, Instant};

use windows_sys::Wdk::System::Threading::{NtQueryInformationThread, ThreadBasicInformation};
use windows_sys::Win32::Foundation::{CloseHandle, FreeLibrary, HANDLE, HMODULE, INVALID_HANDLE_VALUE, LocalFree, WAIT_OBJECT_0};
use windows_sys::Win32::System::Diagnostics::Debug::{
    CONTEXT, CONTEXT_CONTROL_AMD64, CONTEXT_INTEGER_AMD64, GetThreadContext, IMAGE_RUNTIME_FUNCTION_ENTRY, RtlVirtualUnwind,
    UNW_FLAG_NHANDLER,
};
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
};
use windows_sys::Win32::System::LibraryLoader::{
    GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GetModuleHandleExW,
};
use windows_sys::Win32::System::ProcessStatus::{K32EnumProcessModules, K32GetModuleFileNameExW, K32GetModuleInformation, MODULEINFO};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentProcessId, GetCurrentThread, GetCurrentThreadId, GetThreadDescription, OpenThread,
    ResumeThread, SetThreadPriority, SuspendThread, THREAD_GET_CONTEXT, THREAD_PRIORITY_HIGHEST, THREAD_QUERY_INFORMATION,
    THREAD_SUSPEND_RESUME, WaitForSingleObject,
};

pub use report::{Profile, ProfileModule, ProfileStack, ProfileThread, analyse, analyse_callers, callers, report};

/// The most frames kept of one stack.
pub const DEPTH: usize = 32;

/// The token of `VICTORY_SAMPLE_THREADS` for the threads that prepare
/// submissions.
const SUBMIT: &str = "submit";

/// Whether threads that prepare submissions should say so ([`mark_submitting`]).
static WANTED: AtomicBool = AtomicBool::new(false);
/// The ids of the threads that prepared a submission (0: free).
static MARKED: [AtomicU32; 8] = [const { AtomicU32::new(0) }; 8];

thread_local! {
    static MARKED_HERE: Cell<bool> = const { Cell::new(false) };
}

/// Called where a submission begins: with the profiler on, this thread is
/// one it may sample (`submit`). One load of a static otherwise.
#[inline]
pub(crate) fn mark_submitting() {
    if WANTED.load(Ordering::Relaxed) {
        mark_here();
    }
}

#[cold]
fn mark_here() {
    if MARKED_HERE.with(|m| m.replace(true)) {
        return;
    }
    // SAFETY: plain query.
    let me = unsafe { GetCurrentThreadId() };
    for slot in &MARKED {
        match slot.compare_exchange(0, me, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return,
            Err(id) if id == me => return,
            Err(_) => {}
        }
    }
}

fn marked(id: u32) -> bool {
    MARKED.iter().any(|m| m.load(Ordering::Relaxed) == id)
}

/// What one sampling is asked to do.
#[derive(Clone, Debug)]
pub struct Options {
    pub interval: Duration,
    /// From [`start`] to the window.
    pub after: Duration,
    pub window: Duration,
    /// Thread-name prefixes ([`SUBMIT`] for the submitting threads).
    pub threads: Vec<String>,
    pub out: PathBuf,
    /// Words of the raw stack buffer.
    pub buffer_words: usize,
}

impl Options {
    /// What the `VICTORY_SAMPLE*` variables ask for, if `VICTORY_SAMPLE` is on.
    pub fn from_env() -> Option<Options> {
        if !crate::switch::on("VICTORY_SAMPLE") {
            return None;
        }
        let var = |name: &str| std::env::var(name).ok().filter(|v| !v.trim().is_empty());
        let number = |name: &str, default: f64| var(name).and_then(|v| v.trim().parse::<f64>().ok()).filter(|v| *v >= 0.0).unwrap_or(default);
        let interval = Duration::from_micros(number("VICTORY_SAMPLE_US", 1000.0).max(100.0) as u64);
        let after = Duration::from_secs_f64(number("VICTORY_SAMPLE_AFTER_S", 95.0));
        let window = Duration::from_secs_f64(number("VICTORY_SAMPLE_FOR_S", 30.0).max(0.1));
        let threads = parse_threads(var("VICTORY_SAMPLE_THREADS").as_deref());
        let buffer_words = (number("VICTORY_SAMPLE_MB", 64.0).max(1.0) as usize) << 17;
        let out = output_path(var("VICTORY_SAMPLE_OUT").map(PathBuf::from));
        Some(Options { interval, after, window, threads, out, buffer_words })
    }
}

/// The prefixes of `VICTORY_SAMPLE_THREADS`.
fn parse_threads(list: Option<&str>) -> Vec<String> {
    let list = list.unwrap_or("submit,victory-relay,victory-land");
    list.split(',').map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned).collect()
}

/// Where the file goes: the path asked for (inside it, if it is a folder),
/// else `%LOCALAPPDATA%\VIctory\samples`.
fn output_path(asked: Option<PathBuf>) -> PathBuf {
    let name = format!(
        "samples-{}.txt",
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())
    );
    match asked {
        Some(p) if p.is_dir() => p.join(name),
        Some(p) => p,
        None => std::env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir)
            .join("VIctory")
            .join("samples")
            .join(name),
    }
}

/// With `VICTORY_SAMPLE=1`, starts the sampler: it waits for the window,
/// samples, writes the file and logs what it found. Called once, as the
/// title starts.
pub fn start() {
    let Some(options) = Options::from_env() else {
        return;
    };
    if options.threads.iter().any(|t| t == SUBMIT) {
        WANTED.store(true, Ordering::Relaxed);
    }
    tracing::info!(
        after_s = options.after.as_secs_f64(),
        for_s = options.window.as_secs_f64(),
        interval_us = options.interval.as_micros() as u64,
        threads = %options.threads.join(","),
        file = %options.out.display(),
        "stack sampling asked for (VICTORY_SAMPLE)"
    );
    let spawned = std::thread::Builder::new().name("victory-sampler".into()).spawn(move || {
        std::thread::sleep(options.after);
        run(&options, crate::frames_begun);
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "no thread for the stack sampler");
    }
}

/// Samples, writes the file and logs the counts.
fn run(options: &Options, frames: fn() -> u64) {
    tracing::info!("stack sampling begins");
    let (profile, cost) = record(options, frames);
    for t in &profile.threads {
        tracing::info!(thread = t.id, name = %t.name, samples = t.samples, "stack samples of a thread");
    }
    tracing::info!(
        rounds = profile.rounds,
        frames = profile.frames,
        window_ms = profile.window_ms,
        dropped = profile.dropped,
        hold_us = cost.hold_us(),
        sampler_core_percent = cost.core_percent(profile.window_ms),
        "stack sampling ended: each sample held its thread hold_us on average"
    );
    match write_file(&profile, &options.out) {
        Ok(()) => tracing::info!(file = %options.out.display(), "stack samples written: victory samples <file> names them"),
        Err(e) => tracing::warn!(file = %options.out.display(), error = %e, "stack samples not written"),
    }
}

fn write_file(profile: &Profile, path: &Path) -> std::io::Result<()> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
    profile.write(&mut out)?;
    out.flush()
}

/// What sampling cost.
#[derive(Default)]
pub(crate) struct Cost {
    samples: u64,
    held: Duration,
    busy: Duration,
}

impl Cost {
    fn hold_us(&self) -> f64 {
        if self.samples == 0 { 0.0 } else { self.held.as_secs_f64() * 1e6 / self.samples as f64 }
    }

    fn core_percent(&self, window_ms: f64) -> f64 {
        if window_ms <= 0.0 { 0.0 } else { self.busy.as_secs_f64() * 1e5 / window_ms }
    }
}

/// One `RUNTIME_FUNCTION` of a module's exception directory.
#[repr(C)]
#[derive(Clone, Copy)]
struct RuntimeFunction {
    begin: u32,
    end: u32,
    unwind: u32,
}

/// A loaded module, held loaded while this lives.
struct Module {
    base: u64,
    end: u64,
    functions: *const RuntimeFunction,
    count: usize,
    path: String,
    handle: HMODULE,
}

impl Drop for Module {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: the reference taken in `Modules::now`.
            unsafe { FreeLibrary(self.handle) };
        }
    }
}

/// The loaded modules, by base, with their function tables.
struct Modules(Vec<Module>);

impl Modules {
    fn now() -> Modules {
        let mut handles: Vec<HMODULE> = vec![std::ptr::null_mut(); 1024];
        let mut needed = 0u32;
        // SAFETY: our own process; the buffer and its size in bytes.
        let process = unsafe { GetCurrentProcess() };
        loop {
            let bytes = (handles.len() * size_of::<HMODULE>()) as u32;
            // SAFETY: as above.
            if unsafe { K32EnumProcessModules(process, handles.as_mut_ptr(), bytes, &mut needed) } == 0 {
                return Modules(Vec::new());
            }
            if needed as usize <= handles.len() * size_of::<HMODULE>() {
                handles.truncate(needed as usize / size_of::<HMODULE>());
                break;
            }
            handles.resize(needed as usize / size_of::<HMODULE>() + 16, std::ptr::null_mut());
        }
        let mut modules = Vec::with_capacity(handles.len());
        for h in handles {
            // SAFETY: zeroed is a valid MODULEINFO; plain queries of a module
            // listed a moment ago (they fail if it went away).
            let mut info: MODULEINFO = unsafe { std::mem::zeroed() };
            if unsafe { K32GetModuleInformation(process, h, &mut info, size_of::<MODULEINFO>() as u32) } == 0 {
                continue;
            }
            // A reference of our own, so it stays while the table names it.
            let mut held: HMODULE = std::ptr::null_mut();
            // SAFETY: an address inside the module; takes one reference.
            if unsafe { GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, info.lpBaseOfDll as *const u16, &mut held) } == 0
                || held != h
            {
                if !held.is_null() {
                    // SAFETY: the reference just taken.
                    unsafe { FreeLibrary(held) };
                }
                continue;
            }
            let mut path = [0u16; 1024];
            // SAFETY: the buffer's length is passed.
            let len = unsafe { K32GetModuleFileNameExW(process, h, path.as_mut_ptr(), path.len() as u32) } as usize;
            let base = info.lpBaseOfDll as u64;
            // SAFETY: the module is loaded and held: its headers are mapped.
            let (functions, count) = unsafe { exception_directory(base as usize, info.SizeOfImage as usize) };
            modules.push(Module {
                base,
                end: base + u64::from(info.SizeOfImage),
                functions,
                count,
                path: String::from_utf16_lossy(&path[..len.min(path.len())]),
                handle: held,
            });
        }
        modules.sort_by_key(|m| m.base);
        Modules(modules)
    }

    /// The function entry that covers `pc`, and its module's base. Reads
    /// memory only: safe while another thread is held.
    fn function(&self, pc: u64) -> Option<(*const RuntimeFunction, u64)> {
        let i = self.0.partition_point(|m| m.base <= pc).checked_sub(1)?;
        let m = &self.0[i];
        if pc >= m.end || m.count == 0 {
            return None;
        }
        let rva = (pc - m.base) as u32;
        // SAFETY: the module is held and its table has `count` entries.
        let table = unsafe { std::slice::from_raw_parts(m.functions, m.count) };
        let j = table.partition_point(|f| f.begin <= rva).checked_sub(1)?;
        let mut f = &table[j];
        if rva >= f.end {
            return None;
        }
        // An entry that points to another (the low bit of its unwind data).
        if f.unwind & 1 != 0 {
            // SAFETY: inside the module's image.
            f = unsafe { &*((m.base + u64::from(f.unwind & !1)) as *const RuntimeFunction) };
        }
        Some((f as *const RuntimeFunction, m.base))
    }
}

/// A PE32+ image's exception directory: its entries and their count.
///
/// # Safety
/// `base` is a loaded image of `size` bytes, its headers mapped.
unsafe fn exception_directory(base: usize, size: usize) -> (*const RuntimeFunction, usize) {
    let none = (std::ptr::null(), 0);
    // SAFETY: inside the mapped headers, each offset checked against the image.
    unsafe {
        if size < 0x40 || (base as *const u16).read_unaligned() != 0x5a4d {
            return none;
        }
        let nt = ((base + 0x3c) as *const u32).read_unaligned() as usize;
        if nt + 24 + 144 > size || ((base + nt) as *const u32).read_unaligned() != 0x4550 {
            return none;
        }
        let optional = base + nt + 24;
        if (optional as *const u16).read_unaligned() != 0x20b || ((optional + 108) as *const u32).read_unaligned() <= 3 {
            return none;
        }
        let rva = ((optional + 112 + 3 * 8) as *const u32).read_unaligned() as usize;
        let bytes = ((optional + 112 + 3 * 8 + 4) as *const u32).read_unaligned() as usize;
        if rva == 0 || rva + bytes > size {
            return none;
        }
        ((base + rva) as *const RuntimeFunction, bytes / size_of::<RuntimeFunction>())
    }
}

/// `GetThreadContext` and `RtlVirtualUnwind` want a 16-byte aligned context.
#[repr(C, align(16))]
struct Aligned(CONTEXT);

/// Unwinds from `context` into `out`; returns the frames written. Reads the
/// stack between `low` and `high` and the modules' unwind data only; takes
/// no lock and allocates nothing.
fn walk(context: &mut CONTEXT, low: u64, high: u64, modules: &Modules, out: &mut [u64; DEPTH]) -> usize {
    let mut n = 0;
    out[n] = context.Rip;
    n += 1;
    while n < DEPTH {
        let rsp = context.Rsp;
        if rsp < low || rsp + 8 > high {
            break;
        }
        match modules.function(context.Rip) {
            Some((entry, base)) => {
                let (mut data, mut frame) = (std::ptr::null_mut::<c_void>(), 0u64);
                // SAFETY: `entry` is an entry of the image at `base` covering
                // `Rip`; the context is our copy; the stack lies between `low`
                // and `high` of a thread that is held.
                unsafe {
                    RtlVirtualUnwind(
                        UNW_FLAG_NHANDLER,
                        base,
                        context.Rip,
                        entry.cast::<IMAGE_RUNTIME_FUNCTION_ENTRY>(),
                        context,
                        &mut data,
                        &mut frame,
                        std::ptr::null_mut(),
                    )
                };
            }
            // A function with no entry is a leaf at its top: its return
            // address is on top of the stack. Further down, code we have no
            // entry for (the title's) ends the walk.
            None if n == 1 => {
                // SAFETY: `rsp` is inside the held thread's stack.
                context.Rip = unsafe { (rsp as *const u64).read() };
                context.Rsp = rsp + 8;
            }
            None => break,
        }
        if context.Rip == 0 || context.Rsp <= rsp {
            break;
        }
        out[n] = context.Rip;
        n += 1;
    }
    n
}

/// A thread sampled.
struct Target {
    id: u32,
    handle: HANDLE,
    /// Its thread environment block: the stack's base at +8, its limit at +0x10.
    teb: *const u64,
    /// Its place in the profile's threads.
    slot: usize,
    gone: bool,
}

impl Drop for Target {
    fn drop(&mut self) {
        // SAFETY: opened in `find_targets`.
        unsafe { CloseHandle(self.handle) };
    }
}

/// `THREAD_BASIC_INFORMATION`.
#[repr(C)]
struct BasicInfo {
    exit_status: i32,
    teb: *const u64,
    client_id: [usize; 2],
    affinity: usize,
    priority: i32,
    base_priority: i32,
}

fn thread_name(handle: HANDLE) -> String {
    let mut name = std::ptr::null_mut();
    // SAFETY: the system allocates the string; freed with LocalFree.
    unsafe {
        if GetThreadDescription(handle, &mut name) < 0 || name.is_null() {
            return String::new();
        }
        let len = (0..).take_while(|&i| *name.add(i) != 0).count();
        let text = String::from_utf16_lossy(std::slice::from_raw_parts(name, len));
        LocalFree(name.cast::<c_void>());
        text
    }
}

/// Whether a thread is one of those asked for. `title` stands for the threads
/// not of ours (not named `victory-...`, `dstorage`, `D3D...`, `uploads...`): the title's own threads, unnamed ones included.
fn wanted(prefixes: &[String], id: u32, name: &str) -> bool {
    prefixes.iter().any(|p| {
        if p == SUBMIT {
            marked(id)
        } else if p == "title" {
            !name.starts_with("victory") && !name.starts_with("dstorage") && !name.starts_with("D3D") && !name.starts_with("uploads")
        } else {
            name.starts_with(p.as_str())
        }
    })
}

/// Opens the threads asked for that are not open yet.
fn find_targets(prefixes: &[String], targets: &mut Vec<Target>, threads: &mut Vec<ProfileThread>) {
    // SAFETY: plain queries and a snapshot of the system's threads.
    let (me, process, snapshot) =
        unsafe { (GetCurrentThreadId(), GetCurrentProcessId(), CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0)) };
    if snapshot == INVALID_HANDLE_VALUE {
        return;
    }
    // SAFETY: zeroed is a valid THREADENTRY32; its size is set before use.
    let mut entry: THREADENTRY32 = unsafe { std::mem::zeroed() };
    entry.dwSize = size_of::<THREADENTRY32>() as u32;
    // SAFETY: an open snapshot, a sized entry.
    let mut more = unsafe { Thread32First(snapshot, &mut entry) } != 0;
    while more {
        let id = entry.th32ThreadID;
        if entry.th32OwnerProcessID == process && id != me && !targets.iter().any(|t| t.id == id && !t.gone) {
            // SAFETY: a thread of our own process.
            let handle = unsafe { OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, 0, id) };
            if !handle.is_null() {
                let name = thread_name(handle);
                let mut info = BasicInfo { exit_status: 0, teb: std::ptr::null(), client_id: [0; 2], affinity: 0, priority: 0, base_priority: 0 };
                // SAFETY: writes `info`, whose layout is the system's.
                let status = unsafe {
                    NtQueryInformationThread(
                        handle,
                        ThreadBasicInformation,
                        (&raw mut info).cast(),
                        size_of::<BasicInfo>() as u32,
                        std::ptr::null_mut(),
                    )
                };
                if wanted(prefixes, id, &name) && status == 0 && !info.teb.is_null() {
                    let slot = threads.len();
                    threads.push(ProfileThread { id, name, samples: 0 });
                    targets.push(Target { id, handle, teb: info.teb, slot, gone: false });
                } else {
                    // SAFETY: opened above.
                    unsafe { CloseHandle(handle) };
                }
            }
        }
        // SAFETY: as above.
        more = unsafe { Thread32Next(snapshot, &mut entry) } != 0;
    }
    // SAFETY: opened above.
    unsafe { CloseHandle(snapshot) };
}

/// Holds `target` long enough to unwind its stack into `out`; the frames
/// written (0: not sampled). Between the suspend and the resume: one system
/// call, memory reads, writes to `out` and `context`.
fn sample_one(target: &Target, modules: &Modules, out: &mut [u64; DEPTH]) -> Option<usize> {
    // SAFETY: zeroed is a valid CONTEXT.
    let mut context = Aligned(unsafe { std::mem::zeroed() });
    context.0.ContextFlags = CONTEXT_CONTROL_AMD64 | CONTEXT_INTEGER_AMD64;
    // SAFETY: a thread of this process that is not this one; nothing below
    // until `ResumeThread` takes a lock or allocates. The TEB stays while the
    // thread is held (it cannot exit then).
    unsafe {
        if SuspendThread(target.handle) == u32::MAX {
            return None;
        }
        let n = if GetThreadContext(target.handle, &mut context.0) != 0 {
            let high = target.teb.add(1).read_volatile();
            let low = target.teb.add(2).read_volatile();
            walk(&mut context.0, low, high, modules, out)
        } else {
            0
        };
        ResumeThread(target.handle);
        Some(n)
    }
}

/// Samples the threads asked for over the window; what was found, and what
/// it cost.
pub(crate) fn record(options: &Options, frames: fn() -> u64) -> (Profile, Cost) {
    // SAFETY: this thread's own priority.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) };
    let mut buffer: Vec<u64> = Vec::with_capacity(options.buffer_words.max(4 * (DEPTH + 2)));
    let mut threads: Vec<ProfileThread> = Vec::new();
    let mut targets: Vec<Target> = Vec::new();
    let mut seen: BTreeMap<u64, (u64, String)> = BTreeMap::new();
    let mut cost = Cost::default();
    let mut dropped = 0u64;
    let mut rounds = 0u64;
    let mut modules = Modules(Vec::new());
    let mut refresh_at = Instant::now();
    let first_frame = frames();
    let began = Instant::now();
    let mut next = began;
    while began.elapsed() < options.window {
        let now = Instant::now();
        if now >= refresh_at {
            // Nothing is held here: allocation and the loader are allowed.
            refresh_at = now + Duration::from_secs(1);
            modules = Modules::now();
            for m in &modules.0 {
                seen.entry(m.base).or_insert_with(|| (m.end - m.base, m.path.clone()));
            }
            for t in targets.iter_mut() {
                // SAFETY: an open thread handle.
                if !t.gone && unsafe { WaitForSingleObject(t.handle, 0) } == WAIT_OBJECT_0 {
                    t.gone = true;
                }
            }
            targets.retain(|t| !t.gone);
            find_targets(&options.threads, &mut targets, &mut threads);
        }
        let round = Instant::now();
        for t in &targets {
            if buffer.capacity() - buffer.len() < DEPTH + 2 {
                dropped += 1;
                continue;
            }
            let mut stack = [0u64; DEPTH];
            let held = Instant::now();
            let n = sample_one(t, &modules, &mut stack);
            cost.held += held.elapsed();
            let Some(n) = n else { continue };
            cost.samples += 1;
            threads[t.slot].samples += 1;
            // Within the capacity reserved: no allocation.
            buffer.push(t.slot as u64);
            buffer.push(n as u64);
            buffer.extend_from_slice(&stack[..n]);
        }
        rounds += 1;
        cost.busy += round.elapsed();
        next += options.interval;
        let now = Instant::now();
        if next > now {
            std::thread::sleep(next - now);
        } else {
            next = now;
        }
    }
    let window_ms = began.elapsed().as_secs_f64() * 1e3;
    let frames = frames().saturating_sub(first_frame);
    drop(targets);
    drop(modules);
    // Identical stacks counted together.
    let mut counts: HashMap<(usize, &[u64]), u64> = HashMap::new();
    let mut at = 0;
    while at + 2 <= buffer.len() {
        let (slot, n) = (buffer[at] as usize, buffer[at + 1] as usize);
        *counts.entry((slot, &buffer[at + 2..at + 2 + n])).or_default() += 1;
        at += 2 + n;
    }
    let mut stacks: Vec<ProfileStack> =
        counts.into_iter().map(|((thread, frames), count)| ProfileStack { thread, count, frames: frames.to_vec() }).collect();
    stacks.sort_by(|a, b| b.count.cmp(&a.count).then(a.thread.cmp(&b.thread)));
    let profile = Profile {
        interval_us: options.interval.as_micros() as u64,
        window_ms,
        frames,
        rounds,
        dropped,
        modules: seen.into_iter().map(|(base, (size, path))| ProfileModule { base, size, path }).collect(),
        threads,
        stacks,
    };
    (profile, cost)
}

#[cfg(test)]
mod tests;
