//! Denormal floats flushed to zero on the title's threads, as the console
//! runs them (`VICTORY_DENORMALS=flush`), or only looked for
//! (`VICTORY_DENORMALS=check`); off without either.
//!
//! `flush` sets MXCSR's flush-to-zero (results, bit 15) and
//! denormals-are-zero (inputs, bit 6) bits, and only those, on the title's
//! main thread before its entry, on each thread a title image creates (its
//! start routine behind ours, [`title_start`], from `victory-hle`'s
//! `CreateThread`), and on our threads that run title code (the XAsync
//! workers). A Windows thread starts with both off; denormal operands then
//! take a slow path in the FPU (audio tails decaying towards zero, physics
//! near rest). Not exact: results that were denormal become zero, so off by
//! default and measured before it is turned on. Shader math is not touched.
//!
//! `check` changes nothing in the threads' float mode: a sampler thread looks
//! at each such thread's MXCSR once a second (the thread held for the read,
//! `GetThreadContext`) and counts the threads whose denormal-operand flag
//! (DE, bit 1) or underflow flag (UE, bit 4) is set, then clears both
//! (`SetThreadContext`). The counts are said once a minute: if DE is never
//! set, `flush` has nothing to win.
//!
//! From TrustNo1/Darner 5af6989 (trustno1-coder, `DARNER_DENORMALS=flush`),
//! from GIMZZY's larp fork v3.0.0 (`LARP_DENORMALS`) as fitted by the
//! DropItLikeItsHot project; the same idea in Nesyth/ReVIctory-RT f8d7cddb82.
//! Changed from there: the `check` mode and its counts.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// MXCSR's flush-to-zero and denormals-are-zero bits.
pub const FTZ_DAZ: u32 = 0x8000 | 0x0040;
/// MXCSR's denormal-operand and underflow flags.
const DE: u32 = 1 << 1;
const UE: u32 = 1 << 4;

/// What the switch asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    Flush,
    Check,
}

/// `VICTORY_DENORMALS` (its value): `flush` or `check`; anything else off.
pub fn mode_of(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        Some(v) if v.eq_ignore_ascii_case("flush") => Mode::Flush,
        Some(v) if v.eq_ignore_ascii_case("check") => Mode::Check,
        _ => Mode::Off,
    }
}

/// Read once; said once in the log when on.
pub fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = mode_of(std::env::var("VICTORY_DENORMALS").ok().as_deref());
        let line = match mode {
            Mode::Off => return mode,
            Mode::Flush => "the title's threads flush denormal floats to zero as on the console (VICTORY_DENORMALS=flush: \
                            MXCSR FTZ+DAZ on its main thread, the threads its images create, our XAsync workers); \
                            from TrustNo1/Darner 5af6989",
            Mode::Check => "the title's threads are looked at for denormal floats once a second, their float mode \
                            unchanged (VICTORY_DENORMALS=check); from TrustNo1/Darner 5af6989",
        };
        tracing::info!("{line}");
        println!("{line}");
        mode
    })
}

/// Whether the title's `CreateThread` is to be ours (`victory-hle`).
pub fn wraps_threads() -> bool {
    mode() != Mode::Off
}

/// The calling thread's MXCSR.
#[cfg(target_arch = "x86_64")]
fn mxcsr() -> u32 {
    let mut csr = 0u32;
    // SAFETY: stores this thread's SSE control word into our local.
    unsafe { std::arch::asm!("stmxcsr [{}]", in(reg) &raw mut csr, options(nostack, preserves_flags)) };
    csr
}

/// [`FTZ_DAZ`] on for the calling thread; nothing else changes.
#[cfg(target_arch = "x86_64")]
pub fn set_ftz_daz() {
    let csr = mxcsr() | FTZ_DAZ;
    // SAFETY: loads this thread's SSE control word with only the two
    // denormal bits added.
    unsafe { std::arch::asm!("ldmxcsr [{}]", in(reg) &raw const csr, options(nostack, preserves_flags)) };
}

/// Threads given the mode (`flush`) or put under the sampler (`check`).
static THREADS: AtomicU64 = AtomicU64::new(0);

/// Called on a thread of ours or the title's before it runs title code.
#[cfg(windows)]
pub fn title_thread() {
    match mode() {
        Mode::Off => return,
        Mode::Flush => set_ftz_daz(),
        Mode::Check => check::watch(),
    }
    let n = THREADS.fetch_add(1, Ordering::Relaxed) + 1;
    if mode() == Mode::Flush && n.is_power_of_two() {
        tracing::info!(threads = n, "denormals flushed to zero on the title's threads (VICTORY_DENORMALS=flush)");
    }
}

/// A title thread's start routine and its parameter, for [`title_start`].
#[cfg(windows)]
pub struct Start {
    pub start: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32,
    pub parameter: *mut std::ffi::c_void,
}

/// Where a thread a title image creates starts under [`wraps_threads`]: the
/// mode first ([`title_thread`]), then the title's own start routine. Its
/// parameter is a `Box<Start>` made into a raw pointer (freed here).
///
/// # Safety
/// `start` came from `Box::into_raw(Box<Start>)`, for this thread alone.
#[cfg(windows)]
pub unsafe extern "system" fn title_start(start: *mut std::ffi::c_void) -> u32 {
    // SAFETY: by the caller.
    let Start { start, parameter } = *unsafe { Box::from_raw(start.cast::<Start>()) };
    title_thread();
    // SAFETY: the title's start routine and parameter, as it gave them.
    unsafe { start(parameter) }
}

#[cfg(windows)]
mod check {
    use std::sync::Mutex;
    use std::sync::atomic::Ordering;
    use std::time::{Duration, Instant};

    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, WAIT_TIMEOUT};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        CONTEXT, CONTEXT_FLOATING_POINT_AMD64, GetThreadContext, SetThreadContext,
    };
    use windows_sys::Win32::System::Threading::{
        GetCurrentThreadId, OpenThread, ResumeThread, SuspendThread, THREAD_GET_CONTEXT, THREAD_QUERY_LIMITED_INFORMATION,
        THREAD_SET_CONTEXT, THREAD_SUSPEND_RESUME, WaitForSingleObject,
    };

    use super::{DE, UE};

    /// The right to wait for the thread's end.
    const SYNCHRONIZE: u32 = 0x0010_0000;

    /// The threads looked at (handles of ours, as integers).
    static WATCHED: Mutex<Vec<usize>> = Mutex::new(Vec::new());

    /// `GetThreadContext` wants a 16-byte aligned context.
    #[repr(C, align(16))]
    struct Aligned(CONTEXT);

    /// Puts the calling thread under the sampler (started with the first).
    pub(super) fn watch() {
        // SAFETY: opens the calling thread by its id, for our own handle.
        let handle = unsafe {
            OpenThread(
                THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_SET_CONTEXT | THREAD_QUERY_LIMITED_INFORMATION | SYNCHRONIZE,
                0,
                GetCurrentThreadId(),
            )
        };
        if handle.is_null() {
            return;
        }
        static SAMPLER: std::sync::Once = std::sync::Once::new();
        SAMPLER.call_once(|| {
            let _ = std::thread::Builder::new().name("victory denormals check".into()).spawn(sample);
        });
        WATCHED.lock().unwrap_or_else(|e| e.into_inner()).push(handle as usize);
    }

    /// One look at `thread`: its DE and UE flags, cleared if set. Between
    /// the hold and the release only system calls that take no user-mode
    /// lock (the thread may hold the heap's).
    pub(super) fn look(thread: HANDLE) -> Option<u32> {
        let mut context = Aligned(
            // SAFETY: a plain C struct; zero is a valid value.
            unsafe { std::mem::zeroed() },
        );
        context.0.ContextFlags = CONTEXT_FLOATING_POINT_AMD64;
        // SAFETY: our handle with the rights asked; the context is ours and
        // aligned; the thread is resumed on every path.
        unsafe {
            if SuspendThread(thread) == u32::MAX {
                return None;
            }
            let mut flags = None;
            if GetThreadContext(thread, &mut context.0) != 0 {
                let csr = context.0.MxCsr;
                flags = Some(csr & (DE | UE));
                if csr & (DE | UE) != 0 {
                    context.0.MxCsr = csr & !(DE | UE);
                    // (The float state as read, the two flags cleared.)
                    context.0.Anonymous.FltSave.MxCsr = context.0.MxCsr;
                    SetThreadContext(thread, &context.0);
                }
            }
            ResumeThread(thread);
            flags
        }
    }

    /// Once a second, each watched thread; once a minute, the counts.
    fn sample() {
        let (mut looks, mut de, mut ue) = (0u64, 0u64, 0u64);
        let mut said = Instant::now();
        loop {
            std::thread::sleep(Duration::from_secs(1));
            let mut watched = WATCHED.lock().unwrap_or_else(|e| e.into_inner());
            watched.retain(|&thread| {
                let thread = thread as HANDLE;
                // SAFETY: our handle.
                if unsafe { WaitForSingleObject(thread, 0) } != WAIT_TIMEOUT {
                    // SAFETY: ours, ended.
                    unsafe { CloseHandle(thread) };
                    return false;
                }
                if let Some(flags) = look(thread) {
                    looks += 1;
                    de += u64::from(flags & DE != 0);
                    ue += u64::from(flags & UE != 0);
                }
                true
            });
            let threads = watched.len();
            drop(watched);
            if said.elapsed() >= Duration::from_secs(60) {
                said = Instant::now();
                tracing::info!(
                    threads,
                    watched_ever = super::THREADS.load(Ordering::Relaxed),
                    looks,
                    denormal_operands = de,
                    underflows = ue,
                    "denormal floats on the title's threads (VICTORY_DENORMALS=check): looks (a thread a second), \
                     looks that found the DE flag set (a denormal operand since the last look), the UE flag \
                     (a result flushed or made denormal); since start"
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_off_unless_asked() {
        assert_eq!(mode_of(None), Mode::Off);
        assert_eq!(mode_of(Some("0")), Mode::Off);
        assert_eq!(mode_of(Some("1")), Mode::Off);
        assert_eq!(mode_of(Some(" flush ")), Mode::Flush);
        assert_eq!(mode_of(Some("check")), Mode::Check);
    }

    /// The check's look at another thread: a denormal operand there sets DE,
    /// the look sees it and clears it, the next look sees nothing.
    #[cfg(windows)]
    #[test]
    fn the_check_sees_and_clears_the_flag() {
        use std::sync::mpsc::channel;
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Threading::{
            GetCurrentThreadId, OpenThread, THREAD_GET_CONTEXT, THREAD_SET_CONTEXT, THREAD_SUSPEND_RESUME,
        };
        let (to_main, from_thread) = channel();
        let (to_thread, from_main) = channel::<()>();
        let thread = std::thread::spawn(move || {
            let tiny = std::hint::black_box(f32::from_bits(1));
            std::hint::black_box(tiny * 2.0);
            // SAFETY: opens the calling thread for the test's looks.
            let handle = unsafe {
                OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_SET_CONTEXT, 0, GetCurrentThreadId())
            };
            to_main.send(handle as usize).unwrap();
            from_main.recv().unwrap();
            mxcsr()
        });
        let handle = from_thread.recv().unwrap() as windows_sys::Win32::Foundation::HANDLE;
        assert!(!handle.is_null());
        assert_eq!(check::look(handle).map(|f| f & DE), Some(DE));
        assert_eq!(check::look(handle).map(|f| f & DE), Some(0));
        to_thread.send(()).unwrap();
        assert_eq!(thread.join().unwrap() & DE, 0, "cleared in the thread itself");
        // SAFETY: ours.
        unsafe { CloseHandle(handle) };
    }

    /// FTZ+DAZ on a thread: a denormal input reads as zero, a result that
    /// would be denormal is zero; the thread's other bits are kept.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn flush_sets_only_the_two_bits_and_flushes() {
        std::thread::spawn(|| {
            let before = mxcsr();
            let tiny = std::hint::black_box(f32::from_bits(1)); // the smallest denormal
            assert_ne!(std::hint::black_box(tiny * 2.0), 0.0, "Windows starts threads without FTZ/DAZ");
            set_ftz_daz();
            assert_eq!(mxcsr() & !(DE | UE | 0x3f), (before | FTZ_DAZ) & !(DE | UE | 0x3f));
            assert_eq!(std::hint::black_box(tiny * 2.0), 0.0);
            let small = std::hint::black_box(f32::MIN_POSITIVE);
            assert_eq!(std::hint::black_box(small * 0.5), 0.0);
        })
        .join()
        .unwrap();
    }
}
