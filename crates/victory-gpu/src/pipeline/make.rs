//! Host pipelines are made by workers, not by the title thread that first
//! records a draw with them. Translating a shader and the host driver's
//! compile take from milliseconds to seconds each (structurisation of the
//! biggest compute programs ~0.4 s, some driver compiles 3.4 s), and
//! the title's first world frame wants over 1,200 new pipelines: made
//! on its recording threads, that frame took more than 30 s and the
//! title's GPU watchdog ended the run (decision 0007, "Pipelines made off
//! the title's threads").
//!
//! A first use queues the pipeline and waits for it within a budget per
//! frame, so the cheap ones (menus, one-off passes such as a colour-grading
//! bake) are there at once as before; past the budget a draw or dispatch
//! whose pipeline is not ready is dropped, as an untranslated one is.
//!
//! The default budget is half a second per title frame. A pass the title
//! runs only once and whose pipeline takes longer is lost. Passes over the
//! screen (no vertex input, no depth) have workers and a longer budget of
//! their own ([`screen_budget`]): the title fills its lighting tables with
//! such draws once, at the world's first frame, and behind a world's worth of
//! pipelines they were dropped; that run had no lamps and no diffuse light to
//! its end (run textures-d2, the first after a new translation; Belobug
//! 18e57db8 found the same).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Shader;
use super::host::{GraphicsState, HostPipeline, TargetFormats};

/// The workers and the PC's memory (`VICTORY_PIPELINE_WORKERS_BY_RAM`,
/// `VICTORY_PIPELINE_COMMIT_BRAKE`; both off unless asked).
mod memory;

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Box<GraphicsState>>,
    queue_state: AtomicU8,
    /// Taken by a worker from [`Queue::slow`].
    was_slow: AtomicBool,
    /// Taken by a worker from the resolves' own line ([`Queue::resolves`]).
    /// From fxceless/victory-fork 52dfd12ea.
    as_resolve: AtomicBool,
    /// A per-material ray-tracing resolve (`*:CS_RaytracingResolve`) whose
    /// dispatches are dropped at once while it is being made, never waited
    /// for ([`resolves_not_waited`]). From fxceless/victory-fork 52dfd12ea.
    no_wait: bool,
    made: OnceLock<Option<HostPipeline>>,
    /// Signalled when this pipeline is made, for its own waiters
    /// ([`own_wake`]). From TaynanGT/Vice-Tay 59c47e63a2.
    completion: (Mutex<()>, Condvar),
    /// What identifies it across runs (shader containers and state), and
    /// whether a draw or dispatch has requested it yet.
    key: String,
    used: AtomicBool,
    /// A pass over the screen ([`GraphicsState::screen_pass`]).
    screen: bool,
    /// The formats its state declares for what a draw draws into (zeros
    /// without a graphics state).
    pub(crate) formats: TargetFormats,
    /// The same shaders and state for other formats, bound at a draw
    /// ([`for_formats`]): a chain from the title's pipeline, one link per
    /// set of formats met, never shortened.
    variant: OnceLock<Arc<Pending>>,
    /// Why it is never made: one of its shaders is named in
    /// `VICTORY_LEAVE_OUT` ([`named_left_out`]), or a ray-tracing pass while
    /// ray tracing is off ([`super::ray_tracing::omission`]).
    left_out: Option<&'static str>,
    /// How long draws and dispatches have waited for it so far while it was
    /// not made, in microseconds ([`wait_once`]).
    waited_us: AtomicU64,
    /// Until when (`crate::host::now_ms`) a compile put off for the PC's low
    /// memory is not tried again (`crate::compilemem`).
    retry_at: AtomicU64,
    /// Its build went past the library to the driver's compiler, or
    /// translates a shader afresh ([`compile_begins`]). From
    /// johncitizen/VIctory-NVIDIA c7f3c36e6b.
    compiling: AtomicBool,
    /// When that began (`crate::host::now_ms`), for [`compile_grace`].
    compile_at: AtomicU64,
}

/// The shader hashes in a `VICTORY_LEAVE_OUT` value: 16 hex digits each,
/// comma-separated, any case; anything else is passed over.
fn parse_leave_out(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(|h| h.trim().to_ascii_lowercase())
        .filter(|h| h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit()))
        .collect()
}

/// Shader hashes whose pipelines are left out in every build, release
/// included (`VICTORY_LEAVE_OUT=<16 hex digits>[,..]`, default none;
/// `VICTORY_SKIP_PIPELINES` drops draws in diagnostics builds only). A
/// pipeline with one of them is never made, and its draws and dispatches are
/// dropped at once, as a ray-tracing pass's with ray tracing off. Meant for
/// A/B of costly passes, e.g. the water's two tiled light programs
/// (`CS_TransmissionVolumetrics_Tiled` 5dc3b25986622949 and
/// `_Tiled_LocalLights` 6f225b641c5b0708), which the other forks turn off.
/// From foxhound b364baa70 (crates/victory-gpu/src/pipeline/make.rs).
fn named_left_out(shaders: &[Arc<Shader>]) -> Option<&'static str> {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    let hashes = HASHES.get_or_init(|| {
        let hashes = parse_leave_out(&std::env::var("VICTORY_LEAVE_OUT").unwrap_or_default());
        if !hashes.is_empty() {
            tracing::info!(?hashes, "VICTORY_LEAVE_OUT: pipelines with these shaders are left out");
        }
        hashes
    });
    if !hashes.is_empty() && shaders.iter().any(|s| hashes.contains(&s.hash)) {
        return Some("named in VICTORY_LEAVE_OUT, left out");
    }
    if !motion_blur() && shaders.iter().any(|s| MOTION_BLUR_DOWNSAMPLE.contains(&s.hash.as_str())) {
        return Some("the title's motion blur, left out (VICTORY_MOTION_BLUR=0)");
    }
    None
}

/// Whether `shaders` are one of the per-material ray-tracing resolves
/// (`*:CS_RaytracingResolve`, about a thousand programs).
fn is_resolve(shaders: &[Arc<Shader>]) -> bool {
    let name = b"CS_RaytracingResolve";
    shaders
        .iter()
        .any(|s| s.stage == "compute" && s.container.bytes().windows(name.len()).any(|w| w == name))
}

/// Dispatches dropped because their resolve was still being made
/// ([`Pending::no_wait`]), since the start.
static NOT_WAITED: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_RT_RESOLVE_NO_WAIT` (on unless `0`): a dispatch of a
/// per-material ray-tracing resolve whose pipeline is still being made is
/// dropped at once instead of waiting for it, and those pipelines are made
/// in a line of their own behind the ones draws ask for, by at most three
/// quarters of the workers ([`resolve_limit`]). With ray tracing off they are
/// left out anyway (`ray_tracing`), so this only acts with
/// `VICTORY_BVH_BUILDER=1`.
///
/// Why: there are about a thousand of them and the driver takes seconds for
/// one; a compute dispatch waits up to its budget (8 s a frame,
/// [`compute_budget`]) for its pipeline, and the resolves run every frame,
/// so what one drops is drawn again in the next. fxceless's run 403 (ray
/// tracing on): 279 ms a frame while some were being made against 54 once
/// none was; ours (rt0): 3.8 s a frame at the median, waits of 8,000 ms on
/// compute pipelines. In the one line of requested pipelines every other
/// pipeline a draw asked for stood behind them (fxceless run 405). From
/// fxceless/victory-fork 52dfd12ea (its `no_wait` and `Queue::resolves`).
fn resolves_not_waited() -> bool {
    crate::toggled!("VICTORY_RT_RESOLVE_NO_WAIT")
}

/// How many workers may make ray-tracing resolves at once: all but a quarter
/// of them, which stay free for the pipelines draws ask for. From
/// fxceless/victory-fork 52dfd12ea.
fn resolve_limit() -> usize {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| resolve_limit_of(configured_workers()))
}

fn resolve_limit_of(workers: usize) -> usize {
    (workers - workers / 4).max(1)
}

/// The title's motion-blur velocity downsample, its four variants
/// (`CS_MotionBlurDownSample`, `_VBDOnly`, `_WithVBD`, `_WithVBDAndColor`).
/// Left out, no tile is marked as moving and nothing is blurred; the motion
/// vectors the temporal upscaler reads are kept. Leaving out `CS_MainBlur`
/// instead leaves stale tiles, and `CS_GenBlurArgs` a black shirt (vilocity's
/// camera sweeps). // From vilocity a0aa988cd (there only 51e19585b4753814)
const MOTION_BLUR_DOWNSAMPLE: [&str; 4] = ["9f3ecb8d133084bf", "2a00e6082220d9a5", "51e19585b4753814", "aaabcd7a8ec90db8"];

/// `VICTORY_MOTION_BLUR=0` leaves the title's motion blur out
/// ([`MOTION_BLUR_DOWNSAMPLE`]); unset or anything else keeps it here.
/// Play-VIctory.cmd sets it to 0 (as ProjectLeonida/mandy's launcher leaves
/// the blur out unless `-MotionBlur`, c0e16af85): the Series X runs of
/// 2026-11-30 (x9 to x22) all make `51e19585b4753814`, the title's
/// `advancedGraphics/motionBlur` in its settings.xml was still `true`, and
/// the user saw a constant blur with the blur off in the game's menu.
fn motion_blur() -> bool {
    crate::toggled!("VICTORY_MOTION_BLUR")
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

impl Pending {
    pub(crate) fn new(shaders: Vec<Arc<Shader>>, graphics: Option<Box<GraphicsState>>) -> Pending {
        let mut key = blake3::Hasher::new();
        for s in &shaders {
            key.update(s.stage.as_bytes());
            key.update(s.hash.as_bytes());
            // The sample mask's twin of a pixel shader (its hash is the
            // plain one's); every other key is as before. From
            // trustno1-coder/VIctory-NVIDIA 0938dd9b0.
            if s.masked {
                key.update(b"-mask");
            }
        }
        key.update(graphics.as_ref().map(|g| g.describe()).unwrap_or_default().as_bytes());
        // From fxceless/victory-fork 52dfd12ea.
        let no_wait = resolves_not_waited() && is_resolve(&shaders);
        Pending {
            left_out: named_left_out(&shaders)
                .or_else(|| super::amd_leave_out::left_out(&shaders))
                .or_else(|| super::ray_tracing::omission(&shaders)),
            no_wait,
            as_resolve: AtomicBool::new(false),
            formats: graphics.as_ref().map_or([0; 9], |g| g.formats()),
            variant: OnceLock::new(),
            screen: graphics.as_ref().is_some_and(|g| g.screen_pass()),
            shaders,
            graphics,
            queue_state: AtomicU8::new(NOT_QUEUED),
            was_slow: AtomicBool::new(false),
            made: OnceLock::new(),
            completion: (Mutex::new(()), Condvar::new()),
            key: key.finalize().to_hex()[..32].to_owned(),
            used: AtomicBool::new(false),
            waited_us: AtomicU64::new(0),
            retry_at: AtomicU64::new(0),
            compiling: AtomicBool::new(false),
            compile_at: AtomicU64::new(0),
        }
    }

    pub(super) fn key(&self) -> &str {
        &self.key
    }

    fn make(&self) {
        // Not through `OnceLock::get_or_init`: a worker the driver's compiler
        // crashed under stays inside the call for good (see [`guard_start`]),
        // and anyone else asking would wait for it forever.
        if self.made.get().is_none() {
            crate::memguard::take_deferred();
            let made = if is_bad_key(&self.key) {
                SKIPPED_BAD.fetch_add(1, Ordering::Relaxed);
                tracing::warn!(key = self.key, shaders = ?self.shaders, "not made: the driver's compiler crashed on it before");
                None
            } else {
                let _building = crate::timeline::span("pipeline: build a host pipeline");
                // Marks this build for [`compile_begins`] until it ends.
                let _marked = Building::begin(self);
                let began = Instant::now();
                // A build that panics still completes this entry and wakes
                // its waiters (Filip Michalski's fxceless commit 46da5ee,
                // #1353, hand-ported): it was left unmade, the worker gone
                // and every later wait for it spent in full.
                let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    HostPipeline::new(&self.shaders, self.graphics.as_deref())
                }))
                .unwrap_or_else(|_| {
                    tracing::warn!(key = self.key, shaders = ?self.shaders, "host pipeline build panicked: not made");
                    None
                });
                super::library::note_time(&self.key, began.elapsed().as_millis() as u64);
                made
            };
            // A build that gave nothing because its compile was put off for
            // memory is not recorded as refused: made again later (From
            // trustno1-coder/VIctory-NVIDIA 60a08ef20).
            let deferred = crate::memguard::take_deferred();
            if !settle(&self.made, made, deferred) && self.made.get().is_none() {
                self.defer();
            }
        }
        self.notify_made();
    }

    /// Wakes whoever waits for this pipeline: its own waiters and, for
    /// waits begun on the shared signal, every waiter ([`own_wake`]).
    fn notify_made(&self) {
        for (lock, done) in [&self.completion, &DONE] {
            let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
            done.notify_all();
        }
    }

    /// What a wait for this pipeline sleeps on ([`own_wake`]).
    fn completion(&self) -> &(Mutex<()>, Condvar) {
        if own_wake() { &self.completion } else { &DONE }
    }
}

/// How long a pipeline whose compile the memory guard put off waits before it
/// is tried again.
const RETRY_AFTER_MS: u64 = 1000;

/// Records what a build gave in `slot`, once: true if it was recorded. A build
/// that gave nothing because the memory guard put off its compile (`deferred`)
/// is not recorded: the pipeline is not refused, only not made yet, and the
/// next ask makes it. (A refusal of the host's own is recorded for the run.)
fn settle<T>(slot: &OnceLock<Option<T>>, built: Option<T>, deferred: bool) -> bool {
    if deferred && built.is_none() {
        return false;
    }
    slot.set(built).is_ok()
}

impl Pending {
    /// Whether a compile the memory guard put off waits for its time to be
    /// tried again.
    fn retry_waits(&self) -> bool {
        let at = self.retry_at.load(Ordering::Relaxed);
        at != 0 && crate::host::now_ms() < at
    }

    /// The build was put off for the PC's low memory: queued again by the next
    /// ask after [`RETRY_AFTER_MS`], not recorded as refused.
    fn defer(&self) {
        static SAID: AtomicU64 = AtomicU64::new(0);
        let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
        if n == 1 || n.is_power_of_two() {
            tracing::warn!(
                shaders = ?self.shaders,
                so_far = n,
                "host pipeline not made: the PC is short of memory (memory guard); it is tried again {RETRY_AFTER_MS} ms later, its draws are dropped until then"
            );
        }
        self.retry_at.store(crate::host::now_ms() + RETRY_AFTER_MS, Ordering::Relaxed);
        self.queue_state.store(NOT_QUEUED, Ordering::Relaxed);
    }
}

/// Pipelines not made for being on the list of those the driver's compiler
/// crashes on.
static SKIPPED_BAD: AtomicU64 = AtomicU64::new(0);

/// The keys of the pipelines the driver's compiler crashed on
/// (`warm-bad.txt` beside the pipeline library, one key to a line, then
/// anything; `#` begins a comment), loaded on first use. `VICTORY_WARM_BAD=0`
/// leaves the file unread.
static BAD_KEYS: Mutex<Option<std::collections::HashSet<String>>> = Mutex::new(None);

fn bad_keys<R>(f: impl FnOnce(&mut std::collections::HashSet<String>) -> R) -> R {
    let mut keys = BAD_KEYS.lock().unwrap_or_else(|e| e.into_inner());
    let keys = keys.get_or_insert_with(|| {
        if std::env::var_os("VICTORY_WARM_BAD").is_some_and(|v| v == "0") {
            return Default::default();
        }
        let listed = super::library::folder()
            .and_then(|d| std::fs::read_to_string(d.join("warm-bad.txt")).ok())
            .unwrap_or_default();
        listed
            .lines()
            .filter(|l| !l.trim_start().starts_with('#'))
            .filter_map(|l| l.split_whitespace().next())
            .map(str::to_owned)
            .collect()
    });
    f(keys)
}

fn is_bad_key(key: &str) -> bool {
    bad_keys(|keys| keys.contains(key))
}

#[path = "guard_wide.rs"]
mod guard_wide;

/// Whether the driver's compiler crashes are caught
/// (`VICTORY_COMPILER_GUARD=0`: not; `wide`: more of them, [`guard_wide`]).
fn guard_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COMPILER_GUARD").is_none_or(|v| v != "0"))
}

/// Worker threads that can be told apart by the guard, over the run.
const MAX_SLOTS: usize = 128;
/// Per worker slot: its compile crashed (set in the handler), where.
static CRASHED: [AtomicBool; MAX_SLOTS] = [const { AtomicBool::new(false) }; MAX_SLOTS];
static FAULT_ADDR: [AtomicU64; MAX_SLOTS] = [const { AtomicU64::new(0) }; MAX_SLOTS];
static FAULT_RIP: [AtomicU64; MAX_SLOTS] = [const { AtomicU64::new(0) }; MAX_SLOTS];
/// The exception's code ([`guard_wide`] catches more than one).
static FAULT_CODE: [AtomicU64; MAX_SLOTS] = [const { AtomicU64::new(0) }; MAX_SLOTS];
static NEXT_SLOT: AtomicUsize = AtomicUsize::new(0);
/// The event the handler signals (a Win32 handle).
static CRASH_EVENT: AtomicUsize = AtomicUsize::new(0);
/// What each slot's worker is making, and whether it takes passes over the
/// screen alone. Never locked by the handler.
static ACTIVE_JOBS: Mutex<Vec<Option<(Arc<Pending>, bool)>>> = Mutex::new(Vec::new());

thread_local! {
    /// This worker's slot (`usize::MAX`: none).
    static WORKER_SLOT: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
    /// Whether this thread is inside the compile of a pipeline.
    static COMPILING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A worker's compile of `p`: noted for the guard while it lasts.
struct Compile {
    slot: usize,
}

impl Compile {
    fn begin(slot: usize, p: &Arc<Pending>, screens_only: bool) -> Compile {
        if slot < MAX_SLOTS && guard_on() {
            let mut jobs = ACTIVE_JOBS.lock().unwrap_or_else(|e| e.into_inner());
            if jobs.len() < MAX_SLOTS {
                jobs.resize(MAX_SLOTS, None);
            }
            jobs[slot] = Some((p.clone(), screens_only));
            drop(jobs);
            guard_wide::find_module();
            COMPILING.set(true);
        }
        Compile { slot }
    }
}

impl Drop for Compile {
    fn drop(&mut self) {
        if COMPILING.replace(false) && self.slot < MAX_SLOTS {
            let mut jobs = ACTIVE_JOBS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(job) = jobs.get_mut(self.slot) {
                *job = None;
            }
        }
    }
}

/// Installs the handler for the driver's compiler crashing (AMD's does on an
/// RX 9070 XT, and not on the same pipelines in every run: an access of the
/// first pages in `amdxc64.dll`) and the thread that deals with what it
/// left. The handler does the least there is: it notes where, signals, and
/// leaves the worker asleep for good. No allocation, no lock, no file: the
/// crash may have been under any of them. The watcher puts the pipeline on
/// the list of those left out (`warm-bad.txt`), says it is not made, gives
/// the worker's place in the counts back and starts another worker.
fn guard_start() {
    use windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler;
    use windows_sys::Win32::System::Threading::CreateEventW;
    static ONCE: std::sync::Once = std::sync::Once::new();
    if !guard_on() {
        return;
    }
    ONCE.call_once(|| {
        // SAFETY: an unnamed auto-reset event, no security attributes.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        if event.is_null() {
            tracing::warn!("no event for the driver's compiler crashes: they are not caught");
            return;
        }
        CRASH_EVENT.store(event as usize, Ordering::Release);
        let wide = guard_wide::init();
        let spawned = std::thread::Builder::new().name("victory-pipeline-watch".into()).spawn(watch);
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "no thread for the driver's compiler crashes: they are not caught");
            return;
        }
        // SAFETY: a handler that lives as long as the process.
        unsafe {
            AddVectoredExceptionHandler(1, Some(compiler_crashed));
        }
        tracing::info!(
            wide,
            "the driver's compiler crashing on a worker is caught (VICTORY_COMPILER_GUARD=0: not; =wide: any access, \
             in-page error, illegal or privileged instruction or division by zero inside amdxc64.dll too)"
        );
    });
}

/// The handler: a worker inside a compile read or wrote one of the first
/// pages (or, with `VICTORY_COMPILER_GUARD=wide`, faulted inside the
/// driver's compiler, [`guard_wide`]). See [`guard_start`].
unsafe extern "system" fn compiler_crashed(
    info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS,
) -> i32 {
    use windows_sys::Win32::System::Threading::{SetEvent, Sleep};
    const CONTINUE_SEARCH: i32 = 0;
    // SAFETY: the system passes a live record.
    let record = unsafe { &*(*info).ExceptionRecord };
    let code = record.ExceptionCode as u32;
    let rip = record.ExceptionAddress as u64;
    let low_page =
        code == guard_wide::ACCESS_VIOLATION && record.NumberParameters >= 2 && record.ExceptionInformation[1] < 0x10000;
    if !low_page && !guard_wide::catches(code, rip) {
        return CONTINUE_SEARCH;
    }
    if !COMPILING.try_with(|c| c.get()).unwrap_or(false) {
        return CONTINUE_SEARCH;
    }
    let slot = WORKER_SLOT.try_with(|s| s.get()).unwrap_or(usize::MAX);
    if slot >= MAX_SLOTS {
        return CONTINUE_SEARCH;
    }
    let _ = COMPILING.try_with(|c| c.set(false));
    let address = if record.NumberParameters >= 2 { record.ExceptionInformation[1] as u64 } else { 0 };
    FAULT_ADDR[slot].store(address, Ordering::Relaxed);
    FAULT_CODE[slot].store(u64::from(code), Ordering::Relaxed);
    #[cfg(target_arch = "x86_64")]
    // SAFETY: the system passes a live context.
    FAULT_RIP[slot].store(unsafe { (*(*info).ContextRecord).Rip }, Ordering::Relaxed);
    CRASHED[slot].store(true, Ordering::Release);
    let event = CRASH_EVENT.load(Ordering::Acquire);
    if event != 0 {
        // SAFETY: the event lives as long as the process.
        unsafe { SetEvent(event as windows_sys::Win32::Foundation::HANDLE) };
    }
    loop {
        // SAFETY: a plain sleep.
        unsafe { Sleep(u32::MAX - 1) };
    }
}

/// The thread that deals with the workers the compiler crashed under.
fn watch() {
    use windows_sys::Win32::System::Threading::{INFINITE, WaitForSingleObject};
    loop {
        let event = CRASH_EVENT.load(Ordering::Acquire);
        // SAFETY: the event lives as long as the process.
        unsafe { WaitForSingleObject(event as windows_sys::Win32::Foundation::HANDLE, INFINITE) };
        for slot in 0..MAX_SLOTS {
            if CRASHED[slot].swap(false, Ordering::AcqRel) {
                lost(slot);
            }
        }
    }
}

/// The worker at `slot` is gone with the pipeline it was making.
fn lost(slot: usize) {
    let job = {
        let mut jobs = ACTIVE_JOBS.lock().unwrap_or_else(|e| e.into_inner());
        jobs.get_mut(slot).and_then(Option::take)
    };
    let Some((p, screens_only)) = job else {
        return;
    };
    tracing::error!(
        key = p.key,
        shaders = ?p.shaders,
        rip = format_args!("{:#x}", FAULT_RIP[slot].load(Ordering::Relaxed)),
        at = guard_wide::place(FAULT_RIP[slot].load(Ordering::Relaxed)),
        code = format_args!("{:#x}", FAULT_CODE[slot].load(Ordering::Relaxed)),
        address = format_args!("{:#x}", FAULT_ADDR[slot].load(Ordering::Relaxed)),
        "the driver's compiler crashed making a pipeline: it is left out, the worker is replaced"
    );
    let known = bad_keys(|keys| !keys.insert(p.key.clone()));
    if !known && let Some(dir) = super::library::folder() {
        use std::io::Write;
        let file = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("warm-bad.txt"));
        if let Ok(mut f) = file {
            let _ = writeln!(f, "{} ended the compiler in a run: {:?}", p.key, p.shaders);
        }
    }
    let _ = p.made.set(None);
    if p.was_slow.swap(false, Ordering::Relaxed) {
        let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        queue.slow_now = queue.slow_now.saturating_sub(1);
        AVAILABLE.notify_all();
    }
    if p.as_resolve.swap(false, Ordering::Relaxed) {
        let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        queue.resolves_now = queue.resolves_now.saturating_sub(1);
        AVAILABLE.notify_all();
    }
    p.notify_made();
    if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
        drained();
    }
    if !spawn_worker(screens_only) {
        tracing::warn!("no worker to take the place of the one the compiler crashed under");
    }
}

/// Why a pipeline has no host pipeline (diagnostics): its shaders that do
/// not translate, else "refused" or "being made"; `None` if it has one.
#[cfg(feature = "diagnostics")]
pub(crate) fn missing(p: &Pending) -> Option<String> {
    match p.made.get() {
        Some(Some(_)) => None,
        None if p.left_out.is_some() => p.left_out.map(str::to_owned),
        None => Some("being made".into()),
        Some(None) => {
            let failed: Vec<String> = p
                .shaders
                .iter()
                .filter(|s| matches!(s.translated.get(), Some(None)))
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            Some(if failed.is_empty() {
                format!("refused {:?}", p.shaders)
            } else {
                failed.join(" + ")
            })
        }
    }
}

/// The hashes of the shaders `p` is made of.
pub(crate) fn hashes(p: &Pending) -> String {
    let hashes: Vec<&str> = p.shaders.iter().map(|s| s.hash.as_str()).collect();
    hashes.join("+")
}

/// Signalled whenever a worker has made a pipeline (and, with
/// [`skip_compiles`], when a build goes to the driver's compiler).
static DONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// `VICTORY_PIPELINE_SKIP_COMPILES` (off by default): draws stop waiting for
/// a pipeline once its build goes to the driver's compiler (the library did
/// not have it) or translates one of its shaders afresh; its draws are left
/// out until a worker has made it, as past the frame's budget.
///
/// - `1`: draws only. Passes over the screen and dispatches wait as before
///   (the title fills its lighting tables with passes it runs once).
/// - `2`: passes over the screen and dispatches too, each waiting at most
///   [`compile_grace`] into the compile (johncitizen's default).
///
/// A load from the pipeline library takes about 11 ms; a driver compile 580
/// to 720 ms on average (RTX 4090), so a frame's wait budget rarely got it
/// and its draws were dropped anyway after a frame of up to 500 ms, often two
/// in a row: the hard stutters while driving into new streets. johncitizen
/// measured, moving through new areas: frames over 50 ms 400 -> 89 a minute,
/// over 100 ms 11.6 -> 1.9. After upstream PR #2580 (Kajcsi).
/// From johncitizen/VIctory-NVIDIA c7f3c36e6b.
fn skip_compiles() -> u8 {
    static LEVEL: OnceLock<u8> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        let level = std::env::var("VICTORY_PIPELINE_SKIP_COMPILES")
            .ok()
            .and_then(|v| v.trim().parse::<u8>().ok())
            .unwrap_or(0)
            .min(2);
        if level > 0 {
            tracing::info!(
                level,
                grace_ms = compile_grace().as_millis() as u64,
                "draws stop waiting for a pipeline once the driver compiles it (VICTORY_PIPELINE_SKIP_COMPILES; 2: passes over the screen and dispatches after the grace too)"
            );
        }
        level
    })
}

/// `VICTORY_PIPELINE_COMPILE_GRACE_MS` (default 50): with
/// `VICTORY_PIPELINE_SKIP_COMPILES=2`, how long a pass over the screen or a
/// dispatch still waits once its build has gone to the driver's compiler,
/// counted from then. A pipeline in the driver's own cache on disk comes
/// within it; a real compile does not. From johncitizen/VIctory-NVIDIA
/// c7f3c36e6b.
fn compile_grace() -> Duration {
    static GRACE: OnceLock<Duration> = OnceLock::new();
    *GRACE.get_or_init(|| {
        let ms = std::env::var("VICTORY_PIPELINE_COMPILE_GRACE_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(50);
        Duration::from_millis(ms)
    })
}

/// Waits that stopped because the pipeline went to the driver's compiler
/// ([`skip_compiles`]), for the log.
static COMPILE_SKIPS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// The pending pipeline this thread is building ([`Pending::make`]).
    static BUILDING: std::cell::Cell<*const Pending> = const { std::cell::Cell::new(std::ptr::null()) };
}

/// Sets [`BUILDING`] for the time of a build, and clears it when the build
/// ends (a panicking one too).
struct Building(*const Pending);

impl Building {
    fn begin(p: &Pending) -> Building {
        let before = BUILDING.with(|b| b.replace(p));
        Building(before)
    }
}

impl Drop for Building {
    fn drop(&mut self) {
        BUILDING.with(|b| b.set(self.0));
    }
}

/// The library did not have the pipeline this thread is building and the
/// driver compiles it now, or one of its shaders is translated afresh: it is
/// marked, and threads waiting for pipelines are woken to look again
/// ([`skip_compiles`]). Nothing without the switch, or outside a build.
pub(crate) fn compile_begins() {
    if skip_compiles() == 0 {
        return;
    }
    let p = BUILDING.with(|b| b.get());
    if p.is_null() {
        return;
    }
    // SAFETY: set by `Pending::make` on this thread for the time of its
    // build, which is under way: the pending pipeline it borrows is alive.
    let p = unsafe { &*p };
    if !p.compiling.load(Ordering::SeqCst) {
        p.compile_at.store(crate::host::now_ms(), Ordering::SeqCst);
        p.compiling.store(true, Ordering::SeqCst);
        // Both signals: a wait sleeps on one or the other ([`own_wake`]).
        for (lock, done) in [&p.completion, &DONE] {
            let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
            done.notify_all();
        }
    }
}

/// Whether `p`'s build went to the compiler at least `grace` ago.
fn compile_over(p: &Pending, grace: Duration) -> bool {
    p.compiling.load(Ordering::SeqCst)
        && crate::host::now_ms().saturating_sub(p.compile_at.load(Ordering::SeqCst)) >= grace.as_millis() as u64
}

/// A wait for `p` stopped (or was not begun) because the driver compiles it.
fn note_compile_skip(p: &Pending) {
    let n = COMPILE_SKIPS.fetch_add(1, Ordering::Relaxed) + 1;
    if n == 1 || n.is_power_of_two() {
        tracing::info!(
            so_far = n,
            shaders = ?p.shaders,
            "a draw stopped waiting for its pipeline: the driver compiles it, its draws are left out until it is made (VICTORY_PIPELINE_SKIP_COMPILES)"
        );
    }
}

/// The most draws wait for one pipeline over all frames
/// (`VICTORY_PIPELINE_WAIT_EACH_MS`; unset: no such bound beyond
/// [`wait_budget`]). Not for passes over the screen nor for dispatches that
/// wait ([`compute_waits`]). With [`wait_once`] (the default) a pipeline is
/// already waited for at most one budget over the run; this lowers that one
/// budget for draws alone, leaving the frame's half second for the others.
///
/// johncitizen: in a fourteen-minute play log (RTX 5070 Ti) 16 of the 22
/// frame-time lines with a frame of 300 ms or more had a shader translated
/// in the same second, most frames at 497-515 ms (the per-frame budget), some
/// two or three in a row while the same pipeline was still being made.
/// Bounded (60 ms in their launcher), a draw is left out once that much was
/// waited for it, until it is made. From johncitizen/VIctory-NVIDIA
/// b316544ed0.
fn each_budget() -> Option<Duration> {
    static BUDGET: OnceLock<Option<Duration>> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let millis = std::env::var("VICTORY_PIPELINE_WAIT_EACH_MS").ok().and_then(|v| v.trim().parse::<u64>().ok());
        if let Some(millis) = millis {
            tracing::info!(millis, "the most draws wait for one host pipeline (VICTORY_PIPELINE_WAIT_EACH_MS)");
        }
        millis.map(Duration::from_millis)
    })
}

/// `VICTORY_PIPELINE_OWN_WAKE=1` (off by default): a thread waiting for a
/// pipeline sleeps on that pipeline's own signal, woken when it is made, not
/// whenever any pipeline is (every waiter woke at every completion while
/// shaders compile). Both signals are given at each completion either way.
/// From TaynanGT/Vice-Tay 59c47e63a2.
fn own_wake() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_PIPELINE_OWN_WAKE"))
}

/// Waiting allowed per title frame, over all threads.
fn wait_budget() -> Duration {
    static BUDGET: OnceLock<Duration> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let millis = std::env::var("VICTORY_PIPELINE_WAIT_MS")
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .unwrap_or(500);
        tracing::info!(millis, "host pipeline wait budget per frame");
        Duration::from_millis(millis)
    })
}

/// As [`wait_budget`], for passes over the screen (`VICTORY_SCREEN_WAIT_MS`,
/// 10 s; 0: like the others). Below the title's 30 s watchdog.
fn screen_budget() -> Duration {
    static BUDGET: OnceLock<Duration> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let millis = std::env::var("VICTORY_SCREEN_WAIT_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(10_000);
        Duration::from_millis(millis)
    })
}

/// Whether passes over the screen go before the others.
fn screens_first() -> bool {
    !screen_budget().is_zero()
}

/// `VICTORY_PIPELINE_WAIT_ALL=1` (off unless set): every draw waits for its
/// pipeline as passes over the screen do ([`screen_budget`], 10 s a frame),
/// instead of being dropped once the frame's half second of budget is spent.
/// Dropped, a draw is missing from the picture until a worker has made its
/// pipeline (upstream: whole stands of trees went from the islands for about
/// a second and came back). A hitch once (the library has the pipeline the
/// next run) against a picture with things missing. While it is on, waits
/// stop once a frame is held 20 s ([`held_limit`]) unless
/// `VICTORY_HELD_FRAME_MS` says otherwise, under the title's 30 s watchdog.
/// On by default upstream; off here (our pipelines are warmed by the
/// launcher, and a wait costs frames).
// From trustno1-coder/VIctory-NVIDIA 661241550c (#4036).
fn wait_all() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_PIPELINE_WAIT_ALL"))
}

/// Pipelines queued and not made yet.
static WAITING: AtomicU64 = AtomicU64::new(0);

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

/// The host pipeline if it is made (or is made within the frame's budget);
/// queues it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    // A ray-tracing pass with ray tracing off: its draw or dispatch is
    // dropped at once, with nothing queued, waited for or noted for the next
    // launch (ScarlettPort's `left_out`, see `ray_tracing`). One the title
    // had made on the spot ([`on_worker`]) is there and runs.
    if p.left_out.is_some() && p.made.get().is_none() {
        return None;
    }
    // A still-pending pipeline was requested by the title too. Prewarm it
    // on the next launch, even if this run never got to use it.
    if !p.used.load(Ordering::Relaxed) && !p.used.swap(true, Ordering::Relaxed) {
        super::library::note_used(&p.key);
    }
    // (A compile put off for memory is not waited for: nothing makes it
    // until its pause is over.)
    if p.made.get().is_none() && !p.retry_waits() {
        start(p, REQUESTED);
        if p.no_wait {
            // From fxceless/victory-fork 52dfd12ea.
            let n = NOT_WAITED.fetch_add(1, Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::info!(
                    n,
                    being_made = WAITING.load(Ordering::Relaxed),
                    "ray-tracing resolves dropped while their pipeline is being made, not waited for (VICTORY_RT_RESOLVE_NO_WAIT=0: waited for)"
                );
            }
        } else {
            wait(p, crate::frame::current());
        }
    }
    p.made.get()?.as_ref()
}

/// Pipelines made again for the formats bound at a draw, since the start.
static VARIANTS: AtomicU64 = AtomicU64::new(0);

/// Whether a draw into views of other formats than its pipeline declares
/// gets a host pipeline for those formats ([`for_formats`]): that draw is an
/// invalid call on D3D12 (debug layer message 613) and AMD's driver may draw
/// garbage. Hand-ported from fxceless's commit a35c557. On by default;
/// `VICTORY_TARGET_VARIANTS=0` sends such a draw to the host with the
/// title's pipeline, as before.
fn variants_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TARGET_VARIANTS").is_none_or(|v| v != "0"))
}

/// The host pipeline for a draw with `p` into views of the formats
/// `bound`, which `p` does not declare (`host::formats_differ`): that of
/// the same shaders and state for those formats. It is a pipeline like the
/// title's own: queued at its first draw, made by a worker, waited for
/// within the frame's budget, and the draw is dropped while it is not
/// there ([`ready`]).
#[cold]
pub(crate) fn for_formats<'a>(p: &'a Arc<Pending>, bound: &TargetFormats) -> Option<&'a HostPipeline> {
    match p.graphics.as_deref() {
        Some(g) if variants_on() => ready(variant(p, g, &super::host::formats_for(&p.formats, bound))),
        _ => ready(p),
    }
}

/// The pipeline of `p`'s shaders and its state `g` for the formats
/// `bound`: found in the chain that starts at `p`, or added to it (logged
/// then: once per pipeline and set of formats).
fn variant<'a>(p: &'a Arc<Pending>, g: &GraphicsState, bound: &TargetFormats) -> &'a Arc<Pending> {
    let mut at = p;
    // (A state made for `bound` declares exactly it, so the walk ends at the
    // link made for it; the count is a bound all the same: past it the
    // title's own pipeline.)
    for _ in 0..64 {
        let next = at.variant.get_or_init(|| {
            let so_far = VARIANTS.fetch_add(1, Ordering::Relaxed) + 1;
            tracing::info!(
                pipeline = ?p.shaders,
                declared = ?p.formats,
                bound = ?bound,
                so_far,
                "a pipeline is made again for the render target formats bound at its draw (eight render targets, then depth; VICTORY_TARGET_VARIANTS=0: the draw goes out with the title's pipeline)"
            );
            Arc::new(Pending::new(p.shaders.clone(), Some(Box::new(g.with_formats(bound)))))
        });
        if next.formats == *bound {
            return next;
        }
        at = next;
    }
    p
}

/// The host pipeline of `p` (with `bound`: of its variant for those formats,
/// as [`for_formats`] picks it) if it is made; otherwise queues it (on first
/// use) and returns `None` at once, for a draw that has another pipeline to
/// draw with meanwhile: the sample mask's twin ([`super::host_pipeline_masked`]).
/// From trustno1-coder/VIctory-NVIDIA 0938dd9b0.
pub(crate) fn made_or_start<'a>(p: &'a Arc<Pending>, bound: Option<&TargetFormats>) -> Option<&'a HostPipeline> {
    let p = match (bound, p.graphics.as_deref()) {
        (Some(bound), Some(g)) if variants_on() => variant(p, g, &super::host::formats_for(&p.formats, bound)),
        _ => p,
    };
    if p.left_out.is_some() {
        return None;
    }
    if !p.used.load(Ordering::Relaxed) && !p.used.swap(true, Ordering::Relaxed) {
        super::library::note_used(&p.key);
    }
    match p.made.get() {
        Some(made) => made.as_ref(),
        None => {
            start(p, REQUESTED);
            None
        }
    }
}

/// Makes `p` on this thread if it is not made yet (waiting for a worker
/// that is making it); whether it has a host pipeline.
pub(crate) fn now(p: &Arc<Pending>) -> bool {
    if p.left_out.is_some() && p.made.get().is_none() {
        return false;
    }
    p.make();
    p.made.get().is_some_and(|made| made.is_some())
}

/// Has a worker make `p`, first in line, and waits up to `limit` for it:
/// `Some(true)` with a host pipeline, `Some(false)` refused (or the driver's
/// compiler crashed on it: the guard, on workers only, put it on
/// `warm-bad.txt`), `None` not made in time or no workers (it is never made
/// on the caller's thread, where a crash in the driver's compiler would end
/// the process: `DeserializeComputePipelineStateX` on the title's thread,
/// amdxc64.dll+0x861b9f, 2026-11-26).
pub(crate) fn on_worker(p: &Arc<Pending>, limit: Duration) -> Option<bool> {
    if p.made.get().is_none() {
        if !workers() {
            return None;
        }
        start(p, REQUESTED);
        let started = Instant::now();
        let (lock, done) = p.completion();
        let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
        while p.made.get().is_none() {
            let rest = limit.saturating_sub(started.elapsed());
            if rest.is_zero() {
                return None;
            }
            held = done.wait_timeout(held, rest).unwrap_or_else(|e| e.into_inner()).0;
        }
    }
    p.made.get().map(Option::is_some)
}

/// At the title's creation of a pipeline: starts it at once if an earlier
/// run drew with it (during loading, so the world's first frames find it).
pub(crate) fn early(p: &Arc<Pending>) {
    if p.left_out.is_some() {
        return;
    }
    if !p.shaders.is_empty() && super::library::wanted_early(&p.key) {
        super::library::EARLY.fetch_add(1, Ordering::Relaxed);
        start(p, EARLY);
    }
}

/// Whether the frame's budget is one for all threads together: a thread
/// that waits takes what is left of it and gives back what it did not
/// use. Counted only when a wait had ended, the budget was one per thread:
/// each of the title's five recording threads began its first wait of a
/// frame with nothing counted yet and waited the whole half second, 2.5 s
/// of waiting in every frame in which pipelines were being made (runs
/// 34-49: "2504 ms waiting for pipelines" in each such frame).
/// On by default; `VICTORY_PIPELINE_WAIT_SHARED=0` counts as before.
fn shared_budget() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_WAIT_SHARED").is_none_or(|v| v != "0"))
}

/// Whether a dispatch waits for its compute pipeline past the frame's budget
/// ([`wait_budget`]), up to a budget of its own ([`compute_budget`]); a draw
/// still waits within the budget and is dropped while its pipeline is not
/// there.
///
/// A dropped draw is drawn again in the next frame. A dropped dispatch may
/// not be: the title runs some compute passes once, when a scene changes,
/// and what they leave is read for as long as the scene lasts (lamps left
/// dark after a fresh cache). Hand-ported from Exopus's fxceless commit
/// a42b627 (#1312). Unlike there, the pipeline is never made on the title's
/// thread (a crash in the driver's compiler there ends the process; the
/// guard covers workers only) and the wait is bounded, below the title's
/// 30 s watchdog. On by default; `VICTORY_PIPELINE_COMPUTE_WAIT=0`: within
/// the frame's budget, as before.
fn compute_waits() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_COMPUTE_WAIT").is_none_or(|v| v != "0"))
}

/// Waiting for compute pipelines allowed per title frame, over all threads
/// ([`compute_waits`]; `VICTORY_PIPELINE_COMPUTE_WAIT_MS`, 8 s).
fn compute_budget() -> Duration {
    static BUDGET: OnceLock<Duration> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let millis = std::env::var("VICTORY_PIPELINE_COMPUTE_WAIT_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8_000);
        Duration::from_millis(millis)
    })
}

/// Whether one pipeline is waited for at most one budget over the whole
/// run, not one budget in every frame. A pipeline whose making takes longer
/// than its budget (a driver's compile of tens of seconds, or one that never
/// ends) otherwise costs the whole budget in every frame in which a draw
/// asks for it: the picture stands still while the thing drawn with it is
/// in view and moves again when the camera turns away (the problem of
/// fxceless issue 1181). Past its budget its draws are dropped at once
/// until it is made, as with any pipeline past the frame's budget.
///
/// The budget is that of the pipeline's kind: [`screen_budget`] for a pass
/// over the screen, [`compute_budget`] for a dispatch that waits
/// ([`compute_waits`]), [`wait_budget`] for the others; and it is taken out
/// of the frame's as before ([`shared_budget`]), so no wait is longer with
/// it than without. Hand-ported from megafork commit 77e13a97
/// (trustno1-coder). On by default; `VICTORY_PIPELINE_WAIT_ONCE=0` waits in
/// every frame, as before.
fn wait_once() -> bool {
    crate::toggled!("VICTORY_PIPELINE_WAIT_ONCE")
}

/// What a wait may take of `left`, the rest of the frame's budget, for a
/// pipeline of the budget `budget` already waited for `waited`
/// ([`wait_once`]): no more than the rest of its own.
fn own_left(budget: Duration, waited: Duration, left: Duration) -> Duration {
    left.min(budget.saturating_sub(waited))
}

// From trustno1-coder/VIctory-NVIDIA 62ddb99d9 (101Leafy).
/// When a frame last reached our window, in microseconds from [`EPOCH`]
/// plus one (0: none yet), for [`held_room`].
static PRESENTED_US: AtomicU64 = AtomicU64::new(0);
static EPOCH: OnceLock<Instant> = OnceLock::new();
/// The present whose held frame was told of (one line per held frame).
static HELD_TOLD: AtomicU64 = AtomicU64::new(0);

fn since_epoch_us() -> u64 {
    EPOCH.get_or_init(Instant::now).elapsed().as_micros() as u64
}

/// A frame reached our window.
pub(crate) fn presented() {
    if held_limit().is_some() {
        PRESENTED_US.store(since_epoch_us() + 1, Ordering::Relaxed);
    }
}

/// How long the title may go without a present before pipeline waits stop
/// (`VICTORY_HELD_FRAME_MS`, off by default). The title's GPU watchdog
/// counts 30 one-second looks at the frame tick and then writes to address
/// 0. Budgets are per title frame, so on a cold library one frame that is
/// held can still wait a whole budget for each of several passes and stay
/// held past 30 s.
fn held_limit() -> Option<Duration> {
    static LIMIT: OnceLock<Option<Duration>> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        // With every draw waiting ([`wait_all`]): 20 s unless set.
        // From trustno1-coder/VIctory-NVIDIA 661241550c.
        let millis = match std::env::var("VICTORY_HELD_FRAME_MS").ok().and_then(|v| v.trim().parse::<u64>().ok()) {
            Some(ms) => ms,
            None if wait_all() => 20_000,
            None => return None,
        };
        tracing::info!(millis, "pipeline waits stop once a frame is held this long");
        (millis > 0).then(|| Duration::from_millis(millis))
    })
}

/// What is left of [`held_limit`] since the last present (`None`: no limit,
/// or nothing presented yet). Past it, says so once for that present.
fn held_room() -> Option<Duration> {
    let limit = held_limit()?;
    let at = PRESENTED_US.load(Ordering::Relaxed);
    if at == 0 {
        return None;
    }
    let held = Duration::from_micros(since_epoch_us().saturating_sub(at - 1));
    let room = limit.saturating_sub(held);
    if room.is_zero() && HELD_TOLD.swap(at, Ordering::Relaxed) != at {
        tracing::warn!(
            held_ms = held.as_millis() as u64,
            still_being_made = waiting(),
            "a frame held past VICTORY_HELD_FRAME_MS: its draws do not wait for pipelines until the next present"
        );
    }
    Some(room)
}

/// Waits for `p` while frame `frame` has budget left.
fn wait(p: &Pending, frame: u64) {
    // (A draw with `VICTORY_PIPELINE_WAIT_ALL=1` waits as a pass over the
    // screen. From trustno1-coder/VIctory-NVIDIA 661241550c.)
    let screen = (p.screen || (p.graphics.is_some() && wait_all())) && screens_first();
    let compute = !screen && p.graphics.is_none() && p.shaders.iter().any(|s| s.stage == "compute") && compute_waits();
    let mut budget = if screen {
        screen_budget()
    } else if compute {
        compute_budget().max(wait_budget())
    } else {
        wait_budget()
    };
    // From johncitizen/VIctory-NVIDIA b316544ed0 ([`each_budget`]).
    let each = if screen || compute { None } else { each_budget() };
    if let Some(each) = each {
        budget = budget.min(each);
    }
    // A draw does not wait for the driver's compile; with level 2 a pass
    // over the screen or a dispatch only [`compile_grace`] into it
    // ([`skip_compiles`]). From johncitizen/VIctory-NVIDIA c7f3c36e6b.
    let grace = match skip_compiles() {
        0 => None,
        1 if screen || p.graphics.is_none() => None,
        1 => Some(Duration::ZERO),
        _ if screen || p.graphics.is_none() => Some(compile_grace()),
        _ => Some(Duration::ZERO),
    };
    if grace.is_some_and(|g| compile_over(p, g)) {
        note_compile_skip(p);
        return;
    }
    let room = held_room();
    if budget.is_zero() || room.is_some_and(|r| r.is_zero()) {
        return;
    }
    // What `p` was waited for before ([`wait_once`]); nothing counts without.
    let once = wait_once();
    // (A per-pipeline bound counts what was waited before, with or without
    // [`wait_once`].)
    let counts = once || each.is_some();
    let before = if counts { Duration::from_micros(p.waited_us.load(Ordering::Relaxed)) } else { Duration::ZERO };
    if before >= budget {
        return;
    }
    // The frame the budget belongs to, and what was waited of it (or is
    // taken by a thread waiting now); of the passes over the screen, and of
    // the dispatches, too.
    static SPENT: [Mutex<(u64, Duration)>; 3] = [const { Mutex::new((u64::MAX, Duration::ZERO)) }; 3];
    let spent_of = &SPENT[if compute { 2 } else { usize::from(screen) }];
    let shared = shared_budget();
    let left = {
        let mut spent = spent_of.lock().unwrap_or_else(|e| e.into_inner());
        if spent.0 != frame {
            *spent = (frame, Duration::ZERO);
        }
        let left = own_left(budget, before, budget.saturating_sub(spent.1)).min(room.unwrap_or(Duration::MAX));
        if shared {
            spent.1 += left;
        }
        left
    };
    if left.is_zero() {
        return;
    }
    // From ProjectLeonida/mandy ffd3681b29 (D3D12-PIPELINE-WAIT-QUEUE).
    if await_first() {
        promote(p);
    }
    let waiting = crate::timeline::span("pipeline: first use waits for a host pipeline");
    let started = Instant::now();
    let (lock, done) = p.completion();
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    let mut skipped = false;
    while p.made.get().is_none() {
        let mut rest = left.saturating_sub(started.elapsed());
        // ([`skip_compiles`]: no further than the grace into a compile.)
        if let Some(grace) = grace
            && p.compiling.load(Ordering::SeqCst)
        {
            let since = crate::host::now_ms().saturating_sub(p.compile_at.load(Ordering::SeqCst));
            let room = grace.saturating_sub(Duration::from_millis(since));
            if room <= rest {
                skipped = skipped || room.is_zero();
                rest = room;
            }
        }
        if rest.is_zero() {
            break;
        }
        held = done.wait_timeout(held, rest).unwrap_or_else(|e| e.into_inner()).0;
    }
    drop(held);
    if skipped {
        note_compile_skip(p);
    }
    let waited = started.elapsed().min(left);
    waiting.end();
    if counts && p.made.get().is_none() {
        let before = Duration::from_micros(p.waited_us.fetch_add(waited.as_micros() as u64, Ordering::Relaxed));
        if before < budget && before + waited >= budget {
            tracing::info!(
                shaders = ?p.shaders,
                ms = budget.as_millis() as u64,
                "a pipeline was not made within its wait: its draws are dropped until it is (VICTORY_PIPELINE_WAIT_ONCE=0: waited for in every frame)"
            );
        }
    }
    if compute && waited > Duration::from_millis(500) {
        tracing::info!(
            ms = waited.as_millis() as u64,
            made = p.made.get().is_some(),
            shaders = ?p.shaders,
            "a dispatch waited for its compute pipeline (VICTORY_PIPELINE_COMPUTE_WAIT=0: dropped past the frame's budget)"
        );
    }
    if screen && waited > Duration::from_millis(500) {
        tracing::info!(
            ms = waited.as_millis() as u64,
            made = p.made.get().is_some(),
            shaders = ?p.shaders,
            "a pass over the screen was waited for (VICTORY_SCREEN_WAIT_MS=0: dropped past half a second a frame)"
        );
    }
    {
        let mut spent = spent_of.lock().unwrap_or_else(|e| e.into_inner());
        // A frame that began meanwhile has its own budget.
        if spent.0 == frame {
            if shared {
                spent.1 = spent.1.saturating_sub(left - waited);
            } else {
                spent.1 += waited;
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        crate::copystat::C::PipelineWaitUs,
        started.elapsed().as_micros() as u64,
    );
}

/// Whether a pipeline a frame waits for goes before the others asked for
/// ([`AWAITED`]). A draw's pipeline went to the back of the queue: upstream on
/// the first visit to the world about 1,700 were queued at once (562 of them
/// took over a second each), and with the launcher's 10 s budget every frame
/// waited its whole budget for one that a thousand others stood before, then
/// dropped its draws anyway: 0.35 fps for three and a half minutes (RTX 3080,
/// 8 workers). On by default; `VICTORY_PIPELINE_AWAIT_FIRST=0`: in the order
/// asked, as before.
// From ProjectLeonida/mandy ffd3681b29 (LEONIDA_PIPELINE_AWAIT_FIRST).
fn await_first() -> bool {
    crate::toggled!("VICTORY_PIPELINE_AWAIT_FIRST")
}

/// Moves `p`, asked for and not taken by a worker yet, to the front of its
/// list as a frame begins to wait for it. (A frame waiting again for one
/// already moved or being made does not take the lock.)
// From ProjectLeonida/mandy ffd3681b29.
fn promote(p: &Pending) {
    if p.queue_state.load(Ordering::Relaxed) == REQUESTED {
        QUEUE.lock().unwrap_or_else(|e| e.into_inner()).promote(p);
    }
}

const NOT_QUEUED: u8 = 0;
const EARLY: u8 = 1;
const REQUESTED: u8 = 2;
/// Requested, and a frame waits for it: at the front of its list, after
/// those awaited before it ([`Queue::promote`]). From ProjectLeonida/mandy
/// ffd3681b29.
const AWAITED: u8 = 3;
const MAKING: u8 = 4;

/// How many workers may make pipelines at once that are known to take long
/// and that no draw has asked for (asked for too, with [`low_memory`]): a
/// quarter of them ([`slow_limit_of`]; with [`low_memory`] a quarter of the
/// workers there are, else of the default for the processors, as before).
/// On a fresh cache (a
/// change of the translator or the driver) the early list begins with
/// programs that take tens of seconds each: all 16 workers were in them
/// through the whole of the title's loading, 97 pipelines made in 20 s, and
/// the first minute and a half of the world ran at 0.5 to 1.6 s a frame,
/// dropping up to 2,900 draws a frame (run shaders-1).
/// `VICTORY_PIPELINE_SLOW=0`: in the order the title creates them, as before.
fn slow_limit() -> usize {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        if std::env::var_os("VICTORY_PIPELINE_SLOW").is_some_and(|v| v == "0") {
            usize::MAX
        } else if low_memory() {
            let limit = slow_limit_of(configured_workers());
            tracing::info!(slow_limit = limit, "pipelines known to take long are limited at first use too");
            limit
        } else {
            slow_limit_of(worker_count(None, std::thread::available_parallelism().map_or(2, |n| n.get()), ram_cap()))
        }
    })
}

/// A quarter of `workers`, at least one. With [`low_memory`] it is taken of
/// the workers there are ([`configured_workers`], `VICTORY_PIPELINE_WORKERS`
/// included), not of the default for the processors (with 4 workers asked on
/// 32 processors, 4 of them could be in long ones at once). Upstream's
/// commit 95fd5b4 takes it so with the switch off too; here a run without
/// the switch keeps the limit it had.
fn slow_limit_of(workers: usize) -> usize {
    (workers / 4).max(1)
}

/// Whether pipelines known to take long count against [`slow_limit`] when a
/// draw or a pass over the screen asks for them too, not only when they were
/// started early (`VICTORY_PIPELINE_LOW_MEMORY=1`; off by default). Those
/// keep their place ahead of the early ones and take the next free slot,
/// and quick ones go on beside them while they wait; a pipeline asked for
/// can then wait behind a long one that is being made. For runs short of
/// memory: each long driver compile holds hundreds of MB while it runs, and
/// unbounded, first uses could start one on every worker (issue #56). Known
/// is all there is to go on: a pipeline the library holds is counted too.
/// Hand-ported from Joseph Yang's commit 95fd5b4 (#56).
fn low_memory() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_LOW_MEMORY").is_some_and(|v| v == "1"))
}

struct Queue {
    /// Requested passes over the screen: before all others, and the only ones
    /// [`SCREEN_WORKERS`] take.
    screen: VecDeque<Arc<Pending>>,
    early: VecDeque<Arc<Pending>>,
    /// Those of the early ones known to take long, and how many of them are
    /// being made ([`slow_limit`]).
    slow: VecDeque<Arc<Pending>>,
    slow_now: usize,
    requested: VecDeque<Arc<Pending>>,
    /// Requested ones known to take long, passes over the screen and others
    /// ([`low_memory`]; else they are in `screen` and `requested`): counted
    /// in `slow_now`, and before the early ones known to take long.
    slow_screen: VecDeque<Arc<Pending>>,
    slow_requested: VecDeque<Arc<Pending>>,
    /// Requested per-material ray-tracing resolves ([`Pending::no_wait`]),
    /// and how many are being made ([`resolve_limit`]): hundreds at once,
    /// seconds each, behind every other requested pipeline. From
    /// fxceless/victory-fork 52dfd12ea.
    resolves: VecDeque<Arc<Pending>>,
    resolves_now: usize,
}

impl Queue {
    const fn new() -> Self {
        Self {
            screen: VecDeque::new(),
            early: VecDeque::new(),
            slow: VecDeque::new(),
            slow_now: 0,
            requested: VecDeque::new(),
            slow_screen: VecDeque::new(),
            slow_requested: VecDeque::new(),
            resolves: VecDeque::new(),
            resolves_now: 0,
        }
    }

    /// Queues an unrequested pipeline or promotes one queued at creation.
    /// Returns whether it is new to the queue, or `None` if nothing changed.
    fn push(&mut self, p: &Arc<Pending>, priority: u8) -> Option<bool> {
        let slow = slow_limit() != usize::MAX && super::library::slow(&p.key);
        self.push_in(p, priority, slow, low_memory())
    }

    /// As [`Queue::push`], with `low_memory` off.
    #[cfg(test)]
    fn push_as(&mut self, p: &Arc<Pending>, priority: u8, slow: bool) -> Option<bool> {
        self.push_in(p, priority, slow, false)
    }

    /// As [`Queue::push`]: `slow`, whether `p` is known to take long;
    /// `low_memory`, whether it is limited when requested too ([`low_memory`]).
    fn push_in(&mut self, p: &Arc<Pending>, priority: u8, slow: bool, low_memory: bool) -> Option<bool> {
        let prev = p.queue_state.load(Ordering::Relaxed);
        if prev >= priority {
            return None;
        }
        p.queue_state.store(priority, Ordering::Relaxed);
        let limited = slow && (priority != REQUESTED || low_memory);
        // From fxceless/victory-fork 52dfd12ea.
        if priority == REQUESTED && p.no_wait {
            self.resolves.push_back(p.clone());
            return Some(prev == NOT_QUEUED);
        }
        let list = match (priority == REQUESTED, p.screen && screens_first(), limited) {
            (true, true, false) => &mut self.screen,
            (true, true, true) => &mut self.slow_screen,
            (true, false, false) => &mut self.requested,
            (true, false, true) => &mut self.slow_requested,
            (false, _, true) => &mut self.slow,
            (false, _, false) => &mut self.early,
        };
        list.push_back(p.clone());
        Some(prev == NOT_QUEUED)
    }

    /// Moves `p` from its place among those asked for to the front, after
    /// those awaited before it; whether it moved (not if a worker has it, it
    /// is not asked for, it is in a limited list, or it was moved already).
    /// Behind the earlier ones, not before them: taking them in turn keeps
    /// any from waiting forever. It does not stop a make a worker has begun:
    /// the next free worker takes it. From ProjectLeonida/mandy ffd3681b29.
    fn promote(&mut self, p: &Pending) -> bool {
        if p.queue_state.load(Ordering::Relaxed) != REQUESTED {
            return false;
        }
        let list = if p.screen && screens_first() { &mut self.screen } else { &mut self.requested };
        let Some(at) = list.iter().position(|q| std::ptr::eq(Arc::as_ptr(q), p)) else {
            return false;
        };
        let Some(q) = list.remove(at) else {
            return false;
        };
        q.queue_state.store(AWAITED, Ordering::Relaxed);
        let front = list.iter().position(|q| q.queue_state.load(Ordering::Relaxed) != AWAITED).unwrap_or(list.len());
        list.insert(front, q);
        true
    }

    /// The next pipeline to make: passes over the screen, then requested
    /// ones, then early ones; of each, one known to take long only while
    /// fewer than `slow_limit` such are being made. Workers that make passes
    /// over the screen alone (`screens_only`) take nothing else.
    #[cfg(test)]
    fn pop(&mut self, screens_only: bool, slow_limit: usize) -> Option<Arc<Pending>> {
        self.pop_held(screens_only, slow_limit, false)
    }

    /// Pipelines started early, waiting (both lists): for the commit brake
    /// ([`memory::holding`]).
    fn early_waiting(&self) -> usize {
        self.early.len() + self.slow.len()
    }

    /// As [`Queue::pop`]; `hold_early`: none started early is taken, only
    /// those asked for (`VICTORY_PIPELINE_COMMIT_BRAKE`, [`memory::holding`]).
    fn pop_held(&mut self, screens_only: bool, slow_limit: usize, hold_early: bool) -> Option<Arc<Pending>> {
        // An entry can have been promoted and claimed already: an early one
        // is then in a requested list too.
        let unclaimed = |list: &mut VecDeque<Arc<Pending>>, state: u8| {
            std::iter::from_fn(|| list.pop_front()).find(|p| p.queue_state.load(Ordering::Relaxed) == state)
        };
        let free = self.slow_now < slow_limit;
        let mut slow = false;
        let mut p = self.screen.pop_front();
        if p.is_none() && free {
            p = unclaimed(&mut self.slow_screen, REQUESTED);
            slow = p.is_some();
        }
        if p.is_none() && !screens_only {
            p = self.requested.pop_front();
            if p.is_none() && free {
                p = unclaimed(&mut self.slow_requested, REQUESTED);
                slow = p.is_some();
            }
            // From fxceless/victory-fork 52dfd12ea.
            if p.is_none() && self.resolves_now < resolve_limit() {
                p = unclaimed(&mut self.resolves, REQUESTED);
                if let Some(p) = &p {
                    p.as_resolve.store(true, Ordering::Relaxed);
                    self.resolves_now += 1;
                }
            }
            if p.is_none() && !hold_early {
                p = unclaimed(&mut self.early, EARLY);
            }
            if p.is_none() && free && !hold_early {
                p = unclaimed(&mut self.slow, EARLY);
                slow = p.is_some();
            }
        }
        let p = p?;
        if slow {
            p.was_slow.store(true, Ordering::Relaxed);
            self.slow_now += 1;
        }
        p.queue_state.store(MAKING, Ordering::Relaxed);
        Some(p)
    }
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue::new());
static AVAILABLE: Condvar = Condvar::new();

/// Start or promote work for a draw without waiting behind the entire early
/// list. Queue changes and worker claims happen under the same lock.
fn start(p: &Arc<Pending>, priority: u8) {
    if p.queue_state.load(Ordering::Relaxed) >= priority || p.retry_waits() {
        return;
    }
    if !workers() {
        if p.queue_state.swap(MAKING, Ordering::Relaxed) == NOT_QUEUED {
            p.make();
        }
        return;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(new) = queue.push(p, priority) {
        if new {
            PEAK.fetch_max(WAITING.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
        }
        // (One woken could be a worker that takes passes over the screen
        // alone: it would leave the pipeline to nobody.)
        AVAILABLE.notify_all();
    }
}

/// Workers that make passes over the screen alone, besides the others.
const SCREEN_WORKERS: usize = 2;

fn next(screens_only: bool) -> Arc<Pending> {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        // (Off without `VICTORY_PIPELINE_COMMIT_BRAKE`: never held.)
        let hold = !screens_only && memory::holding(queue.early_waiting());
        if let Some(p) = queue.pop_held(screens_only, slow_limit(), hold) {
            return p;
        }
        queue = if hold {
            // Held: looked at again soon, or at once when a draw asks.
            AVAILABLE.wait_timeout(queue, Duration::from_millis(250)).unwrap_or_else(|e| e.into_inner()).0
        } else {
            AVAILABLE.wait(queue).unwrap_or_else(|e| e.into_inner())
        };
    }
}

/// How many workers make pipelines: `asked` (`VICTORY_PIPELINE_WORKERS`, 1 to
/// 64), else two thirds of the logical processors, 2 to 16, capped by
/// `ram_cap` if there is one (`VICTORY_PIPELINE_WORKERS_BY_RAM=1`,
/// [`memory::capped`]; an asked count is never capped). They run below the
/// title's own threads, and a cold cache queues hundreds at once.
fn worker_count(asked: Option<usize>, processors: usize, ram_cap: Option<Option<u64>>) -> usize {
    match asked {
        Some(n) => n.clamp(1, 64),
        None => {
            let share = (processors * 2 / 3).clamp(2, 16);
            ram_cap.map_or(share, |gib| memory::capped(share, gib))
        }
    }
}

/// The installed RAM to cap the default count by, if
/// `VICTORY_PIPELINE_WORKERS_BY_RAM` asks (`None`: no cap, as before).
fn ram_cap() -> Option<Option<u64>> {
    memory::by_ram().then(memory::total_ram_gib)
}

/// [`worker_count`] of this machine and `VICTORY_PIPELINE_WORKERS`.
fn configured_workers() -> usize {
    worker_count(
        std::env::var("VICTORY_PIPELINE_WORKERS")
            .ok()
            .and_then(|v| v.trim().parse().ok()),
        std::thread::available_parallelism().map_or(2, |n| n.get()),
        ram_cap(),
    )
}

/// Starts the workers ([`worker_count`]) on first use.
fn workers() -> bool {
    static RUNNING: OnceLock<bool> = OnceLock::new();
    *RUNNING.get_or_init(|| {
        let mut running = false;
        let workers = configured_workers();
        tracing::info!(
            workers,
            processors = std::thread::available_parallelism().map_or(2, |n| n.get()),
            ram_gib = ?memory::total_ram_gib(),
            by_ram = memory::by_ram(),
            commit_brake = memory::brake_on(),
            "pipeline workers (VICTORY_PIPELINE_WORKERS, VICTORY_PIPELINE_WORKERS_BY_RAM, VICTORY_PIPELINE_COMMIT_BRAKE)"
        );
        let screens = if screens_first() { SCREEN_WORKERS } else { 0 };
        guard_start();
        for i in 0..workers + screens {
            if spawn_worker(i >= workers) {
                running = true;
            }
        }
        running
    })
}

/// Starts one worker: one for passes over the screen alone, or one of the
/// others.
fn spawn_worker(screens_only: bool) -> bool {
    let slot = NEXT_SLOT.fetch_add(1, Ordering::Relaxed);
    let spawned = std::thread::Builder::new()
        .name(format!("victory-pipelines-{slot}"))
        .spawn(move || {
            WORKER_SLOT.set(slot);
            // Below the title's own threads (loading, recording),
            // and the streaming one, which is below normal itself
            // (`VICTORY_PIPELINE_LOWEST=0`: level with it, as before).
            let lowest = !screens_only && std::env::var_os("VICTORY_PIPELINE_LOWEST").is_none_or(|v| v != "0");
            // SAFETY: a plain call on our own thread.
            unsafe {
                use windows::Win32::System::Threading::*;
                let priority = if lowest { THREAD_PRIORITY_LOWEST } else { THREAD_PRIORITY_BELOW_NORMAL };
                let _ = SetThreadPriority(GetCurrentThread(), priority);
            }
            loop {
                let p = next(screens_only);
                {
                    // (If the compiler crashes in here this thread never
                    // returns: `lost` does what follows for it.)
                    let _compile = Compile::begin(slot, &p, screens_only);
                    p.make();
                }
                // (Taken: a pipeline put off for memory is queued again.)
                if p.was_slow.swap(false, Ordering::Relaxed) {
                    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                    queue.slow_now -= 1;
                    AVAILABLE.notify_all();
                }
                if p.as_resolve.swap(false, Ordering::Relaxed) {
                    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                    queue.resolves_now = queue.resolves_now.saturating_sub(1);
                    AVAILABLE.notify_all();
                }
                if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
                    drained();
                } else {
                    // From trustno1-coder/VIctory-NVIDIA a162ae7f9.
                    super::library::save_while_busy();
                }
            }
        });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "no pipeline worker");
        false
    } else {
        true
    }
}

/// The most pipelines waiting at once since the workers last ran out.
static PEAK: AtomicU64 = AtomicU64::new(0);

/// The workers ran out of work: logged after a batch of 10 or more, and
/// the cache saved (at most every 20 s).
fn drained() {
    use super::library::{EARLY, LOADED, MADE};
    if PEAK.swap(0, Ordering::Relaxed) >= 10 {
        tracing::info!(
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            started_early = EARLY.load(Ordering::Relaxed),
            "host pipelines all made"
        );
    }
    super::library::save(false);
}

/// The queue with [`low_memory`] on (issue #56), driven as the workers
/// drive it: no threads, no host device, no title data.
#[cfg(test)]
mod low_memory_tests {
    use super::*;

    fn job(screen: bool) -> Arc<Pending> {
        let mut p = Pending::new(Vec::new(), None);
        p.screen = screen;
        Arc::new(p)
    }

    /// A compile the memory guard put off is not recorded as refused: the
    /// pipeline is made again once the pause is over (From
    /// trustno1-coder/VIctory-NVIDIA 60a08ef20).
    #[test]
    fn a_compile_put_off_for_memory_is_tried_again_not_recorded() {
        let slot: OnceLock<Option<u32>> = OnceLock::new();
        assert!(!settle(&slot, None, true));
        assert!(slot.get().is_none());
        assert!(settle(&slot, Some(7), false));
        assert_eq!(slot.get(), Some(&Some(7)));
        assert!(!settle(&slot, Some(8), false), "recorded once");
        let other: OnceLock<Option<u32>> = OnceLock::new();
        assert!(settle(&other, Some(1), true));
        let own: OnceLock<Option<u32>> = OnceLock::new();
        assert!(settle(&own, None, false));
        assert_eq!(own.get(), Some(&None));
    }

    /// Requested ray-tracing resolves stand in a line of their own, behind
    /// every other requested pipeline, at most [`resolve_limit`] made at once
    /// (From fxceless/victory-fork 52dfd12ea).
    #[test]
    fn resolves_stand_behind_requested_pipelines_in_a_line_of_their_own() {
        let mut queue = Queue::new();
        let mut resolves = Vec::new();
        for _ in 0..resolve_limit() + 1 {
            let mut p = Pending::new(Vec::new(), None);
            p.no_wait = true;
            let p = Arc::new(p);
            assert_eq!(queue.push_as(&p, REQUESTED, false), Some(true));
            resolves.push(p);
        }
        let asked = job(false);
        queue.push_as(&asked, REQUESTED, false);
        assert!(pops(&mut queue, false, 1, &asked), "a draw's pipeline first");
        for p in &resolves[..resolve_limit()] {
            assert!(pops(&mut queue, false, 1, p));
            assert!(p.as_resolve.load(Ordering::Relaxed));
        }
        assert!(queue.pop(false, 1).is_none(), "no more than the limit at once");
        queue.resolves_now -= 1;
        assert!(pops(&mut queue, false, 1, &resolves[resolve_limit()]));
        assert!(queue.pop(true, 1).is_none(), "workers for the screen take none");
        assert_eq!(resolve_limit_of(16), 12);
        assert_eq!(resolve_limit_of(1), 1);
    }

    #[test]
    fn a_paused_pipeline_is_not_queued_until_its_time() {
        let p = job(false);
        p.defer();
        assert!(p.retry_waits());
        assert_eq!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        p.retry_at.store(0, Ordering::Relaxed);
        assert!(!p.retry_waits());
    }

    /// What a worker does once it has made `p`.
    fn finish(queue: &mut Queue, p: &Pending) {
        if p.was_slow.load(Ordering::Relaxed) {
            queue.slow_now -= 1;
        }
    }

    fn pops(queue: &mut Queue, screens_only: bool, limit: usize, p: &Arc<Pending>) -> bool {
        queue.pop(screens_only, limit).is_some_and(|got| Arc::ptr_eq(&got, p))
    }

    /// One slot, held by an early long one: a long first use and a long pass
    /// over the screen wait, quick ones go on (one of them queued after the
    /// long first use, which heads its queue); then the slot goes to the
    /// pass over the screen, then to the first use, each once.
    #[test]
    fn requested_long_ones_wait_for_a_slot_while_quick_ones_go_on() {
        let (held, first_use, screen) = (job(false), job(false), job(true));
        let (quick_use, quick_early) = (job(false), job(false));
        let mut queue = Queue::new();
        assert_eq!(queue.push_in(&held, EARLY, true, true), Some(true));
        assert!(pops(&mut queue, false, 1, &held));
        assert_eq!(queue.slow_now, 1);

        assert_eq!(queue.push_in(&first_use, REQUESTED, true, true), Some(true));
        assert_eq!(queue.push_in(&screen, REQUESTED, true, true), Some(true));
        assert_eq!(queue.push_in(&quick_use, REQUESTED, false, true), Some(true));
        assert_eq!(queue.push_in(&quick_early, EARLY, false, true), Some(true));

        assert!(pops(&mut queue, false, 1, &quick_use));
        assert!(pops(&mut queue, false, 1, &quick_early));
        assert!(queue.pop(false, 1).is_none());
        assert!(queue.pop(true, 1).is_none());
        for quick in [&quick_use, &quick_early] {
            assert!(!quick.was_slow.load(Ordering::Relaxed));
            finish(&mut queue, quick);
        }
        assert_eq!(queue.slow_now, 1, "quick ones hold no slot");

        finish(&mut queue, &held);
        assert!(pops(&mut queue, false, 1, &screen));
        assert!(screen.was_slow.load(Ordering::Relaxed));
        assert!(queue.pop(false, 1).is_none());
        finish(&mut queue, &screen);
        assert!(pops(&mut queue, false, 1, &first_use));
        assert!(first_use.was_slow.load(Ordering::Relaxed));
        assert!(queue.pop(false, 1).is_none());
        finish(&mut queue, &first_use);
        assert_eq!(queue.slow_now, 0);
        assert!(queue.pop(false, 1).is_none());
    }

    /// A long one queued early and then drawn with is in two lists; the
    /// freed slot goes to it as a first use, ahead of an earlier early
    /// one, and it is made once.
    #[test]
    fn a_promoted_long_one_goes_before_the_early_ones_and_is_made_once() {
        let (held, early, promoted) = (job(false), job(false), job(false));
        let mut queue = Queue::new();
        assert_eq!(queue.push_in(&held, EARLY, true, true), Some(true));
        assert!(pops(&mut queue, false, 1, &held));
        assert_eq!(queue.push_in(&early, EARLY, true, true), Some(true));
        assert_eq!(queue.push_in(&promoted, EARLY, true, true), Some(true));
        assert_eq!(queue.push_in(&promoted, REQUESTED, true, true), Some(false));
        assert_eq!(queue.push_in(&promoted, REQUESTED, true, true), None);
        assert!(queue.pop(false, 1).is_none());

        finish(&mut queue, &held);
        assert!(pops(&mut queue, false, 1, &promoted));
        finish(&mut queue, &promoted);
        assert!(pops(&mut queue, false, 1, &early));
        finish(&mut queue, &early);
        // The stale early entry of the promoted one is not made again.
        assert!(queue.pop(false, 1).is_none());
        assert_eq!(queue.slow_now, 0);
    }

    /// Workers that make passes over the screen alone take a long one too
    /// once a slot is free, and still nothing else.
    #[test]
    fn screen_workers_wait_for_a_slot_too() {
        let (held, screen, world) = (job(false), job(true), job(false));
        let mut queue = Queue::new();
        assert_eq!(queue.push_in(&held, REQUESTED, true, true), Some(true));
        assert!(pops(&mut queue, false, 1, &held));
        assert_eq!(queue.push_in(&screen, REQUESTED, true, true), Some(true));
        assert_eq!(queue.push_in(&world, REQUESTED, true, true), Some(true));
        assert!(queue.pop(true, 1).is_none());
        finish(&mut queue, &held);
        assert!(pops(&mut queue, true, 1, &screen));
        finish(&mut queue, &screen);
        assert!(queue.pop(true, 1).is_none());
        assert!(pops(&mut queue, false, 1, &world));
    }

    /// A cache hit: a pipeline made already is not queued at all, and one
    /// not known to take long (the library loads it in milliseconds) holds
    /// no slot. A miss known to take long waits for one.
    #[test]
    fn cache_hits_go_on_while_a_miss_waits() {
        let made = job(false);
        assert!(made.made.set(None).is_ok());
        assert!(ready(&made).is_none());
        assert_eq!(made.queue_state.load(Ordering::Relaxed), NOT_QUEUED);

        let (held, hit, miss) = (job(false), job(false), job(false));
        let mut queue = Queue::new();
        assert_eq!(queue.push_in(&held, REQUESTED, true, true), Some(true));
        assert!(pops(&mut queue, false, 1, &held));
        assert_eq!(queue.push_in(&miss, REQUESTED, true, true), Some(true));
        assert_eq!(queue.push_in(&hit, REQUESTED, false, true), Some(true));
        assert!(pops(&mut queue, false, 1, &hit));
        assert!(!hit.was_slow.load(Ordering::Relaxed));
        assert!(queue.pop(false, 1).is_none());
        finish(&mut queue, &held);
        assert!(pops(&mut queue, false, 1, &miss));
    }

    /// Without a pipeline library (none in tests: no host device) nothing
    /// is loaded, and a pipeline that took long in this run is known to: a
    /// later request for the same key is limited.
    #[test]
    fn without_a_library_a_pipeline_that_took_long_is_limited() {
        let held = job(false);
        // A key of its own: every pipeline of no shaders has the same one,
        // and the others' tests must not find it known to take long.
        let mut again = Pending::new(Vec::new(), None);
        again.key = "low-memory-test-took-long".to_owned();
        let again = Arc::new(again);
        super::super::library::note_time(&again.key, super::super::library::SLOW_MS);
        assert!(super::super::library::slow(&again.key));
        assert!(!super::super::library::slow(&held.key));
        let mut queue = Queue::new();
        assert_eq!(queue.push_in(&held, REQUESTED, true, true), Some(true));
        assert!(pops(&mut queue, false, 1, &held));
        let slow = super::super::library::slow(&again.key);
        assert_eq!(queue.push_in(&again, REQUESTED, slow, true), Some(true));
        assert!(queue.pop(false, 1).is_none());
        finish(&mut queue, &held);
        assert!(pops(&mut queue, false, 1, &again));
    }

    /// The limit is a quarter of the workers there are, the switch's count
    /// included, and that many long first uses are made at once.
    #[test]
    fn the_limit_follows_the_worker_count_asked_for() {
        assert_eq!(slow_limit_of(worker_count(None, 24, None)), 4);
        assert_eq!(slow_limit_of(worker_count(Some(4), 32, None)), 1);
        assert_eq!(slow_limit_of(worker_count(Some(1), 32, None)), 1);
        assert_eq!(slow_limit_of(worker_count(Some(20), 4, None)), 5);
        assert_eq!(slow_limit_of(worker_count(Some(200), 4, None)), 16);

        let limit = slow_limit_of(worker_count(Some(8), 32, None));
        assert_eq!(limit, 2);
        let jobs: Vec<_> = (0..3).map(|_| job(false)).collect();
        let mut queue = Queue::new();
        for p in &jobs {
            assert_eq!(queue.push_in(p, REQUESTED, true, true), Some(true));
        }
        assert!(pops(&mut queue, false, limit, &jobs[0]));
        assert!(pops(&mut queue, false, limit, &jobs[1]));
        assert!(queue.pop(false, limit).is_none());
        finish(&mut queue, &jobs[0]);
        assert!(pops(&mut queue, false, limit, &jobs[2]));
    }

    /// With the switch off, a requested one known to take long is made at
    /// once, as before: over the screen or not, slot held or not.
    #[test]
    fn off_requested_long_ones_take_no_slot() {
        let (held, screen, world) = (job(false), job(true), job(false));
        let mut queue = Queue::new();
        assert_eq!(queue.push_in(&held, EARLY, true, false), Some(true));
        assert!(pops(&mut queue, false, 1, &held));
        assert_eq!(queue.push_in(&screen, REQUESTED, true, false), Some(true));
        assert_eq!(queue.push_in(&world, REQUESTED, true, false), Some(true));
        assert!(pops(&mut queue, true, 1, &screen));
        assert!(pops(&mut queue, false, 1, &world));
        assert!(!screen.was_slow.load(Ordering::Relaxed));
        assert!(!world.was_slow.load(Ordering::Relaxed));
        assert_eq!(queue.slow_now, 1);
        assert!(queue.slow_screen.is_empty() && queue.slow_requested.is_empty());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// From TaynanGT/Vice-Tay 59c47e63a2: another pipeline's completion does
    /// not settle this one's waiters; this one's wakes them all.
    #[test]
    fn completed_pipeline_wakes_its_waiters() {
        let pending = Pending::new(Vec::new(), None);
        let other = Pending::new(Vec::new(), None);
        std::thread::scope(|scope| {
            let (ready, entered) = std::sync::mpsc::channel();
            let mut waiters = Vec::new();
            for _ in 0..4 {
                let ready = ready.clone();
                let p = &pending;
                waiters.push(scope.spawn(move || {
                    let (lock, done) = &p.completion;
                    let guard = lock.lock().unwrap();
                    ready.send(()).unwrap();
                    let (_held, _) =
                        done.wait_timeout_while(guard, Duration::from_secs(2), |_| p.made.get().is_none()).unwrap();
                    assert!(matches!(p.made.get(), Some(None)));
                }));
            }
            for _ in 0..4 {
                entered.recv().unwrap();
            }
            let _ = other.made.set(None);
            other.notify_made();
            assert!(pending.made.get().is_none());
            let _ = pending.made.set(None);
            pending.notify_made();
            for waiter in waiters {
                waiter.join().unwrap();
            }
        });
    }

    /// From foxhound b364baa70: hashes as the pipeline lines print them.
    #[test]
    fn leave_out_takes_sixteen_hex_digits_each() {
        assert_eq!(
            parse_leave_out(" 5DC3B25986622949 ,6f225b641c5b0708,,xyz,123"),
            vec!["5dc3b25986622949".to_owned(), "6f225b641c5b0708".to_owned()]
        );
        assert!(parse_leave_out("").is_empty());
    }

    /// The motion blur's hashes are in the form `VICTORY_LEAVE_OUT` takes,
    /// and include vilocity's one.
    #[test]
    fn motion_blur_hashes_are_leave_out_hashes() {
        let joined = MOTION_BLUR_DOWNSAMPLE.join(",");
        assert_eq!(parse_leave_out(&joined).len(), 4);
        assert!(MOTION_BLUR_DOWNSAMPLE.contains(&"51e19585b4753814"));
    }

    /// A draw into other formats than its pipeline declares finds the
    /// pipeline for them, which exists once per set of formats and is
    /// queued by its first draw like any other (fxceless a35c557).
    #[test]
    fn a_pipeline_for_bound_formats_is_made_once() {
        let mut g = GraphicsState::default();
        g.targets.NumRenderTargets = 1;
        g.targets.RTFormats[0] = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(24);
        let p = Arc::new(Pending::new(Vec::new(), Some(Box::new(g))));
        assert_eq!(p.formats, [24, 0, 0, 0, 0, 0, 0, 0, 0]);
        let g = p.graphics.as_deref().unwrap();
        let (a, b) = ([26, 0, 0, 0, 0, 0, 0, 0, 0], [28, 0, 0, 0, 0, 0, 0, 0, 0]);
        let first = variant(&p, g, &a);
        assert_eq!(first.formats, a);
        assert_ne!(first.key, p.key);
        assert!(Arc::ptr_eq(first, variant(&p, g, &a)));
        let second = variant(&p, g, &b);
        assert_eq!(second.formats, b);
        assert!(!Arc::ptr_eq(first, second));
        assert_ne!(second.key, first.key);
        assert!(Arc::ptr_eq(first, variant(&p, g, &a)));
        assert!(Arc::ptr_eq(second, variant(&p, g, &b)));
        assert_eq!(first.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        assert_eq!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
    }

    #[test]
    fn worker_count_follows_the_processors_and_the_switch() {
        assert_eq!(worker_count(None, 1, None), 2);
        assert_eq!(worker_count(None, 24, None), 16);
        assert_eq!(worker_count(None, 64, None), 16);
        assert_eq!(worker_count(Some(0), 24, None), 1);
        assert_eq!(worker_count(Some(20), 24, None), 20);
    }

    /// `VICTORY_PIPELINE_WORKERS_BY_RAM`: the default count capped by the
    /// RAM (16 GB: 4 of the 16 of 28 processors), an asked one never.
    #[test]
    fn worker_count_by_ram_caps_only_the_default() {
        assert_eq!(worker_count(None, 28, Some(Some(15))), 4);
        assert_eq!(worker_count(None, 28, Some(Some(31))), 12);
        assert_eq!(worker_count(None, 28, Some(None)), 8, "unreadable RAM: a modest PC");
        assert_eq!(worker_count(Some(20), 28, Some(Some(15))), 20);
    }

    /// With the early pipelines held (the commit brake) only those asked
    /// for are taken; the early ones wait, and are taken once let go.
    #[test]
    fn held_early_pipelines_wait_and_asked_ones_go() {
        let mut queue = Queue::new();
        let early = Arc::new(Pending::new(Vec::new(), None));
        let asked = Arc::new(Pending::new(Vec::new(), None));
        assert_eq!(queue.push_as(&early, EARLY, false), Some(true));
        assert_eq!(queue.early_waiting(), 1);
        assert!(queue.pop_held(false, 4, true).is_none(), "the early one is held");
        assert_eq!(queue.push_as(&asked, REQUESTED, false), Some(true));
        let got = queue.pop_held(false, 4, true).expect("the asked one goes");
        assert!(Arc::ptr_eq(&got, &asked));
        let got = queue.pop_held(false, 4, false).expect("let go: the early one");
        assert!(Arc::ptr_eq(&got, &early));
    }

    /// A first use queues the pipeline and, within the budget, gets the
    /// worker's answer (here: no host pipeline for no shaders).
    #[test]
    fn first_use_is_made_by_a_worker() {
        let p = Arc::new(Pending::new(Vec::new(), None));
        assert!(ready(&p).is_none());
        assert_ne!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        let started = Instant::now();
        while p.made.get().is_none() && started.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }
        assert!(matches!(p.made.get(), Some(None)));
    }

    /// A pipeline the compiler crashed on is not made again: no compile.
    #[test]
    fn a_pipeline_on_the_bad_list_is_not_compiled() {
        let mut p = Pending::new(Vec::new(), None);
        p.key = "bad-pipeline-test".to_owned();
        bad_keys(|keys| keys.insert(p.key.clone()));
        let before = SKIPPED_BAD.load(Ordering::Relaxed);
        p.make();
        assert!(matches!(p.made.get(), Some(None)));
        assert!(SKIPPED_BAD.load(Ordering::Relaxed) > before);
    }

    /// `VICTORY_PIPELINE_WAIT_ONCE`: a wait takes the rest of the pipeline's
    /// own budget at most, and never more than the frame has left.
    #[test]
    fn a_wait_takes_no_more_than_the_rest_of_the_pipelines_own_budget() {
        let ms = Duration::from_millis;
        assert_eq!(own_left(ms(500), ms(0), ms(500)), ms(500));
        assert_eq!(own_left(ms(500), ms(0), ms(120)), ms(120));
        assert_eq!(own_left(ms(500), ms(300), ms(500)), ms(200));
        assert_eq!(own_left(ms(500), ms(300), ms(120)), ms(120));
        assert_eq!(own_left(ms(500), ms(500), ms(500)), ms(0));
        assert_eq!(own_left(ms(500), ms(9_000), ms(500)), ms(0));
    }

    /// A pipeline waited for its whole budget before is not waited for
    /// again: a draw with it is dropped at once, in a new frame too.
    #[test]
    fn a_pipeline_waited_for_once_is_not_waited_for_again() {
        if !wait_once() {
            return;
        }
        let p = Pending::new(Vec::new(), None);
        // (A worker has it and does not finish.)
        p.queue_state.store(MAKING, Ordering::Relaxed);
        p.waited_us.store(3_600_000_000, Ordering::Relaxed);
        let started = Instant::now();
        wait(&p, u64::MAX - 11);
        wait(&p, u64::MAX - 12);
        assert!(started.elapsed() < wait_budget().max(Duration::from_millis(200)) / 2);
        assert!(p.made.get().is_none());
        assert_eq!(p.waited_us.load(Ordering::Relaxed), 3_600_000_000);
    }

    #[test]
    fn pending_pipeline_is_recorded_for_the_next_launch() {
        let mut p = Pending::new(Vec::new(), None);
        p.key = "pending-pipeline-test".to_owned();
        // Simulate a worker that has taken the job but cannot finish it yet.
        p.queue_state.store(MAKING, Ordering::Relaxed);
        let p = Arc::new(p);

        assert!(!super::super::library::wanted_early(&p.key));
        assert!(ready(&p).is_none());
        assert!(p.made.get().is_none());
        assert!(super::super::library::wanted_early(&p.key));
    }

    #[test]
    fn draws_promote_early_pipelines_without_claiming_them_twice() {
        let earlier = Arc::new(Pending::new(Vec::new(), None));
        let promoted = Arc::new(Pending::new(Vec::new(), None));
        let requested = Arc::new(Pending::new(Vec::new(), None));
        let mut queue = Queue::new();

        assert_eq!(queue.push(&earlier, EARLY), Some(true));
        assert_eq!(queue.push(&promoted, EARLY), Some(true));
        assert_eq!(queue.push(&requested, REQUESTED), Some(true));
        assert_eq!(queue.push(&promoted, REQUESTED), Some(false));
        assert_eq!(queue.push(&promoted, REQUESTED), None);

        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &requested));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &promoted));
        assert_eq!(queue.push(&promoted, REQUESTED), None);
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &earlier));
        assert!(queue.pop(false, 1).is_none());
    }

    #[test]
    fn pipelines_known_to_take_long_leave_workers_for_the_others() {
        let new = || Arc::new(Pending::new(Vec::new(), None));
        let (long, longer, asked, quick) = (new(), new(), new(), new());
        let mut queue = Queue::new();
        for p in [&long, &longer, &asked] {
            assert_eq!(queue.push_as(p, EARLY, true), Some(true));
        }
        assert_eq!(queue.push_as(&quick, EARLY, false), Some(true));
        // The quick one first, then one long one at a time; one a draw asks
        // for waits for nobody.
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &quick));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &long));
        assert!(queue.pop(false, 1).is_none());
        assert_eq!(queue.push_as(&asked, REQUESTED, true), Some(false));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &asked));
        assert!(!asked.was_slow.load(Ordering::Relaxed));
        assert!(queue.pop(false, 1).is_none());
        queue.slow_now -= 1;
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &longer));
        assert!(queue.pop(false, 1).is_none());
    }

    /// Passes over the screen go before all others, and workers of their own
    /// take nothing else.
    #[test]
    fn passes_over_the_screen_go_first() {
        let of = |screen| {
            let mut p = Pending::new(Vec::new(), None);
            p.screen = screen;
            Arc::new(p)
        };
        let (world, screen) = (of(false), of(true));
        let mut queue = Queue::new();
        assert_eq!(queue.push(&world, REQUESTED), Some(true));
        assert_eq!(queue.push(&screen, REQUESTED), Some(true));
        assert!(Arc::ptr_eq(&queue.pop(true, 1).unwrap(), &screen));
        assert!(queue.pop(true, 1).is_none());
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &world));
    }

    fn in_order(queue: &mut Queue, screens_only: bool, expected: &[&Arc<Pending>]) {
        let made: Vec<_> = std::iter::from_fn(|| queue.pop(screens_only, 1)).collect();
        assert_eq!(made.len(), expected.len());
        for (i, (got, want)) in made.iter().zip(expected).enumerate() {
            assert!(Arc::ptr_eq(got, want), "pipeline {i} out of order");
        }
    }

    /// A pipeline a frame waits for is made next, before those asked for
    /// earlier; those awaited keep their order among themselves.
    /// From ProjectLeonida/mandy ffd3681b29.
    #[test]
    fn an_awaited_pipeline_is_made_before_those_asked_earlier() {
        let new = || Arc::new(Pending::new(Vec::new(), None));
        let (a, b, c, d, e) = (new(), new(), new(), new(), new());
        let mut queue = Queue::new();
        for p in [&a, &b, &c, &d] {
            assert_eq!(queue.push_as(p, REQUESTED, false), Some(true));
        }
        // c, then a, are waited for: they go first, c before a, once each.
        assert!(queue.promote(&c));
        assert!(queue.promote(&a));
        assert!(!queue.promote(&a));
        // One a draw has not asked for, or that a worker has, stays where it is.
        assert!(!queue.promote(&e));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &c));
        assert!(!queue.promote(&c));
        in_order(&mut queue, false, &[&a, &b, &d]);
    }

    /// From ProjectLeonida/mandy ffd3681b29.
    #[test]
    fn an_awaited_early_pipeline_is_claimed_once() {
        let new = || Arc::new(Pending::new(Vec::new(), None));
        let (early, asked) = (new(), new());
        let mut queue = Queue::new();
        assert_eq!(queue.push_as(&early, EARLY, false), Some(true));
        assert_eq!(queue.push_as(&asked, REQUESTED, false), Some(true));
        assert_eq!(queue.push_as(&early, REQUESTED, false), Some(false));
        assert!(queue.promote(&early));
        // Already past asked for: a draw asking again changes nothing.
        assert_eq!(queue.push_as(&early, REQUESTED, false), None);
        // (The early list's stale entry is passed over.)
        in_order(&mut queue, false, &[&early, &asked]);
    }

    /// From ProjectLeonida/mandy ffd3681b29.
    #[test]
    fn an_awaited_pass_over_the_screen_goes_first_among_them() {
        if !screens_first() {
            return;
        }
        let pass = || {
            let mut p = Pending::new(Vec::new(), None);
            p.screen = true;
            Arc::new(p)
        };
        let (first, second) = (pass(), pass());
        let mut queue = Queue::new();
        assert_eq!(queue.push_as(&first, REQUESTED, false), Some(true));
        assert_eq!(queue.push_as(&second, REQUESTED, false), Some(true));
        assert!(queue.promote(&second));
        in_order(&mut queue, true, &[&second, &first]);
    }
}
