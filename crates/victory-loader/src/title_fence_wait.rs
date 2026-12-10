//! The title's fence wait parks its thread on the fence's value instead of
//! spinning (`VICTORY_TITLE_FENCE_WAIT=1`), or only counts what that wait
//! costs (`VICTORY_TITLE_FENCE_WAIT=count`); off without either.
//!
//! **What the title does.** `fn(fence, expected, descriptor, mode)` at
//! `+0x4fb0ad0` waits until the value at the fence's address (vtable slot
//! `0x60`, our `victory-gpu` `fence.rs` `gpu_address`) reaches `expected`.
//! The descriptor holds a context (`+0`) and a compare function (`+8`); the
//! default compare is `+0x10a330` (`sub rcx, rdx ; bt rcx, 55 ; setae al`:
//! reached when bit 55 of `observed - expected` is clear, a wrapping
//! compare). A value of `u64::MAX` (a lost device) takes a path of its own.
//! Until the value is reached the function loops on `monitorx`/`mwaitx` on
//! the value's line, with a timer. On an Intel host those two fault and
//! `crate::console_insn` turns them into a no-op and `pause` at their first
//! fault: the loop becomes a busy spin of one core per waiting thread.
//!
//! **The detour.** Our hook takes the title's place at its entry
//! (`crate::subrender::detour`'s way, as `root_setters`: the first 6 bytes,
//! three pushes, moved to code of ours with a jump back). For the default
//! descriptor (context 0, the default compare) and a value that is not
//! `u64::MAX` it compares once, spins 64 times (`pause`), then waits on the
//! value's address with `WaitOnAddress` for 1 ms at a time until the value
//! is reached. Every store of a fence's value on our side (`fence::set`,
//! `fence::written`) calls `WakeByAddressAll` while this is on, so a parked
//! thread wakes at once; a store we do not see (the title's own, at the
//! address) is seen within 1 ms. Anything else (another compare, a context,
//! a lost device, a null pointer, an unaligned address) goes to the title's
//! function as it was. The function returns nothing (`rax` is not set on
//! its exits).
//!
//! `=count` puts a hook in the same place that only counts the calls, those
//! whose value was already reached on entry, and the time spent in the
//! title's function, to see whether the wait costs enough to matter before
//! turning `=1` on. Both say their counts once a minute in the log.
//!
//! The function's first 0x180 bytes (through its wait loop) and the default
//! compare are compared by their blake3 hash before anything is written;
//! another build is left alone and said so.
//!
//! From larpcity/larp 25234f6 (ExzoTikStyle, larp #4477, `LARP_OPT_FENCE_WAIT`);
//! the same idea in niansi12580/kestrel-next fddffe6 (`KN_OPT_FENCE_WAIT`).
//! Changed from there: off by default, hash-checked windows instead of the
//! entry bytes, the `=count` mode, the counters once a minute.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// Bytes of the title compared by their hash.
#[derive(Clone, Copy, Debug)]
pub struct Window {
    pub at: usize,
    pub len: usize,
    pub hash: &'static str,
}

/// Where the wait and its default compare are, and how many bytes of the
/// wait's entry are moved.
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub wait: Window,
    pub compare: Window,
    pub entry: usize,
}

/// game_scarlett_master.exe 1.0.2.1 (no relocation in either window; the
/// first 6 bytes are `push r15 ; push r14 ; push r13`, which no branch of
/// the function enters).
pub const TITLE: Layout = Layout {
    wait: Window {
        at: 0x4fb_0ad0,
        len: 0x180,
        hash: "bc3a06d2a292d3b9ed369d03c07502e4e7e8acb9a811c470e6204bada2e5dbbf",
    },
    compare: Window {
        at: 0x10_a330,
        len: 0xc,
        hash: "0234bb11962b033a9023e07f88dfcf832e08d1999918232c68273c5b3e8229da",
    },
    entry: 6,
};

/// What the switch asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    /// `=1`: park on the value.
    Wait,
    /// `=count`: the title's wait as it is, counted.
    Count,
}

/// `VICTORY_TITLE_FENCE_WAIT` (its value): `1` waits, `count` counts,
/// anything else (unset, `0`) is off.
pub fn mode_of(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        Some("1") => Mode::Wait,
        Some(v) if v.eq_ignore_ascii_case("count") => Mode::Count,
        _ => Mode::Off,
    }
}

/// Whether the title's wait reached `expected` with `observed` there: the
/// default compare's rule.
pub fn reached(observed: u64, expected: u64) -> bool {
    observed.wrapping_sub(expected) & (1 << 55) == 0
}

/// How many `pause`s before parking.
const SPINS: u32 = 64;
/// One park's longest wait (a store we do not see is seen this late).
const PARK_MS: u32 = 1;

#[repr(C)]
struct Descriptor {
    context: usize,
    compare: usize,
}

type Wait = extern "system" fn(*const u8, u64, *const Descriptor, u8);

static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static DEFAULT_COMPARE: AtomicUsize = AtomicUsize::new(0);

/// The counters said once a minute.
static FAST: AtomicU64 = AtomicU64::new(0);
static SPIN: AtomicU64 = AtomicU64::new(0);
static WAKE: AtomicU64 = AtomicU64::new(0);
static TIMEOUT: AtomicU64 = AtomicU64::new(0);
static TIMEOUTS: AtomicU64 = AtomicU64::new(0);
static FALLBACK: AtomicU64 = AtomicU64::new(0);
static PARKED_US: AtomicU64 = AtomicU64::new(0);
/// `=count`: calls, those already reached on entry, time in the title's.
static CALLS: AtomicU64 = AtomicU64::new(0);
static ALREADY: AtomicU64 = AtomicU64::new(0);
static INSIDE_US: AtomicU64 = AtomicU64::new(0);
static LONGEST_US: AtomicU64 = AtomicU64::new(0);
/// When the counters are said next (ms from the first call), 0 before the first.
static NEXT_SAY: AtomicU64 = AtomicU64::new(0);

fn original() -> Wait {
    // SAFETY: the moved entry, stored before the detour was written; it
    // takes what the title's function takes.
    unsafe { std::mem::transmute::<usize, Wait>(ORIGINAL.load(Ordering::Acquire)) }
}

/// The fence's value, if `fence` and `descriptor` are the ones the hook
/// handles (the default compare, no context, an aligned address).
///
/// # Safety
/// The title's arguments to its wait.
#[cfg(windows)]
unsafe fn default_value<'a>(fence: *const u8, descriptor: *const Descriptor) -> Option<&'a AtomicU64> {
    if fence.is_null() || descriptor.is_null() {
        return None;
    }
    // SAFETY: the title's live descriptor for this call.
    let d = unsafe { &*descriptor };
    if d.context != 0 || d.compare != DEFAULT_COMPARE.load(Ordering::Relaxed) {
        return None;
    }
    // SAFETY: the title's live fence: its address method at slot 0x60.
    let address: extern "system" fn(*const u8) -> u64 =
        unsafe { std::mem::transmute(*(*fence.cast::<*const usize>()).add(0x60 / size_of::<usize>())) };
    let at = address(fence);
    if at == 0 || at & 7 != 0 {
        return None;
    }
    // SAFETY: the fence's aligned value, alive while the title waits on it.
    Some(unsafe { &*(at as *const AtomicU64) })
}

/// Says the counters if a minute has passed since they were last said.
#[cfg(windows)]
fn say_now_and_then(mode: Mode) {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let now = START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64;
    let next = NEXT_SAY.load(Ordering::Relaxed);
    if now < next || NEXT_SAY.compare_exchange(next, now + 60_000, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let r = |c: &AtomicU64| c.load(Ordering::Relaxed);
    match mode {
        Mode::Wait => tracing::info!(
            fast = r(&FAST),
            spin = r(&SPIN),
            wake = r(&WAKE),
            timeout = r(&TIMEOUT),
            timeouts = r(&TIMEOUTS),
            fallback = r(&FALLBACK),
            parked_ms = r(&PARKED_US) / 1000,
            "the title's fence wait parks on the value (VICTORY_TITLE_FENCE_WAIT=1): reached at once, in the spin, \
             woken, after a 1 ms timeout; 1 ms timeouts; left to the title's own wait; total parked (since start)"
        ),
        Mode::Count => tracing::info!(
            calls = r(&CALLS),
            already = r(&ALREADY),
            inside_ms = r(&INSIDE_US) / 1000,
            longest_us = r(&LONGEST_US),
            "the title's fence wait, counted (VICTORY_TITLE_FENCE_WAIT=count): calls, already reached on entry, \
             time in the title's wait, its longest call (since start)"
        ),
        Mode::Off => {}
    }
}

/// `=1`: in place of the title's wait.
#[cfg(windows)]
extern "system" fn parked(fence: *const u8, expected: u64, descriptor: *const Descriptor, mode: u8) {
    say_now_and_then(Mode::Wait);
    let fallback = || {
        FALLBACK.fetch_add(1, Ordering::Relaxed);
        original()(fence, expected, descriptor, mode);
    };
    // SAFETY: the title's arguments.
    let Some(value) = (unsafe { default_value(fence, descriptor) }) else {
        return fallback();
    };
    let mut observed = value.load(Ordering::Acquire);
    if observed == u64::MAX {
        return fallback();
    }
    if reached(observed, expected) {
        FAST.fetch_add(1, Ordering::Relaxed);
        return;
    }
    for _ in 0..SPINS {
        std::hint::spin_loop();
        observed = value.load(Ordering::Acquire);
        if observed == u64::MAX {
            return fallback();
        }
        if reached(observed, expected) {
            SPIN.fetch_add(1, Ordering::Relaxed);
            return;
        }
    }
    let started = std::time::Instant::now();
    loop {
        // SAFETY: the fence's aligned value and our copy of what it held, 8
        // bytes each.
        let woken = unsafe {
            windows_sys::Win32::System::Threading::WaitOnAddress(
                (value as *const AtomicU64).cast(),
                (&raw const observed).cast(),
                8,
                PARK_MS,
            )
        } != 0;
        observed = value.load(Ordering::Acquire);
        if observed == u64::MAX {
            PARKED_US.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
            return fallback();
        }
        if reached(observed, expected) {
            PARKED_US.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
            (if woken { &WAKE } else { &TIMEOUT }).fetch_add(1, Ordering::Relaxed);
            return;
        }
        if !woken {
            TIMEOUTS.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// `=count`: the title's wait, counted.
#[cfg(windows)]
extern "system" fn counted(fence: *const u8, expected: u64, descriptor: *const Descriptor, mode: u8) {
    say_now_and_then(Mode::Count);
    CALLS.fetch_add(1, Ordering::Relaxed);
    // SAFETY: the title's arguments.
    if let Some(value) = unsafe { default_value(fence, descriptor) } {
        let observed = value.load(Ordering::Acquire);
        if observed != u64::MAX && reached(observed, expected) {
            ALREADY.fetch_add(1, Ordering::Relaxed);
        }
    }
    let started = std::time::Instant::now();
    original()(fence, expected, descriptor, mode);
    let us = started.elapsed().as_micros() as u64;
    INSIDE_US.fetch_add(us, Ordering::Relaxed);
    LONGEST_US.fetch_max(us, Ordering::Relaxed);
}

/// What [`apply`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Patched {
    Off,
    Done,
    /// The bytes are not the ones expected: left alone.
    Differs,
    Failed(&'static str),
}

/// Detours the title's fence wait of `layout` in the image of `size` bytes
/// at `base` with the hook for `mode`.
///
/// # Safety
/// The image stays mapped and no thread runs its code yet; call once.
#[cfg(windows)]
pub unsafe fn apply(base: usize, size: usize, layout: &Layout, mode: Mode) -> Patched {
    let hook = match mode {
        Mode::Off => return Patched::Off,
        Mode::Wait => parked as *const () as usize,
        Mode::Count => counted as *const () as usize,
    };
    let matches = |w: &Window| {
        if !w.at.checked_add(w.len).is_some_and(|end| end <= size) {
            return false;
        }
        // SAFETY: inside the mapped image (checked just above).
        let there = unsafe { std::slice::from_raw_parts((base + w.at) as *const u8, w.len) };
        blake3::hash(there).to_hex().as_str() == w.hash
    };
    if !(matches(&layout.wait) && matches(&layout.compare)) {
        return Patched::Differs;
    }
    if !(5..layout.wait.len).contains(&layout.entry) {
        return Patched::Failed("the layout is not consistent");
    }
    DEFAULT_COMPARE.store(base + layout.compare.at, Ordering::Relaxed);
    let at = base + layout.wait.at;
    // SAFETY: inside the hashed window.
    let entry = unsafe { std::slice::from_raw_parts(at as *const u8, layout.entry) }.to_vec();
    // SAFETY: the hashed entry is whole instructions (pushes) that no branch
    // enters and that hold no relative operand; the hooks have the
    // function's signature and live as long as the process; nothing runs
    // the title yet.
    match unsafe { crate::subrender::detour::detour(at, &entry, &[], hook, &ORIGINAL) } {
        Ok(()) => Patched::Done,
        Err(_) => Patched::Failed("the detour could not be placed"),
    }
}

/// [`apply`] on [`TITLE`] as `VICTORY_TITLE_FENCE_WAIT` asks, said once in
/// the log.
///
/// # Safety
/// As [`apply`].
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize) -> Patched {
    let mode = mode_of(std::env::var("VICTORY_TITLE_FENCE_WAIT").ok().as_deref());
    if mode == Mode::Off {
        return Patched::Off;
    }
    // SAFETY: by the caller.
    let done = unsafe { apply(base, size, &TITLE, mode) };
    let what = match done {
        Patched::Done => "detoured".to_string(),
        Patched::Differs => "not the bytes expected (another build, or a patch of ours there first): left alone".to_string(),
        Patched::Failed(why) => format!("not patched: {why}"),
        Patched::Off => "off".to_string(),
    };
    let line = format!(
        "the title's fence wait at +{:#x} {} (VICTORY_TITLE_FENCE_WAIT={}): {what}; from larpcity/larp 25234f6",
        TITLE.wait.at,
        if mode == Mode::Wait { "parks on the fence's value after 64 spins" } else { "is counted" },
        if mode == Mode::Wait { "1" } else { "count" },
    );
    if done == Patched::Done {
        tracing::info!("{line}");
    } else {
        tracing::warn!("{line}");
    }
    println!("{line}");
    done
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_off_unless_asked() {
        assert_eq!(mode_of(None), Mode::Off);
        assert_eq!(mode_of(Some("0")), Mode::Off);
        assert_eq!(mode_of(Some("")), Mode::Off);
        assert_eq!(mode_of(Some(" 1 ")), Mode::Wait);
        assert_eq!(mode_of(Some("count")), Mode::Count);
        assert_eq!(mode_of(Some("COUNT")), Mode::Count);
    }

    /// The title's own compare (`+0x10a330`): bit 55 of the difference.
    // From larpcity/larp 25234f6 (ExzoTikStyle)
    #[test]
    fn the_compare_wraps_as_the_titles() {
        assert!(reached(42, 42));
        assert!(!reached(41, 42));
        assert!(reached(1, u64::MAX - 1));
        assert!(!reached(1 << 55, 0));
    }

    /// A made-up wait laid out as the title's: detoured, a default
    /// descriptor parks until another thread's store and wake; another
    /// compare goes to the original; other bytes are refused.
    #[cfg(windows)]
    #[test]
    fn apply_detours_a_fake_wait_and_parks_until_woken() {
        use std::sync::atomic::AtomicU8;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };
        use windows_sys::Win32::System::Threading::WakeByAddressAll;

        // The fence: a vtable with the address method at 0x60, and a value.
        #[repr(C)]
        struct Fake {
            vtable: *const usize,
            value: AtomicU64,
        }
        extern "system" fn address(fence: *const Fake) -> u64 {
            // SAFETY: our fake fence.
            (&raw const unsafe { &*fence }.value) as u64
        }
        let mut table = [0usize; 13];
        table[12] = address as *const () as usize;

        // SAFETY: fresh memory of ours, run only where our own code was written.
        unsafe {
            let size = 0x1_0000;
            let image = VirtualAlloc(std::ptr::null(), size, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as *mut u8;
            assert!(!image.is_null());
            std::ptr::write_bytes(image, 0xcc, size);
            let base = image as usize;
            // At 0x100, the "original": push r15 ; push r14 ; push r13 ;
            // mov byte [rip+0xf3], 1 (at 0x200) ; pop r13 ; pop r14 ; pop r15 ; ret.
            let w = [
                0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0xc6, 0x05, 0xf3, 0x00, 0x00, 0x00, 0x01, 0x41, 0x5d, 0x41, 0x5e, 0x41,
                0x5f, 0xc3,
            ];
            std::ptr::copy_nonoverlapping(w.as_ptr(), image.add(0x100), w.len());
            // At 0x300, the default compare (its bytes do not matter here).
            let c = [0x48, 0x29, 0xd1, 0x48, 0x0f, 0xba, 0xe1, 0x37, 0x0f, 0x93, 0xc0, 0xc3];
            std::ptr::copy_nonoverlapping(c.as_ptr(), image.add(0x300), c.len());
            let hash = |at: usize, len: usize| blake3::hash(std::slice::from_raw_parts(image.add(at), len)).to_hex().to_string();
            let leak = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
            let layout = Layout {
                wait: Window { at: 0x100, len: w.len(), hash: leak(hash(0x100, w.len())) },
                compare: Window { at: 0x300, len: c.len(), hash: leak(hash(0x300, c.len())) },
                entry: 6,
            };
            let mut other = layout;
            other.compare.hash = leak("0".repeat(64));
            assert_eq!(apply(base, size, &other, Mode::Wait), Patched::Differs);
            assert_eq!(*image.add(0x100), 0x41);
            assert_eq!(apply(base, size, &layout, Mode::Wait), Patched::Done);
            assert_eq!(*image.add(0x100), 0xe9);

            let ran = &*image.add(0x200).cast::<AtomicU8>();
            ran.store(0, Ordering::SeqCst);
            let wait: Wait = std::mem::transmute(base + 0x100);
            let fence = Box::leak(Box::new(Fake { vtable: table.as_ptr(), value: AtomicU64::new(3) }));
            let fence_at = &raw const *fence as usize;
            let default = Descriptor { context: 0, compare: base + 0x300 };
            // Reached: back at once, the original not run.
            wait(fence_at as *const u8, 3, &default, 0);
            assert_eq!(ran.load(Ordering::SeqCst), 0);
            // Not reached: parked until a store and a wake.
            let waker = std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(30));
                // (The leaked fake fence; in the unsafe block above.)
                let value = &(*(fence_at as *const Fake)).value;
                value.store(5, Ordering::Release);
                WakeByAddressAll((value as *const AtomicU64).cast());
            });
            let t = std::time::Instant::now();
            wait(fence_at as *const u8, 5, &default, 0);
            assert!(t.elapsed() >= std::time::Duration::from_millis(20));
            waker.join().unwrap();
            assert_eq!(ran.load(Ordering::SeqCst), 0);
            assert!(WAKE.load(Ordering::Relaxed) + TIMEOUT.load(Ordering::Relaxed) >= 1);
            // Another compare: the title's own wait.
            let custom = Descriptor { context: 0, compare: base + 0x400 };
            wait(fence_at as *const u8, 5, &custom, 1);
            assert_eq!(ran.load(Ordering::SeqCst), 1);
            assert!(FALLBACK.load(Ordering::Relaxed) >= 1);
            VirtualFree(image.cast(), 0, MEM_RELEASE);
        }
    }
}
