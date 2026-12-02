//! Big blocks of the process's allocator straight from the system's virtual
//! memory, outside the process heap's lock (`VICTORY_BIG_DIRECT`).
//!
//! The heap makes a block of a megabyte or more with a call for virtual
//! memory of its own, and makes it under its one lock: every other
//! allocation of every thread waits meanwhile. While an area streams in the
//! DirectStorage workers' buffers and the translating threads' maps of a
//! list's table entries grow by such blocks; upstream the translating threads
//! waited for the heap's lock 4-5 % of their wall time and the submitting
//! thread 12 % (RtlAllocateHeap and RtlFreeHeap in RtlEnterCriticalSection,
//! NtAllocateVirtualMemory under it). A block of [`BIG`] bytes or more is now
//! asked of the system by the thread itself, without that lock; the system
//! gives it zeroed.
//!
//! Whether a block is one of these follows from its layout alone (size and
//! alignment), which its release and its reallocation are given again; the
//! switch is read once, at the first big allocation, without allocating:
//! `0` off (all through the inner allocator, as before), anything else on;
//! unset, on with 20 GiB of RAM or less (the line of
//! `victory_gpu::residency::small_host_ram`), off above.
//!
//! From ReTerryDavis/ReVIctory be01a442d (there `crate::bigalloc` of
//! victory-gpu, on everywhere; here a wrapper of the allocator the
//! process already has, so `oom::Reporting` and the diagnostics build's
//! counting allocator keep theirs).
//!
//! Each such block is fresh memory: every 4 KiB page of it is a page fault
//! (a demand-zero one: the kernel zeroes a page it first has to find, on a
//! 16 GB PC with 0.3-1.5 GB free often by taking it off the standby list)
//! at its first touch, and its release is a `VirtualFree` with its TLB
//! shootdowns. A buffer of a few MB made and let go every frame costs some
//! 256 faults a MB each time. `VICTORY_BIG_REUSE_MB=N` (off by default; with
//! the blocks direct): blocks let go are kept, up to N MB, for at most
//! [`KEEP_MS`], and a block asked for of the same size class ([`class`],
//! four classes to a doubling) is given one of them, its pages already
//! there (zeroed by us when asked zeroed). [`stats`] counts the blocks made,
//! reused and alive, whatever the switch (`victory-gpu`'s memory line).

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// Blocks of this many bytes and more are asked of the system directly.
pub const BIG: usize = 1 << 20;
/// The system's granularity: alignments up to it are met.
const GRANULE: usize = 64 << 10;

/// 0: not read yet; 1: on; 2: off.
static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

fn on() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match ON.load(Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let on = switched_on();
            // The first reader decides; every later call sees that.
            let _ = ON.compare_exchange(0, if on { 1 } else { 2 }, Relaxed, Relaxed);
            ON.load(Relaxed) == 1
        }
    }
}

/// `VICTORY_BIG_DIRECT` (and the PC's RAM when it is unset), read without
/// allocating.
#[cfg(windows)]
fn switched_on() -> bool {
    use windows_sys::Win32::System::Environment::GetEnvironmentVariableW;
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    const NAME: &str = "VICTORY_BIG_DIRECT";
    // (Terminated: one zero more than the name's units.)
    let mut name = [0u16; NAME.len() + 1];
    for (to, from) in name.iter_mut().zip(NAME.encode_utf16()) {
        *to = from;
    }
    let mut value = [0u16; 8];
    // SAFETY: a terminated name and a buffer of the size given.
    let n = unsafe { GetEnvironmentVariableW(name.as_ptr(), value.as_mut_ptr(), value.len() as u32) };
    if n > 0 {
        return !(n == 1 && value[0] == u16::from(b'0'));
    }
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
    ok && m.ullTotalPhys <= 20 << 30
}

#[cfg(not(windows))]
fn switched_on() -> bool {
    false
}

/// Blocks kept for reuse at most ([`Reuse`]).
pub const SLOTS: usize = 64;
/// A block kept longer than this goes back to the system at the next
/// block let go.
pub const KEEP_MS: u64 = 2_000;
/// Blocks bigger than this are never kept.
const KEEP_MOST: usize = 64 << 20;

/// `VICTORY_BIG_REUSE_MB` in bytes: `usize::MAX` not read yet, 0 off.
static REUSE_CAP: AtomicUsize = AtomicUsize::new(usize::MAX);

/// The blocks kept for reuse.
static REUSE: Reuse = Reuse::new();

/// The bytes blocks may be kept up to ([`REUSE_CAP`]; 0: none kept, sizes
/// as asked). Read once, at the first big block, without allocating: the
/// size classes stand from then on, for the blocks' releases too.
fn reuse_cap() -> usize {
    match REUSE_CAP.load(Ordering::Relaxed) {
        usize::MAX => {
            let cap = reuse_switch().map_or(0, |mb| mb.saturating_mul(1 << 20)).min(usize::MAX - 1);
            let _ = REUSE_CAP.compare_exchange(usize::MAX, cap, Ordering::Relaxed, Ordering::Relaxed);
            REUSE_CAP.load(Ordering::Relaxed)
        }
        cap => cap,
    }
}

/// `VICTORY_BIG_REUSE_MB`'s whole number of MB, read without allocating.
#[cfg(windows)]
fn reuse_switch() -> Option<usize> {
    use windows_sys::Win32::System::Environment::GetEnvironmentVariableW;
    const NAME: &str = "VICTORY_BIG_REUSE_MB";
    let mut name = [0u16; NAME.len() + 1];
    for (to, from) in name.iter_mut().zip(NAME.encode_utf16()) {
        *to = from;
    }
    let mut value = [0u16; 12];
    // SAFETY: a terminated name and a buffer of the size given.
    let n = unsafe { GetEnvironmentVariableW(name.as_ptr(), value.as_mut_ptr(), value.len() as u32) } as usize;
    parse_mb(value.get(..n)?)
}

#[cfg(not(windows))]
fn reuse_switch() -> Option<usize> {
    None
}

/// A whole number of MB written in UTF-16 (spaces around it allowed).
fn parse_mb(units: &[u16]) -> Option<usize> {
    let mut mb: usize = 0;
    let mut any = false;
    for u in units.iter().copied().skip_while(|&u| u == u16::from(b' ')) {
        match u {
            0x30..=0x39 => {
                mb = mb.checked_mul(10)?.checked_add(usize::from(u - 0x30))?;
                any = true;
            }
            0x20 => break,
            _ => return None,
        }
    }
    any.then_some(mb)
}

/// The size class of a big block of `size` bytes: four to a doubling, so
/// at most a quarter more than asked, and whole 64 KiB granules from 1 MiB
/// on. The pages past what was asked are committed but never touched by
/// the asker: they cost commit, not memory, until a reuse at that size.
pub fn class(size: usize) -> usize {
    if size == 0 {
        return 0;
    }
    let top = usize::BITS - 1 - size.leading_zeros();
    let step = ((1usize << top) / 4).max(1);
    size.div_ceil(step).saturating_mul(step)
}

/// A block kept: its address (0: an empty slot), class and when it was let go.
#[derive(Clone, Copy)]
struct Slot {
    at: usize,
    class: usize,
    since_ms: u64,
}

impl Slot {
    const EMPTY: Slot = Slot { at: 0, class: 0, since_ms: 0 };
}

/// Blocks let go, kept for the next block asked of their class. Nothing in
/// it allocates (it runs inside the process's allocator).
pub struct Reuse {
    slots: Mutex<[Slot; SLOTS]>,
    /// The bytes kept.
    held: AtomicUsize,
}

impl Default for Reuse {
    fn default() -> Self {
        Reuse::new()
    }
}

impl Reuse {
    pub const fn new() -> Reuse {
        Reuse { slots: Mutex::new([Slot::EMPTY; SLOTS]), held: AtomicUsize::new(0) }
    }

    /// The bytes kept now.
    pub fn held(&self) -> usize {
        self.held.load(Ordering::Relaxed)
    }

    /// A block of `class` kept, the one let go last; `None` if there is none.
    pub fn take(&self, class: usize) -> Option<usize> {
        let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let slot = slots.iter_mut().filter(|s| s.at != 0 && s.class == class).max_by_key(|s| s.since_ms)?;
        let at = std::mem::replace(slot, Slot::EMPTY).at;
        self.held.fetch_sub(class, Ordering::Relaxed);
        Some(at)
    }

    /// Keeps the block at `at` of `class` bytes, with at most `cap` bytes
    /// kept in all, at `now_ms`. Blocks that go back to the system (kept
    /// longer than [`KEEP_MS`], or the oldest, for room) are put in `out`;
    /// returns whether the block was kept, and how many are in `out`.
    pub fn keep(&self, at: usize, class: usize, cap: usize, now_ms: u64, out: &mut [usize; SLOTS]) -> (bool, usize) {
        let mut n = 0;
        let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        for s in slots.iter_mut() {
            if s.at != 0 && now_ms.saturating_sub(s.since_ms) > KEEP_MS {
                out[n] = s.at;
                n += 1;
                self.held.fetch_sub(s.class, Ordering::Relaxed);
                *s = Slot::EMPTY;
            }
        }
        if class > cap || class > KEEP_MOST {
            return (false, n);
        }
        // Room: the oldest go first, until the block fits and a slot is free.
        while slots.iter().all(|s| s.at != 0) || self.held.load(Ordering::Relaxed) + class > cap {
            let Some(oldest) = slots.iter_mut().filter(|s| s.at != 0).min_by_key(|s| s.since_ms) else {
                return (false, n);
            };
            out[n] = oldest.at;
            n += 1;
            self.held.fetch_sub(oldest.class, Ordering::Relaxed);
            *oldest = Slot::EMPTY;
        }
        let Some(free) = slots.iter_mut().find(|s| s.at == 0) else {
            return (false, n);
        };
        *free = Slot { at, class, since_ms: now_ms };
        self.held.fetch_add(class, Ordering::Relaxed);
        (true, n)
    }
}

/// Big blocks since the start: made by the system (count, bytes), given
/// again from those kept (count, bytes), released to the system; and the
/// bytes alive (as asked of the system: whole classes with the reuse).
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// [`stats`]' numbers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Blocks made by the system and their bytes, since the start.
    pub made: u64,
    pub made_bytes: u64,
    /// Blocks given again from those kept and their bytes, since the start.
    pub reused: u64,
    pub reused_bytes: u64,
    /// Blocks released to the system, since the start.
    pub released: u64,
    /// Bytes of big blocks in use now, and kept for reuse now.
    pub alive_bytes: u64,
    pub kept_bytes: u64,
    /// `VICTORY_BIG_REUSE_MB` in bytes (0: off, or not read yet).
    pub cap: u64,
}

/// What the big blocks did ([`Stats`]).
pub fn stats() -> Stats {
    let c = |i: usize| COUNTS[i].load(Ordering::Relaxed);
    let cap = REUSE_CAP.load(Ordering::Relaxed);
    Stats {
        made: c(0),
        made_bytes: c(1),
        reused: c(2),
        reused_bytes: c(3),
        released: c(4),
        alive_bytes: c(5),
        kept_bytes: REUSE.held() as u64,
        cap: if cap == usize::MAX { 0 } else { cap as u64 },
    }
}

#[cfg(windows)]
fn now_ms() -> u64 {
    // SAFETY: no arguments.
    unsafe { windows_sys::Win32::System::SystemInformation::GetTickCount64() }
}

#[cfg(not(windows))]
fn now_ms() -> u64 {
    0
}

/// A big block of `size` bytes (zeroed if asked): one kept of its class,
/// else the system's.
fn big_alloc(size: usize, zeroed: bool) -> *mut u8 {
    let cap = reuse_cap();
    let bytes = if cap == 0 { size } else { class(size) };
    if cap != 0
        && let Some(at) = REUSE.take(bytes)
    {
        let at = at as *mut u8;
        if zeroed {
            // SAFETY: a kept block of `bytes` >= `size`, ours alone now.
            unsafe { std::ptr::write_bytes(at, 0, size) };
        }
        COUNTS[2].fetch_add(1, Ordering::Relaxed);
        COUNTS[3].fetch_add(bytes as u64, Ordering::Relaxed);
        COUNTS[5].fetch_add(bytes as u64, Ordering::Relaxed);
        return at;
    }
    let at = system_alloc(bytes);
    if !at.is_null() {
        COUNTS[0].fetch_add(1, Ordering::Relaxed);
        COUNTS[1].fetch_add(bytes as u64, Ordering::Relaxed);
        COUNTS[5].fetch_add(bytes as u64, Ordering::Relaxed);
    }
    at
}

/// Lets go of a big block asked as `size` bytes: kept for reuse, or the
/// system's again.
fn big_free(at: *mut u8, size: usize) {
    let cap = reuse_cap();
    let bytes = if cap == 0 { size } else { class(size) };
    COUNTS[5].fetch_sub(bytes as u64, Ordering::Relaxed);
    if cap != 0 {
        let mut out = [0usize; SLOTS];
        let (kept, n) = REUSE.keep(at as usize, bytes, cap, now_ms(), &mut out);
        for &gone in &out[..n] {
            system_free(gone as *mut u8);
        }
        COUNTS[4].fetch_add(n as u64, Ordering::Relaxed);
        if kept {
            return;
        }
    }
    system_free(at);
    COUNTS[4].fetch_add(1, Ordering::Relaxed);
}

/// Whether a block of `layout` is asked of the system directly.
fn direct(layout: &Layout) -> bool {
    layout.size() >= BIG && layout.align() <= GRANULE && on()
}

#[cfg(windows)]
fn system_alloc(size: usize) -> *mut u8 {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    // SAFETY: a fresh reservation and commit of our own.
    unsafe { VirtualAlloc(std::ptr::null(), size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE).cast() }
}

#[cfg(windows)]
fn system_free(at: *mut u8) {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
    // SAFETY: a block `system_alloc` made, released whole.
    unsafe { VirtualFree(at.cast(), 0, MEM_RELEASE) };
}

#[cfg(not(windows))]
fn system_alloc(_: usize) -> *mut u8 {
    std::ptr::null_mut()
}

#[cfg(not(windows))]
fn system_free(_: *mut u8) {}

/// The allocator `A` (the system's by default), with the big blocks asked of
/// the system's virtual memory directly.
pub struct Direct<A = System>(pub A);

impl Direct {
    /// The system's allocator, big blocks direct.
    pub const SYSTEM: Self = Direct(System);
}

// SAFETY: blocks go to the inner allocator or to the system's virtual
// memory, and each comes back to the one it came from (decided by its
// layout, the same at its release and reallocation).
unsafe impl<A: GlobalAlloc> GlobalAlloc for Direct<A> {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if direct(&layout) {
            return big_alloc(layout.size(), false);
        }
        // SAFETY: the caller's contract, passed on.
        unsafe { self.0.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if direct(&layout) {
            // (The system gives its pages zeroed; a kept block is zeroed.)
            return big_alloc(layout.size(), true);
        }
        // SAFETY: the caller's contract, passed on.
        unsafe { self.0.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        if direct(&layout) {
            big_free(at, layout.size());
            return;
        }
        // SAFETY: the caller's contract, passed on.
        unsafe { self.0.dealloc(at, layout) }
    }

    unsafe fn realloc(&self, at: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let Ok(new) = Layout::from_size_align(size, layout.align()) else {
            return std::ptr::null_mut();
        };
        if !direct(&layout) && !direct(&new) {
            // SAFETY: the caller's contract, passed on.
            return unsafe { self.0.realloc(at, layout, size) };
        }
        // With the reuse a block holds its whole class: within it, it stays.
        if direct(&layout) && direct(&new) && reuse_cap() != 0 && class(layout.size()) == class(size) {
            return at;
        }
        // SAFETY: a valid layout of a non-zero size (`realloc`'s contract).
        let moved = unsafe { self.alloc(new) };
        if !moved.is_null() {
            // SAFETY: both blocks hold at least the bytes copied; distinct
            // blocks; the old one goes where it came from.
            unsafe {
                std::ptr::copy_nonoverlapping(at, moved, layout.size().min(size));
                self.dealloc(at, layout);
            }
        }
        moved
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    /// Big blocks come zeroed, keep what was written over reallocations
    /// across the threshold either way, and go back to where they came from.
    // From ReTerryDavis/ReVIctory be01a442d
    #[test]
    fn big_blocks_keep_their_bytes_across_the_threshold() {
        // Whatever the PC: the switch on for this test's process.
        ON.store(1, std::sync::atomic::Ordering::Relaxed);
        let heap = Direct::SYSTEM;
        // SAFETY: layouts of non-zero sizes; each block released with its own.
        unsafe {
            let small = Layout::from_size_align(4096, 16).unwrap();
            let at = heap.alloc(small);
            assert!(!at.is_null());
            std::ptr::write_bytes(at, 0xab, 4096);
            let grown = heap.realloc(at, small, 3 * BIG);
            assert!(!grown.is_null());
            assert!((0..4096).all(|i| *grown.add(i) == 0xab));
            let big = Layout::from_size_align(3 * BIG, 16).unwrap();
            let shrunk = heap.realloc(grown, big, 1000);
            assert!((0..1000).all(|i| *shrunk.add(i) == 0xab));
            heap.dealloc(shrunk, Layout::from_size_align(1000, 16).unwrap());
            let zeroed = heap.alloc_zeroed(Layout::from_size_align(BIG, 4096).unwrap());
            assert!((0..BIG).step_by(4093).all(|i| *zeroed.add(i) == 0));
            heap.dealloc(zeroed, Layout::from_size_align(BIG, 4096).unwrap());
        }
    }

    /// Size classes: four to a doubling, never less than asked, at most a
    /// quarter more, whole 64 KiB granules from a MiB on.
    #[test]
    fn size_classes_are_four_to_a_doubling() {
        assert_eq!(class(BIG), BIG);
        assert_eq!(class(BIG + 1), BIG + (BIG / 4));
        assert_eq!(class(3 * BIG), 3 * BIG);
        assert_eq!(class(6 * BIG), 6 * BIG);
        assert_eq!(class(7 * BIG + 5), 8 * BIG);
        for size in (BIG..64 * BIG).step_by(12_345) {
            let c = class(size);
            assert!(c >= size && c - size <= size / 4, "{size} -> {c}");
            assert_eq!(c % GRANULE, 0, "{size} -> {c}");
        }
    }

    #[test]
    fn the_switch_reads_whole_megabytes() {
        let units = |s: &str| s.encode_utf16().collect::<Vec<u16>>();
        assert_eq!(parse_mb(&units("256")), Some(256));
        assert_eq!(parse_mb(&units(" 64 ")), Some(64));
        assert_eq!(parse_mb(&units("0")), Some(0));
        assert_eq!(parse_mb(&units("")), None);
        assert_eq!(parse_mb(&units("12a")), None);
        assert_eq!(parse_mb(&units("-1")), None);
    }

    /// Kept blocks: given again by class, the last let go first; within the
    /// cap, the oldest go back for room; after `KEEP_MS` they go back at the
    /// next block let go; a block bigger than the cap is not kept.
    #[test]
    fn kept_blocks_are_given_by_class_within_the_cap() {
        let reuse = Reuse::new();
        let mut out = [0usize; SLOTS];
        let mb = 1usize << 20;
        assert_eq!(reuse.keep(0x1000_0000, 2 * mb, 5 * mb, 100, &mut out), (true, 0));
        assert_eq!(reuse.keep(0x2000_0000, 2 * mb, 5 * mb, 200, &mut out), (true, 0));
        assert_eq!(reuse.held(), 4 * mb);
        // Room for 3 MiB: the oldest goes back.
        assert_eq!(reuse.keep(0x3000_0000, 3 * mb, 5 * mb, 300, &mut out), (true, 1));
        assert_eq!(out[0], 0x1000_0000);
        assert_eq!(reuse.held(), 5 * mb);
        assert_eq!(reuse.take(4 * mb), None);
        assert_eq!(reuse.take(3 * mb), Some(0x3000_0000));
        assert_eq!(reuse.take(2 * mb), Some(0x2000_0000));
        assert_eq!(reuse.take(2 * mb), None);
        assert_eq!(reuse.held(), 0);
        // Bigger than the cap: not kept, nothing goes.
        assert_eq!(reuse.keep(0x4000_0000, 6 * mb, 5 * mb, 400, &mut out), (false, 0));
        // The last let go of a class comes first.
        reuse.keep(0x5000_0000, mb, 5 * mb, 500, &mut out);
        reuse.keep(0x6000_0000, mb, 5 * mb, 600, &mut out);
        assert_eq!(reuse.take(mb), Some(0x6000_0000));
        // Kept too long: back to the system at the next block let go.
        let (kept, n) = reuse.keep(0x7000_0000, mb, 5 * mb, 600 + KEEP_MS + 1, &mut out);
        assert!(kept);
        assert_eq!(&out[..n], &[0x5000_0000]);
        assert_eq!(reuse.held(), mb);
        // All slots full: the oldest goes for a slot.
        let reuse = Reuse::new();
        for i in 0..SLOTS {
            assert_eq!(reuse.keep(0x1_0000 * (i + 1), 1, usize::MAX >> 1, i as u64, &mut out), (true, 0));
        }
        assert_eq!(reuse.keep(0xdead_0000, 1, usize::MAX >> 1, 1_000, &mut out), (true, 1));
        assert_eq!(out[0], 0x1_0000);
    }

    /// Through the allocator with the reuse on: a block let go is given again
    /// to the next of its class, zeroed when asked zeroed, holds its class
    /// over a reallocation within it, and the counts follow.
    #[test]
    fn the_allocator_reuses_blocks_let_go() {
        ON.store(1, Ordering::Relaxed);
        // 256 MiB kept at most (sizes on class lines, so a block made before
        // the switch was set is released alike).
        REUSE_CAP.store(256 << 20, Ordering::Relaxed);
        let heap = Direct::SYSTEM;
        let size = 5 * BIG + 4096;
        let layout = Layout::from_size_align(size, 16).unwrap();
        // SAFETY: layouts of non-zero sizes; each block released with its own.
        unsafe {
            let before = stats();
            let a = heap.alloc(layout);
            assert!(!a.is_null());
            std::ptr::write_bytes(a, 0x5a, size);
            heap.dealloc(a, layout);
            let b = heap.alloc_zeroed(layout);
            assert_eq!(b, a, "the block let go is given again");
            assert!((0..size).step_by(4093).all(|i| *b.add(i) == 0));
            // Within the class (over 5 MiB up to 6 MiB) a reallocation stays.
            let grown = heap.realloc(b, layout, 6 * BIG);
            assert_eq!(grown, b);
            let after = stats();
            assert!(after.reused > before.reused);
            assert!(after.made > before.made);
            heap.dealloc(grown, Layout::from_size_align(6 * BIG, 16).unwrap());
            // Taken again so the test leaves nothing kept of this class.
            let c = heap.alloc(layout);
            assert!(!c.is_null());
            system_free(c);
            COUNTS[5].fetch_sub(class(size) as u64, Ordering::Relaxed);
        }
    }

    /// What a fresh block costs against a kept one (ignored: a measurement,
    /// run alone with `--ignored --nocapture`): a 4 MiB buffer made, written
    /// whole and let go, 256 times, from the system each time and from the
    /// blocks kept.
    #[test]
    #[ignore]
    fn fresh_blocks_against_kept_ones() {
        const ROUNDS: usize = 256;
        let size = 4 * BIG;
        let time = |fresh: bool| {
            let reuse = Reuse::new();
            let mut out = [0usize; SLOTS];
            let started = std::time::Instant::now();
            for _ in 0..ROUNDS {
                let at = if fresh { None } else { reuse.take(size) }.map_or_else(|| system_alloc(size), |at| at as *mut u8);
                assert!(!at.is_null());
                // SAFETY: a block of `size` bytes of ours.
                unsafe { std::ptr::write_bytes(at, 0x11, size) };
                if fresh {
                    system_free(at);
                } else {
                    let (kept, n) = reuse.keep(at as usize, size, 64 * BIG, now_ms(), &mut out);
                    out[..n].iter().for_each(|&gone| system_free(gone as *mut u8));
                    if !kept {
                        system_free(at);
                    }
                }
            }
            if let Some(at) = reuse.take(size) {
                system_free(at as *mut u8);
            }
            started.elapsed().as_secs_f64() * 1e3 / ROUNDS as f64
        };
        let (fresh, kept) = (time(true), time(false));
        println!(
            "a 4 MiB block made, written whole and let go: fresh {fresh:.3} ms ({:.2} us a page of 4 KiB), kept {kept:.3} ms",
            fresh * 1e3 / (size / 4096) as f64
        );
    }
}
