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

use std::alloc::{GlobalAlloc, Layout, System};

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
            return system_alloc(layout.size());
        }
        // SAFETY: the caller's contract, passed on.
        unsafe { self.0.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if direct(&layout) {
            // (The system gives its pages zeroed.)
            return system_alloc(layout.size());
        }
        // SAFETY: the caller's contract, passed on.
        unsafe { self.0.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        if direct(&layout) {
            system_free(at);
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
}
