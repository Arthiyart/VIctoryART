//! The title's allocator and freer of GPU resource memory (Heap 0, cached,
//! and Heap 2, write-combined) tell the layer each allocation and what the
//! title's CPU does with it (`VICTORY_RECOMP_READBACK=1|2`, or
//! `VICTORY_RECOMP=1|2`; off without them). This patches two functions of
//! the title's code at load; it is no mod loader and loads no DLL.
//!
//! From ReTerryDavis/ReVIctory ee24708fee (its `recomp::mem`, "surgical
//! recompilation", moved into its `victory-recomp` crate in e69bd17; there
//! `VICTORY_RECOMP_READBACK`), re-done in this tree's way of patching the
//! title (`submit_merge`, `descriptor_sites`): only where the functions are
//! and a hash of their bytes are kept here, not the bytes.
//!
//! What the title does (game_scarlett_master.exe 1.0.2.1, image offsets, as
//! ReVIctory read it and checked here against the image's bytes): every
//! buffer and placed resource of the title's GPU memory is allocated by
//! +0x2474690 `(rcx: cpu_access, dl: heap, r8: size, r9: alignment)`. With
//! a size of 0 it returns null. With bit 0 of `cpu_access` set (the CPU
//! writes it) the size is rounded up to 128 bytes and an alignment under 129
//! made 128. Then it jumps to Heap 2's allocator (+0x221ad20) for a heap of
//! 0 or 1, else to Heap 0's (+0x24746d0), with `(rcx: size, rdx: alignment)`.
//! It is freed by +0x1086b0 `(cl: heap, rdx: address)`: if +0x2472e80 says
//! the address is of a special pool (nonzero `al`) it returns, else it jumps
//! to Heap 2's freer (+0x2472ef0) or Heap 0's (+0xbfae70) by the same rule.
//! `cpu_access` is what the title set in the resource's header (its
//! +0x320090): 0 the GPU only, 1 the CPU writes, 2 the CPU reads back, 3
//! both.
//!
//! The patch: the first 14 bytes of each function become `jmp qword
//! [rip+0]` to a function of ours that does what the title's did (the same
//! arguments to the same functions of the title, their return value given
//! back as it is) and tells the layer, through the functions it registered
//! ([`Hooks`]), of the allocation `(address, size as allocated, cpu_access &
//! 3, heap)` after it is made and of the free before it is done (so that an
//! address freed and given out again on another thread is told in order).
//! Both functions are compared whole (61 bytes each, with the targets of
//! their calls and jumps) by their hash before anything is written: another
//! build is left alone, both or neither patched, and said so.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

/// Where the pieces are (image offsets) and the hashes of the bytes relied on.
pub struct Layout {
    /// The allocator: where, how many bytes are compared, their blake3 hash.
    pub alloc_at: usize,
    pub alloc_len: usize,
    pub alloc_hash: &'static str,
    /// The freer: likewise.
    pub free_at: usize,
    pub free_len: usize,
    pub free_hash: &'static str,
    /// What they call: Heap 2's and Heap 0's allocators, the special pool's
    /// test, Heap 2's and Heap 0's freers.
    pub alloc_wc: usize,
    pub alloc_cached: usize,
    pub special: usize,
    pub free_wc: usize,
    pub free_cached: usize,
}

/// game_scarlett_master.exe 1.0.2.1. (The targets below are the ones the
/// hashed bytes call and jump to.)
pub const TITLE: Layout = Layout {
    alloc_at: 0x247_4690,
    alloc_len: 61,
    alloc_hash: "46b072c7ec63974bc707725d199a5be7e6d5fb9ddec60c10c0432c0ea8b236cb",
    free_at: 0x10_86b0,
    free_len: 61,
    free_hash: "faac539e197b89935a5de8acdc507daeb4f19f6e91fab964ec1a64a60c174d59",
    alloc_wc: 0x221_ad20,
    alloc_cached: 0x247_46d0,
    special: 0x247_2e80,
    free_wc: 0x247_2ef0,
    free_cached: 0x0bf_ae70,
};

/// The bytes written over each function's start.
const JUMP_LEN: usize = 14;

/// The layer's functions told of allocations and frees: `on_alloc(address,
/// size, cpu_access, heap)`, `on_free(address)`.
#[derive(Clone, Copy)]
pub struct Hooks {
    pub on_alloc: extern "system" fn(u64, u64, u8, u8),
    pub on_free: extern "system" fn(u64),
}

/// What became of the patch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Patched {
    Done,
    /// The bytes are not the ones expected: left alone.
    Differs,
    Failed(&'static str),
}

/// The title's functions called (absolute), then the layer's.
static ALLOC_WC: AtomicUsize = AtomicUsize::new(0);
static ALLOC_CACHED: AtomicUsize = AtomicUsize::new(0);
static SPECIAL: AtomicUsize = AtomicUsize::new(0);
static FREE_WC: AtomicUsize = AtomicUsize::new(0);
static FREE_CACHED: AtomicUsize = AtomicUsize::new(0);
static ON_ALLOC: AtomicUsize = AtomicUsize::new(0);
static ON_FREE: AtomicUsize = AtomicUsize::new(0);

/// Allocations and frees that went through ours since the start.
pub static CALLS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

type HeapAlloc = unsafe extern "system-unwind" fn(u64, u64) -> u64;
type Special = unsafe extern "system-unwind" fn(u64) -> u64;
type HeapFree = unsafe extern "system-unwind" fn(u64) -> u64;

/// The size and alignment the title's allocator passes on.
fn passed_on(cpu_access: u64, size: u64, align: u64) -> (u64, u64) {
    if cpu_access & 1 != 0 {
        (size.wrapping_add(0x7f) & !0x7f, if align < 0x81 { 0x80 } else { align })
    } else {
        (size, align)
    }
}

/// In place of the title's allocator (+0x2474690).
unsafe extern "system-unwind" fn alloc(cpu_access: u64, heap: u64, size: u64, align: u64) -> u64 {
    if size == 0 {
        return 0;
    }
    let (size, align) = passed_on(cpu_access, size, align);
    let heap = heap as u8;
    let to = if heap <= 1 { ALLOC_WC.load(Relaxed) } else { ALLOC_CACHED.load(Relaxed) };
    // SAFETY: the title's allocator, found before the title ran.
    let got = unsafe { std::mem::transmute::<usize, HeapAlloc>(to)(size, align) };
    CALLS[0].fetch_add(1, Relaxed);
    let tell = ON_ALLOC.load(Relaxed);
    if got != 0 && tell != 0 {
        // SAFETY: registered as such by `apply`.
        let tell: extern "system" fn(u64, u64, u8, u8) = unsafe { std::mem::transmute(tell) };
        tell(got, size, (cpu_access & 3) as u8, heap);
    }
    got
}

/// In place of the title's freer (+0x1086b0).
unsafe extern "system-unwind" fn free(heap: u64, address: u64) -> u64 {
    // SAFETY: the title's functions, found before the title ran.
    unsafe {
        let special = std::mem::transmute::<usize, Special>(SPECIAL.load(Relaxed))(address);
        if special as u8 != 0 {
            return special;
        }
        CALLS[1].fetch_add(1, Relaxed);
        let tell = ON_FREE.load(Relaxed);
        if tell != 0 {
            let tell: extern "system" fn(u64) = std::mem::transmute(tell);
            tell(address);
        }
        let to = if heap as u8 <= 1 { FREE_WC.load(Relaxed) } else { FREE_CACHED.load(Relaxed) };
        std::mem::transmute::<usize, HeapFree>(to)(address)
    }
}

/// `jmp qword [rip+0]` to `to`.
fn jump_to(to: usize) -> [u8; JUMP_LEN] {
    let mut out = [0u8; JUMP_LEN];
    out[..6].copy_from_slice(&[0xff, 0x25, 0, 0, 0, 0]);
    out[6..].copy_from_slice(&(to as u64).to_le_bytes());
    out
}

/// Applies the patch to the image of `size` bytes at `base`.
///
/// # Safety
/// The image stays mapped and no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn apply(base: usize, size: usize, layout: &Layout, hooks: Hooks) -> Patched {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let inside = |at: usize, len: usize| at.checked_add(len).is_some_and(|end| end <= size);
    if layout.alloc_len < JUMP_LEN || layout.free_len < JUMP_LEN {
        return Patched::Failed("the layout is not consistent");
    }
    if !inside(layout.alloc_at, layout.alloc_len)
        || !inside(layout.free_at, layout.free_len)
        || ![layout.alloc_wc, layout.alloc_cached, layout.special, layout.free_wc, layout.free_cached].iter().all(|&at| inside(at, 1))
    {
        return Patched::Failed("outside the image");
    }
    let hash_of = |at: usize, len: usize| {
        // SAFETY: inside the mapped image (checked above).
        let there = unsafe { std::slice::from_raw_parts((base + at) as *const u8, len) };
        blake3::hash(there).to_hex()
    };
    if hash_of(layout.alloc_at, layout.alloc_len).as_str() != layout.alloc_hash
        || hash_of(layout.free_at, layout.free_len).as_str() != layout.free_hash
    {
        return Patched::Differs;
    }
    ALLOC_WC.store(base + layout.alloc_wc, Relaxed);
    ALLOC_CACHED.store(base + layout.alloc_cached, Relaxed);
    SPECIAL.store(base + layout.special, Relaxed);
    FREE_WC.store(base + layout.free_wc, Relaxed);
    FREE_CACHED.store(base + layout.free_cached, Relaxed);
    ON_ALLOC.store(hooks.on_alloc as *const () as usize, Relaxed);
    ON_FREE.store(hooks.on_free as *const () as usize, Relaxed);
    for (at, to) in [(layout.alloc_at, alloc as *const () as usize), (layout.free_at, free as *const () as usize)] {
        let at = base + at;
        let code = jump_to(to);
        // SAFETY: the function's first bytes (hashed above, whole
        // instructions or not: nothing runs them any more, and no branch of
        // the title's lands inside them), made writable for this and put
        // back; nothing runs the title yet.
        unsafe {
            let mut old = 0;
            if VirtualProtect(at as *const _, JUMP_LEN, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
                // (The first may be patched already: it does what the
                // title's did, and tells the layer.)
                return Patched::Failed("Windows would not make it writable");
            }
            std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, JUMP_LEN);
            VirtualProtect(at as *const _, JUMP_LEN, old, &mut old);
            FlushInstructionCache(GetCurrentProcess(), at as *const _, JUMP_LEN);
        }
    }
    Patched::Done
}

/// The rule asked for (0: off, 1, 2): `VICTORY_RECOMP_READBACK` if set, else
/// `VICTORY_RECOMP` (`1`, `on`, `all`, `readback`, `mem`: 1; `2`: 2; as in
/// ReVIctory, where the master switch also turns on its other replaced
/// functions, not ported here).
pub fn asked_mode(master: Option<&str>, readback: Option<&str>) -> u8 {
    let of = |v: &str| match v.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" | "all" | "safe" | "readback" | "mem" => Some(1),
        "2" | "aggressive" => Some(2),
        "0" | "off" | "false" | "no" | "none" => Some(0),
        _ => None,
    };
    if let Some(m) = readback.and_then(of) {
        return m;
    }
    master.map_or(0, |spec| spec.split([',', ';', ' ']).filter_map(of).fold(0, |m, v| if v == 0 { 0 } else { m.max(v) }))
}

/// `VICTORY_RECOMP_CHECK`: 0 (unset), 1 or 2.
pub fn asked_check(v: Option<&str>) -> u8 {
    match v.map(str::trim) {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    }
}

/// Applies the patch when asked (`hooks` is `Some`), says what became of it.
///
/// # Safety
/// As [`apply`].
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize, hooks: Option<Hooks>) -> bool {
    let Some(hooks) = hooks else {
        return false;
    };
    // SAFETY: by the caller.
    let done = unsafe { apply(base, size, &TITLE, hooks) };
    match done {
        Patched::Done => tracing::info!(
            "the title's GPU memory allocator (+{:#x}) and freer (+{:#x}) patched at load to tell the layer each allocation's CPU access (VICTORY_RECOMP_READBACK; from ReTerryDavis/ReVIctory ee24708fee)",
            TITLE.alloc_at,
            TITLE.free_at
        ),
        Patched::Differs => tracing::warn!(
            "VICTORY_RECOMP_READBACK: not patched, the title's allocator and freer are not the ones expected (another build?); nothing is skipped"
        ),
        Patched::Failed(why) => tracing::warn!(why, "VICTORY_RECOMP_READBACK: not patched; nothing is skipped"),
    }
    done == Patched::Done
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicU64;

    static LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn the_switches_read() {
        assert_eq!(asked_mode(None, None), 0);
        assert_eq!(asked_mode(Some("1"), None), 1);
        assert_eq!(asked_mode(Some("2"), None), 2);
        assert_eq!(asked_mode(Some("all"), None), 1);
        assert_eq!(asked_mode(Some("tables,readback"), None), 1);
        assert_eq!(asked_mode(Some("2"), Some("1")), 1);
        assert_eq!(asked_mode(Some("1"), Some("0")), 0);
        assert_eq!(asked_mode(None, Some("2")), 2);
        assert_eq!(asked_mode(Some("0"), None), 0);
        assert_eq!(asked_check(Some("1")), 1);
        assert_eq!(asked_check(Some("2")), 2);
        assert_eq!(asked_check(Some("x")), 0);
    }

    #[test]
    fn sizes_are_passed_on_as_the_title_does() {
        assert_eq!(passed_on(0, 100, 16), (100, 16));
        assert_eq!(passed_on(2, 100, 16), (100, 16));
        assert_eq!(passed_on(1, 1, 16), (128, 128));
        assert_eq!(passed_on(1, 128, 0x80), (128, 0x80));
        assert_eq!(passed_on(1, 129, 0x81), (256, 0x81));
        assert_eq!(passed_on(3, 500, 64), (512, 128));
        // Only the low bit of the low byte counts, as `test cl, 1`.
        assert_eq!(passed_on(0x100, 100, 16), (100, 16));
    }

    static TOLD: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
    static FREED: AtomicU64 = AtomicU64::new(0);
    static CALLED: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

    extern "system-unwind" fn alloc_wc(size: u64, _align: u64) -> u64 {
        CALLED[0].fetch_add(1, Relaxed);
        0x5000_0000 + size
    }
    extern "system-unwind" fn alloc_cached(size: u64, align: u64) -> u64 {
        CALLED[1].fetch_add(1, Relaxed);
        0x6000_0000 + size + align
    }
    extern "system-unwind" fn special(at: u64) -> u64 {
        // Upper bits set as a function may leave them: only `al` counts.
        0xabcd_0000 | u64::from(at == 0x1111)
    }
    extern "system-unwind" fn free_wc(_at: u64) -> u64 {
        CALLED[3].fetch_add(1, Relaxed);
        7
    }
    extern "system-unwind" fn free_cached(_at: u64) -> u64 {
        CALLED[4].fetch_add(1, Relaxed);
        9
    }
    extern "system" fn on_alloc(at: u64, len: u64, access: u8, heap: u8) {
        TOLD[0].store(at, Relaxed);
        TOLD[1].store(len, Relaxed);
        TOLD[2].store(access.into(), Relaxed);
        TOLD[3].store(heap.into(), Relaxed);
    }
    extern "system" fn on_free(at: u64) {
        FREED.store(at, Relaxed);
    }

    #[test]
    fn ours_do_what_the_titles_did_and_tell() {
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        ALLOC_WC.store(alloc_wc as *const () as usize, Relaxed);
        ALLOC_CACHED.store(alloc_cached as *const () as usize, Relaxed);
        SPECIAL.store(special as *const () as usize, Relaxed);
        FREE_WC.store(free_wc as *const () as usize, Relaxed);
        FREE_CACHED.store(free_cached as *const () as usize, Relaxed);
        ON_ALLOC.store(on_alloc as *const () as usize, Relaxed);
        ON_FREE.store(on_free as *const () as usize, Relaxed);
        // SAFETY: the fakes above stand for the title's functions.
        unsafe {
            assert_eq!(alloc(0, 1, 0, 16), 0);
            assert_eq!(CALLED[0].load(Relaxed), 0);
            // Heap 1 (and 0): write-combined; `dl` only (upper bits are noise).
            assert_eq!(alloc(0, 0xff01, 0x8000, 4096), 0x5000_8000);
            assert_eq!(TOLD[0].load(Relaxed), 0x5000_8000);
            assert_eq!(TOLD[1].load(Relaxed), 0x8000);
            assert_eq!(TOLD[2].load(Relaxed), 0);
            assert_eq!(TOLD[3].load(Relaxed), 1);
            // Heap 2 and up: cached; CPU-written sizes rounded.
            assert_eq!(alloc(7, 2, 100, 16), 0x6000_0000 + 128 + 128);
            assert_eq!(TOLD[1].load(Relaxed), 128);
            assert_eq!(TOLD[2].load(Relaxed), 3);
            assert_eq!(TOLD[3].load(Relaxed), 2);
            // The special pool: its answer given back, nothing freed or told.
            assert_eq!(free(1, 0x1111), 0xabcd_0001);
            assert_eq!(FREED.load(Relaxed), 0);
            assert_eq!(CALLED[3].load(Relaxed) + CALLED[4].load(Relaxed), 0);
            assert_eq!(free(1, 0x5000_8000), 7);
            assert_eq!(FREED.load(Relaxed), 0x5000_8000);
            assert_eq!(free(2, 0x6000_0100), 9);
            assert_eq!(FREED.load(Relaxed), 0x6000_0100);
            assert_eq!(CALLED[3].load(Relaxed), 1);
            assert_eq!(CALLED[4].load(Relaxed), 1);
        }
    }

    #[cfg(windows)]
    #[test]
    fn other_bytes_are_left_alone() {
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut image = vec![0xccu8; 0x300_0000];
        let base = image.as_mut_ptr() as usize;
        let hooks = Hooks { on_alloc, on_free };
        // SAFETY: our own memory, nothing runs it.
        let done = unsafe { apply(base, image.len(), &TITLE, hooks) };
        assert_eq!(done, Patched::Differs);
        assert!(image[TITLE.alloc_at..TITLE.alloc_at + 14].iter().all(|&b| b == 0xcc));
        // SAFETY: as above.
        assert_eq!(unsafe { apply(base, 0x100, &TITLE, hooks) }, Patched::Failed("outside the image"));
    }
}
