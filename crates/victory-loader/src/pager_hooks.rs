//! The title's streaming pager, detoured at load so that the graphics side (`victory-gpu`'s
//! `finals`) learns when a streamed resource's physical chunks are placed and when they go back
//! to the pager: `VICTORY_FINALS=1` (or `VICTORY_FINALS_CHECK=1`); nothing is patched without one
//! of them.
//!
//! From Voidopcode/Vilocity c850f3510f (Voidopcode, GPL-3.0-or-later, its `native/` tree:
//! `vilocity-native/src/hooks.rs` `streamed_final`, `vilocity-game/src/hooks.rs`
//! `StreamedChunks`, `vilocity-loader/src/detour.rs`; there `VILOCITY_STREAMED_FINAL`), with the
//! same reading in hybrid2391/jaxe (MrEikka, GPL-3.0, `jaxe-gpu/src/streamed.rs`), re-done in
//! this tree's way of patching the title (`root_setters`): only where the places are and a blake3
//! hash of the bytes relied on are kept here, not the title's bytes.
//!
//! **What the three functions do** (each hash covers the whole function, so what is said here of
//! its arguments and of the map's layout is what the hashed bytes do):
//!
//! - title+0x50F75C0, `fn(map)`, no result: every store's place function ends with it, on the
//!   resource's map, once the resource is built. It reads window A's base (title+0x9E1DAC0) and
//!   window B's (title+0x9E1DAD0) and returns at once unless they are one; then it walks the
//!   map's physical chunks (the map: byte +0 the virtual chunks' count, +1 the physical chunks',
//!   chunks of 24 bytes `{source, destination, size}` from +16, the physical ones after the
//!   virtual ones) and writes their cache lines back (`clwb`). A destination is an address in
//!   window A. Our hook calls it as it was, then tells the chunks.
//! - title+0x4F8EB60, `fn(address, size, is_physical)`: gives one chunk's range back to the
//!   pager (a byte flag in the low byte of `r8`); the range can be handed out again at once. Our
//!   hook tells a physical one first, then calls it.
//! - title+0x4F8EA40, `fn(manager, map)`: releases a map's chunks; a chunk under 0x801 bytes goes
//!   back to the tiny slab by itself, and a map with a page count (the word at +2) goes back
//!   whole, neither through the free of one chunk. Our hook tells those first, then calls it.
//!
//! The windows' size is the qword at title+0x9E1DAC8 (the title's compute root view
//! setter, title+0x248FF90, reads A, the size and B in that order to move an address from A to
//! B). The three globals are read at each call.
//!
//! **The detour** is `root_setters`': the first 7 bytes of each (`mov rax, [rip+d]` with its
//! displacement moved; `sub rsp, 98h`; five pushes) are copied to code of ours near the image
//! followed by a jump back, and the title's entry becomes a `jmp rel32` to a relay to our hook,
//! which calls the copy with the four argument registers as it found them. No branch of these
//! functions lands inside the 7 bytes, no base relocation lies in them (their `.pdata` extents
//! and the image's `.reloc` were read when this was written; the place function is a leaf with
//! no `.pdata`, its extent read from its code), and the two bytes after each jump are never run
//! (`int3`).

/// Bytes of the title compared by their hash.
#[derive(Clone, Copy, Debug)]
pub struct Window {
    pub at: usize,
    pub len: usize,
    pub hash: &'static str,
}

/// One detoured function.
#[derive(Clone, Copy, Debug)]
pub struct Function {
    /// The function from its entry, hashed.
    pub window: Window,
    /// The bytes moved from its entry (whole instructions, 5 at least).
    pub entry: usize,
    /// A RIP-relative displacement among them: where it is and where its instruction ends.
    pub rip: Option<(usize, usize)>,
}

/// The pager's three functions (place, free of one chunk, release of a map) and its globals.
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub functions: [Function; 3],
    /// Offsets in the image of window A's base, the windows' size, window B's base.
    pub windows: [usize; 3],
}

const PLACE: usize = 0;
const RELEASE: usize = 1;
const RELEASE_MAP: usize = 2;

/// game_scarlett_master.exe 1.0.2.1 (checked against the image's bytes when this was written).
pub const TITLE: Layout = Layout {
    functions: [
        Function {
            window: Window {
                at: 0x50f_75c0,
                len: 0x59,
                hash: "aeaeb8074346a95a97ae3291448ef7714339eaafff7a666f28ae0dd2f6101bec",
            },
            entry: 7,
            rip: Some((3, 7)),
        },
        Function {
            window: Window {
                at: 0x4f8_eb60,
                len: 0x3a,
                hash: "709563276a4723568a0cf38a45efa1591a2804ba0b2e2c44110bff647c092c19",
            },
            entry: 7,
            rip: None,
        },
        Function {
            window: Window {
                at: 0x4f8_ea40,
                len: 0x116,
                hash: "0b40bc06f96069252f5f396031952795239486d902d10a9cef859d79ab773bc9",
            },
            entry: 7,
            rip: None,
        },
    ],
    windows: [0x9e1_dac0, 0x9e1_dac8, 0x9e1_dad0],
};

/// What [`apply`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Patched {
    Off,
    /// How many of the three were detoured.
    Done(usize),
    /// The bytes are not the ones expected: left alone.
    Differs,
    Failed(&'static str),
}

/// Told of a placed resource: the windows (A's base, size, B's base) and its physical chunks
/// (address in window A, bytes).
pub type Placed = fn(cpu: usize, size: usize, gpu: usize, chunks: &[(usize, usize)]);
/// Told of a physical chunk going back to the pager (before it does): the windows, its address
/// in window A, its bytes, and whether it goes back through a map's release.
pub type Released = fn(cpu: usize, size: usize, gpu: usize, at: usize, len: usize, in_map: bool);

/// The physical chunks of a resource map as the place function walks it: (destination, size).
///
/// # Safety
/// `map` is a resource map the title passed to one of the three functions, alive for the call.
#[cfg(windows)]
unsafe fn physical_chunks(map: usize) -> Vec<(usize, usize)> {
    let map = map as *const u8;
    // SAFETY: by the contract, the header and the chunks it counts.
    unsafe {
        let (virtuals, physicals) = (usize::from(map.read()), usize::from(map.add(1).read()));
        (virtuals..virtuals + physicals)
            .map(|i| {
                let chunk = map.add(16 + 24 * i).cast::<u64>();
                (chunk.add(1).read_unaligned() as usize, chunk.add(2).read_unaligned() as usize)
            })
            .collect()
    }
}

#[cfg(windows)]
mod hook {
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// The functions as they were (their moved entries).
    pub(super) static ORIGINAL: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];
    /// The globals' addresses: window A's base, the size, window B's base.
    pub(super) static GLOBALS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];
    pub(super) static PLACED: AtomicUsize = AtomicUsize::new(0);
    pub(super) static RELEASED: AtomicUsize = AtomicUsize::new(0);
    /// Told of every chunk going back, physical or not (`VICTORY_PIECES`): its address, its bytes.
    pub(super) static ALSO: AtomicUsize = AtomicUsize::new(0);

    fn also(at: usize, len: usize) {
        let also = ALSO.load(Ordering::Acquire);
        if also != 0 && at != 0 {
            // SAFETY: a `fn(usize, usize)` stored by `also_tell`.
            let also: fn(usize, usize) = unsafe { std::mem::transmute(also) };
            also(at, len);
        }
    }

    type Original = extern "system" fn(usize, u64, u64, u64) -> u64;

    fn original(k: usize) -> Original {
        // SAFETY: the moved entry, set before the detour was written; it takes what the title's
        // function takes (the four argument registers passed as found).
        unsafe { std::mem::transmute(ORIGINAL[k].load(Ordering::Acquire)) }
    }

    /// The windows as the title's globals hold them now.
    fn windows() -> (usize, usize, usize) {
        // SAFETY: the title's globals, eight bytes each, in its mapped image (their addresses
        // were stored before the detours were written).
        let read = |i: usize| unsafe { (GLOBALS[i].load(Ordering::Relaxed) as *const usize).read_volatile() };
        (read(0), read(1), read(2))
    }

    fn released(at: usize, len: usize, in_map: bool) {
        let told = RELEASED.load(Ordering::Acquire);
        if told != 0 {
            let (cpu, size, gpu) = windows();
            // SAFETY: a `Released` stored by `apply`.
            let told: super::Released = unsafe { std::mem::transmute(told) };
            told(cpu, size, gpu, at, len, in_map);
        }
    }

    /// In place of the place function: as it was, then the chunks told.
    pub(super) extern "system" fn place(map: usize, rdx: u64, r8: u64, r9: u64) -> u64 {
        let result = original(super::PLACE)(map, rdx, r8, r9);
        let told = PLACED.load(Ordering::Acquire);
        if told != 0 && map != 0 {
            // SAFETY: the map the title passed, alive for this call.
            let chunks = unsafe { super::physical_chunks(map) };
            let (cpu, size, gpu) = windows();
            // SAFETY: a `Placed` stored by `apply`.
            let told: super::Placed = unsafe { std::mem::transmute(told) };
            told(cpu, size, gpu, &chunks);
        }
        result
    }

    /// In place of the free of one chunk: a physical one told first, then as it was.
    pub(super) extern "system" fn release(address: usize, size: u64, is_physical: u64, r9: u64) -> u64 {
        // A byte, in the low byte of its register.
        if is_physical & 0xff != 0 {
            released(address, size as usize, false);
        }
        also(address, size as usize);
        original(super::RELEASE)(address, size, is_physical, r9)
    }

    /// In place of the release of a map: its physical chunks that go back other than through the
    /// free of one chunk told first, then as it was.
    pub(super) extern "system" fn release_map(manager: usize, map: u64, r8: u64, r9: u64) -> u64 {
        if map != 0 && ALSO.load(Ordering::Acquire) != 0 {
            // SAFETY: the map the title passed, alive for this call.
            let (whole, chunks) =
                unsafe { (((map as usize + 2) as *const u16).read_unaligned() != 0, super::physical_chunks(map as usize)) };
            for (at, len) in chunks {
                if whole || len < 0x801 {
                    also(at, len);
                }
            }
        }
        if map != 0 && RELEASED.load(Ordering::Acquire) != 0 {
            // SAFETY: the map the title passed, alive for this call.
            let (whole, chunks) =
                unsafe { (((map as usize + 2) as *const u16).read_unaligned() != 0, super::physical_chunks(map as usize)) };
            for (at, len) in chunks {
                if at != 0 && (whole || len < 0x801) {
                    released(at, len, true);
                }
            }
        }
        original(super::RELEASE_MAP)(manager, map, r8, r9)
    }
}

/// The relay and the moved entry of function `k` in our code room: offsets.
const RELAY: usize = 0;
const MOVED: usize = 16;
const EACH: usize = 64;

/// `jmp [rip+0]` with the 64-bit target after it.
fn far_jump(to: usize) -> [u8; 14] {
    let mut c = [0u8; 14];
    c[..6].copy_from_slice(&[0xff, 0x25, 0, 0, 0, 0]);
    c[6..].copy_from_slice(&(to as u64).to_le_bytes());
    c
}

/// The moved entry of a function at `at` (`bytes`, its first `f.entry`) as code at `to`: the
/// displacement moved, and a jump back after it.
#[cfg(windows)]
fn moved_entry(f: &Function, at: usize, bytes: &[u8], to: usize) -> Option<Vec<u8>> {
    let mut c = bytes.get(..f.entry)?.to_vec();
    if let Some((disp, end)) = f.rip {
        let old = i32::from_le_bytes(c.get(disp..disp + 4)?.try_into().ok()?);
        let target = (at + end) as i64 + i64::from(old);
        let new = i32::try_from(target - (to + end) as i64).ok()?;
        c[disp..disp + 4].copy_from_slice(&new.to_le_bytes());
    }
    let back = to + c.len();
    c.extend(crate::console_insn::jump(back, at + f.entry)?);
    Some(c)
}

fn sane(l: &Layout) -> bool {
    l.functions.iter().all(|f| {
        f.window.hash.len() == 64
            && f.entry >= 5
            && f.entry < f.window.len
            && f.rip.is_none_or(|(d, e)| d + 4 <= e && e <= f.entry)
            && MOVED + f.entry + 5 <= EACH
    })
}

/// Writes `code` over the title's bytes at `at`.
///
/// # Safety
/// `at..at + code.len()` is code of the mapped image that no thread runs.
#[cfg(windows)]
unsafe fn write(at: usize, code: &[u8]) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut old = 0;
    // SAFETY: by the caller; the protection is put back.
    unsafe {
        if VirtualProtect(at as *const _, code.len(), PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return false;
        }
        std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, code.len());
        VirtualProtect(at as *const _, code.len(), old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), at as *const _, code.len());
    }
    true
}

/// Detours the three functions of `layout` in the image of `size` bytes at `base`; all three
/// hashes are checked before anything is written. The releases are written before the
/// placement: a placement told without them would leave ranges final after their release.
///
/// # Safety
/// The image stays mapped and no thread runs its code yet; call once.
#[cfg(windows)]
pub unsafe fn apply(base: usize, size: usize, layout: &Layout, placed: Placed, released: Released) -> Patched {
    use std::sync::atomic::Ordering;
    if !sane(layout) {
        return Patched::Failed("the layout is not consistent");
    }
    if !layout.windows.iter().all(|&g| g.checked_add(8).is_some_and(|end| end <= size)) {
        return Patched::Failed("the pager's globals lie outside the image");
    }
    let matches = |w: &Window| {
        if !w.at.checked_add(w.len).is_some_and(|end| end <= size) {
            return false;
        }
        // SAFETY: inside the mapped image (checked just above).
        let there = unsafe { std::slice::from_raw_parts((base + w.at) as *const u8, w.len) };
        blake3::hash(there).to_hex().as_str() == w.hash
    };
    if !layout.functions.iter().all(|f| matches(&f.window)) {
        return Patched::Differs;
    }
    let Some(room) = crate::console_insn::near(base + layout.functions[0].window.at) else {
        return Patched::Failed("no room for code near the title's");
    };
    let hooks = [
        hook::place as *const () as usize,
        hook::release as *const () as usize,
        hook::release_map as *const () as usize,
    ];
    // Everything made before the title's bytes change.
    let mut jumps = Vec::new();
    for (k, f) in layout.functions.iter().enumerate() {
        let at = base + f.window.at;
        let here = room + k * EACH;
        // SAFETY: inside the image (hashed above).
        let bytes = unsafe { std::slice::from_raw_parts(at as *const u8, f.entry) };
        let (Some(moved), Some(jump)) = (moved_entry(f, at, bytes, here + MOVED), crate::console_insn::jump(at, here + RELAY)) else {
            return Patched::Failed("out of reach");
        };
        let relay = far_jump(hooks[k]);
        // SAFETY: our memory for code (64 KiB, three slots of `EACH`), which nothing runs yet.
        unsafe {
            std::ptr::copy_nonoverlapping(relay.as_ptr(), (here + RELAY) as *mut u8, relay.len());
            std::ptr::copy_nonoverlapping(moved.as_ptr(), (here + MOVED) as *mut u8, moved.len());
        }
        hook::ORIGINAL[k].store(here + MOVED, Ordering::Release);
        let mut jump = jump.to_vec();
        jump.resize(f.entry, 0xcc);
        jumps.push((at, jump));
    }
    for (slot, rva) in hook::GLOBALS.iter().zip(layout.windows) {
        slot.store(base + rva, Ordering::Relaxed);
    }
    hook::PLACED.store(placed as usize, Ordering::Release);
    hook::RELEASED.store(released as usize, Ordering::Release);
    // The releases first, then the placement.
    let mut done = 0;
    for k in [RELEASE, RELEASE_MAP, PLACE] {
        let (at, jump) = &jumps[k];
        if k == PLACE && done != 2 {
            // A release not detoured: nothing is told placed (the releases written end what is
            // final, and nothing is).
            hook::PLACED.store(0, Ordering::Release);
            break;
        }
        // SAFETY: the title's hashed entry, which nothing runs yet; its moved copy is ready.
        done += usize::from(unsafe { write(*at, jump) });
    }
    Patched::Done(done)
}

/// Whether a switch is on (`1`).
fn on(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v.trim() == "1")
}

/// Every chunk that goes back from now on, physical or not, is told to `f` too (its address and
/// bytes, before the title's function runs): streamed buffers as pieces (`VICTORY_PIECES`). Set
/// before [`apply`].
#[cfg(windows)]
pub fn also_tell(f: fn(usize, usize)) {
    hook::ALSO.store(f as usize, std::sync::atomic::Ordering::Release);
}

/// [`apply`] on [`TITLE`] for the pieces' releases alone (no placement or release told
/// otherwise), when the finals did not ask for it. True if all three were detoured.
///
/// # Safety
/// As [`apply`].
#[cfg(windows)]
pub unsafe fn apply_for_pieces(base: usize, size: usize) -> bool {
    fn placed(_: usize, _: usize, _: usize, _: &[(usize, usize)]) {}
    fn released(_: usize, _: usize, _: usize, _: usize, _: usize, _: bool) {}
    // SAFETY: by the caller.
    let done = unsafe { apply(base, size, &TITLE, placed, released) };
    hook::PLACED.store(0, std::sync::atomic::Ordering::Release);
    hook::RELEASED.store(0, std::sync::atomic::Ordering::Release);
    let line = format!("streamed buffers as pieces (VICTORY_PIECES): the title's pager {done:?} for the releases");
    tracing::info!("{line}");
    println!("{line}");
    done == Patched::Done(3)
}

/// Whether the pager is to be detoured: `VICTORY_FINALS=1` or `VICTORY_FINALS_CHECK=1`.
pub fn asked() -> bool {
    on("VICTORY_FINALS") || on("VICTORY_FINALS_CHECK")
}

/// [`apply`] on [`TITLE`] if [`asked`], said once in the log. True if all three were detoured.
///
/// # Safety
/// As [`apply`].
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize, placed: Placed, released: Released) -> bool {
    if !asked() {
        return false;
    }
    // SAFETY: by the caller.
    let done = unsafe { apply(base, size, &TITLE, placed, released) };
    let what = match done {
        Patched::Done(3) => "its placement and both releases detoured".to_string(),
        Patched::Done(n) => format!("{n} of 3 detoured: nothing final"),
        Patched::Differs => "not the bytes expected (another build?): left alone, nothing final".to_string(),
        Patched::Failed(why) => format!("not patched ({why}): nothing final"),
        Patched::Off => "off".to_string(),
    };
    let line = format!("streamed chunks final (VICTORY_FINALS, from Voidopcode/Vilocity c850f3510f): the title's pager {what}");
    if done == Patched::Done(3) {
        tracing::info!("{line}");
    } else {
        tracing::warn!("{line}");
    }
    println!("{line}");
    done == Patched::Done(3)
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
    };

    #[test]
    fn the_layout_is_consistent() {
        assert!(sane(&TITLE));
    }

    static PLACED: Mutex<Vec<(usize, usize, usize, Vec<(usize, usize)>)>> = Mutex::new(Vec::new());
    static RELEASED: Mutex<Vec<(usize, usize, bool)>> = Mutex::new(Vec::new());
    fn placed(cpu: usize, size: usize, gpu: usize, chunks: &[(usize, usize)]) {
        PLACED.lock().unwrap().push((cpu, size, gpu, chunks.to_vec()));
    }
    fn released(_cpu: usize, _size: usize, _gpu: usize, at: usize, len: usize, in_map: bool) {
        RELEASED.lock().unwrap().push((at, len, in_map));
    }

    /// Three made-up functions laid out as the title's are, detoured and called: each still
    /// does what it did and returns what it returned, and what the title says is told; other
    /// bytes are refused.
    #[test]
    fn apply_detours_a_fake_image_and_refuses_other_bytes() {
        // SAFETY: fresh memory of ours, run only where our own code was written.
        unsafe {
            let size = 0x1_0000;
            let image = VirtualAlloc(std::ptr::null(), size, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as *mut u8;
            assert!(!image.is_null());
            std::ptr::write_bytes(image, 0xcc, size);
            let base = image as usize;
            // Globals at 0x800 (A), 0x808 (size), 0x810 (B).
            image.add(0x800).cast::<u64>().write_unaligned(0x1000_0000);
            image.add(0x808).cast::<u64>().write_unaligned(0x100_0000);
            image.add(0x810).cast::<u64>().write_unaligned(0x2000_0000);
            // At 0x100, place: mov rax, [rip+0x6f9] (the global at 0x800) ; mov [rcx+8], rax ;
            // mov eax, 7 ; ret  (a result to see it ran; the title's returns none).
            let p = [0x48, 0x8b, 0x05, 0xf9, 0x06, 0x00, 0x00, 0x48, 0x89, 0x41, 0x08, 0xb8, 0x07, 0x00, 0x00, 0x00, 0xc3];
            std::ptr::copy_nonoverlapping(p.as_ptr(), image.add(0x100), p.len());
            // At 0x200, release: sub rsp, 98h ; mov rax, rdx ; add rsp, 98h ; ret.
            let r = [
                0x48, 0x81, 0xec, 0x98, 0x00, 0x00, 0x00, 0x48, 0x89, 0xd0, 0x48, 0x81, 0xc4, 0x98, 0x00, 0x00, 0x00, 0xc3,
            ];
            std::ptr::copy_nonoverlapping(r.as_ptr(), image.add(0x200), r.len());
            // At 0x300, release of a map: push r15 ; push r14 ; push rsi ; push rdi ; push rbx ;
            // mov rax, rcx ; pop rbx ; pop rdi ; pop rsi ; pop r14 ; pop r15 ; ret.
            let m = [0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x89, 0xc8, 0x5b, 0x5f, 0x5e, 0x41, 0x5e, 0x41, 0x5f, 0xc3];
            std::ptr::copy_nonoverlapping(m.as_ptr(), image.add(0x300), m.len());
            let hash = |at: usize, len: usize| blake3::hash(std::slice::from_raw_parts(image.add(at), len)).to_hex().to_string();
            let leak = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
            let f = |at: usize, len: usize, rip| Function { window: Window { at, len, hash: leak(hash(at, len)) }, entry: 7, rip };
            let layout = Layout {
                functions: [f(0x100, p.len(), Some((3, 7))), f(0x200, r.len(), None), f(0x300, m.len(), None)],
                windows: [0x800, 0x808, 0x810],
            };
            let mut other = layout;
            other.functions[2].window.hash = leak("0".repeat(64));
            assert_eq!(apply(base, size, &other, placed, released), Patched::Differs);
            assert_eq!(*image.add(0x100), 0x48);
            assert_eq!(apply(base, size, &layout, placed, released), Patched::Done(3));
            for at in [0x100, 0x200, 0x300] {
                assert_eq!(*image.add(at), 0xe9);
            }
            // A map: one virtual chunk, two physical; the word at +2 zero (not whole).
            let mut map = [0u8; 16 + 24 * 3];
            map[0] = 1;
            map[1] = 2;
            let chunk = |map: &mut [u8], i: usize, dst: u64, len: u64| {
                map[16 + 24 * i + 8..16 + 24 * i + 16].copy_from_slice(&dst.to_le_bytes());
                map[16 + 24 * i + 16..16 + 24 * i + 24].copy_from_slice(&len.to_le_bytes());
            };
            chunk(&mut map, 0, 0x9999, 0x10);
            chunk(&mut map, 1, 0x1000_1000, 0x2000);
            chunk(&mut map, 2, 0x1000_4000, 0x400);
            let place: extern "system" fn(usize, u64, u64, u64) -> u64 = std::mem::transmute(base + 0x100);
            let release: extern "system" fn(usize, u64, u64, u64) -> u64 = std::mem::transmute(base + 0x200);
            let release_map: extern "system" fn(usize, u64, u64, u64) -> u64 = std::mem::transmute(base + 0x300);
            let mut scratch = [0u64; 2];
            assert_eq!(place(scratch.as_mut_ptr() as usize, 0, 0, 0), 7);
            assert_eq!(scratch[1], 0x1000_0000);
            assert_eq!(place(map.as_mut_ptr() as usize, 0, 0, 0), 7);
            let told = PLACED.lock().unwrap().clone();
            assert_eq!(told.last().unwrap(), &(0x1000_0000, 0x100_0000, 0x2000_0000, vec![(0x1000_1000, 0x2000), (0x1000_4000, 0x400)]));
            assert_eq!(release(0x1000_1000, 0x2000, 0x101, 0), 0x2000);
            assert_eq!(release(0x1000_8000, 0x2000, 0x100, 0), 0x2000);
            assert_eq!(release_map(0x55, map.as_mut_ptr() as u64, 0, 0), 0x55);
            // Only the physical free, and of the map the tiny chunk (not whole).
            assert_eq!(*RELEASED.lock().unwrap(), vec![(0x1000_1000, 0x2000, false), (0x1000_4000, 0x400, true)]);
            VirtualFree(image.cast(), 0, MEM_RELEASE);
        }
    }
}
