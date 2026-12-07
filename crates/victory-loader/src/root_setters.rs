//! The title's two setters of a root shader resource view, detoured at load so that what each
//! stores goes to the graphics side (`victory-gpu`'s `rootsize`): `VICTORY_ROOT_EXACT=1` (or
//! `VICTORY_ROOT_EXACT_CHECK=1`); nothing is patched without one of them.
//!
//! From Voidopcode/Vilocity 6d23dc0fff and eb0ccf088e (Voidopcode, GPL-3.0-or-later, its
//! `native/` tree: `vilocity-native/src/hooks.rs` `root_exact`, `vilocity-game/src/hooks.rs`
//! `RootSizes`, `vilocity-loader/src/detour.rs`; there `VILOCITY_ROOT_EXACT`), re-done in this
//! tree's way of patching the title (`title_quiet`, `heap_sites`): only where the places are and a
//! blake3 hash of the bytes relied on are kept here, not the title's bytes.
//!
//! **What the setters do.** `fn(context, address, size) -> size`: each moves the address it is
//! given from the pager's window A to window B (when it lies in A), stores it and the size (a
//! dword) in the recording context, and marks the view for the context's next bind, which comes
//! on the same thread before the draw or dispatch that reads it. The graphics one is at
//! title+0x4F80240 (address at context+0xDA40), the compute one at title+0x248FF90 (+0xDAC0). The
//! hash of each covers the whole function through its `ret` (the jump to its one outlying block
//! included), so the stores at those offsets are what the hash proves.
//!
//! **The detour.** The title's first instructions (7 bytes each: three pushes and `sub rsp, 20h`;
//! a RIP-relative `mov r9, [rip+d]`, its displacement moved) are copied to code of ours near the
//! image ([`crate::console_insn::near`]) followed by a jump back; the title's entry becomes a
//! `jmp rel32` to a relay to our hook, which calls the copy with the four argument registers as
//! it found them (the graphics setter's outlying block calls on with `r9` as it came), reads what
//! the setter stored, tells it on, and returns what the setter returned. No branch of the
//! function lands inside the 7 bytes (both read through), no base relocation lies under them, and
//! the two bytes after each jump are never run (`int3`).

/// Bytes of the title compared by their hash.
#[derive(Clone, Copy, Debug)]
pub struct Window {
    pub at: usize,
    pub len: usize,
    pub hash: &'static str,
}

/// One setter.
#[derive(Clone, Copy, Debug)]
pub struct Setter {
    /// The function from its entry, hashed.
    pub window: Window,
    /// The bytes moved from its entry (whole instructions, 5 at least).
    pub entry: usize,
    /// A RIP-relative displacement among them: where it is and where its instruction ends
    /// (both from the entry).
    pub rip: Option<(usize, usize)>,
    /// Where it stores the address in the recording context.
    pub stored_at: usize,
}

/// The two setters: graphics, compute.
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub setters: [Setter; 2],
}

/// game_scarlett_master.exe 1.0.2.1 (checked against the image's bytes when this was written).
pub const TITLE: Layout = Layout {
    setters: [
        Setter {
            window: Window {
                at: 0x4f8_0240,
                len: 0x60,
                hash: "f782c6b32395b298ec843af29d087133f240fdf2640747ce524716fc5a859406",
            },
            entry: 7,
            rip: None,
            stored_at: 0xda40,
        },
        Setter {
            window: Window {
                at: 0x248_ff90,
                len: 0x3e,
                hash: "91694c2a0f25a09cd0c8cfd79b2eaed5378859c9d3f2ff89807454013922d29f",
            },
            entry: 7,
            rip: Some((3, 7)),
            stored_at: 0xdac0,
        },
    ],
};

/// What [`apply`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Patched {
    /// Not asked for.
    Off,
    /// How many of the two setters were detoured.
    Done(usize),
    /// The bytes are not the ones expected: left alone.
    Differs,
    Failed(&'static str),
}

/// Told what a setter stored: graphics or compute, the address as the bind will name it, the size.
pub type Learned = fn(compute: bool, address: u64, size: u64);

#[cfg(windows)]
mod hook {
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// The setters as they were (their moved entries), where each stores the address, and who is
    /// told.
    pub(super) static ORIGINAL: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
    pub(super) static STORED_AT: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
    pub(super) static TOLD: AtomicUsize = AtomicUsize::new(0);

    /// In place of setter `N` (graphics, compute).
    pub(super) extern "system" fn set<const N: usize>(context: usize, address: u64, size: u64, r9: u64) -> u64 {
        // SAFETY: the moved entry, set before the detour was written; it takes what the title's
        // function takes (the four argument registers passed as found).
        let original: extern "system" fn(usize, u64, u64, u64) -> u64 =
            unsafe { std::mem::transmute(ORIGINAL[N].load(Ordering::Acquire)) };
        let result = original(context, address, size, r9);
        let told = TOLD.load(Ordering::Acquire);
        if told != 0 && context != 0 {
            // SAFETY: the title's recording context, alive for this call, where the setter just
            // stored the address (the hashed bytes say so).
            let stored = unsafe { ((context + STORED_AT[N].load(Ordering::Relaxed)) as *const u64).read_unaligned() };
            // SAFETY: a `Learned` stored by `apply`.
            let told: super::Learned = unsafe { std::mem::transmute(told) };
            told(N == 1, stored, u64::from(size as u32));
        }
        result
    }
}

/// The relay and the moved entry of setter `k` in our code room: offsets.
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

/// The moved entry of a setter at `at` (`bytes`, its first `s.entry`) as code at `to`: the
/// displacement moved, and a jump back after it.
fn moved_entry(s: &Setter, at: usize, bytes: &[u8], to: usize) -> Option<Vec<u8>> {
    let mut c = bytes.get(..s.entry)?.to_vec();
    if let Some((disp, end)) = s.rip {
        let old = i32::from_le_bytes(c.get(disp..disp + 4)?.try_into().ok()?);
        let target = (at + end) as i64 + i64::from(old);
        let new = i32::try_from(target - (to + end) as i64).ok()?;
        c[disp..disp + 4].copy_from_slice(&new.to_le_bytes());
    }
    let back = to + c.len();
    c.extend(crate::console_insn::jump(back, at + s.entry)?);
    Some(c)
}

fn sane(l: &Layout) -> bool {
    l.setters.iter().all(|s| {
        s.window.hash.len() == 64
            && s.entry >= 5
            && s.entry < s.window.len
            && s.rip.is_none_or(|(d, e)| d + 4 <= e && e <= s.entry)
            && MOVED + s.entry + 5 <= EACH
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

/// Detours both setters of `layout` in the image of `size` bytes at `base`, `learned` told what
/// each stores; both hashes are checked before anything is written.
///
/// # Safety
/// The image stays mapped and no thread runs its code yet; call once.
#[cfg(windows)]
pub unsafe fn apply(base: usize, size: usize, layout: &Layout, learned: Learned) -> Patched {
    use std::sync::atomic::Ordering;
    if !sane(layout) {
        return Patched::Failed("the layout is not consistent");
    }
    let matches = |w: &Window| {
        if !w.at.checked_add(w.len).is_some_and(|end| end <= size) {
            return false;
        }
        // SAFETY: inside the mapped image (checked just above).
        let there = unsafe { std::slice::from_raw_parts((base + w.at) as *const u8, w.len) };
        blake3::hash(there).to_hex().as_str() == w.hash
    };
    if !layout.setters.iter().all(|s| matches(&s.window)) {
        return Patched::Differs;
    }
    let Some(room) = crate::console_insn::near(base + layout.setters[0].window.at) else {
        return Patched::Failed("no room for code near the title's");
    };
    let hooks = [hook::set::<0> as *const () as usize, hook::set::<1> as *const () as usize];
    // Everything made before the title's bytes change.
    let mut jumps = Vec::new();
    for (k, s) in layout.setters.iter().enumerate() {
        let at = base + s.window.at;
        let here = room + k * EACH;
        // SAFETY: inside the image (hashed above).
        let bytes = unsafe { std::slice::from_raw_parts(at as *const u8, s.entry) };
        let (Some(moved), Some(jump)) = (moved_entry(s, at, bytes, here + MOVED), crate::console_insn::jump(at, here + RELAY)) else {
            return Patched::Failed("out of reach");
        };
        let relay = far_jump(hooks[k]);
        // SAFETY: our memory for code (64 KiB, two slots of `EACH`), which nothing runs yet.
        unsafe {
            std::ptr::copy_nonoverlapping(relay.as_ptr(), (here + RELAY) as *mut u8, relay.len());
            std::ptr::copy_nonoverlapping(moved.as_ptr(), (here + MOVED) as *mut u8, moved.len());
        }
        hook::ORIGINAL[k].store(here + MOVED, Ordering::Release);
        hook::STORED_AT[k].store(s.stored_at, Ordering::Relaxed);
        let mut jump = jump.to_vec();
        jump.resize(s.entry, 0xcc);
        jumps.push((at, jump));
    }
    hook::TOLD.store(learned as usize, Ordering::Release);
    let mut done = 0;
    for (at, jump) in jumps {
        // SAFETY: the title's hashed entry, which nothing runs yet; its moved copy is ready.
        done += usize::from(unsafe { write(at, &jump) });
    }
    Patched::Done(done)
}

/// Whether a switch is on (`1`).
fn on(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v.trim() == "1")
}

/// Whether the setters are to be detoured: `VICTORY_ROOT_EXACT=1` or `VICTORY_ROOT_EXACT_CHECK=1`.
pub fn asked() -> bool {
    on("VICTORY_ROOT_EXACT") || on("VICTORY_ROOT_EXACT_CHECK")
}

/// [`apply`] on [`TITLE`] if [`asked`], said once in the log. True if both setters were detoured.
///
/// # Safety
/// As [`apply`].
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize, learned: Learned) -> bool {
    if !asked() {
        return false;
    }
    // SAFETY: by the caller.
    let done = unsafe { apply(base, size, &TITLE, learned) };
    let what = match done {
        Patched::Done(2) => "both detoured".to_string(),
        Patched::Done(n) => format!("{n} of 2 detoured: sizes not used"),
        Patched::Differs => "not the bytes expected (another build?): left alone, root views as before".to_string(),
        Patched::Failed(why) => format!("not patched ({why}): root views as before"),
        Patched::Off => "off".to_string(),
    };
    let line = format!(
        "root views by the title's size (VICTORY_ROOT_EXACT, from Voidopcode/Vilocity 6d23dc0fff/eb0ccf088e): the title's two root view setters {what}"
    );
    if done == Patched::Done(2) {
        tracing::info!("{line}");
    } else {
        tracing::warn!("{line}");
    }
    println!("{line}");
    done == Patched::Done(2)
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

    #[test]
    fn a_moved_rip_relative_load_reads_the_same_place() {
        let s = Setter {
            window: Window { at: 0, len: 16, hash: "" },
            entry: 7,
            rip: Some((3, 7)),
            stored_at: 0,
        };
        let at = 0x1_4000_0000usize;
        let bytes = [0x4c, 0x8b, 0x0d, 0x10, 0x00, 0x00, 0x00];
        let to = at - 0x1000;
        let c = moved_entry(&s, at, &bytes, to).unwrap();
        let disp = i32::from_le_bytes(c[3..7].try_into().unwrap());
        assert_eq!((to + 7) as i64 + i64::from(disp), (at + 7 + 0x10) as i64);
        // And the jump back to after the entry.
        assert_eq!(c[7], 0xe9);
        let rel = i32::from_le_bytes(c[8..12].try_into().unwrap());
        assert_eq!((to + 12) as i64 + i64::from(rel), (at + 7) as i64);
    }

    static TOLD: Mutex<Vec<(bool, u64, u64)>> = Mutex::new(Vec::new());
    fn told(compute: bool, address: u64, size: u64) {
        TOLD.lock().unwrap().push((compute, address, size));
    }

    /// Two made-up setters laid out as the title's are, detoured and called: each still does
    /// what it did and returns what it returned, and what it stored is told; other bytes are
    /// refused.
    #[test]
    fn apply_detours_a_fake_image_and_refuses_other_bytes() {
        // SAFETY: fresh memory of ours, run only where our own code was written.
        unsafe {
            let size = 0x1_0000;
            let image = VirtualAlloc(std::ptr::null(), size, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as *mut u8;
            assert!(!image.is_null());
            std::ptr::write_bytes(image, 0xcc, size);
            let base = image as usize;
            // At 0x100, graphics: push rsi ; push rdi ; push rbx ; sub rsp, 20h ;
            // mov [rcx+40h], rdx ; mov eax, r8d ; add rsp, 20h ; pop rbx ; pop rdi ; pop rsi ; ret.
            let g = [
                0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x48, 0x89, 0x51, 0x40, 0x44, 0x89, 0xc0, 0x48, 0x83, 0xc4, 0x20,
                0x5b, 0x5f, 0x5e, 0xc3,
            ];
            std::ptr::copy_nonoverlapping(g.as_ptr(), image.add(0x100), g.len());
            // At 0x200, compute: mov r9, [rip+0x1f9] (the qword at 0x400) ; mov rax, rdx ;
            // add rax, r9 ; mov [rcx+48h], rax ; mov eax, r8d ; ret.
            let c = [
                0x4c, 0x8b, 0x0d, 0xf9, 0x01, 0x00, 0x00, 0x48, 0x89, 0xd0, 0x4c, 0x01, 0xc8, 0x48, 0x89, 0x41, 0x48, 0x44,
                0x89, 0xc0, 0xc3,
            ];
            std::ptr::copy_nonoverlapping(c.as_ptr(), image.add(0x200), c.len());
            image.add(0x400).cast::<u64>().write_unaligned(0x1000);
            let hash = |at: usize, len: usize| blake3::hash(std::slice::from_raw_parts(image.add(at), len)).to_hex().to_string();
            let leak = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
            let layout = Layout {
                setters: [
                    Setter {
                        window: Window { at: 0x100, len: g.len(), hash: leak(hash(0x100, g.len())) },
                        entry: 7,
                        rip: None,
                        stored_at: 0x40,
                    },
                    Setter {
                        window: Window { at: 0x200, len: c.len(), hash: leak(hash(0x200, c.len())) },
                        entry: 7,
                        rip: Some((3, 7)),
                        stored_at: 0x48,
                    },
                ],
            };
            let mut other = layout;
            other.setters[1].window.hash = leak("0".repeat(64));
            assert_eq!(apply(base, size, &other, told), Patched::Differs);
            assert_eq!(*image.add(0x100), 0x56);
            assert_eq!(apply(base, size, &layout, told), Patched::Done(2));
            assert_eq!(*image.add(0x100), 0xe9);
            assert_eq!(*image.add(0x200), 0xe9);
            let mut context = [0u64; 16];
            let graphics: extern "system" fn(usize, u64, u64, u64) -> u64 = std::mem::transmute(base + 0x100);
            let compute: extern "system" fn(usize, u64, u64, u64) -> u64 = std::mem::transmute(base + 0x200);
            assert_eq!(graphics(context.as_mut_ptr() as usize, 0x5000, 0x1_0000_0040, 7), 0x40);
            assert_eq!(context[8], 0x5000);
            assert_eq!(compute(context.as_mut_ptr() as usize, 0x6000, 0x80, 7), 0x80);
            assert_eq!(context[9], 0x7000);
            assert_eq!(*TOLD.lock().unwrap(), vec![(false, 0x5000, 0x40), (true, 0x7000, 0x80)]);
            VirtualFree(image.cast(), 0, MEM_RELEASE);
        }
    }
}
