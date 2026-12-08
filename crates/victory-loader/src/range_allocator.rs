//! The title's 16-bit-indexed range allocator, two fixes at load
//! (`VICTORY_RANGE_ALLOCATOR_FIX`, on unless `0`; `lock` or `sentinel` for one
//! of them alone):
//!
//! - **The slot check without the lock.** The function at `+0xbc0380`
//!   (`this`, a size, a slot record) reads the slot's two sizes and decides
//!   whether to free and allocate them again **before** taking the
//!   allocator's lock (a recursive critical section of the title's at
//!   `+0x76b8e70`, taken by `+0x4b40` and left by `+0x4d9dab0`); each of the
//!   four helpers it calls then takes and leaves the lock around itself, and
//!   it tail-calls `+0xbc0750`, which reads the slot before it takes the lock
//!   too. Two threads on the same slot can both find it too small and both
//!   free and allocate it again: a live node is freed twice or overwritten,
//!   and the allocator's doubly linked lists become a cycle (the hang the
//!   title's own watchdog ends) or keep a `-1` link that is followed
//!   (`0xc0000005`), after a long session. The fix holds the lock across the
//!   whole function: its first 15 bytes (a prologue with no RIP-relative
//!   operand: pushes, `sub rsp`, two register moves) become a jump to a
//!   wrapper of ours that takes the lock, runs them and the rest of the
//!   function, and leaves the lock.
//!   Why it is safe (read from the build's code, 7 Dec): the lock is
//!   recursive (its owner's thread number and a count: the helpers' own
//!   takings nest); every call the function makes that does more than read
//!   (the four helpers and the tail call's body) already runs under this lock
//!   in the original, so no other lock is taken under it that was not
//!   before, and no new lock order can deadlock; the function reads `rcx`,
//!   `rdx`, `r8` and no stack argument (the wrapper passes `r9` on as well),
//!   and returns a pointer in `rax`; its one caller (`+0x82cd41`) calls its
//!   first byte, and no branch of the title's lands inside the 15 bytes.
//! - **`-1` taken for a free node.** `is_free_node` (`+0xad52d0`) says an
//!   index is free unless it is below `[+0x908f02e]` or equals
//!   `[+0x908f030]` or `[+0x908f032]`, so `0xffff` (a `-1` link) passes. Those
//!   two are the lists' heads, the last two nodes: the allocator's set-up
//!   (`+0x5ba9270`) stores `count - 2` and `count - 1` there, and the node
//!   count is set only there (and zeroed at the end). The `je` (`0x74`) at
//!   `+0xad52e2` becomes `jbe` (`0x76`): an index at or above `count - 2` is
//!   not free, which is exactly the two heads and every index past the
//!   nodes, `0xffff` included; every real node answers as before.
//!
//! Default on: both are exact for the build they are checked against (each
//! place, the lock's taking and leaving, the heads' set-up: blake3 hashes of
//! the bytes relied on, offsets only kept here, as in [`crate::title_quiet`]);
//! another build, or a place another patch of ours changed, is left alone and
//! said in the log. `VICTORY_RANGE_ALLOCATOR_FIX=0` leaves both alone.
//!
//! From ReTerryDavis/ReVIctory fdeff95583 (SovietBearz0r,
//! `VICTORY_RANGE_ALLOCATOR_FIX`, opt-in there), after lobomfz/VIctory-xmem PR
//! #466 a8df01cd62 (vMohammad24, its offsets and the two places; xmem issues
//! #436 and #142). Changed from there: offsets and hashes only (not the
//! title's bytes); the entry is a `jmp rel32` to code of ours near the image
//! ([`crate::console_insn::near`]), the lock's places are read from the
//! hashed bytes; on by default, after reading the code as said above.

use crate::title_quiet::{Patched, Window};

/// Where the places are (image offsets) and the hashes of the bytes relied on.
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    /// The slot-ensure function, whole (to its `ret`); its first
    /// [`PROLOGUE`] bytes are moved.
    pub slot_fn: Window,
    /// A helper's start, through its taking of the lock: `lea rcx, [lock]`
    /// at +8, `call take` at +15.
    pub take_site: Window,
    /// The same helper's leaving: `lea rcx, [lock]` at +0, `jmp leave` at +13.
    pub leave_site: Window,
    /// `is_free_node`, whole; its `je` at [`Layout::je_at`] from the start.
    pub is_free_node: Window,
    pub je_at: usize,
    /// The allocator's set-up, through its stores of the heads (`count - 2`,
    /// `count - 1`): what makes the `jbe` exact.
    pub heads_set: Window,
}

/// game_scarlett_master.exe 1.0.2.1 (no relocation in any window).
pub const TITLE: Layout = Layout {
    slot_fn: Window {
        at: 0xbc_0380,
        len: 0xc2,
        hash: "62e74779b14c10a7627ad89b0560c2becfbf57d15c69de7faf08caa170a61405",
    },
    take_site: Window {
        at: 0xbc_04d0,
        len: 0x14,
        hash: "398e39dad65c2038a322bf5a9934801baa9bd84b1e4d67ad6937f71293bf88c2",
    },
    leave_site: Window {
        at: 0xbc_04fd,
        len: 0x12,
        hash: "5ffecae14db1dc0f8989b0f0e893082d4872105f97e2ad7bdbcf014bbeec8270",
    },
    is_free_node: Window {
        at: 0xad_52d0,
        len: 0x1f,
        hash: "d48203273c47146c44db65aab192030de45c693cd2999650fa28c5a3e25300e5",
    },
    je_at: 0x12,
    heads_set: Window {
        at: 0x5ba_9270,
        len: 0x44,
        hash: "7a1efdb11a16311baef380f099f64791f5bdb4a61899c198f35aeaf6a79b2e22",
    },
};

/// The slot function's bytes moved to our trampoline.
const PROLOGUE: usize = 15;
/// Where the trampoline and the jump to the wrapper go in our memory.
const TRAMPOLINE_AT: usize = 0;
const TO_WRAPPER_AT: usize = 0x20;

/// Which of the two `VICTORY_RANGE_ALLOCATOR_FIX` asks for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Asked {
    pub lock: bool,
    pub sentinel: bool,
}

/// A value of `VICTORY_RANGE_ALLOCATOR_FIX`: unset or `1` both, `0` none,
/// `lock` or `sentinel` that one.
pub fn asked_of(value: Option<&str>) -> Asked {
    match value.map(str::trim) {
        Some("0") => Asked::default(),
        Some("lock") => Asked { lock: true, sentinel: false },
        Some("sentinel") => Asked { lock: false, sentinel: true },
        _ => Asked { lock: true, sentinel: true },
    }
}

/// What became of each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Report {
    pub lock: Patched,
    pub sentinel: Patched,
}

/// The target of a rel32 or disp32 at `field` of an instruction ending at
/// `end` (both addresses).
fn target(bytes: &[u8], field: usize, end: usize) -> usize {
    let rel = i32::from_le_bytes([bytes[field], bytes[field + 1], bytes[field + 2], bytes[field + 3]]);
    end.wrapping_add_signed(rel as isize)
}

/// The lock, its taking and its leaving, read from the two hashed sites at
/// `take` and `leave` (addresses; their bytes `t` and `l`): `None` unless
/// both name the same lock.
fn lock_places(take: usize, t: &[u8], leave: usize, l: &[u8]) -> Option<(usize, usize, usize)> {
    let lea = [0x48, 0x8d, 0x0d];
    if t.len() < 20 || l.len() < 18 || t[8..11] != lea || t[15] != 0xe8 || l[0..3] != lea || l[13] != 0xe9 {
        return None;
    }
    let lock = target(t, 11, take + 15);
    let take_fn = target(t, 16, take + 20);
    let leave_fn = target(l, 14, leave + 18);
    (target(l, 3, leave + 7) == lock).then_some((lock, take_fn, leave_fn))
}

#[cfg(windows)]
mod hook {
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

    type Slot = unsafe extern "system" fn(usize, usize, usize, usize) -> usize;
    type Lock = unsafe extern "system" fn(usize);

    pub(super) static TRAMPOLINE: AtomicUsize = AtomicUsize::new(0);
    pub(super) static TAKE: AtomicUsize = AtomicUsize::new(0);
    pub(super) static LEAVE: AtomicUsize = AtomicUsize::new(0);
    pub(super) static LOCK: AtomicUsize = AtomicUsize::new(0);
    /// Calls through the wrapper, for tests and a look in a debugger.
    pub(super) static CALLS: AtomicU64 = AtomicU64::new(0);

    /// What the slot function's entry jumps to: the allocator's lock held
    /// across the whole function (its moved prologue, then the rest).
    pub(super) unsafe extern "system" fn wrapped(this: usize, size: usize, slot: usize, r9: usize) -> usize {
        CALLS.fetch_add(1, Relaxed);
        // SAFETY: set before the entry was patched to jump here: the title's
        // own taking and leaving of its lock (hash-checked), and the
        // trampoline of the function's own first bytes.
        unsafe {
            let take: Lock = std::mem::transmute(TAKE.load(Relaxed));
            let leave: Lock = std::mem::transmute(LEAVE.load(Relaxed));
            let original: Slot = std::mem::transmute(TRAMPOLINE.load(Relaxed));
            let lock = LOCK.load(Relaxed);
            take(lock);
            let got = original(this, size, slot, r9);
            leave(lock);
            got
        }
    }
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

/// Applies what `asked` names to the image of `size` bytes at `base`.
///
/// # Safety
/// The image stays mapped and no thread runs its code yet. Once per process
/// (the wrapper's places are statics).
#[cfg(windows)]
pub unsafe fn apply(base: usize, size: usize, layout: &Layout, asked: Asked) -> Report {
    use std::sync::atomic::Ordering::Relaxed;
    let mut report = Report { lock: Patched::Off, sentinel: Patched::Off };
    let bytes = |w: &Window| {
        w.at.checked_add(w.len)
            .is_some_and(|end| end <= size)
            // SAFETY: inside the mapped image (checked just above).
            .then(|| unsafe { std::slice::from_raw_parts((base + w.at) as *const u8, w.len) })
    };
    let matches = |w: &Window| bytes(w).is_some_and(|b| blake3::hash(b).to_hex().as_str() == w.hash);

    if asked.sentinel {
        report.sentinel = if !(matches(&layout.is_free_node) && matches(&layout.heads_set)) {
            Patched::Differs
        } else {
            let at = base + layout.is_free_node.at + layout.je_at;
            // SAFETY: inside the hashed window.
            let je = unsafe { std::slice::from_raw_parts(at as *const u8, 2) };
            if je != [0x74, 0x0a] {
                Patched::Failed("the layout does not name the je")
            // SAFETY: the je's opcode byte, in the hashed image, which nothing runs yet.
            } else if unsafe { write(at, &[0x76]) } {
                Patched::Done(1)
            } else {
                Patched::Failed("Windows would not make it writable")
            }
        };
    }

    if asked.lock {
        let places = if matches(&layout.slot_fn) && matches(&layout.take_site) && matches(&layout.leave_site) {
            // (Unwrapped: matched just above.)
            let t = bytes(&layout.take_site).unwrap_or_default();
            let l = bytes(&layout.leave_site).unwrap_or_default();
            lock_places(base + layout.take_site.at, t, base + layout.leave_site.at, l)
        } else {
            None
        };
        report.lock = match places {
            None => Patched::Differs,
            Some(_) if hook::TRAMPOLINE.load(Relaxed) != 0 => Patched::Failed("already hooked once in this process"),
            Some((lock, take, leave)) => {
                let function = base + layout.slot_fn.at;
                match crate::console_insn::near(function) {
                    None => Patched::Failed("no room for code near the title's"),
                    Some(room) => {
                        let trampoline = room + TRAMPOLINE_AT;
                        let to_wrapper = room + TO_WRAPPER_AT;
                        // The moved prologue, then back behind it.
                        let mut t = vec![0u8; PROLOGUE];
                        // SAFETY: the function's first bytes, hashed above.
                        unsafe { std::ptr::copy_nonoverlapping(function as *const u8, t.as_mut_ptr(), PROLOGUE) };
                        let back = crate::console_insn::jump(trampoline + PROLOGUE, function + PROLOGUE);
                        let entry = crate::console_insn::jump(function, to_wrapper);
                        match (back, entry) {
                            (Some(back), Some(entry)) => {
                                t.extend(back);
                                // `jmp [rip+0]` and the wrapper's address.
                                let mut w = vec![0xff, 0x25, 0, 0, 0, 0];
                                w.extend((hook::wrapped as *const () as usize as u64).to_le_bytes());
                                let mut e = entry.to_vec();
                                e.resize(PROLOGUE, 0xcc);
                                hook::TRAMPOLINE.store(trampoline, Relaxed);
                                hook::TAKE.store(take, Relaxed);
                                hook::LEAVE.store(leave, Relaxed);
                                hook::LOCK.store(lock, Relaxed);
                                // SAFETY: our room (64 KiB), which nothing runs yet; then
                                // the function's hashed first bytes, which nothing runs either.
                                unsafe {
                                    std::ptr::copy_nonoverlapping(t.as_ptr(), trampoline as *mut u8, t.len());
                                    std::ptr::copy_nonoverlapping(w.as_ptr(), to_wrapper as *mut u8, w.len());
                                    if write(function, &e) {
                                        Patched::Done(1)
                                    } else {
                                        Patched::Failed("Windows would not make it writable")
                                    }
                                }
                            }
                            _ => Patched::Failed("out of reach"),
                        }
                    }
                }
            }
        };
    }
    report
}

/// Whether every window of [`TITLE`] holds the bytes it was written for in
/// the image at `base` (`size` bytes): what `subrender` asks before it gives
/// the title more recording threads. Nothing is written.
///
/// # Safety
/// The image stays mapped.
#[cfg(windows)]
pub unsafe fn would_patch(base: usize, size: usize) -> bool {
    let l = &TITLE;
    [l.slot_fn, l.take_site, l.leave_site, l.is_free_node, l.heads_set].iter().all(|w| {
        w.at.checked_add(w.len).is_some_and(|end| end <= size)
            // SAFETY: inside the mapped image (checked just above).
            && blake3::hash(unsafe { std::slice::from_raw_parts((base + w.at) as *const u8, w.len) }).to_hex().as_str() == w.hash
    })
}

/// [`apply`] with `VICTORY_RANGE_ALLOCATOR_FIX`, said once in the log.
///
/// # Safety
/// As [`apply`].
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize) -> Report {
    let asked = asked_of(std::env::var("VICTORY_RANGE_ALLOCATOR_FIX").ok().as_deref());
    // SAFETY: by the caller.
    let report = unsafe { apply(base, size, &TITLE, asked) };
    let say = |p: Patched| match p {
        Patched::Off => "off".to_string(),
        Patched::Done(_) => "patched".to_string(),
        Patched::Differs => "not the bytes expected (another build, or a patch of ours there first): left alone".to_string(),
        Patched::Failed(why) => format!("not patched: {why}"),
    };
    let warn = [report.lock, report.sentinel].iter().any(|p| matches!(p, Patched::Differs | Patched::Failed(_)));
    let line = format!(
        "the title's range allocator, once at load (VICTORY_RANGE_ALLOCATOR_FIX=0 leaves it alone): its lock held across the \
         slot check at +{:#x} {}; -1 no free node at +{:#x} {}; from ReTerryDavis/ReVIctory fdeff95583 after lobomfz/VIctory-xmem \
         #466 a8df01cd62",
        TITLE.slot_fn.at,
        say(report.lock),
        TITLE.is_free_node.at + TITLE.je_at,
        say(report.sentinel),
    );
    if warn {
        tracing::warn!("{line}");
    } else {
        tracing::info!("{line}");
    }
    println!("{line}");
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_on_unless_zero() {
        assert_eq!(asked_of(None), Asked { lock: true, sentinel: true });
        assert_eq!(asked_of(Some("1")), Asked { lock: true, sentinel: true });
        assert_eq!(asked_of(Some("0")), Asked::default());
        assert_eq!(asked_of(Some(" lock")), Asked { lock: true, sentinel: false });
        assert_eq!(asked_of(Some("sentinel")), Asked { lock: false, sentinel: true });
    }

    #[test]
    fn the_layout_is_consistent() {
        let all = [TITLE.slot_fn, TITLE.take_site, TITLE.leave_site, TITLE.is_free_node, TITLE.heads_set];
        for (i, a) in all.iter().enumerate() {
            assert_eq!(a.hash.len(), 64);
            for b in &all[i + 1..] {
                assert!(a.at + a.len <= b.at || b.at + b.len <= a.at, "{a:?} and {b:?} overlap");
            }
        }
        assert!(TITLE.slot_fn.len > PROLOGUE);
        assert!(TITLE.je_at + 2 <= TITLE.is_free_node.len);
        assert!(TITLE.take_site.len >= 20 && TITLE.leave_site.len >= 18);
        assert!(TO_WRAPPER_AT >= TRAMPOLINE_AT + PROLOGUE + 5);
    }

    /// `cmp [count - 2], cx` then `jbe`: free only below `count - 2`, so the
    /// heads and everything past the nodes, `-1` included, are not; the
    /// title's `je` let all but the first head through.
    #[test]
    fn jbe_refuses_exactly_the_heads_and_past_the_nodes() {
        let count: u16 = 4099;
        let (head_a, head_b) = (count - 2, count - 1);
        let original = |i: u16| i != head_a && i != head_b;
        let fixed = |i: u16| i < head_a && i != head_b;
        for i in 0..count {
            assert_eq!(original(i), fixed(i), "a real node or head answers as before: {i}");
        }
        assert!(original(0xffff) && !fixed(0xffff));
        assert!(!fixed(count) && !fixed(count + 1));
    }

    #[test]
    fn the_lock_places_are_read_from_the_sites() {
        let mut t = vec![0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x89, 0xce, 0x48, 0x8d, 0x0d];
        t.extend(0x100i32.to_le_bytes());
        t.push(0xe8);
        t.extend((-0x1000i32).to_le_bytes());
        let mut l = vec![0x48, 0x8d, 0x0d];
        l.extend((0x100i32 + 15 - 0x2d - 7).to_le_bytes()); // the same lock, from 0x2d further
        l.extend([0x48, 0x83, 0xc4, 0x28, 0x5f, 0x5e, 0xe9]);
        l.extend(0x40i32.to_le_bytes());
        let (take, leave) = (0x10_0000, 0x10_002d);
        let got = lock_places(take, &t, leave, &l).expect("the same lock");
        assert_eq!(got, (take + 15 + 0x100, take + 20 - 0x1000, leave + 18 + 0x40));
        l[3] ^= 1;
        assert_eq!(lock_places(take, &t, leave, &l), None, "another lock");
    }

    /// The whole of it on a fake image near this test's code: the hashes are
    /// checked, the entry jumps to the wrapper, the lock (ours here, named by
    /// the fake sites as the title's name its own) is held around the body,
    /// the arguments and the return value pass through, two threads are
    /// never in the body at once; the `jbe` patched and run.
    #[cfg(windows)]
    #[test]
    fn apply_patches_a_fake_image() {
        use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::SeqCst};

        static HELD: AtomicBool = AtomicBool::new(false);
        static DEPTH: AtomicU32 = AtomicU32::new(0);
        static LOCK_SEEN: AtomicUsize = AtomicUsize::new(0);
        static BODY_UNLOCKED: AtomicBool = AtomicBool::new(false);
        static BAD_ARGS: AtomicBool = AtomicBool::new(false);
        static INSIDE: AtomicU32 = AtomicU32::new(0);
        static MOST_INSIDE: AtomicU32 = AtomicU32::new(0);
        static LOCK_OBJECT: AtomicUsize = AtomicUsize::new(0);
        static SLOT: AtomicUsize = AtomicUsize::new(0);
        // `is_free_node`'s three words: the first index, the two heads.
        static WORDS: [u16; 3] = [2, 4097, 4098];

        extern "system" fn take(lock: usize) {
            while HELD.swap(true, SeqCst) {
                std::hint::spin_loop();
            }
            DEPTH.fetch_add(1, SeqCst);
            LOCK_SEEN.store(lock, SeqCst);
        }
        extern "system" fn leave(_lock: usize) {
            DEPTH.fetch_sub(1, SeqCst);
            HELD.store(false, SeqCst);
        }
        extern "system" fn body(this: usize, size: u32, slot: usize) -> usize {
            if !HELD.load(SeqCst) {
                BODY_UNLOCKED.store(true, SeqCst);
            }
            if this != 0x1111 || slot != SLOT.load(SeqCst) {
                BAD_ARGS.store(true, SeqCst);
            }
            let inside = INSIDE.fetch_add(1, SeqCst) + 1;
            MOST_INSIDE.fetch_max(inside, SeqCst);
            std::hint::spin_loop();
            INSIDE.fetch_sub(1, SeqCst);
            slot ^ size as usize
        }

        // A fake image near this test's code and statics (rel32 reaches them).
        let image = crate::console_insn::near(take as *const () as usize).expect("room near the test");
        let size = crate::console_insn::STUBS_LEN;
        let lay = |at: usize, code: &[u8]| {
            // SAFETY: our fake image, the code fits it.
            unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), (image + at) as *mut u8, code.len()) };
            code.len()
        };
        let rel = |from_end: usize, to: usize| i32::try_from(to as i64 - from_end as i64).unwrap().to_le_bytes();
        let lock_object = &LOCK_OBJECT as *const _ as usize;

        // The slot function: the title's prologue shape, then `mov rax, body ; call rax ; add rsp, 28h ;
        // pop rbx ; pop rbp ; pop rdi ; pop rsi ; ret`.
        let slot_at = 0x1000;
        let mut f = vec![0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x28, 0x41, 0x8b, 0x68, 0x04, 0x4c, 0x89, 0xc7, 0x48, 0xb8];
        f.extend((body as *const () as usize as u64).to_le_bytes());
        f.extend([0xff, 0xd0, 0x48, 0x83, 0xc4, 0x28, 0x5b, 0x5d, 0x5f, 0x5e, 0xc3]);
        let slot_len = lay(slot_at, &f);
        // The taking site: `push rsi ; push rdi ; sub rsp, 28h ; mov esi, ecx ; lea rcx, [lock] ; call take`.
        let take_at = 0x2000;
        let mut t = vec![0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x89, 0xce, 0x48, 0x8d, 0x0d];
        t.extend(rel(image + take_at + 15, lock_object));
        t.push(0xe8);
        t.extend(rel(image + take_at + 20, take as *const () as usize));
        lay(take_at, &t);
        // The leaving site: `lea rcx, [lock] ; add rsp, 28h ; pop rdi ; pop rsi ; jmp leave`.
        let leave_at = 0x2100;
        let mut l = vec![0x48, 0x8d, 0x0d];
        l.extend(rel(image + leave_at + 7, lock_object));
        l.extend([0x48, 0x83, 0xc4, 0x28, 0x5f, 0x5e, 0xe9]);
        l.extend(rel(image + leave_at + 18, leave as *const () as usize));
        lay(leave_at, &l);
        // is_free_node: `xor eax, eax ; cmp [first], cx ; ja ret ; cmp [head a], cx ; je ret ;
        // cmp [head b], cx ; setne al ; ret`.
        let free_at = 0x3000;
        let words = WORDS.as_ptr() as usize;
        let mut n = vec![0x31, 0xc0, 0x66, 0x39, 0x0d];
        n.extend(rel(image + free_at + 9, words));
        n.extend([0x77, 0x13, 0x66, 0x39, 0x0d]);
        n.extend(rel(image + free_at + 18, words + 2));
        n.extend([0x74, 0x0a, 0x66, 0x39, 0x0d]);
        n.extend(rel(image + free_at + 27, words + 4));
        n.extend([0x0f, 0x95, 0xc0, 0xc3]);
        let free_len = lay(free_at, &n);
        let heads_at = 0x4000;
        let heads_len = lay(heads_at, &[0x90; 0x44]);

        let hash = |at: usize, len: usize| -> &'static str {
            // SAFETY: inside the fake image.
            let b = unsafe { std::slice::from_raw_parts((image + at) as *const u8, len) };
            Box::leak(blake3::hash(b).to_hex().to_string().into_boxed_str())
        };
        let layout = Layout {
            slot_fn: Window { at: slot_at, len: slot_len, hash: hash(slot_at, slot_len) },
            take_site: Window { at: take_at, len: 20, hash: hash(take_at, 20) },
            leave_site: Window { at: leave_at, len: 18, hash: hash(leave_at, 18) },
            is_free_node: Window { at: free_at, len: free_len, hash: hash(free_at, free_len) },
            je_at: 0x12,
            heads_set: Window { at: heads_at, len: heads_len, hash: hash(heads_at, heads_len) },
        };
        type IsFree = unsafe extern "system" fn(u16) -> u8;
        // SAFETY: the fake function as laid out.
        let is_free: IsFree = unsafe { std::mem::transmute(image + free_at) };
        // SAFETY: as above.
        unsafe {
            assert_eq!(is_free(0xffff), 1, "the title's je lets -1 through");
            assert_eq!(is_free(100), 1);
            assert_eq!(is_free(4097), 0);
        }

        // Other bytes: left alone.
        let mut other = layout;
        other.slot_fn.hash = "0000000000000000000000000000000000000000000000000000000000000000";
        other.is_free_node.hash = other.slot_fn.hash;
        // SAFETY: the fake image, which nothing else runs.
        let report = unsafe { apply(image, size, &other, Asked { lock: true, sentinel: true }) };
        assert_eq!(report, Report { lock: Patched::Differs, sentinel: Patched::Differs });

        // SAFETY: as above.
        let report = unsafe { apply(image, size, &layout, Asked { lock: true, sentinel: true }) };
        assert_eq!(report, Report { lock: Patched::Done(1), sentinel: Patched::Done(1) });
        // SAFETY: as above.
        unsafe {
            assert_eq!(is_free(0xffff), 0, "-1 is no free node any more");
            assert_eq!(is_free(4098), 0);
            assert_eq!(is_free(4096), 1, "a real node answers as before");
            assert_eq!(is_free(1), 0);
        }

        let slot_record = Box::leak(Box::new([0u32; 4])).as_ptr() as usize;
        SLOT.store(slot_record, SeqCst);
        type SlotFn = unsafe extern "system" fn(usize, u32, usize) -> usize;
        // SAFETY: the patched fake function.
        let call: SlotFn = unsafe { std::mem::transmute(image + slot_at) };
        let threads: Vec<_> = (0..3)
            .map(|_| {
                std::thread::spawn(move || {
                    for i in 0..200u32 {
                        // SAFETY: as above.
                        let got = unsafe { call(0x1111, 0x100 + i, slot_record) };
                        assert_eq!(got, slot_record ^ (0x100 + i) as usize);
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().expect("a caller");
        }
        assert!(!BODY_UNLOCKED.load(SeqCst), "the body ran without the lock");
        assert!(!BAD_ARGS.load(SeqCst));
        assert_eq!(MOST_INSIDE.load(SeqCst), 1);
        assert_eq!(LOCK_SEEN.load(SeqCst), lock_object);
        assert_eq!(hook::CALLS.load(SeqCst), 600);
        assert!(!HELD.load(SeqCst) && DEPTH.load(SeqCst) == 0, "the lock was let go");
    }
}
