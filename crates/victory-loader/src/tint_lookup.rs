//! The title's per-object instance lookup gives up on a key its map does not
//! hold (`VICTORY_TINT_LOOP_FIX`, on unless `0`), at load.
//!
//! **What loops.** The frame's instance map (its group count at
//! `+0x876fc48`, its groups at `[+0x876fc50]`) is a hash map of groups of 16
//! one-byte tags (the hash's low seven bits; `0x80` an empty slot) and 16
//! eight-byte slots (144 bytes a group). The function at `+0x50eb750`, which
//! the view finish job (`+0x31890`, at `+0x3195d`) calls for each object of a
//! view's list, probes group after group for the object's key: at its loop
//! head (`+0x50eb80f`) it masks the group index (`eax`), compares the
//! group's tags (`[rdx + rbx]`, `rbx = eax * 144`) with the key's, and when
//! none is the key it steps on (`+0x50eb9d1`: `inc eax ; jmp +0x50eb80f`)
//! without ever stopping at a group with an empty slot. The map's other
//! lookups do stop there: its find (`+0x56c6340`, returning -1) and the
//! lookup at `+0x4f146bd` both test the group with `vpsignb x, x, x ;
//! vpmovmskb` (a bit for each tag that is exactly `0x80`) and give up; the
//! inserter (`+0x554f86e`) puts a key in the first group of its probe that
//! has an empty slot, so a key is never past such a group. An object left in
//! a view's list without being in the map (or after it was taken out) makes
//! this one probe for ever: the view's worker turns, no frame begins again,
//! and the title's watchdog ends the run with a write to 0. Seen as the
//! permanent freeze when the house repairs task completes (larp #553: "no
//! frame begun for 20 s") and the crash right after the binoculars scene of
//! chapter 1's boat mission (larp cf2ef8f, issues #55 and #66: 16 of 610
//! objects of one view not in the map) — the same loop, this call.
//!
//! **The fix.** The step jumps to 39 bytes of the int3 padding at
//! `+0x55e824d` (between a function's last call, to a function that does
//! not return, and the next function at `+0x55e8280`), which load the
//! group's 16 tags, test them for an empty slot as the map's own find does,
//! and, if there is one, return through the function's own epilogue
//! (`+0x50eb910`, `add rsp, 28h ; pop` x8 `; ret`, which its other early
//! exit at `+0x50eb889` takes too: nothing is returned in `rax`); else do the
//! original `inc eax ; jmp +0x50eb80f`. The object is then not drawn in that
//! view that frame, as with larp cf2ef8f's filter. Lookups of keys the map
//! holds are unchanged: the key's group is reached before any group with an
//! empty slot (the inserter's rule), so the test only ever ends a probe
//! that would not have ended.
//!
//! **Why it is exact.** The cave writes `r11`, `xmm1` and the flags only:
//! at the step (both ways to it: no match in the group, or every candidate
//! of it failed) `eax` is the group index and `rdx` the groups' address
//! (neither written in the loop but by the loop head's `and`), and the loop
//! head writes `xmm1`, `r11d` and the flags before it reads them; at the
//! epilogue all three are volatile in the Windows x64 convention. The group
//! is the one the loop has just read (no new fault). The cave neither pushes
//! nor calls (the padding has no unwind data of its own).
//!
//! Default on: a correctness fix, exact as above, and only where the bytes
//! are those of 1.0.2.1 (blake3 hashes of the whole function to its step and
//! of the padding; offsets only kept here, as in [`crate::title_quiet`]);
//! another build, or a place one of our other patches changed first, is left
//! alone and said in the log. `VICTORY_TINT_LOOP_FIX=0` leaves it alone.
//!
//! From ReTerryDavis/ReVIctory 40a5111 (SovietBearz0r, `VICTORY_TINT_LOOP_FIX`),
//! ported from gamingwithhomie/larp #553 (PR head 0966353d); the call site and
//! the boat-mission case from gamingwithhomie/larp cf2ef8f (Molier). Changed
//! from there: hash-checked windows instead of the bytes themselves; the cave
//! tests for exactly `0x80` with `vpsignb` as the map's own find does (theirs
//! takes any tag with bit 7 set, which is the same while no other such tag is
//! ever stored: the inserter stores `hash & 0x7f`, the clears `0x80`), so it
//! is 39 bytes instead of 34.

use crate::title_quiet::{Patched, Window};

/// Where the places are (image offsets) and the hashes of the bytes relied on.
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    /// The lookup, from its first byte through its step (`inc eax ; jmp`).
    pub lookup: Window,
    /// From the lookup's start: the step, the loop head, the epilogue.
    pub step_at: usize,
    pub loop_at: usize,
    pub exit_at: usize,
    /// The int3 padding the check goes in.
    pub cave: Window,
}

/// game_scarlett_master.exe 1.0.2.1 (no relocation in either window).
pub const TITLE: Layout = Layout {
    lookup: Window {
        at: 0x50e_b750,
        len: 0x288,
        hash: "51a303ba9471fc39f97f378f328339399d90309706331a8cc7d44f904cefb360",
    },
    step_at: 0x281,
    loop_at: 0xbf,
    exit_at: 0x1c0,
    cave: Window {
        at: 0x55e_824d,
        len: 0x33,
        hash: "d114169301aee890f596644d8bf81c2ca8334355697d15fff5f2ab5118f86d0f",
    },
};

/// The check's length.
const CAVE_LEN: usize = 39;

/// A rel32 from the end of an instruction at `end` to `to`.
fn rel(end: usize, to: usize) -> Option<[u8; 4]> {
    i32::try_from(to as i64 - end as i64).ok().map(i32::to_le_bytes)
}

/// The 7 bytes put at the step (at `step`): `jmp cave ; nop ; nop`.
fn step_code(step: usize, cave: usize) -> Option<[u8; 7]> {
    let r = rel(step + 5, cave)?;
    Some([0xe9, r[0], r[1], r[2], r[3], 0x90, 0x90])
}

/// The check put at `cave`: return at `exit` if the group of index `eax` at
/// `rdx` has an empty slot, else step on to `head`.
fn cave_code(cave: usize, exit: usize, head: usize) -> Option<[u8; CAVE_LEN]> {
    let mut c = Vec::with_capacity(CAVE_LEN);
    // lea r11, [rax + rax*8] ; shl r11, 4: the group's place (144 bytes each).
    c.extend([0x4c, 0x8d, 0x1c, 0xc0, 0x49, 0xc1, 0xe3, 0x04]);
    // vmovdqu xmm1, [rdx + r11]: its 16 tags.
    c.extend([0xc4, 0xa1, 0x7a, 0x6f, 0x0c, 0x1a]);
    // vpsignb xmm1, xmm1, xmm1 ; vpmovmskb r11d, xmm1: a bit for each tag
    // that is exactly 0x80 (the map's own find, +0x56c63e1).
    c.extend([0xc4, 0xe2, 0x71, 0x08, 0xc9, 0xc5, 0x79, 0xd7, 0xd9]);
    // test r11d, r11d ; jne exit: an empty slot, the key is not in the map.
    c.extend([0x45, 0x85, 0xdb, 0x0f, 0x85]);
    c.extend(rel(cave + c.len() + 4, exit)?);
    // inc eax ; jmp head: the original step.
    c.extend([0xff, 0xc0, 0xe9]);
    c.extend(rel(cave + c.len() + 4, head)?);
    c.try_into().ok()
}

/// The step's original bytes, `inc eax ; jmp head`, at `step`.
fn is_step(bytes: &[u8], step: usize, head: usize) -> bool {
    bytes.len() == 7 && bytes[..3] == [0xff, 0xc0, 0xe9] && rel(step + 7, head).is_some_and(|r| bytes[3..] == r)
}

/// Whether `VICTORY_TINT_LOOP_FIX` (its value) asks for the fix: unless `0`.
pub fn asked_of(value: Option<&str>) -> bool {
    value.map(str::trim) != Some("0")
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

/// Applies the fix to the image of `size` bytes at `base`.
///
/// # Safety
/// The image stays mapped and no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn apply(base: usize, size: usize, layout: &Layout) -> Patched {
    let bytes = |w: &Window| {
        w.at.checked_add(w.len)
            .is_some_and(|end| end <= size)
            // SAFETY: inside the mapped image (checked just above).
            .then(|| unsafe { std::slice::from_raw_parts((base + w.at) as *const u8, w.len) })
    };
    let matches = |w: &Window| bytes(w).is_some_and(|b| blake3::hash(b).to_hex().as_str() == w.hash);
    if !(matches(&layout.lookup) && matches(&layout.cave)) {
        return Patched::Differs;
    }
    let lookup = base + layout.lookup.at;
    let (step, head, exit, cave) =
        (lookup + layout.step_at, lookup + layout.loop_at, lookup + layout.exit_at, base + layout.cave.at);
    // (Unwrapped: matched just above.)
    let b = bytes(&layout.lookup).unwrap_or_default();
    if layout.step_at + 7 > b.len() || !is_step(&b[layout.step_at..layout.step_at + 7], step, head) {
        return Patched::Failed("the layout does not name the step");
    }
    if CAVE_LEN > layout.cave.len {
        return Patched::Failed("the padding is too short");
    }
    let (Some(check), Some(jump)) = (cave_code(cave, exit, head), step_code(step, cave)) else {
        return Patched::Failed("out of reach");
    };
    // The check first: until the step jumps to it, it is padding nothing runs.
    // SAFETY: both inside the hashed windows, which nothing runs yet.
    unsafe {
        if write(cave, &check) && write(step, &jump) {
            Patched::Done(1)
        } else {
            Patched::Failed("Windows would not make it writable")
        }
    }
}

/// [`apply`] with `VICTORY_TINT_LOOP_FIX`, said once in the log.
///
/// # Safety
/// As [`apply`].
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize) -> Patched {
    let asked = asked_of(std::env::var("VICTORY_TINT_LOOP_FIX").ok().as_deref());
    let report = if asked {
        // SAFETY: by the caller.
        unsafe { apply(base, size, &TITLE) }
    } else {
        Patched::Off
    };
    let said = match report {
        Patched::Off => "off".to_string(),
        Patched::Done(_) => "patched".to_string(),
        Patched::Differs => "not the bytes expected (another build, or a patch of ours there first): left alone".to_string(),
        Patched::Failed(why) => format!("not patched: {why}"),
    };
    let line = format!(
        "the title's instance lookup at +{:#x} gives up on a key its map does not hold (the house-repairs freeze, the \
         boat-mission crash), once at load (VICTORY_TINT_LOOP_FIX=0 leaves it alone): {said}; from ReTerryDavis/ReVIctory \
         40a5111 after gamingwithhomie/larp #553 and cf2ef8f",
        TITLE.lookup.at,
    );
    if matches!(report, Patched::Differs | Patched::Failed(_)) {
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
        assert!(asked_of(None));
        assert!(asked_of(Some("1")));
        assert!(asked_of(Some("")));
        assert!(!asked_of(Some(" 0")));
    }

    #[test]
    fn the_layout_is_consistent() {
        let (l, c) = (TITLE.lookup, TITLE.cave);
        assert_eq!(l.hash.len(), 64);
        assert_eq!(c.hash.len(), 64);
        assert!(l.at + l.len <= c.at || c.at + c.len <= l.at);
        assert_eq!(TITLE.step_at + 7, l.len, "the window ends with the step");
        assert!(TITLE.loop_at < TITLE.step_at && TITLE.exit_at < TITLE.step_at);
        assert!(CAVE_LEN <= c.len);
        // The step's original bytes, as the image holds them (+0x50eb9d1).
        let (step, head) = (l.at + TITLE.step_at, l.at + TITLE.loop_at);
        assert!(is_step(&[0xff, 0xc0, 0xe9, 0x37, 0xfe, 0xff, 0xff], step, head));
        assert!(!is_step(&[0xff, 0xc0, 0xe9, 0x38, 0xfe, 0xff, 0xff], step, head));
    }

    /// Ours and the other patches of the title (each module's own windows):
    /// no byte in common.
    #[test]
    fn no_overlap_with_the_other_patches() {
        let ours = [TITLE.lookup, TITLE.cave];
        let ra = crate::range_allocator::TITLE;
        let others = [ra.slot_fn, ra.take_site, ra.leave_site, ra.is_free_node, ra.heads_set];
        for a in ours {
            for b in others {
                assert!(a.at + a.len <= b.at || b.at + b.len <= a.at, "{a:?} and {b:?} overlap");
            }
        }
    }

    #[test]
    fn the_code_reaches_its_places() {
        let (cave, exit, head, step) = (0x55e_824d, 0x50e_b910, 0x50e_b80f, 0x50e_b9d1);
        let j = step_code(step, cave).unwrap();
        assert_eq!(j[0], 0xe9);
        assert_eq!(step as i64 + 5 + i64::from(i32::from_le_bytes(j[1..5].try_into().unwrap())), cave as i64);
        let c = cave_code(cave, exit, head).unwrap();
        assert_eq!(&c[14..23], &[0xc4, 0xe2, 0x71, 0x08, 0xc9, 0xc5, 0x79, 0xd7, 0xd9]);
        assert_eq!(&c[23..28], &[0x45, 0x85, 0xdb, 0x0f, 0x85]);
        assert_eq!(cave as i64 + 32 + i64::from(i32::from_le_bytes(c[28..32].try_into().unwrap())), exit as i64);
        assert_eq!(&c[32..35], &[0xff, 0xc0, 0xe9]);
        assert_eq!(cave as i64 + 39 + i64::from(i32::from_le_bytes(c[35..39].try_into().unwrap())), head as i64);
    }

    /// With `VICTORY_TITLE_EXE` naming the 1.0.2.1 executable: the hashes of
    /// its windows (as mapped: the file's sections at their addresses) are
    /// the ones kept, and the places are as described.
    #[test]
    fn the_title_image_has_the_windows() {
        let Some(path) = std::env::var_os("VICTORY_TITLE_EXE") else {
            return;
        };
        let file = std::fs::read(path).expect("reading VICTORY_TITLE_EXE");
        let u32_at = |o: usize| u32::from_le_bytes(file[o..o + 4].try_into().unwrap()) as usize;
        let u16_at = |o: usize| u16::from_le_bytes(file[o..o + 2].try_into().unwrap()) as usize;
        let pe = u32_at(0x3c);
        let (sections, optional) = (u16_at(pe + 6), u16_at(pe + 20));
        let mapped = |rva: usize, len: usize| -> &[u8] {
            (0..sections)
                .map(|i| pe + 24 + optional + 40 * i)
                .find_map(|s| {
                    let (va, raw_len, raw) = (u32_at(s + 12), u32_at(s + 16), u32_at(s + 20));
                    (va <= rva && rva + len <= va + raw_len).then(|| &file[raw + rva - va..raw + rva - va + len])
                })
                .expect("inside a section")
        };
        for w in [TITLE.lookup, TITLE.cave] {
            let got = blake3::hash(mapped(w.at, w.len)).to_hex().to_string();
            println!("{:#x} {:#x} {got}", w.at, w.len);
            assert_eq!(got, w.hash, "the window at {:#x}", w.at);
        }
        assert!(mapped(TITLE.cave.at, TITLE.cave.len).iter().all(|&b| b == 0xcc));
        let l = mapped(TITLE.lookup.at, TITLE.lookup.len);
        assert!(is_step(&l[TITLE.step_at..], TITLE.lookup.at + TITLE.step_at, TITLE.lookup.at + TITLE.loop_at));
        // The loop head: `and eax, r10d ; lea rbx, [rax+rax*8] ; shl rbx, 4 ; vpcmpeqb xmm1, xmm0, [rdx+rbx]`.
        assert_eq!(
            &l[TITLE.loop_at..TITLE.loop_at + 16],
            &[0x44, 0x21, 0xd0, 0x48, 0x8d, 0x1c, 0xc0, 0x48, 0xc1, 0xe3, 0x04, 0xc5, 0xf9, 0x74, 0x0c, 0x1a]
        );
        // The epilogue: `add rsp, 28h`, eight pops, `ret`.
        assert_eq!(&l[TITLE.exit_at..TITLE.exit_at + 4], &[0x48, 0x83, 0xc4, 0x28]);
        assert_eq!(l[TITLE.exit_at + 16], 0xc3);
        // The padding's start follows a call (to a function that does not return) and its int3.
        assert_eq!(mapped(TITLE.cave.at - 6, 1)[0], 0xe8);
        assert_eq!(mapped(TITLE.cave.at + TITLE.cave.len, 1)[0], 0x48, "the next function");
    }

    /// The check run on the CPU, in a fake lookup shaped like the title's
    /// loop near this test's code: a key the map holds is found past groups
    /// that are full or hold other high-bit tags; a key it does not hold
    /// returns at the first group with an empty slot instead of turning for
    /// ever; other bytes are left alone.
    #[cfg(windows)]
    #[test]
    fn apply_patches_a_fake_lookup() {
        // fn(tag: ecx, groups: rdx, first group: r8d, mask: r9d) -> 1 found, 2 gave up.
        let image = crate::console_insn::near(the_switch_is_on_unless_zero as *const () as usize).expect("room");
        let size = crate::console_insn::STUBS_LEN;
        let mut f = vec![
            0x53, // push rbx
            0xc5, 0xf9, 0x6e, 0xc1, // vmovd xmm0, ecx
            0xc4, 0xe2, 0x79, 0x78, 0xc0, // vpbroadcastb xmm0, xmm0
            0x44, 0x89, 0xc0, // mov eax, r8d
            0x45, 0x89, 0xca, // mov r10d, r9d
        ];
        let head = f.len();
        // and eax, r10d ; lea rbx, [rax+rax*8] ; shl rbx, 4 ; vpcmpeqb xmm1, xmm0, [rdx+rbx] ;
        // vpmovmskb r11d, xmm1 ; test r11d, r11d ; je step
        f.extend([0x44, 0x21, 0xd0, 0x48, 0x8d, 0x1c, 0xc0, 0x48, 0xc1, 0xe3, 0x04, 0xc5, 0xf9, 0x74, 0x0c, 0x1a]);
        f.extend([0xc5, 0x79, 0xd7, 0xd9, 0x45, 0x85, 0xdb, 0x0f, 0x84, 0, 0, 0, 0]);
        let je = f.len();
        f.extend([0xb8, 1, 0, 0, 0, 0x5b, 0xc3]); // mov eax, 1 ; pop rbx ; ret
        let exit = f.len();
        f.extend([0xb8, 2, 0, 0, 0, 0x5b, 0xc3]); // mov eax, 2 ; pop rbx ; ret
        let step = f.len();
        f.extend([0xff, 0xc0, 0xe9]);
        f.extend(((head as i32) - (step as i32 + 7)).to_le_bytes());
        f[je - 4..je].copy_from_slice(&((step - je) as i32).to_le_bytes());
        let fn_at = 0x100;
        let cave_at = 0x800;
        // SAFETY: our room, nothing runs it yet.
        unsafe {
            std::ptr::copy_nonoverlapping(f.as_ptr(), (image + fn_at) as *mut u8, f.len());
            std::ptr::write_bytes((image + cave_at) as *mut u8, 0xcc, 0x33);
        }
        let hash = |at: usize, len: usize| -> &'static str {
            // SAFETY: inside the fake image.
            let b = unsafe { std::slice::from_raw_parts((image + at) as *const u8, len) };
            Box::leak(blake3::hash(b).to_hex().to_string().into_boxed_str())
        };
        let layout = Layout {
            lookup: Window { at: fn_at, len: step + 7, hash: hash(fn_at, step + 7) },
            step_at: step,
            loop_at: head,
            exit_at: exit,
            cave: Window { at: cave_at, len: 0x33, hash: hash(cave_at, 0x33) },
        };

        // Four groups of 16 tags and 16 slots.
        #[repr(C, align(16))]
        struct Groups([[u8; 144]; 4]);
        let mut g = Box::new(Groups([[0x05; 144]; 4]));
        type Lookup = unsafe extern "system" fn(u32, *const Groups, u32, u32) -> u32;
        // SAFETY: the fake function as laid out.
        let lookup: Lookup = unsafe { std::mem::transmute(image + fn_at) };
        g.0[2][7] = 0x33; // the key's tag in group 2
        // SAFETY: the fake function and our groups.
        assert_eq!(unsafe { lookup(0x33, &*g, 0, 3) }, 1, "found before the patch");

        let mut other = layout;
        other.cave.hash = "0000000000000000000000000000000000000000000000000000000000000000";
        // SAFETY: the fake image, which nothing else runs.
        assert_eq!(unsafe { apply(image, size, &other) }, Patched::Differs);
        // SAFETY: as above.
        assert_eq!(unsafe { apply(image, size, &layout) }, Patched::Done(1));
        // SAFETY: as above.
        assert_eq!(unsafe { apply(image, size, &layout) }, Patched::Differs, "ours now: left alone");

        // Groups 0 and 1 full, with tags that have bit 7 set but are not empty: probed past.
        g.0[0][3] = 0xfe;
        g.0[1][9] = 0x81;
        // SAFETY: the patched fake function and our groups.
        unsafe {
            assert_eq!(lookup(0x33, &*g, 0, 3), 1, "found past full groups");
            assert_eq!(lookup(0x33, &*g, 3, 3), 1, "found after the wrap");
        }
        // An empty slot in group 1: a key not held gives up there.
        g.0[1][15] = 0x80;
        // SAFETY: as above.
        unsafe {
            assert_eq!(lookup(0x44, &*g, 0, 3), 2, "gave up at the empty slot");
            assert_eq!(lookup(0x33, &*g, 2, 3), 1, "a key in the first group probed");
        }
    }
}
