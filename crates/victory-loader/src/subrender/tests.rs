use super::layout::{By, Fill, SUBRENDER, Table};
use super::*;

#[test]
fn the_switch_asks_six_to_eight_only() {
    assert_eq!(asked_of(None), Ok(None));
    assert_eq!(asked_of(Some("")), Ok(None));
    assert_eq!(asked_of(Some(" 5 ")), Ok(None));
    assert_eq!(asked_of(Some("6")), Ok(Some(6)));
    assert_eq!(asked_of(Some("8")), Ok(Some(8)));
    assert!(asked_of(Some("9")).is_err());
    assert!(asked_of(Some("4")).is_err());
    assert!(asked_of(Some("eight")).is_err());
}

#[test]
fn added_elements_lie_behind_the_builds() {
    let s = &SUBRENDER;
    let highest = *s.added.iter().max().unwrap();
    for t in s.tables {
        let (built, all) = elements(t.by, highest);
        assert!(all > built, "{t:?}");
        // Every row's elements lie inside the room; the rows behind the first
        // keep their places (their offsets inside the build's length).
        let room = room(t, highest);
        assert!(room >= t.len);
        for (k, &index) in s.added.iter().enumerate() {
            let e = element(t.by, k, index);
            assert!(e >= built, "{t:?}");
            let last_row = *t.rows.last().unwrap();
            assert!(last_row + (e + 1) * t.stride <= room, "{t:?} element {e}");
            // An added element of a row other than the last lies past the
            // build's whole array (rows back to back): never on a build's.
            for &row in t.rows {
                let at = row + e * t.stride;
                for &other in t.rows {
                    let first = other;
                    let end = other + built * t.stride;
                    assert!(at + t.stride <= first || at >= end, "{t:?}: added element {e} of row {row:#x} on the build's row {other:#x}");
                }
            }
        }
    }
}

#[test]
fn added_elements_of_all_rows_are_apart() {
    let s = &SUBRENDER;
    let highest = *s.added.iter().max().unwrap();
    for t in s.tables {
        let mut spans: Vec<(usize, usize)> = Vec::new();
        for &row in t.rows {
            for (k, &index) in s.added.iter().enumerate() {
                let at = row + element(t.by, k, index) * t.stride;
                spans.push((at, at + t.stride));
            }
        }
        spans.sort_unstable();
        for w in spans.windows(2) {
            assert!(w[0].1 <= w[1].0, "{t:?}: two added elements share bytes");
        }
        assert!(spans.last().unwrap().1 <= room(t, highest));
    }
}

#[test]
fn the_layout_is_consistent() {
    let s = &SUBRENDER;
    for i in [s.wait_semaphores, s.dirty_words, s.reset.1, s.slot_viewports.table] {
        assert!(i < s.tables.len());
    }
    assert_eq!(s.tables[s.dirty_words].rows.len(), 3);
    assert_eq!(s.tables[s.wait_semaphores].by, By::Thread);
    assert!(s.added.windows(2).all(|w| w[1] == w[0] + 1));
    assert!(s.added[0] > BUILT as u8);
    assert!(s.added.len() >= MOST - BUILT);
    // Every place is whole, hashed, and apart from every other.
    let mut places: Vec<(usize, usize)> = Vec::new();
    let mut add = |at: usize, len: usize, hash: &str| {
        assert_eq!(hash.len(), 64, "title+{at:#x} has no hash");
        places.push((at, len));
    };
    for site in [s.count, s.index_store, s.tag_index, s.async_compute, s.context_slots] {
        assert!(site.len >= 5);
        add(site.at, site.len, site.hash);
    }
    for site in s.rank_bounds.iter().chain(&s.track_slots).chain(&s.shadow_views) {
        add(site.at, site.len, site.hash);
    }
    for site in [s.async_queue.alloc, s.async_queue.free, s.particles.alloc, s.particles.free] {
        assert_eq!(site.len, 5);
        add(site.at, site.len, site.hash);
    }
    for (site, size) in s.grown {
        assert_eq!(site.len, 5);
        assert!(*size as usize > 0x2b90);
        add(site.at, site.len, site.hash);
    }
    for c in [s.track_made, s.async_queue.construct].iter().chain(s.built.iter().map(|b| &b.call)) {
        add(c.at, 5, c.hash);
    }
    for &(at, _) in s.particles.uses {
        places.push((at, 4));
    }
    places.sort_unstable();
    for w in places.windows(2) {
        assert!(w[0].0 + w[0].1 <= w[1].0, "{:#x?} and {:#x?} overlap", w[0], w[1]);
    }
    // No place of ours patched by another module first or after.
    let mut others: Vec<(usize, usize)> = Vec::new();
    let q = crate::title_quiet::TITLE;
    others.extend([q.flags_fn, q.flags_site_window, q.stores_a, q.stores_a_exit, q.stores_b].iter().map(|w| (w.at, w.len)));
    others.extend(q.insertq.iter().map(|i| (i.window.at, i.window.len)));
    #[cfg(windows)]
    {
        let r = crate::range_allocator::TITLE;
        others.extend([r.slot_fn, r.take_site, r.leave_site, r.is_free_node, r.heads_set].iter().map(|w| (w.at, w.len)));
    }
    others.extend(crate::watchdog::SITES.iter().map(|(site, _)| (site.at, site.bytes.len())));
    for &(a, alen) in &places {
        for &(b, blen) in &others {
            assert!(a + alen <= b || b + blen <= a, "title+{a:#x} is also patched by another module (title+{b:#x})");
        }
    }
    // The detoured functions apart from those places.
    let starts: Vec<usize> = s
        .replay
        .iter()
        .map(|r| r.0)
        .chain([s.particles.constructor, s.slot_viewports.create, s.slot_viewports.refresh, s.reset.0, s.run_phases])
        .collect();
    for &f in &starts {
        for &(b, blen) in places.iter().chain(&others) {
            assert!(f + 19 <= b || b + blen <= f, "the detour at title+{f:#x} meets title+{b:#x}");
        }
    }
}

#[test]
fn the_table_is_for_the_known_build_only() {
    assert!(layout::for_build("B99F876B74D4A77F03AF5F878223B27BD647B5C35A79D5DECD9F716504239E93").is_some());
    assert!(layout::for_build("b99f876b74d4a77f").is_none());
    assert!(layout::for_build("00").is_none());
}

#[test]
fn objects_grow_by_the_added_elements() {
    let s = &SUBRENDER;
    let (arrays, size) = particle_arrays(s);
    let all = *s.added.iter().max().unwrap() as usize + 1;
    assert!(size > s.particles.size);
    assert_eq!(size % 16, 0);
    // The three arrays one after the other behind the object's end, each as
    // long as the highest index byte needs.
    assert_eq!(arrays[0].0, s.particles.size);
    for (i, a) in arrays.iter().enumerate() {
        assert_eq!(a.1, all * s.particles.arrays[i].1);
        assert_eq!(a.2, s.particles.arrays[i].2);
        assert!(a.0 + a.1 <= size);
    }
    let q = async_queue_size(s);
    assert!(q > s.async_queue.size);
    assert!(q >= s.async_queue.events_at + (*s.added.iter().max().unwrap() as usize + 2) * 8);
}

#[test]
fn stubs_do_what_the_title_did_then_the_index() {
    use iced_x86::{Decoder, DecoderOptions, Mnemonic};
    let decode = |code: &[u8]| -> Vec<Mnemonic> {
        let mut d = Decoder::with_ip(64, code, 0, DecoderOptions::NONE);
        let mut out = Vec::new();
        while d.can_decode() {
            let ins = d.decode();
            assert!(!ins.is_invalid());
            out.push(ins.mnemonic());
        }
        out
    };
    // `mov byte [rax + 0x1110], 1`, as an index store's old bytes look.
    let old = [0xC6, 0x80, 0x10, 0x11, 0x00, 0x00, 0x01];
    let stub = index_store_stub(&old, 21, 0x1294);
    assert_eq!(&stub[..7], &old);
    assert_eq!(decode(&stub), [Mnemonic::Mov, Mnemonic::Cmp, Mnemonic::Jb, Mnemonic::Add, Mnemonic::Mov, Mnemonic::Ret]);
    // The jb skips the add: 4 bytes.
    assert_eq!(stub[12], 0x04);
    assert_eq!(&stub[stub.len() - 5..stub.len() - 1], &0x1294u32.to_le_bytes());
    // `movzx r10d, byte [rax + 0x1294]`.
    let old = [0x44, 0x0F, 0xB6, 0x90, 0x94, 0x12, 0x00, 0x00];
    let stub = tag_stub(&old, 21);
    assert_eq!(&stub[..8], &old);
    assert_eq!(decode(&stub), [Mnemonic::Movzx, Mnemonic::Cmp, Mnemonic::Jb, Mnemonic::Sub, Mnemonic::Ret]);
    assert_eq!(stub[11], 21);
    assert_eq!(stub[stub.len() - 2], 21 - BUILT as u8);
}

#[test]
fn with_last_keeps_the_opcode() {
    assert_eq!(with_last(&[0xC7, 0x05, 1, 2, 3, 4, 5, 0, 0, 0], &8u32.to_le_bytes()), [0xC7, 0x05, 1, 2, 3, 4, 8, 0, 0, 0]);
    assert_eq!(with_last(&[0x41, 0x83, 0xF9, 0x04], &[7]), [0x41, 0x83, 0xF9, 0x07]);
}

/// A PE32+ image laid out as mapped, made here: headers, one code section
/// (`.text` at 0x1000), one data section (`.data` at 0x3000), a function
/// table and base relocations.
#[cfg(windows)]
struct Fake {
    base: usize,
    size: usize,
}

#[cfg(windows)]
impl Fake {
    const TEXT: usize = 0x1000;
    const DATA: usize = 0x3000;
    const PDATA: usize = 0x5000;
    const RELOC: usize = 0x6000;

    /// `code` at `.text`, functions `(begin, end)` (offsets in `.text`), and
    /// 64-bit absolute pointers at these offsets in `.data` to the image's
    /// `targets`.
    fn new(code: &[u8], functions: &[(u32, u32)], pointers: &[(usize, usize)]) -> Self {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc};
        let size = 0x8000;
        // SAFETY: a fresh allocation.
        let base = unsafe { VirtualAlloc(std::ptr::null(), size, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) } as usize;
        assert_ne!(base, 0);
        let put16 = |at: usize, v: u16| unsafe { ((base + at) as *mut u16).write_unaligned(v) };
        let put32 = |at: usize, v: u32| unsafe { ((base + at) as *mut u32).write_unaligned(v) };
        put16(0, 0x5A4D);
        let pe = 0x80;
        put32(0x3C, pe as u32);
        put32(pe, 0x4550);
        put16(pe + 4, 0x8664);
        put16(pe + 6, 2); // sections
        put16(pe + 20, 240); // optional header size
        let opt = pe + 24;
        put16(opt, 0x20B);
        put32(opt + 108, 16); // directories
        put32(opt + 112 + 8 * 3, Self::PDATA as u32);
        put32(opt + 112 + 8 * 3 + 4, (functions.len() * 12) as u32);
        let first = opt + 240;
        let section = |i: usize, rva: usize, len: usize, flags: u32| {
            let at = first + 40 * i;
            put32(at + 8, len as u32);
            put32(at + 12, rva as u32);
            put32(at + 36, flags);
        };
        section(0, Self::TEXT, 0x2000, 0x6000_0020);
        section(1, Self::DATA, 0x2000, 0xC000_0040);
        // SAFETY: inside the allocation.
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), (base + Self::TEXT) as *mut u8, code.len()) };
        for (i, &(b, e)) in functions.iter().enumerate() {
            put32(Self::PDATA + 12 * i, Self::TEXT as u32 + b);
            put32(Self::PDATA + 12 * i + 4, Self::TEXT as u32 + e);
        }
        // One block of relocations for `.data`'s page.
        let mut entries: Vec<u16> = pointers.iter().map(|&(at, _)| (10 << 12) | (at as u16 & 0xFFF)).collect();
        if entries.len() % 2 == 1 {
            entries.push(0);
        }
        put32(Self::RELOC, Self::DATA as u32);
        put32(Self::RELOC + 4, 8 + 2 * entries.len() as u32);
        for (i, e) in entries.iter().enumerate() {
            put16(Self::RELOC + 8 + 2 * i, *e);
        }
        if !pointers.is_empty() {
            put32(opt + 112 + 8 * 5, Self::RELOC as u32);
            put32(opt + 112 + 8 * 5 + 4, 8 + 2 * entries.len() as u32);
        }
        for &(at, target) in pointers {
            // SAFETY: inside the allocation.
            unsafe { ((base + Self::DATA + at) as *mut u64).write_unaligned((base + target) as u64) };
        }
        Fake { base, size }
    }

    fn i32_at(&self, at: usize) -> i32 {
        // SAFETY: inside the image.
        unsafe { ((self.base + at) as *const i32).read_unaligned() }
    }
}

#[cfg(windows)]
impl Drop for Fake {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        let _ = self.size;
        // SAFETY: our allocation.
        unsafe { VirtualFree(self.base as *mut _, 0, MEM_RELEASE) };
    }
}

/// Code of three references to a table at `.data + 0x100` (16 bytes), and
/// one to `.data + 0x200` (not moved): `mov eax, [rip+d]`, `lea rcx,
/// [rip+d]`, `mov dword [rip+d], imm32` (an immediate behind the field),
/// `mov eax, [rip+d]` elsewhere; then `ret`.
#[cfg(windows)]
fn table_code() -> (Vec<u8>, Vec<usize>) {
    let mut code = Vec::new();
    let mut fields = Vec::new();
    let rip_rel = |code: &mut Vec<u8>, op: &[u8], target: usize, tail: &[u8]| {
        code.extend_from_slice(op);
        let field = code.len();
        let end = Fake::TEXT + code.len() + 4 + tail.len();
        code.extend_from_slice(&((target as i64 - end as i64) as i32).to_le_bytes());
        code.extend_from_slice(tail);
        Fake::TEXT + field
    };
    fields.push(rip_rel(&mut code, &[0x8B, 0x05], Fake::DATA + 0x100, &[]));
    fields.push(rip_rel(&mut code, &[0x48, 0x8D, 0x0D], Fake::DATA + 0x108, &[]));
    fields.push(rip_rel(&mut code, &[0xC7, 0x05], Fake::DATA + 0x10C, &7u32.to_le_bytes()));
    rip_rel(&mut code, &[0x8B, 0x05], Fake::DATA + 0x200, &[]);
    code.push(0xC3);
    (code, fields)
}

#[cfg(windows)]
#[test]
fn the_references_are_found_and_counted() {
    let (code, _) = table_code();
    let fake = Fake::new(&code, &[(0, code.len() as u32)], &[]);
    let moved = |sites| relocate::Moved { rva: (Fake::DATA + 0x100) as u32, len: 16, room: 64, sites, extra: &[], fields: &[] };
    // SAFETY: the fake image.
    let (found, ..) = unsafe { relocate::search(fake.base, &[moved(3)]) }.expect("three references");
    assert_eq!(found.len(), 3);
    // Another count: refused.
    // SAFETY: as above.
    assert!(matches!(unsafe { relocate::search(fake.base, &[moved(4)]) }, Err(relocate::MoveError::Sites(0, _, 3, 4))));
}

#[cfg(windows)]
#[test]
fn an_absolute_pointer_into_a_table_refuses_the_move() {
    let (code, _) = table_code();
    let fake = Fake::new(&code, &[(0, code.len() as u32)], &[(0x800, Fake::DATA + 0x104)]);
    let moved = relocate::Moved { rva: (Fake::DATA + 0x100) as u32, len: 16, room: 64, sites: 3, extra: &[], fields: &[] };
    // SAFETY: the fake image.
    assert!(matches!(unsafe { relocate::search(fake.base, &[moved]) }, Err(relocate::MoveError::Pointer(..))));
}

#[cfg(windows)]
#[test]
fn a_moved_table_is_copied_and_its_references_aimed_there() {
    let (code, fields) = table_code();
    let fake = Fake::new(&code, &[(0, code.len() as u32)], &[]);
    // SAFETY: inside the fake image.
    unsafe { ((fake.base + Fake::DATA + 0x100) as *mut [u32; 4]).write([1, 2, 3, 4]) };
    let untouched = fake.i32_at(Fake::TEXT + code.len() - 5);
    let moved = relocate::Moved { rva: (Fake::DATA + 0x100) as u32, len: 16, room: 64, sites: 3, extra: &[], fields: &[] };
    // SAFETY: the fake image; nothing runs it.
    let homes = unsafe { relocate::move_data(fake.base, &[moved]) }.expect("moved");
    let home = homes[0];
    assert_eq!(home % 64, (Fake::DATA + 0x100) % 64, "the address modulo 64 kept");
    // SAFETY: our block, 64 bytes.
    let bytes = unsafe { std::slice::from_raw_parts(home as *const u32, 16) };
    assert_eq!(&bytes[..4], &[1, 2, 3, 4]);
    assert!(bytes[4..].iter().all(|&b| b == 0));
    let tails = [0usize, 0, 4];
    let offsets = [0usize, 8, 12];
    for ((&field, tail), off) in fields.iter().zip(tails).zip(offsets) {
        let end = fake.base + field + 4 + tail;
        let aimed = end.wrapping_add_signed(fake.i32_at(field) as isize);
        assert_eq!(aimed, home + off, "the field at {field:#x}");
    }
    assert_eq!(fake.i32_at(Fake::TEXT + code.len() - 5), untouched, "a reference elsewhere kept");
}

#[cfg(windows)]
#[test]
fn function_ends_from_the_table_or_the_first_ret() {
    // A table function, then a leaf after it: `mov eax, 1; ret`.
    let (mut code, _) = table_code();
    let table_end = code.len() as u32;
    code.extend([0xCC; 3]);
    let leaf = code.len() as u32;
    code.extend([0xB8, 1, 0, 0, 0, 0xC3]);
    let fake = Fake::new(&code, &[(0, table_end)], &[]);
    let t = Fake::TEXT as u32;
    // SAFETY: the fake image.
    let ends = unsafe { relocate::function_ends(fake.base, &[t, t + leaf, t + 1]) };
    assert_eq!(ends, [Some(t + table_end), Some(t + leaf + 6), None]);
}

/// Executable memory of ours with `code` at its start.
#[cfg(windows)]
fn executable(code: &[u8]) -> usize {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc};
    // SAFETY: a fresh allocation, then our bytes in it.
    unsafe {
        let p = VirtualAlloc(std::ptr::null(), 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as usize;
        assert_ne!(p, 0);
        std::ptr::copy_nonoverlapping(code.as_ptr(), p as *mut u8, code.len());
        p
    }
}

#[cfg(windows)]
#[test]
fn a_detour_runs_the_hook_and_the_original_stays_callable() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
    extern "system" fn hook(x: usize) -> usize {
        // SAFETY: the address the detour stored.
        let original: extern "system" fn(usize) -> usize = unsafe { std::mem::transmute(ORIGINAL.load(Ordering::Acquire)) };
        original(x) * 10
    }
    // `mov rax, rcx; add rax, 1; ret`: 3 + 4 + 1 bytes.
    let f = executable(&[0x48, 0x89, 0xC8, 0x48, 0x83, 0xC0, 0x01, 0xC3]);
    // SAFETY: a whole function of ours, nothing runs it.
    assert!(unsafe { replay::can_detour(f, f + 8) });
    unsafe { replay::detour_found(f, f + 8, hook as *const () as usize, &ORIGINAL) }.expect("placed");
    // SAFETY: our function, detoured.
    let call: extern "system" fn(usize) -> usize = unsafe { std::mem::transmute(f) };
    assert_eq!(call(4), 50);
}

#[cfg(windows)]
#[test]
fn a_detour_is_refused_over_a_branch_or_a_jump_into_its_bytes() {
    // `jmp +0; ret`: a branch among the displaced bytes.
    let f = executable(&[0xEB, 0x00, 0x90, 0x90, 0x90, 0xC3]);
    // SAFETY: a whole function of ours.
    assert!(!unsafe { replay::can_detour(f, f + 6) });
    // `nop; nop; nop; nop; nop; nop; jmp -5 (to +2); ret`: jumped into.
    let g = executable(&[0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0xEB, 0xFA, 0xC3]);
    // SAFETY: as above.
    assert!(!unsafe { replay::can_detour(g, g + 9) });
}

#[cfg(windows)]
#[test]
fn a_patch_compares_the_bytes_first() {
    let f = executable(&[0xB8, 1, 0, 0, 0, 0xC3]);
    // SAFETY: our code, nothing runs it.
    assert!(unsafe { detour::patch(f, &[0xB8, 2, 0, 0, 0], &[0xB8, 3, 0, 0, 0]) }.is_err());
    unsafe { detour::patch(f, &[0xB8, 1, 0, 0, 0], &[0xB8, 3, 0, 0, 0]) }.expect("patched");
    // SAFETY: our function.
    let call: extern "system" fn() -> u32 = unsafe { std::mem::transmute(f) };
    assert_eq!(call(), 3);
}

#[cfg(windows)]
#[test]
fn a_call_stub_does_the_old_instruction_and_more() {
    // `mov eax, ecx` padded to five bytes (`mov eax, ecx; nop3`), then `ret`;
    // the stub: the same, `add eax, 100`, `ret`.
    let old = [0x89, 0xC8, 0x0F, 0x1F, 0x00];
    let mut code = old.to_vec();
    code.push(0xC3);
    let f = executable(&code);
    let mut stub = old.to_vec();
    stub.extend([0x83, 0xC0, 100, 0xC3]);
    // SAFETY: our code, nothing runs it.
    unsafe { detour::call_stub(f, &old, &stub) }.expect("placed");
    // SAFETY: our function.
    let call: extern "system" fn(u32) -> u32 = unsafe { std::mem::transmute(f) };
    assert_eq!(call(5), 105);
}

#[cfg(windows)]
#[test]
fn call_after_runs_ours_with_the_calls_first_argument() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static SEEN: AtomicUsize = AtomicUsize::new(0);
    fn after_call(first: usize, cookie: usize) {
        SEEN.store(first * 1000 + cookie, Ordering::Relaxed);
    }
    // caller: `sub rsp, 0x28; call callee; add rsp, 0x28; ret`
    // callee (at +0x20): `lea rax, [rcx + 5]; ret`
    let mut code = vec![0x48, 0x83, 0xEC, 0x28, 0xE8];
    let rel = 0x20i32 - 9;
    code.extend(rel.to_le_bytes());
    code.extend([0x48, 0x83, 0xC4, 0x28, 0xC3]);
    code.resize(0x20, 0xCC);
    code.extend([0x48, 0x8D, 0x41, 0x05, 0xC3]);
    let f = executable(&code);
    let old: [u8; 5] = code[4..9].try_into().unwrap();
    // SAFETY: a call of our code to a function that returns, nothing runs it.
    unsafe { after::call_after(f + 4, &old, after_call, 7) }.expect("placed");
    // SAFETY: our function.
    let call: extern "system" fn(usize) -> usize = unsafe { std::mem::transmute(f) };
    assert_eq!(call(3), 8);
    assert_eq!(SEEN.load(Ordering::Relaxed), 3007);
}

#[test]
fn rows_of_the_tables_fit_their_length() {
    for t in SUBRENDER.tables {
        let t: &Table = t;
        let (built, _) = elements(t.by, 0);
        for &row in t.rows {
            assert!(row + built * t.stride <= t.len, "{t:?}");
        }
        if t.fill == Fill::Copy {
            for &at in t.fix {
                assert!(at + 8 <= t.stride);
            }
        }
    }
}

/// On the real executable (`VICTORY_TEST_TITLE_EXE`, read only; skipped
/// when unset): every hash of the table holds, the search finds the counts
/// the table gives, every detour can go in, and the fields moved meet no
/// window of our other patches. `VICTORY_TEST_SUBRENDER_DUMP` names a file
/// the moved fields and places are written to, for a look.
#[cfg(windows)]
#[test]
#[ignore = "needs the title's executable"]
fn on_the_real_executable() {
    let Ok(path) = std::env::var("VICTORY_TEST_TITLE_EXE") else { return };
    let data = std::fs::read(&path).expect("the executable");
    let hash = blake3::hash(&data).to_hex().to_string();
    let s = layout::for_build(&hash).expect("the build the table is for");
    let info = victory_pe::ImageInfo::parse(&data).expect("a PE");
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
    let size = info.size_of_image as usize;
    // SAFETY: a fresh allocation, the image's headers and sections laid out
    // in it as mapped, its relocations applied.
    let base = unsafe { VirtualAlloc(std::ptr::null(), size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) } as usize;
    assert_ne!(base, 0);
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr(), base as *mut u8, 0x1000.min(data.len()));
        for sec in &info.sections {
            let n = (sec.file_size as usize).min(sec.virtual_size as usize).min(data.len() - sec.file_offset as usize);
            std::ptr::copy_nonoverlapping(data.as_ptr().add(sec.file_offset as usize), (base + sec.rva as usize) as *mut u8, n);
        }
        let u32_at = |at: usize| ((base + at) as *const u32).read_unaligned();
        let u16_at = |at: usize| ((base + at) as *const u16).read_unaligned();
        let pe = u32_at(0x3C) as usize;
        let (relocs, rsize) = (u32_at(pe + 24 + 112 + 40) as usize, u32_at(pe + 24 + 112 + 44) as usize);
        let delta = (base as u64).wrapping_sub(info.image_base);
        let mut at = relocs;
        while at + 8 <= relocs + rsize {
            let (page, block) = (u32_at(at) as usize, u32_at(at + 4) as usize);
            if block < 8 {
                break;
            }
            for e in (at + 8..at + block).step_by(2) {
                let entry = u16_at(e);
                if entry >> 12 == 10 {
                    let p = (base + page + (entry & 0xFFF) as usize) as *mut u64;
                    p.write_unaligned(p.read_unaligned().wrapping_add(delta));
                }
            }
            at += block;
        }
    }
    // The TLS-array loads redirected as the loader does before us (an index
    // other than 0; the thunks' address only aims the calls).
    let mut redirected = 0;
    for sec in info.sections.iter().filter(|s| s.characteristics & 0x2000_0000 != 0) {
        let start = base + sec.rva as usize;
        // SAFETY: a section of the mapped copy, ours to write.
        let code = unsafe { std::slice::from_raw_parts_mut(start as *mut u8, sec.virtual_size as usize) };
        redirected += crate::tls::patch(code, start, base + size);
    }
    assert!(redirected > 50_000, "{redirected} TLS-array loads");
    // The hashes, then everything else that is checked before a write.
    let line = |at: usize, len: usize| {
        // SAFETY: inside the mapped copy.
        let b = unsafe { std::slice::from_raw_parts((base + at) as *const u8, len) };
        format!("{at:#x} {len} {}", blake3::hash(b).to_hex())
    };
    let mut report = String::new();
    // SAFETY: the mapped copy.
    let checked = unsafe { imp_check(s, base, size) };
    if let Err(e) = &checked {
        for site in imp_sites(s) {
            report += &format!("site {}\n", line(site.0, site.1));
        }
        std::fs::write(std::env::var("VICTORY_TEST_SUBRENDER_DUMP").unwrap_or("subrender-dump.txt".into()), &report).ok();
        panic!("{e}");
    }
    let highest = *s.added.iter().max().unwrap();
    let moved: Vec<relocate::Moved> = s
        .tables
        .iter()
        .map(|t| relocate::Moved { rva: t.rva as u32, len: t.len as u32, room: room(t, highest) as u32, sites: t.sites, extra: t.extra, fields: t.fields })
        .collect();
    // SAFETY: the mapped copy.
    let (sites, ..) = unsafe { relocate::search(base, &moved) }.expect("the counts of the table");
    let starts: Vec<u32> = s
        .replay
        .iter()
        .map(|r| r.0 as u32)
        .chain([s.particles.constructor, s.slot_viewports.create, s.slot_viewports.refresh, s.reset.0, s.run_phases].map(|x| x as u32))
        .collect();
    // SAFETY: the mapped copy.
    let ends = unsafe { relocate::function_ends(base, &starts) };
    for (&start, end) in starts.iter().zip(&ends) {
        let end = end.unwrap_or_else(|| panic!("title+{start:#x} is no function"));
        // SAFETY: a function of the mapped copy.
        assert!(unsafe { replay::can_detour(base + start as usize, base + end as usize) }, "title+{start:#x}");
    }
    // The range allocator's places hold before the move and after it.
    // SAFETY: the mapped copy.
    assert!(unsafe { crate::range_allocator::would_patch(base, size) });
    for site in &sites {
        report += &format!("field {:#x} {}\n", site.field, site.range);
    }
    for site in imp_sites(s) {
        report += &format!("place {:#x} {}\n", site.0, site.1);
    }
    for (&start, end) in starts.iter().zip(&ends) {
        report += &format!("detour {start:#x} {:#x}\n", end.unwrap());
    }
    if let Ok(out) = std::env::var("VICTORY_TEST_SUBRENDER_DUMP") {
        std::fs::write(out, &report).expect("the dump");
    }
    // SAFETY: the mapped copy; nothing runs it.
    let homes = unsafe { relocate::move_data(base, &moved) }.expect("moved");
    assert_eq!(homes.len(), s.tables.len());
    // SAFETY: as above.
    assert!(unsafe { crate::range_allocator::would_patch(base, size) }, "a moved field in the range allocator's places");
    // SAFETY: our allocation (the blocks of ours near it are leaked).
    unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
}

/// (at, len) of every place of `s` the install rewrites.
#[cfg(windows)]
fn imp_sites(s: &layout::Subrender) -> Vec<(usize, usize)> {
    let mut v: Vec<(usize, usize)> = [s.count, s.index_store, s.tag_index, s.async_compute, s.context_slots]
        .iter()
        .chain(&s.rank_bounds)
        .chain(&s.track_slots)
        .chain(&s.shadow_views)
        .chain(&[s.async_queue.alloc, s.async_queue.free, s.particles.alloc, s.particles.free])
        .chain(s.grown.iter().map(|g| &g.0))
        .map(|x| (x.at, x.len))
        .collect();
    v.extend([s.track_made, s.async_queue.construct].iter().chain(s.built.iter().map(|b| &b.call)).map(|c| (c.at, 5)));
    v
}

/// The install's check of every hash, as it runs it.
#[cfg(windows)]
unsafe fn imp_check(s: &layout::Subrender, base: usize, size: usize) -> Result<(), String> {
    // SAFETY: by the caller.
    unsafe { imp::check_only(s, base, size) }
}
