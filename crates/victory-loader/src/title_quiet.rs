//! The title's stores that change nothing, made to look first, and its busiest SSE4a `insertq`
//! replaced, at load (each off without its switch):
//!
//! - `VICTORY_QUIET_FLAGS=1`: two functions that set a flag bit on objects that have it already;
//! - `VICTORY_QUIET_STORES=1`: a header copy and a 16-byte initialiser that store what is there;
//! - `VICTORY_PATCH_INSERTQ=1`: five `insertq` that fault into our emulation on an Intel CPU.
//!
//! From Knight-HD/Tamiami 434ac25974 (arthur, GPL-3.0-or-later; there `LEONIDA_QUIET_FLAGS`,
//! `LEONIDA_QUIET_STORES`, `LEONIDA_PATCH_INSERTQ` in its `leonida-loader/src/hooks.rs`),
//! re-done in this tree's way of patching the title (`heap_sites`, `submit_merge`): only where the
//! places are and a blake3 hash of the bytes relied on are kept here, not the title's bytes; our
//! code is made here, its stubs in memory near the image ([`crate::console_insn::near`]) reached
//! by `jmp rel32`. Changed from there: the flag loop keeps its count in r10 instead of a pushed
//! rbx (the function has no unwind data, so a push would mislead stack walks during its guard
//! faults); the stubs are reached by `jmp rel32`; `insertq` is replaced by legacy SSE
//! instructions (not VEX), so the upper halves of the ymm registers stay as `insertq` and our
//! emulation leave them, and bits 64-127 of the destination are zeroed as our emulation zeroes
//! them (`console_insn`, the behaviour every run so far had); each hash covers, past the bytes
//! replaced, the instructions that prove a register used is dead or a flag unread.
//!
//! **Why.** The title's objects lie in memory whose writes are watched with guards
//! (`victory-gpu`'s `watch`): a store there faults, even one that changes no byte, and the
//! handler opens the block, notes it written and later copies it to the card. Tamiami's log of
//! such stores (03/12): 914,846 + 700,661 + 156,350 at the flag sites that changed nothing
//! against 1,777 that changed a byte, and about 64,000 each at the header copy's three stores
//! (0 to 11 changing), 75,000 at the initialiser (10,000 changing): about half of the title's
//! guard faults. `VICTORY_FAULT_CLOCK=1` shows the title's guard faults per frame before and
//! after. An `insertq` on a CPU without SSE4a (the i7-14700F has none) is an illegal
//! instruction, a trip through Windows and every vectored handler to `console_insn`: 3,330 of
//! the 3,374 such exceptions a second in Tamiami's run came from these five.
//!
//! **Exactness.** Looked at first, a store is left out only when memory already holds every
//! byte it would write, so memory ends the same. The title's `or byte [m], bit` is no locked
//! operation either (on the console too): another thread's store to that byte may fall between
//! its read and its write, so a read that finds the bit set and writes nothing is an order the
//! original allows (its read-modify-write writing back the same value at that instant). The
//! header copy and the initialiser read their target first (it is memory they write, so it is
//! readable; in guarded memory the read does not fault). Registers and flags come out as the
//! code after each place reads them: shown by the bytes hashed (the next writer of the flags
//! before any reader, `r9` zeroed or an epilogue next). `insertq xmmD, xmmS, 16, 16` puts the low
//! word of S in bits 16-31 of D; each S is written by the next instruction (hashed), so
//! `pslldq S, 2 ; pblendw D, S, 2 ; movq D, D` does the same.
//!
//! **Order.** Applied after `write_sites` and `submit_merge`: a place whose bytes one of them
//! changed has another hash and is left alone, said in the log. All the places of a switch are
//! checked before any is written.

/// Bytes of the title compared by their hash.
#[derive(Clone, Copy, Debug)]
pub struct Window {
    pub at: usize,
    pub len: usize,
    pub hash: &'static str,
}

/// An `insertq xmmD, xmmS, 16, 16` and the instruction after it (which writes S).
#[derive(Clone, Copy, Debug)]
pub struct Insertq {
    /// From the `insertq` through the next instruction.
    pub window: Window,
    pub d: u8,
    pub s: u8,
    /// The `insertq`'s own length (6, or 7 with a prefix for xmm8-15).
    pub len: usize,
}

/// Where the places are (image offsets), and the hashes of the bytes relied on.
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    /// The flag function, rewritten whole (its 184 bytes and the 8 of padding after its `ret`,
    /// where the second site's code goes).
    pub flags_fn: Window,
    /// Around the second flag store (`or byte [r9+9eh], 1`, 8 bytes at `flags_site`), through
    /// its call of the flag function, and the flags' next writer (`sub rsp, 20h`) before any
    /// reader.
    pub flags_site_window: Window,
    pub flags_site: usize,
    /// The header copy, 33 bytes replaced, then its `je` (which reads the flags of its `add
    /// r8d, eax`) and the fall-through's `xor r9d, r9d`.
    pub stores_a: Window,
    pub stores_a_len: usize,
    /// The `je`'s target: the epilogue (`r9` dead there too).
    pub stores_a_exit: Window,
    /// The initialiser, whole (16 bytes, its `ret` included), and the 16-byte constant it stores.
    pub stores_b: Window,
    pub stores_b_constant: usize,
    pub insertq: [Insertq; 5],
}

/// game_scarlett_master.exe 1.0.2.1 (the image's bytes at these offsets checked against
/// Tamiami's when this was written; none is under a relocation or a TLS-array load
/// `tls::redirect` rewrites, and no branch of the title's lands inside the bytes replaced).
pub const TITLE: Layout = Layout {
    flags_fn: Window {
        at: 0x4e9_d800,
        len: 192,
        hash: "d18da48c1b55115a77c15582d4e25ad405fb746b15f631525ad31c4621f0e5b7",
    },
    flags_site_window: Window {
        at: 0x4e9_d2a0,
        len: 0x31,
        hash: "ecae4d21222a6b769565a33fa7e00a6a55dd851f2a20327bde5d36d77523ecaf",
    },
    flags_site: 0x4e9_d2ae,
    stores_a: Window {
        at: 0x4da_63f5,
        len: 0x31,
        hash: "ce32941137bab320136457b7f34d95f472b5a6667626dbca252d2a33a80b3abf",
    },
    stores_a_len: 33,
    stores_a_exit: Window {
        at: 0x4da_638b,
        len: 8,
        hash: "b8e37c04de44828185a08416e005ddbe4b32d765fe455599712889f72a54b89d",
    },
    stores_b: Window {
        at: 0x4e3_1e90,
        len: 16,
        hash: "8dddd0ac88990dbb044e55591018e3fe67bb8fd8ec0326768ba5937222475c82",
    },
    stores_b_constant: 0x615_d5e0,
    insertq: [
        Insertq {
            window: Window {
                at: 0x2e_7ff1,
                len: 15,
                hash: "7897596809071e4634b4a3be7f086e8c5f68fc246288e7819a581724a35c4070",
            },
            d: 0,
            s: 1,
            len: 6,
        },
        Insertq {
            window: Window {
                at: 0x7f_1b29,
                len: 15,
                hash: "96fc98dd4b9e64513eec7154770d8d36b38133ba110fd5a07837683c5b8e4722",
            },
            d: 4,
            s: 3,
            len: 6,
        },
        Insertq {
            window: Window {
                at: 0x7f_1b38,
                len: 12,
                hash: "4c22a55a276c9393ee1ce5866a5694c621f5e5bc562fefe32cc61dd70fac5bac",
            },
            d: 5,
            s: 3,
            len: 6,
        },
        Insertq {
            window: Window {
                at: 0x7f_1b44,
                len: 10,
                hash: "8b1ee23f584fd0faa562ee8ef0f96866b895cfad75900cdf9c68e46c583253f7",
            },
            d: 6,
            s: 3,
            len: 6,
        },
        Insertq {
            window: Window {
                at: 0x7f_1ac9,
                len: 13,
                hash: "7891d0f676ae855627871b5c54c1472c141a527ce9da0b773af73f7e2a8c97eb",
            },
            d: 11,
            s: 12,
            len: 7,
        },
    ],
};

/// Where the second flag store's code begins in the rewritten flag function (after its `ret`).
const FLAGS_CAVE: usize = 0x46;
/// The flag function's length rewritten.
const FLAGS_FN_LEN: usize = 192;
/// Where each stub goes in our memory near the image.
const STUB_A: usize = 0;
const STUB_B: usize = 0x80;
const STUB_INSERTQ: usize = 0x100;
const STUB_INSERTQ_EACH: usize = 0x20;

/// `rel32` from the end of an instruction at `end` to `to`.
fn rel(end: usize, to: usize) -> Option<[u8; 4]> {
    Some(i32::try_from(to as i64 - end as i64).ok()?.to_le_bytes())
}

/// The flag function, as it is at `at` (192 bytes): for each of the four lists whose heads are
/// at `[rcx+50h]`, `[rcx+58h]`, `[rcx+60h]`, `[rcx+68h]` (a pointer to an array of object
/// pointers, its count a word at +8), each object that is not null gets bit 80h of its byte
/// +31h, stored only if not set. Then, after the `ret`, the second site's code: bit 1 of
/// `[r9+9eh]` stored only if not set, and back to `back`. Uses rax, rdx, r8, r9, r10 (all
/// volatile; the title's used rcx where this keeps it), no stack.
fn flags_function(at: usize, back: usize) -> Option<[u8; FLAGS_FN_LEN]> {
    let mut c: Vec<u8> = vec![
        0x41, 0xba, 0x50, 0x00, 0x00, 0x00, // mov r10d, 50h
        0x4a, 0x8b, 0x14, 0x11, // next: mov rdx, [rcx+r10]
        0x48, 0x85, 0xd2, // test rdx, rdx
        0x74, 0x2c, // je step
        0x0f, 0xb7, 0x42, 0x08, // movzx eax, word [rdx+8]
        0x48, 0x85, 0xc0, // test rax, rax
        0x74, 0x23, // je step
        0x48, 0x8b, 0x12, // mov rdx, [rdx]
        0x45, 0x31, 0xc0, // xor r8d, r8d
        0x4e, 0x8b, 0x0c, 0xc2, // each: mov r9, [rdx+r8*8]
        0x4d, 0x85, 0xc9, // test r9, r9
        0x74, 0x0c, // je skip
        0x41, 0xf6, 0x41, 0x31, 0x80, // test byte [r9+31h], 80h
        0x75, 0x05, // jne skip
        0x41, 0x80, 0x49, 0x31, 0x80, // or byte [r9+31h], 80h
        0x49, 0xff, 0xc0, // skip: inc r8
        0x4c, 0x39, 0xc0, // cmp rax, r8
        0x75, 0xe3, // jne each
        0x41, 0x83, 0xc2, 0x08, // step: add r10d, 8
        0x41, 0x83, 0xfa, 0x70, // cmp r10d, 70h
        0x75, 0xc1, // jne next
        0xc3, // ret
    ];
    debug_assert_eq!(c.len(), FLAGS_CAVE);
    c.extend([0x41, 0xf6, 0x81, 0x9e, 0, 0, 0, 0x01]); // test byte [r9+9eh], 1
    c.extend([0x0f, 0x85]); // jne back
    c.extend(rel(at + c.len() + 4, back)?);
    c.extend([0x41, 0x80, 0x89, 0x9e, 0, 0, 0, 0x01]); // or byte [r9+9eh], 1
    c.push(0xe9); // jmp back
    c.extend(rel(at + c.len() + 4, back)?);
    c.resize(FLAGS_FN_LEN, 0xcc);
    c.try_into().ok()
}

/// The header copy's stub at `stub`: two bytes from `[rcx]`, `[rcx+1]` to `[rdx+8]`, `[rdx+9]`,
/// a zero word to `[rdx+0ah]`, the dword `[rcx+4]` to `[rdx+0ch]`, in the title's order, each
/// stored only if it differs; then `add r8d, eax` (whose flags the title's `je` reads), `mov
/// rax, rdi`, and back. r9 holds the dword (dead on both ways out).
fn stores_stub_a(stub: usize, back: usize) -> Option<Vec<u8>> {
    let mut c: Vec<u8> = vec![
        0x0f, 0xb6, 0x01, // movzx eax, byte [rcx]
        0x38, 0x42, 0x08, 0x74, 0x03, 0x88, 0x42,
        0x08, // cmp [rdx+8], al ; je +3 ; mov [rdx+8], al
        0x44, 0x0f, 0xb6, 0x41, 0x01, // movzx r8d, byte [rcx+1]
        0x44, 0x38, 0x42, 0x09, 0x74, 0x04, 0x44, 0x88, 0x42,
        0x09, // cmp [rdx+9], r8b ; je +4 ; mov [rdx+9], r8b
        0x66, 0x83, 0x7a, 0x0a, 0x00, 0x74, 0x06, 0x66, 0xc7, 0x42, 0x0a, 0x00,
        0x00, // cmp word [rdx+0ah], 0 ; je +6 ; mov word [rdx+0ah], 0
        0x44, 0x8b, 0x49, 0x04, // mov r9d, [rcx+4]
        0x44, 0x39, 0x4a, 0x0c, 0x74, 0x04, 0x44, 0x89, 0x4a,
        0x0c, // cmp [rdx+0ch], r9d ; je +4 ; mov [rdx+0ch], r9d
        0x41, 0x01, 0xc0, // add r8d, eax
        0x48, 0x89, 0xf8, // mov rax, rdi
        0xe9, // jmp back
    ];
    c.extend(rel(stub + c.len() + 4, back)?);
    Some(c)
}

/// The initialiser's stub: the 16-byte constant at `constant` stored at `[rcx]` only if `[rcx]`
/// holds something else; rax = rcx and xmm0 = the constant (upper ymm bits zeroed, as the
/// title's VEX load leaves them) on return.
fn stores_stub_b(constant: usize) -> Vec<u8> {
    let mut c: Vec<u8> = vec![0x48, 0xb8]; // mov rax, constant
    c.extend((constant as u64).to_le_bytes());
    c.extend([
        0xc5, 0xf8, 0x10, 0x01, // vmovups xmm0, [rcx]
        0xc5, 0xf9, 0xef, 0x00, // vpxor xmm0, xmm0, [rax]
        0xc4, 0xe2, 0x79, 0x17, 0xc0, // vptest xmm0, xmm0
        0xc5, 0xf8, 0x28, 0x00, // vmovaps xmm0, [rax]
        0x48, 0x89, 0xc8, // mov rax, rcx
        0x74, 0x04, // je +4
        0xc5, 0xf8, 0x11, 0x01, // vmovups [rcx], xmm0
        0xc3, // ret
    ]);
    c
}

/// A REX prefix for registers `r` (ModRM reg) and `b` (ModRM rm), if one is needed.
fn rex(r: u8, b: u8) -> Option<u8> {
    (r >= 8 || b >= 8).then_some(0x40 | (u8::from(r >= 8) << 2) | u8::from(b >= 8))
}

/// `insertq xmmD, xmmS, 16, 16` as the title has it (`F2 [REX] 0F 78 /r 10 10`).
fn insertq_bytes(d: u8, s: u8) -> Vec<u8> {
    let mut b = vec![0xf2];
    b.extend(rex(d, s));
    b.extend([0x0f, 0x78, 0xc0 | ((d & 7) << 3) | (s & 7), 0x10, 0x10]);
    b
}

/// What `insertq xmmD, xmmS, 16, 16` does, in legacy SSE (SSE2, SSE4.1): `pslldq xmmS, 2 ;
/// pblendw xmmD, xmmS, 2 ; movq xmmD, xmmD`. S is clobbered (dead at every site); bits 64-127
/// of D zeroed, as `console_insn` does; the upper ymm halves untouched, as by `insertq`.
fn insertq_replacement(d: u8, s: u8) -> Vec<u8> {
    let mut c = vec![0x66];
    c.extend(rex(0, s));
    c.extend([0x0f, 0x73, 0xf8 | (s & 7), 2]);
    c.push(0x66);
    c.extend(rex(d, s));
    c.extend([0x0f, 0x3a, 0x0e, 0xc0 | ((d & 7) << 3) | (s & 7), 2]);
    c.push(0xf3);
    c.extend(rex(d, d));
    c.extend([0x0f, 0x7e, 0xc0 | ((d & 7) << 3) | (d & 7)]);
    c
}

/// [`insertq_replacement`] at `stub`, then back to `back`.
fn insertq_stub(stub: usize, d: u8, s: u8, back: usize) -> Option<Vec<u8>> {
    let mut c = insertq_replacement(d, s);
    c.push(0xe9);
    c.extend(rel(stub + c.len() + 4, back)?);
    Some(c)
}

/// The layout's own order.
fn sane(l: &Layout) -> bool {
    let all = [
        l.flags_fn,
        l.flags_site_window,
        l.stores_a,
        l.stores_a_exit,
        l.stores_b,
    ];
    all.iter()
        .chain(l.insertq.iter().map(|q| &q.window))
        .all(|w| w.hash.len() == 64 && w.len > 0)
        && l.flags_fn.len == FLAGS_FN_LEN
        && l.flags_site >= l.flags_site_window.at
        && l.flags_site + 8 <= l.flags_site_window.at + l.flags_site_window.len
        && l.stores_a_len >= 5
        && l.stores_a_len <= l.stores_a.len
        && l.stores_b.len >= 5
        && l.insertq
            .iter()
            .all(|q| q.len >= 5 && q.len < q.window.len && q.d < 16 && q.s < 16 && q.d != q.s)
}

/// What became of a switch's places.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Patched {
    /// Not asked for.
    Off,
    /// How many places patched.
    Done(usize),
    /// The bytes are not the ones expected: left alone.
    Differs,
    Failed(&'static str),
}

/// Which of the three to apply.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Asked {
    pub flags: bool,
    pub stores: bool,
    pub insertq: bool,
}

/// What [`apply`] did, for each switch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Report {
    pub flags: Patched,
    pub stores: Patched,
    pub insertq: Patched,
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

/// `jmp rel32` from `at` to `to`, the rest of `len` bytes filled with `int3`.
fn jump_over(at: usize, to: usize, len: usize) -> Option<Vec<u8>> {
    let mut c = crate::console_insn::jump(at, to)?.to_vec();
    c.resize(len, 0xcc);
    Some(c)
}

/// Applies what `asked` names to the image of `size` bytes at `base`.
///
/// # Safety
/// The image stays mapped and no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn apply(base: usize, size: usize, layout: &Layout, asked: Asked) -> Report {
    let mut report = Report {
        flags: Patched::Off,
        stores: Patched::Off,
        insertq: Patched::Off,
    };
    if asked == Asked::default() {
        return report;
    }
    if !sane(layout) {
        let failed = Patched::Failed("the layout is not consistent");
        return Report {
            flags: if asked.flags { failed } else { Patched::Off },
            stores: if asked.stores { failed } else { Patched::Off },
            insertq: if asked.insertq { failed } else { Patched::Off },
        };
    }
    let matches = |w: &Window| {
        if !w.at.checked_add(w.len).is_some_and(|end| end <= size) {
            return false;
        }
        // SAFETY: inside the mapped image (checked just above).
        let there = unsafe { std::slice::from_raw_parts((base + w.at) as *const u8, w.len) };
        blake3::hash(there).to_hex().as_str() == w.hash
    };
    let flags_match =
        asked.flags && matches(&layout.flags_fn) && matches(&layout.flags_site_window);
    let stores_match = asked.stores
        && matches(&layout.stores_a)
        && matches(&layout.stores_a_exit)
        && matches(&layout.stores_b);
    let insertq_ready = asked.insertq
        && std::is_x86_feature_detected!("sse4.1")
        && !std::is_x86_feature_detected!("sse4a");
    let insertq_match: Vec<bool> = layout
        .insertq
        .iter()
        .map(|q| {
            // (And the registers the layout names are the ones the hashed bytes use.)
            insertq_ready
                && matches(&q.window)
                // SAFETY: inside the image (the hash matched).
                && unsafe { std::slice::from_raw_parts((base + q.window.at) as *const u8, q.len) }
                    == insertq_bytes(q.d, q.s).as_slice()
        })
        .collect();
    if asked.flags && !flags_match {
        report.flags = Patched::Differs;
    }
    if asked.stores && !stores_match {
        report.stores = Patched::Differs;
    }
    if asked.insertq {
        report.insertq = if !std::is_x86_feature_detected!("sse4.1") {
            Patched::Failed("the CPU has no SSE4.1")
        } else if std::is_x86_feature_detected!("sse4a") {
            Patched::Failed("the CPU has SSE4a: insertq runs as it is")
        } else if insertq_match.iter().any(|&m| m) {
            Patched::Done(0)
        } else {
            Patched::Differs
        };
    }
    let need_room = stores_match || insertq_match.iter().any(|&m| m);
    let room = if need_room {
        crate::console_insn::near(base + layout.stores_b.at)
    } else {
        None
    };
    if need_room && room.is_none() {
        if stores_match {
            report.stores = Patched::Failed("no room for code near the title's");
        }
        if asked.insertq && report.insertq == Patched::Done(0) {
            report.insertq = Patched::Failed("no room for code near the title's");
        }
    }

    if flags_match {
        let at = base + layout.flags_fn.at;
        let site = base + layout.flags_site;
        let code = flags_function(at, site + 8);
        let jump = jump_over(site, at + FLAGS_CAVE, 8);
        report.flags = match (code, jump) {
            // SAFETY: the function's bytes and the site's (hashed above), which nothing runs yet;
            // the function first, so the site's jump never lands on the old bytes.
            (Some(code), Some(jump)) if unsafe { write(at, &code) && write(site, &jump) } => {
                Patched::Done(2)
            }
            (Some(_), Some(_)) => Patched::Failed("Windows would not make it writable"),
            _ => Patched::Failed("out of reach"),
        };
    }

    if let Some(room) = room {
        if stores_match {
            let a_at = base + layout.stores_a.at;
            let b_at = base + layout.stores_b.at;
            let a = stores_stub_a(room + STUB_A, a_at + layout.stores_a_len);
            let b = stores_stub_b(base + layout.stores_b_constant);
            let a_jump = jump_over(a_at, room + STUB_A, layout.stores_a_len);
            let b_jump = jump_over(b_at, room + STUB_B, layout.stores_b.len);
            report.stores = match (a, a_jump, b_jump) {
                (Some(a), Some(a_jump), Some(b_jump))
                    if a.len() <= STUB_B - STUB_A && b.len() <= STUB_INSERTQ - STUB_B =>
                {
                    // SAFETY: our memory for code (64 KiB), which nothing runs yet; then the
                    // title's hashed bytes, which nothing runs either.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            a.as_ptr(),
                            (room + STUB_A) as *mut u8,
                            a.len(),
                        );
                        std::ptr::copy_nonoverlapping(
                            b.as_ptr(),
                            (room + STUB_B) as *mut u8,
                            b.len(),
                        );
                        Patched::Done(
                            usize::from(write(a_at, &a_jump)) + usize::from(write(b_at, &b_jump)),
                        )
                    }
                }
                _ => Patched::Failed("out of reach"),
            };
        }
        if report.insertq == Patched::Done(0) {
            let mut done = 0;
            for (k, q) in layout.insertq.iter().enumerate() {
                if !insertq_match[k] {
                    tracing::warn!(
                        at = format_args!("+{:#x}", q.window.at),
                        "VICTORY_PATCH_INSERTQ: not the bytes expected; this insertq left as it is"
                    );
                    continue;
                }
                let at = base + q.window.at;
                let stub = room + STUB_INSERTQ + k * STUB_INSERTQ_EACH;
                let (Some(code), Some(jump)) = (
                    insertq_stub(stub, q.d, q.s, at + q.len),
                    jump_over(at, stub, q.len),
                ) else {
                    continue;
                };
                if code.len() > STUB_INSERTQ_EACH {
                    continue;
                }
                // (The jump's padding is never run: the bytes after it are the insertq's.)
                let jump: Vec<u8> = jump
                    .iter()
                    .enumerate()
                    .map(|(i, &b)| if i < 5 { b } else { 0x90 })
                    .collect();
                // SAFETY: as above.
                unsafe {
                    std::ptr::copy_nonoverlapping(code.as_ptr(), stub as *mut u8, code.len());
                    done += usize::from(write(at, &jump));
                }
            }
            report.insertq = Patched::Done(done);
        }
    }
    report
}

/// Whether a switch is on (`1`).
fn on(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v.trim() == "1")
}

/// [`apply`] with the switches asked (`VICTORY_QUIET_FLAGS`, `VICTORY_QUIET_STORES`,
/// `VICTORY_PATCH_INSERTQ`, each `1`), said once in the log.
///
/// # Safety
/// As [`apply`].
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize) -> Report {
    let asked = Asked {
        flags: on("VICTORY_QUIET_FLAGS"),
        stores: on("VICTORY_QUIET_STORES"),
        insertq: on("VICTORY_PATCH_INSERTQ"),
    };
    // SAFETY: by the caller.
    let report = unsafe { apply(base, size, &TITLE, asked) };
    if asked == Asked::default() {
        return report;
    }
    let say = |p: Patched, of: usize| match p {
        Patched::Off => "off".to_string(),
        Patched::Done(n) => format!("{n} of {of} patched"),
        Patched::Differs => {
            "not the bytes expected (another build, or a patch of ours there first): left alone"
                .to_string()
        }
        Patched::Failed(why) => format!("not patched: {why}"),
    };
    let warn = [report.flags, report.stores, report.insertq]
        .iter()
        .any(|p| matches!(p, Patched::Differs | Patched::Failed(_)));
    let line = format!(
        "the title's stores that change nothing looked at first, and insertq replaced, once at load: flags (VICTORY_QUIET_FLAGS) {}; stores (VICTORY_QUIET_STORES) {}; insertq (VICTORY_PATCH_INSERTQ) {}; from Knight-HD/Tamiami 434ac25974; VICTORY_FAULT_CLOCK=1 shows the title's guard faults per frame",
        say(report.flags, 2),
        say(report.stores, 2),
        say(report.insertq, TITLE.insertq.len())
    );
    if warn {
        tracing::warn!("{line}");
    } else {
        tracing::info!("{line}");
    }
    println!("{line}");
    report
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_READONLY,
        PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect,
    };

    unsafe fn alloc(len: usize, protect: u32) -> *mut u8 {
        // SAFETY: fresh memory or null.
        let p = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_COMMIT | MEM_RESERVE, protect) }
            as *mut u8;
        assert!(!p.is_null());
        p
    }

    #[test]
    fn the_layout_is_consistent() {
        assert!(sane(&TITLE));
        for q in &TITLE.insertq {
            assert_eq!(insertq_bytes(q.d, q.s).len(), q.len);
            assert!(insertq_stub(0x1000, q.d, q.s, 0x2000).unwrap().len() <= STUB_INSERTQ_EACH);
        }
        assert!(stores_stub_a(0x1000, 0x2000).unwrap().len() <= STUB_B - STUB_A);
        assert!(stores_stub_b(0x1000).len() <= STUB_INSERTQ - STUB_B);
        assert!(STUB_INSERTQ + 5 * STUB_INSERTQ_EACH <= crate::console_insn::STUBS_LEN);
        // The windows do not overlap one another.
        let mut w: Vec<Window> = vec![
            TITLE.flags_fn,
            TITLE.flags_site_window,
            TITLE.stores_a,
            TITLE.stores_a_exit,
            TITLE.stores_b,
        ];
        w.extend(TITLE.insertq.iter().map(|q| q.window));
        w.sort_by_key(|w| w.at);
        assert!(
            w.windows(2).all(|p| p[0].at + p[0].len <= p[1].at),
            "{w:x?}"
        );
    }

    #[test]
    fn byte_patterns() {
        // The title's insertq forms, and the REX of xmm8-15.
        assert_eq!(insertq_bytes(0, 1), [0xf2, 0x0f, 0x78, 0xc1, 0x10, 0x10]);
        assert_eq!(insertq_bytes(4, 3), [0xf2, 0x0f, 0x78, 0xe3, 0x10, 0x10]);
        assert_eq!(
            insertq_bytes(11, 12),
            [0xf2, 0x45, 0x0f, 0x78, 0xdc, 0x10, 0x10]
        );
        // pslldq xmm1, 2 ; pblendw xmm0, xmm1, 2 ; movq xmm0, xmm0
        assert_eq!(
            insertq_replacement(0, 1),
            [
                0x66, 0x0f, 0x73, 0xf9, 2, 0x66, 0x0f, 0x3a, 0x0e, 0xc1, 2, 0xf3, 0x0f, 0x7e, 0xc0
            ]
        );
        // pslldq xmm12, 2 ; pblendw xmm11, xmm12, 2 ; movq xmm11, xmm11
        assert_eq!(
            insertq_replacement(11, 12),
            [
                0x66, 0x41, 0x0f, 0x73, 0xfc, 2, 0x66, 0x45, 0x0f, 0x3a, 0x0e, 0xdc, 2, 0xf3, 0x45,
                0x0f, 0x7e, 0xdb
            ]
        );
        // The flag function keeps the store itself (the guard handler sees the title's
        // instruction), tested first, and the second site's code after its `ret`.
        let f = flags_function(0x10_0000, 0x10_0000 - 0x552 + 8).unwrap();
        assert_eq!(
            &f[0x27..0x33],
            &[
                0x41, 0xf6, 0x41, 0x31, 0x80, 0x75, 0x05, 0x41, 0x80, 0x49, 0x31, 0x80
            ]
        );
        assert_eq!(f[FLAGS_CAVE - 1], 0xc3);
        assert_eq!(
            &f[FLAGS_CAVE..FLAGS_CAVE + 8],
            &[0x41, 0xf6, 0x81, 0x9e, 0, 0, 0, 1]
        );
        assert_eq!(
            &f[FLAGS_CAVE + 14..FLAGS_CAVE + 22],
            &[0x41, 0x80, 0x89, 0x9e, 0, 0, 0, 1]
        );
        assert!(f[FLAGS_CAVE + 27..].iter().all(|&b| b == 0xcc));
        // Both of the cave's branches go back past the site's 8 bytes.
        let back = |end: usize| {
            (0x10_0000 + end) as i64
                + i64::from(i32::from_le_bytes(f[end - 4..end].try_into().unwrap()))
        };
        assert_eq!(back(FLAGS_CAVE + 14), (0x10_0000 - 0x552 + 8) as i64);
        assert_eq!(back(FLAGS_CAVE + 27), (0x10_0000 - 0x552 + 8) as i64);
        // The site's jump: e9 into the cave, int3 after it.
        let j = jump_over(0x10_0000 - 0x552, 0x10_0000 + FLAGS_CAVE, 8).unwrap();
        assert_eq!(j[0], 0xe9);
        assert_eq!(
            i32::from_le_bytes(j[1..5].try_into().unwrap()),
            0x552 + FLAGS_CAVE as i32 - 5
        );
        assert_eq!(&j[5..], &[0xcc; 3]);
        // A target out of reach is refused.
        assert!(flags_function(0x7fff_0000_0000, 0x10_0000).is_none());
        assert!(stores_stub_a(0x7fff_0000_0000, 0x10_0000).is_none());
    }

    /// The rewritten flag function on four lists (one empty, one missing, null entries): the bit
    /// set on each object, other bits kept, and an object that has it already (in a read-only
    /// page: a store would fault) left unwritten; rcx kept, the stack untouched.
    #[test]
    fn the_flag_function_sets_the_bits_and_writes_nothing_set() {
        // SAFETY: fresh memory of ours; the code's only jumps out are its `ret` (the cave after it
        // is not run here).
        unsafe {
            let exec = alloc(0x1000, PAGE_EXECUTE_READWRITE);
            let code = flags_function(exec as usize, exec as usize + 0x800).unwrap();
            std::ptr::copy_nonoverlapping(code.as_ptr(), exec, code.len());
            let run: extern "system" fn(*mut u8) -> usize = std::mem::transmute(exec);
            let objs = alloc(0x2000, PAGE_READWRITE);
            let obj = |i: usize| objs.add(i * 0x40);
            let set_already = objs.add(0x1000);
            *set_already.add(0x31) = 0x81;
            *obj(1).add(0x31) = 0x02;
            *obj(5).add(0x31) = 0x04;
            let mut arrays: Vec<Vec<u64>> = vec![
                vec![obj(0) as u64, 0, obj(1) as u64, set_already as u64],
                vec![],
                vec![obj(2) as u64],
                vec![obj(3) as u64, obj(4) as u64, set_already as u64, 0],
            ];
            let mut heads: Vec<[u64; 2]> = arrays
                .iter_mut()
                .map(|a| [a.as_mut_ptr() as u64, a.len() as u64])
                .collect();
            let mut this = [0u64; 14];
            for (k, h) in heads.iter_mut().enumerate() {
                this[10 + k] = h.as_mut_ptr() as u64;
            }
            // The second list's head missing altogether: skipped as an empty one.
            this[11] = 0;
            let mut old = 0;
            VirtualProtect(set_already.cast(), 0x1000, PAGE_READONLY, &mut old);
            run(this.as_mut_ptr().cast());
            for (i, want) in [
                (0, 0x80),
                (1, 0x82),
                (2, 0x80),
                (3, 0x80),
                (4, 0x80),
                (5, 0x04),
            ] {
                assert_eq!(*obj(i).add(0x31), want, "object {i}");
            }
            assert_eq!(*set_already.add(0x31), 0x81);
            // Again: everything set, nothing written (all read-only now).
            VirtualProtect(objs.cast(), 0x2000, PAGE_READONLY, &mut old);
            run(this.as_mut_ptr().cast());
            VirtualFree(objs.cast(), 0, MEM_RELEASE);
            VirtualFree(exec.cast(), 0, MEM_RELEASE);
        }
    }

    /// The second flag site through [`apply`] on a fake image laid out as the layout says: the
    /// site's jump, the cave, back after the site; the bit set once, not written when set.
    #[test]
    fn apply_patches_a_fake_image_and_refuses_other_bytes() {
        // SAFETY: fresh memory of ours, run only where our own code was written.
        unsafe {
            let size = 0x1_0000;
            let image = alloc(size, PAGE_EXECUTE_READWRITE);
            std::ptr::write_bytes(image, 0xcc, size);
            let base = image as usize;
            // At 0x100 the "caller": mov r9, rcx ; or byte [r9+9eh], 1 ; (pad to the window) ; ret.
            let caller = [0x49, 0x89, 0xc9, 0x41, 0x80, 0x89, 0x9e, 0, 0, 0, 1, 0xc3];
            std::ptr::copy_nonoverlapping(caller.as_ptr(), image.add(0x100), caller.len());
            // At 0x800 an insertq site: movdqu xmm0, [rcx] ; movdqu xmm1, [rdx] ; insertq xmm0, xmm1, 16, 16 ;
            // movdqu [rcx], xmm0 ; ret.
            let mut iq = vec![0xf3, 0x0f, 0x6f, 0x01, 0xf3, 0x0f, 0x6f, 0x0a];
            let iq_at = 0x800 + iq.len();
            iq.extend(insertq_bytes(0, 1));
            iq.extend([0xf3, 0x0f, 0x7f, 0x01, 0xc3]);
            std::ptr::copy_nonoverlapping(iq.as_ptr(), image.add(0x800), iq.len());
            // At 0x900 the header copy's place (33 bytes replaced) and at 0xa00 the initialiser: made-up bytes.
            let hash = |at: usize, len: usize| {
                blake3::hash(std::slice::from_raw_parts(image.add(at), len))
                    .to_hex()
                    .to_string()
            };
            let leak = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
            let q = |at: usize| Insertq {
                window: Window {
                    at,
                    len: 10,
                    hash: leak(hash(at, 10)),
                },
                d: 0,
                s: 1,
                len: 6,
            };
            let layout = Layout {
                flags_fn: Window {
                    at: 0x400,
                    len: FLAGS_FN_LEN,
                    hash: leak(hash(0x400, FLAGS_FN_LEN)),
                },
                flags_site_window: Window {
                    at: 0x100,
                    len: 12,
                    hash: leak(hash(0x100, 12)),
                },
                flags_site: 0x103,
                stores_a: Window {
                    at: 0x900,
                    len: 40,
                    hash: leak(hash(0x900, 40)),
                },
                stores_a_len: 33,
                stores_a_exit: Window {
                    at: 0x980,
                    len: 8,
                    hash: leak(hash(0x980, 8)),
                },
                stores_b: Window {
                    at: 0xa00,
                    len: 16,
                    hash: leak(hash(0xa00, 16)),
                },
                stores_b_constant: 0xb00,
                insertq: [q(iq_at), q(0xc00), q(0xc10), q(0xc20), q(0xc30)],
            };
            // Another build: nothing written.
            let mut other = layout;
            other.flags_site_window.hash = leak("0".repeat(64));
            other.stores_b.hash = leak("1".repeat(64));
            let before = std::slice::from_raw_parts(image, size).to_vec();
            let all = Asked {
                flags: true,
                stores: true,
                insertq: false,
            };
            let r = apply(base, size, &other, all);
            assert_eq!(
                (r.flags, r.stores, r.insertq),
                (Patched::Differs, Patched::Differs, Patched::Off)
            );
            assert!(std::slice::from_raw_parts(image, size) == &before[..]);
            assert_eq!(
                apply(base, 0x480, &layout, all).flags,
                Patched::Differs,
                "outside the image"
            );
            assert!(std::slice::from_raw_parts(image, size) == &before[..]);
            // Off: nothing.
            assert_eq!(
                apply(base, size, &layout, Asked::default()).flags,
                Patched::Off
            );
            // The real thing.
            let r = apply(
                base,
                size,
                &layout,
                Asked {
                    flags: true,
                    stores: true,
                    insertq: true,
                },
            );
            assert_eq!(r.flags, Patched::Done(2));
            assert_eq!(r.stores, Patched::Done(2));
            assert_eq!(*image.add(0x103), 0xe9);
            assert_eq!(*image.add(0x900), 0xe9);
            assert_eq!(*image.add(0xa00), 0xe9);
            let run: extern "system" fn(*mut u8) = std::mem::transmute(image.add(0x100));
            let obj = alloc(0x1000, PAGE_READWRITE);
            *obj.add(0x9e) = 0x40;
            run(obj);
            assert_eq!(*obj.add(0x9e), 0x41);
            let mut old = 0;
            VirtualProtect(obj.cast(), 0x1000, PAGE_READONLY, &mut old);
            run(obj);
            assert_eq!(*obj.add(0x9e), 0x41);
            VirtualFree(obj.cast(), 0, MEM_RELEASE);
            if std::is_x86_feature_detected!("sse4a") {
                assert!(matches!(r.insertq, Patched::Failed(_)));
            } else {
                // Four of the five windows are made-up int3 bytes that hash as the layout says
                // but hold no insertq: left alone.
                assert_eq!(r.insertq, Patched::Done(1));
                assert_eq!(*image.add(0xc00), 0xcc);
                let run: extern "system" fn(*mut [u16; 8], *const [u16; 8]) =
                    std::mem::transmute(image.add(0x800));
                let mut dst = [
                    0x1111, 0x2222, 0x3333, 0x4444, 0x5555, 0x6666, 0x7777, 0x8888,
                ];
                run(&mut dst, &[0xaaaa, 0xbbbb, 0xcccc, 0xdddd, 1, 2, 3, 4]);
                assert_eq!(dst, [0x1111, 0xaaaa, 0x3333, 0x4444, 0, 0, 0, 0]);
            }
            VirtualFree(image.cast(), 0, MEM_RELEASE);
        }
    }

    /// The header copy's and the initialiser's stubs on memory laid out as the title's: the same
    /// bytes come out, fields that hold the value already are not written (their page read-only),
    /// and the flags and registers the code after them reads are the original's.
    #[test]
    fn the_stores_store_only_what_differs() {
        // SAFETY: fresh memory of ours; code whose only jump out goes to a `back` of ours.
        unsafe {
            let exec = alloc(0x1000, PAGE_EXECUTE_READWRITE);
            // `back`: returns (ZF << 32) | r8, and rax as left in rdx's place: pushfq ; pop rax ;
            // and eax, 40h ; shl rax, 26 ; or rax, r8 ; ret.
            let back = exec.add(0x800);
            let back_code = [
                0x9c, 0x58, 0x83, 0xe0, 0x40, 0x48, 0xc1, 0xe0, 0x1a, 0x4c, 0x09, 0xc0, 0xc3,
            ];
            std::ptr::copy_nonoverlapping(back_code.as_ptr(), back, back_code.len());
            let a = stores_stub_a(exec as usize, back as usize).unwrap();
            std::ptr::copy_nonoverlapping(a.as_ptr(), exec, a.len());
            let run_a: extern "system" fn(*const u8, *mut u8) -> u64 = std::mem::transmute(exec);
            let mem = alloc(0x3000, PAGE_READWRITE);
            let src = mem;
            *src = 3;
            *src.add(1) = 4;
            (src.add(4) as *mut u32).write(0xdead_beef);
            let dst = mem.add(0x1000);
            std::ptr::write_bytes(dst, 0x55, 16);
            assert_eq!(run_a(src, dst), 7, "r8d = 3 + 4, ZF clear");
            assert_eq!(
                (
                    *dst.add(8),
                    *dst.add(9),
                    (dst.add(10) as *const u16).read(),
                    (dst.add(12) as *const u32).read()
                ),
                (3, 4, 0, 0xdead_beef)
            );
            assert!(
                std::slice::from_raw_parts(dst, 8)
                    .iter()
                    .all(|&b| b == 0x55)
            );
            // Each field differing alone.
            for k in [8usize, 9, 10, 11, 12, 15] {
                let mut want = [0u8; 16];
                std::ptr::copy_nonoverlapping(dst, want.as_mut_ptr(), 16);
                *dst.add(k) ^= 0x10;
                run_a(src, dst);
                assert_eq!(std::slice::from_raw_parts(dst, 16), &want, "byte {k}");
            }
            // All held already, read-only: nothing written.
            let same = mem.add(0x2000);
            std::ptr::copy_nonoverlapping(dst, same, 16);
            let mut old = 0;
            VirtualProtect(same.cast(), 0x1000, PAGE_READONLY, &mut old);
            assert_eq!(run_a(src, same), 7);
            // Counts of zero: ZF set for the `je` after it.
            *src = 0;
            *src.add(1) = 0;
            assert_eq!(run_a(src, dst), 1 << 32);
            // The initialiser.
            let constant = exec.add(0x900);
            let bytes: [u8; 16] = [0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0];
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), constant, 16);
            let b = stores_stub_b(constant as usize);
            std::ptr::copy_nonoverlapping(b.as_ptr(), exec.add(0x400), b.len());
            let run_b: extern "system" fn(*mut u8) -> *mut u8 =
                std::mem::transmute(exec.add(0x400));
            let target = mem.add(0x1800);
            for k in 0..16 {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), target, 16);
                *target.add(k) ^= 0x80;
                assert_eq!(run_b(target), target);
                assert_eq!(std::slice::from_raw_parts(target, 16), &bytes, "byte {k}");
            }
            VirtualProtect(same.cast(), 0x1000, PAGE_READWRITE, &mut old);
            let held = same.add(0x100);
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), held, 16);
            VirtualProtect(same.cast(), 0x1000, PAGE_READONLY, &mut old);
            assert_eq!(run_b(held), held);
            VirtualFree(mem.cast(), 0, MEM_RELEASE);
            VirtualFree(exec.cast(), 0, MEM_RELEASE);
        }
    }

    /// Each site's replacement, run on registers loaded from memory, against what `insertq
    /// xmmD, xmmS, 16, 16` does as `console_insn` emulates it (the low word of S in bits 16-31 of
    /// D, bits 0-15 and 32-63 kept, 64-127 zeroed), and the upper half of ymmD kept.
    #[test]
    fn insertq_replacements_do_what_the_emulation_does() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        // vmovdqu ymmX, [rcx] / [rdx] and back to [rcx] (VEX.256.F3.0F 6F / 7F).
        let vmov = |load: bool, x: u8, rm: u8| -> Vec<u8> {
            vec![
                0xc4,
                (u8::from(x < 8) << 7) | 0x60 | 1,
                0x7e,
                if load { 0x6f } else { 0x7f },
                ((x & 7) << 3) | rm,
            ]
        };
        // The same at [rsp + disp8]: xmm6-15 are the caller's (kept across calls).
        let vmov_rsp = |load: bool, x: u8, disp: u8| -> Vec<u8> {
            vec![
                0xc4,
                (u8::from(x < 8) << 7) | 0x60 | 1,
                0x7e,
                if load { 0x6f } else { 0x7f },
                0x44 | ((x & 7) << 3),
                0x24,
                disp,
            ]
        };
        for q in &TITLE.insertq {
            let mut code = vec![0x48, 0x83, 0xec, 0x48]; // sub rsp, 48h
            code.extend(vmov_rsp(false, q.d, 0));
            code.extend(vmov_rsp(false, q.s, 0x20));
            code.extend(vmov(true, q.d, 1));
            code.extend(vmov(true, q.s, 2));
            code.extend(insertq_replacement(q.d, q.s));
            code.extend(vmov(false, q.d, 1));
            code.extend(vmov_rsp(true, q.d, 0));
            code.extend(vmov_rsp(true, q.s, 0x20));
            code.extend([0x48, 0x83, 0xc4, 0x48]); // add rsp, 48h
            code.extend([0xc5, 0xf8, 0x77, 0xc3]); // vzeroupper ; ret
            // SAFETY: fresh executable memory; the code reads 32 bytes at each pointer and writes the first.
            unsafe {
                let exec = alloc(0x1000, PAGE_EXECUTE_READWRITE);
                std::ptr::copy_nonoverlapping(code.as_ptr(), exec, code.len());
                let run: extern "system" fn(*mut [u16; 16], *const [u16; 16]) =
                    std::mem::transmute(exec);
                for seed in 0..64u16 {
                    let dst0: [u16; 16] = std::array::from_fn(|i| {
                        0x1111u16.wrapping_mul(i as u16 + 1) ^ seed.wrapping_mul(0x9e37)
                    });
                    let src: [u16; 16] = std::array::from_fn(|i| {
                        0xa5a5u16.wrapping_add((i as u16) << 4) ^ seed.wrapping_mul(0x7f4a)
                    });
                    let mut dst = dst0;
                    run(&mut dst, &src);
                    let low = |w: &[u16]| {
                        w.iter()
                            .enumerate()
                            .fold(0u64, |v, (i, &x)| v | u64::from(x) << (16 * i))
                    };
                    let want = (low(&dst0[..4]) & !0xffff_0000) | (low(&src[..4]) & 0xffff) << 16;
                    assert_eq!(low(&dst[..4]), want, "xmm{} from xmm{}", q.d, q.s);
                    assert_eq!(&dst[4..8], &[0; 4], "bits 64-127 zeroed");
                    assert_eq!(&dst[8..], &dst0[8..], "the upper half of ymm{} kept", q.d);
                }
                VirtualFree(exec.cast(), 0, MEM_RELEASE);
            }
        }
    }
}
