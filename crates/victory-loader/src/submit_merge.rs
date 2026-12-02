//! The title's submission thread puts its cache-flush list in the same
//! ExecuteCommandListsX call as the lists around it
//! (`VICTORY_TITLE_SUBMIT_MERGE=1`; off without it).
//!
//! From ByBogdy/victory-bogdy 34399c776c, after ReTerryDavis/ReVIctory
//! 59143e23 and caaa1354 (there 27.8 -> 29.0 fps median, the submitting
//! thread 32-33 -> 29-30 ms a frame; not measured here), as ByBogdy re-did
//! it: the title's bytes are not kept here, only where they are and a hash
//! of them, and our code is made as there. The stub's
//! room and the jump come from [`crate::console_insn`], as `write_sites`.
//!
//! What the title does (game_scarlett_master.exe 1.0.2.1, image offsets, as
//! ReVIctory read it): its submission thread takes records from a ring; a
//! record names a queue and a run of entries (a command list, a call, a
//! present, the frame token). Lists in a row go to the queue in one
//! ExecuteCommandListsX of up to 256 lists. An entry whose flag byte is set
//! wants the queue's cache-flush list first: one of five lists the title
//! records once at start (a sync that waits, a GPU cache operation, closed),
//! kept by queue at +0x75e7300. For such an entry the thread submits what it
//! gathered (one call), then the flush list alone (+0x2482660, one call),
//! then goes on gathering from that entry: three calls where one would do,
//! since lists in one call run in order as lists in successive calls do. Each
//! call is a part of our submission line (`VICTORY_JOIN_PARTS`).
//!
//! The patch: the flag test (`jnz` to the flush of what was gathered, then
//! `test dil, dil ; jz` to the gathering of a list, 7 bytes at +0x248211b)
//! becomes a jump to code of ours. For a flagged list entry whose queue has a
//! flush list, with room for two more lists and the flush list not gathered
//! already, it adds the flush list to what is gathered (the told-after object
//! one of ours that does nothing), clears the flag and goes on to gather the
//! entry's list as for any list. Everything else goes where the title's bytes
//! sent it. The registers it uses (r9, r10) hold nothing there; r8 and the
//! flags are set again before any use.
//!
//! The window from the type test to the call of the flush list, and the
//! flush list call's first bytes, are compared by their hash before anything
//! is written; another build is left alone and said so.

/// Where the pieces are (image offsets), and the hashes of the bytes the
/// patch relies on.
pub struct Layout {
    /// The bytes compared, from `cmp dil, 1` to the end of the call of the
    /// flush list: where, how many, their blake3 hash.
    pub window_at: usize,
    pub window_len: usize,
    pub window_hash: &'static str,
    /// The 7 bytes replaced (`jnz flush ; test dil, dil ; jz add`), as an
    /// offset in the window.
    pub site: usize,
    /// Where the title's branches go: the flush of what is gathered, the
    /// gathering of a list, the rest of the call entries' path.
    pub flush: usize,
    pub add: usize,
    pub rest: usize,
    /// The function that submits the flush list alone: where, how many of
    /// its first bytes are compared, their hash.
    pub solo_at: usize,
    pub solo_len: usize,
    pub solo_hash: &'static str,
    /// The flush lists, by queue, and how many there are.
    pub lists: usize,
    pub queues: u8,
}

/// game_scarlett_master.exe 1.0.2.1. (The branch targets, the call of the
/// solo submission and its read of the lists were checked against the bytes
/// these hashes are of when this was written.)
pub const TITLE: Layout = Layout {
    window_at: 0x248_2101,
    window_len: 184,
    window_hash: "afb529fc02eb8dc897c291fb0a20c355ea14e011444dba3b3500f1d7c26f52e9",
    site: 0x1a,
    flush: 0x248_213d,
    add: 0x248_215e,
    rest: 0x248_2122,
    solo_at: 0x248_2660,
    solo_len: 25,
    solo_hash: "e4323554b66230efab6a4cc37b3185661ec26f6cc88a52519c9ec8042b5917bb",
    lists: 0x75e_7300,
    queues: 5,
};

/// `rel32` from the end of an instruction at `end` to `to`.
fn rel(end: usize, to: usize) -> Option<[u8; 4]> {
    Some(i32::try_from(to as i64 - end as i64).ok()?.to_le_bytes())
}

/// The layout's own order: the site inside the window, the branches near it.
fn sane(l: &Layout) -> bool {
    l.site + 7 <= l.window_len
        && l.window_at + l.site + 7 == l.rest
        && l.flush > l.window_at
        && l.add > l.window_at
        && l.flush < l.window_at + l.window_len
        && l.add < l.window_at + l.window_len
        && l.queues > 0
        && l.window_hash.len() == 64
        && l.solo_hash.len() == 64
}

/// Our code at `stub` (absolute addresses: `flush`, `add`, `rest` in the
/// title, the flush lists at `lists`). It ends with 24 bytes of data: the
/// told-after object that does nothing (its vtable's first slot a `ret`).
fn stub_code(
    stub: usize,
    flush: usize,
    add: usize,
    rest: usize,
    lists: usize,
    queues: u8,
) -> Option<Vec<u8>> {
    let mut c: Vec<u8> = Vec::new();
    // Local forward branches (rel8), patched once their target is known.
    let mut to_orig: Vec<usize> = Vec::new();
    let short = |c: &mut Vec<u8>, op: u8, list: &mut Vec<usize>| {
        c.extend([op, 0]);
        list.push(c.len() - 1);
    };
    c.extend([0x84, 0xc0]); // test al, al
    short(&mut c, 0x74, &mut to_orig); // jz orig: not flagged
    c.extend([0x40, 0x84, 0xff]); // test dil, dil
    short(&mut c, 0x75, &mut to_orig); // jnz orig: a call entry
    c.extend([0x41, 0x81, 0xfd, 0xfe, 0x00, 0x00, 0x00]); // cmp r13d, 254
    short(&mut c, 0x77, &mut to_orig); // ja orig: no room for two
    c.extend([0x44, 0x0f, 0xb6, 0x4c, 0x24, 0x37]); // movzx r9d, byte [rsp+37h]: the queue
    c.extend([0x41, 0x83, 0xf9, queues.checked_sub(1)?]); // cmp r9d, queues - 1
    short(&mut c, 0x77, &mut to_orig); // ja orig
    c.extend([0x49, 0xba]); // mov r10, lists
    c.extend((lists as u64).to_le_bytes());
    c.extend([0x4f, 0x8b, 0x14, 0xca]); // mov r10, [r10 + r9*8]
    c.extend([0x4d, 0x85, 0xd2]); // test r10, r10
    short(&mut c, 0x74, &mut to_orig); // jz orig: no flush list
    c.extend([0x45, 0x31, 0xc9]); // xor r9d, r9d
    let scan = c.len();
    c.extend([0x45, 0x39, 0xe9]); // cmp r9d, r13d
    c.extend([0x73, 0]); // jae add_it
    let to_add_it = c.len() - 1;
    c.extend([0x4e, 0x39, 0x94, 0xcc, 0x90, 0x01, 0x00, 0x00]); // cmp [rsp + r9*8 + 190h], r10
    short(&mut c, 0x74, &mut to_orig); // je orig: gathered already
    c.extend([0x41, 0xff, 0xc1]); // inc r9d
    let back = scan as i64 - (c.len() as i64 + 2);
    c.extend([0xeb, i8::try_from(back).ok()? as u8]); // jmp scan
    let add_it = c.len();
    c[to_add_it] = u8::try_from(add_it - (to_add_it + 1)).ok()?;
    c.extend([0x45, 0x89, 0xe9]); // mov r9d, r13d
    c.extend([0x4e, 0x89, 0x94, 0xcc, 0x90, 0x01, 0x00, 0x00]); // mov [rsp + r9*8 + 190h], r10: the list
    let obj_imm = c.len() + 2;
    c.extend([0x49, 0xba]); // mov r10, object (patched below)
    c.extend([0u8; 8]);
    c.extend([0x4e, 0x89, 0x94, 0xcc, 0x90, 0x09, 0x00, 0x00]); // mov [rsp + r9*8 + 990h], r10: told after
    c.extend([0x45, 0x31, 0xd2]); // xor r10d, r10d
    c.extend([0x4e, 0x89, 0x94, 0xcc, 0x90, 0x11, 0x00, 0x00]); // mov [rsp + r9*8 + 1190h], r10
    c.extend([0x41, 0xff, 0xc5]); // inc r13d
    c.extend([0x31, 0xc0]); // xor eax, eax: the flag is done with
    c.push(0xe9); // jmp add
    c.extend(rel(stub + c.len() + 4, add)?);
    let orig = c.len();
    for at in to_orig {
        c[at] = u8::try_from(orig - (at + 1)).ok()?;
    }
    // The title's own branches.
    c.extend([0x44, 0x84, 0xc0]); // test al, r8b
    c.extend([0x0f, 0x85]); // jnz flush
    c.extend(rel(stub + c.len() + 4, flush)?);
    c.extend([0x40, 0x84, 0xff]); // test dil, dil
    c.extend([0x0f, 0x84]); // jz add
    c.extend(rel(stub + c.len() + 4, add)?);
    c.push(0xe9); // jmp rest
    c.extend(rel(stub + c.len() + 4, rest)?);
    // Data: the object (its vtable is the next word), the vtable (its first
    // slot the `ret` after it), the `ret`.
    while !c.len().is_multiple_of(8) {
        c.push(0xcc);
    }
    let obj = stub + c.len();
    c.extend(((obj + 8) as u64).to_le_bytes());
    c.extend(((obj + 16) as u64).to_le_bytes());
    c.push(0xc3);
    c[obj_imm..obj_imm + 8].copy_from_slice(&(obj as u64).to_le_bytes());
    Some(c)
}

/// What became of the patch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Patched {
    Done,
    /// The bytes are not the ones expected: left alone.
    Differs,
    Failed(&'static str),
}

/// Applies the patch to the image of `size` bytes at `base`.
///
/// # Safety
/// The image stays mapped and no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn apply(base: usize, size: usize, layout: &Layout) -> Patched {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if !sane(layout) {
        return Patched::Failed("the layout is not consistent");
    }
    let inside = |at: usize, len: usize| at.checked_add(len).is_some_and(|end| end <= size);
    if !inside(layout.window_at, layout.window_len)
        || !inside(layout.solo_at, layout.solo_len)
        || !inside(layout.lists, 8 * usize::from(layout.queues))
    {
        return Patched::Failed("outside the image");
    }
    let hash_of = |at: usize, len: usize| {
        // SAFETY: inside the mapped image (checked above).
        let there = unsafe { std::slice::from_raw_parts((base + at) as *const u8, len) };
        blake3::hash(there).to_hex()
    };
    if hash_of(layout.window_at, layout.window_len).as_str() != layout.window_hash
        || hash_of(layout.solo_at, layout.solo_len).as_str() != layout.solo_hash
    {
        return Patched::Differs;
    }
    let at = base + layout.window_at + layout.site;
    let Some(stub) = crate::console_insn::near(at) else {
        return Patched::Failed("no room for code near the title's");
    };
    let Some(code) = stub_code(
        stub,
        base + layout.flush,
        base + layout.add,
        base + layout.rest,
        base + layout.lists,
        layout.queues,
    ) else {
        return Patched::Failed("out of reach");
    };
    if code.len() > crate::console_insn::STUBS_LEN {
        return Patched::Failed("our code is too long");
    }
    let Some(jump) = crate::console_insn::jump(at, stub) else {
        return Patched::Failed("out of reach");
    };
    let mut site = jump.to_vec();
    site.extend([0x66, 0x90]); // a 2-byte nop: the 7 bytes of the three instructions
    // SAFETY: our own fresh code memory, which nothing runs yet; then the
    // site's 7 bytes (three whole instructions, hashed above; no branch of
    // the title's lands inside them: the next instruction is where the call
    // entries' path goes on), made writable for this and put back.
    unsafe {
        std::ptr::copy_nonoverlapping(code.as_ptr(), stub as *mut u8, code.len());
        let mut old = 0;
        if VirtualProtect(at as *const _, site.len(), PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return Patched::Failed("Windows would not make it writable");
        }
        std::ptr::copy_nonoverlapping(site.as_ptr(), at as *mut u8, site.len());
        VirtualProtect(at as *const _, site.len(), old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), stub as *const _, code.len());
        FlushInstructionCache(GetCurrentProcess(), at as *const _, site.len());
    }
    Patched::Done
}

/// Whether the patch is asked for (`VICTORY_TITLE_SUBMIT_MERGE=1`).
pub fn asked() -> bool {
    std::env::var_os("VICTORY_TITLE_SUBMIT_MERGE").is_some_and(|v| v != "0")
}

/// Reads the switch and applies the patch if asked, saying what was done.
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped and no thread runs its
/// code yet.
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize) {
    if !asked() {
        return;
    }
    // SAFETY: as the caller says.
    let done = unsafe { apply(base, size, &TITLE) };
    let site = format_args!("{:#x}", TITLE.window_at + TITLE.site);
    match done {
        Patched::Done => tracing::info!(
            %site,
            "submissions: the title's submission thread patched to put its cache-flush list in the call of the lists around it (VICTORY_TITLE_SUBMIT_MERGE)"
        ),
        Patched::Differs => tracing::warn!(
            %site,
            "submissions: the title's submission thread not patched, its bytes there are not the ones expected (another build?)"
        ),
        Patched::Failed(why) => {
            tracing::warn!(%site, why, "submissions: the title's submission thread not patched")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_title_layout_is_in_order() {
        assert!(sane(&TITLE));
        assert!(!sane(&Layout {
            rest: TITLE.rest + 1,
            ..TITLE
        }));
        assert!(!sane(&Layout {
            window_hash: "",
            ..TITLE
        }));
    }

    /// The stub's tail goes where the title's own branches went, and its
    /// own path to the gathering of a list (from ReVIctory 59143e23).
    #[test]
    fn the_stub_reaches_the_title() {
        let (stub, flush, add, rest) = (
            0x10_0000usize,
            0x20_0000usize,
            0x20_0100usize,
            0x20_0200usize,
        );
        let code = stub_code(stub, flush, add, rest, 0x30_0000, 5).unwrap();
        // The tail: test al, r8b ; jnz flush ; test dil, dil ; jz add ; jmp rest, then data.
        let tail = code.iter().rposition(|&b| b == 0xe9).unwrap();
        let target = |end: usize| {
            (stub + end) as i64
                + i64::from(i32::from_le_bytes(code[end - 4..end].try_into().unwrap()))
        };
        assert_eq!(target(tail + 5), rest as i64);
        assert_eq!(&code[tail - 18..tail - 15], &[0x44, 0x84, 0xc0]);
        assert_eq!(target(tail - 9), flush as i64);
        assert_eq!(target(tail), add as i64);
        // The object (at the data) names its vtable, the next word, whose
        // first slot is the `ret` after it.
        let data = (tail + 5).next_multiple_of(8);
        let word = |at: usize| u64::from_le_bytes(code[at..at + 8].try_into().unwrap()) as usize;
        assert_eq!(word(data), stub + data + 8);
        assert_eq!(word(data + 8), stub + data + 16);
        assert_eq!(code[data + 16], 0xc3);
        assert!(stub_code(stub, 1 << 40, add, rest, 0, 5).is_none());
        assert!(stub_code(stub, flush, add, rest, 0, 0).is_none());
    }

    #[test]
    fn off_unless_asked() {
        if std::env::var_os("VICTORY_TITLE_SUBMIT_MERGE").is_none() {
            assert!(!asked());
        }
    }
}
