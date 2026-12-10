//! More render recording threads than the title's build has, behind
//! `VICTORY_RECORD_THREADS`: unset, empty or 5, the title keeps its own five
//! and nothing here runs; 6 to 8, that many (8 is CNF's choice). Off by
//! default. Needs `VICTORY_RANGE_ALLOCATOR_FIX` on (its default): the
//! title's range allocator races more often with more recording threads
//! (Lucid/Darner 81e1c775fe).
//!
//! From TrustNo1/Darner 3fa26046ab (trustno1-coder, `apps/darner/src/subrender.rs`,
//! `crates/darner-loader/src/subthreads/*`, `crates/darner-game/src/subrender*.rs`,
//! `DARNER_RECORD_THREADS`), itself a port of CNF's larp `subrender` (recklessfish;
//! gamingwithhomie/larp 85b5b41a99 = CNF 1c2a608, `LARP_SUBRENDER_WORKERS`), GPL-3.0-or-later;
//! measured by Lucid/Darner edd89fbc93 (8 against 5 on an 8P+16E machine: about 2.5 ms lower
//! frame mean in three paired route passes). Changed from there: offsets and blake3 hashes of
//! the title's bytes, not the bytes ([`layout`]); every place is checked (its hash, and each
//! function a detour goes into decoded) before anything is written, so a build or a place
//! that differs leaves the title as it is; installed before every other code change of ours
//! (it moves tables and re-aims the instructions that address them, which a hook placed
//! earlier would have copied away); one log line at load with the count.
//!
//! **Why.** Our title-threads profile (Knowledge/Title threads profile, run t75): the title's
//! presenting and submitting thread waits ~29 ms a frame on its recording threads, which
//! work 9-10 ms each. More of them split the same recording into more parts.
//!
//! The title records its parallel render phases on five threads, a count
//! compiled into it: its per-thread data are static arrays of five (by the
//! index byte in the thread's TLS block) or six (by index + flag, the
//! render thread first), addressed from some four thousand instructions,
//! and a setter called off those threads changes all six elements with
//! code written out six times. What is done about each, before the title
//! runs (the arrays first, the count last):
//!
//! 1. Every such array is moved to memory near the image with room behind
//!    it, and every instruction that addresses it is aimed there
//!    ([`relocate::move_data`], which finds them itself and refuses on a
//!    count the build's table does not give). The first elements stay as
//!    they are laid out, so the title's code for its own five is unchanged.
//! 2. An added thread gets an index byte the build never used
//!    ([`layout::Subrender::added`]), so its elements lie in that room, and
//!    the title's indexed code serves it as written.
//! 3. The setters that change "all six" are detoured to a thunk that runs
//!    each again for every added element ([`replay`]), from the first start
//!    of the recording threads on.
//! 4. What the title counts or encodes by thread: the count itself, the
//!    index byte a thread is given, the waiter's tag in a task's budget
//!    word (the thread's number, so it stays in four bits), the ranks that
//!    have a page reservation, and the mask of slots its contexts take in
//!    the textures' state records (a byte: eight threads at most). A record
//!    has two pointers for each of five such slots; an added thread's are
//!    kept here, by the record's address (`track_cell`).
//! 5. Arrays inside objects (the particle manager's, the async queue's
//!    events, the render-phase objects' viewports): the object is made
//!    longer and the added elements lie behind its end, or the array is
//!    used at its end. Where the title builds or rewrites an array element
//!    by element, with code written out for five, the added elements are
//!    done right after its last ([`after::call_after`]): the same call, or a
//!    copy of the last element where the title makes them alike.
//!
//! Async compute is turned off by the title's own switch: each recording
//! thread would have a second context for it, and the title has twelve
//! track slots for all its contexts (the render thread's and five threads'
//! two each are eleven).
//!
//! Our side: nothing of ours is sized by the title's recording threads (our list calls, their
//! translation by `VICTORY_THIN` threads, descriptor heaps and locks are by list or by object;
//! per-thread shards are taken in turn modulo their count), so more threads need nothing more
//! there.

#[cfg(windows)]
mod after;
#[cfg(windows)]
pub(crate) mod detour;
pub mod layout;
mod relocate;
#[cfg(windows)]
mod replay;

#[cfg(windows)]
pub use imp::apply_asked;

/// The build's recording threads.
pub const BUILT: usize = 5;
/// The most the switch may ask for: a recording thread's context takes a bit
/// of a byte.
pub const MOST: usize = 8;

/// The recording threads `VICTORY_RECORD_THREADS` asks for, if more than
/// the build's: `Ok(None)` unset, empty or 5; `Err` for anything else that
/// is not 6 to [`MOST`].
pub fn asked_of(value: Option<&str>) -> Result<Option<usize>, String> {
    let text = value.unwrap_or_default().trim();
    if text.is_empty() {
        return Ok(None);
    }
    match text.parse::<usize>() {
        Ok(BUILT) => Ok(None),
        Ok(n) if (BUILT + 1..=MOST).contains(&n) => Ok(Some(n)),
        _ => Err(format!("VICTORY_RECORD_THREADS={text} is not {BUILT} to {MOST}")),
    }
}

use layout::{By, Table};

/// The element of an added thread (its number among the added ones, its
/// index byte) in an array addressed by `by`.
fn element(by: By, k: usize, index: u8) -> usize {
    match by {
        By::Slot => index as usize + 1,
        By::Worker => index as usize,
        By::Thread | By::Rank => BUILT + k,
    }
}

/// The elements the build has in an array, and the elements it gets.
fn elements(by: By, highest: u8) -> (usize, usize) {
    match by {
        By::Slot => (BUILT + 1, highest as usize + 2),
        By::Worker => (BUILT, highest as usize + 1),
        By::Thread | By::Rank => (BUILT, 16),
    }
}

/// The bytes a moved array gets: every row where it is, and the last one
/// as long as the highest element needs.
fn room(t: &Table, highest: u8) -> usize {
    let (built, all) = elements(t.by, highest);
    t.len - built * t.stride + all * t.stride
}

/// `old` (a whole instruction) with its last bytes replaced by `last`.
fn with_last(old: &[u8], last: &[u8]) -> Vec<u8> {
    let mut new = old.to_vec();
    let at = new.len() - last.len();
    new[at..].copy_from_slice(last);
    new
}

/// `mov byte [rax + flag], 1` as the title has it (`old`), then the index
/// byte: the thread's number (sil) for the build's five, an added one's
/// from `first` on, which are consecutive.
fn index_store_stub(old: &[u8], first: u8, index_at: usize) -> Vec<u8> {
    let mut stub = old.to_vec();
    stub.extend([0x40, 0x80, 0xFE, BUILT as u8, 0x72, 0x04]); // cmp sil, 5; jb +4
    stub.extend([0x40, 0x80, 0xC6, first - BUILT as u8]); // add sil, first - 5
    stub.extend([0x40, 0x88, 0xB0]); // mov [rax + index], sil
    stub.extend((index_at as u32).to_le_bytes());
    stub.push(0xC3);
    stub
}

/// `movzx r10d, byte [rax + index]` as the title has it (`old`), then the
/// thread's number from an added thread's index byte (`first` on).
fn tag_stub(old: &[u8], first: u8) -> Vec<u8> {
    let mut stub = old.to_vec();
    stub.extend([0x41, 0x80, 0xFA, first, 0x72, 0x04]); // cmp r10b, first; jb +4
    stub.extend([0x41, 0x83, 0xEA, first - BUILT as u8]); // sub r10d, first - 5
    stub.push(0xC3);
    stub
}

/// The particle manager's three arrays at its end: (offset, bytes, fill),
/// and the object's new size.
fn particle_arrays(s: &layout::Subrender) -> ([(usize, usize, u8); 3], usize) {
    let all = *s.added.iter().max().unwrap_or(&0) as usize + 1;
    let mut at = s.particles.size;
    let arrays = s.particles.arrays.map(|(_, stride, fill)| {
        let array = (at, all * stride, fill);
        at += (all * stride).next_multiple_of(8);
        array
    });
    (arrays, at.next_multiple_of(16))
}

/// The async queue's length with an event for every slot.
fn async_queue_size(s: &layout::Subrender) -> usize {
    (s.async_queue.events_at + (*s.added.iter().max().unwrap_or(&0) as usize + 2) * 8).next_multiple_of(16)
}

/// `len` writable, zeroed bytes within `rel32` reach of `[base, base +
/// size)`. Leaked: title code addresses them for the life of the process.
#[cfg(windows)]
pub(crate) fn near_block(base: usize, size: usize, len: usize) -> Result<*mut u8, ()> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    const GRANULE: usize = 0x1_0000;
    if size >= 1 << 30 {
        return Err(());
    }
    let above = (base + size).next_multiple_of(GRANULE);
    for k in 0..(1usize << 14) {
        for hint in [base.checked_sub(len.next_multiple_of(GRANULE) + k * GRANULE), Some(above + k * GRANULE)] {
            let Some(hint) = hint else { continue };
            // SAFETY: a fresh allocation at a free address, or null.
            let p = unsafe { VirtualAlloc(hint as *const std::ffi::c_void, len, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
            if !p.is_null() {
                return Ok(p.cast());
            }
        }
    }
    Err(())
}

/// One writable page within 1 GiB of `target`, for detours' relays and stubs.
#[cfg(windows)]
pub(crate) fn near_page(target: usize) -> Result<*mut u8, ()> {
    near_block(target, 0, 0x1000)
}

#[cfg(windows)]
mod imp {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::layout::{Act, CallSite, Fill, Site, Subrender};
    use super::{BUILT, MOST, after, async_queue_size, detour, element, elements, index_store_stub, particle_arrays, relocate, replay, room, tag_stub, with_last};

    /// A line of the run's report, in the log and on the console.
    fn say(line: &str, warn: bool) {
        let line = format!("record threads: {line}");
        if warn {
            tracing::warn!("{line}");
        } else {
            tracing::info!("{line}");
        }
        println!("{line}");
    }

    struct Live {
        table: &'static Subrender,
        base: usize,
        /// Where each of the table's arrays is now.
        homes: Vec<usize>,
        /// The index bytes of the threads added.
        added: &'static [u8],
    }

    static LIVE: OnceLock<Live> = OnceLock::new();

    impl Live {
        /// Calls `each` with the address of every added thread's element in
        /// every row of array `i`, and of the build's last element in that row.
        fn added_elements(&self, i: usize, mut each: impl FnMut(usize, usize)) {
            let t = &self.table.tables[i];
            let (built, _) = elements(t.by, 0);
            for &row in t.rows {
                let first = self.homes[i] + row;
                for (k, &index) in self.added.iter().enumerate() {
                    each(first + element(t.by, k, index) * t.stride, first + (built - 1) * t.stride);
                }
            }
        }
    }

    /// The pointers a texture's state record would hold for the queue slots
    /// behind the build's five (two for each: `first_use_rec`, `worker_xrec`),
    /// by the record's address. A record's cells are never taken away: the
    /// title clears a record it allocates, and so are they then.
    type Cells = &'static [std::sync::atomic::AtomicU64; 6];
    static TRACK: std::sync::RwLock<Option<std::collections::HashMap<usize, Cells>>> = std::sync::RwLock::new(None);

    /// Where record `entry` keeps pointer `kind` (0, 1) of queue slot `slot`
    /// (5 to 7).
    extern "C" fn track_cell(entry: usize, slot: usize, kind: usize) -> *const std::sync::atomic::AtomicU64 {
        let at = ((slot - BUILT) * 2 + kind).min(5);
        if let Some(cells) = TRACK.read().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|map| map.get(&entry)) {
            return &cells[at];
        }
        let mut map = TRACK.write().unwrap_or_else(|e| e.into_inner());
        let cells = *map
            .get_or_insert_with(Default::default)
            .entry(entry)
            .or_insert_with(|| Box::leak(Box::new([const { std::sync::atomic::AtomicU64::new(0) }; 6])));
        &cells[at]
    }

    /// After the title cleared a record it just allocated (`entry`).
    fn track_made(entry: usize, _: usize) {
        if let Some(cells) = TRACK.read().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|map| map.get(&entry)) {
            for cell in cells.iter() {
                cell.store(0, Ordering::Relaxed);
            }
        }
    }

    /// A view as the title keeps it (`rage_tex_view`): the texture at +8, the
    /// range of its last transition at +0x12, its descriptor at +0x18.
    #[repr(C, align(16))]
    struct View([u8; 32]);

    /// An added thread's views of the shadow maps' depth targets, by the row,
    /// the thread and the target.
    type Views = std::collections::HashMap<(usize, usize, usize), usize>;
    static SHADOW_VIEWS: std::sync::RwLock<Option<Views>> = std::sync::RwLock::new(None);

    /// The view of target `index` of the row at `row` for the thread whose
    /// index byte is `scaled / 16`. The title's five views of a target differ
    /// in nothing but the range each thread writes before it uses its own
    /// (they have one descriptor), and a use begins and ends within one call
    /// on one thread: an added thread's is a copy of the first thread's, taken
    /// again at every use so that it follows the title's making the views anew.
    extern "C" fn shadow_view(row: usize, scaled: usize, index: usize) -> usize {
        let key = (row, scaled >> 4, index);
        let known = SHADOW_VIEWS.read().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|map| map.get(&key).copied());
        let view = known.unwrap_or_else(|| {
            let mut map = SHADOW_VIEWS.write().unwrap_or_else(|e| e.into_inner());
            *map.get_or_insert_with(Default::default)
                .entry(key)
                .or_insert_with(|| Box::leak(Box::new(View([0; 32]))) as *mut View as usize)
        });
        // SAFETY: the title's row of view pointers (`row` holds its address)
        // and the first thread's view of the target, 32 bytes; ours is 32.
        unsafe {
            let first = *((*(row as *const usize) + index * 8) as *const usize);
            std::ptr::copy_nonoverlapping(first as *const u8, view as *mut u8, 32);
        }
        view
    }

    unsafe extern "C" {
        fn victory_sub_shadow_view_r12();
        fn victory_sub_shadow_view_r15();
        fn victory_sub_track_load_first();
        fn victory_sub_track_store_first();
        fn victory_sub_track_clear_second();
        fn victory_sub_track_load_second();
        fn victory_sub_track_store_second();
        fn victory_sub_track_clear_first();
    }

    // One routine for each of the six instructions (`track_slots`), called in
    // its place: the instruction itself for a slot below five, else the same
    // on the cell `track_cell` gives. `victory_sub_track_cell` takes the
    // record, the slot and the kind on the stack, returns the cell in rax and
    // keeps every other register and the flags; the two that clear keep the
    // flags themselves, the others stand before a `test` or a `cmp` (the
    // hashed bytes say so). The two shadow-view routines likewise.
    std::arch::global_asm!(
        "
        .globl victory_sub_track_cell
    victory_sub_track_cell:
        pushfq
        push rbp
        mov rbp, rsp
        push rcx
        push rdx
        push r8
        push r9
        push r10
        push r11
        lea rsp, [rsp - 0x80]
        and rsp, -16
        movups [rsp + 0x20], xmm0
        movups [rsp + 0x30], xmm1
        movups [rsp + 0x40], xmm2
        movups [rsp + 0x50], xmm3
        movups [rsp + 0x60], xmm4
        movups [rsp + 0x70], xmm5
        mov rcx, [rbp + 40]
        mov rdx, [rbp + 32]
        mov r8, [rbp + 24]
        call {cell}
        movups xmm0, [rsp + 0x20]
        movups xmm1, [rsp + 0x30]
        movups xmm2, [rsp + 0x40]
        movups xmm3, [rsp + 0x50]
        movups xmm4, [rsp + 0x60]
        movups xmm5, [rsp + 0x70]
        lea rsp, [rbp - 48]
        pop r11
        pop r10
        pop r9
        pop r8
        pop rdx
        pop rcx
        pop rbp
        popfq
        ret

        .globl victory_sub_shadow_view
    victory_sub_shadow_view:
        pushfq
        push rbp
        mov rbp, rsp
        push rcx
        push rdx
        push r8
        push r9
        push r10
        push r11
        lea rsp, [rsp - 0x80]
        and rsp, -16
        movups [rsp + 0x20], xmm0
        movups [rsp + 0x30], xmm1
        movups [rsp + 0x40], xmm2
        movups [rsp + 0x50], xmm3
        movups [rsp + 0x60], xmm4
        movups [rsp + 0x70], xmm5
        mov rcx, [rbp + 40]
        mov rdx, [rbp + 32]
        mov r8, [rbp + 24]
        call {view}
        movups xmm0, [rsp + 0x20]
        movups xmm1, [rsp + 0x30]
        movups xmm2, [rsp + 0x40]
        movups xmm3, [rsp + 0x50]
        movups xmm4, [rsp + 0x60]
        movups xmm5, [rsp + 0x70]
        lea rsp, [rbp - 48]
        pop r11
        pop r10
        pop r9
        pop r8
        pop rdx
        pop rcx
        pop rbp
        popfq
        ret

        .globl victory_sub_shadow_view_r12
    victory_sub_shadow_view_r12:
        pushfq
        cmp eax, 80
        jae 1f
        mov rax, [rax + rdx]
        mov r12, [rax + rcx*8]
        popfq
        ret
    1:  push rdx
        push rax
        push rcx
        call victory_sub_shadow_view
        lea rsp, [rsp + 24]
        mov r12, rax
        popfq
        ret

        .globl victory_sub_shadow_view_r15
    victory_sub_shadow_view_r15:
        pushfq
        cmp eax, 80
        jae 1f
        mov rax, [rax + rdx]
        mov r15, [rax + rcx*8]
        popfq
        ret
    1:  push rdx
        push rax
        push rcx
        call victory_sub_shadow_view
        lea rsp, [rsp + 24]
        mov r15, rax
        popfq
        ret

        .globl victory_sub_track_load_first
    victory_sub_track_load_first:
        cmp edi, 5
        jae 1f
        mov r12, [r13 + rdi*8]
        ret
    1:  push rax
        push r13
        push rdi
        push 0
        call victory_sub_track_cell
        lea rsp, [rsp + 24]
        mov r12, [rax]
        pop rax
        ret

        .globl victory_sub_track_store_first
    victory_sub_track_store_first:
        cmp edi, 5
        jae 1f
        mov [r13 + rdi*8], r12
        ret
    1:  push rax
        push r13
        push rdi
        push 0
        call victory_sub_track_cell
        lea rsp, [rsp + 24]
        mov [rax], r12
        pop rax
        ret

        .globl victory_sub_track_clear_second
    victory_sub_track_clear_second:
        pushfq
        cmp edi, 5
        jae 1f
        mov qword ptr [r13 + rdi*8 + 0x28], 0
        popfq
        ret
    1:  push rax
        push r13
        push rdi
        push 1
        call victory_sub_track_cell
        lea rsp, [rsp + 24]
        mov qword ptr [rax], 0
        pop rax
        popfq
        ret

        .globl victory_sub_track_load_second
    victory_sub_track_load_second:
        cmp r12d, 5
        jae 1f
        mov rbx, [r14 + r12*8 + 0x28]
        ret
    1:  push rax
        push r14
        push r12
        push 1
        call victory_sub_track_cell
        lea rsp, [rsp + 24]
        mov rbx, [rax]
        pop rax
        ret

        .globl victory_sub_track_store_second
    victory_sub_track_store_second:
        cmp r12d, 5
        jae 1f
        mov [r14 + r12*8 + 0x28], rbx
        ret
    1:  push rax
        push r14
        push r12
        push 1
        call victory_sub_track_cell
        lea rsp, [rsp + 24]
        mov [rax], rbx
        pop rax
        ret

        .globl victory_sub_track_clear_first
    victory_sub_track_clear_first:
        pushfq
        cmp r12d, 5
        jae 1f
        mov qword ptr [r14 + r12*8], 0
        popfq
        ret
    1:  push rax
        push r14
        push r12
        push 0
        call victory_sub_track_cell
        lea rsp, [rsp + 24]
        mov qword ptr [rax], 0
        pop rax
        popfq
        ret
        ",
        cell = sym track_cell,
        view = sym shadow_view,
    );

    /// `frame_run_render_phases` as it was.
    static RUN_PHASES: AtomicUsize = AtomicUsize::new(0);

    /// In place of `frame_run_render_phases(list)`, whose first call makes the
    /// recording threads: before that call, the added threads' elements of the
    /// arrays marked so become copies of the build's last one (which no thread
    /// has had for its own yet), their wait semaphores are made, and the
    /// setters start to run for them too.
    extern "system" fn run_phases(list: usize, b: usize, c: usize, d: usize) -> u64 {
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| {
            let Some(live) = LIVE.get() else { return };
            let s = live.table;
            for (i, t) in s.tables.iter().enumerate() {
                if t.fill == Fill::Copy {
                    // SAFETY: elements of an array of ours, `stride` long each;
                    // no thread has an added element's index yet.
                    live.added_elements(i, |element, last| unsafe {
                        std::ptr::copy_nonoverlapping(last as *const u8, element as *mut u8, t.stride);
                        for &at in t.fix {
                            let pointer = (element + at) as *mut usize;
                            if let Some(inside) = pointer.read().checked_sub(last).filter(|&inside| inside < t.stride) {
                                pointer.write(element + inside);
                            }
                        }
                    });
                }
            }
            // SAFETY: the title's own maker of these semaphores, on its render
            // thread; the table of handles is ours, 16 long.
            let create: extern "system" fn(u32) -> usize = unsafe { std::mem::transmute(live.base + s.semaphore_create) };
            let mut made = 0;
            live.added_elements(s.wait_semaphores, |element, _| {
                // SAFETY: an element of an array of ours.
                unsafe { (element as *mut usize).write(create(0)) };
                made += 1;
            });
            replay::replay_for(live.added);
            say(
                &format!(
                    "the title starts its recording threads: {} added threads' elements made, {made} wait semaphores, setters run again for them from now on",
                    live.added.len()
                ),
                false,
            );
        });
        // SAFETY: the address the detour stored, of the function's moved start.
        let original: extern "system" fn(usize, usize, usize, usize) -> u64 = unsafe { std::mem::transmute(RUN_PHASES.load(Ordering::Acquire)) };
        original(list, b, c, d)
    }

    /// The function of `reset` as it was.
    static RESET: AtomicUsize = AtomicUsize::new(0);

    /// In place of the function that sets every element of an array to -1: the
    /// function, then the same for the added threads' elements.
    extern "system" fn reset(a: usize, b: usize, c: usize, d: usize) -> u64 {
        // SAFETY: the address the detour stored, of the function's moved start.
        let original: extern "system" fn(usize, usize, usize, usize) -> u64 = unsafe { std::mem::transmute(RESET.load(Ordering::Acquire)) };
        let result = original(a, b, c, d);
        if let Some(live) = LIVE.get() {
            let i = live.table.reset.1;
            let stride = live.table.tables[i].stride;
            // SAFETY: elements of an array of ours.
            live.added_elements(i, |element, _| unsafe { std::ptr::write_bytes(element as *mut u8, 0xFF, stride) });
        }
        result
    }

    /// The callee of each of the table's `built` calls, read from the image
    /// once their hashes held.
    static BUILT_CALLEES: OnceLock<Vec<usize>> = OnceLock::new();

    /// After call `k` of `built`, whose rcx was `first`: the same for each
    /// added thread's element, which lies as far behind the build's last as
    /// its index says.
    fn built(first: usize, k: usize) {
        let Some(live) = LIVE.get() else { return };
        let Some(&callee) = BUILT_CALLEES.get().and_then(|c| c.get(k)) else { return };
        let built = &live.table.built[k];
        let (count, _) = elements(built.by, 0);
        for &row in built.rows {
            let last = first.wrapping_add_signed(row);
            for (k, &index) in live.added.iter().enumerate() {
                let added = match built.into {
                    Some(table) => live.homes[table] + element(built.by, k, index) * built.stride,
                    None => last + (element(built.by, k, index) - (count - 1)) * built.stride,
                };
                // SAFETY: an element of an array of ours, or of an object the
                // title allocated as long as `grown` says; the function is the
                // one the title's call names, which takes the element only.
                unsafe {
                    match built.act {
                        Act::Call => {
                            let call: extern "system" fn(usize) -> usize = std::mem::transmute(callee);
                            call(added);
                        }
                        Act::Copy => std::ptr::copy_nonoverlapping(last as *const u8, added as *mut u8, built.stride),
                    }
                }
            }
        }
    }

    /// The functions that make and that refresh the slots' viewports, as they
    /// were.
    static VIEWPORTS_CREATE: AtomicUsize = AtomicUsize::new(0);
    static VIEWPORTS_REFRESH: AtomicUsize = AtomicUsize::new(0);

    /// The added threads' viewports of the table of seven: allocated if the
    /// build's last is and they are not, and its bytes.
    fn slot_viewports() {
        let Some(live) = LIVE.get() else { return };
        let v = &live.table.slot_viewports;
        let table = live.homes[v.table] as *mut usize;
        // SAFETY: the table of ours, as long as the highest index needs; the
        // title's allocator, on a thread of the title's.
        unsafe {
            let last = table.add(BUILT + 1).read();
            if last == 0 {
                return;
            }
            let allocate: extern "system" fn(usize) -> usize = std::mem::transmute(live.base + v.allocate);
            for &index in live.added {
                // A thread's slot, and the one after it.
                for entry in [index as usize + 1, index as usize + 2] {
                    let mut viewport = table.add(entry).read();
                    if viewport == 0 {
                        viewport = allocate(v.size);
                        if viewport == 0 {
                            continue;
                        }
                    }
                    std::ptr::copy_nonoverlapping(last as *const u8, viewport as *mut u8, v.size);
                    table.add(entry).write(viewport);
                }
            }
        }
    }

    extern "system" fn viewports_create(a: usize, b: usize, c: usize, d: usize) -> u64 {
        // SAFETY: the address the detour stored, of the function's moved start.
        let original: extern "system" fn(usize, usize, usize, usize) -> u64 = unsafe { std::mem::transmute(VIEWPORTS_CREATE.load(Ordering::Acquire)) };
        let result = original(a, b, c, d);
        slot_viewports();
        result
    }

    extern "system" fn viewports_refresh(a: usize, b: usize, c: usize, d: usize) -> u64 {
        // SAFETY: the address the detour stored, of the function's moved start.
        let original: extern "system" fn(usize, usize, usize, usize) -> u64 = unsafe { std::mem::transmute(VIEWPORTS_REFRESH.load(Ordering::Acquire)) };
        let result = original(a, b, c, d);
        slot_viewports();
        result
    }

    /// The particle manager's constructor as it was.
    static PARTICLES: AtomicUsize = AtomicUsize::new(0);

    /// In place of the particle manager's constructor: the constructor, then
    /// the arrays at the object's end filled as it fills the build's.
    extern "system" fn particles(this: usize, b: usize, c: usize, d: usize) -> usize {
        // SAFETY: the address the detour stored, of the function's moved start.
        let original: extern "system" fn(usize, usize, usize, usize) -> usize = unsafe { std::mem::transmute(PARTICLES.load(Ordering::Acquire)) };
        let result = original(this, b, c, d);
        if let Some(live) = LIVE.get() {
            for (at, bytes, fill) in particle_arrays(live.table).0 {
                // SAFETY: the object is allocated as long as these arrays need.
                unsafe { std::ptr::write_bytes((this + at) as *mut u8, fill, bytes) };
            }
        }
        result
    }

    /// The async queue's constructor, read from the image's call of it.
    static ASYNC_CONSTRUCTOR: AtomicUsize = AtomicUsize::new(0);

    /// In place of the call of the async queue's constructor: the call, then
    /// an event for every slot behind the build's six.
    extern "system" fn async_queue(this: usize, b: usize, c: usize, d: usize) -> usize {
        let Some(live) = LIVE.get() else { return 0 };
        let q = &live.table.async_queue;
        // SAFETY: the constructor the title's call names, and its own maker of
        // these events; the object is allocated as long as the events need.
        unsafe {
            let constructor: extern "system" fn(usize, usize, usize, usize) -> usize = std::mem::transmute(ASYNC_CONSTRUCTOR.load(Ordering::Acquire));
            let result = constructor(this, b, c, d);
            let create: extern "system" fn() -> usize = std::mem::transmute(live.base + q.event_create);
            for slot in BUILT + 1..(async_queue_size(live.table) - q.events_at) / 8 {
                ((this + q.events_at + slot * 8) as *mut usize).write(create());
            }
            result
        }
    }

    /// The bytes of every place of the table, read once each hash held: the
    /// check is done for all of them before anything is written.
    struct Checked {
        sites: std::collections::HashMap<usize, Vec<u8>>,
        calls: std::collections::HashMap<usize, [u8; 5]>,
    }

    impl Checked {
        fn site(&self, s: &Site) -> &[u8] {
            &self.sites[&s.at]
        }
        fn call(&self, c: &CallSite) -> [u8; 5] {
            self.calls[&c.at]
        }
    }

    /// Every rewritten place of `s`.
    fn all_sites(s: &Subrender) -> Vec<Site> {
        let mut all = vec![s.count, s.index_store, s.tag_index, s.async_compute, s.context_slots];
        all.extend(s.rank_bounds);
        all.extend(s.track_slots);
        all.extend(s.shadow_views);
        all.extend([s.async_queue.alloc, s.async_queue.free, s.particles.alloc, s.particles.free]);
        all.extend(s.grown.iter().map(|(site, _)| *site));
        all
    }

    /// Every call of `s` replaced.
    fn all_calls(s: &Subrender) -> Vec<CallSite> {
        let mut all = vec![s.track_made, s.async_queue.construct];
        all.extend(s.built.iter().map(|b| b.call));
        all
    }

    /// The bytes at every place of `s`, if every hash holds.
    ///
    /// # Safety
    /// The image of `size` bytes at `base` is mapped.
    unsafe fn check(s: &Subrender, base: usize, size: usize) -> Result<Checked, String> {
        let read = |at: usize, len: usize, hash: &str| -> Result<Vec<u8>, String> {
            if !at.checked_add(len).is_some_and(|end| end <= size) {
                return Err(format!("title+{at:#x} is outside the image"));
            }
            // SAFETY: inside the mapped image (checked just above).
            let there = unsafe { std::slice::from_raw_parts((base + at) as *const u8, len) };
            if blake3::hash(there).to_hex().as_str() != hash {
                return Err(format!("the bytes at title+{at:#x} are not the ones expected (another build, or a patch there)"));
            }
            Ok(there.to_vec())
        };
        let mut checked = Checked { sites: Default::default(), calls: Default::default() };
        for site in all_sites(s) {
            checked.sites.insert(site.at, read(site.at, site.len, site.hash)?);
        }
        for call in all_calls(s) {
            let bytes = read(call.at, 5, call.hash)?;
            if bytes[0] != 0xE8 {
                return Err(format!("title+{:#x} is no direct call", call.at));
            }
            checked.calls.insert(call.at, bytes.try_into().expect("five bytes"));
        }
        // The particle arrays' displacements: four bytes each, the build's
        // offset of the array in the object (a layout offset, not code bytes).
        for &(at, array) in s.particles.uses {
            let v = read(at, 4, blake3::hash(&(s.particles.arrays[array].0 as u32).to_le_bytes()).to_hex().as_str())
                .map_err(|_| format!("a particle array's offset at title+{at:#x} is not the build's"))?;
            checked.sites.insert(at, v);
        }
        Ok(checked)
    }

    /// [`check`] alone, for the test on the real executable.
    ///
    /// # Safety
    /// As [`check`].
    #[cfg(test)]
    pub(super) unsafe fn check_only(s: &Subrender, base: usize, size: usize) -> Result<(), String> {
        // SAFETY: by the caller.
        unsafe { check(s, base, size) }.map(|_| ())
    }

    /// The target of a direct call's five bytes at `at`.
    fn callee(base: usize, at: usize, bytes: [u8; 5]) -> usize {
        (base + at + 5).wrapping_add_signed(i32::from_le_bytes([bytes[1], bytes[2], bytes[3], bytes[4]]) as isize)
    }

    /// Gives the title in the image at `base` (`size` bytes, its executable's
    /// blake3 `hash`) the recording threads `VICTORY_RECORD_THREADS` asks
    /// for, if it is the build the table is for and every place holds what
    /// the table says. Returns the count the title runs with.
    ///
    /// # Safety
    /// The image stays mapped; no title code has run; no other code change
    /// of ours is placed yet (call this first).
    pub unsafe fn apply_asked(base: usize, size: usize, hash: &str) -> usize {
        let threads = match super::asked_of(std::env::var("VICTORY_RECORD_THREADS").ok().as_deref()) {
            Ok(None) => return BUILT,
            Ok(Some(n)) => n,
            Err(e) => {
                say(&format!("{e}; the title keeps its {BUILT}"), true);
                return BUILT;
            }
        };
        let fix = crate::range_allocator::asked_of(std::env::var("VICTORY_RANGE_ALLOCATOR_FIX").ok().as_deref());
        if !(fix.lock && fix.sentinel) {
            say(&format!("{threads} asked, but VICTORY_RANGE_ALLOCATOR_FIX is not on (more recording threads race in the title's range allocator); the title keeps its {BUILT}"), true);
            return BUILT;
        }
        // SAFETY: by the caller.
        match unsafe { install(base, size, hash, threads) } {
            Ok(line) => {
                say(&format!("{threads} (VICTORY_RECORD_THREADS; the build's {BUILT}): {line}; from TrustNo1/Darner 3fa26046ab after CNF 1c2a608"), false);
                threads
            }
            Err(e) => {
                say(&format!("{threads} asked: {e}; the title keeps its {BUILT}"), true);
                BUILT
            }
        }
    }

    /// # Safety
    /// As [`apply_asked`].
    unsafe fn install(base: usize, size: usize, hash: &str, threads: usize) -> Result<String, String> {
        let Some(s) = super::layout::for_build(hash) else {
            return Err("not the build the table is for".into());
        };
        if threads - BUILT > s.added.len().min(replay::MAX_ADDED) || threads > MOST {
            return Err(format!("{threads} is more than this build's table allows"));
        }
        let added = &s.added[..threads - BUILT];
        let Some(tls) = crate::tls::title_tls_index() else {
            return Err("the title's TLS index is not known".into());
        };
        // The range allocator's places must be patchable after us.
        // SAFETY: the mapped image.
        if !unsafe { crate::range_allocator::would_patch(base, size) } {
            return Err("the range allocator fix would not apply to this image".into());
        }
        let highest = *s.added.iter().max().unwrap_or(&0);

        // 0. Everything checked first: the places' hashes, every function a
        // detour goes into, the tables' references.
        // SAFETY: the mapped image.
        let checked = unsafe { check(s, base, size) }?;
        let ends = |starts: &[usize]| -> Result<Vec<(usize, usize)>, String> {
            let rvas: Vec<u32> = starts.iter().map(|&f| f as u32).collect();
            // SAFETY: the mapped image.
            unsafe { relocate::function_ends(base, &rvas) }
                .iter()
                .zip(starts)
                .map(|(end, &start)| end.map(|end| (base + start, base + end as usize)).ok_or(format!("title+{start:#x} is no function of the image")))
                .collect()
        };
        let detoured = [s.particles.constructor, s.slot_viewports.create, s.slot_viewports.refresh, s.reset.0, s.run_phases];
        let replays: Vec<usize> = s.replay.iter().map(|&(start, _)| start).collect();
        for (start, end) in ends(&detoured)?.into_iter().chain(ends(&replays)?) {
            // SAFETY: a whole function of the mapped image.
            if !unsafe { replay::can_detour(start, end) } {
                return Err(format!("title+{:#x} cannot take a detour", start - base));
            }
        }
        let moved: Vec<relocate::Moved> = s
            .tables
            .iter()
            .map(|t| relocate::Moved {
                rva: t.rva as u32,
                len: t.len as u32,
                room: room(t, highest) as u32,
                sites: t.sites,
                extra: t.extra,
                fields: t.fields,
            })
            .collect();

        // 1. The arrays (refused, with nothing changed, on any count that
        // differs).
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`; no title code has run and no hook is placed.
        let homes = unsafe { relocate::move_data(base, &moved) }.map_err(|e| format!("the title's arrays not moved: {e}"))?;
        let sites: u32 = s.tables.iter().map(|t| t.sites).sum();
        let live = LIVE.get_or_init(|| Live { table: s, base, homes, added });
        for (i, t) in s.tables.iter().enumerate() {
            if t.fill == Fill::Ones {
                // SAFETY: elements of an array of ours.
                live.added_elements(i, |element, _| unsafe { std::ptr::write_bytes(element as *mut u8, 0xFF, t.stride) });
            }
        }
        // SAFETY: as above.
        let replayed = unsafe { place(s, base, tls, threads, &checked, &ends) }?;
        Ok(format!(
            "{} arrays moved, {sites} instructions aimed at them; index bytes {added:?} for the added threads; {replayed} setters reach each; async compute off",
            s.tables.len()
        ))
    }

    /// Steps 3 to 5, the count last: with any of them missing the title keeps
    /// its five threads (the moved arrays alone change nothing it does).
    ///
    /// # Safety
    /// As [`apply_asked`]; `checked` was read from this image.
    unsafe fn place(
        s: &'static Subrender,
        base: usize,
        tls: u32,
        threads: usize,
        checked: &Checked,
        ends: &dyn Fn(&[usize]) -> Result<Vec<(usize, usize)>, String>,
    ) -> Result<usize, String> {
        // SAFETY (every call below): the table is for this exact image (its
        // hash), mapped at `base`; each place's hash held and each patch
        // compares the bytes it replaces with those read then; each detour
        // decodes the function it is placed in; no title code runs yet.
        let patch = |what: &str, site: &Site, new: &[u8]| unsafe {
            detour::patch(base + site.at, checked.site(site), new).map_err(|e| format!("{what} at title+{:#x} not patched: {e}", site.at))
        };
        let detour = |what: &str, rva: usize, hook: usize, original: &AtomicUsize| -> Result<(), String> {
            let (start, end) = ends(&[rva])?[0];
            unsafe { replay::detour_found(start, end, hook, original) }.map_err(|e| format!("{what} at title+{rva:#x} not placed: {e}"))
        };

        // 3. The setters.
        replay::replay_bytes(tls, s.flag_at, s.index_at);
        let dirty = LIVE.get().map_or(0, |live| live.homes[s.dirty_words]);
        replay::replay_dirty(std::array::from_fn(|row| dirty + s.tables[s.dirty_words].rows[row]));
        let starts: Vec<usize> = s.replay.iter().map(|&(start, _)| start).collect();
        let functions: Vec<(usize, usize, u32)> = ends(&starts)?.iter().zip(s.replay).map(|(&(start, end), &(_, dirty))| (start, end, dirty)).collect();
        let failed = unsafe { replay::replay_install(&functions) };
        if let Some((at, e)) = failed.first() {
            return Err(format!("{} of {} setters not detoured, the first at {at:#x}: {e}", failed.len(), s.replay.len()));
        }

        // 5. Arrays inside objects, and elements the title constructs.
        let p = &s.particles;
        let (arrays, size) = particle_arrays(s);
        patch("the particle manager's size", &p.alloc, &with_last(checked.site(&p.alloc), &(size as u32).to_le_bytes()))?;
        patch("the particle manager's size", &p.free, &with_last(checked.site(&p.free), &(size as u32).to_le_bytes()))?;
        detour("the particle manager's constructor", p.constructor, particles as *const () as usize, &PARTICLES)?;
        for &(at, array) in p.uses {
            let old = &checked.sites[&at];
            unsafe { detour::patch(base + at, old, &(arrays[array].0 as u32).to_le_bytes()) }
                .map_err(|e| format!("a particle array's offset at title+{at:#x} not patched: {e}"))?;
        }
        let q = &s.async_queue;
        let qsize = (async_queue_size(s) as u32).to_le_bytes();
        patch("the async queue's size", &q.alloc, &with_last(checked.site(&q.alloc), &qsize))?;
        patch("the async queue's size", &q.free, &with_last(checked.site(&q.free), &qsize))?;
        let construct = checked.call(&q.construct);
        ASYNC_CONSTRUCTOR.store(callee(base, q.construct.at, construct), Ordering::Release);
        unsafe { detour::call_site(base + q.construct.at, &construct, async_queue as *const () as usize) }
            .map_err(|e| format!("the async queue's constructor call not replaced: {e}"))?;
        let _ = BUILT_CALLEES.set(s.built.iter().map(|b| callee(base, b.call.at, checked.call(&b.call))).collect());
        for (k, b) in s.built.iter().enumerate() {
            unsafe { after::call_after(base + b.call.at, &checked.call(&b.call), built, k) }
                .map_err(|e| format!("the call at title+{:#x} not replaced: {e}", b.call.at))?;
        }
        for (site, size) in s.grown {
            patch("an object's size", site, &with_last(checked.site(site), &size.to_le_bytes()))?;
        }
        detour("the slot viewports' maker", s.slot_viewports.create, viewports_create as *const () as usize, &VIEWPORTS_CREATE)?;
        detour("the slot viewports' refresh", s.slot_viewports.refresh, viewports_refresh as *const () as usize, &VIEWPORTS_REFRESH)?;
        detour("the reset of an array", s.reset.0, reset as *const () as usize, &RESET)?;

        // 4. Counted or encoded by thread.
        let first = s.added[0];
        unsafe { detour::call_stub(base + s.tag_index.at, checked.site(&s.tag_index), &tag_stub(checked.site(&s.tag_index), first)) }
            .map_err(|e| format!("the waiter's tag at title+{:#x} not patched: {e}", s.tag_index.at))?;
        unsafe { detour::call_stub(base + s.index_store.at, checked.site(&s.index_store), &index_store_stub(checked.site(&s.index_store), first, s.index_at)) }
            .map_err(|e| format!("the index byte's store at title+{:#x} not patched: {e}", s.index_store.at))?;
        // Every rank the table of ours has an entry for; the title fills as
        // many as it has threads and the rest stay 0, which is what a rank
        // without an entry gets.
        for bound in &s.rank_bounds {
            patch("a rank bound", bound, &with_last(checked.site(bound), &[(BUILT + s.added.len() - 1) as u8]))?;
        }
        let routines: [unsafe extern "C" fn(); 6] = [
            victory_sub_track_load_first,
            victory_sub_track_store_first,
            victory_sub_track_clear_second,
            victory_sub_track_load_second,
            victory_sub_track_store_second,
            victory_sub_track_clear_first,
        ];
        for (site, routine) in s.track_slots.iter().zip(routines) {
            // `jmp [rip]` and the routine's address: the title's call of the
            // stub goes on into the routine, which returns to the title.
            let mut stub = vec![0xFF, 0x25, 0, 0, 0, 0];
            stub.extend((routine as usize as u64).to_le_bytes());
            unsafe { detour::call_stub(base + site.at, checked.site(site), &stub) }
                .map_err(|e| format!("a state record's slot at title+{:#x} not patched: {e}", site.at))?;
        }
        let views: [unsafe extern "C" fn(); 2] = [victory_sub_shadow_view_r12, victory_sub_shadow_view_r15];
        for (site, routine) in s.shadow_views.iter().zip(views) {
            let mut stub = vec![0xFF, 0x25, 0, 0, 0, 0];
            stub.extend((routine as usize as u64).to_le_bytes());
            unsafe { detour::call_stub(base + site.at, checked.site(site), &stub) }
                .map_err(|e| format!("a shadow map's view at title+{:#x} not patched: {e}", site.at))?;
        }
        unsafe { after::call_after(base + s.track_made.at, &checked.call(&s.track_made), track_made, 0) }
            .map_err(|e| format!("the state record's clearing at title+{:#x} not replaced: {e}", s.track_made.at))?;
        patch("the contexts' slot mask", &s.context_slots, &with_last(checked.site(&s.context_slots), &[((1u32 << threads) - 1) as u8]))?;
        detour("frame_run_render_phases", s.run_phases, run_phases as *const () as usize, &RUN_PHASES)?;
        patch("async compute's switch", &s.async_compute, &with_last(checked.site(&s.async_compute), &[0]))?;
        patch("the count", &s.count, &with_last(checked.site(&s.count), &(threads as u32).to_le_bytes()))?;
        Ok(s.replay.len())
    }
}

#[cfg(test)]
mod tests;
