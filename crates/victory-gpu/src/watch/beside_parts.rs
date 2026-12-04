//! A guarded block that only received the title's bytes put in beside its
//! guard (`crate::titlewrite`: `VICTORY_STORE_BESIDE`, `VICTORY_COPY_BESIDE`)
//! is told as written in the 4 KiB parts those bytes went to, not whole
//! (`VICTORY_BESIDE_PARTS=1`; `=check`: the same, and every put is checked to
//! change nothing outside the parts noted for it, bytes other writers changed
//! at the same time told apart, [`checked_put`]; off by default: whole, as
//! before).
//!
//! From Kiloutre/kilo-nvidia eb90b2bec4 (Kiloutre, `VICTORY_BESIDE_PARTS`);
//! the switch it serves was turned on there in 9943cc7174
//! (`VICTORY_STORE_BESIDE`: -3.65 ms a frame, copies 68.7 -> 57.7 MB a
//! frame on that box). Adapted to this tree: here only
//! [`super::put_beside`] sets a block's `BESIDE` bit, and a block open in 4
//! KiB parts by fine faults (`VICTORY_GUARD_FINE`, on) is told in its parts
//! written and those put beside it ([`super::fine_take`]), where it was told
//! whole as soon as anything was put beside it.
//!
//! Why: a store or a copy of the title's put in beside the guard leaves the
//! block read-only and clean, and we made each one, so we know where it
//! went. Told whole, every refresh of a copy holding the block took (and
//! sent up) its 64 KiB for a store of a few bytes: on the dev box of the
//! original ~75 refreshes a frame of guarded copies with a block not
//! published, ~440 KB each, two thirds of the bytes refreshes took.
//!
//! How, exactly:
//! - each put notes its parts ([`note`]) in a slot picked by a few bits of
//!   the block's number, tagged with the rest of it, after its bytes are in
//!   and before the block's `BESIDE` bit is set; a put whose slot another
//!   block holds, or whose parts are not known, marks the block lost
//!   ([`LOST`]): told whole;
//! - the asking that takes the `BESIDE` bit takes the notes right after
//!   ([`taken`]). Who takes the bit finds the parts of every put before it;
//!   parts of a put after it are taken too (more told, never less), and its
//!   bit, set again, finds an empty slot next time: whole;
//! - only a block that is clean (read-only whole since it was last taken:
//!   nothing but puts changed it) or open in parts with exact fine notes is
//!   told by parts; any other is told whole, as before.
//!
//! - the parts are a put's own exactly: a store of the title's is one
//!   instruction's bytes in one block, a copy's piece one block's, and both
//!   are written at our view as asked, no byte more ([`parts_of`] rounds
//!   out to 4 KiB, a piece across a 4 KiB edge has both parts). What the
//!   first check in the game (t81) counted outside them (0.08 a frame) was
//!   other writers at the same moment: the check read the whole block before
//!   and after the put, and another put, a landing of the card's bytes at
//!   our view, or the title writing a part open to it fell between. The
//!   check now holds each writer beside the guards ([`Writing`]) and the
//!   parts open to the title, and says apart what nothing explains.
//!
//! The notes are kept whatever the switch says (a few atomics a put, and
//! puts happen only with `VICTORY_STORE_BESIDE` / `VICTORY_COPY_BESIDE`), so
//! a switch flipped while the title runs (`VICTORY_AB`) never tells fewer
//! parts than were put.

use super::{BLOCK, Bits, KERNEL_PAGE, WHOLE};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed, Ordering::SeqCst};

/// 0 off, 1 on, 2 on and checked ([`checked_put`]).
fn mode() -> u8 {
    #[cfg(test)]
    if let Some(on) = BESIDE_PARTS_IN_TEST.get() {
        return u8::from(on);
    }
    static MODE: std::sync::OnceLock<Result<u8, u32>> = std::sync::OnceLock::new();
    let mode = MODE.get_or_init(|| {
        #[cfg(feature = "diagnostics")]
        if let Some(bit) = crate::ab::bit("VICTORY_BESIDE_PARTS") {
            return Err(bit);
        }
        let mode = match std::env::var("VICTORY_BESIDE_PARTS").as_deref().map(str::trim) {
            Ok("1") => 1,
            Ok("check") => 2,
            _ => 0,
        };
        if mode != 0 {
            tracing::info!(
                "a guarded block only put into beside its guard is told written in the 4 KiB parts put (VICTORY_BESIDE_PARTS={})",
                if mode == 2 { "check" } else { "1" }
            );
        }
        Ok(mode)
    });
    match *mode {
        Ok(mode) => mode,
        #[cfg(feature = "diagnostics")]
        Err(bit) => u8::from(crate::ab::on(bit)),
        #[cfg(not(feature = "diagnostics"))]
        Err(_) => 0,
    }
}

/// Whether blocks only put into beside their guards are told by their parts.
pub(super) fn on() -> bool {
    mode() != 0
}

#[cfg(test)]
thread_local! {
    /// [`on`] for this thread's askings, whatever the environment.
    pub(super) static BESIDE_PARTS_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// The 4 KiB parts put into a block beside its guard since an asking last
/// took its `BESIDE` bit: `block << 16 | parts`, in the slot of a few bits of
/// the block's number; 0: empty. A slot holds one block's parts until an
/// asking takes them.
static SLOTS: [AtomicU64; 1 << 14] = [const { AtomicU64::new(0) }; 1 << 14];

/// Blocks put into beside their guards whose parts are not all in
/// [`SLOTS`] (the slot was another block's, or the parts were not known):
/// told whole. Set before the block's `BESIDE` bit, taken after it.
static LOST: Bits = Bits::new();

/// The slot of `block` in [`SLOTS`]: by a hash of its number, not its low
/// bits. The views of one page often lie a multiple of 1 GiB apart (16,384
/// blocks), and a put is noted at every view of its page: by the low bits
/// they all fell in one slot, the second view found the first's there, and
/// the block was lost (told whole) at every view.
fn slot_index(block: usize) -> usize {
    ((block as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - SLOTS.len().trailing_zeros())) as usize
}

fn slot(block: usize) -> &'static AtomicU64 {
    &SLOTS[slot_index(block)]
}

/// Notes `parts` of `block` as put in beside its guard ([`SLOTS`], else
/// [`LOST`]). After the bytes are in, before its `BESIDE` bit is set.
pub(super) fn note(block: usize, parts: u16) {
    let slot = slot(block);
    let tag = (block as u64) << 16;
    let mut now = slot.load(SeqCst);
    loop {
        let next = if parts == WHOLE || parts == 0 || block >> 47 != 0 {
            None
        } else if now == 0 {
            Some(tag | u64::from(parts))
        } else if now & !0xffff == tag {
            Some(now | u64::from(parts))
        } else {
            // Another block's.
            None
        };
        let Some(next) = next else {
            LOST.set(block);
            return;
        };
        match slot.compare_exchange_weak(now, next, SeqCst, SeqCst) {
            Ok(_) => return,
            Err(was) => now = was,
        }
    }
}

/// Takes `block`'s parts out of its slot: 0 if it holds none of its.
fn take_slot(block: usize) -> u16 {
    let slot = slot(block);
    let tag = (block as u64) << 16;
    let mut now = slot.load(SeqCst);
    while now != 0 && now & !0xffff == tag {
        match slot.compare_exchange_weak(now, 0, SeqCst, SeqCst) {
            Ok(_) => return now as u16,
            Err(was) => now = was,
        }
    }
    0
}

/// The 4 KiB parts of a 64 KiB block that `[offset, offset + len)` (offsets
/// in the block) meets; [`WHOLE`] for one that reaches past it.
pub(crate) fn parts_of(offset: usize, len: usize) -> u16 {
    let end = offset.saturating_add(len.max(1));
    if end > BLOCK {
        return WHOLE;
    }
    let (first, last) = (offset / KERNEL_PAGE, end.div_ceil(KERNEL_PAGE));
    ((u32::MAX << first) & !(u32::MAX << last)) as u16
}

/// What an asking that just looked at `block`'s `BESIDE` bit (`took`: it
/// was set, and it took it) tells of what was put beside its guard: 0
/// nothing (the bit was not taken), [`WHOLE`] all of it (parts not known,
/// lost, or the switch off), else the parts put. The notes are taken
/// whatever the switch says; counted ([`TOLD`]).
pub(super) fn taken(block: usize, took: bool) -> u16 {
    if !took {
        return 0;
    }
    let lost = LOST.take(block);
    let parts = take_slot(block);
    if lost || parts == 0 || parts == WHOLE {
        count(LOST_WHOLE, 1);
        return WHOLE;
    }
    count(KNOWN, 1);
    count(KNOWN_BYTES, u64::from(parts.count_ones()) * KERNEL_PAGE as u64);
    if !on() {
        return WHOLE;
    }
    parts
}

/// What a clean block (read-only whole since it was last taken) whose bit
/// was looked at ([`taken`]: `beside`) is told as written: its parts put
/// with the switch on, else whole.
pub(super) fn told_clean(beside: u16) -> u16 {
    if beside == 0 || beside == WHOLE {
        return WHOLE;
    }
    count(CLEAN_PARTS, 1);
    beside
}

/// Counts a block open in parts told in its fine parts and those put beside
/// it ([`super::fine_take`]).
pub(super) fn told_fine() {
    count(FINE_PARTS, 1);
}

/// Since the last line: blocks taken with all their puts' parts known, the
/// bytes of those parts, blocks taken whose puts' parts were lost or not
/// known, clean blocks told by parts, blocks open in parts told by parts
/// with those put; `check`: puts checked, puts during which bytes changed
/// outside their parts, and of those ([`Outside`]): changed only in parts
/// another put or a landing beside the guards was writing at once, changed
/// (also) in parts open to the title's own writes, changed in a part
/// neither explains.
static TOLD: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
const KNOWN: usize = 0;
const KNOWN_BYTES: usize = 1;
const LOST_WHOLE: usize = 2;
const CLEAN_PARTS: usize = 3;
const FINE_PARTS: usize = 4;
const CHECKED: usize = 5;
const OUTSIDE: usize = 6;
const OUTSIDE_OTHERS: usize = 7;
const OUTSIDE_OPEN: usize = 8;
const OUTSIDE_UNEXPLAINED: usize = 9;

fn count(what: usize, n: u64) {
    TOLD[what].fetch_add(n, Relaxed);
}

/// Whether puts are checked (`VICTORY_BESIDE_PARTS=check`).
pub(crate) fn checking() -> bool {
    mode() == 2
}

/// The bytes being written beside the guards right now, by our view's block
/// (`page / BLOCK`, one view for all the views of a page,
/// `crate::inplace::beside`): how many writers, and the parts of all that
/// wrote since none was (a put, a landing). With
/// `VICTORY_BESIDE_PARTS=check` only.
static WRITING: std::sync::Mutex<Option<std::collections::HashMap<usize, (u32, u16)>>> = std::sync::Mutex::new(None);

fn writing_lock() -> std::sync::MutexGuard<'static, Option<std::collections::HashMap<usize, (u32, u16)>>> {
    WRITING.lock().unwrap_or_else(|e| e.into_inner())
}

/// Bytes being written beside the guards ([`WRITING`]) until dropped.
pub(crate) struct Writing(Vec<usize>);

impl Writing {
    /// `parts` of our view's block `key`, written from now on.
    fn one(key: usize, parts: u16) -> Self {
        let mut w = writing_lock();
        let e = w.get_or_insert_default().entry(key).or_insert((0, 0));
        e.0 += 1;
        e.1 |= parts;
        Self(vec![key])
    }

    /// `[at, at + len)` at our view, written from now on.
    fn range(at: usize, len: usize) -> Self {
        let mut keys = Vec::new();
        let mut w = writing_lock();
        let map = w.get_or_insert_default();
        let end = at.saturating_add(len.max(1));
        for key in at / BLOCK..end.div_ceil(BLOCK) {
            let from = at.max(key * BLOCK) - key * BLOCK;
            let to = end.min((key + 1) * BLOCK) - key * BLOCK;
            let e = map.entry(key).or_insert((0, 0));
            e.0 += 1;
            e.1 |= parts_of(from, to - from);
            keys.push(key);
        }
        Self(keys)
    }

    /// Of our view's block `key`: the parts of every writer since there was
    /// none (this one's among them, while it is held).
    fn parts(key: usize) -> u16 {
        writing_lock().as_ref().and_then(|w| w.get(&key)).map_or(0, |e| e.1)
    }
}

impl Drop for Writing {
    fn drop(&mut self) {
        let mut w = writing_lock();
        let Some(map) = w.as_mut() else {
            return;
        };
        for key in &self.0 {
            if let Some(e) = map.get_mut(key) {
                e.0 -= 1;
                if e.0 == 0 {
                    map.remove(key);
                }
            }
        }
    }
}

/// For the check (`VICTORY_BESIDE_PARTS=check`): bytes we write into title
/// memory at our own view `[at, at + len)` (`crate::inplace::beside`) other
/// than a put's, a landing of the card's bytes, held while they are
/// written: a put checked at once is not said to have changed them.
/// `None` (and nothing done) unless checking.
pub(crate) fn writing_beside(at: usize, len: usize) -> Option<Writing> {
    checking().then(|| Writing::range(at, len))
}

/// What a checked put found changed outside the parts noted for it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Outside {
    /// Nothing.
    Nothing,
    /// Only parts another writer beside the guards (a put, a landing) was
    /// writing at the same time ([`Writing`]).
    Others,
    /// Parts open to the title's own writes (a block open in 4 KiB parts by
    /// fine faults, or opened whole meanwhile), besides any of `Others`.
    Open,
    /// The first part neither explains: a put that wrote outside its parts,
    /// or a writer the check does not know of.
    Unexplained(usize),
}

/// Sorts the parts that differ from `before` to `after` outside `parts`
/// ([`Outside`]): `others`, the parts other writers beside the guards wrote
/// meanwhile; `open(part)`, whether a part is open to the title's writes.
pub(super) fn outside(before: &[u8], after: &[u8], parts: u16, others: u16, open: impl Fn(usize) -> bool) -> Outside {
    let mut found = Outside::Nothing;
    for p in (0..BLOCK / KERNEL_PAGE).filter(|p| parts & (1 << p) == 0) {
        let r = p * KERNEL_PAGE..(p + 1) * KERNEL_PAGE;
        if before[r.clone()] == after[r] {
            continue;
        }
        if others & (1 << p) != 0 {
            if found == Outside::Nothing {
                found = Outside::Others;
            }
        } else if open(p) {
            found = Outside::Open;
        } else {
            return Outside::Unexplained(p);
        }
    }
    found
}

/// Does `put`, the title's bytes for the block at our view `page` noted in
/// `parts`; with `VICTORY_BESIDE_PARTS=check` the block is read before and
/// after, and a byte changed outside `parts` is counted, and sorted by who
/// can have changed it ([`check`]); one nothing explains is said (once).
/// `open(part)`: whether a 4 KiB part of the block is open to the title's
/// writes now, at any of its addresses.
pub(super) fn checked_put(page: usize, parts: u16, open: impl Fn(usize) -> bool, put: impl FnOnce()) {
    if mode() != 2 || parts == WHOLE || parts == 0 {
        put();
        return;
    }
    // SAFETY: our own view of a guarded block's page, always readable
    // (`crate::inplace::beside_page`), and 64 KiB long.
    let found = unsafe { check(page, parts, open, put) };
    count(CHECKED, 1);
    let what = match found {
        Outside::Nothing => return,
        Outside::Others => OUTSIDE_OTHERS,
        Outside::Open => OUTSIDE_OPEN,
        Outside::Unexplained(part) => {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(
                    parts = format_args!("{parts:#06x}"),
                    part,
                    "a put beside a guard: bytes changed outside the parts noted for it, by no other writer beside the guards \
                     and in no part open to the title (VICTORY_BESIDE_PARTS=check)"
                );
            });
            OUTSIDE_UNEXPLAINED
        }
    };
    count(OUTSIDE, 1);
    count(what, 1);
}

/// The check of [`checked_put`]: `put` done between two reads of the block,
/// held as a writer beside the guards ([`Writing`]) from before the first
/// read until after the second; what changed outside `parts` sorted
/// ([`outside`]) by the parts every other writer held meanwhile.
///
/// A writer that wrote between the two reads held its parts from before its
/// bytes until after them; this one's held all along keeps the record of
/// its parts until this one reads it.
///
/// # Safety
/// `BLOCK` bytes can be read at `page`, and `put` writes there.
pub(super) unsafe fn check(page: usize, parts: u16, open: impl Fn(usize) -> bool, put: impl FnOnce()) -> Outside {
    let key = page / BLOCK;
    let writing = Writing::one(key, parts);
    // SAFETY: by the caller.
    let before = unsafe { std::slice::from_raw_parts(page as *const u8, BLOCK) }.to_vec();
    put();
    // SAFETY: by the caller.
    let after = unsafe { std::slice::from_raw_parts(page as *const u8, BLOCK) }.to_vec();
    let others = Writing::parts(key);
    drop(writing);
    outside(&before, &after, parts, others, open)
}

/// The frame line, once something was put beside a guard.
pub(crate) fn line(frames: f64) {
    if frames <= 0.0 {
        return;
    }
    let n: [f64; 10] = std::array::from_fn(|i| TOLD[i].swap(0, Relaxed) as f64 / frames);
    if n[KNOWN] + n[LOST_WHOLE] == 0.0 && mode() == 0 {
        return;
    }
    tracing::info!(
        "guarded blocks put into beside their guards, taken per frame: {:.0} with their parts known, in {:.2} MB of 4 KiB parts \
         ({:.2} MB whole), {:.0} whole (parts lost or not known); told by those parts: {:.0} clean, {:.0} open in parts \
         (VICTORY_BESIDE_PARTS={}); checked puts {:.0}, changing bytes outside their parts {:.2} (of them: only where other puts \
         or landings beside the guards wrote at once {:.2}, in parts open to the title {:.2}, not explained {:.2})",
        n[KNOWN],
        n[KNOWN_BYTES] / 1e6,
        n[KNOWN] * BLOCK as f64 / 1e6,
        n[LOST_WHOLE],
        n[CLEAN_PARTS],
        n[FINE_PARTS],
        ["0", "1", "check"][usize::from(mode())],
        n[CHECKED],
        n[OUTSIDE],
        n[OUTSIDE_OTHERS],
        n[OUTSIDE_OPEN],
        n[OUTSIDE_UNEXPLAINED],
    );
}

#[cfg(test)]
mod tests {
    use super::super::{Beside, PAGE, guard_parts, put_beside_parts, put_count, title_memory_remapped, writable};
    use super::*;

    /// [`on`] for this thread while it is held.
    struct On(Option<bool>);

    impl On {
        fn set(on: bool) -> Self {
            Self(BESIDE_PARTS_IN_TEST.replace(Some(on)))
        }
    }

    impl Drop for On {
        fn drop(&mut self) {
            BESIDE_PARTS_IN_TEST.set(self.0);
        }
    }

    #[test]
    fn parts_of_a_block() {
        assert_eq!(parts_of(0, 1), 1);
        assert_eq!(parts_of(4095, 2), 0b11);
        assert_eq!(parts_of(4096, 4096), 0b10);
        assert_eq!(parts_of(4096, 4097), 0b110);
        assert_eq!(parts_of(BLOCK - 1, 1), 0x8000);
        assert_eq!(parts_of(0, BLOCK), WHOLE);
        assert_eq!(parts_of(BLOCK - 1, 2), WHOLE);
        assert_eq!(parts_of(5, 0), 1);
    }

    /// The notes never tell fewer parts than were put: a block whose slot
    /// another holds is whole until an asking takes it, a bit not taken
    /// leaves the notes for the asking that takes it, and parts are told
    /// only with the switch on.
    #[test]
    fn the_notes_never_tell_fewer_parts_than_were_put() {
        // Blocks of no test's memory, two that share a slot.
        let x = 0x6abc_0005usize;
        let y = (x + 1..).find(|&y| slot_index(y) == slot_index(x)).expect("a block of the same slot");
        let _on = On::set(true);
        note(x, 0b1);
        note(y, 0b10);
        assert_eq!(taken(x, true), 0b1);
        assert_eq!(told_clean(taken(x, false)), WHOLE, "not taken: whole");
        // The slot is free again: y's next put is noted, but its first was not.
        note(y, 0b100);
        assert_eq!(taken(y, true), WHOLE);
        assert_eq!(taken(y, true), WHOLE, "nothing noted: whole");
        // Parts not known.
        note(x, 0b1000);
        note(x, WHOLE);
        assert_eq!(taken(x, true), WHOLE);
        // A bit not taken leaves its notes for the asking that takes it.
        note(x, 0b11);
        assert_eq!(taken(x, false), 0);
        note(x, 0b100);
        assert_eq!(taken(x, true), 0b111);
        assert_eq!(told_clean(0b111), 0b111);
        // Off: whole, and the notes are taken all the same.
        {
            let _off = On::set(false);
            note(x, 0b11);
            assert_eq!(taken(x, true), WHOLE);
        }
        assert_eq!(taken(x, true), WHOLE);
    }

    /// The views of a page 1 GiB apart (and any multiple of it) are noted in
    /// slots of their own, and keep their parts.
    #[test]
    fn views_a_gib_apart_keep_their_parts() {
        let _on = On::set(true);
        let x = 0x5a31_0007usize;
        let views: Vec<usize> = (0..4).map(|k| x + k * (1 << 30) / BLOCK).collect();
        assert!(views.windows(2).all(|w| slot_index(w[0]) != slot_index(w[1])));
        for &view in &views {
            note(view, 0b1010);
        }
        for &view in &views {
            assert_eq!(taken(view, true), 0b1010, "{view:#x}");
        }
    }

    /// A block of 64 KiB of plain memory, as our view of one: the memory,
    /// and the block's address in it (aligned as a view's block is).
    fn aligned_block() -> (Vec<u8>, usize) {
        let mut memory: Vec<u8> = (0..2 * BLOCK).map(|k| (k / 97) as u8).collect();
        let page = (memory.as_mut_ptr() as usize).next_multiple_of(BLOCK);
        (memory, page)
    }

    fn block() -> Vec<u8> {
        (0..BLOCK).map(|k| (k / 97) as u8).collect()
    }

    #[test]
    fn what_changed_outside_a_put_is_told_by_who_can_have_changed_it() {
        let before = block();
        let mut after = before.clone();
        assert_eq!(outside(&before, &after, 0b1, 0, |_| false), Outside::Nothing);
        // In the put's parts: nothing outside.
        after[100] ^= 1;
        after[KERNEL_PAGE + 5] ^= 1;
        assert_eq!(outside(&before, &after, 0b11, 0, |_| false), Outside::Nothing);
        // Outside, where another writer was: theirs.
        assert_eq!(outside(&before, &after, 0b1, 0b10, |_| false), Outside::Others);
        // Outside, in a part open to the title.
        assert_eq!(outside(&before, &after, 0b1, 0, |p| p == 1), Outside::Open);
        // Outside, and nothing explains it: the first such part.
        after[9 * KERNEL_PAGE] ^= 1;
        assert_eq!(outside(&before, &after, 0b1, 0b10, |_| false), Outside::Unexplained(9));
        assert_eq!(outside(&before, &after, 0b1, 0b10, |p| p == 9), Outside::Open);
        assert_eq!(outside(&before, &after, 0b1, 0, |p| p == 9), Outside::Unexplained(1));
    }

    /// The check of a put at our view: a put that wrote only its parts finds
    /// nothing; one that wrote past them is not explained; bytes another put
    /// or a landing wrote at the same time (each held as a writer beside the
    /// guards, as the runtime holds them) are theirs, however they interleave
    /// with the put's two reads; a writer that is not held is not explained.
    #[test]
    fn a_checked_put_tells_its_own_bytes_from_other_writers() {
        use std::sync::mpsc::channel;
        let (memory, page) = aligned_block();
        let write = move |at: usize, byte: u8| {
            // SAFETY: inside the block, the test's memory; the other threads
            // write other bytes (as the title's writers would).
            unsafe { ((page + at) as *mut u8).write_volatile(byte) }
        };
        // SAFETY (all `check`s): `BLOCK` bytes of the test's at `page`.
        let check = |parts: u16, put: &dyn Fn()| unsafe { check(page, parts, |_| false, put) };
        // Its own bytes only, across a 4 KiB edge.
        assert_eq!(check(parts_of(KERNEL_PAGE - 2, 4), &|| (0..4).for_each(|k| write(KERNEL_PAGE - 2 + k, 0xee))), Outside::Nothing);
        // Past its parts.
        assert_eq!(check(parts_of(0, 4), &|| write(3 * KERNEL_PAGE, 0x11)), Outside::Unexplained(3));
        std::thread::scope(|s| {
            let (go, went) = (channel::<bool>(), channel::<()>());
            let other = s.spawn(move || {
                // Another writer: a put of part 7 (held as one), a landing
                // over parts 9 and 10, or one not held (writing part 12).
                let mut round = 0u8;
                while let Ok(held) = go.1.recv() {
                    // (Bytes new each time.)
                    round += 1;
                    if held {
                        let landing = Writing::range(page + 9 * KERNEL_PAGE + 100, KERNEL_PAGE);
                        let put = Writing::one(page / BLOCK, 1 << 7);
                        write(7 * KERNEL_PAGE + 1, 0x70 ^ round);
                        write(10 * KERNEL_PAGE + 50, 0x90 ^ round);
                        drop((landing, put));
                    } else {
                        write(12 * KERNEL_PAGE, 0x10 ^ round);
                    }
                    went.0.send(()).unwrap();
                }
            });
            // Between the put's two reads.
            for held in [true, true, false] {
                let found = check(1 << 2, &|| {
                    write(2 * KERNEL_PAGE, 0x22 ^ u8::from(held));
                    go.0.send(held).unwrap();
                    went.1.recv().unwrap();
                });
                assert_eq!(found, if held { Outside::Others } else { Outside::Unexplained(12) }, "held {held}");
            }
            // Before the put's first read, still held: theirs too.
            let landing = Writing::range(page + 5 * KERNEL_PAGE, 8);
            write(5 * KERNEL_PAGE, 0x55);
            assert_eq!(check(1 << 2, &|| write(2 * KERNEL_PAGE, 0x23)), Outside::Nothing);
            assert_eq!(check(1 << 2, &|| write(5 * KERNEL_PAGE + 1, 0x56)), Outside::Others);
            drop(landing);
            drop(go.0);
            other.join().unwrap();
        });
        // Every writer let go: nothing is held for the block any more.
        assert_eq!(Writing::parts(page / BLOCK), 0);
        for key in [page / BLOCK, page / BLOCK + 1] {
            assert!(writing_lock().as_ref().is_none_or(|w| !w.contains_key(&key)), "no writer left");
        }
        drop(memory);
    }

    /// Many puts of several threads into one block at once, each its own
    /// part: none is said to change bytes outside its parts.
    #[test]
    fn puts_at_once_are_not_said_to_change_each_others_parts() {
        let (memory, page) = aligned_block();
        let found: Vec<Outside> = std::thread::scope(|s| {
            let threads: Vec<_> = (0..4usize)
                .map(|t| {
                    s.spawn(move || {
                        let mut found = Vec::new();
                        for round in 0..300usize {
                            let at = (t * 4 + round % 4) * KERNEL_PAGE + round % 4000;
                            // SAFETY: `BLOCK` bytes of the test's at `page`;
                            // each thread writes parts of its own.
                            found.push(unsafe {
                                check(page, parts_of(at, 8), |_| false, || {
                                    for k in 0..8 {
                                        ((page + at + k) as *mut u8).write_volatile(round as u8 ^ t as u8);
                                    }
                                })
                            });
                        }
                        found
                    })
                })
                .collect();
            threads.into_iter().flat_map(|t| t.join().unwrap()).collect()
        });
        assert!(found.iter().all(|f| matches!(f, Outside::Nothing | Outside::Others)), "{:?}", found.iter().find(|f| matches!(f, Outside::Open | Outside::Unexplained(_))));
        assert_eq!(Writing::parts(page / BLOCK), 0);
        drop(memory);
    }

    /// A pagefile section mapped twice, as the runtime tells of the title's.
    fn two_views(bytes: usize) -> (usize, usize, usize) {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, PAGE_READWRITE};
        // SAFETY: a fresh section mapped twice; the views keep it alive.
        unsafe {
            let section = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, bytes as u32, std::ptr::null());
            assert!(!section.is_null());
            let one = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            let two = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            assert!(one != 0 && two != 0);
            crate::title_memory_section(section as usize, bytes as u64, true);
            crate::inplace::title_memory_view(one, bytes, section as usize, 0);
            crate::inplace::title_memory_view(two, bytes, section as usize, 0);
            (section as usize, one, two)
        }
    }

    fn drop_views(section: usize, views: &[usize], bytes: usize) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
        for &view in views {
            title_memory_remapped(view, bytes);
            // SAFETY: a view `two_views` mapped.
            unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view as *mut _ }) };
        }
        crate::title_memory_section_gone(section);
        // SAFETY: the section's last reference.
        unsafe { CloseHandle(section as *mut std::ffi::c_void) };
    }

    fn next(seed: &mut u64) -> usize {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 11) as usize
    }

    /// The oracle. Blocks of view memory shown twice, guarded; random puts
    /// beside the guards (some across a 4 KiB edge), and now and then a
    /// write of the title's that faults (opens the block). Off, on, and
    /// flipped every 8 rounds: every asking tells, at both views, exactly
    /// the parts put into blocks nothing else wrote (on), or the whole
    /// block (off, and for blocks a fault opened); a copy refreshed through
    /// the real guards and journal (`Shadow::update`) is title memory, byte
    /// for byte, after every round.
    #[test]
    #[ignore = "global guards, faults and refreshes: disturbs the other watch tests when run beside them; run alone with --ignored"]
    fn beside_parts_tell_only_the_parts_put_and_the_copy_ends_as_title_memory() {
        const BLOCKS: usize = 4;
        const SIZE: usize = BLOCKS * BLOCK;
        let mut taken_bytes = [0usize; 3];
        for mode in 0..3 {
            let mut seed = 0x9e37_79b9_7f4a_7c15u64 ^ mode as u64;
            let (section, one, two) = two_views(SIZE);
            let mut side = vec![0u8; SIZE];
            let data = side.as_mut_ptr() as usize;
            let copy = crate::shadow::Shadow::unbacked(one as u64, side.as_mut_ptr(), SIZE as u64, false);
            // SAFETY: the view, readable whether guarded or not; the copy's bytes.
            let title = || unsafe { std::slice::from_raw_parts(one as *const u8, SIZE) }.to_vec();
            let held = || unsafe { std::slice::from_raw_parts(data as *const u8, SIZE) }.to_vec();
            for k in (0..SIZE).step_by(512) {
                // SAFETY: the view, not guarded yet.
                unsafe { ((one + k) as *mut u8).write((k / 512) as u8) };
            }
            copy.update(one, SIZE);
            copy.update(one, SIZE);
            assert!(held() == title(), "mode {mode}: the first copy");
            // Both views guarded.
            guard_parts(two, two + SIZE);
            guard_parts(two, two + SIZE);
            assert!(!writable(one) && !writable(two), "mode {mode}: the views are guarded");
            for round in 0..96 {
                let on = match mode {
                    0 => false,
                    1 => true,
                    _ => (round / 8) % 2 == 1,
                };
                let _on = On::set(on);
                let (mut parts, mut whole) = ([0u16; BLOCKS], [false; BLOCKS]);
                for _ in 0..1 + next(&mut seed) % 3 {
                    let b = next(&mut seed) % BLOCKS;
                    let len = 1 + next(&mut seed) % 48;
                    let off = if next(&mut seed).is_multiple_of(3) {
                        // Across an edge of 4 KiB.
                        (1 + next(&mut seed) % 15) * KERNEL_PAGE - 1 - next(&mut seed) % len.min(KERNEL_PAGE)
                    } else {
                        next(&mut seed) % (BLOCK - len)
                    }
                    .min(BLOCK - len);
                    let bytes: Vec<u8> = (0..len).map(|_| next(&mut seed) as u8).collect();
                    let at = one + b * BLOCK + off;
                    put_count(at / BLOCK).store(0, Relaxed);
                    let done = loop {
                        // SAFETY: inside the block, at our view of it.
                        let done = put_beside_parts(at / BLOCK, parts_of(off, len), 1, |delta| unsafe {
                            std::ptr::copy_nonoverlapping(bytes.as_ptr(), at.wrapping_add(delta) as *mut u8, len)
                        });
                        // (Other tests hold changes of mapping.)
                        if done != Beside::Cannot || writable(one + b * BLOCK) {
                            break done;
                        }
                    };
                    if done == Beside::Done {
                        // (The model's own sum of parts, not `parts_of`.)
                        for k in off / KERNEL_PAGE..=(off + len - 1) / KERNEL_PAGE {
                            parts[b] |= 1 << k;
                        }
                    } else {
                        // SAFETY: the view; a fault opens the block.
                        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, len) };
                        whole[b] = true;
                    }
                }
                if round % 7 == 3 {
                    // Put into, then opened by a fault elsewhere in it.
                    let b = next(&mut seed) % BLOCKS;
                    // SAFETY: the view; the fault's handler opens the block.
                    unsafe { ((one + b * BLOCK + BLOCK - 8) as *mut u8).write_volatile(round as u8 ^ 0x3c) };
                    whole[b] = true;
                }
                for (b, whole) in whole.iter_mut().enumerate() {
                    *whole |= writable(one + b * BLOCK);
                }
                // What the asking of the second view tells (the puts are told
                // at every view of the page).
                let told = guard_parts(two, two + SIZE).expect("view memory");
                let expect: Vec<(usize, u16)> = (0..BLOCKS)
                    .filter_map(|b| match (whole[b], parts[b]) {
                        (true, _) => Some((two / PAGE + b, WHOLE)),
                        (false, 0) => None,
                        (false, p) if on => Some((two / PAGE + b, p)),
                        _ => Some((two / PAGE + b, WHOLE)),
                    })
                    .collect();
                // (A block a fault opened may be told in the parts its fine
                // faults know: at least those, never fewer than were put.)
                for &(b, p) in &expect {
                    let got = told.iter().find(|t| t.0 == b).map(|t| t.1);
                    assert!(got.is_some_and(|g| g & p == p), "mode {mode} round {round} (on {on}): {b:#x} told {got:x?}, put {p:#x}");
                    // (Unless the two views' blocks share a slot: whole.)
                    if p != WHOLE && slot_index(one / PAGE + b) != slot_index(two / PAGE + b) {
                        assert_eq!(got, Some(p), "mode {mode} round {round} (on {on}): {b:#x}");
                    }
                }
                let copied = copy.update(one, SIZE);
                assert!(held() == title(), "mode {mode} round {round} (on {on}): the copy is not title memory");
                taken_bytes[mode] += copied;
            }
            drop(copy);
            drop_views(section, &[one, two], SIZE);
        }
        eprintln!(
            "beside parts oracle: copied off {} KB, on {} KB, flipping {} KB",
            taken_bytes[0] >> 10,
            taken_bytes[1] >> 10,
            taken_bytes[2] >> 10
        );
    }
}
