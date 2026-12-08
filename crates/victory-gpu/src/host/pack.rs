//! Small buffers of ours in the card's memory packed into shared ones
//! (`VICTORY_SMALL_PACK=1`; off by default).
//!
//! From zortos293/XSEmu 6434db9d and 574de6dd (zortos293, GPL-3.0-or-later,
//! after the relicence 4507577529; `VICTORY_SMALL_PACK` there too, on by
//! default there), adapted to this tree (the budgets made ahead,
//! `VICTORY_CLOSE_NO_COMMON`, the hashes' slot behind a lock), with a check
//! mode and a line of its own.
//!
//! Two kinds of buffer we make on the card hold a few hundred bytes each,
//! yet a committed buffer takes 64 KiB of the card's memory whatever its
//! width, and each is a `CreateCommittedResource` (a kernel call with the
//! residency and mapping waits of a new allocation) on the thread that
//! wants it: the hashes of a title buffer's card copy (16 bytes for each
//! 64 KiB piece, [`crate::shadow::card_hash_bytes`], made on the submitting
//! thread when a shader is first declared to write the copy) and a host
//! list's indirect-work budget in the card's memory (`HostList::card_budget`:
//! 20 bytes used of a 256-byte budget, made on a translating thread). XSEmu's
//! census counted 3,202 of the first (200 MB) and 980 of the second (61 MB)
//! in gameplay. With the switch each is a slot of a 2 MiB buffer of its kind
//! ([`SLAB`]), the slot the smallest power of two from 256 bytes up that
//! holds it ([`class_of`]). Hashes over 16 KiB (a copy of 64 MiB or more)
//! are a buffer of their own, as before, and so is anything when a shared
//! buffer cannot be made.
//!
//! Shaders reach both through their address in a root view, which for a
//! slot is the shared buffer's plus the slot's offset ([`Small::gpu`],
//! worked out once): the compare's and the clamps' root views take any
//! address, so their shaders are unchanged. The two copies that name the
//! budget's buffer take its offset ([`Small::offset`]). The UAV barriers
//! around both are global ones in this tree.
//!
//! # Why it is exact
//!
//! States. The hashes are never moved between states by a barrier of ours:
//! a compare's root view promotes their buffer from common and it decays
//! back when the call that ran it ends, so they share a buffer as they are.
//! A budget is moved by its own list: from common to the copy destination
//! (its zeroing), to unordered access (the clamps), to the copy source (its
//! notes) and back to common. Every list begins and ends with it in common:
//! a packed one goes back to common even with `VICTORY_CLOSE_NO_COMMON`
//! (which leaves a list's own budget to decay at the end of the call, fine
//! for a buffer no other list of the call names, not for a shared one).
//! Host lists run one after the other on the one drawing queue, so a list
//! that moves the shared buffer finds it where every other list left it, and
//! its own slot is all it writes. The two kinds never share a buffer, so no
//! budget's barrier names a buffer a compare has promoted.
//!
//! Lifetimes. A slot goes back when its owner goes, behind the submissions
//! running then ([`retire`], which keys it to the submissions begun and
//! queued and waits `bury_lag` more), and is taken again before a new buffer
//! is made, the first shared buffer's slots before the next one's so that
//! the later ones empty. A copy's hashes are named only by our own lists of
//! the submission that sends and compares it, which holds the copy until it
//! has landed; a budget only by its own host list, let go only once what was
//! recorded in it has run or was never sent. A shared buffer whose slots are
//! all back is let go once its kind and size keep [`SPARE`] empty ones
//! already. A slot taken again holds what its last owner left: the hashes
//! are written whole when a copy's are made (`whole`), before anything
//! compares them, and a list zeroes its budget before each recording's
//! first clamp.
//!
//! Bounds. A root view has no bounds, and past a slot lies another slot:
//! the compare writes 16 bytes at each piece's number, and the pieces of a
//! copy never pass `card_hash_bytes` of its card side
//! (`small_pack_hash_slot_holds_every_piece_of_its_copy` below); the clamp
//! writes the budget's first five words.
//!
//! `VICTORY_SMALL_PACK=2`, the check: every slot is followed, inside its
//! class, by a guard of [`LEAST`] bytes nobody is given (the data lies
//! against it, at the end of the slot), zero as the buffer was made. Once
//! a frame line the shared buffers are read back whole and every guard,
//! held or free, is looked at; a byte that is not zero is a write past a
//! slot, warned with its kind, size and place. Costs a wait for the queue
//! and 2 MiB read back a buffer: not for timed runs.
//!
//! `VICTORY_SMALL_PACK=0` set: off, with the line (buffers made a frame),
//! for the run to compare with.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Foundation::CloseHandle;

use super::*;

/// The smallest slot, the alignment of every slot, and the check's guard:
/// a root view of a raw buffer needs 4 bytes, and 256 keeps a slot from
/// sharing a line of the card's cache with another's.
pub(crate) const LEAST: u64 = 256;

/// The biggest slot: above it a buffer of its own wastes less than a
/// quarter of its 64 KiB.
pub(crate) const MOST: u64 = 16 << 10;

/// The bytes of one shared buffer.
pub(crate) const SLAB: u64 = 2 << 20;

/// The slot sizes, 256 bytes to 16 KiB.
const CLASSES: usize = (MOST.trailing_zeros() - LEAST.trailing_zeros() + 1) as usize;

/// The empty shared buffers each kind keeps for each slot size, so that a
/// copy or a list coming and going does not make and free one each time.
const SPARE: usize = 1;

/// The switch: -1 unset (off, no line), 0 off with the line, 1 on, 2 on
/// with the check.
fn mode() -> i8 {
    static MODE: OnceLock<i8> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = mode_of(std::env::var("VICTORY_SMALL_PACK").ok().as_deref());
        if mode > 0 {
            tracing::info!(
                "small buffers on the card are slots of shared 2 MiB buffers (VICTORY_SMALL_PACK={mode}{})",
                if mode == 2 { ": guards after the slots, looked at every frame line" } else { "" }
            );
        }
        mode
    })
}

/// [`mode`] of a setting.
fn mode_of(set: Option<&str>) -> i8 {
    match set.map(str::trim) {
        None => -1,
        Some("1") => 1,
        Some("2") => 2,
        Some(_) => 0,
    }
}

/// Whether small buffers on the card are slots of shared ones.
pub(crate) fn on() -> bool {
    mode() > 0
}

/// Whether slots carry a guard ([`mode`] 2).
fn guarded() -> bool {
    mode() == 2
}

/// The slot size that holds `bytes`, as its place in [`Slabs`]'s classes:
/// the smallest power of two from [`LEAST`] up. None above [`MOST`].
fn class_of(bytes: u64) -> Option<usize> {
    (bytes <= MOST).then(|| (bytes.max(LEAST).next_power_of_two().trailing_zeros() - LEAST.trailing_zeros()) as usize)
}

/// The bytes of a slot of `class`.
fn slot_of(class: usize) -> u64 {
    LEAST << class
}

/// Where in its slot of `class` the data of `bytes` begins: at the start,
/// or with the guard ([`guarded`]) against the guard, the slot's last
/// [`LEAST`] bytes.
fn data_at(class: usize, bytes: u64, guard: bool) -> u64 {
    if guard { slot_of(class) - LEAST - bytes.max(1).next_multiple_of(LEAST) } else { 0 }
}

/// A shared buffer: its free slots (taken from the end, the first slot
/// first) and how many are taken.
struct Slab<B> {
    buffer: B,
    free: Vec<u32>,
    held: u32,
}

/// The shared buffers of one kind, for each slot size; a buffer let go
/// leaves its place empty for the next one made, so that slots name their
/// buffer by its place.
struct Slabs<B> {
    classes: [Vec<Option<Slab<B>>>; CLASSES],
}

impl<B: Clone> Slabs<B> {
    const fn new() -> Self {
        Slabs {
            classes: [const { Vec::new() }; CLASSES],
        }
    }

    /// A free slot of `class` (the buffer's place, the slot's offset, the
    /// buffer), from the first buffer that has one, or from a buffer made
    /// with `make` if none has.
    fn take(&mut self, class: usize, make: impl FnOnce() -> Option<B>) -> Option<(u32, u64, B)> {
        let slot = slot_of(class);
        let slabs = &mut self.classes[class];
        let at = match slabs.iter().position(|s| s.as_ref().is_some_and(|s| !s.free.is_empty())) {
            Some(at) => at,
            None => {
                let slab = Slab {
                    buffer: make()?,
                    free: (0..(SLAB / slot) as u32).rev().collect(),
                    held: 0,
                };
                match slabs.iter().position(Option::is_none) {
                    Some(at) => {
                        slabs[at] = Some(slab);
                        at
                    }
                    None => {
                        slabs.push(Some(slab));
                        slabs.len() - 1
                    }
                }
            }
        };
        let slab = slabs[at].as_mut()?;
        let k = slab.free.pop()?;
        slab.held += 1;
        Some((at as u32, u64::from(k) * slot, slab.buffer.clone()))
    }

    /// The slot at `offset` of buffer `at` is free again; the buffer, if
    /// it is empty now and its class keeps [`SPARE`] empty ones besides,
    /// to be let go.
    fn give(&mut self, class: usize, at: u32, offset: u64) -> Option<B> {
        let slabs = &mut self.classes[class];
        let slab = slabs.get_mut(at as usize)?.as_mut()?;
        slab.free.push((offset / slot_of(class)) as u32);
        slab.held -= 1;
        if slab.held > 0 || slabs.iter().filter(|s| s.as_ref().is_some_and(|s| s.held == 0)).count() <= SPARE {
            return None;
        }
        let gone = slabs[at as usize].take().map(|s| s.buffer);
        while slabs.last().is_some_and(Option::is_none) {
            slabs.pop();
        }
        gone
    }

    /// Every buffer, with its class, and the slots held of all.
    fn all(&self) -> (Vec<(usize, B)>, u64) {
        let mut all = Vec::new();
        let mut held = 0;
        for (class, slabs) in self.classes.iter().enumerate() {
            for slab in slabs.iter().flatten() {
                all.push((class, slab.buffer.clone()));
                held += u64::from(slab.held);
            }
        }
        (all, held)
    }
}

/// What a packed buffer is for. The kinds never share a buffer (see the
/// module's notes on states).
#[derive(Clone, Copy)]
pub(crate) enum Kind {
    /// [`crate::shadow`]'s hashes of a card copy's pieces.
    Hashes,
    /// A host list's indirect-work budget in the card's memory.
    Budgets,
}

static HASHES: Mutex<Slabs<ID3D12Resource>> = Mutex::new(Slabs::new());
static BUDGETS: Mutex<Slabs<ID3D12Resource>> = Mutex::new(Slabs::new());

impl Kind {
    fn slabs(self) -> &'static Mutex<Slabs<ID3D12Resource>> {
        match self {
            Kind::Hashes => &HASHES,
            Kind::Budgets => &BUDGETS,
        }
    }

    /// The shared buffers' name, as the memory census lists them.
    fn name(self) -> &'static str {
        match self {
            Kind::Hashes => "packed small card buffers (hashes of title buffers' pieces)",
            Kind::Budgets => "packed small card buffers (indirect budgets)",
        }
    }

    fn index(self) -> usize {
        self as usize
    }
}

/// A small buffer in the card's memory: one of its own, or a slot of a
/// shared one.
pub(crate) enum Small {
    Own(ID3D12Resource),
    Packed(Slot),
}

impl Small {
    /// The buffer that holds it (for a slot, the shared one).
    pub(crate) fn buffer(&self) -> &ID3D12Resource {
        match self {
            Small::Own(buffer) => buffer,
            Small::Packed(slot) => &slot.buffer,
        }
    }

    /// Where in [`Small::buffer`] it lies.
    pub(crate) fn offset(&self) -> u64 {
        match self {
            Small::Own(_) => 0,
            Small::Packed(slot) => slot.offset + slot.data,
        }
    }

    /// Its GPU virtual address.
    pub(crate) fn gpu(&self) -> u64 {
        match self {
            // SAFETY: a live buffer.
            Small::Own(buffer) => unsafe { buffer.GetGPUVirtualAddress() },
            Small::Packed(slot) => slot.gpu,
        }
    }

    /// Whether it is a slot of a shared buffer.
    pub(crate) fn packed(&self) -> bool {
        matches!(self, Small::Packed(_))
    }
}

/// A slot of a shared buffer, given back when dropped, behind the
/// submissions running then.
pub(crate) struct Slot {
    buffer: ID3D12Resource,
    gpu: u64,
    /// The slot's place in the buffer, and where in it the data begins
    /// ([`data_at`]).
    offset: u64,
    data: u64,
    kind: Kind,
    class: u8,
    at: u32,
}

impl Drop for Slot {
    fn drop(&mut self) {
        retire(Free {
            kind: self.kind,
            class: self.class,
            at: self.at,
            offset: self.offset,
        });
    }
}

/// Gives a slot back when dropped ([`retire`] drops it once the submissions
/// that may still use it have finished).
struct Free {
    kind: Kind,
    class: u8,
    at: u32,
    offset: u64,
}

impl Drop for Free {
    fn drop(&mut self) {
        let gone = self.kind.slabs().lock().unwrap_or_else(|e| e.into_inner()).give(usize::from(self.class), self.at, self.offset);
        if gone.is_some() {
            STATS[STAT_LET_GO].fetch_add(1, Relaxed);
        }
        drop(gone);
    }
}

/// A slot of `bytes` (at most [`MOST`], less the guard with the check) of a
/// shared buffer of `kind`, if [`on`] and one can be had.
pub(crate) fn take(kind: Kind, bytes: u64) -> Option<Small> {
    if !on() {
        return None;
    }
    let guard = guarded();
    let class = class_of(if guard { bytes.max(1).next_multiple_of(LEAST) + LEAST } else { bytes })?;
    let host = host()?;
    let (at, offset, buffer) = kind.slabs().lock().unwrap_or_else(|e| e.into_inner()).take(class, || {
        let made = host.uav_buffer(SLAB)?;
        name(&made, || kind.name().into());
        STATS[STAT_MADE].fetch_add(1, Relaxed);
        Some(made)
    })?;
    STATS[kind.index()].fetch_add(1, Relaxed);
    let data = data_at(class, bytes, guard);
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() } + offset + data;
    Some(Small::Packed(Slot {
        buffer,
        gpu,
        offset,
        data,
        kind,
        class: class as u8,
        at,
    }))
}

/// Since the last line: slots taken for hashes and budgets (each a buffer
/// not made), shared buffers made and let go; the check's guards looked at
/// and found written.
static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
const STAT_MADE: usize = 2;
const STAT_LET_GO: usize = 3;
const STAT_GUARDS: usize = 4;
const STAT_WRITTEN: usize = 5;

/// The host's buffers made (`MADE`'s counts: upload, shared, the card's
/// own) at the last line.
static MADE_BEFORE: Mutex<[u64; 3]> = Mutex::new([0; 3]);

/// The frame-rate line: with the switch set (`0` included), the buffers
/// the host made a frame; on, the slots and shared buffers; with the
/// check, its guards.
pub(super) fn line(frames: f64) {
    if mode() < 0 {
        return;
    }
    let made_now = [0, 2, 4].map(|i| MADE[i].load(Relaxed));
    let made = {
        let mut before = MADE_BEFORE.lock().unwrap_or_else(|e| e.into_inner());
        let made = [0, 1, 2].map(|i| made_now[i].saturating_sub(before[i]) as f64 / frames);
        *before = made_now;
        made
    };
    if !on() {
        tracing::info!(
            "buffers the host made a frame (VICTORY_SMALL_PACK=0): {:.2} in the card's memory, {:.2} upload, {:.2} shared",
            made[2],
            made[0],
            made[1]
        );
        return;
    }
    if guarded() {
        check();
    }
    let [hashes, budgets, made_slabs, let_go, guards, written] = std::array::from_fn(|i| STATS[i].swap(0, Relaxed));
    let census = |kind: Kind| {
        let (all, held) = kind.slabs().lock().unwrap_or_else(|e| e.into_inner()).all();
        (all.len(), held)
    };
    let ((hash_slabs, hash_held), (budget_slabs, budget_held)) = (census(Kind::Hashes), census(Kind::Budgets));
    tracing::info!(
        "small card buffers packed (VICTORY_SMALL_PACK={}): {:.2} hash slots and {:.2} budget slots taken a frame (buffers not made); \
         {:.2} buffers made a frame in the card's memory ({:.2} upload, {:.2} shared); shared buffers: {hash_slabs} of hashes \
         ({hash_held} slots held), {budget_slabs} of budgets ({budget_held} held), {} MB, {made_slabs} made and {let_go} let go \
         since the last line{}",
        mode(),
        hashes as f64 / frames,
        budgets as f64 / frames,
        made[2],
        made[0],
        made[1],
        (hash_slabs + budget_slabs) as u64 * SLAB >> 20,
        if guarded() { format!("; check: {guards} guards looked at, {written} written past a slot") } else { String::new() },
    );
}

/// [`guarded`]: every shared buffer read back whole, after what the queue
/// holds, and every slot's guard looked at.
fn check() {
    let Some(host) = host() else {
        return;
    };
    let slabs: Vec<(Kind, usize, ID3D12Resource)> = [Kind::Hashes, Kind::Budgets]
        .into_iter()
        .flat_map(|kind| {
            let (all, _) = kind.slabs().lock().unwrap_or_else(|e| e.into_inner()).all();
            all.into_iter().map(move |(class, buffer)| (kind, class, buffer))
        })
        .collect();
    if slabs.is_empty() {
        return;
    }
    let Some(back) = host.read_back_buffer(SLAB * slabs.len() as u64) else {
        return;
    };
    // Each shared buffer is in the common state between calls (promoted
    // to a copy source by the copy, decayed after).
    let ran = run(host, |list| {
        for (n, (_, _, buffer)) in slabs.iter().enumerate() {
            // SAFETY: an open list; live buffers of `SLAB` bytes, the read
            // back `SLAB` times as many.
            unsafe { list.CopyBufferRegion(&back, n as u64 * SLAB, buffer, 0, SLAB) };
        }
    });
    if ran.is_none() {
        return;
    }
    let mut mapped = std::ptr::null_mut();
    let whole = D3D12_RANGE { Begin: 0, End: (SLAB * slabs.len() as u64) as usize };
    // SAFETY: a read back the card has finished writing.
    if unsafe { back.Map(0, Some(&whole), Some(&mut mapped)) }.is_err() || mapped.is_null() {
        return;
    }
    // SAFETY: mapped, of that many bytes, until unmapped below.
    let bytes = unsafe { std::slice::from_raw_parts(mapped.cast_const().cast::<u8>(), whole.End) };
    let (mut looked, mut written) = (0u64, 0u64);
    for (n, (kind, class, _)) in slabs.iter().enumerate() {
        let slab = &bytes[n * SLAB as usize..(n + 1) * SLAB as usize];
        for (k, guard) in guards(slab, *class) {
            looked += 1;
            if guard.iter().any(|&b| b != 0) {
                written += 1;
                tracing::warn!(
                    "small card buffers packed (VICTORY_SMALL_PACK=2): the guard after slot {k} of {} bytes of a shared buffer of {} \
                     is written: something wrote past a slot (first words {:08x?})",
                    slot_of(*class),
                    kind.name(),
                    &guard[..16].chunks(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect::<Vec<_>>(),
                );
            }
        }
    }
    // SAFETY: mapped above; nothing written.
    unsafe { back.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 })) };
    STATS[STAT_GUARDS].fetch_add(looked, Relaxed);
    STATS[STAT_WRITTEN].fetch_add(written, Relaxed);
}

/// The guards of a shared buffer's bytes with slots of `class`: each slot's
/// last [`LEAST`] bytes, with its number.
fn guards(slab: &[u8], class: usize) -> impl Iterator<Item = (usize, &[u8])> {
    let slot = slot_of(class) as usize;
    slab.chunks_exact(slot).enumerate().map(move |(k, s)| (k, &s[slot - LEAST as usize..]))
}

/// Sends `list` (recorded by `f`) on the host's queue and waits for it.
fn run(host: &Host, f: impl FnOnce(&ID3D12GraphicsCommandList)) -> Option<()> {
    let (allocator, list) = host.make_prelude()?;
    // SAFETY: objects of our own, waited for before they go.
    unsafe {
        allocator.Reset().ok()?;
        list.Reset(&allocator, None).ok()?;
        f(&list);
        list.Close().ok()?;
        let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
        let event = CreateEventW(None, false, false, None).ok()?;
        host.queue.ExecuteCommandLists(&[Some(list.cast().ok()?)]);
        let done = host.queue.Signal(&fence, 1).and_then(|()| fence.SetEventOnCompletion(1, event));
        if done.is_ok() {
            WaitForSingleObject(event, INFINITE);
        }
        let _ = CloseHandle(event);
        done.ok()
    }
}

#[cfg(test)]
mod tests {
    use super::{CLASSES, LEAST, MOST, SLAB, SPARE, Slabs, class_of, data_at, guards, mode_of, slot_of};

    #[test]
    fn small_pack_modes() {
        assert_eq!(mode_of(None), -1);
        assert_eq!(mode_of(Some("0")), 0);
        assert_eq!(mode_of(Some("1")), 1);
        assert_eq!(mode_of(Some(" 2 ")), 2);
        assert_eq!(mode_of(Some("on")), 0);
    }

    #[test]
    fn small_pack_classes_round_up_to_powers_of_two_from_256_bytes() {
        assert_eq!(CLASSES, 7);
        assert_eq!(class_of(0), Some(0));
        assert_eq!(class_of(48), Some(0));
        assert_eq!(class_of(LEAST), Some(0));
        assert_eq!(class_of(LEAST + 1), Some(1));
        assert_eq!(class_of(1024), Some(2));
        assert_eq!(class_of(MOST), Some(CLASSES - 1));
        assert_eq!(class_of(MOST + 1), None);
        // The hashes of a copy of 64 KiB (the smallest), 1 MiB and 64 MiB:
        // one slot of 256 bytes, of 512, and none (a buffer of its own).
        assert_eq!(class_of(crate::shadow::card_hash_bytes(64 << 10)), Some(0));
        assert_eq!(class_of(crate::shadow::card_hash_bytes(1 << 20)), Some(1));
        assert_eq!(class_of(crate::shadow::card_hash_bytes(64 << 20)), None);
        assert_eq!(class_of(crate::shadow::card_hash_bytes((64 << 20) - (64 << 10) * 2)), Some(CLASSES - 1));
        for class in 0..CLASSES {
            assert_eq!(class_of(slot_of(class)), Some(class));
            assert!(SLAB.is_multiple_of(slot_of(class)));
        }
    }

    #[test]
    fn small_pack_data_lies_against_the_guard_and_inside_the_slot() {
        for bytes in [1u64, 20, 255, 256, 257, 300, 4096, 8000, MOST - LEAST] {
            let class = class_of(bytes.next_multiple_of(LEAST) + LEAST).unwrap();
            let at = data_at(class, bytes, true);
            assert!(at.is_multiple_of(LEAST), "{bytes}");
            assert!(at + bytes <= slot_of(class) - LEAST, "{bytes}: data runs into the guard");
            assert_eq!(at + bytes.next_multiple_of(LEAST), slot_of(class) - LEAST, "{bytes}: a gap before the guard");
            assert_eq!(data_at(class, bytes, false), 0);
        }
    }

    #[test]
    fn small_pack_guards_are_each_slots_last_256_bytes() {
        let mut slab = vec![0u8; SLAB as usize];
        let class = 1;
        // Slot 3 written to its last data byte, slot 5 one byte past it.
        slab[3 * 512 + 255] = 1;
        slab[5 * 512 + 256] = 1;
        let written: Vec<usize> = guards(&slab, class).filter(|(_, g)| g.iter().any(|&b| b != 0)).map(|(k, _)| k).collect();
        assert_eq!(written, vec![5]);
        assert_eq!(guards(&slab, class).count(), (SLAB / 512) as usize);
    }

    #[test]
    fn small_pack_slots_are_aligned_and_disjoint_and_the_first_slot_goes_first() {
        let mut slabs = Slabs::<u32>::new();
        let mut made = 0;
        let class = class_of(1000).unwrap();
        let mut taken = Vec::new();
        for _ in 0..(SLAB / slot_of(class)) {
            let (at, offset, buffer) = slabs.take(class, || { made += 1; Some(made) }).unwrap();
            assert_eq!((at, buffer), (0, 1));
            assert!(offset.is_multiple_of(LEAST) && offset + slot_of(class) <= SLAB);
            taken.push(offset);
        }
        assert_eq!(made, 1);
        assert_eq!(taken[0], 0);
        let mut sorted = taken.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), taken.len());
        // Full: the next slot is of a second buffer.
        assert_eq!(slabs.take(class, || { made += 1; Some(made) }), Some((1, 0, 2)));
    }

    #[test]
    fn small_pack_slots_given_back_are_taken_again_before_a_new_buffer() {
        let mut slabs = Slabs::<u32>::new();
        let slots = SLAB / LEAST;
        for _ in 0..slots {
            slabs.take(0, || Some(7)).unwrap();
        }
        assert_eq!(slabs.give(0, 0, 5 * LEAST), None);
        assert_eq!(slabs.take(0, || panic!("a free slot was there")), Some((0, 5 * LEAST, 7)));
        // Each size has buffers of its own.
        assert_eq!(slabs.take(1, || Some(8)), Some((0, 0, 8)));
        // No buffer and none to be made: no slot.
        assert_eq!(slabs.take(2, || None), None);
    }

    #[test]
    fn small_pack_prefers_the_first_buffer_so_the_later_ones_empty() {
        let mut slabs = Slabs::<u32>::new();
        let class = CLASSES - 1;
        let per = SLAB / slot_of(class);
        let mut n = 0;
        for _ in 0..per * 2 {
            slabs.take(class, || { n += 1; Some(n) }).unwrap();
        }
        slabs.give(class, 0, 0);
        slabs.give(class, 1, 0);
        // The first buffer's slot goes first.
        assert_eq!(slabs.take(class, || None), Some((0, 0, 1)));
        assert_eq!(slabs.take(class, || None), Some((1, 0, 2)));
    }

    #[test]
    fn small_pack_lets_empty_buffers_go_beyond_the_spare_one() {
        assert_eq!(SPARE, 1);
        let mut slabs = Slabs::<u32>::new();
        let class = CLASSES - 1;
        let per = SLAB / slot_of(class);
        let mut n = 0;
        let mut held = Vec::new();
        for _ in 0..per * 3 {
            held.push(slabs.take(class, || { n += 1; Some(n) }).unwrap());
        }
        assert_eq!(n, 3);
        // Buffer 1 empties: the spare one, kept.
        for &(at, offset, _) in held.iter().filter(|h| h.0 == 1) {
            assert_eq!(slabs.give(class, at, offset), None);
        }
        // Buffer 2 empties too: one empty beyond the spare, let go.
        let mut gone = Vec::new();
        for &(at, offset, _) in held.iter().filter(|h| h.0 == 2) {
            gone.extend(slabs.give(class, at, offset));
        }
        assert_eq!(gone, vec![3]);
        // Buffer 0 empties: buffer 1 is still the spare, so 0 goes.
        let mut gone = Vec::new();
        for &(at, offset, _) in held.iter().filter(|h| h.0 == 0) {
            gone.extend(slabs.give(class, at, offset));
        }
        assert_eq!(gone, vec![1]);
        // The spare is used before anything is made; past it, a new buffer
        // takes the first empty place.
        for _ in 0..per {
            assert_eq!(slabs.take(class, || panic!("the spare had room")).map(|t| (t.0, t.2)), Some((1, 2)));
        }
        assert_eq!(slabs.take(class, || Some(9)), Some((0, 0, 9)));
        let (all, held) = slabs.all();
        assert_eq!(all.len(), 2);
        assert_eq!(held, per + 1);
    }
}
