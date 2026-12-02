//! Cold write-watched title memory sealed read-only, so that askings skip
//! it (`VICTORY_ASK_SEAL=1`; off by default).
//!
//! A submission's asking walks the page tables of every range its copies
//! refresh: 5 to 7 GB a frame over the frame's 22 submissions, ~0.73 us a
//! MB, to find some 1,400 written 4 KiB pages (2 Dec profile, submit clock:
//! "asking the write watch" 5.2 ms a frame with the asking spread). The
//! kernel's cost is the range walked, not the pages found, and most of that
//! memory is the same big heaps asked again by every submission while the
//! title writes a few of their pages.
//!
//! With the switch, title memory is cut into regions of [`REGION`] bytes and
//! a region the askings found unwritten for a while (cold, [`cold_frames`])
//! is made read-only by a thread of its own ([`seal_one`]): sealed. From
//! then on the first write to it faults into our handler ([`on_write`]),
//! which gives the region its write access back before the write is made
//! again, and counts the region hot for longer. An asking skips the pages of
//! a region sealed *clean*: one that a kernel asking walked whole after it
//! was made read-only, with no fault since.
//!
//! Why nothing is missed:
//!
//! - The kernel's write watch is left as it is: the sealing changes
//!   protections only (Windows keeps a page's written state across them,
//!   the test `protection_changes_keep_what_the_watch_saw`). Skipping a
//!   region only leaves out a kernel call that would have found nothing.
//! - A region is clean only after an asking walked all of it with the
//!   region read-only before the walk began and no fault in between: the
//!   state word read before the kernel call is the one swapped for clean
//!   after it ([`ask`]). Pages written before the region was read-only are
//!   found by that walk; pages written after it fault.
//! - A fault (or anything else that opens the region: our own writes through
//!   the kernel, [`unseal_range`]; memory freed, [`freed`]) changes the state
//!   word before the region is writable again, so no asking that read the
//!   word before can make it clean, and every asking after asks the kernel.
//! - The busy bit keeps the sealing thread's protection change and an
//!   opening apart: whoever finds it set waits for it to clear.
//!
//! What is left to trust (and why it is held to title memory the title was
//! given by `xmem`, [`allocated`]): that nothing makes a sealed region
//! writable behind our back (the title's own protection changes), and that
//! the kernel does not write into it on our behalf without being told
//! ([`super::kernel_writing`], [`super::writing`]). A clean region is asked
//! of the kernel again every [`verify_frames`] frames; one found written
//! without a fault is opened for good ([`MAX_LEVEL`]) and counted
//! ("written unseen" on the line).

use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, Ordering::*};
use std::sync::{Condvar, Mutex};

use super::PAGE;

/// The unit sealed: 2 MiB.
pub(super) const REGION: usize = 2 << 20;
/// Pages of 64 KiB ([`PAGE`]) in a region.
const PAGES: usize = REGION / PAGE;

// The state word of a region: its state, the busy bit, how many times it was
// opened (so that a word read before an opening never matches after it), and
// with [`CLEAN`] the frame it was made so.
const OPEN: u64 = 0;
const PENDING: u64 = 2;
const CLEAN: u64 = 3;
const SEALING: u64 = 1;
const STATE: u64 = 3;
const BUSY: u64 = 4;
const GEN_SHIFT: u32 = 3;
const GEN_MASK: u64 = (1 << 29) - 1;

fn state_of(w: u64) -> u64 {
    w & STATE
}

fn gen_of(w: u64) -> u64 {
    (w >> GEN_SHIFT) & GEN_MASK
}

fn stamp_of(w: u64) -> u32 {
    (w >> 32) as u32
}

fn word(state: u64, generation: u64, stamp: u32) -> u64 {
    state | (generation & GEN_MASK) << GEN_SHIFT | u64::from(stamp) << 32
}

// The heat word of a region: the frame it was last found written (or
// opened), its level ([`cold_frames`]), whether it waits to be sealed, and
// whether it lies whole in title memory `xmem` gave ([`allocated`]).
const LAST_MASK: u64 = u32::MAX as u64;
const LEVEL_SHIFT: u32 = 32;
const LEVEL_MASK: u64 = 0xff << LEVEL_SHIFT;
const QUEUED: u64 = 1 << 40;
const REGISTERED: u64 = 1 << 41;
/// The highest level: a region at it waits 8 << 6 = 512 frames cold.
const MAX_LEVEL: u64 = 6;

fn level_of(h: u64) -> u64 {
    (h & LEVEL_MASK) >> LEVEL_SHIFT
}

#[derive(Default)]
struct Slot {
    state: AtomicU64,
    heat: AtomicU64,
}

/// Slots of a piece: 32 GiB of address space.
const PIECE: usize = 1 << 14;
/// Pieces: 128 TiB, what a process has.
const TOP: usize = 1 << (47 - 21 - 14);

static TABLE: [AtomicPtr<Slot>; TOP] = [const { AtomicPtr::new(std::ptr::null_mut()) }; TOP];

/// The slot of `region`, if one was made.
fn slot(region: usize) -> Option<&'static Slot> {
    let piece = TABLE.get(region / PIECE)?.load(Acquire);
    // SAFETY: null, or a piece of `PIECE` slots made by `slot_make`, never freed.
    (!piece.is_null()).then(|| unsafe { &*piece.add(region % PIECE) })
}

/// The slot of `region`, made if there was none.
fn slot_make(region: usize) -> Option<&'static Slot> {
    let place = TABLE.get(region / PIECE)?;
    if place.load(Acquire).is_null() {
        let piece: Box<[Slot]> = (0..PIECE).map(|_| Slot::default()).collect();
        let piece = Box::into_raw(piece).cast::<Slot>();
        if place.compare_exchange(std::ptr::null_mut(), piece, AcqRel, Acquire).is_err() {
            // SAFETY: made just now as a boxed slice of `PIECE`, and another thread's is there.
            drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(piece, PIECE)) });
        }
    }
    slot(region)
}

/// Whether askings skip sealed regions and cold ones are sealed.
pub(super) fn on() -> bool {
    #[cfg(test)]
    {
        true
    }
    #[cfg(not(test))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            let on = crate::switch::on("VICTORY_ASK_SEAL");
            if on {
                tracing::info!("cold title memory sealed read-only, askings skip it (VICTORY_ASK_SEAL)");
            }
            on
        })
    }
}

/// Whether any region was ever sealed: the handler looks no further before.
static ANY: AtomicBool = AtomicBool::new(false);
/// Whether any title memory was ever registered ([`register`]).
static REGISTERED_ANY: AtomicBool = AtomicBool::new(false);

/// The frame now, as the words keep it.
fn now() -> u32 {
    crate::frame::current() as u32
}

/// Frames a region at `level` must have been found unwritten before it is
/// sealed: 8, doubled at each level (in tests: none).
fn cold_frames(level: u64) -> u32 {
    if cfg!(test) { 0 } else { 8 << level.min(MAX_LEVEL) }
}

#[cfg(test)]
static VERIFY_IN_TEST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);

/// Frames a clean region is skipped before it is asked of the kernel again.
fn verify_frames() -> u32 {
    #[cfg(test)]
    {
        VERIFY_IN_TEST.load(Relaxed)
    }
    #[cfg(not(test))]
    {
        32
    }
}

fn cold(h: u64, now: u32) -> bool {
    now.wrapping_sub((h & LAST_MASK) as u32) >= cold_frames(level_of(h))
}

/// Region `heat` found written (or opened) now; `up`: and its level raised by so much.
fn heated(heat: &AtomicU64, now: u32, up: u64) {
    let _ = heat.fetch_update(AcqRel, Acquire, |h| {
        let level = (level_of(h) + up).min(MAX_LEVEL);
        Some(h & !(LAST_MASK | LEVEL_MASK) | u64::from(now) | level << LEVEL_SHIFT)
    });
}

// The counts of the line, since the last.
const C_SKIPPED_PAGES: usize = 0;
const C_SKIPPED_ASKINGS: usize = 1;
const C_SEALED: usize = 2;
const C_CLEAN: usize = 3;
const C_FAULTS: usize = 4;
const C_OPENED: usize = 5;
const C_UNSEEN: usize = 6;
const C_REFUSED: usize = 7;
const C_SEAL_NS: usize = 8;
const C_FAULT_NS: usize = 9;
const C_VERIFIED: usize = 10;
static COUNTS: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];
/// Regions read-only by our hand now.
static SEALED_NOW: AtomicU64 = AtomicU64::new(0);

fn count(what: usize, n: u64) {
    COUNTS[what].fetch_add(n, Relaxed);
}

/// The kernel asking of `[first, last)` (64 KiB pages; [`super::kernel_written`]),
/// made by `ask` for the pages not in a clean region, and what that tells of
/// the regions it walked whole: those sealed made clean, cold ones sealed.
pub(super) fn ask(
    first: usize,
    last: usize,
    mut ask: impl FnMut(usize, usize) -> Option<Vec<(usize, u16)>>,
) -> Option<Vec<(usize, u16)>> {
    if first >= last {
        return ask(first, last);
    }
    let (r0, r1) = (first / PAGES, (last - 1) / PAGES + 1);
    // (An asking covers at most a GiB, `AHEAD_MAX`; one larger is asked as it is.)
    if r1 - r0 > 1 << 12 {
        return ask(first, last);
    }
    let now = now();
    let verify = verify_frames();
    // The words, read before the kernel is asked.
    let words: Vec<u64> = (r0..r1).map(|r| slot(r).map_or(OPEN, |s| s.state.load(Acquire))).collect();
    let skip = |i: usize| {
        let w = words[i];
        w & BUSY == 0 && state_of(w) == CLEAN && now.wrapping_sub(stamp_of(w)) < verify
    };
    let mut pages: Vec<(usize, u16)> = Vec::new();
    if !(0..words.len()).any(skip) {
        pages = ask(first, last)?;
    } else {
        let mut skipped = 0;
        let mut from: Option<usize> = None;
        for (i, r) in (r0..r1).enumerate() {
            let (a, b) = ((r * PAGES).max(first), ((r + 1) * PAGES).min(last));
            if skip(i) {
                skipped += b - a;
                if let Some(f) = from.take() {
                    pages.extend(ask(f, a)?);
                }
            } else {
                from.get_or_insert(a);
            }
        }
        if let Some(f) = from {
            pages.extend(ask(f, last)?);
        }
        count(C_SKIPPED_PAGES, skipped as u64);
        if skipped == last - first {
            count(C_SKIPPED_ASKINGS, 1);
        }
    }
    // What the walk tells of each region.
    let mut k = 0;
    for (i, r) in (r0..r1).enumerate() {
        if skip(i) {
            continue;
        }
        let (a, b) = (r * PAGES, (r + 1) * PAGES);
        while k < pages.len() && pages[k].0 < a {
            k += 1;
        }
        let found = k < pages.len() && pages[k].0 < b;
        let whole = a >= first && b <= last;
        if found && let Some(s) = slot_make(r) {
            heated(&s.heat, now, 0);
        }
        let w = words[i];
        if !whole || w & BUSY != 0 {
            continue;
        }
        let Some(s) = slot(r) else {
            continue;
        };
        match state_of(w) {
            PENDING => {
                if s.state.compare_exchange(w, word(CLEAN, gen_of(w), now), AcqRel, Acquire).is_ok() {
                    count(C_CLEAN, 1);
                }
            }
            CLEAN if found => {
                // Written with no fault while read-only (no fault since the
                // word was read): something writes it unseen. Opened for good.
                if s.state.load(Acquire) == w {
                    count(C_UNSEEN, 1);
                    heated(&s.heat, now, MAX_LEVEL);
                    open(r, s);
                    let n = COUNTS[C_UNSEEN].load(Relaxed);
                    if n <= 8 || n.is_power_of_two() {
                        tracing::warn!(at = format_args!("{:#x}", r * REGION), n, "a sealed region was written with no fault (VICTORY_ASK_SEAL)");
                    }
                }
            }
            CLEAN => {
                if s.state.compare_exchange(w, word(CLEAN, gen_of(w), now), AcqRel, Acquire).is_ok() {
                    count(C_VERIFIED, 1);
                    // Clean through a whole stretch: a little less long to wait next time.
                    let _ = s.heat.fetch_update(AcqRel, Acquire, |h| {
                        Some(h & !LEVEL_MASK | level_of(h).saturating_sub(1) << LEVEL_SHIFT)
                    });
                }
            }
            OPEN if !found => {
                let h = s.heat.load(Acquire);
                if h & REGISTERED != 0 && h & QUEUED == 0 && cold(h, now) && s.heat.fetch_or(QUEUED, AcqRel) & QUEUED == 0 {
                    nominate(r);
                }
            }
            _ => {}
        }
    }
    Some(pages)
}

/// Regions waiting to be sealed, and the sealing thread's wake-up.
static QUEUE: (Mutex<Vec<usize>>, Condvar) = (Mutex::new(Vec::new()), Condvar::new());

fn nominate(region: usize) {
    QUEUE.0.lock().unwrap_or_else(|e| e.into_inner()).push(region);
    QUEUE.1.notify_one();
    #[cfg(not(test))]
    {
        static STARTED: std::sync::Once = std::sync::Once::new();
        STARTED.call_once(|| {
            let _ = std::thread::Builder::new().name("victory-seal".into()).spawn(|| {
                loop {
                    let regions = {
                        let mut q = QUEUE.0.lock().unwrap_or_else(|e| e.into_inner());
                        while q.is_empty() {
                            q = QUEUE.1.wait(q).unwrap_or_else(|e| e.into_inner());
                        }
                        std::mem::take(&mut *q)
                    };
                    seal_all(regions);
                }
            });
        });
    }
}

/// Seals what waits (in tests, on the calling thread; no thread of its own).
#[cfg(test)]
pub(super) fn seal_waiting() -> usize {
    let regions = std::mem::take(&mut *QUEUE.0.lock().unwrap_or_else(|e| e.into_inner()));
    let n = regions.len();
    seal_all(regions);
    n
}

/// Held while a region is sealed and while what may be sealed changes
/// ([`allocated`], [`freed`], [`exclude`], kernel writes): none of those
/// comes between the look at a region and its protection change.
static CHANGING: Mutex<()> = Mutex::new(());

/// Ranges the kernel writes now ([`kernel_write_begin`]): not sealed meanwhile.
static KERNEL: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

fn seal_all(mut regions: Vec<usize>) {
    regions.sort_unstable();
    regions.dedup();
    // A run of title memory found committed, private and read-write: the
    // regions inside it need no look of their own.
    let mut run: (usize, usize) = (0, 0);
    for region in regions {
        let began = std::time::Instant::now();
        seal_one(region, &mut run);
        count(C_SEAL_NS, began.elapsed().as_nanos() as u64);
    }
}

/// Whether `[at, at + REGION)` is committed private read-write memory of one
/// run (`run` keeps the last run found so).
fn uniform(at: usize, run: &mut (usize, usize)) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery};
    if run.0 <= at && at + REGION <= run.1 {
        return true;
    }
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    if n == 0 || info.State != MEM_COMMIT || info.Type != MEM_PRIVATE || info.Protect != PAGE_READWRITE {
        return false;
    }
    let (from, to) = (info.BaseAddress as usize, (info.BaseAddress as usize).saturating_add(info.RegionSize));
    *run = (from, to);
    from <= at && at + REGION <= to
}

fn seal_one(region: usize, run: &mut (usize, usize)) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    let Some(s) = slot(region) else {
        return;
    };
    let _changing = CHANGING.lock().unwrap_or_else(|e| e.into_inner());
    let h = s.heat.fetch_and(!QUEUED, AcqRel);
    let now = now();
    if h & REGISTERED == 0 || !cold(h, now) {
        return;
    }
    let at = region * REGION;
    let (b0, b1) = (region * PAGES, (region + 1) * PAGES);
    let refused = |s: &Slot| {
        count(C_REFUSED, 1);
        heated(&s.heat, now, 2);
    };
    // Not memory the guards keep (views), nor pages our landings keep unreset,
    // nor what the kernel writes now.
    if super::PROTECTED.any(b0, b1)
        || super::VIEWS.any(b0, b1)
        || super::unreset::any_in(b0, b1)
        || KERNEL.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|&(a, b)| a < at + REGION && at < b)
    {
        refused(s);
        return;
    }
    if !uniform(at, run) {
        refused(s);
        return;
    }
    // (The handler first, and told to look: before anything is read-only.)
    super::install();
    ANY.store(true, SeqCst);
    let w = s.state.load(Acquire);
    if w & (STATE | BUSY) != OPEN || s.state.compare_exchange(w, word(SEALING, gen_of(w), 0) | BUSY, AcqRel, Acquire).is_err() {
        return;
    }
    let mut old = 0;
    // SAFETY: committed private memory of the title's, found so above; its
    // writes fault into our handler, which gives the access back.
    let done = unsafe { VirtualProtect(at as *const _, REGION, PAGE_READONLY, &mut old) } != 0;
    if done && old == PAGE_READWRITE {
        s.state.store(word(PENDING, gen_of(w), 0), Release);
        SEALED_NOW.fetch_add(1, Relaxed);
        count(C_SEALED, 1);
        return;
    }
    if done {
        let mut was = 0;
        // SAFETY: as above, the protection it had.
        unsafe { VirtualProtect(at as *const _, REGION, old, &mut was) };
    }
    s.state.store(word(OPEN, gen_of(w), 0), Release);
    refused(s);
}

/// Opens region `region` if it is sealed (its word swapped for an open one
/// before it is writable again); waits for a busy one. Whether it was busy
/// or sealed (so it is writable now, or as writable as it was before).
fn open(region: usize, s: &Slot) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    let mut waited = false;
    loop {
        let w = s.state.load(Acquire);
        if w & BUSY != 0 {
            waited = true;
            std::hint::spin_loop();
            std::thread::yield_now();
            continue;
        }
        if state_of(w) == OPEN {
            return waited;
        }
        let opened = word(OPEN, gen_of(w) + 1, 0);
        if s.state.compare_exchange(w, opened | BUSY, AcqRel, Acquire).is_err() {
            continue;
        }
        let mut old = 0;
        // SAFETY: a region we made read-only from read-write.
        let done = unsafe { VirtualProtect((region * REGION) as *const _, REGION, PAGE_READWRITE, &mut old) } != 0;
        s.state.store(opened, Release);
        SEALED_NOW.fetch_sub(1, Relaxed);
        if !done {
            tracing::error!(at = format_args!("{:#x}", region * REGION), "a sealed region could not be made writable again (VICTORY_ASK_SEAL)");
        }
        return true;
    }
}

/// From the handler: a write to `at` faulted. Whether it was a sealed region
/// of ours, now writable (the write is made again).
pub(super) fn on_write(at: usize) -> bool {
    if !ANY.load(Acquire) {
        return false;
    }
    let region = at / REGION;
    let Some(s) = slot(region) else {
        return false;
    };
    let began = std::time::Instant::now();
    let opened = open(region, s);
    if opened {
        heated(&s.heat, now(), 1);
        count(C_FAULTS, 1);
        count(C_FAULT_NS, began.elapsed().as_nanos() as u64);
    }
    opened
}

/// Opens the sealed regions under `[at, at + len)`, counted hot from now.
pub(super) fn unseal_range(at: usize, len: usize) {
    if !ANY.load(Acquire) || len == 0 {
        return;
    }
    let now = now();
    for region in at / REGION..at.saturating_add(len).div_ceil(REGION) {
        if let Some(s) = slot(region) {
            heated(&s.heat, now, 0);
            if open(region, s) {
                count(C_OPENED, 1);
            }
        }
    }
}

/// The kernel is about to write `[at, at + len)` on our behalf: opened, and
/// not sealed until [`kernel_write_end`].
pub(super) fn kernel_write_begin(at: usize, len: usize) {
    if !on() || len == 0 {
        return;
    }
    let _changing = CHANGING.lock().unwrap_or_else(|e| e.into_inner());
    KERNEL.lock().unwrap_or_else(|e| e.into_inner()).push((at, at.saturating_add(len)));
    unseal_range(at, len);
}

pub(super) fn kernel_write_end(at: usize, len: usize) {
    if !on() || len == 0 {
        return;
    }
    let mut k = KERNEL.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(i) = k.iter().position(|&r| r == (at, at.saturating_add(len))) {
        k.swap_remove(i);
    }
}

/// `xmem` gave the title `[at, at + len)`: the regions wholly inside it may
/// be sealed. (Only title memory: what the runtime allocates for itself is
/// never sealed, and the hooks of `xmem` tell when the title's goes.)
pub(super) fn allocated(at: usize, len: usize) {
    if cfg!(test) {
        return;
    }
    register(at, len);
}

pub(super) fn register(at: usize, len: usize) {
    if !on() || len == 0 {
        return;
    }
    let _changing = CHANGING.lock().unwrap_or_else(|e| e.into_inner());
    REGISTERED_ANY.store(true, Release);
    for region in at.div_ceil(REGION)..at.saturating_add(len) / REGION {
        if let Some(s) = slot_make(region) {
            s.heat.fetch_or(REGISTERED, AcqRel);
        }
    }
}

/// `[at, at + len)` is about to stop being title memory (freed, decommitted,
/// or `len` 0: the whole allocation at `at`), or is to be opened as a heap of
/// the card's (`crate::inplace`, where no protection may change): its regions
/// are opened and sealed no more.
pub(super) fn freed(at: usize, len: usize) {
    // (Nothing was ever registered: nothing can be sealed.)
    if !on() || !REGISTERED_ANY.load(Acquire) {
        return;
    }
    // (The whole allocation: asked of Windows, a region whose first part was
    // decommitted before may still be registered further on.)
    let len = if len != 0 { len } else { super::allocation_end(at, at).saturating_sub(at) };
    if len == 0 {
        return;
    }
    let _changing = CHANGING.lock().unwrap_or_else(|e| e.into_inner());
    for region in at / REGION..at.saturating_add(len).div_ceil(REGION) {
        if let Some(s) = slot(region) {
            s.heat.fetch_and(!REGISTERED, AcqRel);
            if open(region, s) {
                count(C_OPENED, 1);
            }
        }
    }
}

/// The frame line's: what the sealing did, per frame.
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let n: Vec<f64> = COUNTS.iter().map(|c| c.swap(0, Relaxed) as f64 / frames).collect();
    tracing::info!(
        "write watch, sealed title memory (VICTORY_ASK_SEAL): {} regions of 2 MiB read-only; per frame {:.0} MB not walked ({:.1} \
         askings skipped whole), {:.1} sealed ({:.2} ms), {:.1} made clean, {:.1} checked again, {:.1} opened by a write ({:.2} ms \
         in the handler), {:.1} by the runtime, {:.1} refused, {:.2} written unseen",
        SEALED_NOW.load(Relaxed),
        n[C_SKIPPED_PAGES] * PAGE as f64 / (1 << 20) as f64,
        n[C_SKIPPED_ASKINGS],
        n[C_SEALED],
        n[C_SEAL_NS] / 1e6,
        n[C_CLEAN],
        n[C_VERIFIED],
        n[C_FAULTS],
        n[C_FAULT_NS] / 1e6,
        n[C_OPENED],
        n[C_REFUSED],
        n[C_UNSEEN],
    );
}

#[cfg(test)]
mod tests {
    use super::super::{PAGE, writes};
    use super::*;
    use windows_sys::Win32::System::Memory::*;

    const MEM_WRITE_WATCH: u32 = 0x20_0000;
    /// The tests touch [`VERIFY_IN_TEST`] (global): one at a time.
    static ONE: Mutex<()> = Mutex::new(());

    /// A write-watched reservation of `regions` whole regions (and the
    /// slack to align them), registered; its aligned start.
    fn watched(regions: usize) -> (usize, usize) {
        // SAFETY: a reservation of our own, freed by the caller.
        let base = unsafe {
            VirtualAlloc(std::ptr::null(), (regions + 1) * REGION, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert!(base != 0);
        let at = base.next_multiple_of(REGION);
        register(at, regions * REGION);
        (base, at)
    }

    fn release(base: usize, at: usize, regions: usize) {
        freed(at, regions * REGION);
        // SAFETY: the reservation made by `watched`.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    fn state(region: usize) -> u64 {
        slot(region).map_or(OPEN, |s| state_of(s.state.load(Acquire)))
    }

    fn protection(at: usize) -> u32 {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer.
        unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        info.Protect
    }

    /// What sealing rests on: Windows keeps a page's written state across
    /// protection changes (made read-only and writable again, unwritten in
    /// between, the page is still reported), and a page written after it was
    /// reset and then made read-only is reported while read-only.
    #[test]
    fn protection_changes_keep_what_the_watch_saw() {
        const P: usize = 4096;
        // SAFETY: a reservation of our own, freed at the end.
        unsafe {
            let a = VirtualAlloc(std::ptr::null(), 16 * P, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as usize;
            assert!(a != 0);
            let mut found = [0usize; 16];
            let mut ask = |reset: bool| {
                let (mut n, mut g) = (16usize, 0u32);
                assert_eq!(GetWriteWatch(u32::from(reset), a as *const _, 16 * P, found.as_mut_ptr().cast(), &mut n, &mut g), 0);
                found[..n].to_vec()
            };
            ask(true);
            ((a + 3 * P) as *mut u8).write_volatile(1);
            let mut old = 0;
            VirtualProtect(a as *const _, 16 * P, PAGE_READONLY, &mut old);
            assert_eq!(ask(false), vec![a + 3 * P], "read-only, the write before is reported");
            VirtualProtect(a as *const _, 16 * P, PAGE_READWRITE, &mut old);
            assert_eq!(ask(true), vec![a + 3 * P], "writable again, still reported");
            VirtualProtect(a as *const _, 16 * P, PAGE_READONLY, &mut old);
            VirtualProtect(a as *const _, 16 * P, PAGE_READWRITE, &mut old);
            assert!(ask(true).is_empty(), "protection changes alone are no writes");
            ((a + 7 * P) as *mut u8).write_volatile(1);
            assert_eq!(ask(true), vec![a + 7 * P]);
            VirtualFree(a as *mut _, 0, MEM_RELEASE);
        }
    }

    /// A cold region is sealed, made clean by the next walk, then skipped; a
    /// write faults, opens it, and the next asking reports it.
    #[test]
    fn a_region_is_sealed_skipped_and_opened_by_a_write() {
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let (base, at) = watched(2);
        let (first, last) = (at / PAGE, at / PAGE + 2 * PAGES);
        let region = at / REGION;
        let skipped = |f: &dyn Fn()| {
            let before = COUNTS[C_SKIPPED_PAGES].load(Relaxed);
            f();
            COUNTS[C_SKIPPED_PAGES].load(Relaxed) - before
        };
        // Found nothing: queued and sealed.
        writes(at, at + 2 * REGION, false).expect("write-watched");
        assert!(seal_waiting() >= 1);
        assert_eq!(state(region), PENDING);
        assert_eq!(protection(at), PAGE_READONLY);
        // Walked once more: clean.
        writes(at, at + 2 * REGION, false).expect("write-watched");
        assert_eq!(state(region), CLEAN);
        assert_eq!(state(region + 1), CLEAN);
        // Skipped (the asking's range is held by `writes`; at least our pages are not walked).
        assert!(skipped(&|| drop(writes(at, at + 2 * REGION, false))) >= (last - first) as u64);
        // A write: the handler opens it, the asking after finds the page.
        // SAFETY: committed memory of ours.
        unsafe { ((at + REGION + 5 * PAGE + 8) as *mut u64).write_volatile(7) };
        assert_eq!(state(region + 1), OPEN);
        assert_eq!(protection(at + REGION), PAGE_READWRITE);
        assert_eq!(state(region), CLEAN, "the other region stays sealed");
        let (_, w) = writes(at, at + 2 * REGION, false).expect("write-watched");
        assert!(w.iter().any(|p| p.0 == at / PAGE + PAGES + 5), "the write is reported: {w:?}");
        release(base, at, 2);
        assert_eq!(state(region), OPEN);
    }

    /// A clean region asked again ([`verify_frames`]) that was written with no
    /// fault (made writable behind our back) is reported and opened for good.
    #[test]
    fn a_region_written_unseen_is_reported_when_checked_again() {
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let (base, at) = watched(1);
        let region = at / REGION;
        writes(at, at + REGION, false).expect("write-watched");
        seal_waiting();
        writes(at, at + REGION, false).expect("write-watched");
        assert_eq!(state(region), CLEAN);
        let mut old = 0;
        // SAFETY: our own memory.
        unsafe {
            VirtualProtect(at as *const _, REGION, PAGE_READWRITE, &mut old);
            ((at + 9 * PAGE) as *mut u64).write_volatile(1);
        }
        VERIFY_IN_TEST.store(0, Relaxed);
        let (_, w) = writes(at, at + REGION, false).expect("write-watched");
        VERIFY_IN_TEST.store(u32::MAX, Relaxed);
        assert!(w.iter().any(|p| p.0 == at / PAGE + 9), "{w:?}");
        assert_eq!(state(region), OPEN);
        assert_eq!(level_of(slot(region).unwrap().heat.load(Acquire)), MAX_LEVEL);
        release(base, at, 1);
    }

    /// The runtime's own writes through the kernel open what they write,
    /// and nothing is sealed while the kernel writes.
    #[test]
    fn kernel_writes_open_and_hold_off_sealing() {
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let (base, at) = watched(1);
        let region = at / REGION;
        writes(at, at + REGION, false).expect("write-watched");
        seal_waiting();
        assert_eq!(state(region), PENDING);
        kernel_write_begin(at + PAGE, 100);
        assert_eq!(state(region), OPEN);
        assert_eq!(protection(at), PAGE_READWRITE);
        // Cold again, but the kernel writes there: not sealed.
        writes(at, at + REGION, false).expect("write-watched");
        seal_waiting();
        assert_eq!(state(region), OPEN);
        kernel_write_end(at + PAGE, 100);
        release(base, at, 1);
    }

    /// Writers, askers of overlapping ranges, a thread sealing what is
    /// queued and the runtime opening ranges, all at once: whoever wrote a
    /// page before asking is told of that write.
    #[test]
    fn no_write_is_lost_with_regions_sealed_meanwhile() {
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        const REGIONS: usize = 4;
        const THREADS: usize = 6;
        let (base, at) = watched(REGIONS);
        let pages = REGIONS * PAGES;
        let stop = AtomicBool::new(false);
        let before = [C_SEALED, C_FAULTS, C_SKIPPED_PAGES, C_CLEAN].map(|c| COUNTS[c].load(Relaxed));
        std::thread::scope(|s| {
            s.spawn(|| {
                while !stop.load(Relaxed) {
                    seal_waiting();
                    std::thread::yield_now();
                }
            });
            s.spawn(|| {
                let mut n = 0usize;
                while !stop.load(Relaxed) {
                    n += 1;
                    if n.is_multiple_of(50) {
                        unseal_range(at + (n % REGIONS) * REGION + 3 * PAGE, 10);
                    }
                    std::thread::sleep(std::time::Duration::from_micros(200));
                }
            });
            let workers: Vec<_> = (0..THREADS)
                .map(|t| {
                    let stop = &stop;
                    s.spawn(move || {
                        let mut last = vec![0u64; pages];
                        let mut seed = t as u64 * 7919 + 11;
                        let mut next = |n: usize| {
                            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                            (seed >> 33) as usize % n
                        };
                        for round in 0..3000 {
                            // Mostly in the first region: the others stay cold and sealed.
                            let page = if round % 4 == 0 { next(pages) } else { next(PAGES) };
                            let from = page - next(page.min(40) + 1);
                            let to = page + 1 + next((pages - page).min(40));
                            let write = round % 3 != 2;
                            if write {
                                // SAFETY: committed memory of ours; what the racing writers leave does not matter.
                                unsafe { ((at + page * PAGE + t * 8) as *mut u64).write_volatile(round as u64) };
                            }
                            let (now, written) = writes(at + from * PAGE, at + to * PAGE, false).expect("write-watched");
                            if write {
                                let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                                assert!(number > last[page], "page {page}: {number} is not after {}", last[page]);
                            }
                            for l in &mut last[from..to] {
                                *l = now;
                            }
                        }
                        let _ = stop;
                    })
                })
                .collect();
            for w in workers {
                w.join().unwrap();
            }
            stop.store(true, Relaxed);
        });
        release(base, at, REGIONS);
        // It did seal, skip and open meanwhile (how much depends on timing).
        let [sealed, faults, skipped, _clean] = [C_SEALED, C_FAULTS, C_SKIPPED_PAGES, C_CLEAN].map(|c| COUNTS[c].load(Relaxed));
        assert!(sealed > before[0] && faults > before[1] && skipped > before[2]);
    }
}
