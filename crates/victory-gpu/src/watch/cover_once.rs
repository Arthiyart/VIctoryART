//! The covers of guarded blocks ([`super::cover`]: every other view of their
//! pages made read-only, or the block is not clean) and the guards' lock
//! around them: counts and switches.
//!
//! - Counts, always on, on renderer port #6's line ([`text`]): covers of
//!   guarded blocks that are not clean tried by askings, those that failed,
//!   the milliseconds they took under the guards' lock; tries left out
//!   ([`cover_once`]); blocks of pages shown in very many views kept not
//!   clean ([`many_views_clean`]); protections cut in chunks
//!   ([`guard_chunks`]); blocks a kernel read opened after the lock
//!   ([`kernel_open_late`]).
//! - Blocks of pages shown in more than [`super::MANY_VIEWS`] views are never
//!   clean (a correctness fix, on; from lobomfz/VIctory-xmem 009e892,
//!   Luxuride).
//! - `VICTORY_GUARD_COVER_ONCE=1`: a failed cover tried once a frame at most
//!   (from TrustNo1/Darner fork BeornBlackclaw/Darner 1fe43f00, Xebeth,
//!   `DARNER_GUARD_COVER_ONCE`).
//! - `VICTORY_GUARD_CHUNKS=1`: protections with the lock shared claim 32
//!   blocks at a time, the look at the holes takes the lock shared (from
//!   lobomfz/VIctory-xmem f768c44, Not4Eric).
//! - `VICTORY_KERNEL_OPEN_LATE=1`: a kernel read's own blocks are made
//!   writable after the guards' lock (from BeornBlackclaw/Darner 2e05bc4a,
//!   Xebeth, `DARNER_KERNEL_OPEN_LATE`).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Since the last line: covers tried by askings of blocks not clean, of them
/// failed, their nanoseconds; tries left out by [`cover_once`]; blocks of
/// pages shown in very many views kept not clean; protections cut in chunks
/// ([`guard_chunks`]); blocks opened after the lock ([`kernel_open_late`]).
static COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
const TRIED: usize = 0;
const FAILED: usize = 1;
const NS: usize = 2;
const SKIPPED: usize = 3;
const MANY: usize = 4;
const CHUNKS: usize = 5;
const LATE: usize = 6;

/// An asking's cover of a block that is not clean: whether it covered, how
/// long it took (all of it under the guards' lock); and, with
/// [`cover_once`], a failure noted for the frame.
pub(super) fn tried(block: usize, covered: bool, took: std::time::Duration) {
    COUNTS[TRIED].fetch_add(1, Relaxed);
    COUNTS[NS].fetch_add(took.as_nanos() as u64, Relaxed);
    if !covered {
        COUNTS[FAILED].fetch_add(1, Relaxed);
    }
    if cover_once() {
        let slot = &FAILED_AT[slot(block)];
        let mark = mark(block, frame());
        if covered {
            let _ = slot.compare_exchange(mark, 0, Relaxed, Relaxed);
        } else {
            slot.store(mark, Relaxed);
        }
    }
}

/// Whether an asking leaves out the cover of `block` (not clean): with
/// [`cover_once`], one failed in this frame already. Counted.
pub(super) fn skip(block: usize) -> bool {
    if !cover_once() || FAILED_AT[slot(block)].load(Relaxed) != mark(block, frame()) {
        return false;
    }
    COUNTS[SKIPPED].fetch_add(1, Relaxed);
    true
}

/// `n` blocks of pages shown in very many views kept not clean by a cover.
pub(super) fn many(n: u64) {
    COUNTS[MANY].fetch_add(n, Relaxed);
}

/// A protection with the lock shared cut in `n` chunks ([`guard_chunks`]).
pub(super) fn chunks(n: u64) {
    COUNTS[CHUNKS].fetch_add(n, Relaxed);
}

/// `n` blocks of a kernel read opened after the lock ([`kernel_open_late`]).
pub(super) fn late(n: u64) {
    COUNTS[LATE].fetch_add(n, Relaxed);
}

/// The counts, per frame over `frames`, for renderer port #6's line.
pub(super) fn text(frames: f64) -> String {
    let n: [f64; 7] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed) as f64 / frames.max(1e-9));
    format!(
        "; askings' covers of guarded blocks not clean {:.1} tried, {:.1} failed, {:.2} ms under the guards' lock, {:.1} left out \
         (VICTORY_GUARD_COVER_ONCE={}); blocks of pages in more than {} views kept not clean {:.1}{}; protections cut in chunks {:.1} \
         (VICTORY_GUARD_CHUNKS={}); kernel reads' blocks opened after the lock {:.1} (VICTORY_KERNEL_OPEN_LATE={})",
        n[TRIED],
        n[FAILED],
        n[NS] / 1e6,
        n[SKIPPED],
        u8::from(cover_once()),
        super::MANY_VIEWS,
        n[MANY],
        if many_views_clean() { " (VICTORY_MANY_VIEWS_CLEAN=1: told clean, as before)" } else { "" },
        n[CHUNKS],
        u8::from(guard_chunks()),
        n[LATE],
        u8::from(kernel_open_late()),
    )
}

/// [`cover_once`]'s failed covers: a slot per block number's hash holding
/// the block and the frame of its last failed try ([`mark`]). Lossy and lock
/// free (an asking holds the guards' lock shared): a block that lost its slot
/// to another is tried again, as without the switch; one is never taken for
/// another (the whole block number is kept).
static FAILED_AT: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];
const SLOTS: usize = 1 << 12;

fn slot(block: usize) -> usize {
    ((block as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - SLOTS.trailing_zeros())) as usize
}

/// `block` (a 64 KiB block's number, under 2^31 in a process's 128 TiB) and
/// the low 32 bits of `frame`, never 0.
fn mark(block: usize, frame: u64) -> u64 {
    1 << 63 | (block as u64 & 0x7fff_ffff) << 32 | (frame & 0xffff_ffff)
}

#[cfg(test)]
thread_local! {
    /// [`cover_once`], [`guard_chunks`], [`kernel_open_late`] and
    /// [`frame`] for this thread's tests (None: as set).
    pub(super) static COVER_ONCE_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    pub(super) static CHUNKS_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    pub(super) static LATE_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    pub(super) static FRAME_IN_TEST: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

fn frame() -> u64 {
    #[cfg(test)]
    if let Some(frame) = FRAME_IN_TEST.get() {
        return frame;
    }
    crate::frame::current()
}

/// Whether a guarded block that is not clean has its other views tried once
/// a frame at most while they cannot all be made read-only, not at every
/// asking (`VICTORY_GUARD_COVER_ONCE=1`; off unless asked for). From
/// TrustNo1/Darner, BeornBlackclaw/Darner 1fe43f00 (Xebeth,
/// `DARNER_GUARD_COVER_ONCE`).
///
/// Such a block (another view of its page written by the kernel, changed by
/// the runtime, resting, or not ours) is told as written at every asking, and
/// each asking tried its cover again: the other views looked up and their
/// protection changed under the guards' lock. Their numbers: 11-62 ms a frame
/// of such tries, 250-1000 askings a frame (RTX 4070 Ti Super). Ours are
/// counted on renderer port #6's line ([`text`]) whether this is on or not.
///
/// Exact: a try left out leaves the block as a failed try leaves it, not
/// clean (told as written at every asking, the parts fine faults knew made
/// unknown so it is told whole), so nothing is copied less; only a cover that
/// would have succeeded later in the frame is put off to the next frame, the
/// block copied meanwhile.
pub(crate) fn cover_once() -> bool {
    #[cfg(test)]
    if let Some(on) = COVER_ONCE_IN_TEST.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_GUARD_COVER_ONCE");
        if on {
            tracing::info!("guarded blocks not clean have their other views tried once a frame at most (VICTORY_GUARD_COVER_ONCE=1)");
        }
        on
    })
}

/// Whether blocks of pages shown in more than [`super::MANY_VIEWS`] views
/// may be told clean, as before (`VICTORY_MANY_VIEWS_CLEAN=1`, not exact; to
/// measure what the fix costs). By default they never are: from
/// lobomfz/VIctory-xmem 009e892 (Luxuride, "never tell a many-views block
/// clean").
///
/// Why: [`super::cover`] makes the other views of a guarded block's page
/// read-only through [`super::elsewhere`], which leaves out pages shown in
/// very many views (what the title shows where it has nothing). For those it
/// found nothing to do and said all covered, so the block was noted clean
/// although a write through another view of its page raises no fault: the
/// asking told it unwritten and the card kept the bytes from before.
pub(crate) fn many_views_clean() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_MANY_VIEWS_CLEAN");
        if on {
            tracing::warn!("blocks of pages shown in very many views are told clean though their other views are not guarded (VICTORY_MANY_VIEWS_CLEAN=1, not exact)");
        } else {
            tracing::info!("blocks of pages shown in more than {} views are never told clean (lobomfz/VIctory-xmem 009e892)", super::MANY_VIEWS);
        }
        on
    })
}

/// Whether the guards' lock is held lighter (`VICTORY_GUARD_CHUNKS=1`; off
/// unless asked for). From lobomfz/VIctory-xmem f768c44 (Not4Eric):
/// - a run guarded with the lock shared ([`super::protect_claimed`]) claims
///   and protects [`CHUNK`] blocks at a time and lets their claims go before
///   the next, so a title's write fault on one waits for a chunk, not for a
///   run of megabytes;
/// - the once-a-frame look at the known holes ([`super::look_at_holes`])
///   takes the lock shared for its first look (bits only read).
///
/// (Their third part, lazy pages made before the lock, is of code we do not
/// have.) Exact: the same blocks are guarded after the same checks; a chunk's
/// claims are let go only once its blocks and their other views are done.
pub(crate) fn guard_chunks() -> bool {
    #[cfg(test)]
    if let Some(on) = CHUNKS_IN_TEST.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_GUARD_CHUNKS");
        if on {
            tracing::info!("guards with the lock shared claim {CHUNK} blocks at a time, holes looked at shared (VICTORY_GUARD_CHUNKS=1)");
        }
        on
    })
}

/// Blocks claimed and protected at a time with [`guard_chunks`].
pub(super) const CHUNK: usize = 32;

/// Whether a kernel read ([`super::kernel_writing`]) makes its own guarded
/// blocks writable after letting the guards' lock go
/// (`VICTORY_KERNEL_OPEN_LATE=1`; off unless asked for; only with renderer
/// port #6, `VICTORY_PORT_GUARD=1`, whose faults wait for a block's claim).
/// From BeornBlackclaw/Darner 2e05bc4a (Xebeth, `DARNER_KERNEL_OPEN_LATE`):
/// in their timeline of a dip, 13 % or more of the protection changes' time
/// on frames' critical chains was DirectStorage's workers opening blocks
/// under the lock every asking waits for.
///
/// Exact: under the lock, as before, the blocks' notes are taken (not
/// guarded, not clean, not published, the card's copies due), the range is
/// left alone (no asking guards it again: every protecting path checks
/// `Guards::left_alone` or a claim) and the other views of its pages are
/// opened; the read's blocks' claims are taken in the same hold. Their
/// protection changes after it, before `kernel_writing` returns (the kernel
/// writes only then), and only then are the claims let go: a title's write
/// fault on one meanwhile waits for its claim, finds it opened and writes
/// again. A block whose claim cannot be had is opened under the lock.
pub(crate) fn kernel_open_late() -> bool {
    #[cfg(test)]
    if let Some(on) = LATE_IN_TEST.get() {
        return on && super::port_guard();
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_KERNEL_OPEN_LATE");
        if on && !super::port_guard() {
            tracing::warn!("VICTORY_KERNEL_OPEN_LATE=1 needs VICTORY_PORT_GUARD=1: kernel reads open their blocks under the lock");
        } else if on {
            tracing::info!("kernel reads make their guarded blocks writable after the guards' lock (VICTORY_KERNEL_OPEN_LATE=1)");
        }
        on
    });
    on && super::port_guard()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A failure is the block's and the frame's: another block, or the next
    /// frame, is tried; a success forgets it.
    #[test]
    fn a_failed_cover_is_left_out_in_its_frame_only() {
        COVER_ONCE_IN_TEST.set(Some(true));
        FRAME_IN_TEST.set(Some(77));
        let block = 0x1234_5678;
        assert!(!skip(block));
        tried(block, false, std::time::Duration::ZERO);
        assert!(skip(block) && !skip(block + 1));
        FRAME_IN_TEST.set(Some(78));
        assert!(!skip(block), "a new frame");
        tried(block, false, std::time::Duration::ZERO);
        assert!(skip(block));
        tried(block, true, std::time::Duration::ZERO);
        assert!(!skip(block), "covered");
        COVER_ONCE_IN_TEST.set(Some(false));
        tried(block, false, std::time::Duration::ZERO);
        assert!(!skip(block), "off");
        COVER_ONCE_IN_TEST.set(None);
        FRAME_IN_TEST.set(None);
    }
}
