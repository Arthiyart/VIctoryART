//! Host copies of title buffers (decision 0007, step 3 and "Copies of title
//! memory"). Title buffers are title memory, which the host GPU cannot
//! read, so a buffer a draw uses gets a persistent host buffer of its size
//! on first use (system memory shaders may also write), and the ranges each
//! submission reads (vertex, index and constant data, buffer views) are
//! brought up to date from title memory before it runs: the 64 KiB pages
//! the title wrote since they were last copied ([`crate::watch`]: write
//! watching, or read-only guards on physical-page views), all of it where
//! neither works. A title GPU address inside the buffer is the same offset
//! in its copy. Ranges shaders write go back to title memory after the
//! submission ([`Shadow::gpu_writes`]).
//!
//! shortcut: only the ranges draws are known to read are brought up to
//! date (vertex and index buffer views, constant buffers in tables, root
//! descriptors, buffer views in tables); buffers read through directly
//! indexed heaps keep what their first use copied.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{HostList, host};
use crate::watch::PAGE;

// From trustno1-coder/VIctory-NVIDIA 27d312d38d (PR #1094),
// via johncitizen/VIctory-NVIDIA b316544ed0.
/// Whether the checks of a refresh that would copy nothing are made without
/// locks (`VICTORY_REFRESH_LOCKFREE=1`; off by default: under the copy's
/// lock and the write journal's, as before):
/// - [`Shadow::nothing_new`] reads the copy's notes from a lock-free mirror
///   of them ([`Marks`]) instead of under [`Copied`]'s lock, and what the
///   journal says was written from a lock-free mirror of its notes
///   (`crate::watch::nothing_new_unlocked`, kept from the first note on
///   while this is on); the submission's ahead ranges from the thread's
///   copy of them, taken again under the journal's lock only when they
///   changed.
///
/// The mirror is written under the copy's lock wherever the notes are, after
/// the bytes are in, so it says what the notes say once the copy holds it.
/// Only the two ranges taken whole are mirrored, not the memo
/// (`VICTORY_RANGE_MEMO`) nor the stretches (`VICTORY_PAGE_COVER`): a check
/// that would need those answers "copy it" here, as it would without them.
///
/// Not ported from that commit: the ahead asking left out while the
/// submission's one asking stands (ours has it already, trustno1 5c604fec1);
/// `card_dirty`'s ranges shared with the relay's notes; the scoped pool of
/// the wide threads and the landing pool's lock-free counter.
///
/// Read once, from the environment only (not `VICTORY_AB`): the mirrors must
/// hold every note from the start.
pub(crate) fn lockfree_refresh() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_REFRESH_LOCKFREE").is_some_and(|v| v == "1");
        if on {
            tracing::info!("refresh checks without locks: the copies' notes and the write journal's mirror (VICTORY_REFRESH_LOCKFREE)");
        }
        on
    })
}

/// Since the last frame line ([`lockfree_refresh`]): checks answered without
/// the copy's lock nor the journal's, and the times a thread took the
/// submission's ahead ranges again under the journal's lock.
pub(crate) static LOCKFREE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The log's line for [`lockfree_refresh`], per frame.
pub(crate) fn lockfree_line(frames: f64) {
    if !lockfree_refresh() || frames <= 0.0 {
        return;
    }
    let [unlocked, retaken] = [0, 1].map(|i| LOCKFREE[i].swap(0, Ordering::Relaxed) as f64 / frames);
    tracing::info!(
        "refresh checks per frame without the copy's or the journal's lock (VICTORY_REFRESH_LOCKFREE=1): {unlocked:.0}; \
         ahead ranges taken again under the journal's lock: {retaken:.1}"
    );
}

/// The lock-free mirror of a copy's notes ([`lockfree_refresh`]): its
/// pages' notes ([`Copied::pages`]) and its two ranges taken whole
/// ([`Copied::ranges`]). Written only under [`Copied`]'s lock, after the
/// bytes are in; read without it. Empty without the switch.
struct Marks {
    pages: Box<[AtomicU64]>,
    /// Odd while `ranges` is being written.
    seq: AtomicU64,
    ranges: [(std::sync::atomic::AtomicUsize, std::sync::atomic::AtomicUsize, AtomicU64); 2],
}

impl Marks {
    fn new(pages: usize) -> Marks {
        let pages = if lockfree_refresh() { pages } else { 0 };
        Marks {
            pages: (0..pages).map(|_| AtomicU64::new(0)).collect(),
            seq: AtomicU64::new(0),
            ranges: [const { (std::sync::atomic::AtomicUsize::new(0), std::sync::atomic::AtomicUsize::new(0), AtomicU64::new(0)) }; 2],
        }
    }

    /// Under the copy's lock: page `i`'s note is now `at` (its bytes in).
    fn page(&self, i: usize, at: u64) {
        if let Some(mark) = self.pages.get(i) {
            mark.store(at, Ordering::Release);
        }
    }

    /// Under the copy's lock: the two ranges are now `ranges`.
    fn ranges(&self, ranges: &[(usize, usize, u64); 2]) {
        if self.pages.is_empty() {
            return;
        }
        let seq = self.seq.load(Ordering::Relaxed);
        self.seq.store(seq + 1, Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::Release);
        for (mirror, r) in self.ranges.iter().zip(ranges) {
            mirror.0.store(r.0, Ordering::Relaxed);
            mirror.1.store(r.1, Ordering::Relaxed);
            mirror.2.store(r.2, Ordering::Relaxed);
        }
        self.seq.store(seq + 2, Ordering::Release);
    }

    /// [`Copied::ranged`] of the two ranges, without the lock: read again
    /// until no write was under way.
    fn ranged(&self, from: usize, to: usize) -> u64 {
        loop {
            let seq = self.seq.load(Ordering::Acquire);
            if seq & 1 != 0 {
                std::hint::spin_loop();
                continue;
            }
            let ranged = self
                .ranges
                .iter()
                .map(|r| (r.0.load(Ordering::Relaxed), r.1.load(Ordering::Relaxed), r.2.load(Ordering::Relaxed)))
                .filter(|r| r.0 <= from && to <= r.1)
                .map(|r| r.2)
                .max()
                .unwrap_or(0);
            std::sync::atomic::fence(Ordering::Acquire);
            if self.seq.load(Ordering::Relaxed) == seq {
                return ranged;
            }
        }
    }
}

/// What of title memory a copy took, by page and by range, under one lock
/// (trustno1-coder/VIctory-NVIDIA 0174844ad: the range lock was always
/// taken inside the page lock).
struct Copied {
    /// Per page of title memory from `start`'s on: the write-watch asking
    /// after which it was last copied (0: never).
    pages: Vec<u64>,
    /// Two ranges of title memory taken whole, the last one and the longest,
    /// and the asking after which each was ([`Shadow::copy_stale`]). A page
    /// a range holds in part cannot say so in `pages`.
    ranges: [(usize, usize, u64); 2],
    /// More ranges taken whole, one slot for each by its ends' hash
    /// ([`range_memo`], [`memo_slot`]); empty with `VICTORY_RANGE_MEMO=0`
    /// or for a copy of one 4 KiB page or less. From
    /// trustno1-coder/VIctory-NVIDIA 8ab3c0342c.
    memo: Vec<(usize, usize, u64)>,
    /// With [`page_cover`]: per 64 KiB page of title memory (its number)
    /// that refreshes took only in part, the stretches of it they took
    /// (title addresses, apart and in order), each with the asking after
    /// which it was ([`Copied::covered`], [`Copied::cover`]).
    cover: std::collections::HashMap<usize, Vec<(usize, usize, u64)>>,
    /// With [`copy_spread`]: per 64 KiB page of title memory (its number)
    /// that refreshes planned and are still copying without this lock, how
    /// many of them, and the oldest asking among those that came while any
    /// was ([`Refreshed`], [`Shadow::settle_into`]). Empty otherwise.
    flying: std::collections::HashMap<usize, (u32, u64)>,
}

/// Whether a flush's refreshes are planned first and all of their copies
/// made in one dispatch over their bytes, the pages' marks published after
/// every byte is in (`VICTORY_COPY_SPREAD=1`; off by default here, to be
/// measured; `VICTORY_AB` can name it). From zortos293/XSEmu 84f86a1822,
/// 49722caa4d, 489b46a7e6, fee6cdc12f, 173c30dbb3, 5d4dd86f43.
///
/// A refresh at a time left its copies to one thread's share each, and a
/// copy's refreshes waited on its lock behind each other while one of them
/// copied (XSEmu's run 33: 43.2 MB in 11.79 ms, 19.3 MB of it on one thread).
/// With the switch a refresh is planned under the copy's lock (the pages,
/// ranges and stretches it needs, [`Shadow::plan_stale`]), copied without it
/// in whole-page pieces of at most 256 KiB, the longest first, on every
/// thread kept ([`crate::host`]'s `spread_copies`), and settled under it
/// again ([`Refreshed::settle`]). A page two refreshes copied at the same
/// time is marked with the older one's asking ([`Copied::flying`]): which
/// of them wrote its bytes last cannot be told.
pub(crate) fn copy_spread() -> bool {
    #[cfg(test)]
    if let Some(on) = SPREAD_TEST.get() {
        return on;
    }
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_COPY_SPREAD") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_COPY_SPREAD"))
}

#[cfg(test)]
thread_local! {
    /// Tests: [`copy_spread`] on or off on this thread, whatever the variable says.
    static SPREAD_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether a copy notes the parts of 64 KiB pages its refreshes took when
/// they held them only in part (`VICTORY_PAGE_COVER=1`; off by default).
///
/// A page a refresh holds only in part cannot be noted in `pages` (the rest
/// of it was not taken), so every later refresh read that part again from
/// title memory and wrote it into the copy, written or not, unless one of
/// the ranges taken whole (`ranges`, the memo) held the new range: draws ask
/// for ranges of buffers and windows whose ends rarely fall on 64 KiB, and a
/// submission's span of a copy differs from the last one's. In the census
/// (run m1) refreshes moved ~145 KB a refresh of copies in the card's memory
/// and ~69 KB of windows in card memory the CPU maps, where at most 2% held
/// another value. With the switch, the stretches taken of such a page are
/// kept by address, each with the asking after which it was taken; a later
/// refresh whose part of the page they cover takes the oldest of their
/// askings for the page's, as if the page were noted then: nothing is moved
/// if the page was not written since, only the 4 KiB parts written since
/// otherwise (`by_parts`), exactly as for a page noted whole. Same proof as
/// `pages` and the ranges (the copy held title memory's bytes there as of
/// that asking, and only a refresh writes them where no shader writes).
/// At most [`COVER_MOST`] stretches a page; one forgotten is copied again,
/// as before.
fn page_cover() -> bool {
    #[cfg(test)]
    if let Some(on) = COVER_TEST.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_PAGE_COVER"))
}

#[cfg(test)]
thread_local! {
    /// Tests: [`page_cover`] on or off on this thread, whatever the variable says.
    static COVER_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// The most stretches [`page_cover`] keeps of a page.
const COVER_MOST: usize = 16;

impl Copied {
    /// [`page_cover`]: the oldest asking after which the stretches noted of
    /// page `page` that hold `[lo, hi)` (inside the page) were taken, 0 if
    /// they do not hold all of it.
    fn covered(&self, page: usize, lo: usize, hi: usize) -> u64 {
        let Some(list) = self.cover.get(&page) else {
            return 0;
        };
        let (mut at, mut least) = (lo, u64::MAX);
        for &(a, b, t) in list {
            if b <= at {
                continue;
            }
            if a > at {
                return 0;
            }
            least = least.min(t);
            at = b;
            if at >= hi {
                return least;
            }
        }
        0
    }

    /// [`page_cover`]: `[lo, hi)` of page `page` is in the copy as of asking
    /// `now`.
    fn cover(&mut self, page: usize, lo: usize, hi: usize, now: u64) {
        if lo >= hi {
            return;
        }
        let list = self.cover.entry(page).or_default();
        let mut out: Vec<(usize, usize, u64)> = Vec::with_capacity(list.len() + 2);
        for &(a, b, t) in list.iter() {
            if b <= lo || a >= hi {
                out.push((a, b, t));
                continue;
            }
            if a < lo {
                out.push((a, lo, t));
            }
            if b > hi {
                out.push((hi, b, t));
            }
        }
        out.push((lo, hi, now));
        out.sort_unstable_by_key(|r| r.0);
        // Stretches that meet with the same asking are one.
        let mut joined: Vec<(usize, usize, u64)> = Vec::with_capacity(out.len());
        for r in out {
            match joined.last_mut() {
                Some(last) if last.1 == r.0 && last.2 == r.2 => last.1 = r.1,
                _ => joined.push(r),
            }
        }
        while joined.len() > COVER_MOST {
            // The oldest is forgotten: copied again when asked, as before.
            let oldest = joined.iter().enumerate().min_by_key(|(_, r)| r.2).map_or(0, |(i, _)| i);
            joined.remove(oldest);
        }
        *list = joined;
    }

    /// The latest asking after which a range that holds `[from, to)` was
    /// taken whole (0: none is known).
    fn ranged(&self, from: usize, to: usize) -> u64 {
        let (slots, memo) = self.ranged_parts(from, to);
        slots.max(memo)
    }

    /// [`Copied::ranged`]: what the two slots say, and what the memo's slot
    /// of `[from, to)` says (0 where it holds another range, or none).
    fn ranged_parts(&self, from: usize, to: usize) -> (u64, u64) {
        let held = |r: &(usize, usize, u64)| if r.0 <= from && to <= r.1 { r.2 } else { 0 };
        let slots = self.ranges.iter().map(held).max().unwrap_or(0);
        let memo = self.memo.get(memo_slot(from, to, self.memo.len())).map_or(0, held);
        (slots, memo)
    }

    /// Notes `[from, to)` as taken whole as of asking `now` in its memo slot.
    fn remember(&mut self, from: usize, to: usize, now: u64) {
        let at = memo_slot(from, to, self.memo.len());
        if let Some(slot) = self.memo.get_mut(at) {
            *slot = (from, to, now);
        }
    }
}

/// Whether a copy remembers more of the ranges it took whole than the last
/// one and the longest (`ranges`): a slot each in a small table of its own,
/// picked by the hash of the range's ends ([`memo_slot`]), so that a range
/// asked for again in the next submission, or the next frame, is known as
/// taken whole although other ranges of the copy were taken in between
/// (`VICTORY_RANGE_MEMO=1`; unset: the two slots alone, as before; on by
/// default upstream, off here until measured on our runs).
///
/// From trustno1-coder/VIctory-NVIDIA 8ab3c0342c. In their drive of
/// 2026-11-30 the copies read ~60 MB a frame of title memory that was found
/// as it was: a 64 KiB page no refresh holds whole is never noted in
/// `pages`, so the few KB of it each draw asks for were copied again at
/// every refresh, written or not, unless the range was one of the two
/// slots, which hundreds of other ranges a submission had taken by then.
/// The memo says what the slots say, with the same proof (taken whole
/// after that asking; a page written since is copied again); a slot taken
/// by another range only forgets, which copies as before.
fn range_memo() -> bool {
    crate::switch::on("VICTORY_RANGE_MEMO")
}

/// Slots of a copy's memo ([`range_memo`]): 64 of 24 bytes.
const MEMO_SLOTS: usize = 64;

/// The memo's slot of `[from, to)` among `slots` (a power of two, or 0).
fn memo_slot(from: usize, to: usize, slots: usize) -> usize {
    if slots == 0 {
        return 0;
    }
    let h = (from as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (to as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    ((h ^ (h >> 29)) as usize) & (slots - 1)
}

#[cfg(test)]
#[path = "shadow_bench.rs"]
mod shadow_bench;

#[path = "shadow_loose_made.rs"]
mod loose_made;
pub(crate) use loose_made::line as loose_made_line;

#[path = "shadow_unpin_idle.rs"]
mod unpin_idle;
pub(crate) use unpin_idle::tick as unpin_idle;

#[path = "shadow_card_pieces.rs"]
mod card_pieces;
pub(crate) use card_pieces::line as card_pieces_line;

#[cfg(test)]
mod page_cover_tests {
    use super::{COVER_MOST, COVER_TEST, Copied, PAGE, Shadow};

    fn empty() -> Copied {
        Copied { pages: vec![0; 4], ranges: Default::default(), memo: Vec::new(), cover: Default::default(), flying: Default::default() }
    }

    /// Stretches noted of a page answer for what they hold, with the oldest
    /// asking among those that hold it; a gap answers nothing.
    #[test]
    fn stretches_answer_with_their_oldest_asking() {
        let mut c = empty();
        assert_eq!(c.covered(1, 0x10100, 0x10200), 0);
        c.cover(1, 0x10100, 0x10900, 5);
        assert_eq!(c.covered(1, 0x10100, 0x10900), 5);
        assert_eq!(c.covered(1, 0x10200, 0x10300), 5);
        // Past its end, or on another page: not held.
        assert_eq!(c.covered(1, 0x10800, 0x10a00), 0);
        assert_eq!(c.covered(2, 0x20100, 0x20200), 0);
        // A later stretch beside it: both together, the older asking.
        c.cover(1, 0x10900, 0x11000, 7);
        assert_eq!(c.covered(1, 0x10800, 0x10a00), 5);
        assert_eq!(c.covered(1, 0x10900, 0x10a00), 7);
        // Taken again over the first: its asking is the newer one.
        c.cover(1, 0x10000, 0x10a00, 9);
        assert_eq!(c.covered(1, 0x10100, 0x10900), 9);
        assert_eq!(c.covered(1, 0x10100, 0x10b00), 7);
        assert_eq!(c.cover[&1], vec![(0x10000, 0x10a00, 9), (0x10a00, 0x11000, 7)]);
        // A gap between two stretches holds nothing that spans it.
        c.cover(3, 0x30000, 0x30100, 1);
        c.cover(3, 0x30200, 0x30300, 1);
        assert_eq!(c.covered(3, 0x30000, 0x30300), 0);
        assert_eq!(c.covered(3, 0x30200, 0x30280), 1);
    }

    /// A page keeps at most `COVER_MOST` stretches; the oldest go first.
    #[test]
    fn the_oldest_stretches_are_forgotten() {
        let mut c = empty();
        for k in 0..COVER_MOST + 4 {
            c.cover(0, k * 0x100, k * 0x100 + 0x80, k as u64 + 1);
        }
        assert_eq!(c.cover[&0].len(), COVER_MOST);
        assert_eq!(c.covered(0, 0, 0x80), 0);
        let last = COVER_MOST + 3;
        assert_eq!(c.covered(0, last * 0x100, last * 0x100 + 0x80), last as u64 + 1);
    }

    /// A refresh of a range that holds a 64 KiB page only in part reads it
    /// again every time without the notes (unless one of the two ranges
    /// still holds it); with them, only when the page was written since.
    #[test]
    fn parts_of_pages_held_in_part_are_read_again_only_when_written() {
        for on in [false, true] {
            COVER_TEST.set(Some(on));
            const PAGES: usize = 3;
            let mut room = vec![0x11u8; (PAGES + 1) * PAGE];
            let title = (room.as_ptr() as usize).next_multiple_of(PAGE);
            let off = title - room.as_ptr() as usize;
            let mut side = vec![0u8; PAGES * PAGE];
            let copy = Shadow::unbacked(title as u64, side.as_mut_ptr(), side.len() as u64, false);
            let page0 = title / PAGE;
            let r1 = (title + 0x100, title + 0x900);
            assert_eq!(copy.copy_stale(r1.0, r1.1, 1, &[]), 0x800);
            assert!(side[0x100..0x900].iter().all(|&b| b == 0x11));
            // Other ranges take the two slots (the last, the longest).
            assert_eq!(copy.copy_stale(title + 2 * PAGE + 0x10, title + 2 * PAGE + 0x8010, 2, &[]), 0x8000);
            assert_eq!(copy.copy_stale(title + PAGE + 0x10, title + PAGE + 0x20, 3, &[]), 0x10);
            // Not written since: read again only without the notes.
            let again = copy.copy_stale(r1.0, r1.1, 4, &[]);
            assert_eq!(again, if on { 0 } else { 0x800 }, "on={on}");
            // A part of it: held by the last range either way.
            assert_eq!(copy.copy_stale(title + 0x200, title + 0x400, 5, &[]), 0);
            // Past what was taken: read.
            assert_eq!(copy.copy_stale(title + 0x800, title + 0x1000, 6, &[]), 0x800);
            // Written since (asking 7): read again, the new bytes in.
            room[off + 0x300] = 0x22;
            assert_eq!(copy.copy_stale(r1.0, r1.1, 8, &[(page0, 7)]), 0x800);
            assert_eq!(side[0x300], 0x22);
            // And known again after that.
            assert_eq!(copy.copy_stale(title + PAGE + 0x10, title + PAGE + 0x8010, 9, &[]), 0x8000);
            assert_eq!(copy.copy_stale(title + 2 * PAGE + 0x10, title + 2 * PAGE + 0x20, 10, &[]), if on { 0 } else { 0x10 });
            assert_eq!(copy.copy_stale(r1.0, r1.1, 11, &[(page0, 7)]), if on { 0 } else { 0x800 });
            // A whole page noted in `pages` lets its stretches go.
            assert_eq!(copy.copy_stale(title, title + PAGE, 12, &[(page0, 7)]), PAGE);
            assert!(copy.copied.lock().unwrap().cover.get(&page0).is_none());
            assert_eq!(copy.copy_stale(r1.0, r1.1, 13, &[(page0, 7)]), 0);
            drop(room);
        }
        COVER_TEST.set(None);
    }
}

#[cfg(test)]
mod range_memo_tests {
    use super::{Copied, MEMO_SLOTS, memo_slot};

    /// A range remembered in the memo is known as taken whole when asked for
    /// again after the two slots moved on to others.
    #[test]
    fn the_memo_keeps_ranges_the_two_slots_forgot() {
        let mut c = Copied {
            pages: vec![0; 4],
            ranges: Default::default(),
            memo: vec![(0, 0, 0); MEMO_SLOTS],
            cover: Default::default(),
            flying: Default::default(),
        };
        c.remember(0x1000, 0x1800, 7);
        c.ranges = [(0x9000, 0x9100, 9), (0x8000, 0x8800, 8)];
        // The same range asked for again (its slot is by its own ends).
        assert_eq!(c.ranged_parts(0x1000, 0x1800), (0, 7));
        assert_eq!(c.ranged(0x1000, 0x1800), 7);
        // Without a memo: as before.
        c.memo.clear();
        assert_eq!(c.ranged(0x1000, 0x1800), 0);
        assert_eq!(memo_slot(1, 2, 0), 0);
        assert!(memo_slot(0x1000, 0x1800, MEMO_SLOTS) < MEMO_SLOTS);
    }
}

/// Since the last frame-rate line, what the memo saved ([`range_memo`]):
/// refreshes found to copy nothing only by it, their bytes (each would have
/// been read whole), and bytes of refreshes that did copy something that it
/// kept from being read again.
pub(crate) static MEMO_SAVED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Whether a refresh around ranges shaders are writing asks the write watch
/// once for the span of its gaps ([`Shadow::update_free_gaps`];
/// `VICTORY_GAPS_ONE_ASK=1`; off by default: one asking per gap, as before).
///
/// From trustno1-coder/VIctory-NVIDIA dc66b9b787 (PR #2656, 0x4e454f; on
/// there), opt-in as in ByBogdy/victory-bogdy c911af088e: a large heap can
/// have 20 and more such ranges, each gap an asking with the ranges', the
/// journal's and the guards' locks. The span's asking also covers the ranges
/// shaders write (their notes stay in the journal; the gaps alone are
/// copied), so it may guard blocks there that the gaps' askings left alone.
/// Its line: "refreshes around ranges shaders write asked once" (per frame,
/// spans and askings spared).
fn gaps_one_ask() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GAPS_ONE_ASK").is_some_and(|v| v == "1"))
}

/// Since the last frame-rate line: refreshes whose gaps were asked about in
/// one asking ([`gaps_one_ask`]), and the askings that spared.
pub(crate) static GAPS_ONE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Since the last frame-rate line, bytes of pages held in part that
/// [`page_cover`] kept refreshes from reading and moving again.
pub(crate) static COVER_KEPT: AtomicU64 = AtomicU64::new(0);

/// A title buffer's host copy.
pub(crate) struct Shadow {
    /// Title memory's pages of 4 KiB (from the one `start` lies in on), a bit
    /// each, that what shaders wrote was put into since a refresh last looked
    /// at them ([`Shadow::take_landed`]); empty until then.
    landings: Mutex<Vec<u64>>,
    /// Whether any is.
    landing: std::sync::atomic::AtomicBool,
    /// The bytes of `buffer`, once asked.
    width: std::sync::OnceLock<u64>,
    /// Where the card reads `buffer` from (`crate::card_reads`), once asked.
    read_place: std::sync::OnceLock<u8>,
    pub(crate) buffer: ID3D12Resource,
    data: *mut u8,
    gpu: u64,
    /// Where the title buffer starts and how long it is.
    start: u64,
    len: u64,
    /// What title memory was taken, by page and by range.
    copied: Mutex<Copied>,
    /// Its lock-free mirror ([`lockfree_refresh`]; empty without it).
    marks: Marks,
    /// What of the copy is known to hold every write the journal holds
    /// ([`crate::watch::Stamp`], [`Shadow::fresh`]; `VICTORY_REFRESH_STAMPS`).
    stamp: crate::watch::Stamp,
    /// Whether the memory is write-watched: unknown, yes, no.
    watched: AtomicU8,
    /// Ranges shaders of a submission not yet copied back may be writing:
    /// title memory there is older than the copy.
    pending: Mutex<Vec<(usize, usize)>>,
    /// Lock-free fast-path mirror of `!pending.is_empty()`, updated under `pending`'s lock.
    has_pending: std::sync::atomic::AtomicBool,
    /// With [`relay`]: how many submissions not yet copied back declared
    /// each range of `pending` ([`Flights`]). Locked inside `pending`'s
    /// lock.
    flights: Mutex<Flights>,
    /// The copy's bytes before the submission ran, for the ranges its
    /// shaders write (`pending`), each at its offset in the copy: what the
    /// GPU wrote differs. Room for the whole copy; only those ranges' bytes
    /// are set (and read).
    before: Mutex<Option<Vec<u8>>>,
    /// Held shared while pieces of the copy are landed (`crate::land`), each
    /// its own bytes of it on several threads, and alone while title bytes
    /// go in under shader writes ([`Shadow::merge_under_writes`]), which
    /// takes `before`'s lock too. Taken ahead of that one.
    merging: RwLock<()>,
    /// With snapshots kept ([`keeps`]): which 64 KiB pieces of the snapshot
    /// hold the copy's bytes as they are now, and whether the snapshot is
    /// counted in [`KEPT_BYTES`].
    kept: Mutex<(Vec<bool>, bool)>,
    /// When the copy was last asked for (`crate::host::moment`): a window
    /// outside buffers nothing asked for in a while, and nothing holds, is
    /// let go ([`let_go_idle`]).
    used: AtomicU64,
    /// The lowest and highest title address asked for in the copy (a
    /// window is 4 MiB whatever was asked: measured for the memory line).
    asked: [AtomicU64; 2],
    /// Asks for the copy that gave no length (root views: they read from
    /// their address to the copy's end, whatever lies there).
    unsized_asks: AtomicU64,
    /// Whether shaders were ever declared to write it.
    written: std::sync::atomic::AtomicBool,
    /// A number no other copy has had. Its address is no name for a copy:
    /// one let go and another made may share it.
    id: u64,
    /// With [`cards`], for a big title buffer: `buffer` is in the card's
    /// own memory, and this is the rest of the copy.
    card: Option<Card>,
    /// A window of title memory outside buffers, not a title buffer's copy.
    window: bool,
    /// Of a copy with two sides: only the dwords the title changed go up,
    /// as with [`send_changed`] ([`by_address`]).
    changes_only: std::sync::atomic::AtomicBool,
    /// A window in card memory the CPU maps ([`window_mapped_for`]).
    mapped: bool,
    /// A copy by address ([`by_address`]) whose card side lies in the card's
    /// own memory: its bytes are counted in [`BY_ADDRESS_CARD_BYTES`] until
    /// it goes. From AnyXboxX (KainanP) d13ab9a9d.
    by_address_card: bool,
    /// With `crate::inplace`: not a copy at all. `buffer` is placed in a
    /// heap opened on the title memory itself, so shaders read and write
    /// the title's own bytes and nothing is copied either way. The heap,
    /// and the bytes from the buffer's first byte to `start` (the heap
    /// begins on a 64 KiB line; a title buffer need not).
    place: Option<(Option<windows::Win32::Graphics::Direct3D12::ID3D12Heap>, u64)>,
    /// A piece of a streamed buffer (`crate::pieces`, `VICTORY_PIECES`): shaped as title memory
    /// in place (`place` holds the piece's offset in its card buffer, no heap), its CPU side the
    /// piece's system copy; nothing is copied either way.
    piece: bool,
    /// A title buffer committed in a default heap, which the console's CPU
    /// cannot reach (GDK, D3D12_HEAP_TYPE_DEFAULT: "cannot provide CPU
    /// access"): only we write its title memory ([`unwatched_changes`]).
    /// From voidopcode/vilocity 9dfacff1b.
    title_cannot_write: bool,
    /// What the copy holds of streamed chunks' final ranges
    /// (`crate::finals`, `VICTORY_FINALS`).
    finals: crate::finals::Held,
    /// In place, with pages the title shows at other addresses too
    /// (`crate::port::hot_aliased_on`): what shaders are declared to write
    /// is noted written at all of them once the submission ran
    /// ([`Shadow::copy_back_done`], `crate::port::wrote_in_place`).
    notes_writes: bool,
    /// In place at another address of a hot buffer's pages, in that
    /// buffer's heap (`crate::port::share_for`, `VICTORY_PORT_HOT_SHARE`).
    place_shared: bool,
    /// In place through a view of ours made for this memory alone
    /// (`crate::port`, `VICTORY_PORT_HOT`): what unmaps that view once the
    /// last holder goes. Last of the fields, so it goes after `buffer` and
    /// `place` (the heap opened on the view) have been released.
    place_view: Option<std::sync::Arc<dyn std::any::Any + Send + Sync>>,
    /// Its counters for `crate::volume` (`VICTORY_VOLUME`), made when first
    /// counted.
    volume: std::sync::OnceLock<Arc<crate::volume::Entry>>,
    /// For a window in card memory the CPU maps (`mapped`), fingerprints of
    /// what its refreshes stored (`VICTORY_BAR_PRINTS`, `crate::prints`):
    /// made the first time a refresh of it meets a flight's reads, `None`
    /// inside if the window is too big for them.
    prints: std::sync::OnceLock<Option<crate::prints::Prints>>,
    /// For a window in card memory the CPU maps (`mapped`), the bytes it
    /// holds, mirrored in the PC's memory (`VICTORY_BAR_MIRROR`,
    /// `crate::bar_mirror`): made the first time a refresh of it meets a
    /// flight's reads, `None` inside if it is too big or past the bound.
    mirror: std::sync::OnceLock<Option<crate::bar_mirror::Mirror>>,
    /// Its blocks the card owns now ([`crate::gpu_owned`],
    /// `VICTORY_GPU_RESIDENT`): refreshes split around them only if any.
    owned_blocks: std::sync::atomic::AtomicUsize,
}

/// Whether a refresh of a title buffer committed in a default heap (memory
/// nobody watches) sends up to its copy in the card's memory only what
/// differs from the copy's CPU side ([`Shadow::copy_changed`];
/// `VICTORY_UNWATCHED_CHANGES=1`, off by default: sent whole, as before).
/// Sent whole, it went up at every refresh, also right after its landing had
/// put the card's own bytes into it: the game's own FSR history, 20 MB,
/// round trip every frame. Only for memory the title cannot write: where it
/// can, and a shader stores what was not declared, a title write of the old
/// value would not go up. From voidopcode/vilocity 9dfacff1b (on there).
fn unwatched_changes() -> bool {
    crate::switch::on("VICTORY_UNWATCHED_CHANGES")
}

/// What a copy in the card's memory ([`cards`]) has beside the buffer
/// shaders see.
struct Card {
    /// The CPU's side, in the PC's memory: what `data` maps. Title memory
    /// is copied into it as into any copy, and what changed in it goes to
    /// the card's side before the next submission. `None` with
    /// [`plain_sides`]: the side is `plain`, memory of the process the card
    /// cannot read, and what changed goes up only through
    /// `crate::host::send`'s memory.
    staging: Option<ID3D12Resource>,
    /// The CPU's side when it is plain memory ([`plain_sides`]), let go
    /// with the copy.
    plain: Option<PlainSide>,
    /// The card side's bytes as they were when the submission's shaders
    /// started, in the card's memory too: made when shader writes are
    /// first declared for the copy, and compared with the card's side, on
    /// the card, after each submission that declares some. A buffer of its
    /// own, or with `VICTORY_SMALL_PACK` a slot of a shared one
    /// (`crate::host::pack`; from zortos293/XSEmu 6434db9d).
    before: Mutex<Option<crate::host::pack::Small>>,
    /// Offsets of the copy whose bytes changed on the CPU's side and have
    /// not gone to the card's side yet.
    dirty: Mutex<Vec<(usize, usize)>>,
    /// With [`relay`]: the offsets that went from `dirty` to the card's
    /// side, each with the number of the send that took it
    /// ([`card_dirty`]), kept until a fetch sent after it has been merged.
    /// Locked inside `dirty`'s lock.
    sent: Mutex<SentRuns>,
    /// With `VICTORY_REFRESH_DOUBLE` (`crate::host`'s `double`): what the
    /// next submission's refreshes, made early, changed of the CPU side
    /// (they go up with the next take, not with the one of the submission
    /// being prepared), and the ranges that submission's take is reading.
    /// Locked inside `dirty`'s lock.
    next: Mutex<SidesNext>,
    /// Whether something was put into `dirty` since it was last taken.
    touched: std::sync::atomic::AtomicBool,
    /// The copy itself, set when it joins [`CARDED`]: what it puts on
    /// [`TOUCHED`] when `touched` goes up.
    me: std::sync::OnceLock<std::sync::Weak<Shadow>>,
    /// The buffers' bytes (the title buffer's, rounded up to 64 KiB).
    size: u64,
    /// Where the copy starts in `Shadow::buffer`: 0, but for a chunk of a
    /// reserved arena pool ([`by_address_in`]). From ReTerryDavis/ReVIctory
    /// 925ac0a32.
    offset: u64,
}

/// Whether the CPU's side of a copy whose card side is in the card's own
/// memory is plain memory of the process (`VirtualAlloc`, read-write)
/// instead of a buffer the card can read (`VICTORY_PLAIN_SIDES`, on by
/// default; `0`: a buffer, as before. Read when a copy is made).
///
/// That buffer (`Host::shared_buffer`: a custom heap, write-back, in the
/// PC's pool) is memory "shared with the card", which Windows holds to half
/// the PC's memory: on a PC of 16 GB some 7.9 GB, and it was full, CPU
/// sides of copies on the card being a good part of it. Yet with
/// `crate::host::send` (on by default) the card never reads such a side:
/// what changed in it is taken out into the submission's own memory and
/// copied up from there. Only the old ways read it (`VICTORY_SEND_OWN=0`,
/// `crate::host::upq` without `send`, the diagnostic `crate::host::upcheck`),
/// so with this switch `send` is on whatever `VICTORY_SEND_OWN` says, and
/// the check passes such copies over. The CPU reads and compares the side
/// as before, in cached memory as before, and Windows may page it out.
///
/// A copy whose "card side" is itself in the PC's memory (`VICTORY_CARD_ALL`'s
/// small ones, `VICTORY_WINDOWS_OWN`'s windows past the card's room) keeps
/// its buffer for a CPU side: that is the old way's own case. (A copy of
/// memory by address, [`by_address`], has a plain CPU side either way.)
pub(crate) fn plain_sides() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PLAIN_SIDES").is_none_or(|v| v != "0"))
}

/// Whether the title's words put into a copy in the card's memory under a
/// flight's writes ([`Shadow::merge_under_writes`]) go up only where the card
/// still holds what the CPU's side held before (`VICTORY_CARD_WRITES_HELD=1`;
/// off by default): a word a flight's shader wrote on the card, which has
/// not come back, stays the shader's, as it was when the flights were
/// settled first (stage 1). Each such word goes as a triple (offset, the CPU
/// side's word, the title's), stored by one dispatch per copy where the
/// card's word is the first ([`crate::host::send`]).
///
/// The CPU's side takes the title's word, as without the switch, so that
/// later refreshes find nothing new there and the copy's two sides stay
/// alike; the word is not on the dirty list. A landing whose fetch ran
/// before the triple went up (its send number is above the fetch's, or it
/// has not gone yet) takes a fetched word that is still the triple's first
/// for "not written by a shader" and leaves it out, as it leaves out the
/// title's bytes still to go up ([`held_back_kept`]); any other fetched
/// word is a shader's and lands as before (the triple then finds another
/// word on the card and stores nothing).
///
/// Measured (agent held, stage 3 with card steps and the relay, dormitory,
/// median 205-268 s): 25.4, 25.3 and 25.4 fps (runs held1, held3, held5;
/// 26.6 without the switch, vm0; 21.8 the first way, up5), the taking out
/// of the sends 1.5 ms a frame (held5), 0.5-0.7 M words a frame held back.
/// `VICTORY_UPCOPY_CHECK=1` (held2 in the cell, held4 at ~5,900 draws): no
/// older value sent over the 25 MB copy of skinned vertices (up2: 26 lines,
/// 2.24 M words), while the check's lines of words held back from over the
/// card's own there were 24 (held4: what went over them before); left over, one line of
/// 8 words (0xaf3e30000, held2) and one of 4 (a 460-byte buffer, held4),
/// whole sends of other copies.
///
/// Before (agent up's first way, runs up5, up7): the CPU's side kept its
/// word and the landing took whatever the card ended with. Every refresh
/// until the landing found the title's word again and held it back again:
/// 400,000-500,000 triples a frame, each sorted and joined at the send (the
/// taking out of the sends 6.5-8 ms a frame against 1.15, 21.8 fps against
/// 26.6 at stage 3 in the dormitory, up5); and where no landing came (a copy
/// never fetched) the card kept the title's word over a CPU side that did
/// not, which the next whole send of the page undid (up7: 2.5 M words of
/// zeros and older words sent up over 0xaee5f0000, 0xac6160000, 0xaeb720000).
/// (Put into the CPU's side and left out of the landing whatever the card
/// held, a word held back stayed the title's on the CPU's side over the
/// shader's on the card, and the next whole send of its page put it over:
/// run up3, 0.10 M words in 6 lines.)
///
/// Why (runs up1, up2, `VICTORY_UPCOPY_CHECK=1`, stage 3): the "older values
/// sent up" over skinned vertices of the 25 MB copy at 0xac9360000 were,
/// once the check looked at what really goes up, none of the words beside
/// the runs (0 words, up1) but words of the runs themselves: the title's
/// words of a page under a flight's writes, which differed from the CPU's
/// side, went over 2.24 M words the card had written (26 lines, up2; all
/// "runs under writes, over the card's"). With the flights settled once a
/// frame (stage 2, `VICTORY_LATE_WAIT_LISTS=64`, agents dep and lead) no
/// page is merged under writes while a flight still holds it unlanded.
///
/// Needs `crate::host::send`'s own memory (on by default), words
/// (`VICTORY_UNDER_WORDS`, on by default) and the relay (its send numbers);
/// else nothing changes. It takes `VICTORY_UNDER_FUSED=0` with it (the
/// fused compare does not keep the CPU side's words it replaces).
pub(crate) fn card_writes_held() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::host::words_under() && relay() && std::env::var_os("VICTORY_CARD_WRITES_HELD").is_some_and(|v| v == "1"))
}

/// Triples of [`card_writes_held`]: offset in the copy, the word the card
/// is to hold for the store, the title's.
pub(crate) type HeldBack = Vec<[u32; 3]>;

/// A send's triples, by page, as [`held_back_take`] gives them out (shared
/// with what a landing looks at: they are copied once, into the send's
/// memory).
pub(crate) type HeldPages = Vec<Arc<HeldBack>>;

/// Of a copy, with [`card_writes_held`]: its words held back, by title page.
/// A frame has some 300,000 of them (whole pages of vertices): kept in a map
/// of words, with a lock for each, they cost 8 fps (run up4); by page, under
/// one lock taken once a page, they cost little.
struct Held {
    me: std::sync::Weak<Shadow>,
    /// Not gone up yet: per page, one triple per offset, by offset.
    pending: BTreeMap<usize, Vec<[u32; 3]>>,
    /// Gone up and maybe not landed: per send number (rising), its triples
    /// as they were waiting.
    air: std::collections::VecDeque<(u64, BTreeMap<usize, Arc<HeldBack>>)>,
}

/// [`Held`] by copy number.
static HELD_BACK: Mutex<BTreeMap<u64, Held>> = Mutex::new(BTreeMap::new());

/// Words of `copy` (`me`) put in under writes: `words` (offset, the CPU
/// side's word before, the title's), by offset, all in title page `page`.
/// One already waiting at an offset keeps its first word and takes the new
/// title's (both would go in one dispatch, in no order).
fn held_back_put(copy: u64, me: &std::sync::Weak<Shadow>, page: usize, words: Vec<[u32; 3]>) {
    let mut all = HELD_BACK.lock().unwrap_or_else(|e| e.into_inner());
    let held = all.entry(copy).or_insert_with(|| Held {
        me: me.clone(),
        pending: BTreeMap::new(),
        air: Default::default(),
    });
    let old = held.pending.entry(page).or_default();
    if old.is_empty() {
        *old = words;
        return;
    }
    let mut out = Vec::with_capacity(old.len() + words.len());
    let (mut a, mut b) = (old.iter().peekable(), words.iter().peekable());
    loop {
        match (a.peek(), b.peek()) {
            (Some(x), Some(y)) if x[0] == y[0] => {
                out.push([x[0], x[1], y[2]]);
                a.next();
                b.next();
            }
            (Some(x), Some(y)) if x[0] < y[0] => {
                out.push(**x);
                a.next();
            }
            (_, Some(y)) => {
                out.push(**y);
                b.next();
            }
            (Some(x), None) => {
                out.push(**x);
                a.next();
            }
            (None, None) => break,
        }
    }
    *old = out;
}

/// The copies with words held back that `dirty` does not hold yet, added to
/// it with no ranges (their words go up as triples).
pub(crate) fn held_back_join(dirty: &mut Vec<(Arc<Shadow>, Vec<(usize, usize)>)>) {
    let all = HELD_BACK.lock().unwrap_or_else(|e| e.into_inner());
    for held in all.values().filter(|h| !h.pending.is_empty()) {
        if let Some(shadow) = held.me.upgrade()
            && !dirty.iter().any(|(s, _)| Arc::ptr_eq(s, &shadow))
        {
            dirty.push((shadow, Vec::new()));
        }
    }
}

/// The triples of a copy waiting to go up, taken by the send numbered
/// `sent_as`, which a landing then knows them by; notes of sends every fetch
/// still to be merged came after go.
pub(crate) fn held_back_take(copy: u64, sent_as: u64) -> HeldPages {
    let mut all = HELD_BACK.lock().unwrap_or_else(|e| e.into_inner());
    if all.is_empty() {
        return Vec::new();
    }
    let fetched = RELAY_FETCHED.load(Ordering::Acquire);
    // (Copies let go, and those with nothing left, leave.)
    all.retain(|_, h| {
        while h.air.front().is_some_and(|g| g.0 <= fetched) {
            h.air.pop_front();
        }
        h.me.strong_count() > 0 && !(h.pending.is_empty() && h.air.is_empty())
    });
    let Some(held) = all.get_mut(&copy) else {
        return Vec::new();
    };
    let pending = std::mem::take(&mut held.pending);
    if pending.is_empty() {
        return Vec::new();
    }
    let pending: BTreeMap<usize, Arc<HeldBack>> = pending.into_iter().map(|(page, words)| (page, Arc::new(words))).collect();
    let pages: HeldPages = pending.values().cloned().collect();
    match held.air.back_mut() {
        Some(last) if last.0 == sent_as => {
            // (Taken twice for one send: a page of both is one, by offset.)
            for (page, words) in pending {
                let words = match last.1.remove(&page) {
                    Some(was) => {
                        let mut all = [&was[..], &words[..]].concat();
                        all.sort_by_key(|w| w[0]);
                        Arc::new(all)
                    }
                    None => words,
                };
                last.1.insert(page, words);
            }
        }
        _ => held.air.push_back((sent_as, pending)),
    }
    pages
}

/// Words [`held_back_kept`] left out of landings, since they were last
/// counted.
pub(crate) static HELD_KEPT: AtomicU64 = AtomicU64::new(0);

/// For a landing of `[lo, hi)` (offsets) of `copy`, `fetched_after` the
/// number of the last send ahead of its fetch, `gpu` the fetched bytes from
/// `lo` on: the words held back there whose store had not run when the
/// fetch did and that the card still held as before it (not a shader's
/// write), added to `skip` as offsets. Their CPU side holds the title's.
pub(crate) fn held_back_kept(copy: u64, start: usize, lo: usize, hi: usize, fetched_after: u64, gpu: &[u8], skip: &mut Vec<(usize, usize)>) {
    let all = HELD_BACK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(held) = all.get(&copy) else {
        return;
    };
    let pages = (start + lo) / PAGE..=(start + hi.max(lo + 1) - 1) / PAGE;
    // The word the card held before the first store still to come after
    // the fetch: the earliest send's above it, else the one waiting.
    let mut first: Vec<[u32; 2]> = Vec::new();
    let mut take = |words: &[[u32; 3]]| {
        let from = words.partition_point(|w| (w[0] as usize) < lo);
        first.extend(words[from..].iter().take_while(|w| (w[0] as usize) + 4 <= hi).map(|&[o, c, _]| [o, c]));
    };
    for (_, group) in held.air.iter().filter(|g| g.0 > fetched_after) {
        for (_, words) in group.range(pages.clone()) {
            take(words);
        }
    }
    for (_, words) in held.pending.range(pages) {
        take(words);
    }
    drop(all);
    if first.is_empty() {
        return;
    }
    // (Stable: the earliest of an offset stays first.)
    first.sort_by_key(|w| w[0]);
    first.dedup_by_key(|w| w[0]);
    for [o, c] in first {
        let k = o as usize - lo;
        if let Some(b) = gpu.get(k..k + 4)
            && u32::from_le_bytes([b[0], b[1], b[2], b[3]]) == c
        {
            HELD_KEPT.fetch_add(1, Ordering::Relaxed);
            match skip.last_mut() {
                Some(last) if last.1 == o as usize => last.1 += 4,
                _ => skip.push((o as usize, o as usize + 4)),
            }
        }
    }
}

#[cfg(test)]
mod held_tests {
    use super::*;

    /// A word waiting keeps its first word and takes the latest title's; a
    /// landing fetched before a store leaves out the words still as before
    /// it and lands the others; one fetched after it looks at none.
    #[test]
    fn held_words_are_left_out_of_landings_fetched_before_their_store() {
        // (A copy that is alive: those let go leave at the taking.)
        let data = Box::leak(vec![0u8; 4096].into_boxed_slice());
        let shadow = Shadow::unbacked(0, data.as_mut_ptr(), 4096, false);
        let (copy, me) = (shadow.id(), Arc::downgrade(&shadow));
        // Title page 0 of a copy at 0: offsets 0, 4, 8.
        held_back_put(copy, &me, 0, vec![[0, 10, 11], [4, 20, 21]]);
        held_back_put(copy, &me, 0, vec![[4, 21, 22], [8, 30, 31]]);
        let pending: Vec<[u32; 3]> = HELD_BACK.lock().unwrap()[&copy].pending[&0].clone();
        assert_eq!(pending, vec![[0, 10, 11], [4, 20, 22], [8, 30, 31]]);
        // Fetched before anything went up: 0 as before (left out), 4 a
        // shader's, 8 as before.
        let gpu: Vec<u8> = [10u32, 99, 30].iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut skip = Vec::new();
        held_back_kept(copy, 0, 0, 12, 5, &gpu, &mut skip);
        assert_eq!(skip, vec![(0, 4), (8, 12)]);
        let mut skip = Vec::new();
        held_back_kept(copy, 0, 4, 12, 5, &gpu[4..], &mut skip);
        assert_eq!(skip, vec![(8, 12)]);
        // Taken by send 6: a fetch after send 6 leaves out nothing, one
        // after send 5 still does.
        let pages = held_back_take(copy, 6);
        assert_eq!(pages.iter().map(|p| p.len()).sum::<usize>(), 3);
        let mut skip = Vec::new();
        held_back_kept(copy, 0, 0, 12, 6, &gpu, &mut skip);
        assert!(skip.is_empty());
        held_back_kept(copy, 0, 0, 12, 5, &gpu, &mut skip);
        assert_eq!(skip, vec![(0, 4), (8, 12)]);
        HELD_BACK.lock().unwrap().remove(&copy);
    }
}

/// Bytes alive of plain CPU sides ([`plain_sides`]).
pub(crate) static PLAIN_BYTES: AtomicU64 = AtomicU64::new(0);

/// A CPU side in plain memory of the process ([`plain_sides`]), zeroed as a
/// new buffer is, let go when dropped.
struct PlainSide {
    data: usize,
    size: usize,
    /// With [`sides_prefault`]: a bit per page of 4 KiB, set once the page
    /// was given to the touching thread; empty without.
    touched: Box<[AtomicU64]>,
    /// With [`side_zeros`]: a bit per page of 4 KiB, set before anything is
    /// first stored into the page; empty without. A page whose bit is clear
    /// holds zeros (as the kernel gave it, or never given at all).
    stored: Box<[AtomicU64]>,
}

impl PlainSide {
    /// `size` bytes, or `None` (said) if the system has none.
    fn new(size: u64) -> Option<PlainSide> {
        use windows_sys::Win32::System::Memory as mem;
        let size = usize::try_from(size.max(1)).ok()?;
        // SAFETY: a plain allocation of our own.
        let data = unsafe { mem::VirtualAlloc(std::ptr::null(), size, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) } as usize;
        if data == 0 {
            tracing::warn!("no plain memory of {} KiB for a host copy's CPU side; it takes a buffer the card can read", size >> 10);
            return None;
        }
        PLAIN_BYTES.fetch_add(size as u64, Ordering::Relaxed);
        let touched = if sides_prefault() {
            (0..size.div_ceil(KERNEL_PAGE).div_ceil(64)).map(|_| AtomicU64::new(0)).collect()
        } else {
            Box::default()
        };
        let mut side = PlainSide { data, size, touched, stored: Box::default() };
        if side_zeros() != 0 {
            side.track_zeros();
        }
        Some(side)
    }

    /// Starts [`side_zeros`]' bits: every page never stored.
    fn track_zeros(&mut self) {
        let pages = self.size.div_ceil(KERNEL_PAGE);
        self.stored = (0..pages.div_ceil(64)).map(|_| AtomicU64::new(0)).collect();
        ZERO_CLEAR_PAGES.fetch_add(pages as u64, Ordering::Relaxed);
    }

    /// Whether [`side_zeros`] keeps its bits.
    fn zeros_kept(&self) -> bool {
        !self.stored.is_empty()
    }

    /// Whether page `page` (of 4 KiB, from the side's start) was never
    /// stored into: it holds zeros.
    fn never_stored(&self, page: usize) -> bool {
        self.stored.get(page / 64).is_some_and(|w| w.load(Ordering::Acquire) >> (page % 64) & 1 == 0)
    }

    /// The pages of `[off, off + len)` are about to be stored into (marked
    /// before the first byte goes in).
    fn will_store(&self, off: usize, len: usize) {
        if self.stored.is_empty() || len == 0 || off >= self.size {
            return;
        }
        let new = mark_pages_new(&self.stored, off / KERNEL_PAGE, (off + len).min(self.size).div_ceil(KERNEL_PAGE));
        if new != 0 {
            ZERO_CLEAR_PAGES.fetch_sub(new, Ordering::Relaxed);
            ZERO_STATS[4].fetch_add(new, Ordering::Relaxed);
        }
    }

    /// Whether every page of `[off, off + len)` was stored into already.
    fn all_stored(&self, off: usize, len: usize) -> bool {
        let (first, end) = (off / KERNEL_PAGE, (off + len).min(self.size).div_ceil(KERNEL_PAGE));
        (first..end).all(|page| !self.never_stored(page))
    }

    fn data(&self) -> *mut u8 {
        self.data as *mut u8
    }

    /// The pages of 4 KiB of `[off, off + len)` (offsets in the side), as a
    /// range of page numbers, if any of them was not given to the touching
    /// thread yet: then all of them are marked given.
    fn take_untouched(&self, off: usize, len: usize) -> Option<(usize, usize)> {
        if self.touched.is_empty() || len == 0 || off >= self.size {
            return None;
        }
        let pages = (off / KERNEL_PAGE, (off + len).min(self.size).div_ceil(KERNEL_PAGE));
        mark_pages(&self.touched, pages.0, pages.1).then_some(pages)
    }

    /// Writes the pages `first..end` once each, so that their first write
    /// (a page of zeros the kernel makes on the spot) is taken here and not
    /// by the refresh that copies into them. The write is a locked `or` of 0
    /// into the page's first byte: it changes nothing, so a copy into the
    /// page meanwhile keeps every byte it stores.
    fn touch(&self, first: usize, end: usize) {
        for page in first..end.min(self.size.div_ceil(KERNEL_PAGE)) {
            let at = self.data + page * KERNEL_PAGE;
            // (With [`side_zeros`], a page never stored stays out: what
            // reads it reads zeros without it.)
            if self.zeros_kept() && self.never_stored(page) {
                continue;
            }
            // SAFETY: a byte of our own committed read-write allocation,
            // alive while the side is; an atomic read-modify-write that
            // stores the byte it read.
            unsafe { std::arch::asm!("lock or byte ptr [{at}], 0", at = in(reg) at, options(nostack, preserves_flags)) };
        }
    }
}

/// Sets the bits `first..end` of `bits`; how many of them were clear.
fn mark_pages_new(bits: &[AtomicU64], first: usize, end: usize) -> u64 {
    let end = end.min(bits.len() * 64);
    let mut new = 0u64;
    let mut page = first;
    while page < end {
        let word = page / 64;
        let to = end.min((word + 1) * 64);
        let (lo, hi) = (page % 64, to - word * 64);
        let mask = if hi - lo == 64 { u64::MAX } else { ((1u64 << (hi - lo)) - 1) << lo };
        // (Loaded first: a range all marked, the usual case, stores nothing.)
        if bits[word].load(Ordering::Relaxed) & mask != mask {
            new += u64::from((!bits[word].fetch_or(mask, Ordering::AcqRel) & mask).count_ones());
        }
        page = to;
    }
    new
}

/// Whether pages of plain CPU sides ([`plain_sides`]) that only ever had to
/// hold zeros are left out of the PC's memory (`VICTORY_SIDE_ZEROS=1`; `2`
/// also checks each page left out; off by default: every page as before).
///
/// A plain side is a full-size duplicate of a title buffer, and much of the
/// title's buffers is zeros: run t42-check, VICTORY_MEM_LINE=1, 1915 MB of
/// plain sides, 84.1% of the pages sampled in the working set and 61.5% of
/// those all zeros, some 990 MB of zeros held while the PC is at 98% of its
/// 16 GB (~1000 pages read from the disk a frame). A page of a side was
/// brought in (a page of zeros the kernel makes) the first time anything
/// read or wrote it: the first refresh copied the title's zeros into it,
/// every later refresh compared the title's page with it, the send read it.
///
/// With the switch each side keeps a bit per page of 4 KiB, set before
/// anything is first stored into the page (every store into a side marks
/// it: refreshes, merges under writes, landings, placed copies, pulled
/// blocks). A page whose bit is clear holds zeros, so:
/// - a refresh that would store zeros into it stores nothing (the bytes are
///   alike), and one comparing the title's zeros with it reads nothing (it
///   finds them alike) — the page stays out of the working set, its commit
///   charge as before (`MEM_COMMIT` at the start);
/// - what goes up to the card from it is zeros written into the send's
///   memory, not read from the side ([`Shadow::side_zero_runs`]).
/// The title's bytes are read as before. Exact: a byte left out is a zero
/// in a page that holds zeros; anything else goes the old way. A page that
/// once held other bytes and is zeros again stays in (giving it back,
/// `VirtualFree(MEM_DECOMMIT)` and a new commit, would race the threads
/// that read it without a lock; `MEM_RESET` leaves its bytes undefined).
///
/// `2` (check): each page about to be left out is read first (so it is
/// brought in: no memory saved) and, if a byte is not zero, warned about and
/// taken the old way. The memory line (`VICTORY_MEM_LINE=1`) says what it
/// does: pages never stored (MB), stores and compares left out, bytes sent
/// as zeros, misses of the check.
pub(crate) fn side_zeros() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let mode = match std::env::var("VICTORY_SIDE_ZEROS").as_deref() {
            Ok("1") => 1,
            Ok("2") | Ok("check") => 2,
            _ => 0,
        };
        if mode != 0 {
            tracing::info!("VICTORY_SIDE_ZEROS={mode}: pages of plain CPU sides that only had to hold zeros are left out of memory");
        }
        mode
    })
}

/// Pages of 4 KiB of plain sides alive never stored into ([`side_zeros`]):
/// zeros nothing had to bring in.
pub(crate) static ZERO_CLEAR_PAGES: AtomicU64 = AtomicU64::new(0);

/// Of [`side_zeros`], since last taken: of the next, pages left out by whole
/// copies ([`Shadow::copy`]); pages (or their parts in a range) left out,
/// neither read nor written, by refreshes and merges; bytes sent up as zeros
/// without reading the side; pages the check found not zero; pages marked
/// stored.
pub(crate) static ZERO_STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// [`ZERO_CLEAR_PAGES`] in bytes, and [`ZERO_STATS`] taken.
pub(crate) fn side_zero_counts() -> (u64, [u64; 5]) {
    (
        ZERO_CLEAR_PAGES.load(Ordering::Relaxed) * KERNEL_PAGE as u64,
        ZERO_STATS.each_ref().map(|n| n.swap(0, Ordering::Relaxed)),
    )
}

/// Whether every byte of `bytes` is zero (64 bytes at a time).
fn all_zero(bytes: &[u8]) -> bool {
    let mut chunks = bytes.chunks_exact(256);
    for c in &mut chunks {
        let mut or = [0u64; 4];
        for (i, w) in c.chunks_exact(8).enumerate() {
            or[i % 4] |= u64::from_ne_bytes([w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]]);
        }
        if or[0] | or[1] | or[2] | or[3] != 0 {
            return false;
        }
    }
    chunks.remainder().iter().all(|&b| b == 0)
}

/// Sets the bits `first..end` of `bits`; whether any of them was not set.
fn mark_pages(bits: &[AtomicU64], first: usize, end: usize) -> bool {
    let end = end.min(bits.len() * 64);
    let mut any = false;
    let mut page = first;
    while page < end {
        let word = page / 64;
        let to = end.min((word + 1) * 64);
        let (lo, hi) = (page % 64, to - word * 64);
        let mask = if hi - lo == 64 { u64::MAX } else { ((1u64 << (hi - lo)) - 1) << lo };
        // (Loaded first: a range all marked, the usual case, stores nothing.)
        if bits[word].load(Ordering::Relaxed) & mask != mask {
            any |= bits[word].fetch_or(mask, Ordering::Relaxed) & mask != mask;
        }
        page = to;
    }
    any
}

/// Whether the pages of plain CPU sides ([`plain_sides`]) a refresh is about
/// to copy into are written once by a thread of their own when the refresh
/// is asked for, ahead of the submission that copies (`VICTORY_SIDES_PREFAULT=1`;
/// off by default, to be measured).
///
/// A plain side is fresh memory: each page's first write is a fault in
/// which the kernel finds a page and zeroes it, and with
/// `VICTORY_FAULT_COUNT=2` 7.8% of the plain sides' pages were "not there
/// yet", each to fault on the submitting thread (or the pool's) at its first
/// copy. Only pages of ranges asked for are touched, which the refresh then
/// writes or reads anyway, so the working set holds no page it would not
/// have; the side's commit is the same. Pages are given to the thread once
/// (a bit each); one trimmed out of the working set later faults as before.
pub(crate) fn sides_prefault() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_SIDES_PREFAULT");
        if on {
            tracing::info!("VICTORY_SIDES_PREFAULT=1: pages of plain CPU sides are written once on a thread of their own ahead of their refreshes");
        }
        on
    })
}

/// Of [`sides_prefault`], since the start: pages given to the thread, pages
/// it wrote, its nanoseconds, pages left out because its queue was full.
static PREFAULTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`PREFAULTS`]' counts.
pub(crate) fn prefault_counts() -> [u64; 4] {
    PREFAULTS.each_ref().map(|n| n.load(Ordering::Relaxed))
}

/// Ranges of pages waiting for the touching thread; bounded, so that copies
/// it holds go soon after they are let go.
const PREFAULT_QUEUE: usize = 4096;

/// Gives the pages `first..end` of `shadow`'s plain side to the touching
/// thread (started at the first).
fn prefault_send(shadow: &Arc<Shadow>, first: usize, end: usize) {
    type Job = (Arc<Shadow>, usize, usize);
    static QUEUE: std::sync::OnceLock<Option<std::sync::mpsc::SyncSender<Job>>> = std::sync::OnceLock::new();
    let queue = QUEUE.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<Job>(PREFAULT_QUEUE);
        std::thread::Builder::new()
            .name("victory sides prefault".into())
            .spawn(move || {
                for (shadow, first, end) in rx {
                    let at = std::time::Instant::now();
                    if let Some(plain) = shadow.card.as_ref().and_then(|c| c.plain.as_ref()) {
                        plain.touch(first, end);
                    }
                    PREFAULTS[1].fetch_add((end - first) as u64, Ordering::Relaxed);
                    PREFAULTS[2].fetch_add(at.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
            })
            .ok()
            .map(|_| tx)
    });
    let n = (end - first) as u64;
    match queue.as_ref().map(|q| q.try_send((shadow.clone(), first, end))) {
        Some(Ok(())) => PREFAULTS[0].fetch_add(n, Ordering::Relaxed),
        // (Full, or no thread: those pages fault at their copy, as without.)
        _ => PREFAULTS[3].fetch_add(n, Ordering::Relaxed),
    };
}

impl Drop for PlainSide {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory as mem;
        // SAFETY: our own allocation; the copy that maps it is going, and
        // whatever read it held the copy.
        unsafe { mem::VirtualFree(self.data as _, 0, mem::MEM_RELEASE) };
        PLAIN_BYTES.fetch_sub(self.size as u64, Ordering::Relaxed);
        if self.zeros_kept() {
            let set: u64 = self.stored.iter().map(|w| u64::from(w.load(Ordering::Relaxed).count_ones())).sum();
            ZERO_CLEAR_PAGES.fetch_sub((self.size.div_ceil(KERNEL_PAGE) as u64).saturating_sub(set), Ordering::Relaxed);
        }
    }
}

/// The CPU's side of a copy whose card side is `on_card` (whether that is in
/// the card's own memory): plain memory with [`plain_sides`] and a card side
/// there, else a buffer the card can read. The buffer (if any) and the
/// mapping.
#[allow(clippy::type_complexity)]
fn cpu_side(size: u64, on_card: bool) -> Option<(Option<ID3D12Resource>, Option<PlainSide>, *mut u8)> {
    if on_card && plain_sides()
        && let Some(plain) = PlainSide::new(size)
    {
        let data = plain.data();
        crate::wset::side_pending(data, crate::wset::Kind::Plain);
        return Some((None, Some(plain), data));
    }
    let (buffer, data) = host()?.shared_buffer(size)?;
    crate::wset::side_pending(data, crate::wset::small_kind(size));
    Some((Some(buffer), None, data))
}

/// Whether the host copies of big title buffers are in the card's own
/// memory (on by default since run 75 showed it holds: the BVH skinning
/// list went from 50.5 to 4.5 ms on the card; `VICTORY_CARD_BUFFERS=0`
/// keeps every copy in the PC's memory, as before. Read when a copy is
/// made, so it takes a fresh start).
///
/// Every host copy was a buffer in the PC's memory that the card reads
/// and writes over the bus, so that our code can fill it and compare it.
/// The title's shaders read almost all their buffer data from a few big
/// title buffers (in the gameplay frame of run 69, 190-330 MB of distinct
/// ranges of the 174 MB heap per list against 0-13 MB elsewhere), and a
/// skinning dispatch of ONE group of 32 threads took 1.8 ms on the card
/// (run 70): the time of some 170 loads one after the other, not of the
/// arithmetic.
///
/// With the switch, a title buffer of [`card_limits`]' size or more has two
/// sides. Shaders see `Shadow::buffer`, in the card's memory. The CPU's
/// side (`Card::staging`, what `Shadow::data` maps) takes title memory as
/// before, and the ranges that changed in it are copied to the card's side
/// before each submission (`Host::card_before`). What shaders wrote is
/// found on the card: after the submission's lists a compute pass of ours
/// compares each declared range, by 64 KiB piece, with the card side's
/// bytes from before (`Card::before`), and only the pieces that differ are
/// fetched and merged into title memory, byte by byte as
/// [`Shadow::copy_back`] does (`Host::card_back`, [`Shadow::card_merge`]).
/// No snapshot is taken and nothing is compared on the CPU for such a copy.
///
/// What it assumes is what [`keeps`] assumes: shaders write a copy only in
/// ranges declared as written. A write outside them is seen by later
/// shaders, as before, and goes back to the title the next time a declared
/// range holds its piece (before: never).
pub(crate) fn cards() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_BUFFERS").is_none_or(|v| v != "0"))
}

/// Default `(min_mb, max_mb)` for [`card_limits`] chosen from the adapter's
/// local VRAM budget (`DXGI_QUERY_VIDEO_MEMORY_INFO.Budget`), in bytes.
///
/// - Unknown (`None`, e.g. WARP) or `<= 12 GiB` (8–12 GB cards, whose WDDM
///   budget is below 12 GiB): `(16, 512)` MiB, matching the 12 GB baseline.
/// - `> 12 GiB` and `< 20 GiB` (16 GB cards, whose WDDM budget is typically
///   ~13.5–15.2 GiB): `(4, 2048)` MiB.
/// - `>= 20 GiB` (24–32+ GB cards): `(1, (budget_mb / 4).min(8192))` MiB,
///   capping at 25% of local budget (at most 8 GiB) so "before" twins (up to 2x)
///   still leave headroom for textures and render targets.
fn default_card_limits_mb(local_vram_budget: Option<u64>) -> (u64, u64) {
    let Some(budget_bytes) = local_vram_budget else {
        return (16, 512);
    };
    let budget_mb = budget_bytes >> 20;
    const TWELVE_GIB_MB: u64 = 12 * 1024;
    const TWENTY_GIB_MB: u64 = 20 * 1024;
    if budget_mb <= TWELVE_GIB_MB {
        (16, 512)
    } else if budget_mb < TWENTY_GIB_MB {
        (4, 2048)
    } else {
        (1, (budget_mb / 4).min(8192))
    }
}

/// Resolve `(min_bytes, max_bytes)` from the adapter's local VRAM budget and
/// optional explicit MiB overrides from `VICTORY_CARD_BUFFERS_MIN_MB` /
/// `VICTORY_CARD_BUFFERS_MB`.
fn resolve_card_limits(
    local_vram_budget: Option<u64>,
    min_mb_override: Option<u64>,
    max_mb_override: Option<u64>,
) -> (u64, u64) {
    const MIB: u64 = 1 << 20;
    let (default_min_mb, default_max_mb) = default_card_limits_mb(local_vram_budget);
    let min_bytes = min_mb_override.unwrap_or(default_min_mb).saturating_mul(MIB).max(MIB);
    let max_bytes = max_mb_override.unwrap_or(default_max_mb).saturating_mul(MIB);
    (min_bytes, max_bytes)
}

/// The smallest title buffer whose copy goes to the card's memory, and the
/// most bytes of such copies (their "before" twins not counted: a copy
/// shaders write takes its size twice), both in bytes:
/// `VICTORY_CARD_BUFFERS_MIN_MB` and `VICTORY_CARD_BUFFERS_MB`.
/// Defaults scale with the adapter's local VRAM budget (16 MiB / 512 MiB on
/// `<= 12 GiB` budgets, 4 MiB / 2048 MiB on 16 GB cards, 1 MiB / up to 8192 MiB
/// on `>= 20 GiB` budgets), and explicit env vars always override.
fn card_limits() -> (u64, u64) {
    static LIMITS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *LIMITS.get_or_init(|| {
        let env_mb = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok());
        let vram_budget = crate::host::host().and_then(|h| h.video_memory()).map(|[budget, ..]| budget);
        let (mut min_bytes, max_bytes) = resolve_card_limits(
            vram_budget,
            env_mb("VICTORY_CARD_BUFFERS_MIN_MB"),
            env_mb("VICTORY_CARD_BUFFERS_MB"),
        );
        // `VICTORY_CARD_BUFFERS_MIN_KB` (after fxceless c36971b2) says the
        // least size in KiB, so that it can go under 1 MiB: 64 is every title
        // buffer. Copies under 1 MiB are nearly all there are and few bytes;
        // in the PC's memory every load, store and atomic a shader does on
        // them crosses the bus.
        if let Some(kib) = std::env::var("VICTORY_CARD_BUFFERS_MIN_KB").ok().and_then(|v| v.trim().parse::<u64>().ok())
            && kib > 0
        {
            min_bytes = kib << 10;
        }
        if card_all() {
            min_bytes = 0;
        }
        tracing::info!(
            vram_budget_mb = vram_budget.map(|b| b >> 20),
            card_buffers_min_kb = min_bytes >> 10,
            card_buffers_max_mb = max_bytes >> 20,
            "card buffer limits"
        );
        (min_bytes, max_bytes)
    })
}

/// Bytes alive of copies' card sides, and of their "before" twins.
static CARD_BYTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Bytes of title-memory-by-address (RT BVH) arenas placed in local VRAM.
static BY_ADDRESS_CARD_BYTES: AtomicU64 = AtomicU64::new(0);

/// Local-VRAM buffer breakdown for the HUD: `[card_buffers_and_windows, bvh_arenas]`.
pub(crate) fn vram_breakdown() -> [u64; 2] {
    let bvh = BY_ADDRESS_CARD_BYTES.load(Ordering::Relaxed);
    let win = WINDOW_CARD_BYTES.load(Ordering::Relaxed).saturating_sub(bvh);
    let buf = CARD_BYTES[0].load(Ordering::Relaxed)
        + CARD_BYTES[1].load(Ordering::Relaxed)
        + win
        + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed);
    [buf, bvh]
}

/// Whether the texture queue leaves room on the card for the card copies
/// of title buffers that are not made yet
/// (`VICTORY_CARD_ROOM_FOR_BUFFERS=1`; off by default).
///
/// The copies are made in one burst when the world loads (run 189: 94 of
/// its 95 within two seconds, right before the first world frame), and
/// [`card_for`] makes one only while the card is under eight tenths of its
/// budget. That held as long as the textures picked by index filled the
/// card after the burst. Since the texture queue keeps packed neighbours
/// (52b8060) it fills the card while the world loads: 85% and more at the
/// burst in runs 190 to 192, so one copy of 95 was made, the CPU looked
/// for shader writes in 600 to 720 MB a frame where it had been 30, and
/// the frame went from about 240 to 370-470 ms.
///
/// With the switch, the texture queue's rule (`resource::room`) counts the
/// part of [`card_limits`]' second number that no copy has taken yet as
/// used, and a copy may be made up to nine tenths of the budget: the room
/// it takes was kept for it. After the burst what is kept is what the
/// burst left of the limit (87 MB of 1,024 in run 189).
///
/// On by default from the build after run 199
/// (`VICTORY_CARD_ROOM_FOR_BUFFERS=0`: off, as before). Run 193 had it on and still made 31 copies of 95: the copies
/// and the world's render targets (+1,603 MB) arrive in the same first
/// world frame and raced for the 448 MB left under the line, and a copy
/// turned down is not asked for again (`lookup` asks once), while its room
/// went on being kept (616 MB to the end of the run). So now: the texture
/// queue also keeps room for the targets (`resource::targets_room_kept`),
/// a copy is made up to 97 hundredths of the budget (its room was kept),
/// and the room of a copy turned down is given up ([`CARD_REFUSED`]).
fn card_room_kept_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ROOM_FOR_BUFFERS").is_none_or(|v| v != "0"))
}

/// Title buffers big enough for a copy in the card's memory that were
/// turned down for want of room, since the start, and their bytes: their
/// copies stay in the PC's memory for as long as the title keeps the
/// buffers, so no room is kept for them any more.
static CARD_REFUSED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The bytes of the card's memory the texture queue leaves free for card
/// copies of title buffers not made yet ([`card_room_kept_on`]): 0 with
/// the switch off or without card copies.
pub(crate) fn card_room_kept() -> u64 {
    if !card_room_kept_on() || !cards() {
        return 0;
    }
    // Not more than such copies came to in any session, whatever they may
    // come to: on a card of 24 GB a quarter of its budget was kept for them,
    // 5 GB that never came (941 MB in 97 copies after fifteen minutes), and
    // no texture was made any more with 5 GB of the card free (session
    // play-1125-0127: 1,453 passes refused, the ground and people black).
    const SEEN: u64 = 1 << 30;
    card_limits().1.min(SEEN).saturating_sub(CARD_BYTES[0].load(Ordering::Relaxed) + CARD_REFUSED[1].load(Ordering::Relaxed))
}

/// The copies in the card's memory, each with the title memory it copies
/// (from, to: [`send_copied`] looks only at those that hold its bytes, with
/// [`card_near`]).
static CARDED: Mutex<Vec<(usize, usize, std::sync::Weak<Shadow>)>> = Mutex::new(Vec::new());

/// Whether [`send_copied`] upgrades only the copies in the card's memory
/// whose title memory holds some of the bytes copied (`VICTORY_CARD_NEAR=1`;
/// unset: it makes a list of every one of [`CARDED`], an upgrade each, for
/// each title buffer copy done at submission, as before). From
/// Biskwit/VIctory-reloaded 18d69b1d59 (via bymsec/victory-rx580
/// f2341cb652), its `send_copied` half (the `card_dirty` half is
/// [`touched_listed`] here): 0.55 ms a frame of the lists' steps there with
/// some 3,700 such copies. Off by default until measured here.
fn card_near() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_CARD_NEAR") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_NEAR").is_some_and(|v| v == "1"))
}

/// The copies in the card's memory whose CPU side changed since
/// [`card_dirty`] last took what changed: each once (its `touched` going up
/// puts it here). Locked inside a copy's `dirty`.
static TOUCHED: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());

/// A copy changed that was not put on [`TOUCHED`] (it does not know itself,
/// or the switch was off): [`card_dirty`] looks at every copy once.
static TOUCHED_ALL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Whether [`card_dirty`] takes the changed copies from [`TOUCHED`]
/// (`VICTORY_CARD_TOUCHED=1`; unset: it looks at every copy in the card's
/// memory at each submission, as before: some 3,900 copies 28 times a frame,
/// an upgrade of a weak handle each). The idea is in two sibling forks, both
/// GPL-3.0-or-later as this: trustno1's line 441446d4 (2.5 % of the
/// submitting thread there) and edsuuu 11135bfe (`VICTORY_CARD_TOUCHED`,
/// 27.5 -> 27.9 fps there), whose shape this is: the look at every copy
/// stays, for the switch and for a copy that does not know itself, and the
/// copies are given by address. Off by default: measured here (RX 9070 XT, i7-14700F; runs stp4 and stp5,
/// the five submitting-thread trims alternating every 3 s in one diagnostics
/// run, the cell's window view) the submitting thread's
/// "copies in the card's memory" went from 4.4 to 2.2 ms a frame; the frame stayed
/// at 45.7 ms off / 46.2 on (7 pairs, within +-0.5 ms): what the thread saved
/// it stood waiting for the card instead (5.9 -> 7.8 ms a frame).
fn touched_listed() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_CARD_TOUCHED") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_TOUCHED").is_some_and(|v| v == "1"))
}

/// A copy in the card's memory joins [`CARDED`] and learns its own handle.
fn card_joins(shadow: &Arc<Shadow>) {
    if let Some(card) = &shadow.card {
        let _ = card.me.set(Arc::downgrade(shadow));
    }
    card_pieces::joined(shadow); // `VICTORY_CARD_PIECES`, off by default
    let (start, end) = (shadow.start as usize, (shadow.start + shadow.len) as usize);
    CARDED.lock().unwrap_or_else(|e| e.into_inner()).push((start, end, Arc::downgrade(shadow)));
}

/// A copy's `touched` went up ([`touched_listed`]): it goes on [`TOUCHED`].
fn card_touched(card: &Card) {
    match card.me.get().filter(|_| touched_listed()) {
        Some(me) => TOUCHED.lock().unwrap_or_else(|e| e.into_inner()).push(me.clone()),
        None => TOUCHED_ALL.store(true, Ordering::Release),
    }
}

/// Since the last frame line: bytes copied to card sides and the ranges
/// they were; pieces compared on the card, pieces fetched and their
/// bytes; the waits for the card the fetches added and their microseconds.
pub(crate) static CARD_STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Bytes of buffer copies in the card's memory and in windows (for the
/// memory pressure log, [`crate::residency`]).
pub(crate) fn live_span_bytes() -> u64 {
    CARD_BYTES[0].load(Ordering::Relaxed)
        + WINDOW_CARD_BYTES.load(Ordering::Relaxed)
        + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed)
}

/// [`CARD_STATS`], taken; then the copies in the card's memory, their
/// bytes and their "before" twins' bytes.
pub(crate) fn card_stats() -> [u64; 10] {
    let mut out = [0u64; 10];
    for (i, stat) in CARD_STATS.iter().enumerate() {
        out[i] = stat.swap(0, Ordering::Relaxed);
    }
    out[7] = CARDED.lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|c| c.2.strong_count() > 0).count() as u64;
    out[8] = CARD_BYTES[0].load(Ordering::Relaxed)
        + WINDOW_CARD_BYTES.load(Ordering::Relaxed)
        + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed);
    out[9] = CARD_BYTES[1].load(Ordering::Relaxed);
    out
}

/// The bytes of the hashes kept on the card for a copy of `size` bytes: 16
/// for each 64 KiB piece (a copy that does not start on a piece boundary
/// has one piece more).
pub(crate) fn card_hash_bytes(size: u64) -> u64 {
    (size / PIECE as u64 + 2) * 16
}

/// A buffer of `size` bytes in the card's memory for a title buffer's
/// copy, if the copy is to be there: [`cards`] is on, the size is within
/// [`card_limits`] and below 1 GiB (the compare counts in 32 bits), and the
/// host has what it takes (`Host::card_ready`). With it, whether it is in
/// the card's own memory: [`card_all`]'s small ones are in the PC's, and
/// keep a CPU side the card can read ([`plain_sides`]).
fn card_for(size: u64) -> Option<(ID3D12Resource, bool)> {
    let there = card_room_for(size);
    if there.is_some() || !card_all() || size >= 1 << 30 {
        return there.map(|b| (b, true));
    }
    // Two sides all the same, the card's in the PC's memory.
    let host = host()?;
    if !cards() || !host.card_ready() {
        return None;
    }
    let (buffer, _) = host.shared_buffer(size)?;
    CARD_BYTES[0].fetch_add(size, Ordering::Relaxed);
    Some((buffer, false))
}

/// Whether every title buffer's copy has two sides, however small
/// (`VICTORY_CARD_ALL=1`; off by default).
///
/// A copy with one side, in the PC's memory, is what the card reads while
/// our refreshes write it: a submission that is prepared changes it under
/// the ones in the air ahead of it. The title's CPU does not write what they
/// still read, but its own buffer copies are done by us at preparing
/// (`crate::host::send` has the order of those right for copies with two
/// sides), and so are the bytes put in beside shaders' writes.
fn card_all() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ALL").is_some_and(|v| v == "1"))
}

/// [`card_for`] in the card's own memory.
fn card_room_for(size: u64) -> Option<ID3D12Resource> {
    if !cards() {
        return None;
    }
    let (least, most) = card_limits();
    if size < least || size >= 1 << 30 {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    // Only while the card has room: with this copy on it, a fifth of the
    // budget the system gives us must still be free. Copies are made when
    // the world loads, before the textures fill the card; the texture
    // queue's own rule (`resource::room`: nine tenths of the budget) counts
    // them, so the card's use stays where it was and the textures' share
    // shrinks by the copies' bytes, at most `card_limits`' second number.
    // (With `card_room_kept_on` the texture queue kept this copy's room
    // free, and the copy may go up to the queue's own line.)
    let hundredths = if card_room_kept_on() { 97 } else { 80 };
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 100 * hundredths
    {
        // Said, with the numbers it was decided by: run 193 made 31 copies
        // of 95 and no line named the others. The first 64, then every
        // 32nd.
        let n = CARD_REFUSED[0].fetch_add(1, Ordering::Relaxed) + 1;
        let bytes = CARD_REFUSED[1].fetch_add(size, Ordering::Relaxed) + size;
        if n <= 64 || n.is_multiple_of(32) {
            tracing::info!(
                "no card copy for a title buffer of {} KiB: the card has {} MB in use of a budget of {} MB and a copy is made up to \
                 {} MB; the copies made hold {} MB of at most {} MB; {} buffers turned down so far ({} MB), frame {}",
                size >> 10,
                used >> 20,
                budget >> 20,
                (budget / 100 * hundredths) >> 20,
                CARD_BYTES[0].load(Ordering::Relaxed) >> 20,
                most >> 20,
                n,
                bytes >> 20,
                crate::frame::current()
            );
        }
        return None;
    }
    if CARD_BYTES[0].fetch_add(size, Ordering::Relaxed) + size > most {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let buffer = card_pieces::card_side(host, size);
    if buffer.is_none() {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
    }
    buffer
}

/// The most bytes of windows outside buffers whose copies go to the card's
/// memory (`VICTORY_CARD_WINDOWS_MB`; 0, the default, none).
///
/// Windows are two thirds of the PC memory the card shares (run 104: 861
/// windows, 3,552 MB of 5,400), and every draw that takes vertices, indices
/// or constants from the title's own allocator reads them over the bus.
/// Shaders write none of them (run 91: "0.0 MB compared in 0 ranges of
/// windows"), so a window on the card needs only what a card copy has
/// already: the CPU's side takes title memory as before, and what changed
/// in it goes up before each submission. No hashes, no compare, no fetch,
/// unless a shader does declare a write to it one day.
///
/// A window goes to the card while there is room under this number and
/// while a fifth of the card's budget is free, as title buffers do
/// (`card_for`): textures keep their room, and once they have filled the
/// card later windows stay where they are. The CPU's side stays in the PC's
/// memory, so the memory shared with the card does not shrink by this
/// alone; what moves is what shaders read.
fn window_card_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_CARD_WINDOWS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0) << 20
    })
}

/// Bytes alive of windows' card sides ([`window_card_most`]).
static WINDOW_CARD_BYTES: AtomicU64 = AtomicU64::new(0);

/// A buffer in the card's memory for a window of `size` bytes, if it is to
/// be there ([`window_card_most`]); with it, whether it is in the card's own
/// memory (as [`card_for`]).
fn window_card_for(size: u64) -> Option<(ID3D12Resource, bool)> {
    let there = window_room_for(size);
    if there.is_some() || !windows_own() || !cards() {
        return there.map(|b| (b, true));
    }
    // Two sides all the same, the card's in the PC's memory.
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    let (buffer, _) = host.shared_buffer(size)?;
    WINDOW_CARD_BYTES.fetch_add(size, Ordering::Relaxed);
    Some((buffer, false))
}

/// The most bytes of windows outside buffers that lie in the card's memory
/// and are filled by the CPU through the bus (`VICTORY_WINDOWS_BAR_MB`; unset: 4096
/// with 20 GiB of RAM or less, else 0, none): one buffer (`D3D12_HEAP_TYPE_GPU_UPLOAD`), no CPU's side, no
/// copy to send and no list of changes, unlike [`window_card_most`]. The CPU
/// only writes them, as no shader is declared to write a window; if one were,
/// its snapshot and compare would read through the bus, right but slow. In a
/// captured frame the lists take 26 ms of the card instead of 29, the frame 32
/// instead of 36; filling them costs the CPU what it did.
///
/// Windows go there while a fifth of the card's budget is free, as with
/// [`window_room_for`], which this comes before.
fn window_mapped_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        // Unset: 4096 with 20 GiB of RAM or less, the launcher's value for
        // such hosts, so every start path gets it (After
        // trustno1-coder/VIctory-NVIDIA 158d3177a: Windows lets the card
        // share half the RAM, which windows filled on a 16 GB PC); 0 above.
        std::env::var("VICTORY_WINDOWS_BAR_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(if crate::residency::small_host_ram() { 4096 } else { 0 })
            << 20
    })
}

/// How much of the card's budget may be in use, with a window's bytes,
/// for the window to go to the card's memory ([`window_mapped_for`],
/// [`window_room_for`]), in hundredths (`VICTORY_WINDOWS_BAR_PERCENT`, 92
/// unless set; at most 100).
///
/// It was four fifths, as for title buffers: on a card of 16 GB that
/// turned windows away with 3-4 GB of it free, and they went to memory
/// shared with the card instead, which on a PC of 16 GB was full.
fn window_card_percent() -> u64 {
    static PERCENT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *PERCENT.get_or_init(|| {
        std::env::var("VICTORY_WINDOWS_BAR_PERCENT").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(92).min(100)
    })
}

/// Bytes alive of windows in card memory the CPU maps.
static WINDOW_MAPPED_BYTES: AtomicU64 = AtomicU64::new(0);

/// A buffer for a window of `size` bytes in card memory the CPU maps, if it is
/// to be there ([`window_mapped_most`]).
fn window_mapped_for(size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let most = window_mapped_most();
    if most == 0 {
        return None;
    }
    let host = host()?;
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 100 * window_card_percent()
    {
        return None;
    }
    if WINDOW_MAPPED_BYTES.fetch_add(size, Ordering::Relaxed) + size > most {
        WINDOW_MAPPED_BYTES.fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let made = host.mapped_card_buffer(size, true);
    if made.is_none() {
        WINDOW_MAPPED_BYTES.fetch_sub(size, Ordering::Relaxed);
    }
    made
}

/// The shortest copy of title memory into a copy's side ([`Shadow::copy`],
/// not a window in card memory the CPU maps, already written past the
/// caches) made with streaming stores ([`crate::host::copy_mapped_streamed`]):
/// `usize::MAX` (none) unless `VICTORY_REFRESH_STREAM=1`; then
/// `VICTORY_REFRESH_STREAM_LEAST_KB` KiB, 4 unless set. Off by default, to be
/// measured: the same bytes go in either way.
///
/// Why: the refreshes moved some 50 MB a frame at 2.3 GB/s a thread on the
/// pool, 0.9 on one thread (the split, run s-ask), into sides the CPU does
/// not read again soon (the card's side gets them through the sends, a
/// tenth of them). A plain store first reads each destination line it does
/// not hold; a streaming one does not. Measured by a copy bench (i7-14700F,
/// DDR5, cold ranges): 214 KB 11.8 -> 16.8 GB/s on a P-core, 4.9 -> 7.7 on
/// an E-core; 59 KB 11.4 -> 16.3; 3 KB 8.1 -> 10.5. What it may cost: a
/// later read of those bytes (the sends, a landing's compare) comes from
/// memory instead of the caches.
fn refresh_stream_least() -> usize {
    static LEAST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *LEAST.get_or_init(|| {
        if !crate::switch::on("VICTORY_REFRESH_STREAM") {
            return usize::MAX;
        }
        let kb = std::env::var("VICTORY_REFRESH_STREAM_LEAST_KB").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(4);
        tracing::info!(kb, "VICTORY_REFRESH_STREAM=1: refreshes write copies' sides with streaming stores from {kb} KiB");
        (kb << 10).max(1)
    })
}

/// Bytes of a window in card memory the CPU maps ([`window_mapped_for`]) that
/// a refresh compares at most with title memory before it stores, where a
/// flight of an earlier frame still reads them ([`Shadow::hold_for_flight_reads`]);
/// past that the part is taken as changed (and the refresh waits for the
/// flight). `VICTORY_FLIGHT_READS_BAR_KB`, 16 unless set; `0`: never read.
///
/// Why it is a knob: such memory is read over the bus, uncached. On this
/// PC (RX 9070 XT, resizable BAR) a compare
/// of 16 KiB there took 1.6 ms (4 KiB 0.42 ms) the plain way, 0.32 ms with
/// the streaming loads of [`mapped_differs`]; a wait for the flight may cost
/// less than reading.
fn mapped_compared_most() -> usize {
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_FLIGHT_READS_BAR_KB").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(16) << 10
    })
}

/// Whether [`Shadow::hold_for_flight_reads`] reads a window in card memory the
/// CPU maps with streaming loads ([`mapped_differs`]; on unless
/// `VICTORY_MAPPED_STREAM_READS=0`: the plain compare, as before). The same
/// answer either way; only the time differs (5x less over the bus here, 80x
/// in write-combined memory of the PC, measured by a copy bench).
fn mapped_reads_streamed() -> bool {
    crate::toggled!("VICTORY_MAPPED_STREAM_READS")
}

/// Whether the `title.len()` bytes at `ours` (memory the CPU maps write-combined
/// or uncached, as card memory behind the BAR) differ from `title`, read a
/// line of 64 bytes at a time with streaming loads (`movntdqa`), which fetch
/// the whole line in one transfer where plain loads of such memory make one
/// each, and stopping at the first line that differs.
///
/// # Safety
/// The bytes at `ours` are mapped and readable; so are the 64-byte lines
/// around them (always true: a line lies in one page of 4 KiB). Nothing may
/// hold a Rust reference that writes them meanwhile.
unsafe fn mapped_differs(ours: *const u8, title: &[u8]) -> bool {
    let len = title.len();
    if len == 0 {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the caller's, and the processor has AVX2.
        return unsafe { mapped_differs_avx2(ours, title) };
    }
    // SAFETY: the caller's.
    title != unsafe { std::slice::from_raw_parts(ours, len) }
}

/// # Safety
/// [`mapped_differs`]'s, and AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mapped_differs_avx2(ours: *const u8, title: &[u8]) -> bool {
    use std::arch::x86_64::*;
    let (at, len) = (ours as usize, title.len());
    // (Stores of this thread to the memory still in its write-combining
    // buffers are let out first, as a plain load would see them.)
    _mm_mfence();
    let mut line = at & !63;
    let end = at + len;
    let mut buf = [0u8; 64];
    while line < end {
        // SAFETY: a line holding bytes of the range: mapped (see above),
        // 32-byte aligned halves.
        let (lo, hi) = unsafe { (_mm256_stream_load_si256(line as *const __m256i), _mm256_stream_load_si256((line + 32) as *const __m256i)) };
        let (a, b) = (line.max(at), (line + 64).min(end));
        if a == line && b == line + 64 {
            // A whole line: compared as two halves.
            // SAFETY: `[line - at, line - at + 64)` lies in `title`.
            let differ = unsafe {
                let t = title.as_ptr().add(line - at);
                let x = _mm256_cmpeq_epi8(lo, _mm256_loadu_si256(t.cast()));
                let y = _mm256_cmpeq_epi8(hi, _mm256_loadu_si256(t.add(32).cast()));
                _mm256_movemask_epi8(_mm256_and_si256(x, y)) != -1
            };
            if differ {
                return true;
            }
        } else {
            // SAFETY: a local array of 64 bytes.
            unsafe {
                _mm256_storeu_si256(buf.as_mut_ptr().cast(), lo);
                _mm256_storeu_si256(buf.as_mut_ptr().add(32).cast(), hi);
            }
            if buf[a - line..b - line] != title[a - at..b - at] {
                return true;
            }
        }
        line += 64;
    }
    false
}

#[cfg(test)]
mod mapped_differs_tests {
    use super::mapped_differs;

    #[test]
    fn streamed_compares_answer_as_plain_ones() {
        // Every alignment of start and end around 64-byte lines, equal and
        // with one byte changed at each place (first, last, inside).
        // (Room of a line before and after: whole lines are read.)
        let mut all = vec![0u8; (1 << 14) + 192];
        let skip = 64 + (64 - all.as_ptr() as usize % 64) % 64;
        let ours = &mut all[skip..skip + (1 << 14)];
        for (i, b) in ours.iter_mut().enumerate() {
            *b = (i * 131 + 17) as u8;
        }
        let ours = &*ours;
        for start in [0usize, 1, 3, 31, 32, 33, 63, 64, 65, 100, 4095, 4096] {
            for len in [0usize, 1, 2, 31, 32, 33, 63, 64, 65, 127, 128, 129, 200, 1000, 4096, 4100] {
                if start + len > ours.len() {
                    continue;
                }
                let mut title = ours[start..start + len].to_vec();
                // SAFETY: inside `ours`; the lines around it lie in `all`.
                assert!(!unsafe { mapped_differs(ours.as_ptr().add(start), &title) }, "{start} {len}");
                for k in [0, len / 2, len.saturating_sub(1)] {
                    if k >= len {
                        continue;
                    }
                    title[k] ^= 0x40;
                    // SAFETY: as above.
                    assert!(unsafe { mapped_differs(ours.as_ptr().add(start), &title) }, "{start} {len} {k}");
                    title[k] ^= 0x40;
                }
            }
        }
    }
}

/// Whether windows outside buffers have two sides too, so that submissions
/// in the air read the bytes they were prepared with (`VICTORY_WINDOWS_OWN=1`;
/// off by default: it takes the windows' bytes again, 3.3 GB in capture
/// replay2, and what changes in them under submissions in the air is what the
/// title's CPU writes, which it does not while they read it).
fn windows_own() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOWS_OWN").is_some_and(|v| v == "1"))
}

/// [`window_card_for`] in the card's own memory.
fn window_room_for(size: u64) -> Option<ID3D12Resource> {
    let most = window_card_most();
    if most == 0 || !cards() {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 100 * window_card_percent()
    {
        return None;
    }
    if WINDOW_CARD_BYTES.fetch_add(size, Ordering::Relaxed) + size > most {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let buffer = host.uav_buffer(size);
    if buffer.is_none() {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
    }
    buffer
}

/// What went up, by send: its number, and the offsets, in order and joined
/// (a refresh sends thousands of runs of a few words).
#[derive(Default)]
struct SentRuns(Vec<(u64, Vec<(usize, usize)>)>);

impl SentRuns {
    #[cfg(test)]
    fn note(&mut self, number: u64, ranges: Vec<(usize, usize)>) {
        self.note_joined(number, joined(ranges));
    }

    /// `ranges` are in order and joined.
    fn note_joined(&mut self, number: u64, ranges: Vec<(usize, usize)>) {
        if ranges.is_empty() {
            return;
        }
        match self.0.iter_mut().find(|s| s.0 == number) {
            Some((_, all)) => *all = joined([std::mem::take(all), ranges].concat()),
            None => self.0.push((number, ranges)),
        }
    }

    /// Sends up to `number` are of no use any more.
    fn forget(&mut self, number: u64) {
        self.0.retain(|s| s.0 > number);
    }

    /// Adds to `out` what sends after `number` took of `[from, to)`.
    fn near(&self, number: u64, from: usize, to: usize, out: &mut Vec<(usize, usize)>) {
        for (_, ranges) in self.0.iter().filter(|s| s.0 > number) {
            let first = ranges.partition_point(|r| r.1 <= from);
            out.extend(ranges[first..].iter().take_while(|r| r.0 < to).copied());
        }
    }

    #[cfg(test)]
    fn of(all: &[(usize, usize, u64)]) -> SentRuns {
        let mut sent = SentRuns::default();
        for &(a, b, number) in all {
            sent.note(number, vec![(a, b)]);
        }
        sent
    }
}

/// The copies in the card's memory whose CPU side changed since they were
/// last asked: each with the changed offsets, in order and joined where
/// they touch. The ranges are taken: the caller copies them to the card's
/// side (`Host::card_before`).
///
/// With [`relay`], `sent_as` is the number of the send that takes them
/// (`crate::host`'s order of the queue): each range is noted with it, in
/// the same lock that took it, so that a merge of pieces fetched before
/// that send knows the card did not hold these bytes yet
/// ([`Shadow::card_merge_relay`]). Notes of sends that every fetch still to
/// be merged came after are dropped.
pub(crate) fn card_dirty(sent_as: u64) -> Vec<(Arc<Shadow>, Vec<(usize, usize)>)> {
    card_dirty_from(sent_as, touched_listed())
}

/// [`card_dirty`], from [`TOUCHED`] if `listed`.
fn card_dirty_from(sent_as: u64, listed: bool) -> Vec<(Arc<Shadow>, Vec<(usize, usize)>)> {
    let mut out = Vec::new();
    let fetched = RELAY_FETCHED.load(Ordering::Acquire);
    // What changed in one copy, taken; `None`: the copy is held for the
    // next take (`VICTORY_REFRESH_EARLY`, [`early_hold`]), left touched.
    let take = |shadow: &Arc<Shadow>| -> Option<Vec<(usize, usize)>> {
        let Some(c) = shadow.card.as_ref() else {
            return Some(Vec::new());
        };
        let early = EARLY_ANY.load(Ordering::Acquire);
        if !early && !c.touched.swap(false, Ordering::AcqRel) {
            return Some(Vec::new());
        }
        let mut dirty = c.dirty.lock().unwrap_or_else(|e| e.into_inner());
        if early {
            // (Looked at under the copy's lock, which [`early_hold`] holds
            // while it holds the copy: held, or nothing of the early
            // refreshes is in `dirty` yet.)
            if early_held(shadow.id) {
                return None;
            }
            if !c.touched.swap(false, Ordering::AcqRel) {
                return Some(Vec::new());
            }
        }
        let ranges = joined(std::mem::take(&mut *dirty));
        // (`VICTORY_REFRESH_DOUBLE`: the early refreshes leave these alone
        // while the take reads them, [`Shadow::sides_gaps`].)
        if SIDES_ACTIVE.load(Ordering::Acquire) && !ranges.is_empty() {
            c.next.lock().unwrap_or_else(|e| e.into_inner()).taking.extend_from_slice(&ranges);
        }
        if relay() {
            let mut sent = c.sent.lock().unwrap_or_else(|e| e.into_inner());
            sent.forget(fetched);
            sent.note_joined(sent_as, ranges.clone());
        }
        Some(ranges)
    };
    // Held copies: still touched, put back on the list for the next take.
    let mut skipped: Vec<std::sync::Weak<Shadow>> = Vec::new();
    if listed && !TOUCHED_ALL.load(Ordering::Acquire) {
        // (A copy that goes up after this is on the next list.)
        let list = std::mem::take(&mut *TOUCHED.lock().unwrap_or_else(|e| e.into_inner()));
        for (weak, shadow) in list.iter().filter_map(|w| Some((w, w.upgrade()?))) {
            match take(&shadow) {
                Some(ranges) if !ranges.is_empty() => out.push((shadow, ranges)),
                Some(_) => {}
                None => skipped.push(weak.clone()),
            }
        }
        if !skipped.is_empty() {
            EARLY_SKIPPED.fetch_add(skipped.len() as u64, Ordering::Relaxed);
            TOUCHED.lock().unwrap_or_else(|e| e.into_inner()).extend(skipped);
        }
        out.sort_by_key(|(shadow, _)| shadow.start);
        // The copies that are gone leave the list of all now and then.
        static CALLS: AtomicU64 = AtomicU64::new(0);
        if CALLS.fetch_add(1, Ordering::Relaxed) % 1024 == 0 {
            CARDED.lock().unwrap_or_else(|e| e.into_inner()).retain(|c| c.2.strong_count() > 0);
        }
        return out;
    }
    if listed {
        // Every copy is looked at: the list starts again, before the look
        // (a copy that goes up meanwhile is on it or is seen here).
        TOUCHED_ALL.store(false, Ordering::Release);
        TOUCHED.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
    let mut carded = CARDED.lock().unwrap_or_else(|e| e.into_inner());
    carded.retain(|(_, _, weak)| {
        let Some(shadow) = weak.upgrade() else {
            return false;
        };
        match take(&shadow) {
            Some(ranges) if !ranges.is_empty() => out.push((shadow, ranges)),
            Some(_) => {}
            None => skipped.push(weak.clone()),
        }
        true
    });
    drop(carded);
    if !skipped.is_empty() {
        EARLY_SKIPPED.fetch_add(skipped.len() as u64, Ordering::Relaxed);
        // (Listed: the list was started again above and they are still
        // touched, so nothing would put them on it.)
        if listed {
            TOUCHED.lock().unwrap_or_else(|e| e.into_inner()).extend(skipped);
        }
    }
    out
}

// `VICTORY_REFRESH_EARLY` (`crate::host`'s `early`): the copies whose CPU
// sides the next submission's refreshes, made early, write while this
// submission is prepared and taken.

/// The copies held (by number): their changes are left to the take after
/// the one of the submission being prepared now.
static EARLY_HELD: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);
/// Whether [`EARLY_HELD`] may hold any (the takes look only then).
static EARLY_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Takes that left a held copy for the next one, ever.
static EARLY_SKIPPED: AtomicU64 = AtomicU64::new(0);

fn early_held(id: u64) -> bool {
    EARLY_HELD.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|held| held.contains(&id))
}

/// Holds a copy in the card's memory for the early refreshes: from now
/// until [`early_release`] no take ([`card_dirty`]) takes what changed of
/// it, the next take after the release does. Only a copy with nothing
/// changed and not taken yet (`false` otherwise, and nothing held): so
/// whatever the takes leave of it is what the early refreshes write.
pub(crate) fn early_hold(shadow: &Shadow) -> bool {
    let Some(card) = shadow.card.as_ref() else {
        return false;
    };
    let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
    if !dirty.is_empty() || card.touched.load(Ordering::Acquire) {
        return false;
    }
    let mut held = EARLY_HELD.lock().unwrap_or_else(|e| e.into_inner());
    held.get_or_insert_with(Default::default).insert(shadow.id);
    EARLY_ANY.store(true, Ordering::Release);
    drop(held);
    drop(dirty);
    true
}

/// Lets go of a copy held by [`early_hold`] (the next take takes it).
pub(crate) fn early_let_go(shadow: &Shadow) {
    let mut held = EARLY_HELD.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(set) = held.as_mut() {
        set.remove(&shadow.id);
    }
}

/// Lets go of every copy [`early_hold`] held: the next take takes what
/// the early refreshes changed (their copies are still touched, and on
/// [`TOUCHED`] when it is used).
pub(crate) fn early_release() {
    let mut held = EARLY_HELD.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(set) = held.as_mut() {
        set.clear();
    }
    EARLY_ANY.store(false, Ordering::Release);
}

/// Takes that left a held copy for the next one, ever.
pub(crate) fn early_skipped() -> u64 {
    EARLY_SKIPPED.load(Ordering::Relaxed)
}

// `VICTORY_REFRESH_DOUBLE` (`crate::host`'s `double`): the next submission's
// refreshes made early write CPU sides while this submission is prepared and
// taken. What they change goes up with the take after this one's, and they
// never write what this one's take reads.

/// A copy's notes for the early refreshes (`Card::next`).
#[derive(Default)]
struct SidesNext {
    /// Offsets the early refreshes changed, not on `dirty` yet: they go up
    /// with the take after the one of the submission being prepared
    /// ([`Shadow::sides_next_up`]).
    ranges: Vec<(usize, usize)>,
    /// Offsets the take of the submission being prepared took from `dirty`
    /// while the early refreshes run: it may still be reading them
    /// (`crate::host`'s `send`, the copies made beside), so they are left
    /// alone as `dirty` is ([`Shadow::sides_gaps`]).
    taking: Vec<(usize, usize)>,
}

thread_local! {
    /// On a thread that makes early refreshes, while it makes them
    /// ([`sides_next`]): what it changes goes to `Card::next`.
    static SIDES_NEXT_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether early refreshes may be running (the takes then note what they
/// take, `SidesNext::taking`).
static SIDES_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Early refreshes begin (`true`) or are all done (`false`).
pub(crate) fn sides_active(on: bool) {
    SIDES_ACTIVE.store(on, Ordering::Release);
}

/// Runs `f` (refreshes of copies in the card's memory) as early refreshes:
/// what it changes of CPU sides is noted for the next take
/// ([`Shadow::sides_next_up`]), not for the one of the submission being
/// prepared. Refreshes run so stay on this thread (`Shadow::take_all`).
pub(crate) fn sides_next<R>(f: impl FnOnce() -> R) -> R {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            SIDES_NEXT_HERE.set(self.0);
        }
    }
    let _reset = Reset(SIDES_NEXT_HERE.replace(true));
    f()
}

/// Whether this thread makes early refreshes now ([`sides_next`]).
fn sides_next_here() -> bool {
    SIDES_NEXT_HERE.get()
}

/// `[from, to)` minus `cut` (sorted or not), each of `cut` widened to whole
/// pages of 4 KiB: what is left, in order.
fn outside_pages(from: usize, to: usize, cut: impl Iterator<Item = (usize, usize)>) -> Vec<(usize, usize)> {
    let mut cut: Vec<(usize, usize)> =
        cut.filter(|c| c.0 < c.1).map(|(a, b)| (a / KERNEL_PAGE * KERNEL_PAGE, b.div_ceil(KERNEL_PAGE) * KERNEL_PAGE)).collect();
    cut.sort_unstable();
    let mut out = Vec::new();
    let mut at = from;
    for (a, b) in cut {
        if b <= at {
            continue;
        }
        if a >= to {
            break;
        }
        if a > at {
            out.push((at, a));
        }
        at = b;
        if at >= to {
            break;
        }
    }
    if at < to {
        out.push((at, to));
    }
    out
}

impl Shadow {
    /// The parts of title memory `[from, to)` (cut to the copy) that an
    /// early refresh may write: outside the pages of what changed and was
    /// not taken yet (the take of the submission being prepared reads those)
    /// and of what that take took (it may still be reading them). Empty for
    /// a copy with no side in the card's memory.
    pub(crate) fn sides_gaps(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let Some(card) = &self.card else {
            return Vec::new();
        };
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from >= to {
            return Vec::new();
        }
        let (lo, hi) = (from - start, to - start);
        let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
        let next = card.next.lock().unwrap_or_else(|e| e.into_inner());
        let near = |r: &&(usize, usize)| r.0 < hi.next_multiple_of(KERNEL_PAGE) && r.1 + KERNEL_PAGE > lo;
        let cut: Vec<(usize, usize)> = dirty.iter().filter(near).chain(next.taking.iter().filter(near)).copied().collect();
        drop(next);
        drop(dirty);
        // (Offsets cut on pages of the copy's offsets; a copy starts on a
        // page, but for a chunk by address, where a page is cut a little
        // wider or narrower: what is left out only goes with the next
        // submission's own refresh.)
        outside_pages(lo, hi, cut.into_iter()).into_iter().map(|(a, b)| (a + start, b + start)).collect()
    }

    /// [`Shadow::update`] of each of `parts` (title addresses, in order, apart,
    /// inside the copy): around ranges shaders may write as there, with one
    /// look at the journal for all of them where `VICTORY_GAPS_ONE_ASK`
    /// gives one for the gaps around such ranges. Bytes copied.
    pub(crate) fn update_parts(&self, parts: &[(usize, usize)]) -> usize {
        match parts {
            [] => return 0,
            &[(a, b)] => return self.update(a, b - a),
            _ => {}
        }
        if self.place.is_some() {
            return 0;
        }
        // The title's alias pool, the card's alone (`VICTORY_ALIAS_POOL`).
        if crate::alias_pool::any() {
            let (a, b) = (parts[0].0, parts[parts.len() - 1].1);
            if let Some(bytes) = self.pool_refresh(a, b - a) {
                return bytes;
            }
        }
        if crate::resend::on() || crate::census::on() || !gaps_one_ask() || self.has_owned() {
            return parts.iter().map(|&(a, b)| self.update(a, b - a)).sum();
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (parts[0].0.max(start), parts[parts.len() - 1].1.min(end));
        if from >= to {
            return 0;
        }
        let mut busy = self.pending_in(from, to);
        busy.sort_unstable();
        // The parts, cut around the ranges shaders may write.
        let mut free: Vec<(usize, usize)> = Vec::with_capacity(parts.len() + busy.len());
        for &(a, b) in parts {
            let (mut at, b) = (a.max(start), b.min(end));
            for &(x, y) in &busy {
                if y <= at || x >= b {
                    continue;
                }
                if x > at {
                    free.push((at, x));
                }
                at = at.max(y);
            }
            if at < b {
                free.push((at, b));
            }
        }
        match free.as_slice() {
            [] => 0,
            &[(a, b)] => self.update_free(a, b),
            _ => self.update_free_gaps(&free),
        }
    }

    /// What the early refreshes changed goes on `dirty` (the next take takes
    /// it) and the notes of what the last take took go: bytes put on it.
    pub(crate) fn sides_next_up(&self) -> u64 {
        let Some(card) = &self.card else {
            return 0;
        };
        let mut dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
        let mut next = card.next.lock().unwrap_or_else(|e| e.into_inner());
        next.taking = Vec::new();
        if next.ranges.is_empty() {
            return 0;
        }
        let ranges = std::mem::take(&mut next.ranges);
        drop(next);
        let bytes = ranges.iter().map(|r| (r.1 - r.0) as u64).sum();
        dirty.extend(ranges);
        if !card.touched.swap(true, Ordering::AcqRel) {
            card_touched(card);
        }
        bytes
    }

    /// What the early refreshes changed and is not on `dirty` yet (offsets).
    pub(crate) fn sides_next_ranges(&self) -> Vec<(usize, usize)> {
        self.card.as_ref().map_or_else(Vec::new, |c| c.next.lock().unwrap_or_else(|e| e.into_inner()).ranges.clone())
    }

    /// The CPU side's bytes at offsets `[at, at + len)` (cut to the copy),
    /// for the early refreshes' check.
    pub(crate) fn side_bytes(&self, at: usize, len: usize) -> Vec<u8> {
        let to = at.saturating_add(len).min(self.len as usize);
        if self.place.is_some() || at >= to {
            return Vec::new();
        }
        // SAFETY: inside the copy's mapping; only read.
        unsafe { std::slice::from_raw_parts(self.data.add(at).cast_const(), to - at) }.to_vec()
    }

    /// How many of `bytes` differ from the CPU side's at offset `at` (as
    /// many as are inside the copy are compared).
    pub(crate) fn side_differing(&self, at: usize, bytes: &[u8]) -> usize {
        let to = at.saturating_add(bytes.len()).min(self.len as usize);
        if self.place.is_some() || at >= to {
            return 0;
        }
        // SAFETY: inside the copy's mapping; only read.
        let side = unsafe { std::slice::from_raw_parts(self.data.add(at).cast_const(), to - at) };
        side.iter().zip(bytes).filter(|(a, b)| a != b).count()
    }
}

#[cfg(test)]
mod sides_tests {
    use super::*;

    #[test]
    fn outside_pages_cuts_whole_pages() {
        const P: usize = KERNEL_PAGE;
        assert_eq!(outside_pages(0, 10 * P, std::iter::empty()), vec![(0, 10 * P)]);
        // A word dirty in page 2 takes all of it.
        assert_eq!(outside_pages(0, 10 * P, [(2 * P + 8, 2 * P + 12)].into_iter()), vec![(0, 2 * P), (3 * P, 10 * P)]);
        // Unsorted, overlapping, outside.
        assert_eq!(
            outside_pages(P, 9 * P, [(7 * P, 8 * P + 1), (0, P / 2), (3 * P, 5 * P), (4 * P, 4 * P + 1), (20 * P, 21 * P)].into_iter()),
            vec![(P, 3 * P), (5 * P, 7 * P)]
        );
        // All of it.
        assert!(outside_pages(P + 5, 2 * P, [(P, 2 * P)].into_iter()).is_empty());
        // From and to off pages.
        assert_eq!(outside_pages(100, 3 * P + 7, [(P, P + 1)].into_iter()), vec![(100, P), (2 * P, 3 * P + 7)]);
        // Empty cuts are none.
        assert_eq!(outside_pages(0, P, [(5, 5)].into_iter()), vec![(0, P)]);
    }

    /// The take of the submission being prepared takes what it took without
    /// early refreshes: the ranges and the bytes. The early refresh writes
    /// only outside the pages of `dirty` and `taking`, notes what it changed
    /// on `next`, and that goes on `dirty` afterwards.
    #[test]
    fn an_early_refresh_leaves_the_take_as_it_was() {
        const P: usize = KERNEL_PAGE;
        const PAGES: usize = 6;
        let mut room = vec![1u8; (PAGES + 1) * P];
        let title = (room.as_ptr() as usize).next_multiple_of(P);
        let off = title - room.as_ptr() as usize;
        let mut side = vec![0u8; PAGES * P];
        let copy = Shadow::unbacked(title as u64, side.as_mut_ptr(), side.len() as u64, true);
        // The submission being prepared refreshed page 1: its take is to
        // send it, with the title's 1s.
        copy.take(title + P, title + 2 * P, false);
        // Its take took page 4 already and may be reading it.
        copy.card.as_ref().unwrap().next.lock().unwrap().taking.push((4 * P + 8, 4 * P + 16));
        // The title writes 2s everywhere; the next submission refreshes all.
        room[off..off + PAGES * P].fill(2);
        let gaps = copy.sides_gaps(title, title + PAGES * P);
        assert_eq!(gaps, vec![(title, title + P), (title + 2 * P, title + 4 * P), (title + 5 * P, title + PAGES * P)]);
        // (As the helpers refresh: one call for the gaps.)
        assert_eq!(sides_next(|| copy.update_parts(&gaps)), 4 * P);
        // The take: page 1 alone, still the 1s.
        assert_eq!(copy.take_dirty(), [(P, 2 * P)]);
        assert!(side[P..2 * P].iter().all(|&b| b == 1));
        assert!(side[4 * P..5 * P].iter().all(|&b| b == 0), "a page being taken is left alone");
        assert!(side[..P].iter().chain(&side[2 * P..4 * P]).chain(&side[5 * P..]).all(|&b| b == 2));
        // Not on this thread any more: as before.
        assert!(!sides_next_here());
        let mut next = copy.sides_next_ranges();
        next.sort_unstable();
        assert_eq!(next, vec![(0, P), (2 * P, 4 * P), (5 * P, PAGES * P)]);
        // Once the turn is done, it goes on the next take's notes.
        assert_eq!(copy.sides_next_up(), 4 * P as u64);
        assert!(copy.sides_next_ranges().is_empty());
        assert!(copy.card.as_ref().unwrap().next.lock().unwrap().taking.is_empty());
        let mut dirty = joined(copy.take_dirty());
        dirty.sort_unstable();
        assert_eq!(dirty, vec![(0, P), (2 * P, 4 * P), (5 * P, PAGES * P)]);
        drop(side);
        drop(room);
    }
}

#[cfg(test)]
mod early_tests {
    use super::*;

    /// The holds are the process's: one of these tests at a time.
    static ONE: Mutex<()> = Mutex::new(());

    /// A copy held for the early refreshes is left by every take, still
    /// touched, with what the early refresh changed; one with something not
    /// taken yet is not held; once let go, a take takes it (this test's, or
    /// one of another test's beside it), with nothing lost. Both ways of
    /// finding the copies that changed.
    #[test]
    fn a_held_copy_goes_with_the_take_after_the_release() {
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        for listed in [false, true] {
            const LEN: usize = 4 * PIECE;
            // (Kept for good: the copies stay on the list of all, where other
            // tests' takes may look at them.)
            let title: &mut [u8] = Box::leak(vec![1u8; LEN].into_boxed_slice());
            let side: &mut [u8] = Box::leak(vec![1u8; LEN].into_boxed_slice());
            let start = title.as_ptr() as usize;
            let copy = Shadow::unbacked(start as u64, side.as_mut_ptr(), LEN as u64, true);
            card_joins(&copy);
            assert!(early_hold(&copy));
            // The next submission's refresh, made early.
            title[100] = 9;
            title[PIECE + 7] = 9;
            assert_eq!(copy.copy_changed(start, start + LEN), 2);
            // The takes of the submission being prepared leave it.
            for sent_as in 1..3 {
                let taken = card_dirty_from(sent_as, listed);
                assert!(!taken.iter().any(|(s, _)| Arc::ptr_eq(s, &copy)), "listed {listed}");
            }
            assert_eq!(copy.card_dirty_now(), [(100, 101), (PIECE + 7, PIECE + 8)]);
            // Something not taken: not held.
            let other_side: &mut [u8] = Box::leak(vec![0u8; PIECE].into_boxed_slice());
            let other = Shadow::unbacked(other_side.as_ptr() as u64, other_side.as_mut_ptr(), PIECE as u64, true);
            card_joins(&other);
            other.resend(0, 8);
            assert!(!early_hold(&other));
            early_release();
            // Taken now, by some take.
            let mut gone = false;
            for sent_as in 3..8 {
                let taken = card_dirty_from(sent_as, listed);
                if let Some((_, ranges)) = taken.iter().find(|(s, _)| Arc::ptr_eq(s, &copy)) {
                    assert_eq!(ranges, &[(100, 101), (PIECE + 7, PIECE + 8)]);
                    gone = true;
                    break;
                }
                if copy.card_dirty_now().is_empty() {
                    gone = true;
                    break;
                }
            }
            assert!(gone, "a held copy was lost to the takes (listed {listed})");
            assert_eq!(side, title);
        }
    }

    /// A copy let go alone ([`early_let_go`]) is taken while the others stay
    /// held.
    #[test]
    fn a_copy_let_go_alone_is_taken() {
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        const LEN: usize = PIECE;
        let title: &mut [u8] = Box::leak(vec![3u8; LEN].into_boxed_slice());
        let a_side: &mut [u8] = Box::leak(vec![3u8; LEN].into_boxed_slice());
        let b_side: &mut [u8] = Box::leak(vec![3u8; LEN].into_boxed_slice());
        let start = title.as_ptr() as usize;
        let a = Shadow::unbacked(start as u64, a_side.as_mut_ptr(), LEN as u64, true);
        let b = Shadow::unbacked(start as u64, b_side.as_mut_ptr(), LEN as u64, true);
        card_joins(&a);
        card_joins(&b);
        assert!(early_hold(&a));
        assert!(early_hold(&b));
        title[5] = 4;
        assert_eq!(a.copy_changed(start, start + LEN), 1);
        assert_eq!(b.copy_changed(start, start + LEN), 1);
        early_let_go(&a);
        let taken = card_dirty_from(1, false);
        assert!(!taken.iter().any(|(s, _)| Arc::ptr_eq(s, &b)));
        assert!(taken.iter().any(|(s, _)| Arc::ptr_eq(s, &a)) || a.card_dirty_now().is_empty());
        assert_eq!(b.card_dirty_now(), [(5, 6)]);
        early_let_go(&b);
    }
}

/// Diagnostics (`crate::host::upcheck`, nothing in the air): copies whose
/// pages the write watch and the guards hold for unchanged since they were
/// taken, compared with title memory, `most` bytes a call in turn. `say` gets
/// the copy, the title address of a page that is not the same, the words that
/// differ and the first of them (its address, the copy's value, title
/// memory's). Returns the bytes compared.
pub(crate) fn stale_pages(most: usize, say: &mut dyn FnMut(&Shadow, usize, usize, (usize, u32, u32))) -> usize {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let mut all: Vec<Arc<Shadow>> = buffers_read().values().filter_map(|e| e.shadow.clone()).collect();
    all.extend(LOOSE.read().unwrap_or_else(|e| e.into_inner()).values().cloned());
    all.retain(|s| s.place.is_none() && s.watched.load(Ordering::Relaxed) == 1);
    all.sort_by_key(|s| s.id);
    let next = NEXT.load(Ordering::Relaxed);
    let turn = all.partition_point(|s| s.id < next);
    let mut done = 0;
    let mut title = vec![0u8; PAGE];
    for shadow in all[turn..].iter().chain(&all[..turn]) {
        if done >= most {
            NEXT.store(shadow.id, Ordering::Relaxed);
            break;
        }
        let (start, end) = (shadow.start as usize, (shadow.start + shadow.len) as usize);
        // (What it finds written stays noted for the next refresh.)
        let Some((_, written)) = crate::watch::writes(start, end, true) else {
            continue;
        };
        let written: std::collections::HashMap<usize, u64> = written.into_iter().collect();
        let copied = shadow.copied.lock().unwrap_or_else(|e| e.into_inner()).pages.clone();
        for (i, &at) in copied.iter().enumerate() {
            let page = start / PAGE + i;
            if at == 0 || written.get(&page).is_some_and(|&w| w > at) {
                continue;
            }
            let (lo, hi) = ((page * PAGE).max(start), ((page + 1) * PAGE).min(end));
            let title = &mut title[..hi - lo];
            if !crate::host::read_into(lo as *const u8, title) {
                continue;
            }
            done += hi - lo;
            // SAFETY: inside the mapping; nothing is in the air and the
            // submission lock is held.
            let held = unsafe { std::slice::from_raw_parts(shadow.data.add(lo - start).cast_const(), hi - lo) };
            if held == title {
                continue;
            }
            let word = |b: &[u8], k: usize| u32::from_le_bytes([b[k], b[k + 1], b[k + 2], b[k + 3]]);
            let differ: Vec<usize> = (0..(hi - lo) & !3).step_by(4).filter(|&k| word(held, k) != word(title, k)).collect();
            // Written meanwhile: not stale, and the next refresh sees it.
            let again = crate::watch::writes(lo, hi, true).is_none_or(|(_, w)| w.iter().any(|&(p, w)| p == page && w > at));
            if let Some(&k) = differ.first()
                && !again
            {
                say(shadow, lo, differ.len(), (lo + k, word(held, k), word(title, k)));
            }
        }
    }
    done
}

/// Copies of memory (from, to, bytes: apart), on several threads if they are
/// many.
pub(crate) fn copy_all(copies: Vec<(usize, usize, usize)>) {
    let bytes: usize = copies.iter().map(|c| c.2).sum();
    if bytes > 4 << 20 {
        wide(copy_jobs(copies));
        return;
    }
    for (src, dst, len) in copies {
        // SAFETY: the caller's ranges.
        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
    }
}

/// A title buffer copy was done on the CPU into `[dst, dst + len)`: all of it
/// goes up to the copies in the card's memory that hold it, whether their
/// CPU side held the same before or not. Left out is what shaders in the air
/// may be writing (such a copy waits for them, or is done on the card).
pub(crate) fn send_copied(dst: usize, len: usize) {
    let copies = if card_near() {
        let end = dst + len;
        let carded = CARDED.lock().unwrap_or_else(|e| e.into_inner());
        carded.iter().filter(|c| c.0 < end && dst < c.1).filter_map(|c| c.2.upgrade()).collect()
    } else {
        carded_copies()
    };
    for shadow in copies {
        let (start, end) = (shadow.start as usize, (shadow.start + shadow.len) as usize);
        let (from, to) = (dst.max(start), (dst + len).min(end));
        if from >= to {
            continue;
        }
        // From edsuuu/VI-BR-PORT 8f09bda62: no lock when no range is declared.
        let busy = shadow.pending_in(from, to);
        for (a, b) in outside(from, to, busy) {
            shadow.copy(a, b);
        }
    }
}

/// The copies in the card's memory (diagnostics: `crate::host::upcheck`).
pub(crate) fn carded_copies() -> Vec<Arc<Shadow>> {
    CARDED.lock().unwrap_or_else(|e| e.into_inner()).iter().filter_map(|c| c.2.upgrade()).collect()
}

/// Ranges in order, those that overlap or touch as one.
fn joined(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    // (The sort that finds what is in order already: they come as a few
    // stretches of tens of thousands in order, put behind one another.)
    ranges.sort();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (from, to) in ranges {
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    out
}

/// Runs of pieces to hash again (`Host::card_before`), those that overlap
/// or touch as one, in order: every piece of `runs` is in the result once
/// and no other piece is. Ranges sent up lie close together (514 a frame
/// for 87 MB in run 102), and each had a pass of its own over its pieces,
/// so a piece that held several ranges was hashed once for each.
pub(crate) fn joined_piece_runs(mut runs: Vec<CardSpan>) -> Vec<CardSpan> {
    runs.sort_unstable_by_key(|r| r.first);
    let mut out: Vec<CardSpan> = Vec::new();
    for run in runs {
        match out.last_mut() {
            Some(last) if run.first <= last.first + last.pieces => {
                last.pieces = last.pieces.max(run.first + run.pieces - last.first);
                last.to = last.to.max(run.to);
            }
            _ => out.push(run),
        }
    }
    out
}

/// A declared range of a copy in the card's memory, as the compare on the
/// card takes it: its offsets in the copy, its first 64 KiB piece (pieces
/// are cut at multiples of 64 KiB of title memory; piece 0 holds offset
/// 0), how many pieces hold it, and where the copy starts in piece 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardSpan {
    pub(crate) from: u32,
    pub(crate) to: u32,
    pub(crate) first: u32,
    pub(crate) pieces: u32,
    pub(crate) skew: u32,
}

/// [`CardSpan`] for offsets `[from, to)` (`from < to`) of a copy of title
/// memory from `start` on.
fn card_span_of(start: usize, from: usize, to: usize) -> CardSpan {
    let pieces = pieces_of(start, from, to);
    CardSpan {
        from: from as u32,
        to: to as u32,
        first: pieces.start as u32,
        pieces: pieces.len() as u32,
        skew: (start % PIECE) as u32,
    }
}

/// The offsets of piece `i` of `span` that lie in the span, for a copy of
/// `len` bytes of title memory from `start` on: what is fetched and merged
/// of a piece the compare found differing.
fn card_piece_of(start: usize, len: usize, span: &CardSpan, i: u32) -> (usize, usize) {
    let (lo, hi) = piece_at(start, len, (span.first + i) as usize);
    (lo.max(span.from as usize), hi.min(span.to as usize))
}

/// The offsets [`Shadow::card_hashed`] gives, for a card's buffer of `size`
/// bytes for title memory from `start` on.
fn card_hashed_of(start: usize, size: usize, piece: usize) -> (usize, usize) {
    let (lo, hi) = piece_at(start, size, piece);
    (lo & !15, hi.next_multiple_of(16))
}

/// Pieces of `ranges` as sorted disjoint runs (`from`/`to` are piece-aligned
/// bounds, unused by sync rehash passes): the bitset join the batched passes'
/// [`joined_piece_runs`] is checked against.
// From readmet3xt-lab/foxhound 03cd74753 and 6c427edb9
#[cfg(test)]
fn card_piece_runs_of(start: usize, len: usize, ranges: &[(usize, usize)]) -> Vec<CardSpan> {
    if ranges.is_empty() || len == 0 {
        return Vec::new();
    }
    let first_base = start / PIECE;
    let total_pieces = (start + len - 1) / PIECE - first_base + 1;
    let words = total_pieces.div_ceil(64);
    let mut bits = vec![0u64; words];
    for &(a, b) in ranges {
        let to = b.min(len);
        if to == 0 {
            continue;
        }
        let from = a.min(to - 1);
        let p0 = (start + from) / PIECE - first_base;
        let p1 = (start + to - 1) / PIECE - first_base;
        if p0 == p1 {
            bits[p0 / 64] |= 1u64 << (p0 & 63);
        } else {
            let w0 = p0 / 64;
            let w1 = p1 / 64;
            if w0 == w1 {
                let count = p1 - p0 + 1;
                let mask = if count == 64 { u64::MAX } else { ((1u64 << count) - 1) << (p0 & 63) };
                bits[w0] |= mask;
            } else {
                bits[w0] |= u64::MAX << (p0 & 63);
                for w in &mut bits[w0 + 1..w1] {
                    *w = u64::MAX;
                }
                let tail = (p1 & 63) + 1;
                bits[w1] |= if tail == 64 { u64::MAX } else { (1u64 << tail) - 1 };
            }
        }
    }
    let skew = (start % PIECE) as u32;
    let mut out = Vec::new();
    let mut run_start: Option<usize> = None;
    let emit = |out: &mut Vec<CardSpan>, s: usize, end: usize| {
        let (lo, _) = piece_at(start, len, s);
        let (_, hi) = piece_at(start, len, end - 1);
        out.push(CardSpan {
            from: lo as u32,
            to: hi as u32,
            first: s as u32,
            pieces: (end - s) as u32,
            skew,
        });
    };
    for (wi, &word) in bits.iter().enumerate() {
        let base = wi * 64;
        if word == 0 {
            if let Some(s) = run_start.take() {
                emit(&mut out, s, base);
            }
            continue;
        }
        if word == u64::MAX {
            if run_start.is_none() {
                run_start = Some(base);
            }
            continue;
        }
        let mut rem = word;
        while rem != 0 {
            let tz = rem.trailing_zeros() as usize;
            let ones = (rem >> tz).trailing_ones() as usize;
            let seg_lo = base + tz;
            let seg_hi = seg_lo + ones;
            match run_start {
                Some(s) if seg_lo == base => {
                    if seg_hi < base + 64 {
                        emit(&mut out, s, seg_hi);
                        run_start = None;
                    }
                }
                Some(s) => {
                    emit(&mut out, s, base);
                    if seg_hi == base + 64 {
                        run_start = Some(seg_lo);
                    } else {
                        emit(&mut out, seg_lo, seg_hi);
                        run_start = None;
                    }
                }
                None => {
                    if seg_hi == base + 64 {
                        run_start = Some(seg_lo);
                    } else {
                        emit(&mut out, seg_lo, seg_hi);
                    }
                }
            }
            if tz + ones >= 64 {
                break;
            }
            rem &= u64::MAX << (tz + ones);
        }
    }
    if let Some(s) = run_start {
        emit(&mut out, s, total_pieces);
    }
    out
}

#[cfg(test)]
mod card_tests {
    use super::{CardSpan, PIECE, card_hash_bytes, card_hashed_of, card_piece_of, card_piece_runs_of, card_span_of, joined, joined_piece_runs};

    /// The compare writes a piece's hash at 16 bytes times its number and
    /// its root view has no bounds; with `VICTORY_SMALL_PACK` the bytes
    /// past a copy's hashes are another copy's slot, so every piece of every
    /// copy has to lie in [`card_hash_bytes`] of its card side, whatever its
    /// skew, for card sides of the copy's own length and of it rounded up to
    /// 64 KiB. From zortos293/XSEmu 574de6dd.
    #[test]
    fn small_pack_hash_slot_holds_every_piece_of_its_copy() {
        let piece = PIECE as u64;
        for skew in [0, 16, 4096, piece / 2, piece - 16, piece - 1] {
            for len in [1, 15, 16, 288, piece - 1, piece, piece + 1, 2 * piece - 16, 3 * piece + 5, 6 << 20, (64 << 20) - 1] {
                let start = 7 * PIECE + skew as usize;
                for size in [len, len.next_multiple_of(piece)] {
                    let whole = card_span_of(start, 0, len as usize);
                    let end = u64::from(whole.first + whole.pieces) * 16;
                    assert!(end <= card_hash_bytes(size), "skew {skew} len {len} size {size}: {end}");
                    for run in card_piece_runs_of(start, len as usize, &[(0, len as usize)]) {
                        assert!(u64::from(run.first + run.pieces) * 16 <= card_hash_bytes(size));
                    }
                    // The hashed span of every piece of the card side.
                    let last = card_span_of(start, size as usize - 1, size as usize);
                    assert!(u64::from(last.first + last.pieces) * 16 <= card_hash_bytes(size));
                }
            }
        }
    }

    #[test]
    fn card_piece_runs_bitset_matches_joined_piece_runs() {
        let check = |start: usize, len: usize, ranges: &[(usize, usize)]| {
            let want: Vec<(u32, u32)> = joined_piece_runs(
                ranges
                    .iter()
                    .filter_map(|&(a, b)| {
                        let to = b.min(len);
                        (to > 0).then(|| card_span_of(start, a.min(to - 1), to))
                    })
                    .collect(),
            )
            .into_iter()
            .map(|s| (s.first, s.pieces))
            .collect();
            let got: Vec<(u32, u32)> = card_piece_runs_of(start, len, ranges)
                .into_iter()
                .map(|s| (s.first, s.pieces))
                .collect();
            assert_eq!(got, want, "start={start:#x} len={len:#x} ranges={ranges:?}");
        };

        let start = 0x1000_1234usize;
        let len = PIECE * 200 + 777;
        check(
            start,
            len,
            &[
                (0, 16),
                (PIECE * 63 - 10, PIECE * 65 + 20),
                (PIECE * 66, PIECE * 135),
                (PIECE * 199, len + 1024),
                (PIECE * 3, PIECE * 3 + 4),
                (PIECE * 4, PIECE * 4 + 4),
                (PIECE * 3 + 12, PIECE * 3 + 16),
            ],
        );
        assert!(card_piece_runs_of(start, len, &[]).is_empty());
        assert!(card_piece_runs_of(start, 0, &[(0, 16)]).is_empty());
        assert!(card_piece_runs_of(start, len, &[(0, 0), (16, 0)]).is_empty());

        // `skew == 0`, `total_pieces % 64 == 0` with last bit set, full 64-bit
        // single-word run (`count == 64`), and odd `a >= b` / `a >= len` inputs.
        check(0x2000_0000, PIECE * 128, &[(0, PIECE * 64), (PIECE * 127, PIECE * 128)]);
        check(0x2000_0000, PIECE * 64, &[(0, PIECE * 64)]);
        check(0x2000_0000, PIECE * 64, &[(PIECE * 10, PIECE * 5), (PIECE * 90, PIECE * 99), (0, 0)]);

        // Fixed-seed randomized parity against `card_span_of` + `joined_piece_runs`.
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng as usize
        };
        for &(s, l) in &[
            (0x1000_0000usize, PIECE * 64),
            (0x1000_0000, PIECE * 128),
            (0x1000_1234, PIECE * 127 + 1),
            (0x1000_fff0, PIECE * 193 + 33),
            (0x0, PIECE * 3),
        ] {
            for _ in 0..32 {
                let n = next() % 24;
                let mut ranges = Vec::with_capacity(n);
                for _ in 0..n {
                    let a = next() % (l + PIECE * 2);
                    let b = match next() % 6 {
                        0 => a.saturating_add(next() % (PIECE * 80) + 1),
                        1 => next() % (l + PIECE * 2) + 1,
                        _ => a.saturating_add(next() % (PIECE * 3) + 1),
                    };
                    ranges.push((a, b));
                }
                check(s, l, &ranges);
            }
        }
    }

    /// Joined runs hold every piece of the runs given, once, and no other.
    #[test]
    fn piece_runs_join_without_losing_or_adding_pieces() {
        let run = |first: u32, pieces: u32| CardSpan {
            from: first * 65536,
            to: (first + pieces) * 65536,
            first,
            pieces,
            skew: 7,
        };
        let runs = vec![run(40, 1), run(3, 2), run(4, 1), run(5, 3), run(40, 1), run(9, 1), run(41, 2), run(100, 1)];
        let mut wanted: Vec<u32> = runs.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        wanted.sort_unstable();
        wanted.dedup();
        let joined = joined_piece_runs(runs);
        let got: Vec<u32> = joined.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        assert_eq!(got, wanted);
        assert_eq!(joined.iter().map(|r| (r.first, r.pieces)).collect::<Vec<_>>(), [(3, 5), (9, 1), (40, 3), (100, 1)]);
        assert!(joined.iter().all(|r| r.skew == 7));
        assert!(joined_piece_runs(Vec::new()).is_empty());
    }

    /// The offsets the compare's shader takes for a piece (`CARD_COMPARE`
    /// in host.rs), before it widens them to 16 bytes.
    fn shader_piece(span: &CardSpan, i: u32) -> (u32, u32) {
        let piece = span.first + i;
        let lo = piece * 65536;
        let lo = if lo > span.skew { lo - span.skew } else { 0 };
        let hi = (piece + 1) * 65536 - span.skew;
        (lo.max(span.from), hi.min(span.to))
    }

    /// The pieces of a span cover it without gaps, and the shader's
    /// arithmetic names the same bytes as ours.
    #[test]
    fn the_shader_and_the_merge_cut_the_same_pieces() {
        for start in [0usize, 4096, PIECE - 16, PIECE, 3 * PIECE + 0x1f00, 0xd_b790_df00] {
            let len = 5 * PIECE + 4096;
            for (from, to) in [(0, len), (0, 1), (16, PIECE), (PIECE - 4, PIECE + 4), (2 * PIECE, len), (12345, 4 * PIECE + 7)] {
                let span = card_span_of(start, from, to);
                let mut at = from;
                for i in 0..span.pieces {
                    let (lo, hi) = card_piece_of(start, len, &span, i);
                    assert_eq!(lo, at, "{start:#x} {from} {to} piece {i}");
                    assert!(hi > lo && hi - lo <= PIECE);
                    assert_eq!(shader_piece(&span, i), (lo as u32, hi as u32), "{start:#x} {from} {to} piece {i}");
                    at = hi;
                }
                assert_eq!(at, to, "{start:#x} {from} {to}");
            }
        }
    }

    /// Changed ranges are joined where they overlap or touch, and only there.
    /// What is fetched of a piece to hash it is what the shader hashes.
    #[test]
    fn a_piece_is_hashed_here_as_on_the_card() {
        for start in [0usize, 0x10_0000, 0xd_5edb_c780, 0x12_3456_7008] {
            for size in [1usize << 16, 5 << 16, 0x20_0000] {
                let span = card_span_of(start, 0, size);
                for i in 0..span.pieces {
                    // As `CARD_COMPARE` has it.
                    let (piece, skew, size) = (span.first + i, span.skew, size as u32);
                    let lo = (piece * 65536).saturating_sub(skew);
                    let hi = ((piece + 1) * 65536 - skew).min(size);
                    let shader = (lo & !15, (hi + 15) & !15);
                    let here = card_hashed_of(start, size as usize, piece as usize);
                    assert_eq!((here.0 as u32, here.1 as u32), shader, "start {start:#x} size {size:#x} piece {piece}");
                }
            }
        }
    }

    #[test]
    fn ranges_join_where_they_touch() {
        assert_eq!(joined(vec![(8, 12), (0, 4), (4, 6), (10, 20), (30, 31)]), [(0, 6), (8, 20), (30, 31)]);
        assert!(joined(Vec::new()).is_empty());
    }
}

/// Whether the copy-back of what shaders wrote runs on a thread of its own,
/// beside the submitting thread and outside the submission lock
/// (`VICTORY_RELAY=1` or `2`; off by default; not with kept snapshots,
/// [`keeps`]). `crate::host::relay` says what it does; here it changes
/// what a copy keeps:
///
/// - the ranges shaders may be writing are counted per submission
///   ([`Flights`]): a range two flights declared stays closed to refreshes
///   until both have been copied back;
/// - the merge of what the card wrote never stores into memory the card
///   may be writing ([`merge_piece`]): what it learns goes into title
///   memory and into the copy's reference (the snapshot, or the CPU's side
///   of a copy in the card's memory), under that reference's lock;
/// - what goes up to a copy in the card's memory is numbered
///   ([`card_dirty`]), so that a merge can tell the title's bytes the card
///   had not received from bytes the card wrote.
pub(crate) fn relay() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default (stage 2, `crate::host::relay_exact`); `VICTORY_RELAY=0`
    // turns it off, `=1` asks for the first stage.
    // The crate's own tests run without it unless they ask: several of
    // them look at title memory right after a submission, which the
    // relay's landing thread may still be writing.
    *ON.get_or_init(|| std::env::var("VICTORY_RELAY").map_or(!cfg!(test), |v| v == "1" || v == "2") && !keeps())
}

/// The submission being prepared (its number among those started): what
/// [`Shadow::writing`] counts a declared range for ([`Flights`]).
static PREPARED: AtomicU64 = AtomicU64::new(0);

/// A submission's preparing begins (`crate::host`, under the submission
/// lock).
pub(crate) fn preparing(number: u64) {
    PREPARED.store(number, Ordering::Relaxed);
}

/// With [`relay`]: the number of the last send of changed ranges to the
/// card (`crate::host`'s order of the queue) that every fetch still to be
/// merged came after. Notes of sends up to it are of no use any more.
static RELAY_FETCHED: AtomicU64 = AtomicU64::new(0);

/// A fetch sent after send `number` is the oldest one that may still be
/// merged ([`RELAY_FETCHED`]).
pub(crate) fn relay_fetched(number: u64) {
    RELAY_FETCHED.fetch_max(number, Ordering::AcqRel);
}

/// With [`relay`]: how many submissions that are not copied back yet
/// declared each range shaders may be writing (range, count, the last
/// submission that declared it).
///
/// Without it a range declared by two flights was one entry, and the end
/// of the first flight's copy-back removed it while the second was still
/// writing: the next refresh would have put title bytes over what the
/// second flight's shaders were writing.
#[derive(Default)]
struct Flights(std::collections::HashMap<(usize, usize), (u32, u64)>);

impl Flights {
    /// Submission `number` declares `range`: counted once for it, however
    /// often it declares it.
    fn declare(&mut self, range: (usize, usize), number: u64) {
        let f = self.0.entry(range).or_insert((0, number));
        if f.0 == 0 || f.1 != number {
            *f = (f.0 + 1, number);
        }
    }

    /// One submission that declared `ranges` (each once) is copied back:
    /// the ranges no other submission still holds, in order.
    fn done(&mut self, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut free = Vec::new();
        for range in ranges {
            match self.0.get_mut(range) {
                Some(f) if f.0 > 1 => f.0 -= 1,
                Some(_) => {
                    self.0.remove(range);
                    free.push(*range);
                }
                // Not counted (declared before anything counted): free.
                None => free.push(*range),
            }
        }
        free.sort_unstable();
        free
    }
}

/// The relay's merge of a stretch of a copy ([`relay`]). `now` is what the
/// card's memory holds, read once; `held` is the copy's reference for the
/// stretch (its snapshot, or the CPU's side of a copy in the card's
/// memory): what the card's memory held when it was last looked at;
/// `title` is title memory as just read. Every byte the card changed
/// (`now` differs from `held`) goes into `title` and into `held`; every
/// other byte of both stays as it is, so a byte the title wrote and the
/// card did not keeps the title's value. Whether `title` changed.
///
/// Nothing is stored into `now`'s source: the card may be writing it for a
/// later flight at this moment, and a store there, even of the value just
/// read, could undo that write. (The merge of a waited-for submission
/// stores every byte of a differing stretch back into the copy.)
fn merge_piece(now: &[u8], held: &mut [u8], title: &mut [u8]) -> bool {
    let mut differs = 0u8;
    for ((n, h), t) in now.iter().zip(held.iter_mut()).zip(title.iter_mut()) {
        let wrote = if *n != *h { 0xffu8 } else { 0 };
        let merged = (*t & !wrote) | (*n & wrote);
        differs |= merged ^ *t;
        *t = merged;
        *h = (*h & !wrote) | (*n & wrote);
    }
    differs != 0
}

/// `[from, to)` without the ranges of `skip`, in order.
fn outside(from: usize, to: usize, mut skip: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    skip.sort_unstable();
    let mut out = Vec::new();
    let mut at = from;
    for (a, b) in skip {
        if b <= at {
            continue;
        }
        if a >= to {
            break;
        }
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
    }
    if at < to {
        out.push((at, to));
    }
    out
}

/// [`outside`] for `skip` in order and joined ([`joined`]): `[from, to)`
/// without them, as offsets from `from`, into `out`. The first range that
/// reaches past `from` is found by a binary search, not by a pass over all
/// (trustno1-coder/VIctory-NVIDIA 225cba4e6).
fn outside_sorted_into(from: usize, to: usize, skip: &[(usize, usize)], out: &mut Vec<(usize, usize)>) {
    out.clear();
    let mut at = from;
    let first = skip.partition_point(|&(_, b)| b <= from);
    for &(a, b) in &skip[first..] {
        if a >= to {
            break;
        }
        if a > at {
            out.push((at - from, a - from));
        }
        at = at.max(b);
    }
    if at < to {
        out.push((at - from, to - from));
    }
}

#[cfg(test)]
mod relay_tests {
    use super::{Flights, changed_runs, joined, merge_piece, outside, outside_sorted_into};

    /// Over joined ranges, the same parts as [`outside`].
    #[test]
    fn outside_sorted_into_matches_outside() {
        let raw = vec![(150, 200), (50, 120), (110, 140), (260, 300), (20, 40)];
        let sorted = joined(raw.clone());
        let mut out = Vec::new();
        for (from, to) in [(0, 320), (40, 260), (100, 210), (140, 150), (300, 400), (120, 121)] {
            outside_sorted_into(from, to, &sorted, &mut out);
            let expected: Vec<(usize, usize)> =
                outside(from, to, raw.clone()).into_iter().map(|(a, b)| (a - from, b - from)).collect();
            assert_eq!(out, expected, "range {from}..{to}");
        }
        outside_sorted_into(64, 128, &[], &mut out);
        assert_eq!(out, vec![(0, 64)]);
    }

    /// A range two flights declared is free only when both are done, in
    /// either order; a submission that declares it many times counts once.
    #[test]
    fn a_range_stays_closed_until_every_flight_that_declared_it_is_done() {
        let (a, b) = ((0x1000, 0x2000), (0x1800, 0x3000));
        let mut flights = Flights::default();
        for _ in 0..3 {
            flights.declare(a, 7);
        }
        flights.declare(b, 7);
        flights.declare(a, 8);
        // Flight 7 lands: `a` is still flight 8's, `b` was only flight 7's.
        assert_eq!(flights.done(&[a, b]), vec![b]);
        // Declared again meanwhile by a third.
        flights.declare(a, 9);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        assert!(flights.0.is_empty());
        // The later flight first: the same.
        flights.declare(a, 1);
        flights.declare(a, 2);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        // A range never counted is free at once.
        assert_eq!(flights.done(&[b]), vec![b]);
    }

    /// The merge moves exactly the bytes the card changed, into title
    /// memory and into the reference, and stores nothing else.
    #[test]
    fn the_merge_stores_only_what_the_card_changed() {
        let held0: Vec<u8> = (0..200u32).map(|i| (i * 5 + 1) as u8).collect();
        let mut now = held0.clone();
        for at in [0usize, 3, 4, 5, 64, 199] {
            now[at] ^= 0x33;
        }
        // The title wrote other bytes meanwhile, and one the card wrote too.
        let mut title = held0.clone();
        for at in [1usize, 5, 100] {
            title[at] = 0xee;
        }
        let title0 = title.clone();
        let mut held = held0.clone();
        assert!(merge_piece(&now, &mut held, &mut title));
        for at in 0..200 {
            if now[at] != held0[at] {
                assert_eq!((title[at], held[at]), (now[at], now[at]), "the card's byte at {at}");
            } else {
                assert_eq!((title[at], held[at]), (title0[at], held0[at]), "untouched at {at}");
            }
        }
        // Again with nothing new: nothing changes and nothing is reported.
        let (title1, held1) = (title.clone(), held.clone());
        assert!(!merge_piece(&now, &mut held, &mut title));
        assert_eq!((title, held), (title1, held1));
    }

    #[test]
    fn ranges_are_cut_out() {
        assert_eq!(outside(10, 50, vec![]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(0, 10), (50, 60)]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(30, 35), (0, 12), (34, 40), (48, 99)]), vec![(12, 30), (40, 48)]);
        assert_eq!(outside(10, 50, vec![(0, 99)]), vec![]);
    }

    /// A model of a copy in the PC's memory under the relay: the card
    /// writes `copy` directly; `snap` is the snapshot; `title` is title
    /// memory. Flight A and flight B declare overlapping ranges and both
    /// are in the air; the title's CPU writes in between and its bytes are
    /// put in beside the flights' (`merge_under_writes`: into the copy and
    /// the snapshot); A lands while B is still writing; then B lands.
    #[test]
    fn two_flights_overlapping_ranges_and_a_cpu_write_in_between() {
        const N: usize = 64;
        let base: Vec<u8> = (0..N as u32).map(|i| i as u8).collect();
        let (mut copy, mut title) = (base.clone(), base.clone());
        // A declares [0, 40), B declares [24, 64): each byte's snapshot is
        // taken when the first range that holds it is declared.
        let (a, b) = ((0usize, 40usize), (24usize, 64usize));
        let mut snap = base.clone();
        // The card runs A: writes 4..12 and 30..34.
        for at in (4..12).chain(30..34) {
            copy[at] = 0xa0;
        }
        // The title's CPU writes 8..10 (over A's bytes), 20 and 50, after
        // A's refresh: the next submission's preparing finds them against
        // the snapshot and puts them in, into the copy and the snapshot.
        for at in [8usize, 9, 20, 50] {
            title[at] = 0x77;
        }
        for (at, n) in changed_runs(&title, &snap) {
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // The card starts B: it has written 32..36 so far, over A's 32..34.
        for at in 32..36 {
            copy[at] = 0xb0;
        }
        // A lands (B still on the card): its range is merged. The copy is
        // read once and not written.
        let seen = copy.clone();
        {
            let mut t = title[a.0..a.1].to_vec();
            assert!(merge_piece(&seen[a.0..a.1], &mut snap[a.0..a.1], &mut t));
            title[a.0..a.1].copy_from_slice(&t);
        }
        assert_eq!(copy, seen, "the merge stores nothing into the copy");
        // A's bytes are in title memory, except where the title wrote
        // after A's shaders did (8, 9: the title's); B's first bytes came
        // along; nothing of B's range beyond A's was touched.
        for at in (4..8).chain(10..12).chain(30..32) {
            assert_eq!(title[at], 0xa0, "A's byte at {at}");
        }
        assert_eq!((title[8], title[9], title[20], title[50]), (0x77, 0x77, 0x77, 0x77));
        for at in 32..36 {
            assert_eq!(title[at], 0xb0, "B's byte so far at {at}");
        }
        // The card finishes B: 36..44.
        for at in 36..44 {
            copy[at] = 0xb1;
        }
        // The title's CPU writes 40 after B's shader did: found against
        // the snapshot at the next preparing, which is before B lands.
        title[40] = 0x55;
        for (at, n) in changed_runs(&title[b.0..b.1], &snap[b.0..b.1]) {
            let at = at + b.0;
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // B lands.
        let seen = copy.clone();
        {
            let mut t = title[b.0..b.1].to_vec();
            assert!(merge_piece(&seen[b.0..b.1], &mut snap[b.0..b.1], &mut t));
            title[b.0..b.1].copy_from_slice(&t);
        }
        // B's results are there, never replaced by A's older ones.
        for at in 32..36 {
            assert_eq!(title[at], 0xb0);
        }
        for at in (36..40).chain(41..44) {
            assert_eq!(title[at], 0xb1, "B's byte at {at}");
        }
        assert_eq!(title[40], 0x55, "the title wrote it last");
        // In the declared ranges the copy, the snapshot and title memory
        // now agree byte for byte: nothing is left to hand back, and
        // nothing was lost.
        assert_eq!(copy[a.0..b.1], title[a.0..b.1]);
        assert_eq!(snap[a.0..b.1], title[a.0..b.1]);
        // A third merge finds nothing.
        let mut t = title.clone();
        assert!(!merge_piece(&copy, &mut snap, &mut t));
    }

    /// A model of a copy in the card's memory under the relay: `card` is
    /// the card's side, `cpu` the CPU's side, `title` title memory. The
    /// title's changed bytes go into the CPU's side at once and up to the
    /// card with a later send; pieces fetched before that send must not
    /// take the card's older bytes there for something the card wrote.
    #[test]
    fn title_bytes_not_yet_on_the_card_are_not_taken_for_shader_writes() {
        const N: usize = 48;
        let base: Vec<u8> = (0..N as u32).map(|i| (i + 100) as u8).collect();
        let (mut card, mut cpu, mut title) = (base.clone(), base.clone(), base.clone());
        // Flight A's shaders write 10..14 on the card.
        for at in 10..14 {
            card[at] = 0xa0;
        }
        // The title's CPU writes 12 (over A's) and 30; the preparing of
        // the next submission puts both into the CPU's side and notes them
        // to go up (send 5). They are not on the card yet.
        title[12] = 0x77;
        title[30] = 0x78;
        let mut noted = Vec::new();
        for (at, n) in changed_runs(&title, &cpu) {
            cpu[at..at + n].copy_from_slice(&title[at..at + n]);
            noted.push((at, at + n, 5u64));
        }
        // A's pieces are fetched after send 4, before send 5: the fetch
        // holds A's bytes and the card's old bytes at 12 and 30.
        let fetched = card.clone();
        let fetched_after = 4u64;
        // Send 5 goes up behind it.
        for &(a, b, _) in &noted {
            card[a..b].copy_from_slice(&cpu[a..b]);
        }
        // The merge leaves out what went up after the fetch.
        let skip: Vec<(usize, usize)> = noted.iter().filter(|s| s.2 > fetched_after).map(|s| (s.0, s.1)).collect();
        let mut changed = false;
        for (a, b) in outside(0, N, skip) {
            let mut t = title[a..b].to_vec();
            changed |= merge_piece(&fetched[a..b], &mut cpu[a..b], &mut t);
            title[a..b].copy_from_slice(&t);
        }
        assert!(changed);
        // A's bytes arrived; the title's two writes stand, in title memory
        // and on both sides of the copy.
        for at in [10usize, 11, 13] {
            assert_eq!((title[at], cpu[at]), (0xa0, 0xa0));
        }
        assert_eq!((title[12], cpu[12], card[12]), (0x77, 0x77, 0x77));
        assert_eq!((title[30], cpu[30], card[30]), (0x78, 0x78, 0x78));
        assert_eq!(card, cpu);
        assert_eq!(card, title);
        // Without the leaving out, the card's old byte at 30 would have
        // been taken for a shader write and put over the title's.
        let mut wrong_title = title.clone();
        let mut wrong_cpu = cpu.clone();
        merge_piece(&fetched, &mut wrong_cpu, &mut wrong_title);
        assert_eq!(wrong_title[30], base[30]);
    }
}

/// Snapshot memory kept for reuse (already touched, so no page faults).
static POOL: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// An empty buffer with room for `n` bytes, from the pool if it has one
/// of about that size: a small copy's snapshot took the 174 MB buffer kept
/// for the big heap's, which then got another, until eight of them were
/// reserved (1.4 GB in run 24).
fn pooled(n: usize) -> Vec<u8> {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let most = n.saturating_mul(4).max(1 << 20);
    let fit = pool
        .iter()
        .enumerate()
        .filter(|(_, v)| v.capacity() >= n && v.capacity() <= most)
        .min_by_key(|(_, v)| v.capacity())
        .map(|(i, _)| i);
    let mut v = match fit {
        // (`remove`: the pool stays largest first, `give_back`.)
        Some(i) => pool.remove(i),
        None => Vec::with_capacity(n),
    };
    v.clear();
    v
}

/// How many snapshot buffers are kept (`VICTORY_SNAPSHOT_POOL`; `8`: as
/// before).
///
/// A frame gives some 330 ranges of copies in the PC's memory to shaders, and
/// most are of copies of their own; with two or three frames in the air eight
/// buffers were the eight largest, and every other snapshot was memory fresh
/// from the kernel and given back to it: 11 % of the submitting thread in the
/// opening (profile cpu-1: `NtAllocateVirtualMemory` under
/// [`Shadow::writing`]), and the page faults of filling it.
fn snapshots_kept() -> usize {
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| std::env::var("VICTORY_SNAPSHOT_POOL").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1024))
}

/// The bytes of idle snapshot buffers kept, and whether the budget is hard
/// (no buffer past it, not even the largest alone): `VICTORY_SNAPSHOT_POOL_MB`
/// if set (hard); else 256 MiB, hard, with 20 GiB of RAM or less, 512 MiB
/// with the largest always kept elsewhere (as before); 64 MiB at most under
/// memory pressure. The pool is plain RAM: on a 16 GB host with 50-600 MB
/// free its 512 MiB were paged out and in again.
// From vix0e0e/VIctory-LITE be4eeeb88
fn snapshot_budget() -> (usize, bool) {
    static ASKED: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let asked = *ASKED.get_or_init(|| {
        std::env::var("VICTORY_SNAPSHOT_POOL_MB").ok().and_then(|v| v.trim().parse::<usize>().ok()).map(|mb| mb.min(4096) << 20)
    });
    snapshot_budget_for(asked, crate::residency::small_host_ram(), crate::residency::pressured())
}

fn snapshot_budget_for(asked: Option<usize>, small: bool, pressure: bool) -> (usize, bool) {
    let budget = asked.unwrap_or(if small { 256 << 20 } else { 512 << 20 });
    (if pressure { budget.min(64 << 20) } else { budget }, asked.is_some() || small || pressure)
}

/// How many of the buffers of `capacities` (largest first) are kept: at most
/// `count`, up to `budget` bytes in all, the first one past it too unless `hard`.
fn snapshot_keep_count(capacities: impl Iterator<Item = usize>, count: usize, budget: usize, hard: bool) -> usize {
    let (mut kept, mut total) = (0, 0usize);
    for capacity in capacities.take(count) {
        total = total.saturating_add(capacity);
        if total > budget && (hard || kept > 0) {
            break;
        }
        kept += 1;
    }
    kept
}

/// Returns a snapshot buffer to the pool: at most [`snapshots_kept`] kept,
/// the largest, up to [`snapshot_budget`].
fn give_back(v: Vec<u8>) {
    let (budget, hard) = snapshot_budget();
    if hard && v.capacity() > budget {
        return;
    }
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let at = pool.partition_point(|old| old.capacity() >= v.capacity());
    pool.insert(at, v);
    let kept = snapshot_keep_count(pool.iter().map(Vec::capacity), snapshots_kept(), budget, hard);
    // (Given back to the kernel without the lock: milliseconds.)
    let gone = pool.split_off(kept);
    drop(pool);
    drop(gone);
}

/// Lets go of idle snapshot buffers past [`snapshot_budget`] (the budget
/// shrinks under pressure, and buffers nobody asks for again were never
/// given back to be trimmed), called by the sweep; with `all` (the card
/// refused memory, `crate::host::emergency_reclaim`) every one kept.
// From vix0e0e/VIctory-LITE bd392f0fa, be4eeeb88
pub(crate) fn trim_snapshot_pool(all: bool) {
    let (budget, hard) = snapshot_budget();
    if !all && !hard {
        return;
    }
    let Ok(mut pool) = POOL.try_lock() else { return };
    let gone = if all {
        std::mem::take(&mut *pool)
    } else {
        // (Kept largest first: the oversized ones lead.)
        let first = pool.partition_point(|v| v.capacity() > budget);
        let mut gone: Vec<Vec<u8>> = pool.drain(..first).collect();
        let kept = snapshot_keep_count(pool.iter().map(Vec::capacity), snapshots_kept(), budget, true);
        gone.extend(pool.split_off(kept));
        gone
    };
    drop(pool);
    // (`VICTORY_SWEEP_RELEASE_ASIDE`: from the sweep, on a thread of its own.)
    crate::host::release_aside::release(gone);
}

#[test]
fn the_snapshot_pool_keeps_its_budget() {
    // From vix0e0e/VIctory-LITE be4eeeb88
    assert_eq!(snapshot_budget_for(None, false, false), (512 << 20, false));
    assert_eq!(snapshot_budget_for(None, true, false), (256 << 20, true));
    assert_eq!(snapshot_budget_for(None, true, true), (64 << 20, true));
    assert_eq!(snapshot_budget_for(Some(128 << 20), false, false), (128 << 20, true));
    const M: usize = 1 << 20;
    // Soft: the largest stays alone past the budget.
    assert_eq!(snapshot_keep_count([600 * M, 10 * M].into_iter(), 1024, 512 * M, false), 1);
    assert_eq!(snapshot_keep_count([600 * M].into_iter(), 1024, 512 * M, true), 0);
    assert_eq!(snapshot_keep_count([100 * M, 100 * M, 100 * M].into_iter(), 1024, 256 * M, true), 2);
    assert_eq!(snapshot_keep_count([M; 8].into_iter(), 4, 256 * M, true), 4);
}

const NOT_WATCHED: u8 = 2;
/// Watched, not by the kernel but by the guards, when last asked about.
const GUARDED: u8 = 3;

// Fixed-size equality compiles to two SIMD comparisons on Windows x64.
// Only the first or last unequal chunk needs a byte-wise search.
const DIFF_CHUNK: usize = 32;

/// Where `a` and `b` first differ within their common length.
fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    let (offset, a, b) = match a_chunks.iter().zip(b_chunks).position(|(x, y)| x != y) {
        Some(i) => (i * DIFF_CHUNK, &a_chunks[i][..], &b_chunks[i][..]),
        None => (len - a_tail.len(), a_tail, b_tail),
    };
    a.iter().zip(b).position(|(x, y)| x != y).map(|i| offset + i)
}

/// Where `a` and `b` last differ within their common length.
fn last_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    if let Some(i) = a_tail.iter().zip(b_tail).rposition(|(x, y)| x != y) {
        return Some(len - a_tail.len() + i);
    }
    let chunk = a_chunks.iter().zip(b_chunks).rposition(|(x, y)| x != y)?;
    a_chunks[chunk]
        .iter()
        .zip(&b_chunks[chunk])
        .rposition(|(x, y)| x != y)
        .map(|i| chunk * DIFF_CHUNK + i)
}

/// Cut backwards to a piece boundary inside the span being scanned. The
/// first cut of a span that does not start on a piece is the span's start:
/// subtracting its offset into the piece would run below it (and wrap). trustno1 78e99b92
/// (Sinan Mutlu; fxceless 81d54b0, #1407).
fn scan_boundary(start: usize, from: usize, at: usize) -> usize {
    at.saturating_sub((start + at) % PIECE).max(from)
}

#[cfg(test)]
mod difference_tests {
    use super::{PIECE, first_difference, last_difference, scan_boundary};

    #[test]
    fn unaligned_parallel_scan_covers_the_first_piece() {
        let span = 48 << 20;
        for start in [0, 1, 31, PIECE - 1] {
            for from in [0, 1, 31, PIECE - 1, PIECE + 3] {
                let end = from + span;
                let cuts = [
                    scan_boundary(start, from, from),
                    scan_boundary(start, from, from + span / 3),
                    scan_boundary(start, from, from + 2 * span / 3),
                    end,
                ];
                assert_eq!(cuts[0], from);
                assert!(cuts.windows(2).all(|pair| pair[0] < pair[1]));
                assert_eq!((start + cuts[1]) % PIECE, 0);
                assert_eq!((start + cuts[2]) % PIECE, 0);
            }
        }
    }

    /// The chunk searches agree with a byte-wise scan across chunk boundaries.
    #[test]
    fn differences_are_found_as_byte_by_byte() {
        let base: Vec<u8> = (0..98u32).map(|i| (i * 7 + 3) as u8).collect();
        for len in [0, 1, 31, 32, 33, 63, 64, 65, 97] {
            let a = &base[1..1 + len];
            let same = a.to_vec();
            assert_eq!(first_difference(&same, a), None);
            assert_eq!(last_difference(&same, a), None);
            for at in 0..len {
                for other in at..len {
                    let mut b = a.to_vec();
                    b[at] ^= 0x80;
                    b[other] ^= 0x01;
                    let first = a.iter().zip(&b).position(|(x, y)| x != y);
                    let last = a.iter().zip(&b).rposition(|(x, y)| x != y);
                    assert_eq!(first_difference(a, &b), first, "{len} {at} {other}");
                    assert_eq!(last_difference(a, &b), last, "{len} {at} {other}");
                }
            }
        }
    }

    #[test]
    fn differences_ignore_bytes_past_the_shorter_slice() {
        let a = [0; 65];
        let mut b = [0; 67];
        b[65] = 1;
        assert_eq!(first_difference(&a, &b), None);
        assert_eq!(last_difference(&b, &a), None);
        b[32] = 1;
        b[64] = 1;
        assert_eq!(first_difference(&b, &a), Some(32));
        assert_eq!(last_difference(&a, &b), Some(64));
    }
}

/// The unit shader writes are looked for and put back in.
const PIECE: usize = 64 << 10;

/// Calls `f` with `[from, to)` cut at multiples of [`PIECE`].
fn for_pieces_of(from: usize, to: usize, mut f: impl FnMut(usize, usize)) {
    let mut at = from;
    while at < to {
        let next = ((at / PIECE + 1) * PIECE).min(to);
        f(at, next);
        at = next;
    }
}

/// Copies `len` bytes, on several threads if they are many: a snapshot of
/// the world's big heap is 100-170 MB per submission, 2-4 GB a frame, and
/// one thread copies some 8 GB/s.
///
/// # Safety
/// Both ranges are valid for `len` bytes and do not overlap.
unsafe fn copy_wide(src: *const u8, dst: *mut u8, len: usize) {
    const PER_THREAD: usize = 16 << 20;
    let threads = (len / PER_THREAD).clamp(1, 6);
    if threads == 1 {
        // SAFETY: the caller's.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
        return;
    }
    let (src, dst, each) = (src as usize, dst as usize, len.div_ceil(threads));
    std::thread::scope(|s| {
        for i in 0..threads {
            let at = (i * each).min(len);
            let n = each.min(len - at);
            s.spawn(move || {
                // SAFETY: a part of the caller's ranges.
                unsafe { std::ptr::copy_nonoverlapping((src + at) as *const u8, (dst + at) as *mut u8, n) };
            });
        }
    });
}

/// Whether the snapshots of a submission's shader-written ranges, and the
/// compare that finds what the shaders wrote, run on several threads
/// across ranges (`VICTORY_WIDE_BACK=1`; off by default).
///
/// Both ran range by range on the submitting thread, a range on several
/// threads only if it was 16 MiB or more. The ranges left on the CPU's side
/// since the big buffers went to the card are small and many: in run 86,
/// 7,024 declared ranges a frame, 375 MB of them compared after the card
/// ran in 563 pieces of work, none of 16 MiB: 51 ms a frame of snapshots
/// and 35 ms of comparing, one thread, bound by one core's memory speed.
///
/// With the switch a submission's snapshots are noted as it is prepared
/// and taken together when its refreshes are done, just before it goes to
/// the card ([`take_snapshots`]), and the compares of everything declared
/// run together after the card ([`find_all`]), both cut into pieces of
/// work of about 1 MiB for a few threads that are kept ([`wide`]). The
/// bytes taken and the bytes compared are the same ones: a range's bytes
/// cannot change between the moment it is declared and the end of the
/// preparing (a declared range is left alone by every refresh, the title's
/// own copies write title memory and not the copy, and the card runs the
/// lists only afterwards).
pub(crate) fn wide_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default; `VICTORY_WIDE_BACK=0` turns it off.
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_BACK").is_none_or(|v| v != "0"))
}

type Job = Box<dyn FnOnce() + Send>;

/// The jobs of one [`wide`] call left to finish. From ReTerryDavis/ReVIctory
/// 3e5cb1d44: counted down without a lock (and each job queued as it came,
/// not boxed again with its count), the lock taken only by the last one to
/// wake the caller.
struct Latch {
    left: std::sync::atomic::AtomicUsize,
    lock: Mutex<()>,
    done: std::sync::Condvar,
}

impl Latch {
    fn new(count: usize) -> Self {
        Latch { left: std::sync::atomic::AtomicUsize::new(count), lock: Mutex::new(()), done: std::sync::Condvar::new() }
    }

    fn complete(&self) {
        if self.left.fetch_sub(1, Ordering::AcqRel) == 1 {
            let _held = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            self.done.notify_all();
        }
    }

    fn wait(&self) {
        spin(|| self.left.load(Ordering::Acquire) == 0);
        // (Awake a little first, `crate::join`; then asleep, as before.)
        crate::join::wait(
            crate::join::WIDE,
            || self.left.load(Ordering::Acquire) == 0,
            || {
                let mut held = self.lock.lock().unwrap_or_else(|e| e.into_inner());
                while self.left.load(Ordering::Acquire) > 0 {
                    held = self.done.wait(held).unwrap_or_else(|e| e.into_inner());
                }
            },
        );
    }
}

/// Threads kept for [`wide`]: what they are to do, and the word that there
/// is something.
struct Workers {
    jobs: Mutex<Queues>,
    more: std::sync::Condvar,
    /// How many jobs there are, for [`spin`].
    there: std::sync::atomic::AtomicUsize,
}

/// A queued job of the kept threads: the job, its call's count, whether it
/// is the line's ([`wide_line`]: queued by the submitting thread, or by a
/// job of the line's), and when it was queued (with the pipeline's clock).
struct Queued {
    job: Job,
    latch: Arc<Latch>,
    line: bool,
    at: Option<std::time::Instant>,
}

/// The kept threads' queues: the line's jobs ([`wide_line`]; empty with the
/// switch off) and everyone else's, each first come first served.
#[derive(Default)]
struct Queues {
    line: std::collections::VecDeque<Queued>,
    rest: std::collections::VecDeque<Queued>,
}

impl Queues {
    /// The next job for a kept thread or a joiner not the line's: the line's
    /// first. With [`wide_line`] off the line's queue is empty: one queue,
    /// first come first served, as before.
    fn pop_any(&mut self) -> Option<Queued> {
        self.line.pop_front().or_else(|| self.rest.pop_front())
    }
}

/// Whether the submitting thread's work spread over the kept threads goes
/// before everyone else's, and the submitting thread, joining it, runs only
/// the line's jobs (`VICTORY_WIDE_LINE=1`; off by default: one queue, and the
/// joiner runs whatever job is first in it, anyone's).
///
/// Why: the pool's one queue is shared by the submitting thread's refreshes
/// and fills, by the relay's look through what shaders wrote
/// ([`find_all`], jobs of 1 MiB compared) and by the sends' copies beside
/// ([`copy_all_beside`]). A refresh call queued behind such jobs waited for
/// them to begin (the pool's jobs waited 67 us each to begin in run t69),
/// and the submitting thread, joining, ran the first job in the queue,
/// someone else's, before it could wait for its own last ones.
///
/// With the switch a job queued by the submitting thread, or by a job of the
/// line's on any thread (a long copy cut in parts inside a refresh), goes in
/// the line's queue; kept threads take from it first; the submitting
/// thread's joins take only from it, then wait. Exact: the same jobs, each
/// run once, every call returning only when all of its jobs are done; only
/// the order of jobs in the queue and which thread runs which differ. No job
/// waits for another call's (a nested call drains its own jobs and waits only
/// for those being run), so no wait can close a circle. Counted either way:
/// the line's frame line `the wide pool and the line` tells how many other
/// callers' jobs the submitting thread ran in its joins, and how long each
/// kind of job waited to begin.
pub(crate) fn wide_line() -> bool {
    #[cfg(test)]
    if let Some(forced) = WIDE_LINE_IN_TEST.get() {
        return forced;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_LINE").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// [`wide_line`], for this thread's tests.
    static WIDE_LINE_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

thread_local! {
    /// While this thread runs a job of the kept threads: whether it is the
    /// line's ([`Queued::line`]), so that what it queues in turn is too.
    static RUNNING_LINE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether what this thread queues now is the line's: in a job, the job's
/// kind; else whether it is the submitting thread (its joins counted as the
/// submitting thread's, `crate::join::counted_here`).
fn queuing_line() -> bool {
    RUNNING_LINE.with(std::cell::Cell::get).unwrap_or_else(crate::join::counted_here)
}

/// Since the last line: jobs of other callers the submitting thread ran in
/// its joins and their ns; the line's jobs queued and ns they waited to
/// begin; the others' jobs, the same (the waits only with the pipeline's
/// clock).
static LINE_STATS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Runs `item`'s job on this thread as of its kind, drops `timed` (a clock
/// of the job), then counts it done.
fn run_queued<T>(item: Queued, timed: T) {
    if let Some(at) = item.at {
        let k = if item.line { 2 } else { 4 };
        LINE_STATS[k].fetch_add(1, Ordering::Relaxed);
        LINE_STATS[k + 1].fetch_add(at.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    let was = RUNNING_LINE.with(|r| r.replace(Some(item.line)));
    (item.job)();
    RUNNING_LINE.with(|r| r.set(was));
    drop(timed);
    item.latch.complete();
}

/// [`wide_line`]'s frame line over `frames` (and it starts again): counted
/// with the switch off too.
pub(crate) fn wide_line_line(frames: f64) -> String {
    let c: Vec<f64> = LINE_STATS.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64).collect();
    let per = |i: usize| if frames > 0.0 { c[i] / frames } else { 0.0 };
    let each_us = |n: usize, ns: usize| if c[n] > 0.0 { c[ns] / c[n] / 1e3 } else { 0.0 };
    format!(
        "the wide pool and the line per frame (VICTORY_WIDE_LINE={}, VICTORY_WIDE_THREADS={}): the submitting thread ran {:.1} jobs of \
         other callers in its joins, {:.2} ms; jobs queued by the line {:.1}, they waited {:.0} us each to begin; by others {:.1}, \
         {:.0} us each (waits with the pipeline's clock)",
        u8::from(wide_line()),
        wide_threads(),
        per(0),
        per(1) / 1e6,
        per(2),
        each_us(2, 3),
        per(4),
        each_us(4, 5),
    )
}

/// Waits awake until `there` says so, `VICTORY_WIDE_SPIN` microseconds at
/// most (0, the default: not at all): asleep, a thread is woken in 50 us and
/// more, 95 times a frame.
fn spin(there: impl Fn() -> bool) {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| std::env::var("VICTORY_WIDE_SPIN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0));
    if most == 0 {
        return;
    }
    let began = std::time::Instant::now();
    while !there() && (began.elapsed().as_micros() as u64) < most {
        for _ in 0..16 {
            std::hint::spin_loop();
        }
    }
}

/// Whether [`wide`] wakes one kept thread for each job beyond the one the
/// caller takes, instead of all of them for every call
/// (`VICTORY_WIDE_WAKE=1`; unset: all, as before). From trustno1's line, commit
/// 8c1fa5d5 (GPL-3.0-or-later, as this): six threads were woken for a
/// submission's two copies, four of which found nothing and slept again; a
/// wake is a system call on the calling thread (2.4 % of the submitting
/// thread there). A kept thread busy meanwhile looks at the queue before it
/// sleeps, and the caller takes every job nobody took, as before: the same
/// jobs run. Off by default: measured here (RX 9070 XT, i7-14700F; runs stp4 and stp5,
/// the five submitting-thread trims alternating every 3 s in one diagnostics
/// run, the cell's window view) with `VICTORY_HELPER_PRIORITY` the
/// refreshes in the lists' steps went from 8.9 to 7.2 ms a frame; the frame stayed
/// at 45.7 ms off / 46.2 on (7 pairs, within +-0.5 ms): what the thread saved
/// it stood waiting for the card instead (5.9 -> 7.8 ms a frame).
fn wake_few() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_WIDE_WAKE") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_WAKE").is_some_and(|v| v == "1"))
}

/// How many threads are kept for [`wide`].
pub(crate) fn wide_threads() -> usize {
    // Worked out once: `available_parallelism` asks Windows each time (the process's affinity), and
    // this is asked several times a batch of refreshes, thousands a frame: 0.6 % of the submitting
    // thread's time (RTX 4070, Ryzen 5 5600X, 2026-11-30).
    // From readmet3xt-lab/foxhound e659ba8c4
    static THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *THREADS.get_or_init(|| {
        threads_given(std::env::var("VICTORY_WIDE_THREADS").ok().as_deref())
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get() / 4).clamp(2, 6))
    })
}

/// `VICTORY_WIDE_THREADS=<n>` (unset: a quarter of the logical processors,
/// 2 to 6; 6 on an i7-14700F): how many threads are kept for [`wide`], 1 to
/// 16. Not a number or 0: unset. To measure the pool's size against the
/// submitting thread's joins: its threads are 85% asleep in a walking frame
/// (run t69), its calls' threads 3.6 busy of 7 on average, and they run on
/// the fast cores (`crate::cores::keep_helper_on_fast_cores`) beside the
/// submitting thread, the asking thread and the title's: fewer may leave the
/// submitting thread its core, more may shorten the long calls. The same
/// jobs on more or fewer threads: nothing written differs.
fn threads_given(value: Option<&str>) -> Option<usize> {
    value.and_then(|v| v.trim().parse::<usize>().ok()).filter(|&n| n > 0).map(|n| n.min(16))
}

fn workers() -> &'static Workers {
    static WORKERS: std::sync::OnceLock<Workers> = std::sync::OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let workers = WORKERS.get_or_init(|| Workers {
        jobs: Mutex::new(Queues::default()),
        more: std::sync::Condvar::new(),
        there: std::sync::atomic::AtomicUsize::new(0),
    });
    STARTED.call_once(|| {
        for i in 0..wide_threads() {
            let _ = std::thread::Builder::new().name(format!("victory-wide-{i}")).spawn(move || {
                crate::cores::keep_helper_on_fast_cores("victory-wide");
                let mut priority = crate::cores::Priority::new();
                let workers = WORKERS.get().expect("made above");
                loop {
                    priority.keep();
                    let item = {
                        // A little while awake first: the next work comes
                        // within microseconds more often than not.
                        spin(|| workers.there.load(Ordering::Acquire) > 0);
                        let mut jobs = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            // (The line's first, `wide_line`.)
                            if let Some(item) = jobs.pop_any() {
                                workers.there.fetch_sub(1, Ordering::AcqRel);
                                break item;
                            }
                            jobs = workers.more.wait(jobs).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    let _working = crate::timeline::span("a job for another thread");
                    let timed = crate::host::pipe::Timer::begin(crate::host::pipe::WIDE, Some(i));
                    run_queued(item, timed);
                }
            });
        }
    });
    workers
}

/// Runs `jobs` on the kept threads and on this one, and returns when all
/// of them are done. The jobs copy and compare memory; they do not panic.
fn wide(jobs: Vec<Job>) {
    // (`VICTORY_WIDE_HOT`: a batch on the pool kept awake.)
    if crate::widehot::on() {
        crate::widehot::run_jobs(jobs);
        return;
    }
    if jobs.len() < 2 {
        for job in jobs {
            job();
        }
        return;
    }
    let workers = workers();
    let _wide = crate::timeline::span("work spread over threads");
    // Helpers woken ([`wake_few`]): one for each job beyond the one this
    // thread takes first, at most all of them.
    let wake = if wake_few() { jobs.len() - 1 } else { usize::MAX };
    let left = wide_queue(workers, jobs, wake);
    wide_help(workers, &left);
}

/// The first half of [`wide`]: `jobs` queued, each counting itself done in
/// what is returned, and kept threads woken for `wake` of them. (Split out
/// for [`copy_all_beside`], after ProjectLeonida/mandy 7b907de52.)
fn wide_queue(workers: &'static Workers, jobs: Vec<Job>, wake: usize) -> Arc<Latch> {
    let left = Arc::new(Latch::new(jobs.len()));
    // (The pipeline's clock: how long each waited to begin, `crate::host::pipe`.)
    let jobs: Vec<Job> = if crate::host::pipe::clocked() {
        let at = std::time::Instant::now();
        jobs.into_iter()
            .map(|job| {
                Box::new(move || {
                    crate::host::pipe::queued(at.elapsed().as_nanos() as u64);
                    job();
                }) as Job
            })
            .collect()
    } else {
        jobs
    };
    // (`VICTORY_WIDE_LINE`: the line's in its own queue. Its kind is noted
    // either way, for the counts.)
    let line = queuing_line();
    let at = crate::host::pipe::clocked().then(std::time::Instant::now);
    {
        let mut queue = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
        let queue = if line && wide_line() { &mut queue.line } else { &mut queue.rest };
        for job in jobs {
            workers.there.fetch_add(1, Ordering::AcqRel);
            queue.push_back(Queued { job, latch: left.clone(), line, at });
        }
    }
    if wake >= wide_threads() {
        workers.more.notify_all();
    } else {
        (0..wake).for_each(|_| workers.more.notify_one());
    }
    left
}

/// The second half of [`wide`]: this thread runs queued jobs while there are
/// any, then waits until all of `left`'s are done.
///
/// With [`wide_line`] the line's joins (the submitting thread's, and those of
/// the line's jobs) take only the line's jobs: someone else's job is left to
/// the kept threads, which take the line's first.
fn wide_help(workers: &'static Workers, left: &Latch) {
    // (How deep in joins this thread is: for what the submitting thread's
    // joins wait for, `crate::host::joins_seen`.)
    let depth = HELP_DEPTH.with(|d| {
        d.set(d.get() + 1);
        d.get()
    });
    let line = queuing_line();
    let own_only = line && wide_line();
    loop {
        let item = {
            let mut queue = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
            if own_only { queue.line.pop_front() } else { queue.pop_any() }
        };
        match item {
            Some(item) => {
                workers.there.fetch_sub(1, Ordering::AcqRel);
                // (Counted: another caller's job run in the line's join.)
                let other = (line && !item.line).then(std::time::Instant::now);
                run_queued(item, ());
                if let Some(at) = other {
                    LINE_STATS[0].fetch_add(1, Ordering::Relaxed);
                    LINE_STATS[1].fetch_add(at.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
            }
            None => break,
        }
    }
    // (The refreshes' split: how long this thread stood here, the queue
    // empty, for the jobs other threads had begun, [`waited_here`].)
    let at = crate::host::refresh_split::on().then(std::time::Instant::now);
    let seen = at.and_then(|_| crate::host::joins_seen::wait_begins(depth, left.left.load(Ordering::Acquire)));
    left.wait();
    crate::host::joins_seen::wait_ends(seen);
    if let Some(at) = at {
        WAITED_HERE.with(|w| w.set(w.get() + at.elapsed().as_nanos() as u64));
    }
    HELP_DEPTH.with(|d| d.set(depth - 1));
}

thread_local! {
    /// How many [`wide_help`] calls this thread is in.
    static HELP_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// `ns` more that this thread stood waiting for the wide pool's threads
/// ([`waited_here`]; `crate::host::steal`'s calling thread at a call's end).
pub(crate) fn add_waited_here(ns: u64) {
    let _ = WAITED_HERE.try_with(|w| w.set(w.get() + ns));
}

/// Queues `jobs` for the kept threads and wakes one for each, without
/// waiting for them (`crate::host::steal`'s helpers: a job that finds nothing
/// left to do returns at once). Whoever joins later may run them.
pub(crate) fn wide_post(jobs: Vec<Job>) {
    if jobs.is_empty() {
        return;
    }
    let n = jobs.len();
    drop(wide_queue(workers(), jobs, n));
}

thread_local! {
    /// Nanoseconds this thread stood in [`wide_help`]'s wait, its queue
    /// empty, for jobs other threads had begun (counted with the refreshes'
    /// split on, `crate::host::refresh_split`).
    static WAITED_HERE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// [`WAITED_HERE`] of this thread, since it began: what of a refresh call's
/// copying phase the calling thread spent waiting for the wide pool's
/// threads, the rest being its own work (`crate::host::refresh_split`).
pub(crate) fn waited_here() -> u64 {
    WAITED_HERE.try_with(std::cell::Cell::get).unwrap_or(0)
}

/// Copies of memory given to the kept threads and not waited for yet
/// ([`copy_all_beside`]). Dropped, it waits. From ProjectLeonida/mandy
/// 7b907de52 (after ReZOnGithub/VIctory-lap 003e55a, GPL-3.0-or-later).
/// (Cloned, each holder may join: `crate::host`'s `card_async` gate.)
#[derive(Clone)]
pub(crate) struct Beside(Option<Arc<Latch>>, Option<Arc<crate::widehot::Batch>>, Option<Arc<OwnPieces>>);

impl Beside {
    /// Returns when the copies are done; this thread runs what is left of
    /// the queue meanwhile. Done already, it returns at once.
    pub(crate) fn join(&self) {
        // (`VICTORY_WIDE_HOT`: this thread runs what is left of the batch.)
        if let Some(batch) = &self.1 {
            batch.join();
            return;
        }
        // (`VICTORY_BESIDE_OWN`: this thread runs what is left of its own
        // pieces, and none of anyone else's.)
        if let Some(own) = &self.2 {
            own.join();
            return;
        }
        let Some(left) = &self.0 else {
            return;
        };
        if left.left.load(Ordering::Acquire) == 0 {
            return;
        }
        wide_help(workers(), left);
    }
}

impl Drop for Beside {
    fn drop(&mut self) {
        self.join();
    }
}

/// Bytes from which [`copy_all_beside`] gives its copies to the kept
/// threads: less is copied by the caller, sooner than a thread is woken.
const BESIDE_LEAST: usize = 512 << 10;

/// [`copy_all`], not waited for: the copies go to the kept threads, all of
/// them (the caller helps only when it joins), and are done when what is
/// returned has been joined (or dropped). Until then the caller keeps both
/// sides of every copy as they are. (For the bytes a submission sends up:
/// `crate::host`'s `send::take`.) From ProjectLeonida/mandy 7b907de52.
pub(crate) fn copy_all_beside(copies: Vec<(usize, usize, usize)>) -> Beside {
    let bytes: usize = copies.iter().map(|c| c.2).sum();
    if bytes < BESIDE_LEAST {
        for (src, dst, len) in copies {
            // SAFETY: the caller's ranges.
            unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
        }
        return Beside(None, None, None);
    }
    if beside_own() && !crate::widehot::on() {
        return Beside(None, None, Some(OwnPieces::begin(copies)));
    }
    let jobs = copy_jobs(copies);
    if crate::widehot::on() {
        return Beside(None, Some(crate::widehot::beside(jobs)), None);
    }
    let workers = workers();
    let _wide = crate::timeline::span("work given to threads, not waited for");
    let wake = jobs.len();
    Beside(Some(wide_queue(workers, jobs, wake)), None, None)
}

/// Whether [`copy_all_beside`]'s copies are cut into pieces of
/// [`OWN_PIECE`] bytes that the kept threads and the thread that joins take
/// from the call's own list (`VICTORY_BESIDE_OWN=1`; off by default: jobs of
/// [`WIDE_JOB`] in the pool's one queue, and the joiner runs whatever job is
/// first in that queue, anyone's, until it is empty).
///
/// What it is for: a published submission (`VICTORY_SUBMIT_SPLIT`) waits for
/// the bytes it sends up right after it took them (`send::take`, `Own::settle`):
/// ~1.7 MB in a submission that sends any, two jobs of 1 MiB at most. The
/// submitting thread then stood waiting ("waiting for the copies taken
/// beside", 1.14 ms a frame in run t46-base-2) for the one or two kept
/// threads that took them, woken for it, while the pool's queue held other
/// work (its jobs waited 88 us each to begin), or ran someone else's job
/// first. With the switch the joiner copies the pieces nobody took yet at
/// once, and so do the kept threads; it never runs another call's job.
///
/// The same copies, each byte once (every piece is taken by one thread
/// alone, by a count), all done when the join returns, as before.
pub(crate) fn beside_own() -> bool {
    #[cfg(test)]
    if let Some(forced) = BESIDE_OWN_IN_TEST.get() {
        return forced;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BESIDE_OWN").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// [`beside_own`], for this thread's tests.
    static BESIDE_OWN_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// The bytes of a piece of [`beside_own`]'s copies.
const OWN_PIECE: usize = 256 << 10;

/// [`beside_own`]'s copies: pieces taken by a count, each by one thread.
pub(crate) struct OwnPieces {
    pieces: Vec<Vec<(usize, usize, usize)>>,
    /// The next piece to take.
    next: std::sync::atomic::AtomicUsize,
    /// The pieces left to finish.
    left: Latch,
}

/// Since the last line, with [`beside_own`]: joins, pieces in all, pieces
/// the joining thread copied, nanoseconds it copied, nanoseconds it waited
/// for pieces another thread was copying, and joins that found all done.
static OWN_STATS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

impl OwnPieces {
    /// `copies` cut into pieces and offered to the kept threads (one woken
    /// for each piece beyond the first, at most all of them).
    fn begin(copies: Vec<(usize, usize, usize)>) -> Arc<OwnPieces> {
        let pieces = copy_groups(copies, OWN_PIECE);
        let n = pieces.len();
        let own = Arc::new(OwnPieces { pieces, next: std::sync::atomic::AtomicUsize::new(0), left: Latch::new(n) });
        OWN_STATS[1].fetch_add(n as u64, Ordering::Relaxed);
        let helpers = n.saturating_sub(1).min(wide_threads());
        if helpers > 0 {
            let _wide = crate::timeline::span("work given to threads, not waited for");
            // Each takes pieces until there are none left; the queue's own
            // count is not waited for by anyone.
            let jobs: Vec<Job> = (0..helpers)
                .map(|_| {
                    let own = own.clone();
                    Box::new(move || while own.take_one() {}) as Job
                })
                .collect();
            let _ = wide_queue(workers(), jobs, helpers);
        }
        own
    }

    /// Takes the next piece and copies it; false if there was none.
    fn take_one(&self) -> bool {
        let i = self.next.fetch_add(1, Ordering::AcqRel);
        let Some(piece) = self.pieces.get(i) else {
            return false;
        };
        for &(src, dst, len) in piece {
            // SAFETY: the caller's ranges ([`copy_all_beside`]): a host
            // copy's side and memory of the submission's, apart, kept as they
            // are until the join returns.
            unsafe { copy_snapshot(src as *const u8, dst as *mut u8, len) };
        }
        self.left.complete();
        true
    }

    /// Copies the pieces nobody took yet, then waits for those being copied.
    fn join(&self) {
        if self.left.left.load(Ordering::Acquire) == 0 {
            return;
        }
        let began = std::time::Instant::now();
        let mut mine = 0u64;
        while self.take_one() {
            mine += 1;
        }
        let copied = began.elapsed();
        let all_done = self.left.left.load(Ordering::Acquire) == 0;
        self.left.wait();
        OWN_STATS[0].fetch_add(1, Ordering::Relaxed);
        OWN_STATS[2].fetch_add(mine, Ordering::Relaxed);
        OWN_STATS[3].fetch_add(copied.as_nanos() as u64, Ordering::Relaxed);
        OWN_STATS[4].fetch_add(began.elapsed().saturating_sub(copied).as_nanos() as u64, Ordering::Relaxed);
        OWN_STATS[5].fetch_add(u64::from(mine == 0 && all_done), Ordering::Relaxed);
    }
}

/// [`beside_own`]'s line over `frames` (and it starts again).
pub(crate) fn beside_own_line(frames: f64) {
    if !beside_own() || frames <= 0.0 {
        return;
    }
    let c: Vec<f64> = OWN_STATS.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    tracing::info!(
        "copies beside taken from their own pieces per frame (VICTORY_BESIDE_OWN=1, pieces of {} KiB): {:.1} joins ({:.1} found them done), \
         {:.1} pieces, {:.1} of them copied by the joining thread in {:.2} ms, {:.2} ms waiting for pieces other threads were copying",
        OWN_PIECE >> 10,
        c[0],
        c[5],
        c[1],
        c[2],
        c[3] / 1e6,
        c[4] / 1e6,
    );
}

/// `copies` (from, to, bytes) in groups of about `size` bytes each: long
/// ones cut, short ones together ([`copy_jobs`]' cut, as groups).
fn copy_groups(copies: Vec<(usize, usize, usize)>, size: usize) -> Vec<Vec<(usize, usize, usize)>> {
    let mut groups = Vec::new();
    let mut group: Vec<(usize, usize, usize)> = Vec::new();
    let mut bytes = 0;
    for (src, dst, len) in copies {
        let mut at = 0;
        while at < len {
            let n = (size - bytes).min(len - at);
            group.push((src + at, dst + at, n));
            at += n;
            bytes += n;
            if bytes >= size {
                groups.push(std::mem::take(&mut group));
                bytes = 0;
            }
        }
    }
    if !group.is_empty() {
        groups.push(group);
    }
    groups
}

/// [`wide`], for the host's own work on host copies (a submission's
/// refreshes, the merge of what shaders wrote to card copies).
pub(crate) fn wide_run(jobs: Vec<Box<dyn FnOnce() + Send>>) {
    wide(jobs);
}

/// Whether a flush's copies are told they hold nothing new all at once, the
/// write journal read once for all of them ([`nothing_new_all`];
/// `VICTORY_NEW_BATCH=1`, off by default: each on its own, as many on the
/// threads as there are). Each copy is in a flush once, so its own locks are
/// still taken once each, but the journal is not read once a copy.
/// From trustno1-coder/VIctory-NVIDIA c2121de9b.
pub(crate) fn new_batch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_NEW_BATCH"))
}

/// [`Shadow::nothing_new`] of each `(copy, from, to)`, the journal read once
/// ([`new_batch`]). From trustno1-coder/VIctory-NVIDIA c2121de9b.
pub(crate) fn nothing_new_all<'a>(spans: impl Iterator<Item = (&'a Shadow, usize, usize)>) -> Vec<bool> {
    let mut same = Vec::new();
    let mut looks = Vec::new();
    let mut at = Vec::new();
    for (shadow, from, to) in spans {
        match shadow.new_look(from, to) {
            Ok(look) => {
                at.push(same.len());
                looks.push(look);
                same.push(false);
            }
            Err(known) => same.push(known),
        }
    }
    for (&i, (new, look)) in at.iter().zip(crate::watch::nothing_new_all(&looks).into_iter().zip(&looks)) {
        same[i] = new;
        #[cfg(feature = "diagnostics")]
        if new {
            use crate::copystat::{C, add};
            add(C::Checked, (look.1 - look.0) as u64);
            add(C::Unchanged, (look.1 - look.0) as u64);
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = look;
    }
    same
}

/// Calls `work` with every number under `n`, on the kept threads and on
/// this one, the next number to whichever is free: for thousands of small
/// pieces of work, where a job each ([`wide`]) is mostly the jobs' queue.
pub(crate) fn wide_each(n: usize, work: impl Fn(usize) + Send + Sync + 'static) {
    // (None or one: no thread woken. trustno1-coder/VIctory-NVIDIA acc6df7d4.)
    if n == 0 {
        return;
    }
    if n == 1 {
        work(0);
        return;
    }
    // (`VICTORY_WIDE_HOT`: one batch, its numbers claimed by whoever is free.)
    if crate::widehot::on() {
        crate::widehot::each(n, Arc::new(work));
        return;
    }
    let next = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let work = Arc::new(work);
    let threads = (wide_threads() + 1).min(n);
    // A few numbers at a time for many small pieces, so the threads do not
    // all take `next`'s cache line for each.
    let chunk = (n / (threads * 8)).clamp(1, 16);
    let jobs = (0..threads)
        .map(|_| {
            let (next, work) = (next.clone(), work.clone());
            Box::new(move || {
                loop {
                    let start = next.fetch_add(chunk, Ordering::Relaxed);
                    if start >= n {
                        break;
                    }
                    for i in start..(start + chunk).min(n) {
                        work(i);
                    }
                }
            }) as Job
        })
        .collect();
    wide(jobs);
}

/// Calls `work` with consecutive slices `[lo, hi)` of `0..n`, `grain`
/// numbers to a slice, the next slice to whichever thread is free, on the
/// kept threads and on this one; returns when every slice is done. As
/// [`wide_each`], for work that borrows from its caller. (XSEmu's
/// `wide_each_scoped`, which its copy spread uses, from zortos293/XSEmu
/// 84f86a1822; here on [`wide`].)
pub(crate) fn wide_each_scoped<'a>(n: usize, grain: usize, work: &'a (dyn Fn(usize, usize) + Sync + 'a)) {
    let grain = grain.max(1);
    if n == 0 {
        return;
    }
    if n <= grain {
        work(0, n);
        return;
    }
    // (`VICTORY_WIDE_HOT`.)
    if crate::widehot::on() {
        crate::widehot::each_scoped(n, grain, work);
        return;
    }
    let slices = n.div_ceil(grain);
    let threads = (wide_threads() + 1).min(slices);
    // SAFETY: `wide` returns only once every job has run to its end, and a
    // job that panics aborts the process instead of unwinding past it, so no
    // job uses `work` after this call returns.
    let work = unsafe {
        std::mem::transmute::<&'a (dyn Fn(usize, usize) + Sync + 'a), &'static (dyn Fn(usize, usize) + Sync + 'static)>(work)
    };
    let next = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let jobs = (0..threads)
        .map(|_| {
            let next = next.clone();
            Box::new(move || {
                let all = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    loop {
                        let slice = next.fetch_add(1, Ordering::Relaxed);
                        if slice >= slices {
                            break;
                        }
                        work(slice * grain, ((slice + 1) * grain).min(n));
                    }
                }));
                if all.is_err() {
                    std::process::abort();
                }
            }) as Job
        })
        .collect();
    wide(jobs);
}

/// About this many bytes to a piece of work for [`wide`].
const WIDE_JOB: usize = 1 << 20;

/// With [`wide_back`]: the snapshots noted while a submission is prepared
/// (from, to, bytes), taken by [`take_snapshots`].
static SNAPS: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());

/// With [`wide_back`], when a submission's refreshes are done and before
/// its lists go to the card: takes the snapshots [`Shadow::writing`] noted.
/// Nothing to do without the switch.
pub(crate) fn take_snapshots() {
    let snaps = std::mem::take(&mut *SNAPS.lock().unwrap_or_else(|e| e.into_inner()));
    if snaps.is_empty() {
        return;
    }
    wide(copy_jobs(snaps));
}

/// Whether large snapshot copies use non-temporal stores
/// ([`copy_snapshot`]): AVX2 present and `VICTORY_SNAPSHOT_NT` not `0`.
#[cfg(target_arch = "x86_64")]
fn snapshot_nt() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx2") && std::env::var_os("VICTORY_SNAPSHOT_NT").is_none_or(|v| v != "0")
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn copy_snapshot_avx2(src: *const u8, dst: *mut u8, len: usize) {
    use std::arch::x86_64::{__m256i, _mm_sfence, _mm256_loadu_si256, _mm256_stream_si256};
    let mut s = src;
    let mut d = dst;
    let mut rem = len;
    let misalign = (d as usize) & 31;
    if misalign != 0 {
        let head = 32 - misalign;
        // SAFETY: `head < 32 <= len` and ranges do not overlap.
        unsafe { std::ptr::copy_nonoverlapping(s, d, head) };
        // SAFETY: advancing within bounds.
        unsafe {
            s = s.add(head);
            d = d.add(head);
        }
        rem -= head;
    }
    while rem >= 128 {
        // SAFETY: `d` is 32-byte aligned and `rem >= 128`.
        unsafe {
            let v0 = _mm256_loadu_si256(s as *const __m256i);
            let v1 = _mm256_loadu_si256(s.add(32) as *const __m256i);
            let v2 = _mm256_loadu_si256(s.add(64) as *const __m256i);
            let v3 = _mm256_loadu_si256(s.add(96) as *const __m256i);
            _mm256_stream_si256(d as *mut __m256i, v0);
            _mm256_stream_si256(d.add(32) as *mut __m256i, v1);
            _mm256_stream_si256(d.add(64) as *mut __m256i, v2);
            _mm256_stream_si256(d.add(96) as *mut __m256i, v3);
            s = s.add(128);
            d = d.add(128);
        }
        rem -= 128;
    }
    if rem > 0 {
        // SAFETY: remaining tail within bounds.
        unsafe { std::ptr::copy_nonoverlapping(s, d, rem) };
    }
    // SAFETY: ensure non-temporal stores are globally visible before job returns.
    _mm_sfence();
}

/// Copies `len` bytes from `src` to `dst`, using AVX2 non-temporal stores
/// (`VMOVNTDQ`) for large ranges (>= 64 KiB) so snapshot writes do not pollute
/// L2/L3 cache or incur read-for-ownership DRAM traffic.
///
/// Each such copy ends with an `sfence`, so the snapshot is visible to the
/// thread that joins the job before it is compared or handed on.
/// `VICTORY_SNAPSHOT_NT=0`: plain copies, as before. (Ported from
/// trustno1-coder/VIctory-NVIDIA 29409c40b.)
///
/// # Safety
/// `src` and `dst` must be valid for `len` bytes and must not overlap.
#[inline]
unsafe fn copy_snapshot(src: *const u8, dst: *mut u8, len: usize) {
    #[cfg(target_arch = "x86_64")]
    if len >= 64 * 1024 && snapshot_nt() {
        // SAFETY: AVX2 support verified at runtime; caller guarantees valid non-overlapping ranges.
        unsafe { copy_snapshot_avx2(src, dst, len) };
        return;
    }
    // SAFETY: caller guarantees valid non-overlapping `src` and `dst`.
    unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
}

/// `copies` (from, to, bytes) as pieces of work of about [`WIDE_JOB`]
/// bytes each: long ones cut, short ones together.
fn copy_jobs(copies: Vec<(usize, usize, usize)>) -> Vec<Job> {
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<(usize, usize, usize)> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<(usize, usize, usize)>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if !group.is_empty() {
            jobs.push(Box::new(move || {
                for (src, dst, len) in group {
                    // SAFETY: the caller's ranges: a host copy's mapping and
                    // its snapshot, which do not overlap.
                    unsafe { copy_snapshot(src as *const u8, dst as *mut u8, len) };
                }
            }));
        }
    };
    for (src, dst, len) in copies {
        let mut at = 0;
        while at < len {
            let n = (WIDE_JOB - bytes).min(len - at);
            group.push((src + at, dst + at, n));
            at += n;
            bytes += n;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    jobs
}

/// With [`wide_back`]: for each of `work` (a copy not in the card's memory
/// and a range `[address, end)` its shaders may have written, declared and
/// not yet done), the 64 KiB pieces that differ from the snapshot, as
/// [`Shadow::copy_back_with`] takes them; found on several threads.
pub(crate) fn find_all(work: &[(Arc<Shadow>, usize, usize)]) -> Vec<Vec<(usize, usize)>> {
    let scans = work
        .iter()
        .map(|(shadow, address, end)| {
            let (from, to) = shadow.inside(*address, end.saturating_sub(*address));
            // The snapshot's memory stays until the range is done with
            // (`copy_back_done`), which comes after this.
            match shadow.before.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                Some(before) => (shadow.data as usize, before.as_ptr() as usize, shadow.start as usize, from, to),
                None => (0, 0, 0, 0, 0),
            }
        })
        .collect();
    find_pieces(scans)
}

/// For each of `scans` (where a copy's bytes are, where its snapshot's
/// are, the title address the copy starts at, offsets from and to): the
/// 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
/// [`Shadow::differing`] cuts them) of `[from, to)` whose bytes differ, as
/// (offset, bytes) in order. On several threads ([`wide`]), in pieces of
/// work of about [`WIDE_JOB`] bytes that hold whole pieces.
fn find_pieces(scans: Vec<(usize, usize, usize, usize, usize)>) -> Vec<Vec<(usize, usize)>> {
    // What a job finds: (which scan, its place among that scan's jobs, the
    // pieces).
    type Found = Vec<(usize, usize, Vec<(usize, usize)>)>;
    // A job's part of a scan: the scan, then which and place.
    type Part = (usize, usize, usize, usize, usize, usize, usize);
    let found: Arc<Mutex<Found>> = Arc::default();
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<Part> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<Part>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if group.is_empty() {
            return;
        }
        let found = found.clone();
        jobs.push(Box::new(move || {
            let mut mine: Found = Vec::with_capacity(group.len());
            for (data, before, start, from, to, which, place) in group {
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    // SAFETY: inside the copy's mapping and its snapshot
                    // (which holds the copy's bytes at the copy's offsets);
                    // nothing writes either while a submission's results
                    // are compared.
                    let (now, old) = unsafe {
                        (
                            std::slice::from_raw_parts((data + at) as *const u8, n),
                            std::slice::from_raw_parts((before + at) as *const u8, n),
                        )
                    };
                    if now != old {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                mine.push((which, place, pieces));
            }
            found.lock().unwrap_or_else(|e| e.into_inner()).extend(mine);
        }));
    };
    let count = scans.len();
    for (which, (data, before, start, from, to)) in scans.into_iter().enumerate() {
        let (mut at, mut place) = (from, 0);
        while at < to {
            // Cut where pieces end, so that every job sees whole pieces.
            let room = (WIDE_JOB - bytes).max(PIECE);
            let mut next = (at + room).min(to);
            if next < to {
                next -= (start + next) % PIECE;
                if next <= at {
                    next = (at + PIECE - (start + at) % PIECE).min(to);
                }
            }
            group.push((data, before, start, at, next, which, place));
            bytes += next - at;
            place += 1;
            at = next;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    wide(jobs);
    let mut found = std::mem::take(&mut *found.lock().unwrap_or_else(|e| e.into_inner()));
    found.sort_unstable_by_key(|f| (f.0, f.1));
    let mut out = vec![Vec::new(); count];
    for (which, _, pieces) in found {
        out[which].extend(pieces);
    }
    out
}

/// Since the last frame-rate line, of the shader-written ranges looked for
/// on the CPU (copies not in the card's memory): bytes snapshotted in
/// windows outside buffers and in title buffers' copies; bytes compared in
/// windows, in buffers' copies, and of those in copies of 1 MiB or more;
/// ranges compared in windows and in buffers' copies.
static BACK_CLASS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// For the frame-rate line: where the CPU's search for shader writes goes
/// (per frame). A copy of a title buffer can go to the card's memory,
/// where the card does the search (`VICTORY_CARD_BUFFERS_MIN_MB`); a
/// window outside buffers cannot as the code stands.
pub(crate) fn back_line(frames: f64) {
    let c: Vec<f64> = BACK_CLASS.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if c.iter().all(|&v| v == 0.0) {
        return;
    }
    let mb = |v: f64| v / (1 << 20) as f64;
    tracing::info!(
        "shader writes looked for on the CPU per frame: {:.1} MB compared in {:.0} ranges of windows outside buffers ({:.1} MB \
         snapshotted), {:.1} MB in {:.0} ranges of title buffers' copies ({:.1} MB snapshotted), of them {:.1} MB in copies \
         of 1 MiB or more (VICTORY_CARD_BUFFERS_MIN_MB=1 would have the card look there)",
        mb(c[2]),
        c[5],
        mb(c[0]),
        mb(c[3]),
        c[6],
        mb(c[1]),
        mb(c[4]),
    );
}

#[cfg(test)]
mod wide_line_tests {
    use super::{Job, WIDE_LINE_IN_TEST, threads_given, wide, wide_each, wide_queue, workers};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn the_pool_size_is_read_from_1_to_16() {
        assert_eq!(threads_given(None), None);
        assert_eq!(threads_given(Some("x")), None);
        assert_eq!(threads_given(Some("0")), None);
        assert_eq!(threads_given(Some(" 8 ")), Some(8));
        assert_eq!(threads_given(Some("99")), Some(16));
    }

    fn busy(us: u64) {
        let t = std::time::Instant::now();
        while (t.elapsed().as_micros() as u64) < us {
            std::hint::spin_loop();
        }
    }

    /// Other callers' jobs in the queue, the line's calls (nested too) with
    /// the switch off and on: every job of every call runs once, and each
    /// call returns with all of its own done.
    #[test]
    fn the_lines_jobs_first_run_every_job_once() {
        for on in [false, true, false, true] {
            WIDE_LINE_IN_TEST.set(Some(on));
            let _line = crate::join::Counted::here();
            let ran_other = Arc::new(AtomicUsize::new(0));
            let others: Vec<Job> = (0..24)
                .map(|_| {
                    let ran = ran_other.clone();
                    Box::new(move || {
                        busy(50);
                        ran.fetch_add(1, Ordering::Relaxed);
                    }) as Job
                })
                .collect();
            // Queued as another thread would: not the line's.
            let other = std::thread::scope(|s| s.spawn(|| wide_queue(workers(), others, usize::MAX)).join().unwrap());
            const N: usize = 200;
            let hits: Arc<Vec<AtomicUsize>> = Arc::new((0..N * 4).map(|_| AtomicUsize::new(0)).collect());
            {
                let hits = hits.clone();
                wide_each(N, move |i| {
                    hits[i].fetch_add(1, Ordering::Relaxed);
                    // Some long ones cut again, as a big copy is.
                    if i % 50 == 0 {
                        let hits = hits.clone();
                        wide_each(3, move |k| {
                            hits[N + i + k].fetch_add(1, Ordering::Relaxed);
                        });
                    }
                });
            }
            for i in 0..N {
                assert_eq!(hits[i].load(Ordering::Relaxed), 1, "{on} {i}");
            }
            for i in (0..N).step_by(50) {
                for k in 0..3 {
                    assert_eq!(hits[N + i + k].load(Ordering::Relaxed), 1, "{on} {i} {k}");
                }
            }
            other.wait();
            assert_eq!(ran_other.load(Ordering::Relaxed), 24);
            // Plain jobs too.
            let count = Arc::new(AtomicUsize::new(0));
            let jobs: Vec<Job> = (0..9)
                .map(|_| {
                    let c = count.clone();
                    Box::new(move || {
                        c.fetch_add(1, Ordering::Relaxed);
                    }) as Job
                })
                .collect();
            wide(jobs);
            assert_eq!(count.load(Ordering::Relaxed), 9);
        }
        WIDE_LINE_IN_TEST.set(None);
    }

    /// The line's join while another caller's jobs fill the queue: off, the
    /// submitting thread runs them before it waits for its own; on, only its
    /// own. Run with `cargo test --release -p victory-gpu wide_line_bench -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn wide_line_bench() {
        let rounds = 300;
        for (other_us, items, item_us) in [(300u64, 64usize, 5u64), (100, 32, 2), (1000, 200, 3)] {
            for on in [false, true, false, true] {
                WIDE_LINE_IN_TEST.set(Some(on));
                let _line = crate::join::Counted::here();
                let mut walls = Vec::with_capacity(rounds);
                for _ in 0..rounds {
                    // A relay's look: a job for each kept thread and a few more.
                    let others: Vec<Job> = (0..super::wide_threads() + 2).map(|_| Box::new(move || busy(other_us)) as Job).collect();
                    let other = std::thread::scope(|s| s.spawn(|| wide_queue(workers(), others, usize::MAX)).join().unwrap());
                    let began = std::time::Instant::now();
                    wide_each(items, move |_| busy(item_us));
                    walls.push(began.elapsed().as_nanos() as u64);
                    other.wait();
                }
                walls.sort_unstable();
                let mean = walls.iter().sum::<u64>() as f64 / walls.len() as f64;
                println!(
                    "VICTORY_WIDE_LINE={}: others' jobs {} us x {}, the line's call {} items of {} us: median {:.1} us, mean {:.1} us, p90 {:.1} us",
                    u8::from(on),
                    other_us,
                    super::wide_threads() + 2,
                    items,
                    item_us,
                    walls[walls.len() / 2] as f64 / 1e3,
                    mean / 1e3,
                    walls[walls.len() * 9 / 10] as f64 / 1e3
                );
            }
        }
        WIDE_LINE_IN_TEST.set(None);
        println!("{}", super::wide_line_line(1.0));
    }
}

#[cfg(test)]
mod wide_tests {
    use super::{BESIDE_LEAST, BESIDE_OWN_IN_TEST, Job, OWN_PIECE, PIECE, WIDE_JOB, copy_all_beside, copy_groups, copy_jobs, find_pieces, wide};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// `VICTORY_BESIDE_OWN`: the copies beside, taken from their own pieces,
    /// make every byte once, joined (twice), or dropped unjoined, for takes
    /// of one piece, many, and pieces cut across ranges.
    #[test]
    fn own_pieces_beside_make_the_same_bytes() {
        BESIDE_OWN_IN_TEST.set(Some(true));
        for len in [BESIDE_LEAST, OWN_PIECE + 1, 7 * OWN_PIECE + 999, 3 * WIDE_JOB + 4321] {
            let src: Vec<u8> = (0..len).map(|i| (i * 29 + i / 733) as u8).collect();
            let mut cuts: Vec<usize> = [0, 3, 4096, OWN_PIECE - 5, OWN_PIECE + 77, len / 2, len].into_iter().map(|c| c.min(len)).collect();
            cuts.sort_unstable();
            for join in [true, false] {
                let mut dst = vec![0u8; len];
                let (s, d) = (src.as_ptr() as usize, dst.as_mut_ptr() as usize);
                let copies: Vec<(usize, usize, usize)> = cuts.windows(2).map(|w| (s + w[0], d + w[0], w[1] - w[0])).collect();
                let beside = copy_all_beside(copies);
                if join {
                    beside.join();
                    beside.join();
                }
                drop(beside);
                assert!(src == dst, "{len} bytes, joined: {join}");
            }
        }
        BESIDE_OWN_IN_TEST.set(None);
    }

    /// The groups cut the same bytes as the jobs: every range in order,
    /// whole, each group at most the size asked.
    #[test]
    fn copy_groups_cover_each_byte_once() {
        let copies = vec![(0usize, 1 << 40, 10usize), (100, (1 << 40) + 100, OWN_PIECE * 3 + 5), (1 << 30, (1 << 41), 0), (1 << 31, (1 << 42), 7)];
        let groups = copy_groups(copies.clone(), OWN_PIECE);
        assert!(groups.iter().all(|g| g.iter().map(|c| c.2).sum::<usize>() <= OWN_PIECE));
        let mut flat: Vec<(usize, usize, usize)> = Vec::new();
        for (src, dst, len) in groups.into_iter().flatten() {
            match flat.last_mut() {
                Some(last) if last.0 + last.2 == src && last.1 + last.2 == dst => last.2 += len,
                _ => flat.push((src, dst, len)),
            }
        }
        let want: Vec<_> = copies.into_iter().filter(|c| c.2 > 0).collect();
        assert_eq!(flat, want);
    }

    /// Offline microbenchmark (ignored; `cargo test --release -p victory-gpu
    /// beside_own_bench -- --ignored --nocapture`): a submission's take of
    /// `BENCH_TAKE_KB` (1700) joined at once, as a published submission does,
    /// while the pool is busy with other work (`BENCH_BUSY_US` per job, 150,
    /// one job per kept thread queued before each take), with and without
    /// `VICTORY_BESIDE_OWN`. Prints the median and mean of the join's wall.
    #[test]
    #[ignore]
    fn beside_own_bench() {
        let knob = |name: &str, or: usize| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(or);
        let (take, busy, rounds) = (knob("BENCH_TAKE_KB", 1700) << 10, knob("BENCH_BUSY_US", 150) as u64, knob("BENCH_ROUNDS", 300));
        // Sources and destinations apart for each round (cold-ish, as the
        // CPU sides are), cycled.
        const SETS: usize = 16;
        let src: Vec<Vec<u8>> = (0..SETS).map(|k| (0..take).map(|i| (i + k) as u8).collect()).collect();
        let mut dst: Vec<Vec<u8>> = (0..SETS).map(|_| vec![0u8; take]).collect();
        for own in [false, true, false, true] {
            BESIDE_OWN_IN_TEST.set(Some(own));
            let mut walls = Vec::with_capacity(rounds);
            for r in 0..rounds {
                // Other work in the pool's queue first.
                let others: Vec<Job> = (0..super::wide_threads())
                    .map(|_| {
                        Box::new(move || {
                            let t = std::time::Instant::now();
                            while (t.elapsed().as_micros() as u64) < busy {
                                std::hint::spin_loop();
                            }
                        }) as Job
                    })
                    .collect();
                let other = super::wide_queue(super::workers(), others, usize::MAX);
                let (s, d) = (src[r % SETS].as_ptr() as usize, dst[r % SETS].as_mut_ptr() as usize);
                // Some ranges, as a take's runs.
                let copies: Vec<(usize, usize, usize)> = (0..take / (64 << 10)).map(|i| (s + i * (64 << 10), d + i * (64 << 10), 64 << 10)).collect();
                let began = std::time::Instant::now();
                let beside = copy_all_beside(copies);
                beside.join();
                walls.push(began.elapsed().as_nanos() as u64);
                drop(beside);
                other.wait();
            }
            walls.sort_unstable();
            let mean = walls.iter().sum::<u64>() as f64 / walls.len() as f64;
            println!(
                "VICTORY_BESIDE_OWN={}: take {} KiB, pool busy {} us a thread: join median {:.1} us, mean {:.1} us, p90 {:.1} us",
                u8::from(own),
                take >> 10,
                busy,
                walls[walls.len() / 2] as f64 / 1e3,
                mean / 1e3,
                walls[walls.len() * 9 / 10] as f64 / 1e3
            );
        }
        BESIDE_OWN_IN_TEST.set(None);
        assert!(src.iter().zip(&dst).all(|(a, b)| a == b));
    }

    /// Every job runs once, however many there are, and `wide` returns
    /// only when all have.
    #[test]
    fn all_jobs_run_before_wide_returns() {
        for n in [0usize, 1, 2, 7, 300] {
            let ran = Arc::new(AtomicUsize::new(0));
            let jobs: Vec<Job> = (0..n)
                .map(|i| {
                    let ran = ran.clone();
                    Box::new(move || {
                        ran.fetch_add(i + 1, Ordering::Relaxed);
                    }) as Job
                })
                .collect();
            wide(jobs);
            assert_eq!(ran.load(Ordering::Relaxed), n * (n + 1) / 2, "{n} jobs");
        }
    }

    /// Copies cut into jobs copy every byte once: long ones, short ones
    /// and empty ones.
    #[test]
    fn copies_cut_into_jobs_copy_the_same_bytes() {
        let len = 3 * WIDE_JOB + 12345;
        let src: Vec<u8> = (0..len).map(|i| (i * 31 + i / 977) as u8).collect();
        let mut dst = vec![0u8; len];
        let (s, d) = (src.as_ptr() as usize, dst.as_mut_ptr() as usize);
        // Ranges of the buffer, each to the same offsets of the other.
        let cuts = [0, 1, 1, 4096, 70_000, WIDE_JOB + 3, 2 * WIDE_JOB + 3, 2 * WIDE_JOB + 9, len];
        let copies: Vec<(usize, usize, usize)> = cuts.windows(2).map(|w| (s + w[0], d + w[0], w[1] - w[0])).collect();
        let jobs = copy_jobs(copies);
        assert!(jobs.len() >= 3);
        wide(jobs);
        assert!(src == dst);
    }

    /// Copies given to the kept threads are all made once joined, joined
    /// again at once, and made as well when dropped unjoined; under
    /// [`BESIDE_LEAST`] before the call returns. From ProjectLeonida/mandy
    /// 7b907de52.
    #[test]
    fn copies_beside_are_made_when_joined_or_dropped() {
        let len = 2 * WIDE_JOB + 4321;
        let src: Vec<u8> = (0..len).map(|i| (i * 13 + i / 511) as u8).collect();
        let cuts = [0, 7, 4096, WIDE_JOB + 1, len];
        for join in [true, false] {
            let mut dst = vec![0u8; len];
            let (s, d) = (src.as_ptr() as usize, dst.as_mut_ptr() as usize);
            let copies: Vec<(usize, usize, usize)> = cuts.windows(2).map(|w| (s + w[0], d + w[0], w[1] - w[0])).collect();
            let beside = copy_all_beside(copies);
            if join {
                beside.join();
                beside.join();
            }
            drop(beside);
            assert!(src == dst, "joined: {join}");
        }
        let short = BESIDE_LEAST - 1;
        let mut dst = vec![0u8; short];
        let beside = copy_all_beside(vec![(src.as_ptr() as usize, dst.as_mut_ptr() as usize, short)]);
        assert!(src[..short] == dst[..]);
        drop(beside);
    }

    /// The pieces found on several threads are the ones a walk piece by
    /// piece finds, for copies that start anywhere in a 64 KiB piece of
    /// title memory and ranges that start and end anywhere.
    #[test]
    fn pieces_found_wide_are_those_found_one_by_one() {
        let len = 5 * WIDE_JOB / 2 + 777;
        let old: Vec<u8> = (0..len).map(|i| (i * 7 + i / 513) as u8).collect();
        let mut now = old.clone();
        // Changes: single bytes at piece edges, a run across two pieces,
        // the last byte, and nothing in between.
        for at in [0usize, 1, PIECE - 1, PIECE, 3 * PIECE + 5, WIDE_JOB - 1, WIDE_JOB, WIDE_JOB + PIECE / 2, 2 * WIDE_JOB + 9, len - 1] {
            now[at] ^= 0x5a;
        }
        for byte in &mut now[9 * PIECE - 40..9 * PIECE + 40] {
            *byte ^= 0x01;
        }
        let (data, before) = (now.as_ptr() as usize, old.as_ptr() as usize);
        let mut scans = Vec::new();
        let mut wanted = Vec::new();
        for start in [0usize, 4096, PIECE - 16, 0xd_b790_df00] {
            for (from, to) in [(0, len), (0, 1), (1, 2), (PIECE - 1, PIECE + 1), (3 * PIECE, 3 * PIECE), (12345, len - 1), (WIDE_JOB - 3, 2 * WIDE_JOB + 10)] {
                scans.push((data, before, start, from, to));
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    if now[at..at + n] != old[at..at + n] {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                wanted.push(pieces);
            }
        }
        // A scan of nothing (a range whose snapshot is gone).
        scans.push((0, 0, 0, 0, 0));
        wanted.push(Vec::new());
        assert_eq!(find_pieces(scans), wanted);
    }
}

/// What [`Shadow::copy_back`] does with a piece that differs from the
/// snapshot: `host` is the copy's bytes there, `old` the snapshot's. From
/// the first byte that differs to the last, title memory is read into
/// `title` (scratch, sized to that stretch) by `read` (the stretch's offset
/// in the piece, where to), the GPU's bytes are put in and `host` takes the
/// result. The stretch's offset in the piece and its length if that changed
/// title memory; none if nothing differs or title memory is not there.
/// `runs` takes the runs of the stretch (offsets into `title`, lengths)
/// whose bytes are the GPU's and differ from the title's as read: only
/// those are to be written, so a title write that lands between the read
/// and the write elsewhere in the stretch stays (upstream VIctory #2009).
/// `mask` is scratch.
fn back_piece(
    host: &mut [u8],
    old: &[u8],
    title: &mut Vec<u8>,
    mask: &mut Vec<u8>,
    runs: &mut Vec<(usize, usize)>,
    read: impl FnOnce(usize, &mut [u8]) -> bool,
) -> Option<(usize, usize)> {
    runs.clear();
    // From the first byte that differs to the last: title memory is read
    // and written there only (a shader that sets a few words of a piece
    // cost a read, a walk and a write of all 64 KiB of it).
    let first = first_difference(host, old)?;
    let last = last_difference(host, old).unwrap_or(first);
    let n = last + 1 - first;
    let (host, old) = (&mut host[first..=last], &old[first..=last]);
    title.clear();
    title.resize(n, 0);
    if !read(first, title) {
        return None;
    }
    // Title memory with the GPU's bytes put in; the copy takes the title's
    // bytes in turn.
    // Without a branch, so the loop runs many bytes at a time: the GPU's
    // byte where the copy's byte is not what it was before the submission
    // and the title left its byte as it was, else the title's. (With the
    // two searches above this was 44 ms a frame for 970 pieces.)
    // Where the shader and the title both changed a byte while the GPU ran,
    // the title's stays: the shader computed its byte from the copy's older
    // data (one cleared a bit of a record the title had already replaced,
    // and copying it back broke the title's object: an access violation
    // through 0xffffffff00000000; PalmVIDev e0b70476, VIctory f39c6c2).
    mask.clear();
    mask.resize(n, 0);
    let mut differs = 0u8;
    for (((t, h), o), m) in title.iter_mut().zip(host.iter_mut()).zip(old).zip(mask.iter_mut()) {
        let gpu = if (*h != *o) & (*t == *o) { 0xffu8 } else { 0 };
        let merged = (*t & !gpu) | (*h & gpu);
        *m = merged ^ *t;
        differs |= *m;
        *t = merged;
        *h = merged;
    }
    if differs == 0 {
        return None;
    }
    let mut i = 0;
    while i < n {
        while i < n && mask[i] == 0 {
            i += 1;
        }
        let start = i;
        while i < n && mask[i] != 0 {
            i += 1;
        }
        if i > start {
            runs.push((start, i - start));
        }
    }
    Some((first, n))
}

/// Since the last frame-rate line, of [`Shadow::merge_under_writes`]: pages
/// compared, changed runs put in, and their bytes.
static MERGED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Since the last frame-rate line, with [`under_parts`]: [0] pages read in
/// their written parts only, [1] pages read whole, [2] bytes of title memory
/// read for both, [3] pages whose parts left out a changed byte (only counted
/// with [`under_parts_check`]).
static UNDER_PARTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`UNDER_PARTS`], taken.
pub(crate) fn under_parts_stats() -> [u64; 4] {
    std::array::from_fn(|i| UNDER_PARTS[i].swap(0, Ordering::Relaxed))
}

/// Whether [`Shadow::merge_under_writes`] reads, of a page the copy took
/// before, only the 4 KiB parts the journal shows written since
/// (`VICTORY_UNDER_PARTS=1`; off by default: the whole page, as before).
///
/// It compares title memory with the copy's reference under the flights'
/// writes, 64 KiB a page: in edsuuu/VI-BR-PORT's prison walk some 330 pages a
/// frame, 21 MB read and compared for 3-5 MB that changed, 7.8% of the
/// submitting thread. A part the title did not write since the copy took the
/// page is as the copy took it, so it holds no changed byte; the refresh
/// already takes only the written parts the same way (`copy_stale`,
/// [`by_parts`], with the same `crate::watch::parts_written`). A page never
/// taken, and one the journal names no part of, is read whole. A page whose
/// parts are not all put in (the budget of runs ran out, or a part could not
/// be read) keeps the runs of the parts that were, and is not marked taken:
/// it is looked at again. From edsuuu/VI-BR-PORT 93912c270 (ported there from
/// Kemerd/VIctory-NVIDIA-RT e994b9005 and cdef33923), adapted to our merge.
pub(crate) fn under_parts() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_UNDER_PARTS") || under_parts_check())
}

/// The check of [`under_parts`] (`VICTORY_UNDER_PARTS_CHECK=1`, which turns
/// it on too; off by default): each page read in parts is read whole as well,
/// and one whose whole compare finds a changed byte outside the parts is
/// counted, said, and merged whole. Slower than either; for a run that is to
/// show the parts leave nothing out. From edsuuu/VI-BR-PORT 93912c270.
fn under_parts_check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_UNDER_PARTS_CHECK"))
}

/// The parts to read of each of the `stale` pages ([`under_parts`]): `took`
/// says at which asking the copy took each (0: never). `written` is
/// `crate::watch::parts_written` (a parameter for the tests). A page never
/// taken, and one the journal names no part of, is read whole (all bits).
/// From edsuuu/VI-BR-PORT 93912c270.
fn page_parts(stale: &[usize], took: &[u64], written: impl FnOnce(&[(usize, u64)]) -> Vec<u16>) -> Vec<u16> {
    if took.len() != stale.len() {
        return vec![u16::MAX; stale.len()];
    }
    let seen: Vec<(usize, u64)> = stale.iter().zip(took).filter(|&(_, &t)| t != 0).map(|(&page, &t)| (page, t)).collect();
    let mut answers = if seen.is_empty() { Vec::new() } else { written(&seen) }.into_iter();
    took.iter()
        .map(|&t| match (t, if t == 0 { None } else { answers.next() }) {
            (0, _) | (_, None | Some(0)) => u16::MAX,
            (_, Some(parts)) => parts,
        })
        .collect()
}

/// The ranges of `[lo, lo + n)` (inside one page) that lie in the parts of
/// `parts` (bit k: the k-th 4 KiB of the page), parts side by side as one
/// range, in order. All bits set gives the one range `[lo, lo + n)`. From
/// edsuuu/VI-BR-PORT 93912c270.
fn part_ranges(lo: usize, n: usize, parts: u16) -> Vec<(usize, usize)> {
    if parts == u16::MAX || n == 0 {
        return if n == 0 { Vec::new() } else { vec![(lo, lo + n)] };
    }
    let base = lo / PAGE * PAGE;
    let mut ranges = Vec::new();
    let mut k = 0;
    while k < PAGE / KERNEL_PAGE {
        if parts >> k & 1 == 0 {
            k += 1;
            continue;
        }
        let first = k;
        while k < PAGE / KERNEL_PAGE && parts >> k & 1 != 0 {
            k += 1;
        }
        let (a, b) = ((base + first * KERNEL_PAGE).max(lo), (base + k * KERNEL_PAGE).min(lo + n));
        if a < b {
            ranges.push((a, b));
        }
    }
    ranges
}

/// Whether a changed byte of `whole` against `held` (both from title address
/// `lo`) lies outside `ranges` (title addresses). For [`under_parts_check`].
fn changed_outside(lo: usize, whole: &[u8], held: &[u8], ranges: &[(usize, usize)]) -> bool {
    let inside = |at: usize| ranges.iter().any(|&(a, b)| a <= lo + at && lo + at < b);
    changed_runs(whole, held).into_iter().any(|(r, m)| (r..r + m).any(|at| !inside(at)))
}

/// Why [`Shadow::merge_under_writes`] last left the caller to wait.
static STALE_WHY: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn note_stale(why: usize) {
    STALE_WHY.store(why, Ordering::Relaxed);
}

/// [`STALE_WHY`] in words (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn stale_why() -> &'static str {
    const WHY: [&str; 4] = [
        "the memory is not watched",
        "the journal does not say what was written",
        "more changed runs than a submission sends up",
        "no snapshot",
    ];
    WHY[STALE_WHY.load(Ordering::Relaxed).min(3)]
}

/// Since the last frame-rate line, where [`Shadow::merge_under_writes`]'s
/// time went, in ns: 0 asking which pages were written, 1 finding the
/// stale ones, 2 waiting for the locks, 3 the pages compared (the wall
/// time), 4 noting the runs; summed over threads: 5 reading title memory,
/// 6 comparing and putting in. Then 7 (unused), 8 stale pages, 9 calls.
pub(crate) static UNDER_NS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

fn under_ns(i: usize, since: std::time::Instant) -> std::time::Instant {
    let now = std::time::Instant::now();
    UNDER_NS[i].fetch_add((now - since).as_nanos() as u64, Ordering::Relaxed);
    now
}

/// [`UNDER_NS`], taken.
pub(crate) fn under_stats() -> [u64; 10] {
    std::array::from_fn(|i| UNDER_NS[i].swap(0, Ordering::Relaxed))
}

/// [`MERGED`], taken.
pub(crate) fn merged_stats() -> [u64; 3] {
    [0, 1, 2].map(|i| MERGED[i].swap(0, Ordering::Relaxed))
}

/// Adds the time since it was made to [`UNDER_NS`]`[6]` when dropped.
struct Compared(std::time::Instant);

impl Drop for Compared {
    fn drop(&mut self) {
        under_ns(6, self.0);
    }
}

/// The runs of bytes where `now` differs from `was` (of one length), as
/// (offset, bytes) in order: every differing byte is in a run and no equal
/// byte is.
///
/// With [`changed_runs_simd`], 32 bytes at a time as one mask of the bytes
/// that differ, whose edges are the runs' starts and ends
/// ([`changed_runs_avx2`]); the walk ([`changed_runs_walk`]) goes a byte at a
/// time through every run and every short gap between runs, which is most
/// of a page that changed in many places. The same runs either way
/// (`changed_runs_by_masks_are_the_walks`).
fn changed_runs(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    #[cfg(target_arch = "x86_64")]
    if changed_runs_simd() {
        // SAFETY: the processor has AVX2 (`changed_runs_simd`).
        return unsafe { changed_runs_avx2(now, was) };
    }
    changed_runs_walk(now, was)
}

/// Whether [`changed_runs`] finds the runs 32 bytes at a time
/// (`VICTORY_CHANGED_RUNS_SIMD=1`; off by default): only on a processor
/// with AVX2, checked once at run time (without it, the walk as before).
///
/// From SandBar-developer/VIctory-SandBar 19eb334826
/// (`VICTORY_CHANGED_RUNS_SIMD`, on unless 0 there; from the nvictory fork,
/// where it took 3.8 ms a frame off its submitting thread at equal draws).
/// Measured offline (`changed_runs_costs`, release, 64 KiB in the cache):
/// a byte in 256 changed 5.9 -> 2.3 us, a dword in 16 31.6 -> 8.6 us, every
/// other byte 148 -> 49 us (their numbers; ours in the round's report).
/// Used by the refreshes under flights' writes, the copy-back's merges and
/// the card copies' compares.
#[cfg(target_arch = "x86_64")]
fn changed_runs_simd() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_CHANGED_RUNS_SIMD");
        let avx2 = std::arch::is_x86_feature_detected!("avx2");
        if on {
            tracing::info!(avx2, "changed runs found 32 bytes at a time (VICTORY_CHANGED_RUNS_SIMD=1; without AVX2 the walk)");
        }
        on && avx2
    })
}

/// [`changed_runs`] by masks of 32 bytes (equal stretches 128 bytes at a
/// time). From SandBar-developer/VIctory-SandBar 19eb334826.
///
/// # Safety
/// The processor has AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn changed_runs_avx2(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    use std::arch::x86_64::{_mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_or_si256, _mm256_testz_si256, _mm256_xor_si256};
    let n = now.len().min(was.len());
    let (pa, pb) = (now.as_ptr(), was.as_ptr());
    // Bit k set where byte k of the 32 at `at` differs.
    let differ = |at: usize| -> u32 {
        // SAFETY: the callers' 32 bytes at `at` lie inside the first `n` of
        // both; AVX2 is there (the function's contract).
        unsafe {
            let x = _mm256_loadu_si256(pa.add(at).cast());
            let y = _mm256_loadu_si256(pb.add(at).cast());
            !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(x, y)) as u32)
        }
    };
    // Whether the 128 bytes at `at` are equal.
    let same128 = |at: usize| -> bool {
        // SAFETY: as `differ`, for 128 bytes.
        unsafe {
            let x = |k: usize| _mm256_xor_si256(_mm256_loadu_si256(pa.add(at + k).cast()), _mm256_loadu_si256(pb.add(at + k).cast()));
            let any = _mm256_or_si256(_mm256_or_si256(x(0), x(32)), _mm256_or_si256(x(64), x(96)));
            _mm256_testz_si256(any, any) != 0
        }
    };
    let mut runs = Vec::new();
    // The start of the run being walked, if in one.
    let mut open: Option<usize> = None;
    let mut i = 0;
    while i + 32 <= n {
        if open.is_none() {
            // Equal bytes, 128 at a time while they last.
            while i + 128 <= n && same128(i) {
                i += 128;
            }
            if i + 32 > n {
                break;
            }
        }
        let m = differ(i);
        // Bit k is set where byte k starts a run (differs, and the byte
        // before does not) or ends one (equal, and the byte before differs).
        let mut edges = m ^ ((m << 1) | u32::from(open.is_some()));
        while edges != 0 {
            let k = i + edges.trailing_zeros() as usize;
            edges &= edges - 1;
            match open.take() {
                None => open = Some(k),
                Some(s) => runs.push((s, k - s)),
            }
        }
        i += 32;
    }
    for k in i..n {
        match (now[k] != was[k], open) {
            (true, None) => open = Some(k),
            (false, Some(s)) => {
                runs.push((s, k - s));
                open = None;
            }
            _ => {}
        }
    }
    if let Some(s) = open {
        runs.push((s, n - s));
    }
    runs
}

/// [`changed_runs`] a byte at a time through the runs (equal stretches many
/// at a time), as before the masks.
fn changed_runs_walk(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    let n = now.len().min(was.len());
    let mut runs = Vec::new();
    let mut i = 0;
    while i < n {
        // Equal bytes, many at a time while they last (a page looked at
        // under a flight's writes hardly ever differs at all).
        while i + 512 <= n && now[i..i + 512] == was[i..i + 512] {
            i += 512;
        }
        while i + 8 <= n && now[i..i + 8] == was[i..i + 8] {
            i += 8;
        }
        while i < n && now[i] == was[i] {
            i += 1;
        }
        if i >= n {
            break;
        }
        let first = i;
        while i < n && now[i] != was[i] {
            i += 1;
        }
        runs.push((first, i - first));
    }
    runs
}

/// The kernel's page.
const KERNEL_PAGE: usize = 4096;

/// Whether a refresh under a flight's writes leaves alone, in a copy in the
/// card's memory, a 64 KiB page that a landing lately put bytes into through
/// another address of the same pages (`VICTORY_ALIAS_LANDINGS=1`; off by
/// default): the page is not compared, nothing of it goes up, and it stays
/// to be taken once no flight holds it.
///
/// Why: the title shows the pages of its 25 MB buffer of skinned vertices
/// (`0xac9360000+0x1900000`) at five other addresses too, and another host
/// copy over one of them (another resource in the same memory) is written by
/// shaders as well. Its landing puts its card's bytes into title memory; this
/// copy's CPU side does not take them, so its next refresh under the
/// skinning flights' writes took them for the title's and sent them up, in
/// the prelude of a later submission: over the vertices the skinning had
/// written on the card since (stage 3, `VICTORY_LATE_WAIT=3`, where flights
/// hold the buffer without a break). The landing came first in the card's
/// order (landings are in order, and the skinning's flight was still in the
/// air), so the card's vertices are the newer ones. Run src3
/// (`VICTORY_UPCOPY_CHECK=1`, who wrote each word noted): of 0.73 M words sent
/// so under flights' writes to that buffer, 0.73 M had been put there by a
/// landing through another address of its pages, 115 by anything else; each
/// of the 29 "older values sent up" over the card's whose source was known
/// was one (values such as 0xf8003c00 and 0xfffe03ff over skinned floats).
/// Through the same address (AnyXboxX 304b08b, `L6_LATE_ALIAS`) none.
///
/// What it leaves out: words of such a page that the title's CPU wrote, and
/// words the other copy wrote that this copy's shaders do not, reach the
/// card when the page is next taken with no flight holding it (as at stage
/// 2, where the line empties every frame), not under the flights' writes.
pub(crate) fn alias_landings() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_ALIAS_LANDINGS"))
}

/// The 64 KiB pages (by number) a landing put bytes into through another
/// address of their memory ([`alias_landings`]), and the frame it did.
static ALIAS_LANDED: Mutex<std::collections::BTreeMap<usize, u64>> = Mutex::new(std::collections::BTreeMap::new());

/// Since the last frame-rate line: pages left alone so.
pub(crate) static ALIAS_LEFT: AtomicU64 = AtomicU64::new(0);

/// A landing put bytes into the 64 KiB page at `page` (an address in it)
/// through another address of the same memory (`crate::watch`).
pub(crate) fn alias_landed(page: usize) {
    if alias_landings() {
        ALIAS_LANDED.lock().unwrap_or_else(|e| e.into_inner()).insert(page / PAGE, crate::frame::current());
    }
}

/// Whether [`alias_landed`] said so of page `page` (a number) in the last
/// two frames.
fn alias_landed_lately(page: usize) -> bool {
    let at = ALIAS_LANDED.lock().unwrap_or_else(|e| e.into_inner()).get(&page).copied();
    at.is_some_and(|f| crate::frame::current().saturating_sub(f) <= 2)
}

/// Whether a refresh looks if what counts as written is only what a landing
/// put there, and then sends nothing of it up (`VICTORY_LAND_ECHO=0`: it copies
/// and sends it, as before).
///
/// What shaders wrote comes down, goes into title memory and into the CPU's
/// side of the copy alike. In memory the kernel watches that is a write like
/// any other (it cannot be told as the guards' blocks can, `crate::land`), and
/// the next refresh of it copied the pages and sent them up again: in the dorm
/// 14.4 MB a frame of one copy of 90 MB whose 263 pieces were all fetched and
/// all sent, 28 of 72 MB over the bus in all (run submit-2). Only pages a
/// landing was noted in are compared, 4 KiB at a time: a page that is not the
/// same goes up whole, as before, and so does every other.
fn land_echo() -> bool {
    crate::toggled!("VICTORY_LAND_ECHO")
}

// From ProjectLeonida/mandy 6d0ba44f03, d920d850d0 (LEONIDA_TAKE_BLOCKS).
/// Whether every page a copy in the card's memory held before and that is
/// written since is looked at 4 KiB at a time as [`land_echo`] looks at the
/// pages a landing wrote, and only the 4 KiB that changed go up
/// (`VICTORY_TAKE_BLOCKS=1`; off by default here, to be measured: the page
/// goes up whole; `VICTORY_AB` can name it).
///
/// Why (mandy's runs, RTX 4060 Ti): standing, the pages of such copies that
/// the title wrote were 26 MB a frame and the dwords it changed in them 3 MB;
/// sent whole they were 27 MB a frame over the bus. Sending only the dwords
/// made 280,000 ranges a frame, 5 ms more of the submitting thread; blocks of
/// 4 KiB are few ranges: 10 MB sent a frame, the frame's median -1.7 ms, the
/// submitting thread -1.9 ms (it writes the 4 KiB that changed, not the page).
///
/// What it cannot know, as [`land_echo`]: a 4 KiB the title wrote back to the
/// value the CPU's side holds is not sent; where a shader wrote the card's
/// side in between through a view nobody declared, the shader's stays.
pub(crate) fn take_blocks() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_TAKE_BLOCKS") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_TAKE_BLOCKS"))
}

/// Since the last frame-rate line: bytes found to be a landing's alone, and
/// bytes a landing was noted in that were the title's too.
pub(crate) static ECHO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

// From trustno1-coder/VIctory-NVIDIA c4a7a7be4e and 44c473be93: memory
// classes of title memory, and shader writes copied back by class.

/// Memory classes of title memory by the protection the title asked for
/// (GDK `XMemVirtualAlloc`, graphics memory overview): who may read what
/// the GPU writes there, on the console.
pub(crate) mod mem_class {
    /// No protection known for the address (not the title's XMem memory).
    pub const UNKNOWN: usize = 0;
    /// `PAGE_GRAPHICS_READONLY` / `EXECUTE` / `EXECUTE_READ`: shaders cannot write it.
    pub const GPU_READONLY: usize = 1;
    /// `PAGE_WRITECOMBINE` with a GPU-writable bit ("garlic"): the CPU writes
    /// it and reads it only uncached, which titles avoid.
    pub const WRITE_COMBINED: usize = 2;
    /// `PAGE_GRAPHICS_COHERENT` ("onion"): CPU cached and GPU coherent, the
    /// memory made for the CPU to read what the GPU wrote.
    pub const COHERENT: usize = 3;
    /// CPU cached, GPU-writable, not coherent ("cached garlic", 0x2004): the
    /// CPU may read GPU writes only after the title's own GPU L2 write-back.
    pub const NONCOHERENT: usize = 4;
    /// No GPU bits (`PAGE_READWRITE` alone, `PAGE_GRAPHICS_NOACCESS`): the
    /// GPU reaches it only through another mapping of the same pages.
    pub const CPU_ONLY: usize = 5;
    pub const COUNT: usize = 6;
    pub const NAMES: [&str; COUNT] = ["unknown", "gpu-ro", "wc", "coherent", "noncoherent", "cpu-only"];

    pub fn of_protection(p: u32) -> usize {
        const RO: u32 = 0x1000 | 0x4000 | 0x8000;
        const RW: u32 = 0x2000 | 0x1_0000;
        if p & RW != 0 {
            if p & 0x2_0000 != 0 {
                COHERENT
            } else if p & 0x400 != 0 {
                WRITE_COMBINED
            } else {
                NONCOHERENT
            }
        } else if p & RO != 0 {
            GPU_READONLY
        } else {
            CPU_ONLY
        }
    }
}

/// The protection the title last asked for each range of its memory, as
/// non-overlapping `start -> (end, protection)` ([`title_memory_protection`]).
static PROTECTIONS: RwLock<BTreeMap<u64, (u64, u32)>> = RwLock::new(BTreeMap::new());

/// The title asked for `[at, at + len)` with `protect` (the console's flags,
/// GPU bits included): a newer protection replaces older ones in the range.
pub fn title_memory_protection(at: usize, len: usize, protect: u32) {
    if len == 0 {
        return;
    }
    let (a, b) = (at as u64, at as u64 + len as u64);
    let mut all = PROTECTIONS.write().unwrap_or_else(|e| e.into_inner());
    cut_protections(&mut all, a, b);
    all.insert(a, (b, protect));
}

/// Takes `[a, b)` out of the records, keeping the parts of ranges outside it.
fn cut_protections(all: &mut BTreeMap<u64, (u64, u32)>, a: u64, b: u64) {
    let hit: Vec<(u64, u64, u32)> =
        all.range(..b).rev().take_while(|(_, (e, _))| *e > a).map(|(&s, &(e, p))| (s, e, p)).collect();
    // (A range starting before `a` that ends before it stops the walk; one
    // further back cannot reach `a`, as the records do not overlap.)
    for (s, e, p) in hit {
        all.remove(&s);
        if s < a {
            all.insert(s, (a, p));
        }
        if e > b {
            all.insert(b, (e, p));
        }
    }
}

/// The title let go of `[at, at + len)` (`len` 0: of the record at `at`).
pub(crate) fn protection_freed(at: usize, len: usize) {
    let mut all = PROTECTIONS.write().unwrap_or_else(|e| e.into_inner());
    if all.is_empty() {
        return;
    }
    if len == 0 {
        all.remove(&(at as u64));
    } else {
        cut_protections(&mut all, at as u64, at as u64 + len as u64);
    }
}

/// `[address, address + len)` cut where its memory class changes.
pub(crate) fn class_pieces(address: u64, len: u64) -> Vec<(u64, u64, usize)> {
    let end = address.saturating_add(len);
    let all = PROTECTIONS.read().unwrap_or_else(|e| e.into_inner());
    let mut out: Vec<(u64, u64, usize)> = Vec::new();
    let mut push = |a: u64, b: u64, c: usize| {
        if a >= b {
            return;
        }
        match out.last_mut() {
            Some(last) if last.2 == c && last.1 == a => last.1 = b,
            _ => out.push((a, b, c)),
        }
    };
    let mut at = address;
    let first = all.range(..=address).next_back().filter(|(_, (e, _))| *e > address).map(|(&s, _)| s);
    for (&s, &(e, p)) in all.range(first.unwrap_or(address)..end) {
        if s > at {
            push(at, s.min(end), mem_class::UNKNOWN);
        }
        push(s.max(at), e.min(end), mem_class::of_protection(p));
        at = e.max(at);
        if at >= end {
            break;
        }
    }
    if at < end {
        push(at, end, mem_class::UNKNOWN);
    }
    out
}

/// The memory class of the title memory at `address`, for the copies'
/// census ([`crate::census`]).
pub(crate) fn class_at(address: u64) -> usize {
    class_pieces(address, 1).first().map_or(mem_class::UNKNOWN, |p| p.2)
}

/// Whether the per-class counters run (`VICTORY_UNIFIED_STATS=1`): each
/// looks the class up under a lock shared by every refreshing thread.
fn unified_stats() -> bool {
    crate::switch::on("VICTORY_UNIFIED_STATS")
}

/// Shader-written bytes per memory class since the last frame-rate line:
/// [0] declared, [1] given to the copy-back, [2] left on the card by
/// [`unified_back`].
static CLASS_BYTES: [[AtomicU64; mem_class::COUNT]; 3] = [const { [const { AtomicU64::new(0) }; mem_class::COUNT] }; 3];

/// Which memory classes still get shader writes copied back to title memory
/// (`VICTORY_UNIFIED_BACK`, a comma list of class names, `all`, or unset:
/// every class, as before). Classes left out keep what shaders wrote on
/// the host side: the title's CPU does not see it.
///
/// trustno1's measurement (RTX 5090, Series S, 4K DLSS Performance, the
/// opening, 330 s runs alternating with unswitched ones), with
/// `wc,coherent,cpu-only,unknown`, `VICTORY_WC_PIECES=2`,
/// `VICTORY_WC_NO_BACK_PC=1`, `VICTORY_WC_NO_BACK_MIN_BYTES=1024` (and
/// their launcher's `VICTORY_WC_NO_BACK=1`): frame time -8 % early (31.3 ->
/// 28.9 ms), -5 % later; copy-back 12.9 -> 10 ms, +1 fps on a 5070 Ti, 5090
/// and 4080 SUPER (#3838). Not used by them with hardware ray tracing (the
/// DXR lighting is swapped every frame).
fn unified_back() -> Option<[bool; mem_class::COUNT]> {
    static KEEP: std::sync::OnceLock<Option<[bool; mem_class::COUNT]>> = std::sync::OnceLock::new();
    *KEEP.get_or_init(|| {
        let v = std::env::var("VICTORY_UNIFIED_BACK").ok()?;
        if v.trim().is_empty() || v.trim() == "all" {
            return None;
        }
        let mut keep = [false; mem_class::COUNT];
        for name in v.split(',').map(str::trim) {
            match mem_class::NAMES.iter().position(|n| *n == name) {
                Some(i) => keep[i] = true,
                None => tracing::warn!(name, "VICTORY_UNIFIED_BACK: no such memory class"),
            }
        }
        tracing::info!(
            kept = mem_class::NAMES.iter().zip(keep).filter(|(_, k)| *k).map(|(n, _)| *n).collect::<Vec<_>>().join(","),
            "VICTORY_UNIFIED_BACK: shader writes copied back only in these memory classes"
        );
        Some(keep)
    })
}

/// Shader writes into `[address, address + len)`: counted per class; with
/// [`unified_back`], the pieces still to be copied back (all of it without).
/// `left`: the caller leaves all of it on the host side (counted only).
/// `wc_left`: the declared range is one the write-combined rule leaves on
/// the card (`VICTORY_WC_NO_BACK`, `crate::wc`): its write-combined pieces
/// stay there even when the class is kept (small write-combined copies hold
/// results the title reads back, such as exposure: leaving all of them
/// overexposed the opening).
///
/// `owner`: the copy the shaders write. A piece another host copy also holds
/// is copied back whatever its class (`VICTORY_UNIFIED_ALIAS`, on unless 0):
/// that copy is brought up to date from title memory, so a write left on
/// the card is lost to it (faces came out with vertices pulled to one point
/// without this).
fn unified_pieces(address: u64, len: u64, left: bool, wc_left: bool, owner: Option<&Shadow>) -> Vec<(u64, u64)> {
    let keep = unified_back();
    if keep.is_none() && !unified_stats() {
        return if left { Vec::new() } else { vec![(address, address + len)] };
    }
    let pieces = class_pieces(address, len);
    let mut out = Vec::with_capacity(pieces.len());
    for (a, b, c) in pieces {
        CLASS_BYTES[0][c].fetch_add(b - a, Ordering::Relaxed);
        let left_here = left || !keep.is_none_or(|k| k[c]) || wc_left && c == mem_class::WRITE_COMBINED;
        let aliased = left_here
            && !left
            && unified_alias()
            && owner.is_some_and(|o| o.len < unified_alias_max() && shared_with_others(o, a, b));
        if aliased {
            ALIASED_BACK.fetch_add(b - a, Ordering::Relaxed);
        }
        if !left_here || aliased {
            CLASS_BYTES[1][c].fetch_add(b - a, Ordering::Relaxed);
            out.push((a, b));
        } else {
            CLASS_BYTES[2][c].fetch_add(b - a, Ordering::Relaxed);
        }
    }
    out
}

/// Whether [`unified_pieces`] copies back what another copy holds
/// (`VICTORY_UNIFIED_ALIAS`, on unless `0`).
fn unified_alias() -> bool {
    crate::toggled!("VICTORY_UNIFIED_ALIAS")
}

/// The copies [`unified_pieces`] looks for other holders of
/// (`VICTORY_UNIFIED_ALIAS_MAX`, bytes, 1 MiB unless given): smaller ones.
fn unified_alias_max() -> u64 {
    static MAX: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| std::env::var("VICTORY_UNIFIED_ALIAS_MAX").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1 << 20))
}

/// Whether a host copy other than `owner` holds any of `[a, b)`: title
/// buffers', windows' ([`LOOSE`]) and views' own ([`EXACT`]). Each table is
/// walked back from `b` at most 64 entries (every copy starting in `[a, b)`
/// is met first).
fn shared_with_others(owner: &Shadow, a: u64, b: u64) -> bool {
    let other = |s: &Arc<Shadow>| !std::ptr::eq(Arc::as_ptr(s), owner);
    if buffers_read().range(..(b, 0)).rev().take(64).any(|(_, e)| e.end > a && e.shadow.as_ref().is_some_and(other)) {
        return true;
    }
    if LOOSE
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .range(..(b, 0))
        .rev()
        .take(64)
        .any(|(&(s, n), shadow)| s + n > a && other(shadow))
    {
        return true;
    }
    let exact = crate::lockstat::read(crate::lockstat::L::Exact, &EXACT);
    exact.1.range(..(b, 0)).rev().take(64).any(|(&(s, n), (shadow, _))| s + n > a && other(shadow))
}

/// Bytes declared written that the class rule would have left on the card
/// but another copy holds, so they were copied back ([`unified_pieces`]).
static ALIASED_BACK: AtomicU64 = AtomicU64::new(0);

/// For the frame-rate line (`VICTORY_UNIFIED_STATS=1`): shader writes per
/// memory class, MB a frame: declared, given to the copy-back, left on the
/// host side; and those copied back because another copy holds them.
pub(crate) fn class_line(frames: f64) {
    if !unified_stats() {
        return;
    }
    let take = |k: usize| -> Vec<f64> { CLASS_BYTES[k].iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames / 1e6).collect() };
    let (declared, back, left) = (take(0), take(1), take(2));
    let aliased = ALIASED_BACK.swap(0, Ordering::Relaxed) as f64 / frames / 1e6;
    if declared.iter().all(|&v| v == 0.0) {
        return;
    }
    let row = |v: &[f64]| mem_class::NAMES.iter().zip(v).map(|(n, v)| format!("{n} {v:.1}")).collect::<Vec<_>>().join(", ");
    tracing::info!(
        "unified memory: shader writes per frame by memory class, MB: declared [{}]; to copy back [{}]; left on the host side [{}]; copied back as another copy holds them {aliased:.1}",
        row(&declared),
        row(&back),
        row(&left)
    );
}

/// With `VICTORY_UNIFIED_BACK`: whether the write-combined size rule takes
/// the write-combined pieces of any declared range, not only ranges all of
/// whose memory is write-combined (`VICTORY_WC_PIECES=1`; `=2`: also in
/// copies that are not in the card's memory). The title's main graphics
/// pool is one buffer over shader code, write-combined and non-coherent
/// regions.
fn wc_pieces() -> u8 {
    static N: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *N.get_or_init(|| match std::env::var("VICTORY_WC_PIECES").as_deref() {
        Ok("1") => 1,
        Ok("2") => 2,
        _ => 0,
    })
}

/// Whether the write-combined size rule also takes copies in the PC's
/// memory (`VICTORY_WC_NO_BACK_PC=1`; unset: only copies in the card's
/// memory, as before). What shaders write stays in the copy; the title's
/// CPU does not see it.
fn wc_no_back_pc() -> bool {
    crate::switch::on("VICTORY_WC_NO_BACK_PC")
}

#[cfg(test)]
mod unified_class_tests {
    use super::{class_pieces, mem_class as c, protection_freed, title_memory_protection};

    #[test]
    fn classes_follow_the_newest_protection_and_split_where_they_change() {
        // Far from anything else the tests record.
        let base = 0x7f00_0000_0000usize;
        title_memory_protection(base, 0x30000, 0x2404);
        title_memory_protection(base + 0x10000, 0x10000, 0x22004);
        let p = class_pieces(base as u64 - 0x1000, 0x32000);
        assert_eq!(
            p,
            vec![
                (base as u64 - 0x1000, base as u64, c::UNKNOWN),
                (base as u64, base as u64 + 0x10000, c::WRITE_COMBINED),
                (base as u64 + 0x10000, base as u64 + 0x20000, c::COHERENT),
                (base as u64 + 0x20000, base as u64 + 0x30000, c::WRITE_COMBINED),
                (base as u64 + 0x30000, base as u64 + 0x31000, c::UNKNOWN),
            ]
        );
        assert_eq!(c::of_protection(0x2004), c::NONCOHERENT);
        assert_eq!(c::of_protection(0x1404), c::GPU_READONLY);
        assert_eq!(c::of_protection(0x801), c::CPU_ONLY);
        assert_eq!(c::of_protection(0x42404), c::WRITE_COMBINED);
        protection_freed(base, 0x30000);
        assert_eq!(class_pieces(base as u64, 0x100), vec![(base as u64, base as u64 + 0x100, c::UNKNOWN)]);
    }
}

/// Whether a refresh of a copy in the card's memory takes, and sends up,
/// the dwords that title memory changed and no others
/// (`VICTORY_SEND_CHANGED=1`; off: the 64 KiB pages written since it last
/// took them, whole). Off since run tile1-0: the room lost its indirect light
/// and geometry exploded; run bis1-0, the same but for this, was right.
///
/// A page that counts as written is mostly not the title's doing, or not all
/// of it: a word the title wrote, and around it what shaders wrote and the
/// title never touched; or only what the relay put into title memory, which
/// the card and the CPU's side hold already ([`Shadow::card_merge_relay`]).
/// Sent up whole, such a page goes over whatever the card holds there that
/// did not come back yet, or never will (a write through a view nobody
/// declared): what stood on the card, newer, was gone.
///
/// What it rests on: the CPU's side is what the card's side was last known
/// to hold, for every range no shader may be writing (no refresh touches
/// the others). So a dword goes up only if title memory holds another value
/// of it than the CPU's side, which then holds it too; title memory is read
/// once, what is compared is what is stored and sent. Dwords, not bytes:
/// no shader writes less, and the title's bytes beside a changed one in its
/// dword are those the CPU's side holds.
///
/// A page never taken goes up whole as long as no shader's write was ever
/// declared for the copy. After that it is compared as any other: the CPU's
/// side and the card's began as zeros, both.
///
/// What it cannot know: that the title wrote a value over the same value.
/// Where a shader wrote in between, through a view nobody declared, the
/// shader's stays.
fn send_changed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        #[cfg(feature = "diagnostics")]
        if crate::copystat::mode() != 0 {
            return false;
        }
        std::env::var_os("VICTORY_SEND_CHANGED").is_some_and(|v| v != "0")
    })
}

/// Since the last frame-rate line, of pages taken into copies in the
/// card's memory ([`send_changed`]): bytes compared, those of pages that
/// held the same, bytes to go up, and the runs they are.
static SEND: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`SEND`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn send_stats() -> [u64; 4] {
    [0, 1, 2, 3].map(|i| SEND[i].swap(0, Ordering::Relaxed))
}

/// Whether what shaders wrote goes into title memory run by run
/// ([`put_changed`]; on by default, `VICTORY_EXACT_BACK=0` writes the whole
/// stretch from the first changed byte to the last, as before).
pub(crate) fn exact_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_EXACT_BACK").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line: pieces put back by [`put_changed`], the
/// writes they took, the bytes written, and the pieces whose runs were
/// joined over bytes that had not changed.
pub(crate) static PUT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The dwords (of title memory from `at` on) where `merged` differs from
/// `title`, as (offset, bytes) in order, joined where at most `gap` bytes
/// lie between.
fn dword_runs(at: usize, title: &[u8], merged: &[u8], gap: usize) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (from, n) in changed_runs(merged, title) {
        // Shaders write dwords: the whole of each.
        let lo = ((at + from) & !3).max(at) - at;
        let hi = ((at + from + n + 3) & !3).min(at + title.len()) - at;
        match runs.last_mut() {
            Some((a, len)) if lo <= *a + *len + gap => *len = (*len).max(hi - *a),
            _ => runs.push((lo, hi - lo)),
        }
    }
    runs
}

/// Adds `[from, to)`, which starts at or after the last of `runs`, joined
/// with it where they meet or touch ([`Shadow::take`]; from
/// edsuuu/VI-BR-PORT 09dbc5647).
fn join_run(runs: &mut Vec<(usize, usize)>, from: usize, to: usize) {
    match runs.last_mut() {
        Some(last) if from <= last.1 => last.1 = last.1.max(to),
        _ => runs.push((from, to)),
    }
}

/// [`dword_runs`] with no gap, the fast way where it can be: a frame compares
/// 12 MB this way and finds 80,000 runs.
fn word_runs(at: usize, title: &[u8], held: &[u8]) -> Vec<(usize, usize)> {
    #[cfg(target_arch = "x86_64")]
    if at.is_multiple_of(4) && title.len().is_multiple_of(4) && title.len() == held.len() && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2, and the lengths are the same.
        return unsafe { word_runs_avx2(title, held) };
    }
    dword_runs(at, title, held, 0)
}

/// # Safety
/// AVX2, and two slices of one length, whole words.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn word_runs_avx2(title: &[u8], held: &[u8]) -> Vec<(usize, usize)> {
    use std::arch::x86_64::*;
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut push = |from: usize, len: usize| match runs.last_mut() {
        Some((a, n)) if *a + *n == from => *n += len,
        _ => {
            if runs.is_empty() {
                runs.reserve(128);
            }
            runs.push((from, len));
        }
    };
    let n = title.len();
    let mut i = 0;
    while i + 256 <= n {
        let mut differ = 0u64;
        for k in 0..8 {
            // SAFETY: inside both slices (`i + 256 <= n`).
            let same = unsafe {
                _mm256_cmpeq_epi32(
                    _mm256_loadu_si256(title.as_ptr().add(i + 32 * k).cast()),
                    _mm256_loadu_si256(held.as_ptr().add(i + 32 * k).cast()),
                )
            };
            differ |= u64::from(!_mm256_movemask_ps(_mm256_castsi256_ps(same)) as u8) << (8 * k);
        }
        while differ != 0 {
            let first = differ.trailing_zeros();
            let count = (differ >> first).trailing_ones();
            push(i + 4 * first as usize, 4 * count as usize);
            if first + count >= 64 {
                break;
            }
            differ &= u64::MAX << (first + count);
        }
        i += 256;
    }
    while i + 4 <= n {
        if title[i..i + 4] != held[i..i + 4] {
            push(i, 4);
        }
        i += 4;
    }
    runs
}

/// Whether [`Shadow::merge_under_writes`] puts the title's bytes into the
/// CPU's side of a copy in the card's memory as it compares, a block of 32
/// bytes where one of its words differs (`VICTORY_UNDER_FUSED=0`: the runs
/// are found first and copied one by one afterwards, as before). The same
/// bytes end up there: the words of a block that do not differ are equal.
/// In session play-1125-1724 a frame had 190,000 runs in 400 pages, each
/// a copy of a few bytes of its own.
fn under_fused() -> bool {
    crate::toggled!("VICTORY_UNDER_FUSED")
}

/// Whether [`Shadow::take`] compares and copies a page in one pass and marks
/// what goes up to the card once for all its pages ([`Shadow::take_fused`];
/// `VICTORY_TAKE_FUSED=1`; off: run by run and page by page, as before).
fn take_fused() -> bool {
    // Off by default: no gain measured (diagnostics A/B, sp1 + sp2: 40.4
    // ms a frame on against 40.35 off in the dormitory, 35.9 both in the cell). Named by
    // `VICTORY_AB` (diagnostics builds): on and off while the title runs.
    #[cfg(feature = "diagnostics")]
    {
        static BIT: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
        if let Some(bit) = *BIT.get_or_init(|| crate::ab::bit("VICTORY_TAKE_FUSED")) {
            return crate::ab::on(bit);
        }
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TAKE_FUSED").is_some_and(|v| v == "1"))
}

/// Whether [`Shadow::take_all`] cuts the runs of a refresh into parts for
/// several threads from 256 KiB on, 64 KiB a part (`VICTORY_TAKE_PARTS_SMALL=1`;
/// off: from 1 MiB on, 256 KiB a part, as before). From RAZDA4A-XEN 56c30802d
/// ("lower parallel thresholds").
fn take_parts_small() -> bool {
    // Off by default: no gain measured (diagnostics A/B, sp1 + sp2: 40.4
    // ms a frame on against 40.35 off in the dormitory, 35.9 both in the cell). Named by
    // `VICTORY_AB` (diagnostics builds): on and off while the title runs.
    #[cfg(feature = "diagnostics")]
    {
        static BIT: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
        if let Some(bit) = *BIT.get_or_init(|| crate::ab::bit("VICTORY_TAKE_PARTS_SMALL")) {
            return crate::ab::on(bit);
        }
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TAKE_PARTS_SMALL").is_some_and(|v| v == "1"))
}

/// [`word_runs`], and every 32-byte block of `held` in which a word differs
/// takes `title`'s bytes (the words of the tail that differ, one by one):
/// `held` is `title` afterwards.
fn word_runs_put(at: usize, title: &[u8], held: &mut [u8]) -> Vec<(usize, usize)> {
    #[cfg(target_arch = "x86_64")]
    if at.is_multiple_of(4) && title.len().is_multiple_of(4) && title.len() == held.len() && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2, and the lengths are the same.
        return unsafe { word_runs_put_avx2(title, held) };
    }
    let runs = dword_runs(at, title, held, 0);
    for &(r, m) in &runs {
        held[r..r + m].copy_from_slice(&title[r..r + m]);
    }
    runs
}

/// [`word_runs`] (`fused`: [`word_runs_put`]) of title memory at `at`
/// against the CPU's side `held`, the runs stored into `held`, in `parts`
/// alone (offsets from `at`, in order: what [`Shadow::zero_split`] left of
/// the page; elsewhere both hold zeros). With `whole`, `parts` are stored and
/// the run is the whole page, as a page sent whole. The runs, offsets from
/// `at`.
fn zero_runs_put(at: usize, title: &[u8], held: &mut [u8], parts: &[(usize, usize)], whole: bool, fused: bool) -> Vec<(usize, usize)> {
    if whole {
        for &(a, b) in parts {
            held[a..b].copy_from_slice(&title[a..b]);
        }
        return vec![(0, title.len())];
    }
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for &(a, b) in parts {
        let found = if fused {
            word_runs_put(at + a, &title[a..b], &mut held[a..b])
        } else {
            let found = word_runs(at + a, &title[a..b], &held[a..b]);
            for &(r, m) in &found {
                held[a + r..a + r + m].copy_from_slice(&title[a + r..a + r + m]);
            }
            found
        };
        for (r, m) in found {
            push_word_run(&mut runs, a + r, m);
        }
    }
    runs
}

/// # Safety
/// AVX2, and two slices of one length, whole words.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn word_runs_put_avx2(title: &[u8], held: &mut [u8]) -> Vec<(usize, usize)> {
    use std::arch::x86_64::*;
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut push = |from: usize, len: usize| match runs.last_mut() {
        Some((a, n)) if *a + *n == from => *n += len,
        _ => runs.push((from, len)),
    };
    let n = title.len();
    let mut i = 0;
    while i + 256 <= n {
        let mut differ = 0u64;
        for k in 0..8 {
            let at = i + 32 * k;
            // SAFETY: inside both slices (`i + 256 <= n`).
            unsafe {
                let now = _mm256_loadu_si256(title.as_ptr().add(at).cast());
                let old = _mm256_loadu_si256(held.as_ptr().add(at).cast());
                let block = !_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(now, old))) as u8;
                if block != 0 {
                    _mm256_storeu_si256(held.as_mut_ptr().add(at).cast(), now);
                }
                differ |= u64::from(block) << (8 * k);
            }
        }
        while differ != 0 {
            let first = differ.trailing_zeros();
            let count = (differ >> first).trailing_ones();
            push(i + 4 * first as usize, 4 * count as usize);
            if first + count >= 64 {
                break;
            }
            differ &= u64::MAX << (first + count);
        }
        i += 256;
    }
    while i + 4 <= n {
        if title[i..i + 4] != held[i..i + 4] {
            held[i..i + 4].copy_from_slice(&title[i..i + 4]);
            push(i, 4);
        }
        i += 4;
    }
    runs
}

/// Whether [`Shadow::take_landed`] and the card's path of [`Shadow::take`]
/// (and [`Shadow::take_fused`]) compare title memory with the CPU's side
/// and store what differs in one pass, 32 bytes at a time, straight from
/// title memory ([`crate::safecopy::changed_words`]), instead of copying
/// title memory into a buffer of the thread first, comparing that, and
/// copying again what differs (`VICTORY_TAKE_ONE_PASS=1`; off by default,
/// to be measured).
///
/// Why: the "refreshes ahead" moved ~74 MB a frame at an apparent
/// 1.6-3.4 GB/s with `VICTORY_TAKE_BLOCKS=1`: each byte was read from
/// title memory, written into the buffer, read again from it and from the
/// CPU's side, and of 10-30% of the 4 KiB written once more. In one pass
/// each byte is read once from each side, and only the records of 32 bytes
/// that differ are stored. The same bytes end up in the CPU's side (the
/// dwords of a record that do not differ are equal), and the same 4 KiB
/// blocks and dword runs are noted. A page of title memory that cannot be
/// read stops the pass: the rest of the range goes the old way from there
/// ([`crate::host::copy_mapped`], zeros where nothing is).
///
/// Needs the copies made here ([`crate::safecopy::on`]) and AVX2; with the
/// diagnostics' copy modes (`crate::copystat::mode`) it stays off.
pub(crate) fn take_one_pass() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        #[cfg(feature = "diagnostics")]
        if crate::copystat::mode() != 0 {
            return false;
        }
        crate::switch::on("VICTORY_TAKE_ONE_PASS") && std::arch::is_x86_feature_detected!("avx2") && crate::safecopy::on()
    })
}

/// Whether the passes of [`take_one_pass`] (or the old ones it replaces)
/// are counted for the frame-rate line: `VICTORY_TAKE_ONE_PASS` set, to 1
/// or to 0 (the A/B's two sides).
fn one_pass_counted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TAKE_ONE_PASS").is_some())
}

/// Since the last frame-rate line ([`one_pass_counted`]), of the ranges of
/// copies in the card's memory compared with title memory by
/// [`Shadow::take_landed`] (`[0]`) and by [`Shadow::take`] (`[1]`): bytes
/// compared, bytes of the 4 KiB blocks (take_landed) or dword runs (take)
/// found changed, bytes of the dwords found changed (one pass only), the
/// blocks or runs, the faults that sent the rest of a range the old way,
/// the nanoseconds of the passes (all threads), the calls.
pub(crate) static ONE_PASS: [[AtomicU64; 7]; 2] = [const { [const { AtomicU64::new(0) }; 7] }; 2];

/// What one call counted for [`ONE_PASS`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PassCount {
    compared: u64,
    changed: u64,
    words: u64,
    runs: u64,
    faults: u64,
}

impl PassCount {
    /// Added to [`ONE_PASS`]`[which]`, with the pass's time from `at`.
    fn add(&self, which: usize, at: Option<std::time::Instant>) {
        let row = &ONE_PASS[which];
        for (i, n) in [self.compared, self.changed, self.words, self.runs, self.faults].into_iter().enumerate() {
            if n != 0 {
                row[i].fetch_add(n, Ordering::Relaxed);
            }
        }
        if let Some(at) = at {
            row[5].fetch_add(at.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        row[6].fetch_add(1, Ordering::Relaxed);
    }
}

/// The frame-rate line of [`ONE_PASS`], over `frames` frames.
pub(crate) fn one_pass_line(frames: f64) {
    if !one_pass_counted() || frames <= 0.0 {
        return;
    }
    let mut parts = Vec::new();
    for (which, name) in [(0usize, "4 KiB blocks of pages held before (take_landed)"), (1, "dword runs (take)")] {
        let c = [0, 1, 2, 3, 4, 5, 6].map(|i| ONE_PASS[which][i].swap(0, Ordering::Relaxed) as f64 / frames);
        if c[6] == 0.0 {
            continue;
        }
        parts.push(format!(
            "{name}: {:.1} MB compared, {:.1} MB found changed in {:.0} blocks or runs, {:.2} MB of changed dwords, {:.1} faults gone the old way, \
             {:.2} ms of the passes on all threads ({:.2} GB/s) in {:.0} calls",
            c[0] / 1e6,
            c[1] / 1e6,
            c[3],
            c[2] / 1e6,
            c[4],
            c[5] / 1e6,
            if c[5] > 0.0 { c[0] / c[5] } else { 0.0 },
            c[6],
        ));
    }
    if !parts.is_empty() {
        tracing::info!(
            "refreshes compared with the CPU's side per frame (VICTORY_TAKE_ONE_PASS is {}): {}",
            if take_one_pass() { "on" } else { "off" },
            parts.join("; ")
        );
    }
}

/// With `VICTORY_FAULT_COUNT=1` (off by default; `=2` adds the breakdown of
/// [`crate::wset::breakdown_line`]), in every build: the
/// process's page faults per frame since the last line, over `frames`
/// frames (soft and hard alike, as `GetProcessMemoryInfo` counts them; the
/// diagnostics' copies line has the same count). Whether the CPU's sides of
/// copies, plain memory nothing locks, fault: Windows may page them out.
pub(crate) fn fault_line(frames: f64) {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| crate::switch::on("VICTORY_FAULT_COUNT")) || frames <= 0.0 {
        return;
    }
    let mut c = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
    // SAFETY: our own process and a sized structure.
    if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) } == 0 {
        return;
    }
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = u64::from(c.PageFaultCount);
    let last = LAST.swap(now, Ordering::Relaxed);
    if last != 0 {
        tracing::info!(
            "page faults of the process per frame (VICTORY_FAULT_COUNT; soft and hard alike): {:.0}",
            now.saturating_sub(last) as f64 / frames
        );
    }
    // `VICTORY_FAULT_COUNT=2`: what they may be.
    crate::wset::breakdown_line(frames);
}

/// What [`landed_by_title`] and [`landed_one_pass`] found.
#[derive(Debug, Default, PartialEq, Eq)]
struct Landed {
    /// Offsets of the copy (joined runs) whose 4 KiB differed and took
    /// title memory's bytes.
    dirty: Vec<(usize, usize)>,
    /// Bytes of blocks found the same, and differing.
    same: u64,
    diff: u64,
    /// For [`ONE_PASS`]: bytes of changed dwords (one pass only), faults.
    words: u64,
    faults: u64,
}

impl Landed {
    /// The block at offsets `[lo, hi)` was looked at.
    fn note(&mut self, lo: usize, hi: usize, differs: bool) {
        if differs {
            self.diff += (hi - lo) as u64;
            match self.dirty.last_mut() {
                Some((_, end)) if *end == lo => *end = hi,
                _ => self.dirty.push((lo, hi)),
            }
        } else {
            self.same += (hi - lo) as u64;
        }
    }
}

/// [`Shadow::take_landed`]'s look at title memory `[from, to)` (addresses)
/// as it was: read into `title`, then compared a page of 4 KiB at a time
/// with the CPU's side at `held` (the copy's offset `off`), and the pages
/// that differ copied over it.
///
/// # Safety
/// `held` is `to - from` bytes of ours that nothing else reads or writes
/// meanwhile; `from` is title memory as [`crate::host::copy_mapped`]'s.
unsafe fn landed_by_title(from: usize, to: usize, held: *mut u8, off: usize, title: &mut Vec<u8>, out: &mut Landed) {
    title.resize(to - from, 0);
    // (Pages that are not there read as zeros.)
    crate::host::copy_mapped(title.as_mut_ptr(), from as *const u8, to - from, false);
    // SAFETY: the caller's.
    unsafe { landed_compare(from, to, held, off, &title[..to - from], out) };
}

/// [`landed_by_title`]'s compare of title memory `[from, to)` as read
/// (`title`) with the CPU's side at `held`.
///
/// # Safety
/// As [`landed_by_title`]'s.
unsafe fn landed_compare(from: usize, to: usize, held: *mut u8, off: usize, title: &[u8], out: &mut Landed) {
    let mut at = from;
    while at < to {
        let next = ((at / KERNEL_PAGE + 1) * KERNEL_PAGE).min(to);
        let title = &title[at - from..next - from];
        // SAFETY: inside `held`, the caller's.
        let held = unsafe { std::slice::from_raw_parts_mut(held.add(at - from), next - at) };
        let differs = title != held;
        if differs {
            held.copy_from_slice(title);
        }
        out.note(off + at - from, off + next - from, differs);
        at = next;
    }
}

/// [`landed_by_title`] in one pass ([`take_one_pass`]): each page of 4 KiB
/// compared with the CPU's side straight from title memory, the records of
/// 32 bytes that differ stored, the tail under 32 bytes through a copy of
/// its own. Where a page of title memory cannot be read, the rest of the
/// 4 KiB from the record it stopped at goes as in [`landed_by_title`] (read
/// with zeros where nothing is, compared, copied if it differs). The same
/// bytes end up in `held` and the same blocks are noted.
///
/// # Safety
/// As [`landed_by_title`]'s; [`crate::safecopy::on`] was asked and is true,
/// and the processor has AVX2.
unsafe fn landed_one_pass(from: usize, to: usize, held: *mut u8, off: usize, title: &mut Vec<u8>, out: &mut Landed) {
    let mut read = 0usize;
    let mut at = from;
    while at < to {
        let next = ((at / KERNEL_PAGE + 1) * KERNEL_PAGE).min(to);
        let n = next - at;
        // SAFETY: inside `held`.
        let here = unsafe { held.add(at - from) };
        let records = n / 32;
        let mut masks = [0u8; KERNEL_PAGE / 32];
        // SAFETY: `here` holds `n` bytes, the caller's; `at` is title memory.
        let left = if records > 0 { unsafe { crate::safecopy::changed_words(at as *const u8, here, records, &mut masks) } } else { 0 };
        let done = (records - left) * 32;
        read += done;
        let mut differs = false;
        for &m in &masks[..records - left] {
            if m != 0 {
                differs = true;
                out.words += 4 * u64::from(m.count_ones());
            }
        }
        let mut stopped = (left != 0).then_some(done);
        let tail = n - records * 32;
        if stopped.is_none() && tail > 0 {
            let mut bytes = [0u8; 32];
            // SAFETY: the tail of the page, title memory; ours is the array.
            if unsafe { crate::safecopy::copy(bytes.as_mut_ptr(), (at + records * 32) as *const u8, tail) } {
                read += tail;
                // SAFETY: inside `held`.
                let ours = unsafe { std::slice::from_raw_parts_mut(here.add(records * 32), tail) };
                if ours != &bytes[..tail] {
                    ours.copy_from_slice(&bytes[..tail]);
                    differs = true;
                    out.words += tail as u64;
                }
            } else {
                stopped = Some(records * 32);
            }
        }
        if let Some(k) = stopped {
            // The old way from where it stopped.
            out.faults += 1;
            let m = n - k;
            title.resize(title.len().max(m), 0);
            let part = &mut title[..m];
            crate::host::copy_mapped(part.as_mut_ptr(), (at + k) as *const u8, m, false);
            // SAFETY: inside `held`.
            let ours = unsafe { std::slice::from_raw_parts_mut(here.add(k), m) };
            if ours != &*part {
                ours.copy_from_slice(part);
                differs = true;
                out.words += m as u64;
            }
        }
        out.note(off + at - from, off + next - from, differs);
        at = next;
    }
    if read != 0 {
        crate::host::refresh_split::read_direct(read);
    }
}

/// Adds the dwords of `mask` (bit n: dword n) of the record at `at` to
/// `runs`, joined with the last where they meet.
fn push_mask_runs(runs: &mut Vec<(usize, usize)>, at: usize, mask: u8) {
    let mut m = u32::from(mask);
    while m != 0 {
        let first = m.trailing_zeros();
        let count = (m >> first).trailing_ones();
        push_word_run(runs, at + 4 * first as usize, 4 * count as usize);
        m &= !(((1u32 << count) - 1) << first);
    }
}

/// Adds `(from, len)` to `runs`, joined with the last where they meet (as
/// [`word_runs`] joins).
fn push_word_run(runs: &mut Vec<(usize, usize)>, from: usize, len: usize) {
    match runs.last_mut() {
        Some((a, n)) if *a + *n == from => *n += len,
        _ => runs.push((from, len)),
    }
}

/// Whether [`words_one_pass`] can take `n` bytes of title memory at `at`:
/// whole dwords, as [`word_runs`]' fast way.
fn words_fit(at: usize, n: usize) -> bool {
    at.is_multiple_of(4) && n.is_multiple_of(4)
}

/// [`word_runs`] of title memory at `at` against the CPU's side `held`, and
/// the runs stored into `held`, in one pass ([`take_one_pass`]): records of
/// 32 bytes compared straight from title memory, the tail through a copy of
/// its own. Where a page of title memory cannot be read, the rest from the
/// record it stopped at goes the old way: read into `title` (zeros where
/// nothing is), [`word_runs`] of it, the runs copied. The runs, as
/// (offset in `held`, bytes), are those [`word_runs`] of title memory read
/// first gives, and `held` ends up as after copying them.
///
/// # Safety
/// [`words_fit`]`(at, held.len())`; `held` is nobody else's meanwhile; `at`
/// is title memory as [`crate::host::copy_mapped`]'s. [`crate::safecopy::on`]
/// was asked and is true, and the processor has AVX2.
unsafe fn words_one_pass(at: usize, held: &mut [u8], title: &mut Vec<u8>, count: &mut PassCount) -> Vec<(usize, usize)> {
    let n = held.len();
    let records = n / 32;
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut stopped = None;
    let mut read = 0usize;
    let mut k = 0;
    while k < records {
        let c = (records - k).min(KERNEL_PAGE / 32);
        let mut masks = [0u8; KERNEL_PAGE / 32];
        // SAFETY: records `k..k + c` of `held`; title memory beside it.
        let left = unsafe { crate::safecopy::changed_words((at + k * 32) as *const u8, held.as_mut_ptr().add(k * 32), c, &mut masks) };
        for (r, &m) in masks[..c - left].iter().enumerate() {
            if m != 0 {
                count.words += 4 * u64::from(m.count_ones());
                push_mask_runs(&mut runs, (k + r) * 32, m);
            }
        }
        read += (c - left) * 32;
        if left != 0 {
            stopped = Some((k + c - left) * 32);
            break;
        }
        k += c;
    }
    let tail = n - records * 32;
    if stopped.is_none() && tail > 0 {
        let i = records * 32;
        let mut bytes = [0u8; 32];
        // SAFETY: the tail, title memory; ours is the array.
        if unsafe { crate::safecopy::copy(bytes.as_mut_ptr(), (at + i) as *const u8, tail) } {
            read += tail;
            for j in (0..tail).step_by(4) {
                if held[i + j..i + j + 4] != bytes[j..j + 4] {
                    held[i + j..i + j + 4].copy_from_slice(&bytes[j..j + 4]);
                    count.words += 4;
                    push_word_run(&mut runs, i + j, 4);
                }
            }
        } else {
            stopped = Some(i);
        }
    }
    if let Some(b) = stopped {
        count.faults += 1;
        let m = n - b;
        title.resize(title.len().max(m), 0);
        let part = &mut title[..m];
        // (Pages that are not there read as zeros.)
        crate::host::copy_mapped(part.as_mut_ptr(), (at + b) as *const u8, m, false);
        for (a, len) in word_runs(at + b, part, &held[b..]) {
            held[b + a..b + a + len].copy_from_slice(&part[a..a + len]);
            count.words += len as u64;
            push_word_run(&mut runs, b + a, len);
        }
    }
    if read != 0 {
        crate::host::refresh_split::read_direct(read);
    }
    runs
}

#[cfg(test)]
mod one_pass_tests {
    use super::{KERNEL_PAGE, Landed, PAGE, PassCount, landed_by_title, landed_one_pass, word_runs, words_fit, words_one_pass};
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

    /// Title memory of our own.
    struct Pages(*mut u8, usize);

    impl Pages {
        fn new(len: usize) -> Pages {
            // SAFETY: plain allocation.
            let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
            assert!(!at.is_null());
            Pages(at.cast(), len)
        }
        fn set(&self, bytes: &[u8]) {
            assert_eq!(bytes.len(), self.1);
            // SAFETY: inside the allocation.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.0, self.1) };
        }
        /// Page `n` of 4 KiB goes away.
        fn drop_page(&self, n: usize) {
            // SAFETY: a page of our allocation.
            unsafe { VirtualFree(self.0.add(n * KERNEL_PAGE).cast(), KERNEL_PAGE, MEM_DECOMMIT) };
        }
        /// And comes back (zeros).
        fn bring_page(&self, n: usize) {
            // SAFETY: a page of our allocation.
            unsafe { VirtualAlloc(self.0.add(n * KERNEL_PAGE).cast(), KERNEL_PAGE, MEM_COMMIT, PAGE_READWRITE) };
        }
    }

    impl Drop for Pages {
        fn drop(&mut self) {
            // SAFETY: our allocation.
            unsafe { VirtualFree(self.0.cast(), 0, MEM_RELEASE) };
        }
    }

    struct Random(u64);

    impl Random {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    /// The CPU's side, and title memory: the side with changes in about one
    /// 4 KiB in `one_in`, dwords and single bytes, some at the blocks' ends.
    fn sides(random: &mut Random, len: usize, one_in: usize) -> (Vec<u8>, Vec<u8>) {
        let held: Vec<u8> = (0..len).map(|_| random.next() as u8).collect();
        let mut title = held.clone();
        for block in 0..len / KERNEL_PAGE {
            if random.below(one_in) != 0 {
                continue;
            }
            for _ in 0..1 + random.below(20) {
                let i = block * KERNEL_PAGE + random.below(KERNEL_PAGE);
                match random.below(4) {
                    0 => title[i] ^= 1 + random.below(255) as u8,
                    1 => {
                        let i = i & !3;
                        title[i..i + 4].copy_from_slice(&(random.next() as u32 | 1).to_le_bytes());
                    }
                    2 => title[block * KERNEL_PAGE + KERNEL_PAGE - 1 - random.below(40)] ^= 0x80,
                    _ => title[block * KERNEL_PAGE + random.below(40)] ^= 0x40,
                }
            }
        }
        (held, title)
    }

    /// The one pass of [`super::Shadow::take_landed`] leaves the same bytes
    /// and notes the same blocks as reading title memory first, for ranges
    /// at any byte, of any length, and with a page of title memory away.
    #[test]
    fn a_landed_pass_in_one_is_the_pass_by_a_buffer() {
        assert!(crate::safecopy::on());
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        const LEN: usize = 64 * KERNEL_PAGE;
        let pages = Pages::new(LEN);
        let mut random = Random(0x9E37_79B9_7F4A_7C15);
        let mut buffer = Vec::new();
        for round in 0..300 {
            let (held, title) = sides(&mut random, LEN, if round % 3 == 0 { 2 } else { 10 });
            pages.set(&title);
            let away = (round % 4 == 1).then(|| random.below(LEN / KERNEL_PAGE));
            if let Some(n) = away {
                pages.drop_page(n);
            }
            let from = random.below(LEN);
            let to = match round % 5 {
                0 => LEN,
                1 => (from + random.below(64)).min(LEN),
                _ => (from + random.below(PAGE + 3 * KERNEL_PAGE)).min(LEN),
            };
            let base = pages.0.addr();
            let off = 12_345 + from;
            let (mut old, mut new) = (held.clone(), held.clone());
            let (mut a, mut b) = (Landed::default(), Landed::default());
            // SAFETY: the two sides are ours; title memory is the allocation.
            unsafe {
                landed_by_title(base + from, base + to, old.as_mut_ptr().add(from), off, &mut buffer, &mut a);
                landed_one_pass(base + from, base + to, new.as_mut_ptr().add(from), off, &mut buffer, &mut b);
            }
            assert!(old == new, "round {round}: {from}..{to}, page {away:?} away");
            assert_eq!((&a.dirty, a.same, a.diff), (&b.dirty, b.same, b.diff), "round {round}: {from}..{to}, page {away:?} away");
            assert_eq!(a.diff + a.same, (to - from) as u64);
            if let Some(n) = away {
                let page = n * KERNEL_PAGE..(n + 1) * KERNEL_PAGE;
                if from < page.end && to > page.start {
                    assert!(b.faults > 0, "round {round}");
                    let (lo, hi) = (from.max(page.start), to.min(page.end));
                    assert!(new[lo..hi].iter().all(|&x| x == 0), "round {round}: the page away reads as zeros");
                }
                pages.bring_page(n);
            } else {
                assert_eq!(b.faults, 0);
                assert!(new[from..to] == title[from..to]);
            }
            // Taken: nothing more.
            let mut again = Landed::default();
            // SAFETY: as above.
            unsafe { landed_one_pass(base + from, base + to, new.as_mut_ptr().add(from), off, &mut buffer, &mut again) };
            if away.is_none() {
                assert!(again.dirty.is_empty() && again.diff == 0);
            }
        }
    }

    /// The one pass of [`super::Shadow::take`] finds the runs [`word_runs`]
    /// finds in title memory read first, and leaves the same bytes as
    /// copying them, with a page of title memory away too.
    #[test]
    fn a_word_pass_in_one_is_the_pass_by_a_buffer() {
        assert!(crate::safecopy::on());
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        const LEN: usize = 48 * KERNEL_PAGE;
        let pages = Pages::new(LEN);
        let mut random = Random(0x0123_4567_89AB_CDEF);
        let mut buffer = Vec::new();
        for round in 0..300 {
            let (held, title) = sides(&mut random, LEN, if round % 3 == 0 { 1 } else { 8 });
            pages.set(&title);
            let away = (round % 4 == 1).then(|| random.below(LEN / KERNEL_PAGE));
            if let Some(n) = away {
                pages.drop_page(n);
            }
            let from = random.below(LEN) & !3;
            let n = match round % 5 {
                0 => PAGE - from % PAGE,
                1 => random.below(64),
                _ => random.below(PAGE),
            } & !3;
            let n = n.min(LEN - from);
            assert!(words_fit(from, n));
            let at = pages.0.addr() + from;
            // As `Shadow::take` did: read first, the runs found, copied.
            let mut old = held[from..from + n].to_vec();
            let mut read = vec![0u8; n];
            crate::host::copy_mapped(read.as_mut_ptr(), at as *const u8, n, false);
            let expect = word_runs(at, &read, &old);
            for &(a, len) in &expect {
                old[a..a + len].copy_from_slice(&read[a..a + len]);
            }
            let mut new = held[from..from + n].to_vec();
            let mut count = PassCount::default();
            // SAFETY: as [`words_one_pass`] asks.
            let runs = unsafe { words_one_pass(at, &mut new, &mut buffer, &mut count) };
            assert_eq!(runs, expect, "round {round}: {from}+{n}, page {away:?} away");
            assert!(old == new, "round {round}: {from}+{n}, page {away:?} away");
            assert!(count.words >= runs.iter().map(|r| r.1 as u64).sum::<u64>());
            if let Some(p) = away {
                pages.bring_page(p);
            } else {
                assert_eq!(count.faults, 0);
            }
        }
    }

    /// What the two passes cost (ignored: a measurement): 64 MB of title
    /// memory against a CPU's side with one 4 KiB in ten changed, in runs
    /// of 64 KiB as `take_landed` gets them, on one thread.
    #[test]
    #[ignore]
    fn one_pass_costs() {
        assert!(crate::safecopy::on());
        const LEN: usize = 64 << 20;
        let pages = Pages::new(LEN);
        let mut random = Random(42);
        let (held, title) = sides(&mut random, LEN, 10);
        pages.set(&title);
        let base = pages.0.addr();
        let mut side = held.clone();
        let mut buffer = Vec::new();
        for (name, one) in [("by a buffer", false), ("in one pass", true), ("by a buffer", false), ("in one pass", true)] {
            let mut best = f64::MAX;
            let mut out = Landed::default();
            for _ in 0..5 {
                side.copy_from_slice(&held);
                out = Landed::default();
                let t = std::time::Instant::now();
                for from in (0..LEN).step_by(PAGE) {
                    // SAFETY: ours, and the allocation.
                    unsafe {
                        let at = side.as_mut_ptr().add(from);
                        if one {
                            landed_one_pass(base + from, base + from + PAGE, at, from, &mut buffer, &mut out);
                        } else {
                            landed_by_title(base + from, base + from + PAGE, at, from, &mut buffer, &mut out);
                        }
                    }
                }
                best = best.min(t.elapsed().as_secs_f64());
            }
            assert!(side == title);
            println!(
                "landed {name}: 64 MB in {:.2} ms, {:.2} GB/s; {:.1} MB in changed blocks",
                best * 1e3,
                LEN as f64 / best / 1e9,
                out.diff as f64 / 1e6
            );
        }
    }
}

/// Whether the pages of [`Shadow::merge_under_writes`] are compared on several
/// threads (`VICTORY_UNDER_WIDE=0`: on the submitting one).
fn under_wide() -> bool {
    crate::toggled!("VICTORY_UNDER_WIDE")
}

/// Title memory the title asked for with read-only GPU page protection
/// (`PAGE_GRAPHICS_READONLY` / `PAGE_GRAPHICS_EXECUTE` /
/// `PAGE_GRAPHICS_EXECUTE_READ`, without `PAGE_GRAPHICS_READWRITE` or
/// `PAGE_GRAPHICS_EXECUTE_READWRITE`), sorted and merged as disjoint
/// `[start, end)` intervals.
///
/// On the console the GPU's MMU forbids shader stores to these pages. The
/// world's 174 MB heap is one placed buffer over a 27 MB constant ring the
/// CPU writes (`PAGE_GRAPHICS_EXECUTE_READ`) and 147 MB of pools shaders
/// write (`PAGE_GRAPHICS_READWRITE`), with one raw UAV over all of it.
/// Declaring the ring as written made CPU fills of upload memory from it
/// wait for flights or go to the card (`card_steps`). From
/// trustno1-coder/VIctory-NVIDIA 62312dfd, 33a9ee74, 05750553 (Mikael
/// Järvinen).
static GPU_READONLY: RwLock<Vec<(u64, u64)>> = RwLock::new(Vec::new());

/// Lowest start and highest end of [`GPU_READONLY`] (both 0 when empty): a
/// lock-free first look for the hot shader write declarations.
static GPU_READONLY_BOUNDS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn update_gpu_ro_bounds(all: &[(u64, u64)]) {
    let (lo, hi) = match (all.first(), all.last()) {
        (Some(&(first, _)), Some(&(_, last))) => (first, last),
        _ => (0, 0),
    };
    GPU_READONLY_BOUNDS[0].store(lo, Ordering::Relaxed);
    GPU_READONLY_BOUNDS[1].store(hi, Ordering::Relaxed);
}

/// Whether shader UAV write declarations leave out GPU-read-only title
/// memory ([`GPU_READONLY`]; `VICTORY_GPU_RO_SKIP=0`: whole ranges, as
/// before). On by default, as in kyokyotosh's tree and in
/// ProjectLeonida/mandy 01d7f7f70 (`LEONIDA_GPU_READ_ONLY_NO_BACK`), which
/// measured it standing at the waterside (RTX 4060 Ti): 1,340 MB a frame
/// declared written over the 32-bit heap's GPU-read-only parts, the frame
/// 0.76 +-0.72 ms shorter without them. Safe as far as the protections are
/// seen: a shader store there faults on the console, a fresh reservation,
/// a GPU-writable commit and a free forget what was noted, and only
/// declarations of unordered-access writes are cut (copies on the card keep
/// their whole range; mandy cuts those too). What it cannot see: the title
/// changing a part's GPU bits with the host's `VirtualProtect`. Off under
/// [`gpu_ro_check`], which says when the card's compare finds GPU-written
/// bytes there.
// From ProjectLeonida/mandy 01d7f7f70 (default)
pub(crate) fn gpu_ro_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !gpu_ro_check() && std::env::var_os("VICTORY_GPU_RO_SKIP").is_none_or(|v| v != "0"))
}

/// `VICTORY_GPU_RO_CHECK=1` (off by default): whole ranges stay declared,
/// and a warning says when the card's compare or a merge into title memory
/// finds GPU-written bytes inside GPU-read-only memory.
pub(crate) fn gpu_ro_check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GPU_RO_CHECK").is_some_and(|v| v == "1"))
}

/// `VICTORY_GPU_RO_GUARD=1` (off by default; only with [`gpu_ro_skip`]): a
/// sampled check that turns the skip off for the rest of the run if it ever
/// finds a shader write in GPU-read-only memory. One declared range in
/// [`GUARD_EVERY`] that the skip would cut is kept whole instead, and what
/// follows its submission is looked at as [`gpu_ro_check`] looks at it: the
/// card's compare of copies in the card's memory (64 KiB pieces) and the
/// merges of GPU-written bytes into title memory (exact bytes). A changed
/// piece, or merged bytes, wholly inside GPU-read-only memory trips it
/// ([`gpu_ro_guard_trip`], one warning): ranges the skip cut never declare
/// such memory, so only a range kept whole (or a copy on the card, whose
/// destination is any memory) can have put bytes there. Changes that
/// straddle read-only and writable memory are only counted: the writable
/// part may be what changed. Submissions recorded before a trip keep what
/// they left out: the guard bounds the loss, it cannot undo it. Costs one
/// range in 64 kept whole (snapshot, compare, copy back), so it is off by
/// default here (foxhound turns it on with the skip). Read once.
// From readmet3xt-lab/foxhound 20ee69417, 1cbf91b05, 146119b17, 0ad96e495, d060d17db
pub(crate) fn gpu_ro_guard() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| gpu_ro_skip() && std::env::var_os("VICTORY_GPU_RO_GUARD").is_some_and(|v| v == "1"))
}

/// [`gpu_ro_guard`]: one range in this many is kept whole.
const GUARD_EVERY: u64 = 64;

/// [`gpu_ro_guard`] found a write in GPU-read-only memory: the skip is off
/// for the rest of the run.
static GUARD_TRIPPED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Since the start: ranges touching GPU-read-only memory seen by
/// [`gpu_ro_guard`], those of them kept whole (checked), the guard's trips
/// (0 or 1), and changes that straddle read-only and writable memory (not
/// trips).
pub(crate) static GUARD_STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Whether the skip acts now: [`gpu_ro_skip`], and not turned off by
/// [`gpu_ro_guard`].
fn gpu_ro_skip_now() -> bool {
    gpu_ro_skip() && !GUARD_TRIPPED.load(Ordering::Relaxed)
}

/// Whether what follows a submission is looked at for writes in
/// GPU-read-only memory: [`gpu_ro_check`], or [`gpu_ro_guard`] until it
/// trips.
pub(crate) fn gpu_ro_looked_at() -> bool {
    gpu_ro_check() || gpu_ro_guard() && !GUARD_TRIPPED.load(Ordering::Relaxed)
}

/// [`gpu_ro_guard`] looks at a change at `[start, start + len)` that
/// overlaps GPU-read-only memory: wholly inside it trips the guard (true
/// the first time: the caller warns once), straddling its edge is counted.
pub(crate) fn gpu_ro_guard_saw(start: u64, len: u64) -> bool {
    if gpu_ro_check() || !gpu_ro_guard() {
        return false;
    }
    if !within_gpu_readonly(start, len) {
        GUARD_STATS[3].fetch_add(1, Ordering::Relaxed);
        return false;
    }
    let first = !GUARD_TRIPPED.swap(true, Ordering::Relaxed);
    if first {
        GUARD_STATS[2].fetch_add(1, Ordering::Relaxed);
    }
    first
}

/// [`gpu_ro_guard`]'s choice for a declared range the skip would cut: true
/// for one in [`GUARD_EVERY`] (kept whole).
fn guard_keeps_whole() -> bool {
    if !gpu_ro_guard() {
        return false;
    }
    let seen = GUARD_STATS[0].fetch_add(1, Ordering::Relaxed);
    let keep = guard_picks(seen);
    if keep {
        GUARD_STATS[1].fetch_add(1, Ordering::Relaxed);
    }
    keep
}

/// Whether the `seen`-th range (from 0) is one [`gpu_ro_guard`] keeps whole.
fn guard_picks(seen: u64) -> bool {
    seen.is_multiple_of(GUARD_EVERY)
}

/// Whether all of `[start, start + len)` lies in GPU-read-only memory
/// ([`gpu_ro_guard`]'s trip: what no range the skip cut declares).
pub(crate) fn within_gpu_readonly(start: u64, len: u64) -> bool {
    writable_subranges(start, len).is_some_and(|parts| parts.is_empty())
}

/// Bytes of shader write declarations left out as GPU-read-only since the
/// last frame-rate line.
pub(crate) static GPU_RO_LEFT: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_GPU_RO_SKIP_PLACE=1` (off by default; only with
/// [`gpu_ro_skip_now`]): what shaders are declared to write in a copy at its
/// place whose writes are noted ([`Shadow::notes_writes`]) leaves out
/// GPU-read-only memory too. [`gpu_ro_skip`] cuts only copies that are not
/// at their place; since the 32-bit heap's buffers went in place, it leaves
/// out 0 MB a frame (runs h-base2, h-hot2), while the in-place
/// declarations still cover the heap's GPU-read-only parts (its 27 MB
/// constant ring among them) and make the title's CPU writes there wait
/// for the flights that declared them. readmet3xt-lab/foxhound d060d17db
/// measured that wait at 13-18 ms a frame indoors, gone with the skip (its
/// tree had those buffers not in place). Safe on the skip's premise
/// (shaders cannot store to GPU-read-only pages on the console); no compare
/// sees these copies, so [`gpu_ro_guard`] cannot watch this cut. Read once.
pub(crate) fn gpu_ro_skip_place() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| gpu_ro_skip() && std::env::var_os("VICTORY_GPU_RO_SKIP_PLACE").is_some_and(|v| v == "1"))
        && !GUARD_TRIPPED.load(Ordering::Relaxed)
}

/// Since the last frame-rate line, bytes of in-place shader write
/// declarations over GPU-read-only memory: `[kept (switch off), left out
/// (`VICTORY_GPU_RO_SKIP_PLACE=1`)]`.
pub(crate) static GPU_RO_PLACE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The title asked for `[at, at + len)` GPU-read-only.
pub fn title_memory_gpu_readonly(at: usize, len: usize) {
    let start = at as u64;
    let Some(end) = start.checked_add(len as u64) else {
        return;
    };
    if len == 0 {
        return;
    }
    let mut all = GPU_READONLY.write().unwrap_or_else(|e| e.into_inner());
    let mut merged = Vec::with_capacity(all.len() + 1);
    let mut inserted = false;
    let (mut from, mut to) = (start, end);
    for &(a, b) in all.iter() {
        if b < from {
            merged.push((a, b));
        } else if a > to {
            if !inserted {
                merged.push((from, to));
                inserted = true;
            }
            merged.push((a, b));
        } else {
            from = from.min(a);
            to = to.max(b);
        }
    }
    if !inserted {
        merged.push((from, to));
    }
    *all = merged;
    update_gpu_ro_bounds(&all);
    drop(all);
    tracing::info!(
        start = format_args!("{start:#x}"),
        len = format_args!("{len:#x}"),
        "GPU-read-only title memory noted (VICTORY_GPU_RO_SKIP={})",
        u8::from(gpu_ro_skip())
    );
}

/// `[at, at + len)` is no longer GPU-read-only (a larger interval holding
/// it is split).
pub fn title_memory_gpu_writable(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let start = at as u64;
    let end = start.saturating_add(len as u64);
    if GPU_READONLY_BOUNDS[1].load(Ordering::Relaxed) <= start || GPU_READONLY_BOUNDS[0].load(Ordering::Relaxed) >= end {
        return;
    }
    let mut all = GPU_READONLY.write().unwrap_or_else(|e| e.into_inner());
    let mut next = Vec::with_capacity(all.len() + 1);
    for &(a, b) in all.iter() {
        if b <= start || a >= end {
            next.push((a, b));
        } else {
            if a < start {
                next.push((a, start));
            }
            if b > end {
                next.push((end, b));
            }
        }
    }
    *all = next;
    update_gpu_ro_bounds(&all);
}

/// Whether a GPU-read-only interval ends past `at` (lock-free).
pub(crate) fn has_gpu_readonly_from(at: usize) -> bool {
    GPU_READONLY_BOUNDS[1].load(Ordering::Relaxed) > at as u64
}

/// The title let go of `[at, at + len)`: GPU-read-only intervals in it are
/// forgotten. `len` 0 (the caller could not find the allocation's extent):
/// the interval starting at `at`.
pub(crate) fn gpu_readonly_freed(at: usize, len: usize) {
    let start = at as u64;
    if GPU_READONLY_BOUNDS[1].load(Ordering::Relaxed) <= start {
        return;
    }
    if len != 0 {
        title_memory_gpu_writable(at, len);
        return;
    }
    let mut all = GPU_READONLY.write().unwrap_or_else(|e| e.into_inner());
    let before = all.len();
    all.retain(|&(a, _)| a != start);
    if all.len() != before {
        update_gpu_ro_bounds(&all);
    }
}

/// Whether `[start, start + len)` overlaps GPU-read-only title memory.
pub(crate) fn overlaps_gpu_readonly(start: u64, len: u64) -> bool {
    let end = start.saturating_add(len);
    if len == 0 || GPU_READONLY_BOUNDS[1].load(Ordering::Relaxed) <= start || GPU_READONLY_BOUNDS[0].load(Ordering::Relaxed) >= end {
        return false;
    }
    let all = GPU_READONLY.read().unwrap_or_else(|e| e.into_inner());
    let i = all.partition_point(|&(_, b)| b <= start);
    all.get(i).is_some_and(|&(a, _)| a < end)
}

/// `[start, start + len)` without its GPU-read-only parts: `None` when it
/// has none (no allocation), else the GPU-writable ranges left (perhaps
/// none).
fn writable_subranges(start: u64, len: u64) -> Option<Vec<(u64, u64)>> {
    let end = start.saturating_add(len);
    if len == 0 || GPU_READONLY_BOUNDS[1].load(Ordering::Relaxed) <= start || GPU_READONLY_BOUNDS[0].load(Ordering::Relaxed) >= end {
        return None;
    }
    let all = GPU_READONLY.read().unwrap_or_else(|e| e.into_inner());
    let mut i = all.partition_point(|&(_, b)| b <= start);
    if all.get(i).is_none_or(|&(a, _)| a >= end) {
        return None;
    }
    let mut out = Vec::new();
    let mut cursor = start;
    while let Some(&(a, b)) = all.get(i) {
        if a >= end {
            break;
        }
        if a > cursor {
            out.push((cursor, a));
        }
        cursor = cursor.max(b.min(end));
        if cursor >= end {
            break;
        }
        i += 1;
    }
    if cursor < end {
        out.push((cursor, end));
    }
    Some(out)
}

/// What shaders wrote goes into title memory from `at` on: `title` is what
/// was read there, `merged` the same with their bytes put in. Only the
/// dwords that differ are written. The whole stretch from the first changed
/// byte to the last was: between the read and the write the title's own
/// threads, or data streamed in, may have written the bytes between (a heap
/// holds what shaders write beside what the CPU does), and those writes were
/// undone. Beside running title threads (the relay) that is a piece of
/// memory going back in time now and then: runs pool1, blame1 and seriess2
/// ended in the title decoding garbage.
///
/// shortcut: a piece with very many runs has them joined over small gaps,
/// where the old race is left.
fn put_changed(at: usize, title: &[u8], merged: &[u8]) -> usize {
    // From trustno1-coder/VIctory-NVIDIA 801070ae1: a size answered at the
    // builder's call stays; the builder's own store lands frames later
    // (`crate::dxr_sizes`, `VICTORY_BVH_SIZE_ANSWER`).
    let kept = crate::dxr_sizes::keep_answers(at, title, merged);
    let merged = kept.as_deref().unwrap_or(merged);
    crate::host::upcheck::wrote("a put-back of shaders' bytes", 0, 0, at, merged, Some(title));
    crate::watch::landing(at, title.len());
    // The arena uploaded on write: told again once the bytes are in, on
    // whichever way out (`crate::arena`; from SandBar-developer/VIctory-SandBar
    // ba56603ec8).
    let _noting = crate::arena::Noting::new(at, title.len());
    if !exact_back() {
        crate::host::write_mapped(at as *mut u8, merged.as_ptr(), merged.len());
        return merged.len();
    }
    if crate::safecopy::on() {
        PUT[0].fetch_add(1, Ordering::Relaxed);
        PUT[2].fetch_add(merged.len() as u64, Ordering::Relaxed);
        let since = crate::watch::changes();
        // SAFETY: title memory; a page of it that is not there fails the
        // put, and the rest is put page by page.
        if unsafe { crate::safecopy::put_changed(at as *mut u8, title, merged) } {
            return merged.len();
        }
        let mut from = 0;
        while from < merged.len() {
            let n = (4096 - (at + from) % 4096).min(merged.len() - from);
            let (was, now) = (&title[from..from + n], &merged[from..from + n]);
            // SAFETY: as above.
            let put = || unsafe { crate::safecopy::put_changed((at + from) as *mut u8, was, now) };
            // A page that is away only while the runtime changes a mapping
            // beside it gets its bytes when that is done.
            if !put() && !crate::watch::again_after_change(since, put) {
                crate::watch::lost("what shaders wrote", at + from, n);
            }
            from += n;
        }
        return merged.len();
    }
    // (The same runs, the AVX2 way where it can be: tshadofr/Leila aa1c8154b.)
    let mut runs = word_runs(at, title, merged);
    if runs.len() > 64 {
        runs = dword_runs(at, title, merged, 32);
        PUT[3].fetch_add(1, Ordering::Relaxed);
    }
    let mut written = 0;
    for &(from, n) in &runs {
        crate::host::write_mapped((at + from) as *mut u8, merged[from..].as_ptr(), n);
        written += n;
    }
    PUT[0].fetch_add(1, Ordering::Relaxed);
    PUT[1].fetch_add(runs.len() as u64, Ordering::Relaxed);
    PUT[2].fetch_add(written as u64, Ordering::Relaxed);
    written
}

/// For `crate::land`'s measurement: a piece as [`Shadow::card_merge_relay`]
/// lands it without `VICTORY_LAND`: `n` bytes at `now`, `held` what the CPU's
/// side held, both the caller's alone.
#[cfg(test)]
pub(crate) fn land_as_before(start: usize, now: usize, held: usize, n: usize, title: &mut Vec<u8>) {
    // SAFETY: the caller's.
    let (gpu, held) = unsafe { (std::slice::from_raw_parts(now as *const u8, n), std::slice::from_raw_parts_mut(held as *mut u8, n)) };
    let Some(first) = first_difference(gpu, held) else {
        return;
    };
    let last = last_difference(gpu, held).unwrap_or(first);
    let n = last + 1 - first;
    title.clear();
    title.resize(n, 0);
    assert!(crate::host::read_into((start + first) as *const u8, title));
    let was = title.clone();
    if merge_piece(&gpu[first..=last], &mut held[first..=last], title) {
        put_changed(start + first, &was, title);
    }
}

#[cfg(test)]
mod merge_tests {
    use super::{PAGE, PIECE, back_piece, changed_runs, changed_runs_walk, dword_runs, join_run, put_changed, word_runs, word_runs_put};
    #[cfg(target_arch = "x86_64")]
    use super::changed_runs_avx2;

    /// What `Shadow::take` tells the card's side, joined over its pages
    /// and told once, is what it told page by page before (each page's
    /// dword runs, joined into the dirty list as `card_changed_runs` joins
    /// them). From edsuuu/VI-BR-PORT 09dbc5647.
    #[test]
    fn runs_joined_over_pages_are_the_dirty_list_of_before() {
        let mut seed = 11u32;
        let mut random = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        for round in 0..40 {
            let len = 3 * PAGE + 4 * (random() as usize % 1000);
            let was: Vec<u8> = (0..len).map(|_| random() as u8).collect();
            let mut now = was.clone();
            for _ in 0..random() % 300 {
                let at = random() as usize % len;
                let n = (random() as usize % 40).min(len - at);
                for b in &mut now[at..at + n] {
                    *b = b.wrapping_add(1 + random() as u8 % 255);
                }
            }
            if round % 2 == 0 {
                for b in &mut now[PAGE - 6..PAGE + 6] {
                    *b = !*b;
                }
            }
            let (base, from) = (0x10_0000, 4 * (random() as usize % 64));
            let (mut before, mut after) = (Vec::<(usize, usize)>::new(), Vec::new());
            let mut at = base + from;
            while at < base + len {
                let n = (PAGE - at % PAGE).min(base + len - at);
                let (title, held) = (&now[at - base..at - base + n], &was[at - base..at - base + n]);
                for (a, l) in dword_runs(at, held, title, 0) {
                    let (lo, hi) = (at - base + a, at - base + a + l);
                    match before.last_mut() {
                        Some(last) if lo <= last.1 && hi >= last.0 => *last = (last.0.min(lo), last.1.max(hi)),
                        _ => before.push((lo, hi)),
                    }
                }
                for (a, l) in word_runs(at, title, held) {
                    join_run(&mut after, at - base + a, at - base + a + l);
                }
                at += n;
            }
            assert_eq!(after, before, "round {round}");
        }
        let mut runs = Vec::new();
        join_run(&mut runs, 0, 4);
        join_run(&mut runs, 4, 8);
        join_run(&mut runs, 6, 7);
        join_run(&mut runs, 12, 16);
        assert_eq!(runs, vec![(0, 8), (12, 16)]);
    }

    /// A piece put back takes the GPU's bytes where the copy changed and
    /// the title's everywhere else, reads and writes title memory only from
    /// the first change to the last, and its scratch holds that stretch and
    /// no more: not the 64 KiB per range it once was.
    #[test]
    fn a_piece_put_back_reads_only_its_stretch() {
        let old: Vec<u8> = (0..PIECE).map(|i| (i * 7 + i / 251) as u8).collect();
        // The title wrote 7 and 40,000 since the snapshot; the GPU wrote 5,
        // 9 and 40,000 (the GPU's byte wins where both wrote).
        let mut title_memory = old.clone();
        title_memory[7] ^= 0x11;
        title_memory[40_000] ^= 0x22;
        let mut host = old.clone();
        for at in [5, 9] {
            host[at] ^= 0x33;
        }
        let gpu = host.clone();
        let mut scratch = Vec::new();
        let (mut mask, mut runs) = (Vec::new(), Vec::new());
        let mut asked = None;
        let read = |first: usize, into: &mut [u8]| {
            asked = Some((first, into.len()));
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), Some((5, 5)));
        assert_eq!(asked, Some((5, 5)));
        let mut wanted = title_memory[5..10].to_vec();
        wanted[0] = gpu[5];
        wanted[4] = gpu[9];
        assert_eq!(scratch, wanted);
        assert_eq!(host[5..10], wanted);
        // Only the GPU's two bytes are written back (upstream #2009).
        assert_eq!(runs, [(0, 1), (4, 1)]);
        // The copy outside the stretch is left as it was.
        assert!(host[..5] == gpu[..5] && host[10..] == gpu[10..]);
        assert!(scratch.capacity() < PIECE / 2, "scratch of {} bytes for a stretch of 5", scratch.capacity());

        // Nothing differs: title memory is not read.
        let mut same = old.clone();
        assert_eq!(back_piece(&mut same, &old, &mut scratch, &mut mask, &mut runs, |_, _| unreachable!()), None);
        // Title memory not there: nothing to write, the copy unchanged.
        let mut host = gpu.clone();
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, |_, _| false), None);
        assert!(host == gpu);
        // The GPU wrote what the title holds already: nothing to write.
        let mut title_memory = old.clone();
        title_memory[5] = gpu[5];
        title_memory[9] = gpu[9];
        let mut host = gpu.clone();
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), None);
        // A whole piece changed: the scratch grows to it.
        let mut host: Vec<u8> = old.iter().map(|b| !b).collect();
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, |_, into| into.len() == PIECE), Some((0, PIECE)));
        assert_eq!(scratch.len(), PIECE);
    }

    /// A byte the shader and the title both changed while the GPU ran keeps
    /// the title's (the shader computed it from the copy's older data); a
    /// byte only the shader changed goes back, and only such bytes are in
    /// the runs to write (PalmVIDev e0b70476, upstream #2009).
    #[test]
    fn a_byte_both_changed_keeps_the_titles_and_only_gpu_bytes_are_written() {
        let old = vec![1u8, 2, 3, 4, 5, 6];
        let mut host = old.clone();
        host[1] = 20; // the GPU alone
        host[3] = 40; // both
        host[4] = 50; // the GPU alone
        let mut title_memory = old.clone();
        title_memory[3] = 44;
        title_memory[5] = 66; // the title alone
        let (mut scratch, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), Some((1, 4)));
        assert_eq!(scratch, [20, 3, 44, 50], "the title's byte where both changed");
        assert_eq!(host[1..5], [20, 3, 44, 50], "the copy takes the result");
        assert_eq!(runs, [(0, 1), (3, 1)], "the GPU's bytes only");
    }


    /// What shaders wrote reaches a page that is away only while the runtime
    /// changes a mapping; a page that stays away loses it, and nothing else.
    #[test]
    fn a_put_waits_for_a_change_of_mapping() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // SAFETY: a reservation of ours, nothing of it committed.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(at, 0);
        put_changed(at, &[0; 64], &[3; 64]);
        let (began, wait) = std::sync::mpsc::channel();
        let change = std::thread::spawn(move || {
            let _changing = crate::watch::title_memory_remapping();
            began.send(()).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(50));
            // SAFETY: the reservation's first page.
            assert!(!unsafe { VirtualAlloc(at as _, 4096, MEM_COMMIT, PAGE_READWRITE) }.is_null());
        });
        wait.recv().unwrap();
        put_changed(at, &[0; 64], &[1; 64]);
        change.join().unwrap();
        // SAFETY: committed by now.
        assert_eq!(unsafe { std::slice::from_raw_parts(at as *const u8, 64) }, [1; 64]);
        // SAFETY: our reservation.
        unsafe { VirtualFree(at as _, 0, MEM_RELEASE) };
    }

    /// Whole dwords around every changed byte and no other, whatever the
    /// alignment; small gaps joined only when asked.
    #[test]
    fn dword_runs_hold_the_dwords_that_changed() {
        let title: Vec<u8> = (0..200u32).map(|i| (i * 7 + 3) as u8).collect();
        for at in [0x1000usize, 0x1001, 0x1002, 0x1003] {
            for changes in [vec![0], vec![199], vec![5, 6], vec![8, 12, 40, 41, 43, 120]] {
                let mut merged = title.clone();
                for &c in &changes {
                    merged[c] ^= 0x55;
                }
                let runs = dword_runs(at, &title, &merged, 0);
                let held: Vec<usize> = runs.iter().flat_map(|&(a, n)| a..a + n).collect();
                let mut expect: Vec<usize> = (0..200).filter(|i| changes.iter().any(|c| (at + c) / 4 == (at + i) / 4)).collect();
                expect.dedup();
                assert_eq!(held, expect, "{at:#x} {changes:?}");
                let joined = dword_runs(at, &title, &merged, 32);
                assert!(joined.len() <= runs.len());
                assert!(runs.iter().all(|r| joined.iter().any(|j| j.0 <= r.0 && r.0 + r.1 <= j.0 + j.1)));
            }
        }
        assert!(dword_runs(0, &title, &title, 0).is_empty());
    }

    /// The runs hold exactly the bytes that differ: putting them into the
    /// old bytes gives the new ones, and no run holds an equal byte.
    /// What looking at a page that did not change costs, against the look
    /// eight bytes at a time that it was (a frame has some 250 of them, on
    /// the submitting thread). Run with `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn runs_of_equal_pages() {
        let (a, b) = (vec![7u8; 64 << 10], vec![7u8; 64 << 10]);
        let eights = || {
            let (now, was) = (std::hint::black_box(&a), std::hint::black_box(&b));
            let mut i = 0;
            while i + 8 <= now.len() && now[i..i + 8] == was[i..i + 8] {
                i += 8;
            }
            std::hint::black_box(i);
        };
        let best = |f: &dyn Fn()| {
            (0..500)
                .map(|_| {
                    let t = std::time::Instant::now();
                    f();
                    t.elapsed().as_secs_f64() * 1e6
                })
                .fold(f64::MAX, f64::min)
        };
        let runs = || drop(std::hint::black_box(changed_runs(std::hint::black_box(&a), std::hint::black_box(&b))));
        println!("64 KiB that are the same: {:.1} us by eights, {:.1} us now", best(&eights), best(&runs));
    }

    #[test]
    fn word_runs_put_finds_the_word_runs_and_puts_the_title_in() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for round in 0..300 {
            let n = [PAGE, 4096, 256, 260, 4, 0, 1000][round % 7];
            let held: Vec<u8> = (0..n).map(|_| next() as u8).collect();
            let mut title = held.clone();
            // Sparse words, dense stretches, single bytes of words.
            let changes = (next() % 600) as usize;
            for _ in 0..changes.min(n) {
                let at = (next() as usize) % n.max(1);
                let len = [1, 3, 4, 40, 300][(next() % 5) as usize].min(n - at);
                for b in &mut title[at..at + len] {
                    *b = b.wrapping_add(1 + (next() % 255) as u8);
                }
            }
            let want = word_runs(0, &title, &held);
            let mut merged = held.clone();
            let runs = word_runs_put(0, &title, &mut merged);
            assert_eq!(runs, want, "round {round}");
            assert_eq!(merged, title, "round {round}");
            // At most this many runs of more than 256 bytes (the page's
            // copies of their own, `merge_page_under_writes`).
            assert!(runs.iter().filter(|r| r.1 > 256).count() <= n / 260 + 1, "round {round}");
        }
    }

    #[test]
    fn word_runs_are_the_dword_runs() {
        let mut seed = 7u32;
        let mut random = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        for round in 0..200 {
            let n = 4 * (random() as usize % 400);
            let was: Vec<u8> = (0..n).map(|_| random() as u8).collect();
            let mut now = was.clone();
            for _ in 0..random() % 200 {
                if n == 0 {
                    break;
                }
                let at = random() as usize % n;
                let len = (random() as usize % 24).min(n - at);
                for b in &mut now[at..at + len] {
                    *b = random() as u8;
                }
            }
            assert_eq!(word_runs(0x1000, &now, &was), dword_runs(0x1000, &now, &was, 0), "round {round}");
        }
    }

    #[test]
    fn changed_runs_are_exactly_the_bytes_that_differ() {
        let was: Vec<u8> = (0..300u32).map(|i| (i * 13 + 5) as u8).collect();
        for changes in [vec![], vec![0], vec![299], vec![7, 8, 9], vec![7, 9], vec![15, 16, 17, 23, 24, 64, 65, 66, 67, 68, 69, 70, 71, 72, 298, 299]] {
            let mut now = was.clone();
            for &at in &changes {
                now[at] ^= 0x41;
            }
            let runs = changed_runs(&now, &was);
            let mut put = was.clone();
            let mut held = Vec::new();
            for &(at, n) in &runs {
                assert!(n > 0);
                put[at..at + n].copy_from_slice(&now[at..at + n]);
                held.extend(at..at + n);
            }
            assert_eq!(put, now, "{changes:?}");
            assert_eq!(held, changes, "{changes:?}");
            // Runs do not touch: two that did would be one.
            assert!(runs.windows(2).all(|w| w[0].0 + w[0].1 < w[1].0), "{changes:?}");
        }
        assert!(changed_runs(&[], &[]).is_empty());
        assert!(changed_runs_walk(&[], &[]).is_empty());
    }

    /// The runs by masks of 32 bytes are the walk's, at every start and
    /// length about the 32- and 128-byte steps, with changes sparse, dense
    /// and in long runs, and with runs across the steps' edges (3,000 cases;
    /// from SandBar-developer/VIctory-SandBar 19eb334826).
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn changed_runs_by_masks_are_the_walks() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut seed = 0x2545_f491u32;
        let mut random = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        let was: Vec<u8> = (0..1200u32).map(|i| (i * 31 + 7) as u8).collect();
        for round in 0..3000 {
            let start = (random() % 40) as usize;
            let len = (random() as usize) % (was.len() - start);
            let mut now = was.clone();
            match round % 4 {
                // Sparse single bytes.
                0 => {
                    for _ in 0..random() % 8 {
                        let at = (random() as usize) % was.len();
                        now[at] ^= 0x10;
                    }
                }
                // Dense: about every other byte.
                1 => now.iter_mut().for_each(|b| *b ^= u8::from(random() % 2 == 0)),
                // Long runs, across the steps' edges.
                2 => {
                    for _ in 0..random() % 4 {
                        let from = (random() as usize) % now.len();
                        let to = (from + (random() as usize) % 300).min(now.len());
                        now[from..to].iter_mut().for_each(|b| *b ^= 0xff);
                    }
                }
                // None at all.
                _ => {}
            }
            let (now, was) = (&now[start..start + len], &was[start..start + len]);
            // SAFETY: the processor has AVX2 (above).
            let masks = unsafe { changed_runs_avx2(now, was) };
            assert_eq!(masks, changed_runs_walk(now, was), "round {round} start {start} len {len}");
        }
    }

    /// What finding the runs costs, by masks and by the walk, on a page of
    /// 64 KiB with sparse and with dense changes. Run with `--release
    /// --ignored --nocapture`.
    #[test]
    #[ignore = "a measurement, not a check"]
    #[cfg(target_arch = "x86_64")]
    fn changed_runs_costs() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let was = vec![7u8; 64 << 10];
        let best = |f: &dyn Fn()| {
            (0..300)
                .map(|_| {
                    let t = std::time::Instant::now();
                    f();
                    t.elapsed().as_secs_f64() * 1e6
                })
                .fold(f64::MAX, f64::min)
        };
        for (what, every) in [("none", 0usize), ("a byte in 4 KiB", 4096), ("a byte in 256", 256), ("a byte in 16", 16), ("every other byte", 2)] {
            let mut now = was.clone();
            if every > 0 {
                (0..now.len()).step_by(every).for_each(|i| now[i] ^= 1);
            }
            let walk = || drop(std::hint::black_box(changed_runs_walk(std::hint::black_box(&now), std::hint::black_box(&was))));
            // SAFETY: the processor has AVX2 (above).
            let masks = || drop(std::hint::black_box(unsafe { changed_runs_avx2(std::hint::black_box(&now), std::hint::black_box(&was)) }));
            println!("64 KiB, {what}: walk {:.1} us, masks {:.1} us", best(&walk), best(&masks));
        }
    }
}

/// Host copies alive (also those only a list, a descriptor pass or a
/// snapshot still holds) and the bytes of title memory they copy.
static LIVE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

// From Biskwit/VIctory-reloaded 9d4a6d25c1 (via bymsec/victory-rx580 64354d81ab).
/// Since the last frame line, with `VICTORY_REFRESH_CHECK=1`: refreshes left
/// out that were checked ([`Shadow::skip_check`]), the bytes compared, blocks
/// found differing (the first time in a row), blocks said stale; refreshes
/// left out by a stamp where the journal would not have ([`Skip::StampAlone`]),
/// and those of them that differed; blocks found differing where a write
/// since the last asking explains it (the next asking takes it: not counted
/// toward "said stale").
pub(crate) static SKIP_CHECKED: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// What left a refresh out, for [`Shadow::skip_check`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Skip {
    /// The journal ([`Shadow::nothing_new`]), as without stamps.
    Journal,
    /// The copy's stamp, and the journal would have too.
    StampAndJournal,
    /// The copy's stamp, where the journal would have refreshed (or asked).
    StampAlone,
}

impl Skip {
    /// One in so many of the skips the journal makes too is checked.
    const SAMPLE: usize = 16;
}

/// `VICTORY_REFRESH_CHECK=1` (also [`Shadow::refresh_check`]).
fn refresh_checking() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_CHECK").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// Tests: [`Shadow::skip_check`] on this thread checks every skip,
    /// whatever `VICTORY_REFRESH_CHECK` says, and counts what it found here:
    /// blocks said stale, blocks differing that a write since the last
    /// asking explains.
    static SKIP_CHECK_TEST: std::cell::Cell<Option<(u32, u32)>> = const { std::cell::Cell::new(None) };
}

/// Tests: [`SKIP_CHECK_TEST`] on (counts from zero) or off; what it had
/// counted.
#[cfg(test)]
pub(crate) fn skip_check_test(on: bool) -> (u32, u32) {
    SKIP_CHECK_TEST.with(|c| c.replace(on.then_some((0, 0)))).unwrap_or((0, 0))
}

/// Whether [`SKIP_CHECK_TEST`] is on for this thread.
fn skip_check_testing() -> bool {
    #[cfg(test)]
    return SKIP_CHECK_TEST.with(|c| c.get().is_some());
    #[cfg(not(test))]
    return false;
}

/// [`SKIP_CHECK_TEST`]'s count: a block said stale, or one explained.
fn skip_check_counted(_said: bool) {
    #[cfg(test)]
    SKIP_CHECK_TEST.with(|c| {
        if let Some((said, explained)) = c.get() {
            c.set(Some(if _said { (said + 1, explained) } else { (said, explained + 1) }));
        }
    });
}

/// The line of [`SKIP_CHECKED`], per frame, while anything was checked.
pub(crate) fn skip_check_line(frames: f64) {
    if frames <= 0.0 {
        return;
    }
    let c: Vec<f64> = SKIP_CHECKED.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if c[0] > 0.0 {
        tracing::info!(
            "refreshes left out as copying nothing, checked per frame (VICTORY_REFRESH_CHECK=1): {:.0}, {:.1} MB compared, {:.1} blocks \
             found differing, {:.2} said stale; {:.1} left out by stamps where the journal would not have, {:.2} of them differing;              {:.2} blocks differing written since the last asking (the next one takes them)",
            c[0],
            c[1] / 1048576.0,
            c[2],
            c[3],
            c[4],
            c[5],
            c[6],
        );
    }
}

impl Drop for Shadow {
    fn drop(&mut self) {
        // (Unlocked and out of `crate::wset`'s notes before its side goes.)
        crate::wset::side_gone(self.data);
        // (Out of the journal's index of stamps before its memory goes.)
        crate::watch::stamp_unregister(&self.stamp, self.start as usize, (self.start + self.len) as usize);
        if self.piece {
            // Never counted with the copies nor with what is in place (`piece_copy`).
            return;
        }
        if self.place.is_some() {
            // Never counted with the copies (`Shadow::placed`).
            crate::inplace::gone(self.window, self.len);
            crate::inplace::big_gone(self.start, self.len);
            if self.place_shared {
                crate::port::share_gone(self.start, self.len);
            }
            return;
        }
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(self.len, Ordering::Relaxed);
        if self.kept.get_mut().unwrap_or_else(|e| e.into_inner()).1 {
            KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
        }
        let window = self.window;
        if self.mapped {
            WINDOW_MAPPED_BYTES.fetch_sub(self.len, Ordering::Relaxed);
        }
        // Blocks the card owns go back into title memory, which may outlive
        // the copy (`crate::gpu_owned`).
        if self.card.is_some() {
            crate::gpu_owned::shadow_gone(self.id, self.start, self.len, &self.buffer, self.card_offset());
        }
        if let Some(card) = &mut self.card {
            // From AnyXboxX (KainanP) d13ab9a9d.
            if self.by_address_card && by_address_live() {
                BY_ADDRESS_CARD_BYTES.fetch_sub(card.size, Ordering::Relaxed);
            }
            if window {
                WINDOW_CARD_BYTES.fetch_sub(card.size, Ordering::Relaxed);
            } else {
                CARD_BYTES[0].fetch_sub(card.size, Ordering::Relaxed);
            }
            if card.before.get_mut().unwrap_or_else(|e| e.into_inner()).is_some() {
                CARD_BYTES[1].fetch_sub(card_hash_bytes(card.size), Ordering::Relaxed);
            }
        }
    }
}

/// Whether a copy's snapshot is kept from one submission to the next and
/// only the pieces that changed in between are taken again
/// (`VICTORY_KEEP_SNAPSHOTS=1`; off by default).
///
/// A snapshot is the copy's bytes before a submission, to find what its
/// shaders wrote. Taken anew for every submission it is 1,050 MB of copying
/// a frame (72-86 ms in gameplay, runs 61 and 62) for buffers of which
/// 100 MB changed. Kept, a piece of it is taken again only after something
/// changed the copy there: a refresh from title memory ([`Shadow::copy`]),
/// shader writes found after a submission, or the bytes put back then
/// ([`Shadow::copy_back`]).
///
/// What it assumes, and why it is not on by default: that nothing else
/// writes a copy. A shader that writes a buffer through a view we did not
/// declare as written (we declare the unordered-access views of shaders
/// that can store) changes the copy unseen; with a fresh snapshot that
/// write is simply never put back, with a kept one it would be taken for a
/// write of a later submission and put back then, over whatever the title
/// wrote there since.
fn keeps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_SNAPSHOTS").is_some_and(|v| v == "1"))
}

/// Bytes of the snapshots kept, and the most that may be.
static KEPT_BYTES: AtomicU64 = AtomicU64::new(0);
/// `VICTORY_KEEP_SNAPSHOTS_MB`, 256 unless set (it was 768: run 80, with
/// kept snapshots beside copies in the card's memory, ran the PC out of
/// memory in 27 s; kept snapshots are the PC's memory, all of it resident).
fn kept_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_KEEP_SNAPSHOTS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(256) << 20
    })
}

/// The 64 KiB pieces, cut at multiples of 64 KiB of title memory, that
/// hold offsets `[from, to)` of a copy of memory from `start` on
/// (`from < to`); piece 0 holds offset 0.
fn pieces_of(start: usize, from: usize, to: usize) -> std::ops::Range<usize> {
    let first = start / PIECE;
    (start + from) / PIECE - first..(start + to - 1) / PIECE - first + 1
}

/// The offsets that piece `piece` holds of a copy of `len` bytes of memory
/// from `start` on.
fn piece_at(start: usize, len: usize, piece: usize) -> (usize, usize) {
    let first = start / PIECE;
    let lo = ((first + piece) * PIECE).saturating_sub(start);
    let hi = ((first + piece + 1) * PIECE - start).min(len);
    (lo, hi)
}

#[cfg(test)]
mod piece_tests {
    use super::{PIECE, piece_at, pieces_of};

    /// The pieces cover a copy without gaps, each cut where the compare
    /// cuts (at multiples of 64 KiB of title memory).
    #[test]
    fn pieces_cover_the_copy_as_the_compare_cuts_it() {
        for start in [0usize, 1, 4096, PIECE - 1, PIECE, PIECE + 77, 5 * PIECE + 12345] {
            for len in [1usize, 100, PIECE - 1, PIECE, PIECE + 1, 3 * PIECE + 500] {
                let count = pieces_of(start, 0, len).end;
                let mut at = 0;
                for piece in 0..count {
                    let (lo, hi) = piece_at(start, len, piece);
                    assert_eq!(lo, at, "{start} {len} {piece}");
                    // As `Shadow::differing` cuts: to the next multiple.
                    let n = (PIECE - (start + at) % PIECE).min(len - at);
                    assert_eq!(hi, at + n, "{start} {len} {piece}");
                    assert_eq!(pieces_of(start, lo, hi), piece..piece + 1);
                    assert_eq!(pieces_of(start, hi - 1, hi), piece..piece + 1);
                    at = hi;
                }
                assert_eq!(at, len, "{start} {len}");
                assert_eq!(pieces_of(start, 0, len), 0..count);
            }
        }
    }
}

/// The pages of `[a, e)` (title addresses, `a < e`) that a copy whose
/// first page is `base` must take from title memory before it holds the
/// title's bytes: those it never took (`copied` 0), whether or not the
/// title wrote them since tracking began, and those `written` (as
/// `crate::watch::writes` gives it, by page in order) shows written after
/// the copy took them. As [`Shadow::copy_stale`] decides it.
///
/// [`Shadow::stale_under_writes`] and [`Shadow::merge_under_writes`] looked
/// at `written` alone, so a page of a range shaders may be writing that the
/// copy never took, and the title had not written lately, was neither
/// merged nor a reason to settle; the refresh leaves such ranges alone, and
/// shaders read zeros there (fxceless/victory-fork#206: missing geometry
/// with `VICTORY_LATE_WAIT`/`VICTORY_RELAY`).
fn stale_pages_in(base: usize, copied: &[u64], a: usize, e: usize, written: &[(usize, u64)]) -> Vec<usize> {
    (a / PAGE..e.div_ceil(PAGE))
        .filter(|&page| page >= base)
        .filter(|&page| match copied.get(page - base) {
            None => false,
            Some(0) => true,
            Some(&at) => written
                .binary_search_by_key(&page, |&(p, _)| p)
                .is_ok_and(|i| written[i].1 > at),
        })
        .collect()
}

/// `runs` (from, to, whether the copy held it before), cut in those of pages
/// held before (`pages`: page number and asking, in order) to the parts of
/// each page that were written since (`parts`: a bit for each 4 KiB).
fn by_parts(runs: Vec<(usize, usize, bool)>, pages: &[(usize, u64)], parts: &[u16]) -> Vec<(usize, usize, bool)> {
    const PART: usize = PAGE / 16;
    if parts.iter().all(|&p| p == u16::MAX) {
        return runs;
    }
    let mut out: Vec<(usize, usize, bool)> = Vec::with_capacity(runs.len() + pages.len());
    let mut pages = pages.iter().zip(parts).peekable();
    for (from, to, known) in runs {
        if !known {
            out.push((from, to, known));
            continue;
        }
        while let Some((&(page, _), &parts)) = pages.next_if(|((page, _), _)| page * PAGE < to) {
            for (first, past) in crate::watch::part_runs(parts) {
                let (a, b) = ((page * PAGE + first * PART).max(from), (page * PAGE + past * PART).min(to));
                if a >= b {
                    continue;
                }
                match out.last_mut() {
                    Some((_, end, true)) if *end == a => *end = b,
                    _ => out.push((a, b, true)),
                }
            }
        }
    }
    out
}

/// A refresh's copies, planned under its copy's lock
/// ([`Shadow::plan_stale`]), made by whoever is free ([`Refreshed::copy`],
/// [`crate::host`]'s `spread_copies` with [`copy_spread`]), and settled once
/// all of their bytes are in ([`Refreshed::settle`]): the runs still to copy,
/// the pages, ranges and stretches they earn, and the asking that planned
/// them. From zortos293/XSEmu 84f86a1822.
pub(crate) struct Refreshed<'a> {
    shadow: &'a Shadow,
    from: usize,
    to: usize,
    now: u64,
    /// The runs to copy: (from, to, whether the copy held it before).
    runs: Vec<(usize, usize, bool)>,
    /// Pages taken before and written since: each and the asking it was
    /// taken at, for the parts' re-check ([`Refreshed::raced`]).
    again_at: Vec<(usize, u64)>,
    /// The parts the journal said were written of each of them (empty when
    /// none was taken before).
    parts: Vec<u16>,
    /// The pages (from the copy's first) noted taken once the bytes are in.
    stamp: Vec<usize>,
    /// [`page_cover`]'s stretches of pages held in part, noted then.
    to_cover: Vec<(usize, usize, usize)>,
    /// Bytes [`page_cover`] and the memo kept from being moved ([`COVER_KEPT`], [`MEMO_SAVED`]).
    cover_kept: usize,
    memo_kept: usize,
    /// The pages (their numbers) the runs touch, in order.
    touched: Vec<usize>,
    /// Whether `touched` is noted in [`Copied::flying`] (planned to be copied
    /// without the lock): taken out again when settled, and the parts the
    /// journal said were written re-checked then.
    flying: bool,
    /// Planned by [`Shadow::plans`] for a flush: settling it also counts it
    /// and checks it as [`Shadow::update_free`] does a refresh.
    flush: bool,
}

impl Refreshed<'_> {
    /// The runs to copy: (from, to, whether the copy held it before).
    pub(crate) fn runs(&self) -> &[(usize, usize, bool)] {
        &self.runs
    }

    /// The bytes of them.
    pub(crate) fn bytes(&self) -> usize {
        self.runs.iter().map(|&(from, to, _)| to - from).sum()
    }

    /// Copies `[from, to)` of one of the runs ([`Shadow::take_run`]), cut as
    /// the flush's dispatch cuts it. Any thread, any order.
    pub(crate) fn copy(&self, from: usize, to: usize, known: bool) {
        let volume = self.shadow.volume_before(&[(from, to, known)], false);
        self.shadow.take_run(from, to, known);
        self.shadow.volume_after(volume, None, 0);
    }

    /// Of the pages taken before and copied in the parts the journal said
    /// were written, those that had a part written after this plan's asking
    /// (in no mask it held), in order: such a page keeps the mark it had, and
    /// the next refresh, whose asking is newer than that write, copies it
    /// (zortos293/XSEmu 9277334331, 2d9265c3a3). Only for a plan copied
    /// without the lock ([`copy_spread`]).
    fn raced(&self) -> Vec<usize> {
        if !self.flying || !self.parts.iter().any(|&p| p != u16::MAX) {
            return Vec::new();
        }
        let asked: Vec<(usize, u64)> =
            self.again_at.iter().zip(&self.parts).filter(|(_, p)| **p != u16::MAX).map(|(&(page, _), _)| (page, self.now)).collect();
        let since = crate::watch::parts_written(&asked);
        let mut raced: Vec<usize> = asked.iter().zip(&since).filter(|(_, p)| **p != 0).map(|(&(page, _), _)| page).collect();
        raced.sort_unstable();
        raced
    }

    /// Marks what the plan copied as taken, once the bytes of every run of
    /// it are in (with [`copy_spread`], of every plan of the flush): readers
    /// of the marks never see a page taken whose bytes are not.
    pub(crate) fn settle(&self) {
        let raced = self.raced();
        {
            let mut copied = self.shadow.copied.lock().unwrap_or_else(|e| e.into_inner());
            self.shadow.settle_into(&mut copied, self, &raced);
        }
        if self.flush {
            self.shadow.refresh_check(self.from, self.to);
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                add(C::Checked, (self.to - self.from) as u64);
                add(C::Unchanged, (self.to - self.from).saturating_sub(self.bytes()) as u64);
            }
        }
    }
}

/// A refresh planned, copied in pieces in any order, and settled
/// ([`copy_spread`]): the copy a refresh under the lock makes, the marks
/// published only after the bytes, and a page two refreshes copied at once
/// marked with the older asking.
#[cfg(test)]
mod spread_tests {
    use super::{PAGE, SPREAD_TEST, Shadow};
    use crate::watch;

    const PART: usize = PAGE / 16;

    /// Title memory of `pages` pages aligned to one, the copy's side of it,
    /// and the copy; the journal's notes of its pages forgotten when dropped.
    struct Room {
        title: Vec<u8>,
        at: usize,
        pages: usize,
        copy: std::sync::Arc<Shadow>,
        side: Vec<u8>,
    }

    impl Room {
        fn new(pages: usize) -> Room {
            let title = vec![0x11u8; (pages + 1) * PAGE];
            let at = (title.as_ptr() as usize).next_multiple_of(PAGE);
            let mut side = vec![0u8; pages * PAGE];
            let copy = Shadow::unbacked(at as u64, side.as_mut_ptr(), side.len() as u64, false);
            Room { title, at, pages, copy, side }
        }

        fn page(&self) -> usize {
            self.at / PAGE
        }

        /// Title memory at offset `off` of the room's first page.
        fn write(&mut self, off: usize, byte: u8) {
            let base = self.at - self.title.as_ptr() as usize;
            self.title[base + off] = byte;
        }

        /// A plan of `[from, to)` of the room, as a flush makes it (noted flying).
        fn plan(&self, from: usize, to: usize, now: u64, written: &[(usize, u64)]) -> super::Refreshed<'_> {
            let mut copied = self.copy.copied.lock().unwrap();
            self.copy.plan_stale(&mut copied, self.at + from, self.at + to, now, written, true)
        }

        fn mark(&self, page: usize) -> u64 {
            self.copy.copied.lock().unwrap().pages[page]
        }
    }

    impl Drop for Room {
        fn drop(&mut self) {
            for page in self.page()..self.page() + self.pages {
                watch::forget_for_test(page);
            }
        }
    }

    /// Copies a plan's runs, last first, as a flush's threads may take them.
    fn copy_backwards(plan: &super::Refreshed<'_>) {
        for &(a, b, known) in plan.runs().iter().rev() {
            plan.copy(a, b, known);
        }
    }

    /// (After zortos293/XSEmu 84f86a1822's test of the same name.)
    #[test]
    fn a_planned_refresh_copies_every_piece_it_planned() {
        let mut room = Room::new(2);
        let first = room.page();
        let now = watch::note_for_test(first, 0);
        let plan = room.plan(0, 2 * PAGE, now, &[]);
        assert_eq!(plan.bytes(), 2 * PAGE, "the first refresh takes the pages whole");
        assert_eq!(room.mark(0), 0, "not marked before the bytes are in");
        copy_backwards(&plan);
        plan.settle();
        drop(plan);
        assert_eq!(room.mark(0), now);
        assert!(room.side.iter().all(|&b| b == 0x11));
        // Parts 2 and 9 of the second page, nothing else.
        room.write(PAGE + 2 * PART, 0xA2);
        room.write(PAGE + 9 * PART + 5, 0xB9);
        let wrote = watch::note_for_test(first + 1, 1 << 2 | 1 << 9);
        let now = watch::note_for_test(first, 0);
        let plan = room.plan(0, 2 * PAGE, now, &[(first + 1, wrote)]);
        assert_eq!(plan.bytes(), 2 * PART, "the two parts, not the page");
        copy_backwards(&plan);
        plan.settle();
        drop(plan);
        assert_eq!(&room.side[PAGE + 2 * PART..PAGE + 2 * PART + 2], &[0xA2, 0x11]);
        assert_eq!(room.side[PAGE + 9 * PART + 5], 0xB9);
        assert_eq!(room.mark(1), now);
        assert!(room.copy.copied.lock().unwrap().flying.is_empty(), "nothing is left flying");
        // Marked: a refresh planned after it has nothing left to copy.
        let later = watch::note_for_test(first, 0);
        let plan = room.plan(0, 2 * PAGE, later, &[(first + 1, wrote)]);
        assert_eq!(plan.bytes(), 0);
        plan.settle();
    }

    /// A part written after the plan's asking (in the mask, as the plan read
    /// it later) is copied, but the page keeps its mark; the next refresh
    /// copies that part again, and then the page is quiet (zortos293/XSEmu
    /// 9277334331, 2d9265c3a3).
    #[test]
    fn a_part_written_after_the_asking_keeps_the_page_from_being_marked() {
        let mut room = Room::new(1);
        let page = room.page();
        let first = watch::note_for_test(page, 0);
        let plan = room.plan(0, PAGE, first, &[]);
        copy_backwards(&plan);
        plan.settle();
        drop(plan);
        assert_eq!(room.mark(0), first);
        room.write(3 * PART, 0x33);
        let three = watch::note_for_test(page, 1 << 3);
        let now = watch::note_for_test(page, 0);
        room.write(4 * PART, 0x44);
        let four = watch::note_for_test(page, 1 << 4);
        let plan = room.plan(0, PAGE, now, &[(page, three)]);
        assert_eq!(plan.bytes(), 2 * PART, "both parts the journal holds");
        copy_backwards(&plan);
        plan.settle();
        drop(plan);
        assert_eq!((room.side[3 * PART], room.side[4 * PART]), (0x33, 0x44));
        assert_eq!(room.mark(0), first, "a part written after the asking: not marked");
        // The range is (as of the asking), so only that part comes again.
        let next = watch::note_for_test(page, 0);
        let plan = room.plan(0, PAGE, next, &[(page, four)]);
        assert_eq!(plan.bytes(), PART);
        copy_backwards(&plan);
        plan.settle();
        drop(plan);
        assert_eq!(room.mark(0), next);
        let last = watch::note_for_test(page, 0);
        let plan = room.plan(0, PAGE, last, &[(page, four)]);
        assert_eq!(plan.bytes(), 0);
        plan.settle();
    }

    /// Two refreshes copying a page at once may leave either's bytes there:
    /// the page is marked with the older asking whichever settles last, and
    /// so is it by a refresh under the lock made while one copies.
    #[test]
    fn a_page_copied_by_two_refreshes_at_once_is_marked_with_the_older_asking() {
        let room = Room::new(1);
        let page = room.page();
        let older = watch::note_for_test(page, 0);
        let a = room.plan(0, PAGE, older, &[]);
        let newer = watch::note_for_test(page, 0);
        let b = room.plan(0, PAGE, newer, &[]);
        assert_eq!((a.bytes(), b.bytes()), (PAGE, PAGE), "neither is marked yet: both copy");
        assert_eq!(room.copy.copied.lock().unwrap().flying.get(&page), Some(&(2, older)));
        copy_backwards(&b);
        b.settle();
        assert_eq!(room.mark(0), older, "the newer one settled first");
        copy_backwards(&a);
        a.settle();
        assert_eq!(room.mark(0), older);
        assert!(room.copy.copied.lock().unwrap().flying.is_empty());
        drop((a, b));
        // Written again; one refresh plans it, and one under the lock copies
        // and marks it meanwhile.
        let wrote = watch::note_for_test(page, u16::MAX);
        let flying = watch::note_for_test(page, 0);
        let c = room.plan(0, PAGE, flying, &[(page, wrote)]);
        let held = watch::note_for_test(page, 0);
        SPREAD_TEST.set(Some(false));
        assert_eq!(room.copy.copy_stale(room.at, room.at + PAGE, held, &[(page, wrote)]), PAGE);
        SPREAD_TEST.set(None);
        assert_eq!(room.mark(0), flying, "the one flying is older");
        copy_backwards(&c);
        c.settle();
        assert_eq!(room.mark(0), flying);
        assert!(room.copy.copied.lock().unwrap().flying.is_empty());
    }

    /// The same refreshes under the lock and with it let go while copying
    /// ([`super::copy_spread`]) copy the same bytes and leave the same marks.
    #[test]
    fn the_spread_copies_as_the_held_path_does() {
        let mut seen = Vec::new();
        for on in [false, true] {
            SPREAD_TEST.set(Some(on));
            let mut room = Room::new(3);
            let (at, page) = (room.at, room.page());
            let mut outs = Vec::new();
            let mut stale = |room: &Room, from: usize, to: usize, now: u64, written: &[(usize, u64)]| {
                outs.push(room.copy.copy_stale(at + from, at + to, now, written));
            };
            stale(&room, 0x100, 0x900, 1, &[]);
            stale(&room, 2 * PAGE + 0x10, 2 * PAGE + 0x8010, 2, &[]);
            stale(&room, 0, 3 * PAGE, 3, &[]);
            stale(&room, 0x100, 0x900, 4, &[]);
            room.write(PAGE + 0x300, 0x22);
            room.write(2 * PAGE + 0x10, 0x33);
            stale(&room, 0, 3 * PAGE, 6, &[(page + 1, 5), (page + 2, 5)]);
            stale(&room, PAGE, 2 * PAGE + 0x20, 7, &[(page + 1, 5), (page + 2, 5)]);
            stale(&room, 0, 3 * PAGE, 9, &[(page, 8)]);
            let copied = room.copy.copied.lock().unwrap();
            seen.push((outs, room.side.clone(), copied.pages.clone(), copied.ranges, copied.flying.is_empty()));
        }
        SPREAD_TEST.set(None);
        assert_eq!(seen[0], seen[1]);
        assert_eq!(seen[0].0, vec![0x800, 0x8000, 3 * PAGE, 0, 2 * PAGE, 0, PAGE]);
        assert!(seen[1].4);
    }

    /// Every number of a scoped spread is visited once, nested or not.
    /// (After zortos293/XSEmu's test of its `wide_each_scoped`.)
    #[test]
    fn a_scoped_spread_visits_every_number_once() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        for &(n, grain) in &[(0, 1), (1, 1), (7, 8), (64, 1), (1000, 8), (1003, 13)] {
            let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            super::wide_each_scoped(n, grain, &|lo, hi| {
                for slot in &hits[lo..hi] {
                    slot.fetch_add(1, Ordering::Relaxed);
                }
            });
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1), "n={n} grain={grain}");
        }
        let total = AtomicUsize::new(0);
        super::wide_each_scoped(32, 4, &|lo, hi| {
            super::wide_each_scoped(hi - lo, 2, &|a, b| {
                total.fetch_add(b - a, Ordering::Relaxed);
            });
        });
        assert_eq!(total.load(Ordering::Relaxed), 32);
    }
}

#[cfg(test)]
mod landing_tests {
    use super::{KERNEL_PAGE, Shadow};

    // From voidopcode/vilocity 9dfacff1b
    /// A refresh by compare sends up, piece by piece, only the stretch
    /// that differs from the CPU's side, and the CPU's side takes it.
    #[test]
    fn a_compared_refresh_sends_only_what_differs() {
        const PIECE: usize = 64 << 10;
        const LEN: usize = 3 * PIECE + 100;
        let mut title = vec![5u8; LEN];
        let mut side = title.clone();
        let start = title.as_ptr() as usize;
        let copy = Shadow::unbacked(start as u64, side.as_mut_ptr(), LEN as u64, true);
        assert_eq!(copy.copy_changed(start, start + LEN), 0);
        assert_eq!(copy.take_dirty(), []);
        title[10] = 1;
        title[20] = 2;
        title[PIECE + 5] = 3;
        title[LEN - 1] = 4;
        assert_eq!(copy.copy_changed(start, start + LEN), 11 + 1 + 1);
        assert_eq!(copy.take_dirty(), [(10, 21), (PIECE + 5, PIECE + 6), (LEN - 1, LEN)]);
        assert_eq!(side, title);
        // Part of the copy: only what lies in it.
        title[2 * PIECE] = 6;
        title[30] = 7;
        assert_eq!(copy.copy_changed(start + PIECE, start + LEN), 1);
        assert_eq!(copy.take_dirty(), [(2 * PIECE, 2 * PIECE + 1)]);
        assert_eq!(side[30], 5);
    }

    /// A page that only a landing wrote is not sent up again; one the title
    /// wrote too is, and so is every page no landing was noted in.
    #[test]
    fn what_a_landing_wrote_is_not_sent_up_again() {
        const PAGES: usize = 6;
        let room = vec![7u8; (PAGES + 1) * KERNEL_PAGE];
        let title = room.as_ptr() as usize;
        let title = title.next_multiple_of(KERNEL_PAGE);
        let mut side = vec![7u8; PAGES * KERNEL_PAGE];
        let copy = Shadow::unbacked(title as u64, side.as_mut_ptr(), side.len() as u64, true);
        let write = |page: usize| {
            // SAFETY: in `room`.
            unsafe { ((title + page * KERNEL_PAGE + 9) as *mut u8).write_volatile(8) }
        };
        let page = |from: usize, to: usize| (title + from * KERNEL_PAGE, title + to * KERNEL_PAGE);
        copy.note_landing(KERNEL_PAGE, 4 * KERNEL_PAGE);
        // Page 2: the title's too.
        write(2);
        let (from, to) = page(0, 6);
        copy.take_landed(from, to, false);
        let mut dirty = copy.take_dirty();
        dirty.sort_unstable();
        let part = |a: usize, b: usize| (a * KERNEL_PAGE, b * KERNEL_PAGE);
        assert_eq!(super::joined(dirty), [part(0, 1), part(2, 3), part(4, 6)]);
        assert_eq!(side[2 * KERNEL_PAGE + 9], 8);
        // Looked at: from here on as any other.
        let (from, to) = page(1, 2);
        copy.take_landed(from, to, false);
        assert_eq!(copy.take_dirty(), [part(1, 2)]);
        // In part: looked at again when the rest is.
        copy.note_landing(3 * KERNEL_PAGE, 3 * KERNEL_PAGE + 1);
        let (from, to) = page(3, 4);
        copy.take_landed(from, from + 100, false);
        copy.take_landed(from, to, false);
        assert_eq!(copy.take_dirty(), []);
        drop(room);
    }

    // From ProjectLeonida/mandy 6d0ba44f03.
    /// With every page looked at ([`super::take_blocks`]), only the 4 KiB the
    /// title changed go up, landing or not.
    #[test]
    fn only_the_blocks_the_title_changed_go_up() {
        const PAGES: usize = 6;
        let room = vec![7u8; (PAGES + 1) * KERNEL_PAGE];
        let title = (room.as_ptr() as usize).next_multiple_of(KERNEL_PAGE);
        let mut side = vec![7u8; PAGES * KERNEL_PAGE];
        let copy = Shadow::unbacked(title as u64, side.as_mut_ptr(), side.len() as u64, true);
        // SAFETY (both): in `room`.
        unsafe {
            ((title + KERNEL_PAGE + 100) as *mut u8).write_volatile(9);
            ((title + 4 * KERNEL_PAGE + 4095) as *mut u8).write_volatile(9);
        }
        copy.take_landed(title, title + PAGES * KERNEL_PAGE, true);
        let mut dirty = copy.take_dirty();
        dirty.sort_unstable();
        let part = |a: usize, b: usize| (a * KERNEL_PAGE, b * KERNEL_PAGE);
        assert_eq!(super::joined(dirty), [part(1, 2), part(4, 5)]);
        assert_eq!((side[KERNEL_PAGE + 100], side[4 * KERNEL_PAGE + 4095]), (9, 9));
        // Nothing changed since: nothing goes up.
        copy.take_landed(title, title + PAGES * KERNEL_PAGE, true);
        assert_eq!(copy.take_dirty(), []);
        drop(room);
    }

    // From trustno1-coder/VIctory-NVIDIA f37bf0997.
    #[test]
    fn take_batches_dirty_runs_for_whole_and_diff_paths() {
        use super::PAGE;
        const PAGES: usize = 3;
        let mut room = vec![0x11u8; (PAGES + 1) * PAGE];
        let title = (room.as_ptr() as usize).next_multiple_of(PAGE);
        let title_off = title - room.as_ptr() as usize;
        let mut side = vec![0u8; PAGES * PAGE];
        let copy = Shadow::unbacked(title as u64, side.as_mut_ptr(), side.len() as u64, true);
        copy.changes_only.store(true, std::sync::atomic::Ordering::Relaxed);

        // Whole path (`known == false`, `before` unset): the entire range dirty in one run.
        copy.take(title, title + PAGES * PAGE, false);
        assert_eq!(copy.take_dirty(), [(0, PAGES * PAGE)]);
        assert!(side.iter().all(|&b| b == 0x11));

        // Diff path (`known == true`): two dwords changed on separate pages.
        room[title_off + 64..title_off + 68].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        room[title_off + 2 * PAGE + 128..title_off + 2 * PAGE + 132].copy_from_slice(&0xCAFE_BABEu32.to_le_bytes());
        copy.take(title, title + PAGES * PAGE, true);
        let mut dirty = copy.take_dirty();
        dirty.sort_unstable();
        assert_eq!(dirty, [(64, 68), (2 * PAGE + 128, 2 * PAGE + 132)]);
        assert_eq!(&side[64..68], &0xDEAD_BEEFu32.to_le_bytes());
        assert_eq!(&side[2 * PAGE + 128..2 * PAGE + 132], &0xCAFE_BABEu32.to_le_bytes());

        // Unchanged, the diff path sends nothing.
        copy.take(title, title + PAGES * PAGE, true);
        assert_eq!(copy.take_dirty(), []);
    }
}

#[cfg(test)]
mod parts_tests {
    use super::{PAGE, by_parts};

    #[test]
    fn runs_are_cut_to_the_parts_written() {
        const P: usize = PAGE / 16;
        let at = |page: usize, part: usize| page * PAGE + part * P;
        // Pages 10 and 11 again (from the middle of 10's part 1 on), 12
        // never taken, 14 again.
        let runs = vec![
            (at(10, 1) + 100, at(12, 0), true),
            (at(12, 0), at(13, 0), false),
            (at(14, 0), at(14, 9) + 7, true),
        ];
        let pages = [(10, 5), (11, 5), (14, 6)];
        assert_eq!(by_parts(runs.clone(), &pages, &[u16::MAX; 3]), runs);
        assert_eq!(
            by_parts(runs, &pages, &[0b1000_0000_0000_0011, 0b11, 0b10_0000_0000]),
            [
                (at(10, 1) + 100, at(10, 2), true),
                (at(10, 15), at(11, 2), true),
                (at(12, 0), at(13, 0), false),
                (at(14, 9), at(14, 9) + 7, true),
            ]
        );
    }
}

/// From edsuuu/VI-BR-PORT 93912c270 (`VICTORY_UNDER_PARTS`).
#[cfg(test)]
mod under_parts_tests {
    use super::*;

    #[test]
    fn part_ranges_join_neighbours_and_keep_to_the_bounds() {
        let base = 5 * PAGE;
        assert_eq!(part_ranges(base, PAGE, u16::MAX), [(base, base + PAGE)]);
        assert_eq!(part_ranges(base + 8, 16, u16::MAX), [(base + 8, base + 24)]);
        assert!(part_ranges(base, 0, u16::MAX).is_empty());
        assert!(part_ranges(base, PAGE, 0).is_empty());
        assert_eq!(part_ranges(base, PAGE, 0b101), [(base, base + KERNEL_PAGE), (base + 2 * KERNEL_PAGE, base + 3 * KERNEL_PAGE)]);
        assert_eq!(part_ranges(base, PAGE, 0b1_1000), [(base + 3 * KERNEL_PAGE, base + 5 * KERNEL_PAGE)]);
        assert_eq!(part_ranges(base, PAGE, 1 << 15), [(base + 15 * KERNEL_PAGE, base + PAGE)]);
        // A range inside the page: parts cut to it, parts outside it gone.
        let (lo, n) = (base + KERNEL_PAGE + 100, 2 * KERNEL_PAGE);
        assert_eq!(part_ranges(lo, n, 0b1111), [(lo, lo + n)]);
        assert_eq!(part_ranges(lo, n, 0b1001), [(base + 3 * KERNEL_PAGE, lo + n)]);
        assert!(part_ranges(lo, n, 0b1 | 1 << 8).is_empty());
    }

    #[test]
    fn page_parts_read_whole_what_the_journal_cannot_answer() {
        let stale = [10, 11, 12, 13];
        // Not used: everything whole, and the journal not asked.
        assert_eq!(page_parts(&stale, &[], |_| unreachable!()), [u16::MAX; 4]);
        // Page 11 never taken; the journal says nothing of 13.
        let parts = page_parts(&stale, &[4, 0, 4, 4], |seen| {
            assert_eq!(seen, [(10, 4), (12, 4), (13, 4)]);
            vec![0b10, 0b1100, 0]
        });
        assert_eq!(parts, [0b10, u16::MAX, 0b1100, u16::MAX]);
        // Fewer answers than asked: the rest whole.
        assert_eq!(page_parts(&stale[..2], &[4, 4], |_| vec![1]), [1, u16::MAX]);
        // None taken: the journal is not asked.
        assert_eq!(page_parts(&stale[..1], &[0], |_| unreachable!()), [u16::MAX]);
    }

    #[test]
    fn a_change_outside_the_parts_is_found() {
        let lo = 3 * PAGE;
        let held = vec![7u8; PAGE];
        let mut whole = held.clone();
        let ranges = part_ranges(lo, PAGE, 0b110);
        assert!(!changed_outside(lo, &whole, &held, &ranges));
        whole[KERNEL_PAGE + 5] = 1;
        whole[3 * KERNEL_PAGE - 1] = 1;
        assert!(!changed_outside(lo, &whole, &held, &ranges), "inside the parts");
        whole[3 * KERNEL_PAGE] = 1;
        assert!(changed_outside(lo, &whole, &held, &ranges), "the first byte past them");
    }

    /// A page merged in its written parts leaves the CPU's side of a copy
    /// in the card's memory as the whole page's merge does, and its runs
    /// cover the same bytes; a budget that runs out after the first piece
    /// keeps that piece's runs and says the page was not done whole.
    #[test]
    fn a_page_read_in_its_written_parts_merges_as_the_whole_page() {
        use windows_sys::Win32::System::Memory as mem;
        let copy = |title: usize, len: usize| -> Option<Shadow> {
            let (buffer, data) = crate::host::host()?.shared_buffer(len as u64)?;
            let mut shadow = Shadow::new(buffer.clone(), data, 0, title as u64, len as u64);
            shadow.card = Some(Card {
                staging: Some(buffer),
                plain: None,
                before: Mutex::default(),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                next: Mutex::default(),
                touched: Default::default(),
                me: Default::default(),
                size: len as u64,
                offset: 0,
            });
            Some(shadow)
        };
        const LEN: usize = 3 * PAGE;
        // SAFETY: plain allocations of our own.
        let title = unsafe { mem::VirtualAlloc(std::ptr::null(), LEN, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) } as usize;
        let (Some(a), Some(b)) = (copy(title, LEN), copy(title, LEN)) else {
            return; // no host GPU
        };
        // SAFETY: committed, `LEN` bytes; the mappings likewise.
        let bytes = |at: usize| unsafe { std::slice::from_raw_parts_mut(at as *mut u8, LEN) };
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for round in 0..64u64 {
            for x in bytes(title).iter_mut() {
                *x = next() as u8;
            }
            let side = bytes(title).to_vec();
            bytes(a.data as usize).copy_from_slice(&side);
            bytes(b.data as usize).copy_from_slice(&side);
            let written = (next() as u16) | 1 << (round % 16);
            for k in (0..16).filter(|k| written >> k & 1 != 0) {
                let part = PAGE + k * KERNEL_PAGE;
                match next() % 4 {
                    0 => {}
                    1 => bytes(title)[part + next() as usize % KERNEL_PAGE] ^= 0x5a,
                    2 => bytes(title)[part + 64..part + 640].iter_mut().for_each(|x| *x = x.wrapping_add(1)),
                    _ => bytes(title)[part..part + KERNEL_PAGE].iter_mut().for_each(|x| *x = !*x),
                }
            }
            let (lo, n) = match round % 3 {
                0 => (title + PAGE, PAGE),
                1 => (title + PAGE + 100, PAGE - 200),
                _ => (title + PAGE + 3 * KERNEL_PAGE + 8, 5 * KERNEL_PAGE),
            };
            let left = std::sync::atomic::AtomicI64::new(i64::MAX / 2);
            // SAFETY: the CPU's sides hold the copies; nothing else writes them.
            let whole = unsafe { a.merge_page_under_writes(lo, n, a.data, &left) }.unwrap().unwrap();
            let (parts, done, over) = unsafe { b.merge_parts_under_writes(lo, n, b.data, &left, written) };
            assert!(done && !over, "round {round}");
            assert_eq!(bytes(a.data as usize), bytes(b.data as usize), "round {round}");
            let cover = |runs: &[(usize, usize)]| {
                let mut m = vec![false; n];
                runs.iter().for_each(|&(r, len)| m[r..r + len].iter_mut().for_each(|x| *x = true));
                m
            };
            let changed: Vec<bool> = (0..n).map(|i| bytes(title)[lo - title + i] != side[lo - title + i]).collect();
            let (cw, cp) = (cover(&whole), cover(&parts.unwrap()));
            assert!((0..n).all(|i| !changed[i] || (cw[i] && cp[i])), "round {round}: a changed byte left out");
        }
        // A budget of no copies of their own: a piece with changes is not
        // put in, and the page is not done whole.
        for x in bytes(title).iter_mut() {
            *x = 0;
        }
        bytes(b.data as usize).fill(0);
        bytes(title)[PAGE + 9 * KERNEL_PAGE..PAGE + 10 * KERNEL_PAGE].fill(0xee);
        let left = std::sync::atomic::AtomicI64::new(0);
        // SAFETY: as above.
        let (_, done, over) = unsafe { b.merge_parts_under_writes(title + PAGE, PAGE, b.data, &left, 1 << 9) };
        if !crate::host::words_under() {
            assert!(!done && over);
            assert!(bytes(b.data as usize).iter().all(|&x| x == 0), "nothing left behind");
        }
    }
}

#[cfg(test)]
mod stale_tests {
    use super::*;

    #[test]
    fn pages_never_taken_are_stale_written_or_not() {
        let base = 0x100;
        let copied = [5, 0, 5, 5];
        let at = |page: usize| page * PAGE;
        // Page 0x101 was never taken; page 0x102 was written after it was
        // taken, page 0x103 before.
        let written = [(0x102, 6), (0x103, 4)];
        assert_eq!(stale_pages_in(base, &copied, at(0x100), at(0x104), &written), [0x101, 0x102]);
        // Part of a page counts as the page; pages outside the copy do not.
        assert_eq!(stale_pages_in(base, &copied, at(0x101) + 8, at(0x101) + 16, &[]), [0x101]);
        assert!(stale_pages_in(base, &copied, at(0x104), at(0x106), &[(0x104, 9)]).is_empty());
    }
}

/// Copies of windows outside buffers let go since the start, and their
/// bytes.
static LET_GO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For the memory line: the windows let go since the start and their
/// bytes, and of the bytes of the windows alive, how many lie between the
/// lowest and the highest address ever asked for in each.
#[cfg(feature = "diagnostics")]
pub(crate) fn windows() -> [u64; 3] {
    let asked: u64 = {
        let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        loose
            .values()
            .map(|s| {
                let low = s.asked[0].load(Ordering::Relaxed);
                let high = s.asked[1].load(Ordering::Relaxed);
                high.saturating_sub(low)
            })
            .sum()
    };
    [LET_GO[0].load(Ordering::Relaxed), LET_GO[1].load(Ordering::Relaxed), asked]
}

/// For the memory line, of the windows alive: the bytes of their pages
/// ever copied from title memory (the rest of each window is memory the
/// host zeroed and nothing read: what a window made no bigger than what is
/// read would not hold); the windows a descriptor slot shows and their
/// bytes (they stay until the title writes the slot again); the windows a
/// list or a pass over the heap holds and their bytes; the windows asked
/// for without a length (root views, which keep the 4 MiB grid) and their
/// bytes; and the window grid in bytes ([`window`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn window_use() -> [u64; 8] {
    let mut out = [0u64; 8];
    let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    for s in loose.values() {
        let copied = s.copied.lock().unwrap_or_else(|e| e.into_inner());
        let pages = copied.pages.iter().filter(|&&at| at != 0).count() as u64;
        out[0] += (pages * PAGE as u64).min(s.len);
        if crate::host::references(&s.buffer) > 1 {
            out[1] += 1;
            out[2] += s.len;
        }
        if Arc::strong_count(s) > 1 {
            out[3] += 1;
            out[4] += s.len;
        }
        if s.unsized_asks.load(Ordering::Relaxed) > 0 {
            out[5] += 1;
            out[6] += s.len;
        }
    }
    out[7] = window();
    out
}

/// Optional byte cap for loose title-window copies, in MiB. Unset or `0`
/// keeps today's sweep. A positive value caps the copies only in the Watch
/// and High RAM bands; Calm is unchanged.
fn window_budget() -> Option<u64> {
    static MB: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MB.get_or_init(|| {
        std::env::var("VICTORY_WINDOW_BUDGET_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&v| v > 0)
            .map(|v| v.saturating_mul(1 << 20))
    })
}

/// Oldest eligible copies to remove until their unique bytes fit `keep`.
/// Entries are `(last-used moment, bytes, unique copy identity)`, already
/// sorted oldest first; one copy standing under several keys counts once.
fn window_victims(entries: &[(u64, u64, usize)], keep: u64) -> Vec<usize> {
    let mut left = 0u64;
    let mut seen = std::collections::HashSet::new();
    for &(_, bytes, id) in entries {
        if seen.insert(id) {
            left = left.saturating_add(bytes);
        }
    }
    let mut out = Vec::new();
    for (i, &(_, bytes, id)) in entries.iter().enumerate() {
        if left <= keep {
            break;
        }
        if seen.remove(&id) {
            left = left.saturating_sub(bytes);
            out.push(i);
        }
    }
    out
}

/// Kept between sweeps so one sample near a watermark does not toggle the
/// policy on the next submission.
static WINDOW_BAND: std::sync::Mutex<crate::host::RamBand> =
    std::sync::Mutex::new(crate::host::RamBand::Calm);

/// Lets go of the copies of windows outside buffers that nothing names any
/// more. They were never freed, and the world's streaming keeps asking for
/// new ones: 648 windows (2.8 GB) when the cutscene began, 974 (4.3 GB)
/// eight minutes later (run 24). A window goes when
/// - only the table of windows holds its copy: no list not yet reset reads
///   or writes it, no pass over the heap keeps its range, no submission is
///   comparing it;
/// - only the copy holds its host buffer: no descriptor slot views it (a
///   slot keeps the buffer it views, `HostHeap::kept`), so no draw can read
///   it through a slot made earlier;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// The next read of that memory makes a new copy and copies the window
/// again. Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    const IDLE_FRAMES: u64 = 4;
    let budget = window_budget();
    let mut idle_ms = crate::host::ram_idle_ms(crate::host::available_ram()); // From ReTerryDavis/ReVIctory e997ca9ce
    let mut keep = u64::MAX;
    if let Some(bytes) = budget
        && let Some((working, private, free, commit, total, limit)) = crate::host::ram_sample()
    {
        let mut band = WINDOW_BAND.lock().unwrap_or_else(|e| e.into_inner());
        *band = crate::host::ram_band(*band, working, private, free, commit, total, limit);
        match *band {
            crate::host::RamBand::Calm => {}
            crate::host::RamBand::Watch => {
                idle_ms = idle_ms.min(10_000);
                keep = bytes;
            }
            crate::host::RamBand::High => {
                idle_ms = idle_ms.min(2_000);
                keep = bytes / 2;
            }
        }
    }
    // From vix0e0e/VIctory-LITE e66dcc254 (`VICTORY_WINDOW_IDLE_MS`, the 70 %
    // shared eviction).
    idle_ms = window_idle_cap(idle_ms, window_idle_ms_set(), shared_fast() && shared_full(70));
    let gone: Vec<Arc<Shadow>> = {
        // Held from the look to the removal: `loose` hands a copy out
        // under the same lock, so none is handed out in between.
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        let _hold = loose_made::Hold::new(loose_made::Site::Sweep);
        if map.is_empty() {
            return;
        }
        // From ReTerryDavis/ReVIctory a64e9586c (`VICTORY_WINDOW_IDLE_S`).
        let idle_ms = window_idle_ms(idle_ms, map.values().map(|s| s.len).sum(), window_idle_s());
        let mut eligible: Vec<(u64, (u64, u64), usize, u64)> = map
            .iter()
            .filter(|(_, s)| {
                Arc::strong_count(s) == 1
                    && crate::host::long_ago(s.used.load(Ordering::Relaxed), idle_ms, IDLE_FRAMES)
                    && crate::host::references(&s.buffer) == 1
            })
            .map(|(&key, s)| {
                (s.used.load(Ordering::Relaxed), key, Arc::as_ptr(s) as usize, s.len)
            })
            .collect();
        eligible.sort_unstable_by_key(|&(used, _, _, _)| used);
        let victims = if keep == u64::MAX {
            (0..eligible.len()).collect()
        } else {
            let entries: Vec<(u64, u64, usize)> = eligible
                .iter()
                .map(|&(used, _, id, len)| (used, len, id))
                .collect();
            window_victims(&entries, keep)
        };
        if !victims.is_empty() {
            LOOSE_CHANGED.fetch_add(1, Ordering::SeqCst);
        }
        victims.into_iter().filter_map(|i| map.remove(&eligible[i].1)).collect()
    };
    if !gone.is_empty() {
        let (went, bytes) = (gone.len(), gone.iter().map(|s| s.len).sum::<u64>());
        crate::host::trail(|| {
            format!("sweep: {went} host copies of windows of title memory let go ({} KiB), held by no list and no slot", bytes >> 10)
        });
    }
    for shadow in gone {
        LET_GO[0].fetch_add(1, Ordering::Relaxed);
        LET_GO[1].fetch_add(shadow.len, Ordering::Relaxed);
        unpin_idle::freed(&shadow);
        // Nothing runs now and nothing names it: freed at once unless a
        // submission is running after all.
        crate::host::retire(shadow);
    }
}

/// Whether host copies of title buffers that nothing holds and nothing used
/// for a while are let go (`VICTORY_COPY_IDLE_S=<seconds>`; off by default,
/// unset or 0: kept while the title's buffer lives, as before). Read once.
///
/// Why: on a PC of 16 GB the title's walk ran with 0.7-1.0 GB of memory
/// free at the end (run t38-base-2), the process's working set at 9.7 GB.
/// A copy of a big title buffer is a whole second copy of its memory: a
/// plain CPU side ([`plain_sides`], 2.2 GB of them in run g-reuse) beside
/// the card side (card memory, which was 12.5 of 14.6 GB in use), or a
/// shared buffer for a small one (the memory Windows shares with the card).
/// Copies of buffers the world streamed in once stay for as long as the
/// title keeps the buffer, read or not. A copy whose pages Windows trimmed
/// costs a soft fault per page when it is read again, and refreshes under
/// trimming ran at 1.5-2 GB/s a thread against 6-11 GB/s resident (offline,
/// `membench`: 4 threads copying trimmed pages 1.54 GB/s each, resident
/// 6.4): less of our own memory leaves more of the hot set in place.
///
/// What goes, at the once-a-second sweep ([`let_go_unused_copies`]): a title
/// buffer's copy that
/// - only [`BUFFERS`] holds (no list not yet reset, no descriptor slot, no
///   pass, no snapshot), and whose host buffers only it holds (no slot views
///   them: `HostHeap::kept`);
/// - nothing asked for ([`lookup`]) or refreshed for the seconds set and 4
///   frames;
/// - shaders were never declared to write, nothing lands into, no flight
///   has ranges of, the card owns no block of (`crate::gpu_owned`), and that
///   is a copy (not title memory in place, not a window, not by address).
///
/// Exact: the next ask makes a new copy through the same path as the first
/// time ([`make_copy`]), and a new copy knows none of its pages, so its
/// first refresh takes every range asked for whole from title memory and
/// sends it whole to the card (`Shadow::take`'s `known`). Nothing is
/// compared against a side that went. Shader-written copies stay: a write
/// outside the declared ranges would be lost with them.
///
/// At most `VICTORY_COPY_IDLE_MB` (256 unless set) of title memory's
/// copies go a sweep, the longest unused first: each frees its card buffer
/// and side on the submitting thread. `VICTORY_COPY_IDLE_DRY=1` only
/// counts what would go. Its line, at each frame-rate line: "host copies
/// of title buffers let go idle".
fn copy_idle_ms() -> Option<u64> {
    static MS: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        let s = std::env::var("VICTORY_COPY_IDLE_S").ok().and_then(|v| v.trim().parse::<u64>().ok()).filter(|&s| s > 0)?;
        tracing::info!(
            "VICTORY_COPY_IDLE_S={s}: host copies of title buffers held by nothing and unused for {s} s are let go{}",
            if copy_idle_dry() { " (VICTORY_COPY_IDLE_DRY=1: only counted)" } else { "" }
        );
        Some(s.saturating_mul(1000))
    })
}

/// Whether [`copy_idle_ms`] is set.
fn copy_idle_on() -> bool {
    copy_idle_ms().is_some()
}

/// `VICTORY_COPY_IDLE_DRY=1`: idle copies are counted, none let go.
fn copy_idle_dry() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_COPY_IDLE_DRY"))
}

/// `VICTORY_COPY_IDLE_MB`: the most bytes of title memory whose copies go a
/// sweep (256 MB unless set; at least one copy goes).
fn copy_idle_cap() -> u64 {
    static MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MB.get_or_init(|| std::env::var("VICTORY_COPY_IDLE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(256)) << 20
}

/// Frames a copy must also have been unused for.
const COPY_IDLE_FRAMES: u64 = 4;

/// Since the last line: copies let go idle, their title bytes, plain CPU
/// side bytes, card side bytes, shared buffer bytes; copies made again for
/// a buffer whose copy went, their title bytes.
static IDLE_GONE: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// At the last sweep: idle copies nothing holds (count, title bytes, plain
/// side bytes, card bytes, shared bytes); idle copies a list or slot holds
/// (count, title bytes, plain side bytes, card bytes); idle copies kept for
/// what they are (shader-written, landing, in flight, ...: count, bytes).
static IDLE_SEEN: Mutex<[u64; 11]> = Mutex::new([0; 11]);

/// What an idle copy is to the sweep.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Idle {
    /// Used lately.
    Busy,
    /// Never to be let go idle (see [`copy_idle_ms`]).
    Kept,
    /// Held by a list, a slot or a pass.
    Held,
    /// May go.
    Free,
}

impl Shadow {
    /// Notes that it was asked for now ([`copy_idle_ms`]).
    fn note_used(&self) {
        let now = crate::host::moment();
        if self.used.load(Ordering::Relaxed) != now {
            self.used.store(now, Ordering::Relaxed);
        }
    }

    /// Its memory beside title memory: plain CPU side, card side, shared
    /// buffer (the CPU side the card reads, or the copy itself).
    fn footprint(&self) -> [u64; 3] {
        match &self.card {
            Some(card) => [card.plain.as_ref().map_or(0, |p| p.size as u64), card.size, card.staging.as_ref().map_or(0, |_| card.size)],
            None => [0, 0, self.width()],
        }
    }

    /// What it is to the sweep of idle copies, unused for `idle_ms`.
    /// `holders`: the holds expected beyond the caller's (1: [`BUFFERS`]'
    /// alone).
    fn idle(self: &Arc<Self>, idle_ms: u64, holders: usize) -> Idle {
        if !crate::host::long_ago(self.used.load(Ordering::Relaxed), idle_ms, COPY_IDLE_FRAMES) {
            return Idle::Busy;
        }
        if self.place.is_some()
            || self.window
            || self.mapped
            || self.by_address_card
            || self.written.load(Ordering::Relaxed)
            || self.has_pending.load(Ordering::Acquire)
            || self.landing.load(Ordering::Acquire)
            || self.has_owned()
            || self.kept.lock().unwrap_or_else(|e| e.into_inner()).1
        {
            return Idle::Kept;
        }
        if Arc::strong_count(self) > holders
            || crate::host::references(&self.buffer) != 1
            || self.card.as_ref().and_then(|c| c.staging.as_ref()).is_some_and(|s| crate::host::references(s) != 1)
        {
            return Idle::Held;
        }
        Idle::Free
    }
}

/// A copy was made for `entry`: counted as made again if its last one went
/// idle ([`let_go_unused_copies`]).
fn idle_made_again(entry: &mut Entry, made: &Shadow) {
    if std::mem::take(&mut entry.idle_gone) {
        IDLE_GONE[5].fetch_add(1, Ordering::Relaxed);
        IDLE_GONE[6].fetch_add(made.len, Ordering::Relaxed);
    }
}

/// With [`copy_idle_ms`]: counts the idle copies of title buffers and lets
/// go of those nothing holds (see there). Called by the once-a-second sweep
/// before a submission starts, by the thread that submits.
pub(crate) fn let_go_unused_copies() {
    if let Some(idle_ms) = copy_idle_ms() {
        let seen = sweep_unused(idle_ms, copy_idle_dry(), copy_idle_cap(), ..);
        *IDLE_SEEN.lock().unwrap_or_else(|e| e.into_inner()) = seen;
    }
}

/// [`let_go_unused_copies`] over the title buffers starting in `starts`:
/// copies unused for `idle_ms` (and [`COPY_IDLE_FRAMES`]) that nothing holds
/// go, at most `cap` bytes of title memory of them, none if `dry`. What it
/// saw idle, as [`IDLE_SEEN`].
fn sweep_unused(idle_ms: u64, dry: bool, cap: u64, starts: impl std::ops::RangeBounds<u64>) -> [u64; 11] {
    // Looked at under the shared lock: recording threads go on reading.
    let mut seen = [0u64; 11];
    let mut free: Vec<(u64, (u64, usize), usize, u64)> = Vec::new();
    for (&key, entry) in buffers_read().iter().filter(|(k, _)| starts.contains(&k.0)) {
        let Some(shadow) = &entry.shadow else { continue };
        // The map's hold and this loop's borrow (no clone: one hold).
        match shadow.idle(idle_ms, 1) {
            Idle::Busy => {}
            Idle::Kept => {
                seen[9] += 1;
                seen[10] += shadow.len;
            }
            Idle::Held => {
                let [plain, card, _] = shadow.footprint();
                seen[5] += 1;
                seen[6] += shadow.len;
                seen[7] += plain;
                seen[8] += card;
            }
            Idle::Free => {
                let [plain, card, shared] = shadow.footprint();
                seen[0] += 1;
                seen[1] += shadow.len;
                seen[2] += plain;
                seen[3] += card;
                seen[4] += shared;
                free.push((shadow.used.load(Ordering::Relaxed), key, Arc::as_ptr(shadow) as usize, shadow.len));
            }
        }
    }
    if free.is_empty() || dry {
        return seen;
    }
    free.sort_unstable_by_key(|f| f.0);
    let mut gone: Vec<Arc<Shadow>> = Vec::new();
    {
        // Taken to change: threads' remembered answers ([`FOUND`]) are of
        // before, and one that took a copy out of them meanwhile holds it
        // now (seen below) or will not hand it out ([`found`]).
        let mut map = buffers();
        let mut bytes = 0u64;
        for (_, key, at, len) in free {
            if !gone.is_empty() && bytes + len > cap {
                break;
            }
            let Some(entry) = map.get_mut(&key) else { continue };
            let same = entry.shadow.as_ref().is_some_and(|s| Arc::as_ptr(s) as usize == at);
            // Looked at again under the lock: nobody can take it out of the
            // map now, so held by the map alone it stays so.
            if !same || entry.shadow.as_ref().is_some_and(|s| s.idle(idle_ms, 1) != Idle::Free) {
                continue;
            }
            if let Some(shadow) = entry.shadow.take() {
                entry.idle_gone = true;
                bytes += len;
                gone.push(shadow);
            }
        }
    }
    for shadow in gone {
        let [plain, card, shared] = shadow.footprint();
        IDLE_GONE[0].fetch_add(1, Ordering::Relaxed);
        IDLE_GONE[1].fetch_add(shadow.len, Ordering::Relaxed);
        IDLE_GONE[2].fetch_add(plain, Ordering::Relaxed);
        IDLE_GONE[3].fetch_add(card, Ordering::Relaxed);
        IDLE_GONE[4].fetch_add(shared, Ordering::Relaxed);
        crate::host::retire(shadow);
    }
    seen
}

/// The line of [`copy_idle_ms`], over `frames` frames: what went since the
/// last line and was made again, what the last sweep saw idle, the plain
/// CPU sides alive, and the process's page faults per frame.
pub(crate) fn copy_idle_line(frames: f64) {
    let Some(idle_ms) = copy_idle_ms() else {
        return;
    };
    if frames <= 0.0 {
        return;
    }
    let g: Vec<u64> = IDLE_GONE.iter().map(|n| n.swap(0, Ordering::Relaxed)).collect();
    let s = *IDLE_SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let faults = {
        use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        static LAST: AtomicU64 = AtomicU64::new(u64::MAX);
        let mut c = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
        // SAFETY: our own process and a sized structure.
        let now = (unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) } != 0).then_some(u64::from(c.PageFaultCount));
        now.and_then(|n| {
            let last = LAST.swap(n, Ordering::Relaxed);
            (last != u64::MAX).then(|| n.wrapping_sub(last) as f64 / frames)
        })
    };
    let mb = |b: u64| b as f64 / 1048576.0;
    tracing::info!(
        "host copies of title buffers let go idle (VICTORY_COPY_IDLE_S={}{}): since the last line {} let go ({:.0} MB of title memory: \
         {:.0} MB plain CPU sides, {:.0} MB card sides, {:.0} MB shared buffers freed), {} made again ({:.0} MB); at the last sweep, idle: \
         {} held by nothing ({:.0} MB: plain sides {:.0}, card {:.0}, shared {:.0}), {} held by a list, slot or pass ({:.0} MB: plain sides \
         {:.0}, card {:.0}), {} kept (shader-written, landing, in flight; {:.0} MB); plain CPU sides alive {:.0} MB; the process's page \
         faults per frame {}",
        idle_ms / 1000,
        if copy_idle_dry() { ", dry: nothing let go" } else { "" },
        g[0],
        mb(g[1]),
        mb(g[2]),
        mb(g[3]),
        mb(g[4]),
        g[5],
        mb(g[6]),
        s[0],
        mb(s[1]),
        mb(s[2]),
        mb(s[3]),
        mb(s[4]),
        s[5],
        mb(s[6]),
        mb(s[7]),
        mb(s[8]),
        s[9],
        mb(s[10]),
        mb(PLAIN_BYTES.load(Ordering::Relaxed)),
        faults.map_or_else(|| "?".to_owned(), |f| format!("{f:.0}")),
    );
}

/// The most milliseconds a window stays unused before it goes
/// (`VICTORY_WINDOW_IDLE_MS`; unset or 0: by free memory alone, as before).
// From vix0e0e/VIctory-LITE e66dcc254
fn window_idle_ms_set() -> Option<u64> {
    static MS: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_WINDOW_IDLE_MS").ok().and_then(|v| v.trim().parse::<u64>().ok()).filter(|&ms| ms > 0)
    })
}

/// Whether windows unused for 2 s go while the memory shared with the card
/// is 70 % full or more (`VICTORY_WINDOW_SHARED_FAST`; unset: on with 20 GiB
/// of RAM or less). What Windows moves off a full card, upload buffers
/// and windows outside the card's room all live there, capped at half the
/// RAM; the RAM bands look at the process's own memory and the system's.
// From vix0e0e/VIctory-LITE e66dcc254
fn shared_fast() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::residency::on_small_host("VICTORY_WINDOW_SHARED_FAST"))
}

/// Whether the memory shared with the card is `percent` % of its budget or more.
fn shared_full(percent: u64) -> bool {
    crate::host::host_if_made()
        .and_then(|h| h.video_memory())
        .is_some_and(|[_, _, budget, used]| budget > 0 && u128::from(used) * 100 >= u128::from(budget) * u128::from(percent))
}

/// `idle_ms` capped by [`window_idle_ms_set`] and, with the shared memory
/// full, by 2 s.
fn window_idle_cap(idle_ms: u64, set: Option<u64>, shared_full: bool) -> u64 {
    let idle_ms = set.map_or(idle_ms, |ms| idle_ms.min(ms));
    if shared_full { idle_ms.min(2_000) } else { idle_ms }
}

/// With more than this many bytes of windows, those unused for
/// [`window_idle_s`] go.
pub(crate) const WINDOWS_MANY: u64 = 4 << 30;

/// How long a window must have been unused to go while there are more than
/// [`WINDOWS_MANY`] bytes of them, in seconds (`VICTORY_WINDOW_IDLE_S`; 0: by
/// free memory alone, as before). Unset: 60 with 20 GiB of RAM or less
/// ([`crate::residency::small_host_ram`]), else 0. Upstream, with 12 GB of
/// the PC's memory free, none of 1,815 windows (8,368 MB) went in four
/// minutes. (From ReTerryDavis/ReVIctory a64e9586c.)
pub(crate) fn window_idle_s() -> u64 {
    static S: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        std::env::var("VICTORY_WINDOW_IDLE_S")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(if crate::residency::small_host_ram() { 60 } else { 0 })
    })
}

/// The idle time of windows (ms) with `bytes` of them, by free memory
/// `by_ram` and [`window_idle_s`] `set`.
fn window_idle_ms(by_ram: u64, bytes: u64, set: u64) -> u64 {
    if set == 0 || bytes <= WINDOWS_MANY { by_ram } else { by_ram.min(set.saturating_mul(1000)) }
}

#[test]
fn windows_go_sooner_once_there_are_many() {
    // By free memory (five minutes with plenty of it) while they are few.
    assert_eq!(window_idle_ms(300_000, WINDOWS_MANY, 60), 300_000);
    // Many: after a minute, or sooner if memory is short.
    assert_eq!(window_idle_ms(300_000, WINDOWS_MANY + 1, 60), 60_000);
    assert_eq!(window_idle_ms(2_000, 8_368 << 20, 60), 2_000);
    // Off.
    assert_eq!(window_idle_ms(300_000, 8_368 << 20, 0), 300_000);
}

// From vix0e0e/VIctory-LITE e66dcc254
#[test]
fn windows_go_sooner_when_set_or_when_the_shared_memory_fills() {
    assert_eq!(window_idle_cap(300_000, None, false), 300_000);
    assert_eq!(window_idle_cap(300_000, Some(5_000), false), 5_000);
    assert_eq!(window_idle_cap(2_000, Some(5_000), false), 2_000);
    assert_eq!(window_idle_cap(10_000, None, true), 2_000);
    assert_eq!(window_idle_cap(1_000, Some(5_000), true), 1_000);
}

/// For the memory line: host copies alive and their bytes, of them the
/// windows of memory outside buffers and their bytes, and the snapshot
/// buffers kept for reuse and the bytes they reserve.
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 6] {
    let (windows, window_bytes) = {
        let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        // Each copy once: a window may stand under several keys.
        let mut seen = std::collections::HashSet::new();
        let bytes: u64 = loose
            .values()
            .filter(|s| seen.insert(Arc::as_ptr(s) as usize))
            .map(|s| s.len)
            .sum();
        (seen.len() as u64, bytes)
    };
    let (kept, kept_bytes) = {
        let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        (pool.len() as u64, pool.iter().map(|v| v.capacity() as u64).sum::<u64>())
    };
    [
        LIVE[0].load(Ordering::Relaxed),
        LIVE[1].load(Ordering::Relaxed),
        windows,
        window_bytes,
        kept,
        kept_bytes,
    ]
}

// SAFETY: D3D12 resources are free-threaded; `data` is a persistent mapping
// written only on the submitting thread.
unsafe impl Send for Shadow {}
// SAFETY: as above.
unsafe impl Sync for Shadow {}

impl Shadow {
    /// The host GPU address of a title address inside the buffer.
    pub(crate) fn gpu(&self, address: u64) -> u64 {
        self.gpu + (address - self.start)
    }

    /// The title memory the copy is of: its start and length.
    pub(crate) fn span(&self) -> (u64, u64) {
        (self.start, self.len)
    }

    /// The offset of a title address in the copy, if it lies in it.
    pub(crate) fn offset_in(&self, address: u64) -> Option<u64> {
        address.checked_sub(self.start).filter(|&at| at < self.len)
    }

    /// Bytes from a title address to the buffer's end.
    pub(crate) fn left(&self, address: u64) -> u64 {
        (self.start + self.len).saturating_sub(address)
    }

    /// Whether the memory behind the copy turned out not to be write-watched:
    /// every refresh then copies its whole range.
    pub(crate) fn unwatched(&self) -> bool {
        self.watched.load(Ordering::Relaxed) == NOT_WATCHED
    }

    /// Whether its memory is view memory it guards ([`crate::watch::guard_ahead`] takes it).
    // From readmet3xt-lab/foxhound dd8c48abb
    pub(crate) fn guarded_copy(&self) -> bool {
        self.watched.load(Ordering::Relaxed) == GUARDED
    }

    /// Whether a submission asks the kernel about the copy's ranges ahead:
    /// not of memory that is not watched, nor of view memory, which the
    /// kernel would refuse (and with it the ranges asked about together).
    pub(crate) fn asked_ahead(&self) -> bool {
        // The title's alias pool, the card's alone: nothing asked
        // (`VICTORY_ALIAS_POOL`, `crate::alias_pool`).
        if crate::alias_pool::any() && self.pool_held(crate::alias_pool::Ask::Ahead, self.start as usize, self.len as usize) {
            return false;
        }
        let watched = self.watched.load(Ordering::Relaxed);
        if crate::recomp_mem::mode() != 0 && self.recomp_synced(self.start as usize, (self.start + self.len) as usize, true) {
            crate::recomp_mem::ask_left();
            return false;
        }
        watched != NOT_WATCHED && (watched != GUARDED || !crate::watch::light())
    }

    /// The copy's own number (see the field).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// `VICTORY_ALIAS_POOL` ([`crate::alias_pool`]): whether the copy lies
    /// wholly in the title's alias pool, whose copies are the card's alone,
    /// for `ask` of `[address, address + len)` (counted).
    fn pool_held(&self, ask: crate::alias_pool::Ask, address: usize, len: usize) -> bool {
        crate::alias_pool::held(self.start as usize, self.len as usize, self.place.is_some(), ask, address, len)
    }

    /// [`Shadow::update`] of `[address, address + len)` for a copy wholly in
    /// the alias pool (`None` if it is not, or the switch is off): nothing
    /// from title memory but what we wrote there ourselves and the copy has
    /// not taken ([`crate::alias_pool::owed`]), around ranges shaders may be
    /// writing. The bytes copied.
    fn pool_refresh(&self, address: usize, len: usize) -> Option<usize> {
        if !self.pool_held(crate::alias_pool::Ask::Refresh, address, len) {
            return None;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), address.saturating_add(len).min(end));
        if from >= to {
            return Some(0);
        }
        let mut bytes = 0;
        for (a, b) in crate::alias_pool::owed(self.id, from, to, true) {
            for (x, y) in outside(a, b, self.pending_in(a, b)) {
                bytes += self.copy(x, y);
            }
        }
        crate::alias_pool::check(start, self.data.cast_const(), from, to);
        Some(bytes)
    }

    /// For a copy wholly in the alias pool (`None` if it is not, or the
    /// switch is off): whether [`Shadow::update`] of `[address, address +
    /// len)` would copy nothing (nothing we wrote there is owed to it).
    fn pool_same(&self, address: usize, len: usize) -> Option<bool> {
        if !self.pool_held(crate::alias_pool::Ask::Look, address, len) {
            return None;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), address.saturating_add(len).min(end));
        let same = crate::alias_pool::owed(self.id, from, to, false).is_empty();
        if same {
            // (`VICTORY_ALIAS_POOL_CHECK=1`: a refresh left out, compared.)
            crate::alias_pool::check(start, self.data.cast_const(), from, to);
        }
        Some(same)
    }

    /// For a copy wholly in the alias pool: whether a merge or settle under
    /// shader writes in `[address, address + len)` is left out (nothing we
    /// wrote there is owed to it: else it is made as before).
    fn pool_unmerged(&self, address: usize, len: usize) -> bool {
        if !crate::alias_pool::any() {
            return false;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), address.saturating_add(len).min(end));
        crate::alias_pool::owed(self.id, from, to, false).is_empty() && self.pool_held(crate::alias_pool::Ask::Merge, address, len)
    }

    /// Whether it has one side that the card reads while refreshes store into
    /// it: no side in the card's memory, and not title memory in place.
    pub(crate) fn one_sided(&self) -> bool {
        self.card.is_none() && self.place.is_none()
    }

    /// Before title memory `[from, to)` (inside the buffer) is stored into
    /// this copy with one side: where a flight of an earlier frame that the
    /// card has not run reads bytes of it, and they differ from what the copy
    /// holds, waits until the card has run the last such flight
    /// ([`crate::host::flightreads`]).
    fn hold_for_flight_reads(&self, from: usize, to: usize) {
        let hits = crate::host::flightreads::under(self.id, from, to);
        if hits.is_empty() {
            return;
        }
        // With `VICTORY_BAR_MIRROR`: a window in card memory the CPU maps that
        // no shader writes is compared in its mirror (`crate::bar_mirror`).
        if let Some(mirror) = self.mirrored() {
            let (last, bytes) = self.mirror_hold(mirror, hits);
            if last > 0 {
                crate::host::flightreads::hold(last, bytes);
            }
            return;
        }
        let start = self.start as usize;
        let (mut last, mut bytes) = (0, 0);
        // A window in card memory the CPU maps that no shader writes: its
        // bytes are known by the prints of what refreshes stored there
        // (`VICTORY_BAR_PRINTS`); only the parts they cannot answer are read.
        let hits = match self.printed() {
            Some(prints) => {
                let at = std::time::Instant::now();
                let mut rest = Vec::new();
                for (a, b, fence) in hits {
                    let level = crate::prints::level();
                    match self.judge_printed(prints, a - start, b - start) {
                        crate::prints::Verdict::Same => crate::prints::answered(b - a, true),
                        crate::prints::Verdict::Differs => {
                            crate::prints::answered(b - a, false);
                            last = last.max(fence);
                            bytes += b - a;
                        }
                        verdict => {
                            // An edge: only the pieces in the first and last
                            // line are in doubt; a line not known: all of it.
                            let doubt = if verdict == crate::prints::Verdict::Edge {
                                prints.edges(a - start, b - start).into_iter().map(|(x, y)| (x + start, y + start)).collect()
                            } else {
                                vec![(a, b)]
                            };
                            for (x, y) in doubt {
                                crate::prints::unanswered(y - x, level == 1);
                                if level == 1 {
                                    rest.push((x, y, fence));
                                } else {
                                    last = last.max(fence);
                                    bytes += y - x;
                                }
                            }
                        }
                    }
                }
                crate::prints::judged_since(at);
                rest
            }
            None => hits,
        };
        if hits.is_empty() {
            if last > 0 {
                crate::host::flightreads::hold(last, bytes);
            }
            return;
        }
        let looked = hits.iter().map(|h| h.1 - h.0).sum::<usize>();
        // Bytes compared at most in memory the CPU maps from the card (slow
        // to read); past that, a part read is taken as changed.
        let compare = !self.mapped || looked <= mapped_compared_most();
        let timed = (self.mapped && compare).then(std::time::Instant::now);
        let mut title = Vec::new();
        for (a, b, fence) in hits {
            let changed = !compare || {
                title.resize(b - a, 0);
                // (A part not there is copied as zeros: taken as changed.)
                !crate::host::read_into(a as *const u8, &mut title) || {
                    // SAFETY: inside the copy's mapping; only read.
                    let ours = unsafe { self.data.add(a - start).cast_const() };
                    if self.mapped && mapped_reads_streamed() {
                        // SAFETY: as above; the lines around the part lie in
                        // the mapping (`mapped_differs`).
                        unsafe { mapped_differs(ours, &title) }
                    } else {
                        // SAFETY: as above.
                        title[..] != *unsafe { std::slice::from_raw_parts(ours, b - a) }
                    }
                }
            };
            if changed {
                last = last.max(fence);
                bytes += b - a;
            }
        }
        if self.mapped {
            crate::host::flightreads::mapped_looked(compare, looked, timed);
        }
        if last > 0 {
            crate::host::flightreads::hold(last, bytes);
        }
    }

    /// The prints of this window (`crate::prints`), made now if need be: a
    /// window in card memory the CPU maps, with `VICTORY_BAR_PRINTS` on, that
    /// no shader was ever declared to write (shaders write such a window
    /// behind the CPU's back); `None` otherwise or if it is too big.
    fn printed(&self) -> Option<&crate::prints::Prints> {
        if !self.mapped || crate::prints::level() == 0 || self.written() || crate::bar_mirror::on() {
            return None;
        }
        self.prints.get_or_init(|| crate::prints::Prints::new(self.len as usize)).as_ref()
    }

    /// The mirror of this window (`crate::bar_mirror`), made now if need be: a
    /// window in card memory the CPU maps, with `VICTORY_BAR_MIRROR` on, that
    /// no shader was ever declared to write; `None` otherwise, or if it is
    /// too big or past the mirrors' bound.
    fn mirrored(&self) -> Option<&crate::bar_mirror::Mirror> {
        if !self.mapped || !crate::bar_mirror::on() || self.written() {
            return None;
        }
        self.mirror.get_or_init(|| crate::bar_mirror::Mirror::new(self.len as usize)).as_ref()
    }

    /// The mirror of this window if it has one already (and no shader was
    /// declared to write it since).
    fn mirror_now(&self) -> Option<&crate::bar_mirror::Mirror> {
        self.mirror.get().and_then(Option::as_ref).filter(|_| self.mapped && !self.written())
    }

    /// [`Shadow::hold_for_flight_reads`] of a window with a mirror: each part
    /// a flight reads compared with title memory in the mirror, the lines it
    /// does not know yet read from the window once (within the bytes
    /// [`mapped_compared_most`] allows a refresh; past them, a part is taken
    /// as changed, as before). The same answers as the compare that reads
    /// the window (`VICTORY_BAR_MIRROR=2` checks it). Returns the last
    /// flight to wait for and the bytes it changes.
    fn mirror_hold(&self, mirror: &crate::bar_mirror::Mirror, hits: Vec<(usize, usize, u64)>) -> (u64, usize) {
        let start = self.start as usize;
        let at = std::time::Instant::now();
        let (mut last, mut bytes) = (0, 0);
        let mut read = mapped_compared_most();
        let mut title = Vec::new();
        let check = crate::bar_mirror::level() == 2;
        for (a, b, fence) in hits {
            title.resize(b - a, 0);
            // (A part not there is copied as zeros: taken as changed.)
            let changed = !crate::host::read_into(a as *const u8, &mut title) || {
                let knew = check && mirror.knows(a - start, b - start);
                // SAFETY: the window's mapping, whole lines (a line lies in
                // one page); only read; stores into it go through the mirror.
                match unsafe { mirror.differs(self.data.cast_const(), a - start, b - start, &title, &mut read) } {
                    Some(differs) => {
                        if knew {
                            // SAFETY: as in `hold_for_flight_reads`.
                            let window = unsafe { mapped_differs(self.data.add(a - start).cast_const(), &title) };
                            crate::bar_mirror::checked(window == differs, start, a - start, b - start);
                        }
                        differs
                    }
                    None => {
                        crate::bar_mirror::old_way();
                        crate::host::flightreads::mapped_looked(false, b - a, None);
                        true
                    }
                }
            };
            if changed {
                last = last.max(fence);
                bytes += b - a;
            }
        }
        crate::bar_mirror::compared_since(at);
        (last, bytes)
    }

    /// What the prints say of the part `[from, to)` (offsets) of the window
    /// against title memory now: the lines around it read from title memory
    /// alone. A part of them not there reads as zeros, taken as changed as
    /// the old compare takes it.
    fn judge_printed(&self, prints: &crate::prints::Prints, from: usize, to: usize) -> crate::prints::Verdict {
        thread_local! {
            static LINES: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let (lo, hi) = prints.span(from, to);
        if lo >= hi {
            return crate::prints::Verdict::Unknown;
        }
        LINES.with_borrow_mut(|lines| {
            lines.resize(hi - lo, 0);
            if !crate::host::read_into((self.start as usize + lo) as *const u8, lines) {
                return crate::prints::Verdict::Differs;
            }
            prints.judge(from, to, lines)
        })
    }

    /// [`Shadow::copy`] of title memory `[from, to)` (inside the window) into
    /// a window with prints: read into memory of ours first, printed from
    /// there and stored from there, so that the prints are of the very bytes
    /// stored (title memory may change between two reads of it). In parts of
    /// a megabyte.
    fn copy_printed(&self, prints: &crate::prints::Prints, from: usize, to: usize) {
        const PART: usize = 1 << 20;
        thread_local! {
            static PART_READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let start = self.start as usize;
        // (Forgotten before the bytes go in, known again after.)
        prints.forget(from - start, to - start);
        PART_READ.with_borrow_mut(|part| {
            let mut at = from;
            while at < to {
                let n = PART.min(to - at);
                part.resize(n, 0);
                // (Pages not there read as zeros, as `copy_mapped` stores them.)
                crate::host::read_into(at as *const u8, part);
                self.side_stored(at - start, n);
                // SAFETY: inside the copy's mapping (`at + n` is within the
                // window); the window is written, not read.
                unsafe { std::ptr::copy_nonoverlapping(part.as_ptr(), self.data.add(at - start), n) };
                prints.record(at - start, part);
                at += n;
            }
        });
        crate::prints::recorded(to - from);
    }

    /// Whether it is a window of title memory outside buffers.
    pub(crate) fn is_window(&self) -> bool {
        self.window
    }

    /// Whether it is no copy but title memory in place (`crate::inplace`).
    pub(crate) fn in_place(&self) -> bool {
        self.place.is_some()
    }

    /// Offset of a title address from the buffer's start.
    pub(crate) fn offset(&self, address: u64) -> u64 {
        address - self.start + self.place.as_ref().map_or(0, |place| place.1)
    }

    /// Title memory `[start, start + len)` in place: `placed` is a buffer
    /// over it in a heap opened on it. Shaped as a copy so that everything
    /// that binds, views or keeps a copy works on it unchanged; what
    /// copies does nothing ([`Shadow::update`], [`Shadow::gpu_writes`]).
    fn placed(placed: crate::inplace::Placed, start: u64, len: u64, window: bool) -> Shadow {
        // Under the relay (`crate::inplace::big_relay_on`): writes declared.
        let relay_notes = crate::inplace::writes_noted(&placed.buffer);
        crate::host::name(&placed.buffer, || format!("title memory {start:#x}+{len:#x} in place"));
        let mut shadow = Shadow::new(placed.buffer, start as *mut u8, placed.gpu, start, len);
        // Not a copy: not counted with them, and nothing asks what the
        // title wrote there.
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(len, Ordering::Relaxed);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.window = window;
        shadow.place = Some((Some(placed.heap), placed.bias));
        shadow.place_view = placed.view;
        // Shared (`crate::port::share_for`): its pages are shown at another
        // address at least, what shaders write here is noted as for the
        // buffer whose heap it is in.
        shadow.place_shared = placed.shared;
        shadow.notes_writes = relay_notes || placed.shared || crate::port::writes_noted(start, len);
        shadow
    }

    /// The copy that answers a piece of a streamed buffer at the addresses `[start, start + len)`
    /// (`crate::pieces`): `offset` bytes into the card buffer `buffer`, its CPU side the piece's
    /// system copy at `system`. Shaped as title memory in place, so that everything that binds,
    /// views or keeps a copy works on it unchanged and what copies does nothing.
    pub(crate) fn piece_copy(buffer: &ID3D12Resource, offset: u64, start: u64, len: u64, system: usize) -> Arc<Shadow> {
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() } + offset;
        let mut shadow = Shadow::new(buffer.clone(), system as *mut u8, gpu, start, len);
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(len, Ordering::Relaxed);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.place = Some((None, offset));
        shadow.piece = true;
        Arc::new(shadow)
    }

    /// In place with writes noted ([`Shadow::notes_writes`]): shaders write
    /// `[address, address + len)`, declared as for a copy so that the
    /// submission's landing comes to [`Shadow::copy_back_done`]. A range
    /// not inside the buffer (not known, or past its end) is the whole
    /// buffer.
    fn declare_in_place(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        if len == 0 {
            return;
        }
        if address >= self.start && len <= self.left(address) {
            list.defer_gpu_write(self, address as usize, len as usize);
        } else {
            crate::port::noted_whole();
            list.defer_gpu_write(self, self.start as usize, self.len as usize);
        }
    }

    /// Brings `len` bytes at `address` up to date when `list` is submitted,
    /// and keeps the copy alive until the list is reset.
    pub(crate) fn refresh(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        let len = len.min(self.start + self.len - address);
        if copy_idle_on() {
            self.note_used();
        }
        if sides_prefault()
            && address >= self.start
            && let Some(plain) = self.card.as_ref().and_then(|c| c.plain.as_ref())
            && let Some((first, end)) = plain.take_untouched((address - self.start) as usize, len as usize)
        {
            prefault_send(self, first, end);
        }
        if crate::census::on() {
            crate::census::asked(self.census_kind(), address, len);
        }
        if crate::card_reads::on() {
            crate::card_reads::asked(self.read_place(), self.id, (self.start, self.len), self.window, len);
        }
        if crate::host::upcheck::on() {
            crate::host::upcheck::asked(self.id, address as usize, len as usize, false);
        }
        list.defer_refresh(self, address as usize, len as usize);
    }

    /// Where the card reads the host buffer from (`crate::card_reads`):
    /// title memory in place is the PC's; else its heap says.
    fn read_place(&self) -> u8 {
        *self.read_place.get_or_init(|| {
            if self.place.is_some() {
                return crate::card_reads::PC_IN_PLACE;
            }
            let mut heap = windows::Win32::Graphics::Direct3D12::D3D12_HEAP_PROPERTIES::default();
            // SAFETY: a live buffer; the out structure is ours. A reserved
            // buffer has no heap to tell (an error).
            let known = unsafe { self.buffer.GetHeapProperties(Some(&raw mut heap), None) }.is_ok();
            crate::card_reads::place_of(known.then_some((heap.Type.0, heap.MemoryPoolPreference.0)))
        })
    }

    /// The bytes of the host buffer.
    pub(crate) fn width(&self) -> u64 {
        // SAFETY: a live buffer.
        *self.width.get_or_init(|| unsafe { self.buffer.GetDesc() }.Width)
    }

    fn new(buffer: ID3D12Resource, data: *mut u8, gpu: u64, start: u64, len: u64) -> Shadow {
        let pages = (start + len).div_ceil(PAGE as u64) - start / PAGE as u64;
        LIVE[0].fetch_add(1, Ordering::Relaxed);
        LIVE[1].fetch_add(len, Ordering::Relaxed);
        // (Noted, and locked with `VICTORY_LOCK_SIDES`, if its CPU side was
        // just made for it: `crate::wset`.)
        crate::wset::side_made(data, len, start);
        Shadow {
            landings: Mutex::default(),
            landing: Default::default(),
            width: Default::default(),
            read_place: Default::default(),
            buffer,
            data,
            gpu,
            start,
            len,
            copied: Mutex::new(Copied {
                pages: vec![0; pages as usize],
                ranges: Default::default(),
                memo: vec![(0, 0, 0); if range_memo() && len > 4096 { MEMO_SLOTS } else { 0 }],
                cover: Default::default(),
                flying: Default::default(),
            }),
            marks: Marks::new(pages as usize),
            stamp: Default::default(),
            watched: AtomicU8::new(0),
            pending: Mutex::default(),
            has_pending: std::sync::atomic::AtomicBool::new(false),
            flights: Mutex::default(),
            before: Mutex::default(),
            merging: RwLock::default(),
            kept: Mutex::default(),
            used: AtomicU64::new(crate::host::moment()),
            asked: [AtomicU64::new(u64::MAX), AtomicU64::new(0)],
            unsized_asks: AtomicU64::new(0),
            written: Default::default(),
            id: {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                NEXT.fetch_add(1, Ordering::Relaxed)
            },
            card: None,
            window: false,
            changes_only: Default::default(),
            mapped: false,
            by_address_card: false,
            place: None,
            title_cannot_write: false,
            finals: Default::default(),
            notes_writes: false,
            place_shared: false,
            place_view: None,
            volume: std::sync::OnceLock::new(),
            prints: std::sync::OnceLock::new(),
            mirror: std::sync::OnceLock::new(),
            owned_blocks: std::sync::atomic::AtomicUsize::new(0),
            piece: false,
        }
    }

    /// Its counters for `crate::volume`, made the first time.
    fn volume(&self) -> &Arc<crate::volume::Entry> {
        self.volume.get_or_init(|| {
            crate::volume::register(crate::volume::Desc {
                id: self.id,
                start: self.start,
                len: self.len,
                kind: self.census_kind(),
                class: class_at(self.start),
                default_heap: self.title_cannot_write,
            })
        })
    }

    /// `crate::volume`: draws use it as `bits` say (vertex, index, ...).
    pub(crate) fn used_as(&self, bits: u32) {
        if crate::volume::on() {
            self.volume().used(bits);
        }
    }

    /// `crate::volume`: a landing looked at `fetched` bytes of the copy the
    /// card wrote and put `written` of them into title memory.
    fn volume_landed(&self, fetched: usize, written: usize) {
        if crate::volume::on() {
            self.volume().landed(fetched as u64, written as u64);
        }
    }

    /// `crate::volume`: of what a landing looked at, `blocks` blocks of 32
    /// bytes were new to the copy's CPU side.
    fn volume_new(&self, blocks: u64) {
        if crate::volume::on() {
            self.volume().new_to_copy(blocks * 32);
        }
    }

    /// `crate::volume`: a refresh is about to copy `runs` (title addresses,
    /// whether the copy held them); `unwatched`: memory nobody watches.
    /// Who wrote each byte is split here (the landings' page notes are
    /// taken by the copy), and on its turn a few chunks are kept as the
    /// copy holds them now, to compare after ([`crate::volume::Probe::done`]).
    fn volume_before(&self, runs: &[(usize, usize, bool)], unwatched: bool) -> Option<crate::volume::Probe> {
        use crate::volume::{FIRST, GUARD, LANDED, UNWATCHED, WATCH};
        if !crate::volume::on() || self.place.is_some() {
            return None;
        }
        let entry = self.volume();
        if self.written.load(Ordering::Relaxed) {
            entry.used(crate::volume::WRITTEN);
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let writer = if unwatched {
            UNWATCHED
        } else if self.guarded_copy() {
            GUARD
        } else {
            WATCH
        };
        let mut split = [0u64; 5];
        let bits = self.landing.load(Ordering::Acquire).then(|| self.landings.lock().unwrap_or_else(|e| e.into_inner()));
        let first = start / KERNEL_PAGE;
        for &(from, to, known) in runs {
            let n = to.saturating_sub(from) as u64;
            if !known && !unwatched {
                split[FIRST] += n;
                continue;
            }
            let mut landed = 0;
            if let Some(bits) = &bits {
                let mut at = from;
                while at < to {
                    let next = ((at / KERNEL_PAGE + 1) * KERNEL_PAGE).min(to);
                    let page = at / KERNEL_PAGE - first;
                    if bits.get(page / 64).is_some_and(|word| word >> (page % 64) & 1 != 0) {
                        landed += (next - at) as u64;
                    }
                    at = next;
                }
            }
            split[LANDED] += landed;
            split[writer] += n - landed;
        }
        drop(bits);
        // (A window in card memory the CPU maps is read over the bus: not
        // compared.)
        let chunks = if !self.mapped && entry.turn() {
            let spans: Vec<(usize, usize)> = runs.iter().map(|r| (r.0.max(start), r.1.min(end))).filter(|r| r.0 < r.1).collect();
            crate::volume::chunks_of(&spans)
                .into_iter()
                // SAFETY: inside the copy's mapping (cut to the buffer above); only read.
                .map(|(at, n)| (at, unsafe { std::slice::from_raw_parts(self.data.add(at - start), n) }.to_vec()))
                .collect()
        } else {
            Vec::new()
        };
        Some(crate::volume::Probe { entry: entry.clone(), split, chunks })
    }

    /// `crate::volume`: the refresh [`Shadow::volume_before`] saw is done.
    fn volume_after(&self, probe: Option<crate::volume::Probe>, actual: Option<usize>, ranges: usize) {
        if let Some(probe) = probe {
            let start = self.start as usize;
            // SAFETY: the chunks lie inside the copy's mapping; only read.
            probe.done(actual.map(|n| n as u64), ranges, |at, n| unsafe { std::slice::from_raw_parts(self.data.add(at - start), n) });
        }
    }

    /// `[address, address + len)` cut to the buffer, as offsets in the copy.
    fn inside(&self, address: usize, len: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let from = address.clamp(start, end);
        (from - start, (address + len).clamp(from, end) - start)
    }

    /// Shaders of `list` may write `[address, address + len)` of the copy
    /// (unordered access): after the list's submission has run, the range
    /// is copied back into title memory, where the title reads it; until
    /// then no refresh copies title memory over it. Call after the
    /// [`Shadow::refresh`] that gives the shaders the title's data.
    ///
    /// shortcut: what shaders wrote is found by keeping the range's bytes
    /// before the submission (a copy per declared range and submission);
    /// a GPU-side dirty mask would save that if big ranges make it slow.
    pub(crate) fn gpu_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        // (For indirect batches that stay open past shaders whose stores are
        // all declared, `VICTORY_INDIRECT_BATCH=4`: the list keeps every range
        // declared, whatever is done about copying it back, in place or not.)
        if crate::draw::batch_spans() {
            list.shaders_write(address, len);
        }
        // A piece (`crate::pieces`): the card's from now on, nothing copied back.
        if self.piece {
            crate::pieces::gpu_written(address, len);
            return;
        }
        // In place the shaders write title memory itself: no snapshot, no
        // compare, nothing to copy back, and no wait on its account.
        // shortcut: another host copy of the same bytes (a title buffer
        // inside this one with a copy of its own, a texture in it) is not
        // told: the card's writes are not seen by write watching.
        if self.place.is_some() {
            if self.notes_writes {
                self.declare_in_place(list, address, len);
            }
            return;
        }
        self.written.store(true, Ordering::Relaxed);
        let len = len.min(self.left(address));
        // `VICTORY_RECOMP_READBACK`: memory the title's CPU does not read
        // back, as its allocator said (`crate::recomp_mem`): what shaders
        // write there stays on the card.
        if crate::recomp_mem::mode() != 0 && self.recomp_leaves(list, address, len) {
            return;
        }
        // `VICTORY_UNIFIED_BACK`: the memory class of each piece decides
        // (From trustno1-coder/VIctory-NVIDIA c4a7a7be4e, 44c473be93).
        if unified_back().is_some() {
            // What the write-combined size rule leaves on the card: its
            // write-combined pieces stay there even in a kept class.
            let floor = crate::wc::no_back() && len >= crate::wc::min_range();
            let wc_left = floor
                && match wc_pieces() {
                    2 => true,
                    p => {
                        (self.card.is_some() || wc_no_back_pc() && !self.mapped)
                            && (p == 1 || crate::wc::is_write_combined(address, len))
                    }
                };
            let pieces = unified_pieces(address, len, false, wc_left, Some(self));
            // Some left: what the title writes in the copy's pages goes up
            // as the dwords it changed, as for the write-combined rule.
            if pieces.iter().map(|&(a, b)| b - a).sum::<u64>() < len && crate::wc::dwords() {
                self.keep_stores();
            }
            for (a, b) in pieces {
                if crate::host::upcheck::on() {
                    crate::host::upcheck::asked(self.id, a as usize, (b - a) as usize, true);
                }
                list.defer_gpu_write(self, a as usize, (b - a) as usize);
            }
            return;
        }
        // Write-combined title memory, which the title's CPU is not meant to
        // read: what shaders write there stays on the card
        // (`VICTORY_WC_NO_BACK`, `wc.rs`; with `VICTORY_WC_NO_BACK_PC=1` in a
        // copy in the PC's memory too, from 44c473be93).
        if (self.card.is_some() || wc_no_back_pc() && !self.mapped) && crate::wc::leave(address, len, self.window) {
            // What the title writes in the copy's pages goes up as the
            // dwords it changed: a whole page would take back what shaders
            // wrote beside them (`VICTORY_WC_NO_BACK=2`: whole pages).
            if crate::wc::dwords() {
                self.keep_stores();
            }
            if unified_stats() {
                unified_pieces(address, len, true, false, None);
            }
            return;
        }
        // The write-combined part of a mixed copy (`VICTORY_WC_SUBRANGE_NO_BACK`).
        if let Some(kept) = self.wc_subrange_cut(address, len) {
            for (a, b) in kept {
                if crate::host::upcheck::on() {
                    crate::host::upcheck::asked(self.id, a as usize, (b - a) as usize, true);
                }
                list.defer_gpu_write(self, a as usize, (b - a) as usize);
            }
            return;
        }
        if unified_stats() {
            unified_pieces(address, len, false, false, None);
        }
        if crate::host::upcheck::on() {
            crate::host::upcheck::asked(self.id, address as usize, len as usize, true);
        }
        list.defer_gpu_write(self, address as usize, len as usize);
    }

    /// With [`crate::wc::subrange_no_back`]: `[address, address + len)`
    /// without its write-combined stretches of [`crate::wc::min_range`]
    /// bytes or more, when the copy mixes write-combined and other memory
    /// (`None`: the rule leaves all of it as it was). What is left out stays
    /// on the card; the copy then sends up only the dwords the title changes
    /// (as for [`crate::wc::leave`]), so a refresh does not take back what
    /// shaders wrote beside the title's stores.
    fn wc_subrange_cut(&self, address: u64, len: u64) -> Option<Vec<(u64, u64)>> {
        if !crate::wc::subrange_no_back() || len == 0 || unified_back().is_some() {
            return None;
        }
        if !(self.card.is_some() || wc_no_back_pc() && !self.mapped) {
            return None;
        }
        let min = crate::wc::min_range();
        // Copies all of whose memory is write-combined: `VICTORY_WC_NO_BACK`'s.
        if self.len < min || crate::wc::is_write_combined(self.start, self.len) {
            return None;
        }
        let parts = crate::wc::parts_in(address, address + len, min);
        if parts.is_empty() {
            return None;
        }
        crate::wc::subrange_left(len, parts.iter().map(|&(a, b)| b - a).sum());
        if crate::wc::dwords() {
            self.keep_stores();
        }
        Some(crate::wc::without(address, address + len, &parts))
    }

    /// [`Shadow::gpu_writes`] for writes through an unordered-access view,
    /// declared by `pipeline` (diagnostics: [`crate::host::wide_write`]).
    /// Title memory the title asked for GPU-read-only is left out
    /// ([`gpu_ro_skip`]): shaders cannot store there on the console. Copies
    /// done on the card, whose destinations are any memory, keep
    /// [`Shadow::gpu_writes`].
    pub(crate) fn shader_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64, pipeline: usize) {
        #[cfg(not(feature = "diagnostics"))]
        let _ = pipeline;
        // (`VICTORY_INDIRECT_BATCH=4`: the whole range a view gives shaders,
        // before any part of it is left out of the copy back.)
        if crate::draw::batch_spans() {
            list.shaders_write(address, len);
        }
        if self.place.is_some() {
            if self.notes_writes {
                // `VICTORY_GPU_RO_SKIP_PLACE`: GPU-read-only parts left out here too.
                if address >= self.start
                    && len <= self.left(address)
                    && let Some(ranges) = writable_subranges(address, len)
                {
                    let left_out = len - ranges.iter().map(|&(a, b)| b - a).sum::<u64>();
                    if gpu_ro_skip_place() {
                        GPU_RO_PLACE[1].fetch_add(left_out, Ordering::Relaxed);
                        for (a, b) in ranges {
                            self.declare_in_place(list, a, b - a);
                        }
                        return;
                    }
                    GPU_RO_PLACE[0].fetch_add(left_out, Ordering::Relaxed);
                }
                self.declare_in_place(list, address, len);
            }
            return;
        }
        let len = len.min(self.left(address));
        if len == 0 {
            return;
        }
        // (With `VICTORY_UNIFIED_BACK` GPU-read-only pieces are a class.)
        if gpu_ro_skip_now()
            && unified_back().is_none()
            && let Some(ranges) = writable_subranges(address, len)
            && !guard_keeps_whole()
        {
            let left_out = len - ranges.iter().map(|&(a, b)| b - a).sum::<u64>();
            GPU_RO_LEFT.fetch_add(left_out, Ordering::Relaxed);
            static LOGGED: AtomicU64 = AtomicU64::new(0);
            if LOGGED.load(Ordering::Relaxed) < 16 && LOGGED.fetch_add(1, Ordering::Relaxed) < 16 {
                let kept: Vec<String> = ranges.iter().map(|&(a, b)| format!("{a:#x}..{b:#x}")).collect();
                tracing::info!(
                    declared = format_args!("{address:#x}..{:#x}", address + len),
                    left_out_mb = format_args!("{:.1}", left_out as f64 / 1e6),
                    kept = kept.join(", "),
                    "shader writes declared over GPU-read-only title memory: that part left out (VICTORY_GPU_RO_SKIP; 0: whole ranges)"
                );
            }
            if !ranges.is_empty() {
                self.written.store(true, Ordering::Relaxed);
            }
            for (a, b) in ranges {
                #[cfg(feature = "diagnostics")]
                crate::host::wide_write(a, b - a, pipeline);
                // The write-combined part of a mixed copy (`VICTORY_WC_SUBRANGE_NO_BACK`),
                // after the GPU-read-only parts, as in mandy.
                if let Some(kept) = self.wc_subrange_cut(a, b - a) {
                    for (x, y) in kept {
                        list.defer_gpu_write(self, x as usize, (y - x) as usize);
                    }
                    continue;
                }
                list.defer_gpu_write(self, a as usize, (b - a) as usize);
            }
            return;
        }
        #[cfg(feature = "diagnostics")]
        crate::host::wide_write(address, len, pipeline);
        self.gpu_writes(list, address, len);
    }

    /// At submission, after the range's refresh: a submitted list's shaders
    /// write this range. Its bytes are kept to tell later what the GPU wrote:
    /// one snapshot per copy and submission, each byte taken once, when the
    /// first range holding it is declared (the world declares overlapping
    /// views of its 174 MB heap dozens of times, from different offsets: a
    /// snapshot grown to cover each was copied whole every time), in reused
    /// memory (fresh snapshots cost ~2.3 million page faults per world
    /// frame).
    pub(crate) fn writing(&self, address: usize, len: usize) {
        if self.place.is_some() {
            if crate::census::on() {
                crate::census::in_place_write(len as u64);
            }
            return;
        }
        let range = (address, address + len);
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // With the copy-back on its own thread: counted for this submission
        // (once), whether or not an earlier one still holds the range.
        if relay() {
            self.flights.lock().unwrap_or_else(|e| e.into_inner()).declare(range, PREPARED.load(Ordering::Relaxed));
        }
        // Dispatches declare the same ranges thousands of times.
        if pending.contains(&range) {
            return;
        }
        // In the card's memory: no snapshot. What shaders wrote is found on
        // the card (`Host::card_before` reads the declared ranges from the
        // lists).
        if self.card.is_some() {
            pending.push(range);
            self.has_pending.store(true, Ordering::Release);
            return;
        }
        // The parts no declared range holds yet: their bytes are taken now,
        // just after the range's refresh (a part declared earlier has not
        // been refreshed since, and keeps the bytes taken then).
        // (One list beside it reused, and done once nothing is left: from
        // edsuuu/VI-BR-PORT 3d0e6b400.)
        let mut parts = vec![self.inside(address, len)];
        let mut rest = Vec::with_capacity(2);
        for &(a, e) in pending.iter() {
            let (a, e) = self.inside(a, e - a);
            rest.clear();
            for &(from, to) in &parts {
                if e <= from || a >= to {
                    rest.push((from, to));
                    continue;
                }
                if from < a {
                    rest.push((from, a));
                }
                if e < to {
                    rest.push((e, to));
                }
            }
            std::mem::swap(&mut parts, &mut rest);
            if parts.is_empty() {
                break;
            }
        }
        pending.push(range);
        self.has_pending.store(true, Ordering::Release);
        let taken: usize = parts.iter().map(|&(from, to)| to.saturating_sub(from)).sum();
        BACK_CLASS[usize::from(!self.window)].fetch_add(taken as u64, Ordering::Relaxed);
        let total = self.len as usize;
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let snapshot = before.get_or_insert_with(|| pooled(total));
        if keeps() {
            // Piece by piece, and only the pieces not known current. A
            // piece the part holds whole is current from now on; of a
            // piece it holds partly only the part's bytes are taken, as
            // without the switch, and it is taken again next time (the
            // rest of it may belong to a range declared earlier, whose
            // bytes stay as they were taken).
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if kept.0.is_empty() {
                kept.0 = vec![false; self.pieces(0, total.max(1)).end];
            }
            for (from, to) in parts {
                if from >= to {
                    continue;
                }
                for piece in self.pieces(from, to) {
                    if kept.0[piece] {
                        continue;
                    }
                    let (lo, hi) = self.piece(piece);
                    let whole = from <= lo && hi <= to;
                    let (lo, hi) = (lo.max(from), hi.min(to));
                    // SAFETY: as below; `hi <= total`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(self.data.add(lo), snapshot.as_mut_ptr().add(lo), hi - lo);
                    }
                    kept.0[piece] = whole;
                }
            }
            return;
        }
        if wide_back() {
            // Noted, and taken with the submission's other snapshots when
            // its refreshes are done (`take_snapshots`): the range is
            // declared from here on, so nothing changes its bytes before
            // then. The snapshot's memory stays where it is until the
            // range is done with (`copy_back_done`).
            let mut snaps = SNAPS.lock().unwrap_or_else(|e| e.into_inner());
            let (data, snapshot) = (self.data as usize, snapshot.as_mut_ptr() as usize);
            snaps.extend(parts.into_iter().filter(|&(from, to)| from < to).map(|(from, to)| (data + from, snapshot + from, to - from)));
            return;
        }
        for (from, to) in parts {
            if from < to {
                // SAFETY: the copy's mapping and the snapshot's allocation
                // (`pooled`) both hold `total` bytes, and `to <= total`.
                unsafe {
                    copy_wide(self.data.add(from), snapshot.as_mut_ptr().add(from), to - from);
                }
            }
        }
    }

    /// After the submission ran: copies the bytes its shaders wrote back
    /// into title memory (unmapped pages left alone), and only those: the
    /// title's threads write the same buffers while the GPU runs (its
    /// command memory shares the big GPU heap with what shaders write), and
    /// putting back the copy's older bytes there broke the title's own
    /// records (a fence list read as -1, title+0x4e9b54a). Returns the bytes
    /// written. The range must lie in ranges declared with
    /// [`Shadow::writing`] and not yet done: `Host::execute` passes the
    /// union of a submission's ranges, each byte once, then calls
    /// [`Shadow::copy_back_done`].
    pub(crate) fn copy_back(&self, address: usize, len: usize) -> usize {
        self.copy_back_with(address, len, None)
    }

    /// [`Shadow::copy_back`]; `found`, if given, is the pieces of the range
    /// that differ from the snapshot, found beforehand ([`find_all`]).
    pub(crate) fn copy_back_with(&self, address: usize, len: usize, found: Option<Vec<(usize, usize)>>) -> usize {
        let written = self.copy_back_counted(address, len, found);
        if self.place.is_none() {
            let (from, to) = self.inside(address, len);
            self.volume_landed(to - from, written);
        }
        written
    }

    /// [`Shadow::copy_back_with`], without `crate::volume`'s count.
    fn copy_back_counted(&self, address: usize, len: usize, found: Option<Vec<(usize, usize)>>) -> usize {
        if self.place.is_some() {
            return 0;
        }
        let snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let mut written = 0;
        let (from, to) = self.inside(address, len);
        let start = self.start as usize;
        self.compared(from, to);
        if let Some(before) = &*snapshot
            && from < to
        {
            // SAFETY: `writing` set the snapshot's bytes of every declared
            // range, at the copy's offsets.
            let before = unsafe { std::slice::from_raw_parts(before.as_ptr().add(from), to - from) };
            // By 64 KiB piece: the copy compared with its bytes before the
            // submission (on several threads: gigabytes a frame, bound by
            // memory speed), title memory read only where the GPU wrote.
            #[cfg(feature = "diagnostics")]
            let scanning = std::time::Instant::now();
            let differing = match found {
                Some(found) => found,
                None => self.differing(from, to, before),
            };
            #[cfg(feature = "diagnostics")]
            let syncing = {
                use crate::copystat::{C, add};
                add(C::BackScanUs, scanning.elapsed().as_micros() as u64);
                add(C::BackDiffer, differing.len() as u64);
                std::time::Instant::now()
            };
            // Where the copy changes (the GPU wrote, and below the title's
            // bytes come in), a kept snapshot is no longer current.
            for &(at, n) in &differing {
                self.changed(at, at + n);
            }
            // Sized to each stretch read (`back_piece`): a zeroed 64 KiB per
            // range, most of whose ranges differ nowhere, was most of the
            // work for small ranges.
            // (`was` reused too: from edsuuu/VI-BR-PORT 3d0e6b400.)
            let (mut title, mut mask, mut runs, mut was) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for (at, n) in differing {
                // SAFETY: inside the mapping; only the submitting thread
                // writes it.
                let host = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
                self.side_stored(at, n);
                let old = &before[at - from..at - from + n];
                let read = |first: usize, title: &mut [u8]| crate::host::read_into((start + at + first) as *const u8, title);
                let Some((first, n)) = back_piece(host, old, &mut title, &mut mask, &mut runs, read) else {
                    continue;
                };
                // Title memory as read, beside it with the card's bytes put
                // in: only the dwords that differ are written.
                was.clear();
                was.extend(title.iter().zip(&mask).map(|(now, changed)| now ^ changed));
                if !runs.is_empty() {
                    let put = put_changed(start + at + first, &was[..n], &title[..n]);
                    if put > 0 {
                        self.check_gpu_ro_merge(start + at + first, n, "copy_back");
                    }
                    written += put;
                }
            }
            // Our write shows as a title write at the copy's next refresh,
            // which copies those pages once more (some dozens of MB a
            // frame). Asking about the whole range here, to note them
            // current, cost more: 19-31 askings a frame over 110-174 MB of
            // view memory, each a walk of its guards.
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::BackSyncUs, syncing.elapsed().as_micros() as u64);
        }
        written
    }

    /// Offsets `[from, to)` of the copy are compared with the snapshot: for
    /// the frame line's counts.
    fn compared(&self, from: usize, to: usize) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackCompared, (to - from) as u64);
        let (bytes, ranges) = if self.window { (2, 5) } else { (3, 6) };
        BACK_CLASS[bytes].fetch_add((to - from) as u64, Ordering::Relaxed);
        BACK_CLASS[ranges].fetch_add(1, Ordering::Relaxed);
        if !self.window && self.len >= 1 << 20 {
            BACK_CLASS[4].fetch_add((to - from) as u64, Ordering::Relaxed);
        }
    }

    /// [`relay`]: the declared range `[address, address + len)` of a copy
    /// in the PC's memory is about to be looked through
    /// (`crate::shadow::find_all`) by the thread that settles: counted as
    /// [`Shadow::copy_back_with`] counts it.
    pub(crate) fn relay_compared(&self, address: usize, len: usize) {
        let (from, to) = self.inside(address, len);
        self.compared(from, to);
    }

    /// [`relay`], for a copy in the PC's memory: offsets `[at, at + n)`
    /// are a 64 KiB piece of a declared range that differed from the
    /// snapshot when it was looked through. What the card wrote there
    /// since the snapshot was last brought up goes into title memory, from
    /// the first to the last such byte, and into the snapshot, so that the
    /// next flight's merge finds only what the card writes from now on.
    /// The copy is read once and never written: a later flight's shaders
    /// may be writing it at this moment. Under the snapshot's lock, which
    /// [`Shadow::merge_under_writes`] holds while it reads title memory
    /// and puts the title's bytes into the copy and the snapshot: the two
    /// never see each other half done. `now` and `title` are scratch
    /// memory. Returns the bytes written to title memory.
    pub(crate) fn relay_merge(&self, at: usize, n: usize, now: &mut Vec<u8>, title: &mut Vec<u8>) -> usize {
        let put = self.relay_merge_counted(at, n, now, title);
        if self.card.is_none() {
            self.volume_landed(n, put);
        }
        put
    }

    /// [`Shadow::relay_merge`], without `crate::volume`'s count.
    fn relay_merge_counted(&self, at: usize, n: usize, now: &mut Vec<u8>, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_some() || n == 0 || at + n > self.len as usize {
            return 0;
        }
        let mut snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let Some(before) = snapshot.as_mut() else {
            return 0;
        };
        now.clear();
        now.reserve(n);
        // SAFETY: inside the copy's mapping (checked above), read into
        // room just reserved; the card may write the mapping meanwhile, and
        // each byte read is one it held at some moment.
        unsafe {
            std::ptr::copy_nonoverlapping(self.data.add(at), now.as_mut_ptr(), n);
            now.set_len(n);
        }
        // SAFETY: the snapshot's allocation holds the copy's length
        // (`writing`), and these offsets are in a range declared and not
        // done with, whose bytes it holds; nothing else touches them
        // without the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(before.as_mut_ptr().add(at), n) };
        let Some(first) = first_difference(now, held) else {
            return 0;
        };
        let last = last_difference(now, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (now, held) = (&now[first..=last], &mut held[first..=last]);
        title.clear();
        title.resize(n, 0);
        // Title memory not there: looked at again when the next flight
        // that declared the range lands (the snapshot stays as it is).
        if !crate::host::read_into((start + at) as *const u8, title) {
            return 0;
        }
        let was = title.clone();
        if !merge_piece(now, held, title) {
            return 0;
        }
        let put = put_changed(start + at, &was, title);
        if put > 0 {
            self.check_gpu_ro_merge(start + at, n, "relay_merge");
        }
        put
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory) of
    /// `[from, to)` of the copy that differ from `before` (the bytes from
    /// `from` on), as (offset, bytes) in order; compared on several threads
    /// when the range is big.
    fn differing(&self, from: usize, to: usize, before: &[u8]) -> Vec<(usize, usize)> {
        let (start, data) = (self.start as usize, self.data as usize);
        let scan = |a: usize, b: usize| -> Vec<(usize, usize)> {
            let mut found = Vec::new();
            let mut at = a;
            while at < b {
                let n = (PIECE - (start + at) % PIECE).min(b - at);
                // SAFETY: inside the mapping, which nothing writes while a
                // submission's results are compared.
                let host = unsafe { std::slice::from_raw_parts((data + at) as *const u8, n) };
                if host != &before[at - from..at - from + n] {
                    found.push((at, n));
                }
                at += n;
            }
            found
        };
        const PER_THREAD: usize = 16 << 20;
        let threads = ((to - from) / PER_THREAD).clamp(1, 8);
        if threads == 1 {
            return scan(from, to);
        }
        // Cut on piece boundaries, so that every thread sees whole pieces.
        let cut = |i: usize| {
            if i == threads {
                return to;
            }
            let at = from + (to - from) / threads * i;
            scan_boundary(start, from, at)
        };
        let scan = &scan;
        std::thread::scope(|s| {
            let parts: Vec<_> = (0..threads)
                .map(|i| {
                    let (a, b) = (cut(i), cut(i + 1));
                    s.spawn(move || scan(a, b))
                })
                .collect();
            parts
                .into_iter()
                .flat_map(|part| match part.join() {
                    Ok(found) => found,
                    Err(panic) => std::panic::resume_unwind(panic),
                })
                .collect()
        })
    }

    /// After [`Shadow::copy_back`] of a submission's ranges: every submitted
    /// step that declared one of `ranges` (`(address, end)`, as declared) is
    /// done with it (one submission runs at a time), and the snapshot with
    /// the last range.
    ///
    /// With [`relay`] several submissions may hold a range: `ranges` are
    /// those of one of them (each once), and a range is done with when the
    /// last submission that declared it is ([`Flights`]).
    pub(crate) fn copy_back_done(&self, ranges: &[(usize, usize)]) {
        if self.place.is_some() {
            // In place: the shaders wrote title memory itself, and the
            // submission ran. Other addresses of its pages are told.
            if self.notes_writes {
                crate::port::wrote_in_place(self.start, self.len, ranges);
            }
            return;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if relay() {
            let free = self.flights.lock().unwrap_or_else(|e| e.into_inner()).done(ranges);
            pending.retain(|r| free.binary_search(r).is_err());
        } else {
            pending.retain(|r| !ranges.contains(r));
        }
        self.has_pending.store(!pending.is_empty(), Ordering::Release);
        if !pending.is_empty() || self.card.is_some() {
            return;
        }
        if keeps() {
            // Kept for the next submission, if it is worth it (a megabyte
            // or more) and there is room.
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if !kept.1 && self.len >= 1 << 20 {
                if KEPT_BYTES.fetch_add(self.len, Ordering::Relaxed) + self.len <= kept_most() {
                    kept.1 = true;
                } else {
                    KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
                }
            }
            if kept.1 {
                return;
            }
            // Given back: nothing of it is current next time. (The lock
            // on the pieces ends here: `copy_back` takes it while it holds
            // the snapshot's.)
            kept.0.clear();
        }
        if let Some(bytes) = self.before.lock().unwrap_or_else(|e| e.into_inner()).take() {
            give_back(bytes);
        }
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
    /// [`Shadow::differing`] cuts them) that hold offsets `[from, to)` of
    /// the copy; `from < to`.
    fn pieces(&self, from: usize, to: usize) -> std::ops::Range<usize> {
        pieces_of(self.start as usize, from, to)
    }

    /// The offsets in the copy that piece `piece` holds.
    fn piece(&self, piece: usize) -> (usize, usize) {
        piece_at(self.start as usize, self.len as usize, piece)
    }

    /// The copy's bytes at offsets `[from, to)` change: a kept snapshot is
    /// not current there any more.
    fn changed(&self, from: usize, to: usize) {
        if !keeps() || from >= to {
            return;
        }
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        if kept.0.is_empty() {
            return;
        }
        for piece in self.pieces(from, to) {
            kept.0[piece] = false;
        }
    }

    /// [`Shadow::changed`] of each of `runs`, under one hold of the kept
    /// snapshot's list. From trustno1-coder/VIctory-NVIDIA f37bf0997.
    fn changed_runs(&self, runs: impl IntoIterator<Item = (usize, usize)>) {
        if !keeps() {
            return;
        }
        let mut runs = runs.into_iter().filter(|r| r.0 < r.1).peekable();
        if runs.peek().is_none() {
            return;
        }
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        if kept.0.is_empty() {
            return;
        }
        for (from, to) in runs {
            for piece in self.pieces(from, to) {
                kept.0[piece] = false;
            }
        }
    }

    /// Whether shaders of a submission not yet copied back may be writing
    /// the copy.
    pub(crate) fn writes_pending(&self) -> bool {
        self.has_pending.load(Ordering::Acquire)
    }

    /// Whether one of those submissions may be writing in title memory
    /// `[from, to)`.
    pub(crate) fn writes_pending_in(&self, from: usize, to: usize) -> bool {
        self.has_pending.load(Ordering::Acquire)
            && self.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|&(a, e)| a < to && e > from)
    }

    /// The ranges shaders may be writing ([`Shadow::writing`]) that meet
    /// `[from, to)`, in the order declared; without the lock when there is
    /// none (from edsuuu/VI-BR-PORT 8f09bda62).
    fn pending_in(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        if !self.writes_pending() {
            return Vec::new();
        }
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().copied().filter(|&(a, e)| a < to && e > from).collect()
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would leave
    /// title bytes behind: a range shaders may be writing holds a page the
    /// title wrote since the copy last took it. The answer comes from the
    /// write-watch journal alone, as the submission's one asking left it
    /// (`crate::watch::asked`); where the journal cannot say (memory not
    /// write-watched, a range not asked about) it is yes. A page the copy
    /// never took whole counts as written if the title ever wrote it.
    ///
    /// For submissions sent to the card without a wait
    /// (`crate::host::late`): the ranges are those of flights in the air,
    /// which are then settled before this refresh.
    pub(crate) fn stale_under_writes(&self, address: usize, len: usize) -> bool {
        // The title's alias pool, the card's alone (`VICTORY_ALIAS_POOL`).
        if self.pool_unmerged(address, len) {
            return false;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        // From edsuuu/VI-BR-PORT 8f09bda62: no lock when no range is declared.
        let busy: Vec<(usize, usize)> = self.pending_in(from, to).into_iter().map(|(a, e)| (a.max(from), e.min(to))).collect();
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            return true;
        }
        let base = start / PAGE;
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        busy.into_iter().any(|(a, e)| match crate::watch::asked(a, e) {
            Some((_, written)) => !stale_pages_in(base, &copied.pages, a, e, &written).is_empty(),
            None => true,
        })
    }

    /// Where [`Shadow::stale_under_writes`] says yes: puts the bytes the
    /// title changed into the copy, in the ranges shaders may be writing,
    /// and only those bytes, so that what the shaders write beside them
    /// stays (`crate::host::late_exact`). For each page of such a range
    /// that the title wrote since the copy last took it, title memory as
    /// it is now is compared with what the copy held when the range was
    /// given to the shaders: the copy's CPU side for a copy in the card's
    /// memory (the changed runs go up before the next submission, each a
    /// copy of its own bytes, `runs_left` of them at most), the snapshot
    /// for the others (the changed bytes go into the copy and into the
    /// snapshot, so the compare after the card ran takes them for the
    /// title's and not the shaders').
    ///
    /// Whether the caller must still settle the flights: the journal
    /// cannot say what was written, a snapshot is missing, or `runs_left`
    /// ran out. Pages done before that stay done.
    pub(crate) fn merge_under_writes(&self, address: usize, len: usize, runs_left: &mut usize) -> bool {
        // The title's alias pool, the card's alone (`VICTORY_ALIAS_POOL`).
        if self.pool_unmerged(address, len) {
            return false;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        // From edsuuu/VI-BR-PORT 8f09bda62: no lock when no range is declared.
        let busy: Vec<(usize, usize)> = self.pending_in(from, to).into_iter().map(|(a, e)| (a.max(from), e.min(to))).collect();
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            note_stale(0);
            return true;
        }
        // The declared ranges overlap (views of the title's whole heap from
        // dozens of offsets): as one range each page is asked about and
        // compared once. Every byte of it is in a declared range, and of a
        // copy in the PC's memory in the snapshot.
        let busy = if crate::watch::light() { joined(busy) } else { busy };
        let base = start / PAGE;
        UNDER_NS[9].fetch_add(1, Ordering::Relaxed);
        for (a, e) in busy {
            let t = std::time::Instant::now();
            // As the refresh itself asks (`update_free`): the journal if
            // the submission's asking covered the range, else the kernel,
            // else the guards. The journal alone said nothing for copies
            // of view memory, which is guarded and not write-watched, and
            // those were all of run 99's cases: the flights were settled
            // 4-5 times a frame for "0 pages looked at".
            let _who = crate::host::clock::Who::of(crate::host::clock::who::REFRESH);
            let Some((now, written)) = crate::watch::writes(a, e, true) else {
                note_stale(1);
                return true;
            };
            let t = under_ns(0, t);
            // (With [`under_parts`] also the asking each page was taken at.)
            let (mut stale, mut took): (Vec<usize>, Vec<u64>) = {
                let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                let stale = stale_pages_in(base, &copied.pages, a, e, &written);
                let took = if under_parts() {
                    stale.iter().map(|&page| copied.pages.get(page - base).copied().unwrap_or(0)).collect()
                } else {
                    Vec::new()
                };
                (stale, took)
            };
            if alias_landings() && self.card.is_some() {
                let n = stale.len();
                if took.is_empty() {
                    stale.retain(|&page| !alias_landed_lately(page));
                } else {
                    let kept: Vec<(usize, u64)> = stale.iter().copied().zip(took.iter().copied()).filter(|&(page, _)| !alias_landed_lately(page)).collect();
                    (stale, took) = kept.into_iter().unzip();
                }
                ALIAS_LEFT.fetch_add((n - stale.len()) as u64, Ordering::Relaxed);
            }
            // The parts to read of each page: all of them without the switch.
            let parts: Vec<u16> = if under_parts() { page_parts(&stale, &took, crate::watch::parts_written) } else { Vec::new() };
            UNDER_NS[8].fetch_add(stale.len() as u64, Ordering::Relaxed);
            let t = under_ns(1, t);
            if stale.is_empty() {
                continue;
            }
            // The lock of the copy's reference (the snapshot, or the
            // CPU's side of a copy in the card's memory), from before
            // title memory is read until the title's bytes are in: with
            // the copy-back on its own thread ([`relay`]) that thread
            // puts what the card wrote into title memory and into the
            // reference under the same lock, and a page read before
            // such a merge and compared after it would take the card's
            // bytes for the title's.
            let merging = self.merging.write().unwrap_or_else(|e| e.into_inner());
            let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
            let held = if self.card.is_some() {
                self.data as usize
            } else {
                before.as_mut().map_or(0, |snapshot| snapshot.as_mut_ptr() as usize)
            };
            if held == 0 {
                note_stale(3);
                return true;
            }
            let t = under_ns(2, t);
            // A page's part in the range, compared and put in: the runs it
            // changed; none for a page that is not there (left as it is, and
            // looked at again next time) or that had too many.
            type Done = Option<Vec<(usize, usize)>>;
            let left = std::sync::atomic::AtomicI64::new(*runs_left as i64);
            let over = std::sync::atomic::AtomicBool::new(false);
            let done: Vec<Mutex<Done>> = stale.iter().map(|_| Mutex::new(None)).collect();
            // With [`under_parts`]: pages whose parts were not all put in
            // (their runs are kept; the page is not marked taken).
            let partial: Vec<std::sync::atomic::AtomicBool> =
                if under_parts() { stale.iter().map(|_| std::sync::atomic::AtomicBool::new(false)).collect() } else { Vec::new() };
            let page_of = |i: usize| -> (usize, usize) { ((stale[i] * PAGE).max(a), ((stale[i] + 1) * PAGE).min(e)) };
            let one = |i: usize| {
                let (lo, hi) = page_of(i);
                if lo < hi && !over.load(Ordering::Relaxed) {
                    // SAFETY: the reference holds the copy's bytes at the
                    // copy's offsets, and these are in a declared range; the
                    // locks held above keep out what else writes them, and
                    // no two pages are the same.
                    if let Some(&page_parts) = parts.get(i) {
                        // SAFETY: as below.
                        let (runs, whole, out) = unsafe { self.merge_parts_under_writes(lo, hi - lo, held as *mut u8, &left, page_parts) };
                        *done[i].lock().unwrap_or_else(|e| e.into_inner()) = runs;
                        if !whole {
                            partial[i].store(true, Ordering::Relaxed);
                        }
                        if out {
                            over.store(true, Ordering::Relaxed);
                        }
                        return;
                    }
                    let runs = unsafe { self.merge_page_under_writes(lo, hi - lo, held as *mut u8, &left) };
                    match runs {
                        Ok(runs) => *done[i].lock().unwrap_or_else(|e| e.into_inner()) = runs,
                        Err(()) => over.store(true, Ordering::Relaxed),
                    }
                }
            };
            // (Not on the threads of `wide`: the thread that waits there
            // takes whatever work comes, and a landing's takes the lock.)
            if stale.len() > 2 && under_wide() {
                crate::land::each_under(stale.len(), &one);
            } else {
                (0..stale.len()).for_each(one);
            }
            let t = under_ns(3, t);
            *runs_left = left.into_inner().max(0) as usize;
            let mut taken = Vec::new();
            // The runs of all the pages, noted at once (`card.dirty` is
            // sorted and joined when it is taken).
            let mut changed: Vec<(usize, usize)> = Vec::new();
            let (mut runs_in, mut bytes_in) = (0u64, 0u64);
            for (i, runs) in done.into_iter().enumerate() {
                let Some(runs) = runs.into_inner().unwrap_or_else(|e| e.into_inner()) else {
                    continue;
                };
                let (lo, hi) = ((stale[i] * PAGE).max(a), ((stale[i] + 1) * PAGE).min(e));
                runs_in += runs.len() as u64;
                bytes_in += runs.iter().map(|r| r.1 as u64).sum::<u64>();
                if self.card.is_some() {
                    changed.extend(runs.into_iter().map(|(r, m)| (lo - start + r, lo - start + r + m)));
                }
                // Taken, if the range holds all of the page that is in the
                // copy; else the rest of it is the refresh's, which notes
                // only whole pages, and the page is looked at again.
                if lo < hi
                    && (stale[i] * PAGE).max(start) >= a
                    && ((stale[i] + 1) * PAGE).min(end) <= e
                    && !partial.get(i).is_some_and(|p| p.load(Ordering::Relaxed))
                {
                    taken.push(stale[i]);
                }
            }
            MERGED[1].fetch_add(runs_in, Ordering::Relaxed);
            MERGED[2].fetch_add(bytes_in, Ordering::Relaxed);
            if crate::host::upcheck::on() && self.card.is_some() {
                // When the pages sent were looked at before, against the
                // flights that hold the range.
                let (holding, latest) = self
                    .flights
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .0
                    .iter()
                    .filter(|(r, _)| r.0 < e && r.1 > a)
                    .fold((0u32, 0u64), |(n, l), (_, f)| (n.max(f.0), l.max(f.1)));
                let mut sent: Vec<(usize, usize)> = Vec::new();
                for &(from, to) in &changed {
                    let page = (start + from) / PAGE;
                    match sent.last_mut() {
                        Some(s) if s.0 == page => s.1 += (to - from) / 4,
                        _ => sent.push((page, (to - from) / 4)),
                    }
                }
                crate::host::upcheck::looked(a, e, &stale, PREPARED.load(Ordering::Relaxed), latest, holding, &sent);
            }
            self.card_changed_runs(changed.into_iter());
            drop(before);
            drop(merging);
            {
                let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                for page in taken {
                    if let Some(at) = copied.pages.get_mut(page - base) {
                        *at = now;
                        self.marks.page(page - base, now);
                    }
                }
            }
            under_ns(4, t);
            if over.into_inner() {
                note_stale(2);
                return true;
            }
        }
        false
    }

    /// Of [`Shadow::merge_under_writes`]: title memory `[lo, lo + n)`, in one
    /// page, compared with the reference, which begins at `held`, and put in.
    /// The runs that changed, none if it cannot be read, and an error if
    /// there were more to copy one by one than `left`.
    ///
    /// # Safety
    /// The reference holds the copy's length, and nothing else writes these
    /// bytes of it during the call.
    unsafe fn merge_page_under_writes(
        &self,
        lo: usize,
        n: usize,
        held: *mut u8,
        left: &std::sync::atomic::AtomicI64,
    ) -> Result<Option<Vec<(usize, usize)>>, ()> {
        // SAFETY: the caller's.
        unsafe { self.merge_piece_under_writes(lo, n, held, left, true) }
    }

    /// [`Shadow::merge_page_under_writes`] of the 4 KiB parts `parts` of the
    /// page ([`under_parts`]), each run of parts side by side read, compared
    /// and put in as a piece. The runs (offsets from `lo`) of the pieces put
    /// in, none if none was; whether every piece was (else the page must not
    /// be marked taken); and whether `left` ran out. A piece that is not put
    /// in leaves nothing behind, and the pieces before it keep their runs, so
    /// what was put into the reference always goes up. Parts that lie outside
    /// `[lo, lo + n)` hold nothing to put in there.
    ///
    /// # Safety
    /// As [`Shadow::merge_page_under_writes`].
    unsafe fn merge_parts_under_writes(
        &self,
        lo: usize,
        n: usize,
        held: *mut u8,
        left: &std::sync::atomic::AtomicI64,
        parts: u16,
    ) -> (Option<Vec<(usize, usize)>>, bool, bool) {
        let whole_page = |me: &Self| {
            UNDER_PARTS[1].fetch_add(1, Ordering::Relaxed);
            UNDER_PARTS[2].fetch_add(n as u64, Ordering::Relaxed);
            // SAFETY: the caller's.
            match unsafe { me.merge_page_under_writes(lo, n, held, left) } {
                Ok(runs) => (runs, true, false),
                Err(()) => (None, true, true),
            }
        };
        if parts == u16::MAX {
            return whole_page(self);
        }
        let ranges = part_ranges(lo, n, parts);
        if under_parts_check() {
            let mut whole = vec![0u8; n];
            if crate::host::read_into(lo as *const u8, &mut whole) {
                let at = lo - self.start as usize;
                // SAFETY: the reference holds the copy's bytes at the copy's
                // offsets (the caller's); only read here.
                let reference = unsafe { std::slice::from_raw_parts(held.add(at), n) };
                if changed_outside(lo, &whole, reference, &ranges) {
                    let missed = UNDER_PARTS[3].fetch_add(1, Ordering::Relaxed) + 1;
                    if missed <= 8 || missed.is_power_of_two() {
                        tracing::warn!(
                            "title bytes under flights' writes: a page read in its written parts had a changed byte outside them at {lo:#x} \
                             (VICTORY_UNDER_PARTS_CHECK=1, {missed} so far); it is merged whole"
                        );
                    }
                    return whole_page(self);
                }
            }
        }
        UNDER_PARTS[0].fetch_add(1, Ordering::Relaxed);
        let mut out: Option<Vec<(usize, usize)>> = None;
        for (k, &(a, b)) in ranges.iter().enumerate() {
            UNDER_PARTS[2].fetch_add((b - a) as u64, Ordering::Relaxed);
            // SAFETY: a piece of the caller's page.
            match unsafe { self.merge_piece_under_writes(a, b - a, held, left, k == 0) } {
                Ok(Some(runs)) => out.get_or_insert_with(Vec::new).extend(runs.into_iter().map(|(r, m)| (a - lo + r, m))),
                Ok(None) => return (out, false, false),
                Err(()) => return (out, false, true),
            }
        }
        // (No part in the range: nothing there was written since the take.)
        (Some(out.unwrap_or_default()), true, false)
    }

    /// [`Shadow::merge_page_under_writes`] of `[lo, lo + n)`, a piece of one
    /// page, counted as a page compared with `count`.
    ///
    /// # Safety
    /// As [`Shadow::merge_page_under_writes`].
    unsafe fn merge_piece_under_writes(
        &self,
        lo: usize,
        n: usize,
        held: *mut u8,
        left: &std::sync::atomic::AtomicI64,
        count: bool,
    ) -> Result<Option<Vec<(usize, usize)>>, ()> {
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        TITLE.with_borrow_mut(|title| {
            title.resize(PAGE, 0);
            let title = &mut title[..n];
            let t = std::time::Instant::now();
            if !crate::host::read_into(lo as *const u8, title) {
                return Ok(None);
            }
            let t = under_ns(5, t);
            let _compared = Compared(t);
            if count {
                MERGED[0].fetch_add(1, Ordering::Relaxed);
            }
            let at = lo - self.start as usize;
            // SAFETY: the caller's.
            let held = unsafe { std::slice::from_raw_parts_mut(held.add(at), n) };
            if self.card.is_some() {
                // Whole words go up as pairs, all of them in one
                // dispatch: only what is a copy of its own counts.
                // Compared and put in, in one pass ([`under_fused`]), where
                // the most copies of their own the page can have are left
                // to take: they are taken first, and what is not used is
                // given back. (Whole words at word offsets of the copy: a
                // copy of its own is a run of more than 256 bytes.)
                let most = (n / 260 + 1) as i64;
                let fused = crate::host::words_under()
                    && under_fused()
                    && !crate::host::upcheck::noting(self.id, at, n)
                    && !card_writes_held()
                    && at.is_multiple_of(4)
                    && lo.is_multiple_of(4)
                    && n.is_multiple_of(4)
                    && {
                        if left.fetch_sub(most, Ordering::Relaxed) >= most {
                            true
                        } else {
                            left.fetch_add(most, Ordering::Relaxed);
                            false
                        }
                    };
                // (With `side_zeros`: only what `zero_split` leaves, the
                // rest zeros on both sides.)
                let parts = self.zero_split(at, title);
                let find = |title: &[u8], held: &mut [u8], lo: usize| {
                    if fused {
                        word_runs_put(lo, title, held)
                    } else if crate::host::words_under() {
                        word_runs(lo, title, held)
                    } else {
                        changed_runs(title, held)
                    }
                };
                let runs = match parts {
                    None => find(title, held, lo),
                    Some(parts) => {
                        let mut runs: Vec<(usize, usize)> = Vec::new();
                        for (a, b) in parts {
                            runs.extend(find(&title[a..b], &mut held[a..b], lo + a).into_iter().map(|(r, m)| (a + r, m)));
                        }
                        runs
                    }
                };
                if crate::host::upcheck::on() && !runs.is_empty() {
                    crate::host::upcheck::sources(self.id, lo, title, &runs);
                }
                let own = |&&(r, m): &&(usize, usize)| !crate::host::words_under() || !crate::host::goes_as_words(at + r, m);
                let copies = runs.iter().filter(own).count() as i64;
                if fused {
                    debug_assert!(copies <= most);
                    left.fetch_add(most - copies, Ordering::Relaxed);
                    return Ok(Some(runs));
                }
                if card_writes_held() && !runs.is_empty() && at.is_multiple_of(4) && runs.iter().all(|&(r, m)| (r | m).is_multiple_of(4)) {
                    // Held back: the card takes the title's words where it
                    // holds the CPU side's, which takes them (no copy of
                    // their own: not counted in `left`).
                    let word = |b: &[u8], k: usize| u32::from_le_bytes([b[k], b[k + 1], b[k + 2], b[k + 3]]);
                    let mut words: HeldBack = Vec::with_capacity(runs.iter().map(|r| r.1 / 4).sum());
                    for &(r, m) in &runs {
                        words.extend((r..r + m).step_by(4).map(|k| [(at + k) as u32, word(held, k), word(title, k)]));
                    }
                    let me = self.card.as_ref().and_then(|c| c.me.get()).cloned().unwrap_or_default();
                    held_back_put(self.id, &me, lo / PAGE, words);
                    let was = crate::host::upcheck::on().then(|| held.to_vec());
                    for &(r, m) in &runs {
                        held[r..r + m].copy_from_slice(&title[r..r + m]);
                    }
                    if let Some(was) = was {
                        crate::host::upcheck::note_runs(self.id, at, &was, held, &runs, true);
                    }
                    return Ok(Some(Vec::new()));
                }
                if copies > 0 && left.fetch_sub(copies, Ordering::Relaxed) < copies {
                    return Err(());
                }
                let was = (!runs.is_empty() && crate::host::upcheck::noting(self.id, at, n)).then(|| held.to_vec());
                if !fused {
                    for &(r, m) in &runs {
                        held[r..r + m].copy_from_slice(&title[r..r + m]);
                    }
                }
                if let Some(was) = was {
                    crate::host::upcheck::note_runs(self.id, at, &was, held, &runs, true);
                }
                return Ok(Some(runs));
            }
            let runs = changed_runs(title, held);
            if !runs.is_empty() && self.one_sided() && crate::host::flightreads::on() {
                // What an earlier frame's flight still reads is not changed
                // under it ([`crate::host::flightreads`]).
                let hits = crate::host::flightreads::under(self.id, lo, lo + n);
                let (mut last, mut bytes) = (0, 0);
                for (a, b, fence) in hits {
                    let changed: usize = runs.iter().map(|&(r, m)| (lo + r + m).min(b).saturating_sub((lo + r).max(a))).sum();
                    if changed > 0 {
                        last = last.max(fence);
                        bytes += changed;
                    }
                }
                if last > 0 {
                    crate::host::flightreads::hold(last, bytes);
                }
            }
            // (Stores no refresh prints: what they touch is no longer known.)
            if let Some(prints) = self.prints.get().and_then(Option::as_ref) {
                for &(r, m) in &runs {
                    prints.forget(at + r, at + r + m);
                }
            }
            if let Some(mirror) = self.mirror.get().and_then(Option::as_ref) {
                for &(r, m) in &runs {
                    mirror.forget(at + r, at + r + m);
                }
            }
            for &(r, m) in &runs {
                // SAFETY: inside the copy's mapping. The card may be
                // writing the copy beside these bytes; they are
                // written here and nothing around them.
                unsafe { std::ptr::copy_nonoverlapping(title.as_ptr().add(r), self.data.add(at + r), m) };
                held[r..r + m].copy_from_slice(&title[r..r + m]);
            }
            Ok(Some(runs))
        })
    }

    /// At submission: copies what changed of `[address, address + len)`
    /// since it was last copied (all of it if the memory is not
    /// write-watched). Returns the bytes copied.
    pub(crate) fn update(&self, address: usize, len: usize) -> usize {
        // The title's alias pool, the card's alone (`VICTORY_ALIAS_POOL`).
        if crate::alias_pool::any()
            && let Some(bytes) = self.pool_refresh(address, len)
        {
            return bytes;
        }
        // `VICTORY_RECOMP_READBACK`: what memory only the GPU uses this
        // brings up whole is synced for the copy, if no write is seen there
        // meanwhile.
        let since = if crate::recomp_mem::mode() != 0 && self.place.is_none() {
            let (start, end) = (self.start as usize, (self.start + self.len) as usize);
            let (from, to) = (address.max(start), address.saturating_add(len).min(end));
            crate::recomp_mem::writes_seen(from, to).map(|since| (from, to, since))
        } else {
            None
        };
        // Streamed chunks this copy holds while final: the refresh's answer
        // kept, nothing asked (`crate::finals`, `VICTORY_FINALS`).
        let skipped = self.finals_skip(address, len);
        let bytes = if skipped {
            0
        } else if crate::resend::on() {
            // Why refreshes send bytes that did not change: their time by
            // where the copy is (`VICTORY_RESEND_CENSUS=1`).
            let t = std::time::Instant::now();
            let bytes = self.update_census(address, len);
            crate::resend::timed(self.census_kind(), t.elapsed().as_nanos() as u64);
            bytes
        } else {
            self.update_census(address, len)
        };
        if !skipped {
            self.finals_mark(address, len);
        }
        if let Some((from, to, since)) = since
            && matches!(self.watched.load(Ordering::Relaxed), 1 | GUARDED)
        {
            crate::recomp_mem::brought_up(self.id, from, to, since);
        }
        // (`VICTORY_ALIAS_POOL_CHECK=1` alone: what the pool's copies cost.)
        if crate::alias_pool::any() {
            crate::alias_pool::refreshed(self.start as usize, self.len as usize, bytes);
        }
        bytes
    }

    /// [`Shadow::update`] with the copies' census.
    fn update_census(&self, address: usize, len: usize) -> usize {
        if !crate::census::on() || self.place.is_some() {
            return self.update_counted(address, len);
        }
        // The copies' census (`VICTORY_COPY_CENSUS=1`): bytes copied by where
        // the copy is, and from a sampled refresh how many of them changed.
        let kind = self.census_kind();
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        let cap = if self.mapped { crate::census::SAMPLE_MAPPED } else { crate::census::SAMPLE_PC };
        let sample = (from < to && crate::census::sample_due()).then(|| {
            let n = (to - from).min(cap);
            // SAFETY: inside the copy's mapping; only read.
            let before = unsafe { std::slice::from_raw_parts(self.data.add(from - start), n) }.to_vec();
            (from - start, before)
        });
        let bytes = self.update_counted(address, len);
        crate::census::copied(kind, address as u64, bytes as u64);
        if let Some((at, before)) = sample
            && bytes != 0
        {
            // SAFETY: as above.
            let after = unsafe { std::slice::from_raw_parts(self.data.add(at), before.len()) };
            crate::census::sampled(kind, &before, after);
        }
        bytes
    }

    /// Where this copy is, for the copies' census ([`crate::census`]).
    pub(crate) fn census_kind(&self) -> usize {
        use crate::census::*;
        match (self.place.is_some(), self.mapped, self.card.is_some(), self.window) {
            (true, ..) => IN_PLACE,
            (_, true, ..) => BAR_WINDOW,
            (_, _, true, true) => CARD_WINDOW,
            (_, _, true, false) => CARD_BUFFER,
            (_, _, false, true) => PC_WINDOW,
            _ => PC_BUFFER,
        }
    }

    /// Why refreshes send bytes that did not change
    /// (`VICTORY_RESEND_CENSUS=1`, [`crate::resend`]): title memory
    /// `[from, to)` (inside the buffer) is about to be moved into the copy;
    /// `known`: pages the copy held before and the write watch says were
    /// written since; `unwatched`: memory nobody watches, copied whole.
    /// Otherwise each 64 KiB page of the run is one the refresh held whole
    /// (never taken) or only in part (which a copy can never note taken).
    fn resend_look(&self, from: usize, to: usize, known: bool, unwatched: bool) {
        use crate::resend::{FIRST, PARTIAL, UNWATCHED, WRITTEN};
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        if self.place.is_some() || from >= to {
            return;
        }
        let kind = self.census_kind();
        let Some(cap) = crate::resend::compare_cap(kind) else {
            return;
        };
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let mut left = cap;
        let mut at = from;
        while at < to {
            let next = ((at / PAGE + 1) * PAGE).min(to);
            let reason = if unwatched {
                UNWATCHED
            } else if known {
                WRITTEN
            } else if at > (at / PAGE * PAGE).max(start) || next < ((at / PAGE + 1) * PAGE).min(end) {
                PARTIAL
            } else {
                FIRST
            };
            let n = (next - at).min(left);
            let looked = n != 0
                && TITLE.with_borrow_mut(|title| {
                    title.resize(n, 0);
                    if !crate::host::read_into(at as *const u8, title) {
                        return false;
                    }
                    // SAFETY: inside the copy's mapping (`[from, to)` is
                    // inside the buffer); only read, before the refresh
                    // writes it.
                    let held = unsafe { std::slice::from_raw_parts(self.data.add(at - start).cast_const(), n) };
                    crate::resend::moving(kind, reason, self.id, at, next - at, title, held);
                    true
                });
            if !looked {
                crate::resend::moving(kind, reason, self.id, at, next - at, &[], &[]);
            }
            left -= n;
            at = next;
        }
    }

    /// [`Shadow::update`] without the census.
    fn update_counted(&self, address: usize, len: usize) -> usize {
        // In place: the card reads title memory itself.
        if self.place.is_some() {
            return 0;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return 0;
        }
        // From edsuuu/VI-BR-PORT 8f09bda62: no lock when no range is declared.
        let mut busy = self.pending_in(from, to);
        // Blocks the card owns are left out as these are (`crate::gpu_owned`).
        self.owned_out(from, to, &mut busy);
        // And synced memory only the GPU uses (`crate::recomp_mem`).
        self.synced_out(from, to, &mut busy);
        if !busy.is_empty() {
            // Around ranges shaders are writing: the gaps, each as below
            // (in the world most submissions have such ranges; copying the
            // gaps whole cost ~1 s per frame).
            busy.sort_unstable();
            if gaps_one_ask() {
                let mut gaps: Vec<(usize, usize)> = Vec::with_capacity(busy.len() + 1);
                let mut at = from;
                for (a, e) in busy {
                    if a > at {
                        gaps.push((at, a));
                    }
                    at = at.max(e);
                }
                if at < to {
                    gaps.push((at, to));
                }
                return match gaps.as_slice() {
                    [] => 0,
                    &[(a, b)] => self.update_free(a, b),
                    _ => self.update_free_gaps(&gaps),
                };
            }
            let (mut at, mut bytes) = (from, 0);
            for (a, e) in busy {
                if a > at {
                    bytes += self.update_free(at, a);
                }
                at = at.max(e);
            }
            if at < to {
                bytes += self.update_free(at, to);
            }
            return bytes;
        }
        self.update_free(from, to)
    }

    /// With blocks the card owns ([`crate::gpu_owned`]): their parts of
    /// `[from, to)` join `busy`, which a refresh leaves out (counted).
    fn owned_out(&self, from: usize, to: usize, busy: &mut Vec<(usize, usize)>) {
        if !self.has_owned() {
            return;
        }
        let owned = crate::gpu_owned::owned_runs(from, to);
        if !owned.is_empty() {
            crate::gpu_owned::note_skipped_refresh(owned.iter().map(|r| (r.1 - r.0) as u64).sum());
            busy.extend(owned);
        }
    }

    /// Whether all of `[from, to)` is memory only the GPU uses that this copy
    /// holds synced, and its refreshes are left out (`crate::recomp_mem`;
    /// not with `VICTORY_RECOMP_CHECK`, nor for memory nobody watches).
    /// `asking`: for the asking ahead (else a whole refresh); with
    /// `VICTORY_RECOMP_CHECK=1` what would be left out is counted
    /// (`crate::recomp_mem::would_left`).
    fn recomp_synced(&self, from: usize, to: usize, asking: bool) -> bool {
        if !matches!(self.watched.load(Ordering::Relaxed), 1 | GUARDED) {
            return false;
        }
        if !crate::recomp_mem::refreshes_left() {
            crate::recomp_mem::would_left(self.id, from, to, asking);
            return false;
        }
        crate::recomp_mem::all_synced(self.id, from, to)
    }

    /// With `VICTORY_RECOMP_READBACK`: the parts of `[from, to)` that are
    /// memory only the GPU uses this copy holds synced join `busy`, which a
    /// refresh leaves out (counted). With `VICTORY_RECOMP_CHECK` they are
    /// refreshed here instead (around `busy`), and what that copied counted:
    /// bytes the title wrote there, which leaving them out would have missed.
    fn synced_out(&self, from: usize, to: usize, busy: &mut Vec<(usize, usize)>) {
        if crate::recomp_mem::mode() == 0 || !matches!(self.watched.load(Ordering::Relaxed), 1 | GUARDED) {
            return;
        }
        let mut parts = Vec::new();
        if crate::recomp_mem::synced_parts(self.id, from, to, &mut parts) == 0 {
            return;
        }
        // Not where shaders' writes are pending (those are left out anyway).
        if !busy.is_empty() {
            busy.sort_unstable();
            parts = parts
                .into_iter()
                .flat_map(|(a, b)| {
                    let mut out = Vec::new();
                    let mut at = a;
                    for &(x, y) in busy.iter() {
                        if y <= at || x >= b {
                            continue;
                        }
                        if x > at {
                            out.push((at, x));
                        }
                        at = at.max(y);
                    }
                    if at < b {
                        out.push((at, b));
                    }
                    out
                })
                .collect();
        }
        let bytes: usize = parts.iter().map(|r| r.1 - r.0).sum();
        if bytes == 0 {
            return;
        }
        if crate::recomp_mem::refreshes_left() {
            crate::recomp_mem::refresh_left(bytes as u64);
        } else {
            // The check: each part compared with title memory before it is
            // refreshed (only what the title changed makes the skip wrong).
            let kind = if self.card.is_some() {
                "card"
            } else if self.mapped {
                "mapped"
            } else if self.window {
                "window"
            } else {
                "buffer"
            };
            let guarded = self.watched.load(Ordering::Relaxed) == GUARDED;
            for &(a, b) in &parts {
                let changed = self.recomp_compare(a, b);
                let moved = self.update_free(a, b);
                crate::recomp_mem::checked_part(self.id, kind, guarded, a, b, moved as u64, changed);
            }
            crate::recomp_mem::checked(bytes as u64);
        }
        busy.extend(parts);
    }

    /// `VICTORY_RECOMP_CHECK=1`: title memory `[from, to)` (inside the
    /// buffer, where no shader writes) compared with the copy's CPU side,
    /// which holds what the last refresh took there: the bytes that differ
    /// and the addresses `[first, last)` they lie in. `None` where the CPU
    /// side may hold other than title bytes (a window in card memory the CPU
    /// maps, which shaders write; bytes a plain side never stored) or a page
    /// of title memory is not there.
    fn recomp_compare(&self, from: usize, to: usize) -> Option<(u64, usize, usize)> {
        let start = self.start as usize;
        if self.data.is_null() || self.place.is_some() || from >= to || from < start || to > start + self.len as usize {
            return None;
        }
        if self.mapped && self.card.is_none() {
            return None;
        }
        if self.zero_side().is_some_and(|side| !side.all_stored(from - start, to - from)) {
            return None;
        }
        let mut title = vec![0u8; to - from];
        if !crate::host::read_into(from as *const u8, &mut title) {
            return None;
        }
        // SAFETY: inside the copy's mapping (checked above).
        let ours = unsafe { std::slice::from_raw_parts(self.data.add(from - start).cast_const(), to - from) };
        let Some(first) = first_difference(&title, ours) else {
            return Some((0, 0, 0));
        };
        let last = last_difference(&title, ours).unwrap_or(first);
        let bytes = title[first..=last].iter().zip(&ours[first..=last]).filter(|(x, y)| x != y).count();
        Some((bytes as u64, from + first, from + last + 1))
    }

    /// `VICTORY_RECOMP_READBACK`: what shaders write in `[address, address +
    /// len)` and the title's CPU does not read back stays on the card;
    /// whether all of it was so dealt with (else it is declared as before).
    fn recomp_leaves(self: &Arc<Self>, list: &HostList, address: u64, len: u64) -> bool {
        let watched = matches!(self.watched.load(Ordering::Relaxed), 1 | GUARDED);
        let whole = (!self.window).then_some((self.start, self.start + self.len));
        // (`VICTORY_RECOMP_LAND`: whether this copy alone holds an
        // allocation: every host copy holding some of it, ours counted once
        // whatever map it is in.)
        let own = (self.start, self.start + self.len);
        let sole = |a: u64, b: u64| {
            let mut held = copies_in(a, b);
            held.sort_unstable();
            held.dedup_by_key(|h| (h.0, h.1));
            held.iter().all(|h| (h.0, h.1) == own)
        };
        match crate::recomp_mem::landing(address, len, whole, watched, self.card.is_some(), self.id, &sole) {
            crate::recomp_mem::Landing::Whole => false,
            crate::recomp_mem::Landing::Left(stores) => {
                // What the title writes in the copy's pages goes up as the
                // dwords it changed, as for the write-combined rule (not
                // needed in pages of memory only the GPU uses).
                if stores {
                    self.keep_stores();
                }
                true
            }
            crate::recomp_mem::Landing::Parts(parts, stores) => {
                if stores {
                    self.keep_stores();
                }
                for (a, b) in parts {
                    if crate::host::upcheck::on() {
                        crate::host::upcheck::asked(self.id, a as usize, (b - a) as usize, true);
                    }
                    list.defer_gpu_write(self, a as usize, (b - a) as usize);
                }
                true
            }
        }
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would copy
    /// nothing, and knows it without asking anything
    /// (`crate::watch::nothing_new`). `false` if it would have to ask.
    ///
    /// With stamps ([`crate::watch::stamps_on`]) a yes stamps the range
    /// ([`Shadow::fresh`]); the first yes puts the copy in the journal's
    /// index of stamps instead. With `VICTORY_REFRESH_CHECK=1` some of the
    /// yeses are compared with title memory ([`Shadow::skip_check`]).
    pub(crate) fn nothing_new(&self, address: usize, len: usize) -> bool {
        // The title's alias pool, the card's alone (`VICTORY_ALIAS_POOL`).
        if crate::alias_pool::any()
            && let Some(same) = self.pool_same(address, len)
        {
            return same;
        }
        // Streamed chunks this copy holds while final (`crate::finals`).
        if self.finals_skip(address, len) {
            return true;
        }
        let same = self.looks_same(address, len);
        if same {
            self.skip_check(address, len, Skip::Journal);
        }
        same
    }

    /// `[address, address + len)` clipped to the copy, if it may meet a
    /// final range (`crate::finals`).
    fn finals_range(&self, address: usize, len: usize) -> Option<(usize, usize)> {
        if self.place.is_some() {
            return None;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), address.saturating_add(len).min(end));
        crate::finals::touches(from, to).then_some((from, to))
    }

    /// Whether a refresh of `[address, address + len)` may be left out: it
    /// lies in streamed chunks' final ranges whose parts the copy holds
    /// (`crate::finals::skip`).
    fn finals_skip(&self, address: usize, len: usize) -> bool {
        self.finals_range(address, len).is_some_and(|(from, to)| crate::finals::skip(&self.finals, from, to))
    }

    /// After a refresh of `[address, address + len)`: if it lies in final
    /// ranges, all of its blocks are known clean by their bits and the
    /// refresh, asked again, would copy nothing with nothing asked, the copy
    /// holds it (`crate::finals::mark`; the ranges looked at first, the
    /// bits next, the answer last).
    fn finals_mark(&self, address: usize, len: usize) {
        let Some((from, to)) = self.finals_range(address, len) else {
            return;
        };
        if !crate::finals::may_mark(&self.finals, from, to) {
            return;
        }
        let Some(before) = crate::finals::before(from, to) else {
            return;
        };
        let published = crate::watch::published_range(from, to);
        let same = published && self.looks_same(from, to - from);
        crate::finals::mark(&self.finals, from, to, Some(before), published, same);
    }

    /// [`Shadow::nothing_new`], unchecked.
    fn looks_same(&self, address: usize, len: usize) -> bool {
        if self.place.is_some() {
            return true;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return true;
        }
        if !matches!(self.watched.load(Ordering::Relaxed), 1 | GUARDED) {
            return false;
        }
        // Synced memory only the GPU uses (`VICTORY_RECOMP_READBACK`).
        if crate::recomp_mem::mode() != 0 && self.recomp_synced(from, to, false) {
            crate::recomp_mem::refresh_left((to - from) as u64);
            return true;
        }
        // Around ranges shaders are writing the refresh asks gap by gap.
        if self.writes_pending_in(from, to) {
            return false;
        }
        let stamps = crate::watch::stamps_on();
        if lockfree_refresh() {
            // The notes from their mirror, what was written from the
            // journal's (see `Marks`).
            let ranged = self.marks.ranged(from, to);
            let same = crate::watch::nothing_new_unlocked(
                from,
                to,
                start / PAGE,
                &self.marks.pages,
                ranged,
                stamps.then_some((&self.stamp, start)),
            );
            LOCKFREE[0].fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            if same {
                use crate::copystat::{C, add};
                add(C::Checked, (to - from) as u64);
                add(C::Unchanged, (to - from) as u64);
            }
            if same && stamps && !self.stamp.registered() {
                crate::watch::stamp_register(&self.stamp, start, end);
            }
            return same;
        }
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let (slots, memo) = copied.ranged_parts(from, to);
        let same = crate::watch::nothing_new(from, to, start / PAGE, &copied.pages, slots.max(memo), stamps.then_some((&self.stamp, start)));
        #[cfg(not(feature = "diagnostics"))]
        let _ = slots;
        // What the memo alone answered (8ab3c0342c's count). Diagnostics
        // only: the count looks again with the slots alone (From
        // trustno1-coder/VIctory-NVIDIA 7ada6b2745).
        #[cfg(feature = "diagnostics")]
        if same && memo > slots && !crate::watch::nothing_new(from, to, start / PAGE, &copied.pages, slots, None) {
            MEMO_SAVED[0].fetch_add(1, Ordering::Relaxed);
            MEMO_SAVED[1].fetch_add((to - from) as u64, Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        if same {
            use crate::copystat::{C, add};
            add(C::Checked, (to - from) as u64);
            add(C::Unchanged, (to - from) as u64);
        }
        // (The copy's lock let go first: the index takes the journal alone.)
        drop(copied);
        if same && stamps && !self.stamp.registered() {
            crate::watch::stamp_register(&self.stamp, start, end);
        }
        same
    }

    /// Whether a refresh of `[address, address + len)` is known to copy
    /// nothing by the copy's stamp alone (`VICTORY_REFRESH_STAMPS`): the
    /// stamp holds the range, so no note of the journal came for it since a
    /// look found nothing new there; and the journal is whole for the range
    /// now (its blocks' bits, its owner, or the submission's standing asking
    /// `standing`), as [`Shadow::nothing_new`] asks. No lock of the copy or
    /// the journal is taken.
    ///
    /// Unlike [`Shadow::nothing_new`] it says yes under shader writes:
    /// [`Shadow::update`] never writes the ranges shaders write, and around
    /// them would copy only pages with a note newer than the copy's, of
    /// which the stamp says there is none.
    pub(crate) fn fresh(&self, address: usize, len: usize, standing: &crate::watch::Standing) -> bool {
        if self.place.is_some() {
            return true;
        }
        // The title's alias pool, the card's alone (`VICTORY_ALIAS_POOL`).
        if crate::alias_pool::any()
            && let Some(same) = self.pool_same(address, len)
        {
            return same;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return true;
        }
        if !matches!(self.watched.load(Ordering::Relaxed), 1 | GUARDED) || !self.stamp.covers(from - start, to - start) {
            return false;
        }
        let known = crate::watch::journal_whole(from, to, standing);
        if known {
            crate::watch::STAMPS[0].fetch_add(1, Ordering::Relaxed);
            if refresh_checking() {
                // Whether the journal says so too, as without stamps.
                let journal = self.looks_same(address, len);
                self.skip_check(address, len, if journal { Skip::StampAndJournal } else { Skip::StampAlone });
            }
        }
        known
    }

    /// Whether the copy's stamp holds offsets `[from, to)`.
    #[cfg(test)]
    pub(crate) fn stamped(&self, from: usize, to: usize) -> bool {
        self.stamp.covers(from, to)
    }

    /// Diagnostic (`VICTORY_REFRESH_CHECK=1`; off by default): a refresh of
    /// `[address, address + len)` is left out as known to copy nothing (by
    /// the journal, [`Shadow::nothing_new`], or by the copy's stamp,
    /// [`Shadow::fresh`], `kind`). The copy's bytes there, but for ranges
    /// shaders may be writing, are compared with title memory (a megabyte at
    /// most, a part that moves on each time beyond that; of a window the CPU
    /// maps in the card's memory, a sample; of the skips the journal would
    /// make as well, one in [`Skip::SAMPLE`]). A 64 KiB block of the copy
    /// that differs at three such looks with none between that found it the
    /// same was changed with nothing to tell of it: said.
    ///
    /// A block that differs where a write came after the last asking (the
    /// kernel's watch of each 4 KiB that differs is set, asked without its
    /// reset, or the journal noted the block since the copy took it;
    /// [`crate::watch::written_since_asked`]) is a write of the title's after
    /// the submission's asking, which the next asking finds: counted apart,
    /// and its looks in a row start again. The title writes beside our line
    /// thread, a frame ahead of it: a block it writes again and again (a
    /// ring of per-draw data in a window, a buffer it fills each frame)
    /// differed at every look, and three such looks, refreshed in between,
    /// were said stale though no write was missed.
    fn skip_check(&self, address: usize, len: usize, kind: Skip) {
        use std::collections::HashMap;
        let testing = skip_check_testing();
        if !refresh_checking() && !testing {
            return;
        }
        const MOST: usize = 1 << 20;
        static TURN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        static SAMPLED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        // Per copy, its blocks found differing: at how many looks in a row.
        static DIFFERING: Mutex<Option<HashMap<u64, HashMap<usize, u32>>>> = Mutex::new(None);
        static SAID: AtomicU64 = AtomicU64::new(0);
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let start = self.start as usize;
        let (from, to) = (address.max(start), (address + len).min(start + self.len as usize));
        if from >= to || self.place.is_some() {
            return;
        }
        if kind == Skip::StampAlone {
            SKIP_CHECKED[4].fetch_add(1, Ordering::Relaxed);
        } else if !SAMPLED.fetch_add(1, Ordering::Relaxed).is_multiple_of(Skip::SAMPLE) && !testing {
            return;
        }
        let (from, to) = if to - from > MOST {
            let at = from + TURN.fetch_add(MOST, Ordering::Relaxed) % (to - from - MOST + 1);
            (at, at + MOST)
        } else {
            (from, to)
        };
        let mut busy: Vec<(usize, usize)> =
            self.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().copied().filter(|&(a, e)| a < to && e > from).collect();
        busy.sort_unstable();
        let runs_pending = !busy.is_empty();
        // The runs outside shader writes.
        let mut runs = Vec::new();
        let mut at = from;
        for (a, e) in busy {
            if a > at {
                runs.push((at, a));
            }
            at = at.max(e);
        }
        if at < to {
            runs.push((at, to));
        }
        // A window in the card's memory that the CPU maps (resizable BAR) is
        // read over the bus, uncached: of it the first 64 bytes of each 4 KiB.
        let (step, sample) = if self.mapped { (4096, 64) } else { (PAGE, PAGE) };
        let (mut same, mut differ) = (Vec::new(), Vec::new());
        TITLE.with_borrow_mut(|title| {
            for &(a, e) in &runs {
                let mut at = a;
                while at < e {
                    let next = ((at / step + 1) * step).min(e);
                    let n = (next - at).min(sample);
                    title.resize(n, 0);
                    if crate::host::read_into(at as *const u8, &mut title[..n]) {
                        // SAFETY: `[at, next)` lies in the copy, inside its
                        // mapping; no shader's range holds it.
                        let held = unsafe { std::slice::from_raw_parts(self.data.add(at - start).cast_const(), n) };
                        SKIP_CHECKED[1].fetch_add(n as u64, Ordering::Relaxed);
                        if held == &title[..n] { same.push(at / PAGE) } else { differ.push((at / PAGE, at, first_difference(held, &title[..n]))) }
                    }
                    at = next;
                }
            }
        });
        SKIP_CHECKED[0].fetch_add(1, Ordering::Relaxed);
        // (A sampled block once, differing if any sample of it differs.)
        differ.dedup_by_key(|d| d.0);
        same.dedup();
        same.retain(|block| !differ.iter().any(|d| d.0 == *block));
        if same.is_empty() && differ.is_empty() {
            return;
        }
        // Of each block that differs: the first 4 KiB of it that differs
        // with no write since the last asking to explain it (`None`: all
        // explained), the copy's mark for it, the journal's last note of it,
        // and whether the kernel (or the guards) could tell. (Before the
        // map's lock: it reads title memory and asks the kernel.)
        let explained: Vec<(Option<usize>, u64, u64, bool)> =
            differ.iter().map(|&(block, _, _)| self.differing_unexplained(block, from, to, &runs)).collect();
        let mut map = DIFFERING.lock().unwrap_or_else(|e| e.into_inner());
        let map = map.get_or_insert_with(Default::default);
        let blocks = map.entry(self.id).or_default();
        for block in same {
            blocks.remove(&block);
        }
        if kind == Skip::StampAlone && !differ.is_empty() {
            SKIP_CHECKED[5].fetch_add(1, Ordering::Relaxed);
            // Whether the journal knew of a write the copy had not taken
            // (then the stamp was wrong) or not (the title wrote after the
            // submission's asking, which the next one finds).
            static TOLD: AtomicU64 = AtomicU64::new(0);
            if TOLD.fetch_add(1, Ordering::Relaxed) < 32 {
                let (block, at, first) = differ[0];
                let (taken, ranged) = {
                    let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                    (copied.pages.get(block - start / PAGE).copied(), copied.ranged(from, to))
                };
                tracing::info!(
                    copy = self.id,
                    copy_start = format_args!("{start:#x}"),
                    copy_bytes = self.len,
                    refreshed = format_args!("{from:#x}..{to:#x}"),
                    address = format_args!("{at:#x}"),
                    first_difference = ?first.map(|d| format!("{:#x}", at + d)),
                    journal = crate::watch::last_write(block),
                    taken,
                    ranged,
                    shader_writes = runs_pending,
                    "a refresh left out by its stamp alone differed from title memory (VICTORY_REFRESH_CHECK=1)"
                );
            }
        }
        for ((block, at, first), (unexplained, mark, journal, told)) in differ.into_iter().zip(explained) {
            let Some(page) = unexplained else {
                // A write since the last asking: the next one takes it.
                SKIP_CHECKED[6].fetch_add(1, Ordering::Relaxed);
                skip_check_counted(false);
                blocks.remove(&block);
                continue;
            };
            let times = blocks.entry(block).or_insert(0);
            *times += 1;
            if *times == 1 {
                SKIP_CHECKED[2].fetch_add(1, Ordering::Relaxed);
            }
            if *times == 3 {
                SKIP_CHECKED[3].fetch_add(1, Ordering::Relaxed);
                skip_check_counted(true);
                let said = SAID.fetch_add(1, Ordering::Relaxed) + 1;
                if said <= 64 || said.is_power_of_two() {
                    tracing::warn!(
                        said,
                        skipped_by = ?kind,
                        copy = self.id,
                        copy_start = format_args!("{start:#x}"),
                        copy_bytes = self.len,
                        address = format_args!("{at:#x}"),
                        first_difference = ?first.map(|d| format!("{:#x}", at + d)),
                        stamped = self.stamp.registered(),
                        watched = self.watched.load(Ordering::Relaxed),
                        on_the_card = self.card.is_some(),
                        window = self.window,
                        page = format_args!("{page:#x}"),
                        mark,
                        journal,
                        kernel_asked = told,
                        shaders_write = self.written.load(Ordering::Relaxed),
                        "a refresh left out as copying nothing left a host copy stale, three times in a row (VICTORY_REFRESH_CHECK=1)"
                    );
                }
            }
        }
        if blocks.is_empty() {
            map.remove(&self.id);
        }
    }

    /// For [`Shadow::skip_check`]: of 64 KiB block `block`, looked at in
    /// `runs` (title addresses inside `[from, to)`), the first 4 KiB page
    /// (its title address) whose bytes in the copy differ from title memory
    /// with no write since the last asking to explain it (`None`: every one
    /// that differs is explained, or none differs now); the copy's mark for
    /// the block (its page's asking, or a range's that holds `[from, to)`);
    /// the journal's last note of it; whether the kernel or the guards could
    /// tell ([`crate::watch::written_since_asked`]). A note newer than the
    /// mark explains all of the block: the next refresh copies it.
    fn differing_unexplained(&self, block: usize, from: usize, to: usize, runs: &[(usize, usize)]) -> (Option<usize>, u64, u64, bool) {
        let start = self.start as usize;
        let mark = {
            let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
            copied.pages.get(block - start / PAGE).copied().unwrap_or(0).max(copied.ranged(from, to))
        };
        let journal = crate::watch::last_write(block);
        let (lo, hi) = ((block * PAGE).max(from), ((block + 1) * PAGE).min(to));
        if lo >= hi {
            return (None, mark, journal, false);
        }
        let (k_lo, k_hi) = (lo / KERNEL_PAGE * KERNEL_PAGE, hi.div_ceil(KERNEL_PAGE) * KERNEL_PAGE);
        let written = crate::watch::written_since_asked(k_lo, k_hi - k_lo);
        let told = written.is_some();
        if journal > mark {
            return (None, mark, journal, told);
        }
        let mut title = vec![0u8; KERNEL_PAGE];
        for (i, page) in (k_lo..k_hi).step_by(KERNEL_PAGE).enumerate() {
            let differs = runs.iter().any(|&(a, e)| {
                let (a, e) = (a.max(page).max(lo), e.min(page + KERNEL_PAGE).min(hi));
                if a >= e {
                    return false;
                }
                let n = e - a;
                if !crate::host::read_into(a as *const u8, &mut title[..n]) {
                    return false;
                }
                // SAFETY: `[a, e)` lies in the copy, inside its mapping (the
                // runs are, as `skip_check` read them).
                let held = unsafe { std::slice::from_raw_parts(self.data.add(a - start).cast_const(), n) };
                held != &title[..n]
            });
            if differs && !written.as_ref().is_some_and(|w| w.get(i).copied().unwrap_or(false)) {
                return (Some(page), mark, journal, told);
            }
        }
        (None, mark, journal, told)
    }

    /// What [`Shadow::nothing_new`] of `[from, to)` reads under this copy's
    /// locks: the answer, or the range cut to the buffer with its pages'
    /// notes from `copied`, for [`nothing_new_all`] to answer with others'.
    /// Notes copied out can only be older than the copy's, so the answer can
    /// only be `false` more often. From trustno1-coder/VIctory-NVIDIA
    /// c2121de9b.
    fn new_look(&self, from: usize, to: usize) -> Result<(usize, usize, Vec<u64>, u64), bool> {
        if self.place.is_some() {
            return Err(true);
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from >= to {
            return Err(true);
        }
        if !matches!(self.watched.load(Ordering::Relaxed), 1 | GUARDED) {
            return Err(false);
        }
        // Synced memory only the GPU uses (`VICTORY_RECOMP_READBACK`).
        if crate::recomp_mem::mode() != 0 && self.recomp_synced(from, to, false) {
            crate::recomp_mem::refresh_left((to - from) as u64);
            return Err(true);
        }
        if self.writes_pending_in(from, to) {
            return Err(false);
        }
        let (first, last, base) = (from / PAGE, to.div_ceil(PAGE), start / PAGE);
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let Some(taken) = first.checked_sub(base).and_then(|at| copied.pages.get(at..last - base)) else {
            return Err(false);
        };
        Ok((from, to, taken.to_vec(), copied.ranged(from, to)))
    }

    /// [`Shadow::update_free`] of several gaps (in order, apart) around
    /// ranges shaders are writing, with one asking of the write watch for the
    /// span from the first gap's start to the last one's end, whose pages are
    /// then cut per gap ([`gaps_one_ask`]). From trustno1-coder/VIctory-NVIDIA
    /// dc66b9b787 (PR #2656, 0x4e454f), via ByBogdy/victory-bogdy c911af088e.
    fn update_free_gaps(&self, gaps: &[(usize, usize)]) -> usize {
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            return gaps.iter().map(|&(a, b)| self.update_free(a, b)).sum();
        }
        let (span_from, span_to) = (gaps[0].0, gaps[gaps.len() - 1].1);
        let refreshed = crate::watch::writes_with(span_from, span_to, true, |now, written| {
            let prev = self.watched.load(Ordering::Relaxed);
            let next = if prev == GUARDED || crate::watch::guarded(span_from, span_to) { GUARDED } else { 1 };
            if next != prev {
                self.watched.store(next, Ordering::Relaxed);
            }
            let mut total = 0;
            for &(from, to) in gaps {
                let (first, last) = (from / PAGE, to.div_ceil(PAGE));
                let lo = written.partition_point(|&(p, _)| p < first);
                let hi = written.partition_point(|&(p, _)| p < last);
                let copied = self.copy_stale(from, to, now, &written[lo..hi]);
                total += copied;
                self.refresh_check(from, to);
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
                }
            }
            total
        });
        match refreshed {
            Some(copied) => {
                GAPS_ONE[0].fetch_add(1, Ordering::Relaxed);
                GAPS_ONE[1].fetch_add(gaps.len() as u64 - 1, Ordering::Relaxed);
                copied
            }
            // Not answered for the span: each gap as before.
            None => gaps.iter().map(|&(a, b)| self.update_free(a, b)).sum(),
        }
    }

    /// [`Shadow::update`] of `[from, to)` (inside the buffer) where no
    /// shader writes.
    fn update_free(&self, from: usize, to: usize) -> usize {
        if self.watched.load(Ordering::Relaxed) != NOT_WATCHED {
            // (The notes in a list this thread keeps: `watch::notes_kept`,
            // From edsuuu/VI-BR-PORT ca53e8401.)
            let refreshed = crate::watch::writes_with(from, to, true, |now, written| {
                // (A range whose blocks rest after a write has no guard now.)
                // From trustno1-coder/VIctory-NVIDIA f37bf0997: stored only
                // when it changes (the line stays shared between threads).
                let prev = self.watched.load(Ordering::Relaxed);
                let next = if prev == GUARDED || crate::watch::guarded(from, to) { GUARDED } else { 1 };
                if next != prev {
                    self.watched.store(next, Ordering::Relaxed);
                }
                let copied = self.copy_stale(from, to, now, written);
                self.refresh_check(from, to);
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
                }
                copied
            });
            if let Some(copied) = refreshed {
                return copied;
            }
            self.watched.store(NOT_WATCHED, Ordering::Relaxed);
        }
        self.update_unwatched(from, to)
    }

    /// [`Shadow::update`] planned instead of done, for a flush that copies
    /// all of its refreshes in one dispatch ([`copy_spread`]): the copies it
    /// would make of `[address, address + len)` ([`Refreshed`]), and the
    /// bytes it copied here already (memory no write watch answers for, and
    /// every refresh while a census or `VICTORY_RESEND_CENSUS` looks at
    /// them, as [`Shadow::update`] does). From zortos293/XSEmu 84f86a1822.
    pub(crate) fn plans(&self, address: usize, len: usize) -> (Vec<Refreshed<'_>>, usize) {
        let mut plans = Vec::new();
        // In place: the card reads title memory itself.
        if self.place.is_some() {
            return (plans, 0);
        }
        // The title's alias pool, the card's alone (`VICTORY_ALIAS_POOL`).
        if crate::alias_pool::any()
            && let Some(bytes) = self.pool_refresh(address, len)
        {
            return (plans, bytes);
        }
        if crate::resend::on() || crate::census::on() {
            return (plans, self.update(address, len));
        }
        // Streamed chunks this copy holds while final (`crate::finals`).
        if self.finals_skip(address, len) {
            return (plans, 0);
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return (plans, 0);
        }
        let mut busy = self.pending_in(from, to);
        // (Blocks the card owns: as in `update_counted`.)
        self.owned_out(from, to, &mut busy);
        self.synced_out(from, to, &mut busy);
        if busy.is_empty() {
            let copied = self.plan_free(from, to, &mut plans);
            return (plans, copied);
        }
        // Around ranges shaders are writing: the gaps, each as below.
        busy.sort_unstable();
        if gaps_one_ask() {
            let mut gaps: Vec<(usize, usize)> = Vec::with_capacity(busy.len() + 1);
            let mut at = from;
            for (a, e) in busy {
                if a > at {
                    gaps.push((at, a));
                }
                at = at.max(e);
            }
            if at < to {
                gaps.push((at, to));
            }
            let copied = match gaps.as_slice() {
                [] => 0,
                &[(a, b)] => self.plan_free(a, b, &mut plans),
                _ => self.plan_free_gaps(&gaps, &mut plans),
            };
            return (plans, copied);
        }
        let (mut at, mut copied) = (from, 0);
        for (a, e) in busy {
            if a > at {
                copied += self.plan_free(at, a, &mut plans);
            }
            at = at.max(e);
        }
        if at < to {
            copied += self.plan_free(at, to, &mut plans);
        }
        (plans, copied)
    }

    /// [`Shadow::plan_free`] of several gaps with one asking for their span,
    /// as [`Shadow::update_free_gaps`] (`VICTORY_GAPS_ONE_ASK=1`).
    fn plan_free_gaps<'a>(&'a self, gaps: &[(usize, usize)], plans: &mut Vec<Refreshed<'a>>) -> usize {
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            return gaps.iter().map(|&(a, b)| self.plan_free(a, b, plans)).sum();
        }
        let (span_from, span_to) = (gaps[0].0, gaps[gaps.len() - 1].1);
        let planned = crate::watch::writes_with(span_from, span_to, true, |now, written| {
            let prev = self.watched.load(Ordering::Relaxed);
            let next = if prev == GUARDED || crate::watch::guarded(span_from, span_to) { GUARDED } else { 1 };
            if next != prev {
                self.watched.store(next, Ordering::Relaxed);
            }
            let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
            gaps.iter()
                .map(|&(from, to)| {
                    let (first, last) = (from / PAGE, to.div_ceil(PAGE));
                    let lo = written.partition_point(|&(p, _)| p < first);
                    let hi = written.partition_point(|&(p, _)| p < last);
                    let mut plan = self.plan_stale(&mut copied, from, to, now, &written[lo..hi], true);
                    plan.flush = true;
                    plan
                })
                .collect::<Vec<_>>()
        });
        match planned {
            Some(made) => {
                GAPS_ONE[0].fetch_add(1, Ordering::Relaxed);
                GAPS_ONE[1].fetch_add(gaps.len() as u64 - 1, Ordering::Relaxed);
                plans.extend(made);
                0
            }
            None => gaps.iter().map(|&(a, b)| self.plan_free(a, b, plans)).sum(),
        }
    }

    /// [`Shadow::plans`] of `[from, to)` (inside the buffer) where no shader
    /// writes, as [`Shadow::update_free`] asks it.
    fn plan_free<'a>(&'a self, from: usize, to: usize, plans: &mut Vec<Refreshed<'a>>) -> usize {
        if self.watched.load(Ordering::Relaxed) != NOT_WATCHED {
            let planned = crate::watch::writes_with(from, to, true, |now, written| {
                let prev = self.watched.load(Ordering::Relaxed);
                let next = if prev == GUARDED || crate::watch::guarded(from, to) { GUARDED } else { 1 };
                if next != prev {
                    self.watched.store(next, Ordering::Relaxed);
                }
                let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                let mut plan = self.plan_stale(&mut copied, from, to, now, written, true);
                plan.flush = true;
                plan
            });
            if let Some(plan) = planned {
                plans.push(plan);
                return 0;
            }
            self.watched.store(NOT_WATCHED, Ordering::Relaxed);
        }
        self.update_unwatched(from, to)
    }

    /// [`Shadow::update_free`] of memory the write watch does not answer for.
    fn update_unwatched(&self, from: usize, to: usize) -> usize {
        let volume = self.volume_before(&[(from, to, true)], true);
        let bytes = self.update_unwatched_counted(from, to);
        self.volume_after(volume, Some(bytes), 1);
        bytes
    }

    /// [`Shadow::update_unwatched`], without `crate::volume`'s count.
    fn update_unwatched_counted(&self, from: usize, to: usize) -> usize {
        // From voidopcode/vilocity 9dfacff1b
        if self.card.is_some() && self.title_cannot_write && unwatched_changes() && !crate::host::upcheck::on() {
            return self.copy_changed(from, to);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::WholeBytes, (to - from) as u64);
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        if crate::resend::on() {
            crate::resend::decided(self.census_kind(), crate::resend::UNWATCHED, (to - from) as u64);
            self.resend_look(from, to, false, true);
        }
        self.copy(from, to);
        #[cfg(feature = "diagnostics")]
        crate::copystat::whole(from, to - from, started.elapsed().as_micros() as u64);
        to - from
    }

    /// Diagnostic (`VICTORY_REFRESH_CHECK=1`; off by default): after a
    /// refresh of `[from, to)` that trusted the write watch or the guards,
    /// the first 256 bytes of every 64 KiB block of it are read from title
    /// memory and compared with the copy. A block that differs on three
    /// refreshes in a row was changed with nothing to tell of it (a write
    /// through another view of its pages, as DirectStorage's page
    /// destinations make) and the card reads old bytes there: said with
    /// the copy and the address. One that differs once is a write of the
    /// title's that arrived between the refresh and the look.
    fn refresh_check(&self, from: usize, to: usize) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_CHECK").is_some_and(|v| v == "1")) {
            return;
        }
        const SAMPLE: usize = 256;
        // Blocks found differing: how many refreshes in a row.
        static DIFFERING: Mutex<Option<std::collections::HashMap<usize, u32>>> = Mutex::new(None);
        static SAID: AtomicU64 = AtomicU64::new(0);
        let start = self.start as usize;
        let mut title = [0u8; SAMPLE];
        let mut at = from;
        while at < to {
            let n = SAMPLE.min(to - at);
            if crate::host::read_into(at as *const u8, &mut title[..n]) {
                // SAFETY: `[from, to)` lies inside the buffer (`update`),
                // so these bytes are inside the copy's mapping.
                let copy = unsafe { std::slice::from_raw_parts(self.data.add(at - start).cast_const(), n) };
                let mut map = DIFFERING.lock().unwrap_or_else(|e| e.into_inner());
                let map = map.get_or_insert_with(Default::default);
                if copy == &title[..n] {
                    map.remove(&at);
                } else {
                    let times = map.entry(at).or_insert(0);
                    *times += 1;
                    if *times == 3 {
                        let said = SAID.fetch_add(1, Ordering::Relaxed) + 1;
                        if said <= 64 || said.is_power_of_two() {
                            tracing::warn!(
                                said,
                                copy = self.id,
                                copy_start = format_args!("{start:#x}"),
                                copy_bytes = self.len,
                                address = format_args!("{at:#x}"),
                                refreshed = format_args!("{from:#x}..{to:#x}"),
                                on_the_card = self.card.is_some(),
                                window = self.window,
                                "a host copy of title memory is stale after its refresh, three times in a row:                                  the memory changed with nothing to tell of it (VICTORY_REFRESH_CHECK=1)"
                            );
                        }
                    }
                }
            }
            // The first bytes of the next 64 KiB block.
            at = (at / PAGE + 1) * PAGE;
        }
    }

    /// Copies the pages of `[from, to)` written after their last copy
    /// (`written`: last writes by page, in page order; `now`: this
    /// asking), whole pages within the buffer.
    ///
    /// Under the copy's lock from the plan to the marks; with [`copy_spread`]
    /// the lock is let go while the bytes are copied, and the marks are
    /// published after they are in ([`Refreshed::settle`]).
    fn copy_stale(&self, from: usize, to: usize, now: u64, written: &[(usize, u64)]) -> usize {
        if copy_spread() {
            let plan = {
                let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                self.plan_stale(&mut copied, from, to, now, written, true)
            };
            let bytes = if plan.runs.is_empty() { 0 } else { self.take_all(&plan.runs, true) };
            plan.settle();
            return bytes;
        }
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let plan = self.plan_stale(&mut copied, from, to, now, written, false);
        let bytes = if plan.runs.is_empty() { 0 } else { self.take_all(&plan.runs, false) };
        self.settle_into(&mut copied, &plan, &[]);
        bytes
    }

    /// The copies [`Shadow::copy_stale`] makes of `[from, to)`, planned
    /// under the copy's lock `copied` without copying ([`Refreshed`]). With
    /// `flying` the pages the runs touch are noted in [`Copied::flying`]: the
    /// lock is let go before they are copied. From zortos293/XSEmu 84f86a1822.
    fn plan_stale<'a>(
        &'a self,
        copied: &mut Copied,
        from: usize,
        to: usize,
        now: u64,
        written: &[(usize, u64)],
        flying: bool,
    ) -> Refreshed<'a> {
        let base = self.start as usize / PAGE;
        let mut writes = written.iter().peekable();
        // Whole pages taken, noted once the bytes are in (as before under
        // the lock that the readers of the notes take; with `copy_spread`
        // after it was let go and taken again).
        let mut stamp: Vec<usize> = Vec::new();
        // Pages the range holds in part are never noted in `copied`, and
        // were copied again at every refresh of the range, written or not:
        // of the heap's buffer views alone two ends for each of 4,400
        // copies, every frame. A range that was taken whole, and not written
        // since, is as it was.
        let (ranged, ranged_slots) = if crate::watch::light() {
            let (slots, memo) = copied.ranged_parts(from, to);
            (slots.max(memo), slots)
        } else {
            (0, 0)
        };
        // Bytes the memo keeps from being copied in this refresh: of pages
        // the two slots alone would have had copied ([`MEMO_SAVED`]).
        let mut memo_kept = 0usize;
        let (mut runs, mut run) = (Vec::new(), None::<(usize, bool)>);
        // Pages taken before and written since: in the order of their runs.
        let mut again_at: Vec<(usize, u64)> = Vec::new();
        let last = (to - 1) / PAGE;
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        // With `page_cover`: stretches of pages held in part, noted once the
        // pages are gone through, and the bytes that kept from being moved.
        let cover_on = page_cover() && crate::watch::light();
        let mut to_cover: Vec<(usize, usize, usize)> = Vec::new();
        let mut cover_kept = 0usize;
        for page in from / PAGE..=last {
            let write = match writes.peek() {
                Some(&&(p, w)) if p == page => {
                    writes.next();
                    w
                }
                _ => 0,
            };
            let whole = (page * PAGE).max(start) >= from && ((page + 1) * PAGE).min(end) <= to;
            let (lo, hi) = ((page * PAGE).max(from).max(start), ((page + 1) * PAGE).min(to).min(end));
            let covered = if cover_on && !whole && lo < hi { copied.covered(page, lo, hi) } else { 0 };
            if cover_on && whole && !copied.cover.is_empty() {
                // Noted whole from here on (or held as it was): `pages` says it.
                copied.cover.remove(&page);
            }
            let at = copied.pages[page - base];
            let plain = at.max(ranged);
            let taken = plain.max(covered);
            if covered > plain && (plain == 0 || write > plain) && !(taken == 0 || write > taken) {
                cover_kept += hi - lo;
            }
            if ranged > ranged_slots && !(taken == 0 || write > taken) {
                let without = at.max(ranged_slots);
                if without == 0 || write > without {
                    memo_kept += ((page + 1) * PAGE).min(to) - (page * PAGE).max(from);
                }
            }
            if taken == 0 || write > taken {
                // A page only partly in the range is copied in part: it
                // stays stale for the rest (with `page_cover`, the part
                // is noted by address).
                if whole {
                    stamp.push(page - base);
                } else if cover_on {
                    to_cover.push((page, lo, hi));
                }
                if crate::resend::on() {
                    use crate::resend::{FIRST, PARTIAL, WRITTEN, decided};
                    let reason = if taken != 0 { WRITTEN } else if whole { FIRST } else { PARTIAL };
                    let bytes = hi - lo;
                    decided(self.census_kind(), reason, bytes as u64);
                }
                // Cut where pages taken before meet pages never taken.
                let again = taken != 0;
                if again {
                    again_at.push((page, taken));
                }
                if let Some((first, known)) = run
                    && known != again
                {
                    runs.push(((first * PAGE).max(from), (page * PAGE).min(to), known));
                    run = None;
                }
                run.get_or_insert((page, again));
            } else if let Some((first, known)) = run.take() {
                runs.push(((first * PAGE).max(from), (page * PAGE).min(to), known));
            }
        }
        // Cut to the range: next to it shaders may be writing the copy.
        if let Some((first, known)) = run {
            runs.push(((first * PAGE).max(from), ((last + 1) * PAGE).min(to), known));
        }
        // `VICTORY_ARENA_UPLOAD_CHECK=1`: what of the arena this leaves as it
        // was, compared with title memory (a sample; `crate::arena::check`).
        if crate::arena::check_on() {
            let taken: Vec<(usize, usize)> = runs.iter().map(|r| (r.0, r.1)).collect();
            crate::arena::check(self.start as usize, self.data.cast_const(), from, to, &taken);
        }
        // The pages the runs touch, as planned (whole pages and parts of
        // pages alike), for `Copied::flying`. (Under the lock to the end,
        // with none flying, nobody can begin to: not needed.)
        let mut touched: Vec<usize> = Vec::new();
        let runs_touched: &[(usize, usize, bool)] = if flying || !copied.flying.is_empty() { &runs } else { &[] };
        for &(a, b, _) in runs_touched {
            for page in a / PAGE..=(b - 1) / PAGE {
                if touched.last() != Some(&page) {
                    touched.push(page);
                }
            }
        }
        if flying {
            for &page in &touched {
                let fly = copied.flying.entry(page).or_insert((0, u64::MAX));
                fly.0 += 1;
                fly.1 = fly.1.min(now);
            }
        }
        // From trustno1-coder/VIctory-NVIDIA f37bf0997: nothing taken again,
        // nothing to cut by parts; nothing to take, nothing taken.
        let (runs, parts) = if runs.is_empty() || again_at.is_empty() {
            (runs, Vec::new())
        } else {
            let parts = crate::watch::parts_written(&again_at);
            (by_parts(runs, &again_at, &parts), parts)
        };
        Refreshed {
            shadow: self,
            from,
            to,
            now,
            runs,
            again_at,
            parts,
            stamp,
            to_cover,
            cover_kept,
            memo_kept,
            touched,
            flying,
            flush: false,
        }
    }

    /// The marks of what `plan` copied, published under the copy's lock
    /// `copied` once its bytes are in: the whole pages it took (but those in
    /// `raced`, page numbers in order, [`Refreshed::raced`]), the range, its
    /// memo slot, the stretches of pages held in part.
    ///
    /// A page another refresh was copying at the same time ([`Copied::flying`],
    /// [`copy_spread`]) may hold that one's bytes, older or newer, wherever
    /// either wrote last: the marks say the oldest asking among them, and a
    /// write since that one is copied again.
    fn settle_into(&self, copied: &mut Copied, plan: &Refreshed<'_>, raced: &[usize]) {
        if crate::volume::on() {
            self.volume().ranges(plan.runs.len());
        }
        let base = self.start as usize / PAGE;
        let mut now = plan.now;
        if !copied.flying.is_empty() {
            for page in &plan.touched {
                if let Some(&(_, oldest)) = copied.flying.get(page) {
                    now = now.min(oldest);
                }
            }
            if plan.flying {
                for page in &plan.touched {
                    if let std::collections::hash_map::Entry::Occupied(mut fly) = copied.flying.entry(*page) {
                        fly.get_mut().0 -= 1;
                        if fly.get().0 == 0 {
                            fly.remove();
                        }
                    }
                }
            }
        }
        for &i in &plan.stamp {
            if raced.binary_search(&(i + base)).is_err() {
                copied.pages[i] = now;
                self.marks.page(i, now);
            }
        }
        let (from, to) = (plan.from, plan.to);
        if crate::watch::light() {
            // All of the range is in the copy as of this asking.
            let ranged = &mut copied.ranges;
            ranged[0] = (from, to, now);
            if to - from >= ranged[1].1 - ranged[1].0 {
                ranged[1] = (from, to, now);
            }
            self.marks.ranges(&copied.ranges);
            // And in the memo, in the range's own slot: found there whatever
            // other ranges of the copy were taken since.
            copied.remember(from, to, now);
        }
        if plan.memo_kept != 0 {
            MEMO_SAVED[2].fetch_add(plan.memo_kept as u64, Ordering::Relaxed);
        }
        // (Under the lock still, as the pages' notes; the bytes are in.)
        for &(page, lo, hi) in &plan.to_cover {
            copied.cover(page, lo, hi, now);
        }
        if plan.cover_kept != 0 {
            COVER_KEPT.fetch_add(plan.cover_kept as u64, Ordering::Relaxed);
            if crate::resend::on() {
                crate::resend::COVER_KEPT.fetch_add(plan.cover_kept as u64, Ordering::Relaxed);
            }
        }
    }

    /// [`Shadow::take`] of `runs` (from, to, known), on several threads if
    /// they are long: the big heap's copy has some 4 MB of them in each of
    /// 14 refreshes a frame, on one thread while the others had nothing.
    /// `merging`: each run as [`Shadow::take_run`] takes it (without the
    /// copy's lock, [`copy_spread`]).
    fn take_all(&self, runs: &[(usize, usize, bool)], merging: bool) -> usize {
        // (Smaller with `take_parts_small`.)
        let (long, part): (usize, usize) = if crate::balance::inside() {
            // (`VICTORY_REFRESH_BALANCE`: smaller parts, for the threads of
            // the call, [`crate::balance::cut`].)
            (crate::balance::long(), crate::balance::part())
        } else if crate::host::steal::inside() {
            // (`VICTORY_REFRESH_STEAL`: parts for whichever thread of the
            // call is free, [`crate::host::steal::cut`].)
            (crate::host::steal::long(), crate::host::steal::part())
        } else if take_parts_small() {
            (256 << 10, 64 << 10)
        } else {
            (1 << 20, 256 << 10)
        };
        let bytes = runs.iter().map(|r| r.1 - r.0).sum();
        // The refreshes' split: the bytes' time, on one thread or the pool,
        // by range size (from zortos293/XSEmu a87bdabd8f, 94c222e1c9).
        use crate::host::refresh_split as split;
        let (split_at, ranges) = (split::take_begins(), runs.len());
        // (Its ranges are counted when the plan is settled.)
        let volume = self.volume_before(runs, false);
        // (An early refresh, `VICTORY_REFRESH_DOUBLE`, stays on its thread:
        // what it changes is noted as its, [`sides_next`].)
        if bytes < long || !crate::watch::light() || sides_next_here() {
            // (What the submitting thread's joins wait for, with the split.)
            crate::host::joins_seen::taking(false, bytes);
            for &(from, to, known) in runs {
                let at = split::sample();
                if merging {
                    self.take_run(from, to, known);
                } else {
                    self.take(from, to, known);
                }
                split::run(to - from, at);
            }
            split::took_one(split_at, bytes, ranges);
            self.volume_after(volume, None, 0);
            return bytes;
        }
        let mut parts = Vec::with_capacity(bytes / part + runs.len());
        for &(from, to, known) in runs {
            let mut at = from;
            while at < to {
                // Whole pages to a part.
                let next = ((at / PAGE) * PAGE + part).min(to);
                parts.push((at, next, known));
                at = next;
            }
        }
        let this = std::ptr::from_ref(self) as usize;
        let threads = split::threads();
        let timed = threads.clone();
        crate::host::joins_seen::taking(true, bytes);
        // (`VICTORY_REFRESH_STEAL`: from a range of `crate::host::steal::each`,
        // the parts on its call's board: this thread copies them in order,
        // a thread of the call with nothing else left takes the next ones.
        // Cut as above.)
        if crate::host::steal::inside() {
            let parts = &parts;
            let timed = &timed;
            crate::host::steal::cut(parts.len(), &|i| {
                // SAFETY: `cut` returns when every part is done, before the
                // borrow of `self` ends. The parts lie apart.
                let this = unsafe { &*(this as *const Shadow) };
                let (from, to, known) = parts[i];
                let at = timed.as_ref().map(|_| std::time::Instant::now());
                if merging {
                    this.take_run(from, to, known);
                } else {
                    this.take(from, to, known);
                }
                if let (Some(timed), Some(at)) = (timed, at) {
                    timed.part(to - from, at);
                }
            });
            split::took_pool(split_at, bytes, ranges, threads);
            self.volume_after(volume, None, 0);
            return bytes;
        }
        // (`VICTORY_REFRESH_BALANCE`: from a call of `crate::balance::each`,
        // the parts on its board for every thread of the call. Cut as above.)
        if crate::balance::inside() {
            let parts = &parts;
            let timed = &timed;
            crate::balance::cut(parts.len(), &|i| {
                // SAFETY: `cut` returns when every part is done, before the
                // borrow of `self` ends. The parts lie apart.
                let this = unsafe { &*(this as *const Shadow) };
                let (from, to, known) = parts[i];
                let at = timed.as_ref().map(|_| std::time::Instant::now());
                if merging {
                    this.take_run(from, to, known);
                } else {
                    this.take(from, to, known);
                }
                if let (Some(timed), Some(at)) = (timed, at) {
                    timed.part(to - from, at);
                }
            });
            split::took_pool(split_at, bytes, ranges, threads);
            self.volume_after(volume, None, 0);
            return bytes;
        }
        wide_each(parts.len(), move |i| {
            // SAFETY: `wide_each` returns when every part is done, before
            // the borrow of `self` ends. The parts lie apart.
            let this = unsafe { &*(this as *const Shadow) };
            let (from, to, known) = parts[i];
            let at = timed.as_ref().map(|_| std::time::Instant::now());
            if merging {
                this.take_run(from, to, known);
            } else {
                this.take(from, to, known);
            }
            if let (Some(timed), Some(at)) = (&timed, at) {
                timed.part(to - from, at);
            }
        });
        split::took_pool(split_at, bytes, ranges, threads);
        self.volume_after(volume, None, 0);
        bytes
    }

    /// [`Shadow::take`] of one run without the copy's lock ([`copy_spread`]):
    /// the run's bytes held aside from title bytes merged into the copy
    /// meanwhile ([`Shadow::merge_under_writes`]), as the pieces of a landing
    /// are. From zortos293/XSEmu 84f86a1822.
    fn take_run(&self, from: usize, to: usize, known: bool) {
        let _merging = self.merging.read().unwrap_or_else(|e| e.into_inner());
        self.take(from, to, known);
    }

    /// What shaders wrote in `[from, to)` (offsets) was put into title memory.
    fn note_landing(&self, from: usize, to: usize) {
        let first = self.start as usize / KERNEL_PAGE;
        let pages = (self.start as usize + from) / KERNEL_PAGE - first..(self.start as usize + to).div_ceil(KERNEL_PAGE) - first;
        let mut bits = self.landings.lock().unwrap_or_else(|e| e.into_inner());
        if bits.is_empty() {
            let all = (self.start + self.len).div_ceil(KERNEL_PAGE as u64) as usize - first;
            bits.resize(all.div_ceil(64), 0);
        }
        for page in pages {
            bits[page / 64] |= 1 << (page % 64);
        }
        self.landing.store(true, Ordering::Release);
    }

    /// [`Shadow::take`] of `[from, to)`, which the copy held before and which
    /// is written since: where it may be only the landing that wrote it, the
    /// 4 KiB that title memory and the CPU's side have alike are left as they
    /// are, and nothing of them is sent ([`land_echo`]). With `all`, every
    /// page of it is looked at so ([`take_blocks`]; from ProjectLeonida/mandy
    /// 6d0ba44f03, d920d850d0).
    fn take_landed(&self, from: usize, to: usize, all: bool) -> usize {
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let start = self.start as usize;
        let first = start / KERNEL_PAGE;
        // Runs of pages noted, and not noted (any more).
        let mut runs: Vec<(usize, usize, bool)> = Vec::new();
        {
            let mut bits = self.landings.lock().unwrap_or_else(|e| e.into_inner());
            let mut at = from;
            while at < to {
                let next = ((at / KERNEL_PAGE + 1) * KERNEL_PAGE).min(to);
                let page = at / KERNEL_PAGE - first;
                let landed = bits.get(page / 64).is_some_and(|word| word >> (page % 64) & 1 != 0);
                // (A page looked at in part is looked at again.)
                if landed && next - at == KERNEL_PAGE {
                    bits[page / 64] &= !(1 << (page % 64));
                }
                let noted = landed || all;
                match runs.last_mut() {
                    Some(last) if last.2 == noted && next - last.0 <= PAGE => last.1 = next,
                    _ => runs.push((at, next, noted)),
                }
                at = next;
            }
        }
        // From trustno1-coder/VIctory-NVIDIA f37bf0997: the pages that
        // differ, joined, told once after the bytes are in (as `take_fused`
        // tells the card's side), and the counters added once.
        // With `VICTORY_TAKE_ONE_PASS=1`, compared and stored in one pass
        // ([`landed_one_pass`]); the same blocks are noted either way.
        let one = take_one_pass();
        let counted = one_pass_counted().then(std::time::Instant::now);
        let mut out = Landed::default();
        let mut compared = 0u64;
        TITLE.with_borrow_mut(|title| {
            for (from, to, noted) in runs {
                if !noted {
                    self.copy(from, to);
                    continue;
                }
                compared += (to - from) as u64;
                // With `side_zeros`, where pages were never stored: the
                // title's bytes read first, and its zeros over such pages
                // are alike without reading them.
                if self.zero_side().is_some_and(|side| !side.all_stored(from - start, to - from)) {
                    title.resize(to - from, 0);
                    // (Pages that are not there read as zeros.)
                    crate::host::copy_mapped(title.as_mut_ptr(), from as *const u8, to - from, false);
                    let parts = self.zero_split(from - start, &title[..to - from]).unwrap_or_else(|| vec![(0, to - from)]);
                    let kept: usize = (to - from) - parts.iter().map(|p| p.1 - p.0).sum::<usize>();
                    out.same += kept as u64;
                    for (a, b) in parts {
                        // SAFETY: as below; `[a, b)` lies in the run.
                        unsafe { landed_compare(from + a, from + b, self.data.add(from - start + a), from - start + a, &title[a..b], &mut out) };
                    }
                    continue;
                }
                // SAFETY: inside the mapping of the copy's CPU side, which
                // nothing else reads or writes there: no shader's range
                // holds it, and the parts of a refresh lie apart. With
                // `one`, the copies are made here and the processor has
                // AVX2 ([`take_one_pass`]).
                unsafe {
                    let held = self.data.add(from - start);
                    if one {
                        landed_one_pass(from, to, held, from - start, title, &mut out);
                    } else {
                        landed_by_title(from, to, held, from - start, title, &mut out);
                    }
                }
            }
        });
        if counted.is_some() {
            let count = PassCount {
                compared,
                changed: out.diff,
                words: out.words,
                runs: out.dirty.len() as u64,
                faults: out.faults,
            };
            count.add(0, counted);
        }
        if out.same != 0 {
            ECHO[0].fetch_add(out.same, Ordering::Relaxed);
        }
        if out.diff != 0 {
            ECHO[1].fetch_add(out.diff, Ordering::Relaxed);
        }
        if !out.dirty.is_empty() {
            self.changed_runs(out.dirty.iter().copied());
            self.card_changed_runs(out.dirty.into_iter());
        }
        to - from
    }

    /// Copies title memory `[from, to)` (inside the buffer) into the copy;
    /// `known`: the copy held it before ([`send_changed`]).
    fn take(&self, from: usize, to: usize, known: bool) -> usize {
        crate::wc::sent_over(from, to);
        if crate::resend::on() {
            self.resend_look(from, to, known, false);
        }
        thread_local! {
            /// A page of title memory, as read.
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let Some(card) = self.card.as_ref().filter(|_| self.changes_only.load(Ordering::Relaxed) || send_changed()) else {
            if known && self.card.is_some() {
                // From ProjectLeonida/mandy 6d0ba44f03, d920d850d0.
                let blocks = take_blocks();
                if (blocks || (self.landing.load(Ordering::Acquire) && land_echo()))
                    && !crate::host::upcheck::noting(self.id, from.saturating_sub(self.start as usize), to.saturating_sub(from))
                {
                    // (Compared with the CPU side: what differs goes up.)
                    crate::recomp_mem::taken(from, to, self.id, true);
                    return self.take_landed(from, to, blocks);
                }
            }
            crate::recomp_mem::taken(from, to, self.id, false);
            return self.copy(from, to);
        };
        let mut whole = !known && card.before.lock().unwrap_or_else(|e| e.into_inner()).is_none();
        // (`VICTORY_RECOMP_LAND`: over shaders' writes left on the card,
        // compared, never sent whole: a page held in part is never known.)
        if whole && crate::recomp_mem::left_over(from, to) {
            whole = false;
        }
        crate::recomp_mem::taken(from, to, self.id, !whole);
        let start = self.start as usize;
        if take_fused() {
            return self.take_fused(from, to, whole);
        }
        let one = take_one_pass() && !whole;
        let counted = one_pass_counted().then(std::time::Instant::now);
        let mut count = PassCount::default();
        TITLE.with_borrow_mut(|scratch| {
            scratch.resize(PAGE, 0);
            // What goes up, in the copy's offsets, in order and joined: told
            // to the card's side once for the range instead of a lock of its
            // dirty list per page; pages compared with AVX2 where it can be
            // ([`word_runs`], the same runs as `dword_runs`). From
            // edsuuu/VI-BR-PORT 09dbc5647.
            let mut sent: Vec<(usize, usize)> = Vec::new();
            let mut at = from;
            while at < to {
                let n = (PAGE - at % PAGE).min(to - at);
                // SAFETY: inside the mapping of the copy's CPU side, which
                // nothing else reads or writes there (the card copies from
                // it): no shader's range holds it, and the parts of a
                // refresh lie apart.
                let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at - start), n) };
                let was = crate::host::upcheck::noting(self.id, at - start, n).then(|| held.to_vec());
                if was.is_some() {
                    self.side_stored(at - start, n);
                }
                // (With `side_zeros`, pages never stored are looked at in
                // the title's bytes read first.)
                let plain = self.zero_side().is_none_or(|side| side.all_stored(at - start, n));
                let runs = if one && plain && was.is_none() && words_fit(at, n) {
                    // SAFETY: as above; [`take_one_pass`] said the copies
                    // are made here and the processor has AVX2.
                    unsafe { words_one_pass(at, held, scratch, &mut count) }
                } else {
                    if scratch.len() < n {
                        scratch.resize(n, 0);
                    }
                    let title = &mut scratch[..n];
                    // (Pages that are not there read as zeros.)
                    crate::host::copy_mapped(title.as_mut_ptr(), at as *const u8, n, false);
                    match self.zero_split(at - start, title).filter(|_| was.is_none()) {
                        None => {
                            let runs = if whole { vec![(0, n)] } else { word_runs(at, title, held) };
                            for &(a, len) in &runs {
                                held[a..a + len].copy_from_slice(&title[a..a + len]);
                            }
                            runs
                        }
                        // (`side_zeros`: what is left out holds the
                        // title's zeros already.)
                        Some(parts) => zero_runs_put(at, title, held, &parts, whole, false),
                    }
                };
                if counted.is_some() {
                    count.compared += n as u64;
                    count.changed += runs.iter().map(|r| r.1 as u64).sum::<u64>();
                    count.runs += runs.len() as u64;
                }
                for &(a, len) in &runs {
                    self.changed(at - start + a, at - start + a + len);
                    join_run(&mut sent, at - start + a, at - start + a + len);
                }
                if let Some(was) = was {
                    crate::host::upcheck::note_runs(self.id, at - start, &was, held, &runs, false);
                }
                SEND[0].fetch_add(n as u64, Ordering::Relaxed);
                if runs.is_empty() {
                    SEND[1].fetch_add(n as u64, Ordering::Relaxed);
                }
                SEND[2].fetch_add(runs.iter().map(|r| r.1 as u64).sum(), Ordering::Relaxed);
                SEND[3].fetch_add(runs.len() as u64, Ordering::Relaxed);
                at += n;
            }
            self.card_changed_runs(sent.into_iter());
        });
        if counted.is_some() {
            count.add(1, counted);
        }
        to - from
    }

    /// [`Shadow::take`] with `take_fused`: each page compared and copied in
    /// one pass ([`word_runs_put`], AVX2) instead of [`dword_runs`] and a copy
    /// of each run, and the runs of all the pages handed to
    /// [`Shadow::card_changed_runs`] (one lock) and to `SEND` at the end
    /// instead of page by page. The same bytes end up in the copy and the
    /// same runs go up. (From RAZDA4A-XEN 56c30802d, GPL-3.0-or-later;
    /// its lower thresholds of `send.rs`'s direct moves have no counterpart
    /// here.)
    fn take_fused(&self, from: usize, to: usize, whole: bool) -> usize {
        thread_local! {
            /// A page of title memory, as read.
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let start = self.start as usize;
        let mut card_runs: Vec<(usize, usize)> = Vec::new();
        let (mut total, mut same, mut sent, mut count) = (0u64, 0u64, 0u64, 0u64);
        let one = take_one_pass() && !whole;
        let counted = one_pass_counted().then(std::time::Instant::now);
        let mut passed = PassCount::default();
        TITLE.with_borrow_mut(|scratch| {
            scratch.resize(PAGE, 0);
            let mut at = from;
            while at < to {
                let n = (PAGE - at % PAGE).min(to - at);
                // SAFETY: as in `take`: inside the mapping of the copy's CPU
                // side, which nothing else writes there; the card copies
                // from it, and the words of a block that do not differ are
                // stored again with the value they hold.
                let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at - start), n) };
                let was = crate::host::upcheck::on().then(|| held.to_vec());
                if was.is_some() {
                    self.side_stored(at - start, n);
                }
                let plain = self.zero_side().is_none_or(|side| side.all_stored(at - start, n));
                let runs = if one && plain && was.is_none() && words_fit(at, n) {
                    // SAFETY: as above; [`take_one_pass`] said the copies
                    // are made here and the processor has AVX2.
                    unsafe { words_one_pass(at, held, scratch, &mut passed) }
                } else {
                    if scratch.len() < n {
                        scratch.resize(n, 0);
                    }
                    let title = &mut scratch[..n];
                    // (Pages that are not there read as zeros.)
                    crate::host::copy_mapped(title.as_mut_ptr(), at as *const u8, n, false);
                    match self.zero_split(at - start, title).filter(|_| was.is_none()) {
                        None if whole => {
                            held.copy_from_slice(title);
                            vec![(0, n)]
                        }
                        None => word_runs_put(at, title, held),
                        Some(parts) => zero_runs_put(at, title, held, &parts, whole, true),
                    }
                };
                if counted.is_some() {
                    passed.compared += n as u64;
                    passed.changed += runs.iter().map(|r| r.1 as u64).sum::<u64>();
                    passed.runs += runs.len() as u64;
                }
                for &(a, len) in &runs {
                    self.changed(at - start + a, at - start + a + len);
                    card_runs.push((at - start + a, at - start + a + len));
                }
                if let Some(was) = was {
                    crate::host::upcheck::note_runs(self.id, at - start, &was, held, &runs, false);
                }
                total += n as u64;
                if runs.is_empty() {
                    same += n as u64;
                }
                sent += runs.iter().map(|r| r.1 as u64).sum::<u64>();
                count += runs.len() as u64;
                at += n;
            }
        });
        // (After the bytes are in, as `card_changed` of each page was.)
        self.card_changed_runs(card_runs.into_iter());
        if counted.is_some() {
            passed.add(1, counted);
        }
        SEND[0].fetch_add(total, Ordering::Relaxed);
        SEND[1].fetch_add(same, Ordering::Relaxed);
        SEND[2].fetch_add(sent, Ordering::Relaxed);
        SEND[3].fetch_add(count, Ordering::Relaxed);
        to - from
    }

    /// [`Shadow::update_free`] of memory that is not watched, for a copy in
    /// the card's memory ([`unwatched_changes`]): title memory is compared
    /// with the CPU's side, and only what differs is taken and goes up.
    /// Where no shader writes, the CPU's side holds what the card holds
    /// (what went up, or what a landing merged into both). Returns the
    /// bytes taken. From voidopcode/vilocity 9dfacff1b.
    fn copy_changed(&self, from: usize, to: usize) -> usize {
        // Read in parts of a megabyte, compared by the card's 64 KiB pieces.
        const PART: usize = 1 << 20;
        const PIECE: usize = 64 << 10;
        let start = self.start as usize;
        let (from, to) = (from.max(start), to.min(start + self.len as usize));
        let mut title = vec![0u8; PART.min(to.saturating_sub(from))];
        let mut taken = 0;
        let mut at = from;
        while at < to {
            let n = (PART - (at - start) % PART).min(to - at);
            let part = &mut title[..n];
            if !crate::host::read_into(at as *const u8, part) {
                // A page is not there: copied whole, as before.
                taken += self.copy(at, at + n);
                at += n;
                continue;
            }
            // SAFETY: inside the mapping (`at + n` is within the buffer); a
            // range no shader writes is written only by its refreshes.
            let ours = unsafe { std::slice::from_raw_parts_mut(self.data.add(at - start), n) };
            // (With `side_zeros`: only what `zero_split` leaves.)
            let parts = self.zero_split(at - start, part).unwrap_or_else(|| vec![(0, n)]);
            for (lo, hi) in parts {
                let mut i = lo;
                while i < hi {
                    let m = (PIECE - (at - start + i) % PIECE).min(hi - i);
                    let (new, old) = (&part[i..i + m], &mut ours[i..i + m]);
                    if let Some(first) = first_difference(new, old) {
                        let last = last_difference(new, old).unwrap_or(first);
                        old[first..=last].copy_from_slice(&new[first..=last]);
                        let a = at - start + i;
                        self.changed(a + first, a + last + 1);
                        self.card_changed(a + first, a + last + 1);
                        taken += last + 1 - first;
                    }
                    i += m;
                }
            }
            at += n;
        }
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::WholeBytes, taken as u64);
            add(C::Checked, (to - from) as u64);
            add(C::Unchanged, (to - from).saturating_sub(taken) as u64);
        }
        taken
    }

    /// Copies title memory `[from, to)`, cut to the buffer, into the copy.
    fn copy(&self, from: usize, to: usize) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from < to && self.one_sided() && crate::host::flightreads::on() {
            self.hold_for_flight_reads(from, to);
        }
        // SAFETY: inside the mapping (`from` and `to` are within the buffer).
        let at = unsafe { self.data.add(from - start) };
        let zeros = self.zero_side().filter(|_| from < to);
        if let Some(side) = zeros
            && !crate::host::upcheck::noting(self.id, from - start, to - from)
            && self.mirror_now().is_none()
            && self.prints.get().and_then(Option::as_ref).is_none()
        {
            // (`side_zeros`: what stays zeros is not stored.)
            self.copy_zeros(side, from, to);
        } else if self.card.is_some() && from < to && crate::host::upcheck::noting(self.id, from - start, to - from) {
            self.side_stored(from - start, to - from);
            for_pieces_of(from - start, to - start, |a, b| {
                let was = self.card_held(a, b - a);
                // SAFETY: inside the mapping, as above.
                crate::host::copy_mapped(unsafe { self.data.add(a) }, (start + a) as *const u8, b - a, false);
                crate::host::upcheck::note(self.id, a, &was, &self.card_held(a, b - a));
            });
        } else if let Some(mirror) = self.mirror_now().filter(|_| from < to) {
            self.side_stored(from - start, to - from);
            // SAFETY: the window's mapping; `[from, to)` lies inside it. A
            // title page not there: stored the old way (zeros where nothing is).
            if !unsafe { mirror.store(self.data, from - start, from as *const u8, to - from) } {
                crate::host::copy_mapped(at, from as *const u8, to - from, false);
            }
        } else if let Some(prints) = self.prints.get().and_then(Option::as_ref).filter(|_| self.mapped && from < to) {
            self.side_stored(from - start, to - from);
            self.copy_printed(prints, from, to);
        } else if zeros.is_some() {
            // (Above: a side with zeros kept stored the old way only where
            // the check notes it, or a mirror or prints hold it.)
            self.side_stored(from - start, to - from);
            crate::host::copy_mapped(at, from as *const u8, to - from, false);
        } else if !self.mapped && to - from >= refresh_stream_least() {
            crate::host::copy_mapped_streamed(at, from as *const u8, to - from);
        } else {
            crate::host::copy_mapped(at, from as *const u8, to - from, false);
        }
        // After the bytes are in: a snapshot taken meanwhile is not current.
        self.changed(from - start, to - start);
        self.card_changed(from - start, to - start);
        to - from
    }

    /// Whether shaders read and write this copy in the card's own memory
    /// ([`cards`]).
    pub(crate) fn carded(&self) -> bool {
        self.card.is_some()
    }

    /// Whether blocks of it are the card's ([`crate::gpu_owned`]).
    pub(crate) fn has_owned(&self) -> bool {
        self.owned_blocks.load(Ordering::Acquire) != 0
    }

    /// `n` more of its blocks are the card's.
    pub(crate) fn add_owned_blocks(&self, n: usize) {
        self.owned_blocks.fetch_add(n, Ordering::Release);
    }

    /// `n` of its blocks are the title's again.
    pub(crate) fn sub_owned_blocks(&self, n: usize) {
        let _ = self.owned_blocks.fetch_update(Ordering::Release, Ordering::Acquire, |n0| Some(n0.saturating_sub(n)));
    }

    /// The asking after which the copy took the 64 KiB block at title
    /// address `va` whole (by page, or in a range taken whole; 0: not known).
    pub(crate) fn copied_at_piece(&self, va: usize) -> u64 {
        let start = self.start as usize;
        let (lo, hi) = (va.max(start), (va + PAGE).min(start + self.len as usize));
        if lo >= hi {
            return 0;
        }
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let page = copied.pages.get(va / PAGE - start / PAGE).copied().unwrap_or(0);
        page.max(copied.ranged(lo, hi))
    }

    /// A block of it the card owned came back ([`crate::gpu_owned`]): its
    /// bytes from the card, `bytes` at offset `at`, go into the CPU side
    /// too, which no landing put them in while the card owned it. Nothing
    /// else writes these bytes now: refreshes and landings left the block
    /// out until it was listed the title's.
    pub(crate) fn owned_pulled(&self, at: usize, bytes: &[u8]) {
        if self.card.is_none() || self.data.is_null() || at.saturating_add(bytes.len()) > self.len as usize {
            return;
        }
        self.side_stored(at, bytes.len());
        // SAFETY: inside the CPU side's mapping (checked above).
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.data.add(at), bytes.len()) };
    }

    /// Shaders store in it what is not declared: from here on only the dwords
    /// the title changes go up ([`by_address`]).
    pub(crate) fn keep_stores(&self) {
        self.changes_only.store(true, Ordering::Relaxed);
    }

    /// Whether shaders store in it by address what is not declared
    /// ([`Shadow::keep_stores`], a window by address). From
    /// trustno1-coder/VIctory-NVIDIA 1788f1117.
    pub(crate) fn stores_kept(&self) -> bool {
        self.changes_only.load(Ordering::Relaxed)
    }

    /// Offsets `[from, to)` go up again whole, as the CPU's side has them.
    pub(crate) fn resend(&self, from: usize, to: usize) {
        self.card_changed(from, to);
    }

    /// The CPU side's bytes at offsets `[from, to)` changed: they go to the
    /// card's side before the next submission.
    fn card_changed(&self, from: usize, to: usize) {
        self.card_changed_runs(std::iter::once((from, to)));
    }

    /// [`Shadow::card_changed`] of each of `runs`.
    fn card_changed_runs(&self, runs: impl Iterator<Item = (usize, usize)>) {
        let Some(card) = &self.card else {
            return;
        };
        let most = runs.size_hint().0;
        let mut runs = runs.filter(|r| r.0 < r.1).peekable();
        if runs.peek().is_none() {
            return;
        }
        let mut dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
        // `VICTORY_REFRESH_DOUBLE`: written by the next submission's
        // refreshes made early: theirs, not this take's ([`sides_next`]).
        if SIDES_NEXT_HERE.get() {
            // (The caller holds the copy and lets these go up,
            // [`Shadow::sides_next_up`].)
            let mut next = card.next.lock().unwrap_or_else(|e| e.into_inner());
            for (from, to) in runs {
                match next.ranges.last_mut() {
                    Some(last) if from <= last.1 && to >= last.0 => *last = (last.0.min(from), last.1.max(to)),
                    _ => next.ranges.push((from, to)),
                }
            }
            return;
        }
        dirty.reserve(most);
        for (from, to) in runs {
            match dirty.last_mut() {
                Some(last) if from <= last.1 && to >= last.0 => *last = (last.0.min(from), last.1.max(to)),
                _ => dirty.push((from, to)),
            }
        }
        // (Under the lock: what takes the list sees it or finds it set.)
        if !card.touched.swap(true, Ordering::AcqRel) {
            card_touched(card);
        }
    }

    /// Whether shaders were ever declared to write it.
    pub(crate) fn written(&self) -> bool {
        self.written.load(Ordering::Relaxed)
    }

    /// `bytes` were put into title memory at `address`, and the submission
    /// being prepared copies the same to the copy at that copy's place in its
    /// list: the reference (the CPU's side of a copy in the card's memory, the
    /// snapshot) takes them and nothing is sent. What the card makes of them
    /// is then what differs from them when the submission has run. The range
    /// is declared written by it, and its sends are taken.
    pub(crate) fn placed_copy(&self, address: usize, bytes: &[u8]) {
        let (from, to) = self.inside(address, bytes.len());
        if from >= to || self.place.is_some() {
            return;
        }
        let bytes = &bytes[self.start as usize + from - address..][..to - from];
        let _merging = self.merging.write().unwrap_or_else(|e| e.into_inner());
        if self.card.is_some() {
            self.side_stored(from, bytes.len());
            // SAFETY: inside the mapping of the CPU's side, in a range no
            // refresh writes; the lock keeps the landing out.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.data.add(from), bytes.len()) };
        } else if let Some(snapshot) = self.before.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            // SAFETY: the snapshot's allocation holds the copy's length.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), snapshot.as_mut_ptr().add(from), bytes.len()) };
        }
        self.changed(from, to);
    }

    /// Its plain CPU side, if [`side_zeros`] keeps its pages never stored.
    fn zero_side(&self) -> Option<&PlainSide> {
        self.card.as_ref()?.plain.as_ref().filter(|p| p.zeros_kept())
    }

    /// The CPU side's offsets `[off, off + len)` are about to be stored into
    /// ([`side_zeros`]; nothing without).
    fn side_stored(&self, off: usize, len: usize) {
        if let Some(side) = self.zero_side() {
            side.will_store(off, len);
        }
    }

    /// Of the CPU side's `[off, off + title.len())`, about to be compared
    /// with or to take `title` (the title's bytes for it), with
    /// [`side_zeros`]: the parts (offsets from `off`, in order, joined) to
    /// look at as before, whose pages are marked stored. What is left out
    /// are parts of pages never stored where `title` is zeros: the side
    /// holds the same there, and they are neither read nor written. `None`
    /// without the switch (all of it as before).
    fn zero_split(&self, off: usize, title: &[u8]) -> Option<Vec<(usize, usize)>> {
        let side = self.zero_side()?;
        let n = title.len();
        let mut parts: Vec<(usize, usize)> = Vec::new();
        let (mut left_out, mut a) = (0u64, 0);
        while a < n {
            let page = (off + a) / KERNEL_PAGE;
            let b = ((page + 1) * KERNEL_PAGE - off).min(n);
            let mut out = side.never_stored(page) && all_zero(&title[a..b]);
            if out && side_zeros() == 2 {
                // SAFETY: inside the side (offsets of the copy); read only.
                let held = unsafe { std::slice::from_raw_parts(self.data.add(off + a).cast_const(), b - a) };
                if !all_zero(held) {
                    let n = ZERO_STATS[3].fetch_add(1, Ordering::Relaxed) + 1;
                    if n <= 8 || n.is_power_of_two() {
                        tracing::warn!(
                            "VICTORY_SIDE_ZEROS=2: a page never marked stored of a plain CPU side holds other bytes than zeros (copy {:#x}, offset {:#x}; {n} so far); taken the old way",
                            self.start,
                            off + a
                        );
                    }
                    out = false;
                }
            }
            if out {
                left_out += 1;
            } else {
                match parts.last_mut() {
                    Some(last) if last.1 == a => last.1 = b,
                    _ => parts.push((a, b)),
                }
            }
            a = b;
        }
        for &(a, b) in &parts {
            side.will_store(off + a, b - a);
        }
        if left_out != 0 {
            ZERO_STATS[1].fetch_add(left_out, Ordering::Relaxed);
        }
        Some(parts)
    }

    /// With [`side_zeros`]: `[off, off + n)` of the CPU side cut where it
    /// lies in pages never stored, as (offset from `off`, end, whether those
    /// are zeros never stored) in order; `None` without the switch or if
    /// every page of it was stored (all read as before).
    pub(crate) fn side_zero_runs(&self, off: usize, n: usize) -> Option<Vec<(usize, usize, bool)>> {
        let side = self.zero_side()?;
        if n == 0 || side.all_stored(off, n) {
            return None;
        }
        let mut runs: Vec<(usize, usize, bool)> = Vec::new();
        let mut a = 0;
        while a < n {
            let page = (off + a) / KERNEL_PAGE;
            let b = ((page + 1) * KERNEL_PAGE - off).min(n);
            let zero = side.never_stored(page);
            match runs.last_mut() {
                Some(last) if last.2 == zero => last.1 = b,
                _ => runs.push((a, b, zero)),
            }
            a = b;
        }
        Some(runs)
    }

    /// [`Shadow::copy`] of `[from, to)` (addresses inside the buffer) into a
    /// plain CPU side whose pages never stored are kept ([`side_zeros`]): the
    /// title's bytes read 64 KiB at a time, and where they are zeros over a
    /// page never stored nothing is stored. Pieces whose pages were all
    /// stored before are copied straight in, as before.
    fn copy_zeros(&self, side: &PlainSide, from: usize, to: usize) {
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        const PART: usize = 64 << 10;
        let start = self.start as usize;
        TITLE.with_borrow_mut(|title| {
            title.resize(PART, 0);
            let mut at = from;
            while at < to {
                let off = at - start;
                let n = (PART - off % PART).min(to - at);
                // SAFETY: inside the mapping (`at + n` is within the buffer).
                let ours = unsafe { self.data.add(off) };
                if side.all_stored(off, n) {
                    crate::host::copy_mapped(ours, at as *const u8, n, false);
                } else {
                    let part = &mut title[..n];
                    // (Pages that are not there read as zeros.)
                    crate::host::copy_mapped(part.as_mut_ptr(), at as *const u8, n, false);
                    let parts = self.zero_split(off, part).unwrap_or_else(|| vec![(0, n)]);
                    let mut kept = n;
                    for (a, b) in parts {
                        kept -= b - a;
                        // SAFETY: inside the mapping, as above; `part` is ours.
                        unsafe { std::ptr::copy_nonoverlapping(part.as_ptr().add(a), ours.add(a), b - a) };
                    }
                    if kept != 0 {
                        ZERO_STATS[0].fetch_add(kept.div_ceil(KERNEL_PAGE) as u64, Ordering::Relaxed);
                    }
                }
                at += n;
            }
        });
    }

    /// Of a copy in the card's memory: where its CPU side is.
    pub(crate) fn card_data(&self) -> *const u8 {
        self.data
    }

    /// Diagnostics: of a copy in the card's memory, what its CPU side holds
    /// at offsets `[at, at + len)` (cut to the copy).
    pub(crate) fn card_held(&self, at: usize, len: usize) -> Vec<u8> {
        let to = (at + len).min(self.len as usize);
        if self.card.is_none() || at >= to {
            return Vec::new();
        }
        // SAFETY: inside the mapping; the caller holds the submission lock,
        // under which it is written but for what is being landed.
        unsafe { std::slice::from_raw_parts(self.data.add(at).cast_const(), to - at) }.to_vec()
    }

    /// Diagnostics: the offsets whose bytes have not gone to the card's side
    /// yet.
    /// `VICTORY_REFRESH_EARLY=2` (`crate::host`'s `early`): the CPU side's
    /// bytes of title memory `[from, to)` (clamped to the copy) compared with
    /// title memory now: bytes compared, bytes that differ. Nothing compared
    /// in place, or where shaders may write (a flight's bytes are not the
    /// title's yet), or where title memory cannot be read.
    pub(crate) fn early_differing(&self, from: usize, to: usize) -> (usize, usize) {
        if self.place.is_some() {
            return (0, 0);
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from >= to || self.writes_pending_in(from, to) {
            return (0, 0);
        }
        const PIECE: usize = 64 << 10;
        let mut title = vec![0u8; PIECE.min(to - from)];
        let (mut compared, mut differing) = (0, 0);
        let mut at = from;
        while at < to {
            let n = PIECE.min(to - at);
            if crate::host::read_into(at as *const u8, &mut title[..n]) {
                // SAFETY: `[from, to)` lies inside the copy, so inside its
                // mapping; only read.
                let copy = unsafe { std::slice::from_raw_parts(self.data.add(at - start).cast_const(), n) };
                compared += n;
                differing += copy.iter().zip(&title[..n]).filter(|(a, b)| a != b).count();
            }
            at += n;
        }
        (compared, differing)
    }

    pub(crate) fn card_dirty_now(&self) -> Vec<(usize, usize)> {
        self.card.as_ref().map_or_else(Vec::new, |c| c.dirty.lock().unwrap_or_else(|e| e.into_inner()).clone())
    }

    /// Where the copy starts in `buffer` (0, but for a chunk of a reserved
    /// arena pool, [`by_address_in`]): what offsets in the copy are counted
    /// from on the card. From ReTerryDavis/ReVIctory 925ac0a32.
    pub(crate) fn card_offset(&self) -> u64 {
        self.card.as_ref().map_or(0, |c| c.offset)
    }

    /// Of a copy in the card's memory: the CPU's side (PC memory) if the
    /// card can read it (`None`: plain memory, [`plain_sides`]; what changed
    /// goes up only through `crate::host::send`), the address of the card
    /// side's hashes from before if made yet, and their size.
    pub(crate) fn card_sides(&self) -> Option<(Option<&ID3D12Resource>, Option<u64>, u64)> {
        let card = self.card.as_ref()?;
        let before = card.before.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(crate::host::pack::Small::gpu);
        Some((card.staging.as_ref(), before, card.size))
    }

    /// Whether the copy's CPU side is plain memory the card cannot read
    /// ([`plain_sides`]).
    pub(crate) fn plain_side(&self) -> bool {
        self.card.as_ref().is_some_and(|c| c.plain.is_some())
    }

    /// Ranges of a copy in the card's memory whose send could not be made
    /// (`crate::host::send` had no memory, and the CPU's side is plain
    /// memory the card cannot copy from): they go up with the next one.
    pub(crate) fn card_send_again(&self, ranges: &[(usize, usize)]) {
        let Some(card) = &self.card else {
            return;
        };
        if ranges.is_empty() {
            return;
        }
        card.dirty.lock().unwrap_or_else(|e| e.into_inner()).extend_from_slice(ranges);
        if !card.touched.swap(true, Ordering::AcqRel) {
            card_touched(card);
        }
    }

    /// Shader writes are declared for a copy in the card's memory: makes
    /// its "before" twin with `make` (bytes to buffer) if it has none.
    /// Whether one was made now: the caller fills it, whole, from the
    /// card's side before the submission's lists run. Without one (no
    /// memory) every piece of a declared range is fetched.
    pub(crate) fn card_make_before(&self, make: impl FnOnce(u64) -> Option<crate::host::pack::Small>) -> bool {
        let Some(card) = &self.card else {
            return false;
        };
        let mut before = card.before.lock().unwrap_or_else(|e| e.into_inner());
        if before.is_some() {
            return false;
        }
        *before = make(card.size);
        if before.is_some() {
            CARD_BYTES[1].fetch_add(card_hash_bytes(card.size), Ordering::Relaxed);
        }
        before.is_some()
    }

    /// The declared range `[address, end)` as the compare on the card
    /// takes it; `None` if none of it lies in the copy.
    pub(crate) fn card_span(&self, address: usize, end: usize) -> Option<CardSpan> {
        let (from, to) = self.inside(address, end.saturating_sub(address));
        (from < to).then(|| card_span_of(self.start as usize, from, to))
    }

    /// The pieces that hold offsets `[from, to)` of the copy (cut to it),
    /// as the card's hashing takes them.
    pub(crate) fn card_run(&self, from: usize, to: usize) -> CardSpan {
        let to = to.min(self.len as usize);
        card_span_of(self.start as usize, from.min(to.saturating_sub(1)), to)
    }


    /// The offsets of piece `i` of `span` that lie in the span.
    pub(crate) fn card_piece(&self, span: &CardSpan, i: u32) -> (usize, usize) {
        card_piece_of(self.start as usize, self.len as usize, span, i)
    }

    /// The piece that holds offset `at`.
    pub(crate) fn card_piece_of(&self, at: usize) -> u32 {
        self.pieces(at, at + 1).start as u32
    }

    /// The offsets the compare on the card hashes of a piece: what lies of
    /// it in the card's buffer (which may be longer than the copy), widened
    /// to 16 bytes.
    pub(crate) fn card_hashed(&self, piece: u32) -> (usize, usize) {
        let size = self.card_hash_size() as usize;
        card_hashed_of(self.start as usize, size, piece as usize)
    }

    /// The bytes of the copy the card's hashes cover: the title buffer's own,
    /// rounded up to the hash's 16-byte step. The card's buffer is the title
    /// buffer rounded up to 64 KiB, of which a title buffer of 288 bytes can
    /// give nothing back but those (after fxceless c36971b2).
    /// `VICTORY_CARD_HASH_LEN=0`: the whole buffer.
    pub(crate) fn card_hash_size(&self) -> u64 {
        static OWN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let size = self.card.as_ref().map_or(self.len, |c| c.size);
        if *OWN.get_or_init(|| std::env::var_os("VICTORY_CARD_HASH_LEN").is_none_or(|v| v != "0")) {
            self.len.next_multiple_of(16).min(size)
        } else {
            size
        }
    }

    /// The walls trace (`crate::host::walls_trace`): a piece of `fetched`
    /// bytes of this copy came back from the card and `written` of them
    /// went into title memory. Summed per buffer and logged once a frame:
    /// which shader-written buffers the title's CPU could see fresh in
    /// that frame, and how much of each changed.
    pub(crate) fn walls_merged(&self, fetched: usize, written: usize) {
        self.volume_landed(fetched, written);
        if !crate::host::walls_trace() {
            return;
        }
        static SEEN: Mutex<(u64, BTreeMap<u64, (u64, u32, u64, u64)>)> = Mutex::new((0, BTreeMap::new()));
        let frame = crate::frame::current();
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.0 != frame {
            let buffers: Vec<String> = seen
                .1
                .iter()
                .map(|(at, v)| format!("{at:#x}+{:#x}: {} pieces, {} fetched, {} written", v.0, v.1, v.2, v.3))
                .take(32)
                .collect();
            if !buffers.is_empty() {
                tracing::info!(
                    frame = seen.0,
                    count = seen.1.len(),
                    buffers = ?buffers,
                    "walls trace: shader-written card buffers merged into title memory in this frame"
                );
            }
            seen.1.clear();
            seen.0 = frame;
        }
        let entry = seen.1.entry(self.start).or_insert((self.len, 0, 0, 0));
        entry.1 += 1;
        entry.2 += fetched as u64;
        entry.3 += written as u64;
    }

    /// After a submission, for a copy in the card's memory: `gpu` is what
    /// the card's side holds at offset `at` on, in a piece the compare
    /// found differing. The bytes shaders wrote (those that differ from the
    /// CPU's side, which is what the card's side held when they started)
    /// go into title memory, from the first to the last of them, as
    /// [`Shadow::copy_back`] puts them; the CPU's side takes the result and
    /// sends it up before the next submission. `title` is scratch memory.
    /// Returns the bytes written to title memory.
    pub(crate) fn card_merge(&self, at: usize, gpu: &[u8], title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_none() || at + gpu.len() > self.len as usize {
            return 0;
        }
        // A block the card owns keeps what it wrote (`crate::gpu_owned`).
        if crate::gpu_owned::keeps_landing(start + at, gpu.len()) {
            return 0;
        }
        // SAFETY: inside the mapping (checked above); only the submitting
        // thread writes it.
        let old = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, old) else {
            return 0;
        };
        let last = last_difference(gpu, old).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, old) = (&gpu[first..=last], &mut old[first..=last]);
        self.side_stored(at, n);
        title.clear();
        title.resize(n, 0);
        let mut written = 0;
        if crate::host::read_into((start + at) as *const u8, title) {
            // The stretch as read: what the card did not change is the
            // title's, and may have been written again since.
            // As in `copy_back`: the card's byte where it is not what it
            // was before the submission, else the title's.
            let mut differs = 0u8;
            let was = title.clone();
            for ((t, g), o) in title.iter_mut().zip(gpu).zip(old.iter_mut()) {
                let wrote = if *g != *o { 0xffu8 } else { 0 };
                let merged = (*t & !wrote) | (*g & wrote);
                differs |= merged ^ *t;
                *t = merged;
                *o = merged;
            }
            if differs != 0 {
                written = put_changed(start + at, &was, title);
                if written > 0 {
                    self.check_gpu_ro_merge(start + at, n, "card_merge");
                }
            }
        } else {
            // Title memory is not mapped there: the copy keeps what the
            // card wrote, as before.
            old.copy_from_slice(gpu);
        }
        // The card's side and its "before" take the result.
        self.card_changed(at, at + n);
        if written > 0 {
            crate::land::note_merged(self, start + at, n);
            crate::gpu_owned::landed(self.id, self.len, start + at, n);
        }
        written
    }

    /// [`relay`], for a copy in the card's memory: `gpu` is what the
    /// card's side held at offset `at` on when a fetch sent after send
    /// `fetched_after` (`crate::host`'s order of the queue) ran, in a piece
    /// the compare found differing. The bytes that differ from the CPU's
    /// side are what shaders wrote; they go into title memory, from the
    /// first to the last of them, and into the CPU's side. Nothing is sent
    /// up afterwards (the card holds these bytes or newer ones: sending
    /// them up could undo a later flight's write), and the title's other
    /// bytes are left to the refresh.
    ///
    /// Left out: bytes of the CPU's side that hold title bytes the card
    /// had not received when the fetch ran, those still to go up and those
    /// that went up with a later send. There the card's side is the older
    /// one, and taking it for a shader's write would put it over what the
    /// title wrote. Under the CPU side's lock (the snapshot's, which such
    /// a copy has no other use for), as [`Shadow::merge_under_writes`].
    /// `title` is scratch memory. Returns the bytes written to title
    /// memory.
    pub(crate) fn card_merge_relay(&self, at: usize, gpu: &[u8], fetched_after: u64, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        let Some(card) = &self.card else {
            return 0;
        };
        if at + gpu.len() > self.len as usize {
            return 0;
        }
        // A block the card owns keeps what it wrote (`crate::gpu_owned`).
        if crate::gpu_owned::keeps_landing(start + at, gpu.len()) {
            return 0;
        }
        let _side = self.before.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: inside the mapping (checked above). The offsets are in a
        // range declared and not done with, which no refresh writes; what
        // does write it (the title's bytes put in under shader writes)
        // holds the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, held) else {
            return 0;
        };
        // (Of the whole piece: a word held back may begin before the first
        // byte that differs.)
        let mut kept = Vec::new();
        if card_writes_held() {
            held_back_kept(self.id, start, at, at + gpu.len(), fetched_after, gpu, &mut kept);
        }
        let last = last_difference(gpu, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, held) = (&gpu[first..=last], &mut held[first..=last]);
        self.side_stored(at, n);
        let skip: Vec<(usize, usize)> = {
            let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            let mut skip: Vec<(usize, usize)> = dirty.iter().copied().filter(|&(a, b)| a < at + n && b > at).collect();
            sent.near(fetched_after, at, at + n, &mut skip);
            // (`VICTORY_REFRESH_DOUBLE`: title bytes the early refreshes put
            // in, still to go up, as `dirty`'s.)
            let next = card.next.lock().unwrap_or_else(|e| e.into_inner());
            skip.extend(next.ranges.iter().copied().filter(|&(a, b)| a < at + n && b > at));
            skip
        };
        let mut skip = skip;
        skip.extend(kept);
        title.clear();
        title.resize(n, 0);
        let mapped = crate::host::read_into((start + at) as *const u8, title);
        let was = title.clone();
        let mut changed = false;
        for (a, b) in outside(at, at + n, skip) {
            let (a, b) = (a - at, b - at);
            // Title memory that is not mapped: the CPU's side keeps what
            // the card wrote, as before; `title` is scratch then.
            changed |= merge_piece(&gpu[a..b], &mut held[a..b], &mut title[a..b]);
        }
        if !mapped || !changed {
            return 0;
        }
        let put = put_changed(start + at, &was, title);
        // (Noted without the CPU side's lock: noting takes the copy's.)
        drop(_side);
        if put > 0 {
            self.check_gpu_ro_merge(start + at, n, "card_merge_relay");
            crate::land::note_merged(self, start + at, n);
            crate::gpu_owned::landed(self.id, self.len, start + at, n);
        }
        put
    }
}

/// For tests: copies with no host buffer behind them.
#[cfg(test)]
impl Shadow {
    /// A copy at `data` of title memory `[start, start + len)`, with a card
    /// side if `card`. It is never let go: there is no buffer to release.
    pub(crate) fn unbacked(start: u64, data: *mut u8, len: u64, card: bool) -> Arc<Shadow> {
        // SAFETY: an interface pointer nothing calls.
        let none = || unsafe { std::mem::transmute::<usize, ID3D12Resource>(8) };
        let mut shadow = Shadow::new(none(), data, 0, start, len);
        if card {
            shadow.card = Some(Card {
                staging: None,
                plain: None,
                before: Mutex::default(),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                next: Mutex::default(),
                touched: Default::default(),
                me: Default::default(),
                size: len.next_multiple_of(PIECE as u64),
                offset: 0,
            });
        }
        let shadow = Arc::new(shadow);
        std::mem::forget(shadow.clone());
        shadow
    }

    /// [`Shadow::unbacked`] with a card side and a plain CPU side of its own
    /// ([`plain_sides`]), whose pages never stored are kept if `zeros`
    /// ([`side_zeros`], whatever the switch says).
    pub(crate) fn unbacked_plain(start: u64, len: u64, zeros: bool) -> Arc<Shadow> {
        let mut plain = PlainSide::new(len).expect("plain memory");
        if zeros && !plain.zeros_kept() {
            plain.track_zeros();
        } else if !zeros && plain.zeros_kept() {
            plain.stored = Box::default();
        }
        // SAFETY: an interface pointer nothing calls.
        let none = || unsafe { std::mem::transmute::<usize, ID3D12Resource>(8) };
        let mut shadow = Shadow::new(none(), plain.data(), 0, start, len);
        shadow.card = Some(Card {
            staging: None,
            plain: Some(plain),
            before: Mutex::default(),
            dirty: Mutex::default(),
            sent: Mutex::default(),
            next: Mutex::default(),
            touched: Default::default(),
            me: Default::default(),
            size: len.next_multiple_of(PIECE as u64),
            offset: 0,
        });
        let shadow = Arc::new(shadow);
        std::mem::forget(shadow.clone());
        shadow
    }

    /// What shaders wrote goes into title memory ([`put_changed`]).
    pub(crate) fn put(at: usize, title: &[u8], merged: &[u8]) {
        put_changed(at, title, merged);
    }

    /// What is to go up to the card, noted as sent with `number`, as
    /// [`card_dirty`] does; notes of sends up to `merged` go.
    pub(crate) fn send_up(&self, number: u64, merged: u64) -> Vec<(usize, usize)> {
        let card = self.card.as_ref().unwrap();
        let mut dirty = card.dirty.lock().unwrap();
        let ranges = std::mem::take(&mut *dirty);
        let mut sent = card.sent.lock().unwrap();
        sent.forget(merged);
        sent.note(number, ranges.clone());
        ranges
    }

    /// What is to go up to the card, taken.
    pub(crate) fn take_dirty(&self) -> Vec<(usize, usize)> {
        std::mem::take(&mut *self.card.as_ref().unwrap().dirty.lock().unwrap())
    }
}

impl Shadow {
    /// [`Shadow::card_merge_relay`] of several pieces, each within one
    /// 64 KiB block of title memory: from and to (offsets in the copy), and
    /// where the fetched bytes are. On any thread: several may land pieces
    /// of one copy, no two the same bytes. Returns the bytes put into title
    /// memory.
    ///
    /// What is left out is as there, asked once for all of them: the notes
    /// of bytes that went up (or are to go up) behind the fetch only move
    /// from `dirty` to `sent`, with a later number, and grow only by
    /// [`Shadow::merge_under_writes`], which the lock held here keeps out.
    ///
    /// # Safety
    /// The third of each piece is the address of its bytes, which stay as
    /// they are during the call.
    pub(crate) unsafe fn land_card(&self, pieces: &[(usize, usize, usize)], fetched_after: u64, notes: &mut crate::land::Notes) -> u64 {
        let Some(card) = &self.card else {
            return 0;
        };
        let waiting = std::time::Instant::now();
        let _merging = self.merging.read().unwrap_or_else(|e| e.into_inner());
        crate::land::spent(crate::land::stat::LOCK, waiting);
        let (from, to) = pieces.iter().fold((usize::MAX, 0), |(a, b), p| (a.min(p.0), b.max(p.1)));
        let skip: Vec<(usize, usize)> = {
            let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            let mut skip: Vec<(usize, usize)> = dirty.iter().copied().filter(|&(a, b)| a < to && b > from).collect();
            sent.near(fetched_after, from, to, &mut skip);
            // (`VICTORY_REFRESH_DOUBLE`: as `dirty`'s, `Card::next`.)
            let next = card.next.lock().unwrap_or_else(|e| e.into_inner());
            skip.extend(next.ranges.iter().copied().filter(|&(a, b)| a < to && b > from));
            skip
        };
        // Without `card_writes_held`: `skip` in order and joined once, and
        // each piece's parts found from where it starts
        // ([`outside_sorted_into`]), not by a pass over all of it per piece.
        // (With it, as before: what it keeps is added piece by piece.)
        let held = card_writes_held();
        let skip = if held || skip.is_empty() { skip } else { joined(skip) };
        let mut parts: Vec<(usize, usize)> = Vec::new();
        let mut put = 0;
        for &(lo, hi, now) in pieces {
            if lo >= hi || hi > self.len as usize {
                continue;
            }
            // A block the card owns keeps what it wrote (`crate::gpu_owned`).
            if crate::gpu_owned::keeps_landing(self.start as usize + lo, hi - lo) {
                continue;
            }
            if held {
                let mut near: Vec<(usize, usize)> = skip.iter().copied().filter(|&(a, b)| a < hi && b > lo).collect();
                // SAFETY: the caller's: `hi - lo` fetched bytes.
                let gpu = unsafe { std::slice::from_raw_parts(now as *const u8, hi - lo) };
                held_back_kept(self.id, self.start as usize, lo, hi, fetched_after, gpu, &mut near);
                parts.clear();
                parts.extend(outside(lo, hi, near).into_iter().map(|(a, b)| (a - lo, b - lo)));
            } else {
                outside_sorted_into(lo, hi, &skip, &mut parts);
            }
            // SAFETY: inside the mapping (checked above), in a range
            // declared and not done with, which no refresh writes; the
            // title's bytes are kept out by the lock; the caller's.
            // Where title memory is not mapped the CPU's side keeps what
            // the card wrote, as before.
            // (With `VICTORY_UPCOPY_CHECK=1`: what the CPU's side held, so
            // that the words the landing puts into title memory are noted.)
            let before = crate::host::upcheck::on().then(|| {
                // SAFETY: as below.
                unsafe { std::slice::from_raw_parts(self.data.add(lo), hi - lo) }.to_vec()
            });
            for &(a, b) in &parts {
                self.side_stored(lo + a, b - a);
            }
            let new_before = notes.new_blocks;
            let merged =
                unsafe { crate::land::piece(self.start as usize + lo, now as *const u8, self.data.add(lo), &parts, true, notes, self) };
            self.volume_new(notes.new_blocks - new_before);
            if let Some(before) = before {
                // SAFETY: the caller's.
                let now = unsafe { std::slice::from_raw_parts(now as *const u8, hi - lo) };
                for &(a, b) in &parts {
                    crate::host::upcheck::wrote("a landing", self.id, fetched_after, self.start as usize + lo + a, &now[a..b], Some(&before[a..b]));
                }
            }
            self.walls_merged(hi - lo, merged as usize);
            if merged > 0 {
                self.check_gpu_ro_merge(self.start as usize + lo, hi - lo, "land_card");
                self.note_landing(lo, hi);
                crate::gpu_owned::landed(self.id, self.len, self.start as usize + lo, hi - lo);
            }
            put += merged;
        }
        put
    }

    /// [`Shadow::relay_merge`] of a piece `[at, at + n)` (within one 64 KiB
    /// block of title memory) of a copy in the PC's memory; on any thread,
    /// as [`Shadow::land_card`]. The copy is read once and never written.
    /// Returns the bytes put into title memory.
    pub(crate) fn land_back(&self, at: usize, n: usize, notes: &mut crate::land::Notes) -> u64 {
        let new_before = notes.new_blocks;
        let put = self.land_back_counted(at, n, notes);
        if self.card.is_none() {
            self.volume_landed(n, put as usize);
            self.volume_new(notes.new_blocks - new_before);
        }
        put
    }

    /// [`Shadow::land_back`], without `crate::volume`'s count.
    fn land_back_counted(&self, at: usize, n: usize, notes: &mut crate::land::Notes) -> u64 {
        if self.card.is_some() || n == 0 || at + n > self.len as usize {
            return 0;
        }
        let waiting = std::time::Instant::now();
        let _merging = self.merging.read().unwrap_or_else(|e| e.into_inner());
        crate::land::spent(crate::land::stat::LOCK, waiting);
        // The snapshot's memory stays where it is until the range is done
        // with (`copy_back_done`), which comes after this.
        let Some(held) = self.before.lock().unwrap_or_else(|e| e.into_inner()).as_mut().map(Vec::as_mut_ptr) else {
            return 0;
        };
        // SAFETY: inside the copy's mapping (checked above), which only the
        // card writes there, and inside the snapshot's allocation, which
        // holds the copy's length (`writing`): these offsets are in a range
        // declared and not done with, whose bytes it holds, and the lock
        // keeps out what else writes them. Title memory that is not there
        // is looked at again when the next flight that declared the range
        // lands.
        let before = crate::host::upcheck::on().then(|| unsafe { std::slice::from_raw_parts(held.add(at), n) }.to_vec());
        let put = unsafe { crate::land::piece(self.start as usize + at, self.data.add(at), held.add(at), &[(0, n)], false, notes, self) };
        if let Some(before) = before {
            // SAFETY: as above.
            let now = unsafe { std::slice::from_raw_parts(self.data.add(at), n) };
            crate::host::upcheck::wrote("a landing of a copy in PC memory", self.id, 0, self.start as usize + at, now, Some(&before));
        }
        if put > 0 {
            self.check_gpu_ro_merge(self.start as usize + at, n, "land_back");
        }
        put
    }

    /// [`gpu_ro_check`]: warns when what shaders wrote, merged into title
    /// memory at `[title_at, title_at + len)`, lies in GPU-read-only memory.
    ///
    /// [`gpu_ro_guard`]: merged bytes wholly inside such memory turn the skip
    /// off for the run (one warning).
    fn check_gpu_ro_merge(&self, title_at: usize, len: usize, path: &'static str) {
        if !gpu_ro_looked_at() || !overlaps_gpu_readonly(title_at as u64, len as u64) {
            return;
        }
        if !gpu_ro_check() {
            if gpu_ro_guard_saw(title_at as u64, len as u64) {
                tracing::warn!(
                    path,
                    range = format_args!("{title_at:#x}..{:#x}", title_at + len),
                    shadow = format_args!("{:#x}+{:#x}", self.start, self.len),
                    "VICTORY_GPU_RO_GUARD: GPU-written bytes merged into memory with a read-only GPU protection: \
                     the skip of such memory is off for the rest of the run"
                );
            }
            return;
        }
        static WARNED: AtomicU64 = AtomicU64::new(0);
        let n = WARNED.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 16 || n.is_power_of_two() {
            tracing::warn!(
                hit = n,
                path,
                range = format_args!("{title_at:#x}..{:#x}", title_at + len),
                shadow = format_args!("{:#x}+{:#x}", self.start, self.len),
                card = self.card.is_some(),
                "VICTORY_GPU_RO_CHECK: GPU write merged into GPU-read-only title memory"
            );
        }
    }

    /// What shaders wrote in 64 KiB block `block` (of title memory) of this
    /// copy was put into title memory beside the guard, which was noted as a
    /// write with number `now`, `before` the number of the block's last write
    /// before. If the copy held title memory's bytes of the block ahead of
    /// that it holds them still, and is noted to ([`crate::land`] says why);
    /// whether it was.
    ///
    /// That it did: it took the whole block after that write, and no other
    /// came that is not noted yet. Looked at after the note, whatever comes
    /// later has a number above it: a write of the title's takes the block's
    /// bit, until an asking has noted it.
    pub(crate) fn landed(&self, block: usize, before: u64, now: u64) -> bool {
        let Some(page) = block.checked_sub(self.start as usize / PAGE) else {
            return false;
        };
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let Some(at) = copied.pages.get_mut(page) else {
            return false;
        };
        let held = *at != 0 && *at >= before && crate::watch::block_published(block);
        if held {
            *at = (*at).max(now);
            self.marks.page(page, *at);
        }
        held
    }

    /// What shaders wrote in 64 KiB block `block` (of title memory) of this
    /// copy was put into title memory through the title's own address, and
    /// noted as an asking with number `now` ([`crate::watch::landed_title`];
    /// `VICTORY_LAND_TAKEN_TITLE`). If the copy holds title memory's bytes of
    /// the block as of that asking ([`holds_after_landing`]) it is noted to;
    /// whether it was.
    pub(crate) fn landed_title(&self, block: usize, now: u64) -> bool {
        let Some(page) = block.checked_sub(self.start as usize / PAGE) else {
            return false;
        };
        let Some(taken) = self.copied.lock().unwrap_or_else(|e| e.into_inner()).pages.get(page).copied() else {
            return false;
        };
        let (lo, hi) = (self.start as usize, (self.start + self.len) as usize);
        // SAFETY: the CPU's side of the copy, `len` bytes, only read.
        if !unsafe { holds_after_landing(block, taken, now, lo, hi, self.data) } {
            return false;
        }
        // (A refresh that took the block meanwhile: its number stands.)
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        match copied.pages.get_mut(page) {
            Some(at) if *at == taken => {
                *at = now;
                self.marks.page(page, now);
                true
            }
            _ => false,
        }
    }
}

/// `VICTORY_LAND_TAKEN_TITLE` ([`crate::land`]): whether a copy that took
/// 64 KiB block `block` (of title memory) after asking `taken` holds title
/// memory's bytes of it as of asking `now`, the note of a landing through the
/// title's own address ([`crate::watch::landed_title`]).
///
/// It does if every 4 KiB the journal has as written after `taken` is the
/// same in title memory and in `held`, the copy's CPU side (title memory
/// from `lo` to `hi`, `held` at `lo`): the landing's own writes, which went
/// into both, and any write of the title's that the note took in with them
/// (the kernel cannot tell them apart) and that the copy does not hold. The
/// rest of the block was not written after `taken`. Title memory is read
/// after the note: whatever the title writes from then on is noted later,
/// with a number above `now`, and the next refresh takes it. `false` too for
/// a copy that never took the block, or took it after `now`.
///
/// # Safety
/// `held` is readable from 0 to `hi - lo`.
pub(crate) unsafe fn holds_after_landing(block: usize, taken: u64, now: u64, lo: usize, hi: usize, held: *const u8) -> bool {
    thread_local! {
        static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    if taken == 0 || taken >= now {
        return false;
    }
    let parts = crate::watch::parts_written(&[(block, taken)])[0];
    TITLE.with_borrow_mut(|title| {
        crate::watch::part_runs(parts).all(|(a, b)| {
            let (from, to) = ((block * PAGE + a * KERNEL_PAGE).max(lo), (block * PAGE + b * KERNEL_PAGE).min(hi));
            if from >= to {
                return true;
            }
            title.resize(to - from, 0);
            // (Pages that are not there read as zeros, as a refresh reads them.)
            crate::host::copy_mapped(title.as_mut_ptr(), from as *const u8, to - from, false);
            // SAFETY: the caller's.
            title[..] == *unsafe { std::slice::from_raw_parts(held.add(from - lo), to - from) }
        })
    })
}

#[cfg(test)]
mod land_title_tests {
    use super::{PAGE, holds_after_landing};
    use crate::watch::{landed_title, writes};

    /// A block of memory the kernel watches, as the title's plain memory.
    fn watched() -> usize {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        // SAFETY: a fresh allocation of our own, kept (the journal knows it).
        let at = unsafe { VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        // (Written once first: a page's first touch counted as a write here.)
        // SAFETY: the allocation.
        unsafe { std::ptr::write_bytes(at as *mut u8, 0, PAGE) };
        at
    }

    fn put(at: usize, value: u8) {
        // SAFETY: inside the block.
        unsafe { (at as *mut u8).write_volatile(value) };
    }

    /// A copy takes the block, as a refresh does: its bytes, and the asking
    /// after which they were taken.
    fn take(block: usize) -> (Vec<u8>, u64) {
        let (now, _) = writes(block, block + PAGE, false).expect("watched");
        // SAFETY: the block.
        (unsafe { std::slice::from_raw_parts(block as *const u8, PAGE) }.to_vec(), now)
    }

    /// Whether the next refresh of a copy that took the block after `taken`
    /// takes it again.
    fn refreshed(block: usize, taken: u64) -> bool {
        let (_, notes) = writes(block, block + PAGE, false).expect("watched");
        notes.iter().any(|&(page, write)| page == block / PAGE && write > taken)
    }

    /// A landing through the title's address: what shaders wrote goes into
    /// title memory and into the copy alike, then it is noted.
    fn land(block: usize, copy: &mut [u8], offset: usize, value: u8) -> u64 {
        put(block + offset, value);
        copy[offset] = value;
        landed_title(block / PAGE).expect("watched")
    }

    /// `VICTORY_LAND_TAKEN_TITLE`: a landing alone is not taken again by the
    /// next refresh; a write of the title's after it is; one before its note
    /// (which the kernel cannot tell from ours) keeps the copy from being
    /// noted as up to date, so the refresh takes the block as before.
    #[test]
    fn a_landing_alone_is_left_and_a_title_write_after_it_is_taken() {
        let block = watched();
        let (mut copy, taken) = take(block);
        assert!(!refreshed(block, taken));

        // Landing only: skipped.
        let now = land(block, &mut copy, 0x100, 0xab);
        assert!(now > taken);
        // SAFETY: `copy` holds the block.
        assert!(unsafe { holds_after_landing(block / PAGE, taken, now, block, block + PAGE, copy.as_ptr()) });
        let taken = now;
        assert!(!refreshed(block, taken), "a landing alone is left");

        // Landing, then a write of the title's: refreshed.
        let now = land(block, &mut copy, 0x5100, 0xcd);
        // SAFETY: as above.
        assert!(unsafe { holds_after_landing(block / PAGE, taken, now, block, block + PAGE, copy.as_ptr()) });
        let taken = now;
        put(block + 0x5200, 7);
        assert!(refreshed(block, taken), "the title wrote after the landing");

        // A write of the title's before the landing's note, then the
        // landing: not held, so the stamp stays and the block is refreshed.
        let (mut copy, taken) = take(block);
        put(block + 0x9000, 9);
        let now = land(block, &mut copy, 0x9100, 0xef);
        // SAFETY: as above.
        assert!(!unsafe { holds_after_landing(block / PAGE, taken, now, block, block + PAGE, copy.as_ptr()) });
        assert!(refreshed(block, taken), "the title wrote before the note");

        // A copy that never took the block, or took it after the note: not held.
        // SAFETY: as above.
        assert!(!unsafe { holds_after_landing(block / PAGE, 0, now, block, block + PAGE, copy.as_ptr()) });
        assert!(!unsafe { holds_after_landing(block / PAGE, now, now, block, block + PAGE, copy.as_ptr()) });
    }

    /// `VICTORY_LAND_TAKEN_SHARED`: two copies land in one block, asked about
    /// once. A copy that holds what the other landed is noted; one that does
    /// not (it holds older bytes where the other wrote) is not, and its next
    /// refresh takes the block. A copy that ends before the other's pages is
    /// noted whatever lies there.
    #[test]
    fn two_copies_landing_in_one_block_are_each_checked() {
        let block = watched();
        let (mut a, taken_a) = take(block);
        let (mut b, taken_b) = take(block);
        // Both land; `a` is given what `b` wrote too (an alias of the same
        // bytes), `b` is not given what `a` wrote.
        put(block + 0x100, 0x11);
        a[0x100] = 0x11;
        b[0x100] = 0x11;
        put(block + 0x3100, 0x22);
        a[0x3100] = 0x22;
        let now = landed_title(block / PAGE).expect("watched");
        // SAFETY (all): the copies hold the block, or its first `half`.
        assert!(unsafe { holds_after_landing(block / PAGE, taken_a, now, block, block + PAGE, a.as_ptr()) });
        assert!(!unsafe { holds_after_landing(block / PAGE, taken_b, now, block, block + PAGE, b.as_ptr()) });
        // `b` as a copy of the first 12 KiB only: the page it lacks is not its.
        let half = 0x3000;
        assert!(unsafe { holds_after_landing(block / PAGE, taken_b, now, block, block + half, b.as_ptr()) });
    }

    /// `VICTORY_LAND_ASK_LATE`: blocks landed in, a few blocks apart, are
    /// asked about by one kernel asking and answered with one number; a
    /// write of the title's in a block between them is noted by it (taken
    /// by that block's next refresh, not lost), and one after it is taken
    /// as before. Blocks too far apart are spans of their own.
    #[test]
    fn landed_blocks_a_few_apart_are_asked_about_once() {
        use crate::watch::{land_spans, landed_title_span};
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const BLOCKS: usize = 64;
        // SAFETY: a fresh allocation of our own, kept (the journal knows it).
        let base = unsafe { VirtualAlloc(std::ptr::null(), BLOCKS * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        // SAFETY: the allocation.
        unsafe { std::ptr::write_bytes(base as *mut u8, 0, BLOCKS * PAGE) };
        let block = |i: usize| base + i * PAGE;
        let mut copies: Vec<(Vec<u8>, u64)> = (0..BLOCKS).map(|i| take(block(i))).collect();
        let landed = [0usize, 2, 5, 40];
        let numbers: Vec<usize> = landed.iter().map(|&i| block(i) / PAGE).collect();
        assert_eq!(land_spans(&numbers, 4), vec![0..3, 3..4], "40 is too far from 5");
        assert_eq!(land_spans(&numbers, 0), vec![0..1, 1..2, 2..3, 3..4]);
        // The landings, and a write of the title's in block 3, between them.
        for &i in &landed {
            put(block(i) + 0x40, 0x5a);
            copies[i].0[0x40] = 0x5a;
        }
        put(block(3) + 0x80, 0x33);
        let nows = landed_title_span(&numbers[0..3]);
        let now = nows[0].expect("watched");
        assert!(nows.iter().all(|&n| n == Some(now)), "one asking, one number");
        for &i in &landed[..3] {
            let (copy, taken) = &copies[i];
            assert!(now > *taken);
            // SAFETY: `copy` holds the block.
            assert!(unsafe { holds_after_landing(block(i) / PAGE, *taken, now, block(i), block(i) + PAGE, copy.as_ptr()) });
        }
        assert!(refreshed(block(3), copies[3].1), "the title's write between them is noted, not lost");
        assert!(!refreshed(block(4), copies[4].1), "nothing written there");
        // Block 40 was not asked about yet: its own asking finds the landing.
        let late = landed_title_span(&numbers[3..]);
        assert!(late[0].expect("watched") > now);
        // A write of the title's after the asking: taken as before.
        put(block(2) + 0x100, 1);
        assert!(refreshed(block(2), now));
    }
}

#[cfg(test)]
mod given_bench {
    use super::Shadow;

    /// Offline microbenchmark (ignored; `cargo test --release -p victory-gpu
    /// given_bench -- --ignored --nocapture`, with `VICTORY_RELAY=1` for the
    /// relay's count as in the game): what a range given to shaders again in
    /// a submission costs in [`Shadow::writing`] (the copy's locks, the
    /// relay's count, the scan of the pending ranges) against the look in
    /// the submission's table that `VICTORY_GIVEN_ONCE` makes instead, for
    /// copies with `n` ranges pending.
    #[test]
    #[ignore]
    fn given_bench() {
        const CALLS: usize = 200_000;
        println!("relay (VICTORY_RELAY): {}", super::relay());
        for n in [1usize, 16, 64, 256, 1024] {
            let data = Box::leak(vec![0u8; 1 << 20].into_boxed_slice()).as_mut_ptr();
            let shadow = Shadow::unbacked(0x4000_0000, data, 1 << 20, true);
            let ranges: Vec<(usize, usize)> = (0..n).map(|i| (0x4000_0000 + (i * 977) % (1 << 19), 64 + i % 512)).collect();
            for &(a, l) in &ranges {
                shadow.writing(a, l);
            }
            let began = std::time::Instant::now();
            for i in 0..CALLS {
                let (a, l) = ranges[(i * 7919) % n];
                shadow.writing(a, l);
            }
            let writing = began.elapsed().as_nanos() as f64 / CALLS as f64;
            let mut given: std::collections::HashSet<(usize, usize, usize), std::hash::BuildHasherDefault<crate::host::AddressHash>> =
                Default::default();
            let key = std::sync::Arc::as_ptr(&shadow) as usize;
            for &(a, l) in &ranges {
                given.insert((key, a, l));
            }
            let began = std::time::Instant::now();
            let mut again = 0usize;
            for i in 0..CALLS {
                let (a, l) = ranges[(i * 7919) % n];
                again += usize::from(!given.insert(std::hint::black_box((key, a, l))));
            }
            let look = began.elapsed().as_nanos() as f64 / CALLS as f64;
            assert_eq!(again, CALLS);
            println!("{n:5} ranges pending: writing again {writing:7.1} ns, the table's look {look:5.1} ns");
        }
    }
}

#[cfg(test)]
mod print_tests {
    use super::Shadow;
    use crate::prints::{LEVEL_TEST, Verdict};

    /// A window "in card memory the CPU maps" (here a shared buffer, mapped
    /// the same way) over `title`, `len` bytes.
    fn window_of(title: &[u8]) -> Option<Shadow> {
        let len = title.len();
        let (buffer, data) = crate::host::host()?.shared_buffer(len as u64)?;
        let mut shadow = Shadow::new(buffer, data, 0, title.as_ptr() as u64, len as u64);
        shadow.window = true;
        shadow.mapped = true;
        Some(shadow)
    }

    /// With `VICTORY_BAR_PRINTS` a refresh stores the title's bytes and
    /// prints them; the compare is then answered from title memory alone.
    #[test]
    fn a_printed_window_is_compared_without_reading_it() {
        LEVEL_TEST.set(Some(1));
        let mut title: Vec<u8> = (0..8192u32).map(|i| (i * 7) as u8).collect();
        let base = title.as_ptr() as usize;
        let Some(shadow) = window_of(&title) else {
            LEVEL_TEST.set(None);
            return; // no host GPU
        };
        let prints = shadow.printed().expect("a small mapped window gets prints");
        assert_eq!(shadow.judge_printed(prints, 100, 900), Verdict::Unknown, "nothing stored since");
        shadow.copy(base, base + 8192);
        // SAFETY: the window's mapping, 8192 bytes.
        assert_eq!(unsafe { std::slice::from_raw_parts(shadow.data, 8192) }, &title[..], "the bytes went in");
        let prints = shadow.printed().unwrap();
        assert_eq!(shadow.judge_printed(prints, 100, 900), Verdict::Same);
        title[500] ^= 0xff;
        assert_eq!(shadow.judge_printed(prints, 100, 900), Verdict::Differs);
        title[500] ^= 0xff;
        title[70] ^= 0xff;
        assert_eq!(shadow.judge_printed(prints, 100, 900), Verdict::Edge, "outside the part, in its first line");
        // A refresh of part of a line forgets it.
        shadow.copy(base + 70, base + 75);
        assert_eq!(shadow.judge_printed(prints, 100, 900), Verdict::Unknown);
        shadow.copy(base, base + 128);
        assert_eq!(shadow.judge_printed(prints, 100, 900), Verdict::Same);
        LEVEL_TEST.set(None);
    }

    /// With `VICTORY_BAR_MIRROR` a refresh stores the title's bytes through
    /// the window's mirror; the mirror then answers whether a store changes
    /// a part, exactly (no edges), and prints are not made.
    #[test]
    fn a_mirrored_window_is_stored_and_compared_through_its_mirror() {
        use crate::bar_mirror::LEVEL_TEST as MIRROR;
        let _ = crate::safecopy::on();
        MIRROR.set(Some(1));
        LEVEL_TEST.set(Some(1));
        let mut title: Vec<u8> = (0..8192u32).map(|i| (i * 7) as u8).collect();
        let base = title.as_ptr() as usize;
        let Some(shadow) = window_of(&title) else {
            MIRROR.set(None);
            LEVEL_TEST.set(None);
            return; // no host GPU
        };
        assert!(shadow.printed().is_none(), "no prints beside a mirror");
        assert!(shadow.mirror_now().is_none(), "made at the first compare only");
        let mirror = shadow.mirrored().expect("a small mapped window gets a mirror");
        assert!(!mirror.knows(0, 8192));
        shadow.copy(base, base + 8192);
        // SAFETY: the window's mapping, 8192 bytes.
        assert_eq!(unsafe { std::slice::from_raw_parts(shadow.data, 8192) }, &title[..], "the bytes went in");
        assert!(mirror.knows(0, 8192), "stored whole: known");
        let mut none = 0;
        let differs = |title: &[u8], none: &mut usize| unsafe { mirror.differs(shadow.data.cast_const(), 100, 900, &title[100..900], none) };
        assert_eq!(differs(&title, &mut none), Some(false));
        title[500] ^= 0xff;
        assert_eq!(differs(&title, &mut none), Some(true));
        title[500] ^= 0xff;
        title[70] ^= 0xff;
        assert_eq!(differs(&title, &mut none), Some(false), "outside the part: no doubt");
        // A refresh of part of a known line keeps it known and exact.
        shadow.copy(base + 70, base + 75);
        assert!(mirror.knows(64, 128));
        assert_eq!(differs(&title, &mut none), Some(false));
        // SAFETY: as above.
        assert_eq!(unsafe { std::slice::from_raw_parts(shadow.data, 8192) }, &title[..]);
        // The hold: nothing under a flight's reads changes, nothing to wait for.
        let (last, bytes) = shadow.mirror_hold(mirror, vec![(base + 100, base + 900, 7)]);
        assert_eq!((last, bytes), (0, 0));
        title[800] ^= 1;
        let (last, bytes) = shadow.mirror_hold(mirror, vec![(base + 100, base + 900, 7), (base + 2000, base + 3000, 9)]);
        assert_eq!((last, bytes), (7, 800), "only the part that changes is waited for");
        // Shaders declared to write it: the mirror is no longer used.
        shadow.written.store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(shadow.mirror_now().is_none() && shadow.mirrored().is_none());
        MIRROR.set(None);
        LEVEL_TEST.set(None);
    }

    /// Off, or once shaders are declared to write the window, no prints.
    #[test]
    fn no_prints_when_off_or_shader_written() {
        let title = vec![0u8; 4096];
        LEVEL_TEST.set(Some(0));
        let Some(shadow) = window_of(&title) else {
            LEVEL_TEST.set(None);
            return; // no host GPU
        };
        assert!(shadow.printed().is_none());
        LEVEL_TEST.set(Some(2));
        shadow.written.store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(shadow.printed().is_none());
        LEVEL_TEST.set(None);
    }
}

#[cfg(test)]
mod land_tests {
    use super::{Card, PIECE, Shadow};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    /// A copy in the card's memory of title memory at `title` (its card side
    /// is never looked at here), all bytes 0 on the CPU's side.
    fn copy_of(title: usize, len: usize) -> Option<Shadow> {
        let (buffer, data) = crate::host::host()?.shared_buffer(len as u64)?;
        // SAFETY: the mapping, `len` bytes.
        unsafe { std::ptr::write_bytes(data, 0, len) };
        let mut shadow = Shadow::new(buffer.clone(), data, 0, title as u64, len as u64);
        shadow.card = Some(Card {
            staging: Some(buffer),
            plain: None,
            before: Mutex::default(),
            dirty: Mutex::default(),
            sent: Mutex::default(),
            next: Mutex::default(),
                touched: Default::default(),
                me: Default::default(),
            size: len as u64,
            offset: 0,
        });
        Some(shadow)
    }

    /// Whether shaders may be writing a copy is answered without the lock
    /// as it was with it (from edsuuu/VI-BR-PORT 8f09bda62).
    #[test]
    fn ranges_shaders_write_are_known_without_the_lock() {
        const LEN: usize = 4 * PIECE;
        let title = memory(LEN, false);
        let Some(shadow) = copy_of(title, LEN) else {
            return; // no host GPU
        };
        assert!(!shadow.writes_pending());
        assert!(shadow.pending_in(title, title + LEN).is_empty());
        let (one, two) = ((title, title + PIECE), (title + 2 * PIECE, title + 3 * PIECE));
        shadow.writing(one.0, PIECE);
        shadow.writing(two.0, PIECE);
        shadow.writing(one.0, PIECE);
        assert!(shadow.writes_pending());
        assert!(shadow.writes_pending_in(title + PIECE - 1, title + PIECE));
        assert!(!shadow.writes_pending_in(title + PIECE, title + 2 * PIECE));
        assert_eq!(shadow.pending_in(title, title + LEN), vec![one, two]);
        assert_eq!(shadow.pending_in(title + 2 * PIECE, title + LEN), vec![two]);
        shadow.copy_back_done(&[one]);
        assert!(shadow.writes_pending());
        assert_eq!(shadow.pending_in(title, title + LEN), vec![two]);
        shadow.copy_back_done(&[two]);
        assert!(!shadow.writes_pending());
        assert!(!shadow.writes_pending_in(title, title + LEN));
        assert!(shadow.pending_in(title, title + LEN).is_empty());
    }

    /// Memory that stays (`crate::watch` knows its addresses): private, or a
    /// view noted as the runtime notes the title's.
    fn memory(len: usize, view: bool) -> usize {
        use windows_sys::Win32::System::Memory as mem;
        // SAFETY: plain allocations of our own.
        unsafe {
            if !view {
                return mem::VirtualAlloc(std::ptr::null(), len, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) as usize;
            }
            let section = mem::CreateFileMappingW(-1isize as _, std::ptr::null(), mem::PAGE_READWRITE, 0, len as u32, std::ptr::null());
            let at = mem::MapViewOfFile(section, mem::FILE_MAP_WRITE, 0, 0, len).Value as usize;
            crate::inplace::title_memory_section(section as usize, len as u64, true);
            crate::title_memory_remapped(at, len);
            crate::inplace::title_memory_view(at, len, section as usize, 0);
            at
        }
    }

    fn random(seed: &mut u64) -> usize {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 8) as usize
    }

    /// [`Shadow::land_card`] leaves title memory and the CPU's side as
    /// [`Shadow::card_merge_relay`] does, with title bytes that went up
    /// behind the fetch, or have not gone up, left out.
    #[test]
    fn pieces_land_as_the_merge_one_by_one_lands_them() {
        assert!(crate::safecopy::on());
        const LEN: usize = 3 * PIECE;
        let mut seed = 0x1234_5678_9abcu64;
        for view in [false, true] {
            let (a, b) = (memory(LEN, view), memory(LEN, view));
            let (Some(one), Some(many)) = (copy_of(a, LEN), copy_of(b, LEN)) else {
                return; // no host GPU
            };
            // SAFETY: the two memories and the two mappings.
            let bytes = |at: usize| unsafe { std::slice::from_raw_parts_mut(at as *mut u8, LEN) };
            for round in 0..40u32 {
                let base: Vec<u8> = (0..LEN).map(|_| random(&mut seed) as u8).collect();
                let (mut held, mut title, mut now) = (base.clone(), base.clone(), base);
                let (mut dirty, mut sent) = (Vec::new(), Vec::new());
                for k in 0..120 {
                    let at = random(&mut seed) % LEN / 4 * 4;
                    let n = (random(&mut seed) % 900 / 4 * 4).min(LEN - at);
                    match k % 4 {
                        0 | 1 => now[at..at + n].fill(random(&mut seed) as u8),
                        2 => title[at..at + n].fill(random(&mut seed) as u8),
                        // Title bytes put into the CPU's side meanwhile.
                        _ => {
                            let byte = random(&mut seed) as u8;
                            held[at..at + n].fill(byte);
                            title[at..at + n].fill(byte);
                            if k % 8 == 3 {
                                dirty.push((at, at + n));
                            } else {
                                sent.push((at, at + n, u64::from(round % 3) + (k as u64 / 16)));
                            }
                        }
                    }
                }
                let after = 4u64;
                for (shadow, at) in [(&one, a), (&many, b)] {
                    crate::watch::writing(at, LEN);
                    bytes(at).copy_from_slice(&title);
                    bytes(shadow.data as usize).copy_from_slice(&held);
                    let card = shadow.card.as_ref().expect("made with one");
                    *card.dirty.lock().unwrap() = dirty.clone();
                    *card.sent.lock().unwrap() = super::SentRuns::of(&sent);
                }
                let pieces: Vec<(usize, usize)> = (0..3).map(|p| (p * PIECE + 16, (p + 1) * PIECE - 4)).collect();
                let mut scratch = Vec::new();
                for &(lo, hi) in &pieces {
                    one.card_merge_relay(lo, &now[lo..hi], after, &mut scratch);
                }
                let addressed: Vec<(usize, usize, usize)> =
                    pieces.iter().map(|&(lo, hi)| (lo, hi, now.as_ptr() as usize + lo)).collect();
                let mut notes = crate::land::Notes::default();
                // SAFETY: the fetched bytes are `now`'s.
                unsafe { many.land_card(&addressed, after, &mut notes) };
                notes.flush();
                assert!(bytes(a) == bytes(b), "title memory, round {round}");
                assert!(bytes(one.data as usize) == bytes(many.data as usize), "the CPU's side, round {round}");
            }
        }
    }

    /// Landings of one copy on several threads, the title writing dwords of
    /// the same blocks, and the title's bytes put into the CPU's side under
    /// the shaders' writes ([`Shadow::merge_under_writes`]), all at once. The
    /// card has never received the title's bytes: what is fetched holds older
    /// ones there, which must not be taken for shaders' writes.
    #[test]
    fn landings_and_title_bytes_going_in_keep_each_others_bytes() {
        assert!(crate::safecopy::on());
        const BLOCKS: usize = 16;
        const LEN: usize = BLOCKS * PIECE;
        let title = memory(LEN, true);
        let Some(shadow) = copy_of(title, LEN) else {
            return; // no host GPU
        };
        shadow.pending.lock().unwrap().push((title, title + LEN));
        shadow.has_pending.store(true, Ordering::Release);
        // SAFETY: committed, aligned; touched as atomics or by the landing's
        // stores of whole dwords.
        let dword = |i: usize| unsafe { &*((title + i * 4) as *const AtomicU32) };
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            let writer = s.spawn(|| {
                let mut value = 1u32;
                while !stop.load(Ordering::Relaxed) {
                    for i in (1..LEN / 4).step_by(4 * 331) {
                        assert_eq!(dword(i).swap(value, Ordering::Relaxed), value - 1, "dword {i}: undone");
                    }
                    value += 1;
                    std::thread::sleep(std::time::Duration::from_micros(200));
                }
                value - 1
            });
            s.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    let mut runs = usize::MAX;
                    assert!(!shadow.merge_under_writes(title, LEN, &mut runs));
                    // Sent up, as the preparing of a submission would: noted
                    // with a number behind the fetches'.
                    let card = shadow.card.as_ref().expect("made with one");
                    let mut dirty = card.dirty.lock().unwrap();
                    let mut sent = card.sent.lock().unwrap();
                    sent.note(9, std::mem::take(&mut *dirty));
                }
            });
            let mut now = vec![0u8; LEN];
            for round in 1..200u32 {
                for block in (0..BLOCKS).filter(|b| !(*b as u32 * 5 + round).is_multiple_of(3)) {
                    for i in (block * PIECE / 4 + 3..(block + 1) * PIECE / 4).step_by(4) {
                        now[i * 4..i * 4 + 4].copy_from_slice(&(round << 20 | i as u32).to_le_bytes());
                    }
                }
                let at = now.as_ptr() as usize;
                crate::land::each(BLOCKS, &|b| {
                    let mut notes = crate::land::Notes::default();
                    let (lo, hi) = (b * PIECE, (b + 1) * PIECE);
                    // SAFETY: the fetched bytes are `now`'s; each block once.
                    unsafe { shadow.land_card(&[(lo, hi, at + lo)], 8, &mut notes) };
                    notes.flush();
                });
                for i in (3..LEN / 4).step_by(4 * 53) {
                    let expect = u32::from_le_bytes(now[i * 4..i * 4 + 4].try_into().expect("four"));
                    assert_eq!(dword(i).load(Ordering::Relaxed), expect, "round {round} dword {i}");
                }
            }
            stop.store(true, Ordering::Relaxed);
            let last = writer.join().expect("nothing undone");
            assert!((1..LEN / 4).step_by(4 * 331).all(|i| dword(i).load(Ordering::Relaxed) == last));
        });
    }
}

struct Entry {
    end: u64,
    shadow: Option<Arc<Shadow>>,
    /// Committed in a default heap ([`Shadow::title_cannot_write`]).
    title_cannot_write: bool,
    /// Its copy was let go idle ([`let_go_unused_copies`]) and not made
    /// again since: the next one made is counted as made again.
    idle_gone: bool,
}

/// Title buffers by (start address, resource), with their copy once made.
///
/// Read by every view a draw names, on all recording threads at once, and
/// written when a buffer comes, goes or gets its copy: readers share it
/// (`VICTORY_SHADOW_SHARDED=1`: each under a lock of its thread's own,
/// `crate::read_mostly`; from Androtim/MiniVI 5bfc066cdd).
static BUFFERS: crate::read_mostly::ReadMostly<BTreeMap<(u64, usize), Entry>> =
    crate::read_mostly::ReadMostly::new(BTreeMap::new(), crate::read_mostly::shadow_sharded, 0);

fn buffers() -> crate::read_mostly::WriteGuard<'static, BTreeMap<(u64, usize), Entry>> {
    let map = BUFFERS.write().unwrap_or_else(|e| e.into_inner());
    // What threads remember of it ([`FOUND`]) is of before.
    BUFFERS_CHANGED.fetch_add(1, Ordering::SeqCst);
    map
}

/// How often [`BUFFERS`] was taken to be changed.
static BUFFERS_CHANGED: AtomicU64 = AtomicU64::new(1);

/// See [`BUFFERS_CHANGED`] (`VICTORY_LIST_VIEWS_FRAME`).
pub(crate) fn changes() -> u64 {
    BUFFERS_CHANGED.load(Ordering::SeqCst)
}

/// Answers a thread remembers (a power of two). From ReTerryDavis/ReVIctory
/// 3e5cb1d44: 4096, was 1024.
const FOUND_MOST: usize = 4096;

/// An ask (address, bytes), the count of changes it was answered at, and the
/// answer.
type Found = (u64, u64, u64, std::sync::Weak<Shadow>);

thread_local! {
    /// The last answers of [`lookup`] out of [`BUFFERS`], by a hash of the
    /// ask: the same buffers are asked about draw after draw, from five
    /// threads, each time through the map's lock and a dozen of its nodes
    /// (7 % of the recording threads' time, profile waits-1).
    static FOUND: std::cell::RefCell<Vec<Found>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Whether [`FOUND`] is kept (`VICTORY_QUICK_FIND=0`: not).
fn quick_find() -> bool {
    crate::toggled!("VICTORY_QUICK_FIND")
}

#[inline]
fn found_at(address: u64, len: u64) -> usize {
    const { assert!(FOUND_MOST.is_power_of_two()) };
    let h = (address ^ len.rotate_left(32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (h >> 52) as usize & (FOUND_MOST - 1)
}

/// What this thread remembers of an ask, if nothing changed since.
fn found(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let changed = BUFFERS_CHANGED.load(Ordering::SeqCst);
    let shadow = FOUND.with(|f| {
        let f = f.borrow();
        let (a, n, at, shadow) = f.get(found_at(address, len))?;
        ((*a, *n, *at) == (address, len, changed)).then(|| shadow.upgrade()).flatten()
    })?;
    // Whoever takes the map to let a copy go that nobody holds finds it held
    // now, or had counted before: then it is not handed out.
    std::sync::atomic::fence(Ordering::SeqCst);
    (BUFFERS_CHANGED.load(Ordering::SeqCst) == changed).then_some(shadow)
}

/// Remembers an answer given while `changed` was the count.
fn remember(address: u64, len: u64, changed: u64, shadow: &Arc<Shadow>) {
    FOUND.with(|f| {
        let mut f = f.borrow_mut();
        if f.is_empty() {
            f.resize_with(FOUND_MOST, || (0, 0, 0, std::sync::Weak::new()));
        }
        f[found_at(address, len)] = (address, len, changed, Arc::downgrade(shadow));
    });
}

fn buffers_read() -> crate::read_mostly::ReadGuard<'static, BTreeMap<(u64, usize), Entry>> {
    BUFFERS.read().unwrap_or_else(|e| e.into_inner())
}

/// A title buffer exists at `start` (`len` bytes); `title_cannot_write`: it
/// is committed in a default heap (voidopcode/vilocity 9dfacff1b).
pub(crate) fn register(resource: usize, start: u64, len: u64, title_cannot_write: bool) {
    let before = buffers().insert(
        (start, resource),
        Entry {
            end: start + len,
            shadow: None,
            title_cannot_write,
            idle_gone: false,
        },
    );
    // From Belobug 40b8b9b55: a buffer made again at the same place and
    // address: its old copy may still be named by lists and descriptors, as
    // one the title released (`VICTORY_REREGISTER_RETIRES`, on unless `0`;
    // `0`: dropped here, as before).
    if let Some(shadow) = before.and_then(|e| e.shadow) {
        if crate::toggled!("VICTORY_REREGISTER_RETIRES") {
            crate::host::retire(shadow);
        } else {
            drop(shadow);
        }
    }
}

/// The title released it; lists that still hold its copy keep it alive.
pub(crate) fn unregister(resource: usize, start: u64) {
    buffers().remove(&(start, resource));
}

/// The title buffer holding `address`, as (start, length), without making
/// its copy (diagnostics: which buffer a dropped program's root view names).
#[cfg(feature = "diagnostics")]
pub(crate) fn extent(address: u64) -> Option<(u64, u64)> {
    buffers()
        .range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .find(|(_, e)| e.end > address)
        .map(|(k, e)| (k.0, e.end - k.0))
}

/// Title memory `[at, at + len)` is about to show something else or be
/// given up: what is in place there (`crate::inplace`) is taken out of the
/// tables, so that the next ask makes a copy or opens the memory anew, and
/// goes when no list and no slot holds it any more. Returns how many.
pub(crate) fn in_place_let_go(at: u64, len: u64) -> u64 {
    let end = at.saturating_add(len);
    let mut gone: Vec<Arc<Shadow>> = Vec::new();
    {
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        let _hold = loose_made::Hold::new(loose_made::Site::InPlace);
        let keys: Vec<(u64, u64)> = map
            .range((at.saturating_sub(WINDOW), 0)..(end, 0))
            .filter(|(key, shadow)| shadow.place.is_some() && key.0 + key.1 > at)
            .map(|(key, _)| *key)
            .collect();
        if !keys.is_empty() {
            LOOSE_CHANGED.fetch_add(1, Ordering::SeqCst);
        }
        gone.extend(keys.into_iter().filter_map(|key| map.remove(&key)));
    }
    {
        // As `lookup` finds a buffer: among the 256 that start below.
        let mut map = buffers();
        for (_, entry) in map.range_mut(..(end, 0)).rev().take(256) {
            if entry.end > at && entry.shadow.as_ref().is_some_and(|s| s.place.is_some()) {
                gone.extend(entry.shadow.take());
            }
        }
    }
    let n = gone.len() as u64;
    for shadow in gone {
        crate::host::retire(shadow);
    }
    n
}

/// For the in-place census (`crate::inplace`): the title buffers (start,
/// bytes, false) and the windows outside buffers that have a copy (start,
/// bytes, true).
pub(crate) fn spans() -> Vec<(u64, u64, bool)> {
    let mut spans: Vec<(u64, u64, bool)> = buffers_read().iter().map(|(key, entry)| (key.0, entry.end - key.0, false)).collect();
    let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    spans.extend(loose.keys().map(|&(start, len)| (start, len, true)));
    spans
}

/// The copy of the innermost title buffer holding `[address, address +
/// len)`, made on first use. A `len` of 0 or 1 is an ask without a length
/// (a root view: the caller reads on to the copy's end).
pub(crate) fn find(address: u64, len: u64) -> Option<Arc<Shadow>> {
    lookup(address, len, false)
}

// From readmet3xt-lab/foxhound 0aab0c58fc, 9210cdf2f8 (port of
// SandBar-developer/VIctory-SandBar e4142045)
/// `VICTORY_STREAM_BOUND=1` (off): a root shader resource view, which gives
/// no length and through which mesh programs read their vertex streams
/// ([`find_stream`]), is taken as reaching up to the next texture in use
/// that starts within its 4 MiB cell, not to the end of the cell. The title
/// streams a model's vertices in beside its textures, one after the other:
/// in SandBar's measurement half of 8,107 stream addresses lay 85 KB or less
/// below the next texture, all of them together 692 MB against 2.8 GB of
/// whole windows. Such an ask then has a length, and its window is cut on
/// the finer grid ([`window`], 256 KiB by default on a 16 GB PC) instead of
/// the cell's tail: less to refresh and guard each frame, less card memory.
/// Pays nothing on the 4 MiB grid (`VICTORY_WINDOW_KB=4096`). The texture
/// index behind it ([`crate::texture::next_texture_after`]) is kept only
/// with the switch; a texture leaves it when the title releases it, or
/// frees, decommits, remaps or unmaps its memory.
///
/// The risk: a stream that really reaches past a texture's start (memory the
/// title reuses for vertices while the texture resource lives on, a texture
/// placed over a buffer, a change the index does not hear of) gets a window
/// that ends early, and a shader reading past it reads zeros: collapsed or
/// exploded geometry. A drive with the switch on watches characters and
/// vehicles for broken meshes. Read once.
pub(crate) fn stream_bound() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_STREAM_BOUND").is_some_and(|v| v == "1"))
}

/// Root shader resource views bound up to a texture (`VICTORY_STREAM_BOUND`)
/// and their bytes, since the start; and those left without a length.
static STREAMS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// For a line: root shader resource views bound up to the next texture,
/// their bytes, and those with no texture after them in their cell.
pub(crate) fn streams() -> [u64; 3] {
    STREAMS.each_ref().map(|n| n.load(Ordering::Relaxed))
}

/// [`find`] for a root shader resource view at `address`, which gives no
/// length: with [`stream_bound`], up to the next texture in use when one
/// starts within the ask's 4 MiB cell (64 KiB at least); else an ask
/// without a length, as before.
pub(crate) fn find_stream(address: u64) -> Option<Arc<Shadow>> {
    if !stream_bound() {
        return find(address, 1);
    }
    match stream_len(address, |a, limit| crate::texture::next_texture_after(a as usize, limit as usize).map(|n| n as u64)) {
        Some(len) => {
            let n = STREAMS[0].fetch_add(1, Ordering::Relaxed) + 1;
            STREAMS[1].fetch_add(len, Ordering::Relaxed);
            if n == 1 || n.is_multiple_of(1 << 18) {
                let [bound, bytes, open] = streams();
                tracing::info!(
                    bound,
                    mb = bytes >> 20,
                    open,
                    "stream bound: root views up to the next texture (VICTORY_STREAM_BOUND)"
                );
            }
            find(address, len)
        }
        None => {
            STREAMS[2].fetch_add(1, Ordering::Relaxed);
            find(address, 1)
        }
    }
}

/// The length [`find_stream`] takes at `address`: to the next texture
/// `next(address, limit)` finds below the end of the ask's cell, 64 KiB at
/// least and not past that end; `None` with none there.
fn stream_len(address: u64, next: impl Fn(u64, u64) -> Option<u64>) -> Option<u64> {
    let limit = (address & !(WINDOW - 1)).checked_add(WINDOW)?;
    let next = next(address, limit)?;
    Some((next - address).max(64 << 10).min(limit - address))
}

/// As [`find`], for an ask that is done with the copy when its list has
/// run (a draw's vertex and index buffers, indirect arguments): outside
/// buffer objects it takes a window that is there already and holds the
/// range ([`holder`]), and makes one of its own only if none does.
///
/// [`find`] names a window by the ask alone, which a descriptor slot needs
/// (the slot shows the window its view found when it was made, and the
/// pass that brings it up to date must find the same one). A draw needs no
/// such thing: it binds the copy it found and brings that copy up to date.
/// Named by the ask alone, every draw's range was a window of its own
/// wherever the windows are cut finer than 4 MiB: draws that bind
/// different ranges of the same memory then each copied their range, and
/// windows nothing asked for again for ten seconds were let go and made
/// (and copied) anew. Run 71, on a 256 KiB grid: 350 MB copied per frame
/// against 120 MB, 7,087 write-watch askings against 2,600, and 5,263
/// windows (4.5 GB) let go in two minutes against 393 in a whole run.
pub(crate) fn find_any(address: u64, len: u64) -> Option<Arc<Shadow>> {
    // With whole windows (the default) there is one window to a cell and
    // nothing to choose: exactly `find`.
    if !fine() {
        return find(address, len);
    }
    lookup(address, len, true)
}

/// The copy [`find`] gives for a range inside a title buffer, if it was made.
pub(crate) fn peek(address: u64, len: u64) -> Option<Arc<Shadow>> {
    if crate::pieces::holds(address, len) {
        return crate::pieces::shadow_at(address);
    }
    let end = address.checked_add(len.max(1))?;
    buffers_read().range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end).and_then(|(_, e)| e.shadow.clone())
}

/// A host copy of the title buffer at `start` (`len` bytes), not in
/// [`BUFFERS`] yet: in place if it can be, else made (in the card's memory
/// with `cards` for a big one). A copy in the card's memory has not joined
/// [`CARDED`] yet ([`card_joins`]). `map`: [`BUFFERS`] if the caller holds
/// it (`None`: it is taken here if need be).
fn make_copy(start: u64, len: u64, title_cannot_write: bool, map: Option<&BTreeMap<(u64, usize), Entry>>) -> Option<Arc<Shadow>> {
    // Rounded up so that views ending in the buffer's last 256 bytes fit.
    // Shaders write some buffers (unordered access), so not upload memory.
    let size = len.next_multiple_of(1 << 16);
    // In place, if asked for and the memory can be opened
    // (`crate::inplace::place_for`): the buffer is the title's own
    // memory. Not the big ones `cards` puts in the card's memory: those
    // are read too often to stay in the PC's.
    let big = cards() && (size >= card_limits().0 || card_all());
    // Renderer port 1 (`crate::port`, `VICTORY_PORT_CONSTANTS=1`): the
    // title's 32-bit graphics heap in place, big or not.
    if let Some(placed) = crate::port::place_for(start, len, false) {
        return Some(Arc::new(Shadow::placed(placed, start, len, false)));
    }
    // Inside a big buffer in place (`VICTORY_INPLACE_BIG`): on the same
    // pages, so that each sees what shaders write through the other.
    if let Some(placed) = crate::inplace::place_inside_big(start, len) {
        return Some(Arc::new(Shadow::placed(placed, start, len, false)));
    }
    if !big && let Some(placed) = crate::inplace::place_for(start, len, false) {
        return Some(Arc::new(Shadow::placed(placed, start, len, false)));
    }
    // A big one in place after all, if `VICTORY_INPLACE_BIG` names it
    // (`crate::inplace::place_big`), and no host copy holds its bytes.
    if big && let Some(placed) = crate::inplace::place_big(start, len, || match map {
        Some(map) => copy_over(map, start, start + len),
        None => copy_over(&buffers_read(), start, start + len),
    }) {
        return Some(Arc::new(Shadow::placed(placed, start, len, false)));
    }
    // A big one, with `cards`: shaders get a buffer in the card's own
    // memory, and the CPU's side is made beside it. The card's is asked
    // first: whether it is in the card's own memory decides what the
    // CPU's side is (`plain_sides`).
    let on_card = card_for(size);
    let Some((staging, plain, data)) = cpu_side(size, on_card.as_ref().is_some_and(|c| c.1)) else {
        // (`card_for` counted it.)
        if on_card.is_some() {
            CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
        }
        return None;
    };
    if let Some(staging) = &staging {
        crate::host::name(staging, || format!("title buffer {:#x}+{len:#x}", start));
    }
    let (buffer, card) = match (on_card, staging) {
        (Some((on_card, _)), staging) => {
            crate::host::name(&on_card, || format!("title buffer {:#x}+{len:#x} on the card", start));
            tracing::info!(
                start = format_args!("{:#x}", start),
                len,
                plain = staging.is_none(),
                "a buffer's host copy is in the card's memory"
            );
            let card = Card {
                staging,
                plain,
                before: Mutex::default(),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                next: Mutex::default(),
                touched: Default::default(),
                me: Default::default(),
                size,
                offset: 0,
            };
            (on_card, Some(card))
        }
        (None, Some(staging)) => (staging, None),
        // (`cpu_side` makes plain memory only beside a card side.)
        (None, None) => return None,
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    if len >= 16 << 20 {
        tracing::info!(
            start = format_args!("{:#x}", start),
            len,
            "large buffer copied to the host"
        );
    } else {
        tracing::debug!(
            start = format_args!("{:#x}", start),
            len,
            "buffer copied to the host"
        );
    }
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.card = card;
    shadow.title_cannot_write = title_cannot_write;
    Some(Arc::new(shadow))
}

/// Whether a buffer's host copy is made outside [`BUFFERS`]' write lock
/// (`VICTORY_COPY_MADE_UNLOCKED=1`; off by default). From
/// ReTerryDavis/ReVIctory 3e5cb1d44: making the buffer (and waiting for
/// its residency) under the lock stood every recording thread that reads
/// the map waiting, 7.5 ms a frame there (0.5 to 2.2 ms at a time). Two
/// threads that ask for the same new copy at once may then both make one:
/// the first to put it in the map wins, the other's is let go.
fn copy_made_unlocked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_COPY_MADE_UNLOCKED"))
}

fn lookup(address: u64, len: u64, any: bool) -> Option<Arc<Shadow>> {
    let found = lookup_inner(address, len, any);
    if let Some(shadow) = &found
        && copy_idle_on()
    {
        shadow.note_used();
    }
    found
}

fn lookup_inner(address: u64, len: u64, any: bool) -> Option<Arc<Shadow>> {
    // A piece's address (`VICTORY_PIECES`): the piece's own copy, never a window or a copy of
    // title memory.
    if crate::pieces::holds(address, len) {
        return crate::pieces::shadow_at(address);
    }
    let quick = quick_find();
    if quick && let Some(shadow) = found(address, len) {
        return Some(shadow);
    }
    let end = address.checked_add(len.max(1))?;
    let (key, entry_end, title_cannot_write) = {
        let map = buffers_read();
        match map.range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end) {
            // The copy is made already (nearly always).
            Some((_, Entry { shadow: Some(shadow), .. })) => {
                if quick {
                    // (Nobody changes the map while this lock is held.)
                    remember(address, len, BUFFERS_CHANGED.load(Ordering::SeqCst), shadow);
                }
                return Some(shadow.clone());
            }
            Some((key, entry)) if copy_made_unlocked() => (*key, entry.end, entry.title_cannot_write),
            Some(_) => ((0, 0), 0, false),
            None => {
                drop(map);
                return loose(address, end, len <= 1, any);
            }
        }
    };
    if copy_made_unlocked() && entry_end != 0 {
        // From ReTerryDavis/ReVIctory 3e5cb1d44: made outside the lock.
        let made = make_copy(key.0, entry_end - key.0, title_cannot_write, None)?;
        let lost = {
            let mut map = buffers();
            let Some(entry) = map.get_mut(&key) else {
                drop(map);
                drop(made);
                return loose(address, end, len <= 1, any);
            };
            match &entry.shadow {
                // Another thread was first: its copy is the one.
                Some(first) => Some((first.clone(), made)),
                None => {
                    if made.card.is_some() {
                        card_joins(&made);
                    }
                    idle_made_again(entry, &made);
                    entry.shadow = Some(made.clone());
                    return Some(made);
                }
            }
        };
        // (Let go outside the lock.)
        return lost.map(|(first, _made)| first);
    }
    let mut map = buffers();
    let key = map
        .range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .find(|(_, e)| e.end >= end)
        .map(|(k, _)| *k);
    let Some(key) = key else {
        drop(map);
        return loose(address, end, len <= 1, any);
    };
    let (made, entry_end, title_cannot_write) = map.get(&key).map(|e| (e.shadow.is_some(), e.end, e.title_cannot_write))?;
    if !made {
        let shadow = make_copy(key.0, entry_end - key.0, title_cannot_write, Some(&map))?;
        if shadow.card.is_some() {
            card_joins(&shadow);
        }
        let entry = map.get_mut(&key)?;
        idle_made_again(entry, &shadow);
        entry.shadow = Some(shadow);
    }
    map.get(&key)?.shadow.clone()
}

/// For a big buffer put in place (`crate::inplace::place_big`): which kind
/// of host copy, other than title memory in place, already holds some of
/// `[start, end)`, if one does: other title buffers' copies (`map`, which
/// is [`BUFFERS`]), windows ([`LOOSE`]) and views' own ([`EXACT`]).
fn copy_over(map: &BTreeMap<(u64, usize), Entry>, start: u64, end: u64) -> Option<&'static str> {
    let copy = |s: &Arc<Shadow>| s.place.is_none();
    // Every buffer starting inside, and 256 starting below that may reach in.
    let inside = map.range((start, 0)..(end, 0));
    let below = map.range(..(start, 0)).rev().take(256);
    if inside.chain(below).any(|(_, e)| e.end > start && e.shadow.as_ref().is_some_and(copy)) {
        return Some("a title buffer's copy");
    }
    {
        let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        if loose.range((start.saturating_sub(WINDOW), 0)..(end, 0)).any(|(key, s)| key.0 + key.1 > start && copy(s)) {
            return Some("a window's copy");
        }
    }
    let exact = crate::lockstat::read(crate::lockstat::L::Exact, &EXACT);
    // (`exact` copies at most 64 MiB.)
    if exact.1.range((start.saturating_sub(64 << 20), 0)..(end, 0)).any(|(key, _)| key.0 + key.1 > start) {
        return Some("a view's own copy");
    }
    None
}

/// For `crate::port::wrote_shared`: the host copies (not title memory in
/// place) that hold some of `[start, end)`, as their `[start, end)` and
/// kind (`crate::port::HELD_BUFFER`...): title buffers' copies, windows',
/// views' own ([`EXACT`]), and copies in the card's memory ([`CARDED`],
/// which has the copies by address too; those of buffers and windows come
/// twice, the second time as copies on the card).
pub(crate) fn copies_in(start: u64, end: u64) -> Vec<(u64, u64, usize)> {
    use crate::port::{HELD_BUFFER, HELD_CARD, HELD_VIEW, HELD_WINDOW};
    let mut out: Vec<(u64, u64, usize)> = Vec::new();
    let copy = |s: &Arc<Shadow>| s.place.is_none();
    {
        let map = buffers_read();
        // Every buffer starting inside, and 256 starting below that may reach in.
        let inside = map.range((start, 0)..(end, 0));
        let below = map.range(..(start, 0)).rev().take(256);
        for (key, e) in inside.chain(below) {
            if e.end > start && e.shadow.as_ref().is_some_and(copy) {
                out.push((key.0, e.end, HELD_BUFFER));
            }
        }
    }
    {
        let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        for (key, s) in loose.range((start.saturating_sub(WINDOW), 0)..(end, 0)) {
            if key.0 + key.1 > start && copy(s) {
                out.push((key.0, key.0 + key.1, HELD_WINDOW));
            }
        }
    }
    {
        let exact = crate::lockstat::read(crate::lockstat::L::Exact, &EXACT);
        // (`exact` copies at most 64 MiB.)
        for (key, _) in exact.1.range((start.saturating_sub(64 << 20), 0)..(end, 0)) {
            if key.0 + key.1 > start {
                out.push((key.0, key.0 + key.1, HELD_VIEW));
            }
        }
    }
    {
        let carded = CARDED.lock().unwrap_or_else(|e| e.into_inner());
        for (from, to, me) in carded.iter() {
            if (*from as u64) < end && start < *to as u64 && me.strong_count() > 0 {
                out.push((*from as u64, *to as u64, HELD_CARD));
            }
        }
    }
    out
}

/// For `crate::port::wrote_shared`: the copies of title buffers over
/// `[start, end)` that nothing holds (no list, no slot shows their buffer)
/// and whose whole buffer `could_share` says could be placed now
/// (`crate::port::could_share`) are let go: the next ask places the buffer
/// in a hot region's heap instead. Returns how many.
pub(crate) fn let_go_idle_copies(start: u64, end: u64, could_share: impl Fn(u64, u64) -> bool) -> u64 {
    let idle = |s: &Arc<Shadow>| s.place.is_none() && Arc::strong_count(s) == 1 && crate::host::references(&s.buffer) == 1;
    let found: Vec<(u64, usize, u64)> = {
        let map = buffers_read();
        let inside = map.range((start, 0)..(end, 0));
        let below = map.range(..(start, 0)).rev().take(256);
        inside.chain(below).filter(|(_, e)| e.end > start && e.shadow.as_ref().is_some_and(idle)).map(|(key, e)| (key.0, key.1, e.end)).collect()
    };
    let found: Vec<(u64, usize)> = found.into_iter().filter(|&(at, _, stop)| could_share(at, stop - at)).map(|(at, resource, _)| (at, resource)).collect();
    if found.is_empty() {
        return 0;
    }
    let mut gone: Vec<Arc<Shadow>> = Vec::new();
    {
        // (Taking it tells whoever remembers an answer that it is of before.)
        let mut map = buffers();
        for key in found {
            if let Some(entry) = map.get_mut(&key)
                && entry.shadow.as_ref().is_some_and(idle)
            {
                gone.extend(entry.shadow.take());
            }
        }
    }
    let n = gone.len() as u64;
    for shadow in gone {
        crate::host::retire(shadow);
    }
    n
}

/// Titles also use memory outside any buffer object as GPU memory (
/// the title's interface vertices, from its own allocator). Such memory
/// gets copies of the aligned windows it touches.
/// A window nothing names any more is let go ([`let_go_idle`]).
/// shortcut: a window is 4 MiB however little of it is read (the memory
/// line says how much was ever asked for, and how much was ever copied);
/// [`window`] cuts the windows of asks that give a length on a finer grid.
const WINDOW: u64 = 4 << 20;

/// The grid the windows of asks with a length are cut on, in bytes:
/// [`LARGE_HOST_WINDOW`] or [`SMALL_HOST_WINDOW`] unless `VICTORY_WINDOW_KB`
/// names a power of two from 64 to 4096.
/// A window is the PC's memory, all of it, however little of it is read:
/// 803 windows held 3.3 GB in run 60's gameplay, and all that was ever
/// asked for in them lay within 1.6 GB. On a grid of 1 MiB or 256 KiB a
/// window ends nearer to what is read. An ask without a length keeps the
/// 4 MiB grid whatever is set: a root view reads from its address to its
/// window's end, and mesh streams bound that way reach megabytes.
/// Unset, the grid is [`LARGE_HOST_WINDOW`], or [`SMALL_HOST_WINDOW`] on a PC
/// with 20 GiB of RAM or less ([`crate::residency::small_host_ram`]): Windows lets a card
/// share at most half the RAM there, and windows are most of what it shares.
/// Upstream on a 16 GB laptop (RTX 3070 Laptop 8 GB, 2026-11-29) the intro's
/// flashback ran that shared memory out on the 4 MiB grid (host command lists
/// failed with `0x8007000E` at 500-560 s) and got through the whole intro on
/// 256 KiB with no other switch (windows held 2.2-3.9 GB against 3.6-6.0 GB
/// on 4 MiB). The same memory asked for with different ranges can then lie
/// in more than one window, which costs less than the cells nothing reads.
/// (`Play-VIctory.cmd` sets 1024 on such PCs, which still decides.)
/// `VICTORY_WINDOW_KB=4096` gives the old 4 MiB grid.
// From ScarlettPort 3c0553e737 (letstalkaboutdune, #842).
fn window() -> u64 {
    static GRID: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *GRID.get_or_init(|| {
        let kb = std::env::var("VICTORY_WINDOW_KB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        let small = crate::residency::small_host_ram();
        let grid = grid_or(kb, default_grid(small));
        tracing::info!(window_kb = grid >> 10, asked = kb.is_some(), small_host = small, "window grid for asks with a length");
        grid
    })
}

/// The grid of [`window`] on a PC with 20 GiB of RAM or less.
const SMALL_HOST_WINDOW: u64 = 256 << 10;

/// The grid of [`window`] on a PC with more RAM (4 MiB before). With tails
/// ([`tails`]) the windows of a 6-minute run held 1.86 GB against 3.04 GB on
/// the 4 MiB grid, the process's private bytes 17.8 GB against 20.1 GB, at
/// the same frame rate (bymsec/victory-rx580 9061cbc, runs simo33/simo32).
// From bymsec/victory-rx580 9061cbc.
const LARGE_HOST_WINDOW: u64 = 512 << 10;

/// The grid [`window`] takes when `VICTORY_WINDOW_KB` is not set.
fn default_grid(small_host: bool) -> u64 {
    if small_host { SMALL_HOST_WINDOW } else { LARGE_HOST_WINDOW }
}

/// [`grid`] of a setting, or `default` when there is none: a setting that is
/// set (even one [`grid`] does not take) decides as before.
fn grid_or(kb: Option<u64>, default: u64) -> u64 {
    match kb {
        None => default,
        set => grid(set),
    }
}

/// The window grid in bytes for a setting in KiB: a power of two from
/// 64 KiB to 4 MiB, 4 MiB for anything else.
fn grid(kb: Option<u64>) -> u64 {
    match kb {
        Some(kb) if kb.is_power_of_two() && (64..=4096).contains(&kb) => kb << 10,
        _ => WINDOW,
    }
}

/// The window (start, bytes) of title memory for an ask of `[address,
/// end)` on a grid of `grid` bytes.
fn window_of(address: u64, end: u64, grid: u64) -> (u64, u64) {
    let start = address & !(grid - 1);
    (start, end.next_multiple_of(grid) - start)
}

/// Whether the window of an ask without a length begins at the ask instead
/// of at the 4 MiB line below it. Such an ask (a root view) reads from its
/// address to the end of its 4 MiB cell; what lies below the lowest
/// address ever asked for in the cell is memory the host zeroed and nothing
/// reads (513 of run 65's 782 windows were asked for that way, 2,052 MB;
/// of all windows' 3,236 MB, 1,988 MB were ever copied). With this on, the
/// window is the cell's tail from the ask's step on ([`TAIL_STEP`]); an ask
/// lower in the cell later makes a longer tail, which every ask from then
/// on takes, and the shorter one goes when nothing holds it any more.
/// shortcut: on unless `VICTORY_WINDOW_TAILS=0` (off before; on by default
/// since the default grid is finer than 4 MiB on every host, from
/// bymsec/victory-rx580 9061cbc). A longer tail is another
/// host buffer than the shorter one: what was bound to the shorter stays
/// right only because every list brings up to date the copy it bound
/// (`draw.rs` keeps a root view's copy with its slot). It pays only
/// together with `VICTORY_WINDOW_KB` below 4096: on the 4 MiB grid an ask
/// with a length in the same cell makes the whole cell's window, and the
/// tail is that.
fn tails() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOW_TAILS").is_none_or(|v| v != "0"))
}

/// Tails begin on multiples of this. A longer tail is a new host buffer,
/// filled from title memory from its first byte to its last: begun on the
/// 64 KiB page of each ask, a cell whose asks came from the top down made
/// up to 63 of them, one after the other (part of run 71's copies). On
/// this step it is 15 at most, and a tail holds up to 192 KiB it did not
/// need.
const TAIL_STEP: u64 = 256 << 10;

/// The window (start, bytes) a tail ask at `address` makes: from the ask's
/// step ([`TAIL_STEP`]) to the end of its 4 MiB cell.
fn tail_of(address: u64, end: u64) -> (u64, u64) {
    let (cell, len) = window_of(address, end, WINDOW);
    let start = address & !(TAIL_STEP - 1);
    (start, cell + len - start)
}

/// Of `windows` (start, bytes), the one an ask of `[address, end)` that
/// may take any window takes ([`find_any`]): the longest that holds the
/// whole range.
fn holder(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    windows
        .filter(|&(start, bytes)| start <= address && start + bytes >= end)
        .max_by_key(|&(start, bytes)| (bytes, std::cmp::Reverse(start)))
}

/// Whether windows may be smaller than their 4 MiB cell (a finer grid, or
/// tails): only then is there more than one window to choose from.
fn fine() -> bool {
    tails() || window() < WINDOW
}

/// For the memory line: the bytes of title memory the windows alive lie
/// over (each byte once), beside the windows' own bytes in
/// [`memory`]: the difference is memory that is in more than one window,
/// which is copied once for each.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_cover() -> u64 {
    let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    cover(loose.keys().copied())
}

/// For the RAM census line (`resource::card_census`): the bytes alive of
/// plain CPU sides ([`PLAIN_BYTES`]) and of title memory the host copies
/// alive copy ([`LIVE`]).
pub(crate) fn ram_census() -> [u64; 2] {
    [PLAIN_BYTES.load(Ordering::Relaxed), LIVE[1].load(Ordering::Relaxed)]
}

/// For the card census line (`resource::card_census`, every build): the
/// bytes alive of title buffers' card sides; of their "before" twins; of
/// windows' card sides; of windows in card memory the CPU maps; of the
/// by-address (BVH) arenas on the card; then the windows alive (each copy
/// once), their bytes, and the bytes of title memory they lie over (each
/// byte once: the rest is memory copied once for each window it is in).
pub(crate) fn card_census() -> [u64; 8] {
    let (windows, window_bytes, covered) = {
        let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        let mut seen = std::collections::HashSet::new();
        let bytes: u64 = loose.values().filter(|s| seen.insert(Arc::as_ptr(s) as usize)).map(|s| s.len).sum();
        (seen.len() as u64, bytes, cover(loose.keys().copied()))
    };
    [
        CARD_BYTES[0].load(Ordering::Relaxed),
        CARD_BYTES[1].load(Ordering::Relaxed),
        WINDOW_CARD_BYTES.load(Ordering::Relaxed),
        WINDOW_MAPPED_BYTES.load(Ordering::Relaxed),
        BY_ADDRESS_CARD_BYTES.load(Ordering::Relaxed),
        windows,
        window_bytes,
        covered,
    ]
}

/// The bytes `windows` (start, bytes; in order of start) lie over, each
/// byte once.
fn cover(windows: impl Iterator<Item = (u64, u64)>) -> u64 {
    let (mut covered, mut reached) = (0, 0);
    for (start, bytes) in windows {
        let end = start + bytes;
        if end > reached {
            covered += end - start.max(reached);
            reached = end;
        }
    }
    covered
}

/// Of `windows` (start, bytes; in order), the longest tail a tail ask at
/// `address` can take: the first that begins in the ask's cell at or below
/// the ask's page and ends where the cell ends.
fn longest_tail(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    let (cell, len) = window_of(address, end, WINDOW);
    let step = address & !(TAIL_STEP - 1);
    windows
        .filter(|&(start, bytes)| start >= cell && start <= step && start + bytes == cell + len)
        .min()
}

/// Every host copy made so far that holds all of `[address, address + len)`:
/// the title buffers' (innermost first), the copies of views' own bytes
/// ([`exact`]) and the windows outside buffers. A host build of a
/// ray-tracing structure (`crate::dxr`) must read the copy shaders wrote
/// the vertices into: another copy of the same bytes does not see what a
/// submission's shaders wrote until it has run.
pub(crate) fn copies_over(address: u64, len: u64) -> Vec<Arc<Shadow>> {
    if crate::pieces::holds(address, len) {
        return crate::pieces::shadow_at(address).into_iter().collect();
    }
    let Some(end) = address.checked_add(len.max(1)) else { return Vec::new() };
    let mut out: Vec<Arc<Shadow>> = buffers_read()
        .range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .filter(|(_, e)| e.end >= end)
        .filter_map(|(_, e)| e.shadow.clone())
        .collect();
    {
        let exact = crate::lockstat::read(crate::lockstat::L::Exact, &EXACT);
        let held = exact.1.range(..=(address, u64::MAX)).rev().take(64);
        out.extend(held.filter(|&(&(start, bytes), _)| start + bytes >= end).map(|(_, (shadow, _))| shadow.clone()));
    }
    let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    let held = loose.range(..=(address, u64::MAX)).rev().take(64);
    out.extend(held.filter(|&(&(start, bytes), _)| start + bytes >= end).map(|(_, shadow)| shadow.clone()));
    out
}

/// Whether `[address, address + len)` lies in one title buffer.
pub(crate) fn in_buffer(address: u64, len: u64) -> Option<(u64, u64)> {
    if crate::pieces::holds(address, len) {
        return crate::pieces::shadow_at(address).map(|s| s.span());
    }
    let end = address.checked_add(len)?;
    let map = buffers_read();
    let found = map.range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end);
    found.map(|(k, e)| (k.0, e.end - k.0))
}

/// Whether a title buffer of at most `most` bytes lies in `[address, address
/// + len)`, all of it or in part.
pub(crate) fn small_buffer_in(address: u64, len: u64, most: u64) -> bool {
    let map = buffers_read();
    map.range((address.saturating_sub(most), 0)..(address + len, 0))
        .any(|(key, entry)| entry.end > address && entry.end - key.0 <= most)
}

/// For [`by_address`]: at most so much on the card's own memory (4 GiB unless
/// `VICTORY_MEMORY_CARD_MB` says otherwise), and while it has room; past that
/// the side shaders see is in the PC's memory. `len` more counted, if there
/// is room for it: the count, to give it back if the memory is not made.
/// (Shared with [`by_address_in`], From ReTerryDavis/ReVIctory 925ac0a32.)
/// `VICTORY_MEMORY_CARD_LIVE` (on unless `0`): [`by_address_budget`]'s bound
/// on the card (`VICTORY_MEMORY_CARD_MB`) counts the copies alive, given back
/// when one goes; `0`: every byte ever put there, as before (from the 65th
/// 64 MiB arena of a run every arena then went to the PC's memory with the
/// card nearly empty). From AnyXboxX (KainanP) d13ab9a9d.
fn by_address_live() -> bool {
    crate::toggled!("VICTORY_MEMORY_CARD_LIVE")
}

fn by_address_budget(host: &crate::host::Host, len: u64) -> Option<&'static AtomicU64> {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    static USED: AtomicU64 = AtomicU64::new(0);
    let most = *MOST.get_or_init(|| {
        let mb = std::env::var("VICTORY_MEMORY_CARD_MB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        mb.unwrap_or(4096) << 20
    });
    // The live bytes, given back when a copy goes (`Drop for Shadow`), or
    // every byte ever taken ([`by_address_live`]).
    let counter: &'static AtomicU64 = if by_address_live() { &BY_ADDRESS_CARD_BYTES } else { &USED };
    let room = host.video_memory().is_none_or(|[budget, used, ..]| used + len < budget / 100 * 97);
    if room && counter.fetch_add(len, Ordering::Relaxed) + len <= most {
        Some(counter)
    } else {
        if room {
            counter.fetch_sub(len, Ordering::Relaxed);
        }
        None
    }
}

/// [`by_address`] on the card in `[offset, offset + len)` of the reserved
/// buffer `reserved` (a chunk of a pool of [`crate::memory`]'s arenas):
/// memory mapped there for it, so all the pool's arenas are one view and one
/// slot of the heap, and a wave's lanes that read nodes in several arenas
/// take one view, not a descriptor waterfall over several. With the copy, the
/// heap behind it (kept as long as the copy). None past the card's budget or
/// where the memory could not be mapped: [`by_address`] then.
/// From ReTerryDavis/ReVIctory 925ac0a32.
pub(crate) fn by_address_in(
    start: u64,
    len: u64,
    reserved: &ID3D12Resource,
    offset: u64,
) -> Option<(Arc<Shadow>, windows::Win32::Graphics::Direct3D12::ID3D12Heap)> {
    let host = host()?;
    if !cards() || !host.card_ready() {
        return None;
    }
    let used = by_address_budget(host, len)?;
    let made = host
        .map_buffer_tiles(reserved, offset, len)
        .and_then(|heap| cpu_side(len, true).map(|side| (heap, side)));
    let Some((heap, (staging, plain, data))) = made else {
        used.fetch_sub(len, Ordering::Relaxed);
        return None;
    };
    if !by_address_live() {
        BY_ADDRESS_CARD_BYTES.fetch_add(len, Ordering::Relaxed);
    }
    if let Some(staging) = &staging {
        crate::host::name(staging, || format!("title memory {start:#x}+{len:#x} by address in a pool, the CPU's side"));
    }
    // (Counted down with the windows' on the card when it goes.)
    WINDOW_CARD_BYTES.fetch_add(len, Ordering::Relaxed);
    // SAFETY: a live buffer; the offset is inside it.
    let gpu = unsafe { reserved.GetGPUVirtualAddress() } + offset;
    let mut shadow = Shadow::new(reserved.clone(), data, gpu, start, len);
    shadow.window = true;
    shadow.by_address_card = true;
    shadow.changes_only.store(true, Ordering::Relaxed);
    shadow.card = Some(Card {
        staging,
        plain,
        before: Mutex::default(),
        dirty: Mutex::default(),
        sent: Mutex::default(),
        next: Mutex::default(),
        touched: Default::default(),
        me: Default::default(),
        size: len,
        offset,
    });
    let shadow = Arc::new(shadow);
    card_joins(&shadow);
    Some((shadow, heap))
}

/// A copy of the memory `[start, start + len)` (an arena of
/// [`crate::memory`]'s, its directory, title memory around a small buffer)
/// for the programs that find memory by address, on the card: the structures
/// rays are traced through, read with every step of every ray.
///
/// What shaders write there by address is not brought back, so the copy is
/// the only place that has it. The CPU's side holds the bytes as they were
/// last taken, and only dwords that changed since go up.
pub(crate) fn by_address(start: u64, len: u64) -> Option<Arc<Shadow>> {
    if crate::pieces::holds(start, len) {
        return crate::pieces::shadow_at(start);
    }
    let host = host()?;
    if !cards() || !host.card_ready() {
        return None;
    }
    let on_card = by_address_budget(host, len).and_then(|used| {
        host.uav_buffer(len).or_else(|| {
            used.fetch_sub(len, Ordering::Relaxed);
            None
        })
    });
    let by_address_card = on_card.is_some();
    // The CPU's side: with `plain_sides`, plain memory whether the side
    // shaders see is on the card or in the PC's memory (`crate::host::send`
    // takes what goes up out of it either way), so a copy past the card's
    // room is one buffer in memory shared with the card, not two.
    let Some((staging, plain, data)) = cpu_side(len, true) else {
        // (The room taken is given back: no copy holds it.)
        if by_address_card && by_address_live() {
            BY_ADDRESS_CARD_BYTES.fetch_sub(len, Ordering::Relaxed);
        }
        return None;
    };
    let buffer = match on_card {
        Some(buffer) => {
            if !by_address_live() {
                BY_ADDRESS_CARD_BYTES.fetch_add(len, Ordering::Relaxed);
            }
            buffer
        }
        None => host.shared_buffer(len)?.0,
    };
    if let Some(staging) = &staging {
        crate::host::name(staging, || format!("title memory {start:#x}+{len:#x} by address, the CPU's side"));
    }
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x} by address"));
    // (Counted down with the windows' on the card when it goes.)
    WINDOW_CARD_BYTES.fetch_add(len, Ordering::Relaxed);
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = true;
    shadow.by_address_card = by_address_card;
    shadow.changes_only.store(true, Ordering::Relaxed);
    shadow.card = Some(Card {
        staging,
        plain,
        before: Mutex::default(),
        dirty: Mutex::default(),
        sent: Mutex::default(),
        next: Mutex::default(),
        touched: Default::default(),
        me: Default::default(),
        size: len,
        offset: 0,
    });
    let shadow = Arc::new(shadow);
    card_joins(&shadow);
    Some(shadow)
}

/// Copies of title memory outside buffers, by (start, length) (read as
/// [`BUFFERS`] is: `VICTORY_SHADOW_SHARDED`).
static LOOSE: crate::read_mostly::ReadMostly<BTreeMap<(u64, u64), Arc<Shadow>>> =
    crate::read_mostly::ReadMostly::new(BTreeMap::new(), crate::read_mostly::shadow_sharded, 1);

/// How often [`LOOSE`] was taken to be changed (a window made, grown or let
/// go), as [`changes`] counts [`BUFFERS`]' (`VICTORY_LIST_VIEWS_FRAME`).
static LOOSE_CHANGED: AtomicU64 = AtomicU64::new(1);

/// See [`LOOSE_CHANGED`].
pub(crate) fn loose_changes() -> u64 {
    LOOSE_CHANGED.load(Ordering::SeqCst)
}

fn loose(address: u64, end: u64, unsized_ask: bool, any: bool) -> Option<Arc<Shadow>> {
    let (cell, _) = window_of(address, end, WINDOW);
    let named = window_of(address, end, if unsized_ask { WINDOW } else { window() });
    // Under the lock, with the handing out: see `let_go_idle`.
    let note = |shadow: &Shadow| {
        // (Read first: the lines are shared by all recording threads.)
        let now = crate::host::moment();
        if shadow.used.load(Ordering::Relaxed) != now {
            shadow.used.store(now, Ordering::Relaxed);
        }
        if shadow.asked[0].load(Ordering::Relaxed) > address {
            shadow.asked[0].fetch_min(address, Ordering::Relaxed);
        }
        if shadow.asked[1].load(Ordering::Relaxed) < end {
            shadow.asked[1].fetch_max(end, Ordering::Relaxed);
        }
        if unsized_ask {
            shadow.unsized_asks.fetch_add(1, Ordering::Relaxed);
        }
    };
    // The window that serves the ask, by what `map` holds (the same choice
    // under the shared lock and under the writer's).
    let pick = |map: &BTreeMap<(u64, u64), Arc<Shadow>>| {
        if unsized_ask && tails() {
            let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
            longest_tail(there, address, end).unwrap_or_else(|| tail_of(address, end))
        } else if any && fine() && !unsized_ask {
            let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
            holder(there, address, end).unwrap_or(named)
        } else {
            named
        }
    };
    // The window is there already (nearly always): readers share the lock.
    // With tails or a finer grid this was the writer's lock for every ask,
    // and the recording threads took turns at it (timeline run 2026-11-26
    // 21:5x: 107 ms of waits a recording at this lock, inside the indirect
    // draws' preparing, the slowest frames 70-180 ms).
    loop {
        {
            let map = crate::lockstat::read_mostly(crate::lockstat::L::Loose, &LOOSE);
            if let Some(shadow) = map.get(&pick(&map)) {
                note(shadow);
                return Some(shadow.clone());
            }
        }
        let mut map = crate::lockstat::write_mostly(crate::lockstat::L::Loose, &LOOSE);
        // (Timed with `VICTORY_LOCK_STATS`; dropped before `map`.)
        let hold = loose_made::Hold::new(loose_made::Site::Made);
        let (start, len) = if unsized_ask && tails() {
            let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
            longest_tail(there, address, end).unwrap_or_else(|| tail_of(address, end))
        } else if any && fine() && !unsized_ask {
            // The windows that begin in the ask's cell at or below the ask (one
            // that begins in a cell below and reaches this far is passed over:
            // the ask then makes its own).
            let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
            holder(there, address, end).unwrap_or(named)
        } else {
            named
        };
        if let Some(shadow) = map.get(&(start, len)) {
            note(shadow);
            return Some(shadow.clone());
        }
        // In place, if asked for and the window's memory can be opened: the
        // window is the title's own memory, with nothing to copy.
        if let Some(placed) = crate::port::place_for(start, len, true).or_else(|| crate::inplace::place_for(start, len, true)) {
            let shadow = Arc::new(Shadow::placed(placed, start, len, true));
            note(&shadow);
            LOOSE_CHANGED.fetch_add(1, Ordering::SeqCst);
            map.insert((start, len), shadow.clone());
            return Some(shadow);
        }
        // Beside the lock (`VICTORY_LOOSE_MADE_ASIDE`): the key claimed, the
        // window made without the lock, then put in under it.
        if loose_made::on() {
            let claim = match loose_made::claim((start, len), address, end) {
                Ok(claim) => claim,
                Err(other) => {
                    drop(hold);
                    drop(map);
                    loose_made::wait_for(other);
                    continue;
                }
            };
            drop(hold);
            drop(map);
            let began = std::time::Instant::now();
            let made = loose_made::make(start, len);
            loose_made::made(began.elapsed().as_nanos() as u64, true, made.is_some());
            // (None: the claim is let go, a waiter tries in its turn.)
            let made = made?;
            let mut map = crate::lockstat::write_mostly(crate::lockstat::L::Loose, &LOOSE);
            let hold = loose_made::Hold::new(loose_made::Site::Made);
            if let Some(shadow) = map.get(&(start, len)) {
                note(shadow);
                let first = shadow.clone();
                drop((claim, hold, map));
                loose_made::unwanted(made);
                return Some(first);
            }
            note(&made);
            LOOSE_CHANGED.fetch_add(1, Ordering::SeqCst);
            map.insert((start, len), made.clone());
            // (Let go under the lock: a waiter finds the window put in.)
            drop(claim);
            drop(hold);
            return Some(made);
        }
        let began = std::time::Instant::now();
        let made = loose_made::make(start, len);
        loose_made::made(began.elapsed().as_nanos() as u64, false, made.is_some());
        let shadow = made?;
        note(&shadow);
        LOOSE_CHANGED.fetch_add(1, Ordering::SeqCst);
        map.insert((start, len), shadow.clone());
        return Some(shadow);
    }
}

/// Copies of single buffer views' own bytes ([`exact`]), by (start,
/// bytes), each with the asking that last took it; and the askings so far.
#[allow(clippy::type_complexity)]
/// (The asking count, and per copy the count when it was asked for last;
/// atomic so that a copy found is handed out under the readers' lock with
/// `VICTORY_LOCKS_LIGHT=1`, [`exact`].)
static EXACT: RwLock<(AtomicU64, BTreeMap<(u64, u64), (Arc<Shadow>, AtomicU64)>)> = RwLock::new((AtomicU64::new(0), BTreeMap::new()));

/// Lets go of copies of single views' bytes ([`exact`]) that no list and no
/// slot holds and nothing asked for in 60 s (10 s under memory pressure),
/// from the sweep (`VICTORY_EXACT_TRIM`; unset: on with 20 GiB of RAM or
/// less). [`exact`] looks for idle ones only when it makes a copy and has
/// 256: once the views stop changing, up to 256 copies of up to 64 MiB each
/// stayed in the memory shared with the card for good.
// From vix0e0e/VIctory-LITE be4eeeb88
pub(crate) fn trim_exact_idle() {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| crate::residency::on_small_host("VICTORY_EXACT_TRIM")) {
        return;
    }
    let idle_ms = if crate::residency::pressured() { 10_000 } else { 60_000 };
    let gone: Vec<Arc<Shadow>> = {
        let Ok(mut guard) = EXACT.try_write() else { return };
        let map = &mut guard.1;
        let keys: Vec<(u64, u64)> = map
            .iter()
            .filter(|(_, (shadow, _))| {
                Arc::strong_count(shadow) == 1
                    && crate::host::long_ago(shadow.used.load(Ordering::Relaxed), idle_ms, 4)
                    && crate::host::references(&shadow.buffer) == 1
            })
            .map(|(&key, _)| key)
            .collect();
        keys.into_iter().filter_map(|key| map.remove(&key).map(|(shadow, _)| shadow)).collect()
    };
    for shadow in gone {
        crate::host::retire(shadow);
    }
}

/// Since the last frame line: askings for such copies, and copies made.
static EXACT_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A copy of the title memory `[address, address + len)` that starts at
/// `address` itself: for a buffer view whose bytes do not start on an
/// element of the copy its buffer has (`descriptor/host.rs` `view_home`).
/// A host view counts its first element from its buffer's start; a console
/// view starts at any address, and the title places views at ring
/// positions inside its big GPU heap. Such a view was refused and its slot
/// read zeros ("buffer view not on an element of its host copy", in every
/// run; upstream VIctory 86a5ed6 found its meshlet culling constants and
/// colour-bake parameter blocks among them and gives each a copy of its
/// own bytes, as here).
///
/// The copy is brought up to date and written back like any other (a list
/// refreshes the copy its view's slot shows, `buffer_copy`). Kept by
/// (start, bytes) for as long as a list or a slot holds it; of the others,
/// those not asked for lately go once there are many (ring positions
/// change every frame).
pub(crate) fn exact(address: u64, len: u64) -> Option<Arc<Shadow>> {
    if crate::pieces::holds(address, len) {
        return crate::pieces::shadow_at(address);
    }
    /// Copies kept before the idle ones are looked for, and the askings an
    /// idle one stays for.
    const MANY: usize = 256;
    const LATELY: u64 = 512;
    /// The largest, and no view the title made on purpose: off its dwords.
    const MOST: u64 = 64 << 20;
    if len == 0 || len > MOST || !address.is_multiple_of(4) {
        return None;
    }
    EXACT_STATS[0].fetch_add(1, Ordering::Relaxed);
    // A copy there already: under the readers' lock with
    // `VICTORY_LOCKS_LIGHT=1` (the asking count and its mark are atomic; the
    // trims below and in `trim_exact_idle` take the writer's lock, so none
    // is let go while it is handed out).
    let found = |tick: &AtomicU64, map: &BTreeMap<(u64, u64), (Arc<Shadow>, AtomicU64)>| {
        let (shadow, used) = map.get(&(address, len))?;
        used.store(tick.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
        shadow.used.store(crate::host::moment(), Ordering::Relaxed);
        Some(shadow.clone())
    };
    if crate::lockstat::light() {
        let guard = crate::lockstat::read(crate::lockstat::L::Exact, &EXACT);
        if let Some(shadow) = found(&guard.0, &guard.1) {
            return Some(shadow);
        }
    }
    let mut guard = crate::lockstat::write(crate::lockstat::L::Exact, &EXACT);
    let (tick, map) = &mut *guard;
    if let Some(shadow) = found(tick, map) {
        return Some(shadow);
    }
    let now = tick.fetch_add(1, Ordering::Relaxed) + 1;
    if map.len() >= MANY {
        // Held by the map alone (no list), its buffer by the copy alone (no
        // slot shows it), and not asked for lately.
        map.retain(|_, (shadow, used)| {
            Arc::strong_count(shadow) > 1 || crate::host::references(&shadow.buffer) > 1 || exact_recent(*used.get_mut(), now, LATELY)
        });
    }
    let (buffer, data) = host()?.shared_buffer(len.next_multiple_of(256))?;
    crate::wset::side_pending(data, crate::wset::small_kind(len.next_multiple_of(256)));
    crate::host::name(&buffer, || format!("title view {address:#x}+{len:#x}"));
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let shadow = Arc::new(Shadow::new(buffer, data, gpu, address, len));
    map.insert((address, len), (shadow.clone(), AtomicU64::new(now)));
    EXACT_STATS[1].fetch_add(1, Ordering::Relaxed);
    OWN_MADE.fetch_add(1, Ordering::Relaxed);
    Some(shadow)
}

/// Whether a copy [`exact`] last handed out at asking `used` was asked for
/// within the last `lately` askings at asking `now`.
fn exact_recent(used: u64, now: u64, lately: u64) -> bool {
    used + lately > now
}

#[cfg(test)]
mod exact_recent_tests {
    #[test]
    fn a_copy_asked_for_within_the_last_askings_stays() {
        assert!(super::exact_recent(1000, 1511, 512));
        assert!(!super::exact_recent(1000, 1512, 512));
    }
}

/// Copies of single views' bytes made since the start.
pub(crate) static OWN_MADE: AtomicU64 = AtomicU64::new(0);

/// With the frame line: the buffer views that got a copy of their own
/// bytes ([`exact`]), per frame over `frames`, and the copies kept now.
/// Nothing while there are none.
pub(crate) fn exact_line(frames: f64) {
    let [asked, made] = [0, 1].map(|i| EXACT_STATS[i].swap(0, Ordering::Relaxed));
    if asked == 0 {
        return;
    }
    let kept = EXACT.read().unwrap_or_else(|e| e.into_inner()).1.len();
    tracing::info!(
        "buffer views off their copy's elements (they were refused and read zeros; VICTORY_VIEW_BYTES=0 refuses them again): \
         {:.1} asked for per frame, {:.1} copies of their own bytes made per frame, {kept} kept",
        asked as f64 / frames,
        made as f64 / frames
    );
}

#[cfg(test)]
mod gpu_readonly_tests {
    use super::{
        GUARD_EVERY, gpu_readonly_freed, guard_picks, overlaps_gpu_readonly, title_memory_gpu_readonly, title_memory_gpu_writable,
        within_gpu_readonly, writable_subranges,
    };

    /// The guard keeps one range in 64 whole, the first among them, and no
    /// two in a row. From readmet3xt-lab/foxhound 20ee69417.
    #[test]
    fn the_guard_keeps_one_range_in_sixty_four() {
        let kept: Vec<u64> = (0..256).filter(|&n| guard_picks(n)).collect();
        assert_eq!(kept, vec![0, 64, 128, 192]);
        assert_eq!(GUARD_EVERY, 64);
    }

    /// The guard's trip rule: a piece wholly inside read-only memory is
    /// within it; one that straddles its edge, or lies beside it, is not.
    /// From readmet3xt-lab/foxhound 1cbf91b05.
    #[test]
    fn only_a_piece_wholly_inside_read_only_memory_is_within_it() {
        let base = 0x7e40_0000_0000usize;
        title_memory_gpu_readonly(base + 0x1_0000, 0x3_0000);
        let b = base as u64;
        assert!(within_gpu_readonly(b + 0x2_0000, 0x1_0000), "inside");
        assert!(within_gpu_readonly(b + 0x1_0000, 0x3_0000), "the whole interval");
        assert!(!within_gpu_readonly(b + 0x8000, 0x1_0000), "straddles the start");
        assert!(!within_gpu_readonly(b + 0x3_8000, 0x1_0000), "straddles the end");
        assert!(!within_gpu_readonly(b, 0x1_0000), "beside it");
        assert!(overlaps_gpu_readonly(b + 0x8000, 0x1_0000), "a straddle still overlaps (the check's rule)");
        gpu_readonly_freed(base + 0x1_0000, 0x3_0000);
        assert!(!overlaps_gpu_readonly(b, 0x5_0000));
    }

    /// One placed buffer over a GPU-read-only constant ring and GPU-written
    /// pools after it: only the pools stay declared.
    #[test]
    fn the_read_only_prefix_is_left_out_and_the_rest_kept() {
        let base = 0x7e10_0000_0000usize;
        let (ro, rw) = (0x0100_0000usize, 0x09e0_0000usize);
        let total = (ro + rw) as u64;
        title_memory_gpu_readonly(base, ro);
        title_memory_gpu_writable(base + ro, rw);
        assert_eq!(writable_subranges(base as u64, total), Some(vec![((base + ro) as u64, base as u64 + total)]));
        assert!(overlaps_gpu_readonly(base as u64, 0x1000));
        assert!(overlaps_gpu_readonly((base + ro - 0x1000) as u64, 0x2000));
        assert!(!overlaps_gpu_readonly((base + ro) as u64, 0x1000));
        assert_eq!(writable_subranges((base + ro) as u64, rw as u64), None);
        gpu_readonly_freed(base, ro + rw);
        assert_eq!(writable_subranges(base as u64, total), None);
    }

    /// A read-only hole in the middle splits a range in two; a range wholly
    /// inside keeps nothing; ranges beside it are untouched.
    #[test]
    fn holes_split_and_whole_read_only_ranges_keep_nothing() {
        let base = 0x7e20_0000_0000usize;
        title_memory_gpu_readonly(base + 0x2_0000, 0x3_0000);
        assert_eq!(writable_subranges((base + 0x2_0000) as u64, 0x3_0000), Some(vec![]));
        assert_eq!(writable_subranges((base + 0x3_0000) as u64, 0x1_0000), Some(vec![]));
        assert_eq!(
            writable_subranges(base as u64, 0x8_0000),
            Some(vec![(base as u64, (base + 0x2_0000) as u64), ((base + 0x5_0000) as u64, (base + 0x8_0000) as u64)])
        );
        assert_eq!(writable_subranges(base as u64, 0x4_0000), Some(vec![(base as u64, (base + 0x2_0000) as u64)]));
        assert_eq!(writable_subranges(base as u64, 0x2_0000), None);
        assert_eq!(writable_subranges((base + 0x5_0000) as u64, 0x3_0000), None);
        gpu_readonly_freed(base + 0x2_0000, 0);
        assert!(!overlaps_gpu_readonly((base + 0x2_0000) as u64, 0x3_0000));
    }

    /// Adjacent and overlapping read-only ranges join; making part of them
    /// writable splits them.
    #[test]
    fn read_only_ranges_join_and_split() {
        let base = 0x7e30_0000_0000usize;
        title_memory_gpu_readonly(base, 0x2_0000);
        title_memory_gpu_readonly(base + 0x2_0000, 0x2_0000);
        title_memory_gpu_readonly(base + 0x3_0000, 0x3_0000);
        assert_eq!(writable_subranges(base as u64, 0x6_0000), Some(vec![]));
        title_memory_gpu_writable(base + 0x2_0000, 0x2_0000);
        assert_eq!(writable_subranges(base as u64, 0x6_0000), Some(vec![((base + 0x2_0000) as u64, (base + 0x4_0000) as u64)]));
        assert!(overlaps_gpu_readonly(base as u64, 0x1_0000));
        assert!(!overlaps_gpu_readonly((base + 0x2_0000) as u64, 0x2_0000));
        assert!(overlaps_gpu_readonly((base + 0x5_0000) as u64, 0x1_0000));
        gpu_readonly_freed(base, 0x6_0000);
        assert!(!overlaps_gpu_readonly(base as u64, 0x6_0000));
    }

    /// A release of a whole reservation (length 0, at its base) forgets the
    /// read-only ranges anywhere in it, and only in it.
    #[test]
    fn releasing_a_reservation_forgets_its_read_only_ranges() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // SAFETY: private test pages, released before the end.
        let base_ptr = unsafe { VirtualAlloc(std::ptr::null(), 0x4_0000, MEM_RESERVE, PAGE_NOACCESS) };
        assert!(!base_ptr.is_null());
        let base = base_ptr as usize;
        let inner = base + 0x1_0000;
        // SAFETY: inside the reservation above.
        assert!(!unsafe { VirtualAlloc(inner as *const _, 0x1_0000, MEM_COMMIT, PAGE_READWRITE) }.is_null());
        // SAFETY: private test pages, released before the end.
        let other_ptr = unsafe { VirtualAlloc(std::ptr::null(), 0x2_0000, MEM_RESERVE, PAGE_NOACCESS) };
        assert!(!other_ptr.is_null());
        let other = other_ptr as usize;
        title_memory_gpu_readonly(inner, 0x3_0000);
        title_memory_gpu_writable(base + 0x2_0000, 0x1_0000);
        title_memory_gpu_readonly(other, 0x1_0000);
        assert_eq!(writable_subranges(inner as u64, 0x1_0000), Some(vec![]));
        assert_eq!(writable_subranges((base + 0x3_0000) as u64, 0x1_0000), Some(vec![]));
        crate::watch::title_memory_freed(base, 0);
        // SAFETY: our reservation.
        assert_ne!(unsafe { VirtualFree(base_ptr, 0, MEM_RELEASE) }, 0);
        assert_eq!(writable_subranges(inner as u64, 0x1_0000), None);
        assert_eq!(writable_subranges((base + 0x3_0000) as u64, 0x1_0000), None);
        assert_eq!(writable_subranges(other as u64, 0x1_0000), Some(vec![]));
        crate::watch::title_memory_freed(other, 0);
        // SAFETY: our reservation.
        assert_ne!(unsafe { VirtualFree(other_ptr, 0, MEM_RELEASE) }, 0);
        assert_eq!(writable_subranges(other as u64, 0x1_0000), None);
    }
}

#[cfg(test)]
mod window_tests {
    use super::{
        LARGE_HOST_WINDOW, WINDOW, cover, default_card_limits_mb, default_grid, grid, grid_or, holder, longest_tail,
        resolve_card_limits, tail_of, window_of, window_victims,
    };

    /// Unset, a small host cuts windows on 256 KiB and a larger one on
    /// 512 KiB; a setting, taken or not, decides as before on either.
    /// From ScarlettPort 3c0553e737.
    #[test]
    fn a_small_host_defaults_to_a_finer_grid() {
        assert_eq!(default_grid(true), 256 << 10);
        assert_eq!(default_grid(false), LARGE_HOST_WINDOW);
        assert_eq!(LARGE_HOST_WINDOW, 512 << 10);
        for small in [true, false] {
            let default = default_grid(small);
            assert_eq!(grid_or(None, default), default);
            assert_eq!(grid_or(Some(4096), default), WINDOW);
            assert_eq!(grid_or(Some(1024), default), 1 << 20);
            assert_eq!(grid_or(Some(64), default), 64 << 10);
            assert_eq!(grid_or(Some(100), default), WINDOW, "a setting it does not take");
        }
    }

    #[test]
    fn window_budget_evicts_oldest_only_until_it_fits() {
        const M: u64 = 1 << 20;
        // Oldest first: 10, 20 and 30 MiB. Keeping 50 MiB must free only the
        // oldest copy (60 MiB left before, 50 MiB after).
        let entries = [(1u64, 10 * M, 1usize), (2, 20 * M, 2), (3, 30 * M, 3)];
        assert_eq!(window_victims(&entries, 50 * M), vec![0]);
        // A tighter cap takes the newest as well.
        assert_eq!(window_victims(&entries, 20 * M), vec![0, 1, 2]);
    }

    #[test]
    fn window_budget_counts_one_copy_under_several_keys_once() {
        const M: u64 = 1 << 20;
        // The first two entries are one copy; 50 MiB is live, not 80.
        // Without dedupe both would be picked to reach a 40 MiB cap.
        let entries = [(1u64, 30 * M, 7usize), (2, 30 * M, 7), (3, 20 * M, 8)];
        assert_eq!(window_victims(&entries, 40 * M), vec![0]);
    }

    #[test]
    fn card_limits_scale_with_local_vram_budget() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;

        // Unknown (WARP / query failure) and <= 12 GiB keep the 12 GB baseline.
        assert_eq!(default_card_limits_mb(None), (16, 512));
        assert_eq!(default_card_limits_mb(Some(8 * GIB)), (16, 512));
        assert_eq!(default_card_limits_mb(Some(11 * GIB)), (16, 512));
        assert_eq!(default_card_limits_mb(Some(12 * GIB)), (16, 512));

        // 16 GB tier (> 12 GiB, < 20 GiB), including WDDM budgets around 13.5–15 GiB.
        assert_eq!(default_card_limits_mb(Some(13 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(14 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(15 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(16 * GIB)), (4, 2048));

        // 24–32+ GB tier (>= 20 GiB): 1 MiB min, 25% of budget capped at 8192 MiB.
        assert_eq!(default_card_limits_mb(Some(20 * GIB)), (1, 5120));
        assert_eq!(default_card_limits_mb(Some(24 * GIB)), (1, 6144));
        assert_eq!(default_card_limits_mb(Some(32 * GIB)), (1, 8192));
        assert_eq!(default_card_limits_mb(Some(48 * GIB)), (1, 8192));

        // Explicit env overrides always win, clamp min to >= 1 MiB, and saturate on overflow.
        assert_eq!(resolve_card_limits(Some(32 * GIB), Some(8), Some(4096)), (8 * MIB, 4096 * MIB));
        assert_eq!(resolve_card_limits(Some(12 * GIB), Some(0), Some(1024)), (MIB, 1024 * MIB));
        assert_eq!(resolve_card_limits(None, Some(u64::MAX), Some(u64::MAX)), (u64::MAX, u64::MAX));
        assert_eq!(resolve_card_limits(None, None, None), (16 * MIB, 512 * MIB));
    }

    /// An ask that may take any window takes the longest that holds all of
    /// it, and none that holds only a part.
    #[test]
    fn an_ask_takes_the_longest_window_that_holds_it() {
        let cell = 0xd_1200_0000u64;
        let (ask, end) = (cell + 0x9_0000, cell + 0xb_0000);
        assert_eq!(holder([].into_iter(), ask, end), None);
        let there = [
            (cell, 0x4_0000),            // ends below the ask
            (cell + 0x8_0000, 0x2_0000), // holds its first half only
            (cell + 0x8_0000, 0x4_0000), // holds it
            (cell + 0x4_0000, 0x10_0000), // holds it, longer
            (cell + 0xa_0000, 0x40_0000), // begins above it
        ];
        assert_eq!(holder(there.into_iter(), ask, end), Some((cell + 0x4_0000, 0x10_0000)));
        // Of two as long, the one that begins lower.
        let two = [(cell + 0x8_0000, 0x8_0000), (cell + 0x4_0000, 0x8_0000)];
        assert_eq!(holder(two.into_iter(), ask, end), Some((cell + 0x4_0000, 0x8_0000)));
    }

    /// What windows lie over counts each byte once.
    #[test]
    fn overlapping_windows_cover_their_memory_once() {
        assert_eq!(cover([].into_iter()), 0);
        let apart = [(0x10_0000u64, 0x4_0000u64), (0x20_0000, 0x4_0000)];
        assert_eq!(cover(apart.into_iter()), 0x8_0000);
        // One inside another, one overlapping its end, one touching.
        let over = [
            (0x10_0000u64, 0x10_0000u64),
            (0x14_0000, 0x4_0000),
            (0x1c_0000, 0x8_0000),
            (0x24_0000, 0x4_0000),
        ];
        assert_eq!(cover(over.into_iter()), 0x18_0000);
    }

    /// A tail runs from the ask's page to the end of its 4 MiB cell, and an
    /// ask takes the longest tail there is that holds it.
    #[test]
    fn tails_run_to_the_cells_end_and_the_longest_is_taken() {
        let cell = 0xd_1200_0000u64;
        let ask = cell + 0x12_3456;
        assert_eq!(tail_of(ask, ask + 1), (cell + 0x10_0000, WINDOW - 0x10_0000));
        // The cell's first page: the whole cell, the window there always was.
        assert_eq!(tail_of(cell + 0xffff, cell + 0x1_0000), (cell, WINDOW));
        let end = cell + WINDOW;
        let tail = |from: u64| (cell + from, WINDOW - from);
        // Nothing there, or only tails that begin above the ask.
        assert_eq!(longest_tail([].into_iter(), ask, ask + 1), None);
        assert_eq!(longest_tail([tail(0x20_0000)].into_iter(), ask, ask + 1), None);
        // The longest of those that hold the ask; windows that do not reach
        // the cell's end (cut on a finer grid for asks with a length) and
        // windows of other cells are not tails.
        let there = [
            (cell - WINDOW, WINDOW),
            (cell, 0x4_0000),
            tail(0x8_0000),
            tail(0x10_0000),
            (cell + 0x10_0000, 0x4_0000),
            tail(0x20_0000),
        ];
        assert_eq!(longest_tail(there.into_iter(), ask, ask + 1), Some(tail(0x8_0000)));
        let (start, bytes) = tail(0x8_0000);
        assert!(start <= ask && start + bytes == end);
        // The whole cell's window is the longest tail of all.
        let with_whole = [(cell, WINDOW), tail(0x8_0000)];
        assert_eq!(longest_tail(with_whole.into_iter(), ask, ask + 1), Some((cell, WINDOW)));
    }

    /// The setting takes powers of two from 64 KiB to 4 MiB; anything else
    /// leaves the grid as it was.
    #[test]
    fn the_grid_is_a_power_of_two_or_the_default() {
        assert_eq!(grid(None), WINDOW);
        assert_eq!(grid(Some(4096)), WINDOW);
        assert_eq!(grid(Some(1024)), 1 << 20);
        assert_eq!(grid(Some(256)), 256 << 10);
        assert_eq!(grid(Some(64)), 64 << 10);
        for bad in [0, 32, 100, 1000, 8192] {
            assert_eq!(grid(Some(bad)), WINDOW, "{bad}");
        }
    }

    /// A window holds its ask and is cut on the grid; on the default grid
    /// it is the window there always was.
    #[test]
    fn windows_hold_their_ask_on_the_grid() {
        let (address, end) = (0xd_1234_5678u64, 0xd_1234_5678u64 + 0x9000);
        assert_eq!(window_of(address, end, WINDOW), (0xd_1200_0000, 4 << 20));
        assert_eq!(window_of(address, end, 1 << 20), (0xd_1230_0000, 1 << 20));
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 256 << 10));
        // An ask across a grid line takes both cells.
        let end = address + 0x4_0000;
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 512 << 10));
        for g in [64u64 << 10, 256 << 10, 1 << 20, WINDOW] {
            let (start, len) = window_of(address, end, g);
            assert!(start <= address && start + len >= end);
            assert!(start % g == 0 && len % g == 0);
        }
    }
}

/// For device-removed reports: the copy of title memory whose host range
/// starts closest below host GPU address `va`, and where `va` is in it.
pub(crate) fn near(va: u64) -> String {
    let mut all: Vec<(u64, u64, u64)> = buffers()
        .values()
        .filter_map(|e| e.shadow.as_deref().map(|s| (s.gpu, s.start, s.len)))
        .collect();
    all.extend(
        LOOSE
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|s| (s.gpu, s.start, s.len)),
    );
    let below = all.iter().filter(|c| c.0 <= va).max();
    let above = all.iter().filter(|c| c.0 > va).min();
    let mut text = match below {
        Some(&(gpu, start, len)) => format!(
            "; the nearest title memory copy below it: {start:#x}+{len:#x} at host {gpu:#x}, offset {:#x}",
            va - gpu
        ),
        None => "; no title memory copy below it".into(),
    };
    if let Some(&(gpu, start, len)) = above {
        text.push_str(&format!(
            "; the nearest above: {start:#x}+{len:#x} at host {gpu:#x} ({} copies in all)",
            all.len()
        ));
    }
    text
}

#[cfg(test)]
mod plain_tests {
    use super::{PLAIN_BYTES, PlainSide};
    use std::sync::atomic::Ordering;

    /// A plain CPU side ([`super::plain_sides`]) is zeroed and writable as a
    /// new buffer's mapping is, counted while it lives, and let go with it.
    #[test]
    fn plain_sides_are_zeroed_counted_and_let_go() {
        const LEN: usize = 3 << 16;
        let side = PlainSide::new(LEN as u64).expect("plain memory");
        assert!(PLAIN_BYTES.load(Ordering::Relaxed) >= LEN as u64);
        // SAFETY: the allocation, `LEN` bytes.
        let bytes = unsafe { std::slice::from_raw_parts_mut(side.data(), LEN) };
        assert!(bytes.iter().all(|&b| b == 0));
        bytes[LEN - 1] = 7;
        let at = side.data() as usize;
        drop(side);
        // Let go: the address is free again.
        use windows_sys::Win32::System::Memory as mem;
        // SAFETY: plain data, all zeroes a valid value.
        let mut info: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a query of our own address space.
        let n = unsafe { mem::VirtualQuery(at as _, &mut info, std::mem::size_of_val(&info)) };
        assert_ne!(n, 0);
        assert_eq!(info.State, mem::MEM_FREE);
    }

    /// Pages are marked once: a range says it had new pages only while one
    /// of its bits was clear, across words and at their ends.
    #[test]
    fn pages_are_given_to_the_touching_thread_once() {
        use std::sync::atomic::AtomicU64;
        let bits: Vec<AtomicU64> = (0..3).map(|_| AtomicU64::new(0)).collect();
        assert!(super::mark_pages(&bits, 60, 70));
        assert!(!super::mark_pages(&bits, 60, 70));
        assert!(!super::mark_pages(&bits, 62, 66));
        assert!(super::mark_pages(&bits, 59, 61));
        assert!(super::mark_pages(&bits, 0, 192));
        assert!(!super::mark_pages(&bits, 0, 500));
        assert!(bits.iter().all(|w| w.load(Ordering::Relaxed) == u64::MAX));
        let bits: Vec<AtomicU64> = (0..2).map(|_| AtomicU64::new(0)).collect();
        assert!(super::mark_pages(&bits, 64, 128));
        assert_eq!(bits[0].load(Ordering::Relaxed), 0);
        assert!(!super::mark_pages(&bits, 5, 5));
    }

    /// Touching a side's pages leaves every byte as it was and brings the
    /// pages into the working set.
    #[test]
    fn touching_pages_changes_no_byte() {
        const LEN: usize = 5 * 4096 + 100;
        let mut side = PlainSide::new(LEN as u64).expect("plain memory");
        side.touched = (0..1).map(|_| std::sync::atomic::AtomicU64::new(0)).collect();
        // SAFETY: inside the allocation.
        unsafe {
            side.data().write(9);
            side.data().add(2 * 4096).write(0xff);
        }
        assert_eq!(side.take_untouched(4096, 3 * 4096 + 1), Some((1, 5)));
        assert_eq!(side.take_untouched(4096, 4096), None);
        assert_eq!(side.take_untouched(LEN, 10), None);
        side.touch(0, 99);
        // SAFETY: the allocation, `LEN` bytes, nothing writing it now.
        let bytes = unsafe { std::slice::from_raw_parts(side.data(), LEN) };
        assert_eq!(bytes[0], 9);
        assert_eq!(bytes[2 * 4096], 0xff);
        assert!(bytes.iter().enumerate().all(|(i, &b)| b == 0 || i == 0 || i == 2 * 4096));
    }
}

#[cfg(test)]
mod zero_tests {
    use super::{KERNEL_PAGE, Landed, Shadow, all_zero, landed_by_title};
    use std::sync::Arc;

    /// Pages of `[at, at + len)` in the working set.
    fn resident(at: usize, len: usize) -> Vec<bool> {
        use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut info: Vec<PSAPI_WORKING_SET_EX_INFORMATION> = (0..len.div_ceil(KERNEL_PAGE))
            .map(|p| PSAPI_WORKING_SET_EX_INFORMATION { VirtualAddress: (at + p * KERNEL_PAGE) as *mut _, ..Default::default() })
            .collect();
        let cb = (info.len() * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32;
        // SAFETY: our own process; the array of the given size.
        assert_ne!(unsafe { K32QueryWorkingSetEx(GetCurrentProcess(), info.as_mut_ptr().cast(), cb) }, 0);
        // SAFETY: the plain flags of the union.
        info.iter().map(|i| unsafe { i.VirtualAttributes.Flags } & 1 != 0).collect()
    }

    fn side(shadow: &Shadow) -> &[u8] {
        // SAFETY: the copy's side, its length; nothing writes it now.
        unsafe { std::slice::from_raw_parts(shadow.data, shadow.len as usize) }
    }

    /// Joined, so that runs cut at other places compare.
    fn joined(mut runs: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
        runs.sort_unstable();
        let mut out: Vec<(usize, usize)> = Vec::new();
        for (a, b) in runs {
            match out.last_mut() {
                Some(last) if a <= last.1 => last.1 = last.1.max(b),
                _ => out.push((a, b)),
            }
        }
        out
    }

    /// Title memory of `pages` pages of 4 KiB, page aligned (leaked), the
    /// pages of `set` holding bytes other than zeros.
    fn title(pages: usize, set: &[usize]) -> &'static mut [u8] {
        let all = Box::leak(vec![0u8; (pages + 1) * KERNEL_PAGE].into_boxed_slice());
        let skip = all.as_ptr() as usize % KERNEL_PAGE;
        let title = &mut all[(KERNEL_PAGE - skip) % KERNEL_PAGE..][..pages * KERNEL_PAGE];
        for &p in set {
            title[p * KERNEL_PAGE + 100] = 7;
            title[p * KERNEL_PAGE + 4000] = 9;
        }
        title
    }

    #[test]
    fn all_zero_finds_any_byte() {
        let mut b = vec![0u8; 4096 + 37];
        assert!(all_zero(&b));
        for i in [0, 255, 256, 4095, 4096, 4132] {
            b[i] = 1;
            assert!(!all_zero(&b), "{i}");
            b[i] = 0;
        }
        assert!(all_zero(&[]));
    }

    /// A whole copy stores the title's bytes, leaves the pages that only had
    /// to hold zeros out of memory, and sends what a copy without the switch
    /// sends; what goes up is cut where pages were never stored.
    #[test]
    fn a_copy_leaves_pages_of_zeros_out_and_holds_the_same_bytes() {
        const PAGES: usize = 64;
        let title = title(PAGES, &[1, 2, 17, 40, 63]);
        let start = title.as_ptr() as usize;
        let len = title.len();
        let kept = Shadow::unbacked_plain(start as u64, len as u64, true);
        let plain = Shadow::unbacked_plain(start as u64, len as u64, false);
        kept.copy(start, start + len);
        plain.copy(start, start + len);
        assert_eq!(joined(kept.take_dirty()), joined(plain.take_dirty()));
        // (Looked at before the bytes are read: reading brings pages in.)
        let r = resident(kept.data as usize, len);
        for (p, &r) in r.iter().enumerate() {
            let set = [1, 2, 17, 40, 63].contains(&p);
            assert!(r || !set, "page {p} stored is in memory");
            assert!(!r || set, "page {p} of zeros is out of memory");
        }
        assert_eq!(side(&kept), &title[..]);
        assert_eq!(side(&plain), side(&kept));
        // What goes up: zeros where pages were never stored.
        let runs = kept.side_zero_runs(0, 4 * KERNEL_PAGE).unwrap();
        assert_eq!(runs, vec![(0, KERNEL_PAGE, true), (KERNEL_PAGE, 3 * KERNEL_PAGE, false), (3 * KERNEL_PAGE, 4 * KERNEL_PAGE, true)]);
        assert_eq!(kept.side_zero_runs(KERNEL_PAGE + 5, 100), None, "all stored");
        assert_eq!(plain.side_zero_runs(0, len), None, "without the switch");
    }

    /// The compares of later refreshes (4 KiB blocks, word runs, changed
    /// pieces) find what they find without the switch, read no page never
    /// stored where the title holds zeros, and store where it does not.
    #[test]
    fn compares_find_the_same_and_leave_pages_of_zeros_out() {
        const PAGES: usize = 48;
        let title = title(PAGES, &[3, 30]);
        let start = title.as_ptr() as usize;
        let len = title.len();
        let kept = Shadow::unbacked_plain(start as u64, len as u64, true);
        let plain = Shadow::unbacked_plain(start as u64, len as u64, false);
        for s in [&kept, &plain] {
            s.copy(start, start + len);
            s.take_dirty();
        }
        // The title writes: a page of zeros gets bytes, one with bytes gets
        // zeros, one of zeros is written zeros again.
        title[10 * KERNEL_PAGE + 8] = 5;
        title[30 * KERNEL_PAGE + 100] = 0;
        title[30 * KERNEL_PAGE + 4000] = 0;
        // (The kept side's bytes are read at the end only: reading brings
        // pages in.)
        for s in [&kept, &plain] {
            s.take_landed(start, start + len, true);
        }
        assert_eq!(side(&plain), &title[..]);
        assert_eq!(joined(kept.take_dirty()), joined(plain.take_dirty()));
        title[20 * KERNEL_PAGE + 12] = 1;
        title[3 * KERNEL_PAGE + 12] = 1;
        for s in [&kept, &plain] {
            s.copy_changed(start, start + len);
        }
        assert_eq!(side(&plain), &title[..]);
        assert_eq!(joined(kept.take_dirty()), joined(plain.take_dirty()));
        let r = resident(kept.data as usize, len);
        for p in [0, 5, 11, 47] {
            assert!(!r[p], "page {p} of zeros stays out");
        }
        for p in [3, 10, 20, 30] {
            assert!(r[p], "page {p} stored");
        }
        assert_eq!(side(&kept), &title[..]);
        // The old compare of a block of zeros over a page never stored
        // reads it (and brings it in): what the switch saves.
        let mut out = Landed::default();
        let mut scratch = Vec::new();
        // SAFETY: the plain copy's side, page 5, nothing else on it.
        unsafe { landed_by_title(start + 5 * KERNEL_PAGE, start + 6 * KERNEL_PAGE, plain.data.add(5 * KERNEL_PAGE), 5 * KERNEL_PAGE, &mut scratch, &mut out) };
        assert_eq!(out.same, KERNEL_PAGE as u64);
    }

    /// Of a page, the parts left out are the zeros over pages never stored;
    /// the check takes the old way a page that was written behind the bits.
    #[test]
    fn zero_split_leaves_out_zeros_of_pages_never_stored() {
        let title = title(4, &[2]);
        let start = title.as_ptr() as usize;
        let kept: Arc<Shadow> = Shadow::unbacked_plain(start as u64, title.len() as u64, true);
        // (Off the page boundary: parts of pages.)
        let parts = kept.zero_split(100, &title[100..4 * KERNEL_PAGE - 50]).unwrap();
        assert_eq!(parts, vec![(2 * KERNEL_PAGE - 100, 3 * KERNEL_PAGE - 100)]);
        // Page 2 marked: looked at from now on.
        let parts = kept.zero_split(2 * KERNEL_PAGE, &[0u8; 64]).unwrap();
        assert_eq!(parts, vec![(0, 64)]);
        assert_eq!(kept.side_zero_runs(0, 4 * KERNEL_PAGE).unwrap().len(), 3);
    }

    /// Offline microbenchmark of [`super::side_zeros`] (ignored; run with
    /// `cargo test --release -p victory-gpu side_zeros_bench -- --ignored
    /// --nocapture`): a title buffer of 256 MiB, 60% of its pages zeros, taken
    /// whole into a fresh plain side and then compared as later refreshes
    /// do, with and without the switch: time and pages brought in. Then the
    /// cost of giving a page back (`VirtualFree(MEM_DECOMMIT)` and a new
    /// commit) and of looking at a page for zeros.
    #[test]
    #[ignore]
    fn side_zeros_bench() {
        use std::time::Instant;
        const PAGES: usize = 65536;
        let set: Vec<usize> = (0..PAGES).filter(|p| p % 5 >= 3).collect();
        let title = title(PAGES, &[]);
        // (Brought in first, as the title's memory is.)
        title.fill(1);
        title.fill(0);
        for &p in &set {
            for k in (0..KERNEL_PAGE).step_by(64) {
                title[p * KERNEL_PAGE + k] = (p + k) as u8 | 1;
            }
        }
        let start = title.as_ptr() as usize;
        let len = title.len();
        let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
        let count = |s: &Shadow| resident(s.data as usize, len).iter().filter(|&&r| r).count();
        for zeros in [false, true] {
            let s = Shadow::unbacked_plain(start as u64, len as u64, zeros);
            let t = Instant::now();
            s.copy(start, start + len);
            let copy = ms(t);
            s.take_dirty();
            let after_copy = count(&s);
            let mut compare = f64::MAX;
            for _ in 0..5 {
                let t = Instant::now();
                s.take_landed(start, start + len, true);
                compare = compare.min(ms(t));
            }
            println!(
                "side_zeros={zeros}: whole copy of 256 MiB {copy:.1} ms, pages in memory {after_copy} ({:.0} MiB); compare of 256 MiB (best of 5) {compare:.1} ms, pages in memory {} ",
                after_copy as f64 / 256.0,
                count(&s)
            );
        }
        // Giving pages back, as `VICTORY_SIDE_ZEROS` could for pages that are
        // zeros again.
        use windows_sys::Win32::System::Memory as mem;
        // SAFETY: an allocation of our own, let go below.
        let at = unsafe { mem::VirtualAlloc(std::ptr::null(), 64 << 20, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        for &(piece, label) in &[(KERNEL_PAGE, "4 KiB"), (64 << 10, "64 KiB")] {
            // SAFETY: the allocation.
            unsafe { std::ptr::write_bytes(at as *mut u8, 1, 64 << 20) };
            let n = (64 << 20) / piece;
            let t = Instant::now();
            for i in 0..n {
                // SAFETY: pages of the allocation, nothing else on them.
                unsafe {
                    assert_ne!(mem::VirtualFree((at + i * piece) as _, piece, mem::MEM_DECOMMIT), 0);
                    assert_ne!(mem::VirtualAlloc((at + i * piece) as _, piece, mem::MEM_COMMIT, mem::PAGE_READWRITE) as usize, 0);
                }
            }
            println!("decommit + commit of {label}: {:.2} us each ({n} of them)", ms(t) * 1e3 / n as f64);
        }
        // SAFETY: the allocation, given back.
        unsafe { mem::VirtualFree(at as _, 0, mem::MEM_RELEASE) };
        let zero = vec![0u8; 64 << 20];
        let t = Instant::now();
        let mut all = true;
        for _ in 0..10 {
            all &= all_zero(std::hint::black_box(&zero));
        }
        println!("all_zero: {:.1} GB/s ({all})", 640.0 / 1024.0 / (ms(t) / 1e3));
    }
}

#[cfg(test)]
mod stream_tests {
    use super::{WINDOW, stream_len};

    /// A stream reaches to the next texture, 64 KiB at least and never past
    /// its cell; with no texture there it is an ask without a length
    /// (`VICTORY_STREAM_BOUND`).
    #[test]
    fn a_stream_reaches_to_the_next_texture() {
        let at = 5 * WINDOW + 0x3000;
        let limit = 6 * WINDOW;
        let next = |n: Option<u64>| {
            move |a: u64, l: u64| {
                assert_eq!((a, l), (at, limit));
                n
            }
        };
        assert_eq!(stream_len(at, next(Some(at + 0x2_0000))), Some(0x2_0000));
        assert_eq!(stream_len(at, next(Some(at + 0x100))), Some(64 << 10), "64 KiB at least");
        assert_eq!(stream_len(at, next(None)), None);
        let near = 6 * WINDOW - 0x1000;
        assert_eq!(stream_len(near, |_, l| Some(l - 0x800)), Some(0x1000), "not past the cell");
    }
}

#[cfg(test)]
mod idle_copy_tests {
    use super::*;

    /// `VICTORY_COPY_IDLE_S`: a title buffer's copy nothing holds and nothing
    /// used goes at the sweep (only counted when dry), one held or
    /// shader-written stays, and the next ask makes a copy that knows none
    /// of its pages: its first refresh takes them whole.
    #[test]
    fn unused_copies_nothing_holds_go_and_come_back_knowing_nothing() {
        use windows_sys::Win32::System::Memory as mem;
        if crate::host::host().is_none() {
            return;
        }
        const LEN: usize = 64 << 10;
        // SAFETY: a plain allocation of our own, freed below.
        let title = unsafe { mem::VirtualAlloc(std::ptr::null(), LEN, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) } as u64;
        assert_ne!(title, 0);
        // SAFETY: the allocation above.
        unsafe { std::ptr::write_bytes(title as *mut u8, 7, LEN) };
        let resource = (title as usize) ^ 0x5a5a_0000;
        register(resource, title, LEN as u64, false);
        let done = || {
            unregister(resource, title);
            // SAFETY: ours; no copy of it is alive any more.
            unsafe { mem::VirtualFree(title as _, 0, mem::MEM_RELEASE) };
        };
        let copy = find(title, 256).expect("a copy");
        if copy.in_place() || copy.card.is_some() {
            // Placed otherwise here: not what this test is about.
            drop(copy);
            done();
            return;
        }
        assert_eq!(copy.footprint(), [0, 0, copy.width()]);
        // Just made: used now.
        assert_eq!(copy.idle(0, 2), Idle::Busy);
        copy.used.store(0, Ordering::Relaxed);
        for _ in 0..=COPY_IDLE_FRAMES {
            crate::frame::test_advance();
        }
        // The map's hold and ours: nothing else.
        assert_eq!(copy.idle(0, 2), Idle::Free);
        let other = copy.clone();
        assert_eq!(copy.idle(0, 2), Idle::Held);
        drop(other);
        copy.written.store(true, Ordering::Relaxed);
        assert_eq!(copy.idle(0, 2), Idle::Kept);
        copy.written.store(false, Ordering::Relaxed);
        // Held by us: seen held, not let go.
        let seen = sweep_unused(0, false, u64::MAX, title..=title);
        assert_eq!((seen[0], seen[5]), (0, 1));
        assert!(peek(title, 256).is_some());
        let id = copy.id;
        drop(copy);
        // Dry: counted, kept.
        let seen = sweep_unused(0, true, u64::MAX, title..=title);
        assert_eq!((seen[0], seen[1]), (1, LEN as u64));
        assert!(peek(title, 256).is_some());
        let [gone, again] = [0, 5].map(|i| IDLE_GONE[i].load(Ordering::Relaxed));
        let seen = sweep_unused(0, false, u64::MAX, title..=title);
        assert_eq!(seen[0], 1);
        assert!(peek(title, 256).is_none(), "let go");
        assert!(IDLE_GONE[0].load(Ordering::Relaxed) > gone);
        let copy = find(title, 256).expect("made again");
        assert_ne!(copy.id, id);
        assert!(IDLE_GONE[5].load(Ordering::Relaxed) > again, "counted as made again");
        assert!(copy.copied.lock().unwrap().pages.iter().all(|&p| p == 0), "a new copy knows none of its pages");
        drop(copy);
        done();
    }
}
