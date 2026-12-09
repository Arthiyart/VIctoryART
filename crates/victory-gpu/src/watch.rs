//! Which title memory the title wrote since a host copy took it (decision
//! 0007, "Copies of title memory"). The runtime reserves title GPU memory
//! with write watching (`victory-hle` xmem), so the kernel keeps a dirty bit
//! per 4 KiB page; asking for a range's written pages also clears them. Host
//! copies of the same memory can overlap (nested buffers, textures in
//! buffers), so what one asks is kept here for the others: a journal of
//! each page's last write, numbered by the asking.
//!
//! Physical-page views (xmem's sections) cannot be write-watched. There a
//! copy leaves each 64 KiB block it took read-only, and our vectored handler
//! takes the first write to it: it notes the block as written and gives the
//! write access back. The runtime tells us when it maps or unmaps views
//! ([`title_memory_remapped`]), which resets their protection. Blocks found
//! wholly uncommitted are skipped while they remain so; one query can
//! confirm a whole region, including ordinary reservations between views.
//!
//! The title shows one physical page at several addresses, and writes it
//! through one while the card reads it at another. So a block is clean, and
//! known by its bit, only while every view of its page is read-only
//! ([`cover`]): a write through any of them faults, opens them all and takes
//! clean and bit from all of them ([`open`]). A view mapped anew of a page
//! that is guarded elsewhere has the others looked at again
//! ([`views_mapped`]). What we write ourselves is told at one address and
//! counts at all ([`writing`], [`landed_beside`], [`wrote`]). Not so for a
//! page shown in more than [`MANY_VIEWS`] places (what the title shows where
//! it has nothing). `VICTORY_VIEW_GUARD=0`: each address for itself, as
//! before.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::{Bound, RangeBounds};
use std::sync::{Condvar, Mutex, RwLock};

mod seal;
pub(crate) use seal::line as seal_line;
mod unreset;
pub(crate) use unreset::line as unreset_line;
mod next;
mod combine;
pub(crate) use combine::line as combine_line;
mod gather;
pub(crate) use gather::line as combine_writes_line;
mod owned_check;
#[cfg(test)]
mod fault_bench;
#[cfg(test)]
mod ask_bench;
mod faults;
pub(crate) use faults::line as fault_clock_line;
mod beside_parts;
mod cover_once;
// `VICTORY_HOLES_KEPT`, `VICTORY_HOLES_LOOK_EVERY`; the questions about holes a frame.
mod holes_kept;
pub(crate) use holes_kept::line as holes_line;
pub(crate) use beside_parts::{line as beside_parts_line, parts_of, writing_beside};
pub(crate) use owned_check::line as owned_line;
pub(crate) use next::{Installed, NextAsking, ask_next};

/// The unit tracked and copied: 64 KiB, the console's page (the kernel's
/// 4 KiB pages fold into it). Finer units made the checks of the world's
/// big buffers cost more than the copies they saved.
pub(crate) const PAGE: usize = 64 << 10;
/// The kernel's page, the unit of its answers.
const KERNEL_PAGE: usize = 4096;

/// The parts of a page.
const PARTS: usize = PAGE / KERNEL_PAGE;
/// All of them.
const WHOLE: u16 = u16::MAX;

/// Whether the parts of a page that the kernel names are kept, and a refresh
/// copies those (`VICTORY_PAGE_PARTS=0`: the 64 KiB page, as before).
///
/// The kernel says which 4 KiB pages were written, and a copy took the 64 KiB
/// around each: 29 MB a frame written so were most of 114 MB copied, and as
/// much sent up and hashed again on the card (session play-1125-0203, run
/// cpu-2). What is checked is as before, a page.
fn parts_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PAGE_PARTS").is_none_or(|v| v != "0"))
}

impl Shard {
    const fn new() -> Shard {
        Shard {
            written: BTreeMap::new(),
            parts: std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()),
            holders: std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()),
        }
    }

    /// Page `page` was found written by asking `now`: the parts in `parts`
    /// (a bit each). The asking that found it written before (0: none).
    ///
    /// Every change of the journal's notes is this (`VICTORY_REFRESH_STAMPS`):
    /// once the note is in, the stamps of the copies that hold some of the
    /// page lose what they said of it ([`Shard::unstamp`]).
    fn note(&mut self, page: usize, parts: u16, now: u64) -> u64 {
        let before = self.note_in(page, parts, now);
        if !self.holders.is_empty() {
            self.unstamp(page);
        }
        before
    }

    /// After a note of `page` is in: the stamps of the copies that hold it
    /// ([`Stamp::take`]). Under the part's write lock, which the note holds.
    fn unstamp(&self, page: usize) {
        let Some(holders) = self.holders.get(&page) else {
            return;
        };
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        for holder in holders {
            // SAFETY: a stamp is in the index from its registration to its
            // copy's drop, which takes it out (with the journal held alone,
            // so no note is under way) before its memory goes.
            let stamp = unsafe { &*holder.stamp };
            // The page's bytes as offsets of the copy (its first page may
            // begin before the copy).
            stamp.take((page * PAGE).saturating_sub(holder.base), (page + 1) * PAGE - holder.base);
        }
        #[cfg(feature = "diagnostics")]
        STAMPS[4].fetch_add(started.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    }

    /// [`Shard::note`] without the stamps.
    ///
    /// A page's notes only go up: with the journal held alone `now` is the
    /// newest number there is, as it always was; noted under the shared lock
    /// (renderer port #7) another asking with a higher number may have
    /// noted it first.
    fn note_in(&mut self, page: usize, parts: u16, now: u64) -> u64 {
        // (Before the note: who reads the group after the note is in sees it.)
        quiet_note(page, now);
        let before = self.written.get(&page).copied().unwrap_or(0);
        self.written.insert(page, before.max(now));
        // (Under the part's write lock, as `written`: the mirror holds what
        // it holds, in the same order. `crate::shadow::lockfree_refresh`.)
        if crate::shadow::lockfree_refresh() {
            WRITTEN_EPOCHS.set(page, before.max(now));
        }
        if parts == WHOLE || !parts_on() {
            if now >= before {
                self.parts.remove(&page);
            } else if let Some(all) = self.parts.get_mut(&page) {
                all.iter_mut().for_each(|at| *at = (*at).max(now));
            }
            return before;
        }
        let all = self.parts.entry(page).or_insert([before; PARTS]);
        for (k, at) in all.iter_mut().enumerate() {
            if parts >> k & 1 != 0 {
                *at = (*at).max(now);
            }
        }
        before
    }

    /// The parts of `page` written by an asking after `taken`.
    fn parts_since(&self, page: usize, taken: u64) -> u16 {
        match self.parts.get(&page) {
            Some(all) => all.iter().enumerate().filter(|(_, at)| **at > taken).fold(0, |m, (k, _)| m | 1 << k),
            None => WHOLE,
        }
    }
}

/// Whether a refresh that took its range after every note there is told so
/// from the quiet groups alone (`VICTORY_QUIET_GROUPS`, on unless `0`).
///
/// A submission's refreshes in front of its steps are some 700, a frame's
/// 13,600, and 12,200 of them copy nothing (run sp2): each was told so by
/// [`nothing_new`] walking the journal's notes of its pages under the lock of
/// their part, on the seven threads at once. [`QUIET`] keeps, for every
/// 1 MiB of title memory, the highest number any page of it was noted with:
/// when that is no higher than the number the copy took the range at (all of
/// it, or each of its pages), no note of the range can be newer, and the
/// answer is the one the walk gives, without the part's lock or the walk.
/// Otherwise the walk answers, as before. The groups are kept whether the
/// switch is on or not (a note is one more atomic maximum), so it can be
/// turned on and off at any time.
fn quiet_on() -> bool {
    crate::toggled!("VICTORY_QUIET_GROUPS")
}

/// The pages of a quiet group ([`QUIET`]): 16 of 64 KiB.
const QUIET_SHIFT: u32 = 4;
/// The groups, by address modulo their number (2^16 MiB apart share one, and
/// then its number is the higher of theirs: an answer can only be "walk").
const QUIET_GROUPS: usize = 1 << 16;
/// The most groups a range is looked at by; past that it is walked.
const QUIET_MOST: usize = 256;
/// Per group of title memory, the highest number a page of it was noted
/// with ([`quiet_on`]). Only goes up, as the notes do.
static QUIET: [std::sync::atomic::AtomicU64; QUIET_GROUPS] = [const { std::sync::atomic::AtomicU64::new(0) }; QUIET_GROUPS];

/// Page `page` is noted written by the asking `now`.
fn quiet_note(page: usize, now: u64) {
    QUIET[(page >> QUIET_SHIFT) % QUIET_GROUPS].fetch_max(now, std::sync::atomic::Ordering::AcqRel);
}

/// The highest number any page of `[first, last)` may be noted with;
/// `None` for a range of more than [`QUIET_MOST`] groups.
fn quiet_most(first: usize, last: usize) -> Option<u64> {
    if first >= last {
        return Some(0);
    }
    let (a, b) = (first >> QUIET_SHIFT, (last - 1) >> QUIET_SHIFT);
    if b - a >= QUIET_MOST {
        return None;
    }
    Some((a..=b).map(|g| QUIET[g % QUIET_GROUPS].load(std::sync::atomic::Ordering::Acquire)).max().unwrap_or(0))
}

thread_local! {
    /// Answers of the quiet groups on this thread not told to the clock yet.
    static QUIET_TOLD: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// One more answer of the quiet groups, told to the submit clock's line a
/// few dozen at a time.
fn quiet_answered() {
    const AT_ONCE: u32 = 32;
    QUIET_TOLD.with(|n| {
        let now = n.get() + 1;
        if now >= AT_ONCE {
            crate::host::clock::quiet(u64::from(now));
            n.set(0);
        } else {
            n.set(now);
        }
    });
}

/// The pages of a part of the journal ([`Notes`]): pieces of
/// `1 << SHARD_SHIFT` pages (64 MiB), every [`SHARDS`]th piece in one part.
const SHARD_SHIFT: u32 = 10;
/// The parts: a bit each in a `u64` ([`shards_of`]).
const SHARDS: usize = 64;

fn shard_of(page: usize) -> usize {
    (page >> SHARD_SHIFT) % SHARDS
}

/// The parts that hold pages `[first, last)`, a bit each.
fn shards_of(first: usize, last: usize) -> u64 {
    if first >= last {
        return 0;
    }
    let (a, b) = (first >> SHARD_SHIFT, (last - 1) >> SHARD_SHIFT);
    if b - a + 1 >= SHARDS {
        return u64::MAX;
    }
    (a..=b).fold(0, |m, piece| m | 1 << (piece % SHARDS))
}

/// The parts that hold `pages`, a bit each.
fn shards_of_pages(pages: impl IntoIterator<Item = usize>) -> u64 {
    pages.into_iter().fold(0, |m, page| m | 1 << shard_of(page))
}

/// The pages' notes, in parts of their own, each under a lock of its own
/// (renderer port #7). Only reached through [`JOURNAL`]: held alone, its
/// holder changes them with no part's lock; held shared, a reader reads a
/// part at a time, and who notes or needs a number that counts holds the
/// parts it touches ([`Notes::hold`]).
struct Notes([RwLock<Shard>; SHARDS]);

/// A part of [`Notes`].
struct Shard {
    /// Page number → the asking that last found it written.
    written: BTreeMap<usize, u64>,
    /// The same for each of a page's sixteen parts ([`KERNEL_PAGE`]), where
    /// the parts are known ([`parts_on`]); a page that is not here was
    /// written whole, as far as anyone knows.
    parts: std::collections::HashMap<usize, [u64; PARTS], std::hash::BuildHasherDefault<PageHash>>,
    /// Page number → the stamps of the copies that hold some of it
    /// ([`Stamp`], `VICTORY_REFRESH_STAMPS`): a note of the page takes from
    /// each what it said of the page. Changed only with the journal held
    /// alone ([`stamp_register`], [`stamp_unregister`]).
    holders: Holders,
}

impl Notes {
    const fn new() -> Notes {
        Notes([const { RwLock::new(Shard::new()) }; SHARDS])
    }

    /// The part of `page`, with the journal held alone.
    fn shard_mut(&mut self, page: usize) -> &mut Shard {
        self.0[shard_of(page)].get_mut().unwrap_or_else(|e| e.into_inner())
    }

    /// A part to read, the journal held shared or alone.
    fn read(&self, shard: usize) -> std::sync::RwLockReadGuard<'_, Shard> {
        if let Ok(s) = self.0[shard].try_read() {
            return s;
        }
        let began = std::time::Instant::now();
        let s = self.0[shard].read().unwrap_or_else(|e| e.into_inner());
        port7_waited(P7_PART_WAITS, began);
        s
    }

    /// See [`Shard::note`]; the journal held alone.
    fn note(&mut self, page: usize, parts: u16, now: u64) -> u64 {
        self.shard_mut(page).note(page, parts, now)
    }

    /// See [`Shard::parts_since`], for a slice of `(page, taken)` pairs: the
    /// read lock of a part is kept for consecutive pages in that part, and
    /// let go before the next part's is taken (never two held at once).
    /// From edsuuu/VI-BR-PORT 89d663eb4.
    fn parts_since_many(&self, pages: &[(usize, u64)]) -> Vec<u16> {
        let mut out = Vec::with_capacity(pages.len());
        let mut current: Option<(usize, std::sync::RwLockReadGuard<'_, Shard>)> = None;
        for &(page, taken) in pages {
            let shard = shard_of(page);
            let guard = match current {
                Some((s, ref g)) if s == shard => g,
                _ => {
                    current = None;
                    &current.insert((shard, self.read(shard))).1
                }
            };
            out.push(guard.parts_since(page, taken));
        }
        out
    }

    /// The notes of pages `[first, last)` in page order, `each` of them
    /// until it says no: whether it never did. A part at a time.
    fn each(&self, first: usize, last: usize, mut each: impl FnMut(usize, u64) -> bool) -> bool {
        match pieces(first, last) {
            Some(mut pieces) => pieces.all(|(from, to)| {
                let s = self.read(shard_of(from));
                s.written.range(from..to).all(|(&p, &w)| each(p, w))
            }),
            None => {
                let mut all: Vec<(usize, u64)> = Vec::new();
                for shard in 0..SHARDS {
                    all.extend(self.read(shard).written.range(first..last).map(|(&p, &w)| (p, w)));
                }
                all.sort_unstable();
                all.into_iter().all(|(p, w)| each(p, w))
            }
        }
    }

    /// The notes of pages `[first, last)` in page order. A part at a time.
    fn range(&self, first: usize, last: usize) -> Vec<(usize, u64)> {
        let gather = |out: &mut Vec<(usize, u64)>| {
            self.each(first, last, |p, w| {
                out.push((p, w));
                true
            });
        };
        // (`VICTORY_LINE_REUSE=2`: in a vector kept per thread, moved out in
        // one allocation.)
        if crate::host::line_reuse::lean() {
            return crate::host::line_reuse::gathered_notes(gather);
        }
        let mut out = Vec::new();
        gather(&mut out);
        out
    }

    /// The parts `shards` (a bit each), held until dropped: for writing
    /// (`write`) or reading. Taken in order: whoever waits for a part holds
    /// only lower ones, so no two holders wait for each other.
    fn hold(&self, shards: u64, write: bool) -> Held<'_> {
        let mut held = Held { shards, read: Vec::new(), write: Vec::new() };
        let mut m = shards;
        while m != 0 {
            let shard = m.trailing_zeros() as usize;
            m &= m - 1;
            let lock = &self.0[shard];
            if write {
                let guard = match lock.try_write() {
                    Ok(g) => g,
                    Err(_) => {
                        let began = std::time::Instant::now();
                        let g = lock.write().unwrap_or_else(|e| e.into_inner());
                        port7_waited(P7_PART_WAITS, began);
                        g
                    }
                };
                held.write.push(guard);
            } else {
                held.read.push(self.read(shard));
            }
        }
        held
    }
}

/// The pieces of pages `[first, last)` in page order, each in one part;
/// `None` for a range of more pieces than is worth walking (then each part
/// is looked at once).
/// (An iterator, not a list made for each call: from edsuuu/VI-BR-PORT
/// 89d663eb4.)
fn pieces(first: usize, last: usize) -> Option<impl Iterator<Item = (usize, usize)>> {
    let range = if first >= last {
        0..0
    } else {
        let (a, b) = (first >> SHARD_SHIFT, (last - 1) >> SHARD_SHIFT);
        if b - a >= 4 * SHARDS {
            return None;
        }
        a..b + 1
    };
    Some(range.map(move |piece| (first.max(piece << SHARD_SHIFT), last.min((piece + 1) << SHARD_SHIFT))))
}

/// Parts of [`Notes`] held ([`Notes::hold`]).
struct Held<'a> {
    shards: u64,
    read: Vec<std::sync::RwLockReadGuard<'a, Shard>>,
    write: Vec<std::sync::RwLockWriteGuard<'a, Shard>>,
}

impl Held<'_> {
    /// The place among those held of the part of `page`.
    fn place(&self, page: usize) -> usize {
        let shard = shard_of(page);
        assert!(self.shards >> shard & 1 != 0, "page {page:#x}: its part is not held");
        (self.shards & ((1u64 << shard) - 1)).count_ones() as usize
    }

    fn shard(&self, page: usize) -> &Shard {
        let at = self.place(page);
        if self.write.is_empty() { &self.read[at] } else { &self.write[at] }
    }

    /// See [`Shard::note`]; held for writing.
    fn note(&mut self, page: usize, parts: u16, now: u64) -> u64 {
        let at = self.place(page);
        self.write[at].note(page, parts, now)
    }

    /// The notes of pages `[first, last)` in page order; their parts held.
    fn range(&self, first: usize, last: usize) -> Vec<(usize, u64)> {
        // (`VICTORY_LINE_REUSE=2`: in a vector kept per thread, moved out in
        // one allocation: the same notes in the same order.)
        if crate::host::line_reuse::lean() {
            return crate::host::line_reuse::gathered_notes(|out| match pieces(first, last) {
                Some(pieces) => {
                    for (from, to) in pieces {
                        out.extend(self.shard(from).written.range(from..to).map(|(&p, &w)| (p, w)));
                    }
                }
                None => {
                    if self.write.is_empty() {
                        out.extend(self.read.iter().flat_map(|s| s.written.range(first..last)).map(|(&p, &w)| (p, w)));
                    } else {
                        out.extend(self.write.iter().flat_map(|s| s.written.range(first..last)).map(|(&p, &w)| (p, w)));
                    }
                    out.sort_unstable();
                }
            });
        }
        match pieces(first, last) {
            Some(pieces) => pieces
                .flat_map(|(from, to)| self.shard(from).written.range(from..to).map(|(&p, &w)| (p, w)))
                .collect(),
            None => {
                let all = if self.write.is_empty() {
                    self.read.iter().flat_map(|s| s.written.range(first..last)).map(|(&p, &w)| (p, w)).collect::<Vec<_>>()
                } else {
                    self.write.iter().flat_map(|s| s.written.range(first..last)).map(|(&p, &w)| (p, w)).collect::<Vec<_>>()
                };
                let mut all = all;
                all.sort_unstable();
                all
            }
        }
    }
}

/// Of the pages of a copy that were written after it took them (page number,
/// the asking it took the page at): the parts to take again, a bit for each
/// 4 KiB, in the same order.
pub(crate) fn parts_written(pages: &[(usize, u64)]) -> Vec<u16> {
    // From trustno1-coder/VIctory-NVIDIA f37bf0997: no journal hold for nothing.
    if pages.is_empty() {
        return Vec::new();
    }
    let j = journal();
    j.notes.parts_since_many(pages)
}

/// Tests: page `page` noted written in `parts` (a bit each 4 KiB) by an
/// asking of its own, whose number is returned; with `parts` 0, only a new
/// asking's number (one a refresh would be given).
#[cfg(test)]
pub(crate) fn note_for_test(page: usize, parts: u16) -> u64 {
    let mut j = journal_mut();
    let now = next_asking();
    if parts != 0 {
        j.notes.note(page, parts, now);
    }
    now
}

/// Tests: the notes of page `page` forgotten (before its memory is given
/// back, so that a test whose memory lands there later finds none).
#[cfg(test)]
pub(crate) fn forget_for_test(page: usize) {
    let mut j = journal_mut();
    let shard = j.notes.shard_mut(page);
    shard.written.remove(&page);
    shard.parts.remove(&page);
}

/// Consecutive written 4 KiB parts within one 64 KiB page, in address order.
/// From trustno1 9780f5c46.
pub(crate) fn part_runs(parts: u16) -> impl Iterator<Item = (usize, usize)> {
    // Widen so clearing a run ending at bit 16 is an ordinary shift.
    let mut remaining = u32::from(parts);
    std::iter::from_fn(move || {
        if remaining == 0 {
            return None;
        }
        let first = remaining.trailing_zeros();
        let shifted = remaining >> first;
        let end = if shifted & 2 == 0 {
            remaining &= remaining - 1;
            first + 1
        } else {
            let end = first + shifted.trailing_ones();
            remaining &= u32::MAX << end;
            end
        };
        Some((first as usize, end as usize))
    })
}

/// Numbers the askings; 0 is "never". Counted up with the journal held
/// (shared will do: what notes an answer holds it alone).
static ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn next_asking() -> u64 {
    ASKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
}

/// A title-memory range whose changed pages another subsystem needs to read.
pub(crate) struct Tracked {
    start: usize,
    end: usize,
    seen: Mutex<BTreeMap<usize, u64>>,
}

/// Tracks a runtime GPU-memory range, including physical-page views when
/// `views` is true. Other process memory is not tracked.
pub(crate) fn track(start: usize, len: usize, views: bool) -> Option<Tracked> {
    let end = start.checked_add(len)?;
    if len == 0 || writes(start, end, views).is_none() {
        return None;
    }
    Some(Tracked {
        start,
        end,
        seen: Mutex::default(),
    })
}

struct Journal {
    /// Per page, the asking that last found it written, and its parts'
    /// ([`Shard`]).
    notes: Notes,
    /// Page ranges asked ahead for a submission's refreshes ([`ask_ahead`])
    /// and the asking that did: `writes` answers for a range inside one
    /// from the journal, without another kernel call.
    ahead: Ahead,
    ahead_asked: u64,
    /// The ahead asking stands for a whole submission ([`ask_once`]): no
    /// other ahead asking is made, and `ahead` stays, until
    /// [`ask_once_end`].
    kept: bool,
}

/// Read by many threads at once (a submission's refreshes run on several),
/// written only to note an answer: the kernel is asked, and view memory
/// guarded, with the range held in [`ASKING`] and not under this lock. Under
/// one lock for all of it those threads ran one at a time: 22 of 96 looks at
/// the submitting thread, and one in six of those at the six threads beside
/// it, found it waiting for that lock (run pooloff1).
static JOURNAL: RwLock<Journal> = RwLock::new(Journal {
    notes: Notes::new(),
    ahead: Ahead::new(),
    ahead_asked: 0,
    kept: false,
});

/// The page ranges of [`Journal::ahead`], by their starts, and for each the
/// furthest end of it and those before it: whether one holds a range is
/// found in a few steps. Each refresh asked it two or three times, through
/// all of the ranges (10,000 refreshes a frame, a few hundred ranges).
struct Ahead {
    ranges: Vec<(usize, usize)>,
    most: Vec<usize>,
}

impl Ahead {
    const fn new() -> Ahead {
        Ahead { ranges: Vec::new(), most: Vec::new() }
    }

    fn set(&mut self, mut ranges: Vec<(usize, usize)>) {
        ahead_changing();
        ranges.sort_unstable();
        self.most.clear();
        let mut most = 0;
        self.most.extend(ranges.iter().map(|r| {
            most = most.max(r.1);
            most
        }));
        self.ranges = ranges;
    }

    fn clear(&mut self) {
        ahead_changing();
        self.ranges.clear();
        self.most.clear();
    }

    fn take(&mut self) -> Vec<(usize, usize)> {
        ahead_changing();
        self.most.clear();
        std::mem::take(&mut self.ranges)
    }

    /// Whether one of the ranges holds pages `[first, last)`.
    fn holds(&self, first: usize, last: usize) -> bool {
        // Those that start at `first` or before; of them the furthest end.
        let n = self.ranges.partition_point(|r| r.0 <= first);
        n > 0 && self.most[n - 1] >= last
    }
}

// From trustno1-coder/VIctory-NVIDIA 5c604fec1 (its KEPT fast path)
/// [`Journal::kept`], read with no lock: stored with the journal held alone,
/// whenever `kept` is. Who finds it false would have found `kept` false had
/// it taken the journal then; only the submitting thread sets it.
static KEPT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether a submission's one asking stands ([`KEPT`]).
fn is_kept() -> bool {
    KEPT.load(std::sync::atomic::Ordering::Acquire)
}

/// [`is_kept`], for the submitting thread (which alone sets it): while it
/// is, [`ask_ahead`] and [`ask_ahead_done`] do nothing whatever they are
/// given (`crate::host`'s `VICTORY_SIFT_WIDE`).
pub(crate) fn standing_kept() -> bool {
    is_kept()
}

/// Sets [`Journal::kept`] and [`KEPT`] together (`j` held alone).
fn set_kept(j: &mut Journal, kept: bool) {
    j.kept = kept;
    KEPT.store(kept, std::sync::atomic::Ordering::Release);
    // (A number of its own each time it is set: a [`Standing`] taken
    // before holds nothing after it.)
    let id = if kept { STANDINGS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1 } else { 0 };
    STANDING.store(id, std::sync::atomic::Ordering::Release);
}

// From Biskwit/VIctory-reloaded 9d4a6d25c1, 7ca8d60133 (via
// bymsec/victory-rx580 64354d81ab): refreshes nothing new came for, left out.
/// Page number → the stamps of the copies that hold some of it.
type Holders = std::collections::HashMap<usize, Vec<Holder>, std::hash::BuildHasherDefault<PageHash>>;

/// A copy's stamp in [`Shard::holders`], and the title address its offsets
/// count from.
struct Holder {
    stamp: *const Stamp,
    base: usize,
}

// SAFETY: the stamp is atomics and a lock, read and written by any thread;
// it is taken out of the index before its copy is dropped
// ([`stamp_unregister`]).
unsafe impl Send for Holder {}
// SAFETY: as above.
unsafe impl Sync for Holder {}

/// What of a host copy (offsets `[from, to)`) is known to hold every write
/// of the title's memory there that the journal holds, packed `from << 32 |
/// to`; 0 for nothing (`VICTORY_REFRESH_STAMPS`, [`stamps_on`]).
///
/// A look that found nothing new ([`nothing_new`]) sets it, once the copy is
/// registered ([`stamp_register`]); every note of a page it holds clears it
/// ([`Shard::note`], [`Stamp::take`]). So while it is set no note came for
/// its bytes since that look, and a refresh of a range inside it would find
/// nothing new as that look did, if the journal is whole for the range now
/// (the bits, memory whose owner tells its writes, or the submission's
/// standing asking: [`journal_whole`], asked anew at each use).
///
/// Here notes are made under the journal's shared lock and their part's
/// (renderer port #7), and looks read the quiet groups with no lock at all,
/// so a look and a note are not kept apart by the journal's lock as
/// upstream. Instead a stamp counts the notes that touched it (`taken`):
/// a look reads the count before it reads anything of the journal
/// ([`Stamp::begin`]), and sets the stamp only if the count is still that
/// ([`Stamp::extend`], under the stamp's lock, which [`Stamp::take`] holds
/// too). A note the look did not see was put in after the look began; it
/// is counted after it is in, so after the look read the count: either
/// before the look sets the stamp (which is then not set) or after (and
/// clears it).
#[derive(Default)]
pub(crate) struct Stamp {
    word: std::sync::atomic::AtomicU64,
    /// Notes that touched the copy since it was registered.
    taken: std::sync::atomic::AtomicU64,
    registered: std::sync::atomic::AtomicBool,
    /// Held to set the stamp, and to count a note and clear it.
    lock: Mutex<()>,
}

impl Stamp {
    fn pack(from: usize, to: usize) -> u64 {
        (from as u64) << 32 | to as u64
    }

    fn unpack(word: u64) -> (usize, usize) {
        ((word >> 32) as usize, (word & 0xffff_ffff) as usize)
    }

    /// Whether the copy is in the index.
    pub(crate) fn registered(&self) -> bool {
        self.registered.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Whether offsets `[from, to)` lie in what the stamp holds.
    pub(crate) fn covers(&self, from: usize, to: usize) -> bool {
        let word = self.word.load(std::sync::atomic::Ordering::Acquire);
        let (f, t) = Stamp::unpack(word);
        word != 0 && f <= from && to <= t
    }

    /// Before a look reads anything of the journal: the count of notes it
    /// may set the stamp under (`None`: the copy is not registered, and the
    /// look sets nothing).
    fn begin(&self) -> Option<u64> {
        if !self.registered() {
            return None;
        }
        Some(self.taken.load(std::sync::atomic::Ordering::SeqCst))
    }

    /// Offsets `[from, to)` were found to hold everything by a look begun at
    /// count `since` ([`Stamp::begin`]): set, if no note came since. Joined
    /// to what it holds if they touch (no note came for that either, or it
    /// would be 0), else instead of it.
    fn extend(&self, since: u64, from: usize, to: usize) {
        use std::sync::atomic::Ordering::{Relaxed, Release, SeqCst};
        if from >= to {
            return;
        }
        let _held = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        if self.taken.load(SeqCst) != since || !self.registered.load(Relaxed) {
            return;
        }
        let was = self.word.load(Relaxed);
        let (f, t) = Stamp::unpack(was);
        let now = if was != 0 && f <= to && from <= t { Stamp::pack(f.min(from), t.max(to)) } else { Stamp::pack(from, to) };
        if now != was {
            self.word.store(now, Release);
            STAMPS[2].fetch_add(1, Relaxed);
        }
    }

    /// A note of the page whose bytes are offsets `[lo, hi)` of the copy is
    /// in: counted, and the stamp cleared if it holds some of them.
    fn take(&self, lo: usize, hi: usize) {
        use std::sync::atomic::Ordering::{Relaxed, Release, SeqCst};
        let _held = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.taken.fetch_add(1, SeqCst);
        let word = self.word.load(Relaxed);
        if word == 0 {
            return;
        }
        let (from, to) = Stamp::unpack(word);
        if from < hi && lo < to {
            self.word.store(0, Release);
            STAMPS[1].fetch_add(1, Relaxed);
        }
    }
}

/// The most bytes of a copy that is stamped: its offsets fit the stamp, and
/// bigger copies (the title's 174 MB heap) are refreshed a part at a time
/// and written somewhere nearly always.
pub(crate) const STAMP_MOST: usize = 64 << 20;

/// Since the last frame line: refreshes skipped by their stamps, stamps
/// cleared by notes, stamps set or widened, copies registered, and the
/// nanoseconds of clearing under the notes' locks (diagnostics builds).
pub(crate) static STAMPS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// A copy of `[start, end)` whose stamp is `stamp` goes into the index: from
/// the next look that finds nothing new on, it is stamped. The stamp stays
/// where it is until [`stamp_unregister`].
pub(crate) fn stamp_register(stamp: &Stamp, start: usize, end: usize) {
    if start >= end || end - start > STAMP_MOST {
        return;
    }
    // Alone: no note is under way, and every note from here on sees it.
    let mut j = journal_mut();
    if stamp.registered.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    for page in start / PAGE..end.div_ceil(PAGE) {
        j.notes.shard_mut(page).holders.entry(page).or_default().push(Holder { stamp: std::ptr::from_ref(stamp), base: start });
    }
    stamp.registered.store(true, std::sync::atomic::Ordering::Release);
    STAMPS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// The copy of `[start, end)` whose stamp is `stamp` is going: out of the
/// index.
pub(crate) fn stamp_unregister(stamp: &Stamp, start: usize, end: usize) {
    if !stamp.registered() {
        return;
    }
    let mut j = journal_mut();
    for page in start / PAGE..end.div_ceil(PAGE) {
        let shard = j.notes.shard_mut(page);
        let gone = shard.holders.get_mut(&page).is_some_and(|holders| {
            holders.retain(|h| !std::ptr::eq(h.stamp, stamp));
            holders.is_empty()
        });
        if gone {
            shard.holders.remove(&page);
        }
    }
    let _held = stamp.lock.lock().unwrap_or_else(|e| e.into_inner());
    stamp.word.store(0, std::sync::atomic::Ordering::Release);
    stamp.registered.store(false, std::sync::atomic::Ordering::Release);
}

/// Whether copies keep stamps and a submission's refreshes that their
/// copies' stamps say are fresh are left out (`VICTORY_REFRESH_STAMPS=1`;
/// off by default here, on upstream). Needs the light refreshes. Without
/// it nothing is registered or stamped, and no note looks at a stamp.
///
/// Upstream (Series S cell, RTX 4090): refreshes looked at a frame 10,500 ->
/// 1,250, the submitting thread 0.45-0.75 ms shorter, the frame 0.5-1.1 ms;
/// with `VICTORY_REFRESH_CHECK=1` some 1.7 million refreshes left out by a
/// stamp where the journal would not have, none differing from title memory.
pub(crate) fn stamps_on() -> bool {
    #[cfg(test)]
    if STAMPS_FORCED.load(std::sync::atomic::Ordering::Relaxed) > 0 {
        return light();
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| light() && crate::switch::on("VICTORY_REFRESH_STAMPS"))
}

/// Tests that need stamps whatever the environment says, while they run
/// ([`ForcedStamps`]).
#[cfg(test)]
static STAMPS_FORCED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Stamps on for the tests while one of these is held ([`stamps_on`]).
#[cfg(test)]
pub(crate) struct ForcedStamps(());

#[cfg(test)]
impl ForcedStamps {
    pub(crate) fn new() -> ForcedStamps {
        STAMPS_FORCED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        ForcedStamps(())
    }
}

#[cfg(test)]
impl Drop for ForcedStamps {
    fn drop(&mut self) {
        STAMPS_FORCED.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Held by tests while they ask as a submission does ([`ask_once`] to
/// [`ask_once_end`]): submissions ask one at a time, tests on many threads.
#[cfg(test)]
pub(crate) static SUBMITTING: Mutex<()> = Mutex::new(());

/// The number of the submission's standing asking ([`ask_once`]) while it
/// stands, else 0: set and cleared with [`Journal::kept`] ([`set_kept`]),
/// with the journal held alone.
static STANDING: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Counts the standing askings, for [`STANDING`].
static STANDINGS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// What the submission's standing asking holds, as it stood when taken
/// ([`standing`]).
pub(crate) struct Standing {
    id: u64,
    ahead: Ahead,
}

/// The standing asking, for a submission's refreshes ([`Stamp`]).
pub(crate) fn standing() -> Standing {
    let j = journal();
    let id = STANDING.load(std::sync::atomic::Ordering::Acquire);
    let mut ahead = Ahead::new();
    if j.kept && id != 0 {
        ahead.ranges.clone_from(&j.ahead.ranges);
        ahead.most.clone_from(&j.ahead.most);
        return Standing { id, ahead };
    }
    Standing { id: 0, ahead }
}

impl Standing {
    /// Whether the asking still stands and holds `[start, end)`: then the
    /// journal holds every write the kernel had of it when it was made.
    pub(crate) fn holds(&self, start: usize, end: usize) -> bool {
        self.id != 0
            && STANDING.load(std::sync::atomic::Ordering::Acquire) == self.id
            && self.ahead.holds(start / PAGE, end.div_ceil(PAGE))
    }
}

/// Whether the journal holds every write of `[start, end)` there is to know
/// of with nothing asked, as [`nothing_new`] requires: its blocks are known
/// by their bits, its owner tells its writes, or the submission's standing
/// asking (`standing`) holds it.
pub(crate) fn journal_whole(start: usize, end: usize, standing: &Standing) -> bool {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    // (The arena's blocks that are due are noted by the asking, `writes`.)
    !arena_due_any(first, last) && (published(start, end) || standing.holds(start, end) || owned(first, last))
}

/// Diagnostics: the asking that last found `page` written (0: none).
pub(crate) fn last_write(page: usize) -> u64 {
    let j = journal();
    j.notes.range(page, page + 1).first().map_or(0, |&(_, write)| write)
}

/// Diagnostics (`VICTORY_REFRESH_CHECK=1`, `crate::shadow`'s skip check):
/// for each 4 KiB page of `[at, at + len)` (4 KiB aligned, inside one 64 KiB
/// block), whether a write may have come since an asking last took it, so
/// that the next asking finds it: the kernel's watch of the page is set
/// (asked without its reset, so nothing is taken from the askings), or, for
/// memory the kernel refuses (views, guarded), the block is not known clean
/// by its bit ([`block_published`]). `None` if neither can tell (memory
/// whose owner tells its writes).
pub(crate) fn written_since_asked(at: usize, len: usize) -> Option<Vec<bool>> {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    let pages = len / KERNEL_PAGE;
    if pages == 0 || !at.is_multiple_of(KERNEL_PAGE) || at / BLOCK != (at + len - 1) / BLOCK {
        return None;
    }
    let block = at / BLOCK;
    if owned(block, block + 1) {
        return None;
    }
    let mut found = vec![0usize; pages];
    let (mut count, mut granularity) = (pages, 0u32);
    // SAFETY: the answer buffer holds `pages` entries; no reset (flags 0).
    let failed = unsafe { GetWriteWatch(0, at as *const _, len, found.as_mut_ptr().cast(), &mut count, &mut granularity) } != 0;
    if failed {
        return Some(vec![!block_published(block); pages]);
    }
    let mut out = vec![false; pages];
    for &page in &found[..count] {
        if let Some(o) = page.checked_sub(at).map(|off| off / KERNEL_PAGE).and_then(|i| out.get_mut(i)) {
            *o = true;
        }
    }
    Some(out)
}

/// The line of the stamps ([`STAMPS`]), per frame, while they are on.
pub(crate) fn stamp_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    if !stamps_on() || frames <= 0.0 {
        return;
    }
    let s: Vec<f64> = STAMPS.iter().map(|n| n.swap(0, Relaxed) as f64 / frames).collect();
    tracing::info!(
        "refresh stamps per frame (VICTORY_REFRESH_STAMPS=1): {:.0} refreshes skipped by a stamp, {:.0} stamps cleared by notes \
         ({:.3} ms of it under the notes' locks, diagnostics builds), {:.0} set or widened, {:.1} copies registered",
        s[0],
        s[1],
        s[4] / 1e6,
        s[2],
        s[3],
    );
}

fn journal() -> std::sync::RwLockReadGuard<'static, Journal> {
    if let Ok(j) = JOURNAL.try_read() {
        return j;
    }
    let began = std::time::Instant::now();
    let j = waited(1, || JOURNAL.read().unwrap_or_else(|e| e.into_inner()));
    port7_waited(P7_READ_WAITS, began);
    j
}

fn journal_mut() -> std::sync::RwLockWriteGuard<'static, Journal> {
    port7_count(P7_ALONE, 1);
    if let Ok(j) = JOURNAL.try_write() {
        return j;
    }
    let began = std::time::Instant::now();
    let j = waited(2, || JOURNAL.write().unwrap_or_else(|e| e.into_inner()));
    port7_waited(P7_ALONE_WAITS, began);
    crate::host::clock::journal_waited(began.elapsed().as_nanos() as u64);
    j
}

/// Renderer port #7 (`VICTORY_PORT_JOURNAL=1`, off by default; read here,
/// and A/B-able in one run with `VICTORY_AB=<s>,VICTORY_PORT_JOURNAL`): the
/// journal's lock no longer makes the threads that read it wait for those
/// that note in it, nor those for each other, unless the standing asking
/// changes. (The switch also covers `crate::port_journal`'s heaps' records.)
///
/// What it was (runs guard-4, merge-4; ports 1, 2, 5, 6 on): every note in
/// the journal ([`JOURNAL`]) took it alone: the answers of askings found
/// written (`writes`, a submission's one asking, what shaders put in beside a
/// guard), and also what has nothing to change: each title buffer copy told
/// ([`wrote`]) with no asking standing, every flush's [`ask_ahead_done`] and
/// [`ask_once_end`]. 200 such takings a frame waited, 3-3.6 ms; the readers
/// (a refresh's every look, ~10,000 a frame on seven threads) waited 480
/// times, 5.4-5.9 ms; ~2.8 ms of it was the submitting thread's.
///
/// What it is with the switch: the pages' notes are in [`SHARDS`] parts of
/// their own ([`Notes`]), each with a lock of its own. What changes the
/// standing asking (its ranges, its number, whether it stands) still takes
/// the journal alone, and so does what our steps write while it stands
/// ([`wrote`], which moves its number). Noting an answer takes the journal
/// shared and the parts of its pages for writing ([`Notes::hold`]): an
/// asking about a range (`writes`), what shaders put in beside a guard
/// ([`landed_beside`]), and the pages a submission's asking found (noted
/// before its ranges and number are set, alone and briefly). What has
/// nothing to change looks first under the shared lock.
///
/// Why nothing is lost: an answer `(number, pages)` must hold every note of
/// a lower number of those pages. A number is taken only holding the parts
/// of the pages it notes or answers for (who takes a fresh number to answer
/// with holds the parts of its range for reading, switch or not), so a note
/// of a lower number is in, or its number is higher. The standing asking's
/// number is set with the journal held alone, after every shared holder that
/// took a lower one let go. A page's note only goes up ([`Shard::note`]).
/// Parts are taken in order, the journal's lock before them and never while
/// holding them, and no holder of a part waits for anything else: no two
/// wait for each other. Tests: `port7_tests`.
///
/// Measured (Series S, ports 1, 2, 5, 6 on; reports/PORT-PATCH-7.md): the
/// journal's waits 8-9 ms a frame of all threads -> ~0.8 ms (for parts), the
/// lane's 1.0 -> 0.0 ms; with the heaps' records (`crate::port_journal`)
/// the lane works 42.9 -> 40.4 ms and the frame is 1.3-2.9 ms faster in the
/// same run (A/B p7-1, p7-2), 46.1 -> 45.1-45.2 ms across runs.
pub(crate) fn port_journal() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_PORT_JOURNAL") {
        return on;
    }
    #[cfg(test)]
    if PORT_JOURNAL_IN_TEST.get() {
        return true;
    }
    // Read here: the switch of renderer port #7.
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_PORT_JOURNAL").is_ok_and(|v| v.trim() == "1"))
}

#[cfg(test)]
thread_local! {
    /// [`port_journal`], for what this thread does.
    pub(crate) static PORT_JOURNAL_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

thread_local! {
    /// Whether this thread is the submitting lane ("victory-submit").
    static ON_LANE: bool = std::thread::current().name() == Some("victory-submit");
}

/// Renderer port #7's counts since the last line: takings of the journal
/// alone; of them, those that waited and nanoseconds; waits for it shared
/// and nanoseconds; the lane's waits for it (both kinds) and nanoseconds;
/// takings alone found needless and left out; notings done shared; waits for
/// a part and nanoseconds.
static PORT7: [std::sync::atomic::AtomicU64; 12] = [const { std::sync::atomic::AtomicU64::new(0) }; 12];
const P7_ALONE: usize = 0;
/// (A count and its nanoseconds next to it, as the others below.)
const P7_ALONE_WAITS: usize = 1;
const P7_READ_WAITS: usize = 3;
const P7_LANE_WAITS: usize = 5;
const P7_SKIPPED: usize = 7;
const P7_SHARED_NOTES: usize = 8;
const P7_PART_WAITS: usize = 9;

fn port7_count(what: usize, n: u64) {
    PORT7[what].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

/// A wait of kind `what` (a count, its nanoseconds next) that began then.
fn port7_waited(what: usize, began: std::time::Instant) {
    let ns = began.elapsed().as_nanos() as u64;
    port7_count(what, 1);
    port7_count(what + 1, ns);
    if what != P7_PART_WAITS && ON_LANE.with(|l| *l) {
        port7_count(P7_LANE_WAITS, 1);
        port7_count(P7_LANE_WAITS + 1, ns);
    }
}

/// Renderer port #7's journal counts, taken ([`crate::port_journal::line`]).
pub(crate) struct Port7Counts([u64; 12]);

pub(crate) fn port_journal_counts() -> Port7Counts {
    Port7Counts(std::array::from_fn(|i| PORT7[i].swap(0, std::sync::atomic::Ordering::Relaxed)))
}

impl Port7Counts {
    /// For the line, per frame.
    pub(crate) fn per_frame(&self, frames: f64) -> String {
        let n = |i: usize| self.0[i] as f64 / frames;
        let ms = |i: usize| self.0[i] as f64 / 1e6 / frames;
        format!(
            "the lane waited for its lock {:.1} times, {:.2} ms; all threads waited to take it alone {:.1} times ({:.2} ms) of {:.1} \
             takings alone, shared {:.1} times ({:.2} ms); {:.1} takings alone found needless, {:.1} notings done shared, {:.1} waits \
             for a part ({:.2} ms)",
            n(P7_LANE_WAITS),
            ms(P7_LANE_WAITS + 1),
            n(P7_ALONE_WAITS),
            ms(P7_ALONE_WAITS + 1),
            n(P7_ALONE),
            n(P7_READ_WAITS),
            ms(P7_READ_WAITS + 1),
            n(P7_SKIPPED),
            n(P7_SHARED_NOTES),
            n(P7_PART_WAITS),
            ms(P7_PART_WAITS + 1),
        )
    }
}

/// Since the last line: waits and nanoseconds of waiting, of all threads, for
/// the ranges held ([`ASKING`]), the journal to read it, the journal to note
/// in it, and the guards (faults of the title's among them).
#[cfg(feature = "diagnostics")]
static WAITS: [[std::sync::atomic::AtomicU64; 2]; 4] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 4];

#[cfg(feature = "diagnostics")]
fn waited<T>(what: usize, f: impl FnOnce() -> T) -> T {
    use std::sync::atomic::Ordering::Relaxed;
    let began = std::time::Instant::now();
    let got = f();
    WAITS[what][0].fetch_add(1, Relaxed);
    WAITS[what][1].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
    got
}

#[cfg(not(feature = "diagnostics"))]
fn waited<T>(_: usize, f: impl FnOnce() -> T) -> T {
    f()
}

/// [`WAITS`], taken, for the log: per frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn lock_waits(frames: f64) -> String {
    let of = |what: usize| {
        let [n, ns] = [0, 1].map(|i| WAITS[what][i].swap(0, std::sync::atomic::Ordering::Relaxed));
        format!("{:.0} {:.2} ms", n as f64 / frames, ns as f64 / 1e6 / frames)
    };
    let [spun, slept] = [0, 1].map(|i| GUARD_SPUN[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    format!(
        "ranges held {}, journal read {}, journal noted in {}, guards {} ({spun:.0} had by trying again, {slept:.0} tried and slept; VICTORY_GUARD_SPIN)",
        of(0),
        of(1),
        of(2),
        of(3)
    )
}

#[cfg(test)]
#[test]
fn guard_spin_is_off_unless_set_and_capped() {
    // From ByBogdy/victory-bogdy c4dbea2857's test, with our default (off).
    assert_eq!(guard_spin_from(None), 0);
    assert_eq!(guard_spin_from(Some("x")), 0);
    assert_eq!(guard_spin_from(Some("0")), 0);
    assert_eq!(guard_spin_from(Some(" 50 ")), 50);
    assert_eq!(guard_spin_from(Some("5000")), 1000);
}

/// The page ranges some thread is asking about: asking forgets what it
/// answers, so until the answer is in the journal no other thread may ask
/// about any of the same pages (it would be told they were not written).
/// Taken before the journal's lock, never under it.
static ASKING: (Mutex<Vec<(usize, usize)>>, Condvar) = (Mutex::new(Vec::new()), Condvar::new());

/// Pages `[first, last)` held in [`ASKING`] until dropped.
struct Asking(usize, usize);

impl Asking {
    fn hold(first: usize, last: usize) -> Asking {
        let mut held = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
        if held.iter().any(|&(a, b)| a < last && first < b) {
            let began = std::time::Instant::now();
            held = waited(0, || {
                let mut held = held;
                while held.iter().any(|&(a, b)| a < last && first < b) {
                    held = ASKING.1.wait(held).unwrap_or_else(|e| e.into_inner());
                }
                held
            });
            crate::host::clock::hold_waited(began.elapsed().as_nanos() as u64);
        }
        held.push((first, last));
        Asking(first, last)
    }

    /// Everything: an asking for a whole submission.
    fn hold_all() -> Asking {
        Asking::hold(0, usize::MAX)
    }
}

impl Drop for Asking {
    fn drop(&mut self) {
        let mut held = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = held.iter().position(|&r| r == (self.0, self.1)) {
            held.swap_remove(i);
        }
        drop(held);
        ASKING.1.notify_all();
    }
}

/// [`Asking`] of several page ranges at once: all of them are taken
/// together, when none overlaps a range held ([`guard_ahead`]).
// From readmet3xt-lab/foxhound dd8c48abb
struct Askings(Vec<(usize, usize)>);

impl Askings {
    /// `ranges`: page ranges in order, none touching another ([`merged`]).
    fn hold(ranges: Vec<(usize, usize)>) -> Askings {
        let mut held = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
        if held.iter().any(|&(a, b)| overlaps(&ranges, a, b)) {
            let began = std::time::Instant::now();
            held = waited(0, || {
                let mut held = held;
                while held.iter().any(|&(a, b)| overlaps(&ranges, a, b)) {
                    held = ASKING.1.wait(held).unwrap_or_else(|e| e.into_inner());
                }
                held
            });
            crate::host::clock::hold_waited(began.elapsed().as_nanos() as u64);
        }
        held.extend_from_slice(&ranges);
        Askings(ranges)
    }
}

impl Drop for Askings {
    fn drop(&mut self) {
        let mut held = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
        for range in &self.0 {
            if let Some(i) = held.iter().position(|r| r == range) {
                held.swap_remove(i);
            }
        }
        drop(held);
        ASKING.1.notify_all();
    }
}

/// Whether `[a, b)` overlaps one of `ranges` (in order, none touching
/// another).
fn overlaps(ranges: &[(usize, usize)], a: usize, b: usize) -> bool {
    // The first that ends after `a`: it overlaps if it begins before `b`.
    let i = ranges.partition_point(|&(_, end)| end <= a);
    ranges.get(i).is_some_and(|&(start, _)| start < b)
}

/// `ranges` in order, those that overlap or touch made one, empty ones left
/// out.
fn merged(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    ranges.retain(|r| r.0 < r.1);
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (a, b) in ranges {
        match out.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

thread_local! {
    /// Room for the kernel's answer.
    static FOUND: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Whether an asking walks the pages without the kernel's reset, and resets
/// only the pages it found written after (`VICTORY_ASK_NORESET=1`; off by
/// default). What is answered is the same: a page found written is reset
/// before the caller copies it, so a write after the walk is in the copy or
/// seen by the next asking; a page not found is not reset.
fn no_reset() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_ASK_NORESET") {
        return on;
    }
    // Read here: askings that reset only what they found.
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ASK_NORESET").is_some_and(|v| v == "1"))
}

/// Resets the write watch of the 4 KiB pages at `found` (in order), a run of
/// neighbours at a time.
fn reset_found(found: &[usize]) {
    use windows_sys::Win32::System::Memory::ResetWriteWatch;
    let mut i = 0;
    while i < found.len() {
        let mut k = i + 1;
        while k < found.len() && found[k] == found[k - 1] + KERNEL_PAGE {
            k += 1;
        }
        // SAFETY: pages the kernel just reported write-watched.
        unsafe { ResetWriteWatch(found[i] as *const _, (k - i) * KERNEL_PAGE) };
        i = k;
    }
}

/// Whether a submission's askings are made on several threads at once
/// (`VICTORY_ASK_SPREAD=1`; off by default): the same askings of the same
/// ranges, all held by the asking thread meanwhile.
fn spread() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_ASK_SPREAD") {
        return on;
    }
    // Read here: askings on several threads.
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ASK_SPREAD").is_some_and(|v| v == "1"))
}

/// `each(i)` for every `i` below `n`, on the threads kept for landing if
/// [`spread`] and there are enough; what each returns, in order.
fn spread_each<T: Send>(n: usize, each: impl Fn(usize) -> T + Sync) -> Vec<T> {
    if !spread() || n < 4 {
        return (0..n).map(each).collect();
    }
    let out: Vec<Mutex<Option<T>>> = (0..n).map(|_| Mutex::new(None)).collect();
    crate::land::each_under(n, &|i| {
        let v = each(i);
        *out[i].lock().unwrap_or_else(|e| e.into_inner()) = Some(v);
    });
    out.into_iter().filter_map(|m| m.into_inner().unwrap_or_else(|e| e.into_inner())).collect()
}

// From trustno1-coder/VIctory-NVIDIA 897b0f924
thread_local! {
    /// Ranges (first page, past the last) the kernel refused this thread,
    /// the [`refusals_stand`] they stand under, and how many of the ranges
    /// in [`GIVEN`] it has looked at.
    static REFUSED: std::cell::RefCell<(u64, u64, std::collections::HashSet<(usize, usize)>)> =
        std::cell::RefCell::new((u64::MAX, 0, Default::default()));
}

/// Memory the title was given near a refused range (pages, first and past
/// the last), the last [`GIVEN_KEPT`] of it, and how many were ever put in.
static GIVEN: Mutex<(u64, std::collections::VecDeque<(usize, usize)>)> = Mutex::new((0, std::collections::VecDeque::new()));
/// [`GIVEN`]'s count, read with no lock.
static GIVEN_TOLD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
const GIVEN_KEPT: usize = 256;

/// The MiB of address space a refused range touched, hashed to one bit
/// each: memory given anywhere else is not put in [`GIVEN`].
static NEAR: [std::sync::atomic::AtomicU64; 128] = [const { std::sync::atomic::AtomicU64::new(0) }; 128];

/// The bits of [`NEAR`] for the MiB of `[at, end)`, `f` called on each
/// (word, bit) until it says to stop; all of them past 8,192 MiB.
fn near_bits(at: usize, end: usize, mut f: impl FnMut(usize, u64) -> bool) {
    let (from, to) = (at >> 20, end.saturating_sub(1).max(at) >> 20);
    if to - from >= 8192 {
        for word in 0..NEAR.len() {
            if !f(word, u64::MAX) {
                return;
            }
        }
        return;
    }
    for mib in from..=to {
        let hash = (mib as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 51;
        if !f(hash as usize / 64, 1 << (hash % 64)) {
            return;
        }
    }
}

/// Whether a range the kernel refused is left unasked for a while
/// (`VICTORY_REFUSED_KEEP=0`: every asking goes to the kernel, as before).
fn keep_refusals() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REFUSED_KEEP").is_none_or(|v| v != "0"))
}

/// What a refusal stands under: the 64 frames it was made in. Inside that
/// it stands until the title is given memory over it ([`refusals_given`]):
/// only memory allocated write-watched turns a refusal into an answer.
/// Freed memory, and views mapped or unmapped, stay refused.
///
/// In a 20 s stretch of a title's intro, 65 askings a frame were refused
/// (ranges across reservations, and views), the same ranges again every
/// frame though nothing about them changed, 2.6 ms of kernel calls a
/// frame. Each thread keeps its own, so asking takes no lock all threads
/// share. A refusal kept by mistake costs time, not correctness: the range
/// is guarded, as any range the kernel refuses, and the asking after
/// finds every page written since. Every 64 frames all are asked again, in
/// case memory changed with nobody telling.
fn refusals_stand() -> u64 {
    crate::frame::current() / 64
}

/// The title was given memory at `[at, at + len)`: refusals of ranges that
/// overlap it are asked again.
fn refusals_given(at: usize, len: usize) {
    use std::sync::atomic::Ordering::{Relaxed, Release};
    if len == 0 || !keep_refusals() {
        return;
    }
    let mut near = false;
    near_bits(at, at.saturating_add(len), |word, bit| {
        near = NEAR[word].load(Relaxed) & bit != 0;
        !near
    });
    if !near {
        return;
    }
    let mut g = GIVEN.lock().unwrap_or_else(|e| e.into_inner());
    g.1.push_back((at / PAGE, at.saturating_add(len).div_ceil(PAGE)));
    if g.1.len() > GIVEN_KEPT {
        g.1.pop_front();
    }
    g.0 += 1;
    GIVEN_TOLD.store(g.0, Release);
}

/// This thread's refusals as they stand now: all gone with a new
/// [`refusals_stand`], those the title was given memory over since gone.
fn refusals<T>(f: impl FnOnce(&mut std::collections::HashSet<(usize, usize)>) -> T) -> T {
    use std::sync::atomic::Ordering::Acquire;
    let stand = refusals_stand();
    REFUSED.with(|r| {
        let mut r = r.borrow_mut();
        let (at, seen, ranges) = &mut *r;
        if *at != stand {
            *at = stand;
            *seen = GIVEN_TOLD.load(Acquire);
            ranges.clear();
        } else if GIVEN_TOLD.load(Acquire) != *seen {
            let g = GIVEN.lock().unwrap_or_else(|e| e.into_inner());
            let new = (g.0 - *seen) as usize;
            if new > g.1.len() {
                ranges.clear();
            } else {
                for &(a, b) in g.1.iter().skip(g.1.len() - new) {
                    ranges.retain(|&(first, last)| b <= first || last <= a);
                }
            }
            *seen = g.0;
        }
        f(ranges)
    })
}

/// The pages of `[first, last)` the kernel says were written since it was
/// last asked, in order, each once, with their written parts; `None` if the range is not write-watched
/// memory of one reservation. The caller holds the range ([`Asking`]).
///
/// With `VICTORY_ASK_SEAL=1` ([`seal`]) the pages of regions sealed clean
/// are not asked about: nothing there was written since the kernel last
/// walked them.
fn kernel_written(first: usize, last: usize) -> Option<Vec<(usize, u16)>> {
    if seal::on() {
        return seal::ask(first, last, kernel_ask);
    }
    kernel_ask(first, last)
}

/// [`kernel_written`] of the kernel itself.
fn kernel_ask(first: usize, last: usize) -> Option<Vec<(usize, u16)>> {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    if keep_refusals() && refusals(|r| r.contains(&(first, last))) {
        return None;
    }
    FOUND.with(|found| {
        let mut found = found.borrow_mut();
        let mut count = (last - first) * PAGE / KERNEL_PAGE;
        if found.len() < count {
            found.resize(count, 0);
        }
        let mut granularity = 0;
        let started = std::time::Instant::now();
        // Landed pages kept off the reset ([`unreset`]): a range with one
        // of them is asked without the kernel's reset, and reset after.
        let unreset_active = unreset::active();
        let hot_here = unreset_active && unreset::any_in(first, last);
        let keep = no_reset() || hot_here;
        // (Whether the asking thread and a landing ask the kernel at once.)
        let entered = crate::host::clock::kernel_entered();
        // SAFETY: the answer buffer holds `count` entries.
        let failed = unsafe {
            GetWriteWatch(
                if keep { 0 } else { WRITE_WATCH_FLAG_RESET },
                (first * PAGE) as *const _,
                (last - first) * PAGE,
                found.as_mut_ptr().cast(),
                &mut count,
                &mut granularity,
            )
        } != 0;
        crate::host::clock::kernel_left(entered, (last - first) * PAGE, started.elapsed().as_nanos() as u64);
        // (`VICTORY_MEMORY_OWNED_CHECK=1` with `VICTORY_MEMORY_OWNED` off:
        // counted if it lies in memory that would be owned.)
        owned_check::asked(first, last, failed, if failed { 0 } else { count }, started.elapsed().as_nanos() as u64);
        #[cfg(feature = "diagnostics")]
        {
            tally(10, u64::from(failed));
            tally(11, started.elapsed().as_nanos() as u64);
        }
        if failed {
            crate::host::clock::kernel_asked((last - first) * PAGE, 0, started.elapsed().as_nanos() as u64, true);
            // (On the timeline: how many askings the kernel refuses.)
            crate::timeline::span("asking refused").end();
            // From trustno1-coder/VIctory-NVIDIA 897b0f924
            if keep_refusals() {
                near_bits(first * PAGE, last * PAGE, |word, bit| {
                    NEAR[word].fetch_or(bit, std::sync::atomic::Ordering::Relaxed);
                    true
                });
                refusals(|r| r.insert((first, last)));
            }
            return None;
        }
        if hot_here {
            let (told, reset) = unreset::sift(first, last, &mut found[..count]);
            reset_found(&reset);
            count = told;
        } else {
            if keep {
                reset_found(&found[..count]);
            }
            if unreset_active {
                unreset::promote_reset(&found[..count]);
            }
        }
        crate::host::clock::kernel_asked((last - first) * PAGE, count, started.elapsed().as_nanos() as u64, false);
        #[cfg(feature = "diagnostics")]
        {
            tally(12, count as u64);
            use crate::copystat::{C, add};
            add(C::Watches, 1);
            add(C::WatchUs, started.elapsed().as_micros() as u64);
            slow(started.elapsed().as_micros() as u64);
            tally(0, 1);
            tally(1, ((last - first) * (PAGE >> 10)) as u64);
        }
        let mut pages: Vec<(usize, u16)> = Vec::new();
        for &at in &found[..count] {
            let (page, part) = (at / PAGE, 1u16 << (at % PAGE / KERNEL_PAGE));
            match pages.last_mut() {
                Some((last, parts)) if *last == page => *parts |= part,
                _ => pages.push((page, part)),
            }
        }
        Some(pages)
    })
}

// From ReTerryDavis/ReVIctory 9548f07ed
/// Ranges of one submission closer than this are asked about together
/// (`VICTORY_ASK_NEAR`, on: 512 KiB; `0`: 8 MiB, as before, or
/// `VICTORY_ASK_GAP_KB`, [`wide_gap`]).
///
/// 8 MiB rested on a call that resets written pages costing 30 to 70
/// microseconds whatever its range. Measured apart from the game (a program of
/// its own, 9950X3D, twelve processors busy besides): a call costs 0.3 us, and
/// 0.5 us for every MiB it walks (1.1 with every processor busy), and 1.9 to
/// 3.6 us for a written page that stands alone (the processors are told to
/// forget it; a tenth of that for pages that lie together), however the
/// ranges are cut. So walking 8 MiB that nobody refreshes costs 4 to 9 us, to
/// save a call of 0.3. (On several threads at once the calls wait for each
/// other: 32 of them take one thread 86 us and seven threads 200.)
///
/// What it is worth: not measured in the game. A submission asks about 120 MB
/// on average, 2.1 GB a frame in 300 calls, 3.4 to 3.9 ms of the submitting
/// thread (play-20261128-170540). Cut by this bound, a tenth to a fifth of the
/// walking is between ranges of copies like a captured frame's, picked at
/// random: some 0.1 to 0.4 ms. The frame line says how much there is
/// ([`alone_line`], diagnostics).
///
/// What is asked is every range a submission refreshes, either way. What lies
/// between is asked by whoever refreshes it: its pages stay written in the
/// kernel's account until then.
fn ahead_gap() -> usize {
    #[cfg(test)]
    if let Some(near) = NEAR_IN_TEST.get() {
        return if near { NEAR_GAP } else { WIDE_GAP };
    }
    if crate::toggled!("VICTORY_ASK_NEAR") { NEAR_GAP } else { wide_gap() }
}

/// [`ahead_gap`] in bytes: ranges of one submission closer than this are
/// asked about together (for `crate::host`'s sub-ranges of a copy,
/// `VICTORY_REFRESH_SPANS`).
pub(crate) fn ask_gap_bytes() -> usize {
    ahead_gap() * PAGE
}

const NEAR_GAP: usize = (512 << 10) / PAGE;
const WIDE_GAP: usize = (8 << 20) / PAGE;

/// The wide gap in pages: [`WIDE_GAP`], or `VICTORY_ASK_GAP_KB` (KiB, rounded
/// down to whole pages, at least one), read once and logged once.
///
/// From xcl-dev/xcl 3bb095a07d: their write-watch merge gap went from 8 MiB to
/// 4 (a 1.5 GiB resident benchmark walked 2.28x faster at 4 MiB than at 64,
/// xcl #2891). Here a knob to measure it (`VICTORY_ASK_GAP_KB=4096`); the
/// default stays 8 MiB. Only used with `VICTORY_ASK_NEAR=0`.
fn wide_gap() -> usize {
    static PAGES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PAGES.get_or_init(|| {
        let pages = gap_from_kb(std::env::var("VICTORY_ASK_GAP_KB").ok().as_deref());
        if pages != WIDE_GAP {
            tracing::info!(kib = pages * (PAGE >> 10), "write-watch wide merge gap (VICTORY_ASK_GAP_KB)");
        }
        pages
    })
}

/// `VICTORY_ASK_GAP_KB`'s value in pages; [`WIDE_GAP`] when unset or not a number.
fn gap_from_kb(value: Option<&str>) -> usize {
    match value.and_then(|v| v.trim().parse::<usize>().ok()) {
        Some(kib) => (kib.min(1 << 30) / (PAGE >> 10)).max(1),
        None => WIDE_GAP,
    }
}

#[cfg(test)]
mod gap_knob_tests {
    use super::{gap_from_kb, PAGE, WIDE_GAP};

    #[test]
    fn the_gap_knob_reads_kib() {
        assert_eq!(gap_from_kb(None), WIDE_GAP);
        assert_eq!(gap_from_kb(Some("x")), WIDE_GAP);
        assert_eq!(gap_from_kb(Some("4096")), (4 << 20) / PAGE);
        assert_eq!(gap_from_kb(Some(" 8192 ")), WIDE_GAP);
        assert_eq!(gap_from_kb(Some("0")), 1);
    }
}

#[cfg(test)]
thread_local! {
    /// [`ahead_gap`], for what this thread asks.
    pub(crate) static NEAR_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Since the last frame line: KiB submissions' askings covered that nobody
/// asked for (between ranges asked about together).
#[cfg(feature = "diagnostics")]
static BETWEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

// From ReTerryDavis/ReVIctory 9548f07ed
/// `ranges` (page ranges) without those that lie in another: what is left to
/// ask about one by one.
fn not_in_another(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    // By start, the longer first: what lies in another lies in one before it.
    ranges.sort_unstable_by_key(|r| (r.0, std::cmp::Reverse(r.1)));
    let mut furthest = 0;
    ranges.retain(|r| {
        let new = r.1 > furthest;
        furthest = furthest.max(r.1);
        new
    });
    ranges
}

/// The most one asking covers (its answer needs 8 bytes per 4 KiB page).
const AHEAD_MAX: usize = (1 << 30) / PAGE;
/// Asks the kernel about many ranges `(start, end)` at once, before the
/// [`writes`] of each: ranges close together are one asking, and `writes`
/// then answers from the journal until [`ask_ahead_done`]. The world's
/// submissions refresh thousands of host copies (6,664 askings a frame,
/// 456 ms, in run 14). Ranges that are not write-watched, or lie alone, are
/// left to `writes`.
pub(crate) fn ask_ahead(ranges: &[(usize, usize)]) {
    ask_ahead_held(ranges, false);
}

/// [`ask_ahead`]; `held`: the caller holds everything ([`Asking::hold_all`]).
fn ask_ahead_held(ranges: &[(usize, usize)], held: bool) {
    // From trustno1-coder/VIctory-NVIDIA 5c604fec1: the standing asking
    // known before the pieces are sorted out (looked at again below).
    if is_kept() {
        return;
    }
    let mut pieces: Vec<(usize, usize)> = ranges
        .iter()
        // Not view memory known by its bits: the kernel would refuse the
        // asking (and, asked together with others, theirs).
        .filter(|r| r.0 < r.1 && !published(r.0, r.1) && !refused_as_view(r.0, r.1))
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        // Nor memory whose owner tells its writes (trustno1 59e7a0133).
        .filter(|&(first, last)| !owned(first, last))
        .collect();
    if pieces.len() < 2 {
        return;
    }
    pieces.sort_unstable();
    // The submission's one asking stands ([`ask_once`]): what it does not
    // hold is left to `writes`.
    if journal().kept {
        return;
    }
    let _all = (!held).then(Asking::hold_all);
    let (mut asked, mut written) = (Vec::new(), Vec::new());
    let mut runs = Vec::new();
    let gap = ahead_gap();
    let mut i = 0;
    while i < pieces.len() {
        let first = pieces[i].0;
        let mut last = pieces[i].1;
        let mut k = i + 1;
        #[cfg(feature = "diagnostics")]
        let mut between = 0;
        while k < pieces.len()
            && pieces[k].0 <= last + gap
            && last.max(pieces[k].1) - first <= AHEAD_MAX
        {
            #[cfg(feature = "diagnostics")]
            {
                between += pieces[k].0.saturating_sub(last);
            }
            last = last.max(pieces[k].1);
            k += 1;
        }
        #[cfg(feature = "diagnostics")]
        if k - i > 1 {
            BETWEEN.fetch_add((between * (PAGE >> 10)) as u64, std::sync::atomic::Ordering::Relaxed);
        }
        runs.push(i..k);
        i = k;
    }
    for (a, w) in spread_each(runs.len(), |r| {
        let _who = crate::host::clock::Who::of(crate::host::clock::who::SUB_RUNS);
        let (mut a, mut w) = (Vec::new(), Vec::new());
        ask_run(&pieces[runs[r].clone()], &mut a, &mut w);
        (a, w)
    }) {
        asked.extend(a);
        written.extend(w);
    }
    note_hot(&written);
    if port_journal() {
        // Renderer port #7: the pages noted shared, under their parts; then
        // the number and the ranges, alone (no shared holder with a lower
        // number is left by then).
        let now = note_shared(&written);
        let mut j = journal_mut();
        j.ahead_asked = now;
        j.ahead.set(asked);
        return;
    }
    let mut j = journal_mut();
    j.ahead_asked = next_asking();
    j.ahead.set(asked);
    let now = j.ahead_asked;
    for (page, parts) in written {
        j.notes.note(page, parts, now);
    }
}

/// Renderer port #7: notes `written` (pages and their parts) as found by an
/// asking with a number taken now, holding the journal shared and their
/// parts for writing; the number.
fn note_shared(written: &[(usize, u16)]) -> u64 {
    let j = journal();
    let mut held = j.notes.hold(shards_of_pages(written.iter().map(|w| w.0)), true);
    let now = next_asking();
    for &(page, parts) in written {
        held.note(page, parts, now);
    }
    port7_count(P7_SHARED_NOTES, 1);
    now
}

/// Whether the kernel would refuse to ask about `[start, end)` for its view
/// memory (renderer port #6): read-only by our hand, or known a view
/// ([`VIEWS`]). Such a range is left to [`writes`], which goes to the guards
/// at once; asked with others it failed their asking too, which was then
/// asked again by halves.
fn refused_as_view(start: usize, end: usize) -> bool {
    if !port_guard() || !light() {
        return false;
    }
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    let refused = PROTECTED.any(first, last) || VIEWS.any(first, last);
    if refused {
        port6_count(P6_NOT_ASKED, 1);
    }
    refused
}

/// Since the last frame line: the kernel askings that took a millisecond
/// or more, their microseconds, and the longest asking's. An asking walks
/// page tables, some ten microseconds for most ranges; in run 75 the 2,644
/// askings of a frame took 219 ms in the lines where the pass over the
/// heap's views ran long, 25-50 ms in the others. These numbers say
/// whether a few askings wait for something or all of them are slow.
#[cfg(feature = "diagnostics")]
static SLOW: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[cfg(feature = "diagnostics")]
fn slow(us: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if us >= 1000 {
        SLOW[0].fetch_add(1, Relaxed);
        SLOW[1].fetch_add(us, Relaxed);
    }
    SLOW[2].fetch_max(us, Relaxed);
}

/// [`SLOW`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn slow_asks() -> [u64; 3] {
    [0, 1, 2].map(|i| SLOW[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// Whether a thread asks, between a submission's askings, about the memory
/// they found written (`VICTORY_ASK_EARLY=<ms>` between its rounds; off
/// unless given: in run cpu-2 the submissions' own askings were none the
/// cheaper for its 650 a frame, 12 to 18 ms where 9 were).
///
/// An asking's cost is the pages it finds written and resets, some 1.4
/// microseconds each, and the title writes 7,000 a frame: the first
/// submission that refreshes its 174 MB heap stood 8 to 10 ms in one call
/// (session play-1125-0203). Asked a little at a time while the title
/// records, the same pages are in the journal when the submission comes, and
/// its own asking finds those written since.
///
/// Nothing is seen later than before: a page goes into the journal as found
/// written by an asking of its own number, as from any thread that asks, and
/// the submission still asks for itself. A page the title writes again after
/// such a round faults once more.
fn early() -> Option<std::time::Duration> {
    static EVERY: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        let ms = match std::env::var("VICTORY_ASK_EARLY") {
            Ok(v) => v.trim().parse::<f64>().unwrap_or(2.0),
            Err(_) => 0.0,
        };
        std::time::Duration::try_from_secs_f64(ms / 1000.0).ok().filter(|d| !d.is_zero())
    })
}

/// The pieces of memory (by [`EARLY_PIECE`] pages) that submissions' askings
/// found written lately: how many pages each, halved every round of 64.
static HOT: Mutex<BTreeMap<usize, u32>> = Mutex::new(BTreeMap::new());
/// The pieces asked in a round, at most.
const EARLY_MOST: usize = 24;
/// The pages of a piece: 2 MiB.
const EARLY_PIECE: usize = (2 << 20) / PAGE;
/// Told when a submission asked.
static HOT_MOVED: Condvar = Condvar::new();

/// Since the last frame line: pieces asked early, the microseconds of it.
static EARLY: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [`EARLY`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn early_asks() -> [u64; 2] {
    [0, 1].map(|i| EARLY[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// A submission's asking found `written` (pages).
fn note_hot(written: &[(usize, u16)]) {
    let Some(every) = early() else {
        return;
    };
    let mut hot = HOT.lock().unwrap_or_else(|e| e.into_inner());
    for (page, _) in written {
        let n = hot.entry(page / EARLY_PIECE).or_default();
        *n = (*n + 1).min(1 << 10);
    }
    HOT_MOVED.notify_one();
    drop(hot);
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("victory-ask-early".into()).spawn(move || ask_early(every));
    });
}

fn ask_early(every: std::time::Duration) {
    use std::sync::atomic::Ordering::Relaxed;
    // So many rounds without a submission's asking: wait for one.
    const IDLE: u32 = 100;
    let mut round = 0u32;
    let mut idle = 0;
    let mut last = 0u64;
    loop {
        std::thread::sleep(every);
        let pieces: Vec<usize> = {
            let mut hot = HOT.lock().unwrap_or_else(|e| e.into_inner());
            let now = ASKED.load(Relaxed);
            idle = if now == last { idle + 1 } else { 0 };
            while idle > IDLE {
                hot = HOT_MOVED.wait(hot).unwrap_or_else(|e| e.into_inner());
                idle = 0;
            }
            round += 1;
            if round.is_multiple_of(64) {
                hot.retain(|_, n| {
                    *n /= 2;
                    *n > 0
                });
            }
            // The most written: a piece with a few pages is as dear to ask as
            // one with many.
            let mut most: Vec<(u32, usize)> = hot.iter().filter(|h| *h.1 >= 16).map(|(&p, &n)| (n, p)).collect();
            most.sort_unstable_by(|a, b| b.cmp(a));
            most.into_iter().take(EARLY_MOST).map(|(_, p)| p).collect()
        };
        let began = std::time::Instant::now();
        let mut asked = 0;
        for piece in pieces {
            // (A submission's asking stands: what it holds is answered from
            // the journal, and costs nothing here.)
            if published(piece * EARLY_PIECE * PAGE, (piece + 1) * EARLY_PIECE * PAGE) {
                continue;
            }
            asked += 1;
            let _ = writes(piece * EARLY_PIECE * PAGE, (piece + 1) * EARLY_PIECE * PAGE, false);
        }
        EARLY[0].fetch_add(asked, Relaxed);
        EARLY[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
        last = ASKED.load(Relaxed);
    }
}

/// The submission's refreshes are done: `writes` asks the kernel again.
pub(crate) fn ask_ahead_done() {
    // From trustno1-coder/VIctory-NVIDIA 5c604fec1: standing, nothing to do.
    if is_kept() {
        if port_journal() {
            port7_count(P7_SKIPPED, 1);
        }
        return;
    }
    // Renderer port #7: nothing to change is seen shared.
    if port_journal() {
        let j = journal();
        if j.kept || j.ahead.ranges.is_empty() {
            port7_count(P7_SKIPPED, 1);
            return;
        }
    }
    let mut j = journal_mut();
    if !j.kept {
        j.ahead.clear();
    }
}

/// Whether a submission asks the kernel once, before its first refresh,
/// about every range its lists refresh (`VICTORY_ASK_ONCE=1`; off by
/// default).
///
/// A submission's refreshes are done in groups, between the title's own
/// buffer copies (each copy flushes the refreshes recorded before it), and
/// every group asked the kernel again: 2,644 askings a frame, 70 a
/// submission. With the switch the journal answers all of them from one
/// asking made when the submission starts.
///
/// What changes: memory the title's other threads write while the
/// submission is being prepared is seen by the next submission's asking,
/// not by this one's later groups. What this submission's lists read was
/// written before they were submitted, so before the asking. Our own
/// writes into title memory while preparing are told to the journal
/// ([`wrote`]) or end the asking ([`ask_once_end`]).
pub(crate) fn once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default since run 81 (with card buffers: 375-450 ms a frame
    // against 573-647, the picture unchanged over four minutes);
    // `VICTORY_ASK_ONCE=0` asks per range, as before.
    *ON.get_or_init(|| std::env::var_os("VICTORY_ASK_ONCE").is_none_or(|v| v != "0"))
}

/// With [`once`]: asks about `ranges` (everything a submission's lists
/// refresh) as [`ask_ahead`] does, and lets that asking stand until
/// [`ask_once_end`].
pub(crate) fn ask_once(ranges: &[(usize, usize)]) {
    if !once() {
        return;
    }
    let mut spent = crate::timeline::span("asking: ahead");
    ask_once_done();
    if empty_fast() && nothing_for_the_kernel(ranges) {
        clear_unkept_ahead();
        crate::host::clock::asking_skipped();
        spent.end();
        return;
    }
    // Both parts under one hold of everything: a second hold waited for the
    // other threads' askings again (0.5 ms a time, run fills-ab3), and no
    // other asking comes between the two parts. (`hold_ranges`: one hold of
    // the ranges it asks about, for both parts.)
    // (`VICTORY_ASK_REST_ONE`: and the gaps between ranges alone that the
    // rest asks across, `gather::rest_bridges`.)
    let pages = hold_ranges().then(|| if gather::rest_one() { held_with_rest_bridges(ranges) } else { held_pages(ranges) });
    let bridgeable = pages.clone();
    let _all = match pages {
        Some(pages) => Holding::Ranges(Askings::hold(pages)),
        None => Holding::All(Asking::hold_all()),
    };
    ask_ahead_held(ranges, true);
    spent.next("asking: the rest");
    ask_rest_within(ranges, true, bridgeable.as_deref(), None);
    spent.end();
}

/// Whether a submission's one asking ([`ask_once`]) holds only the pages it
/// asks about, not everything (`VICTORY_ASK_HOLD_RANGES=1`; off by default).
///
/// Held whole, the asking first waited for every other thread's asking to end
/// (a texture's refresh, the heaps' records, a fault's guard), of any memory,
/// and kept them all waiting until it was done: the kernel's answers for the
/// submission are some 12 calls, 0.5 ms on average and several ms for the
/// world's big submission. Held by its ranges, it waits only for askings of
/// the same pages, and others of other memory go on beside it. What it asks
/// and notes is the same: both parts of it are under the one hold, which
/// covers every range either part asks about (the pages of all of
/// `ranges`), so no other asking of any of them comes between; askings of
/// other pages note other pages, each under a number of its own.
fn hold_ranges() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_ASK_HOLD_RANGES"))
}

/// The pages of `ranges` (byte ranges), in order, those closer than
/// [`ahead_gap`] joined with the pages between (which [`ask_ahead`] asks
/// about with them): what [`ask_once`] holds with [`hold_ranges`].
fn held_pages(ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
    held_pages_within(ranges, ahead_gap())
}

/// [`held_pages`] and the gaps the rest of the asking walks between ranges
/// alone (`VICTORY_ASK_REST_ONE`, [`gather::rest_bridges`]), in order, none
/// touching another.
fn held_with_rest_bridges(ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut pieces: Vec<(usize, usize)> = ranges
        .iter()
        .filter(|r| r.0 < r.1 && !published(r.0, r.1) && !refused_as_view(r.0, r.1))
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        .filter(|&(first, last)| !owned(first, last))
        .collect();
    pieces.sort_unstable();
    let mut all = held_pages(ranges);
    all.extend(gather::rest_bridges(&pieces, ahead_gap()));
    let mut out: Vec<(usize, usize)> = Vec::new();
    for (first, last) in merged(all) {
        match out.last_mut() {
            Some(held) if first <= held.1 => held.1 = held.1.max(last),
            _ => out.push((first, last)),
        }
    }
    out
}

fn held_pages_within(ranges: &[(usize, usize)], gap: usize) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for (first, last) in merged(ranges.iter().filter(|r| r.0 < r.1).map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE))).collect()) {
        match out.last_mut() {
            // (Touching ones too: `Askings` takes ranges that do not touch.)
            Some(held) if first <= held.1 + gap => held.1 = held.1.max(last),
            _ => out.push((first, last)),
        }
    }
    out
}

/// Whether a submission's asking ([`ask_once`], [`ask_more`]) that has
/// nothing for the kernel is skipped before it holds anything or takes the
/// journal alone (`VICTORY_ASK_EMPTY_FAST=1`; off by default).
///
/// What it was: every submission's asking held everything
/// ([`Asking::hold_all`]), so it first waited for every other thread's asking
/// to end (of any memory, a guard's protection changes included), then took
/// the journal alone two or three times, even when each of its ranges was
/// view memory known by its bits ([`published`], [`refused_as_view`]) or
/// memory its owner tells ([`owned`]): ranges both parts of the asking leave
/// to [`writes`] untouched. The submit clock (`VICTORY_SUBMIT_CLOCK`) saw
/// 7 ms a frame in "asking the write watch" with 0.05 ms of it in the
/// kernel (14 askings over 1 MB a frame on the submitting thread).
///
/// What is the same: the same ranges are looked at with the same tests,
/// only before the hold instead of under it (those bits are not kept by the
/// hold either: a fault may clear one at any time, under it or not). When
/// none is left, what the asking would end with is what it ends with: no
/// asking standing, nothing held ahead, nothing noted; every range is left
/// to [`writes`], which asks the kernel, or the guards, for it.
fn empty_fast() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_ASK_EMPTY_FAST"))
}

/// Whether neither part of an asking of `ranges` ([`ask_ahead_held`],
/// [`ask_rest`]) would ask the kernel about anything: no range is left once
/// those known by their bits, refused as views and told by their owner are
/// left out; or one alone, which this thread's kernel refused (as
/// [`kernel_written`] answers it, without a call).
fn nothing_for_the_kernel(ranges: &[(usize, usize)]) -> bool {
    let mut left = ranges
        .iter()
        .filter(|r| r.0 < r.1 && !published(r.0, r.1) && !refused_as_view(r.0, r.1))
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        .filter(|&(first, last)| !owned(first, last));
    match (left.next(), left.next()) {
        (None, _) => true,
        // (`ask_ahead_held` leaves a piece alone to `ask_rest`, which asks
        // the kernel about it unless refused.)
        (Some(one), None) => keep_refusals() && refusals(|r| r.contains(&one)),
        _ => false,
    }
}

/// What an asking with nothing for the kernel ends with ([`ask_rest`]):
/// nothing held ahead. (No asking stands: [`ask_once_end`] came first.)
fn clear_unkept_ahead() {
    if journal().ahead.ranges.is_empty() {
        return;
    }
    let mut j = journal_mut();
    if !j.kept {
        j.ahead.clear();
    }
}

/// What [`ask_once`] holds while it asks.
enum Holding {
    #[allow(dead_code)]
    All(Asking),
    #[allow(dead_code)]
    Ranges(Askings),
}

// From readmet3xt-lab/foxhound 1af17abf3 (trustno1-coder/VIctory-NVIDIA edbf86e8).
/// `VICTORY_ASK_FIRST=1` (off by default; with [`once`]): a submission's one
/// asking is begun as soon as the submission has the lock, on a thread kept
/// for it ([`ask_first`]), beside the planning of the steps done on the card
/// and the look at the flights in the air; the submission waits for it where
/// it asked before, and asks for more there if it has to ([`ask_more`]).
///
/// Why: the asking is the kernel resetting the pages found written, 4 to 5
/// ms a frame on the thread a frame waits for, and it reads nothing the
/// steps before it make (session 2026-11-28 00:45: 4.3 to 5.4 ms of asking,
/// 5.8 to 18.5 ms of planning ahead of it, a frame).
///
/// What changes: the asking is made a few hundred microseconds earlier in
/// the submission. Memory the title's other threads write in that time is
/// seen by the next submission's asking, as what they write while the
/// refreshes run is today ([`once`]); what this submission's lists read was
/// written before they were submitted. What does not change: after a wait
/// for flights (what they landed is title memory written) the asking is made
/// again, whole, where it was made before; and the ranges of the list of
/// steps done on the card, which is made after the asking was begun, are
/// asked there.
pub(crate) fn first() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| once() && std::env::var_os("VICTORY_ASK_FIRST").is_some_and(|v| v == "1"))
}

/// A submission's one asking, begun by [`ask_first`]: whether it is made.
pub(crate) struct AskedFirst(std::sync::Arc<FirstDone>);

/// When an asking begun by [`ask_first`] was made (`None`: not yet), and
/// whether it is, read with no lock.
pub(crate) struct FirstDone {
    made: Mutex<Option<std::time::Instant>>,
    told: Condvar,
    is_made: std::sync::atomic::AtomicBool,
}

impl FirstDone {
    fn new() -> FirstDone {
        FirstDone { made: Mutex::new(None), told: Condvar::new(), is_made: std::sync::atomic::AtomicBool::new(false) }
    }

    fn set(&self) {
        *self.made.lock().unwrap_or_else(|e| e.into_inner()) = Some(std::time::Instant::now());
        self.is_made.store(true, std::sync::atomic::Ordering::Release);
        self.told.notify_all();
    }
}

/// Microseconds the submitting thread spins for an asking begun ahead
/// before it sleeps ([`AskedFirst::wait`]; `VICTORY_ASK_FIRST_SPIN=<us>`, at
/// most 2000; 0 or unset: it sleeps at once, as before). The submit clock
/// tells how long the thread took to wake after the asking was made
/// ("waking"): what spinning can save.
fn first_spin() -> std::time::Duration {
    static US: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    std::time::Duration::from_micros(
        *US.get_or_init(|| std::env::var("VICTORY_ASK_FIRST_SPIN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0).min(2000)),
    )
}

impl AskedFirst {
    /// Whether that asking is made already (or has given up): a wait would
    /// return at once (`crate::host`'s `VICTORY_ASK_SHADE` counts it).
    pub(crate) fn is_made(&self) -> bool {
        self.0.is_made.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Until that asking is made (or has given up: [`ask_more`] finds out).
    pub(crate) fn wait(self) {
        let done = &*self.0;
        if done.is_made.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        let began = std::time::Instant::now();
        let spin = first_spin();
        if !spin.is_zero() {
            while began.elapsed() < spin && !done.is_made.load(std::sync::atomic::Ordering::Acquire) {
                std::hint::spin_loop();
            }
        }
        let mut made = done.made.lock().unwrap_or_else(|e| e.into_inner());
        while made.is_none() {
            made = done.told.wait(made).unwrap_or_else(|e| e.into_inner());
        }
        let now = std::time::Instant::now();
        let wake = made.map_or(0, |at| now.saturating_duration_since(at).as_nanos() as u64);
        drop(made);
        crate::host::clock::first_waited(now.duration_since(began).as_nanos() as u64, wake);
    }
}

/// [`ask_once`] of `ranges`, begun on the thread kept for it ([`first`]);
/// here and now if there is no such thread.
pub(crate) fn ask_first(ranges: Vec<(usize, usize)>) -> AskedFirst {
    // (An asking begun before the lock, [`ask_pre`], stops at its next piece.)
    FIRST_BEGUN.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    if pre_ahead() {
        RECENT.lock().unwrap_or_else(|e| e.into_inner()).asked(crate::frame::current(), &ranges);
    }
    let done = std::sync::Arc::new(FirstDone::new());
    let told = done.clone();
    let begun = std::time::Instant::now();
    let job: AskJob = Box::new(move || {
        let started = std::time::Instant::now();
        // (However it ends, the submission that waits goes on: where no
        // asking stands it makes its own.)
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| ask_once(&ranges)));
        crate::host::clock::first_ran(
            started.saturating_duration_since(begun).as_nanos() as u64,
            started.elapsed().as_nanos() as u64,
        );
        told.set();
    });
    asker_run(job);
    AskedFirst(done)
}

/// A job for the thread kept for the submissions' askings.
type AskJob = Box<dyn FnOnce() + Send>;

/// `job` on the thread kept for the submissions' askings, after those given
/// it before (`crate::host::pipe`'s guarding ahead, `VICTORY_PIPE_GUARD`):
/// one after the other with the askings, never beside them. Here and now if
/// there is no such thread.
pub(crate) fn on_asker(job: Box<dyn FnOnce() + Send>) {
    asker_run(job);
}

/// `job` on the thread kept for the submissions' askings ([`ask_first`],
/// [`ask_pre`]), after those given it before; here and now if there is no
/// such thread.
fn asker_run(job: AskJob) {
    static THREAD: std::sync::OnceLock<Option<Mutex<std::sync::mpsc::Sender<AskJob>>>> = std::sync::OnceLock::new();
    let thread = THREAD.get_or_init(|| {
        let (send, jobs) = std::sync::mpsc::channel::<AskJob>();
        std::thread::Builder::new()
            .name("victory-ask".into())
            .spawn(move || {
                crate::cores::keep_helper_on_fast_cores("victory-ask");
                // (Its askings and waits told apart on the submit clock.)
                crate::host::clock::mark_asker();
                // (The submitting thread waits for it: above normal as that thread is, unless
                // `VICTORY_HELPER_PRIORITY` says what our helpers run at.)
                if std::env::var_os("VICTORY_HELPER_PRIORITY").is_none() {
                    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL};
                    // SAFETY: this thread's own priority.
                    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
                }
                jobs.into_iter().for_each(|job| {
                    let _timed = crate::host::pipe::Timer::begin(crate::host::pipe::ASKER, None);
                    job()
                })
            })
            .ok()
            .map(|_| Mutex::new(send))
    });
    match thread {
        Some(send) => {
            if let Err(job) = send.lock().unwrap_or_else(|e| e.into_inner()).send(job) {
                (job.0)();
            }
        }
        None => job(),
    }
}

/// `VICTORY_ASK_PRE=1` (off by default; with [`first`]): a submission's
/// ranges are asked about once more, earlier, on the thread kept for its
/// asking ([`ask_pre`]): as the submission comes in, before it waits for the
/// submission lock, the flights in the air and the frame limit.
///
/// Why: the asking begun beside the first steps ([`first`]) ran 9 to 9.8 ms a
/// frame (550 kernel askings, 8 ms of it in the kernel), and the submitting
/// thread waited 7 to 8 ms of that for it: it is begun only a millisecond or
/// two before it is needed, while the same thread spends 14 to 17 ms a frame
/// waiting for the lock and the frame limit before it. Most of an asking's
/// cost is the pages it finds written and resets (a few microseconds each,
/// see [`ahead_gap`]); the pages found here are reset and noted here, and the
/// submission's own asking finds only those written since.
///
/// What it changes: nothing of what is seen. This asking does not stand (no
/// refresh is answered from it, [`ask_once`] still makes the submission's,
/// where and when it did); it only notes in the journal, under a number of
/// its own, the pages the kernel found written, as any other thread's asking
/// of the same pages does ([`writes`]), each piece held while it is asked and
/// noted. It stops at its next piece once the submission's own asking is
/// begun ([`FIRST_BEGUN`]), so that one is not kept waiting behind it for
/// more than one piece ([`PRE_PIECE`]).
///
/// `VICTORY_ASK_PRE=2` ([`pre_ahead`]): also the ranges the submissions of
/// the last frame asked about. Measured with `=1` (run w2-pre): of 22
/// askings before the lock a frame, 20 stopped short within a piece or two:
/// most submissions find no wait before their own asking, and the few that
/// wait (the frame limit, 15 ms a frame) are small, so their own ranges are
/// done long before the wait is. Those waits are where the asking of the big
/// submission that follows could be made ahead; its ranges are not known yet,
/// but a frame's submissions refresh much the same memory as the frame
/// before's. Asking about memory nobody refreshes now costs only the walk,
/// and misses nothing either way (what it finds is noted, as above).
pub(crate) fn pre() -> bool {
    pre_mode() > 0
}

/// `VICTORY_ASK_PRE`'s value: 0 off, 1 the submission's own ranges, 2 those
/// and the last frame's ([`pre_ahead`]).
fn pre_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        if !first() {
            return 0;
        }
        match std::env::var("VICTORY_ASK_PRE").ok().as_deref().map(str::trim) {
            None | Some("0") | Some("") => 0,
            Some("2") => 2,
            Some(_) => 1,
        }
    })
}

/// With `VICTORY_ASK_PRE=2`: an asking before the lock asks about the ranges
/// of the submissions' own askings of the last frame too.
fn pre_ahead() -> bool {
    pre_mode() == 2
}

/// The byte ranges the submissions' own askings asked about ([`ask_first`]),
/// with [`pre_ahead`]: the frame they were in, that frame's (joined where
/// they touch), and the frame's before.
struct Recent {
    frame: u64,
    this: Vec<(usize, usize)>,
    last: Option<std::sync::Arc<Vec<(usize, usize)>>>,
}

static RECENT: Mutex<Recent> = Mutex::new(Recent { frame: 0, this: Vec::new(), last: None });

/// So many ranges kept for a frame before they are joined.
const RECENT_MOST: usize = 1 << 14;

impl Recent {
    /// `ranges` asked about in frame `frame`.
    fn asked(&mut self, frame: u64, ranges: &[(usize, usize)]) {
        if frame != self.frame {
            self.last = Some(std::sync::Arc::new(merged(std::mem::take(&mut self.this))));
            self.frame = frame;
        }
        self.this.extend(ranges.iter().filter(|r| r.0 < r.1));
        if self.this.len() > RECENT_MOST {
            self.this = merged(std::mem::take(&mut self.this));
        }
    }
}

/// Submissions' own askings begun ([`ask_first`]), ever: an asking begun
/// before one ([`ask_pre`]) stops when this has moved.
static FIRST_BEGUN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The most an asking begun before the lock asks about in one kernel call
/// (pages): 16 MiB, some 10 to 100 microseconds, what the submission's own
/// asking may wait for it.
const PRE_PIECE: usize = (16 << 20) / PAGE;

/// With [`pre`]: `ranges` (byte ranges a submission refreshes) asked about on
/// the thread kept for the submissions' askings, as soon as it is free.
pub(crate) fn ask_pre(ranges: Vec<(usize, usize)>) {
    if !pre() {
        return;
    }
    let at = FIRST_BEGUN.load(std::sync::atomic::Ordering::Acquire);
    // (`VICTORY_ASK_PRE=2`: and the last frame's.)
    let before = pre_ahead().then(|| RECENT.lock().unwrap_or_else(|e| e.into_inner()).last.clone()).flatten();
    asker_run(Box::new(move || {
        let mut ranges = ranges;
        if let Some(before) = before {
            ranges.extend(before.iter().copied());
        }
        let started = std::time::Instant::now();
        crate::host::clock::pre_asking(true);
        let cut = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pre_ask(&ranges, at).1)).unwrap_or(true);
        crate::host::clock::pre_asking(false);
        crate::host::clock::pre_ran(started.elapsed().as_nanos() as u64, cut);
    }));
}

/// The pieces an asking before the lock asks about: `ranges` (byte ranges)
/// as [`ask_ahead`] joins them (what the kernel watches and is asked about),
/// a lone one too, each cut to at most [`PRE_PIECE`] pages; with, for each
/// piece, the ranges (pages) it was joined from, cut to it.
fn pre_pieces(ranges: &[(usize, usize)]) -> Vec<((usize, usize), Vec<(usize, usize)>)> {
    let mut pieces: Vec<(usize, usize)> = ranges
        .iter()
        .filter(|r| r.0 < r.1 && !published(r.0, r.1) && !refused_as_view(r.0, r.1))
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        .filter(|&(first, last)| !owned(first, last))
        .collect();
    pieces.sort_unstable();
    let gap = ahead_gap();
    let mut out = Vec::new();
    let mut i = 0;
    while i < pieces.len() {
        let first = pieces[i].0;
        let mut last = pieces[i].1;
        let mut k = i + 1;
        while k < pieces.len() && pieces[k].0 <= last + gap && last.max(pieces[k].1) - first <= AHEAD_MAX {
            last = last.max(pieces[k].1);
            k += 1;
        }
        let mut from = first;
        while from < last {
            let to = (from + PRE_PIECE).min(last);
            let parts: Vec<(usize, usize)> =
                pieces[i..k].iter().filter(|p| p.0 < to && from < p.1).map(|p| (p.0.max(from), p.1.min(to))).collect();
            if !parts.is_empty() {
                out.push(((from, to), parts));
            }
            from = to;
        }
        i = k;
    }
    out
}

/// The pages of an asking found written, noted under a number of its own
/// (renderer port #7: shared, as [`note_shared`] notes them).
fn note_found(written: &[(usize, u16)]) {
    if written.is_empty() {
        return;
    }
    if port_journal() {
        note_shared(written);
        return;
    }
    let mut j = journal_mut();
    let now = next_asking();
    for &(page, parts) in written {
        j.notes.note(page, parts, now);
    }
}

/// [`ask_pre`]'s asking, begun when [`FIRST_BEGUN`] was `at`: each piece
/// held, asked about and what it found noted, until the submission's own
/// asking is begun. The kernel askings made, and whether it stopped short.
fn pre_ask(ranges: &[(usize, usize)], at: u64) -> (usize, bool) {
    let cut = || FIRST_BEGUN.load(std::sync::atomic::Ordering::Acquire) != at;
    if !once() || cut() {
        return (0, true);
    }
    let mut asked = 0;
    let _who = crate::host::clock::Who::of(crate::host::clock::who::PRE);
    for ((first, last), parts) in pre_pieces(ranges) {
        if cut() {
            return (asked, true);
        }
        // Held until what it found is noted: no other asking of these pages
        // comes between (it would be told they were not written).
        let _held = Asking::hold(first, last);
        asked += 1;
        if let Some(pages) = kernel_written(first, last) {
            note_found(&pages);
            continue;
        }
        // Across two reservations, or into memory not watched: the ranges
        // it was joined from, each alone (one refused is left to the
        // submission's own asking).
        if parts.len() > 1 {
            for (a, b) in parts {
                asked += 1;
                if let Some(pages) = kernel_written(a, b) {
                    note_found(&pages);
                }
            }
        }
    }
    (asked, false)
}

/// After [`ask_first`] was waited for: asks about what of `ranges` the
/// asking that stands does not hold, and it stands on; all of them, as
/// [`ask_once`] does, if none stands (the first found nothing to hold, or
/// gave up). Whether anything was asked.
pub(crate) fn ask_more(ranges: &[(usize, usize)]) -> bool {
    if !once() {
        return false;
    }
    // The ranges the asking that stands does not hold (`None`: none stands).
    let unheld: Option<Vec<(usize, usize)>> = {
        let j = journal();
        j.kept.then(|| {
            ranges
                .iter()
                .copied()
                .filter(|&(start, end)| start < end && !j.ahead.holds(start / PAGE, end.div_ceil(PAGE)))
                .collect()
        })
    };
    let Some(unheld) = unheld else {
        ask_once(ranges);
        return true;
    };
    // (Outside the journal's lock: `published` has locks of its own.)
    if unheld.iter().all(|&(start, end)| published(start, end) || refused_as_view(start, end)) {
        return false;
    }
    // (`ask_rest` asks the kernel only about what the asking ahead does not
    // hold: with nothing of that for it, it would only set the same again.)
    if empty_fast() && nothing_for_the_kernel(&unheld) {
        crate::host::clock::asking_skipped();
        return false;
    }
    ask_rest(ranges, false);
    true
}

/// [`ask_once`] after its [`ask_ahead`]: what that left to `writes`, and the
/// asking stands.
fn ask_rest(ranges: &[(usize, usize)], held: bool) {
    ask_rest_within(ranges, held, None, None);
}

/// [`ask_more`] after an asking made ahead was installed for a submission
/// some of whose lists may have been put in the line after that asking was
/// begun (`crate::host::pipe`, `VICTORY_ASK_LEAD`): of `ranges` (all the
/// submission refreshes) only the pages the asking that stands does not
/// hold are asked (not each whole range a part of which it lacks), and every
/// range of `fresh` (those such lists refresh) is asked whole, held or not:
/// what the title wrote for them before it submitted them may be after the
/// asking that stands. All of `ranges`, as [`ask_once`] does, if none
/// stands. Whether anything was asked.
pub(crate) fn ask_more_exact(ranges: &[(usize, usize)], fresh: &[(usize, usize)]) -> bool {
    if !once() {
        return false;
    }
    let pieces: Option<Vec<(usize, usize)>> = {
        let j = journal();
        j.kept.then(|| exact_pieces(&j.ahead, ranges, fresh).into_iter().map(|(a, b)| (a * PAGE, b * PAGE)).collect())
    };
    let Some(pieces) = pieces else {
        ask_once(ranges);
        return true;
    };
    if pieces.iter().all(|&(start, end)| published(start, end) || refused_as_view(start, end)) {
        return false;
    }
    if empty_fast() && nothing_for_the_kernel(&pieces) {
        crate::host::clock::asking_skipped();
        return false;
    }
    ask_rest_within(ranges, false, None, Some(fresh));
    true
}

/// [`ask_more_exact`]'s page ranges to ask: those of `ranges` (byte ranges)
/// that `held` does not hold, piece by piece, and those of `fresh` whole.
fn exact_pieces(held: &Ahead, ranges: &[(usize, usize)], fresh: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for &(start, end) in ranges {
        if start < end {
            unheld_pieces(held, start / PAGE, end.div_ceil(PAGE), &mut out);
        }
    }
    out.extend(fresh.iter().filter(|r| r.0 < r.1).map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE))));
    out
}

/// The pieces of pages `[first, last)` none of `held`'s ranges covers, in
/// order, added to `out`.
fn unheld_pieces(held: &Ahead, first: usize, last: usize, out: &mut Vec<(usize, usize)>) {
    // (Those whose furthest end so far is at `first` or before cover nothing of it.)
    let from = held.most.partition_point(|&m| m <= first);
    let mut at = first;
    for &(a, b) in &held.ranges[from..] {
        if a >= last || at >= last {
            break;
        }
        if b <= at {
            continue;
        }
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
    }
    if at < last {
        out.push((at, last));
    }
}

/// [`ask_rest`]; `bridgeable`: with `VICTORY_ASK_REST_ONE`, the page ranges
/// the caller holds (in order), which alone ranges may be asked across;
/// `None`: everything is held.
/// `exact` ([`ask_more_exact`]): the pages of a range the asking held do not
/// cover are asked piece by piece, and the ranges of `exact` whole.
fn ask_rest_within(ranges: &[(usize, usize)], held: bool, bridgeable: Option<&[(usize, usize)]>, exact: Option<&[(usize, usize)]>) {
    let _all = (!held).then(Asking::hold_all);
    let mut ahead = {
        let mut j = journal_mut();
        j.ahead.take()
    };
    // `ask_ahead` leaves a range that lies alone to `writes`, which asks
    // once per flush: with one asking for the submission that was every
    // such range asked again at each of its 70 flushes (run 76: 2,300
    // askings a frame with the switch on, as without it). They are asked
    // here, once; what is not write-watched stays with `writes`.
    let mut written = Vec::new();
    // Those not held by an asking ahead.
    let mut alone_ranges: Vec<(usize, usize)> = Vec::new();
    let mut held_ahead = Ahead::new();
    held_ahead.set(std::mem::take(&mut ahead));
    if let Some(fresh) = exact {
        for (first, last) in exact_pieces(&held_ahead, ranges, fresh) {
            if published(first * PAGE, last * PAGE) || refused_as_view(first * PAGE, last * PAGE) {
                continue;
            }
            if owned(first, last) {
                owned_check::skipped(first, last);
            } else {
                alone_ranges.push((first, last));
            }
        }
    }
    for &(start, end) in if exact.is_some() { &[][..] } else { ranges } {
        if start >= end || published(start, end) || refused_as_view(start, end) {
            continue;
        }
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        // (Nor memory whose owner tells its writes.)
        if !held_ahead.holds(first, last) {
            if owned(first, last) {
                owned_check::skipped(first, last);
            } else {
                alone_ranges.push((first, last));
            }
        }
    }
    let alone_ranges = not_in_another(alone_ranges);
    let mut ahead = held_ahead.take();
    // `VICTORY_ASK_REST_ONE`: on this thread, those close together and held
    // between as one asking (`gather`).
    let answers = if gather::rest_one() {
        gather::ask_alone(&alone_ranges, if held { bridgeable } else { None })
    } else {
        spread_each(alone_ranges.len(), |r| {
            let (first, last) = alone_ranges[r];
            let _who = crate::host::clock::Who::of(crate::host::clock::who::SUB_ALONE);
            #[cfg(feature = "diagnostics")]
            let asking = std::time::Instant::now();
            let found = kernel_written(first, last);
            #[cfg(feature = "diagnostics")]
            alone(first * PAGE, last * PAGE, found.as_ref().map_or(0, Vec::len), asking.elapsed());
            found
        })
    };
    for (&(first, last), found) in alone_ranges.iter().zip(answers) {
        if let Some(pages) = found {
            written.extend(pages);
            ahead.push((first, last));
        }
    }
    // (`exact`: pieces asked beside what was held join it, so a range made
    // of both is held whole, as `asked` and `writes` look for it.)
    if exact.is_some() {
        ahead = merged(ahead);
    }
    note_hot(&written);
    // A number of its own, and the one this asking stands under: between
    // the two parts another thread may have asked about a range of the
    // second, copied it, and the title written it since. Under the first
    // part's number that write was older than the copy, and never copied.
    if port_journal() {
        // Renderer port #7: noted shared first (see `ask_ahead_held`).
        let now = note_shared(&written);
        let mut j = journal_mut();
        j.ahead_asked = now;
        set_kept(&mut j, !ahead.is_empty());
        j.ahead.set(ahead);
        return;
    }
    let mut j = journal_mut();
    let now = next_asking();
    j.ahead_asked = now;
    for (page, parts) in written {
        j.notes.note(page, parts, now);
    }
    set_kept(&mut j, !ahead.is_empty());
    j.ahead.set(ahead);
}

/// Diagnostics: the ranges a submission's asking asks about alone
/// ([`ask_rest`]), by (start, end): askings, 64 KiB pages found written,
/// microseconds.
#[cfg(feature = "diagnostics")]
static ALONE: Mutex<Option<std::collections::HashMap<(usize, usize), (u64, u64, u64)>>> = Mutex::new(None);

#[cfg(feature = "diagnostics")]
fn alone(start: usize, end: usize, pages: usize, took: std::time::Duration) {
    let mut all = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let e = all.get_or_insert_with(Default::default).entry((start, end)).or_default();
    *e = (e.0 + 1, e.1 + pages as u64, e.2 + took.as_micros() as u64);
}

/// Diagnostics, for the frame lines: [`ALONE`] per frame, the busiest.
#[cfg(feature = "diagnostics")]
pub(crate) fn alone_line(frames: f64) {
    let all = ALONE.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    if all.is_empty() {
        return;
    }
    let (n, pages, us) = all.values().fold((0, 0, 0), |s, v| (s.0 + v.0, s.1 + v.1, s.2 + v.2));
    let mut all: Vec<_> = all.into_iter().collect();
    all.sort_unstable_by_key(|(_, v)| std::cmp::Reverse(v.2));
    let top: Vec<String> = all
        .iter()
        .take(12)
        .map(|((s, e), (k, p, u))| {
            format!("{s:#x}+{:#x} {:.1}x {:.1} pages {:.2} ms", e - s, *k as f64 / frames, *p as f64 / frames, *u as f64 / 1e3 / frames)
        })
        .collect();
    let between = BETWEEN.swap(0, std::sync::atomic::Ordering::Relaxed);
    tracing::info!(
        "ranges a submission's asking asks about alone, per frame: {:.1} askings of {} ranges, {:.1} pages of 64 KiB found written, \
         {:.2} ms; {:.1} MB that nobody asked for between those asked about together (VICTORY_ASK_NEAR); the costliest: {}",
        n as f64 / frames,
        all.len(),
        pages as f64 / frames,
        us as f64 / 1e3 / frames,
        between as f64 / 1024.0 / frames,
        top.join("; ")
    );
}

/// The submission's one asking stands no longer: title memory was written
/// in a way the journal was not told (counted first, for an asking made
/// early, [`next`]), or its refreshes are done.
pub(crate) fn ask_once_end() {
    next::UNTOLD.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    ask_once_done();
}

/// [`ask_once_end`] where nothing was written that the journal was not told:
/// the submission's refreshes are done, or another asking takes its place.
pub(crate) fn ask_once_done() {
    // From trustno1-coder/VIctory-NVIDIA 5c604fec1: none standing, no lock.
    if !is_kept() {
        if port_journal() {
            port7_count(P7_SKIPPED, 1);
        }
        return;
    }
    // Renderer port #7: none standing is seen shared.
    if port_journal() && !journal().kept {
        port7_count(P7_SKIPPED, 1);
        return;
    }
    let mut j = journal_mut();
    if j.kept {
        set_kept(&mut j, false);
        j.ahead.clear();
    }
}

/// From trustno1-coder/VIctory-NVIDIA 59e7a0133. Page ranges `(first, last)`
/// of memory of ours that only its owner writes, and whose owner tells every
/// write ([`owner_wrote`]): the kernel is not asked about them, the journal
/// alone answers.
///
/// The arenas of title memory by address (`crate::memory`) are such memory:
/// 64 MiB each, and every list that reaches them refreshes all of them whole.
/// Asked of the kernel that was 5-9 GB of page tables walked a frame,
/// 6.5-11 ms of the submitting thread (upstream, i7-13700K), to find the few
/// pages `crate::memory` itself had just written.
static OWNED: RwLock<Vec<(usize, usize)>> = RwLock::new(Vec::new());

/// Whether memory of ours is taken out of the kernel's askings when its
/// owner tells its writes (`VICTORY_MEMORY_OWNED=1`; off by default here,
/// on upstream: the kernel is asked, as before).
fn owned_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MEMORY_OWNED").is_some_and(|v| v == "1"))
}

/// `[start, start + len)` (whole pages) is written by its owner alone from
/// here on, and every write of it is told with [`owner_wrote`], after the
/// bytes are in. Whether it was taken: if not, the kernel goes on answering.
pub(crate) fn own(start: usize, len: usize) -> bool {
    // (`VICTORY_MEMORY_OWNED_CHECK=1` with the switch off: remembered, to
    // count what owning it would leave out.)
    owned_check::would(start, len);
    owned_on() && own_always(start, len)
}

/// Whether anything was [`own`]ed (or [`own_always`]ed): with nothing, no
/// asking looks at [`OWNED`].
static OWNED_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// [`own`] whatever `VICTORY_MEMORY_OWNED` says: for memory whose own switch
/// asked for it (`crate::arena`, `VICTORY_ARENA_UPLOAD=1`).
pub(crate) fn own_always(start: usize, len: usize) -> bool {
    if len == 0 || !start.is_multiple_of(PAGE) || !len.is_multiple_of(PAGE) {
        return false;
    }
    let mut owned = OWNED.write().unwrap_or_else(|e| e.into_inner());
    owned.push((start / PAGE, (start + len) / PAGE));
    OWNED_ANY.store(true, std::sync::atomic::Ordering::Release);
    true
}

/// [`own`] undone: the memory is given back.
pub(crate) fn disown(start: usize) {
    owned_check::would_forget(start);
    if !OWNED_ANY.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let mut owned = OWNED.write().unwrap_or_else(|e| e.into_inner());
    owned.retain(|r| r.0 != start / PAGE);
}

/// Whether the pages `[first, last)` lie in one range that is [`own`]ed.
fn owned(first: usize, last: usize) -> bool {
    if !OWNED_ANY.load(std::sync::atomic::Ordering::Acquire) {
        return false;
    }
    let owned = OWNED.read().unwrap_or_else(|e| e.into_inner());
    owned.iter().any(|&(a, b)| a <= first && last <= b)
}

/// The owner of memory wrote `[at, at + len)` of it: noted as a write found
/// by an asking of its own, so the refreshes that follow copy it. For memory
/// that is not [`own`]ed this is [`wrote`].
///
/// Called after the bytes are in. A copy that began before them took its
/// asking's number before this one was counted, so it finds the pages
/// written since and takes them again; one that began after has the bytes.
pub(crate) fn owner_wrote(at: usize, len: usize) {
    // What is final there ends first (`crate::finals`, `VICTORY_FINALS`).
    crate::finals::written(at, len);
    if len == 0 {
        return;
    }
    // (Synced memory only the GPU uses is so no more, `crate::recomp_mem`.)
    crate::recomp_mem::invalidate(at, len);
    let (first, last) = (at / PAGE, (at + len).div_ceil(PAGE));
    if !owned(first, last) {
        return wrote(at, len);
    }
    owner_note(first, last, at, len);
}

/// [`owner_wrote`] where the kernel's write watch tells the write when the
/// memory is not [`own`]ed: nothing then.
pub(crate) fn owner_told(at: usize, len: usize) {
    // What is final there ends first (`crate::finals`, `VICTORY_FINALS`).
    crate::finals::written(at, len);
    if len == 0 {
        return;
    }
    let (first, last) = (at / PAGE, (at + len).div_ceil(PAGE));
    if owned(first, last) {
        owner_note(first, last, at, len);
    }
}

fn owner_note(first: usize, last: usize, at: usize, len: usize) {
    // (`VICTORY_MEMORY_OWNED_CHECK=1`: its 4 KiB pages may hold other than
    // zeros from now on.)
    owned_check::told(at, len);
    let mut j = journal_mut();
    let now = next_asking();
    // As in `wrote`: what is copied from now on is copied after this write.
    if j.kept {
        j.ahead_asked = now;
    }
    for page in first..last {
        let (from, to) = (at.max(page * PAGE) - page * PAGE, (at + len).min((page + 1) * PAGE) - page * PAGE);
        let (a, b) = (from / KERNEL_PAGE, to.div_ceil(KERNEL_PAGE));
        let parts = if b - a >= PARTS { WHOLE } else { (((1u32 << (b - a)) - 1) << a) as u16 };
        j.notes.note(page, parts, now);
    }
}

/// We wrote title memory `[at, at + len)` while a submission's one asking
/// stands (the title's buffer copies, done at submission): its pages count
/// as written after that asking, so the refreshes that follow copy them.
pub(crate) fn wrote(at: usize, len: usize) {
    // What is final there ends first (`crate::finals`, `VICTORY_FINALS`).
    crate::finals::written(at, len);
    // The arena uploaded on write has no guards to find it otherwise
    // (`crate::arena`).
    crate::arena::wrote(at, len);
    // The alias pool's copies take it (`crate::alias_pool`).
    crate::alias_pool::ours(at, len);
    // Synced memory only the GPU uses is so no more (`crate::recomp_mem`).
    crate::recomp_mem::invalidate(at, len);
    // (Nothing standing, an asking made early pending: noted all the same,
    // `next::note_ours`.)
    if len != 0 && !is_kept() && next::pending() {
        next::note_ours(at, len);
        return;
    }
    // From trustno1-coder/VIctory-NVIDIA 5c604fec1: nothing standing, no lock.
    if len == 0 || !is_kept() {
        if port_journal() {
            port7_count(P7_SKIPPED, 1);
        }
        return;
    }
    // Renderer port #7: with no asking standing there is nothing to note,
    // which is seen shared. (Standing, its number moves: alone, as before.)
    if port_journal() && (len == 0 || !journal().kept) {
        port7_count(P7_SKIPPED, 1);
        return;
    }
    let mut j = journal_mut();
    if !j.kept || len == 0 {
        return;
    }
    let now = next_asking();
    // What is copied from now on counts as copied after these writes (fork
    // PR 410): answers older than the writes in them made every refresh
    // until the next asking copy the pages again.
    j.ahead_asked = now;
    for page in at / PAGE..at.saturating_add(len).div_ceil(PAGE) {
        j.notes.note(page, WHOLE, now);
    }
    for (_, others) in elsewhere(at, len) {
        for other in others {
            j.notes.note(other / PAGE, WHOLE, now);
        }
    }
}

/// The blocks of `[at, at + len)` whose pages the title shows at other
/// addresses too, and there.
fn elsewhere(at: usize, len: usize) -> Vec<(usize, Vec<usize>)> {
    if !view_guard() || len == 0 {
        return Vec::new();
    }
    crate::inplace::shown_elsewhere(at / BLOCK * BLOCK, at.saturating_add(len))
}

/// One kernel asking for `pieces` (page ranges in order); by halves if it
/// fails, as a run across two reservations or into memory that is not
/// write-watched does. A piece alone is left to [`writes`]. Adds what was
/// asked to `asked` and the pages found written to `written`.
fn ask_run(pieces: &[(usize, usize)], asked: &mut Vec<(usize, usize)>, written: &mut Vec<(usize, u16)>) {
    if pieces.len() < 2 {
        return;
    }
    let first = pieces[0].0;
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    if let Some(pages) = kernel_written(first, last) {
        written.extend(pages);
        asked.push((first, last));
        return;
    }
    let (a, b) = pieces.split_at(pieces.len() / 2);
    ask_run(a, asked, written);
    ask_run(b, asked, written);
}

/// Whether [`writes`] of `[start, end)` would wait for another thread's
/// asking of some of it (a submission's holds everything). From
/// trustno1-coder/VIctory-NVIDIA e555130b0 (`VICTORY_MEMORY_NO_WAIT`).
pub(crate) fn would_wait(start: usize, end: usize, guarded: bool) -> bool {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    if journal().ahead.holds(first, last) || owned(first, last) || guarded && published(start, end) {
        return false;
    }
    ASKING.0.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|&(a, b)| a < last && first < b)
}

/// What [`writes`] would say of `[start, end)` from the journal alone, if
/// the range lies in one asked ahead ([`ask_ahead`], [`ask_once`]): the
/// pages written since tracking began and the asking that last found each
/// written, with the number of the asking that stands (as [`writes`] gives
/// it). `None` if the kernel would have to be asked.
pub(crate) fn asked(start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    // (The arena uploaded on write: as in `writes`.)
    arena_due_noted(first, last);
    let j = journal();
    if j.ahead.holds(first, last) {
        return Some((j.ahead_asked, j.notes.range(first, last)));
    }
    // Its owner tells its writes: an asking of its own, with nothing asked.
    owned(first, last).then(|| (next_asking(), j.notes.range(first, last)))
}

/// Whether [`writes_with`] gives the journal's notes in a list each thread
/// keeps for it (`VICTORY_NOTES_KEPT=0`: a list made for each call, as
/// [`writes`] makes it; on by default). The same notes either way.
///
/// Every refresh of a copy asks this (`Shadow::update_free`), thousands a
/// frame, and the list of a range of many pages grew by doubling at each:
/// upstream the submitting thread spent 3.1% of its time growing lists and as
/// much in the heap's functions (profile intro-s-pfabre).
/// From edsuuu/VI-BR-PORT ca53e8401.
fn notes_kept() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_NOTES_KEPT").is_none_or(|v| v != "0"))
}

thread_local! {
    /// The list [`writes_with`] fills, between its calls.
    static NOTES: std::cell::RefCell<Vec<(usize, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// [`writes`], and `f` with what it says (the asking's number, the notes),
/// or `None` as `writes` gives it. Where the submission's asking holds the
/// range the notes are put in a list this thread keeps ([`notes_kept`]),
/// read as `writes` reads them, the journal let go before `f`.
pub(crate) fn writes_with<R>(start: usize, end: usize, guarded: bool, f: impl FnOnce(u64, &[(usize, u64)]) -> R) -> Option<R> {
    let _who = crate::host::clock::Who::of(crate::host::clock::who::REFRESH);
    if !notes_kept() {
        let (now, written) = writes(start, end, guarded)?;
        return Some(f(now, &written));
    }
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    // (The arena uploaded on write: as in `writes`.)
    arena_cover(first, last);
    arena_due_noted(first, last);
    // (Taken out while used: a call from inside `f` makes a list of its own.)
    let mut kept = NOTES.with_borrow_mut(std::mem::take);
    let now = {
        let j = journal();
        j.ahead.holds(first, last).then(|| {
            kept.clear();
            j.notes.each(first, last, |page, write| {
                kept.push((page, write));
                true
            });
            j.ahead_asked
        })
    };
    let answer = match now {
        Some(now) => Some(f(now, &kept)),
        None => writes(start, end, guarded).map(|(now, written)| f(now, &written)),
    };
    // Kept unless it grew very large (a megabyte).
    if kept.capacity() <= 1 << 16 {
        kept.clear();
        NOTES.with_borrow_mut(|notes| {
            if notes.capacity() < kept.capacity() {
                *notes = kept;
            }
        });
    }
    answer
}

// From trustno1-coder/VIctory-NVIDIA 06ff01a67
/// [`writes`] when only whether a page was written after the asking
/// `since` matters (texture refreshes): the asking's number and that, the
/// pages not collected into a list of their own ([`writes_with`]).
pub(crate) fn writes_since(start: usize, end: usize, guarded: bool, since: u64) -> Option<(u64, bool)> {
    let _who = crate::host::clock::Who::of(crate::host::clock::who::TEXTURE);
    writes_with(start, end, guarded, |now, written| (now, written.iter().any(|&(_, w)| w > since)))
}

/// [`writes`], only the pages written after asking `after` (the graphics
/// heap's twin, `crate::heap_twin`), left out while the notes are gone
/// through: a clean range makes no list. From codefloe.com/TrustNo1/Darner
/// ea36ba9 and 595c42e (Ondra97).
pub(crate) fn writes_after(start: usize, end: usize, guarded: bool, after: u64) -> Option<(u64, Vec<(usize, u64)>)> {
    writes_with(start, end, guarded, |now, written| (now, written.iter().copied().filter(|&(_, w)| w > after).collect()))
}

/// Whether the kernel watches the writes of `[start, end)` (or, `guarded`,
/// they can be tracked by guards). From codefloe.com/TrustNo1/Darner ea36ba9.
pub(crate) fn can_track(start: usize, end: usize, guarded: bool) -> bool {
    writes_with(start, end, guarded, |_, _| ()).is_some()
}

/// The pages of `[start, end)` (whole pages) as last written, for pages
/// written since tracking began: `(page number, asking)` in page order, and
/// this asking's number, which is higher than any in the list but those the
/// kernel just reported. `None` if the memory is not write-watched (nor,
/// with `guarded`, view memory, which is then guarded).
pub(crate) fn writes(start: usize, end: usize, guarded: bool) -> Option<(u64, Vec<(usize, u64)>)> {
    let _who = crate::host::clock::Who::of(crate::host::clock::who::WRITES);
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    // The arena uploaded on write: its pages' views outside it are made
    // read-only, then what may be written through them is noted, whoever
    // answers (`crate::arena`).
    arena_cover(first, last);
    arena_due_noted(first, last);
    // Asked ahead with the submission's other ranges: the journal has it.
    // (The standing number changes only with the journal held alone, so its
    // notes are all in: a part at a time will do.)
    let ahead = |j: &Journal| j.ahead.holds(first, last).then(|| (j.ahead_asked, j.notes.range(first, last)));
    // A fresh number and the notes of the range, its parts held meanwhile
    // (renderer port #7, switch or not: who notes shared takes its number
    // holding the parts it notes in).
    let fresh = || {
        let j = journal();
        let held = j.notes.hold(shards_of(first, last), false);
        (next_asking(), held.range(first, last))
    };
    if let Some(known) = ahead(&journal()) {
        return Some(known);
    }
    // Memory of ours whose owner tells its writes: the journal has them.
    if owned(first, last) {
        owned_check::answered(first, last);
        return Some(fresh());
    }
    // Read-only since an asking noted it: the bits first, then the journal.
    if guarded && published(start, end) {
        #[cfg(feature = "diagnostics")]
        {
            tally(2, 1);
            crate::faultbook::note(crate::faultbook::What::Known, first, last, 0);
        }
        return Some(fresh());
    }
    // Renderer port #6: view memory, which the kernel would refuse, and the
    // caller does not ask the guards (textures, which then guard by a way of
    // their own): no kernel call, ~300 a frame (run guard-2).
    if !guarded && refused_as_view(start, end) {
        return None;
    }
    // `VICTORY_WRITES_COMBINE`: on threads other than the submitting one,
    // asked together with other threads' (`gather`); what the kernel
    // refuses goes on below, as before.
    if gather::on()
        && first < last
        && !crate::host::clock::submitting()
        && !(guarded && light() && PROTECTED.any(first, last))
        && !(guarded && known_views(first, last))
        && !(keep_refusals() && refusals(|r| r.contains(&(first, last))))
        && let Some(answer) = gather::writes(first, last)
    {
        return Some(answer);
    }
    // Asked, and the answer noted, with the range held: nothing else asks
    // about any of it in between.
    let _range = Asking::hold(first, last);
    if let Some(known) = ahead(&journal()) {
        return Some(known);
    }
    let mut guards_asked = false;
    // (View memory read-only by our hand: the kernel would refuse. With
    // renderer port #6 also view memory known as such, [`VIEWS`].)
    let protected = guarded && light() && PROTECTED.any(first, last);
    let viewed = guarded && !protected && known_views(first, last);
    if viewed {
        port6_count(P6_NOT_ASKED, 1);
    }
    let refused = protected || viewed;
    let pages = match if refused { None } else { kernel_written(first, last) } {
        Some(pages) => pages,
        None => {
            guards_asked = true;
            if !guarded {
                return None;
            }
            #[cfg(feature = "diagnostics")]
            let guarding = std::time::Instant::now();
            let mut written = guard_parts(first * PAGE, last * PAGE);
            if written.is_none() && viewed {
                // Not a view after all (other memory there now): forgotten as
                // one, and the kernel asked as before.
                (first..last).for_each(|block| VIEWS.clear(block));
                if let Some(pages) = kernel_written(first, last) {
                    guards_asked = false;
                    written = Some(pages);
                }
            }
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                let us = guarding.elapsed().as_micros() as u64;
                add(C::GuardUs, us);
                if written.is_some() {
                    add(C::Watches, 1);
                    add(C::WatchUs, us);
                    slow(us);
                }
            }
            written?
        }
    };
    if pages.is_empty() {
        // Nothing to note: the others may go on reading.
        return Some(fresh());
    }
    let answer = if port_journal() {
        // Renderer port #7: shared, the range's parts held for writing (the
        // range is held too: no other asking notes any of it meanwhile).
        let j = journal();
        let mut held = j.notes.hold(shards_of(first, last) | shards_of_pages(pages.iter().map(|p| p.0)), true);
        let now = next_asking();
        for &(page, parts) in &pages {
            held.note(page, parts, now);
        }
        port7_count(P7_SHARED_NOTES, 1);
        (now, held.range(first, last))
    } else {
        let mut j = journal_mut();
        let now = next_asking();
        for &(page, parts) in &pages {
            j.notes.note(page, parts, now);
        }
        (now, j.notes.range(first, last))
    };
    // Noted: what the guards made clean of it is known by its bits from
    // now on. (The range is still held: no other asking of any of it came
    // between.)
    if guards_asked && light() {
        publish(&pages.iter().map(|p| p.0).collect::<Vec<_>>());
    }
    Some(answer)
}

/// Whether nothing of `[start, end)` was written that a copy with the notes
/// `copied` (the asking after which each page from page `base` on was taken)
/// and `ranged` (the asking after which a range that holds this one was
/// taken whole, or 0) does not hold, as [`writes`] would answer with nothing
/// asked: the submission's asking covers the range, or its blocks are known
/// by their bits. `false` if something would have to be asked.
///
/// `stamp`: the copy's stamp and the title address its offsets count from,
/// which takes the range if the answer is yes ([`Stamp`]).
pub(crate) fn nothing_new(start: usize, end: usize, base: usize, copied: &[u64], ranged: u64, stamp: Option<(&Stamp, usize)>) -> bool {
    // (The count of notes first, before anything of the journal is read.)
    let Some((stamp, at, since)) = stamp.and_then(|(stamp, at)| Some((stamp, at, stamp.begin()?))) else {
        return nothing_new_looked(start, end, base, copied, ranged);
    };
    let same = nothing_new_looked(start, end, base, copied, ranged);
    if same {
        stamp.extend(since, start - at, end - at);
    }
    same
}

/// [`nothing_new`], no stamp taken.
fn nothing_new_looked(start: usize, end: usize, base: usize, copied: &[u64], ranged: u64) -> bool {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    // The arena's blocks that are due are noted by the asking (`writes`).
    if arena_due_any(first, last) {
        return false;
    }
    // The bits first, then the journal, as in `writes`.
    let known = published(start, end);
    #[cfg(feature = "diagnostics")]
    if known {
        crate::faultbook::note(crate::faultbook::What::Known, first, last, 1);
    }
    let known = known || owned(first, last);
    if quiet_on() {
        // (Without a copy's notes of every page the answer is no, as below.)
        let Some(taken) = first.checked_sub(base).and_then(|from| copied.get(from..last - base)) else {
            return false;
        };
        if quiet_says(first, last, taken, ranged) {
            quiet_answered();
            return known || journal().ahead.holds(first, last);
        }
    }
    let j = journal();
    if !known && !j.ahead.holds(first, last) {
        return false;
    }
    let Some(taken) = first.checked_sub(base).and_then(|from| copied.get(from..last - base)) else {
        return false;
    };
    (ranged != 0 || taken.iter().all(|&at| at != 0))
        && j.notes.each(first, last, |page, write| write <= taken[page - first].max(ranged))
}

// From trustno1-coder/VIctory-NVIDIA 27d312d38d (PR #1094),
// via johncitizen/VIctory-NVIDIA b316544ed0 (`VICTORY_REFRESH_LOCKFREE`).
/// [`nothing_new`] without the copy's lock nor the journal's
/// (`crate::shadow::lockfree_refresh`): what was written is read from
/// [`WRITTEN_EPOCHS`], the copy's notes from its lock-free mirror (`marks`,
/// one per page from page `base` on), the submission's ahead ranges from
/// this thread's copy of them ([`ahead_holds_unlocked`]).
///
/// Why the answer is one the locked check could give: each page's note and
/// each page's last write are stored in the order their locks gave, and a
/// page's note only once its bytes are in. A write noted while this reads,
/// missed for a page, is one noted after the read; "nothing new" then is the
/// answer of a check made just before it. The quiet groups are not looked
/// at (the epochs answer what they would, page by page).
pub(crate) fn nothing_new_unlocked(
    start: usize,
    end: usize,
    base: usize,
    marks: &[std::sync::atomic::AtomicU64],
    ranged: u64,
    stamp: Option<(&Stamp, usize)>,
) -> bool {
    // (The count of notes first, before anything of the journal is read.)
    let Some((stamp, at, since)) = stamp.and_then(|(stamp, at)| Some((stamp, at, stamp.begin()?))) else {
        return nothing_new_unlocked_looked(start, end, base, marks, ranged);
    };
    let same = nothing_new_unlocked_looked(start, end, base, marks, ranged);
    if same {
        stamp.extend(since, start - at, end - at);
    }
    same
}

/// [`nothing_new_unlocked`], no stamp taken.
fn nothing_new_unlocked_looked(start: usize, end: usize, base: usize, marks: &[std::sync::atomic::AtomicU64], ranged: u64) -> bool {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let known = published(start, end);
    #[cfg(feature = "diagnostics")]
    if known {
        crate::faultbook::note(crate::faultbook::What::Known, first, last, 1);
    }
    if !(known || owned(first, last) || ahead_holds_unlocked(first, last)) {
        return false;
    }
    let Some(taken) = first.checked_sub(base).and_then(|from| marks.get(from..last - base)) else {
        return false;
    };
    WRITTEN_EPOCHS.all_within(first, last, taken, ranged)
}

/// Changes of [`Journal::ahead`] (`crate::shadow::lockfree_refresh`): every
/// change counts one, before it is made, under the journal's write lock.
static AHEAD_CHANGES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// An [`Ahead`] is about to change ([`AHEAD_CHANGES`]).
fn ahead_changing() {
    if crate::shadow::lockfree_refresh() {
        AHEAD_CHANGES.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }
}

thread_local! {
    /// This thread's copy of [`Journal::ahead`], and the count of
    /// [`AHEAD_CHANGES`] it was taken at (`u64::MAX`: none yet).
    static AHEAD_SEEN: std::cell::RefCell<(u64, Ahead)> = const { std::cell::RefCell::new((u64::MAX, Ahead::new())) };
}

/// Whether the submission's ahead ranges hold pages `[first, last)`, from
/// this thread's copy of them while no change came since it was taken (the
/// journal's read lock only to take it again): as a look under the lock
/// at this moment would answer. (Theirs took the copy once per flush; ours
/// keeps one per thread, by the count of changes.)
fn ahead_holds_unlocked(first: usize, last: usize) -> bool {
    let now = AHEAD_CHANGES.load(std::sync::atomic::Ordering::Acquire);
    AHEAD_SEEN.with_borrow_mut(|(at, ahead)| {
        if *at != now {
            let j = journal();
            // (Read again under the lock: a change is counted under the
            // write lock, so none comes while this holds the read lock.)
            *at = AHEAD_CHANGES.load(std::sync::atomic::Ordering::Acquire);
            ahead.ranges.clone_from(&j.ahead.ranges);
            ahead.most.clone_from(&j.ahead.most);
            crate::shadow::LOCKFREE[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        ahead.holds(first, last)
    })
}

/// The journal's notes ([`Shard::written`]) mirrored without a lock, for
/// [`nothing_new_unlocked`]: per page of [`PAGE`] bytes, the asking that last
/// found it written (0: none), in three levels made as they are first
/// written and never freed: 32,768 of 4 GiB, 64 of 64 MiB, 1,024 pages.
/// Pages past 128 TiB are not kept, and a range there is never "nothing
/// new". Written only under the page's part's write lock ([`Shard::note_in`]),
/// so each page's value is the map's. From trustno1-coder/VIctory-NVIDIA
/// 27d312d38d (`PageEpochs`).
struct PageEpochs([std::sync::atomic::AtomicPtr<EpochMid>; PageEpochs::L0_LEN]);

type EpochLeaf = [std::sync::atomic::AtomicU64; PageEpochs::L2_LEN];
type EpochMid = [std::sync::atomic::AtomicPtr<EpochLeaf>; PageEpochs::L1_LEN];

impl PageEpochs {
    const L0_LEN: usize = 1 << 15;
    const L1_LEN: usize = 1 << 6;
    const L2_LEN: usize = 1 << 10;
    const L1_SHIFT: usize = 10;
    const L0_SHIFT: usize = 16;
    const MAX_PAGES: usize = Self::L0_LEN * Self::L1_LEN * Self::L2_LEN;

    const fn new() -> Self {
        Self([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Self::L0_LEN])
    }

    fn set(&self, page: usize, now: u64) {
        use std::sync::atomic::AtomicPtr;
        use std::sync::atomic::Ordering::{AcqRel, Acquire, Release};
        let Some(slot0) = self.0.get(page >> Self::L0_SHIFT) else {
            return;
        };
        let mut mid_ptr = slot0.load(Acquire);
        if mid_ptr.is_null() {
            let fresh = Box::into_raw(Box::new([const { AtomicPtr::<EpochLeaf>::new(std::ptr::null_mut()) }; Self::L1_LEN]));
            match slot0.compare_exchange(std::ptr::null_mut(), fresh, AcqRel, Acquire) {
                Ok(_) => mid_ptr = fresh,
                Err(existing) => {
                    // SAFETY: made just above, not shared.
                    drop(unsafe { Box::from_raw(fresh) });
                    mid_ptr = existing;
                }
            }
        }
        // SAFETY: not null, and never freed.
        let mid = unsafe { &*mid_ptr };
        let slot1 = &mid[(page >> Self::L1_SHIFT) & (Self::L1_LEN - 1)];
        let mut leaf_ptr = slot1.load(Acquire);
        if leaf_ptr.is_null() {
            let fresh = Box::into_raw(Box::new([const { std::sync::atomic::AtomicU64::new(0) }; Self::L2_LEN]));
            match slot1.compare_exchange(std::ptr::null_mut(), fresh, AcqRel, Acquire) {
                Ok(_) => leaf_ptr = fresh,
                Err(existing) => {
                    // SAFETY: made just above, not shared.
                    drop(unsafe { Box::from_raw(fresh) });
                    leaf_ptr = existing;
                }
            }
        }
        // SAFETY: not null, and never freed.
        let leaf = unsafe { &*leaf_ptr };
        leaf[page & (Self::L2_LEN - 1)].store(now, Release);
    }

    /// The page's value (0: never written; `u64::MAX`: past what is kept).
    fn get(&self, page: usize) -> u64 {
        use std::sync::atomic::Ordering::Acquire;
        let Some(slot0) = self.0.get(page >> Self::L0_SHIFT) else {
            return u64::MAX;
        };
        let mid_ptr = slot0.load(Acquire);
        if mid_ptr.is_null() {
            return 0;
        }
        // SAFETY: not null, and never freed.
        let mid = unsafe { &*mid_ptr };
        let leaf_ptr = mid[(page >> Self::L1_SHIFT) & (Self::L1_LEN - 1)].load(Acquire);
        if leaf_ptr.is_null() {
            return 0;
        }
        // SAFETY: not null, and never freed.
        let leaf = unsafe { &*leaf_ptr };
        leaf[page & (Self::L2_LEN - 1)].load(Acquire)
    }

    /// As [`nothing_new_looked`]'s last test: every page of `first..last`
    /// taken (`taken`, one note each, or `ranged`), and none written after.
    fn all_within(&self, first: usize, last: usize, taken: &[std::sync::atomic::AtomicU64], ranged: u64) -> bool {
        use std::sync::atomic::Ordering::Acquire;
        if last > Self::MAX_PAGES || taken.len() != last - first {
            return false;
        }
        if ranged == 0 && taken.iter().any(|at| at.load(Acquire) == 0) {
            return false;
        }
        (first..last).all(|page| {
            let write = self.get(page);
            write == 0 || write <= taken[page - first].load(Acquire).max(ranged)
        })
    }
}

/// See [`PageEpochs`].
static WRITTEN_EPOCHS: PageEpochs = PageEpochs::new();

#[cfg(test)]
mod lockfree_tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    /// The journal's lock-free mirror answers as the notes would: a page
    /// written after its note is new, one written before is not, one never
    /// taken is new unless a range holds it.
    #[test]
    fn page_epochs_answer_single_and_multi_page_ranges() {
        let epochs = PageEpochs::new();
        let base = 0x7_0000_0000usize / PAGE;
        epochs.set(base, 5);
        epochs.set(base + 2, 9);
        let marks = [AtomicU64::new(6), AtomicU64::new(1), AtomicU64::new(8)];
        assert!(epochs.all_within(base, base + 1, &marks[..1], 0));
        assert!(!epochs.all_within(base, base + 3, &marks, 0), "page 2 written at 9, taken at 8");
        assert!(epochs.all_within(base, base + 3, &marks, 9), "a range taken at 9 holds it");
        marks[2].store(9, std::sync::atomic::Ordering::Relaxed);
        assert!(epochs.all_within(base, base + 3, &marks, 0));
        let never = [AtomicU64::new(0)];
        assert!(!epochs.all_within(base + 1, base + 2, &never, 0), "never taken");
        assert!(epochs.all_within(base + 1, base + 2, &never, 3), "taken by a range, never written");
        // Far pages: their own levels, past the end nothing.
        epochs.set(PageEpochs::MAX_PAGES - 1, 4);
        assert_eq!(epochs.get(PageEpochs::MAX_PAGES - 1), 4);
        assert_eq!(epochs.get(PageEpochs::MAX_PAGES), u64::MAX);
        assert!(!epochs.all_within(PageEpochs::MAX_PAGES, PageEpochs::MAX_PAGES + 1, &marks[..1], 0));
    }
}

/// Whether the quiet groups alone say that no note of pages `[first, last)`
/// is newer than what a copy took (`taken`, each page's number from `first`
/// on, and `ranged`, the number it took a range holding them all at, or 0),
/// and that it took every page: what [`nothing_new`]'s walk of the notes
/// answers then. `false`: they cannot say (the walk may still say yes).
fn quiet_says(first: usize, last: usize, taken: &[u64], ranged: u64) -> bool {
    taken.len() == last - first && quiet_holds(taken, ranged, || quiet_most(first, last))
}

/// [`quiet_says`] with `most` the highest note there may be in the range.
fn quiet_holds(taken: &[u64], ranged: u64, most: impl FnOnce() -> Option<u64>) -> bool {
    // Every note at or under this is held by the copy, page by page.
    let least = ranged.max(taken.iter().copied().min().unwrap_or(0));
    least != 0 && most().is_some_and(|most| most <= least)
}

/// [`nothing_new`] of many ranges, each `(start, end, taken, ranged)` with
/// `taken` the asking after which each of its pages was taken (cut to the
/// range's pages): the bits of all of them first, then the journal read
/// once for all (`VICTORY_NEW_BATCH`, `crate::shadow::nothing_new_all`).
/// From trustno1-coder/VIctory-NVIDIA c2121de9b.
pub(crate) fn nothing_new_all(looks: &[(usize, usize, Vec<u64>, u64)]) -> Vec<bool> {
    let known: Vec<bool> = looks
        .iter()
        .map(|&(start, end, ..)| {
            let known = published(start, end);
            #[cfg(feature = "diagnostics")]
            if known {
                crate::faultbook::note(crate::faultbook::What::Known, start / PAGE, end.div_ceil(PAGE), 1);
            }
            known
        })
        .collect();
    let j = journal();
    looks
        .iter()
        .zip(known)
        .map(|((start, end, taken, ranged), known)| {
            let (first, last) = (start / PAGE, end.div_ceil(PAGE));
            // (The arena's blocks that are due: as in `nothing_new_looked`.)
            !arena_due_any(first, last)
                && (known || j.ahead.holds(first, last) || owned(first, last))
                && taken.len() == last - first
                && (*ranged != 0 || taken.iter().all(|&at| at != 0))
                && j.notes.each(first, last, |page, write| write <= taken[page - first].max(*ranged))
        })
        .collect()
}

impl Tracked {
    /// Takes changed pages of `[from, to)`, cut to the tracked range. A
    /// partial page stays changed so a later take can read its other bytes.
    pub(crate) fn take(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from >= to {
            return Vec::new();
        }
        let Some((_, pages)) = writes(from, to, true) else {
            return Vec::new();
        };
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        let mut new: Vec<(usize, u64)> = Vec::new();
        for (page, write) in pages {
            let last = seen.get(&page).copied();
            if last.is_some_and(|last| last >= write) || (page * PAGE).max(from) >= ((page + 1) * PAGE).min(to) {
                continue;
            }
            // Keep partial pages dirty: the caller has not taken the rest.
            if (page * PAGE).max(self.start) >= from
                && ((page + 1) * PAGE).min(self.end) <= to
            {
                seen.insert(page, write);
            }
            new.push((page, last.unwrap_or(0)));
        }
        // Of a page taken before, the parts written since, where they are
        // known (`VICTORY_TAKE_PARTS=0`: the page).
        let parts = if crate::toggled!("VICTORY_TAKE_PARTS") { parts_written(&new) } else { vec![WHOLE; new.len()] };
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for (&(page, last), &parts) in new.iter().zip(&parts) {
            for (first, past) in part_runs(if last == 0 { WHOLE } else { parts }) {
                let (start, end) = ((page * PAGE + first * KERNEL_PAGE).max(from), (page * PAGE + past * KERNEL_PAGE).min(to));
                if start >= end {
                    continue;
                }
                match ranges.last_mut() {
                    Some((_, last)) if *last == start => *last = end,
                    _ => ranges.push((start, end)),
                }
            }
        }
        ranges
    }
}

/// Guarded blocks of view memory.
const BLOCK: usize = PAGE;

/// Whether the refreshes of host copies go the light way
/// (`VICTORY_LIGHT_REFRESH=0`: as before): view memory nothing wrote since
/// it was last asked about is known by its bits ([`PUBLISHED`]), a copy
/// nothing of whose range changed is told so before any thread is woken
/// for it (`crate::host`, `Shadow::nothing_new`), and the ends of a range,
/// pages the range holds in part, are not copied again at every refresh
/// (`Shadow::copy_stale`).
///
/// A frame asked about view memory some 1,500 times, for nearly all of it
/// to hear that nothing was written, on up to seven threads at once, each
/// asking under the guards' one lock and behind [`ASKING`]'s: 94 ms a frame
/// of all threads' time (run record-1), most of it waiting.
pub(crate) fn light() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIGHT_REFRESH").is_none_or(|v| v != "0"))
}

/// Renderer port #6 (`VICTORY_PORT_GUARD=1`, off by default; read here, and
/// A/B-able in one run with `VICTORY_AB=<s>,VICTORY_PORT_GUARD`): the guards'
/// one lock no longer makes the title's write faults, and the refreshes'
/// looks at view memory, wait for one another.
///
/// What it was (run best-1, Series S, ports 1, 2 and 5 on): some 350 write
/// faults a frame, each taking [`GUARDS`] alone to give one block its write
/// access back, and some 220 refreshes a frame guarding view memory block by
/// block under the same lock (every `VirtualProtect` of theirs under it):
/// 450 waits for the lock, 58-62 ms a frame of all threads' time, 20 of it the
/// refreshes' (2.5-4.5 ms of the submitting thread's), the rest the title's
/// threads, mostly queued behind one another.
///
/// What it is with the switch: [`GUARDS`] is a lock for readers and one
/// writer. The sets of blocks in it are of atomic words, so what changes a
/// block's state needs no lock of all of them: a block's own claim does
/// ([`BUSY`]). A fault, a refresh guarding its range and a block made known
/// by its bits ([`publish`]) take the lock shared and the claims of the
/// blocks they change, so they wait only for those who change the same
/// block (a `VirtualProtect` of it) and for the few things that still take
/// the lock alone (a mapping changed, a kernel read, memory freed, the holes
/// looked at, ...), which take no claims: holding the lock alone, nobody
/// holds one. Who waits for a claim holds no other claim, or only claims of
/// lower blocks (faults take theirs in order); who holds claims and wants
/// more only tries for them (a refresh: what it cannot claim it leaves as it
/// is, written, told so at the next asking), so no two wait for each other.
///
/// Also with the switch:
/// - view memory is not asked of the kernel, which refuses it
///   ([`VIEWS`]; ~300 refused askings a frame);
/// - the planning of a submission's refreshes is made beside the submitting
///   thread ([`port_guard_plan`]);
/// - only if asked for (`VICTORY_GUARD_HOT=<ms>`, [`hot_rest`]): a block the
///   title writes again soon after each time it was taken rests longer.
///   Measured worse (run guard-6: 45.6 -> 47.8 ms a frame): off.
pub(crate) fn port_guard() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_PORT_GUARD") {
        return on;
    }
    #[cfg(test)]
    if PORT_GUARD_IN_TEST.get() {
        return true;
    }
    // Read here: the switch of renderer port #6.
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_PORT_GUARD").is_ok_and(|v| v.trim() == "1"))
}

/// With renderer port #6: whether a submission's look at which refreshes
/// copy nothing (`Shadow::nothing_new`, before the threads are woken for the
/// others) is made on the threads beside the submitting one, as it already
/// was for more than 256 refreshes (`VICTORY_PORT_GUARD_PLAN=0`: on the
/// submitting thread, as before; A/B-able by that name).
///
/// A look walks the journal's every page ever written in the range; one
/// submission a frame spent up to 6 ms in it alone, the six threads beside it
/// idle (runs lane-1, guard-3).
pub(crate) fn port_guard_plan() -> bool {
    if !port_guard() {
        return false;
    }
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_PORT_GUARD_PLAN") {
        return on;
    }
    // Read here: renderer port #6's planning beside the submitting thread.
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PORT_GUARD_PLAN").is_none_or(|v| v != "0"))
}

#[cfg(test)]
thread_local! {
    /// [`hot_rest`] in milliseconds, for what this thread does (0: as set).
    pub(crate) static HOT_IN_TEST: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// [`port_guard`], for what this thread does.
    pub(crate) static PORT_GUARD_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The blocks a thread holding [`GUARDS`] shared is changing the state of
/// (renderer port #6, [`port_guard`]): a bit each, set by who changes it
/// ([`Claims`]).
static BUSY: Bits = Bits::new();

/// Whether the faults' and askings' small checks are quick
/// (`VICTORY_FAULT_QUICK=1`; off by default): a claim spun for is read
/// before it is set (no write to a cache line another core holds while
/// it is taken), and [`Guards::rests`] looks at a bit of the blocks a fault
/// opened ([`RESTING`]) before it takes the lock of `opened` (most blocks
/// asked about were not opened). The same answers: a block with no bit has
/// no entry in `opened`.
///
/// From ReTerryDavis/ReVIctory 1ee967b8af (by zeex64; there always on:
/// "TTAS claims" and the lock-free resting bitset). Here the bit is set and
/// cleared under the lock of `opened`, and cleared only when the block has
/// no entry at all (not when its rest has run out: callers ask with
/// different rests).
fn fault_quick() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_FAULT_QUICK"))
}

/// [`fault_quick`] since the last line: claims found taken by reading,
/// rests answered by the bit, rests that took the lock.
static FAULT_QUICK: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// One try for the claim of `block` ([`BUSY`]); with [`fault_quick`] read
/// first.
#[inline]
fn claim_once(block: usize) -> bool {
    if fault_quick() && BUSY.has(block) {
        FAULT_QUICK[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return false;
    }
    BUSY.try_set(block)
}

/// The blocks that may have an entry in `Guards::opened` ([`fault_quick`]):
/// every block with one has its bit (set and cleared under that lock).
static RESTING: Bits = Bits::new();

/// Claims of blocks ([`BUSY`]), let go when dropped.
struct Claims(Vec<usize>);

impl Claims {
    /// The claims of `blocks` (in order, each once), waited for one after
    /// the other: who waits holds only claims of lower blocks.
    fn wait_for(blocks: &[usize]) -> Claims {
        debug_assert!(blocks.windows(2).all(|w| w[0] < w[1]));
        let mut spun = 0u64;
        for &block in blocks {
            let mut tries = 0u32;
            while !claim_once(block) {
                tries += 1;
                spun += 1;
                if tries < 64 {
                    std::hint::spin_loop();
                } else {
                    // Another thread's `VirtualProtect` of the block.
                    std::thread::yield_now();
                }
            }
        }
        if spun != 0 {
            port6_count(P6_CLAIM_SPINS, spun);
        }
        Claims(blocks.to_vec())
    }

    /// The claim of `block` if it is free; nothing waited for.
    fn try_one(&mut self, block: usize) -> bool {
        let got = BUSY.try_set(block);
        if got {
            self.0.push(block);
        } else {
            port6_count(P6_CLAIMS_MISSED, 1);
        }
        got
    }

    fn none() -> Claims {
        Claims(Vec::new())
    }

    fn holds(&self, block: usize) -> bool {
        self.0.contains(&block)
    }
}

impl Drop for Claims {
    fn drop(&mut self) {
        for &block in &self.0 {
            BUSY.clear(block);
        }
    }
}

/// Renderer port #6's counts since the last line: faults opened under the
/// shared lock; nanoseconds they waited for the lock; refreshes' guards
/// done shared; blocks a refresh could not claim (left written); spins for
/// claims; blocks rested longer for being hot; kernel askings left out for
/// view memory; blocks found hot.
static PORT6: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];
const P6_FAULTS: usize = 0;
const P6_FAULT_WAIT_NS: usize = 1;
const P6_GUARDS: usize = 2;
const P6_CLAIMS_MISSED: usize = 3;
const P6_CLAIM_SPINS: usize = 4;
const P6_RESTED_HOT: usize = 5;
const P6_NOT_ASKED: usize = 6;
const P6_HOT: usize = 7;

fn port6_count(what: usize, n: u64) {
    PORT6[what].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

/// Renderer port #6's line of the frame lines, per frame.
pub(crate) fn port_guard_line(frames: f64) {
    let n: Vec<f64> = PORT6.iter().map(|c| c.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames).collect();
    // (Always written: the askings' covers are counted on it, `cover_once::text`.)
    let covers = cover_once::text(frames);
    tracing::info!(
        "renderer port 6 (VICTORY_PORT_GUARD={}) per frame: faults opened under the shared lock {:.1} ({:.2} ms waiting for it), \
         refreshes' guards done shared {:.1}, blocks left written for want of their claim {:.1}, spins for claims {:.0}; \
         blocks found hot {:.1}, rests longer for it {:.1} (VICTORY_GUARD_HOT); kernel askings left out for view memory {:.1}{covers}",
        u8::from(port_guard()),
        n[P6_FAULTS],
        n[P6_FAULT_WAIT_NS] / 1e6,
        n[P6_GUARDS],
        n[P6_CLAIMS_MISSED],
        n[P6_CLAIM_SPINS],
        n[P6_HOT],
        n[P6_RESTED_HOT],
        n[P6_NOT_ASKED],
    );
}

/// The blocks known to be view memory (renderer port #6): guarded by us
/// once, or found a view by [`guard`]. The kernel refuses to ask about them
/// (its write watch is not kept for views), and with the switch such a
/// range goes to the guards at once. Forgotten when the memory is unmapped
/// or freed; a block wrongly here is only looked at by the guards, which
/// find it no view ([`is_view`]) and say the range is not watched.
static VIEWS: Bits = Bits::new();

/// Whether a block of `[first, last)` is known view memory and the kernel
/// need not be asked ([`VIEWS`]).
fn known_views(first: usize, last: usize) -> bool {
    port_guard() && light() && VIEWS.any(first, last)
}

/// A bit per block of the address space, in pieces made when first needed
/// and never let go.
struct Bits([std::sync::atomic::AtomicPtr<BitsPiece>; Bits::PIECES]);

/// The bits of 4 GiB.
type BitsPiece = [std::sync::atomic::AtomicU64; Bits::WORDS];

impl Bits {
    const WORDS: usize = 1 << 10;
    /// 128 TiB, what a process has.
    const PIECES: usize = 1 << 15;

    const fn new() -> Bits {
        Bits([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Bits::PIECES])
    }

    fn piece(&self, word: usize) -> Option<&BitsPiece> {
        let piece = self.0.get(word / Bits::WORDS)?.load(std::sync::atomic::Ordering::Acquire);
        // SAFETY: null, or a piece made by `set`, which is never freed.
        unsafe { piece.as_ref() }
    }

    fn set(&self, block: usize) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, SeqCst};
        let word = block / 64;
        let Some(place) = self.0.get(word / Bits::WORDS) else {
            return;
        };
        if place.load(Acquire).is_null() {
            let piece: Box<BitsPiece> = Box::new([const { std::sync::atomic::AtomicU64::new(0) }; Bits::WORDS]);
            let piece = Box::into_raw(piece);
            if place.compare_exchange(std::ptr::null_mut(), piece, AcqRel, Acquire).is_err() {
                // SAFETY: made just now, and another thread's is there.
                drop(unsafe { Box::from_raw(piece) });
            }
        }
        if let Some(piece) = self.piece(word) {
            piece[word % Bits::WORDS].fetch_or(1 << (block % 64), SeqCst);
        }
    }

    /// Whether it is set (a read only: no write to the line).
    #[inline]
    fn has(&self, block: usize) -> bool {
        let word = block / 64;
        self.piece(word).is_some_and(|piece| piece[word % Bits::WORDS].load(std::sync::atomic::Ordering::Relaxed) & (1 << (block % 64)) != 0)
    }

    /// Sets it if it was not set: whether it was not.
    fn try_set(&self, block: usize) -> bool {
        self.set_was(block) == Some(false)
    }

    /// Sets it; whether it was set before (`None`: out of the address space).
    fn set_was(&self, block: usize) -> Option<bool> {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, SeqCst};
        let word = block / 64;
        let place = self.0.get(word / Bits::WORDS)?;
        if place.load(Acquire).is_null() {
            let piece: Box<BitsPiece> = Box::new([const { std::sync::atomic::AtomicU64::new(0) }; Bits::WORDS]);
            let piece = Box::into_raw(piece);
            if place.compare_exchange(std::ptr::null_mut(), piece, AcqRel, Acquire).is_err() {
                // SAFETY: made just now, and another thread's is there.
                drop(unsafe { Box::from_raw(piece) });
            }
        }
        let bit = 1 << (block % 64);
        self.piece(word).map(|piece| piece[word % Bits::WORDS].fetch_or(bit, SeqCst) & bit != 0)
    }

    /// Whether it was set; it is not now.
    fn clear_was(&self, block: usize) -> bool {
        let word = block / 64;
        if std::ptr::eq(self, &PUBLISHED) {
            crate::finals::unpublished(block * BLOCK, BLOCK);
        }
        let bit = 1 << (block % 64);
        self.piece(word)
            .is_some_and(|piece| piece[word % Bits::WORDS].fetch_and(!bit, std::sync::atomic::Ordering::SeqCst) & bit != 0)
    }

    /// Those set of `[first, last)`, in order (`last` at most the address
    /// space's end).
    fn set_in(&self, first: usize, last: usize) -> impl Iterator<Item = usize> + '_ {
        let last = last.min(Bits::PIECES * Bits::WORDS * 64).max(first);
        let mut word = first / 64;
        let end = last.div_ceil(64);
        let mut bits = 0u64;
        std::iter::from_fn(move || {
            loop {
                if bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    return Some((word - 1) * 64 + bit);
                }
                if word >= end {
                    return None;
                }
                match self.piece(word) {
                    Some(piece) => {
                        bits = piece[word % Bits::WORDS].load(std::sync::atomic::Ordering::SeqCst) & in_word(word * 64, first, last);
                        word += 1;
                    }
                    None => word = (word / Bits::WORDS + 1) * Bits::WORDS,
                }
            }
        })
    }

    /// How many are set.
    fn count(&self) -> usize {
        self.0
            .iter()
            .filter_map(|p| {
                // SAFETY: null, or a piece made by `set`, which is never freed.
                unsafe { p.load(std::sync::atomic::Ordering::Acquire).as_ref() }
            })
            .map(|piece| piece.iter().map(|w| w.load(std::sync::atomic::Ordering::SeqCst).count_ones() as usize).sum::<usize>())
            .sum()
    }

    /// Sixty-four of them.
    fn word(&self, word: usize) -> u64 {
        self.piece(word).map_or(0, |piece| piece[word % Bits::WORDS].load(std::sync::atomic::Ordering::SeqCst))
    }

    /// Whether it was set, and is no more.
    fn take(&self, block: usize) -> bool {
        if std::ptr::eq(self, &PUBLISHED) {
            crate::finals::unpublished(block * BLOCK, BLOCK);
        }
        self.any(block, block + 1) && {
            let (word, bit) = (block / 64, 1 << (block % 64));
            self.piece(word)
                .is_some_and(|piece| piece[word % Bits::WORDS].fetch_and(!bit, std::sync::atomic::Ordering::SeqCst) & bit != 0)
        }
    }

    fn clear(&self, block: usize) {
        let word = block / 64;
        // A block no longer known clean: what is final there ends first
        // (`crate::finals`, `VICTORY_FINALS`).
        if std::ptr::eq(self, &PUBLISHED) {
            crate::finals::unpublished(block * BLOCK, BLOCK);
        }
        if let Some(piece) = self.piece(word) {
            // Ahead of the protection's change, and seen by whoever the
            // writer tells of its write.
            piece[word % Bits::WORDS].fetch_and(!(1 << (block % 64)), std::sync::atomic::Ordering::SeqCst);
        }
    }

    /// Whether a bit of `[first, last)` is set.
    fn any(&self, first: usize, last: usize) -> bool {
        let mut block = first;
        while block < last {
            let word = block / 64;
            let until = ((word + 1) * 64).min(last);
            let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
            match self.piece(word) {
                Some(piece) => {
                    if piece[word % Bits::WORDS].load(std::sync::atomic::Ordering::SeqCst) & mask != 0 {
                        return true;
                    }
                    block = until;
                }
                // None of the piece's.
                None => block = (word / Bits::WORDS + 1) * Bits::WORDS * 64,
            }
        }
        false
    }

    /// Whether the bits of all of `[first, last)` are set (not so of none).
    fn all(&self, first: usize, last: usize) -> bool {
        let mut block = first;
        while block < last {
            let word = block / 64;
            let until = ((word + 1) * 64).min(last);
            let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
            let Some(piece) = self.piece(word) else {
                return false;
            };
            if piece[word % Bits::WORDS].load(std::sync::atomic::Ordering::Acquire) & mask != mask {
                return false;
            }
            block = until;
        }
        first < last
    }
}

/// The blocks that are read-only by our hand, not written since, and of
/// which the journal holds every write from before that: for those, what
/// [`writes`] answers is in the journal, and neither the kernel, nor the
/// guards' lock, nor [`ASKING`] need be asked.
///
/// Why that is so: a block's bit is set under the guards' lock while the
/// block is clean, by the asking that made it clean, after that asking noted
/// in the journal what it found ([`publish`]). It is cleared under the same
/// lock, before the block becomes writable again ([`open`]) or is forgotten
/// ([`title_memory_remapped`]). So while the bit is set nothing can have
/// written the block through this address, and who sees the bit and looks
/// at the journal after that finds every earlier write in it. A write that
/// comes while the bit is looked at is no different from one that comes just
/// after an asking: the next asking finds the block open.
///
/// So too for the blocks of placeholders that were copied as zeros
/// (`Guards::held`): nothing can be there before the runtime maps it, and
/// it tells of that ([`title_memory_remapped`]) before the title is.
static PUBLISHED: Bits = Bits::new();

/// The blocks read-only by our hand, or about to be: set under the guards'
/// lock ahead of the protection, cleared under it when the block is open
/// again. Who finds none set has no guard to open and need not wait for the
/// lock ([`writing`]): some 700 pieces a frame are landed in memory that is
/// no view.
static PROTECTED: Bits = Bits::new();

/// The blocks the title's bytes were put in beside their guards
/// ([`put_beside`]) and that no asking has told as written since. Such a
/// block is as it was else: read-only, clean, and an asking that finds its
/// bit here takes the bit and tells it as written.
///
/// The bit is set when the bytes are in, at every view of the page, and
/// [`PUBLISHED`]'s is cleared after that. So an asking either finds the bit
/// or came before the title's thread went on from its write; and who takes
/// the bit reads the bytes after.
static BESIDE: Bits = Bits::new();

// From SandBar-developer/VIctory-SandBar ba56603ec8: the arena uploaded on
// write (`crate::arena`, `VICTORY_ARENA_UPLOAD=1`). With no arena taken none
// of this does anything: `crate::arena::range()` is `None`, and the bits
// below are never set.

/// Blocks of the arena uploaded on write (`crate::arena`) that may be
/// written with nobody telling: a view of their page was opened (a write
/// fault there, or ours), or bytes were put in beside a guard. The arena is
/// never asked of the guards, so such a block is noted written at every
/// asking that takes it ([`arena_due_noted`]) for as long as a view of its
/// page is writable, and once more after. Set before the view is writable,
/// as [`BESIDE`] is; with no lock, so a fault may set it.
static ARENA_DUE: Bits = Bits::new();

/// Of [`ARENA_DUE`], the blocks the title wrote at their arena address (the
/// arena's view of a page was guarded with another view's, and faulted):
/// that view too must be guarded again before the block is let go.
static ARENA_FAULTED: Bits = Bits::new();

/// Of the arena uploaded on write, the blocks whose page gained a view
/// outside the arena, or whose arena view was mapped over a page shown
/// outside it ([`views_mapped`]): the next asking that takes them makes
/// those views read-only ([`arena_cover`]). Set together with [`ARENA_DUE`]:
/// the new view was writable before anything guarded it.
static ARENA_COVER: Bits = Bits::new();

/// Since the last frame line: arena blocks with views outside the arena that
/// [`arena_cover`] looked at, those views it made read-only, and blocks it
/// left due because one could not be.
static ARENA_COVERS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// [`ARENA_COVERS`], taken (for `crate::arena::report`).
pub(crate) fn arena_cover_counts() -> [u64; 3] {
    std::array::from_fn(|i| ARENA_COVERS[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// `block` may be written through a view of its page from now on: if it is
/// the arena's, it is noted at every asking until no view is writable.
#[inline]
fn arena_due(block: usize) {
    if crate::arena::holds_block(block) {
        ARENA_DUE.set(block);
    }
}

/// A write fault on guarded `block` (before anything opens it): if it is the
/// arena's, the title wrote it at its own address; else the arena's views of
/// its page are due, whichever way the fault goes on (a fine fault, a store
/// put beside, the block opened).
fn arena_faulted(block: usize) {
    if crate::arena::range().is_none() || !PROTECTED.any(block, block + 1) {
        return;
    }
    if crate::arena::holds_block(block) {
        ARENA_FAULTED.set(block);
        ARENA_DUE.set(block);
    }
    for view in crate::inplace::pages_of(block * BLOCK) {
        arena_due(view / BLOCK);
    }
}

/// The arena's blocks of `[first, last)` in [`ARENA_DUE`] are noted written
/// in the journal, by an asking of their own; each stays due unless every
/// view of its page is guarded again (the arena's own views count only if
/// the title wrote through them, [`ARENA_FAULTED`]). Looked at first, noted
/// after: every write before the look is in the copy that follows.
fn arena_due_noted(first: usize, last: usize) {
    if !arena_due_any(first, last) {
        return;
    }
    let due: Vec<usize> = (first / 64..=(last - 1) / 64)
        .flat_map(|word| BitsOf(ARENA_DUE.word(word) & in_word(word * 64, first, last)).map(move |bit| word * 64 + bit))
        .collect();
    let mut noted = Vec::with_capacity(due.len());
    {
        let g = guards();
        for block in due {
            if !ARENA_DUE.take(block) {
                continue;
            }
            let mut views = crate::inplace::pages_of(block * BLOCK);
            views.push(block * BLOCK);
            let closed = views.iter().map(|&view| view / BLOCK).all(|view| {
                (crate::arena::holds_block(view) && !ARENA_FAULTED.any(view, view + 1))
                    || (g.protected.contains(view) && !fine_open(view))
            });
            if closed {
                ARENA_FAULTED.clear(block);
            } else {
                ARENA_DUE.set(block);
            }
            noted.push(block);
        }
    }
    if noted.is_empty() {
        return;
    }
    let mut j = journal_mut();
    let now = next_asking();
    // As in `owner_note`.
    if j.kept {
        j.ahead_asked = now;
    }
    for block in noted {
        j.notes.note(block, WHOLE, now);
    }
}

/// The arena's blocks of `[first, last)` that are due or whose views changed
/// ([`ARENA_DUE`], [`ARENA_COVER`]): every view of their page outside the
/// arena is made read-only ([`protect_alias`], which notes it aliased), so
/// that the title's write through it faults, and the fault tells the arena's
/// block due ([`arena_faulted`], and [`open_given`] for the page's other
/// views of an aliased block). A block with such a view that cannot be
/// read-only now (left alone, resting, or one of too many views) stays due.
///
/// Why: the arena is asked of no guard, and [`cover`], which made the other
/// views of a guarded page read-only, runs only for what a guard takes. So
/// the title's pool views of the arena's pages (`XMemMapPhysicalPages`)
/// were writable with nothing told: upstream's `VICTORY_ARENA_UPLOAD_CHECK=1`
/// found 0.3-1.3 MB per 5 s differing with nothing noted (RTX 3080).
///
/// Called before [`arena_due_noted`]: its note of a due block comes after
/// the views were made read-only, so it holds every write made through
/// them before.
fn arena_cover(first: usize, last: usize) {
    let Some((lo, hi)) = crate::arena::range() else {
        return;
    };
    let (first, last) = (first.max(lo / BLOCK), last.min(hi / BLOCK));
    if first >= last || !(ARENA_COVER.any(first, last) || ARENA_DUE.any(first, last)) {
        return;
    }
    let blocks: Vec<usize> = (first / 64..=(last - 1) / 64)
        .flat_map(|word| {
            BitsOf((ARENA_COVER.word(word) | ARENA_DUE.word(word)) & in_word(word * 64, first, last)).map(move |bit| word * 64 + bit)
        })
        .collect();
    // (A fault on a view made read-only here is ours to take.)
    install();
    let mut counts = [0u64; 3];
    let g = guards();
    for block in blocks {
        // Before the look at the views: one mapped after it sets it again.
        let changed = ARENA_COVER.take(block);
        let views = crate::inplace::pages_of(block * BLOCK);
        let outside: Vec<usize> = views.iter().map(|&view| view / BLOCK).filter(|&view| !crate::arena::holds_block(view)).collect();
        if outside.is_empty() {
            continue;
        }
        counts[0] += 1;
        // Covered the first time since its views changed: what was written
        // through them before is noted (`views_mapped` set it too).
        if changed {
            ARENA_DUE.set(block);
        }
        // (`VICTORY_VIEW_GUARD=0` guards no other view: such a block is
        // due at every asking.)
        let mut covered = view_guard() && views.len() <= MANY_VIEWS;
        if covered {
            for other in outside {
                let was = g.protected.contains(other);
                let done = protect_alias(&g, other, None);
                covered &= done;
                if done && !was {
                    counts[1] += 1;
                }
            }
        }
        if !covered {
            counts[2] += 1;
            ARENA_DUE.set(block);
        }
    }
    drop(g);
    for (count, n) in ARENA_COVERS.iter().zip(counts) {
        count.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Whether a block of `[first, last)` is in [`ARENA_DUE`] (with no arena
/// uploaded on write, never: not even the bits are looked at).
#[inline]
fn arena_due_any(first: usize, last: usize) -> bool {
    first < last && crate::arena::range().is_some() && ARENA_DUE.any(first, last)
}

/// For the arena's lines: blocks of `[at, end)` in [`ARENA_DUE`].
pub(crate) fn arena_due_blocks(at: usize, end: usize) -> u64 {
    let (first, last) = (at / BLOCK, end / BLOCK);
    if first >= last {
        return 0;
    }
    (first / 64..=(last - 1) / 64).map(|word| (ARENA_DUE.word(word) & in_word(word * 64, first, last)).count_ones() as u64).sum()
}

/// [`views_mapped`] for the arena uploaded on write: of the views `ranges`
/// of the bytes mapped (the new one among them), those in the arena are
/// covered at the next asking ([`ARENA_COVER`]) if any lies outside it, and
/// due until then ([`ARENA_DUE`]: the view outside is writable now).
fn arena_views_mapped(ranges: &[(usize, usize)]) {
    let Some((lo, hi)) = crate::arena::range() else {
        return;
    };
    if !ranges.iter().any(|&(at, n)| at < lo || at.saturating_add(n) > hi) {
        return;
    }
    for &(at, n) in ranges {
        let Some((at, n)) = crate::arena::part(at, n) else {
            continue;
        };
        for block in at / BLOCK..(at + n).div_ceil(BLOCK) {
            ARENA_DUE.set(block);
            ARENA_COVER.set(block);
        }
    }
}

/// How much was put into a block beside its guard since it was last told as
/// written (`crate::titlewrite::MOST`), by a few bits of its number.
static PUT: [std::sync::atomic::AtomicU32; 1 << 13] = [const { std::sync::atomic::AtomicU32::new(0) }; 1 << 13];

fn put_count(block: usize) -> &'static std::sync::atomic::AtomicU32 {
    &PUT[block % PUT.len()]
}

/// Whether [`put_beside`] put it there.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Beside {
    Done,
    /// The block has had its share.
    Full,
    /// Not guarded, or there is no other way to its page, or the runtime is
    /// changing a mapping.
    Cannot,
}

/// Whether a block of `[at, at + len)` is (or is about to be) read-only by
/// our hand. `len` is not 0.
#[inline]
pub(crate) fn guards_any(at: usize, len: usize) -> bool {
    PROTECTED.any(at / BLOCK, (at.saturating_add(len) - 1) / BLOCK + 1)
}

/// The title's bytes for a guarded block, put in by `put` at our own view of
/// the same page: it is given what to add to an address of the block (as by
/// `wrapping_add`). `weight`: how much of the block's share it is.
#[cfg(test)]
pub(crate) fn put_beside(block: usize, weight: u32, put: impl FnOnce(usize)) -> Beside {
    put_beside_parts(block, WHOLE, weight, put)
}

/// [`put_beside`] of bytes that lie in the 4 KiB parts `parts` of the block
/// ([`parts_of`]; [`WHOLE`] when not known), told so with
/// `VICTORY_BESIDE_PARTS` ([`beside_parts`]).
pub(crate) fn put_beside_parts(block: usize, parts: u16, weight: u32, put: impl FnOnce(usize)) -> Beside {
    // What is final there ends first (`crate::finals`, `VICTORY_FINALS`).
    crate::finals::written(block * BLOCK, BLOCK);
    use std::sync::atomic::Ordering::Relaxed;
    if !light() || !view_guard() || !PROTECTED.any(block, block + 1) {
        return Beside::Cannot;
    }
    let count = put_count(block);
    if count.load(Relaxed) + weight > crate::titlewrite::MOST {
        return Beside::Full;
    }
    // No mapping changes until all is told: a view of the page that came
    // after the look at them would not be.
    let Some(_reading) = title_memory_reading_now() else {
        return Beside::Cannot;
    };
    let Some((page, shown)) = crate::inplace::beside_page(block * BLOCK) else {
        return Beside::Cannot;
    };
    // (The check: a part open to the title's writes at any address of the
    // page, or the block opened whole, can change beside the put.)
    let open = |part: usize| {
        shown.iter().filter(|&&view| view != 0).any(|&view| {
            let block = view / BLOCK;
            !PROTECTED.any(block, block + 1) || writable(block * BLOCK + part * KERNEL_PAGE)
        })
    };
    beside_parts::checked_put(page, parts, open, || put(page.wrapping_sub(block * BLOCK)));
    count.fetch_add(weight, Relaxed);
    // The parts after the bytes, before the bits: who takes a bit finds the
    // parts of every put before it (`beside_parts::taken`).
    for view in shown.iter().filter(|&&view| view != 0) {
        beside_parts::note(view / BLOCK, parts);
    }
    for view in shown.iter().filter(|&&view| view != 0) {
        BESIDE.set(view / BLOCK);
        arena_due(view / BLOCK);
    }
    for view in shown.iter().filter(|&&view| view != 0) {
        PUBLISHED.clear(view / BLOCK);
    }
    Beside::Done
}

/// A faulting store of the title's leaves `block` as it is: whether it may be
/// left out (until that has been so often, since the block was taken, that
/// the faults cost more than opening it).
pub(crate) fn nothing_put(block: usize) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let count = put_count(block);
    count.load(Relaxed) < crate::titlewrite::MOST && count.fetch_add(1, Relaxed) < crate::titlewrite::MOST
}

/// The title is about to write block by block around `at`: as by a fault.
pub(crate) fn opened_for_writing(at: usize) {
    // What is final there ends first (`crate::finals`, `VICTORY_FINALS`).
    crate::finals::written(at / BLOCK * BLOCK, BLOCK);
    open_faulted(at);
}

/// Opens the guarded block at `at` for a write of the title's that faulted
/// there (or is about to be made), and notes it opened: how many blocks were
/// opened (0: it was not guarded, or another thread opened it first), and how
/// long the guards' lock was waited for.
///
/// With renderer port #6 the lock is taken shared and the claims of the block
/// and of its page's other views are waited for, in order: the block's state
/// is changed by nobody else meanwhile, and other faults go on beside this.
fn open_faulted(at: usize) -> (usize, std::time::Duration) {
    let block = at / BLOCK;
    let began = std::time::Instant::now();
    if !port_guard() {
        let g = guards();
        let waited = began.elapsed();
        if faults::on() {
            faults::add(faults::LOCK_NS, waited.as_nanos() as u64);
        }
        let opened = open(&g, at, at + 1);
        if opened != 0 {
            g.opened(block);
        }
        return (opened, waited);
    }
    let g = guards_shared();
    let waited = began.elapsed();
    port6_count(P6_FAULT_WAIT_NS, waited.as_nanos() as u64);
    if faults::on() {
        faults::add(faults::LOCK_NS, waited.as_nanos() as u64);
    }
    let mut views: Vec<usize> = vec![block];
    loop {
        let claiming = faults::now();
        let _claims = Claims::wait_for(&views);
        faults::add(faults::CLAIM_NS, faults::since(claiming));
        if !g.protected.contains(block) {
            return (0, waited);
        }
        let given = if g.aliased.contains(block) {
            // (The views as the table has them now, as `open` looks them up;
            // a view mapped after this opens what is guarded of the page
            // again, holding the lock alone: `views_mapped`.)
            let mut now: Vec<usize> = crate::inplace::pages_of(block * BLOCK).into_iter().map(|p| p / BLOCK).collect();
            now.push(block);
            now.sort_unstable();
            now.dedup();
            if now.iter().any(|b| views.binary_search(b).is_err()) {
                // Their claims too, in order: again.
                views = now;
                continue;
            }
            Some(now)
        } else {
            None
        };
        let opened = open_given(&g, at, at + 1, given.as_deref());
        if opened != 0 {
            g.opened(block);
            port6_count(P6_FAULTS, 1);
        }
        return (opened, waited);
    }
}

/// An asking made blocks of `pages` clean and noted them in the journal.
fn publish(pages: &[usize]) {
    if port_guard() {
        // A block's claim while its bit is set: a fault opening it meanwhile
        // clears the bit after this sets it, never before.
        let g = guards_shared();
        for &page in pages {
            let _claim = Claims::wait_for(&[page]);
            if g.publishable(page) {
                PUBLISHED.set(page);
                if BESIDE.any(page, page + 1) {
                    PUBLISHED.clear(page);
                }
            }
        }
        return;
    }
    let g = guards();
    for &page in pages {
        if g.publishable(page) {
            PUBLISHED.set(page);
            // (Put there since: whoever did clears the bit after this is
            // set, or its own bit is found here.)
            if BESIDE.any(page, page + 1) {
                PUBLISHED.clear(page);
            }
        }
    }
}

/// Whether placeholders are known for what they are (`VICTORY_KNOWN_HOLES=0`:
/// every hole is looked at at every asking, as before).
///
/// Most ranges asked about have holes, reservations the title maps its pages
/// into as it streams (231,000 regions, 1,125 of a frame's 1,530 asked view
/// ranges, run next1-1). Such a range was never known whole: each asking put
/// a question to Windows for each of its holes, under the guards' lock, and
/// 111 ms a frame of all threads' time went into waiting for that lock.
fn known_holes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KNOWN_HOLES").is_none_or(|v| v != "0") && light())
}

/// Whether `block` lies in a placeholder: a reservation in which pages come
/// to be only by mapping a view (or an allocation) in its place, which an
/// ordinary commit cannot do.
fn placeholder(block: usize) -> bool {
    /// `MEMORY_REGION_INFORMATION` (ntddk).
    #[repr(C)]
    #[derive(Default)]
    struct Region {
        allocation_base: usize,
        allocation_protect: u32,
        region_type: u32,
        region_size: usize,
        commit_size: usize,
        partition_id: usize,
        node_preference: usize,
    }
    #[link(name = "ntdll", kind = "raw-dylib")]
    unsafe extern "system" {
        fn NtQueryVirtualMemory(
            process: *mut std::ffi::c_void,
            at: *const std::ffi::c_void,
            class: u32,
            out: *mut std::ffi::c_void,
            len: usize,
            returned: *mut usize,
        ) -> i32;
    }
    // (Class 3 answers with the kind of memory in that word, not the flags.)
    const MEMORY_REGION_INFORMATION_EX: u32 = 7;
    const PLACEHOLDER_RESERVATION: u32 = 1 << 8;
    let mut region = Region::default();
    // SAFETY: the answer's room and its size.
    let status = unsafe {
        NtQueryVirtualMemory(
            windows_sys::Win32::System::Threading::GetCurrentProcess(),
            (block * BLOCK) as *const _,
            MEMORY_REGION_INFORMATION_EX,
            (&raw mut region).cast(),
            size_of::<Region>(),
            std::ptr::null_mut(),
        )
    };
    status >= 0 && region.region_type & PLACEHOLDER_RESERVATION != 0
}

/// The runtime gave the title memory at `[at, at + len)`, allocated or
/// committed: what was known of holes there is asked again.
pub fn title_memory_allocated(at: usize, len: usize) {
    // What is final there ends first (`crate::finals`, `VICTORY_FINALS`).
    crate::finals::remapped(at, len);
    crate::known_committed::allocated(at, len);
    refusals_given(at, len);
    // (Title memory may be sealed when cold, `VICTORY_ASK_SEAL`.)
    seal::allocated(at, len);
    if len == 0 || !known_holes() {
        return;
    }
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    // (Before looking: a guard that asked about holes meanwhile asks again
    // before it holds them, `VICTORY_HOLES_KEPT`.)
    holes_kept::told();
    // No known hole there: the lock alone is not taken ([`guards_fast`]).
    if guards_fast() && {
        let g = guards_shared();
        g.held.range(first..last).next().is_none() && g.kept.range(first..last).next().is_none()
    } {
        return;
    }
    let g = guards();
    // (And what `VICTORY_HOLES_KEPT=check` noted.)
    let blocks: Vec<usize> = g.held.range(first..last).chain(g.kept.range(first..last)).collect();
    for block in blocks {
        g.held.remove(block);
        g.kept.remove(block);
        holes_kept::forget(block);
        PUBLISHED.clear(block);
    }
}

/// Whether [`title_memory_written`] and [`title_memory_allocated`] look
/// first, without the guards' lock alone (the bits of `PROTECTED`, the
/// guards shared), whether any block of the range is guarded or a known hole,
/// and take that lock only then (`VICTORY_GUARDS_FAST=1`; off: always, as before).
/// From RAZDA4A-XEN 77d7fd442 (GPL-3.0-or-later): file reads and other
/// writes of the runtime rarely meet a guarded block, and each took the lock
/// every fault and every guarding waits for.
fn guards_fast() -> bool {
    // Off by default: no gain measured (diagnostics A/B, sp1 + sp2: 40.4
    // ms a frame on against 40.35 off in the dormitory, 35.9 both in the cell). Named by
    // `VICTORY_AB` (diagnostics builds): on and off while the title runs.
    #[cfg(feature = "diagnostics")]
    {
        static BIT: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
        if let Some(bit) = *BIT.get_or_init(|| crate::ab::bit("VICTORY_GUARDS_FAST")) {
            return crate::ab::on(bit);
        }
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GUARDS_FAST").is_some_and(|v| v == "1"))
}

/// Once a frame: a hundredth of the known holes are looked at, in case one
/// was filled with nobody telling ([`title_memory_allocated`],
/// [`title_memory_remapped`]), which no title we know does.
pub(crate) fn look_at_holes() {
    const PARTS: usize = 100;
    if !known_holes() {
        return;
    }
    static FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let blocks: Vec<usize> = {
        // (`VICTORY_GUARD_CHUNKS`: shared, bits only read; lobomfz/VIctory-xmem
        // f768c44, Not4Eric.)
        let shared;
        let alone;
        let g: &Guards = if cover_once::guard_chunks() {
            shared = guards_shared();
            &shared
        } else {
            alone = guards();
            &alone
        };
        let from = FROM.load(std::sync::atomic::Ordering::Relaxed);
        let part: Vec<usize> = g.held.range(from..).take(g.held.len() / PARTS + 1).collect();
        FROM.store(part.last().map_or(0, |b| b + 1), std::sync::atomic::Ordering::Relaxed);
        part
    };
    let mut until = 0;
    let mut questions = 0;
    for block in blocks {
        if block >= until {
            until = uncommitted_end(block);
            questions += 1;
        }
        if block >= until {
            // (Or unmapped memory was mapped since the part was taken: told
            // already, and forgotten.)
            let g = guards();
            if g.held.remove(block) {
                PUBLISHED.clear(block);
                holes_kept::forget(block);
                if g.kept.remove(block) {
                    holes_kept::untold(block);
                    continue;
                }
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| {
                    tracing::warn!(
                        address = format_args!("{:#x}", block * BLOCK),
                        "a placeholder of the title's was filled with nobody telling (VICTORY_KNOWN_HOLES=0 asks every time)"
                    );
                });
            }
        }
    }
    holes_kept::count(holes_kept::HUNDREDTH, questions);
}

/// Whether a block of `[start, end)` is view memory read-only by our hand:
/// the kernel keeps no written pages of it and would refuse an asking.
pub(crate) fn guarded(start: usize, end: usize) -> bool {
    PROTECTED.any(start / BLOCK, end.div_ceil(BLOCK))
}

/// [`published`], for `crate::finals`: every block of `[start, end)` known
/// clean by its bit.
pub(crate) fn published_range(start: usize, end: usize) -> bool {
    published(start, end)
}

/// Whether nothing of `[start, end)` can have been written since an asking
/// noted it in the journal ([`PUBLISHED`]).
fn published(start: usize, end: usize) -> bool {
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    // (In this order: who puts something in beside a guard sets the one bit,
    // then clears the other, which an asking that is publishing the block may
    // just be setting.)
    light() && PUBLISHED.all(first, last) && !BESIDE.any(first, last)
}

/// Since the last frame line: what asking about title memory was. Kernel
/// askings and the KiB they walked; view ranges answered by their bits, by
/// the guards whole clean, and block by block; blocks made read-only; blocks
/// opened by ourselves; nanoseconds waiting for the guards' lock and
/// nanoseconds of changing protections (all threads); questions to Windows
/// about holes; kernel askings refused; nanoseconds in kernel askings; the
/// 4 KiB pages they found written.
#[cfg(feature = "diagnostics")]
static ASKS: [std::sync::atomic::AtomicU64; 13] = [const { std::sync::atomic::AtomicU64::new(0) }; 13];

#[cfg(feature = "diagnostics")]
fn tally(what: usize, n: u64) {
    ASKS[what].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

/// [`ASKS`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn asks() -> [u64; 13] {
    std::array::from_fn(|i| ASKS[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// The guards' lock, the wait for it counted.
fn guards_timed() -> std::sync::RwLockWriteGuard<'static, Guards> {
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    let g = guards();
    #[cfg(feature = "diagnostics")]
    tally(7, started.elapsed().as_nanos() as u64);
    g
}

/// [`guards_shared`], the wait for it counted.
fn guards_timed_shared() -> std::sync::RwLockReadGuard<'static, Guards> {
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    let g = guards_shared();
    #[cfg(feature = "diagnostics")]
    tally(7, started.elapsed().as_nanos() as u64);
    g
}

/// [`guards_timed_shared`] for an asking of view memory ([`guard_known`]),
/// the wait counted with `VICTORY_FAULT_CLOCK=1`.
fn asking_shared() -> std::sync::RwLockReadGuard<'static, Guards> {
    let waiting = faults::now();
    let g = guards_timed_shared();
    faults::add(faults::ASK_LOCK_NS, faults::since(waiting));
    g
}

/// A set of blocks, a bit each: a fault, or a look at a range of thousands of
/// blocks, is a few words of it and no walk through a tree of every guarded
/// block there is. Of atomic words (renderer port #6): a thread holding
/// [`GUARDS`] shared changes the bits of the blocks it holds the claims of
/// ([`BUSY`]), while others read and change other blocks' bits of the same
/// words. Who holds the lock alone sees and changes them as before.
struct Blocks(Bits);

impl Blocks {
    /// The blocks of 4 GiB (a piece of [`Bits`]).
    #[cfg(test)]
    const IN_PIECE: usize = Bits::WORDS * 64;

    const fn new() -> Blocks {
        Blocks(Bits::new())
    }

    fn word(&self, word: usize) -> u64 {
        self.0.word(word)
    }

    fn contains(&self, block: usize) -> bool {
        self.word(block / 64) >> (block % 64) & 1 != 0
    }

    /// Whether it was not there.
    fn insert(&self, block: usize) -> bool {
        self.0.set_was(block) == Some(false)
    }

    /// Whether it was there.
    fn remove(&self, block: usize) -> bool {
        self.0.clear_was(block)
    }

    fn insert_all(&self, blocks: std::ops::Range<usize>) {
        for block in blocks {
            self.insert(block);
        }
    }

    /// Those of `range`, in order.
    fn range(&self, range: impl RangeBounds<usize>) -> impl Iterator<Item = usize> + '_ {
        let first = match range.start_bound() {
            Bound::Included(&first) => first,
            Bound::Excluded(&before) => before.saturating_add(1),
            Bound::Unbounded => 0,
        };
        // (Exclusive. No block's number is near the top.)
        let last = match range.end_bound() {
            Bound::Included(&last) => last.saturating_add(1),
            Bound::Excluded(&last) => last,
            Bound::Unbounded => usize::MAX,
        }
        .max(first);
        self.0.set_in(first, last)
    }

    fn len(&self) -> usize {
        self.0.count()
    }

    /// Whether every block of `[first, last)` is there (`range(first..last).count() == last -
    /// first`, a word at a time instead of a block at a time; true for an empty range). `guard`
    /// asks it of every range it is given, under the guards' lock, and a frame's ranges are some
    /// 150,000 blocks. From tshadofr/Leila aa1c8154b (its patch 0029).
    fn all(&self, first: usize, last: usize) -> bool {
        first >= last || self.0.all(first, last)
    }
}

/// Of the 64 blocks from `at` on, those in `[from, to)`, a bit each.
fn in_word(at: usize, from: usize, to: usize) -> u64 {
    let low = from.saturating_sub(at).min(64);
    let high = to.saturating_sub(at).min(64);
    if low >= high { 0 } else { (u64::MAX >> (64 - (high - low))) << low }
}

/// The bits of a word that are set, by number.
struct BitsOf(u64);

impl Iterator for BitsOf {
    type Item = usize;
    fn next(&mut self) -> Option<usize> {
        let bit = (self.0 != 0).then(|| self.0.trailing_zeros() as usize)?;
        self.0 &= self.0 - 1;
        Some(bit)
    }
}

/// Whether a write fault opens the view that was written and leaves the
/// page's other views read-only, not clean any more
/// (`VICTORY_OPEN_ONE_VIEW=0`: opens them all, as before).
///
/// The others were opened (a change of protection each, under the guards'
/// lock, with other faults waiting) and made read-only again when the page
/// was next taken, though the title writes through one of them: 586 faults a
/// frame opened 880 blocks (run faults-1). A write through one left as it was
/// faults, and opens it.
fn open_one_view() -> bool {
    crate::toggled!("VICTORY_OPEN_ONE_VIEW")
}

/// How long a block the title has just opened by a write is left open by
/// those that take it (`VICTORY_GUARD_REST=<microseconds>`, 3,000 unless
/// given; `0`: not at all, as before).
///
/// 220 of a frame's 586 faults came within 3 ms after a refresh had taken the
/// block and made it read-only, while the title was still writing it, and
/// what a refresh takes is asked about again by the next within a millisecond
/// (run faults-1): made read-only, written, opened, up to a dozen times a
/// frame. A block that rests counts as written at each asking, so nothing is
/// missed; it is read-only at the first asking after its rest, which the
/// title's later writes are seen by.
fn rest() -> std::time::Duration {
    #[cfg(test)]
    {
        REST_IN_TEST.get()
    }
    #[cfg(not(test))]
    {
        static US: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        if !crate::toggled!("VICTORY_GUARD_REST") {
            return std::time::Duration::ZERO;
        }
        let us = *US.get_or_init(|| {
            std::env::var("VICTORY_GUARD_REST").ok().and_then(|v| v.trim().parse().ok()).filter(|us| *us > 1).unwrap_or(3000)
        });
        std::time::Duration::from_micros(us)
    }
}

#[cfg(test)]
thread_local! {
    /// [`rest`], for what this thread asks.
    static REST_IN_TEST: std::cell::Cell<std::time::Duration> = const { std::cell::Cell::new(std::time::Duration::ZERO) };
}

struct Guards {
    /// Blocks we made read-only.
    protected: Blocks,
    /// Of those, the ones not written since a copy took them.
    clean: Blocks,
    /// Blocks already copied as zeros. While they remain wholly uncommitted,
    /// the copy can skip hundreds of MB of failing kernel reads per world frame.
    absent: Blocks,
    /// Of those, the ones in placeholders ([`known_holes`]), and those
    /// `VICTORY_HOLES_KEPT` holds.
    held: Blocks,
    /// Of the absent blocks, those `VICTORY_HOLES_KEPT` held (`1`, `all`) or
    /// noted (`check`) ([`holes_kept`]): let go of with the others.
    kept: Blocks,
    /// Blocks that were absent and turned out to be other memory than views
    /// when something was there again: never guarded, copied every time.
    foreign: BTreeSet<usize>,
    /// Blocks (first, past the last) the kernel writes now
    /// ([`kernel_writing`]), and blocks the runtime has unmapped in a change
    /// not yet done ([`title_memory_unmapping`]). Not in the sets above, and
    /// left as they are by [`guard`], which reports them written.
    kernel: Vec<(usize, usize)>,
    changing: Vec<(usize, usize)>,
    /// Blocks whose page is shown at other addresses too and that were made
    /// read-only together with those (which are in it as well): what opens
    /// one opens them all. (A write's range can be huge, `fread`'s, so only
    /// these are looked up.)
    aliased: Blocks,
    /// Blocks opened by a write fault, and when ([`rest`]); and how hot each
    /// is ([`hot_rest`]). Behind a lock of its own: faults note in it holding
    /// [`GUARDS`] shared.
    opened: Mutex<std::collections::HashMap<usize, Opened, std::hash::BuildHasherDefault<PageHash>>>,
}

/// When a write fault opened a block, and how often it had been written again
/// soon after it was taken ([`hot_rest`]).
#[derive(Clone, Copy)]
struct Opened {
    at: std::time::Instant,
    hot: u8,
}

/// How long a block the title writes again soon after each time it is taken
/// rests at most (renderer port #6, `VICTORY_GUARD_HOT=<ms>`; unset or 0:
/// off, [`rest`] for all). A block opened by a fault within its rest and
/// 50 ms more after it last was rests twice as long the next time, up to
/// this; one that stayed clean longer rests [`rest`] again. Such a block is
/// told as written at every asking while it rests (as a resting block always
/// was), so what is missed is nothing; what it costs is a look at its bytes
/// at every refresh of a copy over it instead of a protection change and a
/// fault each time.
fn hot_rest() -> std::time::Duration {
    #[cfg(test)]
    if HOT_IN_TEST.get() != 0 {
        return std::time::Duration::from_millis(HOT_IN_TEST.get());
    }
    #[cfg(feature = "diagnostics")]
    if crate::ab::pick("VICTORY_GUARD_HOT") == Some(false) {
        return std::time::Duration::ZERO;
    }
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let ms = *MS.get_or_init(|| {
        std::env::var("VICTORY_GUARD_HOT").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0).min(1000)
    });
    if ms == 0 || !port_guard() {
        return std::time::Duration::ZERO;
    }
    std::time::Duration::from_millis(ms)
}

impl Opened {
    /// How long a block opened so rests.
    fn rest(&self, rest: std::time::Duration) -> std::time::Duration {
        if self.hot == 0 || rest.is_zero() {
            return rest;
        }
        let most = hot_rest();
        if most.is_zero() {
            return rest;
        }
        rest.saturating_mul(1 << self.hot.min(16)).min(most.max(rest))
    }
}

impl Guards {
    /// `block` is no known hole any more (the runtime told of it): whether
    /// it was held.
    fn forget_hole(&self, block: usize) -> bool {
        self.absent.remove(block);
        self.kept.remove(block);
        holes_kept::forget(block);
        self.held.remove(block)
    }

    /// Whether an asking that took `block` may note it known by its bit
    /// ([`PUBLISHED`]): clean, or a hole held, but not by
    /// `VICTORY_HOLES_KEPT`, whose holds the guard looks at in turns.
    fn publishable(&self, block: usize) -> bool {
        self.clean.contains(block) || (self.held.contains(block) && !self.kept.contains(block))
    }

    fn left_alone(&self, block: usize) -> bool {
        self.kernel.iter().chain(&self.changing).any(|&(first, last)| (first..last).contains(&block))
    }

    /// Whether `block` is left open for now: the title has just written it.
    fn rests(&self, block: usize, rest: std::time::Duration) -> bool {
        // Held open for being written frame after frame ([`hot_unguarded`]).
        if hot_held(block) {
            return true;
        }
        if rest.is_zero() {
            return false;
        }
        let quick = fault_quick();
        if quick && !RESTING.has(block) {
            FAULT_QUICK[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return false;
        }
        let opened = self.opened.lock().unwrap_or_else(|e| e.into_inner());
        let entry = opened.get(&block);
        if quick {
            FAULT_QUICK[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if entry.is_none() {
                // (Under the lock: `opened` sets it under the lock too.)
                RESTING.clear_was(block);
            }
        }
        entry.is_some_and(|o| {
            let elapsed = o.at.elapsed();
            let longer = o.rest(rest);
            if elapsed >= rest && elapsed < longer {
                port6_count(P6_RESTED_HOT, 1);
            }
            elapsed < longer
        })
    }

    /// A write fault opened `block`.
    fn opened(&self, block: usize) {
        const MANY: usize = 1 << 13;
        // (Before the lock of `opened`: the hot blocks' lock is taken alone.)
        hot_faulted(block);
        let rest = rest();
        let mut opened = self.opened.lock().unwrap_or_else(|e| e.into_inner());
        if opened.len() >= MANY {
            let keep = std::time::Duration::from_millis(50).max(hot_rest() + std::time::Duration::from_millis(50));
            opened.retain(|_, o| o.at.elapsed() < keep);
            // With `VICTORY_GUARD_HOT` the blocks opened within its longest
            // rest can be more than this: those of the last 50 ms are kept
            // (clearing them all forgot every hot block, and every rest, at
            // once). What is let go is only guarded again sooner.
            if opened.len() >= MANY && keep > std::time::Duration::from_millis(50) {
                opened.retain(|_, o| o.at.elapsed() < std::time::Duration::from_millis(50));
            }
            if opened.len() >= MANY {
                opened.clear();
            }
        }
        put_count(block).store(0, std::sync::atomic::Ordering::Relaxed);
        let now = std::time::Instant::now();
        let hot = match opened.get(&block) {
            // Written again within its rest and a little more: hotter.
            Some(o) if !hot_rest().is_zero() && now.duration_since(o.at) < o.rest(rest) + std::time::Duration::from_millis(50) => {
                port6_count(P6_HOT, 1);
                o.hot.saturating_add(1).min(16)
            }
            _ => 0,
        };
        if fault_quick() {
            RESTING.set(block);
        }
        opened.insert(block, Opened { at: now, hot });
    }
}

/// Whether blocks the title writes frame after frame are left open instead of
/// being guarded again at each asking (`VICTORY_HOT_UNGUARDED=1`; off by
/// default; A/B-able by that name in diagnostics builds): the frames in a row
/// a block must fault in to be held open, and how many frames it is held.
///
/// Why: some 1,650 write faults a frame are our handler's, 1,190 guarded
/// blocks opened, nearly all of them blocks a refresh had guarded again that
/// same frame (the title writes them every frame): a protection change, a
/// fault, and another protection change each, on the title's threads and the
/// refreshing ones. A block faulted in `VICTORY_HOT_UNGUARDED_FRAMES` frames
/// in a row (3 unless set; a frame may be skipped between two faults) is held
/// open for `VICTORY_HOT_UNGUARDED_HOLD` frames (30 unless set). While held it
/// is what a resting block is ([`rest`]): neither guarded nor clean, so every
/// asking tells it as written and the refreshes compare its bytes with their
/// copies' (`VICTORY_TAKE_ONE_PASS=1` compares in one pass), and nothing the
/// title writes there can be missed. Its other views stay guarded but not
/// clean ([`protect_alias`] leaves a resting block open), so they are told as
/// written too.
///
/// When the hold is over, the next asking guards the block again (a probe):
/// cold, it stays guarded; faulted again within two frames, it is held at once,
/// twice as long each time (up to eight times).
fn hot_unguarded() -> Option<(u32, u64)> {
    #[cfg(test)]
    {
        let set = HOT_UNGUARDED_IN_TEST.get();
        if set.0 != 0 {
            return Some(set);
        }
    }
    static SET: std::sync::OnceLock<(u32, u64)> = std::sync::OnceLock::new();
    let set = || {
        *SET.get_or_init(|| {
            let read = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok());
            let frames = read("VICTORY_HOT_UNGUARDED_FRAMES").unwrap_or(3).clamp(1, 64) as u32;
            let hold = read("VICTORY_HOT_UNGUARDED_HOLD").unwrap_or(30).clamp(1, 1000);
            tracing::info!(frames, hold, "hot blocks left unguarded (VICTORY_HOT_UNGUARDED=1)");
            (frames, hold)
        })
    };
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_HOT_UNGUARDED") {
        return on.then(set);
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    ON.get_or_init(|| crate::switch::on("VICTORY_HOT_UNGUARDED")).then(set)
}

#[cfg(test)]
thread_local! {
    /// [`hot_unguarded`], for what this thread does ((0, _): as set).
    static HOT_UNGUARDED_IN_TEST: std::cell::Cell<(u32, u64)> = const { std::cell::Cell::new((0, 0)) };
    /// The frame [`hot_frame`] reads, for what this thread does.
    static HOT_CLOCK_IN_TEST: std::cell::Cell<Option<&'static std::sync::atomic::AtomicU64>> = const { std::cell::Cell::new(None) };
}

/// The frame the hot blocks count by.
fn hot_frame() -> u64 {
    #[cfg(test)]
    if let Some(clock) = HOT_CLOCK_IN_TEST.get() {
        return clock.load(std::sync::atomic::Ordering::Relaxed);
    }
    crate::frame::current()
}

/// What is known of a block that faulted lately ([`hot_unguarded`]).
#[derive(Clone, Copy, Default)]
struct HotBlock {
    /// The frame of its last fault (or of the end of its hold).
    last: u64,
    /// The frames in a row it faulted in (0: none yet).
    streak: u32,
    /// Held open until this frame (0: not held).
    until: u64,
    /// Holds in a row (each twice as long as the one before, up to 8x).
    holds: u8,
    /// Its hold is over and it is guarded again: faulted soon, held again.
    probing: bool,
}

/// The blocks that faulted lately, with [`hot_unguarded`]. A leaf lock: taken
/// holding the guards (shared or alone) and claims, and nothing is taken
/// holding it.
static HOT_BLOCKS: Mutex<std::collections::HashMap<usize, HotBlock, std::hash::BuildHasherDefault<PageHash>>> =
    Mutex::new(std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()));

/// The blocks held open now ([`hot_unguarded`]): a look at a bit, and the
/// lock of [`HOT_BLOCKS`] only for those set.
static HELD: Bits = Bits::new();

/// Since the last line ([`hot_unguarded_line`]): guards left off a held block
/// at an asking (each told as written instead); blocks held; blocks held again
/// after a hold; holds over (guarded again). And the blocks held now.
static HOT_COUNTS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];
const HU_SKIPPED: usize = 0;
const HU_HELD: usize = 1;
const HU_AGAIN: usize = 2;
const HU_OVER: usize = 3;
static HOT_HOLDING: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);

fn hot_count(what: usize) {
    HOT_COUNTS[what].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

fn hot_lock() -> std::sync::MutexGuard<'static, std::collections::HashMap<usize, HotBlock, std::hash::BuildHasherDefault<PageHash>>> {
    HOT_BLOCKS.lock().unwrap_or_else(|e| e.into_inner())
}

/// A write fault (or the title about to write) opened `block`
/// ([`Guards::opened`]): held open if it faulted in enough frames in a row.
fn hot_faulted(block: usize) {
    let Some((frames, hold)) = hot_unguarded() else {
        return;
    };
    let frame = hot_frame();
    let mut hot = hot_lock();
    if hot.len() >= 1 << 15 {
        hot.retain(|_, h| h.until > frame || h.last + 2 >= frame);
        if hot.len() >= 1 << 15 {
            hot.retain(|_, h| h.until > frame);
        }
    }
    let h = hot.entry(block).or_default();
    if h.until > frame && HELD.any(block, block + 1) {
        // Held, and guarded again some other way (another view's cover):
        // it stays held, open from now on.
        return;
    }
    let soon = h.streak != 0 && frame <= h.last + 2;
    let again = h.probing && soon;
    if again {
        h.holds = (h.holds + 1).min(3);
    } else if h.streak != 0 && frame == h.last {
        // Counted for this frame already.
        return;
    } else if soon {
        h.streak = h.streak.saturating_add(1);
    } else {
        h.streak = 1;
        h.holds = 0;
    }
    h.probing = false;
    h.last = frame;
    if again || h.streak >= frames {
        h.until = frame + (hold << h.holds);
        hot_count(if again { HU_AGAIN } else { HU_HELD });
        if HELD.set_was(block) == Some(false) {
            HOT_HOLDING.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// Whether `block` is held open now ([`hot_unguarded`]); one whose hold is
/// over is let go, and guarded again by the caller.
fn hot_held(block: usize) -> bool {
    if !HELD.any(block, block + 1) || hot_unguarded().is_none() {
        return false;
    }
    let frame = hot_frame();
    let mut hot = hot_lock();
    match hot.get_mut(&block) {
        Some(h) if h.until > frame => {
            hot_count(HU_SKIPPED);
            return true;
        }
        Some(h) => {
            h.until = 0;
            h.probing = true;
            h.last = frame;
            hot_count(HU_OVER);
        }
        None => {}
    }
    if HELD.clear_was(block) {
        HOT_HOLDING.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
    false
}

/// The blocks of `[first, last)` are no longer what they were (unmapped,
/// freed, remapped): none of them is held open.
fn hot_forget(first: usize, last: usize) {
    if !HELD.any(first, last) {
        return;
    }
    let set: Vec<usize> = HELD.set_in(first, last).collect();
    let mut hot = hot_lock();
    for block in set {
        hot.remove(&block);
        if HELD.clear_was(block) {
            HOT_HOLDING.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// The line of the hot blocks ([`hot_unguarded`]), per frame, beside the
/// fault handler's counts.
pub(crate) fn hot_unguarded_line(frames: f64) {
    if frames <= 0.0 {
        return;
    }
    let n: Vec<f64> = HOT_COUNTS.iter().map(|c| c.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames).collect();
    let Some((streak, hold)) = hot_unguarded() else {
        return;
    };
    tracing::info!(
        "hot blocks left unguarded (VICTORY_HOT_UNGUARDED=1) per frame: {:.0} guards left off at askings (each a write fault spared at most), \
         {:.1} MB of them told as written instead (compared by the refreshes); {:.1} blocks held open, {:.1} held again after their hold, \
         {:.1} holds over; {} blocks held now (after {streak} frames of faults in a row, for {hold} frames, up to 8x)",
        n[HU_SKIPPED],
        n[HU_SKIPPED] * BLOCK as f64 / 1e6,
        n[HU_HELD],
        n[HU_AGAIN],
        n[HU_OVER],
        HOT_HOLDING.load(std::sync::atomic::Ordering::Relaxed).max(0),
    );
}

/// Read by many threads at once with renderer port #6 ([`port_guard`]), held
/// alone otherwise and by what changes more than single blocks' states.
static GUARDS: RwLock<Guards> = RwLock::new(Guards {
    protected: Blocks::new(),
    clean: Blocks::new(),
    absent: Blocks::new(),
    held: Blocks::new(),
    kept: Blocks::new(),
    foreign: BTreeSet::new(),
    kernel: Vec::new(),
    changing: Vec::new(),
    aliased: Blocks::new(),
    opened: Mutex::new(std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new())),
});

/// The guards, alone.
fn guards() -> std::sync::RwLockWriteGuard<'static, Guards> {
    if let Ok(g) = GUARDS.try_write() {
        return g;
    }
    waited(3, || {
        spun(|| match GUARDS.try_write() {
            Ok(g) => Some(g),
            Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => None,
        })
        .unwrap_or_else(|| GUARDS.write().unwrap_or_else(|e| e.into_inner()))
    })
}

/// The guards, shared (renderer port #6): what changes a block's state holds
/// its claim ([`Claims`]).
fn guards_shared() -> std::sync::RwLockReadGuard<'static, Guards> {
    if let Ok(g) = GUARDS.try_read() {
        return g;
    }
    waited(3, || {
        spun(|| match GUARDS.try_read() {
            Ok(g) => Some(g),
            Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => None,
        })
        .unwrap_or_else(|| GUARDS.read().unwrap_or_else(|e| e.into_inner()))
    })
}

// From trustno1-coder/VIctory-NVIDIA PR #3523 (lexical-scope), via
// ByBogdy/victory-bogdy c4dbea2857: the guards' lock is tried again for a
// while before the thread sleeps for it.
/// How long a thread that finds the guards' lock held tries again before it
/// sleeps for it (`VICTORY_GUARD_SPIN=<microseconds>`, at most 1000; unset,
/// 0 or not a number: it sleeps at once, as before).
///
/// Upstream (RTX 3080 Ti, 24 logical processors) the lock was held ~11 us at
/// a time, over a thousand times a frame, by refreshes guarding: the
/// preparing went 43.5 -> 38.0 / 53.0 -> 44.0 / 63.6 -> 53.2 ms by draw
/// bucket in one pair of runs; ByBogdy made 50 us its default after play
/// tests on a 6-core Zen 2 (with its submit split). A waiter that sleeps is
/// woken through the scheduler, and threads that come meanwhile take the
/// lock ahead of it; one that tries again has it as the holder lets go. The
/// cost: a spinner takes time from its SMT sibling. What it changes shows in
/// the "waits for the write trackers' locks" line (guards: waits, time, and
/// with this how many were had by trying again).
fn guard_spin_us() -> u64 {
    static US: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *US.get_or_init(|| {
        let us = guard_spin_from(std::env::var("VICTORY_GUARD_SPIN").ok().as_deref());
        if us != 0 {
            tracing::info!(us, "the guards' lock is tried again before sleeping for it (VICTORY_GUARD_SPIN)");
        }
        us
    })
}

/// [`guard_spin_us`] from the variable's value.
fn guard_spin_from(value: Option<&str>) -> u64 {
    value.and_then(|v| v.trim().parse().ok()).unwrap_or(0u64).min(1000)
}

/// Since the last line: guard locks had by trying again ([`spun`]), and
/// tries that gave up and slept.
#[cfg(feature = "diagnostics")]
static GUARD_SPUN: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// `take` tried again for [`guard_spin_us`]; `None` if it never had it in
/// that time (or the switch is off).
fn spun<G>(mut take: impl FnMut() -> Option<G>) -> Option<G> {
    let us = guard_spin_us();
    if us == 0 {
        return None;
    }
    let until = std::time::Instant::now() + std::time::Duration::from_micros(us);
    loop {
        for _ in 0..32 {
            std::hint::spin_loop();
        }
        if let Some(g) = take() {
            #[cfg(feature = "diagnostics")]
            GUARD_SPUN[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Some(g);
        }
        if std::time::Instant::now() >= until {
            #[cfg(feature = "diagnostics")]
            GUARD_SPUN[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return None;
        }
    }
}

/// The 4 KiB pages of title memory that what shaders wrote was put into,
/// and the frame it last was: in pieces made when first needed and never let
/// go. Some 20,000 pages a frame are noted by the relay and the landing
/// threads: in a map behind one lock that was 309 waits for it and 280 looks
/// at its table in the 40 s of a profile, as many as all else of the landings'
/// notes (run faults-5).
struct Landed([std::sync::atomic::AtomicPtr<LandedPiece>; Landed::PIECES]);

/// Of 256 MiB: the frame (its low 31 bits and one), 0 for never.
type LandedPiece = [std::sync::atomic::AtomicU32; Landed::PAGES];

impl Landed {
    const PAGES: usize = 1 << 16;
    /// 128 TiB, what a process has.
    const PIECES: usize = 1 << 19;

    fn stamp(frame: u64) -> u32 {
        (frame as u32 & 0x7fff_ffff) + 1
    }

    fn note(&self, page: usize, frame: u64) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed};
        let Some(place) = self.0.get(page / Landed::PAGES) else {
            return;
        };
        let mut piece = place.load(Acquire);
        if piece.is_null() {
            let made: Box<LandedPiece> = Box::new([const { std::sync::atomic::AtomicU32::new(0) }; Landed::PAGES]);
            let made = Box::into_raw(made);
            piece = match place.compare_exchange(std::ptr::null_mut(), made, AcqRel, Acquire) {
                Ok(_) => made,
                Err(there) => {
                    // SAFETY: made just now, and another thread's is there.
                    drop(unsafe { Box::from_raw(made) });
                    there
                }
            };
        }
        // SAFETY: a piece, which is never freed.
        let at = unsafe { &(&*piece)[page % Landed::PAGES] };
        let stamp = Landed::stamp(frame);
        // (Most are noted several times a frame: no write then.)
        if at.load(Relaxed) != stamp {
            at.store(stamp, Relaxed);
        }
    }

    /// Whether `page` was noted in a frame from `since` on, up to `now`.
    fn since(&self, page: usize, since: u64, now: u64) -> bool {
        let Some(place) = self.0.get(page / Landed::PAGES) else {
            return false;
        };
        // SAFETY: null, or a piece, which is never freed.
        let Some(piece) = (unsafe { place.load(std::sync::atomic::Ordering::Acquire).as_ref() }) else {
            return false;
        };
        let stamp = piece[page % Landed::PAGES].load(std::sync::atomic::Ordering::Relaxed);
        stamp != 0 && u64::from(Landed::stamp(now).wrapping_sub(stamp) & 0x7fff_ffff) <= now.saturating_sub(since)
    }
}

static LANDED: Landed = Landed([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Landed::PIECES]);

/// A page's number, spread.
#[derive(Default)]
struct PageHash(u64);

impl std::hash::Hasher for PageHash {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u64(u64::from(byte));
        }
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0 ^ n).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(26).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
}

/// What shaders wrote is about to go into title memory at `[at, at + len)`.
pub(crate) fn landing(at: usize, len: usize) {
    // What is final there ends first (`crate::finals`, `VICTORY_FINALS`).
    crate::finals::written(at, len);
    // Other copies of synced memory only the GPU uses hold it so no more
    // (`crate::recomp_mem`).
    crate::recomp_mem::invalidate(at, len);
    // (An asking made early pending: counted, and noted after the guards
    // are open, `next::note_ours`.)
    let early = next::pending();
    if early {
        next::landed();
    }
    unreset::landing(at, len);
    {
        let frame = crate::frame::current();
        let (first, last) = (at / KERNEL_PAGE, (at + len.max(1) - 1) / KERNEL_PAGE);
        (first..=last).for_each(|page| LANDED.note(page, frame));
        for (block, others) in elsewhere(at, len) {
            let block = block / KERNEL_PAGE;
            let here = first.max(block)..=last.min(block + BLOCK / KERNEL_PAGE - 1);
            for other in others {
                here.clone().for_each(|page| LANDED.note(page - block + other / KERNEL_PAGE, frame));
                crate::shadow::alias_landed(other);
                // (The same bytes at the arena's address of the page, noted
                // after them by the caller's `crate::arena::Noting`.)
                if crate::arena::range().is_some() && !here.is_empty() {
                    let (from, to) = ((*here.start() - block) * KERNEL_PAGE, (*here.end() + 1 - block) * KERNEL_PAGE);
                    crate::arena::wrote(other + from, to - from);
                }
            }
        }
    }
    writing(at, len);
    if early {
        next::note_ours(at, len);
    }
}


/// What shaders wrote went into title memory through another view of the
/// same pages (`crate::inplace::beside`): `pages` (of 4 KiB, by number)
/// hold some of it, all of them in `spans` (address, bytes).
///
/// Nothing faulted and no guard was opened. A guarded block stays read-only,
/// clean, and known by its bit ([`PUBLISHED`]), all of which say that the
/// title wrote nothing there: our write is an entry of the journal, which
/// every answer about the block comes from, the quick ones and the guards'
/// alike (a block whose guard is off they report anyway). So neither the
/// guards' lock nor a protection is touched here, or by the next refresh.
/// Noted after the bytes are in, never before: a copy that read the block
/// before they were did so with the number of an asking made before that,
/// which is under the one given here, and takes it again; noted before, a
/// copy could read the older bytes with a number above the note's.
///
/// Returns the note's number, and for each 64 KiB block noted the number of
/// the block's last write before (0: none is known).
pub(crate) fn landed_beside(pages: &[usize], spans: &[(usize, usize)]) -> (u64, Vec<(usize, u64)>) {
    landed_noted(pages, spans, true)
}

/// As [`landed_beside`], at `spans` alone: not at the other addresses of
/// their pages (the caller names those it wants noted, and leaves out those
/// no copy holds: `crate::port::wrote_shared`, `VICTORY_PORT_HOT_SHARE`).
pub(crate) fn landed_at(pages: &[usize], spans: &[(usize, usize)]) -> (u64, Vec<(usize, u64)>) {
    landed_noted(pages, spans, false)
}

fn landed_noted(pages: &[usize], spans: &[(usize, usize)], spread: bool) -> (u64, Vec<(usize, u64)>) {
    // What is final there ends first (`crate::finals`, `VICTORY_FINALS`).
    for &(at, len) in spans {
        crate::finals::written(at, len);
    }
    let mut before = Vec::with_capacity(spans.len());
    let noted;
    // The same pages at other addresses: copies of the memory there have not
    // what was put in either.
    let elsewhere: Vec<(usize, Vec<usize>)> = if spread { spans.iter().flat_map(|&(at, len)| elsewhere(at, len)).collect() } else { Vec::new() };
    for other in elsewhere.iter().flat_map(|(_, others)| others) {
        crate::shadow::alias_landed(*other);
    }
    {
        let frame = crate::frame::current();
        for &page in pages {
            LANDED.note(page, frame);
        }
        for (block, others) in &elsewhere {
            let first = block / KERNEL_PAGE;
            for &page in pages.iter().filter(|&&page| (first..first + BLOCK / KERNEL_PAGE).contains(&page)) {
                others.iter().for_each(|other| LANDED.note(page - first + other / KERNEL_PAGE, frame));
            }
        }
    }
    {
        let mut blocks: Vec<(usize, u16)> = Vec::with_capacity(spans.len());
        for &page in pages {
            let (block, part) = (page / PARTS, 1u16 << (page % PARTS));
            match blocks.last_mut() {
                Some((last, parts)) if *last == block => *parts |= part,
                _ => blocks.push((block, part)),
            }
        }
        let others = || elsewhere.iter().flat_map(|(_, others)| others.iter().map(|other| other / PAGE));
        if port_journal() {
            // Renderer port #7: shared, the parts of its pages held.
            let j = journal();
            let mut held = j.notes.hold(shards_of_pages(blocks.iter().map(|b| b.0).chain(others())), true);
            let now = next_asking();
            noted = now;
            for (block, parts) in blocks {
                before.push((block, held.note(block, parts, now)));
            }
            for other in others() {
                held.note(other, WHOLE, now);
            }
            port7_count(P7_SHARED_NOTES, 1);
        } else {
            let mut j = journal_mut();
            let now = next_asking();
            noted = now;
            for (block, parts) in blocks {
                before.push((block, j.notes.note(block, parts, now)));
            }
            for other in others() {
                j.notes.note(other, WHOLE, now);
            }
        }
    }
    for &(at, len) in spans {
        // A placed texture there changes with no descriptor written.
        crate::descriptor::host::remapped(at, len);
    }
    for other in elsewhere.into_iter().flat_map(|(_, others)| others) {
        crate::descriptor::host::remapped(other, BLOCK);
    }
    (noted, before)
}

/// What shaders wrote went into 64 KiB block `block` of memory the kernel
/// watches, through the title's own address (`VICTORY_LAND_TAKEN_TITLE`,
/// `crate::land`), and its bytes are in. The kernel is asked about the block
/// now, as [`writes`] asks it (its bits reset), and what it found is noted
/// with a number of this asking's own: our write, and whatever the title
/// wrote there since the block was last asked about, which cannot be told
/// apart from it here. Whatever the title writes after this has a higher
/// number. Returns the number (no note if nothing was found: another asking
/// took our write, under a lower number), `None` for memory the kernel does
/// not watch (views, memory whose owner tells its writes).
pub(crate) fn landed_title(block: usize) -> Option<u64> {
    if !title_watched(block) {
        return None;
    }
    let (first, last) = (block, block + 1);
    let _who = crate::host::clock::Who::of(crate::host::clock::who::LANDING);
    // Asked, and the answer noted, with the block held, as in `writes`.
    let _range = Asking::hold(first, last);
    let pages = kernel_written(first, last)?;
    Some(note_landed(first, last, &pages))
}

/// Whether the blocks one landing job put through the title's own address
/// are asked about a run of neighbours at a time, one kernel asking per run
/// ([`landed_title_runs`]), instead of one per block ([`landed_title`])
/// (`VICTORY_LAND_ASK_RUNS=1`; off by default, to be measured).
///
/// Why: with `VICTORY_LAND_TAKEN_TITLE` and `VICTORY_LAND_TAKEN_SHARED` every
/// block a job landed through the title's address is a kernel asking of its
/// own on the landing threads, while the submissions' asking walks gigabytes
/// a frame on the thread kept for it; the kernel's askings of one process
/// wait for each other (see [`ahead_gap`]), so each of the many small ones
/// both costs its call and comes between the big ones. The submit clock tells
/// how many there are and how often both sides were in the kernel at once.
///
/// What is the same: each run is held ([`Asking`]) while it is asked about
/// and what it found noted, under one number, as [`landed_title`] does for
/// one block; every block of the run is answered with that number (after
/// its bytes were in, as there). A run the kernel refuses (across two
/// reservations) is asked about block by block, as before.
pub(crate) fn land_ask_runs() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_LAND_ASK_RUNS"))
}

/// Whether a landing job's blocks are asked about together
/// ([`land_ask_runs`], or combined with other landing threads' with
/// `VICTORY_LAND_ASK_COMBINE=1`, [`combine`]): then [`landed_title_batch`].
pub(crate) fn land_ask_batched() -> bool {
    land_ask_runs() || combine::on()
}

/// [`landed_title_runs`] of `blocks` (in order, each once), or with
/// `VICTORY_LAND_ASK_COMBINE=1` the same asked together with other landing
/// threads' blocks ([`combine::landed_title_combined`]).
pub(crate) fn landed_title_batch(blocks: &[usize]) -> Vec<Option<u64>> {
    if combine::on() {
        return combine::landed_title_combined(blocks);
    }
    landed_title_runs(blocks)
}

/// Whether [`landed_title`] would ask the kernel about `block`: memory the
/// kernel watches, not ours told by its owner, not a view.
fn title_watched(block: usize) -> bool {
    let (first, last) = (block, block + 1);
    !(owned(first, last) || light() && PROTECTED.any(first, last) || known_views(first, last) || refused_as_view(first * PAGE, last * PAGE))
}

/// [`landed_title`] of each of `blocks` (in order, each once), neighbours
/// asked about together ([`land_ask_runs`]): for each, the number, or `None`
/// where [`landed_title`] answers `None`.
pub(crate) fn landed_title_runs(blocks: &[usize]) -> Vec<Option<u64>> {
    debug_assert!(blocks.windows(2).all(|w| w[0] < w[1]));
    let _who = crate::host::clock::Who::of(crate::host::clock::who::LANDING);
    let mut out: Vec<Option<u64>> = vec![None; blocks.len()];
    let mut i = 0;
    while i < blocks.len() {
        if !title_watched(blocks[i]) {
            i += 1;
            continue;
        }
        let mut k = i + 1;
        while k < blocks.len() && blocks[k] == blocks[k - 1] + 1 && k - i < AHEAD_MAX && title_watched(blocks[k]) {
            k += 1;
        }
        let (first, last) = (blocks[i], blocks[k - 1] + 1);
        if k - i == 1 {
            out[i] = landed_title(first);
            i = k;
            continue;
        }
        let asked = {
            let _range = Asking::hold(first, last);
            kernel_written(first, last).map(|pages| note_landed(first, last, &pages))
        };
        match asked {
            Some(now) => out[i..k].iter_mut().for_each(|o| *o = Some(now)),
            // Refused whole: each block alone, as before.
            None => {
                for (o, &block) in out[i..k].iter_mut().zip(&blocks[i..k]) {
                    *o = landed_title(block);
                }
            }
        }
        i = k;
    }
    out
}

/// For `VICTORY_LAND_ASK_LATE` (`crate::land::Late`): `blocks` (in order,
/// each once) cut into spans each asked about by one kernel asking
/// ([`landed_title_span`]), as index ranges of `blocks`. Two blocks are in
/// one span if no more than `gap` blocks lie between them and every block
/// from the first to the last is memory [`landed_title`] would ask about
/// (so the kernel is never asked about views or memory whose owner tells
/// its writes). Blocks [`landed_title`] would not ask about are spans of
/// their own (answered `None`).
pub(crate) fn land_spans(blocks: &[usize], gap: usize) -> Vec<std::ops::Range<usize>> {
    debug_assert!(blocks.windows(2).all(|w| w[0] < w[1]));
    let mut out = Vec::new();
    let mut i = 0;
    while i < blocks.len() {
        if !title_watched(blocks[i]) {
            out.push(i..i + 1);
            i += 1;
            continue;
        }
        let mut k = i + 1;
        while k < blocks.len()
            && blocks[k] - blocks[k - 1] <= gap + 1
            && blocks[k] + 1 - blocks[i] <= AHEAD_MAX
            && (blocks[k - 1] + 1..=blocks[k]).all(title_watched)
        {
            k += 1;
        }
        out.push(i..k);
        i = k;
    }
    out
}

/// [`landed_title`] of each of `blocks` (one span of [`land_spans`]), the
/// kernel asked once about all of `[blocks[0], last + 1)`, the blocks
/// between them too: the answer is noted as any asking's is (every page it
/// found under one number, the range held meanwhile), and every block of
/// `blocks` is answered with that number, after its bytes were in, as
/// [`landed_title`] answers. The pages found in the blocks between are the
/// title's writes, noted as an asking of them would have noted them (no
/// write is lost: the kernel's bits it reset are in the journal).
/// A span the kernel refuses (across two reservations) is asked about as
/// [`landed_title_runs`] asks.
pub(crate) fn landed_title_span(blocks: &[usize]) -> Vec<Option<u64>> {
    let (Some(&first), Some(&last)) = (blocks.first(), blocks.last()) else {
        return Vec::new();
    };
    if blocks.len() == 1 {
        return vec![landed_title(first)];
    }
    if !title_watched(first) {
        return landed_title_runs(blocks);
    }
    let _who = crate::host::clock::Who::of(crate::host::clock::who::LANDING);
    let asked = {
        let _range = Asking::hold(first, last + 1);
        kernel_written(first, last + 1).map(|pages| note_landed(first, last + 1, &pages))
    };
    match asked {
        Some(now) => vec![Some(now); blocks.len()],
        None => landed_title_runs(blocks),
    }
}

/// What [`landed_title`] does with what the kernel found in `[first, last)`
/// (held): noted under a number of its own, which it returns; nothing found,
/// a number taken with the range's notes held.
fn note_landed(first: usize, last: usize, pages: &[(usize, u16)]) -> u64 {
    if pages.is_empty() {
        let j = journal();
        let _held = j.notes.hold(shards_of(first, last), false);
        return next_asking();
    }
    if port_journal() {
        let j = journal();
        let mut held = j.notes.hold(shards_of(first, last) | shards_of_pages(pages.iter().map(|p| p.0)), true);
        let now = next_asking();
        for &(page, parts) in pages {
            held.note(page, parts, now);
        }
        port7_count(P7_SHARED_NOTES, 1);
        return now;
    }
    let mut j = journal_mut();
    let now = next_asking();
    for &(page, parts) in pages {
        j.notes.note(page, parts, now);
    }
    now
}

/// Whether every write of the title's to 64 KiB block `block` so far is in
/// the journal ([`PUBLISHED`]).
pub(crate) fn block_published(block: usize) -> bool {
    published(block * BLOCK, (block + 1) * BLOCK)
}

/// Whether shaders' writes went into a page of `[at, at + len)` in the last
/// `frames` frames.
pub(crate) fn landed_lately(at: usize, len: usize, frames: u64) -> bool {
    let now = crate::frame::current();
    (at / 4096..=(at + len.max(1) - 1) / 4096).any(|page| LANDED.since(page, now.saturating_sub(frames), now))
}

/// Whether every block of `[at, at + len)` is view memory written since a
/// host copy last took it: guarded then, and the guard is off. (Written by
/// the title, or by us putting a flight's shader writes into it, if not
/// beside the guard, [`landed_beside`].) Not for
/// blocks no copy ever took, which were never guarded: the caller's range
/// lies in a copy a flight was given, which took all of it. (Nor for blocks
/// read-only by way of another view of their page: whether they were written
/// since is not known.)
pub(crate) fn written_since_taken(at: usize, len: usize) -> bool {
    if len == 0 {
        return false;
    }
    let g = guards();
    (at / BLOCK..=(at + len - 1) / BLOCK)
        .all(|b| !g.clean.contains(b) && !g.absent.contains(b) && !g.protected.contains(b))
}

/// For view memory: the pages of `[start, end)`'s blocks written since
/// they were last guarded (all of a block's pages), guarding them again
/// before the caller copies them. `None` if the memory is not a view.
#[cfg(test)]
fn guard(start: usize, end: usize) -> Option<Vec<usize>> {
    guard_parts(start, end).map(|written| written.into_iter().map(|w| w.0).collect())
}

// From johncitizen/VIctory-NVIDIA b316544ed0 (`VICTORY_KEEP_GUARD_LOCK`).
/// Whether a refresh guarding view memory keeps the guards' lock from its
/// first look at the range to its work on the written blocks when there is
/// no hole to ask Windows about (`VICTORY_KEEP_GUARD_LOCK=1`; off by default:
/// let go and taken again, as before). The lock is let go only so that the
/// question about the holes is asked without it; with no hole, nothing is
/// asked, and the second take was a second wait behind the title's write
/// faults, which queue for the same lock (one take of two for each refresh
/// that finds a written block). Not with renderer port #6
/// (`VICTORY_PORT_GUARD`), whose first look is shared.
fn keep_guard_lock() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_KEEP_GUARD_LOCK").is_some_and(|v| v == "1");
        if on {
            tracing::info!("refreshes keep the guards' lock when no hole is to be asked about (VICTORY_KEEP_GUARD_LOCK)");
        }
        on
    })
}

/// Since the last line: guard locks kept from the first look
/// ([`keep_guard_lock`]).
static KEPT_GUARD_LOCK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The line of [`keep_guard_lock`], per frame, while it is on.
pub(crate) fn keep_guard_line(frames: f64) {
    if !keep_guard_lock() || frames <= 0.0 {
        return;
    }
    let kept = KEPT_GUARD_LOCK.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames;
    tracing::info!("guards' locks kept from a refresh's first look per frame (VICTORY_KEEP_GUARD_LOCK=1): {kept:.0}");
}

/// [`guard`], each block written with its parts written (a bit each 4 KiB;
/// all of them but where fine faults know, [`guard_fine`]).
fn guard_parts(start: usize, end: usize) -> Option<Vec<(usize, u16)>> {
    // A range whose first block the guards hold already (read-only by our
    // hand, or noted absent) is a view: no question to Windows. The
    // question walks the page tables to the end of the pages that share the
    // first one's state, and a guarded view is one long run of read-only
    // pages: 0.6 ms for the title's 174 MB heap, 16 times a frame, and most
    // of the 68 ms a frame of "guards" (run 58).
    // `VICTORY_GUARD_ASK=1` asks every time, as before.
    static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    let known = !*ASK.get_or_init(|| std::env::var_os("VICTORY_GUARD_ASK").is_some_and(|v| v == "1"))
        && (PROTECTED.any(first, first + 1) || {
            // (Renderer port #6: shared, a look only.)
            let of = |g: &Guards| g.protected.contains(first) || g.absent.contains(first);
            if port_guard() { of(&guards_timed_shared()) } else { of(&guards_timed()) }
        });
    if !known && !is_view(start, end) {
        return None;
    }
    install();
    Some(guard_known(first, last))
}

/// [`guard`] of the blocks `[first, last)`, known to be view memory: the
/// blocks written, with their parts written ([`guard_parts`]). Its callers hold the range ([`Asking`], [`Askings`]).
// From readmet3xt-lab/foxhound dd8c48abb (`guard_locked` there; the guards'
// lock is not handed through here: renderer port #6 takes it shared).
fn guard_known(first: usize, last: usize) -> Vec<(usize, u16)> {
    // With `VICTORY_KEEP_GUARD_LOCK`: the lock of the first look, kept for
    // the work below when no hole needs asking about.
    let mut kept: Option<std::sync::RwLockWriteGuard<'static, Guards>> = None;
    // The holes that an ordinary commit may have filled, with no word of the
    // runtime's. Windows is asked with the lock not held (the range is, no
    // other thread asks about it: `ASKING`); what the runtime tells meanwhile
    // takes the block out of the set, and it is looked at as any other.
    // (With whether `VICTORY_HOLES_KEPT=check` noted it already.) And the
    // holes `VICTORY_HOLES_KEPT` holds whose turn this frame is and that were
    // not looked at in it ([`holes_kept::Looks`]).
    let holding = holes_kept::mode();
    let told = holes_kept::told_now();
    let looks = holes_kept::Looks::now();
    let (unsure, due): (Vec<(usize, bool)>, Vec<usize>) = {
        let of = |g: &Guards| -> Option<(Vec<(usize, bool)>, Vec<usize>)> {
            // (A word at a time: tshadofr/Leila aa1c8154b.)
            if g.clean.all(first, last) && !BESIDE.any(first, last) {
                return None;
            }
            let unsure = g.absent.range(first..last).filter(|block| !g.held.contains(*block));
            Some(if holding == holes_kept::Kept::Off {
                (unsure.map(|block| (block, false)).collect(), Vec::new())
            } else {
                (
                    unsure.map(|block| (block, g.kept.contains(block))).collect(),
                    holes_kept::held_to_look_at(g, first, last, looks),
                )
            })
        };
        // (Renderer port #6: shared, a look only. A block a fault opens
        // meanwhile was clean, read-only and unwritten when looked at.)
        let unsure = if port_guard() {
            of(&asking_shared())
        } else if keep_guard_lock() {
            let g = guards_timed();
            let unsure = of(&g);
            if unsure.as_ref().is_some_and(|(unsure, due)| unsure.is_empty() && due.is_empty()) {
                kept = Some(g);
            }
            unsure
        } else {
            of(&guards_timed())
        };
        match unsure {
            Some(unsure) => unsure,
            None => {
                // Nothing written, mapped or new since the range was last taken.
                #[cfg(feature = "diagnostics")]
                tally(3, 1);
                return Vec::new();
            }
        }
    };
    let mut came: Vec<(usize, bool)> = Vec::new();
    // The holes found again that `VICTORY_HOLES_KEPT` keeps: the block asked
    // about, and the block.
    let mut keep = holes_kept::Keep { blocks: Vec::new(), kept: holding, told, stamp: looks.stamp };
    let (mut uncommitted_until, mut asked, mut keeps, mut questions) = (first, first, false, 0);
    for (block, noted) in unsure {
        // One question for the blocks of a region.
        if block >= uncommitted_until {
            uncommitted_until = uncommitted_end(block);
            asked = block;
            questions += 1;
            keeps = uncommitted_until > block && holes_kept::keeps(block, holding);
            #[cfg(feature = "diagnostics")]
            tally(9, 1);
        }
        if block >= uncommitted_until {
            // The hole may have been given up, and its address be the
            // title's heap's, or code's, now: not ours to guard.
            came.push((block, is_view(block * BLOCK, (block + 1) * BLOCK)));
        } else if keeps && !noted {
            keep.blocks.push((asked, block));
        }
    }
    holes_kept::count(holes_kept::REFRESH, questions);
    // The holes `VICTORY_HOLES_KEPT` holds, looked at in their turn, one
    // question a region: one that a commit filled with nobody telling
    // (another view of a reserved section, or the title's own) is let go of,
    // and its bytes are taken now.
    let mut until = first;
    let mut looked = 0;
    for block in due {
        if block >= until {
            until = uncommitted_end(block);
            looked += 1;
        }
        if block >= until {
            came.push((block, is_view(block * BLOCK, (block + 1) * BLOCK)));
        }
    }
    holes_kept::count(holes_kept::LOOKED_AT, looked);
    let rest = rest();
    if port_guard() {
        // (Renderer port #6: known for a view from now on.)
        if !VIEWS.all(first, last) {
            (first..last).for_each(|block| VIEWS.set(block));
        }
        return guard_shared(first, last, &came, &keep, rest);
    }
    let mut g = match kept {
        Some(g) => {
            KEPT_GUARD_LOCK.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            g
        }
        None => guards_timed(),
    };
    #[cfg(feature = "diagnostics")]
    tally(4, 1);
    for &(block, view) in &came {
        holes_kept::came(&g, block);
        if g.absent.remove(block) && !view {
            g.foreign.insert(block);
        }
    }
    holes_kept::keep_holes(&g, &keep);
    // The range's blocks that are neither clean nor known to be holes. A
    // frame asks about some 10 GB of view memory, 150,000 blocks, nearly all
    // clean.
    let mut written = Vec::new();
    for word in first / 64..last.div_ceil(64) {
        let known = g.clean.word(word) & !BESIDE.word(word) | g.absent.word(word);
        written.extend(BitsOf(!known & in_word(word * 64, first, last)).map(|bit| word * 64 + bit));
    }
    // Blocks the card owns (`crate::gpu_owned`) are not ours to guard, and
    // nothing writes them unseen: told nothing, left as they are.
    if crate::gpu_owned::any_owned() {
        written.retain(|&block| !crate::gpu_owned::is_owned_block(block));
    }
    fine_close_runs(&g, &written, rest, false);
    let mut run: Option<(usize, usize)> = None;
    let mut told: Vec<(usize, u16)> = Vec::with_capacity(written.len());
    for &block in &written {
        if let Some((from, to)) = run
            && to != block
        {
            protect(&g, from, to);
            run = None;
            // Faults of the title's wait for the lock: each block is done on
            // its own, and looked at anew below.
            drop(g);
            g = guards_timed();
        }
        // Told as written by this, and read by the caller after.
        let took = BESIDE.take(block);
        if took {
            put_count(block).store(0, std::sync::atomic::Ordering::Relaxed);
        }
        // What was put beside its guard (`VICTORY_BESIDE_PARTS`): 0 nothing,
        // else its parts, or all of it.
        let beside = beside_parts::taken(block, took);
        if g.protected.contains(block) {
            // Read-only by way of another view of its page, or not clean
            // because one could not be made so. (Or clean, and bytes were put
            // in beside the guard: it stays.)
            if let Some((from, to)) = run.take() {
                protect(&g, from, to);
            }
            if g.clean.contains(block) {
                // Read-only whole since it was taken: only what was put in
                // beside the guard changed it.
                told.push((block, beside_parts::told_clean(beside)));
                continue;
            }
            // Open in parts by fine faults ([`guard_fine`]) and just written:
            // left so, told in those parts, as an open block rests.
            if fine_open(block) && g.rests(block, rest) {
                fine_count(FC_RESTED, 1);
                told.push((block, fine_take_resting(block, beside)));
                continue;
            }
            // (`VICTORY_GUARD_KEEP`: written again soon after each close,
            // left open in its parts and told in them, as a resting block.)
            if guard_keep().is_some() && fine_open(block) && keep_decide(block) {
                keep_count(KC_KEPT_HERE, 1);
                told.push((block, fine_take_resting(block, beside)));
                continue;
            }
            if !fine_close(block) {
                // (Cannot be made read-only whole: open whole, as by a write.)
                unguard(&g, &[block]);
                told.push((block, WHOLE));
                continue;
            }
            told.push((block, fine_take(block, beside)));
            if cover_asked(&g, block, None) {
                g.clean.insert(block);
            }
        } else if !g.foreign.contains(&block) && !g.left_alone(block) && !g.rests(block, rest) {
            told.push((block, WHOLE));
            run = Some((run.map_or(block, |r| r.0), block + 1));
        } else {
            told.push((block, WHOLE));
            if let Some((from, to)) = run.take() {
                protect(&g, from, to);
            }
        }
    }
    if let Some((from, to)) = run {
        protect(&g, from, to);
    }
    drop(g);
    #[cfg(feature = "diagnostics")]
    crate::faultbook::note(crate::faultbook::What::Asked, first, last, written.len() as u64);
    fine_told(&told);
    told
}

/// Counts what an asking of view memory told written ([`guard_fine_line`]).
fn fine_told(told: &[(usize, u16)]) {
    if told.is_empty() {
        return;
    }
    fine_count(FC_BLOCKS, told.len() as u64);
    fine_count(FC_PARTS, told.iter().map(|t| u64::from(t.1.count_ones())).sum());
}

/// Whether a submission guards the view memory its lists refresh in one go
/// on its thread, after its one asking ([`guard_ahead`];
/// `VICTORY_GUARD_BATCH=0`: each refresh guards its own range, as before).
// From readmet3xt-lab/foxhound dd8c48abb
fn guard_batch() -> bool {
    crate::toggled!("VICTORY_GUARD_BATCH")
}

/// For the ranges `(start, end)` a submission refreshes of copies of view
/// memory: what [`writes`] would guard range by range ([`guard`]) is guarded
/// here, all of it on this thread, its written pages noted in the journal and
/// published ([`publish`]), as each [`writes`] of it would do. The refreshes
/// then find those ranges published ([`published`]) and read the journal
/// without guarding; a block written after this (a fault, our own write, a
/// remap) is not published, and its range is guarded by its own [`writes`]
/// as before.
///
/// Why (measured on trustno1-coder/VIctory-NVIDIA a6567e07, RTX 4070,
/// Series S): the world's refreshes guarded some 156 view ranges a frame on
/// the submitting thread and the threads beside it, mostly waiting for each
/// other on the guards' lock: 20 ms of guarding and 5 of publishing a frame,
/// all threads summed; 60 guards (7 ms) and 1 ms of publishing with this.
///
/// Nothing is seen later than before: each range is guarded as [`guard`]
/// guards it, with the ranges held ([`Askings`]) until their pages are noted
/// and published, as [`writes`] holds its range.
// From readmet3xt-lab/foxhound dd8c48abb
pub(crate) fn guard_ahead(ranges: &[(usize, usize)]) {
    static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !guard_batch() || !light() || *ASK.get_or_init(|| std::env::var_os("VICTORY_GUARD_ASK").is_some_and(|v| v == "1")) {
        return;
    }
    let mut pieces: Vec<(usize, usize)> = ranges
        .iter()
        .filter(|r| r.0 < r.1 && !published(r.0, r.1))
        .map(|&(start, end)| (start / BLOCK, end.div_ceil(BLOCK)))
        .collect();
    {
        // What the submission's asking answered stands in the journal.
        let j = journal();
        pieces.retain(|&(first, last)| !j.ahead.holds(first, last));
    }
    if pieces.len() < 2 {
        return;
    }
    install();
    {
        // View memory by the guards' own notes, as [`guard`] knows it; the
        // rest is left to `writes`.
        let of = |g: &Guards, first: usize| g.protected.contains(first) || g.absent.contains(first);
        if port_guard() {
            let g = guards_timed_shared();
            pieces.retain(|&(first, _)| PROTECTED.any(first, first + 1) || of(&g, first));
        } else {
            let g = guards_timed();
            pieces.retain(|&(first, _)| PROTECTED.any(first, first + 1) || of(&g, first));
        }
    }
    if pieces.len() < 2 {
        return;
    }
    let blocks = merged(pieces);
    let _held = Askings::hold(blocks.clone());
    // (The submit clock's finer parts of the guarding, `clock::GUARD_CLOSE`:
    // back to the stage itself however this ends.)
    use crate::host::clock;
    let _back = clock::Back(clock::GUARD_AHEAD, &[clock::GUARD_CLOSE, clock::GUARD_KNOWN, clock::GUARD_NOTED]);
    clock::here_from(clock::GUARD_AHEAD, clock::GUARD_CLOSE);
    // (`VICTORY_GUARD_CLOSE_GAPS`: the blocks open in parts closed in runs
    // over all of the ranges at once; each range's below finds them closed.)
    if close_gaps() > 0 && blocks.len() > 1 {
        fine_close_ahead(&blocks);
    }
    clock::here_from(clock::GUARD_CLOSE, clock::GUARD_KNOWN);
    let mut written: Vec<(usize, u16)> = Vec::new();
    for &(first, last) in &blocks {
        written.extend(guard_known(first, last));
    }
    if written.is_empty() {
        return;
    }
    clock::here_from(clock::GUARD_KNOWN, clock::GUARD_NOTED);
    // Noted as `writes` notes them (renderer port #7: shared, the parts
    // held for writing; the ranges are held too).
    if port_journal() {
        let j = journal();
        let mut held = j.notes.hold(shards_of_pages(written.iter().map(|w| w.0)), true);
        let now = next_asking();
        for &(page, parts) in &written {
            held.note(page, parts, now);
        }
    } else {
        let mut j = journal_mut();
        let now = next_asking();
        for &(page, parts) in &written {
            j.notes.note(page, parts, now);
        }
    }
    publish(&written.iter().map(|w| w.0).collect::<Vec<_>>());
}

/// Whether a submission's [`guard_ahead`] is begun as soon as the submission
/// has the lock, on a thread kept for it, beside its asking begun then
/// ([`first`]) and the steps before (`VICTORY_GUARD_EARLY=1`; off by
/// default); the submission waits for it where it guarded before
/// ([`GuardedEarly::wait`]).
///
/// Why: "guarding view memory ahead" was 3.8 ms a frame of the submitting
/// thread (2 Dec submit clock, two frames in flight, asking spread), right
/// after it waited 5.2 ms for its asking: both are made of the lists' steps
/// alone, known when the submission takes the lock.
///
/// What changes: the guarding is made earlier in the submission, before the
/// flights are waited for and the asking is made. Nothing is seen later: what
/// is written after a range was guarded (a fault, a landing of a flight, our
/// own write, a remap) leaves it unpublished, and its refresh guards it again
/// ([`writes`]), as for anything written after [`guard_ahead`] today; the
/// ranges are held while they are guarded and noted ([`Askings`]), so a
/// refresh that comes meanwhile waits for them. The ranges of the list of
/// steps done on the card, made later, are guarded where they were.
pub(crate) fn guard_early() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| once() && crate::switch::on("VICTORY_GUARD_EARLY"))
}

/// A submission's [`guard_ahead`] begun by [`guard_ahead_early`].
pub(crate) struct GuardedEarly(std::sync::Arc<FirstDone>);

impl GuardedEarly {
    /// Until that guarding is done (however it ended).
    pub(crate) fn wait(self) {
        let done = &*self.0;
        if done.is_made.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        let mut made = done.made.lock().unwrap_or_else(|e| e.into_inner());
        while made.is_none() {
            made = done.told.wait(made).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// [`guard_ahead`] of `ranges`, begun on the thread kept for it
/// ([`guard_early`]); here and now if there is no such thread.
pub(crate) fn guard_ahead_early(ranges: Vec<(usize, usize)>) -> GuardedEarly {
    type Job = Box<dyn FnOnce() + Send>;
    let done = std::sync::Arc::new(FirstDone::new());
    let told = done.clone();
    let job: Job = Box::new(move || {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| guard_ahead(&ranges)));
        told.set();
    });
    static THREAD: std::sync::OnceLock<Option<Mutex<std::sync::mpsc::Sender<Job>>>> = std::sync::OnceLock::new();
    let thread = THREAD.get_or_init(|| {
        let (send, jobs) = std::sync::mpsc::channel::<Job>();
        std::thread::Builder::new()
            .name("victory-guard-ahead".into())
            .spawn(move || {
                crate::cores::keep_helper_on_fast_cores("victory-guard-ahead");
                // (The submitting thread waits for it, as for the asking's.)
                if std::env::var_os("VICTORY_HELPER_PRIORITY").is_none() {
                    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL};
                    // SAFETY: this thread's own priority.
                    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
                }
                jobs.into_iter().for_each(|job| job())
            })
            .ok()
            .map(|_| Mutex::new(send))
    });
    match thread {
        Some(send) => {
            if let Err(job) = send.lock().unwrap_or_else(|e| e.into_inner()).send(job) {
                (job.0)();
            }
        }
        None => job(),
    }
    GuardedEarly(done)
}

/// How many blocks a remap brought [`guard_shared`] takes out of the sets of
/// what is where (absent, foreign) under one hold of the guards' lock
/// (`VICTORY_GUARD_SHARED_CHUNKS=1`: 256; another number: that many; unset
/// or 0: all of them under one hold, as before).
///
/// From lobomfz/VIctory-xmem ba02ef79ac (by delacor): a big remap brings
/// thousands of blocks, and one hold of 167.5 ms was measured there with a
/// whole remap under it, while every guard fault waited for the lock (14.22
/// of 14.27 ms in such faults). In parts of 256, the guards' lock time per
/// minute fell from 3027 to 907 ms there, holds over 3 ms from 126 to 52.
/// The parts may be taken apart: the sets change no block's protection, and
/// a block is only touched by the thread mapping it, so a fault that finds
/// the lock between two parts never looks at a half-changed state of its
/// own block. Said with the fault line: remaps taken in parts, and parts.
fn guard_shared_chunks() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| match std::env::var("VICTORY_GUARD_SHARED_CHUNKS").ok().map(|v| v.trim().parse::<usize>()) {
        Some(Ok(1)) => 256,
        Some(Ok(n)) => n,
        Some(Err(_)) => 256,
        None => 0,
    })
}

/// [`guard_shared_chunks`] since the last line: remaps taken in parts, parts.
static GUARD_SHARED_PARTS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Lines per frame of `VICTORY_GUARD_SHARED_CHUNKS` and `VICTORY_FAULT_QUICK`.
pub(crate) fn quick_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    if guard_shared_chunks() != 0 {
        let [remaps, parts] = [0, 1].map(|i| GUARD_SHARED_PARTS[i].swap(0, Relaxed) as f64 / frames);
        tracing::info!(
            "remaps' blocks out of the guards' sets a part at a time per frame (VICTORY_GUARD_SHARED_CHUNKS, {} a hold): {remaps:.2} remaps in parts, {parts:.1} parts",
            guard_shared_chunks()
        );
    }
    if fault_quick() {
        let [claims, rests, locked] = [0, 1, 2].map(|i| FAULT_QUICK[i].swap(0, Relaxed) as f64 / frames);
        tracing::info!(
            "quick checks per frame (VICTORY_FAULT_QUICK): claims found taken without writing {claims:.0}, rests answered without the lock {rests:.0}, \
             rests that took it {locked:.0}"
        );
    }
}

/// The rest of [`guard`] with renderer port #6: the lock shared, and a
/// block's claim held while its state changes. What a fault opens meanwhile
/// is opened before or after the block's state is looked at and changed,
/// never in between; a block whose claim another holds (a fault, a cover of
/// another range's) is left as it is, written: told so now, and looked at
/// again at the next asking.
fn guard_shared(
    first: usize,
    last: usize,
    came: &[(usize, bool)],
    keep: &holes_kept::Keep,
    rest: std::time::Duration,
) -> Vec<(usize, u16)> {
    // With `VICTORY_GUARD_SHARED_CHUNKS` a part at a time ([`guard_shared_chunks`]).
    let per_hold = match guard_shared_chunks() {
        0 => came.len().max(1),
        n => n,
    };
    if came.len() > per_hold {
        let parts = came.len().div_ceil(per_hold) as u64;
        GUARD_SHARED_PARTS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        GUARD_SHARED_PARTS[1].fetch_add(parts, std::sync::atomic::Ordering::Relaxed);
    }
    for part in came.chunks(per_hold) {
        // (Changes no block's protection: the sets of what is where.)
        let mut g = guards_timed();
        for &(block, view) in part {
            holes_kept::came(&g, block);
            if g.absent.remove(block) && !view {
                g.foreign.insert(block);
            }
        }
    }
    if !keep.blocks.is_empty() {
        holes_kept::keep_holes(&guards_timed(), keep);
    }
    port6_count(P6_GUARDS, 1);
    let g = asking_shared();
    #[cfg(feature = "diagnostics")]
    tally(4, 1);
    let mut written = Vec::new();
    for word in first / 64..last.div_ceil(64) {
        let known = g.clean.word(word) & !BESIDE.word(word) | g.absent.word(word);
        written.extend(BitsOf(!known & in_word(word * 64, first, last)).map(|bit| word * 64 + bit));
    }
    // (Blocks the card owns: as in `guard`.)
    if crate::gpu_owned::any_owned() {
        written.retain(|&block| !crate::gpu_owned::is_owned_block(block));
    }
    fine_close_runs(&g, &written, rest, true);
    let mut run: Option<(usize, usize)> = None;
    let mut told: Vec<(usize, u16)> = Vec::with_capacity(written.len());
    for &block in &written {
        if let Some((from, to)) = run
            && to != block
        {
            protect_claimed(&g, from, to);
            run = None;
        }
        // Told as written by this, and read by the caller after.
        let took = BESIDE.take(block);
        if took {
            put_count(block).store(0, std::sync::atomic::Ordering::Relaxed);
        }
        // What was put beside its guard (`VICTORY_BESIDE_PARTS`): 0 nothing,
        // else its parts, or all of it.
        let beside = beside_parts::taken(block, took);
        if g.protected.contains(block) {
            if let Some((from, to)) = run.take() {
                protect_claimed(&g, from, to);
            }
            if g.clean.contains(block) {
                // Read-only whole since it was taken (a fault opening it now
                // is seen by the next asking: it is not clean then).
                told.push((block, beside_parts::told_clean(beside)));
                continue;
            }
            // (No other claim is held here.)
            let claiming = faults::now();
            let mut claims = Claims::wait_for(&[block]);
            faults::add(faults::ASK_CLAIM_NS, faults::since(claiming));
            if !g.protected.contains(block) {
                // Opened whole meanwhile (its parts went with that).
                told.push((block, WHOLE));
                continue;
            }
            if g.clean.contains(block) {
                // Made clean meanwhile by another asking, after telling it.
                told.push((block, WHOLE));
                continue;
            }
            // Open in parts by fine faults ([`guard_fine`]) and just
            // written: left so, told in those parts (as in `guard_known`).
            if fine_open(block) && g.rests(block, rest) {
                fine_count(FC_RESTED, 1);
                told.push((block, fine_take_resting(block, beside)));
                continue;
            }
            // (`VICTORY_GUARD_KEEP`: written again soon after each close,
            // left open in its parts and told in them, as a resting block.)
            if guard_keep().is_some() && fine_open(block) && keep_decide(block) {
                keep_count(KC_KEPT_HERE, 1);
                told.push((block, fine_take_resting(block, beside)));
                continue;
            }
            if !fine_close(block) {
                // (Cannot be made read-only whole: open whole, as by a write.)
                unguard(&g, &[block]);
                told.push((block, WHOLE));
                continue;
            }
            told.push((block, fine_take(block, beside)));
            if cover_asked(&g, block, Some(&mut claims)) {
                g.clean.insert(block);
            }
        } else {
            told.push((block, WHOLE));
            if !g.foreign.contains(&block) && !g.left_alone(block) && !g.rests(block, rest) {
                run = Some((run.map_or(block, |r| r.0), block + 1));
            } else if let Some((from, to)) = run.take() {
                protect_claimed(&g, from, to);
            }
        }
    }
    if let Some((from, to)) = run {
        protect_claimed(&g, from, to);
    }
    drop(g);
    #[cfg(feature = "diagnostics")]
    crate::faultbook::note(crate::faultbook::What::Asked, first, last, written.len() as u64);
    fine_told(&told);
    told
}

/// [`protect`] of `[from, to)` with the lock shared: of the blocks whose
/// claims can be had now, each run, its other views' blocks only where their
/// claims can be had too.
fn protect_claimed(g: &Guards, from: usize, to: usize) {
    // (`VICTORY_GUARD_CHUNKS`: a chunk of blocks at a time, its claims let go
    // before the next; lobomfz/VIctory-xmem f768c44, Not4Eric.)
    if cover_once::guard_chunks() && to - from > cover_once::CHUNK {
        let mut at = from;
        while at < to {
            let end = (at + cover_once::CHUNK).min(to);
            protect_claimed_part(g, at, end);
            at = end;
        }
        cover_once::chunks((to - from).div_ceil(cover_once::CHUNK) as u64);
        return;
    }
    protect_claimed_part(g, from, to);
}

/// [`protect_claimed`] of `[from, to)` with one set of claims.
fn protect_claimed_part(g: &Guards, from: usize, to: usize) {
    let mut claims = Claims::none();
    let mut start = None;
    for block in from..to {
        if claims.try_one(block) {
            start.get_or_insert(block);
        } else if let Some(s) = start.take() {
            protect_run(g, s, block, &mut claims);
        }
    }
    if let Some(s) = start {
        protect_run(g, s, to, &mut claims);
    }
}

fn protect_run(g: &Guards, from: usize, to: usize, claims: &mut Claims) {
    #[cfg(feature = "diagnostics")]
    crate::faultbook::note(crate::faultbook::What::Taken, from, to, 0);
    protect_here(g, from, to);
    cover(g, from, to, Some(claims));
}

/// Whether `[start, end)` is view memory. The title's views lie in
/// placeholders, mapped and unmapped block by block as it streams, so a
/// range can begin in a block that is not mapped right now: the first
/// pages of the range that are there decide. A range with nothing there
/// counts as a view (its blocks are noted absent, and looked at again when
/// the runtime maps them).
///
/// Looking at the first address only took such a range for "not a view":
/// its copy was marked not watched for good and copied whole at every
/// refresh, around its unmapped pages (run 54: 300 such ranges, 570 MB
/// copied a frame for them, 255 copies a frame reading around holes).
/// `VICTORY_GUARD_HOLES=0` looks at the first address only, as before.
fn is_view(start: usize, end: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    static HOLES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let holes = *HOLES.get_or_init(|| std::env::var_os("VICTORY_GUARD_HOLES").is_none_or(|v| v != "0"));
    let mut at = start;
    loop {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        if n == 0 {
            return false;
        }
        if info.Type == MEM_MAPPED {
            return true;
        }
        // Committed memory that is no view (the title's heaps, ours), or
        // the answer as it was before.
        if info.State == MEM_COMMIT || !holes {
            return false;
        }
        // A hole (a placeholder, or free): on to what follows it.
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if next <= at || next >= end {
            return true;
        }
        at = next;
    }
}

/// Makes blocks `[from, to)` read-only and notes them guarded and clean;
/// block by block if they span views, leaving out any that fail, and
/// noting those not committed (unmapped) absent. The same physical pages
/// at every other view of them are made read-only too: a write through
/// one of those is this memory written, and only a fault can say so.
/// `VICTORY_VIEW_GUARD=0` leaves the other views as they are, as before.
fn protect(g: &Guards, from: usize, to: usize) {
    #[cfg(feature = "diagnostics")]
    crate::faultbook::note(crate::faultbook::What::Taken, from, to, 0);
    protect_here(g, from, to);
    cover(g, from, to, None);
}

/// Views of one page past which its views are not guarded together.
pub(crate) const MANY_VIEWS: usize = 64;

/// Whether all the views of a guarded page are guarded together
/// (`VICTORY_VIEW_GUARD`).
pub(crate) fn view_guard() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_GUARD").is_none_or(|v| v != "0"))
}

/// Diagnostics: blocks guarded together with their other views, blocks
/// opened because another view of theirs was written, and blocks opened
/// because a view of theirs was mapped; since the start.
#[cfg(feature = "diagnostics")]
pub(crate) static ALIASES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// [`cover`] of `block`, guarded and not clean, by an asking: timed and
/// counted ([`cover_once::text`]); with `VICTORY_GUARD_COVER_ONCE=1` left out
/// in a frame where it failed already, the block left as a failed try leaves
/// it ([`cover_once::cover_once`]). Whether it is covered.
fn cover_asked(g: &Guards, block: usize, claims: Option<&mut Claims>) -> bool {
    if cover_once::skip(block) {
        // (As `cover` leaves a block it could not cover: not clean, which
        // it is not, its parts unknown.)
        fine_unknown(block);
        return false;
    }
    let started = std::time::Instant::now();
    let covered = cover(g, block, block + 1, claims);
    cover_once::tried(block, covered, started.elapsed());
    covered
}

/// Of the blocks `[from, to)`, which are read-only by our hand where they
/// can be: every other view of their pages is made read-only too. Where one
/// cannot be (the kernel writes through it now, or the runtime is changing
/// it), a write through it would not be seen: that block is not clean, and
/// told as written at every asking, until it can. Whether all are covered.
///
/// With the lock shared (renderer port #6), `claims` holds the claims of
/// `[from, to)`'s blocks, and gets those of the other views' blocks it can
/// have now; a view whose block's claim cannot be had is not covered.
fn cover(g: &Guards, from: usize, to: usize, mut claims: Option<&mut Claims>) -> bool {
    let mut all = true;
    // Pages shown in more than `MANY_VIEWS` views: their other views are not
    // made read-only, so a block of one is never clean (a write through
    // another view raises no fault). From lobomfz/VIctory-xmem 009e892
    // (Luxuride); `VICTORY_MANY_VIEWS_CLEAN=1` as before ([`cover_once::many_views_clean`]).
    let mut many = Vec::new();
    let pages = if view_guard() && to > from {
        crate::inplace::shown_elsewhere_or_many(from * BLOCK, to * BLOCK, Some(&mut many))
    } else {
        Vec::new()
    };
    if !many.is_empty() && !cover_once::many_views_clean() {
        let mut kept = 0;
        for page in many {
            let block = page / BLOCK;
            if g.protected.contains(block) {
                all = false;
                g.clean.remove(block);
                fine_unknown(block);
                kept += 1;
            }
        }
        cover_once::many(kept);
    }
    // Side by side in one view: a run at a time first ([`merge_guards`]);
    // what that leaves is done a block at a time below.
    if pages.len() > 1 && merge_guards() {
        protect_aliases_merged(g, &pages, claims.as_deref_mut());
    }
    for (page, others) in pages {
        let block = page / BLOCK;
        if !g.protected.contains(block) {
            continue; // not there, or not ours to guard
        }
        #[cfg(feature = "diagnostics")]
        ALIASES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        g.aliased.insert(block);
        let mut covered = true;
        // (`VICTORY_GUARD_KEEP`: the parts of other views left open, told
        // written at this one from now on.)
        let mut kept = 0u16;
        for other in others {
            if guard_keep().is_some() {
                match protect_alias_or_keep(g, other / BLOCK, claims.as_deref_mut()) {
                    Some(parts) => kept |= parts,
                    None => covered = false,
                }
                continue;
            }
            covered &= protect_alias(g, other / BLOCK, claims.as_deref_mut());
        }
        if covered && kept != 0 {
            all = false;
            g.clean.remove(block);
            keep_tell_at(block, kept);
        } else if !covered {
            all = false;
            g.clean.remove(block);
            fine_unknown(block);
        }
    }
    all
}

/// Whether guards of neighbouring blocks go in one change of protection
/// (`VICTORY_GUARD_MERGE=1`; off unless asked for): the other views of the
/// pages a run guards ([`cover`]), made read-only a block at a time before,
/// are made so a run at a time where they lie side by side in one view; and
/// a run that lies over several views ([`protect_here`]) is cut at the
/// views' ends first, where one call for all of it failed and was followed
/// by a call a block. From trustno1-coder/VIctory-NVIDIA 80c05dd8ab.
///
/// Their numbers, moving through the city (~14 fps): 662 calls a frame made
/// other views read-only, one 64 KiB block each, and 323 guarded runs of two
/// blocks on the average; each call takes the process's address-space lock
/// that the submitting thread's `GetWriteWatch` waits for, and sends a round
/// of translation-cache flushes.
///
/// Nothing else changes: the same blocks are made read-only, each after the
/// same checks as alone ([`protect_alias`]: its claim had, not guarded, not
/// left alone, not resting), noted guarded only once the call succeeded and
/// never noted clean by it; a run the host refuses (or that holds memory not
/// ours to guard) is put back and done a block at a time, as before. Blocks
/// the card holds (`crate::gpu_owned`) are left to the block-at-a-time path.
fn merge_guards() -> bool {
    #[cfg(test)]
    if MERGE_IN_TEST.get() {
        return true;
    }
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_GUARD_MERGE") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_GUARD_MERGE");
        if on {
            tracing::info!("guards of neighbouring blocks of one view go in one change of protection (VICTORY_GUARD_MERGE=1)");
        }
        on
    })
}

#[cfg(test)]
thread_local! {
    /// [`merge_guards`], for this thread's guards.
    static MERGE_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// [`merge_guards`]' counts since the start: other views' runs made
/// read-only in one call, the blocks in them, runs refused (done a block at
/// a time after), guarded runs cut at the views' ends, and their pieces.
static MERGED: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Adds to [`MERGED`] and logs it every 10 s.
fn merged_count(what: usize, n: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    MERGED[what].fetch_add(n, Relaxed);
    static SAID: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let Ok(mut said) = SAID.try_lock() else { return };
    let now = std::time::Instant::now();
    let said = said.get_or_insert(now);
    if now.duration_since(*said) < std::time::Duration::from_secs(10) {
        return;
    }
    *said = now;
    let [runs, blocks, refused, cut, pieces] = [0, 1, 2, 3, 4].map(|i| MERGED[i].load(Relaxed));
    tracing::info!(
        "guards merged (VICTORY_GUARD_MERGE=1), since the start: other views' runs made read-only in one call {runs} \
         ({blocks} blocks, {} calls saved), runs refused {refused}; guarded runs cut at the views' ends {cut} ({pieces} pieces)",
        blocks.saturating_sub(runs)
    );
}

/// [`cover`]'s other views of `pages` ([`elsewhere`]) that [`protect_alias`]
/// would make read-only, made so a run at a time where they lie side by side
/// in one view ([`merge_guards`]); the rest is left to it. With the lock
/// shared, `claims` gets the claims of the blocks taken (kept for
/// [`protect_alias`], which finds them guarded after).
/// From trustno1-coder/VIctory-NVIDIA 80c05dd8ab.
fn protect_aliases_merged(g: &Guards, pages: &[(usize, Vec<usize>)], mut claims: Option<&mut Claims>) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    let rest = rest();
    let mut todo: Vec<usize> = Vec::new();
    for (page, others) in pages {
        if !g.protected.contains(page / BLOCK) {
            continue;
        }
        for &other in others {
            let block = other / BLOCK;
            // In `protect_alias`'s order: its claim first, then the checks.
            if let Some(c) = claims.as_deref_mut()
                && !c.holds(block)
                && !c.try_one(block)
            {
                continue;
            }
            if g.protected.contains(block) || g.left_alone(block) || g.rests(block, rest) {
                continue;
            }
            todo.push(block);
        }
    }
    todo.sort_unstable();
    todo.dedup();
    let mut i = 0;
    while i < todo.len() {
        let first = todo[i];
        let span = crate::inplace::view_span(first * BLOCK);
        let mut j = i + 1;
        while j < todo.len()
            && todo[j] == todo[j - 1] + 1
            && span.is_some_and(|(base, bytes)| (todo[j] + 1) * BLOCK <= base + bytes)
        {
            j += 1;
        }
        let n = j - i;
        i = j;
        // (A block alone, or memory the card holds no-access: `protect_alias`.)
        if n < 2 || crate::gpu_owned::any_in(first * BLOCK, (first + n) * BLOCK) {
            continue;
        }
        // Known aliased, and ahead of the protection (as `protect_alias`).
        for block in first..first + n {
            g.aliased.insert(block);
            PROTECTED.set(block);
        }
        let mut old = 0;
        let started = std::time::Instant::now();
        // SAFETY: title view memory, of one view; only its protection changes.
        let done = unsafe { VirtualProtect((first * BLOCK) as *const _, n * BLOCK, PAGE_READONLY, &mut old) } != 0;
        crate::host::clock::protected(started.elapsed().as_nanos() as u64);
        #[cfg(feature = "diagnostics")]
        {
            tally(5, n as u64);
            tally(8, started.elapsed().as_nanos() as u64);
        }
        if done && matches!(old, PAGE_READWRITE | PAGE_READONLY) {
            g.protected.insert_all(first..first + n);
            #[cfg(feature = "diagnostics")]
            (first..first + n).for_each(|block| crate::faultbook::note(crate::faultbook::What::Alias, block, 0, 0));
            merged_count(1, n as u64);
            merged_count(0, 1);
            continue;
        }
        if done {
            // Not ours to guard, the first at least: as it was, and the
            // blocks one at a time by `protect_alias`.
            // SAFETY: as above.
            unsafe { VirtualProtect((first * BLOCK) as *const _, n * BLOCK, old, &mut old) };
        }
        (first..first + n).for_each(|block| PROTECTED.clear(block));
        merged_count(2, 1);
    }
}

/// `[from, to)` (blocks) cut at the ends of the views it lies over
/// ([`crate::inplace::view_span`]), in order: `(first, past the last, whether
/// it is of one view)`. What lies in no view the runtime told of is one piece
/// of its own up to the next view ([`merge_guards`]).
/// From trustno1-coder/VIctory-NVIDIA 80c05dd8ab.
fn view_pieces(from: usize, to: usize) -> Vec<(usize, usize, bool)> {
    let mut pieces: Vec<(usize, usize, bool)> = Vec::new();
    let mut at = from;
    while at < to {
        let (end, one_view) = match crate::inplace::view_span(at * BLOCK) {
            Some((base, bytes)) => ((base + bytes).div_ceil(BLOCK).clamp(at + 1, to), true),
            // (Up to the next view, at once.)
            None => (crate::inplace::view_after(at * BLOCK).map_or(to, |next| (next / BLOCK).clamp(at + 1, to)), false),
        };
        match pieces.last_mut() {
            // (Blocks in no view, one after another: one piece.)
            Some(last) if !one_view && !last.2 && last.1 == at => last.1 = end,
            _ => pieces.push((at, end, one_view)),
        }
        at = end;
    }
    pieces
}

/// Makes `block` read-only: another view of a page a copy is about to take
/// through its own, so that a write through this one faults too. It is not
/// noted clean: the copies of title memory at this view have not taken the
/// page ([`guard`] tells such a block as written, then notes it clean).
/// One that is clean stays so: had the page been written since its copies
/// took it, [`open`] would have opened it. Whether it is read-only now.
fn protect_alias(g: &Guards, block: usize, claims: Option<&mut Claims>) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    if let Some(claims) = claims
        && !claims.holds(block)
        && !claims.try_one(block)
    {
        // Another changes it now (a fault opens it): not covered.
        return false;
    }
    g.aliased.insert(block);
    if g.protected.contains(block) {
        // Open in parts by a fine fault: read-only whole first, or a write
        // there would not be seen at the view made clean.
        CLOSE_SITE.set(PS_ALIAS_CLOSE);
        let closed = fine_close(block);
        CLOSE_SITE.set(PS_CLOSE);
        return closed;
    }
    if g.left_alone(block) || g.rests(block, rest()) {
        return false;
    }
    // Ahead of the protection.
    PROTECTED.set(block);
    let mut old = 0;
    let started = std::time::Instant::now();
    // SAFETY: title view memory; only its protection changes.
    let done = unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READONLY, &mut old) } != 0;
    crate::host::clock::protected(started.elapsed().as_nanos() as u64);
    protect_site(PS_ALIAS, Some(started));
    #[cfg(feature = "diagnostics")]
    {
        tally(5, 1);
        tally(8, started.elapsed().as_nanos() as u64);
    }
    if done && matches!(old, PAGE_READWRITE | PAGE_READONLY) {
        g.protected.insert(block);
        #[cfg(feature = "diagnostics")]
        crate::faultbook::note(crate::faultbook::What::Alias, block, 0, 0);
        return true;
    }
    if done {
        // Not for us to guard: as it was.
        // SAFETY: as above.
        unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, old, &mut old) };
    }
    PROTECTED.clear(block);
    false
}

/// [`protect`] for one range, without the other views of its pages.
fn protect_here(g: &Guards, from: usize, to: usize) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    let set = |from: usize, to: usize| {
        let mut old = 0;
        let started = std::time::Instant::now();
        // SAFETY: title view memory; only its protection changes.
        let mut done = unsafe {
            VirtualProtect(
                (from * BLOCK) as *const _,
                (to - from) * BLOCK,
                PAGE_READONLY,
                &mut old,
            ) != 0
        };
        crate::host::clock::protected(started.elapsed().as_nanos() as u64);
        protect_site(PS_RUN, Some(started));
        if done && !matches!(old, PAGE_READWRITE | PAGE_READONLY) {
            // What is there is not for us to guard (code, or memory the
            // title protects itself): as it was.
            // SAFETY: as above.
            unsafe { VirtualProtect((from * BLOCK) as *const _, (to - from) * BLOCK, old, &mut old) };
            done = false;
        }
        #[cfg(feature = "diagnostics")]
        {
            tally(5, (to - from) as u64);
            tally(8, started.elapsed().as_nanos() as u64);
        }
        done
    };
    let note = |g: &Guards, from: usize, to: usize| {
        g.protected.insert_all(from..to);
        g.clean.insert_all(from..to);
    };
    let by_block = |g: &Guards, from: usize, to: usize| {
        let mut uncommitted_until = from;
        let (mut questions, mut placeholders) = (0, 0);
        for block in from..to {
            // (Not one question a block of a region that is not there.)
            if block >= uncommitted_until && set(block, block + 1) {
                note(g, block, block + 1);
                continue;
            }
            PROTECTED.clear(block);
            if block >= uncommitted_until {
                uncommitted_until = uncommitted_end(block);
                questions += 1;
                #[cfg(feature = "diagnostics")]
                tally(9, 1);
            }
            if block < uncommitted_until {
                g.absent.insert(block);
                if known_holes() && {
                    placeholders += 1;
                    placeholder(block)
                } {
                    g.held.insert(block);
                }
            }
        }
        holes_kept::count(holes_kept::FIRST_LOOK, questions);
        holes_kept::count(holes_kept::PLACEHOLDER, placeholders);
    };
    // Ahead of the protection (`PROTECTED`).
    (from..to).for_each(|block| PROTECTED.set(block));
    if to - from > 1 && merge_guards() {
        // Cut at the views' ends ([`merge_guards`]): one call a view, not one
        // call that fails and then one a block.
        let pieces = view_pieces(from, to);
        if pieces.len() > 1 {
            merged_count(3, 1);
            merged_count(4, pieces.len() as u64);
            for (a, b, one_view) in pieces {
                if one_view && set(a, b) {
                    note(g, a, b);
                } else {
                    by_block(g, a, b);
                }
            }
            return;
        }
    }
    if set(from, to) {
        note(g, from, to);
        return;
    }
    by_block(g, from, to);
}

/// The end (exclusive) of the whole uncommitted blocks starting at `block`.
fn uncommitted_end(block: usize) -> usize {
    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    #[cfg(test)]
    holes_kept::QUESTIONS_IN_TEST.set(holes_kept::QUESTIONS_IN_TEST.get() + 1);
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery((block * BLOCK) as *const _, &mut info, size_of_val(&info)) };
    if n != 0 && matches!(info.State, MEM_RESERVE | MEM_FREE) {
        (info.BaseAddress as usize).saturating_add(info.RegionSize) / BLOCK
    } else {
        block
    }
}

/// Gives write access back to the guarded blocks of `[start, end)` and
/// notes them written; how many there were. The same physical pages at
/// every other view of them are written by that too (the write that faulted,
/// or is ours, `crate::host::copy_mapped`, goes through one view): they are
/// clean no longer, whether they are opened as well ([`open_one_view`]) or
/// not.
fn open(g: &Guards, start: usize, end: usize) -> usize {
    open_given(g, start, end, None)
}

/// [`open`]; `given`: the blocks of the page's views, for a fault opening one
/// block with the lock shared, which holds their claims ([`open_faulted`]).
fn open_given(g: &Guards, start: usize, end: usize, given: Option<&[usize]>) -> usize {
    let (here, blocks) = open_which(g, start, end, given);
    unguard(g, &blocks);
    here
}

/// [`open_given`] up to its [`unguard`]: how many guarded blocks `[start,
/// end)` has, and the blocks to unguard (those and the other views of their
/// pages that are guarded).
fn open_which(g: &Guards, start: usize, end: usize, given: Option<&[usize]>) -> (usize, Vec<usize>) {
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    if first >= last {
        return (0, Vec::new());
    }
    let mut blocks: Vec<usize> = g.protected.range(first..last).collect();
    let here = blocks.len();
    let aliased: Vec<usize> = g.aliased.range(first..last).collect();
    if !aliased.is_empty() {
        let one = open_one_view();
        for block in aliased {
            g.aliased.remove(block);
            let others: Vec<usize> = match given {
                Some(given) => given.to_vec(),
                None => crate::inplace::pages_of(block * BLOCK).into_iter().map(|p| p / BLOCK).collect(),
            };
            for other in others {
                arena_due(other);
                if one {
                    // Before the first can be written.
                    g.clean.remove(other);
                    fine_unknown(other);
                    PUBLISHED.clear(other);
                    continue;
                }
                g.aliased.remove(other);
                if !(first..last).contains(&other) && g.protected.contains(other) {
                    blocks.push(other);
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        ALIASES[1].fetch_add((blocks.len() - here) as u64, std::sync::atomic::Ordering::Relaxed);
    }
    (here, blocks)
}

/// Gives write access back to `blocks`, guarded ones.
fn unguard(g: &Guards, blocks: &[usize]) {
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    unguard_notes(g, blocks);
    unguard_host(blocks);
    #[cfg(feature = "diagnostics")]
    if !blocks.is_empty() {
        tally(8, started.elapsed().as_nanos() as u64);
    }
}

/// [`unguard`]'s notes: `blocks` neither guarded nor clean nor published, the
/// card's copies of them due, what fine faults knew of them forgotten. Under
/// the guards' lock.
fn unguard_notes(g: &Guards, blocks: &[usize]) {
    // All of them before the first can be written: a write through one is a
    // write of the others' bytes.
    for &block in blocks {
        arena_due(block);
        g.protected.remove(block);
        g.clean.remove(block);
        PUBLISHED.clear(block);
    }
    // Open whole: what the fine faults knew of them stands no more.
    fine_forget(blocks.iter().copied());
}

/// [`unguard`]'s host side: `blocks` writable again, their [`PROTECTED`]
/// bits cleared. Needs no lock of ours where nothing can guard them again
/// meanwhile ([`cover_once::kernel_open_late`]).
fn unguard_host(blocks: &[usize]) {
    if unguard_runs() && blocks.len() > 1 {
        unguard_in_runs(blocks);
    } else {
        unguard_each(blocks);
    }
}

/// Whether [`unguard`] gives write access back to runs of neighbouring
/// blocks with one protection change each (`VICTORY_UNGUARD_RUNS=1`; off by
/// default): a run whose memory Windows says (one look per region in it) is
/// all of one reservation and read-only or writable, as we leave it; any
/// other block as before, alone. From ReTerryDavis/ReVIctory ee24708fee (its
/// coalesced `VirtualProtect` runs in `unguard`; there the first page's old
/// protection alone was looked at).
fn unguard_runs() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_UNGUARD_RUNS"))
}

/// Since the last line: runs given back with one change, their blocks.
static UNGUARD_RUNS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [`unguard`]'s protection changes by runs ([`unguard_runs`]).
fn unguard_in_runs(blocks: &[usize]) {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_READONLY, PAGE_READWRITE, VirtualProtect, VirtualQuery};
    let mut ordered = blocks.to_vec();
    ordered.sort_unstable();
    ordered.dedup();
    // Whether `[from, to)` blocks are all committed, of one reservation, and
    // read-only or writable (what we leave there).
    let ours = |from: usize, to: usize| {
        let (mut at, end) = (from * BLOCK, to * BLOCK);
        let mut base = None;
        while at < end {
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a look only; the structure is ours.
            if unsafe { VirtualQuery(at as *const _, &mut info, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } == 0
                || info.State != MEM_COMMIT
                || !matches!(info.Protect, PAGE_READONLY | PAGE_READWRITE)
                || *base.get_or_insert(info.AllocationBase as usize) != info.AllocationBase as usize
                || info.RegionSize == 0
            {
                return false;
            }
            at = info.BaseAddress as usize + info.RegionSize;
        }
        true
    };
    let mut i = 0;
    while i < ordered.len() {
        let mut j = i + 1;
        while j < ordered.len() && ordered[j] == ordered[j - 1] + 1 {
            j += 1;
        }
        let (from, to) = (ordered[i], ordered[j - 1] + 1);
        let mut old = 0;
        // SAFETY: blocks we made read-only, all memory of one reservation
        // that is read-only or writable (looked at just now).
        if to - from > 1 && ours(from, to) && unsafe { VirtualProtect((from * BLOCK) as *const _, (to - from) * BLOCK, PAGE_READWRITE, &mut old) } != 0 {
            for block in from..to {
                PROTECTED.clear(block);
            }
            UNGUARD_RUNS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            UNGUARD_RUNS[1].fetch_add((to - from) as u64, std::sync::atomic::Ordering::Relaxed);
        } else {
            unguard_each(&ordered[i..j]);
        }
        i = j;
    }
}

/// `VICTORY_UNGUARD_RUNS`: since the last line, runs given back with one
/// protection change and their blocks.
pub(crate) fn unguard_runs_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    if !unguard_runs() || frames <= 0.0 {
        return;
    }
    let (runs, blocks) = (UNGUARD_RUNS[0].swap(0, Relaxed), UNGUARD_RUNS[1].swap(0, Relaxed));
    tracing::info!(
        "guards given back by runs (VICTORY_UNGUARD_RUNS=1): {:.1} runs a frame of {:.1} blocks ({:.1} protection changes saved)",
        runs as f64 / frames,
        blocks as f64 / frames,
        blocks.saturating_sub(runs) as f64 / frames
    );
}

/// [`unguard`]'s protection changes, a block at a time.
fn unguard_each(blocks: &[usize]) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    for &block in blocks {
        let mut old = 0;
        // SAFETY: a block we made read-only.
        unsafe {
            if VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old) != 0
                && !matches!(old, PAGE_READONLY | PAGE_READWRITE)
            {
                // Not what we left there: the address is other memory's
                // (code's, say), which keeps its protection.
                VirtualProtect((block * BLOCK) as *const _, BLOCK, old, &mut old);
            }
        }
        PROTECTED.clear(block);
    }
}

/// Whether a write fault opens only the 4 KiB of a guarded block it wrote,
/// and the block is told as written in the parts so opened
/// (`VICTORY_GUARD_FINE=1`; off by default, to be measured).
///
/// Why: a fault opened the whole 64 KiB block, and the next asking told all
/// of it as written: 67 MB a frame copied into host copies so, of which a
/// sample of 4 KiB chunks found 91% unchanged (`VICTORY_VOLUME=1`). Comparing
/// before copying (`VICTORY_TAKE_ONE_PASS=1`) still reads every byte of both
/// sides; only knowing what was written reads less.
///
/// How: the first fault in a clean block opens the 4 KiB it hit and leaves
/// the block guarded ([`PROTECTED`], `Guards::protected`), not clean, with
/// the part noted ([`FINE`]). A write to another part faults again and opens
/// that one too, until [`fine_most`] parts are open: the next opens the block
/// whole, as before. The asking that tells the block written tells the parts
/// noted, makes it read-only whole again and clean ([`guard_known`]). Every
/// view of the page gets the part noted (bytes written at one address are
/// written at all), and one that is guarded again while another view of its
/// page is open in parts has that one made read-only whole first
/// ([`protect_alias`]). Whatever else opens a block, or takes its cleanness,
/// makes its parts unknown: it is told whole ([`fine_forget`],
/// [`fine_unknown`]). A block left open in parts while it rests ([`rest`])
/// is told in its open parts at each asking.
///
/// With renderer port #6 the same, under the guards' lock shared: a fault
/// holds the claims of its block and of the page's other views
/// ([`open_fine`]), an asking the claim of the block it tells and makes
/// clean ([`guard_shared`]), and of the other views it makes read-only
/// ([`protect_alias`]); [`FINE`] has a lock of its own.
pub(crate) fn guard_fine() -> bool {
    #[cfg(test)]
    if let Some(on) = FINE_IN_TEST.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_GUARD_FINE"))
}

#[cfg(test)]
thread_local! {
    /// [`guard_fine`], for the faults of this thread (None: as set).
    pub(crate) static FINE_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Parts of a block a fine fault opens at most: the fault for one more opens
/// it whole (`VICTORY_GUARD_FINE_MOST=<1..16>`, 6 unless set). Each part
/// opened is one more fault on the title's thread (a few microseconds), each
/// part not told written is 4 KiB less read and written by a refresh.
fn fine_most() -> u32 {
    static MOST: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| std::env::var("VICTORY_GUARD_FINE_MOST").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(6).clamp(1, 16))
}

/// How long a block opened whole by a fine fault (it had [`fine_most`] parts
/// open) has its next faults open it whole at once, with no part opened
/// alone (`VICTORY_GUARD_FINE_HOT_MS=<ms>`; 0, off, unless set; with
/// [`guard_fine`]).
///
/// Why: a block the title fills every frame paid up to [`fine_most`] + 1
/// faults of the title's thread (a part each, then the whole) at each
/// asking where one did. What is the same: such a fault is what one past
/// [`fine_most`] parts is, the block opened whole by [`open_faulted`] and
/// told written whole; a block sharing a slot of [`FINE_HOT`] with a hot one
/// goes the whole way too, which costs only the 4 KiB parts not told apart.
// From readmet3xt-lab/foxhound 23a60571b3 (`VICTORY_GUARD_PAGES_HOT_MS`), on
// our fine faults.
fn fine_hot_ms() -> u32 {
    static MS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        if cfg!(test) {
            return 0;
        }
        std::env::var("VICTORY_GUARD_FINE_HOT_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)
    })
}

/// Until when (milliseconds of [`fine_clock`]) blocks are hot
/// ([`fine_hot_ms`]), by a few bits of their number.
static FINE_HOT: [std::sync::atomic::AtomicU32; 1 << 13] = [const { std::sync::atomic::AtomicU32::new(0) }; 1 << 13];

/// Milliseconds since the first look ([`FINE_HOT`]'s clock).
fn fine_clock() -> u32 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u32
}

/// `block` was opened whole by a fine fault: hot for [`fine_hot_ms`].
fn fine_heat(block: usize) {
    let ms = fine_hot_ms();
    if ms != 0 {
        FINE_HOT[block % FINE_HOT.len()].store(fine_clock().saturating_add(ms).max(1), std::sync::atomic::Ordering::Relaxed);
    }
}

/// Whether `block` is hot ([`fine_heat`]): its fault opens it whole.
fn fine_is_hot(block: usize) -> bool {
    fine_hot_ms() != 0 && fine_clock() < FINE_HOT[block % FINE_HOT.len()].load(std::sync::atomic::Ordering::Relaxed)
}

/// What fine faults ([`guard_fine`]) know of a guarded block.
#[derive(Clone, Copy, Default)]
struct Fine {
    /// The parts written since the block was last clean (a bit each 4 KiB),
    /// when `exact`; else nothing is known of which.
    written: u16,
    exact: bool,
    /// The parts read-write at this address while the block is guarded.
    open: u16,
    /// Of `open`, the parts a fault of the title's hit (not guessed), for
    /// [`fine_predict`]: noted when the block is made read-only whole again.
    faulted: u16,
}

type FineMap = std::collections::HashMap<usize, Fine, std::hash::BuildHasherDefault<PageHash>>;

/// [`FINE`]'s maps: one unless [`fine_shards`], then a block's is that of
/// its number modulo this.
const FINE_SHARDS: usize = 64;

/// [`Fine`] by block. A block's is changed with the guards' lock held alone,
/// or (renderer port #6) shared with the block's claim held; this lock only
/// keeps the map whole, and is held for a few lookups at a time. (With
/// [`fine_shards`], a map of its own for each [`FINE_SHARDS`]th block, and
/// none held across a protection change.)
static FINE: [Mutex<FineMap>; FINE_SHARDS] = [const { Mutex::new(FineMap::with_hasher(std::hash::BuildHasherDefault::new())) }; FINE_SHARDS];

/// Whether [`FINE`] is split by block and let go across protection changes
/// (`VICTORY_GUARD_FINE_SHARDS=1`; off by default; with [`guard_fine`]).
///
/// Why: one lock was taken by every fine fault of the title's threads, and
/// held across its protection change, and across the submitting thread's
/// closes (a change each ~10 us in a walking frame, made read-only whole a
/// run at a time with [`close_gaps`]): 10.3 ms a frame of the title's threads
/// waited for it (919 faults, `VICTORY_FAULT_CLOCK=1`), mostly faults in
/// other blocks than the one being changed.
///
/// What is the same: what keeps a block's [`Fine`] right is what kept it
/// before, the guards' lock alone or (renderer port #6) the block's claim,
/// held by everyone who changes it (faults, closes, takes); the lock of the
/// map only keeps the map whole. A close made without the lock lets go only
/// the parts it closed (`open &= !closed`), so a part a fault opened
/// meanwhile (without the claim: none should) stays known open, and the
/// block told whole while it is.
pub(crate) fn fine_shards() -> bool {
    #[cfg(test)]
    if let Some(on) = FINE_SHARDS_IN_TEST.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| guard_fine() && crate::switch::on("VICTORY_GUARD_FINE_SHARDS"))
}

#[cfg(test)]
thread_local! {
    /// [`fine_shards`], for what this thread does (None: as set).
    pub(crate) static FINE_SHARDS_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether [`FINE`] ever held anything: until then none of it is looked at.
static FINE_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn fine_shard(block: usize) -> usize {
    if fine_shards() { block % FINE_SHARDS } else { 0 }
}

fn fine_lock(block: usize) -> std::sync::MutexGuard<'static, FineMap> {
    FINE[fine_shard(block)].lock().unwrap_or_else(|e| e.into_inner())
}

/// [`fine_lock`] outside a fault's own (the submitting thread's closes, the
/// refreshes'), its wait counted with `VICTORY_FAULT_CLOCK=1`.
fn fine_lock_other(block: usize) -> std::sync::MutexGuard<'static, FineMap> {
    let locking = faults::now();
    let fine = fine_lock(block);
    if locking.is_some() {
        faults::add(faults::OTHER_FINE_NS, faults::since(locking));
        faults::add(faults::OTHER_FINE, 1);
    }
    fine
}

/// [`FINE`] for blocks one after the other: the map of the block asked for
/// held, taken again only when another's is (never, without
/// [`fine_shards`]: one lock for all, as before). One held at a time.
struct FineHeld {
    shard: usize,
    guard: Option<std::sync::MutexGuard<'static, FineMap>>,
    other: bool,
}

impl FineHeld {
    /// `other`: [`fine_lock_other`]'s count of the waits.
    fn new(other: bool) -> FineHeld {
        FineHeld { shard: 0, guard: None, other }
    }

    fn of(&mut self, block: usize) -> &mut FineMap {
        let shard = fine_shard(block);
        if self.guard.is_none() || self.shard != shard {
            self.guard = None;
            self.guard = Some(if self.other { fine_lock_other(block) } else { fine_lock(block) });
            self.shard = shard;
        }
        self.guard.as_mut().unwrap()
    }

    /// Lets the map go (with [`fine_shards`]; kept else, as before).
    fn release(&mut self) {
        if fine_shards() {
            self.guard = None;
        }
    }
}

fn fine_used() -> bool {
    FINE_ANY.load(std::sync::atomic::Ordering::Relaxed)
}

/// Counts of the guards' tellings, since the last line ([`guard_fine_line`]):
/// blocks told written by an asking of view memory, their 4 KiB parts told,
/// fine faults (a part opened), blocks opened whole for having had their
/// share of parts, blocks told in parts while they rest, blocks made
/// read-only whole again after being open in parts.
/// (Then, with [`fine_batch`]: runs of neighbours made read-only whole in one
/// change, and their blocks; then faults that opened a hot block whole,
/// [`fine_hot_ms`].)
static FINE_COUNTS: [std::sync::atomic::AtomicU64; 9] = [const { std::sync::atomic::AtomicU64::new(0) }; 9];
const FC_BLOCKS: usize = 0;
const FC_PARTS: usize = 1;
const FC_FAULTS: usize = 2;
const FC_WHOLE: usize = 3;
const FC_RESTED: usize = 4;
const FC_CLOSED: usize = 5;
const FC_RUNS: usize = 6;
const FC_RUN_BLOCKS: usize = 7;
const FC_HOT: usize = 8;

fn fine_count(what: usize, n: u64) {
    FINE_COUNTS[what].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

/// The guards' tellings over `frames` frames (`crate::volume`'s lines): what
/// they told written as 64 KiB blocks and as the parts told, and the faults.
pub(crate) fn guard_fine_line(frames: u64) -> String {
    let take = |what: usize| FINE_COUNTS[what].swap(0, std::sync::atomic::Ordering::Relaxed);
    let [blocks, parts, faults, whole, rested, closed, runs, run_blocks, hot] = [0, 1, 2, 3, 4, 5, 6, 7, 8].map(take);
    let f = frames.max(1) as f64;
    format!(
        "volume guards (VICTORY_GUARD_FINE={}) per frame: told written {:.1} MB as blocks ({:.0}), {:.1} MB as parts told ({:.0}); \
         part faults {:.0}, opened whole at {} parts {:.1}, told open while resting {:.1}, read-only whole again {:.1} \
         ({:.1} of them in {:.1} runs of neighbours, one change each: VICTORY_GUARD_FINE_BATCH={}); hot blocks opened whole at once {:.1} (VICTORY_GUARD_FINE_HOT_MS={})",
        u8::from(guard_fine()),
        (blocks * BLOCK as u64) as f64 / 1e6 / f,
        blocks as f64 / f,
        (parts * KERNEL_PAGE as u64) as f64 / 1e6 / f,
        parts as f64 / f,
        faults as f64 / f,
        fine_most() + 1,
        whole as f64 / f,
        rested as f64 / f,
        closed as f64 / f,
        run_blocks as f64 / f,
        runs as f64 / f,
        u8::from(fine_batch()),
        hot as f64 / f,
        fine_hot_ms(),
    )
}

/// Whether an asking of view memory makes the blocks it tells written that
/// fine faults left open in parts read-only whole a run of neighbours at a
/// time, one protection change for each run ([`fine_close_runs`]), before it
/// goes through them one by one (`VICTORY_GUARD_FINE_BATCH=1`; off by
/// default, to be measured; with [`guard_fine`]).
///
/// Why: with fine faults every such block was made read-only whole by a call
/// of its own ([`fine_close`]): some 90 more protection changes a frame on the
/// submitting thread than without them, 0.6 to 0.8 ms (a change costs some 9
/// microseconds, mostly the processors told to forget the old protection, the
/// same for one block or for several together).
///
/// What is the same: each block of a run is one [`fine_close`] would have made
/// read-only whole, with what makes that safe held: the guards' lock alone,
/// or (renderer port #6) shared with the claims of the run's blocks, which a
/// fault holds while it opens a part. What a fault opens after that is looked
/// at again one block at a time below, as before; a run the kernel refuses to
/// change at once (it spans two views) is left to that too.
fn fine_batch() -> bool {
    #[cfg(test)]
    if let Some(on) = FINE_BATCH_IN_TEST.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| guard_fine() && crate::switch::on("VICTORY_GUARD_FINE_BATCH"))
}

#[cfg(test)]
thread_local! {
    /// [`fine_batch`], for the askings of this thread (None: as set).
    pub(crate) static FINE_BATCH_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// [`close_gaps`] for [`guard_ahead`]: the blocks of `blocks` (block
/// ranges, apart and in order, held by the caller) that [`guard_known`]
/// would find written, made read-only whole in runs over all of them
/// ([`fine_close_runs`]) before each range is guarded on its own: the ranges
/// of one view a frame writes are many and short, with clean ones between
/// them that the asking leaves out, so a range's own runs find few
/// neighbours. Nothing else changes: each range's [`guard_known`] then finds
/// those blocks read-only whole and tells them, as it does after its own
/// runs.
fn fine_close_ahead(blocks: &[(usize, usize)]) {
    if !fine_used() {
        return;
    }
    let rest = rest();
    let written_of = |g: &Guards| {
        let mut written = Vec::new();
        for &(first, last) in blocks {
            for word in first / 64..last.div_ceil(64) {
                let known = g.clean.word(word) & !BESIDE.word(word) | g.absent.word(word);
                written.extend(BitsOf(!known & in_word(word * 64, first, last)).map(|bit| word * 64 + bit));
            }
        }
        if crate::gpu_owned::any_owned() {
            written.retain(|&block| !crate::gpu_owned::is_owned_block(block));
        }
        written
    };
    if port_guard() {
        let g = asking_shared();
        let written = written_of(&g);
        fine_close_runs(&g, &written, rest, true);
    } else {
        let g = guards_timed();
        let written = written_of(&g);
        fine_close_runs(&g, &written, rest, false);
    }
}

/// The most read-only blocks a run of [`fine_close_runs`] may reach over
/// between two blocks it closes (`VICTORY_GUARD_CLOSE_GAPS=<blocks>`; 0, off,
/// unless set; with [`guard_fine`]). Set, the runs are made whether or not
/// [`fine_batch`] is on.
///
/// Why: a block written through a fine fault is made read-only whole again by
/// a protection change of its own (some 250 a frame on the submitting thread,
/// ~10 us each in a walking frame, 2.5 ms), and the blocks a frame writes lie
/// scattered: neighbours side by side are few, but neighbours a few clean
/// blocks apart in the same view are many. A change costs mostly the same for
/// one block or several (the processors told to forget the old protection,
/// more of them the more threads the process keeps busy); each block more
/// costs some 0.4-0.8 us. `shadow_bench::protect_bench`, two blocks open in a
/// 4 KiB page each, with 27 busy threads (as a walking frame, whose calls cost
/// ~10 us): a call each 11.7 us, one call over them and 0/1/2/4/8/16 blocks
/// between 5.6, 6.9, 7.8, 9.2, 12.5, 46 us; with 6 busy threads 5.4 against
/// 3.0, 3.4, 3.9, 4.8, 6.1, 9.0. So 2 to 4 blocks; more loses.
///
/// With it a submission's [`guard_ahead`] closes such blocks over all of its
/// ranges at once ([`fine_close_ahead`]): blocks of neighbouring ranges side
/// by side are closed together too.
///
/// What is the same: a block reached over is one already read-only whole by
/// our hand (guarded, clean, no part open, so made read-only again it does
/// not change), in the same view (one call cannot change two), and its claim
/// is held (renderer port #6; or the guards' lock alone): no fault opens a
/// part of it until the call is made. The blocks the run closes are those
/// [`fine_batch`] closes. A call the kernel refuses changes nothing, and the
/// blocks go one at a time as before.
fn close_gaps() -> usize {
    #[cfg(test)]
    if let Some(n) = CLOSE_GAPS_IN_TEST.get() {
        return n;
    }
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        if !guard_fine() {
            return 0;
        }
        let n = std::env::var("VICTORY_GUARD_CLOSE_GAPS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0).min(64);
        if n > 0 {
            tracing::info!("fine closes reach over up to {n} read-only blocks of a view in one protection change (VICTORY_GUARD_CLOSE_GAPS)");
        }
        n
    })
}

#[cfg(test)]
thread_local! {
    /// [`close_gaps`], for the askings of this thread (None: as set).
    pub(crate) static CLOSE_GAPS_IN_TEST: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Since the last line ([`close_gaps_line`]): runs made with
/// [`close_gaps`], the blocks they closed, the blocks they reached over, and
/// the calls the blocks closed would have taken one at a time less the runs.
static CLOSE_GAPS_COUNTS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The log's line for [`close_gaps`], per frame.
pub(crate) fn close_gaps_line(frames: f64) {
    if close_gaps() == 0 || frames <= 0.0 {
        return;
    }
    let [runs, closed, over, refused] = [0, 1, 2, 3].map(|i| CLOSE_GAPS_COUNTS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    tracing::info!(
        "fine closes in runs per frame (VICTORY_GUARD_CLOSE_GAPS={}): {runs:.1} runs closed {closed:.1} blocks reaching over {over:.1} read-only ones, \
         {:.1} protection changes saved; runs the kernel refused {refused:.1}",
        close_gaps(),
        (closed - runs).max(0.0)
    );
}

/// [`fine_batch`]: of `written` (blocks, in order), those guarded, not clean,
/// open in parts by fine faults and not resting, made read-only whole a run
/// of neighbours at a time (with [`close_gaps`], of blocks a few read-only
/// ones apart in a view). `shared`: the guards' lock is held shared
/// (renderer port #6), and only blocks whose claims can be had now are taken
/// (held until the runs are done); else it is held alone.
fn fine_close_runs(g: &Guards, written: &[usize], rest: std::time::Duration, shared: bool) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
    let gaps = close_gaps();
    if written.len() < 2 || !(fine_batch() || gaps > 0) || !fine_used() {
        return;
    }
    let open: Vec<usize> = {
        let mut fine = FineHeld::new(true);
        written.iter().copied().filter(|&b| fine.of(b).get(&b).is_some_and(|e| e.open != 0)).collect()
    };
    let mut claims = Claims::none();
    // (from, to, the blocks of it to close.)
    let mut runs: Vec<(usize, usize, usize)> = Vec::new();
    for block in open {
        if !g.protected.contains(block) || g.clean.contains(block) || g.rests(block, rest) || keep_holds(block) {
            continue;
        }
        if shared && !claims.try_one(block) {
            continue;
        }
        match runs.last_mut() {
            Some(run) if run.1 == block => {
                run.1 = block + 1;
                run.2 += 1;
            }
            // With `close_gaps`: over blocks read-only whole already, claimed
            // first (with the lock shared), of the same view.
            Some(run)
                if gaps > 0
                    && block > run.1
                    && block - run.1 <= gaps
                    && crate::inplace::view_span(run.0 * BLOCK).is_some_and(|(base, bytes)| run.0 * BLOCK >= base && (block + 1) * BLOCK <= base + bytes)
                    && (run.1..block).all(|b| (!shared || claims.holds(b) || claims.try_one(b)) && g.protected.contains(b) && g.clean.contains(b)) =>
            {
                run.1 = block + 1;
                run.2 += 1;
            }
            _ => runs.push((block, block + 1, 1)),
        }
    }
    let mut fine = FineHeld::new(true);
    for (from, to, closing) in runs {
        if closing < 2 {
            continue; // one alone: as before, below
        }
        // (Claimed, or under the lock alone: no fault opened a part of
        // these since they were looked at; one opened whole is not guarded.
        // Those reached over are read-only whole: clean, no part open.)
        let mut open_here = |b: usize| fine.of(b).get(&b).map_or(0, |e| e.open);
        let opens: Vec<u16> = (from..to).map(&mut open_here).collect();
        if !(from..to).zip(&opens).all(|(b, &o)| g.protected.contains(b) && (o != 0 || gaps > 0 && g.clean.contains(b))) {
            continue;
        }
        if opens.iter().filter(|&&o| o != 0).count() != closing {
            continue;
        }
        // (`VICTORY_GUARD_FINE_SHARDS`: no map held across the change.)
        fine.release();
        let mut old = 0;
        let started = std::time::Instant::now();
        // SAFETY: title view memory we guard; only its protection changes.
        let done = unsafe { VirtualProtect((from * BLOCK) as *const _, (to - from) * BLOCK, PAGE_READONLY, &mut old) } != 0;
        crate::host::clock::protected(started.elapsed().as_nanos() as u64);
        protect_site(PS_CLOSE_RUN, Some(started));
        let reached = (to - from - closing) as u64;
        if !done {
            if gaps > 0 {
                CLOSE_GAPS_COUNTS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            continue;
        }
        for (block, &closed) in (from..to).zip(&opens) {
            if let Some(e) = fine.of(block).get_mut(&block) {
                fine_closed(block, e, closed);
            }
        }
        fine_count(FC_CLOSED, closing as u64);
        fine_count(FC_RUNS, 1);
        fine_count(FC_RUN_BLOCKS, closing as u64);
        if gaps > 0 {
            use std::sync::atomic::Ordering::Relaxed;
            CLOSE_GAPS_COUNTS[0].fetch_add(1, Relaxed);
            CLOSE_GAPS_COUNTS[1].fetch_add(closing as u64, Relaxed);
            CLOSE_GAPS_COUNTS[2].fetch_add(reached, Relaxed);
        }
    }
    drop(fine);
    drop(claims);
}

/// The blocks are open whole, or nothing of ours any more: what fine faults
/// knew of them goes.
fn fine_forget(blocks: impl IntoIterator<Item = usize>) {
    if !fine_used() {
        return;
    }
    // (`VICTORY_GUARD_FINE_GUESS`: open whole, its parts are not guessed.)
    let guess = faults::guess();
    let mut fine = FineHeld::new(false);
    // (`VICTORY_GUARD_FINE_SHARDS`: each block's map looked at.)
    if !fine_shards() && fine.of(0).is_empty() && !guess {
        return;
    }
    for block in blocks {
        fine.of(block).remove(&block);
        if guess {
            fine_last_note(block, 0);
        }
    }
}

/// `block` is not clean for another reason than a fine fault (a write we do
/// not see the parts of): which parts are written is not known.
fn fine_unknown(block: usize) {
    if !fine_used() {
        return;
    }
    let mut fine = fine_lock(block);
    if let Some(e) = fine.get_mut(&block) {
        e.exact = false;
        e.written = 0;
        if e.open == 0 {
            fine.remove(&block);
        }
    }
}

/// Whether guarded `block` is open in some parts.
fn fine_open(block: usize) -> bool {
    fine_used() && fine_lock_other(block).get(&block).is_some_and(|e| e.open != 0)
}

/// Makes guarded `block` read-only whole again if it is open in parts; what
/// was written stays noted. Whether it is read-only whole now.
fn fine_close(block: usize) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
    if !fine_used() {
        return true;
    }
    let mut fine = fine_lock_other(block);
    let Some(e) = fine.get_mut(&block) else {
        return true;
    };
    let closing = e.open;
    if closing == 0 {
        return true;
    }
    // (`VICTORY_GUARD_FINE_SHARDS`: the map let go across the change; the
    // block's claim, or the guards' lock alone, keeps its state.)
    let mut fine = if fine_shards() {
        drop(fine);
        None
    } else {
        Some(fine)
    };
    let mut old = 0;
    let started = std::time::Instant::now();
    // SAFETY: title view memory we guard; only its protection changes.
    let done = unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READONLY, &mut old) } != 0;
    crate::host::clock::protected(started.elapsed().as_nanos() as u64);
    protect_site(CLOSE_SITE.get(), Some(started));
    if !done {
        return false;
    }
    fine_count(FC_CLOSED, 1);
    let fine = fine.get_or_insert_with(|| fine_lock_other(block));
    match fine.get_mut(&block) {
        Some(e) => {
            fine_closed(block, e, closing);
            e.open == 0
        }
        None => true,
    }
}

/// `block`'s parts `closed` (all those open when looked at) were made
/// read-only: no longer open. Without [`fine_shards`] the map was held all
/// along, and they are all that was open; with it, a part opened meanwhile
/// stays open. With [`fine_predict`] the parts faulted are noted for the
/// block's next faults.
fn fine_closed(block: usize, e: &mut Fine, closed: u16) {
    if fine_shards() {
        e.open &= !closed;
    } else {
        e.open = 0;
    }
    if fine_predict() != 0 && e.open == 0 {
        fine_seen_note(block, e.faulted, false);
        e.faulted = 0;
    }
}

/// The parts each block was last told written in by [`fine_take`] (exact,
/// not whole), for [`fine_guess`]: by a few bits of the block's number, with
/// some of the others beside the parts to tell blocks sharing a slot apart.
static FINE_LAST: [std::sync::atomic::AtomicU32; 1 << 13] = [const { std::sync::atomic::AtomicU32::new(0) }; 1 << 13];

fn fine_last_slot(block: usize) -> (&'static std::sync::atomic::AtomicU32, u32) {
    (&FINE_LAST[block % FINE_LAST.len()], ((block / FINE_LAST.len()) as u32 & 0xffff) << 16)
}

/// `block` was told written in `parts` (exact; 0: not known which).
fn fine_last_note(block: usize, parts: u16) {
    if faults::guess() {
        let (slot, tag) = fine_last_slot(block);
        slot.store(if parts == 0 { 0 } else { tag | u32::from(parts) }, std::sync::atomic::Ordering::Relaxed);
    }
}

/// The parts a first fault in clean `block`, at part `bit`, opens beside it
/// ([`faults::guess`]): from the first to the last of those the block was
/// last told written in and `bit`, all of them, if they are no more than
/// [`fine_most`] (one protection change opens them); else none.
fn fine_guess(block: usize, bit: u16) -> u16 {
    if !faults::guess() {
        return 0;
    }
    let (slot, tag) = fine_last_slot(block);
    let last = slot.load(std::sync::atomic::Ordering::Relaxed);
    if last & 0xffff_0000 != tag {
        return 0;
    }
    let parts = last as u16 | bit;
    let (from, to) = (parts.trailing_zeros(), 16 - parts.leading_zeros());
    if to - from > fine_most() {
        return 0;
    }
    (((u32::MAX << from) & !(u32::MAX << to)) as u16) & !bit
}

/// Whether a fine fault opens, beside the part it hit, the parts its block's
/// faults hit in the last two times it was open in parts, and the parts
/// already noted written; and a block that had to be opened whole the last
/// time is opened whole at its second fault (`VICTORY_GUARD_FINE_PREDICT=1`;
/// `=2`: at its first; 0, off, unless set; with [`guard_fine`]). It stands
/// in for [`faults::guess`] where both are on: a first fault then also opens
/// the parts last told, however far apart (the guess: none past a span of
/// [`fine_most`]).
///
/// Why: 919 guard faults a frame on the title's threads (21 ms of our
/// handler) for 60 first faults in clean blocks: most faults were in blocks
/// already written, not clean, which the guess never looked at: another view
/// of a page whose view made clean is told (made read-only whole again at
/// each asking of that one, [`protect_alias`], never clean itself), and
/// blocks made read-only whole again with their parts still noted. Each such
/// time the title wrote the same parts again, a fault each. The guess also
/// opened a whole span of parts (none if the span was more than
/// [`fine_most`]), and nothing for a block opened whole last time, which then
/// took [`fine_most`] + 1 faults again.
///
/// What is the same: a part opened by the prediction is noted written at
/// every view of the page before it is opened, as a faulted part is (what
/// the guess does), and is told written at the next asking; parts already
/// noted written cost nothing more to tell. At most [`fine_most`] parts are
/// open at once, as before; a block opened whole goes as one past
/// [`fine_most`] parts does ([`open_faulted`], told whole). What is kept of
/// a block is a few bits of its number's slot, checked by others of them: a
/// wrong one only opens parts noted written.
fn fine_predict() -> u8 {
    #[cfg(test)]
    if let Some(n) = PREDICT_IN_TEST.get() {
        return n;
    }
    static N: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        if !guard_fine() {
            return 0;
        }
        std::env::var("VICTORY_GUARD_FINE_PREDICT").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0).min(2)
    })
}

#[cfg(test)]
thread_local! {
    /// [`fine_predict`], for what this thread does (None: as set).
    pub(crate) static PREDICT_IN_TEST: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// [`fine_predict`]'s memory, by a few bits of the block's number: the parts
/// faulted the last time it was made read-only whole (bits 0-15), the time
/// before (16-31), opened whole the last time (32), then others of the
/// number's bits to tell blocks sharing a slot apart.
static FINE_SEEN: [std::sync::atomic::AtomicU64; 1 << 14] = [const { std::sync::atomic::AtomicU64::new(0) }; 1 << 14];
const SEEN_WHOLE: u64 = 1 << 32;

fn fine_seen_slot(block: usize) -> (&'static std::sync::atomic::AtomicU64, u64) {
    (&FINE_SEEN[block % FINE_SEEN.len()], ((block / FINE_SEEN.len()) as u64 & 0x7fff_ffff) << 33)
}

/// `block` was made read-only whole after faults in `faulted`; or (`whole`)
/// it was opened whole for having had [`fine_most`] parts.
fn fine_seen_note(block: usize, faulted: u16, whole: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    let (slot, tag) = fine_seen_slot(block);
    let was = slot.load(Relaxed);
    // (`VICTORY_GUARD_WHOLE_FIRST`: the times in a row it went whole.)
    if whole_first() != 0 {
        whole_streak_note(block, was & !0x1_ffff_ffff == tag && was & SEEN_WHOLE != 0, whole);
    }
    let last = if was & !0x1_ffff_ffff == tag { was & 0xffff } else { 0 };
    let now = if whole { tag | SEEN_WHOLE | (last << 16) | last } else { tag | (last << 16) | u64::from(faulted) };
    slot.store(now, Relaxed);
}

/// [`fine_predict`] for `block`: the parts faulted in its last two times,
/// and whether it was opened whole the last time.
fn fine_seen(block: usize) -> (u16, bool) {
    let (slot, tag) = fine_seen_slot(block);
    let was = slot.load(std::sync::atomic::Ordering::Relaxed);
    if was & !0x1_ffff_ffff != tag {
        return (0, false);
    }
    ((was as u16) | ((was >> 16) as u16), was & SEEN_WHOLE != 0)
}

/// Whether a guarded block that [`fine_predict`] saw opened whole this many
/// times in a row is opened whole at its first fault, not at its second
/// (`VICTORY_GUARD_WHOLE_FIRST=<times>`; 0, off, unless set; with
/// [`fine_predict`]). Every 16th such first fault takes the part path again
/// to see (a probe): if no second fault comes before the block is made
/// read-only whole again, the streak is over.
///
/// Why: the fault fallback paid two protection changes where one did. With
/// [`fine_predict`] a block opened whole the last time is opened whole at its
/// second fault: its first fault opens a part ([`open_fine_held`], a
/// protection change), its second falls back to [`open_faulted`], which
/// changes the whole block again. t47 (`VICTORY_FAULT_CLOCK=1`): 557 faults
/// a frame on the title's threads, 104 of them such second faults: 104
/// protection changes (each a round of translation-cache flushes sent to
/// every core, the submitting thread's too, and the process's address-space
/// lock its write-watch askings wait for) and 104 faults (~16 us of our
/// handler each) a frame that change nothing the second change does not.
///
/// What is the same: such a block is opened whole and told written whole by
/// the next asking, as it is after its second fault; it is noted written at
/// every view before it is opened ([`open_faulted`]). The only difference is
/// a block whose second fault would not have come: it is told whole, not in
/// its parts (more bytes looked at, never fewer: nothing is missed). A block
/// sharing a slot of [`FINE_SEEN`] with another is told apart by its tag, as
/// [`fine_predict`] tells them.
fn whole_first() -> u8 {
    #[cfg(test)]
    if let Some(n) = WHOLE_FIRST_IN_TEST.get() {
        return n;
    }
    static N: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        if fine_predict() == 0 {
            return 0;
        }
        let n = std::env::var("VICTORY_GUARD_WHOLE_FIRST").ok().and_then(|v| v.trim().parse::<u8>().ok()).unwrap_or(0).min(64);
        if n > 0 {
            tracing::info!("blocks opened whole {n} times in a row are opened whole at their first fault (VICTORY_GUARD_WHOLE_FIRST)");
        }
        n
    })
}

#[cfg(test)]
thread_local! {
    /// [`whole_first`], for what this thread does (None: as set).
    pub(crate) static WHOLE_FIRST_IN_TEST: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// [`whole_first`]'s streaks, by [`FINE_SEEN`]'s slot: how many times in a
/// row the block of that slot was opened whole (valid while the slot's tag
/// is the block's and it says opened whole).
static WHOLE_STREAK: [std::sync::atomic::AtomicU8; 1 << 14] = [const { std::sync::atomic::AtomicU8::new(0) }; 1 << 14];

/// Since the last line ([`whole_first_line`]): first faults that opened a
/// block whole (a protection change and a fault saved each), probes, and
/// streaks over (a probe, or another block, closed in parts).
static WHOLE_FIRST_COUNTS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
const WF_WHOLE: usize = 0;
const WF_PROBE: usize = 1;
const WF_OVER: usize = 2;

/// [`fine_seen_note`] for [`whole_first`]: `block` opened whole now
/// (`whole`) or made read-only whole from parts; `was_whole`: its slot said
/// it was opened whole the time before.
fn whole_streak_note(block: usize, was_whole: bool, whole: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    let streak = &WHOLE_STREAK[block % WHOLE_STREAK.len()];
    let n = whole_first();
    let was = if was_whole { streak.load(Relaxed) } else { 0 };
    if !whole {
        if was >= n {
            WHOLE_FIRST_COUNTS[WF_OVER].fetch_add(1, Relaxed);
        }
        streak.store(0, Relaxed);
        return;
    }
    // (Kept below the top, so that every 16th past `n` stays a probe.)
    let next = if was >= n.saturating_add(160) { n } else { was.saturating_add(1) };
    streak.store(next, Relaxed);
}

/// Whether the first fault in guarded `block` (nothing open), opened whole
/// the last time (`was_whole`), opens it whole ([`whole_first`]); counted.
fn whole_first_now(block: usize, was_whole: bool) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let n = whole_first();
    if n == 0 || !was_whole {
        return false;
    }
    let streak = WHOLE_STREAK[block % WHOLE_STREAK.len()].load(Relaxed);
    if streak < n {
        return false;
    }
    if (streak - n) % 16 == 15 {
        // A probe: in parts, as before, to see whether the second comes.
        WHOLE_FIRST_COUNTS[WF_PROBE].fetch_add(1, Relaxed);
        return false;
    }
    WHOLE_FIRST_COUNTS[WF_WHOLE].fetch_add(1, Relaxed);
    true
}

/// The line of [`whole_first`], per frame.
pub(crate) fn whole_first_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    if whole_first() == 0 || frames <= 0.0 {
        return;
    }
    let [whole, probes, over] = [WF_WHOLE, WF_PROBE, WF_OVER].map(|i| WHOLE_FIRST_COUNTS[i].swap(0, Relaxed) as f64 / frames);
    tracing::info!(
        "first faults that opened a block whole per frame (VICTORY_GUARD_WHOLE_FIRST={}): {whole:.1} (as many protection changes and faults \
         of the title's threads saved), probes in parts {probes:.1}, streaks over {over:.1}",
        whole_first()
    );
}

/// Since the last line: parts opened by [`fine_predict`], blocks it opened
/// whole, faults in blocks not clean whose page has other views, and faults
/// at a part already noted written.
static PREDICT_COUNTS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The counts of [`PREDICT_COUNTS`] since the last call, per frame.
pub(super) fn predict_counts(frames: f64) -> [f64; 4] {
    [0, 1, 2, 3].map(|i| PREDICT_COUNTS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames.max(1e-9))
}

/// The parts `block` was last told written in, exact ([`faults::guess`]'s
/// memory; nothing without it).
fn fine_last_told(block: usize) -> u16 {
    if !faults::guess() {
        return 0;
    }
    let (slot, tag) = fine_last_slot(block);
    let last = slot.load(std::sync::atomic::Ordering::Relaxed);
    if last & 0xffff_0000 != tag { 0 } else { last as u16 }
}

/// What an asking tells of guarded `block`, written, read-only whole (or
/// open whole) from now on: its parts written, all of them if not known.
/// `beside`: what was put in beside its guard ([`beside_parts::taken`]: 0
/// nothing, [`WHOLE`] not known, else those parts, told with them).
/// Forgets them.
fn fine_take(block: usize, beside: u16) -> u16 {
    if !fine_used() {
        return WHOLE;
    }
    let mut fine = fine_lock_other(block);
    match fine.get(&block).copied() {
        Some(e) if e.open == 0 => {
            fine.remove(&block);
            drop(fine);
            let told = if e.exact && beside != WHOLE { e.written | beside } else { WHOLE };
            if beside != 0 && told != WHOLE {
                beside_parts::told_fine();
            }
            fine_last_note(block, if told == WHOLE { 0 } else { told });
            told
        }
        Some(e) => {
            // Still open in parts (made read-only whole could not be): told
            // whole, and whole while that lasts.
            fine.insert(block, Fine { written: 0, exact: false, ..e });
            WHOLE
        }
        None => WHOLE,
    }
}

/// [`fine_take`] of a block left open in parts while it rests: told in the
/// parts written, and from now on its open parts count as written (a write
/// there is not seen).
fn fine_take_resting(block: usize, beside: u16) -> u16 {
    let mut fine = fine_lock_other(block);
    let Some(e) = fine.get_mut(&block) else {
        return WHOLE;
    };
    let told = if e.exact && beside != WHOLE { e.written | e.open | beside } else { WHOLE };
    if beside != 0 && told != WHOLE {
        beside_parts::told_fine();
    }
    e.exact &= beside != WHOLE;
    e.written = e.open;
    told
}

/// Whether a guarded block the title writes again soon after each time it is
/// made read-only whole is left open in the parts it writes, and told written
/// in those parts at every asking instead (`VICTORY_GUARD_KEEP=1`; off by
/// default; with [`guard_fine`]): `(streak, hold)`, from
/// `VICTORY_GUARD_KEEP_STREAK=<closes>` (2 unless set: a block made read-only
/// whole and opened again by a fault in the same or the next frame this many
/// times in a row) and `VICTORY_GUARD_KEEP_HOLD=<frames>` (30 unless set: how
/// long it is left open, then made read-only whole once to see; opened again
/// in the same or the next frame, it is left open twice as long, up to 8
/// times).
///
/// Why (t69 sampling profile, 40 s walking, line thread `victory-submit`):
/// 2.59 ms a frame in `NtProtectVirtualMemory`, of it 2.28 ms in
/// [`fine_close`] called by [`cover`] ([`protect_alias`]): the title writes a
/// page through one view (a fine fault opens a 4 KiB part there), our copies
/// are of another view of it, and to make that one clean at each asking the
/// view written is made read-only whole again, ~240 times a frame at ~9 us
/// each (the processors of the process told to forget the old protection).
/// The next frame the title writes the same part again: a fault on its thread
/// (~20 us of our handler) and a protection change to open it again. Left
/// open, a part costs a look at its 4 KiB at each refresh over it (~0.1-0.3
/// us, `shadow_bench::keep_bench`).
///
/// What is the same: nothing written is missed. A part left open is told
/// written at every asking of the block, at every view of the page: at the
/// view written as a resting block's open parts are ([`fine_take_resting`]),
/// at the other views by their note of the parts written ([`keep_tell_at`]:
/// the view asked about stays not clean, and its next asking tells the open
/// parts, and whatever faults noted since). The parts not left open stay
/// read-only: a write there faults and is noted at every view, as before.
/// Only blocks open in parts by fine faults are kept (a block opened whole
/// goes as before), and what decides is looked at under the block's claim
/// (renderer port #6) or the guards' lock alone, as the close it replaces.
pub(crate) fn guard_keep() -> Option<(u32, u64)> {
    #[cfg(test)]
    if let Some(set) = KEEP_IN_TEST.get() {
        return Some(set).filter(|_| guard_fine());
    }
    static SET: std::sync::OnceLock<Option<(u32, u64)>> = std::sync::OnceLock::new();
    *SET.get_or_init(|| {
        if cfg!(test) || !guard_fine() || !crate::switch::on("VICTORY_GUARD_KEEP") {
            return None;
        }
        let read = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok());
        let streak = read("VICTORY_GUARD_KEEP_STREAK").unwrap_or(2).clamp(1, 64) as u32;
        let hold = read("VICTORY_GUARD_KEEP_HOLD").unwrap_or(30).clamp(1, 10_000);
        tracing::info!(streak, hold, "blocks written again soon after each close left open in their parts (VICTORY_GUARD_KEEP=1)");
        Some((streak, hold))
    })
}

#[cfg(test)]
thread_local! {
    /// [`guard_keep`], for what this thread does (None: as set, off).
    pub(crate) static KEEP_IN_TEST: std::cell::Cell<Option<(u32, u64)>> = const { std::cell::Cell::new(None) };
    /// [`keep_frame`] for this thread (None: the frames begun).
    static KEEP_FRAME_IN_TEST: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// The frame [`guard_keep`] counts by.
fn keep_frame() -> u64 {
    #[cfg(test)]
    if let Some(frame) = KEEP_FRAME_IN_TEST.get() {
        return frame;
    }
    crate::frame::current()
}

/// What [`guard_keep`] knows of a block: the frame it was last made read-only
/// whole by an asking (`u64::MAX`: not yet), how many times in a row it was
/// opened again in that frame or the next, until when it is left open
/// (0: never was), and how many times its hold was doubled.
#[derive(Clone, Copy)]
struct Keep {
    closed: u64,
    streak: u32,
    until: u64,
    shift: u8,
}

const KEEP_SHARDS: usize = 64;
type KeepMap = std::collections::HashMap<usize, Keep, std::hash::BuildHasherDefault<PageHash>>;
/// Whether [`KEEPS`] ever held anything.
static KEEP_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static KEEPS: [Mutex<KeepMap>; KEEP_SHARDS] = [const { Mutex::new(KeepMap::with_hasher(std::hash::BuildHasherDefault::new())) }; KEEP_SHARDS];

/// Since the last line ([`guard_keep_line`]): askings that left a block open
/// at the view written for another view's sake, askings of the block itself
/// that left it open, holds begun, holds begun again twice as long, holds
/// over (the block made read-only whole to see).
static KEEP_COUNTS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
const KC_KEPT_ALIAS: usize = 0;
const KC_KEPT_HERE: usize = 1;
const KC_BEGUN: usize = 2;
const KC_LONGER: usize = 3;
const KC_OVER: usize = 4;

fn keep_count(what: usize, n: u64) {
    KEEP_COUNTS[what].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

/// Whether `block`, guarded and open in parts, written since it was looked
/// at, is left open now ([`guard_keep`]); if not, the caller makes it
/// read-only whole, and that is noted.
fn keep_decide(block: usize) -> bool {
    let Some((streak, hold)) = guard_keep() else {
        return false;
    };
    let frame = keep_frame();
    KEEP_ANY.store(true, std::sync::atomic::Ordering::Relaxed);
    let mut keeps = KEEPS[block % KEEP_SHARDS].lock().unwrap_or_else(|e| e.into_inner());
    if keeps.len() > 1 << 14 {
        // Blocks not held and not closed lately: forgotten.
        keeps.retain(|_, k| k.until > frame || k.closed != u64::MAX && k.closed + 2 >= frame);
    }
    let k = keeps.entry(block).or_insert(Keep { closed: u64::MAX, streak: 0, until: 0, shift: 0 });
    if k.until > frame {
        return true;
    }
    if k.until != 0 && k.closed == u64::MAX {
        // Its hold is over: made read-only whole once, to see.
        keep_count(KC_OVER, 1);
        k.closed = frame;
        return false;
    }
    // Opened again since it was made read-only whole: soon, or not.
    let soon = k.closed != u64::MAX && frame <= k.closed.saturating_add(1);
    if soon {
        k.streak = k.streak.saturating_add(1);
    } else {
        k.streak = 0;
        k.shift = 0;
        k.until = 0;
    }
    if k.streak >= streak {
        if k.until != 0 {
            // Opened again right after its hold: twice as long.
            k.shift = (k.shift + 1).min(3);
            keep_count(KC_LONGER, 1);
        }
        keep_count(KC_BEGUN, 1);
        k.until = frame.saturating_add(hold << k.shift).max(frame + 1);
        k.closed = u64::MAX;
        return true;
    }
    k.closed = frame;
    false
}

/// The blocks of `[first, last)` are no longer what they were (unmapped,
/// freed, remapped): what [`guard_keep`] knew of them goes.
fn keep_forget(first: usize, last: usize) {
    if !KEEP_ANY.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    for (shard, map) in KEEPS.iter().enumerate() {
        let mut keeps = map.lock().unwrap_or_else(|e| e.into_inner());
        if keeps.is_empty() {
            continue;
        }
        if last - first <= 4 * KEEP_SHARDS {
            // (Only this shard's blocks of the range.)
            let start = first + (shard + KEEP_SHARDS - first % KEEP_SHARDS) % KEEP_SHARDS;
            (start..last).step_by(KEEP_SHARDS).for_each(|block| {
                keeps.remove(&block);
            });
        } else {
            keeps.retain(|&block, _| !(first..last).contains(&block));
        }
    }
}

/// Whether `block` is left open now ([`keep_decide`] said so, and its hold is
/// not over): a look only.
fn keep_holds(block: usize) -> bool {
    guard_keep().is_some()
        && KEEPS[block % KEEP_SHARDS].lock().unwrap_or_else(|e| e.into_inner()).get(&block).is_some_and(|k| k.until > keep_frame())
}

/// The parts of guarded `block` open now (fine faults).
fn fine_open_parts(block: usize) -> u16 {
    if !fine_used() {
        return 0;
    }
    fine_lock_other(block).get(&block).map_or(0, |e| e.open)
}

/// [`protect_alias`] for [`cover`] with [`guard_keep`]: `Some(0)` when
/// `block` is read-only whole now, `Some(parts)` when it is left open in
/// `parts` (to be told written at the view covered, [`keep_tell_at`]), `None`
/// when it is not covered.
fn protect_alias_or_keep(g: &Guards, block: usize, mut claims: Option<&mut Claims>) -> Option<u16> {
    if let Some(c) = claims.as_deref_mut()
        && !c.holds(block)
        && !c.try_one(block)
    {
        return None;
    }
    // (Its claim held, or the guards' lock alone: its open parts change not.)
    if g.protected.contains(block) {
        let open = fine_open_parts(block);
        if open != 0 && keep_decide(block) {
            g.aliased.insert(block);
            keep_count(KC_KEPT_ALIAS, 1);
            return Some(open);
        }
    }
    protect_alias(g, block, claims).then_some(0)
}

/// `block` was just told written (in what its asking found), and another
/// view of its page is left open in `parts` ([`guard_keep`]): it stays not
/// clean, and from now on those parts count as written at it, with what
/// faults note there after (a fault at any view notes its part at every
/// view, [`open_fine_held`]). What is not known exactly stays so (told whole).
fn keep_tell_at(block: usize, parts: u16) {
    let mut fine = fine_lock_other(block);
    match fine.get_mut(&block) {
        Some(e) => {
            if e.exact {
                e.written |= parts;
            }
        }
        None => {
            fine.insert(block, Fine { written: parts, exact: true, open: 0, faulted: 0 });
        }
    }
}

/// Sites of protection changes counted per frame with [`guard_keep`]
/// ([`guard_keep_line`]): fine closes ([`fine_close`]) asked by an asking of
/// the block itself, fine closes of another view's block ([`protect_alias`]),
/// other views' blocks guarded, runs guarded ([`protect_here`]), runs of
/// fine closes ([`fine_close_runs`]).
const PS_CLOSE: usize = 0;
const PS_ALIAS_CLOSE: usize = 1;
const PS_ALIAS: usize = 2;
const PS_RUN: usize = 3;
const PS_CLOSE_RUN: usize = 4;
const PS_SITES: usize = 5;

/// Since the last line, on the submitting thread: calls and ns by site.
static PROTECT_SITES: [std::sync::atomic::AtomicU64; 2 * PS_SITES] = [const { std::sync::atomic::AtomicU64::new(0) }; 2 * PS_SITES];

thread_local! {
    /// The site [`fine_close`] counts its change at.
    static CLOSE_SITE: std::cell::Cell<usize> = const { std::cell::Cell::new(PS_CLOSE) };
}

/// A protection change at `site`, begun at `started` (with [`guard_keep`],
/// on the submitting thread).
fn protect_site(site: usize, started: Option<std::time::Instant>) {
    if guard_keep().is_none() || !crate::host::clock::submitting() {
        return;
    }
    let Some(started) = started else { return };
    use std::sync::atomic::Ordering::Relaxed;
    PROTECT_SITES[site].fetch_add(1, Relaxed);
    PROTECT_SITES[PS_SITES + site].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
}

/// The line of [`guard_keep`], per frame: the protection changes of the
/// submitting thread by site, and what was kept open.
pub(crate) fn guard_keep_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let Some((streak, hold)) = guard_keep() else { return };
    if frames <= 0.0 {
        return;
    }
    let sites: Vec<f64> = PROTECT_SITES.iter().map(|c| c.swap(0, Relaxed) as f64 / frames).collect();
    let counts: Vec<f64> = KEEP_COUNTS.iter().map(|c| c.swap(0, Relaxed) as f64 / frames).collect();
    let calls: f64 = sites[..PS_SITES].iter().sum();
    let ms: f64 = sites[PS_SITES..].iter().sum::<f64>() / 1e6;
    let frame = keep_frame();
    let held: usize = KEEPS.iter().map(|m| m.lock().unwrap_or_else(|e| e.into_inner()).values().filter(|k| k.until > frame).count()).sum();
    tracing::info!(
        "guards kept open per frame (VICTORY_GUARD_KEEP=1, streak {streak}, hold {hold} frames): protection changes on the submitting thread {calls:.1} \
         ({ms:.2} ms): closes of other views {:.1} ({:.2} ms), closes {:.1} ({:.2} ms), other views guarded {:.1}, runs guarded {:.1}, closes in runs {:.1}; \
         blocks kept open now {held}; askings that left one open: for another view {:.1}, itself {:.1}; holds begun {:.1} (of them twice as long {:.1}), over {:.1}",
        sites[PS_ALIAS_CLOSE],
        sites[PS_SITES + PS_ALIAS_CLOSE] / 1e6,
        sites[PS_CLOSE],
        sites[PS_SITES + PS_CLOSE] / 1e6,
        sites[PS_ALIAS],
        sites[PS_RUN],
        sites[PS_CLOSE_RUN],
        counts[KC_KEPT_ALIAS],
        counts[KC_KEPT_HERE],
        counts[KC_BEGUN],
        counts[KC_LONGER],
        counts[KC_OVER],
    );
}

/// A write fault of the title's at `at` with [`guard_fine`] on: the 4 KiB it
/// hit opened, the block left guarded and not clean, the part noted at every
/// view of the page. As [`open_faulted`] answers: 1 when `at` is writable
/// now (or another thread opened it), 0 when the block is not guarded. None:
/// nothing done, the block is to be opened whole ([`fine_most`], or the
/// part's protection could not be changed).
///
/// With renderer port #6, as [`open_faulted`] does: the guards' lock shared,
/// the claims of the block and of its page's other views held, in order,
/// while their states change.
fn open_fine(at: usize) -> Option<(usize, std::time::Duration)> {
    let block = at / BLOCK;
    // (A hot block, `VICTORY_GUARD_FINE_HOT_MS`: whole, nothing done here.)
    if fine_is_hot(block) {
        fine_count(FC_HOT, 1);
        return None;
    }
    let began = std::time::Instant::now();
    let views_of = |g: &Guards| -> Vec<usize> {
        let mut views: Vec<usize> = if g.aliased.contains(block) {
            crate::inplace::pages_of(block * BLOCK).into_iter().map(|p| p / BLOCK).collect()
        } else {
            Vec::new()
        };
        views.push(block);
        views.sort_unstable();
        views.dedup();
        views
    };
    if !port_guard() {
        let g = guards();
        let waited = began.elapsed();
        if faults::on() {
            faults::add(faults::LOCK_NS, waited.as_nanos() as u64);
        }
        if !g.protected.contains(block) {
            return Some((0, waited));
        }
        let views = views_of(&g);
        return open_fine_held(&g, at, &views).map(|opened| (opened, waited));
    }
    let g = guards_shared();
    let waited = began.elapsed();
    port6_count(P6_FAULT_WAIT_NS, waited.as_nanos() as u64);
    if faults::on() {
        faults::add(faults::LOCK_NS, waited.as_nanos() as u64);
    }
    let mut views: Vec<usize> = vec![block];
    loop {
        let claiming = faults::now();
        let _claims = Claims::wait_for(&views);
        faults::add(faults::CLAIM_NS, faults::since(claiming));
        if !g.protected.contains(block) {
            return Some((0, waited));
        }
        // (The views as the table has them now; a view mapped after this
        // opens what is guarded of the page, holding the lock alone.)
        let now = views_of(&g);
        if now.iter().any(|b| views.binary_search(b).is_err()) {
            // Their claims too, in order: again.
            views = now;
            continue;
        }
        let done = open_fine_held(&g, at, &now);
        if done == Some(1) {
            port6_count(P6_FAULTS, 1);
        }
        return done.map(|opened| (opened, waited));
    }
}

/// [`open_fine`] with the guards held (alone, or shared with the claims of
/// `views` held): `views`, the blocks of the page's views, `at`'s among them,
/// in order. `at`'s block is guarded.
fn open_fine_held(g: &Guards, at: usize, views: &[usize]) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    let block = at / BLOCK;
    let part = at % BLOCK / KERNEL_PAGE;
    let bit = 1u16 << part;
    let locking = faults::now();
    let mut fine = FineHeld::new(false);
    let mine = fine.of(block).get(&block).copied().unwrap_or_default();
    faults::add(faults::FINE_NS, faults::since(locking));
    let open = mine.open;
    if open & bit != 0 {
        // Another thread's fault opened it meanwhile.
        return Some(1);
    }
    let predict = fine_predict();
    let first = g.clean.contains(block);
    let (seen, was_whole) = if predict != 0 { fine_seen(block) } else { (0, false) };
    if (open | bit).count_ones() > fine_most()
        // (`VICTORY_GUARD_FINE_PREDICT`: opened whole the last time, whole
        // at its second fault, or `=2` its first.)
        || was_whole && (open != 0 || predict >= 2)
        // (`VICTORY_GUARD_WHOLE_FIRST`: opened whole so many times in a row,
        // whole at its first fault: one protection change, not two.)
        || open == 0 && whole_first_now(block, was_whole)
    {
        if (open | bit).count_ones() <= fine_most() {
            PREDICT_COUNTS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if predict != 0 {
            fine_seen_note(block, 0, true);
        }
        fine_count(FC_WHOLE, 1);
        fine_heat(block);
        return None;
    }
    FINE_ANY.store(true, std::sync::atomic::Ordering::Relaxed);
    if faults::on() && !first {
        if views.len() > 1 {
            PREDICT_COUNTS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if mine.exact && mine.written & bit != 0 {
            PREDICT_COUNTS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
    let guess = if predict != 0 {
        // The parts faulted the last two times, then those already noted
        // written (nothing more to tell), as many as fit.
        // (With `VICTORY_GUARD_FINE_GUESS` too, a first fault adds the parts
        // last told, however far apart.)
        let noted = if mine.exact && !first { mine.written } else { 0 };
        let told = if first { fine_last_told(block) } else { 0 };
        let fits = |parts: u16| (open | bit | parts).count_ones() <= fine_most();
        let all = (seen | noted | told) & !open & !bit;
        if fits(all) {
            all
        } else if fits(noted & !open & !bit) {
            noted & !open & !bit
        } else {
            0
        }
    } else if first {
        // (`VICTORY_GUARD_FINE_GUESS`: the first fault in a clean block opens
        // the parts it was told written in last time too, noted written.)
        fine_guess(block, bit)
    } else {
        0
    };
    let bits = bit | guess;
    // All of it before the part can be written: the bytes are written at
    // every view of the page.
    for &v in views {
        let map = fine.of(v);
        if g.protected.contains(v) && g.clean.contains(v) {
            let e = map.entry(v).or_default();
            e.written = bits;
            e.exact = true;
        } else if let Some(e) = map.get_mut(&v)
            && e.exact
        {
            e.written |= bits;
        }
        g.clean.remove(v);
        PUBLISHED.clear(v);
    }
    // (`VICTORY_GUARD_FINE_SHARDS`: no map held across the changes; the
    // claims, or the guards' lock alone, keep the block's state.)
    fine.release();
    // A run of parts at a time (one, without a guess); the faulted part's
    // run first: if it cannot be opened, nothing is.
    let mut opened = 0u16;
    let runs = part_runs(bits).map(|(from, to)| (from, to, (from..to).contains(&part)));
    let (mine, guessed): (Vec<_>, Vec<_>) = runs.partition(|r| r.2);
    for (k, (from, to, _)) in mine.into_iter().chain(guessed).enumerate() {
        let mut old = 0;
        let page = block * BLOCK + from * KERNEL_PAGE;
        let len = (to - from) * KERNEL_PAGE;
        let started = std::time::Instant::now();
        // SAFETY: pages of a block we made read-only; only their protection changes.
        let done = unsafe { VirtualProtect(page as *const _, len, PAGE_READWRITE, &mut old) } != 0;
        let took = started.elapsed().as_nanos() as u64;
        crate::host::clock::protected(took);
        if faults::on() {
            faults::add(faults::PROTECT_NS, took);
        }
        if done && !matches!(old, PAGE_READONLY | PAGE_READWRITE) {
            // Not what we left there: as it was, and the block opened whole
            // (a guessed run: left closed, told written all the same).
            // SAFETY: as above.
            unsafe { VirtualProtect(page as *const _, len, old, &mut old) };
            if k == 0 {
                return None;
            }
            continue;
        }
        if !done {
            if k == 0 {
                return None;
            }
            continue;
        }
        opened |= ((u32::MAX << from) & !(u32::MAX << to)) as u16;
    }
    {
        let e = fine.of(block).entry(block).or_default();
        e.open |= opened;
        e.faulted |= opened & bit;
    }
    drop(fine);
    fine_count(FC_FAULTS, 1);
    if predict != 0 {
        PREDICT_COUNTS[0].fetch_add(u64::from((opened & guess).count_ones()), std::sync::atomic::Ordering::Relaxed);
    }
    if faults::on() {
        faults::add(if first { faults::FIRST } else { faults::LATER }, 1);
        faults::add(faults::GUESSED, u64::from((opened & guess).count_ones()));
    }
    if first {
        g.opened(block);
    }
    Some(1)
}

/// Before our own write into title memory `[at, at + len)` through the
/// kernel (which does not fault into our handler): opens its guarded blocks.
/// The runtime calls it (as `kernel_will_write`) before the title's kernel
/// reads into its own memory.
pub fn writing(at: usize, len: usize) {
    // What is final there ends first (`crate::finals`, `VICTORY_FINALS`).
    crate::finals::written(at, len);
    // The arena uploaded on write: noted before the bytes (no call comes
    // after them here); the notice of their end notes it again where there
    // is one (`title_memory_written`, `KernelWrite`, `crate::arena::Noting`).
    crate::arena::wrote(at, len);
    // (Sealed title memory too, `VICTORY_ASK_SEAL`.)
    seal::unseal_range(at, len);
    // The length is the title's (`fread`'s size times count, saturated).
    let last = at.saturating_add(len).div_ceil(BLOCK);
    if !light() || PROTECTED.any(at / BLOCK, last) {
        // (`VICTORY_GUARD_OPEN_SHARED`: under the lock shared, the blocks'
        // claims held, as a fault opens them.)
        let opened = if light() && faults::open_shared() {
            open_shared(at, at.saturating_add(len))
        } else {
            let waiting = faults::now();
            let g = guards_timed();
            let held = faults::now();
            let opened = open(&g, at, at.saturating_add(len));
            drop(g);
            if waiting.is_some() {
                faults::add(faults::WRITING, 1);
                faults::add(faults::WRITING_WAIT_NS, held.map_or(0, |h| h.duration_since(waiting.unwrap_or(h)).as_nanos() as u64));
                faults::add(faults::WRITING_HELD_NS, faults::since(held));
            }
            opened
        };
        #[cfg(feature = "diagnostics")]
        {
            tally(6, opened as u64);
            crate::faultbook::note(crate::faultbook::What::Ours, at / BLOCK, last, opened as u64);
        }
        let _ = opened;
    }
    // A placed texture there changes with no descriptor written.
    crate::descriptor::host::remapped(at, len);
}

/// [`open`] of `[start, end)` for our own write ([`writing`]) with the
/// guards' lock shared ([`faults::open_shared`]): the claims of the blocks
/// it opens and of their pages' other views are waited for, in order, and
/// held while their states change, as [`open_faulted`] holds them. Of the
/// blocks guarded when they were looked at; one guarded after that (by
/// someone holding its claim) is left so. How many were opened.
fn open_shared(start: usize, end: usize) -> usize {
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    if first >= last {
        return 0;
    }
    let waiting = faults::now();
    let g = guards_shared();
    let held = faults::now();
    // The blocks to claim: those guarded in the range, those of it guarded
    // together with other views, and those views; with each aliased block's
    // views as the table had them then.
    let look = |g: &Guards| -> (Vec<usize>, Vec<(usize, Vec<usize>)>) {
        let mut want: Vec<usize> = g.protected.range(first..last).collect();
        let mut others: Vec<(usize, Vec<usize>)> = Vec::new();
        for block in g.aliased.range(first..last) {
            let views: Vec<usize> = crate::inplace::pages_of(block * BLOCK).into_iter().map(|p| p / BLOCK).collect();
            want.push(block);
            want.extend_from_slice(&views);
            others.push((block, views));
        }
        want.sort_unstable();
        want.dedup();
        (want, others)
    };
    let mut want: Vec<usize> = Vec::new();
    let opened = loop {
        let claims = Claims::wait_for(&want);
        let (now, others) = look(&g);
        if now.iter().any(|b| want.binary_search(b).is_err()) {
            // Their claims too, in order: again.
            drop(claims);
            want = now;
            continue;
        }
        break open_claimed(&g, first, last, &claims, &others);
    };
    drop(g);
    if waiting.is_some() {
        faults::add(faults::WRITING, 1);
        faults::add(faults::WRITING_SHARED, 1);
        faults::add(faults::WRITING_WAIT_NS, held.map_or(0, |h| h.duration_since(waiting.unwrap_or(h)).as_nanos() as u64));
        faults::add(faults::WRITING_HELD_NS, faults::since(held));
    }
    opened
}

/// [`open_given`] of the blocks `[first, last)` with the lock shared, of
/// those whose claims `claims` holds; `others`, the views of the range's
/// aliased blocks as they were when the claims were taken.
fn open_claimed(g: &Guards, first: usize, last: usize, claims: &Claims, others: &[(usize, Vec<usize>)]) -> usize {
    // (The claims were waited for in order.)
    let mine = |b: usize| claims.0.binary_search(&b).is_ok();
    let mut blocks: Vec<usize> = g.protected.range(first..last).filter(|&b| mine(b)).collect();
    let here = blocks.len();
    let aliased: Vec<usize> = g.aliased.range(first..last).filter(|&b| mine(b)).collect();
    if !aliased.is_empty() {
        let one = open_one_view();
        for block in aliased {
            g.aliased.remove(block);
            let views = others.iter().find(|o| o.0 == block).map(|o| o.1.as_slice()).unwrap_or(&[]);
            for &other in views.iter().filter(|&&o| mine(o)) {
                arena_due(other);
                if one {
                    // Before the first can be written.
                    g.clean.remove(other);
                    fine_unknown(other);
                    PUBLISHED.clear(other);
                    continue;
                }
                g.aliased.remove(other);
                if !(first..last).contains(&other) && g.protected.contains(other) {
                    blocks.push(other);
                }
            }
        }
    }
    unguard(g, &blocks);
    here
}

/// The kernel writes title memory `[at, at + len)` until what this returns
/// is dropped ([`kernel_writing`]).
pub struct KernelWrite(usize, usize, #[allow(dead_code)] crate::arena::Noting);

/// The runtime is about to have the kernel write title memory
/// `[at, at + len)` (a file read): its guarded blocks are opened, as by
/// [`writing`], and no refresh guards them again before what this returns is
/// dropped, at the end of that call. One that did would make the kernel's
/// write fail (the kernel does not fault into our handler): a read cut
/// short, which the title takes for what the file holds.
pub fn kernel_writing(at: usize, len: usize) -> KernelWrite {
    // What is final there ends first (`crate::finals`, `VICTORY_FINALS`).
    crate::finals::written(at, len);
    // (Blocks the card owns: the kernel's write would fail on them.)
    crate::gpu_owned::demote_range(at, len, "the kernel's write");
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    // (Sealed title memory too, and none sealed until it is done: `VICTORY_ASK_SEAL`.)
    seal::kernel_write_begin(first * BLOCK, if len == 0 { 0 } else { (last - first) * BLOCK });
    let late = {
        let mut g = guards_timed();
        // (`VICTORY_HOLES_KEPT`: holes asked about meanwhile are asked again.)
        holes_kept::told();
        // (`VICTORY_KERNEL_OPEN_LATE`: the read's own blocks noted open and
        // claimed here, made writable after the lock below; BeornBlackclaw/
        // Darner 2e05bc4a, Xebeth.)
        let late = if len != 0 && cover_once::kernel_open_late() {
            let (_, blocks) = open_which(&g, at, at.saturating_add(len), None);
            let mut claims = Claims::none();
            // (Other views of their pages, and a block whose claim another
            // has: opened under the lock, as before.)
            let (inside, outside): (Vec<usize>, Vec<usize>) =
                blocks.into_iter().partition(|&block| (first..last).contains(&block) && claims.try_one(block));
            unguard(&g, &outside);
            unguard_notes(&g, &inside);
            Some((inside, claims))
        } else {
            open(&g, at, at.saturating_add(len));
            None
        };
        if len != 0 {
            // Nothing known of them stands while they are left alone.
            let absent: Vec<usize> = g.absent.range(first..last).collect();
            for block in absent {
                if g.forget_hole(block) {
                    PUBLISHED.clear(block);
                }
            }
            g.kernel.push((first, last));
        }
        late
    };
    // Left alone from the hold above on (`Guards::kernel`), and claimed: no
    // asking guards them again, a title's write fault on one waits for its
    // claim, and the kernel writes only once this returns.
    if let Some((inside, claims)) = late {
        unguard_host(&inside);
        cover_once::late(inside.len() as u64);
        drop(claims);
    }
    crate::descriptor::host::remapped(at, len);
    // The arena uploaded on write: noted now and again when the read is
    // done (the bytes are in when this is dropped).
    crate::arena::wrote(at, len);
    KernelWrite(first, if len == 0 { first } else { last }, crate::arena::Noting::new(at, len))
}

impl Drop for KernelWrite {
    fn drop(&mut self) {
        if self.0 == self.1 {
            return;
        }
        seal::kernel_write_end(self.0 * BLOCK, (self.1 - self.0) * BLOCK);
        let mut g = guards();
        if let Some(i) = g.kernel.iter().position(|&r| r == (self.0, self.1)) {
            g.kernel.swap_remove(i);
        }
    }
}

/// What `VICTORY_PAGE_WRITES` asks to be done with a write the guards do
/// not see once its bytes are there ([`title_memory_written`]), as bits:
/// 1, the guarded blocks under it are opened and count as written (host
/// copies of buffers and textures read through tables take them again);
/// 2, the placed textures picked by index that lie under it are due again;
/// 4, both also for reads to plain addresses when they have finished.
/// Unset or `guards`: bit 1 alone. `0`: nothing, counted only (the default
/// until run 199). `1`: bits 1 and 2. `slots`: bit 2 alone. `all`:
/// everything.
/// (Bit 1 by default: in every run 10,000 to 50,000 guarded blocks of host
/// copies lay under such writes and kept the bytes from before; runs 197
/// and 198 opened them, 9,766 and 10,796 blocks, with nothing worse for
/// it. Bit 2 makes texture slots due and is the one that flooded the
/// queue in an earlier form: still asked for by name.)
pub(crate) fn page_writes() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_PAGE_WRITES").as_deref().map(str::trim) {
        Ok("0") => 0,
        Ok("1") => 3,
        Ok("slots") => 2,
        Ok("all") => 7,
        _ => 1,
    })
}

/// Since the start: writes into physical pages through the runtime's own
/// views that landed at addresses the title has mapped (one for each run
/// of addresses); their bytes; guarded blocks that lay under them (host
/// copies that would otherwise keep the bytes from before); reads to
/// plain addresses that finished.
pub(crate) static WRITTEN: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The bytes of a write the guards do not see are there: title memory
/// `[at, at + len)`. `pages`: DirectStorage wrote them into physical pages
/// through a view of the runtime's own, and this is an address where the
/// title has those pages mapped (no title address faulted, nothing was
/// mapped or unmapped; the shortcut this file's header names). Otherwise a
/// read to a plain address has finished, of which [`writing`] was told
/// before it began.
///
/// Upstream's c75fdba does the same for its trackers (its `Writing` marks
/// the pages once more when dropped; page destinations are reported at
/// each address showing them). Here it is counted always and acted on as
/// [`page_writes`] says. Called without the runtime's page-table lock;
/// takes the guards' lock, then, alone, the lock of the ranges kept for
/// the texture pass.
pub fn title_memory_written(at: usize, len: usize, pages: bool) {
    // What is final there ends first (`crate::finals`, `VICTORY_FINALS`).
    crate::finals::written(at, len);
    use std::sync::atomic::Ordering::Relaxed;
    if len == 0 {
        return;
    }
    // The arena uploaded on write: the bytes are in (whatever
    // `VICTORY_PAGE_WRITES` says below, which is of the guards).
    crate::arena::wrote(at, len);
    // Synced memory only the GPU uses is so no more (`crate::recomp_mem`).
    crate::recomp_mem::invalidate(at, len);
    let mode = page_writes();
    let end = at.saturating_add(len);
    if pages {
        WRITTEN[0].fetch_add(1, Relaxed);
        WRITTEN[1].fetch_add(len as u64, Relaxed);
    } else {
        WRITTEN[3].fetch_add(1, Relaxed);
        if mode & 4 == 0 {
            return;
        }
    }
    // No block there guarded: nothing to count or open, and the lock alone
    // is not taken ([`guards_fast`]). A block is noted in `PROTECTED` before
    // its page is looked at to be guarded (as `views_mapped` relies on), so
    // either the bit is seen here or that look comes after the write; the
    // fence keeps the write ahead of the read of the bit. (Guards copy a
    // page after they make it read-only: [`guard`].)
    let unguarded = guards_fast() && {
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        !PROTECTED.any(at / BLOCK, end.div_ceil(BLOCK))
    };
    if !unguarded {
        let g = guards();
        let guarded = g.protected.range(at / BLOCK..end.div_ceil(BLOCK)).count() as u64;
        if pages {
            WRITTEN[2].fetch_add(guarded, Relaxed);
        }
        if mode & 1 != 0 && guarded != 0 {
            open(&g, at, end);
        }
    }
    // A placed texture there changed with no descriptor written.
    crate::descriptor::host::page_written(at, len);
}

/// The runtime mapped a view of the physical bytes `[offset, offset + len)`
/// of `section` (`crate::inplace::title_memory_view`): the view is
/// writable, so the same bytes guarded at another view must be checked
/// again - and are, the pages noted written, which also has the next check
/// guard the new view ([`cover`]).
pub(crate) fn views_mapped(section: usize, offset: u64, len: usize) {
    // What is final there ends first (`crate::finals`, `VICTORY_FINALS`).
    if crate::finals::any() {
        for (at, n) in crate::inplace::all_views_of_section(section, offset, len) {
            crate::finals::remapped(at, n);
        }
    }
    // A block the card owns now shown at a second address, writable there:
    // the title's again before a write through it goes unseen
    // (`crate::gpu_owned`; from RedLightDOWN/VIvidia 0c14ae5eff).
    if crate::gpu_owned::any_owned() {
        for (at, n) in crate::inplace::all_views_of_section(section, offset, len) {
            crate::gpu_owned::demote_range(at, n, "another view mapped");
        }
    }
    if !view_guard() && crate::arena::range().is_none() {
        return;
    }
    let ranges = crate::inplace::views_of_section(section, offset, len);
    // (The arena uploaded on write.)
    arena_views_mapped(&ranges);
    if !view_guard() {
        return;
    }
    // (A block is noted in `PROTECTED` ahead of the look at its page's views
    // that did not find this one yet.)
    if !ranges.iter().any(|&(at, n)| PROTECTED.any(at / BLOCK, (at + n).div_ceil(BLOCK))) {
        return;
    }
    // All of them, once one is guarded: another may have been made clean
    // since that look, relying on those that are opened here. And all
    // together: none may be writable while another is clean (who asks about
    // that one by its bits takes no lock).
    let g = guards();
    let blocks: Vec<usize> =
        ranges.iter().flat_map(|&(at, n)| g.protected.range(at / BLOCK..(at + n).div_ceil(BLOCK)).collect::<Vec<_>>()).collect();
    #[cfg(feature = "diagnostics")]
    ALIASES[2].fetch_add(blocks.len() as u64, std::sync::atomic::Ordering::Relaxed);
    unguard(&g, &blocks);
}

/// The runtime is about to unmap a view of which it maps a part again at
/// once ([`title_memory_unmapping`] of all of it comes next): the title's
/// threads may write through that part before we are told of it
/// ([`views_mapped`]). What is guarded of its pages at other views is opened,
/// and not guarded again before the change is done ([`Remapping`]).
pub fn title_memory_splitting(at: usize, len: usize) {
    // What is final there ends first (`crate::finals`, `VICTORY_FINALS`).
    crate::finals::remapped(at, len);
    let others: Vec<usize> = elsewhere(at, len).into_iter().flat_map(|(_, others)| others).collect();
    if others.is_empty() {
        return;
    }
    let mut g = guards();
    // (The view itself too: the part that stays is read-only until then. And
    // all of them told as written before the first is writable.)
    for &other in &others {
        g.clean.remove(other / BLOCK);
        fine_unknown(other / BLOCK);
        PUBLISHED.clear(other / BLOCK);
    }
    open(&g, at, at.saturating_add(len));
    for other in others {
        open(&g, other, other + BLOCK);
        if CHANGING.get().0 {
            CHANGING.set((true, true));
            g.changing.push((other / BLOCK, other / BLOCK + 1));
        }
    }
}

/// Held shared by a read of title memory in place, and alone by the runtime
/// while it changes what title memory shows.
///
/// The runtime does not change a mapping in one step. To unmap one page of
/// a view it unmaps the whole view and maps what stays again
/// (`xmem.rs` `unmap`), and a view it maps is a reservation until the next
/// call commits it (`map`, then `commit`). For that moment pages the title
/// never gave up are "reserved, never committed", and a thread reading
/// them in place takes an access violation: run 71 in `Layout::detile`,
/// run 74 in the hash before it, both under `Staging::refresh_now`, which
/// had asked whether the texture was all mapped and been told yes. Asking
/// cannot help; not changing the mapping while such a read is under way
/// does.
static MAPPING: std::sync::RwLock<()> = std::sync::RwLock::new(());

/// Whether a read in place that names its range ([`title_memory_reading_range`])
/// waits only for the changes of mapping that touch that range
/// (`VICTORY_REMAP_SPANS=0`: for every change, as before; `VICTORY_AB` can
/// name it).
///
/// [`MAPPING`] is one lock for all of title memory, and while the world
/// streams the runtime holds it most of the time: the GPU's page mappings come
/// many pages to a hold, each page an unmapping and a mapping the kernel takes
/// 0.1 to 3 ms for. Nearly every texture refresh that waited was of a texture
/// whose pages the change did not touch: the title maps the pages of the
/// textures that arrive, and the refreshes are of all the textures the frame
/// draws with.
///
/// What a change unmaps for its moment is known before it begins: the views
/// its pages lie in ([`title_memory_remapping_of`]; a page of a longer view
/// takes the whole view away and brings the rest back). A read of memory
/// outside those views meets no gap, so it goes on beside the change. A
/// change that does not say what it touches counts as touching everything.
///
/// From ProjectLeonida/mandy 8f54f8371 (LEONIDA_REMAP_SPANS; walking and
/// turning at a save, Series X, RTX 4060 Ti: mean 153.3 -> 129.5 ms a frame,
/// median 117.2 -> 103.1, p90 305.1 -> 230.5).
fn remap_spans() -> bool {
    crate::toggled!("VICTORY_REMAP_SPANS")
}

/// What changes of mapping touch and what is read in place beside them
/// ([`remap_spans`]).
struct Spans {
    /// The number of the last change that declared its spans.
    last: u64,
    /// Changes under way or waiting to begin: their number, and the spans
    /// (first byte, past the last) they may unmap for their moment.
    changing: Vec<(u64, Vec<(usize, usize)>)>,
    /// Ranges being read in place by readers that named them.
    reading: Vec<(usize, usize)>,
}

impl Spans {
    /// Whether a change touches `[start, end)`.
    fn changes(&self, start: usize, end: usize) -> bool {
        self.changing.iter().any(|(_, of)| of.iter().any(|&(a, b)| a < end && start < b))
    }

    /// Whether a named read is under way in what change `number` touches.
    fn read(&self, number: u64) -> bool {
        self.changing.iter().find(|(n, _)| *n == number).is_some_and(|(_, of)| {
            self.reading.iter().any(|&(start, end)| of.iter().any(|&(a, b)| a < end && start < b))
        })
    }
}

static SPANS: Mutex<Spans> = Mutex::new(Spans { last: 0, changing: Vec::new(), reading: Vec::new() });

/// A change or a named read ended: who waits for it looks again.
static SPANS_MOVED: Condvar = Condvar::new();

/// `of`, in order and with those that touch joined.
fn joined(of: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut sorted: Vec<(usize, usize)> = of.iter().copied().filter(|&(a, b)| a < b).collect();
    sorted.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(sorted.len());
    for (a, b) in sorted {
        match out.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// A change of mapping is to begin that may unmap `of` for its moment: no
/// named read of them begins from now on, and those under way are waited
/// for. Its number, for [`undeclare`].
fn declare(of: &[(usize, usize)]) -> u64 {
    let mut spans = SPANS.lock().unwrap_or_else(|e| e.into_inner());
    spans.last += 1;
    let number = spans.last;
    spans.changing.push((number, joined(of)));
    while spans.read(number) {
        spans = SPANS_MOVED.wait(spans).unwrap_or_else(|e| e.into_inner());
    }
    number
}

/// Change `number` is done.
fn undeclare(number: u64) {
    let mut spans = SPANS.lock().unwrap_or_else(|e| e.into_inner());
    spans.changing.retain(|(n, _)| *n != number);
    drop(spans);
    SPANS_MOVED.notify_all();
}

/// What the runtime holds while it changes what title memory shows
/// ([`title_memory_remapping`]): the lock, and its number among the changes
/// that declared what they touch ([`SPANS`]).
pub struct Remapping(#[allow(dead_code)] std::sync::RwLockWriteGuard<'static, ()>, u64);

impl Drop for Remapping {
    fn drop(&mut self) {
        // The change is done: what is there now may be guarded.
        if CHANGING.replace((false, false)).1 {
            guards().changing.clear();
        }
        CHANGES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        // What it took away is back: named reads of it may begin (the others
        // when the lock goes, right after this). ProjectLeonida/mandy 8f54f8371.
        undeclare(self.1);
    }
}

/// How often the runtime began or ended a change of what title memory
/// shows: odd while one is under way.
static CHANGES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

thread_local! {
    /// This thread holds [`Remapping`]; and put blocks in
    /// [`Guards::changing`].
    static CHANGING: std::cell::Cell<(bool, bool)> = const { std::cell::Cell::new((false, false)) };
}

/// For [`again_after_change`]: to be asked before what may fail.
pub(crate) fn changes() -> u64 {
    CHANGES.load(std::sync::atomic::Ordering::SeqCst)
}

/// `f` failed to read or write title memory, at some time since [`changes`]
/// said `since`. If the runtime changed a mapping in that time, the pages
/// may have been away for that moment only ([`MAPPING`]): again, when the
/// change is done. Whether `f` did it.
pub(crate) fn again_after_change(since: u64, mut f: impl FnMut() -> bool) -> bool {
    let mut since = since;
    for _ in 0..4 {
        let now = change_done();
        if now == since {
            return false;
        }
        since = now;
        if f() {
            return true;
        }
    }
    false
}

/// Returns when the change of a mapping that is under way, if one is, is
/// over (or has been going on for 2 ms): pages it took away for its moment
/// are back. Another may have begun.
pub(crate) fn change_over() {
    let now = changes();
    if now.is_multiple_of(2) {
        return;
    }
    let started = std::time::Instant::now();
    while changes() == now && started.elapsed().as_millis() < 2 {
        for _ in 0..50 {
            std::hint::spin_loop();
        }
    }
}

/// [`changes`], when no change is under way (or one has been for a second).
fn change_done() -> u64 {
    let mut tries = 0;
    let mut started = None;
    loop {
        let now = changes();
        if now.is_multiple_of(2) {
            return now;
        }
        tries += 1;
        if tries < 100 {
            std::hint::spin_loop();
            continue;
        }
        if started.get_or_insert_with(std::time::Instant::now).elapsed().as_secs() >= 1 {
            return now;
        }
        // SAFETY: gives the processor to another thread.
        unsafe { windows_sys::Win32::System::Threading::Sleep(u32::from(tries > 200)) };
    }
}

/// Faults of title threads that met a change of mapping and went on after
/// it ([`came_back`]).
static MET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A title thread's access to `at` (`write`: a write) faulted. Whether it
/// can be made now: if a change of mapping is under way, after it.
///
/// The console changes one page's mapping and no other's. Here the rest of
/// a view is unmapped and mapped again ([`MAPPING`]), and a title thread that
/// uses a page of it just then, which the title never gave up, faulted
/// ("reserved, never committed", or read-only for the moment between our
/// forgetting a guarded block and its unmapping). It waits here instead.
/// Memory that is not there with no change under way is not waited for.
fn came_back(at: usize, write: bool) -> bool {
    let there = || {
        if !write {
            return readable_view(at);
        }
        // (A refresh may have guarded the page that came back.)
        open_faulted(at).0 != 0 || writable(at)
    };
    let before = changes();
    if there() || again_after_change(before, there) {
        MET.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return true;
    }
    false
}

/// Whether `at` is in a committed page of a view that can be read.
fn readable_view(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, PAGE_READONLY, PAGE_READWRITE, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0
        && info.State == MEM_COMMIT
        && info.Type == MEM_MAPPED
        && matches!(info.Protect, PAGE_READONLY | PAGE_READWRITE)
}

/// Title memory that could not be written with what was to go there (what a
/// shader wrote, a title's copy): counted, and said at the 1st, 2nd, 4th, 8th
/// and so on. A page the title unmapped loses nothing by it; a page that is
/// there does.
pub(crate) fn lost(what: &'static str, at: usize, len: usize) {
    static LOST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = LOST.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        let there = writable(at);
        tracing::warn!(n, what, at = format_args!("{at:#x}"), len, there, "title memory not written");
    }
}


/// The runtime is about to map, unmap or move physical pages of title
/// memory: until what it returns is dropped, no read of title memory in
/// place is under way and none begins ([`title_memory_reading`]). Taken
/// around the whole change, the unmapping and the mapping again.
pub fn title_memory_remapping() -> Remapping {
    // Nothing said of what it touches: everything.
    title_memory_remapping_of(&[(0, usize::MAX)])
}

/// [`title_memory_remapping`], for a change that unmaps nothing outside `of`
/// (first byte, past the last) for its moment: every view that holds a page
/// it changes, whole (a page of a longer view takes the view away and brings
/// the rest back). Reads in place that named a range outside `of` go on
/// beside it ([`title_memory_reading_range`]); all others wait as before.
/// From ProjectLeonida/mandy 8f54f8371.
pub fn title_memory_remapping_of(of: &[(usize, usize)]) -> Remapping {
    // What is final there ends first (`crate::finals`, `VICTORY_FINALS`).
    for &(at, len) in of {
        crate::finals::remapped(at, len);
    }
    // For the title's own threads ([`came_back`]).
    install();
    let met = MET.load(std::sync::atomic::Ordering::Relaxed);
    if met != 0 {
        static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if met >= 2 * SAID.load(std::sync::atomic::Ordering::Relaxed) {
            SAID.store(met, std::sync::atomic::Ordering::Relaxed);
            tracing::info!(met, "accesses of title threads that waited for a change of mapping");
        }
    }
    // The named reads of what it touches end first, and none begins; then
    // the reads that named nothing.
    let number = declare(of);
    let changing = MAPPING.write().unwrap_or_else(|e| e.into_inner());
    CHANGES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    CHANGING.set((true, false));
    Remapping(changing, number)
}

/// What a read of a range of title memory in place holds
/// ([`title_memory_reading_range`]). From ProjectLeonida/mandy 8f54f8371.
pub enum RangeReading {
    /// As [`title_memory_reading`]: no change of mapping at all meanwhile.
    Whole(#[allow(dead_code)] Reading),
    /// The range, noted in [`SPANS`]: no change that touches it meanwhile.
    Range(usize, usize),
}

impl Drop for RangeReading {
    fn drop(&mut self) {
        let RangeReading::Range(start, end) = *self else {
            return;
        };
        let mut spans = SPANS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(at) = spans.reading.iter().position(|&r| r == (start, end)) {
            spans.reading.swap_remove(at);
        }
        let waited_for = !spans.changing.is_empty();
        drop(spans);
        if waited_for {
            SPANS_MOVED.notify_all();
        }
    }
}

/// For reading `[at, at + len)` of title memory in place: until what it
/// returns is dropped, the runtime changes no mapping that touches the range,
/// so memory found mapped there stays mapped. A change elsewhere goes on
/// beside the read ([`remap_spans`]; without it this is
/// [`title_memory_reading`]). Not to be taken by a thread that holds another
/// of these or a [`Reading`], nor held across anything that maps title memory.
/// From ProjectLeonida/mandy 8f54f8371.
pub fn title_memory_reading_range(at: usize, len: usize) -> RangeReading {
    if !remap_spans() {
        return RangeReading::Whole(title_memory_reading());
    }
    let (start, end) = (at, at.saturating_add(len.max(1)));
    let mut spans = SPANS.lock().unwrap_or_else(|e| e.into_inner());
    while spans.changes(start, end) {
        spans = SPANS_MOVED.wait(spans).unwrap_or_else(|e| e.into_inner());
    }
    spans.reading.push((start, end));
    RangeReading::Range(start, end)
}

/// What a read of title memory in place holds ([`title_memory_reading`]).
pub struct Reading(#[allow(dead_code)] std::sync::RwLockReadGuard<'static, ()>);

/// For reading title memory in place: until what it returns is dropped,
/// the runtime changes no mapping, so memory found mapped stays mapped.
/// Not to be taken twice by one thread, nor held across anything that
/// maps title memory.
pub fn title_memory_reading() -> Reading {
    Reading(MAPPING.read().unwrap_or_else(|e| e.into_inner()))
}

/// [`title_memory_reading`] if it can be had at once: `None` while the
/// runtime changes a mapping (or waits to), for a caller that has another
/// way to read and would rather not wait.
pub fn title_memory_reading_now() -> Option<Reading> {
    match MAPPING.try_read() {
        Ok(guard) => Some(Reading(guard)),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(Reading(e.into_inner())),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

/// Whether the kernel's askings go by sealed regions (`VICTORY_ASK_SEAL=1`),
/// whose protection changes would undo a block the card owns
/// ([`crate::gpu_owned`]).
pub(crate) fn sealing() -> bool {
    seal::on()
}

/// Whether our guards hold block `block` read-only ([`PROTECTED`]).
pub(crate) fn is_protected_block(block: usize) -> bool {
    PROTECTED.any(block, block + 1)
}

/// Whether block `block` is known clean by its bit ([`PUBLISHED`]): guarded
/// read-only, with nothing written since the guard.
pub(crate) fn is_published_block(block: usize) -> bool {
    PUBLISHED.any(block, block + 1)
}

/// Whether the journal holds a write of block `block` (a 64 KiB page) noted
/// after asking `since` (our landings are such notes too). Nothing asked.
pub(crate) fn journal_written_after(block: usize, since: u64) -> bool {
    let j = journal();
    let held = j.notes.hold(shards_of(block, block + 1), false);
    held.range(block, block + 1).iter().any(|&(_, at)| at > since)
}

/// Whether block `block` of write-watched memory was written after asking
/// `since`: the kernel asked now (what it says is noted in the journal, as
/// any asking's), then the journal. `None` if the kernel cannot say (memory
/// not write-watched). For [`crate::gpu_owned`], after the block's
/// protection changed: from VIvidia's Dekker check (RedLightDOWN/VIvidia
/// 0c14ae5eff).
pub(crate) fn block_written_since(block: usize, since: u64) -> Option<bool> {
    let _who = crate::host::clock::Who::of(crate::host::clock::who::GPU_OWNED);
    let _range = Asking::hold(block, block + 1);
    let pages = kernel_written(block, block + 1)?;
    if !pages.is_empty() {
        note_shared(&pages);
        return Some(true);
    }
    Some(journal_written_after(block, since))
}

/// Bytes the card held went into title memory at `spans` (address, bytes),
/// [`crate::gpu_owned`] pulling a block back: noted as a landing beside the
/// guards, so that the copies take them again.
pub(crate) fn told(spans: &[(usize, usize)]) {
    // What is final there ends first (`crate::finals`, `VICTORY_FINALS`).
    for &(at, len) in spans {
        crate::finals::written(at, len);
    }
    let mut pages = Vec::new();
    for &(at, len) in spans.iter().filter(|s| s.1 > 0) {
        pages.extend(at / KERNEL_PAGE..=(at + len - 1) / KERNEL_PAGE);
    }
    if !pages.is_empty() {
        landed_beside(&pages, spans);
    }
}

/// The runtime mapped title memory `[at, at + len)`: what it shows is new,
/// so it is no longer guarded (nor known unmapped), and read-write.
///
/// The view is there before we are told of it, and a copy's refresh on
/// another thread may have guarded its blocks in between (it finds blocks
/// it knew absent committed, and holds [`GUARDS`], which we wait for).
/// Forgetting such a block and leaving it read-only would make the title's
/// next write to it an access violation nobody takes (`on_write` finds it
/// neither guarded nor writable) and a kernel read into it fail, so the
/// write access is given back.
pub fn title_memory_remapped(at: usize, len: usize) {
    // What is final there ends first (`crate::finals`, `VICTORY_FINALS`).
    crate::finals::remapped(at, len);
    crate::gpu_owned::forget_range(at, len);
    crate::recomp_mem::invalidate(at, len);
    crate::texback::remapped(at, len);
    // (`VICTORY_STREAM_BOUND`: a texture whose memory was mapped anew ends no
    // stream. From readmet3xt-lab/foxhound 9210cdf2f8.)
    crate::texture::live_freed(at, len);
    open(&mut title_memory_changed(at, len), at, at.saturating_add(len));
    // The arena uploaded on write: all that it shows now is new
    // (`crate::arena`).
    crate::arena::wrote(at, len);
}

/// The runtime is about to unmap title memory `[at, at + len)`: it is
/// nothing of ours any more. Its protection goes with it. Until the change
/// is done ([`Remapping`]) no refresh guards what is there: one that did
/// before the unmapping would leave the address guarded, clean and known by
/// its bits ([`PUBLISHED`]) with no view behind it.
pub fn title_memory_unmapping(at: usize, len: usize) {
    // What is final there ends first (`crate::finals`, `VICTORY_FINALS`).
    crate::finals::remapped(at, len);
    // (`VICTORY_COMMITTED_CACHE`: inside the change of mapping, which no
    // look that keeps anything overlaps.)
    crate::known_committed::forget(at, len, true);
    crate::gpu_owned::forget_range(at, len);
    crate::recomp_mem::invalidate(at, len);
    crate::texback::remapped(at, len);
    crate::texture::live_freed(at, len);
    forget_views(at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    let mut g = title_memory_changed(at, len);
    if CHANGING.get().0 && len != 0 {
        CHANGING.set((true, true));
        let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
        match g.changing.last_mut() {
            Some(before) if before.1 == first => before.1 = last,
            _ => g.changing.push((first, last)),
        }
    }
    let blocks: Vec<usize> = g.protected.range(at / BLOCK..at.saturating_add(len).div_ceil(BLOCK)).collect();
    fine_forget(blocks.iter().copied());
    for block in blocks {
        g.protected.remove(block);
        g.clean.remove(block);
        PUBLISHED.clear(block);
        PROTECTED.clear(block);
    }
}

/// The title's free or decommit of `[at, at + len)` ([`title_memory_freed`])
/// is done: what a look found there meanwhile is forgotten too
/// (`VICTORY_COMMITTED_CACHE`).
pub fn title_memory_freed_after(at: usize, len: usize) {
    // What is final there ends first (`crate::finals`, `VICTORY_FINALS`).
    crate::finals::remapped(at, len);
    crate::known_committed::forget(at, len, len == 0);
}

/// The title is about to free or decommit memory of its own,
/// `[at, at + len)`, or with no length the whole allocation at `at`: what
/// was noted of its blocks (guarded, clean, absent) would be taken for true
/// of the next memory at the address.
pub fn title_memory_freed(at: usize, len: usize) {
    // What is final there ends first (`crate::finals`, `VICTORY_FINALS`).
    crate::finals::remapped(at, len);
    // (Known to be there no more before it goes, `VICTORY_COMMITTED_CACHE`;
    // no length: the whole reservation, released.)
    crate::known_committed::forget(at, len, len == 0);
    // (Opened and sealed no more, `VICTORY_ASK_SEAL`: the address may be
    // other memory's the moment it is free.)
    seal::freed(at, len);
    // (`VICTORY_RECOMP_READBACK`: the title's allocations there go with it.)
    if crate::recomp_mem::mode() != 0 {
        let n = if len != 0 { len } else { allocation_end(at, at).saturating_sub(at) };
        crate::recomp_mem::invalidate(at, n);
        crate::recomp_mem::gone(at, n);
    }
    if crate::gpu_owned::enabled() {
        let n = if len != 0 { len } else { allocation_end(at, at).saturating_sub(at) };
        crate::gpu_owned::forget_range(at, n);
    }
    crate::wc::freed(at, len);
    crate::shadow::protection_freed(at, len);
    // (The arena uploaded on write, if this was it: back to the guards.)
    crate::arena::freed(at, len);
    crate::alias_pool::freed(at, len);
    // (`VICTORY_STREAM_BOUND`: textures whose memory went end no stream; a
    // whole allocation, no length, to the end found before it goes. From
    // readmet3xt-lab/foxhound 9210cdf2f8, ee4c7142dd.)
    if crate::shadow::stream_bound() {
        let n = if len != 0 { len } else { allocation_end(at, at).saturating_sub(at) };
        crate::texture::live_freed(at, n);
    }
    if len != 0 {
        forget_views(at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    } else if VIEWS.any(at / BLOCK, at / BLOCK + 1) {
        forget_views(at / BLOCK, allocation_end(at, at).div_ceil(BLOCK).max(at / BLOCK + 1));
    }
    let ro_len = if len != 0 {
        len
    } else if crate::shadow::has_gpu_readonly_from(at) {
        allocation_end(at, at).saturating_sub(at)
    } else {
        0
    };
    crate::shadow::gpu_readonly_freed(at, ro_len);
    let mut g = guards();
    holes_kept::told();
    let first = at / BLOCK;
    let noted = [g.protected.range(first..).next(), g.absent.range(first..).next(), g.foreign.range(first..).next().copied()];
    let Some(noted) = noted.into_iter().flatten().min() else {
        return;
    };
    let end = if len != 0 {
        at.saturating_add(len).div_ceil(BLOCK)
    } else {
        allocation_end(at, noted * BLOCK).div_ceil(BLOCK)
    };
    if noted >= end {
        return;
    }
    let absent: Vec<usize> = g.absent.range(first..end).collect();
    for block in absent {
        if g.forget_hole(block) {
            PUBLISHED.clear(block);
        }
    }
    let foreign: Vec<usize> = g.foreign.range(first..end).copied().collect();
    for block in foreign {
        g.foreign.remove(&block);
    }
    // (Memory that is still a view is not freed by that call, which fails:
    // it must not stay read-only.)
    open(&g, at, end * BLOCK);
}

/// `[at, at + len)` (`len` 0: the whole allocation at `at`) is about to be
/// opened as a heap of the card's, while which no protection there may
/// change: no longer sealed, nor sealed again (`VICTORY_ASK_SEAL`).
pub(crate) fn seal_exclude(at: usize, len: usize) {
    seal::freed(at, len);
}

/// The end of the allocation at `at`, if `inside` lies in it; else `at`.
fn allocation_end(at: usize, inside: usize) -> usize {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    let ask = |address: usize| {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(address as *const _, &mut info, size_of_val(&info)) };
        (n != 0 && info.AllocationBase as usize == at)
            .then(|| (info.BaseAddress as usize).saturating_add(info.RegionSize))
    };
    let mut end = at;
    let mut next = ask(inside.max(at));
    while let Some(to) = next {
        end = to;
        next = ask(to);
    }
    end
}

/// What is known of `[first, last)` as view memory ([`VIEWS`]) is forgotten.
fn forget_views(first: usize, last: usize) {
    if !VIEWS.any(first, last) {
        return;
    }
    let set: Vec<usize> = VIEWS.set_in(first, last).collect();
    for block in set {
        VIEWS.clear(block);
    }
}

/// Tells what keeps track of what title memory shows; the guards, with no
/// block of the range known unmapped.
fn title_memory_changed(at: usize, len: usize) -> std::sync::RwLockWriteGuard<'static, Guards> {
    // A placed texture there arrives, goes or changes with no descriptor
    // written.
    crate::descriptor::host::remapped(at, len);
    // The views the runtime told us of there are no longer what it shows.
    crate::inplace::views_gone(at, len);
    // And nothing stays in place over it.
    crate::inplace::title_memory_freeing(at, len);
    let mut g = guards();
    holes_kept::told();
    let range = at / BLOCK..at.saturating_add(len).div_ceil(BLOCK);
    hot_forget(range.start, range.end);
    keep_forget(range.start, range.end);
    let absent: Vec<usize> = g.absent.range(range.clone()).collect();
    for block in absent {
        if g.forget_hole(block) {
            PUBLISHED.clear(block);
        }
    }
    let foreign: Vec<usize> = g.foreign.range(range.clone()).copied().collect();
    for block in foreign {
        g.foreign.remove(&block);
    }
    let aliased: Vec<usize> = g.aliased.range(range).collect();
    for block in aliased {
        g.aliased.remove(block);
    }
    g
}

/// What the handler of [`install`] took since the start, in every build
/// (read by `crate::wset::breakdown_line`, `VICTORY_FAULT_COUNT=2`): faults
/// it looked at, guarded blocks a write opened, title writes stored for
/// later (`crate::titlewrite`), faults of our own copies that failed them,
/// guard pages set again.
static HANDLER: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// [`HANDLER`]'s counts.
pub(crate) fn handler_counts() -> [u64; 5] {
    [0, 1, 2, 3, 4].map(|i| HANDLER[i].load(std::sync::atomic::Ordering::Relaxed))
}

fn handled(what: usize) {
    HANDLER[what].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Registers the handler that takes writes to guarded blocks, once, ahead
/// of the crash reporter's.
pub(crate) fn install() {
    use windows_sys::Win32::Foundation::{
        EXCEPTION_ACCESS_VIOLATION, NTSTATUS, STATUS_GUARD_PAGE_VIOLATION,
    };
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };
    // (`VICTORY_FAULT_CLOCK=1`: the handler's time for write faults on
    // guarded blocks, by whose they are, `faults::line`.)
    unsafe extern "system" fn on_write(info: *mut EXCEPTION_POINTERS) -> i32 {
        if !faults::on() {
            // SAFETY: as the system passes it.
            return unsafe { on_write_looked(info) };
        }
        let entered = std::time::Instant::now();
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        let guarded = r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            && r.NumberParameters >= 2
            && r.ExceptionInformation[0] == 1
            && PROTECTED.any(r.ExceptionInformation[1] / BLOCK, r.ExceptionInformation[1] / BLOCK + 1);
        let ours = guarded && crate::safecopy::failing_exit(r.ExceptionAddress as usize).is_some();
        // SAFETY: as the system passes it.
        let answer = unsafe { on_write_looked(info) };
        if guarded {
            let ns = entered.elapsed().as_nanos() as u64;
            faults::add(if ours { faults::OURS } else { faults::TITLE }, 1);
            faults::add(if ours { faults::OURS_NS } else { faults::TITLE_NS }, ns);
            faults::most(ns);
        }
        answer
    }
    unsafe extern "system" fn on_write_looked(info: *mut EXCEPTION_POINTERS) -> i32 {
        let _fault = crate::timeline::span("a fault looked at");
        let entered = std::time::Instant::now();
        handled(0);
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        const READ: usize = 0;
        const WRITE: usize = 1;
        // A block the card owns (`VICTORY_GPU_RESIDENT=1`), touched by
        // anyone, ours (a copy that would fail) or the title's: pulled back
        // from the card, the title's again, and the access made again.
        // From RedLightDOWN/VIvidia 0c14ae5eff.
        if r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            && r.NumberParameters >= 2
            && (r.ExceptionInformation[0] == READ || r.ExceptionInformation[0] == WRITE)
            && crate::gpu_owned::any_owned()
            && crate::gpu_owned::handle_fault(r.ExceptionInformation[1], r.ExceptionInformation[0] == WRITE, r.ExceptionAddress as usize)
        {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        // A fault of our own copies (`crate::safecopy`): whatever it is, if
        // it is not a block we guard, the copy fails and goes on from there.
        let ours = crate::safecopy::failing_exit(r.ExceptionAddress as usize);
        // SAFETY: as above.
        let context = unsafe { (*info).ContextRecord };
        let fail = move |exit: usize| {
            handled(3);
            // (By routine and kind, with the time taken: `crate::wset::breakdown_line`.)
            let write = r.NumberParameters >= 2 && r.ExceptionInformation[0] == WRITE;
            crate::safecopy::note_failed(exit, r.ExceptionCode, write, entered.elapsed().as_nanos() as u64);
            // SAFETY: the context the system passes, to go on from.
            unsafe { (*context).Rip = exit as u64 };
            EXCEPTION_CONTINUE_EXECUTION
        };
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            || r.NumberParameters < 2
            || r.ExceptionInformation[0] != WRITE
        {
            return match ours {
                Some(exit) => {
                    // A guard page of title memory fails the copy as the kernel's read would: the
                    // fault cleared its guard flag, so it is set again (or counted, if it cannot be).
                    if r.ExceptionCode == STATUS_GUARD_PAGE_VIOLATION {
                        handled(4);
                        rearm_guard((r.NumberParameters >= 2).then(|| r.ExceptionInformation[1]));
                    }
                    fail(exit)
                }
                None if r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION as NTSTATUS
                    && r.NumberParameters >= 2
                    && r.ExceptionInformation[0] == READ
                    && came_back(r.ExceptionInformation[1], false) =>
                {
                    EXCEPTION_CONTINUE_EXECUTION
                }
                None => EXCEPTION_CONTINUE_SEARCH,
            };
        }
        let at = r.ExceptionInformation[1];
        // A write into guarded memory: synced memory only the GPU uses in
        // its block is so no more (the block may be left open after it,
        // `crate::recomp_mem`).
        crate::recomp_mem::invalidate(at / BLOCK * BLOCK, BLOCK);
        // Cold title memory we sealed (`VICTORY_ASK_SEAL`): opened, and the
        // write made again (ours or the title's alike).
        if seal::on_write(at) {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        let block = at / BLOCK;
        // The arena uploaded on write: due until guarded again, whichever
        // way this fault goes on. Before anything makes it writable.
        arena_faulted(block);
        if ours.is_none()
            && PROTECTED.any(block, block + 1)
            // SAFETY: the context the system passes, to go on from.
            && crate::titlewrite::store(unsafe { &mut *context }, at)
        {
            handled(2);
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        // Another thread may have opened the block since this one faulted
        // (then nothing waits for the lock), and a copy may have guarded it
        // again since that (then it is ours again, not read-only for some
        // other reason).
        for _ in 0..3 {
            if !PROTECTED.any(block, block + 1) && writable(at) {
                #[cfg(feature = "diagnostics")]
                crate::faultbook::note(crate::faultbook::What::Open, block, 0, 0);
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            #[cfg(feature = "diagnostics")]
            let began = std::time::Instant::now();
            // (Let go again before the next look: the runtime wants the
            // guards to end a change.)
            // (With `VICTORY_GUARD_FINE=1` a title's write opens the 4 KiB it
            // hit; our own copies open the block whole.)
            let (opened, _waited) = match (ours.is_none() && guard_fine()).then(|| open_fine(at)).flatten() {
                Some(done) => done,
                None => open_faulted(at),
            };
            #[cfg(feature = "diagnostics")]
            let waited = _waited;
            if opened != 0 {
                handled(1);
                // Renderer port #2's fallback says who wrote a block of the heap.
                crate::port_descriptors::faulted(at, r.ExceptionAddress as usize);
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GuardFaults, 1);
                    let ns = waited.as_nanos().min(u128::from(u32::MAX)) as usize;
                    let held = began.elapsed().saturating_sub(waited).as_nanos() as u64;
                    crate::faultbook::note(crate::faultbook::What::Fault, block, opened << 32 | ns, held);
                    crate::faultbook::note(crate::faultbook::What::Site, r.ExceptionAddress as usize, block, 0);
                }
                return EXCEPTION_CONTINUE_EXECUTION;
            }
        }
        if writable(at) {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        match ours {
            Some(exit) => fail(exit),
            None if came_back(at, true) => EXCEPTION_CONTINUE_EXECUTION,
            None => EXCEPTION_CONTINUE_SEARCH,
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // (`VICTORY_GUARD_SPIN` read and said here, not first in the handler.)
    guard_spin_us();
    // SAFETY: the handler only touches our guard state and protections.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_write));
    });
}

/// Sets the guard flag again on the page holding `at` (the address the fault
/// reported, if it did), with the protection the page has now: the fault
/// cleared the flag. False, and counted by [`not_rearmed`], if the address is
/// not known, the page is not committed any more, or its protection cannot be
/// set.
fn rearm_guard(at: Option<usize>) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, VirtualProtect, VirtualQuery,
    };
    let done = at.is_some_and(|at| {
        let page = at / KERNEL_PAGE * KERNEL_PAGE;
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let mut old = 0;
        // SAFETY: valid out pointers of the right size; the protection change is of one page, and
        // only if that page is committed.
        unsafe {
            VirtualQuery(page as *const _, &mut info, size_of_val(&info)) != 0
                && info.State == MEM_COMMIT
                && VirtualProtect(page as *const _, KERNEL_PAGE, info.Protect | PAGE_GUARD, &mut old) != 0
        }
    });
    if !done {
        not_rearmed(at);
    }
    done
}

/// Guard pages that a copy stopped at and that could not be guarded again.
static NOT_REARMED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Counts a guard page that could not be guarded again; the first is said
/// (the title may then not grow its stack, or catch that guard, at the page).
fn not_rearmed(at: Option<usize>) {
    if NOT_REARMED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
        tracing::warn!(
            at = format_args!("{:#x}", at.unwrap_or(0)),
            "guard not re-armed: a copy of title memory took a guard page and it could not be set again (0: no address)"
        );
    }
}

/// Whether `at` is committed read-write memory now.
fn writable(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE
}

#[cfg(test)]
mod parts_tests {
    use super::*;

    #[test]
    fn ranges_asked_ahead_hold_what_lies_in_one_of_them() {
        let all = [(10, 20), (12, 14), (30, 40), (15, 35), (50, 51)];
        let mut ahead = Ahead::new();
        ahead.set(all.to_vec());
        for first in 0..60 {
            for last in first + 1..62 {
                let slow = all.iter().any(|&(a, b)| a <= first && last <= b);
                assert_eq!(ahead.holds(first, last), slow, "{first}..{last}");
            }
        }
        assert!(!Ahead::new().holds(0, 1));
        assert_eq!(ahead.take().len(), all.len());
        assert!(ahead.ranges.is_empty() && !ahead.holds(10, 11));
    }

    #[test]
    fn part_runs_cover_exactly_the_written_parts() {
        for mask in 0..=u16::MAX {
            let mut reconstructed = 0u16;
            let mut previous_end = None;
            for (first, end) in part_runs(mask) {
                assert!(first < end && end <= PARTS);
                assert!(previous_end.is_none_or(|previous| previous < first));
                for part in first..end {
                    reconstructed |= 1 << part;
                }
                previous_end = Some(end);
            }
            assert_eq!(reconstructed, mask);
        }
    }

    #[test]
    fn the_parts_of_a_page_written_since_it_was_taken() {
        let mut j = Shard::new();
        assert_eq!(j.parts_since(7, 0), WHOLE);
        assert_eq!(j.note(7, WHOLE, 3), 0);
        // Parts 0 and 5 at 4, part 5 again at 6: at 2 the whole page is due.
        assert_eq!(j.note(7, 0b10_0001, 4), 3);
        assert_eq!(j.note(7, 0b10_0000, 6), 4);
        assert_eq!(j.parts_since(7, 2), WHOLE);
        assert_eq!(j.parts_since(7, 3), 0b10_0001);
        assert_eq!(j.parts_since(7, 4), 0b10_0000);
        assert_eq!(j.parts_since(7, 5), 0b10_0000);
        assert_eq!(j.parts_since(7, 6), 0);
        // Written whole: all of it, whoever took it before.
        assert_eq!(j.note(7, WHOLE, 8), 6);
        assert_eq!(j.parts_since(7, 7), WHOLE);
        // A page never written before: what was not named was never written.
        assert_eq!(j.note(9, 0b100, 9), 0);
        assert_eq!(j.parts_since(9, 5), 0b100);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// [`unheld_pieces`]: the pages of a range none of the held ranges
    /// (in any order, overlapping) cover, in order.
    #[test]
    fn the_pieces_not_held_are_found() {
        let mut held = Ahead::new();
        held.set(vec![(10, 20), (12, 15), (30, 40), (35, 50)]);
        let pieces = |first, last| {
            let mut out = Vec::new();
            unheld_pieces(&held, first, last, &mut out);
            out
        };
        assert_eq!(pieces(0, 5), vec![(0, 5)]);
        assert_eq!(pieces(10, 20), vec![]);
        assert_eq!(pieces(12, 14), vec![]);
        assert_eq!(pieces(5, 25), vec![(5, 10), (20, 25)]);
        assert_eq!(pieces(18, 60), vec![(20, 30), (50, 60)]);
        assert_eq!(pieces(45, 55), vec![(50, 55)]);
        assert_eq!(exact_pieces(&held, &[(5 * PAGE, 12 * PAGE)], &[(11 * PAGE, 13 * PAGE + 1)]), vec![(5, 10), (11, 14)]);
    }
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    #[test]
    fn written_pages_are_reported_to_every_asker() {
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(p, 0);
        let (start, end) = (p, p + 4 * PAGE);
        // The journal may hold pages of another test's memory that was here.
        let (none, before) = writes(start, end, false).expect("watched");
        assert!(before.iter().all(|&(_, w)| w < none), "{before:?}");
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE + 8) as *mut u8).write(1) };
        let (now, after) = writes(start, end, false).expect("watched");
        let new = |w: Vec<(usize, u64)>| w.into_iter().filter(|w| w.1 > none).collect::<Vec<_>>();
        assert_eq!(new(after), [(p / PAGE + 1, now)]);
        // Another asker after the kernel's bit was cleared still sees it.
        let (later, again) = writes(p + PAGE, p + 2 * PAGE, false).expect("watched");
        assert!(later > now);
        assert_eq!(new(again), [(p / PAGE + 1, now)]);
        // From trustno1-coder/VIctory-NVIDIA 06ff01a67.
        assert_eq!(writes_since(start, end, false, none).map(|(_, changed)| changed), Some(true));
        assert_eq!(writes_since(start, end, false, now).map(|(_, changed)| changed), Some(false));
        assert_eq!(writes_since(start, p + PAGE, false, none).map(|(_, changed)| changed), Some(false));
        // The summary can be the first observer too, without losing writes
        // that a later list of individual pages still needs.
        // SAFETY: committed pages of ours.
        unsafe { ((p + 2 * PAGE + 8) as *mut u8).write(2) };
        let (summary, changed) = writes_since(start, end, false, later).expect("watched");
        assert!(changed);
        let (_, after_summary) = writes(start, end, false).expect("watched");
        assert_eq!(after_summary.into_iter().filter(|&(_, w)| w > later).collect::<Vec<_>>(), [(p / PAGE + 2, summary)]);
        let mut plain = vec![0u8; PAGE];
        assert!(
            writes(
                plain.as_mut_ptr() as usize,
                plain.as_ptr() as usize + PAGE,
                true
            )
            .is_none()
        );
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// A kernel read into a guarded view block fails; opened first, it
    /// lands and the block counts as written.
    #[test]
    fn kernel_reads_into_guarded_blocks_after_opening() {
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK).Value as usize
        };
        assert_ne!(view, 0);
        assert!(guard(view, view + 2 * BLOCK).is_some()); // now read-only
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        // `ReadFile` inside: the kernel writes the view.
        let read = |file: &mut std::fs::File| {
            file.rewind().unwrap();
            // SAFETY: 13 bytes of our view, nothing else refers to them.
            let into = unsafe { std::slice::from_raw_parts_mut((view + 100) as *mut u8, 13) };
            file.read(into).is_ok_and(|n| n == 13)
        };
        assert!(
            !read(&mut file),
            "the kernel does not fault into our handler"
        );
        writing(view + 100, 13);
        assert!(read(&mut file));
        // SAFETY: the bytes just read.
        let landed = unsafe { std::slice::from_raw_parts((view + 100) as *const u8, 13) };
        assert_eq!(landed, b"from the disk");
        assert_eq!(
            guard(view, view + 2 * BLOCK),
            Some((view / PAGE..view / PAGE + 1).collect())
        );
        // Before the view goes, as the runtime does: the address may be
        // another test's the moment it is free.
        title_memory_unmapping(view, 2 * BLOCK);
        // SAFETY: our view.
        unsafe {
            UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                },
            )
        };
    }

    /// A placeholder of `blocks` blocks, each its own.
    fn placeholder(blocks: usize) -> usize {
        use windows_sys::Win32::System::Memory::{
            MEM_PRESERVE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder, split.
        unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                blocks * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            for block in 0..blocks - 1 {
                assert_ne!(
                    VirtualFree((p + block * BLOCK) as *mut _, BLOCK, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER),
                    0
                );
            }
            p
        }
    }

    /// Private memory of `protect` in place of the placeholder of one block.
    fn private_at(at: usize, protect: u32) {
        use windows_sys::Win32::System::Memory::{MEM_REPLACE_PLACEHOLDER, VirtualAlloc2};
        // SAFETY: our placeholder.
        let got = unsafe {
            VirtualAlloc2(
                windows_sys::Win32::System::Threading::GetCurrentProcess(),
                at as *const _,
                BLOCK,
                MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER,
                protect,
                std::ptr::null_mut(),
                0,
            )
        };
        assert_eq!(got as usize, at);
    }

    fn protection(at: usize) -> u32 {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
        // SAFETY: plain data the query fills in.
        unsafe {
            let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            VirtualQuery(at as *const _, &mut info, size_of_val(&info));
            info.Protect
        }
    }

    /// A refresh between the opening of a kernel read's destination and the
    /// read itself leaves it open: the read lands, and is seen.
    #[test]
    fn a_refresh_leaves_open_what_the_kernel_is_writing() {
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile};
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK)
        };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        let pages = |block: usize| at / PAGE + block..at / PAGE + block + 1;
        assert!(writes(at, at + 2 * BLOCK, true).is_some());
        assert!(published(at, at + 2 * BLOCK) || !light());
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        file.rewind().unwrap();
        let writing = kernel_writing(at + 100, 13);
        // The refresh: the block being written is new to it every time, and
        // stays open; the other is as it was.
        for _ in 0..2 {
            assert_eq!(guard(at, at + 2 * BLOCK), Some(pages(0).collect()));
            let (now, found) = writes(at, at + BLOCK, true).expect("a view");
            assert!(found.contains(&(at / PAGE, now)));
            assert!(writable(at) && !writable(at + BLOCK));
            assert!(!published(at, at + BLOCK));
        }
        // SAFETY: 13 bytes of our view, nothing else refers to them.
        let into = unsafe { std::slice::from_raw_parts_mut((at + 100) as *mut u8, 13) };
        assert_eq!(file.read(into).expect("the kernel's write lands"), 13);
        assert_eq!(into, b"from the disk");
        drop(writing);
        // Seen by the next refresh, and guarded again.
        assert_eq!(guard(at, at + 2 * BLOCK), Some(pages(0).collect()));
        assert!(!writable(at));
        assert_eq!(guard(at, at + 2 * BLOCK), Some(Vec::new()));
        title_memory_unmapping(at, 2 * BLOCK);
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(view) };
    }

    /// A hole the kernel is to write is no known hole meanwhile, nor is one
    /// the runtime has begun to change; after that it is again.
    #[test]
    fn what_is_left_alone_is_no_known_hole() {
        let p = placeholder(3);
        let known = |block: usize| published(p + block * BLOCK, p + (block + 1) * BLOCK);
        let ask = || writes(p, p + 3 * BLOCK, true).expect("as a view");
        ask();
        let holes = known_holes();
        assert!((0..3).all(known) == holes);
        let writing = kernel_writing(p + BLOCK + 5, 100);
        for _ in 0..2 {
            assert!(known(0) == holes && !known(1) && known(2) == holes);
            let (now, written) = ask();
            assert!(written.contains(&(p / PAGE + 1, now)));
            assert!(written.iter().all(|w| w.0 == p / PAGE + 1 || w.1 < now));
        }
        assert!(!guards().held.contains(p / BLOCK + 1));
        drop(writing);
        ask();
        assert!((0..3).all(known) == holes);
        {
            let _changing = title_memory_remapping();
            title_memory_unmapping(p, BLOCK);
            ask();
            assert!(!known(0) && !guards().held.contains(p / BLOCK));
        }
        ask();
        assert!((0..3).all(known) == holes);
        title_memory_freed(p, BLOCK);
        assert!(!known(0) && !guards().held.contains(p / BLOCK));
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our placeholders.
        unsafe {
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
        }
    }

    /// A refresh during a change of mapping guards nothing the runtime has
    /// begun to unmap: no note of it stays behind.
    #[test]
    fn nothing_is_guarded_between_our_forgetting_it_and_its_unmapping() {
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile};
        // SAFETY: a pagefile section of a block, mapped read-write.
        let view = unsafe {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, BLOCK as u32, std::ptr::null());
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, BLOCK)
        };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        assert!(writes(at, at + BLOCK, true).is_some());
        let changing = title_memory_remapping();
        title_memory_unmapping(at, BLOCK);
        assert!(writes(at, at + BLOCK, true).is_some());
        {
            let g = guards();
            assert!(!g.protected.contains(at / BLOCK) && !g.clean.contains(at / BLOCK));
        }
        assert!(!published(at, at + BLOCK));
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(view) };
        drop(changing);
        assert!(!guards().left_alone(at / BLOCK));
    }

    /// Memory at an address where blocks were guarded or absent is not
    /// taken for them: code stays code, private memory is not guarded.
    #[test]
    fn other_memory_at_a_guarded_address_keeps_its_protection() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER, MapViewOfFile3, PAGE_EXECUTE_READ,
            PAGE_EXECUTE_READWRITE, UnmapViewOfFile2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let p = placeholder(3);
        // SAFETY: a section's block in place of the first placeholder.
        let view = unsafe {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, BLOCK as u32, std::ptr::null());
            assert!(!section.is_null());
            MapViewOfFile3(
                section,
                GetCurrentProcess(),
                p as *const _,
                0,
                BLOCK,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        };
        assert_eq!(view.Value as usize, p);
        // One block guarded, two absent.
        assert_eq!(guard(p, p + 3 * BLOCK).map(|w| w.len()), Some(3));
        // Not told of what comes: the view goes, code is there; and private
        // memory in the holes.
        // SAFETY: our view.
        assert_ne!(unsafe { UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER) }, 0);
        private_at(p, PAGE_EXECUTE_READ);
        private_at(p + BLOCK, PAGE_READWRITE);
        private_at(p + 2 * BLOCK, PAGE_EXECUTE_READWRITE);
        // (The runtime's allocations it tells of, or the holes stay known.)
        title_memory_allocated(p + BLOCK, 2 * BLOCK);
        let as_made = || {
            assert_eq!(protection(p), PAGE_EXECUTE_READ);
            assert_eq!(protection(p + BLOCK), PAGE_READWRITE);
            assert_eq!(protection(p + 2 * BLOCK), PAGE_EXECUTE_READWRITE);
        };
        let holes = [p / PAGE + 1, p / PAGE + 2];
        for _ in 0..2 {
            let written = guard(p, p + 3 * BLOCK).expect("as a view");
            assert!(holes.iter().all(|page| written.contains(page)), "copied every time");
            as_made();
            let g = guards();
            assert!(holes.iter().all(|&block| !g.held.contains(block) && !g.absent.contains(block)));
        }
        writing(p, BLOCK);
        as_made();
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our allocations.
        unsafe {
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
        }
    }

    /// Memory the title frees leaves no note of its blocks, whether it names
    /// its length or the allocation.
    #[test]
    fn freed_memory_leaves_no_notes() {
        let p = placeholder(3);
        let noted = |block: usize| {
            let g = guards();
            let block = p / BLOCK + block;
            g.protected.contains(block) || g.clean.contains(block) || g.absent.contains(block)
        };
        assert!(guard(p, p + 3 * BLOCK).is_some());
        assert!(noted(0) && noted(1) && noted(2));
        // The middle allocation.
        title_memory_freed(p + BLOCK, 0);
        assert!(noted(0) && !noted(1) && noted(2));
        title_memory_freed(p, BLOCK);
        assert!(!noted(0) && noted(2));
        // Nothing noted there: nothing to do, and nothing beside it.
        title_memory_freed(p + BLOCK, 0);
        assert!(noted(2));
        title_memory_freed(p + 2 * BLOCK, 0);
        assert!(!noted(2));
        // SAFETY: our placeholders.
        unsafe {
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
        }
    }

    /// [`writes_with`] gives what [`writes`] gives: from the journal while the
    /// submission's asking holds the range (and from inside its own call),
    /// from the kernel when not. The standing asking is the journal's one, so
    /// other tests' askings meanwhile would be answered from it: a process of
    /// its own.
    #[test]
    #[ignore = "sets the journal's standing asking: cargo test -p victory-gpu --lib writes_with -- --ignored --test-threads=1"]
    fn writes_with_says_what_writes_says() {
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        let (start, end) = (p, p + 4 * PAGE);
        let (none, _) = writes(start, end, false).expect("watched");
        // SAFETY: committed pages of ours.
        unsafe {
            ((p + PAGE) as *mut u8).write_volatile(1);
            ((p + 3 * PAGE + 9) as *mut u8).write_volatile(1);
        }
        let new = |w: &[(usize, u64)]| w.iter().copied().filter(|w| w.1 > none).collect::<Vec<_>>();
        // The submission's asking holds the range: both answer from the
        // journal, the same, and again from inside the call.
        ask_once(&[(start, end)]);
        // (The standing asking read with no lock, 5c604fec1.)
        assert!(is_kept());
        let plain = writes(start, end, false).expect("watched");
        let (now, notes, inner) = writes_with(start, end, false, |now, written| {
            let inner = writes_with(p + PAGE, p + 2 * PAGE, false, |n, w| (n, w.to_vec())).expect("watched");
            (now, written.to_vec(), inner)
        })
        .expect("watched");
        assert_eq!((now, notes.clone()), plain);
        assert_eq!(new(&notes).iter().map(|n| n.0).collect::<Vec<_>>(), [p / PAGE + 1, p / PAGE + 3]);
        assert_eq!(inner, writes(p + PAGE, p + 2 * PAGE, false).expect("watched"));
        ask_once_end();
        assert!(!is_kept());
        // Not held: `writes` is asked, and says what it says.
        // SAFETY: as above.
        unsafe { ((p + 2 * PAGE) as *mut u8).write_volatile(1) };
        let (later, notes) = writes_with(start, end, false, |now, written| (now, written.to_vec())).expect("watched");
        assert!(later > now);
        assert!(notes.contains(&(p / PAGE + 2, later)), "{notes:?}");
        let mut plain = vec![0u8; PAGE];
        let at = plain.as_mut_ptr() as usize;
        assert!(writes_with(at, at + PAGE, true, |_, _| ()).is_none());
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// A write between another thread's asking about a range and the second
    /// part of a submission's one asking is later than what that thread
    /// copied.
    #[test]
    fn the_rest_of_the_one_asking_has_a_number_of_its_own() {
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        // One range: `ask_ahead` leaves it.
        let ranges = [(p, p + 4 * PAGE)];
        ask_ahead(&ranges);
        let (copied, _) = writes(p, p + 4 * PAGE, false).expect("watched");
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE) as *mut u8).write_volatile(1) };
        ask_rest(&ranges, false);
        let last = journal().notes.range(p / PAGE + 1, p / PAGE + 2).first().map(|n| n.1);
        ask_once_end();
        assert!(last.is_some_and(|last| last > copied), "{last:?} is not after {copied}");
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// An asking begun on the thread kept for it is made when it has been
    /// waited for, and a range it did not hold is asked for afterwards.
    /// (Other tests end the asking that stands at any time: what is looked at
    /// here is what the askings noted, which stays.)
    #[test]
    fn an_asking_begun_first_is_made_and_more_is_asked_for() {
        let fresh = || {
            // SAFETY: a fresh write-watched allocation, freed at the end.
            let p = unsafe {
                VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
            } as usize;
            assert_ne!(p, 0);
            p
        };
        let (p, q) = (fresh(), fresh());
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE) as *mut u8).write_volatile(1) };
        ask_first(vec![(p, p + 4 * PAGE)]).wait();
        assert!(!journal().notes.range(p / PAGE + 1, p / PAGE + 2).is_empty(), "the first asking did not note the page written");
        // SAFETY: committed pages of ours.
        unsafe { ((q + 2 * PAGE) as *mut u8).write_volatile(1) };
        assert!(ask_more(&[(p, p + 4 * PAGE), (q, q + 4 * PAGE)]), "a range nobody held was not asked about");
        assert!(!journal().notes.range(q / PAGE + 2, q / PAGE + 3).is_empty(), "the asking for more did not note the page written");
        ask_once_end();
        // An empty asking is waited for like any other.
        ask_first(Vec::new()).wait();
        ask_once_end();
        // SAFETY: our allocations.
        unsafe {
            VirtualFree(p as *mut _, 0, MEM_RELEASE);
            VirtualFree(q as *mut _, 0, MEM_RELEASE);
        }
    }

    /// An asking before the lock ([`ask_pre`]) notes what was written before
    /// it, and the submission's own asking after it tells what was written
    /// between the two, later than what the first noted; begun before the
    /// submission's own asking, it stops short and notes nothing.
    #[test]
    fn an_asking_before_the_lock_loses_no_write() {
        use super::{FIRST_BEGUN, pre_ask};
        use std::sync::atomic::Ordering;
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe { VirtualAlloc(std::ptr::null(), 8 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
        assert_ne!(p, 0);
        let note = |page: usize| journal().notes.range(p / PAGE + page, p / PAGE + page + 1).first().map(|n| n.1);
        // Two ranges with a page between, and one alone.
        let ranges = vec![(p, p + 2 * PAGE), (p + 3 * PAGE, p + 5 * PAGE), (p + 7 * PAGE, p + 8 * PAGE)];
        // SAFETY (all): committed pages of ours.
        unsafe {
            ((p + PAGE) as *mut u8).write_volatile(1);
            ((p + 7 * PAGE + 5) as *mut u8).write_volatile(1);
        }
        let (asked, cut) = pre_ask(&ranges, FIRST_BEGUN.load(Ordering::Acquire));
        assert!(!cut && asked >= 1, "{asked} {cut}");
        let (one, alone) = (note(1).expect("page 1 noted before the lock"), note(7).expect("the lone range's page noted"));
        // Written between the two askings: told by the submission's own.
        unsafe {
            ((p + PAGE + 64) as *mut u8).write_volatile(2);
            ((p + 4 * PAGE) as *mut u8).write_volatile(2);
        }
        ask_first(ranges.clone()).wait();
        assert!(note(1).is_some_and(|n| n > one), "page 1 written again: {:?} is not after {one}", note(1));
        assert!(note(4).is_some_and(|n| n > alone), "page 4: {:?}", note(4));
        assert_eq!(note(7), Some(alone), "the lone range's page was not written again");
        ask_once_end();
        // Begun before a submission's own asking that has begun since: nothing.
        // (The journal keeps notes of memory freed by other tests, which this
        // allocation may have been given again: what counts is what changes.)
        let at = FIRST_BEGUN.load(Ordering::Acquire);
        let three = note(3);
        unsafe { ((p + 3 * PAGE) as *mut u8).write_volatile(3) };
        FIRST_BEGUN.fetch_add(1, Ordering::AcqRel);
        assert_eq!(pre_ask(&ranges, at), (0, true));
        assert_eq!(note(3), three, "an asking stopped short noted page 3");
        // The submission's own asking finds it.
        ask_first(ranges).wait();
        assert!(note(3) > three, "page 3 not told by the submission's asking: {:?}", note(3));
        ask_once_end();
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// The last frame's ranges ([`super::Recent`]): what a frame asked about,
    /// joined, once the next frame asks; the frame before that forgotten.
    #[test]
    fn the_last_frames_ranges_are_kept() {
        use super::Recent;
        let mut recent = Recent { frame: 0, this: Vec::new(), last: None };
        recent.asked(5, &[(100, 200), (150, 300), (7, 7)]);
        recent.asked(5, &[(400, 500)]);
        let last = |r: &Recent| r.last.as_deref().cloned().unwrap_or_default();
        assert!(last(&recent).is_empty());
        recent.asked(6, &[(1000, 2000)]);
        assert_eq!(last(&recent), vec![(100, 300), (400, 500)]);
        recent.asked(7, &[]);
        assert_eq!(last(&recent), vec![(1000, 2000)]);
        recent.asked(8, &[]);
        assert!(last(&recent).is_empty());
    }

    /// Blocks a landing put through the title's address asked about a run at a
    /// time ([`super::landed_title_runs`]): neighbours under one number, each
    /// page found written noted under it, a write after it told later; memory
    /// the kernel does not watch answered `None`.
    #[test]
    fn landed_blocks_asked_in_runs_lose_no_write() {
        use super::landed_title_runs;
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe { VirtualAlloc(std::ptr::null(), 8 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
        assert_ne!(p, 0);
        let b = p / PAGE;
        let note = |block: usize| journal().notes.range(block, block + 1).first().map(|n| n.1);
        // SAFETY (all): committed pages of ours.
        unsafe {
            for block in [1, 3, 6] {
                ((p + block * PAGE + 8) as *mut u8).write_volatile(1);
            }
        }
        let plain = vec![0u8; 3 * PAGE];
        let heap = (plain.as_ptr() as usize).div_ceil(PAGE);
        let nows = landed_title_runs(&[b + 1, b + 2, b + 3, b + 6, heap]);
        let run = nows[0].expect("watched");
        assert_eq!(&nows[..3], &[Some(run); 3], "{nows:?}");
        assert!(nows[3].is_some_and(|n| n > run), "{nows:?}");
        assert_eq!(nows[4], None, "memory the kernel does not watch");
        assert_eq!((note(b + 1), note(b + 3)), (Some(run), Some(run)));
        assert_eq!(note(b + 6), nows[3]);
        // Written after: told under a later number.
        unsafe { ((p + 2 * PAGE) as *mut u8).write_volatile(2) };
        let (_, written) = writes(p, p + 8 * PAGE, false).expect("watched");
        assert!(written.iter().any(|&(page, n)| page == b + 2 && n > run), "{written:?}");
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// The pieces of an asking before the lock: ranges joined as the
    /// submission's asking joins them, each cut to [`super::PRE_PIECE`], with
    /// the ranges each was joined from.
    #[test]
    fn an_asking_before_the_lock_is_cut_into_pieces() {
        use super::{PRE_PIECE, pre_pieces};
        // Far from anything mapped: not views, not owned.
        let base = 0x7b00_0000_0000usize;
        let pieces = pre_pieces(&[(base, base + 2 * PAGE), (base + 3 * PAGE, base + 4 * PAGE), (base, base)]);
        assert_eq!(pieces.len(), 1, "{pieces:?}");
        assert_eq!(pieces[0].0, (base / PAGE, base / PAGE + 4));
        assert_eq!(pieces[0].1, vec![(base / PAGE, base / PAGE + 2), (base / PAGE + 3, base / PAGE + 4)]);
        let long = pre_pieces(&[(base, base + (2 * PRE_PIECE + 3) * PAGE)]);
        assert_eq!(long.iter().map(|p| p.0.1 - p.0.0).collect::<Vec<_>>(), [PRE_PIECE, PRE_PIECE, 3]);
        assert!(long.windows(2).all(|w| w[0].0.1 == w[1].0.0));
        assert!(pre_pieces(&[]).is_empty());
    }

    /// The runtime maps a view and then tells us; a copy's refresh on another
    /// thread can guard it in between. Told, it is the title's to write: a
    /// block left read-only and forgotten would be an access violation in
    /// title code.
    #[test]
    fn a_block_guarded_before_we_were_told_of_its_view_can_be_written() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write; the
        // view holds it.
        let view = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK);
            CloseHandle(section);
            view
        };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        // The refresh, then the runtime's word.
        assert!(guard(at, at + 2 * BLOCK).is_some());
        assert!(!writable(at) && !writable(at + BLOCK));
        title_memory_remapped(at, 2 * BLOCK);
        assert!(writable(at) && writable(at + BLOCK));
        // SAFETY: inside the view; a fault would end the process.
        unsafe { ((at + 8) as *mut u8).write_volatile(1) };
        // Looked at again as new, and guarded again.
        assert_eq!(
            guard(at, at + 2 * BLOCK),
            Some((at / PAGE..at / PAGE + 2).collect())
        );
        assert!(!writable(at));
        title_memory_unmapping(at, 2 * BLOCK);
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(view) };
    }

    #[test]
    fn writes_in_partly_committed_view_blocks_are_reported() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
            SEC_RESERVE, UnmapViewOfFile,
        };

        const SIZE: usize = 3 * BLOCK;
        struct View(MEMORY_MAPPED_VIEW_ADDRESS);
        impl Drop for View {
            fn drop(&mut self) {
                title_memory_unmapping(self.0.Value as usize, SIZE);
                // SAFETY: our view is still mapped.
                unsafe { UnmapViewOfFile(self.0) };
            }
        }
        // SAFETY: a new reserved pagefile section. The view holds its own
        // reference after we close the handle, including on assertion failure.
        let view = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_RESERVE,
                0,
                SIZE as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE);
            CloseHandle(section);
            assert!(!view.Value.is_null());
            View(view)
        };
        let start = view.0.Value as usize;
        let commit = |at: usize, len| {
            // SAFETY: these pages belong to our reserved view.
            let committed = unsafe { VirtualAlloc(at as _, len, MEM_COMMIT, PAGE_READWRITE) };
            assert_eq!(committed as usize, at);
        };
        let early = start + BLOCK + 3 * KERNEL_PAGE;
        let late = start + 2 * BLOCK + 3 * KERNEL_PAGE;
        commit(start, BLOCK);
        commit(early, KERNEL_PAGE);
        let refresh = || guard(start, start + SIZE).unwrap();
        assert_eq!(refresh(), [start / PAGE, early / PAGE, late / PAGE]);
        // The last block is still entirely reserved.
        assert!(!refresh().contains(&(late / PAGE)));

        commit(late, KERNEL_PAGE); // Ordinary commit, without a runtime mapping notification.
        for at in [early, late] {
            assert!(writable(at));
            // SAFETY: each address is inside its committed read-write page.
            unsafe { (at as *mut u8).write_volatile(1) };
        }
        assert_eq!(refresh(), [early / PAGE, late / PAGE]);
    }

    /// A range of view memory whose first block is not mapped is a view
    /// all the same: its blocks are reported once, then the ones written
    /// or mapped since.
    #[test]
    fn a_range_that_begins_in_an_unmapped_block_is_guarded() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of three; the middle block is mapped first.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (3 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        // Nothing mapped at all: a view with every block absent.
        assert!(is_view(p, p + 3 * BLOCK));
        let middle = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        // The range begins in the placeholder, its middle block is a view.
        assert!(is_view(p, p + 3 * BLOCK));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()), "nothing written since");
        // SAFETY: inside the mapped middle block.
        unsafe { ((p + BLOCK + 8) as *mut u8).write_volatile(1) };
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        let first = map(0);
        title_memory_remapped(p, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(0).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        // Memory of ours that is no view stays none.
        let mut local = [0u8; 16];
        let at = local.as_mut_ptr() as usize;
        assert!(!is_view(at, at + local.len()));
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), middle, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    /// Blocks of a placeholder between views are reported once, then not
    /// again (they cannot be guarded) until the runtime maps them.
    #[test]
    fn unmapped_blocks_are_reported_once_until_mapped() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of two; block 0 shows the section's first block, as the
        // runtime maps physical pages.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let first = map(0);
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(
            guard(p, p + 3 * BLOCK),
            Some(Vec::new()),
            "nothing written since"
        );
        let second = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), second, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    /// A pagefile section mapped twice: two views of the same physical
    /// pages, the second left for the test; the section handle, the two
    /// addresses.
    fn two_views(bytes: usize) -> (usize, usize, usize) {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile,
        };
        // SAFETY: a fresh pagefile section, mapped twice; the views keep
        // the section alive and the handle is closed by the caller.
        unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                bytes as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let one = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            let two = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            assert_ne!(one, 0);
            assert_ne!(two, 0);
            crate::inplace::title_memory_view(one, bytes, section as usize, 0);
            crate::inplace::title_memory_view(two, bytes, section as usize, 0);
            (section as usize, one, two)
        }
    }

    /// The section of [`two_views`] is closed and its views unmapped; the
    /// guard is told they are gone first.
    fn drop_views(section: usize, views: &[usize], bytes: usize) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
        for &view in views {
            title_memory_remapped(view, bytes);
            // SAFETY: a view of the section mapped by `two_views`.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                })
            };
        }
        // SAFETY: the section's last reference.
        unsafe { CloseHandle(section as *mut std::ffi::c_void) };
    }

    /// The arena uploaded on write is asked of no guard, but a page of it
    /// shown at a pool address too is written through that view with no
    /// writer telling: the asking over the arena makes the pool view
    /// read-only ([`arena_cover`]), and the title's write there faults and
    /// is noted at the arena's address; a writer's notice is noted too. From
    /// SandBar-developer/VIctory-SandBar ba56603ec8.
    #[test]
    fn a_write_through_a_pool_view_of_the_arena_is_noted_in_the_arena() {
        const SIZE: usize = BLOCK;
        let (section, arena, pool) = two_views(SIZE);
        // The arena is taken (its pages were mapped before here: as a view
        // mapped over a page shown elsewhere, it is due and to be covered).
        crate::arena::take_for_test(arena, SIZE);
        arena_views_mapped(&[(arena, SIZE), (pool, SIZE)]);
        let ask = |since: u64| writes_since(arena, arena + SIZE, true, since).expect("the journal answers for the arena");
        // Shown outside the arena since it was mapped: noted, and the pool
        // view read-only from here on.
        let (first, written) = ask(0);
        assert!(written, "the pool view was writable before the first asking");
        assert!(guards_any(pool, SIZE), "the pool view is read-only");
        let (second, written) = ask(first);
        assert!(!written, "nothing written since");
        // SAFETY: the pool view, read-write once the handler has opened it.
        unsafe { ((pool + 8) as *mut u8).write(1) };
        let (third, written) = ask(second);
        assert!(written, "the write through the pool view is noted at the arena");
        // A writer that tells (a file read, say).
        let (fourth, _) = ask(third);
        title_memory_written(arena + 100, 10, false);
        let (_, written) = ask(fourth);
        assert!(written, "a told write is noted");
        crate::arena::take_for_test(0, 0);
        drop_views(section, &[arena, pool], SIZE);
    }

    /// The title wrote the pages of a guarded texture through another view
    /// of them: the fault at that view is the guard's to see, and the
    /// guarded view's next check reports the pages written.
    #[test]
    fn a_write_through_another_view_is_reported_at_the_guarded_one() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        // The first check takes it in (and every view of its pages).
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        // Writing through the other view faults into the handler, which
        // opens that view and the guarded one: the next check sees it.
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((other + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// The other views of a guarded run lie side by side in one view: made
    /// read-only in one call ([`merge_guards`]), and a write through them is
    /// still reported at the guarded one. From trustno1-coder/VIctory-NVIDIA
    /// 80c05dd8ab.
    #[test]
    fn other_views_side_by_side_are_guarded_in_one_call() {
        use std::sync::atomic::Ordering::Relaxed;
        const SIZE: usize = 3 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |at: usize, block: usize| (at + block * BLOCK) / PAGE;
        MERGE_IN_TEST.set(true);
        let (runs, blocks) = (MERGED[0].load(Relaxed), MERGED[1].load(Relaxed));
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(guarded, 0), pages(guarded, 1), pages(guarded, 2)]));
        assert!(MERGED[0].load(Relaxed) > runs && MERGED[1].load(Relaxed) >= blocks + 3, "one call for the three");
        for k in 0..3 {
            assert!(!writable(other + k * BLOCK), "block {k} of the other view");
            assert!(guards().protected.contains(other / BLOCK + k));
        }
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        // SAFETY: the other view, read-write once the handler has opened it.
        unsafe { ((other + 2 * BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(guarded, 2)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        MERGE_IN_TEST.set(false);
        drop_views(section, &[guarded, other], SIZE);
    }

    /// A run over two views side by side is cut at their end and guarded a
    /// view at a time ([`merge_guards`]); every block is read-only, and a
    /// write to either is reported. From trustno1-coder/VIctory-NVIDIA
    /// 80c05dd8ab.
    #[test]
    fn a_run_over_two_views_is_guarded_a_view_at_a_time() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, MEMORY_MAPPED_VIEW_ADDRESS,
            MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile, VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const HALF: usize = 2 * BLOCK;
        // SAFETY: a fresh placeholder of four blocks cut in two, and a
        // pagefile section of four whose halves are mapped in them.
        let (section, at) = unsafe {
            let at = VirtualAlloc2(GetCurrentProcess(), std::ptr::null(), 2 * HALF, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, std::ptr::null_mut(), 0)
                as usize;
            assert_ne!(at, 0);
            assert_ne!(VirtualFree(at as *mut _, HALF, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER), 0);
            let section = CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (2 * HALF) as u32, std::ptr::null());
            assert!(!section.is_null());
            for (k, offset) in [(0, 0u64), (1, HALF as u64)] {
                let view = MapViewOfFile3(section, GetCurrentProcess(), (at + k * HALF) as *const _, offset, HALF, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, std::ptr::null_mut(), 0);
                assert_eq!(view.Value as usize, at + k * HALF);
            }
            (section, at)
        };
        for k in 0..2 {
            title_memory_remapped(at + k * HALF, HALF);
            crate::inplace::title_memory_view(at + k * HALF, HALF, section as usize, (k * HALF) as u64);
        }
        assert_eq!(view_pieces(at / BLOCK, at / BLOCK + 4), [(at / BLOCK, at / BLOCK + 2, true), (at / BLOCK + 2, at / BLOCK + 4, true)]);
        MERGE_IN_TEST.set(true);
        let (cut, pieces) = (MERGED[3].load(Relaxed), MERGED[4].load(Relaxed));
        let pages: Vec<usize> = (0..4).map(|k| (at + k * BLOCK) / PAGE).collect();
        assert_eq!(guard(at, at + 2 * HALF), Some(pages.clone()));
        assert!(MERGED[3].load(Relaxed) > cut && MERGED[4].load(Relaxed) >= pieces + 2);
        for k in 0..4 {
            assert!(!writable(at + k * BLOCK), "block {k}");
        }
        assert_eq!(guard(at, at + 2 * HALF), Some(Vec::new()));
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((at + 3 * BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(at, at + 2 * HALF), Some(vec![pages[3]]));
        MERGE_IN_TEST.set(false);
        for k in 0..2 {
            title_memory_remapped(at + k * HALF, HALF);
            // SAFETY: our views.
            unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: (at + k * HALF) as *mut _ }) };
        }
        // SAFETY: the section's last reference.
        unsafe { windows_sys::Win32::Foundation::CloseHandle(section) };
    }

    /// A view of guarded pages is mapped anew: it is writable, so the
    /// guarded view checks its pages again (and guards the new view).
    #[test]
    fn a_view_mapped_beside_a_guarded_one_makes_it_check_again() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        title_memory_remapped(other, SIZE);
        crate::inplace::title_memory_view(other, SIZE, section, 0);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// A write of the runtime's own, told at one view of the pages
    /// (`writing`): the other views' next checks report the pages written.
    #[test]
    fn a_write_told_at_one_view_is_reported_at_the_others() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        writing(other + BLOCK, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        // Half a page and the next: both blocks, not just the first's.
        writing(other + BLOCK / 2, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// Both views of the pages are checked, each for a copy of its own
    /// (the title shows one physical page at several addresses, and each
    /// address has its host copy): a write through either is reported at
    /// both, whichever is checked first. Guarding the pages for the first
    /// view's check must not note the second view clean, or its copy would
    /// keep the bytes from before the write.
    #[test]
    fn a_write_is_reported_at_every_checked_view() {
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let pages = |view: usize, block: usize| (view + block * BLOCK) / PAGE;
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0), pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0), pages(two, 1)]), "the second view's first check");
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()), "nothing written yet");
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()), "nothing written yet");
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((two + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 1)]), "written through this view, checked second");
        // SAFETY: the first view, as above.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0)]));
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0)]), "written through this view, checked second");
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()));
        drop_views(section, &[one, two], SIZE);
    }

    /// A write opens the view it goes through and no other: the others stay
    /// read-only, are told as written, and take writes of their own.
    #[test]
    fn a_write_opens_the_view_it_goes_through() {
        let (section, one, two) = two_views(BLOCK);
        let page = |view: usize| view / PAGE;
        for view in [one, two] {
            assert_eq!(guard(view, view + BLOCK), Some(vec![page(view)]));
        }
        // SAFETY (all): a view, opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert!(writable(two) && !writable(one));
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert!(writable(two) && writable(one));
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
        // Written at the view that was left as it was, after the other.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]), "not clean, though never opened");
        assert!(!writable(two) && !writable(one));
        assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        // Of a page that was told at one view, a kernel write to the other
        // finds it open.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert!(!writable(one));
        writing(one, 8);
        assert!(writable(one));
        drop_views(section, &[one, two], BLOCK);
    }

    /// A block the title has just written is not made read-only, and is told
    /// as written at each asking, at every view of it, until it has rested.
    #[test]
    fn a_block_just_written_rests() {
        let (section, one, two) = two_views(BLOCK);
        let page = one / PAGE;
        let rests = |rests: bool| REST_IN_TEST.set(std::time::Duration::from_secs(if rests { 3600 } else { 0 }));
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        rests(true);
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()), "nothing written: as it was");
        // SAFETY (all): a view, opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        for _ in 0..3 {
            assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
            assert!(writable(two), "no fault for the next write");
            assert!(writes(two, two + BLOCK, true).is_some() && !published(two, two + BLOCK) && !published(one, one + BLOCK));
            unsafe { ((two + 8) as *mut u8).write(1) };
        }
        rests(false);
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert!(!writable(two) && !writable(one));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
    }

    /// `VICTORY_GUARD_FINE=1`: a write opens the 4 KiB it hits; the asking
    /// tells the parts written, at every view of the page, and guards the
    /// block whole again. Past its share of parts a block is opened whole,
    /// and told whole.
    #[test]
    fn fine_faults_tell_the_parts_written() {
        const PART: usize = BLOCK / 16;
        FINE_IN_TEST.set(Some(true));
        REST_IN_TEST.set(std::time::Duration::ZERO);
        let (section, one, two) = two_views(BLOCK);
        let p = |v: usize| v / PAGE;
        let faults = || FINE_COUNTS[FC_FAULTS].load(std::sync::atomic::Ordering::Relaxed);
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p(one), WHOLE)]));
        assert_eq!(guard_parts(two, two + BLOCK), Some(vec![(p(two), WHOLE)]));
        assert_eq!(guard_parts(one, one + BLOCK), Some(Vec::new()));
        assert_eq!(guard_parts(two, two + BLOCK), Some(Vec::new()));
        let before = faults();
        // SAFETY (all writes): views of ours, opened by the handler.
        unsafe { ((one + 3 * PART + 8) as *mut u8).write(1) };
        assert!(faults() > before, "a fine fault");
        assert!(writable(one + 3 * PART), "the part written is open");
        assert!(!writable(one) && !writable(one + 4 * PART) && !writable(two + 3 * PART), "and nothing else");
        assert!(!published(one, one + BLOCK) && !published(two, two + BLOCK));
        unsafe { ((one + 3 * PART + 16) as *mut u8).write(1) };
        unsafe { ((one + 9 * PART) as *mut u8).write(1) };
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p(one), 1 << 3 | 1 << 9)]));
        assert!(!writable(one + 3 * PART) && !writable(one + 9 * PART), "read-only whole again");
        assert_eq!(guard_parts(two, two + BLOCK), Some(vec![(p(two), 1 << 3 | 1 << 9)]), "told at the other view");
        assert_eq!(guard_parts(one, one + BLOCK), Some(Vec::new()));
        assert_eq!(guard_parts(two, two + BLOCK), Some(Vec::new()));
        // Through the other view: told at both, whichever asks first; the
        // view asked second was open in parts and is read-only again first.
        unsafe { ((two + 15 * PART + 8) as *mut u8).write(2) };
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p(one), 1 << 15)]));
        assert!(!writable(two + 15 * PART), "read-only whole for the view made clean");
        unsafe { ((two + 15 * PART + 8) as *mut u8).write(3) };
        assert_eq!(guard_parts(two, two + BLOCK), Some(vec![(p(two), 1 << 15)]));
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p(one), 1 << 15)]));
        assert_eq!(guard_parts(one, one + BLOCK), Some(Vec::new()));
        assert_eq!(guard_parts(two, two + BLOCK), Some(Vec::new()));
        // Its share of parts and one more: opened whole, told whole.
        for k in 0..=fine_most() as usize {
            unsafe { ((one + k * PART) as *mut u8).write(4) };
        }
        assert!(writable(one + 15 * PART), "opened whole");
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p(one), WHOLE)]));
        assert_eq!(guard_parts(two, two + BLOCK), Some(vec![(p(two), WHOLE)]));
        assert_eq!(guard_parts(one, one + BLOCK), Some(Vec::new()));
        assert_eq!(guard_parts(two, two + BLOCK), Some(Vec::new()));
        // Our own write (the kernel's, a landing's) opens it whole: whole.
        unsafe { ((one + 5 * PART) as *mut u8).write(5) };
        writing(one + 6 * PART, 8);
        unsafe { ((one + 6 * PART) as *mut u8).write(5) };
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p(one), WHOLE)]));
        assert_eq!(guard_parts(two, two + BLOCK), Some(vec![(p(two), WHOLE)]));
        assert_eq!(guard_parts(one, one + BLOCK), Some(Vec::new()));
        assert_eq!(guard_parts(two, two + BLOCK), Some(Vec::new()));
        FINE_IN_TEST.set(None);
        drop_views(section, &[one, two], BLOCK);
    }

    /// [`fine_faults_tell_the_parts_written`] with renderer port #6.
    #[test]
    fn fine_faults_tell_the_parts_written_with_port_6() {
        const PART: usize = BLOCK / 16;
        FINE_IN_TEST.set(Some(true));
        PORT_GUARD_IN_TEST.set(true);
        REST_IN_TEST.set(std::time::Duration::ZERO);
        let (section, one, two) = two_views(BLOCK);
        let p = |v: usize| v / PAGE;
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p(one), WHOLE)]));
        assert_eq!(guard_parts(two, two + BLOCK), Some(vec![(p(two), WHOLE)]));
        assert_eq!(guard_parts(one, one + BLOCK), Some(Vec::new()));
        assert_eq!(guard_parts(two, two + BLOCK), Some(Vec::new()));
        // SAFETY (all writes): views of ours, opened by the handler.
        unsafe { ((one + 3 * PART + 8) as *mut u8).write(1) };
        assert!(writable(one + 3 * PART) && !writable(one) && !writable(two + 3 * PART), "only the part written is open");
        unsafe { ((one + 9 * PART) as *mut u8).write(1) };
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p(one), 1 << 3 | 1 << 9)]));
        assert!(!writable(one + 3 * PART), "read-only whole again");
        assert_eq!(guard_parts(two, two + BLOCK), Some(vec![(p(two), 1 << 3 | 1 << 9)]), "told at the other view");
        unsafe { ((two + 15 * PART + 8) as *mut u8).write(2) };
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p(one), 1 << 15)]));
        assert!(!writable(two + 15 * PART), "read-only whole for the view made clean");
        assert_eq!(guard_parts(two, two + BLOCK), Some(vec![(p(two), 1 << 15)]));
        assert_eq!(guard_parts(one, one + BLOCK), Some(Vec::new()));
        assert_eq!(guard_parts(two, two + BLOCK), Some(Vec::new()));
        for k in 0..=fine_most() as usize {
            unsafe { ((one + k * PART) as *mut u8).write(4) };
        }
        assert!(writable(one + 15 * PART), "opened whole");
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p(one), WHOLE)]));
        assert_eq!(guard_parts(two, two + BLOCK), Some(vec![(p(two), WHOLE)]));
        assert_eq!(guard_parts(one, one + BLOCK), Some(Vec::new()));
        assert_eq!(guard_parts(two, two + BLOCK), Some(Vec::new()));
        PORT_GUARD_IN_TEST.set(false);
        FINE_IN_TEST.set(None);
        drop_views(section, &[one, two], BLOCK);
    }

    /// One view of a fresh pagefile section, as [`two_views`]: the section
    /// handle and the address.
    fn one_view(bytes: usize) -> (usize, usize) {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile};
        // SAFETY: a fresh pagefile section, mapped once.
        unsafe {
            let section = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, bytes as u32, std::ptr::null());
            assert!(!section.is_null());
            let one = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            assert_ne!(one, 0);
            crate::inplace::title_memory_view(one, bytes, section as usize, 0);
            (section as usize, one)
        }
    }

    /// `VICTORY_GUARD_KEEP`: a page the title writes through one view every
    /// frame, asked about at the other, is left open in the part written once
    /// it was opened again right after two closes; a write there faults no
    /// more and is told all the same at every asking of the other view (and
    /// of its own); a write to another part faults and is told; the hold over,
    /// it is made read-only whole once, kept again twice as long when written
    /// right after, and made clean when it is written no more.
    fn kept_parts_are_told(port: bool) {
        const PART: usize = BLOCK / 16;
        FINE_IN_TEST.set(Some(true));
        PORT_GUARD_IN_TEST.set(port);
        REST_IN_TEST.set(std::time::Duration::ZERO);
        KEEP_IN_TEST.set(Some((2, 4)));
        let frame = std::cell::Cell::new(1000u64);
        KEEP_FRAME_IN_TEST.set(Some(frame.get()));
        let next = || {
            frame.set(frame.get() + 1);
            KEEP_FRAME_IN_TEST.set(Some(frame.get()));
        };
        let (section, one, two) = two_views(BLOCK);
        let p = |v: usize| v / PAGE;
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p(one), WHOLE)]));
        assert_eq!(guard_parts(two, two + BLOCK), Some(vec![(p(two), WHOLE)]));
        assert_eq!(guard_parts(one, one + BLOCK), Some(Vec::new()));
        assert_eq!(guard_parts(two, two + BLOCK), Some(Vec::new()));
        // SAFETY (all writes): views of ours, opened by the handler.
        // Two frames: written, told at the other view, made read-only whole.
        for _ in 0..2 {
            assert!(!writable(two + 3 * PART));
            unsafe { ((two + 3 * PART) as *mut u8).write(1) };
            assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p(one), 1 << 3)]));
            assert!(!writable(two + 3 * PART), "made read-only whole");
            next();
        }
        // The third time right after a close: left open in the part.
        unsafe { ((two + 3 * PART) as *mut u8).write(2) };
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p(one), 1 << 3)]));
        assert!(writable(two + 3 * PART), "left open in the part written");
        assert!(!writable(two) && !writable(two + 4 * PART), "and nothing else");
        assert!(!published(one, one + BLOCK), "the view asked about is not clean");
        for round in 0..3u8 {
            next();
            // No fault, told all the same; and when not written, told too.
            assert!(writable(two + 3 * PART));
            unsafe { ((two + 3 * PART + 8) as *mut u8).write(10 + round) };
            assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p(one), 1 << 3)]), "a write in a kept part is told");
            assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p(one), 1 << 3)]), "told at every asking while kept");
            assert!(!published(one, one + BLOCK));
        }
        // Another part: a fault, told, and kept open too.
        unsafe { ((two + 9 * PART) as *mut u8).write(3) };
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p(one), 1 << 3 | 1 << 9)]));
        assert!(writable(two + 9 * PART));
        // Its own asking tells the parts open, and leaves them so.
        assert_eq!(guard_parts(two, two + BLOCK), Some(vec![(p(two), 1 << 3 | 1 << 9)]));
        assert!(writable(two + 3 * PART) && writable(two + 9 * PART));
        unsafe { ((two + 9 * PART + 8) as *mut u8).write(4) };
        assert_eq!(guard_parts(two, two + BLOCK), Some(vec![(p(two), 1 << 3 | 1 << 9)]));
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p(one), 1 << 3 | 1 << 9)]));
        // The hold over: written still, told, made read-only whole once.
        for _ in 0..4 {
            next();
        }
        unsafe { ((two + 3 * PART) as *mut u8).write(5) };
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p(one), 1 << 3 | 1 << 9)]));
        assert!(!writable(two + 3 * PART) && !writable(two + 9 * PART), "read-only whole to see");
        // Written right after: kept again (twice as long).
        next();
        unsafe { ((two + 3 * PART) as *mut u8).write(6) };
        assert!(writable(two + 3 * PART));
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p(one), 1 << 3)]));
        assert!(writable(two + 3 * PART), "kept again");
        for _ in 0..7 {
            next();
            assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p(one), 1 << 3)]), "kept: told though not written");
            assert!(writable(two + 3 * PART), "kept twice as long");
        }
        // Written no more: the hold over, read-only whole, and clean.
        next();
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p(one), 1 << 3)]));
        assert!(!writable(two + 3 * PART));
        assert_eq!(guard_parts(one, one + BLOCK), Some(Vec::new()));
        // (Its own asking tells what it last left open, written or not.)
        assert_eq!(guard_parts(two, two + BLOCK), Some(vec![(p(two), 1 << 3 | 1 << 9)]));
        assert_eq!(guard_parts(two, two + BLOCK), Some(Vec::new()));
        // A write now faults and is told, as ever.
        unsafe { ((two + 12 * PART) as *mut u8).write(7) };
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p(one), 1 << 12)]));
        KEEP_IN_TEST.set(None);
        KEEP_FRAME_IN_TEST.set(None);
        PORT_GUARD_IN_TEST.set(false);
        FINE_IN_TEST.set(None);
        drop_views(section, &[one, two], BLOCK);
    }

    #[test]
    fn kept_parts_are_told_at_the_other_view() {
        kept_parts_are_told(false);
    }

    #[test]
    fn kept_parts_are_told_at_the_other_view_with_port_6() {
        kept_parts_are_told(true);
    }

    /// `VICTORY_GUARD_KEEP` for a block of one view asked about itself: kept
    /// open in the part written, the part told at every asking, a write there
    /// told with no fault; another part faults and is told.
    #[test]
    fn a_kept_block_tells_its_open_parts() {
        const PART: usize = BLOCK / 16;
        FINE_IN_TEST.set(Some(true));
        PORT_GUARD_IN_TEST.set(true);
        REST_IN_TEST.set(std::time::Duration::ZERO);
        KEEP_IN_TEST.set(Some((2, 100)));
        let mut frame = 5000u64;
        KEEP_FRAME_IN_TEST.set(Some(frame));
        let (section, one) = one_view(BLOCK);
        let p = one / PAGE;
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p, WHOLE)]));
        assert_eq!(guard_parts(one, one + BLOCK), Some(Vec::new()));
        for _ in 0..2 {
            // SAFETY (all writes): a view of ours, opened by the handler.
            unsafe { ((one + 5 * PART) as *mut u8).write(1) };
            assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p, 1 << 5)]));
            assert!(!writable(one + 5 * PART));
            frame += 1;
            KEEP_FRAME_IN_TEST.set(Some(frame));
        }
        unsafe { ((one + 5 * PART) as *mut u8).write(2) };
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p, 1 << 5)]));
        assert!(writable(one + 5 * PART), "kept open");
        unsafe { ((one + 5 * PART + 100) as *mut u8).write(3) };
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p, 1 << 5)]), "told with no fault");
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p, 1 << 5)]));
        assert!(!published(one, one + BLOCK));
        unsafe { ((one + 1 * PART) as *mut u8).write(4) };
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p, 1 << 1 | 1 << 5)]));
        KEEP_IN_TEST.set(None);
        KEEP_FRAME_IN_TEST.set(None);
        PORT_GUARD_IN_TEST.set(false);
        FINE_IN_TEST.set(None);
        drop_views(section, &[one], BLOCK);
    }

    /// A first fault in a clean block opens the parts it was last told
    /// written in too ([`faults::guess`]), and the asking tells them all,
    /// written or not; parts past [`fine_most`] are not guessed.
    #[test]
    fn a_first_fault_opens_the_parts_last_told() {
        const PART: usize = BLOCK / 16;
        FINE_IN_TEST.set(Some(true));
        PORT_GUARD_IN_TEST.set(true);
        faults::GUESS_IN_TEST.set(Some(true));
        REST_IN_TEST.set(std::time::Duration::ZERO);
        let (section, one, two) = two_views(BLOCK);
        let p = |v: usize| v / PAGE;
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p(one), WHOLE)]));
        assert_eq!(guard_parts(two, two + BLOCK), Some(vec![(p(two), WHOLE)]));
        assert_eq!(guard_parts(one, one + BLOCK), Some(Vec::new()));
        assert_eq!(guard_parts(two, two + BLOCK), Some(Vec::new()));
        // SAFETY (all writes): views of ours, opened by the handler.
        unsafe { ((one + 3 * PART) as *mut u8).write(1) };
        unsafe { ((one + 4 * PART) as *mut u8).write(1) };
        unsafe { ((one + 6 * PART) as *mut u8).write(1) };
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p(one), 1 << 3 | 1 << 4 | 1 << 6)]));
        assert_eq!(guard_parts(two, two + BLOCK), Some(vec![(p(two), 1 << 3 | 1 << 4 | 1 << 6)]));
        // The next frame: one write, the others guessed open, with what lies
        // between them (one protection change).
        unsafe { ((one + 6 * PART + 8) as *mut u8).write(2) };
        assert!((3..=6).all(|k| writable(one + k * PART)), "the parts last told open, and between them");
        assert!(!writable(one) && !writable(one + 7 * PART) && !writable(two + 3 * PART), "and nothing else");
        unsafe { ((one + 3 * PART + 8) as *mut u8).write(2) };
        unsafe { ((one + 4 * PART + 8) as *mut u8).write(2) };
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p(one), 1 << 3 | 1 << 4 | 1 << 5 | 1 << 6)]), "told, written or not");
        assert!(!writable(one + 3 * PART) && !writable(one + 6 * PART), "read-only whole again");
        assert_eq!(guard_parts(two, two + BLOCK), Some(vec![(p(two), 1 << 3 | 1 << 4 | 1 << 5 | 1 << 6)]), "told at the other view");
        // A guessed part not written is told all the same.
        unsafe { ((one + 3 * PART) as *mut u8).write(3) };
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p(one), 0b1111 << 3)]));
        assert_eq!(guard_parts(two, two + BLOCK), Some(vec![(p(two), 0b1111 << 3)]));
        // Past its share of parts from the first to the last: no guess.
        unsafe { ((one + 10 * PART) as *mut u8).write(3) };
        assert!(!writable(one + 3 * PART), "no guess over more than its share");
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p(one), 1 << 10)]));
        assert_eq!(guard_parts(two, two + BLOCK), Some(vec![(p(two), 1 << 10)]));
        // Told whole: nothing guessed after.
        for k in 0..=fine_most() as usize {
            unsafe { ((one + k * PART) as *mut u8).write(4) };
        }
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p(one), WHOLE)]));
        assert_eq!(guard_parts(two, two + BLOCK), Some(vec![(p(two), WHOLE)]));
        unsafe { ((one + 12 * PART) as *mut u8).write(5) };
        assert!(writable(one + 12 * PART) && !writable(one + 3 * PART), "no guess after a whole telling");
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p(one), 1 << 12)]));
        assert_eq!(guard_parts(two, two + BLOCK), Some(vec![(p(two), 1 << 12)]));
        faults::GUESS_IN_TEST.set(None);
        PORT_GUARD_IN_TEST.set(false);
        FINE_IN_TEST.set(None);
        drop_views(section, &[one, two], BLOCK);
    }

    /// [`fine_predict`] with [`fine_shards`]: a fault opens the parts its
    /// block's faults hit the last times, however far apart, also in a block
    /// not clean (another view of a page whose view is asked about); a block
    /// opened whole the last time is opened whole at its second fault.
    #[test]
    fn a_fault_opens_the_parts_predicted() {
        const PART: usize = BLOCK / 16;
        FINE_IN_TEST.set(Some(true));
        PORT_GUARD_IN_TEST.set(true);
        FINE_SHARDS_IN_TEST.set(Some(true));
        PREDICT_IN_TEST.set(Some(1));
        REST_IN_TEST.set(std::time::Duration::ZERO);
        let (section, one, two) = two_views(BLOCK);
        // (What an earlier test's views at these addresses left predicted.)
        for v in [one, two] {
            fine_seen_slot(v / BLOCK).0.store(0, std::sync::atomic::Ordering::Relaxed);
            fine_last_slot(v / BLOCK).0.store(0, std::sync::atomic::Ordering::Relaxed);
        }
        let p = |v: usize| v / PAGE;
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p(one), WHOLE)]));
        assert_eq!(guard_parts(two, two + BLOCK), Some(vec![(p(two), WHOLE)]));
        assert_eq!(guard_parts(one, one + BLOCK), Some(Vec::new()));
        assert_eq!(guard_parts(two, two + BLOCK), Some(Vec::new()));
        // SAFETY (all writes): views of ours, opened by the handler.
        unsafe { ((one + 3 * PART) as *mut u8).write(1) };
        unsafe { ((one + 12 * PART) as *mut u8).write(1) };
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p(one), 1 << 3 | 1 << 12)]));
        assert_eq!(guard_parts(two, two + BLOCK), Some(vec![(p(two), 1 << 3 | 1 << 12)]));
        // One write: the other part faulted last time open too, nothing
        // between them.
        unsafe { ((one + 12 * PART + 8) as *mut u8).write(2) };
        assert!(writable(one + 3 * PART) && writable(one + 12 * PART), "the parts faulted last time open");
        assert!((4..12).all(|k| !writable(one + k * PART)) && !writable(two + 3 * PART), "and nothing else");
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p(one), 1 << 3 | 1 << 12)]), "told, written or not");
        assert_eq!(guard_parts(two, two + BLOCK), Some(vec![(p(two), 1 << 3 | 1 << 12)]), "told at the other view");
        // Through the other view, only `one` asked: `two` is made read-only
        // whole again, never clean; its next fault opens what it faulted.
        unsafe { ((two + 15 * PART) as *mut u8).write(3) };
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p(one), 1 << 15)]));
        assert!(!writable(two + 15 * PART), "read-only whole for the view made clean");
        unsafe { ((two + 14 * PART) as *mut u8).write(4) };
        assert!(writable(two + 15 * PART), "the part faulted last time at that view open");
        unsafe { ((two + 15 * PART) as *mut u8).write(4) };
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p(one), 1 << 14 | 1 << 15)]));
        assert_eq!(guard_parts(two, two + BLOCK), Some(vec![(p(two), 1 << 14 | 1 << 15)]), "told at that view: noted since it was clean");
        assert_eq!(guard_parts(one, one + BLOCK), Some(Vec::new()));
        assert_eq!(guard_parts(two, two + BLOCK), Some(Vec::new()));
        // Opened whole: the next time whole at the second fault.
        for k in 0..=fine_most() as usize {
            unsafe { ((one + k * PART) as *mut u8).write(5) };
        }
        assert!(writable(one + 10 * PART), "opened whole");
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p(one), WHOLE)]));
        assert_eq!(guard_parts(two, two + BLOCK), Some(vec![(p(two), WHOLE)]));
        let early = PREDICT_COUNTS[1].load(std::sync::atomic::Ordering::Relaxed);
        unsafe { ((one + 13 * PART) as *mut u8).write(6) };
        assert!(!writable(one + 10 * PART), "a first fault opens in parts");
        unsafe { ((one + 10 * PART) as *mut u8).write(6) };
        assert!(writable(one + 9 * PART), "the second opens it whole");
        assert!(PREDICT_COUNTS[1].load(std::sync::atomic::Ordering::Relaxed) > early);
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p(one), WHOLE)]));
        assert_eq!(guard_parts(two, two + BLOCK), Some(vec![(p(two), WHOLE)]));
        PREDICT_IN_TEST.set(None);
        FINE_SHARDS_IN_TEST.set(None);
        PORT_GUARD_IN_TEST.set(false);
        FINE_IN_TEST.set(None);
        drop_views(section, &[one, two], BLOCK);
    }

    /// [`whole_first`]: a block opened whole twice in a row is opened whole
    /// at its first fault (one protection change, one fault), told whole at
    /// both views; every 16th such fault is a probe in parts, and a probe that
    /// is made read-only whole from its parts ends the streak.
    #[test]
    fn a_block_whole_twice_opens_whole_at_its_first_fault() {
        use std::sync::atomic::Ordering::Relaxed;
        const PART: usize = BLOCK / 16;
        FINE_IN_TEST.set(Some(true));
        PORT_GUARD_IN_TEST.set(true);
        FINE_SHARDS_IN_TEST.set(Some(true));
        PREDICT_IN_TEST.set(Some(1));
        WHOLE_FIRST_IN_TEST.set(Some(2));
        REST_IN_TEST.set(std::time::Duration::ZERO);
        let (section, one, two) = two_views(BLOCK);
        for v in [one, two] {
            fine_seen_slot(v / BLOCK).0.store(0, Relaxed);
            fine_last_slot(v / BLOCK).0.store(0, Relaxed);
            WHOLE_STREAK[(v / BLOCK) % WHOLE_STREAK.len()].store(0, Relaxed);
        }
        let p = |v: usize| v / PAGE;
        let told = |want_one: u16, what: &str| {
            assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p(one), want_one)]), "{what}");
            assert_eq!(guard_parts(two, two + BLOCK), Some(vec![(p(two), want_one)]), "{what} (other view)");
        };
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(p(one), WHOLE)]));
        assert_eq!(guard_parts(two, two + BLOCK), Some(vec![(p(two), WHOLE)]));
        assert_eq!(guard_parts(one, one + BLOCK), Some(Vec::new()));
        assert_eq!(guard_parts(two, two + BLOCK), Some(Vec::new()));
        // Opened whole for having had its share of parts: once.
        for k in 0..=fine_most() as usize {
            // SAFETY (all writes): views of ours, opened by the handler.
            unsafe { ((one + k * PART) as *mut u8).write(1) };
        }
        assert!(writable(one + 10 * PART), "opened whole");
        told(WHOLE, "whole");
        // Whole the last time: in parts at the first fault, whole at the
        // second (twice in a row now).
        unsafe { ((one + 13 * PART) as *mut u8).write(2) };
        assert!(!writable(one + 9 * PART), "once whole: a first fault opens in parts");
        unsafe { ((one + 9 * PART) as *mut u8).write(2) };
        assert!(writable(one + 5 * PART), "the second opens it whole");
        told(WHOLE, "whole at the second fault");
        // Twice in a row: whole at the first fault.
        let before = WHOLE_FIRST_COUNTS[WF_WHOLE].load(Relaxed);
        unsafe { ((one + 13 * PART) as *mut u8).write(3) };
        assert!(writable(one + 5 * PART) && writable(one + 15 * PART), "whole at the first fault");
        assert!(WHOLE_FIRST_COUNTS[WF_WHOLE].load(Relaxed) > before);
        told(WHOLE, "told whole");
        // Until a probe: one write each time, so the probe is closed in parts.
        let mut probed = false;
        for _ in 0..20 {
            unsafe { ((one + 13 * PART) as *mut u8).write(4) };
            if writable(one + 5 * PART) {
                told(WHOLE, "whole at the first fault, again");
                continue;
            }
            probed = true;
            let parts = guard_parts(one, one + BLOCK).expect("view memory");
            assert_eq!(parts.len(), 1);
            assert_ne!(parts[0].1, WHOLE, "a probe is told in its parts");
            assert_ne!(parts[0].1 & 1 << 13, 0, "the part written told");
            let at_two = guard_parts(two, two + BLOCK).expect("view memory");
            assert_eq!(at_two, parts.iter().map(|&(_, w)| (p(two), w)).collect::<Vec<_>>(), "and at the other view");
            break;
        }
        assert!(probed, "a probe within 16 first faults");
        // The streak is over: the next first fault opens in parts.
        unsafe { ((one + 13 * PART) as *mut u8).write(5) };
        assert!(!writable(one + 5 * PART), "streak over: in parts again");
        // (Told and made read-only whole: nothing left open for the next test.)
        let parts = guard_parts(one, one + BLOCK).expect("view memory");
        assert!(parts.len() == 1 && parts[0].1 != WHOLE && parts[0].1 & 1 << 13 != 0, "told in its parts");
        let _ = guard_parts(two, two + BLOCK);
        WHOLE_FIRST_IN_TEST.set(None);
        PREDICT_IN_TEST.set(None);
        FINE_SHARDS_IN_TEST.set(None);
        PORT_GUARD_IN_TEST.set(false);
        FINE_IN_TEST.set(None);
        drop_views(section, &[one, two], BLOCK);
    }

    /// A block open in parts that rests stays so: told in its open parts at
    /// every asking (a write there is not seen), and in a part written since;
    /// guarded whole again after its rest.
    #[test]
    fn a_block_open_in_parts_rests_told_in_its_open_parts() {
        const PART: usize = BLOCK / 16;
        FINE_IN_TEST.set(Some(true));
        REST_IN_TEST.set(std::time::Duration::ZERO);
        let (section, one, two) = two_views(BLOCK);
        let page = one / PAGE;
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(page, WHOLE)]));
        assert_eq!(guard_parts(one, one + BLOCK), Some(Vec::new()));
        REST_IN_TEST.set(std::time::Duration::from_secs(3600));
        // SAFETY (all writes): a view of ours, opened by the handler.
        unsafe { ((one + 2 * PART) as *mut u8).write(1) };
        for _ in 0..3 {
            assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(page, 1 << 2)]));
            assert!(writable(one + 2 * PART) && !writable(one + 5 * PART), "left open in its part");
            assert!(!published(one, one + BLOCK));
        }
        unsafe { ((one + 5 * PART) as *mut u8).write(1) };
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(page, 1 << 2 | 1 << 5)]));
        REST_IN_TEST.set(std::time::Duration::ZERO);
        assert_eq!(guard_parts(one, one + BLOCK), Some(vec![(page, 1 << 2 | 1 << 5)]));
        assert!(!writable(one + 2 * PART) && !writable(one + 5 * PART), "guarded whole after its rest");
        assert_eq!(guard_parts(one, one + BLOCK), Some(Vec::new()));
        FINE_IN_TEST.set(None);
        drop_views(section, &[one, two], BLOCK);
    }

    /// What is put in beside a guard is told at every view, once, and the
    /// block stays read-only; until it has had its share.
    #[test]
    fn what_the_title_puts_in_beside_a_guard_is_told() {
        let (section, one, two) = two_views(BLOCK);
        crate::title_memory_section(section, BLOCK as u64, true);
        let page = |view: usize| view / PAGE;
        for view in [one, two] {
            assert_eq!(guard(view, view + BLOCK), Some(vec![page(view)]));
        }
        assert!(writes(one, one + BLOCK, true).is_some() && writes(two, two + BLOCK, true).is_some());
        put_count(one / BLOCK).store(0, std::sync::atomic::Ordering::Relaxed);
        let put = |byte: u8| loop {
            // SAFETY: a byte of the section's only page.
            let done = put_beside(one / BLOCK, 1, |delta| unsafe { ((one + 100).wrapping_add(delta) as *mut u8).write(byte) });
            // (Other tests hold changes of mapping.)
            if done != Beside::Cannot {
                return done;
            }
        };
        for round in 1..4 {
            assert_eq!(put(round), Beside::Done);
            // SAFETY: the view the title reads it by.
            assert_eq!(unsafe { ((two + 100) as *const u8).read_volatile() }, round);
            assert!(!writable(one) && !writable(two) && !published(one, one + BLOCK) && !published(two, two + BLOCK));
            for view in [two, one] {
                assert_eq!(guard(view, view + BLOCK), Some(vec![page(view)]));
                assert_eq!(guard(view, view + BLOCK), Some(Vec::new()));
            }
        }
        for _ in 0..crate::titlewrite::MOST {
            assert_eq!(put(9), Beside::Done);
        }
        assert_eq!(put(9), Beside::Full);
        // A refresh between gives it its share again.
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        assert_eq!(put(9), Beside::Done);
        // Opened by a fault, it is told by that.
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        // SAFETY: a view, opened by the handler.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(put_beside(one / BLOCK, 1, |_| panic!("it is not guarded")), Beside::Cannot);
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
        crate::title_memory_section_gone(section);
    }

    /// Stores that fault, and copies, as the title makes them: what is there
    /// after, the block's guard and what the next asking says.
    #[test]
    fn stores_and_copies_of_the_title_leave_the_guard() {
        use std::sync::atomic::{AtomicU32, Ordering};
        unsafe extern "system-unwind" fn real(to: *mut u8, from: *const u8, n: usize) -> *mut u8 {
            // SAFETY: by the caller.
            unsafe { std::ptr::copy(from, to, n) };
            to
        }
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        crate::title_memory_section(section, SIZE as u64, true);
        let pages = |view: usize| vec![view / PAGE, view / PAGE + 1];
        assert_eq!(guard(one, one + SIZE), Some(pages(one)));
        assert_eq!(guard(two, two + SIZE), Some(pages(two)));
        let copy = crate::titlewrite::import("memcpy", real as *const () as usize);
        crate::titlewrite::ON_IN_TEST.set(true);
        let copy = if copy == real as *const () as usize {
            crate::titlewrite::copy_for_test(real as *const () as usize)
        } else {
            copy
        };
        // SAFETY: of that signature.
        let copy: unsafe extern "system-unwind" fn(*mut u8, *const u8, usize) -> *mut u8 = unsafe { std::mem::transmute(copy) };
        // No change of mapping meanwhile but the other tests' moments of it:
        // a store that meets one opens the block, as before.
        let mut kept = 0;
        let quiet = || {
            while title_memory_reading_now().is_none() {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        };
        for round in 1..200u32 {
            quiet();
            // SAFETY (all): words of the view.
            unsafe { ((one + 64) as *mut u32).write_volatile(round) };
            let was = unsafe { AtomicU32::from_ptr((two + 64) as *mut u32) }.fetch_sub(1, Ordering::SeqCst);
            assert_eq!((was, unsafe { ((one + 64) as *const u32).read_volatile() }), (round, round - 1));
            let bytes = vec![round as u8; 3000 + round as usize];
            // Over the end of the first block.
            assert_eq!(unsafe { copy((one + BLOCK - 1000) as *mut u8, bytes.as_ptr(), bytes.len()) } as usize, one + BLOCK - 1000);
            let there = unsafe { std::slice::from_raw_parts((two + BLOCK - 1000) as *const u8, bytes.len()) };
            assert!(there == bytes && unsafe { ((two + BLOCK + 2000 + round as usize) as *const u8).read_volatile() } != round as u8);
            kept += usize::from(!writable(one) && !writable(two));
            for view in [one, two] {
                assert_eq!(guard(view, view + SIZE), Some(pages(view)), "round {round}");
                assert_eq!(guard(view, view + SIZE), Some(Vec::new()), "round {round}");
            }
        }
        assert!(kept > 10, "the guard stayed {kept} times: {:?}", crate::titlewrite::DONE);
        // What is there already is not written: nothing to tell.
        for k in 0..10 {
            // SAFETY (all): as above.
            unsafe { ((one + 64) as *mut u32).write_volatile(198) };
            let same = unsafe { std::slice::from_raw_parts((one + BLOCK - 900) as *const u8, 1500) }.to_vec();
            unsafe { copy((one + BLOCK - 900) as *mut u8, same.as_ptr(), same.len()) };
            assert!(!writable(one) && !writable(two), "{k}");
        }
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        // Many stores to a block: it is opened.
        quiet();
        for k in 0..20 {
            unsafe { ((one + 128 + k * 4) as *mut u32).write_volatile(7) };
        }
        assert!(writable(one));
        crate::titlewrite::ON_IN_TEST.set(false);
        drop_views(section, &[one, two], SIZE);
        crate::title_memory_section_gone(section);
    }

    /// Of a page taken before, what is taken again is the kernel's pages
    /// written since; where they are not known, all of it.
    #[test]
    fn what_is_taken_again_is_what_was_written() {
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        let write = |at: usize| {
            // SAFETY: committed pages of ours.
            unsafe { ((p + at) as *mut u8).write_volatile(1) }
        };
        let tracked = track(p, 4 * PAGE, false).expect("watched");
        // (Other tests' memory was here.)
        (0..4).for_each(|page| write(page * PAGE + 5));
        assert_eq!(tracked.take(p, p + 4 * PAGE), [(p, p + 4 * PAGE)], "never taken");
        assert!(tracked.take(p, p + 4 * PAGE).is_empty());
        write(PAGE + 5000);
        write(PAGE + 8192);
        write(PAGE + 65535);
        write(2 * PAGE);
        assert_eq!(
            tracked.take(p, p + 4 * PAGE),
            [(p + PAGE + 4096, p + PAGE + 3 * 4096), (p + 2 * PAGE - 4096, p + 2 * PAGE + 4096)]
        );
        write(2 * PAGE + 70);
        // Two askings' writes are in what is taken after both.
        assert!(writes(p, p + 4 * PAGE, false).is_some());
        write(2 * PAGE + 9000);
        assert_eq!(tracked.take(p, p + 4 * PAGE), [(p + 2 * PAGE, p + 2 * PAGE + 4096), (p + 2 * PAGE + 8192, p + 2 * PAGE + 12288)]);
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// The frames pages were last landed in.
    #[test]
    fn landed_pages_are_known_by_their_frame() {
        static LANDED: Landed = Landed([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Landed::PIECES]);
        let landed = &LANDED;
        for page in [0, 5, Landed::PAGES - 1, Landed::PAGES, 7 * Landed::PAGES + 3] {
            assert!(!landed.since(page, 0, 100));
            landed.note(page, 100);
            assert!(landed.since(page, 100, 100) && landed.since(page, 0, 100) && landed.since(page, 90, 110));
            assert!(!landed.since(page, 101, 110));
            landed.note(page, 0x1_0000_0005);
            assert!(landed.since(page, 0x1_0000_0000, 0x1_0000_0007) && !landed.since(page, 0x1_0000_0006, 0x1_0000_0007));
            assert!(!landed.since(page + 1, 0, 0x1_0000_0007));
        }
        landed.note(usize::MAX / 4096, 1);
        assert!(!landed.since(usize::MAX / 4096, 0, 1));
    }

    /// The set of blocks against another of the same.
    #[test]
    fn blocks_are_a_set() {
        let (set, mut other) = (Blocks::new(), BTreeSet::new());
        let mut seed = 1u64;
        let mut next = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        for round in 0..40_000u32 {
            // About the ends of pieces and words.
            let block = [0, 63, Blocks::IN_PIECE, 3 * Blocks::IN_PIECE - 70][next(4)] + next(140);
            if next(3) == 0 {
                assert_eq!(set.remove(block), other.remove(&block));
            } else {
                assert_eq!(set.insert(block), other.insert(block));
            }
            assert_eq!(set.contains(block), other.contains(&block));
            if round.is_multiple_of(64) {
                let a = [0, 63, Blocks::IN_PIECE, 3 * Blocks::IN_PIECE - 70][next(4)] + next(140);
                let b = a + [next(10), next(300), 2 * Blocks::IN_PIECE + next(100)][next(3)];
                assert!(set.range(a..b).eq(other.range(a..b).copied()), "{a}..{b}");
                assert!(set.range(a..).eq(other.range(a..).copied()) && set.range(..).eq(other.iter().copied()));
                assert!(set.range(a..=b).eq(other.range(a..=b).copied()));
                assert_eq!(set.len(), other.len());
            }
        }
        assert_eq!(set.range(5..usize::MAX).next(), other.range(5..).next().copied());
    }

    /// What is known of a block by its bit is so at every view of its page:
    /// the write through one takes the bits of all.
    #[test]
    fn bits_go_at_every_view() {
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let ask = |at: usize| writes(at, at + SIZE, true).expect("a view");
        for at in [one, two, one, two] {
            ask(at);
        }
        assert!(published(one, one + SIZE) && published(two, two + SIZE));
        let (before, _) = ask(two);
        // SAFETY: the first view, opened by the handler.
        unsafe { ((one + BLOCK + 8) as *mut u8).write(1) };
        assert!(published(one, one + BLOCK) && published(two, two + BLOCK), "the other block is as it was");
        assert!(!published(one + BLOCK, one + SIZE) && !published(two + BLOCK, two + SIZE));
        let told = |at: usize| ask(at).1.iter().find(|w| w.0 == (at + BLOCK) / PAGE).map_or(0, |w| w.1);
        assert!(told(two) > before && told(one) > before);
        drop_views(section, &[one, two], SIZE);
    }

    /// While the kernel writes through one view, the same page at another
    /// is told as written at every asking, and the first is not guarded.
    #[test]
    fn what_the_kernel_writes_through_is_not_guarded_for_another_view() {
        let (section, one, two) = two_views(BLOCK);
        let page = one / PAGE;
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        let writing = kernel_writing(two, 100);
        for _ in 0..3 {
            assert_eq!(guard(one, one + BLOCK), Some(vec![page]), "the kernel may be writing it");
            assert!(writable(two));
        }
        assert!(!written_since_taken(one, 8), "by whom is not known");
        drop(writing);
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert!(!writable(two));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        // SAFETY: opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        drop_views(section, &[one, two], BLOCK);
    }

    /// What shaders wrote, put in past the guards and told at one view, is
    /// told at the others, whose copies have not got it; and so is what we
    /// wrote while a submission's one asking stands.
    #[test]
    fn what_is_put_in_beside_the_guards_is_told_at_every_view() {
        let (section, one, two) = two_views(BLOCK);
        writes(two, two + BLOCK, true).expect("a view");
        let (before, _) = writes(two, two + BLOCK, true).expect("a view");
        assert!(published(two, two + BLOCK));
        landed_beside(&[one / 4096 + 3], &[(one + 3 * 4096, 16)]);
        let (_, told) = writes(two, two + BLOCK, true).expect("a view");
        assert!(told.iter().any(|w| w.0 == two / PAGE && w.1 > before), "{told:?} after {before}");
        assert!(landed_lately(two + 3 * 4096, 16, 1) && !landed_lately(two + 4 * 4096, 16, 1));
        drop_views(section, &[one, two], BLOCK);
    }

    /// A view is cut in two by the runtime: until that is done, its pages
    /// count as written wherever else they are shown.
    #[test]
    fn a_view_being_split_leaves_its_pages_unguarded_elsewhere() {
        const SIZE: usize = 3 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let pages: Vec<usize> = (0..3).map(|k| one / PAGE + k).collect();
        assert_eq!(guard(one, one + SIZE), Some(pages.clone()));
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        let changing = title_memory_remapping();
        title_memory_splitting(two, SIZE);
        title_memory_unmapping(two, SIZE);
        for _ in 0..2 {
            assert_eq!(guard(one, one + SIZE), Some(pages.clone()), "written through the part that stays");
        }
        // The first and last page stay mapped.
        for k in [0, 2] {
            title_memory_remapped(two + k * BLOCK, BLOCK);
            crate::inplace::title_memory_view(two + k * BLOCK, BLOCK, section, (k * BLOCK) as u64);
        }
        drop(changing);
        assert_eq!(guard(one, one + SIZE), Some(pages));
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        assert!(!writable(two) && writable(two + BLOCK) && !writable(two + 2 * BLOCK));
        drop_views(section, &[one, two], SIZE);
    }

    /// A page shown in more than `MANY_VIEWS` views is guarded at each by
    /// itself: the others stay writable, and nothing looks through them all.
    #[test]
    fn a_page_of_many_views_is_guarded_one_view_at_a_time() {
        let (section, one, two) = two_views(BLOCK);
        let filler = one + (1 << 45);
        for n in 0..MANY_VIEWS {
            crate::inplace::title_memory_view(filler + n * BLOCK, BLOCK, section, 0);
        }
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        assert!(writable(two), "another view of it is left alone");
        // SAFETY: the guarded view, opened by the handler.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        title_memory_remapped(filler, MANY_VIEWS * BLOCK);
        drop_views(section, &[one, two], BLOCK);
    }

    /// A page shown in 66 views (more than `MANY_VIEWS`): its other views stay
    /// writable, so a block of it is never told clean, and a write through
    /// another view, which no fault sees, is told at every asking
    /// (lobomfz/VIctory-xmem 009e892). With 2 views again it is covered.
    #[test]
    fn a_page_of_many_views_is_never_told_clean() {
        for port in [false, true] {
            PORT_GUARD_IN_TEST.set(port);
            let (section, one, two) = two_views(BLOCK);
            let filler = one + (1 << 45);
            for n in 0..MANY_VIEWS {
                crate::inplace::title_memory_view(filler + n * BLOCK, BLOCK, section, 0);
            }
            assert_eq!(crate::inplace::pages_of(one).len(), MANY_VIEWS + 2, "66 views");
            for _ in 0..2 {
                assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]), "port {port}");
                assert!(!guards().clean.contains(one / BLOCK), "not clean (port {port})");
                assert!(guards().protected.contains(one / BLOCK) && !writable(one));
                assert!(writable(two), "another view of it is left alone");
            }
            // SAFETY: the other view, writable: no fault.
            unsafe { ((two + 8) as *mut u8).write(7) };
            assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]), "written through another view (port {port})");
            title_memory_remapped(filler, MANY_VIEWS * BLOCK);
            // Two views: the other made read-only, the block clean.
            assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
            assert!(!writable(two));
            assert_eq!(guard(one, one + BLOCK), Some(Vec::new()), "port {port}");
            drop_views(section, &[one, two], BLOCK);
        }
        PORT_GUARD_IN_TEST.set(false);
    }

    /// `VICTORY_GUARD_COVER_ONCE`: a guarded block whose other view could not
    /// be made read-only (the kernel writing it) is not tried again in the
    /// frame: still told written, the other view left writable; the next
    /// frame it is tried, covered, and clean after.
    #[test]
    fn a_failed_cover_is_tried_once_a_frame() {
        for port in [false, true] {
            PORT_GUARD_IN_TEST.set(port);
            cover_once::COVER_ONCE_IN_TEST.set(Some(true));
            cover_once::FRAME_IN_TEST.set(Some(500));
            let (section, one, two) = two_views(BLOCK);
            let page = one / PAGE;
            assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
            assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
            let writing = kernel_writing(two, 100);
            // Opened with it, guarded again, then a cover of it tried: both fail.
            for _ in 0..2 {
                assert_eq!(guard(one, one + BLOCK), Some(vec![page]), "the kernel may be writing it (port {port})");
                assert!(writable(two));
            }
            drop(writing);
            // The same frame: not tried again (it would succeed now).
            for _ in 0..2 {
                assert_eq!(guard(one, one + BLOCK), Some(vec![page]), "told written while not clean (port {port})");
                assert!(writable(two) && !guards().clean.contains(one / BLOCK));
            }
            cover_once::FRAME_IN_TEST.set(Some(501));
            assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
            assert!(!writable(two), "covered in the next frame (port {port})");
            assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
            // SAFETY: opened by the handler.
            unsafe { ((two + 8) as *mut u8).write(1) };
            assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
            drop_views(section, &[one, two], BLOCK);
        }
        cover_once::COVER_ONCE_IN_TEST.set(None);
        cover_once::FRAME_IN_TEST.set(None);
        PORT_GUARD_IN_TEST.set(false);
    }

    /// `VICTORY_GUARD_CHUNKS`: a run of 100 blocks guarded with the lock
    /// shared, 32 at a time, is guarded and clean whole, at both views, and
    /// a write through the other view is told.
    #[test]
    fn a_long_run_is_guarded_in_chunks() {
        const N: usize = 100;
        PORT_GUARD_IN_TEST.set(true);
        cover_once::CHUNKS_IN_TEST.set(Some(true));
        let (section, one, two) = two_views(N * BLOCK);
        let pages: Vec<usize> = (0..N).map(|k| one / PAGE + k).collect();
        assert_eq!(guard(one, one + N * BLOCK), Some(pages));
        assert_eq!(guard(one, one + N * BLOCK), Some(Vec::new()));
        assert!((0..N).all(|k| !writable(one + k * BLOCK) && !writable(two + k * BLOCK)));
        // SAFETY: the other view, opened by the handler.
        unsafe { ((two + 70 * BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + N * BLOCK), Some(vec![one / PAGE + 70]));
        assert_eq!(guard(one, one + N * BLOCK), Some(Vec::new()));
        look_at_holes();
        cover_once::CHUNKS_IN_TEST.set(None);
        PORT_GUARD_IN_TEST.set(false);
        drop_views(section, &[one, two], N * BLOCK);
    }

    /// `VICTORY_KERNEL_OPEN_LATE`: a kernel read's own block is writable when
    /// `kernel_writing` returns (the other view of its page not clean), not guarded
    /// while it lasts and told written; after it, guarded again.
    #[test]
    fn a_kernel_read_opens_its_blocks_after_the_lock() {
        PORT_GUARD_IN_TEST.set(true);
        cover_once::LATE_IN_TEST.set(Some(true));
        assert!(cover_once::kernel_open_late());
        let (section, one, two) = two_views(3 * BLOCK);
        let pages: Vec<usize> = (0..3).map(|k| one / PAGE + k).collect();
        assert_eq!(guard(one, one + 3 * BLOCK), Some(pages));
        assert_eq!(guard(one, one + 3 * BLOCK), Some(Vec::new()));
        let writing = kernel_writing(one + BLOCK + 5, 100);
        assert!(writable(one + BLOCK), "opened");
        // (The other view of its page: no longer clean, opened only by a write
        // through it, `VICTORY_OPEN_ONE_VIEW`; or opened.)
        assert!(writable(two + BLOCK) || !guards().clean.contains(two / BLOCK + 1));
        assert!(!writable(one) && !writable(one + 2 * BLOCK) && !PROTECTED.any(one / BLOCK + 1, one / BLOCK + 2));
        assert!(!BUSY.any(one / BLOCK + 1, one / BLOCK + 2), "its claim let go");
        for _ in 0..2 {
            assert_eq!(guard(one, one + 3 * BLOCK), Some(vec![one / PAGE + 1]), "the kernel may be writing it");
            assert!(writable(one + BLOCK));
        }
        // SAFETY: writable, as the kernel's write would find it.
        unsafe { ((one + BLOCK + 5) as *mut u8).write(3) };
        drop(writing);
        assert_eq!(guard(one, one + 3 * BLOCK), Some(vec![one / PAGE + 1]));
        assert!(!writable(one + BLOCK) && !writable(two + BLOCK));
        assert_eq!(guard(one, one + 3 * BLOCK), Some(Vec::new()));
        // SAFETY: the other view, opened by the handler.
        unsafe { ((two + BLOCK + 9) as *mut u8).write(4) };
        assert_eq!(guard(one, one + 3 * BLOCK), Some(vec![one / PAGE + 1]));
        cover_once::LATE_IN_TEST.set(None);
        PORT_GUARD_IN_TEST.set(false);
        drop_views(section, &[one, two], 3 * BLOCK);
    }

    /// A write or mapping that runs past the end of the address space (a
    /// title's `fread` with a huge count) covers up to the end; the sum used
    /// to overflow. Up there no test has guarded blocks.
    #[test]
    fn ranges_past_the_address_space_end_do_not_overflow() {
        let top = usize::MAX - 16;
        writing(top, PAGE);
        title_memory_remapped(top, usize::MAX);
    }
}

#[cfg(test)]
mod mapping_tests {
    use super::{title_memory_reading, title_memory_remapping};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

    /// A change of mapping waits for a read in place that is under way, and
    /// a read in place waits for a change of mapping.
    #[test]
    fn reads_in_place_and_remappings_wait_for_each_other() {
        // A reader holds; the change does not begin until it lets go.
        let changed = Arc::new(AtomicBool::new(false));
        let reading = title_memory_reading();
        let (began, wait) = mpsc::channel();
        let change = {
            let changed = changed.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _changing = title_memory_remapping();
                changed.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!changed.load(Ordering::SeqCst), "the mapping changed under a read in place");
        drop(reading);
        change.join().unwrap();
        assert!(changed.load(Ordering::SeqCst));
        // A change holds; the read does not begin until it is done.
        let read = Arc::new(AtomicBool::new(false));
        let changing = title_memory_remapping();
        let (began, wait) = mpsc::channel();
        let reader = {
            let read = read.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _reading = title_memory_reading();
                read.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!read.load(Ordering::SeqCst), "a read in place began during a change of mapping");
        drop(changing);
        reader.join().unwrap();
        assert!(read.load(Ordering::SeqCst));
    }

    /// Addresses no test maps anything at: what is asked of them is only
    /// who waits for whom.
    const FAR: usize = 0x7a00_0000_0000;

    /// Runs `f` on a thread of its own; what tells when it is done.
    fn beside(f: impl FnOnce() + Send + 'static) -> (std::thread::JoinHandle<()>, mpsc::Receiver<()>) {
        let (done, wait) = mpsc::channel();
        let thread = std::thread::spawn(move || {
            f();
            let _ = done.send(());
        });
        (thread, wait)
    }

    /// A read that names its range waits for a change that touches the range,
    /// and a change for the named reads of what it touches. From
    /// ProjectLeonida/mandy 8f54f8371.
    #[test]
    fn a_named_read_and_a_change_of_its_memory_wait_for_each_other() {
        use super::{title_memory_reading_range, title_memory_remapping_of};
        // A change holds two spans; a read of a byte of the second does not begin.
        let changing = title_memory_remapping_of(&[(FAR, FAR + 0x1_0000), (FAR + 0x4_0000, FAR + 0x5_0000)]);
        let (touched, done) = beside(|| drop(title_memory_reading_range(FAR + 0x4_ffff, 16)));
        assert!(done.recv_timeout(Duration::from_millis(100)).is_err(), "a read began in memory being changed");
        drop(changing);
        done.recv_timeout(Duration::from_secs(60)).expect("the read went on after the change");
        touched.join().unwrap();
        // A read holds a range; a change of a view around its second page does not begin.
        const AT: usize = FAR + 0x100_0000;
        let reading = title_memory_reading_range(AT + 0x1_0000, 0x2_0000);
        let (touching, done) = beside(|| drop(title_memory_remapping_of(&[(AT + 0x2_0000, AT + 0x3_0000)])));
        assert!(done.recv_timeout(Duration::from_millis(100)).is_err(), "the mapping changed under a named read");
        drop(reading);
        done.recv_timeout(Duration::from_secs(60)).expect("the change went on after the read");
        touching.join().unwrap();
    }

    /// What touches what, to the byte: a change's spans and a read's range
    /// that only meet at their ends do not wait for each other, and a change
    /// that names nothing touches everything. From ProjectLeonida/mandy
    /// 8f54f8371.
    #[test]
    fn only_what_touches_waits() {
        use super::{Spans, joined};
        let mut spans = Spans { last: 2, changing: Vec::new(), reading: Vec::new() };
        spans.changing.push((1, joined(&[(0x1_0000, 0x2_0000), (0x4_0000, 0x5_0000)])));
        assert!(!spans.changes(0x2_0000, 0x4_0000));
        assert!(!spans.changes(0, 0x1_0000) && !spans.changes(0x5_0000, 0x6_0000));
        assert!(spans.changes(0x1_ffff, 0x2_0000) && spans.changes(0x3_ffff, 0x4_0001) && spans.changes(0, usize::MAX));
        spans.reading.push((0x2_0000, 0x4_0000));
        assert!(!spans.read(1));
        spans.reading.push((0x4_8000, 0x4_8010));
        assert!(spans.read(1));
        spans.changing.push((2, joined(&[(0, usize::MAX)])));
        assert!(spans.read(2) && spans.changes(0x2_0000, 0x2_0001));
        spans.reading.clear();
        assert!(!spans.read(1) && !spans.read(2));
        assert!(!spans.read(7));
    }

    /// The spans a change declares are kept in order, those that touch as one.
    #[test]
    fn declared_spans_are_joined() {
        use super::joined;
        assert_eq!(joined(&[(30, 40), (10, 20), (20, 25), (5, 5), (38, 50)]), vec![(10, 25), (30, 50)]);
        assert_eq!(joined(&[(0, usize::MAX), (7, 9)]), vec![(0, usize::MAX)]);
        assert!(joined(&[]).is_empty());
    }
}

#[cfg(test)]
mod many_askers_tests {
    use super::{PAGE, writes};
    use windows_sys::Win32::System::Memory::*;

    /// Threads that write pages and ask about overlapping ranges at the same
    /// time: whoever wrote a page before asking is told of that write (by
    /// its own asking or by one that took the kernel's answer before it).
    #[test]
    fn no_write_is_lost_between_askers() {
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const PAGES: usize = 48;
        const THREADS: usize = 8;
        // SAFETY: a reservation of our own, freed at the end.
        let at = unsafe {
            VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert!(at != 0 && at.is_multiple_of(PAGE));
        std::thread::scope(|s| {
            for t in 0..THREADS {
                s.spawn(move || {
                    let mut last = [0u64; PAGES];
                    let mut seed = t as u64 * 7919 + 1;
                    let mut next = |n: usize| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (seed >> 33) as usize % n
                    };
                    for _ in 0..4000 {
                        let page = next(PAGES);
                        let from = page - next(page.min(12) + 1);
                        let to = page + 1 + next((PAGES - page).min(12));
                        // SAFETY: committed memory of ours; what the racing
                        // writers leave in it does not matter.
                        unsafe { ((at + page * PAGE + t * 8) as *mut u64).write_volatile(1) };
                        let (now, written) = writes(at + from * PAGE, at + to * PAGE, false).expect("write-watched");
                        let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                        assert!(number > last[page], "page {page}: {number} is not after {}", last[page]);
                        for l in &mut last[from..to] {
                            *l = now;
                        }
                    }
                });
            }
        });
        // SAFETY: the reservation made above.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// The same with askings before the lock ([`super::ask_pre`]'s) of
    /// overlapping ranges between a write and the asking after it, some of
    /// them stopped short: they reset what they find and note it, and whoever
    /// asks after them is still told of every write made before it asked.
    #[test]
    fn no_write_is_lost_with_askings_before_the_lock() {
        use super::{FIRST_BEGUN, pre_ask};
        use std::sync::atomic::Ordering;
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const PAGES: usize = 48;
        const THREADS: usize = 8;
        // SAFETY: a reservation of our own, freed at the end.
        let at = unsafe {
            VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert!(at != 0 && at.is_multiple_of(PAGE));
        std::thread::scope(|s| {
            for t in 0..THREADS {
                s.spawn(move || {
                    let mut last = [0u64; PAGES];
                    let mut seed = t as u64 * 104729 + 3;
                    let mut next = |n: usize| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (seed >> 33) as usize % n
                    };
                    for round in 0..3000 {
                        let page = next(PAGES);
                        let from = page - next(page.min(12) + 1);
                        let to = page + 1 + next((PAGES - page).min(12));
                        // SAFETY: committed memory of ours; what the racing
                        // writers leave in it does not matter.
                        unsafe { ((at + page * PAGE + t * 8) as *mut u64).write_volatile(1) };
                        if next(2) == 0 {
                            // Some ranges around, one of them this page's,
                            // in two pieces with a gap.
                            let a = next(PAGES);
                            let ranges = [
                                (at + from * PAGE, at + to * PAGE),
                                (at + a * PAGE, at + (a + 1).min(PAGES) * PAGE),
                                (at + (a + 3).min(PAGES - 1) * PAGE, at + PAGES * PAGE),
                            ];
                            let begun = FIRST_BEGUN.load(Ordering::Acquire);
                            if round % 7 == 0 {
                                // A submission's own asking begun meanwhile.
                                FIRST_BEGUN.fetch_add(1, Ordering::AcqRel);
                            }
                            let _ = pre_ask(&ranges, begun);
                        }
                        let (now, written) = writes(at + from * PAGE, at + to * PAGE, false).expect("write-watched");
                        let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                        assert!(number > last[page], "page {page}: {number} is not after {}", last[page]);
                        for l in &mut last[from..to] {
                            *l = now;
                        }
                    }
                });
            }
        });
        // SAFETY: the reservation made above.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// The same with landings' askings of runs of blocks
    /// ([`super::landed_title_runs`]) between a write and the asking after it.
    #[test]
    fn no_write_is_lost_with_landed_blocks_asked_in_runs() {
        use super::landed_title_runs;
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const PAGES: usize = 48;
        const THREADS: usize = 8;
        // SAFETY: a reservation of our own, freed at the end.
        let at = unsafe {
            VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert!(at != 0 && at.is_multiple_of(PAGE));
        std::thread::scope(|s| {
            for t in 0..THREADS {
                s.spawn(move || {
                    let mut last = [0u64; PAGES];
                    let mut seed = t as u64 * 15485863 + 5;
                    let mut next = |n: usize| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (seed >> 33) as usize % n
                    };
                    for _ in 0..3000 {
                        let page = next(PAGES);
                        let from = page - next(page.min(12) + 1);
                        let to = page + 1 + next((PAGES - page).min(12));
                        // SAFETY: committed memory of ours; what the racing
                        // writers leave in it does not matter.
                        unsafe { ((at + page * PAGE + t * 8) as *mut u64).write_volatile(1) };
                        if next(2) == 0 {
                            // A landing's blocks: a run around, with a gap.
                            let a = next(PAGES - 4);
                            let blocks: Vec<usize> = [a, a + 1, a + 3].iter().map(|b| at / PAGE + b).collect();
                            let _ = landed_title_runs(&blocks);
                        }
                        let (now, written) = writes(at + from * PAGE, at + to * PAGE, false).expect("write-watched");
                        let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                        assert!(number > last[page], "page {page}: {number} is not after {}", last[page]);
                        for l in &mut last[from..to] {
                            *l = now;
                        }
                    }
                });
            }
        });
        // SAFETY: the reservation made above.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// The same of view memory, which is guarded: what its bits answer
    /// misses no write either, however often blocks are opened and guarded
    /// again between.
    #[test]
    fn no_write_to_views_is_lost_between_askers() {
        writes_to_views_are_not_lost::<1>(0, 0);
    }

    /// The same with renderer port #6 ([`super::port_guard`]): faults and
    /// refreshes beside one another under the shared lock, each block's state
    /// changed by the holder of its claim.
    #[test]
    fn no_write_to_views_is_lost_between_askers_with_port_6() {
        writes_to_views_are_not_lost::<1>(0, 1);
    }

    /// Pages at three addresses, a view coming and going, with port #6; and
    /// with half the threads under the shared lock and half under the lock
    /// alone (the switch changes in an A/B run).
    #[test]
    fn no_write_through_another_view_is_lost_with_port_6() {
        writes_to_views_are_not_lost::<3>(0, 1);
        writes_to_views_are_not_lost::<3>(0, 2);
    }

    /// Resting blocks with port #6, hot ones resting longer.
    #[test]
    fn no_write_to_resting_views_is_lost_with_port_6() {
        writes_to_views_are_not_lost::<3>(50, 1);
        writes_to_views_are_not_lost::<1>(50, 2);
    }

    /// The same with blocks that rest after a write ([`super::rest`]).
    #[test]
    fn no_write_to_resting_views_is_lost_between_askers() {
        writes_to_views_are_not_lost::<1>(50, 0);
        writes_to_views_are_not_lost::<3>(50, 0);
    }

    /// The same of pages shown at three addresses, each of which has copies
    /// of its own: a write through any of them, or put past the guards, is
    /// told at all. A fourth view comes and goes meanwhile, and is written
    /// too. (The first assertion fails within a few rounds if a guard holds
    /// for one address only, `VICTORY_VIEW_GUARD=0`.)
    #[test]
    fn no_write_through_another_view_is_lost_between_askers() {
        writes_to_views_are_not_lost::<3>(0, 0);
    }

    /// The same with guards in one go ([`super::guard_ahead`]) before half
    /// the askings after a write: one view and three, resting and not, with
    /// port #6 and without. (A batch that guards without noting its written
    /// pages in the journal fails this within a few rounds.)
    // From readmet3xt-lab/foxhound dd8c48abb
    #[test]
    fn no_write_to_views_is_lost_with_batched_guards() {
        writes_to_views_are_not_lost_with::<1>(0, 0, true);
        writes_to_views_are_not_lost_with::<3>(0, 0, true);
        writes_to_views_are_not_lost_with::<1>(50, 0, true);
        writes_to_views_are_not_lost_with::<3>(0, 1, true);
        writes_to_views_are_not_lost_with::<3>(50, 2, true);
    }

    /// `port`: 0, renderer port #6 off; 1, on in all threads; 2, on in every
    /// other thread.
    fn writes_to_views_are_not_lost<const VIEWS: usize>(rest: u64, port: u8) {
        writes_to_views_are_not_lost_with::<VIEWS>(rest, port, false);
    }

    /// [`writes_to_views_are_not_lost`], and with `batched` half the askings
    /// after a write are preceded by guards in one go ([`super::guard_ahead`])
    /// of the range asked about and another.
    fn writes_to_views_are_not_lost_with<const VIEWS: usize>(rest: u64, port: u8, batched: bool) {
        writes_to_views_are_not_lost_all::<VIEWS>(rest, port, batched, false);
    }

    /// Hot blocks held open ([`super::hot_unguarded`]): held after two frames
    /// of faults in a row, for four frames, while one thread moves the frames
    /// on. One view and three, with port #6 and without, batched and not.
    #[test]
    fn no_write_is_lost_with_hot_blocks_unguarded() {
        let skipped = || super::HOT_COUNTS[super::HU_SKIPPED].load(std::sync::atomic::Ordering::Relaxed);
        let before = skipped();
        writes_to_views_are_not_lost_all::<1>(0, 0, false, true);
        writes_to_views_are_not_lost_all::<3>(0, 1, false, true);
        writes_to_views_are_not_lost_all::<1>(50, 1, true, true);
        writes_to_views_are_not_lost_all::<3>(0, 2, true, true);
        assert!(skipped() > before, "no hot block was held open");
    }

    /// One block written and asked about frame after frame: held open after
    /// two frames of faults (no longer guarded, told as written at every
    /// asking, written or not), guarded again when its hold is over, and held
    /// again at once when it faults then.
    #[test]
    fn a_hot_block_is_held_open_then_guarded_again() {
        static CLOCK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let frame = |f: u64| CLOCK.store(f, std::sync::atomic::Ordering::Relaxed);
        super::REST_IN_TEST.set(std::time::Duration::ZERO);
        super::HOT_UNGUARDED_IN_TEST.set((2, 3));
        super::HOT_CLOCK_IN_TEST.set(Some(&CLOCK));
        const PAGES: usize = 2;
        // SAFETY: a view of a section of our own, which stays.
        let at = unsafe {
            let section = CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (PAGES * PAGE) as u32, std::ptr::null());
            crate::title_memory_section(section as usize, (PAGES * PAGE) as u64, true);
            let at = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGES * PAGE).Value as usize;
            assert!(at != 0 && at.is_multiple_of(PAGE));
            super::title_memory_remapped(at, PAGES * PAGE);
            crate::title_memory_view(at, PAGES * PAGE, section as usize, 0);
            at
        };
        let block = at / PAGE;
        let guarded = || super::PROTECTED.any(block, block + 1);
        let mut last = 0u64;
        let mut ask = |wrote: bool| {
            let (now, written) = writes(at, at + PAGE, true).expect("a view");
            let number = written.iter().find(|w| w.0 == block).map_or(0, |w| w.1);
            if wrote {
                assert!(number > last, "a write is lost: {number} is not after {last}");
            }
            last = now;
            number
        };
        // SAFETY (all writes): the view above.
        let write = |v: u64| unsafe { (at as *mut u64).write_volatile(v) };
        ask(false);
        assert!(guarded(), "taken: guarded");
        // Frames 1 and 2: faulted in each, held from the second.
        frame(1);
        write(1);
        ask(true);
        assert!(guarded(), "one frame of faults: guarded again");
        frame(2);
        write(2);
        let before = ask(true);
        assert!(!guarded(), "two frames of faults in a row: held open");
        // Held (until frame 5): written without a fault, told at every asking.
        for f in 3..5 {
            frame(f);
            write(f);
            ask(true);
            assert!(!guarded(), "frame {f}: still held");
            let again = ask(false);
            assert!(again > before, "a held block is told as written, written or not");
        }
        // Frame 5: the hold is over, the asking guards it again.
        frame(5);
        write(5);
        ask(true);
        assert!(guarded(), "the hold is over: guarded again");
        // Faulted soon after: held again at once.
        write(6);
        ask(true);
        assert!(!guarded(), "faulted right after its hold: held again");
        // Cold: after its (longer) hold it stays guarded.
        frame(20);
        ask(false);
        assert!(guarded(), "hold over: guarded");
        frame(40);
        ask(false);
        assert!(guarded(), "cold: stays guarded");
        write(7);
        ask(true);
        assert!(guarded(), "one fault of a cold block: guarded again, not held");
        super::HOT_UNGUARDED_IN_TEST.set((0, 0));
        super::HOT_CLOCK_IN_TEST.set(None);
    }

    /// Fine faults ([`super::guard_fine`]): writes to any 4 KiB of a block,
    /// each told in its part. One view and three, resting and not, batched
    /// and not, hot blocks held open or not. (Without port #6, which fine
    /// faults are not made with.)
    #[test]
    fn no_write_is_lost_with_fine_faults() {
        let faults = || super::FINE_COUNTS[super::FC_FAULTS].load(std::sync::atomic::Ordering::Relaxed);
        let before = faults();
        writes_to_views_are_not_lost_fine::<1>(0, 0, false, false, true);
        writes_to_views_are_not_lost_fine::<3>(0, 0, false, false, true);
        writes_to_views_are_not_lost_fine::<1>(50, 0, false, false, true);
        writes_to_views_are_not_lost_fine::<3>(50, 0, true, false, true);
        writes_to_views_are_not_lost_fine::<3>(0, 0, true, true, true);
        assert!(faults() > before, "no fine fault");
    }

    /// [`no_write_is_lost_with_fine_faults`] with renderer port #6: faults
    /// and askings under the shared lock, in all threads and in every other
    /// one (the switch changes in an A/B run); resting, batched, hot.
    #[test]
    fn no_write_is_lost_with_fine_faults_and_port_6() {
        let faults = || super::FINE_COUNTS[super::FC_FAULTS].load(std::sync::atomic::Ordering::Relaxed);
        let before = faults();
        writes_to_views_are_not_lost_fine::<1>(0, 1, false, false, true);
        writes_to_views_are_not_lost_fine::<3>(0, 1, false, false, true);
        writes_to_views_are_not_lost_fine::<3>(0, 2, false, false, true);
        writes_to_views_are_not_lost_fine::<1>(50, 1, true, false, true);
        writes_to_views_are_not_lost_fine::<3>(50, 2, true, false, true);
        writes_to_views_are_not_lost_fine::<3>(0, 1, true, true, true);
        assert!(faults() > before, "no fine fault");
    }

    /// [`no_write_is_lost_with_fine_faults_closed_in_runs`], the runs reaching
    /// over read-only blocks between those they close ([`super::close_gaps`]),
    /// with the batch switch off: one view and three, resting and not,
    /// batched guards and not, with port #6 and without.
    #[test]
    fn no_write_is_lost_with_fine_closes_over_gaps() {
        let count = |i: usize| super::CLOSE_GAPS_COUNTS[i].load(std::sync::atomic::Ordering::Relaxed);
        let before = [count(0), count(2)];
        let faults = || super::FINE_COUNTS[super::FC_FAULTS].load(std::sync::atomic::Ordering::Relaxed);
        let faults_before = faults();
        writes_to_views_are_not_lost_gaps::<1>(0, 0, false, false, true, false, 4);
        writes_to_views_are_not_lost_gaps::<3>(0, 0, false, false, true, false, 2);
        writes_to_views_are_not_lost_gaps::<3>(50, 0, true, false, true, false, 4);
        writes_to_views_are_not_lost_gaps::<1>(0, 1, false, false, true, false, 4);
        writes_to_views_are_not_lost_gaps::<3>(0, 1, false, false, true, false, 3);
        writes_to_views_are_not_lost_gaps::<3>(0, 2, false, false, true, false, 4);
        writes_to_views_are_not_lost_gaps::<3>(50, 2, true, false, true, false, 4);
        writes_to_views_are_not_lost_gaps::<3>(0, 1, true, false, true, true, 8);
        assert!(faults() > faults_before, "no fine fault");
        let after = [count(0), count(2)];
        assert!(after[0] > before[0], "no run was made");
        assert!(after[1] > before[1], "no run reached over a read-only block");
    }

    /// [`no_write_is_lost_with_fine_faults`] and its port #6 twin with blocks
    /// open in parts made read-only whole a run of neighbours at a time
    /// ([`super::fine_batch`]): one view and three, resting and not, batched
    /// guards and not, hot blocks, with port #6 and without.
    #[test]
    fn no_write_is_lost_with_fine_faults_closed_in_runs() {
        let count = |what: usize| super::FINE_COUNTS[what].load(std::sync::atomic::Ordering::Relaxed);
        let before = [super::FC_FAULTS, super::FC_RUNS].map(count);
        writes_to_views_are_not_lost_runs::<1>(0, 0, false, false, true, true);
        writes_to_views_are_not_lost_runs::<3>(0, 0, false, false, true, true);
        writes_to_views_are_not_lost_runs::<3>(50, 0, true, false, true, true);
        writes_to_views_are_not_lost_runs::<3>(0, 0, true, true, true, true);
        writes_to_views_are_not_lost_runs::<1>(0, 1, false, false, true, true);
        writes_to_views_are_not_lost_runs::<3>(0, 1, false, false, true, true);
        writes_to_views_are_not_lost_runs::<3>(0, 2, false, false, true, true);
        writes_to_views_are_not_lost_runs::<3>(50, 2, true, false, true, true);
        writes_to_views_are_not_lost_runs::<3>(0, 1, true, true, true, true);
        let after = [super::FC_FAULTS, super::FC_RUNS].map(count);
        assert!(after[0] > before[0], "no fine fault");
        assert!(after[1] > before[1], "no run of blocks was made read-only whole at once");
    }

    /// [`no_write_is_lost_with_fine_faults_and_port_6`] and its twin without
    /// port #6, with first faults opening the parts last told too
    /// ([`super::faults::guess`]): one view and three, resting and not,
    /// batched and not, closes over gaps.
    #[test]
    fn no_write_is_lost_with_fine_guesses() {
        let guessed = || super::faults::CLOCK[super::faults::GUESSED].load(std::sync::atomic::Ordering::Relaxed);
        let before = guessed();
        super::faults::GUESS_IN_TEST.set(Some(true));
        writes_to_views_are_not_lost_fine::<1>(0, 0, false, false, true);
        writes_to_views_are_not_lost_fine::<3>(0, 0, false, false, true);
        writes_to_views_are_not_lost_fine::<3>(50, 0, true, false, true);
        writes_to_views_are_not_lost_fine::<1>(0, 1, false, false, true);
        writes_to_views_are_not_lost_fine::<3>(0, 1, false, false, true);
        writes_to_views_are_not_lost_fine::<3>(0, 2, false, false, true);
        writes_to_views_are_not_lost_fine::<3>(50, 1, true, false, true);
        writes_to_views_are_not_lost_gaps::<3>(0, 1, true, false, true, false, 2);
        super::faults::GUESS_IN_TEST.set(None);
        assert!(guessed() > before, "no part was opened by a guess");
    }

    /// [`no_write_is_lost_with_fine_guesses`] with the fine faults' maps split
    /// and let go across protection changes ([`super::fine_shards`]), and
    /// with faults opening the parts predicted ([`super::fine_predict`], 1
    /// and 2): one view and three, port #6 and not and in every other thread,
    /// resting and not, batched and not, closes in runs and over gaps,
    /// shared opens.
    #[test]
    fn no_write_is_lost_with_fine_shards_and_predictions() {
        let predicted = || super::PREDICT_COUNTS[0].load(std::sync::atomic::Ordering::Relaxed);
        let faults = || super::FINE_COUNTS[super::FC_FAULTS].load(std::sync::atomic::Ordering::Relaxed);
        let before = faults();
        for (shards, predict) in [(true, 0u8), (false, 1), (true, 1), (true, 2)] {
            super::FINE_SHARDS_IN_TEST.set(Some(shards));
            super::PREDICT_IN_TEST.set(Some(predict));
            writes_to_views_are_not_lost_fine::<1>(0, 0, false, false, true);
            writes_to_views_are_not_lost_fine::<3>(0, 0, false, false, true);
            writes_to_views_are_not_lost_fine::<3>(50, 0, true, false, true);
            writes_to_views_are_not_lost_fine::<1>(0, 1, false, false, true);
            writes_to_views_are_not_lost_fine::<3>(0, 1, false, false, true);
            writes_to_views_are_not_lost_fine::<3>(0, 2, false, false, true);
            writes_to_views_are_not_lost_fine::<3>(50, 1, true, false, true);
            writes_to_views_are_not_lost_runs::<3>(0, 1, false, false, true, true);
            writes_to_views_are_not_lost_gaps::<3>(0, 1, true, false, true, false, 2);
            writes_to_views_are_not_lost_gaps::<3>(0, 2, false, false, true, false, 4);
            super::faults::OPEN_SHARED_IN_TEST.set(Some(true));
            writes_to_views_are_not_lost_fine::<3>(0, 1, false, false, true);
            super::faults::OPEN_SHARED_IN_TEST.set(None);
        }
        super::FINE_SHARDS_IN_TEST.set(None);
        super::PREDICT_IN_TEST.set(None);
        assert!(faults() > before, "no fine fault");
        assert!(predicted() > 0, "no part was opened by a prediction");
    }

    /// Our own writes opening their guards under the lock shared, the
    /// blocks' claims held ([`super::faults::open_shared`]), beside faults
    /// and askings shared: one view and three, fine faults and not, resting
    /// and not, batched and not.
    #[test]
    fn no_write_is_lost_with_shared_opens() {
        let shared = || super::faults::CLOCK[super::faults::WRITING_SHARED].load(std::sync::atomic::Ordering::Relaxed);
        let before = shared();
        super::faults::OPEN_SHARED_IN_TEST.set(Some(true));
        writes_to_views_are_not_lost_fine::<1>(0, 1, false, false, false);
        writes_to_views_are_not_lost_fine::<3>(0, 1, false, false, false);
        writes_to_views_are_not_lost_fine::<1>(0, 1, false, false, true);
        writes_to_views_are_not_lost_fine::<3>(0, 1, false, false, true);
        writes_to_views_are_not_lost_fine::<3>(50, 1, true, false, true);
        writes_to_views_are_not_lost_fine::<3>(0, 2, true, false, true);
        super::faults::OPEN_SHARED_IN_TEST.set(None);
        assert!(shared() > before, "no write opened its guards shared");
    }

    /// [`writes_to_views_are_not_lost_with`], and with `hot` hot blocks held
    /// open ([`super::hot_unguarded`]).
    fn writes_to_views_are_not_lost_all<const VIEWS: usize>(rest: u64, port: u8, batched: bool, hot: bool) {
        writes_to_views_are_not_lost_fine::<VIEWS>(rest, port, batched, hot, false);
    }

    /// [`writes_to_views_are_not_lost_all`], and with `fine` the title's
    /// writes go to any 4 KiB of a block, opened by fine faults
    /// ([`super::guard_fine`]), and the part written must be among those the
    /// journal tells written since the last asking.
    fn writes_to_views_are_not_lost_fine<const VIEWS: usize>(rest: u64, port: u8, batched: bool, hot: bool, fine: bool) {
        writes_to_views_are_not_lost_runs::<VIEWS>(rest, port, batched, hot, fine, false);
    }

    /// [`writes_to_views_are_not_lost_fine`], and with `runs` blocks open in
    /// parts are made read-only whole a run at a time
    /// ([`super::fine_close_runs`]).
    fn writes_to_views_are_not_lost_runs<const VIEWS: usize>(rest: u64, port: u8, batched: bool, hot: bool, fine: bool, runs: bool) {
        writes_to_views_are_not_lost_gaps::<VIEWS>(rest, port, batched, hot, fine, runs, 0);
    }

    /// [`writes_to_views_are_not_lost_runs`], and the runs reach over up to
    /// `gaps` read-only blocks ([`super::close_gaps`]).
    #[allow(clippy::too_many_arguments)]
    fn writes_to_views_are_not_lost_gaps<const VIEWS: usize>(rest: u64, port: u8, batched: bool, hot: bool, fine: bool, runs: bool, gaps: usize) {
        static CLOCK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let set_hot = || {
            if hot {
                super::HOT_UNGUARDED_IN_TEST.set((2, 4));
                super::HOT_CLOCK_IN_TEST.set(Some(&CLOCK));
            }
        };
        let rest = std::time::Duration::from_micros(rest);
        // (The caller's `VICTORY_GUARD_FINE_GUESS` and
        // `VICTORY_GUARD_OPEN_SHARED`, for every thread.)
        // (And `VICTORY_GUARD_FINE_SHARDS`, `VICTORY_GUARD_FINE_PREDICT`.)
        let (guess, open_shared) = (super::faults::GUESS_IN_TEST.get(), super::faults::OPEN_SHARED_IN_TEST.get());
        let (shards, predict) = (super::FINE_SHARDS_IN_TEST.get(), super::PREDICT_IN_TEST.get());
        let set_extra = move || {
            super::faults::GUESS_IN_TEST.set(guess);
            super::faults::OPEN_SHARED_IN_TEST.set(open_shared);
            super::FINE_SHARDS_IN_TEST.set(shards);
            super::PREDICT_IN_TEST.set(predict);
        };
        const PAGES: usize = 12;
        const THREADS: usize = 8;
        // SAFETY: views of a section of our own.
        let (section, all): (usize, [usize; VIEWS]) = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (PAGES * PAGE) as u32,
                std::ptr::null(),
            );
            crate::title_memory_section(section as usize, (PAGES * PAGE) as u64, true);
            let all = std::array::from_fn(|_| {
                let at = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGES * PAGE).Value as usize;
                assert!(at != 0 && at.is_multiple_of(PAGE));
                super::title_memory_remapped(at, PAGES * PAGE);
                crate::title_memory_view(at, PAGES * PAGE, section as usize, 0);
                at
            });
            (section as usize, all)
        };
        let by_bits = std::sync::atomic::AtomicUsize::new(0);
        let port6 = |what: usize| super::PORT6[what].load(std::sync::atomic::Ordering::Relaxed);
        let port6_before = [super::P6_FAULTS, super::P6_GUARDS].map(port6);
        let past = std::sync::atomic::AtomicUsize::new(0);
        let title_beside = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|s| {
            if VIEWS > 1 {
                s.spawn(move || {
                    super::REST_IN_TEST.set(rest);
                    super::PORT_GUARD_IN_TEST.set(port == 1);
                    super::FINE_IN_TEST.set(Some(fine));
                    super::FINE_BATCH_IN_TEST.set(Some(runs));
                    super::CLOSE_GAPS_IN_TEST.set(Some(gaps));
                    set_hot();
                    set_extra();
                    let mut last = [0u64; VIEWS];
                    for round in 0..300usize {
                        let (page, asked) = (round * 5 % PAGES, round % VIEWS);
                        // SAFETY (all): a view of one page of the section,
                        // this thread's alone.
                        let one = unsafe {
                            MapViewOfFile(section as _, FILE_MAP_WRITE, 0, (page * PAGE) as u32, PAGE).Value as usize
                        };
                        assert_ne!(one, 0);
                        super::title_memory_remapped(one, PAGE);
                        crate::title_memory_view(one, PAGE, section, (page * PAGE) as u64);
                        unsafe { ((one + THREADS * 8) as *mut u64).write_volatile(round as u64) };
                        let (now, written) =
                            writes(all[asked] + page * PAGE, all[asked] + (page + 1) * PAGE, true).expect("a view");
                        let number = written.first().map_or(0, |w| w.1);
                        assert!(number > last[asked], "page {page}, through a new view: {number} is not after {}", last[asked]);
                        last[asked] = now.max(last[asked]);
                        {
                            let _changing = super::title_memory_remapping();
                            super::title_memory_unmapping(one, PAGE);
                            unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: one as *mut _ }) };
                        }
                        last = [last[asked]; VIEWS];
                    }
                });
            }
            for t in 0..THREADS {
                let (by_bits, past, title_beside) = (&by_bits, &past, &title_beside);
                s.spawn(move || {
                    super::REST_IN_TEST.set(rest);
                    super::PORT_GUARD_IN_TEST.set(port == 1 || port == 2 && t % 2 == 1);
                    super::HOT_IN_TEST.set(if rest.is_zero() { 0 } else { 20 });
                    super::FINE_IN_TEST.set(Some(fine));
                    super::FINE_BATCH_IN_TEST.set(Some(runs));
                    super::CLOSE_GAPS_IN_TEST.set(Some(gaps));
                    set_hot();
                    set_extra();
                    let mut last = [[0u64; PAGES]; VIEWS];
                    let mut seed = t as u64 * 7919 + 1;
                    let mut next = |n: usize| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (seed >> 33) as usize % n
                    };
                    for round in 0..500 {
                        if hot && t == 0 && round % 8 == 0 {
                            // The next frame.
                            CLOCK.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        let page = next(PAGES);
                        let from = page - next(page.min(3) + 1);
                        let to = page + 1 + next((PAGES - page).min(3));
                        // Written through one view, asked about at another.
                        let (through, asked) = (all[next(VIEWS)], next(VIEWS));
                        #[allow(unused_assignments)]
                        let mut how = 0;
                        let (at, last) = (all[asked], &mut last[asked]);
                        #[allow(unused_assignments)]
                        let mut part = 0usize;
                        // The part written must be told written since the
                        // last asking (`fine`).
                        let told = |since: u64, part: usize| {
                            !fine || super::parts_written(&[(at / PAGE + page, since)])[0] >> part & 1 != 0
                        };
                        if next(4) != 0 {
                            // As in the test above, or after a word of ours,
                            // or past the guard.
                            // (With `fine`, in any part of the block.)
                            part = if fine { next(16) } else { 0 };
                            let word = through + page * PAGE + part * 4096 + t * 8;
                            // SAFETY (both): as above.
                            // (Waited for: other tests hold changes of mapping.)
                            // (Some as a copy of the title's, or a store of it, does.)
                            if next(3) == 0
                                && super::put_beside(word / PAGE, 1, |delta| unsafe {
                                    (word.wrapping_add(delta) as *mut u64).write_volatile(3);
                                }) == super::Beside::Done
                            {
                                title_beside.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                let (now, written) = writes(at + from * PAGE, at + to * PAGE, true).expect("a view");
                                let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                                assert!(number > last[page], "page {page}, beside: {number} is not after {}", last[page]);
                                assert!(told(last[page], part), "page {page}, beside: part {part} not told");
                                for l in &mut last[from..to] {
                                    *l = now;
                                }
                                continue;
                            }
                            let reading = (next(3) == 0).then(super::title_memory_reading);
                            how = usize::from(reading.is_some());
                            let beside = reading.as_ref().and_then(|_| crate::inplace::beside(word, 8));
                            if let Some(to) = beside {
                                unsafe { (to as *mut u64).write_volatile(2) };
                                super::landed_beside(&[word / 4096], &[(word, 8)]);
                                past.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                assert_eq!(unsafe { (word as *const u64).read_volatile() }, 2, "put elsewhere");
                            } else {
                                how += 2;
                                if next(4) == 0 {
                                    super::writing(word, 8);
                                    how += 4;
                                }
                                unsafe { (word as *mut u64).write_volatile(1) };
                            }
                        } else {
                            // Nothing written: what is asked counts as before.
                            by_bits.fetch_add(
                                usize::from(super::published(at + from * PAGE, at + to * PAGE)),
                                std::sync::atomic::Ordering::Relaxed,
                            );
                            let (now, _) = writes(at + from * PAGE, at + to * PAGE, true).expect("a view");
                            for l in &mut last[from..to] {
                                *l = now;
                            }
                            continue;
                        }
                        if batched && next(2) == 0 {
                            // As a submission's guards in one go would: the
                            // range asked about, and another (of another
                            // view, or other pages of this one).
                            let other = if VIEWS > 1 {
                                (all[(asked + 1) % VIEWS] + from * PAGE, all[(asked + 1) % VIEWS] + to * PAGE)
                            } else {
                                let o = (page + PAGES / 2) % PAGES;
                                (at + o * PAGE, at + (o + 1) * PAGE)
                            };
                            super::guard_ahead(&[(at + from * PAGE, at + to * PAGE), other]);
                        }
                        let (now, written) = writes(at + from * PAGE, at + to * PAGE, true).expect("a view");
                        let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                        assert!(
                            number > last[page],
                            "{VIEWS} views, page {page}, through {:x} ({how}), asked at {:x}: {number} is not after {}",
                            through / PAGE + page,
                            at / PAGE + page,
                            last[page]
                        );
                        assert!(
                            told(last[page], part),
                            "{VIEWS} views, page {page}, through {:x} ({how}), asked at {:x}: part {part} not told",
                            through / PAGE + page,
                            at / PAGE + page,
                        );
                        for l in &mut last[from..to] {
                            *l = now;
                        }
                    }
                });
            }
        });
        assert!(by_bits.into_inner() > 0, "the bits answered none");
        if port != 0 {
            let after = [super::P6_FAULTS, super::P6_GUARDS].map(port6);
            assert!(after[0] > port6_before[0] && after[1] > port6_before[1], "port 6: no fault or guard under the shared lock");
        }
        assert!(past.into_inner() > 0, "nothing was put past the guards");
        assert!(title_beside.into_inner() > 0, "nothing of the title's was put in beside the guards");
        // (The view stays: at its address other tests' memory would be told
        // of these writes.)
    }

    /// A range of a placeholder with views in it is known whole, its holes
    /// among it, until something is mapped into one, unmapped from it or
    /// allocated there. A hole that is no placeholder's is asked about.
    #[test]
    fn holes_are_known_until_the_runtime_tells() {
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const BLOCKS: usize = 8;
        // SAFETY (all): a placeholder and a section of our own, which stay.
        let (at, section) = unsafe {
            let at = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                BLOCKS * PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (BLOCKS * PAGE) as u32, std::ptr::null());
            (at, section)
        };
        let map = |block: usize| unsafe {
            let to = at + block * PAGE;
            VirtualFree(to as *mut _, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
            let view = MapViewOfFile3(
                section,
                GetCurrentProcess(),
                to as *const _,
                (block * PAGE) as u64,
                PAGE,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            );
            assert_eq!(view.Value as usize, to);
            super::title_memory_remapped(to, PAGE);
        };
        map(1);
        map(5);
        assert!(super::placeholder(at / PAGE) && super::placeholder(at / PAGE + 7) && !super::placeholder(at / PAGE + 5));
        let end = at + BLOCKS * PAGE;
        let ask = |since: u64| -> (u64, Vec<usize>) {
            let (now, written) = writes(at, end, true).expect("a view");
            (now, written.into_iter().filter(|w| w.1 > since).map(|w| w.0 - at / PAGE).collect())
        };
        let (first, all) = ask(0);
        assert_eq!(all, (0..BLOCKS).collect::<Vec<_>>());
        assert!(super::published(at, end), "with its holes");
        // Written; mapped into; unmapped.
        unsafe { ((at + 5 * PAGE) as *mut u8).write_volatile(1) };
        assert!(!super::published(at, end));
        let (second, all) = ask(first);
        assert_eq!(all, [5]);
        map(2);
        assert!(!super::published(at, end));
        let (third, all) = ask(second);
        assert_eq!(all, [2]);
        unsafe { ((at + 2 * PAGE) as *mut u8).write_volatile(1) };
        let (fourth, all) = ask(third);
        assert_eq!(all, [2]);
        super::title_memory_unmapping(at + 5 * PAGE, PAGE);
        unsafe {
            let view = MEMORY_MAPPED_VIEW_ADDRESS { Value: (at + 5 * PAGE) as *mut _ };
            UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER);
        }
        let (fifth, all) = ask(fourth);
        assert_eq!(all, [5]);
        assert!(super::published(at, end));
        // Told of memory there, though there is none: asked about again.
        super::title_memory_allocated(at, PAGE);
        assert!(!super::published(at, end));
        let (_, all) = ask(fifth);
        assert_eq!(all, []);
        // A reservation of the ordinary kind is no placeholder.
        let plain = unsafe { VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert!(!super::placeholder(plain / PAGE));
        super::look_at_holes();
        assert!(!super::published(at, end), "block 0 stays asked about");
        assert!(super::published(at + PAGE, end), "the others are as they were");
        super::title_memory_unmapping(at, BLOCKS * PAGE);
    }

    /// Pages mapped into a placeholder, written and unmapped again, each by a
    /// thread of its own as the runtime does it, while others ask about all
    /// of it: what was written, and that a page came or went, is told to
    /// whoever asks after it, and blocks are known by their bits meanwhile.
    #[test]
    fn no_mapping_is_lost_between_askers() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const BLOCKS: usize = 12;
        // SAFETY (all): a placeholder and a section of our own, which stay.
        let (at, section) = unsafe {
            let at = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                BLOCKS * PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            for block in 0..BLOCKS - 1 {
                VirtualFree((at + block * PAGE) as *mut _, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
            }
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (BLOCKS * PAGE) as u32, std::ptr::null());
            (at, section as usize)
        };
        let end = at + BLOCKS * PAGE;
        let (stop, by_bits) = (AtomicBool::new(false), AtomicUsize::new(0));
        let number = |written: &[(usize, u64)], block: usize| written.iter().find(|w| w.0 == at / PAGE + block).map_or(0, |w| w.1);
        std::thread::scope(|s| {
            let mappers: Vec<_> = (0..4usize)
                .map(|t| {
                    let number = &number;
                    s.spawn(move || {
                        for round in 0..120 {
                            let block = t * 3 + round % 3;
                            let to = at + block * PAGE;
                            let (before, _) = writes(at, end, true).expect("a view");
                            unsafe {
                                let view = MapViewOfFile3(
                                    section as _,
                                    GetCurrentProcess(),
                                    to as *const _,
                                    (block * PAGE) as u64,
                                    PAGE,
                                    MEM_REPLACE_PLACEHOLDER,
                                    PAGE_READWRITE,
                                    std::ptr::null_mut(),
                                    0,
                                );
                                assert_eq!(view.Value as usize, to);
                                super::title_memory_remapped(to, PAGE);
                                (to as *mut u8).write_volatile(round as u8);
                            }
                            let (mapped, written) = writes(at, end, true).expect("a view");
                            assert!(number(&written, block) > before, "mapped and written: not told");
                            unsafe { ((to + 9) as *mut u8).write_volatile(round as u8) };
                            let (again, written) = writes(to, to + PAGE, true).expect("a view");
                            assert!(number(&written, block) > mapped, "written again: not told");
                            super::title_memory_unmapping(to, PAGE);
                            unsafe {
                                let view = MEMORY_MAPPED_VIEW_ADDRESS { Value: to as *mut _ };
                                assert_ne!(UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER), 0);
                            }
                            let _ = again;
                        }
                    })
                })
                .collect();
            for t in 0..3usize {
                let (stop, by_bits) = (&stop, &by_bits);
                s.spawn(move || {
                    let mut k = t;
                    while !stop.load(Ordering::Relaxed) {
                        k = (k * 5 + 3) % 64;
                        let (from, to) = (at + k % 6 * PAGE, end - k / 8 % 5 * PAGE);
                        by_bits.fetch_add(usize::from(super::published(from, to)), Ordering::Relaxed);
                        assert!(writes(from, to, true).is_some());
                    }
                });
            }
            let failed = mappers.into_iter().map(|m| m.join()).filter(Result::is_err).count();
            stop.store(true, Ordering::Relaxed);
            assert_eq!(failed, 0);
        });
        assert!(by_bits.into_inner() > 0, "the bits answered none");
        // All unmapped: known whole, and nothing but holes.
        writes(at, end, true).expect("a view");
        assert!(super::published(at, end));
        super::title_memory_unmapping(at, BLOCKS * PAGE);
    }

    /// A block's bit goes with everything that makes it the title's to write,
    /// or forgets it.
    #[test]
    fn bits_go_with_the_guard() {
        // SAFETY: a view of a section of our own, which stays.
        let at = unsafe {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (2 * PAGE) as u32, std::ptr::null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * PAGE).Value as usize
        };
        let end = at + 2 * PAGE;
        let takes: [&dyn Fn(); 4] = [
            &|| super::title_memory_remapped(at, PAGE),
            // SAFETY: the view.
            &|| unsafe { ((at + 8) as *mut u8).write_volatile(1) },
            &|| super::writing(at, 1),
            // (Told again, as of a view mapped there next: it is read-only.)
            &|| {
                super::title_memory_unmapping(at, PAGE);
                assert!(!super::published(at, end), "forgotten");
                super::title_memory_remapped(at, PAGE);
                let mut old = 0;
                // SAFETY: the view.
                unsafe { VirtualProtect(at as *const _, PAGE, PAGE_READWRITE, &mut old) };
            },
        ];
        for (i, take) in takes.iter().enumerate() {
            writes(at, end, true).expect("a view");
            assert!(super::published(at, end), "{i}");
            take();
            assert!(!super::published(at, end), "{i}");
            assert!(super::published(at + PAGE, end), "{i}: the other block");
        }
        super::title_memory_unmapping(at, 2 * PAGE);
    }

    /// A range's bits are all of its blocks', whatever lies beside them.
    #[test]
    fn bits_of_ranges() {
        static BITS: super::Bits = super::Bits::new();
        let blocks = [0usize, 1, 63, 64, 65, 127, 128, 200, 65535, 65536, 65537, 1 << 20, (1 << 31) - 1];
        for &b in &blocks {
            assert!(!BITS.all(b, b + 1));
            BITS.set(b);
            assert!(BITS.all(b, b + 1));
        }
        assert!(BITS.all(0, 2) && BITS.all(63, 66) && BITS.all(127, 129) && BITS.all(65535, 65538));
        assert!(!BITS.all(0, 3) && !BITS.all(62, 64) && !BITS.all(65534, 65536) && !BITS.all(5, 5));
        for b in 300..700 {
            BITS.set(b);
        }
        assert!(BITS.all(300, 700) && !BITS.all(299, 700) && !BITS.all(300, 701));
        BITS.clear(511);
        assert!(!BITS.all(300, 700) && BITS.all(300, 511) && BITS.all(512, 700));
        assert!(!BITS.all(1 << 40, (1 << 40) + 1), "outside the address space");
    }
}

// From ReTerryDavis/ReVIctory 9548f07ed
/// What a submission asks about together ([`ahead_gap`]).
#[cfg(test)]
mod near_tests {
    use super::*;
    use windows_sys::Win32::System::Memory::*;

    fn rng(seed: &mut u64, n: usize) -> usize {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 33) as usize % n.max(1)
    }

    #[test]
    fn ranges_in_another_are_left_out_and_no_others() {
        assert_eq!(not_in_another(vec![(5, 9), (1, 4), (5, 7), (1, 4), (2, 3), (6, 12), (12, 13)]), [(1, 4), (5, 9), (6, 12), (12, 13)]);
        let mut seed = 5;
        for _ in 0..2000 {
            let all: Vec<(usize, usize)> = (0..rng(&mut seed, 12))
                .map(|_| {
                    let a = rng(&mut seed, 30);
                    (a, a + 1 + rng(&mut seed, 9))
                })
                .collect();
            let kept = not_in_another(all.clone());
            assert!(all.iter().all(|r| kept.iter().any(|k| k.0 <= r.0 && r.1 <= k.1)), "{all:?} {kept:?}");
            assert!(kept.iter().all(|k| all.contains(k)));
            assert!(kept.iter().enumerate().all(|(i, k)| kept.iter().enumerate().all(|(j, o)| i == j || !(o.0 <= k.0 && k.1 <= o.1))));
        }
    }

    /// Copies of ranges of write-watched memory of two reservations, brought
    /// up to date by submissions that each refresh some of them, the title
    /// writing anywhere in between (also between the ranges, and what no
    /// submission has asked about for long): every refresh leaves its copy as
    /// the memory is. `lose`: the control, in which pages' marks are taken
    /// from the kernel without being noted. How many refreshes were wrong.
    fn rounds(near: bool, lose: bool, seed: u64) -> usize {
        const N: usize = 24 << 20;
        NEAR_IN_TEST.set(Some(near));
        // SAFETY: fresh reservations, given back at the end.
        let of = || unsafe { VirtualAlloc(std::ptr::null(), N, MEM_RESERVE | MEM_COMMIT | 0x20_0000, PAGE_READWRITE) } as usize;
        let memory = [of(), of()];
        assert!(memory.iter().all(|&m| m != 0));
        // Copies: their range, the bytes (one per 4 KiB), and per 64 KiB page
        // the asking it was taken after.
        struct Copy {
            at: usize,
            pages: usize,
            held: Vec<u8>,
            taken: Vec<u64>,
        }
        let mut seed = seed;
        let mut copies: Vec<Copy> = (0..40)
            .map(|_| {
                let pages = 1 + rng(&mut seed, 24);
                let first = rng(&mut seed, N / PAGE - pages);
                Copy { at: memory[rng(&mut seed, 2)] + first * PAGE, pages, held: vec![0; pages * 16], taken: vec![0; pages] }
            })
            .collect();
        let mut wrong = 0;
        for round in 1..120u32 {
            for _ in 0..1 + rng(&mut seed, 40) {
                let at = memory[rng(&mut seed, 2)] + rng(&mut seed, N / 4096) * 4096;
                // SAFETY: inside the reservations.
                unsafe { (at as *mut u8).write_volatile(1 + (round % 250) as u8) };
            }
            let some: Vec<usize> = (0..copies.len()).filter(|_| rng(&mut seed, 4) == 0).collect();
            let ranges: Vec<(usize, usize)> = some.iter().map(|&i| (copies[i].at, copies[i].at + copies[i].pages * PAGE)).collect();
            if lose {
                // SAFETY: as above.
                unsafe { ResetWriteWatch(memory[0] as *const _, N) };
            }
            ask_once(&ranges);
            for &i in &some {
                let c = &mut copies[i];
                let (now, notes) = writes(c.at, c.at + c.pages * PAGE, false).expect("write-watched");
                for (page, w) in notes {
                    let k = page - c.at / PAGE;
                    if w > c.taken[k] {
                        for part in 0..16 {
                            // SAFETY: as above.
                            c.held[k * 16 + part] = unsafe { ((c.at + k * PAGE + part * 4096) as *const u8).read_volatile() };
                        }
                        c.taken[k] = now;
                    }
                }
                // SAFETY: as above.
                let is = (0..c.pages * 16).all(|k| c.held[k] == unsafe { ((c.at + k * 4096) as *const u8).read_volatile() });
                wrong += usize::from(!is);
            }
            ask_once_end();
            ask_ahead_done();
        }
        NEAR_IN_TEST.set(None);
        for m in memory {
            // SAFETY: the reservations made above.
            unsafe { VirtualFree(m as *mut _, 0, MEM_RELEASE) };
        }
        wrong
    }

    #[test]
    fn what_lies_between_the_ranges_asked_about_is_found_by_whoever_refreshes_it() {
        for seed in 1..6 {
            assert_eq!(rounds(true, false, seed), 0, "seed {seed}");
            assert_eq!(rounds(false, false, seed), 0, "seed {seed}, as before");
        }
        assert!(rounds(true, true, 9) > 100, "the control");
    }
}

/// Renderer port #7 ([`port_journal`]): the journal's notes in parts.
#[cfg(test)]
mod port7_tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use windows_sys::Win32::System::Memory::*;

    fn rng(seed: &mut u64, n: usize) -> usize {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 33) as usize % n.max(1)
    }

    /// The parts of a range, its pieces, and what is read of it a part at a
    /// time or holding its parts, over ranges across the parts' bounds.
    #[test]
    fn parts_pieces_and_ranges_agree() {
        const P: usize = 1 << SHARD_SHIFT;
        assert_eq!(shards_of(0, 0), 0);
        assert_eq!(shards_of(0, 1), 1);
        assert_eq!(shards_of(P - 1, P + 1), 0b11);
        assert_eq!(shards_of(63 * P, 65 * P), 1 << 63 | 1);
        assert_eq!(shards_of(5, 5 + SHARDS * P), u64::MAX);
        assert_eq!(pieces(5, 5).map(Iterator::collect::<Vec<_>>), Some(Vec::new()));
        assert_eq!(
            pieces(P - 2, 2 * P + 3).map(Iterator::collect::<Vec<_>>),
            Some(vec![(P - 2, P), (P, 2 * P), (2 * P, 2 * P + 3)])
        );
        assert!(pieces(0, 1 << 40).is_none());
        let notes = Notes::new();
        let mut want: BTreeMap<usize, u64> = BTreeMap::new();
        let mut seed = 7;
        for n in 1..4000u64 {
            let page = rng(&mut seed, 70 * P);
            let mut held = notes.hold(shards_of_pages([page]), true);
            held.note(page, WHOLE, n);
            want.insert(page, n);
        }
        for _ in 0..500 {
            let first = rng(&mut seed, 70 * P);
            let last = first + rng(&mut seed, 3 * P);
            let expected: Vec<(usize, u64)> = want.range(first..last).map(|(&p, &w)| (p, w)).collect();
            assert_eq!(notes.range(first, last), expected, "{first}..{last} a part at a time");
            assert_eq!(notes.hold(shards_of(first, last), false).range(first, last), expected, "{first}..{last} held");
        }
        // The whole space: each part once.
        assert_eq!(notes.range(0, usize::MAX / 2), want.iter().map(|(&p, &w)| (p, w)).collect::<Vec<_>>());
        assert_eq!(notes.hold(u64::MAX, false).range(0, usize::MAX / 2).len(), want.len());
    }

    /// From edsuuu/VI-BR-PORT 89d663eb4: the parts of many pages, a part's
    /// lock kept across pages in it, are those asked page by page.
    #[test]
    fn parts_since_many_reuses_shards_and_matches_per_page() {
        const P: usize = 1 << SHARD_SHIFT;
        let notes = Notes::new();
        assert_eq!(notes.parts_since_many(&[]), Vec::<u16>::new());
        assert_eq!(parts_written(&[]), Vec::<u16>::new());
        let updates = [(2, 0b0011u16, 4u64), (3, 0b1100, 5), (P + 1, 0b0101, 6), (P + 2, WHOLE, 7), (3 * P + 9, 0b1000, 8)];
        for &(page, parts, now) in &updates {
            let mut held = notes.hold(shards_of_pages([page]), true);
            held.note(page, parts, now);
        }
        // Pages of one part in a row, runs across parts, and a part met
        // again after others.
        let query = [(2, 3), (2, 4), (3, 4), (P + 1, 5), (P + 2, 6), (3 * P + 9, 7), (3, 2), (P + 1, 6)];
        let expected: Vec<u16> = query.iter().map(|&(page, taken)| notes.read(shard_of(page)).parts_since(page, taken)).collect();
        assert_eq!(notes.parts_since_many(&query), expected);
    }

    /// Noted out of order (shared noters' numbers may come in any order): a
    /// page's note, and its parts', only go up.
    #[test]
    fn notes_only_go_up() {
        let mut s = Shard::new();
        assert_eq!(s.note(3, WHOLE, 9), 0);
        assert_eq!(s.note(3, 0b11, 5), 9);
        assert_eq!(s.written[&3], 9);
        assert_eq!(s.parts_since(3, 8), WHOLE, "all of it at 9");
        assert_eq!(s.note(3, 0b100, 12), 9);
        assert_eq!(s.parts_since(3, 9), 0b100);
        // An older whole note leaves the newer part as it is.
        assert_eq!(s.note(3, WHOLE, 10), 12);
        assert_eq!(s.parts_since(3, 10), 0b100);
        assert_eq!(s.parts_since(3, 9), WHOLE);
        assert_eq!(s.written[&3], 12);
    }

    /// Many threads note pages (holding their parts for writing, a number
    /// taken under them) and read ranges with a fresh number (holding their
    /// parts for reading), the parts taken in any mix: every reader sees
    /// every note of a lower number of its range's pages (what keeps a write
    /// from being lost), and nobody waits for ever. (A watchdog fails the
    /// test after 60 s.)
    #[test]
    fn a_fresh_number_sees_every_lower_note_and_nobody_deadlocks() {
        const P: usize = 1 << SHARD_SHIFT;
        const THREADS: usize = 8;
        const ROUNDS: usize = 3000;
        static NOTES: Notes = Notes::new();
        static NUMBER: AtomicU64 = AtomicU64::new(0);
        let (done, wait) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            // Per thread: what it noted (page, number) and what it read
            // (first, last, number, the notes read).
            type Read = (usize, usize, u64, Vec<(usize, u64)>);
            let logs: Vec<(Vec<(usize, u64)>, Vec<Read>)> = std::thread::scope(|s| {
                let all: Vec<_> = (0..THREADS)
                    .map(|t| {
                        s.spawn(move || {
                            let mut seed = t as u64 * 104_729 + 3;
                            let (mut noted, mut read) = (Vec::new(), Vec::new());
                            for _ in 0..ROUNDS {
                                let first = rng(&mut seed, 200 * P);
                                if rng(&mut seed, 2) == 0 {
                                    // A few pages, some far apart.
                                    let mut pages: Vec<usize> =
                                        (0..1 + rng(&mut seed, 6)).map(|_| first + rng(&mut seed, 3 * P)).collect();
                                    if rng(&mut seed, 4) == 0 {
                                        pages.push(rng(&mut seed, 200 * P));
                                    }
                                    let mut held = NOTES.hold(shards_of_pages(pages.iter().copied()), true);
                                    let now = NUMBER.fetch_add(1, Relaxed) + 1;
                                    for &p in &pages {
                                        held.note(p, WHOLE, now);
                                        noted.push((p, now));
                                    }
                                } else {
                                    let last = first + 1 + rng(&mut seed, 3 * P);
                                    let held = NOTES.hold(shards_of(first, last), false);
                                    let now = NUMBER.fetch_add(1, Relaxed) + 1;
                                    read.push((first, last, now, held.range(first, last)));
                                }
                            }
                            (noted, read)
                        })
                    })
                    .collect();
                all.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let mut by_page: std::collections::HashMap<usize, Vec<u64>> = Default::default();
            for (noted, _) in &logs {
                for &(p, n) in noted {
                    by_page.entry(p).or_default().push(n);
                }
            }
            by_page.values_mut().for_each(|v| v.sort_unstable());
            let mut checked = 0;
            for (_, read) in &logs {
                for (first, last, now, seen) in read {
                    let seen: std::collections::HashMap<usize, u64> = seen.iter().copied().collect();
                    for (&p, ns) in by_page.iter().filter(|(p, _)| (*first..*last).contains(*p)) {
                        // The highest note below the reader's number.
                        let below = ns.partition_point(|n| n < now);
                        if below > 0 {
                            let wanted = ns[below - 1];
                            let got = seen.get(&p).copied().unwrap_or(0);
                            assert!(got >= wanted, "page {p}: read {got} with number {now}, note {wanted} missed");
                            checked += 1;
                        }
                    }
                }
            }
            assert!(checked > 1000, "only {checked} checks");
            done.send(()).unwrap();
        });
        wait.recv_timeout(std::time::Duration::from_secs(60)).expect("the parts' holders deadlocked (or a check failed)");
    }

    /// The journal's functions themselves, with the switch on in all threads
    /// and in every other one (as in an A/B run): writers and askers of one
    /// region; a submission's one asking standing over another region, its
    /// thread writing there (told with `wrote` or found by its asking), and
    /// other threads asking about that region meanwhile. Whoever wrote a page
    /// before asking is told of that write.
    #[test]
    fn no_write_is_lost_with_port_7() {
        askers_and_a_submission(1);
        askers_and_a_submission(2);
    }

    /// `port`: 1, renderer port #7 on in all threads; 2, in every other.
    fn askers_and_a_submission(port: u8) {
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const PAGES: usize = 48;
        const HALF: usize = PAGES / 2;
        const THREADS: usize = 6;
        // SAFETY: a reservation of our own, freed at the end.
        let at = unsafe {
            VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert!(at != 0 && at.is_multiple_of(PAGE));
        let shared_before = PORT7[P7_SHARED_NOTES].load(Relaxed);
        let skipped_before = PORT7[P7_SKIPPED].load(Relaxed);
        std::thread::scope(|s| {
            // Writers and askers of the first half.
            for t in 0..THREADS {
                s.spawn(move || {
                    PORT_JOURNAL_IN_TEST.set(port == 1 || t % 2 == 0);
                    let mut last = [0u64; HALF];
                    let mut seed = t as u64 * 7919 + 1;
                    for _ in 0..2500 {
                        let page = rng(&mut seed, HALF);
                        let from = page - rng(&mut seed, page.min(8) + 1);
                        let to = page + 1 + rng(&mut seed, (HALF - page).min(8));
                        // SAFETY: committed memory of ours.
                        unsafe { ((at + page * PAGE + t * 8) as *mut u64).write_volatile(1) };
                        let (now, written) = writes(at + from * PAGE, at + to * PAGE, false).expect("write-watched");
                        let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                        assert!(number > last[page], "page {page}: {number} is not after {}", last[page]);
                        for l in &mut last[from..to] {
                            *l = now;
                        }
                        // Now and then a no-op of the standing asking's.
                        if rng(&mut seed, 16) == 0 {
                            wrote(at + page * PAGE, 8);
                            ask_ahead_done();
                        }
                    }
                });
            }
            // Askers of the second half that write nothing there: they take
            // the kernel's answers from the submission's thread.
            for t in 0..2 {
                s.spawn(move || {
                    PORT_JOURNAL_IN_TEST.set(port == 1 || t == 0);
                    let mut seed = t as u64 * 31 + 5;
                    for _ in 0..3000 {
                        let page = HALF + rng(&mut seed, HALF);
                        let to = (page + 1 + rng(&mut seed, 4)).min(PAGES);
                        let _ = writes(at + page * PAGE, at + to * PAGE, false);
                    }
                });
            }
            // The submission: writes pages of the second half, asks once over
            // all of it, writes more and tells `wrote`, reads everything from
            // the standing asking, ends it.
            s.spawn(move || {
                let mut last = [0u64; HALF];
                let mut seed = 99;
                for round in 0..400 {
                    PORT_JOURNAL_IN_TEST.set(port == 1 || round % 2 == 0);
                    let before: Vec<usize> = (0..3).map(|_| rng(&mut seed, HALF)).collect();
                    for &p in &before {
                        // SAFETY: committed memory of ours.
                        unsafe { ((at + (HALF + p) * PAGE) as *mut u64).write_volatile(round) };
                    }
                    let ranges: Vec<(usize, usize)> =
                        (0..4).map(|k| (at + (HALF + k * 6) * PAGE, at + (HALF + k * 6 + 6) * PAGE)).collect();
                    ask_once(&ranges);
                    let told = rng(&mut seed, HALF);
                    // SAFETY: committed memory of ours.
                    unsafe { ((at + (HALF + told) * PAGE + 64) as *mut u64).write_volatile(round) };
                    wrote(at + (HALF + told) * PAGE + 64, 8);
                    let mut read: Vec<usize> = before.iter().copied().chain([told]).collect();
                    read.sort_unstable();
                    read.dedup();
                    for p in read {
                        let (now, written) =
                            writes(at + (HALF + p) * PAGE, at + (HALF + p + 1) * PAGE, false).expect("write-watched");
                        let number = written.iter().find(|w| w.0 == at / PAGE + HALF + p).map_or(0, |w| w.1);
                        assert!(number > last[p], "round {round}, page {p}: {number} is not after {}", last[p]);
                        last[p] = now;
                    }
                    ask_ahead_done();
                    ask_once_end();
                }
            });
        });
        assert!(PORT7[P7_SHARED_NOTES].load(Relaxed) > shared_before, "the shared notings ran");
        assert!(PORT7[P7_SKIPPED].load(Relaxed) > skipped_before, "needless takings alone were left out");
        // SAFETY: the reservation made above.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }
}

#[cfg(test)]
mod rearm_tests {
    use super::*;
    use std::sync::atomic::Ordering::Relaxed;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_READWRITE,
        VirtualAlloc, VirtualFree, VirtualQuery,
    };

    /// A committed page is guarded again; one that is not committed any more is
    /// not, and that is counted, as is a fault that gave no address.
    #[test]
    fn a_page_that_cannot_be_guarded_again_is_counted() {
        // SAFETY: a fresh page of our own.
        let page = unsafe { VirtualAlloc(std::ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(page, 0);
        let before = NOT_REARMED.load(Relaxed);
        assert!(rearm_guard(Some(page)));
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: a valid out pointer of the right size.
        assert_ne!(unsafe { VirtualQuery(page as *const _, &mut info, size_of_val(&info)) }, 0);
        assert_ne!(info.Protect & PAGE_GUARD, 0, "a committed page is guarded again");
        // SAFETY: our page; decommitted, it is reserved and not committed.
        unsafe { VirtualFree(page as *mut _, 4096, MEM_DECOMMIT) };
        assert!(!rearm_guard(Some(page)), "a page that is not committed cannot be guarded");
        assert!(!rearm_guard(None), "a fault that gave no address");
        assert_eq!(NOT_REARMED.load(Relaxed), before + 2);
        // SAFETY: our allocation.
        unsafe { VirtualFree(page as *mut _, 0, MEM_RELEASE) };
    }
}

#[cfg(test)]
mod blocks_all_tests {
    use super::Blocks;

    /// `Blocks::all` answers as counting the range block by block did, across words and
    /// pieces. From tshadofr/Leila aa1c8154b (patch 0029).
    #[test]
    fn all_is_the_count_of_the_range() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let span = Blocks::IN_PIECE * 2 + 300;
        for round in 0..40 {
            let set = Blocks::new();
            let start = Blocks::IN_PIECE - 150;
            let hole = next() as usize % (span * 2);
            for block in start..start + span {
                if block != start + hole && (round % 7 != 0 || next() % 50 != 0) {
                    set.insert(block);
                }
            }
            for _ in 0..200 {
                let a = start.saturating_sub(70) + next() as usize % (span + 140);
                let b = a + next() as usize % 300;
                let counted = set.range(a..b).count() == b - a;
                assert_eq!(set.all(a, b), counted, "round {round}, [{a}, {b})");
            }
        }
        assert!(Blocks::new().all(5, 5));
        assert!(!Blocks::new().all(5, 6));
    }
}

#[cfg(test)]
mod quiet_tests {
    use super::*;

    /// What [`nothing_new`]'s walk answers of the notes of `[first, last)`
    /// for a copy that took `taken` (from `first` on) and `ranged`.
    fn walked(notes: &BTreeMap<usize, u64>, first: usize, last: usize, taken: &[u64], ranged: u64) -> bool {
        (ranged != 0 || taken.iter().all(|&at| at != 0)) && notes.range(first..last).all(|(&page, &write)| write <= taken[page - first].max(ranged))
    }

    /// The highest note of the groups of `[first, last)`, as [`QUIET`] keeps
    /// them (here with no other group sharing a slot).
    fn most(notes: &BTreeMap<usize, u64>, first: usize, last: usize) -> u64 {
        let (a, b) = ((first >> QUIET_SHIFT) << QUIET_SHIFT, (((last - 1) >> QUIET_SHIFT) + 1) << QUIET_SHIFT);
        notes.range(a..b).map(|(_, &w)| w).max().unwrap_or(0)
    }

    #[test]
    fn the_quiet_groups_say_yes_only_where_the_walk_does() {
        // A small generator of its own: the same cases every run.
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        let (mut yes, mut walked_yes) = (0, 0);
        for _ in 0..20_000 {
            let mut notes = BTreeMap::new();
            for _ in 0..next(12) {
                notes.insert(next(96) as usize, 1 + next(40));
            }
            let first = next(80) as usize;
            let last = first + 1 + next(16) as usize;
            let taken: Vec<u64> = (first..last).map(|_| if next(8) == 0 { 0 } else { next(48) }).collect();
            let ranged = if next(2) == 0 { 0 } else { next(48) };
            let walk = walked(&notes, first, last, &taken, ranged);
            let quiet = quiet_holds(&taken, ranged, || Some(most(&notes, first, last)));
            assert!(!quiet || walk, "notes {notes:?} [{first}, {last}) taken {taken:?} ranged {ranged}");
            yes += usize::from(quiet);
            walked_yes += usize::from(walk);
        }
        // (It answers a good part of what the walk says yes to.)
        assert!(yes * 4 > walked_yes, "{yes} of {walked_yes}");
    }

    #[test]
    fn a_copy_that_never_took_a_page_is_never_told_quiet() {
        assert!(!quiet_holds(&[3, 0, 5], 0, || Some(0)));
        assert!(quiet_holds(&[3, 0, 5], 4, || Some(4)));
        assert!(!quiet_holds(&[3, 4, 5], 0, || Some(4)));
        assert!(quiet_holds(&[4, 4, 5], 0, || Some(4)));
        // Too many groups to look at: the walk answers.
        assert!(!quiet_holds(&[9], 9, || None));
    }

    #[test]
    fn a_note_raises_its_group_and_only_goes_up() {
        // A group no other test's memory lies in, most likely; the number
        // only goes up whoever else notes there.
        let page = ((0x7a5 << 16) | 0x3c4d) << QUIET_SHIFT;
        quiet_note(page, 1_000_000_000);
        quiet_note(page + 3, 5);
        assert!(quiet_most(page, page + 1).unwrap() >= 1_000_000_000);
        assert!(quiet_most(page, page + (QUIET_MOST << QUIET_SHIFT) + 1).is_none());
        // Taken before that note: not quiet. (Taken at or after it, quiet
        // unless another test noted higher there since.)
        assert!(!quiet_says(page, page + 1, &[999_999_999], 999_999_999));
        assert!(!quiet_says(page, page + 1, &[], u64::MAX), "a copy without the range's notes");
    }

    #[test]
    fn what_a_submission_holds_covers_what_its_asking_asks() {
        let p = PAGE;
        // Two ranges 3 pages apart with a gap of 8 are asked together, the
        // pages between too: held as one. One 20 pages off stands alone.
        let ranges = [(10 * p + 5, 12 * p), (15 * p, 16 * p + 1), (40 * p, 41 * p), (0, 0)];
        assert_eq!(held_pages_within(&ranges, 8), vec![(10, 17), (40, 41)]);
        // Touching ranges are one hold (`Askings` takes ranges apart).
        assert_eq!(held_pages_within(&[(0, p), (p, 2 * p)], 0), vec![(0, 2)]);
        // Every run `ask_ahead` makes of the pieces lies in one hold.
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        for _ in 0..2000 {
            let gap = next(10) as usize;
            let ranges: Vec<(usize, usize)> = (0..1 + next(12))
                .map(|_| {
                    let a = next(400) as usize * p / 3;
                    (a, a + 1 + next(6 * p as u64) as usize)
                })
                .collect();
            let held = held_pages_within(&ranges, gap);
            let mut pieces: Vec<(usize, usize)> = ranges.iter().map(|&(s, e)| (s / p, e.div_ceil(p))).collect();
            pieces.sort_unstable();
            let mut i = 0;
            while i < pieces.len() {
                let (first, mut last) = pieces[i];
                let mut k = i + 1;
                while k < pieces.len() && pieces[k].0 <= last + gap {
                    last = last.max(pieces[k].1);
                    k += 1;
                }
                assert!(held.iter().any(|&(a, b)| a <= first && last <= b), "run [{first}, {last}) of {ranges:?} not in {held:?}");
                i = k;
            }
            assert!(held.windows(2).all(|w| w[0].1 < w[1].0), "{held:?}");
        }
    }

    #[test]
    fn a_shard_note_raises_the_quiet_group() {
        let page = ((0x6b1 << 16) | 0x2f19) << QUIET_SHIFT;
        let mut shard = Shard::new();
        shard.note(page + 5, WHOLE, 2_000_000_000);
        assert!(quiet_most(page, page + 16).unwrap() >= 2_000_000_000);
    }
}

#[cfg(test)]
mod guard_early_tests {
    use super::guard_ahead_early;

    /// A guarding begun on its thread ([`super::guard_early`]) is waited for
    /// to its end, one after the other on the same thread, a panicking one
    /// included (none here: no ranges of view memory).
    #[test]
    fn a_guarding_begun_early_is_waited_for() {
        for n in 0..20 {
            let ranges: Vec<(usize, usize)> = (0..n).map(|i| (i << 20, (i << 20) + 4096)).collect();
            guard_ahead_early(ranges).wait();
        }
    }
}

#[cfg(test)]
mod empty_fast_tests {
    use super::*;
    use windows_sys::Win32::System::Memory::*;

    /// [`nothing_for_the_kernel`] says so only where neither part of an
    /// asking would call the kernel: no range left, or one alone that this
    /// thread's kernel refused (answered without a call).
    #[test]
    fn only_an_asking_with_nothing_for_the_kernel_is_skipped() {
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        assert!(nothing_for_the_kernel(&[]));
        assert!(nothing_for_the_kernel(&[(0x1_0000, 0x1_0000)]), "empty ranges ask nothing");
        // SAFETY: reservations of our own, freed at the end.
        let watched =
            unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
        // SAFETY: as above.
        let plain = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert!(watched != 0 && plain != 0);
        assert!(!nothing_for_the_kernel(&[(watched, watched + PAGE)]), "one watched range is asked");
        assert!(!nothing_for_the_kernel(&[(watched, watched + PAGE), (watched + 2 * PAGE, watched + 3 * PAGE)]));
        // Refused by the kernel on this thread: then answered without a call.
        let (first, last) = (plain / PAGE, plain / PAGE + 1);
        assert!(kernel_written(first, last).is_none(), "not write-watched");
        assert_eq!(nothing_for_the_kernel(&[(plain, plain + PAGE)]), keep_refusals());
        // Two ranges go to the kernel together, refused alone or not.
        assert!(!nothing_for_the_kernel(&[(plain, plain + PAGE), (watched, watched + PAGE)]));
        // SAFETY: ours, nothing else uses them.
        unsafe {
            VirtualFree(watched as *mut _, 0, MEM_RELEASE);
            VirtualFree(plain as *mut _, 0, MEM_RELEASE);
        }
    }
}

/// Refresh stamps (`VICTORY_REFRESH_STAMPS`): what a stamp may say is what
/// the journal would. From Biskwit/VIctory-reloaded 9d4a6d25c1 (via
/// bymsec/victory-rx580 64354d81ab), with the count of notes kept here.
#[cfg(test)]
mod stamp_tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    /// A stamp set to offsets `[from, to)` by a look that no note came after.
    fn set(stamp: &Stamp, from: usize, to: usize) {
        stamp.registered.store(true, Ordering::Relaxed);
        stamp.word.store(0, Ordering::Relaxed);
        let since = stamp.begin().expect("registered");
        stamp.extend(since, from, to);
        assert!(stamp.covers(from, to));
    }

    /// A note of a page takes from a copy's stamp what the stamp said, if
    /// the stamp holds some of the page's bytes, and leaves other stamps
    /// (and the same stamp, of other bytes) alone; the notes themselves are
    /// as without stamps.
    #[test]
    fn a_note_takes_from_a_stamp_only_what_it_touches() {
        let [one, two]: [&'static Stamp; 2] = [Box::leak(Box::default()), Box::leak(Box::default())];
        let mut s = Shard::new();
        // A copy that begins inside page 10 and ends inside page 13, and one
        // of pages 20 to 22.
        let (a, b) = (10 * PAGE + 0x100, 20 * PAGE);
        for (stamp, base, pages) in [(one, a, 10..14), (two, b, 20..23)] {
            for page in pages {
                s.holders.entry(page).or_default().push(Holder { stamp: std::ptr::from_ref(stamp), base });
            }
        }
        set(one, 0, 3 * PAGE);
        set(two, PAGE, 2 * PAGE);
        assert_eq!(s.note(22, WHOLE, 5), 0);
        assert!(two.covers(PAGE, 2 * PAGE), "page 22 is beside its bytes");
        s.note(30, WHOLE, 6);
        assert!(one.covers(0, 3 * PAGE) && two.covers(PAGE, 2 * PAGE), "a page nobody holds");
        s.note(21, 0b1, 7);
        assert!(!two.covers(PAGE, PAGE + 1), "a part of page 21");
        s.note(10, WHOLE, 8);
        assert!(!one.covers(0, 1), "the copy's first page, which begins before it");
        // Bytes of its last page only: the page before them is beside them.
        set(one, 3 * PAGE - 0x100, 3 * PAGE + 16);
        s.note(12, WHOLE, 9);
        assert!(one.covers(3 * PAGE - 0x100, 3 * PAGE + 16));
        s.note(13, WHOLE, 10);
        assert!(!one.covers(3 * PAGE - 0x100, 3 * PAGE));
        assert_eq!(s.note(21, WHOLE, 11), 7);
        assert_eq!(s.parts_since(21, 10), WHOLE);
    }

    /// A stamp joins what it holds to a range that touches it, and else
    /// holds the newer; it takes nothing while its copy is not registered.
    #[test]
    fn a_stamp_joins_ranges_that_touch() {
        let stamp = Stamp::default();
        assert!(stamp.begin().is_none(), "not registered");
        stamp.extend(0, 0, 100);
        assert!(!stamp.covers(0, 1), "not registered");
        stamp.registered.store(true, Ordering::Relaxed);
        let since = stamp.begin().unwrap();
        stamp.extend(since, 0, 100);
        stamp.extend(since, 100, 300);
        assert!(stamp.covers(0, 300));
        stamp.extend(since, 50, 60);
        assert!(stamp.covers(0, 300));
        stamp.extend(since, 400, 500);
        assert!(stamp.covers(400, 500) && !stamp.covers(0, 1));
        assert!(!stamp.covers(399, 401));
    }

    /// A look begun before a note it did not see sets nothing, whenever the
    /// note is counted: before the look would set the stamp, or after (then
    /// it clears it).
    #[test]
    fn a_look_begun_before_a_note_sets_nothing() {
        let stamp = Stamp::default();
        stamp.registered.store(true, Ordering::Relaxed);
        // Counted before the look sets it.
        let since = stamp.begin().unwrap();
        stamp.take(0, PAGE);
        stamp.extend(since, 0, PAGE);
        assert!(!stamp.covers(0, 1), "set under an older count");
        // Counted after: cleared.
        let since = stamp.begin().unwrap();
        stamp.extend(since, 0, PAGE);
        assert!(stamp.covers(0, PAGE));
        stamp.take(PAGE - 1, 2 * PAGE);
        assert!(!stamp.covers(0, 1));
        // A note beside what it holds counts too: a look under way of those
        // bytes sets nothing, what is held stays.
        stamp.extend(stamp.begin().unwrap(), 0, PAGE);
        let since = stamp.begin().unwrap();
        stamp.take(PAGE, 2 * PAGE);
        assert!(stamp.covers(0, PAGE));
        stamp.extend(since, PAGE, 2 * PAGE);
        assert!(!stamp.covers(PAGE, PAGE + 1));
    }

    /// Looks on two threads, each reading a journal (one note's number) and
    /// stamping on a yes, while notes come: once a note is in and counted,
    /// no stamp holds its page until the copy has taken it again.
    #[test]
    fn looks_beside_notes_leave_no_stale_stamp() {
        let stamp: &'static Stamp = Box::leak(Box::default());
        stamp.registered.store(true, Ordering::Relaxed);
        // The newest note of the page, and the number the copy took it at.
        let (newest, taken) = (AtomicU64::new(1), AtomicU64::new(1));
        let stop = AtomicBool::new(false);
        struct Stop<'a>(&'a AtomicBool);
        impl Drop for Stop<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Relaxed);
            }
        }
        std::thread::scope(|s| {
            let _stop = Stop(&stop);
            for _ in 0..2 {
                let (newest, taken, stop) = (&newest, &taken, &stop);
                s.spawn(move || {
                    while !stop.load(Ordering::Relaxed) {
                        // As `nothing_new`: the count, then the journal.
                        let Some(since) = stamp.begin() else { continue };
                        let took = taken.load(Ordering::SeqCst);
                        if newest.load(Ordering::SeqCst) <= took {
                            stamp.extend(since, 0, PAGE);
                        }
                        std::thread::yield_now();
                    }
                });
            }
            for round in 0..2000u64 {
                // The copy takes the page as it is now.
                taken.store(newest.load(Ordering::SeqCst), Ordering::SeqCst);
                let mut stamped = false;
                for _ in 0..1_000_000 {
                    if stamp.covers(0, PAGE) {
                        stamped = true;
                        break;
                    }
                    std::thread::yield_now();
                }
                assert!(stamped, "round {round}: never stamped");
                // A note: in first, then counted (`Shard::note`).
                newest.fetch_add(1, Ordering::SeqCst);
                stamp.take(0, PAGE);
                for _ in 0..50 {
                    assert!(!stamp.covers(0, 1), "round {round}: stamped after the note");
                    std::thread::yield_now();
                }
            }
        });
    }

    /// A copy's stamp is in the index of every page it holds once
    /// registered, and out of it, saying nothing, once unregistered; a copy
    /// too big for a stamp is never registered. Notes made with the journal
    /// alone or shared (renderer port #7) take it alike.
    #[test]
    fn registered_stamps_are_taken_by_notes_and_unregistered_ones_leave_the_index() {
        let stamp: &'static Stamp = Box::leak(Box::default());
        // Far from any test's memory.
        let (start, end) = ((1 << 45) + 3 * PAGE + 10, (1 << 45) + 6 * PAGE);
        stamp_register(stamp, start, end);
        assert!(stamp.registered());
        let ours = |page: usize| {
            journal().notes.read(shard_of(page)).holders.get(&page).is_some_and(|h| h.iter().any(|h| std::ptr::eq(h.stamp, stamp)))
        };
        assert!((start / PAGE..end.div_ceil(PAGE)).all(ours));
        assert!(!ours(start / PAGE - 1) && !ours(end.div_ceil(PAGE)));
        let stamped = || {
            stamp.extend(stamp.begin().unwrap(), 0, end - start);
            assert!(stamp.covers(0, end - start));
        };
        // Alone.
        stamped();
        {
            let mut j = journal_mut();
            let now = next_asking();
            j.notes.note(start / PAGE + 1, WHOLE, now);
        }
        assert!(!stamp.covers(0, 1));
        // Shared, the page's part held.
        stamped();
        note_shared(&[(end.div_ceil(PAGE) - 1, 0b10)]);
        assert!(!stamp.covers(0, 1));
        // A page beside it.
        stamped();
        note_shared(&[(end.div_ceil(PAGE), WHOLE)]);
        assert!(stamp.covers(0, end - start));
        stamp_unregister(stamp, start, end);
        assert!(!stamp.registered() && !stamp.covers(0, 1) && stamp.begin().is_none());
        assert!(!(start / PAGE..end.div_ceil(PAGE)).any(ours));
        stamp_register(stamp, start, start + STAMP_MOST + 1);
        assert!(!stamp.registered());
    }

    /// What the standing asking holds is known while it stands, and not
    /// once it ends (a step of ours wrote title memory where nobody told the
    /// journal), nor after another asking stands.
    #[test]
    fn the_standing_asking_holds_its_ranges_until_it_ends() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        // SAFETY: a write-watched allocation of the test's, never given back.
        let p = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
        assert_ne!(p, 0);
        let mut held = false;
        for _ in 0..1000 {
            let _one = SUBMITTING.lock().unwrap_or_else(|e| e.into_inner());
            ask_once(&[(p, p + 2 * PAGE)]);
            let stood = standing();
            if !stood.holds(p, p + 2 * PAGE) {
                // (A test beside ended it.)
                continue;
            }
            assert!(!stood.holds(p, p + 3 * PAGE), "more than was asked");
            ask_once(&[(p, p + 2 * PAGE)]);
            assert!(!stood.holds(p, p + PAGE), "another asking stands");
            let again = standing();
            ask_once_end();
            assert!(!again.holds(p, p + PAGE), "the asking ended");
            assert!(!journal_whole(p, p + PAGE, &again));
            held = true;
            break;
        }
        assert!(held);
    }
}
