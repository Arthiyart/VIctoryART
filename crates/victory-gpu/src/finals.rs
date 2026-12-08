//! Streamed chunks final from their placement to their release (`VICTORY_FINALS=1`, off by
//! default; `VICTORY_FINALS_CHECK=1` the same with a check).
//!
//! From Voidopcode/Vilocity c850f3510f (Voidopcode, GPL-3.0-or-later, its `native/` tree:
//! `vilocity-gpu/src/finals.rs`, `shadow.rs`, `watch.rs`, `land.rs`, `list.rs`; there
//! `VILOCITY_STREAMED_FINAL`), with the same mechanism in hybrid2391/jaxe (MrEikka, GPL-3.0,
//! `jaxe-gpu/src/finals.rs`, `streamed.rs`), adapted to this tree. Vilocity's 6d23dc0fff and its
//! required fix 513182333a make the write-combined heap final too; that part is not here (see
//! below).
//!
//! **What the title says.** A streamed resource's physical chunks are written by its loader, then
//! the resource is placed: every store's place function ends with the pager's write-back of the
//! map's physical chunks, the title's own point at which they are final. A chunk goes back to the
//! pager through its free of one chunk or a map's release, and can be handed out again at once.
//! `victory-loader`'s `pager_hooks` detours the three (hash-checked) and tells [`placed`] and
//! [`released`]: a placement makes each chunk's range final with a generation no other range has
//! had (in place of any final range it overlaps), a release ends it. Ranges are kept at their
//! window-B address (the one the GPU is given, which host copies are keyed by); a write of ours
//! at a window-A address meets them there too.
//!
//! **What is done with it, and why it is exact.** A host copy (`crate::shadow::Shadow`) holds,
//! per final range, the parts it holds at that range's generation ([`Held`]). A part is held
//! only once the ordinary refresh has said, with nothing asked, that it would copy nothing there
//! (`Shadow::nothing_new`'s answer), with every block of it known clean by its bit (`watch`'s
//! published blocks: read-only by our hand since an asking noted every earlier write in the
//! journal), and with the final ranges over it the same before that look and after it
//! ([`mark`]). From then on a refresh of a range that lies wholly in final ranges whose parts the
//! copy holds is not made at all: no lock of the copy, no journal, no asking ([`skip`]).
//!
//! It is the ordinary refresh's own answer, kept: what could make that answer change is a write
//! (the title's or ours) or a change of mapping, and each of those ends what is final there
//! *before* the bytes change:
//! - every clearing of a block's published bit (`watch`'s `Bits::clear`, [`unpublished`]): a
//!   guard opened for a write, ours or the title's (the fault handler, a kernel read's notice,
//!   our writes' `watch::writing`), bytes put beside a guard (`put_beside`), a page's other views
//!   left not clean, a block forgotten at a remap, an unmapping or a free. The bit is cleared
//!   ahead of the protection's change, so ahead of any write through that address;
//! - and, though each of those also clears the bit, our own writes' notices and the changes of
//!   mapping directly ([`written`], [`remapped`]): `watch::writing`, `kernel_writing`,
//!   `title_memory_written`, `landing`, `wrote`, `owner_wrote`, `put_beside_parts`,
//!   `opened_for_writing`, `told`, `landed_beside`, `landed_at`, `views_mapped`,
//!   `title_memory_remapped`, `_unmapping`, `_freed`, `_splitting`, `_allocated`, `_remapping_of`;
//!   `host::copy_mapped` / `copy_mapped_now` / `write_mapped` (the title's copies at submission,
//!   texture read-backs, shader writes merged back, compacted-size answers), the queue's value
//!   writes (fences, timestamps, query results), buffer read-backs, the CopyMemory fallback,
//!   `titlewrite::put`, landings beside the guards (`land::piece_at`), the card's blocks put back
//!   (`gpu_owned::put_back`), DirectStorage's writes through our own view of physical pages
//!   (`xmem::pages_writing`, ahead of the write) and the XG texture copies.
//!
//! A part never held, or a range partly outside final ranges, is refreshed as before. A copy
//! is copied once per generation in the sense that its first refresh in a generation is the
//! ordinary one, which copies what was written.
//!
//! **Not done here.** Vilocity's write-combined heap (6d23dc0fff + 513182333a): its buffers are
//! write-watched memory, not guarded views, so no published bit speaks for them and nothing of
//! this module would hold them; making them final needs the heap's lock/unlock hooks and the
//! fix's per-write generations, and the write watch then not asked for memory the kernel watches
//! is not exact in this tree without more (left for another round).
//!
//! `VICTORY_FINALS_CHECK=1`: as `VICTORY_FINALS=1`, and each held part's title bytes are
//! checksummed when it is held and again, at most once a frame per copy, whenever a refresh of
//! it is skipped; a difference while its range is still final is counted (expected 0) and said
//! for the first few. The line once a minute ([`line`]): final ranges now, placements and
//! releases, ranges ended by cause, parts held, refreshes skipped (askings saved) and their
//! bytes, checks and mismatches.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, RwLock};

/// The pager's windows, as the title's globals hold them at a call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Windows {
    /// Window A's base (the CPU's).
    pub cpu: usize,
    /// The bytes of each window.
    pub size: usize,
    /// Window B's base (the GPU's).
    pub gpu: usize,
}

impl Windows {
    /// The address the GPU is given for title address `at`: moved from window A to window B, as
    /// the title does; else itself.
    fn bound(&self, at: usize) -> usize {
        if at >= self.cpu && at - self.cpu < self.size { at - self.cpu + self.gpu } else { at }
    }
}

/// The windows last told: our own writes into window A are found at their window-B address.
static WINDOWS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];

fn note_windows(w: Windows) {
    WINDOWS[0].store(w.cpu, Relaxed);
    WINDOWS[2].store(w.gpu, Relaxed);
    WINDOWS[1].store(w.size, Relaxed);
}

/// The window-B address of title address `at` if it lies in window A.
fn alias(at: usize) -> Option<usize> {
    let w = Windows { cpu: WINDOWS[0].load(Relaxed), size: WINDOWS[1].load(Relaxed), gpu: WINDOWS[2].load(Relaxed) };
    let bound = w.bound(at);
    (w.size != 0 && bound != at).then_some(bound)
}

fn switch(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v.trim() == "1")
}

/// `VICTORY_FINALS_CHECK=1` (which also turns finals on). Read once.
fn check_asked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| switch("VICTORY_FINALS_CHECK"))
}

/// `VICTORY_FINALS=1` or `VICTORY_FINALS_CHECK=1`. Read once.
fn asked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| switch("VICTORY_FINALS") || check_asked())
}

/// The pager's three functions are detoured (`victory-loader`'s `pager_hooks`).
static HOOKED: AtomicBool = AtomicBool::new(false);

/// Called once the pager is detoured.
pub fn hooked() {
    HOOKED.store(true, Relaxed);
}

/// Whether parts are held and refreshes skipped.
#[inline]
fn on() -> bool {
    if cfg!(test) {
        return true;
    }
    HOOKED.load(Relaxed) && asked()
}

/// A final range: title addresses `[start, end)`, at the address the GPU is given.
struct Final {
    start: usize,
    end: usize,
    /// No other range has had it.
    generation: u64,
}

/// Final ranges by start; they never overlap.
static FINALS: RwLock<BTreeMap<usize, Arc<Final>>> = RwLock::new(BTreeMap::new());
/// The lowest start and the highest end any final range had (never narrowed): most ranges asked
/// about lie outside, and are answered without a lock.
static SPAN: [AtomicUsize; 2] = [AtomicUsize::new(usize::MAX), AtomicUsize::new(0)];
static GENERATION: AtomicU64 = AtomicU64::new(1);

fn finals() -> std::sync::RwLockReadGuard<'static, BTreeMap<usize, Arc<Final>>> {
    FINALS.read().unwrap_or_else(|e| e.into_inner())
}

fn finals_mut() -> std::sync::RwLockWriteGuard<'static, BTreeMap<usize, Arc<Final>>> {
    FINALS.write().unwrap_or_else(|e| e.into_inner())
}

/// Whether `[from, to)` may share a byte with a final range. No lock.
#[inline]
pub(crate) fn touches(from: usize, to: usize) -> bool {
    from < to && from < SPAN[1].load(Relaxed) && to > SPAN[0].load(Relaxed)
}

/// The final ranges sharing a byte with `[from, to)`, in address order.
fn overlapping(map: &BTreeMap<usize, Arc<Final>>, from: usize, to: usize) -> Vec<Arc<Final>> {
    // Ranges do not overlap, so their ends rise with their starts.
    let mut v: Vec<Arc<Final>> = map.range(..to).rev().take_while(|(_, f)| f.end > from).map(|(_, f)| f.clone()).collect();
    v.reverse();
    v
}

/// Why final ranges stopped being final (counted).
#[derive(Clone, Copy)]
#[repr(usize)]
enum Ended {
    /// A placement over them.
    Replaced,
    /// The pager's free of one chunk.
    Released,
    /// The release of a map.
    ReleasedInMap,
    /// A write of ours told.
    Written,
    /// A block's published bit cleared: a guard opened, bytes put beside it, a block forgotten.
    Unpublished,
    /// A change of mapping, an allocation or a free.
    Remapped,
}

const ENDINGS: usize = 6;

/// Takes the final ranges sharing a byte with `[from, to)` out of the registry.
fn end_in(map: &mut BTreeMap<usize, Arc<Final>>, from: usize, to: usize, why: Ended) {
    for f in overlapping(map, from, to) {
        map.remove(&f.start);
        counts::gone(f.end - f.start, why);
    }
}

/// Ends the final ranges sharing a byte with `[from, to)`; the write lock only if there are any.
fn end(from: usize, to: usize, why: Ended) {
    if !touches(from, to) || overlapping(&finals(), from, to).is_empty() {
        return;
    }
    end_in(&mut finals_mut(), from, to, why);
}

/// Ends `[at, at + len)` and its window-B alias.
fn ended(at: usize, len: usize, why: Ended) {
    if len == 0 {
        return;
    }
    end(at, at.saturating_add(len), why);
    if let Some(bound) = alias(at) {
        end(bound, bound.saturating_add(len), why);
    }
}

/// The title placed a resource whose physical chunks are `chunks` (address in window A, as its map
/// names them, and bytes): each is final from now on, with a new generation, in place of any final
/// range it overlaps (`victory-loader`'s `pager_hooks`, on the thread that placed it).
pub fn placed(cpu: usize, size: usize, gpu: usize, chunks: &[(usize, usize)]) {
    let windows = Windows { cpu, size, gpu };
    note_windows(windows);
    counts::add(counts::PLACEMENTS, 1);
    let on = on();
    for &(title, size) in chunks.iter().filter(|&&(title, size)| title != 0 && size != 0) {
        let start = windows.bound(title);
        let Some(end) = start.checked_add(size) else { continue };
        if !on {
            self::end(start, end, Ended::Replaced);
            continue;
        }
        let generation = GENERATION.fetch_add(1, Relaxed);
        let mut map = finals_mut();
        end_in(&mut map, start, end, Ended::Replaced);
        counts::made(size);
        map.insert(start, Arc::new(Final { start, end, generation }));
        SPAN[0].fetch_min(start, Relaxed);
        SPAN[1].fetch_max(end, Relaxed);
    }
}

/// The title gives the physical chunk at `title` (window A), `len` bytes, back to the pager
/// (`in_map`: through a map's release): what is final there stops being so, before the title's
/// function runs.
pub fn released(cpu: usize, size: usize, gpu: usize, title: usize, len: usize, in_map: bool) {
    let windows = Windows { cpu, size, gpu };
    note_windows(windows);
    counts::add(counts::RELEASES, 1);
    let start = windows.bound(title);
    end(start, start.saturating_add(len.max(1)), if in_map { Ended::ReleasedInMap } else { Ended::Released });
    // (And at its window-A address, should anything be kept there.)
    if start != title {
        end(title, title.saturating_add(len.max(1)), if in_map { Ended::ReleasedInMap } else { Ended::Released });
    }
}

/// A write of ours into title memory `[at, at + len)` is about to be made (or, where only an
/// after-notice exists, was just made, before anything that reads it is let go): what is final
/// there stops being so, at its window-B address too.
#[inline]
pub fn written(at: usize, len: usize) {
    if touches(at, at.saturating_add(len)) || alias(at).is_some_and(|b| touches(b, b.saturating_add(len))) {
        ended(at, len, Ended::Written);
    }
}

/// The runtime maps or unmaps title memory `[at, at + len)`, or the title allocates or frees it:
/// what it shows may be other bytes.
#[inline]
pub fn remapped(at: usize, len: usize) {
    if touches(at, at.saturating_add(len)) || alias(at).is_some_and(|b| touches(b, b.saturating_add(len))) {
        ended(at, len, Ended::Remapped);
    }
}

/// Block `[at, at + len)`'s published bit is being cleared (`watch`'s `Bits::clear`).
#[inline]
pub(crate) fn unpublished(at: usize, len: usize) {
    if touches(at, at + len) || alias(at).is_some_and(|b| touches(b, b + len)) {
        ended(at, len, Ended::Unpublished);
    }
}

/// Whether any range is final now (a cheap look, for callers whose notice costs something to
/// make).
#[inline]
pub fn any() -> bool {
    SPAN[1].load(Relaxed) != 0 && counts::NOW[0].load(Relaxed) != 0
}

/// A part of a final range a copy holds: `[a, b)`, and its title bytes' checksum when held
/// (`VICTORY_FINALS_CHECK`; 0 otherwise).
#[derive(Clone, Copy)]
struct Part {
    a: usize,
    b: usize,
    sum: u64,
}

/// What a host copy holds of final ranges: per range (by start), its generation and the parts
/// held at that generation.
#[derive(Default)]
pub(crate) struct Held {
    parts: Mutex<BTreeMap<usize, (u64, Vec<Part>)>>,
    /// The frame (plus one) of the last [`mark`] that did not hold (one try a frame), and of the
    /// last check.
    tried: AtomicU64,
    checked: AtomicU64,
}

impl Held {
    fn lock(&self) -> std::sync::MutexGuard<'_, BTreeMap<usize, (u64, Vec<Part>)>> {
        self.parts.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// `[a, b)` without `parts`' union.
fn missing(parts: &[Part], a: usize, b: usize) -> bool {
    let mut spans: Vec<(usize, usize)> = parts.iter().filter(|p| p.b > a && p.a < b).map(|p| (p.a, p.b)).collect();
    spans.sort_unstable();
    let mut at = a;
    for (x, y) in spans {
        if x > at {
            return true;
        }
        at = at.max(y);
        if at >= b {
            return false;
        }
    }
    at < b
}

/// The final ranges over `[from, to)` if they cover all of it, apart from nothing.
fn covering(from: usize, to: usize) -> Option<Vec<Arc<Final>>> {
    let fs = overlapping(&finals(), from, to);
    let mut at = from;
    for f in &fs {
        if f.start > at {
            return None;
        }
        at = f.end;
    }
    (at >= to && !fs.is_empty()).then_some(fs)
}

/// Whether a refresh of the copy's `[from, to)` may be left out: all of it lies in final ranges
/// whose parts there the copy holds at their generation (counted; with the check, the parts'
/// title bytes looked at once a frame).
pub(crate) fn skip(held: &Held, from: usize, to: usize) -> bool {
    if !touches(from, to) || !on() {
        return false;
    }
    let Some(fs) = covering(from, to) else {
        return false;
    };
    {
        let h = held.lock();
        for f in &fs {
            match h.get(&f.start) {
                Some((generation, parts)) if *generation == f.generation && !missing(parts, f.start.max(from), f.end.min(to)) => {}
                _ => return false,
            }
        }
    }
    counts::add(counts::SKIPS, 1);
    counts::add(counts::SKIP_BYTES, (to - from) as u64);
    if check_asked() {
        check::skipped(held, &fs, from, to);
    }
    true
}

/// Whether a [`mark`] of this copy is worth trying now (one failed try a frame; always within
/// final ranges only).
pub(crate) fn may_mark(held: &Held, from: usize, to: usize) -> bool {
    touches(from, to) && on() && held.tried.load(Relaxed) != crate::frame::current() + 1
}

/// The ranges [`mark`] looks for again: taken before the copy's own answer is asked.
pub(crate) struct Before(Vec<(usize, u64)>);

/// Before `published` and the copy's answer: the final ranges covering `[from, to)`.
pub(crate) fn before(from: usize, to: usize) -> Option<Before> {
    covering(from, to).map(|fs| Before(fs.iter().map(|f| (f.start, f.generation)).collect()))
}

/// The copy's `[from, to)` is held: `before` (taken first), then every block of it found
/// published (`published`), then the ordinary refresh's answer that it would copy nothing
/// (`same`), and the final ranges over it still those of `before`: no bit was cleared over them
/// since, so nothing wrote there since the bits were seen, and every earlier write the copy holds.
pub(crate) fn mark(held: &Held, from: usize, to: usize, before: Option<Before>, published: bool, same: bool) {
    let held_now = (|| {
        let before = before?;
        if !published || !same {
            return None;
        }
        let now = covering(from, to)?;
        if now.len() != before.0.len() || now.iter().zip(&before.0).any(|(f, &(s, g))| f.start != s || f.generation != g) {
            return None;
        }
        Some(now)
    })();
    let Some(fs) = held_now else {
        held.tried.store(crate::frame::current() + 1, Relaxed);
        return;
    };
    let sums: Vec<u64> = fs
        .iter()
        .map(|f| if check_asked() { check::sum(f.start.max(from), f.end.min(to)).unwrap_or(0) } else { 0 })
        .collect();
    let mut h = held.lock();
    // Entries of ranges no longer final: gone (a copy's map stays small).
    if h.len() > 64 {
        let live = finals();
        h.retain(|start, (generation, _)| live.get(start).is_some_and(|f| f.generation == *generation));
    }
    for (f, sum) in fs.iter().zip(sums) {
        let entry = h.entry(f.start).or_insert_with(|| (f.generation, Vec::new()));
        if entry.0 != f.generation {
            *entry = (f.generation, Vec::new());
        }
        let (a, b) = (f.start.max(from), f.end.min(to));
        if check_asked() {
            entry.1.push(Part { a, b, sum });
        } else {
            // Joined: nothing to check part by part.
            entry.1.push(Part { a, b, sum: 0 });
            entry.1.sort_unstable_by_key(|p| p.a);
            let mut joined: Vec<Part> = Vec::with_capacity(entry.1.len());
            for p in entry.1.drain(..) {
                match joined.last_mut() {
                    Some(last) if p.a <= last.b => last.b = last.b.max(p.b),
                    _ => joined.push(p),
                }
            }
            entry.1 = joined;
        }
        if entry.1.len() > 256 {
            // A copy refreshed in very many small pieces: started again rather than grown.
            entry.1.clear();
            entry.1.push(Part { a, b, sum });
        }
        counts::add(counts::MARKS, 1);
    }
}

/// The counts of the line ([`line`]).
mod counts {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use super::{ENDINGS, Ended};

    /// Final ranges now and their bytes.
    pub(super) static NOW: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

    pub(super) const PLACEMENTS: usize = 0;
    pub(super) const RELEASES: usize = 1;
    pub(super) const MADE: usize = 2;
    pub(super) const MADE_BYTES: usize = 3;
    pub(super) const ENDED: usize = 4;
    pub(super) const MARKS: usize = ENDED + ENDINGS;
    pub(super) const SKIPS: usize = MARKS + 1;
    pub(super) const SKIP_BYTES: usize = SKIPS + 1;
    pub(super) const CHECKS: usize = SKIP_BYTES + 1;
    pub(super) const CHECK_BYTES: usize = CHECKS + 1;
    pub(super) const N: usize = CHECK_BYTES + 1;

    /// Since the last line.
    static SINCE: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
    /// Since the start: checked parts whose title bytes differed while final; parts that could not
    /// be read.
    pub(super) static CHANGED: AtomicU64 = AtomicU64::new(0);
    pub(super) static UNREADABLE: AtomicU64 = AtomicU64::new(0);

    pub(super) fn add(what: usize, n: u64) {
        SINCE[what].fetch_add(n, Relaxed);
    }

    pub(super) fn take() -> [u64; N] {
        std::array::from_fn(|i| SINCE[i].swap(0, Relaxed))
    }

    pub(super) fn made(size: usize) {
        add(MADE, 1);
        add(MADE_BYTES, size as u64);
        NOW[0].fetch_add(1, Relaxed);
        NOW[1].fetch_add(size as u64, Relaxed);
    }

    pub(super) fn gone(size: usize, why: Ended) {
        NOW[0].fetch_sub(1, Relaxed);
        NOW[1].fetch_sub(size as u64, Relaxed);
        add(ENDED + why as usize, 1);
    }
}

/// `VICTORY_FINALS_CHECK=1`: whether held parts' title bytes stay what they were when held.
mod check {
    use std::sync::atomic::Ordering::Relaxed;
    use std::sync::Arc;

    use super::{Final, Held, counts};

    /// The checksum of title memory `[start, end)`; `None` if a page of it cannot be read.
    pub(super) fn sum(start: usize, end: usize) -> Option<u64> {
        thread_local! {
            static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        if cfg!(test) {
            return Some(0);
        }
        SCRATCH.with_borrow_mut(|s| {
            s.clear();
            s.resize(end - start, 0);
            if !crate::host::read_into(start as *const u8, s) {
                counts::UNREADABLE.fetch_add(1, Relaxed);
                return None;
            }
            counts::add(counts::CHECK_BYTES, (end - start) as u64);
            let hash = blake3::hash(s);
            Some(u64::from_le_bytes(hash.as_bytes()[..8].try_into().expect("eight bytes")))
        })
    }

    /// A refresh of `[from, to)` was left out: once a frame per copy, the held parts there are
    /// checksummed again and held against their first sums.
    pub(super) fn skipped(held: &Held, fs: &[Arc<Final>], from: usize, to: usize) {
        let frame = crate::frame::current() + 1;
        if held.checked.swap(frame, Relaxed) == frame {
            return;
        }
        let parts: Vec<(usize, u64, usize, usize, u64)> = {
            let h = held.lock();
            fs.iter()
                .filter_map(|f| h.get(&f.start).filter(|(g, _)| *g == f.generation).map(|(g, parts)| (f.start, *g, parts)))
                .flat_map(|(start, g, parts)| {
                    parts.iter().filter(|p| p.b > from && p.a < to && p.sum != 0).map(move |p| (start, g, p.a, p.b, p.sum))
                })
                .collect()
        };
        for (start, generation, a, b, first) in parts {
            counts::add(counts::CHECKS, 1);
            let Some(now) = sum(a, b) else { continue };
            // Ended while read (a release, a placement, a write): says nothing of this range.
            if now == first || !super::finals().get(&start).is_some_and(|f| f.generation == generation) {
                continue;
            }
            let n = counts::CHANGED.fetch_add(1, Relaxed) + 1;
            if n <= 16 {
                tracing::warn!(
                    address = format_args!("{a:#x}"),
                    bytes = b - a,
                    generation,
                    so_far = n,
                    "streamed chunks (VICTORY_FINALS_CHECK): a held part's title bytes changed while its range is final \
                     (a write that neither cleared a published bit nor was told); its refreshes were left out"
                );
            }
        }
    }
}

/// The line once a minute while the pager is detoured.
pub(crate) fn line() {
    if !HOOKED.load(Relaxed) {
        return;
    }
    static AT: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let minutes = {
        let mut at = AT.lock().unwrap_or_else(|e| e.into_inner());
        let Some(last) = *at else {
            *at = Some(std::time::Instant::now());
            return;
        };
        if last.elapsed() < std::time::Duration::from_secs(60) {
            return;
        }
        *at = Some(std::time::Instant::now());
        last.elapsed().as_secs_f64() / 60.0
    };
    use counts::*;
    let c = take();
    let ended = |w: Ended| c[ENDED + w as usize];
    tracing::info!(
        "streamed chunks final ({}) over the last {minutes:.1} min: now {} final ranges, {:.1} MB; {} placements, {} releases, \
         {} ranges made final ({:.1} MB); ended by a placement over them {}, a release {}, a release in a map {}, a write of \
         ours told {}, a guard opened or bytes put beside it {}, a change of mapping {}; {} parts of copies held; {} refreshes \
         left out (askings saved), {:.1} MB; check: {} parts checked ({:.1} MB read), {} changed while final since the start \
         (expected 0), {} unreadable",
        if check_asked() { "VICTORY_FINALS_CHECK" } else if asked() { "VICTORY_FINALS" } else { "off" },
        NOW[0].load(Relaxed),
        NOW[1].load(Relaxed) as f64 / 1e6,
        c[PLACEMENTS],
        c[RELEASES],
        c[MADE],
        c[MADE_BYTES] as f64 / 1e6,
        ended(Ended::Replaced),
        ended(Ended::Released),
        ended(Ended::ReleasedInMap),
        ended(Ended::Written),
        ended(Ended::Unpublished),
        ended(Ended::Remapped),
        c[MARKS],
        c[SKIPS],
        c[SKIP_BYTES] as f64 / 1e6,
        c[CHECKS],
        c[CHECK_BYTES] as f64 / 1e6,
        CHANGED.load(Relaxed),
        UNREADABLE.load(Relaxed),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Windows no other test's memory lies in: addresses never read here.
    const CPU: usize = 0x6e00_0000_0000;
    const GPU: usize = 0x6e10_0000_0000;
    const SIZE: usize = 0x1000_0000;

    fn place(title: usize, n: usize) {
        placed(CPU, SIZE, GPU, &[(title, n)]);
    }

    /// Holds `[from, to)` as a refresh would after the ordinary answer (published, nothing new).
    fn hold(held: &Held, from: usize, to: usize) {
        held.tried.store(0, Relaxed);
        let b = before(from, to);
        mark(held, from, to, b, true, true);
    }

    #[test]
    fn a_chunk_is_skipped_only_once_held_and_until_anything_ends_it() {
        let held = Held::default();
        let (title, n) = (CPU + 0x10_0000, 0x3_0000);
        let at = GPU + 0x10_0000;
        assert!(!skip(&held, at, at + n));
        place(title, n);
        // Final at its window-B address, but not held yet: refreshed as before.
        assert!(!skip(&held, at, at + n));
        // Not published, or the copy's answer not "nothing new": not held.
        let b = before(at, at + n);
        mark(&held, at, at + n, b, false, true);
        assert!(!skip(&held, at, at + n));
        held.tried.store(0, Relaxed);
        let b = before(at, at + n);
        mark(&held, at, at + n, b, true, false);
        assert!(!skip(&held, at, at + n));
        hold(&held, at, at + n);
        assert!(skip(&held, at, at + n));
        assert!(skip(&held, at + 0x1000, at + 0x2000));
        // Reaching outside the final range: as before.
        assert!(!skip(&held, at - 1, at + n));
        // Written by us at its window-A address: not final any more.
        written(title + 0x100, 8);
        assert!(!skip(&held, at, at + n));
        // Placed again: a new generation, which the copy does not hold.
        place(title, n);
        assert!(!skip(&held, at, at + n));
        hold(&held, at, at + n);
        assert!(skip(&held, at, at + n));
        // A published bit cleared over it.
        unpublished(at + 0x2_0000, 0x1_0000);
        assert!(!skip(&held, at, at + n));
        place(title, n);
        hold(&held, at, at + n);
        released(CPU, SIZE, GPU, title, n, false);
        assert!(!skip(&held, at, at + n));
        place(title, n);
        hold(&held, at, at + n);
        remapped(at + n - 1, 1);
        assert!(!skip(&held, at, at + n));
    }

    #[test]
    fn a_range_that_changed_during_the_look_is_not_held() {
        let held = Held::default();
        let (title, n) = (CPU + 0x40_0000, 0x2_0000);
        let at = GPU + 0x40_0000;
        place(title, n);
        let b = before(at, at + n);
        // Between the look before and the mark: a write, then the same chunk placed again.
        written(at, 4);
        place(title, n);
        mark(&held, at, at + n, b, true, true);
        assert!(!skip(&held, at, at + n));
    }

    #[test]
    fn only_the_parts_held_are_skipped_and_neighbours_join() {
        let held = Held::default();
        let at = GPU + 0x80_0000;
        placed(CPU, SIZE, GPU, &[(CPU + 0x80_0000, 0x1_0000), (CPU + 0x81_0000, 0x1_0000)]);
        hold(&held, at, at + 0x8000);
        assert!(skip(&held, at, at + 0x8000));
        assert!(!skip(&held, at, at + 0x1_0000));
        hold(&held, at + 0x8000, at + 0x2_0000);
        assert!(skip(&held, at, at + 0x2_0000));
        // Another copy holds nothing.
        assert!(!skip(&Held::default(), at, at + 0x8000));
        released(CPU, SIZE, GPU, CPU + 0x81_0000, 0x1_0000, true);
        assert!(skip(&held, at, at + 0x1_0000));
        assert!(!skip(&held, at, at + 0x2_0000));
    }

    #[test]
    fn missing_parts() {
        let p = |a, b| Part { a, b, sum: 0 };
        assert!(missing(&[], 10, 20));
        assert!(missing(&[p(0, 12), p(15, 30)], 10, 20));
        assert!(!missing(&[p(0, 12), p(12, 30)], 10, 20));
        assert!(!missing(&[p(10, 20)], 10, 20));
    }
}
