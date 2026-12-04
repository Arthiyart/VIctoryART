//! What the title's CPU does with each allocation of its GPU memory, as its
//! own allocator tells it (`VICTORY_RECOMP_READBACK=1|2`, or
//! `VICTORY_RECOMP=1|2`; off by default), and the work left out for it.
//!
//! From ReTerryDavis/ReVIctory ee24708fee (`victory-gpu::recomp_mem`, moved
//! in e69bd17; there `VICTORY_RECOMP_READBACK`), adapted to this tree's
//! copies: the title's allocator and freer of Heap 0 and Heap 2 are patched
//! at load (`victory_loader::heap_sites`) to call [`on_alloc`] and
//! [`on_free`] with each allocation's `cpu_access`: 0 the GPU only, 1 the CPU
//! writes it, 2 the CPU reads it back, 3 both. ReVIctory measured 98.5% of
//! that memory (956 of 971 MB) never read back by the CPU, its copying back
//! 8.8 -> 0.5 ms a frame and the card's compares 42-44 -> 1 a frame (rule 2).
//! Memory no allocation of these covers keeps everything as before.
//!
//! What is left out:
//! - Shaders' writes into memory the CPU does not read back are not declared
//!   (`Shadow::gpu_writes`, `Shadow::shader_writes`; with them their
//!   snapshot, the card's compare, the fetch and the landing into title
//!   memory), nor looked at by picked views (`crate::picked`), nor are such
//!   textures read back (`crate::texback::wanted`). Rule 1: allocations of
//!   `cpu_access` 0 alone, and of those only ones on whole 4 KiB pages or
//!   that hold the whole buffer copy; rule 2: every allocation the CPU does
//!   not read (0 and 1: the CPU-written write-combined memory of Heap 2 is
//!   then never landed). A copy whose pieces are left so sends up only the
//!   dwords the title changes (`Shadow::keep_stores`), as the
//!   write-combined rule's do.
//! - Refreshes of an allocation of `cpu_access` 0 a copy has brought up
//!   whole once (`synced`, kept by copy) are left out: nothing asks the write
//!   watch about it, nothing is copied (`Shadow::update`, `Shadow::plans`,
//!   `Shadow::nothing_new`, `Shadow::asked_ahead`). Any write into it that
//!   is seen undoes that for every copy: ours and the kernel's into title
//!   memory ([`invalidate`] from `crate::watch`), a landing, a guard fault of
//!   the title's, a change of mapping, a free. Only of copies whose memory
//!   is write-watched or guarded (memory nobody watches is copied whole).
//!
//! What it risks: the title's CPU writing memory it said only the GPU uses
//! (unseen in write-watched memory, whose kernel is no longer asked), or
//! reading back memory it said it does not read; another host copy of the
//! same bytes not seeing what shaders wrote in this one. Hence the check
//! (`VICTORY_RECOMP_CHECK`): `1` does the refreshes it would leave out and
//! counts those that copied anything (the title wrote there: the skip would
//! have been wrong; exact while landings are left out, which would be
//! copied too); `2` leaves out nothing at all and only counts. And the frame
//! line ([`report`]), which also counts title bytes taken into copies over
//! ranges left on the card (what was sent up over shaders' writes).
//!
//! The parts, each on its own (`VICTORY_RECOMP_LAND=1`,
//! `VICTORY_RECOMP_REFRESH=1`; off by default; with neither set, the rule
//! leaves out both as above). With either set, only what is set is left out:
//! - `VICTORY_RECOMP_LAND=1`: shaders' writes, texture read-backs and picked
//!   looks as above, made exact: writes are left only in copies in the card's
//!   memory (`Shadow::carded`), whose refreshes then always send up only the
//!   dwords the title changed (`Shadow::keep_stores`), so that a refresh that
//!   takes title bytes over them (a page it holds in part, a page written
//!   beside them) cannot put the title's old bytes over what shaders wrote
//!   (a mapped window or a copy that is not carded would get the bytes whole:
//!   declared as before); and only in allocations no other host copy holds
//!   (`crate::shadow::copies_in`, looked at once by allocation) and no other
//!   copy took bytes of since (else that copy would read old bytes: declared
//!   from then on, counted).
//! - `VICTORY_RECOMP_REFRESH=1`: refreshes of synced GPU-only memory left
//!   out as above, but only of allocations at least `VICTORY_RECOMP_QUIET_MS`
//!   (default 3000) old: the title fills memory of its own after allocating
//!   it (uploads, clears), which no write watch would see once its refreshes
//!   are left out. Not proven: run with `VICTORY_RECOMP_CHECK=1` first.
//!   (t69: 0.2 parts a frame found changed by the title, all in 4 small
//!   allocations of Heap 1, 88 B to 7 KiB, none on pages of its own, three
//!   of them inside the 64 KiB buffers the structure builder stores in, a
//!   few bytes at their start changed some 3 times a second; the write watch
//!   saw each of them.)
//! - `VICTORY_RECOMP_REFRESH=2`: the exact rule. As `1`, but only
//!   allocations on 4 KiB pages of their own (start and end on page
//!   boundaries) are synced: memory the title packs several allocations into
//!   a page of, where what it says of one does not hold, keeps its refreshes
//!   and askings. With `VICTORY_RECOMP_CHECK=1` every allocation is synced
//!   and checked as with `1`, and what each rule would leave out is counted
//!   by class (on pages of its own or not; the frame line "the exact rule").
//!
//! `VICTORY_RECOMP_CHECK=1` is exact about what it calls wrong: before each
//! refresh it would leave out it compares title memory with the copy's CPU
//! side (`Shadow::recomp_compare`), so only bytes the title changed count
//! as wrong (the write watch's pages also copy bytes beside a write, and
//! pages a refresh holds in part are copied every time: those are counted
//! apart, as moved but unchanged). Each allocation found changed is said
//! (the first 64, then at powers of two) with its size, CPU access, heap,
//! age, where in it the change lies and the copy's kind.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::RwLock;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering::{Acquire, Relaxed, Release, SeqCst}};

/// The rule: 0 off, 1 or 2 (see the module).
static MODE: AtomicU8 = AtomicU8::new(0);
/// `VICTORY_RECOMP_CHECK`: 0 skip, 1 refreshes done and checked, 2 nothing skipped.
static CHECK: AtomicU8 = AtomicU8::new(0);
/// Whether an allocation was told.
static ANY: AtomicBool = AtomicBool::new(false);
/// `VICTORY_RECOMP_LAND=1` / `VICTORY_RECOMP_REFRESH=1` (see the module);
/// `PARTS`: either is set (only what is set is left out).
static LAND: AtomicBool = AtomicBool::new(false);
static REFRESH: AtomicBool = AtomicBool::new(false);
static PARTS: AtomicBool = AtomicBool::new(false);
/// `VICTORY_RECOMP_REFRESH=2`: only allocations on pages of their own are
/// synced (see the module).
static PAGES: AtomicBool = AtomicBool::new(false);
/// `VICTORY_RECOMP_QUIET_MS`: how old an allocation must be for
/// `VICTORY_RECOMP_REFRESH` to leave its refreshes out.
static QUIET_MS: AtomicU32 = AtomicU32::new(3000);

/// Milliseconds since the first look (allocations' ages).
fn now_ms() -> u32 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_millis().min(u128::from(u32::MAX)) as u32
}

/// Sets the parts (see the module); `None`: as the environment says.
pub fn set_parts(land: bool, refresh: bool, quiet_ms: Option<u32>) {
    LAND.store(land, Release);
    REFRESH.store(refresh, Release);
    PARTS.store(land || refresh, Release);
    if let Some(q) = quiet_ms {
        QUIET_MS.store(q, Release);
    }
}

fn env_on(k: &str) -> bool {
    std::env::var(k).is_ok_and(|v| v.trim() == "1")
}

/// `VICTORY_RECOMP_REFRESH=2`: the exact rule (see the module).
pub fn set_pages(on: bool) {
    PAGES.store(on, Release);
}

/// Sets the rule (0 off, 1, 2) and the check (0, 1, 2); from the run, once
/// the title's functions are patched.
pub fn set_mode(mode: u8, check: u8) {
    let quiet = std::env::var("VICTORY_RECOMP_QUIET_MS").ok().and_then(|v| v.trim().parse().ok());
    let refresh = std::env::var("VICTORY_RECOMP_REFRESH").map(|v| v.trim().to_owned()).unwrap_or_default();
    set_parts(env_on("VICTORY_RECOMP_LAND"), refresh == "1" || refresh == "2", quiet);
    set_pages(refresh == "2");
    let _ = now_ms();
    CHECK.store(check.min(2), Release);
    MODE.store(mode.min(2), Release);
    for b in &BUCKET_GEN {
        b.fetch_add(1, Release);
    }
    if mode > 0 {
        tracing::info!(
            "GPU memory the title's CPU does not read: shaders' writes there left on the card, refreshes of synced GPU-only memory left out \
             (VICTORY_RECOMP_READBACK={mode}, VICTORY_RECOMP_CHECK={check}; from ReTerryDavis/ReVIctory ee24708fee)"
        );
        if PARTS.load(Relaxed) {
            tracing::info!(
                "GPU memory by CPU access, parts: landings left out {} (exact: copies on the card only, dwords sent), refreshes left out {} \
                 (allocations at least {} ms old{}) (VICTORY_RECOMP_LAND, VICTORY_RECOMP_REFRESH, VICTORY_RECOMP_QUIET_MS)",
                LAND.load(Relaxed),
                REFRESH.load(Relaxed),
                QUIET_MS.load(Relaxed),
                if PAGES.load(Relaxed) { ", on 4 KiB pages of their own: the exact rule" } else { "" }
            );
        }
    }
}

/// The rule (0: off).
pub(crate) fn mode() -> u8 {
    MODE.load(Relaxed)
}

/// Whether anything is known and looked up.
#[inline]
fn known() -> bool {
    MODE.load(Relaxed) != 0 && ANY.load(Acquire)
}

/// Whether landings, texture read-backs and picked looks are left out (not
/// with `VICTORY_RECOMP_CHECK=2`).
#[inline]
fn leaves() -> bool {
    CHECK.load(Relaxed) < 2 && (!PARTS.load(Relaxed) || LAND.load(Relaxed))
}

/// Whether the exact landing rule holds (`VICTORY_RECOMP_LAND=1`).
#[inline]
fn exact_land() -> bool {
    PARTS.load(Relaxed) && LAND.load(Relaxed)
}

/// Whether refreshes are left out (not with `VICTORY_RECOMP_CHECK`).
#[inline]
pub(crate) fn refreshes_left() -> bool {
    CHECK.load(Relaxed) == 0 && (!PARTS.load(Relaxed) || REFRESH.load(Relaxed))
}

/// Whether what copies sync is kept at all: for refreshes left out, or for
/// the check of them.
#[inline]
fn syncing() -> bool {
    !PARTS.load(Relaxed) || REFRESH.load(Relaxed) || CHECK.load(Relaxed) == 1
}

// ---------------------------------------------------------------------------
// The allocations, by 1 MiB buckets of address for quick answers.

const BUCKETS: usize = 4096;
const BUCKET_SHIFT: u32 = 20;
/// Changes of the allocations in each bucket (thread caches compare them).
static BUCKET_GEN: [AtomicU64; BUCKETS] = [const { AtomicU64::new(1) }; BUCKETS];
/// Allocations synced by some copy, by bucket covered.
static SYNCED_IN: [AtomicU32; BUCKETS] = [const { AtomicU32::new(0) }; BUCKETS];
/// Allocations with shaders' writes left on the card, by bucket covered.
static LEFT_IN: [AtomicU32; BUCKETS] = [const { AtomicU32::new(0) }; BUCKETS];
/// Writes seen into each bucket ([`invalidate`]): a refresh that began
/// before one does not sync what it brought up ([`brought_up`]).
static WRITE_GEN: [AtomicU64; BUCKETS] = [const { AtomicU64::new(0) }; BUCKETS];

fn buckets(start: u64, end: u64) -> impl Iterator<Item = usize> {
    let (first, last) = (start >> BUCKET_SHIFT, end.saturating_sub(1).max(start) >> BUCKET_SHIFT);
    (first..=last).take(BUCKETS).map(|b| b as usize & (BUCKETS - 1))
}

fn bump(start: u64, end: u64) {
    buckets(start, end).for_each(|b| {
        BUCKET_GEN[b].fetch_add(1, Release);
    });
}

fn count_in(counts: &[AtomicU32; BUCKETS], start: u64, end: u64, add: bool) {
    buckets(start, end).for_each(|b| {
        if add {
            counts[b].fetch_add(1, Release);
        } else {
            counts[b].fetch_sub(1, Release);
        }
    });
}

/// Whether any of the buckets of `[start, end)` counts something.
fn any_in(counts: &[AtomicU32; BUCKETS], start: u64, end: u64) -> bool {
    buckets(start, end).any(|b| counts[b].load(Relaxed) != 0)
}

/// The changes of the buckets of `[start, end)`, summed (`None`: too many).
fn gen_of(start: u64, end: u64) -> Option<u64> {
    let (first, last) = (start >> BUCKET_SHIFT, end.saturating_sub(1).max(start) >> BUCKET_SHIFT);
    if last - first >= 8 {
        return None;
    }
    Some((first..=last).fold(0u64, |s, b| s.wrapping_add(BUCKET_GEN[b as usize & (BUCKETS - 1)].load(Acquire))))
}

/// Copies an allocation can be synced by at most (more are not remembered:
/// their refreshes go on).
const SYNCED_BY: usize = 4;

/// One allocation of the title's: `[start, end)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Alloc {
    start: u64,
    end: u64,
    access: u8,
    heap: u8,
    /// Copies (their ids) that brought all of it up since the last write
    /// seen there (0: none).
    synced: [u64; SYNCED_BY],
    /// Shaders' writes into it were left on the card.
    left: bool,
    /// When it was allocated ([`now_ms`]).
    born: u32,
    /// The copy whose shaders' writes were left first (0: none).
    left_by: u64,
    /// With `VICTORY_RECOMP_LAND`: whether it is the only host copy's (0
    /// not looked, 1 yes, 2 no: shaders' writes are declared).
    sole: u8,
    /// Refreshes the check found it changed in (said).
    wrongs: u32,
}

impl Alloc {
    fn page_isolated(&self) -> bool {
        self.start & 0xfff == 0 && self.end & 0xfff == 0
    }

    fn any_synced(&self) -> bool {
        self.synced.iter().any(|&id| id != 0)
    }

    fn synced_by(&self, id: u64) -> bool {
        id != 0 && self.synced.contains(&id)
    }

    /// Whether shaders' writes into it stay on the card by `mode`'s rule;
    /// `whole`: the copy is a buffer of its own inside it.
    fn no_back(&self, mode: u8, whole: Option<(u64, u64)>) -> bool {
        if self.access & 2 != 0 || self.sole == 2 {
            return false;
        }
        match mode {
            1 => self.access == 0 && (self.page_isolated() || whole.is_some_and(|(s, e)| self.start <= s && e <= self.end)),
            2 => true,
            _ => false,
        }
    }
}

static ALLOCS: RwLock<BTreeMap<u64, Alloc>> = RwLock::new(BTreeMap::new());
/// Live allocations and bytes by `cpu_access`.
static LIVE: [[AtomicU64; 2]; 4] = [const { [const { AtomicU64::new(0) }; 2] }; 4];

fn live(a: &Alloc, add: bool) {
    let l = &LIVE[usize::from(a.access & 3)];
    if add {
        l[0].fetch_add(1, Relaxed);
        l[1].fetch_add(a.end - a.start, Relaxed);
    } else {
        l[0].fetch_sub(1, Relaxed);
        l[1].fetch_sub(a.end - a.start, Relaxed);
    }
}

/// Takes `a` out of the counts (it goes or changes).
fn forget(a: &Alloc) {
    if a.any_synced() {
        count_in(&SYNCED_IN, a.start, a.end, false);
    }
    if a.left {
        count_in(&LEFT_IN, a.start, a.end, false);
    }
    bump(a.start, a.end);
}

// ---------------------------------------------------------------------------
// A cache of allocations by thread, checked against the buckets' changes.

#[derive(Clone, Copy)]
struct Cached {
    alloc: Alloc,
    stamp: u64,
}

const CACHED: usize = 8;

thread_local! {
    static CACHE: Cell<([Option<Cached>; CACHED], usize)> = const { Cell::new(([None; CACHED], 0)) };
}

/// The allocation holding all of `[start, end)`, if a thread's cache knows.
fn cached(start: u64, end: u64) -> Option<Alloc> {
    CACHE
        .try_with(|c| {
            let (entries, _) = c.get();
            entries.into_iter().flatten().find_map(|e| {
                (e.alloc.start <= start && end <= e.alloc.end && gen_of(e.alloc.start, e.alloc.end) == Some(e.stamp)).then_some(e.alloc)
            })
        })
        .ok()
        .flatten()
}

/// Remembers `alloc`, as of `stamp` (read before it was looked up).
fn cache(alloc: Alloc, stamp: Option<u64>) {
    let Some(stamp) = stamp else {
        return;
    };
    let _ = CACHE.try_with(|c| {
        let (mut entries, next) = c.get();
        entries[next % CACHED] = Some(Cached { alloc, stamp });
        c.set((entries, (next + 1) % CACHED));
    });
}

/// The allocation holding all of `[start, end)`.
fn holding(start: u64, end: u64) -> Option<Alloc> {
    if let Some(a) = cached(start, end) {
        return Some(a);
    }
    let t = std::time::Instant::now();
    let found = {
        let map = ALLOCS.read().unwrap_or_else(|e| e.into_inner());
        // (The buckets change under the write lock only: read under this
        // one, the changes are those of the allocation found.)
        map.range(..=start).next_back().map(|(_, a)| *a).filter(|a| a.end >= end).map(|a| (a, gen_of(a.start, a.end)))
    };
    let found = found.map(|(a, stamp)| {
        cache(a, stamp);
        a
    });
    count(LOOKUP_NS, t.elapsed().as_nanos() as u64);
    found
}

// ---------------------------------------------------------------------------
// What the patched allocator and freer tell (`victory_loader::heap_sites`).

/// The title allocated `[at, at + len)` with `cpu_access` from `heap`.
/// Allocations it overlaps (freed some other way) go first.
pub extern "system" fn on_alloc(at: u64, len: u64, cpu_access: u8, heap: u8) {
    count(ALLOCATED, 1);
    let Some(end) = at.checked_add(len).filter(|_| at != 0 && len != 0) else {
        return;
    };
    let a = Alloc { start: at, end, access: cpu_access & 3, heap, synced: [0; SYNCED_BY], left: false, born: now_ms(), left_by: 0, sole: 0, wrongs: 0 };
    let mut map = ALLOCS.write().unwrap_or_else(|e| e.into_inner());
    let mut stale: Vec<u64> = map.range(..at).next_back().filter(|(_, b)| b.end > at).map(|(&k, _)| k).into_iter().collect();
    stale.extend(map.range(at..end).map(|(&k, _)| k));
    for k in stale {
        if let Some(old) = map.remove(&k) {
            live(&old, false);
            forget(&old);
        }
    }
    map.insert(at, a);
    live(&a, true);
    bump(at, end);
    ANY.store(true, Release);
}

/// The title frees the allocation at `at` (before it is freed).
pub extern "system" fn on_free(at: u64) {
    count(FREED, 1);
    if at == 0 || !ANY.load(Acquire) {
        return;
    }
    let mut map = ALLOCS.write().unwrap_or_else(|e| e.into_inner());
    if let Some(old) = map.remove(&at) {
        live(&old, false);
        forget(&old);
    }
}

// ---------------------------------------------------------------------------
// Shaders' writes, texture read-backs, picked views.

/// What becomes of shaders' writes declared on `[address, address + len)`.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Landing {
    /// Declared as before.
    Whole,
    /// Left on the card, all of it; `true`: in pages the title's CPU may
    /// write (rule 2, or not on pages of its own), so the copy must send up
    /// only the dwords the title changes.
    Left(bool),
    /// Only these parts `[from, to)` are declared; the rest left (as above).
    Parts(Vec<(u64, u64)>, bool),
}

/// Shaders write `[address, address + len)` of the copy `id`; `whole`: the
/// copy is a buffer of its own, `[start, end)` (not a window), and its
/// memory is watched or guarded (`watched`; else everything is declared).
/// With `VICTORY_RECOMP_LAND`: `carded`, the copy is in the card's memory
/// (else everything is declared), and `sole(start, end)` says whether no
/// other host copy holds the allocation `[start, end)` (asked once for it).
pub(crate) fn landing(
    address: u64,
    len: u64,
    whole: Option<(u64, u64)>,
    watched: bool,
    carded: bool,
    id: u64,
    sole: &dyn Fn(u64, u64) -> bool,
) -> Landing {
    if !known() || len == 0 || !watched {
        return Landing::Whole;
    }
    let m = MODE.load(Relaxed);
    let Some(end) = address.checked_add(len) else {
        return Landing::Whole;
    };
    let exact = exact_land();
    if exact {
        if !carded {
            count(NOT_CARDED, 1);
            return Landing::Whole;
        }
        settle_sole(address, end, id, sole);
    }
    // (Exact: the copy always sends up only the dwords the title changed.)
    let shared = |a: &Alloc| exact || m == 2 || !a.page_isolated();
    let verdict = if let Some(a) = holding(address, end) {
        if a.no_back(m, whole) {
            if !a.left || a.left_by == 0 {
                left_noted(&[(a.start, a.end)], id);
            }
            Landing::Left(shared(&a))
        } else {
            count(KEPT, 1);
            return Landing::Whole;
        }
    } else {
        // A range over several allocations: the parts not left are declared.
        let map = ALLOCS.read().unwrap_or_else(|e| e.into_inner());
        let from = map.range(..address).next_back().filter(|(_, a)| a.end > address).map_or(address, |(&k, _)| k);
        let (mut keep, mut at, mut left, mut stores) = (Vec::new(), address, Vec::new(), false);
        for a in map.range(from..end).map(|(_, a)| *a) {
            if a.end <= at || !a.no_back(m, whole) {
                continue;
            }
            let (lo, hi) = (a.start.max(at), a.end.min(end));
            if lo > at {
                keep.push((at, lo));
            }
            if !a.left || a.left_by == 0 {
                left.push((a.start, a.end));
            }
            stores |= shared(&a);
            at = hi;
        }
        drop(map);
        if at == address {
            count(KEPT, 1);
            return Landing::Whole;
        }
        if at < end {
            keep.push((at, end));
        }
        left_noted(&left, id);
        if keep.is_empty() { Landing::Left(stores) } else { Landing::Parts(keep, stores) }
    };
    let declared: u64 = match &verdict {
        Landing::Parts(p, _) => p.iter().map(|r| r.1 - r.0).sum(),
        _ => 0,
    };
    if !leaves() {
        count(WOULD_LEAVE, 1);
        count(WOULD_LEAVE_BYTES, len - declared);
        return Landing::Whole;
    }
    count(if matches!(verdict, Landing::Left(_)) { LEFT } else { SPLIT }, 1);
    count(LEFT_BYTES, len - declared);
    verdict
}

/// Notes shaders' writes of the copy `id` left on the card in the
/// allocations `allocs`.
fn left_noted(allocs: &[(u64, u64)], id: u64) {
    if allocs.is_empty() {
        return;
    }
    let mut map = ALLOCS.write().unwrap_or_else(|e| e.into_inner());
    for &(start, end) in allocs {
        if let Some(a) = map.get_mut(&start).filter(|a| a.end == end) {
            let mut changed = false;
            if !a.left {
                a.left = true;
                count_in(&LEFT_IN, a.start, a.end, true);
                changed = true;
            }
            if a.left_by == 0 {
                a.left_by = id;
                changed = true;
            }
            if changed {
                bump(a.start, a.end);
            }
        }
    }
}

/// `VICTORY_RECOMP_LAND`: the allocations of `[address, end)` the copy `id`
/// may leave shaders' writes in are settled: whether no other host copy
/// holds them (`sole`, asked once each, outside the locks), and none whose
/// writes another copy left already (two copies' writes on the card: neither
/// sees the other's).
fn settle_sole(address: u64, end: u64, id: u64, sole: &dyn Fn(u64, u64) -> bool) {
    let settled = |a: &Alloc| a.access & 2 != 0 || a.sole == 2 || (a.sole == 1 && (a.left_by == 0 || a.left_by == id));
    if holding(address, end).is_some_and(|a| settled(&a)) {
        return;
    }
    let todo: Vec<(u64, u64, u8)> = {
        let map = ALLOCS.read().unwrap_or_else(|e| e.into_inner());
        let from = map.range(..address).next_back().filter(|(_, a)| a.end > address).map_or(address, |(&k, _)| k);
        map.range(from..end).map(|(_, a)| *a).filter(|a| a.end > address && !settled(a)).map(|a| (a.start, a.end, a.sole)).collect()
    };
    if todo.is_empty() {
        return;
    }
    // (Asked without our lock: `sole` takes the copies' locks.)
    let verdicts: Vec<Option<bool>> = todo.iter().map(|&(s, e, known)| (known == 0).then(|| sole(s, e))).collect();
    let mut map = ALLOCS.write().unwrap_or_else(|e| e.into_inner());
    for (&(s, e, _), verdict) in todo.iter().zip(verdicts) {
        if let Some(a) = map.get_mut(&s).filter(|a| a.end == e) {
            let was = a.sole;
            if a.sole == 0 {
                a.sole = if verdict == Some(true) { 1 } else { 2 };
            }
            if a.left_by != 0 && a.left_by != id {
                a.sole = 2;
            }
            if a.sole != was {
                count(if a.sole == 1 { SOLE } else { NOT_SOLE }, 1);
                bump(a.start, a.end);
            }
        }
    }
}

/// Title memory `[from, to)` is taken into the copy `id` to go up: counted
/// where it lies over an allocation with shaders' writes left on the card.
/// `dwords`: the copy sends up only the dwords the title changed (its card
/// side keeps what shaders wrote where the title did not write). Counted
/// apart: by the copy that left the writes, dwords only (harmless); by it,
/// whole (the title's old bytes go over what shaders wrote: the card reads
/// them); by another copy (it reads the title's old bytes, not what shaders
/// wrote: with `VICTORY_RECOMP_LAND` the allocation's writes are declared
/// from then on).
pub(crate) fn taken(from: usize, to: usize, id: u64, dwords: bool) {
    let (from, to) = (from as u64, to as u64);
    if !known() || from >= to || !any_in(&LEFT_IN, from, to) {
        return;
    }
    let (mut own, mut other, mut others) = (0u64, 0u64, Vec::new());
    {
        let map = ALLOCS.read().unwrap_or_else(|e| e.into_inner());
        let first = map.range(..from).next_back().filter(|(_, a)| a.end > from).map_or(from, |(&k, _)| k);
        for a in map.range(first..to).map(|(_, a)| a).filter(|a| a.left) {
            let n = a.end.min(to).saturating_sub(a.start.max(from));
            if n == 0 {
                continue;
            }
            if a.left_by == id || a.left_by == 0 {
                own += n;
            } else {
                other += n;
                if a.sole != 2 {
                    others.push((a.start, a.end));
                }
            }
        }
    }
    if own + other > 0 {
        count(TAKEN_OVER, 1);
        count(TAKEN_OVER_BYTES, own + other);
    }
    if own > 0 {
        count(if dwords { TAKEN_OWN_DWORDS } else { TAKEN_OWN_WHOLE }, own);
    }
    if other > 0 {
        count(TAKEN_OTHER, other);
    }
    if !others.is_empty() && exact_land() {
        let mut map = ALLOCS.write().unwrap_or_else(|e| e.into_inner());
        for (s, e) in others {
            if let Some(a) = map.get_mut(&s).filter(|a| a.end == e && a.sole != 2) {
                a.sole = 2;
                count(NOT_SOLE, 1);
                bump(a.start, a.end);
            }
        }
    }
}

/// `VICTORY_RECOMP_LAND`: whether `[from, to)` lies over an allocation with
/// shaders' writes left on the card (a refresh then compares, and never
/// sends title bytes up whole).
pub(crate) fn left_over(from: usize, to: usize) -> bool {
    let (from, to) = (from as u64, to as u64);
    if !known() || !exact_land() || from >= to || !any_in(&LEFT_IN, from, to) {
        return false;
    }
    let map = ALLOCS.read().unwrap_or_else(|e| e.into_inner());
    let first = map.range(..from).next_back().filter(|(_, a)| a.end > from).map_or(from, |(&k, _)| k);
    map.range(first..to).any(|(_, a)| a.left && a.end > from)
}

/// Whether a title texture in memory at `at` is not read back.
pub(crate) fn texture_not_back(at: u64) -> bool {
    if !known() || at == 0 {
        return false;
    }
    match holding(at, at + 1) {
        Some(a) if a.access & 2 == 0 => {
            if leaves() {
                count(TEXTURES_LEFT, 1);
                true
            } else {
                count(WOULD_LEAVE, 1);
                false
            }
        }
        Some(_) => {
            count(TEXTURES_KEPT, 1);
            false
        }
        None => false,
    }
}

/// Whether picked views leave out the copy `[start, start + len)` (`whole`:
/// a buffer of its own).
pub(crate) fn picked_not(start: u64, len: u64, whole: bool) -> bool {
    if !known() || len == 0 {
        return false;
    }
    let end = start.saturating_add(len);
    let left = holding(start, end).is_some_and(|a| a.no_back(MODE.load(Relaxed), whole.then_some((start, end))));
    if left && leaves() {
        count(PICKED_LEFT, 1);
        return true;
    }
    false
}

// ---------------------------------------------------------------------------
// Refreshes of synced GPU-only memory.

/// The parts of `[from, to)` the copy `id` holds synced (allocations of
/// `cpu_access` 0 it brought up whole, nothing written there since), pushed
/// onto `out`; their bytes. With the check they are said, not left out (the
/// caller looks).
pub(crate) fn synced_parts(id: u64, from: usize, to: usize, out: &mut Vec<(usize, usize)>) -> u64 {
    let (lo, hi) = (from as u64, to as u64);
    if !known() || lo >= hi || !syncing() || !any_in(&SYNCED_IN, lo, hi) {
        return 0;
    }
    if let Some(a) = holding(lo, hi) {
        if a.access == 0 && a.synced_by(id) {
            out.push((from, to));
            return hi - lo;
        }
        return 0;
    }
    let map = ALLOCS.read().unwrap_or_else(|e| e.into_inner());
    let first = map.range(..lo).next_back().filter(|(_, a)| a.end > lo).map_or(lo, |(&k, _)| k);
    let mut bytes = 0;
    for a in map.range(first..hi).map(|(_, a)| a) {
        if a.access == 0 && a.synced_by(id) {
            let (a0, a1) = (a.start.max(lo), a.end.min(hi));
            if a0 < a1 {
                out.push((a0 as usize, a1 as usize));
                bytes += a1 - a0;
            }
        }
    }
    bytes
}

/// Whether all of `[from, to)` is synced for the copy `id`.
pub(crate) fn all_synced(id: u64, from: usize, to: usize) -> bool {
    let (lo, hi) = (from as u64, to as u64);
    known() && lo < hi && syncing() && any_in(&SYNCED_IN, lo, hi) && holding(lo, hi).is_some_and(|a| a.access == 0 && a.synced_by(id))
}

/// Before a refresh of `[from, to)`: the writes seen there so far, for
/// [`brought_up`] (`None`: nothing to sync, or too wide a range).
pub(crate) fn writes_seen(from: usize, to: usize) -> Option<u64> {
    let (lo, hi) = (from as u64, to as u64);
    if !known() || lo >= hi || !syncing() || (hi - 1) >> BUCKET_SHIFT >= (lo >> BUCKET_SHIFT) + 256 {
        return None;
    }
    Some(buckets(lo, hi).fold(0u64, |s, b| s.wrapping_add(WRITE_GEN[b].load(Acquire))))
}

/// The copy `id` brought `[from, to)` up to date, with no write seen there
/// since [`writes_seen`] said `since`: allocations of `cpu_access` 0 wholly
/// inside are synced for it.
pub(crate) fn brought_up(id: u64, from: usize, to: usize, since: u64) {
    let (lo, hi) = (from as u64, to as u64);
    if !known() || lo >= hi || id == 0 || !syncing() {
        return;
    }
    // (`VICTORY_RECOMP_REFRESH`: only allocations old enough, that the title
    // has filled after allocating them.)
    let quiet = (PARTS.load(Relaxed) && REFRESH.load(Relaxed)).then(|| (now_ms(), QUIET_MS.load(Relaxed)));
    let old = |a: &Alloc| quiet.is_none_or(|(now, q)| now.wrapping_sub(a.born) >= q);
    // (`VICTORY_RECOMP_REFRESH=2`: only on pages of their own; with the
    // check all are synced, counted by class.)
    let own = PAGES.load(Relaxed) && CHECK.load(Relaxed) == 0;
    let wanted = |a: &Alloc| {
        a.access == 0 && a.start >= lo && a.end <= hi && !a.synced_by(id) && a.synced.contains(&0) && old(a) && (!own || a.page_isolated())
    };
    if let Some(a) = holding(lo, hi) {
        // (Inside one allocation: synced only if it is all of it.)
        if !wanted(&a) {
            return;
        }
    } else {
        let map = ALLOCS.read().unwrap_or_else(|e| e.into_inner());
        if !map.range(lo..hi).any(|(_, a)| wanted(a)) {
            return;
        }
    }
    let mut map = ALLOCS.write().unwrap_or_else(|e| e.into_inner());
    // (Under the lock that writes seen take too: one seen after this look
    // undoes what is synced here.)
    if writes_seen(from, to) != Some(since) {
        count(RACED, 1);
        return;
    }
    let first = map.range(..=lo).next_back().map_or(lo, |(&k, _)| k);
    let mut marked = Vec::new();
    for (&k, a) in map.range_mut(first..hi) {
        let was = a.any_synced();
        if wanted(a)
            && let Some(slot) = a.synced.iter_mut().find(|s| **s == 0)
        {
            *slot = id;
            if !was {
                count_in(&SYNCED_IN, a.start, a.end, true);
            }
            bump(a.start, a.end);
            marked.push(k);
        }
    }
    // A write seen meanwhile either finds them synced (and waits for this
    // lock to undo it) or is seen here: undone now.
    std::sync::atomic::fence(SeqCst);
    if writes_seen(from, to) != Some(since) {
        count(RACED, 1);
        for k in marked {
            if let Some(a) = map.get_mut(&k)
                && a.any_synced()
            {
                a.synced = [0; SYNCED_BY];
                count_in(&SYNCED_IN, a.start, a.end, false);
                bump(a.start, a.end);
            }
        }
    }
}

/// Something wrote title memory `[at, at + len)` (ours, the kernel's, a
/// landing, a title's write fault), or its mapping changed: no copy holds
/// the allocations there synced any more.
pub(crate) fn invalidate(at: usize, len: usize) {
    let (lo, hi) = (at as u64, at.saturating_add(len.max(1)) as u64);
    if !ANY.load(Acquire) {
        return;
    }
    // (Before the look at what is synced: a sync after it sees this.)
    buckets(lo, hi).for_each(|b| {
        WRITE_GEN[b].fetch_add(1, Release);
    });
    std::sync::atomic::fence(SeqCst);
    if !any_in(&SYNCED_IN, lo, hi) {
        return;
    }
    let t = std::time::Instant::now();
    let mut map = ALLOCS.write().unwrap_or_else(|e| e.into_inner());
    let first = map.range(..lo).next_back().filter(|(_, a)| a.end > lo).map_or(lo, |(&k, _)| k);
    let mut n = 0;
    for a in map.range_mut(first..hi).map(|(_, a)| a) {
        if a.any_synced() {
            a.synced = [0; SYNCED_BY];
            count_in(&SYNCED_IN, a.start, a.end, false);
            bump(a.start, a.end);
            n += 1;
        }
    }
    drop(map);
    count(INVALIDATED, n);
    count(LOOKUP_NS, t.elapsed().as_nanos() as u64);
}

/// The title's memory `[at, at + len)` is freed or unmapped: allocations
/// there are forgotten (their frees may not come through the freer).
pub(crate) fn gone(at: usize, len: usize) {
    let (lo, hi) = (at as u64, at.saturating_add(len) as u64);
    if !ANY.load(Acquire) || lo >= hi {
        return;
    }
    let mut map = ALLOCS.write().unwrap_or_else(|e| e.into_inner());
    let first = map.range(..lo).next_back().filter(|(_, a)| a.end > lo).map_or(lo, |(&k, _)| k);
    let keys: Vec<u64> = map.range(first..hi).map(|(&k, _)| k).collect();
    for k in keys {
        if let Some(old) = map.remove(&k) {
            live(&old, false);
            forget(&old);
        }
    }
}

/// A refresh of a copy left out `bytes`.
pub(crate) fn refresh_left(bytes: u64) {
    count(REFRESH_LEFT, 1);
    count(REFRESH_LEFT_BYTES, bytes);
}

/// An asking ahead left out for a synced copy.
pub(crate) fn ask_left() {
    count(ASKS_LEFT, 1);
}

/// `VICTORY_RECOMP_CHECK=1` (with the refresh part, or no part set): the
/// copy `id` would leave out its asking ahead (`asking`) or a whole refresh
/// of `[from, to)` were it not checking: counted, by the rule that would
/// (all synced allocations, or only those on pages of their own:
/// `VICTORY_RECOMP_REFRESH=2`). As often as `ask_left` and `refresh_left`
/// would count.
pub(crate) fn would_left(id: u64, from: usize, to: usize, asking: bool) {
    if CHECK.load(Relaxed) != 1 || (PARTS.load(Relaxed) && !REFRESH.load(Relaxed)) || !all_synced(id, from, to) {
        return;
    }
    let own = holding(from as u64, to as u64).is_some_and(|a| a.page_isolated());
    let bytes = (to - from) as u64;
    if asking {
        count(WOULD_ASK, 1);
        count(WOULD_ASK_BYTES, bytes);
        if own {
            count(WOULD_ASK_OWN, 1);
            count(WOULD_ASK_OWN_BYTES, bytes);
        }
    } else {
        count(WOULD_WHOLE, 1);
        count(WOULD_WHOLE_BYTES, bytes);
        if own {
            count(WOULD_WHOLE_OWN, 1);
            count(WOULD_WHOLE_OWN_BYTES, bytes);
        }
    }
}

/// `VICTORY_RECOMP_CHECK=1`: a refresh that would have been left out, of
/// `bytes`, was done.
pub(crate) fn checked(bytes: u64) {
    count(WOULD_REFRESH, 1);
    count(WOULD_REFRESH_BYTES, bytes);
}

/// What the check found of one part `[from, to)` (inside one allocation) of
/// a refresh it would leave out, of the copy `id` (`kind`, `guarded`: its
/// memory is guarded, where a write of the title's faults and is seen):
/// `moved` bytes the refresh took, and `changed` what title memory held
/// that the copy's CPU side did not, before it (bytes, `[first, last)`
/// addresses), `None` if it could not be compared. Only changed bytes make
/// the skip wrong; moved but unchanged ones are the write watch's pages and
/// pages held in part.
pub(crate) fn checked_part(id: u64, kind: &'static str, guarded: bool, from: usize, to: usize, moved: u64, changed: Option<(u64, usize, usize)>) {
    // (By class: the exact rule, `VICTORY_RECOMP_REFRESH=2`, would leave out
    // only parts of allocations on pages of their own. There a page the
    // write watch says written is the allocation's alone: `moved` on whole
    // pages is a write into it, whatever the compare says.)
    let own = holding(from as u64, to as u64).is_some_and(|a| a.page_isolated());
    if own {
        count(PART_OWN, 1);
        count(PART_OWN_BYTES, (to - from) as u64);
        if moved > 0 {
            count(MOVED_OWN, 1);
            count(MOVED_OWN_BYTES, moved);
            if changed.is_none() {
                count(UNCOMPARED_OWN, 1);
            }
        }
        if changed.is_some_and(|c| c.0 > 0) {
            count(WRONG_OWN, 1);
        }
    }
    match changed {
        None => {
            if moved > 0 {
                count(UNCOMPARED, 1);
                count(UNCOMPARED_BYTES, moved);
            }
            return;
        }
        Some((0, _, _)) => {
            if moved > 0 {
                count(MOVED_SAME, 1);
                count(MOVED_SAME_BYTES, moved);
            }
            return;
        }
        Some(_) => {}
    }
    let Some((bytes, first, last)) = changed else {
        return;
    };
    count(WRONG, 1);
    count(WRONG_BYTES, bytes);
    if moved == 0 {
        // (Changed and not taken: the write watch did not see it either.)
        count(WRONG_UNSEEN, 1);
    }
    static SAID: AtomicU64 = AtomicU64::new(0);
    let now = now_ms();
    let found = {
        let mut map = ALLOCS.write().unwrap_or_else(|e| e.into_inner());
        let (lo, hi) = (from as u64, to as u64);
        let key = map.range(..=lo).next_back().filter(|(_, a)| a.end >= hi).map(|(&k, _)| k);
        key.and_then(|k| map.get_mut(&k)).map(|a| {
            a.wrongs = a.wrongs.saturating_add(1);
            *a
        })
    };
    let Some(a) = found else {
        return;
    };
    let age = now.wrapping_sub(a.born);
    if age < QUIET_MS.load(Relaxed) {
        count(WRONG_YOUNG, 1);
    }
    if a.wrongs == 1 {
        count(WRONG_ALLOCS, 1);
    }
    let said = SAID.fetch_add(1, Relaxed) + 1;
    if (a.wrongs == 1 && said <= 256) || said.is_power_of_two() {
        tracing::warn!(
            said,
            copy = id,
            kind,
            guarded,
            alloc = format_args!("{:#x}", a.start),
            alloc_bytes = a.end - a.start,
            cpu_access = a.access,
            heap = a.heap,
            on_own_pages = a.page_isolated(),
            age_ms = age,
            times = a.wrongs,
            changed_at = format_args!("+{:#x}", first as u64 - a.start),
            changed_span = last - first,
            changed_bytes = bytes,
            part = format_args!("{from:#x}..{to:#x}"),
            moved,
            shaders_left = a.left,
            "GPU memory the title said only the GPU uses changed with no write seen, synced in a host copy: \
             leaving its refresh out would have left the copy stale (VICTORY_RECOMP_CHECK=1)"
        );
    }
}

// ---------------------------------------------------------------------------
// Counts and the frame line.

const ALLOCATED: usize = 0;
const FREED: usize = 1;
const LEFT: usize = 2;
const SPLIT: usize = 3;
const LEFT_BYTES: usize = 4;
const KEPT: usize = 5;
const WOULD_LEAVE: usize = 6;
const WOULD_LEAVE_BYTES: usize = 7;
const TEXTURES_LEFT: usize = 8;
const TEXTURES_KEPT: usize = 9;
const PICKED_LEFT: usize = 10;
const REFRESH_LEFT: usize = 11;
const REFRESH_LEFT_BYTES: usize = 12;
const ASKS_LEFT: usize = 13;
const WOULD_REFRESH: usize = 14;
const WOULD_REFRESH_BYTES: usize = 15;
const WRONG: usize = 16;
const WRONG_BYTES: usize = 17;
const INVALIDATED: usize = 18;
const TAKEN_OVER: usize = 19;
const TAKEN_OVER_BYTES: usize = 20;
const LOOKUP_NS: usize = 21;
const RACED: usize = 22;
const NOT_CARDED: usize = 23;
const SOLE: usize = 24;
const NOT_SOLE: usize = 25;
const TAKEN_OWN_DWORDS: usize = 26;
const TAKEN_OWN_WHOLE: usize = 27;
const TAKEN_OTHER: usize = 28;
const UNCOMPARED: usize = 29;
const UNCOMPARED_BYTES: usize = 30;
const MOVED_SAME: usize = 31;
const MOVED_SAME_BYTES: usize = 32;
const WRONG_UNSEEN: usize = 33;
const WRONG_YOUNG: usize = 34;
const WRONG_ALLOCS: usize = 35;
const WOULD_ASK: usize = 36;
const WOULD_ASK_BYTES: usize = 37;
const WOULD_ASK_OWN: usize = 38;
const WOULD_ASK_OWN_BYTES: usize = 39;
const WOULD_WHOLE: usize = 40;
const WOULD_WHOLE_BYTES: usize = 41;
const WOULD_WHOLE_OWN: usize = 42;
const WOULD_WHOLE_OWN_BYTES: usize = 43;
const PART_OWN: usize = 44;
const PART_OWN_BYTES: usize = 45;
const WRONG_OWN: usize = 46;
const MOVED_OWN: usize = 47;
const MOVED_OWN_BYTES: usize = 48;
const UNCOMPARED_OWN: usize = 49;
const COUNTS: usize = 50;

static PERIOD: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

#[inline]
fn count(i: usize, n: u64) {
    if n != 0 {
        PERIOD[i].fetch_add(n, Relaxed);
    }
}

/// The frame line (with the others, every few seconds).
pub(crate) fn report(frames: f64) {
    let m = MODE.load(Relaxed);
    if m == 0 || frames <= 0.0 {
        return;
    }
    let p: [u64; COUNTS] = std::array::from_fn(|i| PERIOD[i].swap(0, Relaxed));
    let per = |n: u64| n as f64 / frames;
    let mb = |n: u64| n as f64 / 1e6 / frames;
    let l: [(u64, f64); 4] = std::array::from_fn(|i| (LIVE[i][0].load(Relaxed), LIVE[i][1].load(Relaxed) as f64 / 1e6));
    tracing::info!(
        "GPU memory by the title's CPU access (VICTORY_RECOMP_READBACK={m}, check {}): allocations known: GPU-only {} ({:.0} MB), CPU-written {} ({:.0} MB), \
         read back {} ({:.0} MB), both {} ({:.0} MB); per frame: {:.0} allocated, {:.0} freed; shaders' writes left on the card {:.0} (+{:.0} in part, {:.2} MB), \
         declared {:.0}; would leave {:.0} ({:.2} MB); refreshes left out {:.0} ({:.2} MB), askings left out {:.0}; checked refreshes {:.0} ({:.2} MB), \
         wrong {:.0} ({:.3} MB); syncs undone {:.0}, raced {:.0}; textures not read back {:.0} / read back {:.0}; picked left out {:.0}; title bytes taken over \
         writes left on the card {:.0} ({:.3} MB); {:.2} ms looking up",
        CHECK.load(Relaxed),
        l[0].0,
        l[0].1,
        l[1].0,
        l[1].1,
        l[2].0,
        l[2].1,
        l[3].0,
        l[3].1,
        per(p[ALLOCATED]),
        per(p[FREED]),
        per(p[LEFT]),
        per(p[SPLIT]),
        mb(p[LEFT_BYTES]),
        per(p[KEPT]),
        per(p[WOULD_LEAVE]),
        mb(p[WOULD_LEAVE_BYTES]),
        per(p[REFRESH_LEFT]),
        mb(p[REFRESH_LEFT_BYTES]),
        per(p[ASKS_LEFT]),
        per(p[WOULD_REFRESH]),
        mb(p[WOULD_REFRESH_BYTES]),
        per(p[WRONG]),
        mb(p[WRONG_BYTES]),
        per(p[INVALIDATED]),
        per(p[RACED]),
        per(p[TEXTURES_LEFT]),
        per(p[TEXTURES_KEPT]),
        per(p[PICKED_LEFT]),
        per(p[TAKEN_OVER]),
        mb(p[TAKEN_OVER_BYTES]),
        p[LOOKUP_NS] as f64 / 1e6 / frames,
    );
    if PARTS.load(Relaxed) || CHECK.load(Relaxed) == 1 {
        tracing::info!(
            "GPU memory by CPU access, exactly (VICTORY_RECOMP_LAND={}, VICTORY_RECOMP_REFRESH={}, check {}): per frame: checked refreshes' parts \
             changed by the title {:.1} ({:.3} MB; {:.1} not seen by the write watch either, {:.1} in allocations younger than {} ms, {:.1} allocations \
             found changed for the first time), moved but unchanged {:.1} ({:.3} MB), not compared {:.1} ({:.3} MB); writes declared, the copy not \
             on the card {:.1}; allocations settled sole {:.1} / held by other copies {:.1}; title bytes taken over writes left on the card: by \
             their copy as dwords {:.3} MB (harmless), by their copy whole {:.3} MB (over shaders' writes), by another copy {:.3} MB (old bytes)",
            u8::from(LAND.load(Relaxed)),
            u8::from(REFRESH.load(Relaxed)),
            CHECK.load(Relaxed),
            per(p[WRONG]),
            mb(p[WRONG_BYTES]),
            per(p[WRONG_UNSEEN]),
            per(p[WRONG_YOUNG]),
            QUIET_MS.load(Relaxed),
            per(p[WRONG_ALLOCS]),
            per(p[MOVED_SAME]),
            mb(p[MOVED_SAME_BYTES]),
            per(p[UNCOMPARED]),
            mb(p[UNCOMPARED_BYTES]),
            per(p[NOT_CARDED]),
            per(p[SOLE]),
            per(p[NOT_SOLE]),
            mb(p[TAKEN_OWN_DWORDS]),
            mb(p[TAKEN_OWN_WHOLE]),
            mb(p[TAKEN_OTHER]),
        );
    }
    if CHECK.load(Relaxed) == 1 && (!PARTS.load(Relaxed) || REFRESH.load(Relaxed)) {
        tracing::info!(
            "GPU memory by CPU access, the exact rule (VICTORY_RECOMP_REFRESH=2: allocations on 4 KiB pages of their own; check 1): per frame: \
             would leave out askings ahead {:.1} ({:.1} MB of copies; on pages of their own {:.1}, {:.1} MB), whole refreshes {:.1} ({:.2} MB; \
             on pages of their own {:.1}, {:.2} MB); checked refreshes' parts on pages of their own {:.1} ({:.2} MB) of which changed by the title \
             {:.2}, written by the write watch's pages {:.2} ({:.3} MB; {:.2} not compared)",
            per(p[WOULD_ASK]),
            mb(p[WOULD_ASK_BYTES]),
            per(p[WOULD_ASK_OWN]),
            mb(p[WOULD_ASK_OWN_BYTES]),
            per(p[WOULD_WHOLE]),
            mb(p[WOULD_WHOLE_BYTES]),
            per(p[WOULD_WHOLE_OWN]),
            mb(p[WOULD_WHOLE_OWN_BYTES]),
            per(p[PART_OWN]),
            mb(p[PART_OWN_BYTES]),
            per(p[WRONG_OWN]),
            per(p[MOVED_OWN]),
            mb(p[MOVED_OWN_BYTES]),
            per(p[UNCOMPARED_OWN]),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static LOCK: Mutex<()> = Mutex::new(());

    /// The lock of these tests; off and empty again when dropped (other
    /// tests run beside them).
    struct Reset(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);

    impl Drop for Reset {
        fn drop(&mut self) {
            MODE.store(0, Release);
            set_parts(false, false, Some(3000));
            set_pages(false);
            ANY.store(false, Release);
            ALLOCS.write().unwrap_or_else(|e| e.into_inner()).clear();
        }
    }

    fn reset(mode: u8, check: u8) -> Reset {
        let g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        ALLOCS.write().unwrap().clear();
        for l in &LIVE {
            l[0].store(0, Relaxed);
            l[1].store(0, Relaxed);
        }
        for b in SYNCED_IN.iter().chain(LEFT_IN.iter()) {
            b.store(0, Relaxed);
        }
        set_mode(mode, check);
        set_parts(false, false, None);
        set_pages(false);
        ANY.store(false, Release);
        Reset(g)
    }

    #[test]
    fn rule_1_leaves_gpu_only_pages_and_whole_buffers() {
        let _g = reset(1, 0);
        on_alloc(0xd8000_0000, 0x28000, 0, 1);
        on_alloc(0xd8010_0100, 0x800, 0, 1);
        on_alloc(0xd8020_0000, 0x10000, 1, 1);
        on_alloc(0xd8030_0000, 0x4000, 2, 1);
        on_alloc(0xd8040_0000, 0x40000, 3, 1);
        assert_eq!(landing(0xd8000_0000, 0x28000, None, true, true, 1, &|_, _| true), Landing::Left(false));
        // Not watched: everything declared.
        assert_eq!(landing(0xd8000_0000, 0x28000, None, false, true, 1, &|_, _| true), Landing::Whole);
        assert_eq!(landing(0xd8010_0100, 0x800, None, true, true, 1, &|_, _| true), Landing::Whole);
        assert_eq!(landing(0xd8010_0100, 0x800, Some((0xd8010_0100, 0xd8010_0900)), true, true, 1, &|_, _| true), Landing::Left(true));
        assert_eq!(landing(0xd8020_0000, 0x10000, Some((0xd8020_0000, 0xd8021_0000)), true, true, 1, &|_, _| true), Landing::Whole);
        assert_eq!(landing(0xd8030_0000, 0x4000, Some((0xd8030_0000, 0xd8030_4000)), true, true, 1, &|_, _| true), Landing::Whole);
        assert_eq!(landing(0xd9999_0000, 0x4000, None, true, true, 1, &|_, _| true), Landing::Whole);
        assert!(texture_not_back(0xd8000_0000));
        assert!(texture_not_back(0xd8020_0000));
        assert!(!texture_not_back(0xd8030_0000));
        assert!(!texture_not_back(0xd8040_0000));
        assert!(!texture_not_back(0xd9999_0000));
        on_free(0xd8000_0000);
        assert_eq!(landing(0xd8000_0000, 0x28000, None, true, true, 1, &|_, _| true), Landing::Whole);
        assert!(!texture_not_back(0xd8000_0000));
    }

    #[test]
    fn a_wide_range_keeps_what_is_read_and_unknown() {
        let _g = reset(1, 0);
        on_alloc(0xd5000_0000, 0x1000, 0, 1);
        on_alloc(0xd5000_1000, 0x1000, 2, 1);
        on_alloc(0xd5000_2000, 0x1000, 0, 1);
        assert_eq!(
            landing(0xd5000_0000, 0x4000, None, true, true, 1, &|_, _| true),
            Landing::Parts(vec![(0xd5000_1000, 0xd5000_2000), (0xd5000_3000, 0xd5000_4000)], false)
        );
        // Taking title bytes over what was left is counted.
        PERIOD[TAKEN_OVER_BYTES].store(0, Relaxed);
        taken(0xd5000_0800, 0xd5000_2800, 1, false);
        assert_eq!(PERIOD[TAKEN_OVER_BYTES].load(Relaxed), 0x800 + 0x800);
    }

    #[test]
    fn rule_2_and_a_reallocation_over_a_stale_one() {
        let _g = reset(2, 0);
        on_alloc(0xd6000_0000, 0x4000, 0, 1);
        assert_eq!(landing(0xd6000_0000, 0x4000, None, true, true, 1, &|_, _| true), Landing::Left(true));
        on_alloc(0xd6000_0000, 0x4000, 2, 1);
        assert_eq!(landing(0xd6000_0000, 0x4000, None, true, true, 1, &|_, _| true), Landing::Whole);
        on_alloc(0xd6010_0100, 0x200, 1, 1);
        assert_eq!(landing(0xd6010_0100, 0x200, None, true, true, 1, &|_, _| true), Landing::Left(true));
    }

    #[test]
    fn the_check_leaves_nothing_but_counts() {
        let _g = reset(2, 2);
        on_alloc(0xd6000_0000, 0x4000, 0, 1);
        PERIOD[WOULD_LEAVE].store(0, Relaxed);
        assert_eq!(landing(0xd6000_0000, 0x4000, None, true, true, 1, &|_, _| true), Landing::Whole);
        assert!(!texture_not_back(0xd6000_0000));
        assert_eq!(PERIOD[WOULD_LEAVE].load(Relaxed), 2);
    }

    #[test]
    fn synced_by_copy_and_undone_by_writes() {
        let _g = reset(1, 0);
        on_alloc(0xd7000_0000, 0x4000, 0, 1);
        on_alloc(0xd7000_4000, 0x4000, 0, 1);
        on_alloc(0xd7000_8000, 0x4000, 1, 1);
        on_alloc(0xd7000_c100, 0x800, 0, 1);
        let parts = |id, a: usize, b: usize| {
            let mut v = Vec::new();
            synced_parts(id, a, b, &mut v);
            v
        };
        assert!(parts(7, 0xd7000_0000, 0xd7001_0000).is_empty());
        // Half of one: not synced.
        brought_up(7, 0xd7000_0000, 0xd7000_2000, writes_seen(0xd7000_0000, 0xd7000_2000).unwrap());
        assert!(!all_synced(7, 0xd7000_0000, 0xd7000_2000));
        brought_up(7, 0xd7000_0000, 0xd7001_0000, writes_seen(0xd7000_0000, 0xd7001_0000).unwrap());
        assert!(all_synced(7, 0xd7000_0000, 0xd7000_4000));
        assert!(all_synced(7, 0xd7000_4100, 0xd7000_4200));
        // Another copy holds nothing synced.
        assert!(!all_synced(8, 0xd7000_0000, 0xd7000_4000));
        assert!(!all_synced(7, 0xd7000_8000, 0xd7000_c000));
        // Unaligned GPU-only allocations sync too (refreshes are by byte).
        assert!(all_synced(7, 0xd7000_c100, 0xd7000_c900));
        assert_eq!(
            parts(7, 0xd7000_2000, 0xd7000_d000),
            vec![(0xd7000_2000, 0xd7000_4000), (0xd7000_4000, 0xd7000_8000), (0xd7000_c100, 0xd7000_c900)]
        );
        invalidate(0xd7000_1000, 0x100);
        assert!(!all_synced(7, 0xd7000_0000, 0xd7000_4000));
        assert!(all_synced(7, 0xd7000_4000, 0xd7000_8000));
        on_free(0xd7000_4000);
        assert!(!all_synced(7, 0xd7000_4000, 0xd7000_8000));
        gone(0xd7000_c000, 0x1000);
        assert!(!all_synced(7, 0xd7000_c100, 0xd7000_c900));
        assert_eq!(SYNCED_IN[bucket_index(0xd7000_0000)].load(Relaxed), 0);
    }

    #[test]
    fn a_write_during_the_refresh_keeps_it_unsynced() {
        let _g = reset(1, 0);
        on_alloc(0xdb000_0000, 0x4000, 0, 1);
        let since = writes_seen(0xdb000_0000, 0xdb000_4000).unwrap();
        // Written after the refresh asked, before it is done.
        invalidate(0xdb000_1000, 4);
        brought_up(3, 0xdb000_0000, 0xdb000_4000, since);
        assert!(!all_synced(3, 0xdb000_0000, 0xdb000_4000));
        let since = writes_seen(0xdb000_0000, 0xdb000_4000).unwrap();
        brought_up(3, 0xdb000_0000, 0xdb000_4000, since);
        assert!(all_synced(3, 0xdb000_0000, 0xdb000_4000));
    }

    fn bucket_index(at: u64) -> usize {
        (at >> BUCKET_SHIFT) as usize & (BUCKETS - 1)
    }

    #[test]
    fn a_cached_answer_goes_stale_with_its_bucket() {
        let _g = reset(1, 0);
        on_alloc(0xd9000_0000, 0x4000, 0, 1);
        assert_eq!(landing(0xd9000_0000, 0x1000, None, true, true, 1, &|_, _| true), Landing::Left(false));
        // Freed and given out read back, in the same thread: not the cached answer.
        on_free(0xd9000_0000);
        on_alloc(0xd9000_0000, 0x4000, 3, 1);
        assert_eq!(landing(0xd9000_0000, 0x1000, None, true, true, 1, &|_, _| true), Landing::Whole);
    }

    #[test]
    fn off_knows_nothing() {
        let _g = reset(0, 0);
        on_alloc(0xda000_0000, 0x4000, 0, 1);
        assert_eq!(landing(0xda000_0000, 0x1000, None, true, true, 1, &|_, _| true), Landing::Whole);
        assert!(!texture_not_back(0xda000_0000));
        brought_up(1, 0xda000_0000, 0xda000_4000, 0);
        assert!(!all_synced(1, 0xda000_0000, 0xda000_4000));
    }

    #[test]
    fn exact_landings_only_on_the_card_and_in_sole_allocations() {
        let _g = reset(1, 0);
        set_parts(true, false, None);
        on_alloc(0xdc000_0000, 0x4000, 0, 1);
        on_alloc(0xdc000_4000, 0x4000, 0, 1);
        on_alloc(0xdc000_8000, 0x4000, 0, 1);
        // Not on the card: declared.
        assert_eq!(landing(0xdc000_0000, 0x4000, None, true, false, 1, &|_, _| true), Landing::Whole);
        // On the card, sole: left, and dwords always sent.
        assert_eq!(landing(0xdc000_0000, 0x4000, None, true, true, 1, &|_, _| true), Landing::Left(true));
        // Held by another copy too: declared (asked once).
        assert_eq!(landing(0xdc000_4000, 0x4000, None, true, true, 1, &|_, _| false), Landing::Whole);
        assert_eq!(landing(0xdc000_4000, 0x4000, None, true, true, 1, &|_, _| true), Landing::Whole);
        // Another copy's writes left there already: declared from then on.
        assert_eq!(landing(0xdc000_0000, 0x4000, None, true, true, 2, &|_, _| true), Landing::Whole);
        assert_eq!(landing(0xdc000_0000, 0x4000, None, true, true, 1, &|_, _| true), Landing::Whole);
        // Another copy takes bytes over writes left: counted, declared after.
        assert_eq!(landing(0xdc000_8000, 0x4000, None, true, true, 1, &|_, _| true), Landing::Left(true));
        assert!(left_over(0xdc000_8000, 0xdc000_8100));
        PERIOD[TAKEN_OTHER].store(0, Relaxed);
        PERIOD[TAKEN_OWN_DWORDS].store(0, Relaxed);
        taken(0xdc000_8000, 0xdc000_8100, 1, true);
        assert_eq!(PERIOD[TAKEN_OWN_DWORDS].load(Relaxed), 0x100);
        taken(0xdc000_8000, 0xdc000_8100, 5, true);
        assert_eq!(PERIOD[TAKEN_OTHER].load(Relaxed), 0x100);
        assert_eq!(landing(0xdc000_8000, 0x4000, None, true, true, 1, &|_, _| true), Landing::Whole);
        // The refreshes are not left out (nor synced) with the landing part alone.
        assert!(!refreshes_left());
        brought_up(1, 0xdc000_0000, 0xdc000_c000, writes_seen(0xdc000_0000, 0xdc000_c000).unwrap_or(0));
        assert!(!all_synced(1, 0xdc000_0000, 0xdc000_4000));
    }

    #[test]
    fn refresh_part_waits_for_quiet_allocations() {
        let _g = reset(1, 0);
        set_parts(false, true, Some(60_000));
        on_alloc(0xdd000_0000, 0x4000, 0, 1);
        brought_up(1, 0xdd000_0000, 0xdd000_4000, writes_seen(0xdd000_0000, 0xdd000_4000).unwrap());
        assert!(!all_synced(1, 0xdd000_0000, 0xdd000_4000));
        // Landings are not left out with the refresh part alone.
        assert_eq!(landing(0xdd000_0000, 0x4000, None, true, true, 1, &|_, _| true), Landing::Whole);
        set_parts(false, true, Some(0));
        brought_up(1, 0xdd000_0000, 0xdd000_4000, writes_seen(0xdd000_0000, 0xdd000_4000).unwrap());
        assert!(all_synced(1, 0xdd000_0000, 0xdd000_4000));
        assert!(refreshes_left());
    }

    #[test]
    fn the_exact_refresh_rule_syncs_only_allocations_on_their_own_pages() {
        let _g = reset(1, 0);
        set_parts(false, true, Some(0));
        set_pages(true);
        // On pages of its own, and a small one sharing its page (t69's kind).
        on_alloc(0xdf000_0000, 0x4000, 0, 1);
        on_alloc(0xdf000_4c00, 0x1c00, 0, 1);
        on_alloc(0xdf000_6800, 0x1800, 0, 1);
        let (lo, hi) = (0xdf000_0000usize, 0xdf000_8000usize);
        brought_up(1, lo, hi, writes_seen(lo, hi).unwrap());
        assert!(all_synced(1, 0xdf000_0000, 0xdf000_4000));
        assert!(!all_synced(1, 0xdf000_4c00, 0xdf000_6800));
        assert!(!all_synced(1, 0xdf000_6800, 0xdf000_8000));
        let mut parts = Vec::new();
        synced_parts(1, lo, hi, &mut parts);
        assert_eq!(parts, vec![(0xdf000_0000, 0xdf000_4000)]);
        // The plain rule syncs them all.
        set_pages(false);
        brought_up(1, lo, hi, writes_seen(lo, hi).unwrap());
        assert!(all_synced(1, 0xdf000_4c00, 0xdf000_6800));
    }

    #[test]
    fn the_check_syncs_all_and_counts_by_class() {
        let _g = reset(1, 1);
        set_parts(false, true, Some(0));
        set_pages(true);
        on_alloc(0xe0000_0000, 0x4000, 0, 1);
        on_alloc(0xe0000_4c00, 0x1c00, 0, 1);
        let (lo, hi) = (0xe0000_0000usize, 0xe0000_8000usize);
        brought_up(1, lo, hi, writes_seen(lo, hi).unwrap());
        // Checked, not left out.
        assert!(!refreshes_left());
        assert!(all_synced(1, 0xe0000_4c00, 0xe0000_6800));
        for i in [WOULD_ASK, WOULD_ASK_OWN, WOULD_WHOLE, WOULD_WHOLE_OWN, PART_OWN, WRONG_OWN, MOVED_OWN, WRONG] {
            PERIOD[i].store(0, Relaxed);
        }
        would_left(1, 0xe0000_0000, 0xe0000_4000, true);
        would_left(1, 0xe0000_4c00, 0xe0000_6800, true);
        would_left(1, 0xe0000_4c00, 0xe0000_6800, false);
        // Not synced for another copy: nothing.
        would_left(2, 0xe0000_0000, 0xe0000_4000, true);
        assert_eq!(PERIOD[WOULD_ASK].load(Relaxed), 2);
        assert_eq!(PERIOD[WOULD_ASK_OWN].load(Relaxed), 1);
        assert_eq!(PERIOD[WOULD_WHOLE].load(Relaxed), 1);
        assert_eq!(PERIOD[WOULD_WHOLE_OWN].load(Relaxed), 0);
        checked_part(1, "card", false, 0xe0000_4c00, 0xe0000_6800, 1024, Some((5, 0xe0000_4c00, 0xe0000_4c0b)));
        checked_part(1, "card", false, 0xe0000_0000, 0xe0000_4000, 0, Some((0, 0, 0)));
        assert_eq!(PERIOD[WRONG].load(Relaxed), 1);
        assert_eq!(PERIOD[WRONG_OWN].load(Relaxed), 0);
        assert_eq!(PERIOD[PART_OWN].load(Relaxed), 1);
        assert_eq!(PERIOD[MOVED_OWN].load(Relaxed), 0);
    }

    #[test]
    fn the_check_counts_only_changed_bytes_as_wrong() {
        let _g = reset(1, 1);
        on_alloc(0xde000_0000, 0x4000, 0, 1);
        for i in [WRONG, WRONG_BYTES, MOVED_SAME, MOVED_SAME_BYTES, UNCOMPARED, WRONG_ALLOCS] {
            PERIOD[i].store(0, Relaxed);
        }
        checked_part(1, "card", false, 0xde000_0000, 0xde000_1000, 0x1000, Some((0, 0, 0)));
        checked_part(1, "mapped", false, 0xde000_0000, 0xde000_1000, 0x1000, None);
        checked_part(1, "card", false, 0xde000_0000, 0xde000_1000, 0x1000, Some((8, 0xde000_0010, 0xde000_0020)));
        checked_part(1, "card", false, 0xde000_0000, 0xde000_1000, 0x1000, Some((4, 0xde000_0010, 0xde000_0014)));
        assert_eq!(PERIOD[MOVED_SAME_BYTES].load(Relaxed), 0x1000);
        assert_eq!(PERIOD[UNCOMPARED].load(Relaxed), 1);
        assert_eq!(PERIOD[WRONG].load(Relaxed), 2);
        assert_eq!(PERIOD[WRONG_BYTES].load(Relaxed), 12);
        assert_eq!(PERIOD[WRONG_ALLOCS].load(Relaxed), 1);
    }
}
