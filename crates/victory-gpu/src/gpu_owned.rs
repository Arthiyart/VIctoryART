//! Blocks of title buffers the card owns (`VICTORY_GPU_RESIDENT=1`; off by
//! default).
//!
//! From RedLightDOWN/VIvidia 0c14ae5eff ("Class 2 GPU-resident ownership"),
//! adapted to how our copies go.
//!
//! What it stops: the round trip of a 64 KiB block of a big title buffer in
//! the card's memory that shaders write frame after frame. The card writes
//! it; its compare finds the piece changed; the piece is fetched and landed
//! into title memory (`crate::land`, `Shadow::card_merge`); the landing is a
//! write the journal notes, so the next refresh copies the block from title
//! memory into the copy's CPU side again, and that goes up to the card again
//! (`Host::card_take`) - four moves of bytes the card already had, for a
//! title that may never look at them on the CPU. Such a block, once landed in
//! two frames ([`LANDED_FRAMES`]) and copied with no title write since
//! (checked after its protection changes, as VIvidia's Dekker check), is made
//! `PAGE_NOACCESS` in title memory and is the card's from then on:
//!
//! - refreshes leave it out (`Shadow::update`, `Shadow::plans`), so nothing
//!   of it is asked, copied or sent;
//! - the compare after a submission leaves it out (`Host::card_record`), and
//!   a piece of it found changed anyway is not fetched nor landed
//!   (`Shadow::card_merge`, `card_merge_relay`, `land_card`, `crate::land`);
//! - the guards tell nothing of it (`crate::watch::guard`): no protection
//!   of ours changes on it while the card owns it.
//!
//! Any touch of it - a title thread's read or write, one of ours (a copy,
//! the kernel's write into a file read) - faults into `crate::watch`'s
//! handler, which pulls the block back from the card on a copy queue of its
//! own ([`crate::host::Host::pull_back`]), puts it in title memory and the
//! copy's CPU side, gives the protection back and lets the access go on: the
//! block is the title's again for good ([`demote_block`]). A buffer (or a
//! 4 MiB part of a big one) that faults on eight blocks is the title's
//! whole, its other blocks pulled back in one go ([`drain_retired`]).
//!
//! What it costs when the title does read a block: the pull waits for the
//! card to have run everything sent so far (up to a frame). Hence the
//! circuit breaker, and the frame line (`report`) counting the pulls.
//!
//! Not with `VICTORY_RELAY=0`, `VICTORY_UPCOPY_CHECK=1` or `VICTORY_ASK_SEAL=1`;
//! promotions only in the default way of sending (`crate::host::late`, not
//! `VICTORY_SUBMIT_SPLIT`, whose sender signals later).

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock, Weak};

use crate::shadow::Shadow;

/// Ownership granularity: the write watch's block (`crate::watch::PAGE`)
/// and the copies' page and piece.
pub(crate) const BLOCK: usize = 64 << 10;

/// Title buffers this big or smaller are never the card's (small read-backs
/// the title reads at once, such as a BVH's compacted size).
const MIN_BUFFER_BYTES: u64 = 256 << 10;

/// Blocks of one buffer (or of one [`CIRCUIT_CHUNK`] of a big one) that may
/// fault before all of it is the title's again.
const MAX_BUFFER_FAULTS: u32 = 8;

/// The part of a big buffer (one of more than [`SUBREGION_MIN_BYTES`]) the
/// circuit breaker takes back alone.
const CIRCUIT_CHUNK: usize = 4 << 20;
const SUBREGION_MIN_BYTES: u64 = 2 * CIRCUIT_CHUNK as u64;
/// Chunks of one buffer whose breakers tripped before all of it goes back.
const MAX_CHUNKS_PER_BUFFER: u32 = 6;

/// Frames a block must have been landed in (its piece found changed by the
/// card and put into title memory) before it is tried.
const LANDED_FRAMES: u32 = 2;
/// Frames within which those landings count as in a row.
const LANDED_WINDOW: u64 = 8;
/// Tries of a block found written since its copy (or raced) before it is
/// forgotten (landed again, it is tried again).
const MOST_TRIES: u32 = 32;
/// Blocks tried per submission at most (each try a protection change, and
/// for write-watched memory a question to the kernel).
const MOST_PER_SUBMISSION: usize = 512;

const SHARDS: usize = 64;

#[derive(Clone, Copy, PartialEq, Eq)]
enum BlockState {
    Owned,
    Pulling,
    Done,
}

struct OwnedEntry {
    shadow: Weak<Shadow>,
    shadow_id: u64,
    /// The block's offset in the copy.
    offset: usize,
    /// View memory our guards hold read-only (back to read-only when the
    /// block goes back, if the guards still hold it).
    guarded: bool,
    /// Set before a pull is waited out by what lets the block go without
    /// one (freed, unmapped, the copy gone): a pull in flight then writes
    /// nothing.
    cancelled: AtomicBool,
    state: Mutex<BlockState>,
    cv: Condvar,
}

struct Shard {
    count: AtomicUsize,
    entries: RwLock<HashMap<usize, Arc<OwnedEntry>>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Retire {
    Whole(u64),
    Chunk(u64, u32),
}

/// A block landed lately: its copy, in how many frames (in a row, within
/// [`LANDED_WINDOW`]), the last of them, and the tries it failed.
struct Candidate {
    shadow_id: u64,
    frames: u32,
    last_frame: u64,
    tries: u32,
}

static OWNED: AtomicUsize = AtomicUsize::new(0);
static TABLE: OnceLock<[Shard; SHARDS]> = OnceLock::new();
/// The blocks the card owns, in order: what a refresh of a big copy leaves
/// out is found by a range of it, not a look per block.
static ORDERED: RwLock<BTreeSet<usize>> = RwLock::new(BTreeSet::new());
/// Blocks that are the title's for good (pulled back, polled by the CPU, or
/// shown at two addresses), until their memory is freed.
static DEMOTED: OnceLock<[RwLock<HashSet<usize>>; SHARDS]> = OnceLock::new();
static DEMOTED_SHADOWS: OnceLock<RwLock<HashSet<u64>>> = OnceLock::new();
static DEMOTED_CHUNKS: OnceLock<RwLock<HashSet<(u64, u32)>>> = OnceLock::new();
static BUFFER_FAULTS: OnceLock<Mutex<HashMap<u64, u32>>> = OnceLock::new();
static CHUNK_FAULTS: OnceLock<Mutex<HashMap<(u64, u32), u32>>> = OnceLock::new();
static TRIPPED_CHUNKS: OnceLock<Mutex<HashMap<u64, u32>>> = OnceLock::new();
static RETIRE: Mutex<Vec<Retire>> = Mutex::new(Vec::new());
static RETIRE_PENDING: AtomicUsize = AtomicUsize::new(0);
static CANDIDATES: Mutex<Option<HashMap<usize, Candidate>>> = Mutex::new(None);
/// 64 KiB buffers for pulls from the handler (no allocation on that path).
static SCRATCH: Mutex<Vec<Box<[u8; BLOCK]>>> = Mutex::new(Vec::new());

/// Counters since the last line: blocks made the card's; compare pieces
/// left out; bytes of refresh ranges left out; title faults pulled back
/// (reads, writes); pulls of ours (a copy, the kernel, the CPU polling);
/// blocks let go with their memory; breakers tripped; bytes of landings
/// left on the card; bytes landed on candidates; tries refused because the
/// journal had a write since the copy, refused after the protection
/// changed (raced, or the kernel said written), refused for other views;
/// nanoseconds promoting, nanoseconds pulling.
static STATS: [AtomicU64; 15] = [const { AtomicU64::new(0) }; 15];
const S_PROMOTED: usize = 0;
const S_COMPARE: usize = 1;
const S_REFRESH: usize = 2;
const S_FAULT_READ: usize = 3;
const S_FAULT_WRITE: usize = 4;
const S_INTERNAL: usize = 5;
const S_FREED: usize = 6;
const S_BROKEN: usize = 7;
const S_LANDING: usize = 8;
const S_LANDED_CANDIDATE: usize = 9;
const S_REFUSED_JOURNAL: usize = 10;
const S_REFUSED_RACED: usize = 11;
const S_REFUSED_VIEWS: usize = 12;
const S_PROMOTE_NS: usize = 13;
const S_PULL_NS: usize = 14;
static DEMOTE_LOGS: AtomicU64 = AtomicU64::new(0);

/// Whether blocks may be the card's (`VICTORY_GPU_RESIDENT=1`).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_GPU_RESIDENT")
            && crate::shadow::relay()
            && crate::shadow::cards()
            && !crate::host::upcheck::on()
            && !crate::watch::sealing();
        if on {
            tracing::info!("blocks of title buffers the card writes may stay the card's (VICTORY_GPU_RESIDENT=1)");
        }
        on
    })
}

fn shards() -> &'static [Shard; SHARDS] {
    TABLE.get_or_init(|| std::array::from_fn(|_| Shard { count: AtomicUsize::new(0), entries: RwLock::new(HashMap::new()) }))
}

fn demoted_shards() -> &'static [RwLock<HashSet<usize>>; SHARDS] {
    DEMOTED.get_or_init(|| std::array::from_fn(|_| RwLock::new(HashSet::new())))
}

fn demoted_shadows() -> &'static RwLock<HashSet<u64>> {
    DEMOTED_SHADOWS.get_or_init(|| RwLock::new(HashSet::new()))
}

fn demoted_chunks() -> &'static RwLock<HashSet<(u64, u32)>> {
    DEMOTED_CHUNKS.get_or_init(|| RwLock::new(HashSet::new()))
}

#[inline]
fn shard_index(block: usize) -> usize {
    (block ^ (block >> 6) ^ (block >> 12)) & (SHARDS - 1)
}

/// Lists `entry` for `block`; false if one is listed already.
fn add_entry(block: usize, entry: Arc<OwnedEntry>) -> bool {
    let shard = &shards()[shard_index(block)];
    let mut map = shard.entries.write().unwrap_or_else(|e| e.into_inner());
    if map.contains_key(&block) {
        return false;
    }
    map.insert(block, entry);
    ORDERED.write().unwrap_or_else(|e| e.into_inner()).insert(block);
    shard.count.fetch_add(1, Ordering::Release);
    OWNED.fetch_add(1, Ordering::Release);
    true
}

/// Takes `block`'s entry off the lists.
fn remove_entry(block: usize) -> Option<Arc<OwnedEntry>> {
    let shard = &shards()[shard_index(block)];
    if shard.count.load(Ordering::Acquire) == 0 {
        return None;
    }
    let mut map = shard.entries.write().unwrap_or_else(|e| e.into_inner());
    let entry = map.remove(&block)?;
    ORDERED.write().unwrap_or_else(|e| e.into_inner()).remove(&block);
    shard.count.fetch_sub(1, Ordering::Release);
    OWNED.fetch_sub(1, Ordering::Release);
    Some(entry)
}

/// Whether any block is the card's (one atomic load).
#[inline]
pub(crate) fn any_owned() -> bool {
    OWNED.load(Ordering::Acquire) != 0
}

/// Whether block `block` (an address / [`BLOCK`]) is the card's.
#[inline]
pub(crate) fn is_owned_block(block: usize) -> bool {
    if !any_owned() {
        return false;
    }
    let shard = &shards()[shard_index(block)];
    shard.count.load(Ordering::Acquire) != 0 && shard.entries.read().unwrap_or_else(|e| e.into_inner()).contains_key(&block)
}

/// Whether a block of `[from, to)` is the card's.
pub(crate) fn any_in(from: usize, to: usize) -> bool {
    from < to
        && any_owned()
        && ORDERED.read().unwrap_or_else(|e| e.into_inner()).range(from / BLOCK..to.div_ceil(BLOCK)).next().is_some()
}

/// The parts of `[from, to)` in blocks the card owns, in order, joined.
pub(crate) fn owned_runs(from: usize, to: usize) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    if from >= to || !any_owned() {
        return out;
    }
    let ordered = ORDERED.read().unwrap_or_else(|e| e.into_inner());
    for &block in ordered.range(from / BLOCK..to.div_ceil(BLOCK)) {
        let (lo, hi) = ((block * BLOCK).max(from), ((block + 1) * BLOCK).min(to));
        match out.last_mut() {
            Some(last) if last.1 == lo => last.1 = hi,
            _ => out.push((lo, hi)),
        }
    }
    out
}

/// The parts of `[from, to)` in blocks the card does not own, in order.
pub(crate) fn unowned_subranges(from: usize, to: usize) -> Vec<(usize, usize)> {
    if from >= to {
        return Vec::new();
    }
    let owned = owned_runs(from, to);
    let mut out = Vec::with_capacity(owned.len() + 1);
    let mut at = from;
    for (a, b) in owned {
        if a > at {
            out.push((at, a));
        }
        at = b;
    }
    if at < to {
        out.push((at, to));
    }
    out
}

fn is_demoted(block: usize) -> bool {
    demoted_shards()[shard_index(block)].read().unwrap_or_else(|e| e.into_inner()).contains(&block)
}

fn mark_demoted(block: usize) {
    demoted_shards()[shard_index(block)].write().unwrap_or_else(|e| e.into_inner()).insert(block);
}

fn clear_demoted(block: usize) {
    if let Some(sets) = DEMOTED.get() {
        sets[shard_index(block)].write().unwrap_or_else(|e| e.into_inner()).remove(&block);
    }
}

fn is_shadow_demoted(id: u64) -> bool {
    DEMOTED_SHADOWS.get().is_some_and(|s| s.read().unwrap_or_else(|e| e.into_inner()).contains(&id))
}

fn is_chunk_demoted(id: u64, chunk: u32) -> bool {
    DEMOTED_CHUNKS.get().is_some_and(|s| s.read().unwrap_or_else(|e| e.into_inner()).contains(&(id, chunk)))
}

/// Compare pieces left out of a compare: their blocks are the card's.
pub(crate) fn note_skipped_compare(pieces: u64) {
    STATS[S_COMPARE].fetch_add(pieces, Ordering::Relaxed);
}

/// Bytes of a refresh's range left out: their blocks are the card's.
pub(crate) fn note_skipped_refresh(bytes: u64) {
    STATS[S_REFRESH].fetch_add(bytes, Ordering::Relaxed);
}

/// Whether a piece the card changed at title address `at` (inside one
/// block) is left on the card: its block is the card's (counted).
pub(crate) fn keeps_landing(at: usize, len: usize) -> bool {
    if !is_owned_block(at / BLOCK) {
        return false;
    }
    STATS[S_LANDING].fetch_add(len as u64, Ordering::Relaxed);
    true
}

/// A piece the card changed went into title memory at `at` (inside one
/// block) for copy `shadow_id` of `buffer_len` bytes: its block is a
/// candidate once landed in [`LANDED_FRAMES`] frames.
pub(crate) fn landed(shadow_id: u64, buffer_len: u64, at: usize, len: usize) {
    if len == 0 || buffer_len <= MIN_BUFFER_BYTES || !enabled() {
        return;
    }
    let block = at / BLOCK;
    if is_demoted(block) {
        return;
    }
    let frame = crate::frame::current();
    let mut map = CANDIDATES.lock().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    let c = map.entry(block).or_insert(Candidate { shadow_id, frames: 0, last_frame: 0, tries: 0 });
    if c.shadow_id != shadow_id {
        *c = Candidate { shadow_id, frames: 0, last_frame: 0, tries: 0 };
    }
    if c.frames >= LANDED_FRAMES {
        STATS[S_LANDED_CANDIDATE].fetch_add(len as u64, Ordering::Relaxed);
    }
    if c.last_frame != frame || c.frames == 0 {
        c.frames = if c.frames != 0 && frame.saturating_sub(c.last_frame) <= LANDED_WINDOW { c.frames + 1 } else { 1 };
        c.last_frame = frame;
    }
}

/// What a try of a block came to.
enum Tried {
    Promoted,
    Again,
    Never,
}

/// After a submission was sent and its signal asked for (so that every
/// send that brought the card's copies up to date is behind the highest
/// fence value signalled): the blocks landed in enough frames, of the
/// copies `back` declares (whose `Arc`s give them), are tried.
pub(crate) fn promote_ready(back: &[(Arc<Shadow>, Vec<(usize, usize)>)]) {
    if !enabled() {
        return;
    }
    drain_retired();
    let started = std::time::Instant::now();
    let frame = crate::frame::current();
    let ready: Vec<(usize, u64)> = {
        let mut map = CANDIDATES.lock().unwrap_or_else(|e| e.into_inner());
        let Some(map) = map.as_mut() else {
            return;
        };
        // (Long gone ones forgotten.)
        if map.len() > 4096 {
            map.retain(|_, c| frame.saturating_sub(c.last_frame) <= LANDED_WINDOW);
        }
        map.iter()
            .filter(|(_, c)| c.frames >= LANDED_FRAMES && frame.saturating_sub(c.last_frame) <= LANDED_WINDOW)
            .map(|(&block, c)| (block, c.shadow_id))
            .take(MOST_PER_SUBMISSION)
            .collect()
    };
    if ready.is_empty() {
        return;
    }
    let copies: HashMap<u64, &Arc<Shadow>> = back
        .iter()
        .filter(|(s, _)| s.carded() && !s.is_window() && !s.in_place())
        .map(|(s, _)| (s.id(), s))
        .collect();
    let mut outcomes: Vec<(usize, Tried)> = Vec::new();
    for (block, id) in ready {
        let Some(shadow) = copies.get(&id) else {
            continue;
        };
        outcomes.push((block, promote_block(shadow, block)));
    }
    {
        let mut map = CANDIDATES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(map) = map.as_mut() {
            for (block, tried) in outcomes {
                match tried {
                    Tried::Promoted | Tried::Never => {
                        map.remove(&block);
                    }
                    Tried::Again => {
                        if let Some(c) = map.get_mut(&block) {
                            c.tries += 1;
                            if c.tries > MOST_TRIES {
                                map.remove(&block);
                            }
                        }
                    }
                }
            }
        }
    }
    STATS[S_PROMOTE_NS].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

fn protection_of(va: usize) -> Option<u32> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, VirtualQuery};
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(va as *const _, &mut info, size_of_val(&info)) };
    if n == 0 || info.State != MEM_COMMIT || info.Protect & PAGE_GUARD != 0 {
        return None;
    }
    // The whole block in one region, with one protection.
    ((info.BaseAddress as usize).saturating_add(info.RegionSize) >= va + BLOCK).then_some(info.Protect & 0xFF)
}

fn set_protection(va: usize, protect: u32) -> Option<u32> {
    use windows_sys::Win32::System::Memory::VirtualProtect;
    let mut old = 0u32;
    // SAFETY: a committed block of title memory we checked; only its
    // protection changes.
    (unsafe { VirtualProtect(va as *const _, BLOCK, protect, &mut old) } != 0).then_some(old & 0xFF)
}

/// Tries to make block `block` of `shadow` the card's.
fn promote_block(shadow: &Arc<Shadow>, block: usize) -> Tried {
    use windows_sys::Win32::System::Memory::{PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE};
    let id = shadow.id();
    let (start, len) = shadow.span();
    let (start, len) = (start as usize, len as usize);
    let va = block * BLOCK;
    if va < start || va + BLOCK > start + len || len as u64 <= MIN_BUFFER_BYTES || is_shadow_demoted(id) {
        return Tried::Never;
    }
    let subregion = len as u64 > SUBREGION_MIN_BYTES;
    let chunk = ((va - start) / CIRCUIT_CHUNK) as u32;
    if is_demoted(block) || subregion && is_chunk_demoted(id, chunk) {
        return Tried::Never;
    }
    if is_owned_block(block) {
        return Tried::Promoted;
    }
    // Only one address may show the block: a write through another would
    // not fault.
    if crate::inplace::has_aliases(va, va + BLOCK) {
        STATS[S_REFUSED_VIEWS].fetch_add(1, Ordering::Relaxed);
        mark_demoted(block);
        return Tried::Never;
    }
    // When the copy last took the block; nothing written since, by the
    // journal (our own landings noted too: one after the copy waits for the
    // next copy).
    let copied_at = shadow.copied_at_piece(va);
    if copied_at == 0 {
        return Tried::Again;
    }
    if crate::watch::journal_written_after(block, copied_at) {
        STATS[S_REFUSED_JOURNAL].fetch_add(1, Ordering::Relaxed);
        return Tried::Again;
    }
    let guarded = match protection_of(va) {
        Some(PAGE_READWRITE) => false,
        // View memory our guards hold read-only and clean.
        Some(PAGE_READONLY) if crate::watch::is_published_block(block) => true,
        _ => return Tried::Again,
    };
    crate::watch::install();
    warm_scratch();
    let entry = Arc::new(OwnedEntry {
        shadow: Arc::downgrade(shadow),
        shadow_id: id,
        offset: va - start,
        guarded,
        cancelled: AtomicBool::new(false),
        state: Mutex::new(BlockState::Owned),
        cv: Condvar::new(),
    });
    if !add_entry(block, entry.clone()) {
        return Tried::Promoted;
    }
    shadow.add_owned_blocks(1);
    let unlist = || {
        if remove_entry(block).is_some() {
            shadow.sub_owned_blocks(1);
        }
    };
    let Some(before) = set_protection(va, PAGE_NOACCESS) else {
        unlist();
        cancel_and_wait(&entry);
        return Tried::Again;
    };
    // The protection change serialized every CPU: no write can come in
    // after it. One that came in since the copy took the block is told now
    // (the guard opened, the journal noted, or the kernel's bit set), and
    // the block stays the title's: no write of the title's is ever lost.
    let clean = if guarded {
        before == PAGE_READONLY && crate::watch::is_published_block(block) && !crate::watch::journal_written_after(block, copied_at)
    } else {
        before == PAGE_READWRITE && crate::watch::block_written_since(block, copied_at) == Some(false)
    };
    if !clean {
        STATS[S_REFUSED_RACED].fetch_add(1, Ordering::Relaxed);
        unlist();
        cancel_and_wait(&entry);
        set_protection(va, before);
        return Tried::Again;
    }
    STATS[S_PROMOTED].fetch_add(1, Ordering::Relaxed);
    Tried::Promoted
}

fn warm_scratch() {
    let mut pool = SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
    while pool.len() < 4 {
        pool.push(Box::new([0u8; BLOCK]));
    }
}

fn take_scratch() -> Box<[u8; BLOCK]> {
    SCRATCH.lock().unwrap_or_else(|e| e.into_inner()).pop().unwrap_or_else(|| Box::new([0u8; BLOCK]))
}

fn give_scratch(buf: Box<[u8; BLOCK]>) {
    let mut pool = SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
    if pool.len() < 8 {
        pool.push(buf);
    }
}

/// Marks `entry` cancelled and waits out a pull in flight (an owned one is
/// done at once).
fn cancel_and_wait(entry: &OwnedEntry) {
    entry.cancelled.store(true, Ordering::Release);
    let mut state = entry.state.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        match *state {
            BlockState::Owned => {
                *state = BlockState::Done;
                entry.cv.notify_all();
                break;
            }
            BlockState::Pulling => state = entry.cv.wait(state).unwrap_or_else(|e| e.into_inner()),
            BlockState::Done => break,
        }
    }
}

/// The protection a block goes back to: read-only where our guards hold it
/// (they think it read-only), else read-write. Only if still committed.
fn give_back_protection(va: usize, guarded: bool) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE};
    if protection_of(va).is_none() {
        return;
    }
    let protect = if guarded && crate::watch::is_protected_block(va / BLOCK) { PAGE_READONLY } else { PAGE_READWRITE };
    set_protection(va, protect);
}

/// Puts `bytes` (the card's, pulled back) into title memory at block `va`
/// and gives its protection back: through our own view of its pages where
/// there is one (before the protection, so no other thread sees it half
/// written), else after making it writable. Whether they went in.
fn put_back(va: usize, bytes: &[u8], guarded: bool) -> bool {
    use windows_sys::Win32::System::Memory::PAGE_READWRITE;
    // What is final there ends first (`crate::finals`).
    crate::finals::written(va, BLOCK);
    if let Some(alias) = crate::inplace::beside(va, BLOCK) {
        // (For `VICTORY_BESIDE_PARTS=check`: written beside the guards.)
        let writing = crate::watch::writing_beside(alias, BLOCK);
        // SAFETY: `beside` gives a live writable view of these `BLOCK` bytes.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), alias as *mut u8, BLOCK) };
        drop(writing);
        give_back_protection(va, guarded);
        crate::watch::told(&[(va, BLOCK)]);
        return true;
    }
    if protection_of(va).is_none() || set_protection(va, PAGE_READWRITE).is_none() {
        return false;
    }
    // SAFETY: committed and writable now, `BLOCK` bytes.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), va as *mut u8, BLOCK) };
    if guarded {
        give_back_protection(va, true);
    }
    crate::watch::told(&[(va, BLOCK)]);
    true
}

/// From the exception handler (`crate::watch::install`): an access to `at`
/// faulted. Whether its block was the card's and is the title's again (the
/// access is then made again).
pub(crate) fn handle_fault(at: usize, is_write: bool, rip: usize) -> bool {
    let block = at / BLOCK;
    if !is_owned_block(block) {
        return false;
    }
    STATS[if is_write { S_FAULT_WRITE } else { S_FAULT_READ }].fetch_add(1, Ordering::Relaxed);
    demote_block(block, is_write, if is_write { "a title write" } else { "a title read" }, rip)
}

/// The blocks of `[at, at + len)` the card owns are the title's again:
/// pulled back first. For accesses that do not fault into the handler (the
/// kernel's, ours through it).
pub(crate) fn demote_range(at: usize, len: usize, reason: &'static str) {
    if len == 0 || !any_owned() {
        return;
    }
    let blocks: Vec<usize> =
        ORDERED.read().unwrap_or_else(|e| e.into_inner()).range(at / BLOCK..at.saturating_add(len).div_ceil(BLOCK)).copied().collect();
    for block in blocks {
        STATS[S_INTERNAL].fetch_add(1, Ordering::Relaxed);
        demote_block(block, false, reason, 0);
    }
}

/// `[at, at + len)` is polled by the CPU (a value a wait looks at, a
/// bottom-of-pipe write): its blocks are never the card's, and go back now
/// if they are.
pub(crate) fn pin_title_range(at: usize, len: usize, reason: &'static str) {
    if len == 0 || !enabled() {
        return;
    }
    for block in at / BLOCK..at.saturating_add(len).div_ceil(BLOCK) {
        if !is_demoted(block) {
            mark_demoted(block);
        }
        if is_owned_block(block) {
            STATS[S_INTERNAL].fetch_add(1, Ordering::Relaxed);
            demote_block(block, false, reason, 0);
        }
    }
}

/// Title memory `[at, at + len)` is freed, unmapped or remapped: its blocks
/// are let go without a pull, and what was known of them forgotten.
pub(crate) fn forget_range(at: usize, len: usize) {
    if len == 0 || !enabled() && !cfg!(test) {
        return;
    }
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    let any = any_owned();
    for block in first..last {
        clear_demoted(block);
        if !any {
            continue;
        }
        if let Some(entry) = remove_entry(block) {
            if let Some(shadow) = entry.shadow.upgrade() {
                shadow.sub_owned_blocks(1);
            }
            cancel_and_wait(&entry);
            give_back_protection(block * BLOCK, entry.guarded);
            STATS[S_FREED].fetch_add(1, Ordering::Relaxed);
        }
    }
    if let Some(map) = CANDIDATES.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        if last - first <= map.len() {
            (first..last).for_each(|block| {
                map.remove(&block);
            });
        } else {
            map.retain(|&block, _| !(first..last).contains(&block));
        }
    }
}

/// Copy `id` of title memory `[start, start + len)` goes (`Shadow`'s drop),
/// its card side `buffer` (at `offset` in it) still there: its blocks are
/// pulled back in one go and put into title memory, which may outlive it.
pub(crate) fn shadow_gone(id: u64, start: u64, len: u64, buffer: &windows::Win32::Graphics::Direct3D12::ID3D12Resource, offset: u64) {
    if !enabled() && !any_owned() {
        return;
    }
    if let Some(set) = DEMOTED_SHADOWS.get() {
        set.write().unwrap_or_else(|e| e.into_inner()).remove(&id);
    }
    if let Some(set) = DEMOTED_CHUNKS.get() {
        set.write().unwrap_or_else(|e| e.into_inner()).retain(|&(s, _)| s != id);
    }
    if let Some(m) = BUFFER_FAULTS.get() {
        m.lock().unwrap_or_else(|e| e.into_inner()).remove(&id);
    }
    if let Some(m) = CHUNK_FAULTS.get() {
        m.lock().unwrap_or_else(|e| e.into_inner()).retain(|&(s, _), _| s != id);
    }
    if let Some(m) = TRIPPED_CHUNKS.get() {
        m.lock().unwrap_or_else(|e| e.into_inner()).remove(&id);
    }
    if let Some(map) = CANDIDATES.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        map.retain(|_, c| c.shadow_id != id);
    }
    if len == 0 || !any_owned() {
        return;
    }
    let claimed = claim(id, None);
    if claimed.is_empty() {
        return;
    }
    debug_assert!(claimed.iter().all(|(b, _)| (start as usize..(start + len) as usize).contains(&(b * BLOCK))));
    pull_claimed(&claimed, buffer, offset, None, "its copy gone");
}

/// Takes every block of copy `id` (of chunk `chunk` only, if given) the card
/// owns and no pull holds, as pulling.
fn claim(id: u64, chunk: Option<u32>) -> Vec<(usize, Arc<OwnedEntry>)> {
    let mut claimed = Vec::new();
    for shard in shards() {
        if shard.count.load(Ordering::Acquire) == 0 {
            continue;
        }
        let entries: Vec<(usize, Arc<OwnedEntry>)> = shard
            .entries
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|(_, e)| e.shadow_id == id && chunk.is_none_or(|c| (e.offset / CIRCUIT_CHUNK) as u32 == c))
            .map(|(&b, e)| (b, e.clone()))
            .collect();
        for (block, entry) in entries {
            let mut state = entry.state.lock().unwrap_or_else(|e| e.into_inner());
            if *state == BlockState::Owned && !entry.cancelled.load(Ordering::Acquire) {
                *state = BlockState::Pulling;
                claimed.push((block, entry.clone()));
            }
        }
    }
    claimed.sort_unstable_by_key(|(b, _)| *b);
    claimed
}

/// Pulls back `claimed` (blocks of one copy, card side `buffer` at `offset`)
/// in one go, puts them into title memory (and the copy's CPU side, if
/// `shadow`), and lists them as the title's.
fn pull_claimed(
    claimed: &[(usize, Arc<OwnedEntry>)],
    buffer: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    offset: u64,
    shadow: Option<&Shadow>,
    reason: &'static str,
) -> usize {
    let started = std::time::Instant::now();
    let offsets: Vec<u64> = claimed.iter().map(|(_, e)| offset + e.offset as u64).collect();
    let mut bytes = vec![0u8; claimed.len() * BLOCK];
    let pulled = crate::host::host().is_some_and(|h| h.pull_back(buffer, &offsets, BLOCK, &mut bytes));
    for (i, (block, entry)) in claimed.iter().enumerate() {
        mark_demoted(*block);
        if entry.cancelled.load(Ordering::Acquire) {
            continue;
        }
        let va = block * BLOCK;
        let slice = &bytes[i * BLOCK..(i + 1) * BLOCK];
        if pulled && put_back(va, slice, entry.guarded) {
            if let Some(shadow) = shadow {
                shadow.owned_pulled(entry.offset, slice);
            }
        } else {
            give_back_protection(va, entry.guarded);
        }
    }
    let mut gone = 0;
    for (block, entry) in claimed {
        if remove_entry(*block).is_some() {
            gone += 1;
        }
        let mut state = entry.state.lock().unwrap_or_else(|e| e.into_inner());
        *state = BlockState::Done;
        entry.cv.notify_all();
    }
    if let Some(shadow) = shadow {
        shadow.sub_owned_blocks(gone);
    }
    STATS[S_INTERNAL].fetch_add(gone as u64, Ordering::Relaxed);
    STATS[S_PULL_NS].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    if !pulled {
        tracing::warn!(blocks = claimed.len(), reason, "blocks the card owned went back without their bytes (VICTORY_GPU_RESIDENT)");
    }
    gone
}

fn queue_retire(target: Retire) {
    RETIRE.lock().unwrap_or_else(|e| e.into_inner()).push(target);
    RETIRE_PENDING.fetch_add(1, Ordering::Release);
}

/// A title fault pulled back block at `offset` of copy `id` (`span`): the
/// circuit breaker counts it, per buffer, or per 4 MiB part of a big one.
fn note_fault(id: u64, span: (u64, u64), offset: usize) {
    if id == 0 || is_shadow_demoted(id) {
        return;
    }
    if span.1 > SUBREGION_MIN_BYTES {
        let chunk = (offset / CIRCUIT_CHUNK) as u32;
        if is_chunk_demoted(id, chunk) {
            return;
        }
        let count = {
            let mut map = CHUNK_FAULTS.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
            let c = map.entry((id, chunk)).or_insert(0);
            *c += 1;
            *c
        };
        if count < MAX_BUFFER_FAULTS || !demoted_chunks().write().unwrap_or_else(|e| e.into_inner()).insert((id, chunk)) {
            return;
        }
        let tripped = {
            let mut map = TRIPPED_CHUNKS.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
            let c = map.entry(id).or_insert(0);
            *c += 1;
            *c
        };
        if tripped >= MAX_CHUNKS_PER_BUFFER {
            if demoted_shadows().write().unwrap_or_else(|e| e.into_inner()).insert(id) {
                queue_retire(Retire::Whole(id));
            }
        } else {
            queue_retire(Retire::Chunk(id, chunk));
        }
        return;
    }
    let count = {
        let mut map = BUFFER_FAULTS.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
        let c = map.entry(id).or_insert(0);
        *c += 1;
        *c
    };
    if count >= MAX_BUFFER_FAULTS && demoted_shadows().write().unwrap_or_else(|e| e.into_inner()).insert(id) {
        queue_retire(Retire::Whole(id));
    }
}

/// The buffers (and parts) whose circuit breakers tripped: their other
/// blocks go back in one pull each. On the submitting thread, outside the
/// handler.
pub(crate) fn drain_retired() {
    if RETIRE_PENDING.load(Ordering::Acquire) == 0 {
        return;
    }
    let targets = {
        let mut list = RETIRE.lock().unwrap_or_else(|e| e.into_inner());
        RETIRE_PENDING.store(0, Ordering::Release);
        std::mem::take(&mut *list)
    };
    for target in targets {
        let (id, chunk) = match target {
            Retire::Whole(id) => (id, None),
            Retire::Chunk(id, chunk) => (id, Some(chunk)),
        };
        let claimed = claim(id, chunk);
        if claimed.is_empty() {
            continue;
        }
        let Some(shadow) = claimed.iter().find_map(|(_, e)| e.shadow.upgrade()) else {
            // (Its copy is going: its drop pulls back what is left.)
            for (_, entry) in &claimed {
                *entry.state.lock().unwrap_or_else(|e| e.into_inner()) = BlockState::Owned;
                entry.cv.notify_all();
            }
            continue;
        };
        let gone = pull_claimed(&claimed, &shadow.buffer, shadow.card_offset(), Some(&shadow), "circuit breaker");
        STATS[S_BROKEN].fetch_add(1, Ordering::Relaxed);
        let span = shadow.span();
        tracing::info!(
            copy = id,
            buffer = format_args!("{:#x}+{:#x}", span.0, span.1),
            part = ?chunk.map(|c| format!("{:#x}+{:#x}", c as usize * CIRCUIT_CHUNK, CIRCUIT_CHUNK)),
            blocks = gone,
            "blocks the card owned faulted too often: the buffer (or its part) is the title's again (VICTORY_GPU_RESIDENT)"
        );
    }
}

/// Pulls block `block` back from the card into title memory and the copy's
/// CPU side, and it is the title's for good. Whether it was the card's.
fn demote_block(block: usize, is_write: bool, reason: &'static str, rip: usize) -> bool {
    let shard = &shards()[shard_index(block)];
    let Some(entry) = shard.entries.read().unwrap_or_else(|e| e.into_inner()).get(&block).cloned() else {
        return false;
    };
    {
        let mut state = entry.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            match *state {
                BlockState::Owned => {
                    *state = BlockState::Pulling;
                    break;
                }
                BlockState::Pulling => state = entry.cv.wait(state).unwrap_or_else(|e| e.into_inner()),
                BlockState::Done => return true,
            }
        }
    }
    let started = std::time::Instant::now();
    mark_demoted(block);
    let va = block * BLOCK;
    let shadow = entry.shadow.upgrade();
    let mut pulled = false;
    let mut span = (0, 0);
    if !entry.cancelled.load(Ordering::Acquire) {
        match &shadow {
            Some(shadow) => {
                span = shadow.span();
                let mut bytes = take_scratch();
                pulled = crate::host::host().is_some_and(|h| {
                    h.pull_back(&shadow.buffer, &[shadow.card_offset() + entry.offset as u64], BLOCK, &mut bytes[..])
                });
                if !entry.cancelled.load(Ordering::Acquire) {
                    if pulled && put_back(va, &bytes[..], entry.guarded) {
                        shadow.owned_pulled(entry.offset, &bytes[..]);
                    } else {
                        give_back_protection(va, entry.guarded);
                    }
                }
                give_scratch(bytes);
            }
            None => give_back_protection(va, entry.guarded),
        }
    }
    if remove_entry(block).is_some() {
        if let Some(shadow) = &shadow {
            shadow.sub_owned_blocks(1);
        }
    }
    {
        let mut state = entry.state.lock().unwrap_or_else(|e| e.into_inner());
        *state = BlockState::Done;
        entry.cv.notify_all();
    }
    if rip != 0 {
        note_fault(entry.shadow_id, span, entry.offset);
    }
    STATS[S_PULL_NS].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    let n = DEMOTE_LOGS.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 32 || n.is_power_of_two() {
        tracing::info!(
            n,
            block = format_args!("{va:#x}"),
            buffer = format_args!("{:#x}+{:#x}", span.0, span.1),
            offset = format_args!("{:#x}", entry.offset),
            reason,
            is_write,
            pulled,
            rip = format_args!("{rip:#x}"),
            "a block the card owned is the title's again (VICTORY_GPU_RESIDENT)"
        );
    }
    true
}

/// The frame line, while the switch is on.
pub(crate) fn report(frames: f64) {
    if !enabled() || frames <= 0.0 {
        return;
    }
    let take = |i: usize| STATS[i].swap(0, Ordering::Relaxed);
    let live = OWNED.load(Ordering::Relaxed);
    let per = |n: u64| n as f64 / frames;
    let mb = |n: u64| n as f64 / 1e6 / frames;
    let ms = |n: u64| n as f64 / 1e6 / frames;
    let candidates = CANDIDATES.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, HashMap::len);
    tracing::info!(
        "blocks the card owns (VICTORY_GPU_RESIDENT=1): {live} ({:.1} MB) now, {candidates} landed lately; per frame: \
         {:.1} MB of landings left on the card, {:.1} MB of refresh ranges left out, {:.0} compare pieces left out, \
         {:.1} MB landed on blocks ready to go; {:.2} ms trying, {:.2} ms pulling back; since the last line: \
         +{} made the card's, {} refused (written since its copy) / {} (raced) / {} (other views), \
         {} title reads / {} title writes pulled back, {} pulled back for us, {} let go, {} circuit breakers",
        (live * BLOCK) as f64 / 1e6,
        mb(take(S_LANDING)),
        mb(take(S_REFRESH)),
        per(take(S_COMPARE)),
        mb(take(S_LANDED_CANDIDATE)),
        ms(take(S_PROMOTE_NS)),
        ms(take(S_PULL_NS)),
        take(S_PROMOTED),
        take(S_REFUSED_JOURNAL),
        take(S_REFUSED_RACED),
        take(S_REFUSED_VIEWS),
        take(S_FAULT_READ),
        take(S_FAULT_WRITE),
        take(S_INTERNAL),
        take(S_FREED),
        take(S_BROKEN),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn own(block: usize, id: u64) {
        let entry = Arc::new(OwnedEntry {
            shadow: Weak::new(),
            shadow_id: id,
            offset: 0,
            guarded: false,
            cancelled: AtomicBool::new(false),
            state: Mutex::new(BlockState::Owned),
            cv: Condvar::new(),
        });
        assert!(add_entry(block, entry));
    }

    fn unown(block: usize) {
        assert!(remove_entry(block).is_some());
    }

    /// A block of a write-watched title buffer on the card: made the card's
    /// (no access), refused when the title wrote it after its copy, pulled
    /// back with the card's bytes by a title read, and a title write after
    /// that lands; the copy's refresh leaves an owned block out.
    #[test]
    fn owned_blocks_fault_back_with_the_cards_bytes() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        let Some(host) = crate::host::host() else {
            eprintln!("no D3D12 device: skipped");
            return;
        };
        const LEN: usize = 32 << 20;
        // SAFETY: private committed write-watched memory, freed below.
        let mem = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) };
        assert!(!mem.is_null());
        let base = mem as usize;
        struct Free(usize);
        impl Drop for Free {
            fn drop(&mut self) {
                forget_range(self.0, LEN);
                crate::shadow::unregister(self.0, self.0 as u64);
                // SAFETY: our own allocation.
                unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
            }
        }
        let _free = Free(base);
        // SAFETY: `LEN` bytes of ours.
        unsafe { std::ptr::write_bytes(base as *mut u8, 0xAA, LEN) };
        crate::shadow::register(base, base as u64, LEN as u64, false);
        let Some(shadow) = crate::shadow::find(base as u64, LEN as u64) else {
            eprintln!("no copy: skipped");
            return;
        };
        if !shadow.carded() {
            eprintln!("copy not on the card: skipped");
            return;
        }
        shadow.update(base, LEN);
        let (b1, b2, b3) = (base / BLOCK + 1, base / BLOCK + 2, base / BLOCK + 3);
        assert!(shadow.copied_at_piece(b1 * BLOCK) != 0, "the refresh took the block");
        // The card's bytes: a word at the start of blocks 1 and 2.
        let (upload, at) = host.upload_buffer(2 * BLOCK as u64).expect("upload buffer");
        // SAFETY: the upload buffer's mapping, `2 * BLOCK` bytes.
        unsafe {
            std::ptr::write_bytes(at, 0x55, 2 * BLOCK);
            at.cast::<u64>().write_unaligned(0xDEAD_BEEF_CAFE_BABE);
            at.add(BLOCK).cast::<u64>().write_unaligned(0x1234_5678_9ABC_DEF0);
        }
        let list = host.new_list().expect("host list");
        // SAFETY: live buffers; the range lies in both.
        unsafe { list.list.CopyBufferRegion(&shadow.buffer, shadow.card_offset() + BLOCK as u64, &upload, 0, 2 * BLOCK as u64) };
        list.close();
        host.execute(&[&list]);

        // Written by the title after its copy took it: refused.
        // SAFETY: our memory.
        unsafe { ((b3 * BLOCK) as *mut u64).write_volatile(7) };
        assert!(matches!(promote_block(&shadow, b3), Tried::Again));
        assert!(!is_owned_block(b3));
        assert_eq!(protection_of(b3 * BLOCK), Some(PAGE_READWRITE));

        assert!(matches!(promote_block(&shadow, b1), Tried::Promoted));
        assert!(matches!(promote_block(&shadow, b2), Tried::Promoted));
        assert!(is_owned_block(b1) && is_owned_block(b2) && shadow.has_owned());
        assert_eq!(protection_of(b1 * BLOCK), Some(PAGE_NOACCESS));
        assert_eq!(owned_runs(base, base + LEN), vec![(b1 * BLOCK, b3 * BLOCK)]);
        // A refresh of the whole copy leaves them out (it would fault on them).
        shadow.update(base, LEN);
        assert!(is_owned_block(b1) && is_owned_block(b2));

        // A title read pulls block 1 back, with the card's bytes; block 2
        // stays the card's.
        // SAFETY: our memory; the handler gives it back.
        let read = unsafe { ((b1 * BLOCK) as *const u64).read_volatile() };
        assert_eq!(read, 0xDEAD_BEEF_CAFE_BABE);
        assert!(!is_owned_block(b1) && is_demoted(b1) && is_owned_block(b2));
        assert_eq!(protection_of(b1 * BLOCK), Some(PAGE_READWRITE));
        // And it is the title's for good.
        assert!(matches!(promote_block(&shadow, b1), Tried::Never));

        // A title write into block 2: pulled back first, then written.
        // SAFETY: as above.
        unsafe { ((b2 * BLOCK + 16) as *mut u64).write_volatile(0x5555_AAAA_5555_AAAA) };
        // SAFETY: as above.
        unsafe {
            assert_eq!(((b2 * BLOCK) as *const u64).read_volatile(), 0x1234_5678_9ABC_DEF0);
            assert_eq!(((b2 * BLOCK + 16) as *const u64).read_volatile(), 0x5555_AAAA_5555_AAAA);
        }
        assert!(!is_owned_block(b2) && !shadow.has_owned());
        assert!(!any_in(base, base + LEN));
    }

    /// Ranges split around the blocks the card owns, and their owned parts.
    #[test]
    fn ranges_split_around_owned_blocks() {
        let base = 0x7b00_0000_0000usize;
        let b0 = base / BLOCK;
        let (b1, b2, b3) = (b0 + 1, b0 + 2, b0 + 3);
        own(b1, 999_999);
        own(b2, 999_999);
        assert!(is_owned_block(b1) && is_owned_block(b2) && !is_owned_block(b0) && !is_owned_block(b3));
        assert!(any_in(base + 100, base + 4 * BLOCK));
        assert!(!any_in(base, base + BLOCK));
        assert_eq!(
            unowned_subranges(base + 128, base + 4 * BLOCK - 64),
            vec![(base + 128, b1 * BLOCK), (b3 * BLOCK, base + 4 * BLOCK - 64)]
        );
        assert_eq!(owned_runs(base + 128, base + 4 * BLOCK - 64), vec![(b1 * BLOCK, b3 * BLOCK)]);
        assert_eq!(owned_runs(b1 * BLOCK + 8, b1 * BLOCK + 16), vec![(b1 * BLOCK + 8, b1 * BLOCK + 16)]);
        assert!(unowned_subranges(b1 * BLOCK, b3 * BLOCK).is_empty());
        unown(b1);
        unown(b2);
        assert!(!is_owned_block(b1) && !is_owned_block(b2));
    }
}
