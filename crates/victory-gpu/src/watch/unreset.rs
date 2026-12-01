//! Pages our landings write every frame, kept off the kernel's reset
//! (`VICTORY_LAND_NO_REARM=1`; off by default).
//!
//! In private memory allocated with `MEM_WRITE_WATCH`, once an asking resets
//! a page's watch (`GetWriteWatch` with `WRITE_WATCH_FLAG_RESET`), the next
//! write to it takes a soft page fault: plain private memory takes none
//! (`crate::wset`, the ignored test `which_accesses_the_watch_reports`). The
//! refreshes reset title memory at every asking, and the landing's threads
//! (`crate::land`) write what shaders wrote into the same pages every frame
//! through the title's own address: some 9,200 new pages a frame, ~29.6 ms
//! of the landing threads' time, most of it those faults (~3.2 us a page).
//!
//! With the switch, a page found written that a landing wrote this frame or
//! the last is made *hot*: its reset is left out, and a copy of its 4 KiB as
//! they were when the asking found it is kept (the snapshot). From then on
//! the kernel reports it at every asking (its watch is never reset), and the
//! asking compares its bytes with the snapshot in one pass
//! ([`crate::safecopy::changed`], which also brings the snapshot up to
//! date):
//!
//! - equal: nothing was written there since it was last told; the page is
//!   not told, and stays unreset;
//! - different: it is told as written, as the kernel's answer would have
//!   told it, and stays unreset. If no landing was noted on it since
//!   ([`landing`]), the title wrote it: it goes back to the kernel's reset
//!   (reset now, its snapshot dropped) and is not made hot again for a
//!   while ([`BAN_FRAMES`]).
//!
//! A hot page that no landing wrote for [`AGE_FRAMES`] frames goes back to
//! the kernel's reset at the next asking that finds it (told, and reset), or
//! at the frame line ([`sweep`]) if none does.
//!
//! What stays true: a page is left untold only when its snapshot exists and
//! holds what title memory holds now, and the snapshot was read after the
//! kernel answered the asking that last told the page or compared it, so a
//! write after that read changes the bytes, and the next asking (to which
//! the kernel reports the page, unreset) tells it. Dropping a snapshot at any
//! time is safe: the page was not reset since it was hot, so the next asking
//! finds it, tells it and resets it. Every asking of title memory goes
//! through `kernel_written`, holding its range, so no two compare a page at
//! once.
//!
//! What the bytes cannot tell: a write that puts back exactly what the page
//! held, with no asking between it and the write before it (A, then B, then
//! A again). A copy that took the page in between holds B. The kernel's
//! watch would have told it. Pages the title is seen writing go back to the
//! kernel's reset, so this is left only for pages the title had not written
//! since they were hot.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU8, AtomicU16, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, RwLock};

use super::{KERNEL_PAGE, LANDED, PAGE, PARTS};

/// A hot page goes back to the kernel's reset once no landing wrote it for
/// this many frames.
const AGE_FRAMES: u64 = 4;
/// A page the title wrote while hot is not made hot again for this many.
const BAN_FRAMES: u64 = 120;
/// Records of 32 bytes in a page of the kernel's.
const RECORDS: usize = KERNEL_PAGE / 32;

type Snap = Box<[u8; KERNEL_PAGE]>;

/// The hot pages of one 64 KiB block ([`PAGE`]).
struct HotBlock {
    /// Parts written by a landing since the asking that last found them
    /// changed ([`landing`]).
    landed: AtomicU16,
    /// Per part: its snapshot, if hot.
    snaps: Mutex<[Option<Snap>; PARTS]>,
}

impl HotBlock {
    fn new() -> HotBlock {
        HotBlock { landed: AtomicU16::new(0), snaps: Mutex::new([const { None }; PARTS]) }
    }

    fn snaps(&self) -> std::sync::MutexGuard<'_, [Option<Snap>; PARTS]> {
        self.snaps.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Hot blocks by number.
static HOT: RwLock<BTreeMap<usize, Arc<HotBlock>>> = RwLock::new(BTreeMap::new());
/// Hot pages (snapshots held).
static PAGES: AtomicUsize = AtomicUsize::new(0);
/// Pages of 4 KiB the title wrote while hot, and the frame until which they
/// are not made hot again.
static BANNED: Mutex<Option<HashMap<usize, u64>>> = Mutex::new(None);

fn hot() -> std::sync::RwLockReadGuard<'static, BTreeMap<usize, Arc<HotBlock>>> {
    HOT.read().unwrap_or_else(|e| e.into_inner())
}

fn hot_mut() -> std::sync::RwLockWriteGuard<'static, BTreeMap<usize, Arc<HotBlock>>> {
    HOT.write().unwrap_or_else(|e| e.into_inner())
}

/// For tests: 0 the environment says, 1 on, 2 off.
static FORCED: AtomicU8 = AtomicU8::new(0);

/// Whether pages are made hot. Read once; with no fault-safe copies
/// ([`crate::safecopy::on`]) never.
pub(super) fn on() -> bool {
    match FORCED.load(Relaxed) {
        1 => return crate::safecopy::on(),
        2 => return false,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_LAND_NO_REARM") && crate::safecopy::on())
}

/// For tests: the switch on or off, or as the environment says.
#[cfg(test)]
pub(crate) fn force(on: Option<bool>) {
    FORCED.store(
        match on {
            None => 0,
            Some(true) => 1,
            Some(false) => 2,
        },
        Relaxed,
    );
}

/// How many pages may be hot at once (`VICTORY_LAND_NO_REARM_MB`, of
/// snapshots; 64 MiB by default, 16,384 pages).
fn most() -> usize {
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        let mb = std::env::var("VICTORY_LAND_NO_REARM_MB").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(64);
        (mb << 20) / KERNEL_PAGE
    })
}

/// Whether any page of the blocks `[first, last)` is hot.
pub(super) fn any_in(first: usize, last: usize) -> bool {
    PAGES.load(Relaxed) != 0 && hot().range(first..last).next().is_some()
}

/// Whether pages are hot, or may be made so.
pub(super) fn active() -> bool {
    on() || PAGES.load(Relaxed) != 0
}

/// A landing is about to write `[at, at + len)` through the title's address:
/// its hot parts are marked, so that the next asking that finds them changed
/// does not take the change for the title's.
pub(super) fn landing(at: usize, len: usize) {
    if PAGES.load(Relaxed) == 0 || len == 0 {
        return;
    }
    let (first, last) = (at / PAGE, (at + len - 1) / PAGE);
    let hot = hot();
    for (&block, b) in hot.range(first..=last) {
        let from = at.max(block * PAGE);
        let to = (at + len).min((block + 1) * PAGE);
        let (p0, p1) = ((from % PAGE) / KERNEL_PAGE, (to - 1) % PAGE / KERNEL_PAGE);
        let mask = (((1u32 << (p1 + 1)) - 1) & !((1u32 << p0) - 1)) as u16;
        b.landed.fetch_or(mask, std::sync::atomic::Ordering::Release);
    }
}

/// Counts since the last frame line.
mod c {
    /// Hot pages the kernel reported that were left unreset.
    pub(super) const KEPT: usize = 0;
    /// Of them, found as they were: not told.
    pub(super) const UNCHANGED: usize = 1;
    /// Found changed with a landing noted since: told, a fault spared.
    pub(super) const SPARED: usize = 2;
    /// Found changed with no landing noted: the title's write, back to the
    /// kernel's reset.
    pub(super) const TITLE: usize = 3;
    /// Back to the kernel's reset at an asking for no landing lately.
    pub(super) const AGED: usize = 4;
    /// Back to the kernel's reset for not being readable.
    pub(super) const FAILED: usize = 5;
    /// Made hot.
    pub(super) const PROMOTED: usize = 6;
    /// Dropped at the frame line.
    pub(super) const SWEPT: usize = 7;
    /// Bytes compared, nanoseconds comparing and taking snapshots.
    pub(super) const BYTES: usize = 8;
    pub(super) const NS: usize = 9;
    /// Askings that went the way without the kernel's reset for it.
    pub(super) const ASKINGS: usize = 10;
    pub(super) const COUNT: usize = 11;
}

static COUNTS: [AtomicU64; c::COUNT] = [const { AtomicU64::new(0) }; c::COUNT];

fn count(what: usize, n: u64) {
    if n != 0 {
        COUNTS[what].fetch_add(n, Relaxed);
    }
}

/// For tests: the counts so far, not taken.
#[cfg(test)]
pub(crate) fn counts() -> [u64; c::COUNT] {
    std::array::from_fn(|i| COUNTS[i].load(Relaxed))
}

fn landed_lately(page: usize, frames: u64) -> bool {
    let now = crate::frame::current();
    LANDED.since(page, now.saturating_sub(frames), now)
}

fn banned(page: usize) -> bool {
    let now = crate::frame::current();
    BANNED.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|b| b.get(&page).is_some_and(|&until| until > now))
}

fn ban(page: usize) {
    let until = crate::frame::current() + BAN_FRAMES;
    BANNED.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(page, until);
}

/// A snapshot of the 4 KiB at `at`, if they can be read.
fn snapshot(at: usize) -> Option<Snap> {
    let mut snap: Snap = vec![0u8; KERNEL_PAGE].into_boxed_slice().try_into().ok()?;
    // SAFETY: ours, of a page's bytes; title memory that cannot be read fails.
    unsafe { crate::safecopy::copy(snap.as_mut_ptr(), at as *const u8, KERNEL_PAGE) }.then_some(snap)
}

/// Whether the page at `at`, reported by the kernel and about to be told,
/// is made hot: a landing wrote it lately, the title was not seen writing it
/// while hot, and there is room.
fn may_promote(at: usize) -> bool {
    let page = at / KERNEL_PAGE;
    on() && PAGES.load(Relaxed) < most() && landed_lately(page, 1) && !banned(page)
}

/// Snapshots of pages made hot, put in the table.
fn put(made: Vec<(usize, Snap)>) {
    if made.is_empty() {
        return;
    }
    let mut hot = hot_mut();
    let mut n = 0;
    for (at, snap) in made {
        let b = hot.entry(at / PAGE).or_insert_with(|| Arc::new(HotBlock::new()));
        let part = at % PAGE / KERNEL_PAGE;
        // (A landing mark left from before is kept: at worst a write of the
        // title's is taken for a landing once, and told all the same.)
        if b.snaps()[part].replace(snap).is_none() {
            n += 1;
        }
    }
    PAGES.fetch_add(n, Relaxed);
    count(c::PROMOTED, n as u64);
}

/// The kernel reset the pages it found (`found`, 4 KiB addresses in order),
/// in a range with no hot page: those a landing wrote lately are made hot,
/// their snapshots taken now (their next write faults once more).
pub(super) fn promote_reset(found: &[usize]) {
    if !on() {
        return;
    }
    let began = std::time::Instant::now();
    let made: Vec<(usize, Snap)> = found.iter().filter(|&&at| may_promote(at)).filter_map(|&at| Some((at, snapshot(at)?))).collect();
    if !made.is_empty() {
        count(c::BYTES, (made.len() * KERNEL_PAGE) as u64);
        put(made);
        count(c::NS, began.elapsed().as_nanos() as u64);
    }
}

/// The pages the kernel found written in blocks `[first, last)` (`found`,
/// 4 KiB addresses in order), asked without its reset: those to tell are put
/// first, in order, and their number returned, with the pages to reset (in
/// order). Hot pages found as they were are not told; hot pages are not
/// reset unless they go back to the kernel's reset; pages made hot here are
/// not reset either. The caller holds the range.
pub(super) fn sift(first: usize, last: usize, found: &mut [usize]) -> (usize, Vec<usize>) {
    let began = std::time::Instant::now();
    count(c::ASKINGS, 1);
    let blocks: Vec<(usize, Arc<HotBlock>)> = hot().range(first..last).map(|(&k, b)| (k, b.clone())).collect();
    let mut reset = Vec::with_capacity(found.len());
    let mut made: Vec<(usize, Snap)> = Vec::new();
    let mut told = 0;
    let mut dropped = 0usize;
    let mut compared = 0u64;
    let mut at_block = 0;
    for i in 0..found.len() {
        let at = found[i];
        let block = at / PAGE;
        while at_block < blocks.len() && blocks[at_block].0 < block {
            at_block += 1;
        }
        let part = at % PAGE / KERNEL_PAGE;
        let page = at / KERNEL_PAGE;
        let mut tell = true;
        let mut keep = false;
        if let Some((_, b)) = blocks.get(at_block).filter(|(k, _)| *k == block) {
            let mut snaps = b.snaps();
            if let Some(snap) = snaps[part].as_mut() {
                if !landed_lately(page, AGE_FRAMES) {
                    // Not landed in lately: back to the kernel's reset.
                    snaps[part] = None;
                    dropped += 1;
                    count(c::AGED, 1);
                } else {
                    let mut bits = [0u64; RECORDS.div_ceil(64)];
                    compared += KERNEL_PAGE as u64;
                    // SAFETY: the snapshot is ours, under its lock; title
                    // memory that cannot be read fails.
                    let read = unsafe { crate::safecopy::changed(at as *const u8, snap.as_mut_ptr(), RECORDS, &mut bits) };
                    if !read {
                        snaps[part] = None;
                        dropped += 1;
                        count(c::FAILED, 1);
                    } else if bits.iter().all(|&w| w == 0) {
                        tell = false;
                        keep = true;
                        count(c::UNCHANGED, 1);
                    } else if b.landed.fetch_and(!(1u16 << part), std::sync::atomic::Ordering::Acquire) & (1 << part) != 0 {
                        keep = true;
                        count(c::SPARED, 1);
                    } else {
                        // The title's write: back to the kernel's reset.
                        snaps[part] = None;
                        dropped += 1;
                        ban(page);
                        count(c::TITLE, 1);
                    }
                }
            }
        }
        if !keep && may_promote(at) {
            if let Some(snap) = snapshot(at) {
                compared += KERNEL_PAGE as u64;
                made.push((at, snap));
                keep = true;
            }
        }
        if keep {
            count(c::KEPT, 1);
        } else {
            reset.push(at);
        }
        if tell {
            found[told] = at;
            told += 1;
        }
    }
    if dropped != 0 {
        PAGES.fetch_sub(dropped, Relaxed);
    }
    put(made);
    count(c::BYTES, compared);
    count(c::NS, began.elapsed().as_nanos() as u64);
    (told, reset)
}

/// At the frame line: hot pages no landing wrote lately are dropped (their
/// watch was not reset since: the next asking tells them and resets them),
/// and bans that ended.
fn sweep() {
    if PAGES.load(Relaxed) != 0 {
        let mut hot = hot_mut();
        let mut dropped = 0;
        hot.retain(|&block, b| {
            let mut snaps = b.snaps();
            for (part, snap) in snaps.iter_mut().enumerate() {
                if snap.is_some() && (!on() || !landed_lately(block * PARTS + part, AGE_FRAMES)) {
                    *snap = None;
                    dropped += 1;
                }
            }
            snaps.iter().any(Option::is_some)
        });
        PAGES.fetch_sub(dropped, Relaxed);
        count(c::SWEPT, dropped as u64);
    }
    let now = crate::frame::current();
    if let Some(b) = BANNED.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        b.retain(|_, until| *until > now);
    }
}

/// For the frame-rate line: what was kept off the kernel's reset, per frame.
pub(crate) fn line(frames: f64) {
    if !on() && PAGES.load(Relaxed) == 0 {
        return;
    }
    sweep();
    let n: Vec<f64> = COUNTS.iter().map(|c| c.swap(0, Relaxed) as f64 / frames).collect();
    let hot = PAGES.load(Relaxed);
    tracing::info!(
        "landed pages kept off the write watch's reset (VICTORY_LAND_NO_REARM=1): {} hot ({:.1} MB of snapshots); per frame \
         {:.0} kept unreset at {:.1} askings, {:.0} faults spared (changed by a landing since the last asking), {:.0} found \
         as they were and not told, {:.2} MB compared instead in {:.2} ms; {:.1} made hot, back to the reset: {:.1} no \
         landing lately, {:.1} written by the title, {:.1} unreadable, {:.1} dropped at the line",
        hot,
        (hot * KERNEL_PAGE) as f64 / (1 << 20) as f64,
        n[c::KEPT],
        n[c::ASKINGS],
        n[c::SPARED],
        n[c::UNCHANGED],
        n[c::BYTES] / (1 << 20) as f64,
        n[c::NS] / 1e6,
        n[c::PROMOTED],
        n[c::AGED],
        n[c::TITLE],
        n[c::FAILED],
        n[c::SWEPT],
    );
}

/// For tests: every hot page dropped (as [`sweep`] drops them).
#[cfg(test)]
pub(crate) fn drop_all() {
    let mut hot = hot_mut();
    let n: usize = hot.values().map(|b| b.snaps().iter().filter(|s| s.is_some()).count()).sum();
    hot.clear();
    PAGES.fetch_sub(n, Relaxed);
    BANNED.lock().unwrap_or_else(|e| e.into_inner()).take();
}

/// For tests: whether the page at `at` is hot.
#[cfg(test)]
pub(crate) fn is_hot(at: usize) -> bool {
    hot().get(&(at / PAGE)).is_some_and(|b| b.snaps()[at % PAGE / KERNEL_PAGE].is_some())
}

#[cfg(test)]
mod tests;
