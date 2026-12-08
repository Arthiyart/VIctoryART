//! What shaders wrote goes into title memory on a few threads
//! (`VICTORY_LAND`, on by default; `=0` merges piece by piece on the thread
//! that lands flights, as before).
//!
//! The relay's thread (`crate::host::relay`) was 58-60 ms of a 104 ms frame
//! landing (run record-1): some 1,500 pieces of 64 KiB, 98 MB, fetched from
//! copies in the card's memory, and each of them searched from both ends,
//! cleared room for, read from title memory, copied, merged and compared
//! again while it was put, one after the other; a lock and a protection
//! call to open the guard of each, and the kernel's fault on the first
//! write to each 4 KiB page of memory just made writable again.
//!
//! Here a piece is merged in one pass ([`crate::safecopy::merge`]): what
//! the card holds is compared with what it held 32 bytes at a time, title
//! memory is read only where they differ, just before the dwords that
//! change are stored. The pieces of a landing are cut into jobs for a few
//! threads kept for it ([`Pool`]).
//!
//! What stays in order: pieces in the same 64 KiB of title memory are in
//! one job, in the order they were given (two copies may hold the same
//! title memory); a landing's copies in the card's memory come before its
//! other copies; a landing is done, whole, before the title is told
//! anything and before the next one starts (`Host::relay_land`).
//!
//! With `VICTORY_LAND_BESIDE` (on by default) title memory that is a view of
//! the title's physical pages is written through a view of our own of the
//! same pages ([`crate::inplace::beside`]). The guards (`crate::watch`) are
//! read-only title views: they stay as they are, no protection changes, and
//! [`crate::watch::landed_beside`] notes the blocks written afterwards, so
//! that the next refresh takes them as before.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};

/// The unit pieces are cut in (of title memory), and the guards' blocks.
pub(crate) const BLOCK: usize = 64 << 10;
/// The unit title memory is there or not in.
const PAGE: usize = 4096;
/// About this many bytes to a job.
const JOB: usize = 256 << 10;

/// See the file.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_LAND").is_none_or(|v| v != "0") && crate::safecopy::on() && crate::shadow::exact_back()
    })
}

/// How many threads land, the relay's own counted (`VICTORY_LAND_THREADS`).
fn threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        let asked = std::env::var("VICTORY_LAND_THREADS").ok().and_then(|v| v.trim().parse().ok());
        asked.unwrap_or_else(|| std::thread::available_parallelism().map_or(2, |n| n.get() / 4).clamp(1, 4)).clamp(1, 16)
    })
}

/// Whether views of the title's pages are written through one of ours.
fn beside_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAND_BESIDE").is_none_or(|v| v != "0"))
}

/// Whether pieces an earlier fetch holds as they are now are left out
/// ([`Had`]; `VICTORY_LAND_SKIP=1`, off by default: counted either way).
pub(crate) fn skip_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAND_SKIP").is_some_and(|v| v == "1"))
}

/// Since the last frame-rate line; microseconds first.
pub(crate) mod stat {
    /// Which pieces to fetch; their list recorded and sent.
    pub(crate) const GATHER: usize = 0;
    /// Looking for what shaders wrote to copies in the PC's memory, the part
    /// done while the fetch was on its way.
    pub(crate) const SCAN_BESIDE: usize = 1;
    /// The same, with nothing else to wait for.
    pub(crate) const SCAN: usize = 2;
    /// Merging what was fetched: until the last job is done, and the jobs'
    /// time on all threads.
    pub(crate) const CARD: usize = 3;
    pub(crate) const CARD_ALL: usize = 4;
    /// Merging what the scan found.
    pub(crate) const BACK: usize = 5;
    pub(crate) const BACK_ALL: usize = 6;
    /// In the jobs: waiting for the lock against the title's bytes going in.
    pub(crate) const LOCK: usize = 7;
    /// In the jobs: guards opened before a write, or noted after one.
    pub(crate) const NOTES: usize = 8;
    /// The flights' ranges done with; reading back, resets; what the title
    /// is told; the rest (the line's account).
    pub(crate) const DONE: usize = 9;
    pub(crate) const READ_BACKS: usize = 10;
    pub(crate) const TOLD: usize = 11;
    pub(crate) const REST: usize = 12;
    /// Counts: pieces merged, those with a new byte, their 4 KiB pages,
    /// those with a new byte, blocks of 32 bytes with a new byte, dwords put.
    pub(crate) const PIECES: usize = 13;
    pub(crate) const NEW_PIECES: usize = 14;
    pub(crate) const PAGES: usize = 15;
    pub(crate) const NEW_PAGES: usize = 16;
    pub(crate) const NEW_BLOCKS: usize = 17;
    pub(crate) const DWORDS: usize = 18;
    /// Pieces put through a view of ours, through the title's; pages where
    /// title memory was not there.
    pub(crate) const BESIDE: usize = 19;
    pub(crate) const DIRECT: usize = 20;
    pub(crate) const MISSING: usize = 21;
    /// Bytes asked for twice in a landing (fetched once); pieces and bytes
    /// an earlier fetch held already.
    pub(crate) const TWICE: usize = 22;
    pub(crate) const HAD: usize = 23;
    pub(crate) const HAD_BYTES: usize = 24;
    /// Jobs.
    pub(crate) const JOBS: usize = 25;
    /// Parts of [`READ_BACKS`]: textures shaders wrote that the title reads
    /// (`texback::land`), buffer read-backs (map and copy into title memory),
    /// and the flight's card plan and own work told done. (These and the
    /// four below: from rorodev6/victory-nvidia-megafork 2d1dc382.)
    pub(crate) const RB_TEXTURES: usize = 26;
    pub(crate) const RB_BUFFERS: usize = 27;
    pub(crate) const RB_DONE: usize = 28;
    /// Counts for those: texture read-backs landed, buffer read-backs and
    /// their bytes.
    pub(crate) const RB_TEXTURE_COUNT: usize = 29;
    pub(crate) const RB_BUFFER_COUNT: usize = 30;
    pub(crate) const RB_BUFFER_BYTES: usize = 31;
    /// Writing texture read-backs into title memory (`texback::write`, on
    /// its own thread with `VICTORY_TEXBACK_ASYNC=1`): waiting for the
    /// locks against mapping changes, the work after, read-backs written,
    /// and those replaced by a newer one before they were.
    pub(crate) const TB_WAIT: usize = 32;
    pub(crate) const TB_WORK: usize = 33;
    pub(crate) const TB_WRITTEN: usize = 34;
    pub(crate) const TB_REPLACED: usize = 35;
    /// Copies and resolves into textures the title fills that went back
    /// into title memory (`VICTORY_COPY_BACK`, vilocity ee93826c8): written,
    /// bytes read back from the card for them, 4 KiB pages put.
    pub(crate) const TB_COPY_BACKS: usize = 36;
    pub(crate) const TB_COPY_READ: usize = 37;
    pub(crate) const TB_COPY_PAGES: usize = 38;
    /// With `VICTORY_TEXBACK_NO_WAIT=1`: read-backs written without the
    /// lock against mapping changes (it was taken alone), and of them those
    /// that had to wait for it after all (a page away for the moment).
    pub(crate) const TB_UNLOCKED: usize = 39;
    pub(crate) const TB_RELOCKED: usize = 40;
    /// Read-back targets made on the translating threads (`texback`'s
    /// `Target::make`) that found a change of title memory's mapping under
    /// way or waited for; the microseconds they stood at its lock; with
    /// `VICTORY_TEXBACK_MAKE_NO_WAIT=1` those made beside it, and those made
    /// with the lock after all.
    pub(crate) const TB_MAKE_BUSY: usize = 41;
    pub(crate) const TB_MAKE_WAIT: usize = 42;
    pub(crate) const TB_MAKE_BESIDE: usize = 43;
    pub(crate) const TB_MAKE_AGAIN: usize = 44;
    pub(crate) const COUNT: usize = 45;
}

static STATS: [AtomicU64; stat::COUNT] = [const { AtomicU64::new(0) }; stat::COUNT];

pub(crate) fn count(which: usize, n: u64) {
    STATS[which].fetch_add(n, Ordering::Relaxed);
}

/// Adds the microseconds since `from` to `which`; now.
pub(crate) fn spent(which: usize, from: std::time::Instant) -> std::time::Instant {
    let now = std::time::Instant::now();
    count(which, (now - from).as_micros() as u64);
    now
}

/// For the frame-rate line: where landing went, per frame.
pub(crate) fn log(frames: f64) {
    crate::watch::unreset_line(frames);
    crate::watch::seal_line(frames);
    crate::watch::combine_line(frames);
    let t: Vec<f64> = TAKEN.iter().map(|t| t.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if t[0] > 0.0 {
        tracing::info!(
            "blocks landed in beside the guards per frame: {:.0}, {:.0} of them held by the copy they were landed through, which takes \
             them no more (VICTORY_LAND_TAKEN={})",
            t[0],
            t[1],
            u8::from(taken()),
        );
    }
    let d: Vec<f64> = TITLE.iter().map(|t| t.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if taken_title() && d[0] > 0.0 {
        let mb = |v: f64| v / (1 << 20) as f64;
        tracing::info!(
            "landed through the title's address per frame (VICTORY_LAND_TAKEN_TITLE=1): {:.0} pieces with a new byte, {:.2} MB; \
             {:.0} blocks asked about at once, {:.0} of them held by the copy they were landed through, which takes them no more \
             (the refreshes after leave {:.1} MB alone), {:.0} not held (a 4 KiB differs, or never taken), {:.0} not memory the \
             kernel watches; {:.2} ms on the landing's threads",
            d[0],
            mb(d[1]),
            d[2],
            d[3],
            mb(d[3] * BLOCK as f64),
            d[4],
            d[5],
            d[6] / 1000.0,
        );
    }
    let late: Vec<f64> = LATE.iter().map(|t| t.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if ask_late() && late[0] > 0.0 {
        tracing::info!(
            "blocks landed through the title's address asked about once the landing's jobs were done per frame \
             (VICTORY_LAND_ASK_LATE=1, gaps up to {} KiB): {:.0} blocks in {:.1} kernel askings for {:.1} landings, {:.0} blocks \
             between them asked about too; {:.2} ms on the landing's thread, {:.2} ms on all threads (asking and checking)",
            ask_gap() * BLOCK >> 10,
            late[1],
            late[2],
            late[0],
            late[3],
            late[4] / 1000.0,
            late[5] / 1000.0,
        );
    }
    let sh: Vec<f64> = SHARED.iter().map(|t| t.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if taken_title() && sh[0] > 0.0 {
        tracing::info!(
            "blocks landed in through the title's address by several copies per frame: {:.1}; with VICTORY_LAND_TAKEN_SHARED={} \
             {:.1} of their copies asked about, {:.1} noted as up to date with them (the rest, and every such block without the \
             switch, taken again by each copy's next refresh)",
            sh[0],
            u8::from(taken_shared()),
            sh[1],
            sh[2],
        );
    }
    let m: Vec<f64> = MERGED.iter().map(|t| t.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if taken_merge() && m[0] > 0.0 {
        tracing::info!(
            "blocks merged into title memory outside the landing's threads per frame (VICTORY_LAND_TAKEN_MERGE=1): {:.1} asked about, \
             {:.1} held by the copy, which takes them no more (the refreshes after leave {:.1} MB alone), {:.1} not held, {:.1} not \
             memory the kernel watches",
            m[0],
            m[1],
            m[1] * BLOCK as f64 / (1 << 20) as f64,
            m[2],
            m[3],
        );
    }
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if s[stat::PIECES] == 0.0 && s[stat::REST] == 0.0 {
        return;
    }
    let ms = |i: usize| s[i] / 1000.0;
    let mb = |v: f64| v / (1 << 20) as f64;
    tracing::info!(
        "landing per frame (VICTORY_LAND={}, {} threads): which pieces to fetch {:.2} ms, then the fetches (the relay's line); \
         looking through copies in the PC's memory {:.2} ms beside them and {:.2} ms more; merging what was fetched {:.2} ms \
         ({:.2} ms on all threads, {:.0} jobs), merging the others {:.2} ms ({:.2} on all threads); of the threads' time \
         {:.2} ms waiting for the title's bytes going in, {:.2} ms opening or noting guards; then ranges done with {:.2} ms, \
         read-backs and lists {:.2}, the title told {:.2}, the rest {:.2}",
        u8::from(on()),
        threads(),
        ms(stat::GATHER),
        ms(stat::SCAN_BESIDE),
        ms(stat::SCAN),
        ms(stat::CARD),
        ms(stat::CARD_ALL),
        s[stat::JOBS],
        ms(stat::BACK),
        ms(stat::BACK_ALL),
        ms(stat::LOCK),
        ms(stat::NOTES),
        ms(stat::DONE),
        ms(stat::READ_BACKS),
        ms(stat::TOLD),
        ms(stat::REST),
    );
    tracing::info!(
        "read-backs and lists per frame: textures shaders wrote {:.2} ms ({:.1} landed), buffer read-backs {:.2} ms \
         ({:.1} of them, {:.2} MB), card plans and own work done {:.2} ms",
        ms(stat::RB_TEXTURES),
        s[stat::RB_TEXTURE_COUNT],
        ms(stat::RB_BUFFERS),
        s[stat::RB_BUFFER_COUNT],
        mb(s[stat::RB_BUFFER_BYTES]),
        ms(stat::RB_DONE),
    );
    tracing::info!(
        "texture read-backs written per frame (VICTORY_TEXBACK_ASYNC={}): {:.1}, {:.1} replaced by a newer one first; \
         waiting for the mapping locks {:.2} ms, tiling and writing {:.2} ms",
        u8::from(crate::texback::asynchronous()),
        s[stat::TB_WRITTEN],
        s[stat::TB_REPLACED],
        ms(stat::TB_WAIT),
        ms(stat::TB_WORK),
    );
    if crate::texback::no_wait() {
        tracing::info!(
            "texture read-backs written without waiting for a change of mapping per frame (VICTORY_TEXBACK_NO_WAIT=1): {:.1}, \
             {:.1} of them waited for it after all",
            s[stat::TB_UNLOCKED],
            s[stat::TB_RELOCKED],
        );
    }
    if s[stat::TB_MAKE_BUSY] > 0.0 || crate::texback::make_no_wait() {
        tracing::info!(
            "read-back targets made by the translating threads during a change of title memory's mapping, per frame: {:.2}, \
             {:.2} ms standing at its lock; made beside it (VICTORY_TEXBACK_MAKE_NO_WAIT={}) {:.2}, {:.2} made with the lock \
             after all (a change in between, or a page away)",
            s[stat::TB_MAKE_BUSY],
            ms(stat::TB_MAKE_WAIT),
            u8::from(crate::texback::make_no_wait()),
            s[stat::TB_MAKE_BESIDE],
            s[stat::TB_MAKE_AGAIN],
        );
    }
    if crate::texback::copies_back() {
        tracing::info!(
            "copies into textures the title fills, put into title memory per frame (VICTORY_COPY_BACK): {:.1}, {:.2} MB read back \
             from the card for them, {:.0} pages of 4 KiB written ({:.2} MB)",
            s[stat::TB_COPY_BACKS],
            mb(s[stat::TB_COPY_READ]),
            s[stat::TB_COPY_PAGES],
            mb(s[stat::TB_COPY_PAGES] * PAGE as f64),
        );
    }
    tracing::info!(
        "landed per frame: {:.0} pieces, {:.0} with a new byte; of their {:.0} pages of 4 KiB {:.0} with a new byte ({:.1} MB), \
         {:.1} MB in blocks of 32 bytes with one, {:.2} MB put as dwords; {:.0} pieces through a view of ours \
         (VICTORY_LAND_BESIDE={}), {:.0} through the title's; {:.0} pages not there; asked for twice in a landing {:.1} MB; \
         held already by an earlier fetch {:.0} pieces {:.1} MB (VICTORY_LAND_SKIP={})",
        s[stat::PIECES],
        s[stat::NEW_PIECES],
        s[stat::PAGES],
        s[stat::NEW_PAGES],
        mb(s[stat::NEW_PAGES] * PAGE as f64),
        mb(s[stat::NEW_BLOCKS] * 32.0),
        mb(s[stat::DWORDS] * 4.0),
        s[stat::BESIDE],
        u8::from(beside_on()),
        s[stat::DIRECT],
        s[stat::MISSING],
        mb(s[stat::TWICE]),
        s[stat::HAD],
        mb(s[stat::HAD_BYTES]),
        u8::from(skip_on()),
    );
}

/// Threads kept for landing, and the work they are at.
struct Pool {
    state: Mutex<State>,
    more: Condvar,
    idle: Condvar,
    /// One batch at a time.
    turn: Mutex<()>,
    threads: usize,
    // From ReTerryDavis/ReVIctory 3e5cb1d44: the batch's numbers are taken
    // without the lock (one atomic add each, not the lock twice per number).
    /// The next number of the batch, and how many it has.
    next: AtomicUsize,
    count: AtomicUsize,
    /// Helpers inside the batch.
    running: AtomicUsize,
    /// Whether a call of a helper panicked in the batch.
    panicked: std::sync::atomic::AtomicBool,
}

struct State {
    /// What to do with each number below `count` (`None`: no batch).
    work: Option<Work>,
    /// Counts batches, so that a helper done with one does not enter it again.
    epoch: u64,
}

#[derive(Clone, Copy)]
struct Work(*const (dyn Fn(usize) + Sync));

// SAFETY: the closure may be called from any thread (`Sync`), and
// `Pool::each` keeps it alive until no helper is inside a call.
unsafe impl Send for Work {}

impl Pool {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn new(name: &'static str, threads: usize) -> &'static Pool {
        let pool: &'static Pool = Box::leak(Box::new(Pool {
            state: Mutex::new(State { work: None, epoch: 0 }),
            more: Condvar::new(),
            idle: Condvar::new(),
            turn: Mutex::new(()),
            threads,
            next: AtomicUsize::new(0),
            count: AtomicUsize::new(0),
            running: AtomicUsize::new(0),
            panicked: std::sync::atomic::AtomicBool::new(false),
        }));
        for i in 1..threads {
            // (A helper that is not there is only missed.)
            let _ = std::thread::Builder::new().name(format!("{name}-{i}")).spawn(move || {
                if name == "victory-land" {
                    crate::cores::keep_helper_on_fast_cores(name);
                } else {
                    crate::cores::keep_many_on_fast_cores(name);
                }
                pool.help()
            });
        }
        pool
    }

    fn help(&self) {
        // (The thread that calls `each` waits for this one's share.)
        let mut priority = crate::cores::Priority::new();
        let mut seen = 0u64;
        loop {
            let (work, count) = {
                let mut state = self.state();
                loop {
                    // (Counted in `running` under the lock while there is
                    // work: `each` does not return before it is let go.)
                    if let Some(work) = state.work
                        && state.epoch != seen
                        && self.next.load(Ordering::Relaxed) < self.count.load(Ordering::Relaxed)
                    {
                        seen = state.epoch;
                        self.running.fetch_add(1, Ordering::AcqRel);
                        break (work, self.count.load(Ordering::Relaxed));
                    }
                    state = self.more.wait(state).unwrap_or_else(|e| e.into_inner());
                }
            };
            let mut panicked = false;
            let timed = crate::host::pipe::Timer::begin(crate::host::pipe::LAND, None);
            loop {
                let i = self.next.fetch_add(1, Ordering::Relaxed);
                if i >= count {
                    break;
                }
                let working = crate::timeline::span("a landing's job");
                // SAFETY: counted in `running`, so `each` has not returned.
                panicked |= std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { (*work.0)(i) })).is_err();
                working.end();
                priority.keep();
            }
            drop(timed);
            if panicked {
                self.panicked.store(true, Ordering::Release);
            }
            if self.running.fetch_sub(1, Ordering::AcqRel) == 1 {
                // (Under the lock `each` waits with: not missed.)
                let _state = self.state();
                self.idle.notify_all();
            }
        }
    }

    /// Calls `f` with every number below `count`, on the pool's threads and
    /// this one, and returns when every call has.
    fn each(&self, count: usize, f: &(dyn Fn(usize) + Sync)) {
        if count < 2 || self.threads < 2 {
            (0..count).for_each(f);
            return;
        }
        let _spread = crate::timeline::span("landing: spread over threads");
        let _turn = self.turn.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: the lifetime is left out only until this call returns, and
        // it does not before no helper is inside `f` and none can enter.
        let work = Work(unsafe { std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), *const (dyn Fn(usize) + Sync + 'static)>(f) });
        {
            let mut state = self.state();
            self.next.store(0, Ordering::Relaxed);
            self.count.store(count, Ordering::Relaxed);
            self.panicked.store(false, Ordering::Relaxed);
            state.work = Some(work);
            state.epoch = state.epoch.wrapping_add(1);
        }
        if count > self.threads {
            self.more.notify_all();
        } else {
            (1..count).for_each(|_| self.more.notify_one());
        }
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            loop {
                let i = self.next.fetch_add(1, Ordering::Relaxed);
                if i >= count {
                    break;
                }
                f(i);
            }
        }));
        // (After a panic here: nothing more is begun.)
        self.next.store(count, Ordering::Relaxed);
        // No helper enters the batch from here on (under the lock they enter
        // with); those inside are waited for, awake a little first
        // (`crate::join`), then asleep under that lock, as before.
        self.state().work = None;
        crate::join::wait(
            crate::join::LAND,
            || self.running.load(Ordering::Acquire) == 0,
            || {
                let mut state = self.state();
                while self.running.load(Ordering::Acquire) > 0 {
                    state = self.idle.wait(state).unwrap_or_else(|e| e.into_inner());
                }
            },
        );
        let panicked = self.panicked.load(Ordering::Acquire);
        if let Err(panic) = ran {
            std::panic::resume_unwind(panic);
        }
        assert!(!panicked, "a job of landing panicked");
    }
}

/// [`Pool::each`] on the threads kept for landing.
pub(crate) fn each(count: usize, f: &(dyn Fn(usize) + Sync)) {
    static POOL: OnceLock<&'static Pool> = OnceLock::new();
    POOL.get_or_init(|| Pool::new("victory-land", threads())).each(count, f);
}

/// [`Pool::each`] on threads kept for the title's bytes under flights' writes
/// (`VICTORY_UNDER_THREADS`, 6 with this one).
pub(crate) fn each_under(count: usize, f: &(dyn Fn(usize) + Sync)) {
    static POOL: OnceLock<&'static Pool> = OnceLock::new();
    POOL.get_or_init(|| {
        let threads = std::env::var("VICTORY_UNDER_THREADS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(6usize);
        Pool::new("victory-under", threads.clamp(1, 16))
    })
    .each(count, f);
}

/// Calls `f` with every number below `count`, on this thread and on threads
/// kept for making descriptors (`VICTORY_VIEW_THREADS`, 4 with this one, 6 for records; 1:
/// on this one alone). Those for `records`, the heaps' records copied as
/// bytes, are others than those for the views picked by index: submissions
/// wait for the first, lists for the second, and each kept the other waiting.
pub(crate) fn each_view(records: bool, count: usize, f: &(dyn Fn(usize) + Sync)) {
    static POOLS: [OnceLock<&'static Pool>; 2] = [const { OnceLock::new() }; 2];
    POOLS[usize::from(records)]
        .get_or_init(|| {
            let threads = std::env::var("VICTORY_VIEW_THREADS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(if records { 6usize } else { 4 });
            Pool::new(if records { "victory-records" } else { "victory-views" }, threads.clamp(1, 16))
        })
        .each(count, f);
}

/// A piece to land: the copy's number, the title address, its bytes.
pub(crate) type Piece = (u64, usize, usize);

/// `pieces` in the order they are landed: by the 64 KiB block of title
/// memory they lie in, those in one block in the order given (each is
/// within one block). Where one copy alone has pieces in a block, those
/// that overlap or touch are one piece: a landing's flights declare parts
/// of the same memory, and what overlapped came down and was merged twice.
/// Each with the number of the piece given that it begins with.
pub(crate) fn ordered(pieces: &[Piece]) -> Vec<(usize, usize, usize)> {
    let mut order: Vec<usize> = (0..pieces.len()).collect();
    order.sort_by_key(|&i| pieces[i].1 / BLOCK);
    let mut out: Vec<(usize, usize, usize)> = Vec::with_capacity(order.len());
    for group in order.chunk_by(|&a, &b| pieces[a].1 / BLOCK == pieces[b].1 / BLOCK) {
        let alone = group.len() > 1 && group.iter().all(|&i| pieces[i].0 == pieces[group[0]].0);
        if !alone {
            out.extend(group.iter().map(|&i| (i, pieces[i].1, pieces[i].2)));
            continue;
        }
        let mut sorted = group.to_vec();
        sorted.sort_by_key(|&i| pieces[i].1);
        let begun = out.len();
        for i in sorted {
            let (_, at, len) = pieces[i];
            match out[begun..].last_mut() {
                Some(last) if at <= last.1 + last.2 => {
                    let end = (last.1 + last.2).max(at + len);
                    count(stat::TWICE, (last.2 + len - (end - last.1)) as u64);
                    last.2 = end - last.1;
                }
                _ => out.push((i, at, len)),
            }
        }
    }
    out
}

/// Pieces (title address, bytes; in [`ordered`]'s order) as jobs: runs of
/// about [`JOB`] bytes that end where a block ends.
pub(crate) fn jobs(pieces: &[(usize, usize)]) -> Vec<std::ops::Range<usize>> {
    let mut out: Vec<std::ops::Range<usize>> = Vec::new();
    let (mut from, mut bytes) = (0, 0);
    for (i, &(at, len)) in pieces.iter().enumerate() {
        let new_block = i == 0 || pieces[i - 1].0 / BLOCK != at / BLOCK;
        if bytes >= JOB && new_block {
            out.push(from..i);
            (from, bytes) = (i, 0);
        }
        bytes += len;
    }
    if from < pieces.len() {
        out.push(from..pieces.len());
    }
    out
}

/// What earlier fetches brought, for as long as a flight they ran behind
/// has not landed: per fetch, the value the host's fence had been given
/// behind the last flight sent before it, and by copy (its number) and
/// piece the offsets it brought.
///
/// A fetch on the drawing queue runs behind everything sent before it, so
/// it brings what those flights' shaders wrote too, and the merge of it put
/// that into title memory. Their own landings flag the same pieces and
/// fetched them again, to find every byte merged. A piece that a fetch held
/// whole, behind the flight that flags it, has nothing more of that flight.
/// (Bytes left out of that merge, the title's that went up behind the
/// fetch, went up behind that flight too, and stand over what it wrote.)
#[derive(Default)]
pub(crate) struct Had(Vec<(u64, std::collections::HashMap<(u64, usize), (usize, usize)>)>);

impl Had {
    /// Flights from the one behind which `fence` is signalled on are landed
    /// next: what is of no use to them is dropped.
    pub(crate) fn landing(&mut self, fence: u64) {
        self.0.retain(|had| had.0 >= fence);
    }

    /// A fetch that ran behind every flight up to `fence` brought (copy,
    /// title address, bytes) `pieces`. They are merged before the next ask.
    pub(crate) fn fetched(&mut self, fence: u64, pieces: impl Iterator<Item = Piece>) {
        let mut all = std::collections::HashMap::new();
        for (copy, at, len) in pieces {
            // (Two parts of a block that do not touch: the longer one.)
            let had = all.entry((copy, at / BLOCK)).or_insert((at, at + len));
            if len > had.1 - had.0 {
                *had = (at, at + len);
            }
        }
        self.0.push((fence, all));
    }

    /// Whether a fetch behind the flight of `fence` brought all of the
    /// piece.
    pub(crate) fn holds(&self, fence: u64, (copy, at, len): Piece) -> bool {
        self.0.iter().any(|(behind, all)| {
            *behind >= fence && all.get(&(copy, at / BLOCK)).is_some_and(|had| had.0 <= at && at + len <= had.1)
        })
    }
}

/// Whether a piece is put through a view of ours while the runtime changes
/// a mapping too (`VICTORY_LAND_ANYTIME=0`: through the title's address, as
/// before).
///
/// While the world streams a change is under way nearly all the time (pages
/// are mapped in groups, eight threads side by side: 28 of 1,620 pieces a
/// frame went through a view of ours in run textures-4, 630 in run n03). Put
/// through the title's address a piece opens the guards of its blocks, 5,000
/// changes of protection a frame, which wait for the address-space lock the
/// mapping wants as well, and every refresh guards them again: the frame went
/// from 105 to 140 ms. The record names a run of a section only while it is
/// mapped there (it is taken out before a view goes and put in when one is
/// there), so the change is one of other memory, or one the title makes of
/// memory its shaders are writing at that moment, which it may not (its
/// fences are signalled after the landing).
fn anytime() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAND_ANYTIME").is_none_or(|v| v != "0"))
}

/// What a job wrote beside the guards, to be noted ([`Notes::flush`]).
#[derive(Default)]
pub(crate) struct Notes {
    /// Pages of 4 KiB, by number.
    pages: Vec<usize>,
    /// Per piece, from the first such page to the last: address, bytes.
    spans: Vec<(usize, usize)>,
    /// Per piece put beside the guards, all of it: its 64 KiB block and the
    /// copy it was landed through (which the job holds until the flush).
    landed: Vec<(usize, *const crate::shadow::Shadow)>,
    /// Per piece with a new byte put through the title's own address: its
    /// 64 KiB block, its bytes from the first such page's start to the last
    /// one's end, and the copy it was landed through (null: not to be noted).
    /// Only with [`taken_title`].
    direct: Vec<(usize, usize, *const crate::shadow::Shadow)>,
    /// Blocks of 32 bytes the pieces held that were new to the copy's CPU
    /// side, counted up by every piece (for `crate::volume`).
    pub(crate) new_blocks: u64,
    /// Where [`Notes::flush`] leaves `direct` for the landing's caller to
    /// note once all its jobs are done ([`Late`], `VICTORY_LAND_ASK_LATE`);
    /// `None`: noted by the job itself.
    late: Option<std::ptr::NonNull<Late>>,
}

/// Whether the blocks a landing's jobs put through the title's own address
/// are asked about and noted once all its jobs are done, by spans of blocks
/// with small gaps between them, instead of by each job at its end
/// (`VICTORY_LAND_ASK_LATE=1`; off by default, to be measured). Only with
/// `VICTORY_LAND_TAKEN_TITLE`, whose notes these are.
///
/// Why: run t38-base-2 made 487 kernel askings a frame on the landing's
/// threads, 12.7 ms, one per 64 KiB block (each job asks about its own
/// blocks), while the submissions' askings made 1,150 more and the asking
/// begun ahead was waited for 5.3 ms a frame on the submitting thread. Apart
/// from the game (`GetWriteWatch` with its reset, one thread) an asking of
/// 64 KiB costs 0.5 us, one of 1 MiB 1.8 us, of 4 MiB 4.3 us: walking the
/// range is cheap; with six threads asking at once each call took 14.6 us,
/// the kernel letting one in at a time. So the many small askings mostly
/// wait for one another and for the big ones, and fewer askings of a little
/// more memory cost the kernel less in all.
///
/// What is the same: each block a job wrote through the title's address is
/// asked about after its bytes are in (later, once the other jobs are done
/// too, before the title is told anything), and each of its copies is noted
/// as up to date with it only if title memory and the copy's CPU side are
/// the same in every 4 KiB written since the copy took it
/// ([`crate::shadow::Shadow::landed_title`]), as before. A span holds the
/// blocks between those landed in ([`crate::watch::land_spans`]: at most
/// `VICTORY_LAND_ASK_GAP_KB` of them, 1024 unset, all memory the kernel
/// watches): what the title wrote there is noted as any asking notes it.
/// The spans are asked about and their blocks checked on the landing's
/// threads, a span to a job.
pub(crate) fn ask_late() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_LAND_ASK_LATE") && taken_title())
}

/// `VICTORY_LAND_ASK_GAP_KB` ([`ask_late`]) in blocks.
fn ask_gap() -> usize {
    static GAP: OnceLock<usize> = OnceLock::new();
    *GAP.get_or_init(|| {
        let kb = std::env::var("VICTORY_LAND_ASK_GAP_KB").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(1024);
        (kb << 10) / BLOCK
    })
}

/// Since the last frame-rate line, for [`ask_late`]: landings noted late,
/// blocks asked about, kernel askings (spans), blocks in the spans between
/// those landed in, microseconds on the caller's thread (from the last job's
/// end to the last note), and on all threads.
static LATE: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// [`ask_late`]: what a landing's jobs wrote through the title's address,
/// noted by [`Late::finish`] once they are all done.
#[derive(Default)]
pub(crate) struct Late(Mutex<Vec<(usize, usize, *const crate::shadow::Shadow)>>);

// SAFETY: the pointers are copies the landing's caller holds until `finish`
// is done with them, and `Shadow` is used from any thread.
unsafe impl Send for Late {}
unsafe impl Sync for Late {}

impl Late {
    /// A collector if [`ask_late`] is on.
    pub(crate) fn new() -> Option<Late> {
        ask_late().then(Late::default)
    }

    /// Once every job of the landing is done (their bytes in), and while
    /// the caller still holds every copy they landed through: each block is
    /// asked about and noted as [`Notes::flush_direct`] notes it. Not from
    /// a job of the landing's threads (it hands them work).
    pub(crate) fn finish(self) {
        let mut direct = self.0.into_inner().unwrap_or_else(|e| e.into_inner());
        if direct.is_empty() {
            return;
        }
        let noting = std::time::Instant::now();
        LATE[0].fetch_add(1, Ordering::Relaxed);
        TITLE[0].fetch_add(direct.len() as u64, Ordering::Relaxed);
        TITLE[1].fetch_add(direct.iter().map(|d| d.1 as u64).sum(), Ordering::Relaxed);
        // (All pieces of a block are of one job: a stable sort keeps them
        // as the job had them.)
        direct.sort_by_key(|d| d.0);
        // The blocks to be asked about, with their copies, as
        // `flush_direct` picks them.
        let mut blocks: Vec<usize> = Vec::new();
        // (By address: the jobs below are handed them.)
        let mut copies: Vec<Vec<usize>> = Vec::new();
        for group in direct.chunk_by(|a, b| a.0 == b.0) {
            if group.iter().any(|d| d.2.is_null()) {
                continue;
            }
            let several = group.iter().any(|d| d.2 != group[0].2);
            if several {
                SHARED[0].fetch_add(1, Ordering::Relaxed);
                if !taken_shared() {
                    continue;
                }
            }
            TITLE[2].fetch_add(1, Ordering::Relaxed);
            let mut of: Vec<usize> = group.iter().map(|d| d.2 as usize).collect();
            of.sort_unstable();
            of.dedup();
            blocks.push(group[0].0);
            copies.push(of);
        }
        let spans = crate::watch::land_spans(&blocks, ask_gap());
        LATE[1].fetch_add(blocks.len() as u64, Ordering::Relaxed);
        LATE[2].fetch_add(spans.len() as u64, Ordering::Relaxed);
        LATE[3].fetch_add(spans.iter().map(|s| (blocks[s.end - 1] + 1 - blocks[s.start] - s.len()) as u64).sum(), Ordering::Relaxed);
        let all = AtomicU64::new(0);
        each(spans.len(), &|s| {
            let working = std::time::Instant::now();
            let _landing = crate::host::clock::Landing::begin();
            let span = spans[s].clone();
            let nows = crate::watch::landed_title_span(&blocks[span.clone()]);
            for ((&block, of), now) in blocks[span.clone()].iter().zip(&copies[span]).zip(nows) {
                let Some(now) = now else {
                    TITLE[5].fetch_add(1, Ordering::Relaxed);
                    continue;
                };
                let several = of.len() > 1;
                for &copy in of {
                    // SAFETY: the caller holds the landing's copies until
                    // this is done.
                    let copy = unsafe { &*(copy as *const crate::shadow::Shadow) };
                    let held = copy.landed_title(block, now);
                    TITLE[if held { 3 } else { 4 }].fetch_add(1, Ordering::Relaxed);
                    if several {
                        SHARED[1].fetch_add(1, Ordering::Relaxed);
                        SHARED[2].fetch_add(u64::from(held), Ordering::Relaxed);
                    }
                }
            }
            all.fetch_add(working.elapsed().as_micros() as u64, Ordering::Relaxed);
        });
        let all = all.into_inner();
        LATE[4].fetch_add(noting.elapsed().as_micros() as u64, Ordering::Relaxed);
        LATE[5].fetch_add(all, Ordering::Relaxed);
        TITLE[6].fetch_add(all, Ordering::Relaxed);
        count(stat::NOTES, all);
    }
}

// SAFETY: the pointers are used by the job that has the notes, in `flush`.
unsafe impl Send for Notes {}

/// Whether a copy a landing went through is noted as up to date with it
/// (`VICTORY_LAND_TAKEN=0`: it is not, and the next refresh copies the 64
/// KiB again and sends them up to the card, as before).
///
/// What a landing puts into title memory the copy holds already: the card
/// wrote it there, and a copy in the card's memory was given it on the CPU's
/// side by the same merge. But the block counted as written, for that copy
/// as for every other one, so the next refresh copied the whole block, sent
/// it up and had the card hash it again: some 900 blocks a frame landed
/// beside the guards, of the 103 MB a frame that went up (run record-1).
///
/// Why it may be left out ([`crate::shadow::Shadow::landed`]): the copy held
/// title memory's bytes of the block before the landing, if it had taken it
/// after the block's last noted write and no write was to be noted (the
/// block's bit, `crate::watch::block_published`), and the landing put the
/// same bytes into both. Only where one copy alone landed in the block.
fn taken() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAND_TAKEN").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line: blocks landed in beside the guards, and
/// those of them the copy was noted as up to date with.
static TAKEN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether a copy a landing went through the title's own address with is
/// noted as up to date with it, as [`taken`] does beside the guards
/// (`VICTORY_LAND_TAKEN_TITLE=1`; off by default, to be measured).
///
/// Memory the kernel watches (not the title's views, which go beside the
/// guards) is written through the title's address: some 550 pieces a frame.
/// The kernel takes our write for any other, so the next asking found the
/// pages written, and every refresh of a copy that holds them looked at them
/// again (with `VICTORY_LAND_ECHO`, 4 KiB at a time): ~100 MB a frame, ~200
/// with `VICTORY_TAKE_BLOCKS`, nearly all of it held already.
///
/// With the switch, once a job's pieces are in, the kernel is asked about
/// each such block and what it found noted at once, with a number of its own
/// ([`crate::watch::landed_title`]). The kernel cannot tell our write from
/// one of the title's that came before the note, so the copy is noted as up
/// to date with the block only if title memory and its CPU side are the same
/// in every 4 KiB written since it last took the block
/// ([`crate::shadow::holds_after_landing`]): done once here, on the landing's
/// threads, instead of by each refresh. Whatever the title writes after the
/// note has a higher number and is taken by the next refresh as before. Only
/// where one copy alone landed in the block.
fn taken_title() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_LAND_TAKEN_TITLE"))
}

/// Whether a block landed in through the title's own address by pieces of
/// several copies is noted for each of them as [`taken_title`] notes a block
/// of one copy (`VICTORY_LAND_TAKEN_SHARED=1`; off by default, to be
/// measured). Without it such a block is left to every copy's next refresh.
///
/// Why it may be: the kernel is asked about the block once, after all its
/// pieces are in (all pieces of a block are in one job, [`jobs`]), and each
/// copy is noted only if it passes the same check of its own bytes
/// ([`crate::shadow::holds_after_landing`]): every 4 KiB written since that
/// copy last took the block, whoever wrote it (another copy's landing too),
/// is the same in title memory and in that copy's CPU side. A copy that
/// does not hold another copy's bytes there is not noted, and its next
/// refresh takes the block as before.
fn taken_shared() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_LAND_TAKEN_SHARED"))
}

/// Since the last frame-rate line, for [`taken_shared`]: blocks landed in
/// through several copies, the copies asked about in them, and those noted
/// as up to date.
static SHARED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Whether what the merges of the other ways of landing put into title
/// memory through its own address is noted as [`taken_title`] notes a
/// piece (`VICTORY_LAND_TAKEN_MERGE=1`; off by default): the merge of a
/// submission's fetched pieces on the submitting thread
/// (`crate::shadow::Shadow::card_merge`, the stages before the relay) and
/// the relay's merge piece by piece with `VICTORY_LAND=0`
/// (`crate::shadow::Shadow::card_merge_relay`). Without it the kernel takes
/// those writes for the title's, and the next refresh of the copy looks at
/// the pages again (a round trip: written on the card, landed, sent back).
/// The same check of the copy's bytes decides ([`note_merged`]).
pub(crate) fn taken_merge() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_LAND_TAKEN_MERGE"))
}

/// Since the last frame-rate line, for [`taken_merge`]: blocks asked about,
/// those the copy was noted as up to date with, those it was not, and those
/// not in memory the kernel watches.
static MERGED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`taken_merge`]: a merge put bytes of `copy` into title memory
/// `[title, title + len)` through the title's own address, and they are in.
/// Each 64 KiB block of it is asked about at once and the copy noted as up to
/// date with it if it holds title memory's bytes there
/// ([`crate::shadow::Shadow::landed_title`]); the caller holds no lock of
/// the copy's.
pub(crate) fn note_merged(copy: &crate::shadow::Shadow, title: usize, len: usize) {
    if !taken_merge() || len == 0 {
        return;
    }
    let noting = std::time::Instant::now();
    let _landing = crate::host::clock::Landing::begin();
    let blocks: Vec<usize> = (title / BLOCK..=(title + len - 1) / BLOCK).collect();
    // (`VICTORY_LAND_ASK_RUNS`: the blocks, neighbours all, in one asking.)
    let mut asked = crate::watch::land_ask_runs().then(|| crate::watch::landed_title_runs(&blocks).into_iter());
    for block in blocks {
        MERGED[0].fetch_add(1, Ordering::Relaxed);
        let now = match &mut asked {
            Some(asked) => asked.next().flatten(),
            None => crate::watch::landed_title(block),
        };
        let Some(now) = now else {
            MERGED[3].fetch_add(1, Ordering::Relaxed);
            continue;
        };
        MERGED[if copy.landed_title(block, now) { 1 } else { 2 }].fetch_add(1, Ordering::Relaxed);
    }
    spent(stat::NOTES, noting);
}

/// Since the last frame-rate line, for [`taken_title`]: pieces put through
/// the title's address with a new byte, and their bytes; blocks of them
/// asked about, those the copy was noted as up to date with, those it was
/// not (a 4 KiB differs, or it never took the block), and those not in memory
/// the kernel watches; microseconds.
static TITLE: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

impl Notes {
    /// Notes made with `late` ([`ask_late`]; `None`: as before) leave what
    /// the job put through the title's own address to [`Late::finish`]. The
    /// caller keeps `late` until this job's [`Notes::flush`] is done.
    pub(crate) fn with_late(late: Option<&Late>) -> Notes {
        Notes { late: late.map(std::ptr::NonNull::from), ..Notes::default() }
    }

    /// At the end of a job: what it wrote beside the guards is noted.
    pub(crate) fn flush(&mut self) {
        if !self.direct.is_empty() {
            match self.late {
                // SAFETY: `Notes::late`'s caller keeps it until the job is done.
                Some(late) => unsafe { late.as_ref() }.0.lock().unwrap_or_else(|e| e.into_inner()).append(&mut self.direct),
                None => self.flush_direct(),
            }
        }
        if self.pages.is_empty() {
            return;
        }
        let noting = std::time::Instant::now();
        let (now, blocks) = crate::watch::landed_beside(&self.pages, &self.spans);
        TAKEN[0].fetch_add(blocks.len() as u64, Ordering::Relaxed);
        if taken() {
            for (block, before) in blocks {
                let mut through = self.landed.iter().filter(|l| l.0 == block).map(|l| l.1);
                let Some(copy) = through.next() else {
                    continue;
                };
                if !copy.is_null() && through.all(|other| other == copy) {
                    // SAFETY: the job holds its copies until this is done.
                    let copy = unsafe { &*copy };
                    TAKEN[1].fetch_add(u64::from(copy.landed(block, before, now)), Ordering::Relaxed);
                }
            }
        }
        self.pages.clear();
        self.spans.clear();
        self.landed.clear();
        spent(stat::NOTES, noting);
    }

    /// [`taken_title`]: the blocks the job wrote through the title's own
    /// address, once their bytes are in.
    fn flush_direct(&mut self) {
        let noting = std::time::Instant::now();
        let _landing = crate::host::clock::Landing::begin();
        let mut direct = std::mem::take(&mut self.direct);
        TITLE[0].fetch_add(direct.len() as u64, Ordering::Relaxed);
        TITLE[1].fetch_add(direct.iter().map(|d| d.1 as u64).sum(), Ordering::Relaxed);
        // (In block order already, but for pieces of several copies.)
        direct.sort_by_key(|d| d.0);
        // `VICTORY_LAND_ASK_RUNS`: the blocks to be asked about, as below,
        // asked first, neighbours together; then each noted as below.
        // (`VICTORY_LAND_ASK_COMBINE`: with other landing threads' blocks.)
        let mut asked: Option<std::collections::HashMap<usize, Option<u64>>> = crate::watch::land_ask_batched().then(|| {
            let blocks: Vec<usize> = direct
                .chunk_by(|a, b| a.0 == b.0)
                .filter(|group| !group.iter().any(|d| d.2.is_null()) && (taken_shared() || !group.iter().any(|d| d.2 != group[0].2)))
                .map(|group| group[0].0)
                .collect();
            let nows = crate::watch::landed_title_batch(&blocks);
            blocks.into_iter().zip(nows).collect()
        });
        let mut copies: Vec<*const crate::shadow::Shadow> = Vec::new();
        for group in direct.chunk_by(|a, b| a.0 == b.0) {
            let copy = group[0].2;
            // (A piece not to be noted: none of the block's copies is.)
            if group.iter().any(|d| d.2.is_null()) {
                continue;
            }
            let several = group.iter().any(|d| d.2 != copy);
            if several {
                SHARED[0].fetch_add(1, Ordering::Relaxed);
                if !taken_shared() {
                    continue;
                }
            }
            let block = group[0].0;
            TITLE[2].fetch_add(1, Ordering::Relaxed);
            let now = match &mut asked {
                Some(asked) => asked.remove(&block).flatten(),
                None => crate::watch::landed_title(block),
            };
            let Some(now) = now else {
                TITLE[5].fetch_add(1, Ordering::Relaxed);
                continue;
            };
            copies.clear();
            copies.extend(group.iter().map(|d| d.2));
            copies.sort_unstable();
            copies.dedup();
            for &copy in &copies {
                // SAFETY: the job holds its copies until this is done.
                let copy = unsafe { &*copy };
                let held = copy.landed_title(block, now);
                TITLE[if held { 3 } else { 4 }].fetch_add(1, Ordering::Relaxed);
                if several {
                    SHARED[1].fetch_add(1, Ordering::Relaxed);
                    SHARED[2].fetch_add(u64::from(held), Ordering::Relaxed);
                }
            }
        }
        TITLE[6].fetch_add(noting.elapsed().as_micros() as u64, Ordering::Relaxed);
        spent(stat::NOTES, noting);
    }
}

/// Lands one piece: `parts` (offsets from and to) of the bytes at `now`,
/// which the card wrote, go into title memory from `title` on and into
/// `held` ([`crate::safecopy::merge`] says how, and what `take` is). The
/// piece lies in one 64 KiB block of title memory. Returns the bytes put.
///
/// # Safety
/// `now` and `held` are ours from 0 to the last part's end, and nothing but
/// the card writes `now` there, nothing but this call `held`.
pub(crate) unsafe fn piece(
    title: usize,
    now: *const u8,
    held: *mut u8,
    parts: &[(usize, usize)],
    take: bool,
    notes: &mut Notes,
    copy: *const crate::shadow::Shadow,
) -> u64 {
    // SAFETY: the caller's.
    unsafe { piece_at(title, now, held, parts, take, notes, beside_on(), copy) }
}

/// [`piece`], and whether a view of ours is looked for.
///
/// # Safety
/// [`piece`]'s.
#[allow(clippy::too_many_arguments)]
unsafe fn piece_at(
    title: usize,
    now: *const u8,
    held: *mut u8,
    parts: &[(usize, usize)],
    take: bool,
    notes: &mut Notes,
    beside: bool,
    copy: *const crate::shadow::Shadow,
) -> u64 {
    let Some(end) = parts.last().map(|p| p.1) else {
        return 0;
    };
    // From here until the piece is put the runtime changes no mapping: our
    // view's address stays where the title sees `title`. Not waited for: if
    // a change is under way, what the record of the views says now does
    // ([`anytime`]), or the title's own address.
    let reading = beside.then(crate::watch::title_memory_reading_now).flatten();
    let beside = if reading.is_some() || beside && anytime() { crate::inplace::beside(title, end) } else { None };
    count(stat::PIECES, 1);
    count(if beside.is_some() { stat::BESIDE } else { stat::DIRECT }, 1);
    // The pages that differ, before any is written: none, and the guard
    // stays; else it is opened once for the piece.
    let mut differing = [true; BLOCK / PAGE + 1];
    let base = title / PAGE;
    if beside.is_none() {
        drop(reading);
        differing.fill(false);
        for_pages(title, parts, |from, n| {
            // SAFETY: the caller's.
            if unsafe { crate::safecopy::differ(now.add(from), held.add(from), n) } {
                differing[(title + from) / PAGE - base] = true;
            }
        });
        let Some(first) = differing.iter().position(|&d| d) else {
            for_pages(title, parts, |_, _| count(stat::PAGES, 1));
            return 0;
        };
        let last = differing.iter().rposition(|&d| d).unwrap_or(first);
        let (from, to) = (((base + first) * PAGE).max(title), ((base + last + 1) * PAGE).min(title + end));
        let opening = std::time::Instant::now();
        crate::watch::landing(from, to - from);
        spent(stat::NOTES, opening);
    }
    let into = beside.unwrap_or(title);
    // What is final there ends first, landing told or not (`crate::finals`).
    crate::finals::written(title, end);
    // (For `VICTORY_BESIDE_PARTS=check`: written beside the guards.)
    let writing = beside.and_then(|at| crate::watch::writing_beside(at, end));
    let since = crate::watch::changes();
    let (mut pages, mut new_pages, mut blocks, mut dwords, mut missing) = (0, 0u64, 0, 0, 0);
    let mut span: Option<(usize, usize)> = None;
    let mut direct_span: Option<(usize, usize)> = None;
    for_pages(title, parts, |from, n| {
        pages += 1;
        if !differing[(title + from) / PAGE - base] {
            return;
        }
        // SAFETY: the caller's; title memory, by an address that shows it
        // (`beside`) or the title's own.
        let merge = |take| unsafe { crate::safecopy::merge(into.wrapping_add(from) as *mut u8, now.add(from), held.add(from), n, take) };
        let mut done = merge(take && beside.is_some());
        if !done.there && beside.is_none() {
            // Away only while the runtime changes a mapping beside it: the
            // rest of it when that is done. What is still not there then is
            // taken as the caller says.
            let mut put = done.dwords;
            let again = crate::watch::again_after_change(since, || {
                done = merge(false);
                put += done.dwords;
                done.there
            });
            if !again && take {
                done = merge(true);
                put += done.dwords;
            }
            done.dwords = put;
            // (What was new to the first try was new.)
            done.new = done.new.max(1);
        }
        blocks += done.new;
        dwords += done.dwords;
        missing += u64::from(!done.there);
        if done.new > 0 {
            new_pages += 1;
            if beside.is_some() {
                let page = (title + from) / PAGE;
                // (Two parts in one page.)
                if notes.pages.last() != Some(&page) {
                    notes.pages.push(page);
                }
                let s = span.get_or_insert((title + from, title + from + n));
                s.1 = title + from + n;
            } else {
                let s = direct_span.get_or_insert((title + from, title + from + n));
                s.1 = title + from + n;
            }
        }
    });
    drop(writing);
    // The arena uploaded on write: the bytes put at the title's own address
    // are in (`crate::arena`; from SandBar-developer/VIctory-SandBar ba56603ec8).
    if let Some((from, to)) = direct_span {
        crate::arena::wrote(from, to - from);
    }
    if let Some((from, to)) = direct_span.filter(|_| taken_title()) {
        // (A piece of which some was not there: another way in, not noted.)
        let through = if missing == 0 { copy } else { std::ptr::null() };
        notes.direct.push((title / BLOCK, to - from, through));
    }
    if let Some((from, to)) = span {
        notes.spans.push((from, to - from));
        // Not through a copy that is not to be noted, if that is asked: the
        // block then has two.
        let through = if missing == 0 { copy } else { std::ptr::null() };
        notes.landed.push((title / BLOCK, through));
    }
    notes.new_blocks += blocks;
    count(stat::NEW_PIECES, u64::from(new_pages > 0));
    count(stat::PAGES, pages);
    count(stat::NEW_PAGES, new_pages);
    count(stat::NEW_BLOCKS, blocks);
    count(stat::DWORDS, dwords);
    count(stat::MISSING, missing);
    crate::shadow::PUT[0].fetch_add(u64::from(dwords > 0), Ordering::Relaxed);
    crate::shadow::PUT[2].fetch_add(dwords * 4, Ordering::Relaxed);
    crate::wc::landed(title, dwords * 4);
    dwords * 4
}

/// `parts` of a piece that begins at `title`, cut where 4 KiB pages of title
/// memory end: offset and bytes.
fn for_pages(title: usize, parts: &[(usize, usize)], mut f: impl FnMut(usize, usize)) {
    for &(from, to) in parts {
        let mut at = from;
        while at < to {
            let n = (PAGE - (title + at) % PAGE).min(to - at);
            f(at, n);
            at += n;
        }
    }
}

#[cfg(test)]
mod tests;
