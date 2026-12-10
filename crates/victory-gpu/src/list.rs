//! Command allocators and command lists.
//!
//! The title's inlined code writes packets into a list only while its put
//! pointer is below a limit, and calls the list's method otherwise. Our
//! lists keep the pointer and every limit at zero, so every command reaches
//! the table as a call.
//!
//! Each list records onto a host command list as its methods are called
//! (decision 0007); draw state lives in `crate::draw`. Methods not
//! written yet log once with their caller, so a run lists what to do next.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::mem::offset_of;

use crate::object::{
    self, ALLOCATOR, E_INVALIDARG, HRESULT, Iid, LIST, Object, S_OK, Table, This, guid,
};
use crate::queue::Written;
use crate::resource::PAGEABLE_IIDS;

#[cfg(windows)]
pub(crate) mod thin;
#[cfg(windows)]
#[path = "list/barrier_fast.rs"]
mod barrier_fast;
#[cfg(windows)]
pub(crate) use barrier_fast::line as barrier_fast_line;
mod spare;

const ALLOCATOR_IIDS: [Iid; 4] = [
    guid(
        0x6102dee4,
        0xaf59,
        0x4b09,
        [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// The list interfaces up to `ID3D12GraphicsCommandList6` (the table has
/// all their slots): those whose ids are the same as on PC, the console's
/// own List5 and List6 (the title asks for List6), then the
/// device child's.
const LIST_IIDS: [Iid; 10] = [
    guid(
        0x7116d91c,
        0xe7e4,
        0x47ce,
        [0xb8, 0xc6, 0xec, 0x81, 0x68, 0xf4, 0x37, 0xe5],
    ),
    guid(
        0x5b160d0f,
        0xac1b,
        0x4185,
        [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    ),
    guid(
        0x553103fb,
        0x1fe7,
        0x4557,
        [0xbb, 0x38, 0x94, 0x6d, 0x7d, 0x0e, 0x7c, 0xa7],
    ),
    guid(
        0x38c3e585,
        0xff17,
        0x412c,
        [0x91, 0x50, 0x4f, 0xc6, 0xf9, 0xd7, 0x2a, 0x28],
    ),
    guid(
        0x6fda83a7,
        0xb84c,
        0x4e38,
        [0x9a, 0xc8, 0xc7, 0xbd, 0x22, 0x01, 0x6b, 0x3d],
    ),
    guid(
        0x8754318e,
        0xd3a9,
        0x4541,
        [0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48, 0x74],
    ),
    guid(
        0x55050859,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    guid(
        0xc3827890,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Allocator {
    object: Object,
    kind: u32,
}

/// The layout the title's inlined code reads.
#[repr(C)]
struct List {
    object: Object,
    kind: u32,
    /// The put pointer, then the plain, draw, API and unbiased API limits:
    /// all zero, so every inline check fails.
    put: [u64; 5],
    reserved: [u32; 64],
    /// State the inline code keeps for building packets; unused by us.
    graphics_root_headers: [u32; 128],
    compute_root_headers: [u32; 128],
    pipeline_shadow: [u32; 8],
    /// Newer titles' lists are larger: the title's state flush
    /// (title+0x32786) copies a pipeline's 32 bytes to +0x544..+0x564 and
    /// tests +0x548, so its layout runs past 0x560. Its size is unknown;
    /// this keeps our fields clear of whatever the title writes there.
    newer: [u32; 256],
    /// Ours, after the console layout: memory handed out by
    /// [`allocate_upload`], kept until the list is reset; the host list the
    /// calls record into (decision 0007), and the draw state the title set.
    uploads: std::sync::Mutex<Vec<Upload>>,
    #[cfg(windows)]
    host: Option<crate::host::HostList>,
    #[cfg(windows)]
    state: std::sync::Mutex<crate::draw::State>,
    /// The parts of the recording before `host`, in order, each closed: the
    /// list is cut at its waits for memory values ([`cut`]).
    #[cfg(windows)]
    earlier: Vec<Part>,
    /// The waits recorded before the first work of `host`: the queue stands
    /// at them before it runs `host`.
    #[cfg(windows)]
    gate: Vec<ValueWait>,
    /// With `VICTORY_THIN=1`, of a list the title has: what it wrote down
    /// ([`thin`]; then there is no `host`).
    #[cfg(windows)]
    thin: thin::Front,
}

/// One part of a title list cut at its waits: the waits the queue stands
/// at, then the host list that runs once they are met.
#[cfg(windows)]
struct Part {
    waits: Vec<ValueWait>,
    host: crate::host::HostList,
}
const _: () = assert!(offset_of!(List, put) == 0x18);
const _: () = assert!(offset_of!(List, pipeline_shadow) + 32 == 0x560);

/// Runs `f` with the host list and draw state of a title list, if there
/// is a host GPU.
#[cfg(windows)]
pub(crate) fn with_state(this: This, f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State)) {
    let Some(list) = host_list(this) else { return };
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: the title passes one of our lists.
    let state = unsafe { &(*this.cast::<List>()).state };
    #[cfg(windows)]
    barrier_fast::state_lock(); // `VICTORY_BARRIER_FAST=count`, off by default
    f(list, &mut state.lock().unwrap_or_else(|e| e.into_inner()));
    #[cfg(feature = "diagnostics")]
    crate::copystat::recorded(started);
}

/// Work of ours at a place in a title list (the host's own ray-tracing
/// structures built where the title builds the console's, `crate::dxr`): it
/// is given the host list there and says whether it recorded into it; if it
/// did, what the title set is set again before the title's next draw or
/// dispatch.
#[cfg(windows)]
pub(crate) type External = Box<dyn FnOnce(&crate::host::HostList) -> bool + Send>;

/// Runs `work` at this place of title list `this`: now, or, with
/// `VICTORY_THIN=1`, when the list's calls are translated (in their order).
/// False if the list records nowhere.
#[cfg(windows)]
pub(crate) fn external(this: This, work: External) -> bool {
    if this.is_null() {
        return false;
    }
    let work = match thin::put_external(this, work) {
        Ok(()) => return true,
        Err(work) => work,
    };
    if host_list(this).is_none() {
        return false;
    }
    run_external(this, work);
    true
}

/// [`external`]'s work on the list that records `this`'s calls.
#[cfg(windows)]
fn run_external(this: This, work: External) {
    with_state(this, |host, state| {
        // (What it builds is read by what this recording records after it.)
        let mark = state.structures_mark();
        if crate::dxr::in_recording(mark, || work(host)) {
            state.replay(host);
            // (What it wrote is waited for by the title's next wait, which
            // `VICTORY_SCOPED_WAITS` scopes by what wrote; in every phase of
            // `VICTORY_AB` when it is named there.)
            if crate::title_waits::tracked() {
                state.external_wrote();
            }
        }
    });
}

/// The submission of `lists` has run: each gives its descriptor tables'
/// slots back ([`crate::draw::State::tables_done`]). A list cut at waits
/// keeps them: its state goes with its last part.
#[cfg(windows)]
pub(crate) fn tables_done(lists: &[This]) {
    // From bymsec/victory-rx580 ed4af0b, from ITzNomadic/VIctory ce8f46eb
    // (GPL-3): with `VICTORY_BATCH_FREE=1`, the slots of all the lists given
    // back at once.
    if crate::descriptor::batch_free() {
        let mut released = Vec::new();
        for &this in lists {
            if this.is_null() {
                continue;
            }
            // SAFETY: the title passes our lists.
            let list = unsafe { &*this.cast::<List>() };
            if list.earlier.is_empty() {
                list.state.lock().unwrap_or_else(|e| e.into_inner()).drain_tables(&mut released);
            }
        }
        crate::descriptor::release_dynamic_batch(&released);
        return;
    }
    for &this in lists {
        if this.is_null() {
            continue;
        }
        // SAFETY: the title passes our lists.
        let list = unsafe { &*this.cast::<List>() };
        if list.earlier.is_empty() {
            list.state.lock().unwrap_or_else(|e| e.into_inner()).tables_done();
        }
    }
}

/// The host list behind a title list, if there is a host GPU.
#[cfg(windows)]
pub(crate) fn host_list<'a>(this: This) -> Option<&'a crate::host::HostList> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our lists.
    unsafe { (*this.cast::<List>()).host.as_ref() }
}

/// The host side of a submitted list, taken from it: a queue that waits
/// for a fence runs it later, and the title may reset the list meanwhile.
/// With it go the upload memory and the dynamic descriptor slots its
/// commands name, kept until it has run.
#[cfg(windows)]
pub(crate) struct Detached {
    host: crate::host::HostList,
    _uploads: Vec<Upload>,
    _state: crate::draw::State,
    /// Of a submission whose every list recorded nothing but syncs
    /// (`VICTORY_FLUSH_SUBMIT_SKIP`, `crate::queue::behind`).
    syncs_only: bool,
}

#[cfg(windows)]
impl Detached {
    pub(crate) fn host(&self) -> &crate::host::HostList {
        &self.host
    }

    /// Of a submission whose every list recorded nothing but syncs
    /// (`VICTORY_FLUSH_SUBMIT_SKIP`): told by the line that unfolds it.
    pub(crate) fn syncs_only(&self) -> bool {
        self.syncs_only
    }

    /// [`Self::syncs_only`] from here on.
    pub(crate) fn set_syncs_only(&mut self) {
        self.syncs_only = true;
    }

    /// Releases this list's dynamic descriptor slots once its GPU submission
    /// has completed, without waiting for the full `bury_lag` (64 submissions)
    /// allocator delay: preventing dynamic slot exhaustion at ~10k draws/frame.
    pub(crate) fn release_tables(&mut self) {
        self._state.tables_done();
    }

    /// [`Self::release_tables`], the slots moved into `out` for a landing
    /// to give back those of all its lists at once (`VICTORY_BATCH_FREE=1`).
    // From bymsec/victory-rx580 ed4af0b, from ITzNomadic/VIctory ce8f46eb (GPL-3)
    pub(crate) fn drain_tables(&mut self, out: &mut Vec<(usize, u64, u32, u32)>) {
        self._state.drain_tables(out);
    }

    /// Gives the list's scratch chunks to the next lists once its submission
    /// has landed (`crate::host::HostList::release_scratch`), like
    /// [`Self::release_tables`].
    // From trustno1-coder/VIctory-NVIDIA 1b4b6cd4e
    pub(crate) fn release_scratch(&self) {
        self.host.release_scratch();
    }
}

/// A host list that has run and waits to be used again, the bytes of
/// upload memory it keeps, and when it was put there ([`trim_idle`]).
// From trustno1-coder/VIctory-NVIDIA 1b4b6cd4e (the time: skornuta/victory-memory-stack 57fb136)
#[cfg(windows)]
struct Idle(crate::host::HostList, u64, u64);

// SAFETY: D3D12 objects are free-threaded, and an idle list is touched by
// nobody until it is taken out again.
#[cfg(windows)]
unsafe impl Send for Idle {}

/// Host lists that have run, reset and ready to record: the host side of
/// a list a queue held, or of a part of a list cut at a wait, is taken
/// from the title's list at its submission, and the title's list needs
/// another. Each was made new and thrown away after its run: a hundred a
/// frame in gameplay, each two command allocators and two lists, and for
/// four in ten a budget and an argument buffer (run 61: "104 host lists
/// made 21.2 ms" a frame, and the graphics kernel's time to free them).
#[cfg(windows)]
static IDLE: std::sync::Mutex<(Vec<Idle>, u64)> = std::sync::Mutex::new((Vec::new(), 0));

/// The most host lists kept idle (128 were too few: flights land several at
/// a time, so lists were thrown away and others made in the same frame, with
/// their preludes and buffers, 12 % of the submitting thread in the opening,
/// profile cpu-1), and the most upload memory they may keep
/// between them (a list keeps scratch chunks over a reset only while lists
/// do not share them, `VICTORY_SCRATCH_POOL=0`).
/// With [`crate::host::allocator_cap`] `n`: `n` lists and 512 KiB each
/// (Coldtrain/VIctory-RDNA2-Relay2 7ccc94f: 256 and 128 MiB).
// From voidopcode/vilocity 4ea5b295a
#[cfg(windows)]
fn idle_most(cap: Option<usize>) -> (usize, u64) {
    let (count, bytes) = cap.map_or((512, 256 << 20), |n| (n, n as u64 * (512 << 10)));
    (idle_count_set().unwrap_or(count), bytes)
}

/// The count `VICTORY_LIST_IDLE_MOST=<n>` sets for [`idle_most`] in place of
/// its own (the bytes stay). Each idle list keeps its two command allocators
/// at the largest size they recorded (a D3D12 allocator never shrinks on a
/// reset), a few MB each: fewer saves memory, too few makes lists again every
/// frame (128 barely changed the lists alive in bymsec's simo33).
// From bymsec/victory-rx580 9061cbc.
#[cfg(windows)]
fn idle_count_set() -> Option<usize> {
    static SET: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *SET.get_or_init(|| idle_count_of(std::env::var("VICTORY_LIST_IDLE_MOST").ok().as_deref()))
}

/// [`idle_count_set`] of a setting: a whole number, anything else none.
#[cfg(windows)]
fn idle_count_of(set: Option<&str>) -> Option<usize> {
    set.and_then(|v| v.trim().parse().ok())
}

#[cfg(all(test, windows))]
#[test]
fn idle_lists_are_bounded_by_the_cap() {
    assert_eq!(idle_most(None), (512, 256 << 20));
    assert_eq!(idle_most(Some(256)), (256, 128 << 20));
    assert_eq!(idle_most(Some(1)), (1, 512 << 10));
}

#[cfg(all(test, windows))]
#[test]
fn idle_list_count_setting_parses() {
    assert_eq!(idle_count_of(None), None);
    assert_eq!(idle_count_of(Some(" 128 ")), Some(128));
    assert_eq!(idle_count_of(Some("lots")), None);
}

// Idle-list trim: memory stack by skornuta (skornuta/victory-memory-stack 57fb136, GPL-3.0),
// by way of trustno1-coder/VIctory-NVIDIA 1b4b6cd4e.

/// Idle lists retired by [`trim_idle`] since the start.
#[cfg(windows)]
pub(crate) static TRIMMED_LISTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many of the first of `pushed_at` (oldest first) have been there for
/// `max_age` or more at `now`.
#[cfg(windows)]
fn stale(pushed_at: impl Iterator<Item = u64>, now: u64, max_age: u64) -> usize {
    pushed_at.take_while(|&t| now.saturating_sub(t) >= max_age).count()
}

/// Under memory pressure only (`crate::residency::pressured`, from the
/// sweep; `VICTORY_IDLE_RECLAIM=0`: never): idle lists nobody took for 2 s
/// are let go with their command allocators, past a warm reserve of 16. The
/// pool is last in, first out, so the oldest entries are the surplus of a
/// spike. Every idle list was reset after its last submission ran; they go
/// through `crate::host::retire`, as the lists `recycle_landed` does not keep
/// (`VICTORY_LISTS_BACK_EARLY`), outside the pool's lock.
// From trustno1-coder/VIctory-NVIDIA 1b4b6cd4e
#[cfg(windows)]
pub(crate) fn trim_idle(now: u64) {
    const REST_MS: u64 = 2_000;
    trim_idle_after(now, REST_MS);
}

/// [`trim_idle`] whatever the time the idle lists rested, past the same warm
/// reserve; how many went. For the shared segment nearly full
/// (`VICTORY_SEGMENT_TIGHT`, `crate::host::segment_tight`).
#[cfg(windows)]
pub(crate) fn trim_idle_now() -> usize {
    trim_idle_after(0, 0)
}

/// [`trim_idle`] of the lists that rested `rest_ms` or more at `now`; how
/// many went.
#[cfg(windows)]
fn trim_idle_after(now: u64, rest_ms: u64) -> usize {
    const WARM: usize = 16;
    let retired: Vec<Idle> = {
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        let n = stale(idle.0.iter().map(|entry| entry.2), now, rest_ms).min(idle.0.len().saturating_sub(WARM));
        let retired: Vec<Idle> = idle.0.drain(..n).collect();
        idle.1 -= retired.iter().map(|entry| entry.1).sum::<u64>();
        retired
    };
    let n = retired.len();
    if n == 0 {
        return 0;
    }
    TRIMMED_LISTS.fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
    for Idle(list, _, _) in retired {
        crate::host::retire(list);
    }
    n
}

/// After how many seconds an idle list nobody took goes, with its command
/// allocators: `VICTORY_LIST_POOL_IDLE_S=<seconds>`, or with
/// `VICTORY_ALLOCATOR_TRIM` its time (`crate::host::allocator_trim`);
/// neither: never, as before (but for [`trim_idle`] under pressure). The pool
/// is last in, first out, so the oldest entries are the surplus of a spike.
// From trustno1-coder/VIctory-NVIDIA 64d4931b3
#[cfg(windows)]
fn idle_trim() -> Option<u64> {
    static S: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        std::env::var("VICTORY_LIST_POOL_IDLE_S")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|&s| s > 0)
            .or_else(crate::host::allocator_trim)
    })
}

/// With [`idle_trim`], after a list was put in the pool at `now`: the lists
/// the frames did not need for that long go, through `crate::host::retire`,
/// outside the pool's lock. Their submissions have run, as every idle list's.
// From trustno1-coder/VIctory-NVIDIA 64d4931b3
#[cfg(windows)]
fn trim_aged(now: u64) {
    let Some(secs) = idle_trim() else {
        return;
    };
    let gone: Vec<Idle> = {
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        let n = stale(idle.0.iter().map(|entry| entry.2), now, secs * 1000);
        let gone: Vec<Idle> = idle.0.drain(..n).collect();
        idle.1 -= gone.iter().map(|entry| entry.1).sum::<u64>();
        gone
    };
    if gone.is_empty() {
        return;
    }
    TRIMMED_LISTS.fetch_add(gone.len() as u64, std::sync::atomic::Ordering::Relaxed);
    for Idle(list, _, _) in gone {
        crate::host::retire(list);
    }
}

/// Host lists kept idle now, for the memory census.
#[cfg(windows)]
pub(crate) fn idle_lists() -> usize {
    IDLE.lock().unwrap_or_else(|e| e.into_inner()).0.len()
}

/// Whether host lists that have run are used again (on by default;
/// `VICTORY_LIST_POOL=0`: each is made new and thrown away, as before).
#[cfg(windows)]
fn pools() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIST_POOL").is_none_or(|v| v != "0"))
}

/// A host list open for recording: one that has run, as a title's list is
/// after its reset, or a new one.
#[cfg(windows)]
fn fresh_list() -> Option<crate::host::HostList> {
    let idle = {
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        let taken = idle.0.pop();
        if let Some(Idle(_, bytes, _)) = &taken {
            idle.1 -= bytes;
        }
        taken
    };
    match idle {
        Some(Idle(list, _, _)) => {
            // Parked without an allocator (`VICTORY_ALLOCATOR_POOL`): its
            // reset takes one.
            if list.parked() {
                list.reset();
            }
            Some(list)
        }
        None => crate::host::host().and_then(|h| h.new_list().ok()),
    }
}

/// What a submitted list holds in place of the host list taken from it
/// until its next reset: a new one, left open (or closed) for that reset;
/// with [`crate::host::allocator_cap`] none, and its reset takes one
/// ([`reset`]). `None`: no new one could be had.
// From voidopcode/vilocity 4ea5b295a (from Coldtrain/VIctory-RDNA2-Relay2 7ccc94f)
#[cfg(windows)]
fn kept_for_reset() -> Option<Option<crate::host::HostList>> {
    if crate::host::allocator_cap().is_some() {
        return Some(None);
    }
    let fresh = fresh_list()?;
    // A new host list is open; the title's next call on its list is a
    // reset, which finds it so (or wants it closed).
    fresh.leave_open();
    Some(Some(fresh))
}

/// The host sides of lists whose submission has run (submissions are
/// waited for; `ran` names the ones it ran, by their place in `lists`):
/// what they held is let go, as before, and the host lists are reset and
/// kept for [`fresh_list`].
#[cfg(windows)]
pub(crate) fn recycle(lists: Vec<Detached>, ran: &[usize]) {
    if !pools() {
        return;
    }
    let most = idle_most(crate::host::allocator_cap());
    for (i, Detached { host, _uploads, mut _state, .. }) in lists.into_iter().enumerate() {
        // The descriptor slots and the upload memory its commands named.
        // (`VICTORY_LIST_REUSE`: its collections serve another list.)
        spare::give(&mut _state);
        drop(_state);
        drop(_uploads);
        if !ran.contains(&i) {
            continue;
        }
        if IDLE.lock().unwrap_or_else(|e| e.into_inner()).0.len() >= most.0 {
            // Its submission has run: its prelude serves another list
            // (`VICTORY_PRELUDE_POOL`). (`VICTORY_MADE_AHEAD`: its budget
            // and batch buffers are kept.)
            host.give_prelude();
            crate::host::made_ahead::let_go_now(host);
            continue;
        }
        // As the title's reset does: what the list kept for its commands
        // goes, its allocators stay; with the allocator pool they go back
        // too and the list stays closed ([`fresh_list`] resets it).
        if !host.park() {
            host.reset();
        }
        let bytes = host.scratch_kept();
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        if idle.0.len() < most.0 && idle.1 + bytes <= most.1 {
            let now = crate::host::now_ms();
            idle.0.push(Idle(host, bytes, now));
            idle.1 += bytes;
            drop(idle);
            trim_aged(now);
        } else {
            drop(idle);
            crate::host::made_ahead::let_go_now(host);
        }
    }
}

/// [`recycle`] for lists sent ahead whose flight has landed
/// (`crate::host::land`, `VICTORY_LISTS_BACK_EARLY`): what their commands
/// named (descriptor slots, upload memory, the host textures, twins,
/// read-back buffers, scratch chunks and refreshes they held:
/// `HostList::take_held`) waits `crate::host::retire`'s lag, and the lists
/// go back to the pool at once.
///
/// Held in the line of landed flights for that lag instead, 64 flights of
/// lists (some 700 at the first world load) kept their allocators' command
/// memory, and lists for new recordings were made meanwhile: on an RX 6700
/// XT in a 32 GB PC the driver's 2 GB segment for that memory ran full and
/// the device was removed. A list that is not kept (not run, the pool full
/// or off) is retired whole: its own buffers (indirect budget and arguments)
/// were named by its commands too.
// From kyokyotosh/VIctory-6700XT f1733477d
#[cfg(windows)]
pub(crate) fn recycle_landed(lists: Vec<Detached>, ran: &[usize]) {
    let most = idle_most(crate::host::allocator_cap());
    for (i, Detached { host, _uploads, mut _state, .. }) in lists.into_iter().enumerate() {
        spare::give(&mut _state);
        crate::host::retire((_state, _uploads, host.take_held()));
        if !pools() || !ran.contains(&i) {
            crate::host::retire(host);
            continue;
        }
        if IDLE.lock().unwrap_or_else(|e| e.into_inner()).0.len() >= most.0 {
            // Its prelude serves another list (`VICTORY_PRELUDE_POOL`).
            // (`VICTORY_MADE_AHEAD`: its budget and batch buffers are kept
            // once the retirement's lag is over.)
            host.give_prelude();
            crate::host::made_ahead::let_go_retired(host);
            continue;
        }
        // (With the allocator pool: parked, as in [`recycle`].)
        if !host.park() {
            host.reset();
        }
        let bytes = host.scratch_kept();
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        if idle.0.len() < most.0 && idle.1 + bytes <= most.1 {
            let now = crate::host::now_ms();
            idle.0.push(Idle(host, bytes, now));
            idle.1 += bytes;
            drop(idle);
            trim_aged(now);
        } else {
            drop(idle);
            crate::host::made_ahead::let_go_retired(host);
        }
    }
}

/// A wait for a memory value recorded into list `this`, with waits cut
/// into lists (`crate::queue::cuts`). On the console the queue runs the
/// list up to the wait, stands there until the value is in memory, and
/// runs on; the list's bottom-of-pipe writes before the wait are done by
/// then, and other queues may be waiting for exactly those. So the
/// recording is cut here: the host list so far is closed and kept as a
/// part of its own ([`Part`]), the title's calls record into a new host
/// list from here on, and the wait stands before that one. A submission
/// then gives the queue the parts in order ([`detach_parts`]).
///
/// A wait before any work (the first call after a reset, or a wait right
/// after another) cuts nothing: it joins the waits before the current
/// host list.
/// shortcut: a bottom-of-pipe write is done when its part has run, not at
/// its place in the part: a queue waiting for it starts later than on the
/// console, never earlier, and nothing can wait for itself that way (a
/// part has no wait after its first work).
#[cfg(windows)]
fn cut(this: This, wait: ValueWait) {
    if this.is_null() {
        return;
    }
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time and is not submitted while it records.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    let Some(current) = list.host.as_ref() else {
        return;
    };
    if current.untouched() {
        list.gate.push(wait);
        return;
    }
    let Some(fresh) = fresh_list() else {
        // shortcut: without a new host list the wait stands before the part
        // it was recorded in.
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!("no host list for the part after a wait: the wait moves to the part's start"));
        list.gate.push(wait);
        return;
    };
    current.close();
    static CUTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if CUTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
        tracing::info!(parts = list.earlier.len() + 2, "a list is cut at a wait for a memory value");
    }
    if let Some(done) = list.host.replace(fresh) {
        let waits = std::mem::replace(&mut list.gate, vec![wait]);
        list.earlier.push(Part { waits, host: done });
    }
    // What the title set so far, on the new host list.
    if let Some(host) = list.host.as_ref() {
        list.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .replay(host);
    }
}

/// Whether list `this` recorded a wait for a memory value (with waits cut
/// into lists).
#[cfg(windows)]
pub(crate) fn cut_list(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: one of our lists, closed and submitted: nothing records
    // into it.
    let list = unsafe { &*this.cast::<List>() };
    !list.earlier.is_empty() || !list.gate.is_empty()
}

/// What a queue is given for submitted lists that were cut at their waits:
/// the waits it stands at, the host lists it runs once they are met, and
/// the order those run in.
#[cfg(windows)]
pub(crate) type Parts = Vec<(Vec<ValueWait>, Vec<Detached>, Vec<usize>)>;

/// Takes the host sides of the submitted `lists`, part by part ([`cut`]),
/// and leaves each list what [`kept_for_reset`] gives, as [`detach`] does. What comes back is in the order the queue runs it: a
/// new entry starts at every part that has waits; host lists without
/// waits join the entry before them. The list's upload memory and draw
/// state (its dynamic descriptor slots) go with its last part, which runs
/// last.
/// shortcut: a list the submission names a second time runs again only if
/// it has one part and that part is in the entry being filled; otherwise
/// the second naming is dropped (logged once).
#[cfg(windows)]
pub(crate) fn detach_parts(lists: &[This]) -> Parts {
    // (`VICTORY_LINE_REUSE=2`: room for all of the submission's lists, not
    // grown one at a time.)
    let room = room_for(lists.len(), 3);
    let mut parts: Parts = vec![(Vec::new(), Vec::with_capacity(room), Vec::with_capacity(room))];
    // The lists taken: where its one host list is (entry, place), or none
    // for a list of several parts.
    let mut seen: Vec<(This, Option<(usize, usize)>)> = Vec::with_capacity(room);
    for &this in lists {
        if this.is_null() {
            continue;
        }
        if let Some(&(_, at)) = seen.iter().find(|(t, _)| *t == this) {
            match at {
                Some((entry, place)) if entry + 1 == parts.len() => parts[entry].2.push(place),
                _ => {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        tracing::warn!("a list named twice by a submission that waits for memory values runs once")
                    });
                }
            }
            continue;
        }
        let Some(fresh) = kept_for_reset() else {
            continue;
        };
        // SAFETY: one of our lists, closed and submitted: nothing records
        // into it until the title resets it.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        let Some(host) = std::mem::replace(&mut list.host, fresh) else {
            continue;
        };
        // (Submitted again without a reset: it runs closed, empty.)
        host.close_if_left_open();
        let earlier = std::mem::take(&mut list.earlier);
        let gate = std::mem::take(&mut list.gate);
        let uploads = std::mem::take(&mut *list.uploads.lock().unwrap_or_else(|e| e.into_inner()));
        let state = std::mem::replace(&mut *list.state.lock().unwrap_or_else(|e| e.into_inner()), spare::fresh());
        let single = earlier.is_empty() && gate.is_empty();
        let mut pieces: Vec<(Vec<ValueWait>, Detached)> = earlier
            .into_iter()
            .map(|part| {
                (
                    part.waits,
                    Detached {
                        host: part.host,
                        _uploads: Vec::new(),
                        _state: Default::default(),
                        syncs_only: false,
                    },
                )
            })
            .collect();
        pieces.push((
            gate,
            Detached {
                host,
                _uploads: uploads,
                _state: state,
                syncs_only: false,
            },
        ));
        let mut last = None;
        for (waits, detached) in pieces {
            if !waits.is_empty() {
                parts.push((waits, Vec::new(), Vec::new()));
            }
            let entry = parts.len() - 1;
            let (_, taken, order) = &mut parts[entry];
            let place = taken.len();
            order.push(place);
            taken.push(detached);
            last = Some((entry, place));
        }
        seen.push((this, if single { last } else { None }));
    }
    // (The first entry is empty if the first list begins with a wait.)
    parts.retain(|(_, taken, _)| !taken.is_empty());
    parts
}

/// Takes the host sides of submitted lists (each once, however often the
/// submission names it) and leaves each list what [`kept_for_reset`] gives
/// for its next reset: what was taken, and which of them run in what order.
#[cfg(windows)]
pub(crate) fn detach(lists: &[This]) -> (Vec<Detached>, Vec<usize>) {
    // (`VICTORY_LINE_REUSE=2`: room for all of the submission's lists.)
    let room = room_for(lists.len(), 3);
    let mut taken: Vec<(This, Detached)> = Vec::with_capacity(room);
    let mut order = Vec::with_capacity(room);
    for &this in lists {
        if this.is_null() {
            continue;
        }
        if let Some(i) = taken.iter().position(|(t, _)| *t == this) {
            order.push(i);
            continue;
        }
        let Some(fresh) = kept_for_reset() else {
            continue;
        };
        let list = this.cast_mut().cast::<List>();
        // SAFETY: one of our lists, closed and submitted: nothing records
        // into it until the title resets it.
        let (host, uploads, state) = unsafe {
            let Some(host) = std::mem::replace(&mut (*list).host, fresh) else {
                continue;
            };
            // (Submitted again without a reset: it runs closed, empty.)
            host.close_if_left_open();
            let uploads =
                std::mem::take(&mut *(*list).uploads.lock().unwrap_or_else(|e| e.into_inner()));
            let state =
                std::mem::replace(&mut *(*list).state.lock().unwrap_or_else(|e| e.into_inner()), spare::fresh());
            (host, uploads, state)
        };
        order.push(taken.len());
        taken.push((
            this,
            Detached {
                host,
                _uploads: uploads,
                _state: state,
                syncs_only: false,
            },
        ));
    }
    (taken.into_iter().map(|(_, d)| d).collect(), order)
}

/// With `VICTORY_LINE_REUSE=2` ([`crate::host::line_reuse::lean`]): `n`, the
/// room for `n` lists in each of `vectors` vectors made for them, with the
/// heap calls that saves counted; else 0 (grown as they fill, as before).
#[cfg(windows)]
fn room_for(n: usize, vectors: u64) -> usize {
    if !crate::host::line_reuse::lean() {
        return 0;
    }
    crate::host::line_reuse::avoided(vectors * crate::host::line_reuse::grown(n).saturating_sub(1));
    n
}

pub(crate) extern "system" fn create_allocator(
    _: This,
    kind: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let allocator = Box::new(Allocator {
        object: Object::new(&ALLOCATOR_FUNCTIONS),
        kind,
    });
    object::hand_out(ALLOCATOR, allocator, iid, &ALLOCATOR_IIDS, out)
}

/// Lists start open, as in D3D12.
pub(crate) extern "system" fn create_list(
    _: This,
    _nodes: u32,
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    new_list(kind, allocator, pipeline, iid, out)
}

/// The console's list creation: type, flags, node mask and barrier batch
/// size in a description.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct ListDesc {
    kind: u32,
    flags: u32,
    nodes: u32,
    barrier_batch: u32,
}

pub(crate) extern "system" fn create_list_x(
    _: This,
    desc: *const ListDesc,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "console command list");
    new_list(desc.kind, allocator, pipeline, iid, out)
}

/// `pipeline` is the list's initial pipeline (null: none), bound until the
/// title sets another, as after a reset.
fn new_list(
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    tracing::debug!(kind, "command list");
    #[cfg(windows)]
    if thin::on() {
        let mut list = boxed(kind, pipeline, true);
        list.thin.begin(kind, pipeline);
        return object::hand_out(LIST, list, iid, &LIST_IIDS, out);
    }
    object::hand_out(LIST, boxed(kind, pipeline, false), iid, &LIST_IIDS, out)
}

/// A list; with `thin` one whose calls are written down (it has no host list).
fn boxed(kind: u32, pipeline: This, thin: bool) -> Box<List> {
    #[cfg(not(windows))]
    let _ = thin;
    let list = Box::new(List {
        object: match (crate::device::newer(), thin) {
            (true, false) => Object::new(&NEWER_LIST_FUNCTIONS),
            (false, false) => Object::new(&LIST_FUNCTIONS),
            #[cfg(windows)]
            (true, true) => Object::new(&NEWER_THIN_FUNCTIONS),
            #[cfg(windows)]
            (false, true) => Object::new(&THIN_FUNCTIONS),
            #[cfg(not(windows))]
            _ => Object::new(&LIST_FUNCTIONS),
        },
        kind,
        put: [0; 5],
        reserved: [0; 64],
        graphics_root_headers: [0; 128],
        compute_root_headers: [0; 128],
        pipeline_shadow: [0; 8],
        newer: [0; 256],
        uploads: Default::default(),
        #[cfg(windows)]
        host: crate::host::host().filter(|_| !thin).and_then(|h| match h.new_list() {
            Ok(list) => Some(list),
            Err(e) => {
                tracing::warn!(error = %e, "no host command list");
                None
            }
        }),
        #[cfg(windows)]
        state: {
            let mut state = spare::fresh();
            state.set_pipeline(pipeline);
            std::sync::Mutex::new(state)
        },
        #[cfg(windows)]
        earlier: Vec::new(),
        #[cfg(windows)]
        gate: Vec::new(),
        #[cfg(windows)]
        thin: Default::default(),
    });
    #[cfg(not(windows))]
    let _ = pipeline;
    list
}

extern "system" fn allocator_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &ALLOCATOR_IIDS).then_some(this);
    object::answer(ALLOCATOR, iid, found, out)
}
extern "system" fn allocator_release(this: This) -> u32 {
    object::release_boxed::<Allocator>(this)
}
/// Nothing is recorded, so there is nothing to free.
extern "system" fn allocator_reset(_: This) -> HRESULT {
    S_OK
}

extern "system" fn list_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(LIST, iid, object::is(iid, &LIST_IIDS).then_some(this), out)
}
extern "system" fn list_release(this: This) -> u32 {
    object::release_boxed::<List>(this)
}
extern "system" fn list_type(this: This) -> u32 {
    // SAFETY: `this` is one of our lists.
    unsafe { (*this.cast::<List>()).kind }
}
extern "system" fn close(this: This) -> HRESULT {
    let _called = crate::timeline::span("the title's Close");
    #[cfg(windows)]
    if let Some(host) = host_list(this) {
        host.close();
    }
    // From voidopcode/vilocity d52fdcb5f: the unused end of the list's block
    // of table slots goes back (`VICTORY_TABLE_BLOCK`).
    #[cfg(windows)]
    if crate::draw::table_block() > 0 {
        with_state(this, |_, state| state.closed());
    }
    S_OK
}
extern "system" fn reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    let _called = crate::timeline::span("the title's list Reset");
    // A wait recorded and never submitted goes with the recording.
    VALUE_WAITS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|&(list, _)| list != this as usize);
    // Every submission of the list has run (submissions are waited for).
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    uploads.lock().unwrap_or_else(|e| e.into_inner()).clear();
    // The parts of a recording that was cut and never submitted go with it
    // (a submission takes the parts it runs).
    #[cfg(windows)]
    {
        // SAFETY: the title passes one of our lists, and neither records
        // into it nor submits it during its reset.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        list.earlier.clear();
        list.gate.clear();
    }
    #[cfg(windows)]
    if host_list(this).is_none() && crate::host::allocator_cap().is_some() {
        // Its host list was taken at its submission ([`kept_for_reset`]), or
        // it is a thin recording's list of ours: one taken now is open and
        // empty already (reset when it went idle, or new), and a second
        // reset of an open list fails.
        // From voidopcode/vilocity 4ea5b295a
        // SAFETY: as above.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        list.host = fresh_list();
        if let Some(host) = list.host.as_ref() {
            host.changed_something();
        }
        with_state(this, |_, state| state.reset(pipeline));
    } else {
        with_state(this, |host, state| {
            host.reset();
            state.reset(pipeline);
        });
    }
    crate::pipeline::bound(pipeline);
    #[cfg(not(windows))]
    let _ = this;
    S_OK
}

/// A resource barrier as titles pass it: type, flags, then a resource and
/// either a subresource and two states (transition) or a second resource
/// (aliasing). The same layout as the host's.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Barrier {
    kind: u32,
    flags: u32,
    first: This,
    second: u64,
    last: u64,
}

/// The barrier on host resources, or `None` if it names a resource the host
/// GPU does not have (buffers so far).
#[cfg(windows)]
fn host_barrier(list: &crate::host::HostList, b: &Barrier) -> Option<Barrier> {
    use windows::core::Interface;
    match b.kind {
        0 => {
            // A split barrier's first half: its second half transitions.
            if !moves_state(b) {
                return None;
            }
            // shortcut: whole resources, from the state the list tracked
            // (`HostList::transition`); subresources are not told apart.
            let wanted = crate::host::texture_state(b.last as u32);
            let (texture, before) = list.transition(b.first, wanted)?;
            Some(moved_barrier(texture, before, b.last as u32))
        }
        1 => {
            // Both ends resolved before either is kept, so a barrier that
            // fails keeps nothing.
            let first = if b.first.is_null() { None } else { Some(crate::resource::host_resource(b.first)?) };
            let second = if b.second == 0 { None } else { Some(crate::resource::host_resource(b.second as This)?) };
            barrier_keep(list, first);
            barrier_keep(list, second);
            Some(Barrier {
                first: first.map_or(b.first, |h| h.as_raw().cast_const().cast()),
                second: second.map_or(0, |h| h.as_raw() as usize as u64),
                ..*b
            })
        }
        2 => {
            let first = if b.first.is_null() {
                None
            } else {
                // A depth texture's unordered access is its colour twin's
                // (the host gives the depth texture none): the barrier is
                // on the texture shaders write.
                Some(match crate::resource::twin_resource(b.first) {
                    Some(twin) => twin,
                    None => crate::resource::host_resource(b.first)?,
                })
            };
            barrier_keep(list, first);
            Some(Barrier { first: first.map_or(b.first, |h| h.as_raw().cast_const().cast()), ..*b })
        }
        _ => None,
    }
}

/// Host resources kept by the lists for their alias and UAV barriers
/// since the last line (`crate::host` `hostfix`'s line once a minute).
#[cfg(windows)]
static BARRIER_KEPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a list keeps what its alias and UAV barriers name until it is
/// reset (`VICTORY_BARRIER_KEEP`, on unless `0`): before, a host texture
/// named only by a barrier was not held by the list. From
/// lobomfz/VIctory-xmem e081e62 (Tim-van-Oudheusden).
#[cfg(windows)]
pub(crate) fn barrier_keep_on() -> bool {
    crate::toggled!("VICTORY_BARRIER_KEEP")
}

/// [`barrier_keep_on`]: keeps `resource` on `list`, once per list.
#[cfg(windows)]
fn barrier_keep(list: &crate::host::HostList, resource: Option<&windows::Win32::Graphics::Direct3D12::ID3D12Resource>) {
    if let Some(resource) = resource
        && barrier_keep_on()
        && list.keep_once(resource)
    {
        BARRIER_KEPT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// [`BARRIER_KEPT`] since the last call.
#[cfg(windows)]
pub(crate) fn barrier_kept_take() -> u64 {
    BARRIER_KEPT.swap(0, std::sync::atomic::Ordering::Relaxed)
}

/// An unordered access barrier on every resource: earlier shader writes
/// finish before later work reads or writes.
const UAV_BARRIER: Barrier = Barrier {
    kind: 2,
    flags: 0,
    first: std::ptr::null(),
    second: 0,
    last: 0,
};

/// Whether a full wait recorded now in the title list `this` has anything
/// to wait for (`crate::draw::State::wait_needed`, `VICTORY_QUIET_WAITS`).
#[cfg(windows)]
fn wait_needed(this: This) -> bool {
    let mut needed = true;
    with_state(this, |list, state| needed = state.wait_needed(list));
    needed
}

/// `VICTORY_UAV_FOLD=1`: the unordered access barriers of one title call
/// fold into one on every resource when it has one (or names a buffer,
/// [`barrier`]), and none is kept when nothing that writes was recorded in
/// the list since the title's last full wait (as `VICTORY_QUIET_WAITS` for
/// its waits). Off by default. From trustno1-coder/VIctory-NVIDIA
/// 94282db7ac (101Leafy).
pub(crate) fn uav_fold() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_UAV_FOLD").as_deref() == Ok("1"))
}

/// Leaves out the unordered access barriers of `host` that `wrote` (a
/// shader, copy or clear since the last full wait) and `all` (a wait for
/// every resource asked for besides) make needless, keeping the rest in
/// order at the front. How many stay, and whether one on every resource
/// goes after them.
#[cfg_attr(not(windows), allow(dead_code))]
fn fold_uavs(host: &mut [Barrier], wrote: bool, all: bool) -> (usize, bool) {
    let all = wrote && (all || host.iter().any(|b| b.kind == 2 && b.first.is_null()));
    let mut n = 0;
    for i in 0..host.len() {
        if host[i].kind == 2 && (all || !wrote) {
            continue;
        }
        host[n] = host[i];
        n += 1;
    }
    (n, all)
}

/// The census of [`uav_fold`] for a call's host barriers, with a wait for
/// buffers asked for or not.
#[cfg(feature = "diagnostics")]
fn uav_census(host: &[Barrier], buffers: bool, wrote: bool) {
    use crate::copystat::{C, add};
    let globals = host.iter().filter(|b| b.kind == 2 && b.first.is_null()).count() as u64;
    let on_one = host.iter().filter(|b| b.kind == 2 && !b.first.is_null()).count() as u64;
    add(C::UavGlobals, globals);
    add(C::UavOnResources, on_one);
    if !wrote {
        add(C::UavQuiet, globals + on_one + u64::from(buffers));
    } else if buffers || globals > 0 {
        add(C::UavFolded, (globals + on_one + u64::from(buffers)).saturating_sub(1));
    }
}

/// How many of a call's host barriers stay, and whether a wait for every
/// resource goes after them: for buffers as before (`VICTORY_QUIET_WAITS`
/// may leave it out), or as [`uav_fold`] says.
#[cfg(windows)]
fn uav_waits(this: This, host: &mut [Barrier], on_buffers: bool) -> (usize, bool) {
    let named = on_buffers || host.iter().any(|b| b.kind == 2);
    let mut wrote = true;
    if named && (uav_fold() || cfg!(feature = "diagnostics")) {
        with_state(this, |list, state| wrote = state.wrote_since_wait(list));
    }
    #[cfg(feature = "diagnostics")]
    if named {
        uav_census(host, on_buffers, wrote);
    }
    if !uav_fold() {
        let all = on_buffers && wait_needed(this);
        #[cfg(feature = "diagnostics")]
        if all {
            crate::copystat::add(crate::copystat::C::WaitsForBuffers, 1);
        }
        return (host.len(), all);
    }
    let (n, all) = fold_uavs(host, wrote, on_buffers);
    if all {
        with_state(this, |_, state| state.waited());
        #[cfg(feature = "diagnostics")]
        if on_buffers {
            crate::copystat::add(crate::copystat::C::WaitsForBuffers, 1);
        }
    }
    (n, all)
}

/// Whether a title barrier call may wait for memory indirect arguments are
/// in (`crate::draw::run_through_texture_barriers`): anything but
/// transitions (kind 0) of resources `own_memory` says are textures of
/// their own memory, or a wait for buffers asked (`needs_uav`). An empty
/// call waits for nothing.
#[cfg_attr(not(windows), allow(dead_code))]
fn waits_for_buffers(barriers: &[Barrier], needs_uav: bool, own_memory: impl Fn(&Barrier) -> bool) -> bool {
    needs_uav || barriers.iter().any(|b| b.kind != 0 || b.first.is_null() || !own_memory(b))
}

/// Notes, for the clamp passes after it (`crate::draw`'s
/// `VICTORY_CLAMP_LEAD_QUIET` and `VICTORY_CLAMP_ENHANCED`), that `host`,
/// just recorded in the title list `this`, held an unordered access
/// barrier on every resource.
#[cfg(windows)]
fn full_wait_noted(this: This, host: &[Barrier]) {
    if (crate::draw::clamp_lead_quiet() || crate::indirect::enhanced_leads()) && host.iter().any(|b| b.kind == 2 && b.first.is_null()) {
        with_state(this, |list, state| state.full_wait_recorded(list));
    }
}

/// Whether title barrier `b` moves a texture's state (a transition, not
/// the first half of a split one: its second half transitions).
#[cfg(windows)]
fn moves_state(b: &Barrier) -> bool {
    const BEGIN_ONLY: u32 = 1;
    b.kind == 0 && b.flags & BEGIN_ONLY == 0
}

/// The host transition of `texture` out of `before` for a title barrier to
/// console state `last`.
#[cfg(windows)]
fn moved_barrier(texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource, before: u32, last: u32) -> Barrier {
    use windows::core::Interface;
    let wanted = crate::host::texture_state(last);
    Barrier {
        kind: 0,
        flags: 0,
        first: texture.as_raw().cast_const().cast(),
        second: 0xffff_ffff | (u64::from(before) << 32),
        last: u64::from(crate::host::legal_state(texture, wanted)),
    }
}

/// Returns the console's barrier "actions" (none).
extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && !barriers.is_null()
    {
        // SAFETY: the title passes `count` barriers.
        let barriers = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
        let _call = barrier_fast::Call::new(count, false);
        let fast = barrier_fast::on();
        let needs_uav = barriers.iter().any(|b| {
            b.kind != 1 && !b.first.is_null() && crate::resource::buffer_bytes(b.first).is_some()
        });
        if count > 0 {
            // `VICTORY_RUN_THROUGH_TEXTURE_BARRIERS=1`: transitions of
            // textures of their own memory alone wait for nothing the
            // arguments are in.
            if crate::draw::run_through_texture_barriers() && !waits_for_buffers(barriers, needs_uav, |b| crate::resource::own_memory_texture(b.first)) {
                with_state(this, |_, state| state.synced_textures_only());
            } else {
                with_state(this, |_, state| state.synced());
            }
        }
        let submit = |slice: &[Barrier]| {
            if slice.is_empty() {
                return;
            }
            use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
            const _: () = assert!(size_of::<Barrier>() == size_of::<D3D12_RESOURCE_BARRIER>());
            // SAFETY: the same layout; borrowed resource pointers, never
            // released through this slice.
            let host = unsafe {
                std::slice::from_raw_parts(
                    slice.as_ptr().cast::<D3D12_RESOURCE_BARRIER>(),
                    slice.len(),
                )
            };
            barrier_fast::held_lock();
            // SAFETY: an open list and live resources.
            unsafe { list.list.barriers(host) };
        };
        if barriers.len() < 16 {
            // (`Barrier` is plain data: no drops.)
            let mut stack = [UAV_BARRIER; 16];
            let mut n = 0usize;
            {
                let mut put = |hb: Barrier| {
                    stack[n] = hb;
                    n += 1;
                };
                if fast {
                    barrier_fast::host_barriers(list, barriers, &mut put);
                } else {
                    for b in barriers {
                        if moves_state(b) {
                            barrier_fast::texture_lock();
                        }
                        if let Some(hb) = host_barrier(list, b) {
                            put(hb);
                        }
                    }
                }
            }
            let (kept, all) = uav_waits(this, &mut stack[..n], needs_uav);
            n = kept;
            if all {
                stack[n] = UAV_BARRIER;
                n += 1;
            }
            submit(&stack[..n]);
            full_wait_noted(this, &stack[..n]);
        } else if fast {
            // `VICTORY_BARRIER_FAST=1`: the thread's buffer, kept.
            barrier_fast::with_scratch(|host| {
                barrier_fast::host_barriers(list, barriers, &mut |hb| host.push(hb));
                let (kept, all) = uav_waits(this, host, needs_uav);
                host.truncate(kept);
                if all {
                    host.push(UAV_BARRIER);
                }
                submit(host);
                full_wait_noted(this, host);
            });
        } else {
            barrier_fast::allocated();
            if barrier_fast::counting_now() {
                barrier_fast::texture_locks(barriers.iter().filter(|b| moves_state(b)).count());
            }
            let mut host: Vec<Barrier> = barriers
                .iter()
                .filter_map(|b| host_barrier(list, b))
                .collect();
            let (kept, all) = uav_waits(this, &mut host, needs_uav);
            host.truncate(kept);
            if all {
                host.push(UAV_BARRIER);
            }
            submit(&host);
            full_wait_noted(this, &host);
        }
    }
    0
}

/// Moves a title texture's host copy to `state` in the list, if needed.
#[cfg(windows)]
pub(crate) fn ensure_state(list: &crate::host::HostList, resource: This, state: u32) {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES as State;
    if let Some((texture, before)) = list.transition(resource, state) {
        let state = crate::host::legal_state(texture, state);
        let barrier = crate::host::transition(texture, State(before as i32), State(state as i32));
        // SAFETY: an open list and a live texture (the list's states hold
        // it).
        unsafe { list.list.barriers(&[barrier]) };
    }
}

#[cfg(windows)]
const COPY_DEST: u32 = 0x400;
#[cfg(windows)]
const COPY_SOURCE: u32 = 0x800;

/// `len` bytes at `offset` of a title buffer, if they are inside it.
#[cfg(windows)]
fn buffer_range(buffer: This, offset: u64, len: u64) -> Option<*mut u8> {
    let (data, size) = crate::resource::buffer_bytes(buffer)?;
    let end = offset.checked_add(len)?;
    if end > size {
        tracing::warn!(offset, len, size, "copy outside its buffer");
        return None;
    }
    // SAFETY: inside the buffer, checked above.
    Some(unsafe { data.add(offset as usize) })
}

/// A copy of title memory that `list` records: on the card at its place in
/// the list ([`crate::host::HostList::place_copy`]), or at submission.
#[cfg(windows)]
fn buffer_copy(this: This, list: &crate::host::HostList, to: *mut u8, from: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    let placed = list.place_copy(to as usize, from as usize, len);
    // From trustno1-coder/VIctory-NVIDIA 1788f1117 (`VICTORY_BVH_SIZE_COPY=1`):
    // a builder's compacted size copied into the title's own objects goes
    // behind the list, from title memory, once the card's bytes are back.
    // From Whiplash-AMD 2026.11.30 (whiplash-amd-source.zip)
    // (`VICTORY_SLOT_COPY_LATE=1`): likewise a copy out of a slot the builder
    // was asked a compacted size into, known by the dispatch that asked
    // (`crate::memory::is_size_slot`), whatever memory it goes to.
    let late = !placed
        && (crate::host::place::late_size_copy(to as usize, from as usize, len)
            || crate::memory::is_size_slot(from as u64, len as u64));
    if placed {
        with_state(this, |_, state| state.copied());
    } else if late {
        list.defer_write(to, Written::From(from as u64), len);
    } else {
        list.defer_copy(to, from, len);
    }
}

/// Buffer to buffer: both are host memory, copied at submission.
extern "system" fn copy_buffer_region(
    this: This,
    dst: This,
    dst_offset: u64,
    src: This,
    src_offset: u64,
    len: u64,
) {
    #[cfg(windows)]
    with_state(this, |_, state| state.lean_broken());
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && let Some(to) = buffer_range(dst, dst_offset, len)
        && let Some(from) = buffer_range(src, src_offset, len)
    {
        list.prof_own(crate::host::gpuprof::Own::TitleCopy);
        buffer_copy(this, list, to, from, len as usize);
    }
    #[cfg(not(windows))]
    let _ = (this, dst, dst_offset, src, src_offset, len);
}

/// Whether one of two resources is a target in a stand-in format and the
/// other is not ([`crate::resource::target_format`]): their texels differ
/// in size, so the host cannot copy between them (logged once).
#[cfg(windows)]
fn unlike(dst: This, src: This) -> bool {
    let unlike = crate::resource::stands_in(dst) != crate::resource::stands_in(src);
    if unlike {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(?dst, ?src, "copy between a stand-in target and title-format texels skipped")
        });
    }
    unlike
}

/// Copies left out because both sides were one host texture
/// ([`copy_resource`], [`copy_texture_region`]), since the start.
#[cfg(windows)]
pub(crate) static SELF_COPIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

extern "system" fn copy_resource(this: This, dst: This, src: This) {
    #[cfg(windows)]
    with_state(this, |_, state| state.lean_broken());
    #[cfg(windows)]
    {
        let Some(list) = host_list(this) else {
            return;
        };
        list.prof_own(crate::host::gpuprof::Own::TitleCopy);
        if let (Some(to), Some(from)) = (
            crate::resource::host_resource(dst),
            crate::resource::host_resource(src),
        ) {
            if unlike(dst, src) {
                return;
            }
            // Two title textures over the same memory have one host
            // texture between them: the copy would be of that texture onto
            // itself, which the host does not allow, and it would change
            // nothing. It was recorded all the same, with the texture left
            // in the source state as the copy's destination (run 205's
            // debug layer: "CopyResource with its destination in the
            // COPY_SOURCE state", 37 times, a 2560x1440 depth texture).
            // Only the two state changes and the copy are left out: what
            // is noted of the textures stays as it was. After
            // triippywhale 6e502b3b.
            let same = windows::core::Interface::as_raw(to) == windows::core::Interface::as_raw(from);
            // A source the title fills itself is uploaded first (upstream
            // PR #671): a copy read whatever the host texture held.
            if crate::texture::title_written(from) {
                crate::texture::upload(list, src, from);
            }
            // Depth textures shaders also write: what they wrote, first.
            list.twin_use(dst, false, true);
            list.twin_use(src, false, false);
            // A destination made level by level gets its levels' memory
            // ahead of this list (`crate::tiles`).
            crate::texture::card_writes(list, dst, to, None);
            crate::texture::host_written(dst);
            if same {
                SELF_COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    tracing::info!(
                        ?dst,
                        ?src,
                        "a copy between two title textures that share one host texture is left out: the first one"
                    );
                });
                return;
            }
            ensure_state(list, dst, COPY_DEST);
            ensure_state(list, src, COPY_SOURCE);
            #[cfg(feature = "diagnostics")]
            list.note_op(|| format!("copy resource {src:?} to {dst:?}"));
            // SAFETY: an open list and live textures.
            unsafe { list.list.CopyResource(to, from) };
            // As the console's copy, into title memory (`crate::texback`;
            // from voidopcode/vilocity ee93826c8).
            if crate::texture::title_written(to) {
                list.texture_copied(dst, None);
            }
        } else if let (Some((to, a)), Some((from, b))) = (
            crate::resource::buffer_bytes(dst),
            crate::resource::buffer_bytes(src),
        ) {
            buffer_copy(this, list, to, from, a.min(b) as usize);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, src);
}

extern "system" fn copy_resource_x(this: This, dst: This, src: This, _flags: u32) {
    copy_resource(this, dst, src);
}

/// A copy location as titles pass it, laid out as the host's: a resource,
/// then a subresource index (type 0) or a placed footprint (type 1).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CopyLocation {
    resource: This,
    kind: u32,
    footprint: crate::resource::PlacedFootprint,
}

/// A texture's shape for [`clip_to_destination`]: its DXGI format, width,
/// height, depth or array size, levels and whether it is 3D.
#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug)]
struct Shape {
    format: u32,
    width: u64,
    height: u32,
    depth_or_array: u32,
    levels: u32,
    volume: bool,
}

#[cfg(any(windows, test))]
impl Shape {
    /// The width, height and depth of subresource `sub`, in texels.
    fn level(&self, sub: u32) -> [u64; 3] {
        let level = sub % self.levels.max(1);
        let depth = if self.volume { (u64::from(self.depth_or_array) >> level).max(1) } else { 1 };
        [(self.width >> level).max(1), (u64::from(self.height) >> level).max(1), depth]
    }
}

/// Whether a texture to texture copy whose region does not fit its
/// destination level is cut to what fits (on; `VICTORY_COPY_CLIP=0`: passed
/// on whole, as before).
///
/// The title compresses its baked decorations block by block into a 32x32
/// R32G32_UINT (BC1) or R32G32B32A32_UINT (BC3, BC7) scratch texture for
/// every level of the result and copies the whole scratch, with no box, into
/// each level of the block-compressed texture, the 16x16 to 2x2 block levels
/// too. Such a copy is not one the host allows (the source region must fit
/// the destination subresource), and those levels kept what title memory
/// held when the texture was first uploaded: a colour that differs from run
/// to run where a character's tattooed skin is seen from a few metres. That
/// the console cuts such a copy to the destination is the reading of what
/// the title does, not something measured on a console.
///
/// From ProjectLeonida/mandy 2ba139390 (after edsuuu/VI-BR-PORT 7377418, GPL-3.0).
#[cfg(windows)]
fn copy_clip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COPY_CLIP").is_none_or(|v| v != "0"))
}

/// The source box of a texture to texture copy of `source`'s subresource
/// `src_sub` (`source_box`, `None` for all of it) into `destination`'s
/// `dst_sub` at `at`, cut to what fits that level: `Some(None)` or the box
/// given when it fits as it is, `Some(Some(box))` cut, `None` when nothing
/// fits. Sizes are compared in elements (blocks of a block-compressed
/// format, texels of another), as the host copies between a compressed
/// format and an uncompressed one of the block's size: one texel to one
/// block. Formats [`crate::resource::element`] does not know are left as
/// they are. From ProjectLeonida/mandy 2ba139390.
#[cfg(any(windows, test))]
fn clip_to_destination(
    destination: Shape,
    dst_sub: u32,
    at: [u32; 3],
    source: Shape,
    src_sub: u32,
    source_box: Option<[u32; 6]>,
) -> Option<Option<[u32; 6]>> {
    let (Some((_, to_block)), Some((_, from_block))) =
        (crate::resource::element(destination.format), crate::resource::element(source.format))
    else {
        return Some(source_box);
    };
    let to_level = destination.level(dst_sub);
    let from_level = source.level(src_sub);
    // (Depth is never in blocks.)
    let to_blocks = [to_block, to_block, 1];
    let from_blocks = [from_block, from_block, 1];
    let whole = [0, 0, 0, from_level[0] as u32, from_level[1] as u32, from_level[2] as u32];
    let given = source_box.unwrap_or(whole);
    let mut cut = given;
    for axis in 0..3 {
        // Elements of the destination level from the corner on.
        let room = to_level[axis].div_ceil(to_blocks[axis]).saturating_sub(u64::from(at[axis]) / to_blocks[axis]);
        if room == 0 {
            return None;
        }
        let (start, end) = (u64::from(given[axis]), u64::from(given[axis + 3]));
        let elements = end.saturating_sub(start).div_ceil(from_blocks[axis]);
        if elements > room {
            // The source's own level edge stays the end where it comes first
            // (a block-compressed level smaller than a block).
            cut[axis + 3] = (start + room * from_blocks[axis]).min(from_level[axis]) as u32;
        }
    }
    Some((cut != given).then_some(cut).or(source_box))
}

/// Texture to texture copies cut to their destination level
/// ([`clip_to_destination`]) and those left out because nothing of them
/// fit, since the start.
#[cfg(windows)]
pub(crate) static CLIPPED_COPIES: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// Texture to texture on the GPU; buffer to texture through an upload
/// buffer filled at submission. Texture to buffer (read back) is not done
/// yet.
extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    #[cfg(windows)]
    with_state(this, |_, state| state.lean_broken());
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::{D3D12_BOX, D3D12_TEXTURE_COPY_LOCATION};
        use windows::core::Interface;
        const FOOTPRINT: u32 = 1;
        // SAFETY: the title passes both locations (null is tolerated).
        let (Some(list), Some(&dst), Some(&src)) =
            (host_list(this), unsafe { dst.as_ref() }, unsafe {
                src.as_ref()
            })
        else {
            return;
        };
        list.prof_own(crate::host::gpuprof::Own::TitleCopy);
        let Some(to) = crate::resource::host_resource(dst.resource) else {
            // Texture to buffer: a read back. The list copies the texels
            // into a host buffer of ours; once it has run they go to the
            // title's buffer (`HostList::defer_read_back`).
            // The title reads two tiny float targets back every frame (5x1
            // and 1x1 RGBA32F, 80 and 16 bytes: run 90), and read a buffer
            // nobody wrote. `VICTORY_READ_BACK=0` leaves them unmade, as
            // before.
            static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            let made = read_back(list, dst, x, y, z, src, source_box);
            if n <= 16 || n.is_multiple_of(4096) || made.is_err() {
                static REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if made.is_err() && REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 16 {
                    return;
                }
                let source = crate::resource::host_resource(src.resource).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{}x{} f{} mips {}", d.Width, d.Height, d.Format.0, d.MipLevels)
                });
                tracing::info!(
                    copies = n,
                    made = ?made,
                    source = ?source,
                    source_kind = src.kind,
                    destination_kind = dst.kind,
                    destination_offset = dst.footprint.offset,
                    destination_bytes = ?dst.footprint.bytes(),
                    "a texture to buffer copy (a read back)"
                );
            }
            return;
        };
        if unlike(dst.resource, src.resource) {
            return;
        }
        let mut from = src;
        // Both sides are the same subresource of one host texture (set below).
        let mut same = false;
        // The source texture's host description, for `clip_to_destination`.
        let mut source_desc = None;
        let _upload; // keeps the source alive while this call records it
        #[cfg(feature = "diagnostics")]
        let mut read = None;
        if src.kind == FOOTPRINT {
            let (Some(host), Some(bytes)) = (crate::host::host(), src.footprint.bytes()) else {
                return;
            };
            let Some(data) = buffer_range(src.resource, src.footprint.offset, bytes) else {
                return;
            };
            let buffer = match list.place_source(data as usize, bytes as usize) {
                // What shaders wrote to it, at this place of the list.
                Some(buffer) => buffer,
                None => {
                    let Some((buffer, staging)) = list.upload(host, bytes) else {
                        return;
                    };
                    // The list owns this mapped D3D12 upload buffer. Wine can
                    // report its address as MEM_FREE, so use the host-upload
                    // path.
                    list.defer_fill_buffer(&buffer, staging, data, bytes as usize);
                    buffer
                }
            };
            from.resource = buffer.as_raw().cast_const().cast();
            from.footprint.offset = 0;
            #[cfg(feature = "diagnostics")]
            {
                // SAFETY: a live buffer.
                read = Some((unsafe { buffer.GetGPUVirtualAddress() }, bytes));
            }
            _upload = buffer;
        } else {
            let Some(texture) = crate::resource::host_resource(src.resource) else {
                return;
            };
            // The same subresource of one host texture on both sides (two
            // title textures over one memory): not a copy the host allows.
            // The states and the copy are left out below; the rest is
            // noted as before.
            same = texture.as_raw() == to.as_raw()
                && src.kind != FOOTPRINT
                && dst.kind != FOOTPRINT
                && src.footprint.offset as u32 == dst.footprint.offset as u32;
            list.twin_use(src.resource, false, false);
            if crate::texture::title_written(texture) {
                crate::texture::upload(list, src.resource, texture);
            }
            if !same {
                ensure_state(list, src.resource, COPY_SOURCE);
            }
            // From ProjectLeonida/mandy 2ba139390 (`VICTORY_COPY_CLIP`).
            if copy_clip() && dst.kind != FOOTPRINT {
                // SAFETY: a live resource.
                source_desc = Some(unsafe { texture.GetDesc() });
            }
            from.resource = texture.as_raw().cast_const().cast();
        }
        // A depth texture shaders also write: what they wrote, first (the
        // source above too).
        list.twin_use(dst.resource, false, true);
        // The first copy into a texture of the title's: what it does not
        // write is zeros, as in a texture that was an allocation of its own
        // (`VICTORY_COPY_OVER_TITLE=title`: what title memory holds, which
        // may be another texture's: specks on the waitress's forehead were
        // left in run n04). (The host
        // copy is cut from a block and held whatever lay there, and no
        // upload is made once a copy wrote it: the atlas the title copies
        // its baked decorations into, a 2048x2048 BC3 texture of which a
        // bake writes 256x256 at most, was drawn over a character's face
        // with other textures' bytes wherever nothing was baked, runs n01 and
        // textures-1.)
        static OVER: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        let over = *OVER.get_or_init(|| match std::env::var("VICTORY_COPY_OVER_TITLE").as_deref() {
            Ok("0") => 0,
            Ok("title") => 1,
            _ => 2,
        });
        if over != 0 && crate::texture::title_written(to) && !crate::texture::host_wrote(dst.resource as usize) {
            // One a list uploaded, or a draw sampled, holds the title's.
            if over == 2 && !list.used(dst.resource as usize) && !crate::texture::is_staged(dst.resource) {
                if let Some(host) = crate::host::host() {
                    ensure_state(list, dst.resource, COPY_DEST);
                    let _ = list.first_use(dst.resource as usize);
                    crate::texture::zeros(list, host, to);
                }
            } else {
                crate::texture::upload(list, dst.resource, to);
            }
            // (Done before the title's copy writes over it.)
            if list.used(dst.resource as usize) {
                ensure_state(list, dst.resource, COPY_SOURCE);
            }
        }
        // A destination made level by level gets the level's memory ahead
        // of this list (`crate::tiles`): the title's bake copies each level
        // of its result into a block-compressed texture of that kind, and
        // a copy into a level without memory is dropped.
        crate::texture::card_writes(list, dst.resource, to, Some(dst.footprint.offset as u32));
        crate::texture::host_written(dst.resource);
        if same {
            SELF_COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return;
        }
        ensure_state(list, dst.resource, COPY_DEST);
        let mut to_location = dst;
        to_location.resource = to.as_raw().cast_const().cast();
        let mut host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
        // A region larger than the destination level, cut to it
        // (`copy_clip`); the cut box lives until the copy is recorded.
        // From ProjectLeonida/mandy 2ba139390.
        let mut cut_box = None;
        if let Some(from_desc) = source_desc {
            use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE3D};
            let shape = |d: &D3D12_RESOURCE_DESC| Shape {
                format: d.Format.0 as u32,
                width: d.Width,
                height: d.Height,
                depth_or_array: u32::from(d.DepthOrArraySize),
                levels: u32::from(d.MipLevels),
                volume: d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D,
            };
            // SAFETY: a live texture; the box is the title's or null.
            let (to_desc, given) = unsafe { (to.GetDesc(), host_box.map(|b| b.cast::<[u32; 6]>().read_unaligned())) };
            let clipped = clip_to_destination(
                shape(&to_desc),
                dst.footprint.offset as u32,
                [x, y, z],
                shape(&from_desc),
                src.footprint.offset as u32,
                given,
            );
            let counted = |i: usize| {
                let n = CLIPPED_COPIES[i].fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if n <= 8 || n.is_power_of_two() {
                    tracing::info!(
                        copies = n,
                        destination = format_args!(
                            "{}x{} f{} sub {}",
                            to_desc.Width,
                            to_desc.Height,
                            to_desc.Format.0,
                            dst.footprint.offset as u32
                        ),
                        at = ?[x, y, z],
                        source = format_args!(
                            "{}x{} f{} sub {}",
                            from_desc.Width,
                            from_desc.Height,
                            from_desc.Format.0,
                            src.footprint.offset as u32
                        ),
                        given = ?given,
                        cut = ?clipped,
                        "a texture copy larger than its destination level was {} (VICTORY_COPY_CLIP)",
                        if i == 0 { "cut to it" } else { "left out: nothing of it fits" }
                    );
                }
            };
            match clipped {
                None => {
                    counted(1);
                    return;
                }
                Some(Some(b)) if Some(b) != given => {
                    counted(0);
                    cut_box = Some(b);
                }
                _ => {}
            }
        }
        if let Some(b) = &cut_box {
            host_box = Some(std::ptr::from_ref(b).cast::<D3D12_BOX>());
        }
        #[cfg(feature = "diagnostics")]
        {
            let text = || {
                // SAFETY: a live texture; the box is the title's, ours or null.
                let (d, b) = unsafe { (to.GetDesc(), host_box.map(|b| *b)) };
                format!(
                    "copy to {:?} {}x{} f{} sub/kind {} at {x},{y},{z} from {:?} kind {} footprint {:?} box {b:?}",
                    dst.resource,
                    d.Width,
                    d.Height,
                    d.Format.0,
                    dst.kind,
                    src.resource,
                    src.kind,
                    (src.kind == FOOTPRINT).then_some(src.footprint)
                )
            };
            match read {
                Some(range) => list.note_read(text, range),
                None => list.note_op(text),
            }
        }
        const _: () =
            assert!(size_of::<CopyLocation>() == size_of::<D3D12_TEXTURE_COPY_LOCATION>());
        // SAFETY: an open list; both locations in the host's layout, naming
        // live resources; the box is the title's or `cut_box` (same layout).
        unsafe {
            list.list.CopyTextureRegion(
                (&raw const to_location).cast(),
                x,
                y,
                z,
                (&raw const from).cast(),
                host_box,
            )
        };
        // As the console's copy, into title memory (`crate::texback`;
        // from voidopcode/vilocity ee93826c8).
        if crate::texture::title_written(to) {
            list.texture_copied(dst.resource, Some(dst.footprint.offset as u32));
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, x, y, z, src, source_box);
}

/// Records a texture to buffer copy (a read back) of [`copy_texture_region`]
/// into `list`, or says why not.
#[cfg(windows)]
#[allow(clippy::too_many_arguments)] // the method's own arguments
fn read_back(
    list: &crate::host::HostList,
    dst: CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: CopyLocation,
    source_box: *const [u32; 6],
) -> Result<(), &'static str> {
    use windows::Win32::Graphics::Direct3D12::D3D12_BOX;
    use windows::core::Interface;
    const FOOTPRINT: u32 = 1;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_READ_BACK").is_none_or(|v| v != "0")) {
        return Err("switched off");
    }
    if dst.kind != FOOTPRINT || src.kind == FOOTPRINT {
        return Err("not a texture subresource into a placed footprint");
    }
    if (x, y, z) != (0, 0, 0) {
        return Err("a destination corner other than the footprint's");
    }
    let host = crate::host::host().ok_or("no host")?;
    let (footprint, [size, row, rows, pitch]) = dst.footprint.host_rows().ok_or("an unknown format")?;
    // The title's buffer holds every row at its own pitch.
    let bytes = pitch * (rows - 1) + row;
    let data = buffer_range(dst.resource, dst.footprint.offset, bytes).ok_or("a destination outside its buffer")?;
    let texture = crate::resource::host_resource(src.resource).ok_or("no host texture")?;
    let buffer = host.read_back_buffer(size).ok_or("no read-back buffer")?;
    // As a texture source of any copy: what shaders wrote to a depth twin
    // and what the title wrote itself first, then the state.
    list.twin_use(src.resource, false, false);
    if crate::texture::title_written(texture) {
        crate::texture::upload(list, src.resource, texture);
    }
    ensure_state(list, src.resource, COPY_SOURCE);
    let mut from = src;
    from.resource = texture.as_raw().cast_const().cast();
    let mut to = dst;
    to.resource = buffer.as_raw().cast_const().cast();
    to.footprint = footprint;
    let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
    #[cfg(feature = "diagnostics")]
    list.note_op(|| {
        format!(
            "read back of {:?} sub {} into buffer {:?}+{:#x}: {rows} rows of {row} bytes",
            src.resource, src.footprint.offset as u32, dst.resource, dst.footprint.offset
        )
    });
    // SAFETY: an open list; both locations in the host's layout (asserted
    // in `copy_texture_region`), naming a live texture and our buffer, which
    // the list keeps until it is reset; the box is the title's.
    unsafe {
        list.list
            .CopyTextureRegion((&raw const to).cast(), 0, 0, 0, (&raw const from).cast(), host_box)
    };
    list.defer_read_back(buffer, data, [row as usize, rows as usize, pitch as usize]);
    Ok(())
}

#[allow(clippy::too_many_arguments)] // the method's own arguments
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

extern "system" fn resolve(
    this: This,
    dst: This,
    dst_sub: u32,
    src: This,
    src_sub: u32,
    format: u32,
) {
    #[cfg(windows)]
    with_state(this, |_, state| state.lean_broken());
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && let (Some(to), Some(from)) = (
            crate::resource::host_resource(dst),
            crate::resource::host_resource(src),
        )
    {
        list.prof_own(crate::host::gpuprof::Own::TitleCopy);
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOLVE_MODE_AVERAGE, ID3D12GraphicsCommandList1,
        };
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
        use windows::core::Interface;
        const RESOLVE_DEST: u32 = 0x1000;
        const RESOLVE_SOURCE: u32 = 0x2000;
        if unlike(dst, src) {
            return;
        }
        // Depth textures shaders also write: what they wrote, first.
        list.twin_use(dst, false, true);
        list.twin_use(src, false, false);
        // As for a copy (`crate::tiles`).
        crate::texture::card_writes(list, dst, to, Some(dst_sub));
        ensure_state(list, dst, RESOLVE_DEST);
        ensure_state(list, src, RESOLVE_SOURCE);
        crate::texture::host_written(dst);
        #[cfg(feature = "diagnostics")]
        list.note_op(|| format!("resolve {src:?} to {dst:?} format {format}"));
        // SAFETY: an open list and live textures; the region is inside both.
        unsafe {
            let (a, b) = (to.GetDesc(), from.GetDesc());
            let format = if crate::resource::stands_in(dst) { a.Format } else { DXGI_FORMAT(format as i32) };
            if (a.Width, a.Height) == (b.Width, b.Height) {
                list.list
                    .ResolveSubresource(to, dst_sub, from, src_sub, format);
            } else if let Ok(list1) = list.list.cast::<ID3D12GraphicsCommandList1>() {
                // The console clips a larger source to the destination.
                let rect = RECT {
                    left: 0,
                    top: 0,
                    right: a.Width.min(b.Width) as i32,
                    bottom: a.Height.min(b.Height) as i32,
                };
                list1.ResolveSubresourceRegion(
                    to,
                    dst_sub,
                    0,
                    0,
                    from,
                    src_sub,
                    Some(&rect),
                    format,
                    D3D12_RESOLVE_MODE_AVERAGE,
                );
            }
        }
        // As the console's resolve, into title memory (`crate::texback`;
        // from voidopcode/vilocity ee93826c8).
        if crate::texture::title_written(to) {
            list.texture_copied(dst, Some(dst_sub));
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, dst_sub, src, src_sub, format);
}

#[repr(C)]
pub(crate) struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

extern "system" fn clear_rtv(
    this: This,
    handle: u64,
    color: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) {
    #[cfg(windows)]
    with_state(this, |_, state| state.wrote());
    #[cfg(windows)]
    {
        let (Some(list), Some(record)) = (host_list(this), crate::descriptor::rtv_record(handle))
        else {
            return;
        };
        let (Some(texture), Some(host)) = (
            crate::resource::host_resource(record.resource),
            crate::host::host(),
        ) else {
            return;
        };
        // SAFETY: the title passes four floats (null is tolerated).
        let Some(color) = (unsafe { color.as_ref() }) else {
            return;
        };
        let rects = (count > 0 && !rects.is_null()).then(|| {
            // SAFETY: the title passes `count` rectangles, laid out as the host's.
            unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
        });
        const RENDER_TARGET: u32 = 0x4;
        let rtv = host.rtv(Some(texture), record.desc().as_ref());
        // SAFETY: an open list, a fresh view of a live texture.
        unsafe {
            if let Some((_, before)) = list.transition(record.resource, RENDER_TARGET) {
                use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES as State;
                list.list.ResourceBarrier(&[crate::host::transition(
                    texture,
                    State(before as i32),
                    State(RENDER_TARGET as i32),
                )]);
            }
            list.list.ClearRenderTargetView(rtv, color, rects);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, handle, color, count, rects);
}

/// `ClearDepthStencilView(handle, flags, depth, stencil, count, rects)`;
/// flags: 1 depth, 2 stencil.
extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    #[cfg(windows)]
    with_state(this, |_, state| state.wrote());
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::D3D12_CLEAR_FLAGS;
        let (Some(list), Some(record)) = (host_list(this), crate::descriptor::dsv_record(handle))
        else {
            return;
        };
        let (Some(texture), Some(host)) = (
            crate::resource::host_resource(record.resource),
            crate::host::host(),
        ) else {
            return;
        };
        let rects = (count > 0 && !rects.is_null()).then(|| {
            // SAFETY: the title passes `count` rectangles, laid out as the host's.
            unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
        });
        const DEPTH_WRITE: u32 = 0x10;
        // A depth texture shaders also write: what they wrote, first (the
        // clear may be of one slice or of some rectangles).
        list.twin_use(record.resource, false, true);
        ensure_state(list, record.resource, DEPTH_WRITE);
        if crate::resource::depth_and_unordered(record.resource) {
            crate::resource::DEPTH_UNORDERED[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let dsv = host.dsv(texture, record.depth_desc().as_ref());
        // SAFETY: an open list, a fresh view of a live texture.
        unsafe {
            list.list
                .ClearDepthStencilView(dsv, D3D12_CLEAR_FLAGS(flags as i32 & 3), depth, stencil, rects)
        };
    }
    #[cfg(not(windows))]
    let _ = (this, handle, flags, depth, stencil, count, rects);
}

/// `CopyMemoryToMemoryX(destination, source, size, flags)`: GPU addresses
/// are title memory, copied at submission like buffer copies (if mapped).
extern "system" fn copy_memory(this: This, dst: u64, src: u64, len: u64, _flags: u32) {
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && dst != 0
        && src != 0
    {
        let len = len as usize;
        if list.place_copy(dst as usize, src as usize, len) {
            with_state(this, |_, state| state.copied());
            return;
        }
        list.defer(move || {
            if crate::texture::committed(src as *const u8, len)
                && crate::texture::committed(dst as *const u8, len)
            {
                // What is final there ends first (`crate::finals`).
                crate::finals::written(dst as usize, len);
                // SAFETY: both ranges are committed title memory.
                unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len) };
            }
        });
    }
    #[cfg(not(windows))]
    let _ = (this, dst, src, len);
}

/// `DriverHintX(feature, value)`: no hints for the host.
extern "system" fn driver_hint(_: This, _feature: u64, _value: u64) -> u64 {
    0
}

/// `DispatchX(x, y, z, flags)`: a dispatch with console flags, of which the
/// host follows one: the counts are threads, not groups (`draw.rs`
/// `THREAD_DIMENSIONS`; the ray-tracing structure builder dispatches this way).
extern "system" fn dispatch_x(this: This, x: u32, y: u32, z: u32, flags: u32) {
    count_dispatch();
    #[cfg(windows)]
    with_state(this, |list, s| s.dispatch(list, x, y, z, flags));
    #[cfg(not(windows))]
    let _ = (this, x, y, z, flags);
}

// From trustno1-coder/VIctory-NVIDIA 471d05c492: with VICTORY_QUERIES=1
// occlusion queries are measured on the host and their results published.
extern "system" fn begin_query(this: This, heap: This, kind: u32, index: u32) {
    #[cfg(windows)]
    if let Some((list, direct)) = occlusion_list(this, kind) {
        list.queries.lock().unwrap_or_else(|e| e.into_inner()).begin(list, heap, kind, index, direct);
    }
    let _ = (this, heap, kind, index);
}

extern "system" fn end_query(this: This, heap: This, kind: u32, index: u32) {
    #[cfg(windows)]
    if let Some((list, _direct)) = occlusion_list(this, kind) {
        list.queries.lock().unwrap_or_else(|e| e.into_inner()).end(list, heap, kind, index);
    }
    let _ = (this, heap, kind, index);
}

#[cfg(windows)]
fn occlusion_list<'a>(this: This, kind: u32) -> Option<(&'a crate::host::HostList, bool)> {
    use windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE_DIRECT;
    if kind > 1 || !crate::query::enabled() {
        return None;
    }
    let list = host_list(this)?;
    // SAFETY: a type query on our host list.
    Some((list, unsafe { list.list.GetType() } == D3D12_COMMAND_LIST_TYPE_DIRECT))
}

/// `ResolveQueryData(heap, type, first, count, buffer, offset)`: writes
/// each query's result into the buffer once the list has run. Timestamps
/// (type 2) use the existing clock approximation. Occlusion uses measured
/// results when enabled, otherwise a conservative visible result.
extern "system" fn resolve_queries(
    this: This,
    heap: This,
    kind: u32,
    first: u32,
    count: u32,
    buffer: This,
    offset: u64,
) {
    #[cfg(windows)]
    with_state(this, |_, state| state.lean_broken());
    const OCCLUSION: u32 = 0;
    const BINARY: u32 = 1;
    const TIMESTAMP: u32 = 2;
    const PIPELINE_STATISTICS: u32 = 3;
    let Some((data, size)) = crate::resource::buffer_bytes(buffer) else {
        return;
    };
    let (what, bytes) = match kind {
        OCCLUSION => (Written::Value(1 << 20), 8),
        BINARY => (Written::Value(1), 8),
        TIMESTAMP => (Written::GpuTimestamp, 8),
        PIPELINE_STATISTICS => (Written::Value(0), 88),
        _ => (Written::Value(0), 16),
    };
    let Some(end) = offset.checked_add(u64::from(count) * bytes) else {
        return;
    };
    if end > size {
        return;
    }
    #[cfg(windows)]
    let measured_occlusion = kind <= BINARY && crate::query::enabled();
    #[cfg(windows)]
    let host = measured_occlusion.then(|| host_list(this)).flatten();
    #[cfg(windows)]
    if measured_occlusion && count != 0
        && let Some(list) = host
    {
        list.queries.lock().unwrap_or_else(|e| e.into_inner()).hold_destination(buffer);
    }
    let _ = (heap, first);
    for i in 0..u64::from(count) {
        // Wider results are written as 8-byte pieces.
        for piece in 0..bytes / 8 {
            // SAFETY: inside the buffer, checked above.
            let at = unsafe { data.add((offset + i * bytes + piece * 8) as usize) };
            let what = if piece == 0 { what } else { Written::Value(0) };
            #[cfg(windows)]
            let what = if measured_occlusion {
                let visible = if kind == BINARY { 1 } else { 1 << 20 };
                let slot = host.zip(first.checked_add(i as u32)).and_then(|(list, index)| {
                    list.queries.lock().unwrap_or_else(|e| e.into_inner()).result_slot(heap, index)
                });
                slot.map_or(Written::OcclusionFallback(visible), |slot| {
                    Written::ResolveOcclusion { slot, kind, visible }
                })
            } else {
                what
            };
            defer_write(this, at as u64, what, 8);
        }
    }
}

/// IUnknown 3, object 4, device child 1, allocator 2.
static ALLOCATOR_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<ALLOCATOR, 24>());
    f[0] = allocator_query as *const ();
    f[2] = allocator_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = allocator_reset as *const (); // 0x40
    f[9] = object::ignore as *const (); // 0x48 allocation callback
    Table(f)
};

extern "system" fn set_pipeline(this: This, pipeline: This) {
    crate::pipeline::bound(pipeline);
    #[cfg(windows)]
    with_state(this, |_, state| state.set_pipeline(pipeline));
    #[cfg(not(windows))]
    let _ = this;
}

/// Pipeline syncs: waits for earlier work and cache flushes, at the top or
/// bottom of the pipe `(flags, control, address, size)`. The host orders
/// nothing between dispatches by itself: what shaders wrote is waited for
/// here as at the title's barriers (the ray-tracing structure builder has
/// no other wait between its stages).
/// (Arguments may be what earlier shaders wrote from here on:
/// `State::synced`.)
extern "system" fn sync(this: This, flags: u32, control: u32, address: u64, size: u64) {
    #[cfg(windows)]
    {
        with_state(this, |_, state| state.synced());
        if let Some(list) = host_list(this) {
            use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
            #[cfg(feature = "diagnostics")]
            {
                // The shapes of the title's calls, each once.
                static SEEN: std::sync::Mutex<Vec<(u32, u32, bool)>> = std::sync::Mutex::new(Vec::new());
                let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                let shape = (flags, control, address == 0);
                if seen.len() < 64 && !seen.contains(&shape) {
                    seen.push(shape);
                    tracing::info!(
                        flags = format_args!("{flags:#x}"),
                        control = format_args!("{control:#x}"),
                        address = format_args!("{address:#x}"),
                        size = format_args!("{size:#x}"),
                        "a pipeline sync"
                    );
                }
                crate::copystat::add(crate::copystat::C::WaitsForGroups, 1);
            }
            crate::title_waits::sync_seen(flags, control);
            if crate::title_waits::dropped() {
                crate::title_waits::add(crate::title_waits::C::LeftOut);
            } else if wait_needed(this) {
                crate::title_waits::add(crate::title_waits::C::SyncsWaited);
                if !scoped_title_wait(this, list, None) {
                    // SAFETY: the same layout; no resource named.
                    let barrier = unsafe { std::mem::transmute::<Barrier, D3D12_RESOURCE_BARRIER>(UAV_BARRIER) };
                    // SAFETY: an open list.
                    unsafe { list.list.barriers(&[barrier]) };
                    // A wait on every resource, as a title barrier's that
                    // `full_wait_noted` notes: the clamp passes after it may
                    // lean on it (`VICTORY_CLAMP_LEAD_QUIET`,
                    // `VICTORY_CLAMP_ENHANCED`). The title's waits after its
                    // compute passes are mostly these: noted only at barriers,
                    // no clamp pass ever found one (0.0 a frame in game).
                    if crate::draw::clamp_lead_quiet() || crate::indirect::enhanced_leads() {
                        with_state(this, |list, state| state.full_wait_recorded(list));
                    }
                }
            } else {
                crate::title_waits::add(crate::title_waits::C::LeftOut);
            }
        }
    }
    let _ = (this, flags, control, address, size);
}

/// A full wait of the title's (a pipeline sync, or a barrier group call
/// that needs one) in the host list `list` of `this`, `declared` the scope
/// the group's records declare (`None` for syncs, or groups not read):
/// counted by the scope it needs (`crate::title_waits`), and, with
/// `VICTORY_SCOPED_WAITS`, recorded as a global enhanced barrier of that
/// scope. False when the caller records the barrier on every resource, as
/// before.
#[cfg(windows)]
fn scoped_title_wait(this: This, list: &crate::host::HostList, declared: Option<crate::indirect::Lead>) -> bool {
    use crate::title_waits::{self as tw, Mode};
    let mode = tw::mode();
    let mut pending = crate::indirect::Lead::Every;
    with_state(this, |l, s| pending = s.title_wait_scope(l, mode == Mode::AnyDraw));
    tw::needed(pending);
    let (narrow, narrower) = tw::narrowed(pending, declared);
    if narrower {
        tw::add(tw::C::DeclNarrower);
    }
    if mode == Mode::Off {
        return false;
    }
    let (lead, partial) = if mode == Mode::Declared && narrower { (narrow, true) } else { (pending, false) };
    // SAFETY: an open list (what the list holds back goes first: `Rec`).
    unsafe { tw::record(&list.list, lead) };
    // A wait for all that may have written is a full wait for the clamp
    // passes after it (sync after: all).
    with_state(this, |l, s| if partial { s.narrow_wait_recorded(lead) } else { s.full_wait_recorded(l) });
    true
}

/// Reset with console flags `(allocator, pipeline, flags)`; the flags only
/// tune the console's command memory.
extern "system" fn reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    reset(this, allocator, pipeline)
}

#[cfg(windows)]
use crate::upload::Upload;

/// The memory of [`allocate_upload`] where no host GPU reads it by address.
#[cfg(not(windows))]
struct Upload(Vec<u8>);

#[cfg(not(windows))]
impl Upload {
    fn new(len: usize) -> Option<Upload> {
        Some(Upload(vec![0; len]))
    }
    fn start(&mut self) -> *mut u8 {
        self.0.as_mut_ptr()
    }
}

/// Newer lists' 0x4a0 `(size, alignment) -> pointer`: memory the list
/// owns until it is reset, which the CPU writes and the GPU reads at the
/// same address; null on failure. The title's BVH builder puts
/// its instance descriptions there (and wrote through our old
/// `E_NOTIMPL` as a pointer).
extern "system" fn allocate_upload(this: This, size: u64, alignment: u64) -> *mut u8 {
    let align = usize::try_from(alignment).unwrap_or(0).max(16);
    let Some(len) = usize::try_from(size).ok().and_then(|s| s.checked_add(align)) else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let Some(mut block) = Upload::new(len) else {
        return std::ptr::null_mut();
    };
    let start = block.start();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let at = unsafe { start.add(start.align_offset(align)) };
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    uploads.lock().unwrap_or_else(|e| e.into_inner()).push(block);
    at
}

/// Draw state the host has no use for (root signatures: ours come with
/// the pipeline; depth order and shading rate hints): any arguments,
/// nothing returned.
extern "system" fn ignored_state(_: This) {}

/// `OMSetSampleMaskX(mask)`: which samples of a 2x2 quad's pixels draws
/// may write, 16 bits per pixel. With `VICTORY_SAMPLE_MASK` set, draws with a
/// pixel shader under a mask that leaves pixels out take a pipeline whose
/// pixel shader discards them (`State::pixel_mask`), by each pixel's sample 0
/// bit: host targets have one sample. Without, the mask is only kept. The
/// first mask that leaves samples out is logged. From
/// trustno1-coder/VIctory-NVIDIA 0938dd9b0.
extern "system" fn sample_mask_x(this: This, mask: u64) {
    #[cfg(windows)]
    with_state(this, |_, s| s.set_sample_mask(mask));
    #[cfg(not(windows))]
    let _ = this;
    use std::sync::atomic::{AtomicBool, Ordering};
    static SEEN: AtomicBool = AtomicBool::new(false);
    if mask != u64::MAX && !SEEN.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            mask = format_args!("{mask:#018x}"),
            "a sample mask that leaves samples out (VICTORY_SAMPLE_MASK set: masked draws discard those pixels)"
        );
    }
}

/// The title's draw state (decision 0007, step 3), kept for its draws or
/// set on the host list at once. Without a host GPU these do nothing.
#[cfg(windows)]
mod state {
    use super::{This, with_state};
    use crate::draw::{IndexView, VertexView};
    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

    /// `count` items at `items`, or none.
    fn items<'a, T>(items: *const T, count: u32) -> &'a [T] {
        if items.is_null() || count == 0 {
            return &[];
        }
        // SAFETY: the title passes `count` items.
        unsafe { std::slice::from_raw_parts(items, count as usize) }
    }

    pub(super) extern "system" fn topology(this: This, topology: u32) {
        with_state(this, |list, s| s.set_topology(list, topology));
    }
    pub(super) extern "system" fn viewports(
        this: This,
        count: u32,
        viewports: *const D3D12_VIEWPORT,
    ) {
        // (Through the draw state, which keeps them for the host list
        // that continues this one after a cut: `State::replay`.)
        with_state(this, |list, s| s.set_viewports(list, items(viewports, count)));
    }
    pub(super) extern "system" fn scissors(this: This, count: u32, rects: *const RECT) {
        with_state(this, |list, s| s.set_scissors(list, items(rects, count)));
    }
    pub(super) extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
        with_state(this, |list, s| {
            // SAFETY: the title passes four floats or null.
            s.set_blend_factor(list, unsafe { factor.as_ref() })
        });
    }
    pub(super) extern "system" fn stencil_ref(this: This, reference: u32) {
        with_state(this, |list, s| s.set_stencil_ref(list, reference));
    }
    pub(super) extern "system" fn depth_bounds(this: This, min: f32, max: f32) {
        with_state(this, |list, s| s.set_depth_bounds(list, min, max));
    }
    pub(super) extern "system" fn heaps(this: This, count: u32, heaps: *const This) {
        with_state(this, |_, s| s.set_heaps(items(heaps, count)));
    }
    pub(super) extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
        with_state(this, |_, s| s.set_table(true, slot, handle));
    }
    pub(super) extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
        with_state(this, |_, s| s.set_table(false, slot, handle));
    }
    pub(super) extern "system" fn compute_constant(this: This, slot: u32, value: u32, offset: u32) {
        with_state(this, |_, s| s.set_constants(true, slot, &[value], offset));
    }
    pub(super) extern "system" fn graphics_constant(
        this: This,
        slot: u32,
        value: u32,
        offset: u32,
    ) {
        with_state(this, |_, s| s.set_constants(false, slot, &[value], offset));
    }
    pub(super) extern "system" fn compute_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        with_state(this, |_, s| {
            s.set_constants(true, slot, items(values, count), offset)
        });
    }
    pub(super) extern "system" fn graphics_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        with_state(this, |_, s| {
            s.set_constants(false, slot, items(values, count), offset)
        });
    }
    /// Root constant buffer and unordered access views.
    pub(super) extern "system" fn compute_view(this: This, slot: u32, address: u64) {
        with_state(this, |_, s| s.set_view(true, slot, address, 0));
    }
    pub(super) extern "system" fn graphics_view(this: This, slot: u32, address: u64) {
        with_state(this, |_, s| s.set_view(false, slot, address, 0));
    }
    /// Root shader resource views, with the size the title's setter stored
    /// for the view on this thread just before (`crate::rootsize`; 0: none,
    /// and always without `VICTORY_ROOT_EXACT` or its check). From
    /// Voidopcode/Vilocity 6d23dc0fff (Voidopcode, `VILOCITY_ROOT_EXACT`).
    pub(super) extern "system" fn compute_srv(this: This, slot: u32, address: u64) {
        let size = crate::rootsize::bound(true, address);
        with_state(this, |_, s| s.set_view(true, slot, address, size));
    }
    pub(super) extern "system" fn graphics_srv(this: This, slot: u32, address: u64) {
        let size = crate::rootsize::bound(false, address);
        with_state(this, |_, s| s.set_view(false, slot, address, size));
    }
    /// A root shader resource view with the size taken when its bind was
    /// recorded (`VICTORY_THIN`: the replay runs on another thread, which the
    /// setter never told). From Voidopcode/Vilocity eb0ccf088e.
    pub(super) extern "system" fn compute_srv_sized(this: This, slot: u32, address: u64, size: u64) {
        with_state(this, |_, s| s.set_view(true, slot, address, size));
    }
    pub(super) extern "system" fn graphics_srv_sized(this: This, slot: u32, address: u64, size: u64) {
        with_state(this, |_, s| s.set_view(false, slot, address, size));
    }
    pub(super) extern "system" fn index_buffer(this: This, view: *const IndexView) {
        // SAFETY: the title passes a view or null.
        with_state(this, |_, s| s.set_index_buffer(unsafe { view.as_ref() }));
    }
    pub(super) extern "system" fn vertex_buffers(
        this: This,
        start: u32,
        count: u32,
        views: *const VertexView,
    ) {
        with_state(this, |_, s| {
            if views.is_null() {
                s.clear_vertex_buffers(start, count);
            } else {
                s.set_vertex_buffers(start, items(views, count));
            }
        });
    }
    /// `(count, handles, one range, depth)`: with one range, the handles
    /// follow the first at the render target view size (128 bytes).
    pub(super) extern "system" fn targets(
        this: This,
        count: u32,
        handles: *const u64,
        one_range: i32,
        depth: *const u64,
    ) {
        let mut range_buf = [0u64; 8];
        let handles_vec: Vec<u64>;
        let handles: &[u64] = if one_range != 0 && !handles.is_null() {
            // SAFETY: the title passes the first handle.
            let first = unsafe { *handles };
            let n = count as usize;
            if n <= range_buf.len() {
                for (i, slot) in range_buf[..n].iter_mut().enumerate() {
                    *slot = first + 128 * i as u64;
                }
                &range_buf[..n]
            } else {
                handles_vec = (0..u64::from(count)).map(|i| first + 128 * i).collect();
                &handles_vec
            }
        } else {
            items(handles, count)
        };
        // SAFETY: the title passes a handle or null.
        let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
        with_state(this, |list, s| s.set_targets(list, handles, depth));
    }
    pub(super) extern "system" fn draw(
        this: This,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        super::count_draw();
        with_state(this, |list, s| {
            s.draw(list, vertices, instances, first, first_instance)
        });
    }
    pub(super) extern "system" fn dispatch(this: This, x: u32, y: u32, z: u32) {
        super::count_dispatch();
        with_state(this, |list, s| s.dispatch(list, x, y, z, 0));
    }
    /// `DispatchMesh(x, y, z)` (the PC method of List6); the title's mesh
    /// programs take `x` groups only.
    pub(super) extern "system" fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
        super::count_draw();
        if y * z != 1 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(x, y, z, "a mesh dispatch with y or z groups"));
        }
        with_state(this, |list, s| s.dispatch_mesh(list, x));
    }
    /// `DispatchMeshX(x, flags, indirect arguments, payload)`.
    /// shortcut: dispatches whose group count is in GPU memory (indirect)
    /// are dropped; make them ExecuteIndirect when the title uses them.
    pub(super) extern "system" fn dispatch_mesh_x(
        this: This,
        x: u32,
        _flags: u64,
        indirect: u64,
        _payload: u64,
    ) {
        super::count_draw();
        if indirect != 0 {
            if let Some(list) = super::host_list(this) {
                list.taint_queries();
            }
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("indirect mesh dispatches dropped"));
            return;
        }
        with_state(this, |list, s| s.dispatch_mesh(list, x));
    }
    pub(super) extern "system" fn draw_indexed(
        this: This,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        super::count_draw();
        with_state(this, |list, s| {
            s.draw_indexed(list, indices, instances, first, base, first_instance)
        });
    }
}

/// Without a host GPU every draw state call is ignored.
#[cfg(not(windows))]
mod state {
    pub(super) use super::dispatch;
    pub(super) use super::draw;
    pub(super) use super::draw as draw_indexed;
    pub(super) use super::draw as dispatch_mesh;
    pub(super) use super::draw as dispatch_mesh_x;
    pub(super) use super::ignored_state as blend_factor;
    pub(super) use super::ignored_state as compute_constant;
    pub(super) use super::ignored_state as compute_constants;
    pub(super) use super::ignored_state as compute_table;
    pub(super) use super::ignored_state as compute_view;
    pub(super) use super::ignored_state as compute_srv;
    pub(super) use super::ignored_state as compute_srv_sized;
    pub(super) use super::ignored_state as graphics_constant;
    pub(super) use super::ignored_state as graphics_constants;
    pub(super) use super::ignored_state as graphics_table;
    pub(super) use super::ignored_state as graphics_view;
    pub(super) use super::ignored_state as graphics_srv;
    pub(super) use super::ignored_state as graphics_srv_sized;
    pub(super) use super::ignored_state as heaps;
    pub(super) use super::ignored_state as index_buffer;
    pub(super) use super::ignored_state as scissors;
    pub(super) use super::ignored_state as stencil_ref;
    pub(super) use super::ignored_state as depth_bounds;
    pub(super) use super::ignored_state as targets;
    pub(super) use super::ignored_state as topology;
    pub(super) use super::ignored_state as vertex_buffers;
    pub(super) use super::ignored_state as viewports;
}

/// Whether the threads that translate lists (`crate::list::thin`) share less
/// per call (`VICTORY_THIN_LEAN=1`; off by default): what each call wrote to
/// lines of memory every such thread writes (counts of draws and the like)
/// is counted per thread and added up once a piece, and locks of tables that
/// are empty nearly always are not taken when they are. What is recorded is
/// the same.
///
/// Why: the same ~60k calls a frame took 289 ms of the threads' time on 8
/// threads, 320 on 12 and 385 on 16 (run t56): a cost per call that grows
/// with the threads is what calls pay for lines of memory they all write.
pub(crate) fn lean() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_THIN_LEAN"))
}

thread_local! {
    /// [`batch_counts`] is on for this thread.
    static BATCHED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The counts [`bump`] kept back, by counter.
    static PENDING: std::cell::RefCell<Vec<(&'static std::sync::atomic::AtomicU64, u64)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Adds one to `counter`: at once, or kept back on this thread until
/// [`batch_counts`] ends ([`lean`]). Counts only (lines of the log, the
/// panel): none is read to decide what is recorded.
#[inline]
pub(crate) fn bump(counter: &'static std::sync::atomic::AtomicU64) {
    if BATCHED.get() {
        PENDING.with_borrow_mut(|p| match p.iter_mut().find(|e| std::ptr::eq(e.0, counter)) {
            Some(e) => e.1 += 1,
            None => p.push((counter, 1)),
        });
    } else {
        counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// [`bump`]s on this thread are kept back from now on (`on`), or added now
/// and no longer kept back.
pub(crate) fn batch_counts(on: bool) {
    BATCHED.set(on);
    if !on {
        PENDING.with_borrow_mut(|p| {
            for (counter, n) in p.drain(..) {
                counter.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
            }
        });
    }
}

fn count_draw() {
    bump(&DRAWS);
    bump(&TOTALS[0]);
}

/// Since the start, never reset (`crate::popwatch` takes the difference
/// between two presented frames): draws of any kind, dispatches, indirect
/// executions.
static TOTALS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// See [`TOTALS`].
pub(crate) fn totals() -> [u64; 3] {
    TOTALS.each_ref().map(|t| t.load(std::sync::atomic::Ordering::Relaxed))
}

/// Draws of the kinds the host does not run yet (indirect, mesh), and
/// dispatches, counted per frame for the log.
/// shortcut: dropped until their shaders translate (decision 0007).
#[cfg(not(windows))]
extern "system" fn draw(_: This) {
    count_draw();
}

/// The byte range read by the supported single-argument host signatures.
/// Padded records are allowed, but each record must contain its argument.
/// From ZigZagBoi1/ScarlettPort bbbf45a20 (trustno1-coder/VIctory-NVIDIA 188aa8b3).
fn indirect_record_bytes(args: &[[u32; 4]], stride: u32, max: u32) -> Option<u64> {
    let [[kind, ..]] = args else {
        return None;
    };
    let minimum = match *kind {
        0 => 16,            // draw
        1 => 20,            // indexed draw
        2 | 10 | 105 => 12, // dispatch, mesh, single-pass dispatch
        _ => return None,
    };
    (max != 0 && stride >= minimum && stride.is_multiple_of(4))
        .then(|| u64::from(stride) * u64::from(max))
}

/// Validate against the resource named by the call, not just a shadow
/// window which may also cover neighboring or overlapping allocations.
/// From ZigZagBoi1/ScarlettPort bbbf45a20.
fn indirect_buffer_address(base: u64, width: u64, offset: u64, bytes: u64) -> Option<u64> {
    if bytes == 0 || !offset.is_multiple_of(4) || offset.checked_add(bytes)? > width {
        return None;
    }
    let address = base.checked_add(offset)?;
    address.checked_add(bytes)?;
    Some(address)
}

/// `VICTORY_INDIRECT_RANGES=1` (off by default): an `ExecuteIndirect` whose
/// `max` records (or count dword) do not lie inside the buffer named is
/// dropped, as ScarlettPort bbbf45a20 has it. Off: the address is taken as
/// before (a title passing a `max` past its buffer with a count buffer still
/// draws).
fn indirect_ranges() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_INDIRECT_RANGES"))
}

/// `ExecuteIndirect(signature, max count, arguments, offset, count buffer,
/// offset)`. The title's signatures (title+0x2479466, 2026-11-24)
/// hold one argument each: draw (stride 16), indexed draw (20), dispatch
/// (12), mesh dispatch (12), and the console's single-pass dispatch, type
/// 105 (stride 12: the three group counts; its flags live in the
/// signature, the title passes none), run as a plain dispatch. They run
/// through the host's indirect execution (`State::execute_indirect`).
/// shortcut: signatures that change root arguments are dropped (logged
/// once per signature).
extern "system" fn execute_indirect(
    this: This,
    signature: This,
    max: u32,
    arguments: This,
    offset: u64,
    count: This,
    count_offset: u64,
) {
    count_draw();
    bump(&TOTALS[2]);
    let Some((stride, args)) = crate::signature::layout(signature) else {
        #[cfg(windows)]
        if let Some(list) = host_list(this) {
            list.taint_queries();
        }
        return;
    };
    // From ZigZagBoi1/ScarlettPort bbbf45a20: no records, nothing run.
    if max == 0 {
        return;
    }
    let (address, counter) = if indirect_ranges() {
        (
            indirect_record_bytes(args, stride, max).and_then(|bytes| {
                crate::resource::buffer_bytes(arguments)
                    .and_then(|(p, width)| indirect_buffer_address(p as u64, width, offset, bytes))
            }),
            crate::resource::buffer_bytes(count)
                .and_then(|(p, width)| indirect_buffer_address(p as u64, width, count_offset, 4)),
        )
    } else {
        (
            crate::resource::buffer_bytes(arguments).map(|(p, _)| p as u64 + offset),
            crate::resource::buffer_bytes(count).map(|(p, _)| p as u64 + count_offset),
        )
    };
    let mut ran = false;
    #[cfg(windows)]
    if let ([[kind, ..]], Some(address)) = (args, address)
        && (count.is_null() || counter.is_some())
    {
        const DISPATCH: u32 = 2;
        const DISPATCH_SINGLE: u32 = 105;
        let kind = if *kind == DISPATCH_SINGLE { DISPATCH } else { *kind };
        with_state(this, |list, s| {
            ran = s.execute_indirect(list, (kind, stride, max), address, counter);
        });
    } else {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::pipeline::note_why(format!(
            "indirect signature {args:?}: argument range valid {}, count range valid {}",
            address.is_some(),
            count.is_null() || counter.is_some()
        ));
    }
    if ran {
        return;
    }
    #[cfg(windows)]
    if let Some(list) = host_list(this) {
        list.taint_queries();
    }
    INDIRECT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    static SEEN: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&(signature as usize)) {
        seen.push(signature as usize);
        tracing::info!(
            stride,
            ?args,
            max,
            address = ?address.map(|a| format!("{a:#x}")),
            counted = !count.is_null(),
            "indirect execution dropped (first time for this signature)"
        );
    }
}

/// Indirect executions dropped since the last call.
pub(crate) fn take_indirect() -> u64 {
    INDIRECT.swap(0, std::sync::atomic::Ordering::Relaxed)
}
static INDIRECT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn count_dispatch() {
    bump(&DISPATCHES);
    bump(&TOTALS[1]);
}
#[cfg(not(windows))]
extern "system" fn dispatch(_: This) {
    count_dispatch();
}
static DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DISPATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Draws (any kind, mesh and indirect included) and compute dispatches
/// recorded since the last call.
pub(crate) fn take_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (DRAWS.swap(0, Relaxed), DISPATCHES.swap(0, Relaxed))
}

/// A GPU wait for a memory value: the list's commands after it run when
/// the 32 or 64 bits at `address` compare as asked with `reference`; a
/// 32-bit wait compares the value's bits under `mask`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ValueWait {
    address: u64,
    comparison: u32,
    reference: u64,
    wide: bool,
    mask: u32,
}

impl ValueWait {
    /// Whether the memory holds what is waited for now.
    /// shortcut: the comparison codes are taken to be the comparison
    /// functions' (1 never .. 8 always, value against reference); one not
    /// known counts as met, and so does memory that is not mapped.
    ///
    /// The value is read through the kernel, which reports memory that is
    /// not there instead of faulting (as the copies of title memory are
    /// read, `crate::host::copy_mapped`). Asking Windows first whether the
    /// memory is committed (`VirtualQuery`) walks the page tables to the
    /// end of the region: the title keeps these values in a 1.1 GB
    /// allocation (0xd00000000), where one question took about 8 ms, and a
    /// queue asks at every submission and every signal, for each queue that
    /// stands at a wait (the title has five queues). That was
    /// 1.0-2.2 s of every cutscene frame on the thread that submits (runs
    /// 36-49: "between its submissions ... kernel"; 47 of 110 looks at
    /// that thread in run 49 found it in this question).
    /// `VICTORY_WAIT_ASK=1` asks first, as before.
    pub(crate) fn met(&self) -> bool {
        #[cfg(all(windows, feature = "diagnostics"))]
        let started = std::time::Instant::now();
        let met = self.holds();
        #[cfg(all(windows, feature = "diagnostics"))]
        {
            use crate::copystat::{C, add};
            add(C::WaitChecks, 1);
            add(C::WaitCheckNs, started.elapsed().as_nanos() as u64);
        }
        met
    }

    fn holds(&self) -> bool {
        let bytes = if self.wide { 8 } else { 4 };
        if self.address == 0 {
            return true;
        }
        // Polled by the CPU: never a block the card owns (`crate::gpu_owned`;
        // from RedLightDOWN/VIvidia 0c14ae5eff).
        #[cfg(windows)]
        crate::gpu_owned::pin_title_range(self.address as usize, bytes, "a value a wait looks at");
        static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *ASK.get_or_init(|| std::env::var_os("VICTORY_WAIT_ASK").is_some_and(|v| v == "1"))
            && !crate::texture::committed(self.address as *const u8, bytes)
        {
            return true;
        }
        // The low `bytes` bytes; the rest stays zero.
        let mut raw = [0u8; 8];
        if !crate::host::read_into(self.address as *const u8, &mut raw[..bytes]) {
            return true;
        }
        self.holds_for(u64::from_le_bytes(raw))
    }

    /// A 32-bit wait at `address` (all bits compared), for tests.
    #[cfg(test)]
    pub(crate) fn of(address: u64, comparison: u32, reference: u64) -> Self {
        ValueWait { address, comparison, reference, wide: false, mask: u32::MAX }
    }

    /// Where the value waited for is: address and bytes.
    #[cfg(windows)]
    pub(crate) fn place(&self) -> (usize, usize) {
        (self.address as usize, if self.wide { 8 } else { 4 })
    }

    /// Whether the wait is met with `value` at its address (its low half
    /// for a 32-bit wait).
    pub(crate) fn holds_for(&self, value: u64) -> bool {
        let (value, reference) = if self.wide {
            (value, self.reference)
        } else {
            (value & u64::from(self.mask), self.reference & 0xFFFF_FFFF)
        };
        match self.comparison {
            1 => false,
            2 => value < reference,
            3 => value == reference,
            4 => value <= reference,
            5 => value > reference,
            6 => value != reference,
            7 => value >= reference,
            _ => true,
        }
    }
}

/// The waits lists recorded since their last reset, by list.
static VALUE_WAITS: std::sync::Mutex<Vec<(usize, ValueWait)>> = std::sync::Mutex::new(Vec::new());

/// The waits of the submitted `lists` that are not met yet (taken from
/// them): what the console's GPU would stop at. The title orders work
/// between its queues this way (the title: the compute queue's
/// lighting passes wait for a value the graphics queue's depth pass writes
/// at the bottom of the pipe; run at once, they read a cleared depth
/// buffer and nothing was lit).
/// shortcut: a wait holds its whole list (and submission) back, not only
/// the commands after it.
pub(crate) fn unmet_waits(lists: &[This]) -> Vec<ValueWait> {
    let mut waits = VALUE_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    let mut unmet = Vec::new();
    waits.retain(|&(list, wait)| {
        if !lists.iter().any(|&l| l as usize == list) {
            return true;
        }
        if !wait.met() {
            unmet.push(wait);
        }
        false
    });
    unmet
}

/// The waits each of the submitted `lists` recorded (taken from them),
/// met or not, at the list's first place in the submission.
#[cfg(windows)]
pub(crate) fn waits_by_list(lists: &[This]) -> Vec<Vec<ValueWait>> {
    let mut waits = VALUE_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    let mut by = vec![Vec::new(); lists.len()];
    waits.retain(|&(list, wait)| {
        match lists.iter().position(|&l| l as usize == list) {
            Some(i) => {
                by[i].push(wait);
                false
            }
            None => true,
        }
    });
    by
}

fn wait_for(this: This, address: u64, comparison: u32, reference: u64, wide: bool, mask: u32) {
    #[cfg(windows)]
    with_state(this, |_, state| state.lean_broken());
    let wait = ValueWait {
        address,
        comparison,
        reference,
        wide,
        mask,
    };
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 12 {
        tracing::info!(
            address = format_args!("{address:#x}"),
            comparison,
            reference,
            wide,
            met = wait.met(),
            "a list waits for a memory value"
        );
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    if let Some(host) = host_list(this) {
        crate::capture::op(std::ptr::from_ref(host) as usize, || {
            format!(
                "WAIT VALUE at {address:#x} comparison {comparison} reference {reference:#x} wide {wide} met {}",
                wait.met()
            )
        });
    }
    // The list is cut here, and the wait stands before what follows.
    #[cfg(windows)]
    if crate::queue::cuts() {
        cut(this, wait);
        return;
    }
    VALUE_WAITS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((this as usize, wait));
}
/// `(address, comparison, reference, mask, flags)`: the 32 bits at
/// `address`, under `mask`, against `reference` (GDK gen9 header).
/// `VICTORY_WAIT_MASK=0` compares all 32 bits, as before. A mask of 0,
/// which would compare nothing (and wait forever on an equal), is taken
/// as all 32 bits too: a caller built against a layout without the mask
/// would pass its flags (usually 0) there.
// From ReVIctory b843acdae
extern "system" fn wait_value(
    this: This,
    address: u64,
    comparison: u32,
    reference: u32,
    mask: u32,
    _flags: u32,
) {
    static MASKED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let masked = *MASKED
        .get_or_init(|| std::env::var("VICTORY_WAIT_MASK").map_or(true, |v| v.trim() != "0"));
    let mask = if masked && mask != 0 { mask } else { u32::MAX };
    if mask != u32::MAX {
        static NOTED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if NOTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
            tracing::info!(
                address = format_args!("{address:#x}"),
                comparison,
                reference,
                mask = format_args!("{mask:#x}"),
                "a list waits for a memory value under a mask (VICTORY_WAIT_MASK=0 ignores masks)"
            );
        }
    }
    wait_for(this, address, comparison, u64::from(reference), false, mask);
}
/// `(address, comparison, reference, flags)`: no mask on 64-bit waits.
extern "system" fn wait_value64(this: This, address: u64, comparison: u32, reference: u64) {
    wait_for(this, address, comparison, reference, true, u32::MAX);
}

/// The enhanced barriers `(group count, groups)`: buffer, texture and
/// global barriers with layouts instead of states. Every host use of a
/// title texture (clears, copies) moves its host copy to the state it needs
/// first, so only their ordering matters: one barrier on every shader
/// write (the title's buffer barriers order compute passes).
extern "system" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    #[cfg(windows)]
    let need = if count > 0 && barrier_filter() {
        barrier_groups_need(count, groups)
    } else {
        BarrierNeed::Global
    };
    #[cfg(not(windows))]
    let (need, _) = (BarrierNeed::Global, groups);
    #[cfg(windows)]
    let declared = if count > 0 && crate::title_waits::reads_declared() { barrier_groups_declared(count, groups) } else { None };
    #[cfg(not(windows))]
    let declared = None;
    barrier_groups_with_need(this, count, need, declared);
}

/// The scope of earlier work the title's barrier groups `groups[0..count]`
/// declare they wait for (`crate::title_waits::declared_kinds` of their
/// records' sync before, those that wait for something); `None` if they
/// cannot be read, or wait for nothing. Counted for the census.
#[cfg(windows)]
pub(super) fn barrier_groups_declared(count: u32, groups: *const u8) -> Option<crate::indirect::Lead> {
    let declared = groups_declared_kinds(count, groups).filter(|&k| k != 0).map(crate::title_waits::lead_of);
    crate::title_waits::declared(declared);
    declared
}

/// [`barrier_groups_declared`]'s kinds, `None` if not readable.
#[cfg(windows)]
fn groups_declared_kinds(count: u32, groups: *const u8) -> Option<u8> {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_BARRIER_ACCESS_NO_ACCESS, D3D12_BARRIER_TYPE_BUFFER, D3D12_BARRIER_TYPE_GLOBAL, D3D12_BARRIER_TYPE_TEXTURE,
        D3D12_BUFFER_BARRIER, D3D12_GLOBAL_BARRIER, D3D12_TEXTURE_BARRIER,
    };
    const ADDRESSES: std::ops::Range<usize> = 0x10000..0x0001_0000_0000_0000;
    if groups.is_null() || !ADDRESSES.contains(&(groups as usize)) {
        return None;
    }
    let mut kinds = 0u8;
    for i in 0..count as usize {
        // SAFETY: the title's live array of `count` barrier groups.
        let g = unsafe { groups.cast::<RawBarrierGroup>().add(i).read_unaligned() };
        if g.num_barriers == 0 {
            continue;
        }
        if !ADDRESSES.contains(&g.ptr) {
            return None;
        }
        let stride = match g.ty {
            t if t == D3D12_BARRIER_TYPE_TEXTURE.0 => size_of::<D3D12_TEXTURE_BARRIER>(),
            t if t == D3D12_BARRIER_TYPE_BUFFER.0 => size_of::<D3D12_BUFFER_BARRIER>(),
            t if t == D3D12_BARRIER_TYPE_GLOBAL.0 => size_of::<D3D12_GLOBAL_BARRIER>(),
            _ => return None,
        };
        for j in 0..g.num_barriers as usize {
            // SAFETY: `g.ptr` holds `g.num_barriers` records of the group's
            // type; sync before is their first word, access before their
            // third (as `barrier_groups_need` reads them).
            let (sync_before, access_before) = unsafe {
                let entry = (g.ptr as *const u8).add(j * stride);
                (entry.cast::<i32>().read_unaligned(), entry.add(8).cast::<i32>().read_unaligned())
            };
            if access_before == D3D12_BARRIER_ACCESS_NO_ACCESS.0 {
                continue;
            }
            kinds |= crate::title_waits::declared_kinds(sync_before);
        }
    }
    Some(kinds)
}

/// The scope a barrier group call declares (`crate::title_waits`).
#[cfg(windows)]
pub(super) type Declared = Option<crate::indirect::Lead>;
#[cfg(not(windows))]
pub(super) type Declared = Option<()>;

/// Whether [`barrier_groups`] leaves out the card-wide barrier for groups
/// that order no shader or copy write ([`barrier_groups_need`]):
/// `VICTORY_BARRIER_FILTER=1` (off unless set). The texture transitions such
/// groups name (a render target or depth to shader reads, a texture to no
/// access) are made per texture where the host uses it (`ensure_state`), as
/// the legacy barriers' are (no card-wide barrier for those either); a
/// barrier on every resource for them only drains the card. Groups that
/// follow a write (unordered access, copy, structure build, common) keep it.
/// From ITzNomadic/VIctory 976209a0c (`barrier_groups_need_uav`, with
/// ce8f46eb6's classification). It can change while the title runs
/// (`VICTORY_AB=<s>,VICTORY_BARRIER_FILTER`): each call decides alone.
#[cfg(windows)]
fn barrier_filter() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if let Some(on) = crate::ab::pick("VICTORY_BARRIER_FILTER") {
        return on;
    }
    *ON.get_or_init(|| crate::switch::on("VICTORY_BARRIER_FILTER"))
}

/// What a call of enhanced barriers needs on the host ([`barrier_groups_need`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum BarrierNeed {
    /// Nothing card-wide: no group follows a shader or copy write.
    None,
    /// The barrier on every resource, as always before.
    Global,
}

impl BarrierNeed {
    /// As a word of the thin list's stream ([`thin`]).
    pub(super) fn word(self) -> u64 {
        match self {
            Self::None => 1,
            Self::Global => 0,
        }
    }

    pub(super) fn from_word(word: Option<&u64>) -> Self {
        if word == Some(&1) { Self::None } else { Self::Global }
    }
}

/// Enhanced barrier records with `SYNC_NONE` and an access before other
/// than `NO_ACCESS` since the last line, and those of them kept as a
/// card-wide barrier (`crate::host` `hostfix`'s line once a minute).
#[cfg(windows)]
static SYNC_NONE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether such records keep the card-wide barrier, as if their sync before
/// were `SYNC_ALL` (`VICTORY_BARRIER_STRICT_NONE=1`; off by default). From
/// gamingwithhomie/larp 365b248 (vanya890, #2389).
#[cfg(windows)]
pub(crate) fn strict_none() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_BARRIER_STRICT_NONE"))
}

/// One such record seen: counted (the first one said at once); whether it
/// keeps the card-wide barrier ([`strict_none`]).
#[cfg(windows)]
fn sync_none_seen() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    static EVER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let strict = strict_none();
    SYNC_NONE[0].fetch_add(1, Relaxed);
    if strict {
        SYNC_NONE[1].fetch_add(1, Relaxed);
    }
    if !EVER.swap(true, Relaxed) {
        tracing::info!(
            strict,
            "the title sent an enhanced barrier with SYNC_NONE and an access before (counted once a minute;              VICTORY_BARRIER_STRICT_NONE=1 keeps the card-wide barrier for them)"
        );
    }
    strict
}

/// Those records and those kept since the last call.
#[cfg(windows)]
pub(crate) fn sync_none_take() -> [u64; 2] {
    SYNC_NONE.each_ref().map(|a| a.swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// One `D3D12_BARRIER_GROUP` as the title passes it: type, count, records.
#[cfg(windows)]
#[repr(C)]
#[derive(Clone, Copy)]
struct RawBarrierGroup {
    ty: i32,
    num_barriers: u32,
    ptr: usize,
}

/// Whether `groups[0..count]` (the title's enhanced barriers) need the
/// card-wide barrier ([`barrier_filter`]): any record whose earlier access
/// wrote (unordered access, copy destination, structure build) or is
/// `COMMON` does, as does anything unreadable (a null or odd pointer, an
/// unknown group type); records that wait for nothing (`SYNC_NONE`,
/// `NO_ACCESS` before) do not. From ITzNomadic/VIctory 976209a0c.
#[cfg(windows)]
pub(super) fn barrier_groups_need(count: u32, groups: *const u8) -> BarrierNeed {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_ACCESS_NO_ACCESS,
        D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_TYPE_BUFFER, D3D12_BARRIER_TYPE_GLOBAL, D3D12_BARRIER_TYPE_TEXTURE,
        D3D12_BUFFER_BARRIER, D3D12_GLOBAL_BARRIER, D3D12_TEXTURE_BARRIER,
    };
    const TEXTURE_STRIDE: usize = size_of::<D3D12_TEXTURE_BARRIER>();
    const _: () = assert!(TEXTURE_STRIDE == 64);
    const BUFFER_STRIDE: usize = size_of::<D3D12_BUFFER_BARRIER>();
    const _: () = assert!(BUFFER_STRIDE == 40);
    const GLOBAL_STRIDE: usize = size_of::<D3D12_GLOBAL_BARRIER>();
    const _: () = assert!(GLOBAL_STRIDE == 16);
    const WRITE_ACCESS: i32 = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
        | D3D12_BARRIER_ACCESS_COPY_DEST.0
        | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0;
    const ADDRESSES: std::ops::Range<usize> = 0x10000..0x0001_0000_0000_0000;
    if count == 0 {
        return BarrierNeed::None;
    }
    if groups.is_null() {
        return BarrierNeed::Global;
    }
    for i in 0..count as usize {
        // SAFETY: the title's live array of `count` barrier groups.
        let g = unsafe { groups.cast::<RawBarrierGroup>().add(i).read_unaligned() };
        if g.num_barriers == 0 {
            continue;
        }
        if !ADDRESSES.contains(&g.ptr) {
            return BarrierNeed::Global;
        }
        let (stride, resource_at) = match g.ty {
            t if t == D3D12_BARRIER_TYPE_TEXTURE.0 => (TEXTURE_STRIDE, Some(24)),
            t if t == D3D12_BARRIER_TYPE_BUFFER.0 => (BUFFER_STRIDE, Some(16)),
            t if t == D3D12_BARRIER_TYPE_GLOBAL.0 => (GLOBAL_STRIDE, None),
            _ => return BarrierNeed::Global,
        };
        for j in 0..g.num_barriers as usize {
            // SAFETY: `g.ptr` holds `g.num_barriers` records of the group's
            // type; sync before is their first word, access before their third.
            let (sync_before, access_before, resource) = unsafe {
                let entry = (g.ptr as *const u8).add(j * stride);
                (
                    entry.cast::<i32>().read_unaligned(),
                    entry.add(8).cast::<i32>().read_unaligned(),
                    resource_at.map(|at| entry.add(at).cast::<usize>().read_unaligned()),
                )
            };
            // A resource pointer out of range: the layout is not what was
            // thought, so the barrier stays.
            if resource.is_some_and(|r| !ADDRESSES.contains(&r)) {
                return BarrierNeed::Global;
            }
            // `SYNC_NONE` with an access before is malformed (the access is
            // to be `NO_ACCESS`): counted, and with
            // `VICTORY_BARRIER_STRICT_NONE=1` taken as `SYNC_ALL`, which
            // keeps the card-wide barrier ([`sync_none_seen`]).
            if sync_before == D3D12_BARRIER_SYNC_NONE.0
                && access_before != D3D12_BARRIER_ACCESS_NO_ACCESS.0
                && sync_none_seen()
            {
                return BarrierNeed::Global;
            }
            if sync_before == D3D12_BARRIER_SYNC_NONE.0 || access_before == D3D12_BARRIER_ACCESS_NO_ACCESS.0 {
                continue;
            }
            if access_before & WRITE_ACCESS != 0 || access_before == D3D12_BARRIER_ACCESS_COMMON.0 {
                return BarrierNeed::Global;
            }
            // Buffers and global barriers: reads before a write after
            // (write after read) keep the barrier too; title buffers stay
            // in one state on the host, with no transition to order them.
            if resource_at != Some(24) {
                // SAFETY: as above; sync after is the second word, access
                // after the fourth.
                let (sync_after, access_after) = unsafe {
                    let entry = (g.ptr as *const u8).add(j * stride);
                    (entry.add(4).cast::<i32>().read_unaligned(), entry.add(12).cast::<i32>().read_unaligned())
                };
                let after_writes = access_after & WRITE_ACCESS != 0
                    || (sync_after != D3D12_BARRIER_SYNC_NONE.0 && access_after == D3D12_BARRIER_ACCESS_COMMON.0);
                if after_writes {
                    return BarrierNeed::Global;
                }
            }
        }
    }
    BarrierNeed::None
}

/// [`barrier_groups`] once it is known what the call needs.
pub(super) fn barrier_groups_with_need(this: This, count: u32, need: BarrierNeed, declared: Declared) {
    // Diagnostics: counted, and left out under `VICTORY_BARRIER_TEST=groups`.
    #[cfg(all(windows, feature = "diagnostics"))]
    if count > 0 {
        crate::copystat::add(crate::copystat::C::WaitsForGroups, 1);
        if crate::copystat::barrier_test() & 1 != 0 {
            return;
        }
    }
    #[cfg(windows)]
    if count > 0
        && let Some(list) = host_list(this)
    {
        use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
        let _call = barrier_fast::Call::new(count, true);
        with_state(this, |_, state| state.synced());
        // ([`barrier_filter`]: the title still waits, as far as our own
        // batching knows, but nothing card-wide is recorded.)
        crate::title_waits::add(crate::title_waits::C::Groups);
        if need == BarrierNeed::None {
            crate::title_waits::add(crate::title_waits::C::LeftOut);
            static FILTERED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if FILTERED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
                tracing::info!("enhanced barriers that order no write are left out (VICTORY_BARRIER_FILTER)");
            }
            return;
        }
        if crate::title_waits::dropped() || !wait_needed(this) {
            crate::title_waits::add(crate::title_waits::C::LeftOut);
            return;
        }
        crate::title_waits::add(crate::title_waits::C::GroupsWaited);
        if scoped_title_wait(this, list, declared) {
            return;
        }
        // SAFETY: the same layout; no resource named.
        let barrier = unsafe { std::mem::transmute::<Barrier, D3D12_RESOURCE_BARRIER>(UAV_BARRIER) };
        barrier_fast::held_lock();
        // SAFETY: an open list.
        unsafe { list.list.barriers(&[barrier]) };
    }
    #[cfg(not(windows))]
    let _ = (this, count, need, declared);
}

/// The bottom-of-pipe value writes `(address, value, flush, flags)`, 32 and
/// 64 bits: done when the list has run, as the GPU would. Flag 1 writes the
/// GPU timestamp instead (64-bit form), flag 2 the system timestamp.
extern "system" fn write32(this: This, address: u64, value: u32, _flush: u32, _flags: u32) {
    defer_write(this, address, Written::Value(u64::from(value)), 4);
    value_written(this, address, u64::from(value));
}
extern "system" fn write64(this: This, address: u64, value: u64, _flush: u32, flags: u32) {
    const GPU_TIMESTAMP: u32 = 1;
    const SYSTEM_TIMESTAMP: u32 = 2;
    let what = match flags {
        GPU_TIMESTAMP => Written::GpuTimestamp,
        SYSTEM_TIMESTAMP => Written::SystemTimestamp,
        _ => Written::Value(value),
    };
    defer_write(this, address, what, 8);
    if let Written::Value(value) = what {
        value_written(this, address, value);
    }
}

/// The title wrote a value at the bottom of the pipe (not a timestamp, not
/// a query result): listed (diagnostics), and with `VICTORY_CUT_WRITES=1`
/// the host list is cut right behind it, so that the value is stored when
/// the card has run the list up to there, as on the console, and not when
/// the whole list has run. Lists of other queues wait for these values
/// (the title: the compute list that builds the depth pyramid
/// waits for one, and the meshlet culling of the same frame reads that
/// pyramid). Off by default: every such write then ends a host list, and
/// each part is a submission of its own.
fn value_written(this: This, address: u64, value: u64) {
    #[cfg(windows)]
    {
        if address == 0 || this.is_null() {
            return;
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = value;
        #[cfg(feature = "diagnostics")]
        if let Some(host) = host_list(this) {
            crate::capture::op(std::ptr::from_ref(host) as usize, || {
                format!("WRITE VALUE at {address:#x} value {value:#x}")
            });
        }
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_CUT_WRITES").is_some_and(|v| v == "1"))
            || !crate::queue::cuts()
        {
            return;
        }
        // SAFETY: the title passes one of our lists; a list is recorded by
        // one thread at a time and is not submitted while it records.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        let Some(current) = list.host.as_ref() else {
            return;
        };
        let Some(fresh) = fresh_list() else {
            return;
        };
        current.close();
        if let Some(done) = list.host.replace(fresh) {
            // The part so far keeps its waits; nothing stands before the
            // next one but this part itself.
            let waits = std::mem::take(&mut list.gate);
            list.earlier.push(Part { waits, host: done });
        }
        if let Some(host) = list.host.as_ref() {
            list.state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .replay(host);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, address, value);
}

fn defer_write(this: This, address: u64, what: Written, bytes: usize) {
    if address == 0 {
        return;
    }
    #[cfg(windows)]
    if let Some(list) = host_list(this) {
        list.defer_write(address as *mut u8, what, bytes);
        return;
    }
    let _ = this;
    // Without a host GPU nothing runs later: write now.
    what.write(address as *mut u8, bytes);
}

/// The list methods by their slot in older titles' lists (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, list 1, graphics list 96
/// (59 as on PC, then console ones), then versions 1-6 (6 + 1 + 1 + 11 + 3
/// + 13): 140 slots.
const METHODS: [(usize, *const ()); 52] = [
    (0, list_query as *const ()),
    (2, list_release as *const ()),
    (7, object::parent_device as *const ()),      // 0x38
    (8, list_type as *const ()),                  // 0x40
    (9, close as *const ()),                      // 0x48
    (10, reset as *const ()),                     // 0x50
    (12, state::draw as *const ()),               // 0x60 instanced
    (13, state::draw_indexed as *const ()),       // 0x68 indexed
    (14, state::dispatch as *const ()),           // 0x70
    (15, copy_buffer_region as *const ()),        // 0x78
    (16, copy_texture_region as *const ()),       // 0x80
    (17, copy_resource as *const ()),             // 0x88
    (19, resolve as *const ()),                   // 0x98
    (20, state::topology as *const ()),           // 0xa0
    (21, state::viewports as *const ()),          // 0xa8
    (22, state::scissors as *const ()),           // 0xb0
    (23, state::blend_factor as *const ()),       // 0xb8
    (24, state::stencil_ref as *const ()),        // 0xc0
    (25, set_pipeline as *const ()),              // 0xc8
    (26, barrier as *const ()),                   // 0xd0
    (32, state::heaps as *const ()),              // 0x100
    (33, ignored_state as *const ()),             // 0x108 compute root signature
    (34, ignored_state as *const ()),             // 0x110 graphics root signature
    (35, state::compute_table as *const ()),      // 0x118
    (36, state::graphics_table as *const ()),     // 0x120
    (37, state::compute_constant as *const ()),   // 0x128
    (38, state::graphics_constant as *const ()),  // 0x130
    (39, state::compute_constants as *const ()),  // 0x138
    (40, state::graphics_constants as *const ()), // 0x140
    (41, state::compute_view as *const ()),       // 0x148 CBV
    (42, state::graphics_view as *const ()),      // 0x150 CBV
    (43, state::compute_srv as *const ()),        // 0x158 SRV
    (44, state::graphics_srv as *const ()),       // 0x160 SRV
    (45, state::compute_view as *const ()),       // 0x168 UAV
    (46, state::graphics_view as *const ()),      // 0x170 UAV
    (47, state::index_buffer as *const ()),       // 0x178
    (48, state::vertex_buffers as *const ()),     // 0x180
    (50, state::targets as *const ()),            // 0x190
    (51, clear_dsv as *const ()),                 // 0x198
    (52, clear_rtv as *const ()),                 // 0x1a0
    (59, execute_indirect as *const ()),          // 0x1d8 indirect
    (60, copy_memory as *const ()),               // 0x1e0
    (68, state::depth_bounds as *const ()),       // 0x220 depth bounds
    (69, write32 as *const ()),                   // 0x228
    (70, write64 as *const ()),                   // 0x230
    (71, wait_value as *const ()),                // 0x238, 32 bits
    (72, wait_value64 as *const ()),              // 0x240, 64 bits
    (73, ignored_state as *const ()),             // 0x248 pixel shader depth order
    (83, copy_texture_region_x as *const ()),     // 0x298
    (84, copy_resource_x as *const ()),           // 0x2a0
    (124, ignored_state as *const ()),            // 0x3e0 shading rate
    (127, state::dispatch_mesh as *const ()),     // 0x3f8 mesh dispatch
];
/// The rest of [`METHODS`], kept apart only to stay readable.
const MORE_METHODS: [(usize, *const ()); 9] = [
    (28, begin_query as *const ()),            // 0xe0 BeginQuery
    (29, end_query as *const ()),              // 0xe8 EndQuery
    (30, resolve_queries as *const ()),        // 0xf0
    (78, dispatch_x as *const ()),             // 0x270
    (98, state::dispatch_mesh_x as *const ()), // 0x310
    (99, driver_hint as *const ()),            // 0x318
    // Pipeline syncs at the top and bottom of the pipe, 0x408 and 0x410.
    (129, sync as *const ()),
    (130, sync as *const ()),
    (137, reset_x as *const ()), // 0x448
];

/// Newer titles' lists have two more methods in the console part of the
/// base list, after the clears (0x198/0x1a0 as before) and before
/// ExecuteIndirect, which moved from 0x1d8 to 0x1e8: every slot from 0x1d8
/// on is two later (taken here as starting exactly at 0x1d8). Inferred from
/// The title's call shapes: ExecuteIndirect 0x1e8, bottom-of-pipe
/// writes 0x238/0x240, waits 0x248/0x250, depth bounds 0x230, shading rate
/// 0x3f0/0x400, syncs 0x418/0x420, ResetX 0x458 (asserts on failure).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 59 { slot + 2 } else { slot }
}

/// Methods only newer titles' lists have. 0x490: the enhanced barrier
/// `(group count, groups)`, with 16-byte groups `(type, count, barriers)`
/// and 40-byte buffer barriers (title+0x95e0 builds them). 0x470:
/// `OMSetSampleMaskX(quad sample mask)`, from the title's state flush
/// (trustno1-coder/VIctory-NVIDIA 0938dd9b0). 0x4a0: `AllocateFromCommandAllocatorX`.
const NEWER_METHODS: [(usize, *const ()); 3] = [
    (142, sample_mask_x as *const ()),
    (146, barrier_groups as *const ()),
    (148, allocate_upload as *const ()),
];

const fn list_table(newer: bool) -> [*const (); 160] {
    let mut f = object::d3d12_object(object::missing_table::<LIST, 160>());
    let mut i = 0;
    while i < METHODS.len() + MORE_METHODS.len() {
        let (slot, method) = if i < METHODS.len() {
            METHODS[i]
        } else {
            MORE_METHODS[i - METHODS.len()]
        };
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    let mut i = 0;
    while newer && i < NEWER_METHODS.len() {
        f[NEWER_METHODS[i].0] = NEWER_METHODS[i].1;
        i += 1;
    }
    f
}

/// Every slot up to the limit exists and logs, for the methods newer
/// titles add.
static LIST_FUNCTIONS: Table<160> = Table(list_table(false));
static NEWER_LIST_FUNCTIONS: Table<160> = Table(list_table(true));
/// Of lists whose calls are written down.
#[cfg(windows)]
static THIN_FUNCTIONS: Table<160> = Table(thin::table(false));
#[cfg(windows)]
static NEWER_THIN_FUNCTIONS: Table<160> = Table(thin::table(true));

#[cfg(test)]
mod tests {
    use super::*;

    /// Which title barrier calls may wait for memory indirect arguments are
    /// in (`VICTORY_RUN_THROUGH_TEXTURE_BARRIERS`): only transitions of
    /// textures of their own memory, with no wait for buffers, do not.
    #[test]
    fn only_transitions_of_own_textures_wait_for_nothing() {
        let own = 0x1000usize as This;
        let other = 0x2000usize as This;
        let b = |kind: u32, first: This| Barrier { kind, flags: 0, first, second: 0, last: 0 };
        let own_memory = |b: &Barrier| b.first == own;
        assert!(!waits_for_buffers(&[], false, own_memory), "nothing waits for nothing");
        assert!(!waits_for_buffers(&[b(0, own), b(0, own)], false, own_memory));
        assert!(waits_for_buffers(&[b(0, own)], true, own_memory), "a wait for buffers asked");
        assert!(waits_for_buffers(&[b(0, own), b(0, other)], false, own_memory), "a placed texture, a buffer or unknown");
        assert!(waits_for_buffers(&[b(0, std::ptr::null())], false, own_memory), "no resource");
        assert!(waits_for_buffers(&[b(0, own), b(1, own)], false, own_memory), "aliasing");
        assert!(waits_for_buffers(&[b(2, own)], false, own_memory), "unordered access on a texture");
        assert!(waits_for_buffers(&[b(2, std::ptr::null())], false, own_memory), "unordered access on everything");
    }

    /// Which enhanced barriers keep the card-wide barrier
    /// (`VICTORY_BARRIER_FILTER`). From ITzNomadic/VIctory 976209a0c.
    #[cfg(windows)]
    #[test]
    fn only_barriers_after_writes_stay_card_wide() {
        use windows::Win32::Graphics::Direct3D12::*;
        let res = 0x244_3e19_afa0usize;
        let tex = |sync_before: i32, access_before: i32, access_after: i32| {
            let mut w = [0u32; 16];
            w[0] = sync_before as u32;
            w[1] = D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32;
            w[2] = access_before as u32;
            w[3] = access_after as u32;
            w[6] = res as u32;
            w[7] = (res >> 32) as u32;
            w
        };
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Buf(i32, i32, i32, i32, usize, u64, u64);
        let buf = |before: i32, after: i32| {
            Buf(D3D12_BARRIER_SYNC_ALL_SHADING.0, D3D12_BARRIER_SYNC_ALL_SHADING.0, before, after, res, 0, 4096)
        };
        fn need<T>(ty: D3D12_BARRIER_TYPE, records: &[T]) -> BarrierNeed {
            let group = [RawBarrierGroup { ty: ty.0, num_barriers: records.len() as u32, ptr: records.as_ptr() as usize }];
            barrier_groups_need(1, group.as_ptr().cast())
        }
        let (rt, sr, uav) = (
            D3D12_BARRIER_ACCESS_RENDER_TARGET.0,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0,
        );
        let all = D3D12_BARRIER_SYNC_ALL_SHADING.0;
        // Texture transitions after reads or render targets: nothing card-wide.
        assert_eq!(need(D3D12_BARRIER_TYPE_TEXTURE, &[tex(all, rt, sr), tex(all, sr, uav)]), BarrierNeed::None);
        assert_eq!(need(D3D12_BARRIER_TYPE_TEXTURE, &[tex(0, D3D12_BARRIER_ACCESS_NO_ACCESS.0, rt)]), BarrierNeed::None);
        // SYNC_NONE with a read before (malformed): counted; kept card-wide
        // only with `VICTORY_BARRIER_STRICT_NONE=1` (unset here). Larp 365b248.
        let seen = SYNC_NONE[0].load(std::sync::atomic::Ordering::Relaxed);
        let want = if strict_none() { BarrierNeed::Global } else { BarrierNeed::None };
        assert_eq!(need(D3D12_BARRIER_TYPE_TEXTURE, &[tex(0, sr, rt)]), want);
        assert!(SYNC_NONE[0].load(std::sync::atomic::Ordering::Relaxed) > seen);
        // After unordered access, a copy or COMMON: kept.
        for before in [uav, D3D12_BARRIER_ACCESS_COPY_DEST.0, D3D12_BARRIER_ACCESS_COMMON.0] {
            assert_eq!(need(D3D12_BARRIER_TYPE_TEXTURE, &[tex(all, before, sr)]), BarrierNeed::Global);
        }
        // Buffers: reads to reads go; a write before or after stays.
        assert_eq!(need(D3D12_BARRIER_TYPE_BUFFER, &[buf(sr, sr), buf(D3D12_BARRIER_ACCESS_NO_ACCESS.0, sr)]), BarrierNeed::None);
        assert_eq!(need(D3D12_BARRIER_TYPE_BUFFER, &[buf(sr, sr), buf(uav, sr)]), BarrierNeed::Global);
        assert_eq!(need(D3D12_BARRIER_TYPE_BUFFER, &[buf(sr, uav)]), BarrierNeed::Global);
        // Unreadable: kept.
        assert_eq!(barrier_groups_need(1, std::ptr::null()), BarrierNeed::Global);
        let odd = [RawBarrierGroup { ty: 7, num_barriers: 1, ptr: res }];
        assert_eq!(barrier_groups_need(1, odd.as_ptr().cast()), BarrierNeed::Global);
        let mut bad = tex(all, rt, sr);
        bad[6] = 1;
        bad[7] = 0;
        assert_eq!(need(D3D12_BARRIER_TYPE_TEXTURE, &[bad]), BarrierNeed::Global);
        // The thin list's word round-trips.
        for n in [BarrierNeed::None, BarrierNeed::Global] {
            assert_eq!(BarrierNeed::from_word(Some(&n.word())), n);
        }
        assert_eq!(BarrierNeed::from_word(None), BarrierNeed::Global);
    }

    /// A 2D texture's [`Shape`].
    fn flat(format: u32, side: u32, levels: u32) -> Shape {
        Shape { format, width: u64::from(side), height: side, depth_or_array: 1, levels, volume: false }
    }

    /// From ProjectLeonida/mandy 2ba139390 (after edsuuu/VI-BR-PORT 7377418).
    #[test]
    fn a_compression_scratch_is_cut_to_the_level_it_is_copied_into() {
        // The decoration bake's BC1 result (128x128, 8 levels) and its
        // 32x32 R32G32_UINT scratch, copied whole into every level.
        let bc1 = flat(71, 128, 8);
        let scratch = flat(17, 32, 1);
        // Level 0: 32x32 blocks, it fits.
        assert_eq!(clip_to_destination(bc1, 0, [0; 3], scratch, 0, None), Some(None));
        // Level 1 (64x64 texels, 16x16 blocks) and level 5 (4x4 texels, a
        // block): only that many scratch texels.
        assert_eq!(clip_to_destination(bc1, 1, [0; 3], scratch, 0, None), Some(Some([0, 0, 0, 16, 16, 1])));
        assert_eq!(clip_to_destination(bc1, 5, [0; 3], scratch, 0, None), Some(Some([0, 0, 0, 1, 1, 1])));
        // Levels smaller than a block take one: a 1x1 scratch fits as it is.
        let one = flat(17, 1, 1);
        assert_eq!(clip_to_destination(bc1, 7, [0; 3], one, 0, None), Some(None));
        // A box of its own is cut the same way; one that fits is kept.
        let given = Some([0, 0, 0, 66, 66, 1]);
        assert_eq!(clip_to_destination(flat(71, 4224, 1), 0, [0, 528, 0], flat(17, 66, 1), 0, given), Some(given));
        assert_eq!(clip_to_destination(bc1, 2, [16, 0, 0], scratch, 0, given), Some(Some([0, 0, 0, 4, 8, 1])));
        // Nothing fits past the level's edge.
        assert_eq!(clip_to_destination(bc1, 2, [32, 0, 0], scratch, 0, None), None);
        // Block-compressed to block-compressed: the source's own edge.
        let small = flat(71, 8, 2);
        assert_eq!(clip_to_destination(flat(71, 4, 1), 0, [0; 3], small, 1, None), Some(None));
        assert_eq!(clip_to_destination(flat(71, 4, 1), 0, [0; 3], small, 0, None), Some(Some([0, 0, 0, 4, 4, 1])));
        // A format the element table does not know is left as given.
        assert_eq!(clip_to_destination(flat(0, 4, 1), 0, [0; 3], flat(17, 32, 1), 0, None), Some(None));
    }
    use crate::object::slot;

    /// Only the oldest idle lists, idle for the whole rest time, count as
    /// stale; the pool is last in, first out.
    #[cfg(windows)]
    #[test]
    fn only_the_oldest_idle_lists_are_stale() {
        assert_eq!(stale([1_000, 2_000, 3_500].into_iter(), 4_000, 2_000), 2);
        assert_eq!(stale([2_500, 1_000].into_iter(), 4_000, 2_000), 0, "stops at the first recent one");
        assert_eq!(stale(std::iter::empty(), 4_000, 2_000), 0);
    }

    /// A 32-bit wait compares the bits under its mask; 64-bit ones have none.
    #[test]
    fn value_waits_compare_under_their_mask() {
        let wait = ValueWait {
            address: 0,
            comparison: 3,
            reference: 0x5,
            wide: false,
            mask: 0xff,
        };
        assert!(wait.holds_for(0xab05));
        assert!(!wait.holds_for(0xab06));
        let ge = ValueWait {
            comparison: 7,
            reference: 0x10,
            mask: 0xffff,
            ..wait
        };
        // The high half is someone else's; it does not make the value larger.
        assert!(!ge.holds_for(0x7fff_0001));
        assert!(ge.holds_for(0x0000_0011));
        let wide = ValueWait {
            wide: true,
            mask: u32::MAX,
            reference: 0x1_0000_0000,
            ..ge
        };
        assert!(wide.holds_for(0x1_0000_0000));
    }

    #[test]
    fn every_inline_command_falls_back_to_the_table() {
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        let hr = create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list);
        assert_eq!(hr, S_OK);
        // What the title's inline draw checks: put < draw limit.
        // SAFETY: the list is 0x560 bytes.
        let (put, draw_limit, api_limit) = unsafe {
            let at = |o: usize| list.cast::<u8>().add(o).cast::<u64>().read();
            (at(0x18), at(0x28), at(0x30))
        };
        assert!(put >= draw_limit && put >= api_limit);
        // The console's ID3D12GraphicsCommandList6, as the title asks.
        let mut same = null;
        assert_eq!(list_query(list, &LIST_IIDS[7], &mut same), S_OK);
        assert_eq!(same, list);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x10)(list), 1);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x40)(list), 0);
        assert_eq!(
            slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list),
            S_OK
        );
        // List-owned upload memory: aligned, writable, gone at reset.
        let p = allocate_upload(list, 40, 0x100);
        assert!(!p.is_null() && (p as usize).is_multiple_of(0x100));
        // SAFETY: 40 bytes were handed out.
        unsafe { p.write_bytes(0xab, 40) };
        assert!(allocate_upload(list, 8, 0x30).is_null(), "not a power of two");
        assert_eq!(reset(list, allocator, null), S_OK);
        // SAFETY: the list is ours.
        assert!(unsafe { &(*list.cast::<List>()).uploads }.lock().unwrap().is_empty());
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
    }

    /// From ZigZagBoi1/ScarlettPort bbbf45a20.
    #[test]
    fn indirect_single_argument_records_use_their_declared_stride() {
        for (kind, stride) in [(0, 16), (1, 20), (2, 12), (10, 12), (105, 12)] {
            let args = [[kind, 0, 0, 0]];
            assert_eq!(indirect_record_bytes(&args, stride, 1), Some(u64::from(stride)));
            assert_eq!(
                indirect_record_bytes(&args, stride + 4, 3),
                Some(u64::from(stride + 4) * 3)
            );
            assert_eq!(indirect_record_bytes(&args, stride - 4, 1), None);
            assert_eq!(indirect_record_bytes(&args, stride + 1, 1), None);
            assert_eq!(indirect_record_bytes(&args, stride, 0), None);
        }
        assert_eq!(indirect_record_bytes(&[], 12, 1), None);
        assert_eq!(indirect_record_bytes(&[[999, 0, 0, 0]], 12, 1), None);
        assert_eq!(indirect_record_bytes(&[[2, 0, 0, 0]; 2], 24, 1), None);
        let large = u32::MAX - 3;
        assert_eq!(
            indirect_record_bytes(&[[2, 0, 0, 0]], large, u32::MAX),
            Some(u64::from(large) * u64::from(u32::MAX))
        );
    }

    /// From ZigZagBoi1/ScarlettPort bbbf45a20.
    #[test]
    fn indirect_argument_and_count_ranges_stay_inside_the_named_buffer() {
        let base = 0x1000;
        // Three padded 16-byte records at an offset of 16.
        assert_eq!(indirect_buffer_address(base, 64, 16, 48), Some(0x1010));
        assert_eq!(indirect_buffer_address(base, 64, 20, 48), None);
        // The last dword of a count buffer is valid; the next is not.
        assert_eq!(indirect_buffer_address(base, 64, 60, 4), Some(0x103c));
        assert_eq!(indirect_buffer_address(base, 64, 64, 4), None);
        assert_eq!(indirect_buffer_address(base, 63, 60, 4), None);
        assert_eq!(indirect_buffer_address(base, 64, 1, 4), None);
        assert_eq!(indirect_buffer_address(base, 64, 0, 0), None);
        assert_eq!(indirect_buffer_address(base, u64::MAX, u64::MAX - 3, 4), None);
        assert_eq!(indirect_buffer_address(u64::MAX - 3, 64, 4, 4), None);
        assert_eq!(indirect_buffer_address(u64::MAX - 7, 64, 4, 4), None);
    }

    /// An offset near `u64::MAX` must not overflow and write outside the
    /// query destination buffer.
    #[test]
    fn resolve_queries_rejects_overflowing_offset() {
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        assert_eq!(
            create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list),
            S_OK
        );
        let buffer = crate::resource::test_buffer(64);
        // Used to overflow `offset + count * 8` (panic in debug, wrap in release).
        resolve_queries(list, null, 0, 0, 2, buffer, u64::MAX - 8);
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        for object in [buffer, list, allocator] {
            assert_eq!(release(object), 0);
        }
    }
}
