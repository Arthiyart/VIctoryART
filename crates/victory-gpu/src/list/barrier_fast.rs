//! `VICTORY_BARRIER_FAST` (off unless asked for): the title's barrier calls
//! with less bookkeeping on the thread that translates them.
//!
//! `=count`: counted only, nothing changed. For each title barrier call
//! (resource barriers and enhanced barrier groups): its barriers, the heap
//! allocations it makes for its host barriers, the takes of the list's
//! draw-state lock (`super::with_state`) and of its texture-state lock
//! (`crate::host::HostList::transition`), and the takes of the held-barrier
//! lock of `crate::host::rec` (with `VICTORY_JOIN_BARRIERS=1` only). A line
//! with the frame-rate line. Title threads translate these calls, or the
//! thin threads with `VICTORY_THIN`: the counts are of all of them.
//!
//! `=1`: counted, and a call of more than 16 barriers builds its host
//! barriers in a buffer of the thread's, kept from call to call, instead of a
//! new one each time; the transitions of a call (two or more) are looked up
//! first, then moved under one take of the texture-state lock
//! (`crate::host::HostList::transitions`) instead of one take each.
//!
//! From BosequiousBohai/Native-Runtime-AMD 121d8d4 (commit author recorded
//! as "local"): its per-thread barrier scratch and its one texture-state lock
//! per barrier group (`VICTORY_BARRIER_SUBMIT_FAST` there: graphics CPU
//! -1.80 ms a frame, recording -1.01 ms, hardware not named). Its other parts
//! (write-combine flushes, its submit queue maps) fit its own design only.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use super::Barrier;

/// What the switch asks for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Off,
    Count,
    On,
}

fn mode() -> Mode {
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_BARRIER_FAST").as_deref() {
        Ok("count") => Mode::Count,
        Ok(v) if v != "0" => Mode::On,
        _ => Mode::Off,
    })
}

/// Whether the batched forms are used (`=1`).
pub(super) fn on() -> bool {
    mode() == Mode::On
}

/// Whether calls are counted (`=count` or `=1`).
fn counting() -> bool {
    mode() != Mode::Off
}

const LEGACY_CALLS: usize = 0;
const GROUP_CALLS: usize = 1;
const BARRIERS: usize = 2;
const ALLOCATIONS: usize = 3;
const STATE_LOCKS: usize = 4;
const TEXTURE_LOCKS: usize = 5;
const HELD_LOCKS: usize = 6;
const BATCHED: usize = 7;
/// Since the last line.
static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

thread_local! {
    /// Whether this thread is inside a title barrier call ([`Call`]).
    static IN_CALL: Cell<bool> = const { Cell::new(false) };
    /// [`with_scratch`]'s buffer.
    static SCRATCH: RefCell<Vec<Barrier>> = const { RefCell::new(Vec::new()) };
    /// [`host_barriers`]' buffers: host copies asked for and what moving
    /// them gave (emptied after each call: nothing is kept between calls).
    static MOVES: RefCell<Moves> = const { RefCell::new(Moves { asked: Vec::new(), got: Vec::new() }) };
}

struct Moves {
    asked: Vec<(Option<std::sync::Arc<crate::resource::HostTexture>>, u32)>,
    got: Vec<Option<(&'static ID3D12Resource, u32)>>,
}

/// A title barrier call being translated on this thread: counted while it
/// lives (only when counting).
pub(super) struct Call(bool);

impl Call {
    /// A resource barrier call of `count` barriers (`groups`: a call of
    /// enhanced barrier groups, `count` groups).
    pub(super) fn new(count: u32, groups: bool) -> Call {
        if !counting() {
            return Call(false);
        }
        COUNTS[if groups { GROUP_CALLS } else { LEGACY_CALLS }].fetch_add(1, Relaxed);
        COUNTS[BARRIERS].fetch_add(u64::from(count), Relaxed);
        Call(!IN_CALL.replace(true))
    }
}

impl Drop for Call {
    fn drop(&mut self) {
        if self.0 {
            IN_CALL.set(false);
        }
    }
}

fn add(i: usize) {
    if counting_now() {
        COUNTS[i].fetch_add(1, Relaxed);
    }
}

/// The list's draw-state lock was taken (`super::with_state`).
pub(super) fn state_lock() {
    add(STATE_LOCKS);
}

/// The list's texture-state lock was taken.
pub(super) fn texture_lock() {
    add(TEXTURE_LOCKS);
}

/// Host barriers went to the host list (`crate::host::rec` takes its lock
/// when it holds barriers).
pub(super) fn held_lock() {
    if counting_now() && crate::host::rec::on() {
        COUNTS[HELD_LOCKS].fetch_add(1, Relaxed);
    }
}

/// A buffer of host barriers was allocated.
pub(super) fn allocated() {
    add(ALLOCATIONS);
}

/// Whether this thread's barrier call is counted now.
pub(super) fn counting_now() -> bool {
    counting() && IN_CALL.get()
}

/// `n` takes of the texture-state lock, one per transition.
pub(super) fn texture_locks(n: usize) {
    if counting_now() {
        COUNTS[TEXTURE_LOCKS].fetch_add(n as u64, Relaxed);
    }
}

/// `f` with this thread's empty buffer of barriers (a new one if it is in
/// use already).
pub(super) fn with_scratch<R>(f: impl FnOnce(&mut Vec<Barrier>) -> R) -> R {
    SCRATCH.with(|s| match s.try_borrow_mut() {
        Ok(mut v) => {
            v.clear();
            let r = f(&mut v);
            v.clear();
            r
        }
        Err(_) => {
            allocated();
            f(&mut Vec::new())
        }
    })
}

/// `super::host_barrier` of each of `barriers`, in order, onto `put`; the
/// transitions among them moved under one take of the texture-state lock.
pub(super) fn host_barriers(list: &crate::host::HostList, barriers: &[Barrier], put: &mut impl FnMut(Barrier)) {
    let moves = barriers.iter().filter(|b| super::moves_state(b)).count();
    let one_by_one = |put: &mut dyn FnMut(Barrier)| {
        for b in barriers {
            if super::moves_state(b) {
                texture_lock();
            }
            if let Some(hb) = super::host_barrier(list, b) {
                put(hb);
            }
        }
    };
    if moves < 2 {
        one_by_one(put);
        return;
    }
    MOVES.with(|m| {
        let Ok(mut m) = m.try_borrow_mut() else {
            one_by_one(put);
            return;
        };
        let Moves { asked, got } = &mut *m;
        // (Looked up before the lock: a host copy may be made here.)
        for b in barriers.iter().filter(|b| super::moves_state(b)) {
            asked.push((crate::resource::host_copy(b.first), crate::host::texture_state(b.last as u32)));
        }
        list.transitions(asked, got);
        texture_lock();
        if counting_now() {
            COUNTS[BATCHED].fetch_add(moves as u64, Relaxed);
        }
        let mut moved = got.drain(..);
        for b in barriers {
            if super::moves_state(b) {
                if let Some(Some((texture, before))) = moved.next() {
                    put(super::moved_barrier(texture, before, b.last as u32));
                }
            } else if let Some(hb) = super::host_barrier(list, b) {
                put(hb);
            }
        }
        drop(moved);
        asked.clear();
    });
}

/// For the frame-rate line: per frame.
pub(crate) fn line(frames: f64) {
    if !counting() {
        return;
    }
    let n = COUNTS.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames.max(1.0));
    let calls = (n[LEGACY_CALLS] + n[GROUP_CALLS]).max(1.0);
    tracing::info!(
        "title barrier calls, per frame (VICTORY_BARRIER_FAST {}): {:.0} resource barrier calls, {:.0} of groups, {:.0} barriers; \
         {:.1} buffers allocated, {:.0} draw-state lock takes ({:.2} a call), {:.0} texture-state lock takes ({:.2} a call, {:.0} \
         transitions moved together), {:.0} held-barrier lock takes",
        if on() { "on" } else { "count" },
        n[LEGACY_CALLS],
        n[GROUP_CALLS],
        n[BARRIERS],
        n[ALLOCATIONS],
        n[STATE_LOCKS],
        n[STATE_LOCKS] / calls,
        n[TEXTURE_LOCKS],
        n[TEXTURE_LOCKS] / calls,
        n[BATCHED],
        n[HELD_LOCKS],
    );
}
