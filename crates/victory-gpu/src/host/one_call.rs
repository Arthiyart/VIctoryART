//! Fewer `ExecuteCommandLists` calls per submission (`VICTORY_ONE_CALL=<n>`;
//! off by default, unset or 0).
//!
//! Why. The GPU split of a walking frame (runs t42-check, t43) gave "gaps
//! between a submission's lists" 2.8 to 3.4 ms a frame over ~293 lists and
//! preludes, ~10 us a list, where the card bench had measured ~1 us for a
//! list boundary. `card_bench_boundaries` (in `card_bench.rs`, the card
//! otherwise idle, RX 9070 XT) priced each thing a boundary of ours carries,
//! in us per boundary above one list:
//!
//! - a list each, in one call: 1.0-1.1;
//! - with the GPU profile's stamps (a stamp first, a stamp and its resolve
//!   last): 1.9-2.1 (the resolve is the extra ~1 us; the split's own cost);
//! - both descriptor heaps set again at each list's start: 1.0-1.1 (free);
//! - a transition there and back at each end: 2.0-2.2;
//! - each list in a call of its own: 22.5-25.4, the same with ~10 ms of work
//!   queued ahead (every call on the queue before the card reaches it: the
//!   card's own cost, not the CPU's); calls of 5 lists: 3.7-4.3;
//! - one call, a full flush (an aliasing and a UAV barrier of any resource)
//!   at each list's end, the work queued ahead: 1.6.
//!
//! So the list boundaries themselves (~1-2 us each, ~0.5 ms a frame) are not
//! where the gaps go: a call boundary costs ~22 us on the card where a full
//! flush inside a call costs ~0.6 us more than a plain list boundary, and a
//! submission is cut into calls at two kinds of places:
//!
//! - in front of the compare of the copies in the card's memory
//!   (`calls_with_compare`): the compare reads the title's buffers as shader
//!   resources, which a title's list of the same call may have taken into a
//!   write state by promotion (the debug layer's message 538);
//! - between the title's submissions joined into one (`VICTORY_JOIN_PARTS`):
//!   each part kept a call of its own.
//!
//! What it does. `=1`: the compare stays in the call of the submission's last
//! lists, behind a full flush recorded at its start (an aliasing barrier of
//! any resource and a UAV barrier of any, beside the UAV barrier it always
//! had). `=2`: also the joined parts go in one call, a flush list (the same
//! two barriers, recorded once, reused once its fence passed) where each part
//! began.
//!
//! Why the bytes are kept. A call boundary does two things: the card waits
//! for everything before it and its caches are written back and invalidated
//! (what the full flush does: an aliasing barrier of `NULL`s says any
//! resource may now be another), and resources promoted from the common state
//! in the call decay back to it. Decay has no effect on a buffer's bytes (a
//! buffer has no layout), nor on a texture's: a texture is promoted only to
//! states whose layout is the common one, which is why it can decay for free.
//! What changes is the runtime's bookkeeping of the legacy states: a buffer a
//! title's list copied into, read by the compare in the same call, is what
//! the debug layer's message 538 names. With the debug layer on
//! (`VICTORY_D3D12_DEBUG`), leave this off. Risk: a driver that tracks legacy
//! buffer states itself and acts on them; and, for `=2`, a texture a part
//! took by promotion that the next part names with a barrier from the common
//! state (same layout, a debug-layer message, no change on the card as
//! above).
//!
//! The effect: the frame line's "calls to the queue" (calls and lists per
//! frame, the cuts left out by kind), and the GPU split's gaps.

use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

/// `VICTORY_ONE_CALL`: 0 off; 1 the compare in its submission's last call;
/// 2 also the joined parts in one call.
pub(crate) fn level() -> u32 {
    static LEVEL: OnceLock<u32> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        let level = parse(std::env::var("VICTORY_ONE_CALL").ok().as_deref());
        if level > 0 {
            tracing::info!(
                "fewer calls to the queue (VICTORY_ONE_CALL={level}): the compare of the card copies stays in its submission's last call behind a full flush{}",
                if level >= 2 { "; the joined parts of a submission go in one call, a flush list where each began" } else { "" }
            );
        }
        level
    })
}

fn parse(v: Option<&str>) -> u32 {
    v.and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(0).min(2)
}

/// Since the last line: calls to the queue for submissions, lists in them,
/// compares that kept their call, parts' cuts left out, cuts kept for want
/// of a flush list.
static STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const CALLS: usize = 0;
const LISTS: usize = 1;
const COMPARES: usize = 2;
const PARTS: usize = 3;
const KEPT: usize = 4;

/// A call of `lists` lists was made for a submission.
pub(crate) fn called(lists: usize) {
    STATS[CALLS].fetch_add(1, Ordering::Relaxed);
    STATS[LISTS].fetch_add(lists as u64, Ordering::Relaxed);
}

/// The compare kept its submission's call (`=1`).
pub(crate) fn compare_kept_call() {
    STATS[COMPARES].fetch_add(1, Ordering::Relaxed);
}

/// The full flush the compare begins with at `=1`, beside its UAV barrier:
/// an aliasing barrier of any resource.
pub(crate) fn any_aliasing() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                pResourceBefore: std::mem::ManuallyDrop::new(None),
                pResourceAfter: std::mem::ManuallyDrop::new(None),
            }),
        },
    }
}

/// A UAV barrier of any resource.
pub(crate) fn any_uav() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }),
        },
    }
}

/// The flush lists: each recorded once (the two barriers) and closed, with
/// the fence value of the last submission that named it; one is named again
/// only once its value passed, and never twice in one call.
struct Pool {
    allocator: ID3D12CommandAllocator,
    lists: Vec<(ID3D12CommandList, u64)>,
}

// SAFETY: D3D12 objects (free-threaded), used under the pool's lock.
unsafe impl Send for Pool {}

static POOL: Mutex<Option<Pool>> = Mutex::new(None);

/// At most so many flush lists (a joined submission has at most
/// `VICTORY_JOIN_PARTS` parts, a few submissions are in flight).
const MOST: usize = 256;

/// A flush list for a submission that signals `fence`, `completed` the
/// fence's value now (`None`: none could be made; the cut stays).
fn take(device: &ID3D12Device, completed: u64, fence: u64) -> Option<ID3D12CommandList> {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    if pool.is_none() {
        // SAFETY: plain object creation.
        let allocator: ID3D12CommandAllocator = unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.ok()?;
        *pool = Some(Pool { allocator, lists: Vec::new() });
    }
    let pool = pool.as_mut()?;
    if let Some((list, at)) = pool.lists.iter_mut().find(|(_, at)| *at <= completed) {
        *at = fence;
        return Some(list.clone());
    }
    if pool.lists.len() >= MOST {
        return None;
    }
    // SAFETY: the pool's allocator records one list at a time (under the
    // lock), never reset: each list is recorded once and kept.
    let list = unsafe {
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &pool.allocator, None).ok()?;
        list.ResourceBarrier(&[any_aliasing(), any_uav()]);
        list.Close().ok()?;
        list.cast::<ID3D12CommandList>().ok()?
    };
    pool.lists.push((list.clone(), fence));
    Some(list)
}

/// With `=2`: the parts' cuts `cuts` (places in `lists`, in order) left out,
/// a flush list put in at each; the compare's place `compare` moves on. The
/// cuts that stay: none, or those from the first one no flush list could be
/// had for.
pub(crate) fn join_parts(
    device: &ID3D12Device,
    completed: u64,
    fence: u64,
    lists: &mut Vec<Option<ID3D12CommandList>>,
    cuts: Vec<usize>,
    compare: &mut Option<usize>,
) -> Vec<usize> {
    if level() < 2 || cuts.is_empty() {
        return cuts;
    }
    let mut flushes = Vec::with_capacity(cuts.len());
    for _ in &cuts {
        match take(device, completed, fence) {
            Some(list) => flushes.push(list),
            None => break,
        }
    }
    STATS[PARTS].fetch_add(flushes.len() as u64, Ordering::Relaxed);
    STATS[KEPT].fetch_add((cuts.len() - flushes.len()) as u64, Ordering::Relaxed);
    put_at_cuts(lists, &cuts, flushes, compare)
}

/// `flushes` put in at the first of `cuts` (places in `lists`, in order),
/// one each; the cuts left (moved on) are given back, `compare` moved on.
fn put_at_cuts<T>(lists: &mut Vec<Option<T>>, cuts: &[usize], flushes: Vec<T>, compare: &mut Option<usize>) -> Vec<usize> {
    let joined = flushes.len().min(cuts.len());
    for (i, (&cut, flush)) in cuts.iter().zip(flushes).enumerate() {
        // (Each earlier one moved this place on by one.)
        lists.insert(cut + i, Some(flush));
    }
    *compare = compare.map(|c| c + cuts[..joined].iter().filter(|&&cut| cut <= c).count());
    cuts[joined..].iter().map(|cut| cut + joined).collect()
}

/// The frame-rate line: calls and lists per frame, and what was left out.
pub(crate) fn line(frames: f64) {
    let [calls, lists, compares, parts, kept] = std::array::from_fn(|i| STATS[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if calls == 0.0 || (level() == 0 && !super::gpuprof::on()) {
        return;
    }
    tracing::info!(
        "calls to the queue for submissions per frame: {calls:.1} calls of {lists:.0} lists ({:.1} a call); left out (VICTORY_ONE_CALL={}): {compares:.1} in front of a compare, {parts:.1} between joined parts ({kept:.1} kept for want of a flush list)",
        if calls > 0.0 { lists / calls } else { 0.0 },
        level(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_reads_a_level() {
        assert_eq!(parse(None), 0);
        assert_eq!(parse(Some("0")), 0);
        assert_eq!(parse(Some("1")), 1);
        assert_eq!(parse(Some(" 2 ")), 2);
        assert_eq!(parse(Some("7")), 2);
        assert_eq!(parse(Some("x")), 0);
    }

    /// A flush in front of each part's first list, the compare moved by
    /// those before it; the cuts with no flush stay, moved on.
    #[test]
    fn flushes_go_where_the_parts_began() {
        let mut lists: Vec<Option<u32>> = (0..6).map(Some).collect();
        let mut compare = Some(5);
        let left = put_at_cuts(&mut lists, &[2, 4], vec![100, 101], &mut compare);
        assert!(left.is_empty());
        assert_eq!(lists, [0, 1, 100, 2, 3, 101, 4, 5].map(Some));
        assert_eq!(compare, Some(7));
        assert_eq!(lists[7], Some(5));

        let mut lists: Vec<Option<u32>> = (0..6).map(Some).collect();
        let mut compare = None;
        let left = put_at_cuts(&mut lists, &[1, 3, 5], vec![100], &mut compare);
        assert_eq!(lists, [0, 100, 1, 2, 3, 4, 5].map(Some));
        assert_eq!(left, [4, 6]);
        assert_eq!(lists[4], Some(3));
        assert_eq!(lists[6], Some(5));
        assert_eq!(compare, None);
    }
}
