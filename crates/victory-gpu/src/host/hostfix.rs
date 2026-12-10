//! Small fixes and checks of round 21, each behind its own switch:
//!
//! - `VICTORY_BURY_CUTOFF` (on unless `0`): retired objects and prelude
//!   batches wait [`super::bury_lag`] finished submissions from the start
//!   too. The cutoff saturated at 0 before, so during the first submissions
//!   of a run anything let go at submission 0 was dropped (or reused) at
//!   once, whatever the lag. From lobomfz/VIctory-xmem 6be2d90 (delacor,
//!   PR #775).
//! - `VICTORY_TILES_AFTER_COPIES` (on unless `0`; `2` also behind the
//!   drawing queue): the tile mappings of a reserved buffer
//!   (`Host::map_buffer_tiles`) go behind what our copy and compute queues
//!   that read or write title memory were sent so far. Their copies touch
//!   other chunks of the same buffers, and D3D12's debug layer calls a
//!   mapping while another queue has work on the resource in the air a race
//!   (message 1047), which larp saw before a page fault on an RX 9070 XT.
//!   From iceboerg00/larp-amd be97eb58 (larp-amd-fix), after
//!   gamingwithhomie/larp 0cf2a35 (vanya890).
//! - The line once a minute for these and for `VICTORY_STATE_DEDUP` (calls
//!   of fixed-function state skipped, `crate::draw`) and the enhanced
//!   barriers with `SYNC_NONE` and an access (`crate::list`,
//!   `VICTORY_BARRIER_STRICT_NONE`).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{ID3D12CommandQueue, ID3D12Fence};

/// Whether the bury cutoff waits for the lag from the start
/// (`VICTORY_BURY_CUTOFF`, on unless `0`).
fn bury_cutoff_on() -> bool {
    crate::toggled!("VICTORY_BURY_CUTOFF")
}

/// Buries and prelude-batch takes held back since the start because fewer
/// than the lag's submissions had finished.
static HELD_AT_START: AtomicU64 = AtomicU64::new(0);

/// The newest submission whose leftovers may go when `finished` have
/// finished, `lag` submissions later: none before `lag` have finished
/// (`strict`), or 0 then (the old way).
pub(super) fn cutoff_for(finished: u64, lag: u64, strict: bool) -> Option<u64> {
    if strict { finished.checked_sub(lag) } else { Some(finished.saturating_sub(lag)) }
}

/// [`cutoff_for`] with the switch, counted.
pub(super) fn cutoff(finished: u64, lag: u64) -> Option<u64> {
    let at = cutoff_for(finished, lag, bury_cutoff_on());
    if at.is_none() {
        HELD_AT_START.fetch_add(1, Relaxed);
    }
    at
}

/// Whether the mappings wait for our other queues: 0 no, 1 the copy and
/// compute queues, 2 the drawing queue as well (`VICTORY_TILES_AFTER_COPIES`).
fn tiles_after() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_TILES_AFTER_COPIES").ok().as_deref().map(str::trim) {
        Some("0") => 0,
        Some("2") => 2,
        _ => 1,
    })
}

/// A fence of one of our queues and the last value signalled on it.
struct Sent(ID3D12Fence, u64);
// SAFETY: D3D12 fences are free-threaded.
unsafe impl Send for Sent {}

/// The fences of the copy and compute queues that touch title memory
/// (the relay's fetch, the fast copy back), each with its last value.
static SENT: Mutex<Vec<Sent>> = Mutex::new(Vec::new());

/// A queue of ours that reads or writes title memory signalled `fence`
/// with `value`, behind that work.
pub(crate) fn sent(fence: &ID3D12Fence, value: u64) {
    if tiles_after() == 0 {
        return;
    }
    let mut sent = SENT.lock().unwrap_or_else(|e| e.into_inner());
    match sent.iter_mut().find(|s| s.0 == *fence) {
        Some(s) => s.1 = s.1.max(value),
        None => sent.push(Sent(fence.clone(), value)),
    }
}

/// Mappings, waits put ahead of them on the mapping queue, microseconds
/// from the mapping to its end on the CPU (all, the most of one), since
/// the last line.
static TILES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Before `UpdateTileMappings` on `queue`: it waits there for what the
/// other queues were sent so far (and for the drawing queue's `drawing`
/// fence at its value, in mode 2). The waits put there.
pub(super) fn tiles_before(queue: &ID3D12CommandQueue, drawing: (&ID3D12Fence, u64)) -> u64 {
    let mode = tiles_after();
    if mode == 0 {
        return 0;
    }
    let mut waits = 0;
    let wait = |fence: &ID3D12Fence, value: u64| -> u64 {
        // SAFETY: live queue and fence; the value was (or is being)
        // signalled behind work already sent, so the wait ends.
        unsafe {
            if value == 0 || fence.GetCompletedValue() >= value {
                return 0;
            }
            match queue.Wait(fence, value) {
                Ok(()) => 1,
                Err(e) => {
                    tracing::warn!(error = %e, "the tile mappings could not wait for another queue (VICTORY_TILES_AFTER_COPIES)");
                    0
                }
            }
        }
    };
    for s in SENT.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        waits += wait(&s.0, s.1);
    }
    if mode == 2 {
        waits += wait(drawing.0, drawing.1);
    }
    waits
}

/// A mapping started at `started` is done on the CPU's side, `waits` put
/// ahead of it.
pub(super) fn tiles_done(started: std::time::Instant, waits: u64) {
    let us = started.elapsed().as_micros() as u64;
    TILES[0].fetch_add(1, Relaxed);
    TILES[1].fetch_add(waits, Relaxed);
    TILES[2].fetch_add(us, Relaxed);
    TILES[3].fetch_max(us, Relaxed);
}

/// The line, once a minute (from the frame-rate lines).
pub(super) fn line() {
    static AT: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    {
        let mut at = AT.lock().unwrap_or_else(|e| e.into_inner());
        match *at {
            None => {
                *at = Some(std::time::Instant::now());
                return;
            }
            Some(last) if last.elapsed() < std::time::Duration::from_secs(60) => return,
            _ => *at = Some(std::time::Instant::now()),
        }
    }
    let [maps, waits, us, most] = TILES.each_ref().map(|a| a.swap(0, Relaxed));
    let [skipped, calls] = crate::draw::state_dedup_take();
    let [none_access, none_strict] = crate::list::sync_none_take();
    // Round 22: VICTORY_BARRIER_KEEP and VICTORY_CARD_WAIT_BOUND.
    let (barrier_kept, heaps_retired) = (crate::list::barrier_kept_take(), crate::descriptor::heaps_retired_take());
    let [slow_waits, slowest] = super::card_wait::slow_take();
    tracing::info!(
        "last minute: barrier resources kept by their lists {barrier_kept}, card heaps let go after the card {heaps_retired} \
         (VICTORY_BARRIER_KEEP: {}); card waits past 1 s {slow_waits}, longest {slowest} s (VICTORY_CARD_WAIT_BOUND: {})",
        if crate::list::barrier_keep_on() { "on" } else { "off" },
        if super::card_wait::bound() { "on" } else { "off" },
    );
    tracing::info!(
        "last minute: {maps} tile mappings of reserved buffers, {waits} waits for our other queues put ahead of them, {} us a \
         mapping, at most {most} (VICTORY_TILES_AFTER_COPIES: {}); fixed-function state calls skipped as unchanged {skipped} of \
         {calls} (VICTORY_STATE_DEDUP: {}); enhanced barrier records with SYNC_NONE and an access {none_access}, {none_strict} \
         of them kept as a card-wide barrier (VICTORY_BARRIER_STRICT_NONE: {}); buries held for the lag at the start since \
         the start {} (VICTORY_BURY_CUTOFF: {})",
        us.checked_div(maps).unwrap_or(0),
        ["off", "copy and compute queues", "copy, compute and drawing queues"][usize::from(tiles_after())],
        if crate::draw::state_dedup() { "on" } else { "off" },
        if crate::list::strict_none() { "on" } else { "off" },
        HELD_AT_START.load(Relaxed),
        if bury_cutoff_on() { "on" } else { "off" },
    );
}

#[cfg(test)]
mod tests {
    use super::cutoff_for;

    /// Nothing goes before the lag's submissions have finished; then the
    /// oldest go first. The old way gave 0 at once. After delacor's
    /// `retirement_waits_for_the_initial_submission_lag` (lobomfz/VIctory-xmem
    /// 6be2d90).
    #[test]
    fn retirement_waits_for_the_initial_submission_lag() {
        let lag = 64;
        assert_eq!(cutoff_for(0, lag, true), None);
        assert_eq!(cutoff_for(lag - 1, lag, true), None);
        assert_eq!(cutoff_for(lag, lag, true), Some(0));
        assert_eq!(cutoff_for(lag + 1, lag, true), Some(1));
        // No lag: everything finished may go.
        assert_eq!(cutoff_for(0, 0, true), Some(0));
        assert_eq!(cutoff_for(7, 0, true), Some(7));
        // The old way (`VICTORY_BURY_CUTOFF=0`).
        assert_eq!(cutoff_for(0, lag, false), Some(0));
        assert_eq!(cutoff_for(lag - 1, lag, false), Some(0));
    }
}
