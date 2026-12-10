//! Card waits bounded (`VICTORY_CARD_WAIT_BOUND`, on unless `0`; `=0` waits
//! for ever as before). From ReTerryDavis/ReVIctory 42af25e (SovietBearz0r,
//! after larp #3372).
//!
//! A wait on a card's completion event with no time limit sits for ever once
//! the device is removed, and the title's own watchdog then ends the run with
//! no reason. Here the event is waited for 1 s at a time; between the waits
//! the device is asked whether it was removed, and a wait that passes 60 s is
//! taken for a hang. Both end the run through [`super::fail`], which writes
//! the removal reason and the debug layer's first error in the crash log.
//! Waits that took longer than a second are counted on `hostfix`'s line once
//! a minute.
//!
//! While the host is still being made (`HOST` not set yet), nothing is asked
//! and nothing is bounded: `fail` would ask for the host and wait on itself.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Foundation::{HANDLE, WAIT_EVENT, WAIT_OBJECT_0, WAIT_TIMEOUT};
use windows::Win32::System::Threading::{INFINITE, WaitForSingleObject};

/// Seconds without completion after which a wait is taken for a hang.
const GIVE_UP_S: u32 = 60;

/// Waits that took longer than a second since the last line, and the
/// longest of them (s).
static SLOW: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(super) fn bound() -> bool {
    crate::toggled!("VICTORY_CARD_WAIT_BOUND")
}

/// Waits for `event`, set by a fence of the host's card. Returns what the wait
/// returned (`WAIT_OBJECT_0` when the event came); with the bound on, any
/// other end has already ended the run.
///
/// # Safety
/// `event` is a live event handle the caller owns for the whole wait.
pub(crate) unsafe fn wait(event: HANDLE) -> WAIT_EVENT {
    if !bound() {
        // SAFETY: the caller's event.
        return unsafe { WaitForSingleObject(event, INFINITE) };
    }
    let mut seconds = 0u32;
    loop {
        // SAFETY: the caller's event.
        let r = unsafe { WaitForSingleObject(event, 1000) };
        if r == WAIT_OBJECT_0 {
            if seconds > 0 {
                SLOW[0].fetch_add(1, Relaxed);
                SLOW[1].fetch_max(u64::from(seconds), Relaxed);
            }
            return r;
        }
        let Some(Some(host)) = super::HOST.get() else {
            // The host is being made: wait as before.
            if r == WAIT_TIMEOUT {
                continue;
            }
            return r;
        };
        if r != WAIT_TIMEOUT {
            super::fail(format_args!("waiting for the card failed ({r:?})"));
        }
        seconds += 1;
        // SAFETY: a plain query on this process's device.
        if let Err(e) = unsafe { host.device.GetDeviceRemovedReason() } {
            super::fail(format_args!("the card was removed while waiting for it ({e})"));
        }
        if seconds == 5 {
            tracing::warn!("card wait: no completion after 5 s, still waiting (VICTORY_CARD_WAIT_BOUND)");
        }
        if seconds >= GIVE_UP_S {
            super::fail(format_args!("the card did not finish in {seconds} s (VICTORY_CARD_WAIT_BOUND)"));
        }
    }
}

/// Waits past a second since the last call, and the longest (s).
pub(super) fn slow_take() -> [u64; 2] {
    SLOW.each_ref().map(|a| a.swap(0, Relaxed))
}
