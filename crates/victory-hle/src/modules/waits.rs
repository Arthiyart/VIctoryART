//! The title's `Sleep` (`api-ms-win-core-synch-*`, the only set the title
//! and its DLLs import it from), served here only with `VICTORY_SPIN_PARK=1`
//! (off by default: without it the import binds to the host's `Sleep` as
//! before and this module serves nothing).
//!
//! With it, a `Sleep(0)` poll that [`SPIN0_FREE`] yields in a row did not
//! answer sleeps 1 ms instead: a `Sleep(0)` entered less than [`WORK_GAP`]
//! after the thread's previous one returned is the same poll (a poll tests a
//! word and sleeps again within a microsecond); a longer gap is work, which
//! starts a new run, so a thread that yields between pieces of work is never
//! parked. The title polls with `Sleep(0)` where its render thread ends a
//! frame, waiting for a fence word the card's completion writes milliseconds
//! later; until then the loop burns its logical core and slows the other
//! half of the physical core, where recording threads may run. Thirty-two
//! yields are a few tens of microseconds, so a word that lands that soon is
//! seen as before; a parked poll sees it within a timer tick (the process
//! runs at 1 ms timers, `runtime::use_console_timers`; 0.5 ms with
//! `VICTORY_TIMER_HALF_MS=1`), as the title's own `Sleep(1)` polls do. Not
//! exact in time (a poll may see its word up to a tick later), so off by
//! default; measure before turning it on.
//!
//! The log says once that it is on, and each second in which a poll parked
//! how many `Sleep(0)`s parked in it and how many were made.
//!
//! From Nesyth/ReVIctory-RT 168dd7a18e (Nesyth, `VICTORY_SPIN_PARK`, on by
//! default there), after larpcity/larp #1657 ("spin park"). Changed from
//! there: off by default, the per-second count, and nothing bound when off.
#![allow(non_snake_case)]

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// How many `Sleep(0)`s of one poll a thread makes before the poll parks.
const SPIN0_FREE: u32 = 32;

/// The gap from a `Sleep(0)`'s return to the thread's next `Sleep(0)` from
/// which the two are not one poll (the thread worked between them).
const WORK_GAP: Duration = Duration::from_micros(10);

/// One thread's run of `Sleep(0)` polls.
#[derive(Clone, Copy)]
struct Spin0 {
    streak: u32,
    returned: Option<Instant>,
}

impl Spin0 {
    /// Whether the `Sleep(0)` entered at `entry` parks.
    fn park(&mut self, entry: Instant) -> bool {
        let worked = self.returned.is_none_or(|returned| entry.saturating_duration_since(returned) >= WORK_GAP);
        if worked {
            self.streak = 0;
        }
        self.streak = self.streak.saturating_add(1);
        self.streak > SPIN0_FREE
    }
}

thread_local! {
    static SPIN0: Cell<Spin0> = const { Cell::new(Spin0 { streak: 0, returned: None }) };
}

/// Whether `VICTORY_SPIN_PARK` (its value) asks for it: `1` (or any value
/// but `0` and empty).
fn asked_of(value: Option<&str>) -> bool {
    value.map(str::trim).is_some_and(|v| !v.is_empty() && v != "0")
}

/// Read once.
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = asked_of(std::env::var("VICTORY_SPIN_PARK").ok().as_deref());
        if on {
            tracing::info!(
                "the title's Sleep(0) polls park for 1 ms after {SPIN0_FREE} yields in a row less than {} us apart \
                 (VICTORY_SPIN_PARK=1; from Nesyth/ReVIctory-RT 168dd7a18e after larpcity/larp #1657)",
                WORK_GAP.as_micros()
            );
        }
        on
    })
}

/// This second's counts: `Sleep(0)`s made, of them parked; when it began
/// (microseconds from [`epoch`]).
static ZEROS: AtomicU64 = AtomicU64::new(0);
static PARKED: AtomicU64 = AtomicU64::new(0);
static SECOND_FROM: AtomicU64 = AtomicU64::new(0);

fn epoch() -> Instant {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    *EPOCH.get_or_init(Instant::now)
}

/// Counts a `Sleep(0)` at `now` (parked or not) and, once a second in which
/// one parked is over, says the second's counts.
fn count(now: Instant, parked: bool) {
    ZEROS.fetch_add(1, Relaxed);
    if parked {
        PARKED.fetch_add(1, Relaxed);
    }
    let us = now.saturating_duration_since(epoch()).as_micros() as u64;
    let from = SECOND_FROM.load(Relaxed);
    if us.saturating_sub(from) < 1_000_000 || SECOND_FROM.compare_exchange(from, us, Relaxed, Relaxed).is_err() {
        return;
    }
    let (zeros, parks) = (ZEROS.swap(0, Relaxed), PARKED.swap(0, Relaxed));
    if parks > 0 {
        let seconds = us.saturating_sub(from) as f64 / 1e6;
        tracing::info!(
            "spin park: {parks} of {zeros} Sleep(0) parked for 1 ms in the last {seconds:.1} s (VICTORY_SPIN_PARK)"
        );
    }
}

pub extern "system" fn Sleep(ms: u32) {
    if ms != 0 {
        host_sleep(ms);
        return;
    }
    let entry = Instant::now();
    let park = SPIN0.with(|cell| {
        let mut spin = cell.get();
        let park = spin.park(entry);
        cell.set(spin);
        park
    });
    count(entry, park);
    host_sleep(u32::from(park));
    let returned = Instant::now();
    SPIN0.with(|cell| {
        let mut spin = cell.get();
        spin.returned = Some(returned);
        cell.set(spin);
    });
}

fn host_sleep(ms: u32) {
    #[cfg(windows)]
    // SAFETY: a plain wait of the calling thread.
    unsafe {
        windows_sys::Win32::System::Threading::Sleep(ms)
    };
    #[cfg(not(windows))]
    std::thread::sleep(Duration::from_millis(u64::from(ms)));
}

pub(crate) fn module() -> crate::HleModule {
    crate::HleModule {
        name: "waits",
        dlls: &["api-ms-win-core-synch-*"],
        // Nothing served when off: `Sleep` binds to the host's.
        exports: if on() { vec![crate::hle_export!(Sleep)] } else { Vec::new() },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_off_unless_asked() {
        assert!(!asked_of(None));
        assert!(!asked_of(Some("0")));
        assert!(!asked_of(Some("")));
        assert!(asked_of(Some("1")));
        assert!(asked_of(Some(" 1 ")));
    }

    #[test]
    fn a_poll_parks_after_32_unanswered_yields_and_work_resets_it() {
        let t0 = Instant::now();
        let mut spin = Spin0 { streak: 0, returned: None };
        for i in 0..SPIN0_FREE {
            assert!(!spin.park(t0), "yield {i} answers");
            spin.returned = Some(t0);
        }
        assert!(spin.park(t0), "the 33rd parks");
        spin.returned = Some(t0);
        assert!(spin.park(t0 + WORK_GAP / 2), "and the next, a little later");
        spin.returned = Some(t0 + WORK_GAP / 2);
        // Work between two calls: a new run.
        assert!(!spin.park(t0 + WORK_GAP * 2));
    }

    /// Off (the tests run without the switch), the module serves nothing, so
    /// `Sleep` still binds to the host.
    #[test]
    fn nothing_is_served_when_off() {
        if std::env::var_os("VICTORY_SPIN_PARK").is_none() {
            assert!(module().exports.is_empty());
        }
    }

    #[test]
    fn sleep_zero_and_one_return() {
        let t = Instant::now();
        for _ in 0..40 {
            Sleep(0);
        }
        Sleep(1);
        assert!(t.elapsed() < Duration::from_secs(5));
    }
}
