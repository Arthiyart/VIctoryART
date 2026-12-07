//! The pipeline workers and the PC's memory: how many there are by its RAM,
//! and a brake on pipelines no draw asked for while little is left to commit.
//! Both off unless asked.
//!
//! - `VICTORY_PIPELINE_WORKERS_BY_RAM=1` (off by default): the default worker
//!   count ([`super::worker_count`] without `VICTORY_PIPELINE_WORKERS`) is
//!   capped by the PC's installed RAM ([`memory_cap`]): 16 GiB or less, 4
//!   workers; 24 or less, 6; 32 or less, 12; 64 or less, 16; more, 24 (never
//!   above our share of the processors, never under 2). A count asked with
//!   `VICTORY_PIPELINE_WORKERS` is never capped. On the i7-14700F (28 logical
//!   processors) the default is 16 workers; with 16 GB it becomes 4.
//!   From ReTerryDavis/ReVIctory e73ffbed44 (SovietBearz0r, "size pipeline
//!   workers by processors and RAM"), after gamingwithhomie/larp e168b47bd0
//!   (gamingwithhomie, its `default_workers_for` and `memory_cap`; larp's
//!   larger count while the title is held at its menu is not taken, as in
//!   ReVIctory: nothing here says the title is held).
//!
//!   Why: a driver compile holds hundreds of MB of working set while it runs
//!   (400-600 MB each upstream). Sixteen at once on a 16 GB PC whose RAM is
//!   98 % in use (round-2 profile: ~200 MB free, ~1000 pages read from disk
//!   per frame) is several GB the title's own memory is paged out for, and
//!   what is paged out comes back as hard faults on the title's and our
//!   threads for minutes after. The pipelines no draw waits for are made later
//!   with fewer workers; those a draw asks for go first as before.
//!
//! - `VICTORY_PIPELINE_COMMIT_BRAKE=1` (off by default): while less than
//!   [`BRAKE_LOW`] (6 GiB) is left to commit on the PC (`GlobalMemoryStatusEx`'s
//!   `ullAvailPageFile`), the workers take no pipeline that was only started
//!   early (none a draw or a pass over the screen asked for), until
//!   [`BRAKE_HIGH`] (10 GiB) is left again, for at most [`BRAKE_FOR`] (60 s)
//!   at a time; after that they go on until enough is left again. Pipelines a
//!   draw asks for are made at once all the while: nothing is drawn later for
//!   it. What is made is on disk, so a run that ends meanwhile loses nothing.
//!   From VGLALALA/ReVictory-RDNA3 c7325fa0f5 (Sting Zhang,
//!   `LARP_PIPELINE_COMMIT_BRAKE`, on by default there; its issue #97: a run
//!   committed ~120 GB while pipelines were made at the start, then a failed
//!   allocation ended it). Changed from there: upstream counts how far the
//!   page files can still grow; here only today's commit limit is counted,
//!   so on a PC whose page file grows the brake may hold longer than needed
//!   (60 s at most a time). Upstream holds every worker while any pipeline is
//!   only queued and none asked for; here a worker keeps taking those asked
//!   for while the early ones are held.
//!
//! What shows the effect: the `pipeline workers` line at the first pipeline
//! (`workers`, `processors`, `ram_gib`, `by_ram`), and the brake's own lines
//! when it engages, lets go or gives up (seconds held, early pipelines left).

use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

const GIB: u64 = 1 << 30;

/// `VICTORY_PIPELINE_WORKERS_BY_RAM` (on with any value but `0`; off unset).
pub(super) fn by_ram() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_WORKERS_BY_RAM").is_some_and(|v| v != "0"))
}

/// The PC's installed RAM in whole GiB, rounded down (a PC sold with 16 GiB
/// reports 15), `None` if it cannot be read.
pub(super) fn total_ram_gib() -> Option<u64> {
    static GIB_NOW: OnceLock<Option<u64>> = OnceLock::new();
    *GIB_NOW.get_or_init(|| crate::residency::memory_status().filter(|s| s.ullTotalPhys > 0).map(|s| s.ullTotalPhys / GIB))
}

/// The most workers a PC's installed RAM lets compile at once (upstream's
/// thresholds). Unreadable RAM counts as a modest PC (8), not as unlimited.
pub(super) fn memory_cap(total_ram_gib: Option<u64>) -> usize {
    match total_ram_gib {
        Some(gb) if gb <= 16 => 4,
        Some(gb) if gb <= 24 => 6,
        Some(gb) if gb <= 32 => 12,
        Some(gb) if gb <= 64 => 16,
        Some(_) => 24,
        None => 8,
    }
}

/// `share` (our share of the processors) capped by [`memory_cap`], never
/// raised by it and never under 2.
pub(super) fn capped(share: usize, total_ram_gib: Option<u64>) -> usize {
    share.min(memory_cap(total_ram_gib)).max(2)
}

/// Under this much left to commit the brake engages.
pub(super) const BRAKE_LOW: u64 = 6 * GIB;
/// It lets go once this much is left again.
pub(super) const BRAKE_HIGH: u64 = 10 * GIB;
/// It holds at most this long at a time.
pub(super) const BRAKE_FOR: Duration = Duration::from_secs(60);
/// The commit left is looked at no more often than this.
const SAMPLE_EVERY: Duration = Duration::from_millis(250);

/// `VICTORY_PIPELINE_COMMIT_BRAKE` (on with any value but `0`; off unset).
pub(super) fn brake_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_COMMIT_BRAKE").is_some_and(|v| v != "0"))
}

/// The brake: since when it holds (`None`: it does not), whether its time ran
/// out (it lets the workers go on until enough is left again).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Brake {
    pub since: Option<Instant>,
    pub gave_up: bool,
}

/// What changed at a step of the brake, to be said in the log.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Change {
    Engaged,
    Released(Duration),
    GaveUp,
}

impl Brake {
    /// The brake after a sample of `left` bytes to commit at `now`: whether
    /// it holds the early pipelines, and what changed.
    pub(super) fn step(&mut self, left: u64, now: Instant) -> (bool, Option<Change>) {
        match (self.since, self.gave_up) {
            (None, _) if left < BRAKE_LOW => {
                *self = Self { since: Some(now), gave_up: false };
                (true, Some(Change::Engaged))
            }
            (None, _) => (false, None),
            (Some(since), gave_up) if left >= BRAKE_HIGH => {
                *self = Self::default();
                (false, (!gave_up).then(|| Change::Released(now.saturating_duration_since(since))))
            }
            (Some(_), true) => (false, None),
            (Some(since), false) if now.saturating_duration_since(since) >= BRAKE_FOR => {
                self.gave_up = true;
                (false, Some(Change::GaveUp))
            }
            (Some(_), false) => (true, None),
        }
    }
}

struct State {
    brake: Brake,
    holding: bool,
    sampled: Option<Instant>,
}

static STATE: Mutex<State> = Mutex::new(State {
    brake: Brake { since: None, gave_up: false },
    holding: false,
    sampled: None,
});

/// Whether the workers hold the pipelines only started early now
/// ([`brake_on`]; `early` of them wait). The commit left is sampled at most
/// every [`SAMPLE_EVERY`]; between samples the last answer stands.
pub(super) fn holding(early: usize) -> bool {
    if !brake_on() || early == 0 {
        return false;
    }
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    if state.sampled.is_some_and(|at| now.saturating_duration_since(at) < SAMPLE_EVERY) {
        return state.holding;
    }
    state.sampled = Some(now);
    let Some(left) = crate::residency::memory_status().map(|s| s.ullAvailPageFile) else {
        return state.holding;
    };
    let (hold, change) = state.brake.step(left, now);
    state.holding = hold;
    drop(state);
    let gb = |b: u64| b as f64 / GIB as f64;
    match change {
        Some(Change::Engaged) => tracing::warn!(
            "pipeline workers: {:.1} GB is left to commit on this PC; they make only what draws ask for until {:.0} GB is again, \
             {} s at most ({early} started early wait; VICTORY_PIPELINE_COMMIT_BRAKE)",
            gb(left),
            gb(BRAKE_HIGH),
            BRAKE_FOR.as_secs(),
        ),
        Some(Change::Released(held)) => tracing::info!(
            "pipeline workers: {:.1} GB is left to commit again after {:.1} s held; they go on ({early} started early wait; \
             VICTORY_PIPELINE_COMMIT_BRAKE)",
            gb(left),
            held.as_secs_f32(),
        ),
        Some(Change::GaveUp) => tracing::warn!(
            "pipeline workers: still {:.1} GB left to commit after {} s held; they go on ({early} started early wait; \
             VICTORY_PIPELINE_COMMIT_BRAKE)",
            gb(left),
            BRAKE_FOR.as_secs(),
        ),
        None => {}
    }
    hold
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's thresholds, an unreadable PC as a modest one.
    #[test]
    fn the_memory_cap_follows_upstreams_thresholds() {
        assert_eq!(memory_cap(Some(15)), 4);
        assert_eq!(memory_cap(Some(16)), 4);
        assert_eq!(memory_cap(Some(17)), 6);
        assert_eq!(memory_cap(Some(24)), 6);
        assert_eq!(memory_cap(Some(31)), 12);
        assert_eq!(memory_cap(Some(32)), 12);
        assert_eq!(memory_cap(Some(64)), 16);
        assert_eq!(memory_cap(Some(65)), 24);
        assert_eq!(memory_cap(None), 8);
    }

    /// The cap lowers our share, never raises it, never under 2.
    #[test]
    fn the_cap_only_lowers_the_share() {
        assert_eq!(capped(16, Some(15)), 4, "the i7-14700F with 16 GB");
        assert_eq!(capped(16, Some(31)), 12);
        assert_eq!(capped(8, Some(31)), 8);
        assert_eq!(capped(16, Some(128)), 16);
        assert_eq!(capped(2, Some(8)), 2);
        assert_eq!(capped(1, Some(8)), 2);
    }

    /// Engages under 6 GiB, holds until 10 GiB, gives up after 60 s and then
    /// lets the workers go until 10 GiB is left, and engages again after.
    #[test]
    fn the_brake_holds_between_its_lines_for_a_minute_at_most() {
        let t0 = Instant::now();
        let s = Duration::from_secs;
        let mut b = Brake::default();
        assert_eq!(b.step(7 * GIB, t0), (false, None), "above the low line");
        assert_eq!(b.step(5 * GIB, t0), (true, Some(Change::Engaged)));
        assert_eq!(b.step(8 * GIB, t0 + s(10)), (true, None), "between the lines: still held");
        assert_eq!(b.step(10 * GIB, t0 + s(20)), (false, Some(Change::Released(s(20)))));
        assert_eq!(b.step(8 * GIB, t0 + s(21)), (false, None), "released: only the low line engages");
        assert_eq!(b.step(5 * GIB, t0 + s(30)), (true, Some(Change::Engaged)));
        assert_eq!(b.step(5 * GIB, t0 + s(89)), (true, None));
        assert_eq!(b.step(5 * GIB, t0 + s(90)), (false, Some(Change::GaveUp)));
        assert_eq!(b.step(3 * GIB, t0 + s(200)), (false, None), "given up: no hold until enough is left");
        assert_eq!(b.step(11 * GIB, t0 + s(210)), (false, None), "the release after a give-up is not said");
        assert_eq!(b, Brake::default());
        assert_eq!(b.step(5 * GIB, t0 + s(220)), (true, Some(Change::Engaged)));
    }

    /// Without the switch nothing is held, whatever is left.
    #[test]
    fn no_brake_without_the_switch() {
        if !brake_on() {
            assert!(!holding(100));
        }
        assert!(!holding(0), "nothing early waits: nothing to hold");
    }
}
