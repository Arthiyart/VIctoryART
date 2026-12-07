//! `VICTORY_SEGMENT_TIGHT=<pct>`: the reaction to the PC's memory shared
//! with the card (the NON_LOCAL segment group) running short. Off unless
//! set to a percent (1..=100); unset, `0` or anything else: off, nothing is
//! sampled, no clock is read, nothing changes.
//!
//! From ReTerryDavis/ReVIctory 6096c210ba (SovietBearz0r,
//! `VICTORY_SEGMENT_TIGHT`), itself from crossducking/RAZDA4A-XEN (Wave 14,
//! `shared_tight`); both GPL-3.0. Adapted to this tree by hand.
//!
//! Why. Windows caps the shared segment at half of the PC's RAM (7.9 GiB on
//! a 16 GiB PC). Upload, shared and read-back buffers live there, and so does
//! what the system moves off a full card. The command allocators of every
//! submission in the air hold their command memory there too until they are
//! reset. When it fills, the next allocation fails with `E_OUTOFMEMORY`, and
//! a host list that cannot grow its allocator does not close: "a host command
//! list did not close (0x8007000E)", the crash of long sessions. The budget is
//! read already (`Host::video_memory`), but nothing reacted to it.
//!
//! What it does. Armed, the shared group is looked at at most every 100 ms
//! ([`SAMPLE_MS`]) when a submission is sent ahead (`Host::send_late`). Above
//! `pct` of its budget it is tight, and it stays tight until the use falls
//! below `pct - 10` (one sample either way cannot flap it). While tight, at
//! most once per 250 ms ([`REACT_MS`]) and never twice for one submission:
//! the idle host lists past a warm reserve of 16 go with their command
//! allocators (`crate::list::trim_idle_now`), the preludes no list holds go
//! (`trim_preludes`), and the flights in the air are settled, so their
//! allocators are reset and their command memory can be used again. The
//! submissions between two reactions still pipeline.
//!
//! Upstream trims the idle lists and preludes on every submission while
//! tight and rate-limits only the settle; here both share the 250 ms window,
//! so the pool is not emptied and made anew 17 times a frame (each new list
//! is a new allocator, which is the memory this tries to give back).
//!
//! What shows the effect: a line when the group turns tight or recovers (with
//! the shared MB and budget), and on recovery and every 10 s while tight,
//! what the reaction did: settles, lists and preludes let go.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// How often the shared group is looked at while armed.
pub(super) const SAMPLE_MS: u64 = 100;

/// While tight, the reaction runs at most once in this many milliseconds,
/// and never twice for one submission.
pub(super) const REACT_MS: u64 = 250;

/// How often the reaction's counts are said while tight.
const SAY_MS: u64 = 10_000;

/// What the reaction did since the start: reactions (settles), idle lists
/// and preludes let go, tight spells.
static DONE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The numbers `Host::video_memory` gives, in bytes: the card's own budget
/// and use, then the PC's memory shared with it. The reaction looks at the
/// last two.
pub(super) type VideoMemory = [u64; 4];

/// The percent of `VICTORY_SEGMENT_TIGHT` from the variable's text: `None`
/// unless it is 1..=100. Unset, `0`, and anything else (a negative, `92.0`,
/// `101`, `abc`) leave the reaction off.
pub(super) fn pct(raw: Option<&str>) -> Option<u8> {
    raw?.trim().parse::<u8>().ok().filter(|&pct| (1..=100).contains(&pct))
}

/// This process's state, `None` unless the variable arms it; the text is
/// read once.
fn state() -> Option<&'static Mutex<SegmentTight>> {
    static STATE: OnceLock<Option<Mutex<SegmentTight>>> = OnceLock::new();
    STATE
        .get_or_init(|| {
            let raw = std::env::var("VICTORY_SEGMENT_TIGHT").ok();
            let armed = pct(raw.as_deref());
            if let Some(pct) = armed {
                tracing::info!(
                    pct,
                    "shared GPU memory (NON_LOCAL): above {pct}% of its budget the idle lists and preludes go and the flights are settled, at most every {REACT_MS} ms (VICTORY_SEGMENT_TIGHT)"
                );
            }
            armed.map(|pct| Mutex::new(SegmentTight::new(pct)))
        })
        .as_ref()
}

/// The reaction's state: the percent it was armed at, whether the last
/// sample found the group tight, when it last sampled, the last submission
/// it reacted for and when, and when it last said its counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SegmentTight {
    pct: u8,
    tight: bool,
    sampled: Option<u64>,
    reacted: Option<(u64, u64)>,
    said: u64,
}

impl SegmentTight {
    pub(super) const fn new(pct: u8) -> Self {
        Self { pct, tight: false, sampled: None, reacted: None, said: 0 }
    }

    pub(super) const fn is_tight(&self) -> bool {
        self.tight
    }

    /// Whether a sample is due at `now`: [`SAMPLE_MS`] after the last.
    pub(super) fn due(&self, now: u64) -> bool {
        self.sampled.is_none_or(|last| now >= last.saturating_add(SAMPLE_MS))
    }

    /// Takes the numbers `Host::video_memory` gave at `now` and says whether
    /// the shared group is over its line, with hysteresis: while tight it
    /// must fall below `pct - 10` of the budget to recover. `None` when no
    /// sample is due (the last answer stands); a budget of zero, which the
    /// adapter may not give, changes nothing.
    pub(super) fn sample(&mut self, now: u64, [_, _, budget, used]: VideoMemory) -> Option<bool> {
        if !self.due(now) {
            return None;
        }
        self.sampled = Some(now);
        if budget > 0 {
            let line = if self.tight { self.pct.saturating_sub(10) } else { self.pct };
            self.tight = u128::from(used) * 100 > u128::from(budget) * u128::from(line);
        }
        Some(self.tight)
    }

    /// Whether the reaction may run now, for the submission numbered
    /// `batch`: only while tight, at most once per [`REACT_MS`] and never
    /// twice for one submission. Takes the slot when it says yes.
    pub(super) fn react(&mut self, now: u64, batch: u64) -> bool {
        if !self.tight {
            return false;
        }
        if let Some((last_batch, last_at)) = self.reacted
            && (batch == last_batch || now < last_at.saturating_add(REACT_MS))
        {
            return false;
        }
        self.reacted = Some((batch, now));
        true
    }
}

/// Before a submission is sent ahead: whether the shared group is tight,
/// sampled at most every [`SAMPLE_MS`] (`memory` asks the adapter, only when
/// a sample is due). `false` at once when the reaction is not armed.
pub(super) fn tight(memory: impl FnOnce() -> Option<VideoMemory>) -> bool {
    let Some(state) = state() else {
        return false;
    };
    let mut state = state.lock().unwrap_or_else(|e| e.into_inner());
    let now = super::now_ms();
    if !state.due(now) {
        return state.is_tight();
    }
    let Some(vram) = memory() else {
        return state.is_tight();
    };
    let was = state.is_tight();
    let Some(tight) = state.sample(now, vram) else {
        return state.is_tight();
    };
    if tight != was {
        let line = if tight { state.pct } else { state.pct.saturating_sub(10) };
        if tight {
            DONE[3].fetch_add(1, Ordering::Relaxed);
        }
        tracing::info!(
            tight,
            shared_mb = vram[3] >> 20,
            shared_budget_mb = vram[2] >> 20,
            card_mb = vram[1] >> 20,
            card_budget_mb = vram[0] >> 20,
            threshold_pct = line,
            "shared GPU memory (NON_LOCAL) {} {line}% of its budget (VICTORY_SEGMENT_TIGHT); {}",
            if tight { "above" } else { "back under" },
            if tight { "idle lists and preludes go, flights are settled".to_owned() } else { said() }
        );
        state.said = now;
    } else if tight && now >= state.said.saturating_add(SAY_MS) {
        state.said = now;
        tracing::info!(
            shared_mb = vram[3] >> 20,
            shared_budget_mb = vram[2] >> 20,
            "shared GPU memory (NON_LOCAL) still tight (VICTORY_SEGMENT_TIGHT); {}",
            said()
        );
    }
    tight
}

/// What the reaction did since the start, for its lines.
fn said() -> String {
    let [settles, lists, preludes, spells] = [0, 1, 2, 3].map(|i| DONE[i].load(Ordering::Relaxed));
    format!(
        "since the start: {spells} tight spells, {settles} reactions (flights settled), {lists} idle lists and {preludes} preludes let go"
    )
}

/// While [`tight`]: whether the reaction runs for the submission numbered
/// `batch` (at most once per [`REACT_MS`], never twice for one submission).
/// When it does, the idle lists past the warm reserve and the preludes no
/// list holds are let go here; the caller settles the flights.
pub(super) fn react(batch: u64) -> bool {
    let Some(state) = state() else {
        return false;
    };
    if !state.lock().unwrap_or_else(|e| e.into_inner()).react(super::now_ms(), batch) {
        return false;
    }
    DONE[0].fetch_add(1, Ordering::Relaxed);
    DONE[1].fetch_add(crate::list::trim_idle_now() as u64, Ordering::Relaxed);
    DONE[2].fetch_add(super::trim_preludes() as u64, Ordering::Relaxed);
    true
}

#[cfg(test)]
mod tests {
    use super::{SegmentTight, pct};

    /// Strictly opt-in: unset, `0`, or anything not 1..=100 leaves it off.
    #[test]
    fn off_unless_set_to_a_percent() {
        for raw in [None, Some(""), Some("0"), Some("00"), Some("101"), Some("-1"), Some("abc"), Some("92.0"), Some("92 %")] {
            assert_eq!(pct(raw), None, "{raw:?} does not arm it");
        }
        for (raw, want) in [(Some("1"), 1), (Some("85"), 85), (Some("92"), 92), (Some(" 100 "), 100)] {
            assert_eq!(pct(raw), Some(want), "{raw:?}");
        }
    }

    /// Tight above 92%, back only below 82%; samples at most every 100 ms;
    /// a budget of zero changes nothing.
    #[test]
    fn tightens_and_recovers_with_hysteresis() {
        let budget = 1000;
        let mut state = SegmentTight::new(92);
        assert_eq!(state.sample(0, [0, 0, budget, 919]), Some(false));
        assert_eq!(state.sample(50, [0, 0, budget, 999]), None, "not due yet");
        assert_eq!(state.sample(100, [0, 0, budget, 921]), Some(true));
        assert_eq!(state.sample(200, [0, 0, budget, 829]), Some(true), "above 82: still tight");
        assert_eq!(state.sample(300, [0, 0, budget, 819]), Some(false), "below 82: recovered");
        assert_eq!(state.sample(400, [0, 0, budget, 950]), Some(true));
        assert_eq!(state.sample(500, [0, 0, 0, 0]), Some(true), "no budget: unchanged");
        assert_eq!(state.sample(600, [0, 0, budget, 919]), Some(true), "still latched down to 82");
    }

    /// At most once per window, never twice for one submission, only while
    /// tight.
    #[test]
    fn the_reaction_is_rate_limited() {
        let mut state = SegmentTight::new(92);
        assert!(!state.react(0, 1), "not tight");
        assert_eq!(state.sample(0, [0, 0, 1000, 921]), Some(true));
        assert!(state.react(1_000, 7), "the first after the crossing");
        assert!(!state.react(1_001, 8), "inside the window");
        assert!(!state.react(1_249, 8), "inside the window");
        assert!(state.react(1_250, 8), "the window has passed");
        assert!(!state.react(2_000, 8), "never twice for one submission");
        assert!(state.react(2_000, 9), "a newer submission after the window");
        let mut state = SegmentTight::new(92);
        assert_eq!(state.sample(0, [0, 0, 1000, 921]), Some(true));
        let reacted = (0..10).filter(|i| state.react(3_000 + i * 10, 100 + i)).count();
        assert_eq!(reacted, 1, "ten submissions in one window: one reaction");
    }
}
