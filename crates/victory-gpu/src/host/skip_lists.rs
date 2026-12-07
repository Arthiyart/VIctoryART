//! Host lists with nothing for the card left out of their submissions
//! (`VICTORY_SKIP_EMPTY_LISTS`; off by default).
//!
//! From VGLALALA/ReVictory-RDNA3 f4643bdcb1 (VGLALALA, `LARP_SKIP_EMPTY_LISTS`):
//! on an RX 7900 XTX the card spent ~6 us between lists of one submission,
//! 1.6 ms a frame, most after lists with no draw or dispatch; ~190 of ~290
//! lists a frame were left out, 41.7 -> 44.4 fps. Upstream a list is left out
//! when `HostList::untouched` holds and nothing that orders or counts (a
//! global barrier, a wait, a query) was noted at the places that record one.
//!
//! Here the test is made exact by construction instead of by a list of
//! places: every use of a host list's D3D12 list goes through `rec::Rec`, and
//! every use but the state setters, the close and the reset (which go through
//! `Rec::quiet`) notes the list as having work (`Rec::worked`). A list left
//! out has none, and nothing of the CPU's either (`HostList::untouched`: no
//! steps, uploads, kept objects, texture states, bottom-of-pipe writes,
//! read-backs or depth twins), so its D3D12 list holds state alone. D3D12
//! lists inherit no state from the list before them and leave none to the
//! next, so the card runs exactly the same work without it. What the
//! submission gives besides the list stays: the list's prelude (its own
//! list), the waits of its part (the queue's, between calls), the fence and
//! its signal, its landing (nothing to land).
//!
//! Never left out: the list of our steps (`card_steps`), any list while the
//! close is left for the submission (`VICTORY_PRELUDE_TAIL`: its tail is
//! recorded into it then) or while the GPU profile or the diagnostics'
//! stamps read the lists' timestamps (those record into the list: work
//! anyway).
//!
//! `VICTORY_SKIP_EMPTY_LISTS=check`: nothing left out; the lists that would
//! be are counted, and the lists that hold nothing of the CPU's but recorded
//! something for the card (upstream's test would weigh them: a barrier or a
//! query, a copy of ours) apart.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// What the switch asks for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Off,
    On,
    Check,
}

fn parse(v: Option<&str>) -> Mode {
    match v.map(str::trim) {
        Some("1") | Some("on") => Mode::On,
        Some("check") | Some("2") => Mode::Check,
        _ => Mode::Off,
    }
}

/// `VICTORY_SKIP_EMPTY_LISTS` (`1`: on; `check`: counted only; else off).
pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| parse(std::env::var("VICTORY_SKIP_EMPTY_LISTS").ok().as_deref()))
}

/// Whether lists may be left out (the switch on).
#[inline]
pub(crate) fn on() -> bool {
    mode() == Mode::On
}

/// Since the last frame-rate line: title lists submitted, lists left out
/// (or that would be, `check`), lists with nothing of the CPU's that
/// recorded something for the card.
static STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
const SEEN: usize = 0;
const LEFT: usize = 1;
const CARD_ONLY: usize = 2;

/// Whether the submission leaves `list` out; `ours`: the list of our steps,
/// if the submission has one. Counts for the line.
pub(crate) fn leave_out(list: &super::HostList, ours: Option<&super::HostList>) -> bool {
    if mode() == Mode::Off {
        return false;
    }
    let ours = ours.is_some_and(|ours| std::ptr::eq(ours, list));
    decide(|| list.untouched(), list.list.worked(), ours, super::gpuprof::on())
}

/// What becomes of a list: kept, kept though its CPU side holds nothing (it
/// recorded something for the card), or left out.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Verdict {
    Kept,
    CardOnly,
    Left,
}

/// The rule: `kept` (the list of our steps, timestamps read, or the close
/// left for the submission) keeps it; else it goes when its CPU side holds
/// nothing (`untouched`) and its D3D12 list recorded nothing but state
/// (`!worked`).
fn verdict(kept: bool, untouched: impl FnOnce() -> bool, worked: bool) -> Verdict {
    if kept || !untouched() {
        Verdict::Kept
    } else if worked {
        Verdict::CardOnly
    } else {
        Verdict::Left
    }
}

/// [`leave_out`], counted; `profiled`: the list's timestamps are read.
fn decide(untouched: impl FnOnce() -> bool, worked: bool, ours: bool, profiled: bool) -> bool {
    let mode = mode();
    if mode == Mode::Off {
        return false;
    }
    STATS[SEEN].fetch_add(1, Relaxed);
    match verdict(ours || profiled || super::tail::on(), untouched, worked) {
        Verdict::Kept => false,
        Verdict::CardOnly => {
            STATS[CARD_ONLY].fetch_add(1, Relaxed);
            false
        }
        Verdict::Left => {
            STATS[LEFT].fetch_add(1, Relaxed);
            mode == Mode::On
        }
    }
}

/// The frame-rate line.
pub(crate) fn line(frames: f64) {
    let mode = mode();
    if mode == Mode::Off {
        return;
    }
    let [seen, left, card] = [SEEN, LEFT, CARD_ONLY].map(|i| STATS[i].swap(0, Relaxed) as f64 / frames);
    tracing::info!(
        "host lists left out of submissions per frame as they held nothing for the card (VICTORY_SKIP_EMPTY_LISTS={}): {left:.1} of {seen:.1}{}; {card:.1} more held nothing of the CPU's but recorded something for the card",
        if mode == Mode::On { "1" } else { "check" },
        if mode == Mode::On { "" } else { " (counted, not left out)" },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_reads_its_modes() {
        assert_eq!(parse(None), Mode::Off);
        assert_eq!(parse(Some("0")), Mode::Off);
        assert_eq!(parse(Some("1")), Mode::On);
        assert_eq!(parse(Some(" on ")), Mode::On);
        assert_eq!(parse(Some("check")), Mode::Check);
        assert_eq!(parse(Some("x")), Mode::Off);
    }

    #[test]
    fn only_a_list_with_nothing_at_all_goes() {
        assert_eq!(verdict(false, || true, false), Verdict::Left);
        assert_eq!(verdict(false, || false, false), Verdict::Kept, "steps, uploads or states of the CPU's");
        assert_eq!(verdict(false, || true, true), Verdict::CardOnly, "something recorded for the card");
        assert_eq!(verdict(true, || true, false), Verdict::Kept, "ours, profiled or its close left");
        // What is kept anyway is not looked at.
        assert_eq!(verdict(true, || unreachable!(), false), Verdict::Kept);
        if mode() == Mode::Off {
            assert!(!decide(|| true, false, false, false));
        }
    }
}
