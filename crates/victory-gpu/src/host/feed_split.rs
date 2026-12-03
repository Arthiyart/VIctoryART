//! The card fed sooner (`VICTORY_FEED_SPLIT=<n>`, 2 to 8; off by default,
//! unset, 0 or 1): a submission found with the card standing idle is sent in
//! up to `n` pieces, each a submission of its own, the first as soon as its
//! own lists are prepared, while the submitting thread prepares the rest.
//!
//! Why. The submitting thread prepares a submission whole (the write watch
//! asked, the refreshes of every list, the steps, the snapshots, the copies
//! that go up to the card's memory) and only then hands it to the queue
//! (`VICTORY_SUBMIT_SPLIT`: to the sender). The card runs submission N while
//! N+1 is prepared, but once it has run N it stands until all of N+1 is ready.
//! The walking run t38-base-2: the card had nothing of ours queued 14.1 ms a
//! frame, 12.1 ms of it while the submitting thread was working (the card's
//! clock line, "the card idle behind us"), in 19 submissions a frame. Where
//! the thread later waits for the card (a submission that reads what an
//! earlier one writes, the frame limit, the compare's results), every
//! millisecond the card started late is a millisecond waited.
//!
//! What it does. At the start of a submission ([`super::Host::execute_parts`])
//! the card is asked whether it stands idle with nothing of ours queued or
//! published and unsent (the card's clock, [`super::Host::card_idle_now`]).
//! If it does and the submission has two lists or more, it is cut at a list
//! boundary so that the first piece holds about `1/n` of its steps (a place
//! where two of the title's submissions were joined, `VICTORY_JOIN_PARTS`, is
//! taken when one lies near), and the two pieces go through the host's whole
//! path one after the other, as two submissions of the title would: the
//! first is prepared and sent, then the rest, which is looked at again with
//! `n - 1` pieces left. A card already busy cuts nothing: the cost of one more
//! submission (one more asking, one more compare) buys nothing there.
//!
//! Why the order and the bytes are kept. Cutting a submission in two at a list
//! boundary is what [`super::card_steps::cut_for`] does already (a placed copy
//! that a later list reads): each piece is a full submission of the host, sent
//! in order on the one queue, and the second is prepared behind the first in
//! the air as every submission is behind the ones before it: its title bytes
//! under the first piece's declared writes are merged or settled
//! (`stale_under_flights`), its CPU steps that read what the first piece
//! writes wait for it (`late_blocked`), its own refreshes are made after the
//! first piece's were taken. What the title wrote for these lists it wrote
//! before submitting them, and nothing of it is read later than the
//! submission's last refreshes were read without the switch. Fence signals
//! and bottom-of-pipe writes the title asked behind the submission stay
//! behind its last piece (they come after its call, in the line).
//!
//! The effect is on the card's clock line (its idle time behind us, A/B with
//! the switch) and on this module's line: how many submissions were cut, the
//! pieces, and how much sooner the card got its first lists.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Most pieces a submission is cut into.
const MOST: usize = 8;

/// `VICTORY_FEED_SPLIT`: the most pieces a submission is sent in; 1 off.
pub(super) fn pieces() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    let asked = *N.get_or_init(|| {
        let n = parse(std::env::var("VICTORY_FEED_SPLIT").ok().as_deref());
        if n > 1 {
            tracing::info!(pieces = n, "a submission found with the card idle is sent in pieces, the first once its own lists are ready (VICTORY_FEED_SPLIT)");
        }
        n
    });
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_FEED_SPLIT") {
        return if on { asked.max(2) } else { 1 };
    }
    asked
}

fn parse(v: Option<&str>) -> usize {
    v.and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(1).clamp(1, MOST)
}

/// Where to cut a submission whose lists (in the order they go to the card)
/// weigh `weights`, with `left` pieces left (2 or more) and the places of
/// `parts` where joined submissions begin: the number of lists in the first
/// piece (1 to `len - 1`), or `None`.
pub(super) fn cut(weights: &[usize], parts: &[usize], left: usize) -> Option<usize> {
    let len = weights.len();
    if len < 2 || left < 2 {
        return None;
    }
    let total: usize = weights.iter().sum();
    // At least one step's worth in the first piece: about a share of `left`.
    let target = total.div_ceil(left).max(1);
    let prefix = |k: usize| weights[..k].iter().sum::<usize>();
    let mut at = 1;
    while at < len - 1 && prefix(at) < target {
        at += 1;
    }
    // A joined part's start near the target (within half to twice it) is
    // taken instead: those were two of the title's submissions anyway.
    let near = parts
        .iter()
        .copied()
        .filter(|&p| p >= 1 && p < len)
        .filter(|&p| {
            let w = prefix(p);
            2 * w >= target && w <= 2 * target
        })
        .min_by_key(|&p| prefix(p).abs_diff(target));
    Some(near.unwrap_or(at))
}

/// Submissions cut, pieces sent of them, lists in the first pieces, and the
/// microseconds by which the first pieces went ahead of the rest of their
/// submission (the time the rest took to prepare after the first was sent).
static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Submissions looked at with the card idle, and with it busy.
static LOOKED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(super) fn looked(idle: bool) {
    LOOKED[usize::from(!idle)].fetch_add(1, Relaxed);
}

/// A submission was cut in two: `lists` in its first piece.
pub(super) fn cut_made(lists: usize) {
    STATS[0].fetch_add(1, Relaxed);
    STATS[1].fetch_add(2, Relaxed);
    STATS[2].fetch_add(lists as u64, Relaxed);
}

/// Its rest cut again: one piece more.
pub(super) fn piece_more() {
    STATS[1].fetch_add(1, Relaxed);
}

/// The first piece of a submission went `ahead` before its rest was ready.
pub(super) fn ahead(ahead: std::time::Duration) {
    STATS[3].fetch_add(ahead.as_micros() as u64, Relaxed);
}

/// The frame-rate line's part, per frame.
pub(super) fn line(frames: f64) {
    if pieces() < 2 || frames <= 0.0 {
        return;
    }
    let [cuts, sent, lists, ahead] = [0, 1, 2, 3].map(|i| STATS[i].swap(0, Relaxed));
    let [idle, busy] = [0, 1].map(|i| LOOKED[i].swap(0, Relaxed));
    tracing::info!(
        "the card fed sooner per frame (VICTORY_FEED_SPLIT={}): {:.2} submissions found it idle, {:.2} busy; {:.2} cut into {:.2} pieces \
         ({:.1} lists in a first piece); the first pieces went to the card {:.2} ms before the rest of their submission was ready",
        pieces(),
        idle as f64 / frames,
        busy as f64 / frames,
        cuts as f64 / frames,
        sent as f64 / frames,
        if cuts > 0 { lists as f64 / cuts as f64 } else { 0.0 },
        ahead as f64 / 1000.0 / frames,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses() {
        assert_eq!(parse(None), 1);
        assert_eq!(parse(Some("0")), 1);
        assert_eq!(parse(Some("3")), 3);
        assert_eq!(parse(Some("99")), MOST);
        assert_eq!(parse(Some("x")), 1);
    }

    #[test]
    fn cuts_at_a_share() {
        // Nothing to cut.
        assert_eq!(cut(&[5], &[], 2), None);
        assert_eq!(cut(&[5, 5], &[], 1), None);
        // Halves.
        assert_eq!(cut(&[1, 1, 1, 1], &[], 2), Some(2));
        // A heavy first list goes alone.
        assert_eq!(cut(&[10, 1, 1], &[], 2), Some(1));
        // A heavy last list: the first piece never takes every list.
        assert_eq!(cut(&[1, 1, 10], &[], 2), Some(2));
        // Thirds.
        assert_eq!(cut(&[1; 9], &[], 3), Some(3));
        // Weightless lists still cut somewhere.
        assert_eq!(cut(&[0, 0, 0], &[], 2), Some(2));
    }

    #[test]
    fn prefers_a_joined_part_near() {
        // Target 4 (of 8): the part at 3 (weight 3) is near, taken.
        assert_eq!(cut(&[1; 8], &[3], 2), Some(3));
        // A part far from the target (weight 1 against 4) is not.
        assert_eq!(cut(&[1; 8], &[1], 2), Some(4));
        // Of two near, the nearer.
        assert_eq!(cut(&[1; 8], &[3, 5, 7], 2), Some(3));
        // Out of range places are ignored.
        assert_eq!(cut(&[1; 4], &[0, 4, 9], 2), Some(2));
    }
}
