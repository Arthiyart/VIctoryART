//! Backpressure for submissions sent ahead. A frame ends at its present
//! list, and leaves this count when that submission has landed.

use std::collections::VecDeque;
use std::sync::OnceLock;

const MIB: u64 = 1 << 20;
const MAX_BYTES: u64 = 256 * MIB;

pub(super) fn limit() -> Option<usize> {
    static LIMIT: OnceLock<Option<usize>> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        let frames = std::env::var("VICTORY_FRAMES_IN_FLIGHT")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|n| (1..=3).contains(n));
        if let Some(frames) = frames {
            tracing::info!(
                frames,
                "limiting unfinished render frames (VICTORY_FRAMES_IN_FLIGHT)"
            );
        }
        frames
    })
}

/// `VICTORY_FRAMES_IN_FLIGHT_LEAD=<n>` (0 unset, at most 64): with
/// [`limit`] frames unfinished, the next frame still sends its first `n`
/// submissions ahead instead of waiting at its first one for the oldest
/// frame to land. With `VICTORY_FRAMES_IN_FLIGHT=1` the submitting thread
/// otherwise prepares nothing while the card finishes the frame before:
/// Series X run x1 stood 28.7 ms a frame waiting there with the card 29 ms
/// busy, against 20 ms on Series S (r8g). Off by default: `=2` brought the
/// stretches back (ff4), and a lead is between 1 and 2; the byte cap still
/// holds.
pub(super) fn lead() -> usize {
    static LEAD: OnceLock<usize> = OnceLock::new();
    *LEAD.get_or_init(|| {
        let lead = std::env::var("VICTORY_FRAMES_IN_FLIGHT_LEAD")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0)
            .min(64);
        if lead > 0 {
            tracing::info!(lead, "submissions of the next frame sent before the unfinished one lands (VICTORY_FRAMES_IN_FLIGHT_LEAD)");
        }
        lead
    })
}

#[derive(Default)]
pub(super) struct Pending {
    submissions: VecDeque<(u64, u64)>,
    frames: VecDeque<u64>,
    bytes: u64,
    headroom: Option<u64>,
}

impl Pending {
    pub(super) fn retire(&mut self, finished: u64) {
        while self
            .submissions
            .front()
            .is_some_and(|&(number, _)| number <= finished)
        {
            self.bytes -= self.submissions.pop_front().unwrap().1;
        }
        while self
            .frames
            .front()
            .is_some_and(|&number| number <= finished)
        {
            self.frames.pop_front();
        }
    }

    pub(super) fn submitted(&mut self, number: u64, bytes: u64) {
        self.submissions.push_back((number, bytes));
        self.bytes += bytes;
    }

    pub(super) fn presented(&mut self, number: u64, memory: Option<[u64; 4]>) {
        self.frames.push_back(number);
        self.headroom = memory
            .filter(|v| v[0] != 0)
            .map(|[budget, used, ..]| budget.saturating_sub(used));
    }

    /// A frame already on the card can be large, or have many lists before
    /// the next present. Bound the retained working set between presents
    /// as well, but always allow progress once the pending prefix is gone.
    pub(super) fn wait_through(&self, frames: usize, submissions: usize) -> Option<u64> {
        self.wait_through_lead(frames, submissions, lead())
    }

    /// [`Self::wait_through`] with `lead` submissions of the next frame let
    /// go before the oldest unfinished frame has landed ([`lead`]).
    pub(super) fn wait_through_lead(&self, frames: usize, submissions: usize, lead: usize) -> Option<u64> {
        if self.frames.len() > frames {
            return self.frames.front().copied();
        }
        if self.frames.len() == frames {
            let last = self.frames.back().copied().unwrap_or(0);
            let ahead = self.submissions.iter().rev().take_while(|&&(number, _)| number > last).count();
            if ahead >= lead {
                return self.frames.front().copied();
            }
        }
        let max_bytes = self
            .headroom
            .unwrap_or(MAX_BYTES)
            .clamp(32 * MIB, MAX_BYTES);
        if self.submissions.len() >= submissions || self.bytes >= max_bytes {
            return self.submissions.front().map(|&(number, _)| number);
        }
        None
    }
}

#[test]
fn completed_submissions_make_room_for_a_frame_or_for_its_uploads() {
    let mut pending = Pending::default();
    for (number, bytes) in [(1, MIB), (2, MIB), (3, 40 * MIB)] {
        pending.submitted(number, bytes);
        pending.presented(number, Some([100 * MIB, 90 * MIB, 0, 0]));
    }
    assert_eq!(pending.wait_through(3, 256), Some(1));
    pending.retire(2);
    assert_eq!(pending.wait_through(3, 256), Some(3));
    pending.retire(3);
    assert_eq!(pending.wait_through(1, 1), None);
    pending.submitted(4, MIB);
    assert_eq!(pending.wait_through(1, 1), Some(4));
    assert_eq!(pending.wait_through(1, 2), None);
}

#[test]
fn a_lead_lets_the_next_frames_first_submissions_go() {
    let mut pending = Pending::default();
    pending.submitted(1, MIB);
    pending.presented(1, None);
    // Without a lead the next frame waits at once for the present.
    assert_eq!(pending.wait_through_lead(1, 256, 0), Some(1));
    // With 2, two submissions of the next frame go first.
    assert_eq!(pending.wait_through_lead(1, 256, 2), None);
    pending.submitted(2, MIB);
    assert_eq!(pending.wait_through_lead(1, 256, 2), None);
    pending.submitted(3, MIB);
    assert_eq!(pending.wait_through_lead(1, 256, 2), Some(1));
    // A second frame presented ahead always waits.
    pending.presented(3, None);
    assert_eq!(pending.wait_through_lead(1, 256, 64), Some(1));
    // The byte cap still holds within the lead.
    let mut big = Pending::default();
    big.submitted(1, MIB);
    big.presented(1, None);
    big.submitted(2, 300 * MIB);
    assert_eq!(big.wait_through_lead(1, 256, 8), Some(1));
}
