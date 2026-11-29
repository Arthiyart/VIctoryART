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
        if self.frames.len() >= frames {
            return self.frames.front().copied();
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
