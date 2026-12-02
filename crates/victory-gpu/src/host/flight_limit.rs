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

/// `VICTORY_FRAMES_IN_FLIGHT_CLEAN=1` (off unless set; only with
/// [`limit`] and the relay): the wait for the oldest unfinished frame ends
/// as soon as every flight still in the air writes nothing into title
/// memory when it lands (no declared shader writes, no copies in the card's
/// memory to fetch, no texture or buffer read-backs, no bottom-of-pipe
/// writes, no copies done on the card), instead of when the frame's present
/// has landed.
///
/// Why it keeps the frame limit's guarantee: what the limit protects is
/// that the next frame is prepared over title memory that already holds
/// everything the card wrote in the frame before (the door stretches came
/// back with `=2`, ff4). Flights that write nothing back change nothing
/// there by landing, so title memory is already what it would be after the
/// wait; the next frame's sends still go to the queue behind them, as
/// within a frame. Only the card's tail of the frame (post-processing, the
/// present's copy) overlaps the next frame's preparing.
///
/// Our own (not a port). Base2: the submitting thread stood ~31 ms a frame
/// waiting for the frame to land while the card was idle ~20 ms a frame
/// behind it.
pub(super) fn clean() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_FRAMES_IN_FLIGHT_CLEAN");
        if on {
            tracing::info!("the frame limit lets the next frame go once the flights in the air write nothing back (VICTORY_FRAMES_IN_FLIGHT_CLEAN)");
        }
        on
    })
}

/// `VICTORY_OVERLAP_STATS=1` (off unless set): the frame limit's waits are
/// told apart in a line beside the frame rate (the frame's own, the byte
/// cap, the lists in the air), with how much of the frame's wait came after
/// the flights in the air had nothing left to write back (what [`clean`]
/// would let go). Counting only; on with [`clean`] too.
pub(super) fn stats() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_OVERLAP_STATS") || clean())
}

/// Why the frame limit waits, as its stats tell it ([`Why::waits`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Waits {
    /// For the oldest unfinished frame (the frame count).
    Frame,
    /// For the oldest submission: too many submissions or bytes held.
    Room,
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
    #[cfg(test)]
    pub(super) fn wait_through(&self, frames: usize, submissions: usize) -> Option<u64> {
        self.wait_through_why(frames, submissions).map(|(number, _)| number)
    }

    /// [`Self::wait_through`] with what made it wait ([`Why`]).
    pub(super) fn wait_through_why(&self, frames: usize, submissions: usize) -> Option<(u64, Why)> {
        self.wait_through_lead_floor(frames, submissions, lead(), min_bytes())
    }

    /// [`Self::wait_through`] with `lead` submissions of the next frame let
    /// go before the oldest unfinished frame has landed ([`lead`]).
    #[cfg(test)]
    pub(super) fn wait_through_lead(&self, frames: usize, submissions: usize, lead: usize) -> Option<u64> {
        self.wait_through_lead_floor(frames, submissions, lead, DEFAULT_MIN_BYTES).map(|(number, _)| number)
    }

    /// [`Self::wait_through_lead`] as [`Waits`] (tests of the frame limit's
    /// stats; the submitting thread asks [`Self::wait_through_why`]).
    #[cfg(test)]
    fn wait_for_lead(&self, frames: usize, submissions: usize, lead: usize) -> Option<(u64, Waits)> {
        self.wait_through_lead_floor(frames, submissions, lead, DEFAULT_MIN_BYTES).map(|(n, why)| (n, why.waits()))
    }

    /// [`Self::wait_through_lead`] with the byte cap at least `floor`
    /// ([`min_bytes`]), and what made it wait.
    fn wait_through_lead_floor(&self, frames: usize, submissions: usize, lead: usize, floor: u64) -> Option<(u64, Why)> {
        if self.frames.len() > frames {
            return self.frames.front().map(|&number| (number, Why::Frames));
        }
        if self.frames.len() == frames {
            let last = self.frames.back().copied().unwrap_or(0);
            let ahead = self.submissions.iter().rev().take_while(|&&(number, _)| number > last).count();
            if ahead >= lead {
                return self.frames.front().map(|&number| (number, Why::Frames));
            }
        }
        let max_bytes = self.max_bytes_with(floor);
        if self.submissions.len() >= submissions {
            return self.submissions.front().map(|&(number, _)| (number, Why::Submissions));
        }
        if self.bytes >= max_bytes {
            return self.submissions.front().map(|&(number, _)| (number, Why::Bytes));
        }
        None
    }

    /// [`Self::wait_through_why`] without the frame count: only the room
    /// (submissions and bytes held), for a submission the frame limit let go
    /// before the frame before landed (`VICTORY_FRAMES_IN_FLIGHT_RANGES`).
    pub(super) fn room_why(&self, submissions: usize) -> Option<(u64, Why)> {
        self.room_why_floor(submissions, min_bytes())
    }

    fn room_why_floor(&self, submissions: usize, floor: u64) -> Option<(u64, Why)> {
        if self.submissions.len() >= submissions {
            return self.submissions.front().map(|&(number, _)| (number, Why::Submissions));
        }
        if self.bytes >= self.max_bytes_with(floor) {
            return self.submissions.front().map(|&(number, _)| (number, Why::Bytes));
        }
        None
    }

    /// The frames whose presents are sent and not landed.
    pub(super) fn unfinished(&self) -> usize {
        self.frames.len()
    }

    /// The most bytes held before the oldest submission is waited for.
    pub(super) fn max_bytes(&self) -> u64 {
        self.max_bytes_with(min_bytes())
    }

    /// [`Self::max_bytes`] with the floor `floor` ([`min_bytes`]).
    fn max_bytes_with(&self, floor: u64) -> u64 {
        self.headroom.unwrap_or(MAX_BYTES).clamp(floor, MAX_BYTES.max(floor))
    }

    /// The bytes held now.
    pub(super) fn bytes(&self) -> u64 {
        self.bytes
    }

    /// The frame whose present is `number` is let go before it has landed
    /// ([`clean`]): no longer counted among the unfinished frames. Its
    /// submissions still count toward the byte and submission caps until
    /// they land.
    pub(super) fn release_frame(&mut self, number: u64) {
        self.frames.retain(|&n| n != number);
    }
}

/// What made [`Pending::wait_through_why`] wait.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Why {
    /// [`limit`] frames unfinished (and the [`lead`] used up).
    Frames,
    /// As many unfinished submissions as the most lists in the air.
    Submissions,
    /// Their upload and send bytes at the cap: the card's free memory,
    /// between [`min_bytes`] and 256 MiB.
    Bytes,
}

impl Why {
    /// As the frame limit's stats tell it ([`Waits`]).
    pub(super) fn waits(self) -> Waits {
        match self {
            Why::Frames => Waits::Frame,
            Why::Submissions | Why::Bytes => Waits::Room,
        }
    }
}

/// The byte cap's floor before [`min_bytes`] existed: 32 MiB.
const DEFAULT_MIN_BYTES: u64 = 32 * MIB;

/// `VICTORY_INFLIGHT_MIN_MB=<n>` (unset: 32, at most 1024): the least the
/// bytes of unfinished submissions are let reach before the submitting
/// thread waits for the oldest. The cap is the card's free memory at the
/// last present, between this and 256 MiB (or this, if larger); a card
/// filled to its budget brings it down to the floor, and the submitting
/// thread then waits within the frame every 32 MiB of uploads and sends.
/// Idea from fxceless/blackbebecomp (its upload ring holds up to 1 GiB in
/// the air, `BLACKBEBE_RING_MB`, and reuses a piece only some presents
/// later, never waiting on the card for a byte count). Off (32) by
/// default; see the "waits for the card for lists in the air, by cause"
/// line for whether the byte cap waits at all.
pub(super) fn min_bytes() -> u64 {
    static FLOOR: OnceLock<u64> = OnceLock::new();
    *FLOOR.get_or_init(|| parse_min_bytes(std::env::var("VICTORY_INFLIGHT_MIN_MB").ok().as_deref()))
}

fn parse_min_bytes(spec: Option<&str>) -> u64 {
    spec.and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&mb| mb > 0)
        .map_or(DEFAULT_MIN_BYTES, |mb| mb.min(1024) * MIB)
}

#[test]
fn what_made_it_wait_is_told() {
    let mut pending = Pending::default();
    pending.submitted(1, MIB);
    pending.presented(1, None);
    assert_eq!(pending.wait_through_lead_floor(1, 256, 0, DEFAULT_MIN_BYTES), Some((1, Why::Frames)));
    pending.retire(1);
    assert_eq!(pending.wait_through_lead_floor(1, 256, 0, DEFAULT_MIN_BYTES), None);
    pending.submitted(2, MIB);
    pending.submitted(3, MIB);
    assert_eq!(pending.wait_through_lead_floor(1, 2, 0, DEFAULT_MIN_BYTES), Some((2, Why::Submissions)));
    pending.submitted(4, 300 * MIB);
    assert_eq!(pending.wait_through_lead_floor(1, 256, 0, DEFAULT_MIN_BYTES), Some((2, Why::Bytes)));
}

#[test]
fn the_floor_raises_the_byte_cap_of_a_full_card() {
    let mut pending = Pending::default();
    pending.submitted(1, MIB);
    // The card at its budget: no headroom, the cap at the floor.
    pending.presented(1, Some([100 * MIB, 100 * MIB, 0, 0]));
    pending.retire(1);
    pending.submitted(2, 40 * MIB);
    assert_eq!(pending.wait_through_lead_floor(1, 256, 0, DEFAULT_MIN_BYTES), Some((2, Why::Bytes)));
    assert_eq!(pending.wait_through_lead_floor(1, 256, 0, 64 * MIB), None);
    pending.submitted(3, 40 * MIB);
    assert_eq!(pending.wait_through_lead_floor(1, 256, 0, 64 * MIB), Some((2, Why::Bytes)));
    // A floor above 256 MiB is the cap whatever the headroom.
    pending.submitted(4, 300 * MIB);
    assert_eq!(pending.wait_through_lead_floor(1, 256, 0, 512 * MIB), None);
    // Plenty of headroom: 256 MiB as before, the floor below it changes nothing.
    pending.presented(4, Some([4096 * MIB, 0, 0, 0]));
    pending.retire(4);
    pending.submitted(5, 200 * MIB);
    assert_eq!(pending.wait_through_lead_floor(1, 256, 0, 64 * MIB), None);
    pending.submitted(6, 100 * MIB);
    assert_eq!(pending.wait_through_lead_floor(1, 256, 0, 64 * MIB), Some((5, Why::Bytes)));
}

#[test]
fn the_floor_is_read_in_megabytes_up_to_a_gigabyte() {
    assert_eq!(parse_min_bytes(None), 32 * MIB);
    assert_eq!(parse_min_bytes(Some("")), 32 * MIB);
    assert_eq!(parse_min_bytes(Some("0")), 32 * MIB);
    assert_eq!(parse_min_bytes(Some("x")), 32 * MIB);
    assert_eq!(parse_min_bytes(Some(" 256 ")), 256 * MIB);
    assert_eq!(parse_min_bytes(Some("8192")), 1024 * MIB);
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

#[test]
fn a_frame_let_go_early_no_longer_holds_the_next_but_its_bytes_do() {
    let mut pending = Pending::default();
    pending.submitted(1, MIB);
    pending.submitted(2, MIB);
    pending.presented(2, None);
    // The next frame's first submission waits for frame 2, as the frame.
    assert_eq!(pending.wait_for_lead(1, 256, 0), Some((2, Waits::Frame)));
    // Let go before it lands: nothing holds the next frame back.
    pending.release_frame(2);
    assert_eq!(pending.wait_for_lead(1, 256, 0), None);
    // Its submissions still count toward the caps until they land.
    assert_eq!(pending.wait_for_lead(1, 2, 0), Some((1, Waits::Room)));
    pending.submitted(3, 300 * MIB);
    assert_eq!(pending.wait_for_lead(1, 256, 0), Some((1, Waits::Room)));
    // The next present is a frame of its own and is waited for as before.
    pending.presented(3, None);
    assert_eq!(pending.wait_for_lead(1, 256, 0), Some((3, Waits::Frame)));
    pending.retire(3);
    assert_eq!(pending.wait_for_lead(1, 256, 0), None);
    // Landing after an early release is harmless.
    pending.retire(9);
    assert_eq!(pending.wait_for_lead(1, 256, 0), None);
}

#[test]
fn the_byte_cap_follows_the_cards_headroom() {
    let mut pending = Pending::default();
    assert_eq!(pending.max_bytes(), MAX_BYTES);
    pending.presented(1, Some([100 * MIB, 90 * MIB, 0, 0]));
    assert_eq!(pending.max_bytes(), 32 * MIB);
    pending.presented(2, Some([2000 * MIB, 100 * MIB, 0, 0]));
    assert_eq!(pending.max_bytes(), MAX_BYTES);
    // Used past the budget: the floor.
    pending.presented(3, Some([100 * MIB, 200 * MIB, 0, 0]));
    assert_eq!(pending.max_bytes(), 32 * MIB);
}

#[test]
fn the_room_alone_is_waited_for_once_the_frame_is_let_go() {
    let mut pending = Pending::default();
    pending.submitted(1, MIB);
    pending.presented(1, None);
    // The frame holds the next one; the room alone does not.
    assert_eq!(pending.wait_through_lead_floor(1, 256, 0, DEFAULT_MIN_BYTES), Some((1, Why::Frames)));
    assert_eq!(pending.room_why_floor(256, DEFAULT_MIN_BYTES), None);
    // The caps still hold.
    assert_eq!(pending.room_why_floor(1, DEFAULT_MIN_BYTES), Some((1, Why::Submissions)));
    pending.submitted(2, 300 * MIB);
    assert_eq!(pending.room_why_floor(256, DEFAULT_MIN_BYTES), Some((1, Why::Bytes)));
    pending.retire(2);
    assert_eq!(pending.room_why_floor(1, DEFAULT_MIN_BYTES), None);
}

#[test]
fn a_frame_let_go_early_counts_as_unfinished_until_it_lands() {
    let mut pending = Pending::default();
    pending.submitted(1, MIB);
    pending.presented(1, None);
    // Frame 2 let go before frame 1 landed, and presented.
    pending.submitted(2, MIB);
    pending.presented(2, None);
    // The next frame's wait is for frame 1, an older one than the frame
    // before: the frame limit by ranges leaves it as it was.
    assert_eq!(pending.unfinished(), 2);
    assert_eq!(pending.wait_through_lead_floor(1, 256, 0, DEFAULT_MIN_BYTES), Some((1, Why::Frames)));
    pending.retire(1);
    assert_eq!(pending.unfinished(), 1);
    assert_eq!(pending.wait_through_lead_floor(1, 256, 0, DEFAULT_MIN_BYTES), Some((2, Why::Frames)));
}
