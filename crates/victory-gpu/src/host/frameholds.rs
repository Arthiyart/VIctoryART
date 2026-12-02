//! Writes that a frame still on the card may read, held until the card has
//! run it: one switch per path, so that a run can tell which one stretches
//! meshes with `VICTORY_FRAMES_IN_FLIGHT=2`.
//!
//! With one frame unfinished (`VICTORY_FRAMES_IN_FLIGHT=1`, no lead) the
//! next frame's first submission waits until the frame before has landed:
//! nothing that frame N + 1's preparing writes meets frame N on the card.
//! With two it does, and every store the card sees at once (no command
//! behind the flights on the queue) may reach a draw of frame N that has
//! not run. [`super::flightreads`] holds the refreshes of copies with one
//! side; these are the other such stores:
//!
//! - `VICTORY_INPLACE_WRITES_HELD` (on unless `0`; `=2` also behind the
//!   same frame's flights): title memory used in place
//!   (`VICTORY_PORT_CONSTANTS=1`: the title's 174 MB graphics heap, its ring
//!   of constants and what the skinning passes read and write) is the card's
//!   memory. Our CPU steps at submission write it there at once: a title
//!   buffer copy done on the CPU (`Step::Copy`), and a copy at its place
//!   gives title memory its bytes too (`place::Placed::prepare`). In the
//!   list's order the card would have made that copy after frame N's draws;
//!   done at once, a bone or cloth upload of frame N + 1 is read by frame N's
//!   skinning. No copy, compare or reads log can see it (nothing is copied
//!   for memory in place), which is why `VICTORY_FLIGHT_READS` (even `=2`)
//!   does not. Held: such a write waits until the card has run every flight
//!   of an earlier frame (`=2`: every flight sent), only where the bytes it
//!   writes differ from what is there. Title memory in place under the
//!   relay (`VICTORY_INPLACE_BIG_RELAY=1`, `crate::inplace::big_relay_on`)
//!   is held as `VICTORY_INPLACE_BIG_RELAY_HOLD` says (every flight sent
//!   unless `1`), whether frames overlap or not.
//! - `VICTORY_STAGING_HELD` (on unless `0`): a texture's staging buffer is
//!   kept from upload to upload and detiled again in place when the title
//!   writes the texture; the card copies out of it when the upload's list
//!   runs. Detiled for frame N + 1 before frame N's upload ran, frame N
//!   takes the next frame's texels. Held: a detile waits until the card has
//!   run the frame whose list last uploaded it, if that is an earlier frame.
//! - `VICTORY_SAFE_DESCRIPTORS=1|2` (diagnostic, off): host descriptor slots
//!   are written when the title writes its records (`Create*View`, copies of
//!   descriptors) and by the heaps' record rounds, at once, while lists
//!   already on the card index them. The title rewrites a slot once its own
//!   fence says the card is done with it; if it judges that by our frame
//!   clock instead, it is a frame early with two unfinished. `1`: such a
//!   write waits until the card is at most one frame behind (has run the
//!   present before the last one sent); `2`: until it has run every frame
//!   sent (slow: it holds the title's threads).
//! - `VICTORY_SAFE_FRAME_CLOCK=1|2` (diagnostic, off): the title starts a
//!   frame when our frame clock ticks (`crate::frame`: a clock, not the
//!   card), and some titles take that as the card being done with the frame
//!   two before. `1`: the title's frame-origin wait also waits until the card
//!   has run the present before the last one sent; `2`: the last one sent
//!   (no frame overlaps the title's next one: slow).
//!
//! - `VICTORY_SAFE_LAND_READ=1|2` (diagnostic, off): what the next frame
//!   does while the landing of the frame before is under way. A landing
//!   reads what the card wrote (fetches of copies in the card's memory on the
//!   copy queue, and copies in the PC's memory read by the CPU) while, with
//!   two frames unfinished, the next frame's flights may already run on the
//!   card and write the same buffers (skinned vertices, cloth, the BVH's
//!   inputs are written every frame): the landing then takes some of the
//!   next frame's bytes for this frame's, and title memory holds a mix of the
//!   two until the next landing. With one frame unfinished the next frame's
//!   lists never reach the card before the landing is done. `1`: the card
//!   starts a frame's lists only once the landing has read every earlier
//!   frame (a wait on the queue, behind them: the CPU goes on preparing);
//!   `2`: the submitting thread also waits, before preparing a submission of
//!   a frame, until every earlier frame has landed whole (as one frame
//!   unfinished, but with the title free to run ahead).
//!
//! Each path counts its waits and their time on the relay's frame line.

use std::sync::atomic::{AtomicU64, Ordering};

/// The paths, as counted.
pub(crate) const IN_PLACE: usize = 0;
pub(crate) const STAGING: usize = 1;
pub(crate) const DESCRIPTORS: usize = 2;
pub(crate) const FRAME_CLOCK: usize = 3;
pub(crate) const LAND_READ: usize = 4;
pub(crate) const LANDED: usize = 5;

/// Since the last frame-rate line, per path: waits, microseconds, waits given
/// up.
static STATS: [[AtomicU64; 3]; 6] = [const { [const { AtomicU64::new(0) }; 3] }; 6];

/// Longest a store waits for the card before it goes on all the same.
const MOST_MS: u32 = 500;

/// Fence values of the last presents sent, by frame (`FRAME_FENCES[k %
/// RING]`, frame k counted from 0), and how many were sent.
const RING: usize = 64;
static FRAME_FENCES: [AtomicU64; RING] = [const { AtomicU64::new(0) }; RING];
static FRAMES: AtomicU64 = AtomicU64::new(0);

/// The fence value of the last submission sent ahead.
static LAST_SENT: AtomicU64 = AtomicU64::new(0);

/// A submission was sent ahead with fence value `fence`.
pub(crate) fn sent(fence: u64) {
    LAST_SENT.fetch_max(fence, Ordering::AcqRel);
}

/// The present of a frame was sent ahead with fence value `fence`, as
/// submission `number`.
pub(crate) fn present_sent(fence: u64, number: u64) {
    sent(fence);
    // (Always: [`READ_FRAMES`] must count the same frames as [`frame`],
    // whenever the switch's queue waits begin.)
    PRESENTS.lock().unwrap_or_else(|e| e.into_inner()).push_back(number);
    LAST_PRESENT.store(number, Ordering::Release);
    let k = FRAMES.load(Ordering::Acquire);
    FRAME_FENCES[(k as usize) % RING].store(fence, Ordering::Release);
    FRAMES.store(k + 1, Ordering::Release);
}

/// The frame being prepared now (presents sent so far).
pub(crate) fn frame() -> u64 {
    FRAMES.load(Ordering::Acquire)
}

/// The fence value of frame `k`'s present, of `frames` sent: 0 (nothing to
/// wait for) if it is not sent, or too old to be remembered (long run).
fn fence_of(k: u64, frames: u64) -> u64 {
    if k >= frames || frames - k > RING as u64 / 2 {
        return 0;
    }
    FRAME_FENCES[(k as usize) % RING].load(Ordering::Acquire)
}

/// What to wait for: every frame before the one prepared, frames up to one
/// behind it, or everything sent.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Behind {
    EarlierFrames,
    OneFrame,
    All,
}

/// The fence value that `behind` waits for, with `frames` presents sent and
/// `last` the last fence sent.
fn target(behind: Behind, frames: u64, last: u64) -> u64 {
    match behind {
        Behind::EarlierFrames => frames.checked_sub(1).map_or(0, |k| fence_of(k, frames)),
        Behind::OneFrame => frames.checked_sub(2).map_or(0, |k| fence_of(k, frames)),
        Behind::All => last,
    }
}

/// Waits until the card has reached `fence` (0: nothing), counted for `path`.
fn hold_fence(path: usize, fence: u64) {
    if fence == 0 || super::card_fence_done() >= fence {
        return;
    }
    let waiting = std::time::Instant::now();
    let reached = {
        let _span = crate::timeline::span("a store waits for a frame on the card that may read it");
        super::wait_card_fence(fence, MOST_MS)
    };
    let s = &STATS[path];
    s[0].fetch_add(1, Ordering::Relaxed);
    s[1].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
    if !reached {
        s[2].fetch_add(1, Ordering::Relaxed);
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::warn!(path, fence, "a store held for a frame on the card waited {MOST_MS} ms and went on all the same");
        }
    }
}

/// Waits as `behind` says, counted for `path`.
pub(crate) fn hold(path: usize, behind: Behind) {
    hold_fence(path, target(behind, frame(), LAST_SENT.load(Ordering::Acquire)));
}

/// Waits until the card has run frame `k`, if it is an earlier one than the
/// frame prepared now.
pub(crate) fn hold_frame(path: usize, k: u64) {
    let frames = frame();
    hold_fence(path, fence_of(k, frames));
}

/// Whether frames may overlap on the card at all: the present sent ahead,
/// and not one frame unfinished with nothing let go before it lands (the
/// frame limit by ranges lets frames go early too).
fn overlap() -> bool {
    super::late_free_present()
        && !(super::flight_limit::limit() == Some(1)
            && super::flight_limit::lead() == 0
            && !super::flight_limit::clean()
            && !super::frame_ranges::on())
}

/// A switch's level: 0 off; `default` unset; else its number (at most 2).
fn level_of(name: &str, default: u8) -> u8 {
    match std::env::var(name) {
        Err(_) => default,
        Ok(v) => match v.trim() {
            "0" => 0,
            "2" => 2,
            _ => 1,
        },
    }
}

/// `VICTORY_INPLACE_WRITES_HELD`: 0, 1 (unset) or 2, and 0 where frames do
/// not overlap.
pub(crate) fn in_place_level() -> u8 {
    static L: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    let l = *L.get_or_init(|| level_of("VICTORY_INPLACE_WRITES_HELD", 1));
    if l == 2 && super::late() {
        2
    } else if l == 1 && overlap() {
        1
    } else {
        0
    }
}

/// Before our CPU writes `bytes` at title address `dst` at submission
/// ([`IN_PLACE`]): if that memory is in place and the bytes differ from what
/// it holds, waits as [`in_place_level`] says.
pub(crate) fn before_in_place_write(dst: usize, bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    // Title memory in place under the relay (`crate::inplace::big_relay_on`,
    // point 3): as `VICTORY_INPLACE_BIG_RELAY_HOLD` says, whether frames
    // overlap or not (a flight of this frame may read it too).
    let relay = relay_level(dst, bytes.len());
    let level = in_place_level();
    let port = level > 0 && crate::port::touches(dst, bytes.len());
    if relay == 0 && !port {
        return;
    }
    let mut now = vec![0u8; bytes.len()];
    if super::read_into(dst as *const u8, &mut now) && now == bytes {
        return;
    }
    let all = relay == 2 || port && level == 2;
    let held = std::time::Instant::now();
    hold(IN_PLACE, if all { Behind::All } else { Behind::EarlierFrames });
    if relay > 0 {
        crate::inplace::relay_held(held.elapsed().as_micros() as u64);
    }
}

/// [`crate::inplace::relay_hold`] for a store into `[dst, dst + len)`: 0 if
/// it touches no title memory in place under the relay (or with
/// `VICTORY_INPLACE_WRITES_HELD=0`, which turns every such hold off).
fn relay_level(dst: usize, len: usize) -> u8 {
    static ALLOWED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !crate::inplace::relay_touches(dst, len) || !*ALLOWED.get_or_init(|| level_of("VICTORY_INPLACE_WRITES_HELD", 1) > 0) {
        return 0;
    }
    crate::inplace::relay_hold()
}

/// [`before_in_place_write`] of a copy from `src` to `dst` of `len` bytes.
pub(crate) fn before_in_place_copy(dst: usize, src: usize, len: usize) {
    if len == 0 || !(in_place_level() > 0 && crate::port::touches(dst, len) || relay_level(dst, len) > 0) {
        return;
    }
    let mut bytes = vec![0u8; len];
    super::copy_mapped(bytes.as_mut_ptr(), src as *const u8, len, false);
    before_in_place_write(dst, &bytes);
}

/// `VICTORY_STAGING_HELD` (on unless `0`), where frames overlap.
pub(crate) fn staging_held() -> bool {
    crate::toggled!("VICTORY_STAGING_HELD") && overlap()
}

/// `VICTORY_SAFE_DESCRIPTORS`: 0 (unset), 1 or 2.
pub(crate) fn safe_descriptors() -> u8 {
    static L: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *L.get_or_init(|| level_of("VICTORY_SAFE_DESCRIPTORS", 0))
}

/// A host descriptor slot is about to be written ([`DESCRIPTORS`]).
pub(crate) fn before_descriptor_write() {
    match safe_descriptors() {
        0 => {}
        1 => hold(DESCRIPTORS, Behind::OneFrame),
        _ => hold(DESCRIPTORS, Behind::EarlierFrames),
    }
}

/// `VICTORY_SAFE_FRAME_CLOCK`: 0 (unset), 1 or 2.
pub(crate) fn safe_frame_clock() -> u8 {
    static L: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *L.get_or_init(|| level_of("VICTORY_SAFE_FRAME_CLOCK", 0))
}

/// The title's frame-origin wait ends ([`FRAME_CLOCK`]). With the frame
/// limit by ranges (`VICTORY_FRAMES_IN_FLIGHT_RANGES`) as `1` at least: one
/// frame unfinished gave it (frame N + 1's first submission waited for
/// frame N to land before the title could begin frame N + 2), a frame let go
/// early does not, and the title's buffers for frame N + 2 are frame N's.
pub(crate) fn frame_begins() {
    match frame_clock_level(safe_frame_clock(), super::frame_ranges::on()) {
        0 => {}
        1 => hold(FRAME_CLOCK, Behind::OneFrame),
        _ => hold(FRAME_CLOCK, Behind::EarlierFrames),
    }
}

/// The level of [`frame_begins`]' wait: `asked`, at least 1 with the frame
/// limit by ranges (`ranges`).
fn frame_clock_level(asked: u8, ranges: bool) -> u8 {
    if ranges { asked.max(1) } else { asked }
}

/// Submission numbers of the presents sent whose frames the landing has not
/// read yet, oldest first; the submission number of the last present sent.
static PRESENTS: std::sync::Mutex<std::collections::VecDeque<u64>> = std::sync::Mutex::new(std::collections::VecDeque::new());
static LAST_PRESENT: AtomicU64 = AtomicU64::new(0);

/// Frames whose card writes the landing has read: the value of [`land_fence`].
static READ_FRAMES: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_SAFE_LAND_READ`: 0 (unset), 1 or 2, and at least 1 with the
/// frame limit by ranges (`VICTORY_FRAMES_IN_FLIGHT_RANGES`: one frame
/// unfinished kept the next frame's lists off the card until the landing was
/// done, a frame let go early does not); 0 without the relay's fetches on
/// their own queue (a fetch behind the queue's wait would never run).
pub(crate) fn safe_land_read() -> u8 {
    static L: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    let l = *L.get_or_init(|| level_of("VICTORY_SAFE_LAND_READ", 0));
    let fetches_apart = super::relay_copy() && super::RELAY_FETCH_ON_COPY.load(Ordering::Acquire);
    land_read_level(l, super::frame_ranges::on(), super::relay() && fetches_apart)
}

/// [`safe_land_read`] of the switch's `asked`, with the frame limit by
/// ranges (`ranges`), where the queue may wait (`apart`).
fn land_read_level(asked: u8, ranges: bool, apart: bool) -> u8 {
    let l = if ranges { asked.max(1) } else { asked };
    if apart { l } else { 0 }
}

/// Whether the next frame's lists wait on the queue for the landing's reads
/// of the frames before ([`safe_land_read`]): the frame limit by ranges lets
/// a frame go early only then.
pub(crate) fn land_read_queued() -> bool {
    safe_land_read() > 0
}

/// A fence of ours that counts the frames the landing has read
/// ([`READ_FRAMES`]); made at the first use.
fn land_fence() -> Option<&'static windows::Win32::Graphics::Direct3D12::ID3D12Fence> {
    struct Fence(windows::Win32::Graphics::Direct3D12::ID3D12Fence);
    // SAFETY: D3D12 fences are free-threaded.
    unsafe impl Send for Fence {}
    // SAFETY: as above.
    unsafe impl Sync for Fence {}
    static FENCE: std::sync::OnceLock<Option<Fence>> = std::sync::OnceLock::new();
    FENCE
        .get_or_init(|| {
            let host = super::host()?;
            // SAFETY: a plain fence of ours, from the frames read so far
            // (a later count signals it again).
            let read = READ_FRAMES.load(Ordering::Acquire);
            unsafe { host.device.CreateFence::<windows::Win32::Graphics::Direct3D12::ID3D12Fence>(read, windows::Win32::Graphics::Direct3D12::D3D12_FENCE_FLAG_NONE) }
                .ok()
                .map(Fence)
        })
        .as_ref()
        .map(|f| &f.0)
}

/// The landing has read what flights through submission `number` wrote
/// (before it puts anything into title memory or tells the title).
pub(crate) fn landed_read(number: u64) {
    let mut presents = PRESENTS.lock().unwrap_or_else(|e| e.into_inner());
    let mut read = 0;
    while presents.front().is_some_and(|&p| p <= number) {
        presents.pop_front();
        read += 1;
    }
    drop(presents);
    if read > 0 {
        let frames = READ_FRAMES.fetch_add(read, Ordering::AcqRel) + read;
        if safe_land_read() > 0
            && let Some(fence) = land_fence()
        {
            // SAFETY: our fence; a plain signal from the CPU.
            let _ = unsafe { fence.Signal(frames) };
        }
    }
}

/// [`safe_land_read`] `1`: before a submission of frame `frame` (the frame
/// prepared when the submission was) goes to `queue`, the queue waits until
/// the landing has read every earlier frame. Counted when it has not yet.
pub(crate) fn queue_waits_for_land_read(queue: &windows::Win32::Graphics::Direct3D12::ID3D12CommandQueue, frame: u64) {
    if safe_land_read() == 0 || READ_FRAMES.load(Ordering::Acquire) >= frame {
        return;
    }
    let Some(fence) = land_fence() else {
        return;
    };
    // SAFETY: our fence, signalled by the landing thread, which lands the
    // flights ahead of this one on the queue without waiting for it.
    if unsafe { queue.Wait(fence, frame) }.is_ok() {
        STATS[LAND_READ][0].fetch_add(1, Ordering::Relaxed);
    }
}

/// [`safe_land_read`] `2`: before a submission is prepared, waits until
/// every frame before the one prepared now has landed (`landed`: whether
/// submission `n` has). On the submitting thread, under the submission lock.
pub(crate) fn wait_landed(landed: impl Fn(u64) -> bool, wait: impl FnOnce(u64)) {
    if safe_land_read() < 2 {
        return;
    }
    let last = LAST_PRESENT.load(Ordering::Acquire);
    if last == 0 || landed(last) {
        return;
    }
    let waiting = std::time::Instant::now();
    wait(last);
    STATS[LANDED][0].fetch_add(1, Ordering::Relaxed);
    STATS[LANDED][1].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// For the relay's frame line: per path, waits and ms per frame, and the
/// waits given up since the last line.
pub(crate) fn line_part(frames: f64) -> String {
    let names = ["in place", "staging", "descriptors", "frame clock", "queue waits for landing reads", "waits for landings"];
    let mut out = format!(
        "stores held for a frame on the card (VICTORY_INPLACE_WRITES_HELD={}, VICTORY_STAGING_HELD={}, VICTORY_SAFE_DESCRIPTORS={}, \
         VICTORY_SAFE_FRAME_CLOCK={}, VICTORY_SAFE_LAND_READ={}):",
        in_place_level(),
        u8::from(staging_held()),
        safe_descriptors(),
        safe_frame_clock(),
        safe_land_read()
    );
    for (i, name) in names.iter().enumerate() {
        let [n, us, gave] = STATS[i].each_ref().map(|s| s.swap(0, Ordering::Relaxed));
        out.push_str(&format!(" {name} {:.2} ({:.2} ms, {gave} given up)", n as f64 / frames, us as f64 / 1000.0 / frames));
        if i + 1 < names.len() {
            out.push(',');
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn targets_follow_the_presents_sent() {
        // Nothing sent: nothing to wait for.
        assert_eq!(target(Behind::EarlierFrames, 0, 0), 0);
        assert_eq!(target(Behind::OneFrame, 1, 9), 0);
        for (k, fence) in [(0u64, 10u64), (1, 20), (2, 30)] {
            FRAME_FENCES[k as usize % RING].store(fence, Ordering::Relaxed);
        }
        // Three presents sent (frame 3 prepared): every earlier frame is
        // through frame 2's present, one behind is through frame 1's.
        assert_eq!(target(Behind::EarlierFrames, 3, 35), 30);
        assert_eq!(target(Behind::OneFrame, 3, 35), 20);
        assert_eq!(target(Behind::All, 3, 35), 35);
        // A frame not sent yet, or forgotten, waits for nothing.
        assert_eq!(fence_of(3, 3), 0);
        assert_eq!(fence_of(0, 3 + RING as u64), 0);
        assert_eq!(fence_of(1, 3), 20);
    }

    #[test]
    fn levels_read_as_documented() {
        // (Names no other test or the launcher sets.)
        assert_eq!(level_of("VICTORY_TEST_FRAMEHOLDS_UNSET", 1), 1);
        assert_eq!(level_of("VICTORY_TEST_FRAMEHOLDS_UNSET", 0), 0);
    }

    #[test]
    fn frames_let_go_early_wait_on_the_queue_for_the_landings_reads() {
        // Off unless asked, or with the frame limit by ranges.
        assert_eq!(land_read_level(0, false, true), 0);
        assert_eq!(land_read_level(0, true, true), 1);
        assert_eq!(land_read_level(2, true, true), 2);
        assert_eq!(land_read_level(2, false, true), 2);
        // Never without the fetches on a queue of their own.
        assert_eq!(land_read_level(0, true, false), 0);
        assert_eq!(land_read_level(2, true, false), 0);
    }

    #[test]
    fn frames_let_go_early_hold_the_title_two_frames_behind() {
        assert_eq!(frame_clock_level(0, false), 0);
        assert_eq!(frame_clock_level(0, true), 1);
        assert_eq!(frame_clock_level(2, true), 2);
        assert_eq!(frame_clock_level(1, false), 1);
    }
}
