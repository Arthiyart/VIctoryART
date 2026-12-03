//! What guarded blocks' write faults cost, and where (`VICTORY_FAULT_CLOCK=1`;
//! off by default: nothing is timed), and the switches that change how they
//! and our own writes share the guards' lock (`VICTORY_GUARD_OPEN_SHARED`),
//! and how many a block takes (`VICTORY_GUARD_FINE_GUESS`).
//!
//! The clock's line, per frame: write faults on guarded blocks (the title's,
//! and our own copies'), the time our handler took for them on the threads
//! that faulted (from its first instruction to its answer: the kernel's part,
//! the trap and the dispatch to the handler and back, ~1.5-3 us a fault more,
//! is not in it: `fault_bench`), the longest; of that time, the waits for the
//! guards' lock, for the block's claim (renderer port #6), for the fine
//! faults' lock ([`super::FINE`]), and the protection changes. Then the same
//! fine faults' lock waited for by everyone else (the submitting thread's
//! closes, the refreshes'), and what our own writes ([`super::writing`]:
//! landings, copies into title memory) took of the guards' lock alone:
//! how many, the wait and the time held.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether the clock runs (`VICTORY_FAULT_CLOCK=1`).
pub(super) fn on() -> bool {
    #[cfg(test)]
    {
        true
    }
    #[cfg(not(test))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| crate::switch::on("VICTORY_FAULT_CLOCK"))
    }
}

pub(super) const TITLE: usize = 0;
pub(super) const TITLE_NS: usize = 1;
pub(super) const OURS: usize = 2;
pub(super) const OURS_NS: usize = 3;
pub(super) const LOCK_NS: usize = 4;
pub(super) const CLAIM_NS: usize = 5;
pub(super) const FINE_NS: usize = 6;
pub(super) const PROTECT_NS: usize = 7;
pub(super) const MOST_NS: usize = 8;
pub(super) const OTHER_FINE_NS: usize = 9;
pub(super) const OTHER_FINE: usize = 10;
pub(super) const WRITING: usize = 11;
pub(super) const WRITING_WAIT_NS: usize = 12;
pub(super) const WRITING_HELD_NS: usize = 13;
pub(super) const WRITING_SHARED: usize = 14;
pub(super) const FIRST: usize = 15;
pub(super) const LATER: usize = 16;
pub(super) const GUESSED: usize = 17;
pub(super) const ASK_LOCK_NS: usize = 18;
pub(super) const ASK_CLAIM_NS: usize = 19;

pub(super) static CLOCK: [AtomicU64; 20] = [const { AtomicU64::new(0) }; 20];

pub(super) fn add(what: usize, n: u64) {
    CLOCK[what].fetch_add(n, Relaxed);
}

pub(super) fn most(ns: u64) {
    CLOCK[MOST_NS].fetch_max(ns, Relaxed);
}

/// Nanoseconds since `t`, when the clock runs (0 else, and no clock read).
pub(super) fn since(t: Option<std::time::Instant>) -> u64 {
    t.map_or(0, |t| t.elapsed().as_nanos() as u64)
}

/// A start, when the clock runs.
pub(super) fn now() -> Option<std::time::Instant> {
    on().then(std::time::Instant::now)
}

/// The line, per frame (beside renderer port #6's).
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let [predicted, predicted_whole, later_views, later_noted] = super::predict_counts(frames);
    let n: Vec<f64> = CLOCK.iter().enumerate().map(|(i, c)| c.swap(0, Relaxed) as f64 / if i == MOST_NS { 1.0 } else { frames }).collect();
    let ms = |ns: f64| ns / 1e6;
    let per = |ns: f64, count: f64| if count > 0.0 { ns / 1e3 / count } else { 0.0 };
    tracing::info!(
        "guard faults per frame (VICTORY_FAULT_CLOCK=1): the title's {:.0}, {:.2} ms in our handler on its threads ({:.1} us each), ours {:.0} ({:.2} ms); \
         longest {:.0} us; of the handler's time: guards' lock {:.2} ms, claims {:.2} ms, fine faults' lock {:.2} ms, protection changes {:.2} ms; \
         fine faults {:.0} first in a clean block, {:.0} more parts of an open one, {:.0} parts opened by a guess (VICTORY_GUARD_FINE_GUESS={}); \
         of the more: {:.0} in a page with other views, {:.0} at a part already noted written; \
         predicted (VICTORY_GUARD_FINE_PREDICT={}): {:.0} parts opened, {:.1} blocks opened whole early; fine faults' maps {} (VICTORY_GUARD_FINE_SHARDS={}); \
         askings' waits: guards' lock {:.2} ms, claims {:.2} ms, fine faults' lock {:.2} ms over {:.0} takes; \
         our writes' guards opened {:.0} times ({:.0} of them shared, VICTORY_GUARD_OPEN_SHARED={}), {:.2} ms waiting, {:.2} ms held",
        n[TITLE],
        ms(n[TITLE_NS]),
        per(n[TITLE_NS], n[TITLE]),
        n[OURS],
        ms(n[OURS_NS]),
        n[MOST_NS] / 1e3,
        ms(n[LOCK_NS]),
        ms(n[CLAIM_NS]),
        ms(n[FINE_NS]),
        ms(n[PROTECT_NS]),
        n[FIRST],
        n[LATER],
        n[GUESSED],
        u8::from(guess()),
        later_views,
        later_noted,
        super::fine_predict(),
        predicted,
        predicted_whole,
        if super::fine_shards() { super::FINE_SHARDS } else { 1 },
        u8::from(super::fine_shards()),
        ms(n[ASK_LOCK_NS]),
        ms(n[ASK_CLAIM_NS]),
        ms(n[OTHER_FINE_NS]),
        n[OTHER_FINE],
        n[WRITING],
        n[WRITING_SHARED],
        u8::from(open_shared()),
        ms(n[WRITING_WAIT_NS]),
        ms(n[WRITING_HELD_NS]),
    );
}

/// Whether the first fine fault in a clean block opens, beside the 4 KiB it
/// hit, the parts the block was told written in at its last asking, and
/// notes them written (`VICTORY_GUARD_FINE_GUESS=1`; off by default; with
/// `VICTORY_GUARD_FINE`).
///
/// Why: a block the title writes every frame was made read-only whole at
/// each asking and then faulted once for each part it writes again (up to
/// [`super::fine_most`]): each a trap, our handler and a protection change
/// on the title's thread, 3-10 us with the process's threads busy, more
/// while the submitting thread closes blocks beside it (`fault_bench`).
/// The title writes the same parts frame after frame (ring buffers move
/// slowly): one fault opens them all, a protection change for each run of
/// neighbouring parts (one for most).
///
/// What is the same: a part opened by a guess is noted written at every view
/// of the page before it is opened, as a faulted part is, and told written at
/// the next asking whether the title wrote it or not; so what is told is
/// what was told before and the parts guessed (4 KiB each more for the
/// refreshes to compare, at most [`super::fine_most`] parts in all). No part
/// is opened that is not noted written. A guessed run the kernel refuses is
/// left read-only (still told written); the faulted part's own run refused,
/// the block is opened whole as before. The parts last told are kept by a
/// slot of a few bits of the block's number, checked by others of its bits;
/// a block told whole forgets them.
pub(super) fn guess() -> bool {
    #[cfg(test)]
    if let Some(on) = GUESS_IN_TEST.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| super::guard_fine() && crate::switch::on("VICTORY_GUARD_FINE_GUESS"))
}

/// Whether our own writes into guarded title memory ([`super::writing`]:
/// what a landing puts in directly, our copies into title memory) open the
/// guards they meet under the guards' lock shared, holding the claims of the
/// blocks they open (and of their pages' other views), as a write fault does
/// with renderer port #6 (`VICTORY_GUARD_OPEN_SHARED=1`; off by default;
/// with `VICTORY_PORT_GUARD=1`).
///
/// Why: such a write took the guards' lock alone, and held it across a
/// protection change for each block it opened. The six landing threads
/// queued for it with each other ("opening or noting guards", 19 ms a frame
/// of their time), and every write fault of the title's, which takes it
/// shared, waited behind them (2-3.5 ms a frame of the title's threads,
/// renderer port #6's line), as did the submitting thread's guarding.
///
/// What is the same: the blocks opened are those the lock alone would have
/// opened, each with its claim held (and its page's other views'), as
/// [`super::open_faulted`] holds them; nobody changes a block's state
/// without its claim or the lock alone. A block guarded by someone else
/// after the blocks were looked at is left as it is: as one guarded right
/// after the lock alone was let go, it is opened by the fault of the write
/// (ours go to the handler), and a write of the kernel's is kept from that
/// by [`super::kernel_writing`], as before.
pub(super) fn open_shared() -> bool {
    #[cfg(test)]
    if let Some(on) = OPEN_SHARED_IN_TEST.get() {
        return on && super::port_guard();
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| super::port_guard() && crate::switch::on("VICTORY_GUARD_OPEN_SHARED"))
}

#[cfg(test)]
thread_local! {
    /// [`guess`], for what this thread does (None: as set).
    pub(crate) static GUESS_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// [`open_shared`], for what this thread does (None: as set).
    pub(crate) static OPEN_SHARED_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}
