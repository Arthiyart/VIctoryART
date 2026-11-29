//! Buffers of ours that nothing needed for a while go back to the system.
//!
//! From ReTerryDavis/ReVIctory a64e9586c (its `vram.rs` part; ported by
//! hand, the histories are unrelated). Each maker keeps its spares at the
//! most it ever needed at once: the buffers what goes up is copied through
//! (`host::upq`), those views of targets in another format are copied
//! through (`texture::alias`), spare batch buffers, what submissions send
//! (`host::send`) and empty blocks of staging buffers (`pool`). Upstream, at
//! the end of a run, 248 + 257 + 64 MB of the card's memory and 584 + 896 MB
//! of the PC's stood there for nothing.
use std::sync::atomic::AtomicU64;

/// Whether the spares go after [`TRIM_AFTER_MS`] unused
/// (`VICTORY_TRIM_IDLE`; `0`: kept, as before; `1`: on). Unset: on with 20
/// GiB of RAM or less ([`crate::residency::small_host_ram`]), off above, as
/// before.
pub(crate) fn trim_idle() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::residency::on_small_host("VICTORY_TRIM_IDLE"))
}

/// How long something of ours must have been unused to go ([`trim_idle`]).
pub(crate) const TRIM_AFTER_MS: u64 = 10_000;

/// Of `things` (bytes, and how long each has been unused in ms), those to
/// let go: unused for [`TRIM_AFTER_MS`] or longer, the biggest first, until
/// all that is left comes to `keep` bytes or less.
pub(crate) fn idle_beyond(things: &[(u64, u64)], keep: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..things.len()).filter(|&i| things[i].1 >= TRIM_AFTER_MS).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(things[i].0));
    let mut left: u64 = things.iter().map(|t| t.0).sum();
    let mut go = Vec::new();
    for i in order {
        if left <= keep {
            break;
        }
        left -= things[i].0;
        go.push(i);
    }
    go
}

/// The spares of something interchangeable that nobody needed lately: the
/// fewest there were at any taking since they were last asked about.
pub(crate) struct Spare {
    fewest: usize,
    since: u64,
}

impl Spare {
    pub(crate) const fn new() -> Spare {
        Spare { fewest: usize::MAX, since: 0 }
    }

    /// One is taken (or given back): `left` spares are there after it.
    pub(crate) fn left(&mut self, left: usize) {
        self.fewest = self.fewest.min(left);
    }

    /// At `now` (ms), with `have` spares: how many of them were never needed
    /// in the last [`TRIM_AFTER_MS`]; 0 if that has not passed since they were
    /// last asked about.
    pub(crate) fn unneeded(&mut self, have: usize, now: u64) -> usize {
        let first = self.since == 0;
        if !first && now < self.since.saturating_add(TRIM_AFTER_MS) {
            return 0;
        }
        self.since = now.max(1);
        let fewest = std::mem::replace(&mut self.fewest, have);
        if first { 0 } else { fewest.min(have) }
    }
}

/// Since the start: bytes of the card's memory and of the PC's given back
/// for being unused ([`trim_idle`]).
pub(crate) static TRIMMED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

#[cfg(test)]
mod tests {
    use super::*;
    const MB: u64 = 1 << 20;

    #[test]
    fn what_is_unused_for_long_goes_the_biggest_first() {
        let long = TRIM_AFTER_MS;
        let things = [(216 * MB, long + 1), (8 * MB, long), (16 * MB, 40), (512 * MB, long - 1)];
        // What was needed lately stays, however big.
        assert_eq!(idle_beyond(&things, 0), [0, 1]);
        assert_eq!(idle_beyond(&things, 540 * MB), [0]);
        assert_eq!(idle_beyond(&things, 752 * MB), Vec::<usize>::new());
        assert_eq!(idle_beyond(&[], 0), Vec::<usize>::new());
    }

    #[test]
    fn spares_nobody_took_in_a_while_are_unneeded() {
        let mut spare = Spare::new();
        // The first asking begins the count.
        assert_eq!(spare.unneeded(64, 1_000), 0);
        // 64 there, 50 taken at most at once, all given back.
        spare.left(14);
        spare.left(64);
        assert_eq!(spare.unneeded(64, 5_000), 0, "not long enough");
        assert_eq!(spare.unneeded(64, 11_000), 14);
        // Nothing taken since: all of the 50 left.
        assert_eq!(spare.unneeded(50, 21_000), 50);
        // All taken at once: none to spare.
        spare.left(0);
        assert_eq!(spare.unneeded(50, 31_000), 0);
    }
}
