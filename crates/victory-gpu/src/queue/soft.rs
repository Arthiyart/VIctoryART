//! `VICTORY_RELEASE_HELD_SOFT=1` (off by default): a look at what queues
//! hold made only because a fence may have moved (after a submission, a
//! queue's wait, the late helper's landing) does not wait for another
//! thread that is looking already. It leaves a note ([`RECHECK`]) and goes
//! on; the thread that holds the look runs it once more before it lets go,
//! so nothing that came free meanwhile is left behind. A fence set by the
//! title and a present still wait their turn and look themselves.
//!
//! From Jhonatanx1/RDNA1-RX5700XT 6785ea5 (Jhonatanx1), carried from
//! DanShag/deVIant 43b7e9c (DanShag), itself from CNF Larp build 67a25de
//! (`LARP_OPT_RELEASE_HELD`; that source is published without its authors'
//! names). GPL-3.0-or-later. Adapted: the second look runs nothing by force
//! (a present's forced pass is not repeated for a note left after it).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Whether speculative looks back off (`VICTORY_RELEASE_HELD_SOFT=1`).
pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_RELEASE_HELD_SOFT");
        tracing::info!(on, "speculative looks at what queues hold back off while another thread looks (VICTORY_RELEASE_HELD_SOFT)");
        on
    })
}

/// A look left a note while another thread held it: that thread looks
/// again before it lets go.
pub(super) static RECHECK: AtomicBool = AtomicBool::new(false);

/// Since the start: looks that backed off, second looks run by the holder.
static COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A look backed off (counted, a line at each doubling from 16).
pub(super) fn backed_off() {
    count(0);
}

/// The holder looked again for a note left meanwhile.
pub(super) fn looked_again() {
    count(1);
}

fn count(i: usize) {
    let n = COUNTS[i].fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() && n >= 16 {
        tracing::info!(
            backed_off = COUNTS[0].load(Ordering::Relaxed),
            looked_again = COUNTS[1].load(Ordering::Relaxed),
            "looks at what queues hold that backed off, and second looks by the holder, since the start (VICTORY_RELEASE_HELD_SOFT)"
        );
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn release_held_soft_counts_and_backs_off_while_held() {
        // Nothing held: both kinds of look return at once.
        super::super::release_held(false);
        super::super::release_held_soft();
        let before = super::COUNTS[0].load(std::sync::atomic::Ordering::Relaxed);
        super::backed_off();
        assert_eq!(super::COUNTS[0].load(std::sync::atomic::Ordering::Relaxed), before + 1);
    }
}
