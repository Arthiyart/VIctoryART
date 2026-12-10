//! A copy in our memory of a view heap's table of strides and view
//! addresses (`VICTORY_VIEW_MIRROR=1`, off by default;
//! `VICTORY_VIEW_MIRROR=check`: also reads back the table where a write was
//! left out and counts the ones that differ).
//!
//! Every make of a slot writes its stride word and its view's title address
//! (three dwords, `victory_shader::emit::SLOT_STRIDES` and `VIEW_ADDRESSES`)
//! into an upload buffer: write-combined memory, where each store costs a
//! bus write, though most makes write what the slot already had (the same
//! view made again, a null over a null). Here each dword written is also
//! kept in a copy of ours, and a write the copy says changes nothing is left
//! out.
//!
//! Exact: the table is zeroed when made, as is the copy, and every write to
//! it goes through [`Mirror::put`] while the switch is on, so the copy is
//! what the table holds. Two threads writing the same dword at once (which
//! the layer does not do for one slot: a title slot is made under its
//! slot's make, a dynamic one by the list that owns it) could leave the
//! copy and the table apart; `put` writes again until the copy reads what it
//! wrote, and the check mode counts any that still differ.
//!
//! From CNF Larp `LARP_OPT_VIEW_MIRROR` (GPL-3.0-or-later), as seen in
//! Jhonatanx1/RDNA1-RX5700XT 6785ea5 (Jhonatanx1): there the strides only;
//! here the view addresses too.
//!
//! Its line, with the descriptor sync line: dwords written, left out, and
//! under check those found different.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

use victory_shader::emit::{SLOT_STRIDES_COUNT, VIEW_ADDRESSES};

/// How the switch is set.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Off,
    On,
    Check,
}

fn mode_of(spec: Option<&str>) -> Mode {
    match spec.map(str::trim) {
        Some("check") => Mode::Check,
        Some(v) if !v.is_empty() && v != "0" => Mode::On,
        _ => Mode::Off,
    }
}

fn mode() -> Mode {
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let m = mode_of(std::env::var("VICTORY_VIEW_MIRROR").ok().as_deref());
        if m != Mode::Off {
            tracing::info!(mode = ?m, "view heap strides and view addresses kept in a copy, unchanged ones not written again (VICTORY_VIEW_MIRROR; from CNF Larp OPT_VIEW_MIRROR)");
        }
        m
    })
}

/// Since the last line: dwords written, left out, found different (check).
static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The copy of one heap's table: per slot its stride word, then its two
/// address dwords (empty while the switch is off).
pub(crate) struct Mirror {
    held: Box<[AtomicU32]>,
    /// Slots it covers.
    slots: usize,
}

impl Mirror {
    /// A copy for a heap of `slots` slots with a table (`table`: it has one).
    pub(crate) fn new(table: bool, slots: usize) -> Self {
        let slots = if table && mode() != Mode::Off { slots.min(SLOT_STRIDES_COUNT as usize) } else { 0 };
        Self { held: (0..slots * 3).map(|_| AtomicU32::new(0)).collect(), slots }
    }

    /// Writes `word` at dword `at` of the table at `data` (`cell`: its place
    /// in the copy), unless the copy says it is there already.
    #[inline]
    fn write(&self, data: usize, at: usize, cell: Option<usize>, word: u32) {
        let target = (data as *mut u32).wrapping_add(at);
        let Some(held) = cell.and_then(|c| self.held.get(c)) else {
            // SAFETY: inside the mapping (the caller's index is in the table).
            unsafe { target.write_volatile(word) };
            return;
        };
        if held.swap(word, Relaxed) == word {
            COUNTS[1].fetch_add(1, Relaxed);
            if mode() == Mode::Check {
                // SAFETY: as below.
                let there = unsafe { target.read_volatile() };
                if there != word {
                    COUNTS[2].fetch_add(1, Relaxed);
                    // SAFETY: as below.
                    unsafe { target.write_volatile(word) };
                }
            }
            return;
        }
        COUNTS[0].fetch_add(1, Relaxed);
        let mut word = word;
        loop {
            // SAFETY: inside the mapping; shaders read it while we write (a
            // single aligned dword: either value is one the slot had).
            unsafe { target.write_volatile(word) };
            let now = held.load(Relaxed);
            if now == word {
                break;
            }
            word = now;
        }
    }

    /// Writes slot `index`'s stride word.
    #[inline]
    pub(crate) fn stride(&self, data: usize, index: u32, word: u32) {
        let i = index as usize;
        self.write(data, i, (i < self.slots).then_some(3 * i), word);
    }

    /// Writes slot `index`'s view address (low dword first).
    #[inline]
    pub(crate) fn address(&self, data: usize, index: u32, address: u64) {
        let i = index as usize;
        let at = VIEW_ADDRESSES as usize / 4 + 2 * i;
        let cell = (i < self.slots).then_some(3 * i + 1);
        self.write(data, at, cell, address as u32);
        self.write(data, at + 1, cell.map(|c| c + 1), (address >> 32) as u32);
    }
}

/// With the descriptor sync line: what the copy did per frame over `frames`.
pub(crate) fn line(frames: f64) {
    if mode() == Mode::Off {
        return;
    }
    let [written, left, differ] = [0, 1, 2].map(|i| COUNTS[i].swap(0, Relaxed));
    tracing::info!(
        "view heap table dwords per frame (VICTORY_VIEW_MIRROR): {:.0} written, {:.0} left out as unchanged ({:.1} %), {:.2} found different (check)",
        written as f64 / frames,
        left as f64 / frames,
        100.0 * left as f64 / (written + left).max(1) as f64,
        differ as f64 / frames
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_reads_the_switch() {
        assert_eq!(mode_of(None), Mode::Off);
        assert_eq!(mode_of(Some("0")), Mode::Off);
        assert_eq!(mode_of(Some("1")), Mode::On);
        assert_eq!(mode_of(Some("check")), Mode::Check);
    }

    #[test]
    fn unchanged_dwords_are_left_out() {
        let slots = 4usize;
        let m = Mirror { held: (0..slots * 3).map(|_| AtomicU32::new(0)).collect(), slots };
        let mut table = vec![0u32; (VIEW_ADDRESSES as usize / 4) + 2 * slots];
        let data = table.as_mut_ptr() as usize;
        m.stride(data, 1, 16);
        assert_eq!(table[1], 16);
        // A sentinel: a write the copy says changes nothing does not land.
        table[1] = 999;
        m.stride(data, 1, 16);
        assert_eq!(table[1], 999);
        m.stride(data, 1, 32);
        assert_eq!(table[1], 32);
        let a = VIEW_ADDRESSES as usize / 4;
        m.address(data, 2, 0x1_2345_6789);
        assert_eq!((table[a + 4], table[a + 5]), (0x2345_6789, 1));
        table[a + 4] = 7;
        m.address(data, 2, 0x1_2345_6789);
        assert_eq!(table[a + 4], 7);
        // Past the copy: always written.
        m.stride(data, 5, 0);
        let none = Mirror { held: Box::new([]), slots: 0 };
        table[0] = 5;
        none.stride(data, 0, 0);
        assert_eq!(table[0], 0);
    }
}
