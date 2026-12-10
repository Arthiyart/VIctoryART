//! `VICTORY_HEAP_TABLES_CACHE` (off by default): a draw state remembers the
//! GPU address [`super::State::heap_buffers`] and
//! [`super::State::heap_strides`] gave last, with the host list (and its
//! reset count) and the heaps it was for. Asked again for the same, it
//! gives it back without looking the heap up and asking the list's set of
//! first uses: the heap pass and the table's keep are once per list
//! already, so nothing else would have been done.
//!
//! `=check`: the slow path still runs every time, and an address that
//! differs from the remembered one, or a remembered list that has not seen
//! the key, is counted and logged (it should stay 0).
//!
//! From Jhonatanx1/RDNA1-RX5700XT 6785ea5 (Jhonatanx1), carried from
//! DanShag/deVIant 45b3d55 (DanShag), itself from CNF Larp build 67a25de
//! (`LARP_FAST_HEAP_TABLES`; that source is published without its authors'
//! names). GPL-3.0-or-later. Adapted: keyed by the host list's resets too,
//! so a list reset and used again by the same state is not taken for the
//! one remembered.

use std::sync::atomic::{AtomicU64, Ordering};

/// Off, on, or on with the slow path compared each time.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Mode {
    Off,
    On,
    Check,
}

fn parse(value: Option<&std::ffi::OsStr>) -> Mode {
    match value.and_then(|v| v.to_str()) {
        None | Some("0") | Some("") => Mode::Off,
        Some(v) if v.eq_ignore_ascii_case("check") => Mode::Check,
        Some(_) => Mode::On,
    }
}

pub(super) fn mode() -> Mode {
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse(std::env::var_os("VICTORY_HEAP_TABLES_CACHE").as_deref());
        tracing::info!(?mode, "heap stride tables remembered per draw state (VICTORY_HEAP_TABLES_CACHE)");
        mode
    })
}

/// What was given last for one of the two tables: host list, its resets,
/// heaps, GPU address (0: nothing).
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(super) struct Entry {
    list: usize,
    resets: u64,
    heaps: [usize; 2],
    gpu: u64,
}

impl Entry {
    pub(super) fn new(list: usize, resets: u64, heaps: [usize; 2], gpu: u64) -> Entry {
        Entry { list, resets, heaps, gpu }
    }

    /// The address remembered for the same list, resets and heaps.
    pub(super) fn hit(&self, list: usize, resets: u64, heaps: [usize; 2]) -> Option<u64> {
        (self.gpu != 0 && self.list == list && self.resets == resets && self.heaps == heaps).then_some(self.gpu)
    }
}

/// Since the start: given from memory, looked up, differed (`=check`).
static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

pub(super) fn hit() {
    count(0);
}

pub(super) fn missed() {
    count(1);
}

/// `=check`: the remembered address was not the slow path's.
pub(super) fn differed(remembered: u64, slow: Option<u64>) {
    let n = COUNTS[2].fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::warn!(
            n,
            remembered = format_args!("{remembered:#x}"),
            slow = format_args!("{:#x}", slow.unwrap_or(0)),
            "a remembered heap stride table differs from the slow path's (VICTORY_HEAP_TABLES_CACHE=check)"
        );
    }
}

fn count(i: usize) {
    let n = COUNTS[i].fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() && n >= 1024 {
        tracing::info!(
            remembered = COUNTS[0].load(Ordering::Relaxed),
            looked_up = COUNTS[1].load(Ordering::Relaxed),
            differed = COUNTS[2].load(Ordering::Relaxed),
            "heap stride tables given from memory, looked up, and differing (check), since the start (VICTORY_HEAP_TABLES_CACHE)"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;

    #[test]
    fn heap_tables_cache_parses_and_matches_only_the_same_key() {
        assert_eq!(parse(None), Mode::Off);
        assert_eq!(parse(Some(OsStr::new("0"))), Mode::Off);
        assert_eq!(parse(Some(OsStr::new("1"))), Mode::On);
        assert_eq!(parse(Some(OsStr::new("Check"))), Mode::Check);
        let e = Entry::new(0x100, 3, [0x10, 0x20], 0xabc000);
        assert_eq!(e.hit(0x100, 3, [0x10, 0x20]), Some(0xabc000));
        assert_eq!(e.hit(0x200, 3, [0x10, 0x20]), None);
        assert_eq!(e.hit(0x100, 4, [0x10, 0x20]), None, "the list was reset");
        assert_eq!(e.hit(0x100, 3, [0x30, 0x20]), None, "another heap");
        assert_eq!(Entry::default().hit(0, 0, [0, 0]), None, "nothing remembered");
    }
}
