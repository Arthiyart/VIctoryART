//! Why refreshes send bytes that did not change (`VICTORY_RESEND_CENSUS=1`,
//! off by default): a diagnostic for the copies' share of the frame.
//!
//! The copies' census (`crate::census`) compares the first bytes of the
//! range a draw asked for, which are mostly not the bytes the refresh
//! copied (a refresh copies only pages written since, and a draw asks for a
//! whole buffer). This one looks at the bytes actually moved, where they
//! are moved ([`crate::shadow::Shadow`]'s `take`), before they are: of
//! them, the dwords and the 4 KiB parts that held another value than the
//! copy had; why they were moved (a 64 KiB page the range holds only in
//! part, which a copy can never note as taken; a page never taken; a page
//! the write watch says was written since; memory nobody watches, copied
//! whole); and how many of them were moved already earlier in the same
//! frame, by the same copy or by another copy of the same title memory.
//! And the time refreshes took, by where the copy is.
//!
//! What it costs when on: the bytes moved are read once more from title
//! memory and compared with the copy (the CPU's side for copies in the
//! card's memory; a window in card memory the CPU maps is read through the
//! bus, so one run in [`MAPPED_EVERY`] and at most [`MAPPED_BYTES`] of it),
//! and a map of 4 KiB pages under a lock per run moved.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::census::{BAR_WINDOW, CARD_BUFFER, CARD_WINDOW, IN_PLACE, PC_BUFFER, PC_WINDOW};

const KINDS: usize = 6;
const KIND_NAMES: [&str; KINDS] = ["in place", "BAR windows", "card windows", "card buffers", "PC windows", "PC buffers"];

/// Why a refresh moved bytes.
pub(crate) const PARTIAL: usize = 0;
pub(crate) const FIRST: usize = 1;
pub(crate) const WRITTEN: usize = 2;
pub(crate) const UNWATCHED: usize = 3;
const REASONS: usize = 4;
const REASON_NAMES: [&str; REASONS] =
    ["64 KiB page held in part (never noted taken)", "page never taken", "page written since (write watch)", "memory not watched (whole)"];

/// One run moved into a window in card memory the CPU maps in this many is
/// compared (reading it goes over the bus).
pub(crate) const MAPPED_EVERY: u64 = 8;
/// And at most this many bytes of it.
pub(crate) const MAPPED_BYTES: usize = 4 << 10;

const PART: usize = 4 << 10;

/// `VICTORY_RESEND_CENSUS=1`.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_RESEND_CENSUS"))
}

/// Since the last line, by kind and reason: bytes moved (asked of `take`).
static MOVED: [[AtomicU64; REASONS]; KINDS] = [const { [const { AtomicU64::new(0) }; REASONS] }; KINDS];
/// Since the last line, by kind: bytes compared, of them in dwords that
/// held another value, of them in 4 KiB parts that held another value.
static COMPARED: [[AtomicU64; 3]; KINDS] = [const { [const { AtomicU64::new(0) }; 3] }; KINDS];
/// Since the last line, by kind and reason: bytes compared, of them changed
/// (by dword).
static BY_REASON: [[[AtomicU64; 2]; REASONS]; KINDS] = [const { [const { [const { AtomicU64::new(0) }; 2] }; REASONS] }; KINDS];
/// Since the last line, by kind: bytes moved whose 4 KiB page was moved
/// already this frame, by the same copy, by another copy.
static AGAIN: [[AtomicU64; 2]; KINDS] = [const { [const { AtomicU64::new(0) }; 2] }; KINDS];
/// Since the last line, by kind: ns refreshes took, refreshes.
static TIME: [[AtomicU64; 2]; KINDS] = [const { [const { AtomicU64::new(0) }; 2] }; KINDS];
/// Since the last line: bytes `VICTORY_PAGE_COVER` kept from being moved.
pub(crate) static COVER_KEPT: AtomicU64 = AtomicU64::new(0);
/// Runs into mapped windows seen, for [`MAPPED_EVERY`].
static MAPPED_RUNS: AtomicU64 = AtomicU64::new(0);
/// Frames presented.
static FRAME: AtomicU64 = AtomicU64::new(0);

/// This frame's 4 KiB pages of title memory moved, with the copy that moved
/// each first; the frame they are of.
static SEEN: Mutex<(u64, Option<HashMap<u64, u64>>)> = Mutex::new((0, None));

/// A frame was presented.
pub(crate) fn presented() {
    if on() {
        FRAME.fetch_add(1, Relaxed);
    }
}

/// A refresh of a copy of kind `kind` took `ns`.
pub(crate) fn timed(kind: usize, ns: u64) {
    let k = kind.min(KINDS - 1);
    TIME[k][0].fetch_add(ns, Relaxed);
    TIME[k][1].fetch_add(1, Relaxed);
}

/// A refresh decided to move `bytes` for `reason` (before 4 KiB parts are cut out).
pub(crate) fn decided(kind: usize, reason: usize, bytes: u64) {
    MOVED[kind.min(KINDS - 1)][reason.min(REASONS - 1)].fetch_add(bytes, Relaxed);
}

/// Whether a run into a copy of kind `kind` is compared, and how many bytes
/// of it at most.
pub(crate) fn compare_cap(kind: usize) -> Option<usize> {
    if kind == BAR_WINDOW {
        return MAPPED_RUNS.fetch_add(1, Relaxed).is_multiple_of(MAPPED_EVERY).then_some(MAPPED_BYTES);
    }
    Some(usize::MAX)
}

/// Title memory `[address, ..)` is about to be moved into a copy of kind
/// `kind` (number `copy`) for `reason`: `title` as read now, `held` what the
/// copy holds there (the first bytes of the run, or all of it). `len` is the
/// whole run.
pub(crate) fn moving(kind: usize, reason: usize, copy: u64, address: usize, len: usize, title: &[u8], held: &[u8]) {
    let k = kind.min(KINDS - 1);
    let r = reason.min(REASONS - 1);
    let n = title.len().min(held.len());
    if n != 0 {
        let (dwords, parts) = changed(address, &title[..n], &held[..n]);
        COMPARED[k][0].fetch_add(n as u64, Relaxed);
        COMPARED[k][1].fetch_add(dwords, Relaxed);
        COMPARED[k][2].fetch_add(parts, Relaxed);
        BY_REASON[k][r][0].fetch_add(n as u64, Relaxed);
        BY_REASON[k][r][1].fetch_add(dwords, Relaxed);
    }
    let frame = FRAME.load(Relaxed);
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.0 != frame || seen.1.is_none() {
        *seen = (frame, Some(HashMap::new()));
    }
    let map = seen.1.as_mut().expect("set above");
    let (same, other) = again(map, copy, address, len);
    AGAIN[k][0].fetch_add(same, Relaxed);
    AGAIN[k][1].fetch_add(other, Relaxed);
}

/// Of `[address, address + len)`, the bytes whose 4 KiB page `map` holds
/// already (moved this frame): by the copy `copy`, by another. The pages
/// not held are noted as `copy`'s.
fn again(map: &mut HashMap<u64, u64>, copy: u64, address: usize, len: usize) -> (u64, u64) {
    let (mut same, mut other) = (0, 0);
    let mut at = address;
    let end = address + len;
    while at < end {
        let next = ((at / PART + 1) * PART).min(end);
        let n = (next - at) as u64;
        match map.get(&((at / PART) as u64)) {
            Some(&c) if c == copy => same += n,
            Some(_) => other += n,
            None => {
                map.insert((at / PART) as u64, copy);
            }
        }
        at = next;
    }
    (same, other)
}

/// Of `title` against `held` (both at title address `address`): the bytes of
/// dwords that differ, and the bytes of 4 KiB parts (of title memory) with
/// a dword that differs.
fn changed(address: usize, title: &[u8], held: &[u8]) -> (u64, u64) {
    let (mut dwords, mut parts) = (0u64, 0u64);
    let mut at = 0;
    while at < title.len() {
        let next = ((((address + at) / PART) + 1) * PART - address).min(title.len());
        let d: u64 = title[at..next]
            .chunks(4)
            .zip(held[at..next].chunks(4))
            .filter(|(a, b)| a != b)
            .map(|(a, _)| a.len() as u64)
            .sum();
        dwords += d;
        if d != 0 {
            parts += (next - at) as u64;
        }
        at = next;
    }
    (dwords, parts)
}

/// The line, with the frame-rate lines.
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let take = |a: &AtomicU64| a.swap(0, Relaxed);
    let mb = |v: u64| v as f64 / frames / 1e6;
    let pc = |part: u64, of: u64| if of == 0 { 0.0 } else { part as f64 * 100.0 / of as f64 };
    let mut kinds = Vec::new();
    for k in [CARD_BUFFER, BAR_WINDOW, CARD_WINDOW, PC_BUFFER, PC_WINDOW, IN_PLACE] {
        let moved: Vec<u64> = MOVED[k].iter().map(take).collect();
        let total: u64 = moved.iter().sum();
        let [looked, dwords, parts] = [0, 1, 2].map(|i| take(&COMPARED[k][i]));
        let [same, other] = [0, 1].map(|i| take(&AGAIN[k][i]));
        let [ns, calls] = [0, 1].map(|i| take(&TIME[k][i]));
        let reasons: Vec<String> = (0..REASONS)
            .filter(|&r| moved[r] != 0)
            .map(|r| {
                let [l, c] = [0, 1].map(|i| take(&BY_REASON[k][r][i]));
                format!("{} {:.1} MB ({:.0}% changed)", REASON_NAMES[r], mb(moved[r]), pc(c, l))
            })
            .collect();
        (0..REASONS).for_each(|r| (0..2).for_each(|i| BY_REASON[k][r][i].store(0, Relaxed)));
        if total == 0 && calls == 0 {
            continue;
        }
        kinds.push(format!(
            "{}: {:.2} ms in {:.0} refreshes, {:.1} MB moved [{}]; of {:.2} MB compared {:.1}% in dwords that changed, {:.1}% in 4 KiB parts \
             that changed; moved again this frame {:.1} MB by the same copy, {:.1} MB by another copy",
            KIND_NAMES[k],
            ns as f64 / 1e6 / frames,
            calls as f64 / frames,
            mb(total),
            reasons.join(", "),
            mb(looked),
            pc(dwords, looked),
            pc(parts, looked),
            mb(same),
            mb(other)
        ));
    }
    tracing::info!(
        "bytes refreshes moved, per frame, and why (VICTORY_RESEND_CENSUS=1): {}; kept from being moved by VICTORY_PAGE_COVER {:.1} MB",
        kinds.join("; "),
        mb(take(&COVER_KEPT))
    );
}

#[cfg(test)]
mod tests {
    use super::{again, changed};
    use std::collections::HashMap;

    /// Changes count by dword, and their 4 KiB parts of title memory whole
    /// (cut where title memory's parts are, not the run's).
    #[test]
    fn changed_counts_dwords_and_parts_of_title_memory() {
        let a = vec![0u8; 8192];
        let mut b = a.clone();
        assert_eq!(changed(0x1000, &a, &b), (0, 0));
        b[5] = 1;
        assert_eq!(changed(0x1000, &a, &b), (4, 4096));
        // The run begins 0x800 into a part: its first part is 0x800 long.
        assert_eq!(changed(0x1800, &a, &b), (4, 2048));
        b[4096 + 3000] = 1;
        assert_eq!(changed(0x1000, &a, &b), (8, 8192));
    }

    /// A page moved twice in a frame counts, by the same copy or another.
    #[test]
    fn pages_moved_again_are_told_by_copy() {
        let mut map = HashMap::new();
        assert_eq!(again(&mut map, 1, 0x10000, 0x2000), (0, 0));
        assert_eq!(again(&mut map, 1, 0x10800, 0x800), (0x800, 0));
        assert_eq!(again(&mut map, 2, 0x11000, 0x2000), (0, 0x1000));
    }
}
