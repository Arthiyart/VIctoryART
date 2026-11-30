//! The copies' census (`VICTORY_COPY_CENSUS=1`, off by default): what the
//! frame line's "copies N ms N MB" are made of, for the zero-copy work.
//!
//! Per frame, the bytes refreshes copied from title memory into host copies
//! and the bytes they were asked for (draws' ranges), by where the copy is
//! (in place, a window in card memory the CPU maps, a copy in the card's
//! memory with a CPU side, a copy in the PC's memory; windows and title
//! buffers apart) and by the memory class the title asked for
//! (`crate::shadow::mem_class`); from one refresh in [`SAMPLE_EVERY`], how
//! many of the bytes it copied held another value than the copy had (what
//! the title really changed, against what a written page sends whole);
//! shader writes declared on copies in place; and the MiB of title memory
//! copied the most, with a `VICTORY_INPLACE_ONLY` value that names them
//! (`crate::inplace`).
//!
//! What it costs when on: a class look-up under the protections' shared lock
//! per refresh and per ask, a map of MiB under a lock per refresh, and the
//! sampled refreshes' bytes read twice (a window in card memory the CPU
//! maps is read through the bus: at most [`SAMPLE_MAPPED`] bytes of it).

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::shadow::mem_class;

/// Where a host copy is.
pub(crate) const IN_PLACE: usize = 0;
/// A window in card memory the CPU maps (`VICTORY_WINDOWS_BAR_MB`).
pub(crate) const BAR_WINDOW: usize = 1;
/// A window whose shaders' side is in the card's memory, with a CPU side.
pub(crate) const CARD_WINDOW: usize = 2;
/// A title buffer's copy in the card's memory, with a CPU side.
pub(crate) const CARD_BUFFER: usize = 3;
/// A window in the PC's memory, which shaders read over the bus.
pub(crate) const PC_WINDOW: usize = 4;
/// A title buffer's copy in the PC's memory.
pub(crate) const PC_BUFFER: usize = 5;
const KINDS: usize = 6;
const KIND_NAMES: [&str; KINDS] = ["in place", "BAR windows", "card windows", "card buffers", "PC windows", "PC buffers"];

/// One refresh in this many has its bytes compared before and after.
pub(crate) const SAMPLE_EVERY: u64 = 32;
/// The most bytes of a sampled refresh compared, in the PC's memory.
pub(crate) const SAMPLE_PC: usize = 256 << 10;
/// The same for a window in card memory the CPU maps (read over the bus).
pub(crate) const SAMPLE_MAPPED: usize = 4 << 10;
/// The MiB said on the line.
const TOP: usize = 8;

/// `VICTORY_COPY_CENSUS=1`: the census runs and its line is written.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_COPY_CENSUS"))
}

/// Since the last line, by kind and class: bytes asked, bytes copied.
static ASKED: [[AtomicU64; mem_class::COUNT]; KINDS] = [const { [const { AtomicU64::new(0) }; mem_class::COUNT] }; KINDS];
static COPIED: [[AtomicU64; mem_class::COUNT]; KINDS] = [const { [const { AtomicU64::new(0) }; mem_class::COUNT] }; KINDS];
/// Since the last line, by kind: refreshes that copied something.
static CALLS: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
/// Since the last line, by kind: sampled bytes compared, of them changed.
static SAMPLED: [[AtomicU64; 2]; KINDS] = [const { [const { AtomicU64::new(0) }; 2] }; KINDS];
/// Since the last line: shader writes declared on copies in place, bytes.
static IN_PLACE_WRITES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Refreshes seen, for [`sample_due`].
static TICKS: AtomicU64 = AtomicU64::new(0);

/// Since the last line: bytes copied per MiB of title memory, with the kind
/// and class of the last copy that took them.
static HOT: Mutex<Option<HashMap<u64, (u64, u8, u8)>>> = Mutex::new(None);

/// A draw asked for `len` bytes of a copy of kind `kind` at `address`.
pub(crate) fn asked(kind: usize, address: u64, len: u64) {
    let class = crate::shadow::class_at(address);
    ASKED[kind.min(KINDS - 1)][class].fetch_add(len, Relaxed);
}

/// A refresh of a copy of kind `kind` copied `bytes` of `[address, ..)`.
pub(crate) fn copied(kind: usize, address: u64, bytes: u64) {
    if bytes == 0 {
        return;
    }
    let kind = kind.min(KINDS - 1);
    let class = crate::shadow::class_at(address);
    COPIED[kind][class].fetch_add(bytes, Relaxed);
    CALLS[kind].fetch_add(1, Relaxed);
    let mut hot = HOT.lock().unwrap_or_else(|e| e.into_inner());
    let e = hot.get_or_insert_with(HashMap::new).entry(address >> 20).or_insert((0, kind as u8, class as u8));
    *e = (e.0 + bytes, kind as u8, class as u8);
}

/// Whether this refresh is one of those compared ([`SAMPLE_EVERY`]).
pub(crate) fn sample_due() -> bool {
    TICKS.fetch_add(1, Relaxed).is_multiple_of(SAMPLE_EVERY)
}

/// A sampled refresh of a copy of kind `kind`: its bytes before and after.
pub(crate) fn sampled(kind: usize, before: &[u8], after: &[u8]) {
    let kind = kind.min(KINDS - 1);
    let n = before.len().min(after.len());
    SAMPLED[kind][0].fetch_add(n as u64, Relaxed);
    SAMPLED[kind][1].fetch_add(changed_dword_bytes(&before[..n], &after[..n]), Relaxed);
}

/// Shader writes of `len` bytes declared on a copy in place.
pub(crate) fn in_place_write(len: u64) {
    IN_PLACE_WRITES[0].fetch_add(1, Relaxed);
    IN_PLACE_WRITES[1].fetch_add(len, Relaxed);
}

/// The bytes of the dwords (from the slices' start) that differ.
fn changed_dword_bytes(before: &[u8], after: &[u8]) -> u64 {
    before.chunks(4).zip(after.chunks(4)).filter(|(a, b)| a != b).map(|(a, _)| a.len() as u64).sum()
}

/// The `VICTORY_INPLACE_ONLY` value that names `mibs` (MiB numbers of title
/// memory), joined where they follow one another.
fn only_value(mut mibs: Vec<u64>) -> String {
    mibs.sort_unstable();
    mibs.dedup();
    let mut runs: Vec<(u64, u64)> = Vec::new();
    for m in mibs {
        match runs.last_mut() {
            Some((first, n)) if *first + *n == m => *n += 1,
            _ => runs.push((m, 1)),
        }
    }
    runs.iter().map(|(first, n)| format!("{:#x}+{n}", first << 20)).collect::<Vec<_>>().join(",")
}

/// The census line, with the frame-rate lines.
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let mb = |v: u64| v as f64 / frames / 1e6;
    let take = |a: &AtomicU64| a.swap(0, Relaxed);
    let mut kinds = Vec::new();
    let mut by_class = [0u64; mem_class::COUNT];
    for k in 0..KINDS {
        let asked: u64 = ASKED[k].iter().map(take).sum();
        let copied: Vec<u64> = COPIED[k].iter().map(take).collect();
        for (c, v) in copied.iter().enumerate() {
            by_class[c] += v;
        }
        let calls = take(&CALLS[k]);
        let total: u64 = copied.iter().sum();
        if asked != 0 || total != 0 {
            kinds.push(format!("{} {:.1} of {:.1} ({:.0} refreshes)", KIND_NAMES[k], mb(total), mb(asked), calls as f64 / frames));
        }
    }
    let classes: Vec<String> =
        mem_class::NAMES.iter().zip(by_class).filter(|(_, v)| *v != 0).map(|(n, v)| format!("{n} {:.1}", mb(v))).collect();
    let mut samples = Vec::new();
    for (k, s) in SAMPLED.iter().enumerate() {
        let (looked, changed) = (take(&s[0]), take(&s[1]));
        if looked != 0 {
            samples.push(format!("{} {:.0}% of {:.2} MB", KIND_NAMES[k], changed as f64 * 100.0 / looked as f64, looked as f64 / 1e6));
        }
    }
    let writes = [take(&IN_PLACE_WRITES[0]), take(&IN_PLACE_WRITES[1])];
    let hot = HOT.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let mut hot: Vec<(u64, (u64, u8, u8))> = hot.into_iter().collect();
    hot.sort_unstable_by(|a, b| b.1.0.cmp(&a.1.0).then(a.0.cmp(&b.0)));
    hot.truncate(TOP);
    let top: Vec<String> = hot
        .iter()
        .map(|(m, (bytes, kind, class))| {
            format!("{:#x}: {:.2} MB ({}, {})", m << 20, mb(*bytes), KIND_NAMES[*kind as usize], mem_class::NAMES[*class as usize])
        })
        .collect();
    let copies: Vec<u64> = hot.iter().filter(|(_, (_, kind, _))| *kind as usize != IN_PLACE).map(|(m, _)| *m).collect();
    tracing::info!(
        "copy census per frame (VICTORY_COPY_CENSUS=1): MB copied of MB asked by where the copy is: [{}]; MB copied by memory class: [{}]; \
         of the bytes sampled refreshes copied, those that held another value: [{}]; shader writes declared on copies in place {:.0} ({:.1} MB); \
         the MiB copied the most: [{}]; to put those in place: VICTORY_INPLACE=1 VICTORY_INPLACE_ONLY={} (private memory, not buffers in the card's \
         memory) or VICTORY_PORT_HOT=1 VICTORY_PORT_HOT_ONLY={} (views above 4 GiB, the buffers that hold them too)",
        kinds.join(", "),
        classes.join(", "),
        samples.join(", "),
        writes[0] as f64 / frames,
        mb(writes[1]),
        top.join("; "),
        only_value(copies.clone()),
        only_value(copies)
    );
}

#[cfg(test)]
mod tests {
    use super::{changed_dword_bytes, only_value};

    /// A byte changed counts its whole dword; a short tail counts its bytes.
    #[test]
    fn changed_bytes_are_counted_by_dword() {
        let a = [0u8; 10];
        let mut b = a;
        assert_eq!(changed_dword_bytes(&a, &b), 0);
        b[1] = 1;
        assert_eq!(changed_dword_bytes(&a, &b), 4);
        b[2] = 1;
        assert_eq!(changed_dword_bytes(&a, &b), 4);
        b[9] = 1;
        assert_eq!(changed_dword_bytes(&a, &b), 6);
    }

    /// MiB that follow one another are one range of the value.
    #[test]
    fn the_inplace_value_joins_following_mibs() {
        assert_eq!(only_value(vec![0xd4a03, 0xd4a01, 0xd4a02, 0xd4a10]), "0xd4a0100000+3,0xd4a1000000+1");
        assert_eq!(only_value(vec![]), "");
    }
}
