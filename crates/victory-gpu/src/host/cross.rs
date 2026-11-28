//! Reads through one copy in the card's memory of bytes a flight in the air
//! writes through another (`VICTORY_CROSS_CARD=1`; off by default): the
//! reader takes them from the writer, on the card, behind the flights.
//!
//! Two host copies can be of the same title memory: a window of title memory
//! (`crate::shadow`, 1 or 4 MiB) and a title buffer inside it, which shaders
//! write through a view of the buffer while draws read the window through a
//! view of its own. Each is a host buffer of its own, and what the writer's
//! shaders store reaches the reader only through title memory: the
//! writer's landing puts it there, and the reader's next refresh sends it up.
//! With flights in the air the refresh comes first: it takes what the last
//! landing left, and the draws that follow read the bytes of an earlier frame
//! (how many frames earlier depends on when the landings came, at stage 3,
//! `VICTORY_LATE_WAIT=3`, where the line of flights never empties) while the
//! card holds the newer ones in the writer's buffer. Point 3 of
//! `crate::host::late` only looks at the copy's own flights; a flight of
//! another copy is neither waited for nor seen (`VICTORY_UPCOPY_CHECK=1`:
//! "refreshes of ... read title memory that flights in the air may write
//! through ..."; run both2, 204 such lines in a 270 s run, the readers 1 and
//! 4 MiB windows, the writers small title buffers inside them).
//!
//! With the switch the list that sends the submission's bytes up to copies
//! in the card's memory also copies, after the sends, each such range from
//! the writer's buffer into the reader's (a window in the PC's memory takes
//! the card's write as it takes the title's): the queue runs it behind the
//! flights, so the reader holds what they wrote, as the console's one memory
//! would. No wait. The reader's CPU side keeps what title memory held; once
//! the writer's flights have landed title memory holds the same bytes, and a
//! later refresh sends them up again (the same values).
//!
//! The readers are windows in the PC's memory (run xc1, `VICTORY_UPCOPY_CHECK=1`
//! with the askers named: all 228 lines), which the card writes as well as
//! it reads; the writers title buffers on the card, written by the culling
//! passes (`CS_BatchCullPreSkinnedMeshlets`, `CS_BatchCullMeshlets`,
//! `CS_Tree_BatchCull`, `CS_Slod_BatchCull`, `CS_CellGridBinning`,
//! `CS_MergeQuads`, ...), whose lists and counts draws then read through the
//! windows: vertex shaders of later draws, and indirect arguments. A list of
//! the frame before over the meshes of this one is what a stretched mesh
//! looks like (inferred: not shown draw by draw).
//!
//! Left as before (counted on the frame line): a reader in place, a writer not in the card's memory, both in one
//! buffer, and a reader shaders write (its landing would take the writer's
//! bytes for its own and put them in title memory, behind the writer's back)
//! or whose own flights write there.
//!
//! Like AnyXboxX 304b08b (fxceless PR #191, `VICTORY_L6_LATE_ALIAS`), which
//! found the same reads and waits for the writer's flight instead.

use std::sync::Arc;

use super::*;
use crate::shadow::Shadow;

pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_CROSS_CARD"))
}

/// A range a reader's refresh takes and a flight writes through another copy.
pub(super) struct Cross {
    pub(super) reader: Arc<Shadow>,
    pub(super) writer: Arc<Shadow>,
    /// Title memory, `[from, to)`.
    pub(super) from: usize,
    pub(super) to: usize,
}

/// The most bytes copied so per submission.
const MOST: usize = 32 << 20;

/// Since the last frame-rate line: ranges copied, their bytes; ranges left
/// by why (see [`why_not`]).
pub(super) static STATS: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// Why a range is left as before: 0 taken; 1 the reader is in place (the
/// card reads title memory itself); 2 the writer is not; 3 both are one buffer; 4 shaders
/// write the reader (or it has hashes of its pieces); 5 its own flights write
/// the range.
pub(super) fn why_not(reader: &Shadow, writer: &Shadow, from: usize, to: usize) -> usize {
    if reader.in_place() {
        1
    } else if !writer.carded() || writer.in_place() {
        2
    } else if reader.buffer.as_raw() == writer.buffer.as_raw() {
        3
    } else if reader.written() || reader.card_sides().is_some_and(|(_, before, _)| before.is_some()) {
        4
    } else if reader.writes_pending_in(from, to) {
        5
    } else {
        0
    }
}

/// The ranges `runs` refresh that flights in the air write through another
/// copy, in the flights' order (a later flight's bytes go in last), each once.
pub(super) fn find(runs: &[&HostList]) -> Vec<Cross> {
    let mut writes: Vec<(Arc<Shadow>, usize, usize)> = Vec::new();
    let mut all = Vec::new();
    for item in &line().line {
        if let Late::Run(flight) = item {
            for (shadow, ranges) in &flight.back {
                writes.extend(ranges.iter().map(|&(a, b)| (shadow.clone(), a, b)));
                join_ranges(&mut all, ranges.iter().copied());
            }
        }
    }
    if writes.is_empty() {
        return Vec::new();
    }
    // Per writer's range, the readers' ranges over it.
    let mut found: Vec<(usize, Arc<Shadow>, usize, usize)> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for list in runs {
        for step in &list.deferred().copies {
            let Step::Refresh(reader, at, len) = step else {
                continue;
            };
            let (from, to) = (*at, *at + *len);
            if !touches(&all, from, to) {
                continue;
            }
            for (i, (writer, a, b)) in writes.iter().enumerate() {
                if !(*a < to && from < *b) || Arc::ptr_eq(writer, reader) {
                    continue;
                }
                let (rs, rn) = reader.span();
                let (ws, wn) = writer.span();
                let lo = (*a).max(from).max(rs as usize).max(ws as usize);
                let hi = (*b).min(to).min((rs + rn) as usize).min((ws + wn) as usize);
                if lo >= hi || !seen.insert((Arc::as_ptr(reader) as usize, i, lo, hi)) {
                    continue;
                }
                match why_not(reader, writer, lo, hi) {
                    0 => found.push((i, reader.clone(), lo, hi)),
                    why => {
                        STATS[1 + why].fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }
    }
    found.sort_by_key(|f| f.0);
    let mut bytes = 0;
    let mut out = Vec::with_capacity(found.len());
    for (i, reader, from, to) in found {
        bytes += to - from;
        if bytes > MOST {
            STATS[7].fetch_add(1, Ordering::Relaxed);
            continue;
        }
        out.push(Cross { reader, writer: writes[i].0.clone(), from, to });
    }
    out
}

/// Records the copies into `list`, after what it sent up.
///
/// # Safety
/// An open list that runs on the host's queue behind the flights; the copies
/// are kept alive until it has run.
pub(super) unsafe fn record(host: &Host, list: &ID3D12GraphicsCommandList, crossed: &[Cross]) {
    if crossed.is_empty() {
        return;
    }
    // SAFETY: the caller's; live buffers, ranges inside both copies.
    unsafe {
        place::wait_for_all(host, list);
        for c in crossed {
            let n = (c.to - c.from) as u64;
            list.CopyBufferRegion(&c.reader.buffer, c.reader.offset(c.from as u64), &c.writer.buffer, c.writer.offset(c.from as u64), n);
            STATS[0].fetch_add(1, Ordering::Relaxed);
            STATS[1].fetch_add(n, Ordering::Relaxed);
        }
        place::wait_for_all(host, list);
    }
}

pub(super) fn log(frames: f64) {
    if !on() {
        return;
    }
    let s: Vec<f64> = STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    tracing::info!(
        "reads of bytes a flight writes through another copy, taken from it on the card (VICTORY_CROSS_CARD), per frame: {:.1} ranges, \
         {:.1} KB; left: reader in place {:.1}, writer not on the card {:.1}, one buffer {:.1}, reader written by shaders {:.1}, \
         its own flights write there {:.1}, over the most {:.1}",
        s[0],
        s[1] / 1024.0,
        s[2],
        s[3],
        s[4],
        s[5],
        s[6],
        s[7],
    );
}
