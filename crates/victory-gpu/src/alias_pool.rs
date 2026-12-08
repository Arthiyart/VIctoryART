//! The title's alias pool kept on the card (`VICTORY_ALIAS_POOL=1`, off by
//! default): host copies wholly inside it are not refreshed from title
//! memory, nor merged with it under shader writes, nor asked about ahead.
//!
//! From Voidopcode/Vilocity 26eee6279c (Voidopcode, `native/`,
//! `VILOCITY_ALIAS_POOL`, on there), adapted to our copies and refreshes.
//!
//! What it is: the title reserves one range with
//! `XMemVirtualAlloc(0, size, MEM_RESERVE | 64 KiB pages = 0x20402000,
//! flags 0x23, protection 0x2404)` for render targets and buffers that live
//! for one pass; its placer maps the same physical pages under resources
//! whose passes do not overlap, and the title's own code never reads or
//! writes those bytes (none is given initial data). Seen in our runs (t9x
//! logs, `title memory asked for as protection 0x2404, kind 0x42000, flags
//! 0x23`, our kind after the page bits): once per run, 1797 MB
//! (0x705a0000), at 0xfa5600000; copies of 50 and 25 MB are made in it.
//!
//! Why: it is a placeholder, so not write-watched (its views are guarded);
//! mirrored like other title memory, what a landing put into one resource's
//! range made the pages of every resource sharing them look written, and the
//! next refresh (or a merge under shader writes) put a neighbour's shader
//! output into a buffer shaders had just written. Upstream names it the
//! likely source of a moving car or person drawn as a big flat sheet for a
//! frame. The copy alone holds the bytes of such a resource.
//!
//! What changes with the switch (`crate::shadow`): for a copy wholly inside
//! the pool, `update`, `update_parts` and `plans` copy nothing from title
//! memory, `nothing_new` says yes, `stale_under_writes` and
//! `merge_under_writes` say no, and `asked_ahead` says no (the submission's
//! asking, the guards and the kernel are not asked about it).
//!
//! But for what we write there ourselves (changed from upstream): the
//! title's buffer copies done on the CPU at submission and copies at their
//! place (`crate::watch::wrote`) put bytes into title memory that the copies
//! must take, as the card's copy engine would have written them. Those
//! ranges are kept ([`ours`], [`KEEP`] frames) and each copy wholly in the
//! pool takes them once at its next refresh (exactly those bytes, around
//! ranges shaders may be writing; a merge under shader writes meeting them
//! is made as before). Shown by `owed` in the frame line.
//!
//! Landings are left as they are: a
//! landing of a copy in the card's memory also puts the card's bytes into
//! its CPU side, which the next compare on the card takes for what the card
//! held before the shaders ran; and texture copies read title memory.
//! A copy that only partly lies in the pool is mirrored as before.
//!
//! `VICTORY_ALIAS_POOL_CHECK=1` (off by default): alone, nothing changes and
//! the frame line says the bytes refreshes copied into copies wholly inside
//! the pool (what the switch saves). With the switch, at the refreshes it
//! leaves out, the copy's bytes are compared with title memory (256 bytes
//! of each 64 KiB block, 4 MiB a window at most) and every 5 s a line says
//! how many blocks differ, of them how many had a landing lately (ours) and
//! how many are shown at an address outside the pool too (a write there
//! would go unseen: the risk).
//!
//! Lines: `alias pool per frame (VICTORY_ALIAS_POOL)` (with either switch,
//! [`report`]) and `alias pool check (VICTORY_ALIAS_POOL_CHECK=1)`.
#![cfg(windows)]

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

/// The reservation's allocation type (`MEM_RESERVE` and 64 KiB pages), XMem
/// flags and protection, as the title passes them.
pub(crate) const KIND: u32 = 0x2040_2000;
pub(crate) const FLAGS: u64 = 0x23;
pub(crate) const PROTECT: u32 = 0x2404;

/// The pool, `[AT, END)`; `AT` is 0 until it is reserved, and always with
/// both switches off.
static AT: AtomicUsize = AtomicUsize::new(0);
static END: AtomicUsize = AtomicUsize::new(0);

/// Whether copies wholly inside the pool are the card's alone
/// (`VICTORY_ALIAS_POOL=1`).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_ALIAS_POOL"))
}

/// Whether the pool's copies are counted and, with [`on`], compared with
/// title memory (`VICTORY_ALIAS_POOL_CHECK=1`).
pub(crate) fn check_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_ALIAS_POOL_CHECK"))
}

/// Whether the arguments of an `XMemVirtualAlloc` are the alias pool's.
pub(crate) fn is_pool(kind: u32, flags: u64, protect: u32) -> bool {
    (kind, flags, protect) == (KIND, FLAGS, PROTECT)
}

/// `xmem` reserved `[at, at + len)` with these arguments: the pool if they
/// are its (the first such reservation; the title makes one).
pub(crate) fn reserved(at: usize, len: usize, kind: u32, flags: u64, protect: u32) {
    if !is_pool(kind, flags, protect) || at == 0 || len == 0 || !(on() || check_on()) {
        return;
    }
    if AT.load(Ordering::Acquire) != 0 {
        tracing::info!(at = format_args!("{at:#x}"), len, "alias pool: another reservation like it, mirrored as other title memory");
        return;
    }
    END.store(at + len, Ordering::Release);
    AT.store(at, Ordering::Release);
    tracing::info!(
        at = format_args!("{at:#x}"),
        end = format_args!("{:#x}", at + len),
        on = on(),
        check = check_on(),
        "alias pool: the title's pool of one-pass resources (from Voidopcode/Vilocity 26eee6279c); copies wholly inside it are the card's alone with VICTORY_ALIAS_POOL=1"
    );
}

/// The title freed `[at, at + len)` (no length: the whole allocation at
/// `at`): the pool, if it was that, is forgotten.
pub(crate) fn freed(at: usize, len: usize) {
    let lo = AT.load(Ordering::Acquire);
    if lo == 0 || at != lo || (len != 0 && len != END.load(Ordering::Acquire) - lo) {
        return;
    }
    AT.store(0, Ordering::Release);
    tracing::info!(at = format_args!("{lo:#x}"), "alias pool: the pool was freed");
}

/// Whether the pool is known (either switch on, and reserved). One load.
#[inline]
pub(crate) fn any() -> bool {
    AT.load(Ordering::Relaxed) != 0
}

/// Whether `[start, start + len)` lies wholly in the pool.
#[inline]
pub(crate) fn inside(start: usize, len: usize) -> bool {
    let lo = AT.load(Ordering::Acquire);
    lo != 0 && start >= lo && start.saturating_add(len) <= END.load(Ordering::Acquire)
}

/// Per-frame tallies ([`report`]): refreshes left out and the bytes asked
/// of them, journal looks answered, merges under shader writes left out,
/// askings ahead left out; with the check alone, refreshes of pool copies
/// made and their bytes.
static TALLY: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
const SKIPPED: usize = 0;
const SKIPPED_BYTES: usize = 1;
const LOOKS: usize = 2;
const MERGES: usize = 3;
const AHEAD: usize = 4;
const REFRESHED: usize = 5;
const REFRESHED_BYTES: usize = 6;

/// What a copy's question was, for the tallies.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Ask {
    /// A refresh (`update`, `update_parts`, `plans`).
    Refresh,
    /// Whether a refresh would copy nothing (`nothing_new`).
    Look,
    /// A merge or settle under shader writes.
    Merge,
    /// The submission's asking ahead.
    Ahead,
}

/// Whether a copy of `[start, start + len)` (in place or not) is the card's
/// alone for `ask` of `[from, from + n)`: the switch is on and it lies wholly
/// in the pool. Counted.
pub(crate) fn held(start: usize, len: usize, in_place: bool, ask: Ask, from: usize, n: usize) -> bool {
    if in_place || !on() || !inside(start, len) {
        return false;
    }
    match ask {
        Ask::Refresh => {
            TALLY[SKIPPED].fetch_add(1, Ordering::Relaxed);
            let (a, b) = (from.max(start), from.saturating_add(n).min(start + len));
            TALLY[SKIPPED_BYTES].fetch_add(b.saturating_sub(a) as u64, Ordering::Relaxed);
        }
        Ask::Look => {
            TALLY[LOOKS].fetch_add(1, Ordering::Relaxed);
        }
        Ask::Merge => {
            TALLY[MERGES].fetch_add(1, Ordering::Relaxed);
        }
        Ask::Ahead => {
            TALLY[AHEAD].fetch_add(1, Ordering::Relaxed);
        }
    }
    true
}

/// How many frames a range we wrote in the pool is kept for the copies to
/// take ([`ours`]): a buffer copy is done at its submission and the
/// refreshes after it in the same submission take it; a list submitted
/// late, frames after it was recorded, still does within these.
pub(crate) const KEEP: u64 = 8;

/// A range we wrote in the pool ([`ours`]): its bytes, the frame, and what
/// the copies took of it (copy number, from, to).
struct Owed {
    from: usize,
    to: usize,
    frame: u64,
    taken: Vec<(u64, usize, usize)>,
}

static OWED: Mutex<Vec<Owed>> = Mutex::new(Vec::new());
/// Whether [`OWED`] may hold any (read without its lock).
static OWED_ANY: AtomicBool = AtomicBool::new(false);
/// Ranges kept per frame, their bytes, and bytes copies took of them.
static OWED_TALLY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// We wrote title memory `[at, at + len)` (`crate::watch::wrote`: the
/// title's buffer copies done on the CPU, copies at their place): what of it
/// is in the pool is kept for the copies there to take.
pub(crate) fn ours(at: usize, len: usize) {
    if !any() || !on() || len == 0 {
        return;
    }
    let (lo, hi) = (AT.load(Ordering::Acquire), END.load(Ordering::Acquire));
    let (from, to) = (at.max(lo), at.saturating_add(len).min(hi));
    if lo == 0 || from >= to {
        return;
    }
    let now = crate::frame::current();
    let mut owed = OWED.lock().unwrap_or_else(|e| e.into_inner());
    owed.retain(|o| o.frame + KEEP >= now);
    owed.push(Owed { from, to, frame: now, taken: Vec::new() });
    OWED_ANY.store(true, Ordering::Release);
    OWED_TALLY[0].fetch_add(1, Ordering::Relaxed);
    OWED_TALLY[1].fetch_add((to - from) as u64, Ordering::Relaxed);
}

/// The ranges we wrote in `[from, to)` ([`ours`]) that copy `id` has not
/// taken, in order and joined; with `take`, noted taken by it.
pub(crate) fn owed(id: u64, from: usize, to: usize, take: bool) -> Vec<(usize, usize)> {
    if !OWED_ANY.load(Ordering::Acquire) || from >= to {
        return Vec::new();
    }
    let now = crate::frame::current();
    let mut owed = OWED.lock().unwrap_or_else(|e| e.into_inner());
    owed.retain(|o| o.frame + KEEP >= now);
    if owed.is_empty() {
        OWED_ANY.store(false, Ordering::Release);
        return Vec::new();
    }
    let mut out: Vec<(usize, usize)> = Vec::new();
    for o in owed.iter_mut() {
        let (a, b) = (o.from.max(from), o.to.min(to));
        if a >= b {
            continue;
        }
        // What copy `id` has not taken of `[a, b)`.
        let mut had: Vec<(usize, usize)> = o.taken.iter().filter(|t| t.0 == id).map(|t| (t.1, t.2)).collect();
        had.sort_unstable();
        let mut at = a;
        for (x, y) in had {
            if y <= at || x >= b {
                continue;
            }
            if x > at {
                out.push((at, x));
            }
            at = at.max(y);
        }
        if at < b {
            out.push((at, b));
        }
        if take {
            o.taken.push((id, a, b));
        }
    }
    drop(owed);
    out.sort_unstable();
    let mut joined: Vec<(usize, usize)> = Vec::with_capacity(out.len());
    for (a, b) in out {
        match joined.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => joined.push((a, b)),
        }
    }
    if take {
        OWED_TALLY[2].fetch_add(joined.iter().map(|&(a, b)| (b - a) as u64).sum(), Ordering::Relaxed);
    }
    joined
}

/// With the check alone (switch off): a refresh of a copy of
/// `[start, start + len)` copied `bytes`; counted if the copy lies wholly in
/// the pool (what the switch would save).
pub(crate) fn refreshed(start: usize, len: usize, bytes: usize) {
    if on() || !check_on() || !inside(start, len) {
        return;
    }
    TALLY[REFRESHED].fetch_add(1, Ordering::Relaxed);
    TALLY[REFRESHED_BYTES].fetch_add(bytes as u64, Ordering::Relaxed);
}

/// The frame line, with the pool known.
pub(crate) fn report(frames: f64) {
    if !any() {
        return;
    }
    let frames = frames.max(1.0);
    let t: Vec<f64> = TALLY.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if on() {
        let o: Vec<f64> = OWED_TALLY.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        tracing::info!(
            "alias pool per frame (VICTORY_ALIAS_POOL=1): refreshes left out {:.1} ({:.2} MB asked), looks answered {:.1}, merges under shader writes left out {:.1}, askings ahead left out {:.1}; owed (our own writes there) {:.1} ranges {:.3} MB, {:.3} MB taken by copies",
            t[SKIPPED],
            t[SKIPPED_BYTES] / 1e6,
            t[LOOKS],
            t[MERGES],
            t[AHEAD],
            o[0],
            o[1] / 1e6,
            o[2] / 1e6
        );
    } else {
        tracing::info!(
            "alias pool per frame (VICTORY_ALIAS_POOL_CHECK=1, switch off): refreshes of copies wholly inside it {:.1}, {:.3} MB copied (what VICTORY_ALIAS_POOL=1 saves)",
            t[REFRESHED],
            t[REFRESHED_BYTES] / 1e6
        );
    }
}

/// How long a check window is.
const EVERY: std::time::Duration = std::time::Duration::from_secs(5);
/// A 64 KiB block of title memory.
const BLOCK: usize = 1 << 16;
/// Bytes compared of each block.
const PIECE: usize = 256;
/// Bytes compared in a window at most.
const WINDOW_MOST: u64 = 4 << 20;
/// Blocks compared in one refresh at most.
const CALL_MOST: usize = 64;

/// The check's tallies of one window: refreshes looked at, bytes compared,
/// bytes differing, blocks differing, of those blocks with a landing in the
/// last 8 frames, and blocks shown outside the pool too.
#[derive(Default)]
struct Window {
    began: Option<std::time::Instant>,
    looked: u64,
    compared: u64,
    differing: u64,
    blocks: u64,
    landed: u64,
    outside: u64,
    examples: Vec<String>,
}

static WINDOW: Mutex<Window> = Mutex::new(Window {
    began: None,
    looked: 0,
    compared: 0,
    differing: 0,
    blocks: 0,
    landed: 0,
    outside: 0,
    examples: Vec::new(),
});

/// With the check and the switch: a refresh left out of the copy at `data`
/// (title address `start`) compares it with title memory in `[from, to)`
/// (inside the copy), the first [`PIECE`] bytes of each block, from a block
/// that turns.
pub(crate) fn check(start: usize, data: *const u8, from: usize, to: usize) {
    if !check_on() || !on() || data.is_null() || from >= to {
        return;
    }
    // (Busy with another refresh's look: this one is left out.)
    let Ok(mut w) = WINDOW.try_lock() else {
        return;
    };
    let now = std::time::Instant::now();
    let began = *w.began.get_or_insert(now);
    if w.compared < WINDOW_MOST {
        static TURN: AtomicUsize = AtomicUsize::new(0);
        let first = from.next_multiple_of(BLOCK).max(from);
        let blocks: Vec<usize> = std::iter::once(from).chain((first..to).step_by(BLOCK)).filter(|&a| a < to).collect();
        let mut blocks = blocks;
        blocks.dedup();
        let skip = TURN.fetch_add(1, Ordering::Relaxed) % blocks.len().max(1);
        let mut title = [0u8; PIECE];
        w.looked += 1;
        for &at in blocks.iter().cycle().skip(skip).take(blocks.len().min(CALL_MOST)) {
            let n = PIECE.min(to - at);
            if !crate::host::read_into(at as *const u8, &mut title[..n]) {
                continue;
            }
            // SAFETY: `[at, at + n)` lies inside the copy (`held`'s range,
            // cut to it); only read. A landing may be writing beside it:
            // the check counts, it decides nothing.
            let held = unsafe { std::slice::from_raw_parts(data.add(at - start), n) };
            let differ = held.iter().zip(&title[..n]).filter(|(a, b)| a != b).count() as u64;
            w.compared += n as u64;
            if differ == 0 {
                continue;
            }
            w.differing += differ;
            w.blocks += 1;
            let landed = crate::watch::landed_lately(at, n, 8);
            if landed {
                w.landed += 1;
            }
            let block = at / BLOCK * BLOCK;
            let views = crate::inplace::pages_of(block);
            let outside = views.iter().filter(|&&v| !inside(v, BLOCK)).count();
            if outside != 0 {
                w.outside += 1;
            }
            if w.examples.len() < 6 {
                w.examples.push(format!("{at:#x}:{differ}b/v{}o{outside}{}", views.len(), if landed { "L" } else { "" }));
            }
        }
    }
    if now.duration_since(began) < EVERY {
        return;
    }
    tracing::info!(
        looked = w.looked,
        compared = w.compared,
        differing = w.differing,
        blocks = w.blocks,
        landed = w.landed,
        outside = w.outside,
        examples = %w.examples.join(" "),
        "alias pool check (VICTORY_ALIAS_POOL_CHECK=1): over 5 s, refreshes left out looked at, bytes compared with title memory, bytes and 64 KiB blocks differing; of those blocks, landed into in the last 8 frames (ours: an alias's bytes the copy no longer takes) and shown outside the pool too (a write there goes unseen: the risk). Examples: address:bytes/views,outside,L=landed"
    );
    *w = Window::default();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_pools_arguments_and_ranges_wholly_inside_it() {
        assert!(is_pool(0x2040_2000, 0x23, 0x2404));
        assert!(!is_pool(0x2040_2000, 0x23, 0x2004));
        assert!(!is_pool(0x0004_2000, 0x23, 0x2404));
        assert!(!is_pool(0x2040_2000, 0x21, 0x2404));
        // (Taken by hand: the switches are read once per process.)
        END.store(0x10_0000 + 0x1_0000, Ordering::Release);
        AT.store(0x10_0000, Ordering::Release);
        assert!(inside(0x10_0000, 0x1_0000));
        assert!(inside(0x10_8000, 0x100));
        assert!(!inside(0x10_f000, 0x2000));
        assert!(!inside(0x0f_f000, 0x2000));
        freed(0x10_0000, 0);
        assert!(!any());
        assert!(!inside(0x10_0000, 0x100));
    }

    #[test]
    fn each_copy_takes_what_we_wrote_once_and_only_its_part() {
        let now = crate::frame::current();
        {
            let mut owed = OWED.lock().unwrap();
            owed.push(Owed { from: 0x20_0000, to: 0x20_1000, frame: now, taken: Vec::new() });
            owed.push(Owed { from: 0x20_0800, to: 0x20_2000, frame: now, taken: Vec::new() });
            owed.push(Owed { from: 0x30_0000, to: 0x30_1000, frame: now, taken: Vec::new() });
            OWED_ANY.store(true, Ordering::Release);
        }
        // Asked without taking: all of it, joined, cut to the range.
        assert_eq!(owed(7, 0x20_0400, 0x20_1800, false), vec![(0x20_0400, 0x20_1800)]);
        // Taken by copy 7: once.
        assert_eq!(owed(7, 0x20_0000, 0x20_4000, true), vec![(0x20_0000, 0x20_2000)]);
        assert!(owed(7, 0x20_0000, 0x20_4000, true).is_empty());
        // Another copy over the same bytes takes them too, part by part.
        assert_eq!(owed(8, 0x20_1000, 0x20_4000, true), vec![(0x20_1000, 0x20_2000)]);
        assert_eq!(owed(8, 0x20_0000, 0x20_4000, true), vec![(0x20_0000, 0x20_1000)]);
        assert!(owed(8, 0x20_0000, 0x20_4000, true).is_empty());
        // Outside the range: nothing.
        assert!(owed(9, 0x40_0000, 0x40_1000, true).is_empty());
        OWED.lock().unwrap().clear();
    }
}
