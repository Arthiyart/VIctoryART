//! The directory's changes noted by the 64 KiB of it they fall in, and a
//! bring-up refreshes only those parts (`VICTORY_DIR_CHUNKS=1`; `=check`:
//! refreshed whole as before, and every page of the directory the write
//! watch found written is checked to be in a part noted; off by default:
//! whole, as before).
//!
//! From ReTerryDavis/ReVIctory 45be1dd (Zalthor, PR #290): there the
//! directory and its VA table are tracked per 64 KiB chunk, and a list's
//! bring-up refreshes the chunks changed in the last frames, not all 64 MiB.
//! Adapted to this tree: no VA table here; a number given back
//! (`directory_owed`) and a landing (`land`) still refresh it whole.
//!
//! Why: with `VICTORY_ARENA_COLD_SKIP` (on with the builder) the directory is
//! brought up whenever it changed in the last [`WINDOW`] frames, and each
//! bring-up (about 46 a frame) refreshed its 64 MiB: an asking of the write
//! watch over 1,024 of our pages of 64 KiB, for the few entries written.
//!
//! How, exactly: every write of an entry the module makes notes the part of
//! the entry with the frame (the same places that note the directory dirty
//! for the cold skip, each with the pages it wrote). A part changed within
//! [`WINDOW`] frames is refreshed by every bring-up, as the whole directory
//! was; a part not changed in that window was not written by us, so nothing
//! in it is new to a list recorded in that window. The directory is ours
//! alone (the title never writes it), so the parts noted are every write.

use super::{MEMORY_PAGES, YOUNG};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Bytes of a part: 8,192 entries, 512 MiB of title addresses.
pub(super) const CHUNK_BYTES: usize = 64 << 10;
/// Entries of a part.
const CHUNK_ENTRIES: u64 = (CHUNK_BYTES / 8) as u64;
/// Parts of the directory.
const CHUNKS: usize = (MEMORY_PAGES as usize * 8).div_ceil(CHUNK_BYTES);
const MASK_WORDS: usize = CHUNKS.div_ceil(64);

/// Frames a list recorded in one may be submitted in (as `bring_up`'s).
pub(super) const WINDOW: u64 = YOUNG + 4;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Mode {
    Off,
    On,
    Check,
}

fn mode_from(value: Option<&std::ffi::OsStr>) -> Mode {
    match value.and_then(|v| v.to_str()).map(str::trim) {
        None | Some("" | "0") => Mode::Off,
        Some(v) if v.eq_ignore_ascii_case("check") => Mode::Check,
        Some(_) => Mode::On,
    }
}

/// `VICTORY_DIR_CHUNKS`, read once.
pub(super) fn mode() -> Mode {
    static VALUE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| {
        let mode = mode_from(std::env::var_os("VICTORY_DIR_CHUNKS").as_deref());
        if mode != Mode::Off {
            tracing::info!(
                ?mode,
                "the directory is brought up by the 64 KiB parts of it changed (VICTORY_DIR_CHUNKS{})",
                if mode == Mode::Check { "=check: refreshed whole, the write watch's pages checked against the parts noted" } else { "" }
            );
        }
        mode
    })
}

/// The frame each part last changed in, and which may be within the window.
pub(super) struct DirChunks {
    frames: Box<[u64; CHUNKS]>,
    mask: [u64; MASK_WORDS],
    /// `VICTORY_DIR_CHUNKS=check`: the write watch's asking of the last
    /// check (`crate::watch::writes_after`).
    pub(super) checked: u64,
}

impl DirChunks {
    pub(super) fn new() -> DirChunks {
        DirChunks { frames: Box::new([0; CHUNKS]), mask: [0; MASK_WORDS], checked: 0 }
    }

    fn mark_chunk(&mut self, chunk: usize, frame: u64) -> bool {
        if chunk >= CHUNKS {
            return false;
        }
        let (word, bit) = (chunk / 64, 1u64 << (chunk % 64));
        let was = self.mask[word] & bit != 0 && self.frames[chunk] == frame;
        self.mask[word] |= bit;
        self.frames[chunk] = frame;
        !was
    }

    /// The entries of pages `[first, last]` changed in `frame`: whether a
    /// part turned changed in it.
    pub(super) fn mark(&mut self, first: u64, last: u64, frame: u64) -> bool {
        if first > last {
            return false;
        }
        let c1 = ((last / CHUNK_ENTRIES) as usize).min(CHUNKS - 1);
        let mut changed = false;
        for chunk in (first / CHUNK_ENTRIES) as usize..=c1 {
            changed |= self.mark_chunk(chunk, frame);
        }
        changed
    }

    /// Parts not changed within the window are forgotten.
    pub(super) fn prune(&mut self, frame: u64) {
        for (w, bits) in self.mask.iter_mut().enumerate() {
            let mut m = *bits;
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                m &= m - 1;
                let chunk = w * 64 + bit;
                if chunk < CHUNKS && frame > self.frames[chunk].saturating_add(WINDOW) {
                    *bits &= !(1u64 << bit);
                }
            }
        }
    }

    fn active(&self, chunk: usize, frame: u64) -> bool {
        chunk < CHUNKS && self.mask[chunk / 64] >> (chunk % 64) & 1 != 0 && frame <= self.frames[chunk].saturating_add(WINDOW)
    }

    /// `f(offset, len)` for each run of parts changed within the window, in
    /// bytes from the directory's start, at most `total`.
    pub(super) fn for_each_run(&self, frame: u64, total: u64, mut f: impl FnMut(u64, u64)) {
        let mut run: Option<(usize, usize)> = None;
        let flush = |(s, e): (usize, usize), f: &mut dyn FnMut(u64, u64)| {
            let off = (s * CHUNK_BYTES) as u64;
            let len = (((e - s) * CHUNK_BYTES) as u64).min(total.saturating_sub(off));
            if len > 0 {
                f(off, len);
            }
        };
        for (w, &bits) in self.mask.iter().enumerate() {
            let mut m = bits;
            while m != 0 {
                let chunk = w * 64 + m.trailing_zeros() as usize;
                m &= m - 1;
                if !self.active(chunk, frame) {
                    continue;
                }
                run = match run {
                    Some((s, e)) if e == chunk => Some((s, chunk + 1)),
                    Some(done) => {
                        flush(done, &mut f);
                        Some((chunk, chunk + 1))
                    }
                    None => Some((chunk, chunk + 1)),
                };
            }
        }
        if let Some(done) = run {
            flush(done, &mut f);
        }
    }

    /// `VICTORY_DIR_CHUNKS=check`: the pages of the directory at `start`
    /// (`len` bytes) the write watch found written since the last check, each
    /// in a part changed within the window, else counted (must be 0) and
    /// warned of once.
    pub(super) fn check(&mut self, start: u64, len: u64, frame: u64) {
        let Some((now, written)) = crate::watch::writes_after(start as usize, (start + len) as usize, false, self.checked)
        else {
            return;
        };
        self.checked = now;
        let page = crate::watch::PAGE as u64;
        for &(at, _) in &written {
            let (lo, hi) = ((at as u64 * page).max(start) - start, ((at as u64 + 1) * page).min(start + len) - start);
            if hi <= lo {
                continue;
            }
            let (c0, c1) = ((lo / CHUNK_BYTES as u64) as usize, ((hi - 1) / CHUNK_BYTES as u64) as usize);
            COUNTS[CHECKED].fetch_add(1, Relaxed);
            if !(c0..=c1).any(|chunk| self.active(chunk, frame)) {
                COUNTS[MISSED].fetch_add(1, Relaxed);
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| {
                    tracing::warn!(
                        offset = format_args!("{lo:#x}"),
                        "a page of the directory was written outside the parts noted changed (VICTORY_DIR_CHUNKS=check): \
                         with =1 it would not have been brought up"
                    );
                });
            }
        }
    }
}

/// Since the last line: bring-ups by parts, runs of parts refreshed, KiB
/// refreshed, bring-ups whole (owed, landing, check); pages the check looked
/// at, and those outside the parts noted.
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
pub(super) const BY_PARTS: usize = 0;
pub(super) const RUNS: usize = 1;
pub(super) const KIB: usize = 2;
pub(super) const WHOLE: usize = 3;
const CHECKED: usize = 4;
const MISSED: usize = 5;

pub(super) fn count(what: usize, n: u64) {
    COUNTS[what].fetch_add(n, Relaxed);
}

/// The line, per frame, while the switch is on.
pub(super) fn line(frames: f64) {
    if mode() == Mode::Off || frames <= 0.0 {
        return;
    }
    let [parts, runs, kib, whole, checked, missed] = std::array::from_fn::<f64, 6, _>(|i| COUNTS[i].swap(0, Relaxed) as f64 / frames);
    tracing::info!(
        "directory bring-ups per frame (VICTORY_DIR_CHUNKS={}): {parts:.1} by parts ({runs:.1} runs, {kib:.0} KiB refreshed), \
         {whole:.1} whole; check: {checked:.1} written pages looked at, {missed:.2} outside the parts noted (must be 0)",
        if mode() == Mode::Check { "check" } else { "1" }
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn runs(d: &DirChunks, frame: u64) -> Vec<(u64, u64)> {
        let mut runs = Vec::new();
        d.for_each_run(frame, CHUNKS as u64 * CHUNK_BYTES as u64, |off, len| runs.push((off, len)));
        runs
    }

    #[test]
    fn dir_chunks_switch_values() {
        use std::ffi::OsStr;
        assert_eq!(mode_from(None), Mode::Off);
        assert_eq!(mode_from(Some(OsStr::new("0"))), Mode::Off);
        assert_eq!(mode_from(Some(OsStr::new("1"))), Mode::On);
        assert_eq!(mode_from(Some(OsStr::new("check"))), Mode::Check);
    }

    /// Parts next to each other make one run; a part leaves the runs once it
    /// is older than the window.
    #[test]
    fn dir_chunks_join_and_age() {
        let c = CHUNK_BYTES as u64;
        let mut d = DirChunks::new();
        assert!(runs(&d, 10).is_empty());
        assert!(d.mark(CHUNK_ENTRIES * 4 + 3, CHUNK_ENTRIES * 5, 10));
        assert!(!d.mark(CHUNK_ENTRIES * 5 + 1, CHUNK_ENTRIES * 5 + 1, 10), "noted already in this frame");
        assert_eq!(runs(&d, 10), vec![(4 * c, 2 * c)]);
        assert!(d.mark(CHUNK_ENTRIES * 100 + 7, CHUNK_ENTRIES * 100 + 7, 12));
        assert_eq!(runs(&d, 12), vec![(4 * c, 2 * c), (100 * c, c)]);
        assert_eq!(runs(&d, 10 + WINDOW), vec![(4 * c, 2 * c), (100 * c, c)]);
        assert_eq!(runs(&d, 11 + WINDOW), vec![(100 * c, c)], "the first parts are older than the window");
        d.prune(11 + WINDOW);
        assert_eq!(runs(&d, 11 + WINDOW), vec![(100 * c, c)]);
        d.prune(13 + WINDOW);
        assert!(runs(&d, 13 + WINDOW).is_empty());
        // The last part, and past the end.
        assert!(d.mark(u64::from(MEMORY_PAGES) - 1, u64::from(MEMORY_PAGES) + 5, 20));
        assert_eq!(runs(&d, 20), vec![((CHUNKS as u64 - 1) * c, c)]);
    }
}
