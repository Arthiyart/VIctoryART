//! Card memory the CPU maps, never read back twice: a byte mirror in the PC's
//! memory of what a window holds (`VICTORY_BAR_MIRROR`, off by default).
//!
//! What it is for. Before a refresh stores title bytes into a window in card
//! memory the CPU maps (`D3D12_HEAP_TYPE_GPU_UPLOAD`, behind the BAR) where a
//! flight of an earlier frame still reads them,
//! `Shadow::hold_for_flight_reads` compares the title's bytes with the
//! window's, to tell whether the store changes what the flight reads (and
//! then waits for it). That compare reads the window over the bus, uncached.
//! Run t38-base-2 (base mode, walking): 8-12 such compares a frame, 18-28 KB,
//! 12-19 ms a frame of the refreshing threads' time ("refreshes of windows in
//! card memory the CPU maps under flights' reads" line), counted inside the
//! refreshes' "bytes moved" (36.8 ms a frame in all, `refresh_split`): some
//! 40% of the time the refreshes' threads spend moving bytes was not moving
//! bytes but reading 64 bytes at a time from the card, ~45 us a line. Copy
//! bench (i7-14700F, RX 9070 XT, `copybench bar`): 2 KiB compared by reading
//! the window 39 us with the card idle, 61 us with it copying in its own
//! memory; against a mirror in the PC's memory 0.4 us.
//!
//! Here the window's bytes are kept, exactly, in plain memory beside it, for
//! the windows that meet a flight's reads (made at the first such compare).
//! A window that no shader writes holds what the refreshes stored, nothing
//! else (`crate::shadow`'s other stores into such a window forget what they
//! touch, as for `crate::prints`). A refresh that stores into a mirrored
//! window reads title memory into the mirror and copies the mirror into the
//! window: the same bytes, once more through the caches. The compare then
//! reads the mirror, not the card. Lines of [`LINE`] bytes are known or not:
//! a line a store holds whole is known; one it holds in part keeps what it
//! was (known: its bytes are exact still; not known: still not). A compare
//! that meets lines not known reads them from the window once (as before,
//! with streaming loads), puts them in the mirror and knows them from then
//! on. Unlike the fingerprints of `crate::prints` there are no edges to
//! doubt nor lines that stay unknown (`VICTORY_BAR_PRINTS=2` took 10-12
//! parts a frame as changed and waited 40 ms a frame for flights, runs
//! g-prints, g-prints2): the answer is the old compare's, byte for byte.
//!
//! `VICTORY_BAR_MIRROR=1` on; `=2` also reads the window the old way for
//! every compare the mirror answers and says (warns) where the two differ:
//! a check, as slow as before. `VICTORY_BAR_MIRROR_MB` (default 128) bounds
//! the mirrors' bytes; a window over [`MOST_BYTES`] or past the bound gets
//! none (the old compare). The mirror is committed memory; only the pages
//! stored or learned take room in the working set.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// The bytes one known-bit stands for: a line of the processor's.
pub(crate) const LINE: usize = 64;

/// The biggest window given a mirror.
pub(crate) const MOST_BYTES: usize = 16 << 20;

/// `VICTORY_BAR_MIRROR`: 0 (unset) off; 1 on; 2 on, each answer checked
/// against the window read the old way.
pub(crate) fn level() -> u8 {
    #[cfg(test)]
    if let Some(level) = LEVEL_TEST.get() {
        return level;
    }
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| {
        let level = std::env::var("VICTORY_BAR_MIRROR").ok().and_then(|v| v.trim().parse::<u8>().ok()).unwrap_or(0).min(2);
        if level > 0 {
            tracing::info!(
                level,
                most_mb = most() >> 20,
                "VICTORY_BAR_MIRROR: windows in card memory the CPU maps that flights read are mirrored in the PC's memory \
                 and compared there, not over the bus (2: checked against the window)"
            );
        }
        level
    })
}

#[cfg(test)]
thread_local! {
    /// Tests: [`level`] on this thread, whatever the variable says.
    pub(crate) static LEVEL_TEST: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// Whether mirrors are made.
pub(crate) fn on() -> bool {
    level() > 0
}

/// The mirrors' bytes at most (`VICTORY_BAR_MIRROR_MB`, 128 unless set).
fn most() -> usize {
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| std::env::var("VICTORY_BAR_MIRROR_MB").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(128) << 20)
}

/// The bytes of one window, in plain memory, and which of its lines are
/// known to hold what the window holds. Stores and learnings take `lock`
/// (a refresh's parts of one window lie apart, but a store and a learning of
/// the same line on two threads must not cross: the learning would put back
/// the bytes from before the store).
pub(crate) struct Mirror {
    bytes: *mut u8,
    /// The window's bytes.
    len: usize,
    /// The allocation's bytes (whole lines).
    room: usize,
    known: Box<[AtomicU64]>,
    lock: Mutex<()>,
}

// SAFETY: the bytes are ours alone, written under `lock` and read under it.
unsafe impl Send for Mirror {}
// SAFETY: as above.
unsafe impl Sync for Mirror {}

impl Mirror {
    /// A mirror of a window of `len` bytes, no line known; `None` for an
    /// empty window, one over [`MOST_BYTES`], past [`most`] or if the memory
    /// cannot be had.
    pub(crate) fn new(len: usize) -> Option<Mirror> {
        if len == 0 || len > MOST_BYTES {
            return None;
        }
        let room = len.next_multiple_of(LINE);
        if STATS[S_BYTES].fetch_add(room as u64, Ordering::Relaxed) as usize + room > most() {
            STATS[S_BYTES].fetch_sub(room as u64, Ordering::Relaxed);
            STATS[S_REFUSED].fetch_add(1, Ordering::Relaxed);
            return None;
        }
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        // SAFETY: a fresh allocation of our own.
        let bytes = unsafe { VirtualAlloc(std::ptr::null(), room, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as *mut u8;
        if bytes.is_null() {
            STATS[S_BYTES].fetch_sub(room as u64, Ordering::Relaxed);
            STATS[S_REFUSED].fetch_add(1, Ordering::Relaxed);
            return None;
        }
        STATS[S_WINDOWS].fetch_add(1, Ordering::Relaxed);
        let known = (0..(room / LINE).div_ceil(64)).map(|_| AtomicU64::new(0)).collect();
        Some(Mirror { bytes, len, room, known, lock: Mutex::new(()) })
    }

    fn hold(&self) -> std::sync::MutexGuard<'_, ()> {
        self.lock.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn set_known(&self, first: usize, end: usize, on: bool) {
        for line in first..end {
            let bit = 1u64 << (line % 64);
            if on {
                self.known[line / 64].fetch_or(bit, Ordering::Relaxed);
            } else {
                self.known[line / 64].fetch_and(!bit, Ordering::Relaxed);
            }
        }
    }

    fn is_known(&self, line: usize) -> bool {
        self.known[line / 64].load(Ordering::Relaxed) >> (line % 64) & 1 != 0
    }

    /// The lines `[from, to)` (offsets) touches are no longer known: a store
    /// there that does not go through [`Mirror::store`].
    pub(crate) fn forget(&self, from: usize, to: usize) {
        let to = to.min(self.len);
        if from >= to {
            return;
        }
        let _held = self.hold();
        self.set_known(from / LINE, to.div_ceil(LINE), false);
    }

    /// Stores title memory `[title, title + n)` at offset `from` of the
    /// window `window` (its mapping's first byte) and of the mirror: read
    /// into the mirror, then copied from it into the window. False, with
    /// nothing stored into the window and the lines touched forgotten, if a
    /// page of the title's range could not be read (the caller then stores
    /// it the old way).
    ///
    /// # Safety
    /// `window` maps the window's `len` bytes, writable; `[from, from + n)`
    /// lies inside it.
    pub(crate) unsafe fn store(&self, window: *mut u8, from: usize, title: *const u8, n: usize) -> bool {
        if n == 0 {
            return true;
        }
        debug_assert!(from + n <= self.len);
        let _held = self.hold();
        // SAFETY: inside the mirror (`from + n <= len <= room`).
        let ours = unsafe { std::slice::from_raw_parts_mut(self.bytes.add(from), n) };
        if !crate::host::read_into(title, ours) {
            self.set_known(from / LINE, (from + n).div_ceil(LINE), false);
            return false;
        }
        // SAFETY: the caller's; the mirror's bytes are ours.
        unsafe { std::ptr::copy_nonoverlapping(ours.as_ptr(), window.add(from), n) };
        // The lines held whole (the short last line whole to the window's
        // end); lines held in part keep what they were.
        let first = from.next_multiple_of(LINE) / LINE;
        let end = if from + n == self.len { self.room / LINE } else { (from + n) / LINE };
        if first < end {
            self.set_known(first, end, true);
        }
        STATS[S_STORED].fetch_add(1, Ordering::Relaxed);
        STATS[S_STORED_BYTES].fetch_add(n as u64, Ordering::Relaxed);
        true
    }

    /// Whether the window's bytes `[from, to)` (offsets) differ from `title`
    /// (`to - from` bytes): from the mirror, reading from the window
    /// (`window`, its mapping's first byte) the lines not known yet, which
    /// are known from then on. `None` if lines are not known and reading the
    /// window is not allowed (`read`: the bytes it may read; counted down).
    ///
    /// # Safety
    /// `window` maps the window, readable, in whole lines ([`Mirror::room`]
    /// bytes: a line lies in one page); nothing writes the window meanwhile
    /// but through [`Mirror::store`].
    pub(crate) unsafe fn differs(&self, window: *const u8, from: usize, to: usize, title: &[u8], read: &mut usize) -> Option<bool> {
        let to = to.min(self.len);
        if from >= to {
            return Some(false);
        }
        let _held = self.hold();
        let (first, end) = (from / LINE, to.div_ceil(LINE));
        let unknown: Vec<(usize, usize)> = {
            let mut runs: Vec<(usize, usize)> = Vec::new();
            for line in first..end {
                if !self.is_known(line) {
                    match runs.last_mut() {
                        Some(last) if last.1 == line => last.1 = line + 1,
                        _ => runs.push((line, line + 1)),
                    }
                }
            }
            runs
        };
        let unknown_bytes: usize = unknown.iter().map(|r| (r.1 - r.0) * LINE).sum();
        if unknown_bytes > *read {
            return None;
        }
        if unknown_bytes > 0 {
            *read -= unknown_bytes;
            let at = std::time::Instant::now();
            for &(a, b) in &unknown {
                // SAFETY: the caller's: whole lines of the window, mapped;
                // the mirror holds `room` bytes.
                unsafe { read_lines(self.bytes.add(a * LINE), window.add(a * LINE), b - a) };
            }
            self.set_known(first, end, true);
            STATS[S_LEARNED].fetch_add(1, Ordering::Relaxed);
            STATS[S_LEARNED_BYTES].fetch_add(unknown_bytes as u64, Ordering::Relaxed);
            STATS[S_LEARNED_US].fetch_add(at.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        // SAFETY: inside the mirror.
        let ours = unsafe { std::slice::from_raw_parts(self.bytes.add(from).cast_const(), to - from) };
        let differs = ours != &title[..to - from];
        STATS[S_ANSWERED].fetch_add(1, Ordering::Relaxed);
        STATS[S_ANSWERED_BYTES].fetch_add((to - from) as u64, Ordering::Relaxed);
        if !differs {
            STATS[S_SAME].fetch_add(1, Ordering::Relaxed);
        }
        Some(differs)
    }

    /// Whether all lines of `[from, to)` are known (for the check, `=2`).
    pub(crate) fn knows(&self, from: usize, to: usize) -> bool {
        let to = to.min(self.len);
        let _held = self.hold();
        (from / LINE..to.div_ceil(LINE)).all(|line| self.is_known(line))
    }

    /// The mirror's bytes `[from, to)` (tests).
    #[cfg(test)]
    pub(crate) fn bytes(&self, from: usize, to: usize) -> Vec<u8> {
        // SAFETY: inside the mirror.
        unsafe { std::slice::from_raw_parts(self.bytes.add(from), to - from) }.to_vec()
    }
}

impl Drop for Mirror {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        // SAFETY: our allocation, no longer used.
        unsafe { VirtualFree(self.bytes.cast(), 0, MEM_RELEASE) };
        STATS[S_WINDOWS].fetch_sub(1, Ordering::Relaxed);
        STATS[S_BYTES].fetch_sub(self.room as u64, Ordering::Relaxed);
    }
}

/// Copies `lines` whole lines of the window at `src` (line-aligned) into
/// `dst`, with streaming loads where the processor has AVX2 (a line in one
/// transfer over the bus), plain loads otherwise.
///
/// # Safety
/// `src` is mapped and readable for `lines * LINE` bytes, `dst` writable.
unsafe fn read_lines(dst: *mut u8, src: *const u8, lines: usize) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the caller's, and AVX2.
        return unsafe { read_lines_avx2(dst, src, lines) };
    }
    // SAFETY: the caller's.
    unsafe { std::ptr::copy_nonoverlapping(src, dst, lines * LINE) };
}

/// # Safety
/// [`read_lines`]'s, and AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn read_lines_avx2(dst: *mut u8, src: *const u8, lines: usize) {
    use std::arch::x86_64::*;
    // (Stores of this thread still in its write-combining buffers are let
    // out first, as a plain load would see them.)
    _mm_mfence();
    for i in 0..lines {
        // SAFETY: the caller's: a whole line, 32-byte aligned halves.
        unsafe {
            let at = src.add(i * LINE);
            let lo = _mm256_stream_load_si256(at as *const __m256i);
            let hi = _mm256_stream_load_si256(at.add(32) as *const __m256i);
            _mm256_storeu_si256(dst.add(i * LINE).cast(), lo);
            _mm256_storeu_si256(dst.add(i * LINE + 32).cast(), hi);
        }
    }
}

/// Mirrors now and their bytes; then, since the last line: compares the
/// mirror answered, their bytes, of them the ones that changed nothing;
/// compares that read lines not known from the window, the bytes read and
/// their µs; parts left to the old compare (no mirror, or past the bytes
/// allowed); stores through a mirror and their bytes; mirrors refused; the
/// check's compares and disagreements.
static STATS: [AtomicU64; 15] = [const { AtomicU64::new(0) }; 15];
const S_WINDOWS: usize = 0;
const S_BYTES: usize = 1;
const S_ANSWERED: usize = 2;
const S_ANSWERED_BYTES: usize = 3;
const S_SAME: usize = 4;
const S_LEARNED: usize = 5;
const S_LEARNED_BYTES: usize = 6;
const S_LEARNED_US: usize = 7;
const S_OLD: usize = 8;
const S_STORED: usize = 9;
const S_STORED_BYTES: usize = 10;
const S_REFUSED: usize = 11;
const S_CHECKED: usize = 12;
const S_CHECK_DIFFERED: usize = 13;
const S_US: usize = 14;

/// A part of a mirrored window's compare went the old way.
pub(crate) fn old_way() {
    STATS[S_OLD].fetch_add(1, Ordering::Relaxed);
}

/// The check (`=2`) compared a mirror's answer with the window's: `agreed`.
pub(crate) fn checked(agreed: bool, window_start: usize, from: usize, to: usize) {
    STATS[S_CHECKED].fetch_add(1, Ordering::Relaxed);
    if !agreed {
        let n = STATS[S_CHECK_DIFFERED].fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 32 || n.is_power_of_two() {
            tracing::warn!(
                n,
                window = format_args!("{window_start:#x}"),
                part = format_args!("{from:#x}..{to:#x}"),
                "a window's mirror and the window disagree on whether a refresh changes what a flight reads (VICTORY_BAR_MIRROR=2)"
            );
        }
    }
}

/// Time of a refresh's compares through mirrors, since `at`.
pub(crate) fn compared_since(at: std::time::Instant) {
    STATS[S_US].fetch_add(at.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// The frame-rate line's part, per frame over `frames`; `None` while off.
pub(crate) fn line(frames: f64) -> Option<String> {
    if level() == 0 {
        return None;
    }
    let take = |i: usize| STATS[i].swap(0, Ordering::Relaxed) as f64 / frames.max(1.0);
    let (answered, answered_kb, same) = (take(S_ANSWERED), take(S_ANSWERED_BYTES) / 1024.0, take(S_SAME));
    let (learned, learned_kb, learned_ms) = (take(S_LEARNED), take(S_LEARNED_BYTES) / 1024.0, take(S_LEARNED_US) / 1000.0);
    let old = take(S_OLD);
    let (stored, stored_mb) = (take(S_STORED), take(S_STORED_BYTES) / (1024.0 * 1024.0));
    let ms = take(S_US) / 1000.0;
    let (checked, differed) = (take(S_CHECKED), STATS[S_CHECK_DIFFERED].load(Ordering::Relaxed));
    let windows = STATS[S_WINDOWS].load(Ordering::Relaxed);
    let mb = STATS[S_BYTES].load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0);
    let refused = STATS[S_REFUSED].load(Ordering::Relaxed);
    let check = if level() == 2 { format!("; checked {checked:.1}, disagreements since the start {differed}") } else { String::new() };
    Some(format!(
        "windows in card memory the CPU maps compared in their mirrors, per frame (VICTORY_BAR_MIRROR={}): {answered:.1} \
         parts answered ({answered_kb:.1} KB), {same:.1} of them changing nothing, in {ms:.2} ms (the compares that read \
         the window before: the line above); of them {learned:.1} read lines not known yet from the window \
         ({learned_kb:.1} KB in {learned_ms:.2} ms); {old:.1} parts left to the old compare; {stored:.1} stores through a \
         mirror ({stored_mb:.2} MB); mirrors kept for {windows} windows ({mb:.1} MB), {refused} refused since the start{check}",
        level()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(len: usize, seed: u8) -> Vec<u8> {
        (0..len).map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed)).collect()
    }

    /// A line-aligned window in plain memory, whole lines.
    #[repr(align(64))]
    #[derive(Clone, Copy)]
    struct Line(#[allow(dead_code)] [u8; LINE]);

    #[derive(Clone)]
    struct Window(Vec<Line>);

    impl std::ops::Deref for Window {
        type Target = [u8];
        fn deref(&self) -> &[u8] {
            // SAFETY: the lines' bytes, contiguous.
            unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast(), self.0.len() * LINE) }
        }
    }

    impl std::ops::DerefMut for Window {
        fn deref_mut(&mut self) -> &mut [u8] {
            // SAFETY: as above.
            unsafe { std::slice::from_raw_parts_mut(self.0.as_mut_ptr().cast(), self.0.len() * LINE) }
        }
    }

    impl PartialEq for Window {
        fn eq(&self, other: &Window) -> bool {
            self[..] == other[..]
        }
    }

    impl std::fmt::Debug for Window {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "Window({} bytes)", self.len())
        }
    }

    fn window(len: usize) -> Window {
        Window(vec![Line([0xEE; LINE]); len.div_ceil(LINE)])
    }

    #[test]
    fn windows_over_the_most_get_none() {
        assert!(Mirror::new(0).is_none());
        assert!(Mirror::new(MOST_BYTES + 1).is_none());
        assert!(Mirror::new(100).is_some());
    }

    #[test]
    fn lines_not_known_are_read_once_then_answered_from_the_mirror() {
        let m = Mirror::new(4096).unwrap();
        let mut w = window(4096);
        let title = bytes(4096, 7);
        w[..4096].copy_from_slice(&title);
        let mut read = usize::MAX;
        // Not known: read from the window, then equal.
        assert_eq!(unsafe { m.differs(w.as_ptr(), 100, 200, &title[100..200], &mut read) }, Some(false));
        assert_eq!(usize::MAX - read, 192, "lines 64..256 read");
        assert!(m.knows(64, 256));
        // The window changes behind the mirror's back: no longer read, the
        // mirror answers (the case no store of ours leaves).
        w[150] ^= 1;
        assert_eq!(unsafe { m.differs(w.as_ptr(), 100, 200, &title[100..200], &mut read) }, Some(false));
        assert_eq!(usize::MAX - read, 192, "nothing read again");
        // Title bytes that differ inside the part.
        let mut now = title.clone();
        now[150] ^= 1;
        assert_eq!(unsafe { m.differs(w.as_ptr(), 100, 200, &now[100..200], &mut read) }, Some(true));
        // Outside the part but in its lines: no doubt, the part is the same.
        let mut now = title.clone();
        now[70] ^= 1;
        assert_eq!(unsafe { m.differs(w.as_ptr(), 100, 200, &now[100..200], &mut read) }, Some(false));
    }

    #[test]
    fn a_compare_past_the_bytes_allowed_is_left_to_the_old_way() {
        let m = Mirror::new(4096).unwrap();
        let w = window(4096);
        let title = bytes(4096, 1);
        let mut read = 64;
        assert_eq!(unsafe { m.differs(w.as_ptr(), 0, 128, &title[..128], &mut read) }, None);
        assert_eq!(read, 64, "nothing read");
        assert!(!m.knows(0, 128));
    }

    #[test]
    fn stores_go_to_window_and_mirror_and_know_the_lines_held_whole() {
        let m = Mirror::new(1024).unwrap();
        let mut w = window(1024);
        let title = bytes(1024, 3);
        // A store of [100, 300): lines 128..256 whole, 64.. and ..320 in part.
        assert!(unsafe { m.store(w.as_mut_ptr(), 100, title.as_ptr().add(100), 200) });
        assert_eq!(&w[100..300], &title[100..300]);
        assert_eq!(&w[99..100], &[0xEE], "nothing stored before the part");
        assert_eq!(&w[300..301], &[0xEE], "nor after it");
        assert_eq!(m.bytes(100, 300), &title[100..300]);
        assert!(m.knows(128, 256));
        assert!(!m.knows(64, 128), "the first line, held in part and not known before");
        assert!(!m.knows(256, 320), "the last line, held in part");
        let mut none = 0;
        assert_eq!(unsafe { m.differs(w.as_ptr(), 128, 256, &title[128..256], &mut none) }, Some(false));
        // A line known stays known through a store in part of it.
        let mut read = usize::MAX;
        assert_eq!(unsafe { m.differs(w.as_ptr(), 64, 128, &w[64..128].to_vec(), &mut read) }, Some(false));
        assert!(m.knows(64, 128));
        let other = bytes(1024, 99);
        assert!(unsafe { m.store(w.as_mut_ptr(), 70, other.as_ptr().add(70), 10) });
        assert!(m.knows(64, 128));
        assert_eq!(unsafe { m.differs(w.as_ptr(), 64, 128, &w[64..128].to_vec(), &mut none) }, Some(false));
        assert_eq!(m.bytes(64, 128), &w[64..128]);
        // Forgotten: read again.
        m.forget(70, 80);
        assert!(!m.knows(64, 128));
        assert_eq!(unsafe { m.differs(w.as_ptr(), 64, 128, &w[64..128].to_vec(), &mut none) }, None);
    }

    #[test]
    fn the_short_last_line_of_a_window_is_whole_to_its_end() {
        let m = Mirror::new(100).unwrap();
        let mut w = window(100);
        let title = bytes(100, 9);
        assert!(unsafe { m.store(w.as_mut_ptr(), 64, title.as_ptr().add(64), 36) });
        assert!(m.knows(64, 100));
        assert!(!m.knows(0, 64));
        let mut none = 0;
        let mut now = title.clone();
        now[99] ^= 1;
        assert_eq!(unsafe { m.differs(w.as_ptr(), 70, 100, &now[70..100], &mut none) }, Some(true));
        assert_eq!(unsafe { m.differs(w.as_ptr(), 70, 100, &title[70..100], &mut none) }, Some(false));
    }

    #[test]
    fn a_title_range_not_there_stores_nothing_and_forgets() {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree};
        let _ = crate::safecopy::on();
        let m = Mirror::new(8192).unwrap();
        let mut w = window(8192);
        let title = bytes(8192, 5);
        assert!(unsafe { m.store(w.as_mut_ptr(), 0, title.as_ptr(), 8192) });
        assert!(m.knows(0, 8192));
        // Reserved, not committed: a read fails.
        let hole = unsafe { VirtualAlloc(std::ptr::null(), 4096, MEM_RESERVE, PAGE_NOACCESS) } as *const u8;
        assert!(!hole.is_null());
        let before = w.clone();
        assert!(!unsafe { m.store(w.as_mut_ptr(), 4096, hole, 4096) });
        assert_eq!(w, before, "the window is left as it was");
        assert!(m.knows(0, 4096));
        assert!(!m.knows(4096, 8192));
        unsafe { VirtualFree(hole as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn the_counts_of_the_line_are_per_frame() {
        LEVEL_TEST.set(Some(1));
        let _ = line(1.0);
        let m = Mirror::new(4096).unwrap();
        let w = window(4096);
        let title = vec![0xEE; 4096];
        let mut read = usize::MAX;
        assert_eq!(unsafe { m.differs(w.as_ptr(), 0, 2048, &title[..2048], &mut read) }, Some(false));
        // (Other tests count at the same time: only the shape is checked.)
        let l = line(1.0).unwrap();
        assert!(l.contains("parts answered") && l.contains("read lines not known yet from the window"), "{l}");
        assert!(l.contains("VICTORY_BAR_MIRROR=1"), "{l}");
        LEVEL_TEST.set(None);
    }
}
