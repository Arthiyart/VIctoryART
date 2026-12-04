//! Refreshes a list leaves out as it records, because they lie within one it
//! noted already (`VICTORY_COVERED_REFRESH=1`; `=check`: none left out, but
//! each decision made and checked against a plain search of every range
//! noted, and counted; off by default). Read once a recording, at its first
//! refresh.
//!
//! From Kiloutre/kilo-nvidia 75bce11390 (Kiloutre, `VICTORY_COVERED_REFRESH`;
//! turned on there in 47c7b8f45b: -0.45 / -0.70 ms in two live ABBA runs, 4
//! of 4 rounds each).
//!
//! Why: a list notes a refresh of a host copy for each range its draws use
//! (`HostList::defer_refresh`), and left out only an exact repeat. In the
//! world of the original, of some 35,600 refresh steps a frame 22,600 lay
//! within a range of the same copy noted before in the same list: each a
//! step kept with its copy (an `Arc` clone), walked by every pass over the
//! steps at the submission (the spans, the asking, the front, the steps
//! themselves; "lists' steps" and "gathering" on the line's clock).
//!
//! Left out is a range within one range of the same copy noted since the
//! list last wrote title memory, and since it last noted a shader write of
//! that copy. Title writes forget exactly what the exact repeats forget
//! (`Deferred::title_written`, and with `VICTORY_WRITTEN_RANGE` only the
//! ranges that touch the places the write may change,
//! `Deferred::title_written_at`): a range within one of those would find the
//! same bytes, by the same reasoning that leaves out an exact repeat. Behind
//! a shader write of the copy (`Step::GpuWrite`, which flushes the copy's
//! pending refresh at its place) the step is kept (but for an exact repeat,
//! left out as before). Nothing else tells two refreshes of a copy apart:
//! the covering step stands earlier in the same list.
//!
//! What sees the steps (`VICTORY_ASK_SHADE`'s walks, the kept fronts,
//! `VICTORY_REFRESH_STEAL`'s calls, `VICTORY_LINE_REUSE`) sees the steps of
//! the switch off less the covered ones; `Deferred::refreshed` still gets
//! every key (the tables memo's probe moves on as before).
//!
//! The counts of a recording go to the frame line when it is reset, or when
//! its recording is let go whole: with `VICTORY_LISTS_BACK_EARLY` (on unless
//! `0`) a landed list's recording is taken from it (`HostList::take_held`)
//! and dropped once `retire`'s lag is over, never reset. Counted at resets
//! alone (as first ported), the line said "0 looked at in 0.0 lists" in game
//! (t81-check) although the rule ran on every list: [`Noted`]'s drop counts
//! too.

use super::ByCopy;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// 0 off, 1 on, 2 check.
fn mode() -> u8 {
    static MODE: std::sync::OnceLock<Result<u8, u32>> = std::sync::OnceLock::new();
    let mode = MODE.get_or_init(|| {
        #[cfg(feature = "diagnostics")]
        if let Some(bit) = crate::ab::bit("VICTORY_COVERED_REFRESH") {
            return Err(bit);
        }
        let mode = match std::env::var("VICTORY_COVERED_REFRESH").as_deref().map(str::trim) {
            Ok("1") => 1,
            Ok("check") => 2,
            _ => 0,
        };
        if mode != 0 {
            tracing::info!(
                "a list leaves out a refresh within one it noted already (VICTORY_COVERED_REFRESH={})",
                if mode == 2 { "check: none left out" } else { "1" }
            );
        }
        Ok(mode)
    });
    match *mode {
        Ok(mode) => mode,
        #[cfg(feature = "diagnostics")]
        Err(bit) => u8::from(crate::ab::on(bit)),
        #[cfg(not(feature = "diagnostics"))]
        Err(_) => 0,
    }
}

/// The ranges noted of one copy, none within another: by their beginnings,
/// and so by their ends.
#[derive(Default)]
struct Of {
    /// [`Noted::epoch`] + 1 the ranges are of; another: there are none.
    epoch: u64,
    /// The only range (most copies have one), if `more` is empty.
    one: (usize, usize),
    more: Vec<(usize, usize)>,
}

impl Of {
    /// Whether `[from, to)` is within a range; else it becomes one.
    fn within(&mut self, from: usize, to: usize) -> bool {
        if self.more.is_empty() {
            if self.one.0 <= from && to <= self.one.1 {
                return true;
            }
            if from <= self.one.0 && self.one.1 <= to {
                self.one = (from, to);
                return false;
            }
            self.more.extend([self.one.min((from, to)), self.one.max((from, to))]);
            return false;
        }
        // The last range that begins at or before it ends last of those.
        let mut at = self.more.partition_point(|r| r.0 <= from);
        if at > 0 && to <= self.more[at - 1].1 {
            return true;
        }
        // Those within it, which follow one another, are taken out.
        if at > 0 && self.more[at - 1].0 == from {
            at -= 1;
        }
        let end = at + self.more[at..].iter().take_while(|r| r.1 <= to).count();
        self.more.splice(at..end, [(from, to)]);
        false
    }

    /// The ranges `gone` says are gone; whether any is left.
    fn forget(&mut self, gone: impl Fn(usize, usize) -> bool) -> bool {
        if self.more.is_empty() {
            return !gone(self.one.0, self.one.1);
        }
        self.more.retain(|r| !gone(r.0, r.1));
        if self.more.len() == 1 {
            self.one = self.more[0];
            self.more.clear();
            return true;
        }
        !self.more.is_empty()
    }
}

/// What a recording noted of refreshes ([`Noted::leaves_out`]).
#[derive(Default)]
pub(super) struct Noted {
    /// The mode, as of the recording's first refresh.
    mode: Option<u8>,
    /// Counts the list's title writes (0 is no epoch of [`Of`]'s: `epoch + 1`
    /// is kept there).
    epoch: u64,
    copies: ByCopy<Of>,
    /// With `check`: every range noted of each copy since its ranges were
    /// last forgotten, as the fast way's (`epoch + 1`, ranges).
    plain: ByCopy<(u64, Vec<(usize, usize)>)>,
    /// Since the reset: refreshes looked at (no exact repeat), those within
    /// a range noted (left out, or with `check` would be), those left out,
    /// `check`: refreshes judged covered that the plain search does not
    /// cover (none may be).
    counts: [u64; 4],
}

impl Noted {
    /// Whether the refresh of `[from, to)` of `copy` (an address), no exact
    /// repeat, is left out.
    #[inline]
    pub(super) fn leaves_out(&mut self, copy: usize, from: usize, to: usize) -> bool {
        let mode = *self.mode.get_or_insert_with(mode);
        self.leaves_out_as(mode, copy, from, to)
    }

    fn leaves_out_as(&mut self, mode: u8, copy: usize, from: usize, to: usize) -> bool {
        if mode == 0 {
            return false;
        }
        self.counts[0] += 1;
        let epoch = self.epoch + 1;
        let of = self.copies.entry(copy).or_default();
        let within = if of.epoch != epoch {
            (of.epoch, of.one) = (epoch, (from, to));
            of.more.clear();
            false
        } else {
            of.within(from, to)
        };
        if mode == 2 {
            let plain = self.plain.entry(copy).or_default();
            if plain.0 != epoch {
                *plain = (epoch, Vec::new());
            }
            let expected = plain.1.iter().any(|r| r.0 <= from && to <= r.1);
            plain.1.push((from, to));
            // (A title write at known places forgets a range that took the
            // place of those within it, and those with it: the fast way may
            // keep what the plain one leaves out, never the other way.)
            if within && !expected {
                self.counts[3] += 1;
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| {
                    tracing::warn!(
                        from = format_args!("{from:#x}"),
                        to = format_args!("{to:#x}"),
                        within,
                        expected,
                        "a refresh was judged covered that a plain search of the ranges noted does not cover (VICTORY_COVERED_REFRESH=check)"
                    );
                });
            }
        }
        self.counts[1] += u64::from(within);
        let out = within && mode == 1;
        self.counts[2] += u64::from(out);
        out
    }

    /// A shader write of `copy` is noted: what comes behind it is noted anew.
    #[inline]
    pub(super) fn shaders_write(&mut self, copy: usize) {
        if !self.copies.is_empty()
            && let Some(of) = self.copies.get_mut(&copy)
        {
            of.epoch = 0;
        }
        if !self.plain.is_empty()
            && let Some(plain) = self.plain.get_mut(&copy)
        {
            plain.0 = 0;
        }
    }

    /// The list writes title memory, where is not known.
    #[inline]
    pub(super) fn title_written(&mut self) {
        self.epoch += 1;
    }

    /// The list writes title memory at `places` only (in order, joined, as
    /// `Deferred::forget_refreshed` has them): the ranges that touch them
    /// are forgotten.
    pub(super) fn title_written_at(&mut self, places: &[(usize, usize)]) {
        if self.copies.is_empty() {
            return;
        }
        let epoch = self.epoch + 1;
        let gone = |from: usize, to: usize| super::touches(places, from, to);
        for of in self.copies.values_mut().filter(|of| of.epoch == epoch) {
            if !of.forget(gone) {
                of.epoch = 0;
            }
        }
        for plain in self.plain.values_mut().filter(|p| p.0 == epoch) {
            plain.1.retain(|r| !gone(r.0, r.1));
        }
    }

    /// The recording's counts go to the frame line ([`line`]), once.
    fn count(&mut self) {
        if self.counts[0] != 0 {
            for (n, &c) in COUNTS.iter().zip(&self.counts) {
                n.fetch_add(c, Relaxed);
            }
            COUNTS[4].fetch_add(1, Relaxed);
            #[cfg(test)]
            COUNTED.with(|t| {
                let mut all = t.get();
                for (a, &c) in all.iter_mut().zip(&self.counts) {
                    *a += c;
                }
                all[4] += 1;
                t.set(all);
            });
        }
        self.counts = [0; 4];
    }

    /// The list is reset: its counts go to the frame line. (The room of a
    /// recording with many copies is not kept.)
    pub(super) fn clear(&mut self) {
        const KEPT: usize = 256;
        self.count();
        if self.copies.capacity() > KEPT * 2 {
            self.copies = ByCopy::default();
        } else {
            self.copies.clear();
        }
        if !self.plain.is_empty() {
            self.plain = ByCopy::default();
        }
        (self.mode, self.epoch, self.counts) = (None, 0, [0; 4]);
    }

    /// Tests: the mode, for the recording that begins.
    #[cfg(test)]
    pub(super) fn set(&mut self, mode: u8) {
        self.mode = Some(mode);
    }
}

/// A recording let go of without a reset (`HostList::take_held`, the list
/// retired whole) is counted as at a reset.
impl Drop for Noted {
    fn drop(&mut self) {
        self.count();
    }
}

/// [`Noted`]'s counts of the lists reset (or let go of) since the last line,
/// and those lists.
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

#[cfg(test)]
thread_local! {
    /// Tests: what this thread's recordings counted ([`COUNTS`] is shared
    /// by the tests running beside).
    static COUNTED: std::cell::Cell<[u64; 5]> = const { std::cell::Cell::new([0; 5]) };
}

/// Tests: what this thread's recordings counted since it began.
#[cfg(test)]
fn counted() -> [u64; 5] {
    COUNTED.with(std::cell::Cell::get)
}

/// The frame line, while the switch is on (or something was counted).
pub(super) fn line(frames: f64) {
    if frames <= 0.0 {
        return;
    }
    let n: [f64; 5] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed) as f64 / frames);
    if n[4] == 0.0 && mode() == 0 {
        return;
    }
    tracing::info!(
        "refreshes lists noted per frame (VICTORY_COVERED_REFRESH={}): {:.0} looked at (no exact repeat) in {:.1} lists, \
         {:.0} within a range noted before, {:.0} left out; judged covered against the plain search (check) {:.0}",
        ["0", "1", "check"][usize::from(mode())],
        n[0],
        n[4],
        n[1],
        n[2],
        n[3],
    );
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    struct Random(u64);

    impl Random {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as usize % n
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Op {
        Refresh(usize, usize, usize),
        Write(usize),
        Title,
        /// A title write at `[from, to)` only.
        TitleAt(usize, usize),
        Reset,
    }

    const COPIES: usize = 5;
    const LEN: usize = 64;

    /// The bytes of each copy every refresh must have seen fresh: per byte of
    /// a copy, the stretches (since the last write of the byte that counts)
    /// in which some refresh took it. Two orders of steps refresh the same
    /// if each byte is taken in the same stretches.
    fn taken(ops: &[Op]) -> std::collections::BTreeSet<(usize, usize, u64)> {
        let mut out = std::collections::BTreeSet::new();
        // Per copy and byte: the stretch it is in (moved on by any title
        // write that may change it, or a shader write of the copy).
        let mut stretch = [[0u64; LEN]; COPIES];
        let mut next = 1u64;
        for op in ops {
            match *op {
                Op::Refresh(c, from, to) => {
                    for (b, s) in stretch[c].iter().enumerate().take(to).skip(from) {
                        out.insert((c, b, *s));
                    }
                }
                Op::Write(c) => {
                    stretch[c] = [next; LEN];
                    next += 1;
                }
                Op::Title | Op::Reset => {
                    stretch = [[next; LEN]; COPIES];
                    next += 1;
                }
                Op::TitleAt(from, to) => {
                    // (All copies show the same title memory here.)
                    for s in &mut stretch {
                        s[from..to].fill(next);
                    }
                    next += 1;
                }
            }
        }
        out
    }

    /// Random orders: what is left out is what a plain search over all
    /// ranges noted says, and the bytes refreshed in each stretch are the
    /// same ones. With `check` nothing is left out and nothing differs.
    #[test]
    fn what_is_left_out_is_within_a_noted_range_and_the_same_bytes_are_refreshed() {
        let mut random = Random(0x9e37_79b9_7f4a_7c15);
        let mut noted = Noted::default();
        let (mut left, mut title) = (0, 0);
        for round in 0..3000 {
            noted.clear();
            let mode = [1, 1, 1, 2, 0][round % 5];
            noted.set(mode);
            let ops: Vec<Op> = (0..random.below(120))
                .map(|_| {
                    let c = random.below(COPIES);
                    match random.below(40) {
                        0 => Op::Title,
                        1 => {
                            let from = random.below(LEN);
                            Op::TitleAt(from, (from + 1 + random.below(8)).min(LEN))
                        }
                        2..5 => Op::Write(c),
                        5 if round % 7 == 0 => Op::Reset,
                        _ => {
                            let from = random.below(LEN);
                            let most = if random.below(4) == 0 { LEN } else { 8 };
                            let len = 1 + random.below(most);
                            Op::Refresh(c, from, (from + len).min(LEN))
                        }
                    }
                })
                .collect();
            let (mut kept, mut scoped) = (Vec::new(), false);
            // Every range noted since the copy's last write or a title write
            // touching it, the plain way.
            let mut plain: Vec<Vec<(usize, usize)>> = vec![Vec::new(); COPIES];
            for &op in &ops {
                match op {
                    Op::Refresh(c, from, to) => {
                        let within = plain[c].iter().any(|r| r.0 <= from && to <= r.1);
                        // (Copies are addresses; the copy's number + 1 here.)
                        let out = noted.leaves_out(c + 1, from, to);
                        // (Equal but after a title write at known places,
                        // where the fast way may keep more.)
                        assert!(!out || (mode == 1 && within), "round {round}: {op:?} of {ops:?}");
                        if !scoped {
                            assert_eq!(out, mode == 1 && within, "round {round}: {op:?} of {ops:?}");
                        }
                        left += usize::from(out);
                        plain[c].push((from, to));
                        if !out {
                            kept.push(op);
                        }
                    }
                    Op::Write(c) => {
                        noted.shaders_write(c + 1);
                        plain[c].clear();
                        kept.push(op);
                    }
                    Op::Title => {
                        title += 1;
                        scoped = false;
                        noted.title_written();
                        plain.iter_mut().for_each(Vec::clear);
                        kept.push(op);
                    }
                    Op::TitleAt(from, to) => {
                        scoped = true;
                        noted.title_written_at(&[(from, to)]);
                        plain.iter_mut().for_each(|p| p.retain(|r| !(r.0 < to && from < r.1)));
                        kept.push(op);
                    }
                    Op::Reset => {
                        scoped = false;
                        noted.clear();
                        noted.set(mode);
                        plain.iter_mut().for_each(Vec::clear);
                        kept.push(op);
                    }
                }
            }
            assert_eq!(taken(&kept), taken(&ops), "round {round}");
            assert_eq!(noted.counts[3], 0, "round {round}: check differs");
        }
        assert!(left > 10_000 && title > 1000, "{left} {title}");
    }

    /// The mode is asked at the recording's first refresh, and not again
    /// before its end.
    #[test]
    fn the_switch_is_read_once_a_recording() {
        let mut noted = Noted::default();
        noted.set(1);
        assert!(!noted.leaves_out(1, 0, 10));
        assert!(noted.leaves_out(1, 2, 4));
        assert_eq!(noted.counts[2], 1);
        noted.clear();
        noted.set(2);
        assert!(!noted.leaves_out(1, 0, 10));
        assert!(!noted.leaves_out(1, 2, 4), "check: kept");
        assert_eq!(noted.counts[1..], [1, 0, 0]);
        noted.clear();
        noted.set(0);
        assert!(!noted.leaves_out(1, 0, 10));
        assert!(!noted.leaves_out(1, 2, 4));
        assert_eq!(noted.counts, [0; 4]);
    }

    /// What [`counted`] moved by since `before`.
    pub(super) fn since(before: [u64; 5]) -> [u64; 5] {
        let now = counted();
        std::array::from_fn(|i| now[i] - before[i])
    }

    /// A recording taken whole (as `HostList::take_held` takes it, with
    /// `std::mem::take`) and dropped is counted once, as at a reset; its
    /// place, a new recording, and a reset of nothing count nothing.
    #[test]
    fn a_recording_let_go_of_is_counted_as_at_a_reset() {
        let before = counted();
        let mut noted = Noted::default();
        noted.set(2);
        assert!(!noted.leaves_out(1, 0, 10));
        assert!(!noted.leaves_out(1, 2, 4));
        assert!(!noted.leaves_out(2, 2, 4));
        let taken = std::mem::take(&mut noted);
        assert_eq!(since(before), [0; 5], "not before it is let go");
        drop(taken);
        assert_eq!(since(before), [3, 1, 0, 0, 1]);
        noted.clear();
        drop(noted);
        assert_eq!(since(before), [3, 1, 0, 0, 1], "nothing more");
        // Reset, then dropped: once.
        let mut noted = Noted::default();
        noted.set(1);
        assert!(!noted.leaves_out(1, 0, 10));
        assert!(noted.leaves_out(1, 2, 4));
        noted.clear();
        drop(noted);
        assert_eq!(since(before), [5, 2, 1, 0, 2]);
    }

    /// Ranges of a copy stay in order and none within another, whatever comes.
    #[test]
    fn a_range_takes_the_place_of_those_within_it() {
        let mut of = Of { epoch: 1, one: (10, 20), more: Vec::new() };
        assert!(!of.within(30, 40));
        assert!(!of.within(50, 60));
        assert_eq!(of.more, [(10, 20), (30, 40), (50, 60)]);
        assert!(!of.within(15, 35), "over two together, in neither");
        assert!(!of.within(30, 60));
        assert_eq!(of.more, [(10, 20), (15, 35), (30, 60)]);
        assert!(!of.within(10, 35));
        assert_eq!(of.more, [(10, 35), (30, 60)]);
        assert!(of.within(10, 35) && of.within(30, 30) && of.within(59, 60));
        assert!(!of.within(0, 100));
        assert_eq!(of.more, [(0, 100)]);
        assert!(of.within(99, 100) && !of.within(100, 101));
        // Forgotten where a write touches.
        let mut of = Of { epoch: 1, one: (0, 0), more: vec![(0, 10), (20, 30), (40, 50)] };
        assert!(of.forget(|a, b| a < 25 && 15 < b));
        assert_eq!(of.more, [(0, 10), (40, 50)]);
        assert!(of.forget(|a, _| a == 0));
        assert!(of.more.is_empty() && of.one == (40, 50));
        assert!(!of.forget(|_, _| true));
    }
}

/// `VICTORY_COVERED_REFRESH` over whole submissions, through the real
/// recording (`HostList::defer_*`) and steps (`Batch::refresh_front`,
/// `HostList::run_deferred`, `Batch::fill`, `Batch::flush`).
#[cfg(test)]
mod submission_tests {
    use super::super::{Batch, HostList, Step};
    use crate::shadow::Shadow;
    use std::sync::Arc;

    struct Random(u64);

    impl Random {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as usize % n
        }
    }

    /// Write-watched memory, as the title's (never given back: copies of it
    /// stay known), or plain.
    fn memory(len: usize, watched: bool) -> usize {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let flags = MEM_RESERVE | MEM_COMMIT | if watched { MEM_WRITE_WATCH } else { 0 };
        // SAFETY: a plain allocation.
        let at = unsafe { VirtualAlloc(std::ptr::null(), len, flags, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        at
    }

    /// The path of the game's lists: refreshes asked as draws ask them
    /// (`Shadow::refresh`, from the translation threads with `VICTORY_THIN`),
    /// and the recording let go of at landing (`VICTORY_LISTS_BACK_EARLY`,
    /// on by default: `HostList::take_held`, dropped after `retire`'s lag),
    /// never reset. Its counts reach the frame line (they were lost there:
    /// "0 looked at in 0.0 lists" in game), and the steps are those of the
    /// rule: `check` keeps every one, `1` leaves out the covered one.
    #[test]
    fn a_list_let_go_at_its_landing_counts_its_refreshes() {
        let Some(host) = super::super::host() else {
            eprintln!("no D3D12 device: skipped");
            return;
        };
        const LEN: usize = 64 << 10;
        let at = memory(LEN, false);
        let copy = Shadow::unbacked(at as u64, at as *mut u8, LEN as u64, false);
        let other = Shadow::unbacked(at as u64, at as *mut u8, LEN as u64, false);
        let list = host.new_list().expect("a host list");
        let refreshes = |list: &HostList| {
            list.deferred()
                .copies
                .iter()
                .filter_map(|s| match s {
                    Step::Refresh(c, from, len) => Some((Arc::ptr_eq(c, &copy), from - at, *len)),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        let before = super::counted();
        for (mode, kept) in [(2u8, 5usize), (1, 4)] {
            list.deferred().covered.set(mode);
            copy.refresh(&list, at as u64, 4096);
            // Within it: looked at, covered.
            copy.refresh(&list, (at + 256) as u64, 512);
            // An exact repeat: not looked at (left out as ever).
            copy.refresh(&list, (at + 256) as u64, 512);
            // Another copy of the same bytes: not covered by this one's.
            other.refresh(&list, (at + 256) as u64, 512);
            copy.refresh(&list, (at + 8192) as u64, 64);
            // A shader write of the copy: what comes behind is noted anew.
            list.defer_gpu_write(&copy, at + 8192, 64);
            copy.refresh(&list, (at + 8192) as u64, 32);
            assert_eq!(refreshes(&list).len(), kept, "mode {mode}: {:?}", refreshes(&list));
            if mode == 1 {
                assert!(!refreshes(&list).contains(&(true, 256, 512)), "the covered one left out");
            }
            // The landing.
            let held = list.take_held();
            assert!(refreshes(&list).is_empty());
            drop(held);
        }
        // 5 looked at each time, 1 covered each time, 1 left out (on).
        assert_eq!(super::tests::since(before), [10, 2, 1, 0, 2]);
        drop(list);
    }

    /// Lists recorded in random orders (refreshes, shader writes, title
    /// copies, fills of title memory, work that writes title memory), off
    /// and on, each in its own copy of the same memory: on, the steps are
    /// those off less the refreshes within one noted since the last title
    /// write touching it and the last shader write of the copy (a plain
    /// search); and after the submission the copies' bytes, the fills' bytes
    /// and title memory are the same, title memory having been written since
    /// the copies took it.
    #[test]
    #[ignore = "global guards, faults and refreshes: disturbs the other watch tests when run beside them; run alone with --ignored"]
    fn covered_refreshes_change_nothing_of_a_submission() {
        let Some(host) = super::super::host() else {
            eprintln!("no D3D12 device: skipped");
            return;
        };
        const PAGE: usize = 64 << 10;
        const COPIES: usize = 4;
        const EACH: usize = 2 * PAGE;
        const LISTS: usize = 3;
        const FILLS: usize = 1024;
        #[derive(Clone, Copy, Debug)]
        enum Op {
            Refresh(usize, usize, usize),
            Write(usize, usize, usize),
            /// Into a copy's title memory, from the source.
            Copy(usize, usize, usize),
            Fill(usize, usize),
            Run(usize, usize, u64),
        }
        let _one = crate::watch::SUBMITTING.lock().unwrap_or_else(|e| e.into_inner());
        let mut random = Random(0x0c0f_fee5_1075_1234);
        // Each arm's title memory, source, copies' and fills' memory.
        let arms: Vec<(usize, usize, usize, usize)> = (0..2)
            .map(|_| (memory(COPIES * EACH, true), memory(EACH, false), memory(COPIES * EACH, false), memory(FILLS * 64, false)))
            .collect();
        let (mut wrong, mut left, mut taken) = (Vec::new(), 0, 0);
        for round in 0..60usize {
            let copies: Vec<Vec<Arc<Shadow>>> = arms
                .iter()
                .map(|a| {
                    (0..COPIES)
                        .map(|i| {
                            let s = Shadow::unbacked((a.0 + i * EACH) as u64, (a.2 + i * EACH) as *mut u8, EACH as u64, false);
                            s.update(a.0 + i * EACH, EACH);
                            s
                        })
                        .collect()
                })
                .collect();
            for word in 0..COPIES * EACH / 8 {
                let v = (round as u64 + 1) << 32 | word as u64;
                for a in &arms {
                    // SAFETY: the test's own title memory and source.
                    unsafe {
                        ((a.0 + word * 8) as *mut u64).write_volatile(v);
                        if word < EACH / 8 {
                            ((a.1 + word * 8) as *mut u64).write_volatile(!v);
                        }
                    }
                }
            }
            let mut fill = 0;
            let ops: Vec<Vec<Op>> = (0..LISTS)
                .map(|_| {
                    (0..random.below(160))
                        .map(|_| {
                            let c = random.below(COPIES);
                            match random.below(48) {
                                0 => Op::Copy(c, random.below(EACH / 64 - 64) * 64, 64 * (1 + random.below(64))),
                                1 => Op::Run(c, random.below(EACH / 8), random.below(1 << 30) as u64),
                                2 => Op::Write(c, random.below(EACH / 256 - 16) * 256, 256 * (1 + random.below(16))),
                                3..6 if fill < FILLS => {
                                    fill += 1;
                                    Op::Fill(fill - 1, random.below(COPIES * EACH / 64) * 64)
                                }
                                _ => {
                                    let from = random.below(EACH / 16) * 16;
                                    let most = if random.below(6) == 0 { EACH / 16 } else { 64 };
                                    let len = 16 * (1 + random.below(most));
                                    Op::Refresh(c, from, len.min(EACH - from))
                                }
                            }
                        })
                        .collect()
                })
                .collect();
            let mut given = Vec::new();
            for (arm, a) in arms.iter().enumerate() {
                let of = &copies[arm];
                let lists: Vec<HostList> = ops
                    .iter()
                    .map(|ops| {
                        let list = host.new_list().expect("a host list");
                        list.deferred().covered.set(arm as u8);
                        for &op in ops {
                            match op {
                                Op::Refresh(c, from, len) => list.defer_refresh(&of[c], a.0 + c * EACH + from, len),
                                Op::Write(c, from, len) => list.defer_gpu_write(&of[c], a.0 + c * EACH + from, len),
                                Op::Copy(c, to, len) => list.defer_copy((a.0 + c * EACH + to) as *mut u8, (a.1 + to) as *const u8, len),
                                Op::Fill(n, from) => list.defer_fill((a.3 + n * 64) as *mut u8, (a.0 + from) as *const u8, 64),
                                Op::Run(c, word, v) => {
                                    let at = a.0 + c * EACH + word * 8;
                                    // SAFETY: the test's own title memory.
                                    list.defer(move || unsafe { (at as *mut u64).write_volatile(v) });
                                }
                            }
                        }
                        list
                    })
                    .collect();
                let which = |s: &Arc<Shadow>| of.iter().position(|c| Arc::ptr_eq(c, s)).expect("a copy of the arm");
                // Kind, copy, from, to (as offsets into the arm's memory).
                let steps: Vec<Vec<(u8, usize, usize, usize)>> = lists
                    .iter()
                    .map(|list| {
                        list.deferred()
                            .copies
                            .iter()
                            .map(|step| match step {
                                Step::Refresh(s, at, len) => (0, which(s), at - a.0, at - a.0 + len),
                                Step::GpuWrite(s, at, len) => (1, which(s), at - a.0, at - a.0 + len),
                                &Step::Copy(dst, src, len) => (2, 0, dst - a.0, (src - a.1) << 20 | len),
                                &Step::Fill(dst, src, len, _) => (3, 0, dst - a.3, (src - a.0) << 20 | len),
                                Step::Run(_) => (4, 0, 0, 0),
                                _ => (5, 0, 0, 0),
                            })
                            .collect()
                    })
                    .collect();
                let runs: Vec<&HostList> = lists.iter().collect();
                // The submission.
                let mut batch = Batch::default();
                batch.refresh_front(&runs, &[]);
                for list in &runs {
                    list.run_deferred(&mut batch, &[], |_| false);
                }
                batch.fill();
                batch.flush();
                drop(batch);
                // SAFETY: the arm's memory.
                let bytes = |at: usize, len: usize| unsafe { std::slice::from_raw_parts(at as *const u8, len).to_vec() };
                given.push((steps, bytes(a.2, COPIES * EACH), bytes(a.3, FILLS * 64), bytes(a.0, COPIES * EACH)));
            }
            let (off, on) = (&given[0], &given[1]);
            // The steps left by the plain rule (a title copy forgets the
            // ranges it touches, as `VICTORY_WRITTEN_RANGE` has it here: one
            // place, plain memory shown nowhere else; off, all of them).
            let scoped = super::super::written_range();
            let mut plain = Vec::new();
            for steps in &off.0 {
                let mut noted: Vec<Vec<(usize, usize)>> = vec![Vec::new(); COPIES];
                let mut kept = Vec::new();
                for &step in steps {
                    match step {
                        (0, c, from, to) => {
                            let within = noted[c].iter().any(|r| r.0 <= from && to <= r.1);
                            noted[c].push((from, to));
                            if within {
                                left += 1;
                                continue;
                            }
                            taken += 1;
                        }
                        (1, c, ..) => noted[c].clear(),
                        (2, _, dst, len) if scoped => {
                            let (dst, len) = (dst, len & 0xf_ffff);
                            // (Offsets into the arm's title memory, all copies'.)
                            for n in &mut noted {
                                n.retain(|r| !(r.0 < dst + len && dst < r.1));
                            }
                        }
                        (2 | 4, ..) => noted.iter_mut().for_each(Vec::clear),
                        _ => {}
                    }
                    kept.push(step);
                }
                plain.push(kept);
            }
            for (what, same) in
                [("steps", on.0 == plain), ("copies' bytes", on.1 == off.1), ("fills' bytes", on.2 == off.2), ("title memory", on.3 == off.3)]
            {
                if !same {
                    wrong.push(format!("round {round}: {what}"));
                }
            }
        }
        println!("[covered oracle] {left} refreshes left out, {taken} kept");
        assert!(wrong.is_empty(), "{} differ: {}", wrong.len(), wrong.iter().take(12).cloned().collect::<Vec<_>>().join("; "));
        assert!(left > 1000 && taken > 1000, "{left} {taken}");
    }
}
