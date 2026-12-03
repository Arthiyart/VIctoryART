//! The submit clock's "the lists' steps" stage split by kind of step
//! (`VICTORY_STEPS_SPLIT=1`; off by default), and the switch that leaves the
//! pending fills pending across steps of ours that write only host memory
//! (`VICTORY_FILLS_PAST_HOST=1`; off by default).
//!
//! What the stage is: no D3D12 recording. The title's command lists are
//! recorded and closed by the threads that translate them (`list::thin`);
//! the preludes are planned and recorded in stages of their own. "The lists'
//! steps" is `HostList::run_deferred` for each list of the submission, in
//! order: the submission-time work each list noted while it was recorded,
//! some 40,000-50,000 steps a frame: the title's buffer copies done on the
//! CPU, the fills of the lists' upload memory from title memory (noted, done
//! in batches), copies at their place, the refreshes of host copies (noted
//! into the submission's batch, mostly held already by the refreshes in
//! front), the ranges given to shaders (the copy's pending refresh done and
//! the range declared), the textures due, and steps of ours (code run at
//! submission, on title memory or on host memory alone). Each depends on
//! what the steps before it did to title memory and to the batch, so they
//! are done one after the other on the submitting thread.
//!
//! The split (a clock reading around each step, so the stage itself grows
//! with it on: the parts' shares are what it tells) gives per frame, for each
//! kind, its milliseconds and its steps, and apart the batches of fills done
//! inside the steps: how many, their fills, their milliseconds, and how many
//! came before a step of ours on host memory alone (those
//! `VICTORY_FILLS_PAST_HOST=1` leaves pending).
//!
//! `VICTORY_FILLS_PAST_HOST=1`: a fill copies title memory into the list's
//! own upload memory, which only the card reads. A step of ours on host
//! memory alone (`HostList::defer_host`, `defer_host_read`) writes no title
//! memory (that is what sets it apart from `HostList::defer`) and none of the
//! upload memory a fill writes (each takes its own piece of the list's
//! scratch memory): the fills pending before it read and write the same
//! bytes whether they are done before it or after. With the switch they stay
//! pending there, and are done with the others at the next step that writes
//! title memory, or at the end of the steps ("fills"), where a batch of 96 or
//! more is spread over the kept threads: instead of many small batches on
//! the submitting thread, one before each such step (textures put three of
//! them in each list that uploads one).

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// Whether the split is counted (and printed with the submit clock's lines).
pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_STEPS_SPLIT").is_some_and(|v| v == "1"))
}

/// Whether a step of ours on host memory alone leaves the pending fills
/// pending (see the module's text).
pub(super) fn fills_past_host() -> bool {
    #[cfg(test)]
    if let Some(forced) = PAST_HOST_IN_TEST.get() {
        return forced;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FILLS_PAST_HOST").is_some_and(|v| v == "1"))
}

/// Whether the pending fills are done before a step of ours: always before
/// one that may write title memory (`Step::Run`), and before one on host
/// memory alone (`host`) unless [`fills_past_host`].
pub(super) fn fills_first(host: bool) -> bool {
    !host || !fills_past_host()
}

/// Whether a range given to shaders (`Step::GpuWrite`) that the
/// submission's steps gave already, the same copy, address and bytes, skips
/// [`crate::shadow::Shadow::writing`] the second time
/// (`VICTORY_GIVEN_ONCE=1`; off by default). The copy's pending refresh is
/// still done first (`Batch::flush_one`), as every time.
///
/// Why it is exact: within one preparing, a second `writing` of a range
/// changes nothing. It takes the copy's two locks, counts the range for the
/// submission being prepared ([`crate::shadow::preparing`], set once before
/// the steps), which a range counted for it already is not counted again,
/// and finds the range among the pending ones (a scan of all of them) and
/// returns. With the relay ([`crate::shadow::relay`], the only case this
/// acts in) a range leaves the pending ones only when the last submission
/// that counted it is landed (`Shadow::copy_back_done`, `Flights` in `shadow.rs`): this
/// one has not even gone, so the range is still there. Each list declares a
/// range once until it writes title memory (`HostList::defer_gpu_write`),
/// but the ~11 lists of a submission declare the same ranges again, and a
/// list again after each title write.
pub(super) fn given_once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GIVEN_ONCE").is_some_and(|v| v == "1")) && crate::shadow::relay()
}

/// Since the last line, with [`given_once`]: ranges given to shaders gone
/// through by the steps, of them those given already in the submission
/// (`Shadow::writing` left out), and the nanoseconds of the `writing` calls
/// made (diagnostic of what one costs: timed only with [`on`]).
static GIVEN: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// One list's ranges given to shaders: `all` gone through, `again` left
/// out, `ns` in the `writing` calls made (0 when not timed).
pub(super) fn given(all: u64, again: u64, ns: u64) {
    if all > 0 {
        GIVEN[0].fetch_add(all, Relaxed);
        GIVEN[1].fetch_add(again, Relaxed);
        GIVEN[2].fetch_add(ns, Relaxed);
    }
}

/// [`given_once`]'s line over `frames` (and it starts again).
pub(super) fn given_line(frames: f64) {
    if !given_once() || frames <= 0.0 {
        return;
    }
    let g: Vec<u64> = GIVEN.iter().map(|n| n.swap(0, Relaxed)).collect();
    let made = g[0] - g[1];
    tracing::info!(
        "ranges given to shaders in the lists' steps per frame (VICTORY_GIVEN_ONCE=1): {:.0} gone through, {:.0} given already in the submission          (the copy's locks, count and scan of its pending ranges left out), {:.0} declared{}",
        g[0] as f64 / frames,
        g[1] as f64 / frames,
        made as f64 / frames,
        if g[2] > 0 && made > 0 {
            format!(", {:.2} ms in them, {:.0} ns each (VICTORY_STEPS_SPLIT)", g[2] as f64 / frames / 1e6, g[2] as f64 / made as f64)
        } else {
            String::new()
        },
    );
}

#[cfg(test)]
thread_local! {
    /// [`fills_past_host`], for this thread's tests.
    pub(super) static PAST_HOST_IN_TEST: Cell<Option<bool>> = const { Cell::new(None) };
}

/// The kinds of step, in the line's order.
pub(super) const KINDS: [&str; 9] = [
    "title copies",
    "fills noted",
    "copies at their place",
    "refreshes noted",
    "steps of ours on title memory",
    "steps of ours on host memory",
    "ranges given to shaders",
    "textures",
    "each list's textures at its end",
];

pub(super) const COPY: usize = 0;
pub(super) const FILL: usize = 1;
pub(super) const PLACED: usize = 2;
pub(super) const REFRESH: usize = 3;
pub(super) const RUN: usize = 4;
pub(super) const HOST: usize = 5;
pub(super) const GPU_WRITE: usize = 6;
pub(super) const TEXTURE: usize = 7;
pub(super) const END: usize = 8;

/// Since the last line: nanoseconds per kind, steps per kind, then the
/// batches of fills inside the steps ([`F_BATCHES`]...).
static COUNTS: [AtomicU64; 2 * KINDS.len() + 5] = [const { AtomicU64::new(0) }; 2 * KINDS.len() + 5];

/// Batches of fills done inside the steps, their fills, their nanoseconds,
/// those before a step of ours on host memory alone, and such steps that
/// left fills pending ([`fills_past_host`]).
const F_BATCHES: usize = 2 * KINDS.len();
const F_FILLS: usize = F_BATCHES + 1;
const F_NS: usize = F_BATCHES + 2;
const F_BEFORE_HOST: usize = F_BATCHES + 3;
const F_KEPT: usize = F_BATCHES + 4;

/// One list's split, added once when dropped. Nothing is read or counted
/// while the split is off.
pub(super) struct Tally {
    on: bool,
    ns: [Cell<u64>; KINDS.len()],
    steps: [Cell<u64>; KINDS.len()],
    fills: [Cell<u64>; 5],
}

impl Tally {
    pub(super) fn new() -> Tally {
        Tally {
            on: on(),
            ns: [const { Cell::new(0) }; KINDS.len()],
            steps: [const { Cell::new(0) }; KINDS.len()],
            fills: [const { Cell::new(0) }; 5],
        }
    }

    /// A step of `kind` begins; it ends when what this returns is dropped.
    pub(super) fn step(&self, kind: usize) -> Timed<'_> {
        Timed(self, kind, self.on.then(Instant::now))
    }

    /// A batch of `fills` fills done inside the steps, in `ns`; `before_host`:
    /// before a step of ours on host memory alone.
    pub(super) fn fills_done(&self, fills: usize, ns: u64, before_host: bool) {
        if !self.on || fills == 0 {
            return;
        }
        let add = |i: usize, n: u64| self.fills[i].set(self.fills[i].get() + n);
        add(0, 1);
        add(1, fills as u64);
        add(2, ns);
        add(3, u64::from(before_host));
    }

    /// A step of ours on host memory alone left `fills` fills pending.
    pub(super) fn kept(&self, fills: usize) {
        if self.on && fills > 0 {
            self.fills[4].set(self.fills[4].get() + 1);
        }
    }

    /// Whether the split is on (callers time only then).
    pub(super) fn timing(&self) -> bool {
        self.on
    }
}

impl Drop for Tally {
    fn drop(&mut self) {
        if !self.on {
            return;
        }
        for k in 0..KINDS.len() {
            COUNTS[k].fetch_add(self.ns[k].get(), Relaxed);
            COUNTS[KINDS.len() + k].fetch_add(self.steps[k].get(), Relaxed);
        }
        for (i, n) in self.fills.iter().enumerate() {
            COUNTS[F_BATCHES + i].fetch_add(n.get(), Relaxed);
        }
    }
}

/// A step being timed ([`Tally::step`]).
pub(super) struct Timed<'a>(&'a Tally, usize, Option<Instant>);

impl Drop for Timed<'_> {
    fn drop(&mut self) {
        if let Some(began) = self.2 {
            let t = self.0;
            t.ns[self.1].set(t.ns[self.1].get() + began.elapsed().as_nanos() as u64);
            t.steps[self.1].set(t.steps[self.1].get() + 1);
        }
    }
}

/// The line's text from the counts per frame.
fn text(c: &[f64]) -> String {
    let all: f64 = c[..KINDS.len()].iter().sum();
    let parts: Vec<String> = KINDS
        .iter()
        .enumerate()
        .filter(|&(k, _)| c[KINDS.len() + k] > 0.0)
        .map(|(k, name)| format!("{name} {:.2} ({:.0})", c[k] / 1e6, c[KINDS.len() + k]))
        .collect();
    format!(
        "the lists' steps by kind, ms per frame (steps) (VICTORY_STEPS_SPLIT; timed one by one, so the stage grows with it): {:.2} in all: {}; \
         of them fills done inside the steps {:.2} ms in {:.1} batches of {:.0} fills, {:.1} batches before a step of ours on host memory alone, \
         {:.1} such steps left the fills pending (VICTORY_FILLS_PAST_HOST={})",
        all / 1e6,
        parts.join(", "),
        c[F_NS] / 1e6,
        c[F_BATCHES],
        c[F_FILLS],
        c[F_BEFORE_HOST],
        c[F_KEPT],
        u8::from(fills_past_host()),
    )
}

/// The split's line over `frames` (and it starts again), if anything was
/// counted.
pub(super) fn line(frames: f64) {
    if !on() {
        return;
    }
    let raw: Vec<u64> = COUNTS.iter().map(|n| n.swap(0, Relaxed)).collect();
    if frames <= 0.0 || raw.iter().all(|&n| n == 0) {
        return;
    }
    let c: Vec<f64> = raw.iter().map(|&n| n as f64 / frames).collect();
    tracing::info!("{}", text(&c));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_line_names_each_kind_that_had_steps() {
        let mut c = vec![0.0; COUNTS.len()];
        c[FILL] = 1.5e6;
        c[KINDS.len() + FILL] = 16000.0;
        c[HOST] = 0.25e6;
        c[KINDS.len() + HOST] = 1100.0;
        c[F_NS] = 2.0e6;
        c[F_BATCHES] = 900.0;
        c[F_FILLS] = 15000.0;
        c[F_BEFORE_HOST] = 850.0;
        let line = text(&c);
        assert!(line.contains("1.75 in all"), "{line}");
        assert!(line.contains("fills noted 1.50 (16000)"), "{line}");
        assert!(line.contains("steps of ours on host memory 0.25 (1100)"), "{line}");
        assert!(!line.contains("title copies"), "{line}");
        assert!(line.contains("2.00 ms in 900.0 batches of 15000 fills, 850.0 batches before"), "{line}");
    }

    #[test]
    fn fills_wait_past_steps_on_host_memory_alone_only_with_the_switch() {
        PAST_HOST_IN_TEST.set(Some(false));
        assert!(fills_first(true) && fills_first(false));
        PAST_HOST_IN_TEST.set(Some(true));
        assert!(!fills_first(true), "on host memory alone: left pending");
        assert!(fills_first(false), "code that may write title memory: done first");
        PAST_HOST_IN_TEST.set(None);
    }

    /// Fills, a step of ours on host memory alone between them (it reads the
    /// fills' title memory and writes scratch memory of its own), then a
    /// title write: the same bytes everywhere whether the first fills are
    /// done before that step or with the others after it.
    #[test]
    fn fills_left_past_a_step_on_host_memory_give_the_same_bytes() {
        let run = |past: bool| {
            PAST_HOST_IN_TEST.set(Some(past));
            let title: Vec<u8> = (0..4096u32).map(|i| (i * 13 + 5) as u8).collect();
            let mut upload = vec![0u8; 4096];
            let mut scratch = vec![0u8; 256];
            let mut batch = super::super::Batch::default();
            // Two fills, the step of ours, two more fills (as `run_deferred`).
            let fill_at = |batch: &mut super::super::Batch, upload: &mut [u8], at: usize| {
                batch.fills.push((upload.as_mut_ptr() as usize + at, title.as_ptr() as usize + at, 512));
            };
            fill_at(&mut batch, &mut upload, 0);
            fill_at(&mut batch, &mut upload, 512);
            let kept = if fills_first(true) {
                batch.fill();
                0
            } else {
                batch.fills.len()
            };
            // The step: reads title memory, writes its own scratch.
            for (i, b) in scratch.iter_mut().enumerate() {
                *b = title[1000 + i] ^ 0x5a;
            }
            fill_at(&mut batch, &mut upload, 1024);
            fill_at(&mut batch, &mut upload, 2048);
            // The end of the steps: what is pending is done.
            batch.fill();
            PAST_HOST_IN_TEST.set(None);
            (upload, scratch, kept)
        };
        let (before, before_scratch, kept_before) = run(false);
        let (past, past_scratch, kept_past) = run(true);
        assert_eq!((kept_before, kept_past), (0, 2), "the switch leaves the two fills pending");
        assert!(before == past, "the upload memory holds the same bytes");
        assert_eq!(before_scratch, past_scratch);
        assert_eq!(&before[..512], &(0..512u32).map(|i| (i * 13 + 5) as u8).collect::<Vec<_>>()[..]);
        assert!(before[1536..2048].iter().all(|&b| b == 0), "nothing filled there");
    }

    #[test]
    fn a_tally_counts_only_when_on() {
        let off = Tally { on: false, ns: Default::default(), steps: Default::default(), fills: Default::default() };
        drop(off.step(COPY));
        off.fills_done(10, 5, true);
        off.kept(3);
        assert_eq!(off.steps[COPY].get(), 0);
        assert_eq!(off.fills[0].get(), 0);
        assert_eq!(off.fills[4].get(), 0);
        std::mem::forget(off);
        let on = Tally { on: true, ns: Default::default(), steps: Default::default(), fills: Default::default() };
        drop(on.step(GPU_WRITE));
        drop(on.step(GPU_WRITE));
        on.fills_done(10, 5, true);
        on.fills_done(0, 5, false);
        on.kept(0);
        on.kept(2);
        assert_eq!(on.steps[GPU_WRITE].get(), 2);
        assert_eq!([on.fills[0].get(), on.fills[1].get(), on.fills[2].get(), on.fills[3].get(), on.fills[4].get()], [1, 10, 5, 1, 1]);
        // (Not added to the frame's counts: another test may read them.)
        std::mem::forget(on);
    }
}
