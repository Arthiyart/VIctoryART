//! The sweep's work (`super::sweep`), and its steps one at a time
//! (`VICTORY_SWEEP_STAGGER`; off by default).
//!
//! From lobomfz/VIctory-xmem 13c3b8e870 and c1a9cefc06 (Oliwier Kulczycki,
//! the sweep's steps a fifth of a second apart, and `gather_lap`; no switch
//! upstream).
//!
//! Why. Once a second, before a submission starts, the line's thread lets go
//! of what nothing names any more: every step at once. Run t95-base-2
//! ("sweeps, per frame" line): ~1 sweep a second, mostly 2 ms, up to ~12 ms
//! (0.41 ms a frame at 0.033 sweeps a frame), all on one frame: a 1 Hz hitch
//! (6.2-8.9 ms measured in round 19). Upstream measured 25-47 ms at once in
//! a busy scene, `crate::resource::let_go_idle` alone 32 ms on average when
//! the card is short.
//!
//! With `VICTORY_SWEEP_STAGGER=1` each of the [`STEPS`] steps still runs
//! about once a second, but at most one per call and at least
//! `1000 / STEPS` ms (200) after the step before, so a frame waits for one
//! step at most. Where a sweep is made on purpose, after a settle of the
//! flights in the air for it (`VICTORY_SWEEP_RIDE`) or beside young flights
//! (`VICTORY_SWEEP_IN_AIR`), every step due runs at once, as before: that
//! moment is rare and dear. So do they with commit critical
//! ([`crate::residency::critical_commit`]): memory first. The texture look
//! for the card's room is spread over looks too (`crate::resource`'s lap,
//! `VICTORY_SWEEP_STAGGER=1`; `=steps`: the steps alone): while a lap is
//! open, the step comes back every other turn.
//!
//! Why it is exact. Each step is the same code as before, in the same order
//! within a step, at a moment the sweep already ran at (before a submission
//! starts, on the line's thread, with nothing of it in the air or beside
//! flights that may run as `super::sweep_air` explains). What changes is
//! only when each lets go: up to a few hundred ms later, or earlier.
//! The steps read the residency sample the first step takes at most a
//! second old, as they did between two sweeps.
//!
//! A step of 5 ms or more gets a line ("a long sweep step", at most 1,000),
//! switch or not; with the switch, a line per frame-rate line counts steps.

use super::*;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};

/// `VICTORY_SWEEP_STAGGER`: 0 off; 1 steps one at a time and the texture
/// look for room over laps; 2 (`steps`) the steps alone.
fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_SWEEP_STAGGER").ok().as_deref().map(str::trim) {
        Some("steps") => 2,
        Some(v) if !v.is_empty() && v != "0" => 1,
        _ => 0,
    })
}

/// Whether the texture look for the card's room goes over laps
/// (`crate::resource::let_go_idle`).
pub(crate) fn lap_on() -> bool {
    mode() == 1
}

pub(super) const STEPS: usize = 5;
const NAMES: [&str; STEPS] = [
    "memory figures, spares and the pools' room",
    "the pipeline library",
    "host copies of title buffers and windows",
    "host textures and their staging",
    "host copies of textures the title fills",
];

/// Step `i` of the sweep, at `now` (ms). Steps 0 to 4 in order are the
/// sweep as it was.
fn step(i: usize, now: u64) {
    match i {
        0 => {
            #[cfg(feature = "diagnostics")]
            crate::book::check();
            crate::residency::refresh();
            // From trustno1-coder/VIctory-NVIDIA 1b4b6cd4e
            if crate::residency::pressured() && idle_reclaim() {
                crate::list::trim_idle(now);
            }
            if crate::residency::pressured() && crate::residency::trims() {
                // A hot floor stays unless commit is critical (From
                // trustno1-coder/VIctory-NVIDIA 158d3177a, `VICTORY_SPARE_FLOOR`).
                trim_spare_chunks_to(spare_trim_to(spare_floor(), crate::residency::critical_commit()));
            }
            // Commit or the memory shared with the card critical: what waited past
            // the critical lag goes now, not at the next submission's end.
            // From vix0e0e/VIctory-LITE bd392f0fa
            if critical_bury_lag().is_some() && crate::residency::critical_commit() {
                bury(FINISHED.load(Ordering::Acquire));
            }
            // Under the commit floor (`crate::commit`, From ReTerryDavis/ReVIctory
            // 3a4aeb18e): the spare things this module keeps go too. (Windows,
            // staging buffers and host textures go by their sweeps below with
            // shorter idle times; the empty blocks by `crate::pool::room`.)
            crate::commit::sample();
            crate::commit::valve(|| {
                trim_spare_chunks();
                trim_batch_buffers();
                trim_preludes();
            });
            // From bymsec/victory-rx580 4ff8206, from ITzNomadic/VIctory ce8f46eb (GPL-3)
            crate::texback::trim_spare();
            // From ReTerryDavis/ReVIctory 30f351de5 (`VICTORY_VRAM_RESERVE`).
            if let Some(h) = host() {
                h.reserve_video_memory();
            }
            crate::pool::room(host().and_then(|h| h.video_memory()));
        }
        1 => crate::pipeline::trim_library(),
        2 => {
            crate::shadow::let_go_idle();
            crate::shadow::unpin_idle(); // `VICTORY_UNPIN_IDLE`, off by default
            // Idle copies of title buffers (`VICTORY_COPY_IDLE_S`, off by default).
            crate::shadow::let_go_unused_copies();
            // From vix0e0e/VIctory-LITE be4eeeb88
            crate::shadow::trim_snapshot_pool(false);
            crate::shadow::trim_exact_idle();
        }
        3 => {
            crate::texture::let_go_idle();
            // From ReTerryDavis/ReVIctory a64e9586c (`VICTORY_TRIM_IDLE`).
            crate::texture::trim_through();
        }
        _ => {
            crate::resource::let_go_idle();
            trim_unneeded();
            // With `VICTORY_ALLOCATOR_TRIM`, every ten seconds: the preludes no list
            // holds (each an allocator) and the spare batch buffers past 64 go. Not
            // under pressure alone, as upstream: on a 16 GB PC that is every second,
            // and the prelude pool would be made anew each time.
            // From RAZDA4A-XEN 6e21898cd
            if allocator_trim().is_some() {
                static LAST_POOL_TRIM: AtomicU64 = AtomicU64::new(0);
                let last = LAST_POOL_TRIM.load(Relaxed);
                if now.saturating_sub(last) >= 10_000
                    && LAST_POOL_TRIM.compare_exchange(last, now, Relaxed, Relaxed).is_ok()
                {
                    trim_preludes();
                    trim_batch_buffers_to(64);
                }
            }
        }
    }
}

/// Since the last frame-rate line: steps run, of them turns of the texture
/// lap, µs of steps, the longest step's µs.
static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Runs step `i` (or, `lap`, the texture look alone), timed.
fn timed(i: usize, now: u64, lap: bool) {
    let began = std::time::Instant::now();
    if lap {
        crate::resource::let_go_idle();
    } else {
        step(i, now);
    }
    let us = began.elapsed().as_micros() as u64;
    STATS[0].fetch_add(1, Relaxed);
    STATS[1].fetch_add(u64::from(lap), Relaxed);
    STATS[2].fetch_add(us, Relaxed);
    STATS[3].fetch_max(us, Relaxed);
    static TOLD: AtomicU64 = AtomicU64::new(0);
    if us >= 5_000 && TOLD.fetch_add(1, Relaxed) < 1000 {
        tracing::info!(step = NAMES[i], lap, ms = us as f64 / 1e3, "a long sweep step");
    }
}

/// What a call at `now` runs, by the staggered rule: `last` each step's last
/// run, `next` the step whose turn it is, `step_at` when the last step ran,
/// `lap` a texture lap open and its turn (every other). `Some(Err(()))`: a
/// turn of the lap; `Some(Ok(i))`: step `i`.
fn pick(now: u64, last: &[u64; STEPS], next: usize, step_at: u64, lap: bool) -> Option<Result<usize, ()>> {
    let spaced = 1000 / STEPS as u64;
    if now < step_at + spaced {
        return None;
    }
    if lap {
        return Some(Err(()));
    }
    let i = next % STEPS;
    (now >= last[i] + 1000).then_some(Ok(i))
}

/// The steps due at `now` when all due run at once.
fn due(now: u64, last: &[u64; STEPS]) -> impl Iterator<Item = usize> + '_ {
    (0..STEPS).filter(move |&i| now >= last[i] + 1000)
}

/// The sweep: `all` where it was made on purpose (after a settle for it, or
/// beside young flights). Whether it let anything run.
pub(super) fn sweep(all: bool) -> bool {
    // The in-place probe and census, if asked for (`VICTORY_INPLACE_PROBE`).
    crate::inplace::tick();
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_SWEEP").is_none_or(|v| v != "0")) {
        return false;
    }
    let now = now_ms();
    if mode() == 0 {
        static LAST: AtomicU64 = AtomicU64::new(0);
        let last = LAST.load(Relaxed);
        if now < last + 1000 || LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
            return false;
        }
        let _aside = release_aside::Sweeping::begin();
        for i in 0..STEPS {
            timed(i, now, false);
        }
        return true;
    }
    static LAST: [AtomicU64; STEPS] = [const { AtomicU64::new(0) }; STEPS];
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    static STEP_AT: AtomicU64 = AtomicU64::new(0);
    static LAP_TURN: AtomicBool = AtomicBool::new(false);
    let last: [u64; STEPS] = std::array::from_fn(|i| LAST[i].load(Relaxed));
    if all || crate::residency::critical_commit() {
        let due: Vec<usize> = due(now, &last).collect();
        if due.is_empty() {
            return false;
        }
        let _aside = release_aside::Sweeping::begin();
        for i in due {
            LAST[i].store(now, Relaxed);
            timed(i, now, false);
        }
        STEP_AT.store(now, Relaxed);
        return true;
    }
    // A texture lap open: its turn every other call that may run a step.
    let lap_open = lap_on() && crate::resource::lap_open();
    let step_at = STEP_AT.load(Relaxed);
    let lap = lap_open && now >= step_at + 1000 / STEPS as u64 && !LAP_TURN.fetch_xor(true, Relaxed);
    let Some(picked) = pick(now, &last, NEXT.load(Relaxed), step_at, lap) else {
        return false;
    };
    let _aside = release_aside::Sweeping::begin();
    STEP_AT.store(now, Relaxed);
    match picked {
        Err(()) => timed(STEPS - 1, now, true),
        Ok(i) => {
            LAST[i].store(now, Relaxed);
            NEXT.store(i + 1, Relaxed);
            timed(i, now, false);
        }
    }
    true
}

/// The frame-rate line, with the switch on.
pub(super) fn line(frames: f64) {
    let [steps, laps, us, most] = [0, 1, 2, 3].map(|i| STATS[i].swap(0, Relaxed));
    if mode() == 0 {
        return;
    }
    let (looks, done, found) = crate::resource::lap_stats();
    tracing::info!(
        "sweep steps per frame (VICTORY_SWEEP_STAGGER={}): {:.3} steps ({:.3} of them turns of the texture lap), {:.3} ms, the longest {:.2} ms; \
         texture laps: {looks} looks, {done} done, {found} found to look at again",
        mode(),
        steps as f64 / frames,
        laps as f64 / frames,
        us as f64 / 1e3 / frames,
        most as f64 / 1e3,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_step_a_fifth_of_a_second_apart_each_once_a_second() {
        let mut last = [0u64; STEPS];
        let (mut next, mut step_at) = (0usize, 0u64);
        let mut ran = Vec::new();
        // A call every 33 ms for 3 s, from 1 s on.
        let mut now = 1000;
        while now < 4000 {
            if let Some(Ok(i)) = pick(now, &last, next, step_at, false) {
                assert!(ran.last().is_none_or(|&(_, at)| now >= at + 200));
                last[i] = now;
                next = i + 1;
                step_at = now;
                ran.push((i, now));
            }
            now += 33;
        }
        // Every step ran, in turn, each about once a second.
        for i in 0..STEPS {
            let at: Vec<u64> = ran.iter().filter(|r| r.0 == i).map(|r| r.1).collect();
            assert!(at.len() >= 2, "step {i}: {at:?}");
            assert!(at.windows(2).all(|w| (1000..1300).contains(&(w[1] - w[0]))), "step {i}: {at:?}");
        }
        assert!(ran.windows(2).all(|w| w[1].0 == (w[0].0 + 1) % STEPS));
    }

    #[test]
    fn a_lap_turn_waits_its_spacing_and_all_due_run_together() {
        let last = [0u64; STEPS];
        assert_eq!(pick(1100, &last, 0, 1000, true), None);
        assert_eq!(pick(1200, &last, 0, 1000, true), Some(Err(())));
        assert_eq!(pick(1200, &last, 0, 1000, false), Some(Ok(0)));
        let last = [1500, 0, 900, 0, 2000];
        assert_eq!(due(2000, &last).collect::<Vec<_>>(), vec![1, 2, 3]);
        // A step not due is not run out of turn.
        assert_eq!(pick(2000, &last, 4, 0, false), None);
    }
}
