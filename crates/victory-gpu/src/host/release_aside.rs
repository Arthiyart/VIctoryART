//! What the sweep lets go of at once, released on a thread of its own
//! (`VICTORY_SWEEP_RELEASE_ASIDE=1`; off by default).
//!
//! From SandBar-developer/VIctory-SandBar f4760bab5b (SandBar-developer,
//! `VICTORY_TRIM_RELEASE_ASIDE`): its trims under pressure took 44 ms on the
//! submitting thread once a second (a 148 ms frame), the releases of D3D12
//! objects and memory most of it; aside, at most 2.4 ms stayed there.
//!
//! Here most of what the sweep lets go of goes through `retire`, which with
//! the bury lag (16 submissions on a host of 16 GB) never drops at once. What
//! it drops at once is handed here instead: the spare scratch chunks over
//! the floor (each a buffer of the card's or upload memory), texture staging
//! buffers no list holds, spare read-back buffers, idle snapshot buffers
//! (plain memory given back to the system). A sweep took 6-9 ms of the
//! line's thread in runs t88-check, t89-base-1 and t89-base-2 (the
//! `VICTORY_SWEEP_RIDE` line: "the sweeps' own work" over "sweeps").
//!
//! Why it is exact. What is handed here is in no pool, no table and no list
//! any more: nothing can name it again, so when it is released changes
//! nothing but when its memory comes back (its counts went down when it was
//! taken out, as before). Its drops are those that run on any thread already
//! (a list's staging, chunks and buffers are let go by whichever thread
//! lands or buries them). Only from the sweep, and not while commit is
//! critical (`crate::residency::critical_commit`): then what is let go is
//! wanted back at once, and it is dropped in place as before.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// Whether it is asked for (`VICTORY_SWEEP_RELEASE_ASIDE=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_SWEEP_RELEASE_ASIDE"))
}

thread_local! {
    /// This thread is in the sweep ([`Sweeping`]).
    static SWEEPING: Cell<bool> = const { Cell::new(false) };
}

/// While alive, what [`release`] is given on this thread goes aside.
pub(crate) struct Sweeping(bool);

impl Sweeping {
    pub(crate) fn begin() -> Self {
        let was = SWEEPING.with(|s| s.replace(on()));
        Self(was)
    }
}

impl Drop for Sweeping {
    fn drop(&mut self) {
        SWEEPING.with(|s| s.set(self.0));
    }
}

/// Something handed aside, dropped once there.
struct Gone(#[allow(dead_code)] Box<dyn std::any::Any>);
// SAFETY: what is handed aside is D3D12 objects (free-threaded), plain
// memory and the reference-counted wrappers holding them, dropped once, as
// `super::Retired` is.
unsafe impl Send for Gone {}

/// Since the last frame-rate line: things handed aside, and µs the thread
/// aside took to release them.
static STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn sender() -> Option<&'static Mutex<std::sync::mpsc::Sender<Gone>>> {
    static SEND: OnceLock<Option<Mutex<std::sync::mpsc::Sender<Gone>>>> = OnceLock::new();
    SEND.get_or_init(|| {
        let (send, take) = std::sync::mpsc::channel::<Gone>();
        std::thread::Builder::new()
            .name("victory-sweep-release".into())
            .spawn(move || {
                while let Ok(gone) = take.recv() {
                    let _span = crate::timeline::span("sweep: released aside");
                    let started = std::time::Instant::now();
                    drop(gone);
                    STATS[1].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
                }
            })
            .ok()
            .map(|_| Mutex::new(send))
    })
    .as_ref()
}

/// Whether what this thread lets go of now goes aside: it is in the sweep,
/// the switch is on and commit is neither critical nor pressed (then what is let go is wanted back at once).
pub(crate) fn active() -> bool {
    SWEEPING.with(Cell::get) && !crate::residency::critical_commit() && !crate::commit::pressed()
}

/// Lets go of `gone`: aside if [`active`], else here, now.
pub(crate) fn release<T: 'static>(gone: T) {
    if !active() {
        drop(gone);
        return;
    }
    let Some(send) = sender() else {
        drop(gone);
        return;
    };
    STATS[0].fetch_add(1, Relaxed);
    if let Err(e) = send.lock().unwrap_or_else(|e| e.into_inner()).send(Gone(Box::new(gone))) {
        drop(e.0);
    }
}

/// The frame-rate line.
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let [handed, us] = [0, 1].map(|i| STATS[i].swap(0, Relaxed) as f64 / frames);
    tracing::info!(
        "what sweeps let go of at once, per frame (VICTORY_SWEEP_RELEASE_ASIDE): {handed:.2} lots released aside, {:.2} ms there (not on the line's thread)",
        us / 1e3
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn outside_the_sweep_it_is_released_at_once() {
        let held = Arc::new(());
        release(held.clone());
        assert_eq!(Arc::strong_count(&held), 1);
    }

    #[test]
    fn the_sweep_flag_is_put_back() {
        assert!(!SWEEPING.with(Cell::get));
        {
            let _s = Sweeping::begin();
            assert_eq!(SWEEPING.with(Cell::get), on());
        }
        assert!(!SWEEPING.with(Cell::get));
    }
}
