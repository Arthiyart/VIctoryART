//! Whether the title has entered its 3D world: set once a second of frames
//! averages 200 draws or more each, which startup screens (the intro
//! video, title cards, loading screens) never reach. It stays set.
//!
//! From eikkapine/victory-amd 803a301c47 (`world_entered`, GPL-3.0), where
//! the frame-rate line at each present sets it. Here a thread of ours
//! samples the draw and frame counters instead (`watch`), started only by
//! the switches that need it (`VICTORY_SKIP_INTRO=1`); the frames counted
//! are the title's frame waits that ended, not its presents.

use std::sync::Once;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Draws a frame, on average over a window, that mean the 3D world.
const WORLD_DRAWS: u64 = 200;
/// The window the average is taken over.
const WINDOW: Duration = Duration::from_secs(1);

static ENTERED: AtomicBool = AtomicBool::new(false);

/// Whether the title has entered 3D world rendering (a second of frames of
/// [`WORLD_DRAWS`] draws or more each, on average). False until [`watch`]
/// has started and seen it.
pub fn world_entered() -> bool {
    ENTERED.load(Ordering::Acquire)
}

/// Whether `frames` frames that ran `draws` draws are of the world.
fn of_world(frames: u64, draws: u64) -> bool {
    frames > 0 && draws >= WORLD_DRAWS.saturating_mul(frames)
}

/// Starts the thread that sets [`world_entered`] (once; later calls do
/// nothing). It ends when the world is entered.
pub fn watch() {
    static STARTED: Once = Once::new();
    STARTED.call_once(|| {
        let spawned = std::thread::Builder::new()
            .name("victory-world-watch".into())
            .spawn(|| {
                let mut since = (Instant::now(), victory_gpu::frames_begun(), victory_gpu::draws_run());
                loop {
                    std::thread::sleep(Duration::from_millis(250));
                    let now = Instant::now();
                    if now.duration_since(since.0) < WINDOW {
                        continue;
                    }
                    let (frames, draws) = (victory_gpu::frames_begun(), victory_gpu::draws_run());
                    let (df, dd) = (frames.saturating_sub(since.1), draws.saturating_sub(since.2));
                    if of_world(df, dd) {
                        ENTERED.store(true, Ordering::Release);
                        tracing::info!(
                            frame = frames,
                            draws_per_frame = dd / df.max(1),
                            "world entered: the title draws its 3D world (startup screens are over)"
                        );
                        return;
                    }
                    since = (now, frames, draws);
                }
            });
        if let Err(e) = spawned {
            tracing::warn!("world watch not started ({e}): the world is never seen entered");
        }
    });
}

#[cfg(test)]
mod tests {
    use super::of_world;

    #[test]
    fn the_world_is_two_hundred_draws_a_frame() {
        assert!(!of_world(0, 10_000), "no frames, no decision");
        assert!(!of_world(60, 60 * 199));
        assert!(of_world(60, 60 * 200));
        assert!(of_world(30, 30 * 3_000));
        assert!(!of_world(60, 120), "a video: two draws a frame");
    }
}
