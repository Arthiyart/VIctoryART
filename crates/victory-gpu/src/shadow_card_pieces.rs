//! `VICTORY_CARD_PIECES=1` (off unless asked for): the card side of a title
//! buffer's copy (`card_room_for`) is a piece of a block of ours in the
//! card's memory (`crate::pool::small`'s card buffers, up to 4 MiB) instead
//! of a committed buffer of its own.
//!
//! A committed buffer is an allocation of the graphics kernel's, made on the
//! thread that records the draw that first reads the copy: 2-8 ms each on
//! Vilocity's RTX 5080, and copies come by the ten or twenty when objects
//! stream in (a burst of slow frames). A piece is one placement in a block
//! already made and resident.
//!
//! A committed buffer starts as zeros, so a copy's card side holds zeros
//! wherever nothing was sent up, past the title buffer's end to its 64 KiB
//! end too (a constant view reaches 256 bytes past it). A piece of a new
//! block is zeros as well; a piece used before holds what the last buffer
//! left there, so its first send up covers the whole piece out of the CPU
//! side, which holds zeros where nothing was put ([`joined`]). A piece comes
//! back only once the submissions that may read it have run.
//!
//! From Voidopcode/Vilocity abfc5f3 (copies cut from heaps of ours) and
//! e9769b2 (zeros past the object, shadows flickered without), Voidopcode.
//! Their list's indirect budget part was turned back in e9769b2 and is not
//! taken.

use std::collections::HashSet;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::core::Interface;

use super::Shadow;

/// The switch, read once.
fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_CARD_PIECES"))
}

/// Since the last line: card sides that were pieces, of them pieces used
/// before, their bytes; committed card sides made and their microseconds,
/// the slowest; with the switch, card sides that found no piece.
const PIECES: usize = 0;
const AGAIN: usize = 1;
const PIECE_BYTES: usize = 2;
const COMMITTED: usize = 3;
const COMMITTED_US: usize = 4;
const COMMITTED_MOST_US: usize = 5;
const NO_PIECE: usize = 6;
static STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Card sides placed on a piece used before, by buffer, until their copy
/// joins the card copies ([`joined`]).
static AGAIN_SIDES: Mutex<Option<HashSet<usize>>> = Mutex::new(None);

/// A card side of `size` bytes: a piece with the switch if one can be
/// placed, else a committed buffer (timed).
pub(super) fn card_side(host: &crate::host::Host, size: u64) -> Option<ID3D12Resource> {
    if on() {
        if let Some((buffer, again)) = crate::pool::small::card_buffer(&host.device, size) {
            STATS[PIECES].fetch_add(1, Relaxed);
            STATS[PIECE_BYTES].fetch_add(size, Relaxed);
            if again {
                STATS[AGAIN].fetch_add(1, Relaxed);
                let mut sides = AGAIN_SIDES.lock().unwrap_or_else(|e| e.into_inner());
                let sides = sides.get_or_insert_with(HashSet::new);
                // (A side whose copy never joined, let go: its name may come
                // back on another buffer, which then sends all its bytes once.)
                if sides.len() > 4096 {
                    sides.clear();
                }
                sides.insert(buffer.as_raw() as usize);
            }
            return Some(buffer);
        }
        STATS[NO_PIECE].fetch_add(1, Relaxed);
    }
    let began = std::time::Instant::now();
    let buffer = host.uav_buffer(size);
    let us = began.elapsed().as_micros() as u64;
    if buffer.is_some() {
        STATS[COMMITTED].fetch_add(1, Relaxed);
        STATS[COMMITTED_US].fetch_add(us, Relaxed);
        STATS[COMMITTED_MOST_US].fetch_max(us, Relaxed);
    }
    buffer
}

/// A copy joins the card copies: if its card side is a piece used before,
/// the whole side goes up with the next send (zeros where the CPU side holds
/// nothing of the title's), as a committed buffer would hold.
pub(super) fn joined(shadow: &Shadow) {
    if !on() {
        return;
    }
    let Some(card) = &shadow.card else {
        return;
    };
    let raw = shadow.buffer.as_raw() as usize;
    let again = AGAIN_SIDES.lock().unwrap_or_else(|e| e.into_inner()).as_mut().is_some_and(|s| s.remove(&raw));
    if again {
        shadow.card_changed(0, card.size as usize);
    }
}

/// With the frame-rate line, once a minute: per minute since the last one.
pub(crate) fn line(_frames: f64) {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let minutes = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let now = std::time::Instant::now();
        let minutes = last.map_or(0.0, |t| now.duration_since(t).as_secs_f64() / 60.0);
        if last.is_none() || minutes >= 1.0 {
            *last = Some(now);
        }
        minutes
    };
    if minutes < 1.0 {
        return;
    }
    let n = STATS.each_ref().map(|s| s.swap(0, Relaxed));
    if n[PIECES] + n[COMMITTED] + n[NO_PIECE] == 0 && !on() {
        return;
    }
    let [blocks, held] = crate::pool::small::card_memory();
    let per = |x: u64| x as f64 / minutes;
    tracing::info!(
        "card sides of buffer copies, per minute (VICTORY_CARD_PIECES {}): {:.1} committed made, {:.2} ms each, slowest {:.2} ms; \
         {:.1} pieces of our blocks ({:.1} of them used before, sent up whole), {:.0} KB; {:.1} found no piece; blocks {} MB, \
         {} MB of them held",
        if on() { "on" } else { "off" },
        per(n[COMMITTED]),
        n[COMMITTED_US] as f64 / n[COMMITTED].max(1) as f64 / 1e3,
        n[COMMITTED_MOST_US] as f64 / 1e3,
        per(n[PIECES]),
        per(n[AGAIN]),
        per(n[PIECE_BYTES]) / 1024.0,
        per(n[NO_PIECE]),
        blocks >> 20,
        held >> 20,
    );
}
