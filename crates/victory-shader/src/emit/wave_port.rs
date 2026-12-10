//! Round 22 translator switches (all in the shader cache's key):
//! - `VICTORY_MBCNT_WAVE32` (on unless `0`): a console wave32 program's own lane number
//!   (`v_mbcnt` of an all-ones mask) kept in 0..31 on a host whose waves may be 64 lanes.
//!   From ReTerryDavis/ReVIctory 2fa8ca4 (SovietBearz0r), from larp #2257 92a4c6b (popgirl993).
//! - `VICTORY_CS_PREFER32` (off unless `1`): console wave64 compute whose cross-lane code
//!   stays in 32-lane halves, with no LDS or a group of at most 32, runs in host waves of 32
//!   on a 64-lane host too (as it does on NVIDIA). From redoskance/victory-linux-gentoo
//!   3e59e60 (redoskance).
//! - `VICTORY_TWIN_BIAS_CLAMP` (off unless `1`): an access through a raw twin with a bias is
//!   `min(offset, 2^31) + bias`, so a "negative" offset (`x - 4` at `x = 0`) stays out of the
//!   view instead of wrapping onto the bytes before it. From TrustNo1/Darner c559a49
//!   (trustno1-coder), its edge rule only.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

thread_local! {
    /// A test's choice for each switch (`[mbcnt, prefer32, clamp]`), for its thread only.
    pub(crate) static TEST_WAVE_PORT: std::cell::Cell<[Option<bool>; 3]> = const { std::cell::Cell::new([None; 3]) };
}

fn switch(i: usize, name: &str, default: bool, cell: &std::sync::OnceLock<bool>) -> bool {
    if let Some(on) = TEST_WAVE_PORT.get()[i] {
        return on;
    }
    *cell.get_or_init(|| match std::env::var(name) {
        Ok(v) if v.trim() == "0" => false,
        Ok(v) if v.trim() == "1" => true,
        _ => default,
    })
}

/// `VICTORY_MBCNT_WAVE32` (see the module).
pub fn mbcnt_wave32() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    switch(0, "VICTORY_MBCNT_WAVE32", true, &ON)
}

/// `VICTORY_CS_PREFER32` (see the module).
pub fn cs_prefer32() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    switch(1, "VICTORY_CS_PREFER32", false, &ON)
}

/// `VICTORY_TWIN_BIAS_CLAMP` (see the module).
pub fn twin_bias_clamp() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    switch(2, "VICTORY_TWIN_BIAS_CLAMP", false, &ON)
}

/// The byte a clamped twin offset at or past it reads from: past every host buffer view
/// (at most 2^27 dwords), with room for the bias and a load's dwords, so the sum never wraps.
pub(super) const TWIN_FAR: u32 = 1 << 31;

static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Adds one to [`wave_port_counts`]`[i]`.
pub(super) fn note(i: usize) {
    COUNTS[i].fetch_add(1, Relaxed);
}

/// In the programs translated so far (translations served from the cache are not counted):
/// `v_mbcnt` lane numbers masked to the console wave32, compute programs moved to waves of
/// 32 by `VICTORY_CS_PREFER32`, accesses through biased raw twins clamped.
pub fn wave_port_counts() -> [u64; 3] {
    COUNTS.each_ref().map(|n| n.load(Relaxed))
}
