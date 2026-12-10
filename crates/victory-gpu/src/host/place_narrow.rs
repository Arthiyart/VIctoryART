//! `VICTORY_PLACE_NARROW=1` (off unless asked for): the waits around a copy at
//! its place in a list ([`super::wait_narrow`]) are scoped to what a buffer
//! copy needs instead of "everything before, everything after".
//!
//! Before the copy: shader, copy, clear, index, indirect and ray-tracing
//! structure work ahead of it is done, and its unordered and copy writes are
//! seen, then copies go on. After it: the copy's writes are seen by the
//! shading, copies, clears, index and vertex reads, indirect arguments and
//! structure builds behind it. Between the two copies of a copy within one
//! buffer: copy to copy. Without enhanced barriers nothing changes (the
//! legacy aliasing and UAV pair).
//!
//! From redoskance/victory-linux-gentoo 3e59e60 (redoskance), which narrows
//! these barriers with its other barrier changes (global waits a frame 1,104
//! -> 4 there, RX 9070 XT). Theirs leaves clears, index and indirect reads
//! and structure builds out of the "before" scope; here those are kept in, as
//! a copy may overwrite what they read or wrote.

use super::*;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// A side of a global barrier: its sync and access.
pub(super) type Scope = (D3D12_BARRIER_SYNC, D3D12_BARRIER_ACCESS);

/// Everything, as [`super::wait_for_all`] waits.
pub(super) const ALL: Scope = (D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_COMMON);

/// The switch, read once.
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_PLACE_NARROW"))
}

/// Since the last frame-rate line: waits recorded around copies at their
/// place, of them narrowed, of them legacy (no enhanced barriers).
static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// A wait was recorded: `narrowed` with the switch, `legacy` without enhanced
/// barriers.
pub(super) fn counted(narrowed: bool, legacy: bool) {
    COUNTS[0].fetch_add(1, Relaxed);
    if narrowed {
        COUNTS[1].fetch_add(1, Relaxed);
    }
    if legacy {
        COUNTS[2].fetch_add(1, Relaxed);
    }
}

/// The work a copy may overwrite the inputs or outputs of.
fn earlier_work() -> D3D12_BARRIER_SYNC {
    D3D12_BARRIER_SYNC(
        D3D12_BARRIER_SYNC_ALL_SHADING.0
            | D3D12_BARRIER_SYNC_COPY.0
            | D3D12_BARRIER_SYNC_INDEX_INPUT.0
            | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0
            | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0
            | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0
            | D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO.0,
    )
}

/// The two sides of the wait before a copy at its place.
pub(super) fn before_copy() -> (Scope, Scope) {
    (
        (
            earlier_work(),
            D3D12_BARRIER_ACCESS(D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 | D3D12_BARRIER_ACCESS_COPY_DEST.0),
        ),
        (
            D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_ACCESS(D3D12_BARRIER_ACCESS_COPY_SOURCE.0 | D3D12_BARRIER_ACCESS_COPY_DEST.0),
        ),
    )
}

/// The two sides of the wait after a copy at its place.
pub(super) fn after_copy() -> (Scope, Scope) {
    (
        (D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST),
        (
            earlier_work(),
            D3D12_BARRIER_ACCESS(
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
                    | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
                    | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0
                    | D3D12_BARRIER_ACCESS_COPY_SOURCE.0
                    | D3D12_BARRIER_ACCESS_COPY_DEST.0
                    | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0
                    | D3D12_BARRIER_ACCESS_INDEX_BUFFER.0
                    | D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0,
            ),
        ),
    )
}

/// The two sides of the wait between the two copies of a copy within one
/// buffer (through bytes of its own).
pub(super) fn copy_to_copy() -> (Scope, Scope) {
    (
        (D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST),
        (
            D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_ACCESS(D3D12_BARRIER_ACCESS_COPY_SOURCE.0 | D3D12_BARRIER_ACCESS_COPY_DEST.0),
        ),
    )
}

/// For the frame-rate line, beside the copies-at-their-place line.
pub(super) fn log(frames: f64) {
    let n = COUNTS.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames.max(1.0));
    if n[0] == 0.0 && !on() {
        return;
    }
    tracing::info!(
        "waits around copies at their place, per frame (VICTORY_PLACE_NARROW {}): {:.1} waits, {:.1} of them scoped to copies, \
         {:.1} legacy (no enhanced barriers)",
        if on() { "on" } else { "off" },
        n[0],
        n[1],
        n[2],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every access on each side has a sync on that side that does it.
    #[test]
    fn narrow_scopes_keep_what_copies_touch() {
        let (b, a) = before_copy();
        assert_ne!(b.0.0 & D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0, 0);
        assert_ne!(b.0.0 & D3D12_BARRIER_SYNC_COPY.0, 0);
        assert_eq!(a.0, D3D12_BARRIER_SYNC_COPY);
        let (b, a) = after_copy();
        assert_eq!(b.1, D3D12_BARRIER_ACCESS_COPY_DEST);
        for s in [D3D12_BARRIER_SYNC_INDEX_INPUT, D3D12_BARRIER_SYNC_EXECUTE_INDIRECT, D3D12_BARRIER_SYNC_ALL_SHADING] {
            assert_ne!(a.0.0 & s.0, 0);
        }
        assert_ne!(a.1.0 & D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0, 0);
        let (b, a) = copy_to_copy();
        assert_eq!((b.0, a.0), (D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_COPY));
    }
}
