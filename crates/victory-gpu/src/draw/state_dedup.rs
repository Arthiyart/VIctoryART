//! `VICTORY_STATE_DEDUP=1` (off by default; A/B-able with
//! `VICTORY_AB=<s>,VICTORY_STATE_DEDUP`): the title's fixed-function state
//! calls (topology, viewports, scissors, blend factor, stencil reference,
//! depth bounds) that set what the host list already has are not passed to
//! D3D12. `State` keeps what it set for its replay anyway; the replay (a new
//! host list, or one whose state work of ours replaced) always sets all of
//! it again. Floats are compared bit for bit (`-0.0` is not `0.0`, a NaN
//! equals the same NaN). The depth bounds then go through the list's
//! `ID3D12GraphicsCommandList1` kept once, not a `QueryInterface` per call.
//!
//! From gamingwithhomie/larp 54bf91a (Logan, #1557).

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

/// Whether it is on now.
pub(crate) fn on() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_STATE_DEDUP") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_STATE_DEDUP");
        if on {
            tracing::info!("fixed-function state calls that change nothing are skipped (VICTORY_STATE_DEDUP=1)");
        }
        on
    })
}

/// Calls skipped, calls looked at, since the last line (added from each
/// thread's own counts every [`BATCH`] calls).
static COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

const BATCH: u64 = 1024;

thread_local! {
    static OWN: Cell<[u64; 2]> = const { Cell::new([0; 2]) };
}

/// One call looked at, `skipped` or not (with the switch on).
pub(super) fn count(skipped: bool) {
    OWN.with(|own| {
        let [mut s, mut c] = own.get();
        s += u64::from(skipped);
        c += 1;
        if c >= BATCH {
            COUNTS[0].fetch_add(s, Relaxed);
            COUNTS[1].fetch_add(c, Relaxed);
            (s, c) = (0, 0);
        }
        own.set([s, c]);
    });
}

/// Calls skipped and looked at since the last call (the minute's line).
pub(crate) fn take() -> [u64; 2] {
    [COUNTS[0].swap(0, Relaxed), COUNTS[1].swap(0, Relaxed)]
}

pub(super) fn floats_eq<const N: usize>(a: &[f32; N], b: &[f32; N]) -> bool {
    a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Whether setting `new` changes nothing after `kept`: never for an empty
/// set (nor after one).
pub(super) fn viewports_same(kept: &[D3D12_VIEWPORT], new: &[D3D12_VIEWPORT]) -> bool {
    !new.is_empty()
        && kept.len() == new.len()
        && kept.iter().zip(new).all(|(x, y)| {
            floats_eq(
                &[x.TopLeftX, x.TopLeftY, x.Width, x.Height, x.MinDepth, x.MaxDepth],
                &[y.TopLeftX, y.TopLeftY, y.Width, y.Height, y.MinDepth, y.MaxDepth],
            )
        })
}

/// As [`viewports_same`], for scissor rectangles.
pub(super) fn rects_same(kept: &[RECT], new: &[RECT]) -> bool {
    !new.is_empty()
        && kept.len() == new.len()
        && kept
            .iter()
            .zip(new)
            .all(|(x, y)| (x.left, x.top, x.right, x.bottom) == (y.left, y.top, y.right, y.bottom))
}

/// Whether a blend factor `new` changes nothing after `kept` (`None`: the
/// default factor, set by a null pointer).
pub(super) fn blend_same(kept: Option<[f32; 4]>, new: Option<&[f32; 4]>) -> bool {
    match (kept, new) {
        (Some(k), Some(n)) => floats_eq(&k, n),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vp(x: f32, w: f32) -> D3D12_VIEWPORT {
        D3D12_VIEWPORT { TopLeftX: x, TopLeftY: 0.0, Width: w, Height: 1080.0, MinDepth: 0.0, MaxDepth: 1.0 }
    }

    /// After larp's `f32_array_eq_is_bitwise_exact` and
    /// `empty_viewport_and_scissor_updates_are_never_suppressed` (54bf91a).
    #[test]
    fn only_the_same_bits_are_the_same_state() {
        assert!(floats_eq(&[0.0, 1.0, 2.5], &[0.0, 1.0, 2.5]));
        assert!(!floats_eq(&[0.0], &[-0.0]));
        assert!(floats_eq(&[f32::NAN], &[f32::NAN]));
        assert!(viewports_same(&[vp(0.0, 1920.0)], &[vp(0.0, 1920.0)]));
        assert!(!viewports_same(&[vp(0.0, 1920.0)], &[vp(-0.0, 1920.0)]));
        assert!(!viewports_same(&[vp(0.0, 1920.0)], &[vp(0.0, 1920.0), vp(0.0, 1920.0)]));
        assert!(!viewports_same(&[], &[]));
        assert!(!viewports_same(&[], &[vp(0.0, 1.0)]));
        let r = RECT { left: 0, top: 0, right: 1920, bottom: 1080 };
        assert!(rects_same(&[r], &[r]));
        assert!(!rects_same(&[r], &[RECT { right: 1919, ..r }]));
        assert!(!rects_same(&[], &[]));
        assert!(blend_same(Some([1.0; 4]), Some(&[1.0; 4])));
        assert!(!blend_same(Some([1.0; 4]), None));
        assert!(!blend_same(None, Some(&[1.0; 4])));
        assert!(!blend_same(None, None));
    }
}
