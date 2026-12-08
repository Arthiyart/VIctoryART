//! A sampler record found in a slot of a heap of views
//! (`VICTORY_SAMPLER_IN_VIEWS`, on by default).
//!
//! The title's heaps of views are CBV/SRV/UAV heaps; a sampler record in one
//! of their slots (the title wrote a sampler there, or a slot of its heap
//! still holds the bytes of one) was made by `make` like any other view:
//! `CreateSampler` into a slot of a CBV/SRV/UAV heap. D3D12 allows
//! `CreateSampler` only in a sampler heap. On the AMD driver (RX 9070 XT,
//! read from a crash dump upstream) a slot of a heap the card does not see
//! is an entry that begins with the address of the descriptor's bytes, and
//! the sampler's state is written over it; the `CopyDescriptorsSimple` that
//! takes the slot to the heap the card sees follows that state as an
//! address and faults in amdxc64.dll: 17 of 48 crashes in one machine's
//! log upstream.
//!
//! Exact: no shader reads a sampler through a heap of views (samplers come
//! only from sampler heaps), so the slot reads nothing either way. Here the
//! slot gets a null view instead, as `null_for` gives a view of no known
//! kind, and stays made from that record (what was made before: a slot
//! that keeps nothing), so it is not made again at each ask.
//! `VICTORY_SAMPLER_IN_VIEWS=0`: `CreateSampler` there, as before.
//!
//! From ReTerryDavis/ReVIctory c8e29fa7 (staticman256), as ported by
//! SandBar-developer/VIctory-SandBar af455ee6d6 and Paliton/Darner e692eee4
//! (Leccks).
//!
//! Its line, the first 16 times and then at each doubling: "sampler record
//! in a slot of a heap of views: a null view there, not a sampler
//! (VICTORY_SAMPLER_IN_VIEWS)".

use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::D3D12_CPU_DESCRIPTOR_HANDLE;

use super::{Kept, View, null_view, take_twin_bias};

/// Sampler records found in slots of heaps of views, since the start.
static FOUND: AtomicU64 = AtomicU64::new(0);

/// Whether a sampler record in a heap of views gets a null view (on unless
/// `VICTORY_SAMPLER_IN_VIEWS=0`).
fn on() -> bool {
    crate::toggled!("VICTORY_SAMPLER_IN_VIEWS")
}

/// Whether `view` is a sampler record.
fn is_sampler(view: &View) -> bool {
    matches!(view, View::Sampler(_) | View::ConsoleSampler(_))
}

/// Whether the `n`th find (from 1) is logged: the first 16, then each
/// doubling.
fn logged(n: u64) -> bool {
    n <= 16 || n.is_power_of_two()
}

/// What `make` gives for `view` at `at`, a slot of a heap of samplers if
/// `sampler_heap`, else of views: in a heap of views, a sampler record gets
/// a null view, and the slot keeps nothing (`Some(None)`, as a sampler made
/// keeps nothing); anything else is `make`'s.
pub(super) fn or_make(
    view: &View,
    sampler_heap: bool,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    make: impl FnOnce() -> Option<Kept>,
) -> Option<Kept> {
    if !sampler_heap && left_out(view, at) {
        return Some(None);
    }
    make()
}

/// For `view` at `at`, a slot of a heap of views: whether it is a sampler
/// record left out ([`or_make`]), with a null view written at `at`.
pub(super) fn left_out(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> bool {
    if !is_sampler(view) || !on() {
        return false;
    }
    // (As `make` would: a twin's bias left by no view made here.)
    let _ = take_twin_bias();
    null_view(at);
    let n = FOUND.fetch_add(1, Ordering::Relaxed) + 1;
    if logged(n) {
        tracing::warn!(
            found = n,
            console = matches!(view, View::ConsoleSampler(_)),
            "sampler record in a slot of a heap of views: a null view there, not a sampler (VICTORY_SAMPLER_IN_VIEWS)"
        );
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_sixteen_then_each_doubling_are_logged() {
        let logged: Vec<u64> = (1..=300).filter(|&n| logged(n)).collect();
        let mut want: Vec<u64> = (1..=16).collect();
        want.extend([32, 64, 128, 256]);
        assert_eq!(logged, want);
    }

    #[test]
    fn only_sampler_records_in_heaps_of_views_are_left_out() {
        let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0 };
        let made = || Some(None);
        // A sampler heap: made as before.
        let mut called = false;
        let _ = or_make(&View::Sampler([0; 13]), true, at, || {
            called = true;
            made()
        });
        assert!(called, "a sampler in a sampler heap is made");
        // A view in a heap of views: made.
        let mut called = false;
        let _ = or_make(&View::Constant(0x1000, 256), false, at, || {
            called = true;
            made()
        });
        assert!(called, "a view in a heap of views is made");
    }

    /// On the real device: a sampler record in a heap of views is not made,
    /// the slot gets a null view, and the device lives.
    #[test]
    fn a_sampler_record_in_a_heap_of_views_gets_a_null_view() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU
        };
        let Some(heap) = super::super::HostHeap::new(false, 4) else {
            return;
        };
        if !on() {
            return;
        }
        let before = FOUND.load(Ordering::Relaxed);
        for view in [View::Sampler([0; 13]), View::ConsoleSampler([0; 27])] {
            let made = or_make(&view, false, heap.cpu(0), || panic!("a sampler was made in a heap of views"));
            assert!(matches!(made, Some(None)), "made, keeping nothing");
        }
        assert!(FOUND.load(Ordering::Relaxed) >= before + 2);
        // SAFETY: a plain device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }
}
