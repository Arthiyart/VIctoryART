//! A host list's D3D12 list, with barrier calls joined
//! (`VICTORY_JOIN_BARRIERS=1`; off by default; A/B-able with
//! `VICTORY_AB=<s>,VICTORY_JOIN_BARRIERS`).
//!
//! The state changes the host asks for (`crate::list::ensure_state`, the
//! aliasing before a texture's first upload) and the title's own barriers
//! wait here instead of going to the list at once; they go, in the order
//! they were asked for, in one call, at the next use of the list for
//! anything else. Every use goes through [`Rec`]'s `Deref`, so nothing is
//! recorded before a barrier asked for earlier. In a replay of capture
//! replay5 joining the calls that had no work between them saved 2.4 ms of
//! 79.5 (2,490 calls joined, 1,619 of them a texture's state change after
//! its upload followed by the next texture's aliasing).

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;

/// Whether barriers are held now (`VICTORY_JOIN_BARRIERS=1`, or its phase
/// of `VICTORY_AB`).
pub(crate) fn on() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_JOIN_BARRIERS") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_JOIN_BARRIERS").is_some_and(|v| v == "1"))
}

/// Barriers held. Their resources are borrowed: the list's states hold the
/// textures (`HostList::transition`), and the title's barriers name what
/// the title keeps alive until the list has run.
#[derive(Default)]
struct Held {
    barriers: Vec<D3D12_RESOURCE_BARRIER>,
    names: Names,
}

/// The resources the held calls already name. Small groups need no heap;
/// large ones are not scanned and decoded again for every call (it was a
/// scan of every held barrier per call). An index only: neither the
/// descriptions nor their order change. (From vix0e0e/VIctory-LITE
/// f2340228c.)
#[derive(Default)]
struct Names {
    small: [usize; 8],
    len: usize,
    large: std::collections::HashSet<usize, std::hash::BuildHasherDefault<super::AddressHash>>,
}

impl Names {
    fn contains(&self, name: usize) -> bool {
        if self.len > self.small.len() {
            self.large.contains(&name)
        } else {
            self.small[..self.len].contains(&name)
        }
    }

    fn insert(&mut self, name: usize) {
        if self.len > self.small.len() {
            self.large.insert(name);
        } else if !self.small[..self.len].contains(&name) {
            if self.len == self.small.len() {
                self.large.extend(self.small);
                self.large.insert(name);
            } else {
                self.small[self.len] = name;
            }
            self.len += 1;
        }
    }

    fn clear(&mut self) {
        if self.len > self.small.len() {
            self.large.clear();
        }
        self.len = 0;
    }
}

impl Held {
    fn clear(&mut self) {
        self.barriers.clear();
        self.names.clear();
    }
}

// SAFETY: borrowed interface pointers of free-threaded objects.
unsafe impl Send for Held {}

/// Since the last frame-rate line: barrier calls asked for while held, and
/// calls made of them.
pub(crate) static STATS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

pub(crate) struct Rec {
    list: ID3D12GraphicsCommandList,
    any: AtomicBool,
    held: Mutex<Held>,
    /// Whether anything but state was recorded since the list was opened
    /// (`VICTORY_SKIP_EMPTY_LISTS`, `super::skip_lists`): every use through
    /// `Deref` and every barrier sets it; the state setters, the close and
    /// the reset go through [`Rec::quiet`], which does not.
    work: AtomicBool,
    /// The list's `ID3D12GraphicsCommandList1`, asked for once
    /// ([`Rec::quiet1`], `VICTORY_STATE_DEDUP`).
    list1: std::sync::OnceLock<Option<ID3D12GraphicsCommandList1>>,
}

impl Rec {
    pub(crate) fn new(list: ID3D12GraphicsCommandList) -> Self {
        Self {
            list,
            any: AtomicBool::new(false),
            held: Mutex::new(Held::default()),
            work: AtomicBool::new(false),
            list1: std::sync::OnceLock::new(),
        }
    }

    /// As [`Rec::quiet`], through the list's `ID3D12GraphicsCommandList1`
    /// (kept from the first call). From gamingwithhomie/larp 54bf91a (Logan).
    pub(crate) fn quiet1(&self) -> Option<&ID3D12GraphicsCommandList1> {
        use windows::core::Interface;
        let list = self.quiet();
        self.list1.get_or_init(|| list.cast().ok()).as_ref()
    }

    /// Notes that something but state is recorded ([`Rec::worked`]).
    #[inline]
    fn work(&self) {
        if !self.work.load(Relaxed) {
            self.work.store(true, Relaxed);
        }
    }

    /// Whether anything but state was recorded since the list was opened
    /// (or [`Rec::opened`]): a list for which this is false holds state
    /// alone, which no other list inherits, so running it does nothing.
    pub(crate) fn worked(&self) -> bool {
        self.work.load(Relaxed)
    }

    /// The list was opened again (reset): nothing recorded in it yet.
    pub(crate) fn opened(&self) {
        self.work.store(false, Relaxed);
    }

    /// The list, for what records no work: state that no other list
    /// inherits (pipeline, root signature, targets, viewports, scissors,
    /// topology, blend factor, stencil reference, depth bounds, buffers
    /// bound), its close and its reset. Barriers held go first, as through
    /// `Deref` (they set [`Rec::worked`] already).
    pub(crate) fn quiet(&self) -> &ID3D12GraphicsCommandList {
        if self.any.load(Relaxed) {
            self.flush();
        }
        &self.list
    }

    /// Records `barriers` now, or holds them for the next use of the list.
    ///
    /// # Safety
    /// As `ResourceBarrier`'s: an open list, live resources.
    pub(crate) unsafe fn barriers(&self, barriers: &[D3D12_RESOURCE_BARRIER]) {
        if barriers.is_empty() {
            return;
        }
        self.work();
        if !on() {
            // (What was held while it was on goes first.)
            if self.any.load(Relaxed) {
                self.flush();
            }
            // SAFETY: the caller's.
            unsafe { self.list.ResourceBarrier(barriers) };
            return;
        }
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        // A resource whose state changes again: what is held goes first, so
        // that no call holds two changes of one resource.
        if barriers.iter().filter_map(named).any(|r| held.names.contains(r)) {
            // SAFETY: as in `flush`.
            unsafe { self.list.ResourceBarrier(&held.barriers) };
            held.clear();
            STATS[1].fetch_add(1, Relaxed);
        }
        // SAFETY: a plain copy of the descriptions; nothing is released
        // through them (their pointers are borrowed, `ManuallyDrop`).
        held.barriers.extend(barriers.iter().map(|b| unsafe { std::ptr::read(b) }));
        for name in barriers.iter().filter_map(named) {
            held.names.insert(name);
        }
        STATS[0].fetch_add(1, Relaxed);
        self.any.store(true, Relaxed);
    }

    /// What is held goes to the list, in one call.
    fn flush(&self) {
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        self.any.store(false, Relaxed);
        if held.barriers.is_empty() {
            return;
        }
        // SAFETY: the barriers were asked for on this open list, in order;
        // their resources are alive (`Held`).
        unsafe { self.list.ResourceBarrier(&held.barriers) };
        held.clear();
        STATS[1].fetch_add(1, Relaxed);
    }
}

// From vix0e0e/VIctory-LITE f2340228c.
#[cfg(test)]
#[test]
fn names_index_preserves_conflict_boundaries() {
    let mut index = Names::default();
    let mut reference = Vec::new();
    let mut seed = 123u64;
    for i in 0..4096usize {
        // Many distinct resources and repeated ones, duplicates within one
        // incoming call included.
        let mut incoming = Vec::new();
        for _ in 0..(i % 7 + 1) {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            incoming.push(((seed >> 32) as usize % 128 + 1) * 16);
        }
        let old_conflict = incoming.iter().any(|r| reference.contains(r));
        let new_conflict = incoming.iter().any(|&r| index.contains(r));
        assert_eq!(new_conflict, old_conflict, "call {i}");
        if old_conflict || i % 37 == 0 {
            index.clear();
            reference.clear();
        }
        for r in incoming {
            index.insert(r);
            reference.push(r);
        }
        for r in 1..=128 {
            assert_eq!(index.contains(r * 16), reference.contains(&(r * 16)));
        }
    }
    index.clear();
    for r in 1..=32 {
        index.insert(r);
    }
    assert!(index.len > index.small.len());
    assert!((1..=32).all(|r| index.contains(r)));
    index.clear();
    assert!((1..=32).all(|r| !index.contains(r)));
    index.insert(32);
    assert!(index.contains(32));
    assert!(!index.contains(1));
}

/// The resource a state change or aliasing names (its interface pointer).
fn named(b: &D3D12_RESOURCE_BARRIER) -> Option<usize> {
    // SAFETY: the union's member is the one `Type` says; a pointer read.
    unsafe {
        let p: Option<&ID3D12Resource> = match b.Type {
            D3D12_RESOURCE_BARRIER_TYPE_TRANSITION => b.Anonymous.Transition.pResource.as_ref(),
            D3D12_RESOURCE_BARRIER_TYPE_ALIASING => b.Anonymous.Aliasing.pResourceAfter.as_ref(),
            _ => None,
        };
        p.map(|r| windows::core::Interface::as_raw(r) as usize)
    }
}

impl std::ops::Deref for Rec {
    type Target = ID3D12GraphicsCommandList;

    /// The list, with what is held recorded first.
    fn deref(&self) -> &ID3D12GraphicsCommandList {
        self.work();
        if self.any.load(Relaxed) {
            self.flush();
        }
        &self.list
    }
}

/// For the frame-rate line.
pub(crate) fn line(frames: f64) {
    let [asked, made] = [0, 1].map(|i| STATS[i].swap(0, Relaxed) as f64 / frames);
    if asked > 0.0 {
        tracing::info!(
            "barrier calls per frame (VICTORY_JOIN_BARRIERS): {asked:.0} asked for, {made:.0} made of them"
        );
    }
}

/// `VICTORY_SKIP_EMPTY_LISTS`: state through `quiet`, the close and the reset
/// leave a list without work; any other use and any barrier give it work;
/// a reset (`opened`) takes it away again.
#[cfg(test)]
#[test]
fn only_state_close_and_reset_leave_a_list_without_work() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    // SAFETY: plain object creation and recording into a list of ours.
    unsafe {
        let mut device: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).is_err() {
            println!("no D3D12 device: not tested");
            return;
        }
        let device = device.unwrap();
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
        let rec = Rec::new(list);
        assert!(!rec.worked());
        rec.quiet().RSSetViewports(&[D3D12_VIEWPORT { Width: 4.0, Height: 4.0, MaxDepth: 1.0, ..Default::default() }]);
        rec.quiet().IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        rec.barriers(&[]);
        assert!(!rec.worked(), "state and no barrier: no work");
        rec.quiet().Close().unwrap();
        assert!(!rec.worked(), "the close is no work");
        allocator.Reset().unwrap();
        rec.quiet().Reset(&allocator, None).unwrap();
        rec.opened();
        assert!(!rec.worked());
        // Any use through `Deref` is work (a UAV barrier on everything here).
        let uav = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 { UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }) },
        };
        rec.ResourceBarrier(std::slice::from_ref(&uav));
        assert!(rec.worked());
        rec.quiet().Close().unwrap();
        allocator.Reset().unwrap();
        rec.quiet().Reset(&allocator, None).unwrap();
        rec.opened();
        assert!(!rec.worked());
        // And so is a barrier asked for.
        rec.barriers(std::slice::from_ref(&uav));
        assert!(rec.worked());
        rec.quiet().Close().unwrap();
    }
}
