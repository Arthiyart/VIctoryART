//! The heap side of `VICTORY_UNPIN_IDLE` (off by default; the window side
//! and the whole story: `crate::shadow` `unpin_idle`).
//!
//! A title slot made from a buffer view keeps the host buffer it views
//! (`HostHeap::kept`), and a window of title memory whose buffer a slot
//! keeps is never let go (`crate::shadow::let_go_idle` frees only a buffer
//! no one else references): windows the title streamed once stay for as
//! long as some slot still holds a view of them, read or not. Here the
//! title slots that keep the buffer of such an idle window are unmade (made
//! null again, as before their first make, and the buffer retired from the
//! slot), so the next sweep can free the window.
//!
//! Exact, because a slot unmade is made again, from the same record, before
//! anything reads it:
//! - a draw that reads it through a table: `HostHeap::mirror` finds the
//!   slot made from no record (key 0, its quick key 0 too, so neither the
//!   quick answer nor the tables memo leaves it out) and makes it;
//! - a shader that picks it by index: the slot is put among those the next
//!   heap buffer pass looks at (`changed`), which makes it
//!   (`HostHeap::mirror_for_pass`);
//! - a list in flight: none. The walk runs in the sweep only when no
//!   submission is in the air (`crate::host::submissions`), and a window is
//!   taken only when no list not yet reset holds it (a list holds the
//!   windows it reads until its reset, after its last submission ran).
//! - a draw recorded at the very moment of the walk (its thread found the
//!   slot made, then reads its window): the slots unmade are rechecked
//!   before each submission for a while ([`recheck`]): one a draw went
//!   through since (its table stamp moved) while it is still unmade is made
//!   again there, before the list that read it runs; and at the end of the
//!   walk a window asked for meanwhile has its slots made again at once
//!   ([`remake_window`]).
//!
//! From hingeowl/Darner cde5681a (hingeowl), adapted from
//! ReTerryDavis/ReVIctory 5c47b6d8bc (zeex64): `HostHeap::unpin_buffers`,
//! `descriptor::unpin_idle_buffers`.

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use super::HostHeap;

/// A slot unmade, watched for a while ([`recheck`]).
struct Unmade {
    /// The title heap: its first descriptor and where it lives
    /// (`super::super::SHADER_HEAPS`' entry).
    start: u64,
    at: usize,
    index: u32,
    /// The window's host buffer (its raw COM pointer, a name only).
    window: usize,
    /// The slot's table stamp when unmade (`HostHeap::tabled_stamp`).
    stamp: u32,
    /// When it was unmade: `crate::host::moment`.
    when: u64,
}

/// The slots unmade lately, and whether there are any.
static UNMADE: Mutex<Vec<Unmade>> = Mutex::new(Vec::new());
static ANY: AtomicBool = AtomicBool::new(false);

/// How long a slot unmade is watched: 60 s and 60 frames (a draw takes
/// microseconds from finding the slot made to reading its window).
const WATCH_MS: u64 = 60_000;
const WATCH_FRAMES: u64 = 60;

/// Where each heap's walk goes on from (by title heap start): the walk
/// stops when its time is up and goes on at the next.
static CURSORS: Mutex<Option<HashMap<u64, u32>>> = Mutex::new(None);

/// What a walk did.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Walked {
    /// Slots looked at.
    pub(crate) looked: u64,
    /// Slots unmade.
    pub(crate) unmade: u64,
    /// Slots keeping such a buffer made by a list's own copy
    /// (`HostHeap::make_listed`, from no record): left as they are.
    pub(crate) unkeyed: u64,
    /// Slots keeping such a buffer that a draw went through this frame:
    /// left as they are.
    pub(crate) fresh: u64,
    /// Whether every heap was walked to its end.
    pub(crate) whole: bool,
}

impl HostHeap {
    /// Unmakes this heap's title slots from `*cursor` on that keep a buffer
    /// in `targets` (raw COM pointers), until `deadline`; `*cursor` is where
    /// the next walk goes on (0: it reached the end). The windows whose
    /// slots were unmade go into `windows`.
    fn unpin_buffers(
        &self,
        targets: &HashSet<usize>,
        cursor: &mut u32,
        deadline: Instant,
        heap: (u64, usize),
        windows: &mut HashSet<usize>,
        walked: &mut Walked,
    ) -> Vec<Unmade> {
        use windows::core::Interface;
        let mut out = Vec::new();
        if self.sampler {
            *cursor = 0;
            return out;
        }
        let n = self.count.min(self.kept.len() as u32);
        let mut slot = (*cursor).min(n);
        let when = crate::host::moment();
        let now_stamp = (crate::frame::current() as u32).wrapping_add(1) & !super::TABLED_READ;
        while slot < n {
            // (The clock read once every 1,024 slots.)
            if slot % 1024 == 0 && slot != *cursor && Instant::now() >= deadline {
                *cursor = slot;
                return out;
            }
            let index = slot;
            slot += 1;
            walked.looked += 1;
            let raw = self.kept[index as usize]
                .try_lock()
                .ok()
                .and_then(|g| g.as_ref().map(|r| r.as_raw() as usize))
                .unwrap_or(0);
            if raw == 0 || !targets.contains(&raw) {
                continue;
            }
            // Under the slot's lock, as every make: still that buffer?
            let _made = self.made.lock(index);
            let still = self.kept[index as usize]
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .is_some_and(|r| r.as_raw() as usize == raw);
            if !still {
                continue;
            }
            if self.made.get(index).unwrap_or(0) == 0 {
                walked.unkeyed += 1;
                continue;
            }
            // A draw went through it this frame: left (a stamp of this frame
            // would not move again for a draw that reads it after).
            let stamp = self.tabled_stamp(index);
            if stamp != 0 && stamp & !super::TABLED_READ == now_stamp {
                walked.fresh += 1;
                continue;
            }
            self.unmake(index);
            // For a shader that picks it by index: the next heap pass.
            self.changed.put(index);
            walked.unmade += 1;
            windows.insert(raw);
            out.push(Unmade { start: heap.0, at: heap.1, index, window: raw, stamp, when });
        }
        *cursor = 0;
        out
    }
}

/// Unmakes the title slots of every live shader-visible view heap that
/// keep a buffer in `targets` (raw COM pointers of idle windows' buffers),
/// spending at most `budget` (the walk goes on at the next call where it
/// stopped). Nothing if a submission is in the air. The buffers whose slots
/// were unmade go into `windows`.
pub(crate) fn unpin_idle_buffers(targets: &HashSet<usize>, budget: Duration, windows: &mut HashSet<usize>) -> Walked {
    let mut walked = Walked { whole: true, ..Walked::default() };
    if targets.is_empty() {
        return walked;
    }
    let (started, finished) = crate::host::submissions();
    if started > finished {
        walked.whole = false;
        return walked;
    }
    let deadline = Instant::now() + budget;
    let heaps = super::super::SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let mut cursors = CURSORS.lock().unwrap_or_else(|e| e.into_inner());
    let cursors = cursors.get_or_insert_with(HashMap::new);
    // (Heaps gone: their cursors go.)
    cursors.retain(|start, _| heaps.iter().any(|&(s, _, _)| s == *start));
    let mut unmade = Vec::new();
    for &(start, _, at) in heaps.iter() {
        if Instant::now() >= deadline {
            walked.whole = false;
            break;
        }
        // SAFETY: registered heaps stay alive until `Heap::drop`, which takes
        // `SHADER_HEAPS` exclusively.
        let heap = unsafe { &*(at as *const super::super::Heap) };
        if heap.samplers() {
            continue;
        }
        let Some(Some(host)) = heap.host.get() else {
            continue;
        };
        let cursor = cursors.entry(start).or_insert(0);
        unmade.extend(host.unpin_buffers(targets, cursor, deadline, (start, at), windows, &mut walked));
        if *cursor != 0 {
            walked.whole = false;
        }
    }
    drop(heaps);
    if !unmade.is_empty() {
        UNMADE.lock().unwrap_or_else(|e| e.into_inner()).extend(unmade);
        ANY.store(true, Ordering::Release);
    }
    walked
}

/// Makes slot `u` again if it is still unmade (from the record the title
/// has there, as a draw would). Whether it was made.
fn remake(heaps: &[(u64, u64, usize)], u: &Unmade) -> bool {
    if !heaps.iter().any(|&(start, _, at)| start == u.start && at == u.at) {
        return false;
    }
    // SAFETY: a registered heap, live while the caller holds `SHADER_HEAPS`.
    let heap = unsafe { &*(u.at as *const super::super::Heap) };
    let (Some(Some(host)), Some(handle)) = (heap.host.get(), heap.handle(u.index)) else {
        return false;
    };
    if host.made.get(u.index).unwrap_or(0) != 0 {
        return false;
    }
    host.mirror(u.index, handle, true);
    REMADE.fetch_add(1, Ordering::Relaxed);
    true
}

/// Slots made again by [`recheck`] or [`remake_window`], since the start.
pub(crate) static REMADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Before a submission (by the thread that submits, before its lists run):
/// each slot unmade lately that a draw went through since (its table stamp
/// moved) while it stayed unmade is made again; a slot made again since, or
/// watched long enough, is no longer watched. Nothing (one load) when none
/// is watched.
pub(crate) fn recheck() {
    if !ANY.load(Ordering::Acquire) {
        return;
    }
    let heaps = super::super::SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let mut unmade = UNMADE.lock().unwrap_or_else(|e| e.into_inner());
    unmade.retain(|u| {
        if !heaps.iter().any(|&(start, _, at)| start == u.start && at == u.at) {
            return false;
        }
        // SAFETY: a registered heap, live while `SHADER_HEAPS` is held.
        let heap = unsafe { &*(u.at as *const super::super::Heap) };
        let Some(Some(host)) = heap.host.get() else {
            return false;
        };
        if host.made.get(u.index).unwrap_or(0) != 0 {
            return false;
        }
        if host.tabled_stamp(u.index) != u.stamp {
            remake(&heaps, u);
            return false;
        }
        !crate::host::long_ago(u.when, WATCH_MS, WATCH_FRAMES)
    });
    if unmade.is_empty() {
        ANY.store(false, Ordering::Release);
    }
}

/// The slots unmade for window buffer `window` (raw COM pointer) are made
/// again now if still unmade: the window was asked for while they were
/// being unmade. How many.
pub(crate) fn remake_window(window: usize) -> u64 {
    let heaps = super::super::SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let mut unmade = UNMADE.lock().unwrap_or_else(|e| e.into_inner());
    let mut n = 0;
    unmade.retain(|u| {
        if u.window != window {
            return true;
        }
        n += u64::from(remake(&heaps, u));
        false
    });
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On the real device: a slot keeping a buffer named is unmade (null,
    /// keeps nothing, put among the changed for the next heap pass), one
    /// keeping another is not, and the walk stops at its deadline and goes
    /// on from there.
    #[test]
    fn slots_keeping_a_buffer_named_are_unmade_and_the_walk_goes_on() {
        use windows::core::Interface;
        let Some(host) = crate::host::host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 4096) else {
            return;
        };
        let buffer = |bytes: u64| -> Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
            use windows::Win32::Graphics::Direct3D12::*;
            use windows::Win32::Graphics::Dxgi::Common::*;
            let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: bytes,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_UNKNOWN,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut out: Option<ID3D12Resource> = None;
            // SAFETY: plain descriptions; the device is live.
            unsafe {
                host.device
                    .CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut out)
                    .ok()?;
            }
            out
        };
        let (Some(idle), Some(other)) = (buffer(65536), buffer(65536)) else {
            return;
        };
        // Slots 7 and 3000 keep the idle buffer, made from records; slot 9
        // keeps the other; slot 11 keeps the idle one from no record.
        for (slot, b, key) in [(7, &idle, 5u64 << 32 | 1), (3000, &idle, 6 << 32 | 2), (9, &other, 7 << 32 | 3), (11, &idle, 0)] {
            heap.made.set(slot, key);
            heap.keep(slot, Some(b.clone()));
        }
        let targets: HashSet<usize> = [idle.as_raw() as usize].into();
        let mut windows = HashSet::new();
        let mut walked = Walked::default();
        // A deadline passed: the first 1,024 slots, then a stop.
        let mut cursor = 0;
        let out = heap.unpin_buffers(&targets, &mut cursor, Instant::now(), (1, 2), &mut windows, &mut walked);
        assert_eq!(cursor, 1024, "stopped at the first check of the clock");
        assert_eq!(out.iter().map(|u| u.index).collect::<Vec<_>>(), [7]);
        assert_eq!(walked.unkeyed, 1, "slot 11, made from no record, left");
        // Goes on from there to the end.
        let far = Instant::now() + Duration::from_secs(60);
        let out = heap.unpin_buffers(&targets, &mut cursor, far, (1, 2), &mut windows, &mut walked);
        assert_eq!(cursor, 0, "the end reached");
        assert_eq!(out.iter().map(|u| u.index).collect::<Vec<_>>(), [3000]);
        assert_eq!(walked.unmade, 2);
        assert_eq!(windows, targets);
        for slot in [7, 3000] {
            assert_eq!(heap.made.get(slot), Some(0), "slot {slot} made from no record");
            assert!(heap.kept[slot as usize].lock().unwrap().is_none(), "slot {slot} keeps nothing");
        }
        assert!(heap.kept[9].lock().unwrap().is_some(), "another buffer's slot untouched");
        assert_eq!(heap.made.get(9), Some(7 << 32 | 3));
        let changed = heap.buffer_changes();
        assert!(changed.contains(&7) && changed.contains(&3000), "put among the changed: {changed:?}");
        // SAFETY: a plain device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }
}
