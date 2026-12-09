//! Slots that still show a texture the title released are made null
//! (`VICTORY_RELEASED_SLOTS=1`, off by default).
//!
//! A host slot made from a texture view keeps the host copy it views
//! (`HostHeap::kept`) until the slot is written again. When the title
//! releases a texture (`Drop for crate::resource::Resource`), its host copy
//! is retired, but every slot that still shows it holds it on the card: a
//! title that never writes those slots again (after a respawn, or an
//! upscaler or resolution change, the old frame's targets) leaves that
//! memory taken for the rest of the session (0.4 to 0.9 GB upstream, where
//! the frame rate then fell near the card's budget).
//!
//! With the switch, the released copies (and the colour twins of a depth
//! texture) are noted with the number of the newest submission begun; a
//! thread looks every 2 s, and once a note is 2 s old and 64 submissions
//! past it have finished (lists recorded before the release have all run),
//! the title slots of every shader-visible view heap that keep one of those
//! textures are unmade: a null view of the kind they held (`HostHeap::unmake`,
//! under the slot's own make lock, as every make), their reference retired.
//! Exact: the title's view there names a texture it released (the record
//! is forgotten, `crate::descriptor::forget`), which no shader may read on
//! the console either. A slot written again is made again as any. A slot a
//! draw went through this frame is left (looked at again next time), and one
//! made by a list's own copy from no record (key 0) is left as it is.
//!
//! The textures noted are held (one reference each) until their sweep, so
//! no other texture can take their address meanwhile and be taken for one.
//!
//! Line: `slots that still showed a texture the title released were made
//! null (VICTORY_RELEASED_SLOTS)`, at the first sweep that nulls any and then
//! once a minute when it nulled more since.
//!
//! From Voidopcode/Vilocity f5a62e855 (Voidopcode; its engine part only,
//! nothing of its `mods/`), with the same idea in hybrid2391/jaxe f5227c30b
//! (MrEikka, `reclaim_pool_views`), and the fence gate of
//! ReTerryDavis/ReVIctory 5aed864 / 4b86299 (zeex64: 64 submissions).

use std::collections::HashSet;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use super::HostHeap;

/// Whether released textures' slots are made null (`VICTORY_RELEASED_SLOTS=1`).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_RELEASED_SLOTS"))
}

/// How often the thread looks, and how old a note must be.
const EVERY: Duration = Duration::from_secs(2);
/// Submissions that must have finished past the one begun at the release.
const LAG: u64 = 64;

/// Textures the title released, waiting for their sweep.
struct Note {
    textures: Vec<ID3D12Resource>,
    /// The newest submission begun (and queued) at the release.
    after: u64,
    when: Instant,
    /// Sweeps that left it for a slot a draw went through (3 at most).
    tries: u8,
}

static NOTES: Mutex<Vec<Note>> = Mutex::new(Vec::new());

/// Since the start: textures noted, sweeps that looked, slots looked at,
/// slots made null, slots left (a draw went through them this frame), slots
/// left (made from no record).
pub(crate) static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// The title released a texture whose host copy is `copy`, with `twins`
/// (the colour twin and plane twin of a depth texture). Nothing with the
/// switch off.
pub(crate) fn released<'a>(copy: &ID3D12Resource, twins: impl Iterator<Item = &'a ID3D12Resource>) {
    if !on() {
        return;
    }
    let mut textures = vec![copy.clone()];
    textures.extend(twins.cloned());
    COUNTS[0].fetch_add(textures.len() as u64, Relaxed);
    let after = crate::host::submissions().0 + crate::queue::queued();
    NOTES.lock().unwrap_or_else(|e| e.into_inner()).push(Note { textures, after, when: Instant::now(), tries: 0 });
    static THREAD: std::sync::Once = std::sync::Once::new();
    THREAD.call_once(|| {
        let _ = std::thread::Builder::new().name("victory released slots".into()).spawn(|| {
            loop {
                std::thread::sleep(EVERY);
                sweep();
            }
        });
    });
}

/// What one walk of a heap did.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Swept {
    pub(crate) looked: u64,
    pub(crate) nulled: u64,
    pub(crate) fresh: u64,
    pub(crate) unkeyed: u64,
}

impl HostHeap {
    /// Unmakes this heap's title slots that keep a texture in `targets` (raw
    /// COM pointers), each under its make lock.
    fn unmake_released(&self, targets: &HashSet<usize>, swept: &mut Swept) {
        use windows::core::Interface;
        if self.sampler {
            return;
        }
        let now_stamp = (crate::frame::current() as u32).wrapping_add(1) & !super::TABLED_READ;
        let n = self.count.min(self.kept.len() as u32);
        for index in 0..n {
            swept.looked += 1;
            let raw = self.kept[index as usize]
                .try_lock()
                .ok()
                .and_then(|g| g.as_ref().map(|r| r.as_raw() as usize))
                .unwrap_or(0);
            if raw == 0 || !targets.contains(&raw) {
                continue;
            }
            // Under the slot's lock, as every make: still that texture?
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
                swept.unkeyed += 1;
                continue;
            }
            let stamp = self.tabled_stamp(index);
            if stamp != 0 && stamp & !super::TABLED_READ == now_stamp {
                swept.fresh += 1;
                continue;
            }
            self.unmake(index);
            // For a shader that picks it by index: the next heap pass looks
            // at it (and finds the title's record gone: null).
            self.changed.put(index);
            swept.nulled += 1;
        }
    }
}

/// The thread's look: the notes that are due are swept, the textures of
/// those whose slots a draw went through this frame are kept for the next.
fn sweep() {
    let (_, finished) = crate::host::submissions();
    let due: Vec<Note> = {
        let mut notes = NOTES.lock().unwrap_or_else(|e| e.into_inner());
        if notes.is_empty() {
            return;
        }
        let (due, wait): (Vec<Note>, Vec<Note>) =
            std::mem::take(&mut *notes).into_iter().partition(|n| n.when.elapsed() >= EVERY && finished >= n.after + LAG);
        *notes = wait;
        due
    };
    if due.is_empty() {
        return;
    }
    let targets: HashSet<usize> = due
        .iter()
        .flat_map(|n| n.textures.iter())
        .map(|t| windows::core::Interface::as_raw(t) as usize)
        .collect();
    let mut swept = Swept::default();
    {
        let heaps = super::super::SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        for &(_, _, at) in heaps.iter() {
            // SAFETY: registered heaps stay alive until `Heap::drop`, which
            // takes `SHADER_HEAPS` exclusively.
            let heap = unsafe { &*(at as *const super::super::Heap) };
            if heap.samplers() {
                continue;
            }
            let Some(Some(host)) = heap.host.get() else {
                continue;
            };
            host.unmake_released(&targets, &mut swept);
        }
    }
    COUNTS[1].fetch_add(1, Relaxed);
    COUNTS[2].fetch_add(swept.looked, Relaxed);
    COUNTS[3].fetch_add(swept.nulled, Relaxed);
    COUNTS[4].fetch_add(swept.fresh, Relaxed);
    COUNTS[5].fetch_add(swept.unkeyed, Relaxed);
    // A draw read one of them this frame: looked at again next time (3
    // times at most). Else the slots' own references were retired by
    // `unmake`; ours too (a submission running now may still name a slot's
    // old view).
    let again = Instant::now().checked_sub(EVERY).unwrap_or_else(Instant::now);
    for note in due {
        if swept.fresh > 0 && note.tries < 3 {
            NOTES.lock().unwrap_or_else(|e| e.into_inner()).push(Note { when: again, tries: note.tries + 1, ..note });
            continue;
        }
        for texture in note.textures {
            crate::host::retire_resource(texture);
        }
    }
    report(swept.nulled);
}

/// The line: at the first sweep that nulls any, then once a minute when
/// more were nulled since.
fn report(nulled_now: u64) {
    static LAST: Mutex<Option<(Instant, u64)>> = Mutex::new(None);
    let nulled = COUNTS[3].load(Relaxed);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let due = match *last {
        None => nulled_now > 0,
        Some((at, said)) => nulled > said && at.elapsed() >= Duration::from_secs(60),
    };
    if !due {
        return;
    }
    *last = Some((Instant::now(), nulled));
    tracing::info!(
        textures = COUNTS[0].load(Relaxed),
        sweeps = COUNTS[1].load(Relaxed),
        looked = COUNTS[2].load(Relaxed),
        nulled,
        left_fresh = COUNTS[4].load(Relaxed),
        left_unkeyed = COUNTS[5].load(Relaxed),
        "slots that still showed a texture the title released were made null (VICTORY_RELEASED_SLOTS), since the start"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On the real device: a slot keeping a released texture is made null
    /// (keeps nothing, put among the changed), one keeping another texture
    /// and one made from no record are left.
    #[test]
    fn released_slots_slots_keeping_a_released_texture_are_made_null() {
        use windows::core::Interface;
        let Some(host) = crate::host::host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 64) else {
            return;
        };
        let texture = || -> Option<ID3D12Resource> {
            use windows::Win32::Graphics::Direct3D12::*;
            use windows::Win32::Graphics::Dxgi::Common::*;
            let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 16,
                Height: 16,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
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
        let (Some(gone), Some(other)) = (texture(), texture()) else {
            return;
        };
        for (slot, t, key) in [(3, &gone, 5u64 << 32 | 1), (4, &other, 6 << 32 | 2), (5, &gone, 0)] {
            heap.made.set(slot, key);
            heap.keep(slot, Some(t.clone()));
        }
        let targets: HashSet<usize> = [gone.as_raw() as usize].into();
        let mut swept = Swept::default();
        heap.unmake_released(&targets, &mut swept);
        assert_eq!(swept.nulled, 1);
        assert_eq!(swept.unkeyed, 1, "slot 5, made from no record, left");
        assert_eq!(heap.made.get(3), Some(0));
        assert!(heap.kept[3].lock().unwrap().is_none(), "slot 3 keeps nothing");
        assert!(heap.kept[4].lock().unwrap().is_some(), "another texture's slot untouched");
        assert!(heap.buffer_changes().contains(&3));
        // SAFETY: a plain device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }
}
