//! What a host copy's smallest levels held when it was filled, for
//! `VICTORY_VA_REUSE` (off by default; the slot side:
//! `crate::descriptor::host` `va_reuse`).
//!
//! A slot that showed a texture and is written with a view of a texture of
//! the same description at another address ([`Kin::Moved`] there) goes on
//! showing the old copy until the new one is made: the title moved or
//! streamed the same texture. But the title also reuses a slot, and an
//! address, for an unrelated texture of the same description: the old copy
//! then showed for a frame on the new surface (a manhole cover or crossing
//! on a road). With the switch, the copy's key is kept when it is filled: up
//! to 4 KiB of its smallest level (the mip tail's first level, or the last
//! level), where and a hash of it; the old copy stands in only while the new
//! address holds those same bytes there (not all zeros).
//!
//! Kept beside the copy's [`crate::resource::Holds`] (by its address, with
//! the digest the copy holds then: a key whose digest is no longer the
//! copy's is not used).
//!
//! From lobomfz/VIctory-xmem 443cac0 (Tim-van-Oudheusden): `TailKey`,
//! `tail_probe_span`, `tail_key_of`, `matches_tail`, adapted (read from
//! title memory when the copy's fill is noted).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};

use crate::resource::Holds;

/// The most bytes looked at.
const PROBE_MAX: usize = 4096;

/// Where a copy's key was read and what it was.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TailKey {
    /// The level read (any view from a level at or before it shows it).
    pub(crate) mip: u32,
    /// Bytes from the texture's start, and how many.
    pub(crate) offset: u32,
    pub(crate) len: u32,
    /// Their hash (never of all zeros).
    pub(crate) hash: u128,
}

/// The keys, by the address of the copy's `Holds`.
type Keys = HashMap<usize, (Weak<Holds>, super::Digest, TailKey)>;
static KEYS: Mutex<Option<Keys>> = Mutex::new(None);

/// Whether keys are kept (`VICTORY_VA_REUSE=1`).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_VA_REUSE"))
}

/// The bytes of one small level of `layout` (slice 0) a key is read from:
/// level, offset, length, all within the first `read` bytes.
pub(crate) fn probe_span(layout: &victory_formats::texture::Layout, first: u32, read: usize) -> Option<(u32, u32, u32)> {
    let mips = layout.desc.mips;
    if mips == 0 || read == 0 {
        return None;
    }
    let (mip_idx, lo, avail) = if layout.first_tail_mip < mips {
        let mip_idx = layout.first_tail_mip.max(first).min(mips - 1);
        let mip = layout.mips.get(mip_idx as usize)?;
        let tail = mip.tail?;
        let base = usize::try_from(mip.offset).ok()?;
        let lo = base.checked_add(tail.offset as usize)?;
        let next = if mip_idx == layout.first_tail_mip {
            usize::try_from(layout.alignment).ok()?
        } else {
            layout
                .mips
                .get(mip_idx as usize - 1)
                .and_then(|m| m.tail)
                .map_or(layout.alignment as usize, |t| t.offset as usize)
        };
        let hi = base.saturating_add(next).min(read);
        (mip_idx, lo, hi.saturating_sub(lo))
    } else {
        let mip_idx = mips - 1;
        let mip = layout.mips.get(mip_idx as usize)?;
        let lo = usize::try_from(mip.offset).ok()?;
        let bytes = (u64::from(mip.pitch) * u64::from(mip.rows) * u64::from(layout.desc.element_bytes) * u64::from(mip.depth_pitch.max(1))) as usize;
        let hi = lo.saturating_add(bytes).min(read);
        (mip_idx, lo, hi.saturating_sub(lo))
    };
    let len = avail.min(PROBE_MAX);
    if len == 0 {
        return None;
    }
    Some((mip_idx, u32::try_from(lo).ok()?, len as u32))
}

/// The hash of `bytes`; `None` for none or all zeros (memory not streamed
/// yet never matches).
fn hash_of(bytes: &[u8]) -> Option<u128> {
    if bytes.is_empty() || bytes.iter().all(|&b| b == 0) {
        return None;
    }
    Some(super::digest(bytes).0)
}

/// The key of the texture at `at` (`len` bytes read from it at `offset`),
/// read from title memory; `None` where it cannot be read whole.
fn read_hash(at: u64, offset: u32, len: u32) -> Option<u128> {
    let len = len as usize;
    if at == 0 || len == 0 || len > PROBE_MAX {
        return None;
    }
    let start = (at as usize).checked_add(offset as usize)?;
    let mut buf = [0u8; PROBE_MAX];
    if crate::host::read_there(start as *const u8, &mut buf[..len]) != len {
        return None;
    }
    hash_of(&buf[..len])
}

/// The key of `tiled` (a texture's bytes from its start, levels from
/// `first` on), for tests.
#[cfg(test)]
fn key_of(layout: &victory_formats::texture::Layout, first: u32, tiled: &[u8]) -> Option<TailKey> {
    let (mip, offset, len) = probe_span(layout, first, tiled.len())?;
    let hash = hash_of(tiled.get(offset as usize..offset as usize + len as usize)?)?;
    Some(TailKey { mip, offset, len, hash })
}

/// A copy (its `holds`) was filled with `held` from the texture at
/// `memory` (`read` bytes, levels from `first` on): its key is read there
/// and kept. Nothing with the switch off.
pub(crate) fn record(holds: &Arc<Holds>, held: super::Digest, layout: &victory_formats::texture::Layout, first: u32, memory: *const u8, read: usize) {
    if !on() {
        return;
    }
    let own = Arc::as_ptr(holds) as usize;
    let key = probe_span(layout, first, read).and_then(|(mip, offset, len)| {
        let hash = read_hash(memory as u64, offset, len)?;
        Some(TailKey { mip, offset, len, hash })
    });
    let mut keys = KEYS.lock().unwrap_or_else(|e| e.into_inner());
    let keys = keys.get_or_insert_with(HashMap::new);
    let Some(key) = key else {
        keys.remove(&own);
        return;
    };
    keys.insert(own, (Arc::downgrade(holds), held, key));
    // (Copies gone: their keys go, now and then.)
    static PRUNE_AT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(4096);
    if keys.len() >= PRUNE_AT.load(std::sync::atomic::Ordering::Relaxed) {
        keys.retain(|_, (weak, _, _)| weak.strong_count() > 0);
        PRUNE_AT.store((keys.len() * 2).max(4096), std::sync::atomic::Ordering::Relaxed);
    }
}

/// The key of the copy whose `holds` these are, if it still holds what the
/// key was read with.
pub(crate) fn key(holds: &Arc<Holds>) -> Option<TailKey> {
    let held = holds.lock().unwrap_or_else(|e| e.into_inner()).map(|(_, digest, _)| digest)?;
    let keys = KEYS.lock().unwrap_or_else(|e| e.into_inner());
    let &(ref weak, digest, key) = keys.as_ref()?.get(&(Arc::as_ptr(holds) as usize))?;
    (digest == held && weak.strong_count() > 0).then_some(key)
}

/// Whether title memory at `at` holds `key`'s bytes (read whole, not all
/// zeros).
pub(crate) fn matches(at: u64, key: TailKey) -> bool {
    read_hash(at, key.offset, key.len) == Some(key.hash)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A key does not change with the levels read, and tells a texture
    /// moved from another and from blank memory.
    #[test]
    fn tail_key_tells_a_moved_texture_from_another_and_from_blank_memory() {
        use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};
        let desc = Desc {
            dimension: Dimension::Tex2d,
            width: 1024,
            height: 1024,
            depth: 1,
            mips: 9,
            element_bytes: 16,
            block: 4,
            samples: 1,
            swizzle: Swizzle(9),
        };
        let Ok(layout) = Layout::new(&desc) else {
            return;
        };
        assert!(layout.first_tail_mip < desc.mips);
        let all = layout.bytes_from(0) as usize;
        let from3 = layout.bytes_from(3) as usize;
        let zero = vec![0u8; all];
        assert_eq!(key_of(&layout, 3, &zero), None);
        let a: Vec<u8> = (0..all).map(|i| (i.wrapping_mul(37) ^ 0xa5) as u8).collect();
        let b: Vec<u8> = (0..all).map(|i| (i.wrapping_mul(73) ^ 0x3c) as u8).collect();
        let k3 = key_of(&layout, 3, &a[..from3]).expect("a key");
        let k0 = key_of(&layout, 0, &a).expect("a key");
        assert_eq!(k3, k0);
        assert_eq!(k3.mip, layout.first_tail_mip);
        assert!(k3.len > 0 && k3.len as usize <= PROBE_MAX);
        let moved = a.clone();
        assert!(matches(moved.as_ptr() as u64, k3));
        assert!(!matches(b.as_ptr() as u64, k3));
        assert!(!matches(zero.as_ptr() as u64, k3));
    }
}
