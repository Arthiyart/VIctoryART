//! `VICTORY_RESIDENCY_TIERS=1`: tiered residency priorities for the memory
//! we make (`ID3D12Device1::SetResidencyPriority`), so that under pressure
//! the system moves what the card only reads, and the staging buffers in the
//! PC's memory, out before what the card writes. Off by default: every heap
//! and committed resource keeps the system's default (NORMAL), as before.
//!
//! From gamingwithhomie/larp 6308c71d9b (eyyun, #1450, `residency.rs`,
//! `LARP_RESIDENCY_PRIORITY`; on by default there) for the tiers and their
//! values, and fxceless/blackbebec 7a3a9b4553 (`BLACKBEBE_RESIDENCY_TIERS`)
//! for the size order within a tier; both GPL-3.0. Rewritten for this tree:
//! one hook, where new memory is made resident (`crate::host::resident`, by
//! its `NewMemory` kind), so only heaps and committed resources are given a
//! priority (never a placed one, whose heap has it).
//!
//! The tiers (D3D12's guaranteed range, `MAXIMUM` is never used):
//! - HIGH (`0xA001_0000`): depth twins, host textures that are render
//!   targets or depth;
//! - between NORMAL and HIGH (`0x9000_0000`): buffers the card writes
//!   (unordered access, the heaps of reserved buffers' tiles), host textures
//!   it writes (unordered access), buffers of the card's memory the CPU maps;
//! - NORMAL, untouched: textures the card only reads and their blocks;
//! - LOW (`0x5000_0000`): upload and shared buffers in the PC's memory.
//!
//! Within a tier the low 16 bits are the size in 10 MB (blackbebec: the
//! system's own order within one priority, biggest kept first, stays).
//!
//! Why for us. 16 GB of RAM, the card's budget falls by ~1 GB when the world
//! comes, and the PC's shared segment (half the RAM) holds what spills: when
//! the system has to move something, it should not be the targets and the
//! buffers the title's passes write each frame (each move of one is a stall
//! of the queue), but the read-only textures and the staging buffers.
//!
//! What shows the effect: a line at the first priority set and then every
//! 1,000: objects per tier, their MB, failures, and the time in the calls.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESIDENCY_PRIORITY, D3D12_RESIDENCY_PRIORITY_HIGH, D3D12_RESIDENCY_PRIORITY_LOW,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ID3D12Device, ID3D12Device1, ID3D12Heap, ID3D12Pageable,
    ID3D12Resource,
};
use windows::core::Interface;

use crate::host::NewMemory;

/// Between `D3D12_RESIDENCY_PRIORITY_NORMAL` (`0x7800_0000`) and `HIGH`
/// (`0xA001_0000`) (larp).
const ELEVATED: u32 = 0x9000_0000;

/// Whether the priorities are set (`VICTORY_RESIDENCY_TIERS=1`; off by
/// default).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_RESIDENCY_TIERS").is_some_and(|v| v == "1");
        if on {
            tracing::info!("residency priorities by tier: what the card writes kept on it last (VICTORY_RESIDENCY_TIERS)");
        }
        on
    })
}

/// A residency tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tier {
    Critical,
    Elevated,
    Low,
}

impl Tier {
    /// The tier's base priority (its low 16 bits zero).
    pub(crate) const fn base(self) -> u32 {
        match self {
            Tier::Critical => D3D12_RESIDENCY_PRIORITY_HIGH.0 as u32,
            Tier::Elevated => ELEVATED,
            Tier::Low => D3D12_RESIDENCY_PRIORITY_LOW.0 as u32,
        }
    }

    const fn index(self) -> usize {
        match self {
            Tier::Critical => 0,
            Tier::Elevated => 1,
            Tier::Low => 2,
        }
    }
}

/// The tier of new memory of kind `what`; `flags` (`D3D12_RESOURCE_FLAGS`)
/// for a host texture. `None`: left at the system's default (NORMAL).
pub(crate) fn tier_of(what: NewMemory, flags: i32) -> Option<Tier> {
    match what {
        NewMemory::UploadBuffer | NewMemory::SharedBuffer => Some(Tier::Low),
        NewMemory::MappedCardBuffer | NewMemory::UnorderedAccessBuffer => Some(Tier::Elevated),
        NewMemory::DepthTwin | NewMemory::DepthPlaneTwin => Some(Tier::Critical),
        NewMemory::TextureBlock => None,
        NewMemory::HostTexture => {
            if flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0) != 0 {
                Some(Tier::Critical)
            } else if flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0 {
                Some(Tier::Elevated)
            } else {
                None
            }
        }
    }
}

/// `base` with the size in 10 MB in its low 16 bits (blackbebec's
/// `tiered_priority`).
pub(crate) fn tiered(base: u32, bytes: u64) -> u32 {
    const TEN_MB: u64 = 10 << 20;
    (base & !0xFFFF) | (bytes / TEN_MB).min(0xFFFF) as u32
}

/// Per tier: objects and bytes; then failures, and the nanoseconds in the
/// calls.
static SET: [[AtomicU64; 2]; 3] = [const { [const { AtomicU64::new(0) }; 2] }; 3];
static FAILED: AtomicU64 = AtomicU64::new(0);
static NANOS: AtomicU64 = AtomicU64::new(0);

/// New memory `object` (a heap or a committed resource) of kind `what` gets
/// its tier's priority ([`on`]; nothing otherwise).
pub(crate) fn apply(device: &ID3D12Device, object: &impl Interface, what: NewMemory) {
    if !on() {
        return;
    }
    let started = std::time::Instant::now();
    let resource = object.cast::<ID3D12Resource>().ok();
    // SAFETY: a live resource.
    let flags = resource.as_ref().map_or(0, |r| unsafe { r.GetDesc() }.Flags.0);
    let Some(tier) = tier_of(what, flags) else {
        return;
    };
    let bytes = match (&resource, object.cast::<ID3D12Heap>()) {
        // SAFETY: a live heap.
        (_, Ok(heap)) => unsafe { heap.GetDesc() }.SizeInBytes,
        // SAFETY: a live resource's own description.
        (Some(r), _) => unsafe { device.GetResourceAllocationInfo(0, &[r.GetDesc()]) }.SizeInBytes,
        (None, Err(_)) => 0,
    };
    let priority = D3D12_RESIDENCY_PRIORITY(tiered(tier.base(), bytes) as i32);
    let set = device.cast::<ID3D12Device1>().and_then(|device1| {
        let pageable: ID3D12Pageable = object.cast()?;
        // SAFETY: one live object of the device's and one priority.
        unsafe { device1.SetResidencyPriority(1, &Some(pageable), &priority) }
    });
    NANOS.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    if let Err(e) = set {
        if FAILED.fetch_add(1, Ordering::Relaxed) == 0 {
            tracing::warn!(error = %e, ?what, ?tier, "a residency priority was not taken (VICTORY_RESIDENCY_TIERS)");
        }
        return;
    }
    SET[tier.index()][1].fetch_add(bytes, Ordering::Relaxed);
    let n = SET[tier.index()][0].fetch_add(1, Ordering::Relaxed) + 1;
    let all: u64 = SET.iter().map(|t| t[0].load(Ordering::Relaxed)).sum();
    if all == 1 || (n > 0 && all.is_multiple_of(1000)) {
        let [high, elevated, low] = [0, 1, 2].map(|i| (SET[i][0].load(Ordering::Relaxed), SET[i][1].load(Ordering::Relaxed) >> 20));
        tracing::info!(
            "residency priorities set (VICTORY_RESIDENCY_TIERS), since the start: HIGH {} ({} MB), above NORMAL {} ({} MB), LOW {} ({} MB); {} not taken; {:.1} ms in the calls",
            high.0,
            high.1,
            elevated.0,
            elevated.1,
            low.0,
            low.1,
            FAILED.load(Ordering::Relaxed),
            NANOS.load(Ordering::Relaxed) as f64 / 1e6
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D12::{D3D12_RESIDENCY_PRIORITY_MAXIMUM, D3D12_RESIDENCY_PRIORITY_NORMAL};

    /// The tiers keep D3D12's order, inside its guaranteed range whatever the
    /// size, and the size orders within a tier only.
    #[test]
    fn tiers_keep_their_order_whatever_the_size() {
        let normal = D3D12_RESIDENCY_PRIORITY_NORMAL.0 as u32;
        let maximum = D3D12_RESIDENCY_PRIORITY_MAXIMUM.0 as u32;
        let [high, elevated, low] = [Tier::Critical, Tier::Elevated, Tier::Low].map(Tier::base);
        assert_eq!((low, normal, elevated, high), (0x5000_0000, 0x7800_0000, 0x9000_0000, 0xA001_0000));
        assert_eq!(tiered(high, 0), high);
        assert_eq!(tiered(high, (10 << 20) - 1), high);
        assert_eq!(tiered(high, 10 << 20), high | 1);
        assert_eq!(tiered(high, 1 << 30), high | 102);
        assert_eq!(tiered(high, u64::MAX), high | 0xFFFF);
        assert!(tiered(high, u64::MAX) < maximum);
        assert!(tiered(elevated, u64::MAX) < tiered(high, 0));
        assert!(tiered(normal, 0) < tiered(elevated, 0));
        assert!(tiered(low, u64::MAX) < normal);
        assert!(tiered(high, 800 << 20) > tiered(high, 30 << 20));
    }

    /// Staging is low, what the card writes above normal, targets and depth
    /// high, textures it only reads untouched.
    #[test]
    fn kinds_go_to_their_tiers() {
        assert_eq!(tier_of(NewMemory::UploadBuffer, 0), Some(Tier::Low));
        assert_eq!(tier_of(NewMemory::SharedBuffer, 0), Some(Tier::Low));
        assert_eq!(tier_of(NewMemory::UnorderedAccessBuffer, 0), Some(Tier::Elevated));
        assert_eq!(tier_of(NewMemory::MappedCardBuffer, 0), Some(Tier::Elevated));
        assert_eq!(tier_of(NewMemory::DepthTwin, 0), Some(Tier::Critical));
        assert_eq!(tier_of(NewMemory::DepthPlaneTwin, 0), Some(Tier::Critical));
        assert_eq!(tier_of(NewMemory::TextureBlock, 0), None);
        assert_eq!(tier_of(NewMemory::HostTexture, 0), None);
        assert_eq!(tier_of(NewMemory::HostTexture, 0x8), None, "shader resources denied, nothing else");
        assert_eq!(tier_of(NewMemory::HostTexture, 0x1), Some(Tier::Critical));
        assert_eq!(tier_of(NewMemory::HostTexture, 0x2), Some(Tier::Critical));
        assert_eq!(tier_of(NewMemory::HostTexture, 0x1 | 0x4), Some(Tier::Critical));
        assert_eq!(tier_of(NewMemory::HostTexture, 0x4), Some(Tier::Elevated));
    }
}
