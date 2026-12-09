//! Textures at a reused address told apart (`VICTORY_VA_REUSE=1`, off by
//! default): one-frame flashes of the wrong texture on newly streamed road
//! and world surfaces upstream.
//!
//! The title places a new texture where an old one was, and writes its view
//! into a slot that showed another. Two steps of the upstream change here:
//!
//! 1. A stand-in checked ([`stands_in`]): a slot written with a view of a
//!    texture of the same description elsewhere ([`Kin::Moved`]) went on
//!    showing the old copy until the new was made, taking it for the same
//!    texture moved. With the switch it does so only while the new address
//!    holds what the old copy's smallest level held
//!    (`crate::texture::tail_key`); one of another size ([`Kin::Sized`])
//!    never stands in (the slot shows the neutral texture until its own is
//!    made, as for any other texture).
//! 2. The placed texture's identity in the spans ([`placed_identity`]): a
//!    view at the same start and end as an older one, of another texture of
//!    the same bytes (512x512 BC7 and 1024x512 BC1: 384 KiB each), made the
//!    older slots stale only if the end differed. With the switch, a
//!    description of another shape or format family makes them stale too;
//!    UNORM and sRGB views of one texture still go together.
//!
//! Not ported (yet): `HostHeap::invalidate_reused`, the made slots looked at
//! again when the head of their memory is mapped anew or a DirectStorage
//! read lands there (upstream's third step, with byte-exact queued spans).
//!
//! Line: `texture slots at a reused address (VICTORY_VA_REUSE)`, at each
//! doubling of the stand-ins looked at.
//!
//! From lobomfz/VIctory-xmem 443cac0 (Tim-van-Oudheusden): `can_stand_in`,
//! `moved_same_tail`, `placed_identity`.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{Kin, View, placed_address, texture_of};

/// Whether the switch is on (`crate::texture::tail_key::on`).
fn on() -> bool {
    crate::texture::tail_key::on()
}

/// Since the start: stand-ins of another place kept (its bytes there),
/// refused (other bytes), refused (no key known, or a level before the
/// key's shown), stand-ins of another size refused; slots made stale by a
/// texture of another identity at the same span.
pub(crate) static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// What a placed texture is, for [`super::Spans`]: its description without
/// the filler words (1 and 13), the format as its family's. All zeros with
/// the switch off (only the span tells textures apart, as before).
pub(super) fn placed_identity(resource: &[u32; 14]) -> [u32; 12] {
    if !on() {
        return [0; 12];
    }
    identity_of(resource)
}

fn identity_of(resource: &[u32; 14]) -> [u32; 12] {
    [
        resource[0],
        resource[2],
        resource[3],
        resource[4],
        resource[5],
        resource[6],
        resource[7],
        crate::resource::family(crate::resource::pc_format(resource[8])),
        resource[9],
        resource[10],
        resource[11],
        resource[12],
    ]
}

/// `n` slots were made stale by another texture at the same span.
pub(super) fn identity_stale(n: usize) {
    COUNTS[4].fetch_add(n as u64, Relaxed);
}

/// Whether the copy `old` shows may stand for `new` (of kin `kin`) until
/// `new` is made, as far as this switch says (with it off: yes).
pub(super) fn stands_in(kin: Kin, old: &View, new: &View) -> bool {
    if !on() {
        return true;
    }
    let class = match kin {
        Kin::Moved if moved_same_tail(old, new) => 0,
        Kin::Moved => 1 + usize::from(!KNOWN.with(|k| k.get())),
        Kin::Sized => 3,
        _ => return true,
    };
    COUNTS[class].fetch_add(1, Relaxed);
    let total: u64 = COUNTS[..4].iter().map(|c| c.load(Relaxed)).sum();
    if total.is_power_of_two() && total >= 16 {
        tracing::info!(
            kept = COUNTS[0].load(Relaxed),
            other_bytes = COUNTS[1].load(Relaxed),
            unknown = COUNTS[2].load(Relaxed),
            sized = COUNTS[3].load(Relaxed),
            stale_by_identity = COUNTS[4].load(Relaxed),
            "texture slots at a reused address (VICTORY_VA_REUSE): stand-ins kept for their bytes, refused for other bytes, refused unknown, refused of another size; slots made stale by another texture at the same span, since the start"
        );
    }
    class == 0
}

thread_local! {
    /// Whether the last [`moved_same_tail`] knew a key (for the counts).
    static KNOWN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the old copy's smallest level is what the new address holds now.
fn moved_same_tail(old: &View, new: &View) -> bool {
    KNOWN.with(|k| k.set(false));
    let (View::Placed(false, _, _), View::Placed(false, _, to)) = (old, new) else {
        return false;
    };
    let at = placed_address(to);
    if at == 0 {
        return false;
    }
    let Some(copy) = texture_of(old).and_then(crate::resource::made_copy) else {
        return false;
    };
    let Some(key) = crate::texture::tail_key::key(&copy.holds) else {
        return false;
    };
    // A view from a level past the key's does not show it.
    if crate::resource::first_mip(to) > key.mip {
        return false;
    }
    KNOWN.with(|k| k.set(true));
    crate::texture::tail_key::matches(at, key)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn va_reuse_identity_tells_same_size_textures_apart_and_keeps_one_family() {
        let bc7_512 = [3, 0, 0, 0, 512, 0, 512, (8 << 16) | 1, 98, 1, 0, 0x105, 0, 0];
        let bc1_1024 = [3, 0, 0, 0, 1024, 0, 512, (8 << 16) | 1, 71, 1, 0, 0x105, 0, 0];
        let bc1_1024_srgb = [3, 0, 0, 0, 1024, 0, 512, (8 << 16) | 1, 72, 1, 0, 0x105, 0, 0];
        assert_ne!(identity_of(&bc7_512), identity_of(&bc1_1024));
        assert_eq!(identity_of(&bc1_1024), identity_of(&bc1_1024_srgb));
        let mut spans = super::super::Spans::default();
        let at = 0x7_5000_0000u64;
        let end = at + 0x60000;
        assert!(spans.note_with_id(1, at, end, identity_of(&bc7_512), true).is_empty());
        assert_eq!(spans.note_with_id(2, at, end, identity_of(&bc1_1024), true), vec![1]);
        assert!(spans.note_with_id(3, at, end, identity_of(&bc1_1024_srgb), true).is_empty());
        assert_eq!(spans.slots_at(at), vec![2, 3]);
    }
}
