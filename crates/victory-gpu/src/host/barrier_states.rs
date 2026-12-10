//! A list's states of title textures' host copies moved by the title's
//! barriers ([`HostList::transition`]), one texture at a time or several
//! under one hold of the list's lock (`VICTORY_BARRIER_FAST=1`,
//! `crate::list`'s `barrier_fast`).
//!
//! The batched form from BosequiousBohai/Native-Runtime-AMD 121d8d4 (commit
//! author recorded as "local"): texture-state bookkeeping of a barrier call
//! under one lock instead of one per barrier.

use super::*;

impl HostList {
    /// [`HostList::transition`] of each of `asked` (a title texture's host
    /// copy, looked up before, and the host state wanted) under one hold of
    /// the states lock, in order; what each gives goes onto `got`.
    pub(crate) fn transitions(
        &self,
        asked: &mut [(Option<std::sync::Arc<crate::resource::HostTexture>>, u32)],
        got: &mut Vec<Option<(&'static ID3D12Resource, u32)>>,
    ) {
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        for (copy, wanted) in asked {
            got.push(copy.take().and_then(|copy| self.transition_held(&mut states, copy, *wanted)));
        }
    }

    /// [`HostList::transition`] of host copy `copy` with the states lock
    /// held (`states`).
    pub(super) fn transition_held(
        &self,
        states: &mut States,
        copy: std::sync::Arc<crate::resource::HostTexture>,
        wanted: u32,
    ) -> Option<(&'static ID3D12Resource, u32)> {
        // SAFETY: as in `crate::resource::host_resource`; the list's states
        // hold the copy from here on.
        let texture: &'static ID3D12Resource = unsafe { &*std::ptr::from_ref(&copy.texture) };
        let wanted = legal_for(copy.flags(), wanted);
        match states.entry(std::sync::Arc::as_ptr(&copy) as usize) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((wanted, wanted, copy));
                self.state_moves.fetch_add(1, Ordering::Relaxed);
                // DEPTH_READ, NON_PIXEL_SHADER_RESOURCE, PIXEL_SHADER_RESOURCE.
                const READ_ONLY: u32 = 0x20 | 0x40 | 0x80;
                if (srv_cache() || crate::draw::tables_memo_lean()) && wanted != 0 && wanted & !READ_ONLY == 0 {
                    // (`write_epoch` stays.)
                    self.epoch.store(next_epoch(), Ordering::Relaxed);
                } else {
                    self.changed_something();
                }
                None
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let before = std::mem::replace(&mut o.get_mut().1, wanted);
                if before != wanted {
                    self.state_moves.fetch_add(1, Ordering::Relaxed);
                    self.changed_something();
                }
                (before != wanted).then_some((texture, before))
            }
        }
    }
}
