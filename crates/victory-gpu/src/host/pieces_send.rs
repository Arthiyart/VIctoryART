//! The pieces' bytes up (`VICTORY_PIECES=1`, `crate::pieces`): ahead of each submission's lists,
//! under the submission lock, the copies the makings since the last submission queued are sent on
//! the queue the lists run on, which runs them first. From TrustNo1/Darner 99d6074 (Lucid,
//! `Host::pieces_send`), after CNF-Larp (recklessfish), which sends them on a copy queue behind a
//! fence; here one queue keeps the order.
//!
//! Why a list cannot read a piece before its bytes: the title names a piece only after its making
//! queued the copy (the making returns to the title after that), so it submits the list after
//! that, and this submission's take (or an earlier one's) holds the copy.

use std::sync::Mutex;
use std::sync::atomic::Ordering;

use windows::Win32::Graphics::Direct3D12::{ID3D12CommandAllocator, ID3D12GraphicsCommandList};
use windows::core::Interface;

use super::Host;

/// Our lists of copies up, with the submission each went ahead of: one whose submission has
/// finished is used again.
static LISTS: Mutex<Vec<(u64, ID3D12CommandAllocator, ID3D12GraphicsCommandList)>> = Mutex::new(Vec::new());

/// Sends the copies waiting ahead of submission `number`; nothing while pieces are off or nothing
/// waits.
pub(super) fn send(host: &Host, number: u64) {
    if !crate::pieces::on() {
        return;
    }
    let copies = crate::pieces::take();
    if copies.is_empty() {
        return;
    }
    let finished = super::FINISHED.load(Ordering::Acquire);
    let free = {
        let mut lists = LISTS.lock().unwrap_or_else(|e| e.into_inner());
        lists.iter().position(|l| l.0 <= finished).map(|i| lists.swap_remove(i))
    };
    let made = match free {
        Some((_, allocator, list)) => Some((allocator, list)),
        None => host.make_prelude(),
    };
    let Some((allocator, list)) = made else {
        lost(copies.len());
        return;
    };
    // SAFETY: an allocator no list of the card uses any more (its submission finished) or a new
    // one; live buffers and ranges inside them (cut by `crate::pieces`).
    let sent = unsafe {
        (|| -> windows::core::Result<()> {
            allocator.Reset()?;
            list.Reset(&allocator, None)?;
            for c in &copies {
                list.CopyBufferRegion(&c.to, c.at, &c.from, c.offset, c.len);
            }
            list.Close()?;
            host.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
            Ok(())
        })()
    };
    match sent {
        Ok(()) => {
            host.card_sent();
            crate::pieces::sent(&copies);
            LISTS.lock().unwrap_or_else(|e| e.into_inner()).push((number, allocator, list));
        }
        Err(e) => {
            tracing::warn!(error = %e, "pieces: their copies up could not be sent");
            lost(copies.len());
        }
    }
    // Sources and destinations kept until this submission, behind the copies, has finished.
    super::retire(copies);
}

/// Copies that did not go up (no list): said once, the pieces read what their buffer holds.
fn lost(n: usize) {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| tracing::warn!("pieces: no host list for their copies up; {n} copies lost (said once)"));
}
