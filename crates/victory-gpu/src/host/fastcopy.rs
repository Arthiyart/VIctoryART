//! A copy queue of its own that reads pieces of title buffers back from the
//! card at once, for [`crate::gpu_owned`] (`VICTORY_GPU_RESIDENT=1`): a
//! block the card owns is pulled back when the title (or we) touch it.
//!
//! It never takes the submission lock, nor anything the submitting thread
//! holds: the pull is asked for from the exception handler, on whatever
//! thread touched the block, and waits only for the card to pass the
//! highest fence value signalled so far ([`super::SIGNALED`]), behind which
//! every list that may have written the block was sent.
//!
//! From RedLightDOWN/VIvidia 0c14ae5eff (`FastCopy`), adapted.

use super::*;

/// The queue, its list, fence and event, and a read-back buffer kept mapped.
struct FastCopy {
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    event: HANDLE,
    seq: u64,
    readback: Option<(ID3D12Resource, *mut u8, u64)>,
}

// SAFETY: used only under `FAST_COPY`'s lock; the mapped pointer is the
// read-back buffer's, which `FastCopy` owns.
unsafe impl Send for FastCopy {}

static FAST_COPY: OnceLock<Mutex<Option<FastCopy>>> = OnceLock::new();

impl Host {
    fn fast_copy(&self) -> &Mutex<Option<FastCopy>> {
        FAST_COPY.get_or_init(|| {
            // SAFETY: plain object creation on a live device.
            let made = unsafe {
                (|| -> windows::core::Result<FastCopy> {
                    let queue: ID3D12CommandQueue = self.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_COPY,
                        Priority: D3D12_COMMAND_QUEUE_PRIORITY_NORMAL.0,
                        Flags: D3D12_COMMAND_QUEUE_FLAG_NONE,
                        NodeMask: 0,
                    })?;
                    let allocator: ID3D12CommandAllocator = self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
                    let list: ID3D12GraphicsCommandList =
                        self.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
                    list.Close()?;
                    let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
                    let event = CreateEventW(None, false, false, None)?;
                    name(&queue, || "victory: blocks the card owns, pulled back".into());
                    Ok(FastCopy { queue, allocator, list, fence, event, seq: 0, readback: None })
                })()
            };
            match made {
                Ok(fc) => Mutex::new(Some(fc)),
                Err(e) => {
                    tracing::warn!(error = %e, "no copy queue to pull back blocks the card owns (VICTORY_GPU_RESIDENT)");
                    Mutex::new(None)
                }
            }
        })
    }

    /// Reads `piece` bytes at each of `offsets` of `buffer` into `out` (one
    /// after the other), on the queue of its own, behind the highest fence
    /// value signalled so far. Whether all of it came.
    pub(crate) fn pull_back(&self, buffer: &ID3D12Resource, offsets: &[u64], piece: usize, out: &mut [u8]) -> bool {
        const MOST: usize = 8 << 20;
        if offsets.is_empty() || piece == 0 {
            return true;
        }
        if out.len() < offsets.len() * piece {
            return false;
        }
        let per = (MOST / piece).max(1);
        let wait = SIGNALED.load(Ordering::Acquire);
        let mut guard = self.fast_copy().lock().unwrap_or_else(|e| e.into_inner());
        let Some(fc) = guard.as_mut() else {
            return false;
        };
        for (n, chunk) in offsets.chunks(per).enumerate() {
            let bytes = chunk.len() * piece;
            let need = (bytes as u64).next_multiple_of(64 << 10).max(256 << 10);
            if fc.readback.as_ref().is_none_or(|b| b.2 < need) {
                fc.readback = None;
                let made = self.read_back_buffer(need).and_then(|buffer| {
                    let mut at = std::ptr::null_mut();
                    // SAFETY: a read-back buffer, mapped for as long as it is kept.
                    unsafe { buffer.Map(0, None, Some(&mut at)) }.ok()?;
                    Some((buffer, at.cast::<u8>(), need))
                });
                fc.readback = made;
            }
            let Some((rb, rb_at, _)) = fc.readback.as_ref() else {
                return false;
            };
            let rb_at = *rb_at;
            // SAFETY: under the lock; live buffers, the read-back one holds
            // `bytes` or more.
            let done = unsafe {
                (|| -> windows::core::Result<()> {
                    if n == 0 && wait > 0 && self.fence.GetCompletedValue() < wait {
                        fc.queue.Wait(&self.fence, wait)?;
                    }
                    fc.allocator.Reset()?;
                    fc.list.Reset(&fc.allocator, None)?;
                    for (i, &offset) in chunk.iter().enumerate() {
                        fc.list.CopyBufferRegion(rb, (i * piece) as u64, buffer, offset, piece as u64);
                    }
                    fc.list.Close()?;
                    fc.queue.ExecuteCommandLists(&[Some(fc.list.cast()?)]);
                    fc.seq += 1;
                    fc.queue.Signal(&fc.fence, fc.seq)?;
                    super::hostfix::sent(&fc.fence, fc.seq);
                    if fc.fence.GetCompletedValue() < fc.seq {
                        fc.fence.SetEventOnCompletion(fc.seq, fc.event)?;
                        WaitForSingleObject(fc.event, INFINITE);
                    }
                    std::ptr::copy_nonoverlapping(rb_at, out.as_mut_ptr().add(n * per * piece), bytes);
                    Ok(())
                })()
            };
            if let Err(e) = done {
                tracing::warn!(error = %e, pieces = chunk.len(), "a pull back of blocks the card owns failed (VICTORY_GPU_RESIDENT)");
                return false;
            }
        }
        true
    }
}
