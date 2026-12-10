//! Small upload and shared buffers placed in blocks made once
//! (`VICTORY_SMALL_BUFFER_POOL`, on unless `0`).
// From ProjectLeonida/mandy 0a2c75d84 and b759677d8 (on by default), there
// after trustno1-coder/VIctory-NVIDIA 95509b9 (GPL-3.0), which cut upload
// and shared buffers of up to 4 MiB from pooled 64 MiB heaps.
//!
//! [`crate::host::Host::upload_buffer`] and
//! [`crate::host::Host::shared_buffer`] each made a committed resource: an
//! allocation, `MakeResident` and a mapping, and for a shared one a wait until
//! the card has the new memory ([`crate::host::mapped`]), on the thread that
//! asked (the title's threads that translate its lists, the submitting lane).
//! One of up to [`MOST`] bytes is now a placed resource in a 64 MiB heap of
//! the same kind ([`super::BLOCK`]), made resident and waited for once; the
//! buffer is one placement and one mapping (`Map` of a placed buffer in a
//! mapped heap gives its place in the heap's mapping, valid until the buffer
//! goes). It starts in the state a buffer of its own started in.
//!
//! mandy measured it (RTX 4060 Ti, Series X 1440p, walking): the list
//! threads' time making buffers 238 -> 14.5 ms a second, the frame -1.5 ms
//! (+-1.1) of 80 to 84, private memory and commit no different.
//!
//! A buffer's piece comes back when the device destroys the buffer (an object
//! of ours that the buffer holds says so, as for textures in blocks) and only
//! once every submission begun or queued by then has run, and [`crate::host`]'s
//! lag after it: the piece goes through [`crate::host::retire`] as an object
//! would. Nothing is given back into the pool from inside the device's
//! release: the piece waits in [`Small::back`] for the pool's next use. A
//! piece used before is zeroed by the CPU before it is handed out again (a
//! buffer of its own is zeros, and callers count on that).
//!
//! Commit (16 GB hosts): a block is 64 MiB of the PC's memory, so empty
//! blocks kept are [`KEPT`] on a big host, one on a small one
//! (`crate::residency::small_host_ram`) or under the commit's low line or
//! memory pressure, none under the commit floor or when commit is critical;
//! no new block is made then (a buffer is its own, as before).
//!
//! A third kind ([`CARD`], `VICTORY_CARD_PIECES=1`, `crate::shadow`): card
//! sides of title buffers' copies, in blocks of the card's own memory that no
//! CPU maps. A piece used before cannot be zeroed by the CPU there: its taker
//! is told ([`card_buffer`]) and sends the whole piece up from its CPU side.
//! From Voidopcode/Vilocity abfc5f3 and e9769b2 (Voidopcode).

use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

use super::{BLOCK, Piece, Pool, lock, now};

/// Buffers in the upload heap (write-combined for the CPU).
pub(crate) const UPLOAD: usize = 0;
/// Buffers in the PC's memory that the CPU maps write-back and shaders write.
pub(crate) const SHARED: usize = 1;
/// Buffers in the card's own memory that shaders write and no CPU maps.
pub(crate) const CARD: usize = 2;

/// The largest buffer placed in a block.
pub(crate) const MOST: u64 = 4 << 20;
/// Empty blocks of each kind kept while there is room (a big host).
pub(crate) const KEPT: usize = 2;
/// Where buffers lie in a block: whole 64 KiB, as a buffer of its own takes.
const ALIGN: u64 = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64;

/// Whether small buffers are placed in blocks (on by default;
/// `VICTORY_SMALL_BUFFER_POOL=0`: each is its own, as before; `VICTORY_AB`
/// can name it).
pub(crate) fn on() -> bool {
    crate::toggled!("VICTORY_SMALL_BUFFER_POOL")
}

/// The bytes a buffer of `size` takes in a block, if it is placed in one.
fn piece_len(size: u64) -> Option<u64> {
    let len = size.max(1).next_multiple_of(ALIGN);
    (len <= MOST).then_some(len)
}

/// Whether a buffer of `size` bytes is placed in a block (when there is
/// room: else it is its own), as [`buffer`] decides.
pub(crate) fn places(size: u64) -> bool {
    on() && piece_len(size).is_some()
}

/// How many empty blocks of each kind stay ([`room`]): none under the
/// commit floor or when commit is critical, one on a small host, under the
/// commit's low line or memory pressure, else [`KEPT`].
pub(crate) fn kept(critical: bool, low: bool, small_host: bool) -> usize {
    if critical {
        0
    } else if low || small_host {
        1
    } else {
        KEPT
    }
}

/// Whether no new block is made now: commit is short (a buffer of its own
/// takes 64 KiB, a block 64 MiB).
fn no_growth() -> bool {
    crate::commit::pressed() || crate::residency::critical_commit()
}

/// The blocks of one kind of buffer.
pub(crate) struct Small {
    kind: usize,
    pool: Mutex<Pool<ID3D12Heap>>,
    /// Pieces whose buffers went and whose submissions have run, put back in
    /// [`Small::pool`] at its next use.
    back: Mutex<Vec<Piece>>,
    /// Bytes of the pieces buffers hold now.
    held: AtomicU64,
}

impl Small {
    const fn new(kind: usize) -> Small {
        Small { kind, pool: Mutex::new(Pool::new(KEPT)), back: Mutex::new(Vec::new()), held: AtomicU64::new(0) }
    }

    /// The pool, with the pieces that came back free again.
    fn pool(&self) -> std::sync::MutexGuard<'_, Pool<ID3D12Heap>> {
        let back = std::mem::take(&mut *self.back.lock().unwrap_or_else(|e| e.into_inner()));
        let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        for piece in back {
            pool.give_at(piece, 0);
        }
        pool
    }
}

static SMALL: [Small; 3] = [Small::new(UPLOAD), Small::new(SHARED), Small::new(CARD)];

/// A buffer's piece on its way back: in its pool's [`Small::back`] when
/// dropped.
struct Back {
    small: &'static Small,
    piece: Piece,
}

impl Drop for Back {
    fn drop(&mut self) {
        self.small.back.lock().unwrap_or_else(|e| e.into_inner()).push(self.piece);
    }
}

/// What a buffer's token does when the buffer goes: its piece waits for the
/// submissions that may still read it ([`crate::host::retire`]).
fn retired(small: &'static Small, piece: Piece) {
    crate::host::retire(Back { small, piece });
}

/// The object a placed buffer holds: when the device releases it, the buffer
/// is gone.
#[repr(C)]
struct Token {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    small: &'static Small,
    piece: Piece,
    gone: fn(&'static Small, Piece),
}

struct Methods([*const (); 3]);
// SAFETY: function addresses only.
unsafe impl Sync for Methods {}

static TOKEN: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    // SAFETY: COM's arguments.
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003_u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    HRESULT(0x8000_4002_u32 as i32)
}

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    // SAFETY: one of ours, alive while a reference to it is.
    unsafe { (*this.cast::<Token>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: as above; the last reference frees the box it was made as.
    // (The device may call this on any thread, under its own locks: no lock
    // of the pool is taken here.)
    unsafe {
        let left = (*this.cast::<Token>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<Token>());
            gone.small.held.fetch_sub(gone.piece.len, Ordering::Relaxed);
            (gone.gone)(gone.small, gone.piece);
        }
        left
    }
}

/// Makes `buffer` call `gone` with its piece when the device destroys it.
/// `false`: it cannot, and the piece stays taken.
fn give_back_with(buffer: &ID3D12Resource, small: &'static Small, piece: Piece, gone: fn(&'static Small, Piece)) -> bool {
    const KEY: GUID = GUID::from_u128(0x2d7c9b4e_8f13_4a6d_b05e_91c3a7e46f28);
    let made = Box::into_raw(Box::new(Token { methods: &TOKEN.0, references: AtomicU32::new(1), small, piece, gone }));
    // SAFETY: a COM object of ours with one reference, which this takes and
    // drops at the end; the buffer takes its own.
    unsafe {
        let object = IUnknown::from_raw(made.cast());
        if buffer.SetPrivateDataInterface(&KEY, &object).is_err() {
            // Never given back: nothing is reused under a buffer that may be
            // alive.
            std::mem::forget(object);
            return false;
        }
    }
    true
}

/// The heap properties of a kind's blocks: those of its buffers of their own.
fn properties(kind: usize) -> D3D12_HEAP_PROPERTIES {
    if kind == UPLOAD {
        D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() }
    } else if kind == CARD {
        D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }
    } else {
        D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        }
    }
}

/// A block of `kind`, resident and mapped for the card; none while the PC's
/// commit is short ([`no_growth`]).
fn block(device: &ID3D12Device, kind: usize) -> Option<ID3D12Heap> {
    if no_growth() {
        return None;
    }
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: BLOCK,
        Properties: properties(kind),
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | crate::host::not_resident(),
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    if let Err(e) = unsafe { device.CreateHeap(&desc, &mut heap) } {
        crate::residency::allocation_error(&e);
        tracing::warn!(error = %e, kind, "no block of small buffers");
        return None;
    }
    let heap = heap?;
    let what = match kind {
        UPLOAD => crate::host::NewMemory::UploadBuffer,
        CARD => crate::host::NewMemory::UnorderedAccessBuffer,
        _ => crate::host::NewMemory::SharedBuffer,
    };
    if let Err(e) = crate::host::resident(device, &heap, what).and_then(|()| crate::host::mapped(device)) {
        tracing::warn!(error = %e, kind, "a block of small buffers is not resident");
        return None;
    }
    crate::host::name(&heap, || {
        match kind {
            UPLOAD => "a block of upload buffers",
            CARD => "a block of card buffers",
            _ => "a block of shared buffers",
        }
        .into()
    });
    Some(heap)
}

/// A buffer of `size` bytes of `kind` placed in a block of `small`, mapped,
/// all zeros, and its piece; `gone` is called with the piece when the device
/// destroys the buffer. `None`: too big, or the host refused. A [`CARD`]
/// buffer is not mapped (null) and is zeros only if its piece is new: see
/// [`place_again`].
fn place(device: &ID3D12Device, small: &'static Small, size: u64, gone: fn(&'static Small, Piece)) -> Option<(ID3D12Resource, *mut u8, Piece)> {
    place_again(device, small, size, gone).map(|(buffer, data, piece, _)| (buffer, data, piece))
}

/// [`place`], and whether the piece was used before (a [`CARD`] one then
/// holds what its last buffer left there).
fn place_again(
    device: &ID3D12Device,
    small: &'static Small,
    size: u64,
    gone: fn(&'static Small, Piece),
) -> Option<(ID3D12Resource, *mut u8, Piece, bool)> {
    let len = piece_len(size)?;
    let kind = small.kind;
    let (piece, heap, again) = small.pool().take(len, ALIGN, now(), || block(device, kind))?;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if kind == UPLOAD { D3D12_RESOURCE_FLAG_NONE } else { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS },
        ..Default::default()
    };
    let state = if kind == UPLOAD { D3D12_RESOURCE_STATE_GENERIC_READ } else { D3D12_RESOURCE_STATE_COMMON };
    let mut made: Option<ID3D12Resource> = None;
    let mut data = std::ptr::null_mut();
    let card = kind == CARD;
    // SAFETY: the piece is no one else's; the heap lives while a piece of it
    // is taken (and the buffer holds it too).
    let result = unsafe {
        device.CreatePlacedResource(&heap, piece.start, &desc, state, None, &mut made).and_then(|()| {
            let made = made.as_ref().ok_or_else(windows::core::Error::empty)?;
            if card { Ok(()) } else { made.Map(0, None, Some(&mut data)) }
        })
    };
    let buffer = match (result, made) {
        (Ok(()), Some(buffer)) if card || !data.is_null() => buffer,
        (result, made) => {
            if let Err(e) = result {
                tracing::warn!(error = %e, kind, size, "no small buffer placed in a block");
            }
            // Never seen by the card: free at once (the buffer, if any, goes
            // first, without a token).
            drop(made);
            small.pool().give_at(piece, 0);
            return None;
        }
    };
    if !give_back_with(&buffer, small, piece, gone) {
        return None;
    }
    small.held.fetch_add(piece.len, Ordering::Relaxed);
    if card {
        #[cfg(feature = "diagnostics")]
        crate::book::made(&buffer, || "a card buffer in a block".into());
        return Some((buffer, std::ptr::null_mut(), piece, again));
    }
    crate::wset::heap_mapped(data.cast_const().cast(), piece.len, if kind == UPLOAD { crate::wset::Heap::Upload } else { crate::wset::Heap::Shared });
    let data = data.cast::<u8>();
    if again {
        // SAFETY: the mapping holds the buffer's bytes, which are ours alone.
        unsafe { std::ptr::write_bytes(data, 0, size as usize) };
    }
    #[cfg(feature = "diagnostics")]
    crate::book::made(&buffer, || if kind == UPLOAD { "an upload buffer in a block" } else { "a shared buffer in a block" }.into());
    Some((buffer, data, piece, again))
}

/// A buffer of `size` bytes of `kind` ([`UPLOAD`], [`SHARED`]) placed in a
/// block, mapped and all zeros, if small buffers are pooled ([`on`]) and it
/// is small enough; `None`: the caller makes one of its own.
pub(crate) fn buffer(device: &ID3D12Device, kind: usize, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    if !on() || piece_len(size).is_none() {
        return None;
    }
    place(device, &SMALL[kind], size, retired).map(|(buffer, data, _)| (buffer, data))
}

/// A buffer of `size` bytes in the card's own memory that shaders write,
/// placed in a block of [`CARD`], and whether its piece was used before
/// (then it holds what the last buffer there left: the caller sends it up
/// whole); `None`: too big or no room, the caller makes one of its own.
/// The piece comes back as the others do, once the submissions that may read
/// it have run ([`crate::host::retire`]).
pub(crate) fn card_buffer(device: &ID3D12Device, size: u64) -> Option<(ID3D12Resource, bool)> {
    piece_len(size)?;
    place_again(device, &SMALL[CARD], size, retired).map(|(buffer, _, _, again)| (buffer, again))
}

/// Bytes of blocks of card buffers and of their pieces buffers hold.
pub(crate) fn card_memory() -> [u64; 2] {
    [lock(&SMALL[CARD].pool).blocks() as u64 * BLOCK, SMALL[CARD].held.load(Ordering::Relaxed)]
}

/// Makes free what came back and lets go of empty blocks past `limit` (asked
/// once a second, [`super::room`]; one at most of card buffers, which hold
/// the card's memory).
pub(crate) fn room(tick: u64, limit: usize) {
    for small in &SMALL {
        let limit = if small.kind == CARD { limit.min(1) } else { limit };
        let back = std::mem::take(&mut *small.back.lock().unwrap_or_else(|e| e.into_inner()));
        let gone = match small.pool.try_lock() {
            Ok(mut pool) => {
                for piece in back {
                    pool.give_at(piece, 0);
                }
                pool.reclaim(tick, limit, true);
                Vec::new()
            }
            Err(_) => back,
        };
        // (The pool was busy: the pieces wait for its next use.)
        small.back.lock().unwrap_or_else(|e| e.into_inner()).extend(gone);
    }
}

/// For the memory lines: bytes of blocks of upload and of shared buffers,
/// and bytes of their pieces buffers hold.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn memory() -> [u64; 4] {
    let blocks = |s: &'static Small| lock(&s.pool).blocks() as u64 * BLOCK;
    [blocks(&SMALL[UPLOAD]), blocks(&SMALL[SHARED]), SMALL[UPLOAD].held.load(Ordering::Relaxed), SMALL[SHARED].held.load(Ordering::Relaxed)]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Buffers of up to [`MOST`] take whole 64 KiB; larger ones are their own.
    #[test]
    fn small_buffers_take_whole_64_kib_up_to_the_bound() {
        assert_eq!(piece_len(0), Some(64 << 10));
        assert_eq!(piece_len(256), Some(64 << 10));
        assert_eq!(piece_len(64 << 10), Some(64 << 10));
        assert_eq!(piece_len((64 << 10) + 1), Some(128 << 10));
        assert_eq!(piece_len(MOST), Some(MOST));
        assert_eq!(piece_len(MOST + 1), None);
    }

    /// Fewer empty blocks stay on a small host and under commit pressure.
    #[test]
    fn small_buffer_blocks_kept_follow_the_host() {
        assert_eq!(kept(false, false, false), KEPT);
        assert_eq!(kept(false, false, true), 1);
        assert_eq!(kept(false, true, false), 1);
        assert_eq!(kept(true, false, false), 0);
        assert_eq!(kept(true, true, true), 0);
    }

    /// A piece comes back through its kind's queue only, is free at the
    /// pool's next use, and is used again before a new block is made; two
    /// pieces taken never overlap.
    #[test]
    fn small_pieces_come_back_through_their_queue_and_are_used_again() {
        static MINE: Small = Small::new(UPLOAD);
        let mut made = 0;
        let mut make = || {
            made += 1;
            None::<ID3D12Heap>
        };
        // (No block can be made here: the pool is given pieces of a block
        // it does not have, as a test of its bookkeeping only.)
        assert!(MINE.pool().take(64 << 10, ALIGN, 0, &mut make).is_none());
        assert_eq!(made, 1);
        let mut pool: Pool<u32> = Pool::new(KEPT);
        let (a, _, again_a) = pool.take(64 << 10, ALIGN, 0, || Some(7)).unwrap();
        let (b, _, _) = pool.take(128 << 10, ALIGN, 0, || Some(8)).unwrap();
        assert!(!again_a);
        assert_eq!(pool.blocks(), 1);
        assert!(b.start >= a.start + a.len || a.start >= b.start + b.len);
        pool.give_at(a, 0);
        let (c, _, again_c) = pool.take(64 << 10, ALIGN, 0, || Some(9)).unwrap();
        assert_eq!(c, a);
        assert!(again_c, "a piece used before is said to be, and is zeroed");
        assert_eq!(pool.blocks(), 1);
        // Back's drop puts the piece in the queue, and the pool's next use
        // takes it from there.
        drop(Back { small: &MINE, piece: a });
        assert_eq!(MINE.back.lock().unwrap().as_slice(), &[a]);
        drop(MINE.pool());
        assert!(MINE.back.lock().unwrap().is_empty());
    }

    /// On the card: an upload and a shared buffer placed in blocks start as
    /// zeros, the card copies from one into the other, and a piece that
    /// came back is placed again (zeros again) and copied into as well.
    #[test]
    fn small_buffers_are_placed_in_blocks_and_used_again_on_the_card() {
        use windows::Win32::System::Threading::{INFINITE, WaitForSingleObject};
        let Some(host) = crate::host::host() else {
            eprintln!("no D3D12 device; small buffers in blocks not tested");
            return;
        };
        if no_growth() {
            eprintln!("commit is short; small buffers in blocks not tested");
            return;
        }
        static UPLOADS: Small = Small::new(UPLOAD);
        static SHAREDS: Small = Small::new(SHARED);
        /// Back at once, as if every submission had run.
        fn at_once(small: &'static Small, piece: Piece) {
            drop(Back { small, piece });
        }
        let device = &host.device;
        // A queue, list and fence of the test's own on the host's device.
        // SAFETY: plain creation.
        let (queue, allocator, list, fence, event) = unsafe {
            let queue: ID3D12CommandQueue =
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
            list.Close().unwrap();
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let event = windows::Win32::System::Threading::CreateEventW(None, false, false, None).unwrap();
            (queue, allocator, list, fence, event)
        };
        let mut value = 0;
        let mut copy = |from: &ID3D12Resource, to: &ID3D12Resource, len: u64| {
            value += 1;
            // SAFETY: both buffers hold `len` bytes and live until the wait;
            // the list ran before (or never did) when it is reset.
            unsafe {
                allocator.Reset().unwrap();
                list.Reset(&allocator, None).unwrap();
                list.CopyBufferRegion(to, 0, from, 0, len);
                list.Close().unwrap();
                queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                queue.Signal(&fence, value).unwrap();
                fence.SetEventOnCompletion(value, event).unwrap();
                WaitForSingleObject(event, INFINITE);
            }
        };
        const LEN: u64 = 3000;
        // A first buffer in each block, so the ones tested lie past it.
        let first = place(device, &UPLOADS, 100, at_once).unwrap();
        let (up, up_data, up_piece) = place(device, &UPLOADS, LEN, at_once).unwrap();
        let (sh, sh_data, sh_piece) = place(device, &SHAREDS, LEN, at_once).unwrap();
        assert!(up_piece.start >= first.2.start + first.2.len);
        // SAFETY: the mappings hold LEN bytes each.
        unsafe {
            assert!(std::slice::from_raw_parts(up_data, LEN as usize).iter().all(|&b| b == 0));
            assert!(std::slice::from_raw_parts(sh_data, LEN as usize).iter().all(|&b| b == 0));
            for i in 0..LEN as usize {
                *up_data.add(i) = (i % 251) as u8;
            }
        }
        copy(&up, &sh, LEN);
        // SAFETY: the copy has run.
        assert!(unsafe { std::slice::from_raw_parts(sh_data, LEN as usize) }.iter().enumerate().all(|(i, &b)| b == (i % 251) as u8));
        assert_eq!(UPLOADS.held.load(Ordering::Relaxed), 2 * (64 << 10));
        drop((up, sh));
        assert_eq!(UPLOADS.held.load(Ordering::Relaxed), 64 << 10, "the buffer's token went with it");
        // The same pieces again, zeros again, and the card writes them.
        let (up, up_data, up_again) = place(device, &UPLOADS, LEN, at_once).unwrap();
        let (sh, sh_data, sh_again) = place(device, &SHAREDS, LEN, at_once).unwrap();
        assert_eq!((up_again, sh_again), (up_piece, sh_piece));
        // SAFETY: as above.
        unsafe {
            assert!(std::slice::from_raw_parts(sh_data, LEN as usize).iter().all(|&b| b == 0));
            assert!(std::slice::from_raw_parts(up_data, LEN as usize).iter().all(|&b| b == 0));
            up_data.write_bytes(0x5a, LEN as usize);
        }
        copy(&up, &sh, LEN);
        // SAFETY: the copy has run.
        assert!(unsafe { std::slice::from_raw_parts(sh_data, LEN as usize) }.iter().all(|&b| b == 0x5a));
        drop((up, sh, first));
        assert_eq!(UPLOADS.held.load(Ordering::Relaxed), 0);
        // SAFETY: the test's own event, waited on no more.
        let _ = unsafe { windows::Win32::Foundation::CloseHandle(event) };
        eprintln!("small buffers placed in blocks, copied on the card and placed again");
    }

    /// Card buffers (`VICTORY_CARD_PIECES`): placed in a block of the card's
    /// own memory, unmapped, writable by shaders; a piece that came back is
    /// said to be used before (its taker sends it up whole).
    #[test]
    fn card_buffers_are_placed_in_card_blocks_and_said_used_again() {
        let Some(host) = crate::host::host() else {
            eprintln!("no D3D12 device; card buffers in blocks not tested");
            return;
        };
        if no_growth() {
            eprintln!("commit is short; card buffers in blocks not tested");
            return;
        }
        static CARDS: Small = Small::new(CARD);
        /// Back at once, as if every submission had run.
        fn at_once(small: &'static Small, piece: Piece) {
            drop(Back { small, piece });
        }
        let (a, data, piece, again) = place_again(&host.device, &CARDS, 1000, at_once).expect("a card buffer in a block");
        assert!(data.is_null() && !again);
        let mut heap = D3D12_HEAP_PROPERTIES::default();
        // SAFETY: a live buffer; out structures of ours.
        unsafe {
            assert_eq!(a.GetDesc().Width, 1000);
            assert_eq!(a.GetDesc().Flags, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            a.GetHeapProperties(Some(&raw mut heap), None).unwrap();
        }
        assert_eq!(heap.Type, D3D12_HEAP_TYPE_DEFAULT);
        drop(a);
        let (_b, _, again_piece, again) = place_again(&host.device, &CARDS, 1000, at_once).expect("placed again");
        assert_eq!(again_piece, piece);
        assert!(again, "a card piece used before is said to be");
    }
}
