//! First uploads of textures picked by index on a copy queue of their own
//! (`VICTORY_UPLOAD_AHEAD`): read, detiled and copied by threads of ours as
//! soon as the texture pass has made them, and the slots that wait for them
//! shown when the copy has run. Recorded into the pass's list, as every other
//! upload is, the copy ran with the frame that needs it, so a slot that shows
//! its texture only after its upload ([`crate::descriptor::host::show_after`])
//! was black or grey in that frame, and in the next.
//!
//! Only a texture that no list has used is taken: made in the last second,
//! in the common state, and never asked for an upload before
//! ([`crate::resource::HostTexture::ahead`]). It stays in the common state
//! (a copy queue's copies leave it there), from which the card's shaders read
//! it as any texture.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use super::Staging;
use crate::object::This;
use crate::resource::HostTexture;

/// [`HostTexture::ahead`]: no upload was asked for yet; one is on its way
/// here; it has run; one was recorded into a list.
pub(crate) const NONE: u8 = 0;
const PENDING: u8 = 1;
const DONE: u8 = 2;
pub(crate) const LISTED: u8 = 3;

/// Bytes of title memory on their way at most: past it uploads go into the
/// lists, as before.
const MOST: u64 = 96 << 20;
/// Bytes and textures of one submission at most.
const BATCH: (u64, usize) = (16 << 20, 64);

/// Whether the uploads ahead are wider (`VICTORY_AHEAD_WIDE=1`; off): four
/// threads in place of two, submissions of 24 MiB and 128 textures in place
/// of 16 MiB and 64, and with 32 GiB of RAM or less 64 MiB on their way in
/// place of 32 (16 MiB while commit is short, `VICTORY_RESIDENCY=1`). For a
/// backlog of tens of thousands of first uploads (Series X tier: 57,000 to
/// 79,000 slots due, runs x1-x4).
// From vix0e0e/VIctory-LITE f702b8022 (texture/ahead.rs: 4 workers, 24 MiB /
// 128-texture batches, 64 MiB in flight).
fn wide() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_AHEAD_WIDE"))
}

/// [`wide`]'s threads, bytes and textures of a submission.
fn shape(wide: bool) -> (usize, (u64, usize)) {
    if wide { (4, (24 << 20, 128)) } else { (2, BATCH) }
}

/// Bytes on their way at most: `wide`, commit `critical`, `limited` RAM.
fn most_on_the_way(wide: bool, critical: bool, limited: bool) -> u64 {
    match (wide, critical, limited) {
        (true, true, _) => 16 << 20,
        (true, false, true) => 64 << 20,
        (false, _, true) => 32 << 20,
        (_, _, false) => MOST,
    }
}

/// Whether it is on (`VICTORY_UPLOAD_AHEAD`; off).
pub(crate) fn on() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_UPLOAD_AHEAD") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_UPLOAD_AHEAD").is_some_and(|v| v != "0"))
}

/// An upload on its way.
pub(crate) struct Job {
    staging: Arc<Staging>,
    copy: Arc<HostTexture>,
    asked: std::time::Instant,
    /// What to do when it is over, told whether the copy ran; `None`: it is.
    then: Mutex<Option<Vec<Box<dyn FnOnce(bool) + Send>>>>,
    /// Whether the copy ran, once it is over ([`finish`]).
    ran: std::sync::atomic::AtomicBool,
}

impl Job {
    /// Calls `f` when the job is over, with whether the copy ran: now if it
    /// is. (Told it did not, a slot waiting to show the texture must not
    /// show the host copy, which is still empty: it is due again instead.)
    pub(crate) fn then(&self, f: impl FnOnce(bool) + Send + 'static) {
        let mut then = self.then.lock().unwrap_or_else(|e| e.into_inner());
        match then.as_mut() {
            Some(then) => then.push(Box::new(f)),
            None => {
                drop(then);
                f(self.ran.load(Relaxed));
            }
        }
    }
}

/// What a texture asked for here gets.
pub(crate) enum Taken {
    /// A job of its own, to be [`send`] once what follows it is added.
    New(Arc<Job>),
    /// One already on its way, or that has run.
    Known(Arc<Job>),
}

static QUEUE: (Mutex<VecDeque<Arc<Job>>>, Condvar) = (Mutex::new(VecDeque::new()), Condvar::new());
/// Those on their way, by host copy ([`HostTexture::serial`]).
static ON_THEIR_WAY: Mutex<Vec<(u64, Arc<Job>)>> = Mutex::new(Vec::new());
static LANDED: Condvar = Condvar::new();
static BYTES: AtomicU64 = AtomicU64::new(0);
/// Since the start: uploads, bytes, microseconds from the asking until the
/// copy had run, the longest; askings turned down; waits of lists; those that
/// ran after a list had taken the staging buffer ([`mark_ran`]).
static STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Takes the first upload of `resource`'s levels from `first` on, `there` of
/// whose bytes are mapped (`u64::MAX`: not known). `None`: the list's.
pub(crate) fn take(resource: This, first: u32, there: u64) -> Option<Taken> {
    if on() { claim(resource, first, there) } else { None }
}

fn claim(resource: This, first: u32, there: u64) -> Option<Taken> {
    workers()?;
    let turned_down = || {
        STATS[4].fetch_add(1, Relaxed);
        None
    };
    let copy = crate::resource::host_copy(resource)?;
    if copy.ahead.load(Relaxed) == PENDING {
        let way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
        return way.iter().find(|(serial, _)| *serial == copy.serial).map(|(_, job)| Taken::Known(job.clone()));
    }
    // (`VICTORY_RESIDENCY=1`: less on its way with 32 GiB of RAM or less,
    // none while commit is short.)
    let most = most_on_the_way(wide(), wide() && crate::residency::critical_commit(), crate::residency::limited_host_ram());
    if !crate::residency::allow_staging_growth(false)
        || BYTES.load(Relaxed) >= most
        || copy.flags() & 0x7 != 0
        || copy.state.load(Relaxed) != 0
        || copy.grown.load(Relaxed)
        || copy.tiled.is_some()
        || copy.holds.lock().unwrap_or_else(|e| e.into_inner()).is_some()
        || !crate::pool::fresh(&copy.texture)
        || super::host_wrote(resource as usize)
        // (One made over such a texture takes its texels in the list,
        // `super::inherit`.)
        || super::heir(resource as usize)
        || crate::resource::has_alias(resource)
    {
        return turned_down();
    }
    if copy.ahead.compare_exchange(NONE, PENDING, Relaxed, Relaxed).is_err() {
        return turned_down();
    }
    super::PICKING.set(Some(there));
    let staging = super::staging(resource, &copy, first);
    super::PICKING.set(None);
    let Some(staging) = staging.filter(|s| {
        !s.on_demand && s.first == s.level0 && !s.uploaded.load(Relaxed) && s.once.load(Relaxed)
    }) else {
        copy.ahead.store(LISTED, Relaxed);
        return turned_down();
    };
    if super::no_wait() && super::fill_unlocked() {
        staging.expected.store(if there == u64::MAX { super::mapped_bytes(staging.memory, staging.read) } else { there }, Relaxed);
    }
    let job = Arc::new(Job {
        staging,
        copy,
        asked: std::time::Instant::now(),
        then: Mutex::new(Some(Vec::new())),
        ran: std::sync::atomic::AtomicBool::new(false),
    });
    BYTES.fetch_add(job.staging.read as u64, Relaxed);
    ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner()).push((job.copy.serial, job.clone()));
    Some(Taken::New(job))
}

/// Sends a job of [`take`] on its way.
pub(crate) fn send(job: &Arc<Job>) {
    QUEUE.0.lock().unwrap_or_else(|e| e.into_inner()).push_back(job.clone());
    QUEUE.1.notify_one();
}

/// A list is about to record an upload into `copy`: one on its way here runs
/// first, and no other is taken after it.
pub(crate) fn listed(copy: &HostTexture) {
    if copy.ahead.compare_exchange(NONE, LISTED, Relaxed, Relaxed) != Err(PENDING) {
        return;
    }
    STATS[5].fetch_add(1, Relaxed);
    let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
    let started = std::time::Instant::now();
    while way.iter().any(|(serial, _)| *serial == copy.serial) && started.elapsed().as_millis() < 1000 {
        way = LANDED.wait_timeout(way, std::time::Duration::from_millis(50)).unwrap_or_else(|e| e.into_inner()).0;
    }
}

/// The copy queue and its threads, made on first use.
fn workers() -> Option<&'static ID3D12CommandQueue> {
    /// Free-threaded.
    struct Queue(ID3D12CommandQueue);
    // SAFETY: a command queue is free-threaded.
    unsafe impl Send for Queue {}
    // SAFETY: as above.
    unsafe impl Sync for Queue {}
    static WORKERS: OnceLock<Option<Queue>> = OnceLock::new();
    WORKERS
        .get_or_init(|| {
            let host = crate::host::host()?;
            // SAFETY: plain object creation.
            let queue: ID3D12CommandQueue = unsafe {
                host.device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_COPY,
                        ..Default::default()
                    })
                    .ok()?
            };
            for n in 0..shape(wide()).0 {
                let worker = Worker::new(&host.device, queue.clone()).ok()?;
                std::thread::Builder::new().name(format!("uploads ahead {n}")).spawn(move || worker.work()).ok()?;
            }
            Some(Queue(queue))
        })
        .as_ref()
        .map(|q| &q.0)
}

struct Worker {
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
}

// SAFETY: a worker's objects are its thread's own; the queue is free-threaded.
unsafe impl Send for Worker {}

impl Worker {
    fn new(device: &ID3D12Device, queue: ID3D12CommandQueue) -> windows::core::Result<Worker> {
        // SAFETY: plain object creation.
        unsafe {
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
            list.Close()?;
            Ok(Worker { queue, allocator, list, fence: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? })
        }
    }

    fn work(self) {
        let mut value = 0;
        loop {
            let mut jobs = Vec::new();
            {
                let mut queue = QUEUE.0.lock().unwrap_or_else(|e| e.into_inner());
                while queue.is_empty() {
                    queue = QUEUE.1.wait(queue).unwrap_or_else(|e| e.into_inner());
                }
                let mut bytes = 0;
                let batch = shape(wide()).1;
                while bytes < batch.0 && jobs.len() < batch.1
                    && let Some(job) = queue.pop_front()
                {
                    bytes += job.staging.read as u64;
                    jobs.push(job);
                }
            }
            value += 1;
            let ran = match self.copy(&jobs, value) {
                Ok(()) => true,
                Err(e) => {
                    // (Out of memory: the lists' uploads hold off a moment
                    // too, `crate::residency`.)
                    crate::residency::allocation_error(&e);
                    tracing::warn!(error = %e, textures = jobs.len(), "uploads ahead did not run: left to the lists");
                    false
                }
            };
            finish(jobs, ran);
        }
    }

    fn copy(&self, jobs: &[Arc<Job>], value: u64) -> windows::core::Result<()> {
        for job in jobs {
            job.staging.refresh();
        }
        // SAFETY: this worker's allocator and list, whose last submission has
        // run; the jobs hold what the list names until after the wait.
        unsafe {
            self.allocator.Reset()?;
            self.list.Reset(&self.allocator, None)?;
            for job in jobs {
                job.record(&self.list);
            }
            self.list.Close()?;
            self.queue.ExecuteCommandLists(&[Some(self.list.cast()?)]);
            self.queue.Signal(&self.fence, value)?;
            // (Without an event: this waits.)
            self.fence.SetEventOnCompletion(value, windows::Win32::Foundation::HANDLE::default())?;
        }
        Ok(())
    }
}

impl Job {
    /// # Safety
    /// `list` is an open copy list, and the job lives until it has run.
    unsafe fn record(&self, list: &ID3D12GraphicsCommandList) {
        let (s, texture) = (&self.staging, &self.copy.texture);
        // (Never without bytes: a job is taken only for a staging buffer not
        // uploaded yet, whose bytes `VICTORY_STAGING_FREE` keeps. Were they
        // gone all the same: nothing copied, and not marked clean when the
        // job is over, [`mark_ran`].)
        let Some(bytes) = s.bytes_now() else {
            s.once.store(false, Relaxed);
            super::after_upload::missed(s);
            return;
        };
        for (i, footprint) in s.footprints.iter().enumerate() {
            let to = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: a borrowed pointer the location never releases.
                pResource: unsafe { std::mem::transmute_copy(texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: s.first - s.level0 + i as u32 },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(&bytes.buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: bytes.base + footprint.Offset, ..*footprint },
                },
            };
            // SAFETY: the caller's.
            unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        }
    }
}

/// The jobs are over: their copies have run if `ran`.
///
/// Not run (the allocator's or the list's reset, its closing or the signal
/// failed: out of memory, mostly), the host copies are as empty as they
/// were. They were marked filled all the same: the staging buffer uploaded,
/// the host copy holding the title's bytes (`texture::unchanged`) and filled
/// here (`there`), so the texture pass took each slot for up to date and the
/// texture stayed black until the title wrote it again. Now nothing is
/// marked, the host copy is the lists' (`LISTED`: a list's upload records
/// it, and no other is taken here), and the slots that waited are due again
/// (`HostHeap::texture_slot_show_ahead`).
///
/// Run, the staging buffer is marked uploaded and clean only while it is
/// still this upload's alone (`once`), under its `last` lock. A list whose
/// [`listed`] gave up waiting (a second) keeps the staging buffer
/// (`once = false`) and refreshes it under that lock at its submission: a
/// change detiled then (`dirty`) was wiped here when this upload ran later,
/// and the lists took the host copy for up to date and skipped the newer
/// texels until the title wrote the texture again. Exact, so not behind a
/// switch: the marks are dropped only for a staging buffer a list has taken,
/// where that list records its own upload and marks it at submission (at
/// worst one upload more); `once` still set, no refresh has detiled since
/// this upload's (a refresh with `once` set and a hash returns at once), and
/// one after it waits for the lock and sets `dirty` after the marks.
// From TrustNo1/Darner cc3a00d150 (tyr0nsur, PR #104) and ProjectLeonida/mandy
// d7ffd88c37 (OreoFR, D3D12-AHEAD-KEEP-PENDING-REFRESH).
fn finish(jobs: Vec<Arc<Job>>, ran: bool) {
    for job in &jobs {
        if ran && mark_ran(&job.staging) {
            job.staging.count();
        }
        job.copy.ahead.store(if ran { DONE } else { LISTED }, Relaxed);
        job.ran.store(ran, Relaxed);
        BYTES.fetch_sub(job.staging.read as u64, Relaxed);
    }
    {
        let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
        way.retain(|(serial, _)| !jobs.iter().any(|job| job.copy.serial == *serial));
        LANDED.notify_all();
    }
    for job in jobs.iter().filter(|_| !ran) {
        let then = job.then.lock().unwrap_or_else(|e| e.into_inner()).take();
        for f in then.into_iter().flatten() {
            f(false);
        }
    }
    for job in jobs.iter().filter(|_| ran) {
        let us = job.asked.elapsed().as_micros() as u64;
        let n = STATS[0].fetch_add(1, Relaxed) + 1;
        let bytes = STATS[1].fetch_add(job.staging.read as u64, Relaxed) + job.staging.read as u64;
        let all = STATS[2].fetch_add(us, Relaxed) + us;
        let most = STATS[3].fetch_max(us, Relaxed).max(us);
        if n == 1 || n.is_multiple_of(5000) {
            tracing::info!(
                "textures uploaded ahead of the lists (VICTORY_UPLOAD_AHEAD=1), since the start: {n}, {} MB, {:.1} ms from the asking until they were there, the longest {:.0}; {} turned down, {} waited for by lists",
                bytes >> 20,
                all as f64 / n as f64 / 1e3,
                most as f64 / 1e3,
                STATS[4].load(Relaxed),
                STATS[5].load(Relaxed)
            );
        }
        let then = job.then.lock().unwrap_or_else(|e| e.into_inner()).take();
        for f in then.into_iter().flatten() {
            f(true);
        }
    }
    crate::descriptor::host::flip_now();
}

/// Marks `staging` uploaded and clean, and the host copy holding what it was
/// detiled from, if it is still an upload's alone ([`finish`]); whether it
/// did. Counted when not (`STATS[6]`).
fn mark_ran(staging: &Staging) -> bool {
    let last = staging.last.lock().unwrap_or_else(|e| e.into_inner());
    if !staging.once.load(Relaxed) {
        drop(last);
        let n = STATS[6].fetch_add(1, Relaxed) + 1;
        if n == 1 || n.is_multiple_of(100) {
            tracing::info!(
                "uploads ahead that ran after a list had taken the texture (VICTORY_UPLOAD_AHEAD=1), since the start: {n}; the list's refresh kept, not marked clean"
            );
        }
        return false;
    }
    staging.uploaded.store(true, Relaxed);
    staging.dirty.store(false, Relaxed);
    staging.note_held_with(&last);
    true
}

/// Whether `resource`'s host copy was filled here: no list still brings what
/// it shows.
pub(crate) fn there(resource: This) -> bool {
    crate::resource::made_copy(resource).is_some_and(|copy| copy.ahead.load(Relaxed) == DONE)
}

/// The state of [`HostTexture::ahead`] of a new host copy.
pub(crate) fn fresh() -> AtomicU8 {
    AtomicU8::new(NONE)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `VICTORY_AHEAD_WIDE`: the shape and the bytes on their way, wide or
    /// not (from vix0e0e/VIctory-LITE f702b8022).
    #[test]
    fn wide_uploads_ahead_take_more_threads_and_bytes() {
        assert_eq!(shape(false), (2, (16 << 20, 64)));
        assert_eq!(shape(true), (4, (24 << 20, 128)));
        assert_eq!(most_on_the_way(false, false, true), 32 << 20);
        assert_eq!(most_on_the_way(false, true, true), 32 << 20);
        assert_eq!(most_on_the_way(false, false, false), MOST);
        assert_eq!(most_on_the_way(true, false, true), 64 << 20);
        assert_eq!(most_on_the_way(true, true, true), 16 << 20);
        assert_eq!(most_on_the_way(true, false, false), MOST);
    }

    /// The texels of a placed texture arrive by the copy queue, all levels of
    /// them, and what waits for them is called then; a second asking finds the
    /// first on its way, and a later one is the list's.
    #[test]
    fn a_placed_texture_is_filled_ahead_of_the_lists() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let Some(host) = crate::host::host() else { return };
        // 256x256 BC7, nine levels.
        let desc = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = crate::resource::placed_bytes(&desc).unwrap() as usize;
        // SAFETY: memory of our own that stays.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        // SAFETY: as above.
        unsafe { (0..whole).for_each(|i| at.add(i).write((i * 13 + i / 509) as u8)) };
        let texture = crate::resource::texture_at(at as u64, &desc).unwrap();
        crate::resource::want_level(texture, 0);
        let copy = crate::resource::host_copy(texture).unwrap();
        if !crate::pool::fresh(&copy.texture) {
            return;
        }
        assert!(!there(texture));
        let Some(Taken::New(job)) = claim(texture, 0, u64::MAX) else { panic!("not taken") };
        let (told, heard) = std::sync::mpsc::channel();
        let also = told.clone();
        let Some(Taken::Known(same)) = claim(texture, 0, u64::MAX) else { panic!("not known") };
        assert!(Arc::ptr_eq(&job, &same));
        job.then(move |ran| told.send((1, ran)).unwrap());
        same.then(move |ran| also.send((2, ran)).unwrap());
        send(&job);
        let wait = std::time::Duration::from_secs(20);
        assert_eq!((heard.recv_timeout(wait), heard.recv_timeout(wait)), (Ok((1, true)), Ok((2, true))));
        assert!(there(texture) && claim(texture, 0, u64::MAX).is_none());
        // Level 0 as the card has it, and as the layout says.
        let layout = crate::resource::texture_memory(texture)
            .and_then(|(_, d)| crate::resource::texture_layout(&d).map(|t| t.planes[0].layout.clone()))
            .unwrap();
        let (pitch, rows) = (1024usize, 64usize);
        let mut expected = vec![0u8; pitch * rows];
        // SAFETY: the memory above.
        let tiled = unsafe { std::slice::from_raw_parts(at, whole) };
        layout.detile(tiled, 0, 0, &mut expected, pitch, pitch * rows).unwrap();
        let back = host.read_back_buffer((pitch * rows) as u64).unwrap();
        let list = host.new_list().unwrap();
        list.close();
        list.reset();
        let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(98),
                Width: 256,
                Height: 256,
                Depth: 1,
                RowPitch: pitch as u32,
            },
        };
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(&back) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(&copy.texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        // SAFETY: an open list, live resources; the mapping spans the buffer.
        unsafe {
            list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            list.close();
            host.execute(&[&list]);
            let mut data = std::ptr::null_mut();
            back.Map(0, None, Some(&mut data)).unwrap();
            let seen = std::slice::from_raw_parts(data.cast::<u8>(), pitch * rows);
            assert!(seen == expected.as_slice(), "level 0's blocks");
            back.Unmap(0, None);
        }
    }

    /// `VICTORY_STAGING_FREE`: once the upload ran, the staging buffer's
    /// bytes go (uploaded, clean, quiet) while what its check knows stays; a
    /// change of the title's memory then detiles into bytes made again, which
    /// hold exactly the new texels, and leaves the texture dirty for the next
    /// list. Dirty, never uploaded, or levels on demand: they stay.
    #[test]
    fn staging_free_bytes_go_after_the_upload_and_come_back_exact() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        if crate::host::host().is_none() {
            return;
        }
        // 128x128 BC7, one level.
        let desc = [3u32, 0, 0, 0, 128, 0, 128, 0x1_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = crate::resource::placed_bytes(&desc).unwrap() as usize;
        // SAFETY: memory of our own that stays.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        // SAFETY: as above.
        unsafe { (0..whole).for_each(|i| at.add(i).write((i * 3 + 17) as u8)) };
        let texture = crate::resource::texture_at(at as u64, &desc).unwrap();
        crate::resource::want_level(texture, 0);
        let copy = crate::resource::host_copy(texture).unwrap();
        if !crate::pool::fresh(&copy.texture) {
            return;
        }
        let Some(Taken::New(job)) = claim(texture, 0, u64::MAX) else { panic!("not taken") };
        let s = job.staging.clone();
        // Not uploaded yet: the bytes stay, quiet or not.
        assert_eq!(s.let_go_bytes_if(true), None);
        let (told, heard) = std::sync::mpsc::channel();
        job.then(move |ran| told.send(ran).unwrap());
        send(&job);
        assert_eq!(heard.recv_timeout(std::time::Duration::from_secs(20)), Ok(true));
        assert!(s.uploaded.load(Relaxed) && !s.dirty.load(Relaxed));
        // Detiled into lately: they stay.
        assert_eq!(s.let_go_bytes_if(false), None);
        let len = s.held_bytes();
        assert!(len > 0);
        assert_eq!(s.let_go_bytes_if(true), Some(len));
        assert!(s.bytes_now().is_none() && s.held_bytes() == 0);
        assert_eq!(s.let_go_bytes_if(true), None, "nothing left to let go");
        // A list keeps it from here on (`once` off), and the title writes it.
        s.once.store(false, Relaxed);
        // SAFETY: the memory above.
        unsafe { (0..whole).for_each(|i| at.add(i).write((i * 5 + 1) as u8)) };
        s.refresh();
        let bytes = s.bytes_now().expect("made again by the detiling");
        assert!(s.dirty.load(Relaxed), "the next list uploads it");
        assert_eq!(s.let_go_bytes_if(true), None, "dirty: they stay");
        let layout = crate::resource::texture_memory(texture)
            .and_then(|(_, d)| crate::resource::texture_layout(&d).map(|t| t.planes[0].layout.clone()))
            .unwrap();
        let f = s.footprints[0];
        let (pitch, rows) = (f.Footprint.RowPitch as usize, s.rows[0] as usize);
        let mut expected = vec![0u8; pitch * rows];
        // SAFETY: the memory above.
        let tiled = unsafe { std::slice::from_raw_parts(at, whole) };
        layout.detile(tiled, 0, 0, &mut expected, pitch, pitch * rows).unwrap();
        // SAFETY: the mapped staging buffer's first subresource.
        let seen = unsafe { std::slice::from_raw_parts(bytes.data.add(f.Offset as usize), pitch * rows) };
        assert!(seen == expected.as_slice(), "the bytes made again hold the new texels");
    }

    /// A job whose copy did not run marks nothing filled: the host copy is
    /// not "there", holds none of the title's bytes, is the lists' from then
    /// on, and what waited for it (and waits later) is told it did not run.
    #[test]
    fn a_job_that_did_not_run_leaves_the_texture_to_the_lists() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        if crate::host::host().is_none() {
            return;
        }
        // 128x128 BC7, one level.
        let desc = [3u32, 0, 0, 0, 128, 0, 128, 0x1_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = crate::resource::placed_bytes(&desc).unwrap() as usize;
        // SAFETY: memory of our own that stays.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        // SAFETY: as above.
        unsafe { (0..whole).for_each(|i| at.add(i).write((i * 7 + 3) as u8)) };
        let texture = crate::resource::texture_at(at as u64, &desc).unwrap();
        crate::resource::want_level(texture, 0);
        let copy = crate::resource::host_copy(texture).unwrap();
        if !crate::pool::fresh(&copy.texture) {
            return;
        }
        let Some(Taken::New(job)) = claim(texture, 0, u64::MAX) else { panic!("not taken") };
        let (told, heard) = std::sync::mpsc::channel();
        let later = told.clone();
        job.then(move |ran| told.send(ran).unwrap());
        // (Not sent: over as a submission that failed would leave it.)
        finish(vec![job.clone()], false);
        job.then(move |ran| later.send(ran).unwrap());
        assert_eq!((heard.try_recv(), heard.try_recv()), (Ok(false), Ok(false)));
        assert!(!there(texture));
        assert_eq!(copy.ahead.load(Relaxed), LISTED);
        assert!(copy.holds.lock().unwrap().is_none());
        assert!(!job.staging.uploaded.load(Relaxed));
        assert!(!ON_THEIR_WAY.lock().unwrap().iter().any(|(serial, _)| *serial == copy.serial));
        assert!(claim(texture, 0, u64::MAX).is_none());
    }

    /// From TrustNo1/Darner cc3a00d150 / ProjectLeonida/mandy d7ffd88c37: an
    /// upload ahead that is over only after a list gave up waiting for it,
    /// took the staging buffer (`once` cleared) and detiled a newer change
    /// (`dirty`), leaves that change to the list: neither uploaded nor clean.
    /// One still the upload's alone is marked both.
    #[test]
    fn a_late_upload_ahead_keeps_a_lists_newer_refresh() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        if crate::host::host().is_none() {
            return;
        }
        let mut jobs = Vec::new();
        for fill in [5usize, 11] {
            // 128x128 BC7, one level.
            let desc = [3u32, 0, 0, 0, 128, 0, 128, 0x1_0001, 98, 1, 0, 0x105, 0, 0];
            let whole = crate::resource::placed_bytes(&desc).unwrap() as usize;
            // SAFETY: memory of our own that stays.
            let at = unsafe { VirtualAlloc(std::ptr::null(), whole, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
            // SAFETY: as above.
            unsafe { (0..whole).for_each(|i| at.add(i).write((i * fill + 1) as u8)) };
            let texture = crate::resource::texture_at(at as u64, &desc).unwrap();
            crate::resource::want_level(texture, 0);
            let copy = crate::resource::host_copy(texture).unwrap();
            if !crate::pool::fresh(&copy.texture) {
                return;
            }
            let Some(Taken::New(job)) = claim(texture, 0, u64::MAX) else { panic!("not taken") };
            jobs.push(job);
        }
        let (taken, alone) = (jobs[0].clone(), jobs[1].clone());
        // What a list does once `listed` gave up: keeps the staging buffer,
        // and its refresh detiles a newer change (under the `last` lock).
        taken.staging.once.store(false, Relaxed);
        {
            let _last = taken.staging.last.lock().unwrap();
            taken.staging.dirty.store(true, Relaxed);
        }
        let seen = STATS[6].load(Relaxed);
        finish(jobs, true);
        assert!(taken.staging.dirty.load(Relaxed), "the list's newer refresh is kept");
        assert!(!taken.staging.uploaded.load(Relaxed));
        assert!(STATS[6].load(Relaxed) > seen);
        assert!(alone.staging.uploaded.load(Relaxed) && !alone.staging.dirty.load(Relaxed));
        // Both copies ran: the textures are there, and the waiters told so.
        let (told, heard) = std::sync::mpsc::channel();
        taken.then(move |ran| told.send(ran).unwrap());
        assert_eq!(heard.try_recv(), Ok(true));
        assert_eq!(taken.copy.ahead.load(Relaxed), DONE);
    }
}
