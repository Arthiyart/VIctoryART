//! Textures shaders write that the title's own code then reads on the CPU.
//! On the console the CPU and the GPU share memory, so what a compute pass
//! stores into a texture is in title memory for the CPU to read. Here it stays
//! in the texture's host copy. The title's ocean is one: its wave passes write
//! a 256x256 height map (R32_FLOAT) and a displacement map (R32G32_FLOAT), and
//! its CPU code samples both, which is what boats float on; it read memory
//! nothing had written (run rw1, `VICTORY_READ_WATCH=1`: about 30 places in
//! the title read those two kinds), and boats sank.
//!
//! For textures of the kinds in `VICTORY_TEXTURE_BACK` (comma-separated
//! `<width>x<height>f<format>`; unset or `1`: the four water formats found by
//! the upstream trace; `0`: none), a list in which shaders write one copies it
//! into a read-back buffer of ours when it closes, and once the list has run
//! the texels are tiled into the texture's title memory in the console's
//! layout, as the console's GPU would have left them.
//!
//! shortcut: by kind, not by texture: textures of those kinds the title never
//! reads are copied back too (about a megabyte per such list). The copy shows
//! what the list's last write left; a title read in between sees the frame
//! before, as it would before the console's GPU has run.
//!
//! The read-back buffers are kept and used again ([`read_back_buffer`]):
//! every list that copies back made one and let it go at its reset, about
//! 770 a second (`copied=965888` in a 21-minute run). Hand-ported from
//! fxceless's fork, commit b3694a2 ("texback: keep read-back buffers and use
//! them again", issue #1340); `VICTORY_READBACK_POOL=0` restores making one
//! per copy, `VICTORY_READBACK_POOL_MB` caps the bytes kept spare (256).
//!
//! Copies and resolves into textures the title fills go back the same way
//! (`VICTORY_COPY_BACK`, on unless `0`: they stay on the host, as before).
//! The title streams the small levels of people's textures into memory by a
//! copy on the card, then samples them through a view it places over that
//! memory, which is filled from title memory: clothes showed whatever lay
//! there before (shorts, a jumpsuit, a striped shirt). Only the subresources
//! a copy wrote go back, and only the 4 KiB pages of them that changed.
//! From voidopcode/vilocity ee93826c8 (issue 13).
//!
//! A landing writes the texture's whole range, so it goes only where title
//! memory still holds what it held when the list was prepared, or what our
//! last landing there left: memory the title has taken for something else
//! since is left alone ([`check`]).
//!
//! With `VICTORY_TEXBACK_PARALLEL=1` (off by default) the read-backs of a
//! flight's lists land together on the landing threads ([`land_batch`]), the
//! tiling buffers are kept per thread ([`Tiled`]), [`TICKETS`] is read-locked
//! by landings, and the spare read-back buffers go under memory pressure
//! ([`trim_spare`]). From bymsec/victory-rx580 4ff8206, from ITzNomadic/VIctory
//! ce8f46eb (GPL-3); its own buffer pool is not taken, ours is used
//! ([`read_back_buffer`]).

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};

use windows::Win32::Graphics::Direct3D12::*;

use crate::object::This;

/// Whether the texture read-backs of a flight land together on the landing
/// threads ([`land_batch`]), with the tiling buffers kept per thread
/// ([`Tiled`]) and the spare read-back buffers let go under memory pressure
/// (`VICTORY_TEXBACK_PARALLEL=1`; off by default).
// From bymsec/victory-rx580 4ff8206, from ITzNomadic/VIctory ce8f46eb (GPL-3)
pub(crate) fn parallel() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_TEXBACK_PARALLEL");
        if on {
            tracing::info!("texture read-backs land together on the landing threads (VICTORY_TEXBACK_PARALLEL=1)");
        }
        on
    })
}

/// The kinds copied back: (width, height, format).
fn kinds() -> &'static [(u64, u32, u32)] {
    static KINDS: OnceLock<Vec<(u64, u32, u32)>> = OnceLock::new();
    KINDS.get_or_init(|| {
        const DEFAULT: &str = "256x256f41,256x256f16,64x64f16,128x128f36";
        let list = match std::env::var("VICTORY_TEXTURE_BACK").as_deref() {
            Ok("1") | Err(_) => DEFAULT.to_owned(),
            Ok(spec) => spec.to_owned(),
        };
        let kinds: Vec<(u64, u32, u32)> = list
            .split(',')
            .filter_map(|k| {
                let (size, format) = k.trim().split_once('f')?;
                let (w, h) = size.split_once('x')?;
                Some((w.parse().ok()?, h.parse().ok()?, format.parse().ok()?))
            })
            .collect();
        if !kinds.is_empty() {
            tracing::info!(?kinds, "textures of these kinds that shaders write are copied back into title memory (VICTORY_TEXTURE_BACK)");
        }
        kinds
    })
}

/// Whether title texture `resource` is of a kind copied back.
pub(crate) fn wanted(resource: This) -> bool {
    let kinds = kinds();
    if kinds.is_empty() || !crate::resource::texture_kind(resource).is_some_and(|k| kinds.contains(&k)) {
        return false;
    }
    // `VICTORY_RECOMP_READBACK`: not in memory the title's allocator said
    // its CPU does not read (`crate::recomp_mem`; from ReTerryDavis/ReVIctory
    // ee24708fee). Unknown memory is read back as before.
    !(crate::recomp_mem::mode() != 0
        && crate::resource::texture_memory(resource).is_some_and(|(at, _)| crate::recomp_mem::texture_not_back(at as u64)))
}

/// Whether copies and resolves into textures the title fills go back into
/// title memory (`VICTORY_COPY_BACK=0`: not, as before).
// From voidopcode/vilocity ee93826c8
pub(crate) fn copies_back() -> bool {
    crate::toggled!("VICTORY_COPY_BACK")
}

/// An outstanding write to a specific allocation. Mapping and resource
/// changes invalidate only the writes that could touch the replaced memory.
struct Ticket {
    owner: usize,
    at: usize,
    end: usize,
    valid: AtomicBool,
    /// The write of a copy or resolve: the console's copy writes the memory
    /// whatever resource or view the title makes there or lets go after it,
    /// so only a change of mapping stops it; and only its changed pages are
    /// written (vilocity ee93826c8).
    copy: bool,
    /// The subresources that go back, a bit each (all: every bit).
    subs: AtomicU64,
}

/// The outstanding writes. Landings hold it while they look at their ticket
/// and write: alone, or with [`parallel`] together (read), against the
/// changes of mapping that invalidate tickets (write).
static TICKETS: RwLock<Vec<Weak<Ticket>>> = RwLock::new(Vec::new());

/// [`TICKETS`] as a landing holds it.
enum TicketGuard<'a> {
    #[allow(dead_code)]
    Shared(std::sync::RwLockReadGuard<'a, Vec<Weak<Ticket>>>),
    #[allow(dead_code)]
    Alone(std::sync::RwLockWriteGuard<'a, Vec<Weak<Ticket>>>),
}

/// [`TICKETS`] for a landing: shared with the other landings with
/// [`parallel`], else alone, as before.
fn landing_guard() -> TicketGuard<'static> {
    if parallel() {
        TicketGuard::Shared(TICKETS.read().unwrap_or_else(|e| e.into_inner()))
    } else {
        TicketGuard::Alone(TICKETS.write().unwrap_or_else(|e| e.into_inner()))
    }
}
static TRACKING: AtomicBool = AtomicBool::new(false);

/// Changes of mapping told to the tickets so far ([`remapped`]; counted
/// before their invalidation takes [`TICKETS`]), for [`Target::make_beside`].
static REMAPS: AtomicU64 = AtomicU64::new(0);

fn track(owner: usize, at: usize, end: usize, copy: bool, subs: u64) -> Arc<Ticket> {
    track_if(owner, at, end, copy, subs, None).expect("a ticket tracked unconditionally")
}

/// [`track`]; with `seen`, only if no change of mapping was told to the
/// tickets since [`REMAPS`] read `seen` (looked at under [`TICKETS`], which
/// that change's invalidation takes after counting itself): `None` if one
/// was.
fn track_if(owner: usize, at: usize, end: usize, copy: bool, subs: u64, seen: Option<u64>) -> Option<Arc<Ticket>> {
    let ticket = Arc::new(Ticket { owner, at, end, valid: AtomicBool::new(true), copy, subs: AtomicU64::new(subs) });
    let mut tickets = TICKETS.write().unwrap_or_else(|e| e.into_inner());
    if seen.is_some_and(|seen| REMAPS.load(Ordering::SeqCst) != seen) {
        return None;
    }
    tickets.retain(|weak| weak.strong_count() != 0);
    tickets.push(Arc::downgrade(&ticket));
    TRACKING.store(true, Ordering::Relaxed);
    Some(ticket)
}

/// Whether the translating threads make a read-back target without
/// standing at the lock against changes of title memory's mapping
/// (`VICTORY_TEXBACK_MAKE_NO_WAIT=1`; off unless set). Ours.
///
/// Why. Walking runs on identical builds and settings gave medians of 33.3
/// to 37.1 ms (t72-t77): the slow ones are those with long stretches of the
/// title's streaming. While it streams, its thread maps pages one by one
/// (`VICTORY_MAP_THREADS=1`), each change holding the lock of
/// [`crate::watch::title_memory_remapping`] alone across its host calls
/// (0.2 to 4 ms a page in the world), back to back; the lock lets no reader
/// in while a change waits for it. [`Target::make`] took it on the threads
/// of ours that translate lists (`VICTORY_THIN`): those threads stood there
/// ~14 ms a frame on average in profile t74 (`Target::make` inclusive,
/// almost all in `RwLock::read_contended`), and much more while the title
/// streams. Over 24 runs the translating threads' time "not running" (wall
/// minus their own processor time) follows the read-backs that found that
/// lock taken (`VICTORY_TEXBACK_NO_WAIT`'s count) with r = 0.97, and frames
/// over 50 ms follow it with r = 0.85: lists stay untranslated, the line
/// stands at "lists being translated" and at memory values those lists
/// write, the card goes idle (t77-same-3: 13 s at 40-50 ms a frame, THIN
/// not running 50-114 ms a frame against 9-20 outside them).
///
/// Exact. Nothing [`Target::make`] reads is moved by a change of mapping
/// (the title's resource record and our host copy; with
/// `VICTORY_TEXBACK_CHECK` the range's bytes, through a read that fails
/// rather than faults). What the lock gave was the order of the ticket's
/// registration against the changes, each of which invalidates under
/// [`TICKETS`] every ticket overlapping it before it unmaps and again once
/// it has mapped ([`remapped`]). Made beside a change, the ticket is
/// registered only if no change was told to the tickets between the look
/// and the registration ([`REMAPS`], [`track_if`]); then every later change
/// finds it registered and invalidates it if it overlaps, as for a target
/// made just before that change began. A change in between, a read of the
/// range that fails (a page away for the moment), or no ticket ever tracked
/// yet: the target is made with the lock, as before. So each outcome is one
/// the lock allowed (made before the change, or after it); none writes
/// where the old one would not.
pub(crate) fn make_no_wait() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_TEXBACK_MAKE_NO_WAIT"))
}

fn invalidate(matches: impl Fn(&Ticket) -> bool) {
    if !TRACKING.load(Ordering::Relaxed) {
        return;
    }
    TICKETS.write().unwrap_or_else(|e| e.into_inner()).retain(|weak| {
        let Some(ticket) = weak.upgrade() else { return false };
        if matches(&ticket) {
            ticket.valid.store(false, Ordering::Release);
        }
        true
    });
}

pub(crate) fn released(owner: usize) {
    invalidate(|ticket| !ticket.copy && ticket.owner == owner);
}

pub(crate) fn replaced(at: usize) {
    invalidate(|ticket| !ticket.copy && ticket.at == at);
}

pub(crate) fn remapped(at: usize, len: usize) {
    // (Before the invalidation takes the lock: `track_if`.)
    REMAPS.fetch_add(1, Ordering::SeqCst);
    let end = at.saturating_add(len);
    invalidate(|ticket| at < ticket.end && ticket.at < end);
}

pub(crate) struct Target {
    pub(crate) copy: Arc<crate::resource::HostTexture>,
    layout: victory_formats::texture::Layout,
    ticket: Arc<Ticket>,
    /// The title's bytes of the range while the list is prepared (with
    /// [`check`]; empty without).
    before: Vec<u8>,
}

/// The bit of subresource `sub` (all: `None`, or one past the 64th).
fn sub_bits(sub: Option<u32>) -> u64 {
    sub.and_then(|s| 1u64.checked_shl(s)).unwrap_or(u64::MAX)
}

/// Whether subresource `i` is one of `subs` ([`Ticket::subs`]).
fn has(subs: u64, i: usize) -> bool {
    u32::try_from(i).ok().and_then(|i| 1u64.checked_shl(i)).is_none_or(|bit| subs & bit != 0)
}

impl Target {
    pub(crate) fn new(resource: This) -> Option<Self> {
        Self::make(resource, false, u64::MAX)
    }

    /// For a copy or resolve into `resource` that wrote subresource `sub`
    /// (all of them: `None`). From voidopcode/vilocity ee93826c8.
    pub(crate) fn copied(resource: This, sub: Option<u32>) -> Option<Self> {
        if !copies_back() {
            return None;
        }
        Self::make(resource, true, sub_bits(sub))
    }

    /// The list also wrote subresource `sub` of it (all: `None`).
    pub(crate) fn also(&self, sub: Option<u32>) {
        self.ticket.subs.fetch_or(sub_bits(sub), Ordering::Relaxed);
    }

    fn make(resource: This, copy: bool, subs: u64) -> Option<Self> {
        // Keep the host copy independently of the title's resource lifetime.
        let host = crate::resource::host_copy(resource)?;
        // A host copy from a later level than the title's has subresources
        // that are not the title's (vilocity ee93826c8).
        if copy && host.base != 0 {
            return None;
        }
        // A change of mapping under way (or waited for): counted, and with
        // VICTORY_TEXBACK_MAKE_NO_WAIT made beside it if that is exact.
        let now = crate::watch::title_memory_reading_now();
        let _mapping = match now {
            Some(mapping) => mapping,
            None => {
                use crate::land::{count, spent, stat};
                count(stat::TB_MAKE_BUSY, 1);
                if make_no_wait() {
                    match Self::make_beside(resource, &host, copy, subs) {
                        Some(made) => {
                            count(stat::TB_MAKE_BESIDE, 1);
                            return made;
                        }
                        None => count(stat::TB_MAKE_AGAIN, 1),
                    }
                }
                let standing = std::time::Instant::now();
                let mapping = crate::watch::title_memory_reading();
                spent(stat::TB_MAKE_WAIT, standing);
                mapping
            }
        };
        let (layout, at, size) = crate::resource::title_texture(resource)?;
        let end = at.checked_add(size).filter(|&end| at != 0 && end > at)?;
        // From kyokyotosh/VIctory-6700XT cdb1b9ac2
        let mut before = Vec::new();
        if check() {
            before = vec![0u8; size];
            if !crate::host::read_into(at as *const u8, &mut before) {
                return None;
            }
        }
        let ticket = track(resource as usize, at, end, copy, subs);
        Some(Self { copy: host, layout, ticket, before })
    }

    /// [`Target::make`] beside a change of mapping, without its lock
    /// ([`make_no_wait`]): what it makes (`Some(None)`: nothing, as with the
    /// lock: not a placed texture), or `None` to be made with the lock after
    /// all (a change told to the tickets meanwhile, a read of the range that
    /// failed, or no ticket ever tracked).
    fn make_beside(
        resource: This,
        host: &Arc<crate::resource::HostTexture>,
        copy: bool,
        subs: u64,
    ) -> Option<Option<Self>> {
        // (Until a ticket is tracked a change's invalidation looks at none.)
        if !TRACKING.load(Ordering::Acquire) {
            return None;
        }
        let seen = REMAPS.load(Ordering::SeqCst);
        let Some((layout, at, size)) = crate::resource::title_texture(resource) else {
            return Some(None);
        };
        let Some(end) = at.checked_add(size).filter(|&end| at != 0 && end > at) else {
            return Some(None);
        };
        let mut before = Vec::new();
        if check() {
            before = vec![0u8; size];
            // (Fails rather than faults on a page away for the moment.)
            if !crate::host::read_into(at as *const u8, &mut before) {
                return None;
            }
        }
        let ticket = track_if(resource as usize, at, end, copy, subs, Some(seen))?;
        Some(Some(Self { copy: host.clone(), layout, ticket, before }))
    }

    /// What `other` (stale, of the same texture) was to send back goes back
    /// with this one too (a shader-write target: every subresource).
    pub(crate) fn merge(&self, other: &Target) {
        self.ticket.subs.fetch_or(other.ticket.subs.load(Ordering::Relaxed), Ordering::Relaxed);
    }

    pub(crate) fn owner(&self) -> usize { self.ticket.owner }

    /// Whether the ticket is still valid: the texture's memory has not been
    /// reused or remapped since it was registered. A stale target is
    /// re-registered so the read-back tracks the memory the texture is in
    /// now (hand-ported from spk's fxceless commit 86d446b, #1376).
    pub(crate) fn fresh(&self) -> bool { self.ticket.valid.load(Ordering::Acquire) }
}

/// A read-back buffer nothing holds, and where it stays mapped (0: not
/// mapped; [`keep_mapped`]).
struct Spare(ID3D12Resource, usize);

/// Whether a read-back buffer stays mapped from its first landing on, in
/// the pool too, and later landings read it there with no `Map`/`Unmap`
/// (`VICTORY_READBACK_KEEP_MAPPED=1`; off by default, to be measured).
///
/// Each landing of a texture read-back mapped the buffer and unmapped it
/// again. Should the CPU's mapping go with the last `Unmap`, each page read
/// from it after the next `Map` comes back by a page fault, on the thread
/// that lands. Kept mapped, a buffer costs no memory more: its pages are the
/// buffer's either way (the working-set watch, `VICTORY_FAULT_COUNT=3`, says
/// what faults at "read-back heaps").
fn keep_mapped() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_READBACK_KEEP_MAPPED"))
}

// SAFETY: a D3D12 buffer (free-threaded), touched by nobody while it is
// spare.
unsafe impl Send for Spare {}

/// Spare read-back buffers by size (a power of two), and their bytes in all.
static SPARE: Mutex<(BTreeMap<u64, Vec<Spare>>, u64)> = Mutex::new((BTreeMap::new(), 0));
/// The bytes of the spare read-back buffers, for the RAM census line.
pub(crate) fn spare_bytes() -> u64 {
    SPARE.lock().unwrap_or_else(|e| e.into_inner()).1
}
/// The most bytes kept spare unless `VICTORY_READBACK_POOL_MB` says, and
/// the largest buffer that is pooled.
const SPARE_MOST: (u64, u64) = (256 << 20, 16 << 20);
/// Read-back buffers taken from the spare ones, and made, since the start.
static SPARE_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// With [`parallel`], under memory pressure (the card's or the commit's):
/// the spare read-back buffers go (`crate::host`'s sweep). From
/// bymsec/victory-rx580 4ff8206, from ITzNomadic/VIctory ce8f46eb (GPL-3).
pub(crate) fn trim_spare() {
    if !parallel() || !pressured() {
        return;
    }
    let dropped = {
        let mut all = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        all.1 = 0;
        std::mem::take(&mut all.0)
    };
    // (Released outside the lock; from the sweep with
    // `VICTORY_SWEEP_RELEASE_ASIDE`, on a thread of its own.)
    crate::host::release_aside::release(dropped);
}

/// Memory pressure, for [`trim_spare`] and [`Back`]'s drop.
fn pressured() -> bool {
    crate::residency::pressured() || crate::commit::pressed()
}

/// Whether read-back buffers are kept and used again (on unless
/// `VICTORY_READBACK_POOL=0`: made for each copy and let go, as before).
fn pool_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_READBACK_POOL").is_none_or(|v| v != "0"))
}

/// The most bytes of read-back buffers kept spare (`VICTORY_READBACK_POOL_MB`).
fn spare_most() -> u64 {
    static MOST: OnceLock<u64> = OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_READBACK_POOL_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).map_or(SPARE_MOST.0, |mb| mb << 20)
    })
}

/// The size a buffer of `total` bytes is pooled at; 0: not pooled.
fn pool_size(total: u64, on: bool) -> u64 {
    let size = total.max(64 << 10).next_power_of_two();
    if on && size <= SPARE_MOST.1 { size } else { 0 }
}

/// A read-back buffer of at least `total` bytes, in COPY_DEST (where a
/// read-back buffer always stays), its pool size (0: not pooled), and where
/// it stays mapped (0: not yet).
/// Nothing needs clearing: [`land`] reads only the footprints the list's
/// copies wrote.
fn read_back_buffer(host: &crate::host::Host, total: u64) -> Option<(ID3D12Resource, u64, usize)> {
    let size = pool_size(total, pool_on());
    if size != 0 {
        let spare = {
            let mut all = SPARE.lock().unwrap_or_else(|e| e.into_inner());
            let taken = all.0.get_mut(&size).and_then(Vec::pop);
            if taken.is_some() {
                all.1 -= size;
            }
            taken
        };
        if let Some(Spare(buffer, mapped)) = spare {
            SPARE_STATS[0].fetch_add(1, Ordering::Relaxed);
            return Some((buffer, size, mapped));
        }
    }
    let made = if size != 0 { size } else { total };
    let buffer = host.read_back_buffer(made)?;
    SPARE_STATS[1].fetch_add(1, Ordering::Relaxed);
    Some((buffer, size, 0))
}

/// The readback resources and the allocation the pixels belong to.
pub(crate) struct Back {
    buffer: ID3D12Resource,
    /// The buffer's pool size ([`read_back_buffer`]); 0: its own, released
    /// when this is dropped.
    pooled: u64,
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    mips: u32,
    layout: victory_formats::texture::Layout,
    ticket: Arc<Ticket>,
    /// [`Target`]'s snapshot of the range.
    before: Arc<Vec<u8>>,
    /// Where the buffer stays mapped ([`keep_mapped`]; 0: not mapped).
    mapped: std::sync::atomic::AtomicUsize,
    /// Landed already by [`land_batch`]: the next [`land`] is left out.
    batched: AtomicBool,
}

/// A list keeps its copies back until it is reset, which is after its last
/// submission has run (`HostList::reset`), or until the list itself goes:
/// the buffer is free for another list then.
impl Drop for Back {
    fn drop(&mut self) {
        // With [`parallel`], none is kept under pressure ([`trim_spare`]).
        if self.pooled != 0 && !(parallel() && pressured()) {
            let mut all = SPARE.lock().unwrap_or_else(|e| e.into_inner());
            if all.1 + self.pooled <= spare_most() {
                all.1 += self.pooled;
                all.0.entry(self.pooled).or_default().push(Spare(self.buffer.clone(), *self.mapped.get_mut()));
            }
        }
    }
}

impl Back {
    pub(crate) fn range(&self) -> (usize, usize) {
        (self.ticket.at, self.ticket.end)
    }

    /// The buffer mapped for reading; [`Back::unmap`] when done with it.
    ///
    /// # Safety
    /// The list that writes the buffer has run.
    unsafe fn map(&self) -> Option<*const u8> {
        let keep = keep_mapped();
        if keep {
            let at = self.mapped.load(Ordering::Acquire);
            if at != 0 {
                return Some(at as *const u8);
            }
        }
        let mut mapped = std::ptr::null_mut();
        // SAFETY: our read-back buffer, subresource 0 of a buffer.
        if unsafe { self.buffer.Map(0, None, Some(&mut mapped)) }.is_err() || mapped.is_null() {
            return None;
        }
        if crate::wset::watching() {
            // SAFETY: a live buffer.
            let len = unsafe { self.buffer.GetDesc() }.Width;
            crate::wset::heap_mapped(mapped.cast_const().cast(), len, crate::wset::Heap::ReadBack);
        }
        if keep {
            // Another landing of the same buffer mapped it too: its mapping is
            // the same address (the mapping counts), one `Map` stays.
            if let Err(first) = self.mapped.compare_exchange(0, mapped as usize, Ordering::AcqRel, Ordering::Acquire) {
                // SAFETY: mapped just above.
                unsafe { self.buffer.Unmap(0, None) };
                return Some(first as *const u8);
            }
        }
        Some(mapped.cast_const().cast())
    }

    /// Done with what [`Back::map`] gave: unmapped unless it stays mapped.
    ///
    /// # Safety
    /// After a [`Back::map`] that gave a mapping.
    unsafe fn unmap(&self) {
        if !keep_mapped() {
            // SAFETY: mapped by the caller's `map`; nothing written.
            unsafe { self.buffer.Unmap(0, None) };
        }
    }
}

/// Records a host copy from a texture already in COPY_SOURCE.
pub(crate) fn record(list: &ID3D12GraphicsCommandList, target: Target) -> Option<Back> {
    if !target.ticket.valid.load(Ordering::Acquire) {
        return None;
    }
    let host = crate::host::host()?;
    let texture = &target.copy.texture;
    // SAFETY: a live texture kept through the command list's state tracking.
    let desc = unsafe { texture.GetDesc() };
    let mips = u32::from(desc.MipLevels.max(1));
    let subresources = mips * u32::from(desc.DepthOrArraySize.max(1));
    let n = subresources as usize;
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); n];
    let mut rows = vec![0u32; n];
    let mut total = 0u64;
    // SAFETY: out arrays of `n` entries.
    unsafe {
        host.device.GetCopyableFootprints(
            &desc,
            0,
            subresources,
            0,
            Some(footprints.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            None,
            Some(&mut total),
        )
    };
    // The last footprint's advertised extent can omit row-end padding.
    // The tiler reads a pitched slice, so the mapped buffer must include it.
    for (footprint, &rows) in footprints.iter().zip(&rows) {
        let format = footprint.Footprint;
        let pitched = u64::from(format.RowPitch)
            .checked_mul(u64::from(rows))?
            .checked_mul(u64::from(format.Depth))?;
        total = total.max(footprint.Offset.checked_add(pitched)?);
    }
    let (buffer, pooled, mapped) = read_back_buffer(host, total)?;
    // Only the subresources written (vilocity ee93826c8).
    let subs = target.ticket.subs.load(Ordering::Relaxed);
    let mut read = 0u64;
    for (i, footprint) in footprints.iter().enumerate() {
        if !has(subs, i) {
            continue;
        }
        let f = footprint.Footprint;
        read += u64::from(f.RowPitch) * u64::from(rows[i]) * u64::from(f.Depth);
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(&buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i as u32 },
        };
        // SAFETY: an open list; the texture is in the copy-source state.
        unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
    if target.ticket.copy {
        crate::land::count(crate::land::stat::TB_COPY_READ, read);
    }
    Some(Back {
        buffer,
        pooled,
        footprints,
        rows,
        mips,
        layout: target.layout,
        ticket: target.ticket,
        before: Arc::new(target.before),
        mapped: std::sync::atomic::AtomicUsize::new(mapped),
        batched: AtomicBool::new(false),
    })
}

/// Whether a texture read-back lands only where title memory still holds, in
/// every 8-byte piece, what it held while the list was prepared or what our
/// last landing there left (`VICTORY_TEXBACK_CHECK`, on unless `0`; `0`:
/// always, as before). On kyokyotosh's tree the title's fence-wait list read
/// a fence record of all zeros in the first boat mission, 14 minutes in
/// (title+0x4e9b578), while read-backs rewrote whole 32-256 KiB ranges ~80
/// times a second, on water only: one crash, one dump, likely but not proven.
///
/// shortcut: a write of ours to the range in between (a shadow's copy-back)
/// counts as the title's and the landing is left out; with
/// `VICTORY_TEXBACK_HAZARDS` (on) shadows' stale bytes are not copied over a
/// range whose read-back is out. With `VICTORY_TEXBACK_ASYNC=1` the look is
/// made by the writer thread, just before it writes.
// From kyokyotosh/VIctory-6700XT cdb1b9ac2
fn check() -> bool {
    crate::toggled!("VICTORY_TEXBACK_CHECK")
}

/// What our last landing left in each range, by its start, for the next
/// landing's look ([`untouched`]). Few ranges are ever copied back (the
/// ocean's); past [`LANDED_MOST`] of them the record starts over (64 here,
/// 256 upstream: up to 512 KiB each, on 16 GB).
static LANDED: Mutex<Option<HashMap<usize, Vec<u8>>>> = Mutex::new(None);
const LANDED_MOST: usize = 64;

/// Whether title memory (`now`) holds, in every 8-byte piece, what it held
/// while the list was prepared (`before`) or what our last landing there left
/// (`ours`): no one else has written it since.
fn untouched(now: &[u8], before: &[u8], ours: Option<&[u8]>) -> bool {
    now.len() == before.len()
        && (now == before
            || now.chunks(8).zip(before.chunks(8)).enumerate().all(|(i, (n, b))| {
                n == b || ours.is_some_and(|o| o.get(i * 8..i * 8 + n.len()) == Some(n))
            }))
}

/// Whether texture read-backs are written into title memory by a thread of
/// their own (`VICTORY_TEXBACK_ASYNC=1`; off unless set and not `0`).
///
/// From rorodev6/victory-nvidia-megafork 2d1dc382 ("Texture read-backs:
/// written by a thread of their own; landing timing split"), where it is on
/// unless `0`. Writing one takes the lock against mapping changes
/// ([`crate::watch::title_memory_reading`]), and while the title streams the
/// world it changes mappings all the time: on the thread that lands
/// submissions the wait for that lock stood 100-400 ms in some frames there
/// (16 GB, RTX 3060: "textures shaders wrote" in the read-backs line, two to
/// ten 350 KB water maps a frame), and with it the landing of everything
/// else. With this the landing thread only copies the texels out of the
/// read-back buffer; the waiting, tiling and writing go to [`writer`]. Of
/// several copies of one allocation waiting there only the newest is written.
///
/// shortcut: off by default here, because the write then comes after what
/// the landing does next, in no order with it: the flight's bottom-of-pipe
/// writes and fence signals tell the title the card is done before the
/// texels are in its memory (it reads the frame before), the flight's range
/// leaves the line's `written` before it is written (a later submission's
/// upload of that memory is no longer held back for it), and a submission
/// the title waited for returns before its texels are there. No write is
/// lost among the read-backs themselves ([`Pending`]): one is dropped only
/// for a newer one of the same allocation, or because its allocation changed.
pub(crate) fn asynchronous() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXBACK_ASYNC").is_some_and(|v| v != "0"))
}

/// A read-back's texels taken out of its buffer, to be tiled into title memory.
struct Landing {
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    mips: u32,
    layout: victory_formats::texture::Layout,
    ticket: Arc<Ticket>,
    /// [`Target`]'s snapshot of the range.
    before: Arc<Vec<u8>>,
    /// The read-back buffer's bytes, from 0 to the end of its last subresource.
    data: Vec<u8>,
}

/// Once the list has run, tile its texels back into the same title allocation
/// (on [`writer`]'s thread when [`asynchronous`]).
pub(crate) fn land(back: &Back) {
    if back.batched.swap(false, Ordering::AcqRel) {
        return;
    }
    let writer = if asynchronous() { writer() } else { None };
    let Some(writer) = writer else {
        // As before: tiled from the mapped buffer, where it lands.
        let mut mapped = false;
        // SAFETY: our read-back buffer, written by the list that has run;
        // it holds every footprint to its pitched end ([`record`]).
        unsafe {
            write(&back.footprints, &back.rows, back.mips, &back.layout, &back.ticket, &back.before, || {
                let at = back.map()?;
                mapped = true;
                Some(std::slice::from_raw_parts(at, extent(&back.footprints, &back.rows)))
            });
            if mapped {
                back.unmap();
            }
        }
        return;
    };
    if !back.ticket.valid.load(Ordering::Acquire) {
        stale();
        return;
    }
    let len = extent(&back.footprints, &back.rows);
    // SAFETY: our read-back buffer, written by the list that has run; `len`
    // ends with its last subresource, which it holds ([`record`]).
    let data = unsafe {
        let Some(at) = back.map() else {
            return;
        };
        let data = std::slice::from_raw_parts(at, len).to_vec();
        back.unmap();
        data
    };
    writer.send(Landing {
        footprints: back.footprints.clone(),
        rows: back.rows.clone(),
        mips: back.mips,
        layout: back.layout.clone(),
        ticket: back.ticket.clone(),
        before: back.before.clone(),
        data,
    });
}

/// The bytes of a read-back buffer its footprints use: to the pitched end of
/// the last one.
fn extent(footprints: &[D3D12_PLACED_SUBRESOURCE_FOOTPRINT], rows: &[u32]) -> usize {
    footprints
        .iter()
        .zip(rows)
        .map(|(f, &rows)| f.Offset as usize + f.Footprint.RowPitch as usize * rows as usize * f.Footprint.Depth as usize)
        .max()
        .unwrap_or(0)
}

fn stale() {
    static STALE: AtomicU64 = AtomicU64::new(0);
    let skipped = STALE.fetch_add(1, Ordering::Relaxed) + 1;
    if skipped.is_power_of_two() {
        tracing::info!(skipped, "skipping texture readbacks whose title allocation changed");
    }
}

/// Whether a texture read-back that finds the runtime changing a mapping is
/// written without waiting for it (`VICTORY_TEXBACK_NO_WAIT=1`; off unless
/// set). Ours.
///
/// Open world, outdoors (run ow2, 16 GB, RX 9070 XT): the water's ~18
/// read-backs a frame are written by the thread that lands flights, and
/// each first waited for the lock the runtime takes alone while it remaps
/// title memory (`crate::watch::title_memory_reading`): 0.2-21 ms a frame,
/// about 9 on average, against 0.0 in the prison (r6a). The present's
/// flight lands only after them, and with `VICTORY_FRAMES_IN_FLIGHT=1` the
/// next frame's first submission waits for that landing: frame lines with
/// the long waits are the 68-86 ms ones, those without 62-63.
///
/// With the switch the write asks for the lock without waiting. If the
/// runtime has it, the read-back is written under [`TICKETS`] alone, through
/// a copy that fails rather than faults ([`crate::host::copy_mapped_now`]).
/// That is enough for the memory of this read-back: every change of mapping
/// that takes a page of it away or puts another there invalidates its
/// ticket under `TICKETS` before it unmaps (`title_memory_unmapping`, for the
/// whole view that held the page), so while the write holds `TICKETS` and
/// finds its ticket valid no page of it changes. A page away only for the
/// moment of a change beside it (a view split) makes the read or the copy
/// fail: then the write takes the lock as before and is done again (the
/// same bytes), with the ticket looked at again. Nothing here waits for a
/// change to end while holding `TICKETS`, which the change may be waiting
/// for. The order of landings is as without the switch (unlike
/// `VICTORY_TEXBACK_ASYNC`).
pub(crate) fn no_wait() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_TEXBACK_NO_WAIT"))
}

/// What [`land_once`] left.
enum Step {
    /// Written, or left out for good (stale, the title's since, not tilable).
    Done,
    /// Nothing written: title memory could not be read without the lock.
    Redo,
    /// Looked at and tiled; the copy into title memory failed without the
    /// lock (maybe in part): to be put again with it.
    Put(Put),
}

/// A read-back tiled and ready to go into title memory.
struct Put {
    at: usize,
    tiled: Tiled,
    /// For a copy: the runs of pages that change; else the whole range.
    runs: Option<Vec<(usize, usize)>>,
    check: bool,
}

impl Put {
    /// Into title memory; `locked`: the lock against mapping changes is
    /// held (the copy waits out a change beside it), else the copy fails
    /// rather than wait. Whether it all went (always with `locked`).
    fn copy(&self, locked: bool) -> bool {
        let go = |from: usize, to: usize| {
            let (dst, src) = ((self.at + from) as *mut u8, self.tiled[from..].as_ptr());
            if locked {
                crate::host::copy_mapped(dst, src, to - from, true);
                true
            } else {
                crate::host::copy_mapped_now(dst, src, to - from)
            }
        };
        match &self.runs {
            Some(runs) => runs.iter().all(|&(from, to)| go(from, to)),
            None => go(0, self.tiled.len()),
        }
    }

    /// What follows a write that went: the checks', the counts.
    fn done(mut self, working: std::time::Instant) {
        use crate::land::{count, spent, stat};
        static COPIED: AtomicU64 = AtomicU64::new(0);
        let size = self.tiled.len();
        match &self.runs {
            Some(runs) => {
                let mut pages = 0u64;
                for &(start, end) in runs {
                    crate::host::upcheck::wrote("a copy into a title texture", 0, 0, self.at + start, &self.tiled[start..end], None);
                    pages += (end - start).div_ceil(PAGE) as u64;
                }
                count(stat::TB_COPY_BACKS, 1);
                count(stat::TB_COPY_PAGES, pages);
            }
            None => {
                crate::host::upcheck::wrote("a texture read-back", 0, 0, self.at, &self.tiled, None);
            }
        }
        let copy = self.runs.is_some();
        // What this left is ours, not the title's, for the next landing's
        // look (VICTORY_TEXBACK_CHECK; with VICTORY_COPY_BACK too).
        if self.check {
            let mut landed = LANDED.lock().unwrap_or_else(|e| e.into_inner());
            let landed = landed.get_or_insert_with(HashMap::new);
            if landed.len() >= LANDED_MOST && !landed.contains_key(&self.at) {
                landed.clear();
            }
            let tiled = std::mem::take(&mut self.tiled.0);
            let replaced = landed.insert(self.at, tiled);
            let new = replaced.is_none();
            // What it held before is this thread's next tiling buffer.
            drop(replaced.map(Tiled));
            if new && !copy {
                tracing::info!(at = format_args!("{:#x}", self.at), bytes = size, "a texture read-back range");
            }
        }
        spent(stat::TB_WORK, working);
        if copy {
            return;
        }
        count(stat::TB_WRITTEN, 1);
        let copied = COPIED.fetch_add(1, Ordering::Relaxed) + 1;
        if copied == 1 || copied.is_multiple_of(128) {
            tracing::info!(
                copied,
                bytes = size,
                buffers_reused = SPARE_STATS[0].load(Ordering::Relaxed),
                buffers_made = SPARE_STATS[1].load(Ordering::Relaxed),
                "texture readback landed"
            );
        }
    }
}

/// Tiles a read-back's texels (`texels`: the read-back buffer's bytes from 0,
/// asked for once the allocation is known to be the same) into its title
/// allocation.
fn write<'a>(
    footprints: &[D3D12_PLACED_SUBRESOURCE_FOOTPRINT],
    rows: &[u32],
    mips: u32,
    layout: &victory_formats::texture::Layout,
    ticket: &Ticket,
    before: &[u8],
    texels: impl FnOnce() -> Option<&'a [u8]>,
) {
    use crate::land::{count, spent, stat};
    // Asked for once, whichever way it is written.
    let mut texels = Some(texels);
    let mut data: Option<Option<&'a [u8]>> = None;
    let mut texels = move || *data.get_or_insert_with(|| texels.take().and_then(|f| f()));
    let asked = std::time::Instant::now();
    let mapping = if no_wait() { crate::watch::title_memory_reading_now() } else { Some(crate::watch::title_memory_reading()) };
    let locked = mapping.is_some();
    let step = {
        let _ticket_guard = landing_guard();
        let working = spent(stat::TB_WAIT, asked);
        if !ticket.valid.load(Ordering::Acquire) {
            stale();
            return;
        }
        if !locked {
            count(stat::TB_UNLOCKED, 1);
        }
        match land_once(footprints, rows, mips, layout, ticket, before, &mut texels) {
            Ok(put) if put.copy(locked) => {
                put.done(working);
                Step::Done
            }
            Ok(put) => Step::Put(put),
            Err(Unput::Unread) if !locked => Step::Redo,
            Err(_) => Step::Done,
        }
        // (`TICKETS` goes before the lock is waited for below: a change of
        // mapping holding that lock may be waiting for `TICKETS`.)
    };
    drop(mapping);
    if matches!(step, Step::Done) {
        return;
    }
    // Without the lock a page was away for the moment: with it, again.
    count(stat::TB_RELOCKED, 1);
    let again = std::time::Instant::now();
    let _mapping = crate::watch::title_memory_reading();
    let _ticket_guard = landing_guard();
    let working = spent(stat::TB_WAIT, again);
    if !ticket.valid.load(Ordering::Acquire) {
        stale();
        return;
    }
    let put = match step {
        Step::Put(put) => Ok(put),
        _ => land_once(footprints, rows, mips, layout, ticket, before, &mut texels),
    };
    if let Ok(put) = put {
        put.copy(true);
        put.done(working);
    }
}

/// Why [`land_once`] has nothing to put.
enum Unput {
    /// Left out for good: the title's since, no texels, not tilable.
    LeftOut,
    /// Title memory could not be read (a page away; without the lock maybe
    /// only for the moment of a change beside it).
    Unread,
}

/// Of [`write`], with `TICKETS` held and the ticket valid: title memory read,
/// looked at and the texels tiled into it.
fn land_once<'a>(
    footprints: &[D3D12_PLACED_SUBRESOURCE_FOOTPRINT],
    rows: &[u32],
    mips: u32,
    layout: &victory_formats::texture::Layout,
    ticket: &Ticket,
    before: &[u8],
    texels: &mut impl FnMut() -> Option<&'a [u8]>,
) -> Result<Put, Unput> {
    let (at, end) = (ticket.at, ticket.end);
    let size = end - at;
    let mut tiled = Tiled::new(size);
    // Keep title bytes the subresources do not cover. (Without the lock a
    // page away for the moment fails this; the caller tries again with it.)
    if !crate::host::read_into(at as *const u8, &mut tiled) {
        return Err(Unput::Unread);
    }
    // From kyokyotosh/VIctory-6700XT cdb1b9ac2: not over memory the title
    // took for something else since the list was prepared.
    // (No snapshot: the target was made with the look off, a live A/B.)
    let check = check() && !before.is_empty();
    if check {
        let landed = LANDED.lock().unwrap_or_else(|e| e.into_inner());
        let ours = landed.as_ref().and_then(|l| l.get(&at)).map(Vec::as_slice).filter(|o| o.len() == size);
        if !untouched(&tiled, before, ours) {
            static TAKEN: AtomicU64 = AtomicU64::new(0);
            let skipped = TAKEN.fetch_add(1, Ordering::Relaxed) + 1;
            if skipped.is_power_of_two() {
                tracing::warn!(
                    skipped,
                    at = format_args!("{at:#x}"),
                    bytes = size,
                    "a texture read-back left out: the title wrote its memory after the list was prepared (VICTORY_TEXBACK_CHECK)"
                );
            }
            return Err(Unput::LeftOut);
        }
    }
    let Some(data) = texels() else { return Err(Unput::LeftOut) };
    // Only the subresources written, and for a copy only the pages that
    // change (vilocity ee93826c8): what title memory held, to compare.
    let subs = ticket.subs.load(Ordering::Relaxed);
    let old = ticket.copy.then(|| tiled.0.clone());
    for (i, (footprint, &rows)) in footprints.iter().zip(rows).enumerate() {
        if !has(subs, i) {
            continue;
        }
        let (mip, slice) = (i as u32 % mips, i as u32 / mips);
        let f = footprint.Footprint;
        let pitch = f.RowPitch as usize;
        let from = footprint.Offset as usize;
        let linear = &data[from..from + pitch * rows as usize * f.Depth as usize];
        if let Err(e) = layout.tile(&mut tiled, mip, slice, linear, pitch, pitch * rows as usize) {
            static ONCE: std::sync::Once = std::sync::Once::new();
            // The line names the swizzle mode (cblvictoryvi 925633ccb).
            ONCE.call_once(|| {
                tracing::warn!(?e, mip, slice, swizzle = ?layout.desc.swizzle, "a texture copied back could not be tiled")
            });
            return Err(Unput::LeftOut);
        }
    }
    let runs = old.map(|old| changed_pages(&old, &tiled));
    Ok(Put { at, tiled, runs, check })
}

/// A buffer texels are tiled into: with [`parallel`], each thread keeps the
/// last one let go (up to [`Tiled::KEPT`]) for its next landing, rather than
/// zeroing a new one each time. From bymsec/victory-rx580 4ff8206, from
/// ITzNomadic/VIctory ce8f46eb (GPL-3).
struct Tiled(Vec<u8>);

thread_local! {
    static TILED: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

impl Tiled {
    /// The largest buffer a thread keeps.
    const KEPT: usize = 4 << 20;

    /// `size` bytes; with [`parallel`] what they hold is left over from a
    /// landing before (the caller reads title memory over all of them).
    fn new(size: usize) -> Self {
        if !parallel() {
            return Self(vec![0u8; size]);
        }
        let mut kept = TILED.with(|t| std::mem::take(&mut *t.borrow_mut()));
        kept.resize(size, 0);
        Self(kept)
    }
}

impl Drop for Tiled {
    fn drop(&mut self) {
        let mut v = std::mem::take(&mut self.0);
        if !parallel() || v.capacity() == 0 || v.capacity() > Self::KEPT {
            return;
        }
        // (A thread gone: let go.)
        let _ = TILED.try_with(|t| {
            let mut t = t.borrow_mut();
            if t.capacity() < v.capacity() {
                // (Its bytes stay: the next landing reads over them.)
                *t = std::mem::take(&mut v);
            }
        });
    }
}

impl std::ops::Deref for Tiled {
    type Target = Vec<u8>;
    fn deref(&self) -> &Vec<u8> {
        &self.0
    }
}

impl std::ops::DerefMut for Tiled {
    fn deref_mut(&mut self) -> &mut Vec<u8> {
        &mut self.0
    }
}

/// Whether no two of `backs` overlap, nor any of them one of `others`
/// (other writes of the same lists, which may overlap each other).
fn disjoint(backs: &[(usize, usize)], others: &[(usize, usize)]) -> bool {
    let overlap = |(a0, a1): (usize, usize), (b0, b1): (usize, usize)| a0 < b1 && b0 < a1;
    backs.iter().enumerate().all(|(i, &a)| backs[i + 1..].iter().chain(others).all(|&b| !overlap(a, b)))
}

/// With [`parallel`]: lands `backs` (the texture read-backs of lists that
/// have run, in order) together, on the landing threads, when no two of them
/// overlap nor any one `others` (the lists' other writes into title memory:
/// in whatever order they then go, each lands where nothing else of these
/// lists writes); each [`land`] of them after is left out. Whether they were
/// landed (if not, [`land`] lands each, in order, as before).
///
/// Not with [`asynchronous`] (they go to its thread in order).
// From bymsec/victory-rx580 4ff8206, from ITzNomadic/VIctory ce8f46eb (GPL-3)
pub(crate) fn land_batch(backs: &[&Back], others: &[(usize, usize)]) -> bool {
    if !parallel() || asynchronous() || backs.len() < 2 {
        return false;
    }
    let ranges: Vec<(usize, usize)> = backs.iter().map(|b| b.range()).collect();
    if !disjoint(&ranges, others) {
        return false;
    }
    crate::land::each(backs.len(), &|i| land(backs[i]));
    for back in backs {
        back.batched.store(true, Ordering::Release);
    }
    true
}

const PAGE: usize = 4096;

/// The runs of 4 KiB pages in which `new` differs from `old` (same length),
/// as byte ranges. From voidopcode/vilocity ee93826c8.
fn changed_pages(old: &[u8], new: &[u8]) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (i, (a, b)) in old.chunks(PAGE).zip(new.chunks(PAGE)).enumerate() {
        if a == b {
            continue;
        }
        let (start, end) = (i * PAGE, i * PAGE + b.len());
        match runs.last_mut() {
            Some(last) if last.1 == start => last.1 = end,
            _ => runs.push((start, end)),
        }
    }
    runs
}

/// The most bytes of texels that wait for [`writer`] (16 GB machines): with
/// more, the landing thread waits for it, as it did for the write itself.
const PENDING_MOST: usize = 64 << 20;

/// What waits to be written, by title address: of several for one address
/// only the newest is kept, and they are taken in the order they were sent
/// (the megafork's map, with the order and the bytes kept beside it).
struct Pending<T> {
    by_at: std::collections::HashMap<usize, (u64, usize, T)>,
    sent: u64,
    bytes: usize,
}

impl<T> Pending<T> {
    fn new() -> Self {
        Self { by_at: std::collections::HashMap::new(), sent: 0, bytes: 0 }
    }

    /// Whether one more for `at` must wait: `most` bytes wait already, and
    /// it would not take the place of one of them.
    fn full(&self, at: usize, most: usize) -> bool {
        self.bytes >= most && !self.by_at.contains_key(&at)
    }

    /// Puts `item` of `bytes` for `at`; whether it replaced an older one.
    fn put(&mut self, at: usize, bytes: usize, item: T) -> bool {
        self.sent += 1;
        self.bytes += bytes;
        match self.by_at.insert(at, (self.sent, bytes, item)) {
            Some((_, old, _)) => {
                self.bytes -= old;
                true
            }
            None => false,
        }
    }

    /// Everything that waits, oldest first.
    fn take(&mut self) -> Vec<T> {
        let mut all: Vec<(u64, usize, T)> = self.by_at.drain().map(|(_, v)| v).collect();
        all.sort_unstable_by_key(|v| v.0);
        self.bytes = 0;
        all.into_iter().map(|v| v.2).collect()
    }
}

/// The thread that writes read-backs into title memory, and what waits for it.
struct Writer {
    waiting: Mutex<Pending<Landing>>,
    more: std::sync::Condvar,
    /// The writer took what waited.
    less: std::sync::Condvar,
}

impl Writer {
    fn send(&self, landing: Landing) {
        // A copy's read-back holds only the subresources it wrote: a newer
        // one of the same allocation does not take its place (its own key,
        // the ticket's heap address, never a title allocation's).
        let at = if landing.ticket.copy { Arc::as_ptr(&landing.ticket) as usize } else { landing.ticket.at };
        let mut waiting = self.waiting.lock().unwrap_or_else(|e| e.into_inner());
        while waiting.full(at, PENDING_MOST) {
            waiting = self.less.wait(waiting).unwrap_or_else(|e| e.into_inner());
        }
        if waiting.put(at, landing.data.len(), landing) {
            crate::land::count(crate::land::stat::TB_REPLACED, 1);
        }
        drop(waiting);
        self.more.notify_one();
    }
}

/// The writer, if its thread could be started (if not, landings are written
/// where they are made, as before).
fn writer() -> Option<&'static Writer> {
    static WRITER: OnceLock<Option<&'static Writer>> = OnceLock::new();
    *WRITER.get_or_init(|| {
        let writer: &'static Writer =
            Box::leak(Box::new(Writer { waiting: Mutex::new(Pending::new()), more: std::sync::Condvar::new(), less: std::sync::Condvar::new() }));
        let started = std::thread::Builder::new().name("texture read-backs".into()).spawn(move || {
            loop {
                let batch: Vec<Landing> = {
                    let mut waiting = writer.waiting.lock().unwrap_or_else(|e| e.into_inner());
                    while waiting.by_at.is_empty() {
                        waiting = writer.more.wait(waiting).unwrap_or_else(|e| e.into_inner());
                    }
                    waiting.take()
                };
                writer.less.notify_all();
                for l in &batch {
                    write(&l.footprints, &l.rows, l.mips, &l.layout, &l.ticket, &l.before, || Some(&l.data));
                }
            }
        });
        match started {
            Ok(_) => {
                tracing::info!("texture read-backs are written into title memory by a thread of their own (VICTORY_TEXBACK_ASYNC=1)");
                Some(writer)
            }
            Err(e) => {
                tracing::warn!(error = %e, "no thread for texture read-backs: they are written where they land");
                None
            }
        }
    })
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_readbacks_for_changed_allocations_are_invalidated() {
        let first = track(91, 0x1000, 0x2000, false, u64::MAX);
        let next = track(92, 0x2000, 0x3000, false, u64::MAX);
        let far = track(93, 0x4000, 0x5000, false, u64::MAX);

        remapped(0x0f00, 0x200);
        assert!(!first.valid.load(Ordering::Acquire));
        assert!(next.valid.load(Ordering::Acquire));
        replaced(0x2000);
        assert!(!next.valid.load(Ordering::Acquire));
        assert!(far.valid.load(Ordering::Acquire));

        released(93);
        assert!(!far.valid.load(Ordering::Acquire));
        assert!(track(94, 0x2000, 0x3000, false, u64::MAX).valid.load(Ordering::Acquire));
    }

    // VICTORY_TEXBACK_MAKE_NO_WAIT: a ticket looked up beside a change is
    // registered only if no change was told to the tickets in between, and
    // every change after its registration invalidates it as any other.
    #[test]
    fn a_ticket_made_beside_a_change_is_registered_only_with_no_change_in_between() {
        let seen = REMAPS.load(Ordering::SeqCst);
        remapped(0x7_0000_0000, 0x1000);
        assert!(track_if(96, 0x6_0000_0000, 0x6_0000_1000, false, u64::MAX, Some(seen)).is_none());
        // (Other tests change mappings beside this one: until none did.)
        let ticket = (0..1000)
            .find_map(|_| {
                let seen = REMAPS.load(Ordering::SeqCst);
                track_if(97, 0x6_0000_0000, 0x6_0000_1000, false, u64::MAX, Some(seen))
            })
            .expect("a quiet moment");
        assert!(ticket.valid.load(Ordering::Acquire));
        remapped(0x6_0000_0800, 0x100);
        assert!(!ticket.valid.load(Ordering::Acquire));
    }

    // From voidopcode/vilocity ee93826c8.
    #[test]
    fn a_copy_goes_back_whatever_is_made_or_let_go_there_but_not_after_a_remap() {
        let copy = track(95, 0x8000, 0x9000, true, 1);
        released(95);
        replaced(0x8000);
        assert!(copy.valid.load(Ordering::Acquire));
        remapped(0x8800, 0x100);
        assert!(!copy.valid.load(Ordering::Acquire));
    }

    #[test]
    fn only_changed_pages_go_back() {
        let old = vec![0u8; 4096 * 5 + 100];
        let mut new = old.clone();
        new[4096 + 7] = 1;
        new[4096 * 2] = 1;
        new[4096 * 5 + 99] = 1;
        assert_eq!(changed_pages(&old, &new), vec![(4096, 4096 * 3), (4096 * 5, 4096 * 5 + 100)]);
        assert!(changed_pages(&old, &old).is_empty());
    }

    #[test]
    fn subresource_bits() {
        assert!(has(sub_bits(Some(3)), 3) && !has(sub_bits(Some(3)), 2));
        assert!(has(sub_bits(None), 0) && has(sub_bits(Some(70)), 5));
        // Past the 64th, every subresource goes back.
        assert!(has(sub_bits(Some(1)), 80));
    }

    #[test]
    fn of_several_readbacks_for_one_allocation_the_newest_is_written_in_the_order_sent() {
        let mut pending = Pending::new();
        assert!(!pending.put(0x1000, 10, "a1"));
        assert!(!pending.put(0x2000, 20, "b1"));
        assert!(pending.put(0x1000, 30, "a2"));
        assert!(!pending.put(0x3000, 5, "c1"));
        assert_eq!(pending.bytes, 55);
        // a2 took a1's place, and is newer than b1: written after it.
        assert_eq!(pending.take(), ["b1", "a2", "c1"]);
        assert_eq!(pending.bytes, 0);
        assert!(pending.take().is_empty());
        // One sent after a take is not replaced by anything taken.
        assert!(!pending.put(0x1000, 10, "a3"));
        assert_eq!(pending.take(), ["a3"]);
    }

    #[test]
    fn waiting_readbacks_are_bounded_in_bytes() {
        let mut pending = Pending::new();
        assert!(!pending.full(0x1000, 100));
        pending.put(0x1000, 60, ());
        pending.put(0x2000, 60, ());
        // Over the bound: a new allocation waits, a newer copy of one that
        // waits does not (it takes the older one's place).
        assert!(pending.full(0x3000, 100));
        assert!(!pending.full(0x1000, 100));
        pending.put(0x1000, 60, ());
        assert_eq!(pending.bytes, 120);
        pending.take();
        assert!(!pending.full(0x3000, 100));
    }

    /// Memory the title took for something else after the list was prepared
    /// is not landed on; what our own last landing left there is not someone
    /// else's write (kyokyotosh/VIctory-6700XT cdb1b9ac2).
    #[test]
    fn a_landing_goes_only_where_no_one_else_wrote() {
        let before = vec![1u8; 64];
        let mut now = before.clone();
        assert!(untouched(&now, &before, None));
        // Our last landing changed the second piece: still ours to land on.
        now[8..16].fill(7);
        let ours = now.clone();
        assert!(untouched(&now, &before, Some(&ours)));
        assert!(!untouched(&now, &before, None));
        // The title then zeroed a record in the last piece.
        now[56..64].fill(0);
        assert!(!untouched(&now, &before, Some(&ours)));
        // No snapshot of the range's size: not landed.
        assert!(!untouched(&now, &[], Some(&ours)));
    }

    // From bymsec/victory-rx580 4ff8206.
    #[test]
    fn readbacks_land_together_only_where_nothing_else_writes() {
        assert!(disjoint(&[(0x1000, 0x2000), (0x2000, 0x3000), (0x5000, 0x6000)], &[]));
        assert!(!disjoint(&[(0x1000, 0x2000), (0x1800, 0x2800)], &[]));
        assert!(!disjoint(&[(0x1000, 0x3000), (0x1200, 0x1400)], &[]));
        // Other writes may overlap each other, not a read-back.
        assert!(disjoint(&[(0x1000, 0x2000)], &[(0x3000, 0x3010), (0x3008, 0x3018)]));
        assert!(!disjoint(&[(0x1000, 0x2000), (0x4000, 0x5000)], &[(0x4ff8, 0x5000)]));
    }

    #[test]
    fn readback_buffers_pool_by_power_of_two_up_to_16_mib() {
        assert_eq!(pool_size(1, true), 64 << 10);
        assert_eq!(pool_size(64 << 10, true), 64 << 10);
        assert_eq!(pool_size((256 * 256 * 4) * 4 / 3, true), 512 << 10);
        assert_eq!(pool_size(16 << 20, true), 16 << 20);
        assert_eq!(pool_size((16 << 20) + 1, true), 0);
        assert_eq!(pool_size(1, false), 0);
    }
}
