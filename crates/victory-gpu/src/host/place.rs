//! The title's buffer copies, done on the card at their place in the list
//! (`VICTORY_COPIES_IN_PLACE`, on by default; `0`: all at submission, on the
//! CPU, as before).
//!
//! A buffer copy was done in title memory when its list was submitted, before
//! any draw of the submission ran, and the host copies refreshed after it.
//! That is another order than the list's: draws ahead of the copy read what
//! it put; of two copies to the same bytes with a draw behind each, both
//! draws read the second; a source that a dispatch of the same submission
//! writes first was read as it was before it; and a destination the
//! submissions in the air still read changed under them (where its host copy
//! has one side only, `crate::shadow::card_all`).
//!
//! Now the list copies, in the destination's host copy: out of the source's
//! host copy where shaders write that one, else out of upload memory of the
//! list that takes the source's bytes when the list is submitted (a source
//! shaders never wrote is the title's CPU's, or a copy's put there earlier in
//! the submission). What is written there is a shader's write from then on:
//! the bytes are declared, and what the card made of them is put into title
//! memory before the title is told of the submission.
//!
//! Title memory takes the copy at submission as well, as it did: fills of
//! upload memory, textures and host copies that lie over the same bytes read
//! it there. The reference of the destination's host copy takes the same
//! bytes ([`Shadow::placed_copy`]), so what the landing finds is what the card
//! made of them afterwards (a counter copied to zero and counted up; a source
//! that a shader wrote in between), and nothing is sent up over it. Where
//! flights in the air may write the source or the destination this is left to
//! the landing: what they wrote is not in title memory yet, and what they
//! will put there must not stand over this copy's bytes. If a step of the
//! submission reads the destination on the CPU, it waits for them instead
//! ([`Placed::waits`]).
//!
//! Copies to memory that has no host copy yet are done as before: nothing on
//! the card has read or written it. So are those of more than 8 MiB out of
//! memory shaders do not write (streaming).

use super::*;
use crate::shadow::Shadow;

pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COPIES_IN_PLACE").is_none_or(|v| v != "0"))
}

/// The most bytes copied out of memory shaders do not write.
const MOST: usize = 8 << 20;

/// Since the last frame-rate line: copies at their place, their bytes, those
/// out of a host copy, and texture copies out of one.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What the CPU does at submission for a copy at its place in a list.
pub(super) struct Placed {
    pub(super) dst: usize,
    pub(super) src: usize,
    pub(super) len: usize,
    /// The destination's host copy.
    pub(super) shadow: std::sync::Arc<Shadow>,
    /// Upload memory the list copies from, to be given the source's bytes.
    from: Option<usize>,
}

impl Placed {
    /// Whether flights that write `written` are waited for.
    pub(super) fn waits(&self, written: &[(usize, usize)]) -> Waits {
        let source = touches(written, self.src, self.src + self.len);
        if source && self.from.is_some() {
            return Waits::Yes;
        }
        match source || touches(written, self.dst, self.dst + self.len) {
            true => Waits::ForReaders,
            false => Waits::No,
        }
    }

    /// At submission, in the order of the steps: the list's upload memory
    /// takes the source's bytes and, if `free` (no flight in the air may write
    /// source or destination), title memory at the destination does. Gives
    /// the bytes if it took them.
    ///
    /// With `feeding` ([`feeds_on`]), when title memory at the destination is
    /// not given the bytes (not `free`) but the list's upload memory is: those
    /// bytes as well, second, for the fills behind it ([`Feeds`]).
    pub(super) fn prepare(&self, free: bool, feeding: bool) -> (Option<Vec<u8>>, Option<Vec<u8>>) {
        if !free && self.from.is_none() {
            return (None, None);
        }
        let mut bytes = vec![0u8; self.len];
        // (What is not there reads as zeros, as any copy's source.)
        copy_mapped(bytes.as_mut_ptr(), self.src as *const u8, self.len, false);
        if let Some(to) = self.from {
            // SAFETY: the list's own upload memory of that many bytes.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), to as *mut u8, self.len) };
        }
        if !free {
            return (None, feeding.then_some(bytes));
        }
        (self.put_in_title(bytes), None)
    }

    /// The free half of [`Placed::prepare`]: title memory at the destination
    /// takes `bytes`.
    fn put_in_title(&self, bytes: Vec<u8>) -> Option<Vec<u8>> {
        // Into memory in place the card reads at once: not under a frame
        // still on the card ([`super::frameholds`]).
        super::frameholds::before_in_place_write(self.dst, &bytes);
        copy_mapped(self.dst as *mut u8, bytes.as_ptr(), self.len, true);
        super::upcheck::wrote("a copy at its place, at submission", self.src as u64, 0, self.dst, &bytes, None);
        crate::watch::wrote(self.dst, self.len);
        // Title memory that is not all there was left alone.
        let mut there = vec![0u8; self.len];
        (read_into(self.dst as *const u8, &mut there) && there == bytes).then_some(bytes)
    }
}

/// Whether a fill of upload memory that reads only bytes a copy at its place
/// ahead of it in the submission wrote is given that copy's bytes, taken of
/// its source at submission, instead of waiting for the flights that may
/// write the copy's destination (`VICTORY_PLACED_FEEDS=1`; off by default:
/// it waits, as before).
///
/// The title writes its ring of constants on the card: a buffer copy of a few
/// hundred bytes out of its own memory, at its place in a list, and the
/// constant buffers of draws behind it read those bytes, fills of upload
/// memory. The skinning passes of flights in the air declare the whole heap
/// the ring lies in written, so the fill counts as held up by them; done on
/// the card ([`super::card_steps`]) it would run in front of all the lists,
/// ahead of the copy, and is refused ("a copy at its place in a list writes
/// what it reads"). The submission then waited for every flight up to the
/// last that declared the heap, 30-45 ms (run t48-check: 3.06 ms a frame in
/// 0.087 waits). That wait is already only for the flights that declare what
/// is read (`relay_wait`, not a settle of all), but the flight that declares
/// the heap is the last one sent, so it is a wait for all the same.
///
/// Why the bytes are the same. After that wait no flight is in the air, the
/// copy is free and title memory at its destination takes the bytes of its
/// source as they are at its step ([`Placed::prepare`]); the fill reads them
/// there at its step, behind. Here the copy's source is not written by any
/// flight in the air (else the copy itself waits, [`Waits::Yes`]), nor by a
/// copy ahead of it in the submission, so its bytes at its step are the same
/// before and after the wait, and they are the ones the list's upload memory
/// takes. What a flight writes at the destination comes ahead of this copy
/// on the queue, and is overwritten by it on the card as in title memory. A
/// fill is fed only if each of its bytes lies in such a copy's destination
/// (one, or several side by side) and no step between the copy and the fill
/// writes title memory there: a title copy (on the CPU or the card), another
/// copy at its place (of whatever source), or a step of ours (anywhere) ends
/// the feed, and so does a write to another address that shows the same
/// pages ([`written_places`]). The look before the submission ([`Feeds::step`],
/// against what flights may write) and the steps themselves (against the
/// bytes taken) walk the same order with the same rules; where a copy is
/// found free when its step is done, title memory has its bytes and the fill
/// reads them there.
pub(super) fn feeds_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on() && crate::switch::on("VICTORY_PLACED_FEEDS"))
}

/// Since the last frame-rate line ([`feeds_on`]): fills given a copy's bytes
/// when the steps were done, their bytes; submissions that would have waited
/// for flights without the feeds and did not.
pub(super) static FEEDS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

std::thread_local! {
    /// [`feeds_on`]: whether a look at the submission on this thread found
    /// a fill that flights hold up fed by a copy at its place ([`Feeds::fed`]).
    static FED_HELD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// [`FED_HELD`], taken (and cleared).
pub(super) fn fed_held_take() -> bool {
    FED_HELD.replace(false)
}

/// A fill that `held` (flights hold it up) was found fed.
pub(super) fn fed_held(held: bool) {
    if held {
        FED_HELD.set(true);
    }
}

/// For the frame-rate line.
pub(super) fn feeds_log(frames: f64) {
    if !feeds_on() {
        return;
    }
    let f: Vec<f64> = FEEDS.iter().map(|f| f.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    tracing::info!(
        "fills given the bytes of a copy at its place ahead of them, per frame (VICTORY_PLACED_FEEDS): {:.2} fills, {:.1} KB; \
         {:.3} waits for flights avoided",
        f[0],
        f[1] / 1024.0,
        f[2],
    );
}

/// The title memory whose bytes, for the steps behind, are those copies at
/// their place in the submission took of their sources ([`feeds_on`]): ranges
/// (from, to) apart from one another, each with `T` (nothing for the look
/// ahead, the bytes for the steps).
pub(super) struct Feeds<T> {
    ranges: Vec<(usize, usize, T)>,
    /// The look ahead: title memory copies of the submission so far write
    /// (from, to), on the CPU or maybe on the card; `None`: any.
    copied: Option<Vec<(usize, usize)>>,
}

impl<T> Default for Feeds<T> {
    fn default() -> Self {
        Feeds {
            ranges: Vec::new(),
            copied: Some(Vec::new()),
        }
    }
}

impl<T> Feeds<T> {
    pub(super) fn clear(&mut self) {
        self.ranges.clear();
        self.copied = Some(Vec::new());
    }

    /// Title memory `[at, at + len)` is written: what it may change feeds
    /// nothing any more.
    pub(super) fn wrote(&mut self, at: usize, len: usize) {
        if self.ranges.is_empty() || len == 0 {
            return;
        }
        match written_places(at, len) {
            Some(places) => self.ranges.retain(|r| !touches(&places, r.0, r.1)),
            None => self.ranges.clear(),
        }
    }

    /// A copy at its place to `[dst, dst + len)` feeds what lies there with
    /// `t` (after [`Feeds::wrote`] of it).
    pub(super) fn put(&mut self, dst: usize, len: usize, t: T) {
        if len > 0 {
            self.ranges.push((dst, dst + len, t));
        }
    }

    /// The look ahead: a copy writes `[dst, dst + len)`.
    fn copied_into(&mut self, dst: usize, len: usize) {
        if let Some(copied) = self.copied.as_mut()
            && len > 0
        {
            copied.push((dst, dst + len));
        }
    }

    /// The look ahead: whether a copy so far writes title memory that
    /// `[src, src + len)` may show (those bytes, or another address that
    /// shows one of their pages, [`written_places`]).
    fn source_copied(&self, src: usize, len: usize) -> bool {
        let Some(copied) = self.copied.as_ref() else {
            return true;
        };
        if copied.is_empty() {
            return false;
        }
        match written_places(src, len) {
            Some(places) => copied.iter().any(|c| touches(&places, c.0, c.1)),
            None => true,
        }
    }

    /// What feeds all of `[src, src + len)`, one copy's destination or
    /// several side by side: each piece (from, to) in order, with where its
    /// copy's destination begins and its `T`; `None` if a byte is not fed.
    pub(super) fn fed(&self, src: usize, len: usize) -> Option<Vec<(usize, usize, usize, &T)>> {
        let end = src.checked_add(len)?;
        if self.ranges.is_empty() || src >= end {
            return None;
        }
        let mut pieces: Vec<(usize, usize, usize, &T)> = self
            .ranges
            .iter()
            .filter(|r| r.0 < end && src < r.1)
            .map(|r| (r.0.max(src), r.1.min(end), r.0, &r.2))
            .collect();
        pieces.sort_unstable_by_key(|p| p.0);
        let mut at = src;
        for p in &pieces {
            if p.0 != at {
                return None;
            }
            at = p.1;
        }
        (at == end).then_some(pieces)
    }
}

impl Feeds<()> {
    /// The look ahead, in the order of the steps: what `step` does to the
    /// feeds, with flights in the air writing `written`; whether it is a
    /// fill that is fed.
    ///
    /// A copy whose source a copy ahead of it in the submission writes feeds
    /// nothing: that one may be done on the card ([`super::card_steps`]), and
    /// then title memory, where the copy's bytes are taken, has not got its
    /// bytes. (When the steps are done the feeds are not asked: the bytes
    /// taken are those the card copies, and title memory then has none other
    /// unless flights were waited for, which leaves no copy on the card.)
    pub(super) fn step(&mut self, step: &Step, written: &[(usize, usize)]) -> bool {
        match step {
            &Step::Copy(dst, _, len) => {
                self.wrote(dst, len);
                self.copied_into(dst, len);
                false
            }
            Step::Placed(p) => {
                self.wrote(p.dst, p.len);
                if p.from.is_some() && !touches(written, p.src, p.src + p.len) && !self.source_copied(p.src, p.len) {
                    self.put(p.dst, p.len, ());
                }
                self.copied_into(p.dst, p.len);
                false
            }
            Step::Run(_) => {
                self.ranges.clear();
                self.copied = None;
                false
            }
            &Step::Fill(_, src, len, _) => self.fed(src, len).is_some(),
            Step::Refresh(..) | Step::Host(..) | Step::GpuWrite(..) | Step::Texture(_) => false,
        }
    }
}

/// Whether a copy waits for flights before its submission is prepared: not;
/// yes, as it takes a source on the CPU that they may write; or only if
/// another step of the submission reads its destination on the CPU.
pub(super) enum Waits {
    No,
    ForReaders,
    Yes,
}

/// Whether a step of `runs` reads on the CPU what one of their copies at its
/// place, ahead of it, waits for its readers ([`Waits::ForReaders`]) with. (A
/// reader ahead of the copy wants what was there before it, and the steps are
/// done in this order: `VICTORY_PLACED_READERS=0` counts those as well, as
/// before.)
pub(super) fn read_by(runs: &[&HostList], written: &[(usize, usize)]) -> bool {
    static ALL: OnceLock<bool> = OnceLock::new();
    let all = *ALL.get_or_init(|| std::env::var_os("VICTORY_PLACED_READERS").is_some_and(|v| v == "0"));
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    let waits = |p: &Placed| matches!(p.waits(written), Waits::ForReaders);
    if all {
        for list in runs {
            let steps = &list.deferred().copies;
            let placed = steps.iter().filter_map(|s| if let Step::Placed(p) = s { Some(p) } else { None });
            let placed: Vec<_> = placed.filter(|p| waits(p)).map(|p| (p.dst, p.dst + p.len)).collect();
            join_ranges(&mut ranges, placed);
        }
    }
    // (`VICTORY_PLACED_FEEDS`: a fill fed by a copy ahead reads its bytes.)
    let mut feeds = feeds_on().then(Feeds::<()>::default);
    runs.iter().any(|list| {
        list.deferred().copies.iter().any(|step| {
            let fed = feeds.as_mut().is_some_and(|f| f.step(step, written));
            // What reads, by kind ([`READERS`]).
            let (read, kind) = match step {
                Step::Placed(p) => {
                    let read = p.from.is_some() && touches(&ranges, p.src, p.src + p.len);
                    if !all && waits(p) {
                        join_ranges(&mut ranges, [(p.dst, p.dst + p.len)]);
                    }
                    (read, 0)
                }
                _ if ranges.is_empty() => (false, 0),
                &Step::Copy(_, src, len) => (touches(&ranges, src, src + len), 1),
                &Step::Fill(_, src, len, _) => {
                    let read = touches(&ranges, src, src + len);
                    if fed {
                        fed_held(read);
                    }
                    (read && !fed, 2)
                }
                Step::Texture(staging) => {
                    let (at, len) = staging.memory();
                    (touches(&ranges, at, at + len), 3)
                }
                Step::Host(_, (from, to)) => (touches(&ranges, *from, *to), 4),
                _ => (false, 0),
            };
            #[cfg(feature = "diagnostics")]
            if read {
                READERS[kind].fetch_add(1, Ordering::Relaxed);
            }
            let _ = kind;
            read
        })
    })
}

/// Diagnostics: the steps found reading what a copy at its place writes
/// ([`read_by`]) since the last frame line: another such copy, a buffer copy,
/// a fill, a texture, a step of ours.
#[cfg(feature = "diagnostics")]
pub(super) static READERS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Everything recorded so far is done, and seen, before what follows.
///
/// # Safety
/// An open list.
pub(super) unsafe fn wait_for_all(host: &Host, list: &ID3D12GraphicsCommandList) {
    static ENHANCED: OnceLock<bool> = OnceLock::new();
    let enhanced = *ENHANCED.get_or_init(|| {
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        // SAFETY: a feature structure of its size.
        let known = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS12,
                (&raw mut o).cast(),
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
            )
        };
        known.is_ok() && o.EnhancedBarriersSupported.as_bool()
    });
    // SAFETY: the caller's.
    unsafe {
        if enhanced && let Ok(list) = list.cast::<ID3D12GraphicsCommandList7>() {
            let all = [D3D12_GLOBAL_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_ALL,
                SyncAfter: D3D12_BARRIER_SYNC_ALL,
                AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
                AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
            }];
            list.Barrier(&[D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_GLOBAL,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pGlobalBarriers: all.as_ptr(),
                },
            }]);
            return;
        }
        let alias = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                    pResourceBefore: std::mem::ManuallyDrop::new(None),
                    pResourceAfter: std::mem::ManuallyDrop::new(None),
                }),
            },
        };
        let uav = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(None),
                }),
            },
        };
        list.ResourceBarrier(&[alias, uav]);
    }
}

/// Whether copies at their place hand their buffers back to common
/// (`VICTORY_PLACE_COMMON=0`: not, as before). A copy promotes its
/// destination to COPY_DEST, a write state that holds to the end of the
/// ExecuteCommandLists call, so a root view later in the list and the card
/// compare list sent with the runs could not promote it again (D3D12 debug
/// layer id 538). From TaynanGT/Vice-Tay 6ca29bc1b8 (Belobug#425,
/// MamaLeVrai) = ProjectLeonida/mandy 71282aca79.
fn back_to_common() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PLACE_COMMON").is_none_or(|v| v != "0"))
}

/// After a copy at its place: its destination back to common (see
/// [`back_to_common`]), then [`wait_for_all`].
///
/// # Safety
/// An open list; a live buffer the copy just wrote.
unsafe fn dest_back_to_common(host: &Host, list: &ID3D12GraphicsCommandList, buffer: &ID3D12Resource) {
    // SAFETY: the caller's.
    unsafe {
        if back_to_common() {
            list.ResourceBarrier(&[transition(buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)]);
        }
        wait_for_all(host, list);
    }
}

/// The host copy of `[src, src + len)` if shaders write it: what it holds at
/// a place in a list is not what title memory holds at submission.
fn shaders_own(src: usize, len: usize) -> Option<std::sync::Arc<Shadow>> {
    crate::shadow::peek(src as u64, len as u64)
        .filter(|s| owned(s.written(), s.in_place(), s.stores_kept(), by_address_sources()))
}

/// From trustno1-coder/VIctory-NVIDIA 1788f1117. `VICTORY_BVH_SIZE_COPY=1`
/// (off unless asked for): a source that shaders store in by address without
/// declaring it (the ray-tracing structure builder's compacted sizes, which
/// the title copies from where the builder put them to its own structures in
/// the same list) is copied out of its host copy on the card at the copy's
/// place, as a declared one is. Off, such a source counts as the title's
/// CPU's, and the copy takes the bytes title memory has at submission: the
/// sizes from before the builder stored them.
///
/// eikkapine/victory-amd 484955d76b turns this on with the builder. Here
/// compacted sizes are answered at the builder's call instead
/// (`VICTORY_BVH_SIZE_ANSWER`, on with the builder, `crate::dxr_sizes`): the
/// slot holds the builder's maximum at submission and the builder's later
/// store is kept out of title memory, so a copy at submission is already
/// right. Taking the source from the card at the copy's place would bring
/// back the builder's own store, which that design keeps out (it lands
/// frames late, maybe another structure's). So this is the fallback for
/// `VICTORY_BVH_SIZE_ANSWER=0` only: with answers on it stays off.
pub(crate) fn by_address_sources() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var_os("VICTORY_BVH_SIZE_COPY").is_some_and(|v| v == "1");
        let on = size_copy_on(asked, crate::dxr_sizes::answers());
        if asked && !on {
            tracing::warn!(
                "VICTORY_BVH_SIZE_COPY=1 is left off: compacted sizes are answered at the builder's call (VICTORY_BVH_SIZE_ANSWER=0 to use it)"
            );
        }
        on
    })
}

/// [`by_address_sources`] of the switch and whether sizes are answered.
/// From eikkapine/victory-amd 484955d76b (one owner of the size slots).
fn size_copy_on(asked: bool, answers: bool) -> bool {
    asked && !answers
}

/// With [`by_address_sources`]: small copies that could not be placed, put
/// behind their list (`late`) or left at submission; a "bvh size copy" line
/// now and then. From eikkapine/victory-amd 484955d76b.
fn size_copy_counted(late: bool) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    let n = COUNTS[usize::from(late)].fetch_add(1, Relaxed) + 1;
    if late && (n.is_power_of_two() || n.is_multiple_of(5000)) {
        tracing::info!(
            "bvh size copy: {n} small copies out of the builder's sizes done behind their list, {} other small copies left at submission",
            COUNTS[0].load(Relaxed)
        );
    }
}

/// Whether a source's host copy is the shaders' ([`shaders_own`]): written by
/// declared shader writes, or (`by_address`, [`by_address_sources`]) stored in
/// by address; never one that is title memory itself. Pure, for testing.
fn owned(written: bool, in_place: bool, stores_kept: bool, by_address: bool) -> bool {
    !in_place && (written || (by_address && stores_kept))
}

/// With [`by_address_sources`]: a copy of at most this many bytes out of a
/// buffer the builder stores in by address, into memory without a host copy,
/// goes behind the list ([`late_size_copy`]).
const LATE_MOST: usize = 64;

/// `VICTORY_BVH_SIZE_COPY=1`: whether a copy that cannot be placed is one of
/// the builder's sizes into memory the card does not hold (the title's own
/// objects, which its CPU reads): then it is done when the list has run, as a
/// bottom-of-pipe write, from title memory, which by then has what the card
/// stored. Otherwise it stays at submission.
pub(crate) fn late_size_copy(dst: usize, src: usize, len: usize) -> bool {
    if !by_address_sources()
        || len > LATE_MOST
        || crate::shadow::peek(dst as u64, len as u64).is_some_and(|s| !s.in_place())
    {
        return false;
    }
    let late = match crate::shadow::peek(src as u64, len as u64) {
        // (A size the builder stored there comes back with the landing of its
        // list: `crate::memory::small` declares it.)
        None => crate::memory::in_size_pages(src as u64, len as u64),
        Some(s) => owned(s.written(), s.in_place(), s.stores_kept(), true),
    };
    size_copy_counted(late);
    late
}

impl HostList {
    /// Copies `len` bytes of title memory at `src` to `dst`, at this place of
    /// the list (see the file). `false` if it is to be done at submission.
    pub(crate) fn place_copy(&self, dst: usize, src: usize, len: usize) -> bool {
        if !on() {
            return false;
        }
        let Some(host) = host() else {
            return false;
        };
        let Some(to) = crate::shadow::peek(dst as u64, len as u64).filter(|s| !s.in_place()) else {
            return false;
        };
        let own = shaders_own(src, len);
        let scratch = match &own {
            Some(_) => None,
            None if len <= MOST => match self.scratch_at(len as u64) {
                Some(scratch) => Some(scratch),
                None => return false,
            },
            None => return false,
        };
        let at = to.offset(dst as u64);
        // What the title's CPU wrote around and under it so far goes first.
        to.used_as(crate::volume::COPY);
        to.refresh(self, dst as u64, len as u64);
        // SAFETY (both): an open list; live buffers (the list holds the
        // copies and its scratch memory), ranges inside them.
        unsafe { wait_for_all(host, &self.list) };
        match (&own, &scratch) {
            (Some(from), _) => {
                from.used_as(crate::volume::COPY);
                from.refresh(self, src as u64, len as u64);
                let offset = from.offset(src as u64);
                if from.buffer.as_raw() == to.buffer.as_raw() {
                    let Some(between) = self.between(host, len as u64) else {
                        return false;
                    };
                    unsafe {
                        self.list.CopyBufferRegion(&between, 0, &from.buffer, offset, len as u64);
                        if back_to_common() {
                            // The host copy was promoted to a copy's source: back to
                            // common, so it can be promoted to the destination below.
                            self.list.ResourceBarrier(&[
                                transition(&between, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE),
                                transition(&from.buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON),
                            ]);
                        } else {
                            self.list.ResourceBarrier(&[transition(&between, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                        }
                        wait_for_all(host, &self.list);
                        self.list.CopyBufferRegion(&to.buffer, at, &between, 0, len as u64);
                    }
                } else {
                    unsafe { self.list.CopyBufferRegion(&to.buffer, at, &from.buffer, offset, len as u64) };
                }
                STATS[2].fetch_add(1, Ordering::Relaxed);
            }
            (None, Some((from, offset, _))) => unsafe {
                self.list.CopyBufferRegion(&to.buffer, at, from, *offset, len as u64);
            },
            (None, None) => return false,
        }
        // SAFETY: an open list; the buffer the copy just wrote.
        unsafe { dest_back_to_common(host, &self.list, &to.buffer) };
        STATS[0].fetch_add(1, Ordering::Relaxed);
        STATS[1].fetch_add(len as u64, Ordering::Relaxed);
        to.gpu_writes(self, dst as u64, len as u64);
        let mut deferred = self.deferred();
        deferred.copies.push(Step::Placed(Placed {
            dst,
            src,
            len,
            shadow: to,
            from: scratch.map(|s| s.2 as usize),
        }));
        deferred.title_written_at(dst, len);
        self.changed_something();
        true
    }

    /// For a copy of `[src, src + len)` into a texture: a buffer (readable by
    /// copies) that holds what shaders wrote there, at this place of the list.
    /// `None` where shaders do not write it.
    pub(crate) fn place_source(&self, src: usize, len: usize) -> Option<ID3D12Resource> {
        if !on() {
            return None;
        }
        let host = host()?;
        let from = shaders_own(src, len)?;
        let between = self.between(host, len as u64)?;
        from.used_as(crate::volume::COPY);
        from.refresh(self, src as u64, len as u64);
        STATS[3].fetch_add(1, Ordering::Relaxed);
        // SAFETY: an open list; live buffers, ranges inside them.
        unsafe {
            wait_for_all(host, &self.list);
            self.list.CopyBufferRegion(&between, 0, &from.buffer, from.offset(src as u64), len as u64);
            self.list.ResourceBarrier(&[transition(&between, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            wait_for_all(host, &self.list);
        }
        Some(between)
    }

    /// A buffer on the card for this recording alone.
    fn between(&self, host: &Host, len: u64) -> Option<ID3D12Resource> {
        let buffer = host.uav_buffer(len.next_multiple_of(1 << 16))?;
        name(&buffer, || "bytes between copies".into());
        self.keep(&buffer);
        Some(buffer)
    }
}

#[cfg(test)]
mod tests {
    /// What feeds a fill: all its bytes in one copy's destination, until a
    /// write there or near it ([`super::Feeds`]).
    #[test]
    fn feeds_end_where_title_memory_is_written() {
        let mut f = super::Feeds::<Vec<u8>>::default();
        assert!(f.fed(1000, 10).is_none());
        f.put(1000, 500, (0..500).map(|i| i as u8).collect());
        let pieces = f.fed(1100, 100).unwrap();
        assert_eq!(pieces.len(), 1);
        let (at, to, from, bytes) = pieces[0];
        assert_eq!((at, to, from, bytes[at - from]), (1100, 1200, 1000, 100));
        assert!(f.fed(1000, 500).is_some());
        // Not all of it there, or nothing.
        assert!(f.fed(900, 200).is_none());
        assert!(f.fed(1400, 101).is_none());
        assert!(f.fed(1200, 0).is_none());
        // Written elsewhere: still fed; written there, at one byte: not.
        f.wrote(1500, 100);
        f.wrote(0, 1000);
        assert!(f.fed(1100, 100).is_some());
        f.wrote(1499, 1);
        assert!(f.fed(1100, 100).is_none());
        // A later copy over part of an earlier: the later alone feeds.
        f.put(1000, 100, vec![1; 100]);
        f.wrote(1050, 100);
        f.put(1050, 100, vec![2; 100]);
        assert!(f.fed(1000, 10).is_none());
        assert_eq!(f.fed(1060, 10).unwrap()[0].3[0], 2);
        // Side by side: fed by both, in order.
        f.put(1150, 50, vec![3; 50]);
        let pieces = f.fed(1100, 80).unwrap();
        assert_eq!(pieces.iter().map(|p| (p.0, p.1, p.2)).collect::<Vec<_>>(), [(1100, 1150, 1050), (1150, 1180, 1150)]);
        // A gap between: not.
        f.put(1300, 50, vec![4; 50]);
        assert!(f.fed(1180, 150).is_none());
        f.clear();
        assert!(f.fed(1060, 10).is_none());
    }

    /// The look ahead: a source a copy so far wrote feeds nothing.
    #[test]
    fn sources_copied_ahead_are_seen() {
        let mut f = super::Feeds::<()>::default();
        assert!(!f.source_copied(100, 10));
        f.copied_into(105, 1);
        assert!(f.source_copied(100, 10));
        assert!(!f.source_copied(106, 10));
        assert!(!f.source_copied(90, 15));
        f.copied = None;
        assert!(f.source_copied(5000, 1));
        f.clear();
        assert!(!f.source_copied(5000, 1));
    }

    #[test]
    fn by_address_sources_are_the_shaders_only_when_asked() {
        // (written, in place, stores kept, switch)
        assert!(super::owned(true, false, false, false));
        assert!(!super::owned(true, true, false, false));
        assert!(!super::owned(false, false, true, false));
        assert!(super::owned(false, false, true, true));
        assert!(!super::owned(false, true, true, true));
        assert!(!super::owned(false, false, false, true));
    }

    #[test]
    fn size_copies_yield_to_answered_sizes() {
        // (asked, sizes answered)
        assert!(super::size_copy_on(true, false));
        assert!(!super::size_copy_on(true, true));
        assert!(!super::size_copy_on(false, false));
    }

    /// What copies with two sides cost to make (ignored: a measurement for
    /// `VICTORY_CARD_ALL`): buffers of 64 KiB on the card and in the PC's
    /// memory.
    #[test]
    #[ignore]
    fn small_buffers_cost() {
        let Some(host) = super::host() else {
            return;
        };
        const N: usize = 1000;
        let used = || host.video_memory().map_or(0, |m| m[1] >> 20);
        let before = used();
        let t = std::time::Instant::now();
        let card: Vec<_> = (0..N).map(|_| host.uav_buffer(1 << 16)).collect();
        let card_us = t.elapsed().as_micros() as f64 / N as f64;
        let after = used();
        let t = std::time::Instant::now();
        let pc: Vec<_> = (0..N).map(|_| host.shared_buffer(1 << 16)).collect();
        let pc_us = t.elapsed().as_micros() as f64 / N as f64;
        println!(
            "{N} buffers of 64 KiB: on the card {card_us:.0} us each, {} MB of its memory; in the PC's memory {pc_us:.0} us each",
            after.saturating_sub(before)
        );
        drop((card, pc));
    }
}
