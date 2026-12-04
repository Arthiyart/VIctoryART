//! Diagnostics: where the card's time goes, pass by pass
//! (`VICTORY_GPU_PROFILE=1`; `=N`: one frame in N; unset or `0`: off, and
//! then nothing is made, recorded or locked: every entry point returns on a
//! cached flag).
//!
//! Two kinds of GPU timestamps share one query heap and one mapped
//! read-back buffer:
//!
//! - in the host lists ([`ListProf`]): one at the list's start, one each
//!   time the work recorded next belongs to another group (another of the
//!   title's pipelines, or a pass of ours: a clamp, the ambient stand-in, a
//!   copy, the host upscaler), and one at its end. The difference between
//!   two consecutive stamps is the card's time for that group (what the
//!   card overlaps between groups goes to the later one; the sum is the
//!   list's own span). A list takes the stamps in chunks of [`CHUNK`]; they
//!   are read and given back at the list's reset, which comes only after
//!   the list's last submission finished: the reset is the fence guard.
//! - around lists of ours sent apart from the title's ([`Seg`]): prebuilt
//!   lists of one timestamp each, as `spans.rs` makes, reserved with the
//!   fence value whose signal follows them (trustno1 2cffd2df's guard): the
//!   whole submission, the card compare in it, the card sync list (sends to
//!   the card copies and their hash passes) and the copy-back fetches.
//!
//! What the frame-rate line gets ([`line`]): the card's measured time per
//! frame, by category, and the 25 groups that took longest.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use super::Host;

/// Stamps of the host lists, in chunks.
const LIST_STAMPS: u32 = 1 << 18;
/// Stamps a list takes at a time.
const CHUNK: u32 = 32;
const CHUNKS: u32 = LIST_STAMPS / CHUNK;
/// One-stamp lists for the brackets around whole lists ([`Seg`]), after
/// the list stamps in the heap.
const SLOTS: u32 = 4096;
/// A bracket slot whose list is waited for by the thread that sent it: it
/// is read and freed by [`Waited::done`], never by a fence.
const SYNC: u64 = u64::MAX - 1;

/// `VICTORY_GPU_PROFILE`: 0 off; N, one frame in N.
pub(crate) fn every() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| parse_every(std::env::var("VICTORY_GPU_PROFILE").ok().as_deref()))
}

fn parse_every(v: Option<&str>) -> u64 {
    v.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0)
}

/// The profile's stamps are made: for the profile, for the coarse split
/// of every frame (`VICTORY_GPU_SPLIT`, [`super::gpusplit`]), or for the
/// shader cost table (`VICTORY_SHADER_COST`, [`super::shadercost`]).
#[inline]
pub(crate) fn on() -> bool {
    every() != 0 || super::gpusplit::on() || super::shadercost::on()
}

/// One frame in N is timed: every frame with the split, else the shader
/// cost's N, else the profile's (0: none).
fn sample_every() -> u64 {
    if super::gpusplit::on() {
        1
    } else if super::shadercost::on() {
        super::shadercost::every()
    } else {
        every()
    }
}

/// Whether what is recorded now is timed (the frame being presented next
/// is one of the one in N; with the split, every frame).
fn sampled_now() -> bool {
    let n = sample_every();
    n != 0 && crate::frame::current().is_multiple_of(n)
}

/// What one host list stamped. Empty (no allocation) unless the profile is
/// on and the list was opened in a timed frame.
#[derive(Default)]
pub(crate) struct ListProf {
    /// Timed since it was opened.
    active: bool,
    /// Ran out of chunks: nothing of this recording is read.
    dead: bool,
    /// Its last stamp and the resolves are recorded.
    closed: bool,
    chunks: Vec<u32>,
    /// Group `i` begins at stamp `i`; one more stamp when closed.
    marks: Vec<Mark>,
    /// The group open: a pipeline's host object, or an [`Own`]'s key.
    open: usize,
    /// With the split: the last title pipeline seen (its pipeline state),
    /// its part and (`=2`) its label, and whether the group open is one
    /// indirect execution or dispatch timed on its own.
    pso: usize,
    part: Option<super::gpusplit::Part>,
    pso_label: u32,
    single: bool,
}

/// With `VICTORY_GPU_SPLIT=2`: the key of a group of one call.
const SINGLE_KEY: usize = usize::MAX;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Mark {
    label: u32,
    draws: u32,
    dispatches: u32,
    indirect: u32,
}

impl Drop for ListProf {
    fn drop(&mut self) {
        if !self.chunks.is_empty() {
            give_chunks(std::mem::take(&mut self.chunks));
        }
    }
}

/// The work a draw or dispatch call counts as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Op {
    Draw,
    Dispatch,
}

/// What the profile groups by.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum Cat {
    RtWalk,
    Builder,
    Raster,
    Compute,
    Post,
    Upscaler,
    TitleCopies,
    Ours,
}

const CATS: [Cat; 8] = [Cat::RtWalk, Cat::Builder, Cat::Raster, Cat::Compute, Cat::Post, Cat::Upscaler, Cat::TitleCopies, Cat::Ours];

impl Cat {
    fn name(self) -> &'static str {
        match self {
            Cat::RtWalk => "RT walks/resolves",
            Cat::Builder => "BVH builder",
            Cat::Raster => "raster geometry",
            Cat::Compute => "lighting/compute",
            Cat::Post => "post",
            Cat::Upscaler => "upscaler",
            Cat::TitleCopies => "title copies",
            Cat::Ours => "ours",
        }
    }
}

/// Passes of ours (and the title's own non-draw work) timed as groups of
/// their own inside host lists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Own {
    /// From the list's start to its first group.
    Head,
    /// The title's copies, read-backs and resolves.
    TitleCopy,
    /// The clamp of an indirect execution's arguments.
    Clamp,
    /// The stand-in for the indirect light, and the light probe.
    Ambient,
    /// Copies of host textures of ours (aliases, host copies made over).
    TextureCopy,
    /// Uploads of title texels into host textures.
    TextureUpload,
    /// Copies of title memory done on the card (`VICTORY_CARD_STEPS`).
    CardSteps,
    /// The host FidelityFX upscaler (FSR 4).
    Upscaler,
    /// What closing a list records (indirect commons, budget notes,
    /// textures sent back): with the parts below apart, what is left, and
    /// the card finishing the title's last work before it.
    Close,
    /// At the list's close: depth textures brought up to date from their
    /// colour twins (copies and plane passes).
    CloseTwins,
    /// At the list's close: textures shaders wrote copied into read-back
    /// buffers (`crate::texback`).
    CloseBack,
    /// At the list's close: the indirect budget's notes copied out to the
    /// memory the CPU maps (statistics only; `VICTORY_LEAN_CLOSE`).
    CloseNotes,
    /// The present list: the copy to the swap chain, the composition of
    /// two planes, the panel, frame generation's prepare.
    Present,
}

const OWNS: [Own; 13] = [
    Own::Head,
    Own::TitleCopy,
    Own::Clamp,
    Own::Ambient,
    Own::TextureCopy,
    Own::TextureUpload,
    Own::CardSteps,
    Own::Upscaler,
    Own::Close,
    Own::CloseTwins,
    Own::CloseBack,
    Own::CloseNotes,
    Own::Present,
];

impl Own {
    /// Its group key: small numbers no host object has.
    fn key(self) -> usize {
        self as usize + 1
    }

    fn label(self) -> u32 {
        self as u32
    }

    fn name(self) -> &'static str {
        match self {
            Own::Head => "title: list start to first draw (title barriers/clears, our transitions)",
            Own::TitleCopy => "title: copies, read-backs, resolves",
            Own::Clamp => "ours: indirect argument clamps",
            Own::Ambient => "ours: ambient stand-in / light probe",
            Own::TextureCopy => "ours: texture alias / host copies",
            Own::TextureUpload => "ours: texture uploads (title texels to host textures)",
            Own::CardSteps => "ours: card steps (title copies done on the card)",
            Own::Upscaler => "host FidelityFX upscaler (FSR 4)",
            Own::Close => "ours: list close work (indirect commons, barriers; the card finishing the list's last work)",
            Own::CloseTwins => "ours: list close: depth textures from their colour twins",
            Own::CloseBack => "ours: list close: textures shaders wrote, into read-back buffers",
            Own::CloseNotes => "ours: list close: indirect budget notes copied out",
            Own::Present => "ours: present list (copy to the swap chain, composition, panel, frame generation prepare)",
        }
    }

    fn cat(self) -> Cat {
        match self {
            Own::Head | Own::TitleCopy => Cat::TitleCopies,
            Own::Upscaler => Cat::Upscaler,
            _ => Cat::Ours,
        }
    }
}

/// Lists of ours timed whole, by brackets around them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Seg {
    /// A submission's lists (preludes and the title's), the compare apart.
    Submission,
    /// The compare of the card copies, behind a submission's lists.
    Compare,
    /// The list that sends to the card copies and hashes them.
    CardSync,
    /// A fetch of what shaders wrote to the card copies (copy-back).
    Fetch,
    /// A host list's prelude (state transitions, depth twin copies, texture
    /// uploads), stamped inside the prelude list itself: it lies inside its
    /// submission's bracket, so it is not added to the card's busy time
    /// again; it splits the submissions' "preludes and gaps" in two.
    Prelude,
}

const SEGS: usize = 5;

impl Seg {
    fn index(self) -> usize {
        self as usize
    }
}

/// A group's name and kind.
#[derive(Clone, Debug, PartialEq)]
struct Label {
    name: String,
    cat: Cat,
    rt: bool,
    builder: bool,
    /// Its part in the split (ours and the split's own groups; `None`: a
    /// pipeline only the profile named).
    part: Option<super::gpusplit::Part>,
}

/// One group's sums.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Entry {
    ticks: u64,
    groups: u64,
    draws: u64,
    dispatches: u64,
    indirect: u64,
}

/// What was read since the last line.
#[derive(Debug, Default)]
struct Agg {
    entries: HashMap<u32, Entry>,
    /// Ticks per [`Seg`], and how many.
    segs: [u64; SEGS],
    seg_count: [u64; SEGS],
    /// Ticks of the host lists' own spans, and how many lists.
    lists: u64,
    list_count: u64,
    /// Lists or brackets whose stamps were not all written (never sent, or
    /// read too early), lists out of chunks, brackets not reserved.
    unread: u64,
    dead: u64,
    skipped: u64,
    /// Stamps read, and the first begin and last end of the brackets read
    /// (the split's span).
    stamps: u64,
    seg_first: u64,
    seg_last: u64,
}

impl Agg {
    /// A list's stamps `values` (one more than `marks`): each group's time
    /// is the difference to the next stamp. False (nothing added) if a
    /// stamp was not written or they go backwards.
    fn add_list(&mut self, values: &[u64], marks: &[Mark]) -> bool {
        if values.len() != marks.len() + 1 || values.contains(&0) || values.windows(2).any(|w| w[1] < w[0]) {
            self.unread += 1;
            return false;
        }
        for (i, m) in marks.iter().enumerate() {
            let e = self.entries.entry(m.label).or_default();
            e.ticks += values[i + 1] - values[i];
            e.groups += 1;
            e.draws += u64::from(m.draws);
            e.dispatches += u64::from(m.dispatches);
            e.indirect += u64::from(m.indirect);
        }
        self.lists += values[values.len() - 1] - values[0];
        self.list_count += 1;
        self.stamps += values.len() as u64;
        true
    }

    fn add_seg(&mut self, seg: Seg, begin: u64, end: u64) {
        if begin == 0 || end == 0 || end < begin {
            self.unread += 1;
            return;
        }
        self.segs[seg.index()] += end - begin;
        self.seg_count[seg.index()] += 1;
        self.stamps += 2;
        self.seg_first = if self.seg_first == 0 { begin } else { self.seg_first.min(begin) };
        self.seg_last = self.seg_last.max(end);
    }
}

/// A bracket waiting for its fence.
#[derive(Clone, Copy, Debug)]
struct Pending {
    begin: u32,
    end: u32,
    seg: Seg,
    target: u64,
}

/// The heap, the read-back buffer and the bracket lists: made once.
struct Dev {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
    /// The mapped read-back buffer, a u64 per stamp.
    data: usize,
    ticks_per_ms: f64,
    _allocator: ID3D12CommandAllocator,
    /// One list per bracket slot: a timestamp and its resolve.
    slots: Vec<ID3D12CommandList>,
}

// SAFETY: free-threaded D3D12 objects; the mapping is read and written only
// for stamps whose GPU writes are fenced as described at each access.
unsafe impl Send for Dev {}
unsafe impl Sync for Dev {}

struct State {
    free: Vec<u32>,
    slot_fence: Vec<u64>,
    next_slot: usize,
    pending: Vec<Pending>,
    labels: Vec<Label>,
    by_name: HashMap<String, u32>,
    agg: Agg,
}

impl State {
    fn new() -> Self {
        let mut labels: Vec<Label> = OWNS
            .iter()
            .map(|o| Label {
                name: o.name().to_owned(),
                cat: o.cat(),
                rt: false,
                builder: false,
                part: Some(super::gpusplit::own_part(*o)),
            })
            .collect();
        // The split's groups of the title's work, after ours ([`part_label`]).
        labels.extend(super::gpusplit::TITLE_PARTS.iter().map(|&p| Label {
            name: format!("title: {} (VICTORY_GPU_SPLIT group)", p.name()),
            cat: p.cat(),
            rt: p == super::gpusplit::Part::Rt,
            builder: p == super::gpusplit::Part::Builder,
            part: Some(p),
        }));
        State {
            free: (0..CHUNKS).rev().collect(),
            slot_fence: vec![0; SLOTS as usize],
            next_slot: 0,
            pending: Vec::new(),
            labels,
            by_name: HashMap::new(),
            agg: Agg::default(),
        }
    }
}

static DEV: OnceLock<Option<Dev>> = OnceLock::new();
static STATE: Mutex<Option<State>> = Mutex::new(None);
/// The fence value the next submission signals (at least), for brackets
/// sent where the submission's own value is not at hand.
static NEXT_SIGNAL: AtomicU64 = AtomicU64::new(0);

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

fn dev() -> Option<&'static Dev> {
    if let Some(dev) = DEV.get() {
        return dev.as_ref();
    }
    // (Not while the host is being made: lists made then go untimed.)
    let host = super::HOST.get().and_then(Option::as_ref)?;
    DEV.get_or_init(|| make_dev(host).inspect_err(|e| tracing::warn!(error = %e, "no GPU profile (VICTORY_GPU_PROFILE)")).ok())
        .as_ref()
}

fn make_dev(host: &Host) -> windows::core::Result<Dev> {
    let device = &host.device;
    let total = LIST_STAMPS + SLOTS;
    // SAFETY: plain object creation; the lists of one allocator are recorded
    // one after the other.
    unsafe {
        let mut heap: Option<ID3D12QueryHeap> = None;
        device.CreateQueryHeap(
            &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: total, NodeMask: 0 },
            &mut heap,
        )?;
        let heap = heap.ok_or_else(windows::core::Error::empty)?;
        let back = host.read_back_buffer(8 * u64::from(total)).ok_or_else(windows::core::Error::empty)?;
        let mut data = std::ptr::null_mut();
        back.Map(0, None, Some(&mut data))?;
        std::ptr::write_bytes(data.cast::<u64>(), 0, total as usize);
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
        let mut slots = Vec::with_capacity(SLOTS as usize);
        for s in 0..SLOTS {
            let at = LIST_STAMPS + s;
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
            list.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, at);
            list.ResolveQueryData(&heap, D3D12_QUERY_TYPE_TIMESTAMP, at, 1, &back, u64::from(at) * 8);
            list.Close()?;
            slots.push(list.cast()?);
        }
        let frequency = host.queue.GetTimestampFrequency()?;
        tracing::info!(
            every = every(),
            split = super::gpusplit::level(),
            shader_cost = super::shadercost::every(),
            frequency,
            "GPU profile on (VICTORY_GPU_PROFILE / VICTORY_GPU_SPLIT / VICTORY_SHADER_COST): host lists stamped per group, brackets around our own lists"
        );
        Ok(Dev {
            heap,
            back,
            data: data as usize,
            ticks_per_ms: frequency as f64 / 1000.0,
            _allocator: allocator,
            slots,
        })
    }
}

impl Dev {
    /// # Safety
    /// The stamp's GPU writes are done (its fence passed), or it is not
    /// written by the card any more and was zeroed.
    unsafe fn read(&self, at: u32) -> u64 {
        // SAFETY: inside the mapping (the caller's for the rest).
        unsafe { (self.data as *const u64).add(at as usize).read_volatile() }
    }

    /// # Safety
    /// Nothing the card runs writes those stamps now.
    unsafe fn zero(&self, from: u32, count: u32) {
        // SAFETY: inside the mapping; the CPU may write a read-back heap.
        unsafe { std::ptr::write_bytes((self.data as *mut u64).add(from as usize), 0, count as usize) };
    }
}

fn give_chunks(chunks: Vec<u32>) {
    if let Some(s) = state().as_mut() {
        s.free.extend(chunks);
    }
}

fn take_chunk() -> Option<u32> {
    let chunk = state().get_or_insert_with(State::new).free.pop()?;
    // SAFETY: a free chunk: its last list was reset (its last submission
    // finished) or dropped.
    unsafe { dev()?.zero(chunk * CHUNK, CHUNK) };
    Some(chunk)
}

impl ListProf {
    /// The list was made or reset (open, empty): its first stamp, in a timed
    /// frame.
    pub(crate) fn open(&mut self, list: &super::rec::Rec) {
        debug_assert!(self.chunks.is_empty());
        *self = ListProf::default();
        if !sampled_now() || dev().is_none() {
            return;
        }
        self.active = true;
        self.stamp(list, Own::Head.key(), Own::Head.label());
    }

    fn stamp(&mut self, list: &super::rec::Rec, key: usize, label: u32) -> bool {
        if !self.at(list) {
            return false;
        }
        self.marks.push(Mark { label, ..Mark::default() });
        self.open = key;
        true
    }

    /// Records the next stamp (index `marks.len()`).
    fn at(&mut self, list: &super::rec::Rec) -> bool {
        let Some(dev) = dev() else {
            self.dead = true;
            return false;
        };
        let n = self.marks.len() as u32;
        let chunk = (n / CHUNK) as usize;
        if chunk == self.chunks.len() {
            match take_chunk() {
                Some(c) => self.chunks.push(c),
                None => {
                    self.dead = true;
                    return false;
                }
            }
        }
        let at = self.chunks[chunk] * CHUNK + n % CHUNK;
        // SAFETY: an open list; our heap.
        unsafe { list.EndQuery(&dev.heap, D3D12_QUERY_TYPE_TIMESTAMP, at) };
        true
    }

    fn live(&self) -> bool {
        self.active && !self.dead && !self.closed
    }

    /// Work of ours (or the title's non-draw work) is recorded next.
    pub(crate) fn own(&mut self, list: &super::rec::Rec, own: Own) {
        if self.live() && self.open != own.key() && self.stamp(list, own.key(), own.label()) {
            self.single = false;
        }
    }

    /// A draw or dispatch of the host pipeline `key` is recorded next
    /// (`op` counts it, `None` only opens its group); `identity` names it
    /// the first time the profile sees its `name`.
    pub(crate) fn title(
        &mut self,
        list: &super::rec::Rec,
        key: usize,
        compute: bool,
        name: &str,
        identity: impl FnOnce() -> (String, Cat, bool, bool),
        op: Option<Op>,
    ) {
        if !self.live() {
            return;
        }
        // (The shader cost needs a group per pipeline: the split then sums
        // the groups by their pipelines' categories.)
        if super::gpusplit::on() && !super::shadercost::on() {
            self.title_split(list, key, compute, name, identity, op);
            return;
        }
        if self.open != key {
            let label = label_of(name, identity);
            if !self.stamp(list, key, label) {
                return;
            }
        }
        let Some(m) = self.marks.last_mut() else {
            return;
        };
        match op {
            Some(Op::Draw) => m.draws += 1,
            Some(Op::Dispatch) => m.dispatches += 1,
            None => {}
        }
    }

    /// The split's grouping ([`super::gpusplit`]): a stamp only when the
    /// kind of work changes; with `=2` also one before each dispatch (and
    /// each indirect execution, [`ListProf::indirect`]) and one after it.
    fn title_split(
        &mut self,
        list: &super::rec::Rec,
        key: usize,
        compute: bool,
        name: &str,
        identity: impl FnOnce() -> (String, Cat, bool, bool),
        op: Option<Op>,
    ) {
        use super::gpusplit;
        if self.part.is_none() || self.pso != key {
            let (part, label) = split_class(key, compute, name, identity);
            self.pso = key;
            self.part = Some(part);
            self.pso_label = label;
        }
        let Some(part) = self.part else { return };
        let singles = gpusplit::level() >= 2 && self.pso_label != u32::MAX;
        if singles && op == Some(Op::Dispatch) {
            // A dispatch timed on its own: to the next stamp.
            if !self.stamp(list, SINGLE_KEY, self.pso_label) {
                return;
            }
            self.single = true;
        } else if self.single && op.is_none() {
            // The next call's binding: left with the call timed on its own.
        } else if self.single || self.open != gpusplit::group_key(part) {
            if !self.stamp(list, gpusplit::group_key(part), part_label(part)) {
                return;
            }
            self.single = false;
        }
        let Some(m) = self.marks.last_mut() else {
            return;
        };
        match op {
            Some(Op::Draw) => m.draws += 1,
            Some(Op::Dispatch) => m.dispatches += 1,
            None => {}
        }
    }

    /// The group's last call was an indirect execution (with
    /// `VICTORY_GPU_SPLIT=2`, an indirect draw gets a group of its own from
    /// here: the execution is recorded right after).
    pub(crate) fn indirect(&mut self, list: &super::rec::Rec) {
        if !self.live() {
            return;
        }
        if super::gpusplit::level() >= 2 && !self.single && self.pso_label != u32::MAX && self.part.is_some() {
            let counted = self.marks.last_mut().is_some_and(|m| {
                let draw = m.draws > 0;
                if draw {
                    m.draws -= 1;
                }
                draw
            });
            if self.stamp(list, SINGLE_KEY, self.pso_label) {
                self.single = true;
                if counted && let Some(m) = self.marks.last_mut() {
                    m.draws += 1;
                }
            }
        }
        if let Some(m) = self.marks.last_mut() {
            m.indirect += 1;
        }
    }

    /// Before the list closes: its last stamp and the resolves.
    pub(crate) fn close(&mut self, list: &super::rec::Rec) {
        if !self.live() {
            return;
        }
        if !self.at(list) {
            return;
        }
        self.closed = true;
        let Some(dev) = dev() else { return };
        let stamps = self.marks.len() as u32 + 1;
        for (i, &chunk) in self.chunks.iter().enumerate() {
            let from = i as u32 * CHUNK;
            let count = stamps.saturating_sub(from).min(CHUNK);
            if count == 0 {
                break;
            }
            let at = chunk * CHUNK;
            // SAFETY: an open list; our heap and read-back buffer, the range
            // inside both.
            unsafe { list.ResolveQueryData(&dev.heap, D3D12_QUERY_TYPE_TIMESTAMP, at, count, &dev.back, u64::from(at) * 8) };
        }
    }

    /// At the list's reset (its last submission finished): what it stamped
    /// is read, and its chunks go back.
    pub(crate) fn reset(&mut self) {
        if self.chunks.is_empty() && !self.active {
            return;
        }
        let mut s = state();
        let s = s.get_or_insert_with(State::new);
        if self.dead {
            s.agg.dead += 1;
        } else if self.closed
            && let Some(dev) = dev()
        {
            let stamps = self.marks.len() + 1;
            let values: Vec<u64> = (0..stamps)
                .map(|n| {
                    let n = n as u32;
                    // SAFETY: the list's last submission finished: what its
                    // resolves wrote is there; never sent, the chunk is still
                    // zero.
                    unsafe { dev.read(self.chunks[(n / CHUNK) as usize] * CHUNK + n % CHUNK) }
                })
                .collect();
            s.agg.add_list(&values, &self.marks);
        }
        s.free.append(&mut self.chunks);
        *self = ListProf::default();
    }
}

/// The label of the split's group of the title's work `part`.
fn part_label(part: super::gpusplit::Part) -> u32 {
    let i = super::gpusplit::TITLE_PARTS.iter().position(|&p| p == part).unwrap_or(0);
    (OWNS.len() + i) as u32
}

/// The split's part of host pipeline `key` (and with `=2` its label, else
/// `u32::MAX`), found the first time from its identity.
fn split_class(
    key: usize,
    compute: bool,
    name: &str,
    identity: impl FnOnce() -> (String, Cat, bool, bool),
) -> (super::gpusplit::Part, u32) {
    use super::gpusplit;
    if let Some(c) = gpusplit::cached(key) {
        return c;
    }
    let (shown, cat, rt, builder) = identity();
    let part = gpusplit::title_part(cat, rt, builder, compute);
    let label = if gpusplit::level() >= 2 {
        let id = label_of(name, move || (shown, cat, rt, builder));
        if let Some(l) = state().as_mut().and_then(|s| s.labels.get_mut(id as usize))
            && l.part.is_none()
        {
            l.part = Some(part);
        }
        id
    } else {
        u32::MAX
    };
    gpusplit::remember(key, part, label);
    (part, label)
}

/// The label for a pipeline `name`, made by `identity` the first time.
fn label_of(name: &str, identity: impl FnOnce() -> (String, Cat, bool, bool)) -> u32 {
    if let Some(&id) = state().get_or_insert_with(State::new).by_name.get(name) {
        return id;
    }
    // (Outside the lock: it may decode the program.)
    let (shown, cat, rt, builder) = identity();
    let mut s = state();
    let s = s.get_or_insert_with(State::new);
    if let Some(&id) = s.by_name.get(name) {
        return id;
    }
    let id = s.labels.len() as u32;
    s.labels.push(Label { name: shown, cat, rt, builder, part: None });
    s.by_name.insert(name.to_owned(), id);
    id
}

/// What a title pipeline is: its shown name and category from its entry
/// names, its stages' kinds and ray-tracing work.
pub(crate) fn categorize(entries: &str, compute: bool, rt_work: Option<&str>, builder: bool) -> (Cat, bool) {
    let has = |words: &[&str]| words.iter().any(|w| entries.contains(w));
    let rt = rt_work.is_some() || has(&["Raytrac", "RayTrac", "BVH", "Bvh"]);
    let cat = if builder || matches!(rt_work, Some("rt-skinning" | "bvh-copy")) || has(&["BVH", "Bvh"]) {
        Cat::Builder
    } else if rt {
        Cat::RtWalk
    } else if has(&["FSR", "Fsr", "FidelityFX", "Ffx", "ffx", "CAS_", "Upscal", "Upsampl"]) && !has(&["Bloom"]) {
        Cat::Upscaler
    } else if has(&[
        "Post", "Bloom", "Tonemap", "ToneMap", "DOF", "DepthOfField", "MotionBlur", "TAA", "AntiAlias", "Lens", "Exposure", "Vignette",
        "FXAA", "SMAA", "Sharpen", "Grain", "ColorGrad", "ColourGrad", "LUT", "Luminance", "Histogram", "Composite",
    ]) {
        Cat::Post
    } else if compute
        || has(&["Light", "Deferred", "Ambient", "SSAO", "AO_", "Reflection", "Sky", "Fog", "Volumetric", "Shadow_Resolve", "GI"])
    {
        Cat::Compute
    } else {
        Cat::Raster
    };
    (cat, rt)
}

/// The identity of host pipeline `p` of the title's pipeline `this`, for
/// [`ListProf::title`].
pub(crate) fn identity(this: crate::object::This, p: &crate::pipeline::host::HostPipeline) -> (String, Cat, bool, bool) {
    use crate::pipeline::ray_tracing::{profile_entry, profile_work};
    let entries: Vec<String> = p.stages.iter().filter_map(|s| profile_entry(&s.shader)).collect();
    let entries = entries.join(" + ");
    let rt_work = p.stages.iter().find_map(|s| profile_work(&s.shader));
    let builder = crate::pipeline::is_builder(this);
    let (cat, rt) = categorize(&entries, p.compute, rt_work, builder);
    let mut shown = String::new();
    if !entries.is_empty() {
        shown.push_str(&entries);
        shown.push(' ');
    }
    if let Some(w) = rt_work {
        shown.push_str(&format!("({w}) "));
    }
    shown.push_str(&p.name);
    (shown, cat, rt, builder)
}

/// Reserves bracket slot `slot` for a list followed by the signal of
/// `target` without waiting. A failed reservation leaves its old fence, so
/// pending results are never taken for an unused slot. As `spans.rs`
/// (trustno1 2cffd2df, krofty).
fn reserve_slot(last_fence: &mut u64, completed: u64, target: u64) -> bool {
    if completed == u64::MAX || target == 0 || target == u64::MAX || (*last_fence != 0 && completed < *last_fence) {
        return false;
    }
    *last_fence = target;
    true
}

/// The brackets whose fence passed `completed` are read.
fn harvest(s: &mut State, dev: &Dev, completed: u64) {
    if completed == u64::MAX {
        return;
    }
    let mut i = 0;
    while i < s.pending.len() {
        let p = s.pending[i];
        if p.target <= completed {
            // SAFETY: the fence that follows both stamps' lists passed.
            let (a, b) = unsafe { (dev.read(LIST_STAMPS + p.begin), dev.read(LIST_STAMPS + p.end)) };
            s.agg.add_seg(p.seg, a, b);
            s.pending.swap_remove(i);
        } else {
            i += 1;
        }
    }
}

/// Up to `n` bracket slots, each zeroed and reserved for `target`.
fn reserve(host: &Host, target: u64, n: usize) -> Option<(Vec<u32>, Vec<ID3D12CommandList>)> {
    let dev = dev()?;
    // SAFETY: a plain query of the fence that follows the slots' lists.
    let completed = unsafe { host.fence.GetCompletedValue() };
    let mut guard = state();
    let s = guard.get_or_insert_with(State::new);
    harvest(s, dev, completed);
    let mut slots = Vec::with_capacity(n);
    let mut before = Vec::with_capacity(n);
    for _ in 0..n {
        let i = s.next_slot;
        let was = s.slot_fence[i];
        if !reserve_slot(&mut s.slot_fence[i], completed, target) {
            s.agg.skipped += 1;
            // Those taken by this call go back as they were (no list of
            // theirs was sent).
            for (i, was) in before {
                s.slot_fence[i] = was;
            }
            return None;
        }
        before.push((i, was));
        s.next_slot = (i + 1) % SLOTS as usize;
        slots.push(i as u32);
    }
    for &i in &slots {
        // SAFETY: a reserved slot whose earlier list ran (its fence passed)
        // or never was sent.
        unsafe { dev.zero(LIST_STAMPS + i, 1) };
    }
    let lists = slots.iter().map(|&i| dev.slots[i as usize].clone()).collect();
    Some((slots, lists))
}

/// The stamp lists around one submission, as [`Host::prof_submission`]
/// gives them.
pub(super) struct Around {
    pub(super) front: ID3D12CommandList,
    /// In front of the compare, if the submission has one.
    pub(super) compare: Option<ID3D12CommandList>,
    pub(super) behind: ID3D12CommandList,
}

/// A bracket sent by a thread that waits for it ([`Host::prof_sync`]).
pub(super) struct Waited {
    slots: [u32; 2],
    seg: Seg,
    pub(super) lists: [ID3D12CommandList; 2],
}

impl Waited {
    /// The thread waited for the list: its stamps are read and the slots
    /// freed.
    pub(super) fn done(self) {
        let Some(dev) = dev() else { return };
        let mut guard = state();
        let Some(s) = guard.as_mut() else { return };
        // SAFETY: the caller waited for the signal behind both lists.
        let (a, b) = unsafe { (dev.read(LIST_STAMPS + self.slots[0]), dev.read(LIST_STAMPS + self.slots[1])) };
        s.agg.add_seg(self.seg, a, b);
        for i in self.slots {
            s.slot_fence[i as usize] = 0;
        }
    }
}

/// Two stamps written inside a host list's prelude ([`Seg::Prelude`]):
/// at its start and at its end, each resolved into the read-back buffer by
/// the prelude itself. Reserved as [`Host::prof_bracket`]'s are (guarded by
/// a fence value some submissions on).
#[derive(Clone, Copy, Debug)]
pub(crate) struct PreludeStamp {
    slots: [u32; 2],
}

impl PreludeStamp {
    /// Records the stamp of the start (`end` false) or of the end into
    /// `list`, open, and its resolve.
    ///
    /// # Safety
    /// `list` is an open drawing-queue list.
    pub(crate) unsafe fn record(&self, list: &ID3D12GraphicsCommandList, end: bool) {
        let Some(dev) = dev() else { return };
        let at = LIST_STAMPS + self.slots[usize::from(end)];
        // SAFETY: the caller's; our heap and read-back buffer, a slot
        // reserved for this prelude.
        unsafe {
            list.EndQuery(&dev.heap, D3D12_QUERY_TYPE_TIMESTAMP, at);
            list.ResolveQueryData(&dev.heap, D3D12_QUERY_TYPE_TIMESTAMP, at, 1, &dev.back, u64::from(at) * 8);
        }
    }
}

/// The stamps of a prelude about to be recorded, in a timed frame
/// (`None`: off, not timed now, or no slot free).
pub(crate) fn prelude_stamp() -> Option<PreludeStamp> {
    if !on() || !sampled_now() {
        return None;
    }
    let host = super::host()?;
    let target = NEXT_SIGNAL.load(Ordering::Relaxed).checked_add(8)?;
    let (slots, _) = reserve(host, target, 2)?;
    state().as_mut()?.pending.push(Pending { begin: slots[0], end: slots[1], seg: Seg::Prelude, target });
    Some(PreludeStamp { slots: [slots[0], slots[1]] })
}

/// The next submission signals `value` at least (called under the
/// submission lock).
pub(super) fn next_signal(value: u64) {
    NEXT_SIGNAL.fetch_max(value, Ordering::Relaxed);
}

impl Host {
    /// The stamp lists around a submission whose lists are followed by the
    /// signal of `target`, in a timed frame. The caller holds the submission
    /// lock.
    pub(super) fn prof_submission(&self, target: u64, compare: bool) -> Option<Around> {
        if !on() || !sampled_now() {
            return None;
        }
        next_signal(target + 1);
        let (slots, mut lists) = reserve(self, target, if compare { 3 } else { 2 })?;
        let mut guard = state();
        let s = guard.as_mut()?;
        let behind = lists.pop()?;
        let stamp = if compare { lists.pop() } else { None };
        let front = lists.pop()?;
        s.pending.push(Pending { begin: slots[0], end: slots[1], seg: Seg::Submission, target });
        if compare {
            s.pending.push(Pending { begin: slots[1], end: slots[2], seg: Seg::Compare, target });
        }
        Some(Around { front, compare: stamp, behind })
    }

    /// The stamp lists around one list of ours sent apart (`seg`), whose
    /// fence value is not at hand: guarded by a value some submissions
    /// later than the next one, which can only be signalled after them.
    pub(super) fn prof_bracket(&self, seg: Seg) -> Option<[ID3D12CommandList; 2]> {
        if !on() || !sampled_now() {
            return None;
        }
        let target = NEXT_SIGNAL.load(Ordering::Relaxed).checked_add(8)?;
        let (slots, mut lists) = reserve(self, target, 2)?;
        let behind = lists.pop()?;
        let front = lists.pop()?;
        state().as_mut()?.pending.push(Pending { begin: slots[0], end: slots[1], seg, target });
        Some([front, behind])
    }

    /// The stamp lists around one list of ours that the calling thread
    /// sends and waits for: [`Waited::done`] after the wait.
    pub(super) fn prof_sync(&self, seg: Seg) -> Option<Waited> {
        if !on() || !sampled_now() {
            return None;
        }
        let (slots, mut lists) = reserve(self, SYNC, 2)?;
        let behind = lists.pop()?;
        let front = lists.pop()?;
        Some(Waited { slots: [slots[0], slots[1]], seg, lists: [front, behind] })
    }
}

/// For the frame-rate line, `frames` frames since the last: the card's
/// measured time per frame, by category, and the groups that took longest.
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let Some(dev) = DEV.get().and_then(Option::as_ref) else {
        return;
    };
    let Some(host) = super::host() else { return };
    // SAFETY: a plain query of our fence.
    let completed = unsafe { host.fence.GetCompletedValue() };
    let (agg, labels, keys) = {
        let mut guard = state();
        let Some(s) = guard.as_mut() else { return };
        harvest(s, dev, completed);
        // The shader cost sums by the pipelines' keys (their shaders).
        let keys: HashMap<u32, String> =
            if super::shadercost::on() { s.by_name.iter().map(|(k, &id)| (id, k.clone())).collect() } else { HashMap::new() };
        (std::mem::take(&mut s.agg), s.labels.clone(), keys)
    };
    if super::gpusplit::on() {
        let span = super::gpusplit::take_span(agg.seg_first, agg.seg_last);
        let input = split_input(&agg, &labels);
        // (The phases of `VICTORY_AB` sum the card's time; nothing without it.)
        crate::ab::card(super::gpusplit::card_time(&input, dev.ticks_per_ms, frames), frames);
        for line in super::gpusplit::report(&input, span, dev.ticks_per_ms, frames) {
            tracing::info!("{line}");
        }
    } else if every() != 0 {
        for line in report(&agg, &labels, dev.ticks_per_ms, sample_every() as f64 / frames, sample_every()) {
            tracing::info!("{line}");
        }
    }
    if super::shadercost::on() {
        let (rows, ours) = cost_rows(&agg, &keys);
        let busy = agg.segs.iter().sum();
        super::shadercost::add(&rows, ours, busy, frames, frames / sample_every() as f64, dev.ticks_per_ms);
    }
}

/// The shader cost's sums from what was read: the title pipelines' groups
/// by their keys, and the ticks of every other group.
fn cost_rows(agg: &Agg, keys: &HashMap<u32, String>) -> (Vec<(String, super::shadercost::Sum)>, u64) {
    let ours_groups = OWNS.len() + super::gpusplit::TITLE_PARTS.len();
    let mut ours = 0;
    let mut rows = Vec::with_capacity(agg.entries.len());
    for (&id, e) in &agg.entries {
        match keys.get(&id) {
            Some(key) if id as usize >= ours_groups => rows.push((
                key.clone(),
                super::shadercost::Sum { ticks: e.ticks, runs: e.groups, draws: e.draws, dispatches: e.dispatches, indirect: e.indirect },
            )),
            _ => ours += e.ticks,
        }
    }
    (rows, ours)
}

/// The split's sums from what was read: each group's ticks to its part
/// (a group of one call, `=2`, to its pipeline's part, and to its row).
fn split_input(agg: &Agg, labels: &[Label]) -> super::gpusplit::Input {
    use super::gpusplit::{Input, Part};
    let mut input = Input {
        submissions: agg.segs[Seg::Submission.index()],
        compare: agg.segs[Seg::Compare.index()],
        card_sync: agg.segs[Seg::CardSync.index()],
        fetch: agg.segs[Seg::Fetch.index()],
        preludes: agg.segs[Seg::Prelude.index()],
        prelude_count: agg.seg_count[Seg::Prelude.index()],
        lists: agg.lists,
        list_count: agg.list_count,
        submission_count: agg.seg_count[Seg::Submission.index()],
        stamps: agg.stamps,
        unread: agg.unread,
        dead: agg.dead,
        skipped: agg.skipped,
        ..Input::default()
    };
    let split_groups = OWNS.len() + super::gpusplit::TITLE_PARTS.len();
    for (&id, e) in &agg.entries {
        let Some(l) = labels.get(id as usize) else { continue };
        // (A pipeline named without its part: by its category.)
        let part = l.part.unwrap_or(match l.cat {
            Cat::RtWalk => Part::Rt,
            Cat::Builder => Part::Builder,
            Cat::Raster => Part::Graphics,
            Cat::Upscaler => Part::Upscaler,
            Cat::TitleCopies => Part::TitleCopies,
            Cat::Ours => Part::Close,
            Cat::Compute | Cat::Post => Part::Compute,
        });
        input.parts[part.index()] += e.ticks;
        if id as usize >= split_groups {
            input.singles.push((l.name.clone(), part, e.ticks, e.groups));
        }
    }
    input
}

/// The lines of the profile: `scale` turns ms read into ms per frame.
fn report(agg: &Agg, labels: &[Label], ticks_per_ms: f64, scale: f64, every: u64) -> Vec<String> {
    let ms = |ticks: u64| ticks as f64 / ticks_per_ms * scale;
    let seg = |s: Seg| ms(agg.segs[s.index()]);
    let lists = ms(agg.lists);
    let submissions = seg(Seg::Submission);
    let gaps = (submissions - lists).max(0.0);
    let total = submissions + seg(Seg::Compare) + seg(Seg::CardSync) + seg(Seg::Fetch);
    let mut lines = vec![format!(
        "GPU profile (VICTORY_GPU_PROFILE={every}): {total:.1} ms/frame measured on the card = submissions {submissions:.1} \
         (host lists {lists:.1}, preludes and gaps between lists {gaps:.1}) + card compare {:.1} + card sync {:.1} + copy-back fetches {:.1}; \
         {:.0} lists, {:.0} submissions timed per frame; {} unread, {} out of room, {} brackets skipped",
        seg(Seg::Compare),
        seg(Seg::CardSync),
        seg(Seg::Fetch),
        agg.list_count as f64 * scale,
        agg.seg_count[Seg::Submission.index()] as f64 * scale,
        agg.unread,
        agg.dead,
        agg.skipped,
    )];
    // The rows: every group, and our lists timed whole.
    let mut rows: Vec<(f64, String, Cat, bool, bool, Entry)> = agg
        .entries
        .iter()
        .filter_map(|(&id, e)| {
            let l = labels.get(id as usize)?;
            Some((ms(e.ticks), l.name.clone(), l.cat, l.rt, l.builder, *e))
        })
        .collect();
    // (The preludes' own stamps, inside the gaps: the gaps given in two.)
    let preludes = seg(Seg::Prelude).min(gaps);
    for (name, value) in [
        ("ours: preludes, their own time (transitions, depth twin copies, texture uploads)", preludes),
        ("ours: gaps between lists (the card between a submission's lists, and preludes not stamped)", gaps - preludes),
        ("ours: card compare", seg(Seg::Compare)),
        ("ours: card sync (sends to card copies, hash passes)", seg(Seg::CardSync)),
        ("ours: copy-back fetches (direct queue)", seg(Seg::Fetch)),
    ] {
        if value > 0.0 {
            rows.push((value, name.to_owned(), Cat::Ours, false, false, Entry::default()));
        }
    }
    let mut by_cat: HashMap<Cat, f64> = HashMap::new();
    for r in &rows {
        *by_cat.entry(r.2).or_default() += r.0;
    }
    let attributed: f64 = by_cat.values().sum();
    let cats: Vec<String> = CATS.iter().map(|c| format!("{} {:.1}", c.name(), by_cat.get(c).copied().unwrap_or(0.0))).collect();
    lines.push(format!(
        "GPU profile by category, ms/frame: {} | not in any group {:.1}",
        cats.join(" | "),
        (total - attributed).max(0.0)
    ));
    rows.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    for (i, (value, name, cat, rt, builder, e)) in rows.iter().take(25).enumerate() {
        let pct = if total > 0.0 { 100.0 * value / total } else { 0.0 };
        let mut kind = cat.name().to_owned();
        if *rt {
            kind.push_str(", RT");
        }
        if *builder {
            kind.push_str(", builder");
        }
        let name: String = name.chars().take(200).collect();
        lines.push(format!(
            "GPU profile #{:02}: {value:.2} ms/frame ({pct:.0}%) [{kind}] {name}: {:.1} calls/frame ({:.1} draws, {:.1} dispatches, {:.1} indirect) in {:.1} groups",
            i + 1,
            (e.draws + e.dispatches) as f64 * scale,
            e.draws as f64 * scale,
            e.dispatches as f64 * scale,
            e.indirect as f64 * scale,
            e.groups as f64 * scale,
        ));
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mark(label: u32, draws: u32, dispatches: u32) -> Mark {
        Mark { label, draws, dispatches, indirect: 0 }
    }

    #[test]
    fn our_groups_are_labelled_in_their_order() {
        // A group's label is its place in `OWNS`, which the state's labels
        // are made from.
        for (i, own) in OWNS.iter().enumerate() {
            assert_eq!(own.label() as usize, i);
            assert_eq!(own.key(), i + 1);
        }
        let names: std::collections::HashSet<&str> = OWNS.iter().map(|o| o.name()).collect();
        assert_eq!(names.len(), OWNS.len());
        assert!(OWNS.iter().filter(|o| o.name().starts_with("ours: list close")).all(|o| o.cat() == Cat::Ours));
    }

    #[test]
    fn the_switch_reads_a_frame_interval() {
        assert_eq!(parse_every(None), 0);
        assert_eq!(parse_every(Some("0")), 0);
        assert_eq!(parse_every(Some("1")), 1);
        assert_eq!(parse_every(Some(" 4 ")), 4);
        assert_eq!(parse_every(Some("yes")), 0);
    }

    #[test]
    fn each_group_gets_the_time_to_the_next_stamp() {
        let mut a = Agg::default();
        assert!(a.add_list(&[100, 110, 160, 165], &[mark(0, 0, 0), mark(9, 3, 0), mark(9, 0, 2)]));
        assert!(a.add_list(&[200, 230], &[mark(10, 1, 0)]));
        assert_eq!(a.entries[&0], Entry { ticks: 10, groups: 1, ..Entry::default() });
        assert_eq!(a.entries[&9], Entry { ticks: 55, groups: 2, draws: 3, dispatches: 2, indirect: 0 });
        assert_eq!(a.entries[&10].ticks, 30);
        // The lists' spans add up to the groups'.
        assert_eq!(a.lists, 65 + 30);
        assert_eq!(a.entries.values().map(|e| e.ticks).sum::<u64>(), a.lists);
        assert_eq!(a.list_count, 2);
    }

    #[test]
    fn a_list_never_run_or_out_of_order_adds_nothing() {
        let mut a = Agg::default();
        assert!(!a.add_list(&[100, 0, 120], &[mark(1, 1, 0), mark(2, 1, 0)]));
        assert!(!a.add_list(&[100, 90], &[mark(1, 1, 0)]));
        assert!(!a.add_list(&[100], &[mark(1, 1, 0)]));
        assert!(a.entries.is_empty());
        assert_eq!((a.lists, a.list_count, a.unread), (0, 0, 3));
    }

    #[test]
    fn brackets_add_by_kind() {
        let mut a = Agg::default();
        a.add_seg(Seg::Submission, 1000, 1500);
        a.add_seg(Seg::Compare, 1500, 1600);
        a.add_seg(Seg::Fetch, 0, 50);
        a.add_seg(Seg::CardSync, 70, 60);
        assert_eq!(a.segs, [500, 100, 0, 0, 0]);
        assert_eq!(a.seg_count, [1, 1, 0, 0, 0]);
        assert_eq!(a.unread, 2);
    }

    #[test]
    fn slots_are_reused_only_after_their_fence() {
        let mut last = 0;
        assert!(reserve_slot(&mut last, 0, 10));
        assert!(!reserve_slot(&mut last, 9, 11));
        assert_eq!(last, 10);
        assert!(reserve_slot(&mut last, 10, 11));
        assert!(!reserve_slot(&mut last, u64::MAX, 12));
        // A waited-for slot is never freed by a fence.
        let mut sync = 0;
        assert!(reserve_slot(&mut sync, 5, SYNC));
        assert!(!reserve_slot(&mut sync, 1 << 40, 7));
    }

    #[test]
    fn categories_follow_names_and_ray_tracing_work() {
        assert_eq!(categorize("CS_RaytracingResolve_Diffuse_17", true, Some("rt-resolve"), false), (Cat::RtWalk, true));
        assert_eq!(categorize("CS_Something", true, Some("rt-walk"), false), (Cat::RtWalk, true));
        assert_eq!(categorize("CS_Build", true, None, true), (Cat::Builder, false));
        assert_eq!(categorize("CSComputeSkinning_4Bones", true, Some("rt-skinning"), false).0, Cat::Builder);
        assert_eq!(categorize("CS_BatchCullMeshlets", true, None, false), (Cat::Compute, false));
        assert_eq!(categorize("VS_Main + PS_Bloom_Downsample", false, None, false).0, Cat::Post);
        assert_eq!(categorize("CS_FSR_Upscale", true, None, false).0, Cat::Upscaler);
        assert_eq!(categorize("VS_Ped + PS_PedGbuffer", false, None, false).0, Cat::Raster);
        assert_eq!(categorize("VS_Quad + PS_DeferredLighting", false, None, false).0, Cat::Compute);
        assert_eq!(categorize("", false, None, false).0, Cat::Raster);
    }

    fn label(name: &str, cat: Cat) -> Label {
        Label { name: name.to_owned(), cat, rt: cat == Cat::RtWalk, builder: cat == Cat::Builder, part: None }
    }

    #[test]
    fn the_report_ranks_groups_and_adds_our_lists() {
        let labels = vec![label("head", Cat::TitleCopies), label("walk", Cat::RtWalk), label("gbuffer", Cat::Raster)];
        let mut a = Agg::default();
        // 1 tick = 1 ms; two frames.
        a.add_list(&[1, 2, 22, 32], &[mark(0, 0, 0), mark(1, 0, 4), mark(2, 6, 0)]);
        a.add_seg(Seg::Submission, 100, 140);
        a.add_seg(Seg::Compare, 140, 144);
        let lines = report(&a, &labels, 1.0, 0.5, 1);
        // Total: (40 + 4) / 2; lists 31 / 2; gaps (40 - 31) / 2.
        assert!(lines[0].contains("22.0 ms/frame measured"), "{}", lines[0]);
        assert!(lines[0].contains("host lists 15.5"), "{}", lines[0]);
        assert!(lines[0].contains("gaps between lists 4.5"), "{}", lines[0]);
        assert!(lines[1].contains("RT walks/resolves 10.0"), "{}", lines[1]);
        assert!(lines[1].contains("ours 6.5"), "{}", lines[1]);
        assert!(lines[1].contains("not in any group 0.0"), "{}", lines[1]);
        assert!(lines[2].starts_with("GPU profile #01: 10.00 ms/frame (45%) [RT walks/resolves, RT] walk"), "{}", lines[2]);
        assert!(lines[2].contains("2.0 dispatches"), "{}", lines[2]);
        assert!(lines[3].contains("gbuffer"), "{}", lines[3]);
        assert!(lines[4].contains("preludes"), "{}", lines[4]);
        assert_eq!(lines.len(), 2 + 5);
    }

    #[test]
    fn the_shader_cost_gets_title_pipelines_by_key_and_the_rest_apart() {
        let title = (OWNS.len() + super::super::gpusplit::TITLE_PARTS.len()) as u32;
        let mut a = Agg::default();
        a.add_list(&[1, 6, 26, 33, 41], &[mark(0, 0, 0), mark(title, 0, 3), mark(title + 1, 2, 0), mark(title, 0, 1)]);
        let mut keys = HashMap::new();
        keys.insert(title, "[compute c1]".to_owned());
        keys.insert(title + 1, "[vertex v1, pixel p1]".to_owned());
        let (mut rows, ours) = cost_rows(&a, &keys);
        rows.sort_by(|x, y| x.0.cmp(&y.0));
        assert_eq!(ours, 5);
        assert_eq!(rows[0].0, "[compute c1]");
        assert_eq!(rows[0].1, super::super::shadercost::Sum { ticks: 28, runs: 2, draws: 0, dispatches: 4, indirect: 0 });
        assert_eq!(rows[1].1.ticks, 7);
        assert_eq!(rows[1].1.draws, 2);
        assert_eq!(rows.len(), 2);
    }

    #[test]
    fn the_report_keeps_25_rows() {
        let labels: Vec<Label> = (0..40).map(|i| label(&format!("p{i}"), Cat::Compute)).collect();
        let mut a = Agg::default();
        for i in 0..40u64 {
            a.entries.insert(i as u32, Entry { ticks: 100 + i, groups: 1, dispatches: 1, ..Entry::default() });
        }
        let lines = report(&a, &labels, 1.0, 1.0, 2);
        assert_eq!(lines.len(), 2 + 25);
        assert!(lines[2].contains("] p39:"), "{}", lines[2]);
        assert!(lines[0].contains("VICTORY_GPU_PROFILE=2"));
    }
}
