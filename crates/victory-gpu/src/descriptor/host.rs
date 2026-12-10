//! Host descriptor heaps behind the title's shader-visible heaps (decision
//! 0007, step 3). Translated shaders index the heaps directly at the
//! title's descriptor positions, so each host heap keeps the title heap's
//! order: slot `i` is made from what the title wrote at slot `i`, when it
//! writes it (view creation and descriptor copies) and again when a draw
//! reads it through a table and finds the slot changed.

use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{VIEW_TAG, View, view_at};
use crate::host::host;

mod null_class;
pub(crate) mod released;
mod sampler_views;
mod srgb_typeless;
mod unpin;
mod va_reuse;
pub(crate) mod view_mirror;
pub(crate) use unpin::{REMADE as UNPIN_REMADE, recheck as unpin_recheck, remake_window as unpin_remake_window, unpin_idle_buffers};

/// A set of a heap's slots, a bit for each: no lock (a pass that went through
/// a set of 70,000 under its lock kept everyone who writes slots waiting for
/// 5 ms of a frame, timeline thin-6).
struct Slots(Vec<std::sync::atomic::AtomicU64>);

/// Identities of host heaps, one per heap made: dynamic slots go back only
/// to the heap that took them (cccw's fxceless commit 52ac4ec, #1324,
/// hand-ported).
static NEXT_HEAP_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

impl Slots {
    fn new(count: usize) -> Self {
        let mut bits = Vec::new();
        bits.resize_with(count.div_ceil(64), Default::default);
        Slots(bits)
    }

    fn put(&self, slot: u32) {
        if let Some(bits) = self.0.get(slot as usize / 64) {
            bits.fetch_or(1 << (slot % 64), std::sync::atomic::Ordering::AcqRel);
        }
    }

    /// Whether it was there.
    fn remove(&self, slot: u32) -> bool {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let bit = 1 << (slot % 64);
        self.0.get(slot as usize / 64).is_some_and(|bits| {
            bits.load(Acquire) & bit != 0 && bits.fetch_and(!bit, AcqRel) & bit != 0
        })
    }

    fn of(n: usize, mut bits: u64, out: &mut Vec<u32>) {
        while bits != 0 {
            out.push(n as u32 * 64 + bits.trailing_zeros());
            bits &= bits - 1;
        }
    }

    /// The set slots selected by the same mask in each 64-slot word, in order.
    fn all(&self, mask: u64) -> Vec<u32> {
        let mut out = Vec::new();
        for (n, bits) in self.0.iter().enumerate() {
            Self::of(n, bits.load(std::sync::atomic::Ordering::Acquire) & mask, &mut out);
        }
        out
    }

    /// One part of a round-robin scan. The pattern repeats at every word boundary.
    fn part<const PARTS: u32>(&self, part: u32) -> Vec<u32> {
        const { assert!(PARTS > 0 && u64::BITS % PARTS == 0) };
        if part >= PARTS {
            return Vec::new();
        }
        let mask = (part..u64::BITS)
            .step_by(PARTS as usize)
            .fold(0, |mask, bit| mask | (1 << bit));
        self.all(mask)
    }

    /// All of them, and none is left.
    fn take(&self) -> Vec<u32> {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let mut out = Vec::new();
        for (n, bits) in self.0.iter().enumerate() {
            if bits.load(Acquire) != 0 {
                Self::of(n, bits.swap(0, AcqRel), &mut out);
            }
        }
        out
    }
}

/// The record each slot of a heap was last made from, and a lock for every
/// few thousandth of the slots: whoever makes a slot holds its lock, and no
/// other.
///
/// One lock for the heap was what everything of a frame waited for once the
/// lists were translated by threads of ours: half of what those did, two
/// thirds of the heaps' records and half of the pass over the buffer views
/// (profile thin-2).
struct Made {
    keys: Vec<std::sync::atomic::AtomicU64>,
    locks: Box<[Mutex<()>]>,
}

impl Made {
    const LOCKS: usize = 1 << 14;

    fn new(count: usize) -> Self {
        let mut keys = Vec::new();
        keys.resize_with(count, Default::default);
        Made { keys, locks: (0..Self::LOCKS).map(|_| Mutex::new(())).collect() }
    }

    /// The lock slot `index` is made under. Neighbours have different ones,
    /// and so have the slots that threads which go through parts of a heap in
    /// step are at (with one of 512 by the slot's lowest bits, they stood 2 to
    /// 4 ms a frame of each in each other's way, run b5-small).
    fn lock(&self, index: u32) -> std::sync::MutexGuard<'_, ()> {
        let lock = index.wrapping_mul(0x9E37_79B1) as usize >> (32 - 14);
        self.locks[lock].lock().unwrap_or_else(|e| e.into_inner())
    }

    fn get(&self, index: u32) -> Option<u64> {
        Some(self.keys.get(index as usize)?.load(std::sync::atomic::Ordering::Acquire))
    }

    /// Under the slot's lock.
    fn set(&self, index: u32, key: u64) {
        if let Some(k) = self.keys.get(index as usize) {
            k.store(key, std::sync::atomic::Ordering::Release);
        }
    }
}

pub(crate) struct HostHeap {
    /// This heap's identity ([`NEXT_HEAP_ID`], [`HostHeap::release_from`]).
    id: u64,
    pub(crate) buffer_sweep: Mutex<crate::draw::BufferSweep>,
    pub(crate) buffer_frame: std::sync::atomic::AtomicU64,
    pub(crate) heap: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    /// Slots mirroring the title's; view heaps have `dynamic` more.
    count: u32,
    /// Dynamic slots past `count`: [`DYNAMIC`] in view heaps, none in
    /// sampler heaps. (Upstream falls back to 2^16 on a capped host heap;
    /// ours keeps 2^18 there: 2^16 and 2^17 both ran out in this title.)
    dynamic: u32,
    sampler: bool,
    /// Where the raw twins of the title's slots start
    /// (`victory_shader::emit::raw_views`; 0: there are none), and which of
    /// them are not null.
    raw: u32,
    twins: Vec<std::sync::atomic::AtomicBool>,
    /// When each slot was written last (with `crate::book`; else empty).
    #[cfg(feature = "diagnostics")]
    written: Vec<std::sync::atomic::AtomicU32>,
    /// The record (view index and generation) each slot was last made from.
    made: Made,
    /// The same for a slot whose descriptor is made and stays (else 0): what
    /// [`HostHeap::mirror`] asks first, without the lock. Changed under it.
    quick: Vec<std::sync::atomic::AtomicU64>,
    /// The records of the title's heap as the pass over records copied in
    /// as bytes last saw them ([`Copied::changes`]). Made on first
    /// use.
    copied: Mutex<Vec<u8>>,
    /// New ones of them that wait for a draw ([`HostHeap::copied_wait`]),
    /// by the frame they were found in.
    waiting: Mutex<std::collections::VecDeque<(u64, Vec<u32>)>>,
    /// The slots made from a texture whose memory was found away, with what
    /// they were made from and when that was
    /// ([`HostHeap::texture_slot_gone`]).
    away: Mutex<std::collections::HashMap<u32, (u64, u64)>>,
    /// The host resource each slot views, held while the slot does: shaders
    /// index heaps directly, so a slot the title has not rewritten since it
    /// released the resource may still be read, and a freed host resource
    /// read there is a GPU page fault (the console reads stale memory).
    ///
    /// A lock for each slot: one for the heap was what the recording threads
    /// waited for most (5.6 % of their time, profile waits-1: each descriptor
    /// made for a draw takes it, and lets go of what the slot held under it).
    kept: Box<[Mutex<Option<ID3D12Resource>>]>,
    /// Where the search for free dynamic slots starts, and which are taken
    /// (by lists not yet reset).
    next: Mutex<(u32, Vec<u64>)>,
    /// How many dynamic slots are free (changed under `next`'s lock): with
    /// fewer than a table needs, the search is not made. Once the world
    /// had taken them all, every later table of the frame searched every
    /// slot before it was refused.
    free: std::sync::atomic::AtomicU32,
    /// The shortest table that found no run of free slots since slots were
    /// last given back (changed under `next`'s lock; `u32::MAX`: none).
    /// Until something is given back the free runs only shrink, so a table
    /// of that length or longer is refused without the search. Enough
    /// slots were free, but in pieces, and every such table walked the
    /// whole ring before it was refused: 0.33 ms each with 131,072 slots,
    /// 1.0 s of the recording threads in a frame that refused 3,143 (run
    /// 45), under the lock all of them need. (A free run that lies across
    /// the place the search starts from is seen by neither.)
    too_long: std::sync::atomic::AtomicU32,
    /// View heaps: the bytes per element of the buffer view at each title
    /// slot, for shaders that pick a buffer by an index they compute
    /// (`victory_shader::emit::SLOT_STRIDES`): an upload buffer of
    /// `SLOT_STRIDES_COUNT` dwords, its GPU address and its mapping.
    strides: Option<(ID3D12Resource, u64, usize)>,
    /// `VICTORY_VIEW_MIRROR`: our copy of `strides`' dwords ([`view_mirror`]).
    view_mirror: view_mirror::Mirror,
    /// Title slots holding buffer views. Such a view gets its host slot
    /// (and its memory a host copy) only when something reads it: a draw
    /// through a table, or [`HostHeap::buffer_slots`] for shaders that pick
    /// buffers from the whole heap.
    buffers: Slots,
    /// Of those and of the slots that left the set: the ones written since
    /// [`HostHeap::buffer_changes`] last took them.
    changed: Slots,
    /// Title slots holding a view of a texture the title may fill itself (a
    /// placed texture, a texture object), with the frame from which they
    /// are due: such a texture is uploaded when a draw reads it through a
    /// table; one a shader picks by a computed index is brought up to date
    /// from here ([`HostHeap::texture_slots_due`]).
    textures: TextureShards,
    /// Its slots ([`Queued`]).
    queued: std::sync::Arc<Queued>,
    /// Per title slot, the frame (plus one; 0: never) in which a draw last
    /// read it through a table, or made a table it lies in (with
    /// [`TABLED_READ`] set if the draw read it). The draw that
    /// reads such a slot brings its texture up to date itself and the slot
    /// then leaves `textures`; a write of a slot that was a table's within
    /// the last [`TABLED_FRAMES`] frames is due only [`TABLED_GRACE`]
    /// frames later, by when its draw has read it. A title that builds a
    /// table per draw writes thousands of texture views a frame into slots
    /// only tables read (the title: some 2,500 a frame in its
    /// opening cutscene, a few hundred textures over and over), and every
    /// one of them stood in the queue of textures picked by index, ahead
    /// of or behind the ones shaders do pick by index.
    tabled: Vec<std::sync::atomic::AtomicU32>,
    /// The title memory each placed texture view of this heap describes,
    /// by slot and by address ([`Spans`]): which slots a newer view of
    /// other memory there makes stale, and which to look at again when the
    /// runtime maps, unmaps or writes memory ([`remapped`]).
    placed: std::sync::Arc<Mutex<Spans>>,
    /// The slots that may be in `placed` (a slot noted there is put here
    /// under its lock, and taken out when it is forgotten there; a slot
    /// another's view made stale stays, which says only "may"): a write of
    /// any other view needs nothing of `placed` ([`spans_quick`]).
    spanned: Slots,
}

/// Whether a slot's write of no placed texture view leaves `placed` alone
/// when the slot is not in it ([`HostHeap::spanned`]; `VICTORY_SPANS_QUICK=0`:
/// its lock is taken for every write, as before).
///
/// Every record the pass over records copied as bytes mirrors went by that
/// one lock of the heap, from six threads, with the title's own threads and
/// the texture passes: 4 of the 16 ms a frame the submitting thread waited
/// for that pass were its threads waiting there (run city4, timeline 113).
/// What is done is the same: forgetting a slot that is not there does
/// nothing.
///
/// Run heapsync-ab3 (A/B in the street): 13,300 of 13,500 such writes a
/// frame left it alone; making views 1.7 ms a frame against 2.4, the pass
/// 11.7-12.0 ms against 13.2-13.8; the picture the same.
/// Since the last frame line: writes that left `placed` alone
/// ([`spans_quick`]), writes that took its lock.
pub(crate) static SPANS_QUICK: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

fn spans_quick() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_SPANS_QUICK") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SPANS_QUICK").is_none_or(|v| v != "0"))
}

/// Whether the pass over the textures picked by index takes retries and
/// first looks in turns ([`TextureQueue::due`]; DexNom/VIctory 5f4c3df).
/// On by default; `VICTORY_TEXTURE_INTERLEAVE=0`: every retry first, as
/// before (A/B-able).
fn texture_interleave() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_TEXTURE_INTERLEAVE") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_INTERLEAVE").is_none_or(|v| v != "0"))
}

/// The spans of every view heap made ([`HostHeap::placed`]), for the
/// texture code, which has no heap at hand ([`next_start`],
/// [`first_viewed`]).
static PLACED_SPANS: Mutex<Vec<std::sync::Weak<Mutex<Spans>>>> = Mutex::new(Vec::new());

/// Where the next texture placed inside `[start, end)` starts, past the
/// first bytes of the one at `start` ([`HEAD`]): what is there of the
/// texture at `start` ends there, whatever its full size. `None`: no view
/// in a slot shaders pick by index describes memory in that range.
pub(crate) fn next_start(start: u64, end: u64) -> Option<u64> {
    let heaps = PLACED_SPANS.lock().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .filter_map(|spans| spans.lock().unwrap_or_else(|e| e.into_inner()).next_start(start, end))
        .min()
}

/// The lowest level that a view of the placed texture at `start` shows,
/// over the slots shaders pick by index that hold one now. The title
/// views a texture from the first level it holds. `None`: no such slot.
pub(crate) fn first_viewed(start: u64) -> Option<u32> {
    let heaps = PLACED_SPANS.lock().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .filter_map(|spans| spans.lock().unwrap_or_else(|e| e.into_inner()).first_viewed(start))
        .min()
}

/// Levels on demand (`crate::tiles`): where the placed textures start
/// whose first level with memory changed since a texture pass last took
/// them ([`HostHeap::texture_views_remade`]).
static RESHOWN: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// The first level with memory of the placed texture at `start` changed:
/// its slots are made again at the next texture pass.
pub(crate) fn levels_changed(start: u64) {
    RESHOWN.lock().unwrap_or_else(|e| e.into_inner()).push(start);
}

/// [`levels_changed`] once the submissions begun so far (that of the list
/// whose step calls this among them) have run.
pub(crate) fn levels_changed_after(start: u64) {
    let after = crate::host::submissions().0;
    RESHOWN_AFTER.lock().unwrap_or_else(|e| e.into_inner()).push((after, start));
}

static RESHOWN_AFTER: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// Slots that show a placed texture from another level than the title's view
/// in them says now, and are made from that view when the upload it needs
/// has run ([`HostHeap::texture_slot_flip`]).
struct Flip {
    /// The submission to wait for.
    after: u64,
    /// The heap (its address), the slot, where its record is and which
    /// record it was.
    heap: usize,
    index: u32,
    handle: u64,
    key: u64,
    /// The frame it was asked in, of a slot that shows nothing of the
    /// texture until then ([`HostHeap::texture_slot_show_after`]).
    late: Option<u64>,
    /// When it was asked (`crate::host::now_ms`), for `crate::texlate`.
    asked: u64,
    /// False: the upload it waited for did not run (an upload ahead,
    /// `crate::texture::ahead`, whose submission failed). The slot is not
    /// made, its host texture being empty: it is due again, and the texture
    /// pass uploads it through a list.
    ran: bool,
}

/// Whether a title slot shows a texture that is new to it only once the
/// submission with its upload has finished (`VICTORY_SHOW_AFTER=1`; off).
/// Shown at once, the lists already on the card read it by index while it is
/// made: all three losses whose report had the address book (n08, n11, n15)
/// were page faults in a texture made and shown in the last tenth of a
/// second.
pub(crate) fn show_after() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHOW_AFTER").is_some_and(|v| v != "0"))
}

/// Whether a title slot that would show a texture made while submissions
/// begun before it may still run shows it only once those have finished
/// (`VICTORY_SHOW_NEW_LATER`, on; 0: at once, as before; A/B-able).
///
/// [`show_after`] left out slots made "at once" from a draw's table, the
/// texture pass's paths that are no upload of theirs, and the heap's own
/// look at buffer views: the device losses of steps-ab2, start-3 and the
/// user's play-1125-2107 (no ray tracing) were all page faults at the first
/// byte of a texture in a block made that millisecond, its slot changed "at
/// once" while lists sent before read that slot by index (its neighbours,
/// shown after their upload, did not fault).
pub(crate) fn show_new_later() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_SHOW_NEW_LATER") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHOW_NEW_LATER").is_none_or(|v| v != "0"))
}

/// Slots [`show_new_later`] holds back now: heap, slot, record.
static NEW_PENDING: std::sync::LazyLock<Mutex<std::collections::HashSet<(usize, u32, u64)>>> =
    std::sync::LazyLock::new(Default::default);

/// Slots held back by [`show_new_later`] since the start.
pub(crate) static NEW_LATER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The submissions begun when the host texture `view` shows was made, if
/// one begun before that may still run ([`crate::pool::begun_before`]). The
/// host texture is made here if it is not yet, as [`make`] would.
fn begun_before(view: &View) -> Option<u64> {
    // (Resolved first: the texture made here, a moment ago, is the case.)
    let shader = match view {
        View::Placed(false, resource, _) if resource[0] != 1 => placed_texture(view)?,
        View::Shader(..) => view.clone(),
        _ => return None,
    };
    let View::Shader(resource, _) = shader else {
        return None;
    };
    let texture = crate::resource::host_resource(resource as crate::object::This)?;
    crate::pool::begun_before(texture)
}

/// Slots shown late ([`show_after`]), the frames they waited, the longest;
/// those that were given the neutral texture meanwhile; those not shown any
/// more when their time came.
static LATE: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// What a texture slot showed before its last write: its record (0: null or
/// the neutral texture), when (ms), and the submissions begun and finished.
#[cfg(feature = "diagnostics")]
static BEFORE: Mutex<std::collections::BTreeMap<u32, (u64, u64, (u64, u64), &'static str)>> =
    Mutex::new(std::collections::BTreeMap::new());

#[cfg(feature = "diagnostics")]
fn note_before(index: u32, was: u64, by: &'static str) {
    if crate::book::on() {
        let entry = (was, crate::host::now_ms(), crate::host::submissions(), by);
        BEFORE.lock().unwrap_or_else(|e| e.into_inner()).insert(index, entry);
    }
}

/// The alpha of the gray stand-in ([`neutral`]): `VICTORY_STANDIN_ALPHA`
/// unset 0x80 (as before), `cut` 0x7f, `opaque` 0xff, or a number 0-255.
///
/// Alpha-tested leaves and grass whose texture is not there yet sample the
/// stand-in: at 0x80 they sit on a 0.5 alpha-test or coverage threshold and
/// show as gray (or stippled) cards for the frames it lasts, one more
/// flicker in vegetation. Two forks went opposite ways: just under half,
/// so such cards are cut out (crossducking/RAZDA4A-XEN 75333d7b), and
/// opaque, so leaves are never cut out whole (ReTerryDavis/ReVIctory
/// 9aa32fe40, `VICTORY_STANDIN_OPAQUE`). Left as it was until compared.
fn standin_alpha() -> u8 {
    // From crossducking/RAZDA4A-XEN 75333d7b and ReTerryDavis/ReVIctory 9aa32fe40.
    match std::env::var("VICTORY_STANDIN_ALPHA").as_deref().map(str::trim) {
        Ok("cut") => 0x7f,
        Ok("opaque") => 0xff,
        Ok(v) => v.parse().unwrap_or(0x80),
        Err(_) => 0x80,
    }
}

/// Whether a slot that waits for its texture, one made null again, or one
/// the host cannot make reads the neutral grey of [`neutral_for`] rather
/// than a null view (black): on; `VICTORY_WAIT_GREY=0`: null, as before.
/// Leila saw green and black textures on 8 GB cards where those slots were
/// read. From tshadofr/Leila aa1c8154b (its patch 0022).
fn wait_grey() -> bool {
    crate::toggled!("VICTORY_WAIT_GREY")
}

// From trustno1-coder/VIctory-NVIDIA b4c33f1b7e: stand-ins of every kind.
/// The kinds of texture a gray stand-in is made for, in the place of one
/// that is not there yet ([`neutral_of`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Neutral {
    /// 1x1, for 2D views and arrays.
    Flat,
    /// 1 texel wide, for 1D views and arrays.
    Line,
    /// 1x1x1, for 3D views.
    Volume,
    /// 1x1 with six faces, for cube views and cube arrays.
    Cube,
}

/// Whether 1D, 3D and cube views get a neutral stand-in of their kind
/// too, not a null view (`VICTORY_NEUTRAL_ALL_KINDS`, on unless `=0`: as
/// before, only 2D views and arrays). A null view reads as zeros, so a
/// cube or volume a material samples while its texture is not there yet
/// (waiting, unmade, let go) reads black where a 2D one already reads
/// gray. Defensive: which in-game black blotches (if any) this accounts
/// for is not yet attributed; [`NEUTRAL_KINDS`] counts the slots it covers.
pub(crate) fn neutral_all_kinds() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_NEUTRAL_ALL_KINDS").is_none_or(|v| v != "0"))
}

/// The gray (0x80, alpha [`standin_alpha`]) stand-in texture of `kind`, made once.
fn neutral_of(kind: Neutral) -> Option<&'static ID3D12Resource> {
    static TEXTURES: [std::sync::OnceLock<Option<ID3D12Resource>>; 4] = [const { std::sync::OnceLock::new() }; 4];
    TEXTURES[kind as usize].get_or_init(|| make_neutral(kind)).as_ref()
}

/// Makes the gray stand-in of `kind` ([`neutral_of`]): one level of
/// R8G8B8A8 0x80, every face of a cube filled.
fn make_neutral(kind: Neutral) -> Option<ID3D12Resource> {
    let (dimension, depth_or_array) = match kind {
        Neutral::Flat => (D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1u16),
        Neutral::Line => (D3D12_RESOURCE_DIMENSION_TEXTURE1D, 1),
        Neutral::Volume => (D3D12_RESOURCE_DIMENSION_TEXTURE3D, 1),
        Neutral::Cube => (D3D12_RESOURCE_DIMENSION_TEXTURE2D, 6),
    };
    let host = host()?;
    let device = &host.device;
    let (from, data) = host.upload_buffer(256)?;
    // SAFETY: the buffer's mapping; plain creation and recording,
    // waited for before what it names goes.
    unsafe {
        std::ptr::write_bytes(data, 0x80, 256);
        *data.add(3) = standin_alpha();
        let mut made: Option<ID3D12Resource> = None;
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: dimension,
                    Width: 1,
                    Height: 1,
                    DepthOrArraySize: depth_or_array,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut made,
            )
            .ok()?;
        let made = made?;
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() })
            .ok()?;
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY).ok()?;
        let list: ID3D12GraphicsCommandList =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None).ok()?;
        let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                Width: 1,
                Height: 1,
                Depth: 1,
                RowPitch: 256,
            },
        };
        let source = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&from),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
        };
        // Every face of a cube from the same gray texel (3D: one slice).
        let subresources = if dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(depth_or_array) };
        for sub in 0..subresources {
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&made),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub },
            };
            list.CopyTextureRegion(&to, 0, 0, 0, &source, None);
        }
        list.Close().ok()?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
        queue.ExecuteCommandLists(&[Some(windows::core::Interface::cast(&list).ok()?)]);
        queue.Signal(&fence, 1).ok()?;
        // (Without an event: this waits.)
        fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).ok()?;
        if kind != Neutral::Flat {
            tracing::info!("textures: gray stand-in made for {kind:?} views (VICTORY_NEUTRAL_ALL_KINDS=0: a null view)");
        }
        Some(made)
    }
}

/// Makes the descriptor of a neutral stand-in ([`neutral_of`]) for a slot
/// of `view` at `at`, if the view is a 2D texture's or an array's (with
/// [`neutral_all_kinds`] also a 1D, 3D or cube texture's, of a stand-in of
/// that kind); else a null one of its kind.
fn neutral_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<ID3D12Resource> {
    const TEXTURE1D: u32 = 2;
    const TEXTURE1D_ARRAY: u32 = 3;
    const TEXTURE2D: u32 = 4;
    const TEXTURE2D_ARRAY: u32 = 5;
    const TEXTURE3D: u32 = 8;
    const TEXTURECUBE: u32 = 9;
    const TEXTURECUBE_ARRAY: u32 = 10;
    let dimension = match view {
        View::Shader(_, Some(desc)) => desc[1],
        View::Placed(false, resource, desc) if resource[0] != 1 => desc[1],
        _ => 0,
    };
    let all = neutral_all_kinds();
    let srv = |dimension, anonymous| D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: dimension,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: anonymous,
    };
    let (kind, desc) = match dimension {
        TEXTURE2D => (
            Neutral::Flat,
            srv(
                D3D12_SRV_DIMENSION_TEXTURE2D,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
            ),
        ),
        TEXTURE2D_ARRAY => (
            Neutral::Flat,
            srv(
                D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV { MipLevels: 1, ArraySize: 1, ..Default::default() },
                },
            ),
        ),
        TEXTURE1D if all => (
            Neutral::Line,
            srv(
                D3D12_SRV_DIMENSION_TEXTURE1D,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture1D: D3D12_TEX1D_SRV { MipLevels: 1, ..Default::default() } },
            ),
        ),
        TEXTURE1D_ARRAY if all => (
            Neutral::Line,
            srv(
                D3D12_SRV_DIMENSION_TEXTURE1DARRAY,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture1DArray: D3D12_TEX1D_ARRAY_SRV { MipLevels: 1, ArraySize: 1, ..Default::default() },
                },
            ),
        ),
        TEXTURE3D if all => (
            Neutral::Volume,
            srv(
                D3D12_SRV_DIMENSION_TEXTURE3D,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture3D: D3D12_TEX3D_SRV { MipLevels: 1, ..Default::default() } },
            ),
        ),
        TEXTURECUBE if all => (
            Neutral::Cube,
            srv(
                D3D12_SRV_DIMENSION_TEXTURECUBE,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 { TextureCube: D3D12_TEXCUBE_SRV { MipLevels: 1, ..Default::default() } },
            ),
        ),
        TEXTURECUBE_ARRAY if all => (
            Neutral::Cube,
            srv(
                D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    TextureCubeArray: D3D12_TEXCUBE_ARRAY_SRV { MipLevels: 1, NumCubes: 1, ..Default::default() },
                },
            ),
        ),
        _ => {
            null_for(view, at);
            return None;
        }
    };
    let (Some(texture), Some(host)) = (neutral_of(kind), host()) else {
        null_for(view, at);
        return None;
    };
    // SAFETY: a slot of our heap, a live texture of the view's kind.
    unsafe { host.device.CreateShaderResourceView(texture, Some(&desc), at) };
    NEUTRAL_KINDS[kind as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Some(texture.clone())
}

/// `VICTORY_HELD_GREY` for [`HostHeap::texture_slot_grey`]: `1` on, `0` off,
/// unset on for the Series X profile only.
fn held_grey() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        held_grey_from(std::env::var_os("VICTORY_HELD_GREY").as_deref(), crate::console::current())
    })
}

fn held_grey_from(var: Option<&std::ffi::OsStr>, console: crate::console::Console) -> bool {
    match var {
        Some(v) if v == "1" => true,
        Some(v) if v == "0" => false,
        // From voidopcode/vilocity b81a5dcd (black faces with the card full
        // at 1440p): on by default where the card fills, Series X.
        _ => console == crate::console::Console::SeriesX,
    }
}

#[cfg(test)]
mod held_grey_tests {
    use super::held_grey_from;
    use crate::console::Console;
    use std::ffi::OsStr;

    #[test]
    fn held_grey_is_on_by_default_on_series_x_only() {
        assert!(held_grey_from(None, Console::SeriesX));
        assert!(!held_grey_from(None, Console::SeriesS));
        assert!(!held_grey_from(Some(OsStr::new("0")), Console::SeriesX));
        assert!(held_grey_from(Some(OsStr::new("1")), Console::SeriesS));
    }
}

/// Slots given the grey by [`HostHeap::texture_slot_grey`] since the start.
pub(crate) static HELD_GREY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Since the start: slots shown a gray stand-in by [`neutral_for`], by
/// kind ([`Neutral`]: 2D, 1D, 3D, cube). With `VICTORY_NEUTRAL_ALL_KINDS=0`
/// the last three stay 0 (those slots get a null view, as before).
pub(crate) static NEUTRAL_KINDS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

static FLIPS: Mutex<Vec<Flip>> = Mutex::new(Vec::new());

/// A slot that goes on showing another texture of the same description
/// until its new one is made and uploaded (as the title wrote it,
/// [`HostHeap::mirror`], or as the texture pass took it,
/// [`HostHeap::show_later`]): the title record's handle and key, the frame
/// it was first so, why the swap that was to end it was let go, if one was,
/// and how many times the sweep found it so already.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Holding {
    handle: u64,
    key: u64,
    since: u64,
    why: &'static str,
    looks: u32,
}

/// The slots kept so, by heap (its address) and slot, and the same in the
/// order the sweep is to look at them (the frame, heap, slot, record key and
/// the frame the holding began, [`Holding::since`]): each frame's sweep takes
/// only those whose time has come, not the whole set. A swap is made only by a flip
/// ([`HostHeap::texture_slots_flip`]), and a flip is let go when the
/// record was written again, when the texture's memory was unmapped by
/// then, when the host could not make the view, or never comes (a list
/// whose steps never ran, an upload job that did not end). The write was
/// marked done when the upload was recorded: nothing brought the slot back
/// to the queue, and it showed the other texture for the rest of the run.
/// (And while the card has no room, the pass holds back the slot of a
/// texture without its host copy, which goes on showing the other one as
/// long as that lasts.) The prison guard's forearms showed a normal map's
/// flat blue in some runs and the tattooed skin in others (amb-t6, amb-t8).
#[derive(Default)]
struct Holdings {
    by_slot: std::collections::HashMap<(usize, u32), Holding>,
    order: std::collections::VecDeque<(u64, usize, u32, u64, u64)>,
}

// From edsuuu 11c2a9c67
impl Holdings {
    /// Slot `index` of heap `heap` begins to show another texture than the
    /// record `key` at `handle` views in `frame`, and the sweep looks at it
    /// `after` frames on. Kept from the first time it was so: nothing changes
    /// if it is held for that record already.
    fn hold(&mut self, heap: usize, index: u32, handle: u64, key: u64, frame: u64, after: u64) {
        if self.by_slot.get(&(heap, index)).is_some_and(|h| h.key == key) {
            return;
        }
        self.by_slot.insert((heap, index), Holding { handle, key, since: frame, why: "no swap came", looks: 0 });
        self.order.push_back((frame + after, heap, index, key, frame));
    }

    /// Takes out the holdings of heap `heap` whose time has come at `frame`
    /// and that still show another texture by `shown` (the record key a slot
    /// is made from, if it is a slot): those are returned, with their slot
    /// and key. Also returns the turns looked at, and of the holdings found
    /// at a later look ([`Holding::looks`]), those that show their own
    /// texture by then. The turns of other heaps stay where they were.
    ///
    /// A turn belongs to the holding it was given for. A slot that is
    /// rewritten every frame with the views of a few textures in turn (three
    /// 128x72 textures of one description, in the city runs of 29/11) is held
    /// again for a record it was held for before, and that record's old turn
    /// then came up against the new holding: in the frame it began, a swap
    /// "lost" after 0 frames (54 of the 73 lines in three runs), which the
    /// sweep made at once from a texture whose upload had not run yet. With
    /// `exact` ([`kept_sweep_exact`]) the turn must be the holding's own, by
    /// the frame it began.
    fn due(
        &mut self,
        heap: usize,
        frame: u64,
        exact: bool,
        shown: impl Fn(u32) -> Option<u64>,
    ) -> (Vec<(u32, u64, Holding)>, u64, u64) {
        let (mut lost, mut looked, mut later) = (Vec::new(), 0u64, 0u64);
        let mut others = Vec::new();
        while let Some(&(at, h, index, key, since)) = self.order.front() {
            if at > frame {
                break;
            }
            self.order.pop_front();
            looked += 1;
            if h != heap {
                others.push((at, h, index, key, since));
                continue;
            }
            // Replaced by a later one, which has its own place in order.
            let Some(&holding) = self.by_slot.get(&(h, index)).filter(|k| k.key == key && (!exact || k.since == since))
            else {
                continue;
            };
            self.by_slot.remove(&(h, index));
            // Swapped, showing nothing of another texture any more, or
            // written again (that write is in the queue).
            let now = shown(index);
            if now == Some(key) || now == Some(0) || record_key(holding.handle) != key {
                if holding.looks > 0 && now == Some(key) {
                    later += 1;
                }
                continue;
            }
            lost.push((index, key, holding));
        }
        // (Another heap's, put back: a title has one view heap.)
        for other in others.into_iter().rev() {
            self.order.push_front(other);
        }
        (lost, looked, later)
    }

    /// A holding the sweep found lost and left as it was (its texture had no
    /// host copy yet): looked at again `after` frames from `frame`, unless
    /// the slot is held anew meanwhile.
    fn again(&mut self, heap: usize, index: u32, holding: Holding, frame: u64, after: u64) {
        if self.by_slot.contains_key(&(heap, index)) {
            return;
        }
        self.by_slot.insert((heap, index), holding);
        self.order.push_back((frame + after, heap, index, holding.key, holding.since));
    }
}

static HOLDING: Mutex<Option<Holdings>> = Mutex::new(None);

fn with_holding<T>(f: impl FnOnce(&mut Holdings) -> T) -> T {
    let mut holding = HOLDING.lock().unwrap_or_else(|e| e.into_inner());
    f(holding.get_or_insert_with(Holdings::default))
}

/// Whether the sweep of kept slots takes a turn for the holding it was given
/// for alone, by the frame that holding began (`VICTORY_KEPT_SWEEP_EXACT`;
/// on, `0`: by the record key alone, as before). See [`Holdings::due`].
// From edsuuu 11c2a9c67
fn kept_sweep_exact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEPT_SWEEP_EXACT").is_none_or(|v| v != "0"))
}

/// Since the start: slots found still showing the texture they showed
/// before their new one [`kept_sweep`] frames after it was asked for (a
/// lost swap, each slot and record once); of them made from their new
/// view; whose new texture had no host copy yet (due again, left as they
/// were: the card had no room for it; each once); given the neutral
/// texture (the host could not make the view); flips let go because the
/// host could not make the view; the looks again at those without a host
/// copy; of the slots without one at the first look, those that showed
/// their own texture at a later one.
static SWEPT: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// The sweep's own clock, since the start: frames it ran in, nanoseconds,
/// the longest, and slots it looked at.
static SWEEP_TIME: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// After how many frames a slot that still shows the texture it showed
/// before its new one, with the title's record unchanged, is taken for a
/// lost swap: it is made from its new view then if that texture has its
/// host copy (the neutral texture if the host cannot make the view), and
/// its texture is due again either way (`VICTORY_KEPT_SWEEP=<frames>`,
/// 120; `0`: such slots are counted and logged and stay as they are, as
/// before).
fn kept_sweep() -> (u64, bool) {
    const FRAMES: u64 = 120;
    static SWEEP: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let frames = *SWEEP.get_or_init(|| {
        std::env::var("VICTORY_KEPT_SWEEP").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(FRAMES)
    });
    if frames == 0 { (FRAMES, false) } else { (frames, true) }
}

/// Why the flip of a kept slot was let go: noted on its [`Holding`].
fn holding_lost(heap: usize, index: u32, key: u64, why: &'static str) {
    with_holding(|kept| {
        if let Some(h) = kept.by_slot.get_mut(&(heap, index))
            && h.key == key
        {
            h.why = why;
        }
    });
}

/// What the sweep's numbers say, for the statistics line: its time per
/// frame on average and the longest (microseconds), slots it looked at a
/// frame, slots tracked now.
fn sweep_numbers() -> (f64, f64, f64, usize) {
    use std::sync::atomic::Ordering::Relaxed;
    let frames = SWEEP_TIME[0].load(Relaxed).max(1) as f64;
    let tracked = HOLDING.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |k| k.by_slot.len());
    (
        SWEEP_TIME[1].load(Relaxed) as f64 / frames / 1e3,
        SWEEP_TIME[2].load(Relaxed) as f64 / 1e3,
        SWEEP_TIME[3].load(Relaxed) as f64 / frames,
        tracked,
    )
}

/// Makes the slots whose new texture's upload has run
/// ([`HostHeap::texture_slots_flip`]); on any thread. Not if the heap is at
/// something else: the next texture pass does.
pub(crate) fn flip_now() {
    let _ = super::with_view_heap(HostHeap::texture_slots_flip);
}

/// Since the start: slots made from their new view after its upload had run,
/// and those the title had written again by then.
pub(crate) static FLIPPED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The key of the record at `handle`, a view's descriptor slot; 0: none.
fn record_key(handle: u64) -> u64 {
    // SAFETY: the handle is a descriptor slot in title memory.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    if tag == VIEW_TAG { u64::from(generation) << 32 | u64::from(i) } else { 0 }
}

/// The view recorded at `handle` and the key of that record (0: none), read
/// together from one read of the record: the upload of that view and the
/// flip that shows it later ([`HostHeap::texture_slot_flip`]) refer to this
/// key, not to a record the title wrote to the slot meanwhile.
/// From Vice-Tay 4d6a744.
pub(crate) fn view_and_key(handle: u64) -> (Option<View>, u64) {
    if handle == 0 {
        return (None, 0);
    }
    // SAFETY: the handle is a descriptor slot in title memory.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    if tag != VIEW_TAG {
        return (None, 0);
    }
    (view_at(i, generation), u64::from(generation) << 32 | u64::from(i))
}

/// Whether a slot flip carries the record key read with the view the texture
/// pass uploaded (`VICTORY_FLIP_KEY`, on; 0: the key is read again when the
/// flip is queued, as before). A record the title wrote to the slot in
/// between (a descriptor slot reused for another texture) was queued with
/// the replaced record's upload, and the slot could show the new texture
/// before any of its levels had been filled. From Vice-Tay 4d6a744.
fn flip_key() -> bool {
    crate::toggled!("VICTORY_FLIP_KEY")
}

/// The key a flip of the record at `handle` is queued with: `key`, read with
/// the view uploaded ([`flip_key`]), or the record's key now.
fn key_for_flip(handle: u64, key: u64) -> u64 {
    if flip_key() { key } else { record_key(handle) }
}

/// Levels on demand (`crate::tiles`): where the placed textures start
/// whose last upload left a held level without tiles (the card had no
/// room, or no heap could be had), and when (`crate::host::moment`). A
/// texture pass makes their slots due again once the card has room
/// ([`HostHeap::texture_slots_waiting`]).
static WAITING: Mutex<std::collections::BTreeMap<u64, u64>> = Mutex::new(std::collections::BTreeMap::new());

/// The last upload of the placed texture at `start` left a held level
/// without tiles. A texture picked by index is uploaded once and then
/// only when its memory is found changed, and its staging buffer goes
/// with the upload: without this the level stayed empty (the texture
/// blurred, or black if no level had tiles) for as long as the title left
/// its memory alone, where a texture refused for want of room is tried
/// again.
pub(crate) fn levels_waiting(start: u64) {
    WAITING.lock().unwrap_or_else(|e| e.into_inner()).insert(start, crate::host::moment());
}

/// Placed textures (by the start of their memory) filled while the runtime
/// was remapping with less than was mapped of them
/// (`crate::texture::fill_unlocked`), whose slots the next texture pass
/// makes due again; and how often in a row that was, which ends it: memory
/// that is shown and cannot be read would be uploaded again every frame.
static SHORT: Mutex<(std::collections::BTreeSet<u64>, std::collections::BTreeMap<u64, u32>)> =
    Mutex::new((std::collections::BTreeSet::new(), std::collections::BTreeMap::new()));

/// Fillings in a row of one texture that got less than was mapped, after
/// which its slots wait for the next notice of its memory.
const SHORT_IN_A_ROW: u32 = 8;

/// The placed texture at `start` was filled with less than was mapped.
pub(crate) fn read_short(start: u64) {
    let mut short = SHORT.lock().unwrap_or_else(|e| e.into_inner());
    let times = short.1.entry(start).or_insert(0);
    *times += 1;
    if *times <= SHORT_IN_A_ROW {
        short.0.insert(start);
    }
}

/// The slots of the placed texture at `start` are looked at again from the
/// next frame on, whatever was counted of short fillings: an upload staged
/// from a level on met a larger level that had become the title's
/// (`crate::texture` `upload_held`).
pub(crate) fn read_again(start: u64) {
    SHORT.lock().unwrap_or_else(|e| e.into_inner()).0.insert(start);
}

/// The placed texture at `start` was filled with all that was mapped.
pub(crate) fn read_all(start: u64) {
    let mut short = SHORT.lock().unwrap_or_else(|e| e.into_inner());
    if !short.1.is_empty() {
        short.1.remove(&start);
    }
}

/// Title memory by the placed texture views that describe it: per span of
/// memory (its start, its end at full size) the title slots holding a
/// view of a texture that takes exactly that span. A console title need
/// not clear a descriptor when it streams a texture out, so a newer view
/// that cannot be there together with an older one is all that says the
/// older one is stale ([`Rule`] says when that is). Views of one span with
/// different descriptions (the formats of one family, say) are one
/// texture's.
///
/// Spans may overlap: a texture's smallest levels lie at the start of its
/// memory, and a title that holds only those puts the next texture where
/// the larger ones would be (the title: three 512x256 textures
/// of 0x2c000 bytes each whose starts are 0x2000 and 0x4000 apart, all
/// three read by the same frame's draws, run 188). What is there of a
/// texture ends where the next one starts.
/// No host heap is needed, so it is tested without one.
#[derive(Default)]
pub(crate) struct Spans {
    /// When a newer view makes an older one stale.
    rule: Rule,
    /// By start: the end, what texture it is (`va_reuse::placed_identity`;
    /// all 0 with `VICTORY_VA_REUSE` off) and the slots that view it.
    by_start: std::collections::BTreeMap<u64, (u64, [u32; 12], std::collections::BTreeSet<u32>)>,
    // From edsuuu/VI-BR-PORT 4e26b2dff: the address hasher on these hot maps.
    by_slot: std::collections::HashMap<u32, u64, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// The level each slot's view starts at, and where what it is read from
    /// ends ([`Spans::shows`]).
    first: std::collections::HashMap<u32, (u32, u64), std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// The bytes a placed texture takes, by resource description: worked
    /// out once for each (a title writes the views of a few thousand
    /// descriptions, thousands of times a frame).
    sizes: std::collections::HashMap<[u32; 14], Option<u64>>,
    /// Views at address 0 make one another stale as any ([`zero_views_clash`]
    /// says so for every heap; this, for one).
    zero_clash: bool,
}

/// When a view the title writes makes an older view of other memory stale.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Rule {
    /// When it starts where the older one starts: at the same address
    /// with another length, or within the older one's first [`HEAD`]
    /// bytes (or the older within its own). No two textures share the
    /// block of their smallest levels. A view that only reaches into the
    /// address range of an older texture's larger levels says nothing.
    /// A texture shorter than [`HEAD`] has no head past its end
    /// ([`heads_meet`]): the next one may start right after it. A view
    /// at address 0 describes no memory and is not looked at.
    /// (From trustno1 71add4c99 and ReVIctory 6a5eb5672.)
    #[default]
    Start,
    /// [`Rule::Start`] without [`heads_meet`]: any start within [`HEAD`]
    /// bytes of the older one's (`VICTORY_STALE_TEXTURES=head`, the rule
    /// until 2026-11-28). From ReVIctory 6a5eb5672.
    Head,
    /// Whenever their spans at full size overlap (the rule until run
    /// 188, where it made null the slots of textures packed as above:
    /// each view written took its neighbours out of the queue and off the
    /// card, for good). `VICTORY_STALE_TEXTURES=overlap`.
    Overlap,
    /// Never; a view that would be stale under [`Rule::Overlap`] is left
    /// out of the spans instead. `VICTORY_STALE_TEXTURES=0`, as before.
    Never,
}

/// The first bytes of a placed texture that are its own under
/// [`Rule::Start`]: the 4 KiB block its smallest levels share. (Of 129
/// pairs of overlapping neighbours in the listings of runs 188 and 189,
/// none starts closer than 0x2000 to the one before it.)
const HEAD: u64 = 4096;

/// Whether one of two spans starts inside the other's head: its first
/// [`HEAD`] bytes, or all of it where it is shorter than that. The title
/// packs its smallest textures back to back (colour tables of 256 bytes,
/// sixteen to a 4 KiB block): they start well within [`HEAD`] of one
/// another and share no byte, and each one written made its neighbours
/// null (far buildings came out black). From trustno1 71add4c99.
fn heads_meet(a: u64, a_end: u64, b: u64, b_end: u64) -> bool {
    let (low, low_end, high) = if a <= b { (a, a_end, b) } else { (b, b_end, a) };
    high < low.saturating_add(HEAD.min(low_end.saturating_sub(low)))
}

impl Spans {
    /// The bytes of title memory a placed texture with the resource
    /// description `desc` takes (`crate::resource::placed_bytes`).
    fn bytes(&mut self, desc: &[u32; 14]) -> Option<u64> {
        if let Some(&known) = self.sizes.get(desc) {
            return known;
        }
        let bytes = crate::resource::placed_bytes(desc);
        self.sizes.insert(*desc, bytes);
        bytes
    }

    /// The starts of the spans that overlap `[start, end)`, each taken to
    /// end where the next one starts: the last span that starts before
    /// `start`, if it reaches past it at full size, and every span that
    /// starts inside.
    fn overlapping(&self, start: u64, end: u64) -> Vec<u64> {
        let before = self
            .by_start
            .range(..start)
            .next_back()
            .filter(|(_, span)| span.0 > start)
            .map(|(at, _)| *at);
        before.into_iter().chain(self.by_start.range(start..end).map(|(at, _)| *at)).collect()
    }

    /// Slot `index` holds a view of a texture in `[start, end)`. `newer`:
    /// the title wrote it now, so the slots whose views cannot be there
    /// with it ([`Rule`]) are stale: they are returned, and forgotten.
    /// Otherwise (a draw made the slot from what it held), and under
    /// [`Rule::Never`], a view that clashes with other spans is left out.
    #[cfg(test)]
    fn note(&mut self, index: u32, start: u64, end: u64, newer: bool) -> Vec<u32> {
        self.note_with_id(index, start, end, [0; 12], newer)
    }

    /// [`Spans::note`] for a texture that is `identity`
    /// (`va_reuse::placed_identity`): one of another identity at the same
    /// start and end is another texture (`VICTORY_VA_REUSE`), whose slots
    /// are stale. From lobomfz/VIctory-xmem 443cac0 (Tim-van-Oudheusden).
    fn note_with_id(&mut self, index: u32, start: u64, end: u64, identity: [u32; 12], newer: bool) -> Vec<u32> {
        let same =
            |span: Option<&(u64, [u32; 12], std::collections::BTreeSet<u32>)>| span.is_some_and(|s| s.0 == end && s.1 == identity);
        if self.by_slot.get(&index) == Some(&start) && same(self.by_start.get(&start)) {
            return Vec::new();
        }
        self.forget(index);
        // A view at address 0 describes no memory (the title writes views of
        // nothing, each with its own size): nothing can be there with it,
        // and it takes no other view's place (108,157 of a run's 139,485
        // stale views were these). From trustno1 71add4c99 and ReVIctory
        // 6a5eb5672.
        // From cxchhh/victory-gta6 9bbd30e1f: views at address 0 are noted
        // as any, so they make one another stale (`VICTORY_ZERO_VIEWS_CLASH=1`;
        // off by default). Left out there, their slots kept views of no
        // memory, and host copies made for them took the card's memory past
        // its budget within a minute of the world (their run lt1: 18 GB of
        // 11). Here such a view shows the neutral texture
        // (`VICTORY_PLACED_NULL_NEUTRAL`), not a host copy, and a stale slot
        // is unmade: so it stays off unless asked for.
        if end <= start || start == 0 && !(self.zero_clash || zero_views_clash()) {
            return Vec::new();
        }
        let rule = self.rule;
        // The spans the view cannot be there with.
        let near = self.by_start.range(start.saturating_sub(HEAD - 1)..start.saturating_add(HEAD));
        let clashing: Vec<u64> = match rule {
            Rule::Start => near.filter(|&(&at, span)| heads_meet(at, span.0, start, end)).map(|(at, _)| *at).collect(),
            Rule::Head => near.map(|(at, _)| *at).collect(),
            Rule::Overlap | Rule::Never => self.overlapping(start, end),
        };
        let mut stale = Vec::new();
        for at in clashing {
            if at == start && same(self.by_start.get(&at)) {
                continue;
            }
            if !newer || rule == Rule::Never {
                return stale;
            }
            if let Some((old_end, old_identity, slots)) = self.by_start.remove(&at) {
                if at == start && old_end == end && old_identity != identity {
                    va_reuse::identity_stale(slots.len());
                }
                // The first of them are said with both spans, to tell a
                // replacement from a neighbour in one launch's log.
                static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 48 {
                    tracing::info!(
                        slot = index,
                        start = format_args!("{start:#x}"),
                        end = format_args!("{end:#x}"),
                        stale_start = format_args!("{at:#x}"),
                        stale_end = format_args!("{old_end:#x}"),
                        stale_slots = slots.len(),
                        rule = ?rule,
                        "a placed texture view makes older views of other memory stale"
                    );
                }
                for slot in slots {
                    self.by_slot.remove(&slot);
                    stale.push(slot);
                }
            }
        }
        self.by_start.entry(start).or_insert_with(|| (end, identity, Default::default())).2.insert(index);
        self.by_slot.insert(index, start);
        stale
    }

    /// The view in slot `index` starts at level `first` of its texture; the
    /// memory of that and the smaller levels ends at `end`.
    fn shows(&mut self, index: u32, first: u32, end: u64) {
        self.first.insert(index, (first, end));
    }

    /// Whether slot `index`'s view is read from memory at or past `start`.
    fn reaches(&self, index: u32, start: u64) -> bool {
        self.first.get(&index).is_none_or(|&(_, end)| end > start)
    }

    /// The lowest level a view of the texture at `start` starts at.
    fn first_viewed(&self, start: u64) -> Option<u32> {
        self.by_start.get(&start)?.2.iter().filter_map(|slot| self.first.get(slot)).map(|&(first, _)| first).min()
    }

    /// The first span that starts inside `[start, end)` past the first
    /// [`HEAD`] bytes of it.
    fn next_start(&self, start: u64, end: u64) -> Option<u64> {
        self.by_start.range(start.saturating_add(HEAD)..end).next().map(|(at, _)| *at)
    }

    /// The slots that hold a view of the texture at `start`.
    fn slots_at(&self, start: u64) -> Vec<u32> {
        self.by_start.get(&start).map(|span| span.2.iter().copied().collect()).unwrap_or_default()
    }

    /// Slot `index` holds no placed texture view any more.
    fn forget(&mut self, index: u32) {
        self.first.remove(&index);
        let Some(start) = self.by_slot.remove(&index) else {
            return;
        };
        if let Some(span) = self.by_start.get_mut(&start) {
            span.2.remove(&index);
            if span.2.is_empty() {
                self.by_start.remove(&start);
            }
        }
    }

    /// The slots whose texture's memory overlaps `[start, end)`.
    fn slots_in(&self, start: u64, end: u64) -> Vec<u32> {
        self.overlapping(start, end)
            .iter()
            .filter_map(|at| self.by_start.get(at))
            .flat_map(|span| span.2.iter().copied())
            .filter(|&slot| self.reaches(slot, start))
            .collect()
    }

    /// The slots of the textures that hold bytes of `[start, end)`, for a
    /// write there: as [`Spans::slots_in`], but when a texture starts at
    /// `start` itself the one before it is left out (it ends where that
    /// one starts, and a request that fills a texture begins at its first
    /// byte: `slots_in` would name its neighbour with every such write).
    fn slots_holding(&self, start: u64, end: u64) -> Vec<u32> {
        if end <= start {
            return Vec::new();
        }
        let before = if self.by_start.contains_key(&start) {
            None
        } else {
            self.by_start.range(..start).next_back().filter(|(_, span)| span.0 > start).map(|(_, span)| span)
        };
        before
            .into_iter()
            .chain(self.by_start.range(start..end).map(|(_, span)| span))
            .flat_map(|span| span.2.iter().copied())
            .filter(|&slot| self.reaches(slot, start))
            .collect()
    }
}

/// Title memory written behind the guards' back whose bytes are there
/// (DirectStorage's reads into physical pages, at the addresses the title
/// has them mapped; `crate::watch::title_memory_written`), since a texture
/// pass last took the ranges ([`page_written`]). Kept apart from
/// [`REMAPPED`] so that what such writes do is counted by itself.
static PAGE_WRITTEN: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// Since the start: such ranges kept for a pass; ranges dropped because no
/// pass took them; slots of placed textures that held bytes of them when a
/// pass took them; of those, the slots whose texture had been uploaded
/// before the write (out of the queue, or in it after an upload): they are
/// the ones that kept the bytes from before, and the ones made due when
/// `VICTORY_PAGE_WRITES` asks for it.
pub(crate) static PAGE_WRITES: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Frames from the pass that takes a written range to the look at its
/// slots: the levels of one texture arrive in a few requests, and a look
/// two frames on takes those of the next frame with it.
const PAGE_WRITE_AFTER: u64 = 2;

/// The bytes of a write the guards do not see are in title memory `[at,
/// at + len)`: the placed textures there changed with no descriptor
/// written and nothing mapped. Kept for the next texture pass
/// ([`HostHeap::texture_slots_page_written`]), as [`remapped`] keeps its
/// ranges; locks one mutex and calls nothing.
pub(crate) fn page_written(at: usize, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    /// Ranges kept until a pass takes them.
    const MOST: usize = 1 << 15;
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    if end <= SPANNED[0].load(Relaxed) || start >= SPANNED[1].load(Relaxed) {
        return;
    }
    let mut ranges = PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    PAGE_WRITES[0].fetch_add(1, Relaxed);
    if let Some(last) = ranges.last_mut()
        && last.1 == start
    {
        last.1 = end;
        return;
    }
    if ranges.len() >= MOST {
        PAGE_WRITES[1].fetch_add(ranges.len() as u64, Relaxed);
        ranges.clear();
    }
    ranges.push((start, end));
}

/// Title memory the runtime mapped, unmapped or is about to write since a
/// texture pass last took the ranges ([`remapped`]).
static REMAPPED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// The lowest start and the highest end of any span of [`Spans`] so far
/// (the start is `u64::MAX` until there is one): what the runtime does to
/// memory outside is none of the texture pass's business.
static SPANNED: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(u64::MAX),
    std::sync::atomic::AtomicU64::new(0),
];

/// Since the start: slots whose view a newer view of other memory there
/// made stale; ranges of memory noted as mapped, unmapped or written;
/// ranges dropped because no pass took them; slots made due by such
/// ranges; and made slots whose memory was found unmapped (made null).
pub(crate) static STALE: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// When a view the title writes makes older views of other memory stale
/// ([`Rule`]): where it starts in the head of theirs or they in its
/// ([`heads_meet`]), by default; `VICTORY_STALE_TEXTURES=head`: wherever it
/// starts within [`HEAD`] bytes of theirs, the rule until 2026-11-28; `=0`: never, as before; `=overlap`: wherever their
/// spans overlap, the rule until run 188.
fn stale_rule() -> Rule {
    static RULE: std::sync::OnceLock<Rule> = std::sync::OnceLock::new();
    *RULE.get_or_init(|| match std::env::var("VICTORY_STALE_TEXTURES").as_deref() {
        Ok("0") => Rule::Never,
        Ok("overlap") => Rule::Overlap,
        Ok("head") => Rule::Head,
        _ => Rule::Start,
    })
}

/// The runtime mapped or unmapped title memory `[at, at + len)`, or is
/// about to write it through the kernel (`crate::watch`): the placed
/// textures there may have arrived, gone, or changed with no descriptor
/// written. The range is kept for the next texture pass
/// ([`HostHeap::texture_slots_remapped`]). Called with the runtime's own
/// locks held: this locks one mutex of its own and calls nothing.
pub(crate) fn remapped(at: usize, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    /// Ranges kept until a pass takes them.
    const MOST: usize = 1 << 15;
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    if end <= SPANNED[0].load(Relaxed) || start >= SPANNED[1].load(Relaxed) {
        return;
    }
    let mut ranges = REMAPPED.lock().unwrap_or_else(|e| e.into_inner());
    STALE[1].fetch_add(1, Relaxed);
    // Pages are mapped one after the other.
    if let Some(last) = ranges.last_mut()
        && last.1 == start
    {
        last.1 = end;
        return;
    }
    if ranges.len() >= MOST {
        // No pass runs (no shader that picks textures by index is bound):
        // the slots there are looked at when they are due, as before.
        STALE[2].fetch_add(ranges.len() as u64, Relaxed);
        ranges.clear();
    }
    ranges.push((start, end));
}

/// Ranges of memory, those that touch made one (DexNom/VIctory 921d8d3b:
/// several threads map and write, some 5,000 ranges a frame, the same
/// textures' over and over, and each was looked up).
fn join(ranges: &mut Vec<(u64, u64)>) {
    ranges.sort_unstable();
    ranges.dedup_by(|next, last| {
        if next.0 > last.1 {
            return false;
        }
        last.1 = last.1.max(next.1);
        true
    });
}

/// Frames for which a slot a draw read through a table counts as a table's
/// slot ([`HostHeap::tabled`]).
const TABLED_FRAMES: u64 = 240;

/// Frames a write of a table's slot waits in the queue for the draw that
/// reads it, before the slot is taken for one shaders pick by index.
/// Frames as `crate::frame::current` counts them: in its opening cutscene
/// The title begins two or three of them per frame it presents
/// (435 begun in the 353 s of run 52's, for some 140 presented).
const TABLED_GRACE: u64 = 8;

/// Frames for which a record copied into a slot a draw read through a
/// table is left to such a draw ([`HostHeap::copied_tabled`]).
const COPIED_FRAMES: u32 = 8;

/// Frames a record copied into any other slot waits for one, before it is
/// taken for one shaders pick by index ([`HostHeap::copied_wait`]).
const COPIED_GRACE: u64 = 4;

/// In [`HostHeap::tabled`]: a draw read the slot in that frame.
const TABLED_READ: u32 = 1 << 31;

/// Since the start: writes of texture views into slots that count as a
/// table's (due later), and slots that left the queue because a draw read
/// them through a table.
pub(crate) static TABLED_WRITES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether slots draws read through tables leave the queue of textures
/// picked by index; `VICTORY_TABLED_TEXTURES=1` keeps them in it as
/// before.
fn tabled_out() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TABLED_TEXTURES").is_none_or(|v| v != "1"))
}

/// What the queue of textures picked by index knows of a title slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Waiting {
    /// The frame from which the slot is due.
    due: u64,
    /// The frame it was written in.
    written: u64,
    /// Which write of the queue put it here: the pass hands it back with
    /// what it did, so a slot written again meanwhile stays as written.
    write: u64,
    /// Looks in a row that found nothing to upload (its memory not mapped,
    /// or no more of it than at the last upload).
    looks: u8,
    /// Bytes of its memory that were mapped when it was last uploaded
    /// without all of it there; 0: not uploaded yet.
    mapped: u64,
    /// For a slot uploaded whole and looked at again
    /// ([`TextureQueue::recheck`]): where its memory is (address, bytes),
    /// the fingerprint it had at the upload, how many looks found it
    /// unchanged, and the frame of the upload. A fingerprint of 0: none.
    checked: (u64, u64, u64, u8, u64),
    /// When the slot first waited for this (`crate::host::now_ms`), for
    /// `crate::texlate`: kept over writes until it is brought up to date;
    /// and whether it waited for its memory meanwhile.
    since: u64,
    waited: bool,
    /// When a look last found its memory away (or no more of it): 0 none.
    away: u64,
    /// What made it due, for `crate::upstat`: 0 a write of the slot (or a
    /// draw or the pass making it), 1 memory mapped, unmapped or written by
    /// the runtime under it, 2 a filling that read less than was mapped, 3 a
    /// page written behind the guards, 4 a held level left without the
    /// card's memory, 5 an upload that did not run.
    why: u8,
}

/// Whether a slot's record of a texture object the host renders to or writes
/// (a target, depth or unordered access texture: not `resource::title_fills`)
/// is queued for the pass over textures picked by index, as any texture
/// (`VICTORY_QUEUE_HOST_TEXTURES=0`: it is not, and the slot leaves the queue
/// as a buffer view's would; queued when unset). After trustno1 5dda41dd.
/// Left off here as measured: with 0 the passes looked at 1.04-1.07 million
/// slots a run against 2.2-2.9 million and ended on card room 45-53 times
/// against 96-162, the frame rate and the time from written to shown the
/// same (331-392 ms against 352-391), but the waitress's face was black for
/// seconds in both runs with it (qh1 at 114-116 s, qh3) and not in the runs
/// without (qh2, qh4, ru2-ru8): a bake's pass is asked less often.
///
/// The pass takes such a slot and finds nothing to bring up to date: it
/// neither makes nor uploads anything for it, and takes it out. The title
/// writes such views into its tables' slots every frame, so they are queued
/// again and again, take the queue's lock, and stand among the slots due
/// (here 2,846 of 3,148 slots due in a sample of run ru7 were of textures
/// the title does not fill). Not behaviour-neutral: the slots due are fewer,
/// so a pass reaches others sooner, the catch-up budget
/// (`VICTORY_TEXTURE_CATCHUP`, by the count due) starts less often, and a
/// bake's pass is asked less often (the queue's write count).
pub(crate) fn queue_host_textures() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUEUE_HOST_TEXTURES").is_none_or(|v| v != "0"))
}

/// Records of textures the host writes left out of the queue
/// ([`queue_host_textures`]) since the start, counted by each thread in
/// batches.
pub(crate) static HOST_TEXTURES_LEFT_OUT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn host_texture_left_out() {
    const BATCH: u32 = 64;
    thread_local! {
        static N: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }
    N.with(|n| {
        let now = n.get() + 1;
        if now >= BATCH {
            HOST_TEXTURES_LEFT_OUT.fetch_add(u64::from(now), std::sync::atomic::Ordering::Relaxed);
            n.set(0);
        } else {
            n.set(now);
        }
    });
}

// From ReTerryDavis/ReVIctory dddc21cba (adapted: no texture thread here).
/// Slots written with a view of a texture the pass makes, due now, since a
/// round of the heaps' records last asked for a texture pass for them
/// ([`fresh_textures`]).
static FRESH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The heap (its address) a round asked a texture pass of, not run yet: the
/// next list in the frame that picks from it runs one ([`fresh_wanted`]).
static FRESH_HEAP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Since the last frame line: passes asked for by rounds, the slots they
/// were asked for, and passes lists ran for them.
static FRESH_ASKED: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether the texture pass is asked for as soon as the slots that need it are
/// written (`VICTORY_TEXTURES_AT_ONCE=1`; off: once a frame, by the first
/// list that needs the heap, as before).
///
/// Off by default here: in the prologue's window scene it cost ~1 ms a frame
/// (median 44.3–44.5 ms with it, runs ab1/ab2; 43.2–43.4 without, ab3;
/// 42.6–43.3 before the port, ab0; 2026-11-29), and gray textures had not
/// been seen in this tree.
///
/// The title fills a small texture's memory, writes its view into a slot and
/// draws with it in the same frame: the console's card reads the memory as it
/// is. Here the slot waits for the pass, and what was written after the
/// frame's pass had begun waited for the next frame's: in a ReVIctory
/// recording 23,703 slots were written about 40 % into a frame and shown 26 ms
/// later in the mean, one frame gray. Trees whose blossoms became pale cards,
/// road decals that became gray patches.
///
/// ReVIctory runs the asked pass on a thread of its own and uploads through
/// the copy queue ahead (`VICTORY_HEAP_TEXTURES_ASIDE`), which this tree does
/// not have: here the next list of the same frame that picks from the heap
/// runs the texture pass again (`State::heap_buffers`), within the frame's
/// bytes of the pass, before its draw.
pub(crate) fn textures_at_once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_TEXTURES_AT_ONCE"))
}

/// Whether a round of the heaps' records that just ended asks for a pass: how
/// many slots wait for one.
fn take_fresh(fresh: &std::sync::atomic::AtomicU64, on: bool) -> Option<u64> {
    let n = fresh.swap(0, std::sync::atomic::Ordering::Relaxed);
    (on && n > 0).then_some(n)
}

/// A round of the heaps' records is over: where it wrote slots whose textures
/// wait, a texture pass over `heap` is asked for now ([`textures_at_once`]).
pub(crate) fn fresh_textures(heap: impl FnOnce() -> Option<usize>) {
    if let Some(n) = take_fresh(&FRESH, textures_at_once())
        && let Some(heap) = heap()
    {
        FRESH_HEAP.store(heap, std::sync::atomic::Ordering::Release);
        FRESH_ASKED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        FRESH_ASKED[1].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Whether a texture pass over the heap at `heap` was asked for by a round
/// and not run yet; if so, the caller runs it (asked of once).
pub(crate) fn fresh_wanted(heap: usize) -> bool {
    use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed};
    FRESH_HEAP.load(Relaxed) == heap && FRESH_HEAP.compare_exchange(heap, 0, AcqRel, Acquire).is_ok()
}

/// A list runs a pass [`fresh_wanted`] asked of it.
pub(crate) fn fresh_ran() {
    FRESH_ASKED[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// For the frame-rate line.
pub(crate) fn fresh_log(frames: f64) {
    let [asked, slots, ran] = FRESH_ASKED.each_ref().map(|n| n.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    if asked > 0.0 {
        tracing::info!(
            "texture passes asked for as slots were written (VICTORY_TEXTURES_AT_ONCE), per frame: {asked:.2}, for {slots:.1} slots; run by lists {ran:.2}"
        );
    }
}

/// The queue of title slots whose texture view waits to be brought up to
/// date for shaders that pick textures by index: which are due, and in
/// which order (no host heap needed, so it is tested without one).
#[derive(Default)]
pub(crate) struct TextureQueue {
    /// (Hashed, not in order: some ten thousand slots go in and out a frame,
    /// and every order taken of them is by write. From
    /// ReTerryDavis/ReVIctory 925ac0a32.)
    slots: std::collections::HashMap<u32, Waiting, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// The slots by the frame they are due from and their number, kept with
    /// every change of a slot's `due` ([`TextureQueue::moved`]): a pass takes
    /// the due ones without a walk over all of them ([`queue_by_due`]). A
    /// heap keeps some 25,000 slots waiting, of which 100 to 470 fall due a
    /// frame. From ProjectLeonida/mandy 716fc15d7.
    by_due: std::collections::BTreeSet<(u64, u32)>,
    /// How many slots are of each [`waiting_kind`], kept with every change
    /// ([`TextureQueue::reclass`]): the census without a walk over all.
    kinds: [u64; 3],
    writes: u64,
    /// Slots held back because the card had no room for the host copy
    /// they need ([`TextureQueue::hold`]), each with the write it was
    /// held as.
    held: std::collections::BTreeMap<u32, u64>,
    /// Which slots are in `slots`, for those who only want one out
    /// ([`Queued`]).
    queued: std::sync::Arc<Queued>,
    /// The write counter the shards of one queue number their writes from
    /// ([`TextureShards`], `VICTORY_TEXTURE_SHARDS`); none: `writes`.
    counter: Option<std::sync::Arc<std::sync::atomic::AtomicU64>>,
}

/// A bit for each slot of a heap's [`TextureQueue`], changed under its lock
/// and read without it: most of the 50,000 descriptors a frame written,
/// looked at and made are not textures, and all of them took that lock to
/// take nothing out of the queue (12 ms a frame of waiting, run city1).
/// Empty: not known.
#[derive(Default)]
pub(crate) struct Queued(Box<[std::sync::atomic::AtomicU64]>);

impl Queued {
    fn new(slots: u32) -> Queued {
        Queued((0..slots.div_ceil(64)).map(|_| std::sync::atomic::AtomicU64::new(0)).collect())
    }

    fn set(&self, slot: u32, there: bool) {
        use std::sync::atomic::Ordering::SeqCst;
        if let Some(word) = self.0.get(slot as usize / 64) {
            let bit = 1 << (slot % 64);
            if there {
                word.fetch_or(bit, SeqCst);
            } else {
                word.fetch_and(!bit, SeqCst);
            }
        }
    }

    /// Whether `slot` may be in the queue.
    fn may(&self, slot: u32) -> bool {
        let word = self.0.get(slot as usize / 64);
        word.is_none_or(|w| w.load(std::sync::atomic::Ordering::SeqCst) >> (slot % 64) & 1 != 0)
    }
}

/// Slots due of a [`TextureQueue`], of those looked at before and of the
/// others: the frame each was written in, the slot and its write's number.
type Due = [Vec<(u64, u32, u64)>; 2];

impl TextureQueue {
    /// The number of a new write ([`Waiting::write`]): counted over the
    /// run, by this queue or by the counter its shards share.
    fn next_write(&mut self) -> u64 {
        match &self.counter {
            Some(counter) => counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1,
            None => {
                self.writes += 1;
                self.writes
            }
        }
    }

    fn insert(&mut self, index: u32, waiting: Waiting) {
        // From ProjectLeonida/mandy 716fc15d7: the index by due frame and the
        // kinds' counts follow every slot put or taken out.
        let (due, kind) = (waiting.due, waiting_kind(&waiting));
        self.kinds[kind] += 1;
        match self.slots.insert(index, waiting) {
            Some(old) => {
                self.by_due.remove(&(old.due, index));
                self.kinds[waiting_kind(&old)] -= 1;
            }
            None => self.queued.set(index, true),
        }
        self.by_due.insert((due, index));
    }

    fn take_out(&mut self, index: u32) -> bool {
        let Some(old) = self.slots.remove(&index) else {
            return false;
        };
        self.by_due.remove(&(old.due, index));
        self.kinds[waiting_kind(&old)] -= 1;
        self.queued.set(index, false);
        true
    }

    /// Slot `index`, due from frame `was`, is due from `now`
    /// ([`TextureQueue::by_due`]).
    fn moved(&mut self, index: u32, was: u64, now: u64) {
        if was != now {
            self.by_due.remove(&(was, index));
            self.by_due.insert((now, index));
        }
    }

    /// A slot of [`waiting_kind`] `was` is of `now` ([`TextureQueue::kinds`]).
    fn reclass(&mut self, was: usize, now: usize) {
        self.kinds[was] -= 1;
        self.kinds[now] += 1;
    }

    /// The slots due at `frame` with their entries: from the index by due
    /// frame ([`queue_by_due`]) or a walk over all, in slot order.
    fn due_entries(&self, frame: u64) -> Box<dyn Iterator<Item = (u32, &Waiting)> + '_> {
        if queue_by_due() {
            Box::new(self.by_due.range(..=(frame, u32::MAX)).filter_map(|&(_, index)| self.slots.get(&index).map(|w| (index, w))))
        } else {
            Box::new(self.slots.iter().filter(move |(_, w)| w.due <= frame).map(|(&index, w)| (index, w)))
        }
    }

    /// A texture view was written into slot `index` in `frame`, due from
    /// frame `due`. `seen`: it was not written, a draw or the pass made
    /// the host slot from a view the queue may hold already, which then
    /// stays as it is.
    fn written(&mut self, index: u32, frame: u64, due: u64, seen: bool) {
        if seen && self.slots.contains_key(&index) {
            return;
        }
        let write = self.next_write();
        let (since, waited, away) = self.kept(index);
        self.insert(index, Waiting { due, written: frame, write, looks: 0, mapped: 0, checked: (0, 0, 0, 0, 0), since, waited, away, why: 0 });
    }

    /// What a slot written again keeps of its wait.
    fn kept(&self, index: u32) -> (u64, bool, u64) {
        self.slots.get(&index).map_or_else(
            || (crate::host::now_ms(), false, 0),
            |w| (w.since, w.waited || w.looks > 0 || w.mapped > 0, w.away),
        )
    }

    /// When slot `index` began to wait, whether it waited for its memory, and
    /// when a look last found that away.
    fn since(&self, index: u32) -> Option<(u64, bool, u64)> {
        self.slots.get(&index).map(|w| (w.since, w.waited || w.looks > 0 || w.mapped > 0, w.away))
    }

    fn remove(&mut self, index: u32) {
        self.take_out(index);
    }

    /// Up to `max` slots due at `frame`, each with its write number, in
    /// the order to serve them ([`texture_interleave`], on by default;
    /// DexNom/VIctory 5f4c3df):
    /// - a slot looked at before (its memory was not mapped, or only part
    ///   of it) and one never looked at, in turns, the first pick of the
    ///   pass rotating by frame (`frame & 1`): a pass held to a time or a
    ///   byte budget stopped inside a backlog of thousands of retries and
    ///   never reached a texture written since;
    /// - the retries newest write first; the first looks the newest write
    ///   and the oldest in turns, which of the two first rotating by frame
    ///   too (`frame & 2`): slot order served the low slots of a backlog of
    ///   25,000-40,000 while the textures of the shot on screen waited
    ///   (run 52: 98% of the drawn pixels had no colour texture in the
    ///   first 3D frames).
    ///
    /// `VICTORY_TEXTURE_INTERLEAVE=0`: every retry first, then the first
    /// looks newest and oldest in turns starting with the newest, as before.
    #[cfg(test)]
    fn due(&self, frame: u64, max: usize) -> Vec<(u32, u64)> {
        Self::in_order(self.all_due(frame), frame, max)
    }

    /// The slots due at `frame`, for [`TextureQueue::in_order`].
    fn all_due(&self, frame: u64) -> Due {
        let mut due = Due::default();
        // (By due frame and slot with the index: the order served is the
        // writes', sorted after.)
        for (index, w) in self.due_entries(frame) {
            due[usize::from(w.looks == 0 && w.mapped == 0)].push((w.written, index, w.write));
        }
        due
    }

    /// What [`TextureQueue::due`] says of `due` at `frame` (with nothing
    /// held: some ten thousand slots are sorted).
    fn in_order(due: Due, frame: u64, max: usize) -> Vec<(u32, u64)> {
        if max == 0 {
            return Vec::new();
        }
        let due = Self::trimmed(due, max);
        if texture_interleave() {
            Self::interleaved(due, frame, max)
        } else {
            Self::retries_first(due, max)
        }
    }

    /// Of `due`, only what an order of `max` slots can take: the `max`
    /// newest retries, and of the first looks the `max` newest and the `max`
    /// oldest (taken from both ends, never more than `max` from either). The
    /// order is the same; only what is sorted is less (some ten thousand
    /// slots for passes of a few hundred). After ReTerryDavis/ReVIctory
    /// 925ac0a32 (partial selection in `in_order`).
    fn trimmed([mut again, mut fresh]: Due, max: usize) -> Due {
        let newest_first = |a: &(u64, u32, u64), b: &(u64, u32, u64)| b.2.cmp(&a.2);
        if again.len() > max {
            again.select_nth_unstable_by(max, newest_first);
            again.truncate(max);
        }
        if fresh.len() > 2 * max {
            fresh.select_nth_unstable_by(max, newest_first);
            let older = fresh.len() - max;
            let k = older - max;
            fresh[max..].select_nth_unstable_by(k, newest_first);
            fresh.drain(max..max + k);
        }
        [again, fresh]
    }

    /// Retries and first looks in turns ([`TextureQueue::due`]; after
    /// DexNom/VIctory 5f4c3df's `TextureQueue::due`).
    fn interleaved([mut again, fresh]: Due, frame: u64, max: usize) -> Vec<(u32, u64)> {
        // By the number of the write, counted over the run: the newest last.
        let by_write = |a: &(u64, u32, u64), b: &(u64, u32, u64)| a.2.cmp(&b.2);
        again.sort_unstable_by(by_write);
        let mut fresh = fresh;
        fresh.sort_unstable_by(by_write);
        let count = max.min(again.len() + fresh.len());
        let mut fresh = fresh.into_iter();
        // A pass held to a budget may stop after one slot: its first pick
        // rotates across frames as well as within the pass.
        let mut retry = frame & 1 == 0;
        let mut newest = again.is_empty() || frame & 2 == 0;
        let mut order = Vec::with_capacity(count);
        while order.len() < count {
            let next = if !again.is_empty() && (retry || fresh.len() == 0) {
                again.pop()
            } else {
                let next = if newest { fresh.next_back() } else { fresh.next() };
                newest = !newest;
                next
            };
            let Some((_, index, write)) = next else { break };
            order.push((index, write));
            retry = !retry;
        }
        order
    }

    /// Every retry first, then the first looks newest and oldest in turns
    /// (`VICTORY_TEXTURE_INTERLEAVE=0`, the order before).
    fn retries_first([mut again, mut fresh]: Due, max: usize) -> Vec<(u32, u64)> {
        // By the number of the write, counted over the run.
        let newest_first = |a: &(u64, u32, u64), b: &(u64, u32, u64)| b.2.cmp(&a.2);
        again.sort_unstable_by(newest_first);
        fresh.sort_unstable_by(newest_first);
        let mut order: Vec<(u32, u64)> = again.iter().map(|&(_, index, write)| (index, write)).collect();
        let (mut new, mut old) = (0, fresh.len());
        while new < old && order.len() < max {
            order.push((fresh[new].1, fresh[new].2));
            new += 1;
            if new < old && order.len() < max {
                old -= 1;
                order.push((fresh[old].1, fresh[old].2));
            }
        }
        order.truncate(max);
        order
    }

    /// The entry of `index` if it is still the write the pass was handed.
    fn same(&mut self, index: u32, write: u64) -> Option<&mut Waiting> {
        self.slots.get_mut(&index).filter(|w| w.write == write)
    }

    /// Slot `index` is up to date: out of the queue until written again.
    fn done(&mut self, index: u32, write: u64) {
        if self.same(index, write).is_some() {
            self.take_out(index);
        }
    }

    /// Nothing to upload at slot `index` now: looked at again after 1, 2,
    /// 4, ... frames, at most `most`.
    fn later(&mut self, index: u32, write: u64, frame: u64, most: u64) {
        if let Some(w) = self.same(index, write) {
            let (was, kind) = (w.due, waiting_kind(w));
            w.due = frame + (1u64 << w.looks.min(16)).min(most.max(1));
            w.looks = w.looks.saturating_add(1);
            w.away = crate::host::now_ms();
            let (now, now_kind) = (w.due, waiting_kind(w));
            self.moved(index, was, now);
            self.reclass(kind, now_kind);
        }
    }

    /// The card has no room for the host copy slot `index` needs: it is
    /// not handed out again before frame `due`, or before the card has
    /// room again ([`TextureQueue::room`]). Nothing else of it changes: it
    /// is not a slot "waiting for its memory", and when it is due it has
    /// its old place among the slots never looked at. (It stayed due, so
    /// every pass on a full card looked at the same few hundred slots
    /// again and stopped there, and the slots behind them were never
    /// reached: the ones whose host copy exists and only wants bringing up
    /// to date, and the ones whose memory went, which is what lets host
    /// copies go and makes room.)
    fn hold(&mut self, index: u32, write: u64, due: u64) {
        if let Some(w) = self.same(index, write) {
            let was = w.due;
            w.due = w.due.max(due);
            let now = w.due;
            self.moved(index, was, now);
            self.held.insert(index, write);
        }
    }

    /// The card has room again at `frame`: the slots held back for lack of
    /// it are due now, as if they had never been held. Returns how many.
    fn room(&mut self, frame: u64) -> usize {
        let held = std::mem::take(&mut self.held);
        let mut back = 0;
        for (index, write) in held {
            if let Some(w) = self.same(index, write) {
                let was = w.due;
                w.due = w.due.min(frame);
                let now = w.due;
                self.moved(index, was, now);
                back += 1;
            }
        }
        back
    }

    /// Slot `index` was uploaded with `mapped` bytes of its memory there,
    /// not all of it: looked at again from frame `due`.
    fn partly(&mut self, index: u32, write: u64, due: u64, mapped: u64) {
        if let Some(w) = self.same(index, write) {
            let (was, kind) = (w.due, waiting_kind(w));
            (w.due, w.looks, w.mapped) = (due, 0, mapped.max(1));
            let now_kind = waiting_kind(w);
            self.moved(index, was, due);
            self.reclass(kind, now_kind);
        }
    }

    /// Slot `index` was uploaded whole from memory `at` (address, bytes)
    /// with fingerprint `print`: looked at again from frame `due`, for a
    /// title that fills a texture's memory after it wrote the view (the
    /// `looks`-th such look; `uploaded` is the upload's frame).
    #[allow(clippy::too_many_arguments)]
    fn recheck(&mut self, index: u32, write: u64, due: u64, at: (u64, u64), print: u64, looks: u8, uploaded: u64) {
        if let Some(w) = self.same(index, write) {
            let (was, kind) = (w.due, waiting_kind(w));
            (w.due, w.looks, w.mapped) = (due, 1, 0);
            w.checked = (at.0, at.1, print, looks, uploaded);
            let now_kind = waiting_kind(w);
            self.moved(index, was, due);
            self.reclass(kind, now_kind);
        }
    }

    /// What [`TextureQueue::recheck`] noted of slot `index`, if it is
    /// waiting for such a look.
    fn checked(&self, index: u32) -> Option<(u64, u64, u64, u8, u64)> {
        self.slots.get(&index).map(|w| w.checked).filter(|c| c.2 != 0)
    }

    /// The memory slot `index`'s texture lies in was mapped, unmapped or
    /// written in `frame`: the slot is looked at from frame `due` as one
    /// written now, whatever was known of it (a pass at work on it does
    /// not take it out).
    fn changed(&mut self, index: u32, frame: u64, due: u64, why: u8) {
        let write = self.next_write();
        let due = self.slots.get(&index).map_or(due, |w| w.due.min(due));
        let (since, waited, away) = self.kept(index);
        self.insert(index, Waiting { due, written: frame, write, looks: 0, mapped: 0, checked: (0, 0, 0, 0, 0), since, waited, away, why });
    }

    /// Bytes of slot `index`'s memory that were mapped at its last upload
    /// (0: not uploaded, or all of it was).
    fn mapped(&self, index: u32) -> u64 {
        self.slots.get(&index).map_or(0, |w| w.mapped)
    }

    /// For the frame line: slots in the queue; of them due at `frame`;
    /// waiting for their memory (looked at, never uploaded); uploaded in
    /// part; and the frames the oldest due one has waited since its write.
    fn census(&self, frame: u64) -> [u64; 5] {
        if queue_by_due() {
            // From ProjectLeonida/mandy 716fc15d7: the kinds as kept, the due
            // ones by their index, no walk over the slots that wait.
            let mut c = [self.slots.len() as u64, 0, self.kinds[1], self.kinds[2], 0];
            for (_, w) in self.due_entries(frame) {
                c[1] += 1;
                c[4] = c[4].max(frame.saturating_sub(w.written));
            }
            return c;
        }
        let mut c = [self.slots.len() as u64, 0, 0, 0, 0];
        for w in self.slots.values() {
            if w.mapped > 0 {
                c[3] += 1;
            } else if w.looks > 0 {
                c[2] += 1;
            }
            if w.due <= frame {
                c[1] += 1;
                c[4] = c[4].max(frame.saturating_sub(w.written));
            }
        }
        c
    }
}

/// How many shards a view heap's queue of textures picked by index is kept
/// in ([`TextureShards`]): `VICTORY_TEXTURE_SHARDS=<n>` (rounded up to a
/// power of two, at most 64); unset, 0 or 1: one, as before. Off by default.
///
/// Every texture view the title writes into a slot (`create_placed_srv`,
/// `copy_simple`), and every slot a draw makes from one, passes the queue
/// under its lock, from the title's five or six recording threads at once,
/// with the texture pass handing back its slots one by one under the same
/// lock. The title profile of run t75 (walking, 34.9 ms frames) has a
/// recording thread 0.66 ms a frame in `Mutex::lock_contended` (0.71 in
/// `WaitOnAddress`) under `create_placed_srv` and `HostHeap::mirror_inner`,
/// the others less (below the report's cut), some 1.3-1.6 thread-ms a frame
/// in all. This lock and `placed` are the two std locks a placed view's
/// write takes there: `VICTORY_LOCK_STATS=1` tells them apart
/// (`HOST_TEXTURES`, `HOST_PLACED`).
///
/// Sharded by slot, a slot's every change is still made under one lock (its
/// shard's), in the order it was made; the write numbers the pass orders
/// by ([`TextureQueue::in_order`]: newest and oldest, by number) come from
/// one counter for all shards, taken under the slot's lock, so they are
/// unique and each slot's newer write has the higher number, as with one
/// lock. A pass gathers the due slots shard by shard (a write landing in a
/// shard already gathered is one that came just after the pass, as it may
/// with one lock), and sorts them by number as before: the same order.
/// Batches (slots whose memory changed, slots made stale) take each slot's
/// shard in slot order, so their numbers follow slot order as before.
pub(crate) fn texture_shards() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        let n = std::env::var("VICTORY_TEXTURE_SHARDS").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(1);
        let n = n.clamp(1, 64).next_power_of_two();
        if n > 1 {
            tracing::info!("texture queue: {n} shards by slot per view heap, one write counter (VICTORY_TEXTURE_SHARDS; VICTORY_LOCK_STATS=1 shows HOST_TEXTURES waits)");
        }
        n
    })
}

/// A view heap's [`TextureQueue`] in shards by slot ([`texture_shards`]).
/// With one shard it is the one queue behind one lock it was.
pub(crate) struct TextureShards {
    shards: Box<[Mutex<TextureQueue>]>,
    /// log2 of the number of shards.
    bits: u32,
    /// The write counter of all shards (more than one).
    counter: std::sync::Arc<std::sync::atomic::AtomicU64>,
}

impl TextureShards {
    fn new(queued: std::sync::Arc<Queued>, n: usize) -> Self {
        let n = n.clamp(1, 64).next_power_of_two();
        let counter = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let shared = (n > 1).then(|| counter.clone());
        let shards = (0..n)
            .map(|_| Mutex::new(TextureQueue { queued: queued.clone(), counter: shared.clone(), ..Default::default() }))
            .collect();
        TextureShards { shards, bits: n.trailing_zeros(), counter }
    }

    fn shard_of(&self, index: u32) -> usize {
        if self.bits == 0 {
            0
        } else {
            // (Neighbours, which one thread writes in a row, apart.)
            (index.wrapping_mul(0x9E37_79B1) >> (32 - self.bits)) as usize
        }
    }

    fn lock_shard(&self, shard: usize) -> std::sync::MutexGuard<'_, TextureQueue> {
        crate::lockstat::lock(crate::lockstat::L::HostTextures, &self.shards[shard])
    }

    /// The queue slot `index` is in, locked.
    fn of(&self, index: u32) -> std::sync::MutexGuard<'_, TextureQueue> {
        self.lock_shard(self.shard_of(index))
    }

    /// Every shard, locked one after the other.
    fn each(&self, mut f: impl FnMut(&mut TextureQueue)) {
        for shard in 0..self.shards.len() {
            f(&mut self.lock_shard(shard));
        }
    }

    /// `f` for each of `slots` in turn, with its queue locked: with one
    /// shard under one lock taken once, as before; else each slot under its
    /// shard's lock.
    fn for_slots(&self, slots: impl IntoIterator<Item = u32>, mut f: impl FnMut(&mut TextureQueue, u32)) {
        if self.shards.len() == 1 {
            let mut queue = self.lock_shard(0);
            for slot in slots {
                f(&mut queue, slot);
            }
        } else {
            for slot in slots {
                f(&mut self.of(slot), slot);
            }
        }
    }

    /// The number of the last write ([`HostHeap::texture_news`]).
    fn writes(&self) -> u64 {
        if self.shards.len() == 1 {
            self.lock_shard(0).writes
        } else {
            self.counter.load(std::sync::atomic::Ordering::Relaxed)
        }
    }

    /// [`TextureQueue::all_due`] and [`TextureQueue::census`] over the shards
    /// (`due`: whether the due slots are wanted).
    fn all_due_and_census(&self, frame: u64, due: bool) -> (Due, [u64; 5]) {
        let mut all = Due::default();
        let mut census = [0u64; 5];
        self.each(|queue| {
            if due {
                let [again, fresh] = queue.all_due(frame);
                all[0].extend(again);
                all[1].extend(fresh);
            }
            let c = queue.census(frame);
            for i in 0..4 {
                census[i] += c[i];
            }
            census[4] = census[4].max(c[4]);
        });
        (all, census)
    }
}

/// What a queued slot waits as, for [`TextureQueue::census`]: 0 never looked
/// at, 1 waiting for its memory (looked at, nothing uploaded), 2 uploaded in
/// part. From ProjectLeonida/mandy 716fc15d7.
fn waiting_kind(w: &Waiting) -> usize {
    if w.mapped > 0 {
        2
    } else if w.looks > 0 {
        1
    } else {
        0
    }
}

/// Whether a texture pass takes the due slots from the queue's index by due
/// frame ([`TextureQueue::by_due`]) instead of a walk over every slot that
/// waits (2.6 % of the thread that records the list ahead; the textures' part
/// 4.64 -> 3.40 ms a frame upstream). Same slots, same order. On unless
/// `VICTORY_QUEUE_BY_DUE=0`. From ProjectLeonida/mandy 716fc15d7.
fn queue_by_due() -> bool {
    crate::toggled!("VICTORY_QUEUE_BY_DUE")
}

/// Whether `view` is of a texture the title may fill itself: a texture it
/// placed in memory, or a texture object.
pub(crate) fn is_texture_view(view: &View) -> bool {
    match view {
        View::Placed(false, resource, _) => resource[0] != 1,
        View::Shader(r, _) => crate::resource::buffer_bytes(*r as crate::object::This).is_none(),
        _ => false,
    }
}

/// Buffer views left null because the host would refuse them
/// ([`buffer_view_ok`]), since the start.
pub(crate) static REFUSED_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a dynamic raw view ([`HostHeap::raw_at`], [`HostHeap::raw_uav_at`]) is kept
/// inside the buffer it views ([`raw_range`]). On by default; `VICTORY_RAW_VIEW_CLAMP=0`
/// makes it from the range asked for, as before (what would have been cut is still
/// counted). From ProjectLeonida/mandy a07610787.
fn raw_view_clamp() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RAW_VIEW_CLAMP").is_none_or(|v| v != "0"))
}

/// How a dynamic raw view's range was cut to its buffer ([`raw_range`]); the index of its
/// counter in [`RAW_CUTS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RawCut {
    /// It begins where no whole dword of the buffer is left: a null view.
    Past = 0,
    /// It runs past the buffer's end (or past `u32::MAX` dwords): the dwords that fit.
    Shortened = 1,
    /// Under a dword asked for: one, as before.
    Short = 2,
    /// It does not begin on 16 bytes, as a raw view must: a null view.
    Unaligned = 3,
}

/// Dynamic raw views cut to their buffer since the start ([`raw_range`]), shader then
/// unordered ones, by [`RawCut`]; with `VICTORY_RAW_VIEW_CLAMP=0` those that would have
/// been.
pub(crate) static RAW_CUTS: [[std::sync::atomic::AtomicU64; 4]; 2] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 4] }; 2];

/// A raw view of `len` bytes from byte `offset` of a buffer of `width` bytes, as the host
/// takes it: its first dword and its dwords, kept inside the buffer, or none (a null view)
/// when it begins where no whole dword is left or off the 16 bytes a raw view begins on;
/// and how it was cut, if it was. A view's reads past its buffer's end reach whatever the
/// driver placed after it, and a dynamic raw view was made from the range the title asked
/// for without asking the buffer. Under a dword asked for still reads one, as before.
///
/// From ProjectLeonida/mandy a07610787, after naixue2233/Yuk1-nvdia-gta6 34452a2 (GPL-3.0),
/// which has it from MystifiedSky/VIctory-NVIDIA-Improved aec85ef, itself
/// fxceless/victory-fork pull request 1266 (lichenlang89, dd5e8c9e): there it took away a
/// violet patch on lit floors and streaks across white frames.
fn raw_range(width: u64, offset: u64, len: u64) -> (Option<(u64, u32)>, Option<RawCut>) {
    if !offset.is_multiple_of(16) {
        return (None, Some(RawCut::Unaligned));
    }
    let (first, words) = (offset / 4, width / 4);
    if first >= words {
        return (None, Some(RawCut::Past));
    }
    let asked = (len / 4).max(1);
    let dwords = asked.min(words - first).min(u64::from(u32::MAX));
    let cut = if dwords < asked {
        Some(RawCut::Shortened)
    } else if len < 4 {
        Some(RawCut::Short)
    } else {
        None
    };
    (Some((first, dwords as u32)), cut)
}

/// [`raw_range`] of `buffer`, counted in `RAW_CUTS[which]` (0 shader, 1 unordered), or the
/// range as asked for with `VICTORY_RAW_VIEW_CLAMP=0`.
fn raw_view_range(buffer: &ID3D12Resource, offset: u64, len: u64, which: usize) -> Option<(u64, u32)> {
    // SAFETY: a live buffer.
    let width = unsafe { buffer.GetDesc() }.Width;
    let (range, cut) = raw_range(width, offset, len);
    if let Some(cut) = cut {
        RAW_CUTS[which][cut as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    if raw_view_clamp() {
        range
    } else {
        Some((offset / 4, (len / 4).clamp(1, u64::from(u32::MAX)) as u32))
    }
}

/// [`RAW_CUTS`] for the frame line.
pub(crate) fn raw_cuts_line() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let [srv, uav] = RAW_CUTS.each_ref().map(|cuts| cuts.each_ref().map(|n| n.load(Relaxed)));
    format!(
        "dynamic raw views cut to their buffer so far (VICTORY_RAW_VIEW_CLAMP=0: counted, not cut): shader {} \
         ({} begun past its end, null; {} shortened; {} under a dword; {} off 16 bytes, null), unordered {} \
         ({} past, {} shortened, {} under a dword, {} off 16 bytes)",
        srv.iter().sum::<u64>(),
        srv[0],
        srv[1],
        srv[2],
        srv[3],
        uav.iter().sum::<u64>(),
        uav[0],
        uav[1],
        uav[2],
        uav[3]
    )
}

/// Whether the host device is gone, and why (the first time it is asked
/// after that): for passes that make many views, to name the one that did
/// it.
pub(crate) fn device_removed() -> Option<String> {
    let host = host()?;
    // SAFETY: a plain query.
    let reason = unsafe { host.device.GetDeviceRemovedReason() };
    reason.err().map(|e| e.to_string())
}

/// Writes of title view-heap slots with a placed texture view and with a
/// view of a texture object, since the start (diagnostic counts).
pub(crate) static PLACED_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static OBJECT_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Bytes per element of a buffer view, as the console's descriptor holds
/// them for indexed reads (structured: the stride; raw: 1, the index is the
/// byte; typed: the format's); `None` if `view` is not a buffer view.
fn view_stride(view: &View) -> Option<u32> {
    let (stride, raw, format) = view_elements(view)?;
    Some(if stride > 0 {
        stride
    } else if raw {
        1
    } else {
        crate::resource::element(format).map_or(0, |(bytes, _)| bytes as u32)
    })
}

/// What else the table of strides says of a typed buffer view of an integer
/// format (`victory_shader::emit::VIEW_INTEGER`); 0 for any other view.
fn view_kind(view: &View) -> u32 {
    use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
    match view_elements(view) {
        Some((0, false, 3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62)) => VIEW_INTEGER,
        Some((0, false, 4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64)) => VIEW_INTEGER | VIEW_SIGNED,
        _ => 0,
    }
}

/// The `victory_shader::emit::SLOT_STRIDES` word of a slot that holds
/// `view`: a buffer view's stride and kind ([`view_stride`], [`view_kind`]),
/// the mark of a constant buffer view
/// (`victory_shader::emit::SLOT_CONSTANTS`), or 0. Only a marked slot is
/// read as a constant buffer by a shader that picks it by index.
/// From letstalkaboutdune/ScarlettPort be92523
fn view_stride_word(view: &View) -> u32 {
    match view {
        View::Constant(..) => victory_shader::emit::SLOT_CONSTANTS,
        _ => view_stride(view).unwrap_or(0) | view_kind(view),
    }
}

/// A buffer view's structure stride, whether it is raw, and its format;
/// `None` if `view` is not a buffer view.
fn view_elements(view: &View) -> Option<(u32, bool, u32)> {
    const BUFFER: u32 = 1;
    let (words, unordered): (&[u32; 10], bool) = match view {
        View::Shader(_, Some(d)) if d[1] == BUFFER => (d, false),
        View::Unordered(_, _, Some(d)) if d[1] == BUFFER => (d, true),
        View::Placed(unordered, resource, d) if resource[0] == BUFFER => {
            (d[..10].try_into().ok()?, *unordered)
        }
        _ => return None,
    };
    // SAFETY: buffer views' union members.
    Some(unsafe {
        if unordered {
            let d = uav_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0, d.Format.0 as u32)
        } else {
            let d = srv_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0, d.Format.0 as u32)
        }
    })
}

/// Whether a buffer view that begins `offset` bytes into its host copy begins
/// where no host view can: raw views begin on 16 bytes, others on a multiple
/// of their elements (`stride` of a structured one, which is made raw where it
/// can be, `element` of a typed one). The console's begin on any dword, and
/// the title puts parameter blocks at ring positions: a raw view of 128 bytes
/// at 8 (the colour table bakes'), structured ones of elements that are no
/// divisor of their place (the culling's 456-byte constants). Such a view gets
/// a copy of its own bytes ([`crate::shadow::exact`]). With no raw twin,
/// an untyped structured view also needs that copy to be 16-byte aligned.
/// A typed view of 12-byte elements also needs its own copy when its start
/// is a multiple of 16 but not a multiple of 12.
fn off_elements(offset: u64, stride: u32, raw: bool, element: u64, has_raw_twins: bool) -> bool {
    let needs_raw = stride > 0 && stride.is_multiple_of(4) && !has_raw_twins;
    if raw || needs_raw {
        !offset.is_multiple_of(16)
    } else if stride > 0 {
        !offset.is_multiple_of(16) && !offset.is_multiple_of(u64::from(stride))
    } else {
        element > 0 && !offset.is_multiple_of(element)
    }
}

/// Whether `view` has a raw twin when its host slot is made ([`raw_twins`]):
/// a buffer view or a constant buffer's.
fn twinned(view: &View) -> bool {
    matches!(view, View::Constant(..)) || view_elements(view).is_some()
}

/// Whether views off their copy's elements get a copy of their own bytes. On by
/// default; `VICTORY_VIEW_BYTES=0` leaves them null, as before.
fn view_bytes() -> bool {
    // From voidopcode/vilocity e5b372fc9: A/B'able with `VICTORY_AB`.
    crate::toggled!("VICTORY_VIEW_BYTES")
}

/// Whether constant buffer views off 256 bytes get a copy of their own bytes
/// (`VICTORY_CBV_EXACT=1`, with [`view_bytes`]; off: left null, as before).
/// From ScarlettPort f20a46c7f.
///
/// Off by default here: in the prologue (runs rb1-rb6, 2026-11-29) every
/// heap pass looked every constant buffer view up ([`buffer_copy`]) and the
/// exact copies were made again and again (114,297 against 517): the heap
/// pass took 86-106 ms a frame against 8.5, 6 fps against 23.
fn cbv_exact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| view_bytes() && crate::switch::on("VICTORY_CBV_EXACT"))
}

/// The copy the buffer view of `[start, start + len)` is made on: `shadow`, the one
/// its buffer has, or one of the view's own bytes ([`off_elements`]).
fn view_home(
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    start: u64,
    len: u64,
    (stride, raw, format): (u32, bool, u32),
) -> std::sync::Arc<crate::shadow::Shadow> {
    let Some(offset) = shadow.offset_in(start).map(|_| shadow.offset(start)) else {
        return shadow;
    };
    if !view_bytes() {
        return shadow;
    }
    let element = crate::resource::element(format).map_or(0, |(bytes, _)| bytes);
    // Pick the same copy when creating the descriptor and when refreshing it,
    // even if the latter lookup comes before the title creates its view heap.
    if stride > 0 {
        probe_view_limit();
    }
    let has_raw_twins = victory_shader::emit::raw_views() != 0;
    if !off_elements(offset, stride, raw, element, has_raw_twins) {
        return shadow;
    }
    crate::shadow::exact(start, len).unwrap_or(shadow)
}

/// For device-removed reports: what the slots of the title's view heap that
/// the words of user data may name hold now ([`crate::host::indirects`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn describe_slots(words: &[u32]) -> Vec<(usize, u32, String)> {
    super::with_view_heap(|host| {
        crate::host::indirects::slots(words, host.count, 6)
            .into_iter()
            .take(24)
            .map(|(word, slot)| (word, slot, host.describe_slot(slot).unwrap_or_default()))
            .collect()
    })
    .unwrap_or_default()
}

/// For `crate::book`: the bytes of up to `n` descriptors of the view heap from
/// slot `at` on (from the first twin on, where `at` lies before it and past
/// the others), as the card's heap has them: the first slot, the bytes, and
/// the slot behind the last one worth reading.
#[cfg(feature = "diagnostics")]
pub(crate) fn shown_bytes(at: u32, n: u32) -> Option<(u32, Vec<u8>, u32)> {
    super::with_view_heap(|host| {
        let own = host.count + host.dynamic;
        let end = if host.raw == 0 { own } else { host.raw + own };
        let at = if at >= own && at < host.raw { host.raw } else { at };
        let stop = if at < own { own } else { end };
        let n = n.min(stop.saturating_sub(at));
        if n == 0 || host.step != 32 {
            return None;
        }
        let mut bytes = vec![0u8; n as usize * 32];
        crate::host::read_into(host.cpu(at).ptr as *const u8, &mut bytes).then_some((at, bytes, end))
    })?
}

/// For `crate::book`: what our books say of a slot of the view heap.
#[cfg(feature = "diagnostics")]
pub(crate) fn slot_story(slot: u32) -> String {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::core::Interface;
    super::with_view_heap(|host| {
        let (index, twin) = if host.raw != 0 && slot >= host.raw { (slot - host.raw, true) } else { (slot, false) };
        let mut text = if index < host.count {
            format!("title slot {index}, made from {}", host.describe_slot(index).unwrap_or_default())
        } else {
            let taken = {
                let guard = host.next.lock().unwrap_or_else(|e| e.into_inner());
                let bit = (index - host.count) as usize;
                guard.1.get(bit / 64).map(|w| (w >> (bit % 64)) & 1 != 0)
            };
            format!("dynamic slot {} (taken {taken:?})", index - host.count)
        };
        if twin {
            let made = host.twins.get(index as usize).map(|t| t.load(Relaxed));
            text.push_str(&format!(", its raw twin (made {made:?})"));
        }
        if let Some(at) = host.written.get(slot as usize) {
            text.push_str(&format!(", written last at {:.1} s", f64::from(at.load(Relaxed)) / 1e3));
        }
        let before = BEFORE.lock().unwrap_or_else(|e| e.into_inner()).get(&index).copied();
        if let Some((was, at, (started, finished), by)) = before {
            let what = match view_at(was as u32, (was >> 32) as u32) {
                _ if was == 0 => "nothing (or the neutral texture)".into(),
                None => "a view that is gone".into(),
                Some(view) => format!("{view:?}").chars().take(160).collect::<String>(),
            };
            text.push_str(&format!(
                ", changed ({by}) at {:.3} s with submissions {started} begun and {finished} finished, showed before: {what}",
                at as f64 / 1e3
            ));
        }
        let kept = host.kept_in(index);
        match kept {
            None => text.push_str(", holds nothing"),
            Some(resource) => {
                // SAFETY: a resource the slot holds.
                let d = unsafe { resource.GetDesc() };
                let gpu = if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
                    // SAFETY: as above.
                    unsafe { resource.GetGPUVirtualAddress() }
                } else {
                    0
                };
                text.push_str(&format!(
                    ", holds {:#x}: dimension {} {}x{}x{} levels {} f{} at {gpu:#x}, {} references",
                    resource.as_raw() as usize,
                    d.Dimension.0,
                    d.Width,
                    d.Height,
                    d.DepthOrArraySize,
                    d.MipLevels,
                    d.Format.0,
                    crate::host::references(&resource)
                ));
            }
        }
        text
    })
    .unwrap_or_default()
}

/// Host heaps' GPU ranges (start, bytes, bytes per slot, sampler), for
/// device-removed reports: a shader indexing a heap past its end faults.
static GPU_RANGES: Mutex<Vec<(u64, u64, u64, bool)>> = Mutex::new(Vec::new());

/// For device-removed reports: where host GPU address `va` lies against
/// the host descriptor heaps.
pub(crate) fn near_heaps(va: u64) -> String {
    let ranges = GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    let mut text = String::new();
    for &(start, bytes, step, sampler) in ranges.iter() {
        let kind = if sampler { "sampler" } else { "view" };
        let place = if va < start {
            format!("{:#x} below", start - va)
        } else if va < start + bytes {
            format!("inside, slot {}", (va - start) / step)
        } else {
            format!("{:#x} past its end (slot {})", va - start - bytes, (va - start) / step)
        };
        text.push_str(&format!("; {kind} heap {start:#x}+{bytes:#x}: {place}"));
    }
    text
}

/// The host's limit for shader-visible view heaps on resource binding
/// tiers 1 and 2; tier 3 hardware may take more.
const PORTABLE_VIEWS: u32 = 1_000_000;

/// The size of every host view heap on a host that takes more than
/// [`PORTABLE_VIEWS`] (AMD): the title's heap (a little over 1,000,000
/// views in the retail game) plus [`DYNAMIC`] fits with room to spare, and
/// the last slot is the null slot every view index at or past it reads.
const UNCAPPED_VIEWS: u32 = 1 << 21;

/// Where the raw twins of the title's slots start in a heap that has them
/// ([`raw_twins`]): past every slot a title's heap and the dynamic ones take.
const RAW_TWINS: u32 = 1 << 21;

/// Whether view heaps keep a raw twin of every buffer view of the title's
/// slots, which shaders read that pick buffers by an index they compute
/// (`victory_shader::emit::raw_views` says why; `VICTORY_RAW_VIEWS=0`: they
/// read the title's slots themselves, as before). Needs a host that takes
/// heaps of 2^22 views.
fn raw_twins() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RAW_VIEWS").is_none_or(|v| v != "0"))
}

/// Picks, once, the null slot at the end of every host view heap and tells
/// the translator now (`set_view_heap_limit`) instead of when the title's
/// heap is made: a shader keeps the limit it was translated with, and the
/// title makes 25 pipelines (their shaders translated at once) before it
/// makes its view heap. Called before a shader is translated and before a
/// view heap is made.
///
/// Every host clamps. A host that caps view heaps at [`PORTABLE_VIEWS`]
/// (NVIDIA) hung on a view index past the heap; one that does not (AMD
/// RDNA3, RX 7900 XT) took a page fault and removed the device on entering
/// the world: a compute program read view slot 16,777,088 (0xffff80) of a
/// heap of 1,507,328, past its end. Unclamped, that index is undefined on
/// any host.
pub(crate) fn probe_view_limit() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let Some(host) = host() else { return };
        let fits = |count: u32| {
            // SAFETY: plain heap creation; the heap is released at once.
            let made: windows::core::Result<ID3D12DescriptorHeap> = unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            };
            made.is_ok()
        };
        let twins = raw_twins() && fits(2 * RAW_TWINS);
        if twins {
            victory_shader::emit::set_raw_views(RAW_TWINS);
        }
        // (The twins lie past the null slot.)
        let views = if twins {
            RAW_TWINS
        } else if fits(UNCAPPED_VIEWS) {
            UNCAPPED_VIEWS
        } else {
            PORTABLE_VIEWS
        };
        tracing::info!(
            views,
            raw_twins = twins,
            "host view heaps hold {views} views; view indices are clamped to the null slot at the end from the first shader on"
        );
        victory_shader::emit::set_view_heap_limit(views - 1);
    });
}

/// Slots past the title's in a view heap, for tables a draw needs made
/// afresh (constant buffers copied per draw). A list holds the slots it
/// took until it is reset (its submissions have run) or released.
/// 2^16 ran out in the world ("no free dynamic descriptor slots", run 11;
/// upstream PR #336 takes 2^18). On a host heap capped at 1,000,000 views
/// (NVIDIA) these come out of the title's slots, whose highest seen is
/// about 720,000: 2^17 left 868,000 of them, and ran out in the opening
/// cutscene (a frame asks for up to 16,000 tables while the frame before
/// still holds its own; a draw refused its table read slots never made
/// for it, and the card stopped within frames). 2^18 leaves 737,000; a
/// table past them is made afresh in these slots like any other.
pub(crate) const DYNAMIC: u32 = 1 << 18;

/// Whether what a dynamic slot shows is kept by the list that took the slot,
/// not by the slot. A dynamic slot is a list's from when its tables take it
/// until the list's submissions have run (`crate::list::recycle` drops the
/// list's draw state, which gives it back, then resets the host list), and a
/// list keeps what it is told to until its reset. Each slot kept its resource
/// itself instead: its lock, a reference taken and the old one retired, for
/// every slot of every table made afresh. A list sees the same few resources
/// in most of its slots; it keeps each once (`HostList::keep_once`). Only
/// while a list binds on the thread ([`keeping`]); slots held for a heap's
/// life are made under [`not_keeping`].
///
/// From ProjectLeonida/mandy 8085eab2c / 9899a9801 (after
/// ReZOnGithub/VIctory-lap 1641cb6, GPL-3.0-or-later), on there: by turns of
/// 4 s standing the frame's median -1.33 +-0.58 and -0.51 +-0.25 ms, the
/// submitting thread -0.51 +-0.28 and -0.53 +-0.15. `VICTORY_KEEP_BY_LIST=0`:
/// each slot keeps its own, as before; by turns under `VICTORY_AB` (a slot
/// keeps what it showed during a phase without it until it is made again
/// without it).
#[cfg(windows)]
fn keep_by_list() -> bool {
    crate::toggled!("VICTORY_KEEP_BY_LIST")
}

#[cfg(windows)]
thread_local! {
    /// The list that binds on this thread now ([`keeping`]); null: none.
    static KEEPER: std::cell::Cell<*const crate::host::HostList> = const { std::cell::Cell::new(std::ptr::null()) };
    /// The resources this thread had a list keep: (the list, its resets), their addresses.
    static KEPT_SEEN: std::cell::RefCell<((usize, u64), std::collections::HashSet<usize>)> =
        std::cell::RefCell::new(((0, 0), std::collections::HashSet::new()));
    static KEEP_BY_LIST_LOCAL: std::cell::Cell<(u32, u32)> = const { std::cell::Cell::new((0, 0)) };
}

/// While it lives, dynamic slots made on this thread have what they show kept
/// by its list ([`keep_by_list`]). From ProjectLeonida/mandy 9899a9801.
#[cfg(windows)]
pub(crate) struct Keeping(*const crate::host::HostList);

/// See [`Keeping`]: `list` is the one whose tables are being made, which takes
/// the dynamic slots.
#[cfg(windows)]
pub(crate) fn keeping(list: &crate::host::HostList) -> Keeping {
    Keeping(KEEPER.replace(std::ptr::from_ref(list)))
}

/// While it lives, dynamic slots made on this thread keep what they show
/// themselves, whatever list binds: for slots held longer than a list
/// (`crate::memory`'s run for the heap's life).
#[cfg(windows)]
pub(crate) fn not_keeping() -> Keeping {
    Keeping(KEEPER.replace(std::ptr::null()))
}

#[cfg(windows)]
impl Drop for Keeping {
    fn drop(&mut self) {
        KEEPER.set(self.0);
    }
}

/// Dynamic slots whose resource their list keeps ([`keep_by_list`]) since the
/// start: all, and those that were the list's first of it (added 1,024 at a
/// time per thread).
#[cfg(windows)]
pub(crate) static KEEP_BY_LIST: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

#[cfg(windows)]
fn keep_by_list_counted(first: bool) {
    KEEP_BY_LIST_LOCAL.with(|local| {
        let (mut all, mut firsts) = local.get();
        all += 1;
        firsts += u32::from(first);
        if all >= 1024 {
            use std::sync::atomic::Ordering::Relaxed;
            KEEP_BY_LIST[0].fetch_add(u64::from(all), Relaxed);
            KEEP_BY_LIST[1].fetch_add(u64::from(firsts), Relaxed);
            (all, firsts) = (0, 0);
        }
        local.set((all, firsts));
    });
}

/// [`DYNAMIC`] for a heap of `count` title slots whose null slot is `null`
/// (0: none): up to four times as many where the host heap has the room (a
/// host that takes more than [`PORTABLE_VIEWS`]; `VICTORY_DYNAMIC_SLOTS`
/// sets the most). 2^18 ran out in the title's bigger places (session
/// play-1125-0127: 27,000 to 35,000 tables a frame, up to 3,285 of them
/// refused, with 2,639 indirect draws and dispatches).
fn dynamic_slots(count: u32, null: u32) -> u32 {
    static MOST: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| {
        std::env::var("VICTORY_DYNAMIC_SLOTS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(DYNAMIC << 2)
    });
    if null == 0 {
        // (No null slot, no host limit known: as before.)
        return DYNAMIC;
    }
    if null < PORTABLE_VIEWS {
        return capped_dynamic(null);
    }
    null.saturating_sub(count).min(most).max(DYNAMIC)
}

/// [`dynamic_slots`] on a host heap capped at [`PORTABLE_VIEWS`] (NVIDIA):
/// 393,216 (`VICTORY_DYNAMIC_SLOTS` in its place, at least [`DYNAMIC`], at
/// most half the heap), leaving the title 606,783 slots. [`DYNAMIC`] ran out
/// as an area streamed in: up to 1,900 draws dropped in five seconds
/// (see-through patches on the character, missing and black ground
/// patches); with 393,216 none on the same recorded walk, and no title slot
/// past 475,711 asked for. `VICTORY_DYNAMIC_SLOTS=262144`: as before.
// From readmet3xt-lab/foxhound 16605151d (after trustno1-coder/VIctory-NVIDIA d7c2d8a7f)
fn capped_dynamic(null: u32) -> u32 {
    static ASKED: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    let asked = *ASKED.get_or_init(|| std::env::var("VICTORY_DYNAMIC_SLOTS").ok().and_then(|v| v.trim().parse().ok()));
    (asked.unwrap_or(DYNAMIC + (DYNAMIC >> 1)).clamp(DYNAMIC, (null / 2).max(DYNAMIC)) & !1).min(null)
}

/// The taken-slot words of `slots` dynamic slots, 64 to a word: all free,
/// the bits past the last slot taken (never found free).
fn taken_words(slots: usize) -> Vec<u64> {
    let mut words = vec![0u64; slots.div_ceil(64)];
    let rem = slots % 64;
    if rem != 0
        && let Some(last) = words.last_mut()
    {
        *last = !0u64 << rem;
    }
    words
}

/// The first run of `n` free (zero) bits of `words` within `[lo, hi)`:
/// the run that starts first, as a slot-by-slot scan finds it.
/// After trustno1-coder/VIctory-NVIDIA b60b3e2f7.
fn find_free_run(words: &[u64], lo: usize, hi: usize, n: usize) -> Option<usize> {
    if n == 0 || lo >= hi || hi - lo < n {
        return None;
    }
    let first_word = lo / 64;
    let last_word = (hi - 1) / 64;
    let lo_bit = lo % 64;
    let hi_bit = hi % 64;
    // Free bits just below the current word, in a run.
    let mut run = 0usize;
    for (w, &raw) in words.iter().enumerate().take(last_word + 1).skip(first_word) {
        let mut taken = raw;
        if w == first_word && lo_bit != 0 {
            taken |= (1u64 << lo_bit) - 1;
        }
        if w == last_word && hi_bit != 0 {
            taken |= !0u64 << hi_bit;
        }
        if taken == u64::MAX {
            run = 0;
            continue;
        }
        if taken == 0 {
            run += 64;
            if run >= n {
                return Some((w + 1) * 64 - run);
            }
            continue;
        }
        // The low free bits continue the run from below.
        let low = taken.trailing_zeros() as usize;
        if run + low >= n {
            return Some(w * 64 - run);
        }
        let mut free = !taken & !((1u64 << low) - 1);
        run = 0;
        while free != 0 {
            let b = free.trailing_zeros() as usize;
            let len = (free >> b).trailing_ones() as usize;
            if len >= n {
                return Some(w * 64 + b);
            }
            if b + len == 64 {
                run = len;
                break;
            }
            free &= !(((1u64 << len) - 1) << b);
        }
    }
    None
}

/// How many of the bits of `words` from `at` on are clear, up to `most`.
fn free_after(words: &[u64], at: usize, most: usize) -> usize {
    let mut n = 0;
    while n < most {
        let i = at + n;
        let Some(&word) = words.get(i / 64) else { break };
        let clear = (word >> (i % 64)).trailing_zeros() as usize;
        let clear = clear.min(64 - i % 64);
        n += clear;
        if clear < 64 - i % 64 {
            break;
        }
    }
    n.min(most)
}

/// Sets the `n` bits of `words` from `first`.
fn set_bits(words: &mut [u64], first: usize, n: usize) {
    if n == 0 {
        return;
    }
    let end = first + n;
    let first_word = first / 64;
    let last_word = (end - 1) / 64;
    let lo_mask = !0u64 << (first % 64);
    let hi_bit = end % 64;
    let hi_mask = if hi_bit == 0 { !0u64 } else { (1u64 << hi_bit) - 1 };
    if first_word == last_word {
        words[first_word] |= lo_mask & hi_mask;
    } else {
        words[first_word] |= lo_mask;
        words[first_word + 1..last_word].fill(!0u64);
        words[last_word] |= hi_mask;
    }
}

/// Clears the bits of `words` in `[start, end)`; how many were set.
fn clear_and_count_bits(words: &mut [u64], start: usize, end: usize) -> u32 {
    if start >= end {
        return 0;
    }
    let first_word = start / 64;
    let last_word = (end - 1) / 64;
    let lo_mask = !0u64 << (start % 64);
    let hi_bit = end % 64;
    let hi_mask = if hi_bit == 0 { !0u64 } else { (1u64 << hi_bit) - 1 };
    if first_word == last_word {
        let mask = lo_mask & hi_mask;
        let given = (words[first_word] & mask).count_ones();
        words[first_word] &= !mask;
        given
    } else {
        let mut given = (words[first_word] & lo_mask).count_ones();
        words[first_word] &= !lo_mask;
        for w in &mut words[first_word + 1..last_word] {
            given += w.count_ones();
            *w = 0;
        }
        given += (words[last_word] & hi_mask).count_ones();
        words[last_word] &= !hi_mask;
        given
    }
}

#[cfg(test)]
mod taken_bits_tests {
    use super::*;

    /// The slot-by-slot scan the words replace.
    fn scan(taken: &[bool], lo: usize, hi: usize, n: usize) -> Option<usize> {
        let mut run = 0;
        for at in lo..hi {
            run = if taken[at] { 0 } else { run + 1 };
            if run == n {
                return Some(at + 1 - n);
            }
        }
        None
    }

    #[test]
    fn words_find_what_the_scan_finds() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for round in 0..400 {
            let slots = 1 + (next() % 300) as usize;
            let density = next() % 100;
            let mut taken = vec![false; slots];
            let mut words = taken_words(slots);
            for (i, t) in taken.iter_mut().enumerate() {
                if next() % 100 < density {
                    *t = true;
                    set_bits(&mut words, i, 1);
                }
            }
            for _ in 0..40 {
                let lo = (next() % slots as u64) as usize;
                let hi = lo + (next() % (slots - lo + 1) as u64) as usize;
                let n = 1 + (next() % 140) as usize;
                assert_eq!(find_free_run(&words, lo, hi, n), scan(&taken, lo, hi, n), "round {round}: {lo}..{hi} n {n}");
            }
            let start = (next() % slots as u64) as usize;
            let end = start + (next() % (slots - start + 1) as u64) as usize;
            let set = taken[start..end].iter().filter(|t| **t).count() as u32;
            assert_eq!(clear_and_count_bits(&mut words, start, end), set);
            taken[start..end].fill(false);
            let first = (next() % slots as u64) as usize;
            let n = (next() % (slots - first) as u64) as usize + 1;
            set_bits(&mut words, first, n);
            taken[first..first + n].fill(true);
            for (i, &t) in taken.iter().enumerate() {
                assert_eq!(words[i / 64] >> (i % 64) & 1 != 0, t, "round {round}: slot {i}");
            }
        }
    }
}

impl HostHeap {
    pub(crate) fn new(sampler: bool, count: u32) -> Option<Self> {
        let host = host()?;
        let kind = if sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        let make = |count: u32| -> windows::core::Result<ID3D12DescriptorHeap> {
            // SAFETY: plain heap creation.
            unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            }
        };
        // A view heap ends at the null slot shaders clamp view indices to
        // (`probe_view_limit`), whatever the title's own count: the title's
        // slots, then the dynamic ones, then null up to and with that slot.
        // Sampler heaps always back the full 2,048 hardware limit and reserve
        // slot 2,047 as a permanent null point sampler so `umin(index, 2047)`
        // in `victory-shader` never reads past smaller title sampler heaps.
        const SAMPLERS: u32 = 2048;
        if !sampler {
            probe_view_limit();
        }
        let null = if sampler {
            SAMPLERS - 1
        } else {
            victory_shader::emit::view_heap_limit()
        };
        let raw = if sampler { 0 } else { victory_shader::emit::raw_views() };
        let extra = if sampler { 0 } else { dynamic_slots(count, null) };
        let (heap, count, size) = if sampler {
            let fitted = count.min(SAMPLERS - 1);
            match make(SAMPLERS) {
                Ok(heap) => (heap, fitted, SAMPLERS),
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "no host descriptor heap");
                    return None;
                }
            }
        } else if null == 0 {
            match make(count + extra) {
                Ok(heap) => (heap, count, count + extra),
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "no host descriptor heap");
                    return None;
                }
            }
        } else {
            let size = if raw == 0 { null + 1 } else { 2 * raw };
            let fitted = if count + extra <= null {
                count
            } else {
                // shortcut: descriptors past the host's limit are left out; a title that reaches
                // them needs remapping. They read the null slot instead.
                tracing::warn!(count, "host view heap capped at {size}; views past it read a null slot");
                null - extra
            };
            match make(size) {
                Ok(heap) => (heap, fitted, size),
                Err(e) => {
                    tracing::warn!(error = %e, count, size, "no host view heap");
                    return None;
                }
            }
        };
        // SAFETY: a live heap.
        let (cpu, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device.GetDescriptorHandleIncrementSize(kind),
            )
        };
        tracing::debug!(count, sampler, "host descriptor heap");
        // SAFETY: a live shader-visible heap.
        let gpu = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
        GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner()).push((
            gpu,
            u64::from(size) * u64::from(step),
            u64::from(step),
            sampler,
        ));
        let strides = (!sampler)
            .then(|| {
                // The strides, then the views' title addresses
                // (`victory_shader::emit::VIEW_ADDRESSES`).
                let bytes = u64::from(victory_shader::emit::SLOT_STRIDES_BYTES);
                let (buffer, data) = host.upload_buffer(bytes)?;
                // SAFETY: the buffer's whole mapping; a live buffer.
                let gpu = unsafe {
                    std::ptr::write_bytes(data, 0, bytes as usize);
                    buffer.GetGPUVirtualAddress()
                };
                crate::host::name(&buffer, || "element strides by view heap slot".to_owned());
                Some((buffer, gpu, data as usize))
            })
            .flatten();
        let view_mirror = view_mirror::Mirror::new(strides.is_some(), (count + extra) as usize);
        let queued = std::sync::Arc::new(Queued::new(if sampler { 0 } else { count }));
        let h = HostHeap {
            id: NEXT_HEAP_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            buffer_sweep: Mutex::default(),
            buffer_frame: std::sync::atomic::AtomicU64::new(u64::MAX),
            heap,
            cpu,
            gpu,
            step,
            count,
            dynamic: extra,
            sampler,
            raw,
            twins: (0..if raw == 0 { 0 } else { count + extra }).map(|_| std::sync::atomic::AtomicBool::new(false)).collect(),
            #[cfg(feature = "diagnostics")]
            written: (0..if sampler || !crate::book::on() { 0 } else { size })
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
            made: Made::new(count as usize),
            quick: (0..count).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
            copied: Mutex::new(Vec::new()),
            waiting: Mutex::default(),
            away: Mutex::default(),
            kept: (0..count + extra).map(|_| Mutex::new(None)).collect(),
            next: Mutex::new((0, taken_words(extra as usize))),
            free: std::sync::atomic::AtomicU32::new(extra),
            too_long: std::sync::atomic::AtomicU32::new(u32::MAX),
            strides,
            view_mirror,
            buffers: Slots::new(count as usize),
            changed: Slots::new(count as usize),
            textures: TextureShards::new(queued.clone(), if sampler { 1 } else { texture_shards() }),
            queued,
            tabled: (0..if sampler { 0 } else { count })
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
            placed: {
                let spans = std::sync::Arc::<Mutex<Spans>>::default();
                if !sampler {
                    PLACED_SPANS
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(std::sync::Arc::downgrade(&spans));
                }
                spans
            },
            spanned: Slots::new((count + extra) as usize),
        };
        // A slot never written is undefined: shaders reading one (a slot
        // the title wrote in a way we do not know, or a table entry no
        // used-resource entry names) read a wild address. Every slot starts
        // null instead.
        let started = std::time::Instant::now();
        if let Err(e) = h.fill_null(kind, size) {
            tracing::warn!(error = %e, "host descriptor heap not made null");
        }
        tracing::debug!(ms = started.elapsed().as_millis(), "host descriptor heap made null");
        Some(h)
    }

    /// Makes the first `total` slots null: one null slot in a CPU-side heap,
    /// doubled by copies to a block, the block copied over the heap.
    fn fill_null(&self, kind: D3D12_DESCRIPTOR_HEAP_TYPE, total: u32) -> windows::core::Result<()> {
        const BLOCK: u32 = 1 << 16;
        let Some(host) = host() else { return Ok(()) };
        // SAFETY: plain heap creation and copies inside live heaps.
        unsafe {
            let block: ID3D12DescriptorHeap =
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: BLOCK,
                    ..Default::default()
                })?;
            let start = block.GetCPUDescriptorHandleForHeapStart();
            let at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: start.ptr + (i * self.step) as usize,
            };
            // (The twins are null buffer views.)
            let ends = if self.raw == 0 { [total, total] } else { [self.raw.min(total), total] };
            let mut done = 0;
            for (twin, end) in ends.into_iter().enumerate() {
                if done == end {
                    continue;
                }
                if self.sampler {
                    null_sampler(start);
                } else if twin == 1 {
                    null_buffer_view(start);
                } else {
                    null_view(start);
                }
                let mut filled = 1;
                while filled < BLOCK {
                    let n = filled.min(BLOCK - filled);
                    host.device.CopyDescriptorsSimple(n, at(filled), start, kind);
                    filled += n;
                }
                while done < end {
                    let n = BLOCK.min(end - done);
                    host.device.CopyDescriptorsSimple(n, self.cpu(done), start, kind);
                    done += n;
                }
            }
        }
        Ok(())
    }

    /// A plain point sampler at slot `index`, for sampler slots without a
    /// view.
    fn null_sampler(&self, index: u32) {
        null_sampler(self.at(index));
        self.put(index);
    }
}

/// A plain point sampler at `at`.
fn null_sampler(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        ..Default::default()
    };
    // SAFETY: a slot of a sampler heap of ours.
    unsafe { host.device.CreateSampler(&desc, at) };
}

impl HostHeap {
    /// `n` consecutive free dynamic slots (view heaps only), taken until
    /// [`HostHeap::release`]: the first's index.
    pub(crate) fn dynamic(&self, n: u32) -> Option<u32> {
        self.dynamic_run(n, n).map(|(first, _)| first)
    }

    /// [`HostHeap::dynamic`] for a list's block of tables
    /// (`crate::draw::State::take_slots`): a free run of `want` slots if there
    /// is one, else one of at least `n` (as long as the slots after it are
    /// free, up to `want`): its first index and length.
    // From voidopcode/vilocity d52fdcb5f (issue 23), on our word bitmaps: a run
    // of `want` looked for first, then one of `n` stretched over what is free
    // after it, in place of vilocity's longest-run scan.
    pub(crate) fn dynamic_run(&self, n: u32, want: u32) -> Option<(u32, u32)> {
        if self.sampler || n == 0 || n > self.dynamic {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicAsked, 1);
        let mut guard = crate::lockstat::lock(crate::lockstat::L::Dynamic, &self.next);
        let (next, taken) = &mut *guard;
        let free = self.free.load(std::sync::atomic::Ordering::Relaxed);
        let too_long = self.too_long.load(std::sync::atomic::Ordering::Relaxed);
        let enough = free >= n && n < too_long;
        // A block only while that many are free and no search since slots
        // were last given back found it missing (so a block is looked for in
        // vain at most once until then); else a table's run, stretched.
        let asked = want.max(n) as usize;
        let want = if want > n && want <= free && want < too_long { want } else { n } as usize;
        let n = n as usize;
        // Search from `next` on, then from the start (extending past cursor by
        // k - 1 so contiguous runs crossing the cursor are not missed).
        let cursor = *next as usize;
        let end = self.dynamic as usize;
        // A run cannot wrap past the end.
        let search = |taken: &[u64], k: usize| {
            let second_end = cursor.saturating_add(k.saturating_sub(1)).min(end);
            find_free_run(taken, cursor, end, k).or_else(|| find_free_run(taken, 0, second_end, k))
        };
        let found = if !enough {
            None
        } else if want > n
            && let Some(first) = search(taken, want)
        {
            Some((first, want))
        } else {
            if want > n {
                // Every slot was looked at: no run is that long.
                self.too_long.fetch_min(want as u32, std::sync::atomic::Ordering::Relaxed);
            }
            search(taken, n).map(|first| (first, n + free_after(taken, first + n, (asked - n).min(end - first - n))))
        };
        let Some((first, len)) = found else {
            if enough {
                self.too_long.fetch_min(n as u32, std::sync::atomic::Ordering::Relaxed);
            }
            // From readmet3xt-lab/foxhound 16605151d: said at every power of
            // two with its count, not once.
            static REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let times = REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if times.is_power_of_two() {
                // (`pieces`: refusals with enough slots free, in pieces too
                // small for the table: vilocity d52fdcb5f.)
                static PIECES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                let in_pieces = u64::from(free as usize >= n);
                let pieces = PIECES.fetch_add(in_pieces, std::sync::atomic::Ordering::Relaxed) + in_pieces;
                tracing::warn!(n, times, pieces, free, dynamic = end, "no free dynamic descriptor slots: a table is not made");
            }
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                add(C::DynamicRefused, 1);
                add(C::DynamicNs, started.elapsed().as_nanos() as u64);
            }
            return None;
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicNs, started.elapsed().as_nanos() as u64);
        set_bits(taken, first, len);
        self.free.fetch_sub(len as u32, std::sync::atomic::Ordering::Relaxed);
        *next = ((first + len) % end) as u32;
        Some((self.count + first as u32, len as u32))
    }

    /// The title slots this heap has host slots for; fewer than the title's
    /// when the host caps its size.
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    /// The GPU address of the table of element strides by title slot (view
    /// heaps).
    pub(crate) fn strides_gpu(&self) -> Option<u64> {
        self.strides.as_ref().map(|s| s.1)
    }

    /// The table's buffer, for a list to hold.
    pub(crate) fn strides_buffer(&self) -> Option<&ID3D12Resource> {
        self.strides.as_ref().map(|s| &s.0)
    }

    /// Up to `max` title slots whose texture view is due at `frame`, each
    /// with its write number, in the order to serve them
    /// ([`TextureQueue::due`]), and the queue's counts
    /// ([`TextureQueue::census`]).
    pub(crate) fn texture_slots_due(&self, frame: u64, max: usize) -> (Vec<(u32, u64)>, [u64; 5]) {
        let (due, census) = self.textures.all_due_and_census(frame, max != 0);
        (TextureQueue::in_order(due, frame, max), census)
    }

    /// Those of the title slots `indices` whose texture view waits in the
    /// queue, due now or later, each with its write number: for the pass
    /// ahead of a bake, which serves the bake's own sources first
    /// (`crate::draw` `bake_sources_on`).
    pub(crate) fn texture_slots_waiting_of(&self, indices: &[u32]) -> Vec<(u32, u64)> {
        indices.iter().filter_map(|&index| self.textures.of(index).slots.get(&index).map(|w| (index, w.write))).collect()
    }

    /// A number that changes when a slot is written or made due anew, and
    /// whether memory was noted since a pass last took the notes.
    pub(crate) fn texture_news(&self) -> (u64, bool) {
        let writes = self.textures.writes();
        let noted = |ranges: &Mutex<Vec<(u64, u64)>>| !ranges.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
        (writes, noted(&REMAPPED) || noted(&PAGE_WRITTEN))
    }

    /// Every title slot of the queue that is due at `frame`, and whether
    /// it was uploaded before (in part, or whole and waiting for another
    /// look): for the card accounting line
    /// (`crate::resource::card_accounting`).
    pub(crate) fn texture_slots_all_due(&self, frame: u64) -> Vec<(u32, bool)> {
        let mut due: Vec<(u32, bool)> = Vec::new();
        self.textures.each(|textures| {
            due.extend(textures.due_entries(frame).map(|(index, w)| (index, w.mapped > 0 || w.checked.2 != 0)));
        });
        // (In slot order, as the walk had them.)
        due.sort_unstable_by_key(|d| d.0);
        due
    }

    /// The texture view of title slot `index` (as handed out with `write`)
    /// was brought up to date: due again from frame `again` (uploaded with
    /// that many bytes of its memory there, not all), or not until the
    /// slot is written again.
    pub(crate) fn texture_slot_since(&self, index: u32) -> Option<(u64, bool, u64)> {
        self.textures.of(index).since(index)
    }

    /// The texture view of title slot `index` (as handed out with `write`)
    /// was brought up to date: see [`HostHeap::texture_slot_done`].
    pub(crate) fn texture_slot_done(&self, index: u32, write: u64, again: Option<(u64, u64)>) {
        let mut textures = self.textures.of(index);
        match again {
            Some((frame, mapped)) => textures.partly(index, write, frame, mapped),
            None => textures.done(index, write),
        }
    }

    /// Title slot `index` was uploaded whole: see [`TextureQueue::recheck`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn texture_slot_recheck(
        &self,
        index: u32,
        write: u64,
        due: u64,
        at: (u64, u64),
        print: u64,
        looks: u8,
        uploaded: u64,
    ) {
        let mut textures = self.textures.of(index);
        textures.recheck(index, write, due, at, print, looks, uploaded);
    }

    /// What made title slot `index` due ([`Waiting::why`]; 0 if it is not
    /// in the queue).
    pub(crate) fn texture_slot_why(&self, index: u32) -> u8 {
        self.textures.of(index).slots.get(&index).map_or(0, |w| w.why)
    }

    /// See [`TextureQueue::checked`].
    pub(crate) fn texture_slot_checked(&self, index: u32) -> Option<(u64, u64, u64, u8, u64)> {
        self.textures.of(index).checked(index)
    }

    /// Nothing to upload at title slot `index` now (its memory is not
    /// mapped, or no more of it than before): looked at again after 1, 2,
    /// 4, ... frames, at most `most`.
    pub(crate) fn texture_slot_later(&self, index: u32, write: u64, frame: u64, most: u64) {
        let mut textures = self.textures.of(index);
        textures.later(index, write, frame, most);
    }

    /// See [`TextureQueue::hold`].
    pub(crate) fn texture_slot_held(&self, index: u32, write: u64, due: u64) {
        self.textures.of(index).hold(index, write, due);
    }

    /// Slot `index`, held back for lack of room on the card, shows the
    /// neutral grey ([`neutral_for`], no card memory) while it views no host
    /// texture, instead of nothing, which reads as black; a slot that still
    /// shows an earlier copy keeps it. From voidopcode/vilocity b81a5dcd +
    /// 7aceabdb (GPL-3.0-or-later, as this; black faces and black streaks
    /// with the card full at 1440p there). Only reached when the card has
    /// no room for new textures, which it never lacks here in the prologue
    /// (`VICTORY_CARD_ROOM_FOR_TARGETS_FOLLOW`). `VICTORY_HELD_GREY=1` (off by
    /// default on Series S): forced full (`VICTORY_TEXTURE_ROOM_PERCENT=70`, runs
    /// mem4 with, mem5 without, 180 s) 227,731 slots given the grey, no grey
    /// blotch and no black face on either contact sheet, cell 28.8 fps
    /// against 29.5: no gain seen, so left off.
    ///
    /// On the Series X profile it is on unless `VICTORY_HELD_GREY=0`: there
    /// the title renders at 2560x1440 for its 4K output and its render
    /// targets take 4.7 GB of the card (1.9 GB on Series S), so the card
    /// passes the room line about ten seconds into the world (run x1: 13.5
    /// GB in use of 14.4, 88,781 textures waiting) and the main character's
    /// face and neck, whose textures come in close up after that, were drawn
    /// pitch black (user screenshot 9), as were walls with blocky patches;
    /// vilocity's black faces at 1440p, here. Not checkerboard: the X run's
    /// indirect-light resolve is the plain one (`Resolve { cb: false }`).
    pub(crate) fn texture_slot_grey(&self, index: u32, handle: u64) {
        if !held_grey() || self.kept_in(index).is_some() {
            return;
        }
        let Some(view) = crate::descriptor::view(handle) else { return };
        if let Some(grey) = neutral_for(&view, self.at(index)) {
            let n = HELD_GREY.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n == 1 || n.is_multiple_of(50_000) {
                tracing::info!(so_far = n, slot = index, "a texture slot held back for want of room on the card shows grey, not black (VICTORY_HELD_GREY; on by default on Series X, =0 off)");
            }
            self.keep(index, Some(grey));
        }
    }

    /// See [`TextureQueue::room`].
    pub(crate) fn texture_slots_room(&self, frame: u64) -> usize {
        let mut back = 0;
        self.textures.each(|textures| back += textures.room(frame));
        back
    }

    /// Bytes of title slot `index`'s memory that were mapped when it was
    /// last uploaded in part (0: not uploaded, or whole).
    pub(crate) fn texture_slot_mapped(&self, index: u32) -> u64 {
        self.textures.of(index).mapped(index)
    }

    /// Takes the ranges of title memory the runtime mapped, unmapped or
    /// wrote since the last call ([`remapped`]) and makes the slots whose
    /// placed texture lies there due from the next frame (by when a write
    /// under way has landed): memory that arrived is uploaded, memory that
    /// went makes the slot null ([`HostHeap::texture_slot_gone`]), and a
    /// texture streamed into the place of another of the same description
    /// is uploaded although no descriptor says so. Slots tables read are
    /// left to their draws. Returns how many slots it made due.
    /// shortcut: the ranges are kept in one place for all heaps; the heap
    /// whose pass runs first takes them (a title has one view heap).
    pub(crate) fn texture_slots_remapped(&self, frame: u64) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        self.texture_slots_page_written(frame);
        let mut ranges = std::mem::take(&mut *REMAPPED.lock().unwrap_or_else(|e| e.into_inner()));
        if ranges.is_empty() {
            return 0;
        }
        join(&mut ranges);
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            ranges.iter().flat_map(|&(start, end)| placed.slots_in(start, end)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        self.textures.for_slots(slots.iter().copied(), |textures, slot| textures.changed(slot, frame, frame + 1, 1));
        STALE[3].fetch_add(slots.len() as u64, Relaxed);
        slots.len()
    }

    /// Makes the slots of the textures filled with less than was mapped
    /// ([`read_short`]) due from the next frame on. Returns how many.
    pub(crate) fn texture_slots_short(&self, frame: u64) -> usize {
        if self.sampler {
            return 0;
        }
        let starts = std::mem::take(&mut SHORT.lock().unwrap_or_else(|e| e.into_inner()).0);
        if starts.is_empty() {
            return 0;
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        self.textures.for_slots(slots.iter().copied(), |textures, slot| textures.changed(slot, frame, frame + 1, 2));
        slots.len()
    }

    /// Takes the ranges of title memory written behind the guards' back
    /// since the last call ([`page_written`]) and finds the slots whose
    /// placed texture holds bytes of them ([`Spans::slots_holding`]). A
    /// slot whose texture was uploaded before the write shows the bytes
    /// from before: with `VICTORY_PAGE_WRITES` (`crate::watch::page_writes`,
    /// bit 2) it is due again [`PAGE_WRITE_AFTER`] frames on, as memory
    /// mapped under it would make it ([`HostHeap::texture_slots_remapped`]);
    /// its host copy exists, so the upload needs no room on the card. A
    /// slot still waiting for its first upload is left as it is: that
    /// upload takes the bytes that are there by then. Slots tables read
    /// are left to their draws. Counted either way; returns how many slots
    /// it made due.
    fn texture_slots_page_written(&self, frame: u64) -> usize {
        let ranges = std::mem::take(&mut *PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner()));
        if ranges.is_empty() {
            return 0;
        }
        self.slots_written_under(&ranges, frame, crate::watch::page_writes() & 2 != 0)[2]
    }

    /// [`HostHeap::texture_slots_page_written`] for `ranges` (start, end):
    /// the slots that held bytes of them, those of them uploaded before,
    /// and those made due (the latter, if `due`).
    fn slots_written_under(&self, ranges: &[(u64, u64)], frame: u64, due: bool) -> [usize; 3] {
        use std::sync::atomic::Ordering::Relaxed;
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            ranges.iter().flat_map(|&(start, end)| placed.slots_holding(start, end)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let held = slots.len();
        // Uploaded before: out of the queue, or in it after an upload (in
        // part, or whole and being looked at again). (Looked at and made due
        // under one lock: the queue's, or the slot's shard's.)
        let mut uploaded = 0;
        self.textures.for_slots(slots.iter().copied(), |textures, slot| {
            if textures.slots.get(&slot).is_none_or(|w| w.mapped > 0 || w.checked.2 != 0) {
                uploaded += 1;
                if due {
                    textures.changed(slot, frame, frame + PAGE_WRITE_AFTER, 3);
                }
            }
        });
        PAGE_WRITES[2].fetch_add(held as u64, Relaxed);
        PAGE_WRITES[3].fetch_add(uploaded as u64, Relaxed);
        if !due {
            return [held, uploaded, 0];
        }
        [held, uploaded, uploaded]
    }

    /// Whether host slot `index` is made from the very record the title
    /// has at `handle` now. Its host texture then exists (a slot keeps what
    /// it views), so bringing that texture up to date takes no memory of
    /// the card.
    pub(crate) fn texture_slot_made_from(&self, index: u32, handle: u64) -> bool {
        if index >= self.count {
            return false;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        if tag != VIEW_TAG {
            return false;
        }
        // And the slot holds a host resource: a slot is also noted as made
        // from a view the host could not make (`make` gave nothing, the
        // slot is null and keeps nothing). The host copy of such a
        // texture is held by no slot, may have been let go, and would be
        // made anew here, with the card full.
        if key == 0 || self.made.get(index) != Some(key) {
            return false;
        }
        let _made = self.made.lock(index);
        self.made.get(index) == Some(key) && self.kept_in(index).is_some()
    }

    /// Levels on demand (`crate::tiles`): makes again the host slots of the
    /// placed textures whose first level with memory changed since the
    /// last call ([`levels_changed`]), each from the view it was made
    /// from, so that it shows the texture from that level ([`make`]). Only
    /// slots that are made; a slot draws read through a table is made by
    /// its draw. Returns how many it made.
    /// shortcut: the starts are kept in one place for all heaps; the heap
    /// whose pass runs first takes them (a title has one view heap).
    /// Levels on demand (`crate::tiles`): the card has room, so the slots
    /// of up to [`Self::WAITING_A_PASS`] placed textures whose upload left
    /// a held level without tiles at least a second ago
    /// ([`levels_waiting`]) are due again from the next frame, as memory
    /// mapped under them would make them
    /// ([`HostHeap::texture_slots_remapped`]): the upload then gives the
    /// level its tiles. To be called only while the card has room: without
    /// it the upload would give nothing again. Slots tables read are left
    /// to their draws (`texture.rs` `upload` asks again for those). Returns
    /// how many slots it made due.
    /// shortcut: kept in one place for all heaps, as the starts below.
    pub(crate) fn texture_slots_waiting(&self, frame: u64) -> usize {
        if self.sampler {
            return 0;
        }
        let starts: Vec<u64> = {
            let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
            if waiting.is_empty() {
                return 0;
            }
            let starts: Vec<u64> = waiting
                .iter()
                .filter(|&(_, &since)| crate::host::long_ago(since, 1000, 2))
                .map(|(&start, _)| start)
                .take(Self::WAITING_A_PASS)
                .collect();
            for start in &starts {
                waiting.remove(start);
            }
            starts
        };
        if starts.is_empty() {
            return 0;
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        self.textures.for_slots(slots.iter().copied(), |textures, slot| textures.changed(slot, frame, frame + 1, 4));
        crate::tiles::STATS[10].fetch_add(slots.len() as u64, std::sync::atomic::Ordering::Relaxed);
        slots.len()
    }

    /// Textures a pass asks again for their levels
    /// ([`HostHeap::texture_slots_waiting`]): the first ones given tiles
    /// may take the room the others were asked for, and an upload that
    /// gives nothing is a whole texture staged and copied for nothing.
    const WAITING_A_PASS: usize = 128;

    pub(crate) fn texture_views_remade(&self) -> usize {
        if self.sampler {
            return 0;
        }
        {
            let mut after = RESHOWN_AFTER.lock().unwrap_or_else(|e| e.into_inner());
            if !after.is_empty() {
                let finished = crate::host::submissions().1;
                let mut now = RESHOWN.lock().unwrap_or_else(|e| e.into_inner());
                after.retain(|&(at, start)| {
                    if at <= finished {
                        now.push(start);
                    }
                    at > finished
                });
            }
        }
        let starts = std::mem::take(&mut *RESHOWN.lock().unwrap_or_else(|e| e.into_inner()));
        if starts.is_empty() {
            return 0;
        }
        let slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        let mut remade = 0;
        for slot in slots {
            let _made = self.made.lock(slot);
            let Some(key) = self.made.get(slot).filter(|&key| key != 0) else {
                continue;
            };
            let Some(view) = view_at(key as u32, (key >> 32) as u32) else {
                continue;
            };
            if let Some(kept) = sampler_views::or_make(&view, self.sampler, self.at(slot), || make(&view, self.at(slot))) {
                self.put(slot);
                self.keep(slot, kept);
                remade += 1;
            }
        }
        remade
    }

    /// The memory of the texture title slot `index` views is not mapped
    /// (any more): a host slot made from it becomes null again, so that
    /// the host copy can be let go (`crate::resource::let_go_idle`; a slot
    /// keeps what it views). True if the slot was made.
    ///
    /// Not at the first look: a title that moves a texture in its streaming
    /// memory unmaps it before it maps it again, and what was shown went
    /// black for the pictures in between (session play-1125-0127: faces,
    /// books, posters and sleeves for 0.3 to 2 s). Only when it is still
    /// away `AWAY_MS` after it was first found away
    /// (`VICTORY_TEXTURE_AWAY_MS`; 0: at once, as before).
    pub(crate) fn texture_slot_gone(&self, index: u32) -> bool {
        const AWAY_MS: u64 = 3000;
        static WAIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let wait = *WAIT.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_AWAY_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(AWAY_MS)
        });
        let _made = self.made.lock(index);
        let Some(key) = self.made.get(index).filter(|&key| key != 0) else {
            return false;
        };
        // Kept as the same texture moved elsewhere, or another of its shape
        // ([`HostHeap::keep_safely`]): the old place goes away as a rule,
        // and the copy holds what it held still.
        // From ReTerryDavis/ReVIctory 9aa32fe40.
        if self.safely_kept(index, key) {
            return false;
        }
        let now = crate::host::now_ms();
        {
            let mut away = self.away.lock().unwrap_or_else(|e| e.into_inner());
            match away.get(&index) {
                Some(&(was, since)) if was == key && now.saturating_sub(since) < wait => return false,
                Some(&(was, _)) if was == key => {
                    away.remove(&index);
                }
                _ if wait == 0 => {}
                _ => {
                    away.insert(index, (key, now));
                    return false;
                }
            }
        }
        self.unmake(index);
        STALE[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        true
    }

    /// Whether host slot `index` shows the placed texture the title's record
    /// at `handle` views, by an earlier view of it.
    pub(crate) fn texture_slot_shows_other(&self, index: u32, handle: u64) -> bool {
        let key = record_key(handle);
        let Some(shown) = self.made.get(index) else {
            return false;
        };
        if key == 0 || shown == 0 || shown == key {
            return false;
        }
        let view = |key: u64| view_at(key as u32, (key >> 32) as u32);
        matches!((view(shown), view(key)), (Some(a), Some(b)) if same_placed_texture(&a, &b))
    }

    /// Slot `index` is made from the record at `handle` (what it is now)
    /// when `list`, which holds the upload of what that view shows, has run:
    /// until then it shows what it showed. (Made at once, the frames on the
    /// card read the new view before its levels were filled.)
    /// `key`: the record the upload was made for ([`view_and_key`]).
    pub(crate) fn texture_slot_flip(&self, list: &crate::host::HostList, index: u32, handle: u64, key: u64) {
        self.flip(list, index, handle, key_for_flip(handle, key), None);
    }

    /// The same of a slot that shows nothing of the texture the record at
    /// `handle` views, or something else: until then it shows the neutral
    /// texture ([`show_after`]).
    pub(crate) fn texture_slot_show_after(&self, list: &crate::host::HostList, index: u32, handle: u64, key: u64) {
        let key = key_for_flip(handle, key);
        if self.show_later(index, handle, key) {
            self.flip(list, index, handle, key, Some(crate::frame::current()));
        }
    }

    /// What slot `index` shows until the texture of record `key` is shown.
    /// False: it shows it, there is none, or the title has written another
    /// record to `handle` since `key` was read (From Vice-Tay 4d6a744).
    fn show_later(&self, index: u32, handle: u64, key: u64) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let view = view_at(key as u32, (key >> 32) as u32);
        let (true, Some(view)) = (key != 0, view) else {
            return false;
        };
        let stale = {
            let _made = self.made.lock(index);
            let Some(shown) = self.made.get(index) else {
                return false;
            };
            if shown == key || (flip_key() && record_key(handle) != key) {
                return false;
            }
            // (As `mirror`.)
            let stale = self.note_buffer(index, Some(&view), true);
            let old = view_at(shown as u32, (shown >> 32) as u32);
            let other = old.as_ref().map(|old| kin(old, &view));
            // (Moved without room, or another of its shape: while its copy
            // stays as it is, [`HostHeap::keep_safely`].)
            let kept = other.is_some_and(|kin| {
                kin == Kin::Same
                    || (crate::resource::room_lately()
                        && kin.kept(keep_shown())
                        && old.as_ref().is_some_and(|old| va_reuse::stands_in(kin, old, &view)))
            })
                || match (old.as_ref(), other) {
                    (Some(old), Some(kin)) if shown != 0 => self.keep_safely(index, kin, (shown, old), (key, &view), handle),
                    _ => false,
                };
            if shown != 0 && !kept {
                STANDIN_SHOWN[standin_shown_class(other)].fetch_add(1, Relaxed);
            }
            if shown == 0 || !kept {
                #[cfg(feature = "diagnostics")]
                note_before(index, shown, "neutral");
                self.quick_is(index, 0);
                self.made.set(index, 0);
                let kept = neutral_for(&view, self.at(index));
                self.put(index);
                self.clear_twin(index);
                LATE[3].fetch_add(u64::from(kept.is_some()), Relaxed);
                self.keep(index, kept);
            } else if matches!(other, Some(Kin::Moved | Kin::Other)) {
                // It goes on showing another texture: until a flip, which
                // may never come ([`HOLDING`]).
                self.hold(index, handle, key);
            }
            stale
        };
        self.unmake_stale(index, stale);
        true
    }

    /// [`HostHeap::texture_slot_show_after`] of a texture whose upload `job`
    /// makes: shown when that has run.
    pub(crate) fn texture_slot_show_ahead(&self, job: &crate::texture::ahead::Job, index: u32, handle: u64, key: u64) {
        let key = key_for_flip(handle, key);
        if !self.show_later(index, handle, key) {
            return;
        }
        let heap = std::ptr::from_ref(self) as usize;
        let late = Some(crate::frame::current());
        let asked = crate::host::now_ms();
        job.then(move |ran| {
            let flip = Flip { after: 0, heap, index, handle, key, late, asked, ran };
            FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(flip);
        });
    }

    /// [`HostHeap::mirror`] of a slot whose table a draw read: a texture made
    /// a moment ago is shown after the draw's list ([`show_after`]; the draw
    /// reads the table's dynamic slots).
    pub(crate) fn mirror_after(&self, list: &crate::host::HostList, index: u32, handle: u64) {
        if show_after()
            && index < self.count
            && !self.texture_slot_made_from(index, handle)
            && let (Some(view), key) = view_and_key(handle)
            && let Some(View::Shader(resource, _)) = placed_texture(&view).or(Some(view))
            && crate::resource::buffer_bytes(resource as crate::object::This).is_none()
            && crate::resource::host_resource(resource as crate::object::This).is_some_and(crate::pool::fresh)
            && !crate::texture::ahead::there(resource as crate::object::This)
        {
            return self.texture_slot_show_after(list, index, handle, key);
        }
        self.mirror(index, handle, true);
    }

    fn flip(&self, list: &crate::host::HostList, index: u32, handle: u64, key: u64, late: Option<u64>) {
        let heap = std::ptr::from_ref(self) as usize;
        let asked = crate::host::now_ms();
        list.defer_host(move || {
            let after = crate::host::submissions().0;
            let flip = Flip { after, heap, index, handle, key, late, asked, ran: true };
            FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(flip);
        });
    }

    /// Makes the slots whose new view's upload has run
    /// ([`HostHeap::texture_slot_flip`]); returns how many.
    pub(crate) fn texture_slots_flip(&self) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        self.sweep_kept();
        self.check_kept();
        let finished = crate::host::submissions().1;
        let ready: Vec<Flip> = {
            let mut flips = FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            if flips.is_empty() {
                return 0;
            }
            let own = std::ptr::from_ref(self) as usize;
            let (ready, wait): (Vec<Flip>, Vec<Flip>) =
                flips.drain(..).partition(|f| f.after <= finished && f.heap == own);
            *flips = wait;
            ready
        };
        {
            let mut pending = NEW_PENDING.lock().unwrap_or_else(|e| e.into_inner());
            if !pending.is_empty() {
                for f in &ready {
                    pending.remove(&(f.heap, f.index, f.key));
                }
            }
        }
        // Uploads that did not run: their slots (still the record they were
        // asked with) are due again, as written now, and go on showing what
        // they showed meanwhile (the neutral texture). Made, they showed the
        // empty host texture, and the pass, told nothing, never came back.
        let (missed, ready): (Vec<Flip>, Vec<Flip>) = ready.into_iter().partition(|f| !f.ran);
        if !missed.is_empty() {
            let frame = crate::frame::current();
            let slots = missed.iter().filter(|f| f.key != 0 && record_key(f.handle) == f.key).map(|f| f.index);
            self.textures.for_slots(slots, |textures, slot| textures.changed(slot, frame, frame, 5));
        }
        let mut flipped = 0;
        for f in ready {
            let _made = self.made.lock(f.index);
            let Some(shown) = self.made.get(f.index) else {
                continue;
            };
            if shown == f.key {
                continue;
            }
            // Written again since, or made null: that write is in the queue.
            // (A slot shown late is null until now.)
            let view = view_at(f.key as u32, (f.key >> 32) as u32);
            let there = shown != 0 || f.late.is_some();
            let (true, true, Some(view)) = (f.key != 0 && record_key(f.handle) == f.key, there, view) else {
                FLIPPED[1].fetch_add(1, Relaxed);
                LATE[4].fetch_add(u64::from(f.late.is_some()), Relaxed);
                holding_lost(f.heap, f.index, f.key, "its record was written again or went");
                continue;
            };
            // Its memory went meanwhile: the texture pass finds that.
            if f.late.is_some()
                && let View::Placed(_, resource, desc) = &view
            {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let len = crate::resource::placed_bytes(resource).unwrap_or(1);
                if !crate::texture::any_mapped(address as usize, len as usize) {
                    LATE[4].fetch_add(1, Relaxed);
                    holding_lost(f.heap, f.index, f.key, "its memory was unmapped by the swap");
                    continue;
                }
            }
            let made = sampler_views::or_make(&view, self.sampler, self.at(f.index), || make(&view, self.at(f.index)));
            if made.is_none() {
                SWEPT[3].fetch_add(1, Relaxed);
                holding_lost(f.heap, f.index, f.key, "the host could not make its view at the swap");
            }
            if let Some(kept) = made {
                #[cfg(feature = "diagnostics")]
                note_before(f.index, shown, if f.late.is_some() { "shown after its upload" } else { "flip" });
                self.put(f.index);
                #[cfg(feature = "diagnostics")]
                let was = shown;
                self.quick_is(f.index, 0);
                self.made.set(f.index, f.key);
                self.keep(f.index, kept);
                // From ReTerryDavis/ReVIctory 3e5cb1d44: made from its record
                // and staying so, as `mirror` tells a slot made at once
                // ([`quick_mirror`]): later asks skip the slot's lock.
                self.quick_is(f.index, f.key);
                #[cfg(feature = "diagnostics")]
                if f.late.is_some() && was != 0 {
                    same_bytes(was, f.key);
                }
                crate::texlate::note(
                    if f.late.is_some() { crate::texlate::Kind::New } else { crate::texlate::Kind::Sharper },
                    f.asked,
                );
                if let Some(since) = f.late {
                    let frames = crate::frame::current().saturating_sub(since);
                    let n = LATE[0].fetch_add(1, Relaxed) + 1;
                    let all = LATE[1].fetch_add(frames, Relaxed) + frames;
                    let most = LATE[2].fetch_max(frames, Relaxed).max(frames);
                    if n == 1 || n.is_multiple_of(5000) {
                        tracing::info!(
                            "slots shown after their texture's upload (VICTORY_SHOW_AFTER=1), since the start: {n}, {:.2} frames after they were asked for, the longest {most}; the neutral texture meanwhile in {}; {} not shown any more by then; {}",
                            all as f64 / n as f64,
                            LATE[3].load(Relaxed),
                            LATE[4].load(Relaxed),
                            safe_keep_text()
                        );
                    }
                } else {
                    flipped += 1;
                }
            }
        }
        FLIPPED[0].fetch_add(flipped as u64, Relaxed);
        flipped
    }

    /// Slot `index` goes on showing another texture than the one the
    /// record at `handle` (key `key`) views, until that one is made
    /// ([`HOLDING`]). Kept from the first time it was so.
    fn hold(&self, index: u32, handle: u64, key: u64) {
        let heap = std::ptr::from_ref(self) as usize;
        let since = crate::frame::current();
        with_holding(|kept| kept.hold(heap, index, handle, key, since, kept_sweep().0));
    }

    /// The host resource slot `index` views now (null: none).
    fn shown_copy(&self, index: u32) -> *mut std::ffi::c_void {
        self.kept.get(index as usize).map_or(std::ptr::null_mut(), |slot| {
            slot.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(std::ptr::null_mut(), windows::core::Interface::as_raw)
        })
    }

    /// The copy slot `index` shows of the texture `old` views, to watch:
    /// `Ok(Some)` its texture's copy with what it holds, `Ok(None)` an older
    /// copy (nothing fills it any more), `Err` if the slot shows nothing or
    /// the copy's fills are not told by a digest (levels on demand).
    #[allow(clippy::type_complexity)]
    fn watched_copy(
        &self,
        index: u32,
        old: &View,
    ) -> Result<Option<(std::sync::Arc<crate::resource::Holds>, Option<(u32, crate::texture::Digest, u32)>)>, ()> {
        let shows = self.shown_copy(index);
        if shows.is_null() {
            return Err(());
        }
        let current = texture_of(old)
            .and_then(crate::resource::made_copy)
            .filter(|c| windows::core::Interface::as_raw(&c.texture) == shows);
        match current {
            Some(c) => {
                let held = *c.holds.lock().unwrap_or_else(|e| e.into_inner());
                if held.is_none() {
                    return Err(());
                }
                Ok(Some((c.holds.clone(), held)))
            }
            None => Ok(None),
        }
    }

    /// Whether slot `index`, showing the view of record `shown` (`old`) and
    /// written with that of `new` (`view`) of kin `kin`, goes on showing the
    /// old one by [`keep_moved`] (moved, asked only without room) or
    /// [`keep_other`]; if so it is watched from now on ([`SafeKeep`]). Asked
    /// again by each draw that reads the slot while it waits: answered from
    /// the watch then (a refusal stands [`REFUSED_MS`]).
    // From ReTerryDavis/ReVIctory 9aa32fe40 and 9e9020fa9, adapted.
    fn keep_safely(&self, index: u32, kin: Kin, (shown, old): (u64, &View), (new, view): (u64, &View), handle: u64) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let other = match kin {
            Kin::Moved if keep_moved() => false,
            Kin::Other if keep_other() => true,
            _ => return false,
        };
        if self.sampler || !is_texture_view(old) {
            return false;
        }
        let own = std::ptr::from_ref(self) as usize;
        let now = crate::host::now_ms();
        {
            let kept = SAFE_KEPT.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(k) = kept.get(&(own, index)).filter(|k| k.shown == shown && k.new == new)
                && (k.kept || now.saturating_sub(k.at) < REFUSED_MS)
            {
                return k.holds_now(now);
            }
        }
        let refuse = |why: usize| {
            SAFE_COUNTS[why].fetch_add(1, Relaxed);
            let entry = SafeKeep { shown, new, handle, copy: None, kept: false, at: now, until: None };
            SAFE_KEPT.lock().unwrap_or_else(|e| e.into_inner()).insert((own, index), entry);
            false
        };
        let (copy, until) = if other {
            match (view_shape(old), view_shape(view)) {
                (Some(a), Some(b)) if a == b => {}
                _ => return refuse(4),
            }
            let Ok(copy) = self.watched_copy(index, old) else {
                return refuse(4);
            };
            (copy, Some(now + keep_other_ms()))
        } else {
            // The same texture: only if the slot shows its texture's copy,
            // and that holds what the new place holds.
            let (Some(texture), View::Placed(false, _, to)) = (texture_of(old), view) else {
                return refuse(2);
            };
            let Ok(Some(copy)) = self.watched_copy(index, old) else {
                return refuse(2);
            };
            match crate::texture::holds_at(texture, placed_address(to)) {
                Some(true) => {}
                Some(false) => return refuse(1),
                None => return refuse(2),
            }
            (Some(copy), None)
        };
        SAFE_COUNTS[if other { 3 } else { 0 }].fetch_add(1, Relaxed);
        let entry = SafeKeep { shown, new, handle, copy, kept: true, at: now, until };
        SAFE_KEPT.lock().unwrap_or_else(|e| e.into_inner()).insert((own, index), entry);
        true
    }

    /// Whether slot `index`, made from the record `shown`, is kept by
    /// [`HostHeap::keep_safely`] now.
    fn safely_kept(&self, index: u32, shown: u64) -> bool {
        let own = std::ptr::from_ref(self) as usize;
        let now = crate::host::now_ms();
        let kept = SAFE_KEPT.lock().unwrap_or_else(|e| e.into_inner());
        kept.get(&(own, index)).is_some_and(|k| k.shown == shown && k.holds_now(now))
    }

    /// The slots of this heap watched by [`HostHeap::keep_safely`]: those
    /// that show something else by now are forgotten, refusals whose time
    /// is up too, and kept ones that are not kept any more (their copy holds
    /// other bytes, their time is up, the switch is off) show the stand-in
    /// until their new one is made. At every texture pass.
    fn check_kept(&self) {
        let own = std::ptr::from_ref(self) as usize;
        let now = crate::host::now_ms();
        let changed: Vec<(u32, u64, u64)> = {
            let mut kept = SAFE_KEPT.lock().unwrap_or_else(|e| e.into_inner());
            if kept.is_empty() {
                return;
            }
            let mut changed = Vec::new();
            kept.retain(|&(heap, index), k| {
                if heap != own {
                    return true;
                }
                if self.made.get(index) != Some(k.shown) {
                    return false;
                }
                if !k.kept {
                    return now.saturating_sub(k.at) < REFUSED_MS;
                }
                if k.holds_now(now) {
                    return true;
                }
                changed.push((index, k.handle, k.shown));
                false
            });
            changed
        };
        // (The slots' locks are not taken under the watch's.)
        for (index, handle, shown) in changed {
            if self.standin_until_made(index, handle, shown) {
                SAFE_COUNTS[5].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }

    /// Slot `index`, made from the record `shown`, shows the stand-in for the
    /// title's record at `handle` until that is made. False if the slot shows
    /// something else by now, or the record is not a texture's.
    fn standin_until_made(&self, index: u32, handle: u64, shown: u64) -> bool {
        let key = record_key(handle);
        let Some(view) = (key != 0).then(|| view_at(key as u32, (key >> 32) as u32)).flatten() else {
            return false;
        };
        if !is_texture_view(&view) {
            return false;
        }
        let stale = {
            let _made = self.made.lock(index);
            if self.made.get(index) != Some(shown) || shown == key {
                return false;
            }
            let stale = self.note_buffer(index, Some(&view), true);
            #[cfg(feature = "diagnostics")]
            note_before(index, shown, "neutral, kept copy changed");
            self.quick_is(index, 0);
            self.made.set(index, 0);
            let kept = neutral_for(&view, self.at(index));
            self.put(index);
            self.clear_twin(index);
            self.keep(index, kept);
            stale
        };
        self.unmake_stale(index, stale);
        true
    }

    /// The slots of this heap kept showing another texture ([`HOLDING`])
    /// whose time has come: one whose swap came, or that was written again,
    /// is let go; one still kept [`kept_sweep`] frames after it was so, with
    /// the title's record as it was, is a lost swap. It is made from its new
    /// view if that texture has its host copy (the neutral texture if the
    /// host cannot make the view); without one it is left as it is and
    /// looked at again as many frames later. Either way its texture is due
    /// again, so that the texture pass uploads what it holds. Once a frame,
    /// on the thread whose texture pass runs first in it (or an upload
    /// thread's [`flip_now`]); its time is on the statistics line.
    fn sweep_kept(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
        let frame = crate::frame::current();
        if LAST.swap(frame, Relaxed) == frame {
            return;
        }
        let began = std::time::Instant::now();
        let heap = std::ptr::from_ref(self) as usize;
        let (frames, remake) = kept_sweep();
        // (Taken out under the map's lock, looked at under each slot's.)
        let exact = kept_sweep_exact();
        let (lost, looked, later) = with_holding(|kept| kept.due(heap, frame, exact, |index| self.made.get(index)));
        SWEPT[6].fetch_add(later, Relaxed);
        let (mut due, mut again) = (Vec::new(), Vec::new());
        for (index, key, holding) in lost {
            let Holding { handle, since, why, looks, .. } = holding;
            let _made = self.made.lock(index);
            let Some(shown) = self.made.get(index) else {
                continue;
            };
            if shown == key || shown == 0 || record_key(handle) != key {
                continue;
            }
            let view = view_at(key as u32, (key >> 32) as u32);
            // Made from its new view only if that texture has its host copy:
            // none is made here (the card may have no room for it, which is
            // when the pass leaves such slots for later).
            let has_copy = |view: &View| match view {
                View::Placed(false, resource, desc) if resource[0] != 1 => {
                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    crate::resource::texture_at_made(address, resource)
                        .and_then(crate::resource::made_copy)
                        .is_some()
                }
                View::Shader(r, _) => crate::resource::made_copy(*r as crate::object::This).is_some(),
                _ => false,
            };
            let copy = view.as_ref().is_some_and(has_copy);
            if looks > 0 {
                SWEPT[5].fetch_add(1, Relaxed);
            } else {
                let n = SWEPT[0].fetch_add(1, Relaxed) + 1;
                if n <= 16 || n.is_power_of_two() {
                    let shape = |key: u64| match view_at(key as u32, (key >> 32) as u32) {
                        Some(View::Placed(false, resource, desc)) => format!(
                            "{}x{} f{} levels {} at {:#x}",
                            resource[4],
                            resource[6],
                            resource[8],
                            resource[7] >> 16,
                            u64::from(desc[10]) | u64::from(desc[11]) << 32
                        ),
                        Some(other) => format!("{other:?}").chars().take(80).collect(),
                        None => "nothing".into(),
                    };
                    tracing::warn!(
                        lost = n,
                        slot = index,
                        frames = frame.saturating_sub(since),
                        why,
                        shown = %shape(shown),
                        new = %shape(key),
                        new_has_host_copy = copy,
                        remade = remake && copy,
                        "a slot still showed the texture it showed before its new one: its swap was lost (VICTORY_KEPT_SWEEP)"
                    );
                }
            }
            if !remake {
                continue;
            }
            if !copy {
                // Left as it is, due again, and looked at again later.
                if looks == 0 {
                    SWEPT[2].fetch_add(1, Relaxed);
                }
                again.push((index, Holding { looks: looks + 1, ..holding }));
                due.push(index);
                continue;
            }
            let made = view
                .as_ref()
                .and_then(|view| sampler_views::or_make(view, self.sampler, self.at(index), || make(view, self.at(index))));
            if let Some(kept) = made {
                #[cfg(feature = "diagnostics")]
                note_before(index, shown, "swept");
                self.put(index);
                self.quick_is(index, 0);
                self.made.set(index, key);
                self.keep(index, kept);
                SWEPT[1].fetch_add(1, Relaxed);
            } else {
                #[cfg(feature = "diagnostics")]
                note_before(index, shown, "swept, neutral");
                self.quick_is(index, 0);
                self.made.set(index, 0);
                let kept = match &view {
                    Some(view) => neutral_for(view, self.at(index)),
                    None => {
                        null_view(self.at(index));
                        None
                    }
                };
                self.put(index);
                self.clear_twin(index);
                self.keep(index, kept);
                SWEPT[4].fetch_add(1, Relaxed);
            }
            due.push(index);
        }
        if !again.is_empty() {
            with_holding(|kept| {
                for (index, holding) in again {
                    kept.again(heap, index, holding, frame, frames);
                }
            });
        }
        for index in due {
            self.queue_texture(index, true, false, frame);
        }
        let took = began.elapsed().as_nanos() as u64;
        SWEEP_TIME[0].fetch_add(1, Relaxed);
        SWEEP_TIME[1].fetch_add(took, Relaxed);
        SWEEP_TIME[2].fetch_max(took, Relaxed);
        SWEEP_TIME[3].fetch_add(looked, Relaxed);
    }

    /// The memory of the texture title slot `index` views is there (again):
    /// see [`HostHeap::texture_slot_gone`].
    pub(crate) fn texture_slot_here(&self, index: u32) {
        let mut away = self.away.lock().unwrap_or_else(|e| e.into_inner());
        if !away.is_empty() {
            away.remove(&index);
        }
    }

    /// Makes host slot `index` null again, as it is before its view is
    /// made: a null view of the kind it held. Under its lock ([`Made`]).
    fn unmake(&self, index: u32) {
        self.quick_is(index, 0);
        let Some(key) = self.made.get(index) else {
            return;
        };
        self.made.set(index, 0);
        if key == 0 {
            return;
        }
        // From tshadofr/Leila aa1c8154b (`VICTORY_WAIT_GREY`): the neutral
        // grey of a texture's kind, not black.
        let kept = match view_at(key as u32, (key >> 32) as u32) {
            Some(view) if wait_grey() => neutral_for(&view, self.at(index)),
            Some(view) => {
                null_for(&view, self.at(index));
                None
            }
            None => {
                null_view(self.at(index));
                None
            }
        };
        self.put(index);
        self.clear_twin(index);
        self.keep(index, kept);
    }

    /// The slots [`HostHeap::note_buffer`] found stale for slot `index`, with
    /// what they were made from then, become null. None of their locks is
    /// held here; one made from another record meanwhile is left as it is.
    fn unmake_stale(&self, index: u32, stale: Vec<(u32, u64)>) {
        for (slot, key) in stale {
            if slot == index || key == 0 {
                continue;
            }
            let _made = self.made.lock(slot);
            if self.made.get(slot) == Some(key) {
                self.unmake(slot);
            }
        }
    }

    /// Title slot `index` is a table's ([`HostHeap::tabled`]). `read`: a
    /// draw read it through the table and brought what it views up to
    /// date, so the slot leaves the queue of textures picked by index; the
    /// caller makes the host slot in place ([`HostHeap::mirror`]), as the
    /// pass would have, for a shader that picks it by index all the same.
    pub(crate) fn texture_slot_tabled(&self, index: u32, read: bool) {
        self.tabled_in(index, read, crate::frame::current());
    }

    /// [`HostHeap::texture_slot_tabled`] in frame `frame`.
    pub(crate) fn tabled_in(&self, index: u32, read: bool, frame: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(stamp) = self.tabled.get(index as usize) else {
            return;
        };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        let old = stamp.load(Relaxed);
        if !read {
            if old & !TABLED_READ != now {
                stamp.store(now, Relaxed);
            }
            return;
        }
        // Once per slot and frame: tables are read by every draw.
        if old != now | TABLED_READ {
            stamp.store(now | TABLED_READ, Relaxed);
            if tabled_out() && self.queued.may(index) {
                let mut textures = self.textures.of(index);
                if textures.take_out(index) {
                    TABLED_WRITES[1].fetch_add(1, Relaxed);
                }
            }
        }
    }

    /// Whether title slot `index` was a table's within the last
    /// [`TABLED_FRAMES`] frames before `frame` (never, if such slots are
    /// to be queued as any other).
    fn tabled_lately(&self, index: u32, frame: u64) -> bool {
        let stamp = self.tabled_stamp(index) & !TABLED_READ;
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        tabled_out() && stamp != 0 && u64::from(now.wrapping_sub(stamp)) <= TABLED_FRAMES
    }

    /// What `tabled` holds for title slot `index`; 0: never a table's.
    fn tabled_stamp(&self, index: u32) -> u32 {
        self.tabled
            .get(index as usize)
            .map_or(0, |s| s.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// The queue's part of a write of title slot `index` in `frame`:
    /// `texture`, whether it now holds a view of a texture the title may
    /// fill; `seen` as for [`HostHeap::note_buffer`].
    fn queue_texture(&self, index: u32, texture: bool, seen: bool, frame: u64) {
        // From ReTerryDavis/ReVIctory 3e5cb1d44: not a texture and never
        // queued, the end below whatever the stamp says.
        if !texture && !self.queued.may(index) {
            return;
        }
        let stamp = if tabled_out() { self.tabled_stamp(index) } else { 0 };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        // A table's slot lately: the draw that reads it uploads its
        // texture, so its write waits for that draw.
        let lately = stamp != 0 && u64::from(now.wrapping_sub(stamp & !TABLED_READ)) <= TABLED_FRAMES;
        // Made now by a draw of this frame that read it through a table:
        // up to date.
        let read_now = seen && stamp == now | TABLED_READ;
        // (A slot is written by one thread at a time.)
        if !(texture && !read_now) && !self.queued.may(index) {
            return;
        }
        let mut textures = self.textures.of(index);
        if texture && !read_now {
            let due = if lately && !seen {
                TABLED_WRITES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                frame + TABLED_GRACE
            } else {
                0
            };
            // From ReTerryDavis/ReVIctory dddc21cba: written now, due now (a
            // table's slot waits for the draw that reads it).
            if !seen && !lately {
                FRESH.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            textures.written(index, frame, due, seen);
        } else {
            textures.remove(index);
        }
    }

    /// Title slot `index` lies in a table a draw reads or had made afresh:
    /// what it holds is the draw's to make ([`HostHeap::copied_tabled`]).
    pub(crate) fn slot_tabled(&self, index: u32) {
        self.tabled_in(index, false, crate::frame::current());
    }

    /// The title slots that hold buffer views.
    pub(crate) fn buffer_slots(&self) -> Vec<u32> {
        self.buffers.all(u64::MAX)
    }

    /// Of [`HostHeap::buffer_slots`], those of one of `PARTS` parts: every
    /// slot is in the same part each time.
    pub(crate) fn buffer_slots_of<const PARTS: u32>(&self, part: u32) -> Vec<u32> {
        self.buffers.part::<PARTS>(part)
    }

    /// The title slots whose buffer view was written, or went, since the
    /// last call.
    pub(crate) fn buffer_changes(&self) -> Vec<u32> {
        self.changed.take()
    }

    /// Records what title slot `index` now holds for shaders that pick
    /// buffers from the heap: its element stride in the table, and whether
    /// it is a buffer view at all.
    /// `seen`: the slot was not written now, a draw or a pass made its
    /// host slot from what it held.
    /// Returns the title slots whose placed texture view the write made
    /// stale ([`Spans`]), each with the record its host slot is made from:
    /// out of the queue of textures already, their host slots are the
    /// caller's to make null when it has let go of its own slot's lock
    /// ([`HostHeap::unmake_stale`]).
    fn note_buffer(&self, index: u32, view: Option<&View>, seen: bool) -> Vec<(u32, u64)> {
        self.note_buffer_with(index, view, seen, true)
    }

    /// [`HostHeap::note_buffer`]; with `note_change` false a slot whose
    /// buffer view changed is not put among those written since the last
    /// heap pass ([`HostHeap::mirror_for_pass`]).
    fn note_buffer_with(&self, index: u32, view: Option<&View>, seen: bool, note_change: bool) -> Vec<(u32, u64)> {
        if self.sampler {
            return Vec::new();
        }
        // Measured for the texture side of the same gap (textures a shader
        // picks by a computed index are neither made, if placed, nor
        // uploaded): slots written with a placed texture view, and with a
        // view of a texture object.
        let texture = match view {
            Some(View::Placed(false, resource, _)) if resource[0] != 1 => {
                PLACED_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                true
            }
            Some(View::Shader(r, _)) if crate::resource::buffer_bytes(*r as crate::object::This).is_none() => {
                OBJECT_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                // A texture the host renders to or writes: nothing for the
                // pass to bring up to date ([`queue_host_textures`]).
                queue_host_textures() || crate::resource::title_fills(*r as crate::object::This) || {
                    host_texture_left_out();
                    false
                }
            }
            _ => false,
        };
        self.queue_texture(index, texture, seen, crate::frame::current());
        // The memory a placed texture view describes. Not for a slot
        // tables read (thousands of writes a frame, each read by its
        // draw): no pass looks at it, and the same texture's view in a
        // slot shaders pick by index says what it says.
        let placed_view = match view {
            Some(View::Placed(false, resource, desc))
                if resource[0] != 1 && !self.tabled_lately(index, crate::frame::current()) =>
            {
                // (And the level the view starts at: word 4 of a texture
                // view's description, after format, dimension, mapping
                // and a pad.)
                let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let held = crate::resource::placed_bytes_from(resource, crate::resource::first_mip(desc));
                Some((resource, at, desc[4], held.map_or(u64::MAX, |held| at.saturating_add(held))))
            }
            _ => None,
        };
        // (Under the slot's lock, as every write of it: whether it is in
        // `spanned` changes only here.)
        let in_spans = |index: u32| {
            let bit = 1u64 << (index % 64);
            self.spanned.0.get(index as usize / 64).is_none_or(|w| w.load(std::sync::atomic::Ordering::Acquire) & bit != 0)
        };
        let stale = if placed_view.is_none() && !in_spans(index) && spans_quick() {
            SPANS_QUICK[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Vec::new()
        } else {
            use std::sync::atomic::Ordering::Relaxed;
            SPANS_QUICK[1].fetch_add(1, Relaxed);
            let mut placed = crate::lockstat::lock(crate::lockstat::L::HostPlaced, &*self.placed);
            let span = placed_view.and_then(|(resource, start, first, held)| {
                Some((start, start.saturating_add(placed.bytes(resource)?), va_reuse::placed_identity(resource), first, held))
            });
            match span {
                Some((start, end, identity, first, held)) => {
                    SPANNED[0].fetch_min(start, Relaxed);
                    SPANNED[1].fetch_max(end, Relaxed);
                    placed.rule = stale_rule();
                    self.spanned.put(index);
                    let stale = placed.note_with_id(index, start, end, identity, !seen);
                    placed.shows(index, first, held);
                    // (Under the lock of `placed`: a later write of one of
                    // them comes by here before it makes the slot.)
                    stale.into_iter().map(|slot| (slot, self.made.get(slot).unwrap_or(0))).collect()
                }
                None => {
                    placed.forget(index);
                    self.spanned.remove(index);
                    Vec::new()
                }
            }
        };
        if !stale.is_empty() {
            STALE[0].fetch_add(stale.len() as u64, std::sync::atomic::Ordering::Relaxed);
            self.textures.for_slots(stale.iter().map(|&(slot, _)| slot), |textures, slot| textures.remove(slot));
        }
        let stride = view.and_then(view_stride);
        if let Some((_, _, data)) = &self.strides
            && index < victory_shader::emit::SLOT_STRIDES_COUNT
        {
            // (Inside the mapping; shaders read it while we write: a dword,
            // either value is one the slot had.)
            self.view_mirror.stride(*data, index, view.map_or(0, view_stride_word));
            write_view_address(&self.view_mirror, *data, index, view);
        }
        let was = if stride.is_some() {
            self.buffers.put(index);
            true
        } else {
            self.buffers.remove(index)
        };
        if was && note_change {
            self.changed.put(index);
        }
        stale
    }

    /// This heap's identity: dynamic slots are given back only to it, never
    /// to a heap made later at the same address ([`HostHeap::release_from`]).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// [`HostHeap::release`] if `id` is this heap's ([`HostHeap::id`]): the
    /// title can release the heap a list's slots came from (D3D12 keeps it
    /// alive while a list names it) and a later heap can be made at the same
    /// address; the list's reset then names the old heap and must not free
    /// the new one's slots, which other lists hold (two lists writing the
    /// same slots). From cccw's fxceless commit 52ac4ec (#1324).
    pub(crate) fn release_from(&self, id: u64, first: u32, n: u32) {
        if id == self.id {
            self.release(first, n);
        }
    }

    /// Gives back `n` dynamic slots from `first` (an index [`dynamic`]
    /// returned).
    ///
    /// [`dynamic`]: HostHeap::dynamic
    pub(crate) fn release(&self, first: u32, n: u32) {
        let Some(at) = first.checked_sub(self.count) else {
            return;
        };
        let mut guard = crate::lockstat::lock(crate::lockstat::L::Dynamic, &self.next);
        let start = at as usize;
        let end = (at + n).min(self.dynamic) as usize;
        if start <= end {
            let given = clear_and_count_bits(&mut guard.1, start, end);
            self.free.fetch_add(given, std::sync::atomic::Ordering::Relaxed);
            self.too_long.store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
            // From voidopcode/vilocity d52fdcb5f: a run given back where the
            // next search starts (a list's block's unused end, at its Close):
            // that search starts at the run, and the list's next block lies
            // against the tables before it. Only with table blocks.
            if crate::draw::table_block() > 0 && start < end && end as u32 % self.dynamic.max(1) == guard.0 {
                guard.0 = start as u32;
            }
        }
    }

    /// [`HostHeap::release`] of each `(first, n)` of `ranges` under one
    /// lock of the slots, if `id` is this heap's
    /// (`VICTORY_BATCH_FREE=1`: a landing gives back the tables of all its
    /// lists at once, the recording threads taking slots wait once).
    /// From bymsec/victory-rx580 ed4af0b, from ITzNomadic/VIctory ce8f46eb
    /// (GPL-3).
    pub(crate) fn release_many_from(&self, id: u64, ranges: &[(u32, u32)]) {
        if id != self.id || ranges.is_empty() {
            return;
        }
        let blocks = crate::draw::table_block() > 0;
        let mut guard = crate::lockstat::lock(crate::lockstat::L::Dynamic, &self.next);
        let mut given = 0u32;
        for &(first, n) in ranges {
            let Some(at) = first.checked_sub(self.count) else {
                continue;
            };
            let start = at as usize;
            let end = (at + n).min(self.dynamic) as usize;
            if start <= end {
                given += clear_and_count_bits(&mut guard.1, start, end);
                // As in `release` (voidopcode/vilocity d52fdcb5f).
                if blocks && start < end && end as u32 % self.dynamic.max(1) == guard.0 {
                    guard.0 = start as u32;
                }
            }
        }
        self.free.fetch_add(given, std::sync::atomic::Ordering::Relaxed);
        self.too_long.store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
        drop(guard);
    }

    /// Makes slot `index` (a dynamic one) from `view`; a null view if the
    /// host cannot.
    pub(crate) fn make_at(&self, index: u32, view: &View) {
        let kept = sampler_views::or_make(view, self.sampler, self.at(index), || {
            make_twinned(view, self.at(index), self.twin(index))
        });
        let bias = take_twin_bias();
        // (The neutral grey: tshadofr/Leila aa1c8154b, `VICTORY_WAIT_GREY`.)
        let stand_in = match kept {
            None if wait_grey() => neutral_for(view, self.at(index)),
            None => {
                null_for(view, self.at(index));
                None
            }
            Some(_) => None,
        };
        self.put(index);
        self.twin_made(index, kept.is_some() && twinned(view));
        // From ProjectLeonida/mandy 1bb188cf5: the slot's word with its
        // twin's bias, which a shader reads at the slot a table names.
        if victory_shader::emit::twin_bias() {
            self.write_stride(index, if kept.is_some() { with_twin_bias(view_stride_word(view), bias) } else { 0 });
        }
        self.keep(index, kept.flatten().or(stand_in));
    }

    /// Writes `word` for slot `index` in the table of strides.
    // From ProjectLeonida/mandy 1bb188cf5
    fn write_stride(&self, index: u32, word: u32) {
        if let Some((_, _, data)) = &self.strides
            && index < victory_shader::emit::SLOT_STRIDES_COUNT
        {
            // (Inside the mapping; shaders read it while we write: a single
            // aligned dword, either value is one the slot had, and dynamic
            // slots are this list's until its submission finishes.)
            self.view_mirror.stride(*data, index, word);
        }
    }

    /// Sets the bias bits of slot `index`'s word in the table of strides
    /// ([`with_twin_bias`]), its other bits as they are; nothing while
    /// shaders add no bias.
    // From ProjectLeonida/mandy 1bb188cf5
    fn set_twin_bias_bits(&self, index: u32, bias: u32) {
        if !victory_shader::emit::twin_bias() {
            return;
        }
        if let Some((_, _, data)) = &self.strides
            && index < victory_shader::emit::SLOT_STRIDES_COUNT
        {
            // SAFETY: as `write_stride`.
            unsafe {
                let at = (*data as *mut u32).add(index as usize);
                let word = at.read_volatile();
                let biased = with_twin_bias(word, bias);
                if biased != word {
                    self.view_mirror.stride(*data, index, biased);
                }
            }
        }
    }

    /// Makes slot `index` (a dynamic one) the view the record `words` names,
    /// from this thread's descriptor of it if the recording `recording` has
    /// made one, else as [`HostHeap::make_at`] does, and keeps that
    /// ([`ListViews`]). What is known of the record in this recording;
    /// `None` (the slot is not made): not a view kept so.
    pub(crate) fn make_listed(&self, recording: u64, words: [u32; 3], index: u32) -> Option<Listed> {
        if self.sampler {
            return None;
        }
        LIST_VIEWS.with(|views| {
            let mut views = views.borrow_mut();
            if views.is_none() {
                *views = Some(ListViews::new()?);
            }
            let views = views.as_mut()?;
            if list_views_frame() {
                // Kept for the frame while nothing they may show moved
                // ([`ListViews::made_at`]); a full heap starts again.
                let made_at = ListViews::now();
                if views.made_at != made_at || 2 * views.made.len() as u32 >= ListViews::slots() {
                    // (Copies still to go read the slots made again now.)
                    flush_list_copies();
                    if views.made_at.0 == made_at.0 && !views.made.is_empty() {
                        crate::read_mostly::tally(crate::read_mostly::VIEWS_THROWN);
                    }
                    views.made_at = made_at;
                    views.made.clear();
                }
                views.recording = recording;
            } else if views.recording != recording {
                views.recording = recording;
                views.made.clear();
            }
            let twins = self.twins.get(index as usize).is_some();
            let batched = list_copies_batched();
            // (The heap's slots apart from the map, which the entry below holds.)
            let (start, step) = (views.start, views.step);
            let slot = |i: u32| ListViews::slot_at(start, step, i);
            let put = |made: &ListView| {
                if batched {
                    self.copy_from_batched(index, slot(made.at));
                } else {
                    self.copy_from(index, slot(made.at));
                }
                if made.twin && twins {
                    if batched {
                        self.copy_from_batched(self.raw + index, slot(made.at + 1));
                    } else {
                        self.copy_from(self.raw + index, slot(made.at + 1));
                    }
                    self.twins[index as usize].store(true, std::sync::atomic::Ordering::Relaxed);
                    // (The twin's bias goes with the record's copies.)
                    if victory_shader::emit::twin_bias() {
                        self.write_stride(index, made.stride_word);
                    }
                } else {
                    self.clear_twin(index);
                    if victory_shader::emit::twin_bias() {
                        self.write_stride(index, with_twin_bias(made.stride_word, 0));
                    }
                }
                self.keep_ref(index, made.kept.as_ref());
                // What is known of the record is this recording's: one made
                // for another recording earlier in the frame
                // (`VICTORY_LIST_VIEWS_FRAME`) is known of nothing here yet.
                if made.recording == recording {
                    made.listed
                } else {
                    Listed { ready: (0, 0, false), tabled: None, ..made.listed }
                }
            };
            // One look-up of the record, made before nearly always, or not
            // (`entry`: a miss was looked up, then inserted). From
            // Lesloo/longroad afc97b95ab (Lesloo).
            let len = views.made.len();
            let vacant = match views.made.entry(words) {
                std::collections::hash_map::Entry::Occupied(known) => {
                    let made = known.into_mut();
                    if list_views_frame() {
                        crate::read_mostly::tally(if made.recording == recording {
                            crate::read_mostly::VIEWS_AGAIN
                        } else {
                            crate::read_mostly::VIEWS_OTHER
                        });
                    }
                    return Some(put(made));
                }
                std::collections::hash_map::Entry::Vacant(vacant) => vacant,
            };
            let view = super::view_at(words[1], words[2])?;
            let at = 2 * len as u32;
            // (A constant buffer's bytes are copied for each draw.)
            if at >= ListViews::slots() || matches!(view, View::Constant(..)) {
                return None;
            }
            let twin = twinned(&view);
            // (A heap of views always: `make_listed` is for no sampler heap.)
            let kept = sampler_views::or_make(&view, false, slot(at), || {
                make_twinned(&view, slot(at), Some(slot(at + 1)))
            });
            // From ProjectLeonida/mandy 1bb188cf5
            let stride_word = with_twin_bias(view_stride_word(&view), take_twin_bias());
            let kept = kept?;
            let listed = Listed {
                kind: crate::draw::view_kind(&view),
                texture: is_texture_view(&view),
                ready: (0, 0, false),
                tabled: None,
            };
            if list_views_frame() {
                crate::read_mostly::tally(crate::read_mostly::VIEWS_MADE);
            }
            let made = vacant.insert(ListView { view, at, twin, kept, listed, stride_word, recording });
            Some(put(made))
        })
    }

    /// [`HostHeap::copy_from`], sent with the other copies of the draw's
    /// tables ([`list_copies_batched`]).
    fn copy_from_batched(&self, to: u32, from: D3D12_CPU_DESCRIPTOR_HANDLE) {
        #[cfg(feature = "diagnostics")]
        if let Some(written) = self.written.get(to as usize) {
            written.store(crate::host::coarse_ms() as u32, std::sync::atomic::Ordering::Relaxed);
        }
        let to = self.cpu(to);
        LIST_COPIES.with_borrow_mut(|copies| {
            if copies.len == copies.to.len() {
                copies.flush();
            }
            let at = copies.len;
            copies.to[at] = to;
            copies.from[at] = from;
            copies.len += 1;
        });
    }

    /// As [`HostHeap::copy_to`], from the slot `from`, which the card does not
    /// see.
    fn copy_from(&self, to: u32, from: D3D12_CPU_DESCRIPTOR_HANDLE) {
        #[cfg(feature = "diagnostics")]
        if let Some(written) = self.written.get(to as usize) {
            written.store(crate::host::coarse_ms() as u32, std::sync::atomic::Ordering::Relaxed);
        }
        let Some(host) = host() else { return };
        // SAFETY: a slot of our heap, and one of this thread's heap.
        unsafe { host.device.CopyDescriptorsSimple(1, self.cpu(to), from, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
    }

    /// Makes slot `index` read nothing: a null view, or a plain sampler.
    pub(crate) fn make_null(&self, index: u32) {
        if self.sampler {
            self.null_sampler(index);
        } else {
            null_view(self.at(index));
            self.put(index);
        }
        self.clear_twin(index);
        self.keep(index, None);
    }

    /// Where the raw twin of slot `index` is made.
    fn twin(&self, index: u32) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        (index < self.twins.len() as u32).then(|| staged(self.sampler, 1).unwrap_or_else(|| self.cpu(self.raw + index)))
    }

    /// The raw twin of slot `index` was made by this thread ([`make_twinned`]),
    /// or is a null view if it was not.
    fn twin_made(&self, index: u32, made: bool) {
        if !made {
            return self.clear_twin(index);
        }
        if let Some(shown) = self.twins.get(index as usize) {
            self.put_twin(index);
            shown.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// The raw twin of slot `index` is a null view again.
    fn clear_twin(&self, index: u32) {
        // (Looked at before it is swapped: most slots never had a twin, and a
        // swap would take their line from the other threads each time. From
        // ReTerryDavis/ReVIctory 925ac0a32.)
        if let Some(made) = self.twins.get(index as usize)
            && made.load(std::sync::atomic::Ordering::Relaxed)
            && made.swap(false, std::sync::atomic::Ordering::Relaxed)
        {
            null_buffer_view(self.at(self.raw + index));
            self.put(self.raw + index);
            // From ProjectLeonida/mandy 1bb188cf5: a null twin has no bias.
            self.set_twin_bias_bits(index, 0);
        }
    }

    /// Slot `index` now views `resource` (or nothing of the host's).
    fn keep(&self, index: u32, resource: Option<ID3D12Resource>) {
        if self.kept_by_list(index, resource.as_ref()) {
            return;
        }
        let Some(slot) = self.kept.get(index as usize) else {
            return;
        };
        let old = {
            use windows::core::Interface;
            let mut slot = slot.lock().unwrap_or_else(|e| e.into_inner());
            // The same again: nothing to retire.
            if slot.as_ref().map(Interface::as_raw) == resource.as_ref().map(Interface::as_raw) {
                return;
            }
            std::mem::replace(&mut *slot, resource)
        };
        // A running submission may still read the old resource through
        // this slot.
        if let Some(old) = old {
            crate::host::retire_resource(old);
        }
    }

    /// As [`HostHeap::keep`], borrowing `resource`: a slot that holds it
    /// already takes no reference (after trustno1-coder/VIctory-NVIDIA
    /// 0a68f4acc).
    fn keep_ref(&self, index: u32, resource: Option<&ID3D12Resource>) {
        if self.kept_by_list(index, resource) {
            return;
        }
        let Some(slot) = self.kept.get(index as usize) else {
            return;
        };
        let old = {
            use windows::core::Interface;
            let mut slot = slot.lock().unwrap_or_else(|e| e.into_inner());
            // The same again: nothing to take or retire.
            if slot.as_ref().map(Interface::as_raw) == resource.map(Interface::as_raw) {
                return;
            }
            std::mem::replace(&mut *slot, resource.cloned())
        };
        // A running submission may still read the old resource through
        // this slot.
        if let Some(old) = old {
            crate::host::retire_resource(old);
        }
    }

    /// With [`keep_by_list`]: a dynamic slot made while a list binds on this
    /// thread ([`keeping`]) has what it shows kept by that list, once for all
    /// of the list's slots that show it. Whether that was done. From
    /// ProjectLeonida/mandy 9899a9801.
    fn kept_by_list(&self, index: u32, resource: Option<&ID3D12Resource>) -> bool {
        if index < self.count || index >= self.count + self.dynamic || !keep_by_list() {
            return false;
        }
        let list = KEEPER.get();
        if list.is_null() {
            return false;
        }
        if let Some(resource) = resource {
            // SAFETY: set by `keeping` from a list borrowed while its guard
            // lives, on this thread; the guard takes it back.
            let list = unsafe { &*list };
            // What this thread had the list keep since its last reset, asked
            // in this thread's memory: what a list keeps it keeps until its
            // next reset.
            let key = (std::ptr::from_ref(list) as usize, list.resets());
            let raw = windows::core::Interface::as_raw(resource) as usize;
            let fresh = KEPT_SEEN.with_borrow_mut(|seen| {
                if seen.0 != key {
                    seen.0 = key;
                    seen.1.clear();
                }
                seen.1.insert(raw)
            });
            keep_by_list_counted(fresh && list.keep_once(resource));
        }
        true
    }

    /// What slot `index` views.
    fn kept_in(&self, index: u32) -> Option<ID3D12Resource> {
        self.kept.get(index as usize)?.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view of `len` bytes
    /// of `buffer` from byte `offset` (a multiple of 16): a root SRV with a
    /// size, whose reads past it return zeros instead of reaching whatever
    /// the host placed after the buffer. Kept inside the buffer, or null
    /// when nothing of it is ([`raw_range`]; From ProjectLeonida/mandy a07610787).
    pub(crate) fn raw_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let Some((first, elements)) = raw_view_range(buffer, offset, len, 0) else {
            self.null_raw_at(index);
            return;
        };
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: first,
                    NumElements: elements,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device
                .CreateShaderResourceView(buffer, Some(&desc), self.at(index))
        };
        self.put(index);
        // (Bound by its handle, not read by index.)
        self.clear_twin(index);
        self.keep_ref(index, Some(buffer));
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view that reads
    /// zeros.
    pub(crate) fn null_raw_at(&self, index: u32) {
        null_buffer_view(self.at(index));
        self.put(index);
        self.clear_twin(index);
        self.keep(index, None);
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// `len` bytes of `buffer` from byte `offset` (a multiple of 16): a
    /// root UAV with a size, whose accesses past it do nothing instead of
    /// reaching whatever the host placed after the buffer. Kept inside the
    /// buffer, or null when nothing of it is ([`raw_range`]; From
    /// ProjectLeonida/mandy a07610787).
    pub(crate) fn raw_uav_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let Some((first, elements)) = raw_view_range(buffer, offset, len, 1) else {
            self.null_raw_uav_at(index);
            return;
        };
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: first,
                    NumElements: elements,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device.CreateUnorderedAccessView(
                buffer,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.at(index),
            )
        };
        self.put(index);
        self.clear_twin(index);
        self.keep_ref(index, Some(buffer));
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// nothing: reads give zeros, writes are dropped.
    pub(crate) fn null_raw_uav_at(&self, index: u32) {
        let Some(host) = host() else { return };
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    NumElements: 1,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        // SAFETY: a slot of our heap; a null resource is allowed with a desc.
        unsafe {
            host.device.CreateUnorderedAccessView(
                None::<&ID3D12Resource>,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.at(index),
            )
        };
        self.put(index);
        self.clear_twin(index);
        self.keep(index, None);
    }

    /// The shader-visible handle of slot `index`.
    pub(crate) fn gpu_handle(&self, index: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: self.gpu + u64::from(index) * u64::from(self.step),
        }
    }

    /// Makes slot `index` (a dynamic one) a constant buffer view of host
    /// memory, `size` bytes at `gpu` of `buffer`, which the slot holds.
    ///
    /// The list holds it too, until it is reset; the slot shows it until it
    /// is made again, and a shader that picks the slot by an index it
    /// computes from wrong data reads it through there. The list's scratch
    /// chunks go back to the pool and are freed past its limit: session n02
    /// lost the device to a page fault in the memory of three freed ones.
    /// `VICTORY_SLOT_HOLDS=0`: only the list holds it, as before.
    pub(crate) fn constant_at(&self, index: u32, buffer: &ID3D12Resource, gpu: u64, size: u32) {
        self.constant_at_held(index, buffer, gpu, size, true);
    }

    /// [`HostHeap::constant_at`]; the slot holds `buffer` only with `hold`
    /// (without it the caller keeps the buffer alive for the run:
    /// `VICTORY_STEP_BUFFERS_KEPT`, `crate::host::card_steps`). From
    /// edsuuu/VI-BR-PORT 445cad13a.
    pub(crate) fn constant_at_held(&self, index: u32, buffer: &ID3D12Resource, gpu: u64, size: u32, hold: bool) {
        static HOLDS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let holds = *HOLDS.get_or_init(|| std::env::var_os("VICTORY_SLOT_HOLDS").is_none_or(|v| v != "0"));
        let Some(host) = host() else { return };
        let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            BufferLocation: gpu,
            SizeInBytes: constant_bytes(size),
        };
        // (`VICTORY_DIRECT_DYNAMIC_CBV`: made in the slot itself, a dynamic
        // one, and its twin in the twin's.)
        let direct = direct_dynamic_cbv() && index >= self.count && index < self.count + self.dynamic;
        // SAFETY: a slot of our heap; the memory is the caller's.
        unsafe {
            host.device
                .CreateConstantBufferView(Some(&desc), if direct { self.cpu(index) } else { self.at(index) })
        };
        if direct {
            crate::read_mostly::tally(crate::read_mostly::DIRECT_CBV);
            #[cfg(feature = "diagnostics")]
            if let Some(written) = self.written.get(index as usize) {
                written.store(crate::host::coarse_ms() as u32, std::sync::atomic::Ordering::Relaxed);
            }
        } else {
            self.put(index);
        }
        // A program that reads it as raw bytes reads its twin.
        let twin = if direct {
            (desc.SizeInBytes > 0 && index < self.twins.len() as u32).then(|| self.cpu(self.raw + index))
        } else {
            self.twin(index).filter(|_| desc.SizeInBytes > 0)
        };
        if let Some(twin) = twin {
            // SAFETY: a live buffer that holds the range.
            let first = (gpu - unsafe { buffer.GetGPUVirtualAddress() }) / 4;
            let raw = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: first,
                        NumElements: desc.SizeInBytes / 4,
                        StructureByteStride: 0,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    },
                },
            };
            // SAFETY: as above, and a slot of our heaps.
            unsafe { host.device.CreateShaderResourceView(buffer, Some(&raw), twin) };
        }
        if direct && twin.is_some() {
            // (Made where it shows: nothing to copy.)
            #[cfg(feature = "diagnostics")]
            if let Some(written) = self.written.get((self.raw + index) as usize) {
                written.store(crate::host::coarse_ms() as u32, std::sync::atomic::Ordering::Relaxed);
            }
            self.twins[index as usize].store(true, std::sync::atomic::Ordering::Relaxed);
        } else {
            self.twin_made(index, twin.is_some());
        }
        self.mark_constants(index);
        // After the descriptor: what it showed is let go when nothing shows
        // it any more.
        self.keep_ref(index, (holds && hold).then_some(buffer));
    }

    /// Marks slot `index` in the table of strides as one that holds a
    /// constant buffer view (`victory_shader::emit::SLOT_CONSTANTS`): a
    /// shader that picks it by index reads it as one, where an unmarked
    /// slot gives zeros. From letstalkaboutdune/ScarlettPort be92523
    fn mark_constants(&self, index: u32) {
        if let Some((_, _, data)) = &self.strides
            && index < victory_shader::emit::SLOT_STRIDES_COUNT
        {
            // (Inside the mapping; shaders read it while we write: a dword,
            // either value is one the slot had.)
            self.view_mirror.stride(*data, index, victory_shader::emit::SLOT_CONSTANTS);
            write_view_address(&self.view_mirror, *data, index, None);
        }
    }

    /// Renderer port 5 (`crate::port_cbv`): makes slot `index` (a dynamic
    /// one) show the constant buffer of `size` bytes at `gpu` of `buffer`
    /// (title memory in place) with nothing copied: its raw twin a raw view
    /// of those bytes, which translated shaders read; the slot itself a
    /// constant buffer view of them where that can be (on 256 bytes), else a
    /// null one. Whether the twin was made (`false`: the caller copies the
    /// bytes as before).
    pub(crate) fn constant_raw_at(&self, index: u32, buffer: &ID3D12Resource, gpu: u64, size: u32) -> bool {
        let Some(host) = host() else { return false };
        let Some(twin) = self.twin(index) else { return false };
        // SAFETY: a live buffer.
        let (base, width) = unsafe { (buffer.GetGPUVirtualAddress(), buffer.GetDesc().Width) };
        let Some(offset) = gpu.checked_sub(base).filter(|&o| o < width && crate::port_cbv::raw_ok(o)) else {
            return false;
        };
        let bytes = u64::from(constant_bytes(size)).min(width - offset) & !3;
        if bytes == 0 {
            return false;
        }
        let raw = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: offset / 4,
                    NumElements: (bytes / 4) as u32,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        let cbv = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            BufferLocation: if gpu.is_multiple_of(256) { gpu } else { 0 },
            SizeInBytes: if gpu.is_multiple_of(256) { constant_bytes(size).min(((width - offset) & !255) as u32) } else { 0 },
        };
        let cbv = if cbv.SizeInBytes == 0 { D3D12_CONSTANT_BUFFER_VIEW_DESC::default() } else { cbv };
        // SAFETY: slots of our heaps; the ranges lie in the live buffer (a
        // zero location makes a null constant buffer view).
        unsafe {
            host.device.CreateConstantBufferView(Some(&cbv), self.at(index));
            self.put(index);
            host.device.CreateShaderResourceView(buffer, Some(&raw), twin);
        }
        self.twin_made(index, true);
        self.mark_constants(index);
        self.keep_ref(index, Some(buffer));
        true
    }

    /// Where a descriptor for slot `index` is made, then [`HostHeap::put`]:
    /// a slot of this thread's in a heap the card does not see
    /// ([`staged`]), or the slot itself.
    fn at(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        staged(self.sampler, 0).unwrap_or_else(|| self.cpu(index))
    }

    /// The descriptor this thread made last ([`HostHeap::at`]) goes to slot
    /// `index`.
    fn put(&self, index: u32) {
        self.copy_to(index, 0);
    }

    /// The raw twin this thread made last goes to that of slot `index`.
    fn put_twin(&self, index: u32) {
        if self.twin(index).is_some() {
            self.copy_to(self.raw + index, 1);
        }
    }

    fn copy_to(&self, to: u32, which: u32) {
        #[cfg(feature = "diagnostics")]
        if let Some(written) = self.written.get(to as usize) {
            written.store(crate::host::coarse_ms() as u32, std::sync::atomic::Ordering::Relaxed);
        }
        let (Some(from), Some(host)) = (staged(self.sampler, which), host()) else {
            return; // made in place
        };
        let kind = if self.sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        // SAFETY: a slot of our heap, and one of this thread's heap slots.
        unsafe { host.device.CopyDescriptorsSimple(1, self.cpu(to), from, kind) };
    }

    fn cpu(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu + index as usize * self.step as usize,
        }
    }

    /// The records last seen of the title's heap, `step` bytes each, held for
    /// threads that compare what they read of its changed pages beside one
    /// another ([`Copied::changes`]; `super::sync_heaps`: the title copies
    /// records into its heap as bytes).
    ///
    /// The page says only that something on it was written, and `mirror`
    /// by itself would take every buffer or placed-texture record on it for
    /// newly written each time (it leaves such a slot unmade until a draw
    /// or a pass uses it): the texture queue's entry for the slot would
    /// start again, and the buffer pass would look at 2,048 slots for one
    /// that changed.
    pub(crate) fn copied_begin(&self, step: usize) -> Copied<'_> {
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        if copied.is_empty() {
            // Nothing there: a slot never looked at that holds nothing is
            // as it was.
            copied.resize(self.count as usize * step, 0);
        }
        let (at, len) = (copied.as_mut_ptr(), copied.len());
        Copied { at, len, step, _held: copied }
    }

    /// Whether new records of draws' tables are left to the draws
    /// (`VICTORY_HEAP_SYNC=all`: every new record is mirrored at once, as
    /// it first was).
    ///
    /// The title builds each draw's tables in its heap by copying records
    /// there as bytes: 60,000 to 210,000 a frame in its world (session
    /// play-1125-0127), 0.9 microseconds each on the submitting thread and
    /// 1.4 more in the buffer pass they were all handed to, 120 to 600 ms
    /// of every frame, and the draws make what they read of them anyway.
    pub(crate) fn copied_waits(&self) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC").is_none_or(|v| v != "all"))
    }

    /// Whether a draw read title slot `index` through a table within the
    /// last few frames before `frame` ([`HostHeap::tabled`]): what it holds
    /// is such a draw's to make.
    pub(crate) fn copied_tabled(&self, index: u32, frame: u64) -> bool {
        if !self.copied_waits() {
            return false;
        }
        let stamp = self.tabled_stamp(index) & !TABLED_READ;
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        stamp != 0 && now.wrapping_sub(stamp) & !TABLED_READ <= COPIED_FRAMES
    }

    /// New records the title copied into slots `slots` in `frame` wait for
    /// the draw that may read them through a table.
    pub(crate) fn copied_wait(&self, frame: u64, slots: Vec<u32>) {
        self.waiting.lock().unwrap_or_else(|e| e.into_inner()).push_back((frame, slots));
    }

    /// The slots that have waited long enough at `frame`
    /// ([`HostHeap::copied_wait`]), each once.
    pub(crate) fn copied_before(&self, frame: u64) -> Vec<u32> {
        let mut waiting = self.waiting.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        while waiting.front().is_some_and(|(written, _)| written + COPIED_GRACE <= frame) {
            out.extend(waiting.pop_front().into_iter().flat_map(|(_, slots)| slots));
        }
        drop(waiting);
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Makes host slot `index` from the record the title has at `handle`
    /// if it changed since, and returns the view recorded there. Buffer
    /// views are made only for draws (`for_draw`), which also copy their
    /// data: a host copy of a buffer is made on first use.
    pub(crate) fn mirror(&self, index: u32, handle: u64, for_draw: bool) -> Option<View> {
        self.mirror_inner(index, handle, for_draw, true)
    }

    /// [`HostHeap::mirror`] for a draw, from the heap's buffer pass itself
    /// (`crate::draw` `heap_buffer_pass`): with [`pass_no_remark`] a slot
    /// it finds changed is not put among those the next pass looks at
    /// again, since this pass takes the slot's range now. From
    /// ReTerryDavis/ReVIctory 925ac0a32.
    pub(crate) fn mirror_for_pass(&self, index: u32, handle: u64) -> Option<View> {
        self.mirror_inner(index, handle, true, !pass_no_remark())
    }

    fn mirror_inner(&self, index: u32, handle: u64, for_draw: bool, note_change: bool) -> Option<View> {
        if index >= self.count {
            // Diagnostic (NVIDIA heap cap): the highest title slot past the
            // host heap seen so far.
            static HIGHEST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if HIGHEST.fetch_max(index, std::sync::atomic::Ordering::Relaxed) < index {
                tracing::warn!(
                    index,
                    count = self.count,
                    for_draw,
                    "title slot past the host heap"
                );
            }
            return None;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        // Generations start at 1, so a made slot's key is never 0.
        let key = u64::from(generation) << 32 | u64::from(i);
        // Made from this record, and nothing has changed it: most of the
        // asks, from five recording threads, behind one lock while another
        // held it to make a descriptor (15 % of a recording thread's time in
        // the opening, profile cpu-1).
        if tag == VIEW_TAG
            && quick_mirror()
            && self.quick.get(index as usize).is_some_and(|k| k.load(std::sync::atomic::Ordering::Acquire) == key)
            && let Some(view) = view_at(i, generation)
        {
            return Some(view);
        }
        // From ReTerryDavis/ReVIctory 3e5cb1d44: no view of ours, the slot
        // made from no record and not for a draw: nothing is done below, so
        // the slot's lock is not taken for it.
        if tag != VIEW_TAG && !for_draw && self.made.get(index) == Some(0) {
            return None;
        }
        let held = self.made.lock(index);
        let shown = self.made.get(index).unwrap_or(0);
        let view = (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten();
        let Some(view) = view else {
            // Not a view of ours (never written, or of a resource the
            // title released): nothing to read.
            if shown != 0 {
                self.quick_is(index, 0);
                self.made.set(index, 0);
                self.make_null(index);
                let _ = self.note_buffer_with(index, None, false, note_change);
            } else if for_draw {
                // Left for later and stale since: out of the sets and the stride table.
                let _ = self.note_buffer_with(index, None, false, note_change);
            }
            return None;
        };
        if shown != key {
            // Views of other textures in the memory this one describes
            // are stale: their host slots read nothing from here on, and
            // let go of the host copies they held.
            // (When this slot's lock is let go: a lock at a time.)
            let stale = self.note_buffer_with(index, Some(&view), for_draw, note_change);
            // A view of a texture object that has no host copy yet waits
            // for it, as buffer views wait for a draw: the slot is made
            // when the texture is first used (`super::make_waiting`), or
            // here when a draw reads the slot through a table.
            let waiting = if for_draw { None } else { view.waiting_texture() };
            if let Some(texture) = waiting {
                super::wait_for(texture, handle);
            }
            let later = !for_draw && (view.is_buffer() || waiting.is_some());
            // Another view of the placed texture the slot shows already (a
            // title that streams a texture in writes its view again with
            // more mips each time some arrive): the slot goes on showing
            // the old view until a draw or the texture pass makes the new
            // one and uploads what it shows. Made null here, the texture
            // read as nothing for as long as it waited in the queue, every
            // time it got sharper.
            if later
                && keep_views()
                && let Some(old) = view_at(shown as u32, (shown >> 32) as u32)
            {
                let kin = kin(&old, &view);
                if kin == Kin::Same {
                    KEPT_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    drop(held);
                    self.unmake_stale(index, stale);
                    return Some(view);
                }
                // And of another texture that can stand for it
                // ([`keep_shown`]): black, then grey for a frame or two is
                // what popped.
                if is_texture_view(&old) {
                    // Moved while the card has no room, or another of its
                    // shape: kept while its copy stays as it is
                    // ([`HostHeap::keep_safely`]).
                    let kept = crate::resource::room_lately() && kin.kept(keep_shown()) && va_reuse::stands_in(kin, &old, &view)
                        || self.keep_safely(index, kin, (shown, &old), (key, &view), handle);
                    rewritten(kin, kept);
                    if kept {
                        // Until the texture pass makes the new one, which
                        // may not be soon ([`HOLDING`]). (Not one of
                        // another size: the same texture streamed, whose
                        // smaller one may stand for it while the card is
                        // full.)
                        if matches!(kin, Kin::Moved | Kin::Other) {
                            self.hold(index, handle, key);
                        }
                        drop(held);
                        self.unmake_stale(index, stale);
                        return Some(view);
                    }
                }
            }
            // A texture made while lists sent before it may still run: those
            // read this slot by index, and must not find it ([`show_new_later`]).
            // The slot shows what it showed (or the neutral texture), and the
            // new view when they have all run.
            if !later
                && !self.sampler
                && show_new_later()
                && is_texture_view(&view)
                && let Some(after) = begun_before(&view)
            {
                // Asked again (each draw that reads the slot, each pass)
                // while it waits: nothing more to do.
                let own = (std::ptr::from_ref(self) as usize, index, key);
                if !NEW_PENDING.lock().unwrap_or_else(|e| e.into_inner()).insert(own) {
                    drop(held);
                    self.unmake_stale(index, stale);
                    return Some(view);
                }
                let old = view_at(shown as u32, (shown >> 32) as u32);
                let kept = old.is_some_and(|old| match kin(&old, &view) {
                    Kin::Same => true,
                    kin => {
                        kin.kept(keep_shown()) && va_reuse::stands_in(kin, &old, &view)
                            || self.keep_safely(index, kin, (shown, &old), (key, &view), handle)
                    }
                });
                if shown == 0 || !kept {
                    #[cfg(feature = "diagnostics")]
                    note_before(index, shown, "neutral, new texture");
                    self.quick_is(index, 0);
                    self.made.set(index, 0);
                    let kept = neutral_for(&view, self.at(index));
                    self.put(index);
                    self.clear_twin(index);
                    self.keep(index, kept);
                }
                let late = Some(crate::frame::current());
                let flip = Flip { after, heap: std::ptr::from_ref(self) as usize, index, handle, key, late, asked: crate::host::now_ms(), ran: true };
                FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(flip);
                NEW_LATER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                drop(held);
                self.unmake_stale(index, stale);
                return Some(view);
            }
            #[cfg(feature = "diagnostics")]
            if !self.sampler && is_texture_view(&view) {
                note_before(index, shown, if later { "null, waits" } else { "at once" });
            }
            self.quick_is(index, 0);
            self.made.set(index, if later { 0 } else { key });
            let kept = if later {
                None
            } else if !self.sampler && sampler_views::left_out(&view, self.at(index)) {
                Some(None)
            } else if !for_draw && !self.sampler {
                // (The heaps' records and the title's calls: `VICTORY_SYNC_VIEW_CACHE`.)
                make_twinned_cached(&view, self.at(index), self.twin(index))
            } else {
                make_twinned(&view, self.at(index), self.twin(index))
            };
            let bias = take_twin_bias();
            // A slot that waits (or that the host cannot make) reads the
            // neutral grey of its kind, not black: tshadofr/Leila aa1c8154b
            // (`VICTORY_WAIT_GREY`).
            let stand_in = if kept.is_none() && !self.sampler {
                if wait_grey() {
                    neutral_for(&view, self.at(index))
                } else {
                    null_for(&view, self.at(index));
                    None
                }
            } else {
                None
            };
            if kept.is_some() || !self.sampler {
                self.put(index);
            }
            self.twin_made(index, kept.is_some() && twinned(&view));
            if kept.is_some() && bias != 0 {
                // (`note_buffer` wrote the word without it.)
                // From ProjectLeonida/mandy 1bb188cf5
                self.set_twin_bias_bits(index, bias);
            }
            self.keep(index, kept.flatten().or(stand_in));
            self.quick_is(index, if later { 0 } else { key });
            drop(held);
            self.unmake_stale(index, stale);
        }
        Some(view)
    }

    /// Whether slot `index` was made from no record: what [`HostHeap::mirror`]
    /// would find before it did nothing for one that holds no view.
    pub(crate) fn shows_none(&self, index: u32) -> bool {
        self.made.get(index).unwrap_or(0) == 0
    }

    /// The record key (generation << 32 | entry) slot `index` is made from
    /// and stays so, as [`HostHeap::mirror`]'s quick answer goes by it; `None`
    /// without that answer (`VICTORY_QUICK_MIRROR=0`) or past the heap. While
    /// it is the key of the record the title has at the slot, and that record
    /// still names a view, `mirror` of it does nothing but return the view
    /// (`crate::draw`'s tables memo).
    pub(crate) fn quick_key(&self, index: u32) -> Option<u64> {
        if !quick_mirror() {
            return None;
        }
        self.quick.get(index as usize).map(|k| k.load(std::sync::atomic::Ordering::Acquire))
    }

    /// Slot `index` is made from record `key` and stays so (0: not). Under
    /// the lock of `made`.
    fn quick_is(&self, index: u32, key: u64) {
        if let Some(quick) = self.quick.get(index as usize) {
            quick.store(key, std::sync::atomic::Ordering::Release);
        }
    }

    /// Whether slot `index` is backed by a made host descriptor (tests).
    #[cfg(test)]
    pub(crate) fn made(&self, index: u32) -> bool {
        self.made.get(index).is_some_and(|key| key != 0)
    }

    /// Whether host slot `index` shows `buffer`; `None` if it shows no
    /// resource (diagnostics: a buffer view's slot must show the host copy
    /// that is brought up to date for it).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn shows(&self, index: u32, buffer: &ID3D12Resource) -> Option<bool> {
        let shown = self.kept_in(index)?;
        Some(windows::core::Interface::as_raw(&shown) == windows::core::Interface::as_raw(buffer))
    }

    /// What the queue of textures picked by index knows of title slot
    /// `index` at `frame`, in a few words (diagnostics).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn texture_slot_state(&self, index: u32, frame: u64) -> String {
        let textures = self.textures.of(index);
        match textures.slots.get(&index) {
            None => "not queued".into(),
            Some(w) => format!(
                "queued due={} written@{} looks={} part_mapped={} recheck={}",
                if w.due <= frame { "now".to_string() } else { format!("@{}", w.due) },
                w.written,
                w.looks,
                w.mapped,
                w.checked.2 != 0
            ),
        }
    }

    /// The view host slot `index` was made from, in a few words, with the
    /// title and host addresses of a buffer view (diagnostics). "null" for
    /// a slot never made or left null.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn describe_slot(&self, index: u32) -> Option<String> {
        let key = self.made.get(index)?;
        if key == 0 {
            return Some("null".into());
        }
        let view = view_at(key as u32, (key >> 32) as u32)?;
        let mut text: String = format!("{view:?}").chars().take(120).collect();
        if let Some((address, len)) = buffer_range(&view) {
            let host = crate::shadow::find(address, len.max(1)).map(|s| s.gpu(address));
            text.push_str(&format!(" title {address:#x}+{len:#x} host {host:#x?}"));
        }
        Some(text)
    }
}

/// Whether the heap's buffer pass leaves out of the next pass's slots those
/// it found changed and took itself ([`HostHeap::mirror_for_pass`]):
/// `VICTORY_PASS_NO_REMARK=1` (off by default: a slot whose buffer had no
/// host copy yet is then looked at again only by the pass over all slots).
/// From ReTerryDavis/ReVIctory 925ac0a32.
fn pass_no_remark() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_PASS_NO_REMARK"))
}

/// Slots of this thread's own in heaps the card does not see, two of views
/// and two of samplers (`which` 0 or 1): descriptors are made there and
/// copied whole into the heaps it does see. Made in place they are seen half
/// written: an RX 7900 XTX saw a texture of no size in 4 % of its reads of
/// slots whose views a thread made over and over (the driver clears the
/// descriptor and fills it step by step), and none in 8,500 million with the
/// same descriptors copied, three times as fast
/// (`indirect::tests::descriptors_written_under_readers`). Title threads and
/// our passes rewrite slots while submissions run whose shaders pick them;
/// three device losses of 2026-11-25 (play-1125-0203, n02, n03) were reads of
/// memory no view names. `VICTORY_VIEW_COPY=0`: made in place, as before.
fn staged(sampler: bool, which: u32) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
    /// Threads at a time that have slots; more make views in place.
    const THREADS: u32 = 4096;
    struct Stage {
        starts: [usize; 2],
        steps: [usize; 2],
        _heaps: [ID3D12DescriptorHeap; 2],
    }
    // SAFETY: descriptor heaps are free-threaded; each thread has slots of
    // its own.
    unsafe impl Send for Stage {}
    // SAFETY: as above.
    unsafe impl Sync for Stage {}
    static STAGE: std::sync::OnceLock<Option<Stage>> = std::sync::OnceLock::new();
    /// Places given back, and how many were ever given out.
    static PLACES: Mutex<(Vec<u32>, u32)> = Mutex::new((Vec::new(), 0));
    struct Place(Option<u32>);
    impl Drop for Place {
        fn drop(&mut self) {
            if let Some(place) = self.0 {
                PLACES.lock().unwrap_or_else(|e| e.into_inner()).0.push(place);
            }
        }
    }
    thread_local! {
        static PLACE: Place = {
            let mut places = PLACES.lock().unwrap_or_else(|e| e.into_inner());
            Place(places.0.pop().or_else(|| {
                (places.1 < THREADS).then(|| {
                    places.1 += 1;
                    places.1 - 1
                })
            }))
        };
    }
    let stage = STAGE
        .get_or_init(|| {
            if std::env::var_os("VICTORY_VIEW_COPY").is_some_and(|v| v == "0") {
                return None;
            }
            let host = host()?;
            let make = |kind: D3D12_DESCRIPTOR_HEAP_TYPE| -> Option<ID3D12DescriptorHeap> {
                // SAFETY: plain heap creation.
                unsafe {
                    host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: 2 * THREADS,
                        ..Default::default()
                    })
                }
                .inspect_err(|e| tracing::warn!(error = %e, "no heap to make views in: they are made in place"))
                .ok()
            };
            let kinds = [D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER];
            let heaps = [make(kinds[0])?, make(kinds[1])?];
            // SAFETY: live heaps, plain queries.
            let (starts, steps) = unsafe {
                (
                    [0, 1].map(|i: usize| heaps[i].GetCPUDescriptorHandleForHeapStart().ptr),
                    kinds.map(|kind| host.device.GetDescriptorHandleIncrementSize(kind) as usize),
                )
            };
            Some(Stage { starts, steps, _heaps: heaps })
        })
        .as_ref()?;
    // (A thread that is ending has none any more.)
    let place = PLACE.try_with(|p| p.0).ok().flatten()?;
    let kind = usize::from(sampler);
    Some(D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: stage.starts[kind] + (2 * place + which) as usize * stage.steps[kind],
    })
}

/// Logs `what` the first time it happens.
macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A view description from its words, with the format as the host has it.
fn srv_desc(words: &[u32; 10]) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>()
            .read_unaligned()
    }
}

fn uav_desc(words: &[u32; 10]) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_UNORDERED_ACCESS_VIEW_DESC>()
            .read_unaligned()
    }
}

/// A buffer view of title memory at `address` on its host copy: the first
/// element moves by the copy's offset.
/// Bytes per element of a buffer view.
fn element_size(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> u64 {
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    }
}

/// The title memory a buffer shader or unordered access view reads: its
/// address and length.
pub(crate) fn buffer_range(view: &View) -> Option<(u64, u64)> {
    let (base, words): (u64, &[u32; 10]) = match view {
        View::Shader(r, Some(desc)) => (
            crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64,
            desc,
        ),
        View::Placed(false, resource, desc) if resource[0] == 1 => (
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            desc[..10].try_into().ok()?,
        ),
        View::Unordered(r, _, Some(desc)) => {
            let base = crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64;
            return unordered_range(base, desc);
        }
        View::Placed(true, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            return unordered_range(base, desc[..10].try_into().ok()?);
        }
        _ => return None,
    };
    let desc = srv_desc(words);
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The address a shader finds in a descriptor of title memory: where a
/// buffer view starts, or the ray-tracing structure of a structure's view
/// (no resource: the view's description holds the address, and the shader
/// walks the structure from there itself).
pub(crate) fn view_address(view: &View) -> Option<u64> {
    const STRUCTURE: u32 = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
    // From trustno1-coder/VIctory-NVIDIA a26579867: a placed structure view
    // holds its address in words 4-5 too, and none (0) is no address
    // (`VICTORY_PLACED_STRUCTURES=0`: as before, shader views alone).
    let placed = crate::toggled!("VICTORY_PLACED_STRUCTURES");
    let words = match view {
        View::Shader(_, Some(desc)) => Some(&desc[..]),
        View::Placed(false, _, desc) if placed => Some(&desc[..10]),
        _ => None,
    };
    if let Some(w) = words
        && w[1] == STRUCTURE
    {
        let at = u64::from(w[4]) | u64::from(w[5]) << 32;
        return (at != 0 || !placed).then_some(at);
    }
    buffer_range(view).map(|range| range.0)
}

/// Enters the title address of `view` (0 for none, or a view that is no
/// buffer's or structure's) at title slot `index` of the view addresses
/// after the strides in the mapping at `data`
/// (`victory_shader::emit::VIEW_ADDRESSES`): shaders that pick a view at a
/// computed index and read its address as a pointer read it there.
fn write_view_address(mirror: &view_mirror::Mirror, data: usize, index: u32, view: Option<&View>) {
    if index >= victory_shader::emit::SLOT_STRIDES_COUNT {
        return;
    }
    // (Inside the mapping, `SLOT_STRIDES_BYTES`; shaders read it while we
    // write: each dword is one the slot had or has.)
    mirror.address(data, index, view.and_then(view_address).unwrap_or(0));
}

/// The title memory the host slot of buffer view `view` is made on
/// (address, bytes): the whole buffer the view is of, which is what
/// [`make`] finds the host copy by. [`buffer_range`] is the part of it the
/// view reads.
pub(crate) fn buffer_extent(view: &View) -> Option<(u64, u64)> {
    match view {
        View::Shader(r, Some(_)) | View::Unordered(r, _, Some(_)) => {
            let (data, len) = crate::resource::buffer_bytes(*r as crate::object::This)?;
            Some((data as u64, len))
        }
        View::Placed(_, resource, desc) if resource[0] == 1 => Some((
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            u64::from(resource[4]) | u64::from(resource[5]) << 32,
        )),
        _ => None,
    }
}

/// Whether a buffer view is brought up to date in the host copy its slot
/// shows ([`buffer_copy`]). On by default; `VICTORY_VIEW_EXTENT=0` looks the
/// copy up by the view's range alone, as before.
fn view_extent() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_EXTENT").is_none_or(|v| v != "0"))
}

/// The host copy buffer view `view` reads, and the title range (address,
/// bytes) it reads there; `None` for other views and empty ranges.
///
/// The copy is the one the view's slot shows: [`make`] finds it by the
/// whole buffer the view is of ([`buffer_extent`]). Looked up by the range
/// the view reads, as it was, the copy is another one wherever the two
/// lookups differ: for memory outside buffer objects, a view of a part of a
/// buffer that crosses a window line (the buffer's window is two cells, the
/// part's one), and for buffer objects, a part that also lies in a smaller
/// buffer object. The slot then showed a copy nothing brought up to date,
/// and what shaders wrote through it was looked for in the other copy.
pub(crate) fn buffer_copy(view: &View) -> Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> {
    // Of a constant buffer view, only a copy of its own bytes
    // ([`constant_home`]): nothing else brings that one up to date.
    // From ScarlettPort f20a46c7f.
    if let &View::Constant(address, size) = view {
        if address == 0 || crate::port_cbv::on() || !cbv_exact() {
            return None;
        }
        let (home, _) = constant_home(address, size)?;
        let own = home.span() == (address, constant_own_bytes(size));
        return own.then(|| (home, address, constant_own_bytes(size)));
    }
    let (address, len) = buffer_range(view)?;
    if len == 0 {
        return None;
    }
    if view_extent()
        && let Some((base, width)) = buffer_extent(view)
        // (The console is lax: a view may begin past its buffer's end.)
        && address >= base
        && address - base < width.max(1)
        && let Some(shadow) = crate::shadow::find(base, width)
    {
        return Some((view_home(shadow, address, len, view_elements(view)?), address, len));
    }
    let shadow = crate::shadow::find(address, len)?;
    Some((view_home(shadow, address, len, view_elements(view)?), address, len))
}

/// [`buffer_range`] of an unordered access view of memory at `base`.
fn unordered_range(base: u64, words: &[u32; 10]) -> Option<(u64, u64)> {
    let desc = uav_desc(words);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32)?.0
    };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The host resource a slot made by [`make`] views, if any.
type Kept = Option<ID3D12Resource>;

/// A structured buffer view (`first`, `count` elements of `stride` bytes,
/// `offset` bytes into its host copy) as a raw view of the same bytes:
/// its first dword and its dwords. Translated shaders read untyped buffers
/// as raw bytes at `element * stride + offset` (the stride from the
/// used-resource entry, or from the table by heap slot for a buffer picked
/// by index), and a raw read through a structured view gives zeros on
/// NVIDIA (reported upstream with PR #193; structured reads through raw
/// views were right there). So the host's view is raw whenever it can be:
/// the bytes must start on 16 (the host's raw view alignment) and be whole
/// dwords. A view that cannot stays structured.
fn raw_window(offset: u64, first: u64, count: u32, stride: u32) -> Option<(u64, u32)> {
    if stride == 0 {
        return None;
    }
    let start = first.checked_mul(u64::from(stride))?.checked_add(offset)?;
    let bytes = u64::from(count) * u64::from(stride);
    (start % 16 == 0 && bytes % 4 == 0)
        .then(|| u32::try_from(bytes / 4).ok().map(|dwords| (start / 4, dwords)))
        .flatten()
}

/// Whether the host accepts a buffer view with these fields of a buffer of
/// `width` bytes. It removes the device for one it does not (view creation
/// returns nothing), and the console is laxer: the title's heap holds
/// views past their memory's end, of no elements, of typeless formats
/// without the raw flag, with strides the host has no structured buffers
/// for. Since every buffer view of the heap is made for shaders that pick
/// them by index, one such view ended the run (2026-11-24, run 10).
fn buffer_view_ok(format: DXGI_FORMAT, first: u64, count: u32, stride: u32, raw: bool, width: u64) -> bool {
    use crate::resource::family;
    let f = format.0 as u32;
    let element = if raw {
        // raw: R32 typeless, counted in dwords, starting on 16 bytes
        if format != DXGI_FORMAT_R32_TYPELESS || stride != 0 || !first.is_multiple_of(4) {
            return false;
        }
        4
    } else if stride > 0 {
        // structured: no format, a stride the host takes
        if format != DXGI_FORMAT_UNKNOWN || stride > 2048 || !stride.is_multiple_of(4) {
            return false;
        }
        u64::from(stride)
    } else {
        // typed: a format with a size that is not typeless
        let typeless = family(f) == f && family(f + 1) == f;
        match crate::resource::element(f) {
            Some((bytes, 1)) if f != 0 && !typeless && bytes > 0 => bytes,
            _ => return false,
        }
    };
    count > 0
        && first
            .checked_add(u64::from(count))
            .and_then(|end| end.checked_mul(element))
            .is_some_and(|end| end <= width)
}

/// Raw twins ([`raw_twins`]) made since the last frame line, and those of them that
/// do not begin on 16 bytes, as a raw view must ([`move_raw`]), and those of
/// these that could not be moved there (null), and those of these kept from
/// the 16 bytes before them with a bias instead ([`settle_twin`]).
pub(crate) static TWINS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

thread_local! {
    /// The bias of the raw twin this thread made last
    /// (`victory_shader::emit::VIEW_BIAS_MASK`; 0: none, or it begins with
    /// its view): set by [`settle_twin`], taken by the maker of the slot with
    /// [`take_twin_bias`]. (Plain data: no destructor.)
    // From ProjectLeonida/mandy 1bb188cf5
    static TWIN_BIAS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// [`TWIN_BIAS`], cleared.
fn take_twin_bias() -> u32 {
    TWIN_BIAS.with(|b| b.replace(0))
}

/// The stride word `word` of a slot whose twin begins `bias` bytes before
/// its view (`victory_shader::emit::VIEW_BIAS_MASK`).
// From ProjectLeonida/mandy 1bb188cf5
fn with_twin_bias(word: u32, bias: u32) -> u32 {
    use victory_shader::emit::{VIEW_BIAS_MASK, VIEW_BIAS_SHIFT};
    (word & !VIEW_BIAS_MASK) | ((bias << VIEW_BIAS_SHIFT) & VIEW_BIAS_MASK)
}

/// For a raw twin at `twin` showing from `start` (GPU address) `bytes`,
/// `by` bytes before its view ([`twin_window`]): moved to the view
/// ([`move_raw`]) where it can be, else, while translated shaders add a
/// twin's bias (`victory_shader::emit::twin_bias`, [`decide_twin_bias`]),
/// kept with one, else made null (it read zeros: the vegetation's data on
/// a card whose CPU descriptors hold no hardware descriptor).
// From ProjectLeonida/mandy 1bb188cf5
fn settle_twin(twin: D3D12_CPU_DESCRIPTOR_HANDLE, start: u64, bytes: u32, by: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    if by == 0 || (is_cpu_staged_slot(twin, exact_raw_twins()) && move_raw(twin, start, bytes, by)) {
        return;
    }
    if victory_shader::emit::twin_bias() && by < 16 && by < bytes {
        TWINS[3].fetch_add(1, Relaxed);
        TWIN_BIAS.with(|b| b.set(by));
    } else {
        TWINS[2].fetch_add(1, Relaxed);
        null_buffer_view(twin);
    }
}

/// What `VICTORY_TWIN_BIAS` makes of a host whose raw twins in list slots
/// are moved in place ([`exact_raw_twins`]) and whose CPU descriptors are
/// ones [`move_raw`] can change (`movable`): `=0` off (twins off 16 bytes
/// null where they cannot be moved, as before), `=1` (any other value) on,
/// unset on where they could not all be moved.
// From ProjectLeonida/mandy 1bb188cf5 (there always on, `LEONIDA_TWIN_BIAS`).
fn twin_bias_wanted(set: Option<&std::ffi::OsStr>, exact: bool, movable: bool) -> bool {
    match set {
        Some(v) => v != "0",
        None => !(exact && movable),
    }
}

/// Says whether translated shaders add a raw twin's bias
/// (`victory_shader::emit::set_twin_bias`, [`twin_bias_wanted`]): asks
/// `device` whether a raw view's descriptor made in a heap the card does not
/// see is the address and bytes [`move_raw`] looks for (on an RX 6800 with
/// driver 32.0.21030.2001, mandy found host pointers there, and every twin
/// off 16 bytes went null). Before any translation; after [`set_amd`].
pub(crate) fn decide_twin_bias(device: &ID3D12Device) {
    let movable = raw_views_movable(device);
    let set = std::env::var_os("VICTORY_TWIN_BIAS");
    let on = twin_bias_wanted(set.as_deref(), exact_raw_twins(), movable);
    victory_shader::emit::set_twin_bias(on);
    tracing::info!(
        on,
        movable,
        exact = exact_raw_twins(),
        "raw twins off 16 bytes: kept with a bias shaders add where they cannot be moved (VICTORY_TWIN_BIAS=0: null, =1: on; unset: on unless they all can be moved)"
    );
}

/// Whether a raw buffer view made in a heap the card does not see holds its
/// GPU address and bytes where [`move_raw`] looks for them.
fn raw_views_movable(device: &ID3D12Device) -> bool {
    const BYTES: u64 = 4096;
    // SAFETY: plain creations; the descriptor read is of our own heap's
    // first slot, which lives while `heap` does.
    unsafe {
        let Ok(heap) = device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 1,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            NodeMask: 0,
        }) else {
            return false;
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let made = device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: BYTES,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            },
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut buffer,
        );
        let (Ok(()), Some(buffer)) = (made, buffer) else {
            return false;
        };
        let at = heap.GetCPUDescriptorHandleForHeapStart();
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV { FirstElement: 4, NumElements: 100, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW },
            },
        };
        device.CreateShaderResourceView(&buffer, Some(&desc), at);
        raw_view_is_where(at, buffer.GetGPUVirtualAddress() + 16, 400)
    }
}

/// Whether the descriptor at `at` is a raw view of `bytes` from `start` as
/// [`move_raw`] reads one (address, then bytes).
fn raw_view_is_where(at: D3D12_CPU_DESCRIPTOR_HANDLE, start: u64, bytes: u32) -> bool {
    let mut words = [0u8; 16];
    if !crate::host::read_into(at.ptr as *const u8, &mut words) {
        return false;
    }
    let word = |i: usize| u32::from_le_bytes([words[4 * i], words[4 * i + 1], words[4 * i + 2], words[4 * i + 3]]);
    (u64::from(word(0)) | u64::from(word(1)) << 32) == start && word(2) == bytes && start >> 48 == 0
}

/// Whether the host card is AMD's ([`set_amd`]), for [`exact_raw_twins`].
static AMD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Says whether the host card is AMD's (PCI vendor 0x1002), when its device is made.
pub(crate) fn set_amd(on: bool) {
    AMD.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether a raw twin that does not begin on 16 bytes, made in one of this
/// thread's list slots ([`ListViews`]), is moved to its own first byte
/// ([`move_raw`]) as one made in its staged slot is, instead of left null.
/// `VICTORY_EXACT_RAW_TWINS=1`: on any card; `=0`: off; unset: on AMD's
/// alone, whose descriptors `move_raw` knows (on NVIDIA it refuses them and
/// the twin stays null all the same).
///
/// Null, the twin reads zeros: the trees' culling (`CS_Tree_BatchCull`) read
/// an empty batch list whenever its list began off 16 bytes, and trees,
/// palms and fences dropped out for frames on AMD cards. Our runs made 540
/// to 620 such null twins a frame (r6c, RX 9070 XT, "raw twins of buffer
/// views" line), against some 30 moved in the staged slot.
// From voidopcode/vilocity 9b29c08c9 (after crossducking/RAZDA4A-XEN 75333d7b).
fn exact_raw_twins() -> bool {
    static SET: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    SET.get_or_init(|| std::env::var_os("VICTORY_EXACT_RAW_TWINS").map(|v| v != "0"))
        .unwrap_or_else(|| AMD.load(std::sync::atomic::Ordering::Relaxed))
}

/// Whether `at` is a slot of this thread's own in a heap the card does not
/// see, where [`move_raw`] may change a descriptor: its staged one
/// ([`staged`]), or with `exact` ([`exact_raw_twins`]) one of its list slots.
// From voidopcode/vilocity 9b29c08c9 (after crossducking/RAZDA4A-XEN 75333d7b).
fn is_cpu_staged_slot(at: D3D12_CPU_DESCRIPTOR_HANDLE, exact: bool) -> bool {
    if staged(false, 1).is_some_and(|s| s.ptr == at.ptr) {
        return true;
    }
    let (start, end) = LIST_VIEWS_RANGE.with(std::cell::Cell::get);
    exact && start != 0 && (start..end).contains(&at.ptr)
}

/// Moves the raw view at `at`, a slot of our heaps the card does not see,
/// which shows `bytes` from `start` on (GPU address), `by` bytes on: for a
/// twin whose view begins between two multiples of 16, where the host makes
/// no raw view. An AMD descriptor of a raw buffer is its address (48 bits),
/// its bytes and flags; only one that says just that is changed, and only
/// where what the handle points at is the descriptor. False: not moved.
pub(crate) fn move_raw(at: D3D12_CPU_DESCRIPTOR_HANDLE, start: u64, bytes: u32, by: u32) -> bool {
    // (Off dwords too, as the typed view it stands for begins there: a view
    // of 16 bit values at an odd one.)
    if by >= bytes {
        return false;
    }
    let mut words = [0u8; 16];
    if !crate::host::read_into(at.ptr as *const u8, &mut words) {
        return false;
    }
    let word = |i: usize| u32::from_le_bytes([words[4 * i], words[4 * i + 1], words[4 * i + 2], words[4 * i + 3]]);
    let address = u64::from(word(0)) | u64::from(word(1)) << 32;
    if address != start || word(2) != bytes || start >> 48 != 0 {
        return false;
    }
    let moved = start + u64::from(by);
    // SAFETY: this thread's own slot (it has slots of its own: the caller
    // asks only for those), read just now.
    unsafe {
        let words = at.ptr as *mut u32;
        words.write(moved as u32);
        words.add(1).write((moved >> 32) as u32);
        words.add(2).write(bytes - by);
    }
    true
}

/// The bytes a buffer view the host takes ([`buffer_view_ok`]) shows as a raw
/// view (first dword, dwords, and the bytes past that dword it begins: a raw
/// view begins on 16 bytes); of a buffer of `width` bytes.
fn twin_window(format: DXGI_FORMAT, first: u64, count: u32, stride: u32, raw: bool, width: u64) -> Option<(u64, u32, u32)> {
    use std::sync::atomic::Ordering::Relaxed;
    TWINS[0].fetch_add(1, Relaxed);
    let element = if raw {
        4
    } else if stride > 0 {
        u64::from(stride)
    } else {
        crate::resource::element(format.0 as u32).map_or(0, |(bytes, _)| bytes)
    };
    let (start, end) = (first * element, ((first + u64::from(count)) * element).next_multiple_of(4));
    let end = end.min(width & !3);
    let from = start & !15;
    if end <= start {
        return None;
    }
    let dwords = u32::try_from((end - from) / 4).ok()?;
    if from != start {
        TWINS[1].fetch_add(1, Relaxed);
    }
    Some((from / 4, dwords, (start - from) as u32))
}

fn buffer_srv(
    address: u64,
    len: u64,
    mut desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
) -> Option<Kept> {
    let mut shadow = crate::shadow::find(address, len)?;
    let mut offset = shadow.offset(address);
    let unit = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let own = unsafe { &mut desc.Anonymous.Buffer };
    let start = address + own.FirstElement * unit;
    let kind = (own.StructureByteStride, own.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0, desc.Format.0 as u32);
    let home = view_home(shadow.clone(), start, u64::from(own.NumElements) * unit, kind);
    if !std::sync::Arc::ptr_eq(&home, &shadow) {
        // Its own bytes: it begins where they do.
        (shadow, offset) = (home, 0);
        own.FirstElement = 0;
    }
    // A structured view as a raw view of the same bytes (see `raw_window`).
    // SAFETY: a buffer view's union member.
    let structured = unsafe { desc.Anonymous.Buffer };
    let window = (desc.Format == DXGI_FORMAT_UNKNOWN)
        .then(|| raw_window(offset, structured.FirstElement, structured.NumElements, structured.StructureByteStride))
        .flatten();
    if let Some((first, count)) = window {
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
        desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
            FirstElement: first,
            NumElements: count,
            StructureByteStride: 0,
            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
        };
    }
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    if window.is_none() {
        if element == 0 || offset % element != 0 {
            once!(
                offset,
                element,
                "buffer view not on an element of its host copy"
            );
            return None;
        }
        buffer.FirstElement += offset / element;
    }
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    let width = shadow.width();
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "buffer view the host would refuse left null"
        );
        return None;
    }
    // The console has no component mapping; one the host does not know is the default's.
    if desc.Shader4ComponentMapping != D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING {
        desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    }
    let host = host()?;
    // SAFETY: a live buffer and a slot of our heap.
    unsafe {
        host.device
            .CreateShaderResourceView(&shadow.buffer, Some(&desc), at)
    };
    if let Some(twin) = twin {
        let window = twin_window(desc.Format, first, count, stride, raw, width);
        if let Some((first, count, by)) = window {
            desc.Format = DXGI_FORMAT_R32_TYPELESS;
            desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
                FirstElement: first,
                NumElements: count,
                StructureByteStride: 0,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
            };
            // SAFETY: a live buffer and a slot of our heap.
            let start = unsafe {
                host.device
                    .CreateShaderResourceView(&shadow.buffer, Some(&desc), twin);
                shadow.buffer.GetGPUVirtualAddress() + first * 4
            };
            // From ProjectLeonida/mandy 1bb188cf5
            settle_twin(twin, start, count.saturating_mul(4), by);
        } else {
            null_buffer_view(twin);
        }
    }
    Some(Some(shadow.buffer.clone()))
}

/// An unordered access view of title buffer memory at `address` (`len`
/// bytes) on its host copy, as [`buffer_srv`]; false if the copy cannot be
/// written by shaders (upload memory).
/// shortcut: what shaders write stays in the host copy; title memory (and
/// so the CPU, and copies run on the CPU) does not see it.
fn buffer_uav(
    address: u64,
    len: u64,
    mut desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
) -> Option<Kept> {
    let mut shadow = crate::shadow::find(address, len)?;
    let unit = {
        // SAFETY: a buffer view's union member.
        let b = unsafe { desc.Anonymous.Buffer };
        if b.StructureByteStride > 0 {
            u64::from(b.StructureByteStride)
        } else if b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
            4
        } else {
            crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
        }
    };
    // SAFETY: a buffer view's union member.
    let own = unsafe { &mut desc.Anonymous.Buffer };
    let start = address + own.FirstElement * unit;
    let kind = (own.StructureByteStride, own.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0, desc.Format.0 as u32);
    let home = view_home(shadow.clone(), start, u64::from(own.NumElements) * unit, kind);
    let mut address = address;
    if !std::sync::Arc::ptr_eq(&home, &shadow) {
        // Its own bytes: it begins where they do.
        (shadow, address) = (home, start);
        own.FirstElement = 0;
    }
    // SAFETY: a live buffer.
    let flags = unsafe { shadow.buffer.GetDesc() }.Flags;
    if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
        once!("unordered access to a buffer whose host copy shaders cannot write");
        return None;
    }
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    };
    let offset = shadow.offset(address);
    // A structured view as a raw view of the same bytes (see `raw_window`).
    let window = (desc.Format == DXGI_FORMAT_UNKNOWN)
        .then(|| raw_window(offset, buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride))
        .flatten();
    if let Some((first, count)) = window {
        buffer.FirstElement = first;
        buffer.NumElements = count;
        buffer.StructureByteStride = 0;
        buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    } else {
        if element == 0 || offset % element != 0 {
            once!(offset, element, "unordered buffer view not on an element of its host copy");
            return None;
        }
        buffer.FirstElement += offset / element;
    }
    buffer.CounterOffsetInBytes = 0;
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
    if window.is_some() {
        // (Left out at first: every structured unordered access view was then
        // refused by `buffer_view_ok` and left null, runs 15 and 16.)
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
    }
    // SAFETY: a live buffer.
    let width = unsafe { shadow.buffer.GetDesc() }.Width;
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "unordered buffer view the host would refuse left null"
        );
        return None;
    }
    let host = host()?;
    // SAFETY: a live buffer and a slot of our heap.
    unsafe {
        host.device
            .CreateUnorderedAccessView(&shadow.buffer, None::<&ID3D12Resource>, Some(&desc), at)
    };
    if let Some(twin) = twin {
        let window = twin_window(desc.Format, first, count, stride, raw, width);
        if let Some((first, count, by)) = window {
            desc.Format = DXGI_FORMAT_R32_TYPELESS;
            desc.Anonymous.Buffer = D3D12_BUFFER_UAV {
                FirstElement: first,
                NumElements: count,
                StructureByteStride: 0,
                CounterOffsetInBytes: 0,
                Flags: D3D12_BUFFER_UAV_FLAG_RAW,
            };
            // SAFETY: a live buffer and a slot of our heap.
            let start = unsafe {
                host.device
                    .CreateUnorderedAccessView(&shadow.buffer, None::<&ID3D12Resource>, Some(&desc), twin);
                shadow.buffer.GetGPUVirtualAddress() + first * 4
            };
            // From ProjectLeonida/mandy 1bb188cf5
            settle_twin(twin, start, count.saturating_mul(4), by);
        } else {
            null_buffer_view(twin);
        }
    }
    Some(Some(shadow.buffer.clone()))
}

/// Whether unordered views are checked against the host's typed store
/// support ([`typed_store`]): on unless `VICTORY_UAV_TYPED_STORE=0`.
fn uav_typed_store_check() -> bool {
    crate::toggled!("VICTORY_UAV_TYPED_STORE")
}

/// Whether the host can make a typed unordered view in `format` (its
/// format support says so), asked once per format.
/// From ITzNomadic/VIctory ea488a9f9 (#2462).
fn typed_store(format: u32) -> bool {
    static KNOWN: Mutex<Vec<(u32, bool)>> = Mutex::new(Vec::new());
    let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, ok)) = known.iter().find(|(f, _)| *f == format) {
        return ok;
    }
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: DXGI_FORMAT(format as i32),
        ..Default::default()
    };
    // No host: nothing is made either way; say yes so nothing changes.
    let ok = host().is_none_or(|h| {
        // SAFETY: a plain query into a struct of its size.
        unsafe {
            h.device.CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT,
                (&raw mut support).cast(),
                size_of_val(&support) as u32,
            )
        }
        .is_ok()
            && support.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0
    });
    known.push((format, ok));
    ok
}

/// Whether the host can make a shader (or unordered access) view of
/// `texture` in `format` (none: the texture's own). The console allows any
/// view; the host refuses (and removes the device for) views without the
/// resource's permission, of typed depth, and in another format than a
/// typed resource's. A view of a typed texture in another format of its
/// family takes the texture's format.
/// shortcut: such a view (sRGB of UNORM, say) reads without its
/// conversion; cast with castable formats if colors come out wrong.
fn fits(texture: &ID3D12Resource, mut format: Option<&mut DXGI_FORMAT>, unordered: bool) -> bool {
    use crate::resource::{DEPTH_FORMATS, family};
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let allowed = if unordered {
        d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
    } else {
        d.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 == 0
    };
    let own = d.Format.0 as u32;
    if !allowed || DEPTH_FORMATS.iter().any(|&(typed, _)| typed == own) {
        if unordered {
            crate::resource::DEPTH_UNORDERED[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        once!(
            unordered,
            format = own,
            flags = d.Flags.0,
            "view the host does not allow"
        );
        return false;
    }
    // Every family has more than one format, its typeless one first.
    let typeless = family(own) == own && family(own + 1) == own;
    if let Some(format) = format.as_deref_mut()
        && unordered
        && let Some(&(_, linear)) = crate::resource::SRGB
            .iter()
            .find(|&&(s, _)| s == format.0 as u32)
    {
        format.0 = linear as i32;
    }
    let view = format.as_ref().map_or(0, |f| f.0 as u32);
    // A typed unordered view in a format the host cannot store to
    // (B5G5R5A1_UNORM on NVIDIA) removes the device when made: the slot
    // stays null, its writes dropped. The format checked is the one the view
    // is made in: a typed texture's own (a view of its family takes it, as
    // below), a typeless one's the view's. `VICTORY_UAV_TYPED_STORE=0`: not
    // checked, as before. From ITzNomadic/VIctory ea488a9f9 (#2462).
    if unordered && !(view == 0 && typeless) && uav_typed_store_check() {
        let typed = if view == 0 || !typeless { own } else { view };
        if !typed_store(typed) {
            once!(view = typed, own, "an unordered view in a format the host cannot store");
            return false;
        }
    }
    if view == 0 {
        return !typeless;
    }
    // A view of a target whose format the host refuses, in the title's
    // format: in the stand-in the host copy has.
    if view != own && crate::resource::target_format(view) == own {
        if let Some(format) = format {
            *format = d.Format;
        }
        return true;
    }
    if family(view) != family(own) {
        once!(view, own, "view format of another family");
        return false;
    }
    if let Some(format) = format
        && !typeless
    {
        if view != own {
            srgb_typeless::other_format(view, own);
        }
        *format = d.Format;
    }
    true
}

/// The title's unordered access view of a depth texture, as a view of the
/// texture's colour twin `twin` ([`crate::resource::Twin`]): the same mip
/// and slices, in the colour format of the twin's family for a depth or
/// typeless format (R16_UNORM for 16-bit depth, R32_FLOAT for 32-bit; the
/// bits are the same). Without a description: mip 0 of every slice.
/// The twin of a stencil plane (R8) stands for the views of that plane
/// only, which become R8_UINT views of its one plane; `None` for a view of
/// the depth plane, which the twin does not stand for. The depth plane has
/// a twin of its own, viewed as a depth texture's without stencil: a view
/// in the format of the depth plane of a depth-stencil format (21, 46)
/// takes the twin's colour format too.
fn twin_uav(
    twin: &ID3D12Resource,
    desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
    // SAFETY: a live resource.
    let d = unsafe { twin.GetDesc() };
    let mut desc = desc.cloned().unwrap_or_else(|| {
        let mut all = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        if d.DepthOrArraySize > 1 {
            all.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            all.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: u32::from(d.DepthOrArraySize),
                ..Default::default()
            };
        }
        all
    });
    // A stencil plane's twin (R8 typeless, 60): the title's view is of the
    // stencil plane if it names plane 1 or a stencil view format (22, 47).
    if d.Format.0 == 60 {
        let mut plane = 0;
        match desc.ViewDimension {
            D3D12_UAV_DIMENSION_TEXTURE2D => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2D };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2D = view;
            }
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2DArray };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2DArray = view;
            }
            _ => {}
        }
        if plane != 1 && !matches!(desc.Format.0, 22 | 47) {
            return None;
        }
        desc.Format.0 = 62;
        return Some(desc);
    }
    // None, typeless and depth formats (R16: 0, 53, 55; R32: 0, 39, 40),
    // and those of a depth-stencil format's depth plane (19 to 21, 44 to
    // 46), for the twin of such a plane.
    desc.Format.0 = match (desc.Format.0, d.Format.0) {
        (0 | 53 | 55 | 19..=21 | 44..=46, 53) => 56,
        (0 | 39 | 40 | 19..=21 | 44..=46, 39) => 41,
        (other, _) => other,
    };
    Some(desc)
}

/// The bytes of the host's constant buffer view for a title's of `size`:
/// whole 256s, and at most the 64 KiB a shader can index. The host removes
/// the device for a larger view, and the title's heap holds such sizes in
/// slots it does not use.
fn constant_bytes(size: u32) -> u32 {
    const LARGEST: u32 = 64 << 10;
    size.min(LARGEST).next_multiple_of(256)
}

/// Renderer port 5 ([`crate::port_cbv`]): the constant buffer of `size` bytes
/// at `gpu` of `buffer` as a constant buffer view at `at` where it can be (on
/// 256 bytes; else a null one) and a raw view of its bytes at `twin`, which
/// translated shaders read. `false` (nothing made): not on 16 bytes.
fn constant_twinned(
    buffer: &ID3D12Resource,
    gpu: u64,
    size: u32,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
) -> bool {
    let Some(host) = host() else { return false };
    // SAFETY: a live buffer.
    let (base, width) = unsafe { (buffer.GetGPUVirtualAddress(), buffer.GetDesc().Width) };
    let Some(offset) = gpu.checked_sub(base).filter(|&o| o < width && crate::port_cbv::raw_ok(o)) else {
        return false;
    };
    let room = width - offset;
    let cbv = if gpu.is_multiple_of(256) && room >= 256 {
        D3D12_CONSTANT_BUFFER_VIEW_DESC {
            BufferLocation: gpu,
            SizeInBytes: constant_bytes(size).min((room & !255) as u32),
        }
    } else {
        D3D12_CONSTANT_BUFFER_VIEW_DESC::default()
    };
    let bytes = u64::from(constant_bytes(size)).min(room) & !3;
    // SAFETY: slots of our heaps; the ranges lie in the live buffer.
    unsafe {
        host.device.CreateConstantBufferView(Some(&cbv), at);
        if let Some(twin) = twin {
            let raw = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: offset / 4,
                        NumElements: (bytes / 4) as u32,
                        StructureByteStride: 0,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    },
                },
            };
            if bytes == 0 {
                null_buffer_view(twin);
            } else {
                host.device.CreateShaderResourceView(buffer, Some(&raw), twin);
            }
            crate::port_cbv::twinned();
        }
    }
    true
}

/// The title bytes a constant buffer view of `size` bytes gets a copy of
/// when it begins where no host one can ([`constant_home`]): those the host
/// view reads, at most 64 KiB ([`constant_bytes`] rounds that up to 256 and
/// the copy's buffer is as long, `crate::shadow::exact`).
/// From ScarlettPort f20a46c7f.
fn constant_own_bytes(size: u32) -> u64 {
    u64::from(size.min(64 << 10))
}

/// Whether a constant buffer view at `gpu` in a host copy begins where a host
/// one can: on 256 bytes (`D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT`).
/// The console's begin on 16.
/// From ScarlettPort f20a46c7f.
fn constant_placed(gpu: u64) -> bool {
    gpu.is_multiple_of(256)
}

/// The host copy and its GPU address the constant buffer view of `size` bytes
/// at title `address` is made on: its buffer's copy if the view begins on 256
/// bytes there, else a copy of the view's own bytes ([`crate::shadow::exact`],
/// as buffer views off their elements get), which begins on 256. Such a view
/// was left null ("constant buffer not 256-byte aligned on the host"), and
/// shaders read zeros. That copy is brought up to date when a draw reads the
/// slot ([`buffer_copy`]). `VICTORY_VIEW_BYTES=0` leaves these views null
/// again, with the buffer views off their elements.
/// From ScarlettPort f20a46c7f.
fn constant_home(address: u64, size: u32) -> Option<(std::sync::Arc<crate::shadow::Shadow>, u64)> {
    let shadow = crate::shadow::find(address, u64::from(size))?;
    let gpu = shadow.gpu(address);
    if constant_placed(gpu) {
        return Some((shadow, gpu));
    }
    let own = cbv_exact()
        .then(|| crate::shadow::exact(address, constant_own_bytes(size)))
        .flatten()
        .map(|own| {
            let gpu = own.gpu(address);
            (own, gpu)
        })
        .filter(|&(_, gpu)| constant_placed(gpu));
    if own.is_none() {
        once!(
            address = format_args!("{address:#x}"),
            size,
            "constant buffer not 256-byte aligned on the host, and no copy of its own bytes: left null (reads zeros)"
        );
    }
    own
}

/// Makes the host descriptor for `view` at `at`: the host resource it
/// views, or `None` if it cannot.
fn make(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<Kept> {
    make_twinned(view, at, None)
}

/// [`make`]; `twin`: where the raw twin of a buffer view goes
/// ([`raw_twins`]; a constant buffer's is the same view again, other views
/// have none).
fn make_twinned(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
) -> Option<Kept> {
    // (What a twin made here begins before its view by: [`take_twin_bias`].)
    // From ProjectLeonida/mandy 1bb188cf5
    let _ = take_twin_bias();
    let host = host()?;
    let device = &host.device;
    match view {
        &View::Constant(address, size) => {
            // A null description's view (`create_cbv`): the caller writes a
            // null view, with no window of title memory at 0 asked for.
            // From trustno1-coder/VIctory-NVIDIA 42fe996ec.
            if address == 0 && super::null_cbv() {
                return None;
            }
            if crate::port_cbv::on() {
                let shadow = crate::shadow::find(address, u64::from(size))?;
                let gpu = shadow.gpu(address);
                // Renderer port 5: shaders read constant buffers as raw bytes
                // through the twin; a constant buffer view there would be read
                // raw, with no end on AMD.
                return constant_twinned(&shadow.buffer, gpu, size, at, twin).then(|| Some(shadow.buffer.clone()));
            }
            // From ScarlettPort f20a46c7f: off 256 bytes, a copy of its own bytes.
            let (shadow, gpu) = constant_home(address, size)?;
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                BufferLocation: gpu,
                SizeInBytes: constant_bytes(size),
            };
            // SAFETY: slots of our heap; the range lies in the host copy.
            unsafe {
                device.CreateConstantBufferView(Some(&desc), at);
                if let Some(twin) = twin {
                    device.CreateConstantBufferView(Some(&desc), twin);
                }
            }
            Some(Some(shadow.buffer.clone()))
        }
        View::Shader(resource, desc) => {
            let resource = *resource as crate::object::This;
            if let Some(copy) = crate::resource::host_copy(resource) {
                let first = crate::resource::first_shown(resource);
                let prefilled = copy.prefilled.load(std::sync::atomic::Ordering::Relaxed);
                texture_srv(resource, &copy, desc, first, prefilled, at).then(|| Some(copy.texture.clone()))
            } else if let (Some((data, len)), Some(desc)) =
                (crate::resource::buffer_bytes(resource), desc)
            {
                buffer_srv(data as u64, len, srv_desc(desc), at, twin)
            } else {
                None
            }
        }
        View::Unordered(resource, _counter, desc) => {
            let resource = *resource as crate::object::This;
            let Some(texture) = crate::resource::host_resource(resource) else {
                return match (crate::resource::buffer_bytes(resource), desc) {
                    (Some((data, len)), Some(desc)) => {
                        buffer_uav(data as u64, len, uav_desc(desc), at, twin)
                    }
                    _ => None,
                };
            };
            // The first such views of depth textures are logged as the
            // title describes them (format, dimension, then mip, slices and
            // plane): they say which planes shaders write, and as what.
            if crate::resource::depth_and_unordered(resource) {
                static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 512 {
                    tracing::info!(
                        ?resource,
                        view = ?desc,
                        "unordered access view of a depth texture"
                    );
                }
            }
            let mut desc = desc.as_ref().map(uav_desc);
            // A depth texture's unordered access is its colour twin's: the
            // host gives a depth texture none.
            let twin = crate::resource::twin_resource(resource)
                .and_then(|twin| Some((twin, twin_uav(twin, desc.as_ref())?)))
                // A view of the depth plane of a texture with a stencil
                // plane: of that plane's own twin.
                .or_else(|| {
                    let twin = crate::resource::twin_plane_resource(resource)?;
                    Some((twin, twin_uav(twin, desc.as_ref())?))
                });
            let texture = match twin {
                Some((twin, view)) => {
                    desc = Some(view);
                    twin
                }
                None => texture,
            };
            if !fits(texture, desc.as_mut().map(|d| &mut d.Format), true) {
                return None;
            }
            // SAFETY: a live texture and a slot of our heap.
            unsafe {
                device.CreateUnorderedAccessView(
                    texture,
                    None::<&ID3D12Resource>,
                    desc.as_ref().map(std::ptr::from_ref),
                    at,
                )
            };
            Some(Some(texture.clone()))
        }
        View::Sampler(words) => {
            // SAFETY: 13 words in the host's layout.
            let mut desc = unsafe {
                std::ptr::from_ref(words)
                    .cast::<D3D12_SAMPLER_DESC>()
                    .read_unaligned()
            };
            // From ITzNomadic/VIctory ce8f46eb6: VICTORY_ANISO / VICTORY_MIP_BIAS.
            crate::sampler::tune(&mut desc);
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some(None)
        }
        View::ConsoleSampler(words) => {
            // From Vice-Tay dbfb5a9: point mips kept when anisotropic.
            let mut desc = crate::sampler::console(words, crate::sampler::aniso_point_mip(device));
            // From ITzNomadic/VIctory ce8f46eb6: VICTORY_ANISO / VICTORY_MIP_BIAS.
            crate::sampler::tune(&mut desc);
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some(None)
        }
        View::Placed(unordered, resource, desc) => {
            if let Some(view) = placed_texture(view) {
                return make(&view, at);
            }
            const BUFFER: u32 = 1;
            // A shader view of a texture the title described with no memory
            // yet (address 0: BC7/BC1 colour textures of characters among
            // them): no host texture can be made at no address, and a null
            // view reads black. The neutral 1x1 texture reads grey until the
            // title writes the slot again with the address
            // (`VICTORY_PLACED_NULL_NEUTRAL=0`: null, as before).
            if !*unordered
                && resource[0] != BUFFER
                && desc[10] == 0
                && desc[11] == 0
                && std::env::var_os("VICTORY_PLACED_NULL_NEUTRAL").is_none_or(|v| v != "0")
            {
                return Some(neutral_for(view, at));
            }
            if resource[0] != BUFFER {
                // shortcut: unordered access to a texture the title placed
                // itself is not mirrored; give it a resource as shader
                // views of such textures get when a dispatch writes one.
                // Each texture is said once (the first 64), with how many times
                // such a view was asked for so far: what shaders write through
                // them is lost.
                static SAID: Mutex<std::collections::BTreeSet<u64>> = Mutex::new(std::collections::BTreeSet::new());
                static TIMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                let times = TIMES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
                if (said.len() < 64 && said.insert(at)) || times.is_power_of_two() {
                    tracing::warn!(
                        address = format_args!("{at:#x}"),
                        times,
                        unordered = *unordered,
                        "placed unordered texture view not mirrored (null: writes through it are lost): resource {resource:?}, view {:?}",
                        &desc[..10]
                    );
                }
                return None;
            }
            // The resource description's width, after the alignment.
            let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
            // An empty title buffer: nothing to view, and no host copy to
            // look for (#70: such views were in flight at device removals).
            if len == 0 {
                return None;
            }
            if *unordered {
                buffer_uav(address, len, uav_desc(words), at, twin)
            } else {
                buffer_srv(address, len, srv_desc(words), at, twin)
            }
        }
    }
}

/// The shader resource view of `copy`, the host copy of title texture
/// `resource`, as the title describes it (`desc`), made at `at`, the
/// texture shown from level `first` on ([`crate::resource::first_shown`])
/// and with `prefilled` levels made whole from the store. False: the host
/// cannot make it. All a made descriptor depends on is given here:
/// [`ViewCache`] keeps one by these.
fn texture_srv(
    resource: crate::object::This,
    copy: &crate::resource::HostTexture,
    desc: &Option<[u32; 10]>,
    first: Option<u32>,
    prefilled: u32,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> bool {
    let Some(host) = host() else {
        return false;
    };
    let device = &host.device;
    let texture = &copy.texture;
    // The title's views of textures with a stencil plane, as it
    // describes them (format, dimension, component mapping, a
    // pad, then first level, levels, plane): each distinct one
    // once. They say how its shaders read the stencil plane
    // (the lighting takes each pixel's material class and its
    // "inside a room" bit from it).
    #[cfg(feature = "diagnostics")]
    {
        // SAFETY: a live resource.
        let own = unsafe { texture.GetDesc() }.Format.0;
        if matches!(own, 19..=22 | 44..=47) {
            static SEEN: Mutex<Vec<(i32, Option<[u32; 10]>)>> = Mutex::new(Vec::new());
            let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            if seen.len() < 64 && !seen.contains(&(own, *desc)) {
                seen.push((own, *desc));
                tracing::info!(
                    ?resource,
                    texture_format = own,
                    view = ?desc,
                    "shader view of a depth-stencil texture"
                );
            }
        }
    }
    let mut desc = desc.as_ref().map(srv_desc);
    // A typeless copy of a typed title texture (`VICTORY_SRGB_TYPELESS`)
    // needs the format spelled out: the view the host would make, in the
    // title's format (or the title's view in it, where it names none).
    // (Only those: a typeless depth copy has no view in the title's depth
    // format.)
    if desc.as_ref().is_none_or(|d| d.Format.0 == 0)
        && crate::resource::srgb_typeless_on()
        && let Some(own) = crate::resource::view_format(resource)
        && crate::resource::srgb_typeless(own) != own
    {
        match &mut desc {
            Some(d) => d.Format = DXGI_FORMAT(own as i32),
            None => desc = Some(srgb_typeless::whole_view(texture, own)),
        }
    }
    if !fits(texture, desc.as_mut().map(|d| &mut d.Format), false) {
        return false;
    }
    // Levels on demand (`crate::tiles`): a texture made level by
    // level is shown from the first level that is the title's
    // and has memory, if the title's view starts before it (a
    // level without memory reads zeros: a black texture). The
    // title's own view mostly starts there already.
    if let Some(first) = first
        && first > 0
    {
        // SAFETY: a live resource.
        let own = unsafe { texture.GetDesc() };
        // The texture's own view (the title gave none): all of it.
        let whole = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: own.Format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: 5768,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: 0,
                    MipLevels: u32::MAX,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 0.0,
                },
            },
        };
        crate::tiles::show_from(desc.get_or_insert(whole), first, u32::from(own.MipLevels));
    }
    if copy.base > 0
        && let Some(desc) = &mut desc
    {
        // SAFETY: a live resource.
        let own_mips = u32::from(unsafe { texture.GetDesc() }.MipLevels);
        from_base(desc, copy.base, own_mips);
    }
    // Made whole from the store: all its levels.
    if prefilled > 0
        && let Some(desc) = &mut desc
    {
        show_prefilled(desc, prefilled);
    }
    // SAFETY: a live texture and a slot of our heap.
    unsafe {
        device.CreateShaderResourceView(
            texture,
            desc.as_ref().map(std::ptr::from_ref),
            at,
        )
    };
    true
}

/// Whether a texture view the heaps' records ask for is copied from one this
/// thread made before of the same description of the same host copy
/// (`VICTORY_SYNC_VIEW_CACHE=1`; off by default: each made afresh, as before).
///
/// The title writes the same views of its textures into other slots frame
/// after frame (its slots that showed one texture and were written with
/// another number a million in a few minutes): 11,000 to 12,000 views of
/// objects made a frame from the records alone, each a description
/// translated, the texture asked about and a descriptor made by the driver,
/// where a copy of the one made before would do. Off the submitting
/// thread (the records' own threads), which waited 0.07 ms a frame for them.
fn view_cache_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_SYNC_VIEW_CACHE"))
}

/// What a made texture view depends on besides the title's description
/// ([`texture_srv`]): the host copy (its address and serial, which tell
/// apart copies one texture had one after the other), the level it is shown
/// from, the title's level its level 0 is, the levels the store filled.
type ViewStamp = (usize, u64, Option<u32>, u32, u32);

/// A thread's texture views made before ([`view_cache_on`]), in a heap the
/// card does not see, by the title's texture and description.
struct ViewCache {
    _heap: ID3D12DescriptorHeap,
    step: usize,
    start: usize,
    /// The next slot of the heap given out; all of them given: the cache
    /// starts again.
    next: u32,
    made: std::collections::HashMap<(usize, Option<[u32; 10]>), (ViewStamp, u32), std::hash::BuildHasherDefault<crate::host::AddressHash>>,
}

impl ViewCache {
    const SLOTS: u32 = 4096;

    fn new() -> Option<ViewCache> {
        let host = host()?;
        // SAFETY: plain object creation.
        unsafe {
            let heap: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: Self::SLOTS,
                    ..Default::default()
                })
                .ok()?;
            let step = host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            Some(ViewCache { _heap: heap, step, start, next: 0, made: Default::default() })
        }
    }

    fn slot(&self, i: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.start + i as usize * self.step }
    }

    /// The slot for `key`: its own if it had one, else the next (all given:
    /// the cache emptied first).
    fn slot_for(&mut self, key: &(usize, Option<[u32; 10]>)) -> u32 {
        if let Some(&(_, slot)) = self.made.get(key) {
            return slot;
        }
        if self.next >= Self::SLOTS {
            self.made.clear();
            self.next = 0;
        }
        self.next += 1;
        self.next - 1
    }
}

thread_local! {
    static VIEW_CACHE: std::cell::RefCell<Option<ViewCache>> = const { std::cell::RefCell::new(None) };
}

/// Since the last frame line, of [`make_twinned_cached`]: views copied from
/// one made before, views made (and cached), of them those made again for
/// a host copy that changed, nanoseconds on all threads copying and making.
pub(crate) static VIEW_CACHE_STATS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// With the frame line: [`VIEW_CACHE_STATS`] per frame over `frames`.
/// Nothing while the switch is off.
pub(crate) fn view_cache_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    if !view_cache_on() {
        return;
    }
    let [hits, made, again, hit_ns, made_ns] = [0, 1, 2, 3, 4].map(|i| VIEW_CACHE_STATS[i].swap(0, Relaxed) as f64);
    tracing::info!(
        "texture views of the heaps' records per frame (VICTORY_SYNC_VIEW_CACHE=1): {:.0} copied from one made before, \
         {:.0} made ({:.0} of them again, the host copy changed); on all threads {:.3} ms copying, {:.3} ms making \
         ({:.2} us a copy, {:.2} us a view made)",
        hits / frames,
        made / frames,
        again / frames,
        hit_ns / 1e6 / frames,
        made_ns / 1e6 / frames,
        if hits > 0.0 { hit_ns / 1e3 / hits } else { 0.0 },
        if made > 0.0 { made_ns / 1e3 / made } else { 0.0 },
    );
}

/// [`make_twinned`], a texture object's shader view copied from the one this
/// thread made before of the same description of the same host copy, made
/// as by [`texture_srv`] (and kept) if it made none or the host copy is not
/// the same ([`view_cache_on`]; other views: [`make_twinned`]). Only into
/// this thread's staged slot ([`HostHeap::at`]), from a heap the card does
/// not see: a copy reads its source on the CPU.
fn make_twinned_cached(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE, twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>) -> Option<Kept> {
    if !view_cache_on() {
        return make_twinned(view, at, twin);
    }
    make_twinned_from_cache(view, at, twin)
}

/// [`make_twinned_cached`] with the switch on.
fn make_twinned_from_cache(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE, twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>) -> Option<Kept> {
    use std::sync::atomic::Ordering::Relaxed;
    let &View::Shader(resource, ref desc) = view else {
        return make_twinned(view, at, twin);
    };
    if staged(false, 0).is_none_or(|s| s.ptr != at.ptr) {
        return make_twinned(view, at, twin);
    }
    let this = resource as crate::object::This;
    let Some(copy) = crate::resource::host_copy(this) else {
        return make_twinned(view, at, twin);
    };
    let began = std::time::Instant::now();
    // (As `make_twinned`: a texture's view has no twin, nor a bias.)
    let _ = take_twin_bias();
    let first = crate::resource::first_shown(this);
    let prefilled = copy.prefilled.load(Relaxed);
    let stamp: ViewStamp = (std::sync::Arc::as_ptr(&copy) as usize, copy.serial, first, copy.base, prefilled);
    let key = (resource, *desc);
    let device = &host()?.device;
    VIEW_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        if cache.is_none() {
            *cache = ViewCache::new();
        }
        let Some(cache) = cache.as_mut() else {
            return texture_srv(this, &copy, desc, first, prefilled, at).then(|| Some(copy.texture.clone()));
        };
        let again = match cache.made.get(&key) {
            Some(&(was, slot)) if was == stamp => {
                // SAFETY: a slot of this thread's cache heap, made by
                // `texture_srv` from a host copy that is still this one
                // (held by `copy`), to this thread's staged slot.
                unsafe { device.CopyDescriptorsSimple(1, at, cache.slot(slot), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
                VIEW_CACHE_STATS[0].fetch_add(1, Relaxed);
                VIEW_CACHE_STATS[3].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
                return Some(Some(copy.texture.clone()));
            }
            Some(_) => true,
            None => false,
        };
        if !texture_srv(this, &copy, desc, first, prefilled, at) {
            cache.made.remove(&key);
            return None;
        }
        let slot = cache.slot_for(&key);
        // SAFETY: this thread's staged slot, just made, to a slot of its
        // cache heap; neither is seen by the card.
        unsafe { device.CopyDescriptorsSimple(1, cache.slot(slot), at, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
        cache.made.insert(key, (stamp, slot));
        VIEW_CACHE_STATS[1].fetch_add(1, Relaxed);
        VIEW_CACHE_STATS[2].fetch_add(u64::from(again), Relaxed);
        VIEW_CACHE_STATS[4].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
        Some(Some(copy.texture.clone()))
    })
}

/// The view `desc` of a host copy whose levels below `levels` the store
/// filled (`crate::texstore`): from level 0, if it showed from one of them.
fn show_prefilled(desc: &mut D3D12_SHADER_RESOURCE_VIEW_DESC, levels: u32) {
    if desc.ViewDimension != D3D12_SRV_DIMENSION_TEXTURE2D {
        return;
    }
    // SAFETY: the member its dimension says.
    let t = unsafe { &mut desc.Anonymous.Texture2D };
    if t.MostDetailedMip == 0 || t.MostDetailedMip > levels {
        return;
    }
    if t.MipLevels != u32::MAX {
        t.MipLevels += t.MostDetailedMip;
    }
    t.MostDetailedMip = 0;
    t.ResourceMinLODClamp = 0.0;
}

/// The view `desc` of a texture, of a host copy of its levels from `base`
/// on (`crate::resource::held_only`). What it shows of larger ones, if any,
/// is left out.
fn from_base(desc: &mut D3D12_SHADER_RESOURCE_VIEW_DESC, base: u32, own_mips: u32) {
    // (Clamped to the host copy's own levels, `own_mips`, and for arrays too:
    // a view past them is invalid on the card.)
    let clamp_mips = |most: &mut u32, levels: &mut u32, lod: &mut f32| {
        let lost = base.saturating_sub(*most);
        *most = most.saturating_sub(base);
        if own_mips > 0 {
            *most = (*most).min(own_mips - 1);
        }
        if *levels != u32::MAX {
            *levels = levels.saturating_sub(lost).max(1);
            if own_mips > 0 {
                *levels = (*levels).min(own_mips.saturating_sub(*most)).max(1);
            }
        }
        *lod = (*lod - base as f32).max(0.0);
    };
    match desc.ViewDimension {
        D3D12_SRV_DIMENSION_TEXTURE2D => {
            // SAFETY: the member its dimension says.
            let t = unsafe { &mut desc.Anonymous.Texture2D };
            clamp_mips(&mut t.MostDetailedMip, &mut t.MipLevels, &mut t.ResourceMinLODClamp);
        }
        D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
            // SAFETY: the member its dimension says.
            let t = unsafe { &mut desc.Anonymous.Texture2DArray };
            clamp_mips(&mut t.MostDetailedMip, &mut t.MipLevels, &mut t.ResourceMinLODClamp);
        }
        _ => {}
    }
}

/// Writes of a slot with another view of the placed texture it showed,
/// since the start: the slot kept showing the old view.
pub(crate) static KEPT_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a slot written with another view of the placed texture it
/// shows keeps showing the old one until the new is made;
/// `VICTORY_KEEP_VIEWS=0` makes it null at once, as before.
fn keep_views() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_VIEWS").is_none_or(|v| v != "0"))
}

/// What the texture view a slot is written with has to do with the one it
/// shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kin {
    /// A view of the same placed texture ([`same_placed_texture`]).
    Same,
    /// A texture of the same description placed elsewhere (moved, or one of
    /// its kind).
    Moved,
    /// One of the same format and shape in another size: the same texture
    /// with more or fewer levels, as a title streams it.
    Sized,
    /// A view of the same dimension, of another texture.
    Other,
    /// A view no shader that reads the one can read.
    None,
}

impl Kin {
    /// Whether the slot goes on showing what it shows, by [`keep_shown`].
    fn kept(self, keep: u8) -> bool {
        match self {
            Kin::Same => true,
            Kin::Moved | Kin::Sized => keep >= 1,
            Kin::Other => keep >= 2,
            Kin::None => false,
        }
    }
}

/// [`Kin`] of the view `old`, which a slot shows, and `new`.
fn kin(old: &View, new: &View) -> Kin {
    if same_placed_texture(old, new) {
        return Kin::Same;
    }
    if let (View::Placed(false, a, from), View::Placed(false, b, to)) = (old, new) {
        if a[0] == 1 || b[0] == 1 || from[1] != to[1] {
            return Kin::None;
        }
        // (Width, 64 bits, height, depth and levels, format: words 4 to 8.)
        if a[0] == b[0] && a[2..13] == b[2..13] {
            return Kin::Moved;
        }
        let (wide, high) = ([a[4], b[4]].map(u64::from), [a[6], b[6]].map(u64::from));
        return if from[0] == to[0] && a[0] == b[0] && wide[0] * high[1] == wide[1] * high[0] {
            Kin::Sized
        } else {
            Kin::Other
        };
    }
    let dimension = |view: &View| match view {
        View::Placed(false, resource, desc) if resource[0] != 1 => desc[1],
        View::Shader(r, Some(desc)) if crate::resource::buffer_bytes(*r as crate::object::This).is_none() => desc[1],
        _ => 0,
    };
    match (dimension(old), dimension(new)) {
        (0, _) | (_, 0) => Kin::None,
        (a, b) if a == b => Kin::Other,
        _ => Kin::None,
    }
}

/// Whether a slot that is written with a view of another texture goes on
/// showing the one it shows until the new one is made and its upload has run
/// (`VICTORY_KEEP_SHOWN`): 0: never, it reads as zeros, then as the neutral
/// texture; 1: one of the same kind in another place or size; 2: any of the
/// same dimension.
fn keep_shown() -> u8 {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_KEEP_SHOWN") {
        return if on { 2 } else { 0 };
    }
    static KEEP: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *KEEP.get_or_init(|| std::env::var("VICTORY_KEEP_SHOWN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1))
}

/// Whether a slot that shows a texture and is written with a view of the
/// same texture elsewhere ([`Kin::Moved`]) goes on showing it while the card
/// has no room too (`VICTORY_KEEP_MOVED`, on; `0`: only with room, as
/// before): when its copy is the texture's and holds what the new place
/// holds ([`crate::texture::holds_at`]). Without room the slot was made null
/// and given the gray stand-in until the new copy came: alpha-tested leaves
/// and grass read through it were cut out whole or drawn as gray cards for
/// those frames. Watched afterwards ([`SafeKeep`]): once the copy holds other
/// bytes (another texture placed at the old address and shown elsewhere) the
/// slot shows the stand-in until its new one is made.
///
/// From ReTerryDavis/ReVIctory 9aa32fe40, with the rule of 7753ead67 and
/// 822ef9f09 (what the copy holds decides; a copy whose fills no digest
/// tells is not kept).
fn keep_moved() -> bool {
    crate::toggled!("VICTORY_KEEP_MOVED")
}

/// Whether a slot that shows a texture and is written with a view of another
/// texture of the same dimension and format ([`Kin::Other`]: another level of
/// detail of a tree, say) goes on showing the old one until the new one is
/// shown (`VICTORY_KEEP_OTHER=1`; off). The console shows the new one at
/// once; here it waits for its upload (`VICTORY_SHOW_AFTER`, 1.45 frames on
/// average in the open world, ow2) or for the texture pass, and the slot
/// showed the gray stand-in meanwhile (leaves cut out or gray by its alpha).
/// The old copy is watched as [`keep_moved`]'s are, and kept for
/// [`keep_other_ms`] at most, then the stand-in. From
/// ReTerryDavis/ReVIctory 9e9020fa9.
fn keep_other() -> bool {
    crate::switch::on("VICTORY_KEEP_OTHER")
}

/// The most a slot shows another texture by [`keep_other`]
/// (`VICTORY_KEEP_OTHER_MS`, 1,000).
fn keep_other_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| std::env::var("VICTORY_KEEP_OTHER_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1000))
}

/// A slot that goes on showing its old texture by [`keep_moved`] or
/// [`keep_other`] (kept by heap and slot in [`SAFE_KEPT`]), or was refused
/// lately: the record it shows and the one the title wrote, the title's
/// slot, the copy it shows with what that held when kept (`None`: an older
/// copy than its texture's, which nothing fills any more), whether it was
/// kept, when it was asked (ms), and for [`keep_other`] until when.
struct SafeKeep {
    shown: u64,
    new: u64,
    handle: u64,
    copy: Option<(std::sync::Arc<crate::resource::Holds>, Option<(u32, crate::texture::Digest, u32)>)>,
    kept: bool,
    at: u64,
    until: Option<u64>,
}

impl SafeKeep {
    /// Whether the copy it shows still holds what it held when kept.
    fn intact(&self) -> bool {
        self.copy.as_ref().is_none_or(|(holds, held)| *holds.lock().unwrap_or_else(|e| e.into_inner()) == *held)
    }

    /// Whether it is kept now: its switch on, its copy as it was, its time
    /// not up.
    fn holds_now(&self, now: u64) -> bool {
        let on = if self.until.is_some() { keep_other() } else { keep_moved() };
        self.kept && on && self.intact() && self.until.is_none_or(|until| now < until)
    }
}

/// The slots of [`SafeKeep`], by heap and slot.
static SAFE_KEPT: std::sync::LazyLock<Mutex<std::collections::HashMap<(usize, u32), SafeKeep>>> =
    std::sync::LazyLock::new(Mutex::default);

/// Since the start: moved slots kept without room, refused (other bytes),
/// refused (not known); other slots kept, refused (another shape, or a copy
/// whose fills are not told); kept slots given the stand-in as their copy
/// changed or their time was up.
static SAFE_COUNTS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// How long a refusal stands before the slot is asked about again (ms): the
/// draws that read a refused slot do not read memory again.
const REFUSED_MS: u64 = 250;

/// Since the start: slots that had shown a texture and were given the
/// stand-in until their new one was shown ([`HostHeap::show_later`]), by
/// [`Kin`] (same, moved, sized, other, none).
static STANDIN_SHOWN: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

fn standin_shown_class(kin: Option<Kin>) -> usize {
    match kin {
        Some(Kin::Same) => 0,
        Some(Kin::Moved) => 1,
        Some(Kin::Sized) => 2,
        Some(Kin::Other) => 3,
        Some(Kin::None) | None => 4,
    }
}

/// The counts of [`SAFE_COUNTS`] and [`STANDIN_SHOWN`], for the line of
/// slots shown after their upload.
fn safe_keep_text() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let s: Vec<u64> = SAFE_COUNTS.iter().map(|n| n.load(Relaxed)).collect();
    let g: Vec<u64> = STANDIN_SHOWN.iter().map(|n| n.load(Relaxed)).collect();
    format!(
        "slots that had shown a texture given the stand-in meanwhile: {} same, {} moved, {} of another size, {} others, {} \
         other kinds; moved and kept without room (VICTORY_KEEP_MOVED={}): {} kept, refused {} (other bytes) and {} (not \
         known); others kept (VICTORY_KEEP_OTHER={}, at most {} ms): {} kept, {} refused; {} kept ones given the stand-in \
         as their copy changed or their time was up",
        g[0],
        g[1],
        g[2],
        g[3],
        g[4],
        u8::from(keep_moved()),
        s[0],
        s[1],
        s[2],
        u8::from(keep_other()),
        keep_other_ms(),
        s[3],
        s[4],
        s[5]
    )
}

/// A texture view's format and dimension (`None` for others).
fn view_shape(view: &View) -> Option<(u32, u32)> {
    match view {
        View::Shader(r, Some(desc)) if crate::resource::buffer_bytes(*r as crate::object::This).is_none() => {
            Some((desc[0], desc[1]))
        }
        View::Placed(false, resource, desc) if resource[0] != 1 => Some((desc[0], desc[1])),
        _ => None,
    }
}

/// The address of a view of memory the title placed a texture in.
fn placed_address(desc: &[u32; 16]) -> u64 {
    u64::from(desc[10]) | u64::from(desc[11]) << 32
}

/// The title texture a texture view shows, if it is made (never made here).
fn texture_of(view: &View) -> Option<crate::object::This> {
    match view {
        View::Placed(false, resource, desc) if resource[0] != 1 => {
            crate::resource::texture_at_made(placed_address(desc), resource)
        }
        View::Shader(resource, _) => Some(*resource as crate::object::This),
        _ => None,
    }
}

/// Slots that showed a texture and were written with a view of another,
/// since the start, by [`Kin`] (moved, sized, other, none), and those of
/// them that kept what they showed.
static REWRITTEN: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

fn rewritten(kin: Kin, kept: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    let class = match kin {
        Kin::Moved | Kin::Same => 0,
        Kin::Sized => 1,
        Kin::Other => 2,
        Kin::None => 3,
    };
    REWRITTEN[class].fetch_add(1, Relaxed);
    REWRITTEN[4].fetch_add(u64::from(kept), Relaxed);
    let n: u64 = REWRITTEN[..4].iter().map(|n| n.load(Relaxed)).sum();
    if n.is_multiple_of(5000) {
        let sweep = sweep_numbers();
        tracing::info!(
            "slots that showed a texture and were written with another, since the start: {} of the same kind elsewhere, {} of another size, {} others, {} of another dimension; {} of them kept what they showed meanwhile (VICTORY_KEEP_SHOWN); swaps lost, the slot still showing the other texture {} frames on: {} ({} made from the new view, {} whose new texture had no host copy yet, {} given the neutral texture; VICTORY_KEPT_SWEEP; each slot once); of those without a host copy, looks again {} and shown with their own texture later {}; swaps whose view the host could not make: {}; the sweep {:.1} us a frame (the longest {:.0} us), {:.1} slots looked at a frame, {} tracked now",
            REWRITTEN[0].load(Relaxed),
            REWRITTEN[1].load(Relaxed),
            REWRITTEN[2].load(Relaxed),
            REWRITTEN[3].load(Relaxed),
            REWRITTEN[4].load(Relaxed),
            kept_sweep().0,
            SWEPT[0].load(Relaxed),
            SWEPT[1].load(Relaxed),
            SWEPT[2].load(Relaxed),
            SWEPT[4].load(Relaxed),
            SWEPT[5].load(Relaxed),
            SWEPT[6].load(Relaxed),
            SWEPT[3].load(Relaxed),
            sweep.0,
            sweep.1,
            sweep.2,
            sweep.3
        );
    }
}

/// Diagnostics: whether a texture that a slot showed until its new one came
/// holds the new one's bytes (the title moved it), by the bytes their host
/// copies were filled from: equal, different, not known.
#[cfg(feature = "diagnostics")]
fn same_bytes(old: u64, new: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    static SEEN: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
    let view = |key: u64| view_at(key as u32, (key >> 32) as u32);
    let (Some(old), Some(new)) = (view(old), view(new)) else {
        return;
    };
    let held = |view: &View| {
        let View::Placed(false, resource, desc) = view else {
            return None;
        };
        let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
        crate::resource::texture_held(crate::resource::texture_at_made(address, resource)?)
    };
    let class = match kin(&old, &new) {
        Kin::Moved => 0,
        Kin::Same | Kin::None => return,
        _ => 3,
    };
    let which = match (held(&old), held(&new)) {
        (Some(a), Some(b)) if a == b => 0,
        (Some(a), Some(b)) if a.0 == b.0 => 1,
        _ => 2,
    };
    SEEN[class + which].fetch_add(1, Relaxed);
    let n: u64 = SEEN.iter().map(|n| n.load(Relaxed)).sum();
    if n.is_multiple_of(1000) {
        let seen: Vec<u64> = SEEN.iter().map(|n| n.load(Relaxed)).collect();
        tracing::info!(
            "slots that went on showing another texture until the new one came, since the start: of one of the same kind elsewhere {} had the new one's bytes, {} others, {} not known; of others {}, {}, {}",
            seen[0], seen[1], seen[2], seen[3], seen[4], seen[5]
        );
    }
}

/// For `crate::popwatch`, since the start: slots made null as they were
/// written with another texture, such that kept the old one, slots given the
/// neutral texture, slots made null as their memory was another's.
#[cfg(feature = "diagnostics")]
pub(crate) fn pop_causes() -> [u64; 4] {
    use std::sync::atomic::Ordering::Relaxed;
    let all: u64 = REWRITTEN[..4].iter().map(|n| n.load(Relaxed)).sum();
    let kept = REWRITTEN[4].load(Relaxed);
    [all.saturating_sub(kept), kept, LATE[3].load(Relaxed), STALE[0].load(Relaxed)]
}

/// Whether a slot already made from its record is told so without the lock
/// (`VICTORY_QUICK_MIRROR=0`: with it, as before).
fn quick_mirror() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUICK_MIRROR").is_none_or(|v| v != "0"))
}

/// The records last seen of a heap, held ([`HostHeap::copied_begin`]).
pub(crate) struct Copied<'a> {
    at: *mut u8,
    len: usize,
    step: usize,
    _held: std::sync::MutexGuard<'a, Vec<u8>>,
}

// SAFETY: the bytes are reached through `changes` alone, whose callers take
// parts apart from one another; the guard stays with the thread that has it.
unsafe impl Sync for Copied<'_> {}

impl Copied<'_> {
    /// The slots of `records` (as the title has them now, from slot `first`
    /// on) that are not the ones last seen, which they are from here on.
    /// (`records`: as the caller read them, through the kernel, which fails on
    /// a page the title unmapped meanwhile where a read in place would fault:
    /// the title unmaps heap pages too.)
    ///
    /// # Safety
    /// No other call beside this one has any of these slots.
    pub(crate) unsafe fn changes(&self, first: u32, records: &[u8], out: &mut Vec<u32>) {
        let at = first as usize * self.step;
        let end = (at + records.len()).min(self.len);
        if at >= end {
            return;
        }
        // SAFETY: within the records held; the caller's slots alone.
        let last = unsafe { std::slice::from_raw_parts_mut(self.at.add(at), end - at) };
        changed_records(last, &records[..end - at], self.step, first, out);
    }

    /// As [`Copied::changes`] for the `count` records of title memory at
    /// `title` (slot `first` on), 32 bytes each, read where they are, each
    /// once ([`crate::safecopy::changed`]); `bits` is room. False when a page
    /// of them could not be read: those before it are done, the others
    /// stay as last seen.
    ///
    /// # Safety
    /// As [`Copied::changes`]; `title` is title memory (read by a copy that
    /// fails where a page is not there).
    pub(crate) unsafe fn changes_in_place(&self, first: u32, title: *const u8, count: usize, bits: &mut Vec<u64>, out: &mut Vec<u32>) -> bool {
        let at = first as usize * self.step;
        let count = count.min(self.len.saturating_sub(at) / 32);
        if self.step != 32 || count == 0 {
            return true;
        }
        bits.clear();
        bits.resize(count.div_ceil(64), 0);
        // SAFETY: within the records held; the caller's slots alone.
        let whole = unsafe { crate::safecopy::changed(title, self.at.add(at), count, bits) };
        for (n, &word) in bits.iter().enumerate() {
            let mut word = word;
            while word != 0 {
                out.push(first + (n * 64) as u32 + word.trailing_zeros());
                word &= word - 1;
            }
        }
        whole
    }

    /// The `count` records last seen from slot `first` on (fewer where the
    /// heap ends).
    ///
    /// # Safety
    /// As [`Copied::changes`]: no other call beside this one has any of
    /// these slots.
    pub(crate) unsafe fn seen(&self, first: u32, count: usize) -> &[u8] {
        let at = (first as usize * self.step).min(self.len);
        let len = (count * self.step).min(self.len - at);
        // SAFETY: within the records held; the caller's slots alone.
        unsafe { std::slice::from_raw_parts(self.at.add(at), len) }
    }
}

/// The records (`step` bytes each, the first is slot `first`) that differ
/// between `last` and `records` (of one length) go into `out` and `last`.
/// Most of a changed page is as it was: it is looked at sixteen records at a
/// time.
fn changed_records(last: &mut [u8], records: &[u8], step: usize, first: u32, out: &mut Vec<u32>) {
    const AT_A_TIME: usize = 16;
    let block = AT_A_TIME * step;
    for (b, (old, new)) in last.chunks_mut(block).zip(records.chunks(block)).enumerate() {
        if old == new {
            continue;
        }
        for (n, (old, new)) in old.chunks_exact_mut(step).zip(new.chunks_exact(step)).enumerate() {
            if old != new {
                old.copy_from_slice(new);
                out.push(first + (b * AT_A_TIME + n) as u32);
            }
        }
    }
}

#[cfg(test)]
mod changed_records_tests {
    use super::changed_records;

    #[test]
    fn changed_records_are_those_that_differ_one_by_one() {
        for (step, count) in [(32usize, 128usize), (32, 2048), (16, 77), (32, 5), (32, 17)] {
            let mut seed = 7u64;
            let mut random = move || {
                seed = seed.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
                (seed >> 33) as usize
            };
            let mut last: Vec<u8> = (0..step * count).map(|_| random() as u8).collect();
            let mut now = last.clone();
            let mut differ = Vec::new();
            for slot in 0..count {
                if random() % 9 == 0 {
                    now[slot * step + random() % step] ^= 1 + (random() % 255) as u8;
                    differ.push(1000 + slot as u32);
                }
            }
            let mut out = Vec::new();
            changed_records(&mut last, &now, step, 1000, &mut out);
            assert_eq!(out, differ);
            assert_eq!(last, now);
            out.clear();
            changed_records(&mut last, &now, step, 1000, &mut out);
            assert!(out.is_empty());
        }
    }
}

/// Whether both are shader views of one texture the title placed in
/// memory: the same address and the same resource description, whatever
/// part of it each shows.
fn same_placed_texture(a: &View, b: &View) -> bool {
    match (a, b) {
        (View::Placed(false, resource, desc), View::Placed(false, other, other_desc)) => {
            // (Words 1 and 13 are the filler of the description's layout, not
            // part of what a texture is: `crate::resource::texture_at`.)
            let same = |from: usize, to: usize| resource[from..to] == other[from..to];
            resource[0] != 1 && resource[0] == other[0] && same(2, 13) && desc[10..12] == other_desc[10..12]
        }
        _ => false,
    }
}

/// A shader view of a texture the title placed in memory itself, as a view
/// of the resource made for that memory (on first use).
pub(crate) fn placed_texture(view: &View) -> Option<View> {
    const BUFFER: u32 = 1;
    let View::Placed(false, resource, desc) = view else {
        return None;
    };
    if resource[0] == BUFFER {
        return None;
    }
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let texture = crate::resource::texture_at(address, resource)?;
    crate::resource::want_level(texture, crate::resource::first_mip(desc));
    Some(View::Shader(texture as usize, desc[..10].try_into().ok()))
}

/// A null view of the kind `view` is, for a slot whose view the host
/// cannot make: unordered access (to a buffer or a 2D texture) or a shader
/// view. Writes to it are dropped, reads give zeros.
fn null_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let is_buffer = |r: &usize| crate::resource::buffer_bytes(*r as crate::object::This).is_some();
    // Unordered views: whether a buffer, and the title's view dimension.
    let (buffer, dimension) = match view {
        View::Unordered(r, _, desc) => (
            is_buffer(r) || desc.is_some_and(|d| d[1] == 1),
            desc.map(|d| d[1]),
        ),
        View::Placed(true, resource, desc) => (resource[0] == 1, Some(desc[1])),
        // Shader views of buffers read nothing through a null buffer view:
        // a null 2D view where the shader expects a buffer is a mismatch
        // the hardware does not survive in general (GPU-based validation
        // reports it).
        View::Shader(r, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => {
            return null_buffer_view(at);
        }
        View::Placed(false, resource, _) if resource[0] == 1 => return null_buffer_view(at),
        // Textures: a null view of the title's dimension (1D, arrays, 3D,
        // cubes), not always 2D.
        View::Shader(_, Some(desc)) => return null_like(desc, at),
        View::Placed(false, _, desc) => {
            return null_like(desc[..10].try_into().unwrap_or(&[0; 10]), at);
        }
        View::Constant(..) => {
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
            // SAFETY: a slot of our heap; a zero location makes a null view.
            return unsafe { host.device.CreateConstantBufferView(Some(&desc), at) };
        }
        _ => return null_view(at),
    };
    let mut desc = if buffer {
        D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            ..Default::default()
        }
    } else {
        null_uav_desc(dimension)
    };
    // The channel class of the title's format (`VICTORY_NULL_UAV_CLASS`).
    desc.Format = null_class::null_uav_format(view);
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device.CreateUnorderedAccessView(
            None::<&ID3D12Resource>,
            None::<&ID3D12Resource>,
            Some(&desc),
            at,
        )
    };
}

/// A null texture UAV of the title's view dimension (1D, 1D or 2D arrays,
/// 3D), 2D if it names none: a 2D null view where the shader writes a 3D
/// texture is a mismatch GPU-based validation reports (the world's wind
/// field, CS_CopyWindFieldBeforeUpdateWithSmooth, 2026-11-24).
fn null_uav_desc(dimension: Option<u32>) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    match dimension.map(|d| D3D12_UAV_DIMENSION(d as i32)) {
        Some(D3D12_UAV_DIMENSION_TEXTURE1D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
            desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE3D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
            desc.Anonymous.Texture3D = D3D12_TEX3D_UAV {
                WSize: u32::MAX,
                ..Default::default()
            };
        }
        _ => {}
    }
    desc
}

/// A buffer view that reads zeros (raw, as translated shaders mostly read
/// buffers).
fn null_buffer_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                NumElements: 1,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A texture view that reads zeros with the dimension (and mip and array
/// counts) of the title's description `words`; 2D if it names none.
fn null_like(words: &[u32; 10], at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    const TEXTURES: std::ops::RangeInclusive<u32> = 2..=10;
    if !TEXTURES.contains(&words[1]) {
        return null_view(at);
    }
    let Some(host) = host() else { return };
    // One mip, one slice or cube, plane 0: fields a null view still checks.
    let mut w = [0u32; 10];
    w[1] = words[1];
    match words[1] {
        6 => {}
        7 => w[5] = 1,
        3 | 5 | 10 => (w[5], w[7]) = (1, 1),
        _ => w[5] = 1,
    }
    let mut desc = srv_desc(&w);
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A view that reads zeros, for slots whose view the host cannot make.
/// shortcut: slots with no view at all (kind unknown) get this null 2D
/// view; null buffer views there did not stop the world's low-address
/// page faults (2026-11-24, run w10), so they are not the cause.
fn null_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The host's typed store support is asked per format, and kept: every
    /// D3D12 device stores R32_UINT and R8G8B8A8_UNORM typed; typeless
    /// formats take no typed view. From ITzNomadic/VIctory ea488a9f9.
    #[test]
    fn typed_stores_follow_the_hosts_format_support() {
        if host().is_none() {
            return;
        }
        assert!(typed_store(DXGI_FORMAT_R32_UINT.0 as u32));
        assert!(typed_store(DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32));
        assert!(!typed_store(DXGI_FORMAT_R8G8B8A8_TYPELESS.0 as u32));
        assert!(typed_store(DXGI_FORMAT_R32_UINT.0 as u32), "kept");
    }

    /// A round asks for one pass, however many slots it wrote; none where it
    /// wrote none; and what it wrote with the switch off is not asked for
    /// when it is on again.
    // From ReTerryDavis/ReVIctory dddc21cba
    #[test]
    fn a_round_that_wrote_textures_asks_for_one_pass() {
        let fresh = std::sync::atomic::AtomicU64::new(0);
        assert_eq!(super::take_fresh(&fresh, true), None);
        fresh.fetch_add(17, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(super::take_fresh(&fresh, true), Some(17));
        assert_eq!(super::take_fresh(&fresh, true), None);
        fresh.fetch_add(3, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(super::take_fresh(&fresh, false), None);
        assert_eq!(super::take_fresh(&fresh, true), None);
    }

    /// A list asked for a pass runs it once, and only for the heap it was
    /// asked of.
    #[test]
    fn an_asked_pass_is_run_once_for_its_heap() {
        FRESH_HEAP.store(0x5000, std::sync::atomic::Ordering::Release);
        assert!(!fresh_wanted(0x6000));
        assert!(fresh_wanted(0x5000));
        assert!(!fresh_wanted(0x5000));
    }

    /// Every host sampler heap backs all 2,048 hardware descriptors and
    /// reserves slot 2,047 as a null sentinel so `umin(index, 2047)` in
    /// `victory-shader` never reads past smaller title sampler heaps.
    #[test]
    fn sampler_heaps_back_2048_slots_and_reserve_null_sentinel() {
        let Some(small) = HostHeap::new(true, 16) else { return };
        // SAFETY: live heap query.
        assert_eq!(unsafe { small.heap.GetDesc().NumDescriptors }, 2048);
        assert_eq!(small.count, 16);
        let Some(full) = HostHeap::new(true, 2048) else { return };
        // SAFETY: live heap query.
        assert_eq!(unsafe { full.heap.GetDesc().NumDescriptors }, 2048);
        assert_eq!(full.count, 2047);
    }

    /// A view of a host copy that begins at a later level shows the same
    /// levels of it.
    #[test]
    fn views_count_from_the_first_level_of_the_host_copy() {
        let view = |first, levels, clamp| {
            let mut desc = srv_desc(&[98, 4, 5768, 0, first, levels, 0, 0, 0, 0]);
            desc.Anonymous.Texture2D.ResourceMinLODClamp = clamp;
            from_base(&mut desc, 3, 9);
            // SAFETY: the member its dimension says.
            let t = unsafe { desc.Anonymous.Texture2D };
            (t.MostDetailedMip, t.MipLevels, t.ResourceMinLODClamp)
        };
        assert_eq!(view(3, 4, 0.0), (0, 4, 0.0));
        assert_eq!(view(5, u32::MAX, 5.5), (2, u32::MAX, 2.5));
        // (Two levels the copy has not.)
        assert_eq!(view(1, 4, 0.0), (0, 2, 0.0));
        // Never more levels than the copy has (9).
        assert_eq!(view(3, 12, 0.0), (0, 9, 0.0));
        // A copy made small for want of room (`resource::make_small`): the
        // title's level 8 on, 4 levels; a view of the whole texture shows
        // all of it, one of its last level that one.
        let small = |first, levels| {
            let mut desc = srv_desc(&[98, 4, 5768, 0, first, levels, 0, 0, 0, 0]);
            from_base(&mut desc, 8, 4);
            // SAFETY: the member its dimension says.
            let t = unsafe { desc.Anonymous.Texture2D };
            (t.MostDetailedMip, t.MipLevels)
        };
        assert_eq!(small(0, 12), (0, 4));
        assert_eq!(small(0, u32::MAX), (0, u32::MAX));
        assert_eq!(small(11, 1), (3, 1));
        assert_eq!(small(13, 1), (3, 1), "past the copy: its last level");
        // A 2D array view of it shifts the same way.
        let mut array = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_BC7_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            Shader4ComponentMapping: 5768,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                    MostDetailedMip: 2,
                    MipLevels: 10,
                    FirstArraySlice: 0,
                    ArraySize: 1,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 0.0,
                },
            },
        };
        from_base(&mut array, 8, 4);
        // SAFETY: the member its dimension says.
        let t = unsafe { array.Anonymous.Texture2DArray };
        assert_eq!((t.MostDetailedMip, t.MipLevels), (0, 4));
    }

    /// Title records of views (tag, index, generation) at stable addresses,
    /// and the record keys they have.
    fn records(n: u32) -> (Vec<[u32; 3]>, Vec<u64>) {
        let records: Vec<[u32; 3]> = (0..n).map(|i| [VIEW_TAG, 10 + i, 1]).collect();
        let keys = records.iter().map(|r| u64::from(r[2]) << 32 | u64::from(r[1])).collect();
        (records, keys)
    }

    /// A slot rewritten every frame with the views of three textures in turn
    /// (the city runs' 128x72 textures) is held for each in turn; the turn of
    /// an older holding for the same record is no lost swap of the new one.
    #[test]
    fn an_old_turn_is_no_lost_swap_of_a_new_holding_of_the_same_record() {
        let (records, keys) = records(3);
        let handle = |i: usize| records[i].as_ptr() as u64;
        let (heap, slot, after) = (1usize, 7u32, 120u64);
        for exact in [true, false] {
            let mut kept = Holdings::default();
            // Frames 0, 1, 2, ...: the slot is held for record 0, 1, 2, 0, ...
            // and shows the record before the one held.
            for frame in 0..=after {
                let i = (frame % 3) as usize;
                kept.hold(heap, slot, handle(i), keys[i], frame, after);
            }
            // Frame 120 held record 0 anew (120 % 3 == 0); the turn of its
            // holding of frame 0 comes up at 120.
            let shows = keys[2];
            let (lost, looked, _) = kept.due(heap, after, exact, |_| Some(shows));
            assert_eq!(looked, 1);
            if exact {
                assert!(lost.is_empty(), "{lost:?}");
                // Its own turn, 120 frames on, still finds it.
                let (lost, _, _) = kept.due(heap, 2 * after, exact, |_| Some(shows));
                assert_eq!(lost.len(), 1);
                assert_eq!((lost[0].0, lost[0].1, lost[0].2.since), (slot, keys[0], after));
            } else {
                // As before: "lost" in the frame it began.
                assert_eq!(lost.len(), 1);
                assert_eq!(lost[0].2.since, after);
            }
        }
    }

    /// A holding whose turn comes while it still shows the other texture is
    /// lost; one swapped by then, or of a slot made null, is let go; turns
    /// of another heap stay; a holding put back is looked at again later and
    /// counted when it shows its own texture by then.
    #[test]
    fn the_sweep_takes_lost_holdings_and_leaves_the_rest() {
        let (records, keys) = records(3);
        let handle = |i: usize| records[i].as_ptr() as u64;
        let mut kept = Holdings::default();
        kept.hold(1, 0, handle(0), keys[0], 0, 10);
        kept.hold(1, 1, handle(1), keys[1], 0, 10);
        kept.hold(2, 2, handle(2), keys[2], 0, 10);
        // Held again for the same record: nothing changes.
        kept.hold(1, 0, handle(0), keys[0], 5, 10);
        assert_eq!(kept.order.len(), 3);
        assert!(kept.due(1, 9, true, |_| Some(99)).0.is_empty());
        // Slot 0 still shows another texture, slot 1 its own.
        let shown = |slot: u32| Some(if slot == 0 { 99 } else { keys[1] });
        let (lost, looked, later) = kept.due(1, 10, true, shown);
        assert_eq!((looked, later), (3, 0));
        assert_eq!(lost.len(), 1);
        assert_eq!((lost[0].0, lost[0].1, lost[0].2.since, lost[0].2.looks), (0, keys[0], 0, 0));
        // The other heap's turn is still there.
        assert_eq!(kept.order.len(), 1);
        assert!(kept.by_slot.contains_key(&(2, 2)));
        // Put back without a host copy: its turn comes 10 frames on.
        kept.again(1, 0, Holding { looks: 1, ..lost[0].2 }, 10, 10);
        assert!(kept.due(1, 19, true, |_| Some(99)).0.is_empty());
        let (lost, _, later) = kept.due(1, 20, true, |_| Some(keys[0]));
        assert!(lost.is_empty());
        assert_eq!(later, 1);
        // Not put back over a newer holding of the slot.
        kept.hold(1, 0, handle(1), keys[1], 30, 10);
        kept.again(1, 0, Holding { handle: handle(0), key: keys[0], since: 0, why: "no swap came", looks: 1 }, 30, 10);
        assert_eq!(kept.by_slot[&(1, 0)].key, keys[1]);
    }

    /// 2D textures and arrays have a neutral stand-in (1D, 3D and cubes too
    /// with `VICTORY_NEUTRAL_ALL_KINDS`), others a null view.
    #[test]
    fn a_texture_not_there_yet_has_a_neutral_stand_in() {
        let Some(host) = host() else { return };
        // SAFETY: plain heap creation and queries.
        unsafe {
            let heap: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 1,
                    ..Default::default()
                })
                .unwrap();
            let at = heap.GetCPUDescriptorHandleForHeapStart();
            let view = |dimension| View::Shader(0, Some([98, dimension, 5768, 0, 0, 1, 0, 1, 0, 0]));
            assert!(neutral_for(&view(4), at).is_some());
            assert!(neutral_for(&view(5), at).is_some());
            // 1D, 3D and cube views: a stand-in of their kind
            // (`VICTORY_NEUTRAL_ALL_KINDS`), else a null view.
            for dimension in [2, 3, 8, 9, 10] {
                assert_eq!(neutral_for(&view(dimension), at).is_some(), neutral_all_kinds(), "dimension {dimension}");
            }
            // Multisampled views never.
            assert!(neutral_for(&view(6), at).is_none());
            assert!(host.device.GetDeviceRemovedReason().is_ok());
        }
    }

    /// Memory past the levels a slot's view shows is not its texture's.
    #[test]
    fn packed_little_textures_leave_their_neighbours_alone() {
        let mut spans = Spans::default();
        assert_eq!(spans.rule, Rule::Start);
        // Four 512-byte textures one after another in one 4 KiB block.
        let base = 0x7_2000_0000u64;
        let little = |n: u64| (base + n * 0x200, base + n * 0x200 + 0x200);
        for n in 0..4u32 {
            let (a, b) = little(u64::from(n));
            assert!(spans.note(10 + n, a, b, true).is_empty(), "texture {n}");
        }
        // Each written again: still nobody else made stale.
        for n in (0..4u32).rev() {
            let (a, b) = little(u64::from(n));
            assert!(spans.note(10 + n, a, b, true).is_empty());
        }
        assert_eq!(spans.slots_at(little(2).0), vec![12]);
        // A view starting inside one of them (not at its start) takes its
        // place, and only its while it ends inside it too; one reaching into
        // the next takes that one's as well.
        assert_eq!(spans.note(20, little(1).0 + 0x40, little(1).0 + 0x1c0, true), vec![11]);
        assert_eq!(spans.note(21, little(2).0 + 0x40, little(2).0 + 0x240, true), vec![12, 13]);
        assert_eq!(spans.slots_at(little(0).0), vec![10]);
        // A large texture keeps its whole 4 KiB head: a view 2 KiB in is
        // inside it, one 8 KiB in is not.
        let big = 0x7_3000_0000u64;
        assert!(spans.note(30, big, big + 0x40000, true).is_empty());
        assert_eq!(spans.note(31, big + 0x800, big + 0x40800, true), vec![30]);
        assert!(spans.note(32, big + 0x2000, big + 0x42000, true).is_empty());
    }

    /// Views of address 0 still make one another stale (they all begin at
    /// 0, inside one another's heads), as before the head rule.
    #[test]
    fn views_of_address_zero_still_clash() {
        // (With `VICTORY_ZERO_VIEWS_CLASH=1`.)
        let mut spans = Spans { zero_clash: true, ..Default::default() };
        assert!(spans.note(1, 0, 0x2000, true).is_empty());
        assert_eq!(spans.note(2, 0, 0x100, true), vec![1]);
    }

    /// The head rule's test: the later view begins within the earlier one's
    /// first 4 KiB, or within all of it if it is shorter.
    #[test]
    fn heads_meet_inside_the_shorter_head() {
        assert!(heads_meet(0x1000, 0x5000, 0x1800, 0x2000));
        assert!(heads_meet(0x1800, 0x2000, 0x1000, 0x5000), "either order");
        assert!(!heads_meet(0x1000, 0x5000, 0x2000, 0x3000), "past the 4 KiB head");
        assert!(!heads_meet(0x1000, 0x1100, 0x1100, 0x1200), "right after a short one");
        assert!(heads_meet(0x1000, 0x1100, 0x10ff, 0x1200));
        assert!(heads_meet(0x1000, 0x1100, 0x1000, 0x1080), "the same start");
    }

    /// Memory past the levels a slot's view shows is not its texture's.
    #[test]
    fn a_view_of_smaller_levels_is_not_told_of_memory_past_them() {
        let mut spans = Spans::default();
        spans.note(1, 0x10000, 0x50000, true);
        spans.shows(1, 3, 0x12000);
        spans.note(2, 0x10000, 0x50000, true);
        spans.shows(2, 0, 0x50000);
        assert_eq!(spans.slots_holding(0x11000, 0x11800), vec![1, 2]);
        assert_eq!(spans.slots_holding(0x20000, 0x21000), vec![2]);
        assert_eq!(spans.slots_in(0x20000, 0x21000), vec![2]);
        spans.forget(2);
        assert!(spans.slots_in(0x20000, 0x21000).is_empty());
        assert_eq!(spans.slots_in(0x0, 0x10001), vec![1]);
    }

    /// A texture filled with less than was mapped is looked at again, but
    /// not for ever: memory that is shown and cannot be read ends it, and a
    /// filling that got everything starts the count anew.
    #[test]
    fn a_short_filling_is_looked_at_again_a_few_times() {
        // An address no other test names.
        let start = 0x7fee_1234_0000u64;
        let pending = || super::SHORT.lock().unwrap().0.remove(&start);
        for _ in 0..super::SHORT_IN_A_ROW {
            super::read_short(start);
            assert!(pending());
        }
        super::read_short(start);
        assert!(!pending());
        super::read_all(start);
        super::read_short(start);
        assert!(pending());
        super::read_all(start);
    }

    /// A null texture UAV keeps the title's dimension (3D for the world's
    /// wind field), and is 2D when the title names none.
    #[test]
    fn null_uavs_keep_the_titles_dimension() {
        let d = null_uav_desc(Some(8));
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE3D);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture3D.WSize }, u32::MAX);
        let d = null_uav_desc(Some(5));
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE2DARRAY);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture2DArray.ArraySize }, 1);
        let dimension = |d| null_uav_desc(d).ViewDimension;
        assert_eq!(dimension(Some(2)), D3D12_UAV_DIMENSION_TEXTURE1D);
        assert_eq!(dimension(Some(4)), D3D12_UAV_DIMENSION_TEXTURE2D);
        assert_eq!(dimension(None), D3D12_UAV_DIMENSION_TEXTURE2D);
        // Multisampled UAVs need a cap; they stay 2D.
        assert_eq!(dimension(Some(6)), D3D12_UAV_DIMENSION_TEXTURE2D);
    }

    /// What the texture code asks of the spans (levels on demand): where
    /// the next texture starts inside a span, the lowest level a view of a
    /// texture shows, and a texture's slots.
    #[test]
    fn spans_say_the_next_start_and_the_lowest_level_viewed() {
        let mut spans = Spans::default();
        // A 512x512 texture of 0x56000 bytes viewed from levels 3 and 1,
        // and the next one 0x6000 after it (run 188).
        spans.note(1, 0x1_0000, 0x1_0000 + 0x5_6000, true);
        spans.shows(1, 3, u64::MAX);
        spans.note(2, 0x1_0000, 0x1_0000 + 0x5_6000, true);
        spans.shows(2, 1, u64::MAX);
        spans.note(3, 0x1_6000, 0x1_6000 + 0x5_6000, true);
        assert_eq!(spans.next_start(0x1_0000, 0x1_0000 + 0x5_6000), Some(0x1_6000));
        assert_eq!(spans.next_start(0x1_6000, 0x1_6000 + 0x5_6000), None);
        assert_eq!(spans.first_viewed(0x1_0000), Some(1));
        assert_eq!(spans.first_viewed(0x1_6000), None);
        assert_eq!(spans.slots_at(0x1_0000), vec![1, 2]);
        // The view from level 1 goes: the texture is viewed from level 3.
        spans.forget(2);
        assert_eq!(spans.first_viewed(0x1_0000), Some(3));
    }

    /// Views of one placed texture are told from views of others by the
    /// address and the resource description, not by what they show.
    #[test]
    fn views_of_one_placed_texture_are_told_by_address_and_description() {
        let texture = [3, 0, 0, 0, 512, 0, 512, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
        let view = |resource: [u32; 14], first_mip: u32, address: u32| {
            let mut desc = [0u32; 16];
            (desc[0], desc[1], desc[4], desc[5], desc[10], desc[11]) = (98, 4, first_mip, 8 - first_mip, address, 0xb);
            View::Placed(false, resource, desc)
        };
        let low = view(texture, 3, 0x1000_0000);
        // more mips of the same texture
        assert!(same_placed_texture(&low, &view(texture, 0, 0x1000_0000)));
        // another address, another description, a buffer, an unordered view
        assert!(!same_placed_texture(&low, &view(texture, 3, 0x2000_0000)));
        let mut wider = texture;
        wider[4] = 1024;
        assert!(!same_placed_texture(&low, &view(wider, 3, 0x1000_0000)));
        let mut buffer = texture;
        buffer[0] = 1;
        assert!(!same_placed_texture(&view(buffer, 3, 0x1000_0000), &view(buffer, 3, 0x1000_0000)));
        let View::Placed(_, resource, desc) = low.clone() else { unreachable!() };
        assert!(!same_placed_texture(&low, &View::Placed(true, resource, desc)));
        assert!(!same_placed_texture(&low, &View::Shader(0, None)));
    }

    /// A kept slot's copy is watched: intact while it holds what it held,
    /// not once another fill put other bytes in it; one that shows an older
    /// copy than its texture's is not watched. A slot kept as another
    /// texture holds for its time alone. (From ReTerryDavis/ReVIctory
    /// 9aa32fe40 and 9e9020fa9.)
    #[test]
    fn a_kept_slot_holds_while_its_copy_is_as_it_was() {
        let holds: std::sync::Arc<crate::resource::Holds> =
            std::sync::Arc::new(std::sync::Mutex::new(Some((0, crate::texture::Digest(7), u32::MAX))));
        let held = *holds.lock().unwrap();
        let moved = SafeKeep { shown: 1, new: 2, handle: 0, copy: Some((holds.clone(), held)), kept: true, at: 0, until: None };
        assert!(moved.intact());
        assert_eq!(moved.holds_now(5000), keep_moved());
        *holds.lock().unwrap() = Some((0, crate::texture::Digest(8), u32::MAX));
        assert!(!moved.intact(), "another texture's bytes went into the copy");
        assert!(!moved.holds_now(0));
        *holds.lock().unwrap() = None;
        assert!(!moved.intact());
        let older = SafeKeep { shown: 1, new: 2, handle: 0, copy: None, kept: true, at: 0, until: None };
        assert!(older.intact());
        let refused = SafeKeep { shown: 1, new: 2, handle: 0, copy: None, kept: false, at: 0, until: None };
        assert!(!refused.holds_now(0), "a refusal holds nothing");
        let other = SafeKeep { until: Some(1000), ..older };
        // (`VICTORY_KEEP_OTHER` is off unless set.)
        assert_eq!(other.holds_now(10), keep_other());
        assert!(!other.holds_now(1000), "its time is up");
    }

    /// Texture views have a shape (format and dimension), buffer views and
    /// unordered ones none; [`Kin::Other`] is kept only between equal shapes.
    #[test]
    fn texture_views_have_a_shape() {
        let resource = [3, 0, 0, 0, 512, 0, 512, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
        let mut desc = [0u32; 16];
        (desc[0], desc[1], desc[10], desc[11]) = (98, 4, 0x2000_0000, 0xb);
        assert_eq!(view_shape(&View::Placed(false, resource, desc)), Some((98, 4)));
        assert_eq!(view_shape(&View::Placed(true, resource, desc)), None);
        let mut buffer = resource;
        buffer[0] = 1;
        assert_eq!(view_shape(&View::Placed(false, buffer, desc)), None);
        assert_eq!(placed_address(&desc), 0xb_2000_0000);
        assert_eq!(standin_shown_class(Some(Kin::Other)), 3);
        assert_eq!(standin_shown_class(None), 4);
    }

    #[test]
    fn structure_views_report_their_location_as_view_address() {
        // From trustno1-coder/VIctory-NVIDIA a26579867.
        const STRUCTURE: u32 = 11;
        let location = 0x0000_0007_8000_1200u64;
        let mut srv = [0u32; 10];
        srv[1] = STRUCTURE;
        assert_eq!(view_address(&View::Shader(0, Some(srv))), None);
        srv[4] = location as u32;
        srv[5] = (location >> 32) as u32;
        assert_eq!(view_address(&View::Shader(0, Some(srv))), Some(location));

        let mut placed = [0u32; 16];
        placed[1] = STRUCTURE;
        assert_eq!(view_address(&View::Placed(false, [0; 14], placed)), None);
        placed[4] = location as u32;
        placed[5] = (location >> 32) as u32;
        assert_eq!(view_address(&View::Placed(false, [0; 14], placed)), Some(location));
    }

    #[test]
    fn ranges_that_touch_are_one() {
        let mut ranges = vec![(40, 50), (30, 40), (35, 40), (10, 20), (45, 60), (60, 61), (1, 1)];
        join(&mut ranges);
        assert_eq!(ranges, [(1, 1), (10, 20), (30, 61)]);
        join(&mut ranges);
        assert_eq!(ranges.len(), 3);
    }

    /// A view's title address goes after the strides, at two dwords per
    /// slot; a view that is no buffer's, and none, enter 0.
    #[test]
    fn view_addresses_follow_the_strides() {
        use victory_shader::emit::{SLOT_STRIDES_BYTES, SLOT_STRIDES_COUNT, VIEW_ADDRESSES};
        let mut table = vec![0xdead_beefu32; SLOT_STRIDES_BYTES as usize / 4];
        let data = table.as_mut_ptr() as usize;
        // A ray-tracing structure's view: its address in words 4 and 5.
        const STRUCTURE: u32 = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
        let mut desc = [0u32; 10];
        (desc[1], desc[4], desc[5]) = (STRUCTURE, 0x1234_5600, 0x42);
        let view = View::Shader(0, Some(desc));
        assert_eq!(view_address(&view), Some(0x42_1234_5600));
        write_view_address(&view_mirror::Mirror::new(false, 0), data, 7, Some(&view));
        write_view_address(&view_mirror::Mirror::new(false, 0), data, 8, None);
        write_view_address(&view_mirror::Mirror::new(false, 0), data, SLOT_STRIDES_COUNT - 1, Some(&view));
        // Past the table: nothing written.
        write_view_address(&view_mirror::Mirror::new(false, 0), data, SLOT_STRIDES_COUNT, Some(&view));
        let at = VIEW_ADDRESSES as usize / 4;
        assert_eq!(table[at + 14..at + 18], [0x1234_5600, 0x42, 0, 0]);
        assert_eq!(table[at + 12..at + 14], [0xdead_beef; 2], "slot 6 untouched");
        let last = at + 2 * (SLOT_STRIDES_COUNT as usize - 1);
        assert_eq!(table[last..], [0x1234_5600, 0x42]);
        assert_eq!(table[..at].iter().filter(|&&w| w != 0xdead_beef).count(), 0, "the strides untouched");
    }

    /// Typed buffer views of integer formats are marked in the table of
    /// strides; float, normalized, raw and structured ones are not.
    #[test]
    fn integer_typed_buffer_views_are_marked_in_the_table_of_strides() {
        use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
        // Format, dimension (buffer), first element, count, stride, counter, flags.
        let uav = |format, stride, flags| View::Unordered(0, 0, Some([format, 1, 0, 0, 64, stride, 0, 0, flags, 0]));
        assert_eq!(view_kind(&uav(12, 0, 0)), VIEW_INTEGER, "R16G16B16A16_UINT");
        assert_eq!(view_kind(&uav(59, 0, 0)), VIEW_INTEGER | VIEW_SIGNED, "R16_SINT");
        assert_eq!(view_kind(&uav(10, 0, 0)), 0, "R16G16B16A16_FLOAT");
        assert_eq!(view_kind(&uav(58, 0, 0)), 0, "R16_SNORM");
        assert_eq!(view_kind(&uav(39, 0, 1)), 0, "raw");
        assert_eq!(view_kind(&uav(0, 16, 0)), 0, "structured");
        assert_eq!(view_stride(&uav(12, 0, 0)), Some(8));
    }

    /// The table of strides marks constant buffer views apart from buffer
    /// views and from slots that hold neither.
    /// From letstalkaboutdune/ScarlettPort be92523
    #[test]
    fn slot_words_tell_constant_buffers_from_buffers_and_the_rest() {
        use victory_shader::emit::{SLOT_CONSTANTS, VIEW_INTEGER};
        assert_eq!(view_stride_word(&View::Constant(0x1_0000, 256)), SLOT_CONSTANTS);
        // A structured buffer view of 16-byte elements: its stride.
        let mut buffer = [0u32; 10];
        buffer[1] = D3D12_SRV_DIMENSION_BUFFER.0 as u32;
        buffer[7] = 16;
        assert_eq!(view_stride_word(&View::Shader(0, Some(buffer))), 16);
        // A typed integer UAV: its element size and kind.
        let uav = View::Unordered(0, 0, Some([12, 1, 0, 0, 64, 0, 0, 0, 0, 0]));
        assert_eq!(view_stride_word(&uav), 8 | VIEW_INTEGER);
        // A texture view and a sampler: nothing.
        let mut texture = buffer;
        texture[1] = D3D12_SRV_DIMENSION_TEXTURE2D.0 as u32;
        assert_eq!(view_stride_word(&View::Shader(0, Some(texture))), 0);
        assert_eq!(view_stride_word(&View::Sampler([0; 13])), 0);
    }

    /// What may stand for a texture that is not there yet: one of its kind in
    /// another place or size; another one only if asked; nothing a shader
    /// cannot read in its place.
    #[test]
    fn a_slot_shows_on_what_can_stand_for_its_new_texture() {
        let texture = [3, 0, 0, 0, 512, 0, 256, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
        let view = |resource: [u32; 14], format: u32, dimension: u32, address: u32| {
            let mut desc = [0u32; 16];
            (desc[0], desc[1], desc[10], desc[11]) = (format, dimension, address, 0xb);
            View::Placed(false, resource, desc)
        };
        let old = view(texture, 98, 4, 0x1000_0000);
        let mut twice = texture;
        (twice[4], twice[6], twice[7]) = (1024, 512, 0x9_0001);
        let mut square = texture;
        square[6] = 512;
        let mut buffer = texture;
        buffer[0] = 1;
        assert_eq!(kin(&old, &view(texture, 98, 4, 0x1000_0000)), Kin::Same);
        assert_eq!(kin(&old, &view(texture, 98, 4, 0x2000_0000)), Kin::Moved);
        assert_eq!(kin(&old, &view(twice, 98, 4, 0x2000_0000)), Kin::Sized);
        assert_eq!(kin(&old, &view(square, 98, 4, 0x2000_0000)), Kin::Other);
        assert_eq!(kin(&old, &view(twice, 83, 4, 0x2000_0000)), Kin::Other);
        assert_eq!(kin(&old, &view(texture, 98, 9, 0x2000_0000)), Kin::None);
        assert_eq!(kin(&old, &view(buffer, 98, 1, 0x2000_0000)), Kin::None);
        for (kin, kept) in [(Kin::Same, [true; 3]), (Kin::Moved, [false, true, true]), (Kin::Sized, [false, true, true]), (Kin::Other, [false, false, true]), (Kin::None, [false; 3])] {
            assert_eq!([0, 1, 2].map(|keep| kin.kept(keep)), kept, "{kin:?}");
        }
    }

    /// A constant buffer view begins on 256 bytes on the host, and one off them
    /// gets a copy of the bytes it reads, at most 64 KiB, which a host view of
    /// [`constant_bytes`] fits in.
    /// From ScarlettPort f20a46c7f.
    #[test]
    fn a_constant_buffer_view_off_256_bytes_gets_its_own_bytes() {
        assert!(constant_placed(0x1_0000));
        assert!(constant_placed(0x1_0100));
        for gpu in [0x1_0010, 0x1_00c0, 0x1_0fe0, 0x2476_f3c0, 0x5_15b0_bfe0] {
            assert!(!constant_placed(gpu), "{gpu:#x}");
        }
        assert_eq!(constant_own_bytes(16), 16);
        assert_eq!(constant_own_bytes(480), 480);
        assert_eq!(constant_own_bytes(u32::MAX), 64 << 10);
        for size in [16, 256, 480, 64 << 10, u32::MAX] {
            assert!(constant_own_bytes(size).next_multiple_of(256) >= u64::from(constant_bytes(size)), "{size}");
        }
    }

    /// A constant buffer view off 256 bytes in its buffer's host copy is made
    /// on a copy of its own bytes, which begins on 256 and which a draw that
    /// reads the slot brings up to date; one on 256 bytes stays on its
    /// buffer's copy.
    /// From ScarlettPort f20a46c7f.
    #[test]
    fn a_constant_buffer_view_off_256_bytes_is_made() {
        if !cbv_exact() {
            return; // VICTORY_CBV_EXACT=1 runs it
        }
        let Some(host) = host() else {
            return; // no host GPU here
        };
        if crate::port_cbv::on() || !view_bytes() {
            return;
        }
        // SAFETY: a plain CPU-side heap of one view.
        let cpu: ID3D12DescriptorHeap = unsafe {
            host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                ..Default::default()
            })
        }
        .unwrap();
        // SAFETY: a live heap.
        let at = unsafe { cpu.GetCPUDescriptorHandleForHeapStart() };
        let memory = vec![0u8; 1 << 20];
        let start = (memory.as_ptr() as u64).next_multiple_of(64 << 10);
        for off in [0u64, 0x20, 0x40, 0xfe0] {
            let address = start + off;
            let Some(theirs) = crate::shadow::find(address, 480) else {
                continue;
            };
            let view = View::Constant(address, 480);
            let (home, gpu) = constant_home(address, 480).expect("a copy");
            assert!(constant_placed(gpu), "{off:#x}: {gpu:#x}");
            assert!(make(&view, at).expect("made").is_some(), "{off:#x}");
            if constant_placed(theirs.gpu(address)) {
                assert!(std::sync::Arc::ptr_eq(&home, &theirs));
                assert!(buffer_copy(&view).is_none(), "its buffer's copy, as before");
            } else {
                let (copy, from, len) = buffer_copy(&view).expect("its own bytes");
                assert!(std::sync::Arc::ptr_eq(&copy, &home));
                assert_eq!((from, len, home.span()), (address, 480, (address, 480)));
            }
        }
    }

    /// A constant buffer view larger than the host takes is cut to what it
    /// takes: the device, which such a view removes, stays.
    #[test]
    fn an_oversized_constant_buffer_view_leaves_the_device_alive() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        // SAFETY: a plain device query.
        let alive = || unsafe { host.device.GetDeviceRemovedReason() }.is_ok();
        // Made first: an allocation that fails on a removed device must not
        // end the test early.
        let (buffer, _) = host.upload_buffer(1 << 20).expect("an upload buffer");
        let memory = vec![0u8; 2 << 20];
        let at = (memory.as_ptr() as u64).next_multiple_of(64 << 10);
        for size in [969_472u32, 896_256] {
            assert!(make(&View::Constant(at, size), heap.cpu(0)).is_some());
            assert!(alive(), "a view of {size} bytes");
        }
        // SAFETY: a live upload buffer.
        heap.constant_at(1, &buffer, unsafe { buffer.GetGPUVirtualAddress() }, 969_472);
        assert!(alive(), "a view of the list's own memory");
        assert_eq!(constant_bytes(480), 512);
        assert_eq!(constant_bytes(64 << 10), 64 << 10);
        assert_eq!(constant_bytes(u32::MAX), 64 << 10);
    }

    /// The title writes another record to a slot while the upload of the
    /// first one's texture is under way: the flip that upload asks for keeps
    /// the first record's key, and a slot that would show nothing until then
    /// is not touched for the replaced record. From Vice-Tay 4d6a744.
    #[test]
    fn an_upload_cannot_publish_a_replacement_slot_record() {
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let record = |address| {
            let [index, generation] = crate::descriptor::constant_words(address, 256).unwrap();
            [VIEW_TAG, index, generation]
        };
        let slot = std::cell::Cell::new(record(0x10000));
        let handle = slot.as_ptr() as u64;
        let (view, uploaded) = view_and_key(handle);
        assert!(view.is_some() && uploaded != 0);
        assert_eq!(key_for_flip(handle, uploaded), uploaded);
        slot.set(record(0x20000));
        assert_ne!(record_key(handle), uploaded);
        assert_eq!(key_for_flip(handle, uploaded), uploaded, "the key read with the view");
        assert!(!heap.show_later(0, handle, uploaded));
    }

    /// A null 3D UAV made on the real device leaves it alive.
    #[test]
    fn null_3d_uav_is_accepted_by_the_device() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        let view = View::Unordered(0, 0, Some([28, 8, 0, 0, 0, 0, 0, 0, 0, 0]));
        null_for(&view, heap.cpu(0));
        // SAFETY: a plain device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    /// Dynamic slots stay taken until given back, and runs do not wrap.
    #[test]
    fn a_structured_view_made_raw_passes_the_host_check() {
        // 100 elements of 20 bytes from element 8, in a copy that starts 32
        // bytes before the view's memory: bytes 192..2192.
        let (first, count) = raw_window(32, 8, 100, 20).unwrap();
        assert_eq!((first, count), (48, 500));
        assert!(buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, first, count, 0, true, 4096));
        // the format a raw view must name; the structured one's is refused
        assert!(!buffer_view_ok(DXGI_FORMAT_UNKNOWN, first, count, 0, true, 4096));
        // past the buffer, not on 16 bytes, no elements
        assert!(!buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, first, count, 0, true, 2000));
        assert!(raw_window(4, 0, 100, 20).is_none());
        assert!(!buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, 0, 0, 0, true, 4096));
        // a structured view the host takes as it is
        assert!(buffer_view_ok(DXGI_FORMAT_UNKNOWN, 1, 10, 12, false, 4096));
    }

    /// The raw twin of a view shows the same bytes: typed and structured ones
    /// that begin on 16 bytes, whole dwords, none past the buffer.
    #[test]
    fn raw_twins_show_the_views_bytes() {
        let (u16s, u32s, none) = (DXGI_FORMAT(57), DXGI_FORMAT(42), DXGI_FORMAT_UNKNOWN);
        assert_eq!(twin_window(u32s, 4, 10, 0, false, 4096), Some((4, 10, 0)));
        assert_eq!(twin_window(u16s, 8, 7, 0, false, 4096), Some((4, 4, 0)));
        // the last dword would reach past the buffer
        assert_eq!(twin_window(u16s, 8, 7, 0, false, 30), Some((4, 3, 0)));
        assert_eq!(twin_window(none, 2, 3, 24, false, 4096), Some((12, 18, 0)));
        assert_eq!(twin_window(DXGI_FORMAT_R32_TYPELESS, 8, 5, 0, true, 4096), Some((8, 5, 0)));
        // where no raw view begins: from the 16 bytes below
        assert_eq!(twin_window(none, 1, 3, 24, false, 4096), Some((4, 20, 8)));
        assert_eq!(twin_window(u32s, 1, 10, 0, false, 4096), Some((0, 11, 4)));
        assert_eq!(twin_window(u32s, 1, 10, 0, false, 4), None);
    }

    /// A dynamic raw view stays inside its buffer: a range inside it is left
    /// as it is, one over its end keeps the dwords that fit, one wholly past
    /// it and one off the 16 bytes a raw view begins on are null views.
    /// From ProjectLeonida/mandy a07610787.
    #[test]
    fn raw_views_are_cut_to_their_buffer() {
        // inside: 16 dwords from dword 4 of a buffer of 128 bytes
        assert_eq!(raw_range(128, 16, 64), (Some((4, 16)), None));
        // to the end exactly
        assert_eq!(raw_range(128, 64, 64), (Some((16, 16)), None));
        // over the end: the 4 dwords from byte 112 on
        assert_eq!(raw_range(128, 112, 64), (Some((28, 4)), Some(RawCut::Shortened)));
        // a buffer whose width is not whole dwords: the last bytes are no dword
        assert_eq!(raw_range(126, 112, 64), (Some((28, 3)), Some(RawCut::Shortened)));
        // wholly past it, and from its end on
        assert_eq!(raw_range(128, 256, 16), (None, Some(RawCut::Past)));
        assert_eq!(raw_range(128, 128, 16), (None, Some(RawCut::Past)));
        // under a dword: one, as before; none when no dword is left
        assert_eq!(raw_range(128, 0, 2), (Some((0, 1)), Some(RawCut::Short)));
        assert_eq!(raw_range(2, 0, 2), (None, Some(RawCut::Past)));
        // not on 16 bytes (dword-aligned or not): null
        assert_eq!(raw_range(128, 8, 16), (None, Some(RawCut::Unaligned)));
        assert_eq!(raw_range(128, 6, 16), (None, Some(RawCut::Unaligned)));
        // a length that is not whole dwords: the whole dwords of it
        assert_eq!(raw_range(128, 0, 10), (Some((0, 2)), None));
        // more dwords than a view can count, of a buffer that has them
        assert_eq!(raw_range(1 << 36, 0, 1 << 35), (Some((0, u32::MAX)), Some(RawCut::Shortened)));
    }

    /// What a slot is made as is made beside the heap and copied in whole: the
    /// slot's descriptor is the one the view has, and each thread makes its
    /// own.
    /// A texture view copied from the thread's cache (`VICTORY_SYNC_VIEW_CACHE`)
    /// is the descriptor made afresh, made once; another host copy of the
    /// texture's has it made again, as made afresh for that one.
    #[test]
    fn a_cached_texture_view_is_the_one_made_afresh() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let (Some(_), Some(at)) = (host(), staged(false, 0)) else {
            return; // no host GPU here
        };
        // 256x256 BC7, nine levels.
        let desc = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = crate::resource::placed_bytes(&desc).unwrap();
        // SAFETY: memory of our own that stays.
        let memory = unsafe { VirtualAlloc(std::ptr::null(), whole as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        let texture = crate::resource::texture_at(memory as u64, &desc).unwrap();
        let Some(copy) = crate::resource::host_copy(texture) else {
            return; // the host made none
        };
        let bytes = |at: D3D12_CPU_DESCRIPTOR_HANDLE| {
            let mut bytes = [0u8; 32];
            assert!(crate::host::read_into(at.ptr as *const u8, &mut bytes));
            bytes
        };
        let stats = || [0, 1, 2].map(|i| VIEW_CACHE_STATS[i].load(Relaxed));
        // Its own view, and one of its levels 2 on.
        let mut levels = [98u32, 4, 5768, 0, 2, u32::MAX, 0, 0, 0, 0];
        for view in [View::Shader(texture as usize, None), View::Shader(texture as usize, Some(levels))] {
            assert!(make_twinned(&view, at, None).flatten().is_some());
            let fresh = bytes(at);
            null_view(at);
            assert_ne!(bytes(at), fresh);
            let [hits, made, again] = stats();
            assert!(make_twinned_from_cache(&view, at, None).flatten().is_some());
            assert_eq!(bytes(at), fresh, "made and kept");
            assert_eq!(stats(), [hits, made + 1, again]);
            null_view(at);
            let kept = make_twinned_from_cache(&view, at, None).flatten();
            assert_eq!(kept.as_ref().map(windows::core::Interface::as_raw), Some(windows::core::Interface::as_raw(&copy.texture)));
            assert_eq!(bytes(at), fresh, "copied");
            assert_eq!(stats(), [hits + 1, made + 1, again]);
        }
        // The same description of another texture is another view.
        let mut other = desc;
        other[4] = 128;
        // SAFETY: as above.
        let elsewhere = unsafe { VirtualAlloc(std::ptr::null(), whole as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        let other = crate::resource::texture_at(elsewhere as u64, &other).unwrap();
        levels[4] = 0;
        let view = View::Shader(other as usize, Some(levels));
        if crate::resource::host_copy(other).is_some() {
            assert!(make_twinned(&view, at, None).flatten().is_some());
            let fresh = bytes(at);
            let [hits, made, again] = stats();
            assert!(make_twinned_from_cache(&view, at, None).flatten().is_some());
            assert_eq!(bytes(at), fresh);
            assert_eq!(stats(), [hits, made + 1, again]);
        }
        // Levels made whole from the store since: made again.
        let view = View::Shader(texture as usize, None);
        let was = copy.prefilled.swap(3, Relaxed);
        assert!(make_twinned(&view, at, None).flatten().is_some());
        let fresh = bytes(at);
        null_view(at);
        let [hits, made, again] = stats();
        assert!(make_twinned_from_cache(&view, at, None).flatten().is_some());
        assert_eq!(bytes(at), fresh);
        assert_eq!(stats(), [hits, made + 1, again + 1]);
        copy.prefilled.store(was, Relaxed);
    }

    #[test]
    fn views_are_made_beside_the_heap_and_copied_in() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        let (Some(a), Some(b)) = (staged(false, 0), staged(false, 1)) else {
            return;
        };
        assert_ne!(a.ptr, b.ptr);
        assert_ne!(Some(a.ptr), std::thread::spawn(|| staged(false, 0).map(|h| h.ptr)).join().unwrap());
        let (buffer, _) = host.shared_buffer(1 << 16).unwrap();
        let index = heap.dynamic(1).unwrap();
        let bytes = |at: D3D12_CPU_DESCRIPTOR_HANDLE| {
            let mut bytes = [0u8; 32];
            crate::host::read_into(at.ptr as *const u8, &mut bytes).then_some(bytes)
        };
        heap.raw_at(index, &buffer, 64, 1024);
        let (slot, beside) = (bytes(heap.cpu(index)), bytes(staged(false, 0).unwrap()));
        assert_eq!(slot, beside, "copied as it was made");
        heap.null_raw_at(index);
        assert_ne!(bytes(heap.cpu(index)), slot, "another view since");
        // SAFETY: a plain query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    /// A raw view moved on by some dwords says so in its descriptor, on a
    /// card whose descriptors are what we take them for; on another nothing
    /// is changed.
    #[test]
    fn a_raw_view_is_moved_only_where_its_descriptor_says_where_it_is() {
        let (Some(host), Some(at)) = (host(), staged(false, 1)) else {
            return; // no host GPU here
        };
        let (buffer, _) = host.shared_buffer(1 << 16).unwrap();
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: 8,
                    NumElements: 100,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        // SAFETY: this thread's slot, a live buffer.
        let start = unsafe {
            host.device.CreateShaderResourceView(&buffer, Some(&desc), at);
            buffer.GetGPUVirtualAddress() + 32
        };
        let words = || {
            let mut bytes = [0u8; 32];
            assert!(crate::host::read_into(at.ptr as *const u8, &mut bytes));
            bytes
        };
        let before = words();
        assert!(!move_raw(at, start + 16, 400, 8), "another address");
        assert!(!move_raw(at, start, 404, 8), "another size");
        assert!(!move_raw(at, start, 400, 400), "nothing left");
        assert_eq!(words(), before);
        if move_raw(at, start, 400, 8) {
            let moved = words();
            assert_eq!(moved[..8], (start + 8).to_le_bytes());
            assert_eq!(moved[8..12], 392u32.to_le_bytes());
            assert_eq!(moved[12..], before[12..]);
        } else {
            assert_eq!(words(), before);
        }
    }

    /// `VICTORY_TWIN_BIAS`: off with 0, on with any other value, and unset on
    /// unless raw twins in list slots are moved and the card's descriptors
    /// are ones `move_raw` changes. A bias goes in bits 24..27 of the word.
    /// From ProjectLeonida/mandy 1bb188cf5.
    #[test]
    fn twin_bias_is_on_where_twins_cannot_be_moved() {
        use std::ffi::OsStr;
        assert!(!twin_bias_wanted(Some(OsStr::new("0")), false, false));
        assert!(twin_bias_wanted(Some(OsStr::new("1")), true, true));
        assert!(!twin_bias_wanted(None, true, true), "an RX 9070 XT: every twin moved");
        assert!(twin_bias_wanted(None, true, false), "an RX 6800 (mandy): host pointers");
        assert!(twin_bias_wanted(None, false, true), "list slots not moved (NVIDIA)");
        use victory_shader::emit::{VIEW_INTEGER, VIEW_STRIDE_BITS};
        assert_eq!(with_twin_bias(4 | VIEW_INTEGER, 8), 4 | VIEW_INTEGER | 8 << 24);
        assert_eq!(with_twin_bias(4 | 12 << 24, 0), 4);
        assert_eq!(with_twin_bias(4, 12) & VIEW_STRIDE_BITS, 4, "the stride stays");
    }

    /// The card's own answer: a raw view made in a heap it does not see and
    /// moved on 8 bytes by `move_raw`, copied to a heap it sees, reads from
    /// its new first byte (`Load4(0)` gives dwords 6..9 of the buffer: the
    /// view began at 16). Where `move_raw` refuses (the startup probe says
    /// so too), nothing is read. From ProjectLeonida/mandy 605379ac6 (its
    /// off-alignment readback probe), cut down to the moved view.
    #[test]
    fn a_moved_raw_view_reads_from_its_new_first_byte_on_the_card() {
        use windows::core::s;
        const SOURCE: &str = r#"
#define RS "DescriptorTable(SRV(t0), UAV(u0))"
ByteAddressBuffer source : register(t0);
RWByteAddressBuffer target : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() { target.Store4(0, source.Load4(0)); }
"#;
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let movable = raw_views_movable(&host.device);
        let (Some((source, values)), Some((target, result))) = (host.shared_buffer(4096), host.shared_buffer(4096)) else {
            return;
        };
        let words: [u32; 16] = std::array::from_fn(|i| 0x5100_0000 + i as u32);
        // SAFETY: mapped buffers of 4096 bytes.
        unsafe {
            values.cast::<[u32; 16]>().write(words);
            result.cast::<[u32; 16]>().write([0xdead_beef; 16]);
        }
        // SAFETY: plain heap creations.
        let (cpu, visible): (ID3D12DescriptorHeap, ID3D12DescriptorHeap) = unsafe {
            let desc = |flags| D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 2, Flags: flags, NodeMask: 0 };
            (
                host.device.CreateDescriptorHeap(&desc(D3D12_DESCRIPTOR_HEAP_FLAG_NONE)).unwrap(),
                host.device.CreateDescriptorHeap(&desc(D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE)).unwrap(),
            )
        };
        let step = unsafe { host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) } as usize;
        let at = unsafe { cpu.GetCPUDescriptorHandleForHeapStart() };
        let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV { FirstElement: 4, NumElements: 8, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW },
            },
        };
        // SAFETY: our own CPU heap's slot, a live buffer.
        let start = unsafe {
            host.device.CreateShaderResourceView(&source, Some(&srv), at);
            source.GetGPUVirtualAddress() + 16
        };
        let moved = move_raw(at, start, 32, 8);
        assert_eq!(moved, movable, "the startup probe and move_raw agree");
        eprintln!("move_raw on this card's CPU descriptors: {moved}");
        if !moved {
            return;
        }
        let code = crate::host::compile(SOURCE, s!("main"), s!("cs_5_1")).unwrap();
        // SAFETY: as in the probe: every binding and buffer stays live until
        // the list has run (`execute` waits).
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).unwrap();
            let pipeline: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                    ..Default::default()
                })
                .unwrap();
            let first = visible.GetCPUDescriptorHandleForHeapStart();
            host.device.CopyDescriptorsSimple(1, first, at, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV { FirstElement: 0, NumElements: 16, Flags: D3D12_BUFFER_UAV_FLAG_RAW, ..Default::default() },
                },
            };
            let second = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: first.ptr + step };
            host.device.CreateUnorderedAccessView(&target, None::<&ID3D12Resource>, Some(&uav), second);
            let list = host.new_list().unwrap();
            list.list.SetDescriptorHeaps(&[Some(visible.clone())]);
            list.list.SetComputeRootSignature(&root);
            list.list.SetPipelineState(&pipeline);
            list.list.SetComputeRootDescriptorTable(0, visible.GetGPUDescriptorHandleForHeapStart());
            list.list.Dispatch(1, 1, 1);
            list.close();
            host.execute(&[&list]);
            host.device.GetDeviceRemovedReason().unwrap();
            let got = result.cast::<[u32; 4]>().read_volatile();
            assert_eq!(got, [words[6], words[7], words[8], words[9]], "the moved view reads from 24 bytes in");
        }
    }

    /// With `VICTORY_EXACT_RAW_TWINS` on, a raw twin 8 bytes off 16 made in a
    /// list slot is moved to the view's own first byte, not left null; off, or
    /// in a slot of no heap of this thread's, it is not. A descriptor shaped as
    /// AMD's (address, bytes, flags) stands for the card's.
    /// From voidopcode/vilocity 9b29c08c9.
    #[test]
    fn twins_off_16_bytes_in_list_slots_get_their_own_first_byte() {
        let start = 0x1_2345_6780u64;
        let made = [start as u32, (start >> 32) as u32, 400, 0x1234_5678];
        let mut slots = [made; 2];
        let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: slots.as_mut_ptr() as usize };
        let other = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: at.ptr + 16 };
        let was = LIST_VIEWS_RANGE.with(std::cell::Cell::get);
        LIST_VIEWS_RANGE.with(|r| r.set((at.ptr, at.ptr + 16)));
        assert!(!is_cpu_staged_slot(at, false), "switch off: null, as before");
        assert!(!is_cpu_staged_slot(other, true), "not a list slot");
        assert!(is_cpu_staged_slot(at, true) && move_raw(at, start, 400, 8));
        LIST_VIEWS_RANGE.with(|r| r.set(was));
        let moved = start + 8;
        assert_eq!(slots[0], [moved as u32, (moved >> 32) as u32, 392, 0x1234_5678]);
        assert_eq!(slots[1], made);
    }

    /// Views that begin where no host view can: raw ones off 16 bytes,
    /// structured ones off their elements (and off 16 bytes, where they are
    /// made raw), typed ones off theirs.
    #[test]
    fn views_off_their_elements_are_told() {
        // the colour table bakes' parameter block: raw, 8 bytes into its window
        assert!(off_elements(8, 0, true, 4, true));
        assert!(!off_elements(0, 0, true, 4, true));
        assert!(!off_elements(48, 0, true, 4, true));
        // 456-byte elements: at one of them, on 16 bytes, at neither
        assert!(!off_elements(456, 456, false, 0, true));
        assert!(!off_elements(32, 456, false, 0, true));
        assert!(off_elements(100, 456, false, 0, true));
        // A typed view of 12-byte elements on 16 bytes and not on an element.
        assert!(off_elements(23_702_896, 0, false, 12, true));
        assert!(!off_elements(48, 0, false, 12, true));
        assert!(!off_elements(12, 0, false, 4, true));
        assert!(off_elements(12, 0, false, 8, true));
        // With no raw twin, a structured view is read as raw at its own slot.
        assert!(off_elements(56, 56, false, 0, false));
        assert!(!off_elements(56, 56, false, 0, true));
        assert!(!off_elements(112, 56, false, 0, false));
    }

    /// Such a view is made on a copy of its own bytes, and that copy is the one
    /// brought up to date for it; another's is its buffer's.
    #[test]
    fn views_off_their_elements_get_a_copy_of_their_bytes() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let memory = vec![0u64; 1 << 13];
        let start = (memory.as_ptr() as u64).next_multiple_of(4096);
        // SAFETY: a plain CPU-side heap of one view.
        let cpu: ID3D12DescriptorHeap = unsafe {
            host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                ..Default::default()
            })
        }
        .unwrap();
        // SAFETY: a live heap.
        let at = unsafe { cpu.GetCPUDescriptorHandleForHeapStart() };
        // Memory placed at `address`, seen as the title passes it: raw, 32
        // dwords, or four 456-byte elements.
        let view = |address: u64, raw: bool| {
            let resource: [u32; 14] = [1, 0, 0, 0, 4 * 456, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
            let mut desc = [0u32; 16];
            let words = if raw {
                [39, 1, 5768, 0, 0, 0, 32, 0, 1, 0]
            } else {
                [0, 1, 5768, 0, 0, 0, 4, 456, 0, 0]
            };
            desc[..10].copy_from_slice(&words);
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(false, resource, desc)
        };
        let width = |v: &View| {
            let made = make(v, at).expect("a view").expect("a buffer");
            // SAFETY: a live buffer.
            unsafe { made.GetDesc() }.Width
        };
        for (off, raw, len) in [(8, true, 128u64), (8, false, 4 * 456)] {
            let v = view(start + off, raw);
            assert_eq!(width(&v), len.next_multiple_of(256));
            let (copy, address, bytes) = buffer_copy(&v).unwrap();
            assert_eq!((copy.span(), address, bytes), ((start + off, len), start + off, len));
        }
        // Register the backing range so the host copy starts at `start`,
        // independent of the loose memory window that contains the allocation.
        let mut v = view(start, false);
        let View::Placed(_, _, desc) = &mut v else { unreachable!() };
        desc[4] = 1; // FirstElement, at byte offset 456 in the copy
        desc[6] = 3; // NumElements
        let key = start as usize;
        crate::shadow::register(key, start, 4 * 456, false);
        let made = make(&v, at);
        let refreshed = buffer_copy(&v);
        crate::shadow::unregister(key, start);
        let made = made.expect("a view").expect("a buffer");
        let (copy, address, bytes) = refreshed.unwrap();
        assert_eq!((address, bytes), (start + 456, 3 * 456));
        assert_eq!(made, copy.buffer, "the descriptor and refresh share a copy");
        if victory_shader::emit::raw_views() == 0 {
            assert_eq!(copy.span(), (address, bytes));
            eprintln!("the structured slot without a raw twin uses a view-relative copy");
        } else {
            assert_eq!(copy.span(), (start, 4 * 456));
        }
        for (off, raw) in [(16, true), (32, false)] {
            let v = view(start + off, raw);
            let (copy, ..) = buffer_copy(&v).unwrap();
            assert_ne!(copy.span().0, start + off, "its buffer's copy");
            // SAFETY: a live buffer.
            assert_eq!(width(&v), unsafe { copy.buffer.GetDesc() }.Width);
        }
    }

    /// The queue of textures picked by index serves the first looks the
    /// newest write and the oldest in turns, the slots looked at before
    /// in turns with them (on even frames first); a
    /// slot whose memory is not there is looked at again after
    /// 1, 2, 4 frames up to the limit; and what the pass reports about a
    /// slot written again meanwhile is dropped.
    /// The queue's index by due frame and its kinds' counts stay those of its
    /// slots through any run of writes, looks, holds and uploads, so the due
    /// slots and the census taken from them are the walk's. From
    /// ProjectLeonida/mandy 716fc15d7.
    #[test]
    fn the_texture_queue_index_by_due_follows_its_slots() {
        let mut q = TextureQueue::default();
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for round in 0..20_000u64 {
            let frame = round / 20;
            let index = (next() % 200) as u32;
            let write = q.slots.get(&index).map_or(0, |w| w.write);
            match next() % 9 {
                0 | 1 => q.written(index, frame, frame + next() % 4, next() % 3 == 0),
                2 => q.changed(index, frame, frame + next() % 3, 1),
                3 => q.later(index, write, frame, 1 + next() % 8),
                4 => q.hold(index, write, frame + next() % 16),
                5 => _ = q.room(frame),
                6 => q.partly(index, write, frame + next() % 4, next() % 4096),
                7 => q.recheck(index, write, frame + next() % 4, (1, 2), 3, 1, frame),
                _ => q.done(index, write),
            }
            let by_due: std::collections::BTreeSet<(u64, u32)> = q.slots.iter().map(|(&i, w)| (w.due, i)).collect();
            assert_eq!(q.by_due, by_due, "round {round}");
            let mut kinds = [0u64; 3];
            q.slots.values().for_each(|w| kinds[waiting_kind(w)] += 1);
            assert_eq!(q.kinds, kinds, "round {round}");
            let mut walked: Vec<u32> = q.slots.iter().filter(|(_, w)| w.due <= frame).map(|(&i, _)| i).collect();
            walked.sort_unstable();
            let mut indexed: Vec<u32> = q.due_entries(frame).map(|(i, _)| i).collect();
            indexed.sort_unstable();
            assert_eq!(indexed, walked, "round {round}");
        }
    }

    /// The queue in 16 shards (`VICTORY_TEXTURE_SHARDS`) given the same run
    /// of writes, looks, holds and uploads as one queue: every slot with the
    /// same entry (write numbers included), the same census, the same slots
    /// served in the same order, and the same number of the last write.
    #[test]
    fn the_texture_queue_in_shards_is_the_one_queue() {
        let one = TextureShards::new(std::sync::Arc::new(Queued::new(256)), 1);
        let many = TextureShards::new(std::sync::Arc::new(Queued::new(256)), 16);
        assert_eq!(many.shards.len(), 16);
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for round in 0..30_000u64 {
            let frame = round / 25;
            let index = (next() % 250) as u32;
            let (op, a, b, c) = (next() % 10, next(), next(), next());
            let mut back = [0usize; 2];
            for (k, shards) in [&one, &many].into_iter().enumerate() {
                let write = shards.of(index).slots.get(&index).map_or(0, |w| w.write);
                match op {
                    0 | 1 => shards.of(index).written(index, frame, frame + a % 4, b % 3 == 0),
                    2 => shards.of(index).changed(index, frame, frame + a % 3, 1),
                    3 => shards.of(index).later(index, write, frame, 1 + a % 8),
                    4 => shards.of(index).hold(index, write, frame + a % 16),
                    5 => shards.each(|q| back[k] += q.room(frame)),
                    6 => shards.of(index).partly(index, write, frame + a % 4, b % 4096),
                    7 => shards.of(index).recheck(index, write, frame + a % 4, (1, 2), 3, 1, frame),
                    8 => {
                        let slots = [index, (index + 7) % 250, (index + 100) % 250];
                        shards.for_slots(slots, |q, slot| q.changed(slot, frame, frame + c % 2, 3));
                    }
                    _ => shards.of(index).done(index, write),
                }
            }
            assert_eq!(back[0], back[1], "round {round}");
            assert_eq!(one.writes(), many.writes(), "round {round}");
            if round % 97 == 0 || op == 5 {
                let mut a: Vec<(u32, Waiting)> = Vec::new();
                one.each(|q| a.extend(q.slots.iter().map(|(&i, w)| (i, *w))));
                let mut b: Vec<(u32, Waiting)> = Vec::new();
                many.each(|q| b.extend(q.slots.iter().map(|(&i, w)| (i, *w))));
                // (Less the clock's times: `since`, `away`.)
                for e in a.iter_mut().chain(b.iter_mut()) {
                    (e.1.since, e.1.away) = (0, 0);
                }
                a.sort_unstable_by_key(|e| e.0);
                b.sort_unstable_by_key(|e| e.0);
                assert_eq!(a, b, "round {round}");
                for max in [1, 7, 64, 1000] {
                    let (due1, census1) = one.all_due_and_census(frame, true);
                    let (due2, census2) = many.all_due_and_census(frame, true);
                    assert_eq!(census1, census2, "round {round}");
                    assert_eq!(TextureQueue::in_order(due1, frame, max), TextureQueue::in_order(due2, frame, max), "round {round}");
                }
            }
        }
    }

    /// Lock waits of the queue under six threads writing texture views as the
    /// title's recording threads do, one queue against 16 shards (offline
    /// measure, `cargo test --release -p victory-gpu texture_queue_shards_bench
    /// -- --ignored --nocapture`).
    #[test]
    #[ignore]
    fn texture_queue_shards_bench() {
        for n in [1usize, 4, 16, 64] {
            let shards = std::sync::Arc::new(TextureShards::new(std::sync::Arc::new(Queued::new(1 << 18)), n));
            let began = std::time::Instant::now();
            let threads: Vec<_> = (0..6u32)
                .map(|t| {
                    let shards = shards.clone();
                    std::thread::spawn(move || {
                        let mut seed = 0x9e37_79b9_7f4a_7c15u64 ^ u64::from(t);
                        for i in 0..400_000u64 {
                            seed ^= seed << 13;
                            seed ^= seed >> 7;
                            seed ^= seed << 17;
                            let index = (seed % (1 << 18)) as u32;
                            let frame = i / 2000;
                            if seed % 5 == 0 {
                                shards.of(index).remove(index);
                            } else {
                                shards.of(index).written(index, frame, 0, false);
                            }
                        }
                    })
                })
                .collect();
            threads.into_iter().for_each(|t| t.join().unwrap());
            let ns = began.elapsed().as_nanos() as f64 / (6.0 * 400_000.0);
            let mut census = [0u64; 5];
            shards.each(|q| census[0] += q.slots.len() as u64);
            println!("texture queue in {n:2} shards: {ns:.0} ns of wall time per write and thread, 6 threads ({} slots left)", census[0]);
        }
    }

    #[test]
    fn the_texture_queue_serves_the_newest_writes_first() {
        let mut q = TextureQueue::default();
        // Slots 10..18 written in frames 1..9, slot 5 last.
        for i in 0..8u32 {
            q.written(10 + i, u64::from(i) + 1, 0, false);
        }
        q.written(5, 9, 0, false);
        let order: Vec<u32> = q.due(9, 100).into_iter().map(|d| d.0).collect();
        // newest, oldest, newest, oldest, and so on
        assert_eq!(order, [5, 10, 17, 11, 16, 12, 15, 13, 14]);
        assert_eq!(q.due(9, 2).len(), 2);
        assert_eq!(q.census(9), [9, 9, 0, 0, 8]);
        // Slot 17's memory is not mapped: again next frame, then in 2, 4, 4.
        let write = |q: &TextureQueue, index: u32| q.due(u64::MAX, 100).iter().find(|d| d.0 == index).unwrap().1;
        let w17 = write(&q, 17);
        let mut frame = 9;
        for wait in [1, 2, 4, 4] {
            q.later(17, w17, frame, 4);
            assert!(!q.due(frame + wait - 1, 100).iter().any(|d| d.0 == 17));
            frame += wait;
            // Due again; these even frames start with a retry.
            assert_eq!(q.due(frame, 100)[0].0, 17);
        }
        assert_eq!(q.census(9)[2], 1);
        q.done(17, w17);
        assert!(!q.due(u64::MAX, 100).iter().any(|d| d.0 == 17));
        // Uploaded with part of its memory there: kept, with what was there.
        let w16 = write(&q, 16);
        q.partly(16, w16, 12, 4096);
        assert_eq!(q.mapped(16), 4096);
        assert_eq!(q.due(12, 100)[0].0, 16);
        // The title writes slot 16 again while the pass works on it: what
        // the pass then says about the old write changes nothing.
        q.written(16, 13, 0, false);
        q.done(16, w16);
        q.later(16, w16, 13, 4);
        assert_eq!(q.mapped(16), 0);
        assert_eq!(q.due(13, 100)[0].0, 16);
        // A draw that makes the host slot (`seen`) keeps what the queue knows,
        let w15 = write(&q, 15);
        q.partly(15, w15, 20, 8192);
        q.written(15, 14, 0, true);
        assert_eq!(q.mapped(15), 8192);
        // and queues a slot the queue did not hold.
        q.written(99, 14, 0, true);
        assert!(q.due(14, 100).iter().any(|d| d.0 == 99));
        // A write due later (a table's slot) is not handed out before.
        q.written(98, 14, 16, false);
        assert!(!q.due(15, 100).iter().any(|d| d.0 == 98));
        assert!(q.due(16, 100).iter().any(|d| d.0 == 98));
    }

    /// A backlog of retries does not keep the slots never looked at out of
    /// a pass: the two in turns, and the first pick, of the classes and of
    /// the newest and oldest first looks, rotating by frame (DexNom/VIctory
    /// 5f4c3df's test, brought over); `VICTORY_TEXTURE_INTERLEAVE=0`'s
    /// order serves every retry first.
    #[test]
    fn texture_queue_keeps_first_looks_in_a_retry_backlog() {
        let mut q = TextureQueue::default();
        for index in 0..10 {
            q.written(index, 0, 0, false);
        }
        for (index, write) in q.due(0, 10) {
            q.later(index, write, 0, 4);
        }
        for index in 10..20 {
            q.written(index, 1, 1, false);
        }
        let slots = |frame, max| q.due(frame, max).into_iter().map(|d| d.0).collect::<Vec<_>>();
        assert_eq!(slots(1, 4), [19, 9, 10, 8]);
        assert_eq!(slots(2, 4), [9, 10, 8, 19]);
        // If time or bytes run out after one item, both classes get a
        // first turn; old and newly written first-look slots do as well.
        assert_eq!(slots(3, 1), [10]);
        assert_eq!(slots(4, 1), [9]);
        assert_eq!(slots(5, 1), [19]);
        assert!(slots(5, 0).is_empty());
        let before = |frame, max| TextureQueue::retries_first(q.all_due(frame), max).into_iter().map(|d| d.0).collect::<Vec<_>>();
        assert_eq!(before(1, 4), [9, 8, 7, 6]);
    }

    /// What [`TextureQueue::trimmed`] leaves orders the same as all of it,
    /// in both orders, at every count and frame.
    #[test]
    fn trimmed_due_orders_as_all_of_it() {
        // Writes in a scrambled order; about a third are retries.
        let due = |n: u64| -> Due {
            let mut d = Due::default();
            for i in 0..n {
                let write = (i * 7919) % n + 1;
                d[usize::from(i % 3 != 0)].push((i / 5, i as u32, write));
            }
            d
        };
        for n in [0u64, 1, 2, 5, 17, 64, 301] {
            for max in [1usize, 2, 3, 4, 7, 10, 50, 400] {
                for frame in 0..4 {
                    let all = TextureQueue::interleaved(due(n), frame, max);
                    let some = TextureQueue::interleaved(TextureQueue::trimmed(due(n), max), frame, max);
                    assert_eq!(all, some, "interleaved n={n} max={max} frame={frame}");
                }
                let all = TextureQueue::retries_first(due(n), max);
                let some = TextureQueue::retries_first(TextureQueue::trimmed(due(n), max), max);
                assert_eq!(all, some, "retries first n={n} max={max}");
            }
        }
    }

    /// Slots held back for lack of room on the card are not handed out
    /// until their frame, keep their place, are not counted as waiting
    /// for their memory, and all come back at once when the card has room;
    /// a slot written again meanwhile is the title's new write.
    #[test]
    fn slots_held_for_lack_of_room_come_back_when_there_is_room() {
        let mut q = TextureQueue::default();
        for i in 0..4u32 {
            q.written(20 + i, 1, 0, false);
        }
        let due = q.due(1, 100);
        assert_eq!(due.len(), 4);
        // The card is full: slots 20 and 21 are held back until frame 101.
        for &(index, write) in due.iter().filter(|d| d.0 < 22) {
            q.hold(index, write, 101);
        }
        let now: Vec<u32> = q.due(2, 100).into_iter().map(|d| d.0).collect();
        assert!(!now.contains(&20) && !now.contains(&21));
        assert!(now.contains(&22) && now.contains(&23));
        assert_eq!(q.census(2)[2], 0, "held slots do not wait for their memory");
        // Due again at their frame, in the order they had.
        assert_eq!(q.due(101, 100), due);
        // Slot 21 is written again while held: due as written.
        q.written(21, 3, 0, false);
        assert!(q.due(3, 100).iter().any(|d| d.0 == 21));
        // Room again at frame 5: slot 20 is due at once, and only it was
        // still held as it was.
        assert_eq!(q.room(5), 1);
        assert!(q.due(5, 100).iter().any(|d| d.0 == 20));
        assert_eq!(q.room(6), 0);
    }

    /// Textures smaller than the 4 KiB head, back to back: the colour tables
    /// far buildings take their walls' tint from are 256 bytes each. Writing
    /// any of them leaves the others; one written where another lies still
    /// takes its place. From trustno1 71add4c99.
    #[test]
    fn small_neighbours_stay() {
        let mut spans = Spans::default();
        assert_eq!(spans.rule, Rule::Start);
        let at = 0xc_042b_e000u64;
        let table = |from: u64| (at + from, at + from + 0x100);
        let (a, b, c) = (table(0), table(0x100), table(0xa00));
        assert!(spans.note(76_523, a.0, a.1, true).is_empty());
        assert!(spans.note(97_420, b.0, b.1, true).is_empty());
        assert!(spans.note(127_320, c.0, c.1, true).is_empty());
        assert!(spans.note(76_523, a.0, a.1, true).is_empty());
        assert_eq!(spans.slots_at(a.0), vec![76_523]);
        assert_eq!(spans.slots_at(b.0), vec![97_420]);
        // Inside another's bytes: that one is stale, its neighbour is not.
        assert_eq!(spans.note(5, a.0 + 0x80, a.0 + 0x180, true), vec![76_523, 97_420]);
        assert_eq!(spans.slots_at(c.0), vec![127_320]);
        // At the same start with another length, as before.
        assert_eq!(spans.note(6, c.0, c.0 + 0x400, true), vec![127_320]);
        // A larger texture's head is its first 4 KiB, as before.
        let big = 0xb_86bf_8000u64;
        assert!(spans.note(7, big, big + 0x2c000, true).is_empty());
        assert_eq!(spans.note(8, big + 0x800, big + 0x800 + 0x2c000, true), vec![7]);
        assert!(spans.note(9, big + 0x2800, big + 0x2800 + 0x2c000, true).is_empty());
    }

    /// Small textures packed side by side in a block (0x300 bytes each,
    /// 0xd00 apart): under the old rule (`VICTORY_STALE_TEXTURES=head`) each
    /// made the other stale. From ReVIctory 6a5eb5672.
    #[test]
    fn small_textures_beside_one_another_in_a_block_stay() {
        let (a, b) = (0xb_4945_e300u64, 0xb_4945_f000u64);
        let mut spans = Spans::default();
        for _ in 0..3 {
            assert!(spans.note(11_863, a, a + 0x300, true).is_empty());
            assert!(spans.note(11_931, b, b + 0x300, true).is_empty());
        }
        let mut all = spans.slots_in(0, u64::MAX);
        all.sort_unstable();
        assert_eq!(all, [11_863, 11_931]);
        // One that does overlap the first still replaces it.
        assert_eq!(spans.note(7, a + 0x100, a + 0x400, true), [11_863]);
        let mut head = Spans { rule: Rule::Head, ..Default::default() };
        assert!(head.note(11_863, a, a + 0x300, true).is_empty());
        assert_eq!(head.note(11_931, b, b + 0x300, true), [11_863]);
        assert_eq!(head.note(11_863, a, a + 0x300, true), [11_931]);
    }

    /// Views at address 0 describe no memory: the title writes them one
    /// after the other, each of its own size, and none makes another stale
    /// (108,157 of a run's 139,485 stale views were these). From trustno1
    /// 71add4c99 and ReVIctory 6a5eb5672.
    #[test]
    fn views_of_no_memory_take_no_place() {
        for rule in [Rule::Start, Rule::Head, Rule::Overlap] {
            let mut spans = Spans { rule, ..Default::default() };
            assert!(spans.note(11_680, 0, 0x1000, true).is_empty());
            assert!(spans.note(11_681, 0, 0x4000, true).is_empty());
            assert!(spans.note(11_682, 0, 0xc0_0000, true).is_empty());
            assert!(spans.slots_at(0).is_empty(), "{rule:?}");
            // One that had memory and is written with none is forgotten there.
            let at = 0xc_042b_e000u64;
            assert!(spans.note(3, at, at + 0x100, true).is_empty());
            assert!(spans.note(3, 0, 0x100, true).is_empty());
            assert!(spans.slots_at(at).is_empty(), "{rule:?}");
        }
    }

    /// Textures of which only the smallest levels are held, packed into
    /// one another's address range (the three of run 188: 0x2c000 bytes
    /// each at full size, their starts 0x2000 and 0x4000 apart): writing
    /// any of them, in any order and again, leaves the others.
    #[test]
    fn packed_neighbours_stay() {
        let mut spans = Spans::default();
        assert_eq!(spans.rule, Rule::Start);
        let at = 0xb_86bf_8000u64;
        let (a, b, c) = (at, at + 0x2000, at + 0x6000);
        assert!(spans.note(105_998, a, a + 0x2c000, true).is_empty());
        assert!(spans.note(106_004, b, b + 0x2c000, true).is_empty());
        assert!(spans.note(108_521, c, c + 0x2c000, true).is_empty());
        // The first written again (as a title does when levels arrive),
        // from another slot too: its span reaches over the other two.
        assert!(spans.note(7, a, a + 0x2c000, true).is_empty());
        assert!(spans.note(106_004, b, b + 0x2c000, true).is_empty());
        let mut all = spans.slots_in(0, u64::MAX);
        all.sort_unstable();
        assert_eq!(all, [7, 105_998, 106_004, 108_521]);
        // A draw makes a slot of the second texture: it is one of them.
        assert!(spans.note(9, b, b + 0x2c000, false).is_empty());
        assert_eq!(spans.by_slot.get(&9), Some(&b));
    }

    /// A texture written where another starts replaces it: at the same
    /// address with another length, or inside the block of its smallest
    /// levels. The packed neighbours of the one replaced stay.
    #[test]
    fn a_texture_written_at_the_start_of_another_replaces_it() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        // Another length from the same start: slot 1 is stale, slot 2 not.
        assert_eq!(spans.note(3, at, at + 0xb000, true), [1]);
        // A start inside the first 4 KiB of slot 3's texture: stale too.
        assert_eq!(spans.note(4, at + 0x800, at + 0x1800, true), [3]);
        // And the other way: a texture that starts just before one.
        assert_eq!(spans.note(5, at + 0x1800, at + 0x4800, true), [2]);
        let mut left = spans.slots_in(0, u64::MAX);
        left.sort_unstable();
        assert_eq!(left, [4, 5]);
        // Exactly 4 KiB apart: both there.
        assert!(spans.note(6, at + 0x2800, at + 0x3800, true).is_empty());
        // A draw's view that clashes is left out, and nothing is stale.
        assert!(spans.note(8, at + 0x900, at + 0x2900, false).is_empty());
        assert_eq!(spans.by_slot.get(&8), None);
        assert_eq!(spans.by_slot.len(), 3);
    }

    /// A slot written with another texture leaves its old span; the same
    /// view written again changes nothing.
    #[test]
    fn a_slot_rewritten_moves_to_its_new_span() {
        let mut spans = Spans::default();
        assert!(spans.note(1, 0x10000, 0x3c000, true).is_empty());
        assert!(spans.note(2, 0x12000, 0x3e000, true).is_empty());
        assert!(spans.note(1, 0x10000, 0x3c000, true).is_empty());
        assert_eq!(spans.slots_in(0x10000, 0x10001), [1]);
        // Slot 1 now views a texture far away.
        assert!(spans.note(1, 0x90000, 0x91000, true).is_empty());
        assert_eq!(spans.slots_in(0x10000, 0x10001), [] as [u32; 0]);
        assert_eq!(spans.slots_in(0x12000, 0x12001), [2]);
        assert_eq!(spans.slots_in(0x90000, 0x90001), [1]);
        spans.forget(1);
        spans.forget(2);
        assert!(spans.by_start.is_empty() && spans.by_slot.is_empty());
    }

    /// Memory the runtime maps, unmaps or writes names the textures that
    /// are there: among packed neighbours the one whose held levels the
    /// range lies in (it ends where the next one starts), and the ones
    /// that start inside the range.
    #[test]
    fn memory_changed_under_packed_neighbours_names_the_ones_there() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        assert!(spans.note(3, at + 0x6000, at + 0x32000, true).is_empty());
        // Inside the first one's held levels.
        assert_eq!(spans.slots_in(at + 0x1000, at + 0x2000), [1]);
        // Inside the second's: not the first, which ends where it starts.
        assert_eq!(spans.slots_in(at + 0x3000, at + 0x4000), [2]);
        // Past the last start: the last one.
        assert_eq!(spans.slots_in(at + 0x20000, at + 0x21000), [3]);
        // A range over all of them.
        assert_eq!(spans.slots_in(at, at + 0x8000), [1, 2, 3]);
        // Past the end of all: none.
        assert_eq!(spans.slots_in(at + 0x32000, at + 0x33000), [] as [u32; 0]);
    }

    /// A write names the textures that hold its bytes: the one that
    /// starts where the write starts, not the neighbour before it, whose
    /// held levels end there.
    #[test]
    fn a_write_at_the_start_of_a_packed_texture_names_it_alone() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        assert!(spans.note(3, at + 0x6000, at + 0x32000, true).is_empty());
        // A request that fills the second texture's held levels.
        assert_eq!(spans.slots_in(at + 0x2000, at + 0x6000), [1, 2]);
        assert_eq!(spans.slots_holding(at + 0x2000, at + 0x6000), [2]);
        // From inside the first one's held levels on: both.
        assert_eq!(spans.slots_holding(at + 0x1000, at + 0x3000), [1, 2]);
        // A whole 64 KiB page: every texture that starts in it.
        assert_eq!(spans.slots_holding(at, at + 0x10000), [1, 2, 3]);
        // Past the last start, the last one; past all, or no bytes, none.
        assert_eq!(spans.slots_holding(at + 0x20000, at + 0x21000), [3]);
        assert_eq!(spans.slots_holding(at + 0x32000, at + 0x33000), [] as [u32; 0]);
        assert_eq!(spans.slots_holding(at + 0x2000, at + 0x2000), [] as [u32; 0]);
    }

    /// A write behind the guards' back under a placed texture: a slot
    /// waiting for its first upload is left alone, one uploaded before is
    /// counted, and made due two frames on when that is asked for. (The
    /// ranges are handed over here, not through the list all heaps share.)
    #[test]
    fn a_page_write_makes_an_uploaded_texture_slot_due_when_asked() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        // 64x64 BC7, one mip, at an address no test and no title uses.
        let at = 0x7fed_0000_0000u64;
        let mut desc = [0u32; 16];
        (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
        let view = View::Placed(false, [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc);
        assert!(heap.note_buffer(1, Some(&view), false).is_empty());
        let written = [(at, at + 0x1000)];
        // Waiting for its first upload: held, not uploaded, nothing done.
        assert_eq!(heap.slots_written_under(&written, 50, true), [1, 0, 0]);
        let (queued, write) = heap.texture_slots_due(u64::MAX, 8).0[0];
        assert_eq!(queued, 1);
        heap.texture_slot_done(1, write, None);
        assert_eq!(slots(u64::MAX), []);
        // Uploaded and out of the queue. Memory elsewhere: nothing.
        assert_eq!(heap.slots_written_under(&[(at + 0x10_0000, at + 0x10_1000)], 60, true), [0, 0, 0]);
        // Under it, counted only: it stays out of the queue.
        assert_eq!(heap.slots_written_under(&written, 60, false), [1, 1, 0]);
        assert_eq!(slots(u64::MAX), []);
        // Under it, asked for: due two frames on, not before.
        assert_eq!(heap.slots_written_under(&written, 60, true), [1, 1, 1]);
        assert_eq!(slots(61), []);
        assert_eq!(slots(62), [1]);
    }

    /// `VICTORY_STALE_TEXTURES=0`: nothing is ever stale, and a view that
    /// overlaps others is left out of the spans, as before.
    #[test]
    fn never_stale_leaves_overlapping_views_out() {
        let mut spans = Spans { rule: Rule::Never, ..Default::default() };
        assert!(spans.note(1, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(2, 0x2000, 0x4000, true).is_empty());
        assert!(spans.note(3, 0x1000, 0x2000, true).is_empty());
        assert_eq!(spans.slots_in(0, u64::MAX), [1]);
    }

    /// The rule until run 188 (`VICTORY_STALE_TEXTURES=overlap`): a view
    /// written over memory that older views describe otherwise makes
    /// those stale; views of the same span are one texture's.
    #[test]
    fn a_newer_view_of_other_memory_makes_the_older_stale() {
        let mut spans = Spans { rule: Rule::Overlap, ..Default::default() };
        // Three textures side by side, the first in two slots.
        assert!(spans.note(1, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(2, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(3, 0x3000, 0x4000, true).is_empty());
        assert!(spans.note(4, 0x8000, 0x9000, true).is_empty());
        // The same slot written with the same span again: nothing changes.
        assert!(spans.note(2, 0x1000, 0x3000, true).is_empty());
        assert_eq!(spans.slots_in(0x2000, 0x3800), [1, 2, 3]);
        assert_eq!(spans.slots_in(0x4000, 0x8000), [] as [u32; 0]);
        // A draw makes a slot whose view overlaps them: left out, nothing stale.
        assert!(spans.note(9, 0x2000, 0x3800, false).is_empty());
        assert_eq!(spans.slots_in(0x2000, 0x3800), [1, 2, 3]);
        // The title writes a texture over the end of the first and all of
        // the second: their three slots are stale.
        let mut stale = spans.note(5, 0x2000, 0x4000, true);
        stale.sort_unstable();
        assert_eq!(stale, [1, 2, 3]);
        assert_eq!(spans.slots_in(0, u64::MAX), [5, 4]);
        // Another start in the same memory: stale in turn. Another length
        // from the same start too.
        assert_eq!(spans.note(6, 0x2800, 0x3000, true), [5]);
        assert_eq!(spans.note(7, 0x2800, 0x2c00, true), [6]);
        // A slot that moves to another texture leaves its span behind.
        assert!(spans.note(7, 0x8000, 0x9000, true).is_empty());
        assert_eq!(spans.slots_in(0x2800, 0x2c00), [] as [u32; 0]);
        assert_eq!(spans.slots_in(0x8000, 0x8001), [4, 7]);
        spans.forget(4);
        spans.forget(7);
        assert!(spans.by_start.is_empty() && spans.by_slot.is_empty());
    }

    /// Memory the runtime maps under a slot's texture makes the slot due
    /// again from the next frame; a stale slot leaves the queue.
    #[test]
    fn remapped_memory_makes_its_texture_slots_due() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        // 64x64 BC7, one mip, at an address no test and no title uses.
        let at = 0x7fee_0000_0000u64;
        let view = |address: u64, width: u32| {
            let mut desc = [0u32; 16];
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(false, [3, 0, 0, 0, width, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc)
        };
        let len = crate::resource::placed_bytes(&[3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0]).unwrap();
        assert!(heap.note_buffer(1, Some(&view(at, 64)), false).is_empty());
        let (queued, write) = heap.texture_slots_due(u64::MAX, 8).0[0];
        assert_eq!(queued, 1);
        heap.texture_slot_done(1, write, None);
        assert_eq!(slots(u64::MAX), []);
        // Memory elsewhere: nothing. Under the texture: due from the next frame.
        remapped((at + 2 * len) as usize, 0x1000);
        remapped(at as usize, 0x1000);
        assert_eq!(heap.texture_slots_remapped(50), 1);
        assert_eq!(slots(50), []);
        assert_eq!(slots(51), [1]);
        // A wider texture written at the same address: slot 1 is stale.
        assert_eq!(heap.note_buffer(2, Some(&view(at, 128)), false), [(1, 0)]);
        assert_eq!(slots(u64::MAX), [2]);
    }

    /// A write of no placed texture view forgets the slot in the spans
    /// whether it goes by their lock or not (`spans_quick`): slots that are
    /// in them stay marked, also one another's view made stale.
    #[test]
    fn writes_of_other_views_leave_the_spans_as_under_their_lock() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let marked = |slot: u32| heap.spanned.all(u64::MAX).contains(&slot);
        let at = 0x7fed_0000_0000u64;
        let view = |address: u64, width: u32| {
            let mut desc = [0u32; 16];
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(false, [3, 0, 0, 0, width, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc)
        };
        assert!(heap.note_buffer(1, Some(&view(at, 64)), false).is_empty());
        assert!(marked(1) && !marked(2));
        // Slot 1 made stale by slot 2: out of `by_slot`, still in `first`.
        assert_eq!(heap.note_buffer(2, Some(&view(at, 128)), false), [(1, 0)]);
        assert!(marked(1) && marked(2));
        assert!(heap.placed.lock().unwrap().first.contains_key(&1));
        // Written with no view: forgotten, under the lock, and unmarked.
        assert!(heap.note_buffer(1, None, false).is_empty());
        assert!(!marked(1) && !heap.placed.lock().unwrap().first.contains_key(&1));
        // A slot never in the spans: nothing there to change.
        assert!(heap.note_buffer(3, None, false).is_empty());
        assert!(heap.note_buffer(2, None, false).is_empty());
        let spans = heap.placed.lock().unwrap();
        assert!(spans.by_slot.is_empty() && spans.by_start.is_empty() && spans.first.is_empty());
        assert!(heap.spanned.all(u64::MAX).is_empty());
    }

    #[test]
    fn a_set_of_slots_holds_what_was_put_in() {
        let set = Slots::new(200);
        for slot in [199, 0, 64, 63, 130, 64] {
            set.put(slot);
        }
        assert_eq!(set.all(u64::MAX), [0, 63, 64, 130, 199]);
        assert_eq!(set.part::<2>(0), [0, 64, 130]);
        assert!(set.remove(64) && !set.remove(64) && !set.remove(5));
        assert_eq!(set.take(), [0, 63, 130, 199]);
        assert!(set.take().is_empty());
    }

    #[test]
    fn spread_scan_visits_each_live_slot_in_its_original_part() {
        let set = Slots::new(201);
        let live: Vec<u32> = (0..201).filter(|slot| slot % 5 != 2).collect();
        for &slot in &live {
            set.put(slot);
        }
        for part in 0..16 {
            let expected: Vec<_> = live.iter().copied().filter(|slot| slot % 16 == part).collect();
            assert_eq!(set.part::<16>(part), expected);
        }
        assert!(set.part::<16>(16).is_empty());
        assert_eq!(set.take(), live);
    }

    /// A slot a draw read through a table leaves the queue; the title's
    /// next write of it waits for its draw, and is due after the grace
    /// frames if none reads it.
    #[test]
    fn slots_read_through_tables_leave_the_texture_queue() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let frame = 100;
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        let texture = View::Placed(false, [3, 0, 0, 0, 4, 0, 4, 0x1_0001, 28, 1, 0, 0x105, 0, 0], [0; 16]);
        assert!(is_texture_view(&texture));
        heap.queue_texture(2, true, false, frame);
        heap.queue_texture(3, true, false, frame);
        assert_eq!(slots(frame), [3, 2]);
        heap.tabled_in(3, true, frame);
        assert_eq!(slots(frame), [2]);
        // Made in place by the draw that read it: still out.
        heap.queue_texture(3, true, true, frame);
        assert_eq!(slots(frame), [2]);
        // Written again in the next frame: due once the grace frames have
        // passed without a draw that reads it.
        heap.queue_texture(3, true, false, frame + 1);
        assert_eq!(slots(frame + TABLED_GRACE), [2]);
        assert_eq!(slots(frame + 1 + TABLED_GRACE), [3, 2]);
        // The draw comes after all: out again.
        heap.tabled_in(3, true, frame + 1);
        assert_eq!(slots(u64::MAX), [2]);
        // A slot of a table no draw read stays queued; its next write waits.
        heap.tabled_in(2, false, frame + 1);
        assert_eq!(slots(frame + 1), [2]);
        heap.queue_texture(2, true, false, frame + 2);
        assert_eq!(slots(frame + 2), []);
        // Long after the last table, a write is due at once.
        heap.queue_texture(2, true, false, frame + 3 + TABLED_FRAMES);
        assert_eq!(slots(frame + 3 + TABLED_FRAMES), [2]);
    }

    #[test]
    fn a_capped_host_heap_takes_393216_dynamic_slots() {
        // From readmet3xt-lab/foxhound 16605151d.
        let nvidia_null = PORTABLE_VIEWS - 1;
        if std::env::var_os("VICTORY_DYNAMIC_SLOTS").is_none() {
            assert_eq!(dynamic_slots(1_000_000, nvidia_null), 393_216);
        }
        assert_eq!(dynamic_slots(1_000_000, 0), DYNAMIC);
    }

    #[test]
    fn dynamic_slots_are_held_until_released() {
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let a = heap.dynamic(heap.dynamic - 100).unwrap();
        let b = heap.dynamic(60).unwrap();
        assert_eq!((a, b), (4, 4 + heap.dynamic - 100));
        // 40 left at the end: 50 do not fit until something is given back.
        assert_eq!(heap.dynamic(50), None);
        heap.release(a, 50);
        assert_eq!(heap.dynamic(50), Some(4));
        assert_eq!(heap.dynamic(40), Some(4 + heap.dynamic - 40));
    }

    #[test]
    fn dynamic_search_can_find_a_run_across_the_cursor() {
        let Some(heap) = HostHeap::new(false, 4) else {
            eprintln!("no host descriptor heap; skipped");
            return;
        };
        let first = heap.dynamic(1).unwrap();
        let left = heap.dynamic(2).unwrap();
        let right = heap.dynamic(2).unwrap();
        let rest = heap.dynamic(heap.dynamic - 5).unwrap();
        assert_eq!((first, left, right, rest), (4, 5, 7, 9));

        // Reallocating the left half puts the cursor back in the middle.
        heap.release(left, 2);
        assert_eq!(heap.dynamic(2), Some(left));
        heap.release(left, 2);
        heap.release(right, 2);
        assert_eq!(heap.dynamic(4), Some(left));
        assert_eq!(heap.dynamic(1), None);

        // A free slot at each physical end does not form a two-slot range.
        heap.release(first, 1);
        let last = first + heap.dynamic - 1;
        heap.release(last, 1);
        assert_eq!(heap.dynamic(2), None);
    }

    /// A block of `want` slots when one is free, else a run of `n` stretched
    /// over what is free after it. From voidopcode/vilocity d52fdcb5f.
    #[test]
    fn a_run_of_a_block_or_what_is_free() {
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let d = heap.dynamic;
        assert_eq!(heap.dynamic_run(1, 1024), Some((4, 1024)));
        let rest = heap.dynamic(d - 1024 - 10).unwrap();
        // 10 left at the end: no block, a run of 3 stretched to the 10.
        assert_eq!(heap.dynamic_run(3, 1024), Some((rest + d - 1024 - 10, 10)));
        heap.release(4 + 100, 5);
        assert_eq!(heap.dynamic_run(2, 1024), Some((104, 5)));
        assert_eq!(heap.dynamic_run(1, 1024), None);
        free_after_counts();
    }

    fn free_after_counts() {
        let words = [0b1111_0000u64, 0, 1];
        assert_eq!(free_after(&words, 0, 100), 4);
        assert_eq!(free_after(&words, 8, 1000), 56 + 64);
        assert_eq!(free_after(&words, 8, 10), 10);
        assert_eq!(free_after(&words, 64, 64), 64);
        assert_eq!(free_after(&words, 128, 5), 0);
    }

    /// Eight lists recorded side by side take tables of 1 to 7 slots in turn
    /// until the dynamic slots are all taken; then every other list runs and
    /// gives its slots back. Table by table the free half lies in pieces of a
    /// table, and one of 152 slots finds no room; in each list's blocks of
    /// 1024 (`crate::draw::State::take_slots`) it does. After voidopcode/vilocity
    /// d52fdcb5f (issue 23).
    #[test]
    fn tables_given_back_out_of_order_leave_room_for_a_big_one() {
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let size = |k: usize| 1 + (k % 7) as u32;
        let mut held: Vec<Vec<(u32, u32)>> = vec![Vec::new(); 8];
        for k in 0.. {
            let Some(first) = heap.dynamic(size(k)) else { break };
            held[k % 8].push((first, size(k)));
        }
        for tables in held.iter_mut().skip(1).step_by(2) {
            for (first, n) in tables.drain(..) {
                heap.release(first, n);
            }
        }
        assert_eq!(heap.dynamic(152), None, "table by table, the free half lies in pieces");
        for (first, n) in held.into_iter().flatten() {
            heap.release(first, n);
        }

        // In blocks, as `State::take_slots` takes them.
        #[derive(Default, Clone)]
        struct List {
            runs: Vec<(u32, u32)>,
            block: Option<(usize, u32)>,
        }
        let take = |list: &mut List, n: u32| -> Option<u32> {
            if let Some((i, next)) = list.block.take() {
                let (first, len) = list.runs[i];
                if next + n <= first + len {
                    list.block = Some((i, next + n));
                    return Some(next);
                }
                heap.release(next, first + len - next);
                list.runs[i].1 = next - first;
            }
            let (first, len) = heap.dynamic_run(n, 1024)?;
            if len > n {
                list.block = Some((list.runs.len(), first + n));
            }
            list.runs.push((first, len));
            Some(first)
        };
        let mut lists = vec![List::default(); 8];
        for k in 0.. {
            if take(&mut lists[k % 8], size(k)).is_none() {
                break;
            }
        }
        for list in &mut lists {
            if let Some((i, next)) = list.block.take() {
                let (first, len) = list.runs[i];
                heap.release(next, first + len - next);
                list.runs[i].1 = next - first;
            }
        }
        for list in lists.iter_mut().skip(1).step_by(2) {
            for (first, n) in list.runs.drain(..) {
                heap.release(first, n);
            }
        }
        assert!(heap.dynamic(152).is_some(), "in blocks, a list that ran gives back whole runs");
    }
}

/// What is known of a record a list's tables hold, in that recording of the
/// list ([`HostHeap::make_listed`]).
#[derive(Clone, Copy)]
pub(crate) struct Listed {
    pub(crate) kind: Option<victory_shader::native::ResourceType>,
    pub(crate) texture: bool,
    /// Read at this epoch of the list ([`crate::host::HostList::epoch`]) with
    /// this depth target tested: up to date; and whether it is that target's.
    pub(crate) ready: (u64, usize, bool),
    /// The title's slot last noted for it, and whether the draw read it.
    pub(crate) tabled: Option<(u32, bool)>,
}

struct ListView {
    view: View,
    /// Its descriptor's slot in [`ListViews`]; its raw twin's is the next.
    at: u32,
    twin: bool,
    kept: Kept,
    listed: Listed,
    /// Its word in the table of strides, with its twin's bias
    /// ([`with_twin_bias`]). From ProjectLeonida/mandy 1bb188cf5
    stride_word: u32,
    /// The recording `listed` is known for (`VICTORY_LIST_VIEWS_FRAME`: a
    /// view is kept past its recording; without, always the views').
    recording: u64,
}

/// The descriptors a thread made for one recording of a list, by the record
/// they were made from, in a heap the card does not see.
///
/// The title's culling and lighting dispatches each bind a table of their own
/// that differs in one constant buffer, and the same thirty views beside it:
/// each was found, checked, made and brought up to date anew for every
/// dispatch, some 2,500 indirect dispatches in the one recording job the
/// frame waits for last (timeline waits-2: 24 of 65 ms). Here a list makes a
/// view once, as it makes a table once (`crate::draw::State::tables`), and
/// copies its descriptor.
struct ListViews {
    recording: u64,
    /// With `VICTORY_LIST_VIEWS_FRAME`: the frame and the counts of changes
    /// of the tables a view's descriptor is made from ([`ListViews::now`])
    /// when `made` was begun.
    made_at: (u64, u64, u64, u64),
    /// Held: the slots are its.
    #[allow(dead_code)]
    heap: ID3D12DescriptorHeap,
    step: usize,
    start: usize,
    made: std::collections::HashMap<[u32; 3], ListView, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
}

impl ListViews {
    const SLOTS: u32 = 8192;

    /// The descriptors of the heap: [`ListViews::SLOTS`], or with
    /// `VICTORY_LIST_VIEWS_FRAME` 32,768 (16,384 views a thread a frame,
    /// 1 MB of memory the card does not see, per thread). From
    /// codefloe.com/TrustNo1/Darner 15fe2f9 (hingeowl).
    fn slots() -> u32 {
        if list_views_frame() { 32_768 } else { Self::SLOTS }
    }

    /// What a view kept for the frame (`VICTORY_LIST_VIEWS_FRAME`) is good
    /// for: the frame, and the counts of changes of the title's buffers'
    /// host copies (`crate::shadow::changes`, a copy grown or made again),
    /// of the windows of title memory outside them
    /// (`crate::shadow::loose_changes`), and of the views the records name
    /// (`super::views_changes`, a view freed: the same record words then
    /// name another). While all stand still, a record names what it named,
    /// over the same host memory, as within one recording.
    fn now() -> (u64, u64, u64, u64) {
        (crate::frame::current(), crate::shadow::changes(), crate::shadow::loose_changes(), super::views_changes())
    }

    fn new() -> Option<ListViews> {
        let host = host()?;
        // SAFETY: plain object creation.
        unsafe {
            let heap: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: Self::slots(),
                    ..Default::default()
                })
                .ok()?;
            let step = host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            // From voidopcode/vilocity 9b29c08c9.
            LIST_VIEWS_RANGE.with(|r| r.set((start, start + step * Self::slots() as usize)));
            Some(ListViews { recording: 0, made_at: (u64::MAX, 0, 0, 0), heap, step, start, made: Default::default() })
        }
    }

    /// Slot `i` of the heap that starts at `start`, `step` bytes a slot (the
    /// fields, apart from the map [`HostHeap::make_listed`] holds).
    fn slot_at(start: usize, step: usize, i: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        debug_assert!(i < Self::slots() && start != 0);
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + i as usize * step }
    }
}

thread_local! {
    static LIST_VIEWS: std::cell::RefCell<Option<ListViews>> = const { std::cell::RefCell::new(None) };
    /// The handles of this thread's [`ListViews`] heap, read without
    /// `LIST_VIEWS` (held while its views are made): [`is_cpu_staged_slot`].
    // From voidopcode/vilocity 9b29c08c9.
    static LIST_VIEWS_RANGE: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

/// The view the record `words` names, as this thread made it for `recording`.
pub(crate) fn listed_view(recording: u64, words: [u32; 3]) -> Option<View> {
    LIST_VIEWS.with(|views| {
        let views = views.borrow();
        let views = views.as_ref().filter(|v| v.recording == recording)?;
        views.made.get(&words).map(|m| m.view.clone())
    })
}

/// Notes what is known of the record `words` in `recording`.
pub(crate) fn note_listed(recording: u64, words: [u32; 3], listed: Listed) {
    LIST_VIEWS.with(|views| {
        if let Some(views) = views.borrow_mut().as_mut().filter(|v| v.recording == recording)
            && let Some(made) = views.made.get_mut(&words)
        {
            made.listed = listed;
            made.recording = recording;
        }
    });
}

/// Whether views at address 0 make one another stale ([`Spans::note`];
/// `VICTORY_ZERO_VIEWS_CLASH=1`; off by default: they are left out, as
/// trustno1 71add4c99 has it).
// From cxchhh/victory-gta6 9bbd30e1f
fn zero_views_clash() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_ZERO_VIEWS_CLASH"))
}

/// Whether a list makes a view its tables hold once (`VICTORY_LIST_VIEWS=0`:
/// for every table).
pub(crate) fn list_views() -> bool {
    crate::toggled!("VICTORY_LIST_VIEWS")
}

/// `VICTORY_LIST_VIEWS_FRAME=1` (off by default): the views a thread made
/// for `VICTORY_LIST_VIEWS` ([`ListViews`]) are kept for the frame instead
/// of for one recording. The threads that translate lists go from piece to
/// piece of different lists, and each change of recording threw all the
/// thread's views away: they were found, made (`make_twinned`, 3.9 ms a
/// frame of each list thread in profile t59) and brought up to date anew.
/// They are thrown away still when the frame changes, when a host copy of
/// title memory or a window of it changes, or a view is freed
/// ([`ListViews::now`]), and when the heap, made 32,768 descriptors, is
/// full. What is known of a record (up to date at which epoch, its title
/// slot noted) stays the recording's. From codefloe.com/TrustNo1/Darner
/// 15fe2f9 (hingeowl, `DARNER_LIST_VIEWS_FRAME`), without its
/// `DARNER_FAST_LIST_VIEWS` (which skips those checks and drops a slot's
/// old resource before the card is done: device removals upstream), and
/// with the windows' and views' counts added to what keeps a view.
fn list_views_frame() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_LIST_VIEWS_FRAME");
        if on {
            tracing::info!("list views kept for the frame (VICTORY_LIST_VIEWS_FRAME=1)");
        }
        on
    })
}

/// `VICTORY_LIST_COPIES_BATCHED=1` (off by default): the descriptors a
/// table's list views copy into its dynamic slots ([`HostHeap::make_listed`],
/// one or two per view) go to the card's heap in one `CopyDescriptors` call
/// for the draw's tables ([`flush_list_copies`], at the end of
/// `crate::draw::State::tables`, and before the views' slots are made
/// again) instead of one `CopyDescriptorsSimple` each. Nothing reads the
/// slots before the list is submitted. From codefloe.com/TrustNo1/Darner
/// 15fe2f9 (hingeowl, its `CopyBatch`). Offline on the RX 9070 XT
/// (`thin_bench::read_mostly_bench`) it saves nothing: 5.8-6.4 ns a
/// descriptor batched against 5.7-6.3 one by one on one thread, 21 against
/// 20 on 8.
fn list_copies_batched() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_LIST_COPIES_BATCHED"))
}

/// `VICTORY_DIRECT_DYNAMIC_CBV=1` (off by default): a constant buffer view
/// in a dynamic slot ([`HostHeap::constant_at_held`]), and its raw twin, are
/// made straight in the card's heap instead of in this thread's heap and
/// then copied: a dynamic slot is the unsubmitted list's alone, so nothing
/// reads it while it is made (as when a thread has no staging slots).
/// From codefloe.com/TrustNo1/Darner 15fe2f9 (hingeowl,
/// `DARNER_DIRECT_DYNAMIC_CBV`). Offline on the RX 9070 XT
/// (`thin_bench::read_mostly_bench`) it loses with threads: 9.5-15 ns
/// against 14-23 made and copied on one thread, but 46 against 23 on 8
/// (the card's heap is memory the processor writes slowly).
fn direct_dynamic_cbv() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_DIRECT_DYNAMIC_CBV"))
}

/// Copies (to, from) a thread has yet to send ([`list_copies_batched`]).
struct ListCopies {
    to: [D3D12_CPU_DESCRIPTOR_HANDLE; 64],
    from: [D3D12_CPU_DESCRIPTOR_HANDLE; 64],
    len: usize,
}

thread_local! {
    static LIST_COPIES: std::cell::RefCell<ListCopies> = const {
        std::cell::RefCell::new(ListCopies {
            to: [D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0 }; 64],
            from: [D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0 }; 64],
            len: 0,
        })
    };
}

impl ListCopies {
    fn flush(&mut self) {
        let n = std::mem::take(&mut self.len);
        if n == 0 {
            return;
        }
        let Some(host) = host() else { return };
        crate::read_mostly::tally_n(crate::read_mostly::COPIES, n as u16);
        crate::read_mostly::tally(crate::read_mostly::COPY_CALLS);
        // SAFETY: slots of our card heaps and of this thread's list views'
        // heap, each a range of one (sizes `None`).
        unsafe {
            host.device.CopyDescriptors(
                n as u32,
                self.to.as_ptr(),
                None,
                n as u32,
                self.from.as_ptr(),
                None,
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            )
        };
    }
}

/// Sends the copies this thread has yet to send ([`list_copies_batched`]).
pub(crate) fn flush_list_copies() {
    if !list_copies_batched() {
        return;
    }
    LIST_COPIES.with_borrow_mut(ListCopies::flush);
}

/// For the frame-rate line: what `VICTORY_LIST_VIEWS_FRAME`,
/// `VICTORY_LIST_COPIES_BATCHED` and `VICTORY_DIRECT_DYNAMIC_CBV` did.
pub(crate) fn list_views_line(frames: f64) {
    let (frame, batched, direct) = (list_views_frame(), list_copies_batched(), direct_dynamic_cbv());
    if !frame && !batched && !direct {
        return;
    }
    use crate::read_mostly::{VIEWS_AGAIN, VIEWS_MADE, VIEWS_OTHER, VIEWS_THROWN, take};
    let c = [VIEWS_OTHER, VIEWS_THROWN, VIEWS_AGAIN, VIEWS_MADE].map(|w| take(w) as f64 / frames);
    let d = [crate::read_mostly::DIRECT_CBV, crate::read_mostly::COPIES, crate::read_mostly::COPY_CALLS].map(|w| take(w) as f64 / frames);
    tracing::info!(
        "list views per frame: {:.0} made, {:.0} taken again in their recording, {:.0} taken that another recording \
         made, {:.0} thrown away within a frame (VICTORY_LIST_VIEWS_FRAME={}); {:.0} descriptors copied in {:.0} calls \
         (VICTORY_LIST_COPIES_BATCHED={}); {:.0} constant views made in place (VICTORY_DIRECT_DYNAMIC_CBV={})",
        c[3],
        c[2],
        c[0],
        c[1],
        u8::from(frame),
        d[1],
        d[2],
        u8::from(batched),
        d[0],
        u8::from(direct),
    );
}
