//! Streamed buffers on the card as write-once pieces of our own card buffers, named by addresses
//! of our own (`VICTORY_PIECES=1`; off by default, and every entry returns at once while it is
//! off). `VICTORY_PIECES_CHECK=1` with it: each piece's system copy is compared, at its release,
//! with the bytes that went up (a hash): a piece whose bytes the title changed after its making
//! would be read stale by the card.
//!
//! From TrustNo1/Darner 99d6074, c03b879 and fe03066 (Lucid, GPL-3.0-or-later,
//! `crates/darner-gpu/src/pieces.rs`), itself after CNF-Larp's `pieces.rs` (recklessfish,
//! GPL-3.0-or-later) and larp's pull request #615 as carried by DelusionFix (GPL-3.0-or-later).
//! Adapted to this tree: the card buffers are committed whole (Darner's reserved buffers mapped in
//! chunks, `sparse.rs`, are not ported yet); a piece is answered by a host copy of its own shaped
//! as title memory in place (`crate::shadow`'s `piece_copy`: nothing is copied either way, and its
//! CPU side is the system copy), made the first time it is asked for; a vertex copy (whose bytes
//! the title writes again at each fill) gets no piece; the title's half is `victory-loader`'s
//! `pieces_title`.
//!
//! **What the title does.** A buffer object holds its CPU memory at +0x18 and the address the GPU
//! reads at +0x38. The title's `gbuf_create_resource` is the one writer of both for the buffers it
//! creates and those placed in a streamed resource; on the console the two are the same bytes,
//! seen through the pager's two windows. The pager's window A holds the system copy of every
//! streamed buffer: the bytes the loader read, final from the place to the release.
//!
//! **What is done with it.** A buffer whose memory lies in window A gets a piece here ([`make`]):
//! its +0x18 stays the system copy and its +0x38 is the piece's address, which the title's readers
//! of +0x38 as a GPU address name from then on.
//!
//! - **The address.** A range the title half reserves at its first making and never backs
//!   ([`open`]): a piece's address is a number under the title's 40 bits, told apart by a range
//!   test ([`holds`]); a CPU access through one faults at once, so every read of ours at an
//!   address the title gave goes to the system copy ([`readable`]) and every write of ours there
//!   is refused ([`refused`]). Each [`LARGE`] bytes of the range is a slot.
//! - **The buffers.** Large buffers of [`LARGE`] bytes, which shaders may write, made as needed;
//!   pieces take their first [`LARGE`] - [`TAIL`] bytes, so that a read rounded up past a piece at
//!   the end stays inside. A piece over half of one gets a buffer of its own.
//! - **A piece** is a range of one: on 256 bytes, its length the buffer's bytes rounded up to 256.
//!   Free space per large buffer: first fit in 256-byte units, found by size class ([`FreeRuns`]).
//! - **Bytes up.** At the making the system copy's bytes are read into upload memory on the
//!   making thread, and copied up on the host's queue ahead of the next submission's lists
//!   ([`take`], `crate::host`'s `pieces_send`). Upload bytes waiting are bounded ([`MOST`]): a
//!   making past the bound waits for a submission to take them, at most a second.
//! - **A piece lives as long as its buffer object.** It is released where the title ends the
//!   object ([`ended`]) and where the pager takes its memory back ([`released`]). Its space, and
//!   its host copy, rest until the submissions started before the release (and those the title
//!   made that the host has not begun) have finished.
//! - **Shaders written** ([`gpu_written`]): the piece is the card's from then on; nothing is
//!   copied back, and a read of ours at its address (the system copy) is counted apart.
//!
//! The table's lock protects the table only: card buffers and upload memory are made with no lock
//! held and installed afterwards, and a submission's [`take`] with nothing to take does not take
//! the lock (after larp's pull request #615 as carried by DelusionFix).

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

/// A large buffer's bytes, and a slot of the address range.
pub(crate) const LARGE: u64 = 256 << 20;
/// The bytes at the end of every buffer no piece takes.
const TAIL: u64 = 1 << 20;
/// A piece's alignment and unit.
const UNIT: u64 = 256;
/// The units of a large buffer pieces may take.
const UNITS: u32 = ((LARGE - TAIL) / UNIT) as u32;
/// A piece over this many bytes gets a buffer of its own.
const OWN: u64 = LARGE / 2;
/// Upload memory is cut from buffers of this size; a request over [`OWN_UPLOAD`] gets a buffer of
/// its own.
const UPLOAD: u64 = 32 << 20;
const OWN_UPLOAD: u64 = 8 << 20;
/// The most upload bytes that wait for a submission before a making waits.
const MOST: u64 = 256 << 20;
/// The bytes of system memory one entry of the index by system copy stands for.
const REACH: usize = 1 << 16;

/// Whether pieces are on (`VICTORY_PIECES=1`, read once; off by default).
pub fn on() -> bool {
    #[cfg(test)]
    if TEST_ON.load(Relaxed) {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIECES").is_some_and(|v| v == "1"))
}

/// Whether each released piece's system copy is compared with what went up
/// (`VICTORY_PIECES_CHECK=1` with `VICTORY_PIECES=1`; read once).
pub fn check() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on() && std::env::var_os("VICTORY_PIECES_CHECK").is_some_and(|v| v == "1"))
}

#[cfg(test)]
static TEST_ON: AtomicBool = AtomicBool::new(false);

/// The reserved range: start and length (0 before [`open`]).
static RANGE: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// The address range `[base, base + len)` was reserved for pieces (by the title half, before the
/// first piece is made).
pub fn open(base: usize, len: usize) {
    if !on() {
        return;
    }
    let slots = len as u64 / LARGE;
    {
        let mut g = state();
        let mut s = State::new(base as u64, slots as u32);
        s.marks = true;
        for b in &WITH_PIECE {
            b.store(0, Ordering::Release);
        }
        *g = Some(s);
        TAKEABLE.store(false, Ordering::Release);
        NEXT_REST.store(u64::MAX, Ordering::Release);
    }
    RANGE[0].store(base as u64, Relaxed);
    RANGE[1].store(slots * LARGE, Relaxed);
    tracing::info!(
        "pieces (VICTORY_PIECES=1{}): streamed buffers are named by addresses {base:#x}..{:#x} ({slots} slots of {} MiB), \
         reserved and never backed",
        if check() { ", VICTORY_PIECES_CHECK=1" } else { "" },
        base as u64 + slots * LARGE,
        LARGE >> 20
    );
}

/// The address range could not be reserved: no buffer gets a piece (said).
pub fn not_reserved(len: usize) {
    if on() {
        tracing::warn!(
            "pieces (VICTORY_PIECES=1): no range of {len:#x} bytes could be reserved; streamed buffers are served from title \
             memory as before"
        );
    }
}

/// Whether `[at, at + len)` starts in the range of pieces' addresses.
#[inline]
pub fn holds(at: u64, len: u64) -> bool {
    let _ = len;
    in_range(at, RANGE[0].load(Relaxed), RANGE[1].load(Relaxed))
}

#[inline]
fn in_range(at: u64, base: u64, size: u64) -> bool {
    at.wrapping_sub(base) < size
}

/// The classes of buffer objects a piece is counted by: the vtables of a buffer placed in a
/// streamed resource and of a vertex buffer (in window A, a vertex copy's). Set by the title half
/// before the title runs.
static OBJECT_CLASSES: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];

pub fn classes(placed: usize, vertex: usize) {
    OBJECT_CLASSES[0].store(placed, Relaxed);
    OBJECT_CLASSES[1].store(vertex, Relaxed);
}

/// A piece's kind, by its buffer object's class.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Placed = 0,
    VertexCopy = 1,
    Other = 2,
}

const KINDS: [&str; 3] = ["placed", "vertex copies", "other"];

fn kind_of(vtable: usize) -> Kind {
    if vtable != 0 && vtable == OBJECT_CLASSES[0].load(Relaxed) {
        Kind::Placed
    } else if vtable != 0 && vtable == OBJECT_CLASSES[1].load(Relaxed) {
        Kind::VertexCopy
    } else {
        Kind::Other
    }
}

struct Piece {
    /// The slot of its buffer, its offset there and its bytes (on 256).
    slot: u32,
    offset: u64,
    len: u64,
    /// The system copy: the buffer object's memory, and the bytes it uses.
    system: usize,
    used: usize,
    object: usize,
    kind: Kind,
    /// A program was declared to write it.
    written: bool,
    /// With [`check`]: a hash of the bytes that went up.
    hash: Option<u64>,
}

impl Piece {
    fn meets(&self, a: usize, b: usize) -> bool {
        self.system < b && a < self.system + self.used.max(1)
    }
}

/// A buffer of pieces: a large one (its free units) or one of its own.
struct Buffer {
    /// The card buffer (`None` only in the tests, which make none).
    resource: Option<ID3D12Resource>,
    /// Its bytes and the slots it takes.
    size: u64,
    slots: u32,
    /// A large buffer's free units.
    free: Option<FreeRuns>,
}

/// Size classes of free runs: class `c` holds runs of `2^c` to `2^(c+1) - 1` units, the last any
/// longer ([`UNITS`] is below `2^20`).
const RUN_CLASSES: usize = 21;

/// A large buffer's free units: the runs by first unit, and the same runs by size class, so that
/// the first run (lowest unit) of at least `n` units is found without walking every run under the
/// table's lock. The run found is the one a first-fit walk of `at` gives. (Darner fe03066, after
/// larp's pull request #615 as carried by DelusionFix.)
struct FreeRuns {
    /// First unit -> units, apart.
    at: BTreeMap<u32, u32>,
    /// By class: the first units of its runs.
    by_class: [BTreeSet<u32>; RUN_CLASSES],
    /// Bit `c`: class `c` holds a run.
    held: u32,
}

impl FreeRuns {
    fn full(units: u32) -> FreeRuns {
        let mut f = FreeRuns { at: BTreeMap::new(), by_class: std::array::from_fn(|_| BTreeSet::new()), held: 0 };
        if units > 0 {
            f.add(0, units);
        }
        f
    }

    fn class(n: u32) -> usize {
        (n.max(1).ilog2() as usize).min(RUN_CLASSES - 1)
    }

    fn add(&mut self, first: u32, n: u32) {
        self.at.insert(first, n);
        let c = FreeRuns::class(n);
        self.by_class[c].insert(first);
        self.held |= 1 << c;
    }

    fn remove(&mut self, first: u32, n: u32) {
        self.at.remove(&first);
        let c = FreeRuns::class(n);
        self.by_class[c].remove(&first);
        if self.by_class[c].is_empty() {
            self.held &= !(1 << c);
        }
    }

    /// `n` units from the first free run that has them (lowest first unit).
    fn take(&mut self, n: u32) -> Option<u32> {
        if n == 0 {
            return self.at.keys().next().copied();
        }
        let low = FreeRuns::class(n);
        let classes = self.held & (u32::MAX << low);
        if classes == 0 {
            return None;
        }
        // Every run of a class above `low` has at least `2^(low+1) > n` units: such a class's
        // first run is its candidate.
        let mut best: Option<u32> = None;
        let mut above = classes & !(1 << low);
        while above != 0 {
            let c = above.trailing_zeros() as usize;
            above &= above - 1;
            if let Some(&first) = self.by_class[c].first() {
                best = Some(best.map_or(first, |b| b.min(first)));
            }
        }
        // In class `low` a run may be shorter than `n`: its runs below the best so far are looked
        // at in order.
        if classes & (1 << low) != 0 {
            let below = match best {
                Some(limit) => self.by_class[low].range(..limit),
                None => self.by_class[low].range(..),
            };
            for &first in below {
                if self.at.get(&first).is_some_and(|&len| len >= n) {
                    best = Some(first);
                    break;
                }
            }
        }
        let first = best?;
        let len = *self.at.get(&first)?;
        self.remove(first, len);
        if len > n {
            self.add(first + n, len - n);
        }
        Some(first)
    }

    /// Units `[first, first + n)` free again, joined with their neighbours.
    fn give(&mut self, mut first: u32, mut n: u32) {
        if let Some((&a, &len)) = self.at.range(..first).next_back()
            && a + len == first
        {
            self.remove(a, len);
            first = a;
            n += len;
        }
        if let Some(&len) = self.at.get(&(first + n)) {
            self.remove(first + n, len);
            n += len;
        }
        self.add(first, n);
    }
}

/// What waits for the submissions started at a release to finish.
enum Rest {
    /// Units of a large buffer, and the piece's address (its host copy goes then).
    Units(u32, u32, u32, u64),
    /// An own buffer's slots, and the piece's address.
    Own(u32, u64),
}

struct Upload {
    buffer: ID3D12Resource,
    data: *mut u8,
    used: u64,
}

/// A copy up for the submission about to start: `len` bytes from `offset` of the upload buffer
/// `from` to `at` of the pieces' buffer `to`.
pub(crate) struct CopyUp {
    pub(crate) from: ID3D12Resource,
    pub(crate) offset: u64,
    pub(crate) to: ID3D12Resource,
    pub(crate) at: u64,
    pub(crate) len: u64,
}

struct State {
    /// The range: its start and its slots.
    base: u64,
    /// By first slot.
    buffers: BTreeMap<u32, Buffer>,
    /// Slots taken, by any buffer.
    taken: Vec<bool>,
    /// By address.
    pieces: BTreeMap<u64, Piece>,
    /// By each [`REACH`] bytes its system copy meets (system ranges may meet each other's).
    by_system: HashMap<usize, Vec<u64>>,
    /// A buffer object's piece.
    by_object: HashMap<usize, u64>,
    resting: VecDeque<(u64, Rest)>,
    /// Copies waiting for the next submission, and their bytes.
    copies: Vec<CopyUp>,
    bytes: u64,
    upload: Option<Upload>,
    next_id: u64,
    large_made: u64,
    own_made: u64,
    /// Whether its objects are counted in [`WITH_PIECE`] and its pieces are in [`COPIES`]: the
    /// table behind [`STATE`] (not the tests' own tables).
    marks: bool,
    /// The tests: no card buffer is made.
    #[cfg(test)]
    no_card: bool,
}
// SAFETY: D3D12 objects are free-threaded; the upload mapping is written only by the thread that
// cut its range.
unsafe impl Send for State {}

static STATE: Mutex<Option<State>> = Mutex::new(None);
/// Signalled when a submission took what waited.
static DRAINED: Condvar = Condvar::new();

/// Whether [`take`] has something to take: copies waiting or upload bytes counted. Set under
/// [`STATE`] by every path that adds either, cleared under it by [`take`]; read without it.
static TAKEABLE: AtomicBool = AtomicBool::new(false);
/// The submission the oldest resting space waits for (`u64::MAX`: none), stored under [`STATE`]
/// wherever `resting` changes; read without it.
static NEXT_REST: AtomicU64 = AtomicU64::new(u64::MAX);

/// Buckets of [`WITH_PIECE`].
const OBJECT_BUCKETS: usize = 1 << 12;

/// Objects that may have a piece, read with no lock by the paths that ask about an object which
/// mostly has none ([`make`] outside streamed memory, [`ended`], [`alias_source`]; `ended` comes
/// for every buffer object the title lets go): per bucket of objects' addresses, how many keys of
/// `State::by_object` fall in it. 0: no object of the bucket has a piece. Changed only under
/// [`STATE`], in the same hold as the `by_object` change it counts; an object is asked about only
/// after the [`make`] that gave it its piece returned, so its "no" is exact. (Darner fe03066.)
static WITH_PIECE: [AtomicU32; OBJECT_BUCKETS] = [const { AtomicU32::new(0) }; OBJECT_BUCKETS];

fn object_bucket(object: usize) -> usize {
    ((object as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - OBJECT_BUCKETS.trailing_zeros())) as usize
}

fn may_have_piece(object: usize) -> bool {
    WITH_PIECE[object_bucket(object)].load(Ordering::Acquire) != 0
}

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// What answers a piece's address, live or resting, by its address: read by every lookup of a
/// host copy at a piece's address (`crate::shadow`) and by our reads there ([`readable`]) with no
/// lock of the table. Written only under [`STATE`] (that lock, then this one).
struct Answer {
    len: u64,
    system: usize,
    /// The card buffer, and the piece's offset in it (`None` in the tests).
    buffer: Option<ID3D12Resource>,
    offset: u64,
    /// Released (its space rests).
    gone: AtomicBool,
    /// A program was declared to write it.
    written: AtomicBool,
    /// Its host copy, made the first time it is asked for.
    copy: OnceLock<Arc<crate::shadow::Shadow>>,
}
// SAFETY: D3D12 objects are free-threaded; the host copy is `Send + Sync`.
unsafe impl Send for Answer {}
unsafe impl Sync for Answer {}

static COPIES: RwLock<BTreeMap<u64, Arc<Answer>>> = RwLock::new(BTreeMap::new());

fn answers() -> std::sync::RwLockReadGuard<'static, BTreeMap<u64, Arc<Answer>>> {
    COPIES.read().unwrap_or_else(|e| e.into_inner())
}

fn answers_mut() -> std::sync::RwLockWriteGuard<'static, BTreeMap<u64, Arc<Answer>>> {
    COPIES.write().unwrap_or_else(|e| e.into_inner())
}

/// The answer holding `address`, with its address.
fn answer_at(address: u64) -> Option<(u64, Arc<Answer>)> {
    answers()
        .range(..=address)
        .next_back()
        .filter(|(a, p)| address < **a + p.len.max(UNIT))
        .map(|(a, p)| (*a, p.clone()))
}

impl State {
    fn new(base: u64, slots: u32) -> State {
        State {
            base,
            buffers: BTreeMap::new(),
            taken: vec![false; slots as usize],
            pieces: BTreeMap::new(),
            by_system: HashMap::new(),
            by_object: HashMap::new(),
            resting: VecDeque::new(),
            copies: Vec::new(),
            bytes: 0,
            upload: None,
            next_id: 0,
            large_made: 0,
            own_made: 0,
            marks: false,
            #[cfg(test)]
            no_card: false,
        }
    }

    fn slot_address(&self, slot: u32) -> u64 {
        self.base + u64::from(slot) * LARGE
    }

    /// The piece holding `address`.
    fn at(&self, address: u64) -> Option<(&u64, &Piece)> {
        self.pieces.range(..=address).next_back().filter(|(a, p)| address < **a + p.len.max(UNIT))
    }

    /// Live pieces whose system range meets `[a, b)`, by address.
    fn meeting(&self, a: usize, b: usize) -> Vec<u64> {
        let mut found = Vec::new();
        for part in a / REACH..=(b.max(a + 1) - 1) / REACH {
            let Some(there) = self.by_system.get(&part) else { continue };
            found.extend(there.iter().copied().filter(|address| self.pieces.get(address).is_some_and(|p| p.meets(a, b))));
        }
        found.sort_unstable();
        found.dedup();
        found
    }

    /// What waited for submissions that have now finished is free again.
    fn settle(&mut self) {
        self.settle_upto(crate_submissions().1);
        self.note_next_rest();
    }

    /// What waited for submissions up to `finished` is free again.
    fn settle_upto(&mut self, finished: u64) {
        while self.resting.front().is_some_and(|r| r.0 <= finished) {
            let Some((_, rest)) = self.resting.pop_front() else { break };
            add(SETTLED, 1);
            let address = match rest {
                Rest::Units(slot, first, n, address) => {
                    if let Some(free) = self.buffers.get_mut(&slot).and_then(|b| b.free.as_mut()) {
                        free.give(first, n);
                    }
                    address
                }
                Rest::Own(slot, address) => {
                    if let Some(b) = self.buffers.remove(&slot) {
                        for s in slot..slot + b.slots {
                            self.taken[s as usize] = false;
                        }
                        if b.resource.is_some() {
                            CARD_BYTES.fetch_sub(b.size, Relaxed);
                        }
                        // Lists not yet run that still hold the buffer keep it.
                        drop(b);
                    }
                    address
                }
            };
            if self.marks {
                // (A list that holds its host copy keeps it, and the card buffer.)
                let gone = answers_mut().remove(&address);
                drop(gone);
            }
        }
    }

    fn note_next_rest(&self) {
        if self.marks {
            NEXT_REST.store(self.resting.front().map_or(u64::MAX, |r| r.0), Ordering::Release);
        }
    }

    /// The first run of `n` free slots.
    fn free_slots(&self, n: u32) -> Option<u32> {
        let mut run = 0;
        for (i, &t) in self.taken.iter().enumerate() {
            run = if t { 0 } else { run + 1 };
            if run == n {
                return Some(i as u32 + 1 - n);
            }
        }
        None
    }

    /// Whether new buffers are made on the card (not in the tests' tables).
    fn makes_card_buffers(&self) -> bool {
        #[cfg(test)]
        {
            !self.no_card
        }
        #[cfg(not(test))]
        {
            true
        }
    }

    /// What a piece of `len` bytes needs, taken now under the table's lock: units of a large
    /// buffer that has them (first fit, lowest slot first), else the slots of a new buffer, to be
    /// made with the lock let go ([`room`]). `None` (counted) where no slot is free.
    fn plan(&mut self, len: u64) -> Option<Plan> {
        let (slots, size, large) = if len > OWN {
            let size = (len + TAIL).next_multiple_of(1 << 16);
            (size.div_ceil(LARGE) as u32, size, false)
        } else {
            if let Some(units) = self.take_units_anywhere((len / UNIT) as u32) {
                return Some(Plan::Units(units));
            }
            (1, LARGE, true)
        };
        let Some(slot) = self.free_slots(slots) else {
            add(NO_SLOT, 1);
            said_once(&SAID_SLOTS, "pieces: their address range is full; buffers made from now on are served from title memory (said once; counted)");
            return None;
        };
        for s in slot..slot + slots {
            self.taken[s as usize] = true;
        }
        Some(Plan::Make { slot, slots, start: self.slot_address(slot), size, large, card: self.makes_card_buffers() })
    }

    /// `n` units of the first large buffer that has them: its slot and the first unit.
    fn take_units_anywhere(&mut self, n: u32) -> Option<(u32, u32)> {
        self.buffers.iter_mut().find_map(|(&slot, b)| {
            let first = b.free.as_mut()?.take(n)?;
            Some((slot, first))
        })
    }

    /// The slots a [`Plan::Make`] took are free again (the buffer could not be made).
    fn unplan(&mut self, slot: u32, slots: u32) {
        for s in slot..slot + slots {
            if let Some(t) = self.taken.get_mut(s as usize) {
                *t = false;
            }
        }
    }

    /// A buffer made for a [`Plan::Make`] takes its slots; `large` with all its units free.
    fn install(&mut self, slot: u32, slots: u32, size: u64, large: bool, resource: Option<ID3D12Resource>) {
        let free = large.then(|| FreeRuns::full(UNITS));
        self.buffers.insert(slot, Buffer { resource, size, slots, free });
        if large {
            self.large_made += 1;
            add(LARGE_MADE, 1);
        } else {
            self.own_made += 1;
            add(OWN_MADE, 1);
        }
    }

    /// A new piece of `len` bytes (on 256) for `object`'s `used` bytes at `system`, in a room
    /// found under whatever holds `self` (the tests); [`make`] finds its room with the lock let go.
    #[cfg(test)]
    fn insert(&mut self, object: usize, kind: Kind, system: usize, used: usize, len: u64) -> Option<(u64, u64)> {
        let room = room(self, len)?;
        Some(self.put(object, kind, system, used, len, room, None))
    }

    /// The piece in the room `room` found for it.
    #[allow(clippy::too_many_arguments)]
    fn put(&mut self, object: usize, kind: Kind, system: usize, used: usize, len: u64, room: Room, hash: Option<u64>) -> (u64, u64) {
        let (slot, offset) = room;
        let address = self.slot_address(slot) + offset;
        self.next_id += 1;
        self.pieces.insert(address, Piece { slot, offset, len, system, used, object, kind, written: false, hash });
        for part in system / REACH..=(system + used.max(1) - 1) / REACH {
            self.by_system.entry(part).or_default().push(address);
        }
        if self.by_object.insert(object, address).is_none() && self.marks {
            WITH_PIECE[object_bucket(object)].fetch_add(1, Ordering::Release);
        }
        if self.marks {
            let buffer = self.buffers.get(&slot).and_then(|b| b.resource.clone());
            let answer = Answer {
                len,
                system,
                buffer,
                offset,
                gone: AtomicBool::new(false),
                written: AtomicBool::new(false),
                copy: OnceLock::new(),
            };
            answers_mut().insert(address, Arc::new(answer));
        }
        (address, self.next_id)
    }

    /// The piece at `address` is released (with `checked`, its system copy compared first): its
    /// space rests until the submissions started now have finished, and those the title made that
    /// the host has not begun.
    fn release(&mut self, address: u64, checked: bool) {
        if checked && check() {
            self.compare(address);
        }
        self.release_at(address, crate_submissions().0 + crate_queued());
        self.note_next_rest();
    }

    /// [`State::release`], with `started` the newest submission begun.
    fn release_at(&mut self, address: u64, started: u64) {
        let Some(p) = self.pieces.remove(&address) else { return };
        for part in p.system / REACH..=(p.system + p.used.max(1) - 1) / REACH {
            if let Some(there) = self.by_system.get_mut(&part) {
                there.retain(|&a| a != address);
                if there.is_empty() {
                    self.by_system.remove(&part);
                }
            }
        }
        if self.by_object.get(&p.object) == Some(&address) {
            self.by_object.remove(&p.object);
            if self.marks {
                WITH_PIECE[object_bucket(p.object)].fetch_sub(1, Ordering::Release);
            }
        }
        if self.marks
            && let Some(answer) = answers().get(&address)
        {
            answer.gone.store(true, Relaxed);
        }
        let own = self.buffers.get(&p.slot).is_some_and(|b| b.free.is_none());
        let rest = if own { Rest::Own(p.slot, address) } else { Rest::Units(p.slot, (p.offset / UNIT) as u32, (p.len / UNIT) as u32, address) };
        self.resting.push_back((started, rest));
    }

    /// With [`check`]: the system copy of the piece at `address` compared with what went up.
    fn compare(&self, address: u64) {
        let Some(p) = self.pieces.get(&address) else { return };
        let Some(was) = p.hash else { return };
        if p.written {
            add(CHECK_WRITTEN, 1);
            return;
        }
        let mut now = vec![0u8; p.used];
        if !read_system(p.system, &mut now) {
            add(CHECK_UNREADABLE, 1);
            return;
        }
        add(CHECKED, 1);
        add(CHECKED_BYTES, p.used as u64);
        if hash(&now) != was {
            add(CHECK_CHANGED, 1);
            add(CHECK_CHANGED_BYTES, p.used as u64);
            let n = CHANGED_EVER.fetch_add(1, Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                tracing::warn!(
                    "pieces (VICTORY_PIECES_CHECK): a piece's system copy changed after it went up: piece {address:#x}, system \
                     {:#x}+{:#x}, {}; the card read stale bytes ({n} since the start)",
                    p.system,
                    p.used,
                    KINDS[p.kind as usize]
                );
            }
        }
    }

    /// `len` bytes of upload memory, cut from the current upload buffer, or what must be made
    /// first. `made`, memory made for an earlier `Want` of the same `len`: a buffer of its own is
    /// taken; an upload buffer replaces the current one only if that still lacks room. What is not
    /// used any more is handed back, to be let go after the lock.
    fn cut(&mut self, len: u64, made: Option<Made>) -> Result<(Cut, Option<Made>), Want> {
        if len > OWN_UPLOAD {
            return match made {
                Some(Made::Own(buffer, data)) => Ok(((buffer, 0, data), None)),
                _ => Err(Want::Own(len)),
            };
        }
        let len16 = len.next_multiple_of(16);
        let spare = if self.upload.as_ref().is_none_or(|a| a.used + len16 > UPLOAD) {
            match made {
                Some(Made::Upload(a)) => self.upload.replace(a).map(Made::Upload),
                _ => return Err(Want::Upload),
            }
        } else {
            made
        };
        let a = self.upload.as_mut().ok_or(Want::Upload)?;
        let at = a.used;
        a.used += len16;
        // SAFETY: inside the upload buffer's mapping (`UPLOAD` bytes).
        Ok(((a.buffer.clone(), at, unsafe { a.data.add(at as usize) }), spare))
    }
}

/// Room for a piece: its slot and offset.
type Room = (u32, u64);

/// What a piece needs ([`State::plan`]).
enum Plan {
    /// Units of a large buffer, taken: its slot and the first unit.
    Units((u32, u32)),
    /// Slots `[slot, slot + slots)` at `start`, taken, for a new buffer of `size` bytes still to
    /// be made (`card`: on the card; not in the tests' tables).
    Make { slot: u32, slots: u32, start: u64, size: u64, large: bool, card: bool },
}

/// Where [`room`] finds the table: the pieces' lock, taken for each step and let go between them
/// ([`Locked`]), or a table its caller holds.
trait Table {
    fn with<R>(&mut self, f: impl FnOnce(&mut State) -> R) -> Option<R>;
}

impl Table for State {
    fn with<R>(&mut self, f: impl FnOnce(&mut State) -> R) -> Option<R> {
        Some(f(self))
    }
}

/// The table behind [`STATE`], locked for each step alone.
struct Locked;

impl Table for Locked {
    fn with<R>(&mut self, f: impl FnOnce(&mut State) -> R) -> Option<R> {
        state().as_mut().map(f)
    }
}

/// Room for a piece of `len` bytes (on 256). The table's lock is held only to take units or
/// slots and to install a new buffer, which is made with no lock of ours held (a creation takes
/// milliseconds, and every submission's [`take`] would wait for it). Two threads that both found
/// no room each make a large buffer; the second's is kept as room for later pieces (counted).
/// `None` (counted) where no slot is free or no buffer can be made.
fn room(t: &mut impl Table, len: u64) -> Option<Room> {
    let n = (len / UNIT) as u32;
    let (slot, first) = match t.with(|s| s.plan(len))?? {
        Plan::Units(units) => units,
        Plan::Make { slot, slots, start, size, large, card } => {
            let made = if card { card_buffer(start, size, large).map(Some) } else { Some(None) };
            let Some(made) = made else {
                t.with(|s| s.unplan(slot, slots));
                add(NO_BUFFER, 1);
                said_once(&SAID_BUFFER, "pieces: no buffer on the card for more pieces; buffers made from now on are served from title memory (said once; counted)");
                return None;
            };
            if !large {
                t.with(|s| s.install(slot, slots, size, false, made))?;
                return Some((slot, 0));
            }
            let units = t.with(|s| {
                s.install(slot, slots, size, true, made);
                s.take_units_anywhere(n)
            })??;
            if units.0 != slot {
                add(RACE_KEPT, 1);
            }
            units
        }
    };
    Some((slot, u64::from(first) * UNIT))
}

/// The card buffer of a new buffer of pieces at `start` (committed whole, zeroed). Called with no
/// lock of ours held ([`room`]).
fn card_buffer(start: u64, size: u64, large: bool) -> Option<ID3D12Resource> {
    let host = crate::host::host()?;
    let resource = host.uav_buffer(size)?;
    crate::host::name(&resource, || format!("pieces {start:#x}+{size:#x}, {}", if large { "large" } else { "a piece's own" }));
    CARD_BYTES.fetch_add(size, Relaxed);
    Some(resource)
}

/// The card bytes of the buffers of pieces made so far (they live to the end, own ones aside).
static CARD_BYTES: AtomicU64 = AtomicU64::new(0);

/// Upload memory a cut lacks ([`State::cut`]): a buffer of its own of that many bytes, or a new
/// upload buffer.
enum Want {
    Own(u64),
    Upload,
}

/// Upload memory made for a [`Want`], with no lock held ([`make_upload`]).
enum Made {
    Own(ID3D12Resource, *mut u8),
    Upload(Upload),
}

/// A cut of upload memory: the buffer, the offset in it, where the CPU writes the bytes.
type Cut = (ID3D12Resource, u64, *mut u8);

/// The upload memory `want` asks for. Called with no lock held: a creation is a driver call.
fn make_upload(want: Want) -> Option<Made> {
    let host = crate::host::host()?;
    Some(match want {
        Want::Own(len) => {
            let (buffer, data) = host.upload_buffer(len)?;
            Made::Own(buffer, data)
        }
        Want::Upload => {
            let (buffer, data) = host.upload_buffer(UPLOAD)?;
            crate::host::name(&buffer, || "the pieces' upload memory".into());
            Made::Upload(Upload { buffer, data, used: 0 })
        }
    })
}

/// `len` bytes of upload memory: the buffer, the offset in it, where the CPU writes them. Memory to
/// be made is made with the lock let go; then the cut is made with it (the spare, if any, let go
/// after the lock).
fn upload(len: u64) -> Option<Cut> {
    let want = {
        let mut g = state();
        match g.as_mut()?.cut(len, None) {
            Ok((cut, _)) => return Some(cut),
            Err(want) => want,
        }
    };
    let made = make_upload(want)?;
    let mut g = state();
    let (cut, spare) = g.as_mut()?.cut(len, Some(made)).ok()?;
    drop(g);
    drop(spare);
    Some(cut)
}

static SAID_SLOTS: std::sync::Once = std::sync::Once::new();
static SAID_BUFFER: std::sync::Once = std::sync::Once::new();
static SAID_UPLOAD: std::sync::Once = std::sync::Once::new();

fn said_once(once: &'static std::sync::Once, text: &'static str) {
    once.call_once(|| tracing::warn!("{text}"));
}

/// The submissions begun and finished.
fn crate_submissions() -> (u64, u64) {
    crate::host::submissions()
}

/// Submissions the title made that the host has not begun.
fn crate_queued() -> u64 {
    crate::queue::queued()
}

/// Reads `into.len()` bytes of title memory at `system` (safe while the memory goes away).
fn read_system(system: usize, into: &mut [u8]) -> bool {
    crate::host::read_into(system as *const u8, into)
}

/// A plain 64-bit hash of `bytes` for the check (not a defence against anything).
fn hash(bytes: &[u8]) -> u64 {
    let mut h = 0x9E37_79B9_7F4A_7C15u64 ^ bytes.len() as u64;
    let mut words = bytes.chunks_exact(8);
    for w in &mut words {
        let v = u64::from_le_bytes(w.try_into().unwrap_or_default());
        h = (h ^ v).wrapping_mul(0x0000_0100_0000_01B3).rotate_left(29);
    }
    for &b in words.remainder() {
        h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3);
    }
    h ^ (h >> 31)
}

/// The title creates buffer object `object` (its vtable `vtable`) over `len` bytes of memory at
/// `system`; `streamed`: that memory lies in the pager's window A. Streamed memory gets a piece:
/// its address, which the object's +0x38 holds from now on, its bytes as they are now on their
/// way up. None for other memory, for a vertex copy (whose bytes the title writes again), and
/// (counted) when the card or the range has no room: the buffer is then served from title memory
/// as any other.
pub fn make(object: usize, vtable: usize, system: usize, len: usize, streamed: bool) -> Option<u64> {
    if RANGE[1].load(Relaxed) == 0 {
        return None;
    }
    let kind = kind_of(vtable);
    if !streamed || kind == Kind::VertexCopy {
        // The object was made before, over streamed memory, and not ended since: that piece is
        // not its any more. (Mostly it has none: answered with no lock.)
        if may_have_piece(object)
            && let Some(s) = state().as_mut()
            && let Some(old) = s.by_object.get(&object).copied()
        {
            s.release(old, false);
            add(REMADE, 1);
        }
        if streamed {
            add(VERTEX_LEFT, 1);
        }
        return None;
    }
    let began = std::time::Instant::now();
    let plen = (len as u64).max(1).next_multiple_of(UNIT);
    {
        let mut g = state();
        let s = g.as_mut()?;
        s.settle();
        if let Some(&old) = s.by_object.get(&object) {
            s.release(old, false);
            add(REMADE, 1);
        }
        let meeting = s.meeting(system, system + len.max(1));
        if !meeting.is_empty() {
            add(OVER_LIVE, 1);
        }
    }
    // (Found with the lock let go while anything is made.)
    let Some(room) = room(&mut Locked, plen) else {
        add(REFUSED, 1);
        return None;
    };
    // The bytes as they are now (with the check: their hash), read before the piece is put so
    // that nothing else sees it without them.
    let cut = bytes_up(system, len);
    let checked = if check() && cut.is_some() { Some(hash_system(system, len)) } else { None };
    let address = {
        let mut g = state();
        let s = g.as_mut()?;
        // The object made again on another thread meanwhile (not expected): the last making's
        // piece is the object's.
        if let Some(&old) = s.by_object.get(&object) {
            s.release(old, false);
            add(REMADE, 1);
        }
        let (address, _) = s.put(object, kind, system, len, plen, room, checked);
        let to = s.buffers.get(&room.0).and_then(|b| b.resource.clone());
        match (&cut, to) {
            (Some((from, offset, _)), Some(to)) => {
                s.copies.push(CopyUp { from: from.clone(), offset: *offset, to, at: room.1, len: len as u64 });
                TAKEABLE.store(true, Ordering::Release);
            }
            // Bytes that could not go up: no piece after all (its space rests, as a release's).
            (None, _) if len > 0 => {
                s.release(address, false);
                return None;
            }
            _ => {}
        }
        address
    };
    add(MADE + kind as usize, 1);
    add(MADE_BYTES, len as u64);
    add(MADE_US, began.elapsed().as_micros() as u64);
    Some(address)
}

/// The hash of `len` bytes of title memory at `system` (the check).
fn hash_system(system: usize, len: usize) -> u64 {
    let mut now = vec![0u8; len];
    if !read_system(system, &mut now) {
        add(CHECK_UNREADABLE, 1);
    }
    hash(&now)
}

/// `len` bytes of title memory at `system` read into upload memory (the bound waited for first):
/// where they are. None (counted) without upload memory.
fn bytes_up(system: usize, len: usize) -> Option<Cut> {
    if len == 0 {
        return None;
    }
    wait_for_room(len as u64);
    let Some(cut) = upload(len as u64) else {
        add(NO_UPLOAD, 1);
        said_once(&SAID_UPLOAD, "pieces: no upload memory; a piece's bytes did not go up (said once; counted)");
        release_room(len as u64);
        return None;
    };
    // SAFETY: the upload memory cut for these `len` bytes.
    let into = unsafe { std::slice::from_raw_parts_mut(cut.2, len) };
    if !read_system(system, into) {
        add(UNREADABLE, 1);
    }
    Some(cut)
}

/// The piece made at `address` was not used after all (the title's creation failed after it):
/// released at once.
pub fn unmade(address: u64) {
    if let Some(s) = state().as_mut() {
        s.release(address, false);
    }
}

/// The title ends buffer object `object` (before its function runs): its piece is released.
pub fn ended(object: usize) {
    if RANGE[1].load(Relaxed) == 0 || !may_have_piece(object) {
        return;
    }
    let mut g = state();
    let Some(s) = g.as_mut() else { return };
    if let Some(address) = s.by_object.get(&object).copied() {
        s.release(address, true);
        add(ENDED, 1);
    }
}

/// Whether `len` more upload bytes over `bytes` waiting pass the bound (one making alone always
/// may).
fn over_bound(bytes: u64, len: u64) -> bool {
    bytes > 0 && bytes + len > MOST
}

/// Waits, if upload bytes over the bound wait for a submission, until one took them (at most a
/// second, counted); then counts `len` with them.
fn wait_for_room(len: u64) {
    let mut g = state();
    let busy = |g: &Option<State>| g.as_ref().is_some_and(|s| over_bound(s.bytes, len));
    if busy(&g) {
        add(WAITS, 1);
        let until = std::time::Instant::now() + std::time::Duration::from_secs(1);
        while busy(&g) {
            let left = until.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                add(WAIT_TIMEOUTS, 1);
                break;
            }
            g = DRAINED.wait_timeout(g, left).unwrap_or_else(|e| e.into_inner()).0;
        }
    }
    if let Some(s) = g.as_mut() {
        s.bytes += len;
        TAKEABLE.store(true, Ordering::Release);
    }
}

fn release_room(len: u64) {
    if let Some(s) = state().as_mut() {
        s.bytes = s.bytes.saturating_sub(len);
    }
}

/// The copies waiting for the submission about to start, to be sent ahead of its lists on the
/// queue they run on. The caller keeps each source and destination alive until the copies have
/// run. Empty while pieces are off.
///
/// With nothing to take and no resting space due it returns without the table's lock. An early
/// return cannot strand a copy: [`make`] pushes it and sets [`TAKEABLE`] in one hold, before it
/// returns to the title, which submits a list naming the piece only after that.
pub(crate) fn take() -> Vec<CopyUp> {
    if RANGE[1].load(Relaxed) == 0
        || !TAKEABLE.load(Ordering::Acquire) && NEXT_REST.load(Ordering::Acquire) > crate_submissions().1
    {
        return Vec::new();
    }
    let mut g = state();
    let Some(s) = g.as_mut() else { return Vec::new() };
    s.settle();
    let copies = std::mem::take(&mut s.copies);
    let had = s.bytes;
    s.bytes = 0;
    TAKEABLE.store(false, Ordering::Release);
    drop(g);
    if had != 0 {
        DRAINED.notify_all();
    }
    copies
}

/// The copies a submission sent up (from [`take`]).
pub(crate) fn sent(copies: &[CopyUp]) {
    add(UPLOADED, copies.len() as u64);
    add(UPLOADED_BYTES, copies.iter().map(|c| c.len).sum());
}

/// The pager takes the memory `[system, system + len)` back (window-A addresses, before its
/// function runs): the pieces whose system copies meet it are released.
pub fn released(system: usize, len: usize) {
    if RANGE[1].load(Relaxed) == 0 {
        return;
    }
    let mut g = state();
    let Some(s) = g.as_mut() else { return };
    for address in s.meeting(system, system + len.max(1)) {
        s.release(address, true);
        add(RELEASED, 1);
    }
}

/// The system copy of piece address `address`: where the CPU finds the bytes the piece was made
/// from. None for an address with no piece (live or resting).
pub fn system(address: u64) -> Option<u64> {
    if !holds(address, 1) {
        return None;
    }
    let (a, p) = answer_at(address)?;
    Some(p.system as u64 + (address - a))
}

/// Who reads at an address it was given ([`readable`]).
#[derive(Clone, Copy)]
pub(crate) enum Reader {
    /// A read of title memory (`crate::host::read_into` and the copies of ours).
    Fill = 0,
    /// Rectangle expansion.
    Rects = 1,
    /// The ray-tracing input's packed indices and positions.
    Expand = 2,
    /// A `Map` of a resource object at a piece.
    Map = 3,
}

/// Where we read `[at, at + len)` (an address the title gave): a piece's system copy for a
/// piece's address (counted by reader, and apart where a program was declared to write the piece
/// or it was released), else `at`.
pub(crate) fn readable(at: u64, len: u64, reader: Reader) -> u64 {
    if !holds(at, len) {
        return at;
    }
    let Some((a, p)) = answer_at(at) else {
        add(READ_NO_PIECE, 1);
        return at;
    };
    add(READS + reader as usize, 1);
    if p.written.load(Relaxed) || p.gone.load(Relaxed) {
        add(READS_STALE, 1);
    }
    p.system as u64 + (at - a)
}

/// The source a copy of ours of `len` bytes from `src` to `dst` reads (`crate::host`'s
/// `copy_mapped`): a piece's system copy for a piece's address; `None` (refused, counted) for a
/// copy into title memory (`title_dst`) at a piece's address.
pub(crate) fn copy_source(dst: *mut u8, src: *const u8, len: usize, title_dst: bool) -> Option<*const u8> {
    if title_dst && holds(dst as u64, len as u64) {
        refused(Refused::TitleCopy, dst as u64, len as u64);
        return None;
    }
    Some(readable(src as u64, len as u64, Reader::Fill) as *const u8)
}

/// The host copy that answers piece address `address` (`crate::shadow`'s lookups divert here):
/// the piece's, live or resting, made the first time it is asked for; none (counted) where no
/// piece is, which is answered as a missing buffer.
pub(crate) fn shadow_at(address: u64) -> Option<Arc<crate::shadow::Shadow>> {
    let Some((a, p)) = answer_at(address) else {
        add(LOOKUP_NONE, 1);
        return None;
    };
    let buffer = p.buffer.as_ref()?;
    Some(
        p.copy
            .get_or_init(|| {
                add(COPIES_MADE, 1);
                crate::shadow::Shadow::piece_copy(buffer, p.offset, a, p.len, p.system)
            })
            .clone(),
    )
}

/// Shaders were declared to write `[address, address + len)`, piece addresses: the piece is the
/// card's from now on.
pub(crate) fn gpu_written(address: u64, len: u64) {
    if !holds(address, len) {
        return;
    }
    let Some((a, p)) = answer_at(address) else { return };
    if !p.written.swap(true, Relaxed) {
        add(WRITTEN, 1);
        if let Some(piece) = state().as_mut().and_then(|s| s.pieces.get_mut(&a)) {
            piece.written = true;
        }
    }
}

/// A write of ours at a piece's address.
#[derive(Clone, Copy)]
pub(crate) enum Refused {
    /// A list's write of a value.
    ListWrite = 0,
    /// A title copy made in memory, into a piece.
    TitleCopy = 1,
}

const REFUSALS: [&str; 2] = ["list writes", "title copies in memory"];

/// A write at a piece's address is refused: counted, the first of each kind said.
pub(crate) fn refused(what: Refused, at: u64, len: u64) {
    add(REFUSED_WRITES + what as usize, 1);
    static SAID: [std::sync::Once; 2] = [const { std::sync::Once::new() }; 2];
    SAID[what as usize].call_once(|| {
        tracing::warn!(
            "pieces: a write of ours at a piece's address is refused ({}; at {at:#x}, {len} bytes; said once per kind, counted)",
            REFUSALS[what as usize]
        )
    });
}

/// The compute graph's source object `object` asks for `size` bytes over its buffer: its piece's
/// address, the memory the title's new buffer is made at. None (counted) for a source with no
/// piece.
pub fn alias_source(object: usize, size: u64) -> Option<u64> {
    if RANGE[1].load(Relaxed) == 0 {
        return None;
    }
    if !may_have_piece(object) {
        add(ALIAS_NO_PIECE, 1);
        return None;
    }
    let g = state();
    let s = g.as_ref()?;
    let Some(&address) = s.by_object.get(&object) else {
        add(ALIAS_NO_PIECE, 1);
        return None;
    };
    if s.at(address).is_some_and(|(a, p)| address - a + size > p.len) {
        add(ALIAS_PAST_END, 1);
    }
    add(ALIASED, 1);
    Some(address)
}

// ---- counts ----

const MADE: usize = 0; // by kind, 3
const MADE_BYTES: usize = 3;
const MADE_US: usize = 4;
const OVER_LIVE: usize = 5;
const REFUSED: usize = 6;
const NO_SLOT: usize = 7;
const NO_BUFFER: usize = 8;
const LARGE_MADE: usize = 9;
const OWN_MADE: usize = 10;
const RELEASED: usize = 11;
const SETTLED: usize = 12;
const ENDED: usize = 13;
const REMADE: usize = 14;
const VERTEX_LEFT: usize = 15;
const NO_UPLOAD: usize = 16;
const UNREADABLE: usize = 17;
const WAITS: usize = 18;
const WAIT_TIMEOUTS: usize = 19;
const READS: usize = 20; // by reader, 4
const READS_STALE: usize = 24;
const READ_NO_PIECE: usize = 25;
const WRITTEN: usize = 26;
const REFUSED_WRITES: usize = 27; // by kind, 2
const ALIAS_NO_PIECE: usize = 29;
const ALIAS_PAST_END: usize = 30;
const ALIASED: usize = 31;
const UPLOADED: usize = 32;
const UPLOADED_BYTES: usize = 33;
const LOOKUP_NONE: usize = 34;
const COPIES_MADE: usize = 35;
const RACE_KEPT: usize = 36;
const CHECKED: usize = 37;
const CHECKED_BYTES: usize = 38;
const CHECK_CHANGED: usize = 39;
const CHECK_CHANGED_BYTES: usize = 40;
const CHECK_WRITTEN: usize = 41;
const CHECK_UNREADABLE: usize = 42;
const COUNTS: usize = 43;

static COUNTED: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
/// Pieces the check found changed, since the start.
static CHANGED_EVER: AtomicU64 = AtomicU64::new(0);

#[inline]
fn add(i: usize, n: u64) {
    COUNTED[i].fetch_add(n, Relaxed);
}

/// The line, once a minute while the range is open (`frames`: those since the last call, summed
/// until the minute is up).
pub(crate) fn line(frames: f64) {
    if RANGE[1].load(Relaxed) == 0 {
        return;
    }
    static AT: Mutex<Option<(std::time::Instant, f64)>> = Mutex::new(None);
    let frames = {
        let mut at = AT.lock().unwrap_or_else(|e| e.into_inner());
        let (since, summed) = at.get_or_insert((std::time::Instant::now(), 0.0));
        *summed += frames;
        if since.elapsed() < std::time::Duration::from_secs(60) {
            return;
        }
        let f = summed.max(1.0);
        *at = Some((std::time::Instant::now(), 0.0));
        f
    };
    let c: [u64; COUNTS] = std::array::from_fn(|i| COUNTED[i].swap(0, Relaxed));
    let (live, live_bytes, resting, large, own) = state().as_ref().map_or((0, 0, 0, 0, 0), |s| {
        (s.pieces.len(), s.pieces.values().map(|p| p.len).sum::<u64>(), s.resting.len(), s.large_made, s.own_made)
    });
    let per = |i: usize| c[i] as f64 / frames;
    tracing::info!(
        "pieces (VICTORY_PIECES{}) over {frames:.0} frames: per frame {:.1} made ({:.1} placed, {:.1} other; {:.2} MB, \
         {:.0} us), {:.2} MB up in {:.1} copies; {:.1} ended, {:.1} released by the pager, {:.1} made again, {:.1} vertex \
         copies left to title memory, {:.2} over live pieces; now {live} live ({:.0} MB), {resting} resting, {large} large \
         and {own} own buffers ({:.0} MB on the card); refused: {} no room ({} no slot, {} no buffer), {} no upload memory, \
         {} unreadable, {} waits for upload room ({} timed out); our reads at pieces' addresses sent to the system copy: \
         {} fills, {} rectangles, {} ray-tracing inputs, {} maps ({} of written or released pieces), {} with no piece; \
         {} pieces written by shaders, {} host copies made, {} lookups with no piece, {} spaces settled, {} buffers kept \
         after a race; writes refused: {} list writes, {} title copies; aliases {} ({} with no piece, {} past the end); check: {} pieces compared ({:.1} MB), {} changed \
         ({:.1} MB; {} since the start, expected 0), {} written left out, {} unreadable",
        if check() { ", VICTORY_PIECES_CHECK" } else { "" },
        per(MADE) + per(MADE + 1) + per(MADE + 2),
        per(MADE + Kind::Placed as usize),
        per(MADE + Kind::Other as usize),
        per(MADE_BYTES) / 1e6,
        per(MADE_US),
        per(UPLOADED_BYTES) / 1e6,
        per(UPLOADED),
        per(ENDED),
        per(RELEASED),
        per(REMADE),
        per(VERTEX_LEFT),
        per(OVER_LIVE),
        live_bytes as f64 / 1e6,
        CARD_BYTES.load(Relaxed) as f64 / 1e6,
        c[REFUSED],
        c[NO_SLOT],
        c[NO_BUFFER],
        c[NO_UPLOAD],
        c[UNREADABLE],
        c[WAITS],
        c[WAIT_TIMEOUTS],
        c[READS],
        c[READS + 1],
        c[READS + 2],
        c[READS + 3],
        c[READS_STALE],
        c[READ_NO_PIECE],
        c[WRITTEN],
        c[COPIES_MADE],
        c[LOOKUP_NONE],
        c[SETTLED],
        c[RACE_KEPT],
        c[REFUSED_WRITES],
        c[REFUSED_WRITES + 1],
        c[ALIASED],
        c[ALIAS_NO_PIECE],
        c[ALIAS_PAST_END],
        c[CHECKED],
        c[CHECKED_BYTES] as f64 / 1e6,
        c[CHECK_CHANGED],
        c[CHECK_CHANGED_BYTES] as f64 / 1e6,
        CHANGED_EVER.load(Relaxed),
        c[CHECK_WRITTEN],
        c[CHECK_UNREADABLE],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: u64 = 0x80_0000_0000;

    /// A table of `slots` slots at [`BASE`] that makes no card buffers.
    fn table(slots: u32) -> State {
        let mut s = State::new(BASE, slots);
        s.no_card = true;
        s
    }

    fn piece(s: &mut State, object: usize, system: usize, len: usize) -> Option<u64> {
        let plen = (len as u64).max(1).next_multiple_of(UNIT);
        s.insert(object, Kind::Other, system, len, plen).map(|(a, _)| a)
    }

    /// The plain first-fit walk [`FreeRuns`] stands for.
    fn take_units(free: &mut BTreeMap<u32, u32>, n: u32) -> Option<u32> {
        let (&first, &len) = free.iter().find(|&(_, &len)| len >= n)?;
        free.remove(&first);
        if len > n {
            free.insert(first + n, len - n);
        }
        Some(first)
    }

    fn give(free: &mut BTreeMap<u32, u32>, mut first: u32, mut n: u32) {
        if let Some((&a, &len)) = free.range(..first).next_back()
            && a + len == first
        {
            free.remove(&a);
            first = a;
            n += len;
        }
        if let Some(&len) = free.get(&(first + n)) {
            free.remove(&(first + n));
            n += len;
        }
        free.insert(first, n);
    }

    #[test]
    fn pieces_free_runs_find_what_first_fit_finds() {
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move |below: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % u64::from(below)) as u32
        };
        for units in [20_000, UNITS] {
            let mut runs = FreeRuns::full(units);
            let mut plain = BTreeMap::from([(0, units)]);
            let mut live: Vec<(u32, u32)> = Vec::new();
            let (mut found, mut refused) = (0, 0);
            for step in 0..6000 {
                if live.is_empty() || next(5) < 3 {
                    let n = match next(10) {
                        0 => 1 + next(units / 4),
                        1..=3 => 1 + next(2048),
                        _ => 1 + next(64),
                    };
                    let got = runs.take(n);
                    assert_eq!(got, take_units(&mut plain, n), "step {step}: {n} units");
                    match got {
                        Some(first) => {
                            live.push((first, n));
                            found += 1;
                        }
                        None => refused += 1,
                    }
                } else {
                    let (first, n) = live.swap_remove(next(live.len() as u32) as usize);
                    runs.give(first, n);
                    give(&mut plain, first, n);
                }
                assert_eq!(runs.at, plain, "step {step}");
            }
            assert!(found > 1000 && refused > 0, "{units} units: {found} found, {refused} refused");
        }
    }

    #[test]
    fn pieces_are_packed_on_256_bytes_in_the_first_slot() {
        let mut s = table(4);
        let a = piece(&mut s, 1, 0x1000, 100).unwrap();
        let b = piece(&mut s, 2, 0x2000, 256).unwrap();
        let c = piece(&mut s, 3, 0x3000, 257).unwrap();
        let d = piece(&mut s, 4, 0x4000, 0).unwrap();
        assert_eq!((a, b, c, d), (BASE, BASE + 256, BASE + 512, BASE + 1024));
        assert_eq!(s.large_made, 1);
        assert_eq!(s.at(BASE + 300).map(|(a, _)| *a), Some(b));
        assert_eq!(s.at(BASE + 1024 + 255).map(|(a, _)| *a), Some(d));
        assert!(s.at(BASE + 1024 + 256).is_none());
    }

    #[test]
    fn pieces_a_full_large_buffer_opens_the_next_slot_and_big_pieces_get_their_own() {
        let mut s = table(8);
        let most = (LARGE - TAIL) as usize;
        let a = piece(&mut s, 1, 0x10000, (OWN - UNIT) as usize).unwrap();
        let b = piece(&mut s, 2, 0x20000, most - (OWN - UNIT) as usize).unwrap();
        assert_eq!((a, b), (BASE, BASE + OWN - UNIT));
        let c = piece(&mut s, 3, 0x30000, 1).unwrap();
        assert_eq!(c, BASE + LARGE);
        let own_len = (LARGE + LARGE / 2) as usize;
        let d = piece(&mut s, 4, 0x40000, own_len).unwrap();
        assert_eq!(d, BASE + 2 * LARGE);
        let own = s.buffers.get(&2).unwrap();
        assert!(own.free.is_none());
        assert_eq!(own.size, (own_len as u64 + TAIL).next_multiple_of(1 << 16));
        assert_eq!(own.slots, 2);
        assert_eq!(s.free_slots(1), Some(4));
        assert_eq!((s.large_made, s.own_made), (2, 1));
    }

    #[test]
    fn pieces_a_full_range_refuses() {
        let mut s = table(1);
        assert!(piece(&mut s, 1, 0x1000, LARGE as usize).is_none());
        assert_eq!(piece(&mut s, 2, 0x1000, OWN as usize), Some(BASE));
        assert!(piece(&mut s, 3, 0x2000, OWN as usize + 1).is_none());
        assert!(piece(&mut s, 4, 0x3000, OWN as usize).is_none());
        assert_eq!(piece(&mut s, 5, 0x4000, 256), Some(BASE + OWN));
    }

    #[test]
    fn pieces_released_space_rests_until_the_submissions_started_before_have_finished() {
        let mut s = table(4);
        let a = piece(&mut s, 1, 0x1000, 512).unwrap();
        let b = piece(&mut s, 2, 0x2000, 256).unwrap();
        assert_eq!(b, a + 512);
        s.release_at(a, 10);
        assert!(s.at(a).is_none() && !s.by_object.contains_key(&1));
        assert!(s.meeting(0x1000, 0x1001).is_empty());
        s.settle_upto(9);
        assert_eq!(piece(&mut s, 3, 0x3000, 256).unwrap(), b + 256);
        s.settle_upto(10);
        assert!(s.resting.is_empty());
        assert_eq!(piece(&mut s, 4, 0x4000, 512).unwrap(), a);
    }

    #[test]
    fn pieces_an_own_buffer_gives_its_slots_back_once_settled() {
        let mut s = table(4);
        let a = piece(&mut s, 1, 0x1000, (OWN + 1) as usize).unwrap();
        assert_eq!(a, BASE);
        assert_eq!(s.free_slots(1), Some(1));
        s.release_at(a, 3);
        assert_eq!(s.free_slots(1), Some(1));
        s.settle_upto(3);
        assert_eq!(s.free_slots(1), Some(0));
        assert!(s.buffers.is_empty());
    }

    #[test]
    fn pieces_are_found_by_system_range_and_object() {
        let mut s = table(2);
        let a = piece(&mut s, 1, REACH - 16, 64).unwrap();
        let b = piece(&mut s, 2, REACH + 8, 8).unwrap();
        assert_eq!(s.meeting(REACH, REACH + 1), vec![a]);
        assert_eq!(s.meeting(REACH + 8, REACH + 9), vec![a, b]);
        assert!(s.meeting(REACH + 48, REACH + 64).is_empty());
        assert_eq!(s.by_object.get(&2), Some(&b));
        s.release_at(a, 0);
        assert_eq!(s.meeting(REACH, REACH + 16), vec![b]);
    }

    #[test]
    fn pieces_upload_bound_lets_one_making_through() {
        assert!(!over_bound(0, MOST * 2));
        assert!(!over_bound(MOST - 16, 16));
        assert!(over_bound(MOST - 16, 17));
        assert!(over_bound(1, MOST));
    }

    #[test]
    fn pieces_holds_is_the_range_test() {
        let (base, size) = (BASE, 2 * LARGE);
        assert!(in_range(base, base, size) && in_range(base + size - 1, base, size));
        assert!(!in_range(base - 1, base, size) && !in_range(base + size, base, size));
        assert!(!in_range(0, base, size));
        assert!(!in_range(base, base, 0));
    }

    #[test]
    fn pieces_check_hash_sees_a_changed_byte() {
        let mut bytes: Vec<u8> = (0..1003u32).map(|i| (i * 13 + 5) as u8).collect();
        let was = hash(&bytes);
        assert_eq!(hash(&bytes), was);
        bytes[1001] ^= 1;
        assert_ne!(hash(&bytes), was, "a byte of the tail");
        bytes[1001] ^= 1;
        bytes[8] ^= 0x80;
        assert_ne!(hash(&bytes), was, "a byte of a word");
    }

    /// The table behind the switch's state, with a range opened for the test: a piece is answered
    /// by address from its making until its space has settled, and its system copy is where our
    /// reads go; the check finds a system copy the title changed.
    #[test]
    fn pieces_answers_follow_the_table() {
        static ONE: Mutex<()> = Mutex::new(());
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        const AT: u64 = 0xC0_0000_0000;
        let mut s = State::new(AT, 2);
        s.no_card = true;
        s.marks = true;
        RANGE[0].store(AT, Relaxed);
        RANGE[1].store(2 * LARGE, Relaxed);
        let mut bytes = vec![7u8; 600];
        let system = bytes.as_ptr() as usize;
        let room = room(&mut s, 768).unwrap();
        let (address, _) = s.put(0x5000, Kind::Placed, system, 600, 768, room, Some(hash(&bytes)));
        assert_eq!(address, AT);
        assert!(holds(address + 700, 1));
        assert_eq!(readable(address + 10, 4, Reader::Fill), system as u64 + 10);
        assert_eq!(system_of_for_test(address + 599), Some(system as u64 + 599));
        assert!(may_have_piece(0x5000));
        // Released: still answered (resting) until it settles.
        s.release_at(address, 5);
        assert!(!may_have_piece(0x5000));
        assert!(answers().get(&address).is_some_and(|a| a.gone.load(Relaxed)));
        s.settle_upto(5);
        assert!(answers().get(&address).is_none());
        assert_eq!(readable(address, 4, Reader::Fill), address, "nothing there any more");
        // The check: bytes changed after the making.
        let room = super::room(&mut s, 768).unwrap();
        let (again, _) = s.put(0x6000, Kind::Placed, system, 600, 768, room, Some(hash(&bytes)));
        bytes[3] = 9;
        let before = CHANGED_EVER.load(Relaxed);
        s.compare(again);
        assert_eq!(CHANGED_EVER.load(Relaxed), before + 1);
        s.release_at(again, 0);
        s.settle_upto(0);
        RANGE[1].store(0, Relaxed);
        RANGE[0].store(0, Relaxed);
        for b in &WITH_PIECE {
            b.store(0, Ordering::Release);
        }
        drop(bytes);
    }

    fn system_of_for_test(address: u64) -> Option<u64> {
        system(address)
    }
}
