//! Host memory for the textures the title fills, and for their staging
//! buffers, cut from blocks made once.
//!
//! Each such texture had an allocation of its own and its staging buffer
//! another. On an RX 7900 XTX an allocation takes about 310 microseconds
//! whatever its size, on one thread (`texture::allocation_costs`), and a
//! texture cut from a block 6: the pass that makes the textures shaders
//! pick by index (`draw.rs` `heap_textures`) got through 350-500 of the
//! 24,000 queued when the world loads in each of its 250 ms turns, some
//! forty seconds of a world without its textures.
//! `VICTORY_TEXTURE_POOL=0` makes every one an allocation of its own again.
//!
//! A piece given back is used again only two seconds later (nothing the card
//! was told before that is still running: Windows resets a card that takes
//! that long over one submission), and by then no list names it (the owners' rule, as for allocations of their own): a
//! texture's piece comes back when the last reference to the host texture
//! goes (an object of ours the texture holds says so), a staging buffer's
//! when the last list that recorded its copy is reset. A staging piece
//! needs less ([`STAGING_REST`]): it waits for every submission begun when
//! it came back to finish, as an object let go does (`crate::host::retire`).
//!
//! Staging blocks lie in the card's memory that the CPU maps where the card
//! has it ([`staging_bar`], `VICTORY_STAGING_BAR`), and there are at most
//! [`staging_cap`] bytes of them (`VICTORY_STAGING_MB`).

use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::{Condvar, Mutex, MutexGuard};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// Bytes of a block; pieces of more than half of one are not pooled (with
/// blocks made ahead, [`ahead`]: of more than one).
const BLOCK: u64 = 64 << 20;

/// Bytes of a block of the texture pool (`VICTORY_POOL_BLOCK_MB`, 4 to 64
/// MiB; unset: [`BLOCK`], as before). Smaller blocks give the card's memory
/// back at a finer grain and trap less of it in holes of half-used blocks
/// (4 GB cards). Staging blocks keep [`BLOCK`].
// From vix0e0e/VIctory-LITE f702b8022 (`texture_block_bytes`).
fn texture_block_bytes() -> u64 {
    static BYTES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| texture_block_from(std::env::var("VICTORY_POOL_BLOCK_MB").ok().as_deref()))
}

/// [`texture_block_bytes`] from what `VICTORY_POOL_BLOCK_MB` says.
fn texture_block_from(asked: Option<&str>) -> u64 {
    match asked.and_then(|v| v.trim().parse::<u64>().ok()).filter(|&mb| mb > 0) {
        Some(mb) => {
            let mb = mb.clamp(4, 64);
            tracing::info!(mb, "texture pool blocks of their own size (VICTORY_POOL_BLOCK_MB)");
            mb << 20
        }
        None => BLOCK,
    }
}
/// Blocks with nothing in them that are kept.
const SPARE: usize = 2;
/// The same while the card has room ([`room`]): 4 GiB of them.
const SPARE_KEPT: usize = 64;
/// The same of blocks of staging buffers, which are the PC's memory: run
/// crash-1 held 5.2 GB of them.
const STAGING_KEPT: usize = 8;
/// The same with `crate::trim::trim_idle` (From ReTerryDavis/ReVIctory
/// a64e9586c): 14 blocks (896 MB) stood upstream for 74 MB of staging alive
/// and what rested (some 85 MB uploaded a second).
const STAGING_TRIMMED: usize = 4;

/// How many empty blocks of staging buffers are kept.
fn staging_kept() -> usize {
    if crate::trim::trim_idle() { STAGING_TRIMMED } else { STAGING_KEPT }
}
/// How many are kept now.
static SPARES: AtomicUsize = AtomicUsize::new(SPARE);

/// Sets how many empty blocks stay, by the card's memory (budget and use):
/// [`SPARE_KEPT`] below 85 % ([`crate::host::keep_freed`]), else [`SPARE`].
/// Asked once a second.
pub(crate) fn room(memory: Option<[u64; 4]>) {
    // The blocks of small upload and shared buffers: fewer kept on a small
    // host and under commit pressure (`small::kept`).
    // From ProjectLeonida/mandy 0a2c75d84
    small::room(
        now(),
        small::kept(
            crate::commit::pressed() || crate::residency::critical_commit(),
            crate::commit::low() || (crate::residency::pressured() && crate::residency::trims()),
            crate::residency::small_host_ram(),
        ),
    );
    // Under the commit lines (`crate::commit`, From ReTerryDavis/ReVIctory
    // 3a4aeb18e): the card's memory counts against the PC's commit as well,
    // so empty blocks go whatever room the card has: two of textures and one
    // of staging buffers stay under the low line, none under the floor.
    if crate::commit::low() {
        let pressed = crate::commit::pressed();
        let limit = if pressed { 0 } else { SPARE };
        SPARES.store(limit, Ordering::Relaxed);
        let tick = now();
        if let Ok(mut pool) = TEXTURES.try_lock() {
            pool.reclaim(tick, limit, true);
            unlock(pool);
        }
        if let Ok(mut pool) = STAGING.try_lock() {
            pool.finished = crate::host::submissions().1;
            pool.reclaim(tick, usize::from(!pressed), true);
            unlock(pool);
        }
        return;
    }
    if !crate::residency::on() {
        SPARES.store(spares(memory, crate::host::keep_freed()), Ordering::Relaxed);
        return;
    }
    // (`VICTORY_RESIDENCY=1`, codec-d/cool_fox c64fc9b4/e94d277a: fewer
    // spares while the system is short of memory, and idle blocks let go now,
    // not at the pool's next allocation.)
    let pressure = crate::residency::pressured() && crate::residency::trims();
    let limit = spares(memory, crate::host::keep_freed() && !pressure);
    SPARES.store(limit, Ordering::Relaxed);
    let tick = now();
    if let Ok(mut pool) = TEXTURES.try_lock() {
        pool.reclaim(tick, limit, true);
        unlock(pool);
    }
    if let Ok(mut pool) = STAGING.try_lock() {
        pool.finished = crate::host::submissions().1;
        let staging_limit = if crate::residency::critical_commit() {
            0
        } else if pressure {
            1
        } else {
            limit
        };
        pool.reclaim(tick, staging_limit, true);
        unlock(pool);
    }
    if stats_on() {
        static ASKED: AtomicU64 = AtomicU64::new(0);
        if ASKED.fetch_add(1, Ordering::Relaxed).is_multiple_of(5) {
            stats();
        }
    }
}

pub(crate) mod small;

/// [`SPARE_KEPT`], or `VICTORY_SPARE_BLOCKS` (from [`SPARE`] to it): the
/// empty blocks of textures kept while the card has room. They are the
/// card's memory, which the system counts against the PC's commit: 64 of
/// them are 4 GiB. From trustno1-coder/VIctory-NVIDIA 409d3a7c24.
fn spare_kept() -> usize {
    static KEPT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *KEPT.get_or_init(|| {
        std::env::var("VICTORY_SPARE_BLOCKS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(SPARE_KEPT, |n| n.clamp(SPARE, SPARE_KEPT))
    })
}

/// How many empty blocks of textures are kept now, for the log.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn spares_now() -> usize {
    SPARES.load(Ordering::Relaxed)
}

fn spares(memory: Option<[u64; 4]>, keep: bool) -> usize {
    match memory {
        Some([budget, used, ..]) if keep && u128::from(used) * 100 < u128::from(budget) * 85 => spare_kept(),
        _ => SPARE,
    }
}

/// Milliseconds until a piece given back is used again. (It was three
/// frames, a tenth of a second while the title shows a loading screen at 30
/// a second, with up to 18 submissions in the air.)
const REST: u64 = 2500;

/// The same for a staging piece, which waits too for the submissions begun
/// when it came back ([`Pool::give_after`]): those end what reads it, and
/// it is used again a third of a second later, not 2.5 seconds. (With the
/// 2.5 s every staging piece of a world load stayed out of use that long,
/// and the pool grew by blocks of PC memory meanwhile: on a 16 GB PC those
/// filled the 7.9 GB Windows lets the card share and every upload failed.)
const STAGING_REST: u64 = 300;

/// Whether staging blocks are asked for in the card's memory that the CPU
/// maps (`D3D12_HEAP_TYPE_GPU_UPLOAD`, resizable BAR) before the PC's
/// (`VICTORY_STAGING_BAR`; on where the card has such memory, `0`: off).
///
/// The PC's memory the card reads (upload heaps) counts against the share
/// of RAM Windows lets the card have, half of it: 7.9 GB on a 16 GB PC,
/// filled by staging and the rest while the card (RX 9070 XT, 16 GB) had 3-4
/// GB free, and ~50,000 textures waited for staging that every allocation
/// refused (`E_OUTOFMEMORY`). The CPU only writes a staging buffer (zeros,
/// detiled levels, a stored texture's levels), never reads it, which is
/// what such memory is good at; the card's copy out of it crosses no bus.
pub(crate) fn staging_bar(host: &crate::host::Host) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_STAGING_BAR").is_none_or(|v| v != "0")) && host.mapped_card_memory()
}

/// No staging buffer is asked for in the card's memory before this time
/// (ms) after it refused one: the PC's is then asked for at once, not after a
/// refusal (and a warning) each time.
static BAR_REFUSED_UNTIL: AtomicU64 = AtomicU64::new(0);

/// A mapped buffer of `size` bytes for staging: in the card's memory first
/// ([`staging_bar`]), else in the PC's; and whether it lies in the card's.
/// Also for staging buffers of their own (`crate::texture`).
pub(crate) fn staging_memory(host: &crate::host::Host, size: u64) -> Option<(ID3D12Resource, *mut u8, bool)> {
    if staging_bar(host) && now() >= BAR_REFUSED_UNTIL.load(Ordering::Relaxed) {
        if let Some((buffer, data)) = host.mapped_card_buffer(size, false) {
            return Some((buffer, data, true));
        }
        BAR_REFUSED_UNTIL.store(now().saturating_add(5000), Ordering::Relaxed);
    }
    let (buffer, data) = host.upload_buffer(size)?;
    Some((buffer, data, false))
}

/// The most bytes of staging blocks (`VICTORY_STAGING_MB`, 512; 256 on a PC
/// with little RAM, `crate::residency::limited_host_ram`). They are the PC's
/// memory the card shares, or (with [`staging_bar`]) the card's own: run
/// crash-1 held 5.2 GB of them. With all of them in use a texture waits for
/// a piece to come back ([`Staging::Full`]) rather than taking a buffer of
/// its own, which only moves the same bytes out of the pool.
///
/// The 256 of a PC with little RAM are for blocks in the PC's memory. Where
/// they lie in the card's ([`staging_bar`]) they take none of it, and 256
/// was what ended the texture passes through the opening cutscene: a piece
/// comes back only when the list that used it has run, and at ten frames a
/// second that is 256 MiB out at any moment. Run bf11 (256): of the frame's
/// own passes that did not get through all that was due, 686 were ended by
/// staging, 204 by their bytes; of those ahead of the title's bakes, 354 of
/// 364; a texture was shown 1.3 to 1.6 s after its view was written (mean;
/// 90 % under 8 s), and until then its slot shows the empty copy: a face,
/// clothes or posters black, or baked black (runs bf16, bf8, ed4, ed5, ed7;
/// one run of three clean with nothing else running). With 64 the whole
/// scene is black for all of it (bf17, mean 15 s); with 512, 84 to 97 passes
/// ended by staging, 0.9 to 1.0 s, 90 % under 4 s, and the characters were
/// right from their first frame in three runs of three (bf12, bf13, bf15);
/// with 1024, 0.6 s (bf18). Frame rate of the window scene the same (23.6
/// to 24.8 a second either way), the card's memory 0.3 to 0.6 GB more, the
/// PC's the same. So there too it is 512 (`VICTORY_STAGING_CARD=0`: 256, as
/// before; a block the card refuses is still taken from the PC's memory).
fn staging_cap() -> u64 {
    static CAP: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    if let Some(cap) = CAP.get() {
        return *cap;
    }
    let asked = std::env::var("VICTORY_STAGING_MB").ok().and_then(|v| v.trim().parse::<u64>().ok());
    let limited = crate::residency::limited_host_ram();
    // (Before the device is there nothing is cached: where the blocks lie is
    // not known yet.)
    let Some(host) = crate::host::host_if_made() else {
        return asked.unwrap_or(if limited { 256 } else { 512 }) << 20;
    };
    *CAP.get_or_init(|| {
        let in_card = staging_bar(host) && std::env::var_os("VICTORY_STAGING_CARD").is_none_or(|v| v != "0");
        let cap = asked.unwrap_or(if limited && !in_card { 256 } else { 512 });
        tracing::info!(
            mb = cap,
            little_ram = limited,
            blocks_in_card_memory = in_card,
            "the most staging blocks for textures (VICTORY_STAGING_MB; VICTORY_STAGING_CARD=0: 256 MiB on a PC with little RAM even with the blocks in the card's memory)"
        );
        cap << 20
    })
}

/// [`staging_cap`] in blocks, one at least.
fn staging_cap_blocks() -> usize {
    (staging_cap() / BLOCK).max(1) as usize
}

/// When (ms) a staging piece was last refused for want of a block under
/// [`staging_cap`] (0: never).
static STAGING_FULL_AT: AtomicU64 = AtomicU64::new(0);

/// Whether a staging piece was refused under [`staging_cap`] in the last
/// second: idle staging buffers are let go sooner then
/// (`crate::texture::let_go_idle`).
pub(crate) fn staging_full_lately() -> bool {
    let at = STAGING_FULL_AT.load(Ordering::Relaxed);
    at != 0 && now() < at.saturating_add(1000)
}

fn now() -> u64 {
    crate::host::now_ms()
}

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_POOL").is_none_or(|v| v != "0"))
}

/// How many blocks of textures are made ahead, so that one has been there
/// for a while when its first piece is taken (`VICTORY_RIPE_BLOCKS`, 12;
/// 0: none, and new blocks are used at once, as before).
///
/// A page fault of lists already on the card, in a texture made the same
/// tenth of a second as the first piece of a block made for it, lost the
/// device in runs n08 and n11 (2026-11-25): the title gives a slot that
/// those lists read by index a new texture. Why the card does not have the
/// new block's addresses yet is not known (n11 waited for `MakeResident`;
/// `indirect::tests::new_blocks_under_readers` never loses it). A block that
/// every submission begun before its making has left behind ([`Ripe`]) has
/// no such lists: pieces are cut from those first.
fn ahead() -> usize {
    static AHEAD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *AHEAD.get_or_init(|| std::env::var("VICTORY_RIPE_BLOCKS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(12))
}

/// Submissions begun and finished ([`crate::host::submissions`]), and how
/// many blocks to make ahead (0: every block is ripe at once).
#[derive(Clone, Copy)]
struct Ripe {
    started: u64,
    finished: u64,
    ahead: usize,
    /// Only a block that holds textures already gives a piece, and none is
    /// made ([`in_gaps`]).
    gaps_only: bool,
}

impl Ripe {
    const ALL: Ripe = Ripe { started: 0, finished: 0, ahead: 0, gaps_only: false };

    fn now() -> Ripe {
        let (started, finished) = crate::host::submissions();
        // Not more than are kept ([`room`]): they would go and be made again.
        Ripe { started, finished, ahead: ahead().min(SPARES.load(Ordering::Relaxed)), gaps_only: false }
    }

    fn is<B>(self, block: &Block<B>) -> bool {
        (self.ahead == 0 || block.made <= self.finished) && self.may_cut(block)
    }

    /// Whether a piece may be cut from `block` at all: not from an empty one
    /// with [`Ripe::gaps_only`] (from edsuuu/VI-BR-PORT c174c244b).
    fn may_cut<B>(self, block: &Block<B>) -> bool {
        !(self.gaps_only && block.free.whole(block.size))
    }
}

thread_local! {
    /// The texture being made on this thread may only take a free piece of
    /// a block that holds textures already ([`in_gaps`]).
    static GAPS_ONLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Within [`in_gaps`]: the texture was turned down for want of such a
    /// piece.
    static TURNED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the texture pass makes a host copy the room line refuses when it
/// fits a free piece of a texture block that holds textures already
/// (`VICTORY_ROOM_IN_BLOCKS=1`; off by default: refused, as before).
///
/// The room line goes by the card's whole use against the system's budget,
/// and the blocks count in that use whether textures fill them or not
/// (upstream: the line said no while the blocks had 570 to 1,170 MB free).
/// A gap in a block that holds textures is memory the card has given us
/// already. An empty block is not used (it is what goes back to the card),
/// nor is a new block made, nor a texture with memory of its own or a
/// reserved one: such a texture stays refused. From edsuuu/VI-BR-PORT
/// c174c244b (its pool gate and waits have no counterpart here: a texture
/// turned down is told by [`in_gaps`] and not marked refused).
pub(crate) fn room_in_blocks() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_ROOM_IN_BLOCKS"))
}

/// Runs `make`, which may make a host texture: only in a free piece of a
/// block that holds textures already ([`room_in_blocks`]), never a block or
/// memory of its own. Returns what `make` returned and whether the texture
/// was turned down for want of such a piece.
pub(crate) fn in_gaps<T>(make: impl FnOnce() -> T) -> (T, bool) {
    let was = (GAPS_ONLY.replace(true), TURNED.replace(false));
    let made = make();
    let turned = TURNED.get();
    GAPS_ONLY.set(was.0);
    TURNED.set(was.1);
    (made, turned)
}

/// Whether the texture this thread makes may only take a gap of a block
/// ([`in_gaps`]).
pub(crate) fn gaps_only() -> bool {
    GAPS_ONLY.get()
}

/// Within [`in_gaps`]: true, and the texture this thread makes counts as
/// turned down, for a way of making it that is not a piece of a block
/// (memory of its own, a reserved texture). False outside it.
pub(crate) fn outside_gaps() -> bool {
    let only = GAPS_ONLY.get();
    if only {
        TURNED.set(true);
    }
    only
}

/// Within [`in_gaps`]: whether the texture this thread makes was turned
/// down (it is then not marked refused). False outside it.
pub(crate) fn turned_down() -> bool {
    GAPS_ONLY.get() && TURNED.get()
}

/// Pieces cut from blocks that were not ripe, for want of a ripe one.
static UNRIPE: AtomicU64 = AtomicU64::new(0);

/// The free ranges of a block: start and length, never two that touch.
struct Ranges(BTreeMap<u64, u64>);

/// Whether a piece takes the tightest free range of a block rather than the
/// lowest ([`Ranges::place`]; `VICTORY_POOL_TIGHTEST=1`, off by default).
fn tightest() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_POOL_TIGHTEST"))
}

impl Ranges {
    fn new(size: u64) -> Ranges {
        Ranges(BTreeMap::from([(0, size)]))
    }

    /// The lowest place for `len` bytes at a multiple of `align` (with
    /// [`tightest`], the tightest).
    fn take(&mut self, len: u64, align: u64) -> Option<u64> {
        self.take_as(len, align, tightest())
    }

    /// The place for `len` bytes at a multiple of `align`: the free range's
    /// start and length, and the place. The lowest; with `tightest`, the free
    /// range with the least left over after the alignment, the lowest such on
    /// a tie, an exact fit ending the look. First-fit takes the lowest place
    /// always, so small pieces are cut from a block's big ranges while its
    /// small holes stay: the holes never join into a whole block for
    /// [`Pool::reclaim`] to give back (foxhound saw 1.1 to 1.9 GB free in
    /// blocks while new textures went to the PC's memory, 2026-11-28).
    // From readmet3xt-lab/foxhound b90bb90c8 (foxhound PR #54, hatefulpineapple)
    fn place(&self, len: u64, align: u64, tightest: bool) -> Option<(u64, u64, u64)> {
        if !tightest {
            return self.0.iter().find_map(|(&start, &size)| {
                let at = start.next_multiple_of(align);
                (at + len <= start + size).then_some((start, size, at))
            });
        }
        let mut best: Option<(u64, u64, u64, u64)> = None;
        for (&start, &size) in &self.0 {
            let at = start.next_multiple_of(align);
            if at + len > start + size {
                continue;
            }
            let leftover = start + size - at - len;
            if leftover == 0 {
                return Some((start, size, at));
            }
            // Ascending starts: a strict less keeps the lowest on a tie.
            if best.is_none_or(|(left, ..)| leftover < left) {
                best = Some((leftover, start, size, at));
            }
        }
        best.map(|(_, start, size, at)| (start, size, at))
    }

    /// [`Ranges::take`] with the tightest place or the lowest.
    fn take_as(&mut self, len: u64, align: u64, tightest: bool) -> Option<u64> {
        let (start, size, at) = self.place(len, align, tightest)?;
        self.0.remove(&start);
        if at > start {
            self.0.insert(start, at - start);
        }
        if at + len < start + size {
            self.0.insert(at + len, start + size - at - len);
        }
        Some(at)
    }

    fn give(&mut self, mut start: u64, mut len: u64) {
        if let Some((&before, &size)) = self.0.range(..start).next_back()
            && before + size == start
        {
            self.0.remove(&before);
            (start, len) = (before, len + size);
        }
        if let Some(size) = self.0.remove(&(start + len)) {
            len += size;
        }
        self.0.insert(start, len);
    }

    fn whole(&self, size: u64) -> bool {
        self.0.get(&0) == Some(&size)
    }
}

/// A part of a block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Piece {
    block: usize,
    start: u64,
    len: u64,
}

/// Whether a piece is cut from the fullest block that has room for it
/// (`VICTORY_POOL_FULLEST=0`: from the first one, as before). Cut from the
/// first one, new textures filled the holes old ones left in every block,
/// so that a block was seldom empty and let go back to the card (their run
/// pa1: 1.1 GB of 4.7 GB of blocks free with the card 10 % past its
/// budget). Cut from the fullest, the sparse ones empty as their textures
/// go and are let go.
// From cxchhh/victory-gta6 861a63eac (after upstream 5b6d24c76's pool part)
fn fullest_first() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::toggled!("VICTORY_POOL_FULLEST"))
}

struct Block<B> {
    memory: B,
    /// Its bytes ([`Pool::block_bytes`] when it was made).
    size: u64,
    free: Ranges,
    /// The end of the highest piece ever taken: above it the memory is as
    /// it was made (zeros).
    used_to: u64,
    /// The newest submission begun when it was made ([`Ripe`]).
    made: u64,
    /// When that was (ms).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    since: u64,
    /// Bytes of its pieces taken and not free again (resting ones count).
    held: u64,
}

struct Pool<B> {
    /// `None`: a block let go, its place to be used again.
    blocks: Vec<Option<Block<B>>>,
    /// Pieces given back, when each may be used again, and the submission
    /// that must have finished first (0: none).
    resting: VecDeque<(u64, u64, Piece)>,
    /// Bytes of the pieces resting: free in the blocks, but not to be taken
    /// until each has rested ([`REST`]).
    resting_bytes: u64,
    /// The empty blocks it was last told to keep, and the most it keeps.
    spare: usize,
    most: usize,
    /// No new block is asked for before this time after one was refused
    /// ([`Pool::grow`]).
    retry_growth_at: u64,
    /// The most blocks there are ([`staging_cap`]), and whether one was not
    /// made for that since [`Pool::full`] was last asked.
    cap: usize,
    was_full: bool,
    /// The newest submission finished ([`crate::host::submissions`]), set by
    /// the pool's users before they take or reclaim: pieces given back
    /// with [`Pool::give_after`] wait for it.
    finished: u64,
    /// Whether its blocks are [`texture_block_bytes`] (the texture pool)
    /// rather than [`BLOCK`].
    sized: bool,
    /// Blocks being made with the lock not held ([`take_unlocked`]). From
    /// ProjectLeonida/mandy c78140d11.
    growing: usize,
    /// Blocks [`Pool::reclaim`] let go of, dropped by the caller once the
    /// pool's lock is released ([`unlock`]): letting a block's memory go
    /// (a heap or an upload buffer: driver and host work) stood every other
    /// texture and staging piece at the lock. The same blocks go, in the
    /// same order, a moment later. From ReTerryDavis/ReVIctory b172f03
    /// (SovietBearz0r, from its amd-dev-prologue 80f9c04).
    retired: Vec<Block<B>>,
}

/// What [`Pool::take_or_need`] found. From ProjectLeonida/mandy c78140d11.
enum Taken<B> {
    /// A piece, its block's memory, whether that part was used before, and
    /// whether a block should be made ahead now.
    Piece(Piece, B, bool, bool),
    /// No block has room: one is to be made first.
    NeedBlock,
    /// Not pooled (no bytes, too many, or only a gap would do).
    Refused,
}

impl<B: Clone> Pool<B> {
    const fn new(most: usize) -> Pool<B> {
        Pool {
            blocks: Vec::new(),
            resting: VecDeque::new(),
            resting_bytes: 0,
            spare: 0,
            most,
            retry_growth_at: 0,
            cap: usize::MAX,
            was_full: false,
            finished: 0,
            sized: false,
            growing: 0,
            retired: Vec::new(),
        }
    }

    /// The texture pool: blocks of [`texture_block_bytes`].
    const fn textures(most: usize) -> Pool<B> {
        let mut pool = Pool::new(most);
        pool.sized = true;
        pool
    }

    /// Bytes of a block it makes.
    fn block_bytes(&self) -> u64 {
        if self.sized { texture_block_bytes() } else { BLOCK }
    }

    /// Whether a block was not made for [`Pool::cap`] since this was last
    /// asked.
    fn full(&mut self) -> bool {
        std::mem::take(&mut self.was_full)
    }

    /// A piece of `len` bytes and the memory it lies in, and whether that
    /// part was ever used before; `make` makes a block when none has room.
    fn take(&mut self, len: u64, align: u64, now: u64, make: impl FnMut() -> Option<B>) -> Option<(Piece, B, bool)> {
        self.take_ripe(len, align, now, Ripe::ALL, make)
    }

    /// The same from a block that is ripe, if one has room; `make` makes one
    /// ahead too, when few are empty.
    fn take_ripe(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        ripe: Ripe,
        mut make: impl FnMut() -> Option<B>,
    ) -> Option<(Piece, B, bool)> {
        let mut grown = false;
        loop {
            match self.take_or_need(len, align, now, ripe) {
                Taken::Piece(piece, memory, again, ahead) => {
                    if ahead && let Some(memory) = self.grow(now, &mut make) {
                        self.add(memory, ripe.started);
                    }
                    return Some((piece, memory, again));
                }
                // (A new block has room for any piece: once.)
                Taken::NeedBlock if !grown => {
                    let memory = self.grow(now, &mut make)?;
                    self.add(memory, ripe.started);
                    grown = true;
                }
                Taken::NeedBlock | Taken::Refused => return None,
            }
        }
    }

    /// [`Pool::take_ripe`] without making anything: a piece (and whether a
    /// block should be made ahead now), or that a block is needed first, so
    /// that the caller can make it with no lock held ([`take_unlocked`]).
    /// From ProjectLeonida/mandy c78140d11.
    fn take_or_need(&mut self, len: u64, align: u64, now: u64, ripe: Ripe) -> Taken<B> {
        // With blocks made ahead, what would be an allocation of its own (and
        // new when the card first reads it) lies in one of those too.
        let size = self.block_bytes();
        if len == 0 || len > if ripe.ahead > 0 && !ripe.gaps_only { size } else { size / 2 } {
            return Taken::Refused;
        }
        self.rested(now);
        let mut found = None;
        // The fullest block with room first ([`fullest_first`]), else the
        // first one with room.
        let mut order: Vec<usize> = (0..self.blocks.len()).collect();
        if fullest_first() {
            order.sort_by_key(|&i| std::cmp::Reverse(self.blocks[i].as_ref().map_or(0, |b| b.held)));
        }
        for i in order {
            if let Some(block) = self.blocks[i].as_mut()
                && ripe.is(block)
                && let Some(start) = block.free.take(len, align)
            {
                found = Some((i, start));
                break;
            }
        }
        if found.is_none() && ripe.ahead > 0 {
            // The one that has been there the longest.
            let mut unripe: Vec<(u64, usize)> = self
                .blocks
                .iter()
                .enumerate()
                .filter_map(|(i, b)| Some((b.as_ref().filter(|b| ripe.may_cut(b))?.made, i)))
                .collect();
            unripe.sort_unstable();
            found = unripe.into_iter().find_map(|(_, i)| Some((i, self.blocks[i].as_mut()?.free.take(len, align)?)));
        }
        let Some((i, start)) = found else {
            // Only a gap of a block there is: none is made for it.
            return if ripe.gaps_only { Taken::Refused } else { Taken::NeedBlock };
        };
        let mut ahead = false;
        if ripe.ahead > 0 && !ripe.gaps_only {
            if !self.blocks[i].as_ref().is_some_and(|b| ripe.is(b)) {
                let n = UNRIPE.fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_power_of_two() {
                    tracing::info!("textures cut from blocks made while lists ran that still run: {n}");
                }
            }
            // (Blocks being made count as made ahead.)
            let empty = self.blocks.iter().flatten().filter(|b| b.free.whole(b.size)).count();
            ahead = empty + self.growing < ripe.ahead;
        }
        let Some(block) = self.blocks[i].as_mut() else { return Taken::Refused };
        let again = start < block.used_to;
        block.used_to = block.used_to.max(start + len);
        block.held += len;
        Taken::Piece(Piece { block: i, start, len }, block.memory.clone(), again, ahead)
    }

    /// A new block from `make`, unless one was refused less than 500 ms ago
    /// (codec-d/cool_fox 08e4574d: a refused 64 MiB block is not asked for
    /// again for each small texture; the blocks there are still used), or
    /// there are [`Pool::cap`] blocks. That is no refusal: a piece may come
    /// back the next moment, and the next ask is not put off.
    fn grow(&mut self, now: u64, make: &mut impl FnMut() -> Option<B>) -> Option<B> {
        if !self.may_grow(now) {
            return None;
        }
        let block = make();
        if block.is_none() {
            self.growth_failed(now);
        }
        block
    }

    /// Whether a block may be asked for now ([`Pool::grow`]): fewer than
    /// [`Pool::cap`] made and being made (else said by [`Pool::full`]), and
    /// none refused less than 500 ms ago.
    fn may_grow(&mut self, now: u64) -> bool {
        if self.blocks() + self.growing >= self.cap {
            self.was_full = true;
            return false;
        }
        now >= self.retry_growth_at
    }

    /// A block could not be made: none asked for again for half a second
    /// from `now` (a later failure never shortens that). From
    /// ProjectLeonida/mandy c78140d11.
    fn growth_failed(&mut self, now: u64) {
        self.retry_growth_at = self.retry_growth_at.max(now.saturating_add(500));
    }

    fn add(&mut self, memory: B, made: u64) -> usize {
        let i = match self.blocks.iter().position(Option::is_none) {
            Some(i) => i,
            None => {
                self.blocks.push(None);
                self.blocks.len() - 1
            }
        };
        let size = self.block_bytes();
        self.blocks[i] = Some(Block { memory, size, free: Ranges::new(size), used_to: 0, made, since: crate::host::now_ms(), held: 0 });
        i
    }

    fn give(&mut self, piece: Piece, now: u64) {
        self.resting_bytes += piece.len;
        self.resting.push_back((now + REST, 0, piece));
    }

    /// Gives `piece` back to be used again from `ready` (ms) on (a pool of
    /// pieces that waited for their submissions elsewhere, [`small`]: at
    /// once).
    // From ProjectLeonida/mandy 0a2c75d84
    fn give_at(&mut self, piece: Piece, ready: u64) {
        self.resting_bytes += piece.len;
        self.resting.push_back((ready, 0, piece));
    }

    /// [`Pool::give`] for a piece used again once submission `after` has
    /// finished ([`Pool::finished`]) and [`STAGING_REST`] has gone by.
    fn give_after(&mut self, piece: Piece, now: u64, after: u64) {
        self.resting_bytes += piece.len;
        self.resting.push_back((now + STAGING_REST, after, piece));
    }

    /// Makes the pieces that rested long enough free, and lets go of empty
    /// blocks past [`SPARE`].
    fn rested(&mut self, now: u64) {
        self.reclaim(now, SPARES.load(Ordering::Relaxed), false);
    }

    /// [`Pool::rested`] with at most `limit` empty blocks kept; `sweep`: the
    /// empty blocks are looked at even if no piece came back.
    fn reclaim(&mut self, now: u64, limit: usize, sweep: bool) {
        let mut any = false;
        // (In the order given back: the times and the submissions waited
        // for only grow, but for threads that overtake each other, whose
        // pieces come back a little later than they could.)
        while let Some(&(ready, after, piece)) = self.resting.front()
            && ready <= now
            && after <= self.finished
        {
            self.resting.pop_front();
            self.resting_bytes -= piece.len;
            if let Some(block) = self.blocks[piece.block].as_mut() {
                block.free.give(piece.start, piece.len);
                block.held = block.held.saturating_sub(piece.len);
                any |= block.free.whole(block.size);
            }
        }
        // (Without a piece given back too, once there is less room.)
        let most = limit.min(self.most);
        if sweep || any || most < self.spare {
            self.spare = most;
            let mut spare = 0;
            for block in &mut self.blocks {
                if block.as_ref().is_some_and(|b| b.free.whole(b.size)) {
                    spare += 1;
                    if spare > most
                        && let Some(block) = block.take()
                    {
                        // (Dropped after the lock: [`unlock`].)
                        self.retired.push(block);
                    }
                }
            }
        }
    }

    fn blocks(&self) -> usize {
        self.blocks.iter().flatten().count()
    }

    /// What the blocks hold now, for [`stats`].
    fn census(&self) -> Census {
        let mut c = Census::default();
        for block in self.blocks.iter().flatten() {
            c.blocks += 1;
            c.blocks_bytes += block.size;
            c.empty += u64::from(block.free.whole(block.size));
            let mut free = 0;
            for &len in block.free.0.values() {
                free += len;
                c.ranges += 1;
                c.largest = c.largest.max(len);
                if len >= 1 << 20 {
                    c.wide += len;
                }
            }
            c.free += free;
            // (Pieces that rest count as taken: they are not free yet.)
            c.full[((block.size - free) * 4 / block.size).min(3) as usize] += 1;
        }
        c.resting = self.resting.iter().map(|(_, _, piece)| piece.len).sum();
        c
    }
}

/// A pool's blocks at one moment: how many there are and how many of them
/// are empty; the bytes free in them now, in how many ranges, the largest of
/// those, and the bytes in ranges of 1 MiB and more; the bytes of pieces
/// given back that rest; and the blocks by how full they are, in quarters.
#[derive(Default)]
struct Census {
    blocks: u64,
    /// Their bytes.
    blocks_bytes: u64,
    empty: u64,
    free: u64,
    ranges: u64,
    largest: u64,
    wide: u64,
    resting: u64,
    full: [u64; 4],
}

/// A mapped upload buffer's memory, and whether it lies in the card's
/// memory ([`staging_bar`]).
#[derive(Clone)]
struct Upload(ID3D12Resource, *mut u8, bool);
// SAFETY: the mapping is written by the owners of its pieces, each its own.
unsafe impl Send for Upload {}

static TEXTURES: Mutex<Pool<ID3D12Heap>> = Mutex::new(Pool::textures(SPARE_KEPT));
static STAGING: Mutex<Pool<Upload>> = Mutex::new(Pool::new(STAGING_KEPT));
/// A block of each pool made ([`take_unlocked`]).
static TEXTURES_GROWN: Condvar = Condvar::new();
static STAGING_GROWN: Condvar = Condvar::new();

fn lock<T>(m: &'static Mutex<T>) -> std::sync::MutexGuard<'static, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Lets go of a pool's lock, then of the blocks it let go of while it was
/// held ([`Pool::retired`]). From ReTerryDavis/ReVIctory b172f03
/// (SovietBearz0r).
fn unlock<B>(mut pool: MutexGuard<'_, Pool<B>>) {
    let retired = std::mem::take(&mut pool.retired);
    drop(pool);
    if !retired.is_empty() {
        RETIRED_AFTER.fetch_add(retired.len() as u64, Ordering::Relaxed);
    }
    drop(retired);
}

/// Blocks let go of after their pool's lock ([`unlock`]) since the start.
static RETIRED_AFTER: AtomicU64 = AtomicU64::new(0);

/// See [`RETIRED_AFTER`].
pub(crate) fn retired_after() -> u64 {
    RETIRED_AFTER.load(Ordering::Relaxed)
}

/// Whether a new block of textures or of staging buffers is made with its
/// pool's lock released (`VICTORY_POOL_GROW_UNLOCKED=1`; off by default:
/// under it, as before). Making one is `CreateHeap` or a 64 MiB upload
/// buffer, `MakeResident` and the wait for its mapping: up to 270 ms in the
/// world on an RTX 3080, 961 ms with the card over its budget (mandy's
/// runs). With blocks made ahead ([`ahead`]) one is made each time one is
/// begun; under the lock every texture let go, the sweep's [`room`] and
/// [`texture_room`], and every other texture or staging piece, even one with
/// room in a block, waited for it. From ProjectLeonida/mandy c78140d11 (its
/// `LEONIDA_POOL_GROW_UNLOCKED`, on there).
fn grow_unlocked() -> bool {
    crate::switch::on("VICTORY_POOL_GROW_UNLOCKED")
}

/// [`Pool::take_ripe`] on `pool`, whose lock `guard` holds, its blocks made
/// while the lock is not held ([`grow_unlocked`]). One block at a time is
/// made for want of room: a thread that needs one while another makes it
/// waits for that one (`grown`), and the maker takes the first piece of its
/// block before the others are woken. Gives the lock back, held. From
/// ProjectLeonida/mandy c78140d11.
fn take_unlocked<B: Clone + 'static>(
    pool: &'static Mutex<Pool<B>>,
    mut guard: MutexGuard<'static, Pool<B>>,
    grown: &'static Condvar,
    (len, align, ripe): (u64, u64, Ripe),
    mut make: impl FnMut() -> Option<B>,
) -> (Option<(Piece, B, bool)>, MutexGuard<'static, Pool<B>>) {
    let mut made_one = false;
    loop {
        match guard.take_or_need(len, align, now(), ripe) {
            Taken::Piece(piece, memory, again, ahead) => {
                if ahead && guard.may_grow(now()) {
                    guard.growing += 1;
                    drop(guard);
                    guard = grow_outside(pool, grown, &mut make).0;
                }
                return (Some((piece, memory, again)), guard);
            }
            Taken::NeedBlock if guard.growing > 0 => {
                guard = grown.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
            Taken::NeedBlock => {
                // (A new block has room for any piece: once.)
                if made_one || !guard.may_grow(now()) {
                    return (None, guard);
                }
                guard.growing += 1;
                drop(guard);
                let (back, made) = grow_outside(pool, grown, &mut make);
                // Still held since the block went in: its maker takes the
                // first piece of it.
                guard = back;
                if !made {
                    return (None, guard);
                }
                made_one = true;
            }
            Taken::Refused => return (None, guard),
        }
    }
}

/// Makes a block of `pool` with its lock not held, the maker counted in
/// [`Pool::growing`] by the caller, and adds it. Gives back the lock, held
/// since then, and whether a block was made. From ProjectLeonida/mandy
/// c78140d11.
fn grow_outside<B: Clone + 'static>(
    pool: &'static Mutex<Pool<B>>,
    grown: &'static Condvar,
    make: &mut impl FnMut() -> Option<B>,
) -> (MutexGuard<'static, Pool<B>>, bool) {
    /// If making panics: takes the maker off [`Pool::growing`] and wakes
    /// those waiting for a block.
    struct Unwound<B: 'static>(&'static Mutex<Pool<B>>, &'static Condvar);
    impl<B: 'static> Drop for Unwound<B> {
        fn drop(&mut self) {
            lock(self.0).growing -= 1;
            self.1.notify_all();
        }
    }
    let unwound = Unwound(pool, grown);
    let memory = make();
    // Submissions begun while it was made count as begun before it ([`Ripe`]).
    let begun = crate::host::submissions().0;
    let mut guard = lock(pool);
    std::mem::forget(unwound);
    guard.growing -= 1;
    let made = match memory {
        Some(memory) => {
            guard.add(memory, begun);
            true
        }
        None => {
            guard.growth_failed(now());
            false
        }
    };
    // (They take the lock once the caller lets it go.)
    grown.notify_all();
    (guard, made)
}

/// A piece of a block of textures ([`take_unlocked`] with
/// `VICTORY_POOL_GROW_UNLOCKED=1`, else under the lock), `make` making a
/// block.
fn take_texture(len: u64, align: u64, ripe: Ripe, make: impl FnMut() -> Option<ID3D12Heap>) -> Option<(Piece, ID3D12Heap, bool)> {
    let mut pool = lock(&TEXTURES);
    let (taken, pool) = if grow_unlocked() {
        take_unlocked(&TEXTURES, pool, &TEXTURES_GROWN, (len, align, ripe), make)
    } else {
        let taken = pool.take_ripe(len, align, now(), ripe, make);
        (taken, pool)
    };
    unlock(pool);
    taken
}

/// Bytes of the pieces textures hold now.
static HELD: AtomicU64 = AtomicU64::new(0);

/// Bytes of the texture blocks no texture holds: the card's memory in use
/// by us that new textures take first. Pieces resting are not counted
/// (`VICTORY_RESTING_NOT_ROOM`, on unless `0`): they are free only once each
/// has rested ([`REST`]), and crediting them as room let textures fill the
/// card past its budget while the holes they left could not be taken yet.
// From readmet3xt-lab/foxhound b90bb90c8 (foxhound PR #54, hatefulpineapple)
pub(crate) fn texture_room() -> u64 {
    let pool = lock(&TEXTURES);
    let resting = if crate::toggled!("VICTORY_RESTING_NOT_ROOM") { pool.resting_bytes } else { 0 };
    (pool.blocks() as u64 * pool.block_bytes()).saturating_sub(HELD.load(Ordering::Relaxed)).saturating_sub(resting)
}

/// For the memory line: blocks of textures and of staging buffers, in MiB
/// (those of staging in the card's memory as well: [`staging_card_bytes`]).
/// (Also read by the panel, `VICTORY_PANEL=1`, in every build.)
pub(crate) fn memory() -> [u64; 2] {
    [lock(&TEXTURES).blocks() as u64 * (texture_block_bytes() >> 20), lock(&STAGING).blocks() as u64 * (BLOCK >> 20)]
}

/// For the card census line (`resource::card_census`): bytes of texture
/// blocks, of the pieces textures hold in them, of staging blocks, and of
/// the staging blocks in the card's memory.
pub(crate) fn card_census() -> [u64; 4] {
    let staging = lock(&STAGING);
    let staging_all = staging.blocks() as u64 * BLOCK;
    let staging_card = staging.blocks.iter().flatten().filter(|b| b.memory.2).count() as u64 * BLOCK;
    drop(staging);
    [lock(&TEXTURES).blocks() as u64 * texture_block_bytes(), HELD.load(Ordering::Relaxed), staging_all, staging_card]
}

/// Bytes of the staging blocks in the card's memory ([`staging_bar`]): the
/// card's memory in use by us that is no texture's, and that new textures
/// do not take ([`texture_room`] counts none of it). At most
/// [`staging_cap`].
pub(crate) fn staging_card_bytes() -> u64 {
    lock(&STAGING).blocks.iter().flatten().filter(|b| b.memory.2).count() as u64 * BLOCK
}

/// Whether the texture blocks are counted in the log every five seconds
/// (`VICTORY_POOL_STATS=1`; off by default): how full the blocks are, how
/// their free bytes lie, the textures by the size of their pieces, and what
/// the small ones would hold at multiples of 4 KiB ([`small_placement`]),
/// which costs one more question of the host for each texture made.
///
/// What it showed on an RTX 4070 Laptop (8 GiB), Series S profile,
/// 2026-11-27, five minutes into a run with `VICTORY_POOL_SMALL=0`: 57
/// blocks (3,648 MB) for 2,387 MB of textures, 1,260 MB of them free in 1,655
/// ranges, 25 blocks less than half full and none empty; 13,363 of 15,836
/// textures in pieces of 64 KiB, and 13,748 that would hold 222 MB at
/// multiples of 4 KiB where they held 907 MB.
fn stats_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_POOL_STATS").is_some_and(|v| v == "1"))
}

/// The live textures by their piece's bytes (64 KiB and less, to 256 KiB, to
/// 1 MiB, to 4 MiB, more): how many, and the bytes.
static LIVE: [[AtomicU64; 2]; 5] = [const { [const { AtomicU64::new(0) }; 2] }; 5];
/// The live textures that could lie at multiples of 4 KiB and do not: how
/// many, the bytes their pieces hold, and the bytes they would hold there.
static SMALLER: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn class(len: u64) -> usize {
    match len {
        0..=0x1_0000 => 0,
        0x1_0001..=0x4_0000 => 1,
        0x4_0001..=0x10_0000 => 2,
        0x10_0001..=0x40_0000 => 3,
        _ => 4,
    }
}

/// A texture took `piece` (`made`) or gave it back; `small`: the bytes it
/// would hold at multiples of 4 KiB, 0 if it could not lie there or was not
/// asked ([`stats_on`]).
fn counted(piece: Piece, small: u64, made: bool) {
    let step = |counter: &AtomicU64, by: u64| {
        if made {
            counter.fetch_add(by, Ordering::Relaxed);
        } else {
            counter.fetch_sub(by, Ordering::Relaxed);
        }
    };
    let live = &LIVE[class(piece.len)];
    step(&live[0], 1);
    step(&live[1], piece.len);
    if small != 0 {
        step(&SMALLER[0], 1);
        step(&SMALLER[1], piece.len);
        step(&SMALLER[2], small);
    }
}

/// The log's line of [`stats_on`].
fn stats() {
    let c = lock(&TEXTURES).census();
    let live: [[u64; 2]; 5] = std::array::from_fn(|i| std::array::from_fn(|j| LIVE[i][j].load(Ordering::Relaxed)));
    let smaller: [u64; 3] = std::array::from_fn(|i| SMALLER[i].load(Ordering::Relaxed));
    let mb = |bytes: u64| bytes >> 20;
    tracing::info!(
        "texture blocks (VICTORY_POOL_STATS=1): {} of them ({} MB), {} MB held by {} textures, {} MB free now in {} ranges (the largest \
         {} KB; {} MB of it in ranges of 1 MiB and more), {} MB resting, {} blocks empty; blocks by how full: {} under a quarter, {} \
         under a half, {} under three quarters, {} above; textures by their piece: {} of 64 KiB ({} MB), {} to 256 KiB ({} MB), {} to \
         1 MiB ({} MB), {} to 4 MiB ({} MB), {} larger ({} MB); {} of them could lie at multiples of 4 KiB and would hold {} MB where \
         they hold {} MB; {} blocks of both pools let go of after their lock since the start",
        c.blocks,
        mb(c.blocks_bytes),
        mb(HELD.load(Ordering::Relaxed)),
        live.iter().map(|l| l[0]).sum::<u64>(),
        mb(c.free),
        c.ranges,
        c.largest >> 10,
        mb(c.wide),
        mb(c.resting),
        c.empty,
        c.full[0],
        c.full[1],
        c.full[2],
        c.full[3],
        live[0][0],
        mb(live[0][1]),
        live[1][0],
        mb(live[1][1]),
        live[2][0],
        mb(live[2][1]),
        live[3][0],
        mb(live[3][1]),
        live[4][0],
        mb(live[4][1]),
        smaller[0],
        mb(smaller[2]),
        mb(smaller[1]),
        retired_after(),
    );
}

/// Part of a block of mapped upload memory, back in the pool when dropped.
pub(crate) struct StagingPiece(Piece);

impl Drop for StagingPiece {
    fn drop(&mut self) {
        // Every submission begun now, and those the title sent that the host
        // has not begun (they get the next numbers), as for an object let go
        // (`crate::host::retire`).
        let after = crate::host::submissions().0 + crate::queue::queued();
        lock(&STAGING).give_after(self.0, now(), after);
    }
}

/// Why [`staging`] gave no piece.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Staging {
    /// The pool is off, or the bytes are more than a piece is.
    NotPooled,
    /// There are [`staging_cap`] bytes of blocks and none has room: noted
    /// as put off (`crate::residency::note_staging_deferred`), for the
    /// caller to try again later, not to take a buffer of its own.
    Full,
    /// A new block was refused (or not asked for: `VICTORY_RESIDENCY=1`).
    NotMade,
}

/// `bytes` of upload memory, all zeros: the buffer it lies in, where in
/// that buffer, and its mapping.
pub(crate) fn staging(
    host: &crate::host::Host,
    bytes: u64,
) -> Result<(StagingPiece, ID3D12Resource, u64, *mut u8), Staging> {
    if !on() || bytes == 0 || bytes.next_multiple_of(512) > BLOCK / 2 {
        return Err(Staging::NotPooled);
    }
    // Copies from a buffer begin at multiples of 512.
    let bytes = bytes.next_multiple_of(512);
    let taken = {
        let mut pool = lock(&STAGING);
        pool.cap = staging_cap_blocks();
        pool.most = staging_kept();
        pool.finished = crate::host::submissions().1;
        let make = || {
            // (`VICTORY_RESIDENCY=1`: no new block for a texture picked by index
            // while commit is short; those a draw samples now still get one.)
            let speculative = crate::texture::PICKING.get().is_some() && !crate::texture::BAKING.get();
            if speculative && !crate::residency::allow_staging_growth(false) {
                return None;
            }
            let (buffer, data, card) = staging_memory(host, BLOCK)?;
            crate::host::name(&buffer, || {
                if card { "staging of textures (a block, card memory)" } else { "staging of textures (a block)" }.into()
            });
            Some(Upload(buffer, data, card))
        };
        // From ProjectLeonida/mandy c78140d11: the block made with the lock
        // released ([`grow_unlocked`]).
        let (taken, mut pool) = if grow_unlocked() {
            take_unlocked(&STAGING, pool, &STAGING_GROWN, (bytes, 512, Ripe::ALL), make)
        } else {
            let taken = pool.take(bytes, 512, now(), make);
            (taken, pool)
        };
        let full = pool.full();
        unlock(pool);
        taken.ok_or(if full { Staging::Full } else { Staging::NotMade })
    };
    let (piece, memory, again) = match taken {
        Ok(taken) => taken,
        Err(why) => {
            if why == Staging::Full {
                STAGING_FULL_AT.store(now().max(1), Ordering::Relaxed);
                crate::residency::note_staging_deferred();
            }
            return Err(why);
        }
    };
    let owned = StagingPiece(piece);
    // SAFETY: the piece lies in the block's mapping.
    let data = unsafe { memory.1.add(piece.start as usize) };
    if again {
        // What is not detiled into it (an unmapped texture) uploads zeros,
        // as from a buffer of its own.
        // SAFETY: the piece is ours alone.
        unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
    }
    Ok((owned, memory.0, piece.start, data))
}

/// An object the host texture holds and releases when it goes: its piece
/// is free then.
#[repr(C)]
struct Reclaim {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    piece: Piece,
    /// What [`counted`] was told of it.
    small: u64,
}

struct Methods([*const (); 3]);
// SAFETY: function addresses only.
unsafe impl Sync for Methods {}

static RECLAIM: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    const E_NOINTERFACE: HRESULT = HRESULT(0x8000_4002_u32 as i32);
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
    E_NOINTERFACE
}

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    // SAFETY: one of ours, alive while a reference to it is.
    unsafe { (*this.cast::<Reclaim>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: as above; the last reference frees the box it was made as.
    unsafe {
        let left = (*this.cast::<Reclaim>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<Reclaim>());
            HELD.fetch_sub(gone.piece.len, Ordering::Relaxed);
            counted(gone.piece, gone.small, false);
            lock(&TEXTURES).give(gone.piece, now());
        }
        left
    }
}

/// Whether textures of 64 KiB and less are placed at multiples of 4 KiB in
/// their block, where the host allows it (`VICTORY_POOL_SMALL=1`; otherwise
/// at multiples of 64 KiB, as every other texture).
///
/// The two device losses of the night of 2026-11-25 with the pool in the
/// report (runs steps-ab2 and start-3) faulted in the same kind of texture:
/// 256x256, block-compressed, 7 levels, placed at a 4 KiB multiple that is no
/// 64 KiB one (offsets 0x406000 and 0x3fe6000 of their blocks), never used
/// before, read by the card the moment its slot was made; the descriptor's
/// base of both lies 0xa000 into the piece, on a 64 KiB multiple, and its
/// first level of 32 KiB from there ends 0x2000 past the piece. Why the card
/// faulted there is not proven; textures at 64 KiB multiples have none of
/// that, for some memory (at most 60 KiB a small texture).
fn small_placement() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_POOL_SMALL") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_POOL_SMALL").is_some_and(|v| v != "0"))
}

/// Diagnostics: whether the card reads a pooled texture inside the piece it
/// was placed in. A block's address is taken as the lowest of its textures'
/// descriptor bases less their pieces' starts (a texture's first level may
/// lie past its piece's start, never before it); a texture whose first level
/// the card would read from past its piece's end is said loudly.
#[cfg(feature = "diagnostics")]
fn where_the_card_reads(heap: &ID3D12Heap, texture: &ID3D12Resource, piece: Piece) {
    static BLOCKS: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::new());
    static SAID: AtomicU64 = AtomicU64::new(0);
    let Some(base) = crate::book::address(texture) else { return };
    let Some(seen) = base.checked_sub(piece.start) else { return };
    let raw = heap.as_raw() as usize;
    let block = {
        let mut blocks = BLOCKS.lock().unwrap_or_else(|e| e.into_inner());
        match blocks.iter_mut().find(|b| b.0 == raw) {
            Some(b) => {
                b.1 = b.1.min(seen);
                b.1
            }
            None => {
                if blocks.len() >= 4096 {
                    blocks.remove(0);
                }
                blocks.push((raw, seen));
                seen
            }
        }
    };
    let into = base - block - piece.start;
    // SAFETY: a live texture.
    let desc = unsafe { texture.GetDesc() };
    // The first level's bytes, as a copy would have them.
    let mut level = 0u64;
    if let Some(host) = crate::host::made_host() {
        // SAFETY: plain query of a valid description.
        unsafe { host.device.GetCopyableFootprints(&desc, 0, 1, 0, None, None, None, Some(&raw mut level)) };
    }
    if into + level > piece.len {
        let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 50 || n.is_power_of_two() {
            // (Debug only: it assumes a texture's address is its block's
            // start and its piece's offset, which this driver does not
            // keep: 56 false alarms in run pool-1.)
            tracing::debug!(
                times = n,
                base = format_args!("{base:#x}"),
                piece_start = format_args!("{:#x}", piece.start),
                piece_len = format_args!("{:#x}", piece.len),
                into = format_args!("{into:#x}"),
                first_level_bytes = format_args!("{level:#x}"),
                width = desc.Width,
                height = desc.Height,
                levels = desc.MipLevels,
                format = desc.Format.0,
                "POOL: the card reads a pooled texture's first level past the end of the piece it was placed in"
            );
        }
    }
    // Every placement offset and where the first level lies, a few of them.
    static SHOWN: AtomicU64 = AtomicU64::new(0);
    if into > 0 && SHOWN.fetch_add(1, Ordering::Relaxed) < 40 {
        tracing::info!(
            into = format_args!("{into:#x}"),
            piece_start = format_args!("{:#x}", piece.start),
            piece_len = format_args!("{:#x}", piece.len),
            width = desc.Width,
            height = desc.Height,
            levels = desc.MipLevels,
            format = desc.Format.0,
            alignment = desc.Alignment,
            "pool: a texture's first level lies past its piece's start"
        );
    }
}

/// Textures made in the last second ([`fresh`]), and when.
static RECENT: Mutex<VecDeque<(usize, u64)>> = Mutex::new(VecDeque::new());

/// Whether `texture` was made in a block in the last second.
pub(crate) fn fresh(texture: &ID3D12Resource) -> bool {
    let raw = texture.as_raw() as usize;
    let since = now().saturating_sub(1000);
    RECENT.lock().unwrap_or_else(|e| e.into_inner()).iter().rev().take_while(|r| r.1 >= since).any(|r| r.0 == raw)
}

fn made_now(texture: &ID3D12Resource) {
    let now = now();
    let raw = texture.as_raw() as usize;
    {
        let mut recent = RECENT.lock().unwrap_or_else(|e| e.into_inner());
        while recent.front().is_some_and(|r| r.1 + 1000 < now) {
            recent.pop_front();
        }
        recent.push_back((raw, now));
    }
    let begun = crate::host::submissions().0;
    NEWEST_BEGUN.fetch_max(begun, Ordering::Relaxed);
    let mut unseen = UNSEEN.lock().unwrap_or_else(|e| e.into_inner());
    note_unseen(&mut unseen, raw, begun, crate::host::submissions().1);
}

/// Texture `raw` was made with `begun` submissions begun, of which all up to
/// `finished` have run. From ProjectLeonida/mandy d93db6651 (the bookkeeping
/// as two small functions, for its test).
fn note_unseen(unseen: &mut std::collections::HashMap<usize, u64>, raw: usize, begun: u64, finished: u64) {
    // Those every submission begun before them has left behind are no
    // one's concern any more (and a raw pointer may come again).
    unseen.retain(|_, b| *b > finished);
    unseen.insert(raw, begun);
}

/// The submissions begun when texture `raw` was made, if one of them may
/// still run now that all up to `finished` have.
fn unseen_begun(unseen: &std::collections::HashMap<usize, u64>, raw: usize, finished: u64) -> Option<u64> {
    unseen.get(&raw).copied().filter(|&begun| begun > finished)
}

/// Pooled textures made while submissions begun before them may still run:
/// the submissions begun when each was made.
static UNSEEN: std::sync::LazyLock<Mutex<std::collections::HashMap<usize, u64>>> = std::sync::LazyLock::new(Default::default);
/// The newest of those numbers (nothing to look up once it has finished).
static NEWEST_BEGUN: AtomicU64 = AtomicU64::new(0);

/// Whether a texture was made in a block while a submission begun before
/// it may still run ([`begun_before`]).
pub(crate) fn any_unseen() -> bool {
    NEWEST_BEGUN.load(Ordering::Relaxed) > crate::host::submissions().1
}

/// The submissions begun when `texture` was made in a block, if one of
/// those may still be on the card: lists already sent then must not find it
/// in a slot they read by index ([`crate::descriptor::host::show_new_later`]).
/// Every device loss with the pool in the report (runs n08, n11, n15,
/// steps-ab2, start-3 and the user's play-1125-2107) was a page fault at the
/// first byte of a texture made that very millisecond, its title slot
/// changed "at once" while lists sent before it read that slot by index.
pub(crate) fn begun_before(texture: &ID3D12Resource) -> Option<u64> {
    if !any_unseen() {
        return None;
    }
    let finished = crate::host::submissions().1;
    let raw = texture.as_raw() as usize;
    let unseen = UNSEEN.lock().unwrap_or_else(|e| e.into_inner());
    unseen_begun(&unseen, raw, finished)
}

/// The private data of a texture cut from a block ([`give_back_with`]).
const KEY: GUID = GUID::from_u128(0x6f0e2f0c_5a59_4b1e_9a3f_7f4d2c9be713);

/// Whether `texture` was cut from a block (a placed resource), not an
/// allocation of its own (a texture over half a block, or one the pool
/// turned down): only those may get an aliasing barrier. (One whose private
/// data was refused is never given back, so nothing else lies where it does.)
// From foxhound cdacce26b (readmet3xt-lab) / ReVIctory da9a8083d
pub(crate) fn pooled(texture: &ID3D12Resource) -> bool {
    let mut size = 0u32;
    // SAFETY: a size query of private data, nothing written but `size`.
    unsafe { texture.GetPrivateData(&KEY, &mut size, None) }.is_ok()
}

/// Whether the first upload into `texture` gets an aliasing barrier: a
/// texture cut from a block may lie where another did. With
/// `VICTORY_ALIAS_BLOCK_ONLY` (on unless `0`) only one cut from a block
/// ([`pooled`]): the runtime refuses the barrier on an allocation of its own,
/// with E_INVALIDARG, and the whole state prelude with it (foxhound's runs
/// pre5-test6 and exp1-vram, 16 MB blocks: every texture over 8 MB). `0`: any
/// texture while the pool is on, as before.
// From foxhound cdacce26b (readmet3xt-lab) / ReVIctory da9a8083d
pub(crate) fn aliasable(texture: &ID3D12Resource) -> bool {
    if crate::toggled!("VICTORY_ALIAS_BLOCK_ONLY") {
        on() && pooled(texture)
    } else {
        on()
    }
}

/// Makes `texture` give `piece` back when the last reference to it goes.
fn give_back_with(texture: &ID3D12Resource, piece: Piece, small: u64) {
    let made = Box::into_raw(Box::new(Reclaim { methods: &RECLAIM.0, references: AtomicU32::new(1), piece, small }));
    // SAFETY: a COM object of ours with one reference, which this takes and
    // drops at the end; the texture takes its own.
    unsafe {
        let object = IUnknown::from_raw(made.cast());
        if texture.SetPrivateDataInterface(&KEY, &object).is_err() {
            // Never given back: the piece stays taken, nothing is reused
            // under a texture that may be alive.
            std::mem::forget(object);
        }
    }
}

/// A texture of `desc` (no target, depth or unordered access) in a block;
/// `None`: not pooled, or the host refused.
///
/// # Safety
/// `desc` is a valid description.
pub(crate) unsafe fn texture(
    device: &ID3D12Device,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<ID3D12Resource> {
    if !on() {
        return None;
    }
    // Small textures lie at multiples of 4 KiB where the host allows it
    // (the top mip is 64 KiB at most) and [`small_placement`] says so: 64 KiB
    // each otherwise.
    // SAFETY: the caller's description.
    let mut d = unsafe { *desc };
    d.Alignment = if small_placement() { u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT) } else { 0 };
    // SAFETY: plain queries.
    let mut info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    if info.SizeInBytes == u64::MAX || info.Alignment != d.Alignment {
        d.Alignment = 0;
        info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    }
    if info.SizeInBytes == u64::MAX {
        return None;
    }
    // For the census ([`stats_on`]): what its piece would be at multiples of
    // 4 KiB, if it does not lie at those and the host would have it there.
    let small = if stats_on() && info.Alignment > u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT) {
        // SAFETY: the caller's description.
        let mut at = unsafe { *desc };
        at.Alignment = u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT);
        // SAFETY: a plain query.
        let there = unsafe { device.GetResourceAllocationInfo(0, &[at]) };
        if there.SizeInBytes != u64::MAX && there.Alignment == at.Alignment { there.SizeInBytes } else { 0 }
    } else {
        0
    };
    // Only a gap of a block there is ([`in_gaps`]): no block is made, and
    // a texture too large for a piece is turned down, not made with memory
    // of its own.
    let ripe = Ripe { gaps_only: GAPS_ONLY.get(), ..Ripe::now() };
    let made = take_texture(info.SizeInBytes, info.Alignment.max(1), ripe, || {
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: texture_block_bytes(),
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES | crate::host::not_resident(),
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        if let Err(e) = unsafe { device.CreateHeap(&desc, &mut heap) } {
            crate::residency::allocation_error(&e);
            tracing::warn!(error = %e, "no block of texture memory");
        }
        if let Some(h) = &heap
            && let Err(e) = crate::host::resident(device, h, crate::host::NewMemory::TextureBlock).and_then(|()| crate::host::mapped(device))
        {
            tracing::warn!(error = %e, "a block of texture memory is not resident");
            return None;
        }
        heap
    });
    #[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
    let Some((piece, heap, again)) = made else {
        if ripe.gaps_only {
            TURNED.set(true);
        }
        return None;
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: the piece is no one else's; the heap lives while a piece of
    // it is taken.
    let result = unsafe { device.CreatePlacedResource(&heap, piece.start, &d, state, None, &mut made) };
    match (result, made) {
        (Ok(()), Some(made)) => {
            HELD.fetch_add(piece.len, Ordering::Relaxed);
            counted(piece, small, true);
            give_back_with(&made, piece, small);
            made_now(&made);
            #[cfg(feature = "diagnostics")]
            {
                crate::book::made(&made, || "a texture in a block".into());
                where_the_card_reads(&heap, &made, piece);
                crate::book::block(&heap, &made, piece.start, texture_block_bytes());
                crate::book::note(made.as_raw() as usize, || {
                    let block = lock(&TEXTURES).blocks.get(piece.block).and_then(Option::as_ref).map(|b| (b.made, b.since));
                    let (submission, since) = block.unwrap_or_default();
                    format!(
                        "; piece {:#x}+{:#x} of block {} {:#x} made {:.1} s before it at submission {submission}, used before: {again}, made at submissions {:?}",
                        piece.start,
                        piece.len,
                        piece.block,
                        heap.as_raw() as usize,
                        now().saturating_sub(since) as f64 / 1e3,
                        crate::host::submissions()
                    )
                });
            }
            Some(made)
        }
        _ => {
            lock(&TEXTURES).give(piece, now());
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A texture made while submissions begun before it may still run is
    /// told with how many were begun then, until they have all run; one made
    /// with none in flight is not, and a pointer that comes again is the new
    /// texture's. From ProjectLeonida/mandy d93db6651
    #[test]
    fn a_texture_made_under_running_submissions_is_told_until_they_ran() {
        let mut unseen = std::collections::HashMap::new();
        // Made with 7 begun and 4 finished: 5, 6 and 7 may still run.
        note_unseen(&mut unseen, 0x1000, 7, 4);
        assert_eq!(unseen_begun(&unseen, 0x1000, 4), Some(7));
        assert_eq!(unseen_begun(&unseen, 0x1000, 6), Some(7));
        assert_eq!(unseen_begun(&unseen, 0x1000, 7), None);
        assert_eq!(unseen_begun(&unseen, 0x2000, 4), None);
        // Made with nothing in flight: at once.
        note_unseen(&mut unseen, 0x2000, 7, 7);
        assert_eq!(unseen_begun(&unseen, 0x2000, 7), None);
        // The first is forgotten once its submissions ran (the next texture
        // made says so), and its pointer may be another texture's.
        assert!(!unseen.contains_key(&0x1000));
        note_unseen(&mut unseen, 0x1000, 9, 8);
        assert_eq!(unseen_begun(&unseen, 0x1000, 8), Some(9));
        assert_eq!(unseen.len(), 1);
    }

    /// A piece is cut from the fullest block with room, so that a sparse
    /// block empties as its pieces go and is let go. (From cxchhh/victory-gta6
    /// 861a63eac.)
    #[test]
    fn pieces_are_cut_from_the_fullest_block_with_room() {
        let mut pool: Pool<u32> = Pool::new(SPARE);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let mut pieces = Vec::new();
        for _ in 0..16 {
            pieces.push(pool.take(BLOCK / 32, 65536, 0, make).unwrap().0);
        }
        let first = pieces[0].block;
        let mut more = Vec::new();
        while more.len() < 32 {
            let (p, _, _) = pool.take(BLOCK / 32, 65536, 0, make).unwrap();
            more.push(p);
        }
        assert!(pool.blocks() >= 2);
        let (sparse, dense): (Vec<Piece>, Vec<Piece>) = pieces.into_iter().chain(more).partition(|p| p.block == first);
        let kept = sparse[0];
        for p in sparse.into_iter().skip(1) {
            pool.give(p, 0);
        }
        pool.rested(REST);
        let (p, _, _) = pool.take(BLOCK / 32, 65536, REST, make).unwrap();
        assert_ne!(p.block, kept.block, "a new piece goes to a fuller block");
        assert!(dense.iter().any(|d| d.block == p.block));
        let blocks = pool.blocks();
        pool.give(kept, REST);
        pool.reclaim(2 * REST, 0, true);
        assert_eq!(pool.blocks(), blocks - 1);
    }

    /// Blocks let go of to stay within the spares are kept, counted and in
    /// order, until the pool's lock is released, and dropped then. From
    /// ReTerryDavis/ReVIctory b172f03 (SovietBearz0r).
    #[test]
    fn retired_blocks_are_dropped_after_the_lock() {
        #[derive(Clone)]
        struct Watched(u8);
        static POOL: Mutex<Pool<Watched>> = Mutex::new(Pool::new(4));
        static DROPS: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
        impl Drop for Watched {
            fn drop(&mut self) {
                // Under the lock, or after it.
                let free = POOL.try_lock().is_ok();
                DROPS[usize::from(free)].fetch_add(1, Ordering::Relaxed);
            }
        }
        let mut pool = lock(&POOL);
        for id in 1..=3 {
            pool.add(Watched(id), 0);
        }
        pool.reclaim(0, 1, true);
        assert_eq!(pool.blocks(), 1);
        assert_eq!(pool.retired.iter().map(|b| b.memory.0).collect::<Vec<_>>(), vec![2, 3]);
        assert_eq!(DROPS[0].load(Ordering::Relaxed) + DROPS[1].load(Ordering::Relaxed), 0, "dropped under the lock");
        unlock(pool);
        assert_eq!(DROPS[0].load(Ordering::Relaxed), 0);
        assert_eq!(DROPS[1].load(Ordering::Relaxed), 2, "dropped after the lock");
        assert!(lock(&POOL).retired.is_empty());
    }

    /// `VICTORY_POOL_BLOCK_MB`: unset, 0 or not a number keeps 64 MiB; a
    /// size is held between 4 and 64 MiB.
    #[test]
    fn the_texture_block_size_is_asked_between_4_and_64_mib() {
        assert_eq!(texture_block_from(None), BLOCK);
        assert_eq!(texture_block_from(Some("0")), BLOCK);
        assert_eq!(texture_block_from(Some("x")), BLOCK);
        assert_eq!(texture_block_from(Some("4")), 4 << 20);
        assert_eq!(texture_block_from(Some(" 16 ")), 16 << 20);
        assert_eq!(texture_block_from(Some("1")), 4 << 20);
        assert_eq!(texture_block_from(Some("256")), 64 << 20);
    }

    #[test]
    fn a_failed_block_is_not_retried_for_each_small_upload() {
        let mut pool: Pool<u32> = Pool::new(2);
        let calls = std::cell::Cell::new(0);
        let refuse = || {
            calls.set(calls.get() + 1);
            None
        };
        for size in [704008, 179720, 179720, 24080, 48648, 524288, 89616, 351760] {
            assert!(pool.take(size, 512, 12, refuse).is_none());
        }
        assert_eq!(calls.get(), 1);
        assert!(pool.take(24080, 512, 1012, || Some(1)).is_some());
    }

    #[test]
    fn budget_tick_reclaims_idle_blocks_without_reusing_live_or_resting_pieces() {
        let mut pool = Pool::new(STAGING_KEPT);
        let (held, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(1)).unwrap();
        let (resting, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(2)).unwrap();
        pool.give(resting, 0);
        for i in 0..12 {
            pool.add(i, 0);
        }
        pool.reclaim(0, SPARE_KEPT, true);
        assert_eq!(pool.blocks(), STAGING_KEPT + 1);
        pool.reclaim(REST - 1, SPARE, true);
        assert_eq!(pool.blocks(), SPARE + 1);
        assert_eq!(pool.resting.len(), 1);
        pool.reclaim(REST, 0, true);
        assert_eq!(pool.blocks(), 1);
        assert!(pool.resting.is_empty());
        pool.give(held, REST);
        pool.reclaim(2 * REST, 0, true);
        assert_eq!(pool.blocks(), 0);
    }

    #[test]
    fn a_full_pool_waits_without_putting_growth_off() {
        let mut pool: Pool<u32> = Pool::new(STAGING_KEPT);
        pool.cap = 2;
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let a = pool.take(BLOCK / 2, 512, 0, make).unwrap().0;
        pool.take(BLOCK / 2, 512, 0, make).unwrap();
        pool.take(BLOCK / 2, 512, 0, make).unwrap();
        pool.take(BLOCK / 2, 512, 0, make).unwrap();
        assert_eq!(made.get(), 2);
        assert!(!pool.full());
        // At the cap: none, no block asked for, and said so once.
        assert!(pool.take(BLOCK / 2, 512, 1, make).is_none());
        assert_eq!(made.get(), 2);
        assert!(pool.full());
        assert!(!pool.full());
        // Nothing put off: room again the next moment is used at once.
        pool.cap = 3;
        assert!(pool.take(BLOCK / 2, 512, 2, make).is_some());
        assert!(pool.take(BLOCK / 2, 512, 2, make).is_some());
        assert_eq!(made.get(), 3);
        // A staging piece comes back once the submissions begun when it was
        // given back have finished, and STAGING_REST has gone by.
        pool.give_after(a, 10, 7);
        pool.finished = 6;
        pool.rested(10 + STAGING_REST);
        assert_eq!(pool.resting.len(), 1);
        pool.finished = 7;
        pool.rested(10 + STAGING_REST - 1);
        assert_eq!(pool.resting.len(), 1);
        pool.rested(10 + STAGING_REST);
        assert!(pool.resting.is_empty());
        let (p, _, again) = pool.take(BLOCK / 2, 512, 20 + STAGING_REST, make).unwrap();
        assert_eq!((p, again), (a, true));
        assert_eq!(made.get(), 3);
    }

    #[test]
    fn ranges_are_cut_aligned_and_join_again() {
        let mut r = Ranges::new(1024);
        assert_eq!(r.take(100, 64), Some(0));
        assert_eq!(r.take(100, 64), Some(128));
        assert_eq!(r.take(28, 4), Some(100));
        assert_eq!(r.take(2000, 4), None);
        r.give(128, 100);
        r.give(0, 100);
        assert!(!r.whole(1024));
        r.give(100, 28);
        assert!(r.whole(1024));
    }

    /// A small piece takes the tightest hole, not the lowest range that fits
    /// (`VICTORY_POOL_TIGHTEST=1`): the big ranges stay whole for big pieces.
    /// From readmet3xt-lab/foxhound b90bb90c8.
    #[test]
    fn a_small_piece_takes_the_tightest_hole() {
        let mut r = Ranges::new(4096);
        assert_eq!(r.take_as(2048, 1, true), Some(0));
        assert_eq!(r.take_as(256, 1, true), Some(2048));
        assert_eq!(r.take_as(1536, 1, true), Some(2304));
        r.give(0, 2048);
        // Free: the big [0, 2048) and the exact hole [3840, 4096). First-fit
        // takes 0; the tightest is the hole.
        assert_eq!(r.place(256, 1, false).map(|p| p.2), Some(0));
        assert_eq!(r.take_as(256, 1, true), Some(3840));
        assert_eq!(r.take_as(2048, 1, true), Some(0));
        // A tie goes to the lowest.
        let mut t = Ranges::new(1024);
        for _ in 0..3 {
            t.take_as(256, 1, true);
        }
        t.give(0, 256);
        t.give(512, 256);
        assert_eq!(t.take_as(128, 1, true), Some(0));
    }

    /// Pieces resting are not room: they are free only once each has rested.
    /// From readmet3xt-lab/foxhound b90bb90c8.
    #[test]
    fn resting_pieces_are_not_room_until_they_have_rested() {
        let mut pool: Pool<u32> = Pool::new(SPARE);
        let (p, _, _) = pool.take(BLOCK / 4, 1, 0, || Some(1)).unwrap();
        let (q, _, _) = pool.take(BLOCK / 4, 1, 0, || Some(1)).unwrap();
        assert_eq!(pool.resting_bytes, 0);
        pool.give(p, 0);
        pool.give_after(q, 0, 7);
        assert_eq!(pool.resting_bytes, BLOCK / 2);
        pool.reclaim(REST - 1, SPARE, false);
        assert_eq!(pool.resting_bytes, BLOCK / 2, "neither has rested");
        pool.finished = 7;
        pool.reclaim(REST, SPARE, false);
        assert_eq!(pool.resting_bytes, 0);
    }

    #[test]
    fn the_census_counts_what_is_free_resting_and_how_full_blocks_are() {
        let mut pool: Pool<u32> = Pool::new(2);
        let (kept, ..) = pool.take(BLOCK / 2, 64 << 10, 0, || Some(1)).unwrap();
        let (given, ..) = pool.take(1 << 20, 64 << 10, 0, || Some(1)).unwrap();
        assert_eq!((kept.start, given.start), (0, BLOCK / 2));
        let c = pool.census();
        assert_eq!((c.blocks, c.empty, c.ranges, c.resting), (1, 0, 1, 0));
        assert_eq!(c.free, BLOCK / 2 - (1 << 20));
        assert_eq!(c.full, [0, 0, 1, 0]);
        // A piece given back rests: neither held nor free.
        pool.give(given, 0);
        let c = pool.census();
        assert_eq!((c.resting, c.free, c.full), (1 << 20, BLOCK / 2 - (1 << 20), [0, 0, 1, 0]));
        pool.reclaim(REST, 2, false);
        let c = pool.census();
        assert_eq!((c.resting, c.free, c.ranges, c.largest, c.wide), (0, BLOCK / 2, 1, BLOCK / 2, BLOCK / 2));
        assert_eq!(c.full, [0, 0, 1, 0]);
    }

    #[test]
    fn textures_are_counted_by_their_piece() {
        assert_eq!([0x1_0000, 0x1_0001, 0x4_0000, 0x10_0000, 0x40_0000, 0x40_0001].map(class), [0, 1, 1, 2, 3, 4]);
    }

    #[test]
    fn empty_blocks_stay_while_the_card_has_room() {
        assert_eq!(spares(Some([100, 84, 0, 0]), true), SPARE_KEPT);
        assert_eq!(spares(Some([100, 85, 0, 0]), true), SPARE);
        assert_eq!(spares(Some([100, 10, 0, 0]), false), SPARE);
        assert_eq!(spares(None, true), SPARE);
    }

    #[test]
    fn pieces_never_overlap_and_rest_before_they_are_used_again() {
        let mut pool: Pool<u32> = Pool::new(SPARE);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let mut taken: Vec<Piece> = Vec::new();
        for i in 0..500u64 {
            let (p, _, again) = pool.take(65536 * (1 + i % 7), 65536, 0, make).unwrap();
            assert!(!again);
            assert!(taken.iter().all(|q| q.block != p.block || p.start + p.len <= q.start || q.start + q.len <= p.start));
            taken.push(p);
        }
        let blocks = pool.blocks();
        assert!(blocks >= 2);
        // Given back at 10: not used again before 10 + REST.
        let first = taken[0];
        pool.give(first, 10);
        let (p, _, _) = pool.take(first.len, 65536, 10 + REST - 1, make).unwrap();
        assert_ne!((p.block, p.start), (first.block, first.start));
        let (q, _, again) = pool.take(first.len, 65536, 10 + REST, make).unwrap();
        assert_eq!((q.block, q.start, again), (first.block, first.start, true));
        // Everything back: the empty blocks past the spare ones go.
        for p in taken.drain(1..).chain([p, q]) {
            pool.give(p, 20);
        }
        pool.rested(20 + REST);
        assert_eq!(pool.blocks(), blocks.min(SPARE));
        // Too big for a block, and a block that cannot be made.
        assert!(pool.take(BLOCK, 65536, 30, make).is_none());
        let mut none: Pool<u32> = Pool::new(SPARE);
        assert!(none.take(65536, 65536, 0, || None).is_none());
    }

    #[test]
    fn pieces_come_from_blocks_older_than_the_lists_that_run() {
        let mut pool: Pool<u64> = Pool::new(SPARE_KEPT);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let at = |started, finished| Ripe { started, finished, ahead: 2, gaps_only: false };
        let take = |pool: &mut Pool<u64>, ripe| pool.take_ripe(BLOCK / 2, 65536, 0, ripe, make).unwrap().1;
        // Nothing runs: at once, and two are made ahead, one a time.
        assert_eq!(take(&mut pool, at(0, 0)), 1);
        assert_eq!(made.get(), 2);
        assert_eq!(take(&mut pool, at(0, 0)), 1);
        assert_eq!(made.get(), 3);
        // 4 is made while submission 5 runs.
        assert_eq!(take(&mut pool, at(5, 4)), 2);
        assert_eq!(made.get(), 4);
        assert_eq!(take(&mut pool, at(5, 4)), 2);
        assert_eq!(take(&mut pool, at(6, 4)), 3);
        assert_eq!(take(&mut pool, at(6, 4)), 3);
        // None is ripe: the oldest; it is ripe once 5 has finished.
        assert_eq!(take(&mut pool, at(7, 4)), 4);
        assert_eq!(take(&mut pool, at(7, 5)), 4);
        // A whole block's worth too.
        assert_eq!(pool.take_ripe(BLOCK, 65536, 0, at(8, 7), make).unwrap().1, 5);
        // Off: the first with room, whatever its age, none ahead.
        let n = made.get();
        assert_eq!(pool.take(BLOCK / 2, 65536, 0, make).unwrap().1, 6);
        assert_eq!(made.get(), n);
        assert!(pool.take(BLOCK, 65536, 0, make).is_none());
    }

    /// Past the room line ([`room_in_blocks`]) a texture takes a gap of a
    /// block that holds textures, never an empty block, and no block is made
    /// for it (from edsuuu/VI-BR-PORT c174c244b, adapted).
    #[test]
    fn a_texture_past_the_room_line_takes_only_a_gap_of_a_block_in_use() {
        let mut pool: Pool<u64> = Pool::new(SPARE_KEPT);
        let gaps = Ripe { gaps_only: true, ..Ripe::ALL };
        let no_block = || -> Option<u64> { panic!("no block for a texture that takes a gap") };
        // A block with a quarter in use, and an empty one.
        let (held, _, _) = pool.take(BLOCK / 4, 65536, 0, || Some(1)).unwrap();
        pool.add(2, 0);
        // Half a block fits the gap of the first.
        let (p, memory, _) = pool.take_ripe(BLOCK / 2, 65536, 0, gaps, no_block).unwrap();
        assert_eq!((p.block, memory), (held.block, 1));
        // Another half fits only the empty block: turned down.
        assert!(pool.take_ripe(BLOCK / 2, 65536, 0, gaps, no_block).is_none());
        assert!(pool.blocks[1].as_ref().unwrap().free.whole(BLOCK));
        // Any other texture takes the empty block.
        let (_, memory, _) = pool.take(BLOCK / 2, 65536, 0, no_block).unwrap();
        assert_eq!(memory, 2);
        // With blocks made ahead, the unripe fallback skips empty blocks too,
        // and none is made ahead.
        let mut pool: Pool<u64> = Pool::new(SPARE_KEPT);
        pool.add(1, 5);
        let ahead = Ripe { finished: 0, ahead: 1, ..gaps };
        assert!(pool.take_ripe(65536, 65536, 0, ahead, no_block).is_none());
        // Larger than half a block is no piece at all.
        assert!(pool.take_ripe(BLOCK / 2 + 65536, 65536, 0, ahead, no_block).is_none());
    }

    /// Only within [`in_gaps`] is a way of making a texture other than a
    /// gap turned down ([`outside_gaps`]), and told as such.
    #[test]
    fn outside_gaps_turns_down_only_within_in_gaps() {
        assert!(!gaps_only());
        assert!(!outside_gaps());
        assert!(!turned_down());
        let ((only, outside, turned_in), turned) = in_gaps(|| (gaps_only(), outside_gaps(), turned_down()));
        assert!(only && outside && turned_in && turned);
        assert!(!gaps_only() && !turned_down());
        let ((), turned) = in_gaps(|| ());
        assert!(!turned);
    }

    /// A texture placed in a heap holds no reference to it that its count
    /// shows (this host, 2026-11-25: 1 before placing, 1 with the texture):
    /// the pool must not count on one, and does not (a block goes only with
    /// every piece back and rested, [`Pool::rested`]). Said here, and the
    /// count is the same again once the texture went.
    #[test]
    fn a_placed_texture_holds_its_heap() {
        let Some(host) = crate::host::host() else { return };
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: 1 << 20,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        unsafe { host.device.CreateHeap(&desc, &mut heap) }.unwrap();
        let heap = heap.unwrap();
        let before = crate::host::references(&heap);
        let texture_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: a live heap, a valid description.
        unsafe { host.device.CreatePlacedResource(&heap, 0, &texture_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut made) }.unwrap();
        let made = made.unwrap();
        let held = crate::host::references(&heap);
        println!("heap references: {before} before placing, {held} with a texture in it");
        assert!(held >= before);
        drop(made);
        assert_eq!(crate::host::references(&heap), before);
    }

    /// A pooled texture's piece comes back when its last reference goes, not
    /// before; its staging piece begins as zeros.
    #[test]
    fn a_texture_gives_its_piece_back_when_it_goes() {
        let Some(host) = crate::host::host() else { return };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        // SAFETY: a valid description.
        let Some(t) = (unsafe { texture(&host.device, &desc, D3D12_RESOURCE_STATE_COMMON) }) else { return };
        assert_eq!(crate::host::references(&t), 1, "what the texture holds is no reference to it");
        // From foxhound cdacce26b: cut from a block, it may get an aliasing
        // barrier; an allocation of its own may not (the runtime refuses it).
        assert!(pooled(&t) && aliasable(&t), "cut from a block: may get an aliasing barrier");
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut own: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        unsafe {
            host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut own)
        }
        .unwrap();
        let own = own.unwrap();
        assert!(!pooled(&own) && !aliasable(&own), "an allocation of its own");
        drop(own);
        let resting = || lock(&TEXTURES).resting.len();
        let before = resting();
        let other = t.clone();
        drop(t);
        assert_eq!(resting(), before);
        drop(other);
        assert_eq!(resting(), before + 1);
        // SAFETY: the piece's mapping, 4096 bytes of it ours.
        unsafe {
            let (piece, _, at, data) = staging(host, 4096).unwrap();
            assert!(at.is_multiple_of(512));
            std::ptr::write_bytes(data, 0xAB, 4096);
            drop(piece);
            {
                let mut pool = lock(&STAGING);
                pool.finished = u64::MAX;
                pool.rested(u64::MAX);
            }
            let (_piece, _, _, data) = staging(host, 4096).unwrap();
            assert!((0..4096).all(|i| *data.add(i) == 0));
            // SAFETY: plain query.
            assert!(host.device.GetDeviceRemovedReason().is_ok());
        }
    }

    /// Without a block with room: one is needed (and none made); with one, a
    /// piece, and whether to make one ahead counts those being made. From
    /// ProjectLeonida/mandy c78140d11.
    #[test]
    fn a_piece_or_a_block_to_make_first() {
        let mut pool: Pool<u64> = Pool::new(SPARE_KEPT);
        let ripe = Ripe { started: 0, finished: 0, ahead: 2, gaps_only: false };
        assert!(matches!(pool.take_or_need(BLOCK / 4, 65536, 0, ripe), Taken::NeedBlock));
        assert!(matches!(pool.take_or_need(0, 65536, 0, ripe), Taken::Refused));
        assert!(matches!(pool.take_or_need(BLOCK + 1, 65536, 0, ripe), Taken::Refused));
        assert!(matches!(pool.take_or_need(BLOCK / 4, 65536, 0, Ripe { gaps_only: true, ..ripe }), Taken::Refused));
        pool.add(1, 0);
        assert!(matches!(pool.take_or_need(BLOCK / 4, 65536, 0, ripe), Taken::Piece(_, 1, false, true)));
        pool.growing = 1;
        assert!(matches!(pool.take_or_need(BLOCK / 4, 65536, 0, ripe), Taken::Piece(_, 1, false, true)));
        pool.growing = 2;
        assert!(matches!(pool.take_or_need(BLOCK / 4, 65536, 0, ripe), Taken::Piece(_, 1, false, false)));
        // A failed block: none asked for in the half second, nor past the cap
        // counting those being made.
        pool.growing = 0;
        pool.growth_failed(10);
        assert!(!pool.may_grow(509));
        assert!(pool.may_grow(510));
        pool.growth_failed(5);
        assert_eq!(pool.retry_growth_at, 510, "a later failure never shortens the half second");
        pool.cap = 2;
        pool.growing = 1;
        assert!(!pool.may_grow(510));
        assert!(pool.full());
    }

    /// While a block is made (`MakeResident`, up to 270 ms in the world),
    /// the pool's lock is free for pieces given back and other textures.
    /// From ProjectLeonida/mandy c78140d11.
    #[test]
    fn a_block_is_made_with_its_pools_lock_free() {
        static POOL: Mutex<Pool<u64>> = Mutex::new(Pool::new(SPARE));
        static GROWN: Condvar = Condvar::new();
        let (go, wait) = std::sync::mpsc::channel::<()>();
        let (making, started) = std::sync::mpsc::channel::<()>();
        let taker = std::thread::spawn(move || {
            take_unlocked(&POOL, lock(&POOL), &GROWN, (65536, 65536, Ripe::ALL), || {
                making.send(()).unwrap();
                wait.recv().unwrap();
                Some(7)
            })
            .0
        });
        started.recv().unwrap();
        let (sent, got) = std::sync::mpsc::channel();
        let other = std::thread::spawn(move || {
            let pool = lock(&POOL);
            sent.send((pool.blocks(), pool.growing)).unwrap();
        });
        let seen = got.recv_timeout(std::time::Duration::from_secs(2));
        go.send(()).unwrap();
        other.join().unwrap();
        let (piece, memory, again) = taker.join().unwrap().unwrap();
        assert_eq!(seen, Ok((0, 1)), "the lock was held while the block was made");
        assert_eq!((piece, memory, again), (Piece { block: 0, start: 0, len: 65536 }, 7, false));
        assert_eq!(lock(&POOL).growing, 0);
    }

    /// Threads that find no room while a block is made wait for that one
    /// rather than each make one more. From ProjectLeonida/mandy c78140d11.
    #[test]
    fn threads_wanting_room_wait_for_the_block_being_made() {
        static POOL: Mutex<Pool<u64>> = Mutex::new(Pool::new(SPARE));
        static GROWN: Condvar = Condvar::new();
        static MADE: AtomicUsize = AtomicUsize::new(0);
        let takers: Vec<_> = (0..4)
            .map(|_| {
                std::thread::spawn(|| {
                    take_unlocked(&POOL, lock(&POOL), &GROWN, (BLOCK / 8, 65536, Ripe::ALL), || {
                        std::thread::sleep(std::time::Duration::from_millis(100));
                        Some(MADE.fetch_add(1, Ordering::Relaxed) as u64)
                    })
                    .0
                    .unwrap()
                    .0
                })
            })
            .collect();
        let mut pieces: Vec<Piece> = takers.into_iter().map(|t| t.join().unwrap()).collect();
        assert_eq!(MADE.load(Ordering::Relaxed), 1, "one block for four eighths of one");
        pieces.sort_by_key(|p| p.start);
        assert!(pieces.iter().all(|p| p.block == 0));
        assert!(pieces.windows(2).all(|w| w[0].start + w[0].len <= w[1].start));
    }

    /// A block that could not be made: none is asked for again for half a
    /// second, and no maker is left counted. From ProjectLeonida/mandy
    /// c78140d11.
    #[test]
    fn a_block_that_failed_is_not_made_again_at_once() {
        static POOL: Mutex<Pool<u64>> = Mutex::new(Pool::new(SPARE));
        static GROWN: Condvar = Condvar::new();
        let calls = std::cell::Cell::new(0);
        let refuse = || {
            calls.set(calls.get() + 1);
            None
        };
        let began = now();
        assert!(take_unlocked(&POOL, lock(&POOL), &GROWN, (65536, 65536, Ripe::ALL), refuse).0.is_none());
        assert!(take_unlocked(&POOL, lock(&POOL), &GROWN, (65536, 65536, Ripe::ALL), refuse).0.is_none());
        if now() < began + 500 {
            assert_eq!(calls.get(), 1);
        }
        assert!(lock(&POOL).retry_growth_at >= began + 500);
        assert_eq!(lock(&POOL).growing, 0);
    }

    /// A maker that panics is not left counted: the next thread that needs
    /// room makes a block rather than wait for it forever. From
    /// ProjectLeonida/mandy c78140d11.
    #[test]
    fn a_maker_that_panics_leaves_no_one_waiting() {
        static POOL: Mutex<Pool<u64>> = Mutex::new(Pool::new(SPARE));
        static GROWN: Condvar = Condvar::new();
        let panicked = std::panic::catch_unwind(|| {
            take_unlocked(&POOL, lock(&POOL), &GROWN, (65536, 65536, Ripe::ALL), || -> Option<u64> { panic!("making a block") }).0
        });
        assert!(panicked.is_err());
        assert_eq!(lock(&POOL).growing, 0);
        let (piece, memory, _) = take_unlocked(&POOL, lock(&POOL), &GROWN, (65536, 65536, Ripe::ALL), || Some(3)).0.unwrap();
        assert_eq!((piece.block, memory), (0, 3));
    }
}
