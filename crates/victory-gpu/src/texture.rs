//! Texture contents the title writes itself (decision 0007, "Texture
//! memory"): streamed pages, layout-library copies, movie frames, glyph
//! atlases. Such a texture lives in console memory in its tiled layout;
//! before a submission samples its host copy, the memory is detiled into a
//! staging buffer when its content changed, and the staging buffer is
//! copied into the host texture.
//!
//! "Changed" means a page of the memory was written since the last detiling
//! ([`crate::watch`]), in write-watched memory; in physical-page views,
//! which cannot be watched, a content hash of the whole memory at every
//! submission that samples it.
//!
//! shortcut: a change detiles the whole texture, not the pages written.
//! Only textures read through descriptor tables are brought up to date
//! (directly indexed views are not known per draw); plane 0 is uploaded
//! (every mip and array slice), depth and stencil planes are not.

pub(crate) mod ahead;
mod after_upload;
pub(crate) mod tail_key;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::{HostList, host};
use crate::object::This;

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A texture's upload state: the staging buffer laid out as the host
/// texture's subresources, and what was last detiled.
pub(crate) struct Staging {
    /// Where the staging buffer's bytes lie ([`Bytes`]). Always there with
    /// `VICTORY_STAGING_FREE` off; with it on they may go once the host copy
    /// holds them and nothing names the staging but the table
    /// ([`after_upload`]), and come back at the next detiling. Locked only
    /// to take, put or clone them.
    held: Mutex<Option<Arc<Bytes>>>,
    /// When the bytes were last detiled into, or made (`crate::host::moment`;
    /// [`after_upload`]).
    filled: std::sync::atomic::AtomicU64,
    /// A detiling found no bytes and could make none ([`after_upload`]):
    /// the next refresh forgets what `last` says and reads the texture again.
    lost: std::sync::atomic::AtomicBool,
    /// Its bytes.
    #[cfg(feature = "diagnostics")]
    size: u64,
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    layout: victory_formats::texture::Layout,
    /// Mips per array slice, of the title's texture.
    mips: u32,
    /// The first of them that is read and uploaded
    /// (`crate::resource::held_only`), the one the host copy begins at, and
    /// the bytes of title memory read.
    first: u32,
    level0: u32,
    read: usize,
    /// Which host copy it uploads into, and what that is told to hold.
    serial: u64,
    holds: Arc<crate::resource::Holds>,
    /// Made by the pass over textures picked by index, for one upload
    /// ([`once`]): read when the list is submitted, and never looked at again.
    once: std::sync::atomic::AtomicBool,
    /// The staging buffer's bytes (counted in `STAGED` while it lives).
    bytes: u64,
    /// The title texture's shape, for `crate::texstore`.
    shape: crate::texstore::Shape,
    memory: *const u8,
    last: Mutex<Last>,
    /// Whether the staging buffer was detiled since a submitted list last
    /// uploaded it, and whether one has uploaded it at all: a list records
    /// the upload only then. (Every list that sampled a title texture
    /// uploaded all of it again, changed or not: 5,411 subresource copies
    /// of 1,120 textures in one frame of run 18.)
    /// (With [`prelude_textures`], the default: a list's prelude records
    /// the upload at submission, after `refresh()`, only when `!uploaded ||
    /// dirty`.)
    dirty: std::sync::atomic::AtomicBool,
    uploaded: std::sync::atomic::AtomicBool,
    /// The frame (plus one; 0: none) whose submission last copied out of it
    /// (`crate::host::frameholds`, `VICTORY_STAGING_HELD`).
    upload_frame: std::sync::atomic::AtomicU64,
    /// When a list last recorded a use of it (`crate::host::moment`).
    used: std::sync::atomic::AtomicU64,
    /// How many bytes of the texture's memory were mapped when a list last
    /// recorded an upload of it ([`fill_unlocked`]; 0: not asked).
    expected: std::sync::atomic::AtomicU64,
    /// Levels on demand (`crate::tiles`): the texture's host copy was made
    /// without memory of its own when the staging buffer was made.
    on_demand: bool,
    /// For such a texture: the levels that were the title's at the last
    /// detiling (a bit a level; the staging buffer holds zeros for the
    /// others), and what that was judged by ([`Staging::judgement`]).
    detiled: std::sync::atomic::AtomicU32,
    judged: [std::sync::atomic::AtomicU64; 2],
    /// For such a texture: when an upload last left a held level without
    /// tiles (`crate::host::moment`, never 0; 0: none did). The upload is
    /// recorded again about a second later if the card has room by then
    /// ([`upload`]).
    waiting: std::sync::atomic::AtomicU64,
    /// What it was made for (`crate::upstat`).
    why: u8,
    /// The refresh found the host copy to hold these very bytes and levels
    /// already ([`upload_held`]): nothing was detiled, and no list records
    /// the upload.
    same: std::sync::atomic::AtomicBool,
}

/// What a texture's staging buffer holds: the hash of the memory detiled
/// (memory not watched), or the write-watch asking it was detiled after.
#[derive(Default)]
struct Last {
    hash: Option<Digest>,
    asked: u64,
    /// The frame a partly mapped texture was last read in.
    partial: Option<u64>,
    /// Until this frame a guarded texture is hashed at every check: its
    /// first checks, and after the hash found a change the guard had not
    /// seen ([`hot_textures`]). 0: not checked under the guard yet.
    hot_until: u64,
    /// Detiled because the write watch told of a write, without a hash.
    watched: bool,
    /// A guarded texture is hashed on its turn every `1 << turn_shift`
    /// frames ([`turn_frames`]); 0: not set yet (the first interval,
    /// [`TURN_FIRST`]).
    turn_shift: u8,
}

// From readmet3xt-lab/foxhound PR #83 (head 6e6d81d23c), via
// ByBogdy/victory-bogdy c4dbea2857: guarded textures' hash turns back off
// while they find nothing.
/// The first interval of a guarded texture's turns (frames, as a shift):
/// every eighth frame, as before.
const TURN_FIRST: u8 = 3;

/// The longest interval of a guarded texture's turns, as a shift
/// (`VICTORY_TEXTURE_TURN_MAX=<frames>`, a power of two from 8 to 1024;
/// unset: 8, every eighth frame, exactly as before).
///
/// A turn hashes the whole texture to find a write the guard cannot see
/// (through another view of its pages). Upstream (RTX 4070 + Ryzen 5 5600X,
/// Series S) those turns read ~30 MB a frame and found nothing changed in a
/// whole run; backed off to 64 frames, texture refreshes went 11-15 -> 3-5
/// ms a frame over all threads. Each turn that finds nothing doubles the
/// texture's interval up to this; a turn that finds a change takes it back
/// to the first one (and the texture is hot again, [`hot_textures`]).
///
/// The cost: a texture written only through another view is caught up to
/// this many frames late the first time after it has been quiet (later
/// changes are caught at every check while hot). That changes when such a
/// texture shows, so it is opt-in (as at ByBogdy's); `=64` is upstream's
/// default. The texture lines' MB hashed per frame show the change.
fn turn_max() -> u8 {
    static MAX: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        let max = turn_max_from(std::env::var("VICTORY_TEXTURE_TURN_MAX").ok().as_deref());
        if max > TURN_FIRST {
            tracing::info!(frames = 1u64 << max, "guarded textures' hash turns back off up to this (VICTORY_TEXTURE_TURN_MAX)");
        }
        max
    })
}

/// [`turn_max`] from the variable's value (unset or bad: 8 frames).
fn turn_max_from(value: Option<&str>) -> u8 {
    let frames = value.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(8);
    (frames.clamp(8, 1024).ilog2() as u8).max(TURN_FIRST)
}

/// The interval in frames of a texture whose turns are `shift` (0: the first).
fn turn_frames(shift: u8) -> u64 {
    1 << if shift == 0 { TURN_FIRST } else { shift }
}

/// Whether frame `frame` is the turn of the texture at `start` with turns
/// every `turn_frames(shift)`: by the address, so that textures take turns.
fn turn_due(frame: u64, start: usize, shift: u8) -> bool {
    frame.wrapping_add((start >> 16) as u64).is_multiple_of(turn_frames(shift))
}

/// The shift after a turn that found nothing (its texture's interval
/// doubled, up to `max`).
fn turn_backed_off(shift: u8, max: u8) -> u8 {
    (if shift == 0 { TURN_FIRST } else { shift } + 1).min(max.max(TURN_FIRST))
}

#[cfg(test)]
mod turn_tests {
    use super::*;

    // From ByBogdy/victory-bogdy c4dbea2857.
    #[test]
    fn turns_back_off_while_nothing_changes() {
        assert_eq!(turn_frames(0), 8);
        assert_eq!([0, 3, 4, 5, 6, 6].map(|s| turn_backed_off(s, 6)), [4, 4, 5, 6, 6, 6]);
        // With the longest interval at eight frames, as before.
        assert_eq!(turn_backed_off(0, 3), 3);
        let at = 5 << 16;
        assert_eq!((0..64).filter(|&f| turn_due(f, at, 0)).count(), 8);
        assert_eq!((0..64).filter(|&f| turn_due(f, at, 6)).count(), 1);
        assert!(turn_due(3, at, 0) && turn_due(59, at, 6));
        // The first interval is the old `HASH_EVERY` turn exactly.
        for frame in 0..64u64 {
            assert_eq!(turn_due(frame, at, 0), frame.wrapping_add(5).is_multiple_of(8));
        }
    }

    #[test]
    fn turn_max_defaults_to_every_eighth_frame() {
        assert_eq!(turn_max_from(None), 3);
        assert_eq!(turn_max_from(Some("bad")), 3);
        assert_eq!(turn_max_from(Some("8")), 3);
        assert_eq!(turn_max_from(Some("64")), 6);
        assert_eq!(turn_max_from(Some(" 100 ")), 6);
        assert_eq!(turn_max_from(Some("1")), 3);
        assert_eq!(turn_max_from(Some("99999")), 10);
        // Off (the default): the interval never grows past eight frames.
        assert_eq!(turn_frames(turn_backed_off(0, turn_max_from(None))), 8);
        assert_eq!(turn_frames(turn_backed_off(TURN_FIRST, turn_max_from(None))), 8);
    }
}

impl Last {
    /// A read of a partly mapped texture: `Some(its digest)`, now noted, when
    /// it is to be detiled. From Vice-Tay 26aeded: a sparse read can consist
    /// entirely of zero-filled holes; it no longer replaces the digest of the
    /// texels actually staged, or the next read that found those same texels
    /// again detiled and uploaded them a second time.
    /// `VICTORY_SPARSE_ZERO_KEEPS_DIGEST=0`: the digest is noted first (as before).
    fn accept_partial(&mut self, bytes: &[u8]) -> Option<Digest> {
        self.accept_partial_with(bytes, crate::toggled!("VICTORY_SPARSE_ZERO_KEEPS_DIGEST"))
    }

    fn accept_partial_with(&mut self, bytes: &[u8], keep: bool) -> Option<Digest> {
        let hash = digest(bytes);
        if self.hash == Some(hash) {
            return None;
        }
        let zero = bytes.iter().all(|&b| b == 0);
        if zero && keep {
            return None;
        }
        self.hash = Some(hash);
        (!zero).then_some(hash)
    }
}

/// Frames a guarded texture is hashed at every check from its first check,
/// and after the hash found a change the guard did not see.
const HOT_FRAMES: u64 = 64;

/// Every how many frames a partly mapped texture is read while the guards
/// see no write to it (reading around unmapped pages is slow).
const PARTIAL_EVERY: u64 = 30;

/// Whether a partly mapped texture last read in frame `at` is read again in
/// `frame`: once a frame while the guards see writes to it, else every
/// [`PARTIAL_EVERY`]th frame. A texture streamed into pages mapped with
/// another's bytes was read with those, and kept them for up to 30 frames
/// after its own texels landed: blocks of noise on the shirt of a close-up.
/// From ProjectLeonida/mandy 8fb974878
fn partial_due(at: Option<u64>, frame: u64, written: bool) -> bool {
    at.is_none_or(|at| if written { frame != at } else { frame >= at + PARTIAL_EVERY })
}

/// Whether a write the guards see makes a partly mapped texture read again
/// the next frame ([`partial_due`]; `VICTORY_PARTIAL_WRITTEN=0`: every 30th
/// frame only, as before).
/// From ProjectLeonida/mandy 8fb974878 (after trustno1-coder/VIctory-NVIDIA
/// dbba4ad7, 101Leafy, GPL-3.0).
fn partial_written() -> bool {
    crate::toggled!("VICTORY_PARTIAL_WRITTEN")
}

/// Whether a guarded texture whose memory the hash found changed although
/// the guard saw no write is hashed at every check for a while
/// ([`HOT_FRAMES`]), not every eighth frame. A title that writes such a
/// texture through another view of its pages (the guard sees none of it)
/// every frame, a video's frames in a ring of three, showed each one up
/// to eight frames late and in turns: the boot logo video and the loading
/// animation flickered between old and new pictures (fx-flicker run 1441:
/// the presented picture cycled through three, a new one every eight
/// frames). A texture also starts hot, for the ones written that way from
/// the start (the six-star screen of the first seconds, which the hash
/// never caught changing). `VICTORY_TEXTURE_HOT=0`: every eighth frame
/// only, as before.
fn hot_textures() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_HOT").is_none_or(|v| v != "0"))
}

/// `VICTORY_TEXTURE_COLD_START=1` (off unless set): a new guarded texture
/// starts cold, hashed on its turn only, not at every check for its first
/// [`HOT_FRAMES`]; it still becomes hot when the hash finds a change the
/// guard did not see. The world's load brings thousands of new textures,
/// and hashing all of them every frame held the texture pass at 40.8 ms a
/// frame for seconds after it upstream (4.5 ms cold; 22.6 -> 27.8 fps in
/// seconds 1-5, 29+ fps after 1 s instead of 6; RTX 5070 Ti + 5900X,
/// Series X). From trustno1-coder/VIctory-NVIDIA PR #4509 (paales,
/// 5b72568f), via ByBogdy/victory-bogdy 4e1be9a884, which removes the hot
/// start; kept behind a switch because the hot start was added for the boot
/// screen's textures written through another view (the six-star screen).
fn cold_start() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_COLD_START").is_some_and(|v| v == "1"))
}

/// The frame until which a guarded texture first checked at `frame` is hot:
/// [`HOT_FRAMES`] on, or (`cold`) none (never 0, which means "not checked").
fn start_hot_until(frame: u64, cold: bool) -> u64 {
    if cold { frame.max(1) } else { frame + HOT_FRAMES }
}

#[cfg(test)]
mod cold_start_tests {
    use super::*;

    /// From ByBogdy/victory-bogdy 4e1be9a884.
    #[test]
    fn a_new_texture_is_hot_unless_it_starts_cold() {
        assert_eq!(start_hot_until(100, false), 100 + HOT_FRAMES);
        // Cold: not hot at its own frame (hot means frame < hot_until).
        let until = start_hot_until(100, true);
        assert!(100 >= until && until != 0);
        assert_eq!(start_hot_until(0, true), 1);
    }
}

// SAFETY: the staging mapping is written only at submission, under
// `last`'s lock; the title memory is only read.
unsafe impl Send for Staging {}
// SAFETY: as above.
unsafe impl Sync for Staging {}

/// The memory a texture's staging buffer lies in: a buffer of its own, or a
/// piece of a block of the staging pool (`crate::pool::staging`), back in the
/// pool with the last holder. Counted in `STAGED[1]` while it lives.
struct Bytes {
    /// A buffer of its own, or the block the piece is part of.
    buffer: ID3D12Resource,
    /// Where in `buffer` it begins (the footprints count from there).
    base: u64,
    /// Back in the pool with the last list that names it.
    _piece: Option<crate::pool::StagingPiece>,
    data: *mut u8,
    len: u64,
}

// SAFETY: as for [`Staging`]: the mapping is written only by detiling, under
// the texture's `last` lock; the buffer is named only in list calls.
unsafe impl Send for Bytes {}
// SAFETY: as above.
unsafe impl Sync for Bytes {}

impl Drop for Bytes {
    fn drop(&mut self) {
        STAGED[1].fetch_sub(self.len, std::sync::atomic::Ordering::Relaxed);
    }
}

/// `total` bytes of upload memory for the staging buffer of a texture: a
/// piece of the staging pool, else (but not for a texture picked by index
/// while the staging may not grow, nor past a full pool but for a bake's
/// own source) a buffer of its own named by `name`. As a staging buffer was
/// always made; [`staging`] and [`Staging::bytes_to_fill`] use it.
fn staging_bytes(host: &crate::host::Host, total: u64, name: impl FnOnce(bool) -> String) -> Option<Bytes> {
    let (piece, buffer, base, data) = match crate::pool::staging(host, total) {
        Ok((piece, buffer, base, data)) => (Some(piece), buffer, base, data),
        // The pool holds all the staging it may (`VICTORY_STAGING_MB`): the
        // texture waits for a piece to come back (noted as put off, it stays
        // due). A buffer of its own would be the same bytes outside the cap:
        // on a 16 GB PC those filled the PC's memory the card shares.
        Err(crate::pool::Staging::Full) if !bake_source_buffer(total) => return None,
        Err(why) => {
            if why == crate::pool::Staging::Full {
                // (A bake's own source: not put off, a buffer of its own.)
                let _ = crate::residency::take_staging_deferred();
            }
            // (`VICTORY_RESIDENCY=1`: no buffer of its own for a texture
            // picked by index while commit is short; it stays due.)
            let speculative = PICKING.get().is_some() && !BAKING.get();
            if crate::residency::upload_refused()
                || (speculative && !crate::residency::allow_staging_growth(false))
            {
                crate::residency::note_staging_deferred();
                return None;
            }
            // In the card's memory first, as the pool's blocks
            // (`crate::pool::staging_bar`).
            let (buffer, data, card) = crate::pool::staging_memory(host, total)?;
            crate::host::name(&buffer, || name(card));
            (None, buffer, 0, data)
        }
    };
    STAGED[1].fetch_add(total, std::sync::atomic::Ordering::Relaxed);
    Some(Bytes { buffer, base, _piece: piece, data, len: total })
}

/// (Looked up for every texture slot brought up to date, changed when a
/// staging buffer is made or let go: behind a reader-writer lock.)
static STAGING: std::sync::RwLock<Option<HashMap<usize, Arc<Staging>>>> = std::sync::RwLock::new(None);

/// The buffer a texture the host writes is copied through into the texture
/// of a view the title placed in its memory in another format
/// ([`alias`]): every level of every layer as each of the two formats lays
/// it out for a copy (the same bytes: the texels are as wide), the written
/// texture's layout first.
struct Through {
    /// When a copy through it was last recorded (`crate::host::moment`).
    used: std::sync::atomic::AtomicU64,
    bytes: u64,
    /// `None`: copied from texture to texture ([`alias_direct`]).
    buffer: Option<ID3D12Resource>,
    parts: Vec<(
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    )>,
}

impl Through {
    /// Whether it was made for the two textures as they are now
    /// ([`through_fits`]).
    fn fits(&self, written: &D3D12_RESOURCE_DESC, read: &D3D12_RESOURCE_DESC) -> bool {
        through_fits(&self.parts, written, read)
    }
}

/// Levels times layers of a texture of `d` (a volume's slices are one part).
fn alias_parts(d: &D3D12_RESOURCE_DESC) -> u32 {
    let layers = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        1
    } else {
        u32::from(d.DepthOrArraySize)
    };
    u32::from(d.MipLevels) * layers
}

/// One part of a [`Through`]: its layout in the written texture's format,
/// then in the read one's.
type AliasPart = (D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_PLACED_SUBRESOURCE_FOOTPRINT);

/// Whether the layouts `parts` that [`alias`] made once for a view still
/// hold for copies from a written texture of `written` into the view's
/// texture of `read`: as many parts on both sides, each side's format the
/// one its layouts name. From trustno1-coder/VIctory-NVIDIA 2a6376178f
/// (without its buffer check: our alias copies always go through one).
///
/// They were kept by the view alone. The texture the view is read from is
/// the newest the host writes at its memory (`crate::resource::alias_of`):
/// one the title made there later, of the same size, may be of another
/// format of the same width, and its copy into layouts of the first one's
/// format is one the host refuses (the list then does not close,
/// E_INVALIDARG). A view's host copy that has fewer levels than when they
/// were made (kept as the host wrote it, `crate::resource::want_level`)
/// was copied into by parts it does not have, the same way.
fn through_fits(
    parts: &[AliasPart],
    written: &D3D12_RESOURCE_DESC,
    read: &D3D12_RESOURCE_DESC,
) -> bool {
    let Some((w, r)) = parts.first() else { return false };
    parts.len() == alias_parts(written) as usize
        && parts.len() == alias_parts(read) as usize
        && w.Footprint.Format == written.Format
        && r.Footprint.Format == read.Format
}

#[cfg(test)]
mod alias_layout_tests {
    use super::{AliasPart, through_fits};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    fn texture(format: DXGI_FORMAT, levels: u16) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: levels,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        }
    }

    /// The layouts `alias` makes for `written` into `read`: one pair a level.
    fn layouts(written: &D3D12_RESOURCE_DESC, read: &D3D12_RESOURCE_DESC) -> Vec<AliasPart> {
        let part = |d: &D3D12_RESOURCE_DESC, level: u32| D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: d.Format,
                Width: (d.Width >> level) as u32,
                Height: d.Height >> level,
                Depth: 1,
                RowPitch: 1024,
            },
        };
        (0..u32::from(written.MipLevels))
            .map(|level| (part(written, level), part(read, level)))
            .collect()
    }

    /// The layouts of a view's copy hold while its two textures are as
    /// they were made for, and not once the written one is another texture
    /// of another format of the same width (the copy into the old layouts
    /// is one the host refuses at the list's close) or the view's host copy
    /// has fewer levels.
    #[test]
    fn alias_layouts_are_made_again_for_other_textures() {
        let written = texture(DXGI_FORMAT_R32_UINT, 3);
        let read = texture(DXGI_FORMAT_R9G9B9E5_SHAREDEXP, 3);
        let parts = layouts(&written, &read);
        assert!(through_fits(&parts, &written, &read));
        // Another target at the view's memory, of the same size and width.
        let other = texture(DXGI_FORMAT_R16G16_FLOAT, 3);
        assert!(!through_fits(&parts, &other, &read));
        // The same format with another level count, either side.
        let fewer = texture(DXGI_FORMAT_R32_UINT, 2);
        assert!(!through_fits(&parts, &fewer, &read));
        let held = texture(DXGI_FORMAT_R9G9B9E5_SHAREDEXP, 1);
        assert!(!through_fits(&parts, &written, &held));
        assert!(!through_fits(&[], &written, &read));
    }
}

/// Since the start: alias layouts made again because the textures they
/// were made for changed ([`through_fits`]).
static THROUGH_STALE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether [`alias`] copies a pair of formats the host copies between
/// ([`direct_pair`]) from texture to texture (`VICTORY_ALIAS_DIRECT=1`; off:
/// through a buffer, as before). One copy of each part instead of two, three
/// barriers of the buffer fewer, and no buffer of the texture's size on the
/// card for each view. The bits are copied as they are, as through the
/// buffer. Measured upstream: the frame 0.97 ms shorter (RTX 5080, RT off,
/// ~66 aliased reads a frame); mandy 2.6 ms (RTX 4060 Ti). Read once (a
/// view's copy keeps the way it was made with).
// From Lesloo/longroad bd4446256a + d086e66a04 (Lesloo, LONGROAD_ALIAS_DIRECT),
// after ProjectLeonida/mandy 42ff296c (NotRexed).
fn alias_direct() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_ALIAS_DIRECT"))
}

/// Whether the host copies a texture of format `written` into one of format
/// `read` texel for texel, bits unchanged: of the pairs of other formats
/// Direct3D has copied between since 10.1 ("format conversion": R32_UINT or
/// R32_SINT and R9G9B9E5_SHAREDEXP, and others), the one every aliased view
/// of the title's is (R32_UINT written, read as R9G9B9E5).
fn direct_pair(written: i32, read: i32) -> bool {
    const R32_UINT: i32 = 42;
    const R32_SINT: i32 = 43;
    const R9G9B9E5: i32 = 67;
    matches!(written, R32_UINT | R32_SINT) && read == R9G9B9E5
}

/// Since the start: [`alias`] copies from texture to texture
/// ([`alias_direct`]), and through a buffer.
static ALIAS_COPIES: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Counts an [`alias`] copy, `direct` or not, and logs the counts now and
/// then.
fn alias_counted(direct: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    ALIAS_COPIES[usize::from(!direct)].fetch_add(1, Relaxed);
    let all = ALIAS_COPIES[0].load(Relaxed) + ALIAS_COPIES[1].load(Relaxed);
    if all == 1 || all.is_multiple_of(20_000) {
        tracing::info!(
            "aliased views' copies since the start: {} from texture to texture (VICTORY_ALIAS_DIRECT={}), {} through a buffer",
            ALIAS_COPIES[0].load(Relaxed),
            u8::from(alias_direct()),
            ALIAS_COPIES[1].load(Relaxed)
        );
    }
}

#[cfg(test)]
mod alias_direct_tests {
    /// `VICTORY_ALIAS_DIRECT` (from Lesloo/longroad bd4446256a): only a
    /// 32-bit integer texture read as R9G9B9E5 is copied from texture to
    /// texture; any other pair keeps its buffer.
    #[test]
    fn only_r32_integers_read_as_shared_exponent_are_copied_directly() {
        use super::direct_pair;
        assert!(direct_pair(42, 67));
        assert!(direct_pair(43, 67));
        assert!(!direct_pair(67, 42));
        assert!(!direct_pair(42, 42));
        assert!(!direct_pair(41, 67));
        assert!(!direct_pair(42, 28));
    }

    /// On this card: an R32_UINT texture copied into an R9G9B9E5 one from
    /// texture to texture, as `alias` does with the switch, keeps every bit
    /// (read back in the R9G9B9E5 layout, as the buffer would have).
    #[test]
    fn a_direct_copy_keeps_the_bits() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        let Some(host) = crate::host::host() else { return };
        let (side, pitch) = (64u32, 256u32);
        let bytes = u64::from(pitch * side);
        let texture = |format: DXGI_FORMAT| {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(side),
                Height: side,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation.
            unsafe {
                host.device
                    .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut made)
                    .unwrap();
            }
            made.unwrap()
        };
        let (written, read) = (texture(DXGI_FORMAT_R32_UINT), texture(DXGI_FORMAT_R9G9B9E5_SHAREDEXP));
        let (upload, data) = host.upload_buffer(bytes).unwrap();
        let expected: Vec<u8> = (0..bytes as usize).map(|i| (i * 31 + i / 256 * 7 + 5) as u8).collect();
        // SAFETY: the mapping spans `bytes`.
        unsafe { std::ptr::copy_nonoverlapping(expected.as_ptr(), data, expected.len()) };
        let back = host.read_back_buffer(bytes).unwrap();
        let rows = |buffer: &ID3D12Resource, format: DXGI_FORMAT| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: format, Width: side, Height: side, Depth: 1, RowPitch: pitch },
                },
            },
        };
        let part = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let list = host.new_list().unwrap();
        list.close();
        list.reset();
        let (dest, source) = (D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
        // SAFETY: an open list and live resources in the states named.
        unsafe {
            list.list.CopyTextureRegion(&part(&written), 0, 0, 0, &rows(&upload, DXGI_FORMAT_R32_UINT), None);
            list.list.ResourceBarrier(&[crate::host::transition(&written, dest, source)]);
            list.list.CopyTextureRegion(&part(&read), 0, 0, 0, &part(&written), None);
            list.list.ResourceBarrier(&[crate::host::transition(&read, dest, source)]);
            list.list.CopyTextureRegion(&rows(&back, DXGI_FORMAT_R9G9B9E5_SHAREDEXP), 0, 0, 0, &part(&read), None);
        }
        list.close();
        host.execute(&[&list]);
        let mut seen = std::ptr::null_mut();
        // SAFETY: the list has run; the mapping spans `bytes`.
        unsafe {
            back.Map(0, None, Some(&mut seen)).unwrap();
            let got = std::slice::from_raw_parts(seen.cast::<u8>(), bytes as usize);
            assert!(got == expected.as_slice(), "the bits through a direct copy");
            back.Unmap(0, None);
        }
    }
}

/// The most levels times layers [`alias`] copies (a cube of nine levels).
const ALIAS_PARTS: u32 = 54;

// SAFETY: a device-local buffer only lists record copies with.
unsafe impl Send for Through {}
// SAFETY: as above.
unsafe impl Sync for Through {}

/// The copy buffers of [`alias`], by the placed view's texture.
static THROUGH: Mutex<Option<HashMap<usize, Arc<Through>>>> = Mutex::new(None);

/// Lets go of the buffers of [`alias`] no copy was recorded through for a
/// while (`crate::trim::trim_idle`); the next copy makes one again. 59 of
/// them held 257 MB of the card's memory upstream, one for each view ever
/// read so. (From ReTerryDavis/ReVIctory a64e9586c.)
pub(crate) fn trim_through() {
    use std::sync::atomic::Ordering::Relaxed;
    if !crate::trim::trim_idle() {
        return;
    }
    let gone: Vec<Arc<Through>> = {
        let mut map = THROUGH.lock().unwrap_or_else(|e| e.into_inner());
        let Some(map) = map.as_mut() else { return };
        // (Held by the table alone: no thread is recording a copy through it;
        // the lists that have hold its buffer.)
        let idle: Vec<usize> = map
            .iter()
            .filter(|(_, t)| {
                Arc::strong_count(t) == 1 && crate::host::long_ago(t.used.load(Relaxed), crate::trim::TRIM_AFTER_MS, 60)
            })
            .map(|(&placed, _)| placed)
            .collect();
        idle.iter().filter_map(|placed| map.remove(placed)).collect()
    };
    for through in gone {
        crate::trim::TRIMMED[0].fetch_add(through.bytes, Relaxed);
        crate::host::retire(through);
    }
}

/// Brings `placed`, the texture of a view the title placed in the memory
/// of `source` in another format (`crate::resource::alias_of`), up to date
/// with what the host wrote to `source`: the texels of every level and
/// layer are copied as they are, through a buffer (the host copies between
/// two formats of one texel width in no other way), or from texture to
/// texture for the pair the host copies between (`VICTORY_ALIAS_DIRECT`). Recorded the first time
/// the list reads the view
/// and again whenever the list used `source` in another way since (wrote
/// it, or read it itself). Leaves `placed` in the copy destination state,
/// as [`upload`] does. False if the copy cannot be made: the caller fills
/// the texture from title memory, as before.
pub(crate) fn alias(list: &HostList, placed: This, source: This) -> bool {
    const COPY_DEST: u32 = 0x400;
    const COPY_SOURCE: u32 = 0x800;
    // (All of its levels: the copy is level by level.)
    crate::resource::want_level(placed, 0);
    let (Some(to), Some(from)) = (
        crate::resource::host_resource(placed),
        crate::resource::host_resource(source),
    ) else {
        return false;
    };
    let Some(host) = host() else { return false };
    // SAFETY: live textures.
    let (of_from, of_to) = unsafe { (from.GetDesc(), to.GetDesc()) };
    let through = {
        let mut map = THROUGH.lock().unwrap_or_else(|e| e.into_inner());
        let map = map.get_or_insert_with(HashMap::new);
        // Made for these two textures as they are, or made again
        // ([`through_fits`]; `VICTORY_ALIAS_REMAKE=0`: kept as before).
        let stale = match map.get(&(placed as usize)) {
            Some(through) if !crate::toggled!("VICTORY_ALIAS_REMAKE") || through.fits(&of_from, &of_to) => None,
            Some(_) => map.remove(&(placed as usize)),
            None => None,
        };
        if let Some(stale) = stale {
            let n = THROUGH_STALE.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                let formats = |(w, r): &AliasPart| (w.Footprint.Format.0, r.Footprint.Format.0);
                tracing::info!(
                    times = n,
                    view = ?placed,
                    texture = ?source,
                    parts = stale.parts.len(),
                    made_for = ?stale.parts.first().map(formats),
                    formats_now = ?(of_from.Format.0, of_to.Format.0),
                    parts_now = ?(alias_parts(&of_from), alias_parts(&of_to)),
                    "an alias copy's layouts were made for other textures: made again"
                );
            }
        }
        match map.get(&(placed as usize)) {
            Some(through) => through.clone(),
            None => {
                let parts = alias_parts(&of_from);
                if parts == 0 || parts > ALIAS_PARTS || parts != alias_parts(&of_to) {
                    return false;
                }
                let mut rows = [(); 2]
                    .map(|()| vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); parts as usize]);
                let mut bytes = [0u64; 2];
                // SAFETY: plain queries; the out pointers are ours and
                // hold `parts` layouts each.
                unsafe {
                    host.device.GetCopyableFootprints(
                        &of_from,
                        0,
                        parts,
                        0,
                        Some(rows[0].as_mut_ptr()),
                        None,
                        None,
                        Some(&mut bytes[0]),
                    );
                    host.device.GetCopyableFootprints(
                        &of_to,
                        0,
                        parts,
                        0,
                        Some(rows[1].as_mut_ptr()),
                        None,
                        None,
                        Some(&mut bytes[1]),
                    );
                }
                let alike = rows[0].iter().zip(&rows[1]).all(|(a, b)| {
                    let (fa, fb) = (a.Footprint, b.Footprint);
                    a.Offset == b.Offset
                        && (fa.Width, fa.Height, fa.Depth, fa.RowPitch)
                            == (fb.Width, fb.Height, fb.Depth, fb.RowPitch)
                });
                if bytes[0] == 0 || bytes[0] != bytes[1] || !alike {
                    return false;
                }
                // (A pair the host copies between needs none, `alias_direct`.)
                let direct = alias_direct() && direct_pair(of_from.Format.0, of_to.Format.0);
                let buffer = if direct {
                    None
                } else {
                    let Some(buffer) = host.uav_buffer(bytes[0]) else {
                        return false;
                    };
                    crate::host::name(&buffer, || {
                        format!(
                            "alias copy {}x{} f{} to f{}",
                            of_from.Width, of_from.Height, of_from.Format.0, of_to.Format.0
                        )
                    });
                    Some(buffer)
                };
                tracing::info!(
                    view = ?placed,
                    texture = ?source,
                    width = of_from.Width,
                    height = of_from.Height,
                    parts,
                    written_as = of_from.Format.0,
                    read_as = of_to.Format.0,
                    direct,
                    "a view placed in the memory of a texture the host writes, in another format: read from that texture by a copy on the host"
                );
                let [of_written, of_read] = rows;
                let through = Arc::new(Through {
                    used: std::sync::atomic::AtomicU64::new(0),
                    bytes: if direct { 0 } else { bytes[0] },
                    buffer,
                    parts: of_written.into_iter().zip(of_read).collect(),
                });
                map.insert(placed as usize, through.clone());
                through
            }
        }
    };
    through.used.store(crate::host::moment(), std::sync::atomic::Ordering::Relaxed);
    let first = list.first_use(placed as usize);
    // From fxceless/VIctory 19a45d192 (fork PR #1241): an upload of this
    // view from title memory earlier in the list has taken its first use,
    // and with no change of the source's state the copy was skipped: the
    // shader read the uploaded bytes (a light buffer written as R32_UINT
    // and read as R9G9B9E5 read back zero). Only a copy from the same
    // card-written source satisfies the read: the list remembers the last
    // source copied into each view (`VICTORY_ALIAS_RECOPY=0` for before).
    let first = if crate::toggled!("VICTORY_ALIAS_RECOPY") {
        list.alias_source_changed(to, from)
    } else {
        first
    };
    // The source's first use in the list records nothing (its prelude
    // brings it to the state); a use in another way since the last copy
    // shows as a change of state.
    let before = list.transition(source, COPY_SOURCE).map(|(texture, before)| {
        let state = crate::host::legal_state(texture, COPY_SOURCE);
        let barrier = crate::host::transition(
            texture,
            D3D12_RESOURCE_STATES(before as i32),
            D3D12_RESOURCE_STATES(state as i32),
        );
        // SAFETY: an open list and a live texture.
        unsafe { list.list.ResourceBarrier(&[barrier]) };
        before
    });
    if !first && before.is_none() {
        return true;
    }
    card_writes(list, placed, to, None);
    crate::list::ensure_state(list, placed, COPY_DEST);
    let part = |texture: &ID3D12Resource, index: usize| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index as u32,
        },
    };
    list.prof_own(crate::host::gpuprof::Own::TextureCopy);
    let Some(buffer) = &through.buffer else {
        // From texture to texture (`alias_direct`): the two have the same
        // parts of the same sizes, and the host copies between their formats.
        #[cfg(feature = "diagnostics")]
        list.note_op(|| format!("alias copy (direct) of {source:?} into {placed:?}"));
        // SAFETY: an open list and live textures, the source in the copy
        // source state and the view's in the copy destination state.
        unsafe {
            for index in 0..through.parts.len() {
                list.list.CopyTextureRegion(&part(to, index), 0, 0, 0, &part(from, index), None);
            }
        }
        alias_counted(true);
        return alias_copied(list, source, before);
    };
    alias_counted(false);
    let rows = |row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *row,
        },
    };
    let (common, read, written) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    #[cfg(feature = "diagnostics")]
    list.note_op(|| format!("alias copy of {source:?} into {placed:?}"));
    // SAFETY: an open list and live resources; the buffer is as big as
    // the footprints and rests in the common state between copies.
    unsafe {
        list.list
            .ResourceBarrier(&[crate::host::transition(buffer, common, written)]);
        for (index, (of_written, _)) in through.parts.iter().enumerate() {
            list.list
                .CopyTextureRegion(&rows(of_written), 0, 0, 0, &part(from, index), None);
        }
        list.list
            .ResourceBarrier(&[crate::host::transition(buffer, written, read)]);
        for (index, (_, of_read)) in through.parts.iter().enumerate() {
            list.list
                .CopyTextureRegion(&part(to, index), 0, 0, 0, &rows(of_read), None);
        }
        list.list
            .ResourceBarrier(&[crate::host::transition(buffer, read, common)]);
    }
    list.keep(buffer);
    alias_copied(list, source, before)
}

/// The end of [`alias`], its copy recorded: `before`, the state the list
/// had `source` in.
fn alias_copied(list: &HostList, source: This, before: Option<u32>) -> bool {
    const TARGET_OR_UNORDERED: u32 = 0x4 | 0x8;
    // A draw that also writes the source (a view of it handled before
    // this one) needs it in that state again; the next read of the alias
    // then copies once more, as it must after a write.
    if let Some(before) = before
        && before & TARGET_OR_UNORDERED != 0
    {
        crate::list::ensure_state(list, source, before);
    }
    true
}

/// Whether a texture refresh that finds the runtime remapping title memory
/// goes on without waiting for it (`VICTORY_TEXTURE_NO_WAIT=1`; off by
/// default).
///
/// A texture whose memory is all mapped is read in place, under a lock
/// the runtime takes alone while it changes a mapping
/// (`crate::watch::title_memory_reading`), so that no page goes away under
/// the read. While the world streams in the runtime remaps all the time,
/// and each of the frame's 150-360 refreshes waited for it: runs 99-101
/// have 4, 15 and 16 frame lines with over 300 ms of "textures", up to
/// 3,708 ms, and on every one of them the wait for this lock is the whole
/// of it (1,345 of 1,381 ms; 3,630 of 3,708; the write-watch askings 3-12
/// ms, the texture's own lock 0).
///
/// With the switch the refresh asks for the lock without waiting. If the
/// runtime has it, the texture is read through the kernel instead, which
/// needs no lock: it fails if a page is not there, and then the texture is
/// left as it is and read at its next refresh, a frame later. A read
/// through the kernel costs about 0.6 ms a megabyte against 0.3 in place.
///
/// What changes for the picture: a texture that arrives while the runtime
/// is remapping may show a frame later. A staging buffer that holds nothing
/// yet is filled with what is there all the same ([`fill_unlocked`]): a list
/// has recorded the upload from it by then.
fn no_wait() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_NO_WAIT").is_some_and(|v| v == "1"))
}

/// Whether a refresh that does not wait ([`no_wait`]) and finds a page
/// missing fills a staging buffer that was never filled from the pages that
/// are there (`VICTORY_TEXTURE_FILL=0`: it was left as it was made).
///
/// Left for the next refresh, it was uploaded as it was: the upload is
/// recorded before the refresh, and a texture picked by index has no next
/// refresh (its staging buffer goes with the upload). A texture the title
/// holds only the smaller levels of is never all there, so whenever the
/// runtime was remapping at that moment, its levels became zeros on the
/// card, good ones too: of 16,135 textures a recorded frame's slots show,
/// 2,382 had zeros in the first level shown; 137 of that frame's 787 repeated
/// uploads put zeros over a filled level (run pic1-1; 68,700 refreshes left
/// in the 150 s of world of run play1).
fn fill_unlocked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_FILL").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line, with [`no_wait`]: refreshes that read
/// through the kernel because title memory was being remapped, and those
/// left for the next refresh because a page was not there; staging buffers
/// filled from the pages there ([`fill_unlocked`]), and of them those that
/// got less than was mapped (their slots are looked at again).
pub(crate) static UNLOCKED: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Since the last frame-rate line, of texture refreshes on every thread, in
/// microseconds: waiting for the texture's own lock (another thread is
/// refreshing the same texture), asking the write watch and the guards,
/// waiting for title memory to hold still (the lock the runtime takes
/// alone while it remaps, `crate::watch::title_memory_reading`), and the
/// refreshes in all.
///
/// While the world streams in, the frame line's "textures" is seconds a
/// frame in some runs and tenths in others for the same megabytes (2,566
/// ms for 110 MB in run 93, 314 ms for 132 MB in run 91; before these
/// counters, runs 81, 83, 85 and 94 each had lines of 1.5-2.9 s), and the
/// submitting thread is not running while it lasts (run 93: 240-310 ms of
/// its own time a frame beside 1,100-1,800 ms of "textures"): it waits.
/// These say for what.
pub(crate) static REFRESH_WAITS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// `f`'s result, its time added to [`REFRESH_WAITS`]' place `slot`.
fn waited<T>(slot: usize, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let out = f();
    REFRESH_WAITS[slot].fetch_add(started.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    out
}

thread_local! {
    /// Room to read a texture's memory into: one buffer per submitting
    /// thread. Each texture kept its own, a second copy in memory of every
    /// write-watched or partly mapped texture ever sampled, for the run.
    static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Calls `f` with `size` bytes of this thread's read buffer (their
/// contents are whatever the last texture left).
fn with_read<R>(size: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
    READ.with(|read| {
        let mut read = read.borrow_mut();
        if read.len() < size {
            read.resize(size, 0);
        }
        f(&mut read[..size])
    })
}

/// Whether a texture all of whose memory is mapped is read through the
/// kernel's copy instead of in place (`VICTORY_TEXTURE_COPY=1`; off by
/// default). Round 3 of the memory work read every such texture that way
/// to be safe from pages taken away under the read; it cost 0.6 ms per MB
/// against 0.3 in place (90-105 ms a frame while the world streams in, runs
/// 72 and 73, against 20-40), and both runs with it lost the graphics
/// device, for a reason not found. The read in place is safe now for
/// another reason (`crate::watch::title_memory_reading`); this switch is
/// left to tell whether the copy was what lost the device.
fn through_copy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_COPY").is_some_and(|v| v == "1"))
}

/// Calls `f` with the `size` bytes of title memory at `memory`, read
/// through the kernel into this thread's read buffer; pages that are not
/// there read as zeros. The bytes are those a read in place would see.
fn with_title<R>(memory: *const u8, size: usize, f: impl FnOnce(&[u8]) -> R) -> R {
    with_read(size, |read| {
        crate::host::copy_mapped(read.as_mut_ptr(), memory, size, false);
        f(read)
    })
}

/// Staging buffers alive (also those only a list still holds) and their
/// bytes.
static STAGED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The bytes of staging buffers alive ([`crate::residency`]).
pub(crate) fn live_staging_bytes() -> u64 {
    STAGED[1].load(std::sync::atomic::Ordering::Relaxed)
}

impl Drop for Staging {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        STAGED[0].fetch_sub(1, Relaxed);
        // (`STAGED[1]`: by its [`Bytes`], when they go.)
    }
}

/// For the memory line: staging buffers alive, their bytes, and how many
/// of them their texture still has (the others wait for a list's reset).
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 3] {
    use std::sync::atomic::Ordering::Relaxed;
    let kept = crate::lockstat::read(crate::lockstat::L::Staging, &STAGING)
        .as_ref()
        .map_or(0, |map| map.len() as u64);
    [STAGED[0].load(Relaxed), STAGED[1].load(Relaxed), kept]
}

/// Staging buffers let go as idle since the start, and their bytes.
static LET_GO: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// For the memory line: staging buffers let go as idle, and their bytes.
#[cfg(feature = "diagnostics")]
pub(crate) fn let_go() -> [u64; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    [LET_GO[0].load(Relaxed), LET_GO[1].load(Relaxed)]
}

/// Lets go of the staging buffers no list recorded a use of for `IDLE_MS`
/// and `IDLE_FRAMES` frames and no list holds: a staging buffer is system memory the size of its
/// texture, kept so that an unchanged texture is not uploaded again, and
/// those of textures no longer sampled were kept for the run (2,246 of
/// them, 2.1 GB, at the end of run 24). The next list that samples such a
/// texture makes a staging buffer anew, detiles and uploads once more.
/// Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    use std::sync::atomic::Ordering::Relaxed;
    const IDLE_FRAMES: u64 = 4;
    let mut map = crate::lockstat::write(crate::lockstat::L::Staging, &STAGING);
    let Some(map) = map.as_mut() else {
        return;
    };
    if map.is_empty() {
        return;
    }
    let idle_ms = crate::host::ram_idle_ms(crate::host::available_ram()); // From ReTerryDavis/ReVIctory e997ca9ce
    // With the staging pool at its cap (`crate::pool::staging_full_lately`)
    // textures wait for its pieces: those of idle staging buffers come back
    // after a second, not after the 2-300 s kept otherwise.
    let idle_ms = if crate::pool::staging_full_lately() { idle_ms.min(1000) } else { idle_ms };
    // A list that recorded an upload or a check holds the staging until it
    // is reset: one only the table holds is named by no list, recorded or
    // running.
    let (mut went, mut bytes) = (0u64, 0u64);
    // (`VICTORY_SWEEP_RELEASE_ASIDE`: those let go are released on a thread
    // of their own, `crate::host::release_aside`.)
    let aside = crate::host::release_aside::active();
    let mut gone = Vec::new();
    // (`VICTORY_STAGING_FREE`: the bytes of staging buffers kept go once
    // their host copy holds them, [`after_upload`].)
    let early = after_upload::on();
    let (mut emptied, mut emptied_bytes) = (0u64, 0u64);
    map.retain(|_, s| {
        let alone = Arc::strong_count(s) == 1;
        let keep = !alone || !crate::host::long_ago(s.used.load(Relaxed), idle_ms, IDLE_FRAMES);
        if !keep {
            let held = s.held_bytes();
            LET_GO[0].fetch_add(1, Relaxed);
            LET_GO[1].fetch_add(held, Relaxed);
            went += 1;
            bytes += held;
            if aside {
                gone.push(Arc::clone(s));
            }
        } else if early
            && alone
            && let Some(len) = s.let_go_bytes()
        {
            emptied += 1;
            emptied_bytes += len;
        }
        keep
    });
    if early {
        after_upload::swept(emptied, emptied_bytes);
    } else {
        after_upload::line_only();
    }
    if !gone.is_empty() {
        crate::host::release_aside::release(gone);
    }
    if went > 0 {
        crate::host::trail(|| format!("sweep: {went} staging buffers of textures let go ({} KiB), held by no list", bytes >> 10));
    }
}

/// Textures the host GPU wrote by a copy or resolve: their contents are on
/// the host, not in title memory, which stays as it was.
/// (Asked for every texture slot brought up to date: behind a
/// reader-writer lock.)
/// (`VICTORY_THIN_LEAN`: its readers on locks of their own, `crate::sharded`:
/// every shader view of a texture on every draw looks.)
static HOST_WRITTEN: crate::sharded::Sharded<Option<std::collections::HashSet<usize>>> = crate::sharded::Sharded::new(None);

/// A host copy or resolve writes `resource`.
pub(crate) fn host_written(resource: This) {
    let new = {
        let mut set = crate::lockstat::write_sharded(crate::lockstat::L::HostWritten, &HOST_WRITTEN);
        set.get_or_insert_with(Default::default).insert(resource as usize)
    };
    // Diagnostics (run 177): where its title memory is, for placed views
    // the title reads that memory through ([`placed_in_host_written`]).
    if new && let Some((at, desc)) = crate::resource::texture_memory(resource) {
        // SAFETY: 56 bytes in the description's layout.
        let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
        let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
        if !at.is_null() && bytes > 0 {
            HOST_WRITTEN_AT
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(at as u64, (bytes, words[4], words[6], words[7], words[8], resource as usize, heir_key(&words)));
        }
    }
}

/// A description as words without the filler of its layout (words 1 and
/// 13, as `crate::resource::texture_at` keys placed textures): what two
/// textures alike share.
fn heir_key(words: &[u32; 14]) -> [u32; 14] {
    let mut key = *words;
    key[1] = 0;
    key[13] = 0;
    key
}

/// Whether a texture made over one the host copied into, at its address
/// with its description, takes that one's texels from its host copy
/// instead of title memory ([`made_over`]; on unless
/// `VICTORY_GPU_WRITE_INHERIT=0`: filled from title memory, as before).
// From xcl-dev/xcl 0b985d7e0
pub(crate) fn gpu_write_inherit() -> bool {
    crate::toggled!("VICTORY_GPU_WRITE_INHERIT")
}

/// Textures made over a live texture the host copied into, at its address
/// with its description ([`made_over`]), whose host copy has not taken that
/// one's texels yet: the old texture and the address, by the new texture.
static HEIRS: Mutex<Option<HashMap<usize, (usize, u64)>>> = Mutex::new(None);

/// Whether [`HEIRS`] may hold an entry: set (with the table held) before one
/// goes in, cleared (with it held) when it is found empty. With
/// `VICTORY_THIN_LEAN` ([`crate::list::lean`]) a look for a texture is not
/// made, nor the table's lock taken, while it is clear: the table is empty
/// nearly always, and every shader view of a texture on every draw looked.
/// Exact: a texture goes in when it is made ([`made_over`]), before any list
/// can name it, so a look that finds the flag clear finds no entry of its.
static HEIRS_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether a look in [`HEIRS`] can find nothing, without taking its lock.
fn no_heirs() -> bool {
    crate::list::lean() && !HEIRS_ANY.load(std::sync::atomic::Ordering::Acquire)
}

/// Since the start: textures made over one the host copied into
/// ([`made_over`]), of them those that took its texels ([`inherit`]), and
/// those filled from title memory after all (the old one gone, or its host
/// copy unlike or without the levels).
pub(crate) static INHERITED: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The table of [`HOST_WRITTEN_AT`].
type WrittenAt = std::collections::BTreeMap<u64, (u64, u32, u32, u32, u32, usize, [u32; 14])>;

/// The texture the host copied into that lies at `address` in `map` with
/// the description `key` ([`heir_key`]), if it is another than `resource`.
fn written_alike(map: &WrittenAt, address: u64, key: &[u32; 14], resource: usize) -> Option<usize> {
    map.get(&address).filter(|d| d.6 == *key && d.5 != resource).map(|d| d.5)
}

/// The title made texture `resource` (description `words`) at `address`.
/// One the host copied into lies there with the same description and is
/// alive: on the console the new one shows that memory, which holds what
/// the copy wrote. Here the copy wrote the old texture's host copy (and
/// title memory only by the copy back, `crate::texback`, which leaves out
/// host copies of a later level and memory the title changed or remapped
/// since), and the new one was filled from title memory: what lay there
/// before the copy. With [`gpu_write_inherit`] its first upload takes the
/// old texture's host copy instead ([`inherit`]), and it counts as copied
/// into from then on. Said now and then (also with the switch off).
///
/// The risk (as upstream's): a title that puts new texels in the memory
/// while the old texture lives gets the old ones in the new texture.
// From xcl-dev/xcl 0b985d7e0 (adapted: there both textures share video
// memory; here the new host copy is given the old one's levels by a copy).
pub(crate) fn made_over(resource: usize, address: u64, words: &[u32; 14]) {
    use std::sync::atomic::Ordering::Relaxed;
    if address == 0 {
        return;
    }
    let key = heir_key(words);
    let old = {
        let map = HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner());
        written_alike(&map, address, &key, resource)
    };
    let Some(old) = old else { return };
    let inherit = gpu_write_inherit();
    if inherit {
        let mut heirs = HEIRS.lock().unwrap_or_else(|e| e.into_inner());
        HEIRS_ANY.store(true, std::sync::atomic::Ordering::Release);
        heirs.get_or_insert_with(HashMap::new).insert(resource, (old, address));
    }
    let n = INHERITED[0].fetch_add(1, Relaxed) + 1;
    if n <= 8 || n.is_power_of_two() {
        let what = if inherit {
            "takes its texels from that one's host copy (VICTORY_GPU_WRITE_INHERIT=0 reads the memory)"
        } else {
            "reads the memory (VICTORY_GPU_WRITE_INHERIT=1 takes that one's texels)"
        };
        tracing::info!(
            n,
            address = format_args!("{address:#x}"),
            width = words[4],
            height = words[6],
            format = words[8],
            taken = INHERITED[1].load(Relaxed),
            from_memory_after_all = INHERITED[2].load(Relaxed),
            "a texture made over one the host copied into, with its description, {what}"
        );
    }
}

/// Whether `resource` waits to take the texels of a texture the host copied
/// into ([`made_over`]).
pub(crate) fn heir(resource: usize) -> bool {
    if no_heirs() {
        return false;
    }
    HEIRS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|heirs| heirs.contains_key(&resource))
}

/// For [`upload_from`]: if `resource` was made over a texture the host
/// copied into ([`made_over`]), records the copy of that one's host copy
/// into its own, level by level, and it counts as copied into from then on
/// ([`host_written`]). Leaves it in the copy destination state, as an
/// upload does. False (it is filled from title memory) if it was not, or
/// the old texture is gone, or its host copy lacks levels the new one has
/// or is unlike it.
fn inherit(list: &HostList, resource: This) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    const COPY_DEST: u32 = 0x400;
    const COPY_SOURCE: u32 = 0x800;
    if no_heirs() {
        return false;
    }
    let taken = {
        let mut heirs = HEIRS.lock().unwrap_or_else(|e| e.into_inner());
        let taken = heirs.as_mut().filter(|h| !h.is_empty()).and_then(|h| h.remove(&(resource as usize)));
        if heirs.as_ref().is_none_or(HashMap::is_empty) {
            HEIRS_ANY.store(false, std::sync::atomic::Ordering::Release);
        }
        taken
    };
    let Some((old, address)) = taken else {
        return false;
    };
    let fell = || {
        INHERITED[2].fetch_add(1, Relaxed);
        false
    };
    // Pinned while its entry is in the table: a texture leaves it
    // (`forget`) before it is freed.
    let held = {
        let map = HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner());
        let there = map.get(&address).is_some_and(|d| d.5 == old);
        if there { crate::resource::pin(old as This) } else { None }
    };
    let Some(_held) = held else { return fell() };
    let (Some(to), Some(from)) = (crate::resource::host_copy(resource), crate::resource::made_copy(old as This)) else {
        return fell();
    };
    // SAFETY: live textures.
    let (d_to, d_from) = unsafe { (to.texture.GetDesc(), from.texture.GetDesc()) };
    let Some(shift) = to.base.checked_sub(from.base) else { return fell() };
    if !alike_from(&d_to, &d_from, shift) {
        return fell();
    }
    let volume = d_to.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let layers = if volume { 1 } else { u32::from(d_to.DepthOrArraySize) };
    let (levels_to, levels_from) = (u32::from(d_to.MipLevels), u32::from(d_from.MipLevels));
    card_writes(list, resource, &to.texture, None);
    let _ = list.first_use(resource as usize);
    crate::list::ensure_state(list, old as This, COPY_SOURCE);
    crate::list::ensure_state(list, resource, COPY_DEST);
    let part = |texture: &ID3D12Resource, index: u32| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: index },
    };
    list.prof_own(crate::host::gpuprof::Own::TextureCopy);
    #[cfg(feature = "diagnostics")]
    list.note_op(|| format!("copy of {old:#x}'s host copy into {resource:?}, made over it"));
    for layer in 0..layers {
        for level in 0..levels_to {
            // SAFETY: an open list; both textures are live and held by the
            // list's states, in the copy states, and alike part by part.
            unsafe {
                list.list.CopyTextureRegion(
                    &part(&to.texture, level + layer * levels_to),
                    0,
                    0,
                    0,
                    &part(&from.texture, level + shift + layer * levels_from),
                    None,
                )
            };
        }
    }
    host_written(resource);
    INHERITED[1].fetch_add(1, Relaxed);
    true
}

/// Whether host copy `to` (description) is `from`'s from its level `shift`
/// on: the same format, kind and layers, `from`'s level `shift` the size of
/// `to`'s first, and every level of `to` in `from` ([`inherit`]).
fn alike_from(to: &D3D12_RESOURCE_DESC, from: &D3D12_RESOURCE_DESC, shift: u32) -> bool {
    let smaller = |size: u64| size.checked_shr(shift).unwrap_or(0).max(1);
    let volume = to.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    to.Format == from.Format
        && to.Dimension == from.Dimension
        && to.SampleDesc.Count == from.SampleDesc.Count
        && smaller(from.Width) == to.Width
        && smaller(u64::from(from.Height)) == u64::from(to.Height)
        && if volume {
            smaller(u64::from(from.DepthOrArraySize)) == u64::from(to.DepthOrArraySize)
        } else {
            from.DepthOrArraySize == to.DepthOrArraySize
        }
        && to.MipLevels >= 1
        && u32::from(to.MipLevels) + shift <= u32::from(from.MipLevels)
}

/// Whether a texture the host copied into keeps its host copy when a view
/// asks for a larger level than the copy holds (`crate::resource::want_level`):
/// on unless `VICTORY_GPU_WRITE_STAYS=0` (replaced by an empty copy that
/// nothing fills, as before).
// From xcl-dev/xcl c06cf4191
pub(crate) fn gpu_write_stays() -> bool {
    crate::toggled!("VICTORY_GPU_WRITE_STAYS")
}

/// Host copies of textures the host copied into kept over a view that asked
/// for larger levels ([`gpu_write_stays`]), since the start.
pub(crate) static STAYED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The title memory of textures the host copied into, by address: bytes
/// and description words 4, 6, 7 and 8 (width, height, layers and levels,
/// format), the texture, and its description ([`heir_key`]).
static HOST_WRITTEN_AT: Mutex<WrittenAt> = Mutex::new(std::collections::BTreeMap::new());

/// A texture the title placed at `address` (description words `desc`) was
/// made: says so once if it lies in the memory of a texture the host
/// copied into ([`host_written`]). Its own host copy is filled from title
/// memory, which the copy never reached: the copied texels are on the
/// card in the other texture, where no shader that reads this view finds
/// them.
pub(crate) fn placed_in_host_written(address: u64, desc: &[u32; 14]) {
    // The copy reaches title memory now (`crate::texback`,
    // `VICTORY_COPY_BACK`; from voidopcode/vilocity ee93826c8).
    if crate::texback::copies_back() {
        return;
    }
    let hit = {
        let map = HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner());
        map.range(..=address)
            .next_back()
            .filter(|(at, d)| address < **at + d.0)
            .map(|(at, d)| (*at, *d))
    };
    if let Some((at, (bytes, width, height, layers_levels, format, ..))) = hit {
        static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 200 {
            tracing::warn!(
                view_address = format_args!("{address:#x}"),
                view_offset = address - at,
                view_width = desc[4],
                view_height = desc[6],
                view_layers_levels = format_args!("{:#x}", desc[7]),
                view_format = desc[8],
                copied_address = format_args!("{at:#x}"),
                copied_bytes = bytes,
                copied_width = width,
                copied_height = height,
                copied_layers_levels = format_args!("{layers_levels:#x}"),
                copied_format = format,
                "HERO LEAD: a placed texture view lies in the memory of a texture the host copied into: it is filled from title memory, which the copy never reached"
            );
        }
    }
}

/// Whether the host GPU wrote `resource` by a copy or resolve
/// ([`host_written`]): its host copy cannot be made again from title
/// memory.
pub(crate) fn host_wrote(resource: usize) -> bool {
    crate::lockstat::read_sharded(crate::lockstat::L::HostWritten, &HOST_WRITTEN)
        .as_ref()
        .is_some_and(|set| set.contains(&resource))
}

// From readmet3xt-lab/foxhound 0aab0c58fc, 9210cdf2f8 (port of
// SandBar-developer/VIctory-SandBar e4142045)
/// The title's textures in use (a staging made, not yet released), by where
/// their memory starts: `(start, resource)`, and each resource's start. Kept
/// only with `VICTORY_STREAM_BOUND` (`crate::shadow::stream_bound`). Read on
/// every root view a mesh program streams through, by all recording threads:
/// a read-write lock, written only when a texture comes or goes.
#[allow(clippy::type_complexity)]
static LIVE: std::sync::RwLock<(std::collections::BTreeSet<(usize, usize)>, Option<HashMap<usize, usize>>)> =
    std::sync::RwLock::new((std::collections::BTreeSet::new(), None));

fn live_add(resource: usize, start: usize) {
    if !crate::shadow::stream_bound() {
        return;
    }
    let mut live = LIVE.write().unwrap_or_else(|e| e.into_inner());
    let (set, starts) = &mut *live;
    if let Some(old) = starts.get_or_insert_with(HashMap::new).insert(resource, start) {
        set.remove(&(old, resource));
    }
    set.insert((start, resource));
}

fn live_remove(resource: usize) {
    if !crate::shadow::stream_bound() {
        return;
    }
    let mut live = LIVE.write().unwrap_or_else(|e| e.into_inner());
    let (set, starts) = &mut *live;
    if let Some(start) = starts.as_mut().and_then(|m| m.remove(&resource)) {
        set.remove(&(start, resource));
    }
}

/// The title freed, decommitted, remapped or unmapped `[at, at + len)`:
/// textures whose memory starts there leave the index, though their
/// resources may live on. A texture whose memory is gone ends no stream: one
/// placed there later is added when its staging is made.
pub(crate) fn live_freed(at: usize, len: usize) {
    if !crate::shadow::stream_bound() || len == 0 {
        return;
    }
    let end = at.saturating_add(len);
    let mut live = LIVE.write().unwrap_or_else(|e| e.into_inner());
    let (set, starts) = &mut *live;
    let gone: Vec<(usize, usize)> = set.range((at, 0)..(end, 0)).copied().collect();
    for (start, resource) in gone {
        set.remove(&(start, resource));
        if let Some(m) = starts.as_mut() {
            m.remove(&resource);
        }
    }
}

/// Where the first texture in use whose memory starts above `address` and
/// below `limit` starts: the end of a mesh's vertex stream at `address`,
/// which the title streams in beside its textures
/// (`crate::shadow::find_stream`).
pub(crate) fn next_texture_after(address: usize, limit: usize) -> Option<usize> {
    let live = LIVE.read().unwrap_or_else(|e| e.into_inner());
    next_after(&live.0, address, limit)
}

fn next_after(set: &std::collections::BTreeSet<(usize, usize)>, address: usize, limit: usize) -> Option<usize> {
    set.range((address.saturating_add(1), 0)..).next().map(|&(start, _)| start).filter(|&start| start < limit)
}

/// The title released a resource.
pub(crate) fn forget(resource: usize) {
    live_remove(resource);
    let mut map = crate::lockstat::write(crate::lockstat::L::Staging, &STAGING);
    if let Some(map) = map.as_mut() {
        map.remove(&resource);
    }
    // (Held to the end, as before.)
    let mut set = crate::lockstat::write_sharded(crate::lockstat::L::HostWritten, &HOST_WRITTEN);
    let was_written = set.as_mut().is_some_and(|set| set.remove(&resource));
    // Its memory may be given to other textures now (run 177: most of the
    // "HERO LEAD" lines were views in memory a released texture had held).
    // (`VICTORY_LOCKS_LIGHT=1`: only for a texture the host wrote, the only
    // ones [`host_written`] puts there; else the whole table is walked under
    // its lock at every release.)
    if walk_written_at(was_written, crate::lockstat::light()) {
        HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner()).retain(|_, d| d.5 != resource);
    }
    // Neither an heir any more, nor anything to inherit from ([`made_over`]).
    {
        let mut guard = HEIRS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(heirs) = guard.as_mut()
            && !heirs.is_empty()
        {
            heirs.retain(|&heir, &mut (old, _)| heir != resource && old != resource);
        }
        if guard.as_ref().is_none_or(HashMap::is_empty) {
            HEIRS_ANY.store(false, std::sync::atomic::Ordering::Release);
        }
    }
    let mut through = THROUGH.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(through) = through.as_mut() {
        through.remove(&resource);
    }
}

/// Whether [`forget`] walks [`HOST_WRITTEN_AT`] for a released texture:
/// always, or (`light`) only for one [`HOST_WRITTEN`] held, as only those
/// are put there.
fn walk_written_at(was_written: bool, light: bool) -> bool {
    was_written || !light
}

#[cfg(test)]
mod walk_written_at_tests {
    #[test]
    fn the_table_is_walked_always_without_the_switch_and_for_written_ones_with_it() {
        assert!(super::walk_written_at(false, false));
        assert!(super::walk_written_at(true, false));
        assert!(super::walk_written_at(true, true));
        assert!(!super::walk_written_at(false, true));
    }
}

/// Whether `resource`'s host copy takes its contents from title memory:
/// a texture the host GPU does not render to or write.
pub(crate) fn title_written(texture: &ID3D12Resource) -> bool {
    const TARGET_DEPTH_UNORDERED: i32 = 0x7;
    // SAFETY: a live resource.
    unsafe { texture.GetDesc() }.Flags.0 & TARGET_DEPTH_UNORDERED == 0
}

/// Whether title textures are uploaded on the list's prelude at submission,
/// after their staging buffers are refreshed (Belobug 5d6bd84: no frame of
/// lag when title memory changes, Bink video rings among it, no race with
/// `VICTORY_JOIN_PARTS` / `VICTORY_THIN`; on by default;
/// `VICTORY_PRELUDE_TEXTURES=0`: recorded in the list itself, a frame late
/// for a change found at submission, as before).
pub(crate) fn prelude_textures() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PRELUDE_TEXTURES").is_none_or(|v| v != "0"))
}

/// Records, once per list, the copy of `resource`'s staging buffer into
/// its host copy, and the detiling that refreshes the staging buffer at
/// submission if the memory changed. Leaves the texture in the copy
/// destination state. (With [`prelude_textures`]: registers the staging
/// buffer so that at submission it is refreshed and, if changed or never
/// uploaded, copied into the host texture on the list's prelude.)
pub(crate) fn upload(list: &HostList, resource: This, _texture: &ID3D12Resource) {
    upload_from(list, resource, 0);
}

/// Since the start: staging buffers of their own taken for a bake's sources
/// while the pool was full ([`bake_source_buffer`]), and their bytes.
pub(crate) static BAKE_SOURCE_BUFFERS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether an upload of `bytes` that the staging pool has no piece for
/// (`crate::pool::Staging::Full`) takes a buffer of its own all the same:
/// for a slot a decoration bake picks from ([`BAKE_SOURCE`], only with
/// `VICTORY_BAKE_SOURCES=1`), within `VICTORY_BAKE_SOURCES_MB` (128) a
/// frame.
///
/// On a PC with 16 GB the pool is held to 256 MiB, and while a scene loads
/// every piece of it is out with uploads that have not run: the pass ahead
/// of a bake draw then stopped at its first slot or two (run bf4: every one
/// of the 65 such passes told of ended by staging, 3,500 to 46,000 due slots
/// not reached), and the bake blended what it did not find as nothing. A
/// bake reads a handful of textures; the cap keeps what lies outside the
/// pool small whatever the title asks.
fn bake_source_buffer(bytes: u64) -> bool {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    if !BAKE_SOURCE.get() {
        return false;
    }
    static CAP: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let cap = *CAP.get_or_init(|| {
        std::env::var("VICTORY_BAKE_SOURCES_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(128) << 20
    });
    static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
    static SPENT: AtomicU64 = AtomicU64::new(0);
    let frame = crate::frame::current();
    if FRAME.swap(frame, Relaxed) != frame {
        SPENT.store(0, Relaxed);
    }
    if SPENT.load(Relaxed).saturating_add(bytes) > cap {
        return false;
    }
    SPENT.fetch_add(bytes, Relaxed);
    BAKE_SOURCE_BUFFERS[0].fetch_add(1, Relaxed);
    BAKE_SOURCE_BUFFERS[1].fetch_add(bytes, Relaxed);
    true
}

thread_local! {
    /// The thread records uploads for a draw that bakes from them.
    pub(crate) static BAKING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The thread records the upload of a texture picked by index, of which
    /// that many bytes were found mapped just now (`u64::MAX`: not asked).
    pub(crate) static PICKING: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
    /// While the pass ahead of a bake draw serves a slot the bake itself
    /// picks from (`crate::draw` `bake_sources_on`): its upload does not
    /// wait for the staging pool ([`bake_source_buffer`]).
    pub(crate) static BAKE_SOURCE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether a staging buffer made for one upload of a texture picked by index
/// is filled without asking the write watch and the guards
/// (`VICTORY_TEXTURE_ONCE=0`: with, as before). What they say is for the next
/// refresh, and there is none: the buffer goes with the upload. Asking guards
/// the texture's blocks (a change of protection, under the lock every other
/// refresh wants), and the title's next write there faults to open them.
fn once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_ONCE").is_none_or(|v| v != "0"))
}

/// A 128-bit digest of `bytes`, to tell a texture's memory changed: four
/// lanes of folded multiplications over 64 bytes at a time. (Not a
/// cryptographic one, which took 0.27 ms a megabyte, four times the detiling
/// it was to spare; nobody makes up textures to collide.)
pub(crate) fn digest(bytes: &[u8]) -> Digest {
    const K: [u64; 8] = [
        0xa076_1d64_78bd_642f,
        0xe703_7ed1_a0b4_28db,
        0x8ebc_6af0_9c88_c6e3,
        0x5899_65cc_7537_4cc3,
        0x1d8e_4e27_c47d_124f,
        0xeb44_acca_b455_d165,
        0x9e37_79b9_7f4a_7c15,
        0xc2b2_ae3d_27d4_eb4f,
    ];
    let fold = |a: u64, b: u64| {
        let p = u128::from(a) * u128::from(b);
        p as u64 ^ (p >> 64) as u64
    };
    let word = |b: &[u8]| {
        let mut w = [0; 8];
        w[..b.len()].copy_from_slice(b);
        u64::from_le_bytes(w)
    };
    let mut lanes = [K[0], K[1], K[2], K[3]];
    let mut step = |block: &[u8; 64]| {
        for (i, lane) in lanes.iter_mut().enumerate() {
            let a = word(&block[16 * i..16 * i + 8]);
            let b = word(&block[16 * i + 8..16 * i + 16]);
            // (What went in is added again: a product with a factor of zero
            // forgets neither the lane nor the block.)
            *lane = fold(a ^ K[4 + i], b ^ *lane).wrapping_add(a.rotate_left(23) ^ lane.rotate_left(41)) ^ b;
        }
    };
    let mut blocks = bytes.chunks_exact(64);
    for block in &mut blocks {
        step(block.try_into().unwrap_or(&[0; 64]));
    }
    let rest = blocks.remainder();
    let mut last = [0u8; 64];
    last[..rest.len()].copy_from_slice(rest);
    step(&last);
    let len = bytes.len() as u64;
    let low = fold(lanes[0] ^ K[1], lanes[1] ^ len) ^ fold(lanes[2] ^ K[3], lanes[3] ^ K[5]);
    let high = fold(lanes[0].rotate_left(32) ^ K[6], lanes[2] ^ len) ^ fold(lanes[1].rotate_left(32) ^ K[7], lanes[3] ^ K[2]);
    Digest(u128::from(low) << 64 | u128::from(high))
}

/// See [`digest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Digest(pub(crate) u128);

/// [`upload`] of the levels from `first` on, the ones a view shows: of a
/// texture the title placed there may be no memory of the larger ones, and
/// what lies there is another texture's. (After victory-amd 4436f8f1.)
pub(crate) fn upload_from(list: &HostList, resource: This, first: u32) {
    let first = if crate::resource::held_only() { first } else { 0 };
    // For a slot, of a texture made level by level: from the lowest level
    // the title holds on ([`upload_held`]).
    let first = match PICKING.get() {
        Some(_) if upload_held() => held_first(resource).unwrap_or(first),
        _ => first,
    };
    // Made over a texture the host copied into: that one's texels
    // (`VICTORY_GPU_WRITE_INHERIT`; from xcl-dev/xcl 0b985d7e0).
    if inherit(list, resource) {
        return;
    }
    let host_written = crate::lockstat::read_sharded(crate::lockstat::L::HostWritten, &HOST_WRITTEN)
        .as_ref()
        .is_some_and(|set| set.contains(&(resource as usize)));
    // shortcut: a texture the host copied into keeps the host's contents
    // even if the title later writes its memory too.
    if host_written {
        return;
    }
    // Once a list for each first level; not again for one that the list's
    // upload of larger ones held too.
    if !list.first_use(1 << 63 | (resource as usize) << 4 | first as usize & 15) {
        return;
    }
    if !list.first_use(resource as usize) && staged_from(resource) <= first {
        return;
    }
    let Some(copy) = crate::resource::host_copy(resource) else {
        return;
    };
    let texture = &copy.texture;
    ahead::listed(&copy);
    let Some(staging) = staging(resource, &copy, first) else {
        return;
    };
    use std::sync::atomic::Ordering::Relaxed;
    let picking = PICKING.get();
    if picking.is_none() {
        // A draw samples it through a table: kept and checked from here on.
        staging.once.store(false, Relaxed);
    }
    staging.used.store(crate::host::moment(), Relaxed);
    // Levels on demand: a view of the texture now starts at another
    // level, or another texture now starts inside its span, with no byte
    // of its memory changed. The levels are judged anew: detiled again at
    // this list's submission, and uploaded by this list.
    if staging.on_demand && staging.judgement() != staging.judged() {
        staging.forget();
        staging.dirty.store(true, Relaxed);
    }
    // Levels on demand: the last upload left a held level without tiles
    // (the card had no room, or no heap could be had), and nothing else
    // would record an upload again until the title writes the texture: the
    // level stayed empty, the texture blurred or black. Asked again about
    // once a second, and only when the card has room; the staging buffer
    // still holds the level's bytes.
    if staging.on_demand {
        let since = staging.waiting.load(Relaxed);
        if since != 0 && crate::host::long_ago(since, 1000, 2) {
            if crate::resource::room_lately() {
                staging.waiting.store(0, Relaxed);
                staging.dirty.store(true, Relaxed);
                crate::tiles::STATS[10].fetch_add(1, Relaxed);
            } else {
                staging.waiting.store(crate::host::moment().max(1), Relaxed);
            }
        }
    }
    let prelude = prelude_textures();
    // The host texture has the staging buffer's contents: only the check
    // at submission is left, and what it finds changed the next list that
    // samples the texture uploads (a frame late where every list of the
    // frame was recorded before that check). (With the prelude's uploads
    // the check and the upload are both at submission.)
    if !prelude && staging.uploaded.load(Relaxed) && !staging.dirty.load(Relaxed) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexSkipped, 1);
        list.defer_texture(PreludeUpload { staging, copy, resource: resource as usize, on_demand: None });
        return;
    }
    #[cfg(feature = "diagnostics")]
    if !prelude {
        crate::copystat::add(crate::copystat::C::TexUploads, 1);
    }
    if no_wait() && fill_unlocked() {
        let there = match picking {
            Some(there) if there != u64::MAX => there,
            _ => mapped_bytes(staging.memory, staging.read),
        };
        staging.expected.store(there, Relaxed);
    }
    // At submission `staging.refresh()` runs first (`Batch::refresh_front`
    // or `Batch::refresh_textures`), and only then does
    // `PreludeUpload::finish_refresh` decide whether the list's prelude
    // records the upload (Belobug 5d6bd84).
    if prelude {
        let on_demand = if staging.on_demand { crate::resource::host_tiled(resource) } else { None };
        list.defer_texture(PreludeUpload { staging, copy, resource: resource as usize, on_demand });
        return;
    }
    const COPY_DEST: u32 = 0x400;
    // A texture cut from a block may lie where another did: what the card
    // holds of that one is done with before the first upload into this one.
    // From foxhound cdacce26b / ReVIctory da9a8083d: only one cut from a block.
    if !staging.uploaded.load(Relaxed) && crate::pool::aliasable(texture) {
        let aliasing = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                    pResourceBefore: std::mem::ManuallyDrop::new(None),
                    // SAFETY: a borrowed pointer the barrier never releases.
                    pResourceAfter: unsafe { std::mem::transmute_copy(texture) },
                }),
            },
        };
        // SAFETY: an open list and a live texture.
        unsafe { list.list.barriers(&[aliasing]) };
    }
    crate::list::ensure_state(list, resource, COPY_DEST);
    // A host copy made whole from the store (`crate::texstore`): its larger
    // levels, once, before the ones from title memory.
    let prefill = copy.prefill.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some((levels, bytes)) = prefill {
        match prefill_levels(list, &list.list, &copy, levels, &bytes) {
            Prefill::Done => {
                let texture = resource as usize;
                list.defer_host(move || crate::texlate::whole(texture));
            }
            // No staging for it now: kept for the next upload, not lost (the
            // texture would wait for title memory that may never fill).
            Prefill::Later => {
                copy.prefill.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert((levels, bytes));
            }
            Prefill::Unfit => {}
        }
    }
    // The staging buffer lives as long as `staging`, which the deferred
    // refresh below holds until the list is reset (and its bytes with it:
    // `VICTORY_STAGING_FREE` lets them go only while the table alone holds
    // the staging). Never without bytes here: they go only once uploaded
    // and clean, and come back with the detiling that makes it dirty.
    // (Were they gone all the same: no copy, the check at submission reads
    // the texture again and the next list uploads it.)
    let Some(bytes) = staging.bytes_now() else {
        after_upload::missed(&staging);
        list.defer_texture(PreludeUpload { staging, copy, resource: resource as usize, on_demand: None });
        return;
    };
    list.prof_own(crate::host::gpuprof::Own::TextureUpload);
    for (i, footprint) in staging.footprints.iter().enumerate() {
        #[cfg(feature = "diagnostics")]
        {
            let f = footprint.Footprint;
            // SAFETY: live resources.
            let (gpu, d) = unsafe { (bytes.buffer.GetGPUVirtualAddress(), texture.GetDesc()) };
            let len = u64::from(f.RowPitch) * u64::from(staging.rows[i]) * u64::from(f.Depth);
            list.note_read(
                || {
                    format!(
                        "texture upload {resource:?} ({}x{}x{} f{} mips {}) sub {i} of {} from staging {gpu:#x}+{:#x}: offset {:#x} {}x{}x{} pitch {}",
                        d.Width,
                        d.Height,
                        d.DepthOrArraySize,
                        d.Format.0,
                        d.MipLevels,
                        staging.footprints.len(),
                        staging.size,
                        bytes.base + footprint.Offset,
                        f.Width,
                        f.Height,
                        f.Depth,
                        f.RowPitch
                    )
                },
                (gpu + bytes.base + footprint.Offset, len),
            );
        }
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: staging.first - staging.level0 + i as u32,
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(&bytes.buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: bytes.base + footprint.Offset,
                    ..*footprint
                },
            },
        };
        // SAFETY: an open list; both locations name live resources.
        unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
    // When the list is submitted, its copy takes what the staging buffer
    // holds by then: noted before the check below, which sets `dirty`
    // again if it detiles (the next list then uploads once more).
    {
        let staging = staging.clone();
        list.defer_host(move || {
            staging.uploaded.store(true, Relaxed);
            staging.dirty.store(false, Relaxed);
            staging.upload_frame.store(crate::host::frameholds::frame() + 1, Relaxed);
        });
    }
    // A host copy that took the place of one with fewer levels: the slots
    // that show that one are made again once this upload has run.
    if staging.first == staging.level0 && copy.grown.swap(false, Relaxed) {
        let start = staging.memory as u64;
        list.defer_host(move || crate::descriptor::host::levels_changed_after(start));
    }
    let noted = staging.clone();
    // Levels on demand (`crate::tiles`): after the check below, in the
    // order of this list's steps, and before the list is executed, the
    // levels the staging buffer holds as the title's are given the card's
    // memory if they have none. The list copies every level, so each one
    // given here is written whole by it (the rest are copies into no
    // memory, which the card drops).
    let on_demand = if staging.on_demand { crate::resource::host_tiled(resource) } else { None };
    let kept = PreludeUpload { staging: staging.clone(), copy: copy.clone(), resource: resource as usize, on_demand: None };
    let Some(on_demand) = on_demand else {
        // Once per submission however many of its lists sample the texture.
        list.defer_texture(kept);
        // Then what the list's copy puts in the host copy is known.
        list.defer_host(move || noted.note_held());
        return;
    };
    list.defer_texture(kept);
    list.defer_host(move || {
        let waiting = on_demand.uploaded(staging.detiled.load(Relaxed), staging.memory as u64);
        staging.waiting.store(if waiting { crate::host::moment().max(1) } else { 0 }, Relaxed);
        // A texture picked by index has no staging buffer after this
        // upload: its slots are made due again by the texture pass.
        if waiting {
            crate::descriptor::host::levels_waiting(staging.memory as u64);
        }
    });
}

/// Uploads recorded for a slot that their submission found on the card
/// already and dropped ([`upload_held`]), since the start.
pub(crate) static SAME_AT_SUBMISSION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Pure claim helper for [`PreludeUpload::finish_refresh`]: `Some(first
/// upload)` when the host texture has never been uploaded or the staging
/// buffer was detiled since the last upload, `None` when the host texture
/// already holds the staging buffer's current contents.
fn claim_upload(uploaded: &std::sync::atomic::AtomicBool, dirty: &std::sync::atomic::AtomicBool) -> Option<bool> {
    use std::sync::atomic::Ordering::AcqRel;
    let was_uploaded = uploaded.swap(true, AcqRel);
    let was_dirty = dirty.swap(false, AcqRel);
    (!was_uploaded || was_dirty).then_some(!was_uploaded)
}

/// A title texture a list samples, as a submission-time step of the list
/// holds it: its staging buffer and host texture, kept until the list is
/// reset. With [`prelude_textures`] its staging buffer is refreshed at
/// submission before `HostList::prelude` decides whether to record the
/// upload (Belobug 5d6bd84); without, only the refresh is done then.
#[derive(Clone)]
pub(crate) struct PreludeUpload {
    pub(crate) staging: Arc<Staging>,
    pub(crate) copy: Arc<crate::resource::HostTexture>,
    resource: usize,
    on_demand: Option<crate::resource::OnDemand>,
}

impl PreludeUpload {
    /// The title memory the texture is read from: address and bytes.
    pub(crate) fn memory(&self) -> (usize, usize) {
        self.staging.memory()
    }

    /// Called on the submitting thread after `self.staging.refresh()` has
    /// run for this submission. `Some(first upload)` when the list's prelude
    /// must record the upload into `self.copy.texture`.
    pub(crate) fn finish_refresh(&self) -> Option<bool> {
        use std::sync::atomic::Ordering::Relaxed;
        // From trustno1 3f6ba0116: the host wrote the texture (a bake's copy
        // into it) after this list was recorded, on another recording thread
        // (VICTORY_THIN): its title memory holds what it held before, often
        // another texture's bytes, and copying it over the host's contents
        // left them there for good (no later list uploads a host-written
        // texture): a character's baked skin drawn as coloured specks or a
        // blue face for a whole scene, in about half the runs.
        // `VICTORY_PRELUDE_RECHECK=0`: not checked again at submission.
        if crate::toggled!("VICTORY_PRELUDE_RECHECK") && host_wrote(self.resource) {
            static SKIPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = SKIPPED.fetch_add(1, Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                // SAFETY: a live texture.
                let desc = unsafe { self.copy.texture.GetDesc() };
                tracing::warn!(
                    n,
                    resource = format_args!("{:#x}", self.resource),
                    width = desc.Width,
                    height = desc.Height,
                    format = desc.Format.0,
                    "prelude upload left out: the host wrote the texture after the list that samples it was recorded"
                );
            }
            return None;
        }
        // The card holds these bytes by an upload submitted before this one.
        // (Or by one of this very submission, finished a moment ago.)
        if self.staging.same.load(Relaxed) || self.staging.held_by_now() {
            SAME_AT_SUBMISSION.fetch_add(1, Relaxed);
            return None;
        }
        let Some(first_upload) = claim_upload(&self.staging.uploaded, &self.staging.dirty) else {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexSkipped, 1);
            return None;
        };
        self.staging.upload_frame.store(crate::host::frameholds::frame() + 1, Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexUploads, 1);
        self.staging.count();
        // A host copy that took the place of one with fewer levels: the slots
        // that show that one are made again once this upload has run.
        if self.staging.first == self.staging.level0 && self.copy.grown.swap(false, Relaxed) {
            crate::descriptor::host::levels_changed_after(self.staging.memory as u64);
        }
        // Levels on demand (`crate::tiles`): after `refresh()` has detiled,
        // the held levels are given their memory on the queue before the
        // prelude copies into them; otherwise what the host copy now holds
        // is noted.
        if let Some(on_demand) = &self.on_demand {
            let waiting = on_demand.uploaded(self.staging.detiled.load(Relaxed), self.staging.memory as u64);
            self.staging.waiting.store(if waiting { crate::host::moment().max(1) } else { 0 }, Relaxed);
            // A texture picked by index has no staging buffer after this
            // upload: its slots are made due again by the texture pass.
            if waiting {
                crate::descriptor::host::levels_waiting(self.staging.memory as u64);
            }
            // What it holds now: nothing to go by while a level waits.
            if !upload_held() || waiting {
                *self.staging.holds.lock().unwrap_or_else(|e| e.into_inner()) = None;
            } else {
                self.staging.note_held();
            }
        } else {
            self.staging.note_held();
        }
        Some(first_upload)
    }

    /// Records the upload (and any `texstore` prefill) onto `cmd_list`, the
    /// prelude. `self.copy.texture` must already be in the copy destination
    /// state.
    pub(crate) fn record(&self, host_list: &HostList, cmd_list: &ID3D12GraphicsCommandList) {
        let texture = &self.copy.texture;
        // A host copy made whole from the store (`crate::texstore`): its larger
        // levels, once, before the ones from title memory.
        let prefill = self.copy.prefill.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some((levels, bytes)) = prefill {
            match prefill_levels(host_list, cmd_list, &self.copy, levels, &bytes) {
                Prefill::Done => crate::texlate::whole(self.resource),
                // No staging for it now: kept for the next upload, not lost.
                Prefill::Later => {
                    self.copy.prefill.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert((levels, bytes));
                }
                Prefill::Unfit => {}
            }
        }
        // The staging buffer lives as long as `self.staging`, which the list's
        // deferred steps hold until the list is reset after it has run (its
        // bytes too: `VICTORY_STAGING_FREE` lets them go only while the table
        // alone holds it, and never while dirty, as a claimed upload's are).
        let Some(bytes) = self.staging.bytes_now() else {
            after_upload::missed(&self.staging);
            return;
        };
        for (i, footprint) in self.staging.footprints.iter().enumerate() {
            let to = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: a borrowed pointer the location never releases.
                pResource: unsafe { std::mem::transmute_copy(texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: self.staging.first - self.staging.level0 + i as u32,
                },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(&bytes.buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: bytes.base + footprint.Offset,
                        ..*footprint
                    },
                },
            };
            // SAFETY: an open prelude list; both locations name live resources.
            unsafe { cmd_list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        }
    }
}

/// What [`prefill_levels`] did.
enum Prefill {
    Done,
    /// No staging buffer for it now: worth asking again.
    Later,
    /// The levels do not fit the texture: never.
    Unfit,
}

/// Records copies of levels `0..levels` of `copy` (in the copy destination
/// state) from `bytes`, laid out as the host lays out those subresources;
/// its views show them from then on.
fn prefill_levels(
    list: &HostList,
    cmd_list: &ID3D12GraphicsCommandList,
    copy: &crate::resource::HostTexture,
    levels: u32,
    bytes: &[u8],
) -> Prefill {
    use std::sync::atomic::Ordering::Relaxed;
    let Some(host) = host() else {
        return Prefill::Later;
    };
    let texture = &copy.texture;
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    if levels == 0 || levels > u32::from(d.MipLevels) || d.DepthOrArraySize != 1 {
        return Prefill::Unfit;
    }
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); levels as usize];
    let mut total = 0;
    // SAFETY: outputs for `levels` subresources.
    unsafe {
        host.device.GetCopyableFootprints(&d, 0, levels, 0, Some(footprints.as_mut_ptr()), None, None, Some(&mut total));
    }
    if total as usize > bytes.len() {
        return Prefill::Unfit;
    }
    // In the card's memory first (`crate::pool::staging_bar`): only written.
    let Some((buffer, data, _)) = crate::pool::staging_memory(host, total) else {
        return Prefill::Later;
    };
    // SAFETY: the mapping holds `total` bytes.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), data, total as usize) };
    list.keep(&buffer);
    for (i, footprint) in footprints.iter().enumerate() {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i as u32 },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(&buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
        };
        // SAFETY: an open list; both locations name live resources.
        unsafe { cmd_list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
    copy.prefilled.store(levels, Relaxed);
    crate::texstore::PREFILLED.fetch_add(1, Relaxed);
    Prefill::Done
}

/// Levels on demand: the levels a list claimed for its zeros
/// (`crate::tiles::Tiled::claim`), held by the list's submission-time
/// step. A list that is reset without having been submitted gives the
/// claim up, or the next list that writes those levels would send no zeros
/// and what its write does not cover would be what the tiles' last owner
/// left.
struct Claimed {
    on_demand: crate::resource::OnDemand,
    fresh: u32,
    ran: std::sync::atomic::AtomicBool,
}

impl Drop for Claimed {
    fn drop(&mut self) {
        if self.fresh != 0
            && !*self.ran.get_mut()
            && let Some(tiled) = self.on_demand.tiled()
        {
            tiled.unclaim(self.fresh);
        }
    }
}

/// Records copies of zeros into every subresource of `texture`, which is in
/// the copy destination state.
pub(crate) fn zeros(list: &HostList, host: &crate::host::Host, texture: &ID3D12Resource) {
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let layers = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(d.DepthOrArraySize) };
    let count = u32::from(d.MipLevels) * layers;
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
    let mut bytes = 0u64;
    // SAFETY: outputs for `count` subresources.
    unsafe {
        host.device
            .GetCopyableFootprints(&d, 0, count, 0, Some(footprints.as_mut_ptr()), None, None, Some(&mut bytes));
    }
    if bytes == 0 || bytes == u64::MAX {
        return;
    }
    let Some((buffer, data)) = list.upload(host, bytes) else {
        return;
    };
    // SAFETY: a mapped buffer of `bytes` bytes, just made.
    unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
    for (i, footprint) in footprints.iter().enumerate() {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i as u32 },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above; the list holds the buffer until it is reset.
            pResource: unsafe { std::mem::transmute_copy(&buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
        };
        // SAFETY: an open list; both locations name live resources.
        unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
}

/// Levels on demand (`crate::tiles`): the card itself is about to write
/// title texture `resource` in `list` (a copy or a resolve into level
/// `level`, or into every level). If its host copy `texture` was made
/// without memory, the levels written get theirs when the list is
/// submitted, ahead of it on the queue; the ones that have none yet are
/// first written with zeros, here in the same list, so that what the
/// card's write does not cover is not what the tiles' last owner left.
/// To be called before the list is brought to the state of that write.
/// shortcut: two lists that write the same new level, submitted in the
/// other order than recorded, lose the first one's write under the zeros
/// of the other; so does an upload recorded and not yet submitted.
pub(crate) fn card_writes(list: &HostList, resource: This, texture: &ID3D12Resource, level: Option<u32>) {
    let Some(on_demand) = crate::resource::host_tiled(resource) else {
        return;
    };
    let Some(tiled) = on_demand.tiled() else {
        return;
    };
    let levels = match level {
        Some(level) => tiled.with_level(level),
        None => tiled.every_level(),
    };
    if levels == 0 {
        return;
    }
    let fresh = tiled.claim(levels);
    // Of them, the ones whose zeros could not be recorded.
    let mut unzeroed = if host().is_none() { fresh } else { 0 };
    if fresh != 0
        && let Some(host) = host()
    {
        const COPY_DEST: u32 = 0x400;
        crate::list::ensure_state(list, resource, COPY_DEST);
        // SAFETY: a live resource.
        let d = unsafe { texture.GetDesc() };
        for level in (0..u32::from(d.MipLevels).min(32)).filter(|&level| fresh & (1u32 << level) != 0) {
            let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let mut bytes = 0u64;
            // SAFETY: outputs for one subresource.
            unsafe {
                host.device
                    .GetCopyableFootprints(&d, level, 1, 0, Some(&mut footprint), None, None, Some(&mut bytes));
            }
            let Some((buffer, data)) = list.upload(host, bytes) else {
                // (With the levels that share its tiles, if it is one of
                // the small ones.)
                unzeroed |= tiled.with_level(level);
                continue;
            };
            // SAFETY: a mapped buffer of `bytes` bytes, just made.
            unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
            let to = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: a borrowed pointer the location never releases.
                pResource: unsafe { std::mem::transmute_copy(texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: level },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above; the list holds the buffer until it is reset.
                pResource: unsafe { std::mem::transmute_copy(&buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
            };
            // SAFETY: an open list; both locations name live resources.
            unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        }
    }
    // A new level without its zeros gets no tiles from this list: the
    // card's write into it is lost (the level reads zeros, as before the
    // write), which is less wrong than a part write over what the tiles'
    // last owner left. The next list that writes it claims it again.
    unzeroed &= fresh;
    if unzeroed != 0 {
        tiled.unclaim(unzeroed);
    }
    let levels = levels & !unzeroed;
    if levels == 0 {
        return;
    }
    let memory = crate::resource::texture_memory(resource).map_or(0, |(memory, _)| memory as u64);
    let step = Claimed {
        on_demand,
        fresh: fresh & !unzeroed,
        ran: std::sync::atomic::AtomicBool::new(false),
    };
    list.defer_host(move || {
        step.ran.store(true, std::sync::atomic::Ordering::Relaxed);
        step.on_demand.card_wrote(levels, memory);
    });
}

/// Whether an upload for a slot of a texture picked by index brings only
/// what the card does not hold (`VICTORY_UPLOAD_HELD=0`: all of it every
/// time, as before). Three things, all of the pass over the textures picked
/// by index (`crate::draw` `State::heap_textures`); what draws read through
/// tables is uploaded as before.
///
/// - A host copy made level by level (`crate::tiles`) notes what an upload
///   put in it, as the others do ([`unchanged`]): the bytes read and the
///   levels that were the title's. A slot of it that comes due finds the
///   card's copy up to date and uploads nothing. It noted nothing, so every
///   such slot uploaded the texture again: the title shows one texture in
///   several slots and writes its slots over and over.
/// - Such a texture is staged from the lowest level the title holds on
///   ([`held_first`]), not from level 0. Its staging buffer was the size of
///   the whole chain, zeros for the levels not held, each copied into no
///   memory: a 4096x4096 texture held from level 3 on took 22 MB of the
///   staging pool, of the pass's bytes and of the read for a third of a
///   megabyte of texels. The pool's cap, the bytes and the time are what end
///   the passes while tens of thousands of slots are due.
/// - An upload recorded before an earlier one of the same bytes was
///   submitted is dropped at its own submission (`Staging::same`,
///   `Staging::held_by_now`): nothing is copied, and where the refresh
///   finds it, nothing is detiled.
///
/// What the card is not known to hold is uploaded as before: other bytes,
/// other levels held, a level left without the card's memory, a host copy
/// made anew.
///
/// Measured over 180 s each, as `crate::upstat` counts (runs ru3 and ru5
/// with `0`, ru2, ru4 and ru6 with it): staging bytes of the uploads 72.2
/// and 61.5 GB against 19.3, 19.8 and 19.4 GB, of which uploads of the very
/// bytes the host copy held 10.2 GB each (13,765 and 14,025 uploads) against
/// 0.2 to 0.4 GB, and what the staging buffers held of levels the title did
/// not hold some 40 to 50 GB against nothing; passes ended by the staging
/// pool 726 and 508 against 2, 32 and none; slots due in the opening cutscene
/// 24,600 and 16,300 on average against 4,100, 2,400 and 4,300; written to
/// shown 1,040 and 896 ms on average (90 % under 4 and 2 s) against 355, 306
/// and 391 ms (90 % under 1 s); texture refreshes 42 and 34 ms a frame
/// against 14 to 15. The frame rate is the same within what runs differ by
/// (cutscene 12.5 and 15.2 against 13.2, 12.4 and 13.3 a second). What ends
/// passes with it is the card's room (`crate::resource::room`), reached six
/// seconds into the world instead of thirty.
pub(crate) fn upload_held() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_UPLOAD_HELD").is_none_or(|v| v != "0"))
}

/// [`Staging::judgement`] of the texture at `start` whose levels take `size`
/// bytes.
fn judgement_at(start: u64, size: u64) -> [u64; 2] {
    let first = crate::descriptor::host::first_viewed(start).map_or(0, u64::from);
    let limit = crate::descriptor::host::next_start(start, start.saturating_add(size)).map_or(u64::MAX, |at| at - start);
    [first, limit]
}

/// [`Staging::held_levels`] of the texture at `memory` laid out as `layout`.
fn held_levels_of(memory: *const u8, layout: &victory_formats::texture::Layout, [first, limit]: [u64; 2]) -> u32 {
    let mips = &layout.mips;
    if layout.slices != 1 || mips.is_empty() || mips.len() > 32 {
        return u32::MAX;
    }
    let tail = (layout.first_tail_mip as usize).min(mips.len());
    let there = |from: u64, to: u64| to > from && to <= limit && committed(memory.wrapping_add(from as usize), (to - from) as usize);
    let mut held = 0u32;
    for (level, m) in mips.iter().enumerate().take(tail) {
        let end = if level == 0 { layout.slice_size } else { mips[level - 1].offset };
        if level as u64 >= first && there(m.offset, end) {
            held |= 1 << level;
        }
    }
    if tail < mips.len() && there(0, layout.alignment.min(layout.slice_size)) {
        for level in tail..mips.len() {
            if level as u64 >= first {
                held |= 1 << level;
            }
        }
    }
    held
}

/// The bits of `held` from level `first` on.
fn held_from(held: u32, first: u32) -> u32 {
    if first >= 32 { 0 } else { held & !((1u32 << first) - 1) }
}

/// The lowest level the title holds of `resource`, a texture whose host
/// copy is made level by level: the level an upload for a slot of it is
/// staged from ([`upload_held`]). `None`: not such a texture, nothing of it
/// held, or not to be told.
fn held_first(resource: This) -> Option<u32> {
    crate::resource::host_tiled(resource)?;
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    let layout = crate::resource::texture_layout(&desc)?;
    let layout = &layout.planes[0].layout;
    let held = held_levels_of(memory, layout, judgement_at(memory as u64, layout.size));
    (held != 0 && held != u32::MAX).then(|| held.trailing_zeros())
}

impl Staging {
    /// Levels on demand: what says, beside the mapping, which levels of
    /// the texture are the title's now. First the lowest level a live view
    /// of the texture shows (0 without a view that says): the title's own
    /// word, a texture it holds from level 3 on is viewed from level 3.
    /// Then where the next texture placed in this one's span starts, in
    /// bytes from this one's start (`u64::MAX`: none does): for a texture
    /// viewed from level 0 although a neighbour sits where its large
    /// levels would be.
    fn judgement(&self) -> [u64; 2] {
        judgement_at(self.memory as u64, self.layout.size)
    }

    /// What [`Staging::judgement`] said at the last detiling.
    fn judged(&self) -> [u64; 2] {
        use std::sync::atomic::Ordering::Relaxed;
        [self.judged[0].load(Relaxed), self.judged[1].load(Relaxed)]
    }

    /// Levels on demand: the levels that are the title's now, a bit a
    /// level. A level is held if no view starts above it, its bytes end
    /// before the next texture starts, and all of them are mapped. The
    /// smallest levels share the texture's first block and are held
    /// together. (The console layout: that block first, then the other
    /// levels from the smallest up, level 0 last:
    /// `victory_formats::texture::Layout`.) A texture this cannot tell
    /// the levels of holds them all.
    fn held_levels(&self, judged: [u64; 2]) -> u32 {
        held_levels_of(self.memory, &self.layout, judged)
    }

    /// Whether the host copy holds the bytes hashed to `hash` already, with
    /// the levels that are the title's now, put there by an upload
    /// submitted before: of a staging buffer made for one slot's upload
    /// ([`upload_held`]).
    fn held_already(&self, hash: Digest) -> bool {
        if self.why == crate::upstat::TABLE || !upload_held() {
            return false;
        }
        let held = if self.on_demand { held_from(self.held_levels(self.judgement()), self.first) } else { u32::MAX };
        let same = *self.holds.lock().unwrap_or_else(|e| e.into_inner()) == Some((self.first, hash, held));
        if same {
            self.same.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        same
    }

    /// Whether, the refresh over, the host copy holds what the staging
    /// buffer was filled from, with the levels it was detiled for: of a
    /// staging buffer made for one slot's upload ([`upload_held`]).
    fn held_by_now(&self) -> bool {
        if self.why == crate::upstat::TABLE || !upload_held() {
            return false;
        }
        let hash = {
            let last = self.last.lock().unwrap_or_else(|e| e.into_inner());
            last.hash.filter(|_| !last.watched)
        };
        let held = if self.on_demand { self.detiled.load(std::sync::atomic::Ordering::Relaxed) } else { u32::MAX };
        hash.is_some_and(|hash| *self.holds.lock().unwrap_or_else(|e| e.into_inner()) == Some((self.first, hash, held)))
    }

    /// For `crate::upstat`: a submission records an upload from it.
    pub(super) fn count(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        if !crate::upstat::on() {
            return;
        }
        let (hash, partial) = {
            let last = self.last.lock().unwrap_or_else(|e| e.into_inner());
            (last.hash.filter(|_| !last.watched).map(|h| h.0), last.partial.is_some())
        };
        // What it would be staged from the lowest level held on.
        let held = if self.on_demand { self.detiled.load(Relaxed) } else { u32::MAX };
        let lowest = if held == 0 || held == u32::MAX { self.first } else { held.trailing_zeros().max(self.first) };
        let needed: u64 = self
            .footprints
            .iter()
            .zip(&self.rows)
            .enumerate()
            .filter(|(i, _)| self.part(*i).0 >= lowest)
            .map(|(_, (f, &rows))| u64::from(f.Footprint.RowPitch) * u64::from(rows) * u64::from(f.Footprint.Depth))
            .sum();
        crate::upstat::uploaded(crate::upstat::Upload {
            memory: self.memory as u64,
            read: self.layout.size,
            bytes: self.bytes,
            needed: needed.min(self.bytes),
            first: self.first,
            serial: self.serial,
            on_demand: self.on_demand,
            held,
            hash,
            partial,
            cause: self.why,
            shape: self.shape,
        });
    }

    /// Forgets what the staging buffer was last filled from: the next
    /// refresh detiles anew, whether the memory changed or not.
    fn forget(&self) {
        *self.last.lock().unwrap_or_else(|e| e.into_inner()) = Last::default();
    }

    /// The staging buffer's bytes now, if it has them (always with
    /// `VICTORY_STAGING_FREE` off).
    fn bytes_now(&self) -> Option<Arc<Bytes>> {
        self.held.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// The size of the bytes it has now (0: they went, [`after_upload`]).
    fn held_bytes(&self) -> u64 {
        self.held.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |b| b.len)
    }

    /// The bytes a detiling writes, made again if they went
    /// ([`after_upload`]); from here on they hold what the host copy may
    /// not (`dirty`, set under the lock the sweep looks under). `None` if
    /// they went and no memory can be had now: then nothing is detiled, and
    /// the next refresh reads the texture again (`lost`).
    fn bytes_to_fill(&self) -> Option<(Arc<Bytes>, bool)> {
        use std::sync::atomic::Ordering::{Relaxed, Release};
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        let fresh = held.is_none();
        if fresh {
            let Some(host) = host() else {
                self.lost.store(true, Relaxed);
                return None;
            };
            let made = staging_bytes(host, self.bytes, |card| {
                format!("staging of {:?} made again{}", self.memory, if card { " (card memory)" } else { "" })
            });
            let Some(made) = made else {
                after_upload::not_made();
                self.lost.store(true, Relaxed);
                return None;
            };
            after_upload::made_again(self.bytes);
            *held = Some(Arc::new(made));
        }
        self.dirty.store(true, Release);
        if after_upload::on() {
            self.filled.store(crate::host::moment(), Relaxed);
        }
        held.clone().map(|b| (b, fresh))
    }

    /// With [`after_upload`], called by the sweep for a staging buffer the
    /// table alone holds (no list recorded or running names it, nor an
    /// upload ahead): lets go of its bytes if its host copy holds them
    /// (uploaded, not dirty), they were not detiled into lately, and it is
    /// not a texture whose bytes are copied again without a detiling
    /// (levels on demand). Their size if they went. They are retired
    /// (`crate::host::retire`), not dropped: they go back once every
    /// submission begun or queued by now has finished.
    fn let_go_bytes(&self) -> Option<u64> {
        let quiet = crate::host::long_ago(
            self.filled.load(std::sync::atomic::Ordering::Relaxed),
            after_upload::QUIET_MS,
            after_upload::QUIET_FRAMES,
        );
        self.let_go_bytes_if(quiet)
    }

    /// [`Staging::let_go_bytes`], told whether the bytes were not detiled
    /// into lately.
    fn let_go_bytes_if(&self, quiet: bool) -> Option<u64> {
        use std::sync::atomic::Ordering::Acquire;
        let mut held = match self.held.try_lock() {
            Ok(held) => held,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return None,
        };
        let len = held.as_ref()?.len;
        let go = after_upload::bytes_go(
            self.uploaded.load(Acquire),
            self.dirty.load(Acquire),
            quiet,
            self.on_demand,
        );
        if !go {
            return None;
        }
        let bytes = held.take()?;
        drop(held);
        crate::host::retire(bytes);
        Some(len)
    }

    /// The title memory the texture is read from: address and bytes.
    pub(crate) fn memory(&self) -> (usize, usize) {
        (self.memory as usize, self.read)
    }

    /// The title's level and the array slice of the staging buffer's part
    /// `i`.
    fn part(&self, i: usize) -> (u32, u32) {
        let mips = self.mips - self.first;
        (self.first + i as u32 % mips, i as u32 / mips)
    }

    /// The host copy holds what the staging buffer was filled from
    /// ([`unchanged`]).
    fn note_held(&self) {
        let last = self.last.lock().unwrap_or_else(|e| e.into_inner());
        let hash = last.hash.filter(|_| !last.watched);
        drop(last);
        self.note_held_as(hash);
    }

    /// [`Staging::note_held`] with `last` held by the caller.
    fn note_held_with(&self, last: &Last) {
        self.note_held_as(last.hash.filter(|_| !last.watched));
    }

    fn note_held_as(&self, hash: Option<Digest>) {
        let held = if self.on_demand { self.detiled.load(std::sync::atomic::Ordering::Relaxed) } else { u32::MAX };
        *self.holds.lock().unwrap_or_else(|e| e.into_inner()) = hash.map(|hash| (self.first, hash, held));
        // (`VICTORY_VA_REUSE`: what its smallest level holds, to tell it
        // from another texture placed at its address.)
        if let Some(hash) = hash
            && tail_key::on()
        {
            tail_key::record(&self.holds, hash, &self.layout, self.first, self.memory, self.read);
        }
    }

    /// Detiles the texture memory into the staging buffer if it changed
    /// since the last time (and is mapped at all).
    pub(crate) fn refresh(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        let started = std::time::Instant::now();
        let _texture = crate::timeline::span("a texture's refresh");
        let read = self.refresh_now();
        let preparing = &crate::host::PREPARING;
        preparing[2].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
        preparing[3].fetch_add(read as u64, Relaxed);
        if crate::volume::on() {
            crate::volume::texture(self.memory as u64, self.shape, read as u64);
        }
    }

    /// Returns the bytes of title memory read.
    fn refresh_now(&self) -> usize {
        let whole = std::time::Instant::now();
        let read = self.refresh_timed();
        REFRESH_WAITS[3].fetch_add(whole.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        read
    }

    fn refresh_timed(&self) -> usize {
        let size = self.read;
        let start = self.memory as usize;
        let mut last = waited(0, || self.last.lock().unwrap_or_else(|e| e.into_inner()));
        let last = &mut *last;
        // (`VICTORY_STAGING_FREE`: a detiling found no bytes and could make
        // none; what `last` says was never detiled, so it is read again.)
        if self.lost.load(std::sync::atomic::Ordering::Relaxed) && self.lost.swap(false, std::sync::atomic::Ordering::Relaxed) {
            last.hash = None;
            last.asked = 0;
            last.partial = None;
        }
        let alone = self.once.load(std::sync::atomic::Ordering::Relaxed);
        if alone && last.hash.is_some() {
            return 0;
        }
        // From trustno1-coder/VIctory-NVIDIA 06ff01a67: whether written since, no list.
        if !alone && let Some((now, changed)) = waited(1, || crate::watch::writes_since(start, start + size, false, last.asked)) {
            if last.asked != 0 && !changed {
                return 0;
            }
            last.asked = now;
            last.watched = true;
            // Read through the copy, which stands unmapped pages: memory of
            // big pools is too slow to ask page by page.
            with_read(size, |read| {
                crate::host::copy_mapped(read.as_mut_ptr(), self.memory, size, false);
                self.detile(read);
            });
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexWatched, size as u64);
            return size;
        }
        // View memory has no write-watch, and a texture there was hashed
        // whole at every check: 229 MB and 51 ms a frame in a gameplay view
        // where two textures change (run 58). It is guarded now, as buffers
        // in view memory are: a write of the title's to it faults once and
        // is noted, a mapping is announced by the runtime. While neither
        // happened the texture is as it was. What the guard cannot see (a
        // write to the same pages through another view) is still found by
        // the hash, which is taken every eighth frame only, by the
        // texture's address, so the textures take turns.
        // `VICTORY_TEXTURE_GUARD=0` hashes at every check, as before.
        static GUARD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // The guard saw no write: a change the hash finds came another way.
        let mut blind = false;
        // The guard saw a write since the last check ([`partial_written`]).
        let mut seen = false;
        if !alone
            && *GUARD.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_GUARD").is_none_or(|v| v != "0"))
            && let Some((now, changed)) = waited(1, || crate::watch::writes_since(start, start + size, true, last.asked))
        {
            let unwritten = last.asked != 0 && !changed;
            last.asked = now;
            let frame = crate::frame::current();
            // From foxhound PR #83: the turn's interval by the texture (every
            // eighth frame unless `VICTORY_TEXTURE_TURN_MAX` lets it grow).
            let turn = turn_due(frame, start, last.turn_shift);
            // A texture starts hot: one written that way from its first
            // frames on changes before the hash has ever caught it.
            // (`VICTORY_TEXTURE_COLD_START=1`: it starts cold, [`cold_start`].)
            if last.hot_until == 0 {
                last.hot_until = start_hot_until(frame, cold_start());
            }
            let hot = hot_textures() && frame < last.hot_until;
            if unwritten && !turn && !hot {
                return 0;
            }
            // From foxhound PR #83: read on its turn alone, the next turn
            // comes later, unless this one finds a change (`found_blind`
            // takes it back to the first interval).
            if unwritten && turn && !hot {
                last.turn_shift = turn_backed_off(last.turn_shift, turn_max());
            }
            blind = unwritten;
            seen = !unwritten && partial_written();
        }
        // A change the guard did not see: hashed at every check for a while.
        let found_blind = |last: &mut Last| {
            if blind {
                last.turn_shift = TURN_FIRST;
            }
            if blind && hot_textures() {
                last.hot_until = crate::frame::current() + HOT_FRAMES;
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexHot, 1);
            }
        };
        // From here on the texture's memory may be read in place. Held until
        // that read is done: the runtime changes what title memory shows
        // only with this taken alone, so what `committed` finds mapped
        // stays mapped (see `crate::watch::title_memory_reading`; without
        // it a page went between the asking and the read in runs 71 and
        // 74).
        let _mapped = if no_wait() {
            // Not waited for: while the runtime remaps title memory the
            // texture is read through the kernel instead, whole or not at
            // all (`no_wait`).
            let Some(mapped) = crate::watch::title_memory_reading_now() else {
                return self.refresh_unlocked(last, size);
            };
            crate::watch::RangeReading::Whole(mapped)
        } else {
            // Only a change of mapping that touches this texture's memory is
            // waited for (`VICTORY_REMAP_SPANS=0`: every change, as before;
            // ProjectLeonida/mandy 8f54f8371).
            waited(2, || crate::watch::title_memory_reading_range(self.memory as usize, size))
        };
        if !committed(self.memory, size) {
            // Partly mapped: a streamed texture with only some mips' pages
            // there, the usual state while it streams in. Read through the
            // copy, which stands unmapped pages (zeros), and upload what
            // is there; nothing at all mapped changes nothing.
            // shortcut: read again at most every 30 frames while the guards
            // see no write ([`partial_due`]; reading around unmapped pages is
            // slow): a change they miss shows up to 30 frames late.
            let frame = crate::frame::current();
            if !partial_due(last.partial, frame, seen) {
                if seen {
                    // Read in the next frame: the write is not forgotten.
                    last.asked = 0;
                }
                return 0;
            }
            last.partial = Some(frame);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
            let changed = with_read(size, |read| {
                crate::host::copy_mapped(read.as_mut_ptr(), self.memory, size, false);
                let Some(hash) = last.accept_partial(read) else {
                    return false;
                };
                if self.held_already(hash) {
                    return false;
                }
                self.detile(read);
                true
            });
            #[cfg(feature = "diagnostics")]
            if changed {
                crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
            }
            if changed {
                found_blind(last);
            }
            return size;
        }
        if through_copy() {
            return with_title(self.memory, size, |tiled| {
                let hash = digest(tiled);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
                if last.hash == Some(hash) {
                    return size;
                }
                last.hash = Some(hash);
                if self.held_already(hash) {
                    return size;
                }
                found_blind(last);
                self.detile(tiled);
                self.keep_whole(tiled);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
                size
            });
        }
        // SAFETY: committed memory of the texture's layout size, and it
        // stays committed while `_mapped` is held.
        let tiled = unsafe { std::slice::from_raw_parts(self.memory, size) };
        let hash = digest(tiled);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
        if last.hash == Some(hash) {
            return size;
        }
        last.hash = Some(hash);
        if self.held_already(hash) {
            return size;
        }
        found_blind(last);
        self.detile(tiled);
        self.keep_whole(tiled);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
        size
    }

    /// A refresh while the runtime is remapping title memory ([`no_wait`]):
    /// the texture is read through the kernel, which fails if a page of it
    /// is not there at this moment. Then a staging buffer that was filled
    /// before keeps what it holds and the texture is looked at again at its
    /// next refresh (what was learnt about writes to it is forgotten, so
    /// that it is not passed over as unwritten); one never filled takes the
    /// pages that are there ([`Staging::fill`]). Returns the bytes read.
    fn refresh_unlocked(&self, last: &mut Last, size: usize) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let read = with_read(size, |read| {
            if !crate::host::read_into(self.memory, read) {
                return false;
            }
            let hash = digest(read);
            if last.hash != Some(hash) {
                last.hash = Some(hash);
                if !self.held_already(hash) {
                    self.detile(read);
                    self.keep_whole(read);
                }
            }
            true
        });
        if read {
            UNLOCKED[0].fetch_add(1, Relaxed);
            size
        } else if last.hash.is_none() && fill_unlocked() {
            self.fill(last, size)
        } else {
            UNLOCKED[1].fetch_add(1, Relaxed);
            last.asked = 0;
            0
        }
    }

    /// The first filling of the staging buffer while the runtime is
    /// remapping title memory, of a texture not all of which can be read:
    /// with the pages that are there, zeros for the others, as a partly
    /// mapped texture is filled under the lock. Pages that are away only
    /// for the moment of a change (the runtime unmaps the rest of a view to
    /// change one page of it) are read when that change is over. If less
    /// was read than was mapped when the upload was recorded, or is mapped
    /// now, the texture's slots are looked at again.
    fn fill(&self, last: &mut Last, size: usize) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let start = self.memory as u64;
        let mut there = 0;
        let got = with_read(size, |read| {
            let mut got = 0;
            for _ in 0..4 {
                got = crate::host::read_there(self.memory, read) as u64;
                there = mapped_bytes(self.memory, size);
                if got >= there.max(self.expected.load(Relaxed)) {
                    break;
                }
                crate::watch::change_over();
            }
            if got != 0 {
                let hash = digest(read);
                last.hash = Some(hash);
                if !self.held_already(hash) {
                    self.detile(read);
                }
            }
            got
        });
        last.partial = Some(crate::frame::current());
        UNLOCKED[2].fetch_add(1, Relaxed);
        if got < there.max(self.expected.load(Relaxed)) {
            UNLOCKED[3].fetch_add(1, Relaxed);
            last.asked = 0;
            crate::descriptor::host::read_short(start);
        } else {
            crate::descriptor::host::read_all(start);
        }
        size
    }

    /// `tiled`, read whole, was detiled: a texture of all its levels from
    /// level 0 is given to the store (`crate::texstore`), detiled again
    /// into memory of ours (the staging buffer is the card's to read, slow
    /// for the processor).
    fn keep_whole(&self, tiled: &[u8]) {
        if !crate::texstore::on()
            || self.first != 0
            || self.level0 != 0
            || self.on_demand
            || self.layout.slices != 1
            || tiled.len() as u64 != self.layout.size
            || self.footprints.len() != self.mips as usize
        {
            return;
        }
        // (The detiling, digests and writing on the store's thread: here
        // only a copy of the memory, once per content.)
        let parts: Vec<(u64, u32, u32)> = self
            .footprints
            .iter()
            .zip(&self.rows)
            .map(|(f, &rows)| (f.Offset, f.Footprint.RowPitch, rows * f.Footprint.Depth))
            .collect();
        crate::texstore::keep(self.shape, &self.layout, tiled, parts);
    }

    /// Detiles `tiled` (the texture's memory) into the staging buffer.
    fn detile(&self, tiled: &[u8]) {
        // The buffer is detiled in place: not while an earlier frame's upload
        // out of it may still be on the card (`VICTORY_STAGING_HELD`).
        if crate::host::frameholds::staging_held() {
            let after = self.upload_frame.load(std::sync::atomic::Ordering::Acquire);
            if let Some(frame) = after.checked_sub(1) {
                crate::host::frameholds::hold_frame(crate::host::frameholds::STAGING, frame);
            }
        }
        // Sets `dirty`; makes the bytes again if they went after the upload
        // (`VICTORY_STAGING_FREE`), or leaves the texture to the next refresh.
        let Some((bytes, fresh)) = self.bytes_to_fill() else {
            return;
        };
        // Levels on demand: which levels are the title's is judged here,
        // once, for what the staging buffer holds from now on. The step
        // that gives levels their memory goes by this answer.
        let held = if self.on_demand {
            use std::sync::atomic::Ordering::Relaxed;
            let judged = self.judgement();
            self.judged[0].store(judged[0], Relaxed);
            self.judged[1].store(judged[1], Relaxed);
            let all = self.held_levels(judged);
            // Staged from a level on ([`upload_held`]): a larger one that is
            // the title's by now is not in the buffer. The texture's slots
            // are looked at again for it.
            let held = if all == u32::MAX { all } else { held_from(all, self.first) };
            if held != all {
                crate::descriptor::host::read_again(self.memory as u64);
            }
            self.detiled.store(held, Relaxed);
            held
        } else {
            u32::MAX
        };
        #[cfg(feature = "diagnostics")]
        if tiled.iter().all(|&b| b == 0) {
            tracing::debug!(
                memory = ?self.memory,
                desc = ?self.layout.desc,
                "a sampled texture's memory is all zero (not streamed yet, or a failed BCPack read)"
            );
        }
        for (i, (footprint, &rows)) in self.footprints.iter().zip(&self.rows).enumerate() {
            let (mip, slice) = self.part(i);
            let f = footprint.Footprint;
            let pitch = f.RowPitch as usize;
            // The last row of the last subresource is not padded to its pitch
            // (VIctory 4fc9d70): to the end of the buffer at most, where a
            // block of the pool goes on with another texture's.
            let len = (pitch * rows as usize * f.Depth as usize)
                .min(self.bytes.saturating_sub(footprint.Offset) as usize);
            // SAFETY: the subresource's part of the mapped staging buffer.
            let linear = unsafe {
                std::slice::from_raw_parts_mut(bytes.data.add(footprint.Offset as usize), len)
            };
            if mip < 32 && held & (1 << mip) == 0 {
                // Not the title's: zeros, not what lies in that memory.
                linear.fill(0);
                continue;
            }
            if let Err(e) =
                self.layout
                    .detile(tiled, mip, slice, linear, pitch, pitch * rows as usize)
            {
                tracing::warn!(?e, mip, slice, "texture not detiled");
                // Bytes made again for this detiling (`VICTORY_STAGING_FREE`)
                // held what a piece of the pool held before: zeros from here
                // on, not that (the kept bytes held the last detiling's).
                if fresh {
                    // SAFETY: the mapped staging buffer's bytes from this
                    // subresource on.
                    unsafe {
                        let from = (footprint.Offset as usize).min(self.bytes as usize);
                        std::ptr::write_bytes(bytes.data.add(from), 0, self.bytes as usize - from);
                    }
                }
                return;
            }
        }
    }
}

/// Lets go of a title texture's staging buffer (lists that recorded an
/// upload from it hold it until they have run); the next upload makes one
/// anew.
pub(crate) fn unstage(resource: This) {
    let mut map = crate::lockstat::write(crate::lockstat::L::Staging, &STAGING);
    if let Some(map) = map.as_mut() {
        map.remove(&(resource as usize));
    }
}

/// The title memory of staged title textures that holds some of `[start,
/// end)`, as `[start, end)` ranges (`crate::port::wrote_shared`: such a
/// texture is detiled anew when the journal says its memory changed).
pub(crate) fn staged_in(start: u64, end: u64) -> Vec<(u64, u64)> {
    let map = crate::lockstat::read(crate::lockstat::L::Staging, &STAGING);
    let Some(map) = map.as_ref() else { return Vec::new() };
    map.values()
        .map(|s| {
            let (at, len) = s.memory();
            (at as u64, (at + len) as u64)
        })
        .filter(|&(a, b)| a < end && start < b)
        .collect()
}

/// Where a staged title texture's memory is: address and bytes.
pub(crate) fn staged_memory(resource: This) -> Option<(u64, u64)> {
    let map = crate::lockstat::read(crate::lockstat::L::Staging, &STAGING);
    let (at, len) = map.as_ref()?.get(&(resource as usize))?.memory();
    Some((at as u64, len as u64))
}

/// A fingerprint of the title memory `[at, at + len)`, never 0: of all of
/// it up to 48 KiB, else of 16 KiB at its start, its middle and its end
/// (a texture streams in whole mips; the small ones lie first). Read
/// through the kernel, so pages not there count as zeros.
pub(crate) fn fingerprint(at: u64, len: u64) -> u64 {
    const WINDOW: usize = 16 << 10;
    thread_local! {
        static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let len = len as usize;
    let mut print = 0u128;
    READ.with(|read| {
        let mut read = read.borrow_mut();
        read.resize(3 * WINDOW, 0);
        let mut take = |from: usize, bytes: usize| {
            read[..bytes].fill(0);
            crate::host::copy_mapped(read.as_mut_ptr(), (at as usize + from) as *const u8, bytes, false);
            print = print.rotate_left(37) ^ digest(&read[..bytes]).0;
        };
        if len <= 3 * WINDOW {
            take(0, len);
        } else {
            take(0, WINDOW);
            take((len / 2) & !0xfff, WINDOW);
            take(len - WINDOW, WINDOW);
        }
    });
    let first = (print as u64 ^ (print >> 64) as u64).to_le_bytes();
    u64::from_le_bytes(first) | 1
}

/// Whether a title texture has a staging buffer: a list recorded its
/// upload, and the lists that sample it check it at submission.
/// For the frame listing: whether a list has uploaded `resource`'s staging
/// buffer, and whether it was detiled since. None: it has none.
#[cfg(feature = "diagnostics")]
pub(crate) fn staged_state(resource: This) -> Option<(bool, bool)> {
    use std::sync::atomic::Ordering::Relaxed;
    let map = crate::lockstat::read(crate::lockstat::L::Staging, &STAGING);
    let staging = map.as_ref()?.get(&(resource as usize))?;
    Some((staging.uploaded.load(Relaxed), staging.dirty.load(Relaxed)))
}

/// The first level a title texture's staging buffer holds; `u32::MAX`
/// without one.
fn staged_from(resource: This) -> u32 {
    let map = crate::lockstat::read(crate::lockstat::L::Staging, &STAGING);
    map.as_ref()
        .and_then(|map| map.get(&(resource as usize)))
        .map_or(u32::MAX, |s| s.first)
}

/// Whether the levels from `first` on of `resource`'s host copy were filled
/// from the bytes title memory holds now: an upload would bring nothing new.
/// (Of 787 repeated uploads of a frame that streams 398 were equal in every
/// byte, and a texture uploaded again costs a staging buffer, a detiling and
/// a copy more than this look.) `VICTORY_TEXTURE_SAME=0`: not asked.
pub(crate) fn unchanged(resource: This, first: u32) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_SAME").is_none_or(|v| v != "0")) {
        return false;
    }
    let Some(copy) = crate::resource::made_copy(resource) else {
        return false;
    };
    let Some((from, held, levels)) = *copy.holds.lock().unwrap_or_else(|e| e.into_inner()) else {
        return false;
    };
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else {
        return false;
    };
    let Some(layout) = crate::resource::texture_layout(&desc) else {
        return false;
    };
    let layout = &layout.planes[0].layout;
    if copy.tiled.is_some() {
        // Made level by level ([`upload_held`]): the levels that are the
        // title's now are the ones the upload brought, no more and no fewer
        // (one more is a level to bring, one fewer a view to make again).
        let now = held_levels_of(memory, layout, judgement_at(memory as u64, layout.size));
        if !upload_held() || now == u32::MAX || now != levels {
            return false;
        }
    } else if from > crate::resource::read_from(layout, first).max(copy.base) {
        return false;
    }
    let size = layout.bytes_from(from) as usize;
    with_read(size, |read| {
        if crate::host::read_there(memory, read) == 0 {
            return false;
        }
        digest(read) == held
    })
}

/// Whether `resource`'s host copy holds what lies at `address` now, in the
/// same layout (a texture of the same description moved there): `None` if
/// that is not known (no copy, one made level by level, whose fills no
/// digest tells, or memory there that cannot be read whole).
///
/// What the copy holds decides, not whether the old and new places are
/// alike: both may hold another texture by now, one the copy was not filled
/// from. From ReTerryDavis/ReVIctory 822ef9f09 (`VICTORY_KEEP_MOVED_HELD`),
/// adapted: the digest of the levels the copy was filled from, read at the
/// new place.
pub(crate) fn holds_at(resource: This, address: u64) -> Option<bool> {
    let copy = crate::resource::made_copy(resource)?;
    if copy.tiled.is_some() {
        return None;
    }
    let (from, held, _) = (*copy.holds.lock().unwrap_or_else(|e| e.into_inner()))?;
    let (_, desc) = crate::resource::texture_memory(resource)?;
    let layout = crate::resource::texture_layout(&desc)?;
    let size = layout.planes[0].layout.bytes_from(from) as usize;
    if size == 0 || address == 0 {
        return None;
    }
    with_read(size, |read| (crate::host::read_there(address as *const u8, read) == size).then(|| digest(read) == held))
}

/// Where the levels from `first` on of a title texture are: address and
/// bytes.
pub(crate) fn title_span(resource: This, first: u32) -> Option<(u64, u64)> {
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    let layout = crate::resource::texture_layout(&desc)?;
    let layout = &layout.planes[0].layout;
    Some((memory as u64, layout.bytes_from(crate::resource::read_from(layout, first))))
}

pub(crate) fn is_staged(resource: This) -> bool {
    let map = crate::lockstat::read(crate::lockstat::L::Staging, &STAGING);
    map.as_ref().is_some_and(|map| map.contains_key(&(resource as usize)))
}

/// The bytes of a title texture's memory, and whether all of it is mapped,
/// if the texture has been staged for upload.
/// (Whether it is mapped is asked only if `ask`; else it counts as mapped.)
pub(crate) fn staged(resource: This, ask: bool) -> Option<(u64, bool)> {
    let s = {
        let map = crate::lockstat::read(crate::lockstat::L::Staging, &STAGING);
        map.as_ref()?.get(&(resource as usize))?.clone()
    };
    Some((s.read as u64, !ask || committed(s.memory, s.read)))
}

/// Whether `[at, at + len)` is committed memory (streamed textures may be
/// unmapped until their pages arrive).
pub(crate) fn committed(at: *const u8, len: usize) -> bool {
    if by_query() {
        return committed_by_query(at, len);
    }
    if len == 0 {
        return true;
    }
    // (`VICTORY_COMMITTED_CACHE`: what is known to be there is not asked of
    // the kernel again; the idea of xcl-dev/xcl 3e04ddb464.)
    let cache = crate::known_committed::mode();
    if cache == 0 {
        let (there, of) = readable(at as usize, len, true);
        return there == of;
    }
    if cache == 2 && crate::known_committed::known(at as usize, len) {
        return true;
    }
    let before = crate::known_committed::before();
    let asked = std::time::Instant::now();
    let (there, of) = readable(at as usize, len, true);
    crate::known_committed::asked(asked.elapsed().as_nanos() as u64);
    if there == of && cache == 2 {
        crate::known_committed::remember(at as usize, len, before);
    }
    there == of
}

/// Whether the two questions above and below are put to `VirtualQuery`, as
/// they were (`VICTORY_COMMITTED_QUERY=1`). `VirtualQuery` answers with the
/// length of the run of pages in the same state, which it finds by walking
/// the page tables to the run's end: 8.8 ms for one question in the title's
/// 1.1 GB block (round 6). The pass over the heap's views asks three or
/// more of them for every texture slot that is due, 3,000 slots a frame
/// when the card has no room (run 75): that pass then ran 208-264 ms, and
/// while it ran the submitting thread's write-watch askings waited behind
/// the walks (run 76: 8-22 askings a frame of 6-21 ms each, 46-172 ms).
fn by_query() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COMMITTED_QUERY").is_some_and(|v| v == "1"))
}

/// Of the kernel's pages that hold `[at, at + len)` (`len > 0`): how many
/// can be read, and how many there are; with `all`, it stops at the first
/// that cannot. One question to the kernel for up to 256 pages at once
/// (`QueryWorkingSetEx`: the state of each page asked about, no walk); a
/// page not in the working set may still be there (never touched, or
/// trimmed), and a one-byte read through the kernel says.
/// A page that is committed and may not be read counts as not there, which
/// is what the callers ask for: they read or write the memory next.
fn readable(at: usize, len: usize, all: bool) -> (usize, usize) {
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    const KERNEL_PAGE: usize = 4096;
    let (first, last) = (at / KERNEL_PAGE, at.saturating_add(len - 1) / KERNEL_PAGE);
    let of = last - first + 1;
    let mut there = 0;
    // SAFETY: plain data.
    let mut info: [PSAPI_WORKING_SET_EX_INFORMATION; 256] = unsafe { std::mem::zeroed() };
    let mut page = first;
    while page <= last {
        let n = (last - page + 1).min(info.len());
        for (i, entry) in info[..n].iter_mut().enumerate() {
            entry.VirtualAddress = ((page + i) * KERNEL_PAGE) as *mut _;
        }
        // SAFETY: `n` entries of the size given; our own process.
        let asked = unsafe {
            K32QueryWorkingSetEx(
                GetCurrentProcess(),
                info.as_mut_ptr().cast(),
                (n * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32,
            )
        } != 0;
        for (i, entry) in info[..n].iter().enumerate() {
            // Bit 0 of the answer: the page is in the working set.
            // SAFETY: plain data the query filled in.
            let valid = asked && unsafe { entry.VirtualAttributes.Flags } & 1 != 0;
            let mut byte = [0u8];
            // (A block the card owns is there, and is not pulled back for
            // this look: `crate::gpu_owned`, from RedLightDOWN/VIvidia
            // 0c14ae5eff.)
            let at = (page + i) * KERNEL_PAGE;
            if valid
                || crate::gpu_owned::is_owned_block(at / crate::gpu_owned::BLOCK)
                || crate::host::read_into(at as *const u8, &mut byte)
            {
                there += 1;
            } else if all {
                return (there, of);
            }
        }
        page += n;
    }
    (there, of)
}

fn committed_by_query(at: *const u8, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut p = at as usize;
    let end = p + len;
    while p < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
        if n == 0 || info.State != MEM_COMMIT {
            return false;
        }
        p = info.BaseAddress as usize + info.RegionSize;
    }
    true
}

/// How many bytes of `[at, at + len)` are committed memory: all of a
/// texture that is there, some of one streaming in (its smaller mips lie
/// at the start of its memory, and their pages are mapped first), none of
/// one not there. A texture streaming in can also have only interior
/// levels there, neither its first nor its last page (DexNom/VIctory
/// 921d8d3b): with neither of the two committed the answer is none without
/// a look at the pages between only when there are none between; else the
/// regions are walked ([`mapped_regions`]), each uncommitted run skipped
/// in one query. `VICTORY_SPARSE_TEXTURES=0`: none when neither end is
/// committed, as before ([`sparse_textures`]).
pub(crate) fn mapped_bytes(at: *const u8, len: usize) -> u64 {
    if len == 0 {
        return 0;
    }
    let start = at as usize;
    let end = start.saturating_add(len);
    if let Some(there) = by_views(start, len) {
        return there;
    }
    // (All of it known to be there, `VICTORY_COMMITTED_CACHE`: what the looks
    // below would count.)
    if crate::known_committed::mode() == 2 && !by_query() && crate::known_committed::known(start, len) {
        return len as u64;
    }
    let query = by_query();
    let ends_missing = !committed(at, 1) && !committed((end - 1) as *const u8, 1);
    if ends_missing && (!sparse_textures() || (end - 1) / 4096 - start / 4096 <= 1) {
        return 0;
    }
    if !query && !ends_missing {
        static BY_PAGE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *BY_PAGE.get_or_init(|| std::env::var_os("VICTORY_MAPPED_BY_PAGE").is_some_and(|v| v == "1")) {
            // By page, without the walk: whole pages, cut to the range.
            let (there, _) = readable(start, len, false);
            return (there as u64 * 4096).min(len as u64);
        }
        // By 64 KiB block, one page asked of each: the title's memory is
        // mapped in blocks of that size (the console's page), and the
        // answer is a measure of how much of a texture has arrived, not a
        // promise that every byte can be read (the upload reads through the
        // kernel). By page, a texture half there cost a failed kernel read
        // for each of its missing pages, every frame it stayed due: 1,663
        // textures "uploaded in part" kept the pass over the heap's views at
        // 90-160 ms a frame (run 81). `VICTORY_MAPPED_BY_PAGE=1`: by page.
        const BLOCK: usize = 64 << 10;
        let mut there = 0u64;
        let mut block = start & !(BLOCK - 1);
        while block < end {
            let (lo, hi) = (block.max(start), block.saturating_add(BLOCK).min(end));
            if readable(lo, 1, true).0 == 1 {
                there += (hi - lo) as u64;
            }
            block = block.saturating_add(BLOCK);
        }
        return there;
    }
    mapped_regions(start, end, false)
}

/// Whether any of `[start, start + len)` is committed memory: what a look
/// that only asks whether a texture has anything to show needs, the walk
/// stopped at the first committed region (DexNom/VIctory 921d8d3b's
/// `any_mapped`). The same answer as `mapped_bytes(..) != 0`, sooner.
pub(crate) fn any_mapped(start: usize, len: usize) -> bool {
    let end = start.saturating_add(len);
    if start == end {
        return false;
    }
    if let Some(there) = by_views(start, len) {
        return there != 0;
    }
    if !sparse_textures() {
        return mapped_bytes(start as *const u8, len) != 0;
    }
    if committed(start as *const u8, 1) {
        return true;
    }
    (end - 1) / 4096 > start / 4096 && mapped_regions(start, end, true) > 0
}

/// Streamed textures lie in views of physical pages, of which the runtime
/// knows which are there: one look, where the host was asked for every
/// 64 KiB of the texture (and once more for each that is not there).
/// `VICTORY_MAPPED_BY_VIEWS=0`: the host is asked, as before.
fn by_views(start: usize, len: usize) -> Option<u64> {
    static BY_VIEWS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*BY_VIEWS.get_or_init(|| std::env::var_os("VICTORY_MAPPED_BY_VIEWS").is_none_or(|v| v != "0")) {
        return None;
    }
    crate::inplace::shown_bytes(start, len)
}

/// Whether a texture with only interior pages committed counts as there
/// ([`mapped_bytes`], [`any_mapped`]; DexNom/VIctory 921d8d3b). On by
/// default; `VICTORY_SPARSE_TEXTURES=0`: neither end committed is none, and
/// the walk counts committed pages that may not be read, as before.
fn sparse_textures() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SPARSE_TEXTURES").is_none_or(|v| v != "0"))
}

/// The committed bytes of `[start, end)` by `VirtualQuery`, a region (a run
/// of pages in the same state) a query; committed pages that may not be
/// read (`PAGE_NOACCESS`, `PAGE_GUARD`) do not count (with
/// [`sparse_textures`]). With `first_only`, it stops at the first
/// committed region (DexNom/VIctory 921d8d3b).
fn mapped_regions(start: usize, end: usize, first_only: bool) -> u64 {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery};
    let readable_only = sparse_textures();
    let (mut p, mut there) = (start, 0u64);
    while p < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize).min(end);
        if n == 0 || next <= p {
            break;
        }
        if info.State == MEM_COMMIT && (!readable_only || info.Protect & (PAGE_NOACCESS | PAGE_GUARD) == 0) {
            there += (next - p) as u64;
            if first_only {
                break;
            }
        }
        p = next;
    }
    there
}

/// The staging state of a title texture, made on first use.
fn staging(resource: This, copy: &crate::resource::HostTexture, first: u32) -> Option<Arc<Staging>> {
    let texture = &copy.texture;
    // Asked before the table is locked: the sweep lets go of a staging
    // buffer with its texture's host side locked, in that order.
    let on_demand = crate::resource::host_tiled(resource).is_some();
    // The table is looked at, and let go while the staging is made (its
    // upload memory may take long to come: one thread making it held every
    // other that wanted staging), then taken again to note it; one another
    // thread noted meanwhile is taken instead. (From cxchhh/victory-gta6
    // d9cc1cf99.)
    let fits = |s: &Arc<Staging>| s.first <= first.max(copy.base) && s.serial == copy.serial;
    {
        // (Under the readers' lock: a table not made yet holds none.)
        let map = crate::lockstat::read(crate::lockstat::L::Staging, &STAGING);
        if let Some(s) = map.as_ref().and_then(|map| map.get(&(resource as usize))).filter(|s| fits(s)) {
            return Some(s.clone());
        }
    }
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    let Some(layout) = crate::resource::texture_layout(&desc).map(|t| t.planes[0].layout.clone())
    else {
        once!(
            ?desc,
            "texture contents without a console layout not uploaded"
        );
        return None;
    };
    // From cocainebunnylaboratories/cblvictoryvi 925633ccb: the XOR modes
    // have addresses for the console's pipes; with `VICTORY_XOR_SWIZZLE=0`
    // they have none and are refused here as before.
    if !layout.addressable() {
        once!(?desc, "texture contents in a layout without addressing not uploaded");
        return None;
    }
    let host = host()?;
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let level0 = copy.base;
    let mips = level0 + u32::from(d.MipLevels);
    let first = crate::resource::read_from(&layout, first).max(level0).min(mips - 1);
    let read = layout.bytes_from(first) as usize;
    let count = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        mips - first
    } else {
        (mips - first) * u32::from(d.DepthOrArraySize)
    };
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
    let mut rows = vec![0u32; count as usize];
    let mut total = 0;
    // SAFETY: outputs for `count` subresources.
    unsafe {
        host.device.GetCopyableFootprints(
            &d,
            first - level0,
            count,
            0,
            Some(footprints.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            None,
            Some(&mut total),
        );
    }
    let bytes = staging_bytes(host, total, |card| {
        format!(
            "staging of {resource:?} {}x{}x{} f{}{}",
            d.Width,
            d.Height,
            d.DepthOrArraySize,
            d.Format.0,
            if card { " (card memory)" } else { "" }
        )
    })?;
    tracing::debug!(?desc, total, "texture contents uploaded from title memory");
    STAGED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let s = Arc::new(Staging {
        held: Mutex::new(Some(Arc::new(bytes))),
        filled: std::sync::atomic::AtomicU64::new(crate::host::moment()),
        lost: std::sync::atomic::AtomicBool::new(false),
        #[cfg(feature = "diagnostics")]
        size: total,
        footprints,
        rows,
        layout,
        mips,
        first,
        level0,
        read,
        serial: copy.serial,
        holds: copy.holds.clone(),
        once: std::sync::atomic::AtomicBool::new(once() && !on_demand && PICKING.get().is_some()),
        bytes: total,
        shape: desc.shape(),
        memory,
        last: Mutex::default(),
        dirty: std::sync::atomic::AtomicBool::new(true),
        uploaded: std::sync::atomic::AtomicBool::new(false),
        upload_frame: std::sync::atomic::AtomicU64::new(0),
        used: std::sync::atomic::AtomicU64::new(crate::host::moment()),
        expected: std::sync::atomic::AtomicU64::new(0),
        on_demand,
        detiled: std::sync::atomic::AtomicU32::new(0),
        judged: [const { std::sync::atomic::AtomicU64::new(0) }; 2],
        waiting: std::sync::atomic::AtomicU64::new(0),
        why: if PICKING.get().is_some() { crate::upstat::CAUSE.get() } else { crate::upstat::TABLE },
        same: std::sync::atomic::AtomicBool::new(false),
    });
    let mut map = crate::lockstat::write(crate::lockstat::L::Staging, &STAGING);
    let map = map.get_or_insert_with(HashMap::new);
    if let Some(other) = map.get(&(resource as usize)).filter(|o| fits(o)) {
        return Some(other.clone());
    }
    map.insert(resource as usize, s.clone());
    live_add(resource as usize, memory as usize);
    Some(s)
}

#[cfg(test)]
mod title_memory_tests {
    use super::with_title;

    /// From Vice-Tay 26aeded.
    #[test]
    fn a_zero_sparse_read_keeps_the_digest_of_the_staged_texels() {
        use super::{Last, digest};
        let mut last = Last::default();
        let missing = [0; 128];
        let visible = [0x7a; 128];

        assert!(last.accept_partial_with(&missing, true).is_none());
        assert_eq!(last.hash, None, "an empty first read must remain eligible for another upload");
        assert_eq!(last.accept_partial_with(&visible, true), Some(digest(&visible)));
        assert!(last.accept_partial_with(&missing, true).is_none());
        assert_eq!(last.hash, Some(digest(&visible)));
        assert_ne!(last.hash, Some(digest(&missing)), "a later complete zero texture still needs detiling");
        assert!(last.accept_partial_with(&visible, true).is_none());
    }

    /// An upload staged from a level on names no larger level as held
    /// ([`super::upload_held`]): what the title holds below it by the time
    /// of the detiling is left to the next upload.
    #[test]
    fn levels_below_the_first_staged_are_not_held() {
        use super::held_from;
        assert_eq!(held_from(0b1111_1000, 3), 0b1111_1000);
        assert_eq!(held_from(0b1111_1110, 3), 0b1111_1000);
        assert_eq!(held_from(0b1111_1110, 0), 0b1111_1110);
        assert_eq!(held_from(u32::MAX, 31), 1 << 31);
        assert_eq!(held_from(u32::MAX, 32), 0);
    }

    /// A texture of which only interior 64 KiB blocks are committed (a
    /// streamed texture with its middle levels there, neither its first
    /// nor its last page) counts those bytes, and has something to show;
    /// with the block taken away again, nothing (DexNom/VIctory 921d8d3b's
    /// test, brought over).
    #[test]
    fn a_texture_with_only_interior_pages_counts_its_resident_bytes() {
        use windows_sys::Win32::System::Memory::*;
        const BLOCK: usize = 64 << 10;
        // SAFETY: this private reservation is ours throughout the test.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), 5 * BLOCK, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            let middle = base.add(2 * BLOCK);
            assert_eq!(VirtualAlloc(middle.cast(), BLOCK, MEM_COMMIT, PAGE_READWRITE), middle.cast());
            assert_eq!(super::mapped_bytes(base, 5 * BLOCK), BLOCK as u64);
            assert!(super::any_mapped(base as usize, 5 * BLOCK));
            assert_eq!(super::mapped_bytes(base.add(BLOCK - 3), 2 * BLOCK + 9), BLOCK as u64);
            assert_eq!(super::mapped_bytes(base, 2 * BLOCK), 0);
            assert!(!super::any_mapped(base as usize, 2 * BLOCK));
            assert_ne!(VirtualFree(middle.cast(), BLOCK, MEM_DECOMMIT), 0);
            assert_eq!(super::mapped_bytes(base, 5 * BLOCK), 0);
            assert!(!super::any_mapped(base as usize, 5 * BLOCK));
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    /// Title memory whose tail is reserved and not committed reads through
    /// the copy as its bytes and then zeros, without a fault; so does
    /// memory a page of which is taken away between two reads, and the
    /// zeros are zeros whatever the read buffer held before.
    #[test]
    fn an_uncommitted_tail_reads_as_zeros() {
        use windows_sys::Win32::System::Memory::*;
        const HEAD: usize = 0xb_0000;
        const SIZE: usize = 0x20_0000;
        // SAFETY: a private reservation of our own; only committed pages
        // are written in place, and nothing else reads them in place.
        unsafe {
            // The read buffer holds something else first.
            let other = vec![0x77u8; SIZE];
            with_title(other.as_ptr(), SIZE, |bytes| assert!(bytes.iter().all(|&b| b == 0x77)));
            let base = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            assert_eq!(VirtualAlloc(base.cast(), HEAD, MEM_COMMIT, PAGE_READWRITE), base.cast());
            base.write_bytes(0x5a, HEAD);
            with_title(base, SIZE, |bytes| {
                assert!(bytes[..HEAD].iter().all(|&b| b == 0x5a), "what is mapped");
                assert!(bytes[HEAD..].iter().all(|&b| b == 0), "what is not: zeros");
            });
            // The title takes a page in the middle away: zeros from then
            // on, the rest as before.
            assert_ne!(VirtualFree(base.add(0x4_0000).cast(), 0x1_0000, MEM_DECOMMIT), 0);
            with_title(base, SIZE, |bytes| {
                assert!(bytes[..0x4_0000].iter().all(|&b| b == 0x5a));
                assert!(bytes[0x4_0000..0x5_0000].iter().all(|&b| b == 0));
                assert!(bytes[0x5_0000..HEAD].iter().all(|&b| b == 0x5a));
                assert!(bytes[HEAD..].iter().all(|&b| b == 0));
            });
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    /// The texture both device-loss runs named last (16 texels wide, 4 or 8
    /// high, format 10, layout 0x100, console flags 0x300000; its memory
    /// began 0x300 into a page in run 73 and 0x700 in run 72, and here also
    /// 0xf00, so that a page line runs through it): what the detiling is
    /// given and what it writes are the same read in place and read through
    /// the copy, and the rows it writes end where the staging buffer the
    /// host sizes for it ends (896 bytes for 4 rows of 128 bytes 256 apart,
    /// 1,920 for 8).
    #[test]
    fn the_small_texture_of_runs_72_and_73_detiles_the_same_both_ways() {
        use windows_sys::Win32::System::Memory::*;
        for (height, within) in [(4u32, 0x300usize), (8, 0x700), (4, 0xf00), (8, 0xf00)] {
            // The description as the log printed it, word for word.
            let words: [u32; 14] = [3, 0, 0, 0, 16, 0, height, 65537, 10, 1, 0, 256, 3_145_728, 0];
            // SAFETY: fourteen words are a resource description (56 bytes,
            // plain numbers).
            let desc: crate::resource::ResourceDesc = unsafe { std::mem::transmute(words) };
            let layout = crate::resource::texture_layout(&desc)
                .expect("a console layout")
                .planes[0]
                .layout
                .clone();
            let size = layout.size as usize;
            let (row, pitch) = (16 * 8, 256usize);
            assert!(size >= row * height as usize, "the layout holds every texel");
            // Committed pages and a reserved one after them; the texture
            // begins `within` bytes into the first, as the title placed it.
            // SAFETY: our own reservation; the committed part is written
            // and read in place, by this thread alone.
            unsafe {
                let pages = size.div_ceil(4096) + 1;
                let base = VirtualAlloc(std::ptr::null(), (pages + 1) * 4096, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
                assert!(!base.is_null());
                assert_eq!(VirtualAlloc(base.cast(), pages * 4096, MEM_COMMIT, PAGE_READWRITE), base.cast());
                for i in 0..pages * 4096 {
                    base.add(i).write((i * 7 + i / 251) as u8);
                }
                let memory = base.add(within);
                let in_place = std::slice::from_raw_parts(memory, size);
                // The bytes: the same in place and through the copy.
                with_title(memory, size, |copied| assert_eq!(copied, in_place));
                // What the detiling writes: the same, and inside the bytes
                // the host's staging buffer for this texture has.
                let staged = (height as usize - 1) * pitch + row;
                assert_eq!(staged, if height == 4 { 896 } else { 1920 });
                let detile = |tiled: &[u8]| {
                    // The slice `Staging::detile` hands over: whole rows.
                    let mut linear = vec![0xeeu8; pitch * height as usize];
                    layout
                        .detile(tiled, 0, 0, &mut linear, pitch, pitch * height as usize)
                        .expect("detiled");
                    linear
                };
                let direct = detile(in_place);
                let through = with_title(memory, size, |copied| detile(copied));
                assert_eq!(direct, through);
                for y in 0..height as usize {
                    assert!(direct[y * pitch..][..row].iter().any(|&b| b != 0xee), "row {y} written");
                    assert!(direct[y * pitch + row..(y + 1) * pitch].iter().all(|&b| b == 0xee), "nothing past row {y}");
                }
                // A buffer of exactly the staged bytes is enough.
                let mut exact = vec![0u8; staged];
                layout
                    .detile(in_place, 0, 0, &mut exact, pitch, pitch * height as usize)
                    .expect("the staging buffer's bytes are enough");
                assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
            }
        }
    }
}

/// Textures made over one the host copied into (after xcl-dev/xcl 0b985d7e0).
#[cfg(test)]
mod made_over_tests {
    use super::*;

    fn desc(width: u32, filler: u32) -> [u32; 14] {
        [3, filler, 0, 0, width, 0, width, 0x8_0001, 98, 1, 0, 0x105, 0, filler]
    }

    /// Only a live texture the host copied into, at the same address with
    /// the same description (filler words aside), is inherited from; its
    /// release or the heir's own ends the wait.
    #[test]
    fn an_heir_is_only_made_over_a_like_host_written_texture() {
        if !gpu_write_inherit() {
            return;
        }
        // Keys of no resource, never dereferenced.
        let (old, new, other) = (0x7E57_0000_1000usize, 0x7E57_0000_2000usize, 0x7E57_0000_3000usize);
        let address = 0x7E57_1000_0000u64;
        HOST_WRITTEN_AT.lock().unwrap().insert(address, (1 << 16, 128, 128, 0x8_0001, 98, old, heir_key(&desc(128, 0))));
        let made = INHERITED[0].load(std::sync::atomic::Ordering::Relaxed);
        made_over(other, address, &desc(64, 0));
        assert!(!heir(other), "another description");
        made_over(other, address + 0x1000, &desc(128, 0));
        assert!(!heir(other), "another address");
        made_over(old, address, &desc(128, 0));
        assert!(!heir(old), "itself");
        made_over(new, address, &desc(128, 0x55));
        assert!(heir(new), "alike but for the filler");
        assert!(INHERITED[0].load(std::sync::atomic::Ordering::Relaxed) > made, "counted");
        forget(old);
        assert!(!heir(new), "the old one released");
        assert!(HOST_WRITTEN_AT.lock().unwrap().get(&address).is_none());
        HOST_WRITTEN_AT.lock().unwrap().insert(address, (1 << 16, 128, 128, 0x8_0001, 98, old, heir_key(&desc(128, 0))));
        made_over(new, address, &desc(128, 0));
        assert!(heir(new));
        forget(new);
        assert!(!heir(new), "the heir released");
        forget(old);
    }

    /// A host copy takes another's levels from that one's level `shift` on.
    #[test]
    fn a_host_copy_is_alike_from_a_level() {
        let d = |width: u64, height: u32, levels: u16, layers: u16| D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: width,
            Height: height,
            DepthOrArraySize: layers,
            MipLevels: levels,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_BC7_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        assert!(alike_from(&d(256, 256, 9, 1), &d(256, 256, 9, 1), 0));
        assert!(alike_from(&d(64, 64, 7, 1), &d(256, 256, 9, 1), 2));
        assert!(alike_from(&d(64, 64, 3, 1), &d(256, 256, 9, 1), 2));
        assert!(!alike_from(&d(64, 64, 8, 1), &d(256, 256, 9, 1), 2), "a level the old copy lacks");
        assert!(!alike_from(&d(128, 128, 7, 1), &d(256, 256, 9, 1), 2), "another size");
        assert!(!alike_from(&d(256, 256, 9, 2), &d(256, 256, 9, 1), 0), "other layers");
        let mut other = d(256, 256, 9, 1);
        other.Format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_BC3_UNORM;
        assert!(!alike_from(&d(256, 256, 9, 1), &other, 0), "another format");
    }
}

#[cfg(test)]
mod prelude_upload_tests {
    use super::claim_upload;
    use std::sync::atomic::{AtomicBool, Ordering::Release};

    #[test]
    fn first_upload_clean_skip_and_immediate_same_frame_reupload() {
        let uploaded = AtomicBool::new(false);
        let dirty = AtomicBool::new(true);
        // Frame 1: the first upload, after refresh() detiled into staging.
        assert_eq!(claim_upload(&uploaded, &dirty), Some(true));
        // A second list of the same submission does not copy again.
        assert_eq!(claim_upload(&uploaded, &dirty), None);
        // Frame 2: unchanged.
        assert_eq!(claim_upload(&uploaded, &dirty), None);
        // Frame 3: changed, detiled before the claim: uploaded that frame.
        dirty.store(true, Release);
        assert_eq!(claim_upload(&uploaded, &dirty), Some(false));
        // Frame 4: changed again: uploaded again, never every other frame.
        dirty.store(true, Release);
        assert_eq!(claim_upload(&uploaded, &dirty), Some(false));
    }

    #[test]
    fn three_buffer_ring_never_displays_stale_frame() {
        let ring: [(AtomicBool, AtomicBool); 3] = std::array::from_fn(|_| (AtomicBool::new(false), AtomicBool::new(true)));
        let mut gpu_frame = [0u32; 3];
        // A Bink-like ring of three buffers, frame 5 held once.
        let schedule = [
            (0, 1, true),
            (1, 2, true),
            (2, 3, true),
            (0, 4, true),
            (1, 5, true),
            (1, 5, false),
            (2, 6, true),
            (0, 7, true),
            (1, 8, true),
            (2, 9, true),
            (0, 10, true),
            (1, 11, true),
        ];
        for (slot, video_frame, changed) in schedule {
            let (uploaded, dirty) = &ring[slot];
            if changed {
                dirty.store(true, Release);
            }
            if claim_upload(uploaded, dirty).is_some() {
                gpu_frame[slot] = video_frame;
            }
            assert_eq!(gpu_frame[slot], video_frame, "slot {slot} showed a stale frame");
        }
    }
}

/// How long this PC's card takes to make the allocations a staged texture needs, for
/// `cargo test -p victory-gpu allocation_costs -- --ignored --nocapture`.
#[cfg(test)]
mod allocation_costs {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    fn texture(size: u32) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size),
            Height: size,
            DepthOrArraySize: 1,
            MipLevels: 0,
            Format: DXGI_FORMAT_BC7_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        }
    }

    fn buffer(size: u64) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        }
    }

    fn committed(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, flags: D3D12_HEAP_FLAGS, desc: &D3D12_RESOURCE_DESC) -> ID3D12Resource {
        let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
        let state = if kind == D3D12_HEAP_TYPE_UPLOAD { D3D12_RESOURCE_STATE_GENERIC_READ } else { D3D12_RESOURCE_STATE_COMMON };
        let mut out = None;
        // SAFETY: plain creation.
        unsafe { device.CreateCommittedResource(&heap, flags, desc, state, None, &mut out) }.expect("committed");
        out.unwrap()
    }

    fn timed(what: &str, n: usize, threads: usize, make: &(dyn Fn(usize) -> ID3D12Resource + Sync)) {
        let began = std::time::Instant::now();
        let all: Vec<_> = std::thread::scope(|s| {
            (0..threads)
                .map(|t| s.spawn(move || (t..n).step_by(threads).map(make).collect::<Vec<_>>()))
                .collect::<Vec<_>>()
                .into_iter()
                .flat_map(|h| h.join().unwrap())
                .collect()
        });
        let took = began.elapsed().as_secs_f64() * 1e3;
        println!("{what}, {threads} thread(s): {n} in {took:.1} ms, {:.0} us each", took * 1e3 / n as f64);
        drop(all);
    }

    /// What a look at how much of a texture is there costs: by questions to
    /// the host, and by the runtime's record of its views.
    #[test]
    #[ignore = "a measurement, not a check"]
    fn look_costs() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        const BLOCK: usize = 64 << 10;
        for (name, blocks, there) in [("350 KB, all there", 6, 6), ("22 MB, all there", 350, 350), ("22 MB, 1 MB there", 350, 16)] {
            let make = || {
                // SAFETY: a reservation of our own, of which the first part
                // is committed and touched.
                unsafe {
                    let at = VirtualAlloc(std::ptr::null(), blocks * BLOCK, MEM_RESERVE, PAGE_READWRITE);
                    VirtualAlloc(at, there * BLOCK, MEM_COMMIT, PAGE_READWRITE);
                    std::ptr::write_bytes(at.cast::<u8>(), 1, there * BLOCK);
                    at as usize
                }
            };
            let (asked, noted) = (make(), make());
            for block in 0..there {
                crate::title_memory_view(noted + block * BLOCK, BLOCK, 9, 0);
            }
            for (how, at) in [("asking the host", asked), ("by the views", noted)] {
                const N: u32 = 200;
                let began = std::time::Instant::now();
                for _ in 0..N {
                    assert_eq!(super::mapped_bytes(at as *const u8, blocks * BLOCK), (there * BLOCK) as u64);
                }
                println!("{name}, {how}: {:.1} us a look", began.elapsed().as_secs_f64() * 1e6 / f64::from(N));
            }
            crate::inplace::views_gone(noted, blocks * BLOCK);
        }
    }

    /// The digest tells every length and every changed byte apart, zeros
    /// among them.
    #[test]
    fn a_digest_tells_bytes_apart() {
        use super::digest;
        let zeros = [0u8; 400];
        let mut seen: Vec<super::Digest> = (0..400).map(|n| digest(&zeros[..n])).collect();
        for at in 0..400 {
            for value in [1u8, 0x80, 0xff] {
                let mut bytes = zeros;
                bytes[at] = value;
                seen.push(digest(&bytes));
            }
        }
        let text: Vec<u8> = (0..400u32).map(|i| ((i * 37) >> 2) as u8).collect();
        for at in 0..399 {
            let mut bytes = text.clone();
            bytes.swap(at, at + 1);
            if bytes != text {
                seen.push(digest(&bytes));
            }
        }
        seen.push(digest(&text));
        let n = seen.len();
        seen.sort_unstable_by_key(|d| d.0);
        seen.dedup();
        assert_eq!(seen.len(), n);
        assert_eq!(digest(&text), digest(&text.clone()));
    }

    /// What a texture met for the first time costs, by step, in
    /// milliseconds a megabyte on one thread: for whether a store of
    /// detiled copies on disk could be worth it (its key is a hash of the
    /// title's bytes, so reading and hashing them stay; `VICTORY_BENCH_FILE`
    /// is a big file to read past the system's cache).
    #[test]
    #[ignore = "a measurement, not a check"]
    fn cold_texture_costs() {
        let Some(host) = crate::host::host() else { return };
        let desc = [3u32, 0, 0, 0, 1024, 0, 1024, 0xb_0001, 98, 1, 0, 0x105, 0, 0];
        // SAFETY: 56 bytes in the description's layout.
        let desc = unsafe { desc.as_ptr().cast::<crate::resource::ResourceDesc>().read_unaligned() };
        let layout = crate::resource::texture_layout(&desc).unwrap().planes[0].layout.clone();
        let size = layout.size as usize;
        let title: Vec<u8> = (0..size).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        let (_buffer, up) = host.upload_buffer(2 * layout.size).unwrap();
        // SAFETY: the mapping.
        let up = unsafe { std::slice::from_raw_parts_mut(up, 2 * size) };
        let mut read = vec![0u8; size];
        const N: u32 = 200;
        let per_mb = |t: std::time::Duration| t.as_secs_f64() * 1e3 / (f64::from(N) * size as f64 / 1e6);
        let timed = |what: &str, f: &mut dyn FnMut()| {
            f();
            let started = std::time::Instant::now();
            (0..N).for_each(|_| f());
            println!("{what}: {:.3} ms/MB", per_mb(started.elapsed()));
        };
        timed("read through the kernel or a safe copy", &mut || {
            std::hint::black_box(crate::host::read_into(title.as_ptr(), &mut read));
        });
        timed("blake3", &mut || {
            std::hint::black_box(blake3::hash(&title));
        });
        timed("digest", &mut || {
            std::hint::black_box(super::digest(&title));
        });
        timed("detiled into upload memory", &mut || {
            let mut at = 0;
            for (mip, m) in layout.mips.iter().enumerate() {
                let pitch = (m.width as usize * 16).next_multiple_of(256);
                let len = pitch * m.height as usize;
                layout.detile(&title, mip as u32, 0, &mut up[at..at + len], pitch, len).unwrap();
                at += len.next_multiple_of(512);
            }
        });
        timed("copied into upload memory", &mut || up[..size].copy_from_slice(&title));
        if let Some(file) = std::env::var_os("VICTORY_BENCH_FILE") {
            use std::os::windows::fs::{FileExt, OpenOptionsExt};
            const NO_BUFFERING: u32 = 0x2000_0000;
            let file = std::fs::OpenOptions::new().read(true).custom_flags(NO_BUFFERING).open(file).unwrap();
            let len = file.metadata().unwrap().len();
            let mut block = vec![0u8; size + 4096];
            let skew = block.as_ptr().align_offset(4096);
            let n = size / 4096 * 4096;
            let mut at = 0u64;
            timed("read from the disk, one request at a time", &mut || {
                at = (at + 7919 * 4096 * 64) % (len - n as u64) / 4096 * 4096;
                file.seek_read(&mut block[skew..skew + n], at).unwrap();
            });
        }
    }

    #[test]
    #[ignore = "a measurement, not a check"]
    fn allocation_costs() {
        let Some(host) = crate::host::host() else { return };
        let device = &host.device;
        let not_zeroed = D3D12_HEAP_FLAG_CREATE_NOT_ZEROED;
        const N: usize = 1000;
        for size in [128u32, 512, 1024] {
            let (t, b) = (texture(size), buffer(u64::from(size * size) * 4 / 3 + 65536));
            println!("-- BC7 {size}x{size}");
            for threads in [1, 4, 8] {
                timed("texture committed", N, threads, &|_| committed(device, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_FLAG_NONE, &t));
                timed("texture committed not zeroed", N, threads, &|_| committed(device, D3D12_HEAP_TYPE_DEFAULT, not_zeroed, &t));
                let mapped = |flags| {
                    let b = &b;
                    move |_| {
                        let r = committed(device, D3D12_HEAP_TYPE_UPLOAD, flags, b);
                        let mut data = std::ptr::null_mut();
                        // SAFETY: a live upload buffer.
                        unsafe { r.Map(0, None, Some(&mut data)) }.unwrap();
                        // SAFETY: the first byte of the mapping (its first touch).
                        unsafe { data.cast::<u8>().write_volatile(1) };
                        r
                    }
                };
                timed("staging committed and mapped", N, threads, &mapped(D3D12_HEAP_FLAG_NONE));
                timed("staging committed and mapped, not zeroed", N, threads, &mapped(not_zeroed));
            }
            // SAFETY: plain query.
            let info = unsafe { device.GetResourceAllocationInfo(0, &[t]) };
            let per_heap = ((64u64 << 20) / info.SizeInBytes).max(1) as usize;
            let heaps: Vec<ID3D12Heap> = (0..N.div_ceil(per_heap))
                .map(|_| {
                    let desc = D3D12_HEAP_DESC {
                        SizeInBytes: per_heap as u64 * info.SizeInBytes,
                        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES | not_zeroed,
                        ..Default::default()
                    };
                    let mut heap = None;
                    // SAFETY: plain creation.
                    unsafe { device.CreateHeap(&desc, &mut heap) }.expect("heap");
                    heap.unwrap()
                })
                .collect();
            let place = |i: usize| {
                let mut out: Option<ID3D12Resource> = None;
                let at = (i % per_heap) as u64 * info.SizeInBytes;
                // SAFETY: a part of a live heap no other texture has.
                unsafe { device.CreatePlacedResource(&heaps[i / per_heap], at, &t, D3D12_RESOURCE_STATE_COMMON, None, &mut out) }.expect("placed");
                out.unwrap()
            };
            timed("texture placed in 64 MB heaps", N, 1, &place);
            timed("texture placed in 64 MB heaps", N, 8, &place);
        }
    }
}

#[cfg(test)]
mod partial_tests {
    use super::partial_due;

    /// A partly mapped texture read with the bytes its pages held before
    /// its texels landed is read again the frame after the guards see the
    /// write, not 30 frames later; with no write, every 30th frame.
    /// From ProjectLeonida/mandy 8fb974878
    #[test]
    fn a_partly_mapped_texture_is_read_again_after_a_write() {
        assert!(partial_due(None, 100, false));
        assert!(partial_due(None, 100, true));
        assert!(!partial_due(Some(100), 100, true));
        assert!(partial_due(Some(100), 101, true));
        assert!(!partial_due(Some(100), 101, false));
        assert!(!partial_due(Some(100), 129, false));
        assert!(partial_due(Some(100), 130, false));
    }
}

#[cfg(test)]
mod live_tests {
    use super::next_after;

    /// The next texture in use above an address, below a limit; one that
    /// starts at the address itself (memory both read as a stream and
    /// sampled) does not end the stream (`VICTORY_STREAM_BOUND`).
    #[test]
    fn the_next_texture_above_an_address_ends_its_stream() {
        let set: std::collections::BTreeSet<(usize, usize)> = [(0x1000, 1), (0x5000, 2), (0x5000, 3), (0x9000, 4)].into();
        assert_eq!(next_after(&set, 0x2000, 0x10000), Some(0x5000));
        assert_eq!(next_after(&set, 0x1000, 0x10000), Some(0x5000));
        assert_eq!(next_after(&set, 0x5000, 0x10000), Some(0x9000));
        assert_eq!(next_after(&set, 0x5000, 0x9000), None, "not at the limit");
        assert_eq!(next_after(&set, 0x9000, usize::MAX), None);
        assert_eq!(next_after(&set, usize::MAX, usize::MAX), None);
    }
}
