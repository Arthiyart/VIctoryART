//! Heaps, committed and placed resources, and resource sizes.
//!
//! Heaps and resources are host memory and a resource's GPU address is its
//! CPU address, as on the console; textures also get a host copy, and
//! buffers a host copy when a draw reads them (`shadow`).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_void;
use std::ptr::NonNull;

use victory_formats::texture;

use crate::object::{
    self, E_INVALIDARG, E_OUTOFMEMORY, HEAP, HRESULT, Iid, Object, RESOURCE, S_OK, Table, This,
    guid,
};

/// The interfaces every device child also answers for.
pub(crate) const PAGEABLE_IIDS: [Iid; 3] = [
    guid(
        0x63ee58fb,
        0x1268,
        0x4835,
        [0x86, 0xda, 0xf0, 0x08, 0xce, 0x62, 0xf0, 0xd6],
    ),
    guid(
        0x905db94b,
        0xa00c,
        0x4140,
        [0x9d, 0xf5, 0x2b, 0x64, 0xca, 0x9e, 0xa3, 0x57],
    ),
    guid(
        0xc4fec28f,
        0x7966,
        0x4e95,
        [0x9f, 0x94, 0xf4, 0x31, 0xcb, 0x56, 0xc3, 0xb8],
    ),
];
const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x6b3b2502,
        0x6e51,
        0x45b3,
        [0x90, 0xee, 0x98, 0x84, 0x26, 0x5e, 0x8d, 0xf3],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];
const RESOURCE_IIDS: [Iid; 4] = [
    guid(
        0x696442be,
        0xa72e,
        0x4059,
        [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

const KIB_64: u64 = 64 << 10;
const MIB_4: u64 = 4 << 20;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapProperties {
    kind: u32,
    cpu_pages: u32,
    pool: u32,
    creation_nodes: u32,
    visible_nodes: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    size: u64,
    properties: HeapProperties,
    alignment: u64,
    flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResourceDesc {
    dimension: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    layout: u32,
    flags: u32,
}

#[cfg(windows)]
impl ResourceDesc {
    /// Width, height, format and levels (`crate::texstore`).
    pub(crate) fn shape(&self) -> [u32; 4] {
        [self.width as u32, self.height, self.format, u32::from(self.mip_levels)]
    }

    /// The texture of this one's levels from `base` on.
    #[allow(clippy::wrong_self_convention)]
    fn from_level(&self, base: u32) -> ResourceDesc {
        let mut d = *self;
        if base > 0 {
            d.width = (d.width >> base).max(1);
            d.height = (d.height >> base).max(1);
            d.mip_levels -= base as u16;
        }
        d
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AllocationInfo {
    size: u64,
    alignment: u64,
}

const _: () = assert!(size_of::<HeapProperties>() == 20);
const _: () = assert!(size_of::<HeapDesc>() == 48);
// placed_resource_words copies the two field spans on either side of the padding.
const _: () = assert!(std::mem::offset_of!(ResourceDesc, alignment) == 8);
const _: () = assert!(std::mem::offset_of!(ResourceDesc, flags) == 48);
const _: () = assert!(size_of::<ResourceDesc>() == 56);

const BUFFER: u32 = 1;
const TEXTURE_3D: u32 = 4;

/// Bytes per element and the element's width in texels (4 for block
/// compression), by DXGI format number. `None` for 1-bit and video
/// formats. The console adds 116/117 (10-bit float color), 118-120 (16-bit
/// depth with 8-bit stencil, two planes: 3 bytes per texel), 189 (signed
/// 10-bit color), 190 (two 4-bit channels) and 191 (24/8 color).
pub(crate) fn element(format: u32) -> Option<(u64, u64)> {
    Some(match format {
        1..=4 => (16, 1),
        5..=8 => (12, 1),
        9..=22 => (8, 1),
        23..=47 | 67 | 87..=93 | 116 | 117 | 189 | 191 => (4, 1),
        118..=120 => (3, 1),
        48..=59 | 68 | 69 | 85 | 86 | 115 => (2, 1),
        60..=65 | 190 => (1, 1),
        70..=72 | 79..=81 => (8, 4),
        73..=78 | 82..=84 | 94..=99 => (16, 4),
        _ => return None,
    })
}

/// A texture's layout in console memory, as the console's layout library
/// gives it (`victory-hle`'s `xg` serves the same): the description's
/// layout field is `0x100 | swizzle mode`, 1 linear, 0 the library's pick.
pub(crate) fn texture_layout(desc: &ResourceDesc) -> Option<texture::Texture> {
    use texture::{Dimension, Swizzle, TextureDesc};
    const TEXTURE_1D: u32 = 2;
    const TEXTURE_2D: u32 = 3;
    const RENDER_TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    let dimension = match desc.dimension {
        TEXTURE_1D => Dimension::Tex1d,
        TEXTURE_2D => Dimension::Tex2d,
        TEXTURE_3D => Dimension::Tex3d,
        _ => return None,
    };
    let swizzle = match desc.layout {
        0 if dimension == Dimension::Tex1d => Swizzle::LINEAR,
        0 if desc.flags & DEPTH != 0 => Swizzle::SW_64KB_Z_X,
        0 if desc.flags & RENDER_TARGET != 0 => Swizzle::SW_64KB_R_X,
        0 => Swizzle::SW_4KB_S,
        1 => Swizzle::LINEAR,
        l if l & !0xff == 0x100 => Swizzle(l & 0xff),
        _ => return None,
    };
    // From cocainebunnylaboratories/cblvictoryvi 925633ccb: the XOR modes
    // addressed with the console's pipes (`VICTORY_XOR_SWIZZLE`).
    crate::console::current()
        .texture(&TextureDesc {
            dimension,
            width: u32::try_from(desc.width).ok()?,
            height: desc.height,
            depth_or_array: u32::from(desc.depth_or_array_size),
            mips: u32::from(desc.mip_levels),
            format: desc.format,
            samples: desc.sample_count.max(1),
            swizzle,
        })
        .ok()
}

/// Bytes and alignment a resource takes: buffers their width (64 KiB
/// aligned), textures their console layout (formats it does not know:
/// every mip of every array slice and sample, packed, 64 KiB aligned),
/// rounded up to the alignment.
fn footprint(desc: &ResourceDesc) -> Option<AllocationInfo> {
    if desc.dimension != BUFFER
        && let Some(t) = texture_layout(desc)
    {
        // As the console: the layout's own alignment unless more is asked
        // (4 KiB for 4 KiB modes, where PC says 64 KiB).
        // The title keeps these sizes in its texture tables, and its streaming
        // asserts when they disagree with the streamed layout.
        let alignment = desc.alignment.max(t.alignment);
        if !alignment.is_power_of_two() {
            return None;
        }
        return Some(AllocationInfo {
            size: t.size.checked_next_multiple_of(alignment)?,
            alignment,
        });
    }
    let bytes = if desc.dimension == BUFFER {
        desc.width
    } else {
        let (element, block) = element(desc.format)?;
        let (depth, slices) = if desc.dimension == TEXTURE_3D {
            (u64::from(desc.depth_or_array_size), 1)
        } else {
            (1, u64::from(desc.depth_or_array_size))
        };
        let height = u64::from(desc.height);
        let mips = mip_count(desc);
        let mut chain = 0u64;
        for mip in 0..mips.min(64) {
            let w = (desc.width >> mip).max(1).div_ceil(block);
            let h = (height >> mip).max(1).div_ceil(block);
            let d = (depth >> mip).max(1);
            chain = chain.checked_add(w.checked_mul(h)?.checked_mul(d)?.checked_mul(element)?)?;
        }
        chain
            .checked_mul(slices)?
            .checked_mul(u64::from(desc.sample_count.max(1)))?
    };
    if bytes == 0 {
        return None;
    }
    let minimum = if desc.sample_count > 1 { MIB_4 } else { KIB_64 };
    let alignment = desc.alignment.max(minimum);
    if !alignment.is_power_of_two() {
        return None;
    }
    Some(AllocationInfo {
        size: bytes.checked_next_multiple_of(KIB_64)?,
        alignment,
    })
}

/// A format as the host has it. The console's 16-bit depth with stencil
/// (and its typeless views) has no PC format: the 24-bit ones stand in.
pub(crate) fn pc_format(format: u32) -> u32 {
    match format {
        118 => 45,
        119 => 46,
        120 => 47,
        other => other,
    }
}

/// The format of a texture the host GPU renders to or writes as unordered
/// access, for the title's `format`. The console's GPU does both with the
/// 16-bit colour formats B5G5R5A1 (86) and B4G4R4A4 (115), and
/// the title has full-screen targets in both; a host that refuses either use
/// (NVIDIA) refused the whole texture, so every pass that wrote it drew
/// nothing. There 8-bit RGBA stands in: the same channels in the same
/// order, every 4-bit level exact and every 5-bit level within 1/510.
/// The title also renders to R9G9B9E5 (67), which no PC GPU does: 16-bit
/// float RGBA stands in, with at least R9G9B9E5's precision and range.
/// The title's pipelines and views of such targets name the stand-in too
/// ([`view_format`], the host view checks).
/// shortcut: copies between such a target and a texture the title fills
/// itself in the 16-bit format are skipped ([`stands_in`]); convert them
/// if a pass turns out to need one.
pub(crate) fn target_format(format: u32) -> u32 {
    const STAND_INS: [(u32, u32); 3] = [(86, 28), (115, 28), (67, 10)];
    let Some(i) = STAND_INS.iter().position(|&(f, _)| f == format) else {
        return format;
    };
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::*;
        static REFUSED: std::sync::OnceLock<[bool; 3]> = std::sync::OnceLock::new();
        let refused = REFUSED.get_or_init(|| {
            STAND_INS.map(|(f, to)| {
                let Some(host) = crate::host::host() else {
                    return false;
                };
                let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
                    Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(f as i32),
                    ..Default::default()
                };
                // SAFETY: a plain query into our own structure.
                let asked = unsafe {
                    host.device.CheckFeatureSupport(
                        D3D12_FEATURE_FORMAT_SUPPORT,
                        (&raw mut support).cast(),
                        size_of_val(&support) as u32,
                    )
                };
                let both = D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0
                    | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0;
                let refused = asked.is_err() || support.Support1.0 & both != both;
                if refused {
                    tracing::info!(format = f, stand_in = to, "the host does not render to this format: a stand-in is used");
                }
                refused
            })
        });
        if refused[i] {
            return STAND_INS[i].1;
        }
    }
    format
}

/// Whether the host copy of the title texture `this` is in a stand-in
/// format ([`target_format`]): its texels are not laid out as the title's.
#[cfg(windows)]
pub(crate) fn stands_in(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let own = pc_format(resource(this).desc.format);
    target_format(own) != own
        && host_resource(this)
            // SAFETY: a live resource.
            .is_some_and(|host| unsafe { host.GetDesc() }.Format.0 as u32 == target_format(own))
}

/// Depth textures the title also asks unordered access for (the console
/// allows both; the host copy loses the unordered access): how many were
/// made, and how often such a texture was bound as the depth target,
/// cleared as depth, and asked for an unordered access view the host could
/// not give. Measured to decide what such textures need (a colour twin, or
/// to be colour textures altogether).
pub(crate) static DEPTH_UNORDERED: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Whether the title asked for both depth and unordered access for `this`.
#[cfg(windows)]
pub(crate) fn depth_and_unordered(this: This) -> bool {
    !this.is_null() && resource(this).desc.flags & 6 == 6
}

/// The colour twin of a depth texture the title also writes as unordered
/// access. The console allows both on one texture; the host gives a depth
/// texture no unordered access, so shaders write a colour texture of the
/// same size and format family instead, and one is copied into the other
/// when a side is used after the other was written
/// (`HostList::twin_use`).
/// shortcut: whole textures are copied, not the mips and slices written.
/// A depth texture with a stencil plane gets a twin for each plane (
/// the title's tiled lighting writes each pixel's material class into
/// the depth plane and masks into the stencil plane, then draws each class
/// with the depth test "equal"): the stencil plane's is copied through a
/// buffer, the depth plane's is drawn into the plane by a pass of ours
/// (`HostList::pass_plane`). Unordered access views of a multisampled
/// texture stay null.
#[cfg(windows)]
pub(crate) struct Twin {
    /// The colour texture and the state it is in, as a host copy's.
    pub(crate) colour: std::sync::Arc<HostTexture>,
    /// Which side lacks what the other was written last, after the lists
    /// submitted so far: bit 0 the depth texture, bit 1 the twin.
    pub(crate) behind: std::sync::atomic::AtomicU32,
    /// For a depth texture with a stencil plane, `colour` is the twin of
    /// that plane (8 bits a texel) and this the buffer the two are copied
    /// through: no colour format shares a family with a depth-stencil
    /// format, but the host copies between a buffer and one plane.
    pub(crate) through: Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
    /// For a depth texture with a stencil plane: the twin of its depth
    /// plane, 16 bits a texel for the console's 16-bit depth-stencil
    /// formats and a 32-bit float otherwise. No host colour format holds
    /// the bits of a 24-bit depth plane, so the two are not copied: a pass
    /// draws the twin into the plane.
    pub(crate) plane: Option<std::sync::Arc<HostTexture>>,
}

#[cfg(windows)]
impl Drop for Twin {
    fn drop(&mut self) {
        TWINS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Colour twins alive, depth textures with unordered access left without
/// one, and the copies recorded into depth textures and into twins since
/// the last frame-rate line.
#[cfg(windows)]
pub(crate) static TWINS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Depth planes drawn from their twins by the pass since the last
/// frame-rate line; and since the start, how often a depth plane's twin
/// lacked what was written to the plane (not given to it), and how often a
/// depth plane was used in the list that had written its twin, before the
/// pass (which runs when the list closes).
#[cfg(windows)]
pub(crate) static PLANES: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The colour twin of title texture `this`, if it has one.
#[cfg(windows)]
pub(crate) fn twin(this: This) -> Option<std::sync::Arc<Twin>> {
    if this.is_null() {
        return None;
    }
    hosted(this, true).and_then(|made| made.1)
}

/// The twin's texture, for the unordered access views of `this`.
#[cfg(windows)]
pub(crate) fn twin_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (_, twin) = hosted(this, true)?;
    // SAFETY: as in `host_resource`: the twin lives as long as the host
    // copy, which a depth texture keeps until the title releases it.
    twin.map(|t| unsafe { &*std::ptr::from_ref(&t.colour.texture) })
}

/// The texture of the twin of the depth plane of `this`, a depth texture
/// with a stencil plane, for the unordered access views of that plane.
#[cfg(windows)]
pub(crate) fn twin_plane_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (_, twin) = hosted(this, true)?;
    let twin = twin?;
    // SAFETY: as in `twin_resource`.
    twin.plane
        .as_ref()
        .map(|p| unsafe { &*std::ptr::from_ref(&p.texture) })
}

/// The colour twin for a texture described by `desc` whose host copy is
/// `depth`, if the title asks for depth and unordered access both and the
/// host can copy between the two: the same size, mips and slices in the
/// depth format's typeless family (R16 for 16-bit depth, R32 for 32-bit),
/// or R8 for the stencil plane of a format that has one, with unordered
/// access only. A format with a stencil plane gets a twin for its depth
/// plane too, R16 for the console's 16-bit depth-stencil formats and R32
/// otherwise. `VICTORY_DEPTH_TWINS=0` makes none (such views stay null),
/// `VICTORY_DEPTH_TWINS=stencil` only those of formats with a stencil
/// plane, `VICTORY_DEPTH_TWINS=nodepth` none for the depth planes of such
/// formats.
#[cfg(windows)]
fn twin_texture(
    desc: &ResourceDesc,
    depth: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
) -> Option<std::sync::Arc<Twin>> {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::Win32::Graphics::Direct3D12::*;
    const DEPTH_AND_UNORDERED: u32 = 6;
    const UNORDERED: u32 = 4;
    const UNORDERED_ACCESS: u32 = 0x8;
    // R32 and R16 typeless: the families of the depth formats of one plane.
    const ONE_PLANE: [u32; 2] = [39, 53];
    if desc.dimension == BUFFER || desc.flags & DEPTH_AND_UNORDERED != DEPTH_AND_UNORDERED {
        return None;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_none_or(|v| v != "0")) {
        return None;
    }
    // R32G8X24 and R24G8 typeless: depth with a stencil plane, whose twin
    // is R8 typeless.
    const WITH_STENCIL: [u32; 2] = [19, 44];
    const R8_TYPELESS: u32 = 60;
    let typeless = family(pc_format(desc.format));
    let stencil = WITH_STENCIL.contains(&typeless);
    static STENCIL_ONLY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let stencil_only = *STENCIL_ONLY
        .get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_some_and(|v| v == "stencil"));
    if !stencil && stencil_only {
        return None;
    }
    if !(stencil || ONE_PLANE.contains(&typeless)) || desc.sample_count > 1 {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    }
    let host = crate::host::host()?;
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags = UNORDERED;
    d.format = if stencil { R8_TYPELESS } else { typeless };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: the description has the host layout, as in `host_texture`;
    // the out pointer is ours.
    let made = unsafe {
        host.device.CreateCommittedResource(
            &heap,
            crate::host::not_resident(),
            (&raw const d).cast(),
            D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
            None,
            &mut texture,
        )
    };
    if let Err(e) = made {
        tracing::warn!(error = %e, desc = ?d, "no colour twin for a depth texture");
    }
    let Some(texture) = texture else {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    };
    let _ = crate::host::resident(&host.device, &texture, crate::host::NewMemory::DepthTwin);
    crate::host::name(&texture, || {
        format!("depth twin {}x{} f{}", d.width, d.height, d.format)
    });
    // The buffer a stencil plane and its twin are copied through: as big
    // as the plane's mips and slices laid out for a copy (they follow the
    // depth plane's in the texture's subresources).
    let through = if stencil {
        // SAFETY: a live texture.
        let of = unsafe { depth.GetDesc() };
        let planes = u32::from(of.MipLevels) * u32::from(of.DepthOrArraySize);
        let mut bytes = 0;
        // SAFETY: a plain query; the out pointer is ours.
        unsafe {
            host.device.GetCopyableFootprints(
                &of,
                planes,
                planes,
                0,
                None,
                None,
                None,
                Some(&mut bytes),
            );
        }
        let Some(buffer) = host.uav_buffer(bytes) else {
            TWINS[1].fetch_add(1, Relaxed);
            return None;
        };
        Some(buffer)
    } else {
        None
    };
    // The twin of the depth plane of a format with a stencil plane: R16
    // typeless (53) for the console's 16-bit depth-stencil formats (118 to
    // 120), whose shaders write 16-bit steps, R32 typeless (39) otherwise.
    static NO_PLANE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let no_plane = *NO_PLANE
        .get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_some_and(|v| v == "nodepth"));
    let plane = if stencil && !no_plane {
        d.format = if (118..=120).contains(&desc.format) {
            53
        } else {
            39
        };
        let mut texture: Option<ID3D12Resource> = None;
        // SAFETY: as for the first twin.
        let made = unsafe {
            host.device.CreateCommittedResource(
                &heap,
                crate::host::not_resident(),
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
                None,
                &mut texture,
            )
        };
        if let Err(e) = made {
            tracing::warn!(error = %e, desc = ?d, "no twin for a depth plane");
        }
        texture.map(|texture| {
            let _ = crate::host::resident(&host.device, &texture, crate::host::NewMemory::DepthPlaneTwin);
            crate::host::name(&texture, || {
                format!("depth plane twin {}x{} f{}", d.width, d.height, d.format)
            });
            std::sync::Arc::new(HostTexture::new(texture, UNORDERED_ACCESS))
        })
    } else {
        None
    };
    TWINS[0].fetch_add(1, Relaxed);
    Some(std::sync::Arc::new(Twin {
        colour: std::sync::Arc::new(HostTexture::new(texture, UNORDERED_ACCESS)),
        behind: std::sync::atomic::AtomicU32::new(0),
        through,
        plane,
    }))
}

/// The typeless format of a format's family (itself if it has none).
pub(crate) fn family(format: u32) -> u32 {
    const FAMILIES: [(u32, u32); 22] = [
        (1, 4),
        (5, 8),
        (9, 14),
        (15, 18),
        (19, 22),
        (23, 25),
        (27, 32),
        (33, 38),
        (39, 43),
        (44, 47),
        (48, 52),
        (53, 59),
        (60, 64),
        (70, 72),
        (73, 75),
        (76, 78),
        (79, 81),
        (82, 84),
        (90, 91),
        (92, 93),
        (94, 96),
        (97, 99),
    ];
    match format {
        87 => 90,
        88 => 92,
        f => FAMILIES
            .iter()
            .find(|&&(first, last)| (first..=last).contains(&f))
            .map_or(f, |&(first, _)| first),
    }
}

/// sRGB formats and their linear twins.
pub(crate) const SRGB: [(u32, u32); 3] = [(29, 28), (91, 87), (93, 88)];

/// Every sRGB format with its linear twin, block-compressed ones too
/// ([`srgb_typeless`]).
pub(crate) const SRGB_ALL: [(u32, u32); 7] = [(29, 28), (91, 87), (93, 88), (72, 71), (75, 74), (78, 77), (99, 98)];

/// Whether textures only shaders read, of a family with an sRGB member, get
/// a typeless host copy (`VICTORY_SRGB_TYPELESS=1`, off by default): every
/// view of them then reads in the title's format, linear or sRGB, with its
/// conversion (the views' side: `crate::descriptor::host::srgb_typeless`).
/// From OceanDrive cb5ad3477 (SpaYco).
pub(crate) fn srgb_typeless_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_SRGB_TYPELESS");
        if on {
            tracing::info!("textures only shaders read, of a family with an sRGB member, have typeless host copies (VICTORY_SRGB_TYPELESS)");
        }
        on
    })
}

/// The typeless format of `format`'s family if that family has an sRGB
/// member (R8G8B8A8, B8G8R8A8, B8G8R8X8, BC1, BC2, BC3, BC7), else `format`.
/// From OceanDrive cb5ad3477 (SpaYco).
pub(crate) fn srgb_typeless(format: u32) -> u32 {
    match format {
        28 | 29 => 27,
        71 | 72 => 70,
        74 | 75 => 73,
        77 | 78 => 76,
        87 | 91 => 90,
        88 | 93 => 92,
        98 | 99 => 97,
        other => other,
    }
}

/// The format a view of a title texture must name when its host copy is
/// typeless (see [`DEPTH_FORMATS`], [`SRGB`]): the title's own; `None` if
/// the host copy is typed.
pub(crate) fn view_format(this: This) -> Option<u32> {
    // First: a view of no resource (a typed null view) has none.
    let host = host_resource(this)?;
    let own = pc_format(resource(this).desc.format);
    // SAFETY: a live resource.
    let format = unsafe { host.GetDesc() }.Format.0 as u32;
    // A stand-in target is typed.
    (format != own && format != target_format(own)).then_some(own)
}

/// Depth formats with their typeless family: depth textures that shaders
/// read are made typeless on the host, which only allows views of
/// typeless depth resources.
pub(crate) const DEPTH_FORMATS: [(u32, u32); 4] = [(20, 19), (40, 39), (45, 44), (55, 53)];

/// Mip levels, the full chain for 0.
fn mip_count(desc: &ResourceDesc) -> u32 {
    let depth = if desc.dimension == TEXTURE_3D {
        u64::from(desc.depth_or_array_size)
    } else {
        1
    };
    match desc.mip_levels {
        0 => {
            64 - desc
                .width
                .max(u64::from(desc.height))
                .max(depth)
                .max(1)
                .leading_zeros()
        }
        n => u32::from(n),
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlacedFootprint {
    pub(crate) offset: u64,
    format: u32,
    width: u32,
    height: u32,
    depth: u32,
    row_pitch: u32,
}

impl PlacedFootprint {
    /// The bytes it spans in a buffer: every row pitched but the last.
    pub(crate) fn bytes(&self) -> Option<u64> {
        let (element, block) = element(self.format)?;
        let lines = u64::from(self.height).div_ceil(block) * u64::from(self.depth);
        let last = u64::from(self.width).div_ceil(block) * element;
        Some(u64::from(self.row_pitch) * lines.saturating_sub(1) + last)
    }

    /// For a read back through a host buffer: this footprint at offset 0
    /// with its rows pitched as the host wants them (multiples of 256
    /// bytes), then the bytes that buffer needs, the bytes of a row, the
    /// rows, and the title's own pitch.
    pub(crate) fn host_rows(&self) -> Option<(PlacedFootprint, [u64; 4])> {
        let (element, block) = element(self.format)?;
        let lines = (u64::from(self.height).div_ceil(block) * u64::from(self.depth)).max(1);
        let row = u64::from(self.width).div_ceil(block) * element;
        let pitch = row.max(1).next_multiple_of(256);
        let host = PlacedFootprint {
            offset: 0,
            row_pitch: u32::try_from(pitch).ok()?,
            ..*self
        };
        Some((host, [pitch * lines, row, lines, u64::from(self.row_pitch)]))
    }
}
const _: () = assert!(size_of::<PlacedFootprint>() == 32);

const NO_FOOTPRINT: PlacedFootprint = PlacedFootprint {
    offset: u64::MAX,
    format: 0,
    width: 0,
    height: 0,
    depth: 0,
    row_pitch: 0,
};

/// One subresource's upload footprint (offset 0), row count and unpadded row size.
fn subresource(desc: &ResourceDesc, index: u32) -> Option<(PlacedFootprint, u32, u64)> {
    const PITCH: u64 = 256;
    if desc.dimension == BUFFER {
        let footprint = PlacedFootprint {
            offset: 0,
            format: 0,
            width: u32::try_from(desc.width).ok()?,
            height: 1,
            depth: 1,
            row_pitch: u32::try_from(desc.width.next_multiple_of(PITCH)).ok()?,
        };
        return (index == 0).then_some((footprint, 1, desc.width));
    }
    let mips = mip_count(desc);
    let slices = if desc.dimension == TEXTURE_3D {
        1
    } else {
        u32::from(desc.depth_or_array_size).max(1)
    };
    let mip = index % mips;
    let plane = index / mips / slices;
    let depth_stencil = matches!(desc.format, 19..=22 | 44..=47);
    // Each plane contains all the mip levels and array slices. Depth and
    // stencil copies use separate formats and 512-byte row alignment.
    let (format, pitch_alignment) = match (depth_stencil, plane) {
        (true, 0) => (39, 512), // DXGI_FORMAT_R32_TYPELESS
        (true, 1) => (60, 512), // DXGI_FORMAT_R8_TYPELESS
        (false, 0) => (desc.format, PITCH),
        _ => return None,
    };
    let (element, block) = element(format)?;
    let width = (desc.width >> mip).max(1).next_multiple_of(block);
    let height = (u64::from(desc.height) >> mip)
        .max(1)
        .next_multiple_of(block);
    let depth = if desc.dimension == TEXTURE_3D {
        (u32::from(desc.depth_or_array_size) >> mip).max(1)
    } else {
        1
    };
    let row_size = width / block * element;
    let footprint = PlacedFootprint {
        offset: 0,
        format,
        width: u32::try_from(width).ok()?,
        height: u32::try_from(height).ok()?,
        depth,
        row_pitch: u32::try_from(row_size.next_multiple_of(pitch_alignment)).ok()?,
    };
    Some((footprint, u32::try_from(height / block).ok()?, row_size))
}

/// Places subresources at 512-byte boundaries in an upload buffer.
/// Row pitch is aligned to 512 bytes for depth/stencil planes and 256 bytes
/// otherwise. Unknown sizes give the documented all-ones values.
pub(crate) extern "system" fn copyable_footprints(
    _: This,
    desc: *const ResourceDesc,
    first: u32,
    count: u32,
    base: u64,
    layouts: *mut PlacedFootprint,
    rows: *mut u32,
    row_sizes: *mut u64,
    total: *mut u64,
) {
    const PLACEMENT: u64 = 512;
    // SAFETY: the title passes a description (null is tolerated).
    let desc = unsafe { desc.as_ref() };
    let mut end = base;
    let mut known = desc.is_some();
    for i in 0..count {
        let one = desc.and_then(|d| subresource(d, first + i));
        let (layout, row_count, row_size) = match one {
            Some((mut footprint, row_count, row_size)) => {
                footprint.offset = end.next_multiple_of(PLACEMENT);
                let pitch = u64::from(footprint.row_pitch);
                let lines = u64::from(row_count) * u64::from(footprint.depth);
                end = footprint.offset + pitch * lines.saturating_sub(1) + row_size;
                (footprint, row_count, row_size)
            }
            None => {
                known = false;
                (NO_FOOTPRINT, u32::MAX, u64::MAX)
            }
        };
        let i = i as usize;
        // SAFETY: each output is null or holds `count` entries.
        unsafe {
            if !layouts.is_null() {
                layouts.add(i).write(layout);
            }
            if !rows.is_null() {
                rows.add(i).write(row_count);
            }
            if !row_sizes.is_null() {
                row_sizes.add(i).write(row_size);
            }
        }
    }
    if !known {
        tracing::warn!(?desc, "no footprint for this resource");
    }
    if !total.is_null() {
        // SAFETY: checked non-null.
        unsafe { total.write(if known { end - base } else { u64::MAX }) };
    }
}

/// Device method: the footprint of resources placed one after another.
/// Returns a 16-byte value, through a hidden first argument. Invalid input
/// gives the documented size `u64::MAX`.
pub(crate) extern "system" fn allocation_info(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(place(descs.iter(), |_, _| ())) };
    out
}

// From ScarlettPort 11aef0dbe (= trustno1-coder/VIctory-NVIDIA 3b8a20e7)
/// The newer description: the plain one's fields, then a sampler feedback
/// mip region (width, height, depth). As a C structure the region follows
/// the flags at once, in the 4 bytes the plain description ends with as
/// padding: 64 bytes, as the host's `D3D12_RESOURCE_DESC1`, not the 72 of
/// a plain description with the region after it. An array of them is read
/// at that stride.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResourceDesc1 {
    dimension: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    layout: u32,
    flags: u32,
    mip_region: [u32; 3],
}
const _: () = assert!(size_of::<ResourceDesc1>() == 64);
const _: () = assert!(std::mem::offset_of!(ResourceDesc1, flags) == 48);
const _: () = assert!(std::mem::offset_of!(ResourceDesc1, mip_region) == 52);

impl ResourceDesc1 {
    /// The plain description it starts with.
    fn plain(&self) -> ResourceDesc {
        ResourceDesc {
            dimension: self.dimension,
            alignment: self.alignment,
            width: self.width,
            height: self.height,
            depth_or_array_size: self.depth_or_array_size,
            mip_levels: self.mip_levels,
            format: self.format,
            sample_count: self.sample_count,
            sample_quality: self.sample_quality,
            layout: self.layout,
            flags: self.flags,
        }
    }
}

/// Where one resource goes in [`allocation_info2`]'s placement.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct AllocationInfo1 {
    offset: u64,
    alignment: u64,
    size: u64,
}

/// Device method 0x360 (`ID3D12Device8`): [`allocation_info`] for newer
/// descriptions, also telling where each resource goes.
pub(crate) extern "system" fn allocation_info2(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc1,
    each: *mut AllocationInfo1,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    let plain: Vec<ResourceDesc> = descs.iter().map(ResourceDesc1::plain).collect();
    let total = place(plain.iter(), |i, info| {
        if !each.is_null() {
            // SAFETY: the title passes room for `count` entries.
            unsafe { each.add(i).write(info) };
        }
    });
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(total) };
    out
}

/// Resources placed one after another: the whole footprint, telling `each`
/// where every resource goes. Unknown sizes give the documented `u64::MAX`.
fn place<'a>(
    descs: impl Iterator<Item = &'a ResourceDesc>,
    mut each: impl FnMut(usize, AllocationInfo1),
) -> AllocationInfo {
    let mut total = AllocationInfo {
        size: 0,
        alignment: KIB_64,
    };
    for (i, desc) in descs.enumerate() {
        let Some(one) = footprint(desc) else {
            tracing::warn!(?desc, "no size for this resource");
            each(
                i,
                AllocationInfo1 {
                    offset: u64::MAX,
                    alignment: 0,
                    size: u64::MAX,
                },
            );
            return AllocationInfo {
                size: u64::MAX,
                alignment: 0,
            };
        };
        tracing::debug!(?desc, ?one, "allocation info");
        let offset = total.size.next_multiple_of(one.alignment);
        each(
            i,
            AllocationInfo1 {
                offset,
                alignment: one.alignment,
                size: one.size,
            },
        );
        total.size = offset + one.size;
        total.alignment = total.alignment.max(one.alignment);
    }
    total
}

/// Zeroed host memory standing in for GPU memory.
pub(crate) struct Memory {
    ptr: NonNull<u8>,
    layout: Layout,
    /// Set when the memory came from the title's allocator, with these
    /// allocation attributes (it goes back there).
    attributes: Option<u64>,
    /// Pages of its own from the system, write-watched ([`Memory::watched`]):
    /// they go back to it.
    pages: bool,
}

pub type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
pub type FreeRoutine = extern "system" fn(*mut c_void, u64);
static ALLOCATOR: std::sync::OnceLock<(AllocRoutine, FreeRoutine)> = std::sync::OnceLock::new();

/// Committed resources get their memory from the title's general
/// allocator, as on the console, where titles hook it to place graphics
/// memory themselves (the title places its back buffers in a
/// block of its own and checks they fill it). The runtime names it before
/// the device exists.
pub fn use_allocator(alloc: AllocRoutine, free: FreeRoutine) {
    let _ = ALLOCATOR.set((alloc, free));
}

/// Maps the physical pages behind one range of title memory at another,
/// `(to, from, len)` (`from` 0 unmaps); false on failure.
pub type PageMapper = fn(u64, u64, u64) -> bool;
static PAGE_MAPPER: std::sync::OnceLock<PageMapper> = std::sync::OnceLock::new();

/// The runtime's page mapper, for the queues' page-mapping copies (memory
/// is the runtime's, as on the console).
pub fn use_page_mapper(mapper: PageMapper) {
    let _ = PAGE_MAPPER.set(mapper);
}

/// As a [`PageMapper`], many at once: `(to, from, len)` each, in order.
pub type ManyPageMapper = fn(&[(u64, u64, u64)]) -> bool;

static MANY_PAGE_MAPPER: std::sync::OnceLock<ManyPageMapper> = std::sync::OnceLock::new();

/// The runtime's mapper of many pages at once.
pub fn use_many_page_mapper(mapper: ManyPageMapper) {
    let _ = MANY_PAGE_MAPPER.set(mapper);
}

pub(crate) fn many_page_mapper() -> Option<ManyPageMapper> {
    MANY_PAGE_MAPPER.get().copied()
}

pub(crate) fn page_mapper() -> Option<PageMapper> {
    PAGE_MAPPER.get().copied()
}

/// Allocation attributes for resource memory: allocator id, page size
/// (bits 14-15: 2 MiB pages from 2 MiB up, else 64 KiB), alignment as log2
/// (bits 24-28) and memory type (bits 29-32: write-combined for GPU-only
/// heaps, cacheable for the CPU-visible ones).
/// shortcut: the console runtime's own choice of page size and memory type
/// is not known; this is the plausible one.
fn resource_attributes(info: AllocationInfo, heap_kind: u32) -> u64 {
    const GRAPHICS_ALLOCATOR: u64 = 128 << 16;
    const DEFAULT_HEAP: u32 = 1;
    let pages: u64 = if info.size >= 2 << 20 { 2 } else { 1 };
    let memory: u64 = if heap_kind == DEFAULT_HEAP { 1 } else { 3 };
    let alignment = u64::from(info.alignment.max(1).trailing_zeros());
    GRAPHICS_ALLOCATOR | pages << 14 | alignment << 24 | memory << 29
}

impl Memory {
    /// A committed resource's memory: from the title's allocator if the
    /// runtime named one, else our own; zeroed either way.
    fn for_resource(info: AllocationInfo, heap_kind: u32) -> Result<Memory, HRESULT> {
        let Some(&(alloc, _)) = ALLOCATOR.get() else {
            return Memory::watched(info);
        };
        let layout = Layout::from_size_align(info.size as usize, info.alignment as usize)
            .map_err(|_| E_INVALIDARG)?;
        let attributes = resource_attributes(info, heap_kind);
        let ptr =
            NonNull::new(alloc(layout.size(), attributes).cast::<u8>()).ok_or(E_OUTOFMEMORY)?;
        // SAFETY: the allocator handed out `size` bytes.
        unsafe { ptr.as_ptr().write_bytes(0, layout.size()) };
        Ok(Memory {
            ptr,
            layout,
            attributes: Some(attributes),
            pages: false,
        })
    }

    /// `size` zeroed bytes aligned to `alignment` (a power of two).
    pub(crate) fn zeroed(size: u64, alignment: u64) -> Result<Memory, HRESULT> {
        Memory::new(AllocationInfo { size, alignment })
    }

    pub(crate) fn address(&self) -> u64 {
        self.ptr.as_ptr() as u64
    }

    fn new(info: AllocationInfo) -> Result<Memory, HRESULT> {
        let layout = usize::try_from(info.size)
            .ok()
            .zip(usize::try_from(info.alignment).ok())
            .filter(|&(size, _)| size > 0)
            .and_then(|(size, align)| Layout::from_size_align(size, align).ok())
            .ok_or(E_INVALIDARG)?;
        // SAFETY: the size is non-zero.
        let ptr = NonNull::new(unsafe { alloc_zeroed(layout) }).ok_or(E_OUTOFMEMORY)?;
        // The big ones are named in the log: the memory line counts our own
        // allocations by size, and these are the title's memory given out
        // of ours (a heap it made through the device, a descriptor heap).
        if info.size >= 32 << 20 {
            tracing::info!(mb = info.size >> 20, at = ?ptr, "memory for the title from our allocator (a heap or a descriptor heap)");
        }
        Ok(Memory {
            ptr,
            layout,
            attributes: None,
            pages: false,
        })
    }

    /// [`Memory::new`] for memory the title fills and buffers lie in (a heap
    /// it made through the device, a committed resource when the runtime
    /// named no allocator): from a megabyte up, pages of its own that the
    /// system watches for writes, so that a copy of a buffer in it takes the
    /// pages written since its last look. From our allocator the memory is
    /// not watched, and every refresh copied its buffers whole: one of 21 MB
    /// twice a frame in run diag11, 42 MB and 4.5 ms of the submitting
    /// thread. `VICTORY_WATCHED_HEAPS=0`: from our allocator, as before.
    fn watched(info: AllocationInfo) -> Result<Memory, HRESULT> {
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
            const MEM_WRITE_WATCH: u32 = 0x20_0000;
            // What the system gives is aligned to this.
            const GRANULE: u64 = 64 << 10;
            static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let on = *ON.get_or_init(|| std::env::var_os("VICTORY_WATCHED_HEAPS").is_none_or(|v| v != "0"));
            if on && info.size >= 1 << 20 && info.alignment <= GRANULE {
                let layout = usize::try_from(info.size)
                    .ok()
                    .and_then(|size| Layout::from_size_align(size, info.alignment.max(1) as usize).ok())
                    .ok_or(E_INVALIDARG)?;
                // SAFETY: a plain allocation of committed, zeroed pages.
                let at = unsafe {
                    VirtualAlloc(std::ptr::null(), layout.size(), MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
                };
                if let Some(ptr) = NonNull::new(at.cast::<u8>()) {
                    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    let n = SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    if n <= 8 || n.is_power_of_two() {
                        tracing::info!(mb = info.size >> 20, at = ?ptr, so_far = n, "memory for the title in write-watched pages of its own (VICTORY_WATCHED_HEAPS)");
                    }
                    return Ok(Memory {
                        ptr,
                        layout,
                        attributes: None,
                        pages: true,
                    });
                }
            }
        }
        Memory::new(info)
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        #[cfg(windows)]
        if self.pages {
            use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
            // SAFETY: allocated whole in `watched`.
            unsafe { VirtualFree(self.ptr.as_ptr().cast(), 0, MEM_RELEASE) };
            return;
        }
        match (self.attributes, ALLOCATOR.get()) {
            (Some(attributes), Some(&(_, free))) => free(self.ptr.as_ptr().cast(), attributes),
            // SAFETY: allocated in `new` with this layout.
            _ => unsafe { dealloc(self.ptr.as_ptr(), self.layout) },
        }
    }
}

#[repr(C)]
struct Heap {
    object: Object,
    desc: HeapDesc,
    memory: Memory,
}

pub(crate) extern "system" fn create_heap(
    _: This,
    desc: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(
        size = desc.size,
        kind = desc.properties.kind,
        flags = format_args!("{:#x}", desc.flags),
        "heap"
    );
    if desc.alignment != 0 && !desc.alignment.is_power_of_two() {
        return E_INVALIDARG;
    }
    let info = AllocationInfo {
        size: desc.size,
        alignment: desc.alignment.max(KIB_64),
    };
    let memory = match Memory::watched(info) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    let heap = Box::new(Heap {
        object: Object::new(&HEAP_FUNCTIONS),
        desc,
        memory,
    });
    object::hand_out(HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn heap_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(HEAP, iid, object::is(iid, &HEAP_IIDS).then_some(this), out)
}
extern "system" fn heap_release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn heap_desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: `this` is a heap; the title passes room for a description.
        unsafe { out.write((*this.cast::<Heap>()).desc) };
    }
}

/// A resource's memory: its own, or a range of a heap it holds a reference
/// to.
enum Backing {
    Committed(Memory),
    Placed {
        heap: This,
        offset: u64,
    },
    /// Memory the title mapped itself, at this address.
    Address(*mut u8),
}

impl Drop for Backing {
    fn drop(&mut self) {
        if let Backing::Placed { heap, .. } = *self {
            heap_release(heap);
        }
    }
}

#[repr(C)]
struct Resource {
    object: Object,
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    /// Textures also live on the host GPU (decision 0007); buffers do not
    /// yet. With, for a depth texture the title also writes as unordered
    /// access, the colour texture shaders write instead ([`Twin`]).
    #[cfg(windows)]
    host: Hosted,
}

/// A title texture's host copy and the state it is in. The title's barriers
/// name console states (looser than the host's), so we transition from this
/// one. Lists that use the texture hold it until they are reset: the title
/// may release a resource whose commands it recorded but not yet submitted
/// (console memory outlives the object; a host texture must outlive the
/// lists that name it).
#[cfg(windows)]
pub(crate) struct HostTexture {
    pub(crate) texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    pub(crate) state: std::sync::atomic::AtomicU32,
    /// The bytes the host gives it.
    bytes: u64,
    /// Whether its contents come from title memory ([`fills`]): counted in
    /// [`KINDS`] while it lives.
    filled: bool,
    /// Made without memory of its own (`crate::tiles`): the tiles its
    /// levels have been given. Its `bytes` are 0: what it holds of the card
    /// is counted there.
    pub(crate) tiled: Option<crate::tiles::Tiled>,
    /// The title's level its level 0 is ([`held_only`]): larger levels have
    /// no place in it.
    pub(crate) base: u32,
    /// Tells host copies apart that one texture had one after the other.
    pub(crate) serial: u64,
    /// Made in place of one with fewer levels: the slots that show that one
    /// are made again once this one was filled whole.
    pub(crate) grown: std::sync::atomic::AtomicBool,
    /// What the last submitted upload put in it.
    pub(crate) holds: std::sync::Arc<Holds>,
    /// Who makes its first upload (`crate::texture::ahead`).
    pub(crate) ahead: std::sync::atomic::AtomicU8,
    /// Made whole from the store (`crate::texstore`): its levels below the
    /// first one title memory holds, until a list copies them; then how
    /// many levels the copy put in (its views show them).
    pub(crate) prefill: std::sync::Mutex<Option<(u32, std::sync::Arc<Vec<u8>>)>>,
    pub(crate) prefilled: std::sync::atomic::AtomicU32,
    /// The texture's flags (asked once: the runtime takes 100 ns to say, and
    /// every texture of every draw is asked about).
    flags: u32,
}

/// What a host copy was filled with last: the first level of it, the hash
/// of the title memory it was read from, and the levels that were the
/// title's then (a bit a level; all of them for a copy not made level by
/// level).
#[cfg(windows)]
pub(crate) type Holds = std::sync::Mutex<Option<(u32, crate::texture::Digest, u32)>>;

/// [`HostTexture::serial`] of the last one made.
#[cfg(windows)]
static SERIAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// What a title texture has on the host: its host copy and, for a depth
/// texture shaders also write, the colour twin.
#[cfg(windows)]
type Made = (std::sync::Arc<HostTexture>, Option<std::sync::Arc<Twin>>);

/// A title texture's host side. The host copy is made when something first
/// uses the texture, not when the title creates it: the title
/// had created 3,871 textures (9.2 GB on the host) before its world's first
/// frame, of which a frame's lists name some hundreds (run 23), on a card
/// with 12 GB. A title texture is memory the title has either way; its host
/// copy is the card's.
#[cfg(windows)]
struct Hosted {
    /// The host copy (and twin) once made. Taken out again only by
    /// [`let_go_idle`] and when the title releases the resource.
    made: std::sync::Mutex<Option<Made>>,
    /// The state and clear value the title created the texture with.
    state: u32,
    clear: Option<[u32; 5]>,
    /// When the host copy was last asked for (`crate::host::moment`),
    /// written under `made`'s lock.
    used: std::sync::atomic::AtomicU64,
    /// The host refused to make it: not tried again.
    refused: std::sync::atomic::AtomicBool,
    /// When the card last had no room for it (`crate::host::moment`; 0:
    /// never): it is tried again on a use after [`NO_ROOM_AGAIN_MS`]
    /// ([`NoTexture::ForNow`]). From ProjectLeonida/mandy bcf8afc59
    no_room: std::sync::atomic::AtomicU64,
    /// Its host copy was let go as idle once.
    gone: std::sync::atomic::AtomicBool,
    /// A texture of [`PLACED_TEXTURES`].
    placed: std::sync::atomic::AtomicBool,
    /// The lowest level a view asked for since it had no host copy
    /// ([`want_level`]; `u32::MAX`: none said).
    wanted: std::sync::atomic::AtomicU32,
    /// The next host copy takes the place of one with fewer levels.
    grown: std::sync::atomic::AtomicBool,
    /// For want of the card's room its host copy is made from this level on
    /// ([`make_small`]; 0: none): the texture shows its small levels, not a
    /// stand-in or another texture, until [`grow_small`] lets it have the
    /// levels its views ask for.
    small: std::sync::atomic::AtomicU32,
}

/// Whether a texture the title places in memory is read, kept and uploaded
/// from the first level its views show on (`VICTORY_HELD_LEVELS=0`: whole,
/// as before). Such a title describes every level of a texture and views it
/// from the first one it holds; the memory of the larger ones is the next
/// texture's, or nothing. Of two recorded world frames the levels some slot
/// shows are 1.2 and 1.6 GB of the 6.3 and 6.7 GB of such host copies, and
/// most of what was found "changed" and uploaded again was other textures'
/// bytes.
#[cfg(windows)]
pub(crate) fn held_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_HELD_LEVELS").is_none_or(|v| v != "0") && !crate::tiles::wanted()
    })
}

/// The first level a placed texture's view shows: of views of one 2D
/// texture (the others show whole textures). After victory-amd 4436f8f1.
pub(crate) fn first_mip(view: &[u32]) -> u32 {
    const TEXTURE_2D_VIEW: u32 = 4;
    match *view {
        [_, TEXTURE_2D_VIEW, _, _, first, ..] => first.min(15),
        _ => 0,
    }
}

/// The level from which on a texture of layout `layout` is read for a view
/// that starts at `first`: the smallest levels share a block and are read
/// together; 0 where the larger ones lie between the smaller ones.
pub(crate) fn read_from(layout: &victory_formats::texture::Layout, first: u32) -> u32 {
    if layout.slices != 1 || layout.mips.is_empty() {
        return 0;
    }
    let first = first.min(layout.first_tail_mip).min(layout.mips.len() as u32 - 1);
    if layout.bytes_from(first) < layout.size { first } else { 0 }
}

/// The share of the card's local VRAM budget in use, in percent (cached for
/// a tenth of a second via [`crate::host::now_ms`]).
#[cfg(windows)]
fn video_memory_percent() -> u64 {
    use std::sync::atomic::Ordering::Relaxed;
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let tenth = crate::host::now_ms() / 100 + 1;
    let last = LAST.load(Relaxed);
    if last >> 8 == tenth {
        return last & 0xff;
    }
    let pct = crate::host::host()
        .and_then(|h| h.video_memory())
        .and_then(|[budget, used, ..]| (budget > 0).then(|| ((u128::from(used) * 100) / u128::from(budget)).min(255) as u64))
        .unwrap_or(0);
    LAST.store((tenth << 8) | pct, Relaxed);
    pct
}

/// How many of a streamed placed 2D texture's largest mips to skip so no side
/// passes `VICTORY_TEXTURE_MAX` (0: uncapped; unset: 1024, then 512 from 92 %
/// of the VRAM budget and 256 from 97 %, after `VIctory-vitesse` 7ada43b6).
/// Keeps 16 GB cards from filling VRAM and stalling thousands of textures
/// (Belobug e942896).
#[cfg(windows)]
fn over_cap(desc: &ResourceDesc) -> u32 {
    static SET: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let set = *SET.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_MAX")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
    });
    if set == Some(0) {
        return 0;
    }
    let max = set.unwrap_or_else(|| match video_memory_percent() {
        0..92 => 1024,
        92..97 => 512,
        _ => 256,
    });
    let mut skip = 0u32;
    while (desc.width >> skip) > max || (u64::from(desc.height) >> skip) > max {
        if skip + 1 >= u32::from(desc.mip_levels) {
            break;
        }
        skip += 1;
    }
    skip
}

/// Whether `format` is BC1 to BC7 (world, material and character textures;
/// not the uncompressed UI, HUD, font, loading-screen and table surfaces).
// From vix0e0e/VIctory-LITE f702b8022.
pub(crate) fn is_bc_format(format: u32) -> bool {
    matches!(pc_format(format), 70..=84 | 94..=99)
}

/// Whether `format` is BC4 or BC5: normal, roughness, occlusion and mask
/// maps, never the colour a surface shows.
// From vix0e0e/VIctory-LITE f702b8022.
pub(crate) fn is_bc_aux_format(format: u32) -> bool {
    matches!(pc_format(format), 79..=84)
}

/// A side in texels from a switch: unset, 0 or not a number: none; else at
/// least 64.
fn side_from(asked: Option<&str>) -> Option<u32> {
    asked.and_then(|v| v.trim().parse::<u32>().ok()).filter(|&v| v > 0).map(|v| v.max(64))
}

/// The largest side of a block-compressed world texture's host copy
/// (`VICTORY_TEXTURE_MAX_DIM`, e.g. 512 or 1024; unset or 0: none of its
/// own, [`over_cap`] alone), and of a BC4/BC5 one
/// (`VICTORY_TEXTURE_MAX_DIM_AUX`, e.g. 256: normal and mask maps smaller
/// than the colour). Only for [`capped_world_mip`]'s textures.
// From vix0e0e/VIctory-LITE f702b8022 (`texture::max_dim`, `max_dim_aux`).
fn max_dims() -> (Option<u32>, Option<u32>) {
    static CAPS: std::sync::OnceLock<(Option<u32>, Option<u32>)> = std::sync::OnceLock::new();
    *CAPS.get_or_init(|| {
        let caps = (
            side_from(std::env::var("VICTORY_TEXTURE_MAX_DIM").ok().as_deref()),
            side_from(std::env::var("VICTORY_TEXTURE_MAX_DIM_AUX").ok().as_deref()),
        );
        if caps != (None, None) {
            tracing::info!(
                max_dim = ?caps.0,
                max_dim_aux = ?caps.1,
                "BC world textures capped (VICTORY_TEXTURE_MAX_DIM, VICTORY_TEXTURE_MAX_DIM_AUX)"
            );
        }
        caps
    })
}

/// Largest levels of a block-compressed world texture always left out
/// (`VICTORY_TEXTURE_DROP_MIPS`, 0 to 4; unset: 0).
// From vix0e0e/VIctory-LITE f702b8022 (`texture::drop_mips`).
fn drop_mips() -> u32 {
    static DROP: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *DROP.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_DROP_MIPS").ok().and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(0).min(4)
    })
}

/// The first of `levels` levels of a `width` x `height` texture whose
/// larger side is `cap` or less (the last if none is).
// From vix0e0e/VIctory-LITE f702b8022 (`texture::capped_first_mip`).
pub(crate) fn capped_first_mip(width: u32, height: u32, levels: usize, cap: u32) -> usize {
    let largest = width.max(height);
    (0..levels.min(32)).find(|&level| (largest >> level).max(1) <= cap).unwrap_or_else(|| levels.saturating_sub(1))
}

/// Whether the cap of [`capped_world_mip`] steps down for want of room
/// (`VICTORY_TEXTURE_PRESSURE_CAP`, on unless `0`): from
/// `VICTORY_TEXTURE_PRESSURE_PERCENT` (90) of the card's budget in use, or
/// from less than `VICTORY_TEXTURE_PRESSURE_RAM_MB` (1024) of the PC's RAM
/// free; until the card is 5 points below and the RAM half as much again
/// above. Looked at every quarter of a second.
///
/// The Series X settings tier asks for larger textures: on a 16 GB card and
/// a 16 GB PC (run x1, the open-world save) the card's memory went from 7.1
/// to 13.4 GB in eight seconds, 2 GB more spilled into shared memory, the
/// commit went from 14.6 to 23.5 GB with it and the free RAM to 0.6 GB (51
/// MB in run x4): 57,000-79,000 slots waited for uploads, black surfaces.
/// Told it is a Series S the title fits (run x6: 19.4 GB of commit, no
/// black). LITE steps down at 90 % of the card only, and only a cap set by
/// hand; here the RAM counts too (the card spills into it), and with none
/// set the step goes down from [`over_cap`]'s.
// From vix0e0e/VIctory-LITE f702b8022 (`pressure_cap_on`,
// `cached_vram_percent`; adapted: hysteresis, the RAM, a step with no cap set).
#[cfg(windows)]
fn under_pressure() -> bool {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
    static ON: std::sync::OnceLock<(bool, u64, u64)> = std::sync::OnceLock::new();
    let (on, percent, ram) = *ON.get_or_init(|| {
        let env = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok());
        (
            crate::toggled!("VICTORY_TEXTURE_PRESSURE_CAP"),
            env("VICTORY_TEXTURE_PRESSURE_PERCENT").unwrap_or(90).clamp(50, 100),
            env("VICTORY_TEXTURE_PRESSURE_RAM_MB").unwrap_or(1024) << 20,
        )
    });
    static LAST: AtomicU64 = AtomicU64::new(0);
    static STATE: AtomicBool = AtomicBool::new(false);
    if !on {
        return false;
    }
    let slot = crate::host::coarse_ms() / 250 + 1;
    if LAST.swap(slot, Relaxed) == slot {
        return STATE.load(Relaxed);
    }
    let was = STATE.load(Relaxed);
    let card = video_memory_percent();
    let free = crate::residency::memory_status().map_or(u64::MAX, |s| s.ullAvailPhys);
    let now = next_pressure(was, card, free, percent, ram);
    if now != was {
        STATE.store(now, Relaxed);
        tracing::info!(
            under = now,
            card_percent = card,
            ram_free_mb = free >> 20,
            "BC world textures: cap stepped {} for want of room (VICTORY_TEXTURE_PRESSURE_CAP=0: never)",
            if now { "down" } else { "back up" }
        );
    }
    now
}

/// [`under_pressure`]'s latch: `was`, the card's use in percent, the RAM
/// free in bytes, the percent and the RAM it begins at.
fn next_pressure(was: bool, card: u64, free: u64, percent: u64, ram: u64) -> bool {
    if was { card + 5 >= percent || free < ram + ram / 2 } else { card >= percent || free < ram }
}

/// The cap [`over_cap`] has with room: `VICTORY_TEXTURE_MAX` as set (0:
/// none), else 1,024.
fn over_cap_with_room() -> Option<u32> {
    static SET: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let set = *SET.get_or_init(|| std::env::var("VICTORY_TEXTURE_MAX").ok().and_then(|v| v.trim().parse::<u64>().ok()));
    match set {
        Some(0) => None,
        Some(max) => Some(max.min(1 << 16) as u32),
        None => Some(1024),
    }
}

/// Whether the 3D world's render targets are made: every host texture's
/// bytes less those of the copies the title fills, 280 MiB or more. Menus
/// and loading screens stay at 250 MiB or less: none of their textures are
/// capped by [`capped_world_mip`].
// From vix0e0e/VIctory-LITE f702b8022.
#[cfg(windows)]
fn world_targets_active() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let targets = HOST_TEXTURES[1].load(Relaxed).saturating_sub(KINDS[1].load(Relaxed));
    targets >= (280 << 20)
}

/// [`capped_world_mip`]'s cap from what is set and whether the card or RAM
/// is short ([`under_pressure`]): the smaller of `max_dim` and, for a
/// BC4/BC5 texture, `max_aux`; short of room, half of that (at least 128),
/// or with none set half of [`over_cap`]'s with room (`with_room`; 2,048
/// if it has none).
fn world_cap(max_dim: Option<u32>, max_aux: Option<u32>, aux: bool, pressure: bool, with_room: Option<u32>) -> Option<u32> {
    let aux = if aux { max_aux } else { None };
    let cap = match (max_dim, aux) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    if pressure { Some((cap.or(with_room).unwrap_or(4096) / 2).max(128)) } else { cap }
}

/// The first level of a block-compressed world texture's host copy by
/// `VICTORY_TEXTURE_MAX_DIM`, `_MAX_DIM_AUX`, `_DROP_MIPS` and the step down
/// for want of room ([`world_cap`]). 0 before the world's targets are made
/// (menus, loading screens), and for textures not BC, of a side not a power
/// of two (screens, banners) or of fewer than 4 levels (UI cards): those
/// keep [`over_cap`] alone.
// From vix0e0e/VIctory-LITE f702b8022 (`capped_world_mip`).
#[cfg(windows)]
fn capped_world_mip(desc: &ResourceDesc) -> u32 {
    if desc.mip_levels < 4 || !is_bc_format(desc.format) || !desc.width.is_power_of_two() || !desc.height.is_power_of_two() {
        return 0;
    }
    let (max_dim, max_aux) = max_dims();
    let drop = drop_mips();
    let pressure = under_pressure();
    if (max_dim.is_none() && max_aux.is_none() && drop == 0 && !pressure) || !world_targets_active() {
        return 0;
    }
    let mut first = drop;
    if let Some(cap) = world_cap(max_dim, max_aux, is_bc_aux_format(desc.format), pressure, over_cap_with_room()) {
        let width = desc.width.min(u64::from(u32::MAX)) as u32;
        first = first.max(capped_first_mip(width, desc.height, usize::from(desc.mip_levels), cap) as u32);
    }
    first.min(u32::from(desc.mip_levels - 1))
}

/// The level a host copy begins at for views that start at `first`: one the
/// host can have as a texture's level 0 ([`read_from`], [`over_cap`],
/// [`capped_world_mip`]; block-compressed formats in whole blocks).
#[cfg(windows)]
fn base_level(desc: &ResourceDesc, first: u32) -> u32 {
    const TEXTURE_2D: u32 = 3;
    let first = first.max(over_cap(desc)).max(capped_world_mip(desc));
    if first == 0
        || !fills(desc)
        || desc.dimension != TEXTURE_2D
        || desc.depth_or_array_size != 1
        || desc.mip_levels <= 1
        || desc.sample_count > 1
    {
        return 0;
    }
    let Some(t) = texture_layout(desc).filter(|t| t.planes.len() == 1) else {
        return 0;
    };
    let layout = &t.planes[0].layout;
    if layout.desc.swizzle.xor() {
        return 0;
    }
    let block = u64::from(layout.desc.block.max(1));
    let mut base = read_from(layout, first).min(u32::from(desc.mip_levels) - 1);
    let whole = |side: u64| side != 0 && side.is_multiple_of(block);
    while base > 0 && !(whole(desc.width >> base) && whole(u64::from(desc.height) >> base)) {
        base -= 1;
    }
    base
}

/// The bytes of title memory a placed texture with the resource description
/// `desc` is read from for a view that starts at level `first`; `None` as
/// [`placed_bytes`]. Remembered: asked for every slot that is looked at.
#[cfg(windows)]
pub(crate) fn placed_bytes_from(desc: &[u32; 14], first: u32) -> Option<u64> {
    if first == 0 || !held_only() {
        return placed_bytes(desc);
    }
    type Known = std::collections::HashMap<([u32; 14], u32), Option<u64>>;
    thread_local! {
        static KNOWN: std::cell::RefCell<Known> = std::cell::RefCell::default();
    }
    KNOWN.with(|known| {
        *known.borrow_mut().entry((*desc, first)).or_insert_with(|| {
            let whole = placed_bytes(desc)?;
            // SAFETY: 56 bytes in the description's layout.
            let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
            let Some(t) = texture_layout(&d).filter(|t| t.planes.len() == 1) else {
                return Some(whole);
            };
            let layout = &t.planes[0].layout;
            Some(layout.bytes_from(read_from(layout, first)).min(whole))
        })
    })
}

/// Host copies replaced by ones with more levels, for as long as a thread
/// that asked for one may still be about to record its use
/// ([`host_resource`]): when, and the copy.
#[cfg(windows)]
static REPLACED: std::sync::Mutex<Vec<(u64, Made)>> = std::sync::Mutex::new(Vec::new());

/// The larger levels of placed texture `r`, first viewed from level
/// `first`, if the store has them (`crate::texstore`): the level the title's
/// memory is read from, and the levels below it as the host lays them out.
#[cfg(windows)]
fn stored_levels(r: &Resource, first: u32) -> Option<(u32, std::sync::Arc<Vec<u8>>)> {
    if !crate::texstore::on() || r.desc.depth_or_array_size != 1 || r.desc.sample_count > 1 {
        return None;
    }
    let t = texture_layout(&r.desc).filter(|t| t.planes.len() == 1)?;
    let layout = &t.planes[0].layout;
    if layout.desc.swizzle.xor() {
        return None;
    }
    let level = read_from(layout, first);
    let len = crate::texstore::key_levels(layout, u32::from(r.desc.mip_levels))
        .into_iter()
        .find(|&(k, _)| k == level)?
        .1 as usize;
    let mut smaller = vec![0u8; len];
    if crate::host::read_there(r.data().cast_const(), &mut smaller) != len {
        return None;
    }
    crate::texstore::find(r.desc.shape(), level, &smaller).map(|bytes| (level, bytes))
}

/// Since the start: host copies made with a first level other than the
/// title's, and their bytes; host copies replaced by one with more levels;
/// bytes of title memory such copies' textures take whole.
#[cfg(windows)]
pub(crate) static HELD: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// A view of the placed texture `this` that starts at level `first` is made
/// or brought up to date: a host copy without that level is replaced by one
/// with it (made and filled at the next use; the slots that show the old
/// one go on showing it until that is done).
#[cfg(windows)]
pub(crate) fn want_level(this: This, first: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() || !held_only() {
        return;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER || !r.host.placed.load(Relaxed) {
        return;
    }
    if r.desc.mip_levels > 1 {
        crate::texlate::viewed(this as usize, first);
    }
    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    let Some((host, _)) = made.as_ref() else {
        r.host.wanted.fetch_min(first, Relaxed);
        return;
    };
    // A copy made small (for want of room, or shrunk) keeps its small levels
    // until `grow_small` lets it have more: replaced here, it was made small
    // again at once, and again at the next view of it, each old copy held for
    // a second before it went (runs lt1 and lt2: 18 GB of the card's 11 in
    // use within a minute, then a list that would not close).
    if r.host.small.load(Relaxed) != 0 {
        r.host.wanted.fetch_min(first, Relaxed);
        return;
    }
    if host.base == 0 || host.base <= base_level(&r.desc, first) {
        return;
    }
    // A texture the host copied into keeps its host copy: the replacement
    // would be filled from title memory, which `crate::texture::upload_from`
    // never does for such a texture (nor does the copy back reach memory
    // from a host copy of a later level, `crate::texback::Target::copied`),
    // so the copied texels gave way to an empty texture for good. The view
    // shows the levels the copy has, as slots do while a replacement is
    // made.
    // From xcl-dev/xcl c06cf4191 (adapted: there a later page mapping took a
    // GPU-written texture back; here a view of a larger level replaced its
    // host copy), `VICTORY_GPU_WRITE_STAYS=0`: replaced as before.
    if crate::texture::gpu_write_stays() && crate::texture::host_wrote(this as usize) {
        let n = crate::texture::STAYED.fetch_add(1, Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            tracing::info!(
                n,
                resource = ?this,
                first,
                held_from = host.base,
                "a texture the host copied into keeps its host copy over a view of a larger level (VICTORY_GPU_WRITE_STAYS=0 replaces it)"
            );
        }
        return;
    }
    r.host.wanted.store(first, Relaxed);
    // Under the lock, as in `let_go_idle`.
    crate::texture::unstage(this);
    r.host.grown.store(true, Relaxed);
    HELD[2].fetch_add(1, Relaxed);
    if let Some(old) = made.take() {
        REPLACED.lock().unwrap_or_else(|e| e.into_inner()).push((crate::host::moment(), old));
    }
}

/// Whether a new texture the title fills is made from its small levels when
/// the card has no room ([`make_small`]) instead of waiting for room
/// (`VICTORY_SMALL_WHEN_FULL=0`: it waits, as before). Waiting, a slot of it
/// showed the neutral texture (black surfaces, indoors above all) or went on
/// showing the texture it showed before (`VICTORY_KEEP_SHOWN`: wrong
/// textures, the whole world in long sessions): the card stays full in play
/// (run lc1: over the line from the second minute on, 109,242 slots shown
/// neutral and 167,450 kept on another texture by then). A texture streamer
/// shows a texture from its small levels until the large ones are in; so
/// does this.
#[cfg(windows)]
pub(crate) fn small_when_full() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SMALL_WHEN_FULL").is_none_or(|v| v != "0") && held_only())
}

/// The most bytes of the console layout a host copy made for want of room
/// may take (`VICTORY_SMALL_COPY_KB`, 256 KiB by default: a 256x256 texture
/// of a byte a texel and its smaller levels).
#[cfg(windows)]
fn small_copy_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_SMALL_COPY_KB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(256).max(16) << 10
    })
}

/// The level a small host copy of a texture described by `desc` begins at:
/// the first level whose levels from it on take at most `most` bytes of the
/// console layout, as the host can have it as level 0 ([`base_level`]); 0:
/// the texture cannot be cut so (one level, not 2D, an XOR layout ...).
#[cfg(windows)]
fn small_base(desc: &ResourceDesc, most: u64) -> u32 {
    let levels = u32::from(desc.mip_levels);
    if levels <= 1 {
        return 0;
    }
    let Some(t) = texture_layout(desc).filter(|t| t.planes.len() == 1) else {
        return 0;
    };
    let layout = &t.planes[0].layout;
    let first = (1..levels).find(|&level| layout.bytes_from(read_from(layout, level)) <= most).unwrap_or(levels - 1);
    base_level(desc, first)
}

/// Every title texture alive, if the table is free now (the sweep holds it a
/// while: not waited for).
#[cfg(windows)]
fn textures_now() -> Option<std::sync::MutexGuard<'static, std::collections::BTreeSet<usize>>> {
    match TEXTURES.try_lock() {
        Ok(all) => Some(all),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

/// Textures made small for want of room ([`make_small`]), oldest first, for
/// [`grow_small`].
#[cfg(windows)]
static SMALL: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// Since the start: textures made small for want of room; those grown to
/// their levels again; those gone before they grew.
#[cfg(windows)]
pub(crate) static SMALL_COUNTS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Since the start: textures without a smaller level, small whole, made whole
/// for want of room ([`make_small`]).
#[cfg(windows)]
pub(crate) static SMALL_COUNTS_WHOLE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Since the start, why a texture waiting for room was not made small: the
/// switch off; not a texture the title fills; not placed; an alias; it has a
/// host copy; refused; no smaller level the host can begin at; then, counted
/// by the pass (`draw.rs`): the pass's count reached, the card past 97 % with
/// the blocks' free part, the slot's view neither a shader view of a texture
/// nor a view of a texture placed in the title's heap.
#[cfg(windows)]
pub(crate) static SMALL_WHY: [std::sync::atomic::AtomicU64; 10] = [const { std::sync::atomic::AtomicU64::new(0) }; 10];

/// Of the slots counted as with no texture view in [`SMALL_WHY`]: no view
/// read; a view of a buffer; an unordered access view; another view.
#[cfg(windows)]
pub(crate) static SMALL_NO_VIEW: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Textures made small for want of room and not grown yet.
#[cfg(windows)]
pub(crate) fn small_waiting() -> usize {
    SMALL.lock().unwrap_or_else(|e| e.into_inner()).len()
}

/// The card has no room for new textures (`room`): title texture `this`,
/// which has no host copy yet, gets one of its small levels only
/// ([`small_base`]), and is grown when there is room ([`grow_small`]).
/// False if it cannot be (not a placed 2D texture the title fills with
/// several levels, it has a host copy, the switch is off): it waits for room
/// as before.
#[cfg(windows)]
pub(crate) fn make_small(this: This) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let why = |reason: usize| {
        SMALL_WHY[reason].fetch_add(1, Relaxed);
        false
    };
    if this.is_null() || !small_when_full() {
        return why(0);
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER || !fills(&r.desc) {
        return why(1);
    }
    if !r.host.placed.load(Relaxed) {
        return why(2);
    }
    if alias_of(this).is_some() {
        return why(3);
    }
    let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    // It has a host copy already (a slot written with another view of it, or
    // a new record of the same view): shown from that copy, which takes no
    // more of the card. Held instead, the slot showed the neutral texture
    // while the card was full (run lt6: 31,402 such refusals, black models
    // indoors). A copy without all its levels is marked small, so that its
    // views do not replace it (`want_level`) before there is room.
    if let Some((host, _)) = made.as_ref() {
        SMALL_WHY[4].fetch_add(1, Relaxed);
        if host.base > 0 && r.host.small.load(Relaxed) == 0 {
            r.host.small.store(host.base, Relaxed);
            drop(made);
            SMALL.lock().unwrap_or_else(|e| e.into_inner()).push(this as usize);
            SMALL_COUNTS[0].fetch_add(1, Relaxed);
        }
        return true;
    }
    if r.host.refused.load(Relaxed) {
        return why(5);
    }
    if r.host.small.load(Relaxed) != 0 {
        return true;
    }
    let base = small_base(&r.desc, small_copy_most());
    if base == 0 {
        // No smaller level to begin at (one level, a layout not cut so),
        // but small whole: all of it, as cheap as a small copy (run lt6:
        // 267,009 such refusals, each slot neutral while the card was full).
        if footprint(&r.desc).is_some_and(|f| f.size <= small_copy_most()) {
            SMALL_COUNTS_WHOLE.fetch_add(1, Relaxed);
            return true;
        }
        return why(6);
    }
    r.host.small.store(base, Relaxed);
    drop(made);
    SMALL.lock().unwrap_or_else(|e| e.into_inner()).push(this as usize);
    SMALL_COUNTS[0].fetch_add(1, Relaxed);
    true
}

/// With room again: textures made small ([`make_small`]) get the levels
/// their views ask for, the oldest first, up to `most` bytes of their whole
/// console layouts this call. A host copy made small is replaced (as by
/// [`want_level`]: made and uploaded at the next texture pass, its slots
/// showing the small one until that upload has run); one not made yet just
/// loses the mark. Returns how many grew.
// From cxchhh/victory-gta6 9bbd30e1f (without its shrink of unread
// textures, which rides on a read-feedback eviction walk our tree lacks).
#[cfg(windows)]
pub(crate) fn grow_small(most: u64) -> usize {
    use std::sync::atomic::Ordering::Relaxed;
    let list = std::mem::take(&mut *SMALL.lock().unwrap_or_else(|e| e.into_inner()));
    if list.is_empty() {
        return 0;
    }
    let mut keep = Vec::new();
    let mut grew = 0;
    let mut bytes = 0u64;
    {
        // (Not waited for: the sweep holds the table a while.)
        let Some(all) = textures_now() else {
            SMALL.lock().unwrap_or_else(|e| e.into_inner()).extend(list);
            return 0;
        };
        for at in list {
            if !all.contains(&at) {
                SMALL_COUNTS[2].fetch_add(1, Relaxed);
                continue;
            }
            // SAFETY: in the table, under its lock: a texture leaves it
            // before it is freed.
            let r = unsafe { &*(at as *const Resource) };
            if r.host.small.load(Relaxed) == 0 {
                continue;
            }
            if bytes >= most {
                keep.push(at);
                continue;
            }
            let mut made = match r.host.made.try_lock() {
                Ok(made) => made,
                Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => {
                    keep.push(at);
                    continue;
                }
            };
            r.host.small.store(0, Relaxed);
            SMALL_COUNTS[1].fetch_add(1, Relaxed);
            // (A copy that holds the levels its views asked for, as one made
            // small for having a copy already may: kept, not made again.)
            let asked = r.host.wanted.load(Relaxed);
            if made
                .as_ref()
                .is_some_and(|(host, _)| host.base > 0 && (asked == u32::MAX || host.base > base_level(&r.desc, asked)))
            {
                crate::texture::unstage(at as This);
                r.host.grown.store(true, Relaxed);
                if let Some(old) = made.take() {
                    REPLACED.lock().unwrap_or_else(|e| e.into_inner()).push((crate::host::moment(), old));
                }
                drop(made);
                // Its slots are due at the next pass, which makes the copy
                // with the levels their views show and shows it once its
                // upload has run (`HostHeap::texture_slot_flip`): until then
                // they show the small one.
                remade_due(r);
            }
            bytes += footprint(&r.desc).map_or(0, |f| f.size);
            grew += 1;
        }
    }
    SMALL.lock().unwrap_or_else(|e| e.into_inner()).extend(keep);
    grew
}

/// The slots of title texture `r`, whose host copy was taken out to be made
/// again with other levels, are due at the next texture pass (as if its
/// memory had been mapped again: `descriptor::host::remapped`).
#[cfg(windows)]
fn remade_due(r: &Resource) {
    // Its first byte alone: the slots of views that begin there. The title
    // packs other textures where its larger levels would be, and a range of
    // its whole size made theirs due as well.
    crate::descriptor::host::remapped(r.data() as usize, 1);
}

/// The line of textures made small for want of room ([`make_small`]),
/// every 5 s once there is one or a reason not to. From cxchhh/victory-gta6
/// 9bbd30e1f.
#[cfg(windows)]
pub(crate) fn small_status() {
    use std::sync::atomic::Ordering::Relaxed;
    let s = SMALL_COUNTS.each_ref().map(|n| n.load(Relaxed));
    let w = SMALL_WHY.each_ref().map(|n| n.load(Relaxed));
    let v = SMALL_NO_VIEW.each_ref().map(|n| n.load(Relaxed));
    if s[0] == 0 && w.iter().all(|&n| n == 0) {
        return;
    }
    tracing::info!(
        "textures made from their small levels for want of room (VICTORY_SMALL_WHEN_FULL), since the start: {}, grown to          their levels since {}, gone before they grew {}; waiting to grow now {}; not made small: switch off {}, not filled          by the title {}, not placed {}, an alias {}, refused {}, no smaller level {}, the pass's count reached {}, the card          past 97 % {}, no texture view {} (none {}, of a buffer {}, unordered {}, other {}); shown from the host copy they          had {}; made whole, small whole {}",
        s[0],
        s[1],
        s[2],
        small_waiting(),
        w[0],
        w[1],
        w[2],
        w[3],
        w[5],
        w[6],
        w[7],
        w[8],
        w[9],
        v[0],
        v[1],
        v[2],
        v[3],
        w[4],
        SMALL_COUNTS_WHOLE.load(Relaxed)
    );
}

/// Whether copies made small may grow into the free part of the texture
/// blocks with the card short of room: only while what the system counts in
/// use is under `VICTORY_GROW_PERCENT` (92) hundredths of the budget. Grown
/// there whatever the card's use, they held the memory given back to the
/// blocks and the card stood 4 to 12 % past its budget (their runs lt8 and
/// pa1).
// From cxchhh/victory-gta6 861a63eac (without its frame generation reserve)
#[cfg(windows)]
pub(crate) fn grow_room(memory: Option<[u64; 4]>) -> bool {
    static PERCENT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let percent = *PERCENT.get_or_init(|| {
        std::env::var("VICTORY_GROW_PERCENT").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(92).clamp(50, 100)
    });
    match memory {
        Some([budget, used, ..]) => used < budget / 100 * percent,
        None => false,
    }
}

/// Whether the card may still take small copies ([`make_small`]) while it has
/// no room for whole ones: what is in use, less the free part of the texture
/// blocks (a small copy is cut from those first: `crate::pool`), under 97
/// hundredths of its budget (past the budget the system moves the card's
/// memory into the PC's). Counted without the blocks' free part, the card
/// in play stood at 99 % of its budget with 1.7 GB free in them, and not one
/// small copy was made (run lt3).
#[cfg(windows)]
pub(crate) fn small_room(memory: Option<[u64; 4]>) -> bool {
    match memory {
        Some([budget, used, ..]) => used.saturating_sub(crate::pool::texture_room()) < budget / 100 * 97,
        None => true,
    }
}

/// Counts for the memory line: host copies of textures the title fills
/// alive and their bytes; such copies let go as idle since the start and
/// their bytes; made again after that and their bytes; and host copies made
/// since the start.
#[cfg(windows)]
pub(crate) static KINDS: [std::sync::atomic::AtomicU64; 7] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// Every title texture alive (not buffers), by address: for the sweep and
/// the memory line. A texture leaves the table before it is freed.
#[cfg(windows)]
static TEXTURES: std::sync::Mutex<std::collections::BTreeSet<usize>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

#[cfg(windows)]
fn textures() -> std::sync::MutexGuard<'static, std::collections::BTreeSet<usize>> {
    crate::lockstat::lock(crate::lockstat::L::Textures, &TEXTURES)
}

/// The title textures the host renders to or writes (targets, depth,
/// unordered access), by the address of their memory: what a view the
/// title places in that memory in another format shows ([`alias_of`]). A
/// texture leaves the table before it is freed.
/// Behind a reader-writer lock: looked up for every shader view a draw
/// shows, written when a target is made or released. A release takes the
/// writer's lock, so it still waits for every lookup that may pin it.
#[cfg(windows)]
static TARGETS_AT: std::sync::RwLock<std::collections::BTreeMap<u64, usize>> =
    std::sync::RwLock::new(std::collections::BTreeMap::new());

/// For `this`, a texture made for a view the title placed in memory
/// ([`texture_at`]): the title texture the host writes that lies in the
/// same memory, if there is one of the same size, levels and layers with
/// texels of the same width. The console reads such a texture through the
/// view as it is
/// (the title packs light as R9G9B9E5 into R32_UINT textures
/// with compute shaders, which cannot write R9G9B9E5, and samples them
/// through R9G9B9E5 views placed at the textures' addresses: the sky, the
/// sky and light probes, the bounced light the lighting pass adds). On the
/// host the two are two textures and what the shaders wrote exists in one
/// of them only: the other was filled from title memory, which nothing
/// writes, so everything read through such a view was black.
/// Textures of several levels or layers count too (the screen probes'
/// light atlas has four levels, the camera's sky light cache six layers,
/// the cloud and sky tables are volumes): only textures of one level and
/// one layer were found at first, and the programs behind the others read
/// the title's unwritten memory - the sky light cache's second stage wrote
/// all zeros from a first stage that held light (run 88).
/// `VICTORY_ALIAS_COPY=0`: none is found, as before; `=1`: only textures
/// of one level and one layer, as at first.
///
/// The texture found is pinned under the table's lock and handed out held
/// ([`AliasHeld`]): once the lock is let go the title can drop its last
/// reference (its recording threads release textures once their last use is
/// recorded) while the caller's alias copy still needs it, a use after free
/// or a copy from the next texture at the same address. A texture already
/// being released is not returned. Hand-ported from cccw's fxceless commit
/// a463dcb (#1336).
#[cfg(windows)]
pub(crate) fn alias_of(this: This) -> Option<AliasHeld> {
    alias_lookup(this, |other| crate::object::add_ref_alive(other).then_some(AliasHeld(other)))
}

/// Whether [`alias_of`] finds a texture for `this` (none is pinned).
#[cfg(windows)]
pub(crate) fn has_alias(this: This) -> bool {
    alias_lookup(this, |_| Some(())).is_some()
}

/// `this` kept alive until what is returned is dropped, unless it is being
/// released. The caller makes sure it is not freed yet (holds a lock its
/// release waits for, as [`alias_lookup`] does).
#[cfg(windows)]
pub(crate) fn pin(this: This) -> Option<AliasHeld> {
    (!this.is_null() && crate::object::add_ref_alive(this)).then_some(AliasHeld(this))
}

/// A title texture [`alias_of`] found, kept alive until this is dropped.
#[cfg(windows)]
pub(crate) struct AliasHeld(This);

#[cfg(windows)]
impl AliasHeld {
    /// The texture the handle keeps alive.
    pub(crate) fn get(&self) -> This {
        self.0
    }
}

#[cfg(windows)]
impl Drop for AliasHeld {
    fn drop(&mut self) {
        resource_release(self.0);
    }
}

/// [`alias_of`]'s search: `found` is called under the table's lock with the
/// texture, if there is one.
#[cfg(windows)]
fn alias_lookup<R>(this: This, found: impl FnOnce(This) -> Option<R>) -> Option<R> {
    use std::sync::atomic::Ordering::Relaxed;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if this.is_null()
        || !*ON.get_or_init(|| std::env::var_os("VICTORY_ALIAS_COPY").is_none_or(|v| v != "0"))
    {
        return None;
    }
    static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let whole =
        *WHOLE.get_or_init(|| std::env::var_os("VICTORY_ALIAS_COPY").is_none_or(|v| v != "1"));
    let r = resource(this);
    // A level count of 0 asks for a full chain: not counted here.
    let one = |d: &ResourceDesc| {
        d.dimension != BUFFER
            && d.mip_levels >= 1
            && d.depth_or_array_size >= 1
            && (whole || (d.mip_levels == 1 && d.depth_or_array_size == 1))
            && d.sample_count <= 1
    };
    if !r.host.placed.load(Relaxed) || !fills(&r.desc) || !one(&r.desc) {
        return None;
    }
    // Under the table's lock: a texture leaves it before it is freed.
    let targets = crate::lockstat::read(crate::lockstat::L::TargetsAt, &TARGETS_AT);
    let other = *targets.get(&(r.data() as u64))? as This;
    let o = resource(other);
    const DEPTH: u32 = 0x2;
    let same = one(&o.desc)
        && o.desc.dimension == r.desc.dimension
        && o.desc.width == r.desc.width
        && o.desc.height == r.desc.height
        && o.desc.mip_levels == r.desc.mip_levels
        && o.desc.depth_or_array_size == r.desc.depth_or_array_size
        && o.desc.flags & DEPTH == 0
        && target_format(o.desc.format) == o.desc.format
        && element(o.desc.format).is_some_and(|e| e.1 == 1 && Some(e) == element(r.desc.format));
    if !same && r.desc.sample_count <= 1 {
        // What shaders wrote there is on the card in the other texture; this
        // one is filled from title memory, which they never reached. Each
        // kind of pair is said once.
        static SAID: std::sync::Mutex<std::collections::BTreeSet<[u32; 6]>> =
            std::sync::Mutex::new(std::collections::BTreeSet::new());
        let pair = [
            r.desc.width as u32,
            r.desc.height,
            r.desc.format,
            o.desc.width as u32,
            o.desc.height,
            o.desc.format,
        ];
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if said.len() < 64 && said.insert(pair) {
            tracing::warn!(
                view = ?this,
                texture = ?other,
                "a placed texture lies where a texture the host writes does, and is not like it (width, height, format of each): {pair:?}, levels {} and {}, layers {} and {}",
                r.desc.mip_levels, o.desc.mip_levels, r.desc.depth_or_array_size, o.desc.depth_or_array_size
            );
        }
    }
    if same { found(other) } else { None }
}

/// Whether host copies are made on first use. On by default;
/// `VICTORY_LAZY_TEXTURES=0` makes each when the title creates its texture,
/// as before.
#[cfg(windows)]
fn lazy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAZY_TEXTURES").is_none_or(|v| v != "0"))
}

/// Whether a texture described by `desc` takes its contents from title
/// memory: one the host neither renders to nor writes (no target, depth or
/// unordered access flag). Its host copy can be made again from that
/// memory; any other texture's contents exist on the host alone.
#[cfg(windows)]
fn fills(desc: &ResourceDesc) -> bool {
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    desc.dimension != BUFFER && desc.flags & TARGET_DEPTH_UNORDERED == 0
}

/// Whether the title fills texture `this` itself ([`fills`]).
#[cfg(windows)]
pub(crate) fn title_fills(this: This) -> bool {
    !this.is_null() && fills(&resource(this).desc)
}

/// Whether a texture described by `desc` gets its host copy when a view of
/// it is written into a view heap, instead of on its first use: one the
/// host writes through unordered access alone (no target or depth flag)
/// whose texels take `most` bytes or fewer.
///
/// A host copy is made when a list names its texture. A target or a depth
/// texture is always named, by the list that binds it. A texture written
/// through unordered access may never be: the title's programs can take
/// both the view they write and the view they read from the view heap by an
/// index they read from a buffer, and then no list names it. The terrain's
/// virtual texture does: its page table (256x256 R16_UINT, six levels) is
/// written by `terrain_indirection_texture:CS_UpdateIndirection` and read
/// by the tessellated terrain's `PS_TexturedDeferred` that way. Its slot
/// waited for a whole run and read as nothing, so every lookup gave page 0:
/// one tile of the atlas repeated over the ground next to water, and
/// changed as the title drew that page again.
///
/// The size keeps this to tables. Of the 39 such textures nothing else had
/// made after 4,200 frames at a beach, 33 were under 1 MiB (1.9 MiB
/// together, the page table among them); the other six took 91 MiB.
/// From trustno1-coder/VIctory-NVIDIA cfa18bfbb.
#[cfg(windows)]
fn made_with_view(desc: &ResourceDesc, most: u64) -> bool {
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    const UNORDERED: u32 = 0x4;
    if desc.dimension == BUFFER || desc.flags & TARGET_DEPTH_UNORDERED != UNORDERED {
        return false;
    }
    let Some((bytes, block)) = element(desc.format) else {
        return false;
    };
    // Each level counted as it is (a one-texel-high texture's levels halve,
    // they do not quarter; a full chain asked with 0 levels is all of it).
    // `VICTORY_UNORDERED_EXACT_MIPS=0`: all levels a third more than the
    // first, as before.
    // From ScarlettPort 4087daa1d (= trustno1-coder/VIctory-NVIDIA b02c8334)
    if !crate::toggled!("VICTORY_UNORDERED_EXACT_MIPS") {
        let first = desc.width.div_ceil(block)
            * u64::from(desc.height).div_ceil(block)
            * bytes
            * u64::from(desc.depth_or_array_size.max(1))
            * u64::from(desc.sample_count.max(1));
        let all = if desc.mip_levels == 1 { first } else { first + first / 3 };
        return all <= most;
    }
    let mips = mip_count(desc);
    if mips > u64::BITS {
        return false;
    }
    let (width, height) = (desc.width, u64::from(desc.height));
    let layers = u64::from(desc.depth_or_array_size.max(1));
    let samples = u64::from(desc.sample_count.max(1));
    let mut remaining = most;
    for mip in 0..mips {
        let depth = if desc.dimension == TEXTURE_3D { (layers >> mip).max(1) } else { layers };
        let size = (width >> mip)
            .max(1)
            .div_ceil(block)
            .saturating_mul((height >> mip).max(1).div_ceil(block))
            .saturating_mul(bytes)
            .saturating_mul(depth)
            .saturating_mul(samples);
        let Some(after) = remaining.checked_sub(size) else {
            return false;
        };
        remaining = after;
    }
    true
}

/// Whether texture `this` gets its host copy when a view of it is written
/// into a view heap ([`made_with_view`]). `VICTORY_UNORDERED_NOW_KB` is the
/// most its texels take, 1024 by default; 0: none does, as before.
/// From trustno1-coder/VIctory-NVIDIA cfa18bfbb.
#[cfg(windows)]
pub(crate) fn made_with_its_view(this: This) -> bool {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| {
        std::env::var("VICTORY_UNORDERED_NOW_KB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            // (No overflow on a huge value; from ScarlettPort 4087daa1d.)
            .and_then(|kb| kb.checked_mul(1024))
            .unwrap_or(1 << 20)
    });
    !this.is_null() && most > 0 && made_with_view(&resource(this).desc, most)
}

/// Whether `this` is a texture whose host copy is not made yet (and may
/// still be): a descriptor slot written with a view of it waits
/// (`crate::descriptor::make_waiting`).
#[cfg(windows)]
pub(crate) fn host_waits(this: This) -> bool {
    if this.is_null() || !lazy() {
        return false;
    }
    let r = resource(this);
    r.desc.dimension != BUFFER
        && !r.host.refused.load(std::sync::atomic::Ordering::Relaxed)
        && r.host.made.lock().unwrap_or_else(|e| e.into_inner()).is_none()
}

/// Whether texture `this` has no host copy because the card had no room for
/// it when it was last asked for ([`NoTexture::ForNow`]): it is asked for
/// again on a use after [`NO_ROOM_AGAIN_MS`].
/// From ProjectLeonida/mandy bcf8afc59 (its texture pass's use is ours
/// already: a slot without a host texture is looked at again after 1, 2,
/// 4, ... frames; here for the test).
#[cfg(all(windows, test))]
pub(crate) fn waits_for_room(this: This) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() {
        return false;
    }
    let r = resource(this);
    r.desc.dimension != BUFFER && r.host.no_room.load(Relaxed) != 0 && !r.host.refused.load(Relaxed)
}

/// Whether a texture the card had no room for is asked for again
/// ([`NoTexture::ForNow`]) instead of refused for the run.
/// `VICTORY_NO_ROOM_AGAIN=0`: refused for the run, as before.
/// From ProjectLeonida/mandy bcf8afc59
#[cfg(windows)]
fn no_room_again() -> bool {
    crate::toggled!("VICTORY_NO_ROOM_AGAIN")
}

/// The host side of title texture `this`: made now if it is not there and
/// `make` says so. `None` for buffers, for textures the host refuses, and
/// for one the card had no room for a moment ago.
#[cfg(windows)]
fn hosted(this: This, make: bool) -> Option<Made> {
    use std::sync::atomic::Ordering::Relaxed;
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    if made.is_none() {
        if !make || r.host.refused.load(Relaxed) {
            return None;
        }
        // The card had no room for it a moment ago: not asked again on
        // every use (`NO_ROOM_AGAIN_MS`). From ProjectLeonida/mandy bcf8afc59
        let no_room = r.host.no_room.load(Relaxed);
        if no_room != 0 && !crate::host::long_ago(no_room, NO_ROOM_AGAIN_MS, 0) {
            return None;
        }
        let clear = r
            .host
            .clear
            .as_ref()
            .map_or(std::ptr::null(), |c| std::ptr::from_ref(c).cast::<c_void>());
        // Levels on demand (`crate::tiles`): a texture the title places in
        // memory and fills, of a megabyte or more, that does not hold all
        // its levels now, is made without memory and given it level by
        // level. It does not hold them all if its memory is not all
        // mapped, if the next texture starts inside its span, or if a
        // view of it starts below level 0. Every other texture, and this
        // one if the card will not have it so, is made as before.
        const TEXTURE_2D: u32 = 3;
        let mut tiled = None;
        let mut texture = None;
        let shape_fits = fills(&r.desc)
            && r.desc.dimension == TEXTURE_2D
            && r.desc.depth_or_array_size == 1
            && r.desc.mip_levels > 1
            && r.desc.sample_count <= 1;
        // (Not when only a gap of a texture block may be had,
        // `crate::pool::in_gaps`: tiles are memory of their own; from
        // edsuuu/VI-BR-PORT c174c244b.)
        if shape_fits && r.host.placed.load(Relaxed) && crate::tiles::wanted() && !crate::pool::gaps_only() {
            use crate::tiles::{Why, why};
            why(Why::Looked);
            let bytes = footprint(&r.desc).map_or(0, |f| f.size);
            let start = r.data() as u64;
            // What the upload can read: a console layout, no XOR mode
            // (`crate::texture` `staging`).
            let readable = texture_layout(&r.desc).is_some_and(|t| !t.planes[0].layout.desc.swizzle.xor());
            let big = bytes >= crate::tiles::floor();
            let partly = readable
                && big
                && (!crate::texture::committed(r.data().cast_const(), bytes as usize)
                    || crate::descriptor::host::next_start(start, start.saturating_add(bytes)).is_some()
                    || crate::descriptor::host::first_viewed(start).is_some_and(|first| first > 0));
            let reserved = if partly { host_texture_as(&r.desc, r.host.state, clear, true).ok() } else { None };
            let cut = reserved
                .as_ref()
                .zip(crate::host::host())
                .and_then(|(t, host)| crate::tiles::Tiled::make(&host.device, t, u32::from(r.desc.mip_levels)));
            why(if !readable {
                Why::Unreadable
            } else if !big {
                Why::Small
            } else if !partly {
                Why::Whole
            } else if reserved.is_none() {
                Why::NoReserved
            } else if cut.is_none() {
                Why::NotCut
            } else {
                Why::Made
            });
            // (Both or neither: a reserved texture the card will not cut
            // into tiles is dropped here, and the old kind is made below.)
            if cut.is_some() {
                tiled = cut;
                texture = reserved;
            }
        }
        // The levels views show ([`held_only`]), those of the slots shaders
        // pick by index among them.
        let mut base = 0;
        let mut prefill = None;
        // (Not for a texture made level by level just above: it has all
        // its levels, from 0.)
        if texture.is_none() && shape_fits && r.host.placed.load(Relaxed) && held_only() && !has_alias(this) {
            let wanted = r.host.wanted.load(Relaxed);
            let viewed = crate::descriptor::host::first_viewed(r.data() as u64).unwrap_or(u32::MAX);
            let first = wanted.min(viewed);
            base = base_level(&r.desc, if first == u32::MAX { 0 } else { first });
            // The store has its larger levels: made whole at once.
            if over_cap(&r.desc) == 0
                && capped_world_mip(&r.desc) == 0
                && base > 0
                && tiled.is_none()
                && let Some(found) = stored_levels(r, first)
            {
                base = 0;
                prefill = Some(found);
            }
            // Made small for want of room ([`make_small`]): from that level
            // on (a level the host can have as level 0, as `base` is).
            base = base.max(r.host.small.load(Relaxed));
        }
        let texture = match texture {
            Some(texture) => Ok(texture),
            None => host_texture(&r.desc.from_level(base), r.host.state, clear),
        };
        let texture = match texture {
            Ok(texture) => texture,
            // Turned down for want of a gap of a block (`crate::pool::in_gaps`):
            // not refused, it is made as any other later.
            Err(_) if crate::pool::turned_down() => return None,
            // A texture whose host texture could not be made kept that
            // answer for the run, so one first asked for while the card was
            // full read black to the end. Out of room (or no host yet) is
            // not a refusal: the texture is made on a later use.
            // From ProjectLeonida/mandy bcf8afc59
            Err(NoTexture::ForNow) if no_room_again() => {
                r.host.no_room.store(crate::host::moment().max(1), Relaxed);
                NOT_MADE_FOR_NOW.fetch_add(1, Relaxed);
                return None;
            }
            Err(_) => {
                r.host.refused.store(true, Relaxed);
                return None;
            }
        };
        if r.host.no_room.swap(0, Relaxed) != 0 {
            MADE_AFTER_NO_ROOM.fetch_add(1, Relaxed);
        }
        let twin = twin_texture(&r.desc, &texture);
        // One line per depth texture with unordered access: its address is
        // the one target dumps and the captured frame's list of commands
        // name.
        if r.desc.flags & 6 == 6 {
            tracing::info!(
                resource = ?this,
                desc = ?r.desc,
                twin = twin.is_some(),
                "depth texture with unordered access"
            );
        }
        let state = crate::host::legal_state(&texture, crate::host::texture_state(r.host.state));
        let mut host = match tiled {
            Some(tiled) => HostTexture::new_tiled(texture, state, tiled),
            None => HostTexture::new(texture, state),
        };
        host.base = base;
        *host.prefill.get_mut().unwrap_or_else(|e| e.into_inner()) = prefill;
        host.grown.store(r.host.grown.swap(false, Relaxed), Relaxed);
        if base > 0 {
            HELD[0].fetch_add(1, Relaxed);
            HELD[1].fetch_add(host.bytes, Relaxed);
            HELD[3].fetch_add(footprint(&r.desc).map_or(0, |f| f.size), Relaxed);
        }
        host.filled = fills(&r.desc);
        if host.filled {
            KINDS[0].fetch_add(1, Relaxed);
            KINDS[1].fetch_add(host.bytes, Relaxed);
        }
        if r.host.gone.load(Relaxed) {
            KINDS[4].fetch_add(1, Relaxed);
            KINDS[5].fetch_add(host.bytes, Relaxed);
        }
        KINDS[6].fetch_add(1, Relaxed);
        *made = Some((std::sync::Arc::new(host), twin));
        // Slots the title wrote with views of it while it had no host copy
        // are made before the next submission runs.
        crate::descriptor::texture_made(this as usize);
    }
    let now = crate::host::moment();
    if r.host.used.load(Relaxed) != now {
        r.host.used.store(now, Relaxed);
    }
    made.clone()
}

/// The host copy of title texture `this` if it is made, without making it
/// (for diagnostics, which must not count as a use).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn host_made<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (host, _) = hosted(this, false)?;
    // SAFETY: as in `host_resource`.
    Some(unsafe { &*std::ptr::from_ref(&host.texture) })
}

/// Unconditional host-texture floor for a given local VRAM budget (`None` when
/// the adapter does not report one): up to 2 GiB, capped at a quarter of the
/// reported budget so 4–6 GiB cards do not bypass the budget check early.
#[cfg(any(windows, test))]
fn texture_floor_bytes(vram_budget: Option<u64>) -> u64 {
    const MAX_FLOOR: u64 = 2 << 30;
    match vram_budget {
        Some(budget) => MAX_FLOOR.min(budget / 4),
        None => MAX_FLOOR,
    }
}

/// The limit `VICTORY_TEXTURE_BUDGET_MB` sets on the bytes of host copies of
/// the title's textures, if it is set.
#[cfg(windows)]
fn texture_budget_bytes() -> Option<u64> {
    static LIMIT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        let mb = std::env::var("VICTORY_TEXTURE_BUDGET_MB").ok()?;
        mb.trim().parse::<u64>().ok().map(|mb| mb << 20)
    })
}

/// The card's keep rule (`a`) and the `VICTORY_TEXTURE_BUDGET_MB` one (`b`)
/// together: whichever lets idle copies go sooner, and the larger trim. The
/// budget stopped new copies ([`room`]) but let none of the idle ones go.
// From ProjectLeonida/mandy 02d422a9f (there from maren-halv/VIctory-DXR
// d32bc4f, GPL-3.0).
#[cfg(any(windows, test))]
fn tighter_keep(a: (u64, u64), b: (u64, u64)) -> (u64, u64) {
    if b.1 == u64::MAX {
        a
    } else if a.1 == u64::MAX {
        if a.0 <= b.0 { a } else { b }
    } else {
        (a.0.min(b.0), a.1.max(b.1))
    }
}

/// Whether more host copies of textures the title fills may be made for
/// shaders that pick textures by index (`draw.rs` `heap_textures`): always
/// up to [`texture_floor_bytes`] bytes of them, beyond that while the card's
/// memory in use by this process is under nine tenths of the budget the system
/// gives it ([`room_percent`] says another share; `VICTORY_TEXTURE_BUDGET_MB`
/// sets a limit on those copies' bytes instead). Past the budget the system moves the card's memory into the PC's,
/// which ended runs 20 and 24.
#[cfg(windows)]
pub(crate) fn room(memory: Option<[u64; 4]>) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    const WITHOUT_BUDGET: u64 = 4 << 30;
    // (With the tiles of the copies made level by level, whose own bytes
    // count as none: `crate::tiles`.)
    let filled = KINDS[1].load(Relaxed) + crate::tiles::given_total();
    if let Some(limit) = texture_budget_bytes() {
        return filled < limit;
    }
    let floor = texture_floor_bytes(memory.map(|[budget, ..]| budget));
    if filled < floor {
        return true;
    }
    match memory {
        // What is kept for card copies of title buffers not made yet
        // (`crate::shadow::card_room_kept`) and for the render targets a
        // world makes in its first frame ([`targets_room_kept`]) counts as
        // used.
        Some([budget, used, ..]) => {
            let credited = used.saturating_sub(crate::pool::texture_room() + crate::pool::staging_card_bytes())
                + crate::shadow::card_room_kept()
                + targets_room_kept()
                < budget / 100 * room_percent();
            // From readmet3xt-lab/foxhound 4349ab56e: the card's memory in
            // use as the system counts it (`VICTORY_ROOM_REAL`, on by
            // default; `=0` as before). The room above takes what lies free
            // in texture blocks for room, which it is only for a texture that
            // fits a hole: foxhound saw 1.1 to 1.9 GB free in blocks with the
            // process past its budget and "room" said all the while, ending
            // in device hangs and "out of VRAM" at 99-100 % of the budget
            // (foxhound #27, #29). With the switch there is no room either
            // while what is in use is within 256 MB of the budget.
            if credited && used + REAL_MARGIN > budget {
                let n = ROOM_REAL.fetch_add(1, Relaxed) + 1;
                let on = crate::toggled!("VICTORY_ROOM_REAL");
                if n == 1 || n.is_multiple_of(20_000) {
                    tracing::info!(
                        times = n,
                        in_use_mb = used >> 20,
                        budget_mb = budget >> 20,
                        free_in_blocks_mb = crate::pool::texture_room() >> 20,
                        refused = on,
                        "room for textures by what lies free in texture blocks alone: the card's memory in use is at its budget (VICTORY_ROOM_REAL, on unless =0, says no room then)"
                    );
                }
                if on {
                    return false;
                }
            }
            credited
        }
        None => filled < WITHOUT_BUDGET,
    }
}

/// How near its budget the card's memory in use may come before
/// `VICTORY_ROOM_REAL` says there is no room ([`room`]).
// From readmet3xt-lab/foxhound 4349ab56e
#[cfg(windows)]
const REAL_MARGIN: u64 = 256 << 20;
/// Since the start: askings of [`room`] that found room by the free space in
/// texture blocks alone, with the card's memory in use at its budget.
#[cfg(windows)]
static ROOM_REAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The bytes of the card's memory the texture queue leaves free for
/// render targets and other host copies the host itself writes that are
/// not made yet: `VICTORY_CARD_ROOM_FOR_TARGETS_MB` (3,072; 0: none, as
/// before) less what such copies hold now.
///
/// Measured (runs 193, 197, 198): 652 MB of them before the world, 2,255
/// to 2,352 MB right after its first frame, 2,800 to 3,100 MB two minutes
/// on, none of them idle (run 198's census). They are made with no room
/// test, in the same frame as the card copies of title buffers (762 MB),
/// after the texture queue has filled the card to its line with textures
/// written while the world loaded (7.3 GB of them at the first world frame
/// of run 193, of which 2.3 GB were let go again within 13 seconds). The
/// card then stood at 99 to 100.5 % of its budget, buffer copies were
/// turned down for good (31 of 95 made: the frame 355 ms where 95 give
/// 238), and the queue was refused from the first world frame on. With
/// their room kept, the queue stops that much earlier while the world
/// loads and gets it back as the targets are made.
#[cfg(windows)]
pub(crate) fn targets_room_kept() -> u64 {
    use std::sync::atomic::Ordering::Relaxed;
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| {
        std::env::var("VICTORY_CARD_ROOM_FOR_TARGETS_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(3072 << 20, |mb| mb.min(8192) << 20)
    });
    // Every host texture's bytes less those of the copies the title fills.
    let targets = HOST_TEXTURES[1].load(Relaxed).saturating_sub(KINDS[1].load(Relaxed));
    static SETTLE: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    let (settle_ms, settled_keep) = *SETTLE.get_or_init(|| {
        let env = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok());
        (
            env("VICTORY_CARD_ROOM_FOR_TARGETS_SETTLE_S").unwrap_or(20).saturating_mul(1000),
            env("VICTORY_CARD_ROOM_FOR_TARGETS_SETTLED_MB").unwrap_or(512).min(8192) << 20,
        )
    });
    static PEAK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static GREW_AT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = crate::host::now_ms();
    let peak = PEAK.load(Relaxed);
    if targets > peak + TARGETS_GROWTH || peak == 0 {
        PEAK.store(targets.max(1), Relaxed);
        GREW_AT.store(now, Relaxed);
    }
    let settled = settle_ms > 0 && targets_settled(targets, now.saturating_sub(GREW_AT.load(Relaxed)), settle_ms);
    let kept = targets_keep(most, targets, settled, settled_keep);
    match targets_follow(targets, now) {
        Some(all) => kept.min(all.min(most).saturating_sub(targets)),
        None => kept,
    }
}

/// What is kept for render targets in all once the world has drawn
/// (`VICTORY_CARD_ROOM_FOR_TARGETS_FOLLOW`, on unless `0`; not with
/// `VICTORY_CARD_ROOM_FOR_TARGETS_MB` set, which keeps that many as
/// before): the most the textures the host writes held at once and
/// [`targets_followed`]'s margin, from 30 frames and two seconds after the
/// world's first frame (500 draws or more a frame). `None` before that. The rule is edsuuu's
/// 7e818069 ("the room kept for render targets follows what they take once
/// the world has drawn"), brought over beside the settling above, which
/// never came in the opening cutscene: its targets grow by 30-90 MB every
/// ten to thirty seconds (990 -> 1,351 MB in run ru7), each growth kept
/// the whole 3,072 MB for twenty seconds more, and 1,720-1,900 MB stood
/// kept for targets that never came while the card had 2.0-3.2 GB under
/// its budget. That room was what ended the texture passes: 247 passes
/// ended by room and 11,282 levels given small-only in run ru7 (332 and
/// 14,731 in ru2), none of either in run cr1 with 1,792 MB kept in all by
/// hand, and the card's peak the same (12,549 MB against 12,528).
///
/// That commit waits 300 frames, which is half a minute of this cutscene:
/// in run cr2 the rule came 33 s after the world's first frame and all 99
/// passes ended by room (4,037 levels small-only) fell 4 to 14 s after
/// it, none in the 70 s after the rule came. The targets are made in the
/// world's first frame (351 -> 1,042 MB) and grew 334 MB in the 90 s
/// after, which the margin holds.
///
/// Each second the card's memory in use stands over the system's budget
/// the margin grows by 256 MB for the run, as in that commit.
#[cfg(windows)]
fn targets_follow(targets: u64, now_ms: u64) -> Option<u64> {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    const SETTLE_FRAMES: u64 = 30;
    const SETTLE_MS: u64 = 2000;
    const GROW_STEP: u64 = 256 << 20;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| {
        std::env::var_os("VICTORY_CARD_ROOM_FOR_TARGETS_FOLLOW").is_none_or(|v| v != "0")
            && std::env::var_os("VICTORY_CARD_ROOM_FOR_TARGETS_MB").is_none()
    }) {
        return None;
    }
    static PEAK: AtomicU64 = AtomicU64::new(0);
    static GROWN: AtomicU64 = AtomicU64::new(0);
    static WORLD_AT: AtomicU64 = AtomicU64::new(u64::MAX);
    static WORLD_MS: AtomicU64 = AtomicU64::new(0);
    // The frame and the draws so far at the last look in another frame.
    static LAST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    static SECOND: AtomicU64 = AtomicU64::new(0);
    let peak = PEAK.fetch_max(targets, Relaxed).max(targets);
    let frame = crate::frame::current();
    let mut world = WORLD_AT.load(Relaxed);
    if world == u64::MAX {
        let before = LAST[0].load(Relaxed);
        if frame > before {
            let drawn = crate::draw::drawn();
            let since = drawn.saturating_sub(LAST[1].swap(drawn, Relaxed));
            LAST[0].store(frame, Relaxed);
            if before != 0 && since / (frame - before) >= 500 && WORLD_AT.compare_exchange(u64::MAX, frame, Relaxed, Relaxed).is_ok() {
                WORLD_MS.store(now_ms, Relaxed);
                tracing::info!(frame, "the world's first frame (500 draws or more): the room kept for render targets follows what they take 30 frames and two seconds from here (VICTORY_CARD_ROOM_FOR_TARGETS_FOLLOW)");
                world = frame;
            }
        }
    }
    if world == u64::MAX || frame.saturating_sub(world) < SETTLE_FRAMES || now_ms.saturating_sub(WORLD_MS.load(Relaxed)) < SETTLE_MS {
        return None;
    }
    let second = now_ms / 1000 + 1;
    if SECOND.swap(second, Relaxed) != second
        && let Some([budget, used, ..]) = crate::host::host().and_then(|h| h.video_memory())
        && used > budget
    {
        let grown = GROWN.load(Relaxed);
        if grown < 3072 << 20 {
            GROWN.store(grown + GROW_STEP, Relaxed);
            tracing::warn!(
                "the card's memory in use ({} MB) is over the system's budget ({} MB): 256 MB more are kept for render targets from here on ({} MB added in all)",
                used >> 20,
                budget >> 20,
                (grown + GROW_STEP) >> 20
            );
        }
    }
    let all = targets_followed(peak, GROWN.load(Relaxed));
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::info!(
            "the room kept for render targets follows what they take: {} MB in all ({} MB held at most, {} MB now) instead of 3,072",
            all >> 20,
            peak >> 20,
            targets >> 20
        );
    }
    Some(all)
}

/// What is kept for render targets in all once what they take is known
/// ([`targets_follow`]): the most they held (`peak`), a quarter of it more
/// (at least 384 MB: a cutscene's larger targets fit there), and what
/// overruns of the budget added (`grown`).
#[cfg(any(windows, test))]
fn targets_followed(peak: u64, grown: u64) -> u64 {
    peak + (peak / 4).max(384 << 20) + grown
}

/// Growth of the targets' bytes past their highest so far that counts as
/// new targets being made ([`targets_room_kept`]).
#[cfg(any(windows, test))]
const TARGETS_GROWTH: u64 = 32 << 20;

/// Whether the render targets are made ([`targets_room_kept`]): more than
/// the 652 MB of them before the world (runs 193-198), and none grown by
/// [`TARGETS_GROWTH`] for `settle_ms` (`VICTORY_CARD_ROOM_FOR_TARGETS_SETTLE_S`,
/// 20 unless set; 0: never, the room is kept whole as before).
#[cfg(any(windows, test))]
fn targets_settled(targets: u64, since_growth_ms: u64, settle_ms: u64) -> bool {
    targets >= 1 << 30 && since_growth_ms >= settle_ms
}

/// The room kept for render targets ([`targets_room_kept`]): the most less
/// the targets alive, and once they are made at most `settled_keep`
/// (`VICTORY_CARD_ROOM_FOR_TARGETS_SETTLED_MB`, 512 unless set).
///
/// Run v0 (Series S, 16 GB card): the targets came to 1,413-1,424 MB and
/// stayed there for minutes, so 1,647 MB of the 3,072 were kept for targets
/// that never came, counted as used by the texture queue's line while
/// 19,099 textures waited and the card had 2.6 GB under its budget. When
/// targets grow again the whole room is kept again until they settle.
#[cfg(any(windows, test))]
fn targets_keep(most: u64, targets: u64, settled: bool, settled_keep: u64) -> u64 {
    let keep = most.saturating_sub(targets);
    if settled { keep.min(settled_keep) } else { keep }
}

/// [`room`] as it was at most a tenth of a second ago, for a question
/// asked of many textures a frame ([`room`] asks the system each time).
#[cfg(windows)]
pub(crate) fn room_lately() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    // The tenth of a second of the last asking, counted from 1, and its
    // answer in the lowest bit.
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let tenth = crate::host::now_ms() / 100 + 1;
    let last = LAST.load(Relaxed);
    if last >> 1 == tenth {
        return last & 1 != 0;
    }
    let room = room(crate::host::host().and_then(|h| h.video_memory()));
    LAST.store((tenth << 1) | u64::from(room), Relaxed);
    room
}

/// The share of the card's budget, in percent, up to which host copies of
/// textures picked by index are made ([`room`]): 90 unless
/// `VICTORY_TEXTURE_ROOM_PERCENT` says another (50 to 97). At 90 about a
/// tenth of the budget, 1,020 MB of 10,200, stays unused while thousands of
/// textures wait (runs 170-174); the card copies of title buffers from
/// 1 MiB up take 449 MB more of the card than before (941 against 492),
/// and 94 gives the textures about that much back.
///
/// On the Series X profile the default is 95 (`VICTORY_ROOM_X`, on unless
/// `=0`: 90 as before). Run x1 (Series X, the open-world save): the render
/// targets held 3,768 MB against 1,498 on Series S (run r8g, same save and
/// build), the card stood at 13.5 GB against 11.2, the system's budget
/// dipped from 15,419 to 14,471 MB, so 90 % of it (13,024 MB) was under what
/// was in use: from the world's 75th second on the queue was refused for
/// room (`card without room`, `refused_for_room=1025`), 57,000 slots stayed
/// due, and the slots that waited showed nothing: walls, ceilings and the
/// character's face black. The targets are the difference, and they are
/// counted as in use already; [`REAL_MARGIN`] still says no room within
/// 256 MB of the budget. (At 1920x1080, run x2, the targets were Series S's
/// and nothing was refused for room: the black there is the pass's backlog,
/// `draw.rs` `texspk_catchup`.)
#[cfg(windows)]
fn room_percent() -> u64 {
    static PERCENT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *PERCENT.get_or_init(|| {
        room_percent_for(
            std::env::var("VICTORY_TEXTURE_ROOM_PERCENT").ok().and_then(|v| v.trim().parse::<u64>().ok()),
            crate::console::current() == crate::console::Console::SeriesX && crate::toggled!("VICTORY_ROOM_X"),
        )
    })
}

/// [`room_percent`]: what `VICTORY_TEXTURE_ROOM_PERCENT` asks (50 to 97),
/// else 95 on Series X with `VICTORY_ROOM_X` (`series_x`), else 90.
#[cfg(any(windows, test))]
fn room_percent_for(asked: Option<u64>, series_x: bool) -> u64 {
    match asked {
        Some(percent) => percent.clamp(50, 97),
        None if series_x => 95,
        None => 90,
    }
}

/// For the card accounting line ([`card_accounting`]): the title texture
/// made for a view of memory at `address` with the resource description
/// `desc`, if there is one ([`texture_at`] makes it; this does not).
#[cfg(windows)]
pub(crate) fn placed_known(address: u64, desc: &[u32; 14]) -> Option<This> {
    // Without the filler words and with them: whichever `texture_at` keeps.
    let mut key = *desc;
    key[1] = 0;
    key[13] = 0;
    let map = PLACED_TEXTURES.read().unwrap_or_else(|e| e.into_inner());
    map.get(&(address, key)).or_else(|| map.get(&(address, *desc))).map(|&r| r as This)
}

/// For the card accounting line: whether title texture `this` has a host
/// copy now (2), had one that was let go and not made again (1), or never
/// had one (0); the bytes (its host copy's on the card, or without one
/// what its console layout takes in title memory); and where its title
/// memory is. `None` for buffers. Not a use of the texture.
#[cfg(windows)]
pub(crate) fn copy_state(this: This) -> Option<(u8, u64, u64)> {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let memory = r.data() as u64;
    let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    Some(match made.as_ref() {
        Some((host, _)) => (2, host.bytes, memory),
        None => (u8::from(r.host.gone.load(Relaxed)), footprint(&r.desc).map_or(0, |f| f.size), memory),
    })
}

/// One line of where the card's memory is and what the queue of textures
/// picked by index would need (`VICTORY_CARD_ACCOUNTING=1`; `draw.rs`
/// `card_accounting` says when, and hands over the queue's side: `room`
/// as the pass found it, `due` its counts, `never` and `gone` the memory
/// of the due textures without a host copy). The line holds
/// - the host copies of textures the title fills that are alive: how
///   many, their bytes, and the bytes of the levels whose title memory is
///   not mapped (a host copy is made with every level of the description;
///   a texture streaming in has its small levels only). A copy's bytes
///   are shared out to its levels by their texels, so that part is an
///   estimate;
/// - the due slots: how many, and their textures by what they have on
///   the card (a host copy alive: no card memory needed; never one; one
///   that was let go), with the bytes the last two would need and how
///   much of their memory is mapped now;
/// - the host copies let go, made again and made since the line before.
///
/// The textures are noted under the table's lock (their memory, their
/// description, their copy's bytes: about a millisecond for 18,000) and
/// the kernel is asked about their memory on a thread of its own, after
/// the lock is given back: one question for a texture that is all there
/// (up to 256 pages each; 18,000 textures of 5.5 GB are 1.4 million
/// pages, some 20,000 questions), one per level and array slice more for
/// one that is not. Not measured: a tenth to half a second is expected,
/// and the line says what it took. No line is begun while one is walking.
#[cfg(windows)]
pub(crate) fn card_accounting(room: bool, due: [u64; 5], never: Vec<(u64, u64)>, gone: Vec<(u64, u64)>) {
    use std::sync::atomic::Ordering::Relaxed;
    static WALKING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    // Host copies let go and their bytes, made again and their bytes, and
    // made in all, at the line before.
    static BEFORE: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
    if WALKING.swap(true, Relaxed) {
        return;
    }
    let began = std::time::Instant::now();
    // (The last: made level by level, its bytes are those of its tiles.)
    let mut copies: Vec<(usize, ResourceDesc, u64, bool)> = Vec::new();
    // Textures the title fills without a host copy: never one, one let go.
    let mut without = [0u64; 2];
    {
        let all = textures();
        for &at in all.iter() {
            // SAFETY: as in `let_go_idle`.
            let r = unsafe { &*(at as *const Resource) };
            if !fills(&r.desc) {
                continue;
            }
            let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
            match made.as_ref() {
                Some((host, _)) => copies.push(match &host.tiled {
                    Some(tiled) => (r.data() as usize, r.desc, tiled.given_bytes(), true),
                    None => (r.data() as usize, r.desc, host.bytes, false),
                }),
                None => without[usize::from(r.host.gone.load(Relaxed))] += 1,
            }
        }
    }
    let kinds = KINDS.each_ref().map(|k| k.load(Relaxed));
    let mut since = [0u64; 5];
    for ((slot, now), before) in since.iter_mut().zip([kinds[2], kinds[3], kinds[4], kinds[5], kinds[6]]).zip(&BEFORE) {
        *slot = now.saturating_sub(before.swap(now, Relaxed));
    }
    let video = crate::host::host().and_then(|h| h.video_memory());
    let noted_us = began.elapsed().as_micros() as u64;
    let walk = move || {
        fn texels(m: &texture::Mip) -> u64 {
            u64::from(m.width) * u64::from(m.height) * u64::from(m.depth)
        }
        let began = std::time::Instant::now();
        // Copies; their bytes; the bytes of levels not mapped; copies with
        // a level not mapped; with the largest level not mapped; with no
        // level mapped; copies without a console layout (not asked).
        let mut c = [0u64; 7];
        // Of the copies: made level by level, and the bytes of their tiles.
        let mut on_demand = [0u64; 2];
        for &(memory, desc, bytes, by_level) in &copies {
            c[0] += 1;
            c[1] += bytes;
            if by_level {
                on_demand[0] += 1;
                on_demand[1] += bytes;
                continue;
            }
            let Some(layout) = texture_layout(&desc).map(|t| t.planes[0].layout.clone()) else {
                c[6] += 1;
                continue;
            };
            if layout.size == 0 || crate::texture::committed(memory as *const u8, layout.size as usize) {
                continue;
            }
            c[3] += 1;
            // Every slice holds the whole chain: the levels of the tail in
            // its first block, the others after it from the smallest up
            // (`victory_formats::texture::Layout`).
            let mips = &layout.mips;
            let tail = (layout.first_tail_mip as usize).min(mips.len());
            let there = |from: u64, to: u64| {
                (0..u64::from(layout.slices)).all(|slice| {
                    let at = memory as u64 + slice * layout.slice_size + from;
                    crate::texture::committed(at as *const u8, (to - from) as usize)
                })
            };
            let all: u64 = mips.iter().map(texels).sum::<u64>().max(1);
            let (mut missing, mut any) = (0u64, false);
            for (level, m) in mips.iter().enumerate().take(tail) {
                let end = if level == 0 { layout.slice_size } else { mips[level - 1].offset };
                if end <= m.offset {
                    continue;
                }
                if there(m.offset, end) {
                    any = true;
                } else {
                    missing += texels(m);
                    c[4] += u64::from(level == 0);
                }
            }
            if tail < mips.len() {
                if there(0, layout.alignment.min(layout.slice_size).max(1)) {
                    any = true;
                } else {
                    missing += mips[tail..].iter().map(texels).sum::<u64>();
                }
            }
            c[2] += (u128::from(bytes) * u128::from(missing) / u128::from(all)) as u64;
            c[5] += u64::from(!any);
        }
        // Of the due textures without a host copy: how many; the bytes of
        // their memory; with all of it mapped, and those bytes; with part
        // of it mapped, and the bytes that are; with none of it mapped.
        let mapped = |list: &[(u64, u64)]| {
            let mut n = [0u64; 7];
            for &(at, len) in list {
                n[0] += 1;
                n[1] += len;
                let there = crate::texture::mapped_bytes(at as *const u8, len as usize);
                if len > 0 && there >= len {
                    n[2] += 1;
                    n[3] += len;
                } else if there > 0 {
                    n[4] += 1;
                    n[5] += there;
                } else {
                    n[6] += 1;
                }
            }
            n
        };
        let (never, gone) = (mapped(&never), mapped(&gone));
        let [budget_mb, used_mb] = video.map_or([0, 0], |v| [v[0] >> 20, v[1] >> 20]);
        let [copies_n, copies_mb, unmapped_mb, partly, largest, nothing, unknown] =
            [c[0], c[1] >> 20, c[2] >> 20, c[3], c[4], c[5], c[6]];
        let [without_never, without_gone] = without;
        let [due_slots, due_uploaded, due_other, alive_n, alive_mb] = [due[0], due[1], due[2], due[3], due[4] >> 20];
        let [never_n, never_mb, never_whole, never_whole_mb, never_part, never_part_mb, never_none] =
            [never[0], never[1] >> 20, never[2], never[3] >> 20, never[4], never[5] >> 20, never[6]];
        let [gone_n, gone_mb, gone_whole, gone_whole_mb, gone_part, gone_part_mb, gone_none] =
            [gone[0], gone[1] >> 20, gone[2], gone[3] >> 20, gone[4], gone[5] >> 20, gone[6]];
        let [let_go, let_go_mb, again, again_mb, made] = [since[0], since[1] >> 20, since[2], since[3] >> 20, since[4]];
        let walk_ms = began.elapsed().as_millis() as u64;
        let [by_level_n, by_level_mb] = [on_demand[0], on_demand[1] >> 20];
        tracing::info!(
            "card accounting: room {room}, the card {used_mb} MB in use of a budget of {budget_mb} MB; host copies of textures the title \
             fills: {copies_n} alive {copies_mb} MB, of which {unmapped_mb} MB are levels whose title memory is not mapped ({partly} copies \
             with such a level, {largest} of them the largest level, {nothing} with no level mapped; {unknown} without a console layout, not \
             asked); title textures without a host copy: {without_never} never had one, {without_gone} had one let go; due slots: \
             {due_slots} ({due_uploaded} uploaded before, {due_other} of nothing the title fills), their textures: {alive_n} with a host \
             copy alive ({alive_mb} MB, no card memory needed); {never_n} that never had one ({never_mb} MB of title memory: {never_whole} \
             all mapped {never_whole_mb} MB, {never_part} in part {never_part_mb} MB mapped, {never_none} not mapped); {gone_n} whose host \
             copy was let go ({gone_mb} MB: {gone_whole} all mapped {gone_whole_mb} MB, {gone_part} in part {gone_part_mb} MB mapped, \
             {gone_none} not mapped); since the line before: {let_go} host copies let go {let_go_mb} MB, {again} made again {again_mb} MB, \
             {made} made in all; noting took {noted_us} us on the frame's thread, the walk {walk_ms} ms on its own; of the host \
             copies {by_level_n} are made level by level and hold {by_level_mb} MB of tiles (in the MB alive, not in the levels not mapped)"
        );
        card_census(video, unmapped_mb);
        WALKING.store(false, Relaxed);
    };
    if std::thread::Builder::new().name("card accounting".into()).spawn(walk).is_err() {
        WALKING.store(false, Relaxed);
    }
}

/// One line, in every build, of each consumer of the card's memory we
/// know of, in MB (with the card accounting line, `VICTORY_CARD_ACCOUNTING=1`):
/// host textures the title fills (committed, and the tiles of those made
/// level by level, with the tile heaps they are cut from), the other host
/// textures (render targets, depth, the host's own writes, twins), the
/// texture blocks and what is free in them, staging blocks on the card,
/// card copies of title buffers (and their "before" twins), windows on the
/// card (the CPU-mapped ones and the others, with how much of them is the
/// same title memory in more than one window), the BVH arenas, and what is
/// left of the card's use beside them all (descriptor heaps, swap chain,
/// indirect buffers and the rest). Pooled textures lie in the texture
/// blocks: their bytes are counted once, in the blocks.
#[cfg(windows)]
fn card_census(video: Option<[u64; 4]>, unmapped_mb: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let mb = |b: u64| b >> 20;
    let [budget, used, _, shared] = video.unwrap_or_default();
    let filled = KINDS[1].load(Relaxed);
    let all_textures = HOST_TEXTURES[1].load(Relaxed);
    let others = all_textures.saturating_sub(filled);
    let tiles_given = crate::tiles::given_total();
    let tile_heaps = crate::tiles::STATS[3].load(Relaxed);
    let [blocks, held, staging_all, staging_card] = crate::pool::card_census();
    let shadow = crate::shadow::card_census();
    let [buffers, befores, window_card, window_mapped, bvh, windows, window_bytes, window_cover] = shadow;
    // Textures outside the blocks, the blocks whole, the tile heaps, the
    // staging on the card, the copies and windows on the card.
    let known = all_textures.saturating_sub(held) + blocks + tile_heaps + staging_card + buffers + befores + window_card + window_mapped;
    tracing::info!(
        "card census (MB): the card {} in use of {} (90 % line {}), the PC's memory shared with it {}; host textures the title fills {} \
         (of which {} levels not mapped) + tiles {} in heaps of {}; other host textures (targets, depth, twins, host writes) {}; \
         texture blocks {} ({} held by textures, {} free); staging blocks {} ({} on the card); card copies of title buffers {} \
         + their before twins {}; windows on the card: CPU-mapped {}, others {} ({} windows {} MB over {} MB of title memory, \
         {} MB copied more than once); BVH arenas {}; kept for targets {}, for buffers {}; known {}, the rest of the card's use {}",
        mb(used),
        mb(budget),
        mb(budget / 100 * room_percent()),
        mb(shared),
        mb(filled),
        unmapped_mb,
        mb(tiles_given),
        mb(tile_heaps),
        mb(others),
        mb(blocks),
        mb(held),
        mb(blocks.saturating_sub(held)),
        mb(staging_all),
        mb(staging_card),
        mb(buffers),
        mb(befores),
        mb(window_mapped),
        mb(window_card),
        windows,
        mb(window_bytes),
        mb(window_cover),
        mb(window_bytes.saturating_sub(window_cover)),
        mb(bvh),
        mb(targets_room_kept()),
        mb(crate::shadow::card_room_kept()),
        mb(known),
        mb(used) as i64 - mb(known) as i64,
    );
    // The same for the PC's memory: the process, the title's memory, and
    // what we make in the memory the card shares. "Made" is since the
    // start, whatever was let go since; the rest is alive now.
    let [working, private, available, ..] = crate::host::ram_sample().map_or([0; 6], |s| [s.0, s.1, s.2, s.3, s.4, s.5]);
    let ram = |i: usize| crate::host::RAM_CENSUS[i].load(Relaxed);
    let made = |i: usize| crate::host::MADE[i].load(Relaxed);
    let alive = |i: usize| crate::host::ALIVE[i].load(Relaxed);
    let [plain, copies] = crate::shadow::ram_census();
    let copies_card = buffers + window_card + window_mapped;
    #[cfg(windows)]
    {
        let (total, by) = crate::alive::census();
        tracing::info!("shared census: upload, shared and read-back buffers alive {} MB, by who asked: {by}", mb(total));
        // The buffers in the card's own memory, whatever they are for (the
        // copies, twins, windows and staging blocks above are among them).
        let (total, by) = crate::alive::census_card();
        let [whole_n, whole] = crate::alive::card_whole();
        tracing::info!(
            "card buffers census: {whole_n} buffers alive in the card's own memory {} MB ({} MB as whole 64 KiB pieces, what a committed buffer takes at least), by who asked: {by}",
            mb(total),
            mb(whole)
        );
    }
    tracing::info!(
        "ram census (MB): the process's working set {}, private (committed) {}, the PC's memory free {}; plain CPU sides of card \
         copies {}; title memory: physical pages committed {} (made), let go {} (made), virtual commits asked {} (made, pages \
         committed twice count twice), virtual frees of committed memory {} (made); the PC's memory shared with the card {}: \
         upload buffers {} of {} MB (made), of them alive: staging blocks not on the card {}, lists' scratch chunks {} ({} kept \
         spare), lists' other uploads {}; shared buffers {} of {} MB (made), host copies of title buffers alive {} of which {} \
         have a card side (the rest, about {}, are shared buffers); read-back buffers {} of {} MB (made), {} kept spare; \
         host textures with memory of their own {} of {} MB (made, on the card while it has room)",
        mb(working),
        mb(private),
        mb(available),
        mb(plain),
        mb(ram(0)),
        mb(ram(2)),
        mb(ram(1)),
        mb(ram(3)),
        mb(shared),
        made(0),
        mb(made(1)),
        mb(staging_all.saturating_sub(staging_card)),
        mb(alive(2)),
        mb(alive(4)),
        mb(alive(7)),
        made(2),
        mb(made(3)),
        mb(copies),
        mb(copies_card),
        mb(copies.saturating_sub(copies_card)),
        ram(4),
        mb(ram(5)),
        mb(crate::texback::spare_bytes()),
        ram(6),
        mb(ram(7)),
    );
    // Host lists and their preludes (the driver's memory for each allocator
    // and list is counted nowhere above), and the texture sweep's looks.
    let [looks, us, longest] = SWEPT_US.each_ref().map(|a| a.load(Relaxed));
    tracing::info!(
        "lists census: host lists alive {} ({} idle, {} never reset), made {}; preludes alive {} (VICTORY_PRELUDE_POOL), made {};          texture sweep looks {}, {:.2} ms each, the longest {:.1} ms; slots held back grey for want of room (VICTORY_HELD_GREY) {}; allocators taken anew (VICTORY_ALLOCATOR_TRIM) {} of lists, {} of preludes, idle lists let go {}, spare scratch trimmed {} MB; stale textures let go (VICTORY_STALE_TEXTURES) {} ({} MB)",
        alive(0),
        crate::list::idle_lists(),
        crate::host::LISTS[3].load(Relaxed),
        crate::host::LISTS[0].load(Relaxed),
        crate::host::PRELUDES_ALIVE.load(Relaxed),
        crate::host::LISTS[1].load(Relaxed),
        looks,
        us as f64 / 1e3 / looks.max(1) as f64,
        longest as f64 / 1e3,
        crate::descriptor::host::HELD_GREY.load(Relaxed),
        crate::host::ALLOCATOR_TRIMS[0].load(Relaxed),
        crate::host::ALLOCATOR_TRIMS[1].load(Relaxed),
        crate::list::TRIMMED_LISTS.load(Relaxed),
        mb(crate::host::SPARE_TRIMMED.load(Relaxed)),
        STALE_GONE[0].load(Relaxed),
        mb(STALE_GONE[1].load(Relaxed)),
    );
}

// From trustno1-coder/VIctory-NVIDIA 409d3a7c24 (tikD1337).
/// `VICTORY_TEXTURE_SOFT_MB`: past this many bytes of host copies of
/// textures the title fills, the sweep lets go of those idle
/// [`SOFT_IDLE_MS`] and more down to it ([`soft_keep`]). Unset: none.
/// Unlike `VICTORY_TEXTURE_BUDGET_MB` it never refuses a new copy (at 5,000
/// that limit turned their cafe black while copies idle for seconds stayed).
/// trustno1's 2026-11-30 bench set runs it at 3000.
pub(crate) fn soft_budget() -> Option<u64> {
    static SOFT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *SOFT.get_or_init(|| {
        let mb = std::env::var("VICTORY_TEXTURE_SOFT_MB").ok()?.trim().parse::<u64>().ok()?;
        (mb > 0).then_some(mb << 20)
    })
}

/// Idle time of a copy that may go past the soft budget.
const SOFT_IDLE_MS: u64 = 5_000;

/// Sweeps that went past the soft budget ([`soft_budget`]), since the start.
pub(crate) static SOFT_SWEEPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The sweep's idle time and bytes at most (`kept`) with `filled` bytes of
/// copies against a soft budget of `soft`: under it as they are; over it,
/// the copies idle [`SOFT_IDLE_MS`] go down to it at least, and what the
/// card's own rule lets go as well.
fn soft_keep(filled: u64, soft: u64, kept: (u64, u64)) -> (u64, u64) {
    let (idle_ms, most) = kept;
    if filled <= soft {
        return kept;
    }
    let over = filled - soft;
    if idle_ms > SOFT_IDLE_MS { (SOFT_IDLE_MS, over) } else { (idle_ms, most.max(over)) }
}

#[cfg(test)]
mod soft_budget_tests {
    use super::{SOFT_IDLE_MS, soft_keep};

    /// Under the soft budget the sweep is the card's; over it, copies idle
    /// five seconds go down to it, and never fewer than the card's rule lets go.
    #[test]
    fn past_the_soft_budget_idle_copies_go_down_to_it() {
        let gb = 1u64 << 30;
        assert_eq!(soft_keep(6 * gb, 7 * gb, (600_000, u64::MAX)), (600_000, u64::MAX));
        assert_eq!(soft_keep(9 * gb, 7 * gb, (600_000, u64::MAX)), (SOFT_IDLE_MS, 2 * gb));
        assert_eq!(soft_keep(9 * gb, 7 * gb, (1_500, 3 * gb)), (1_500, 3 * gb));
        assert_eq!(soft_keep(9 * gb, 7 * gb, (5_000, gb)), (5_000, 2 * gb));
    }
}

/// Lets go of the host copies of textures the title fills that nothing
/// names any more: placed textures were never released (one host texture
/// per address and description ever viewed: 18,639 of them, 2.5 GB, after
/// nine minutes of run 24), nor those of texture objects before the title
/// released them. A host copy goes when
/// - the title fills the texture ([`fills`]) and the host never copied
///   into it: its contents are in title memory;
/// - only the resource holds it: no list not yet reset names it (a list
///   holds the copies of the textures it uses, `HostList::transition`);
/// - only the host copy holds the host texture: no descriptor slot views
///   it (a slot keeps what it views, `HostHeap::kept`), so no shader can
///   read it through a slot made earlier, by a table or by an index;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// The next use makes the host copy anew and uploads the title's memory
/// again (its staging state goes with it). The title resource stays: its
/// address is what views and lists name.
/// shortcut: [`host_resource`] hands out the host texture without holding
/// it; a thread that asked for it and has not yet recorded its use (which
/// makes the list or the slot hold it) is protected by that idle time alone.
/// Every caller uses it at once, within the title's call.
/// Called before a submission starts, by the thread that submits.
/// `VICTORY_TEXTURE_SWEEP=0` lets nothing go.
#[cfg(windows)]
pub(crate) fn let_go_idle() {
    use std::sync::atomic::Ordering::Relaxed;
    const IDLE_FRAMES: u64 = 4;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_SWEEP").is_none_or(|v| v != "0")) {
        return;
    }
    // Copies replaced by ones with more levels, as any let go.
    {
        let mut replaced = REPLACED.lock().unwrap_or_else(|e| e.into_inner());
        let (gone, keep): (Vec<_>, Vec<_>) =
            replaced.drain(..).partition(|(at, _)| crate::host::long_ago(*at, 1000, IDLE_FRAMES));
        *replaced = keep;
        drop(replaced);
        for (_, made) in gone {
            crate::host::retire(made);
        }
    }
    let memory = crate::host::host().and_then(|h| h.video_memory());
    static KEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let keep = *KEEP
        .get_or_init(|| !matches!(std::env::var("VICTORY_TEXTURE_KEEP").as_deref(), Ok("0") | Ok("1")));
    let mut policy = match memory {
        Some([budget, used, ..]) if keep => {
            let used = used.saturating_sub(crate::pool::texture_room() + crate::pool::staging_card_bytes())
                + crate::shadow::card_room_kept()
                + targets_room_kept();
            crate::host::vram_keep(budget, used)
        }
        _ => (crate::host::vram_idle_ms(memory), u64::MAX),
    };
    // Above `VICTORY_TEXTURE_BUDGET_MB` idle copies go too, not only new
    // ones refused. From ProjectLeonida/mandy 02d422a9f
    if let Some(limit) = texture_budget_bytes() {
        let filled = KINDS[1].load(Relaxed) + crate::tiles::given_total();
        policy = tighter_keep(policy, crate::host::vram_keep(limit, filled));
    }
    let (idle_ms, most) = policy;
    // Past the soft budget the copies idle for a while go down to it, as on
    // a full card; nothing is refused for it (From 409d3a7c24).
    let (idle_ms, most) = match soft_budget() {
        Some(soft) => {
            let filled = KINDS[1].load(Relaxed) + crate::tiles::given_total();
            let kept = soft_keep(filled, soft, (idle_ms, most));
            if kept != (idle_ms, most) {
                SOFT_SWEEPS.fetch_add(1, Relaxed);
            }
            kept
        }
        None => (idle_ms, most),
    };
    // Under the commit lines (`crate::commit`, From ReTerryDavis/ReVIctory
    // 3a4aeb18e): every copy idle for 30 s goes (low line) or 3 s (floor),
    // whatever room the card has.
    let (idle_ms, most) = if crate::commit::low() { (crate::commit::card_idle_ms(idle_ms), u64::MAX) } else { (idle_ms, most) };
    // For the trail (`crate::host::trail`): how many went, their bytes,
    // and the first one.
    let (mut went, mut bytes, mut first) = (0u64, 0u64, None);
    let all = textures();
    // With a limit, the longest idle first.
    let mut by_age: Vec<(u64, usize)> = Vec::new();
    // `VICTORY_SWEEP_STAGGER=1`: that look over laps ([`gather_lap`]); what
    // it found is looked up in the table again below.
    let lapped = most != u64::MAX && crate::host::sweep_lap_on();
    if !lapped {
        end_lap();
    }
    if lapped {
        let began = std::time::Instant::now();
        let Some(found) = gather_lap(&all, idle_ms) else {
            SWEPT_US[0].fetch_add(1, Relaxed);
            SWEPT_US[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
            SWEPT_US[2].fetch_max(began.elapsed().as_micros() as u64, Relaxed);
            return;
        };
        by_age = found;
        by_age.sort_unstable();
    } else if most != u64::MAX {
        for &at in all.iter() {
            // SAFETY: as below.
            let r = unsafe { &*(at as *const Resource) };
            let used = r.host.used.load(Relaxed);
            if used != 0 && fills(&r.desc) && crate::host::long_ago(used, idle_ms, IDLE_FRAMES) {
                by_age.push((used & 0xffff_ffff, at));
            }
        }
        by_age.sort_unstable();
    }
    // Without one, while textures are kept for minutes, a part of them at
    // each look, the next one at the next: a play has over 100,000
    // (`VICTORY_TEXTURE_SWEEP=whole`: all each time, as before).
    const PART: usize = 8192;
    static FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let whole = *WHOLE.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_SWEEP").is_some_and(|v| v == "whole"));
    let part = if most != u64::MAX {
        0
    } else if whole || idle_ms < 60_000 {
        usize::MAX
    } else {
        PART
    };
    let from = if part == PART { FROM.load(Relaxed) } else { 0 };
    let mut looked = 0;
    let stale_on = stale_textures();
    let mut stale_checks = 0usize;
    let began = std::time::Instant::now();
    for at in all.range(from..).take(part).copied().chain(by_age.iter().map(|&(_, at)| at)) {
        if bytes >= most {
            break;
        }
        looked += 1;
        if part == PART {
            FROM.store(if looked == PART { at + 1 } else { 0 }, Relaxed);
        }
        // Found by an earlier look of a lap: it may have gone since.
        if lapped && !all.contains(&at) {
            continue;
        }
        // SAFETY: a texture leaves the table before it is freed, under the
        // lock held here (`Drop for Resource`).
        let r = unsafe { &*(at as *const Resource) };
        // (Without its lock first: most were used lately or have none.)
        let used = r.host.used.load(Relaxed);
        if used == 0 || !fills(&r.desc) || crate::texture::host_wrote(at) {
            continue;
        }
        // `VICTORY_STALE_TEXTURES=1`: a placed texture whose title memory is
        // gone (its first page, where the smallest levels lie, is not
        // committed any more) is not drawn again as it is: its copy goes
        // after `STALE_MS`, not the minutes an idle one is kept while the
        // card has room. From eikkapine/victory-amd a60ac13880
        let stale = stale_on
            && idle_ms > STALE_MS
            && stale_checks < STALE_CHECKS
            && r.host.placed.load(Relaxed)
            && crate::host::long_ago(used, STALE_MS, IDLE_FRAMES)
            && !crate::host::long_ago(used, idle_ms, IDLE_FRAMES)
            && {
                stale_checks += 1;
                !crate::texture::committed(r.data().cast_const(), 1)
            };
        let idle_here = if stale { STALE_MS } else { idle_ms };
        if !crate::host::long_ago(used, idle_here, IDLE_FRAMES) {
            continue;
        }
        let gone = {
            let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
            let idle = made.as_ref().is_some_and(|(host, _)| {
                crate::host::long_ago(r.host.used.load(Relaxed), idle_here, IDLE_FRAMES)
                    && std::sync::Arc::strong_count(host) == 1
                    && crate::host::references(&host.texture) == 1
            });
            if idle {
                // Under the lock: the next use must not find the staging
                // state of the texture let go (it says "uploaded").
                crate::texture::unstage(at as This);
                r.host.wanted.store(u32::MAX, Relaxed);
                // Not used since: the looks pass it by (`used == 0`) until
                // a use makes its copy again (`hosted` stamps it under this
                // lock), [`sweep_skips_gone`].
                if sweep_skips_gone() {
                    r.host.used.store(0, Relaxed);
                }
                made.take()
            } else {
                None
            }
        };
        if let Some((host, _)) = gone {
            if stale {
                STALE_GONE[0].fetch_add(1, Relaxed);
                STALE_GONE[1].fetch_add(host.bytes, Relaxed);
            }
            r.host.gone.store(true, Relaxed);
            KINDS[2].fetch_add(1, Relaxed);
            KINDS[3].fetch_add(host.bytes, Relaxed);
            went += 1;
            bytes += host.bytes;
            if first.is_none() {
                first = Some(at);
            }
            crate::host::retire(host);
        }
    }
    SWEPT_US[0].fetch_add(1, Relaxed);
    SWEPT_US[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    SWEPT_US[2].fetch_max(began.elapsed().as_micros() as u64, Relaxed);
    if went > 0 {
        crate::host::trail(|| {
            format!(
                "sweep: {went} host copies of textures the title fills let go ({} KiB), each held by its title texture alone (no list, no slot); the first: title texture {:#x}",
                bytes >> 10,
                first.unwrap_or(0)
            )
        });
    }
}

/// A look of [`let_go_idle`] for the card's room spread over looks
/// (`VICTORY_SWEEP_STAGGER=1`, `crate::host`'s sweep steps): the next table
/// member to look at, and those found that may go (their last use, where).
/// From lobomfz/VIctory-xmem c1a9cefc06 (Oliwier Kulczycki, `gather_lap`):
/// with the card short, the look at every texture (~52,000-79,000) took the
/// submitting thread 20 ms at the median, 25-66 ms in busy scenes; over
/// laps of at most 4 ms, the looks that end a lap 6.8 ms.
#[cfg(windows)]
static LAP: std::sync::Mutex<Option<(usize, Vec<(u64, usize)>)>> = std::sync::Mutex::new(None);
#[cfg(windows)]
static LAP_OPEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Since the last line: looks of laps, laps done, members found by them.
#[cfg(windows)]
static LAP_STATS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether a lap is half done (the sweep's step comes back sooner).
#[cfg(windows)]
pub(crate) fn lap_open() -> bool {
    LAP_OPEN.load(std::sync::atomic::Ordering::Relaxed)
}

/// Looks of laps, laps done and members they found, since the last call.
#[cfg(windows)]
pub(crate) fn lap_stats() -> (u64, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (LAP_STATS[0].swap(0, Relaxed), LAP_STATS[1].swap(0, Relaxed), LAP_STATS[2].swap(0, Relaxed))
}

#[cfg(windows)]
fn end_lap() {
    if lap_open() {
        *LAP.lock().unwrap_or_else(|e| e.into_inner()) = None;
        LAP_OPEN.store(false, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Looks at the table's members from where the last look stopped, for at
/// most `LAP_US` of work, and keeps those [`let_go_idle`]'s look for room
/// keeps (used, filled by the title, idle `idle_ms` and `IDLE_FRAMES`
/// frames). All found once every member was looked at; `None` while the
/// lap goes on. Called with the table locked (`all`). What an earlier look
/// found may have been freed since: the caller looks it up in the table
/// again, and then everything a take needs is asked again under the lock,
/// as for any member.
#[cfg(windows)]
fn gather_lap(all: &std::collections::BTreeSet<usize>, idle_ms: u64) -> Option<Vec<(u64, usize)>> {
    use std::sync::atomic::Ordering::Relaxed;
    const IDLE_FRAMES: u64 = 4;
    const LAP_US: u128 = 4_000;
    let began = std::time::Instant::now();
    LAP_STATS[0].fetch_add(1, Relaxed);
    let mut lap = LAP.lock().unwrap_or_else(|e| e.into_inner());
    let (from, found) = lap.get_or_insert_with(|| (0, Vec::new()));
    let mut stopped = None;
    for (n, &at) in all.range(*from..).enumerate() {
        if n % 256 == 255 && began.elapsed().as_micros() >= LAP_US {
            stopped = Some(at);
            break;
        }
        // SAFETY: as in `let_go_idle`, under the table's lock.
        let r = unsafe { &*(at as *const Resource) };
        let used = r.host.used.load(Relaxed);
        if used != 0 && fills(&r.desc) && crate::host::long_ago(used, idle_ms, IDLE_FRAMES) {
            found.push((used & 0xffff_ffff, at));
        }
    }
    if let Some(at) = stopped {
        *from = at;
        LAP_OPEN.store(true, Relaxed);
        return None;
    }
    LAP_OPEN.store(false, Relaxed);
    let found = lap.take().map(|(_, found)| found).unwrap_or_default();
    LAP_STATS[1].fetch_add(1, Relaxed);
    LAP_STATS[2].fetch_add(found.len() as u64, Relaxed);
    Some(found)
}

/// `VICTORY_SWEEP_SKIP_GONE` (on by default; `0`: as before): a texture
/// whose host copy [`let_go_idle`] let go has its use stamp cleared, so the
/// sweep's looks pass it by until a use makes its copy again. Kept, it
/// stayed "idle" for ever: every look near the card's line put it in the
/// list sorted by age and took its lock, finding nothing to let go, so a
/// look cost more the longer a session ran. From readmet3xt-lab/foxhound
/// 3d52ac8a (0.2.0-pre.4, GPL-3.0-or-later, as this; its issue #12: 3 ms a
/// look after a minute, 14 ms after 30 on a 10 GB card). The looks run on
/// the submitting thread once a second.
#[cfg(windows)]
fn sweep_skips_gone() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SWEEP_SKIP_GONE").is_none_or(|v| v != "0"))
}

/// Since the start: looks of [`let_go_idle`], their microseconds, and the
/// longest one's.
#[cfg(windows)]
pub(crate) static SWEPT_US: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// `VICTORY_STALE_TEXTURES=1` (off by default): [`let_go_idle`] lets the
/// host copy of a placed texture whose title memory was decommitted go after
/// [`STALE_MS`] unused, not after the idle time of a texture still mapped
/// (minutes while the card has room). Each such copy is video memory and as
/// much commit (in the fork's run, ~600 MB at one save). At most
/// [`STALE_CHECKS`] `VirtualQuery`s per sweep. From eikkapine/victory-amd
/// a60ac13880
fn stale_textures() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_STALE_TEXTURES").is_some_and(|v| v == "1"))
}

/// How long a placed texture whose title memory is gone is kept unused
/// ([`stale_textures`]).
const STALE_MS: u64 = 5_000;
/// The most such textures whose memory is asked about per sweep (one
/// `VirtualQuery` each).
const STALE_CHECKS: usize = 1024;
/// Since the start: placed textures let go because their title memory went,
/// and their bytes ([`stale_textures`]; on the "lists census" line).
pub(crate) static STALE_GONE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// For the memory line: the host copies the sweep never lets go
/// ([`let_go_idle`] takes only copies of textures the title fills that the
/// host never copied into), by what would say they are dead weight. A
/// count and the bytes (twins included) of: the copies the host renders to
/// or writes; of them, those whose title memory is not mapped now (its
/// first page); those nothing has used for 30 seconds and 60 frames and
/// that no list and no slot holds; those that are both; the copies of
/// textures the title fills that the host copied into; and, of the first,
/// the placed ones. Render-target copies grew from 2,319 MB at the world's
/// first frame to 3,075 MB 150 s later in run 197 and never shrank, while
/// 26,517 copies of filled textures were let go to stay under the card's
/// line.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn targets_census() -> [u64; 12] {
    use std::sync::atomic::Ordering::Relaxed;
    let mut c = [0u64; 12];
    let all = textures();
    for &at in all.iter() {
        // SAFETY: as in `let_go_idle`.
        let r = unsafe { &*(at as *const Resource) };
        let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        let Some((host, twin)) = made.as_ref() else {
            continue;
        };
        let copied_into = host.filled && crate::texture::host_wrote(at);
        if host.filled && !copied_into {
            continue;
        }
        let bytes = host.bytes + twin.as_ref().map_or(0, |t| t.colour.bytes);
        let mut add = |i: usize| {
            c[i] += 1;
            c[i + 1] += bytes;
        };
        if copied_into {
            add(8);
            continue;
        }
        add(0);
        let placed = r.host.placed.load(Relaxed);
        // Its first page: what is there of a texture starts there.
        let unmapped = placed && !crate::texture::committed(r.data().cast_const(), 1);
        let idle = crate::host::long_ago(r.host.used.load(Relaxed), 30_000, 60)
            && std::sync::Arc::strong_count(host) == 1
            && crate::host::references(&host.texture) == 1;
        if unmapped {
            add(2);
        }
        if idle {
            add(4);
        }
        if unmapped && idle {
            add(6);
        }
        if placed {
            add(10);
        }
    }
    c
}

/// For the memory line: title textures with a host copy the host renders
/// to or writes and those copies' bytes (twins included); title textures
/// without a host copy and the bytes of title memory they are; host copies
/// of textures the title fills and their bytes; of all title textures,
/// the placed ones with a host copy; the bytes of the twins alone (the
/// layer's own: the console has no second texture for a depth texture
/// shaders write); and, of the host copies of placed textures the title
/// fills, the bytes of those whose title memory is not mapped any more and
/// of those a descriptor slot still shows (the card holds a texture the
/// title has given up for as long as a slot shows it). The last two are
/// estimates from every 16th such texture: asking Windows about the memory
/// of all 16,000 takes too long.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn census() -> [u64; 10] {
    const EVERY: u64 = 16;
    let mut count = [0u64; 10];
    let mut placed_filled = 0u64;
    let all = textures();
    for &at in all.iter() {
        // SAFETY: as in `let_go_idle`.
        let r = unsafe { &*(at as *const Resource) };
        let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        match made.as_ref() {
            Some((host, twin)) => {
                let kind = if host.filled { 4 } else { 0 };
                count[kind] += 1;
                count[kind + 1] += host.bytes + twin.as_ref().map_or(0, |t| t.colour.bytes);
                count[7] += twin.as_ref().map_or(0, |t| t.colour.bytes);
                let placed = r.host.placed.load(std::sync::atomic::Ordering::Relaxed);
                if placed {
                    count[6] += 1;
                }
                if placed && host.filled {
                    placed_filled += 1;
                    // Its first page: a texture's smallest mips lie there,
                    // and are mapped first and unmapped last.
                    if placed_filled.is_multiple_of(EVERY) && !crate::texture::committed(r.data().cast_const(), 1) {
                        count[8] += host.bytes * EVERY;
                        if crate::host::references(&host.texture) > 1 {
                            count[9] += host.bytes * EVERY;
                        }
                    }
                }
            }
            None => {
                count[2] += 1;
                count[3] += footprint(&r.desc).map_or(0, |f| f.size);
            }
        }
    }
    count
}

/// Host textures alive (the title's and the twins) and the bytes the host
/// gives them, for the memory line.
#[cfg(windows)]
pub(crate) static HOST_TEXTURES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The bytes the host allocates for `texture`.
#[cfg(windows)]
fn host_bytes(texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource) -> u64 {
    let Some(host) = crate::host::host() else {
        return 0;
    };
    // SAFETY: plain queries on a live resource and device.
    unsafe {
        let desc = texture.GetDesc();
        host.device.GetResourceAllocationInfo(0, &[desc]).SizeInBytes
    }
}

#[cfg(windows)]
impl HostTexture {
    pub(crate) fn flags(&self) -> u32 {
        self.flags
    }

    fn new(texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource, state: u32) -> HostTexture {
        use std::sync::atomic::Ordering::Relaxed;
        let bytes = host_bytes(&texture);
        // SAFETY: a live texture.
        let flags = unsafe { texture.GetDesc() }.Flags.0 as u32;
        HOST_TEXTURES[0].fetch_add(1, Relaxed);
        HOST_TEXTURES[1].fetch_add(bytes, Relaxed);
        HostTexture {
            texture,
            state: std::sync::atomic::AtomicU32::new(state),
            bytes,
            filled: false,
            tiled: None,
            base: 0,
            serial: SERIAL.fetch_add(1, Relaxed) + 1,
            grown: Default::default(),
            holds: Default::default(),
            ahead: crate::texture::ahead::fresh(),
            prefill: Default::default(),
            prefilled: Default::default(),
            flags,
        }
    }

    /// A texture made without memory of its own (`crate::tiles`): counted
    /// as a host texture of no bytes.
    fn new_tiled(
        texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
        state: u32,
        tiled: crate::tiles::Tiled,
    ) -> HostTexture {
        HOST_TEXTURES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: a live texture.
        let flags = unsafe { texture.GetDesc() }.Flags.0 as u32;
        HostTexture {
            texture,
            state: std::sync::atomic::AtomicU32::new(state),
            bytes: 0,
            filled: false,
            tiled: Some(tiled),
            base: 0,
            serial: SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1,
            grown: Default::default(),
            holds: Default::default(),
            ahead: crate::texture::ahead::fresh(),
            prefill: Default::default(),
            prefilled: Default::default(),
            flags,
        }
    }
}

#[cfg(windows)]
impl Drop for HostTexture {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        HOST_TEXTURES[0].fetch_sub(1, Relaxed);
        HOST_TEXTURES[1].fetch_sub(self.bytes, Relaxed);
        if self.filled {
            KINDS[0].fetch_sub(1, Relaxed);
            KINDS[1].fetch_sub(self.bytes, Relaxed);
        }
    }
}

/// How many textures placed in title memory have a resource of ours
/// (never released), for the memory line.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn placed_textures() -> u64 {
    PLACED_TEXTURES.read().unwrap_or_else(|e| e.into_inner()).len() as u64
}

/// Moves the host texture to `wanted` (a host texture state); the host
/// resource and the state it leaves, if that is a change.
#[cfg(windows)]
pub(crate) fn host_transition(this: This, wanted: u32) -> Option<(*mut c_void, u32)> {
    use windows::core::Interface;
    let (host, _) = hosted(this, true)?;
    let before = host
        .state
        .swap(wanted, std::sync::atomic::Ordering::Relaxed);
    (before != wanted).then(|| (host.texture.as_raw(), before))
}

/// The host GPU's copy of a title resource, if it has one: made now if
/// this is the texture's first use ([`Hosted`]). Asking is a use; what must
/// not count as one asks `host_made`.
#[cfg(windows)]
pub(crate) fn host_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (host, _) = hosted(this, true)?;
    // SAFETY: the resource holds the host copy until the title releases it
    // (lists and slots that name the texture hold it past that), or until
    // `let_go_idle` takes it: only from a texture the title fills, that no
    // list and no slot holds and that nothing asked for in seconds (the
    // asking just made is noted under the same lock).
    Some(unsafe { &*std::ptr::from_ref(&host.texture) })
}

/// Whether `this` is a valid title resource created by this runtime.
#[cfg(windows)]
pub(crate) fn is_resource(this: This) -> bool {
    let mut table = [0; size_of::<usize>()];
    crate::host::read_into(this.cast(), &mut table)
        && usize::from_ne_bytes(table) == RESOURCE_FUNCTIONS.0.as_ptr() as usize
}

/// A title texture's host copy, shared, for a list to hold.
#[cfg(windows)]
pub(crate) fn host_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, true).map(|made| made.0)
}

/// A title texture's host copy if it is made; not made here.
#[cfg(windows)]
pub(crate) fn made_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, false).map(|made| made.0)
}

/// Why [`host_texture`] made no host texture.
/// From ProjectLeonida/mandy bcf8afc59
#[cfg(windows)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NoTexture {
    /// The host will not make this description: not asked again.
    Refused,
    /// The card had no room then (`E_OUTOFMEMORY`), or there was no host
    /// yet: asked again on a later use.
    ForNow,
}

/// How long a texture the card had no room for waits before it is asked
/// for again ([`Hosted::no_room`]): each ask is a `CreateCommittedResource`.
#[cfg(windows)]
const NO_ROOM_AGAIN_MS: u64 = 1000;

/// Host textures not made for lack of room, and made on a later use after
/// that (for the memory line).
#[cfg(windows)]
pub(crate) static NOT_MADE_FOR_NOW: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(windows)]
pub(crate) static MADE_AFTER_NO_ROOM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// What a failed host texture creation means for the texture: only a card
/// out of memory is worth asking again.
#[cfg(windows)]
fn no_texture(code: windows::core::HRESULT) -> NoTexture {
    if code == windows::Win32::Foundation::E_OUTOFMEMORY { NoTexture::ForNow } else { NoTexture::Refused }
}

/// A host texture like the title's: same description, in GPU memory,
/// without the console's layout and flags.
#[cfg(windows)]
fn host_texture(
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
) -> Result<windows::Win32::Graphics::Direct3D12::ID3D12Resource, NoTexture> {
    host_texture_as(desc, state, clear, false)
}

/// [`host_texture`]; `reserved`: without memory of its own, to be given
/// tiles level by level (`crate::tiles`).
#[cfg(windows)]
fn host_texture_as(
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
    reserved: bool,
) -> Result<windows::Win32::Graphics::Direct3D12::ID3D12Resource, NoTexture> {
    use windows::Win32::Graphics::Direct3D12::*;
    const PC_FLAGS: u32 = 0xf; // render target, depth, UAV, no shader access
    if desc.dimension == BUFFER {
        return Err(NoTexture::Refused);
    }
    let host = crate::host::host().ok_or(NoTexture::ForNow)?;
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags &= PC_FLAGS;
    // PC refuses depth targets that are also unordered-access (the console
    // allows both; the title's shadow maps ask for it).
    // The host copy loses the unordered access: shaders write a colour
    // twin instead ([`Twin`]).
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    if d.flags & DEPTH != 0 {
        if d.flags & UNORDERED != 0 {
            DEPTH_UNORDERED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        d.flags &= !UNORDERED;
    }
    d.format = pc_format(d.format);
    const TARGET: u32 = 1;
    if d.flags & (TARGET | UNORDERED) != 0 {
        d.format = target_format(d.format);
    }
    const DENY_SHADER_RESOURCE: u32 = 8;
    if d.flags & DENY_SHADER_RESOURCE == 0
        && let Some(&(_, typeless)) = DEPTH_FORMATS.iter().find(|&&(f, _)| f == d.format)
    {
        d.format = typeless;
    }
    // (`VICTORY_SRGB_TYPELESS`: a texture only shaders read, typeless when
    // its family has an sRGB member, so its views keep their conversion.)
    if d.flags & (TARGET | DEPTH | UNORDERED | DENY_SHADER_RESOURCE) == 0 && srgb_typeless_on() {
        d.format = srgb_typeless(d.format);
    }
    // The host has no sRGB unordered access: such textures are typeless,
    // their unordered access views plain UNORM.
    if d.flags & UNORDERED != 0 && SRGB.iter().any(|&(srgb, _)| srgb == d.format) {
        d.format = family(d.format);
    }
    // The clear value names the format too: format, then color or depth
    // and stencil (5 words).
    let clear_value = (!clear.is_null()).then(|| {
        // SAFETY: the title passes a whole clear value.
        let mut value = unsafe { clear.cast::<[u32; 5]>().read_unaligned() };
        value[0] = pc_format(value[0]);
        if d.flags & (TARGET | UNORDERED) != 0 {
            value[0] = target_format(value[0]);
        }
        value
    });
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    // A texture the title fills, whose every subresource is uploaded before
    // anything reads it: cut from a block (what the piece held before shows
    // in no texel). Not a reserved one (levels on demand, `crate::tiles`):
    // that one has no memory of its own, and one cut from a block made
    // `Tiled::make` refuse every texture asked for so.
    if !reserved
        && fills(desc)
        && d.sample_count <= 1
        && clear_value.is_none()
        && texture_layout(desc).is_some_and(|t| !t.planes[0].layout.desc.swizzle.xor())
        // SAFETY: the description has the host layout, as below.
        && let Some(t) = unsafe {
            crate::pool::texture(
                &host.device,
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32),
            )
        }
    {
        crate::host::name(&t, || {
            format!("texture {}x{} f{} flags {:#x} (in a block)", d.width, d.height, d.format, d.flags)
        });
        return Ok(t);
    }
    // Not one that may only take a gap of a block there is
    // (`crate::pool::in_gaps`; from edsuuu/VI-BR-PORT c174c244b).
    if crate::pool::outside_gaps() {
        return Err(NoTexture::ForNow);
    }
    let mut texture: Option<ID3D12Resource> = None;
    let made = if reserved {
        // The card's own layout of 64 KiB tiles, which a reserved texture
        // must have.
        d.layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE.0 as u32;
        // SAFETY: as below; a texture the title fills has no clear value.
        unsafe {
            host.device.CreateReservedResource(
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(
                    crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32,
                ),
                None,
                &mut texture,
            )
        }
    } else {
        // SAFETY: the description has the host layout (checked size, same
        // fields); the out pointer is ours.
        unsafe {
            host.device.CreateCommittedResource(
                &heap,
                crate::host::not_resident(),
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(
                    crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32,
                ),
                // The same layout: format, then color or depth and stencil.
                clear_value.as_ref().map(|v| std::ptr::from_ref(v).cast()),
                &mut texture,
            )
        }
    };
    // Out of room may come back each second for many textures: its first
    // and then every power-of-two-th line only. From ProjectLeonida/mandy bcf8afc59
    static NO_ROOM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let said = |why: NoTexture| {
        let n = (why == NoTexture::ForNow).then(|| NO_ROOM.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1);
        n.is_none_or(u64::is_power_of_two).then_some(n)
    };
    if let Err(e) = &made {
        crate::residency::allocation_error(e);
        let why = no_texture(e.code());
        if let Some(times) = said(why) {
            tracing::warn!(error = %e, desc = ?d, reserved, ?why, ?times, "no host texture");
        }
        return Err(why);
    }
    if !reserved
        && let Some(t) = &texture
        && let Err(e) = crate::host::resident(&host.device, t, crate::host::NewMemory::HostTexture).and_then(|()| crate::host::mapped(&host.device))
    {
        let why = no_texture(e.code());
        if let Some(times) = said(why) {
            tracing::warn!(error = %e, desc = ?d, ?why, ?times, "a host texture is not resident");
        }
        return Err(why);
    }
    let t = texture.ok_or(NoTexture::Refused)?;
    if !reserved {
        crate::host::RAM_CENSUS[6].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        crate::host::RAM_CENSUS[7].fetch_add(host_bytes(&t), std::sync::atomic::Ordering::Relaxed);
    }
    crate::host::name(&t, || {
        format!("texture {}x{} f{} flags {:#x}", d.width, d.height, d.format, d.flags)
    });
    Ok(t)
}

/// The host copy of title texture `this` if it is made and was made
/// without memory of its own (`crate::tiles`); it is not made here.
#[cfg(windows)]
pub(crate) fn host_tiled(this: This) -> Option<OnDemand> {
    if this.is_null() || !crate::tiles::wanted() {
        return None;
    }
    hosted(this, false).map(|(host, _)| host).filter(|host| host.tiled.is_some()).map(OnDemand)
}

/// The first level a view of title texture `this` may show, if its host
/// copy is made level by level and some level is held and has memory
/// (`crate::tiles::Tiled::first_shown`).
#[cfg(windows)]
pub(crate) fn first_shown(this: This) -> Option<u32> {
    host_tiled(this)?.tiled()?.first_shown()
}

/// A host copy made without memory of its own (`crate::tiles`), as a
/// submission-time step of a list holds it.
#[cfg(windows)]
#[derive(Clone)]
pub(crate) struct OnDemand(std::sync::Arc<HostTexture>);

// SAFETY: the host texture is named only in queue calls, which any thread
// may make; what it has been given is behind a lock of its own.
#[cfg(windows)]
unsafe impl Send for OnDemand {}
// SAFETY: as above.
#[cfg(windows)]
unsafe impl Sync for OnDemand {}

#[cfg(windows)]
impl OnDemand {
    pub(crate) fn tiled(&self) -> Option<&crate::tiles::Tiled> {
        self.0.tiled.as_ref()
    }

    /// [`crate::tiles::Tiled::uploaded`]; `memory`: where the texture's
    /// title memory starts (its slots are made again if the first level
    /// they may show changed).
    /// Held levels get tiles only while the card has room ([`room`]).
    /// Returns whether a level is still without its tiles: the caller
    /// records the upload again later.
    pub(crate) fn uploaded(&self, held: u32, memory: u64) -> bool {
        let Some(tiled) = &self.0.tiled else {
            return false;
        };
        let (changed, waiting) = tiled.uploaded(&self.0.texture, held, room(crate::host::host().and_then(|h| h.video_memory())));
        if changed {
            crate::descriptor::host::levels_changed(memory);
        }
        if waiting {
            crate::tiles::STATS[9].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        waiting
    }

    /// [`crate::tiles::Tiled::card_wrote`]; `memory` as above.
    pub(crate) fn card_wrote(&self, levels: u32, memory: u64) {
        if let Some(tiled) = &self.0.tiled
            && tiled.card_wrote(&self.0.texture, levels)
        {
            crate::descriptor::host::levels_changed(memory);
        }
    }
}

/// A texture's console memory and description; `None` for buffers.
pub(crate) fn texture_memory(this: This) -> Option<(*const u8, ResourceDesc)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension != BUFFER).then(|| (r.data().cast_const(), r.desc))
}

/// Whether `this` is a texture with memory of its own: made committed by
/// the title, not placed in a heap, not in memory the title maps itself,
/// and not a texture placed in title memory that views name without a
/// resource ([`PLACED_TEXTURES`]). Its host copy is in a heap of textures
/// alone or committed (`crate::pool`, `crate::tiles`): nothing a buffer's
/// memory may be. (`crate::draw::run_through_texture_barriers`.)
#[cfg(windows)]
pub(crate) fn own_memory_texture(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let r = resource(this);
    r.desc.dimension != BUFFER
        && matches!(r.backing, Backing::Committed(_))
        && !r.host.placed.load(std::sync::atomic::Ordering::Relaxed)
}

/// A buffer's host memory and size; `None` for textures.
pub(crate) fn buffer_bytes(this: This) -> Option<(*mut u8, u64)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension == BUFFER).then(|| (r.data(), r.desc.width))
}

impl Resource {
    fn data(&self) -> *mut u8 {
        match self.backing {
            Backing::Committed(ref memory) => memory.ptr.as_ptr(),
            // SAFETY: placement checked the range lies inside the heap.
            Backing::Placed { heap, offset } => unsafe {
                (*heap.cast::<Heap>())
                    .memory
                    .ptr
                    .as_ptr()
                    .add(offset as usize)
            },
            Backing::Address(at) => at,
        }
    }
}

fn resource<'a>(this: This) -> &'a Resource {
    // SAFETY: called from resource methods only.
    unsafe { &*this.cast::<Resource>() }
}

// The creation methods' own arguments, passed on.
#[allow(clippy::too_many_arguments)]
fn hand_out_resource(
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    #[cfg(not(windows))]
    let _ = (state, clear);
    let resource = Box::new(Resource {
        object: Object::new(&RESOURCE_FUNCTIONS),
        desc,
        heap,
        heap_flags,
        backing,
        #[cfg(windows)]
        host: Hosted {
            made: std::sync::Mutex::new(None),
            state,
            // SAFETY: the title passes a whole clear value (the format,
            // then color or depth and stencil: 5 words) or null.
            clear: (!clear.is_null()).then(|| unsafe { clear.cast::<[u32; 5]>().read_unaligned() }),
            used: std::sync::atomic::AtomicU64::new(0),
            refused: std::sync::atomic::AtomicBool::new(false),
            no_room: std::sync::atomic::AtomicU64::new(0),
            gone: std::sync::atomic::AtomicBool::new(false),
            placed: std::sync::atomic::AtomicBool::new(false),
            wanted: std::sync::atomic::AtomicU32::new(u32::MAX),
            grown: std::sync::atomic::AtomicBool::new(false),
            small: std::sync::atomic::AtomicU32::new(0),
        },
    });
    // The host copy waits for the texture's first use ([`Hosted`]).
    #[cfg(windows)]
    if desc.dimension != BUFFER {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        textures().insert(at);
        crate::texback::replaced(resource.data() as usize);
        // Over a texture the host copied into, with its description: that
        // one's texels (`crate::texture::made_over`; from xcl-dev/xcl
        // 0b985d7e0).
        {
            // SAFETY: 56 bytes in the description's layout.
            let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
            crate::texture::made_over(at, resource.data() as u64, &words);
        }
        if !fills(&desc) {
            crate::lockstat::write(crate::lockstat::L::TargetsAt, &TARGETS_AT)
                .insert(resource.data() as u64, at);
        }
        if !lazy() {
            let _ = hosted(at as This, true);
        }
    }
    #[cfg(windows)]
    if desc.dimension == BUFFER {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        // Committed in a default heap: memory the console's CPU cannot reach
        // (from voidopcode/vilocity 9dfacff1b).
        const DEFAULT_HEAP: u32 = 1;
        let title_cannot_write = matches!(resource.backing, Backing::Committed(_)) && resource.heap.kind == DEFAULT_HEAP;
        // A buffer at a piece's address (`VICTORY_PIECES`) is no title buffer: binds there are the
        // piece's.
        if !crate::pieces::holds(resource.data() as u64, desc.width) {
            crate::shadow::register(at, resource.data() as u64, desc.width, title_cannot_write);
        }
    }
    object::hand_out(RESOURCE, resource, iid, &RESOURCE_IIDS, out)
}

#[cfg(windows)]
impl Drop for Resource {
    fn drop(&mut self) {
        // Out of the table of textures first: the sweep looks at the ones
        // in it, under its lock.
        if self.desc.dimension != BUFFER {
            let address = std::ptr::from_ref::<Resource>(self) as usize;
            crate::texback::released(address);
            crate::texlate::gone(address);
            textures().remove(&address);
            if !fills(&self.desc) {
                let mut targets = crate::lockstat::write(crate::lockstat::L::TargetsAt, &TARGETS_AT);
                let at = self.data() as u64;
                if targets.get(&at) == Some(&(std::ptr::from_ref::<Resource>(self) as usize)) {
                    targets.remove(&at);
                }
            }
        }
        let made = self
            .host
            .made
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        #[cfg(feature = "diagnostics")]
        if made
            .as_ref()
            .is_some_and(|(h, _)| std::sync::Arc::strong_count(h) > 1)
        {
            // Before lists held their textures, this freed a texture that
            // lists not yet run still named (a GPU page fault).
            static OUTLIVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = OUTLIVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::info!(
                    n,
                    desc = ?self.desc,
                    "a title texture was released while a list not yet reset names its host copy"
                );
            }
        }
        // A running submission may still read the host copy (and a depth
        // texture's colour twin).
        if let Some((host, twin)) = made {
            // (`VICTORY_RELEASED_SLOTS`: the slots that still show them are
            // made null within seconds.)
            if crate::descriptor::host::released::on() {
                let twins = twin.iter().flat_map(|t| std::iter::once(&t.colour.texture).chain(t.plane.as_ref().map(|p| &p.texture)));
                crate::descriptor::host::released::released(&host.texture, twins);
            }
            crate::host::retire(host);
            if let Some(twin) = twin {
                crate::host::retire(twin);
            }
        }
        crate::texture::forget(std::ptr::from_ref::<Resource>(self) as usize);
        crate::descriptor::forget(std::ptr::from_ref::<Resource>(self) as usize);
        if self.desc.dimension == BUFFER {
            crate::shadow::unregister(
                std::ptr::from_ref::<Resource>(self) as usize,
                self.data() as u64,
            );
        }
    }
}

pub(crate) extern "system" fn create_committed(
    _: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes both descriptions (null is tolerated).
    let (Some(&heap), Some(&desc)) = (unsafe { (heap.as_ref(), desc.as_ref()) }) else {
        return E_INVALIDARG;
    };
    let Some(info) = footprint(&desc) else {
        tracing::warn!(?desc, "no size for this resource");
        return E_INVALIDARG;
    };
    tracing::debug!(
        dimension = desc.dimension,
        size = info.size,
        heap = heap.kind,
        "committed resource"
    );
    let memory = match Memory::for_resource(info, heap.kind) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    hand_out_resource(
        desc,
        heap,
        heap_flags,
        Backing::Committed(memory),
        state,
        clear,
        iid,
        out,
    )
}

/// Device method 0x3f8, inferred from the title's calls
/// (title+0x193e1b4: its back buffers, heap flag "allow display"): the
/// committed resource creation of the enhanced-barrier interfaces,
/// `(heap, heap flags, desc1, initial layout, clear value, protected
/// session, castable format count, castable formats, iid, out)`. The host
/// copy starts in the common state, as layouts are not tracked.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn create_committed3(
    this: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    _layout: u32,
    clear: *const c_void,
    _protected: This,
    _castable_count: u32,
    _castable: *const u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    const COMMON: u32 = 0;
    create_committed(this, heap, heap_flags, desc, COMMON, clear, iid, out)
}

/// Registered page pools (64 KiB pages the title maps into tiled
/// resources by page index): first address and page count; a handle is an
/// index plus one, a removed pool leaves `None`.
static PAGE_POOLS: std::sync::Mutex<Vec<Option<(u64, u32)>>> = std::sync::Mutex::new(Vec::new());

fn page_pools() -> std::sync::MutexGuard<'static, Vec<Option<(u64, u32)>>> {
    PAGE_POOLS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Device method 0x250: `(address, page count, handle out)`.
pub(crate) extern "system" fn register_page_pool(
    _: This,
    address: u64,
    pages: u32,
    out: *mut usize,
) -> HRESULT {
    if out.is_null() || pages == 0 || !address.is_multiple_of(KIB_64) {
        return E_INVALIDARG;
    }
    tracing::debug!(address = format_args!("{address:#x}"), pages, "page pool");
    let mut pools = page_pools();
    pools.push(Some((address, pages)));
    // SAFETY: checked non-null; the title passes room for a handle.
    unsafe { out.write(pools.len()) };
    S_OK
}

/// Device method 0x258.
pub(crate) extern "system" fn unregister_page_pool(_: This, handle: usize) -> HRESULT {
    match page_pools().get_mut(handle.wrapping_sub(1)) {
        Some(pool @ Some(_)) => {
            *pool = None;
            S_OK
        }
        _ => E_INVALIDARG,
    }
}

/// Device method 0x428, one of the `ID3D12Device9` to `ID3D12Device11`
/// additions. From the title's call: a resource at a virtual
/// address the title mapped itself, `(address, desc1, initial barrier
/// layout, clear value, iid, out)`, as `CreatePlacedResourceX` with
/// enhanced barriers. GPU addresses are CPU addresses, so the resource is
/// a view of that memory. `D3D12_RESOURCE_DESC1` starts like the plain
/// description; its sampler feedback region is not needed.
pub(crate) extern "system" fn create_at_address(
    _: This,
    address: u64,
    desc: *const ResourceDesc,
    layout: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if address == 0 {
        return E_INVALIDARG;
    }
    tracing::debug!(
        address = format_args!("{address:#x}"),
        dimension = desc.dimension,
        width = desc.width,
        layout,
        "resource at an address"
    );
    const COMMON: u32 = 0;
    const DEFAULT: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    hand_out_resource(
        desc,
        DEFAULT,
        0,
        Backing::Address(address as *mut u8),
        COMMON,
        clear,
        iid,
        out,
    )
}

/// Textures the title placed in its own memory and views without a
/// resource object (device 0x230, the title's streamed and
/// interface textures), by address and description: a resource at that
/// address, made the first time a draw reads one.
/// The resource is kept for the run (views and lists name its address);
/// its host texture is let go when nothing names it any more
/// ([`let_go_idle`]) and made again on the next use.
///
/// Read under the lock shared: every placed texture view a draw reads asks
/// it, on the threads that translate lists, and taken alone it was where
/// those threads woke each other most (r6700xt profile: 46% of their wakes,
/// -2.5 ms a frame with it shared).
// From kyokyotosh/VIctory-6700XT f3c48099d
#[cfg(windows)]
static PLACED_TEXTURES: std::sync::RwLock<std::collections::BTreeMap<(u64, [u32; 14]), usize>> =
    std::sync::RwLock::new(std::collections::BTreeMap::new());

/// Whether a placed texture found before ([`texture_at`]) is found again in
/// one of [`PLACED_SHARD_COUNT`] hash tables read under their own shared lock,
/// in front of [`PLACED_TEXTURES`] (one lock every list thread shares, and a
/// tree of some 16 levels for 69,000 textures). Upstream the lookups were 55 %
/// of the list threads' waits for contended locks under a mutex; the frame
/// did not move by turns (-0.09/+0.23 ms), and this tree's table is already
/// read under a shared lock. What a table holds is never taken out:
/// [`PLACED_TEXTURES`] keeps its resources for the run. Off unless
/// `VICTORY_PLACED_SHARDS=1`. From ProjectLeonida/mandy 3472e6e6a.
#[cfg(windows)]
fn placed_shards() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_PLACED_SHARDS"))
}

/// The tables in front of [`PLACED_TEXTURES`] ([`placed_shards`]).
#[cfg(windows)]
const PLACED_SHARD_COUNT: usize = 64;

#[cfg(windows)]
type PlacedFound = std::collections::HashMap<(u64, [u32; 14]), usize, std::hash::BuildHasherDefault<crate::host::AddressHash>>;

#[cfg(windows)]
static PLACED_FOUND: std::sync::LazyLock<Vec<std::sync::RwLock<PlacedFound>>> =
    std::sync::LazyLock::new(|| (0..PLACED_SHARD_COUNT).map(|_| Default::default()).collect());

/// The table of [`PLACED_FOUND`] for a placed texture: the address and the
/// width, height and format words, mixed; the top bits pick the table.
#[cfg(windows)]
fn placed_shard(address: u64, key: &[u32; 14]) -> &'static std::sync::RwLock<PlacedFound> {
    let mixed = (address ^ (u64::from(key[2]) << 40) ^ (u64::from(key[3]) << 20) ^ u64::from(key[8])).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    &PLACED_FOUND[(mixed >> 58) as usize % PLACED_SHARD_COUNT]
}

/// The placed textures asked for with filler words set, as asked
/// (address and description): for [`PLACED_TWINS`].
///
/// Diagnostics builds only, as the one line that reads the count: in the
/// others every [`texture_at`] with filler set took this lock under the
/// table's, and the set grew with every description the title passed
/// (after neverresetbr/ICONIC-GDK-NVIDIA).
#[cfg(all(windows, feature = "diagnostics"))]
static PLACED_RAW: std::sync::Mutex<std::collections::BTreeSet<(u64, [u32; 14])>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

/// Placed textures asked for a second time with other filler words in
/// their description: each was a second resource and host copy before the
/// filler was left out of the key ([`texture_at`]).
#[cfg(all(windows, feature = "diagnostics"))]
static PLACED_TWINS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// See [`PLACED_TWINS`].
// From edsuuu cab4c6b20
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn placed_filler_twins() -> u64 {
    PLACED_TWINS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Width, height and format of texture `this` (`None` for a buffer), for
/// `crate::texback`'s kinds.
#[cfg(windows)]
pub(crate) fn texture_kind(this: This) -> Option<(u64, u32, u32)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    const TEXTURE_2D: u32 = 3;
    (r.desc.dimension == TEXTURE_2D && r.desc.sample_count <= 1)
        .then_some((r.desc.width, r.desc.height, r.desc.format))
}

/// Texture `this`'s console layout (one plane), where it lies in title
/// memory and the bytes that layout takes, for `crate::texback`; `None` for
/// a buffer or a texture with planes.
#[cfg(windows)]
pub(crate) fn title_texture(this: This) -> Option<(victory_formats::texture::Layout, usize, usize)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let t = texture_layout(&r.desc)?;
    let [plane] = &t.planes[..] else {
        return None;
    };
    Some((plane.layout.clone(), r.data() as usize, t.size as usize))
}

/// The bytes of title memory a texture with the resource description
/// `desc` (as words) takes where the title placed it; `None` for a buffer
/// and for a description without a size.
#[cfg(windows)]
pub(crate) fn placed_bytes(desc: &[u32; 14]) -> Option<u64> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    footprint(&d).map(|f| f.size)
}

/// The resource [`texture_at`] made for a texture placed at `address` with
/// the description `desc`, if it has made one: never made here (for the
/// frame listing, which must not count as a use).
#[cfg(windows)]
pub(crate) fn texture_at_made(address: u64, desc: &[u32; 14]) -> Option<This> {
    let mut key = *desc;
    key[1] = 0;
    key[13] = 0;
    let map = PLACED_TEXTURES.read().unwrap_or_else(|e| e.into_inner());
    let found = map.get(&(address, key)).or_else(|| map.get(&(address, *desc)))?;
    Some(*found as This)
}

/// From which level on the title texture's host copy was filled, and from
/// which bytes (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn texture_held(resource: This) -> Option<(u32, crate::texture::Digest)> {
    made_copy(resource)?.holds.lock().unwrap_or_else(|e| e.into_inner()).map(|(first, hash, _)| (first, hash))
}

/// The resource for a texture placed at `address` with the resource
/// description `desc` (as words), made on first use. With
/// `VICTORY_PLACED_SEEN=1` (`crate::read_mostly::placed_seen`) a thread
/// takes what it was given before for the same place and description
/// without the tables: what [`PLACED_TEXTURES`] holds is kept for the run.
/// From Androtim/MiniVI 5bfc066cdd (`VICTORY_PLACED_SEEN`).
#[cfg(windows)]
pub(crate) fn texture_at(address: u64, desc: &[u32; 14]) -> Option<This> {
    if crate::read_mostly::placed_seen() { texture_at_seen(address, desc) } else { texture_at_table(address, desc) }
}

/// [`texture_at`] with `VICTORY_PLACED_SEEN`: this thread's table first
/// ([`PLACED_SEEN`]), by the key of [`PLACED_TEXTURES`].
#[cfg(windows)]
fn texture_at_seen(address: u64, desc: &[u32; 14]) -> Option<This> {
    let key = (address, placed_key(desc));
    // Diagnostics builds count the filler twins on the table's path: a
    // description with filler words goes there every time.
    #[cfg(feature = "diagnostics")]
    if key.1 != *desc {
        return texture_at_table(address, desc);
    }
    let hash = crate::read_mostly::hash_words(address, &key.1);
    if let Some(r) = PLACED_SEEN.with_borrow(|seen| seen.get(hash, &key)) {
        crate::read_mostly::tally(crate::read_mostly::PLACED_HITS);
        return Some(r as This);
    }
    crate::read_mostly::tally(crate::read_mostly::PLACED_MISSES);
    let r = texture_at_table(address, desc)?;
    PLACED_SEEN.with_borrow_mut(|seen| seen.put(hash, key, r as usize));
    Some(r)
}

#[cfg(windows)]
thread_local! {
    /// What [`texture_at`] gave this thread lately, by place and description
    /// as [`PLACED_TEXTURES`] keys them (`VICTORY_PLACED_SEEN`).
    static PLACED_SEEN: std::cell::RefCell<crate::read_mostly::Remembered<(u64, [u32; 14]), usize, 1024>> =
        const { std::cell::RefCell::new(crate::read_mostly::Remembered::new()) };
}

/// The description `desc` as [`PLACED_TEXTURES`] keys it.
///
/// Words 1 and 13 of the description are the filler of its layout (after
/// the dimension, and at the end): the title leaves there what its stack
/// held, and two views of one texture that differed only in them each got a
/// resource and a host copy of their own, on a card that fills at world
/// entry. They are not part of what a texture is.
/// `VICTORY_PLACED_FILLER=1`: kept in the key, as before.
#[cfg(windows)]
fn placed_key(desc: &[u32; 14]) -> [u32; 14] {
    static KEPT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let mut key = *desc;
    if !*KEPT.get_or_init(|| std::env::var_os("VICTORY_PLACED_FILLER").is_some_and(|v| v == "1")) {
        key[1] = 0;
        key[13] = 0;
    }
    key
}

/// [`texture_at`] by the table of placed textures ([`PLACED_TEXTURES`]).
#[cfg(windows)]
fn texture_at_table(address: u64, desc: &[u32; 14]) -> Option<This> {
    #[cfg(feature = "diagnostics")]
    let raw = *desc;
    let key = placed_key(desc);
    let desc = &key;
    // From kyokyotosh/VIctory-6700XT f3c48099d: found under the lock shared
    // (made, below, under it alone). Diagnostics builds take the second
    // path for a description with filler words, which they count.
    #[cfg(feature = "diagnostics")]
    let shared = raw == key;
    #[cfg(not(feature = "diagnostics"))]
    let shared = true;
    // From ProjectLeonida/mandy 3472e6e6a: found before, found again in one
    // of 64 tables under its own shared lock (`placed_shards`).
    let shards = placed_shards();
    if shared
        && shards
        && let Some(&r) = placed_shard(address, desc).read().unwrap_or_else(|e| e.into_inner()).get(&(address, *desc))
    {
        return Some(r as This);
    }
    if shared && let Some(&r) = PLACED_TEXTURES.read().unwrap_or_else(|e| e.into_inner()).get(&(address, *desc)) {
        if shards {
            placed_shard(address, desc).write().unwrap_or_else(|e| e.into_inner()).insert((address, *desc), r);
        }
        return Some(r as This);
    }
    // (Into the tables in front under the big table's lock: that lock is
    // never taken under theirs.)
    let found = |r: usize| {
        if shards {
            placed_shard(address, desc).write().unwrap_or_else(|e| e.into_inner()).insert((address, *desc), r);
        }
    };
    let mut map = PLACED_TEXTURES.write().unwrap_or_else(|e| e.into_inner());
    // How many resources the filler alone would have added (a count for
    // the log: `placed_filler_twins`; diagnostics builds only).
    #[cfg(feature = "diagnostics")]
    if raw != key {
        let mut seen = PLACED_RAW.lock().unwrap_or_else(|e| e.into_inner());
        if seen.insert((address, raw)) {
            let others = seen.range((address, [0; 14])..=(address, [u32::MAX; 14])).filter(|(_, r)| {
                let mut blank = *r;
                blank[1] = 0;
                blank[13] = 0;
                blank == key
            });
            if others.count() > 1 {
                PLACED_TWINS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }
    if let Some(&r) = map.get(&(address, *desc)) {
        found(r);
        return Some(r as This);
    }
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    let mut out = std::ptr::null();
    let made = create_at_address(
        std::ptr::null(),
        address,
        &d,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    if made != S_OK {
        return None;
    }
    map.insert((address, *desc), out as usize);
    crate::texture::placed_in_host_written(address, desc);
    resource(out)
        .host
        .placed
        .store(true, std::sync::atomic::Ordering::Relaxed);
    // (Once it is whole, as the big table's readers wait for it.)
    found(out as usize);
    Some(out)
}

pub(crate) extern "system" fn create_placed(
    _: This,
    heap: This,
    offset: u64,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if heap.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our heaps.
    let h = unsafe { &*heap.cast::<Heap>() };
    let fits = footprint(&desc).is_some_and(|info| {
        offset.is_multiple_of(info.alignment)
            && offset
                .checked_add(info.size)
                .is_some_and(|end| end <= h.desc.size)
    });
    if !fits {
        tracing::warn!(
            ?desc,
            offset,
            heap = h.desc.size,
            "placed resource does not fit"
        );
        return E_INVALIDARG;
    }
    object::add_ref(heap);
    let backing = Backing::Placed { heap, offset };
    hand_out_resource(
        desc,
        h.desc.properties,
        h.desc.flags,
        backing,
        state,
        clear,
        iid,
        out,
    )
}

extern "system" fn resource_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        RESOURCE,
        iid,
        object::is(iid, &RESOURCE_IIDS).then_some(this),
        out,
    )
}
pub(crate) extern "system" fn resource_release(this: This) -> u32 {
    object::release_boxed::<Resource>(this)
}
/// Memory is always mapped (subresources are not told apart yet); a null
/// `out` only asks for residency.
extern "system" fn map(this: This, _sub: u32, _read: *const c_void, out: *mut *mut u8) -> HRESULT {
    if !out.is_null() {
        let data = resource(this).data();
        // A buffer at a piece's address (`VICTORY_PIECES`): the CPU's bytes are its system copy.
        #[cfg(windows)]
        let data = crate::pieces::readable(data as u64, 1, crate::pieces::Reader::Map) as *mut u8;
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(data) };
    }
    S_OK
}
extern "system" fn unmap(_: This, _sub: u32, _written: *const c_void) {}
extern "system" fn resource_desc(this: This, out: *mut ResourceDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(resource(this).desc) };
    }
}
/// Device method `GetCustomHeapProperties`, returning its struct through a
/// hidden first argument: what a standard heap type is as a custom heap.
/// Memory is unified and cache-coherent (as the architecture query says),
/// so every type is in pool L0, default heaps are not CPU-visible and the
/// others are write-back.
pub(crate) extern "system" fn custom_heap_properties(
    out: *mut HeapProperties,
    _: This,
    nodes: u32,
    kind: u32,
) -> *mut HeapProperties {
    const CUSTOM: u32 = 4;
    const NOT_AVAILABLE: u32 = 1;
    const WRITE_BACK: u32 = 3;
    const L0: u32 = 1;
    let nodes = nodes.max(1);
    let cpu_pages = match kind {
        1 => NOT_AVAILABLE,
        2 | 3 => WRITE_BACK,
        _ => 0,
    };
    let properties = HeapProperties {
        kind: CUSTOM,
        cpu_pages,
        pool: if cpu_pages == 0 { 0 } else { L0 },
        creation_nodes: nodes,
        visible_nodes: nodes,
    };
    // SAFETY: the title passes room for the result (null is tolerated).
    if let Some(out) = unsafe { out.as_mut() } {
        *out = properties;
    }
    out
}

extern "system" fn gpu_address(this: This) -> u64 {
    let r = resource(this);
    let at = r.data() as u64;
    // The console's GPU addresses fit in 40 bits; its ray-tracing builder
    // refuses others (diagnostics: which memory breaks that).
    #[cfg(feature = "diagnostics")]
    if at >> 40 != 0 {
        static ONCE: [std::sync::Once; 2] = [std::sync::Once::new(), std::sync::Once::new()];
        let backing = match r.backing {
            Backing::Committed(ref m) => format!("committed, attributes {:?}", m.attributes),
            Backing::Placed { offset, .. } => format!("placed in a heap at {offset:#x}"),
            Backing::Address(_) => "at a title address".into(),
        };
        ONCE[usize::from(r.desc.dimension == BUFFER)].call_once(|| {
            tracing::warn!(address = format_args!("{at:#x}"), backing, desc = ?r.desc, "a GPU address above 40 bits")
        });
    }
    at
}
extern "system" fn heap_properties(
    this: This,
    properties: *mut HeapProperties,
    flags: *mut u32,
) -> HRESULT {
    let r = resource(this);
    // SAFETY: either pointer may be null; otherwise the title passes room.
    unsafe {
        if let Some(p) = properties.as_mut() {
            *p = r.heap;
        }
        if let Some(f) = flags.as_mut() {
            *f = r.heap_flags;
        }
    }
    S_OK
}

/// IUnknown 3, object 4, device child 1, heap 1.
static HEAP_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<HEAP, 24>());
    f[0] = heap_query as *const ();
    f[2] = heap_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = heap_desc as *const (); // 0x40
    Table(f)
};

/// IUnknown 3, object 4, device child 1, resource 10 (7 as on PC, then 3
/// console ones).
static RESOURCE_FUNCTIONS: Table<32> = {
    let mut f = object::d3d12_object(object::missing_table::<RESOURCE, 32>());
    f[0] = resource_query as *const ();
    f[2] = resource_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = map as *const (); // 0x40
    f[9] = unmap as *const (); // 0x48
    f[10] = resource_desc as *const (); // 0x50
    f[11] = gpu_address as *const (); // 0x58
    f[14] = heap_properties as *const (); // 0x70
    Table(f)
};

#[cfg(test)]
pub(crate) fn test_buffer(width: u64) -> This {
    let heap = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };
    let desc = ResourceDesc {
        dimension: BUFFER,
        alignment: 0,
        width,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_count: 1,
        sample_quality: 0,
        layout: 1,
        flags: 0,
    };
    let mut out = std::ptr::null();
    let hr = create_committed(
        std::ptr::null(),
        &heap,
        0,
        &desc,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    assert_eq!(hr, S_OK);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    /// From vix0e0e/VIctory-LITE f702b8022: the BC families, the first level
    /// under a cap, and the step down for want of room.
    #[test]
    fn bc_world_textures_are_capped_and_step_down_short_of_room() {
        assert!(is_bc_format(71) && is_bc_format(98) && is_bc_format(95));
        assert!(!is_bc_format(28) && !is_bc_format(87) && !is_bc_format(85));
        assert!(is_bc_aux_format(80) && is_bc_aux_format(83) && !is_bc_aux_format(77) && !is_bc_aux_format(98));
        assert_eq!(capped_first_mip(4096, 4096, 13, 1024), 2);
        assert_eq!(capped_first_mip(4096, 1024, 13, 512), 3);
        assert_eq!(capped_first_mip(512, 512, 10, 1024), 0);
        assert_eq!(capped_first_mip(4096, 4096, 2, 64), 1);
        assert_eq!((side_from(None), side_from(Some("0")), side_from(Some("16")), side_from(Some("512"))), (None, None, Some(64), Some(512)));
        // Nothing set and room: no cap of its own.
        assert_eq!(world_cap(None, None, false, false, Some(1024)), None);
        // Short of room: half of over_cap's, of the one set, of the aux one.
        assert_eq!(world_cap(None, None, false, true, Some(1024)), Some(512));
        assert_eq!(world_cap(None, None, false, true, None), Some(2048));
        assert_eq!(world_cap(Some(512), Some(256), false, false, Some(1024)), Some(512));
        assert_eq!(world_cap(Some(512), Some(256), true, false, Some(1024)), Some(256));
        assert_eq!(world_cap(Some(512), Some(256), true, true, Some(1024)), Some(128));
        assert_eq!(world_cap(Some(128), None, false, true, Some(1024)), Some(128));
        // The latch: on at 90 % or under 1 GiB free, off at 85 % and 1.5 GiB.
        let gib = 1u64 << 30;
        assert!(!next_pressure(false, 89, 4 * gib, 90, gib));
        assert!(next_pressure(false, 90, 4 * gib, 90, gib));
        assert!(next_pressure(false, 50, gib - 1, 90, gib));
        assert!(next_pressure(true, 86, 4 * gib, 90, gib));
        assert!(next_pressure(true, 50, gib + gib / 4, 90, gib));
        assert!(!next_pressure(true, 84, 2 * gib, 90, gib));
    }

    #[test]
    fn a8_unorm_is_not_in_the_r8_typeless_family() {
        // DXGI_FORMAT values: 60 R8_TYPELESS, 61 R8_UNORM, 62 R8_UINT,
        // 63 R8_SNORM, 64 R8_SINT, 65 A8_UNORM. The R8 typeless family is
        // 60..=64; A8_UNORM has no typeless family and cannot be cast to R8,
        // so it must stand alone rather than fold into R8_TYPELESS.
        assert_eq!(family(60), 60);
        for f in 61..=64 {
            assert_eq!(family(f), 60);
        }
        assert_eq!(family(65), 65);
        // Boundaries: 59 belongs to the preceding family, 66 is unmapped.
        assert_eq!(family(59), 53);
        assert_eq!(family(66), 66);
    }

    type Release = extern "system" fn(This) -> u32;
    type Map = extern "system" fn(This, u32, *const c_void, *mut *mut u8) -> HRESULT;
    type Address = extern "system" fn(This) -> u64;

    const PROPERTIES: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };

    fn buffer(width: u64) -> ResourceDesc {
        ResourceDesc {
            dimension: BUFFER,
            alignment: 0,
            width,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            flags: 0,
        }
    }

    /// The terrain's page table (unordered access alone, 175 KiB with its
    /// levels) is made with its view; a target, a depth texture, a texture
    /// the title fills, a buffer and a big unordered-access texture wait
    /// for their first use, and a limit of 0 leaves all to wait.
    /// From trustno1-coder/VIctory-NVIDIA cfa18bfbb.
    #[cfg(windows)]
    #[test]
    fn small_unordered_textures_are_made_with_their_views() {
        const MIB: u64 = 1 << 20;
        let with = |d: ResourceDesc, flags: u32| ResourceDesc { flags, ..d };
        let page_table = with(texture(256, 256, 57, 6), 0x4);
        assert!(made_with_view(&page_table, MIB));
        assert!(!made_with_view(&page_table, 0));
        // The six levels of a 256 x 256 R16 texture take 174,720 bytes.
        assert!(!made_with_view(&page_table, 170 << 10));
        assert!(made_with_view(&page_table, 175 << 10));
        // Named by the lists that bind them: target, depth, target with unordered access.
        for flags in [0x1, 0x2, 0x5] {
            assert!(!made_with_view(&with(texture(256, 256, 57, 6), flags), MIB), "flags {flags:#x}");
        }
        // Filled by the title: the texture pass makes it.
        assert!(!made_with_view(&texture(256, 256, 57, 6), MIB));
        assert!(!made_with_view(&with(buffer(4096), 0x4), MIB));
        // A full-screen half-float texture (28.8 MiB at 2560x1440) waits.
        assert!(!made_with_view(&with(texture(2560, 1440, 10, 1), 0x4), MIB));
        // Block-compressed: by blocks (1024x1024 BC1 is 512 KiB).
        assert!(made_with_view(&with(texture(1024, 1024, 71, 1), 0x4), 512 << 10));
        assert!(!made_with_view(&with(texture(1024, 1024, 71, 1), 0x4), (512 << 10) - 1));
        // With a one-texel height, successive levels halve in size.
        let thin = with(texture(8192, 1, 57, 14), 0x4);
        assert!(!made_with_view(&thin, 24 << 10));
        assert!(made_with_view(&thin, 32 << 10));
    }

    /// Only a card out of memory is asked again; any other failure is a
    /// refusal for good. From ProjectLeonida/mandy bcf8afc59
    #[cfg(windows)]
    #[test]
    fn only_a_card_without_room_is_asked_again() {
        use windows::Win32::Foundation::{E_INVALIDARG, E_OUTOFMEMORY};
        assert_eq!(no_texture(E_OUTOFMEMORY), NoTexture::ForNow);
        assert_eq!(no_texture(E_INVALIDARG), NoTexture::Refused);
        assert_eq!(no_texture(windows::core::HRESULT(0x887A_0005_u32 as i32)), NoTexture::Refused); // device removed
    }

    /// `VICTORY_PLACED_SEEN`: what a thread remembers of the placed textures
    /// is what the table gives, for the same place and description asked
    /// again, with other filler words, at other places, from another thread,
    /// and after many others crowded its table. From Androtim/MiniVI
    /// 5bfc066cdd.
    #[cfg(windows)]
    #[test]
    fn a_remembered_placed_texture_is_the_tables() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        if crate::host::host().is_none() {
            return; // no host GPU here
        }
        // 64x64 RGBA8, one level (2D), and a buffer (never a texture).
        let texture = [3u32, 0, 0, 0, 64, 0, 64, 0x1_0001, 28, 1, 0, 0, 0, 0];
        let buffer = [BUFFER, 0, 0, 0, 0x1000, 0, 1, 0x10001, 0, 1, 0, 0, 0, 0];
        let bytes = placed_bytes(&texture).unwrap();
        const PLACES: usize = 40;
        // SAFETY: memory of our own that stays.
        let at = unsafe { VirtualAlloc(std::ptr::null(), bytes as usize * PLACES, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        assert_ne!(at, 0);
        let asks: Vec<(u64, [u32; 14])> = (0..PLACES as u64)
            .flat_map(|n| {
                let mut filler = texture;
                (filler[1], filler[13]) = (0x55 + n as u32, 0xaa);
                [(at + n * bytes, texture), (at + n * bytes, filler), (at + n * bytes, buffer)]
            })
            .collect();
        let table: Vec<Option<usize>> = asks.iter().map(|(a, d)| texture_at_table(*a, d).map(|r| r as usize)).collect();
        assert!(table.iter().any(Option::is_some) && table.iter().any(Option::is_none));
        for round in 0..3 {
            for ((a, d), want) in asks.iter().zip(&table) {
                assert_eq!(texture_at_seen(*a, d).map(|r| r as usize), *want, "round {round} at {a:#x}");
            }
        }
        // Crowded out: with every place of the thread's table taken by
        // others (answers of places never asked), the same answers.
        PLACED_SEEN.with_borrow_mut(|seen| {
            for n in 0..4 * 1024u64 {
                let key = (0x7_0000_0000 + n * 0x1000, texture);
                seen.put(crate::read_mostly::hash_words(key.0, &key.1), key, usize::MAX);
            }
        });
        let again: Vec<Option<usize>> = asks.iter().map(|(a, d)| texture_at_seen(*a, d).map(|r| r as usize)).collect();
        assert_eq!(again, table);
        // Another thread, its own table, the same answers.
        let other = std::thread::spawn(move || asks.iter().map(|(a, d)| texture_at_seen(*a, d).map(|r| r as usize)).collect::<Vec<_>>());
        assert_eq!(other.join().unwrap(), table);
    }

    /// A texture the card had no room for is not refused: once its wait is
    /// over, the next use makes its host copy; a refused one stays refused.
    /// From ProjectLeonida/mandy bcf8afc59
    #[cfg(windows)]
    #[test]
    fn a_texture_without_room_is_made_on_a_later_use() {
        use std::sync::atomic::Ordering::Relaxed;
        if crate::host::host().is_none() {
            return; // no host GPU here
        }
        let null = std::ptr::null();
        let mut image = null;
        let rgba = texture(4, 4, 28, 1);
        assert_eq!(
            create_committed(null, &PROPERTIES, 0, &rgba, 0, null.cast(), &RESOURCE_IIDS[0], &mut image),
            S_OK
        );
        let r = resource(image);
        // As `hosted` leaves a texture the card had no room for just now:
        // not asked again yet, but still waited for (not refused).
        *r.host.made.lock().unwrap() = None;
        r.host.no_room.store(crate::host::moment().max(1), Relaxed);
        assert!(hosted(image, true).is_none(), "asked again only after NO_ROOM_AGAIN_MS");
        assert!(waits_for_room(image), "whoever looks at it is told to look again");
        // After the wait, the next use makes it.
        std::thread::sleep(std::time::Duration::from_millis(NO_ROOM_AGAIN_MS + 200));
        assert!(hosted(image, true).is_some(), "made on a later use");
        assert_eq!(r.host.no_room.load(Relaxed), 0);
        assert!(!waits_for_room(image));
        // Refused: never again.
        *r.host.made.lock().unwrap() = None;
        r.host.no_room.store(0, Relaxed);
        r.host.refused.store(true, Relaxed);
        assert!(hosted(image, true).is_none());
        assert!(!waits_for_room(image));
        crate::object::release_boxed::<Resource>(image);
    }

    fn texture(width: u64, height: u32, format: u32, mips: u16) -> ResourceDesc {
        ResourceDesc {
            dimension: 3,
            width,
            height,
            format,
            mip_levels: mips,
            layout: 0,
            ..buffer(0)
        }
    }

    /// A texture made for want of room keeps the small levels only: a
    /// 2048x2048 BC7 chain (a byte a texel) within 256 KiB starts at a
    /// 256x256 level or smaller, never at level 0, and is one the host can
    /// have as level 0; a texture of one level is not cut.
    #[test]
    fn a_small_copy_keeps_only_the_small_levels() {
        const BC7: u32 = 98;
        let desc = texture(2048, 2048, BC7, 12);
        let base = small_base(&desc, 256 << 10);
        assert!((3..12).contains(&base), "base {base}");
        assert_eq!(base, base_level(&desc, base), "a level the host can begin at");
        let layout = &texture_layout(&desc).expect("a console layout").planes[0].layout;
        assert!(layout.bytes_from(read_from(layout, base)) <= 256 << 10);
        assert!(small_base(&desc, 64 << 10) >= base, "less room, smaller copy");
        assert_eq!(small_base(&texture(2048, 2048, BC7, 1), 256 << 10), 0);
    }

    fn heap(size: u64) -> This {
        let desc = HeapDesc {
            size,
            properties: PROPERTIES,
            alignment: 0,
            flags: 0,
        };
        let mut heap = std::ptr::null();
        assert_eq!(
            create_heap(std::ptr::null(), &desc, &HEAP_IIDS[0], &mut heap),
            S_OK
        );
        heap
    }

    #[test]
    fn heaps_are_zeroed_aligned_memory() {
        let heap = heap(1 << 20);
        // SAFETY: a heap we just made.
        let memory = unsafe { &(*heap.cast::<Heap>()).memory };
        assert_eq!(memory.ptr.as_ptr() as u64 % KIB_64, 0);
        let mut back = std::mem::MaybeUninit::<HeapDesc>::uninit();
        slot::<extern "system" fn(This, *mut HeapDesc)>(heap, 0x40)(heap, back.as_mut_ptr());
        // SAFETY: written above.
        assert_eq!(unsafe { back.assume_init() }.size, 1 << 20);
        assert_eq!(slot::<Release>(heap, 0x10)(heap), 0);

        let bad = HeapDesc {
            size: 1 << 20,
            properties: PROPERTIES,
            alignment: 3,
            flags: 0,
        };
        let mut out = std::ptr::null();
        assert_eq!(
            create_heap(std::ptr::null(), &bad, &HEAP_IIDS[0], &mut out),
            E_INVALIDARG
        );
    }

    #[test]
    fn device_setup_heap_properties_and_resources_at_addresses() {
        let device = crate::device::device();
        // GetCustomHeapProperties (0xd0): the struct comes back through the
        // hidden first argument, which is also returned.
        type Custom =
            extern "system" fn(*mut HeapProperties, This, u32, u32) -> *mut HeapProperties;
        let mut p = PROPERTIES;
        let back = slot::<Custom>(device, 0xd0)(&mut p, device, 1, 2);
        assert_eq!(back, &raw mut p);
        assert_eq!(
            (
                p.kind,
                p.cpu_pages,
                p.pool,
                p.creation_nodes,
                p.visible_nodes
            ),
            (4, 3, 1, 1, 1),
            "upload: custom, write-back, L0"
        );
        slot::<Custom>(device, 0xd0)(&mut p, device, 1, 1);
        assert_eq!(p.cpu_pages, 1, "default: not CPU-visible");

        // 0x428: a buffer over memory the title owns, as the title asks.
        type At = extern "system" fn(
            This,
            u64,
            *const ResourceDesc,
            u32,
            *const c_void,
            *const Iid,
            *mut This,
        ) -> HRESULT;
        let memory = vec![0u8; 0x1_0000];
        let address = memory.as_ptr() as u64;
        let mut r = std::ptr::null();
        let create = slot::<At>(device, 0x428);
        let desc = buffer(0x1_0000);
        let null = std::ptr::null();
        assert_eq!(
            create(
                device,
                address,
                &desc,
                u32::MAX,
                null,
                &RESOURCE_IIDS[0],
                &mut r
            ),
            0
        );
        assert_eq!(slot::<Address>(r, 0x58)(r), address);
        assert_eq!(slot::<Release>(r, 0x10)(r), 0);
        // The title's memory is still there after the release.
        assert_eq!(memory[0xffff], 0);
        assert_ne!(
            create(device, 0, &desc, u32::MAX, null, &RESOURCE_IIDS[0], &mut r),
            0
        );
    }

    #[test]
    fn sizes_cover_every_mip() {
        let size = |d: &ResourceDesc| footprint(d).map(|i| i.size);
        assert_eq!(size(&buffer(256)), Some(KIB_64));
        // Textures take their console layout and its alignment (4 KiB
        // standard swizzle when the description leaves it to the library):
        // 512x512 BC7 with 10 mips is 0x56000 bytes, 4 KiB aligned, as on
        // the console.
        let layout = |d: &ResourceDesc| texture_layout(d).unwrap().size;
        let rgba = texture(256, 256, 28, 0);
        assert_eq!(size(&rgba), Some(layout(&rgba).next_multiple_of(4096)));
        let bc7 = footprint(&texture(512, 512, 98, 10));
        let console = AllocationInfo {
            size: 0x56000,
            alignment: 0x1000,
        };
        assert_eq!(bc7, Some(console));
        assert!(layout(&rgba) >= 4 * (256 * 256 * 4) / 3, "every mip");
        // BC1 is 8 bytes per 4x4 block: 1024x1024, one mip = 512 KiB.
        assert_eq!(size(&texture(1024, 1024, 71, 1)), Some(512 << 10));
        assert_eq!(size(&texture(16, 16, 66, 1)), None, "1-bit format");
        // Linear layout (1) and an explicit mode (64 KiB display, 0x10a).
        let linear = ResourceDesc {
            layout: 1,
            ..texture(100, 60, 28, 1)
        };
        assert_eq!(
            texture_layout(&linear).unwrap().planes[0]
                .layout
                .desc
                .swizzle
                .0,
            0
        );
        let display = ResourceDesc {
            layout: 0x10a,
            ..texture(100, 60, 28, 1)
        };
        assert_eq!(
            texture_layout(&display).unwrap().planes[0]
                .layout
                .desc
                .swizzle
                .0,
            10
        );

        let mut info = AllocationInfo {
            size: 0,
            alignment: 0,
        };
        let descs = [buffer(100), texture(256, 256, 28, 0)];
        allocation_info(&mut info, std::ptr::null(), 0, 2, descs.as_ptr());
        assert_eq!(
            info,
            AllocationInfo {
                size: KIB_64 + size(&descs[1]).unwrap(),
                alignment: KIB_64
            }
        );
        allocation_info(&mut info, std::ptr::null(), 0, 1, &texture(1, 1, 999, 1));
        assert_eq!(info.size, u64::MAX);
    }

    /// The newer description has the host's C layout: the mip region right
    /// after the flags, 64 bytes in all, so an array of them is read at the
    /// stride the caller wrote it with.
    #[cfg(windows)]
    #[test]
    fn newer_descriptions_have_the_host_layout() {
        use std::mem::offset_of;
        use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC1;
        assert_eq!(size_of::<ResourceDesc1>(), size_of::<D3D12_RESOURCE_DESC1>());
        assert_eq!(
            offset_of!(ResourceDesc1, flags),
            offset_of!(D3D12_RESOURCE_DESC1, Flags)
        );
        assert_eq!(
            offset_of!(ResourceDesc1, mip_region),
            offset_of!(D3D12_RESOURCE_DESC1, SamplerFeedbackMipRegion)
        );
    }

    /// Two newer descriptions, laid out one after another as a C array:
    /// both are read whole, and placed as the plain ones are.
    #[test]
    fn newer_descriptions_place_as_the_plain_ones() {
        let newer = |d: ResourceDesc| ResourceDesc1 {
            dimension: d.dimension,
            alignment: d.alignment,
            width: d.width,
            height: d.height,
            depth_or_array_size: d.depth_or_array_size,
            mip_levels: d.mip_levels,
            format: d.format,
            sample_count: d.sample_count,
            sample_quality: d.sample_quality,
            layout: d.layout,
            flags: d.flags,
            mip_region: [0; 3],
        };
        let plain = [buffer(100), texture(256, 256, 28, 0)];
        let descs = plain.map(newer);
        let no_info = AllocationInfo {
            size: 0,
            alignment: 0,
        };
        let (mut want, mut got) = (no_info, no_info);
        allocation_info(&mut want, std::ptr::null(), 0, 2, plain.as_ptr());
        let mut each = [AllocationInfo1 {
            offset: 0,
            alignment: 0,
            size: 0,
        }; 2];
        allocation_info2(&mut got, std::ptr::null(), 0, 2, descs.as_ptr(), each.as_mut_ptr());
        assert_eq!(got, want);
        assert_eq!(each[0].offset, 0);
        assert_eq!(each[1].offset, KIB_64);
        assert_eq!(each[1].size, footprint(&plain[1]).unwrap().size);
    }

    #[test]
    fn upload_footprints_follow_the_pc_rules() {
        let null = std::ptr::null();
        let mut layouts = [NO_FOOTPRINT; 2];
        let (mut rows, mut sizes, mut total) = ([0; 2], [0; 2], 0);
        let mut footprints = |desc: &ResourceDesc, first, count| {
            let (l, r, s) = (layouts.as_mut_ptr(), rows.as_mut_ptr(), sizes.as_mut_ptr());
            copyable_footprints(null, desc, first, count, 0, l, r, s, &mut total);
            (layouts, rows, sizes, total)
        };
        // 100x60 RGBA8, 2 mips: 400-byte rows pitched to 512.
        let (l, r, s, t) = footprints(&texture(100, 60, 28, 2), 0, 2);
        assert_eq!((l[0].row_pitch, r[0], s[0]), (512, 60, 400));
        // Mip 1 (50x30, 200-byte rows) starts after 59 pitched rows and one
        // packed row, rounded up to 512.
        assert_eq!(l[1].offset, (512 * 59 + 400u64).next_multiple_of(512));
        assert_eq!((l[1].width, l[1].height, r[1]), (50, 30, 30));
        assert_eq!(t, l[1].offset + 256 * 29 + 200);
        // BC1: rows of 4x4 blocks, 8 bytes each.
        let (_, r, s, _) = footprints(&texture(64, 64, 71, 1), 0, 1);
        assert_eq!((r[0], s[0]), (16, 128));
        let (_, _, _, t) = footprints(&texture(64, 64, 71, 1), 1, 1);
        assert_eq!(t, u64::MAX, "no second subresource");
    }

    #[test]
    fn depth_stencil_footprints_follow_the_pc_plane_order() {
        // Native D3D12 reports the same layout for both depth/stencil families
        // and their view formats. Mips vary fastest, then array slices, then planes.
        let expected = [
            (512, 39, 16, 8),
            (4_608, 39, 8, 4),
            (6_656, 39, 16, 8),
            (10_752, 39, 8, 4),
            (12_800, 60, 16, 8),
            (16_896, 60, 8, 4),
            (18_944, 60, 16, 8),
            (23_040, 60, 8, 4),
        ];
        for format in (19..=22).chain(44..=47) {
            let desc = ResourceDesc {
                depth_or_array_size: 2,
                ..texture(16, 8, format, 2)
            };
            let mut layouts = [NO_FOOTPRINT; 8];
            let (mut rows, mut sizes, mut total) = ([0; 8], [0; 8], 0);
            copyable_footprints(
                std::ptr::null(),
                &desc,
                0,
                8,
                512,
                layouts.as_mut_ptr(),
                rows.as_mut_ptr(),
                sizes.as_mut_ptr(),
                &mut total,
            );

            assert_eq!(
                layouts.map(|l| (l.offset, l.format, l.width, l.height)),
                expected,
                "format {format}"
            );
            assert!(
                layouts.iter().all(|l| l.depth == 1 && l.row_pitch == 512),
                "format {format}"
            );
            assert_eq!(rows, [8, 4, 8, 4, 8, 4, 8, 4], "format {format}");
            assert_eq!(sizes, [64, 32, 64, 32, 16, 8, 16, 8], "format {format}");
            assert_eq!(total, 24_072, "format {format}");
            assert!(subresource(&desc, 8).is_none(), "format {format}");
        }
    }

    /// A 4x4 texture filled from a title buffer through our list and queue,
    /// then read back from the host GPU.
    #[cfg(windows)]
    #[test]
    fn buffer_data_reaches_the_host_texture() {
        use windows::Win32::Graphics::Direct3D12::*;
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        let iid = &RESOURCE_IIDS[0];
        const COPY_DEST: u32 = 0x400;
        let (mut image, mut source) = (null, null);
        let rgba = texture(4, 4, 28, 1);
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &rgba,
                COPY_DEST,
                null.cast(),
                iid,
                &mut image
            ),
            S_OK
        );
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &buffer(1024),
                0,
                null.cast(),
                iid,
                &mut source
            ),
            S_OK
        );
        let (data, _) = buffer_bytes(source).unwrap();
        // SAFETY: the buffer holds 1024 bytes.
        let bytes = unsafe { std::slice::from_raw_parts_mut(data, 1024) };
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }

        let queue_iid = guid(
            0x0ec870a6,
            0x5d7e,
            0x4c22,
            [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
        );
        let allocator_iid = guid(
            0x6102dee4,
            0xaf59,
            0x4b09,
            [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
        );
        let list_iid = guid(
            0x5b160d0f,
            0xac1b,
            0x4185,
            [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
        );
        let (mut queue, mut allocator, mut list) = (null, null, null);
        let queue_desc = [0u32; 4];
        assert_eq!(
            crate::queue::create(null, queue_desc.as_ptr().cast(), &queue_iid, &mut queue),
            S_OK
        );
        assert_eq!(
            crate::list::create_allocator(null, 0, &allocator_iid, &mut allocator),
            S_OK
        );
        assert_eq!(
            crate::list::create_list(null, 0, 0, allocator, null, &list_iid, &mut list),
            S_OK
        );

        #[repr(C)]
        struct Location {
            resource: This,
            kind: u32,
            footprint: PlacedFootprint,
        }
        let rows = PlacedFootprint {
            offset: 0,
            format: 28,
            width: 4,
            height: 4,
            depth: 1,
            row_pitch: 256,
        };
        let to = Location {
            resource: image,
            kind: 0,
            footprint: PlacedFootprint { offset: 0, ..rows },
        };
        let from = Location {
            resource: source,
            kind: 1,
            footprint: rows,
        };
        type Copy =
            extern "system" fn(This, *const Location, u32, u32, u32, *const Location, *const u8);
        slot::<Copy>(list, 0x80)(list, &to, 0, 0, 0, &from, null.cast());
        slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list);
        slot::<extern "system" fn(This, u32, *const This)>(queue, 0x50)(queue, 1, &list);

        // Read the host texture back into a readback buffer.
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();
        let host_image = host_resource(image).unwrap();
        let back = host.new_list().unwrap();
        // (Already in the copy source state when the copy went back into
        // title memory as the list closed: `crate::texback`, from
        // voidopcode/vilocity ee93826c8.)
        let before = host_transition(image, 0x800).map(|(_, before)| before);
        // The upload list holds the texture until it is reset.
        assert!(std::sync::Arc::strong_count(&host_copy(image).unwrap()) > 2);
        use windows::core::Interface;
        let out_to = Location {
            resource: readback.as_raw().cast_const().cast(),
            kind: 1,
            footprint: rows,
        };
        let out_from = Location {
            resource: host_image.as_raw().cast_const().cast(),
            kind: 0,
            footprint: to.footprint,
        };
        // SAFETY: an open list, live resources, locations in the host layout.
        unsafe {
            if let Some(before) = before {
                back.list.ResourceBarrier(&[crate::host::transition(
                    host_image,
                    D3D12_RESOURCE_STATES(before as i32),
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
            }
            back.list.CopyTextureRegion(
                (&raw const out_to).cast(),
                0,
                0,
                0,
                (&raw const out_from).cast(),
                None,
            );
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copy finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for row in 0..4 {
            let at = row * 256;
            assert_eq!(read[at..at + 16], bytes[at..at + 16], "row {row}");
        }
    }

    /// An earlier title-memory upload must not suppress a later alias copy
    /// from a GPU-written probe atlas into the same sampled texture.
    /// From fxceless/VIctory 19a45d192 (fork PR #1241).
    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    fn alias_after_title_upload_copies_the_gpu_atlas() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::Win32::Graphics::Direct3D12::*;

        let Some(host) = crate::host::host() else {
            return;
        };
        let null = std::ptr::null();
        let mut source = null;
        let mut view = null;
        let source_desc = ResourceDesc {
            flags: 4,
            ..texture(4, 4, 42, 1)
        };
        assert_eq!(
            create_committed(
                null, &PROPERTIES, 0, &source_desc, 0, null.cast(), &RESOURCE_IIDS[0], &mut source,
            ),
            S_OK
        );
        assert_eq!(
            create_at_address(
                null, resource(source).data() as u64, &texture(4, 4, 67, 1), 0,
                null.cast(), &RESOURCE_IIDS[0], &mut view,
            ),
            S_OK
        );
        resource(view).host.placed.store(true, Relaxed);
        assert_eq!(alias_of(view).map(|held| held.get()), Some(source));
        let written = host_resource(source).unwrap();
        let sampled = host_resource(view).unwrap();
        let (upload, data) = host.upload_buffer(1024).unwrap();
        let seed = host.new_list().unwrap();
        let packed_light = 0x8c02_0100_u32;
        // SAFETY: four rows of four texels in the upload's 1024 mapped bytes.
        unsafe {
            for row in 0..4 {
                for x in 0..4 {
                    data.add(row * 256 + x * 4).cast::<u32>().write_unaligned(packed_light);
                }
            }
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(written),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&upload),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: written.GetDesc().Format,
                            Width: 4,
                            Height: 4,
                            Depth: 1,
                            RowPitch: 256,
                        },
                    },
                },
            };
            crate::list::ensure_state(&seed, source, D3D12_RESOURCE_STATE_COPY_DEST.0 as u32);
            seed.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        }
        seed.close();
        host.execute(&[&seed]);

        let list = host.new_list().unwrap();
        crate::texture::upload(&list, view, sampled);
        assert!(crate::texture::alias(&list, view, source));
        crate::list::ensure_state(&list, view, D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32);
        let (readback, rows) = crate::capture::read_back(&host.device, &list.list, sampled).unwrap();
        list.close();
        host.execute(&[&list]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the completed copy contains at least one 32-bit texel.
        let actual = unsafe {
            readback.Map(0, None, Some(&mut mapped)).unwrap();
            let texel = mapped.cast::<u8>().add(rows.Offset as usize).cast::<u32>().read_unaligned();
            readback.Unmap(0, None);
            texel
        };
        resource_release(view);
        resource_release(source);
        assert_eq!(actual, packed_light, "the sampled texture kept the CPU upload instead of the GPU atlas");
    }

    /// A 16-bit depth texture the title also asks unordered access for gets
    /// a colour twin, and the host copies one into the other, both ways: a
    /// pattern put into the twin is copied to the depth texture, the twin
    /// is overwritten with zeros, and the pattern comes back from the depth
    /// texture. A copy the host does not allow ends the test (with the
    /// debug layer's message under `VICTORY_D3D12_DEBUG=1` in a diagnostics
    /// build).
    #[cfg(windows)]
    #[test]
    fn a_depth_texture_and_its_twin_copy_into_each_other() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 55, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(twin) = twin_resource(depth) else {
            return; // twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), twin.GetDesc()) };
        // Both R16 typeless: one a depth texture, one with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (53, 2));
        assert_eq!((t.Format.0, t.Flags.0), (53, 4));

        // Four rows of four 16-bit texels, 256 bytes apart as copies place
        // them: the pattern, then as many zeros.
        let mut pattern = vec![0u8; 1024];
        for row in 0..4 {
            for b in 0..8 {
                pattern[row * 256 + b] = (1 + row * 8 + b) as u8;
            }
        }
        let (upload, data) = host.upload_buffer(2048).unwrap();
        // SAFETY: the buffer's mapping, 2048 bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024);
            std::ptr::write_bytes(data.add(1024), 0, 1024);
        }
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();

        // A texture's one subresource; the four rows of a buffer at `offset`.
        let whole = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let rows = |buffer: &ID3D12Resource, offset: u64| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: offset,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT(53),
                        Width: 4,
                        Height: 4,
                        Depth: 1,
                        RowPitch: 256,
                    },
                },
            },
        };
        let (written, tested, source, dest) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let moved = crate::host::transition;
        let list = host.new_list().unwrap();
        // SAFETY: an open list and live resources; the two textures are one
        // size in one format family.
        unsafe {
            let l = &list.list;
            // The pattern into the twin, the twin into the depth texture.
            l.ResourceBarrier(&[moved(twin, written, dest), moved(host_depth, tested, dest)]);
            l.CopyTextureRegion(&whole(twin), 0, 0, 0, &rows(&upload, 0), None);
            l.ResourceBarrier(&[moved(twin, dest, source)]);
            l.CopyResource(host_depth, twin);
            // Zeros over the twin, then the depth texture back into it.
            l.ResourceBarrier(&[moved(twin, source, dest)]);
            l.CopyTextureRegion(&whole(twin), 0, 0, 0, &rows(&upload, 1024), None);
            l.ResourceBarrier(&[moved(host_depth, dest, source)]);
            l.CopyResource(twin, host_depth);
            // The twin read back; both textures to the states they had.
            l.ResourceBarrier(&[moved(twin, dest, source)]);
            l.CopyTextureRegion(&rows(&readback, 0), 0, 0, 0, &whole(twin), None);
            l.ResourceBarrier(&[
                moved(twin, source, written),
                moved(host_depth, source, tested),
            ]);
        }
        list.close();
        host.execute(&[&list]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copies finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for row in 0..4 {
            let at = row * 256;
            assert_eq!(read[at..at + 8], pattern[at..at + 8], "row {row}");
        }
    }

    /// A depth texture with a stencil plane that the title also asks
    /// unordered access for gets a twin of the stencil plane, and what
    /// shaders write there is in the stencil plane once the list is closed:
    /// a pattern put into the twin is read back from the plane.
    #[cfg(windows)]
    #[test]
    fn a_stencil_planes_twin_reaches_the_plane() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 45, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(twin) = twin_resource(depth) else {
            return; // twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), twin.GetDesc()) };
        // R24G8 typeless with depth, R8 typeless with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (44, 2));
        assert_eq!((t.Format.0, t.Flags.0), (60, 4));

        // Four rows of four texels, 256 bytes apart as copies place them.
        let mut pattern = vec![0u8; 1024];
        for row in 0..4 {
            for b in 0..4 {
                pattern[row * 256 + b] = (1 + row * 4 + b) as u8;
            }
        }
        let (upload, data) = host.upload_buffer(1024).unwrap();
        // SAFETY: the buffer's mapping, 1024 bytes.
        unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024) };
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            // Room for the rows as the host places them (512 bytes apart
            // for the stencil plane on NVIDIA, not 256).
            Width: 4096,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();
        // How the host lays the stencil plane (subresource 1) out in a buffer.
        let mut plane = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        // SAFETY: a plain query writing one footprint.
        unsafe {
            host.device
                .GetCopyableFootprints(&d, 1, 1, 0, Some(&mut plane), None, None, None);
        }
        let pattern_rows = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT(60),
                Width: 4,
                Height: 4,
                Depth: 1,
                RowPitch: 256,
            },
        };

        // A subresource of a texture; rows of a buffer.
        let whole = |texture: &ID3D12Resource, index: u32| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: index,
            },
        };
        let rows = |buffer: &ID3D12Resource, placed: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| {
            D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: placed,
                },
            }
        };
        let (written, source, dest) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let moved = crate::host::transition;

        // The pattern into the twin, where a shader would write it.
        let fill = host.new_list().unwrap();
        // SAFETY: an open list and live resources.
        unsafe {
            let l = &fill.list;
            l.ResourceBarrier(&[moved(twin, written, dest)]);
            l.CopyTextureRegion(&whole(twin, 0), 0, 0, 0, &rows(&upload, pattern_rows), None);
            l.ResourceBarrier(&[moved(twin, dest, written)]);
        }
        fill.close();
        host.execute(&[&fill]);

        // A list in which a shader writes the twin: closing it copies the
        // twin into the stencil plane.
        let list = host.new_list().unwrap();
        assert!(list.twin_use(depth, true, true));
        list.twins_written();
        list.close();
        host.execute(&[&list]);

        // The stencil plane read back from the state the list left it in.
        let state = host_copy(depth).unwrap().state.load(Relaxed);
        let state = D3D12_RESOURCE_STATES(state as i32);
        let back = host.new_list().unwrap();
        // SAFETY: an open list and live resources; a whole subresource.
        unsafe {
            let l = &back.list;
            l.ResourceBarrier(&[moved(host_depth, state, source)]);
            let (to, from) = (rows(&readback, plane), whole(host_depth, 1));
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            l.ResourceBarrier(&[moved(host_depth, source, state)]);
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copies finished (execute waits); the buffer is 4096 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 4096,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 4096)
        };
        let pitch = plane.Footprint.RowPitch as usize;
        for row in 0..4 {
            let (at, from) = (row * pitch, row * 256);
            assert_eq!(read[at..at + 4], pattern[from..from + 4], "row {row}");
        }
    }

    /// The depth plane of a depth-stencil texture is drawn from the plane's
    /// twin when the list that wrote the twin closes: class numbers are put
    /// into the twin of a texture in the console's 16-bit depth-stencil
    /// format, and draws with the depth test "equal" at the depth the
    /// title's lighting computes for a class (the number times the float
    /// nearest 1/65535) then cover the texels of that class and no other.
    #[cfg(windows)]
    #[test]
    fn a_depth_planes_twin_is_drawn_into_the_plane() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        use windows::core::s;
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 118, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(plane) = twin_plane_resource(depth) else {
            return; // these twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), plane.GetDesc()) };
        // R24G8 typeless with depth, R16 typeless with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (44, 2));
        assert_eq!((t.Format.0, t.Flags.0), (53, 4));

        // Four rows of four class numbers (16 bits each), 256 bytes apart
        // as copies place them. 128 and 129 are the classes whose 24-bit
        // depth lies nearest a half step.
        const CLASSES: [u16; 16] = [
            8, 65, 128, 129, 65, 8, 129, 128, 0, 255, 65, 64, 129, 130, 8, 65,
        ];
        let mut pattern = vec![0u8; 1024];
        for (i, class) in CLASSES.into_iter().enumerate() {
            let at = i / 4 * 256 + i % 4 * 2;
            pattern[at..at + 2].copy_from_slice(&class.to_le_bytes());
        }
        let (upload, data) = host.upload_buffer(1024).unwrap();
        // SAFETY: the buffer's mapping, 1024 bytes.
        unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024) };
        let buffer = |kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES| {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: kind,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 1024,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation of a buffer.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        state,
                        None,
                        &mut made,
                    )
                    .unwrap();
            }
            made.unwrap()
        };
        let readback = buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        // The colour target the draws cover: 4x4, 8 bits a texel.
        let target = {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 4,
                Height: 4,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT(61),
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            };
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation of a texture.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                        None,
                        &mut made,
                    )
                    .unwrap();
            }
            made.unwrap()
        };
        let rows_of = |format: i32| D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT(format),
                Width: 4,
                Height: 4,
                Depth: 1,
                RowPitch: 256,
            },
        };
        // A texture's one subresource; rows of a buffer.
        let whole = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let rows = |buffer: &ID3D12Resource, placed: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| {
            D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: placed,
                },
            }
        };
        let (written, source, dest, tested, drawn) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        );
        let moved = crate::host::transition;

        // The class numbers into the twin, where a shader would write them.
        let fill = host.new_list().unwrap();
        // SAFETY: an open list and live resources.
        unsafe {
            let l = &fill.list;
            l.ResourceBarrier(&[moved(plane, written, dest)]);
            l.CopyTextureRegion(&whole(plane), 0, 0, 0, &rows(&upload, rows_of(53)), None);
            l.ResourceBarrier(&[moved(plane, dest, written)]);
        }
        fill.close();
        host.execute(&[&fill]);

        // A list in which a shader writes the twins: closing it draws the
        // depth plane's twin into the plane.
        let list = host.new_list().unwrap();
        assert!(list.twin_use(depth, true, true));
        list.twins_written();
        list.close();
        host.execute(&[&list]);

        // The draws: a triangle over the target at the depth of a class,
        // as the title's lighting places its rectangles.
        const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants = 1, b0)"
cbuffer Drawn : register(b0) { uint number; };
[RootSignature(RS)]
float4 corner(uint i : SV_VertexID) : SV_Position {
    float z = float(number) * asfloat(0x37800080);
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, z, 1.0);
}
float4 lit() : SV_Target { return 1.0; }
"#;
        let vs = crate::host::compile(SOURCE, s!("corner"), s!("vs_5_1")).unwrap();
        let ps = crate::host::compile(SOURCE, s!("lit"), s!("ps_5_1")).unwrap();
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0].RenderTargetWriteMask = 0xf;
        let mut formats = [DXGI_FORMAT(0); 8];
        formats[0] = DXGI_FORMAT(61);
        // SAFETY: plain creation; the description points at live data.
        let (signature, pipeline) = unsafe {
            let signature: ID3D12RootSignature =
                host.device.CreateRootSignature(0, &vs[..]).unwrap();
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&signature),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                BlendState: blend,
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                // As the title's lighting: test "equal", nothing written.
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
                    DepthFunc: D3D12_COMPARISON_FUNC_EQUAL,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: formats,
                DSVFormat: DXGI_FORMAT(45),
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            let pipeline: ID3D12PipelineState =
                host.device.CreateGraphicsPipelineState(&desc).unwrap();
            (signature, pipeline)
        };
        let state = host_copy(depth).unwrap().state.load(Relaxed);
        let state = D3D12_RESOURCE_STATES(state as i32);
        let colour = host.rtv(Some(&target), None);
        let depth_view = host.dsv(
            host_depth,
            Some(&D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: DXGI_FORMAT(45),
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                ..Default::default()
            }),
        );
        let back = host.new_list().unwrap();
        // SAFETY: an open list and live resources and views.
        unsafe {
            let l = &back.list;
            if state != tested {
                l.ResourceBarrier(&[moved(host_depth, state, tested)]);
            }
            l.ClearRenderTargetView(colour, &[0.0; 4], None);
            l.SetGraphicsRootSignature(&signature);
            l.SetPipelineState(&pipeline);
            l.OMSetRenderTargets(1, Some(&colour), false, Some(&depth_view));
            l.RSSetViewports(&[D3D12_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: 4.0,
                Height: 4.0,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            }]);
            l.RSSetScissorRects(&[RECT {
                left: 0,
                top: 0,
                right: 4,
                bottom: 4,
            }]);
            l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(4));
            // Classes 65 and 129 are drawn; the others are not.
            for class in [65u32, 129] {
                l.SetGraphicsRoot32BitConstant(0, class, 0);
                l.DrawInstanced(3, 1, 0, 0);
            }
            l.ResourceBarrier(&[moved(&target, drawn, source)]);
            let (to, from) = (rows(&readback, rows_of(61)), whole(&target));
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copy finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for (i, class) in CLASSES.into_iter().enumerate() {
            let covered = read[i / 4 * 256 + i % 4] != 0;
            let drawn = matches!(class, 65 | 129);
            assert_eq!(covered, drawn, "texel {i}, class {class}");
        }
    }

    #[test]
    fn committed_and_placed_resources_map_at_their_gpu_address() {
        let null = std::ptr::null();
        let mut committed = null;
        let hr = create_committed(
            null,
            &PROPERTIES,
            0,
            &buffer(256),
            0,
            null.cast(),
            &RESOURCE_IIDS[0],
            &mut committed,
        );
        assert_eq!(hr, S_OK);
        let mut data = std::ptr::null_mut();
        assert_eq!(
            slot::<Map>(committed, 0x40)(committed, 0, null.cast(), &mut data),
            S_OK
        );
        assert_eq!(slot::<Address>(committed, 0x58)(committed), data as u64);
        // SAFETY: the buffer is at least 256 zeroed bytes.
        assert_eq!(unsafe { *data.add(255) }, 0);
        assert_eq!(slot::<Release>(committed, 0x10)(committed), 0);

        let heap = heap(4 * KIB_64);
        let place = |offset, desc: &ResourceDesc, out: &mut This| {
            create_placed(
                null,
                heap,
                offset,
                desc,
                0,
                null.cast(),
                &RESOURCE_IIDS[0],
                out,
            )
        };
        let mut placed = null;
        assert_eq!(place(KIB_64, &buffer(KIB_64), &mut placed), S_OK);
        // SAFETY: a heap we made.
        let base = unsafe { (*heap.cast::<Heap>()).memory.ptr.as_ptr() } as u64;
        assert_eq!(slot::<Address>(placed, 0x58)(placed), base + KIB_64);
        let mut other = null;
        assert_eq!(
            place(4 * KIB_64, &buffer(1), &mut other),
            E_INVALIDARG,
            "past the end"
        );
        assert_eq!(
            place(100, &buffer(1), &mut other),
            E_INVALIDARG,
            "misaligned"
        );
        // The resource keeps the heap alive.
        assert_eq!(slot::<Release>(heap, 0x10)(heap), 1);
        assert_eq!(slot::<Release>(placed, 0x10)(placed), 0);
    }

    // From ProjectLeonida/mandy 02d422a9f
    #[test]
    fn budget_capped_keep_evicts_before_vram_pressure() {
        const MIB: u64 = 1 << 20;
        let calm = crate::host::vram_keep(15_000 * MIB, 9_500 * MIB);
        let under = crate::host::vram_keep(3_072 * MIB, 2_500 * MIB);
        let over = crate::host::vram_keep(3_072 * MIB, 2_900 * MIB);
        assert_eq!(tighter_keep(calm, under), calm);
        assert_eq!(tighter_keep(calm, over), over);
        assert!(over.0 <= 5_000 && over.1 > 0 && over.1 < u64::MAX);
        // Both over 90 %: the earlier deadline and the larger trim.
        let vram_over = crate::host::vram_keep(15_000 * MIB, 13_800 * MIB);
        assert_eq!(tighter_keep(vram_over, over), (over.0.min(vram_over.0), over.1.max(vram_over.1)));
    }

    #[test]
    fn texture_floor_scales_with_vram_budget() {
        const GIB: u64 = 1 << 30;
        assert_eq!(texture_floor_bytes(None), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(4 * GIB)), GIB);
        assert_eq!(texture_floor_bytes(Some(6 * GIB)), 6 * GIB / 4);
        assert_eq!(texture_floor_bytes(Some(8 * GIB)), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(12 * GIB)), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(24 * GIB)), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(32 * GIB)), 2 * GIB);
    }

    /// The texture room line: 95 % on Series X with `VICTORY_ROOM_X`, else
    /// 90 %; `VICTORY_TEXTURE_ROOM_PERCENT` wins, held to 50-97.
    #[test]
    fn the_room_line_is_higher_on_series_x() {
        assert_eq!(super::room_percent_for(None, true), 95);
        assert_eq!(super::room_percent_for(None, false), 90);
        assert_eq!(super::room_percent_for(Some(92), true), 92);
        assert_eq!(super::room_percent_for(Some(99), false), 97);
        assert_eq!(super::room_percent_for(Some(10), true), 50);
    }

    /// The room kept for render targets shrinks to the settled share once
    /// they are made and have not grown for the settle time.
    #[test]
    fn targets_room_settles_once_targets_are_made() {
        const MB: u64 = 1 << 20;
        // Before the world: few targets, never settled.
        assert!(!targets_settled(652 * MB, 600_000, 20_000));
        // Made, but grown lately.
        assert!(!targets_settled(1413 * MB, 5_000, 20_000));
        assert!(targets_settled(1413 * MB, 20_000, 20_000));
        // Kept whole while not settled, at most the settled share after.
        assert_eq!(targets_keep(3072 * MB, 1413 * MB, false, 512 * MB), 1659 * MB);
        assert_eq!(targets_keep(3072 * MB, 1413 * MB, true, 512 * MB), 512 * MB);
        // Never more than what is left of the most.
        assert_eq!(targets_keep(3072 * MB, 2800 * MB, true, 512 * MB), 272 * MB);
        assert_eq!(targets_keep(3072 * MB, 4000 * MB, false, 512 * MB), 0);
        assert!(TARGETS_GROWTH > 0);
    }

    /// Once the world has drawn, the room kept for targets in all is their
    /// peak and a margin (edsuuu 7e818069's numbers).
    #[test]
    fn the_room_for_targets_follows_their_peak() {
        const MB: u64 = 1 << 20;
        // The cutscene of run ru7: 1,351 MB at most, the least margin.
        assert_eq!(targets_followed(1351 * MB, 0), 1735 * MB);
        // A larger peak: a quarter of it.
        assert_eq!(targets_followed(2400 * MB, 0), 3000 * MB);
        // Overruns of the budget grow it.
        assert_eq!(targets_followed(1445 * MB, 256 * MB), (1445 + 384 + 256) * MB);
    }

    /// A placed texture viewed from a later level has a host copy of that
    /// and the smaller levels; a view from an earlier one gets another.
    #[cfg(windows)]
    #[test]
    fn a_placed_texture_is_kept_from_the_level_viewed() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        if crate::host::host().is_none() || !held_only() {
            return;
        }
        // 256x256 BC7, nine levels, 4 KiB blocks.
        let desc = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = placed_bytes(&desc).unwrap();
        let part = placed_bytes_from(&desc, 2).unwrap();
        assert!(part * 8 < whole, "{part} of {whole}");
        assert_eq!(placed_bytes_from(&desc, 0), Some(whole));
        // SAFETY: memory of our own that stays.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        let texture = texture_at(at as u64, &desc).unwrap();
        want_level(texture, 2);
        let copy = host_copy(texture).unwrap();
        // SAFETY: a live texture.
        let d = unsafe { copy.texture.GetDesc() };
        assert_eq!((copy.base, d.Width, d.Height, d.MipLevels), (2, 64, 64, 7));
        want_level(texture, 5);
        assert_eq!(host_copy(texture).unwrap().serial, copy.serial);
        want_level(texture, 0);
        let more = host_copy(texture).unwrap();
        // SAFETY: as above.
        let d = unsafe { more.texture.GetDesc() };
        assert_eq!((more.base, d.Width, d.MipLevels), (0, 256, 9));
        assert!(more.serial != copy.serial && more.grown.load(std::sync::atomic::Ordering::Relaxed));
    }

    /// A placed texture the host copied into keeps its host copy when a view
    /// asks for a larger level (`VICTORY_GPU_WRITE_STAYS`, on by default):
    /// nothing would fill the replacement. (After xcl-dev/xcl c06cf4191.)
    #[cfg(windows)]
    #[test]
    fn a_host_written_texture_keeps_its_copy_over_a_larger_view() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        if crate::host::host().is_none() || !held_only() || !crate::texture::gpu_write_stays() {
            return;
        }
        // 128x128 BC7, eight levels (another description than the test above).
        let desc = [3u32, 0, 0, 0, 128, 0, 128, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = placed_bytes(&desc).unwrap();
        // SAFETY: memory of our own that stays.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        let texture = texture_at(at as u64, &desc).unwrap();
        want_level(texture, 2);
        let copy = host_copy(texture).unwrap();
        assert_eq!(copy.base, 2);
        crate::texture::host_written(texture);
        let stayed = crate::texture::STAYED.load(std::sync::atomic::Ordering::Relaxed);
        want_level(texture, 0);
        let kept = host_copy(texture).unwrap();
        assert_eq!((kept.serial, kept.base), (copy.serial, 2), "the host's texels stay");
        assert!(crate::texture::STAYED.load(std::sync::atomic::Ordering::Relaxed) > stayed, "counted");
    }
}
