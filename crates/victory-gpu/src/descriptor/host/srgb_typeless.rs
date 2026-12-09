//! The view side of `VICTORY_SRGB_TYPELESS` (off by default; the texture
//! side: `crate::resource::srgb_typeless`).
//!
//! The host refuses a view of a typed texture in another format, and
//! `fits` gives such a view the texture's own format: an sRGB view of a
//! UNORM texture (or a UNORM view of an sRGB one) then reads without (or
//! with) the conversion the title's view asks for. With the switch, a
//! texture only shaders read whose format family has an sRGB member
//! (R8G8B8A8, B8G8R8A8, B8G8R8X8, BC1, BC2, BC3, BC7) gets a typeless host
//! copy, and every view takes the title's own format.
//!
//! A typeless copy needs a format spelled out in each view: a view the
//! title describes not ([`whole_view`]) is made as the host would make it
//! of a typed texture, in the title texture's format.
//!
//! Counted ([`other_format`]) with the switch off too: views of a typed
//! texture made in its format, not the other one of its family the title
//! named; the line `views of a typed texture in another format of its family
//! made in the texture's format (VICTORY_SRGB_TYPELESS)` comes at each
//! doubling (with the switch it should stay near 0 for sRGB families).
//!
//! From OceanDrive cb5ad3477 (SpaYco), adapted: there for placed textures,
//! here for every host copy (`crate::resource::host_texture_as`).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

/// Since the start: views of a typed texture asked for in another format of
/// its family and made in the texture's own; of them, those where one of
/// the two is sRGB.
pub(crate) static OTHER_FORMAT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A view of a typed texture in `own` was asked for in `view`, of the same
/// family, and is made in `own` (`fits`).
pub(super) fn other_format(view: u32, own: u32) {
    let srgb = crate::resource::SRGB_ALL.iter().any(|&(s, l)| [s, l].contains(&view) && [s, l].contains(&own));
    let n = OTHER_FORMAT[0].fetch_add(1, Relaxed) + 1;
    if srgb {
        OTHER_FORMAT[1].fetch_add(1, Relaxed);
    }
    if n.is_power_of_two() && n >= 16 {
        tracing::info!(
            views = n,
            srgb = OTHER_FORMAT[1].load(Relaxed),
            switch = crate::resource::srgb_typeless_on(),
            "views of a typed texture in another format of its family made in the texture's format (VICTORY_SRGB_TYPELESS), since the start"
        );
    }
}

/// The view the host makes of `texture` when given no description, in
/// `format`: every level and slice, the default component mapping.
pub(super) fn whole_view(texture: &ID3D12Resource, format: u32) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    whole_view_of(&d, format)
}

fn whole_view_of(d: &D3D12_RESOURCE_DESC, format: u32) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let slices = u32::from(d.DepthOrArraySize);
    let mut v = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT(format as i32),
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        ..Default::default()
    };
    match d.Dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE1D if slices > 1 => {
            v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1DARRAY;
            v.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_SRV { MipLevels: u32::MAX, ArraySize: slices, ..Default::default() };
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => {
            v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1D;
            v.Anonymous.Texture1D = D3D12_TEX1D_SRV { MipLevels: u32::MAX, ..Default::default() };
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => {
            v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
            v.Anonymous.Texture3D = D3D12_TEX3D_SRV { MipLevels: u32::MAX, ..Default::default() };
        }
        _ if d.SampleDesc.Count > 1 && slices > 1 => {
            v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY;
            v.Anonymous.Texture2DMSArray = D3D12_TEX2DMS_ARRAY_SRV { FirstArraySlice: 0, ArraySize: slices };
        }
        _ if d.SampleDesc.Count > 1 => {
            v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMS;
        }
        _ if slices > 1 => {
            v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
            v.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_SRV { MipLevels: u32::MAX, ArraySize: slices, ..Default::default() };
        }
        _ => {
            v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            v.Anonymous.Texture2D = D3D12_TEX2D_SRV { MipLevels: u32::MAX, ..Default::default() };
        }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srgb_typeless_whole_view_follows_the_texture_shape() {
        let mut d = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 7,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let v = whole_view_of(&d, 29);
        assert_eq!(v.Format.0, 29);
        assert_eq!(v.ViewDimension, D3D12_SRV_DIMENSION_TEXTURE2D);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { v.Anonymous.Texture2D.MipLevels }, u32::MAX);
        d.DepthOrArraySize = 6;
        let v = whole_view_of(&d, 28);
        assert_eq!(v.ViewDimension, D3D12_SRV_DIMENSION_TEXTURE2DARRAY);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { v.Anonymous.Texture2DArray.ArraySize }, 6);
        d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        assert_eq!(whole_view_of(&d, 28).ViewDimension, D3D12_SRV_DIMENSION_TEXTURE3D);
    }
}
