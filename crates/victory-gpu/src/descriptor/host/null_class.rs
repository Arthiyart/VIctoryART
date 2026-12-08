//! The channel class of a null typed unordered view
//! (`VICTORY_NULL_UAV_CLASS`, on by default).
//!
//! When the host cannot make one of the title's unordered views, `null_for`
//! writes a null one in its place; a typed one (of a texture of any
//! dimension, `null_uav_desc`, or a typed buffer view) was always
//! R32_UINT, whatever format the title's view names. Translated shaders
//! read and store float and normalized views through float handles
//! (`victory_shader` image loads and stores, typed buffer reads: component
//! type F32, props `0x409`), and D3D12 wants the view under a handle to be
//! of the handle's channel class, a null one too. GPU-based validation
//! reports the pair ("UAV resource format channel class differs from that
//! expected by shader: Component Type Expected: FLOAT/UNORM/SNORM,
//! Component Type In Descriptor: UINT"): undefined behaviour, a suspect for
//! device losses.
//!
//! With the switch the null is R32_FLOAT where the format of the title's
//! view is float or normalized (depth and typeless formats too, which the
//! host shows shaders as floats), and stays R32_UINT for every other:
//! integer views (signed ones too: the integer handles of translated
//! shaders, atomics, counters and packed stores, are unsigned), a view
//! that names no format, formats no unordered view has (block-compressed,
//! video), and raw or structured buffer views (raw handles, no channels).
//! Only the format moves; never to the title's own format (the host refuses
//! a null view in most of them: typeless, depth, sRGB). R32_FLOAT is, like
//! R32_UINT, a format every host loads and stores through typed unordered
//! views.
//!
//! Exact: a null view reads zeros and drops writes in either format (0.0
//! and 0 are the same bits); only the mismatch goes.
//! `VICTORY_NULL_UAV_CLASS=0`: R32_UINT always, as before.
//!
//! From gamingwithhomie/larp 177e776 (Sanjeev Kumar; in the mirror as
//! dfd23d1, "a null unordered view has float channels where its view has").
//!
//! Its line, once: "null unordered views take the channel class of the
//! title's format (VICTORY_NULL_UAV_CLASS)", and at each doubling of the
//! float nulls made.

use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_UINT};

use super::{View, view_elements};

/// Null typed unordered views made of float channels, since the start.
static FLOAT_NULLS: AtomicU64 = AtomicU64::new(0);

/// Whether a null typed unordered view takes the channel class of the
/// title's format (on unless `VICTORY_NULL_UAV_CLASS=0`).
fn on() -> bool {
    static SAID: std::sync::Once = std::sync::Once::new();
    let on = crate::toggled!("VICTORY_NULL_UAV_CLASS");
    if on {
        SAID.call_once(|| tracing::info!("null unordered views take the channel class of the title's format (VICTORY_NULL_UAV_CLASS)"));
    }
    on
}

/// How a shader takes the channels of a view's format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Channels {
    /// Float and normalized formats (`FLOAT`, `UNORM`, `SNORM`, sRGB),
    /// depth and typeless ones.
    Float,
    /// `UINT`, and the stencil planes.
    Unsigned,
    /// `SINT`.
    Signed,
}

/// The channel class of a view in the title's `format`. Depth formats are
/// read as their colour formats and a typeless format as floats; a stencil
/// plane is unsigned. `None` for no format, and for block-compressed, video
/// and other formats no unordered or buffer view has.
fn channels(format: u32) -> Option<Channels> {
    Some(match crate::resource::pc_format(format) {
        // UINT, then SINT (as `view_kind`), with the stencil planes.
        3 | 7 | 12 | 17 | 22 | 25 | 30 | 36 | 42 | 47 | 50 | 57 | 62 => Channels::Unsigned,
        4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => Channels::Signed,
        // The rest of R32G32B32A32 to A8, R9G9B9E5, B5G6R5 to B8G8R8X8 sRGB,
        // B4G4R4A4 and the console's 10-bit float colours.
        1..=65 | 67 | 85..=93 | 115..=117 => Channels::Float,
        _ => return None,
    })
}

/// The format the title names for unordered view `view`: its
/// description's, or the resource description's for a placed view that
/// names none (word 8 of a resource description). `None` where it names
/// none, and for a raw or structured buffer view (read through raw
/// handles: no channels).
fn unordered_format(view: &View) -> Option<u32> {
    if let Some((stride, raw, _)) = view_elements(view)
        && (stride > 0 || raw)
    {
        return None;
    }
    let format = match view {
        View::Unordered(_, _, Some(desc)) => desc[0],
        View::Placed(true, resource, desc) if desc[0] == 0 => resource[8],
        View::Placed(true, _, desc) => desc[0],
        _ => 0,
    };
    (format != 0).then_some(format)
}

/// The class of `format` as a null view's format: R32_FLOAT for float or
/// normalized channels, R32_UINT for every other and for none.
fn class_format(format: Option<u32>) -> DXGI_FORMAT {
    match format.and_then(channels) {
        Some(Channels::Float) => DXGI_FORMAT_R32_FLOAT,
        _ => DXGI_FORMAT_R32_UINT,
    }
}

/// The format of the null typed unordered view (of a buffer or a texture)
/// standing for `view` (see the module): R32_UINT with the switch off.
pub(super) fn null_uav_format(view: &View) -> DXGI_FORMAT {
    if !on() {
        return DXGI_FORMAT_R32_UINT;
    }
    let format = class_format(unordered_format(view));
    if format == DXGI_FORMAT_R32_FLOAT {
        let n = FLOAT_NULLS.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_power_of_two() && n >= 16 {
            tracing::info!(made = n, "null unordered views of float channels (VICTORY_NULL_UAV_CLASS)");
        }
    }
    format
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An unordered view of the title's: format, dimension, then zeros (a
    /// typed buffer view, or a texture view of mip 0).
    fn unordered(format: u32, dimension: u32) -> View {
        View::Unordered(0, 0, Some([format, dimension, 0, 0, 0, 0, 0, 0, 0, 0]))
    }

    #[test]
    fn a_view_format_has_the_channel_class_shaders_take_it_in() {
        use Channels::{Float, Signed, Unsigned};
        let all = |formats: &[u32], class| {
            for &f in formats {
                assert_eq!(channels(f), class, "format {f}");
            }
        };
        // FLOAT, UNORM, SNORM, sRGB.
        all(&[2, 6, 10, 16, 26, 34, 41, 54, 67, 116, 117], Some(Float));
        all(&[11, 24, 28, 35, 49, 56, 61, 65, 85, 86, 87, 88, 115], Some(Float));
        all(&[13, 31, 37, 51, 58, 63, 29, 91, 93], Some(Float));
        // UINT, then SINT.
        all(&[3, 7, 12, 17, 25, 30, 36, 42, 50, 57, 62], Some(Unsigned));
        all(&[4, 8, 14, 18, 32, 38, 43, 52, 59, 64], Some(Signed));
        // Depth (and the console's 16-bit depth), then stencil planes.
        all(&[20, 21, 40, 45, 46, 55, 118, 119], Some(Float));
        all(&[22, 47, 120], Some(Unsigned));
        // Typeless.
        all(&[1, 5, 9, 15, 19, 23, 27, 33, 39, 44, 48, 53, 60, 90, 92], Some(Float));
        // None, R1, the packed pair, block-compressed, video, past the end.
        all(&[0, 66, 68, 69], None);
        all(&(70..=84).chain(94..=114).chain(121..=300).collect::<Vec<_>>(), None);
    }

    #[test]
    fn the_integer_formats_are_those_the_table_of_strides_marks() {
        use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
        for f in (0..=255).filter(|f| ![22, 47, 120].contains(f)) {
            let marks = match channels(f) {
                Some(Channels::Unsigned) => VIEW_INTEGER,
                Some(Channels::Signed) => VIEW_INTEGER | VIEW_SIGNED,
                _ => 0,
            };
            assert_eq!(super::super::view_kind(&unordered(f, 1)), marks, "format {f}");
        }
    }

    #[test]
    fn a_null_typed_view_is_float_where_its_view_is() {
        // R16G16B16A16_FLOAT 2D, R8G8B8A8_UNORM 3D, R32_TYPELESS 2D array.
        for (f, d) in [(10, 4), (28, 8), (39, 5), (40, 4)] {
            assert_eq!(class_format(unordered_format(&unordered(f, d))), DXGI_FORMAT_R32_FLOAT, "format {f}");
        }
        // R32_UINT, R16_SINT, no format.
        for (f, d) in [(42, 4), (59, 4), (0, 4)] {
            assert_eq!(class_format(unordered_format(&unordered(f, d))), DXGI_FORMAT_R32_UINT, "format {f}");
        }
        // A typed buffer view of floats: float; with no description: none.
        assert_eq!(class_format(unordered_format(&unordered(41, 1))), DXGI_FORMAT_R32_FLOAT);
        assert_eq!(unordered_format(&View::Unordered(0, 0, None)), None);
    }

    #[test]
    fn a_raw_or_structured_buffer_view_has_no_channel_class() {
        // A raw buffer view: R32_TYPELESS, buffer, then (as
        // D3D12_BUFFER_UAV) first element, elements, stride, counter
        // offset, flags (RAW = 1).
        let raw = View::Unordered(0, 0, Some([39, 1, 0, 0, 16, 0, 0, 0, 1, 0]));
        assert_eq!(unordered_format(&raw), None);
        let structured = View::Unordered(0, 0, Some([0, 1, 0, 0, 16, 32, 0, 0, 0, 0]));
        assert_eq!(unordered_format(&structured), None);
    }

    /// On the real device: float nulls of every dimension and of a typed
    /// buffer leave it alive.
    #[test]
    fn float_nulls_are_accepted_by_the_device() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU
        };
        let Some(heap) = super::super::HostHeap::new(false, 4) else {
            return;
        };
        // 1D, 1D array, 2D, 2D array, 3D, a typed buffer of floats.
        for d in [2, 3, 4, 5, 8, 1] {
            super::super::null_for(&unordered(10, d), heap.cpu(0));
        }
        // SAFETY: a plain device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    #[test]
    fn a_placed_view_with_no_format_takes_its_resource_format() {
        let mut resource = [0u32; 14];
        resource[0] = 3; // a 2D texture
        resource[8] = 10; // R16G16B16A16_FLOAT
        let mut desc = [0u32; 16];
        desc[1] = 4;
        assert_eq!(unordered_format(&View::Placed(true, resource, desc)), Some(10));
        desc[0] = 42;
        assert_eq!(unordered_format(&View::Placed(true, resource, desc)), Some(42));
        // A shader view: no unordered format.
        assert_eq!(unordered_format(&View::Placed(false, resource, desc)), None);
    }
}
