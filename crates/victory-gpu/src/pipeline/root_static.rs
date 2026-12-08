//! The title's root constant-buffer and shader-resource views told to the
//! driver as data that does not change while they are set
//! (`VICTORY_ROOT_STATIC=1` or `2`; off by default).
//!
//! From oceanport.site/SpaYco/OceanDrive 4a03cec (SpaYco, GPL-3.0; no
//! switch there, always on): the root descriptors and one-view tables of
//! constant buffers and shader resources are made
//! `DATA_STATIC_WHILE_SET_AT_EXECUTE` instead of `DATA_VOLATILE`; the
//! unordered-access ones stay volatile. With the static flag a driver may
//! read the data once where the view is set (copy a constant buffer into
//! its own constant memory, skip cache invalidations), so the data must not
//! change from the point the view is set on the card's timeline until it is
//! set again.
//!
//! Why `1` is exact: the host sets every root view of a pipeline again at
//! each draw and dispatch (`crate::draw`'s binding: only the root signature
//! itself is kept from one bind to the next), after the barriers held for
//! the list (`crate::host::rec` lets nothing be recorded before a barrier
//! asked earlier). So a view is set, the one draw or dispatch reads it, and
//! the next one sets it again: what other commands (copies at their place,
//! clamps, other pipelines' stores) write between two draws is written
//! before the set, never while the view is set. What could change the data
//! while it is set is the draw itself: a stage of the same pipeline that
//! stores to memory (through any view, a raw address, or an image that may
//! alias it). With `1` only pipelines no stage of which can write
//! (`crate::pipeline::Translated::writes`, true where the code does not
//! decode) get the static flag. Our own views stay volatile whatever the
//! value: the directory of title memory by address and the tables of
//! strides, which the processor changes while lists run.
//!
//! `2`: OceanDrive's rule, every title constant-buffer and shader-resource
//! view static, the pipeline's stores or not. Not exact when a draw reads
//! through such a view what the same draw writes through another (two
//! views of one buffer); for A/B only.
//!
//! The flags are in the root signature, which is in the name a pipeline is
//! stored under in the pipeline library (`library::name` hashes the root
//! signature's blob), so the switch needs no key of its own there; the
//! shaders' translation does not change.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;

/// The switch's value: 0 off, 1 pipelines that write nothing, 2 all.
pub(crate) fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = mode_of(std::env::var("VICTORY_ROOT_STATIC").ok().as_deref());
        if mode > 0 {
            tracing::info!(
                "the title's root constant-buffer and shader-resource views are static while set (VICTORY_ROOT_STATIC={mode}: {})",
                if mode == 1 { "pipelines that write nothing" } else { "all pipelines" }
            );
        }
        mode
    })
}

/// [`mode`] of a setting.
fn mode_of(set: Option<&str>) -> u8 {
    match set.map(str::trim) {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    }
}

/// Whether a pipeline's title views get the static flag, given whether any
/// of its stages can write.
pub(crate) fn pipeline_static(writes: bool) -> bool {
    pipeline_static_in(mode(), writes)
}

fn pipeline_static_in(mode: u8, writes: bool) -> bool {
    match mode {
        1 => !writes,
        2 => true,
        _ => false,
    }
}

/// The flags of a one-view table of the title's: `uav` or not, the
/// pipeline static ([`pipeline_static`]) or not.
pub(crate) fn range_flags(uav: bool, pipeline_static: bool) -> D3D12_DESCRIPTOR_RANGE_FLAGS {
    let data = if !uav && pipeline_static {
        VIEWS[1].fetch_add(1, Relaxed);
        D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
    } else {
        D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE
    };
    D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE | data
}

/// The flags of a root descriptor: `ours` (our own tables: always
/// volatile), `uav` or not, the pipeline static or not.
pub(crate) fn root_flags(ours: bool, uav: bool, pipeline_static: bool) -> D3D12_ROOT_DESCRIPTOR_FLAGS {
    if !ours && !uav && pipeline_static {
        VIEWS[1].fetch_add(1, Relaxed);
        D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
    } else {
        D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE
    }
}

/// Pipelines made with the switch on, and of them static; root views and
/// tables made static.
static PIPELINES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static VIEWS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A pipeline's root signature was laid out ([`mode`] on): counted, and at
/// each power of two of them the line.
pub(crate) fn made(pipeline_static: bool) {
    if mode() == 0 {
        return;
    }
    let all = PIPELINES[0].fetch_add(1, Relaxed) + 1;
    if pipeline_static {
        PIPELINES[1].fetch_add(1, Relaxed);
    }
    if all.is_power_of_two() {
        tracing::info!(
            "root views static while set (VICTORY_ROOT_STATIC={}): {} of {all} pipelines made so far static, {} root views or one-view tables static",
            mode(),
            PIPELINES[1].load(Relaxed),
            VIEWS[1].load(Relaxed),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_static_modes() {
        assert_eq!(mode_of(None), 0);
        assert_eq!(mode_of(Some("0")), 0);
        assert_eq!(mode_of(Some(" 1 ")), 1);
        assert_eq!(mode_of(Some("2")), 2);
        assert_eq!(mode_of(Some("yes")), 0);
    }

    #[test]
    fn root_static_only_pipelines_that_write_nothing_at_1() {
        assert!(!pipeline_static_in(0, false));
        assert!(pipeline_static_in(1, false));
        assert!(!pipeline_static_in(1, true));
        assert!(pipeline_static_in(2, true));
    }

    /// The runtime takes the flags as the switch gives them: a root view
    /// and a one-view table (descriptors volatile) of shader resources
    /// static while set, beside a volatile unordered-access view.
    #[test]
    fn root_static_signature_serializes() {
        let range = D3D12_DESCRIPTOR_RANGE1 {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: 1,
            BaseShaderRegister: 1,
            RegisterSpace: 0,
            Flags: range_flags(false, true),
            OffsetInDescriptorsFromTableStart: 0,
        };
        let root = |kind, register, flags| D3D12_ROOT_PARAMETER1 {
            ParameterType: kind,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 { ShaderRegister: register, RegisterSpace: 0, Flags: flags },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let params = [
            root(D3D12_ROOT_PARAMETER_TYPE_SRV, 0, root_flags(false, false, true)),
            root(D3D12_ROOT_PARAMETER_TYPE_CBV, 0, root_flags(false, false, true)),
            root(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, root_flags(false, true, true)),
            D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 { NumDescriptorRanges: 1, pDescriptorRanges: &range },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                    NumParameters: params.len() as u32,
                    pParameters: params.as_ptr(),
                    NumStaticSamplers: 0,
                    pStaticSamplers: std::ptr::null(),
                    Flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED,
                },
            },
        };
        let mut blob = None;
        let mut error = None;
        // SAFETY: the description points at live arrays.
        let made = unsafe { D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)) };
        assert!(made.is_ok() && blob.is_some(), "{made:?}");
    }

    #[test]
    fn root_static_leaves_unordered_access_and_ours_volatile() {
        assert_eq!(root_flags(false, true, true), D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE);
        assert_eq!(root_flags(true, false, true), D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE);
        assert_eq!(root_flags(false, false, false), D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE);
        assert_eq!(root_flags(false, false, true), D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE);
        let volatile = D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE;
        assert_eq!(range_flags(true, true), volatile);
        assert_eq!(range_flags(false, false), volatile);
        assert_eq!(
            range_flags(false, true),
            D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
        );
    }
}
