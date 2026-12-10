//! Xbox Series shaders to host shaders.
//!
//! An Xbox Series shader is a standard DXBC container ([`dxbc`]). Its `DXIL`
//! part ([`dxil`]) may carry Xbox additions around the LLVM bitcode: an
//! `XDAT` table before it indexing blobs after it, among them `xbop`
//! (compiler options) and the zlib-compressed GFX10 code. The bitcode may use
//! console-only intrinsics, so the GFX10 code is translated in general.

pub mod bvh;
pub mod dxbc;
pub mod dxil;
pub mod emit;
pub mod gfx10;
pub mod io;
pub mod ir;
pub mod native;
pub mod resource;
pub mod spill;
pub mod structure;

/// The version of what the translator makes, part of the key of every
/// cached translation (`victory-gpu`'s `shader_cache`): **bump it with any
/// change that changes the translation of a shader** (its DXIL or what the
/// host binds for it). Changes that do not (speed, diagnostics, tests,
/// shaders that did not translate before) leave it, and every shader
/// translated before is kept across the rebuild. `victory shaders`
/// translates again what an earlier build of the translator cached and says
/// how many came out different: if any did, the bump was due.
/// (2: flat global stores/atomics fence UAVs at `s_barrier`, trustno1 788fe236f.)
/// (3: picked slots read as constant buffers only when marked, ScarlettPort
/// be92523; comparison samplers replace the reduction, Vice-Tay 037c531; wave64 ds_bpermute halves, s_min/s_max SCC, v_fmac accumulator
/// modifiers, saveexec scan, Vice-Tay 9bb7dbf, 3c83a33, 8fe3ccd, 17e3e2c.)
/// (4: addresses with two computed terms are lowered, trustno1 73d9691d9 /
/// 3b8645086, `VICTORY_TWO_TERM_ADDRESSES`.)
/// (5: SCC of signed scalar add/sub, merged ES-GS user data in title memory,
/// lane index in the entry block, ScarlettPort 12c892fd7, ae9ff0de3, 818182917;
/// side effects in whole-wave sections refused, 983c5d233.)
/// (6: POPS collision wave id, f16 inline floats in wave sections, root
/// constants as no base, ScarlettPort 78975dd92; inactive-lane EXEC rules of
/// DPP and ds_swizzle, ae74ee5f4, `VICTORY_DPP_EXEC`.)
/// (7: divergent pixel quad reads guarded, VIctory-NVIDIA c4cc5453d / 42aa872ab,
/// `VICTORY_QUAD_GUARD`; see the shader11 port commits for the rest.)
/// (8: pixel colours held to the console's HDR range, NaN scrub infinity
/// handling, LDS past the allocation dropped: ProjectLeonida/mandy 1411b6ca3,
/// 9c31718bc, b8bd37111, 21633b328; `VICTORY_HDR_CLAMP`,
/// `VICTORY_NAN_SCRUB_INF`, `VICTORY_NAN_SCRUB_STORE_INF`, `VICTORY_LDS_BOUNDS`.)
/// (9: stride bits narrowed to 24 for raw twins' bias in bits 24..27,
/// ProjectLeonida/mandy 1bb188cf5, `VICTORY_TWIN_BIAS`.)
/// (10: a loop a per-lane branch splits is not run by every lane,
/// voidopcode/vilocity c8c9e804e after ProjectLeonida/mandy #2662,
/// `VICTORY_LOOP_LANES`; a later write of an interpolation pair's first half
/// is no read under the same EXEC, voidopcode/vilocity cc50d058c,
/// `VICTORY_PAIR_REWRITE_UNREAD`; the GPU particle emitters from models
/// widened by default on hosts of 32-lane waves, readmet3xt-lab/foxhound
/// 4ec928a61, `VICTORY_WAVE_WIDE`.)
/// (11, one release: walks of the title's ray-tracing structure made host
/// DXR ray queries, edsuuu/VI-BR-PORT eb7978fa1 and 0264232cf,
/// `VICTORY_RT_QUERY`, only with `VICTORY_BVH_BUILDER=1` and
/// `VICTORY_DXR_NATIVE`; the ray-tracing node test, trustno1-coder/
/// VIctory-NVIDIA 0721b910b, 23cd9aa4c, a26579867: `VICTORY_BVH_MISS` inert
/// while the builder runs, a miss that reads nothing, instance and
/// procedural nodes answered all ones; and with the builder only, the
/// ray-tracing forms of ReTerryDavis/ReVIctory d6b7c52d4 and 925ac0a32:
/// `VICTORY_BVH_PAGE_REUSE`, `VICTORY_BVH_ONE_FETCH`,
/// `VICTORY_MEMORY_CLUSTERS`, `VICTORY_MEMORY_SMEM_UNIFORM`,
/// `VICTORY_MEMORY_FAULT_MASK`; the first-lane read within a DispatchX count
/// on 32-lane hosts, fxceless/victory-fork 1320dfd74,
/// `VICTORY_FIRSTLANE_COUNTED`; inactive rays and grown boxes in the node
/// test, raylitebull's XCL f9fd4bfbc, `VICTORY_BVH_INACTIVE`,
/// `VICTORY_BVH_GROW`.)
/// (Also in 11, with the builder only and off unless set: Whiplash-AMD
/// 2026.11.30's `VICTORY_MEMORY_WATERFALL`, `VICTORY_WALK_LIMIT`,
/// `VICTORY_RT_NAN_KEEP`, `VICTORY_BVH_CLONE_BOUND`.)
/// (12: tshadofr/Leila aa1c8154b: legacy multiply-add with flushed sources
/// and one rounding, `VICTORY_LEGACY_MAD`; a null view's size fields read as
/// one texel, `VICTORY_NULL_VIEW_SIZE`; off unless set, the HDR clamp writes
/// a NaN colour as it is, `VICTORY_HDR_NAN_AS_IS=1`; 64-bit integer compares on their dwords,
/// ITzNomadic/VIctory cc7ec2a53, `VICTORY_I64_CMP_DWORDS`.)
/// (13: trustno1-coder/VIctory-NVIDIA 844200e93b: dword scalar and buffer
/// accesses drop the two low address bits, `VICTORY_VMEM_ALIGN4`; 1d5362804a,
/// 04ad99757d: a loop of constant trip count runs it past the stage cap,
/// `VICTORY_LOOP_TRIPS`; 8e53c2c512: shadow rays occluded under
/// `VICTORY_BVH_MISS`, `VICTORY_SHADOW_RAYS_LIT=1` as before; crossducking/
/// RAZDA4A-XEN 60c32be13e: a dot4 with a constant operand byte by byte,
/// signed, `VICTORY_SIGNED_DOT4_IMM`; on RDNA, the legacy multiply-add
/// compares its factors with 0 only where the legacy product can differ,
/// ProjectLeonida/mandy 3c2bfd429.)
/// (14: trustno1-coder/VIctory-NVIDIA 033c372cbb: a packed word written to
/// all four channels is stored as an integer, `VICTORY_PACKED_STORE`.)
/// (15: our RDNA round, each off unless set: M0-relative VGPR access within
/// N registers of its base, `VICTORY_MOVREL_WINDOW=N`; no pixel quad-read
/// guard past branches on alike conditions, `VICTORY_QUAD_GUARD_UNIFORM=1`;
/// `v_rcp` as a division flagged `arcp`, `VICTORY_RCP_ARCP=1`.)
/// (16: `v_mad_u64_u32`'s carry compared on its dwords, Vect/veccnf 03e1d3b,
/// `VICTORY_MAD64_DWORDS`; on AMD RDNA hosts a pixel program's unmarked heap
/// index read once for the wave, ReTerryDavis/ReVIctory 087d7d9 and
/// ggwp/Darner f2fca56f, `VICTORY_HEAP_FIRST_LANE`, and the named programs'
/// indices non-uniform, `VICTORY_HEAP_NONUNIFORM`, and in compute programs a
/// buffer's size query on a handle of its own, ggwp/Darner 99cf2274,
/// `VICTORY_SIZE_HANDLE_APART`.)
/// (17: on a host with 64-lane waves a wave32 pixel or vertex program's own
/// lane number (`v_mbcnt` of all lanes) masked to 0..31, ReTerryDavis/ReVIctory
/// 2fa8ca4, `VICTORY_MBCNT_WAVE32`.)
pub const TRANSLATOR_VERSION: u32 = 17;

pub use dxbc::{Container, FourCC, Part};
pub use dxil::{DxilProgram, ShaderKind, XboxExtras};
pub use native::{
    FspxGraphics, FspxGraphicsParts, FspxParts, HwStage, NativeProgram, ResourceType, RootParam,
    RootType, UsedResource, fspx_container, fspx_graphics, native_programs,
};

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ShaderError {
    #[error("not a DXBC container")]
    NotDxbc,
    #[error("malformed shader: {0}")]
    Malformed(&'static str),
    #[error("GFX10 code at {offset:#x}: {reason}")]
    Isa { offset: usize, reason: &'static str },
    /// Valid code the translator cannot handle yet: an opcode name or a construct.
    #[error("GFX10 code at {offset:#x}: {what} is not supported")]
    Unsupported { offset: usize, what: &'static str },
    /// An `ACCC` (FSPX) resource record whose root type has no user-data
    /// layout we know: the record's index among the metadata's records and
    /// the raw type byte (as `native::RootType::from_raw` numbers them:
    /// 0 root constants, 1 root view, 3 table, 4 fixed sampler, 5 resource
    /// heap, 6 sampler heap).
    #[error("FSPX resource record {record}: root type {raw} ({root}) has no known user-data layout")]
    FspxRootType { record: usize, raw: u8, root: &'static str },
}
