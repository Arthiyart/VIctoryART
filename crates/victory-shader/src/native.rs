//! Native GFX10 programs that the console compiler stores in a `DXIL` part.
//!
//! An `XDAT` index after the program header lists blobs stored around the
//! bitcode; one or more of them hold native programs, zlib-packed (a vertex
//! shader can carry two: compiled for use with and without a geometry
//! shader). Layout as observed in shipped titles (index offsets are relative
//! to the part data):
//!
//! ```text
//! +0x18 "XDAT"  u32 entry count, u32 (0x24 seen), then per entry:
//!               u32 kind, u32 offset, u32 size
//! kind 0x0d     "XBCH" u32 version (3), u64 packed size, u64 unpacked size,
//!               zlib stream
//! unpacked      "FSSM" u32 version (0x101), u64 payload size, payload
//! payload +0x00 u64 graphics slot count (6)
//!         +0x08 u64 record offsets: LS HS ES GS VS PS (0x08..0x30),
//!               mesh 0x48, compute 0x60; unused ones are 0xDEADBEEF_DEADBEEF
//! record  +0x00 u64 code offset, +0x08 u64 code size (payload-relative),
//!         +0x14 u32 flags: bit 5 wave32 (else wave64)
//!         +0x28 u64 root layout table, +0x30 u64 used-resource table
//!               (payload-relative), +0x38 u32 and +0x3c u32 their counts
//!         +0x50 u32 bits 0-9 VGPRs used, bits 20-27 SGPRs used
//! layout  20 B: u32 root type, u32 table offset (dwords), u32 user SGPRs,
//!               u32 base register, u8 first user-data dword, u8 root slot,
//!               u16 0
//! used    20 B: u8 resource type, u8 root type, u16 0, u32 table offset
//!               (dwords), u32 lower bound, u32 stride, u8 descriptor
//!               dwords, u8 first user-data dword, u8 root slot, u8 0
//! ```
//!
//! Stage data follows the record; offsets from its end (E = record + 0x54):
//!
//! ```text
//! PS  E+0x24  32 inputs of 8 B: u8 usage, u8 signature row, u8 channel
//!             mask, u8 attribute (v_interp `attr`), u8 default, u8 second
//!             row (of a packed pair), u8 parameter slot, u8 flags (bit 0
//!             flat, 1 linear, 3 fp16, 4 fp16 packed); E+0x124 u32 count
//!     E+0x134 u32 SPI_PS_INPUT_ADDR, E+0x138 u32 DB_SHADER_CONTROL
//!     E+0x148 u32 export patch size (dwords), E+0x14c 8 patches, one per
//!             MRT: u32 code offset (dwords, -1 none), then the export code
//!             for each color format in 10 slots of 10 dwords (ZERO, 32_R,
//!             32_GR, 32_AR, FP16, UNORM16, SNORM16, UINT16, SINT16, 32_ABGR)
//! VS  E+0x24  32 inputs of 5 B: u8 usage, u8 row, u8 channel mask, u8 VGPR
//!             of channel 0 (channel k in VGPR + k), u8 highest channel;
//!             E+0xc4 u32 count
//!     E+0xc8  32 outputs of 6 B: u8 usage, u8 row, u8 parameter (`exp
//!             param<n>`), u8 row again, u8 slot, u8 flags (bit 0 fp16,
//!             bit 1 two fp16 values per dword); E+0x188 u32 count
//! CS  E+0x24  u32 COMPUTE_PGM_RSRC2, E+0x28 u32 x3 thread-group size
//! MS  E+0xc8  outputs as VS, E+0x188 count; the param byte's bit 7 marks a
//!             per-primitive output (`PSG1` row); the 3 bytes more are the
//!             second row of a packed pair, a slot, flags (bit 0 fp16, bit 1
//!             two fp16 elements packed)
//!     E+0x18c u32 SPI_VS_OUT_CONFIG, SPI_SHADER_POS_FORMAT,
//!             PA_CL_VS_OUT_CNTL, VGT_STRMOUT_CONFIG, SPI_SHADER_PGM_RSRC2_GS,
//!             VGT_GS_OUT_PRIM_TYPE, VGT_GS_INSTANCE_CNT, SPI_SHADER_IDX_FORMAT
//!     E+0x448 u16 thread-group size in lanes, u16 maximum vertices,
//!             u16 maximum primitives, u8 user SGPRs, u8 output topology
//!             (2 triangles); code follows at E+0x45c
//! record +0x4c u32 LDS bytes (`lds_byte_size`; mesh programs read it here)
//! ```
//!
//! Rows are registers of the container's signature parts (`ISG1`, `OSG1`).
//! Merged stages keep their stage data in another layout (not read).
//!
//! Kind 0x0c holds the same `FSSM` blob unpacked.
//! Other kinds seen: 0x07 program header + bitcode (or a stub when stripped),
//! 0x0a `xbop` (compiler options), 0x0e a table not decoded yet, 0x10 and
//! 0x12 16-byte blobs (0x10 is the shader hash).
//! Unknown versions are rejected so a format change shows up as an error.

use crate::ShaderError::{self, Malformed};
use crate::dxbc::{u32_at, u64_at};

mod graphics;
pub use graphics::{
    FETCH_SEMANTIC, FspxGraphics, FspxGraphicsParts, GraphicsRegisters, HostInput, InputElement,
    PipelineMeta, fspx_graphics,
};

const XDAT_OFFSET: usize = 0x18;
const MAX_XDAT_ENTRIES: usize = 64;
const KIND_NATIVE: u32 = 0x0d;
/// The same `FSSM` blob stored as is, without the `XBCH` wrapper (the
/// executable's own debug-text shaders carry it so).
const KIND_NATIVE_RAW: u32 = 0x0c;
const XBCH_VERSION: u32 = 3;
const XBCH_HEADER: usize = 0x18;
const FSSM_VERSION: u32 = 0x101;
const FSSM_HEADER: usize = 0x10;
const GRAPHICS_SLOT_COUNT: u64 = 6;
/// Where each stage's record offset sits in the FSSM payload.
const SLOTS: [(HwStage, usize); 8] = [
    (HwStage::Ls, 0x08),
    (HwStage::Hs, 0x10),
    (HwStage::Es, 0x18),
    (HwStage::Gs, 0x20),
    (HwStage::Vs, 0x28),
    (HwStage::Ps, 0x30),
    (HwStage::Ms, 0x48),
    (HwStage::Cs, 0x60),
];
const ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
const RECORD_SIZE: u64 = 0x54;
const RECORD_FLAGS: usize = 0x14;
const FLAG_WAVE32: u32 = 1 << 5;
const RECORD_REGS: usize = 0x50;
const RECORD_LAYOUT: usize = 0x28;
const RECORD_USED: usize = 0x30;
const RECORD_COUNTS: usize = 0x38;
const ENTRY_SIZE: u64 = 20;
const MAX_SEMANTICS: u32 = 32;
const PS_INPUTS: usize = 0x24;
const PS_INPUT_COUNT: usize = 0x124;
const PS_INPUT_ADDR: usize = 0x134;
const PS_DB_SHADER_CONTROL: usize = 0x138;
const PS_PATCH_SIZE: usize = 0x148;
const PS_PATCHES: usize = 0x14c;
const PATCH_SLOT_DWORDS: usize = 10;
/// The variant that exports every channel as a raw 32-bit value.
const PATCH_FULL: usize = 9;
const PATCH_BYTES: usize = 4 + 10 * PATCH_SLOT_DWORDS * 4;
const MRTS: usize = 8;
const VS_INPUTS: usize = 0x24;
const VS_INPUT_COUNT: usize = 0xc4;
const VS_OUTPUTS: usize = 0xc8;
const VS_OUTPUT_COUNT: usize = 0x188;
const CS_RSRC2: usize = 0x24;
const CS_THREADS: usize = 0x28;
const RECORD_LDS: usize = 0x4c;
const MS_CLIP_CNTL: usize = 0x194;
const MS_INFO: usize = 0x448;
const FSPX_VERSION: u32 = 1;
const FSPX_HEADER: usize = 0x10;
const FSPX_PACKET: u32 = 0;
const FSPX_CODE: u32 = 6;
const FSPX_METADATA: u32 = 7;
const PACKET_THREADS: usize = 0x0c;
const PACKET_FLAGS: usize = 0x12;
const PACKET_WAVE32: u16 = 1 << 4;
const PACKET_RSRC1: usize = 0x14;
const PACKET_RSRC2: usize = 0x18;
const FSPX_RECORDS: usize = 0x18;
const FSPX_RECORD: usize = 32;
/// Unpacked blobs are a few KiB; refuse to allocate for absurd sizes.
const MAX_UNPACKED: u64 = 16 << 20;

/// Hardware shader stage a native program runs as.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HwStage {
    Ls,
    Hs,
    Es,
    Gs,
    Vs,
    Ps,
    /// Mesh shader.
    Ms,
    Cs,
}

impl HwStage {
    /// The SGPR holding user-data dword `index`: merged stages (and mesh
    /// shaders, which run as one) have 8 system SGPRs first.
    pub fn user_sgpr(self, index: u8) -> u8 {
        match self {
            HwStage::Ls | HwStage::Hs | HwStage::Es | HwStage::Gs | HwStage::Ms => index + 8,
            HwStage::Vs | HwStage::Ps | HwStage::Cs => index,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeProgram {
    pub stage: HwStage,
    /// Runs as 64 lanes per wave (else 32); sizes lane masks.
    pub wave64: bool,
    /// VGPRs the program uses (v0 up to this), the bound of indexed access.
    pub vgprs: u16,
    /// Where the root signature's parameters arrive (user SGPRs).
    pub layout: Vec<RootParam>,
    /// The descriptors the program reads, by root parameter.
    pub used: Vec<UsedResource>,
    pub io: StageIo,
    /// GFX10 machine code, as stored.
    pub code: Vec<u8>,
}

impl NativeProgram {
    /// The code with each render target's export patched for its full
    /// 32-bit format, so exports carry the shader's values unconverted (as
    /// the console does at pipeline creation for that format).
    pub fn patched_code(&self) -> Vec<u8> {
        let mut code = self.code.clone();
        if let StageIo::Ps { patches, .. } = &self.io {
            for p in patches {
                let at = p.offset as usize * 4;
                for (i, word) in p.code.iter().enumerate() {
                    code[at + 4 * i..at + 4 * i + 4].copy_from_slice(&word.to_le_bytes());
                }
            }
        }
        code
    }
}

/// What a semantic is, as the stage data names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Usage {
    Generic,
    ClipDistance,
    Other(u8),
}

impl Usage {
    fn from_raw(raw: u8) -> Self {
        match raw {
            6 => Usage::Generic,
            7 => Usage::ClipDistance,
            n => Usage::Other(n),
        }
    }
}

/// A pixel shader input: what `v_interp` of attribute `attr` reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PsInput {
    pub usage: Usage,
    /// Register in the input signature.
    pub row: u8,
    pub mask: u8,
    pub attr: u8,
    pub flat: bool,
    pub fp16: bool,
    /// Two 16-bit values per dword ([`VsOutput::pack2`]); `row2` is the
    /// second element's register.
    pub pack2: bool,
    pub row2: u8,
}

/// A vertex attribute the fetch shader loads: channel k into VGPR `vgpr + k`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VsInput {
    pub usage: Usage,
    pub row: u8,
    pub mask: u8,
    pub vgpr: u8,
}

/// What `exp param<param>` of a vertex shader writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VsOutput {
    pub usage: Usage,
    /// Register in the output signature.
    pub row: u8,
    pub param: u8,
    /// 16-bit values, one per dword (low half) unless `pack2`: then two per
    /// dword, channel c of this row in dword c / 2 (odd channels in the
    /// high half), then a second 16-bit row from the next whole dword (the
    /// next 16-bit row of the signature no entry names).
    pub fp16: bool,
    pub pack2: bool,
}

/// The export code of one render target for its full 32-bit format.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportPatch {
    pub mrt: u8,
    /// Where it goes in the code, in dwords.
    pub offset: u32,
    pub code: Vec<u32>,
}

/// Inputs and outputs, for the stages whose stage data is read.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum StageIo {
    #[default]
    None,
    Vs {
        inputs: Vec<VsInput>,
        outputs: Vec<VsOutput>,
    },
    Ps {
        inputs: Vec<PsInput>,
        /// `SPI_PS_INPUT_ADDR`: which system values arrive in VGPRs.
        input_addr: u32,
        /// `DB_SHADER_CONTROL`: depth export, kill.
        db_shader_control: u32,
        patches: Vec<ExportPatch>,
    },
    Cs(ComputeIo),
    Ms(MeshIo),
}

/// A mesh program's outputs and limits. It runs as one hardware NGG stage:
/// lane n of the group (`threads` lanes) exports vertex n (`exp pos`,
/// `exp param`) and primitive n (`exp prim`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshIo {
    /// `exp param<n>` targets; `param` bit 7 set: a per-primitive output,
    /// `row` then a row of the primitive signature (`PSG1`).
    pub outputs: Vec<VsOutput>,
    /// `PA_CL_VS_OUT_CNTL`: which clip and cull distances `pos1+` carry.
    pub clip_cntl: u32,
    /// Thread-group size in lanes (the HLSL group rounded up to waves).
    pub threads: u32,
    pub max_vertices: u32,
    pub max_primitives: u32,
    /// 1 lines, 2 triangles.
    pub topology: u8,
    pub lds_bytes: u32,
}

/// A compute program's dispatch settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComputeIo {
    /// `COMPUTE_PGM_RSRC2`: user SGPRs, which system SGPRs and VGPRs
    /// follow them, LDS size.
    pub rsrc2: u32,
    /// Thread-group size (`numthreads`).
    pub threads: [u32; 3],
}

impl ComputeIo {
    /// User SGPRs before the system ones.
    pub fn user_sgprs(&self) -> u8 {
        (self.rsrc2 >> 1 & 0x1F) as u8
    }

    /// The SGPR of each enabled thread-group id component, in order after
    /// the user SGPRs, then the thread-group info SGPR if enabled.
    pub fn system_sgprs(&self) -> ([Option<u8>; 3], Option<u8>) {
        let mut next = self.user_sgprs();
        let mut take = |bit: u32| {
            (self.rsrc2 >> bit & 1 != 0).then(|| {
                next += 1;
                next - 1
            })
        };
        let ids = [take(7), take(8), take(9)];
        (ids, take(10))
    }

    /// SGPRs the hardware initializes: the user SGPRs, the enabled system
    /// ones, then the scratch wave offset when scratch is enabled (bit 0).
    /// The ones above hold whatever the previous wave left.
    pub fn initialized_sgprs(&self) -> u8 {
        let (ids, info) = self.system_sgprs();
        let end = ids.into_iter().chain([info]).flatten().map(|s| s + 1).max();
        end.unwrap_or(0).max(self.user_sgprs()) + (self.rsrc2 & 1) as u8
    }

    /// Thread id components in v0, v1, v2 (1 to 3).
    pub fn thread_id_vgprs(&self) -> u8 {
        (self.rsrc2 >> 11 & 3) as u8 + 1
    }

    /// LDS bytes per thread group (512-byte granules).
    pub fn lds_bytes(&self) -> u32 {
        (self.rsrc2 >> 15 & 0x1FF) * 512
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RootType {
    Constants,
    /// A 64-bit buffer address.
    Descriptor,
    /// The 32-bit heap address of a descriptor table range.
    Table,
    /// A sampler the root signature fixes.
    ImmediateSampler,
    /// The 32-bit address of the CBV/SRV/UAV heap (SM 6.6 dynamic resources).
    ResourceHeap,
    /// The 32-bit address of the sampler heap.
    SamplerHeap,
    Other(u32),
}

impl RootType {
    fn from_raw(raw: u32) -> Self {
        match raw {
            0 => RootType::Constants,
            1 => RootType::Descriptor,
            3 => RootType::Table,
            4 => RootType::ImmediateSampler,
            5 => RootType::ResourceHeap,
            6 => RootType::SamplerHeap,
            n => RootType::Other(n),
        }
    }
}

/// One root parameter (or table range) and the user SGPRs holding it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RootParam {
    pub root: RootType,
    /// Of the range within its table.
    pub table_offset_dwords: u32,
    /// User SGPRs from `user_data` on.
    pub sgprs: u32,
    /// Shader register of the first descriptor (`b`/`t`/`u`/`s` number).
    pub base_register: u32,
    /// First user-data dword ([`HwStage::user_sgpr`]).
    pub user_data: u8,
    /// Index of the parameter in the root signature.
    pub slot: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResourceType {
    Srv,
    Sampler,
    Cbv,
    Uav,
    Other(u8),
}

/// A descriptor range the program reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UsedResource {
    pub kind: ResourceType,
    pub root: RootType,
    pub table_offset_dwords: u32,
    /// Shader register of the first descriptor read.
    pub lower_bound: u32,
    pub stride: u32,
    /// Size of the descriptor (4 or 8).
    pub dwords: u8,
    pub user_data: u8,
    pub slot: u8,
}

/// The native programs in a `DXIL` part's data, or in an `ACCC` part's
/// ([`fspx_program`]); empty for the PC layout.
pub fn native_programs(part: &[u8]) -> Result<Vec<NativeProgram>, ShaderError> {
    if part.starts_with(b"FSPX") {
        return Ok(vec![fspx_program(part)?]);
    }
    if part.get(XDAT_OFFSET..XDAT_OFFSET + 4) != Some(b"XDAT") {
        return Ok(Vec::new());
    }
    let count = u32_at(part, XDAT_OFFSET + 4)? as usize;
    if count > MAX_XDAT_ENTRIES {
        return Err(Malformed("implausible XDAT entry count"));
    }
    let mut out = Vec::new();
    for i in 0..count {
        let at = XDAT_OFFSET + 12 + 12 * i;
        let kind = u32_at(part, at)?;
        if kind != KIND_NATIVE && kind != KIND_NATIVE_RAW {
            continue;
        }
        let offset = u32_at(part, at + 4)?.into();
        let size = u32_at(part, at + 8)?.into();
        let blob = bytes(part, offset, size).ok_or(Malformed("XDAT entry out of bounds"))?;
        if kind == KIND_NATIVE_RAW {
            out.extend(programs(blob)?);
        } else {
            out.extend(programs(&unpack(blob)?)?);
        }
    }
    Ok(out)
}

/// The four FSPX entries `DeserializeComputePipelineStateX` (device method
/// 0x218) is handed: the pipeline registers (kind 0), the pipeline metadata
/// (kind 1), the GFX10 code (kind 6) and the program metadata (kind 7), in
/// that order. The AMD upscaler fills the description from an `ACCC`
/// part's entries of those kinds (`amd_fidelityfx_upscaler_xbox.dll`,
/// around file offset 0x4ad9).
pub struct FspxParts<'a> {
    pub packet: &'a [u8],
    pub pipeline_metadata: &'a [u8],
    pub code: &'a [u8],
    pub program_metadata: &'a [u8],
}

/// A container with one `ACCC` part holding `parts` as an FSPX blob, laid
/// out as [`fspx_program`] reads it: what the title would have shipped
/// before taking it apart, so that the usual container path translates it.
/// Checks what [`fspx_program`] checks (the program metadata's code size)
/// and that the program parses.
pub fn fspx_container(parts: &FspxParts<'_>) -> Result<Vec<u8>, ShaderError> {
    const KINDS: [u32; 4] = [FSPX_PACKET, 1, FSPX_CODE, FSPX_METADATA];
    let blobs = [
        parts.packet,
        parts.pipeline_metadata,
        parts.code,
        parts.program_metadata,
    ];
    let table = FSPX_HEADER + 16 * KINDS.len();
    let total = table + blobs.iter().map(|b| b.len().next_multiple_of(4)).sum::<usize>();
    let total32 = u32::try_from(total).map_err(|_| Malformed("FSPX blob too large"))?;
    let mut fspx = Vec::with_capacity(total);
    fspx.extend_from_slice(b"FSPX");
    fspx.extend_from_slice(&FSPX_VERSION.to_le_bytes());
    fspx.extend_from_slice(&(KINDS.len() as u32).to_le_bytes());
    fspx.extend_from_slice(&total32.to_le_bytes());
    let mut offset = table;
    for (kind, blob) in KINDS.iter().zip(&blobs) {
        fspx.extend_from_slice(&kind.to_le_bytes());
        fspx.extend_from_slice(&(offset as u32).to_le_bytes());
        fspx.extend_from_slice(&(blob.len() as u32).to_le_bytes());
        fspx.extend_from_slice(&0u32.to_le_bytes());
        offset += blob.len().next_multiple_of(4);
    }
    for blob in blobs {
        fspx.extend_from_slice(blob);
        fspx.resize(fspx.len().next_multiple_of(4), 0);
    }
    fspx_program(&fspx)?;
    Ok(crate::emit::build_container(&[(b"ACCC", &fspx)]))
}

/// The compute program of an `ACCC` part, which a container carries in place
/// of `DXIL` when another compiler made the native code (the AMD
/// FidelityFX upscaler's shaders). Layout as observed (offsets from "FSPX"):
///
/// ```text
/// +0x00 "FSPX" u32 version (1), u32 entry count, u32 size; entries of 16 B
///       from +0x10: u32 kind, u32 offset, u32 size, u32 0
/// kind 0  pipeline registers, 0x1c B: +0x0c u16 x3 thread-group size,
///         +0x12 u16 flags (bit 4 wave32), +0x14 COMPUTE_PGM_RSRC1,
///         +0x18 COMPUTE_PGM_RSRC2
/// kind 1  pipeline metadata (a hash); kind 6 the GFX10 code
/// kind 7  program metadata: u32 0x403, u32 size - 0x14, u32 code dwords,
///         u64 0, u8 0x40, u8 first user-data dword, u8 count of 0x41
///         records, u8 0; then 32-byte records from +0x18, each a u32 tag:
///   0x41  a resource the code reads: u8 resource type (as FSSM's used
///         entries), u8 root type, u16 0, u32 table offset (dwords), u32
///         register, u32 view dimension (1 buffer, 4 2D, 0 root view),
///         u8 descriptor dwords, u8 user-data dword, u8 root slot, u8 0,
///         u32 -1, u32 0; the user-data dword is the first user SGPR
///         (absolute: the AMD upscaler's start at s4, the header's first
///         user-data dword); root types taken: table (1 user SGPR), root
///         view (2), fixed sampler (none), resource or sampler heap (1),
///         root constants (up to the next parameter's first SGPR, or to
///         COMPUTE_PGM_RSRC2.USER_SGPR); others are refused (`FspxRootType`)
///   0x42  a view declaration: u32 0, u8 1, u8 class (0 SRV, 1 UAV),
///         u8 resource kind (DXIL's), u8 0, u32 register
///   0x43  the shader hash (16 B); the last record
/// ```
pub fn fspx_program(part: &[u8]) -> Result<NativeProgram, ShaderError> {
    if u32_at(part, 4)? != FSPX_VERSION {
        return Err(Malformed("unknown FSPX version"));
    }
    let count = u32_at(part, 8)? as usize;
    if count > MAX_XDAT_ENTRIES {
        return Err(Malformed("implausible FSPX entry count"));
    }
    let entry = |kind: u32| -> Result<&[u8], ShaderError> {
        for i in 0..count {
            let at = FSPX_HEADER + 16 * i;
            if u32_at(part, at)? == kind {
                let (offset, size) = (u32_at(part, at + 4)?, u32_at(part, at + 8)?);
                return bytes(part, offset.into(), size.into())
                    .ok_or(Malformed("FSPX entry out of bounds"));
            }
        }
        Err(Malformed("FSPX entry missing"))
    };
    let packet = entry(FSPX_PACKET)?;
    let code = entry(FSPX_CODE)?;
    let meta = entry(FSPX_METADATA)?;
    // A graphics stage put together by `graphics::fspx_graphics`.
    if let Ok(stage) = entry(graphics::FSPX_STAGE) {
        return graphics::fspx_graphics_program(stage, code, meta);
    }
    if u32_at(meta, 8)? as usize * 4 != code.len() {
        return Err(Malformed("FSPX code size disagrees"));
    }
    let wave64 = u16_at(packet, PACKET_FLAGS)? & PACKET_WAVE32 == 0;
    // VGPRs in granules of 4 (wave64) or 8 (wave32).
    let granules = (u32_at(packet, PACKET_RSRC1)? & 0x3F) + 1;
    let vgprs = (granules * if wave64 { 4 } else { 8 }).min(256) as u16;
    let threads = |i: usize| u16_at(packet, PACKET_THREADS + 2 * i).map(u32::from);
    let rsrc2 = u32_at(packet, PACKET_RSRC2)?;
    let user_sgprs = ComputeIo { rsrc2, threads: [0; 3] }.user_sgprs();
    // The header's first user-data dword (see the heaps in [`fspx_resources`]).
    let first = meta.get(0x15).copied().unwrap_or(0) & 0x3F;
    let (layout, used) = fspx_resources(meta, FSPX_RECORDS, first, user_sgprs, false)?;
    Ok(NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs,
        layout,
        used,
        io: StageIo::Cs(ComputeIo {
            rsrc2,
            threads: [threads(0)?, threads(1)?, threads(2)?],
        }),
        code: code.to_vec(),
    })
}

/// The root parameters and resources of FSPX program metadata: 32-byte
/// records from `records_at` (see [`fspx_program`]), `first` the header's
/// first user-data dword, `user_sgprs` the stage's user SGPR count. With
/// `heaps_on_top` (graphics stages) the descriptor heaps are the last two
/// user SGPRs, when there is room for them.
fn fspx_resources(
    meta: &[u8],
    records_at: usize,
    first: u8,
    user_sgprs: u8,
    heaps_on_top: bool,
) -> Result<(Vec<RootParam>, Vec<UsedResource>), ShaderError> {
    // (record index, the resource, its user SGPRs or `None` for root
    // constants, sized once every record is known)
    let mut found: Vec<(usize, UsedResource, Option<u32>)> = Vec::new();
    for (record, e) in meta
        .get(records_at..)
        .unwrap_or(&[])
        .as_chunks::<FSPX_RECORD>()
        .0
        .iter()
        .enumerate()
    {
        match e[0] {
            0x41 => {}
            0x42 => continue,
            0x43 => break,
            _ => return Err(Malformed("unknown FSPX metadata record")),
        }
        let root = RootType::from_raw(e[5].into());
        let u = UsedResource {
            kind: match e[4] {
                0 => ResourceType::Srv,
                1 => ResourceType::Sampler,
                2 => ResourceType::Cbv,
                3 => ResourceType::Uav,
                n => ResourceType::Other(n),
            },
            root,
            table_offset_dwords: le32(e, 8),
            lower_bound: le32(e, 12),
            stride: 0,
            dwords: e[20],
            user_data: e[21],
            slot: e[22],
        };
        let sgprs = match root {
            RootType::Table => Some(1),
            RootType::Descriptor => Some(2),
            // The code holds its words; no user data.
            RootType::ImmediateSampler => Some(0),
            // The 32-bit heap address, one user SGPR, as in FSSM layouts
            // (SM 6.6 dynamic resources: `ResourceDescriptorHeap[i]`).
            RootType::ResourceHeap | RootType::SamplerHeap => Some(1),
            // Root constants: sized below, from where the next parameter's
            // user data begins (or where the user SGPRs end).
            RootType::Constants => None,
            RootType::Other(_) => {
                return Err(ShaderError::FspxRootType {
                    record,
                    raw: e[5],
                    root: "unknown",
                });
            }
        };
        found.push((record, u, sgprs));
    }
    // Every parameter's first user SGPR, for sizing root constants.
    let starts: Vec<u8> = found
        .iter()
        .filter(|(_, _, s)| *s != Some(0))
        .map(|(_, u, _)| u.user_data)
        .collect();
    // Where the descriptor heaps' addresses begin. Compute programs: after
    // the parameters (below). Graphics programs (`heaps_on_top`): the last
    // two user SGPRs, when there is room for them past the last parameter's
    // first SGPR; root constants end before them. The title's pixel
    // programs with 12 user SGPRs read a table at s8, b500 constant 0 at s9
    // and the sampler heap at s11 (s10 never), its vertex programs of the
    // same pipelines only the table at s8; with 9 or 10 user SGPRs no heap.
    let heap_base = match starts.iter().max() {
        Some(&last) if heaps_on_top && user_sgprs >= 2 && user_sgprs - 2 > last => u32::from(user_sgprs - 2),
        None if heaps_on_top && user_sgprs >= 2 + first => u32::from(user_sgprs - 2),
        _ => u32::from(user_sgprs),
    };
    let mut layout: Vec<RootParam> = Vec::new();
    let mut used = Vec::new();
    for (record, u, sgprs) in found {
        let sgprs = match sgprs {
            Some(n) => n,
            // The root signature's parameters sit in user SGPRs in their
            // order, the constants' dwords one per SGPR: they reach at most
            // up to the next parameter the code reads, or to the last user
            // SGPR (COMPUTE_PGM_RSRC2.USER_SGPR); and no further than the
            // record's dword count (its "descriptor dwords" byte: 2 for a
            // root view, the constants' count here: the title's b500
            // constants say 4, with a fifth user SGPR after them that is no
            // constant, see the heaps below).
            None => {
                let end = starts
                    .iter()
                    .copied()
                    .filter(|&s| s > u.user_data)
                    .min()
                    .unwrap_or(heap_base as u8);
                if end <= u.user_data {
                    return Err(ShaderError::FspxRootType {
                        record,
                        raw: 0,
                        root: "root constants past the user SGPRs",
                    });
                }
                let gap = u32::from(end - u.user_data);
                if u.dwords > 0 { gap.min(u32::from(u.dwords)) } else { gap }
            }
        };
        // One parameter per first user SGPR: a table has a record per range
        // the code reads. (Not one per root slot: the heaps are no root
        // parameter, and their records' slot can be a table's.)
        if sgprs > 0 && !layout.iter().any(|p| p.user_data == u.user_data) {
            layout.push(RootParam {
                root: u.root,
                table_offset_dwords: 0,
                sgprs,
                base_register: u.lower_bound,
                user_data: u.user_data,
                slot: u.slot,
            });
        }
        used.push(u);
    }
    // User SGPRs past the root parameters that no record names: the
    // descriptor heaps' addresses (SM 6.6 `ResourceDescriptorHeap[i]`, then
    // `SamplerDescriptorHeap[i]`), which only get a record when an index is
    // known. The title's programs load descriptors at such an SGPR plus a
    // root constant times 32 (05439dea5edd923a: `s_load_dwordx4 s[20:23],
    // s[10:11], s9`, s9 = constant dword 3 << 5, s10 after constants
    // s6..s9). Those before the header's first user-data dword are the
    // driver's, never read as parameters.
    // (Bit 7 of the byte is a flag of its own: 0x84 in 05439dea5edd923a,
    // whose parameters begin at s4 too.)
    let mut heaps = [RootType::ResourceHeap, RootType::SamplerHeap].into_iter();
    let end = layout.iter().map(|p| u32::from(p.user_data) + p.sgprs).max().unwrap_or(u32::from(first));
    let from = if heaps_on_top { heap_base } else { end.max(u32::from(first)) };
    for sgpr in from..u32::from(user_sgprs) {
        let covered = layout
            .iter()
            .any(|p| (u32::from(p.user_data)..u32::from(p.user_data) + p.sgprs).contains(&sgpr));
        if covered {
            continue;
        }
        let Some(root) = heaps.next() else { break };
        layout.push(RootParam {
            root,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: sgpr as u8,
            slot: u8::MAX,
        });
    }
    Ok((layout, used))
}

fn u16_at(data: &[u8], at: usize) -> Result<u16, ShaderError> {
    data.get(at..at + 2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .ok_or(Malformed("FSPX data out of bounds"))
}

fn unpack(blob: &[u8]) -> Result<Vec<u8>, ShaderError> {
    if blob.get(0..4) != Some(b"XBCH") {
        return Err(Malformed("native blob lacks XBCH magic"));
    }
    if u32_at(blob, 4)? != XBCH_VERSION {
        return Err(Malformed("unknown XBCH version"));
    }
    let packed = u64_at(blob, 8)?;
    let unpacked = u64_at(blob, 16)?;
    if unpacked > MAX_UNPACKED {
        return Err(Malformed("implausible XBCH unpacked size"));
    }
    let stream =
        bytes(blob, XBCH_HEADER as u64, packed).ok_or(Malformed("XBCH stream out of bounds"))?;
    let out = inflate_zlib_exact(stream, unpacked as usize)
        .ok_or(Malformed("XBCH stream does not inflate to its stated size"))?;
    Ok(out)
}

/// Inflates a zlib stream incrementally up to `expected` bytes, rejecting
/// truncated, corrupt, under-filled, or oversized streams without eagerly
/// allocating the full declared size up front.
fn inflate_zlib_exact(source: &[u8], expected: usize) -> Option<Vec<u8>> {
    let mut state = zlib_rs::Inflate::new(true, 15);
    let mut out = Vec::new();
    let (mut in_pos, mut out_pos) = (0usize, 0usize);
    loop {
        if out_pos == expected {
            let mut extra = [0u8; 1];
            let status = state
                .decompress(
                    &source[in_pos..],
                    &mut extra,
                    zlib_rs::InflateFlush::NoFlush,
                )
                .ok()?;
            return (status == zlib_rs::Status::StreamEnd
                && state.total_out() as usize == expected)
                .then_some(out);
        }
        if out_pos == out.len() {
            let next_len = if out.is_empty() {
                expected.min(source.len().saturating_mul(4).max(4096))
            } else {
                out.len().saturating_mul(2).min(expected)
            };
            out.resize(next_len, 0);
        }
        let status = state
            .decompress(
                &source[in_pos..],
                &mut out[out_pos..],
                zlib_rs::InflateFlush::NoFlush,
            )
            .ok()?;
        let next_in = state.total_in() as usize;
        let next_out = state.total_out() as usize;
        match status {
            zlib_rs::Status::StreamEnd => {
                out.truncate(next_out);
                return (next_out == expected).then_some(out);
            }
            zlib_rs::Status::Ok if next_in != in_pos || next_out != out_pos => {
                in_pos = next_in;
                out_pos = next_out;
            }
            zlib_rs::Status::Ok | zlib_rs::Status::BufError => return None,
        }
    }
}

fn programs(fssm: &[u8]) -> Result<Vec<NativeProgram>, ShaderError> {
    if fssm.get(0..4) != Some(b"FSSM") {
        return Err(Malformed("native blob lacks FSSM magic"));
    }
    if u32_at(fssm, 4)? != FSSM_VERSION {
        return Err(Malformed("unknown FSSM version"));
    }
    let payload = &fssm[FSSM_HEADER.min(fssm.len())..];
    if u64_at(fssm, 8)? != payload.len() as u64 {
        return Err(Malformed("FSSM payload size disagrees"));
    }
    if u64_at(payload, 0)? != GRAPHICS_SLOT_COUNT {
        return Err(Malformed("unexpected FSSM slot count"));
    }
    let mut out = Vec::new();
    for (stage, at) in SLOTS {
        let start = u64_at(payload, at)?;
        if start == ABSENT {
            continue;
        }
        let record =
            bytes(payload, start, RECORD_SIZE).ok_or(Malformed("FSSM record out of bounds"))?;
        let code = bytes(payload, u64_at(record, 0)?, u64_at(record, 8)?)
            .ok_or(Malformed("native code out of bounds"))?;
        let vgprs = (u32_at(record, RECORD_REGS)? & 0x3FF) as u16;
        if vgprs > 256 {
            return Err(Malformed("implausible VGPR count"));
        }
        let table = |at: usize, count_at: usize| -> Result<&[u8], ShaderError> {
            let len = ENTRY_SIZE * u64::from(u32_at(record, count_at)?);
            if len == 0 {
                return Ok(&[]);
            }
            bytes(payload, u64_at(record, at)?, len)
                .ok_or(Malformed("FSSM root table out of bounds"))
        };
        let layout = table(RECORD_LAYOUT, RECORD_COUNTS)?
            .as_chunks::<{ ENTRY_SIZE as usize }>()
            .0
            .iter()
            .map(|e| RootParam {
                root: RootType::from_raw(le32(e, 0)),
                table_offset_dwords: le32(e, 4),
                sgprs: le32(e, 8),
                base_register: le32(e, 12),
                user_data: e[16],
                slot: e[17],
            })
            .collect();
        let used = table(RECORD_USED, RECORD_COUNTS + 4)?
            .as_chunks::<{ ENTRY_SIZE as usize }>()
            .0
            .iter()
            .map(|e| UsedResource {
                kind: match e[0] {
                    0 => ResourceType::Srv,
                    1 => ResourceType::Sampler,
                    2 => ResourceType::Cbv,
                    3 => ResourceType::Uav,
                    n => ResourceType::Other(n),
                },
                root: RootType::from_raw(e[1].into()),
                table_offset_dwords: le32(e, 4),
                lower_bound: le32(e, 8),
                stride: le32(e, 12),
                dwords: e[16],
                user_data: e[17],
                slot: e[18],
            })
            .collect();
        // The record is in bounds, so its end is too.
        let stage_data = &payload[(start + RECORD_SIZE) as usize..];
        let io = match stage {
            HwStage::Ps => ps_io(stage_data, code.len())?,
            HwStage::Vs => vs_io(stage_data)?,
            HwStage::Cs => StageIo::Cs(ComputeIo {
                rsrc2: u32_at(stage_data, CS_RSRC2)?,
                threads: [
                    u32_at(stage_data, CS_THREADS)?,
                    u32_at(stage_data, CS_THREADS + 4)?,
                    u32_at(stage_data, CS_THREADS + 8)?,
                ],
            }),
            HwStage::Ms => ms_io(stage_data, u32_at(record, RECORD_LDS)?)?,
            _ => StageIo::None,
        };
        out.push(NativeProgram {
            stage,
            wave64: u32_at(record, RECORD_FLAGS)? & FLAG_WAVE32 == 0,
            vgprs,
            layout,
            used,
            io,
            code: code.to_vec(),
        });
    }
    Ok(out)
}

/// The entries of `size` bytes from `at`, with their count at `count_at`.
fn semantics(data: &[u8], at: usize, size: usize, count_at: usize) -> Result<&[u8], ShaderError> {
    let count = u32_at(data, count_at)?;
    if count > MAX_SEMANTICS {
        return Err(Malformed("implausible semantic count"));
    }
    data.get(at..at + size * count as usize)
        .ok_or(Malformed("stage data out of bounds"))
}

fn ps_io(data: &[u8], code_len: usize) -> Result<StageIo, ShaderError> {
    let inputs = semantics(data, PS_INPUTS, 8, PS_INPUT_COUNT)?
        .as_chunks::<8>()
        .0
        .iter()
        .map(|e| PsInput {
            usage: Usage::from_raw(e[0]),
            row: e[1],
            mask: e[2] & 0xf,
            attr: e[3],
            flat: e[7] & 1 != 0,
            fp16: e[7] & 8 != 0,
            pack2: e[7] & 0x10 != 0,
            row2: e[5],
        })
        .collect();
    let size = u32_at(data, PS_PATCH_SIZE)? as usize;
    if size > PATCH_SLOT_DWORDS {
        return Err(Malformed("implausible export patch size"));
    }
    let mut patches = Vec::new();
    for mrt in 0..MRTS {
        let at = PS_PATCHES + mrt * PATCH_BYTES;
        let offset = u32_at(data, at)?;
        if offset == u32::MAX {
            continue;
        }
        if (offset as usize + size) * 4 > code_len {
            return Err(Malformed("export patch outside the code"));
        }
        let full = at + 4 + PATCH_FULL * PATCH_SLOT_DWORDS * 4;
        let code = (0..size)
            .map(|i| u32_at(data, full + 4 * i))
            .collect::<Result<_, _>>()?;
        patches.push(ExportPatch {
            mrt: mrt as u8,
            offset,
            code,
        });
    }
    Ok(StageIo::Ps {
        inputs,
        input_addr: u32_at(data, PS_INPUT_ADDR)?,
        db_shader_control: u32_at(data, PS_DB_SHADER_CONTROL)?,
        patches,
    })
}

fn vs_outputs(data: &[u8]) -> Result<Vec<VsOutput>, ShaderError> {
    Ok(semantics(data, VS_OUTPUTS, 6, VS_OUTPUT_COUNT)?
        .as_chunks::<6>()
        .0
        .iter()
        .map(|e| VsOutput {
            usage: Usage::from_raw(e[0]),
            row: e[1],
            param: e[2],
            fp16: e[5] & 1 != 0,
            pack2: e[5] & 2 != 0,
        })
        .collect())
}

fn vs_io(data: &[u8]) -> Result<StageIo, ShaderError> {
    let inputs = semantics(data, VS_INPUTS, 5, VS_INPUT_COUNT)?
        .as_chunks::<5>()
        .0
        .iter()
        .map(|e| VsInput {
            usage: Usage::from_raw(e[0]),
            row: e[1],
            mask: e[2] & 0xf,
            vgpr: e[3],
        })
        .collect();
    let outputs = vs_outputs(data)?;
    Ok(StageIo::Vs { inputs, outputs })
}

fn ms_io(data: &[u8], lds_bytes: u32) -> Result<StageIo, ShaderError> {
    let outputs = vs_outputs(data)?;
    let info = data
        .get(MS_INFO..MS_INFO + 8)
        .ok_or(Malformed("stage data out of bounds"))?;
    let half = |at: usize| u32::from(u16::from_le_bytes([info[at], info[at + 1]]));
    Ok(StageIo::Ms(MeshIo {
        outputs,
        clip_cntl: u32_at(data, MS_CLIP_CNTL)?,
        threads: half(0),
        max_vertices: half(2),
        max_primitives: half(4),
        topology: info[7],
        lds_bytes,
    }))
}

/// For entries already sized by `as_chunks`.
fn le32(entry: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(entry[at..at + 4].try_into().unwrap())
}

/// `data[offset..offset + len]` with untrusted 64-bit bounds.
fn bytes(data: &[u8], offset: u64, len: u64) -> Option<&[u8]> {
    let start = usize::try_from(offset).ok()?;
    data.get(start..start.checked_add(usize::try_from(len).ok()?)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    const VS_CODE: [u8; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
    const PS_CODE: [u8; 4] = [9, 10, 11, 12];
    const VGPRS: u32 = 28;

    fn slot(stage: HwStage) -> usize {
        SLOTS.iter().find(|s| s.0 == stage).unwrap().1
    }

    /// Stage data: no semantics, and every export patch absent.
    const STAGE_DATA: usize = PS_PATCHES + MRTS * PATCH_BYTES;

    fn empty_stage_data() -> Vec<u8> {
        let mut data = vec![0; STAGE_DATA];
        for mrt in 0..MRTS {
            let at = PS_PATCHES + mrt * PATCH_BYTES;
            data[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        }
        data
    }

    /// Where a one-program blob's stage data starts.
    fn stage_data_at(blob: &[u8], stage: HwStage) -> usize {
        FSSM_HEADER
            + u64_at(blob, FSSM_HEADER + slot(stage)).unwrap() as usize
            + RECORD_SIZE as usize
    }

    /// FSSM blob with `programs` as (stage, code) pairs.
    fn fssm(programs: &[(HwStage, &[u8])]) -> Vec<u8> {
        let mut payload = GRAPHICS_SLOT_COUNT.to_le_bytes().to_vec();
        payload.resize(slot(HwStage::Cs) + 8, 0);
        for (_, at) in SLOTS {
            payload[at..at + 8].copy_from_slice(&ABSENT.to_le_bytes());
        }
        for &(stage, code) in programs {
            let slot = slot(stage);
            let record = payload.len() as u64;
            payload[slot..slot + 8].copy_from_slice(&record.to_le_bytes());
            let code_at = record + RECORD_SIZE + STAGE_DATA as u64;
            payload.extend_from_slice(&code_at.to_le_bytes());
            payload.extend_from_slice(&(code.len() as u64).to_le_bytes());
            let flags = if stage == HwStage::Ps { FLAG_WAVE32 } else { 0 };
            payload.extend_from_slice(&[0; 4]);
            payload.extend_from_slice(&flags.to_le_bytes());
            payload.resize(record as usize + RECORD_REGS, 0);
            payload.extend_from_slice(&(VGPRS | 31 << 20).to_le_bytes());
            payload.extend_from_slice(&empty_stage_data());
            payload.extend_from_slice(code);
        }
        let mut out = b"FSSM".to_vec();
        out.extend_from_slice(&FSSM_VERSION.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        out.extend_from_slice(&payload);
        out
    }

    fn xbch(unpacked: &[u8]) -> Vec<u8> {
        let mut buf = vec![0u8; zlib_rs::compress_bound(unpacked.len())];
        let (stream, rc) =
            zlib_rs::compress_slice(&mut buf, unpacked, zlib_rs::DeflateConfig::new(6));
        assert_eq!(rc, zlib_rs::ReturnCode::Ok);
        let mut out = b"XBCH".to_vec();
        out.extend_from_slice(&XBCH_VERSION.to_le_bytes());
        out.extend_from_slice(&(stream.len() as u64).to_le_bytes());
        out.extend_from_slice(&(unpacked.len() as u64).to_le_bytes());
        out.extend_from_slice(stream);
        out
    }

    /// `DXIL` part data: program header, XDAT index, then the blobs.
    fn part(blobs: &[(u32, &[u8])]) -> Vec<u8> {
        let mut out = vec![0u8; XDAT_OFFSET];
        out.extend_from_slice(b"XDAT");
        out.extend_from_slice(&(blobs.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x24u32.to_le_bytes());
        let mut offset = out.len() + 12 * blobs.len();
        for (kind, blob) in blobs {
            for v in [*kind, offset as u32, blob.len() as u32] {
                out.extend_from_slice(&v.to_le_bytes());
            }
            offset += blob.len();
        }
        for (_, blob) in blobs {
            out.extend_from_slice(blob);
        }
        out
    }

    #[test]
    fn finds_graphics_programs() {
        let native = xbch(&fssm(&[(HwStage::Vs, &VS_CODE), (HwStage::Ps, &PS_CODE)]));
        let data = part(&[(0x0a, b"xbop"), (KIND_NATIVE, &native)]);
        let found = native_programs(&data).unwrap();
        assert_eq!(
            found,
            [
                NativeProgram {
                    stage: HwStage::Vs,
                    wave64: true,
                    vgprs: 28,
                    layout: vec![],
                    used: vec![],
                    io: StageIo::Vs {
                        inputs: vec![],
                        outputs: vec![],
                    },
                    code: VS_CODE.to_vec()
                },
                NativeProgram {
                    stage: HwStage::Ps,
                    wave64: false,
                    vgprs: 28,
                    layout: vec![],
                    used: vec![],
                    io: StageIo::Ps {
                        inputs: vec![],
                        input_addr: 0,
                        db_shader_control: 0,
                        patches: vec![],
                    },
                    code: PS_CODE.to_vec()
                },
            ]
        );
    }

    #[test]
    fn finds_programs_stored_without_xbch() {
        let blob = fssm(&[(HwStage::Vs, &VS_CODE), (HwStage::Ps, &PS_CODE)]);
        let raw = native_programs(&part(&[(0x12, &[0; 16]), (KIND_NATIVE_RAW, &blob)])).unwrap();
        let packed = native_programs(&part(&[(KIND_NATIVE, &xbch(&blob))])).unwrap();
        assert_eq!(raw.len(), 2);
        assert_eq!(raw, packed);
        // A damaged raw blob is an error, not an empty container.
        assert!(native_programs(&part(&[(KIND_NATIVE_RAW, &blob[..blob.len() - 1])])).is_err());
    }

    #[test]
    fn reads_root_tables() {
        let mut blob = fssm(&[(HwStage::Ps, &PS_CODE)]);
        let record = FSSM_HEADER + u64_at(&blob, FSSM_HEADER + slot(HwStage::Ps)).unwrap() as usize;
        let tables = (blob.len() - FSSM_HEADER) as u64;
        // A table range in s9 (root slot 1), and an SRV read from it.
        for v in [3u32, 2, 1, 5] {
            blob.extend_from_slice(&v.to_le_bytes());
        }
        blob.extend_from_slice(&[9, 1, 0, 0, 0, 3, 0, 0]);
        for v in [2u32, 5, 4] {
            blob.extend_from_slice(&v.to_le_bytes());
        }
        blob.extend_from_slice(&[8, 9, 1, 0]);
        let payload = (blob.len() - FSSM_HEADER) as u64;
        blob[8..16].copy_from_slice(&payload.to_le_bytes());
        blob[record + RECORD_LAYOUT..][..8].copy_from_slice(&tables.to_le_bytes());
        blob[record + RECORD_USED..][..8].copy_from_slice(&(tables + ENTRY_SIZE).to_le_bytes());
        blob[record + RECORD_COUNTS..][..8].copy_from_slice(&[1, 0, 0, 0, 1, 0, 0, 0]);

        let p = &native_programs(&part(&[(KIND_NATIVE, &xbch(&blob))])).unwrap()[0];
        assert_eq!(
            p.layout,
            [RootParam {
                root: RootType::Table,
                table_offset_dwords: 2,
                sgprs: 1,
                base_register: 5,
                user_data: 9,
                slot: 1
            }]
        );
        assert_eq!(
            p.used,
            [UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 2,
                lower_bound: 5,
                stride: 4,
                dwords: 8,
                user_data: 9,
                slot: 1
            }]
        );

        blob[record + RECORD_COUNTS] = 9;
        assert!(native_programs(&part(&[(KIND_NATIVE, &xbch(&blob))])).is_err());
    }

    #[test]
    fn reads_pixel_io_and_applies_the_full_export_patch() {
        let code = [0xBF80_0000u32; 4]; // s_nop
        let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut blob = fssm(&[(HwStage::Ps, &bytes)]);
        let e = stage_data_at(&blob, HwStage::Ps);
        // TEXCOORD in row 1 (xy), read as attr0, flat.
        blob[e + PS_INPUTS..][..8].copy_from_slice(&[6, 1, 3, 0, 0, 0, 1, 1]);
        blob[e + PS_INPUT_COUNT..][..4].copy_from_slice(&1u32.to_le_bytes());
        blob[e + PS_INPUT_ADDR..][..4].copy_from_slice(&2u32.to_le_bytes());
        blob[e + PS_PATCH_SIZE..][..4].copy_from_slice(&2u32.to_le_bytes());
        // MRT1 at dword 1: the 32_ABGR variant is `exp mrt1 v0-v3 done`.
        let patch = e + PS_PATCHES + PATCH_BYTES;
        blob[patch..][..4].copy_from_slice(&1u32.to_le_bytes());
        let full = patch + 4 + PATCH_FULL * PATCH_SLOT_DWORDS * 4;
        blob[full..][..8].copy_from_slice(&[0x1f, 0x18, 0, 0xf8, 0, 1, 2, 3]);

        let p = &native_programs(&part(&[(KIND_NATIVE, &xbch(&blob))])).unwrap()[0];
        let StageIo::Ps {
            inputs,
            input_addr,
            patches,
            ..
        } = &p.io
        else {
            panic!("{:?}", p.io)
        };
        let input = PsInput {
            usage: Usage::Generic,
            row: 1,
            mask: 3,
            attr: 0,
            flat: true,
            fp16: false,
            pack2: false,
            row2: 0,
        };
        assert_eq!((&inputs[..], *input_addr), (&[input][..], 2));
        assert_eq!(patches.len(), 1);
        assert_eq!((patches[0].mrt, patches[0].offset), (1, 1));
        let patched = p.patched_code();
        assert_eq!(patched[..4], p.code[..4]);
        assert_eq!(patched[4..12], [0x1f, 0x18, 0, 0xf8, 0, 1, 2, 3]);
        assert_eq!(patched[12..], p.code[12..]);

        blob[patch..][..4].copy_from_slice(&3u32.to_le_bytes());
        assert!(native_programs(&part(&[(KIND_NATIVE, &xbch(&blob))])).is_err());
    }

    #[test]
    fn finds_mesh_and_compute_programs() {
        for stage in [HwStage::Ms, HwStage::Cs] {
            let data = part(&[(KIND_NATIVE, &xbch(&fssm(&[(stage, &VS_CODE)])))]);
            let found = native_programs(&data).unwrap();
            assert_eq!(found.len(), 1);
            assert_eq!(found[0].stage, stage);
        }
    }

    #[test]
    fn reads_mesh_outputs_and_limits() {
        let mut blob = fssm(&[(HwStage::Ms, &VS_CODE)]);
        let e = stage_data_at(&blob, HwStage::Ms);
        // param0 is row 1 per vertex, param2 row 0 of the primitive signature.
        blob[e + VS_OUTPUTS..][..12].copy_from_slice(&[6, 1, 0, 0, 0, 0, 6, 0, 0x82, 0, 0, 0]);
        blob[e + VS_OUTPUT_COUNT..][..4].copy_from_slice(&2u32.to_le_bytes());
        blob[e + MS_CLIP_CNTL..][..4].copy_from_slice(&0x0040_000Fu32.to_le_bytes());
        // 128 lanes, 128 vertices, 64 primitives, 13 user SGPRs, triangles.
        blob[e + MS_INFO..][..8].copy_from_slice(&[0x80, 0, 0x80, 0, 0x40, 0, 13, 2]);
        let record = e - RECORD_SIZE as usize;
        blob[record + RECORD_LDS..][..4].copy_from_slice(&16u32.to_le_bytes());
        let p = &native_programs(&part(&[(KIND_NATIVE, &xbch(&blob))])).unwrap()[0];
        let out = |row, param| VsOutput {
            usage: Usage::Generic,
            row,
            param,
            fp16: false,
            pack2: false,
        };
        assert_eq!(
            p.io,
            StageIo::Ms(MeshIo {
                outputs: vec![out(1, 0), out(0, 0x82)],
                clip_cntl: 0x0040_000F,
                threads: 128,
                max_vertices: 128,
                max_primitives: 64,
                topology: 2,
                lds_bytes: 16,
            })
        );
    }

    #[test]
    fn mesh_stage_io_ignores_unused_vs_input_count() {
        let mut blob = fssm(&[(HwStage::Ms, &VS_CODE)]);
        let e = stage_data_at(&blob, HwStage::Ms);
        // Mesh stage data has no vertex inputs; E+0xc4 is unused by MS.
        blob[e + VS_INPUT_COUNT..][..4].copy_from_slice(&u32::MAX.to_le_bytes());
        let p = &native_programs(&part(&[(KIND_NATIVE, &xbch(&blob))])).unwrap()[0];
        assert!(matches!(p.io, StageIo::Ms(_)));
    }

    #[test]
    fn compute_dispatch_settings() {
        // 5 user SGPRs, group id x and y, thread ids in v0-v1, 1 KiB LDS.
        let cs = ComputeIo {
            rsrc2: 0x1098A,
            threads: [16, 16, 1],
        };
        assert_eq!(cs.user_sgprs(), 5);
        assert_eq!(cs.system_sgprs(), ([Some(5), Some(6), None], None));
        assert_eq!((cs.thread_id_vgprs(), cs.lds_bytes()), (2, 1024));
        // 6 user SGPRs, all three group ids, v0-v2, no LDS.
        let cs = ComputeIo {
            rsrc2: 0x138C,
            threads: [8, 8, 1],
        };
        assert_eq!(cs.system_sgprs(), ([Some(6), Some(7), Some(8)], None));
        assert_eq!((cs.thread_id_vgprs(), cs.lds_bytes()), (3, 0));
    }

    #[test]
    fn initialized_sgprs_covers_user_system_and_scratch() {
        // 5 user SGPRs, group ids x and y (s5, s6), no scratch: s0..=s6.
        let cs = ComputeIo {
            rsrc2: 0x1098A,
            threads: [16, 16, 1],
        };
        assert_eq!(cs.initialized_sgprs(), 7);
        // All three group ids after 6 user SGPRs, plus the info SGPR: s0..=s9.
        let cs = ComputeIo {
            rsrc2: 0x78C,
            threads: [8, 8, 1],
        };
        assert_eq!(cs.initialized_sgprs(), 10);
        // The same with scratch enabled adds the wave offset: s0..=s10.
        let cs = ComputeIo {
            rsrc2: 0x78D,
            threads: [8, 8, 1],
        };
        assert_eq!(cs.initialized_sgprs(), 11);
    }

    #[test]
    fn reads_every_native_blob() {
        let es = xbch(&fssm(&[(HwStage::Es, &VS_CODE)]));
        let vs = xbch(&fssm(&[(HwStage::Vs, &VS_CODE)]));
        let data = part(&[(0x12, &[0; 16]), (KIND_NATIVE, &es), (KIND_NATIVE, &vs)]);
        let stages: Vec<_> = native_programs(&data)
            .unwrap()
            .iter()
            .map(|p| p.stage)
            .collect();
        assert_eq!(stages, [HwStage::Es, HwStage::Vs]);
    }

    #[test]
    fn pc_layout_has_none() {
        assert!(native_programs(&[0u8; 64]).unwrap().is_empty());
        assert!(
            native_programs(&part(&[(0x0a, b"xbop")]))
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn rejects_corrupt_blobs() {
        let good = xbch(&fssm(&[(HwStage::Ls, &VS_CODE)]));
        let corrupt = |at: usize, byte: u8| {
            let mut blob = good.clone();
            blob[at] = byte;
            native_programs(&part(&[(KIND_NATIVE, &blob)]))
        };
        assert!(corrupt(4, 9).is_err(), "unknown version");
        assert!(corrupt(16, 0xFF).is_err(), "stated size");
        assert!(corrupt(XBCH_HEADER + 2, 0xFF).is_err(), "zlib stream");
        assert!(native_programs(&part(&[(KIND_NATIVE, &good[..20])])).is_err());

        let mut bad_record = fssm(&[(HwStage::Ls, &VS_CODE)]);
        let at = FSSM_HEADER + slot(HwStage::Ls);
        bad_record[at..at + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(native_programs(&part(&[(KIND_NATIVE, &xbch(&bad_record))])).is_err());
    }

    #[test]
    fn rejects_truncated_oversized_and_bad_checksum_xbch_streams() {
        let plain = fssm(&[(HwStage::Vs, &VS_CODE)]);
        let good = xbch(&plain);
        assert_eq!(unpack(&good).unwrap(), plain);

        // Truncated zlib stream (drop last byte, update packed length).
        let mut truncated = good[..good.len() - 1].to_vec();
        let new_packed = (truncated.len() - XBCH_HEADER) as u64;
        truncated[8..16].copy_from_slice(&new_packed.to_le_bytes());
        assert!(unpack(&truncated).is_err());

        // Stated unpacked size smaller than the inflated output.
        let mut oversized = good.clone();
        oversized[16..24].copy_from_slice(&((plain.len() - 1) as u64).to_le_bytes());
        assert!(unpack(&oversized).is_err());

        // Stated unpacked size larger than the inflated output.
        let mut underfilled = good.clone();
        underfilled[16..24].copy_from_slice(&((plain.len() + 1) as u64).to_le_bytes());
        assert!(unpack(&underfilled).is_err());

        // Corrupt Adler-32 trailer.
        let mut bad_adler = good.clone();
        *bad_adler.last_mut().unwrap() ^= 1;
        assert!(unpack(&bad_adler).is_err());
    }

    /// The four parts of a deserialized compute pipeline, as the AMD
    /// upscaler hands them to device method 0x218: 8 bytes of code, one SRV
    /// read through a table at root slot 2, 64x1x1 threads in wave32.
    fn fspx_parts() -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut packet = vec![0u8; 0x1c];
        for (i, n) in [64u16, 1, 1].iter().enumerate() {
            packet[PACKET_THREADS + 2 * i..][..2].copy_from_slice(&n.to_le_bytes());
        }
        packet[PACKET_FLAGS..][..2].copy_from_slice(&PACKET_WAVE32.to_le_bytes());
        packet[PACKET_RSRC1..][..4].copy_from_slice(&3u32.to_le_bytes());
        packet[PACKET_RSRC2..][..4].copy_from_slice(&0x84u32.to_le_bytes());
        let pipeline_metadata = vec![0xab; 0x10];
        let code = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let mut meta = Vec::new();
        meta.extend(0x403u32.to_le_bytes());
        meta.extend(0u32.to_le_bytes()); // size - 0x14, patched below
        meta.extend(((code.len() / 4) as u32).to_le_bytes());
        meta.extend(0u64.to_le_bytes());
        meta.extend([0x40, 0, 1, 0]);
        let mut srv = [0u8; FSPX_RECORD];
        srv[0] = 0x41;
        srv[4] = 0; // SRV
        srv[5] = 3; // table
        srv[8..12].copy_from_slice(&4u32.to_le_bytes());
        srv[12..16].copy_from_slice(&7u32.to_le_bytes());
        srv[20] = 8;
        srv[21] = 1;
        srv[22] = 2;
        meta.extend(srv);
        let mut end = [0u8; FSPX_RECORD];
        end[0] = 0x43;
        meta.extend(end);
        let size = (meta.len() - 0x14) as u32;
        meta[4..8].copy_from_slice(&size.to_le_bytes());
        (packet, pipeline_metadata, code, meta)
    }

    #[test]
    fn a_deserialized_compute_pipeline_parses_back_from_its_container() {
        let (packet, pipeline_metadata, code, program_metadata) = fspx_parts();
        let parts = FspxParts {
            packet: &packet,
            pipeline_metadata: &pipeline_metadata,
            code: &code,
            program_metadata: &program_metadata,
        };
        let bytes = fspx_container(&parts).unwrap();
        let c = crate::Container::parse(&bytes).unwrap();
        assert!(c.part(crate::FourCC::DXIL).is_none());
        let accc = c.part(crate::FourCC::ACCC).unwrap();
        assert!(accc.data.starts_with(b"FSPX"));
        assert_eq!(u32_at(accc.data, 12).unwrap() as usize, accc.data.len());
        // Every part is where the table says, kind 1 included.
        for (kind, blob) in [(0u32, &packet), (1, &pipeline_metadata), (6, &code), (7, &program_metadata)] {
            let at = (0..4)
                .map(|i| FSPX_HEADER + 16 * i)
                .find(|&at| u32_at(accc.data, at).unwrap() == kind)
                .unwrap();
            let (offset, size) = (u32_at(accc.data, at + 4).unwrap(), u32_at(accc.data, at + 8).unwrap());
            assert_eq!(&accc.data[offset as usize..][..size as usize], blob.as_slice());
        }
        let programs = native_programs(accc.data).unwrap();
        let [p] = programs.as_slice() else {
            panic!("one program, not {}", programs.len())
        };
        assert_eq!(p.stage, HwStage::Cs);
        assert!(!p.wave64);
        assert_eq!(p.vgprs, 32);
        assert_eq!(p.code, code);
        assert_eq!(p.io, StageIo::Cs(ComputeIo { rsrc2: 0x84, threads: [64, 1, 1] }));
        assert_eq!(p.used.len(), 1);
        assert_eq!((p.used[0].kind, p.used[0].root, p.used[0].lower_bound), (ResourceType::Srv, RootType::Table, 7));
        assert_eq!((p.used[0].table_offset_dwords, p.used[0].user_data, p.used[0].slot), (4, 1, 2));
        assert_eq!(p.layout.len(), 1);
    }

    /// One 0x41 record: resource type, root type, table offset, register,
    /// user-data dword, root slot.
    fn fspx_record(kind: u8, root: u8, offset: u32, register: u32, user_data: u8, slot: u8) -> [u8; FSPX_RECORD] {
        let mut e = [0u8; FSPX_RECORD];
        e[0] = 0x41;
        e[4] = kind;
        e[5] = root;
        e[8..12].copy_from_slice(&offset.to_le_bytes());
        e[12..16].copy_from_slice(&register.to_le_bytes());
        e[20] = 8;
        e[21] = user_data;
        e[22] = slot;
        e[24..28].copy_from_slice(&u32::MAX.to_le_bytes());
        e
    }

    /// `fspx_parts`' program metadata with `records` in place of its one.
    fn fspx_meta(code_dwords: u32, records: &[[u8; FSPX_RECORD]]) -> Vec<u8> {
        let mut meta = Vec::new();
        meta.extend(0x403u32.to_le_bytes());
        meta.extend(0u32.to_le_bytes());
        meta.extend(code_dwords.to_le_bytes());
        meta.extend(0u64.to_le_bytes());
        meta.extend([0x40, 4, records.len() as u8, 0]);
        for r in records {
            meta.extend(r);
        }
        let mut end = [0u8; FSPX_RECORD];
        end[0] = 0x43;
        meta.extend(end);
        let size = (meta.len() - 0x14) as u32;
        meta[4..8].copy_from_slice(&size.to_le_bytes());
        meta
    }

    /// Resource-heap and sampler-heap records take one user SGPR; unknown
    /// types are refused with the record and the raw type.
    #[test]
    fn fspx_root_types() {
        let (packet, _, code, mut meta) = fspx_parts();
        let root_at = FSPX_RECORDS + 5;
        for (raw, root) in [(5u8, RootType::ResourceHeap), (6, RootType::SamplerHeap)] {
            meta[root_at] = raw;
            let fspx = fspx_blob(&packet, &code, &meta);
            let p = fspx_program(&fspx).unwrap();
            assert_eq!(p.used[0].root, root);
            assert_eq!((p.layout[0].root, p.layout[0].sgprs, p.layout[0].user_data), (root, 1, 1));
        }
        for (raw, root) in [(2u8, "unknown"), (9, "unknown")] {
            meta[root_at] = raw;
            let fspx = fspx_blob(&packet, &code, &meta);
            let err = fspx_program(&fspx).unwrap_err();
            assert_eq!(err, ShaderError::FspxRootType { record: 0, raw, root });
            assert!(err.to_string().contains(&format!("root type {raw}")), "{err}");
        }
    }

    /// Root constants reach up to the next parameter's first user SGPR, or,
    /// last, to the user SGPR count COMPUTE_PGM_RSRC2 gives.
    #[test]
    fn fspx_root_constants_are_sized_by_their_neighbours() {
        let (mut packet, _, code, _) = fspx_parts();
        // 12 user SGPRs (s0..s11).
        packet[PACKET_RSRC2..][..4].copy_from_slice(&(12u32 << 1).to_le_bytes());
        // Constants at s4 (slot 0), a table at s7 (slot 1), constants at
        // s8 (slot 2) up to the end.
        let meta = fspx_meta(
            2,
            &[
                fspx_record(2, 0, 0, 0, 4, 0),
                fspx_record(0, 3, 8, 3, 7, 1),
                fspx_record(2, 0, 0, 1, 8, 2),
            ],
        );
        let p = fspx_program(&fspx_blob(&packet, &code, &meta)).unwrap();
        let params: Vec<_> = p.layout.iter().map(|r| (r.root, r.user_data, r.sgprs, r.slot)).collect();
        assert_eq!(
            params,
            [
                (RootType::Constants, 4, 3, 0),
                (RootType::Table, 7, 1, 1),
                (RootType::Constants, 8, 4, 2),
            ]
        );
        assert_eq!(p.used.len(), 3);
        // Constants past the user SGPRs are refused.
        packet[PACKET_RSRC2..][..4].copy_from_slice(&(8u32 << 1).to_le_bytes());
        let err = fspx_program(&fspx_blob(&packet, &code, &meta)).unwrap_err();
        assert!(matches!(err, ShaderError::FspxRootType { record: 2, raw: 0, .. }), "{err}");
    }

    /// The title's layout (05439dea5edd923a): tables at s4 and s5, b500
    /// constants at s6 whose record says 4 dwords, 11 user SGPRs: s10, which
    /// no record names, is the resource heap's address.
    #[test]
    fn fspx_an_unnamed_user_sgpr_after_the_parameters_is_the_heap() {
        let (mut packet, _, code, _) = fspx_parts();
        packet[PACKET_RSRC2..][..4].copy_from_slice(&(11u32 << 1).to_le_bytes());
        let mut constants = fspx_record(2, 0, 0, 500, 6, 2);
        constants[20] = 4;
        let meta = fspx_meta(2, &[fspx_record(0, 3, 0, 77, 4, 0), fspx_record(0, 3, 0, 14, 5, 1), constants]);
        let p = fspx_program(&fspx_blob(&packet, &code, &meta)).unwrap();
        let params: Vec<_> = p.layout.iter().map(|r| (r.root, r.user_data, r.sgprs)).collect();
        assert_eq!(
            params,
            [
                (RootType::Table, 4, 1),
                (RootType::Table, 5, 1),
                (RootType::Constants, 6, 4),
                (RootType::ResourceHeap, 10, 1),
            ]
        );
        // Two left over: the sampler heap after the resource heap.
        packet[PACKET_RSRC2..][..4].copy_from_slice(&(12u32 << 1).to_le_bytes());
        let p = fspx_program(&fspx_blob(&packet, &code, &meta)).unwrap();
        assert_eq!(p.layout[4].root, RootType::SamplerHeap);
        assert_eq!(p.layout[4].user_data, 11);
        // The upscaler's (header first user-data dword 4): nothing below s4.
        let (packet, _, code, meta) = fspx_parts();
        assert_eq!(fspx_program(&fspx_blob(&packet, &code, &meta)).unwrap().layout.len(), 1);
    }

    /// A heap record whose root slot is a table's keeps its own parameter
    /// (by first user SGPR), as does a sampler heap next to a resource heap;
    /// two ranges of one table stay one parameter.
    #[test]
    fn fspx_heaps_beside_tables_keep_their_parameters() {
        let (packet, _, code, _) = fspx_parts();
        let meta = fspx_meta(
            2,
            &[
                fspx_record(3, 3, 0, 0, 4, 0),
                fspx_record(3, 3, 8, 1, 4, 0),
                fspx_record(0, 5, 0, 0, 5, 0),
                fspx_record(1, 6, 0, 0, 6, 0),
            ],
        );
        let p = fspx_program(&fspx_blob(&packet, &code, &meta)).unwrap();
        let params: Vec<_> = p.layout.iter().map(|r| (r.root, r.user_data, r.sgprs)).collect();
        assert_eq!(
            params,
            [
                (RootType::Table, 4, 1),
                (RootType::ResourceHeap, 5, 1),
                (RootType::SamplerHeap, 6, 1),
            ]
        );
        assert_eq!(p.used.len(), 4);
    }

    /// Offline check of real programs: `VICTORY_FSPX_FILES` lists files
    /// (`;`-separated): images holding FSPX blobs (the AMD upscaler DLL) or
    /// containers `VICTORY_SHADER_SAVE` wrote (`.cdxil`); each program is
    /// parsed and translated, and the translator's errors printed.
    /// `cargo test -p victory-shader --lib native::tests::real_fspx -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn real_fspx_programs_translate() {
        let Ok(files) = std::env::var("VICTORY_FSPX_FILES") else {
            return;
        };
        let (mut ok, mut failed) = (0, 0);
        for file in files.split(';').filter(|f| !f.is_empty()) {
            let data = std::fs::read(file).unwrap();
            let mut containers = Vec::new();
            if data.starts_with(b"DXBC") {
                containers.push((0, data.clone()));
            } else {
                let mut at = 0;
                while let Some(i) = data[at..].windows(4).position(|w| w == b"FSPX").map(|i| at + i) {
                    at = i + 4;
                    let Ok(size) = u32_at(&data, i + 12) else { break };
                    let Some(blob) = data.get(i..i + size as usize) else { continue };
                    if fspx_program(blob).is_ok() {
                        containers.push((i, crate::emit::build_container(&[(b"ACCC", blob)])));
                    }
                }
            }
            for (at, c) in containers {
                let name = file.rsplit(['/', '\\']).next().unwrap_or(file);
                // `VICTORY_FSPX_DUMP=<dir>`: each program's code as text.
                if let Some(dir) = std::env::var_os("VICTORY_FSPX_DUMP")
                    && let Ok(cont) = crate::Container::parse(&c)
                    && let Some(part) = cont.part(crate::FourCC::ACCC).or(cont.part(crate::FourCC::DXIL))
                    && let Ok(programs) = native_programs(part.data)
                {
                    for (k, p) in programs.iter().enumerate() {
                        let mut text = format!("{:?} wave64 {} layout {:?}\nused {:?}\n{:?}\n", p.stage, p.wave64, p.layout, p.used, p.io);
                        for i in crate::gfx10::decode(&p.code).unwrap_or_default() {
                            text += &format!("{:5x}: {}\n", i.offset, i.text(p.wave64));
                        }
                        let _ = std::fs::write(std::path::Path::new(&dir).join(format!("{name}.{at:x}.{k}.s")), text);
                    }
                }
                match std::panic::catch_unwind(|| crate::emit::translate(&c)) {
                    Ok(Ok(_)) => ok += 1,
                    Ok(Err(e)) => {
                        failed += 1;
                        println!("{name} @{at:#x}: {e}");
                    }
                    Err(_) => {
                        failed += 1;
                        println!("{name} @{at:#x}: the translator panicked");
                    }
                }
            }
        }
        println!("{ok} translate, {failed} do not");
    }

    /// The bare FSPX blob of [`fspx_container`]'s container.
    fn fspx_blob(packet: &[u8], code: &[u8], meta: &[u8]) -> Vec<u8> {
        // Built unchecked: the container's own check would refuse some.
        let parts = [packet, &[][..], code, meta];
        let kinds = [FSPX_PACKET, 1, FSPX_CODE, FSPX_METADATA];
        let table = FSPX_HEADER + 16 * 4;
        let mut out = Vec::new();
        out.extend(b"FSPX");
        out.extend(FSPX_VERSION.to_le_bytes());
        out.extend(4u32.to_le_bytes());
        out.extend(0u32.to_le_bytes());
        let mut offset = table;
        for (kind, part) in kinds.iter().zip(parts) {
            out.extend(kind.to_le_bytes());
            out.extend((offset as u32).to_le_bytes());
            out.extend((part.len() as u32).to_le_bytes());
            out.extend(0u32.to_le_bytes());
            offset += part.len();
        }
        for part in parts {
            out.extend(part);
        }
        out
    }

    #[test]
    fn a_deserialized_compute_pipeline_with_a_wrong_code_size_is_refused() {
        let (packet, pipeline_metadata, _, program_metadata) = fspx_parts();
        let code = [0u8; 12]; // the metadata says 2 dwords
        let parts = FspxParts {
            packet: &packet,
            pipeline_metadata: &pipeline_metadata,
            code: &code,
            program_metadata: &program_metadata,
        };
        assert!(fspx_container(&parts).is_err());
        let short = FspxParts { packet: &packet[..0x10], code: &[0; 8], ..parts };
        assert!(fspx_container(&short).is_err());
    }
}
