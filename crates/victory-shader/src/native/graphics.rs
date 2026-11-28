//! Graphics pipelines a title deserializes (device method 0x1c8, the
//! graphics counterpart of `DeserializeComputePipelineStateX`): the parts
//! of the pipeline the console compiler made, put back together as one
//! container per stage so that the usual container path translates them.
//!
//! What the description points at, as observed in the title's calls
//! (2026-11-26, 256 distinct pipelines dumped):
//!
//! ```text
//! registers (FSPX kind 0), 0x17c/0x184/0x18c B, GFX10 register values at
//! fixed offsets (names by value and by GFX10 field layout):
//!   +0x000 u32 0x4005d808 (or ..00), +0x038 SPI_SHADER_PGM_RSRC1_PS,
//!   +0x03c RSRC2_PS, +0x04c RSRC1_VS, +0x050 RSRC2_VS,
//!   +0x058 SPI_PS_INPUT_ENA, +0x05c SPI_PS_IN_CONTROL (NUM_INTERP 5:0,
//!   PS_W32_EN 15), +0x068 DB_SHADER_CONTROL, +0x070 SPI_SHADER_COL_FORMAT,
//!   +0x078 CB_TARGET_MASK, +0x07c VGT_SHADER_STAGES_EN (VS_W32_EN 23),
//!   +0x084 SPI_VS_OUT_CONFIG (VS_EXPORT_COUNT 5:1, NO_PC_EXPORT 7),
//!   +0x090 SPI_SHADER_POS_FORMAT, +0x098 PA_CL_VS_OUT_CNTL (CLIP_DIST_ENA
//!   7:0, CULL_DIST_ENA 15:8, VS_OUT_CCDIST0_VEC_ENA 22),
//!   +0x0a0 PA_SU_SC_MODE_CNTL,
//!   +0x0b8 DB_DEPTH_CONTROL, +0x0bc DB_STENCIL_CONTROL,
//!   +0x0c0/+0x0c4 DB_STENCILREFMASK and _BF, +0x0d0 CB_BLEND0..7_CONTROL,
//!   +0x100 SX_MRT0..7_BLEND_OPT, +0x170 SPI_PS_INPUT_CNTL_0.. (NUM_INTERP
//!   of them, rounded up to an even count), then 3 dwords not read
//! pipeline metadata (FSPX kind 1):
//!   +0x00 u32 hash, +0x10 u8 x8 render target formats (DXGI),
//!   +0x1c u32 sample mask, +0x24 u8 depth format, u8 render targets,
//!   u8 primitive topology type, +0x28 u32 sample count, +0x2c quality,
//!   +0x38 u32 input layout size, +0x3c u32 its offset from +0x40; the
//!   input layout: u32 count, then per element u32 name size (with its
//!   NUL), the name, u32 semantic index, format, input slot, byte offset,
//!   slot class, instance step rate
//! per stage: GFX10 code (slot 0 the pixel program, slot 1 the vertex
//!   program) and program metadata (FSPX kind 7) with a shorter header than
//!   compute programs': u32 2, u32 size - 0xc, u32 code dwords, u8 0x40,
//!   u8 first user-data dword (bit 7 a flag), u8 resource records, u8 0;
//!   then the 32-byte records of [`super::fspx_program`] from +0x10
//! ```
//!
//! The vertex program runs as the hardware VS and fetches its own vertices:
//! user SGPRs s[0:1] address the table of vertex buffer descriptors (16
//! bytes each), s2 is the base vertex, and each attribute is a
//! `buffer_load_dword*` (raw dwords) or `tbuffer_load_format_*` (a format
//! in the instruction) with `idxen` from the vertex index. The host has no
//! such table: [`undo_fetch`] takes the fetch out again. Each distinct
//! fetch becomes an attribute of the host's input assembler (slot, byte
//! offset, the format the instruction loads), arriving in VGPRs above the
//! program's own, and the load becomes moves from them, as the console's
//! fetch-shader programs have it (`StageIo::Vs` inputs).
//!
//! The stages link by parameter: `exp param<n>` of the vertex program is
//! row n + 1 (`TEXCOORD<n>`, `SV_Position` is row 0), pixel interpolant i
//! reads the parameter `SPI_PS_INPUT_CNTL_i` names.

use super::*;
use crate::emit::container_sig::{SigElement, signature};
use crate::gfx10::{self, Encoding, Fields, Instruction, NULL, Operand};

/// FSPX entry kind of the stage data this module adds (not the console's).
pub(super) const FSPX_STAGE: u32 = 0x100;
const STAGE_VS: u32 = 1;
const STAGE_PS: u32 = 2;
/// The semantic of the host input elements ([`HostInput`]).
pub const FETCH_SEMANTIC: &str = "VFETCH";
const MOST_INTERP: u32 = 32;

/// What device method 0x1c8 is handed, read from title memory.
pub struct FspxGraphicsParts<'a> {
    pub packet: &'a [u8],
    pub pipeline_metadata: &'a [u8],
    /// Code and program metadata of the vertex program (stage slot 1).
    pub vs: (&'a [u8], &'a [u8]),
    /// Of the pixel program (stage slot 0), if there is one.
    pub ps: Option<(&'a [u8], &'a [u8])>,
}

/// The register values of the pipeline's register part this module reads.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GraphicsRegisters {
    pub ps_rsrc1: u32,
    pub ps_rsrc2: u32,
    pub vs_rsrc1: u32,
    pub vs_rsrc2: u32,
    pub ps_input_ena: u32,
    pub ps_in_control: u32,
    pub db_shader_control: u32,
    pub col_format: u32,
    pub target_mask: u32,
    pub stages_en: u32,
    pub vs_out_config: u32,
    pub pa_cl_vs_out_cntl: u32,
    pub pa_su_sc_mode_cntl: u32,
    pub db_depth_control: u32,
    pub db_stencil_control: u32,
    /// Front, back.
    pub stencil_refmask: [u32; 2],
    pub blend: [u32; 8],
    pub ps_input_cntl: Vec<u32>,
}

impl GraphicsRegisters {
    pub fn parse(packet: &[u8]) -> Result<GraphicsRegisters, ShaderError> {
        let r = |at| u32_at(packet, at);
        if r(0)? & 0xFFFF_FF00 != 0x4005_D800 || r(4)? != 4 {
            return Err(Malformed("unknown graphics register part"));
        }
        let ps_in_control = r(0x05c)?;
        let interp = ps_in_control & 0x3F;
        if interp > MOST_INTERP {
            return Err(Malformed("implausible interpolant count"));
        }
        // The input controls, an even count of them, then 3 dwords.
        if packet.len() != 0x170 + 4 * (interp.next_multiple_of(2) as usize) + 12 {
            return Err(Malformed("graphics register part of another size"));
        }
        let mut blend = [0; 8];
        for (i, b) in blend.iter_mut().enumerate() {
            *b = r(0x0d0 + 4 * i)?;
        }
        Ok(GraphicsRegisters {
            ps_rsrc1: r(0x038)?,
            ps_rsrc2: r(0x03c)?,
            vs_rsrc1: r(0x04c)?,
            vs_rsrc2: r(0x050)?,
            ps_input_ena: r(0x058)?,
            ps_in_control,
            db_shader_control: r(0x068)?,
            col_format: r(0x070)?,
            target_mask: r(0x078)?,
            stages_en: r(0x07c)?,
            vs_out_config: r(0x084)?,
            pa_cl_vs_out_cntl: r(0x098)?,
            pa_su_sc_mode_cntl: r(0x0a0)?,
            db_depth_control: r(0x0b8)?,
            db_stencil_control: r(0x0bc)?,
            stencil_refmask: [r(0x0c0)?, r(0x0c4)?],
            blend,
            ps_input_cntl: (0..interp as usize).map(|i| r(0x170 + 4 * i)).collect::<Result<_, _>>()?,
        })
    }

    /// Parameters the vertex program exports.
    pub fn vs_params(&self) -> u32 {
        if self.vs_out_config & 0x80 != 0 {
            0
        } else {
            (self.vs_out_config >> 1 & 0x1F) + 1
        }
    }
}

/// One element of the title's input layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputElement {
    pub name: String,
    pub index: u32,
    pub format: u32,
    pub slot: u32,
    pub offset: u32,
    pub per_instance: bool,
    pub step: u32,
}

/// The pipeline metadata part.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PipelineMeta {
    /// Render target formats (DXGI), one per target.
    pub targets: Vec<u8>,
    pub depth_format: u8,
    /// D3D12 primitive topology type.
    pub topology: u8,
    pub sample_mask: u32,
    pub samples: u32,
    pub quality: u32,
    pub inputs: Vec<InputElement>,
}

impl PipelineMeta {
    pub fn parse(meta: &[u8]) -> Result<PipelineMeta, ShaderError> {
        let r = |at| u32_at(meta, at);
        let byte = |at: usize| meta.get(at).copied().ok_or(Malformed("pipeline metadata out of bounds"));
        let count = byte(0x25)?;
        if count > 8 {
            return Err(Malformed("more than 8 render targets"));
        }
        let size = r(0x38)? as usize;
        let at = 0x40 + r(0x3c)? as usize;
        let layout = meta
            .get(at..at.saturating_add(size))
            .ok_or(Malformed("input layout out of bounds"))?;
        let elements = u32_at(layout, 0)? as usize;
        if elements > 32 {
            return Err(Malformed("implausible input element count"));
        }
        let mut inputs = Vec::new();
        let mut p = 4;
        for _ in 0..elements {
            let n = u32_at(layout, p)? as usize;
            let name = layout
                .get(p + 4..p + 4 + n)
                .ok_or(Malformed("input element name out of bounds"))?;
            let name = name.split(|&b| b == 0).next().unwrap_or(&[]);
            let f = p + 4 + n;
            inputs.push(InputElement {
                name: String::from_utf8_lossy(name).into_owned(),
                index: u32_at(layout, f)?,
                format: u32_at(layout, f + 4)?,
                slot: u32_at(layout, f + 8)?,
                offset: u32_at(layout, f + 12)?,
                per_instance: u32_at(layout, f + 16)? == 1,
                step: u32_at(layout, f + 20)?,
            });
            p = f + 24;
        }
        Ok(PipelineMeta {
            targets: meta[0x10..0x10 + usize::from(count)].to_vec(),
            depth_format: byte(0x24)?,
            topology: byte(0x26)?,
            sample_mask: r(0x1c)?,
            samples: r(0x28)?,
            quality: r(0x2c)?,
            inputs,
        })
    }
}

/// An attribute of the host's input assembler for the vertex program, with
/// the semantic [`FETCH_SEMANTIC`] and index `index`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostInput {
    pub index: u32,
    /// DXGI format (PC numbering).
    pub format: u32,
    pub slot: u32,
    pub offset: u32,
    pub per_instance: bool,
    pub step: u32,
}

/// The pipeline put back together.
#[derive(Debug, Clone)]
pub struct FspxGraphics {
    /// The vertex program's container.
    pub vs: Vec<u8>,
    pub ps: Option<Vec<u8>>,
    pub inputs: Vec<HostInput>,
    pub registers: GraphicsRegisters,
    pub meta: PipelineMeta,
}

/// How a fetch converts what it loads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Fetched {
    /// Raw dwords.
    Raw,
    /// A GFX10 buffer format.
    Format(u8),
}

/// One distinct attribute fetch: from vertex buffer `slot` at `offset`
/// bytes, `channels` channels, into VGPRs from `vgpr` on (after
/// [`undo_fetch`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Fetch {
    slot: u32,
    offset: u32,
    channels: u8,
    kind: Fetched,
    vgpr: u8,
}

impl Fetch {
    /// The host format and the signature's component type (9 float, 5
    /// uint, 4 sint).
    fn host_format(&self) -> Result<(u32, u8), ShaderError> {
        const UNSUPPORTED: ShaderError = ShaderError::Unsupported {
            offset: 0,
            what: "a vertex fetch format without a host vertex format",
        };
        if self.kind == Fetched::Raw {
            return Ok(([42, 17, 7, 3][usize::from(self.channels) - 1], 5));
        }
        let Fetched::Format(f) = self.kind else { unreachable!() };
        // (GFX10 format, DXGI format): those the input assembler converts
        // the same way.
        let dxgi = match f {
            1 => 61,  // 8 unorm
            2 => 63,  // 8 snorm
            5 => 62,  // 8 uint
            6 => 64,  // 8 sint
            7 => 56,  // 16 unorm
            8 => 58,  // 16 snorm
            11 => 57, // 16 uint
            12 => 59, // 16 sint
            13 => 54, // 16 float
            14 => 49, // 8_8 unorm
            15 => 51,
            18 => 50,
            19 => 52,
            20 => 42, // 32 uint
            21 => 43,
            22 => 41,
            23 => 35, // 16_16 unorm
            24 => 37,
            27 => 36,
            28 => 38,
            29 => 34, // 16_16 float
            36 => 26, // 10_11_11 float: R11G11B10_FLOAT
            50 => 24, // 2_10_10_10 unorm: R10G10B10A2_UNORM
            54 => 25, // 2_10_10_10 uint
            56 => 28, // 8_8_8_8 unorm
            57 => 31,
            60 => 30,
            61 => 32,
            62 => 17, // 32_32 uint
            63 => 18,
            64 => 16,
            65 => 11, // 16_16_16_16 unorm
            66 => 13,
            69 => 12,
            70 => 14,
            71 => 10, // 16_16_16_16 float
            72 => 7,  // 32_32_32 uint
            73 => 8,
            74 => 6,
            75 => 3, // 32_32_32_32 uint
            76 => 4,
            77 => 2,
            _ => return Err(UNSUPPORTED),
        };
        let comp = match dxgi {
            62 | 57 | 50 | 42 | 36 | 25 | 30 | 17 | 12 | 7 | 3 => 5,
            64 | 59 | 52 | 43 | 38 | 32 | 18 | 14 | 8 | 4 => 4,
            _ => 9,
        };
        Ok((dxgi, comp))
    }
}

/// The SGPRs and VGPRs an operand names (scalar codes below 106 only).
fn scalars(op: &Operand) -> std::ops::Range<u8> {
    match *op {
        Operand::Scalar { code, dwords } if code < 106 => code..(code + dwords).min(106),
        _ => 0..0,
    }
}

fn vectors(op: &Operand) -> std::ops::Range<u16> {
    match *op {
        Operand::Vector { reg, dwords } => u16::from(reg)..u16::from(reg) + u16::from(dwords),
        _ => 0..0,
    }
}

/// The operands an instruction reads and those it writes.
fn reads_writes(inst: &Instruction, f: &Fields) -> (Vec<Operand>, Vec<Operand>) {
    let name = inst.name().unwrap_or("");
    let stores = name.contains("store") || name.contains("atomic");
    let mut r = Vec::new();
    let mut w = Vec::new();
    match f {
        Fields::Sop { dst, src, .. } => {
            r.extend(src.iter().copied());
            w.extend(*dst);
        }
        Fields::Sopp { .. } => {}
        Fields::Smem { data, base, soffset, .. } => {
            r.extend([*base, *soffset]);
            if stores {
                r.extend(*data);
            } else {
                w.extend(*data);
            }
        }
        Fields::Valu(v) => {
            r.extend(v.src.iter().copied());
            w.extend(v.dst);
            w.extend(v.carry);
        }
        Fields::Vintrp { dst, src, .. } => {
            r.push(*src);
            // v_interp_p2 accumulates into its destination.
            r.push(*dst);
            w.push(*dst);
        }
        Fields::Ds { dst, addr, data, .. } => {
            r.extend(*addr);
            r.extend(data.iter().copied());
            w.extend(*dst);
        }
        Fields::Buffer { data, addr, rsrc, soffset, .. } => {
            r.extend([*addr, *rsrc, *soffset]);
            if stores {
                r.extend(*data);
            }
            if !stores || name.contains("atomic") {
                w.extend(*data);
            }
        }
        Fields::Image { data, addr, rsrc, sampler, .. } => {
            r.extend(addr.iter().copied());
            r.push(*rsrc);
            r.extend(*sampler);
            if stores {
                r.push(*data);
            }
            if !stores || name.contains("atomic") {
                w.push(*data);
            }
        }
        Fields::Flat { dst, addr, data, saddr, .. } => {
            r.extend(*addr);
            r.extend(*data);
            r.extend(*saddr);
            w.extend(*dst);
        }
        Fields::Exp { src, .. } => r.extend(src.iter().flatten().copied()),
    }
    (r, w)
}

/// `v_mov_b32 v<dst>, v<src>` (VOP1).
fn v_mov(dst: u16, src: u16) -> u32 {
    0x7E00_0200 | u32::from(dst) << 17 | (256 + u32::from(src))
}

/// `s_nop 0`.
const S_NOP: u32 = 0xBF80_0000;

/// The vertex program `code` without its own vertex fetch (see the module
/// notes): the rewritten code and the distinct fetches, their VGPRs from
/// `first_vgpr` on. `wave64` sizes lane masks for decoding.
fn undo_fetch(code: &[u8], wave64: bool, first_vgpr: u8) -> Result<(Vec<u8>, Vec<Fetch>), ShaderError> {
    let unsupported = |offset, what| ShaderError::Unsupported { offset, what };
    let list = gfx10::decode(code)?;
    if let Some(i) = list.iter().find(|i| {
        matches!(
            i.name(),
            Some("s_getpc_b64" | "s_setpc_b64" | "s_swappc_b64" | "s_call_b64")
        )
    }) {
        return Err(unsupported(i.offset, "program-counter arithmetic in a vertex program that fetches"));
    }
    // SGPRs holding (part of) the table's address, and descriptor dwords
    // loaded from it: (slot, dword).
    let mut table = [false; 106];
    table[0] = true;
    table[1] = true;
    let mut desc: [Option<(u32, u8)>; 106] = [None; 106];
    let mut fetches: Vec<Fetch> = Vec::new();
    // Per instruction: its replacement words, if any.
    let mut replace: Vec<Option<Vec<u32>>> = vec![None; list.len()];
    let mut branched = false;
    let mut next_vgpr = u16::from(first_vgpr);
    for (k, inst) in list.iter().enumerate() {
        let f = inst.fields(wave64);
        let name = inst.name().unwrap_or("");
        let (reads, writes) = reads_writes(inst, &f);
        let reads_table = reads.iter().any(|o| scalars(o).any(|s| table[usize::from(s)]));
        let reads_desc = reads.iter().any(|o| scalars(o).any(|s| desc[usize::from(s)].is_some()));
        let nops = |inst: &Instruction| Some(vec![S_NOP; inst.words.len()]);
        let mut handled = false;
        if (reads_table || reads_desc) && branched {
            return Err(unsupported(inst.offset, "a vertex fetch after a branch"));
        }
        match (&f, name) {
            (Fields::Sop { dst: Some(d), src, .. }, "s_mov_b64" | "s_mov_b32")
                if reads_table && src.len() == 1 && scalars(&src[0]).all(|s| table[usize::from(s)]) =>
            {
                for s in scalars(d) {
                    table[usize::from(s)] = true;
                    desc[usize::from(s)] = None;
                }
                replace[k] = nops(inst);
                handled = true;
            }
            // The high half's address bits: s_bfe_u32 hi, hi, 8 bits.
            (Fields::Sop { dst: Some(d), src, .. }, "s_bfe_u32" | "s_and_b32")
                if reads_table && src.first() == Some(d) && scalars(d).all(|s| table[usize::from(s)]) =>
            {
                replace[k] = nops(inst);
                handled = true;
            }
            (Fields::Smem { data: Some(data), base, offset, soffset, .. }, _)
                if name.starts_with("s_load_dword") && reads_table =>
            {
                let base_ok = scalars(base).len() == 2 && scalars(base).all(|s| table[usize::from(s)]);
                let soffset_ok = matches!(soffset, Operand::Scalar { code: NULL, .. }) || *soffset == Operand::Const(128);
                if !base_ok || !soffset_ok || *offset < 0 || offset % 16 != 0 {
                    return Err(unsupported(inst.offset, "a vertex buffer descriptor load of another form"));
                }
                for (j, s) in scalars(data).enumerate() {
                    table[usize::from(s)] = false;
                    desc[usize::from(s)] = Some((*offset as u32 / 16 + j as u32 / 4, (j % 4) as u8));
                }
                replace[k] = nops(inst);
                handled = true;
            }
            (Fields::Buffer { data: Some(data), rsrc, soffset, offset, offen, idxen, format, lds, tfe, .. }, _)
                if reads_desc =>
            {
                let channels = match name {
                    "buffer_load_dword" | "tbuffer_load_format_x" => 1,
                    "buffer_load_dwordx2" | "tbuffer_load_format_xy" => 2,
                    "buffer_load_dwordx3" | "tbuffer_load_format_xyz" => 3,
                    "buffer_load_dwordx4" | "tbuffer_load_format_xyzw" => 4,
                    _ => return Err(unsupported(inst.offset, "a vertex fetch instruction")),
                };
                let regs: Vec<u8> = scalars(rsrc).collect();
                let slot = desc[usize::from(regs[0])].map(|d| d.0);
                let whole = regs.len() == 4
                    && regs.iter().enumerate().all(|(j, &s)| desc[usize::from(s)] == slot.map(|t| (t, j as u8)));
                let soffset_ok = matches!(soffset, Operand::Scalar { code: NULL, .. }) || *soffset == Operand::Const(128);
                if !whole || !soffset_ok || *offen || !*idxen || *lds || *tfe || vectors(data).len() != channels {
                    return Err(unsupported(inst.offset, "a vertex fetch of another form"));
                }
                let kind = match format {
                    Some(f) => Fetched::Format(*f),
                    None => Fetched::Raw,
                };
                let (slot, offset) = (slot.expect("whole"), u32::from(*offset));
                let at = match fetches
                    .iter()
                    .position(|f| (f.slot, f.offset, f.kind) == (slot, offset, kind))
                {
                    Some(i) if fetches[i].channels >= channels as u8 => i,
                    Some(_) => return Err(unsupported(inst.offset, "one attribute fetched with two widths")),
                    None => {
                        if next_vgpr + channels as u16 > 256 {
                            return Err(unsupported(inst.offset, "no VGPRs left for the fetched attributes"));
                        }
                        fetches.push(Fetch { slot, offset, channels: channels as u8, kind, vgpr: next_vgpr as u8 });
                        next_vgpr += channels as u16;
                        fetches.len() - 1
                    }
                };
                let from = u16::from(fetches[at].vgpr);
                replace[k] = Some(vectors(data).enumerate().map(|(j, v)| v_mov(v, from + j as u16)).collect());
                handled = true;
            }
            _ => {}
        }
        if !handled && (reads_table || reads_desc) {
            return Err(unsupported(inst.offset, "the vertex buffer table read otherwise than to fetch"));
        }
        if !handled {
            for o in &writes {
                for s in scalars(o) {
                    table[usize::from(s)] = false;
                    desc[usize::from(s)] = None;
                }
            }
        }
        if inst.encoding == Encoding::Sopp && (name == "s_branch" || name.starts_with("s_cbranch_")) {
            branched = true;
        }
    }
    // The vertex index (v0 + base vertex in s2) is read by the fetches
    // alone: its addition goes too, s2 being no parameter of the host's.
    for (k, inst) in list.iter().enumerate() {
        let f = inst.fields(wave64);
        let Fields::Valu(v) = &f else { continue };
        if inst.name() != Some("v_add_nc_u32") || !v.src.iter().any(|o| scalars(o).eq(2..3)) {
            continue;
        }
        let Some(dst) = v.dst else { continue };
        let x = vectors(&dst);
        let mut only_fetches = true;
        for (j, later) in list.iter().enumerate().skip(k + 1) {
            let lf = later.fields(wave64);
            let (r, w) = reads_writes(later, &lf);
            let reads = r.iter().any(|o| vectors(o).any(|q| x.contains(&q)));
            let fetch_addr = matches!(&lf, Fields::Buffer { addr, .. } if vectors(addr).eq(x.clone())) && replace[j].is_some();
            if reads && !fetch_addr {
                only_fetches = false;
                break;
            }
            if w.iter().any(|o| vectors(o).any(|q| x.contains(&q))) || later.encoding == Encoding::Sopp && later.name().is_some_and(|n| n == "s_branch" || n.starts_with("s_cbranch_") || n.starts_with("s_endpgm")) {
                break;
            }
        }
        if only_fetches {
            replace[k] = Some(vec![S_NOP; inst.words.len()]);
        }
    }
    // Laid out again, branches moved with their targets.
    let mut at = vec![0usize; list.len()];
    let mut out: Vec<u32> = Vec::with_capacity(code.len() / 4 + 16);
    let word_at = |o: usize| u32::from_le_bytes(code[o..o + 4].try_into().expect("4 bytes"));
    let mut old_end = 0;
    for (k, inst) in list.iter().enumerate() {
        // Bytes no path reaches (data) as they were.
        for o in (old_end..inst.offset).step_by(4) {
            out.push(word_at(o));
        }
        at[k] = out.len() * 4;
        match &replace[k] {
            Some(words) => out.extend(words),
            None => out.extend(&inst.words),
        }
        old_end = inst.offset + 4 * inst.words.len();
    }
    for o in (old_end..code.len()).step_by(4) {
        out.push(word_at(o));
    }
    let new_at = |old: usize| list.iter().position(|i| i.offset == old).map(|k| at[k]);
    for (k, inst) in list.iter().enumerate() {
        let name = inst.name().unwrap_or("");
        if inst.encoding != Encoding::Sopp || !(name == "s_branch" || name.starts_with("s_cbranch_")) {
            continue;
        }
        let old_target = (inst.offset as i64 + 4 + 4 * i64::from(inst.words[0] as u16 as i16)) as usize;
        let target = new_at(old_target).ok_or(unsupported(inst.offset, "a branch into code no path reaches"))?;
        let delta = (target as i64 - (at[k] as i64 + 4)) / 4;
        let delta = i16::try_from(delta).map_err(|_| unsupported(inst.offset, "a branch out of reach once moved"))?;
        let w = &mut out[at[k] / 4];
        *w = (*w & 0xFFFF_0000) | u32::from(delta as u16);
    }
    Ok((out.iter().flat_map(|w| w.to_le_bytes()).collect(), fetches))
}

/// Integer DXGI formats (render targets): (uint, sint).
fn integer_target(format: u8) -> Option<u8> {
    match format {
        3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62 => Some(5),
        4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => Some(4),
        _ => None,
    }
}

/// VGPRs a program uses by its RSRC1 (granules of 4, or 8 in wave32).
fn rsrc1_vgprs(rsrc1: u32, wave64: bool) -> u16 {
    (((rsrc1 & 0x3F) + 1) * if wave64 { 4 } else { 8 }).min(256) as u16
}

fn sig(name: &str, index: u32, kind: u8, comp: u8, row: u32, cols: u8) -> SigElement {
    SigElement {
        name: name.into(),
        index,
        kind,
        comp,
        interp: 0,
        row: Some(row),
        col: 0,
        cols,
        usage: 0,
        half: false,
    }
}

/// Columns a channel mask needs from x.
fn cols(mask: u8) -> u8 {
    (8 - mask.leading_zeros() as u8).max(1)
}

/// The stage data entry ([`FSPX_STAGE`]): stage, wave64, VGPRs, user SGPRs,
/// SPI_PS_INPUT_ENA, DB_SHADER_CONTROL, then two lists of 4-byte entries
/// with their counts first: vertex inputs (row, mask, VGPR, 0) and outputs
/// (row, parameter, 0, 0), or pixel inputs (row, mask, interpolant, bit 0
/// flat) and nothing.
#[allow(clippy::too_many_arguments)]
fn stage_entry(stage: u32, wave64: bool, vgprs: u16, user_sgprs: u8, ena: u32, db: u32, a: &[[u8; 4]], b: &[[u8; 4]]) -> Vec<u8> {
    let mut e = Vec::new();
    for v in [stage, u32::from(wave64), u32::from(vgprs), u32::from(user_sgprs), ena, db, a.len() as u32] {
        e.extend(v.to_le_bytes());
    }
    e.extend(a.iter().flatten());
    e.extend((b.len() as u32).to_le_bytes());
    e.extend(b.iter().flatten());
    e
}

/// An FSPX blob of `entries` (kind, data).
fn fspx_blob(entries: &[(u32, &[u8])]) -> Result<Vec<u8>, ShaderError> {
    let table = FSPX_HEADER + 16 * entries.len();
    let total = table + entries.iter().map(|e| e.1.len().next_multiple_of(4)).sum::<usize>();
    let total32 = u32::try_from(total).map_err(|_| Malformed("FSPX blob too large"))?;
    let mut fspx = Vec::with_capacity(total);
    fspx.extend_from_slice(b"FSPX");
    fspx.extend_from_slice(&FSPX_VERSION.to_le_bytes());
    fspx.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    fspx.extend_from_slice(&total32.to_le_bytes());
    let mut offset = table;
    for (kind, blob) in entries {
        fspx.extend_from_slice(&kind.to_le_bytes());
        fspx.extend_from_slice(&(offset as u32).to_le_bytes());
        fspx.extend_from_slice(&(blob.len() as u32).to_le_bytes());
        fspx.extend_from_slice(&0u32.to_le_bytes());
        offset += blob.len().next_multiple_of(4);
    }
    for (_, blob) in entries {
        fspx.extend_from_slice(blob);
        fspx.resize(fspx.len().next_multiple_of(4), 0);
    }
    Ok(fspx)
}

/// The program's code as the metadata sizes it.
fn sized_code<'a>(code: &'a [u8], meta: &[u8]) -> Result<&'a [u8], ShaderError> {
    if u32_at(meta, 0)? != 2 {
        return Err(Malformed("unknown graphics program metadata version"));
    }
    let dwords = u32_at(meta, 8)? as usize;
    code.get(..dwords * 4).ok_or(Malformed("graphics program code shorter than its metadata says"))
}

/// The exports of `code`: (target, channel mask, compressed).
fn exports(code: &[u8], wave64: bool) -> Result<Vec<(u8, u8, bool)>, ShaderError> {
    Ok(gfx10::decode(code)?
        .iter()
        .filter_map(|i| match i.fields(wave64) {
            Fields::Exp { target, src, compr, .. } => {
                let mask = (0..4).filter(|&c| src[c].is_some()).fold(0u8, |m, c| m | 1 << c);
                Some((target, mask, compr))
            }
            _ => None,
        })
        .collect())
}

/// The pipeline's stages as containers the translator takes (see the
/// module notes), and the host input layout of its vertex program.
pub fn fspx_graphics(parts: &FspxGraphicsParts<'_>) -> Result<FspxGraphics, ShaderError> {
    let unsupported = |what| ShaderError::Unsupported { offset: 0, what };
    let regs = GraphicsRegisters::parse(parts.packet)?;
    let meta = PipelineMeta::parse(parts.pipeline_metadata)?;

    // The vertex program.
    let (vs_code, vs_meta) = parts.vs;
    let vs_code = sized_code(vs_code, vs_meta)?;
    let vs_wave64 = regs.stages_en & 1 << 23 == 0;
    let vs_vgprs = rsrc1_vgprs(regs.vs_rsrc1, vs_wave64);
    let vs_user = (regs.vs_rsrc2 >> 1 & 0x1F) as u8;
    let (vs_code, fetches) = undo_fetch(vs_code, vs_wave64, vs_vgprs.min(255) as u8)?;
    let vs_exports = exports(&vs_code, vs_wave64)?;
    if !vs_exports.iter().any(|e| e.0 == 12) {
        return Err(unsupported("a vertex program without a position export"));
    }
    let params = regs.vs_params();
    // Channels written per parameter.
    let mut written = vec![0u8; params as usize];
    // Clip and cull distances (pos1, pos2): the clip distances first, then
    // those that only cull (the console enables culling for the clip
    // distances too), as the translation takes them in semantic order.
    let out_cntl = regs.pa_cl_vs_out_cntl;
    if out_cntl & !(0xFFFF | 3 << 22 | 1 << 24) != 0 {
        return Err(unsupported("a vertex program with point size, edge flag or render target index outputs"));
    }
    let clip = (out_cntl & 0xFF).count_ones() as u8;
    let cull = (out_cntl >> 8 & 0xFF & !(out_cntl & 0xFF)).count_ones() as u8;
    for &(target, mask, compr) in &vs_exports {
        match target {
            12 => {}
            13 | 14 if clip + cull > 0 && !compr => {}
            13..=16 => return Err(unsupported("clip, cull or point-size exports of a deserialized vertex program")),
            32..=63 => {
                let n = usize::from(target - 32);
                if compr {
                    return Err(unsupported("a 16-bit parameter export"));
                }
                *written.get_mut(n).ok_or(unsupported("a parameter export past the parameter count"))? |= mask;
            }
            _ => return Err(unsupported("an export target of a vertex program")),
        }
    }
    let mut isg1 = Vec::new();
    let mut inputs = Vec::new();
    let mut vs_inputs = Vec::new();
    for (i, f) in fetches.iter().enumerate() {
        let (format, comp) = f.host_format()?;
        let mask = (1u8 << f.channels) - 1;
        isg1.push(sig(FETCH_SEMANTIC, i as u32, 0, comp, i as u32, f.channels));
        vs_inputs.push([i as u8, mask, f.vgpr, 0]);
        let class = meta.inputs.iter().find(|e| e.slot == f.slot);
        inputs.push(HostInput {
            index: i as u32,
            format,
            slot: f.slot,
            offset: f.offset,
            per_instance: class.is_some_and(|e| e.per_instance),
            step: class.map_or(0, |e| e.step),
        });
    }
    let vs_vgprs_all = fetches
        .iter()
        .map(|f| u16::from(f.vgpr) + u16::from(f.channels))
        .max()
        .unwrap_or(vs_vgprs)
        .max(vs_vgprs);
    let mut osg1 = vec![sig("SV_Position", 0, 3, 9, 0, 4)];
    let mut vs_outputs = Vec::new();
    for (n, &mask) in written.iter().enumerate() {
        if mask == 0 {
            continue;
        }
        osg1.push(sig("TEXCOORD", n as u32, 0, 9, n as u32 + 1, cols(mask)));
        vs_outputs.push([n as u8 + 1, n as u8, 0, 0]);
    }
    let mut row = params + 1;
    for (name, kind, count) in [("SV_ClipDistance", 6, clip), ("SV_CullDistance", 7, cull)] {
        // Four a row.
        for k in 0..count.div_ceil(4) {
            osg1.push(sig(name, u32::from(k), kind, 9, row, (count - 4 * k).min(4)));
            row += 1;
        }
    }
    let vs_entry = stage_entry(STAGE_VS, vs_wave64, vs_vgprs_all, vs_user, 0, 0, &vs_inputs, &vs_outputs);
    let vs_fspx = fspx_blob(&[
        (FSPX_PACKET, parts.packet),
        (1, parts.pipeline_metadata),
        (FSPX_CODE, &vs_code),
        (FSPX_METADATA, vs_meta),
        (FSPX_STAGE, &vs_entry),
    ])?;
    let vs = crate::emit::build_container(&[
        (b"ACCC", &vs_fspx),
        (b"ISG1", &signature(&isg1, true)),
        (b"OSG1", &signature(&osg1, false)),
    ]);
    fspx_program(&vs_fspx)?;

    // The pixel program.
    let ps = match parts.ps {
        None => None,
        Some((ps_code, ps_meta)) => {
            let ps_code = sized_code(ps_code, ps_meta)?;
            let wave64 = regs.ps_in_control & 1 << 15 == 0;
            let vgprs = rsrc1_vgprs(regs.ps_rsrc1, wave64);
            let user = (regs.ps_rsrc2 >> 1 & 0x1F) as u8;
            // Barycentrics, line stipple (enabled alone where a program reads
            // no input: the hardware wants one), position, front face and the
            // fixed-point position.
            if regs.ps_input_ena & !0x9FFF != 0 {
                return Err(ShaderError::Unsupported {
                    offset: regs.ps_input_ena as usize,
                    what: "a pixel program input other than barycentrics, position and front face (offset: SPI_PS_INPUT_ENA)",
                });
            }
            let mut isg1 = vec![sig("SV_Position", 0, 3, 9, 0, 4)];
            let mut ps_inputs = Vec::new();
            for (i, &cntl) in regs.ps_input_cntl.iter().enumerate() {
                let param = cntl & 0x3F;
                if param >= 0x20 || cntl & 1 << 20 != 0 {
                    return Err(unsupported("a pixel interpolant of a default value or 16 bits"));
                }
                let mask = written
                    .get(param as usize)
                    .copied()
                    .filter(|&m| m != 0)
                    .ok_or(unsupported("a pixel interpolant the vertex program does not export"))?;
                if !isg1.iter().any(|e: &SigElement| e.row == Some(param + 1)) {
                    isg1.push(sig("TEXCOORD", param, 0, 9, param + 1, cols(mask)));
                }
                ps_inputs.push([param as u8 + 1, mask, i as u8, u8::from(cntl & 1 << 10 != 0)]);
            }
            if regs.ps_input_ena & 1 << 12 != 0 {
                let row = isg1.iter().filter_map(|e| e.row).max().unwrap_or(0) + 1;
                isg1.push(sig("SV_IsFrontFace", 0, 13, 5, row, 1));
            }
            let mut osg1 = Vec::new();
            let mut halves = Vec::new();
            for (target, _, compr) in exports(ps_code, wave64)? {
                let n = match target {
                    0..=7 => target,
                    9 => continue,
                    _ => return Err(unsupported("a depth or other export of a deserialized pixel program")),
                };
                let format = regs.col_format >> (4 * n) & 0xF;
                let half = match (format, compr) {
                    (4, true) => true,
                    (1 | 2 | 3 | 9, false) => false,
                    (0, _) => continue,
                    _ => return Err(unsupported("a pixel export of a 16-bit normalized or integer format")),
                };
                if osg1.iter().any(|e: &SigElement| e.row == Some(u32::from(n))) {
                    continue;
                }
                let rt = meta.targets.get(usize::from(n)).copied().unwrap_or(0);
                let comp = integer_target(rt).unwrap_or(9);
                if half && comp != 9 {
                    return Err(unsupported("a 16-bit float export to an integer target"));
                }
                osg1.push(sig("SV_Target", u32::from(n), 16, comp, u32::from(n), 4));
                if half {
                    halves.push(u32::from(n));
                }
            }
            let mut osg1 = signature(&osg1, false);
            mark_halves(&mut osg1, &halves);
            let entry = stage_entry(STAGE_PS, wave64, vgprs, user, regs.ps_input_ena, regs.db_shader_control, &ps_inputs, &[]);
            let fspx = fspx_blob(&[
                (FSPX_PACKET, parts.packet),
                (1, parts.pipeline_metadata),
                (FSPX_CODE, ps_code),
                (FSPX_METADATA, ps_meta),
                (FSPX_STAGE, &entry),
            ])?;
            fspx_program(&fspx)?;
            Some(crate::emit::build_container(&[
                (b"ACCC", &fspx),
                (b"ISG1", &signature(&isg1, true)),
                (b"OSG1", &osg1),
            ]))
        }
    };
    Ok(FspxGraphics {
        vs,
        ps,
        inputs,
        registers: regs,
        meta,
    })
}

/// Marks the render targets `rows` 16-bit floats in an `OSG1` part (the
/// minimum-precision component type 6): their exports carry two halves a
/// dword (`compr`), which the translation widens.
fn mark_halves(part: &mut [u8], rows: &[u32]) {
    let count = u32::from_le_bytes(part[0..4].try_into().expect("count")) as usize;
    for i in 0..count {
        let at = 8 + 32 * i;
        let sv = u32::from_le_bytes(part[at + 12..at + 16].try_into().expect("sv"));
        let row = u32::from_le_bytes(part[at + 20..at + 24].try_into().expect("row"));
        if sv == 64 && rows.contains(&row) {
            part[at + 16..at + 20].copy_from_slice(&6u32.to_le_bytes());
        }
    }
}

/// The program of a graphics FSPX blob (one [`fspx_graphics`] made).
pub(super) fn fspx_graphics_program(
    stage: &[u8],
    code: &[u8],
    meta: &[u8],
) -> Result<NativeProgram, ShaderError> {
    let kind = u32_at(stage, 0)?;
    let wave64 = u32_at(stage, 4)? != 0;
    let vgprs = u32_at(stage, 8)?.min(256) as u16;
    let user_sgprs = u32_at(stage, 12)? as u8;
    let ena = u32_at(stage, 16)?;
    let db = u32_at(stage, 20)?;
    let n = u32_at(stage, 24)? as usize;
    let a = stage.get(28..28 + 4 * n).ok_or(Malformed("graphics stage data out of bounds"))?;
    let m = u32_at(stage, 28 + 4 * n)? as usize;
    let b = stage
        .get(32 + 4 * n..32 + 4 * n + 4 * m)
        .ok_or(Malformed("graphics stage data out of bounds"))?;
    if u32_at(meta, 0)? != 2 {
        return Err(Malformed("unknown graphics program metadata version"));
    }
    let first = meta.get(0x0d).copied().unwrap_or(0) & 0x3F;
    let (layout, used) = fspx_resources(meta, 0x10, first, user_sgprs, true)?;
    let (stage, io) = match kind {
        STAGE_VS => (
            HwStage::Vs,
            StageIo::Vs {
                inputs: a
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|e| VsInput { usage: Usage::Generic, row: e[0], mask: e[1], vgpr: e[2] })
                    .collect(),
                outputs: b
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|e| VsOutput { usage: Usage::Generic, row: e[0], param: e[1], fp16: false, pack2: false })
                    .collect(),
            },
        ),
        STAGE_PS => (
            HwStage::Ps,
            StageIo::Ps {
                inputs: a
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|e| PsInput {
                        usage: Usage::Generic,
                        row: e[0],
                        mask: e[1],
                        attr: e[2],
                        flat: e[3] & 1 != 0,
                        fp16: false,
                        pack2: false,
                        row2: 0,
                    })
                    .collect(),
                input_addr: ena,
                db_shader_control: db,
                patches: Vec::new(),
            },
        ),
        _ => return Err(Malformed("unknown graphics stage")),
    };
    Ok(NativeProgram {
        stage,
        wave64,
        vgprs,
        layout,
        used,
        io,
        code: code.to_vec(),
    })
}

#[cfg(test)]
mod tests;
