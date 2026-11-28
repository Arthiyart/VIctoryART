//! Synthetic parts in the layouts the module notes give (no title data).

use super::*;

const S_ENDPGM: u32 = 0xBF81_0000;

/// `s_mov_b64 s[12:13], s[0:1]`, `s_bfe_u32 s13, s13, 0x80000`,
/// `s_load_dwordx4 s[12:15], s[12:13], null`, `v_add_nc_u32 v0, s2, v0`:
/// the vertex program's fetch preamble (descriptor of slot 0 in s[12:15]).
const PREAMBLE: [u32; 7] = [0xBE8C_0400, 0x938D_FF0D, 0x0008_0000, 0xF408_0306, 0xFA00_0000, 0x4A00_0002, 0xBF8C_0000];
/// `buffer_load_dwordx3 v[1:3], v0, s[12:15], 0 idxen`.
const FETCH_X3: [u32; 2] = [0xE03C_2000, 0x8003_0100];
/// `tbuffer_load_format_xyzw v[4:7], v0, s[12:15], 0 idxen offset:12
/// format:[BUF_FMT_8_8_8_8_UNORM]` (format 56).
const FETCH_RGBA8: [u32; 2] = [0xE803_200C | 56 << 19, 0x8003_0400];

/// `exp pos0, v1, v2, v3, v3 done`.
const EXP_POS: [u32; 2] = [0xF800_08CF, 0x0303_0201];
/// `exp param0, v4, v5, off, off`.
const EXP_PARAM0: [u32; 2] = [0xF800_0203, 0x0000_0504];

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn names(code: &[u8]) -> Vec<String> {
    gfx10::decode(code)
        .unwrap()
        .iter()
        .map(|i| i.text(false))
        .collect()
}

#[test]
fn the_encodings_used_here_decode_as_meant() {
    let mut words = PREAMBLE.to_vec();
    words.extend(FETCH_X3);
    words.extend(FETCH_RGBA8);
    words.extend(EXP_POS);
    words.extend(EXP_PARAM0);
    words.push(S_ENDPGM);
    let text = names(&bytes(&words));
    assert_eq!(text[0], "s_mov_b64 s[12:13], s[0:1]");
    assert!(text[1].starts_with("s_bfe_u32 s13, s13"), "{}", text[1]);
    assert_eq!(text[2], "s_load_dwordx4 s[12:15], s[12:13], null");
    assert_eq!(text[3], "v_add_nc_u32 v0, s2, v0");
    assert!(text[5].starts_with("buffer_load_dwordx3 v[1:3], v0, s[12:15], 0 idxen"), "{}", text[5]);
    assert!(text[6].starts_with("tbuffer_load_format_xyzw v[4:7], v0, s[12:15], 0 idxen offset:12"), "{}", text[6]);
    assert!(text[7].starts_with("exp pos0"), "{}", text[7]);
    assert!(text[8].starts_with("exp param0"), "{}", text[8]);
}

/// The fetch preamble becomes no-ops, each load moves from VGPRs above
/// the program's own, and a branch over the moved code keeps its target.
#[test]
fn fetches_become_moves_from_input_vgprs() {
    let mut words = PREAMBLE.to_vec();
    words.extend(FETCH_X3);
    words.extend(FETCH_RGBA8);
    // The same attribute again: the same VGPRs.
    words.extend(FETCH_X3);
    // s_cbranch_scc0 over the next instruction, to the position export.
    words.push(0xBF84_0001);
    words.push(S_NOP);
    words.extend(EXP_POS);
    words.push(S_ENDPGM);
    let (code, fetches) = undo_fetch(&bytes(&words), false, 16).unwrap();
    assert_eq!(
        fetches,
        vec![
            Fetch { slot: 0, offset: 0, channels: 3, kind: Fetched::Raw, vgpr: 16 },
            Fetch { slot: 0, offset: 12, channels: 4, kind: Fetched::Format(56), vgpr: 19 },
        ]
    );
    let text = names(&code);
    // Preamble: 1 + 2 (literal) + 2 (load) + 1 (add) words of s_nop, then s_waitcnt.
    assert!(text[..6].iter().all(|t| t.starts_with("s_nop")), "{text:?}");
    assert!(text[6].starts_with("s_waitcnt"));
    assert_eq!(&text[7..10], ["v_mov_b32 v1, v16", "v_mov_b32 v2, v17", "v_mov_b32 v3, v18"]);
    assert_eq!(text[10..14], ["v_mov_b32 v4, v19", "v_mov_b32 v5, v20", "v_mov_b32 v6, v21", "v_mov_b32 v7, v22"]);
    assert_eq!(text[14], "v_mov_b32 v1, v16");
    assert!(text[17].starts_with("s_cbranch_scc0"), "{text:?}");
    // Its target is still the export.
    let list = gfx10::decode(&code).unwrap();
    let branch = list.iter().find(|i| i.name() == Some("s_cbranch_scc0")).unwrap();
    let target = branch.offset + 4 + 4 * (branch.words[0] as u16 as i16) as usize;
    let at = list.iter().find(|i| i.offset == target).unwrap();
    assert!(at.text(false).starts_with("exp pos0"));
    assert_eq!(Fetch { slot: 0, offset: 0, channels: 3, kind: Fetched::Raw, vgpr: 0 }.host_format().unwrap(), (7, 5));
    assert_eq!(fetches[1].host_format().unwrap(), (28, 9));
}

#[test]
fn other_uses_of_the_vertex_buffer_table_are_refused() {
    // s_mov_b64 s[12:13], s[0:1], then s_add_u32 s12, s12, 16 (an address
    // computed: not a form the module knows).
    let words = [0xBE8C_0400, 0x800C_900C, S_ENDPGM];
    assert!(undo_fetch(&bytes(&words), false, 8).is_err());
    // A fetch after a branch.
    let mut words = vec![0xBF84_0000];
    words.extend(PREAMBLE);
    words.extend(FETCH_X3);
    words.push(S_ENDPGM);
    assert!(undo_fetch(&bytes(&words), false, 8).is_err());
}

/// A register part: the given registers at their offsets, `interp`
/// interpolant controls.
fn packet(set: &[(usize, u32)], cntl: &[u32]) -> Vec<u8> {
    let mut p = vec![0u8; 0x170 + 4 * cntl.len().next_multiple_of(2) + 12];
    let mut put = |at: usize, v: u32| p[at..at + 4].copy_from_slice(&v.to_le_bytes());
    put(0, 0x4005_D808);
    put(4, 4);
    put(0x05c, cntl.len() as u32);
    for &(at, v) in set {
        put(at, v);
    }
    for (i, &c) in cntl.iter().enumerate() {
        put(0x170 + 4 * i, c);
    }
    p
}

/// Pipeline metadata: one render target of `format`, the depth format,
/// triangles, one input element per (name, format, slot, offset).
fn pipeline_meta(format: u8, depth: u8, elements: &[(&str, u32, u32, u32)]) -> Vec<u8> {
    let mut layout = (elements.len() as u32).to_le_bytes().to_vec();
    for &(name, f, slot, offset) in elements {
        layout.extend((name.len() as u32 + 1).to_le_bytes());
        layout.extend(name.as_bytes());
        layout.push(0);
        for v in [0, f, slot, offset, 0, 0] {
            layout.extend(v.to_le_bytes());
        }
    }
    let mut m = vec![0u8; 0x4c];
    m[0x10] = format;
    m[0x1c..0x20].copy_from_slice(&u32::MAX.to_le_bytes());
    m[0x24] = depth;
    m[0x25] = 1;
    m[0x26] = 3;
    m[0x28..0x2c].copy_from_slice(&1u32.to_le_bytes());
    m[0x38..0x3c].copy_from_slice(&(layout.len() as u32).to_le_bytes());
    m[0x3c..0x40].copy_from_slice(&0xcu32.to_le_bytes());
    m.extend(layout);
    m
}

/// Program metadata (version 2) for `dwords` of code, without resources.
fn program_meta(dwords: usize) -> Vec<u8> {
    let mut m = Vec::new();
    for v in [2u32, 0x30 - 0xc, dwords as u32] {
        m.extend(v.to_le_bytes());
    }
    m.extend([0x40, 0x84, 0, 0]);
    let mut hash = vec![0u8; 32];
    hash[0] = 0x43;
    m.extend(hash);
    m
}

#[test]
fn registers_and_pipeline_metadata_parse() {
    let p = packet(&[(0x0b8, 0x0070_07f6), (0x0d0, 0xe501_0504), (0x084, 2)], &[0, 0x401]);
    let r = GraphicsRegisters::parse(&p).unwrap();
    assert_eq!(r.db_depth_control, 0x0070_07f6);
    assert_eq!(r.blend[0], 0xe501_0504);
    assert_eq!(r.ps_input_cntl, [0, 0x401]);
    assert_eq!(r.vs_params(), 2);
    // A part of another size is not this layout.
    assert!(GraphicsRegisters::parse(&p[..p.len() - 4]).is_err());

    let m = PipelineMeta::parse(&pipeline_meta(28, 20, &[("POSITION", 6, 0, 0), ("COLOR", 28, 0, 12)])).unwrap();
    assert_eq!((m.targets.as_slice(), m.depth_format, m.topology), (&[28u8][..], 20, 3));
    assert_eq!(m.inputs.len(), 2);
    assert_eq!(
        m.inputs[1],
        InputElement {
            name: "COLOR".into(),
            index: 0,
            format: 28,
            slot: 0,
            offset: 12,
            per_instance: false,
            step: 0
        }
    );
}

/// A whole pipeline: the vertex program fetches a position and a colour and
/// exports the colour's first two channels; the pixel program interpolates
/// them and exports two halves a dword. Both stages translate.
#[test]
fn a_pipeline_becomes_two_containers_that_translate() {
    let mut vs = PREAMBLE.to_vec();
    vs.extend(FETCH_X3);
    vs.extend(FETCH_RGBA8);
    vs.push(0xBF8C_3F70); // s_waitcnt vmcnt(0)
    vs.extend(EXP_POS);
    vs.extend(EXP_PARAM0);
    vs.push(S_ENDPGM);
    let mut ps = vec![
        0xBEFC_030C, // s_mov_b32 m0, s12
        0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
        0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
        0xC80C_0100, // v_interp_p1_f32 v3, v0, attr0.y
        0xC80D_0101, // v_interp_p2_f32 v3, v1, attr0.y
    ];
    // v_cvt_pkrtz_f16_f32 v2, v2, v3 (VOP2 0x2f)
    ps.push(0x5E04_0702);
    // exp mrt0, v2, v2, off, off done compr vm
    ps.extend([0xF800_1C03, 0x0000_0202]);
    ps.push(S_ENDPGM);
    let regs = packet(
        &[
            (0x038, 0x082c_0341),
            (0x03c, 0x18),
            (0x04c, 0x022c_0341),
            (0x050, 0x18),
            (0x058, 0x2),
            (0x068, 0x10),
            (0x070, 0x4),
            (0x078, 0xf),
            (0x07c, 0x00cc_0010),
            (0x084, 0),
            (0x0b8, 0x0070_07f0),
            (0x0d0, 0x8000_0000),
        ],
        &[0],
    );
    let meta = pipeline_meta(28, 0, &[("POSITION", 6, 0, 0), ("COLOR", 28, 0, 12)]);
    let (vs_code, ps_code) = (bytes(&vs), bytes(&ps));
    let (vs_meta, ps_meta) = (program_meta(vs.len()), program_meta(ps.len()));
    let g = fspx_graphics(&FspxGraphicsParts {
        packet: &regs,
        pipeline_metadata: &meta,
        vs: (&vs_code, &vs_meta),
        ps: Some((&ps_code, &ps_meta)),
    })
    .unwrap();
    assert_eq!(
        g.inputs,
        vec![
            HostInput { index: 0, format: 7, slot: 0, offset: 0, per_instance: false, step: 0 },
            HostInput { index: 1, format: 28, slot: 0, offset: 12, per_instance: false, step: 0 },
        ]
    );
    let program = |c: &[u8]| {
        let c = crate::Container::parse(c).unwrap();
        native_programs(c.part(crate::FourCC::ACCC).unwrap().data).unwrap().pop().unwrap()
    };
    let v = program(&g.vs);
    assert_eq!(v.stage, HwStage::Vs);
    assert!(!v.wave64);
    let StageIo::Vs { inputs, outputs } = &v.io else { panic!() };
    assert_eq!(inputs.iter().map(|i| (i.row, i.mask, i.vgpr)).collect::<Vec<_>>(), [(0, 7, 16), (1, 15, 19)]);
    assert_eq!(outputs.iter().map(|o| (o.row, o.param)).collect::<Vec<_>>(), [(1, 0)]);
    let p = program(g.ps.as_ref().unwrap());
    assert_eq!(p.stage, HwStage::Ps);
    assert!(p.wave64);
    let StageIo::Ps { inputs, input_addr, .. } = &p.io else { panic!() };
    assert_eq!(*input_addr, 2);
    assert_eq!(inputs.iter().map(|i| (i.row, i.mask, i.attr, i.flat)).collect::<Vec<_>>(), [(1, 3, 0, false)]);
    crate::emit::translate(&g.vs).unwrap();
    crate::emit::translate(g.ps.as_ref().unwrap()).unwrap();
}

/// Graphics stages keep the descriptor heaps in their last two user
/// SGPRs: a table at s8 and root constants at s9 leave s10 and s11 to the
/// resource and sampler heaps (12 user SGPRs), and nothing with 10.
#[test]
fn graphics_heaps_are_the_last_two_user_sgprs() {
    let mut meta = Vec::new();
    for v in [2u32, 0, 0] {
        meta.extend(v.to_le_bytes());
    }
    meta.extend([0x40, 0x84, 2, 0]);
    let record = |kind: u8, root: u8, register: u32, dwords: u8, ud: u8, slot: u8| {
        let mut r = vec![0u8; 32];
        r[0] = 0x41;
        r[4] = kind;
        r[5] = root;
        r[12..16].copy_from_slice(&register.to_le_bytes());
        r[20] = dwords;
        r[21] = ud;
        r[22] = slot;
        r
    };
    meta.extend(record(0, 3, 2, 8, 8, 0));
    meta.extend(record(2, 0, 500, 4, 9, 1));
    let mut end = vec![0u8; 32];
    end[0] = 0x43;
    meta.extend(end);
    let (layout, _) = fspx_resources(&meta, 0x10, 4, 12, true).unwrap();
    let at = |r: RootType| layout.iter().find(|p| p.root == r).map(|p| (p.user_data, p.sgprs));
    assert_eq!(at(RootType::Table), Some((8, 1)));
    assert_eq!(at(RootType::Constants), Some((9, 1)));
    assert_eq!(at(RootType::ResourceHeap), Some((10, 1)));
    assert_eq!(at(RootType::SamplerHeap), Some((11, 1)));
    let (layout, _) = fspx_resources(&meta, 0x10, 4, 10, true).unwrap();
    assert!(!layout.iter().any(|p| p.root == RootType::SamplerHeap));
    assert_eq!(layout.iter().find(|p| p.root == RootType::Constants).map(|p| p.sgprs), Some(1));
}
