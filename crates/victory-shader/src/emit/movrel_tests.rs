//! M0-relative VGPR moves through a thread's array (`VICTORY_MOVREL_ARRAY=1`,
//! `lower/movrel.rs`) against the compares and selects: synthetic GFX10
//! programs lowered both ways, validated by `dxil.dll` when present, run on
//! the host GPU and WARP and checked against a model of the console.

use super::bitcode::census::{self, KINDS};
use super::host::{Dispatch, Host, Root, View};
use super::lower::TEST_MOVREL_ARRAY;
use super::{HostShader, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const M0: u8 = 124;
const EXEC_LO: u8 = 126;
/// Inline constant 0.
const ZERO: u8 = 0x80;
/// Threads of the test group (one wave of 32).
const THREADS: u32 = 8;
/// Dwords each thread stores to (at `tid * STRIDE`).
const STRIDE: u32 = 64;

/// Inline integer constant `n` (0..=64) as a source operand.
const fn k(n: u8) -> u8 {
    0x80 + n
}

/// SOP1 `s_mov_b32 sdst, src0`.
const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
}

/// SOP2 `op sdst, src0, src1`.
const fn sop2(op: u8, sdst: u8, src0: u8, src1: u8) -> u32 {
    0x8000_0000
        | (op as u32 & 0x7F) << 23
        | (sdst as u32 & 0x7F) << 16
        | (src1 as u32) << 8
        | src0 as u32
}

/// SOPC `op src0, src1`.
const fn sopc(op: u8, src0: u8, src1: u8) -> u32 {
    0xBF00_0000 | (op as u32) << 16 | (src1 as u32) << 8 | src0 as u32
}

/// SOPP `s_cbranch_scc1` by `dwords` from the next instruction.
const fn s_cbranch_scc1(dwords: i16) -> u32 {
    0xBF85_0000 | dwords as u16 as u32
}

/// SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], 0`.
const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
    [
        0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
        125 << 25,
    ]
}

/// VOP1 `op vdst, src0` (`src0`: 0..255 scalar codes, 256.. VGPRs).
const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
}

/// VOP2 `op vdst, src0, vsrc1`.
const fn vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    (op as u32) << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
}

/// VOPC (e32) `op src0, vsrc1`.
const fn vopc(op: u8, src0: u16, vsrc1: u8) -> u32 {
    0x7C00_0000 | (op as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
}

/// MUBUF `buffer_store_dword vdata, vaddr, s[srsrc:srsrc+3], 0 offen offset:byte_off`.
const fn buffer_store_dword(vdata: u8, vaddr: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
    [
        0x38 << 26 | 0x1C << 18 | 1 << 12 | (byte_off as u32 & 0xFFF),
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8 | vaddr as u32,
    ]
}

const fn v(n: u8) -> u16 {
    256 + n as u16
}

const V_MOV: u16 = 0x001;
const V_MOVRELD: u16 = 0x042;
const V_MOVRELS: u16 = 0x043;
const V_MOVRELSD: u16 = 0x044;
const V_LSHLREV: u8 = 0x1A;
const V_ADD_NC_U32: u8 = 0x25;
const V_CMPX_GT_U32: u8 = 0xD4;

/// The test frame around `body`: root constants s0..s3 in v1..v4, the thread
/// id in v0, its store address in v5, the `window` VGPRs from `base` set to
/// 1, 2, 3...; after `body`, v6 and the window stored from the thread's
/// address (v6 first).
fn program(body: &[u32], base: u8, window: u8) -> Vec<u32> {
    program_storing(body, base, window, window)
}

/// [`program`], storing only the first `stored` registers of the window.
fn program_storing(body: &[u32], base: u8, window: u8, stored: u8) -> Vec<u32> {
    let mut w = vec![s_mov_b32(5, ZERO)];
    w.extend(s_load_dwordx4(8, 4));
    for i in 0..4u8 {
        w.push(vop1(V_MOV, i + 1, u16::from(i)));
    }
    w.push(vop2(V_LSHLREV, 5, u16::from(k(8)), 0)); // v5 = tid * 256 bytes
    for i in 0..window {
        w.push(vop1(V_MOV, base + i, u16::from(k(i + 1))));
    }
    w.extend_from_slice(body);
    w.extend(buffer_store_dword(6, 5, 8, 0));
    for i in 0..stored {
        w.extend(buffer_store_dword(base + i, 5, 8, 4 * (1 + u16::from(i))));
    }
    w.push(S_ENDPGM);
    w
}

/// Lowers `words` (a compute program of `vgprs` VGPRs, wave32) with the
/// array on or off; validated when `dxil.dll` is there.
fn lower_cs(words: &[u32], vgprs: u16, array: bool) -> HostShader {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1,
            threads: [THREADS, 1, 1],
        }),
        code,
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res =
        resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    TEST_MOVREL_ARRAY.set(Some(array));
    let lowered = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    });
    TEST_MOVREL_ARRAY.set(None);
    let lowered = lowered.expect("lower");
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views,
    };
    if let Ok(mut val) = validator::Validator::load(validator::Validator::default_path().as_deref())
    {
        let mut copy = shader.dxil.clone();
        let ours = copy[4..20].to_vec();
        val.validate(&mut copy).expect("DXIL validation failed");
        assert_eq!(copy[4..20], ours[..], "container hash mismatch");
    } else {
        eprintln!("no dxil.dll: not validated");
    }
    shader
}

/// Instruction counts of `shader` (total, selects, array loads, array
/// stores, as `census` names them).
fn counts(shader: &HostShader) -> [u32; 4] {
    let c = census::counts_of(&shader.dxil).expect("counted");
    let at = |s: &str| c.counts[KINDS.iter().position(|k| *k == s).expect("kind")];
    [at("total"), at("select"), at("lds_load"), at("lds_store")]
}

/// Runs `shader` on every SM 6.6 host for each case of root constants; the
/// buffer it stored, per case and host.
fn run(shader: &HostShader, cases: &[[u32; 4]]) -> Vec<(String, usize, Vec<u32>)> {
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut out = Vec::new();
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let host = match Host::new(warp) {
            Ok(h) => h,
            Err(e) => {
                eprintln!("no SM 6.6 {label} device ({e}); skipped");
                continue;
            }
        };
        let (root, pso) = host
            .compute_pipeline(shader)
            .unwrap_or_else(|e| panic!("{label}: compute_pipeline failed: {e}"));
        for (i, inputs) in cases.iter().enumerate() {
            let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
            for u in &shader.user_data {
                ud[u.index as usize] = match (u.root, u.slot) {
                    (RootType::Constants, 0) => inputs[u.dword as usize],
                    (RootType::Table, 1) => 0,
                    other => panic!("unexpected user data {other:?}"),
                };
            }
            let got = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![(0, Root::Constants(ud))],
                        views: &[View::RawUav(THREADS * STRIDE)],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
            out.push((label.to_string(), i, got[0].clone()));
        }
    }
    out
}

/// The buffer the console stores: per thread, `v6` and then the window.
fn expected(per_thread: impl Fn(u32) -> (u32, Vec<u32>)) -> Vec<u32> {
    let mut out = vec![0; (THREADS * STRIDE) as usize];
    for t in 0..THREADS {
        let (v6, window) = per_thread(t);
        let at = (t * STRIDE) as usize;
        out[at] = v6;
        out[at + 1..at + 1 + window.len()].copy_from_slice(&window);
    }
    out
}

/// Lowers `words` both ways, checks each against `model` on every host and
/// each case, and returns the instruction counts (selects, array).
fn both_ways(
    words: &[u32],
    vgprs: u16,
    cases: &[[u32; 4]],
    model: impl Fn([u32; 4], u32) -> (u32, Vec<u32>),
) -> ([u32; 4], [u32; 4]) {
    let selects = lower_cs(words, vgprs, false);
    let array = lower_cs(words, vgprs, true);
    assert_ne!(selects.dxil, array.dxil, "the array changed nothing");
    let (cs, ca) = (counts(&selects), counts(&array));
    for (name, shader) in [("selects", &selects), ("array", &array)] {
        for (host, i, got) in run(shader, cases) {
            let want = expected(|t| model(cases[i], t));
            assert_eq!(got, want, "{name} on {host}, case {i} {:?}", cases[i]);
        }
    }
    (cs, ca)
}

/// The window of a model: `n` registers set to 1, 2, 3...
fn window(n: usize) -> Vec<u32> {
    (1..=n as u32).collect()
}

#[test]
fn relative_moves_through_the_array_match_the_selects() {
    // v8..v15 (16 VGPRs: every move's window ends at v15).
    // m0 = s0; lanes below s3: v[8 + m0] = v2 (s1); all lanes:
    // m0 = s2; v6 = v[8 + m0]; v[10 + m0] = v[8 + m0].
    let body = [
        s_mov_b32(M0, 0),
        s_mov_b32(20, EXEC_LO),
        vopc(V_CMPX_GT_U32, v(4), 0), // lanes with s3 > tid
        vop1(V_MOVRELD, 8, v(2)),
        s_mov_b32(EXEC_LO, 20),
        s_mov_b32(M0, 2),
        vop1(V_MOVRELS, 6, v(8)),
        vop1(V_MOVRELSD, 10, v(8)),
    ];
    let words = program(&body, 8, 8);
    let cases = [
        [0, 0xAAAA, 0, 8],
        [3, 0x1234, 3, 5],
        [7, 77, 1, 3],
        [8, 5, 7, 8],
        [0xFFFF_FFFF, 9, 2, 8],
        [2, 6, 0xFFFF_FFFF, 0],
        [5, 1, 5, 1],
        [1, 0xDEAD, 6, 8],
        [6, 42, 4, 8],
    ];
    let model = |[s0, s1, s2, s3]: [u32; 4], t: u32| {
        let mut r = window(8);
        if t < s3 && s0 < 8 {
            r[s0 as usize] = s1;
        }
        let read = if s2 < 8 { r[s2 as usize] } else { 0 };
        if s2 < 6 {
            r[2 + s2 as usize] = read;
        }
        (read, r)
    };
    let (cs, ca) = both_ways(&words, 16, &cases, model);
    eprintln!("straight: selects {cs:?}, array {ca:?} (total, select, load, store)");
    assert!(ca[1] < cs[1], "selects {cs:?} -> {ca:?}");
}

/// A loop writing `v[base + m0]` for m0 = 0, 1... s0 - 1, the value
/// starting at s1 and stepping by s2; then v6 = v[base + s3].
fn loop_body(base: u8) -> Vec<u32> {
    vec![
        s_mov_b32(M0, ZERO),
        s_mov_b32(6, 0),
        // loop:
        vop1(V_MOVRELD, base, v(2)),
        vop2(V_ADD_NC_U32, 2, v(2), 3),
        sop2(0x00, M0, M0, k(1)), // s_add_u32 m0, m0, 1
        sop2(0x01, 6, 6, k(1)),   // s_sub_u32 s6, s6, 1
        sopc(0x07, 6, ZERO),      // s_cmp_lg_u32 s6, 0
        s_cbranch_scc1(-6),
        s_mov_b32(M0, 3),
        vop1(V_MOVRELS, 6, v(base)),
    ]
}

fn loop_model(n: usize) -> impl Fn([u32; 4], u32) -> (u32, Vec<u32>) {
    move |[s0, s1, s2, s3]: [u32; 4], _| {
        let mut r = window(n);
        let mut value = s1;
        for m0 in 0..s0 {
            if (m0 as usize) < n {
                r[m0 as usize] = value;
            }
            value = value.wrapping_add(s2);
        }
        let read = if (s3 as usize) < n { r[s3 as usize] } else { 0 };
        (read, r)
    }
}

#[test]
fn relative_moves_in_a_loop_keep_the_array_and_the_registers_alike() {
    let words = program(&loop_body(8), 8, 8);
    let cases = [
        [1, 10, 1, 0],
        [3, 100, 7, 2],
        [8, 1, 1, 7],
        [11, 2, 3, 9],
        [5, 0, 0, 5],
        [2, 0xFFFF_FFFF, 1, 1],
    ];
    let (cs, ca) = both_ways(&words, 16, &cases, loop_model(8));
    eprintln!("loop: selects {cs:?}, array {ca:?} (total, select, load, store)");
    assert!(ca[1] < cs[1], "selects {cs:?} -> {ca:?}");
}

/// The shape `VICTORY_MOVREL_WINDOW=32` gives CS_ShadowTileBalanceRTCost's
/// moves: 32 VGPRs from v11 (the program's last VGPR is v42).
#[test]
fn a_window_of_32_costs_far_fewer_instructions_through_the_array() {
    let words = program(&loop_body(11), 11, 32);
    let cases = [
        [1, 10, 1, 0],
        [13, 5, 2, 12],
        [32, 1, 1, 31],
        [40, 3, 4, 33],
    ];
    let (cs, ca) = both_ways(&words, 43, &cases, loop_model(32));
    eprintln!(
        "window 32: selects {cs:?}, array {ca:?} (total, select, load, store); total {} -> {}",
        cs[0], ca[0]
    );
    assert!(ca[0] < cs[0], "selects {cs:?} -> {ca:?}");
    // Only the result stored, as in the title's program (its registers are
    // read through the moves alone).
    let words = program_storing(&loop_body(11), 11, 32, 0);
    let model = loop_model(32);
    let (cs, ca) = both_ways(&words, 43, &cases, |c, t| (model(c, t).0, Vec::new()));
    eprintln!(
        "window 32, result only: selects {cs:?}, array {ca:?} (total, select, load, store); total {} -> {}",
        cs[0], ca[0]
    );
    assert!(ca[0] < cs[0], "selects {cs:?} -> {ca:?}");
}

#[test]
fn a_window_register_without_a_value_falls_back_to_the_selects() {
    // v_movrelsd_2_b32 has no lowering: the window's registers it writes have
    // no value at the end of the first block, where a relative read can
    // follow. They are written again before that read, so the selects lower
    // the program; the array is given up for it.
    let mut body = vec![
        s_mov_b32(M0, 0),
        vop1(0x048, 8, v(8)), // v_movrelsd_2_b32
        sopc(0x06, 0, ZERO),  // s_cmp_eq_u32 s0, 0
        s_cbranch_scc1(1),
        s_mov_b32(7, 1),
    ];
    for i in 0..8 {
        body.push(vop1(V_MOV, 8 + i, u16::from(k(10 + i))));
    }
    body.extend([s_mov_b32(M0, 2), vop1(V_MOVRELS, 6, v(8))]);
    let words = program(&body, 8, 8);
    let (selects, array) = (lower_cs(&words, 16, false), lower_cs(&words, 16, true));
    assert_eq!(selects.dxil, array.dxil);
    let cases = [[0, 0, 3, 0], [1, 0, 7, 0], [1, 0, 9, 0]];
    for (host, i, got) in run(&array, &cases) {
        let s2 = cases[i][2];
        let want = expected(|_| ((s2 < 8).then(|| 10 + s2).unwrap_or(0), (10..18).collect()));
        assert_eq!(got, want, "{host}, case {i}");
    }
}

#[test]
fn the_switch_off_lowers_as_before() {
    // No relative move: the same module whatever the switch says.
    let words = program(&[vop2(V_ADD_NC_U32, 6, v(1), 2)], 8, 2);
    assert_eq!(
        lower_cs(&words, 16, false).dxil,
        lower_cs(&words, 16, true).dxil
    );
}
