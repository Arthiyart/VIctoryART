//! The leaner checks behind `VICTORY_LDS_FENCE_ONCE`, `VICTORY_LDS_BOUNDS_ONCE`,
//! `VICTORY_DPP_LEAN` and `VICTORY_ALIGN_DYNAMIC`: each program is lowered with the four off
//! and on, both forms validated by `dxil.dll` when present, their instruction counts compared
//! (the census `victory translate` prints), and both run on the hardware device when it takes
//! them, against a CPU model of what the console computes.

use super::bitcode::census;
use super::host::{Dispatch, Host, Root, View};
use super::{HostShader, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const S_WAITCNT_LGKM0: u32 = 0xBF8C_C07F;
const LITERAL: u32 = 0xFF;

const fn v_add_nc_u32_lit(vdst: u8, lit: u32, vsrc1: u8) -> [u32; 2] {
    [
        (0x25 << 25) | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | LITERAL,
        lit,
    ]
}

const fn v_lshlrev_b32_imm(vdst: u8, imm: u8, vsrc1: u8) -> u32 {
    (0x1A << 25) | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (0x80 + imm as u32)
}

const fn v_and_b32_imm(vdst: u8, imm: u8, vsrc1: u8) -> u32 {
    (0x1B << 25) | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (0x80 + imm as u32)
}

const fn v_mov_b32_lit(vdst: u8, lit: u32) -> [u32; 2] {
    [0x7E00_0200 | (vdst as u32) << 17 | LITERAL, lit]
}

const fn v_cmpx_ne_u32_imm(imm: u8, vsrc1: u8) -> u32 {
    0x7C00_0000 | (0xD5 << 17) | (vsrc1 as u32) << 9 | (0x80 + imm as u32)
}

/// DS `op vdst, addr, data0, data1 offset0 offset1`.
const fn ds(
    op: u8,
    offset0: u8,
    offset1: u8,
    vdst: u8,
    addr: u8,
    data0: u8,
    data1: u8,
) -> [u32; 2] {
    [
        0x36 << 26 | (op as u32) << 18 | (offset1 as u32) << 8 | offset0 as u32,
        (vdst as u32) << 24 | (data1 as u32) << 16 | (data0 as u32) << 8 | addr as u32,
    ]
}

const DS_WRITE_B32: u8 = 0x0D;
const DS_WRITE_B64: u8 = 0x4D;
const DS_READ_B32: u8 = 0x36;
const DS_READ2_B32: u8 = 0x37;
const DS_READ_B64: u8 = 0x76;
const DS_READ_B128: u8 = 0xFF;

/// `buffer_store_dword vdata, vaddr, s[8:11], 0 offen offset:offset`.
const fn buffer_store_dword(vdata: u8, vaddr: u8, offset: u16) -> [u32; 2] {
    [
        0xE070_1000 | offset as u32,
        0x80 << 24 | 2 << 16 | (vdata as u32) << 8 | vaddr as u32,
    ]
}

/// `v_mov_b32_dpp vdst, vsrc0` with a DPP16 control, all rows and banks.
const fn v_mov_b32_dpp(vdst: u8, vsrc0: u8, ctrl: u16, bound_ctrl: bool) -> [u32; 2] {
    [
        0x7E00_0000 | (vdst as u32) << 17 | (0x01 << 9) | 0xFA,
        0xFF00_0000 | (bound_ctrl as u32) << 19 | (ctrl as u32 & 0x1FF) << 8 | vsrc0 as u32,
    ]
}

/// A compute program of `threads` threads (index in v0) with 4 root constants in s0..s3, a raw
/// UAV's descriptor in s[8:11] and `lds_blocks` × 512 bytes of LDS, then `body`.
fn native(body: &[u32], wave64: bool, threads: u32, lds_blocks: u32) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
    ];
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 24,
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
            rsrc2: 5 << 1 | lds_blocks << 15,
            threads: [threads, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// One lowering: the shader, its census and its live barrier modes.
struct Form {
    shader: HostShader,
    wave_size: Option<u32>,
    census: census::Census,
    barriers: Vec<u32>,
}

impl Form {
    fn count(&self, kind: &str) -> u32 {
        self.census.counts[census::KINDS.iter().position(|k| *k == kind).expect("kind")]
    }

    /// Group-shared fences alone (`dx.op.barrier` mode 8, no group sync).
    fn fences(&self) -> usize {
        self.barriers.iter().filter(|&&m| m == 8).count()
    }
}

/// `native` lowered on a host of `host_wave` lanes (wave64 forced where the host has it), with
/// the four switches set to `lean`.
fn lowered(native: &NativeProgram, host_wave: u32, lean: bool) -> Form {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res =
        resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, native).expect("io::raise");
    let set = |v: Option<bool>| {
        [
            &lower::TEST_LDS_FENCE_ONCE,
            &lower::TEST_LDS_BOUNDS_ONCE,
            &lower::TEST_DPP_LEAN,
            &lower::TEST_ALIGN_DYNAMIC,
        ]
        .map(|k| k.replace(v))
    };
    let was = set(Some(lean));
    let was_wave = lower::TEST_HOST_WAVE.replace(Some(host_wave));
    let was_force = lower::TEST_FORCE_WAVE64.replace(Some(true));
    let was_census = census::TEST_ON.replace(true);
    let lowered = lower::lower(&lower::Parts {
        native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    });
    for (k, w) in [
        &lower::TEST_LDS_FENCE_ONCE,
        &lower::TEST_LDS_BOUNDS_ONCE,
        &lower::TEST_DPP_LEAN,
        &lower::TEST_ALIGN_DYNAMIC,
    ]
    .into_iter()
    .zip(was)
    {
        k.set(w);
    }
    lower::TEST_HOST_WAVE.set(was_wave);
    lower::TEST_FORCE_WAVE64.set(was_force);
    let lowered = lowered.expect("lower");
    let census = census::take(&lowered.dxil).expect("census");
    census::TEST_ON.set(was_census);
    let barriers = census::barrier_modes(&lowered.dxil).expect("barrier modes");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = lowered.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    Form {
        wave_size: lowered.wave_size,
        shader: HostShader {
            stage: HwStage::Cs,
            dxil: lowered.dxil,
            user_data: lowered.user_data,
            samplers: lowered.samplers,
            static_samplers: Vec::new(),
            root_cbvs: lowered.root_cbvs,
            root_srvs: lowered.root_srvs,
            root_uavs: lowered.root_uavs,
            root_indexed_views: res.root_indexed_views,
        },
        census,
        barriers,
    }
}

/// Both forms, with their counts printed side by side.
fn both(name: &str, native: &NativeProgram, host_wave: u32) -> (Form, Form) {
    let (off, on) = (
        lowered(native, host_wave, false),
        lowered(native, host_wave, true),
    );
    eprintln!("{name}: census off -> on (kinds that differ)");
    for (k, kind) in census::KINDS.iter().enumerate() {
        let (a, b) = (off.census.counts[k], on.census.counts[k]);
        if a != b {
            eprintln!("  {kind:>14}: {a:>5} -> {b:>5}");
        }
    }
    eprintln!(
        "  {:>14}: {:>5} -> {:>5}",
        "group fences",
        off.fences(),
        on.fences()
    );
    (off, on)
}

/// The UAV's first `dwords` dwords after `shader` ran one group with root constants
/// `constants`; none without a hardware device that takes it.
fn run(shader: &HostShader, constants: [u32; 4], dwords: u32) -> Option<Vec<u32>> {
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return None;
    };
    let (root, pso) = match host.compute_pipeline(shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program: {e}; not run");
            return None;
        }
    };
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if u.root == RootType::Constants {
            ud[u.index as usize] = constants.get(u.dword as usize).copied().unwrap_or(0);
        }
    }
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(dwords)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    Some(out[0].clone())
}

/// One console wave of 64 threads over 512 bytes (128 dwords) of LDS. Each thread writes a
/// pair of dwords at 8t, then reads its neighbour's pair (b64), four dwords from there
/// (b128: partly outside for thread 62, wholly for 63), two single dwords (read2: the second
/// outside for 63) and a pair at a constant address; writes again and reads; writes a pair at
/// 8t + 4 (partly outside for 63) and reads twice. Thirteen results per thread, at 16t.
fn lds_program() -> NativeProgram {
    let mut w = vec![v_lshlrev_b32_imm(1, 3, 0)];
    w.extend(v_add_nc_u32_lit(2, 0x100, 0));
    w.extend(v_add_nc_u32_lit(3, 0x200, 0));
    w.push(v_lshlrev_b32_imm(12, 6, 0));
    w.push(0x7E28_0288); // v_mov_b32 v20, 8
    w.extend(ds(DS_WRITE_B64, 0, 0, 0, 1, 2, 0));
    w.extend(ds(DS_READ_B64, 8, 0, 4, 1, 0, 0));
    w.extend(ds(DS_READ_B128, 8, 0, 6, 1, 0, 0));
    w.extend(ds(DS_READ2_B32, 1, 3, 10, 1, 0, 0));
    w.extend(ds(DS_READ_B64, 0, 0, 16, 20, 0, 0));
    w.extend(ds(DS_WRITE_B32, 0, 0, 0, 1, 12, 0));
    w.extend(ds(DS_READ_B32, 8, 0, 13, 1, 0, 0));
    w.extend(ds(DS_WRITE_B64, 4, 0, 0, 1, 2, 0));
    w.extend(ds(DS_READ_B32, 4, 0, 14, 1, 0, 0));
    w.extend(ds(DS_READ_B32, 12, 0, 15, 1, 0, 0));
    w.push(S_WAITCNT_LGKM0);
    for (j, reg) in [4u8, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17]
        .into_iter()
        .enumerate()
    {
        w.extend(buffer_store_dword(reg, 12, 4 * j as u16));
    }
    native(&w, true, 64, 1)
}

/// What the console stores for [`lds_program`]: LDS dwords past 128 read 0 and drop writes.
fn lds_expected() -> Vec<u32> {
    let mut lds = [0u32; 128];
    let get = |lds: &[u32; 128], i: u32| lds.get(i as usize).copied().unwrap_or(0);
    let put = |lds: &mut [u32; 128], i: u32, x: u32| {
        if let Some(d) = lds.get_mut(i as usize) {
            *d = x;
        }
    };
    let mut out = vec![0u32; 64 * 16];
    for t in 0..64 {
        put(&mut lds, 2 * t, t + 0x100);
        put(&mut lds, 2 * t + 1, t + 0x200);
    }
    let mut r = vec![[0u32; 13]; 64];
    for t in 0..64u32 {
        let x = &mut r[t as usize];
        x[0] = get(&lds, 2 * t + 2);
        x[1] = get(&lds, 2 * t + 3);
        for k in 0..4 {
            x[2 + k as usize] = get(&lds, 2 * t + 2 + k);
        }
        x[6] = get(&lds, 2 * t + 1);
        x[7] = get(&lds, 2 * t + 3);
        x[11] = get(&lds, 2);
        x[12] = get(&lds, 3);
    }
    for t in 0..64 {
        put(&mut lds, 2 * t, 64 * t);
    }
    for t in 0..64u32 {
        r[t as usize][8] = get(&lds, 2 * t + 2);
    }
    for t in 0..64 {
        put(&mut lds, 2 * t + 1, t + 0x100);
        put(&mut lds, 2 * t + 2, t + 0x200);
    }
    for t in 0..64u32 {
        r[t as usize][9] = get(&lds, 2 * t + 1);
        r[t as usize][10] = get(&lds, 2 * t + 3);
    }
    for (t, x) in r.iter().enumerate() {
        out[16 * t..16 * t + 13].copy_from_slice(x);
    }
    out
}

/// The LDS fence before the first read after each write only, the bounds checked once per
/// access: fewer fences, and on the card the console's values, outside
/// and partly outside accesses included.
#[test]
fn lds_reads_fenced_once_and_bounded_once_give_the_same_values() {
    let native = lds_program();
    let (off, on) = both("lds", &native, 64);
    assert_eq!(off.wave_size, Some(64));
    assert_eq!(on.wave_size, Some(64));
    // Seven reads: one fence each, and with the switch one after each of the three writes.
    assert_eq!(off.fences(), 7);
    assert_eq!(on.fences(), 3);
    // Each multi-dword access: loads from one base, and the dword-by-dword form kept in a
    // branch for the partly outside ones (more code, less of it run).
    assert!(
        on.count("lds_load") > off.count("lds_load"),
        "no branch for partly outside reads"
    );
    let want = lds_expected();
    for (name, form) in [("off", &off), ("on", &on)] {
        if let Some(got) = run(&form.shader, [0; 4], 64 * 16) {
            for t in 0..64 {
                assert_eq!(
                    got[16 * t..16 * t + 13],
                    want[16 * t..16 * t + 13],
                    "{name}: thread {t}"
                );
            }
            eprintln!("lds {name}: the console's values on the hardware device");
        }
    }
}

/// `if (t < s0) { reads; [a write] } read` after a write, and a uniform loop of reads and a
/// write: where the branch's region writes, every read in it and the one after keep their
/// fence; elsewhere the reads with no write since the last fence lose theirs.
#[test]
fn lds_fences_along_branches_and_loops() {
    let branch = |writes: bool| {
        let mut region = Vec::new();
        region.extend(ds(DS_READ_B32, 4, 0, 2, 1, 0, 0));
        region.extend(ds(DS_READ_B32, 8, 0, 3, 1, 0, 0));
        if writes {
            region.extend(ds(DS_WRITE_B32, 0, 0, 0, 1, 2, 0));
        }
        let mut w = vec![v_lshlrev_b32_imm(1, 2, 0)];
        w.extend(ds(DS_WRITE_B32, 0, 0, 0, 1, 0, 0));
        w.extend([
            0x7D88_0000,                       // v_cmp_gt_u32 vcc, s0, v0
            0xBE8C_246A,                       // s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0000 | region.len() as u32, // s_cbranch_execz past the region
        ]);
        w.extend(region);
        w.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
        w.extend(ds(DS_READ_B32, 0, 0, 4, 1, 0, 0));
        w.push(S_WAITCNT_LGKM0);
        w.extend(buffer_store_dword(4, 1, 0));
        native(&w, true, 64, 1)
    };
    let (off, on) = both("branch reading", &branch(false), 64);
    assert_eq!((off.fences(), on.fences()), (3, 2));
    let (off, on) = both("branch writing", &branch(true), 64);
    assert_eq!((off.fences(), on.fences()), (3, 3));

    let mut body = Vec::new();
    body.extend(ds(DS_READ_B32, 4, 0, 2, 1, 0, 0));
    body.extend(ds(DS_READ_B32, 8, 0, 3, 1, 0, 0));
    body.push((0x25 << 25) | 2 << 17 | 3 << 9 | 0x102); // v_add_nc_u32 v2, v2, v3
    body.extend(ds(DS_WRITE_B32, 0, 0, 0, 1, 2, 0));
    body.push(0x8094_8114); // s_sub_u32 s20, s20, 1
    body.push(0xBF07_8014); // s_cmp_lg_u32 s20, 0
    let back = -(body.len() as i32 + 1);
    body.push(0xBF85_0000 | (back as u16 as u32)); // s_cbranch_scc1 to the loop's start
    let mut w = vec![v_lshlrev_b32_imm(1, 2, 0)];
    w.extend(ds(DS_WRITE_B32, 0, 0, 0, 1, 0, 0));
    w.push(0xBE94_0384); // s_mov_b32 s20, 4
    w.extend(body);
    w.extend(ds(DS_READ_B32, 0, 0, 4, 1, 0, 0));
    w.push(S_WAITCNT_LGKM0);
    w.extend(buffer_store_dword(4, 1, 0));
    let (off, on) = both("loop", &native(&w, true, 64, 1), 64);
    // The loop's first read after the write before it and its own last pass, the read after.
    assert_eq!((off.fences(), on.fences()), (3, 2));
}

const BASE: u32 = 0x1000;

/// Quad patterns (quad_perm, row_xmask 1-3) and a row shift, each to its own 64 dwords, then
/// a quad_perm under narrowed EXEC (lanes 2 of each quad out).
fn dpp_program(wave64: bool) -> (NativeProgram, Vec<u16>) {
    let ctrls = vec![0xB1u16, 0xFF, 0xA0, 0x1B, 0x161, 0x162, 0x163, 0x111];
    let mut w = Vec::new();
    w.extend(v_add_nc_u32_lit(1, BASE, 0));
    w.push(v_lshlrev_b32_imm(12, 2, 0));
    for (j, &ctrl) in ctrls.iter().enumerate() {
        w.extend(v_mov_b32_dpp(2, 1, ctrl, true));
        w.extend(buffer_store_dword(2, 12, 256 * j as u16));
    }
    w.extend(v_mov_b32_lit(10, 0x77));
    w.push(v_and_b32_imm(11, 3, 0));
    w.push(v_cmpx_ne_u32_imm(2, 11));
    w.extend(v_mov_b32_dpp(10, 1, 0xB1, false));
    w.push(if wave64 { 0xBEFE_04C1 } else { 0xBEFE_03C1 }); // EXEC = all
    w.extend(buffer_store_dword(10, 12, 256 * ctrls.len() as u16));
    (native(&w, wave64, 64, 0), ctrls)
}

/// What the console stores for [`dpp_program`].
fn dpp_expected(ctrls: &[u16]) -> Vec<u32> {
    let mut out = vec![0u32; 64 * (ctrls.len() + 1)];
    for t in 0..64u32 {
        for (j, &ctrl) in ctrls.iter().enumerate() {
            let pos = t & 3;
            let x = match ctrl {
                0..=0xFF => BASE + ((t & !3) | (u32::from(ctrl) >> (2 * pos) & 3)),
                0x161..=0x163 => BASE + (t ^ u32::from(ctrl & 3)),
                // row_shr:1, bound_ctrl: 0 from outside the row
                _ if t & 15 == 0 => 0,
                _ => BASE + t - 1,
            };
            out[64 * j + t as usize] = x;
        }
        // [1,0,3,2] with lanes 2 out: lanes 2 keep their value, lanes 3 read lane 2 (out:
        // no write without bound_ctrl).
        let pos = t & 3;
        out[64 * ctrls.len() + t as usize] = if pos == 2 || pos == 3 {
            0x77
        } else {
            BASE + (t ^ 1)
        };
    }
    out
}

/// DPP with no ballot where every lane runs, and compute quad patterns by quad operations:
/// fewer wave operations, and the console's values on the card, in waves of 32 and 64.
#[test]
fn lean_dpp_gives_the_same_values() {
    for wave64 in [false, true] {
        let (native, ctrls) = dpp_program(wave64);
        let host_wave = if wave64 { 64 } else { 32 };
        let (off, on) = both(
            if wave64 { "dpp wave64" } else { "dpp wave32" },
            &native,
            host_wave,
        );
        assert_eq!(on.wave_size, Some(host_wave));
        assert!(
            on.count("wave_op") < off.count("wave_op"),
            "fewer wave operations"
        );
        let want = dpp_expected(&ctrls);
        for (name, form) in [("off", &off), ("on", &on)] {
            if let Some(got) = run(&form.shader, [0; 4], want.len() as u32) {
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert_eq!(
                        g,
                        w,
                        "{name} wave64={wave64}: pattern {} lane {}",
                        i / 64,
                        i % 64
                    );
                }
                eprintln!(
                    "dpp {name} wave64={wave64}: the console's values on the hardware device"
                );
            }
        }
    }
}

/// A store at `(t << 2) + 1 + 16`: the console drops the two low bits of the final address.
/// With the switch only the dynamic part is aligned, the same address.
#[test]
fn dynamic_alignment_stores_where_the_console_does() {
    let mut w = vec![v_lshlrev_b32_imm(1, 2, 0)];
    w.extend(v_add_nc_u32_lit(1, 1, 1));
    w.extend(buffer_store_dword(0, 1, 16));
    let native = native(&w, false, 64, 0);
    let (off, on) = both("align", &native, 32);
    assert_ne!(off.shader.dxil, on.shader.dxil, "the same form");
    let mut want = vec![0u32; 72];
    for t in 0..64 {
        want[t + 4] = t as u32;
    }
    for (name, form) in [("off", &off), ("on", &on)] {
        if let Some(got) = run(&form.shader, [0; 4], 72) {
            assert_eq!(got, want, "{name}");
            eprintln!("align {name}: the console's addresses on the hardware device");
        }
    }
}

/// The plan of fences on its own: a write, two reads, a barrier, a read.
#[test]
fn a_barrier_clears_the_fence_flag() {
    let mut w = vec![v_lshlrev_b32_imm(1, 2, 0)];
    w.extend(ds(DS_WRITE_B32, 0, 0, 0, 1, 0, 0));
    w.extend(ds(DS_READ_B32, 4, 0, 2, 1, 0, 0));
    w.extend(ds(DS_READ_B32, 8, 0, 3, 1, 0, 0));
    w.extend(ds(DS_WRITE_B32, 0, 0, 0, 1, 3, 0));
    w.push(0xBF8A_0000); // s_barrier
    w.extend(ds(DS_READ_B32, 4, 0, 4, 1, 0, 0));
    w.push(S_WAITCNT_LGKM0);
    w.extend(buffer_store_dword(4, 1, 0));
    let (off, on) = both("barrier", &native(&w, true, 64, 1), 64);
    assert_eq!((off.fences(), on.fences()), (3, 1));
}
