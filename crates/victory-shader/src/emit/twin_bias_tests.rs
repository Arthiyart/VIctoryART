//! Raw twins that begin before their view (`shader.rs` `VIEW_BIAS_MASK`): a hand-written compute
//! program that reads a table's buffer as raw bytes (a vector load, a scalar load) and writes and
//! adds to another (a store, an atomic), all through the raw twins of their slots, lowered with
//! twins on, run on the host GPU and WARP with twins that begin 0, 4, 8 and 12 bytes early and the
//! bias in the slots' words of the table of strides: every access lands on the view's own dwords.
//! From ProjectLeonida/mandy 1bb188cf5 (here with `twin_bias` on for the test's thread).

use super::host::{Dispatch, Host, Root, Stride, View};
use super::{HostShader, lower, validator};

/// The program: s[8:11] the table's raw SRV, s[12:15] its raw UAV; each of four lanes copies the
/// dword at 4 * lane, lane 0's scalar load of the dword at 4 goes to 16, and each lane adds 5 to
/// the dword at 32 + 4 * lane.
const PROGRAM: &[u32] = &[
    0xBE85_0380, // s_mov_b32 s5, 0
    0xF408_0202,
    0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0 (the SRV)
    0xF408_0302,
    0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20 (the UAV)
    0x3408_0082, // v_lshlrev_b32 v4, 2, v0
    0xE030_1000,
    0x8002_0104, // buffer_load_dword v1, v4, s[8:11], 0 offen
    0xE070_1000,
    0x8003_0104, // buffer_store_dword v1, v4, s[12:15], 0 offen
    0xF420_0404,
    0xFA00_0004, // s_buffer_load_dword s16, s[8:11], 0x4
    0x7E04_0210, // v_mov_b32 v2, s16
    0x38 << 26 | 0x1C << 18 | 16,
    0x80 << 24 | 3 << 16 | 2 << 8, // buffer_store_dword v2, off, s[12:15], 0 offset:16
    0x7E06_0285, // v_mov_b32 v3, 5
    0xE0C8_1020,
    0x8003_0304, // buffer_atomic_add v3, v4, s[12:15], 0 offen offset:32
    0xBF81_0000, // s_endpgm
];

/// Where the twins start in the test's heap: the SRV's (slot 0) is 2, the UAV's (1) 3.
const TWINS: u32 = 2;

fn lowered() -> lower::Lowered {
    lowered_with(true)
}

fn lowered_with(on: bool) -> lower::Lowered {
    let table = |kind, at| crate::UsedResource {
        kind,
        root: crate::RootType::Table,
        table_offset_dwords: at,
        lower_bound: 0,
        stride: 4,
        dwords: 4,
        user_data: 4,
        slot: 1,
    };
    let native = super::NativeProgram {
        stage: super::HwStage::Cs,
        wave64: false,
        vgprs: 6,
        layout: vec![
            crate::RootParam { root: crate::RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
            crate::RootParam { root: crate::RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
        ],
        used: vec![table(crate::ResourceType::Srv, 0), table(crate::ResourceType::Uav, 8)],
        io: crate::native::StageIo::Cs(crate::native::ComputeIo { rsrc2: 5 << 1, threads: [4, 1, 1] }),
        code: PROGRAM.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    super::shader::RAW_VIEWS_HERE.set(Some(TWINS));
    super::shader::TWIN_BIAS_HERE.set(Some(on));
    let p = crate::ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let res = crate::resource::track(&p, &native.layout, native.stage, None).unwrap();
    let io = crate::io::raise(&p, &native).unwrap();
    let st = crate::structure::structure(&p).unwrap();
    let l = lower::lower(&lower::Parts {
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
    super::shader::RAW_VIEWS_HERE.set(None);
    super::shader::TWIN_BIAS_HERE.set(None);
    l.unwrap()
}

/// Off (the host moves its twins in place), the translation reads no table for them.
#[test]
fn without_the_switch_twins_read_no_bias() {
    let l = lowered_with(false);
    assert!(l.root_srvs.is_empty(), "no table of strides: {:?}", l.root_srvs);
    assert_ne!(l.dxil, lowered().dxil, "the switch changes the translation");
}

/// The program reads each twin's bias from the table of strides that leaves the heap alone
/// (`SLOT_TABLE_STRIDES`), not the one that has the host sweep it.
#[test]
fn twins_read_their_bias_from_the_table_of_strides() {
    let l = lowered();
    assert_eq!(l.root_srvs, [super::SLOT_TABLE_STRIDES], "the bias's table alone");
    assert!(l.root_cbvs.is_empty() && l.root_uavs.is_empty());
}

#[test]
fn accesses_through_twins_begin_where_the_view_does() {
    let l = lowered();
    let mut dxil = l.dxil.clone();
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut dxil).unwrap();
    }
    let cs = HostShader {
        stage: super::HwStage::Cs,
        dxil,
        user_data: l.user_data.clone(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: l.root_cbvs.clone(),
        root_srvs: l.root_srvs.clone(),
        root_uavs: l.root_uavs.clone(),
        root_indexed_views: Vec::new(),
    };
    let data: Vec<u32> = (0..32u32).map(|i| 0x5100_0000 | i * 0x0101).collect();
    let title: Vec<u32> = vec![0xdead_beef; 32];
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut ran = 0;
    for (backend, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else { continue };
        let (root, pso) = host.compute_pipeline(&cs).unwrap_or_else(|e| panic!("{backend}: {e}"));
        for (source_bias, target_bias) in [(0u32, 0u32), (4, 8), (8, 12), (12, 4), (4, 4)] {
            // The twins begin `bias` bytes before the views; the title's slots (which the program
            // must not read) hold other bytes.
            let strides = vec![
                1 | source_bias << super::VIEW_BIAS_SHIFT,
                1 | target_bias << super::VIEW_BIAS_SHIFT,
            ];
            let views = [
                View::Buffer { data: &title, stride: Stride::Raw },
                View::RawUav(32),
                View::Buffer { data: &data, stride: Stride::Raw },
                View::RawUav(32),
            ];
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![(0, Root::Constants(vec![0; 5])), (1, Root::View { srv: true, data: strides })],
                        views: &views,
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("{backend}: {e}"));
            let (s, t) = ((source_bias / 4) as usize, (target_bias / 4) as usize);
            let mut want = vec![0u32; 32];
            for lane in 0..4 {
                want[t + lane] = data[s + lane];
                want[t + 8 + lane] = 5;
            }
            want[t + 4] = data[s + 1];
            let label = format!("{backend}, twins {source_bias} and {target_bias} bytes early");
            assert_eq!(out.len(), 2, "{label}: two UAVs");
            assert_eq!(out[0], vec![0; 32], "{label}: the title's UAV is not written");
            assert_eq!(out[1], want, "{label}");
            eprintln!("{label}: right");
        }
        ran += 1;
    }
    if ran == 0 {
        eprintln!("no D3D12 device; the dispatch is skipped");
    }
}
