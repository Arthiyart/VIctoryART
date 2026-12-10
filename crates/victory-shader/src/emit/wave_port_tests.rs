//! Round 22 translator switches ([`super::wave_port`]): `VICTORY_MBCNT_WAVE32` (from
//! ReTerryDavis/ReVIctory 2fa8ca4, SovietBearz0r) and `VICTORY_CS_PREFER32` (from
//! redoskance/victory-linux-gentoo 3e59e60, redoskance). `VICTORY_TWIN_BIAS_CLAMP` is tested
//! on the card with the raw twins (`twin_bias_tests.rs`).

use super::container::{self, SigElement};
use super::wave_port::TEST_WAVE_PORT;
use super::{HostShader, emit, lower};
use crate::dxbc::{Container, FourCC};
use crate::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

/// Runs `f` with the switches set for this thread (`[mbcnt, prefer32, clamp]`) and the host's
/// widest wave at `host_wave`.
fn with<R>(switches: [Option<bool>; 3], host_wave: u32, f: impl FnOnce() -> R) -> R {
    let was = TEST_WAVE_PORT.replace(switches);
    let wave = lower::TEST_HOST_WAVE.replace(Some(host_wave));
    let r = f();
    lower::TEST_HOST_WAVE.set(wave);
    TEST_WAVE_PORT.set(was);
    r
}

/// A pixel program that writes its own lane number, as a console wave32 or wave64 program.
fn lane_number_ps(wave64: bool) -> HostShader {
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps { inputs: vec![], input_addr: 0, db_shader_control: 0, patches: vec![] },
        code: [
            0xD765_0000u32,
            0x0001_00C1, // v_mbcnt_lo_u32_b32 v0, -1, 0
            0x7E02_0D00, // v_cvt_f32_u32 v1, v0
            0xF800_180F,
            0x0101_0101, // exp mrt0 v1 v1 v1 v1 done vm
            S_ENDPGM,
        ]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect(),
    };
    let target = SigElement {
        name: "SV_Target".into(),
        index: 0,
        kind: 16,
        comp: 9,
        interp: 0,
        row: Some(0),
        col: 0,
        cols: 4,
        usage: 15,
        half: false,
    };
    let isg1 = container::signature(&[], true);
    let osg1 = container::signature(&[target], false);
    let bytes = crate::dxbc::build(&[(FourCC::ISG1, &isg1), (FourCC::OSG1, &osg1)]);
    let c = Container::parse(&bytes).unwrap();
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    emit(&c, &native, &p, &st, &io, &res).expect("the lane number program translates")
}

fn validate(dxil: &[u8]) {
    if let Ok(mut v) = super::validator::Validator::load(super::validator::Validator::default_path().as_deref()) {
        v.validate(&mut dxil.to_vec()).expect("valid DXIL");
    }
}

/// The LLVM text `dxc -dumpbin` prints, when dxc is installed.
fn dump(container: &[u8]) -> Option<String> {
    let dxc = match std::env::var_os("VICTORY_PC_DXC") {
        Some(p) => std::path::PathBuf::from(p),
        None => super::validator::Validator::default_path()?.with_file_name("dxc.exe"),
    };
    if !dxc.exists() {
        return None;
    }
    let file = std::env::temp_dir().join(format!("victory-lane-{}.dxil", std::process::id()));
    std::fs::write(&file, container).ok()?;
    let out = std::process::Command::new(dxc).arg("-dumpbin").arg(&file).output().ok()?;
    let _ = std::fs::remove_file(&file);
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

/// On a host with 64-lane waves a wave32 pixel program's own lane number is masked to the
/// console wave (one more `and`); off, on a 32-lane host, or in a wave64 program, nothing
/// changes.
#[test]
fn a_wave32_pixel_lane_number_stays_in_the_console_wave() {
    let on = [Some(true), None, None];
    let off = [Some(false), None, None];
    let w32_on = with(on, 64, || lane_number_ps(false));
    let w32_off = with(off, 64, || lane_number_ps(false));
    assert_ne!(w32_on.dxil, w32_off.dxil, "the switch changes a wave32 program on a 64-lane host");
    assert_eq!(with(on, 32, || lane_number_ps(false)).dxil, with(off, 32, || lane_number_ps(false)).dxil, "a 32-lane host is left as it was");
    let w64_on = with(on, 64, || lane_number_ps(true));
    assert_eq!(w64_on.dxil, with(off, 64, || lane_number_ps(true)).dxil, "a wave64 program is left as it was");
    validate(&w32_on.dxil);
    validate(&w32_off.dxil);
    if let (Some(a), Some(b)) = (dump(&w32_on.dxil), dump(&w32_off.dxil)) {
        let and = |t: &str| t.matches("and i32").count();
        assert_eq!(and(&a), and(&b) + 1, "one `and` with 31 more");
    } else {
        eprintln!("no dxc.exe: the `and` count is skipped");
    }
}

/// A console wave64 compute program of 64 threads (no LDS) with `ds_swizzle` (cross-lane code
/// that stays in 32-lane halves), or with `v_mbcnt` too (which crosses halves).
fn swizzle_cs(crossing: bool) -> lower::Lowered {
    let mut w = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
        0x36 << 26 | 0x35 << 18 | 0x041F,
        2 << 24, // ds_swizzle_b32 v2, v0 offset:0x041f
    ];
    if crossing {
        // v_mbcnt_lo_u32_b32 v3, -1, v2 (lane number plus the swizzled value)
        w.extend_from_slice(&[0xD765_0003, 0x0002_04C1]);
    } else {
        w.push(0x7E06_0302); // v_mov_b32 v3, v2
    }
    w.push(0x1A << 25 | 5 << 17 | 0x82); // v_lshlrev_b32 v5, 2, v0
    w.extend_from_slice(&[0x38 << 26 | 0x1C << 18 | 1 << 12, 0x80 << 24 | 2 << 16 | 3 << 8 | 5]); // buffer_store_dword v3, v5, s[8:11], 0 offen
    w.push(S_ENDPGM);
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 8,
        layout: vec![
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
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
        io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [64, 1, 1] }),
        code: w.iter().flat_map(|x| x.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    })
    .expect("lower")
}

/// `VICTORY_CS_PREFER32=1`: on a 64-lane host a wave64 compute program whose cross-lane code
/// stays in its halves takes the form a 32-lane host gives it (two host waves of 32 per
/// console wave, the form the card tests of `crosslane_tests.rs` run); one whose code
/// crosses halves keeps 64-lane waves; off, nothing changes.
#[test]
fn prefer32_gives_halves_compute_the_32_lane_hosts_form() {
    let on = [None, Some(true), None];
    let off = [None, Some(false), None];
    let halves = with(off, 32, || swizzle_cs(false));
    let off64 = with(off, 64, || swizzle_cs(false));
    let on64 = with(on, 64, || swizzle_cs(false));
    assert_eq!(halves.wave_size, Some(32));
    assert_eq!(off64.wave_size, Some(64), "off: 64-lane waves as before");
    assert_eq!(on64.wave_size, Some(32), "on: waves of 32");
    assert_eq!(on64.dxil, halves.dxil, "on: the 32-lane host's translation");
    assert_ne!(off64.dxil, halves.dxil);
    validate(&on64.dxil);
    let cross_off = with(off, 64, || swizzle_cs(true));
    let cross_on = with(on, 64, || swizzle_cs(true));
    assert_eq!(cross_on.wave_size, Some(64), "code that crosses halves keeps 64-lane waves");
    assert_eq!(cross_on.dxil, cross_off.dxil, "and its translation");
}
