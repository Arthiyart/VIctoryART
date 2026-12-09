//! `CS_ShadowTileBalanceRTCost` (`7b2c3c1db2298f44`) with its tile loop
//! bounded as the console's array bounds it (`VICTORY_TILE_BALANCE_CLAMP`,
//! on unless `=0`). From TrustNo1/Darner 4aa5ce6 (Lucid).
//!
//! The program (wave64, 8 x 6 threads, no LDS) first fills a 12-entry
//! register array, `v11..v22`, from slices 1 to 12 of a 3D texture, then
//! reads a range from slice 0 (packed hi16/lo16 texels) and goes round
//! `for i in lo..=hi` reading entry i (`v_movrels_b32 v56, v11` at 0x14e4).
//! The loop counter is the array index itself, so on data the console's
//! array can hold the loop runs at most 12 rounds, i = 0..=11. On the PC some
//! lanes read ranges far past that (up to 65,535) and went round until the
//! loop limit: 0.4-0.9 ms of card time a frame, and a lane the limit stops
//! leaves without writing (16 x 16 sun-shadow tile "staircases" that grew
//! over a run with `VICTORY_SHADER_LOOP_LIMIT_OF=7b2c3c1db2298f44:1024`).
//!
//! The rule makes the range's end `min(hi, 11)` before the loop's entry test:
//!
//! ```text
//! 0x114c  v_cmp_gt_u32 vcc, v28, v29   ->  v_min_u32 v29, 11, v29
//! 0x116c  v_mov_b32 v42, v32           ->  v_cmp_gt_u32 vcc, v28, v29
//! ```
//!
//! The compare moves down 8 instructions into the place of a move that
//! changes nothing (v42 was set to v32's 0 at 0x112c and is not written
//! between); VCC is not written between the two places and is read first by
//! the `s_or_b64` at 0x1170, v29 is not read between. So for every range with
//! `hi <= 11` the program is the console's to the bit; for any other, the
//! lanes go round at most 12 times (none if `lo > 11`) and leave the loop by
//! its own test, writing their results as every lane does.
//!
//! The console code is patched before translation, and only where the
//! program is exactly this one: its stage, wave size and code size, the words
//! in both places, and (when the host gave the translator its container
//! names, `set_container_hasher`) the 16 hex digits a run's log names it by.
//! The host keys this program's translation apart while the rule is on
//! (`victory-gpu`'s shader cache), so no other translation changes.

use crate::native::{HwStage, NativeProgram};

/// The 16 hex digits a run's log names the program by (the start of the
/// BLAKE3 hash of its container), as a number.
pub const PROGRAM: u64 = 0x7b2c_3c1d_b229_8f44;
/// Its code's size.
const CODE_BYTES: usize = 11_648;
/// The loop's entry test, `v_cmp_gt_u32 vcc, v28, v29` (`lo > hi`: no round).
const ENTRY_TEST: usize = 0x114c;
const ENTRY_TEST_WORD: u32 = 0x7d88_3b1c;
/// `v_mov_b32 v42, v32`, which writes the 0 v42 already holds.
const SPARE: usize = 0x116c;
const SPARE_WORD: u32 = 0x7e54_0320;
/// `v_min_u32 v29, 11, v29` (VOP2 0x13, the inline constant 11 as source 0).
const CLAMP_WORD: u32 = 0x263a_3a8b;
/// The last index of the console's array.
pub(crate) const LAST_INDEX: u32 = 11;
// (the bound's source 0 is the inline constant of that index: 128 + n)
const _: () = assert!(CLAMP_WORD & 0x1ff == 128 + LAST_INDEX);

#[cfg(test)]
thread_local! {
    /// The tests' way to translate with the rule on or off whatever the switch says.
    static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with the rule on or off, for the tests.
#[cfg(test)]
pub(crate) fn with_clamp<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let before = FORCED.replace(Some(on));
    let r = f();
    FORCED.set(before);
    r
}

/// `VICTORY_TILE_BALANCE_CLAMP`: on unless set to `0`.
pub fn tile_balance_clamp() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TILE_BALANCE_CLAMP").is_none_or(|v| v != "0"))
}

fn word(code: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(code[at..at + 4].try_into().unwrap())
}

/// Whether `native` is the program's code as the rule expects it (the
/// container's name aside).
fn is_program_code(native: &NativeProgram) -> bool {
    native.stage == HwStage::Cs
        && native.wave64
        && native.code.len() == CODE_BYTES
        && word(&native.code, ENTRY_TEST) == ENTRY_TEST_WORD
        && word(&native.code, SPARE) == SPARE_WORD
}

/// Bounds the tile loop of `native` if the rule is on and `container` is the
/// program; whether it did.
pub(super) fn apply(container: &[u8], native: &mut NativeProgram) -> bool {
    let found = tile_balance_clamp()
        && is_program_code(native)
        && super::lower::container_name(container).is_none_or(|name| name == PROGRAM);
    if found {
        clamp(&mut native.code);
        note();
    }
    found
}

/// The two words of the rule, on code already checked to be the program's.
pub(crate) fn clamp(code: &mut [u8]) {
    code[ENTRY_TEST..ENTRY_TEST + 4].copy_from_slice(&CLAMP_WORD.to_le_bytes());
    code[SPARE..SPARE + 4].copy_from_slice(&ENTRY_TEST_WORD.to_le_bytes());
}

/// One line per process the first time the program is bounded (stderr, as
/// the translator's other notes; a cached translation says nothing here, the
/// host's shader cache says it instead).
fn note() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        eprintln!(
            "VICTORY_TILE_BALANCE_CLAMP: CS_ShadowTileBalanceRTCost ({PROGRAM:016x}) translated with its tile loop bounded to 12 rounds"
        );
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gfx10;
    use crate::native::{ComputeIo, StageIo};

    /// The instructions at the two places the rule writes.
    fn names_at(code: &[u8]) -> (Option<&'static str>, Option<&'static str>) {
        let insts = gfx10::decode(code).unwrap();
        let at = |offset| insts.iter().find(|i| i.offset == offset).and_then(gfx10::Instruction::name);
        (at(ENTRY_TEST), at(SPARE))
    }

    /// A compute program of the size with the words in place (no-ops
    /// elsewhere, then `s_endpgm`).
    fn lookalike() -> NativeProgram {
        let words = CODE_BYTES / 4;
        let mut code: Vec<u8> = (0..words)
            .flat_map(|i| if i == words - 1 { 0xbf81_0000u32 } else { 0xbf80_0000 }.to_le_bytes())
            .collect();
        code[ENTRY_TEST..ENTRY_TEST + 4].copy_from_slice(&ENTRY_TEST_WORD.to_le_bytes());
        code[SPARE..SPARE + 4].copy_from_slice(&SPARE_WORD.to_le_bytes());
        NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 80,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Cs(ComputeIo { rsrc2: 0, threads: [8, 6, 1] }),
            code,
        }
    }

    #[test]
    fn tile_balance_writes_the_bound_then_the_entry_test() {
        let mut native = lookalike();
        let before = native.code.clone();
        assert_eq!(names_at(&before), (Some("v_cmp_gt_u32"), Some("v_mov_b32")));
        clamp(&mut native.code);
        assert_eq!(names_at(&native.code), (Some("v_min_u32"), Some("v_cmp_gt_u32")));
        assert_eq!(native.code[SPARE..SPARE + 4], before[ENTRY_TEST..ENTRY_TEST + 4]);
        let changed: Vec<usize> = (0..before.len()).step_by(4).filter(|&i| before[i..i + 4] != native.code[i..i + 4]).collect();
        assert_eq!(changed, [ENTRY_TEST, SPARE]);
    }

    /// The `.cdxil` containers of `VICTORY_SHADER_SAMPLES` (a folder of
    /// shaders as the title gave them, `VICTORY_SHADER_SAVE`), by name; none
    /// without it.
    fn samples() -> Vec<std::path::PathBuf> {
        let Some(dir) = std::env::var_os("VICTORY_SHADER_SAMPLES") else { return Vec::new() };
        let Ok(entries) = std::fs::read_dir(dir) else { return Vec::new() };
        let mut paths: Vec<_> = entries
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "cdxil"))
            .collect();
        paths.sort();
        paths
    }

    fn compute_program(container: &[u8]) -> Option<NativeProgram> {
        let c = crate::dxbc::Container::parse(container).ok()?;
        let part = c.part(crate::dxbc::FourCC::DXIL).or(c.part(crate::dxbc::FourCC::ACCC))?;
        crate::native_programs(part.data).ok()?.into_iter().find(|p| p.stage == HwStage::Cs)
    }

    /// The program itself, if the samples have it: the words the rule
    /// expects are there, it writes those two alone, and the program
    /// translates with and without it, to different DXIL.
    #[test]
    fn tile_balance_bounds_the_program_itself() {
        let Some(path) = samples().into_iter().find(|p| p.to_string_lossy().contains("7b2c3c1db2298f44")) else {
            return;
        };
        let container = std::fs::read(path).unwrap();
        let mut native = compute_program(&container).expect("a compute program");
        let before = native.code.clone();
        assert_eq!(names_at(&before), (Some("v_cmp_gt_u32"), Some("v_mov_b32")));
        assert!(is_program_code(&native));
        assert!(!with_clamp(false, || apply(&container, &mut native)));
        assert_eq!(native.code, before);
        assert!(with_clamp(true, || apply(&container, &mut native)));
        let changed: Vec<usize> = (0..before.len()).step_by(4).filter(|&i| before[i..i + 4] != native.code[i..i + 4]).collect();
        assert_eq!(changed, [ENTRY_TEST, SPARE]);
        let on = with_clamp(true, || super::super::translate(&container)).expect("translates bounded");
        let off = with_clamp(false, || super::super::translate(&container)).expect("translates as it was");
        assert_ne!(on.dxil, off.dxil);
        #[cfg(windows)]
        {
            use super::super::validator::Validator;
            match Validator::load(Validator::default_path().as_deref()) {
                Ok(mut v) => {
                    for (name, shader) in [("on", &on), ("off", &off)] {
                        let mut dxil = shader.dxil.clone();
                        v.validate(&mut dxil).unwrap_or_else(|e| panic!("{name}: {e}"));
                    }
                    eprintln!("both translations validate");
                }
                Err(e) => eprintln!("no validator ({e})"),
            }
        }
    }

    /// Every other program of the samples translates to the same bytes with
    /// the rule on and off.
    #[test]
    fn tile_balance_leaves_other_programs_alone() {
        let mut same = 0;
        for path in samples().into_iter().filter(|p| !p.to_string_lossy().contains("7b2c3c1db2298f44")) {
            let bytes = std::fs::read(&path).unwrap();
            let on = with_clamp(true, || super::super::translate(&bytes)).map(|s| s.dxil);
            let off = with_clamp(false, || super::super::translate(&bytes)).map(|s| s.dxil);
            match (on, off) {
                (Ok(a), Ok(b)) => assert!(a == b, "{}: translations differ", path.display()),
                (a, b) => assert_eq!(a.is_ok(), b.is_ok(), "{}", path.display()),
            }
            same += 1;
        }
        eprintln!("{same} other programs the same");
    }

    #[test]
    fn tile_balance_leaves_other_code_alone() {
        // off: nothing
        let mut native = lookalike();
        let before = native.code.clone();
        assert!(!with_clamp(false, || apply(b"any container", &mut native)));
        assert_eq!(native.code, before);
        // another size, another word, wave32, another stage: nothing
        for change in 0..4 {
            let mut other = lookalike();
            match change {
                0 => other.code.extend_from_slice(&0xbf80_0000u32.to_le_bytes()),
                1 => other.code[SPARE] ^= 1,
                2 => other.wave64 = false,
                _ => other.stage = HwStage::Ps,
            }
            let before = other.code.clone();
            assert!(!with_clamp(true, || apply(b"any container", &mut other)), "change {change}");
            assert_eq!(other.code, before, "change {change}");
        }
    }
}
