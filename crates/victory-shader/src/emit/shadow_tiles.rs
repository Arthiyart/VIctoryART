//! The shadow passes' scalar R32_UINT views read and written as integers
//! (`VICTORY_SHADOW_TILE_INT=1`, off by default). From lobomfz/VIctory-xmem
//! 90e0ffd, d5b11d8, 77f18c8 and 51da983 (delacor, PR #669), after
//! gamingwithhomie/larp #730, #1033 and owsware/larp #1198.
//!
//! Four compute programs of the cascade shadows keep packed tile
//! coordinates and flags in a view of 32-bit unsigned integers: the
//! classifier (`9991e29feaa26e3e`), the cascade pass (`191ecaed66eea3b1`)
//! and two raster classifiers (`673538104...`, `4e9b58cc637d9272`, which
//! also stores through it), all through table 0, dword 480; the cascade pass
//! also reads an R32_UINT SRV at table 0, dword 40 (`buffer_load_format_x`
//! at 0x0a4c). The translator declares every typed buffer access a 4-channel
//! float one and moves the bits as they come; through a view of an integer
//! format that is a mismatch D3D12 leaves undefined (a driver may convert
//! the value, not pass the bits). Here these accesses are declared as what
//! the view is: one 32-bit unsigned channel, loaded and stored as integers.
//!
//! On AMD's cards the typed load and store follow the view's format and
//! pass the bits either way, so no change in the picture is expected there;
//! the fix is for cards whose drivers convert. Only these programs, by the
//! 16 hex digits a run's log names them by; the host keys their
//! translations apart while it is on (`victory-gpu`'s shader cache).

use std::cell::Cell;
use std::sync::atomic::{AtomicU32, Ordering};

/// The programs (the 16 hex digits a run's log names each by, as a number)
/// and the sizes of their containers.
const PROGRAMS: [(u64, &[usize]); 4] = [
    // CS cascade pass: the tile list and the cascade index SRV
    (0x191e_caed_66ee_a3b1, &[15_072]),
    // CS classifier
    (0x9991_e29f_eaa2_6e3e, &[9_412]),
    // the raster classifiers (the second also stores)
    (0x6735_3810_417f_6c19, &[3_488, 3_528]),
    (0x4e9b_58cc_637d_9272, &[3_488, 3_528]),
];

/// `VICTORY_SHADOW_TILE_INT=1`: on (off by default).
pub fn shadow_tile_int() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHADOW_TILE_INT").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// The tests' way to translate with the rule on or off whatever the switch says.
    static FORCED: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Runs `f` with the rule on or off, for the tests.
#[cfg(test)]
pub(crate) fn with_shadow_tile_int<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let before = FORCED.replace(Some(on));
    let r = f();
    FORCED.set(before);
    r
}

/// Whether a container of `len` bytes named `name` is one of the programs.
pub fn is_program(name: u64, len: usize) -> bool {
    PROGRAMS.iter().any(|&(n, sizes)| n == name && sizes.contains(&len))
}

/// Whether a container of `len` bytes may be one of the programs (before
/// it is hashed).
pub fn may_be_program(len: usize) -> bool {
    PROGRAMS.iter().any(|&(_, sizes)| sizes.contains(&len))
}

thread_local! {
    /// Whether the container being translated on this thread is one of the
    /// programs, with the rule on ([`note`]).
    static HERE: Cell<bool> = const { Cell::new(false) };
}

/// Notes the container about to be translated on this thread
/// (`crate::emit::translate` notes its own).
pub(super) fn note(container: &[u8]) {
    let here = shadow_tile_int()
        && may_be_program(container.len())
        && super::lower::container_name(container).is_some_and(|name| is_program(name, container.len()));
    HERE.set(here);
}

/// Whether the program being translated on this thread has its tile views
/// read and written as integers.
pub(super) fn here() -> bool {
    #[cfg(test)]
    if ANY.get() {
        return true;
    }
    HERE.get()
}

#[cfg(test)]
thread_local! {
    /// The tests' way to lower every one-channel typed access through a
    /// table as one to the tile view, in any program.
    static ANY: Cell<bool> = const { Cell::new(false) };
}

/// Whether a typed access through the table entry `place` (root parameter,
/// dword) is one to the tile view.
pub(super) fn tile_view(place: Option<(u8, u32)>) -> bool {
    #[cfg(test)]
    if ANY.get() {
        return place.is_some();
    }
    place == Some((0, 480))
}

/// Whether a typed load of one channel at `offset` through `place` is the
/// cascade pass's read of its R32_UINT SRV.
pub(super) fn index_view(place: Option<(u8, u32)>, offset: usize) -> bool {
    place == Some((0, 40)) && offset == 0x0a4c
}

/// Accesses lowered as integers since the start (the log's count).
static ACCESSES: AtomicU32 = AtomicU32::new(0);

/// Counts an access lowered as an integer one; one line the first time.
pub(super) fn counted() {
    if ACCESSES.fetch_add(1, Ordering::Relaxed) == 0 {
        eprintln!("VICTORY_SHADOW_TILE_INT: the shadow tile views of a named program are read and written as integers");
    }
}

/// Accesses lowered as integers since the start.
pub fn accesses() -> u32 {
    ACCESSES.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shadow_tile_int_names_only_its_programs() {
        assert!(is_program(0x191e_caed_66ee_a3b1, 15_072));
        assert!(!is_program(0x191e_caed_66ee_a3b1, 9_412));
        assert!(is_program(0x4e9b_58cc_637d_9272, 3_528));
        assert!(!is_program(0x7b2c_3c1d_b229_8f44, 11_648));
        assert!(may_be_program(3_488) && !may_be_program(3_489));
        assert!(tile_view(Some((0, 480))) && !tile_view(Some((1, 480))) && !tile_view(None));
        assert!(index_view(Some((0, 40)), 0x0a4c) && !index_view(Some((0, 40)), 0x0a50));
        // off: no container is noted
        with_shadow_tile_int(false, || note(&[0; 15_072]));
        assert!(!here());
    }

    /// The integer forms validate: every one-channel typed access through a
    /// table of the samples (`VICTORY_SHADER_SAMPLES`, see `tile_balance`'s
    /// tests) lowered as one to the tile view.
    #[cfg(windows)]
    #[test]
    fn shadow_tile_int_forms_validate() {
        use super::super::validator::Validator;
        let Some(dir) = std::env::var_os("VICTORY_SHADER_SAMPLES") else { return };
        let Ok(mut v) = Validator::load(Validator::default_path().as_deref()) else { return };
        let mut paths: Vec<_> = std::fs::read_dir(dir).unwrap().filter_map(Result::ok).map(|e| e.path()).collect();
        paths.retain(|p| p.extension().is_some_and(|x| x == "cdxil"));
        paths.sort();
        let (before, mut changed) = (accesses(), 0);
        for path in paths {
            let bytes = std::fs::read(&path).unwrap();
            let plain = super::super::translate(&bytes).map(|s| s.dxil);
            ANY.set(true);
            let int = super::super::translate(&bytes).map(|s| s.dxil);
            ANY.set(false);
            assert_eq!(plain.is_ok(), int.is_ok(), "{}", path.display());
            if let (Ok(a), Ok(mut b)) = (plain, int)
                && a != b
            {
                v.validate(&mut b).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
                changed += 1;
            }
        }
        eprintln!("{changed} programs changed, {} accesses as integers, all validate", accesses() - before);
    }
}
