//! Heap handles for AMD's compiler (`lower/amd_heap.rs`): where an index is
//! read once for the wave and where it is marked non-uniform.

use super::bitcode::Attr;
use super::lower::{TEST_FIRST_LANE, TEST_NONUNIFORM};
use super::shader::{Shader, flags};

/// What making one view handle at a per-lane-loaded index (or a constant)
/// gives: (indices read once for the wave, non-uniform handles, wave
/// operations declared).
fn one_handle(pixel: bool, constant: bool, nonuniform: bool) -> (u32, u32, bool) {
    let mut s = Shader::new(pixel);
    let index = if constant {
        s.m.i32(5)
    } else {
        let args = [s.m.i32(0), s.m.i32(0), s.m.i8(0), s.m.undef(s.t.i32)];
        let i32t = s.t.i32;
        s.op(s.entry, "loadInput.i32", Attr::ReadNone, i32t, 4, &args)
    };
    let entry = s.entry;
    s.heap_handle(entry, index, false, nonuniform, (11, 0));
    (s.heap_first_lanes, s.nonuniform_handles, s.flags & flags::WAVE_OPS != 0)
}

/// Runs `f` with the switches as given, on this thread only.
fn with(first_lane: bool, nonuniform_here: bool, f: impl FnOnce()) {
    let was = (TEST_FIRST_LANE.replace(Some(first_lane)), TEST_NONUNIFORM.replace(Some(nonuniform_here)));
    f();
    TEST_FIRST_LANE.set(was.0);
    TEST_NONUNIFORM.set(was.1);
}

#[test]
fn a_pixel_programs_unmarked_index_is_read_once_for_the_wave() {
    with(true, false, || {
        assert_eq!(one_handle(true, false, false), (1, 0, true));
        // A constant has nothing to read, a marked index is per lane.
        assert_eq!(one_handle(true, true, false), (0, 0, false));
        assert_eq!(one_handle(true, false, true), (0, 1, false));
        // Other stages as they were (ggwp/Darner f2fca56f's scope).
        assert_eq!(one_handle(false, false, false), (0, 0, false));
    });
}

#[test]
fn without_the_switch_no_index_is_read_for_the_wave() {
    with(false, false, || {
        assert_eq!(one_handle(true, false, false), (0, 0, false));
    });
}

#[test]
fn a_named_programs_indices_are_marked_and_not_read_for_the_wave() {
    with(true, true, || {
        assert_eq!(one_handle(true, false, false), (0, 1, false));
        assert_eq!(one_handle(false, false, false), (0, 1, false));
        // A constant stays as it is.
        assert_eq!(one_handle(true, true, false), (0, 0, false));
    });
}

#[test]
fn the_defaults_follow_an_amd_rdna_host() {
    use super::lower::TEST_AMD;
    // (Only where the switches are not set in the test's environment.)
    for name in ["VICTORY_HEAP_FIRST_LANE", "VICTORY_HEAP_NONUNIFORM", "VICTORY_SIZE_HANDLE_APART"] {
        if std::env::var_os(name).is_some() {
            return;
        }
    }
    let was = TEST_AMD.replace(Some(true));
    assert!(super::heap_first_lane());
    assert_eq!(super::heap_nonuniform_programs(), vec![0x3e28_ebd6_128b_d351]);
    assert_eq!(super::size_handle_apart(), super::SizeApart::Compute);
    assert!(!super::heap_key().is_empty());
    TEST_AMD.set(Some(false));
    assert!(!super::heap_first_lane());
    assert!(super::heap_nonuniform_programs().is_empty());
    assert_eq!(super::size_handle_apart(), super::SizeApart::Off);
    assert!(super::heap_key().is_empty(), "nothing acts: the key is as before");
    TEST_AMD.set(was);
}
