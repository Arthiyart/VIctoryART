// Moved out of host.rs (file size limit).
use super::{Flight, Late, Line, lands_nothing, line_quiet};

fn flight(number: u64, quiet: bool) -> Late {
    Late::Run(Flight {
        number,
        fence: number,
        lists: Vec::new(),
        order: Vec::new(),
        card: None,
        back: Vec::new(),
        own: None,
        texture_back_ranges: Vec::new(),
        quiet,
    })
}

fn line_of(items: Vec<Late>, settling: bool) -> Line {
    Line {
        line: items,
        written: Vec::new(),
        narrow: Vec::new(),
        lists: 0,
        target: 0,
        settling,
        poke: false,
        landed: Vec::new(),
        in_hand: Vec::new(),
        landing: Vec::new(),
        pushed: 0,
        landed_seq: 0,
    }
}

/// `VICTORY_FRAMES_IN_FLIGHT_CLEAN`: a submission with nothing to land
/// is quiet; a texture read-back or a bottom-of-pipe write is not.
#[test]
fn only_a_flight_with_nothing_to_land_is_quiet() {
    assert!(lands_nothing(&[], &[], None, None, 0, &[]));
    assert!(!lands_nothing(&[], &[(0x1000, 0x2000)], None, None, 0, &[]));
    assert!(!lands_nothing(&[], &[], None, None, 1, &[]));
}

/// The frame is let go only when every flight in the air is quiet, no
/// bottom-of-pipe write waits, and nothing is being landed this moment.
#[test]
fn the_line_is_quiet_only_when_nothing_in_it_writes_back() {
    assert!(line_quiet(&line_of(Vec::new(), false)));
    assert!(line_quiet(&line_of(vec![flight(1, true), flight(2, true)], false)));
    assert!(!line_quiet(&line_of(vec![flight(1, false), flight(2, true)], false)));
    assert!(!line_quiet(&line_of(vec![flight(1, true), flight(2, false)], false)));
    assert!(!line_quiet(&line_of(vec![flight(1, true)], true)));
    assert!(!line_quiet(&line_of(Vec::new(), true)));
    let write = Late::Write(0x1000, crate::queue::Written::Value(1), 8);
    assert!(!line_quiet(&line_of(vec![flight(1, true), write], false)));
}
