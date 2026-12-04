use super::*;

/// The tests that use the taking thread, the gate or the mutants, one at a
/// time (they share the thread, the pending takes and [`MUTANT`]).
static ONE: Mutex<()> = Mutex::new(());

fn one() -> std::sync::MutexGuard<'static, ()> {
    ONE.lock().unwrap_or_else(|e| e.into_inner())
}

#[test]
fn levels_are_off_unless_one_or_two() {
    assert_eq!(parse(None), 0);
    assert_eq!(parse(Some("0")), 0);
    assert_eq!(parse(Some("1")), 1);
    assert_eq!(parse(Some(" 2 ")), 2);
    assert_eq!(parse(Some("3")), 0);
    assert_eq!(parse(Some("yes")), 0);
}

#[test]
fn the_scope_says_now_and_puts_back_what_was() {
    assert!(!now());
    {
        let _outer = scope(true);
        assert!(now());
        {
            let _inner = scope(false);
            assert!(!now());
        }
        assert!(now());
    }
    assert!(!now());
}

#[test]
fn placed_copies_overlap_only_what_was_taken_of_the_same_copy() {
    let ranges = [(100usize, 200usize), (300, 304)];
    let dirty = || [(1usize, &ranges[..]), (2usize, &[(0usize, 8usize)][..])].into_iter();
    // Inside, across an end, around.
    assert!(overlaps_by([(1, 150, 4)].into_iter(), dirty()));
    assert!(overlaps_by([(1, 90, 11)].into_iter(), dirty()));
    assert!(overlaps_by([(1, 199, 1)].into_iter(), dirty()));
    assert!(overlaps_by([(1, 0, 1000)].into_iter(), dirty()));
    assert!(overlaps_by([(2, 7, 1)].into_iter(), dirty()));
    // Touching is not overlapping; nor another copy, nor nothing.
    assert!(!overlaps_by([(1, 90, 10)].into_iter(), dirty()));
    assert!(!overlaps_by([(1, 200, 100)].into_iter(), dirty()));
    assert!(!overlaps_by([(1, 304, 4)].into_iter(), dirty()));
    assert!(!overlaps_by([(3, 150, 4)].into_iter(), dirty()));
    assert!(!overlaps_by([(1, 150, 0)].into_iter(), dirty()));
    assert!(!overlaps_by(std::iter::empty(), dirty()));
    // Any one of several.
    assert!(overlaps_by([(3, 0, 8), (2, 0, 1)].into_iter(), dirty()));
}

#[test]
fn the_line_says_nothing_with_nothing_left_and_per_frame_otherwise() {
    assert!(text(&[0; 11], 30.0, [0; 3]).is_none());
    let mut s = [0u64; 11];
    s[LEFT] = 600;
    s[LINE_NS] = 15_000_000;
    s[GATES] = 600;
    s[GATE_NS] = 3_000_000;
    s[GATE_WAITED] = 30;
    s[TAKER_BYTES] = 30 << 20;
    let line = text(&s, 30.0, [0; 3]).unwrap_or_default();
    assert!(line.contains("20.0 takes left pending"), "{line}");
    assert!(line.contains("0.50 ms in the stage's taking"), "{line}");
    assert!(line.contains("0.10 ms at the next submission's gate (1.0 of 20.0 waited)"), "{line}");
    assert!(line.contains("1.00 MB"), "{line}");
    let line = text(&s, 30.0, [5, 1 << 20, 0]).unwrap_or_default();
    assert!(line.contains("check since the start: 5 takes, 1.0 MB, 0 not what was taken"), "{line}");
}

/// A CPU side and a take's memory as `send::take` lays them out for it: two
/// long runs and the pairs of three short ranges.
struct Take {
    side: Vec<u8>,
    memory: Vec<u8>,
    moves: Vec<(usize, usize, usize)>,
    pairs: Vec<(usize, Vec<(usize, usize)>, usize)>,
}

const SIDE: usize = 3 << 20;
const LONG: usize = 1 << 20;
const SHORTS: [(usize, usize); 3] = [(16, 32), (4096, 4100), (8192, 8448)];

impl Take {
    fn new(seed: u8) -> Take {
        let side: Vec<u8> = (0..SIDE).map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed)).collect();
        let words: usize = SHORTS.iter().map(|&(a, b)| (b - a) / 4).sum();
        let memory = vec![0u8; 2 * LONG + words * 8];
        let mut take = Take { side, memory, moves: Vec::new(), pairs: Vec::new() };
        let from = take.side.as_ptr() as usize;
        let to = take.memory.as_mut_ptr() as usize;
        take.moves = vec![(from + 65536, to, LONG), (from + 2 * LONG, to + LONG, LONG)];
        take.pairs = vec![(from, SHORTS.to_vec(), to + 2 * LONG)];
        take
    }

    /// Whether the memory holds what the side holds now.
    fn holds_the_side(&self) -> bool {
        self.holds(&self.side)
    }

    /// Whether the memory holds what `side` (as the side's bytes) holds.
    fn holds(&self, side: &[u8]) -> bool {
        let from = self.side.as_ptr() as usize;
        let to = self.memory.as_ptr() as usize;
        let moved = self.moves.iter().all(|&(f, t, n)| side[f - from..f - from + n] == self.memory[t - to..t - to + n]);
        let mut at = 2 * LONG;
        let paired = SHORTS.iter().all(|&(a, b)| {
            (a..b).step_by(4).all(|offset| {
                let pair = &self.memory[at..at + 8];
                at += 8;
                pair[..4] == (offset as u32).to_le_bytes() && pair[4..] == side[offset..offset + 4]
            })
        });
        moved && paired
    }

    /// What a later submission's refresh does: writes every byte the take
    /// reads.
    fn write_the_side(&mut self) {
        let p = self.side.as_mut_ptr();
        for i in 0..SIDE {
            // SAFETY: inside the side; volatile, the taking thread may read
            // it (with a mutant only).
            unsafe { p.add(i).write_volatile(!p.add(i).read_volatile()) };
        }
    }
}

#[test]
fn the_taking_thread_takes_what_the_sides_held_and_the_gate_waits_for_it() {
    let _one = one();
    MUTANT.store(0, Ordering::Relaxed);
    for seed in 0..3u8 {
        let mut take = Take::new(seed);
        let expect = expect_of(&take.moves, &take.pairs);
        let aside = give(take.pairs.clone(), take.moves.clone(), Vec::new());
        push(Wait::Taking(aside.taking()));
        gate();
        assert!(aside.0.is_done(), "the gate returned before the take was done");
        assert!(take.holds_the_side(), "the memory is not what the side held");
        assert!(expect.verify(), "the check found a take that is right wrong");
        // What comes after the gate does not change what was taken.
        let before = take.memory.clone();
        take.write_the_side();
        assert_eq!(take.memory, before);
        assert!(!take.holds_the_side());
        drop(aside);
    }
}

#[test]
fn a_take_waited_for_by_its_holder_is_done() {
    let _one = one();
    MUTANT.store(0, Ordering::Relaxed);
    let take = Take::new(7);
    let aside = give(take.pairs.clone(), take.moves.clone(), Vec::new());
    aside.wait();
    assert!(take.holds_the_side());
    // Dropped while it is not waited for, it waits.
    let take = Take::new(8);
    drop(give(take.pairs.clone(), take.moves.clone(), Vec::new()));
    assert!(take.holds_the_side());
}

#[test]
fn the_gate_waits_for_every_take_left_and_then_for_none() {
    let _one = one();
    MUTANT.store(0, Ordering::Relaxed);
    let takes: Vec<Take> = (0..4).map(Take::new).collect();
    let asides: Vec<Aside> = takes.iter().map(|t| give(t.pairs.clone(), t.moves.clone(), Vec::new())).collect();
    for aside in &asides {
        push(Wait::Taking(aside.taking()));
    }
    gate();
    assert!(asides.iter().all(|a| a.0.is_done()));
    assert!(takes.iter().all(Take::holds_the_side));
    assert_eq!(PENDING_N.load(Ordering::Acquire), 0);
    assert!(PENDING.lock().unwrap().is_empty());
    // Nothing left: at once.
    gate();
}

#[test]
fn the_long_copies_left_on_the_kept_threads_are_waited_for_at_the_gate() {
    let _one = one();
    MUTANT.store(0, Ordering::Relaxed);
    let take = Take::new(3);
    // SAFETY: the test's side and memory.
    unsafe { scatter(&take.pairs) };
    let beside = crate::shadow::copy_all_beside(take.moves.clone());
    push(Wait::Beside(beside.clone()));
    gate();
    assert!(take.holds_the_side());
    drop(beside);
}

/// The oracle against mutant 1 (the take said done before it is made): the
/// gate returns at once, the next submission writes the side, and the take
/// holds the later bytes. The check sees it; so does the comparison.
#[test]
fn mutant_1_a_take_said_done_early_is_caught() {
    let _one = one();
    MUTANT.store(1, Ordering::Relaxed);
    let mut take = Take::new(11);
    let expect = expect_of(&take.moves, &take.pairs);
    let original = take.side.clone();
    let aside = give(take.pairs.clone(), take.moves.clone(), Vec::new());
    push(Wait::Taking(aside.taking()));
    gate();
    take.write_the_side();
    // (The mutant's thread copies after its sleep; the real wait for it.)
    std::thread::sleep(std::time::Duration::from_millis(80));
    MUTANT.store(0, Ordering::Relaxed);
    let taken_original = take.holds(&original);
    assert!(!taken_original, "mutant 1 survived: the take holds the bytes as they were taken");
    assert!(!expect.verify(), "mutant 1 survived the check");
    drop(aside);
}

/// Mutant 2 (the gate does not wait): the take may still be running when the
/// next submission writes. The oracle: right after the gate the take is done.
#[test]
fn mutant_2_a_gate_that_does_not_wait_is_caught() {
    let _one = one();
    MUTANT.store(2, Ordering::Relaxed);
    let take = Take::new(12);
    let left: Vec<Aside> = (0..8).map(|_| give(take.pairs.clone(), take.moves.clone(), Vec::new())).collect();
    for aside in &left {
        push(Wait::Taking(aside.taking()));
    }
    gate();
    let all_done = left.iter().all(|a| a.0.is_done());
    MUTANT.store(0, Ordering::Relaxed);
    drop(left);
    assert!(!all_done, "mutant 2 survived: the takes were done anyway");
}

#[test]
fn the_check_sees_one_byte_changed_in_the_memory() {
    let take = Take::new(5);
    // SAFETY: the test's side and memory.
    unsafe { scatter(&take.pairs) };
    crate::shadow::copy_all_beside(take.moves.clone()).join();
    let mut take = take;
    let expect = expect_of(&take.moves, &take.pairs);
    let at = take.moves[1].1 - take.memory.as_ptr() as usize + 12345;
    take.memory[at] ^= 1;
    assert!(!expect.verify());
    // Once per take.
    assert!(expect.verify());
    let take = Take::new(6);
    // SAFETY: as above.
    unsafe { scatter(&take.pairs) };
    crate::shadow::copy_all_beside(take.moves.clone()).join();
    let expect = expect_of(&take.moves, &take.pairs);
    let mut take = take;
    let pair_word = 2 * LONG + 8 + 4;
    take.memory[pair_word] ^= 0x80;
    assert!(!expect.verify());
}

/// A copy with a plain CPU side at a title address far from 0 (as in game:
/// 0xd5c5cb870 and the like), its side filled with a pattern.
fn copy_at(start: u64, len: usize) -> Arc<Shadow> {
    let shadow = Shadow::unbacked_plain(start, len as u64, false);
    let side = shadow.card_data().cast_mut();
    for i in 0..len {
        // SAFETY: the copy's plain side holds `len` bytes.
        unsafe { side.add(i).write((i as u8).wrapping_mul(13).wrapping_add(1)) };
    }
    shadow
}

const START: u64 = 0xd_5c5c_0000;

/// The writer t81-check found: a copy at its place (`batch.placed`, known by
/// its title address) over a range the take reads. Compared as a title
/// address with the take's offsets it was never found to overlap.
#[test]
fn a_copy_at_its_place_is_known_by_its_title_address() {
    let shadow = copy_at(START, 64 << 10);
    let dirty = [(shadow.clone(), vec![(256usize, 512usize)])];
    let other: Vec<u8> = vec![0xa5; 16];
    let at = START as usize + 300;
    // Over a range taken, with other bytes: waited for.
    assert!(overlaps(&[(shadow.clone(), at, other.clone())], &dirty));
    // (As it was: the title address against the offsets, never.)
    assert!(!overlaps_by([(Arc::as_ptr(&shadow) as usize, at, other.len())].into_iter(), dirty.iter().map(|(s, r)| (Arc::as_ptr(s) as usize, &r[..]))));
    // Beside it, touching its end, or before the copy: not.
    assert!(!overlaps(&[(shadow.clone(), START as usize + 512, other.clone())], &dirty));
    assert!(!overlaps(&[(shadow.clone(), START as usize + 240, other.clone())], &dirty));
    assert!(!overlaps(&[(shadow.clone(), START as usize - 64, vec![1; 64])], &dirty));
    // Across the copy's start into a range taken (cut as `placed_copy` cuts).
    let dirty0 = [(shadow.clone(), vec![(0usize, 8usize)])];
    assert!(overlaps(&[(shadow.clone(), START as usize - 4, vec![0xee; 8])], &dirty0));
    // The bytes the side holds already: nothing the take reads changes.
    let held = shadow.side_bytes(300, 16);
    let same = STATS[PLACED_SAME].load(Ordering::Relaxed);
    assert!(!overlaps(&[(shadow.clone(), at, held)], &dirty));
    assert!(STATS[PLACED_SAME].load(Ordering::Relaxed) > same);
}

/// The writer reproduced: a take left pending (its copy made later by
/// another thread), then the copies at their place as `Host::submit` makes
/// them (`before_placed`, `Shadow::placed_copy`) over what it reads. The
/// take must hold the side as it was taken; the check must agree.
#[test]
fn a_copy_at_its_place_over_a_pending_take_waits_for_it() {
    let _one = one();
    MUTANT.store(0, Ordering::Relaxed);
    let len = 64 << 10;
    let shadow = copy_at(START, len);
    let side = shadow.card_data() as usize;
    let taken = shadow.side_bytes(0, len);
    let mut memory = vec![0u8; 4096];
    let to = memory.as_mut_ptr() as usize;
    // A long copy of offsets 256..4352.
    let moves = vec![(side + 256, to, 4096)];
    let dirty = [(shadow.clone(), vec![(256usize, 4352usize)])];
    let mut expect = expect_of(&moves, &[]);
    expect.sides = vec![(side, len, START)];
    let taking = Arc::new(Taking::new());
    push(Wait::Taking(taking.clone()));
    let copier = {
        let taking = taking.clone();
        let moves = moves.clone();
        std::thread::spawn(move || {
            // (The taking thread comes to it late.)
            std::thread::sleep(std::time::Duration::from_millis(60));
            for (from, to, n) in moves {
                // SAFETY: the test's side and memory, alive until joined.
                unsafe { std::ptr::copy_nonoverlapping(from as *const u8, to as *mut u8, n) };
            }
            taking.finish();
        })
    };
    // The copies at their place, as `Host::submit` makes them.
    let placed = vec![(shadow.clone(), START as usize + 1000, vec![0x5a; 64])];
    before_placed(&placed, &dirty);
    for (shadow, at, bytes) in &placed {
        shadow.placed_copy(*at, bytes);
    }
    gate();
    copier.join().unwrap();
    assert_eq!(&memory[..], &taken[256..4352], "the take holds what a copy at its place wrote after it was taken");
    assert!(expect.verify(), "the check found the take wrong");
    // The side has the copy's bytes now.
    assert_eq!(shadow.side_bytes(1000, 64), vec![0x5a; 64]);
}

/// The check says where: a take whose CPU side was written between the take
/// and its copy.
#[test]
fn the_check_says_the_side_was_written_between_the_take_and_its_copy() {
    let len = 16 << 10;
    let shadow = copy_at(START, len);
    let side = shadow.card_data() as usize;
    let mut memory = vec![0u8; 1024 + 16 * 8];
    let to = memory.as_mut_ptr() as usize;
    let moves = vec![(side + 2048, to, 1024)];
    let pairs = vec![(side, vec![(64usize, 128usize)], to + 1024)];
    let mut expect = expect_of(&moves, &pairs);
    expect.sides = vec![(side, len, START)];
    // Written between: then copied.
    shadow.placed_copy(START as usize + 2100, &[0xff; 8]);
    // SAFETY: the test's side and memory.
    unsafe {
        std::ptr::copy_nonoverlapping((side + 2048) as *const u8, to as *mut u8, 1024);
        scatter(&pairs);
    }
    let found = expect.found();
    assert_eq!(found.differ, 1);
    assert_eq!(found.side_as_memory, 1);
    let (address, bytes, kind) = found.first.unwrap();
    assert_eq!((address, bytes), (START + 2048, 1024));
    assert!(kind.contains("between the take and its copy"), "{kind}");
    assert!(!expect.verify());
}
