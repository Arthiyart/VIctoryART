//! The kept spans (`VICTORY_INDEX_HEAP_SPANS`) against every slot's.
//!
//! From ProjectLeonida/mandy d367675c7 (its backend switch, A/B selector and
//! timing bench left out).
use super::{PARTS, Span, SweepState, copy_key};
use std::collections::BTreeMap;
use std::sync::Arc;

type Update = (u32, Option<Span<u32>>);

fn pass(sweep: &mut SweepState<u32>, operations: impl IntoIterator<Item = Update>) -> (u32, Vec<Span<u32>>) {
    for (slot, range) in operations {
        sweep.set(slot, range);
    }
    let snapshot = sweep.snapshot(0);
    let (copies, views) = snapshot.counts();
    let mut refreshes = Vec::with_capacity(copies);
    snapshot.for_each(|span| refreshes.push(span.clone()));
    assert_eq!(refreshes.len(), copies);
    (views, refreshes)
}

fn ordered(sweep: (u32, Vec<Span<u32>>)) -> (u32, Vec<(usize, u64, u64)>) {
    let mut spans: Vec<_> = sweep.1.iter().map(|(copy, low, high)| (copy_key(copy), *low, *high)).collect();
    spans.sort_unstable();
    (sweep.0, spans)
}

fn oracle(slots: &BTreeMap<u32, Span<u32>>) -> (u32, Vec<(usize, u64, u64)>) {
    let mut joined = BTreeMap::new();
    for (copy, low, high) in slots.values() {
        let span = joined.entry(copy_key(copy)).or_insert((*low, *high));
        (span.0, span.1) = (span.0.min(*low), span.1.max(*high));
    }
    (slots.len() as u32, joined.into_iter().map(|(key, (low, high))| (key, low, high)).collect())
}

#[test]
fn indexed_sweep_matches_all_slots_during_rotations_and_recovery() {
    let copies: Vec<_> = (0..32).map(Arc::new).collect();
    let mut sweeps = [SweepState::new(false), SweepState::new(true)];
    let mut slots: BTreeMap<u32, Span<u32>> = BTreeMap::new();
    let mut state = 142u64;
    let mut random = |n: usize| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 32) as usize) % n
    };
    for frame in 0..192 {
        if frame % 53 == 0 {
            slots.clear();
            for sweep in &mut sweeps {
                sweep.clear();
            }
        }
        // Some passes rotate twice before the result is taken, including
        // rereading a part whose previous reads have not been published.
        let part = frame % PARTS;
        let rotations = if frame % 7 == 0 { 2 } else { 1 };
        for _ in 0..rotations {
            slots.retain(|&slot, _| slot as usize % PARTS != part);
            for sweep in &mut sweeps {
                sweep.forget_part(part as u32);
            }
            for turn in 0..160 {
                let slot = if turn < 100 { (random(120) * PARTS + part) as u32 } else { random(9000) as u32 };
                let range = match random(5) {
                    0 => None,
                    1 => slots.get(&slot).cloned(),
                    2 => slots.get(&slot).map(|(copy, low, high)| (copy.clone(), low.saturating_sub(2), high + 1)),
                    _ => {
                        let low = random(140) as u64;
                        Some((copies[random(copies.len())].clone(), low, low + random(500) as u64))
                    }
                };
                match &range {
                    Some(range) => {
                        slots.insert(slot, range.clone());
                    }
                    None => {
                        slots.remove(&slot);
                    }
                }
                for sweep in &mut sweeps {
                    sweep.set(slot, range.clone());
                }
            }
        }
        let expected = oracle(&slots);
        for sweep in &mut sweeps {
            assert_eq!(ordered(pass(sweep, [])), expected, "frame={frame}");
            assert_eq!(ordered(pass(sweep, [])), expected, "frame={frame}, unchanged");
        }
    }
    slots.clear();
    for sweep in &mut sweeps {
        sweep.clear();
        assert_eq!(ordered(pass(sweep, [])), (0, Vec::new()));
    }
    assert!(copies.iter().all(|copy| Arc::strong_count(copy) == 1));
}

#[test]
fn indexed_sweep_repairs_tied_extrema_and_drops_the_last_owner() {
    let a = Arc::new(8);
    let b = Arc::new(8); // Equal data is not descriptor copy identity.
    let mut sweep = SweepState::new(true);
    let inspect = |s: &mut SweepState<u32>, views, spans| assert_eq!(ordered(pass(s, [])), (views, spans));
    for (slot, low, high) in [(0, 10, 67), (16, 10, 55), (32, 13, 67), (7, 11, 51)] {
        sweep.set(slot, Some((a.clone(), low, high)));
    }
    inspect(&mut sweep, 4, vec![(copy_key(&a), 10, 67)]);
    sweep.set(0, None);
    inspect(&mut sweep, 3, vec![(copy_key(&a), 10, 67)]);

    sweep.set(16, Some((a.clone(), 12, 60)));
    sweep.set(32, None);
    inspect(&mut sweep, 2, vec![(copy_key(&a), 11, 60)]);

    sweep.forget_part(0);
    sweep.set(16, Some((b.clone(), u64::MAX, u64::MAX)));
    let mut spans = vec![(copy_key(&a), 11, 51), (copy_key(&b), u64::MAX, u64::MAX)];
    spans.sort_unstable();
    inspect(&mut sweep, 2, spans);
    sweep.set(7, None);
    inspect(&mut sweep, 1, vec![(copy_key(&b), u64::MAX, u64::MAX)]);
    assert_eq!(Arc::strong_count(&a), 1);

    // A write can reuse the retired membership indices in a different part.
    sweep.set(999_999, Some((a.clone(), 0, 0)));
    sweep.forget_part(0);
    inspect(&mut sweep, 1, vec![(copy_key(&a), 0, 0)]);
    assert_eq!(Arc::strong_count(&b), 1);
    sweep.clear();
    assert_eq!(Arc::strong_count(&a), 1);
}
