use super::calls_with_compare;

/// The compare begins a call; the cuts between the parts stay, in order.
#[test]
fn the_compare_begins_a_call_of_its_own() {
    assert_eq!(calls_with_compare(vec![], Some(3)), [3]);
    assert_eq!(calls_with_compare(vec![2], Some(5)), [2, 5]);
    assert_eq!(calls_with_compare(vec![2, 7], Some(5)), [2, 5, 7]);
}

/// Without a compare, with it first, or at a cut already: as they were.
#[test]
fn nothing_is_cut_twice_or_for_nothing() {
    assert_eq!(calls_with_compare(vec![2, 4], None), [2, 4]);
    assert_eq!(calls_with_compare(vec![2, 4], Some(0)), [2, 4]);
    assert_eq!(calls_with_compare(vec![2, 4], Some(4)), [2, 4]);
}
