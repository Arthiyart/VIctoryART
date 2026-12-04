use super::allocator_cap_for as cap;

// From voidopcode/vilocity 4ea5b295a
#[test]
fn unset_bounds_by_default_only_a_number_any_card_and_zero_none() {
    assert_eq!(cap(None, true), Some(256));
    assert_eq!(cap(None, false), None);
    assert_eq!(cap(Some("0"), true), None);
    assert_eq!(cap(Some(" 300 "), false), Some(300));
    assert_eq!(cap(Some("300"), true), Some(300));
    assert_eq!(cap(Some("lots"), true), Some(256));
    assert_eq!(cap(Some("lots"), false), None);
}
