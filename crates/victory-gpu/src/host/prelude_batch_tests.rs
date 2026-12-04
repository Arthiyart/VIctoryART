use super::prelude_batch_free;

/// A batch records again only once its submission finished, the lag
/// ago. From bymsec/victory-rx580 5108b97.
#[test]
fn a_batch_waits_for_its_submission_and_the_lag() {
    assert!(!prelude_batch_free(10, 9, 0));
    assert!(prelude_batch_free(10, 10, 0));
    assert!(!prelude_batch_free(10, 25, 16));
    assert!(prelude_batch_free(10, 26, 16));
    assert!(!prelude_batch_free(1, 3, 16));
}
