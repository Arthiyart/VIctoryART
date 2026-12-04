use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Sets its flag when dropped.
struct Flag(Arc<AtomicBool>);
impl Drop for Flag {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

/// The critical bury lag: 4 on a small host unless set, a number set
/// wins anywhere, anything else (`off`) turns it off.
// From vix0e0e/VIctory-LITE bd392f0fa
#[test]
fn the_critical_bury_lag_follows_the_host_and_the_setting() {
    use super::critical_bury_lag_for as lag;
    assert_eq!(lag(None, true), Some(4));
    assert_eq!(lag(None, false), None);
    assert_eq!(lag(Some("0"), false), Some(0));
    assert_eq!(lag(Some(" 2 "), true), Some(2));
    assert_eq!(lag(Some("off"), true), None);
}

/// What a landed list held (`HostList::take_held`, retired whole while
/// the list is used again: `VICTORY_LISTS_BACK_EARLY`) is not dropped
/// before `bury_lag` more submissions have finished, and is dropped
/// then, here or on the bury thread (`VICTORY_BURY_ASIDE`).
#[test]
fn what_a_landed_list_held_waits_the_bury_lag() {
    let lag = super::bury_lag();
    if lag == 0 {
        return;
    }
    // As `retire` queues it, at a submission number past the start
    // (where `bury`'s lag saturates and any number buries it).
    let (started, _) = super::submissions();
    let at = started + crate::queue::queued() + 1_000;
    let gone = Arc::new(AtomicBool::new(false));
    super::retired().push_back((at, super::Retired::Any(Box::new((Flag(gone.clone()), vec![0u8; 16])))));
    super::bury(at + lag - 1);
    std::thread::sleep(std::time::Duration::from_millis(50));
    assert!(!gone.load(Ordering::Acquire), "dropped before the lag");
    super::bury(at + lag);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !gone.load(Ordering::Acquire) && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(gone.load(Ordering::Acquire), "not dropped after the lag");
}

/// The bury thread takes more only while fewer than the bound wait.
#[test]
fn the_bury_thread_takes_at_most_its_bound() {
    assert!(super::bury_room(0, 100_000));
    assert!(super::bury_room(99_999, 100_000));
    assert!(!super::bury_room(100_000, 100_000));
    assert!(!super::bury_room(1, 0));
}
