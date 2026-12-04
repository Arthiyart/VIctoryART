use super::*;

#[test]
fn budget_notes_go_out_every_frame_unless_lean() {
    assert!((0..100).all(|f| notes_now(false, f)));
    let sampled: Vec<u64> = (0..100).filter(|&f| notes_now(true, f)).collect();
    assert_eq!(sampled, vec![0, 32, 64, 96]);
}
