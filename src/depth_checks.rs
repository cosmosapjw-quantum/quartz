use super::*;
#[test]
fn opaque_actions_and_ties() {
    let x = vec![("pass", 2., 3.), ("jump", 2., 4.), ("another", -1., 7.)];
    let (a, c) = retain(x.clone(), Mode::Restore, 2);
    assert!(c && a[0].0 == "pass" && a[1].0 == "another");
    assert!((a[0].1 + a[1].1 - 1.).abs() < 1.0e-6);
    assert_eq!(
        retain(x.clone(), Mode::Restore, 3),
        retain(x.clone(), Mode::Wide, 1)
    );
    assert_eq!(retain(x.clone(), Mode::Cut, 2).0[1].0, "jump");
    assert_eq!(retain(x, Mode::Restore, 1).0, vec![("another", 1.)]);
    assert_eq!(
        retain(vec![(42, 0., 0.)], Mode::Restore, 4),
        (vec![(42, 1.)], false)
    );
}
#[test]
#[should_panic]
fn nan_rejected() {
    let _ = retain(vec![(12, f32::NAN, 0.)], Mode::Wide, 4);
}
#[test]
#[should_panic]
fn one_shot() {
    let b = Othello8::initial();
    let f = First {
        done: AtomicBool::new(false),
        prior: EvalResult {
            policy: vec![],
            value: 0.,
        },
    };
    let _ = f.evaluate(&b);
    let _ = f.evaluate(&b);
}
struct Ordered;
impl<G: GameState> Prior<G> for Ordered {
    fn scores(&self, _: &G, legal: &[G::Move], correct: bool) -> Vec<(G::Move, f32, f32)> {
        legal
            .iter()
            .enumerate()
            .map(|(i, &m)| (m, 0., if correct { i as f32 } else { 0. }))
            .collect()
    }
}
#[test]
fn actual_native_tree() {
    let b = Gomoku15::initial();
    let f = choose(&b, &Ordered, Mode::Wide, 4, 1, 64, Plan::Native);
    let s = choose(&b, &Ordered, Mode::Restore, 4, 1, 64, Plan::Native);
    assert_eq!((f.kept, s.kept, s.sims), (225, 4, 64));
    assert!(s.changed && !f.changed && s.active <= 4 && f.active > 4);
    assert!(s.plies > 64 && s.maxpath >= 2 && !s.late);
}
#[test]
fn feature_perspective() {
    let m = Square::new(15);
    let b = Gomoku15::initial();
    let b = b.apply_move(b.idx_to_move(0).unwrap());
    let b = b.apply_move(b.idx_to_move(1).unwrap());
    let x = m.cells(&b);
    assert_eq!(&x[..3], &[1, 2, 0]);
    assert_eq!(x[225], 3);
    assert_eq!(m.encode(&x, 2)[1] & 255, 3 + 3 * 4 + 16 + 2 * 64);
}

#[test]
fn fresh_decisions_only_within_horizon() {
    let b = Gomoku15::initial();
    let r = choose(&b, &Ordered, Mode::Restore, 4, 1, 96, Plan::Layers);
    let c = choose(&b, &Ordered, Mode::Cut, 4, 1, 96, Plan::Layers);
    let a = choose(&b, &Ordered, Mode::Root, 4, 1, 96, Plan::Layers);
    assert!(r.deep > 0 && r.skipped_below > 0 && r.swaps_below > 0);
    assert!(c.deep > 0 && c.skipped_below > 0 && c.swaps_below == 0);
    assert!(a.deep == 0 && a.skipped_below == 0 && a.swaps_below == 0);
    assert_eq!(frontier_mode(Mode::Restore, Plan::Layers, 3), Mode::Wide);
}
