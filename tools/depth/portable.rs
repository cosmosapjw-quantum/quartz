// Standalone regression. rustc --edition 2021 --test tools/depth/portable.rs -o /tmp/test
#[path = "../../src/depth_allocation.rs"]
mod allocation;
use allocation::*;

#[test]
fn handles_need_no_order_hash_coordinates_or_copy() {
    struct Path {
        stops: Vec<u32>,
    }
    let path = |xs: &[u32]| Path { stops: xs.to_vec() };
    let (result, changed) = retain(
        vec![
            (path(&[]), 0., 1.),
            (path(&[7, 3]), 5., 3.),
            (path(&[1, 4, 12, 10]), -1., 2.),
        ],
        Mode::Restore,
        2,
    );
    assert!(changed);
    let visited: Vec<_> = result
        .into_iter()
        .map(|(a, _)| {
            assert!(!a.stops.is_empty(), "rejected pass reached a continuation");
            a.stops
        })
        .collect();
    assert_eq!(visited, vec![vec![7, 3], vec![1, 4, 12, 10]]);
}
#[test]
fn renamed_actions_with_transported_priority() {
    for i in 0..6 {
        for j in 0..6 {
            for k in 0..6 {
                let mut keys = vec![i, j, k];
                keys.sort();
                keys.dedup();
                if keys.len() != 3 {
                    continue;
                }
                for mode in [Mode::Wide, Mode::Cut, Mode::Restore, Mode::Root] {
                    for scores in 0..729 {
                        let input = |arr: [usize; 3]| {
                            arr.into_iter()
                                .enumerate()
                                .map(|(r, key)| {
                                    let d = (scores / 3usize.pow(2 * r as u32)) % 3;
                                    let corr = (scores / 3usize.pow(2 * r as u32 + 1)) % 3;
                                    (key, d as f32, corr as f32)
                                })
                                .collect()
                        };
                        let handles = [i, j, k];
                        let (u, flag) = retain(input([0, 1, 2]), mode, 2);
                        let (v, g) = retain(input(handles), mode, 2);
                        assert_eq!(flag, g);
                        assert_eq!(
                            u.into_iter()
                                .map(|(a, p)| (handles[a], p))
                                .collect::<Vec<_>>(),
                            v
                        );
                    }
                }
            }
        }
    }
    for plan in [Plan::Native, Plan::ValueTie, Plan::Layers] {
        assert_eq!(frontier_mode(Mode::Root, plan, 1), Mode::Wide);
    }
}
