use quartz_gq4::solve;
#[test]
fn fork_and_block() {
    let (_, _, v) = solve("gomoku7", &[22, 0, 23, 7]).unwrap();
    assert!(v.contains(&[24, 1, 1]));
    let (_, _, v) = solve("gomoku7", &[22, 0, 23, 7, 40, 14]).unwrap();
    assert!(v.contains(&[24, -1, -1]));
    assert!(v.contains(&[21, -1, 1]));
}
#[test]
fn bad_history() {
    for (game, h) in [
        ("other", vec![]),
        ("gomoku7", vec![49]),
        ("gomoku7", vec![0, 0]),
        ("gomoku7", vec![0, 7, 1, 8, 2, 9, 3]),
        ("gravity_connect4", vec![7]),
        ("othello8", vec![64]),
        ("hex5", vec![25]),
    ] {
        assert!(solve(game, &h).is_err());
    }
}
#[test]
fn initial() {
    for (name, n) in [
        ("gomoku7", 49),
        ("hex5", 25),
        ("othello6", 4),
        ("othello8", 4),
        ("gravity_connect4", 7),
    ] {
        let (p, _, v) = solve(name, &[]).unwrap();
        assert_eq!(p, 1);
        assert_eq!(v.len(), n);
        assert!(v.iter().all(|b| b[1..] == [-1, 1]));
    }
}
