// Append to the frozen GQ4 source and compile with rustc --edition=2021 -O.
// Each pass consumes a ply but cannot immediately be followed by a pass.
fn main() {
    use std::io::BufRead;
    for line in std::io::stdin().lock().lines() {
        let line = line.unwrap();
        let mut it = line.split_whitespace();
        let mut s = State::initial(it.next().unwrap()).unwrap();
        for token in it {
            let a: usize = token.parse().unwrap();
            assert!(s.actions().contains(&a));
            s = s.child(a);
        }
        let size = match s.g {
            Game::Four => 49,
            Game::Hex => 25,
            Game::Gravity => 42,
            Game::Discs(n) => n * n,
        };
        let vacant = size - (s.me | s.them).count_ones() as usize;
        assert!((1..=8).contains(&vacant));
        let mut nodes = 1;
        let values: Vec<_> = s
            .actions()
            .into_iter()
            .map(|a| {
                let (lo, hi) = s.child(a).bound((2 * vacant - 1) as u8, &mut nodes);
                assert_eq!(lo, hi);
                [a as i32, -i32::from(hi), -i32::from(lo)]
            })
            .collect();
        assert!(!values.is_empty());
        println!("[{nodes},{values:?}]");
    }
}
