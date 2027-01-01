// Development oracle. Reuses the five lane rules, never the MCTS evaluator.
#![allow(dead_code)]
mod game;
mod gomoku;
mod gravity;
mod hex;
mod othello;
use game::GameState;
use rand::{seq::SliceRandom, SeedableRng};
use std::collections::HashSet;

fn relative<S: GameState<Move = usize>>(s: &S, nodes: &mut u64) -> i8 {
    *nodes += 1;
    if s.is_terminal() {
        return s.outcome() as i8;
    }
    let mut v = -2;
    for a in s.legal_moves() {
        let t = s.apply_move(a);
        assert_eq!(t.current_player(), -s.current_player());
        v = v.max(-relative(&t, nodes));
        if v == 1 {
            break;
        }
    }
    assert!(v >= -1);
    v
}
fn absolute<S: GameState<Move = usize>>(s: &S) -> i8 {
    if s.is_terminal() {
        return s.current_player() * s.outcome() as i8;
    }
    let z = s
        .legal_moves()
        .into_iter()
        .rev()
        .map(|a| absolute(&s.apply_move(a)));
    if s.current_player() > 0 {
        z.max().unwrap()
    } else {
        z.min().unwrap()
    }
}
fn panel<S: GameState<Move = usize>>(init: S, lane: &str, empty: usize, pass: usize, seed: u64) {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut seen = HashSet::new();
    let mut count = 0;
    let mut tries = 0;
    'sample: for _ in 0..30000 {
        tries += 1;
        let mut h = vec![];
        let mut s = init.clone();
        let mut left = empty;
        while left > 8 {
            let mut legal = s.legal_moves();
            legal.shuffle(&mut rng);
            let Some((a, t)) = legal
                .into_iter()
                .map(|a| (a, s.apply_move(a)))
                .find(|(_, t)| !t.is_terminal())
            else {
                continue 'sample;
            };
            s = t;
            h.push(a);
            left -= usize::from(a != pass);
        }
        let legal = s.legal_moves();
        if legal.len() < 2
            || legal.iter().any(|&a| s.apply_move(a).is_terminal())
            || !seen.insert(s.hash())
        {
            continue;
        }
        let mut nodes = 0u64;
        let values: Vec<_> = legal
            .iter()
            .map(|&a| {
                let t = s.apply_move(a);
                assert_eq!(t.current_player(), -s.current_player());
                let q = -relative(&t, &mut nodes);
                assert_eq!(q, absolute(&t) * s.current_player());
                q
            })
            .collect();
        println!("{{\"lane\":\"{}\",\"moves\":{:?},\"legal\":{:?},\"values\":{:?},\"nodes\":{},\"player\":{}}}",lane,h,legal,values,nodes,s.current_player());
        count += 1;
        if count == 256 {
            break;
        }
    }
    eprintln!("{lane} {count} {tries}");
}
fn main() {
    panel(othello::Othello6::new(), "othello6", 32, 36, 410010);
    panel(othello::Othello8::new(), "othello8", 60, 64, 410011);
    panel(
        gravity::Gravity::initial(),
        "gravity_connect4",
        42,
        usize::MAX,
        410012,
    );
    panel(hex::Hex::initial(), "hex5", 25, usize::MAX, 410013);
    panel(
        gomoku::Gomoku::new_with_win(7, 4),
        "gomoku7",
        49,
        usize::MAX,
        410014,
    );
}
