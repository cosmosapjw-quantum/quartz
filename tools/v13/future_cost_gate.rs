// No learned evaluator, no minimax table. Terminal-only, three-ply interval proofs.
#![allow(dead_code)]
mod game;
mod gomoku;
mod gravity;
mod hex;
mod othello;
use game::GameState;
use std::io::{BufRead, Write};
use std::time::Instant;

fn bound<S: GameState<Move = usize>>(s: &S, depth: u8, nodes: &mut usize) -> (i8, i8) {
    *nodes += 1;
    if s.is_terminal() {
        let v = s.outcome();
        assert!(v == 0.0 || v == 1.0 || v == -1.0);
        return (v as i8, v as i8);
    }
    if depth == 0 {
        return (-1, 1);
    }
    let mut lo = -2;
    let mut hi = -2;
    for a in s.legal_moves() {
        let t = s.apply_move(a);
        assert_eq!(t.current_player(), -s.current_player());
        let (l, h) = bound(&t, depth - 1, nodes);
        lo = lo.max(-h);
        hi = hi.max(-l);
    }
    assert!(lo >= -1 && lo <= hi && hi <= 1);
    (lo, hi)
}

fn run<S: GameState<Move = usize>>(mut s: S, h: &[usize]) {
    let start = Instant::now();
    for &a in h {
        assert!(!s.is_terminal() && s.legal_moves().contains(&a));
        s = s.apply_move(a);
    }
    assert!(!s.is_terminal());
    let mut nodes = 1;
    let mut values = Vec::new();
    for a in s.legal_moves() {
        let q = s.apply_move(a);
        assert_eq!(q.current_player(), -s.current_player());
        let (l, r) = bound(&q, 2, &mut nodes);
        values.push([a as i32, -i32::from(r), -i32::from(l)]);
    }
    println!(
        "[{},{},{},{:?}]",
        s.current_player(),
        nodes,
        start.elapsed().as_nanos(),
        values
    );
}
fn main() {
    for line in std::io::stdin().lock().lines() {
        let line = line.unwrap();
        let mut x = line.split_whitespace();
        let lane = x.next().unwrap();
        let moves = x.map(|a| a.parse::<usize>().unwrap()).collect::<Vec<_>>();
        match lane {
            "othello6" => run(othello::Othello6::new(), &moves),
            "othello8" => run(othello::Othello8::new(), &moves),
            "gravity_connect4" => run(gravity::Gravity::initial(), &moves),
            "hex5" => run(hex::Hex::initial(), &moves),
            "gomoku7" => run(gomoku::Gomoku::new_with_win(7, 4), &moves),
            _ => panic!("unsupported game"),
        }
        std::io::stdout().flush().unwrap();
    }
}
