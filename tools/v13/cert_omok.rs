// Standalone audit only. Build against the unmodified rules prefix via dev_cert_native.py.
#![allow(dead_code)]
mod game;
mod gomoku15;
use game::GameState;
use gomoku15::{Gomoku15 as State, GomokuVariant as Rules};
use std::io::{self, BufRead};
use std::time::Instant;

fn linear(s: &State) -> Vec<u16> {
    // Only for Omok and Freestyle. Legal immediate wins survive any other
    // non-winning placement except a stone occupying the winning square.
    let actions = s.legal_moves();
    if actions.len() <= 1 {
        // A last available legal move need not fill the board in Omok.
        return exhaustive(s).0;
    }
    let mut threats = Vec::new();
    let mut nonterminal = 0;
    for &a in &actions {
        if s.is_winning_move(a) { continue; }
        let child = s.apply_move(a);
        if child.is_terminal() { return exhaustive(s).0; }
        nonterminal += 1;
        for b in child.legal_moves() {
            if child.is_winning_move(b) && !threats.contains(&b) {
                threats.push(b);
                if threats.len() == 2 { break; }
            }
        }
        if nonterminal == 2 || threats.len() == 2 { break; }
    }
    if nonterminal <= 1 && threats.len() < 2 { return exhaustive(s).0; }
    actions.into_iter().filter(|&a| s.is_winning_move(a) ||
        threats.iter().all(|&threat| a == threat)).collect()
}

fn exhaustive(s: &State) -> (Vec<u16>,usize,usize) {
    let mut safe = Vec::new();
    let (mut count, mut losing_pairs) = (0,0);
    for a in s.legal_moves() {
        let child = s.apply_move(a);
        let mut loss = child.is_terminal() &&
            child.outcome() * f32::from(child.current_player() * s.current_player()) < 0.;
        for b in child.legal_moves() {
            count += 1;
            let leaf = child.apply_move(b);
            let mate = leaf.is_terminal() &&
                leaf.outcome() * f32::from(leaf.current_player() * s.current_player()) < 0.;
            if mate { losing_pairs += 1; }
            loss |= mate;
        }
        if !loss { safe.push(a); }
    }
    (safe,count,losing_pairs)
}

fn main() {
    for raw in io::stdin().lock().lines() {
        let line = raw.unwrap();
        let mut fields = line.split_whitespace();
        let rule = match fields.next().unwrap() {
            "O" => Rules::Omok, "F" => Rules::Freestyle, _ => panic!("rule")
        };
        let h: Vec<u16> = fields.map(|x| x.parse().unwrap()).collect();
        let s = State::from_opening_moves(rule,&h).unwrap();
        assert!(!s.is_terminal());
        let (safe,count,losing_pairs) = exhaustive(&s);
        let t = Instant::now();
        let fast = linear(&s);
        let elapsed = t.elapsed().as_nanos();
        assert_eq!(safe,fast);
        println!("{} {} {} {} {:?}", s.legal_moves().len(), count, losing_pairs, elapsed, safe);
    }
}
