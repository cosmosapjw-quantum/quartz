// Standalone semantic audit of the adapter compiled from the candidate rules.
#![allow(dead_code)]
mod game;
mod gomoku15;
use game::GameState;
use gomoku15::{Gomoku15 as State, GomokuVariant as Rule};
use std::io::{self, BufRead};
use std::time::Instant;

fn main() {
    for rule in [Rule::Standard, Rule::Caro, Rule::Renju] {
        assert_eq!(State::new(rule).persistent_reply_wins(), None);
    }
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let mut fields = line.split_whitespace();
        let rule = match fields.next().unwrap() {
            "O" => Rule::Omok,
            "F" => Rule::Freestyle,
            _ => panic!("unsupported"),
        };
        let h: Vec<u16> = fields.map(|x| x.parse().unwrap()).collect();
        let s = State::from_opening_moves(rule, &h).unwrap();
        let moves = s.legal_moves();
        assert!(moves.len() >= 2);
        let begin = Instant::now();
        let threats = s.persistent_reply_wins().unwrap();
        let ns = begin.elapsed().as_nanos();
        let mut safe = vec![];
        let mut pairs = 0;
        let mut nonterminal = 0;
        let mut two_probes: Vec<u16> = vec![];
        for a in moves {
            let child = s.apply_move(a);
            let mut replies = vec![];
            for b in child.legal_moves() {
                let leaf = child.apply_move(b);
                pairs += 1;
                if leaf.is_terminal()
                    && leaf.outcome() * f32::from(leaf.current_player() * s.current_player()) < 0.
                {
                    replies.push(b);
                }
            }
            if !child.is_terminal() {
                assert_eq!(
                    replies,
                    threats
                        .iter()
                        .copied()
                        .filter(|&x| x != a)
                        .collect::<Vec<_>>()
                );
                if nonterminal < 2 {
                    two_probes.extend(&replies);
                }
                nonterminal += 1;
            } else {
                assert!(s.is_winning_move(a));
            }
            if replies.is_empty() {
                safe.push(a);
            }
            assert_eq!(
                replies.is_empty(),
                s.is_winning_move(a) || threats.iter().all(|&x| x == a)
            );
        }
        two_probes.sort_unstable();
        two_probes.dedup();
        assert!(nonterminal >= 2);
        assert_eq!(two_probes, threats);
        println!("{} {} {:?}", pairs, ns, safe);
    }
}
