//! Native Rust Bitboard Othello / Reversi (6x6 and 8x8) — 7th Game Family for Quartz Origin166.
//!
//! Exact rules verified against OpenSpiel `pyspiel.load_game("othello")`:
//! - Action indices `0..N*N` are board cells `row * N + col`; action `N*N` is mandatory PASS.
//! - Initial setup for even `N`: White (-1) at `(mid-1, mid-1)` and `(mid, mid)`;
//!   Black (+1, first to move) at `(mid-1, mid)` and `(mid, mid-1)`.
//! - `is_terminal()` iff NEITHER player has any legal disc-flipping placement.
//! - If `!is_terminal()` and current player has no disc-flipping placement, legal_moves == `[N*N]` (PASS).
//! - Terminal negamax outcome: sign(my_discs - opp_discs) in {-1.0, 0.0, +1.0}.

use crate::game::{tt_combine, GameState};

const DIRS: [(i32, i32); 8] = [
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OthelloUndo {
    black: u64,
    white: u64,
    side: i8,
    ply: u8,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Othello<const N: usize> {
    pub black: u64,
    pub white: u64,
    pub side: i8, // +1 = Black, -1 = White
    pub ply: u8,
}

pub type Othello6 = Othello<6>;
pub type Othello8 = Othello<8>;

impl<const N: usize> Othello<N> {
    pub fn new() -> Self {
        assert!(N == 6 || N == 8, "Othello supports N=6 or N=8");
        let mid = N / 2;
        let bit = |r: usize, c: usize| 1u64 << (r * N + c);
        let white = bit(mid - 1, mid - 1) | bit(mid, mid);
        let black = bit(mid - 1, mid) | bit(mid, mid - 1);
        Self { black, white, side: 1, ply: 0 }
    }

    #[inline]
    pub fn pass_action() -> usize {
        N * N
    }

    #[inline]
    fn discs_for(&self, side: i8) -> (u64, u64) {
        if side == 1 { (self.black, self.white) } else { (self.white, self.black) }
    }

    #[inline]
    pub fn flips_for(&self, side: i8, idx: usize) -> u64 {
        if idx >= N * N {
            return 0;
        }
        let occ = self.black | self.white;
        if (occ & (1u64 << idx)) != 0 {
            return 0;
        }
        let (me, opp) = self.discs_for(side);
        let r0 = (idx / N) as i32;
        let c0 = (idx % N) as i32;
        let n_i = N as i32;
        let mut total = 0u64;
        for &(dr, dc) in &DIRS {
            let mut r = r0 + dr;
            let mut c = c0 + dc;
            let mut line = 0u64;
            while r >= 0 && r < n_i && c >= 0 && c < n_i {
                let b = 1u64 << ((r as usize) * N + (c as usize));
                if (opp & b) != 0 {
                    line |= b;
                } else if (me & b) != 0 {
                    total |= line;
                    break;
                } else {
                    break;
                }
                r += dr;
                c += dc;
            }
        }
        total
    }

    pub fn placement_mask(&self, side: i8) -> u64 {
        let occ = self.black | self.white;
        let mut mask = 0u64;
        let max_sq = N * N;
        for idx in 0..max_sq {
            if (occ & (1u64 << idx)) == 0 && self.flips_for(side, idx) != 0 {
                mask |= 1u64 << idx;
            }
        }
        mask
    }

    pub fn disc_diff_current(&self) -> i32 {
        let (me, opp) = self.discs_for(self.side);
        me.count_ones() as i32 - opp.count_ones() as i32
    }

    pub fn empty_count(&self) -> u32 {
        (N * N) as u32 - (self.black | self.white).count_ones()
    }
}

impl<const N: usize> Default for Othello<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> GameState for Othello<N> {
    type Move = usize;
    type Undo = OthelloUndo;

    fn initial() -> Self {
        Self::new()
    }

    fn current_player(&self) -> i8 {
        self.side
    }

    fn legal_moves(&self) -> Vec<usize> {
        let my_mask = self.placement_mask(self.side);
        if my_mask != 0 {
            let mut out = Vec::with_capacity(my_mask.count_ones() as usize);
            let mut m = my_mask;
            while m != 0 {
                let idx = m.trailing_zeros() as usize;
                out.push(idx);
                m &= m - 1;
            }
            return out;
        }
        if self.placement_mask(-self.side) != 0 {
            return vec![N * N];
        }
        Vec::new()
    }

    fn legal_move_count(&self) -> usize {
        let my_mask = self.placement_mask(self.side);
        if my_mask != 0 {
            my_mask.count_ones() as usize
        } else if self.placement_mask(-self.side) != 0 {
            1
        } else {
            0
        }
    }

    fn apply_move(&self, mv: usize) -> Self {
        let mut next = self.clone();
        next.apply_move_in_place_no_undo(mv);
        next
    }

    fn apply_move_in_place(&mut self, mv: usize) -> Self::Undo {
        let undo = OthelloUndo {
            black: self.black,
            white: self.white,
            side: self.side,
            ply: self.ply,
        };
        if mv == N * N {
            debug_assert_eq!(self.placement_mask(self.side), 0, "illegal othello pass");
            debug_assert_ne!(self.placement_mask(-self.side), 0, "terminal othello pass");
            self.side = -self.side;
            self.ply = self.ply.saturating_add(1);
            return undo;
        }
        let flips = self.flips_for(self.side, mv);
        assert!(flips != 0, "illegal othello move {mv} on N={N}");
        let placed = 1u64 << mv;
        if self.side == 1 {
            self.black |= placed | flips;
            self.white &= !flips;
        } else {
            self.white |= placed | flips;
            self.black &= !flips;
        }
        self.side = -self.side;
        self.ply = self.ply.saturating_add(1);
        undo
    }

    fn undo_move(&mut self, undo: Self::Undo) {
        self.black = undo.black;
        self.white = undo.white;
        self.side = undo.side;
        self.ply = undo.ply;
    }

    fn uses_reusable_select_scratch() -> bool {
        true
    }

    fn is_terminal(&self) -> bool {
        self.placement_mask(self.side) == 0 && self.placement_mask(-self.side) == 0
    }

    fn outcome(&self) -> f32 {
        let d = self.disc_diff_current();
        if d > 0 { 1.0 } else if d < 0 { -1.0 } else { 0.0 }
    }

    fn hash(&self) -> u64 {
        let h1 = tt_combine(0x4f54_4845_4c4c_4f00u64 ^ (N as u64), self.black);
        let h2 = tt_combine(h1, self.white);
        tt_combine(h2, if self.side == 1 { 1 } else { 2 })
    }

    fn tt_hash(&self) -> u64 {
        self.hash()
    }

    fn num_actions(&self) -> usize {
        N * N + 1
    }

    fn move_to_idx(&self, mv: usize) -> usize {
        mv
    }

    fn idx_to_move(&self, idx: usize) -> Option<usize> {
        if idx == N * N {
            if self.placement_mask(self.side) == 0 && self.placement_mask(-self.side) != 0 {
                Some(idx)
            } else {
                None
            }
        } else if idx < N * N && self.flips_for(self.side, idx) != 0 {
            Some(idx)
        } else {
            None
        }
    }

    fn encode_planes_into(&self, out: &mut Vec<f32>) {
        let n2 = N * N;
        out.clear();
        out.resize(4 * n2, 0.0);
        let (me, opp) = self.discs_for(self.side);
        let leg = self.placement_mask(self.side);
        let parity = if self.side == 1 { 1.0f32 } else { -1.0f32 };
        for i in 0..n2 {
            let b = 1u64 << i;
            if (me & b) != 0 { out[i] = 1.0; }
            if (opp & b) != 0 { out[n2 + i] = 1.0; }
            if (leg & b) != 0 { out[2 * n2 + i] = 1.0; }
            out[3 * n2 + i] = parity;
        }
    }
}

/// Exact alpha-beta WDL solver for Othello6 (and late-game Othello8) for exact simple-regret evaluation.
pub fn solve_othello_exact<const N: usize>(state: &Othello<N>, max_nodes: &mut u64) -> Option<i8> {
    fn alphabeta<const N: usize>(
        s: &Othello<N>,
        mut alpha: i8,
        beta: i8,
        nodes: &mut u64,
        limit: u64,
    ) -> Option<i8> {
        *nodes += 1;
        if *nodes > limit {
            return None;
        }
        let my_mask = s.placement_mask(s.side);
        if my_mask == 0 {
            if s.placement_mask(-s.side) == 0 {
                let d = s.disc_diff_current();
                return Some(if d > 0 { 1 } else if d < 0 { -1 } else { 0 });
            }
            let next = s.apply_move(N * N);
            return alphabeta(&next, -beta, -alpha, nodes, limit).map(|v| -v);
        }
        let mut best = -2i8;
        let mut m = my_mask;
        while m != 0 {
            let mv = m.trailing_zeros() as usize;
            m &= m - 1;
            let next = s.apply_move(mv);
            let val = -alphabeta(&next, -beta, -alpha, nodes, limit)?;
            if val > best {
                best = val;
            }
            if val > alpha {
                alpha = val;
                if alpha >= beta {
                    break;
                }
            }
        }
        Some(best)
    }
    let limit = *max_nodes;
    *max_nodes = 0;
    alphabeta(state, -1, 1, max_nodes, limit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn othello8_initial_matches_openspiel() {
        let s = Othello8::initial();
        assert_eq!(s.current_player(), 1);
        assert_eq!(s.num_actions(), 65);
        assert_eq!(s.legal_moves(), vec![19, 26, 37, 44]);
        let s1 = s.apply_move(19);
        assert_eq!(s1.current_player(), -1);
        assert_eq!(s1.legal_moves(), vec![18, 20, 34]);
        assert!(!s1.is_terminal());
    }

    #[test]
    fn othello_apply_undo_exact() {
        let mut s = Othello8::initial();
        let orig = s.clone();
        let u = s.apply_move_in_place(19);
        assert_ne!(s, orig);
        s.undo_move(u);
        assert_eq!(s, orig);
    }

    #[test]
    fn othello6_exact_endgame_solver() {
        let mut s = Othello6::initial();
        let mut rng = 166u64;
        while !s.is_terminal() && s.empty_count() > 10 {
            let leg = s.legal_moves();
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let mv = leg[(rng >> 33) as usize % leg.len()];
            s = s.apply_move(mv);
        }
        let mut budget = 200_000u64;
        let val = solve_othello_exact(&s, &mut budget);
        assert!(val.is_some());
        let v = val.unwrap();
        assert!((-1..=1).contains(&v));
    }
}
