//! Native Rust Bitboard Othello / Reversi (6x6 and 8x8) — 7th Game Family for Quartz Origin166.
//!
//! Exact rules verified against OpenSpiel `pyspiel.load_game("othello")`:
//! - Action indices `0..N*N` are board cells `row * N + col`; action `N*N` is mandatory PASS.
//! - Initial setup for even `N`: White (-1) at `(mid-1, mid-1)` and `(mid, mid)`;
//!   Black (+1, first to move) at `(mid-1, mid)` and `(mid, mid-1)`.
//! - `is_terminal()` iff NEITHER player has any legal disc-flipping placement.
//! - If `!is_terminal()` and current player has no disc-flipping placement, legal_moves == `[N*N]` (PASS).
//! - Terminal negamax outcome: sign(my_discs - opp_discs) in {-1.0, 0.0, +1.0}.

use crate::game::{tt_combine, EvalResult, GameState};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OthelloUndo {
    black: u64,
    white: u64,
    side: i8,
    ply: u8,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Othello<const N: usize> {
    black: u64,
    white: u64,
    side: i8, // +1 = Black, -1 = White
    ply: u8,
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

    pub fn ply(&self) -> u8 { self.ply }

    /// D4 orbit: rotations, followed by the rotations of a file reflection.
    pub fn transform_action(action: usize, symmetry: usize) -> usize {
        assert!(symmetry < 8 && action <= N * N);
        if action == N * N { return action; }
        let (mut r, mut c) = (action / N, action % N);
        if symmetry >= 4 { c = N - 1 - c; }
        for _ in 0..symmetry % 4 { (r, c) = (c, N - 1 - r); }
        r * N + c
    }

    pub fn transformed(&self, symmetry: usize) -> Self {
        let transform = |mut bits: u64| {
            let mut result = 0;
            while bits != 0 {
                result |= 1 << Self::transform_action(bits.trailing_zeros() as usize, symmetry);
                bits &= bits - 1;
            }
            result
        };
        Self { black: transform(self.black), white: transform(self.white), ..*self }
    }

    #[inline]
    fn discs_for(&self, side: i8) -> (u64, u64) {
        if side == 1 { (self.black, self.white) } else { (self.white, self.black) }
    }

    const BOARD: u64 = u64::MAX >> (64 - N * N);
    const FILE_A: u64 = Self::BOARD / ((1 << N) - 1);
    const INNER_FILES: u64 = Self::BOARD & !(Self::FILE_A | (Self::FILE_A << (N - 1)));

    // Every intervening opponent disc on a nonvertical ray is on an inner
    // file. Masking both edge files therefore prevents every row wrap.
    #[inline(always)]
    fn rays<const FLIPS: bool>(source: u64, opponents: u64, targets: u64) -> u64 {
        let mut result = 0;
        for stride in [1, N - 1, N, N + 1] {
            let opp = if stride == N { opponents } else { opponents & Self::INNER_FILES };
            let mut up = (source << stride) & opp;
            let mut down = (source >> stride) & opp;
            for _ in 1..N - 2 {
                up |= (up << stride) & opp;
                down |= (down >> stride) & opp;
            }
            let up_end = (up << stride) & targets;
            let down_end = (down >> stride) & targets;
            if FLIPS {
                if up_end != 0 { result |= up; }
                if down_end != 0 { result |= down; }
            } else {
                result |= up_end | down_end;
            }
        }
        result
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
        Self::rays::<true>(1 << idx, opp, me)
    }

    pub fn placement_mask(&self, side: i8) -> u64 {
        let (me, opp) = self.discs_for(side);
        Self::rays::<false>(me, opp, Self::BOARD & !(me | opp))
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

    fn model_ply169(&self) -> Option<u16> {
        Some(self.ply as u16)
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

    fn random_legal_move(&self, rand_idx: usize) -> Option<usize> {
        let mut mask = self.placement_mask(self.side);
        if mask == 0 {
            return (self.placement_mask(-self.side) != 0).then_some(Self::pass_action());
        }
        for _ in 0..rand_idx % mask.count_ones() as usize {
            mask &= mask - 1;
        }
        Some(mask.trailing_zeros() as usize)
    }

    fn board_state_record(&self) -> Vec<i64> {
        (0..N * N).map(|i| (((self.black >> i) & 1) + 2 * ((self.white >> i) & 1)) as i64).collect()
    }

    fn uniform_eval(&self, value: f32) -> EvalResult<usize> {
        let mut mask = self.placement_mask(self.side);
        if mask == 0 {
            return if self.placement_mask(-self.side) != 0 {
                EvalResult::uniform(&[Self::pass_action()], value)
            } else {
                EvalResult::uniform(&[], value)
            };
        }
        let count = mask.count_ones();
        let prior = 1.0 / count as f32;
        let mut policy = Vec::with_capacity(count as usize);
        while mask != 0 {
            policy.push((mask.trailing_zeros() as usize, prior));
            mask &= mask - 1;
        }
        EvalResult { policy, value }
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
            assert_eq!(self.placement_mask(self.side), 0, "illegal othello pass");
            assert_ne!(self.placement_mask(-self.side), 0, "terminal othello pass");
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
    #[should_panic(expected = "illegal othello pass")]
    fn othello_illegal_pass_in_release() {
        Othello6::new().apply_move(36);
    }

    #[test]
    #[should_panic(expected = "terminal othello pass")]
    fn othello_no_terminal_pass() {
        Othello8 { black: u64::MAX, white: 0, side: 1, ply: 60 }.apply_move(64);
    }

    #[test]
    fn othello_forced_pass() {
        let s = Othello6 { black: 1, white: 2, side: -1, ply: 22 };
        assert_eq!(s.legal_moves(), [36]);
        assert_eq!(s.random_legal_move(99), Some(36));
        assert_eq!(s.apply_move(36).legal_moves(), [2]);
    }

    #[test]
    fn othello_terminal_has_no_policy() {
        let s = Othello6 { black: Othello6::BOARD, white: 0, side: -1, ply: 32 };
        assert!(s.is_terminal());
        assert!(s.uniform_eval(-1.0).policy.is_empty());
        assert_eq!(s.random_legal_move(0), None);
        assert_eq!(s.outcome(), -1.0);
    }

    #[test]
    fn othello_absolute_cells() {
        let s = Othello8::new().apply_move(19);
        let cells = s.board_state_record();
        assert_eq!(cells.len(), 64);
        assert_eq!(cells[19], 1);
        assert_eq!(cells[27], 1);
        assert_eq!(cells[36], 2);
        assert_eq!(cells.iter().filter(|&&v| v != 0).count(), 5);
    }

    #[test]
    fn othello_random_move_matches_vector_order() {
        let s = Othello6::new().apply_move(8);
        let legal = s.legal_moves();
        for i in 0..3 * legal.len() {
            assert_eq!(s.random_legal_move(i), Some(legal[i % legal.len()]));
        }
    }

    #[test]
    fn othello_uniform_policy_matches_default() {
        let s = Othello8::new();
        let ev = s.uniform_eval(-0.25);
        assert_eq!(ev.value, -0.25);
        assert_eq!(ev.policy, EvalResult::uniform(&s.legal_moves(), ev.value).policy);
    }

    #[test]
    fn othello_no_file_wrap() {
        let s = Othello6 { black: 1 << 5, white: 1 << 6, side: 1, ply: 0 };
        assert_eq!(s.placement_mask(1), 0);
        assert_eq!(s.flips_for(1, 7), 0);
    }

    #[test]
    fn othello_multidirectional_flip() {
        let bit = |r: usize, c: usize| 1u64 << (r * 8 + c);
        let opp = bit(2, 2) | bit(3, 4) | bit(4, 3);
        let s = Othello8 { black: bit(1, 1) | bit(3, 5) | bit(5, 3), white: opp, side: 1, ply: 11 };
        assert_eq!(s.flips_for(1, 27), opp);
        assert_eq!(s.apply_move(27).white, 0);
    }

    #[test]
    fn othello_hash_distinguishes_side_and_openings() {
        let s = Othello8::new();
        let mut hashes = std::collections::HashSet::new();
        assert!(hashes.insert(s.tt_hash()));
        assert!(hashes.insert(Othello8 { side: -1, ..s }.tt_hash()));
        for mv in s.legal_moves() { assert!(hashes.insert(s.apply_move(mv).tt_hash())); }
    }

    fn check_symmetry<const N: usize>() {
        let mut s = Othello::<N>::new();
        while !s.is_terminal() {
            for t in 0..8 {
                let mapped = s.transformed(t);
                let mut legal = vec![];
                for mv in s.legal_moves() {
                    let action = Othello::<N>::transform_action(mv, t);
                    assert_eq!(s.apply_move(mv).transformed(t), mapped.apply_move(action));
                    legal.push(action);
                }
                legal.sort_unstable();
                assert_eq!(mapped.legal_moves(), legal);
            }
            s = s.apply_move(s.random_legal_move(s.ply as usize).unwrap());
        }
        for t in 0..8 { assert_eq!(s.outcome(), s.transformed(t).outcome()); }
    }

    #[test]
    fn othello6_d4_equivariance() { check_symmetry::<6>(); }
    #[test]
    fn othello8_d4_equivariance() { check_symmetry::<8>(); }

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
