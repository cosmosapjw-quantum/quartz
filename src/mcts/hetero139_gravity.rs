//! Research adapter for standard 7x6 gravity Connect4, not free 7x7.
use crate::game::{tt_combine, GameState};
#[derive(Clone)]
pub(super) struct Gravity {
    board: [i8; 42],
    height: [u8; 7],
    side: i8,
    won: i8,
    ply: u8,
}
impl Gravity {
    fn four(&self, x: usize, y: usize, c: i8) -> bool {
        [(1, 0), (0, 1), (1, 1), (1, -1)].iter().any(|&(dx, dy)| {
            let mut n = 1;
            for sign in [-1, 1] {
                for k in 1..4 {
                    let a = x as i32 + sign * k * dx;
                    let b = y as i32 + sign * k * dy;
                    if !(0..7).contains(&a)
                        || !(0..6).contains(&b)
                        || self.board[(b * 7 + a) as usize] != c
                    {
                        break;
                    }
                    n += 1;
                }
            }
            n >= 4
        })
    }
}
impl GameState for Gravity {
    type Move = usize;
    type Undo = Self;
    fn initial() -> Self {
        Self {
            board: [0; 42],
            height: [0; 7],
            side: 1,
            won: 0,
            ply: 0,
        }
    }
    fn current_player(&self) -> i8 {
        self.side
    }

    fn model_ply169(&self) -> Option<u16> {
        Some(self.ply as u16)
    }
    fn legal_moves(&self) -> Vec<usize> {
        if self.is_terminal() {
            vec![]
        } else {
            (0..7).filter(|&i| self.height[i] < 6).collect()
        }
    }
    fn apply_move(&self, m: usize) -> Self {
        assert!(!self.is_terminal() && m < 7 && self.height[m] < 6);
        let mut s = self.clone();
        let y = s.height[m] as usize;
        s.board[y * 7 + m] = s.side;
        s.height[m] += 1;
        s.ply += 1;
        if s.four(m, y, s.side) {
            s.won = s.side;
        }
        s.side = -s.side;
        s
    }
    fn apply_move_in_place(&mut self, m: usize) -> Self {
        let n = self.apply_move(m);
        std::mem::replace(self, n)
    }
    fn undo_move(&mut self, u: Self) {
        *self = u;
    }
    fn is_terminal(&self) -> bool {
        self.won != 0 || self.ply == 42
    }
    fn outcome(&self) -> f32 {
        if self.won == 0 {
            0.
        } else {
            (self.won * self.side) as f32
        }
    }
    fn hash(&self) -> u64 {
        let mut h = 0x138;
        for (i, &c) in self.board.iter().enumerate() {
            if c != 0 {
                h = tt_combine(h, (3 * i) as u64 + (c + 1) as u64)
            }
        }
        tt_combine(h, (self.side + 1) as u64)
    }
    fn encode_planes_into(&self, out: &mut Vec<f32>) {
        out.clear();
        out.extend(self.board.iter().map(|&v| f32::from(v == self.side)));
        out.extend(self.board.iter().map(|&v| f32::from(v == -self.side)));
    }
    fn num_actions(&self) -> usize {
        7
    }
    fn move_to_idx(&self, m: usize) -> usize {
        m
    }
    fn idx_to_move(&self, i: usize) -> Option<usize> {
        self.legal_moves().contains(&i).then_some(i)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hetero139_gravity_rules() {
        let mut s = Gravity::initial();
        for m in [0, 1, 0, 1, 0, 1, 0] {
            s = s.apply_move(m)
        }
        assert!(s.is_terminal());
        assert_eq!(s.outcome(), -1.);
        assert!(s.legal_moves().is_empty());
    }
}
