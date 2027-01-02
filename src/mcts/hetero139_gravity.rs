//! Research adapter for standard 7x6 gravity Connect4, not free 7x7.
use crate::game::{tt_combine, GameState};
#[derive(Clone)]
pub(crate) struct Gravity {
    board: [i8; 42],
    height: [u8; 7],
    side: i8,
    won: i8,
    ply: u8,
}
impl Gravity {
    pub(crate) fn from_board_checked(board: &[i8], player: i8) -> Result<Self, String> {
        if board.len() != 42 {
            return Err(format!("gravity_connect4 board must have length 42, got {}", board.len()));
        }
        if player != 1 && player != -1 {
            return Err(format!("gravity_connect4 player must be 1 or -1, got {}", player));
        }
        let mut s = Self {
            board: [0; 42],
            height: [0; 7],
            side: player,
            won: 0,
            ply: 0,
        };
        for col in 0..7 {
            let mut seen_empty = false;
            for row in 0..6 {
                let v = board[row * 7 + col];
                if !matches!(v, -1 | 0 | 1) {
                    return Err(format!("gravity_connect4 invalid cell value {} at ({},{})", v, row, col));
                }
                if v == 0 {
                    seen_empty = true;
                } else {
                    if seen_empty {
                        return Err(format!("gravity_connect4 floating piece above empty cell in col {}", col));
                    }
                    s.board[row * 7 + col] = v;
                    s.height[col] += 1;
                    s.ply += 1;
                }
            }
        }
        let mut won_pos = false;
        let mut won_neg = false;
        for row in 0..6 {
            for col in 0..7 {
                let c = s.board[row * 7 + col];
                if c == 1 && s.four(col, row, 1) {
                    won_pos = true;
                } else if c == -1 && s.four(col, row, -1) {
                    won_neg = true;
                }
            }
        }
        if won_pos && won_neg {
            return Err("gravity_connect4 simultaneous winning lines for both players".to_string());
        }
        if (won_pos && player == 1) || (won_neg && player == -1) {
            return Err("gravity_connect4 side to move already has a winning line".to_string());
        }
        s.won = if won_pos { 1 } else if won_neg { -1 } else { 0 };
        Ok(s)
    }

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
    fn board_state_record(&self) -> Vec<i64> {
        self.board
            .iter()
            .map(|&v| match v {
                1 => 1,
                -1 => 2,
                _ => 0,
            })
            .collect()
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
