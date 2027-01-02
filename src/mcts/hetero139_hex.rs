//! Hex 5x5 without swap; black connects top-bottom, white left-right.
use crate::game::{tt_combine, GameState};
#[derive(Clone)]
pub(crate) struct Hex {
    board: [i8; 25],
    side: i8,
    won: i8,
}
impl Hex {
    pub(crate) fn from_board_checked(board: &[i8], player: i8) -> Result<Self, String> {
        if board.len() != 25 {
            return Err(format!("hex5 board must have length 25, got {}", board.len()));
        }
        if player != 1 && player != -1 {
            return Err(format!("hex5 player must be 1 or -1, got {}", player));
        }
        let mut s = Self {
            board: [0; 25],
            side: player,
            won: 0,
        };
        for (i, &v) in board.iter().enumerate() {
            if !matches!(v, -1 | 0 | 1) {
                return Err(format!("hex5 invalid cell value {} at index {}", v, i));
            }
            s.board[i] = v;
        }
        let won_pos = s.connected(1);
        let won_neg = s.connected(-1);
        if won_pos && won_neg {
            return Err("hex5 simultaneous winning connections for both players".to_string());
        }
        if (won_pos && player == 1) || (won_neg && player == -1) {
            return Err("hex5 side to move already has a winning connection".to_string());
        }
        s.won = if won_pos { 1 } else if won_neg { -1 } else { 0 };
        Ok(s)
    }

    fn connected(&self, c: i8) -> bool {
        let mut seen = [false; 25];
        let mut stack = Vec::new();
        for i in 0..5 {
            let k = if c == 1 { i } else { 5 * i };
            if self.board[k] == c {
                seen[k] = true;
                stack.push(k)
            }
        }
        while let Some(k) = stack.pop() {
            let x = (k % 5) as i32;
            let y = (k / 5) as i32;
            if (c == 1 && y == 4) || (c == -1 && x == 4) {
                return true;
            }
            for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)] {
                let a = x + dx;
                let b = y + dy;
                if (0..5).contains(&a) && (0..5).contains(&b) {
                    let j = (b * 5 + a) as usize;
                    if !seen[j] && self.board[j] == c {
                        seen[j] = true;
                        stack.push(j)
                    }
                }
            }
        }
        false
    }
}
impl GameState for Hex {
    type Move = usize;
    type Undo = Self;
    fn initial() -> Self {
        Self {
            board: [0; 25],
            side: 1,
            won: 0,
        }
    }
    fn current_player(&self) -> i8 {
        self.side
    }

    fn model_ply169(&self) -> Option<u16> {
        Some(self.board.iter().filter(|&&x| x != 0).count() as u16)
    }
    fn legal_moves(&self) -> Vec<usize> {
        if self.won != 0 {
            vec![]
        } else {
            (0..25).filter(|&i| self.board[i] == 0).collect()
        }
    }
    fn apply_move(&self, m: usize) -> Self {
        assert!(!self.is_terminal() && m < 25 && self.board[m] == 0);
        let mut s = self.clone();
        s.board[m] = s.side;
        if s.connected(s.side) {
            s.won = s.side
        };
        s.side = -s.side;
        s
    }
    fn apply_move_in_place(&mut self, m: usize) -> Self {
        let s = self.apply_move(m);
        std::mem::replace(self, s)
    }
    fn undo_move(&mut self, u: Self) {
        *self = u;
    }
    fn is_terminal(&self) -> bool {
        self.won != 0 || self.board.iter().all(|&v| v != 0)
    }
    fn outcome(&self) -> f32 {
        f32::from(self.won * self.side)
    }
    fn hash(&self) -> u64 {
        let mut h = 0x139;
        for (i, &v) in self.board.iter().enumerate() {
            if v != 0 {
                h = tt_combine(h, (i * 3 + (v + 1) as usize) as u64)
            }
        }
        tt_combine(h, (self.side + 1) as u64)
    }
    fn num_actions(&self) -> usize {
        25
    }
    fn move_to_idx(&self, m: usize) -> usize {
        m
    }
    fn idx_to_move(&self, i: usize) -> Option<usize> {
        self.legal_moves().contains(&i).then_some(i)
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
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hetero139_hex_win() {
        let mut s = Hex::initial();
        for m in [0, 1, 5, 2, 10, 3, 15, 4, 20] {
            s = s.apply_move(m);
        }
        assert!(s.is_terminal());
        assert_eq!(s.outcome(), -1.);
    }
}
