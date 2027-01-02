//! Gomoku 15×15 — Freestyle / Standard / Caro / Renju / Omok 통합 구현
//!
//! 핵심 설계:
//!   - [u8; 225] 고정 배열: Copy semantics, ~1.2KB bitwise copy
//!   - apply_move(&self, mv) -> Self: pure function (parallel MCTS safe)
//!   - GomokuVariant:
//!       Freestyle (>=5 wins),
//!       Standard (exactly 5 wins),
//!       Caro (blocked-both-ends 5 and exact 6 do not win),
//!       Omok (Korean omok preserved),
//!       Renju (exactly 5, double-three+double-four+overline forbidden)
//!   - 금수 판정: 착수점 중심 4방향 스캔 (O(1), 전체 보드 스캔 X)
//!   - 5목 완성 수는 금수 면제 (한국 오목 공식 규칙)
//!
//! 좌표계: flat index pos = row * 15 + col, 0-indexed
//! 플레이어: +1 = Black(first), -1 = White(second), negamax convention
//! board: 0 = empty, 1 = black, 2 = white

use rand::rngs::StdRng;
use rand::Rng;
use rand::SeedableRng;
use std::cell::RefCell;
use std::fmt;
use std::sync::LazyLock;

use crate::game::{EvalResult, GameState};

// ─────────────────────────────────────────────
// § Constants
// ─────────────────────────────────────────────

const N: usize = 15;
const N2: usize = N * N; // 225

/// 4 directions: horizontal, vertical, diagonal-DR, diagonal-UR
const DIRS: [(i32, i32); 4] = [(0, 1), (1, 0), (1, 1), (1, -1)];

/// Total 1D lines on a 15x15 board: 15 rows + 15 cols + 29 diag-DR + 29 diag-UR.
const NUM_LINES15: usize = 15 + 15 + 29 + 29; // 88
const EMPTY_BITS_LAST_MASK: u64 = (1u64 << (N2 - 192)) - 1; // 33 cells in word 3

#[derive(Clone, Copy)]
struct LineCoord15 {
    line_idx: u8,
    bit: u8,
    valid: u16,
}

const fn build_cell_geom15() -> [[LineCoord15; 4]; N2] {
    let mut table = [[LineCoord15 {
        line_idx: 0,
        bit: 0,
        valid: 0,
    }; 4]; N2];
    let mut r = 0usize;
    while r < N {
        let mut c = 0usize;
        while c < N {
            let pos = r * N + c;
            // dir 0: horizontal (0, 1), line = r, bit = c
            table[pos][0] = LineCoord15 {
                line_idx: r as u8,
                bit: c as u8,
                valid: 0x7FFF,
            };
            // dir 1: vertical (1, 0), line = 15 + c, bit = r
            table[pos][1] = LineCoord15 {
                line_idx: (15 + c) as u8,
                bit: r as u8,
                valid: 0x7FFF,
            };
            // dir 2: diag-DR (1, 1), d = r + 14 - c, line = 30 + d, bit = c
            let d = r + (N - 1) - c;
            let mut valid_dr = 0u16;
            let mut col = 0usize;
            while col < N {
                let row_i = col as isize + d as isize - (N as isize - 1);
                if row_i >= 0 && row_i < N as isize {
                    valid_dr |= 1u16 << col;
                }
                col += 1;
            }
            table[pos][2] = LineCoord15 {
                line_idx: (30 + d) as u8,
                bit: c as u8,
                valid: valid_dr,
            };
            // dir 3: diag-UR (1, -1), d2 = r + c, line = 59 + d2, bit = r
            let d2 = r + c;
            let mut valid_ur = 0u16;
            let mut row = 0usize;
            while row < N {
                let col_i = d2 as isize - row as isize;
                if col_i >= 0 && col_i < N as isize {
                    valid_ur |= 1u16 << row;
                }
                row += 1;
            }
            table[pos][3] = LineCoord15 {
                line_idx: (59 + d2) as u8,
                bit: r as u8,
                valid: valid_ur,
            };
            c += 1;
        }
        r += 1;
    }
    table
}

const CELL_GEOM15: [[LineCoord15; 4]; N2] = build_cell_geom15();

#[inline(always)]
fn run_extents_u16(own: u16, k: u8) -> (u32, u32) {
    let m32 = ((own | (1u16 << k)) as u32) << 1;
    let inv = !m32;
    let fwd = (inv >> (k as u32 + 2)).trailing_zeros();
    let bwd = (inv << (31 - k as u32)).leading_zeros();
    (bwd, fwd)
}

#[inline(always)]
fn extract_window11(b_mask: u16, w_mask: u16, valid: u16, k: u8) -> (u32, u32) {
    let b_with = (b_mask | (1u16 << k)) as u32;
    let emp = valid & !(b_mask | w_mask | (1u16 << k));
    let b11 = ((b_with << 5) >> k) & 0x7FF;
    let e11 = (((emp as u32) << 5) >> k) & 0x7FF;
    (b11, e11)
}

#[inline(always)]
fn check_omok_open_three_bits(b11: u32, e11: u32) -> bool {
    // Consecutive `_BBB_` (5-cell window [s..=s+4] containing bit 5, s in 2..=4)
    for s in 2..=4u32 {
        let e_req = 0b10001u32 << s;
        if (e11 & e_req) == e_req
            && (b11 & (0b1011101u32 << (s - 1))) == (0b0011100u32 << (s - 1))
        {
            return true;
        }
    }
    // Gap `_BB_B_` (s in [1, 3, 4] so 5 in {s+1, s+2, s+4})
    for s in [1u32, 3, 4] {
        let e_req = 0b101001u32 << s;
        if (e11 & e_req) == e_req
            && (b11 & (0b10101101u32 << (s - 1))) == (0b00101100u32 << (s - 1))
        {
            return true;
        }
    }
    // Gap `_B_BB_` (s in [1, 2, 4] so 5 in {s+1, s+3, s+4})
    for s in [1u32, 2, 4] {
        let e_req = 0b100101u32 << s;
        if (e11 & e_req) == e_req
            && (b11 & (0b10110101u32 << (s - 1))) == (0b00110100u32 << (s - 1))
        {
            return true;
        }
    }
    false
}

#[inline(always)]
fn renju_line_fours_bits(b11: u32, e11: u32) -> u32 {
    let mut ep_mask = 0u32;
    for s in 1..=5u32 {
        if (b11 & ((1u32 << (s - 1)) | (1u32 << (s + 5)))) == 0 {
            let w5 = (b11 >> s) & 0x1F;
            if w5.count_ones() == 4 {
                let miss = (!w5) & 0x1F;
                if ((e11 >> s) & miss) != 0 {
                    ep_mask |= miss << s;
                }
            }
        }
    }
    let cnt = ep_mask.count_ones();
    if cnt == 0 {
        0
    } else if cnt == 1 {
        1
    } else if cnt == 2 && (ep_mask >> ep_mask.trailing_zeros()) == 0b100001 {
        1
    } else {
        2
    }
}

#[inline(always)]
fn renju_line_s4_promos_bits(b11: u32, e11: u32) -> u32 {
    let mut qp_mask = 0u32;
    for s in 2..=5u32 {
        let ends = (1u32 << (s - 1)) | (1u32 << (s + 4));
        let guards = (1u32 << (s - 2)) | (1u32 << (s + 5));
        if (e11 & ends) == ends && (b11 & guards) == 0 {
            let w4 = (b11 >> s) & 0xF;
            if w4.count_ones() == 3 {
                let miss = (!w4) & 0xF;
                if ((e11 >> s) & miss) != 0 {
                    qp_mask |= miss << s;
                }
            }
        }
    }
    qp_mask
}

// ─────────────────────────────────────────────
// § Zobrist 테이블
// ─────────────────────────────────────────────

struct Zob15 {
    piece: [[u64; N2]; 2], // [0=black, 1=white][square]
    side: u64,
}

impl Zob15 {
    fn new(seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut piece = [[0u64; N2]; 2];
        for p in 0..2 {
            for sq in 0..N2 {
                piece[p][sq] = rng.gen();
            }
        }
        Zob15 {
            piece,
            side: rng.gen(),
        }
    }

    #[inline]
    fn piece_hash(&self, player: i8, sq: usize) -> u64 {
        let pi = if player > 0 { 0 } else { 1 };
        self.piece[pi][sq]
    }
}

unsafe impl Sync for Zob15 {}

static ZOB15: LazyLock<Zob15> = LazyLock::new(|| Zob15::new(0xA0B0_C015_DEAD_BEEF));

thread_local! {
    static GOMOKU15_FEATURE_SCRATCH: RefCell<Gomoku15FeatureScratch> =
        RefCell::new(Gomoku15FeatureScratch::default());
}

struct Gomoku15FeatureScratch {
    touched: Vec<u16>,
    recent_epoch: [u16; N2],
    recent_rank: [u8; N2],
    color_plane_active: bool,
    current_epoch: u16,
    last_out_ptr: usize,
}

impl Default for Gomoku15FeatureScratch {
    fn default() -> Self {
        Self {
            touched: Vec::with_capacity(N2 * GOMOKU15_HISTORY_LEN),
            recent_epoch: [0; N2],
            recent_rank: [0; N2],
            color_plane_active: false,
            current_epoch: 0,
            last_out_ptr: 0,
        }
    }
}

impl Gomoku15FeatureScratch {
    #[inline]
    fn next_recent_epoch(&mut self) -> u16 {
        self.current_epoch = self.current_epoch.wrapping_add(1);
        if self.current_epoch == 0 {
            self.recent_epoch = [0; N2];
            self.current_epoch = 1;
        }
        self.current_epoch
    }
}

// ─────────────────────────────────────────────
// § GomokuVariant
// ─────────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GomokuVariant {
    /// Gomocup freestyle: 5개 이상 일렬이면 승리 (양측 동일)
    Freestyle,
    /// Gomocup standard: 정확히 5만 승리, 장목은 승리 아님
    Standard,
    /// 한국 오목: Black에게 장목 금지 + 쌍삼 금지, 정확히 5만 승리
    Omok,
    /// 렌주: Black에게 장목 + 쌍삼 + 쌍사 금지, 정확히 5만 승리
    Renju,
    /// Gomocup caro: 양끝 막힌 5와 정확히 6은 승리 아님
    Caro,
}

// ─────────────────────────────────────────────
// § Gomoku15 상태
// ─────────────────────────────────────────────

/// History depth for AlphaZero-style encoding (T=8 timesteps including current).
const GOMOKU15_HISTORY_LEN: usize = 8;
const GOMOKU15_HISTORY_MOVES: usize = GOMOKU15_HISTORY_LEN - 1;

#[derive(Clone, Copy, Debug)]
pub struct Gomoku15Undo {
    pos: u16,
    prev_winner: i8,
    prev_last_mv: u16,
    prev_recent_move_len: u8,
    prev_recent_moves: [u16; GOMOKU15_HISTORY_MOVES],
    prev_near_black: [u64; 4],
}

#[derive(Clone, Debug)]
pub struct Gomoku15 {
    board: [u8; N2], // 0=empty, 1=black, 2=white
    occupied: [u16; N2],
    hash: u64,
    side: i8, // +1=black, -1=white
    moves: u16,
    winner: i8,   // 0=none, +1=black, -1=white
    last_mv: u16, // 0..224 or 0xFFFF=none
    pub rules: GomokuVariant,
    /// Bitmask: bit i set ⇔ cell i is within distance 4 (in any direction)
    /// of at least one black stone. Used to skip forbidden checks for far cells.
    near_black: [u64; 4], // ceil(225/64) = 4
    /// Bitmask of empty squares (`1` = empty, `0` = occupied).
    empty_bits: [u64; 4],
    /// Incremental 15-bit occupancy masks along all 88 lines (rows, cols, diags).
    lines_b: [u16; NUM_LINES15],
    lines_w: [u16; NUM_LINES15],
    /// Recent move history for AlphaZero-style feature reconstruction.
    recent_moves: [u16; GOMOKU15_HISTORY_MOVES],
    recent_move_len: u8,
}

impl Gomoku15 {
    #[inline]
    fn move_limit_for_variant(variant: GomokuVariant) -> usize {
        match variant {
            GomokuVariant::Renju => 200,
            _ => N2,
        }
    }

    #[inline]
    fn move_limit(&self) -> usize {
        Self::move_limit_for_variant(self.rules)
    }

    pub fn new(variant: GomokuVariant) -> Self {
        Gomoku15 {
            board: [0u8; N2],
            occupied: [0; N2],
            hash: 0,
            side: 1, // black first
            moves: 0,
            winner: 0,
            last_mv: 0xFFFF,
            rules: variant,
            near_black: [0u64; 4],
            empty_bits: [u64::MAX, u64::MAX, u64::MAX, EMPTY_BITS_LAST_MASK],
            lines_b: [0u16; NUM_LINES15],
            lines_w: [0u16; NUM_LINES15],
            recent_moves: [0; GOMOKU15_HISTORY_MOVES],
            recent_move_len: 0,
        }
    }

    #[inline]
    fn push_recent_move(&mut self, mv: u16) {
        let len = self.recent_move_len as usize;
        if len < GOMOKU15_HISTORY_MOVES {
            self.recent_moves[len] = mv;
            self.recent_move_len += 1;
            return;
        }
        self.recent_moves.copy_within(1..GOMOKU15_HISTORY_MOVES, 0);
        self.recent_moves[GOMOKU15_HISTORY_MOVES - 1] = mv;
    }

    #[inline]
    fn apply_move_mut_internal(&mut self, mv: u16) -> Gomoku15Undo {
        assert!(
            self.fast_legal_membership(mv) == Some(true),
            "illegal Gomoku15 move {mv} under {:?}",
            self.rules
        );
        let pos = mv as usize;
        let side = self.side;
        let val = Self::side_to_val(side);
        let undo = Gomoku15Undo {
            pos: mv,
            prev_winner: self.winner,
            prev_last_mv: self.last_mv,
            prev_recent_move_len: self.recent_move_len,
            prev_recent_moves: self.recent_moves,
            prev_near_black: self.near_black,
        };

        self.board[pos] = val;
        self.occupied[self.moves as usize] = mv;
        self.empty_bits[pos >> 6] &= !(1u64 << (pos & 63));
        let geom = &CELL_GEOM15[pos];
        if val == 1 {
            for lc in geom {
                self.lines_b[lc.line_idx as usize] |= 1u16 << lc.bit;
            }
            if matches!(self.rules, GomokuVariant::Omok | GomokuVariant::Renju) {
                self.nb_mark_around(pos);
            }
        } else {
            for lc in geom {
                self.lines_w[lc.line_idx as usize] |= 1u16 << lc.bit;
            }
        }

        {
            let z = &*ZOB15;
            self.hash ^= z.piece_hash(side, pos);
            self.hash ^= z.side;
        }

        if self.check_win_at(pos) {
            self.winner = side;
        }

        self.side = -side;
        self.moves += 1;
        self.last_mv = mv;
        self.push_recent_move(mv);
        undo
    }

    #[cfg(test)]
    pub fn standard() -> Self {
        Self::new(GomokuVariant::Standard)
    }
    pub fn freestyle() -> Self {
        Self::new(GomokuVariant::Freestyle)
    }
    #[cfg(test)]
    pub fn omok() -> Self {
        Self::new(GomokuVariant::Omok)
    }
    #[cfg(test)]
    pub fn renju() -> Self {
        Self::new(GomokuVariant::Renju)
    }
    #[cfg(test)]
    pub fn caro() -> Self {
        Self::new(GomokuVariant::Caro)
    }

    /// Reconstruct state from a legal opening move sequence, preserving full
    /// move order, Zobrist hash, `last_mv`, `near_black`, and 17-channel history.
    pub fn from_opening_moves(variant: GomokuVariant, moves: &[u16]) -> Result<Self, String> {
        let mut state = Self::new(variant);
        for (ply, &mv) in moves.iter().enumerate() {
            let pos = mv as usize;
            if state.is_terminal() {
                return Err(format!(
                    "opening move {} at ply {} applied to terminal state",
                    mv, ply
                ));
            }
            if pos >= N2 {
                return Err(format!("opening move {} out of bounds at ply {}", mv, ply));
            }
            if state.board[pos] != 0 {
                return Err(format!(
                    "opening move {} targets occupied cell at ply {}",
                    mv, ply
                ));
            }
            if state.side == 1 && state.is_forbidden(pos) {
                return Err(format!(
                    "opening move {} is forbidden for Black under {:?} at ply {}",
                    mv, variant, ply
                ));
            }
            state = state.apply_move(mv);
        }
        Ok(state)
    }

    /// Reconstruct state from board array.
    /// board[i]: +1=black, -1=white, 0=empty. player: +1 or -1.
    pub fn from_board(board: &[i8], player: i8, variant: GomokuVariant) -> Self {
        let mut g = Self::new(variant);
        g.side = player;
        let mut move_count = 0u16;
        let mut last = 0xFFFFu16;
        for i in 0..N2.min(board.len()) {
            if board[i] == 1 {
                g.board[i] = 1;
                g.occupied[move_count as usize] = i as u16;
                g.empty_bits[i >> 6] &= !(1u64 << (i & 63));
                for lc in &CELL_GEOM15[i] {
                    g.lines_b[lc.line_idx as usize] |= 1u16 << lc.bit;
                }
                move_count += 1;
                last = i as u16;
                if matches!(variant, GomokuVariant::Omok | GomokuVariant::Renju) {
                    g.nb_mark_around(i);
                }
            } else if board[i] == -1 || board[i] == 2 {
                g.board[i] = 2;
                g.occupied[move_count as usize] = i as u16;
                g.empty_bits[i >> 6] &= !(1u64 << (i & 63));
                for lc in &CELL_GEOM15[i] {
                    g.lines_w[lc.line_idx as usize] |= 1u16 << lc.bit;
                }
                move_count += 1;
                last = i as u16;
            }
        }
        g.moves = move_count;
        g.last_mv = last;
        // Recompute hash
        {
            let z = &*ZOB15;
            g.hash = 0;
            for i in 0..N2 {
                if g.board[i] == 1 {
                    g.hash ^= z.piece[0][i];
                } else if g.board[i] == 2 {
                    g.hash ^= z.piece[1][i];
                }
            }
            if g.side < 0 {
                g.hash ^= z.side;
            }
        }
        // Check winner
        for i in 0..N2 {
            if g.board[i] != 0 && g.check_win_at(i) {
                g.winner = if g.board[i] == 1 { 1 } else { -1 };
                break;
            }
        }
        g
    }

    #[inline]
    fn row(pos: usize) -> i32 {
        (pos / N) as i32
    }
    #[inline]
    fn col(pos: usize) -> i32 {
        (pos % N) as i32
    }
    #[inline]
    fn to_pos(r: i32, c: i32) -> usize {
        (r as usize) * N + c as usize
    }
    #[inline]
    fn in_bounds(r: i32, c: i32) -> bool {
        r >= 0 && r < N as i32 && c >= 0 && c < N as i32
    }

    /// side -> board value (1 for black, 2 for white)
    #[inline]
    fn side_to_val(side: i8) -> u8 {
        if side > 0 {
            1
        } else {
            2
        }
    }

    #[inline]
    fn needs_forbidden_filter(&self) -> bool {
        self.side > 0 && matches!(self.rules, GomokuVariant::Omok | GomokuVariant::Renju)
    }

    #[inline]
    fn filtered_black_move_is_legal(&self, pos: usize) -> bool {
        debug_assert!(self.side > 0);
        debug_assert_eq!(self.board[pos], 0);
        !self.nb_get(pos) || !self.compute_black_forbidden(pos)
    }

    // ── near_black bitmask ──

    #[inline]
    fn nb_get(&self, pos: usize) -> bool {
        let word = pos >> 6; // pos / 64
        let bit = pos & 63; // pos % 64
        (self.near_black[word] >> bit) & 1 != 0
    }

    #[inline]
    fn nb_set(&mut self, pos: usize) {
        let word = pos >> 6;
        let bit = pos & 63;
        self.near_black[word] |= 1u64 << bit;
    }

    /// Mark all cells within distance 4 of `pos` (in all 4+4 directions) as near-black.
    fn nb_mark_around(&mut self, pos: usize) {
        let r = Self::row(pos);
        let c = Self::col(pos);
        self.nb_set(pos); // the stone itself
        for &(dr, dc) in &DIRS {
            for sign in [-1i32, 1] {
                for dist in 1..=4i32 {
                    let nr = r + sign * dist * dr;
                    let nc = c + sign * dist * dc;
                    if !Self::in_bounds(nr, nc) {
                        break;
                    }
                    self.nb_set(Self::to_pos(nr, nc));
                }
            }
        }
    }

    #[inline(always)]
    fn for_each_empty(&self, mut f: impl FnMut(usize)) {
        for (wi, &word) in self.empty_bits.iter().enumerate() {
            let mut w = word;
            let base = wi << 6;
            while w != 0 {
                let bit = w.trailing_zeros() as usize;
                f(base + bit);
                w &= w - 1;
            }
        }
    }

    // ── Win detection (O(1) bitboard kernels) ──

    /// Check if stone at `pos` (with `val` = 1 or 2) forms a winning line.
    #[inline]
    fn check_win_with_val(&self, pos: usize, val: u8) -> bool {
        let is_black = val == 1;
        let own_lines = if is_black { &self.lines_b } else { &self.lines_w };
        let geom = &CELL_GEOM15[pos];

        match self.rules {
            GomokuVariant::Freestyle => {
                for lc in geom {
                    let (bwd, fwd) = run_extents_u16(own_lines[lc.line_idx as usize], lc.bit);
                    if 1 + bwd + fwd >= 5 {
                        return true;
                    }
                }
                false
            }
            GomokuVariant::Standard => {
                for lc in geom {
                    let (bwd, fwd) = run_extents_u16(own_lines[lc.line_idx as usize], lc.bit);
                    if 1 + bwd + fwd == 5 {
                        return true;
                    }
                }
                false
            }
            GomokuVariant::Omok | GomokuVariant::Renju => {
                if is_black {
                    for lc in geom {
                        let (bwd, fwd) = run_extents_u16(own_lines[lc.line_idx as usize], lc.bit);
                        if 1 + bwd + fwd == 5 {
                            return true;
                        }
                    }
                } else {
                    for lc in geom {
                        let (bwd, fwd) = run_extents_u16(own_lines[lc.line_idx as usize], lc.bit);
                        if 1 + bwd + fwd >= 5 {
                            return true;
                        }
                    }
                }
                false
            }
            GomokuVariant::Caro => {
                for lc in geom {
                    let li = lc.line_idx as usize;
                    let (bwd, fwd) = run_extents_u16(own_lines[li], lc.bit);
                    if 1 + bwd + fwd == 5 {
                        let emp = lc.valid & !(self.lines_b[li] | self.lines_w[li]);
                        let k = lc.bit as u32;
                        let before_open = k >= bwd + 1 && ((emp >> (k - bwd - 1)) & 1 != 0);
                        let after_open = k + fwd + 1 < N as u32 && ((emp >> (k + fwd + 1)) & 1 != 0);
                        if before_open || after_open {
                            return true;
                        }
                    }
                }
                false
            }
        }
    }

    /// Check if stone at pos (already placed) creates a winning line.
    #[inline]
    fn check_win_at(&self, pos: usize) -> bool {
        let val = self.board[pos];
        if val == 0 {
            return false;
        }
        self.check_win_with_val(pos, val)
    }

    /// Hypothetical: would placing `val` at `pos` form a winning line?
    /// Does NOT require the stone to be placed on the board.
    #[inline]
    fn would_win(&self, pos: usize, val: u8) -> bool {
        if pos >= N2 || self.board[pos] != 0 || self.is_terminal() {
            return false;
        }
        self.check_win_with_val(pos, val)
    }

    // ── Forbidden move detection ──

    /// Is placing at `pos` forbidden for the current player?
    pub fn is_forbidden(&self, pos: usize) -> bool {
        if self.side != 1 {
            return false;
        }
        self.compute_black_forbidden(pos)
    }

    /// Compute whether placing BLACK at `pos` would be forbidden.
    ///
    /// - `Renju`: Full-board RIF Rules 9.2 & 9.3 recursive bitboard solver
    ///   (exact-5 win override, overline >=6, single/multi-line double-four,
    ///   and recursive active open-three requiring a non-forbidden Straight-Four promotion).
    /// - `Omok`: Full-board (no radius-4 clipping) overline + syntactic open-three
    ///   double-three check preserving Korean Omok `W _ B B B _ W` rules.
    #[inline]
    fn compute_black_forbidden(&self, pos: usize) -> bool {
        match self.rules {
            GomokuVariant::Freestyle | GomokuVariant::Standard | GomokuVariant::Caro => {
                return false;
            }
            _ => {}
        }
        if pos >= N2 || self.board[pos] != 0 {
            return false;
        }
        if !self.nb_get(pos) {
            return false;
        }

        match self.rules {
            GomokuVariant::Renju => self.compute_renju_black_forbidden(pos),
            GomokuVariant::Omok => self.compute_omok_black_forbidden(pos),
            _ => false,
        }
    }

    #[inline]
    fn compute_renju_black_forbidden(&self, pos: usize) -> bool {
        let geom = &CELL_GEOM15[pos];
        let mut wins11 = [(0u32, 0u32); 4];
        let mut has_overline = false;
        for dir in 0..4 {
            let lc = geom[dir];
            let li = lc.line_idx as usize;
            let (bwd, fwd) = run_extents_u16(self.lines_b[li], lc.bit);
            let len = 1 + bwd + fwd;
            if len == 5 {
                return false;
            }
            if len >= 6 {
                has_overline = true;
            }
            wins11[dir] = extract_window11(self.lines_b[li], self.lines_w[li], lc.valid, lc.bit);
        }
        if has_overline {
            return true;
        }

        let mut has_four = [false; 4];
        let mut total_fours = 0u32;
        for dir in 0..4 {
            let (b11, e11) = wins11[dir];
            let df = renju_line_fours_bits(b11, e11);
            if df > 0 {
                has_four[dir] = true;
                total_fours += df;
                if total_fours >= 2 {
                    return true;
                }
            }
        }

        // Pre-screen Straight-Four promotion candidates across all 4 directions
        // before copying lines_b or entering recursion.
        let mut qp_masks = [0u32; 4];
        let mut remaining_cand = 0u32;
        for dir in 0..4 {
            if !has_four[dir] {
                let (b11, e11) = wins11[dir];
                let qm = renju_line_s4_promos_bits(b11, e11);
                if qm != 0 {
                    qp_masks[dir] = qm;
                    remaining_cand += 1;
                }
            }
        }
        if remaining_cand < 2 {
            return false;
        }

        let mut lb = self.lines_b;
        for lc in geom {
            lb[lc.line_idx as usize] |= 1u16 << lc.bit;
        }
        let r = Self::row(pos);
        let c = Self::col(pos);
        let mut active_threes = 0u32;
        for dir in 0..4 {
            let mut qm = qp_masks[dir];
            if qm == 0 {
                continue;
            }
            remaining_cand -= 1;
            let (dr, dc) = DIRS[dir];
            let mut dir_active = false;
            while qm != 0 {
                let bit = qm.trailing_zeros() as i32;
                qm &= qm - 1;
                let step = bit - 5;
                let qr = r + step * dr;
                let qc = c + step * dc;
                let qp = Self::to_pos(qr, qc);
                let qgeom = &CELL_GEOM15[qp];
                let mut wins_five_other = false;
                for odir in 0..4 {
                    if odir == dir {
                        continue;
                    }
                    let qlc = qgeom[odir];
                    let (obwd, ofwd) = run_extents_u16(lb[qlc.line_idx as usize], qlc.bit);
                    if 1 + obwd + ofwd == 5 {
                        wins_five_other = true;
                        break;
                    }
                }
                if !wins_five_other && !Self::is_renju_forbidden_on_lines(&mut lb, &self.lines_w, qp, 1) {
                    dir_active = true;
                    break;
                }
            }
            if dir_active {
                active_threes += 1;
                if active_threes >= 2 {
                    return true;
                }
            }
            if active_threes + remaining_cand < 2 {
                return false;
            }
        }
        false
    }

    fn is_renju_forbidden_on_lines(
        lb: &mut [u16; NUM_LINES15],
        lw: &[u16; NUM_LINES15],
        pos: usize,
        depth: u8,
    ) -> bool {
        if depth as usize >= N2 || pos >= N2 {
            return false;
        }
        let geom = &CELL_GEOM15[pos];
        if (lb[geom[0].line_idx as usize] | lw[geom[0].line_idx as usize]) & (1u16 << geom[0].bit) != 0 {
            return false;
        }

        // Set `pos` in all 4 Black line bitmasks; clear on single exit.
        for lc in geom {
            lb[lc.line_idx as usize] |= 1u16 << lc.bit;
        }

        let result = (|| {
            let mut wins11 = [(0u32, 0u32); 4];
            let mut has_overline = false;
            for dir in 0..4 {
                let lc = geom[dir];
                let li = lc.line_idx as usize;
                let (bwd, fwd) = run_extents_u16(lb[li], lc.bit);
                let len = 1 + bwd + fwd;
                if len == 5 {
                    return false;
                }
                if len >= 6 {
                    has_overline = true;
                }
                wins11[dir] = extract_window11(lb[li], lw[li], lc.valid, lc.bit);
            }
            if has_overline {
                return true;
            }

            let mut has_four = [false; 4];
            let mut total_fours = 0u32;
            for dir in 0..4 {
                let (b11, e11) = wins11[dir];
                let df = renju_line_fours_bits(b11, e11);
                if df > 0 {
                    has_four[dir] = true;
                    total_fours += df;
                    if total_fours >= 2 {
                        return true;
                    }
                }
            }

            let mut qp_masks = [0u32; 4];
            let mut remaining_cand = 0u32;
            for dir in 0..4 {
                if !has_four[dir] {
                    let (b11, e11) = wins11[dir];
                    let qm = renju_line_s4_promos_bits(b11, e11);
                    if qm != 0 {
                        qp_masks[dir] = qm;
                        remaining_cand += 1;
                    }
                }
            }
            if remaining_cand < 2 {
                return false;
            }

            let r = Self::row(pos);
            let c = Self::col(pos);
            let mut active_threes = 0u32;
            for dir in 0..4 {
                let mut qm = qp_masks[dir];
                if qm == 0 {
                    continue;
                }
                remaining_cand -= 1;
                let (dr, dc) = DIRS[dir];
                let mut dir_active = false;
                while qm != 0 {
                    let bit = qm.trailing_zeros() as i32;
                    qm &= qm - 1;
                    let step = bit - 5;
                    let qr = r + step * dr;
                    let qc = c + step * dc;
                    let qp = Self::to_pos(qr, qc);
                    let qgeom = &CELL_GEOM15[qp];
                    let mut wins_five_other = false;
                    for odir in 0..4 {
                        if odir == dir {
                            continue;
                        }
                        let qlc = qgeom[odir];
                        let (obwd, ofwd) = run_extents_u16(lb[qlc.line_idx as usize], qlc.bit);
                        if 1 + obwd + ofwd == 5 {
                            wins_five_other = true;
                            break;
                        }
                    }
                    if !wins_five_other && !Self::is_renju_forbidden_on_lines(lb, lw, qp, depth + 1) {
                        dir_active = true;
                        break;
                    }
                }
                if dir_active {
                    active_threes += 1;
                    if active_threes >= 2 {
                        return true;
                    }
                }
                if active_threes + remaining_cand < 2 {
                    return false;
                }
            }
            false
        })();

        for lc in geom {
            lb[lc.line_idx as usize] &= !(1u16 << lc.bit);
        }
        result
    }

    #[cfg(test)]
    #[inline]
    fn cell_at_board(board: &[u8; N2], r: i32, c: i32) -> u8 {
        if Self::in_bounds(r, c) {
            board[Self::to_pos(r, c)]
        } else {
            3
        }
    }

    /// Measure contiguous Black (`1`) run length through `(r, c)` along `(dr, dc)`.
    /// Returns `(bwd, fwd)` counts excluding `(r, c)` itself; total length is `1 + bwd + fwd`.
    #[cfg(test)]
    #[inline]
    fn black_run_extents(board: &[u8; N2], r: i32, c: i32, dr: i32, dc: i32) -> (i32, i32) {
        let mut fwd = 0i32;
        let mut nr = r + dr;
        let mut nc = c + dc;
        while Self::in_bounds(nr, nc) && board[Self::to_pos(nr, nc)] == 1 {
            fwd += 1;
            nr += dr;
            nc += dc;
        }
        let mut bwd = 0i32;
        let mut br = r - dr;
        let mut bc = c - dc;
        while Self::in_bounds(br, bc) && board[Self::to_pos(br, bc)] == 1 {
            bwd += 1;
            br -= dr;
            bc -= dc;
        }
        (bwd, fwd)
    }

    /// Reference array-based RIF Rules 9.2 & 9.3 recursive Renju forbidden-point check.
    /// Precondition: `board[pos] == 0`. Always restores `board[pos] = 0` on return.
    #[cfg(test)]
    fn is_renju_forbidden_on_board(board: &mut [u8; N2], pos: usize, depth: u8) -> bool {
        if depth as usize >= N2 || pos >= N2 || board[pos] != 0 {
            return false;
        }
        let r = Self::row(pos);
        let c = Self::col(pos);

        board[pos] = 1;

        let mut run_len = [1i32; 4];
        for dir in 0..4 {
            let (dr, dc) = DIRS[dir];
            let (bwd, fwd) = Self::black_run_extents(board, r, c, dr, dc);
            run_len[dir] = 1 + bwd + fwd;
        }

        // 1. Exact five overrides all forbidden moves (RIF Rule 9.2).
        for &len in &run_len {
            if len == 5 {
                board[pos] = 0;
                return false;
            }
        }

        // 2. Overline (>= 6) is forbidden.
        for &len in &run_len {
            if len >= 6 {
                board[pos] = 0;
                return true;
            }
        }

        // 3. Double-four (including single-line double-four such as `B _ B [B] B _ B`,
        //    while counting Straight Four `_ B B B B _` as a single four).
        let mut has_four = [false; 4];
        let mut total_fours = 0u32;
        for dir in 0..4 {
            let (dr, dc) = DIRS[dir];
            let mut five_steps = [0i32; 4];
            let mut five_count = 0usize;
            for step in -4..=4i32 {
                if step == 0 {
                    continue;
                }
                let er = r + step * dr;
                let ec = c + step * dc;
                if !Self::in_bounds(er, ec) {
                    continue;
                }
                let ep = Self::to_pos(er, ec);
                if board[ep] != 0 {
                    continue;
                }
                board[ep] = 1;
                let (bwd, fwd) = Self::black_run_extents(board, r, c, dr, dc);
                let forms_exact_five = 1 + bwd + fwd == 5;
                board[ep] = 0;
                if forms_exact_five && five_count < five_steps.len() {
                    five_steps[five_count] = step;
                    five_count += 1;
                }
            }
            let dir_fours = if five_count == 0 {
                0
            } else if five_count == 1 {
                1
            } else if five_count == 2 && (five_steps[1] - five_steps[0]).abs() == 5 {
                // Both ends complete the same Straight Four (`_BBBB_`).
                1
            } else {
                2
            };
            if dir_fours > 0 {
                has_four[dir] = true;
                total_fours += dir_fours;
                if total_fours >= 2 {
                    board[pos] = 0;
                    return true;
                }
            }
        }

        // 4. Recursive double-open-three (RIF Rule 9.3):
        let mut active_threes = 0u32;
        for dir in 0..4 {
            if has_four[dir] {
                continue;
            }
            let (dr, dc) = DIRS[dir];
            let mut dir_is_active_three = false;
            for step in -4..=4i32 {
                if step == 0 {
                    continue;
                }
                let qr = r + step * dr;
                let qc = c + step * dc;
                if !Self::in_bounds(qr, qc) {
                    continue;
                }
                let qp = Self::to_pos(qr, qc);
                if board[qp] != 0 {
                    continue;
                }
                board[qp] = 1;
                let (bwd, fwd) = Self::black_run_extents(board, r, c, dr, dc);
                let forms_straight_four = if 1 + bwd + fwd == 4 && step >= -bwd && step <= fwd {
                    let left1 = Self::cell_at_board(board, r - (bwd + 1) * dr, c - (bwd + 1) * dc);
                    let left2 = Self::cell_at_board(board, r - (bwd + 2) * dr, c - (bwd + 2) * dc);
                    let right1 =
                        Self::cell_at_board(board, r + (fwd + 1) * dr, c + (fwd + 1) * dc);
                    let right2 =
                        Self::cell_at_board(board, r + (fwd + 2) * dr, c + (fwd + 2) * dc);
                    let is_s4 = left1 == 0 && left2 != 1 && right1 == 0 && right2 != 1;
                    if is_s4 {
                        let wins_five_other_dir = (0..4).any(|odir| {
                            if odir == dir {
                                return false;
                            }
                            let (odr, odc) = DIRS[odir];
                            let (obwd, ofwd) = Self::black_run_extents(board, qr, qc, odr, odc);
                            1 + obwd + ofwd == 5
                        });
                        !wins_five_other_dir
                    } else {
                        false
                    }
                } else {
                    false
                };
                board[qp] = 0;

                if forms_straight_four && !Self::is_renju_forbidden_on_board(board, qp, depth + 1) {
                    dir_is_active_three = true;
                    break;
                }
            }
            if dir_is_active_three {
                active_threes += 1;
                if active_threes >= 2 {
                    board[pos] = 0;
                    return true;
                }
            }
        }

        board[pos] = 0;
        false
    }

    /// Korean Omok Black forbidden check (exact-5 override, overline >=6,
    /// double-three with unclipped 11-cell window `-5..=+5`).
    #[inline]
    fn compute_omok_black_forbidden(&self, pos: usize) -> bool {
        let geom = &CELL_GEOM15[pos];
        let mut has_overline = false;
        let mut wins11 = [(0u32, 0u32); 4];
        for dir in 0..4 {
            let lc = geom[dir];
            let li = lc.line_idx as usize;
            let (bwd, fwd) = run_extents_u16(self.lines_b[li], lc.bit);
            let len = 1 + bwd + fwd;
            if len == 5 {
                return false;
            }
            if len >= 6 {
                has_overline = true;
            }
            wins11[dir] = extract_window11(self.lines_b[li], self.lines_w[li], lc.valid, lc.bit);
        }
        if has_overline {
            return true;
        }

        let mut three_count = 0u32;
        for dir in 0..4 {
            let (b11, e11) = wins11[dir];
            if check_omok_open_three_bits(b11, e11) {
                three_count += 1;
                if three_count >= 2 {
                    return true;
                }
            }
        }
        false
    }

    /// Reference Omok 활삼 check on 11-cell array (pos at index 5, covering off = -5..=+5).
    #[cfg(test)]
    #[inline]
    fn check_omok_open_three(v: &[u8; 11]) -> bool {
        // Consecutive: _BBB_ → v[s]=0, v[s+1..=s+3]=1, v[s+4]=0, containing index 5
        for s in 2..=4usize {
            if v[s] == 0 && v[s + 1] == 1 && v[s + 2] == 1 && v[s + 3] == 1 && v[s + 4] == 0 {
                if v[s - 1] != 1 && v[s + 5] != 1 {
                    return true;
                }
            }
        }
        // Gap: _BB_B_ or _B_BB_, containing index 5, with unclipped outer guards v[s-1] & v[s+6]
        for s in 1..=4usize {
            if v[s] != 0 || v[s + 5] != 0 {
                continue;
            }
            if v[s - 1] == 1 || v[s + 6] == 1 {
                continue;
            }
            if v[s + 1] == 1 && v[s + 2] == 1 && v[s + 3] == 0 && v[s + 4] == 1 {
                if 5 == s + 1 || 5 == s + 2 || 5 == s + 4 {
                    return true;
                }
            }
            if v[s + 1] == 1 && v[s + 2] == 0 && v[s + 3] == 1 && v[s + 4] == 1 {
                if 5 == s + 1 || 5 == s + 3 || 5 == s + 4 {
                    return true;
                }
            }
        }
        false
    }

    /// Board as 0/1/2 encoding (for JSON protocol compatibility)
    #[cfg(test)]
    pub fn board_as_12(&self) -> &[u8; N2] {
        &self.board
    }
}

impl fmt::Display for Gomoku15 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "    ")?;
        for c in 0..N {
            write!(f, "{:2}", c)?;
        }
        writeln!(f)?;
        for r in 0..N {
            write!(f, "{:2}  ", r)?;
            for c in 0..N {
                let sym = match self.board[r * N + c] {
                    1 => " X",
                    2 => " O",
                    _ => " .",
                };
                write!(f, "{}", sym)?;
            }
            writeln!(f)?;
        }
        Ok(())
    }
}

// ─────────────────────────────────────────────
// § GameState 구현
// ─────────────────────────────────────────────

impl GameState for Gomoku15 {
    type Move = u16; // 0..224
    type Undo = Gomoku15Undo;

    fn initial() -> Self {
        Gomoku15::freestyle()
    }

    fn current_player(&self) -> i8 {
        self.side
    }

    fn model_ply169(&self) -> Option<u16> {
        Some(self.moves)
    }

    fn persistent_reply_wins(&self) -> Option<Vec<u16>> {
        // Exact five overrides black forbidden patterns in Omok. A stone
        // of the other colour elsewhere cannot change a contiguous run.
        // Scan all empty cells, including those forbidden to the mover.
        if self.is_terminal() || !matches!(self.rules, GomokuVariant::Freestyle | GomokuVariant::Omok) {
            return None;
        }
        let other = Self::side_to_val(-self.side);
        let mut wins = Vec::new();
        self.for_each_empty(|i| {
            if self.check_win_with_val(i, other) {
                wins.push(i as u16);
            }
        });
        Some(wins)
    }

    fn fast_legal_membership(&self, mv: u16) -> Option<bool> {
        let pos = mv as usize;
        Some(pos < N2 && !self.is_terminal() && self.board[pos] == 0
            && (!self.needs_forbidden_filter() || self.filtered_black_move_is_legal(pos)))
    }

    fn legal_moves(&self) -> Vec<u16> {
        if self.is_terminal() {
            return vec![];
        }
        let need_filter = self.needs_forbidden_filter();
        let mut moves = Vec::with_capacity(N2 - self.moves as usize);

        if need_filter {
            self.for_each_empty(|i| {
                if self.filtered_black_move_is_legal(i) {
                    moves.push(i as u16);
                }
            });
        } else {
            self.for_each_empty(|i| {
                moves.push(i as u16);
            });
        }
        moves
    }

    fn uniform_eval(&self, value: f32) -> EvalResult<u16> {
        if self.is_terminal() {
            return EvalResult {
                policy: Vec::new(),
                value,
            };
        }
        let need_filter = self.needs_forbidden_filter();
        let n_empty = N2 - self.moves as usize;
        let mut policy = Vec::with_capacity(n_empty);
        if need_filter {
            self.for_each_empty(|i| {
                if self.filtered_black_move_is_legal(i) {
                    policy.push((i as u16, 0.0));
                }
            });
            if !policy.is_empty() {
                let prior = 1.0 / policy.len() as f32;
                for entry in &mut policy {
                    entry.1 = prior;
                }
            }
        } else {
            let prior = if n_empty > 0 {
                1.0 / n_empty as f32
            } else {
                0.0
            };
            self.for_each_empty(|i| {
                policy.push((i as u16, prior));
            });
        }
        EvalResult { policy, value }
    }

    fn apply_move(&self, mv: u16) -> Self {
        let mut next = self.clone();
        let _undo = next.apply_move_mut_internal(mv);
        next
    }

    fn apply_move_in_place(&mut self, mv: u16) -> Gomoku15Undo {
        self.apply_move_mut_internal(mv)
    }

    fn apply_move_in_place_no_undo(&mut self, mv: u16) {
        let _ = self.apply_move_mut_internal(mv);
    }

    fn undo_move(&mut self, undo: Gomoku15Undo) {
        let moved_side = -self.side;
        let pos = undo.pos as usize;
        {
            let z = &*ZOB15;
            self.hash ^= z.piece_hash(moved_side, pos);
            self.hash ^= z.side;
        }
        self.side = moved_side;
        self.moves = self.moves.saturating_sub(1);
        self.board[pos] = 0;
        self.occupied[self.moves as usize] = 0;
        self.empty_bits[pos >> 6] |= 1u64 << (pos & 63);
        let geom = &CELL_GEOM15[pos];
        if moved_side > 0 {
            for lc in geom {
                self.lines_b[lc.line_idx as usize] &= !(1u16 << lc.bit);
            }
        } else {
            for lc in geom {
                self.lines_w[lc.line_idx as usize] &= !(1u16 << lc.bit);
            }
        }
        self.winner = undo.prev_winner;
        self.last_mv = undo.prev_last_mv;
        self.recent_move_len = undo.prev_recent_move_len;
        self.recent_moves = undo.prev_recent_moves;
        self.near_black = undo.prev_near_black;
    }

    fn uses_reusable_select_scratch() -> bool {
        true
    }

    fn can_skip_sorted_policy_resort() -> bool {
        true
    }

    fn is_terminal(&self) -> bool {
        self.winner != 0 || self.moves as usize >= self.move_limit()
    }

    /// negamax convention: current_player 관점
    fn outcome(&self) -> f32 {
        if self.winner == self.side {
            1.0
        } else if self.winner != 0 {
            -1.0
        } else {
            0.0
        }
    }

    fn hash(&self) -> u64 {
        self.hash
    }

    fn tt_hash(&self) -> u64 {
        let tag = ((self.rules as u64) << 1)
            | u64::from(self.rules == GomokuVariant::Renju && self.moves >= 200);
        crate::game::tt_combine(self.hash, tag)
    }

    fn num_actions(&self) -> usize {
        N2
    }

    fn move_to_idx(&self, mv: u16) -> usize {
        mv as usize
    }

    fn idx_to_move(&self, idx: usize) -> Option<u16> {
        u16::try_from(idx)
            .ok()
            .filter(|&mv| self.fast_legal_membership(mv) == Some(true))
    }

    /// NN 입력 feature planes (AlphaZero-style: [17, 15, 15])
    ///   planes 0-1:   현재(t=0) 내 돌, 상대 돌
    ///   planes 2-3:   t=1 (1수 전) 내 돌, 상대 돌
    ///   ...
    ///   planes 14-15: t=7 (7수 전) 내 돌, 상대 돌
    ///   plane 16:     현재 플레이어 색상 (black=1, white=0)
    fn encode_planes_into(&self, out: &mut Vec<f32>) {
        let total_planes = GOMOKU15_HISTORY_LEN * 2 + 1; // 17
        let my_val = Self::side_to_val(self.side);
        GOMOKU15_FEATURE_SCRATCH.with(|scratch| {
            let mut scratch = scratch.borrow_mut();
            let total = total_planes * N2;
            let color_base = (total_planes - 1) * N2;
            if out.len() != total {
                out.clear();
                out.resize(total, 0.0);
                scratch.touched.clear();
                scratch.color_plane_active = false;
            } else if out.as_ptr() as usize != scratch.last_out_ptr {
                out.fill(0.0);
                scratch.touched.clear();
                scratch.color_plane_active = false;
            } else {
                let touched_len =
                    scratch.touched.len() + if scratch.color_plane_active { N2 } else { 0 };
                if touched_len * 2 >= total {
                    out.fill(0.0);
                    scratch.touched.clear();
                    scratch.color_plane_active = false;
                } else {
                    for &idx in &scratch.touched {
                        out[idx as usize] = 0.0;
                    }
                    scratch.touched.clear();
                    if scratch.color_plane_active {
                        out[color_base..color_base + N2].fill(0.0);
                        scratch.color_plane_active = false;
                    }
                }
            }
            scratch.last_out_ptr = out.as_ptr() as usize;

            let recent_epoch = scratch.next_recent_epoch();
            for (rank, &mv) in self.recent_moves[..self.recent_move_len as usize]
                .iter()
                .rev()
                .enumerate()
            {
                let pos = mv as usize;
                scratch.recent_epoch[pos] = recent_epoch;
                scratch.recent_rank[pos] = (rank + 1) as u8;
            }

            for &pos in &self.occupied[..self.moves as usize] {
                let i = pos as usize;
                let v = self.board[i];
                let plane_offset = if v == my_val { 0 } else { N2 };
                let active_steps = match (scratch.recent_epoch[i] == recent_epoch)
                    .then_some(scratch.recent_rank[i])
                {
                    Some(rank) => rank as usize,
                    None => GOMOKU15_HISTORY_LEN,
                };
                for t in 0..active_steps {
                    let idx = t * 2 * N2 + plane_offset + i;
                    out[idx] = 1.0;
                    scratch.touched.push(idx as u16);
                }
            }

            if self.side > 0 {
                out[color_base..color_base + N2].fill(1.0);
                scratch.color_plane_active = true;
            }
        });
    }

    fn board_state_record(&self) -> Vec<i64> {
        self.board.iter().map(|&v| v as i64).collect()
    }

    /// [OPT] O(1) win check — no clone
    fn is_winning_move(&self, mv: u16) -> bool {
        let val = Self::side_to_val(self.side);
        self.would_win(mv as usize, val)
    }

    /// [OPT] Random legal move without Vec allocation, preserving exact ascending-order indexing.
    fn random_legal_move(&self, rand_idx: usize) -> Option<u16> {
        if self.is_terminal() {
            return None;
        }
        let need_filter = self.needs_forbidden_filter();

        let n_empty = N2 - self.moves as usize;
        if n_empty == 0 {
            return None;
        }

        if !need_filter {
            let mut target = rand_idx % n_empty;
            for (wi, &word) in self.empty_bits.iter().enumerate() {
                let cnt = word.count_ones() as usize;
                if target < cnt {
                    let mut w = word;
                    for _ in 0..target {
                        w &= w - 1;
                    }
                    return Some(((wi << 6) + w.trailing_zeros() as usize) as u16);
                }
                target -= cnt;
            }
            None
        } else {
            // Single pass into stack array cuts forbidden checks in half.
            let mut leg = [0u16; N2];
            let mut n = 0usize;
            self.for_each_empty(|i| {
                if self.filtered_black_move_is_legal(i) {
                    leg[n] = i as u16;
                    n += 1;
                }
            });
            if n == 0 {
                None
            } else {
                Some(leg[rand_idx % n])
            }
        }
    }

    fn legal_move_count(&self) -> usize {
        if self.is_terminal() {
            return 0;
        }
        let need_filter = self.needs_forbidden_filter();

        if !need_filter {
            N2 - self.moves as usize
        } else {
            let mut count = 0usize;
            self.for_each_empty(|i| {
                if self.filtered_black_move_is_legal(i) {
                    count += 1;
                }
            });
            count
        }
    }
}

// ─────────────────────────────────────────────
// § MctsConfig 프리셋
// ─────────────────────────────────────────────

use crate::mcts::gvoc::GvocConfig;
use crate::mcts::quartz::QuartzConfig;
use crate::mcts::{MctsConfig, PwConfig};

/// Gomoku 15×15 QUARTZ 프리셋.
///
/// v0.9.2 실험 결론 반영:
/// - PenaltyMode::Legacy, prior_refresh_rate: 0.0
/// - PW: α=2.0, β=0.5 → k(N) = 2√N
/// - GVOC: max_visible=64 (Omok 금수로 합법수 < 225)
/// - σ₀ = 0.3 (binary rollout 기준, NN 사용 시 재캘리브레이션 필요)
pub fn gomoku15_quartz(variant: GomokuVariant) -> MctsConfig {
    let gvoc_max = match variant {
        GomokuVariant::Omok | GomokuVariant::Renju => 64,
        GomokuVariant::Freestyle | GomokuVariant::Standard | GomokuVariant::Caro => 80,
    };

    MctsConfig::evaluation_with_pw(2.0, PwConfig::new(2.0, 0.5))
        .with_quartz(QuartzConfig {
            sigma_0: 0.3,
            min_visits: 30,
            check_interval: 50,
            ..Default::default()
        })
        .with_gvoc(GvocConfig {
            expand_thresh: 0.01,
            contract_thresh: 0.001,
            expand_delta: 2,
            max_visible: gvoc_max,
            min_visible: 1,
            score_interval: 50,
        })
}

/// Gomoku 15×15 QUARTZ 프리셋 — 시간 제한 모드.
pub fn gomoku15_quartz_timed(variant: GomokuVariant, budget_ms: u64) -> MctsConfig {
    let mut cfg = gomoku15_quartz(variant);
    if let Some(ref mut q) = cfg.quartz {
        q.ctm_budget_ms = budget_ms;
    }
    cfg
}

// ─────────────────────────────────────────────
// § 테스트
// ─────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::games::{Gomoku, TicTacToe};
    use std::hint::black_box;
    use std::time::Instant;

    fn bench_loops(default: usize) -> usize {
        std::env::var("GAME_BENCH_LOOPS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(default)
    }

    // ── Helpers ──

    fn make(variant: GomokuVariant, moves: &[(usize, usize)]) -> Gomoku15 {
        let mut s = Gomoku15::new(variant);
        for &(r, c) in moves {
            s = s.apply_move((r * N + c) as u16);
        }
        s
    }

    fn std(moves: &[(usize, usize)]) -> Gomoku15 {
        make(GomokuVariant::Standard, moves)
    }

    fn free(moves: &[(usize, usize)]) -> Gomoku15 {
        make(GomokuVariant::Freestyle, moves)
    }

    fn omok(moves: &[(usize, usize)]) -> Gomoku15 {
        make(GomokuVariant::Omok, moves)
    }

    fn a(r: usize, c: usize) -> u16 {
        (r * N + c) as u16
    }

    fn encode_planes_reference(state: &Gomoku15) -> Vec<f32> {
        let total_planes = GOMOKU15_HISTORY_LEN * 2 + 1;
        let mut out = vec![0.0; total_planes * N2];
        let my_val = Gomoku15::side_to_val(state.side);
        let mut recent_rank = [0u8; N2];
        for (rank, &mv) in state.recent_moves[..state.recent_move_len as usize]
            .iter()
            .rev()
            .enumerate()
        {
            recent_rank[mv as usize] = (rank + 1) as u8;
        }
        for (i, &v) in state.board.iter().enumerate() {
            if v == 0 {
                continue;
            }
            let plane_offset = if v == my_val { 0 } else { N2 };
            let active_steps = match recent_rank[i] {
                0 => GOMOKU15_HISTORY_LEN,
                rank => rank as usize,
            };
            for t in 0..active_steps {
                out[t * 2 * N2 + plane_offset + i] = 1.0;
            }
        }
        if state.side > 0 {
            let color_base = (total_planes - 1) * N2;
            out[color_base..color_base + N2].fill(1.0);
        }
        out
    }

    fn assert_occupied_matches_board(state: &Gomoku15) {
        let occupied_len = state.moves as usize;
        let board_count = state.board.iter().filter(|&&v| v != 0).count();
        assert_eq!(
            occupied_len, board_count,
            "occupied prefix length must match stone count"
        );

        let mut seen = [false; N2];
        for &pos in &state.occupied[..occupied_len] {
            let pos = pos as usize;
            assert_ne!(state.board[pos], 0, "occupied entries must point to stones");
            assert!(!seen[pos], "occupied entries must not duplicate positions");
            seen[pos] = true;
        }
        for (idx, &cell) in state.board.iter().enumerate() {
            assert_eq!(
                seen[idx],
                cell != 0,
                "occupied prefix must cover exactly all stones"
            );
        }
    }

    // ══════════════════════════════════════════
    // C++ adversarial_gomoku.cpp 포팅 (20개)
    // ══════════════════════════════════════════

    // TEST 1: Standard — exact 5 wins (horizontal)
    #[test]
    fn test_standard_five_horizontal() {
        // Black: (7,5)(7,6)(7,7)(7,8)(7,9)
        // White: (0,0)(0,1)(0,2)(0,3)
        let s = std(&[
            (7, 5),
            (0, 0),
            (7, 6),
            (0, 1),
            (7, 7),
            (0, 2),
            (7, 8),
            (0, 3),
            (7, 9),
        ]);
        assert!(s.is_terminal(), "Black should win with 5-in-a-row");
        assert_eq!(s.winner, 1, "Black wins");
    }

    // TEST 2: Freestyle — 6+ in a row also wins
    #[test]
    fn test_freestyle_overline_wins_legacy_path() {
        // Black places in row 7: cols 0,1,2,3,5 then fills gap at 4 -> 6-in-a-row
        let s = free(&[
            (7, 0),
            (0, 0),
            (7, 1),
            (1, 14),
            (7, 2),
            (2, 0),
            (7, 3),
            (3, 14),
            (7, 5),
            (4, 0),
            (7, 4),
        ]);
        assert!(s.is_terminal());
        assert_eq!(s.winner, 1, "6-in-a-row should win in Freestyle");
    }

    // TEST 3: All 4 directions
    #[test]
    fn test_all_directions_vertical() {
        let s = std(&[
            (3, 7),
            (0, 0),
            (4, 7),
            (0, 1),
            (5, 7),
            (0, 2),
            (6, 7),
            (0, 3),
            (7, 7),
        ]);
        assert!(s.is_terminal());
        assert_eq!(s.winner, 1);
    }

    #[test]
    fn test_all_directions_diagonal_dr() {
        let s = std(&[
            (3, 3),
            (0, 0),
            (4, 4),
            (0, 1),
            (5, 5),
            (0, 2),
            (6, 6),
            (0, 3),
            (7, 7),
        ]);
        assert!(s.is_terminal());
        assert_eq!(s.winner, 1);
    }

    #[test]
    fn test_all_directions_diagonal_ur() {
        let s = std(&[
            (7, 3),
            (0, 0),
            (6, 4),
            (0, 1),
            (5, 5),
            (0, 2),
            (4, 6),
            (0, 3),
            (3, 7),
        ]);
        assert!(s.is_terminal());
        assert_eq!(s.winner, 1);
    }

    // TEST 4: White wins
    #[test]
    fn test_white_wins() {
        // Black spreads out, White lines up
        let s = std(&[
            (0, 0),
            (7, 5),
            (2, 14),
            (7, 6),
            (4, 0),
            (7, 7),
            (6, 14),
            (7, 8),
            (14, 7),
            (7, 9),
        ]);
        assert!(s.is_terminal());
        assert_eq!(s.winner, -1, "White should win");
    }

    // TEST 5: White 6+ also wins in Freestyle
    #[test]
    fn test_white_freestyle_overline_wins() {
        let s = free(&[
            (0, 0),
            (8, 0),
            (2, 14),
            (8, 1),
            (4, 0),
            (8, 2),
            (6, 14),
            (8, 3),
            (14, 7),
            (8, 5),
            (12, 12),
            (8, 4),
        ]);
        assert!(s.is_terminal());
        assert_eq!(s.winner, -1);
    }

    // TEST 6: Omok — double-three forbidden
    #[test]
    fn test_omok_double_three_forbidden() {
        // Two threes intersecting at (7,7)
        // B: (7,6),(7,8) horizontal + (6,7),(8,7) vertical
        let s = omok(&[
            (7, 6),
            (0, 0),
            (7, 8),
            (0, 1),
            (6, 7),
            (0, 2),
            (8, 7),
            (0, 3),
        ]);
        // (7,7) should be forbidden for black
        assert!(
            s.is_forbidden(7 * N + 7),
            "Double-three at (7,7) should be forbidden"
        );
        let moves = s.legal_moves();
        assert!(
            !moves.contains(&a(7, 7)),
            "(7,7) should not be in legal moves"
        );
    }

    // TEST 7: Omok — single three OK
    #[test]
    fn test_omok_single_three_ok() {
        let s = omok(&[(7, 6), (0, 0), (7, 8), (0, 1)]);
        // (7,7) only forms one three — should be legal
        assert!(!s.is_forbidden(7 * N + 7));
        let moves = s.legal_moves();
        assert!(moves.contains(&a(7, 7)));
    }

    // TEST 8: Omok — gap-three double
    #[test]
    fn test_omok_gap_three_double() {
        // Horizontal gap three at (7,7): B at (7,5),(7,8) → _B(5)_B(7)B(8)_
        // Vertical gap three at (7,7): B at (5,7),(8,7) → _B(5)_B(7)B(8)_
        let s = omok(&[
            (7, 5),
            (0, 0),
            (7, 8),
            (0, 1),
            (5, 7),
            (0, 2),
            (8, 7),
            (0, 3),
        ]);
        assert!(
            s.is_forbidden(7 * N + 7),
            "Double gap-three at (7,7) should be forbidden"
        );
    }

    // TEST 9: Omok — overline forbidden for Black
    #[test]
    fn test_omok_overline_forbidden() {
        // B: row 7, cols 0,1,2,3,5 → gap at 4 → would make 6-in-a-row
        let s = omok(&[
            (7, 0),
            (0, 0),
            (7, 1),
            (1, 14),
            (7, 2),
            (2, 0),
            (7, 3),
            (3, 14),
            (7, 5),
            (4, 0),
        ]);
        let fill = a(7, 4);
        assert!(
            s.is_forbidden(fill as usize),
            "Omok overline should be forbidden"
        );
    }

    // TEST 10: Draw detection (not terminal at start)
    #[test]
    fn test_draw_not_terminal_at_start() {
        let s = Gomoku15::standard();
        assert!(!s.is_terminal());
        assert_eq!(s.outcome(), 0.0);
    }

    // TEST 11-13: Edge/corner wins
    #[test]
    fn test_edge_bottom() {
        let s = std(&[
            (14, 0),
            (0, 0),
            (14, 1),
            (0, 1),
            (14, 2),
            (0, 2),
            (14, 3),
            (0, 3),
            (14, 4),
        ]);
        assert!(s.is_terminal());
        assert_eq!(s.winner, 1);
    }

    #[test]
    fn test_edge_right() {
        let s = std(&[
            (0, 14),
            (0, 0),
            (1, 14),
            (1, 0),
            (2, 14),
            (2, 0),
            (3, 14),
            (3, 0),
            (4, 14),
        ]);
        assert!(s.is_terminal());
        assert_eq!(s.winner, 1);
    }

    #[test]
    fn test_corner_diagonal() {
        let s = std(&[
            (0, 0),
            (14, 0),
            (1, 1),
            (14, 1),
            (2, 2),
            (14, 2),
            (3, 3),
            (14, 3),
            (4, 4),
        ]);
        assert!(s.is_terminal());
        assert_eq!(s.winner, 1);
    }

    // ══════════════════════════════════════════
    // 추가 테스트 (30+)
    // ══════════════════════════════════════════

    #[test]
    fn test_initial_state() {
        let s = Gomoku15::standard();
        assert_eq!(s.legal_moves().len(), 225);
        assert_eq!(s.current_player(), 1);
        assert!(!s.is_terminal());
    }

    #[test]
    fn test_apply_move_pure() {
        let s = Gomoku15::standard();
        let s2 = s.apply_move(112); // center
        assert_eq!(s.board[112], 0, "original should be unchanged");
        assert_eq!(s2.board[112], 1);
        assert_eq!(s2.current_player(), -1);
    }

    #[test]
    fn test_apply_move_in_place_roundtrip_matches_pure() {
        let mut s = Gomoku15::renju();
        for mv in [112u16, 0, 113, 1, 114, 2, 115] {
            let before = s.clone();
            let pure = s.apply_move(mv);
            let undo = s.apply_move_in_place(mv);
            assert_eq!(s.board, pure.board);
            assert_eq!(s.hash, pure.hash);
            assert_eq!(s.side, pure.side);
            assert_eq!(s.moves, pure.moves);
            assert_eq!(s.winner, pure.winner);
            assert_eq!(s.near_black, pure.near_black);
            assert_eq!(s.recent_moves, pure.recent_moves);
            s.undo_move(undo);
            assert_eq!(s.board, before.board);
            assert_eq!(s.hash, before.hash);
            assert_eq!(s.side, before.side);
            assert_eq!(s.moves, before.moves);
            assert_eq!(s.winner, before.winner);
            assert_eq!(s.last_mv, before.last_mv);
            assert_eq!(s.near_black, before.near_black);
            assert_eq!(s.recent_moves, before.recent_moves);
            s = pure;
        }
    }

    #[test]
    fn test_four_no_win() {
        let s = std(&[(7, 3), (0, 0), (7, 4), (0, 1), (7, 5), (0, 2), (7, 6)]);
        assert!(!s.is_terminal(), "4-in-a-row should NOT win");
    }

    #[test]
    fn test_hash_transposition() {
        let mut a = Gomoku15::standard();
        for mv in [7 * N + 7, 0, 7 * N + 8, 1] {
            a = a.apply_move(mv as u16);
        }

        let mut b = Gomoku15::standard();
        for mv in [7 * N + 8, 1, 7 * N + 7, 0] {
            b = b.apply_move(mv as u16);
        }

        assert_eq!(a.hash(), b.hash(), "transposition hash should match");
    }

    #[test]
    fn test_encode_planes() {
        let s = std(&[(7, 7), (0, 0)]); // B at center, W at corner
        let planes = s.encode_planes();
        assert_eq!(planes.len(), 17 * 225);
        // current player is now black (after 2 moves)
        assert_eq!(planes[7 * 15 + 7], 1.0); // plane 0: black's piece
        assert_eq!(planes[225 + 0], 1.0); // plane 1: white's piece
    }

    #[test]
    fn test_is_winning_move() {
        let s = std(&[
            (0, 0),
            (1, 0),
            (0, 1),
            (1, 1),
            (0, 2),
            (1, 2),
            (0, 3),
            (1, 3),
        ]);
        assert!(s.is_winning_move(a(0, 4)), "placing at (0,4) should win");
        assert!(!s.is_winning_move(a(2, 0)), "(2,0) should not win");
    }

    #[test]
    fn test_omok_white_no_restrictions() {
        // White can make 6+ in Omok (no restrictions for white)
        let s = omok(&[
            (14, 0),
            (8, 0),
            (14, 2),
            (8, 1),
            (14, 4),
            (8, 2),
            (14, 6),
            (8, 3),
            (12, 0),
            (8, 5),
            (12, 2),
            (8, 4),
        ]);
        assert!(s.is_terminal());
        assert_eq!(s.winner, -1, "White's 6-in-a-row should win in Omok");
    }

    #[test]
    fn test_omok_exactly_five_wins() {
        // Black makes exactly 5 — should win even in Omok
        let s = omok(&[
            (7, 5),
            (0, 0),
            (7, 6),
            (0, 1),
            (7, 7),
            (0, 2),
            (7, 8),
            (0, 3),
            (7, 9),
        ]);
        assert!(s.is_terminal());
        assert_eq!(s.winner, 1);
    }

    #[test]
    fn test_omok_winning_move_overrides_forbidden() {
        // If placing creates exactly 5, it should be legal even if it would also
        // create other patterns (like double-three). The 5-in-a-row takes precedence.
        // Set up: B has 4 in a row at (7,5)(7,6)(7,7)(7,8), placing at (7,9) makes 5
        let s = omok(&[
            (7, 5),
            (0, 0),
            (7, 6),
            (0, 1),
            (7, 7),
            (0, 2),
            (7, 8),
            (0, 3),
        ]);
        // (7,9) would complete exactly 5 — should NOT be forbidden
        assert!(!s.is_forbidden(7 * N + 9));
    }

    #[test]
    fn fast_membership_matches_enumeration_across_variants() {
        use GomokuVariant::*;
        for variant in [Freestyle, Standard, Caro, Omok, Renju] {
            for line in [
                &[109, 110, 0, 111, 2, 112, 4, 113, 1, 114][..],
                &[111, 0, 113, 1, 97, 2, 127, 3][..],
            ] {
                let mut s = Gomoku15::new(variant);
                for i in 0..=line.len() {
                    let legal = s.legal_moves();
                    for m in (0..=225u16).chain([u16::MAX]) {
                        assert_eq!(s.fast_legal_membership(m), Some(legal.contains(&m)));
                    }
                    if let Some(&m) = line.get(i) {
                        assert!(legal.contains(&m));
                        s.apply_move_in_place_no_undo(m);
                    }
                }
                if line.len() == 10 {
                    assert!(s.is_terminal());
                } else if matches!(variant, Omok | Renju) {
                    assert_eq!(s.fast_legal_membership(112), Some(false));
                }
            }
        }
    }

    #[test]
    fn test_legal_move_count_matches() {
        let s = std(&[(7, 7), (0, 0), (7, 8)]);
        assert_eq!(s.legal_moves().len(), s.legal_move_count());
    }

    #[test]
    fn test_move_to_idx_roundtrip() {
        let s = Gomoku15::standard();
        for i in 0..225u16 {
            let idx = s.move_to_idx(i);
            let mv = s.idx_to_move(idx).unwrap();
            assert_eq!(mv, i);
        }
    }

    #[test]
    fn test_num_actions() {
        let s = Gomoku15::standard();
        assert_eq!(s.num_actions(), 225);
    }

    #[test]
    fn test_negamax_convention() {
        // After black wins, it's white's turn, outcome should be -1.0 (white lost)
        let s = std(&[
            (7, 5),
            (0, 0),
            (7, 6),
            (0, 1),
            (7, 7),
            (0, 2),
            (7, 8),
            (0, 3),
            (7, 9),
        ]);
        assert_eq!(s.current_player(), -1);
        assert_eq!(s.outcome(), -1.0, "white's perspective: lost");
    }

    #[test]
    fn test_variant_preserved_after_apply() {
        let s = Gomoku15::omok();
        let s2 = s.apply_move(0);
        assert_eq!(s2.rules, GomokuVariant::Omok);
    }

    // ── Omok: more edge cases ──

    #[test]
    fn test_omok_overline_not_forbidden_for_white() {
        // White should be able to make 6+ in Omok
        // Set up so it's white's turn and white has 5 stones in a row
        let s = omok(&[
            (14, 0),
            (8, 0),
            (14, 2),
            (8, 1),
            (14, 4),
            (8, 2),
            (14, 6),
            (8, 3),
            (12, 0),
            (8, 5),
        ]);
        // White to play at (8,4) would make 6-in-a-row — should be legal
        assert!(
            !s.is_forbidden(8 * N + 4),
            "White should have no forbidden moves"
        );
    }

    #[test]
    fn test_omok_three_not_open_if_blocked() {
        // If one end of a three is blocked by white, it's not an "open" three
        // B at (7,6),(7,7) with W at (7,5) → (7,8) would be _BB?_ but one end blocked
        let s = omok(&[
            (7, 6),
            (7, 5), // B at (7,6), W at (7,5) — blocks one end
            (7, 7),
            (0, 0), // B at (7,7)
            (6, 7),
            (0, 1), // B at (6,7) — vertical
            (8, 7),
            (0, 2), // B at (8,7) — vertical
        ]);
        // (7,8) creates horizontal _BB(8)_ but one end blocked by W
        // and vertical three. Only one open three (vertical), not double-three.
        // Actually: horizontal direction from (7,8): W(7,5) B(7,6) B(7,7) B(7,8) ?
        // That's not _BBB_ pattern since W is at (7,5). The window would be W,B,B,B,? — not open.
        // So only vertical is open three → single three → legal
        assert!(!s.is_forbidden(7 * N + 8));
    }

    // ── MCTS integration ──

    #[test]
    fn test_mcts_integration_standard() {
        use crate::mcts::eval::UniformEval;
        use crate::mcts::search::FixedIterations;
        use crate::mcts::{MctsConfig, MctsEngine};
        use std::sync::Arc;

        let state = Gomoku15::standard();
        let eval: Arc<dyn crate::game::Evaluator<Gomoku15> + Send + Sync> = Arc::new(UniformEval);
        let config = MctsConfig::evaluation(2.0);
        let engine = MctsEngine::new(state, eval, config);
        engine.run(&mut FixedIterations::new(100));

        let best = engine.best_move();
        assert!(best.is_some());
        let mv = best.unwrap();
        assert!(mv < 225);
    }

    #[test]
    fn test_mcts_integration_omok() {
        use crate::mcts::eval::UniformEval;
        use crate::mcts::search::FixedIterations;
        use crate::mcts::{MctsConfig, MctsEngine};
        use std::sync::Arc;

        let state = Gomoku15::omok();
        let eval: Arc<dyn crate::game::Evaluator<Gomoku15> + Send + Sync> = Arc::new(UniformEval);
        let config = MctsConfig::evaluation(2.0);
        let engine = MctsEngine::new(state, eval, config);
        engine.run(&mut FixedIterations::new(100));

        let best = engine.best_move();
        assert!(best.is_some());
    }

    #[test]
    fn test_quartz_integration() {
        use crate::mcts::eval::UniformEval;
        use crate::mcts::quartz::{QuartzConfig, QuartzController};
        use crate::mcts::{MctsConfig, MctsEngine};
        use std::sync::Arc;

        let state = Gomoku15::standard();
        let eval: Arc<dyn crate::game::Evaluator<Gomoku15> + Send + Sync> = Arc::new(UniformEval);
        let qcfg = QuartzConfig::default();
        let config = MctsConfig::evaluation(2.0).with_quartz(qcfg.clone());
        let engine = MctsEngine::new(state, eval, config);

        let mut ctrl = QuartzController::new(200, qcfg);
        let stats = engine.run_quartz(&mut ctrl);

        assert!(stats.iterations > 0);
        assert!(engine.best_move().is_some());
    }

    #[test]
    fn test_gomoku15_quartz_preset() {
        use super::gomoku15_quartz;
        use crate::mcts::eval::UniformEval;
        use crate::mcts::quartz::QuartzController;
        use crate::mcts::MctsEngine;
        use std::sync::Arc;

        for variant in [
            GomokuVariant::Standard,
            GomokuVariant::Omok,
            GomokuVariant::Renju,
        ] {
            let state = Gomoku15::new(variant);
            let eval: Arc<dyn crate::game::Evaluator<Gomoku15> + Send + Sync> =
                Arc::new(UniformEval);
            let config = gomoku15_quartz(variant);
            let qcfg = config.quartz.clone().unwrap();
            let engine = MctsEngine::new(state, eval, config);

            let mut ctrl = QuartzController::new(100, qcfg);
            let stats = engine.run_quartz(&mut ctrl);
            assert!(stats.iterations > 0, "preset {:?} should run", variant);
        }
    }

    // ── Concurrent safety: Gomoku15 is Send + Sync ──
    #[test]
    fn test_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Gomoku15>();
    }

    // ══════════════════════════════════════════
    // RENJU 테스트 (렌주 = 장목 + 쌍삼 + 쌍사 금지)
    // ══════════════════════════════════════════

    fn renju(moves: &[(usize, usize)]) -> Gomoku15 {
        make(GomokuVariant::Renju, moves)
    }

    // ── Renju: 장목(overline) 금지 ──

    #[test]
    fn test_renju_overline_forbidden() {
        // B: row 7, cols 0,1,2,3,5 → gap at 4 → would make 6-in-a-row
        let s = renju(&[
            (7, 0),
            (0, 0),
            (7, 1),
            (1, 14),
            (7, 2),
            (2, 0),
            (7, 3),
            (3, 14),
            (7, 5),
            (4, 0),
        ]);
        assert!(
            s.is_forbidden(7 * N + 4),
            "Renju overline should be forbidden"
        );
    }

    #[test]
    fn test_renju_overline_not_forbidden_for_white() {
        // White has no restrictions in Renju
        let s = renju(&[
            (14, 0),
            (8, 0),
            (14, 2),
            (8, 1),
            (14, 4),
            (8, 2),
            (14, 6),
            (8, 3),
            (12, 0),
            (8, 5),
        ]);
        // White to play, (8,4) makes 6-in-a-row — should be legal
        assert!(!s.is_forbidden(8 * N + 4));
    }

    // ── Renju: 쌍삼(double-three) 금지 ──

    #[test]
    fn test_renju_double_three_forbidden() {
        // Same as Omok: intersecting horizontal + vertical threes at (7,7)
        let s = renju(&[
            (7, 6),
            (0, 0),
            (7, 8),
            (0, 1),
            (6, 7),
            (0, 2),
            (8, 7),
            (0, 3),
        ]);
        assert!(
            s.is_forbidden(7 * N + 7),
            "Renju double-three should be forbidden"
        );
    }

    #[test]
    fn test_renju_single_three_ok() {
        let s = renju(&[(7, 6), (0, 0), (7, 8), (0, 1)]);
        assert!(!s.is_forbidden(7 * N + 7), "Single three is OK in Renju");
    }

    // ── Renju: 쌍사(double-four) 금지 ──

    #[test]
    fn test_renju_double_four_straight_x_straight() {
        // Black has two groups of 3 meeting at pos, each becoming a straight four.
        //
        // Horizontal: B at (7,4),(7,5),(7,6) → placing (7,7) → BBBB with gap at (7,8)
        // Vertical:   B at (4,7),(5,7),(6,7) → placing (7,7) → BBBB with gap at (8,7)
        //
        // Both become straight fours → double-four → forbidden
        let s = renju(&[
            (7, 4),
            (0, 0),
            (7, 5),
            (0, 2),
            (7, 6),
            (0, 4), // horizontal: 3 in a row
            (4, 7),
            (0, 6),
            (5, 7),
            (0, 8),
            (6, 7),
            (0, 10), // vertical: 3 in a row
        ]);
        assert!(
            s.is_forbidden(7 * N + 7),
            "Renju double-four (straight×straight) should be forbidden"
        );
    }

    #[test]
    fn test_renju_double_four_broken() {
        // Black forms two broken fours crossing at pos.
        //
        // Horizontal broken four: B at (7,4),(7,5),(7,8) — placing (7,7) → BBx_BB pattern
        //   wait, let me think more carefully...
        //
        // Horizontal: B at (7,5),(7,6),(7,8) → placing (7,7) makes BB_B? No:
        //   (7,5)=B, (7,6)=B, (7,7)=B(new), (7,8)=B → that's actually 4 consecutive (BBBB)
        //   That's a straight four, not broken.
        //
        // For a true broken four: B at (7,4),(7,5),(7,8) → placing (7,7):
        //   (7,4)=B, (7,5)=B, (7,6)=empty, (7,7)=B(new), (7,8)=B → BB_BB
        //   5-cell window [4..8]: B,B,_,B,B → 4 blacks, 1 empty at (7,6) → broken four!
        //
        // Vertical broken four: B at (4,7),(5,7),(8,7) → placing (7,7):
        //   (4,7)=B, (5,7)=B, (6,7)=empty, (7,7)=B(new), (8,7)=B → BB_BB
        //   → broken four with gap at (6,7)
        let s = renju(&[
            (7, 4),
            (0, 0),
            (7, 5),
            (0, 2),
            (7, 8),
            (0, 4), // horizontal broken
            (4, 7),
            (0, 6),
            (5, 7),
            (0, 8),
            (8, 7),
            (0, 10), // vertical broken
        ]);
        assert!(
            s.is_forbidden(7 * N + 7),
            "Renju double-four (broken×broken) should be forbidden"
        );
    }

    #[test]
    fn test_renju_double_four_straight_x_broken() {
        // Horizontal straight four: B at (7,5),(7,6),(7,8) → (7,7) makes BBBB (consecutive 4)
        // Diagonal broken four: B at (5,5),(6,6),(9,9) → (7,7) makes B,B,B(new),_,_,B → not a four
        //
        // Better setup:
        // Horizontal: B at (7,4),(7,5),(7,6) → (7,7) makes BBBB_ = straight four
        // Vertical broken: B at (4,7),(5,7),(8,7) → (7,7) makes BB_BB with gap at (6,7) = broken four
        let s = renju(&[
            (7, 4),
            (0, 0),
            (7, 5),
            (0, 2),
            (7, 6),
            (0, 4), // horizontal straight
            (4, 7),
            (0, 6),
            (5, 7),
            (0, 8),
            (8, 7),
            (0, 10), // vertical broken four
        ]);
        assert!(
            s.is_forbidden(7 * N + 7),
            "Renju double-four (straight×broken) should be forbidden"
        );
    }

    #[test]
    fn test_renju_single_four_ok() {
        // Only one four in one direction → not forbidden
        // B at (7,4),(7,5),(7,6) → (7,7) makes straight four BBBB
        let s = renju(&[(7, 4), (0, 0), (7, 5), (0, 1), (7, 6), (0, 2)]);
        assert!(!s.is_forbidden(7 * N + 7), "Single four is OK in Renju");
    }

    #[test]
    fn test_renju_single_broken_four_ok() {
        // B at (7,4),(7,5),(7,8) → (7,7) makes BB_BB = one broken four → OK
        let s = renju(&[(7, 4), (0, 0), (7, 5), (0, 1), (7, 8), (0, 2)]);
        assert!(
            !s.is_forbidden(7 * N + 7),
            "Single broken four is OK in Renju"
        );
    }

    // ── Renju: 5목 완성이 금수를 면제 ──

    #[test]
    fn test_renju_five_overrides_double_four() {
        // Even if placing creates double-four, if it also makes exactly 5 → legal (winning move)
        // B at (7,3),(7,4),(7,5),(7,6) → (7,7) makes 5-in-a-row → winning, not forbidden
        // Even if vertical also makes a four.
        let s = renju(&[
            (7, 3),
            (0, 0),
            (7, 4),
            (0, 2),
            (7, 5),
            (0, 4),
            (7, 6),
            (0, 6),
            (5, 7),
            (0, 8),
            (6, 7),
            (0, 10), // vertical partial → (7,7) also makes vertical four
        ]);
        assert!(
            !s.is_forbidden(7 * N + 7),
            "5-in-a-row overrides double-four"
        );
    }

    #[test]
    fn test_renju_five_overrides_double_three() {
        // B at (7,3),(7,4),(7,5),(7,6) → (7,7) makes exactly 5
        // Vertical threes don't matter — 5-in-a-row takes precedence
        let s = renju(&[
            (7, 3),
            (0, 0),
            (7, 4),
            (0, 2),
            (7, 5),
            (0, 4),
            (7, 6),
            (0, 6),
            (6, 7),
            (0, 8),
            (8, 7),
            (0, 10), // vertical three setup
        ]);
        assert!(!s.is_forbidden(7 * N + 7));
    }

    #[test]
    fn test_renju_five_overrides_overline() {
        // If placing makes EXACTLY 5 (not 6), it's fine.
        // B at (7,3),(7,4),(7,5),(7,6) → (7,7) makes exactly 5 → legal!
        let s = renju(&[
            (7, 3),
            (0, 0),
            (7, 4),
            (0, 1),
            (7, 5),
            (0, 2),
            (7, 6),
            (0, 3),
        ]);
        assert!(
            !s.is_forbidden(7 * N + 7),
            "Exactly 5 should win, not be forbidden"
        );
        let s2 = s.apply_move(a(7, 7));
        assert!(s2.is_terminal());
        assert_eq!(s2.winner, 1);
    }

    // ── Renju: White 무제한 확인 ──

    #[test]
    fn test_renju_white_can_make_overline() {
        let s = renju(&[
            (14, 0),
            (8, 0),
            (14, 2),
            (8, 1),
            (14, 4),
            (8, 2),
            (14, 6),
            (8, 3),
            (14, 8),
            (8, 5),
            (14, 10),
            (8, 4),
        ]);
        assert!(s.is_terminal());
        assert_eq!(s.winner, -1, "White 6+ should win in Renju");
    }

    #[test]
    fn test_renju_white_double_four_ok() {
        // White should have no forbidden moves at all
        // Set up white's turn with potential double-four
        let s = renju(&[
            (0, 0),
            (7, 4),
            (0, 2),
            (7, 5),
            (0, 4),
            (7, 6), // W horizontal 3
            (0, 6),
            (4, 7),
            (0, 8),
            (5, 7),
            (0, 10),
            (6, 7),   // W vertical 3
            (14, 14), // B plays somewhere far
        ]);
        // Now white plays (7,7) — would be double-four if white had restrictions
        assert!(
            !s.is_forbidden(7 * N + 7),
            "White has no forbidden moves in Renju"
        );
    }

    // ── Renju: Omok과의 차이 확인 ──

    // ── Omok vs Renju: 쌍삼 정의 차이 핵심 테스트 ──
    #[test]
    fn test_omok_vs_renju_double_three_with_white_blocking() {
        // 핵심 차이 케이스: 양쪽이 백돌로 막힌 삼
        //
        // 수평 방향: W(7,4) _(7,5) B(7,6) B(7,7)★ B(7,8) _(7,9) 가 아니라...
        // 정확히: W(7,4) 빈(7,5) 은 안 되고,
        //
        // 구체적 배치: 수평 _BBB_ 에서 양쪽 외부를 백으로 막기
        //   W(7,3)  _(7,4)  B(7,5)  B(7,6)  B(7,7)★  _(7,8)  W(7,9)
        //   5-cell window [4..8]: _(7,4) B B B _(7,8) → _BBB_
        //   외부: v[3]=W(7,3), v[9]=W(7,9)
        //   Omok: endpoint(7,4),(7,8) 빈칸 → 활삼 ○
        //   Renju: 사 확장 시 (7,3)=W, (7,9)=W → 양끝 막힘 → 활삼 ✗
        //
        // 수직: B(6,7) B(7,7)★ B(8,7) + 양쪽 열림 → 활삼 ○
        //   Omok: 수평 + 수직 = 쌍삼 → 금수
        //   Renju: 수직만 활삼 → 단삼 → 합법

        let s_omok = omok(&[
            (7, 5),
            (7, 3), // B(7,5), W(7,3) — white beyond left
            (7, 6),
            (7, 9), // B(7,6), W(7,9) — white beyond right
            (6, 7),
            (0, 0), // B(6,7) — vertical
            (8, 7),
            (0, 1), // B(8,7) — vertical
        ]);

        let s_renju = renju(&[
            (7, 5),
            (7, 3),
            (7, 6),
            (7, 9),
            (6, 7),
            (0, 0),
            (8, 7),
            (0, 1),
        ]);

        let pos = 7 * N + 7;

        assert!(
            s_omok.is_forbidden(pos),
            "Omok: W._BBB_.W 도 활삼으로 인정 → 수직과 합쳐 쌍삼 → 금수"
        );
        assert!(
            !s_renju.is_forbidden(pos),
            "Renju: W._BBB_.W 는 활사 불가능 → 수직 활삼 1개만 → 합법"
        );
    }

    #[test]
    fn test_renju_double_three_with_open_ends() {
        // 양쪽 외부가 빈칸이면 Renju에서도 활삼으로 인정 → 쌍삼 가능
        // 수평: _(7,4) B(7,5) B(7,6) B(7,7)★ _(7,8) — 외부도 빈칸
        // 수직: _(5,7) B(6,7) B(7,7)★ B(8,7) _(9,7)
        let s = renju(&[
            (7, 5),
            (0, 0),
            (7, 6),
            (0, 1), // horizontal
            (6, 7),
            (0, 2),
            (8, 7),
            (0, 3), // vertical
        ]);
        assert!(
            s.is_forbidden(7 * N + 7),
            "Renju: 양쪽 열린 활삼 2개 → 쌍삼 → 금수"
        );
    }

    // ── Renju vs Omok: 쌍사 차이 ──

    #[test]
    fn test_renju_vs_omok_double_four_difference() {
        // Double-four is forbidden in Renju but NOT in Omok
        // B forms two fours at (7,7):
        //   Horizontal: B at (7,4),(7,5),(7,6) → (7,7) = BBBB_
        //   Vertical:   B at (4,7),(5,7),(6,7) → (7,7) = BBBB|
        let moves: &[(usize, usize)] = &[
            (7, 4),
            (0, 0),
            (7, 5),
            (0, 2),
            (7, 6),
            (0, 4),
            (4, 7),
            (0, 6),
            (5, 7),
            (0, 8),
            (6, 7),
            (0, 10),
        ];
        let s_renju = make(GomokuVariant::Renju, moves);
        let s_omok = make(GomokuVariant::Omok, moves);

        assert!(
            s_renju.is_forbidden(7 * N + 7),
            "Double-four forbidden in Renju"
        );
        assert!(
            !s_omok.is_forbidden(7 * N + 7),
            "Double-four NOT forbidden in Omok"
        );
    }

    // ── Renju: MCTS 통합 ──

    #[test]
    fn test_mcts_integration_renju() {
        use crate::mcts::eval::UniformEval;
        use crate::mcts::search::FixedIterations;
        use crate::mcts::{MctsConfig, MctsEngine};
        use std::sync::Arc;

        let state = Gomoku15::renju();
        let eval: Arc<dyn crate::game::Evaluator<Gomoku15> + Send + Sync> = Arc::new(UniformEval);
        let config = MctsConfig::evaluation(2.0);
        let engine = MctsEngine::new(state, eval, config);
        engine.run(&mut FixedIterations::new(100));

        let best = engine.best_move();
        assert!(best.is_some());
    }

    // ── Renju: 엣지 케이스 ──

    #[test]
    fn test_renju_four_at_edge_not_double() {
        // Four along the board edge — only one four, should be OK
        // B at (0,0),(0,1),(0,2) → (0,3) makes BBBB_ along top edge
        let s = renju(&[(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2)]);
        assert!(!s.is_forbidden(0 * N + 3), "Single four at edge is OK");
    }

    #[test]
    fn test_renju_overline_blocks_four_count() {
        // If a "four" window has black extending beyond → overline → NOT counted as four
        // B at (7,3),(7,4),(7,5),(7,6),(7,8) → placing (7,7) makes BBBBB_B = overline
        // The 5-cell window [3..7] = BBBBB → 5 blacks, 0 empty → not a four
        // The 5-cell window [4..8] = BBBB_ → but v[3]=B means it extends to overline
        let s = renju(&[
            (7, 3),
            (0, 0),
            (7, 4),
            (0, 2),
            (7, 5),
            (0, 4),
            (7, 6),
            (0, 6),
            (7, 8),
            (0, 8),
            (4, 7),
            (0, 10),
            (5, 7),
            (0, 12),
            (6, 7),
            (0, 14), // vertical four setup
        ]);
        // (7,7) makes overline in horizontal → that horizontal "four" shouldn't count
        // Vertical makes BBBB → one four
        // So total fours = 1 (vertical only) → not double-four
        // But (7,7) IS overline → forbidden anyway (checked before double-four)
        assert!(s.is_forbidden(7 * N + 7), "Overline is still forbidden");
    }

    #[test]
    fn test_renju_diagonal_double_four() {
        // Double-four across two diagonals
        // Diagonal DR: B at (4,4),(5,5),(6,6) → (7,7) makes BBBB
        // Diagonal UR: B at (10,4),(9,5),(8,6) → (7,7) makes BBBB
        let s = renju(&[
            (4, 4),
            (0, 1),
            (5, 5),
            (0, 3),
            (6, 6),
            (0, 5), // diag DR
            (10, 4),
            (0, 9),
            (9, 5),
            (0, 11),
            (8, 6),
            (0, 13), // diag UR
        ]);
        assert!(
            s.is_forbidden(7 * N + 7),
            "Renju double-four on diagonals should be forbidden"
        );
    }

    #[test]
    fn test_renju_exactly_five_wins() {
        // Verify that exactly 5 wins in Renju (same as Omok)
        let s = renju(&[
            (7, 5),
            (0, 0),
            (7, 6),
            (0, 1),
            (7, 7),
            (0, 2),
            (7, 8),
            (0, 3),
            (7, 9),
        ]);
        assert!(s.is_terminal());
        assert_eq!(s.winner, 1);
    }

    #[test]
    fn test_renju_variant_preserved() {
        let s = Gomoku15::renju();
        let s2 = s.apply_move(112);
        assert_eq!(s2.rules, GomokuVariant::Renju);
    }

    #[test]
    fn test_encode_planes_matches_reference_and_occupied_consistency_across_variants() {
        let states = [
            Gomoku15::freestyle(),
            std(&[(7, 5), (0, 0), (7, 6), (0, 1), (7, 7)]),
            free(&[(7, 5), (0, 0), (7, 6), (0, 1), (7, 7), (0, 2), (7, 8)]),
            omok(&[
                (7, 6),
                (0, 0),
                (7, 8),
                (0, 1),
                (6, 7),
                (0, 2),
                (8, 7),
                (0, 3),
            ]),
            renju(&[
                (7, 5),
                (0, 0),
                (7, 6),
                (0, 1),
                (7, 8),
                (0, 2),
                (6, 7),
                (0, 3),
            ]),
            make(
                GomokuVariant::Caro,
                &[(7, 5), (0, 0), (7, 6), (0, 1), (7, 7), (0, 2), (7, 8)],
            ),
        ];

        for state in &states {
            assert_occupied_matches_board(state);
            let expected = encode_planes_reference(state);
            assert_eq!(state.encode_planes(), expected);
            let mut scratch = Vec::new();
            state.encode_planes_into(&mut scratch);
            assert_eq!(scratch, expected);
        }

        let board = vec![
            1, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, //
            0, 1, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, //
            0, 0, 1, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, //
            0, 0, 0, 1, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, //
            0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, //
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, //
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, //
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, //
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, //
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, //
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, //
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, //
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, //
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, //
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ];
        let rebuilt = Gomoku15::from_board(&board, -1, GomokuVariant::Omok);
        assert_occupied_matches_board(&rebuilt);
        let expected = encode_planes_reference(&rebuilt);
        let mut scratch = Vec::new();
        rebuilt.encode_planes_into(&mut scratch);
        assert_eq!(scratch, expected);
    }

    #[test]
    fn test_freestyle_overline_wins() {
        let s = make(
            GomokuVariant::Freestyle,
            &[
                (7, 0),
                (0, 0),
                (7, 1),
                (0, 2),
                (7, 2),
                (0, 4),
                (7, 3),
                (0, 6),
                (7, 5),
                (0, 8),
                (7, 4),
            ],
        );
        assert!(s.is_terminal(), "freestyle overline should win");
        assert_eq!(s.winner, 1);
    }

    #[test]
    fn test_gomocup_standard_overline_does_not_win() {
        let mut board = vec![0i8; N2];
        for c in 0..=5 {
            board[7 * N + c] = 1;
        }
        let s = Gomoku15::from_board(&board, 1, GomokuVariant::Standard);
        assert!(
            !s.is_terminal(),
            "Gomocup standard should require exactly five"
        );
    }

    #[test]
    fn test_caro_blocked_five_is_not_win() {
        let s = make(
            GomokuVariant::Caro,
            &[
                (7, 5),
                (7, 4),
                (7, 6),
                (7, 10),
                (7, 7),
                (7, 11),
                (7, 8),
                (7, 12),
                (7, 9),
            ],
        );
        assert!(
            !s.is_terminal(),
            "blocked-both-ends five should not win in caro"
        );
    }

    #[test]
    fn test_caro_open_five_wins() {
        let s = make(
            GomokuVariant::Caro,
            &[
                (7, 5),
                (0, 0),
                (7, 6),
                (0, 1),
                (7, 7),
                (0, 2),
                (7, 8),
                (0, 3),
                (7, 9),
            ],
        );
        assert!(s.is_terminal(), "open-ended five should win in caro");
        assert_eq!(s.winner, 1);
    }

    #[test]
    fn test_caro_exact_six_is_not_win() {
        let mut board = vec![0i8; N2];
        for c in 0..=5 {
            board[7 * N + c] = 1;
        }
        let s = Gomoku15::from_board(&board, 1, GomokuVariant::Caro);
        assert!(!s.is_terminal(), "exactly six should not win in caro");
    }

    #[test]
    fn test_caro_seven_is_not_win() {
        let mut board = vec![0i8; N2];
        for c in 0..=6 {
            board[7 * N + c] = 1;
        }
        let s = Gomoku15::from_board(&board, 1, GomokuVariant::Caro);
        assert!(!s.is_terminal(), "seven-in-a-row should not win in caro");
    }

    #[test]
    fn test_caro_edge_and_opponent_blocked_five_is_not_win() {
        // | B B B B B W (board edge on left, opponent stone on right) -> blocked both ends.
        let s = make(
            GomokuVariant::Caro,
            &[
                (7, 0),
                (7, 5),
                (7, 1),
                (0, 0),
                (7, 2),
                (0, 1),
                (7, 3),
                (0, 2),
                (7, 4),
            ],
        );
        assert!(
            !s.is_terminal(),
            "edge+opponent blocked five must not win in Caro"
        );
    }

    #[test]
    fn test_caro_edge_and_open_five_wins() {
        // | B B B B B _ (board edge on left, open on right) -> wins in Caro.
        let s = make(
            GomokuVariant::Caro,
            &[
                (7, 0),
                (0, 0),
                (7, 1),
                (0, 1),
                (7, 2),
                (0, 2),
                (7, 3),
                (0, 3),
                (7, 4),
            ],
        );
        assert!(s.is_terminal(), "edge+open five must win in Caro");
        assert_eq!(s.winner, 1);
    }

    #[test]
    fn test_renju_dead_three_is_not_forbidden_bug_g1() {
        // Horizontal: W(7,3) B(7,4) B(7,5) [pos=(7,6)] _ _  -> one-sided blocked/dead three!
        // Vertical:   _ B(5,6) B(6,6) [pos=(7,6)] _        -> genuine open three.
        // Only ONE active three exists, so (7,6) MUST be legal in Renju!
        let s = renju(&[
            (7, 4),
            (7, 3), // White blocks horizontal left end!
            (7, 5),
            (0, 0),
            (5, 6),
            (0, 1),
            (6, 6),
            (0, 2),
        ]);
        let pos = 7 * N + 6;
        assert!(
            !s.is_forbidden(pos),
            "dead three W B B [B] _ _ must NOT count as active three in Renju"
        );
        assert!(s.legal_moves().contains(&(pos as u16)));

        // Edge-blocked three: |(0,0) B(0,1) B(0,2) [pos=(0,3)] _ _ + vertical open three
        let s_edge = renju(&[
            (0, 1),
            (14, 14),
            (0, 2),
            (14, 13),
            (1, 3),
            (14, 12),
            (2, 3),
            (14, 11),
        ]);
        // Wait: (0,3) has vertical B(1,3), B(2,3) which is ALSO edge-blocked at top!
        // Put horizontal edge-blocked at (7,0),(7,1), pos=(7,2) and vertical open at (6,2),(8,2).
        let s_edge2 = renju(&[
            (7, 0),
            (14, 14),
            (7, 1),
            (14, 13),
            (6, 2),
            (14, 12),
            (8, 2),
            (14, 11),
        ]);
        assert!(
            !s_edge2.is_forbidden(7 * N + 2),
            "edge-blocked three | B B [B] _ _ must NOT count as active three in Renju"
        );
        assert!(!s_edge.is_forbidden(3));
    }

    #[test]
    fn test_renju_and_omok_overline_off_by_five_not_clipped_bug_g2() {
        // Horizontal at row 7, pos = (7, 7):
        // B(7,2) _(7,3) B(7,4) B(7,5) B(7,6) [pos=(7,7)] W(7,8)
        // Playing (7,3) would make 6-in-a-row (cols 2..=7) -> NOT a valid four!
        // Combine with a real vertical four at col 7: B(4,7) B(5,7) B(6,7) [pos=(7,7)].
        // Since horizontal is overline-trapped at off=-5, total fours == 1 -> LEGAL in Renju!
        let mut board = vec![0i8; N2];
        for c in [2usize, 4, 5, 6] {
            board[7 * N + c] = 1;
        }
        board[7 * N + 8] = -1;
        for r in [4usize, 5, 6] {
            board[r * N + 7] = 1;
        }
        let s = Gomoku15::from_board(&board, 1, GomokuVariant::Renju);
        assert!(
            !s.is_forbidden(7 * N + 7),
            "off=-5 Black stone turns (7,3) into an overline, so horizontal is NOT a four"
        );

        // Omok gap-three off=-5 overline guard:
        // Horizontal: B(7,2) _(7,3) B(7,4) B(7,5) _(7,6) [pos=(7,7)] _(7,8)
        // Here `_(7,3) B(7,4) B(7,5) _(7,6) B(7,7) _(7,8)` has B at (7,2) = off=-5!
        // Combine with vertical open three B(6,7) [pos=(7,7)] B(8,7).
        let mut board_omok = vec![0i8; N2];
        for c in [2usize, 4, 5] {
            board_omok[7 * N + c] = 1;
        }
        board_omok[6 * N + 7] = 1;
        board_omok[8 * N + 7] = 1;
        let s_omok = Gomoku15::from_board(&board_omok, 1, GomokuVariant::Omok);
        assert!(
            !s_omok.is_forbidden(7 * N + 7),
            "Omok gap-three must check off=-5 Black stone so overline-trapped pattern is not counted"
        );
    }

    #[test]
    fn test_renju_single_line_double_four_is_forbidden() {
        // B(7,3) _(7,4) B(7,5) B(7,6) [pos=(7,7)] _(7,8) B(7,9)
        // Completing (7,4) gives exact 5 at cols 3..=7; completing (7,8) gives exact 5 at cols 5..=9.
        // That is a single-line double-four (forbidden in Renju).
        let mut board = vec![0i8; N2];
        for c in [3usize, 5, 6, 9] {
            board[7 * N + c] = 1;
        }
        let s = Gomoku15::from_board(&board, 1, GomokuVariant::Renju);
        assert!(
            s.is_forbidden(7 * N + 7),
            "single-line double-four B _ B B [B] _ B must be forbidden in Renju"
        );
    }

    #[test]
    fn test_renju_recursive_false_three_is_legal_rif_9_3() {
        // Construct a classic RIF Rule 9.3 false-three (pseudo-three):
        // pos = (7, 7):
        //   - Vertical open three: B(6,7), B(8,7) -> genuine active three (promotes at (5,7) or (9,7)).
        //   - Horizontal gap three: B(7,5), _(7,6), [pos=(7,7)], B(7,8), with W blocking outside (7,4) & (7,9) NO wait:
        //     For `_ B _ B B _` to promote to a Straight Four, ONLY the inner gap q=(7,6) can make a 4-stone run!
        //     Now make q=(7,6) ITSELF a forbidden 4-4 point for Black (using a vertical 4 + diagonal 4 through (7,6))!
        //     Then (7,7) has only ONE active three (vertical), because horizontal's unique Straight-Four promotion q=(7,6)
        //     is forbidden! Therefore (7,7) MUST be LEGAL in Renju!
        let mut board = vec![0i8; N2];
        // Genuine vertical open three through (7,7)
        board[6 * N + 7] = 1;
        board[8 * N + 7] = 1;
        // Horizontal gap-three through (7,7): B(7,5), _(7,6), [7,7], B(7,8)
        // Unique promotion square to Straight Four is q = (7,6) (creates _(7,4) B(7,5) B(7,6) B(7,7) B(7,8) _(7,9)).
        board[7 * N + 5] = 1;
        board[7 * N + 8] = 1;
        // Make q = (7,6) forbidden via a second four in vertical col 6: B(4,6), B(5,6), _(6,6), q=(7,6), B(8,6)
        // Wait: if q=(7,6) is played while (7,7) is on board, q creates a horizontal Straight Four (1 four)
        // AND a vertical Four in col 6 (B(4,6), B(5,6), _(6,6), [q=(7,6)], B(8,6) -> completing (6,6) makes 5!).
        // That makes q=(7,6) a 4-4 forbidden move!
        board[4 * N + 6] = 1;
        board[5 * N + 6] = 1;
        board[8 * N + 6] = 1;
        let s = Gomoku15::from_board(&board, 1, GomokuVariant::Renju);
        assert!(
            !s.is_forbidden(7 * N + 7),
            "RIF 9.3: pseudo-three whose unique Straight-Four promotion q=(7,6) is a 4-4 forbidden point must make (7,7) LEGAL"
        );
    }

    #[test]
    fn test_renju_rif93_promotion_square_immediate_five_other_dir_not_active_three() {
        // RIF 9.3 / Rapfi parity edge case (rand_dense_17):
        // pos = (9, 7):
        //   - Row 9 (dir 0): B(9,8), B(9,9) -> genuine open three
        //   - Col 7 (dir 1): B(6,7), _(7,7), B(8,7), [9,7] -> unique Straight-Four promotion q=(7,7)
        //   - Main diagonal through q=(7,7): B(5,5), B(6,6), _(7,7), B(8,8), B(9,9)
        // Playing q=(7,7) immediately wins with exact 5 on the main diagonal (A_FIVE),
        // rather than creating a Straight Four state, so col 7 is NOT an active three and (9,7) is LEGAL.
        let mut board = vec![0i8; N2];
        board[9 * N + 8] = 1;
        board[9 * N + 9] = 1;
        board[6 * N + 7] = 1;
        board[8 * N + 7] = 1;
        board[5 * N + 5] = 1;
        board[6 * N + 6] = 1;
        board[8 * N + 8] = 1;
        let s = Gomoku15::from_board(&board, 1, GomokuVariant::Renju);
        assert!(
            !s.is_forbidden(9 * N + 7),
            "RIF 9.3: promotion square q=(7,7) that completes an immediate exact 5 in another direction is A_FIVE, not Straight Four"
        );
    }

    #[test]
    fn test_would_win_rejects_occupied_and_from_opening_moves_preserves_history() {
        let s = Gomoku15::from_opening_moves(
            GomokuVariant::Freestyle,
            &[112, 113, 127, 128, 97],
        )
        .expect("valid opening moves");
        assert_eq!(s.moves, 5);
        assert_eq!(s.side, -1); // White to move after 5 plies
        assert_eq!(s.last_mv, 97);
        assert_eq!(s.recent_move_len, 5);
        assert!(!s.is_winning_move(112), "occupied cell cannot be winning move");
        assert!(
            Gomoku15::from_opening_moves(GomokuVariant::Freestyle, &[112, 112]).is_err(),
            "duplicate opening cell must error"
        );
    }

    #[test]
    fn test_omok_kr_variant_preserved() {
        let s = Gomoku15::omok();
        assert_eq!(s.rules, GomokuVariant::Omok);
    }

    #[test]
    fn test_renju_200_move_limit_is_draw() {
        let mut board = vec![0i8; N2];
        let mut placed = 0usize;
        for r in 0..N {
            for c in 0..N {
                if placed >= 200 {
                    break;
                }
                board[r * N + c] = if ((c / 2) + (r % 2)) % 2 == 0 { 1 } else { -1 };
                placed += 1;
            }
            if placed >= 200 {
                break;
            }
        }

        let s = Gomoku15::from_board(&board, 1, GomokuVariant::Renju);
        assert_eq!(s.moves as usize, 200);
        assert_eq!(s.winner, 0, "200-move cap test must not contain a winner");
        assert!(s.is_terminal(), "Renju should auto-draw at 200 moves");
        assert_eq!(s.outcome(), 0.0);
        assert!(
            s.legal_moves().is_empty(),
            "drawn position should not continue"
        );
    }

    fn bench_gomoku_state(mut state: Gomoku, label: &str) {
        for &mv in &[112usize, 113, 127, 128, 142, 143, 157, 158] {
            if state.idx_to_move(mv).is_some() && state.legal_moves().contains(&mv) {
                state = state.apply_move(mv);
            }
        }
        let loops = bench_loops(20_000);

        let start = Instant::now();
        for _ in 0..loops {
            black_box(state.clone());
        }
        let clone_ms = start.elapsed().as_secs_f64() * 1000.0;

        let legal = state.legal_moves();
        let mv = legal[legal.len() / 2];
        let start = Instant::now();
        for _ in 0..loops {
            black_box(state.apply_move(mv));
        }
        let apply_ms = start.elapsed().as_secs_f64() * 1000.0;

        let start = Instant::now();
        for _ in 0..loops {
            black_box(state.encode_planes());
        }
        let encode_ms = start.elapsed().as_secs_f64() * 1000.0;

        let mut scratch = Vec::new();
        let start = Instant::now();
        for _ in 0..loops {
            state.encode_planes_into(&mut scratch);
            black_box(&scratch);
        }
        let encode_reuse_ms = start.elapsed().as_secs_f64() * 1000.0;

        eprintln!(
                "[bench] {label}: clone={clone_ms:.2}ms apply={apply_ms:.2}ms encode={encode_ms:.2}ms encode_reuse={encode_reuse_ms:.2}ms loops={loops}"
            );
    }

    fn bench_gomoku15_state(mut state: Gomoku15, label: &str) {
        for &mv in &[112u16, 113, 127, 128, 142, 143, 157, 158] {
            if state.legal_moves().contains(&mv) {
                state = state.apply_move(mv);
            }
        }
        let loops = bench_loops(20_000);

        let start = Instant::now();
        for _ in 0..loops {
            black_box(state.clone());
        }
        let clone_ms = start.elapsed().as_secs_f64() * 1000.0;

        let legal = state.legal_moves();
        let mv = legal[legal.len() / 2];
        let start = Instant::now();
        for _ in 0..loops {
            black_box(state.apply_move(mv));
        }
        let apply_ms = start.elapsed().as_secs_f64() * 1000.0;

        let start = Instant::now();
        for _ in 0..loops {
            black_box(state.encode_planes());
        }
        let encode_ms = start.elapsed().as_secs_f64() * 1000.0;

        let mut scratch = Vec::new();
        let start = Instant::now();
        for _ in 0..loops {
            state.encode_planes_into(&mut scratch);
            black_box(&scratch);
        }
        let encode_reuse_ms = start.elapsed().as_secs_f64() * 1000.0;

        eprintln!(
                "[bench] {label}: clone={clone_ms:.2}ms apply={apply_ms:.2}ms encode={encode_ms:.2}ms encode_reuse={encode_reuse_ms:.2}ms loops={loops}"
            );
    }

    fn bench_ttt_state(mut state: TicTacToe, label: &str) {
        for &mv in &[4usize, 0, 8, 2] {
            state = state.apply_move(mv);
        }
        let loops = bench_loops(50_000);

        let start = Instant::now();
        for _ in 0..loops {
            black_box(state.clone());
        }
        let clone_ms = start.elapsed().as_secs_f64() * 1000.0;

        let legal = state.legal_moves();
        let mv = legal[0];
        let start = Instant::now();
        for _ in 0..loops {
            black_box(state.apply_move(mv));
        }
        let apply_ms = start.elapsed().as_secs_f64() * 1000.0;

        let start = Instant::now();
        for _ in 0..loops {
            black_box(state.encode_planes());
        }
        let encode_ms = start.elapsed().as_secs_f64() * 1000.0;

        let mut scratch = Vec::new();
        let start = Instant::now();
        for _ in 0..loops {
            state.encode_planes_into(&mut scratch);
            black_box(&scratch);
        }
        let encode_reuse_ms = start.elapsed().as_secs_f64() * 1000.0;

        eprintln!(
                "[bench] {label}: clone={clone_ms:.2}ms apply={apply_ms:.2}ms encode={encode_ms:.2}ms encode_reuse={encode_reuse_ms:.2}ms loops={loops}"
            );
    }

    #[test]
    fn test_exhaustive_59049_1d_patterns_omok_and_renju() {
        fn ref_renju_fours(v: &[u8; 11]) -> u32 {
            let mut tmp = *v;
            let mut five_steps = [0i32; 4];
            let mut five_count = 0usize;
            for step in -4..=4i32 {
                if step == 0 {
                    continue;
                }
                let idx = (5 + step) as usize;
                if tmp[idx] != 0 {
                    continue;
                }
                tmp[idx] = 1;
                let mut fwd = 0i32;
                let mut j = 6;
                while j < 11 && tmp[j] == 1 {
                    fwd += 1;
                    j += 1;
                }
                let mut bwd = 0i32;
                let mut j = 4isize;
                while j >= 0 && tmp[j as usize] == 1 {
                    bwd += 1;
                    j -= 1;
                }
                tmp[idx] = 0;
                if 1 + bwd + fwd == 5 && five_count < five_steps.len() {
                    five_steps[five_count] = step;
                    five_count += 1;
                }
            }
            if five_count == 0 {
                0
            } else if five_count == 1 {
                1
            } else if five_count == 2 && (five_steps[1] - five_steps[0]).abs() == 5 {
                1
            } else {
                2
            }
        }

        fn ref_renju_s4_promos(v: &[u8; 11]) -> u32 {
            let mut tmp = *v;
            let mut mask = 0u32;
            for step in -4..=4i32 {
                if step == 0 {
                    continue;
                }
                let idx = (5 + step) as usize;
                if tmp[idx] != 0 {
                    continue;
                }
                tmp[idx] = 1;
                let mut fwd = 0i32;
                let mut j = 6;
                while j < 11 && tmp[j] == 1 {
                    fwd += 1;
                    j += 1;
                }
                let mut bwd = 0i32;
                let mut j = 4isize;
                while j >= 0 && tmp[j as usize] == 1 {
                    bwd += 1;
                    j -= 1;
                }
                let ok = if 1 + bwd + fwd == 4 && step >= -bwd && step <= fwd {
                    let l1 = tmp[(5 - (bwd + 1)) as usize];
                    let l2 = tmp[(5 - (bwd + 2)) as usize];
                    let r1 = tmp[(5 + (fwd + 1)) as usize];
                    let r2 = tmp[(5 + (fwd + 2)) as usize];
                    l1 == 0 && l2 != 1 && r1 == 0 && r2 != 1
                } else {
                    false
                };
                tmp[idx] = 0;
                if ok {
                    mask |= 1u32 << idx;
                }
            }
            mask
        }

        let mut total = 0usize;
        for code in 0..59_049u32 {
            let mut x = code;
            let mut v = [0u8; 11];
            let mut b11 = 0u32;
            let mut e11 = 0u32;
            for i in 0..11usize {
                if i == 5 {
                    v[i] = 1;
                    b11 |= 1u32 << 5;
                    continue;
                }
                let cell = (x % 3) as u8;
                x /= 3;
                v[i] = cell;
                if cell == 1 {
                    b11 |= 1u32 << i;
                } else if cell == 0 {
                    e11 |= 1u32 << i;
                }
            }
            // Test run_extents_u16 centered at bit 5 (k = 5)
            let mut ref_fwd = 0u32;
            for i in 6..11 {
                if v[i] == 1 {
                    ref_fwd += 1;
                } else {
                    break;
                }
            }
            let mut ref_bwd = 0u32;
            for i in (0..5).rev() {
                if v[i] == 1 {
                    ref_bwd += 1;
                } else {
                    break;
                }
            }
            assert_eq!(
                run_extents_u16(b11 as u16, 5),
                (ref_bwd, ref_fwd),
                "run_extents_u16 mismatch on v={v:?}"
            );
            assert_eq!(
                check_omok_open_three_bits(b11, e11),
                Gomoku15::check_omok_open_three(&v),
                "Omok open-three mismatch on v={v:?}"
            );
            // Steps 3 (fours) and 4 (Straight-Four promotion) are only invoked
            // when the contiguous run through pos has length <= 4 (5 wins, >=6 overline).
            if 1 + ref_bwd + ref_fwd <= 4 {
                assert_eq!(
                    renju_line_fours_bits(b11, e11),
                    ref_renju_fours(&v),
                    "Renju fours mismatch on v={v:?}"
                );
                assert_eq!(
                    renju_line_s4_promos_bits(b11, e11),
                    ref_renju_s4_promos(&v),
                    "Renju S4 promo mask mismatch on v={v:?}"
                );
            }
            total += 1;
        }
        assert_eq!(total, 59_049);
    }

    #[test]
    fn test_renju_bitboard_vs_reference_dense_and_multi_promo_and_undo() {
        let mut rng = StdRng::seed_from_u64(0x5EED_1515_BEEF_9393);

        // 1. Multi-promotion open three: `_ _ B(7,6) [7,7] B(7,8) _ _`
        //    q1=(7,5) is forbidden 4-4 (vertical 4 + diag-DR 4), q2=(7,9) is legal -> ACTIVE three!
        let mut mp = vec![0i8; N2];
        mp[7 * N + 6] = 1;
        mp[7 * N + 8] = 1;
        mp[6 * N + 7] = 1; // vertical genuine open three through (7,7)
        mp[8 * N + 7] = 1;
        // Make q1=(7,5) a 4-4 forbidden move (vertical 4 + diag 4) without touching (7,9)
        for r in [4usize, 5, 6] {
            mp[r * N + 5] = 1;
        }
        for (r, c) in [(4usize, 2usize), (5, 3), (6, 4)] {
            mp[r * N + c] = 1;
        }
        let s_mp = Gomoku15::from_board(&mp, 1, GomokuVariant::Renju);
        let mut mp_with_77 = mp.clone();
        mp_with_77[7 * N + 7] = 1;
        let s_mp77 = Gomoku15::from_board(&mp_with_77, 1, GomokuVariant::Renju);
        assert!(
            s_mp77.is_forbidden(7 * N + 5),
            "sanity: q1=(7,5) must be 4-4 forbidden after placing (7,7)"
        );
        assert!(
            !s_mp77.is_forbidden(7 * N + 9),
            "sanity: q2=(7,9) must be legal after placing (7,7)"
        );
        assert!(
            s_mp.is_forbidden(7 * N + 7),
            "multi-promo open three where q1=(7,5) is forbidden 4-4 but q2=(7,9) is legal must stay ACTIVE (3-3 forbidden)"
        );
        let mut b_mp = s_mp.board;
        assert_eq!(
            s_mp.is_forbidden(7 * N + 7),
            Gomoku15::is_renju_forbidden_on_board(&mut b_mp, 7 * N + 7, 0)
        );

        // 2. 4-3-3 is forbidden in Renju (one Straight Four + two active threes).
        let mut b433 = vec![0i8; N2];
        for (r, c) in [(7, 4), (7, 5), (7, 6), (6, 7), (8, 7), (6, 6), (8, 8)] {
            b433[r * N + c] = 1;
        }
        let s_433 = Gomoku15::from_board(&b433, 1, GomokuVariant::Renju);
        assert!(s_433.is_forbidden(7 * N + 7), "4-3-3 must be forbidden in Renju");

        // 2b. Exact-5 in dir=1 (vertical) MUST override overline-6 in dir=0 (horizontal) (RIF 9.2).
        for variant in [GomokuVariant::Renju, GomokuVariant::Omok] {
            let mut b56 = vec![0i8; N2];
            for c in [4usize, 5, 6, 8, 9] {
                b56[7 * N + c] = 1; // horizontal overline-6 through (7,7)
            }
            for r in [3usize, 4, 5, 6] {
                b56[r * N + 7] = 1; // vertical exact-5 through (7,7)
            }
            let s56 = Gomoku15::from_board(&b56, 1, variant);
            assert!(
                !s56.is_forbidden(7 * N + 7),
                "RIF 9.2: vertical exact-5 must override horizontal overline-6 under {variant:?}"
            );
            let w56 = s56.apply_move(a(7, 7));
            assert!(w56.is_terminal() && w56.winner == 1);
        }

        // 3. 500 dense random boards comparing bitboard Renju solver vs array reference
        //    AND verifying Omok, Freestyle, Standard, Caro win/legality parity.
        let center7: Vec<usize> = (4..11).flat_map(|r| (4..11).map(move |c| r * N + c)).collect();
        let center9: Vec<usize> = (3..12).flat_map(|r| (3..12).map(move |c| r * N + c)).collect();
        let corner7: Vec<usize> = (0..7).flat_map(|r| (0..7).map(move |c| r * N + c)).collect();
        for bi in 0..500usize {
            let pool = match bi % 3 {
                0 => &center7,
                1 => &center9,
                _ => &corner7,
            };
            let mut board = vec![0i8; N2];
            let nb = rng.gen_range(8..=20);
            let nw = rng.gen_range(3..=12);
            let mut used = [false; N2];
            let mut placed_b = 0;
            while placed_b < nb {
                let p = pool[rng.gen_range(0..pool.len())];
                if !used[p] {
                    used[p] = true;
                    board[p] = 1;
                    placed_b += 1;
                }
            }
            let mut placed_w = 0;
            while placed_w < nw {
                let p = pool[rng.gen_range(0..pool.len())];
                if !used[p] {
                    used[p] = true;
                    board[p] = -1;
                    placed_w += 1;
                }
            }
            let s_r = Gomoku15::from_board(&board, 1, GomokuVariant::Renju);
            if s_r.is_terminal() {
                continue;
            }
            let mut ref_board = s_r.board;
            for pos in 0..N2 {
                if s_r.board[pos] == 0 {
                    assert_eq!(
                        s_r.compute_renju_black_forbidden(pos),
                        Gomoku15::is_renju_forbidden_on_board(&mut ref_board, pos, 0),
                        "Renju bitboard vs reference mismatch on board {bi} pos {pos}"
                    );
                }
            }
            // random_legal_move ascending-order parity
            let legal = s_r.legal_moves();
            assert_eq!(legal.len(), s_r.legal_move_count());
            if !legal.is_empty() {
                for k in [0usize, 1, 7, 19, 123, 9999] {
                    assert_eq!(s_r.random_legal_move(k), Some(legal[k % legal.len()]));
                }
            }
        }

        // 4. apply_move_in_place / undo_move exact bitboard restoration across all 5 variants.
        for variant in [
            GomokuVariant::Freestyle,
            GomokuVariant::Standard,
            GomokuVariant::Omok,
            GomokuVariant::Renju,
            GomokuVariant::Caro,
        ] {
            let mut s = Gomoku15::new(variant);
            let mut undos = Vec::new();
            let mut snaps = Vec::new();
            for ply in 0..24 {
                if s.is_terminal() {
                    break;
                }
                let legal = s.legal_moves();
                if legal.is_empty() {
                    break;
                }
                let mv = legal[(ply * 37 + 112) % legal.len()];
                snaps.push((
                    s.board,
                    s.empty_bits,
                    s.lines_b,
                    s.lines_w,
                    s.near_black,
                    s.hash,
                    s.winner,
                    s.moves,
                    s.side,
                ));
                let pure = s.apply_move(mv);
                let u = s.apply_move_in_place(mv);
                assert_eq!(s.board, pure.board);
                assert_eq!(s.empty_bits, pure.empty_bits);
                assert_eq!(s.lines_b, pure.lines_b);
                assert_eq!(s.lines_w, pure.lines_w);
                assert_eq!(s.hash, pure.hash);
                assert_eq!(s.winner, pure.winner);
                undos.push(u);
            }
            while let Some(u) = undos.pop() {
                s.undo_move(u);
                let snap = snaps.pop().unwrap();
                assert_eq!(s.board, snap.0);
                assert_eq!(s.empty_bits, snap.1);
                assert_eq!(s.lines_b, snap.2);
                assert_eq!(s.lines_w, snap.3);
                assert_eq!(s.near_black, snap.4);
                assert_eq!(s.hash, snap.5);
                assert_eq!(s.winner, snap.6);
                assert_eq!(s.moves, snap.7);
                assert_eq!(s.side, snap.8);
            }
        }
    }

    #[test]
    fn test_d4_8fold_symmetry_invariance_all_5_variants() {
        fn d4_pos(pos: usize, sym: u8) -> usize {
            let r = pos / N;
            let c = pos % N;
            let last = N - 1;
            let (tr, tc) = match sym & 7 {
                0 => (r, c),
                1 => (c, last - r),
                2 => (last - r, last - c),
                3 => (last - c, r),
                4 => (r, last - c),
                5 => (c, r),
                6 => (last - r, c),
                _ => (last - c, last - r),
            };
            tr * N + tc
        }

        let mut rng = StdRng::seed_from_u64(0xD4_5144_2027_0102);
        let center: Vec<usize> = (3..12).flat_map(|r| (3..12).map(move |c| r * N + c)).collect();
        for variant in [
            GomokuVariant::Freestyle,
            GomokuVariant::Standard,
            GomokuVariant::Omok,
            GomokuVariant::Renju,
            GomokuVariant::Caro,
        ] {
            for _ in 0..8 {
                let mut board = vec![0i8; N2];
                for _ in 0..24 {
                    let p = center[rng.gen_range(0..center.len())];
                    if board[p] == 0 {
                        board[p] = if rng.gen_bool(0.6) { 1 } else { -1 };
                    }
                }
                let base = Gomoku15::from_board(&board, 1, variant);
                let mut base_legal = base.legal_moves();
                base_legal.sort_unstable();
                let base_planes = base.encode_planes();
                for sym in 1..8u8 {
                    let mut tb = vec![0i8; N2];
                    for p in 0..N2 {
                        tb[d4_pos(p, sym)] = board[p];
                    }
                    let ts = Gomoku15::from_board(&tb, 1, variant);
                    assert_eq!(base.is_terminal(), ts.is_terminal());
                    assert_eq!(base.outcome(), ts.outcome());
                    let mut mapped: Vec<u16> =
                        base_legal.iter().map(|&m| d4_pos(m as usize, sym) as u16).collect();
                    mapped.sort_unstable();
                    let mut got = ts.legal_moves();
                    got.sort_unstable();
                    assert_eq!(mapped, got, "D4 legal_moves mismatch variant={variant:?} sym={sym}");
                    let tplanes = ts.encode_planes();
                    for ch in 0..(GOMOKU15_HISTORY_LEN * 2 + 1) {
                        for p in 0..N2 {
                            assert_eq!(
                                base_planes[ch * N2 + p],
                                tplanes[ch * N2 + d4_pos(p, sym)],
                                "D4 plane mismatch variant={variant:?} sym={sym} ch={ch} p={p}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_gomoku15_omok_hotpaths() {
        bench_gomoku15_state(Gomoku15::omok(), "gomoku15-omok");
    }

    #[test]
    #[ignore]
    fn bench_gomoku15_dense_forbidden() {
        let mut rng = StdRng::seed_from_u64(0xBADC_0DE1_5150_2027);
        let pool: Vec<usize> = (3..12).flat_map(|r| (3..12).map(move |c| r * N + c)).collect();
        let mut renju_states = Vec::new();
        let mut omok_states = Vec::new();
        for _ in 0..40 {
            let mut b = vec![0i8; N2];
            let mut placed = 0;
            while placed < 30 {
                let p = pool[rng.gen_range(0..pool.len())];
                if b[p] == 0 {
                    b[p] = if placed < 15 { 1 } else { -1 };
                    placed += 1;
                }
            }
            renju_states.push(Gomoku15::from_board(&b, 1, GomokuVariant::Renju));
            omok_states.push(Gomoku15::from_board(&b, 1, GomokuVariant::Omok));
        }
        let loops = bench_loops(200);
        let t0 = Instant::now();
        let mut sum_o = 0usize;
        for _ in 0..loops {
            for s in &omok_states {
                sum_o += black_box(s.legal_moves().len());
            }
        }
        let omok_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = Instant::now();
        let mut sum_r = 0usize;
        for _ in 0..loops {
            for s in &renju_states {
                sum_r += black_box(s.legal_moves().len());
            }
        }
        let renju_ms = t1.elapsed().as_secs_f64() * 1000.0;
        eprintln!("[bench] dense_legal_moves: omok={omok_ms:.2}ms (sum={sum_o}) renju={renju_ms:.2}ms (sum={sum_r}) loops={loops}");
    }

    #[test]
    #[ignore]
    fn bench_gomoku_hotpaths() {
        bench_gomoku_state(Gomoku::new(15), "gomoku15-generic");
    }

    #[test]
    #[ignore]
    fn bench_gomoku15_hotpaths() {
        bench_gomoku15_state(Gomoku15::freestyle(), "gomoku15-freestyle");
    }

    #[test]
    #[ignore]
    fn bench_gomoku15_renju_hotpaths() {
        bench_gomoku15_state(Gomoku15::renju(), "gomoku15-renju");
    }

    #[test]
    #[ignore]
    fn bench_tictactoe_hotpaths() {
        bench_ttt_state(TicTacToe::initial(), "tictactoe");
    }
}
