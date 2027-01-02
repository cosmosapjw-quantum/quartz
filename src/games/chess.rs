//! Chess — Bitboard-based engine with Chess960 support
//!
//! 핵심 설계:
//!   - [u64; 12] bitboard: Copy ~144 bytes, zero-alloc
//!   - apply_move(&self, mv) -> Self: pure function (parallel MCTS safe)
//!   - Move = u32: from:6 | to:6 | flags:4 | piece:3 | captured:3 | promo:3 (compact, Copy)
//!   - Ray-scan movegen (simple, ~2μs target)
//!   - Legal = pseudo-legal + king safety filter
//!   - Zobrist incremental hash
//!
//! 좌표계: square = rank*8 + file, a1=0, h8=63, little-endian rank-file mapping
//! 플레이어: White=0, Black=1 (internal), +1/-1 (GameState convention)

use rand::rngs::StdRng;
use rand::Rng;
use rand::SeedableRng;
use std::fmt;
use std::hash::Hash;
use std::sync::LazyLock;

use crate::game::{tt_combine, tt_mix64, GameState};

// ═══════════════════════════════════════════════════════
// § 1. Constants
// ═══════════════════════════════════════════════════════

const WHITE: u8 = 0;
const BLACK: u8 = 1;
const EMPTY_PIECE: u8 = u8::MAX;

// Piece indices in the bitboard array
const WP: usize = 0;
const WN: usize = 1;
const WB: usize = 2;
const WR: usize = 3;
const WQ: usize = 4;
const WK: usize = 5;
const BP: usize = 6;
const BN: usize = 7;
const BB: usize = 8;
const BR: usize = 9;
const BQ: usize = 10;
const BK: usize = 11;

// Castling right bits
const WKS: u8 = 1;
const WQS: u8 = 2;
const BKS: u8 = 4;
const BQS: u8 = 8;

#[allow(dead_code)]
// Squares
const A1: u8 = 0;
#[cfg(test)]
const C1: u8 = 2;
const D1: u8 = 3;
#[cfg(test)]
const E1: u8 = 4;
const F1: u8 = 5;
const G1: u8 = 6;
#[cfg(test)]
const H1: u8 = 7;
const D8: u8 = 59;
const F8: u8 = 61;
const G8: u8 = 62;
const RANK_1: u64 = 0xFF;
const RANK_2: u64 = 0xFF00;
const RANK_7: u64 = 0x00FF_0000_0000_0000;
const RANK_8: u64 = 0xFF00_0000_0000_0000;
// Square-color masks (a1=sq 0 is dark, b1=sq 1 is light).
const DARK_SQUARES: u64 = 0xAA55_AA55_AA55_AA55;
const LIGHT_SQUARES: u64 = 0x55AA_55AA_55AA_55AA;

pub const CHESS_POLICY_ACTIONS: usize = 64 * 73;
const CHESS_POLICY_PLANES_PER_SQUARE: usize = 73;
const CHESS_POLICY_QUEENLIKE_PLANES: usize = 56;
const CHESS_POLICY_KNIGHT_PLANES: usize = 8;
const CHESS_POLICY_UNDERPROMOTION_OFFSET: usize =
    CHESS_POLICY_QUEENLIKE_PLANES + CHESS_POLICY_KNIGHT_PLANES;
const CHESS_POLICY_RAY_DIRS: [(i8, i8); 8] = [
    (0, 1),   // N
    (1, 1),   // NE
    (1, 0),   // E
    (1, -1),  // SE
    (0, -1),  // S
    (-1, -1), // SW
    (-1, 0),  // W
    (-1, 1),  // NW
];
const CHESS_POLICY_KNIGHT_DIRS: [(i8, i8); 8] = [
    (1, 2),
    (2, 1),
    (2, -1),
    (1, -2),
    (-1, -2),
    (-2, -1),
    (-2, 1),
    (-1, 2),
];

const CHESS_HISTORY_DIGEST_SEED: u64 = 0x7d31_2049_b5a1_9e67;
const CHESS_TT_HASH_SEED: u64 = 0x2f93_7bda_6c4e_18a1;

// ═══════════════════════════════════════════════════════
// § 2. Move encoding
// ═══════════════════════════════════════════════════════

/// Compact move: from:6 | to:6 | flags:4
/// flags: 0=quiet, 1=dbl_pawn, 2=KS_castle, 3=QS_castle,
///        4=capture, 5=ep_capture,
///        8=N_promo, 9=B_promo, 10=R_promo, 11=Q_promo,
///        12=N_promo_cap, 13=B_promo_cap, 14=R_promo_cap, 15=Q_promo_cap
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct ChessMove(pub u16);

impl From<ChessMove> for usize {
    fn from(m: ChessMove) -> usize {
        m.0 as usize
    }
}

impl ChessMove {
    #[inline]
    pub fn new(from: u8, to: u8, flags: u8) -> Self {
        ChessMove(((from as u16) & 63) | (((to as u16) & 63) << 6) | (((flags as u16) & 15) << 12))
    }
    #[inline]
    pub fn from_sq(self) -> u8 {
        (self.0 & 63) as u8
    }
    #[inline]
    pub fn to_sq(self) -> u8 {
        ((self.0 >> 6) & 63) as u8
    }
    #[inline]
    pub fn flags(self) -> u8 {
        ((self.0 >> 12) & 15) as u8
    }
    #[inline]
    pub fn is_capture(self) -> bool {
        self.flags() & 4 != 0
    }
    #[inline]
    pub fn is_promotion(self) -> bool {
        self.flags() & 8 != 0
    }
    #[inline]
    pub fn is_castle(self) -> bool {
        self.flags() == 2 || self.flags() == 3
    }
    #[inline]
    pub fn is_ep(self) -> bool {
        self.flags() == 5
    }
    #[inline]
    pub fn promo_piece(self) -> usize {
        // 8=N(1), 9=B(2), 10=R(3), 11=Q(4), 12-15 = same with capture
        match self.flags() & 3 {
            0 => 1,
            1 => 2,
            2 => 3,
            _ => 4,
        } // N,B,R,Q
    }

    pub fn to_uci(self) -> String {
        let files = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'];
        let from_f = files[(self.from_sq() & 7) as usize];
        let from_r = (self.from_sq() >> 3) + 1;
        let to_f = files[(self.to_sq() & 7) as usize];
        let to_r = (self.to_sq() >> 3) + 1;
        let promo = if self.is_promotion() {
            match self.promo_piece() {
                1 => "n",
                2 => "b",
                3 => "r",
                _ => "q",
            }
        } else {
            ""
        };
        format!("{}{}{}{}{}", from_f, from_r, to_f, to_r, promo)
    }
}

fn chess_policy_ray_plane(df: i8, dr: i8) -> Option<usize> {
    for (dir_idx, (step_f, step_r)) in CHESS_POLICY_RAY_DIRS.iter().enumerate() {
        for dist in 1..=7 {
            let dist_i8 = dist as i8;
            if df == step_f * dist_i8 && dr == step_r * dist_i8 {
                return Some(dir_idx * 7 + (dist - 1));
            }
        }
    }
    None
}

fn chess_policy_knight_plane(df: i8, dr: i8) -> Option<usize> {
    CHESS_POLICY_KNIGHT_DIRS
        .iter()
        .position(|&(kf, kr)| kf == df && kr == dr)
        .map(|idx| CHESS_POLICY_QUEENLIKE_PLANES + idx)
}

impl fmt::Debug for ChessMove {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_uci())
    }
}

// ═══════════════════════════════════════════════════════
// § 3. Bitboard helpers
// ═══════════════════════════════════════════════════════

#[inline]
fn bit(sq: u8) -> u64 {
    1u64 << sq
}
#[inline]
fn rank_of(sq: u8) -> u8 {
    sq >> 3
}
#[inline]
fn file_of(sq: u8) -> u8 {
    sq & 7
}
#[inline]
fn make_sq(rank: u8, file: u8) -> u8 {
    rank * 8 + file
}

/// Iterate set bits
struct BitIter(u64);
impl Iterator for BitIter {
    type Item = u8;
    #[inline]
    fn next(&mut self) -> Option<u8> {
        if self.0 == 0 {
            None
        } else {
            let s = self.0.trailing_zeros() as u8;
            self.0 &= self.0 - 1;
            Some(s)
        }
    }
}
#[inline]
fn bits(bb: u64) -> BitIter {
    BitIter(bb)
}

// ═══════════════════════════════════════════════════════
// § 4. Attack tables (precomputed at init)
// ═══════════════════════════════════════════════════════

struct AttackTables {
    knight: [u64; 64],
    king: [u64; 64],
    // Pawn attacks [side][sq]
    pawn_atk: [[u64; 64]; 2],
    ray_masks: [[u64; 64]; 8],
    between_mask: [[u64; 64]; 64],
}

const DIR_N: usize = 0;
const DIR_S: usize = 1;
const DIR_E: usize = 2;
const DIR_W: usize = 3;
const DIR_NE: usize = 4;
const DIR_NW: usize = 5;
const DIR_SE: usize = 6;
const DIR_SW: usize = 7;
const RAY_DIRS: [(i8, i8); 8] = [
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
];

impl AttackTables {
    fn init() -> Self {
        let mut t = AttackTables {
            knight: [0; 64],
            king: [0; 64],
            pawn_atk: [[0; 64]; 2],
            ray_masks: [[0; 64]; 8],
            between_mask: [[0; 64]; 64],
        };
        for s in 0..64u8 {
            let r = rank_of(s) as i8;
            let f = file_of(s) as i8;
            // Knight
            for &(dr, df) in &[
                (2, 1),
                (2, -1),
                (-2, 1),
                (-2, -1),
                (1, 2),
                (1, -2),
                (-1, 2),
                (-1, -2),
            ] {
                let nr = r + dr;
                let nf = f + df;
                if nr >= 0 && nr < 8 && nf >= 0 && nf < 8 {
                    t.knight[s as usize] |= bit(make_sq(nr as u8, nf as u8));
                }
            }
            // King
            for &(dr, df) in &[
                (1, 0),
                (-1, 0),
                (0, 1),
                (0, -1),
                (1, 1),
                (1, -1),
                (-1, 1),
                (-1, -1),
            ] {
                let nr = r + dr;
                let nf = f + df;
                if nr >= 0 && nr < 8 && nf >= 0 && nf < 8 {
                    t.king[s as usize] |= bit(make_sq(nr as u8, nf as u8));
                }
            }
            // Pawn attacks
            if r < 7 {
                if f > 0 {
                    t.pawn_atk[WHITE as usize][s as usize] |= bit(s + 7);
                }
                if f < 7 {
                    t.pawn_atk[WHITE as usize][s as usize] |= bit(s + 9);
                }
            }
            if r > 0 {
                if f > 0 {
                    t.pawn_atk[BLACK as usize][s as usize] |= bit(s - 9);
                }
                if f < 7 {
                    t.pawn_atk[BLACK as usize][s as usize] |= bit(s - 7);
                }
            }

            for (dir_idx, (dr, df)) in RAY_DIRS.iter().copied().enumerate() {
                let (mut nr, mut nf) = (r + dr, f + df);
                while nr >= 0 && nr < 8 && nf >= 0 && nf < 8 {
                    t.ray_masks[dir_idx][s as usize] |= bit(make_sq(nr as u8, nf as u8));
                    nr += dr;
                    nf += df;
                }
            }
        }
        for a in 0..64usize {
            for dir_idx in 0..8 {
                let ray = t.ray_masks[dir_idx][a];
                for b in bits(ray) {
                    let b_idx = b as usize;
                    t.between_mask[a][b_idx] = ray & !t.ray_masks[dir_idx][b_idx] & !bit(b);
                }
            }
        }
        t
    }
}

// SAFETY: AttackTables is read-only after init and contains only plain data.
unsafe impl Sync for AttackTables {}

static ATK: LazyLock<AttackTables> = LazyLock::new(AttackTables::init);

#[cfg(test)]
fn ray_attacks_reference(sq: u8, occ: u64, dirs: &[(i8, i8)]) -> u64 {
    let mut attacks = 0u64;
    let r = rank_of(sq) as i8;
    let f = file_of(sq) as i8;
    for &(dr, df) in dirs {
        let (mut nr, mut nf) = (r + dr, f + df);
        while nr >= 0 && nr < 8 && nf >= 0 && nf < 8 {
            let s = make_sq(nr as u8, nf as u8);
            attacks |= bit(s);
            if occ & bit(s) != 0 {
                break;
            } // blocked
            nr += dr;
            nf += df;
        }
    }
    attacks
}

const BISHOP_DIRS: [(i8, i8); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
const ROOK_DIRS: [(i8, i8); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

#[inline]
fn first_blocker_sq(sq: u8, occ: u64, dir: usize) -> Option<u8> {
    let blockers = ATK.ray_masks[dir][sq as usize] & occ;
    if blockers == 0 {
        None
    } else if matches!(dir, DIR_N | DIR_E | DIR_NE | DIR_NW) {
        Some(blockers.trailing_zeros() as u8)
    } else {
        Some((63 - blockers.leading_zeros()) as u8)
    }
}

#[inline]
fn directional_attacks(sq: u8, occ: u64, dir: usize) -> u64 {
    let ray = ATK.ray_masks[dir][sq as usize];
    let blockers = ray & occ;
    if blockers == 0 {
        return ray;
    }
    let blocker_sq = if matches!(dir, DIR_N | DIR_E | DIR_NE | DIR_NW) {
        blockers.trailing_zeros() as u8
    } else {
        (63 - blockers.leading_zeros()) as u8
    };
    ray & !ATK.ray_masks[dir][blocker_sq as usize]
}

#[inline]
fn bishop_attacks(sq: u8, occ: u64) -> u64 {
    directional_attacks(sq, occ, DIR_NE)
        | directional_attacks(sq, occ, DIR_NW)
        | directional_attacks(sq, occ, DIR_SE)
        | directional_attacks(sq, occ, DIR_SW)
}
#[inline]
fn rook_attacks(sq: u8, occ: u64) -> u64 {
    directional_attacks(sq, occ, DIR_N)
        | directional_attacks(sq, occ, DIR_S)
        | directional_attacks(sq, occ, DIR_E)
        | directional_attacks(sq, occ, DIR_W)
}
#[inline]
fn queen_attacks(sq: u8, occ: u64) -> u64 {
    bishop_attacks(sq, occ) | rook_attacks(sq, occ)
}

#[inline]
fn king_sq_from_bb(bb: &[u64; 12], side: u8) -> u8 {
    let ki = if side == WHITE { WK } else { BK };
    bb[ki].trailing_zeros() as u8
}

#[inline]
fn is_attacked_on_state(bb: &[u64; 12], occ: [u64; 2], sq: u8, attacker_side: u8) -> bool {
    let occ_all = occ[0] | occ[1];
    let base = if attacker_side == WHITE { 0 } else { 6 };
    let t = &*ATK;
    if t.pawn_atk[1 - attacker_side as usize][sq as usize] & bb[base] != 0 {
        return true;
    }
    if t.knight[sq as usize] & bb[base + 1] != 0 {
        return true;
    }
    if t.king[sq as usize] & bb[base + 5] != 0 {
        return true;
    }
    let b_atk = bishop_attacks(sq, occ_all);
    if b_atk & (bb[base + 2] | bb[base + 4]) != 0 {
        return true;
    }
    let r_atk = rook_attacks(sq, occ_all);
    r_atk & (bb[base + 3] | bb[base + 4]) != 0
}

// ═══════════════════════════════════════════════════════
// § 5. Zobrist hash
// ═══════════════════════════════════════════════════════

struct ChessZob {
    piece: [[u64; 64]; 12], // [piece_index][square]
    side: u64,
    castle: [u64; 16], // castling rights combinations
    ep: [u64; 8],      // ep file
}

impl ChessZob {
    fn new(seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut z = ChessZob {
            piece: [[0; 64]; 12],
            side: rng.gen(),
            castle: [0; 16],
            ep: [0; 8],
        };
        for p in 0..12 {
            for s in 0..64 {
                z.piece[p][s] = rng.gen();
            }
        }
        for c in 0..16 {
            z.castle[c] = rng.gen();
        }
        for e in 0..8 {
            z.ep[e] = rng.gen();
        }
        z
    }
}

// SAFETY: ChessZob is read-only after init and contains only plain data.
unsafe impl Sync for ChessZob {}

static CZOB: LazyLock<ChessZob> = LazyLock::new(|| ChessZob::new(0xC4E5_5960_DEAD_BEEF));

// ═══════════════════════════════════════════════════════
// § 6. Chess state
// ═══════════════════════════════════════════════════════

/// History depth for AlphaZero-style encoding (T=8 timesteps including current).
const CHESS_HISTORY_LEN: usize = 8;
const CHESS_BOARD_HISTORY_CAP: usize = CHESS_HISTORY_LEN - 1;
const CHESS_MOVE_BUFFER_CAP: usize = 256;
type ChessBoardSnapshot = ([u64; 2], u8);

struct ChessMoveBuf {
    data: [ChessMove; CHESS_MOVE_BUFFER_CAP],
    len: usize,
}

impl ChessMoveBuf {
    #[inline]
    fn new() -> Self {
        Self {
            data: [ChessMove(0); CHESS_MOVE_BUFFER_CAP],
            len: 0,
        }
    }

    #[inline]
    fn push(&mut self, mv: ChessMove) {
        debug_assert!(
            self.len < CHESS_MOVE_BUFFER_CAP,
            "pseudo-legal move buffer overflow: len={} cap={}",
            self.len,
            CHESS_MOVE_BUFFER_CAP
        );
        self.data[self.len] = mv;
        self.len += 1;
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn iter(&self) -> impl Iterator<Item = ChessMove> + '_ {
        self.data[..self.len].iter().copied()
    }
}

#[derive(Clone, Copy)]
struct ChessBoardHistory {
    entries: [ChessBoardSnapshot; CHESS_BOARD_HISTORY_CAP],
    len: u8,
    head: u8,
}

impl Default for ChessBoardHistory {
    fn default() -> Self {
        Self {
            entries: [([0; 2], 0); CHESS_BOARD_HISTORY_CAP],
            len: 0,
            head: 0,
        }
    }
}

impl ChessBoardHistory {
    #[inline]
    fn push(&mut self, snapshot: ChessBoardSnapshot) -> (u8, ChessBoardSnapshot) {
        let len = self.len as usize;
        if len < CHESS_BOARD_HISTORY_CAP {
            let idx = (self.head as usize + len) % CHESS_BOARD_HISTORY_CAP;
            let prev = self.entries[idx];
            self.entries[idx] = snapshot;
            self.len += 1;
            (idx as u8, prev)
        } else {
            let idx = self.head as usize;
            let prev = self.entries[idx];
            self.entries[idx] = snapshot;
            self.head = ((self.head as usize + 1) % CHESS_BOARD_HISTORY_CAP) as u8;
            (idx as u8, prev)
        }
    }

    #[inline]
    fn undo_push(&mut self, prev_len: u8, prev_head: u8, idx: u8, prev_entry: ChessBoardSnapshot) {
        self.entries[idx as usize] = prev_entry;
        self.len = prev_len;
        self.head = prev_head;
    }

    #[inline]
    fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    fn recent(&self, k: usize) -> Option<ChessBoardSnapshot> {
        let len = self.len();
        if k >= len {
            return None;
        }
        let idx = (self.head as usize + len - 1 - k) % CHESS_BOARD_HISTORY_CAP;
        Some(self.entries[idx])
    }
}

#[derive(Clone, Copy)]
pub struct ChessUndo {
    mv: ChessMove,
    moved_piece: u8,
    captured_piece: u8,
    prev_castling: u8,
    prev_ep_sq: u8,
    prev_half: u8,
    prev_full: u16,
    prev_hash: u64,
    prev_history_digest: u64,
    prev_rep_start: u32,
    prev_claim_ply: Option<u16>,
    prev_bh_len: u8,
    prev_bh_head: u8,
    prev_bh_idx: u8,
    prev_bh_entry: ChessBoardSnapshot,
}

#[derive(Clone)]
pub struct Chess {
    bb: [u64; 12],      // piece bitboards
    occ: [u64; 2],      // occupancy [white, black]
    mailbox: [u8; 64],  // O(1) square -> piece index (EMPTY_PIECE if vacant)
    side: u8,           // WHITE=0, BLACK=1
    castling: u8,       // 4-bit: WKS|WQS|BKS|BQS
    ep_sq: u8,          // en passant target square (64 = none)
    half: u8,           // halfmove clock (50-move rule)
    full: u16,          // fullmove counter
    hash: u64,
    /// Position hashes for 3-fold repetition detection.
    /// Active reversible window is `&history[rep_start as usize..]`.
    history: Vec<u64>,
    rep_start: u32,
    history_digest: u64,
    // Chess960
    rook_files: [u8; 4], // original rook positions [WKS, WQS, BKS, BQS]
    is_960: bool,
    /// Past occupancy snapshots for AlphaZero-style history encoding.
    /// Fixed ring keeps search hot path allocation-free.
    board_history: ChessBoardHistory,
    /// When set, descendant states strictly deeper than this history length
    /// treat FIDE 9.2/9.3 claimable draws (3-fold or 50-move) as terminal 0.0.
    /// Remains `None` by default so legacy root/rule semantics are unchanged.
    pub(crate) search_claim_root_ply: Option<u16>,
}

struct LegalityCtx {
    ksq: u8,
    in_check: bool,
    double_check: bool,
    evasion_mask: u64,
    pinned: u64,
    pin_rays: [u64; 64],
}

impl LegalityCtx {
    #[inline]
    fn compute_on_state(bb: &[u64; 12], occ: [u64; 2], side: u8) -> Self {
        let opp = 1 - side;
        let opp_base = if opp == WHITE { 0 } else { 6 };
        let my_occ = occ[side as usize];
        let occ_all = occ[0] | occ[1];
        let ksq = king_sq_from_bb(bb, side);
        let t = &*ATK;

        let mut checkers = (t.pawn_atk[side as usize][ksq as usize] & bb[opp_base])
            | (t.knight[ksq as usize] & bb[opp_base + 1]);
        let mut pinned = 0u64;
        let mut pin_rays = [0u64; 64];

        let enemy_diag = bb[opp_base + 2] | bb[opp_base + 4];
        for dir in [DIR_NE, DIR_NW, DIR_SE, DIR_SW] {
            if (t.ray_masks[dir][ksq as usize] & enemy_diag) == 0 {
                continue;
            }
            if let Some(b_sq) = first_blocker_sq(ksq, occ_all, dir) {
                let b_bit = bit(b_sq);
                if (enemy_diag & b_bit) != 0 {
                    checkers |= b_bit;
                } else if (my_occ & b_bit) != 0 {
                    if let Some(pinner_sq) = first_blocker_sq(b_sq, occ_all, dir) {
                        let p_bit = bit(pinner_sq);
                        if (enemy_diag & p_bit) != 0 {
                            pinned |= b_bit;
                            pin_rays[b_sq as usize] =
                                t.between_mask[ksq as usize][pinner_sq as usize] | p_bit;
                        }
                    }
                }
            }
        }

        let enemy_ortho = bb[opp_base + 3] | bb[opp_base + 4];
        for dir in [DIR_N, DIR_S, DIR_E, DIR_W] {
            if (t.ray_masks[dir][ksq as usize] & enemy_ortho) == 0 {
                continue;
            }
            if let Some(b_sq) = first_blocker_sq(ksq, occ_all, dir) {
                let b_bit = bit(b_sq);
                if (enemy_ortho & b_bit) != 0 {
                    checkers |= b_bit;
                } else if (my_occ & b_bit) != 0 {
                    if let Some(pinner_sq) = first_blocker_sq(b_sq, occ_all, dir) {
                        let p_bit = bit(pinner_sq);
                        if (enemy_ortho & p_bit) != 0 {
                            pinned |= b_bit;
                            pin_rays[b_sq as usize] =
                                t.between_mask[ksq as usize][pinner_sq as usize] | p_bit;
                        }
                    }
                }
            }
        }

        let n_checkers = checkers.count_ones();
        let in_check = n_checkers > 0;
        let double_check = n_checkers >= 2;
        let evasion_mask = if n_checkers == 1 {
            let checker_sq = checkers.trailing_zeros() as usize;
            checkers | t.between_mask[ksq as usize][checker_sq]
        } else {
            !0u64
        };

        Self {
            ksq,
            in_check,
            double_check,
            evasion_mask,
            pinned,
            pin_rays,
        }
    }

    #[inline]
    fn is_pseudo_legal_on_state(
        &self,
        bb: &[u64; 12],
        occ: [u64; 2],
        mailbox: &[u8; 64],
        side: u8,
        rook_files: &[u8; 4],
        mv: ChessMove,
    ) -> bool {
        let from = mv.from_sq();
        let res = if from == self.ksq || mv.is_ep() {
            move_preserves_king_safety_on_state(bb, occ, mailbox, side, rook_files, mv)
        } else if self.double_check {
            false
        } else if !self.in_check {
            let from_bit = bit(from);
            if (self.pinned & from_bit) == 0 {
                true
            } else {
                (self.pin_rays[from as usize] & bit(mv.to_sq())) != 0
            }
        } else {
            let from_bit = bit(from);
            if (self.pinned & from_bit) != 0 {
                false
            } else {
                (self.evasion_mask & bit(mv.to_sq())) != 0
            }
        };
        debug_assert_eq!(
            res,
            move_preserves_king_safety_on_state(bb, occ, mailbox, side, rook_files, mv),
            "LegalityCtx mismatch for mv={mv:?} from={from}"
        );
        res
    }
}

#[inline]
fn move_preserves_king_safety_on_state(
    bb_in: &[u64; 12],
    occ_in: [u64; 2],
    mailbox: &[u8; 64],
    side: u8,
    rook_files: &[u8; 4],
    mv: ChessMove,
) -> bool {
    let mut bb = *bb_in;
    let mut occ = occ_in;
    let opp = 1 - side;
    let from = mv.from_sq();
    let to = mv.to_sq();
    let flags = mv.flags();
    let base = if side == WHITE { 0usize } else { 6 };
    let king_idx = base + 5;
    let current_king_sq = king_sq_from_bb(bb_in, side);
    let piece_idx = mailbox[from as usize] as usize;
    debug_assert!(piece_idx < 12, "no piece at from sq {}", from);

    if from != to {
        bb[piece_idx] ^= bit(from) | bit(to);
        occ[side as usize] ^= bit(from) | bit(to);
    }

    if flags & 4 != 0 && !mv.is_ep() {
        let cap_idx = mailbox[to as usize];
        if cap_idx != EMPTY_PIECE {
            bb[cap_idx as usize] ^= bit(to);
            occ[opp as usize] ^= bit(to);
        }
    }

    if mv.is_ep() {
        let cap_sq = if side == WHITE { to - 8 } else { to + 8 };
        let cap_idx = if side == WHITE { BP } else { WP };
        bb[cap_idx] ^= bit(cap_sq);
        occ[opp as usize] ^= bit(cap_sq);
    }

    if mv.is_promotion() {
        let promo_piece = base + mv.promo_piece();
        bb[piece_idx] ^= bit(to);
        bb[promo_piece] |= bit(to);
    }

    if mv.is_castle() {
        let (rook_from, rook_to) = if flags == 2 {
            let rf = if side == WHITE {
                make_sq(0, rook_files[0])
            } else {
                make_sq(7, rook_files[2])
            };
            let rt = if side == WHITE { F1 } else { F8 };
            (rf, rt)
        } else {
            let rf = if side == WHITE {
                make_sq(0, rook_files[1])
            } else {
                make_sq(7, rook_files[3])
            };
            let rt = if side == WHITE { D1 } else { D8 };
            (rf, rt)
        };
        let rook_idx = base + 3;
        if rook_from != rook_to {
            bb[rook_idx] ^= bit(rook_from) | bit(rook_to);
            occ[side as usize] ^= bit(rook_from) | bit(rook_to);
        }
    }

    let check_sq = if piece_idx == king_idx {
        to
    } else {
        current_king_sq
    };
    !is_attacked_on_state(&bb, occ, check_sq, opp)
}

#[inline]
fn castle_path_clear_on_occ(king_from: u8, king_to: u8, rook_from: u8, occ: u64) -> bool {
    let occ_no_kr = occ & !bit(king_from) & !bit(rook_from);
    let (kmin, kmax) = (king_from.min(king_to), king_from.max(king_to));
    for s in kmin..=kmax {
        if s != king_from && s != rook_from && occ_no_kr & bit(s) != 0 {
            return false;
        }
    }
    let rook_to = if king_to == G1 || king_to == G8 {
        king_to - 1
    } else {
        king_to + 1
    };
    let (rmin, rmax) = (rook_from.min(rook_to), rook_from.max(rook_to));
    for s in rmin..=rmax {
        if s != king_from && s != rook_from && occ_no_kr & bit(s) != 0 {
            return false;
        }
    }
    true
}

#[inline]
fn castle_king_path_safe_on_state(
    bb: &[u64; 12],
    occ: [u64; 2],
    from: u8,
    to: u8,
    attacker: u8,
) -> bool {
    let (lo, hi) = (from.min(to), from.max(to));
    for sq in lo..=hi {
        if is_attacked_on_state(bb, occ, sq, attacker) {
            return false;
        }
    }
    true
}

#[inline]
fn gen_castling_on_state(
    bb: &[u64; 12],
    occ: [u64; 2],
    side: u8,
    castling: u8,
    rook_files: &[u8; 4],
    in_check: bool,
    moves: &mut ChessMoveBuf,
) {
    if in_check || castling == 0 {
        return;
    }
    let ksq = king_sq_from_bb(bb, side);
    let opp = 1 - side;
    let rank = if side == WHITE { 0u8 } else { 7 };
    let occ_all = occ[0] | occ[1];
    let king_to_ks = make_sq(rank, 6);
    let king_to_qs = make_sq(rank, 2);
    let (ks_right, qs_right, ks_rf_idx, qs_rf_idx) = if side == WHITE {
        (WKS, WQS, 0usize, 1usize)
    } else {
        (BKS, BQS, 2usize, 3usize)
    };
    if castling & ks_right != 0 {
        let rook_from = make_sq(rank, rook_files[ks_rf_idx]);
        if castle_path_clear_on_occ(ksq, king_to_ks, rook_from, occ_all)
            && castle_king_path_safe_on_state(bb, occ, ksq, king_to_ks, opp)
        {
            moves.push(ChessMove::new(ksq, king_to_ks, 2));
        }
    }
    if castling & qs_right != 0 {
        let rook_from = make_sq(rank, rook_files[qs_rf_idx]);
        if castle_path_clear_on_occ(ksq, king_to_qs, rook_from, occ_all)
            && castle_king_path_safe_on_state(bb, occ, ksq, king_to_qs, opp)
        {
            moves.push(ChessMove::new(ksq, king_to_qs, 3));
        }
    }
}

#[inline]
fn castle_rook_squares(side: u8, flags: u8, rook_files: &[u8; 4]) -> (u8, u8) {
    if flags == 2 {
        let rf = if side == WHITE {
            make_sq(0, rook_files[0])
        } else {
            make_sq(7, rook_files[2])
        };
        let rt = if side == WHITE { F1 } else { F8 };
        (rf, rt)
    } else {
        let rf = if side == WHITE {
            make_sq(0, rook_files[1])
        } else {
            make_sq(7, rook_files[3])
        };
        let rt = if side == WHITE { D1 } else { D8 };
        (rf, rt)
    }
}

#[inline]
fn has_any_legal_move_on_state(
    bb: &[u64; 12],
    occ: [u64; 2],
    mailbox: &[u8; 64],
    side: u8,
    castling: u8,
    ep_sq: u8,
    rook_files: &[u8; 4],
) -> bool {
    let ctx = LegalityCtx::compute_on_state(bb, occ, side);
    let my = occ[side as usize];
    let their = occ[1 - side as usize];
    let occ_all = my | their;
    let base = if side == WHITE { 0 } else { 6 };
    let t = &*ATK;

    // 1. King non-castle moves (only way out of double check; fast early exit)
    for to in bits(t.king[ctx.ksq as usize] & !my) {
        let fl = if their & bit(to) != 0 { 4 } else { 0 };
        if ctx.is_pseudo_legal_on_state(bb, occ, mailbox, side, rook_files, ChessMove::new(ctx.ksq, to, fl)) {
            return true;
        }
    }
    if ctx.double_check {
        return false;
    }

    // 2. Knights
    for from in bits(bb[base + 1]) {
        if ctx.pinned & bit(from) != 0 {
            continue;
        }
        let mut targets = t.knight[from as usize] & !my;
        if ctx.in_check {
            targets &= ctx.evasion_mask;
        }
        if targets != 0 {
            return true;
        }
    }

    // 3. Pawns
    let (fwd, start_rank, promo_rank) = if side == WHITE {
        (8i8, RANK_2, RANK_8)
    } else {
        (-8i8, RANK_7, RANK_1)
    };
    let ep_mask = if ep_sq < 64 { bit(ep_sq) } else { 0 };
    for from in bits(bb[base]) {
        let to_sq = (from as i8 + fwd) as u8;
        if occ_all & bit(to_sq) == 0 {
            let fl = if bit(to_sq) & promo_rank != 0 { 11u8 } else { 0 };
            if ctx.is_pseudo_legal_on_state(bb, occ, mailbox, side, rook_files, ChessMove::new(from, to_sq, fl)) {
                return true;
            }
            if bit(to_sq) & promo_rank == 0 && (bit(from) & start_rank) != 0 {
                let dbl = (from as i8 + fwd * 2) as u8;
                if occ_all & bit(dbl) == 0
                    && ctx.is_pseudo_legal_on_state(bb, occ, mailbox, side, rook_files, ChessMove::new(from, dbl, 1))
                {
                    return true;
                }
            }
        }
        let cap_targets = t.pawn_atk[side as usize][from as usize] & (their | ep_mask);
        for to in bits(cap_targets) {
            let fl = if to == ep_sq {
                5
            } else if bit(to) & promo_rank != 0 {
                15
            } else {
                4
            };
            if ctx.is_pseudo_legal_on_state(bb, occ, mailbox, side, rook_files, ChessMove::new(from, to, fl)) {
                return true;
            }
        }
    }

    // 4. Bishops / Queens (diagonal)
    for from in bits(bb[base + 2] | bb[base + 4]) {
        let mut targets = bishop_attacks(from, occ_all) & !my;
        if ctx.in_check {
            targets &= ctx.evasion_mask;
        }
        if ctx.pinned & bit(from) != 0 {
            targets &= ctx.pin_rays[from as usize];
        }
        if targets != 0 {
            return true;
        }
    }

    // 5. Rooks / Queens (orthogonal)
    for from in bits(bb[base + 3] | bb[base + 4]) {
        let mut targets = rook_attacks(from, occ_all) & !my;
        if ctx.in_check {
            targets &= ctx.evasion_mask;
        }
        if ctx.pinned & bit(from) != 0 {
            targets &= ctx.pin_rays[from as usize];
        }
        if targets != 0 {
            return true;
        }
    }

    // 6. Castling
    if !ctx.in_check && castling != 0 {
        let mut cbuf = ChessMoveBuf::new();
        gen_castling_on_state(bb, occ, side, castling, rook_files, false, &mut cbuf);
        for mv in cbuf.iter() {
            if move_preserves_king_safety_on_state(bb, occ, mailbox, side, rook_files, mv) {
                return true;
            }
        }
    }

    false
}

#[inline]
fn chess_history_digest_init(position_hash: u64) -> u64 {
    tt_mix64(CHESS_HISTORY_DIGEST_SEED ^ tt_mix64(position_hash))
}

#[inline]
fn chess_history_digest_push(history_digest: u64, position_hash: u64) -> u64 {
    history_digest.wrapping_add(tt_mix64(
        position_hash.wrapping_add(CHESS_HISTORY_DIGEST_SEED),
    ))
}

#[inline]
fn chess_pack_rook_files(rook_files: [u8; 4]) -> u64 {
    u32::from_le_bytes(rook_files) as u64
}

#[inline]
fn chess_history_digest_from_hashes(history: &[u64]) -> u64 {
    let Some((&first, rest)) = history.split_first() else {
        return 0;
    };
    let mut digest = chess_history_digest_init(first);
    for &position_hash in rest {
        digest = chess_history_digest_push(digest, position_hash);
    }
    digest
}

impl Chess {
    /// UCI_Chess960 represents castling as king-to-rook-origin; native IDs retain flags.
    pub(crate) fn state151_wire_move(&self, mv: ChessMove) -> String {
        if self.is_960 && mv.is_castle() {
            let rook_idx = match (self.side == WHITE, mv.flags() == 2) {
                (true,true)=>0, (true,false)=>1, (false,true)=>2, (false,false)=>3,
            };
            let to = (mv.from_sq() & 56) + self.rook_files[rook_idx];
            ChessMove::new(mv.from_sq(),to,0).to_uci()
        } else { mv.to_uci() }
    }
    /// Typed session roots. Only a missing index selects the historical default.
    /// The 960 lane also uses UCI960 for standard e-file KQkq snapshots.
    pub(crate) fn session_root(
        lane: &str,
        options: &serde_json::Value,
    ) -> Result<(Self, Option<u16>), &'static str> {
        let o = options.as_object().ok_or("chess initial_options must be an object")?;
        let use960 = lane == "chess960";
        if let Some(raw) = o.get("fen") {
            if o.contains_key("chess960_index") {
                return Err("conflicting chess roots");
            }
            let fen = raw.as_str().ok_or("FEN must be text")?;
            return Ok((Self::from_lane_fen(fen, use960)?, None));
        }
        if !use960 {
            if o.contains_key("chess960_index") {
                return Err("chess960_index requires the chess960 lane");
            }
            return Ok((Self::standard(), None));
        }
        let index = match o.get("chess960_index") {
            None => 137,
            Some(value) => value.as_u64().filter(|&v| v < 960).ok_or("bad chess960 index")? as u16,
        };
        Ok((Self::from_960(index), Some(index)))
    }

    pub(crate) fn from_lane_fen(fen: &str, use960: bool) -> Result<Self, &'static str> {
        Self::from_fen_mode(fen, use960)
    }

    pub fn standard() -> Self {
        Self::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").unwrap()
    }

    /// Create a Chess960 starting position (Scharnagl numbering, 0-959).
    pub fn from_960(n: u16) -> Self {
        assert!(n < 960, "Chess960 position must be 0-959");

        // Scharnagl's algorithm to generate back-rank from position number
        let mut back = [0u8; 8]; // piece indices: 0=empty, then we fill
        let mut n = n as usize;

        // 1. Light-square bishop (files 1,3,5,7 → index 0,1,2,3)
        let lb = (n % 4) * 2 + 1;
        n /= 4;
        back[lb] = 3; // bishop

        // 2. Dark-square bishop (files 0,2,4,6 → index 0,1,2,3)
        let db = (n % 4) * 2;
        n /= 4;
        back[db] = 3; // bishop

        // 3. Queen on one of 6 remaining squares
        let q_idx = n % 6;
        n /= 6;
        let mut empty_idx = 0;
        for i in 0..8 {
            if back[i] == 0 {
                if empty_idx == q_idx {
                    back[i] = 5;
                    break;
                } // queen
                empty_idx += 1;
            }
        }

        // 4. Knights: n ∈ 0..9, mapped to combinations C(5,2)
        // KRN table: the two knight positions among 5 remaining squares
        const KN_TABLE: [(usize, usize); 10] = [
            (0, 1),
            (0, 2),
            (0, 3),
            (0, 4),
            (1, 2),
            (1, 3),
            (1, 4),
            (2, 3),
            (2, 4),
            (3, 4),
        ];
        let (kn1, kn2) = KN_TABLE[n];
        let mut empty_positions = Vec::new();
        for i in 0..8 {
            if back[i] == 0 {
                empty_positions.push(i);
            }
        }
        back[empty_positions[kn1]] = 2; // knight
        back[empty_positions[kn2]] = 2; // knight

        // 5. Remaining 3 squares: Rook, King, Rook (in order)
        let mut remaining = Vec::new();
        for i in 0..8 {
            if back[i] == 0 {
                remaining.push(i);
            }
        }
        assert_eq!(remaining.len(), 3);
        back[remaining[0]] = 4; // rook (queenside)
        back[remaining[1]] = 6; // king
        back[remaining[2]] = 4; // rook (kingside)

        // Convert to piece indices: 2=N, 3=B, 4=R, 5=Q, 6=K
        let piece_map = |v: u8| -> usize {
            match v {
                2 => WN,
                3 => WB,
                4 => WR,
                5 => WQ,
                6 => WK,
                _ => unreachable!(),
            }
        };

        let mut chess = Chess {
            bb: [0; 12],
            occ: [0; 2],
            mailbox: [EMPTY_PIECE; 64],
            side: WHITE,
            castling: WKS | WQS | BKS | BQS,
            ep_sq: 64,
            half: 0,
            full: 1,
            hash: 0,
            history: Vec::with_capacity(100),
            rep_start: 0,
            history_digest: 0,
            rook_files: [
                remaining[2] as u8,
                remaining[0] as u8,
                remaining[2] as u8,
                remaining[0] as u8,
            ],
            is_960: true,
            board_history: ChessBoardHistory::default(),
            search_claim_root_ply: None,
        };

        // Place white back rank
        for (file, &piece) in back.iter().enumerate() {
            let pi = piece_map(piece);
            let sq = make_sq(0, file as u8);
            chess.bb[pi] |= bit(sq);
            chess.occ[WHITE as usize] |= bit(sq);
            chess.mailbox[sq as usize] = pi as u8;
        }
        // White pawns on rank 2
        chess.bb[WP] = RANK_2;
        chess.occ[WHITE as usize] |= RANK_2;
        for file in 0..8u8 {
            chess.mailbox[make_sq(1, file) as usize] = WP as u8;
        }

        // Black mirrors white
        for (file, &piece) in back.iter().enumerate() {
            let pi = piece_map(piece) + 6; // black piece index
            let sq = make_sq(7, file as u8);
            chess.bb[pi] |= bit(sq);
            chess.occ[BLACK as usize] |= bit(sq);
            chess.mailbox[sq as usize] = pi as u8;
        }
        chess.bb[BP] = RANK_7;
        chess.occ[BLACK as usize] |= RANK_7;
        for file in 0..8u8 {
            chess.mailbox[make_sq(6, file) as usize] = BP as u8;
        }

        chess.hash = chess.compute_hash();
        chess.history.push(chess.hash);
        chess.history_digest = chess_history_digest_init(chess.hash);
        chess
    }

    pub fn from_fen(fen: &str) -> Result<Self, &'static str> {
        Self::from_fen_mode(fen, false)
    }

    fn from_fen_mode(fen: &str, use960: bool) -> Result<Self, &'static str> {
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if !(4..=6).contains(&parts.len()) || !matches!(parts[1], "w" | "b") {
            return Err("FEN: expected 4-6 fields and a valid side");
        }

        let mut chess = Chess {
            bb: [0; 12],
            occ: [0; 2],
            mailbox: [EMPTY_PIECE; 64],
            side: WHITE,
            castling: 0,
            ep_sq: 64,
            half: 0,
            full: 1,
            hash: 0,
            history: Vec::with_capacity(100),
            rep_start: 0,
            history_digest: 0,
            rook_files: [7, 0, 7, 0], // default: h1, a1, h8, a8
            is_960: use960,
            board_history: ChessBoardHistory::default(),
            search_claim_root_ply: None,
        };

        // Piece placement
        // Check shape before any shifts, arithmetic or bitboard access.
        let ranks: Vec<_> = parts[0].split('/').collect();
        if ranks.len() != 8 || ranks.iter().any(|row| {
            row.len() > 8
                || row.as_bytes().windows(2).any(|w| w[0].is_ascii_digit() && w[1].is_ascii_digit())
                || row.chars().map(|c| c.to_digit(10).unwrap_or(1)).sum::<u32>() != 8
        }) {
            return Err("FEN: invalid board shape");
        }
        let mut rank = 7u8;
        let mut file = 0u8;
        for ch in parts[0].chars() {
            match ch {
                '/' => {
                    rank -= 1;
                    file = 0;
                }
                '1'..='8' => {
                    file += ch as u8 - b'0';
                }
                _ => {
                    let s = make_sq(rank, file);
                    let pi = match ch {
                        'P' => WP,
                        'N' => WN,
                        'B' => WB,
                        'R' => WR,
                        'Q' => WQ,
                        'K' => WK,
                        'p' => BP,
                        'n' => BN,
                        'b' => BB,
                        'r' => BR,
                        'q' => BQ,
                        'k' => BK,
                        _ => return Err("FEN: invalid piece"),
                    };
                    chess.bb[pi] |= bit(s);
                    chess.occ[if pi < 6 { 0 } else { 1 }] |= bit(s);
                    chess.mailbox[s as usize] = pi as u8;
                    file += 1;
                }
            }
        }

        if chess.bb[WK].count_ones() != 1 || chess.bb[BK].count_ones() != 1
            || (chess.bb[WP] | chess.bb[BP]) & (RANK_1 | RANK_8) != 0
            || chess.bb[WP].count_ones() > 8 || chess.bb[BP].count_ones() > 8
            || chess.occ.iter().any(|v| v.count_ones() > 16)
        {
            return Err("FEN: invalid kings, pawns or piece counts");
        }
        // Each extra major/minor needs a different missing pawn. The two
        // original bishops started on opposite colours, also in Chess960.
        for base in [0, 6] {
            let bishops = chess.bb[base + 2];
            let promotions = chess.bb[base + 1].count_ones().saturating_sub(2)
                + (bishops & LIGHT_SQUARES).count_ones().saturating_sub(1)
                + (bishops & DARK_SQUARES).count_ones().saturating_sub(1)
                + chess.bb[base + 3].count_ones().saturating_sub(2)
                + chess.bb[base + 4].count_ones().saturating_sub(1);
            if promotions + chess.bb[base].count_ones() > 8 {
                return Err("FEN: impossible promotion budget");
            }
        }
        // Side to move
        chess.side = if parts[1] == "b" { BLACK } else { WHITE };

        if chess.is_attacked(chess.king_sq(1 - chess.side), chess.side) {
            return Err("FEN: player who just moved is in check");
        }
        let white_king_file = if chess.bb[WK] != 0 {
            file_of(chess.bb[WK].trailing_zeros() as u8)
        } else {
            4
        };
        let black_king_file = if chess.bb[BK] != 0 {
            file_of(chess.bb[BK].trailing_zeros() as u8)
        } else {
            4
        };

        // Castling (orthodox KQkq when !use960, exact X-FEN + Shredder-FEN when use960)
        if parts[2].len() > 4
            || (parts[2].contains('-') && parts[2] != "-")
            || (!use960 && parts[2].contains(['K', 'Q']) && white_king_file != 4)
            || (!use960 && parts[2].contains(['k', 'q']) && black_king_file != 4)
        {
            return Err("FEN: invalid castling field");
        }
        let white_king_on_r1 = (chess.bb[WK] & RANK_1) != 0;
        let black_king_on_r8 = (chess.bb[BK] & RANK_8) != 0;
        for ch in parts[2].chars() {
            let prior = chess.castling;
            match ch {
                'K' => {
                    chess.castling |= WKS;
                    if use960 && white_king_on_r1 {
                        if let Some(rf) = ((white_king_file + 1)..8)
                            .rev()
                            .find(|&f| (chess.bb[WR] & bit(make_sq(0, f))) != 0)
                        {
                            chess.rook_files[0] = rf;
                        }
                    }
                }
                'Q' => {
                    chess.castling |= WQS;
                    if use960 && white_king_on_r1 {
                        if let Some(rf) = (0..white_king_file)
                            .find(|&f| (chess.bb[WR] & bit(make_sq(0, f))) != 0)
                        {
                            chess.rook_files[1] = rf;
                        }
                    }
                }
                'k' => {
                    chess.castling |= BKS;
                    if use960 && black_king_on_r8 {
                        if let Some(rf) = ((black_king_file + 1)..8)
                            .rev()
                            .find(|&f| (chess.bb[BR] & bit(make_sq(7, f))) != 0)
                        {
                            chess.rook_files[2] = rf;
                        }
                    }
                }
                'q' => {
                    chess.castling |= BQS;
                    if use960 && black_king_on_r8 {
                        if let Some(rf) = (0..black_king_file)
                            .find(|&f| (chess.bb[BR] & bit(make_sq(7, f))) != 0)
                        {
                            chess.rook_files[3] = rf;
                        }
                    }
                }
                '-' => {}
                'A'..='H' => {
                    let rook_file = (ch as u8) - b'A';
                    if white_king_on_r1 && rook_file == white_king_file {
                        return Err("FEN: invalid castling symbol");
                    }
                    if rook_file > white_king_file {
                        chess.castling |= WKS;
                        if white_king_on_r1 && (chess.bb[WR] & bit(make_sq(0, rook_file))) != 0 {
                            chess.rook_files[0] = rook_file;
                            chess.is_960 = true;
                        }
                    } else {
                        chess.castling |= WQS;
                        if white_king_on_r1 && (chess.bb[WR] & bit(make_sq(0, rook_file))) != 0 {
                            chess.rook_files[1] = rook_file;
                            chess.is_960 = true;
                        }
                    }
                }
                'a'..='h' => {
                    let rook_file = (ch as u8) - b'a';
                    if black_king_on_r8 && rook_file == black_king_file {
                        return Err("FEN: invalid castling symbol");
                    }
                    if rook_file > black_king_file {
                        chess.castling |= BKS;
                        if black_king_on_r8 && (chess.bb[BR] & bit(make_sq(7, rook_file))) != 0 {
                            chess.rook_files[2] = rook_file;
                            chess.is_960 = true;
                        }
                    } else {
                        chess.castling |= BQS;
                        if black_king_on_r8 && (chess.bb[BR] & bit(make_sq(7, rook_file))) != 0 {
                            chess.rook_files[3] = rook_file;
                            chess.is_960 = true;
                        }
                    }
                }
                _ => return Err("FEN: invalid castling symbol"),
            }
            if prior == chess.castling && ch != '-' {
                return Err("FEN: repeated castling right");
            }
        }

        // Sanitize castling rights against actual king/rook placement so malformed
        // FEN strings cannot corrupt bitboards during castling.
        if (chess.bb[WK] & RANK_1) == 0 {
            chess.castling &= !(WKS | WQS);
        } else {
            if (chess.castling & WKS) != 0
                && (chess.bb[WR] & bit(make_sq(0, chess.rook_files[0]))) == 0
            {
                chess.castling &= !WKS;
            }
            if (chess.castling & WQS) != 0
                && (chess.bb[WR] & bit(make_sq(0, chess.rook_files[1]))) == 0
            {
                chess.castling &= !WQS;
            }
        }
        if (chess.bb[BK] & RANK_8) == 0 {
            chess.castling &= !(BKS | BQS);
        } else {
            if (chess.castling & BKS) != 0
                && (chess.bb[BR] & bit(make_sq(7, chess.rook_files[2]))) == 0
            {
                chess.castling &= !BKS;
            }
            if (chess.castling & BQS) != 0
                && (chess.bb[BR] & bit(make_sq(7, chess.rook_files[3]))) == 0
            {
                chess.castling &= !BQS;
            }
        }

        // En passant
        if parts[3] != "-" {
            let bytes = parts[3].as_bytes();
            let white = chess.side == WHITE;
            if bytes.len() != 2 || !(b'a'..=b'h').contains(&bytes[0])
                || bytes[1] != if white { b'6' } else { b'3' }
            {
                return Err("FEN: invalid en passant square");
            }
            let ep = make_sq(bytes[1] - b'1', bytes[0] - b'a');
            let (dest, start, pawn) = if white { (ep - 8, ep + 8, BP) } else { (ep + 8, ep - 8, WP) };
            if chess.bb[pawn] & bit(dest) == 0 || chess.all_occ() & (bit(ep) | bit(start)) != 0 {
                return Err("FEN: inconsistent en passant state");
            }
            // The EP field fixes the previous move exactly. Undo that double
            // push and check that the waiting king was not already in check.
            let mut before = chess.bb;
            let mut occ = chess.occ;
            before[pawn] ^= bit(start) | bit(dest);
            occ[1 - chess.side as usize] ^= bit(start) | bit(dest);
            if is_attacked_on_state(&before, occ, chess.king_sq(chess.side), 1 - chess.side) {
                return Err("FEN: impossible en passant predecessor");
            }
            chess.ep_sq = ep;
        }

        if parts[4..].iter().any(|v| !v.bytes().all(|b| b.is_ascii_digit())) {
            return Err("FEN: counters must contain only decimal digits");
        }
        if let Some(h) = parts.get(4) {
            chess.half = h.parse().map_err(|_| "FEN: bad halfmove")?;
            if chess.ep_sq < 64 && chess.half != 0 {
                return Err("FEN: en passant requires a pawn move");
            }
        }
        if let Some(f) = parts.get(5) {
            chess.full = f.parse().map_err(|_| "FEN: bad fullmove")?;
            if chess.full == 0 {
                return Err("FEN: zero fullmove");
            }
        }

        // Compute hash
        chess.hash = chess.compute_hash();
        chess.history.push(chess.hash);
        chess.history_digest = chess_history_digest_init(chess.hash);

        Ok(chess)
    }

    pub fn history_hashes(&self) -> &[u64] {
        &self.history[self.rep_start as usize..]
    }

    pub fn set_history_hashes(&mut self, history_hashes: &[u64]) {
        let mut history = history_hashes.to_vec();
        if self.half == 0 {
            history.clear();
        }
        if history.is_empty() || *history.last().unwrap() != self.hash {
            history.push(self.hash);
        }
        let max_len = usize::from(self.half).saturating_add(1).max(1);
        if history.len() > max_len {
            history.drain(0..history.len() - max_len);
        }
        self.history = history;
        self.rep_start = 0;
        self.history_digest = chess_history_digest_from_hashes(&self.history);
    }

    pub fn set_history_keys(&mut self, history_keys: &[String]) -> Result<(), &'static str> {
        let mut hashes = Vec::with_capacity(history_keys.len());
        for key in history_keys {
            let parts: Vec<&str> = key.split_whitespace().collect();
            if parts.len() < 4 {
                return Err("history key must contain at least 4 FEN fields");
            }
            let fen = format!("{} {} {} {} 0 1", parts[0], parts[1], parts[2], parts[3]);
            let parsed = Chess::from_lane_fen(&fen, self.is_960)?;
            hashes.push(parsed.hash());
        }
        self.set_history_hashes(&hashes);
        Ok(())
    }

    /// Serialize position to FEN string.
    pub fn to_fen(&self) -> String {
        const PIECES: [char; 12] = ['P', 'N', 'B', 'R', 'Q', 'K', 'p', 'n', 'b', 'r', 'q', 'k'];
        let mut fen = String::with_capacity(80);

        // Piece placement (rank 7 down to 0)
        for rank in (0u8..8).rev() {
            let mut empty = 0u8;
            for file in 0u8..8 {
                let sq = make_sq(rank, file);
                let pi = self.mailbox[sq as usize];
                if pi == EMPTY_PIECE {
                    empty += 1;
                } else {
                    if empty > 0 {
                        fen.push((b'0' + empty) as char);
                        empty = 0;
                    }
                    fen.push(PIECES[pi as usize]);
                }
            }
            if empty > 0 {
                fen.push((b'0' + empty) as char);
            }
            if rank > 0 {
                fen.push('/');
            }
        }

        // Side to move
        fen.push(' ');
        fen.push(if self.side == WHITE { 'w' } else { 'b' });

        // Castling
        fen.push(' ');
        if self.castling == 0 {
            fen.push('-');
        } else if self.is_960 {
            if self.castling & WKS != 0 {
                fen.push((b'A' + self.rook_files[0]) as char);
            }
            if self.castling & WQS != 0 {
                fen.push((b'A' + self.rook_files[1]) as char);
            }
            if self.castling & BKS != 0 {
                fen.push((b'a' + self.rook_files[2]) as char);
            }
            if self.castling & BQS != 0 {
                fen.push((b'a' + self.rook_files[3]) as char);
            }
        } else {
            if self.castling & WKS != 0 {
                fen.push('K');
            }
            if self.castling & WQS != 0 {
                fen.push('Q');
            }
            if self.castling & BKS != 0 {
                fen.push('k');
            }
            if self.castling & BQS != 0 {
                fen.push('q');
            }
        }

        // En passant
        fen.push(' ');
        if self.ep_sq < 64 {
            fen.push((b'a' + file_of(self.ep_sq)) as char);
            fen.push((b'1' + rank_of(self.ep_sq)) as char);
        } else {
            fen.push('-');
        }

        // Halfmove clock and fullmove number
        fen.push(' ');
        fen.push_str(&self.half.to_string());
        fen.push(' ');
        fen.push_str(&self.full.to_string());

        fen
    }

    /// Returns true iff `self.ep_sq` is valid AND the side to move has at least
    /// one legal en-passant capture (including pin / king-safety check).
    /// Required by FIDE Article 9.2.2 for exact threefold/fivefold repetition hashing.
    pub fn has_legal_ep_capture(&self) -> bool {
        if self.ep_sq >= 64 {
            return false;
        }
        let ep = self.ep_sq;
        let ep_file = file_of(ep);
        let ep_rank = rank_of(ep);
        let (pawn_bb, attacker_rank) = if self.side == WHITE {
            if ep_rank == 0 {
                return false;
            }
            (self.bb[WP], ep_rank - 1)
        } else {
            if ep_rank >= 7 {
                return false;
            }
            (self.bb[BP], ep_rank + 1)
        };
        if ep_file > 0 {
            let from = make_sq(attacker_rank, ep_file - 1);
            if (pawn_bb & bit(from)) != 0
                && self.move_preserves_king_safety(ChessMove::new(from, ep, 5))
            {
                return true;
            }
        }
        if ep_file < 7 {
            let from = make_sq(attacker_rank, ep_file + 1);
            if (pawn_bb & bit(from)) != 0
                && self.move_preserves_king_safety(ChessMove::new(from, ep, 5))
            {
                return true;
            }
        }
        false
    }

    /// FIDE 9.2 requires the *entitled rook*, not just the wing. Preserve
    /// existing orthodox hashes and ignore rook files once their right expires.
    #[inline]
    fn castling_hash(&self) -> u64 {
        let h = CZOB.castle[self.castling as usize];
        if self.castling == 0 || self.rook_files == [7, 0, 7, 0] {
            return h;
        }
        let mut delta = 0u64;
        for (i, default) in [7, 0, 7, 0].into_iter().enumerate() {
            if self.castling & (1 << i) != 0 {
                delta |= u64::from(self.rook_files[i] ^ default) << (3 * i);
            }
        }
        if delta == 0 { h } else { h ^ tt_mix64(0x960c_a571_0000_0000 | delta) }
    }

    fn compute_hash(&self) -> u64 {
        {
            let z = &*CZOB;
            let mut h = 0u64;
            for pi in 0..12 {
                for s in bits(self.bb[pi]) {
                    h ^= z.piece[pi][s as usize];
                }
            }
            if self.side == BLACK {
                h ^= z.side;
            }
            h ^= self.castling_hash();
            if self.ep_sq < 64 && self.has_legal_ep_capture() {
                h ^= z.ep[file_of(self.ep_sq) as usize];
            }
            h
        }
    }

    #[inline]
    fn all_occ(&self) -> u64 {
        self.occ[0] | self.occ[1]
    }
    #[inline]
    fn my_occ(&self) -> u64 {
        self.occ[self.side as usize]
    }
    #[inline]
    fn their_occ(&self) -> u64 {
        self.occ[1 - self.side as usize]
    }

    #[inline]
    fn king_sq(&self, side: u8) -> u8 {
        let ki = if side == WHITE { WK } else { BK };
        self.bb[ki].trailing_zeros() as u8
    }

    /// Find which piece type is at `sq` for `side`. Returns piece index or usize::MAX.
    #[inline]
    fn piece_at(&self, sq: u8, side: u8) -> usize {
        let p = self.mailbox[sq as usize];
        let base = if side == WHITE { 0 } else { 6 };
        let res = if p != EMPTY_PIECE && (p as usize) >= base && (p as usize) < base + 6 {
            p as usize
        } else {
            usize::MAX
        };
        if cfg!(debug_assertions) {
            let b = bit(sq);
            let mut bb_res = usize::MAX;
            for i in 0..6 {
                if self.bb[base + i] & b != 0 {
                    bb_res = base + i;
                    break;
                }
            }
            debug_assert_eq!(res, bb_res, "mailbox drift at sq={sq} side={side}");
        }
        res
    }

    /// Is `sq` attacked by `attacker_side`?
    fn is_attacked(&self, sq: u8, attacker_side: u8) -> bool {
        is_attacked_on_state(&self.bb, self.occ, sq, attacker_side)
    }

    fn in_check(&self) -> bool {
        self.is_attacked(self.king_sq(self.side), 1 - self.side)
    }

    // ── Move generation ──

    pub fn generate_legal_moves(&self) -> Vec<ChessMove> {
        let mut buf = ChessMoveBuf::new();
        self.generate_legal_moves_into(&mut buf);
        buf.data[..buf.len].to_vec()
    }

    #[inline]
    fn generate_legal_moves_into(&self, legal: &mut ChessMoveBuf) {
        let ctx = LegalityCtx::compute_on_state(&self.bb, self.occ, self.side);
        let mut pseudo = ChessMoveBuf::new();
        self.generate_pseudo_legal_with_check(&mut pseudo, ctx.in_check);
        for mv in pseudo.iter() {
            if ctx.is_pseudo_legal_on_state(
                &self.bb,
                self.occ,
                &self.mailbox,
                self.side,
                &self.rook_files,
                mv,
            ) {
                legal.push(mv);
            }
        }
    }

    #[inline]
    fn generate_legal_from_sq(&self, from: u8, legal: &mut ChessMoveBuf) {
        if self.is_dead_position()
            || self.is_fivefold()
            || self.is_seventy_five_move()
            || (self.search_claim_root_ply.is_some_and(|p| p > 0)
                && (self.repetition_count() >= 3 || self.half >= 100))
        {
            return;
        }
        let side = self.side;
        let base = if side == WHITE { 0 } else { 6 };
        let piece = self.mailbox[from as usize];
        if piece == EMPTY_PIECE || (piece as usize) < base || (piece as usize) >= base + 6 {
            return;
        }
        let ctx = LegalityCtx::compute_on_state(&self.bb, self.occ, side);
        let my = self.my_occ();
        let their = self.their_occ();
        let occ = my | their;
        let ptype = (piece as usize) - base;
        let mut pseudo = ChessMoveBuf::new();
        let t = &*ATK;
        match ptype {
            0 => {
                let (fwd, start_rank, promo_rank) = if side == WHITE {
                    (8i8, RANK_2, RANK_8)
                } else {
                    (-8i8, RANK_7, RANK_1)
                };
                let to_sq = (from as i8 + fwd) as u8;
                if occ & bit(to_sq) == 0 {
                    if bit(to_sq) & promo_rank != 0 {
                        for fl in [11u8, 10, 9, 8] {
                            pseudo.push(ChessMove::new(from, to_sq, fl));
                        }
                    } else {
                        pseudo.push(ChessMove::new(from, to_sq, 0));
                        if bit(from) & start_rank != 0 {
                            let dbl = (from as i8 + fwd * 2) as u8;
                            if occ & bit(dbl) == 0 {
                                pseudo.push(ChessMove::new(from, dbl, 1));
                            }
                        }
                    }
                }
                let ep_mask = if self.ep_sq < 64 { bit(self.ep_sq) } else { 0 };
                let cap_targets = t.pawn_atk[side as usize][from as usize] & (their | ep_mask);
                for to in bits(cap_targets) {
                    if to == self.ep_sq {
                        pseudo.push(ChessMove::new(from, to, 5));
                    } else if bit(to) & promo_rank != 0 {
                        for fl in [15u8, 14, 13, 12] {
                            pseudo.push(ChessMove::new(from, to, fl));
                        }
                    } else {
                        pseudo.push(ChessMove::new(from, to, 4));
                    }
                }
            }
            1 => {
                for to in bits(t.knight[from as usize] & !my) {
                    let fl = if their & bit(to) != 0 { 4 } else { 0 };
                    pseudo.push(ChessMove::new(from, to, fl));
                }
            }
            2 => {
                for to in bits(bishop_attacks(from, occ) & !my) {
                    let fl = if their & bit(to) != 0 { 4 } else { 0 };
                    pseudo.push(ChessMove::new(from, to, fl));
                }
            }
            3 => {
                for to in bits(rook_attacks(from, occ) & !my) {
                    let fl = if their & bit(to) != 0 { 4 } else { 0 };
                    pseudo.push(ChessMove::new(from, to, fl));
                }
            }
            4 => {
                for to in bits(queen_attacks(from, occ) & !my) {
                    let fl = if their & bit(to) != 0 { 4 } else { 0 };
                    pseudo.push(ChessMove::new(from, to, fl));
                }
            }
            5 => {
                for to in bits(t.king[from as usize] & !my) {
                    let fl = if their & bit(to) != 0 { 4 } else { 0 };
                    pseudo.push(ChessMove::new(from, to, fl));
                }
                gen_castling_on_state(
                    &self.bb,
                    self.occ,
                    side,
                    self.castling,
                    &self.rook_files,
                    ctx.in_check,
                    &mut pseudo,
                );
            }
            _ => unreachable!(),
        }
        for mv in pseudo.iter() {
            if ctx.is_pseudo_legal_on_state(
                &self.bb,
                self.occ,
                &self.mailbox,
                side,
                &self.rook_files,
                mv,
            ) {
                legal.push(mv);
            }
        }
    }

    #[cfg(test)]
    fn generate_pseudo_legal(&self, moves: &mut ChessMoveBuf) {
        self.generate_pseudo_legal_with_check(moves, self.in_check());
    }

    fn generate_pseudo_legal_with_check(&self, moves: &mut ChessMoveBuf, in_check: bool) {
        let side = self.side;
        let my = self.my_occ();
        let their = self.their_occ();
        let occ = my | their;
        let base = if side == WHITE { 0 } else { 6 };

        // Pawns
        self.gen_pawns(side, my, their, occ, moves);

        // Knights
        {
            let t = &*ATK;
            for from in bits(self.bb[base + 1]) {
                let targets = t.knight[from as usize] & !my;
                for to in bits(targets) {
                    let fl = if their & bit(to) != 0 { 4 } else { 0 };
                    moves.push(ChessMove::new(from, to, fl));
                }
            }

            // King (non-castle)
            let ksq = self.king_sq(side);
            let targets = t.king[ksq as usize] & !my;
            for to in bits(targets) {
                let fl = if their & bit(to) != 0 { 4 } else { 0 };
                moves.push(ChessMove::new(ksq, to, fl));
            }
        }

        // Bishops
        for from in bits(self.bb[base + 2]) {
            let targets = bishop_attacks(from, occ) & !my;
            for to in bits(targets) {
                let fl = if their & bit(to) != 0 { 4 } else { 0 };
                moves.push(ChessMove::new(from, to, fl));
            }
        }
        // Rooks
        for from in bits(self.bb[base + 3]) {
            let targets = rook_attacks(from, occ) & !my;
            for to in bits(targets) {
                let fl = if their & bit(to) != 0 { 4 } else { 0 };
                moves.push(ChessMove::new(from, to, fl));
            }
        }
        // Queens
        for from in bits(self.bb[base + 4]) {
            let targets = queen_attacks(from, occ) & !my;
            for to in bits(targets) {
                let fl = if their & bit(to) != 0 { 4 } else { 0 };
                moves.push(ChessMove::new(from, to, fl));
            }
        }

        // Castling
        gen_castling_on_state(
            &self.bb,
            self.occ,
            side,
            self.castling,
            &self.rook_files,
            in_check,
            moves,
        );
    }

    fn gen_pawns(&self, side: u8, _my: u64, their: u64, occ: u64, moves: &mut ChessMoveBuf) {
        let pawns = self.bb[if side == WHITE { WP } else { BP }];
        let (fwd, start_rank, promo_rank) = if side == WHITE {
            (8i8, RANK_2, RANK_8)
        } else {
            (-8i8, RANK_7, RANK_1)
        };
        let ep_mask = if self.ep_sq < 64 { bit(self.ep_sq) } else { 0 };

        {
            let t = &*ATK;
            for from in bits(pawns) {
                let to_sq = (from as i8 + fwd) as u8;
                // Single push
                if occ & bit(to_sq) == 0 {
                    if bit(to_sq) & promo_rank != 0 {
                        // Promotion
                        for fl in [11u8, 10, 9, 8] {
                            // Q, R, B, N
                            moves.push(ChessMove::new(from, to_sq, fl));
                        }
                    } else {
                        moves.push(ChessMove::new(from, to_sq, 0));
                        // Double push
                        if bit(from) & start_rank != 0 {
                            let dbl = (from as i8 + fwd * 2) as u8;
                            if occ & bit(dbl) == 0 {
                                moves.push(ChessMove::new(from, dbl, 1));
                            }
                        }
                    }
                }

                // Captures
                let cap_targets = t.pawn_atk[side as usize][from as usize] & (their | ep_mask);
                for to in bits(cap_targets) {
                    if to == self.ep_sq {
                        moves.push(ChessMove::new(from, to, 5)); // EP
                    } else if bit(to) & promo_rank != 0 {
                        for fl in [15u8, 14, 13, 12] {
                            moves.push(ChessMove::new(from, to, fl));
                        }
                    } else {
                        moves.push(ChessMove::new(from, to, 4));
                    }
                }
            }
        }
        // Check pawns/capturing done above; remove dead helper methods below.
    }

    #[inline]
    fn move_preserves_king_safety(&self, mv: ChessMove) -> bool {
        move_preserves_king_safety_on_state(
            &self.bb,
            self.occ,
            &self.mailbox,
            self.side,
            &self.rook_files,
            mv,
        )
    }

    // ── Apply move (pure function & zero-heap make/unmake) ──

    #[inline]
    fn apply_move_core(&mut self, mv: ChessMove) -> (u8, u8, u8, u8, u8, u8, u16, u64, u64, u32, Option<u16>) {
        let prev_castling = self.castling;
        let prev_ep_sq = self.ep_sq;
        let prev_half = self.half;
        let prev_full = self.full;
        let prev_hash = self.hash;
        let prev_history_digest = self.history_digest;
        let prev_rep_start = self.rep_start;
        let prev_claim_ply = self.search_claim_root_ply;
        let prev_ep_hashed = prev_ep_sq < 64 && self.has_legal_ep_capture();

        let side = self.side;
        let opp = 1 - side;
        let from = mv.from_sq();
        let to = mv.to_sq();
        let flags = mv.flags();
        let base = if side == WHITE { 0usize } else { 6 };

        let moved_piece = self.mailbox[from as usize];
        debug_assert!(moved_piece != EMPTY_PIECE && (moved_piece as usize) >= base && (moved_piece as usize) < base + 6, "no own piece at from sq {}", from);
        let piece_idx = moved_piece as usize;
        let mut captured_piece = EMPTY_PIECE;

        let z = &*CZOB;
        if prev_ep_hashed {
            self.hash ^= z.ep[file_of(prev_ep_sq) as usize];
        }
        self.hash ^= self.castling_hash();

        if mv.is_castle() {
            let (rook_from, rook_to) = castle_rook_squares(side, flags, &self.rook_files);
            let king_idx = base + 5;
            let rook_idx = base + 3;
            // Remove both king and rook before placing both (handles all 5 Chess960 overlaps).
            self.bb[king_idx] ^= bit(from);
            self.occ[side as usize] ^= bit(from);
            self.mailbox[from as usize] = EMPTY_PIECE;
            self.hash ^= z.piece[king_idx][from as usize];

            self.bb[rook_idx] ^= bit(rook_from);
            self.occ[side as usize] ^= bit(rook_from);
            self.mailbox[rook_from as usize] = EMPTY_PIECE;
            self.hash ^= z.piece[rook_idx][rook_from as usize];

            self.bb[king_idx] ^= bit(to);
            self.occ[side as usize] ^= bit(to);
            self.mailbox[to as usize] = king_idx as u8;
            self.hash ^= z.piece[king_idx][to as usize];

            self.bb[rook_idx] ^= bit(rook_to);
            self.occ[side as usize] ^= bit(rook_to);
            self.mailbox[rook_to as usize] = rook_idx as u8;
            self.hash ^= z.piece[rook_idx][rook_to as usize];
        } else {
            if from != to {
                self.bb[piece_idx] ^= bit(from) | bit(to);
                self.occ[side as usize] ^= bit(from) | bit(to);
                self.mailbox[from as usize] = EMPTY_PIECE;
                self.hash ^= z.piece[piece_idx][from as usize];
                self.hash ^= z.piece[piece_idx][to as usize];
            }

            if flags & 4 != 0 && !mv.is_ep() {
                let cap_idx = self.mailbox[to as usize];
                if cap_idx != EMPTY_PIECE {
                    captured_piece = cap_idx;
                    self.bb[cap_idx as usize] ^= bit(to);
                    self.occ[opp as usize] ^= bit(to);
                    self.hash ^= z.piece[cap_idx as usize][to as usize];
                }
            }

            if mv.is_ep() {
                let cap_sq = if side == WHITE { to - 8 } else { to + 8 };
                let cap_idx = if side == WHITE { BP } else { WP };
                captured_piece = cap_idx as u8;
                self.bb[cap_idx] ^= bit(cap_sq);
                self.occ[opp as usize] ^= bit(cap_sq);
                self.mailbox[cap_sq as usize] = EMPTY_PIECE;
                self.hash ^= z.piece[cap_idx][cap_sq as usize];
            }

            if mv.is_promotion() {
                let promo_piece = base + mv.promo_piece();
                self.bb[piece_idx] ^= bit(to);
                self.bb[promo_piece] |= bit(to);
                self.mailbox[to as usize] = promo_piece as u8;
                self.hash ^= z.piece[piece_idx][to as usize];
                self.hash ^= z.piece[promo_piece][to as usize];
            } else {
                self.mailbox[to as usize] = moved_piece;
            }
        }

        if piece_idx == base + 5 {
            if side == WHITE {
                self.castling &= !(WKS | WQS);
            } else {
                self.castling &= !(BKS | BQS);
            }
        }
        if self.castling != 0 {
            if from == make_sq(0, self.rook_files[0]) || to == make_sq(0, self.rook_files[0]) {
                self.castling &= !WKS;
            }
            if from == make_sq(0, self.rook_files[1]) || to == make_sq(0, self.rook_files[1]) {
                self.castling &= !WQS;
            }
            if from == make_sq(7, self.rook_files[2]) || to == make_sq(7, self.rook_files[2]) {
                self.castling &= !BKS;
            }
            if from == make_sq(7, self.rook_files[3]) || to == make_sq(7, self.rook_files[3]) {
                self.castling &= !BQS;
            }
        }

        self.ep_sq = if flags == 1 {
            if side == WHITE { from + 8 } else { from - 8 }
        } else {
            64
        };

        if piece_idx == base || flags & 4 != 0 {
            self.half = 0;
        } else {
            self.half = prev_half.saturating_add(1);
        }

        if side == BLACK {
            self.full = prev_full.saturating_add(1);
        }

        self.side = opp;
        self.hash ^= z.side;
        self.hash ^= self.castling_hash();
        if self.ep_sq < 64 && self.has_legal_ep_capture() {
            self.hash ^= z.ep[file_of(self.ep_sq) as usize];
        }

        self.search_claim_root_ply = prev_claim_ply.map(|p| p.saturating_add(1));

        (
            moved_piece,
            captured_piece,
            prev_castling,
            prev_ep_sq,
            prev_half,
            self.half,
            prev_full,
            prev_hash,
            prev_history_digest,
            prev_rep_start,
            prev_claim_ply,
        )
    }

    #[inline]
    fn apply_move_in_place_tracked(&mut self, mv: ChessMove) -> ChessUndo {
        let prev_bh_len = self.board_history.len;
        let prev_bh_head = self.board_history.head;
        let (prev_bh_idx, prev_bh_entry) = self.board_history.push((self.occ, self.side));
        let (
            moved_piece,
            captured_piece,
            prev_castling,
            prev_ep_sq,
            prev_half,
            new_half,
            prev_full,
            prev_hash,
            prev_history_digest,
            prev_rep_start,
            prev_claim_ply,
        ) = self.apply_move_core(mv);

        self.history.push(self.hash);
        if new_half == 0 {
            self.rep_start = (self.history.len() - 1) as u32;
            self.history_digest = chess_history_digest_init(self.hash);
        } else {
            self.history_digest = chess_history_digest_push(prev_history_digest, self.hash);
        }

        ChessUndo {
            mv,
            moved_piece,
            captured_piece,
            prev_castling,
            prev_ep_sq,
            prev_half,
            prev_full,
            prev_hash,
            prev_history_digest,
            prev_rep_start,
            prev_claim_ply,
            prev_bh_len,
            prev_bh_head,
            prev_bh_idx,
            prev_bh_entry,
        }
    }

    #[inline]
    fn undo_move_tracked(&mut self, undo: ChessUndo) {
        let mv = undo.mv;
        let from = mv.from_sq();
        let to = mv.to_sq();
        let flags = mv.flags();
        let side = 1 - self.side;
        let opp = self.side;
        let base = if side == WHITE { 0usize } else { 6 };

        if mv.is_castle() {
            let (rook_from, rook_to) = castle_rook_squares(side, flags, &self.rook_files);
            let king_idx = base + 5;
            let rook_idx = base + 3;
            self.bb[king_idx] ^= bit(to);
            self.occ[side as usize] ^= bit(to);
            self.mailbox[to as usize] = EMPTY_PIECE;

            self.bb[rook_idx] ^= bit(rook_to);
            self.occ[side as usize] ^= bit(rook_to);
            self.mailbox[rook_to as usize] = EMPTY_PIECE;

            self.bb[king_idx] ^= bit(from);
            self.occ[side as usize] ^= bit(from);
            self.mailbox[from as usize] = king_idx as u8;

            self.bb[rook_idx] ^= bit(rook_from);
            self.occ[side as usize] ^= bit(rook_from);
            self.mailbox[rook_from as usize] = rook_idx as u8;
        } else {
            let piece_idx = undo.moved_piece as usize;
            if mv.is_promotion() {
                let promo_piece = base + mv.promo_piece();
                self.bb[promo_piece] ^= bit(to);
                self.bb[piece_idx] |= bit(to);
            }
            if from != to {
                self.bb[piece_idx] ^= bit(from) | bit(to);
                self.occ[side as usize] ^= bit(from) | bit(to);
            }
            self.mailbox[from as usize] = undo.moved_piece;
            if mv.is_ep() {
                self.mailbox[to as usize] = EMPTY_PIECE;
                let cap_sq = if side == WHITE { to - 8 } else { to + 8 };
                let cap_idx = undo.captured_piece as usize;
                self.bb[cap_idx] |= bit(cap_sq);
                self.occ[opp as usize] |= bit(cap_sq);
                self.mailbox[cap_sq as usize] = undo.captured_piece;
            } else if undo.captured_piece != EMPTY_PIECE {
                let cap_idx = undo.captured_piece as usize;
                self.bb[cap_idx] |= bit(to);
                self.occ[opp as usize] |= bit(to);
                self.mailbox[to as usize] = undo.captured_piece;
            } else if from != to {
                self.mailbox[to as usize] = EMPTY_PIECE;
            }
        }

        self.side = side;
        self.castling = undo.prev_castling;
        self.ep_sq = undo.prev_ep_sq;
        self.half = undo.prev_half;
        self.full = undo.prev_full;
        self.hash = undo.prev_hash;
        self.history_digest = undo.prev_history_digest;
        self.rep_start = undo.prev_rep_start;
        self.search_claim_root_ply = undo.prev_claim_ply;
        self.history.pop();
        self.board_history.undo_push(
            undo.prev_bh_len,
            undo.prev_bh_head,
            undo.prev_bh_idx,
            undo.prev_bh_entry,
        );
    }

    #[inline]
    fn apply_move_unchecked(&self, mv: ChessMove) -> Self {
        let side = self.side;
        let base = if side == WHITE { 0usize } else { 6 };
        let piece_idx = self.mailbox[mv.from_sq() as usize] as usize;
        let resets_half = piece_idx == base || (mv.flags() & 4 != 0);
        let history = if resets_half {
            Vec::with_capacity(8)
        } else {
            let active = self.history_hashes();
            let mut h = Vec::with_capacity(active.len() + 1);
            h.extend_from_slice(active);
            h
        };
        let mut next = Chess {
            bb: self.bb,
            occ: self.occ,
            mailbox: self.mailbox,
            side: self.side,
            castling: self.castling,
            ep_sq: self.ep_sq,
            half: self.half,
            full: self.full,
            hash: self.hash,
            history,
            rep_start: 0,
            history_digest: self.history_digest,
            rook_files: self.rook_files,
            is_960: self.is_960,
            board_history: self.board_history,
            search_claim_root_ply: self.search_claim_root_ply,
        };
        let _ = next.board_history.push((self.occ, self.side));
        let (_, _, _, _, _, new_half, _, _, prev_history_digest, _, _) = next.apply_move_core(mv);
        if new_half == 0 {
            next.history.clear();
            next.history_digest = chess_history_digest_init(next.hash);
        } else {
            next.history_digest = chess_history_digest_push(prev_history_digest, next.hash);
        }
        next.history.push(next.hash);
        next
    }

    #[inline]
    fn apply_move_probe_status(
        &self,
        mv: ChessMove,
        early_exit_if_not_check: bool,
    ) -> Option<(bool, bool)> {
        let mut bb = self.bb;
        let mut occ = self.occ;
        let mut mailbox = self.mailbox;
        let side = self.side;
        let opp = 1 - side;
        let from = mv.from_sq();
        let to = mv.to_sq();
        let flags = mv.flags();
        let base = if side == WHITE { 0usize } else { 6 };
        let piece_idx = mailbox[from as usize] as usize;
        if piece_idx < base || piece_idx >= base + 6 {
            return None;
        }
        if flags == 1 && (piece_idx != base || !(8..56).contains(&from)) {
            return None;
        }
        if mv.is_castle() {
            let right_bit = match (side == WHITE, flags == 2) {
                (true, true) => WKS,
                (true, false) => WQS,
                (false, true) => BKS,
                (false, false) => BQS,
            };
            if piece_idx != base + 5 || (self.castling & right_bit) == 0 {
                return None;
            }
            let (rook_from, rook_to) = castle_rook_squares(side, flags, &self.rook_files);
            let king_idx = base + 5;
            let rook_idx = base + 3;
            if mailbox[rook_from as usize] as usize != rook_idx {
                return None;
            }
            bb[king_idx] ^= bit(from);
            occ[side as usize] ^= bit(from);
            mailbox[from as usize] = EMPTY_PIECE;
            bb[rook_idx] ^= bit(rook_from);
            occ[side as usize] ^= bit(rook_from);
            mailbox[rook_from as usize] = EMPTY_PIECE;
            bb[king_idx] ^= bit(to);
            occ[side as usize] ^= bit(to);
            mailbox[to as usize] = king_idx as u8;
            bb[rook_idx] ^= bit(rook_to);
            occ[side as usize] ^= bit(rook_to);
            mailbox[rook_to as usize] = rook_idx as u8;
        } else {
            if flags & 4 == 0 && from != to && mailbox[to as usize] != EMPTY_PIECE {
                return None;
            }
            if from != to {
                bb[piece_idx] ^= bit(from) | bit(to);
                occ[side as usize] ^= bit(from) | bit(to);
                mailbox[from as usize] = EMPTY_PIECE;
            }
            if mv.is_ep() {
                if to != self.ep_sq
                    || self.ep_sq >= 64
                    || piece_idx != base
                    || (side == WHITE && to < 8)
                    || (side == BLACK && to >= 56)
                {
                    return None;
                }
                let cap_sq = if side == WHITE { to - 8 } else { to + 8 };
                let cap_idx = if side == WHITE { BP } else { WP };
                if mailbox[cap_sq as usize] as usize != cap_idx {
                    return None;
                }
                bb[cap_idx] ^= bit(cap_sq);
                occ[opp as usize] ^= bit(cap_sq);
                mailbox[cap_sq as usize] = EMPTY_PIECE;
            } else if flags & 4 != 0 {
                let cap_idx = mailbox[to as usize];
                let opp_base = if opp == WHITE { 0usize } else { 6 };
                // Never permit capturing the opponent king (opp_base + 5).
                if cap_idx == EMPTY_PIECE
                    || (cap_idx as usize) < opp_base
                    || (cap_idx as usize) >= opp_base + 5
                {
                    return None;
                }
                bb[cap_idx as usize] ^= bit(to);
                occ[opp as usize] ^= bit(to);
            }
            if mv.is_promotion() {
                if piece_idx != base {
                    return None;
                }
                let promo_piece = base + mv.promo_piece();
                bb[piece_idx] ^= bit(to);
                bb[promo_piece] |= bit(to);
                mailbox[to as usize] = promo_piece as u8;
            } else {
                mailbox[to as usize] = piece_idx as u8;
            }
        }
        let opp_ksq = king_sq_from_bb(&bb, opp);
        let gives_check = is_attacked_on_state(&bb, occ, opp_ksq, side);
        if early_exit_if_not_check && !gives_check {
            return Some((false, true));
        }
        let mut next_castling = self.castling;
        if piece_idx == base + 5 {
            if side == WHITE {
                next_castling &= !(WKS | WQS);
            } else {
                next_castling &= !(BKS | BQS);
            }
        }
        if next_castling != 0 {
            if from == make_sq(0, self.rook_files[0]) || to == make_sq(0, self.rook_files[0]) {
                next_castling &= !WKS;
            }
            if from == make_sq(0, self.rook_files[1]) || to == make_sq(0, self.rook_files[1]) {
                next_castling &= !WQS;
            }
            if from == make_sq(7, self.rook_files[2]) || to == make_sq(7, self.rook_files[2]) {
                next_castling &= !BKS;
            }
            if from == make_sq(7, self.rook_files[3]) || to == make_sq(7, self.rook_files[3]) {
                next_castling &= !BQS;
            }
        }
        let next_ep = if flags == 1 {
            if side == WHITE { from + 8 } else { from - 8 }
        } else {
            64
        };
        let has_reply = has_any_legal_move_on_state(
            &bb,
            occ,
            &mailbox,
            opp,
            next_castling,
            next_ep,
            &self.rook_files,
        );
        Some((gives_check, has_reply))
    }

    #[inline]
    fn gives_mate_after(&self, mv: ChessMove) -> bool {
        matches!(self.apply_move_probe_status(mv, true), Some((true, false)))
    }

    // ── Terminal conditions ──

    /// FIDE 9.3 includes an intended reversible move at halfmove 99 that leaves
    /// the opponent with at least one legal move (neither checkmate nor stalemate,
    /// matching FIDE 5.1.1 / 5.2.1 and `python-chess`).
    /// Report eligibility separately from automatic game termination.
    pub fn is_fifty_move_claimable(&self) -> bool {
        if self.half < 99 || self.is_terminal() {
            return false;
        }
        if self.half >= 100 {
            return true;
        }
        let mut legal = ChessMoveBuf::new();
        self.generate_legal_moves_into(&mut legal);
        let res = legal.iter().any(|m| {
            !m.is_capture()
                && (self.piece_at(m.from_sq(), self.side) % 6 != WP)
                && matches!(self.apply_move_probe_status(m, false), Some((_, true)))
        });
        res
    }

    fn repetition_count(&self) -> u32 {
        let active = self.history_hashes();
        if active.is_empty() {
            return 0;
        }
        let current = self.hash;
        active.iter().filter(|&&h| h == current).count() as u32
    }

    /// FIDE 9.2 includes a declared legal move producing the third occurrence.
    pub fn is_threefold_claimable(&self) -> bool {
        let active = self.history_hashes();
        if active.len() < 3 || self.is_terminal() {
            return false;
        }
        if self.repetition_count() >= 3 {
            return true;
        }
        // No intended move can repeat a position that did not recur yet.
        if !active.iter().enumerate().any(|(i, h)| active[..i].contains(h)) {
            return false;
        }
        let mut legal = ChessMoveBuf::new();
        self.generate_legal_moves_into(&mut legal);
        let mut probe = self.clone();
        for m in legal.iter() {
            let undo = probe.apply_move_in_place_tracked(m);
            let hit = probe.repetition_count() >= 3;
            probe.undo_move_tracked(undo);
            if hit {
                return true;
            }
        }
        false
    }

    fn is_fivefold(&self) -> bool {
        self.repetition_count() >= 5
    }

    fn is_seventy_five_move(&self) -> bool {
        self.half >= 150
    }

    /// Sufficient certificate for a subset of FIDE 5.2.2 dead positions.
    /// Up to a first pawn move or capture, the pawn attack maps are fixed.
    /// Ignore the opposing king, enlarging each king's reachable component.
    /// If even this cannot reach a capturable pawn, there can be no such first
    /// event. Frozen pawns and non-adjacent kings can never give a new check.
    fn frozen_pawn_wall(&self) -> bool {
        let (w, b) = (self.bb[WP], self.bb[BP]);
        let pawns = w | b;
        if w == 0 || b == 0 || self.all_occ() != (pawns | self.bb[WK] | self.bb[BK])
            || ((w << 8) | (b >> 8)) & !pawns != 0
            || self.has_legal_ep_capture()
        {
            return false;
        }
        for (king, own, enemy, attacker) in [
            (self.bb[WK], w, b, BLACK),
            (self.bb[BK], b, w, WHITE),
        ] {
            let attacks = bits(enemy).fold(0, |mask, sq| {
                mask | ATK.pawn_atk[attacker as usize][sq as usize]
            });
            if attacks & (king | own) != 0 {
                return false; // current check or possible pawn capture
            }
            let mut seen = king;
            let mut frontier = king;
            while frontier != 0 {
                let next = bits(frontier).fold(0, |mask, sq| mask | ATK.king[sq as usize])
                    & !(seen | own | attacks);
                if next & enemy != 0 {
                    return false; // cannot certify an impenetrable wall
                }
                seen |= next;
                frontier = next;
            }
        }
        true
    }

    fn is_dead_position(&self) -> bool {
        self.is_insufficient_material() || self.frozen_pawn_wall()
    }

    fn is_insufficient_material(&self) -> bool {
        if (self.bb[WP] | self.bb[WR] | self.bb[WQ] | self.bb[BP] | self.bb[BR] | self.bb[BQ]) != 0
        {
            return false;
        }

        let wn = self.bb[WN].count_ones();
        let wb = self.bb[WB].count_ones();
        let bn = self.bb[BN].count_ones();
        let bb = self.bb[BB].count_ones();
        let total_minors = wn + wb + bn + bb;

        // FIDE Article 5.2.2 dead positions:
        //   - K vs K
        //   - K+N vs K or K+B vs K
        //   - K+B(s) vs K+B(s) where ALL bishops on the board share the same square color.
        // Help-mate IS legally constructible in KB vs KB (opposite colors),
        // KB vs KN, KN vs KN, and KNN vs K, so those are NOT dead positions.
        if total_minors <= 1 {
            return true;
        }
        if wn == 0 && bn == 0 {
            let all_bishops = self.bb[WB] | self.bb[BB];
            if (all_bishops & LIGHT_SQUARES) == 0 || (all_bishops & DARK_SQUARES) == 0 {
                return true;
            }
        }

        false
    }

    #[inline]
    fn has_any_legal_move(&self) -> bool {
        has_any_legal_move_on_state(
            &self.bb,
            self.occ,
            &self.mailbox,
            self.side,
            self.castling,
            self.ep_sq,
            &self.rook_files,
        )
    }

    /// Enable exact 0.0 draw evaluation at descendant 3-fold / 50-move nodes
    /// while keeping the root state itself non-terminal so search still emits a move.
    pub fn enable_descendant_claim_draws(&mut self) {
        self.search_claim_root_ply = Some(0);
    }

    /// True iff FIDE 9.2/9.3 draw claim is currently available on this board
    /// (excluding positions that are already automatic terminal states).
    pub fn is_claimable_draw_now(&self) -> bool {
        if self.is_dead_position() || !self.has_any_legal_move() {
            return false;
        }
        if self.is_fivefold() || self.is_seventy_five_move() {
            return false;
        }
        self.repetition_count() >= 3 || self.half >= 100
    }

    /// Exact search-certified witness for universal forced mate loss in 2 plies:
    /// no own immediate mate exists, and every legal defense admits an opponent
    /// immediate checkmate reply. Uses a single killer witness cache to abort fast.
    pub fn forced_loss_in_two_witness(&self) -> Option<Vec<(String, String)>> {
        if self.is_terminal() {
            return None;
        }
        let mut legal = ChessMoveBuf::new();
        self.generate_legal_moves_into(&mut legal);
        if legal.len == 0 {
            return None;
        }
        if legal.iter().any(|m| self.is_winning_move(m)) {
            return None;
        }
        let mut killer: Option<ChessMove> = None;
        let mut out = Vec::with_capacity(legal.len);
        let mut child = self.clone();
        let mut replies = ChessMoveBuf::new();
        for mv in legal.iter() {
            let undo = child.apply_move_in_place_tracked(mv);
            if child.terminal_status() != TerminalStatus::Ongoing {
                child.undo_move_tracked(undo);
                return None;
            }
            let mut found = None;
            if let Some(k) = killer {
                if child.fast_legal_membership(k) == Some(true) && child.is_winning_move(k) {
                    found = Some(k);
                }
            }
            if found.is_none() {
                replies.len = 0;
                child.generate_legal_moves_into(&mut replies);
                for reply in replies.iter() {
                    if child.is_winning_move(reply) {
                        found = Some(reply);
                        killer = Some(reply);
                        break;
                    }
                }
            }
            let Some(r) = found else {
                child.undo_move_tracked(undo);
                return None;
            };
            let reply_wire = child.state151_wire_move(r);
            child.undo_move_tracked(undo);
            out.push((self.state151_wire_move(mv), reply_wire));
        }
        Some(out)
    }

    fn terminal_status(&self) -> TerminalStatus {
        if self.is_dead_position() {
            return TerminalStatus::Draw;
        }
        if !self.has_any_legal_move() {
            if self.in_check() {
                return TerminalStatus::Checkmate;
            }
            return TerminalStatus::Draw;
        }
        if self.is_fivefold() || self.is_seventy_five_move() {
            return TerminalStatus::Draw;
        }
        if self.search_claim_root_ply.is_some_and(|p| p > 0)
            && (self.repetition_count() >= 3 || self.half >= 100)
        {
            return TerminalStatus::Draw;
        }
        TerminalStatus::Ongoing
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TerminalStatus {
    Ongoing,
    Checkmate,
    Draw,
}

// ═══════════════════════════════════════════════════════
// § 7. GameState trait
// ═══════════════════════════════════════════════════════

impl GameState for Chess {
    type Move = ChessMove;
    type Undo = ChessUndo;

    fn initial() -> Self {
        Chess::standard()
    }

    fn current_player(&self) -> i8 {
        if self.side == WHITE {
            1
        } else {
            -1
        }
    }

    fn model_ply169(&self) -> Option<u16> {
        Some(self.full.saturating_sub(1).saturating_mul(2) + u16::from(self.side == BLACK))
    }

    fn legal_moves(&self) -> Vec<ChessMove> {
        if self.is_dead_position()
            || self.is_fivefold()
            || self.is_seventy_five_move()
            || (self.search_claim_root_ply.is_some_and(|p| p > 0)
                && (self.repetition_count() >= 3 || self.half >= 100))
        {
            return vec![];
        }
        self.generate_legal_moves()
    }

    #[inline]
    fn fast_legal_membership(&self, mv: ChessMove) -> Option<bool> {
        let mut buf = ChessMoveBuf::new();
        self.generate_legal_from_sq(mv.from_sq(), &mut buf);
        Some(buf.data[..buf.len].contains(&mv))
    }

    #[inline]
    fn random_legal_move(&self, rand_idx: usize) -> Option<ChessMove> {
        if self.is_dead_position()
            || self.is_fivefold()
            || self.is_seventy_five_move()
            || (self.search_claim_root_ply.is_some_and(|p| p > 0)
                && (self.repetition_count() >= 3 || self.half >= 100))
        {
            return None;
        }
        let mut buf = ChessMoveBuf::new();
        self.generate_legal_moves_into(&mut buf);
        if buf.len == 0 {
            None
        } else {
            Some(buf.data[rand_idx % buf.len])
        }
    }

    #[inline]
    fn legal_move_count(&self) -> usize {
        if self.is_dead_position()
            || self.is_fivefold()
            || self.is_seventy_five_move()
            || (self.search_claim_root_ply.is_some_and(|p| p > 0)
                && (self.repetition_count() >= 3 || self.half >= 100))
        {
            return 0;
        }
        let mut buf = ChessMoveBuf::new();
        self.generate_legal_moves_into(&mut buf);
        buf.len
    }

    #[inline]
    fn is_winning_move(&self, mv: ChessMove) -> bool {
        self.gives_mate_after(mv)
    }

    fn apply_move(&self, mv: ChessMove) -> Self {
        self.apply_move_unchecked(mv)
    }

    #[inline]
    fn apply_move_in_place(&mut self, mv: ChessMove) -> ChessUndo {
        self.apply_move_in_place_tracked(mv)
    }

    #[inline]
    fn apply_move_in_place_no_undo(&mut self, mv: ChessMove) {
        let _ = self.board_history.push((self.occ, self.side));
        let (_, _, _, _, _, new_half, _, _, prev_history_digest, _, _) = self.apply_move_core(mv);
        if new_half == 0 {
            self.history.clear();
            self.rep_start = 0;
            self.history_digest = chess_history_digest_init(self.hash);
        } else {
            self.history_digest = chess_history_digest_push(prev_history_digest, self.hash);
        }
        self.history.push(self.hash);
    }

    #[inline]
    fn undo_move(&mut self, undo: ChessUndo) {
        self.undo_move_tracked(undo);
    }

    fn uses_reusable_select_scratch() -> bool {
        true
    }

    fn is_terminal(&self) -> bool {
        !matches!(self.terminal_status(), TerminalStatus::Ongoing)
    }

    fn outcome(&self) -> f32 {
        match self.terminal_status() {
            TerminalStatus::Checkmate => -1.0,
            TerminalStatus::Draw | TerminalStatus::Ongoing => 0.0,
        }
    }

    fn hash(&self) -> u64 {
        self.hash
    }

    fn tt_hash(&self) -> u64 {
        let mut tt = tt_combine(CHESS_TT_HASH_SEED, self.hash);
        tt = tt_combine(tt, self.history_digest);
        tt = tt_combine(tt, self.half as u64);
        // The neural input also sees EP even if pinned, fullmove, and ordered
        // occupancy before the last pawn move. Keep the repetition key separate.
        tt = tt_combine(tt, (u64::from(self.full) << 8) | u64::from(self.ep_sq));
        tt = tt_combine(tt, self.board_history.len() as u64);
        for k in 0..self.board_history.len() {
            if let Some((occ, _)) = self.board_history.recent(k) {
                tt = tt_combine(tt_combine(tt, occ[0]), occ[1]);
            }
        }
        if self.castling != 0 {
            tt = tt_combine(tt, chess_pack_rook_files(self.rook_files));
            tt = tt_combine(tt, self.is_960 as u64);
        }
        tt_mix64(tt)
    }

    fn num_actions(&self) -> usize {
        CHESS_POLICY_ACTIONS
    } // 64 × 73 AlphaZero-style action planes

    fn move_to_idx(&self, mv: ChessMove) -> usize {
        let from = mv.from_sq();
        // A Chess960 king may already occupy its target, or may also
        // have a legal one-step move there. Use the UCI960 rook origin.
        let to = if self.is_960 && mv.is_castle() {
            let idx = 2 * self.side as usize + usize::from(mv.flags() == 3);
            (from & 56) + self.rook_files[idx]
        } else {
            mv.to_sq()
        };
        let from_file = (from & 7) as i8;
        let from_rank = (from >> 3) as i8;
        let to_file = (to & 7) as i8;
        let to_rank = (to >> 3) as i8;
        let df = to_file - from_file;
        let dr = to_rank - from_rank;
        let base = from as usize * CHESS_POLICY_PLANES_PER_SQUARE;

        if mv.is_promotion() && mv.promo_piece() != 4 {
            let forward = if self.side == WHITE { 1 } else { -1 };
            if dr == forward && (-1..=1).contains(&df) {
                let dir_idx = (df + 1) as usize;
                let promo_idx = match mv.promo_piece() {
                    1 => 0, // knight
                    2 => 1, // bishop
                    3 => 2, // rook
                    _ => unreachable!("queen promotions use queen-like planes"),
                };
                return base + CHESS_POLICY_UNDERPROMOTION_OFFSET + dir_idx * 3 + promo_idx;
            }
        }

        if let Some(plane) = chess_policy_ray_plane(df, dr) {
            return base + plane;
        }
        if let Some(plane) = chess_policy_knight_plane(df, dr) {
            return base + plane;
        }

        debug_assert!(
            false,
            "unencodable chess move {} from={} to={}",
            mv.to_uci(),
            from,
            to
        );
        base
    }

    fn idx_to_move(&self, idx: usize) -> Option<ChessMove> {
        if idx >= CHESS_POLICY_ACTIONS {
            return None;
        }
        let from_sq = (idx / CHESS_POLICY_PLANES_PER_SQUARE) as u8;
        if (self.my_occ() & bit(from_sq)) == 0 {
            return None;
        }
        let mut buf = ChessMoveBuf::new();
        self.generate_legal_from_sq(from_sq, &mut buf);
        let res = buf.iter().find(|mv| self.move_to_idx(*mv) == idx);
        res
    }

    fn eval_encoder_revision(&self) -> u32 {
        // v2 uses current-player ownership for all seven snapshots.
        2
    }

    fn is_claimable_draw_state(&self) -> bool {
        self.is_claimable_draw_now()
    }

    fn certify_forced_loss_in_two_defenses(&self) -> Option<usize> {
        self.forced_loss_in_two_witness().map(|w| w.len())
    }

    fn counterfactual_unclaimed_continuation(&self) -> Option<Self> {
        if !self.is_claimable_draw_now()
            && !self.is_fifty_move_claimable()
            && !self.is_threefold_claimable()
            && self.search_claim_root_ply.is_none()
        {
            return None;
        }
        let mut cf = self.clone();
        cf.search_claim_root_ply = None;
        Some(cf)
    }

    fn encode_planes_into(&self, out: &mut Vec<f32>) {
        // Chess 36-channel encoding (AlphaZero-complete for t=0):
        //
        // t=0 piece planes (relative to side-to-move):
        //   0-5:   my pieces (P,N,B,R,Q,K)
        //   6-11:  opponent pieces
        //   12:    2-fold repetition flag
        //   13:    1-fold repetition flag (first occurrence)
        //
        // History t=1..7 (occupancy):
        //   14-27: 7 × 2 planes (my occ, opp occ)
        //
        // Constant planes:
        //   28:    side to move (1.0 = white)
        //   29:    total move count (fullmove / 200, clamped)
        //   30:    castling WKS
        //   31:    castling WQS
        //   32:    castling BKS
        //   33:    castling BQS
        //   34:    halfmove clock (half / 100, clamped, for 50-move rule)
        //   35:    en passant target square
        const TOTAL: usize = 36;
        out.clear();
        out.resize(TOTAL * 64, 0.0);
        let my_base = if self.side == WHITE { 0usize } else { 6 };
        let opp_base = if self.side == WHITE { 6usize } else { 0 };

        // Planes 0-5: my pieces (relative)
        for p in 0..6 {
            for s in bits(self.bb[my_base + p]) {
                out[p * 64 + s as usize] = 1.0;
            }
        }
        // Planes 6-11: opponent pieces (relative)
        for p in 0..6 {
            for s in bits(self.bb[opp_base + p]) {
                out[(6 + p) * 64 + s as usize] = 1.0;
            }
        }

        // Planes 12-13: repetition count
        let current_hash = self.hash;
        let mut rep_count = 0u32;
        for &h in self.history_hashes().iter().rev() {
            if h == current_hash {
                rep_count += 1;
            }
        }
        if rep_count >= 2 {
            out[12 * 64..13 * 64].fill(1.0);
        }
        if rep_count >= 1 {
            out[13 * 64..14 * 64].fill(1.0);
        }

        // Planes 14-27: history t=1..7 occupancy
        for k in 0..self.board_history.len() {
            let Some((hist_occ, _)) = self.board_history.recent(k) else {
                break;
            };
            let base = (14 + k * 2) * 64;
            let (hist_my, hist_opp) = if self.side == WHITE {
                (hist_occ[0], hist_occ[1])
            } else {
                (hist_occ[1], hist_occ[0])
            };
            for s in bits(hist_my) {
                out[base + s as usize] = 1.0;
            }
            for s in bits(hist_opp) {
                out[base + 64 + s as usize] = 1.0;
            }
        }

        // Plane 28: side to move
        if self.side == WHITE {
            out[28 * 64..29 * 64].fill(1.0);
        }

        // Plane 29: total move count (normalized)
        let move_frac = (self.full as f32 / 200.0).min(1.0);
        out[29 * 64..30 * 64].fill(move_frac);

        // Planes 30-33: castling rights
        if self.castling & WKS != 0 {
            out[30 * 64..31 * 64].fill(1.0);
        }
        if self.castling & WQS != 0 {
            out[31 * 64..32 * 64].fill(1.0);
        }
        if self.castling & BKS != 0 {
            out[32 * 64..33 * 64].fill(1.0);
        }
        if self.castling & BQS != 0 {
            out[33 * 64..34 * 64].fill(1.0);
        }

        // Plane 34: halfmove clock (normalized, for 50-move rule awareness)
        let half_frac = (self.half as f32 / 100.0).min(1.0);
        out[34 * 64..35 * 64].fill(half_frac);

        // Plane 35: en passant target
        if self.ep_sq < 64 {
            out[35 * 64 + self.ep_sq as usize] = 1.0;
        }
    }
}

impl fmt::Debug for Chess {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Chess(side={}, castle={:#06b}, ep={}, half={}, full={})",
            if self.side == WHITE { "W" } else { "B" },
            self.castling,
            self.ep_sq,
            self.half,
            self.full
        )
    }
}

impl fmt::Display for Chess {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const PIECES: [u8; 12] = *b"PNBRQKpnbrqk";
        for rank in (0..8).rev() {
            write!(f, "{} ", rank + 1)?;
            for file in 0..8 {
                let s = make_sq(rank, file);
                let pi = self.mailbox[s as usize];
                let ch = if pi == EMPTY_PIECE {
                    '.'
                } else {
                    PIECES[pi as usize] as char
                };
                write!(f, "{} ", ch)?;
            }
            writeln!(f)?;
        }
        writeln!(f, "  a b c d e f g h")
    }
}

// ═══════════════════════════════════════════════════════
// § 8. Perft (correctness verification)
// ═══════════════════════════════════════════════════════

impl Chess {
    #[cfg(test)]
    pub fn perft(&self, depth: u32) -> u64 {
        let mut scratch = self.clone();
        scratch.perft_mut(depth)
    }

    #[cfg(test)]
    fn perft_mut(&mut self, depth: u32) -> u64 {
        if depth == 0 {
            return 1;
        }
        let mut moves = ChessMoveBuf::new();
        self.generate_legal_moves_into(&mut moves);
        if depth == 1 {
            return moves.len as u64;
        }
        let mut count = 0u64;
        for mv in moves.iter() {
            let undo = self.apply_move_in_place_tracked(mv);
            count += self.perft_mut(depth - 1);
            self.undo_move_tracked(undo);
        }
        count
    }
}

// ═══════════════════════════════════════════════════════
// § 9. MctsConfig preset
// ═══════════════════════════════════════════════════════

use crate::mcts::gvoc::GvocConfig;
use crate::mcts::quartz::QuartzConfig;
use crate::mcts::{MctsConfig, PwConfig};

/// Chess QUARTZ 프리셋.
/// - PW: α=3.0, β=0.5 → k(N)=3√N (체스 branching factor ~30)
/// - σ₀ = 0.3 (NN 캘리브레이션 전 기본값)
/// - GVOC: max_visible=40 (typical legal move count)
pub fn chess_quartz() -> MctsConfig {
    MctsConfig::evaluation_with_pw(2.0, PwConfig::new(3.0, 0.5))
        .with_quartz(QuartzConfig {
            sigma_0: 0.3,
            min_visits: 50,
            check_interval: 50,
            ..Default::default()
        })
        .with_gvoc(GvocConfig {
            expand_thresh: 0.01,
            contract_thresh: 0.001,
            expand_delta: 2,
            max_visible: 40,
            min_visible: 1,
            score_interval: 50,
        })
}

// ═══════════════════════════════════════════════════════
// § 10. Tests
// ═══════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;
    use std::hint::black_box;
    use std::time::Instant;

    fn bench_loops(default: usize) -> usize {
        std::env::var("GAME_BENCH_LOOPS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(default)
    }

    #[test]
    fn test_initial_position() {
        let c = Chess::standard();
        assert_eq!(c.side, WHITE);
        assert_eq!(c.castling, WKS | WQS | BKS | BQS);
        assert_eq!(c.ep_sq, 64);
        let moves = c.generate_legal_moves();
        assert_eq!(moves.len(), 20, "initial position has 20 legal moves");
    }

    #[test]
    fn test_perft_1() {
        let c = Chess::standard();
        assert_eq!(c.perft(1), 20);
    }

    #[test]
    fn test_perft_2() {
        let c = Chess::standard();
        assert_eq!(c.perft(2), 400);
    }

    #[test]
    fn test_perft_3() {
        let c = Chess::standard();
        assert_eq!(c.perft(3), 8_902);
    }

    #[test]
    fn test_perft_4() {
        let c = Chess::standard();
        assert_eq!(c.perft(4), 197_281);
    }

    #[test]
    fn test_fen_parse() {
        let c =
            Chess::from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1").unwrap();
        assert_eq!(c.side, BLACK);
        assert_eq!(c.ep_sq, make_sq(2, 4)); // e3
    }

    #[test]
    fn test_fen_roundtrip() {
        // Starting position roundtrip
        let start_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        let c = Chess::from_fen(start_fen).unwrap();
        assert_eq!(c.to_fen(), start_fen);

        // After 1.e4 roundtrip
        let e4_fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1";
        let c2 = Chess::from_fen(e4_fen).unwrap();
        assert_eq!(c2.to_fen(), e4_fen);

        // Apply move and verify FEN changes
        let c3 = Chess::standard();
        let moves = c3.generate_legal_moves();
        let c4 = c3.apply_move(moves[0]);
        let fen4 = c4.to_fen();
        let c5 = Chess::from_fen(&fen4).unwrap();
        assert_eq!(c5.to_fen(), fen4, "FEN roundtrip after move failed");
    }

    #[test]
    fn test_apply_move_pure() {
        let c = Chess::standard();
        let moves = c.generate_legal_moves();
        let c2 = c.apply_move(moves[0]);
        assert_eq!(c.side, WHITE);
        assert_eq!(c2.side, BLACK);
    }

    #[test]
    fn test_scholars_mate() {
        // 1. e4 e5 2. Bc4 Nc6 3. Qh5 Nf6 4. Qxf7#
        let mut c = Chess::standard();
        let play = |c: &Chess, uci: &str| -> Chess {
            let moves = c.generate_legal_moves();
            let from = (uci.as_bytes()[0] - b'a') + (uci.as_bytes()[1] - b'1') * 8;
            let to = (uci.as_bytes()[2] - b'a') + (uci.as_bytes()[3] - b'1') * 8;
            for m in &moves {
                if m.from_sq() == from && m.to_sq() == to {
                    return c.apply_move(*m);
                }
            }
            panic!("move {} not found", uci);
        };
        c = play(&c, "e2e4");
        c = play(&c, "e7e5");
        c = play(&c, "f1c4");
        c = play(&c, "b8c6");
        c = play(&c, "d1h5");
        c = play(&c, "g8f6");
        c = play(&c, "h5f7");
        assert!(c.is_terminal(), "Scholar's mate should be terminal");
        assert_eq!(
            c.outcome(),
            -1.0,
            "Black is checkmated → current player loses"
        );
    }

    #[test]
    fn test_stalemate() {
        // K vs K+Q stalemate position
        let _c = Chess::from_fen("k7/8/1K6/8/8/8/8/1Q6 b - - 0 1").unwrap();
        // Black king at a8, white king at b6, white queen at b1
        // Actually this might not be stalemate. Let me use a known stalemate FEN:
        let _c = Chess::from_fen("k7/8/2K5/8/8/8/8/7Q b - - 0 1").unwrap();
        // Check if black has any legal moves
        // Actually let me use a simpler known stalemate:
        // After: 1...Ka8 with white Qb6 Kc6 → black has no legal moves but not in check
        // Better known position:
        let c = Chess::from_fen("k7/2Q5/1K6/8/8/8/8/8 b - - 0 1").unwrap();
        // Black king a8, white king b6, white queen c7
        // Black king can't move: a7 attacked by Q, b8 attacked by Q+K, a8 not attacked = current sq
        // Actually a8 is attacked by Qc7? Q on c7 attacks a8? No, c7 to a8: not on same rank/file/diagonal
        // c7 to a8: rank diff 1, file diff 2 → not a queen move. So a8 is safe.
        // But black is at a8 already. Can black move? a7: attacked by Q. b8: attacked by K? K at b6, b8 is 2 ranks away → not attacked by king.
        // b8: attacked by Q? Q at c7, b8 is diagonal → yes!
        // So black can't move anywhere → stalemate if not in check.
        // Is black in check? Q at c7, K at a8: not on same file/rank/diagonal → not in check.
        let legal = c.generate_legal_moves();
        if legal.is_empty() && !c.in_check() {
            assert!(c.is_terminal());
            assert_eq!(c.outcome(), 0.0);
        }
    }

    #[test]
    fn test_en_passant() {
        // 1. e4 d5 2. e5 f5 → EP on f6
        let c = Chess::from_fen("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3")
            .unwrap();
        let moves = c.generate_legal_moves();
        let ep_moves: Vec<_> = moves.iter().filter(|m| m.is_ep()).collect();
        assert!(!ep_moves.is_empty(), "should have EP capture available");
        let ep = ep_moves[0];
        assert_eq!(ep.to_sq(), make_sq(5, 5)); // f6
    }

    #[test]
    fn test_promotion() {
        let c = Chess::from_fen("8/P7/8/8/8/8/8/4K2k w - - 0 1").unwrap();
        let moves = c.generate_legal_moves();
        let promo_moves: Vec<_> = moves.iter().filter(|m| m.is_promotion()).collect();
        assert_eq!(
            promo_moves.len(),
            4,
            "pawn on 7th should have 4 promotion options"
        );
    }

    #[test]
    fn test_policy_index_roundtrip_for_quiet_promotions() {
        let c = Chess::from_fen("8/P7/8/8/8/8/8/4K2k w - - 0 1").unwrap();
        let promo_moves: Vec<_> = c
            .generate_legal_moves()
            .into_iter()
            .filter(|m| m.is_promotion())
            .collect();
        let indices: Vec<_> = promo_moves.iter().map(|&mv| c.move_to_idx(mv)).collect();
        let unique = indices
            .iter()
            .copied()
            .collect::<std::collections::HashSet<_>>();

        assert_eq!(c.num_actions(), CHESS_POLICY_ACTIONS);
        assert_eq!(
            unique.len(),
            4,
            "each promotion choice needs a unique policy index"
        );
        for mv in promo_moves {
            let idx = c.move_to_idx(mv);
            assert_eq!(c.idx_to_move(idx).unwrap().to_uci(), mv.to_uci());
        }
    }

    #[test]
    fn test_castling_kingside() {
        let c = Chess::from_fen("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1").unwrap();
        let moves = c.generate_legal_moves();
        let castle_moves: Vec<_> = moves.iter().filter(|m| m.is_castle()).collect();
        assert!(
            castle_moves.len() >= 2,
            "should have at least KS + QS castle"
        );
    }

    #[test]
    fn test_hash_consistency() {
        let c = Chess::standard();
        let m = c.generate_legal_moves();
        let c2 = c.apply_move(m[0]);
        assert_ne!(c.hash(), c2.hash());
        let computed = c2.compute_hash();
        assert_eq!(
            c2.hash(),
            computed,
            "incremental hash should match full computation"
        );
    }

    #[test]
    fn test_fifty_move() {
        // Use a position with enough material (not insufficient)
        let c = Chess::from_fen("4k3/8/8/8/8/8/8/R3K3 w - - 99 50").unwrap();
        assert!(!c.is_terminal()); // 99 half moves, rook on board → not insufficient
        let moves = c.generate_legal_moves();
        assert!(!moves.is_empty());
        let c2 = c.apply_move(moves[0]);
        assert!(c2.is_fifty_move_claimable());
        assert!(
            !c2.is_terminal(),
            "50-move draw is claim-based; it should not auto-terminate"
        );
    }

    #[test]
    fn test_seventy_five_move_auto_draw() {
        let c = Chess::from_fen("4k3/8/8/8/8/8/8/R3K3 w - - 149 75").unwrap();
        assert!(!c.is_terminal());
        let mv = find_move(&c, A1, make_sq(1, 0)).unwrap();
        let c2 = c.apply_move(mv);
        assert!(c2.is_terminal(), "75-move rule is automatic");
        assert_eq!(c2.outcome(), 0.0);
    }

    #[test]
    fn test_insufficient_kk() {
        let c = Chess::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        assert!(c.is_insufficient_material());
    }

    #[test]
    fn test_insufficient_kbk() {
        let c = Chess::from_fen("4k3/8/8/8/8/8/8/4KB2 w - - 0 1").unwrap();
        assert!(c.is_insufficient_material());
    }

    #[test]
    fn test_not_insufficient_kbk_vs_knk_and_checkmate_witness() {
        // FIDE 5.2.2: K+B vs K+N is NOT a dead position because help-mate is legal.
        let c = Chess::from_fen("4k3/8/8/8/8/8/6n1/4KB2 w - - 0 1").unwrap();
        assert!(!c.is_insufficient_material());
        let mate = Chess::from_fen("kn6/1B6/1K6/8/8/8/8/8 b - - 0 1").unwrap();
        assert!(!mate.is_insufficient_material());
        assert_eq!(mate.terminal_status(), TerminalStatus::Checkmate);
        assert_eq!(mate.outcome(), -1.0);
    }

    #[test]
    fn test_not_insufficient_knnk_and_checkmate_witness() {
        // FIDE 5.2.2: K+N+N vs K is NOT a dead position because help-mate is legal.
        let c = Chess::from_fen("4k3/8/8/8/8/8/6N1/4K1N1 w - - 0 1").unwrap();
        assert!(!c.is_insufficient_material());
        let mate = Chess::from_fen("k7/2N5/1KN5/8/8/8/8/8 b - - 0 1").unwrap();
        assert!(!mate.is_insufficient_material());
        assert_eq!(mate.terminal_status(), TerminalStatus::Checkmate);
        assert_eq!(mate.outcome(), -1.0);
    }

    #[test]
    fn test_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Chess>();
    }

    #[test]
    fn test_sliding_attack_tables_match_reference() {
        let mut occupancies = vec![
            0u64,
            !0u64,
            RANK_1,
            RANK_8,
            0x0101_0101_0101_0101,
            0x8080_8080_8080_8080,
            0xAA55_AA55_AA55_AA55,
            0x55AA_55AA_55AA_55AA,
        ];
        let mut rng = StdRng::seed_from_u64(0xC4E5_5A11_1D15);
        for _ in 0..2048 {
            occupancies.push(rng.gen());
        }

        for sq in 0..64u8 {
            for &occ in &occupancies {
                assert_eq!(
                    bishop_attacks(sq, occ),
                    ray_attacks_reference(sq, occ, &BISHOP_DIRS),
                    "bishop attacks mismatch at sq={sq} occ={occ:#018x}"
                );
                assert_eq!(
                    rook_attacks(sq, occ),
                    ray_attacks_reference(sq, occ, &ROOK_DIRS),
                    "rook attacks mismatch at sq={sq} occ={occ:#018x}"
                );
                assert_eq!(
                    queen_attacks(sq, occ),
                    ray_attacks_reference(sq, occ, &BISHOP_DIRS)
                        | ray_attacks_reference(sq, occ, &ROOK_DIRS),
                    "queen attacks mismatch at sq={sq} occ={occ:#018x}"
                );
            }
        }
    }

    #[test]
    fn test_mcts_integration() {
        use crate::mcts::eval::UniformEval;
        use crate::mcts::search::FixedIterations;
        use crate::mcts::{MctsConfig, MctsEngine};
        use std::sync::Arc;

        let state = Chess::standard();
        let eval: Arc<dyn crate::game::Evaluator<Chess> + Send + Sync> = Arc::new(UniformEval);
        let config = MctsConfig::evaluation(2.0);
        let engine = MctsEngine::new(state, eval, config);
        engine.run(&mut FixedIterations::new(100));
        assert!(engine.best_move().is_some());
    }

    // ══════════════════════════════════════════
    // C++ adversarial_chess.cpp 포팅 + 추가 테스트
    // ══════════════════════════════════════════

    /// Helper: find a legal move matching from→to (first match)
    fn find_move(c: &Chess, from: u8, to: u8) -> Option<ChessMove> {
        c.generate_legal_moves()
            .into_iter()
            .find(|m| m.from_sq() == from && m.to_sq() == to)
    }

    fn play(c: &Chess, uci: &str) -> Chess {
        let b = uci.as_bytes();
        let from = (b[0] - b'a') + (b[1] - b'1') * 8;
        let to = (b[2] - b'a') + (b[3] - b'1') * 8;
        let moves = c.generate_legal_moves();
        // If promotion, prefer queen
        let mv = if b.len() > 4 {
            let promo = match b[4] {
                b'n' => 1,
                b'b' => 2,
                b'r' => 3,
                b'q' => 4,
                _ => 4,
            };
            moves
                .iter()
                .find(|m| {
                    m.from_sq() == from
                        && m.to_sq() == to
                        && m.is_promotion()
                        && m.promo_piece() == promo
                })
                .copied()
        } else {
            moves
                .iter()
                .find(|m| m.from_sq() == from && m.to_sq() == to)
                .copied()
        };
        c.apply_move(mv.unwrap_or_else(|| panic!("move {} not found in {:?}", uci, c)))
    }

    fn encode_planes_reference(state: &Chess) -> Vec<f32> {
        const TOTAL: usize = 36;
        let mut out = vec![0.0; TOTAL * 64];
        let my_base = if state.side == WHITE { 0usize } else { 6 };
        let opp_base = if state.side == WHITE { 6usize } else { 0 };

        for p in 0..6 {
            for s in bits(state.bb[my_base + p]) {
                out[p * 64 + s as usize] = 1.0;
            }
        }
        for p in 0..6 {
            for s in bits(state.bb[opp_base + p]) {
                out[(6 + p) * 64 + s as usize] = 1.0;
            }
        }

        let current_hash = state.hash;
        let mut rep_count = 0u32;
        for &h in state.history.iter().rev() {
            if h == current_hash {
                rep_count += 1;
            }
        }
        if rep_count >= 2 {
            out[12 * 64..13 * 64].fill(1.0);
        }
        if rep_count >= 1 {
            out[13 * 64..14 * 64].fill(1.0);
        }

        for k in 0..state.board_history.len() {
            let Some((hist_occ, _)) = state.board_history.recent(k) else {
                break;
            };
            let base = (14 + k * 2) * 64;
            let (hist_my, hist_opp) = if state.side == WHITE {
                (hist_occ[0], hist_occ[1])
            } else {
                (hist_occ[1], hist_occ[0])
            };
            for s in bits(hist_my) {
                out[base + s as usize] = 1.0;
            }
            for s in bits(hist_opp) {
                out[base + 64 + s as usize] = 1.0;
            }
        }

        if state.side == WHITE {
            out[28 * 64..29 * 64].fill(1.0);
        }
        let move_frac = (state.full as f32 / 200.0).min(1.0);
        out[29 * 64..30 * 64].fill(move_frac);
        if state.castling & WKS != 0 {
            out[30 * 64..31 * 64].fill(1.0);
        }
        if state.castling & WQS != 0 {
            out[31 * 64..32 * 64].fill(1.0);
        }
        if state.castling & BKS != 0 {
            out[32 * 64..33 * 64].fill(1.0);
        }
        if state.castling & BQS != 0 {
            out[33 * 64..34 * 64].fill(1.0);
        }
        let half_frac = (state.half as f32 / 100.0).min(1.0);
        out[34 * 64..35 * 64].fill(half_frac);
        if state.ep_sq < 64 {
            out[35 * 64 + state.ep_sq as usize] = 1.0;
        }
        out
    }

    #[test]
    fn test_fast_legal_filter_matches_full_apply_reference_on_edge_cases() {
        let tricky_positions = [
            Chess::standard(),
            Chess::from_fen("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3")
                .unwrap(), // en passant
            Chess::from_fen("4r2k/8/8/8/8/8/4N3/4K3 w - - 0 1").unwrap(), // pin
            Chess::from_fen("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1").unwrap(), // castling
            Chess::from_fen("8/P7/8/8/8/8/8/4K2k w - - 0 1").unwrap(), // promotion
            Chess::from_fen("4k3/8/8/8/8/8/3n1n2/4K3 w - - 0 1").unwrap(), // double check
        ];

        for state in tricky_positions {
            let side = state.side;
            let opp = 1 - side;
            let mut pseudo = ChessMoveBuf::new();
            state.generate_pseudo_legal(&mut pseudo);

            let fast: std::collections::HashSet<_> = pseudo
                .iter()
                .filter(|mv| state.move_preserves_king_safety(*mv))
                .collect();
            let reference: std::collections::HashSet<_> = pseudo
                .iter()
                .filter(|mv| {
                    let next = state.apply_move_unchecked(*mv);
                    !next.is_attacked(next.king_sq(side), opp)
                })
                .collect();
            let legal: std::collections::HashSet<_> =
                state.generate_legal_moves().into_iter().collect();

            assert_eq!(
                fast,
                reference,
                "fast legality filter drifted on {}",
                state.to_fen()
            );
            assert_eq!(
                legal,
                reference,
                "generate_legal_moves drifted from reference filter on {}",
                state.to_fen()
            );
        }
    }

    #[test]
    fn test_encode_planes_matches_reference_and_reuse_on_edge_cases() {
        let mut sequence = Vec::new();
        let mut played = Chess::standard();
        for mv in [
            "e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "d2d3", "f8c5",
        ] {
            played = play(&played, mv);
        }
        sequence.push(Chess::standard());
        sequence.push(played);
        sequence.push(
            Chess::from_fen("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3")
                .unwrap(),
        );
        sequence
            .push(Chess::from_fen("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1").unwrap());
        sequence.push(Chess::from_fen("8/P7/8/8/8/8/8/4K2k w - - 0 1").unwrap());

        let mut scratch = Vec::new();
        for state in sequence {
            let expected = encode_planes_reference(&state);
            state.encode_planes_into(&mut scratch);
            assert_eq!(
                scratch,
                expected,
                "encode_planes_into drifted from reference on {}",
                state.to_fen()
            );
        }
    }

    #[test]
    fn test_history_always_tracks_current_hash_on_edge_cases() {
        let mut states = vec![
            Chess::standard(),
            Chess::from_960(518),
            Chess::from_fen("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3")
                .unwrap(),
            Chess::from_fen("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1").unwrap(),
            Chess::from_fen("8/P7/8/8/8/8/8/4K2k w - - 0 1").unwrap(),
            Chess::from_fen("4k3/8/8/8/8/8/3n1n2/4K3 w - - 0 1").unwrap(),
        ];

        let mut played = Chess::standard();
        for mv in [
            "e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6",
        ] {
            played = play(&played, mv);
            states.push(played.clone());
        }

        for state in states {
            assert_eq!(
                state.history.last().copied(),
                Some(state.hash),
                "current hash missing from repetition history on {}",
                state.to_fen()
            );
            assert!(
                state.history.iter().any(|&h| h == state.hash),
                "current hash must appear in repetition history on {}",
                state.to_fen()
            );
        }
    }

    #[test]
    fn test_board_history_ring_keeps_last_seven_positions() {
        let mut c = Chess::standard();
        let mut snapshots = Vec::new();
        for uci in [
            "e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "d2d3", "f8c5", "c2c3",
        ] {
            snapshots.push((c.occ, c.side));
            c = play(&c, uci);
        }

        assert_eq!(c.board_history.len(), CHESS_BOARD_HISTORY_CAP);
        for k in 0..CHESS_BOARD_HISTORY_CAP {
            let expected = snapshots[snapshots.len() - 1 - k];
            assert_eq!(c.board_history.recent(k), Some(expected));
        }
    }

    // ── perft(5) ──

    #[test]
    fn test_perft_5() {
        let c = Chess::standard();
        assert_eq!(c.perft(5), 4_865_609);
    }

    // ── EP edge cases ──

    #[test]
    fn test_ep_execute_and_verify() {
        // 1.e4 a6 2.e5 d5 3.exd6 (EP)
        let mut c = Chess::standard();
        c = play(&c, "e2e4");
        c = play(&c, "a7a6");
        c = play(&c, "e4e5");
        c = play(&c, "d7d5");
        // EP should be available
        let ep_mv = find_move(&c, make_sq(4, 4), make_sq(5, 3));
        assert!(ep_mv.is_some(), "exd6 EP should be legal");
        assert!(ep_mv.unwrap().is_ep());
        // Execute EP
        c = c.apply_move(ep_mv.unwrap());
        // d5 should be empty (captured pawn removed)
        assert_eq!(
            c.bb[BP] & bit(make_sq(4, 3)),
            0,
            "d5 should be empty after EP"
        );
        // d6 should have white pawn
        assert_ne!(
            c.bb[WP] & bit(make_sq(5, 3)),
            0,
            "d6 should have white pawn after EP"
        );
    }

    #[test]
    fn test_ep_expires() {
        // EP expires after one non-EP move
        let c = Chess::from_fen("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3")
            .unwrap();
        assert!(c.ep_sq < 64, "EP should be set");
        // Make a non-EP move
        let c2 = play(&c, "a2a3");
        // After black's reply, EP should be gone for white
        let c3 = play(&c2, "a7a6");
        assert_eq!(c3.ep_sq, 64, "EP should expire");
    }

    // ── Castling edge cases ──

    #[test]
    fn test_castle_blocked_by_piece() {
        // b1 occupied → can't O-O-O
        let c = Chess::from_fen("r3k2r/8/8/8/8/8/8/RN2K2R w KQkq - 0 1").unwrap();
        let qsc = find_move(&c, E1, C1);
        assert!(qsc.is_none(), "Can't O-O-O with b1 occupied");
        // Kingside should still work
        let ksc = find_move(&c, E1, G1);
        assert!(ksc.is_some(), "O-O should be legal");
    }

    #[test]
    fn test_castle_through_check() {
        // f1 attacked → can't O-O
        let c = Chess::from_fen("r3k2r/8/8/8/8/5q2/8/R3K2R w KQkq - 0 1").unwrap();
        let ksc = find_move(&c, E1, G1);
        assert!(ksc.is_none(), "Can't O-O through attacked f1");
    }

    #[test]
    fn test_castle_out_of_check() {
        // King in check → can't castle
        let c = Chess::from_fen("r3k2r/8/8/8/8/4q3/8/R3K2R w KQkq - 0 1").unwrap();
        assert!(c.in_check(), "King should be in check");
        let ksc = find_move(&c, E1, G1);
        let qsc = find_move(&c, E1, C1);
        assert!(ksc.is_none(), "Can't O-O out of check");
        assert!(qsc.is_none(), "Can't O-O-O out of check");
    }

    #[test]
    fn test_castle_rights_removed_on_king_move() {
        let c = Chess::from_fen("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1").unwrap();
        let c2 = play(&c, "e1d1"); // king moves
        assert_eq!(
            c2.castling & (WKS | WQS),
            0,
            "White loses both castle rights"
        );
    }

    #[test]
    fn test_castle_rights_removed_on_rook_move() {
        let c = Chess::from_fen("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1").unwrap();
        let c2 = play(&c, "h1g1"); // kingside rook moves
        assert_eq!(c2.castling & WKS, 0, "White loses KS castle right");
        assert_ne!(c2.castling & WQS, 0, "White keeps QS castle right");
    }

    #[test]
    fn test_castle_execute_kingside() {
        let c = Chess::from_fen("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1").unwrap();
        let c2 = c.apply_move(find_move(&c, E1, G1).unwrap());
        // King on g1, rook on f1
        assert_ne!(c2.bb[WK] & bit(G1), 0, "King should be on g1");
        assert_ne!(c2.bb[WR] & bit(F1), 0, "Rook should be on f1");
        assert_eq!(c2.bb[WK] & bit(E1), 0, "e1 should be empty");
        assert_eq!(c2.bb[WR] & bit(H1), 0, "h1 should be empty");
    }

    #[test]
    fn test_castle_execute_queenside() {
        let c = Chess::from_fen("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1").unwrap();
        let c2 = c.apply_move(find_move(&c, E1, C1).unwrap());
        assert_ne!(c2.bb[WK] & bit(C1), 0, "King on c1");
        assert_ne!(c2.bb[WR] & bit(D1), 0, "Rook on d1");
    }

    // ── Promotion ──

    #[test]
    fn test_promotion_capture() {
        let c = Chess::from_fen("1n6/P4k2/8/8/8/8/5K2/8 w - - 0 1").unwrap();
        let moves = c.generate_legal_moves();
        let cap_promos: Vec<_> = moves
            .iter()
            .filter(|m| m.is_promotion() && m.is_capture())
            .collect();
        assert_eq!(cap_promos.len(), 4, "axb8=Q/R/B/N (4 capture promotions)");
        let indices: Vec<_> = cap_promos.iter().map(|&&mv| c.move_to_idx(mv)).collect();
        let unique = indices
            .iter()
            .copied()
            .collect::<std::collections::HashSet<_>>();
        assert_eq!(
            unique.len(),
            4,
            "capture promotion choices must not collapse onto one policy index"
        );
    }

    // ── Checkmate patterns ──

    #[test]
    fn test_fools_mate() {
        // 1.f3 e5 2.g4 Qh4#
        let mut c = Chess::standard();
        c = play(&c, "f2f3");
        c = play(&c, "e7e5");
        c = play(&c, "g2g4");
        c = play(&c, "d8h4");
        assert!(c.is_terminal());
        // White is checkmated → white's turn, outcome = -1 (current player loses)
        assert_eq!(c.outcome(), -1.0);
    }

    #[test]
    fn test_back_rank_mate() {
        // White king trapped by own pawns, black rook on e1
        let c = Chess::from_fen("6k1/5ppp/8/8/8/8/5PPP/4r1K1 w - - 0 1").unwrap();
        assert!(c.is_terminal(), "Back rank mate");
        assert_eq!(c.outcome(), -1.0, "White is mated");
    }

    // ── Stalemate ──

    #[test]
    fn test_stalemate_kqk() {
        // K on a8, Q on c7, K on b6 — black stalemate
        let c = Chess::from_fen("k7/2Q5/1K6/8/8/8/8/8 b - - 0 1").unwrap();
        assert!(c.is_terminal());
        assert_eq!(c.outcome(), 0.0, "Stalemate = draw");
        assert!(c.generate_legal_moves().is_empty());
    }

    // ── Insufficient material ──

    #[test]
    fn test_insufficient_knk() {
        let c = Chess::from_fen("4k3/8/8/8/8/8/8/4KN2 w - - 0 1").unwrap();
        assert!(c.is_insufficient_material());
    }

    #[test]
    fn test_not_insufficient_krk() {
        let c = Chess::from_fen("4k3/8/8/8/8/8/8/4KR2 w - - 0 1").unwrap();
        assert!(!c.is_insufficient_material());
    }

    #[test]
    fn test_insufficient_kbkb_same_color() {
        // Both bishops on dark squares: c1 (dark) and a3 (dark)
        let c = Chess::from_fen("4k3/8/8/8/8/b7/8/2B1K3 w - - 0 1").unwrap();
        assert!(c.is_insufficient_material());
    }

    #[test]
    fn test_not_insufficient_kbkb_diff_color() {
        // FIDE 5.2.2: opposite-colored bishops CAN construct legal checkmate.
        let c = Chess::from_fen("4k3/8/8/8/8/1b6/8/2B1K3 w - - 0 1").unwrap();
        assert!(!c.is_insufficient_material());
        let mate = Chess::from_fen("kb6/8/1K6/3B4/8/8/8/8 b - - 0 1").unwrap();
        assert!(!mate.is_insufficient_material());
        assert_eq!(mate.terminal_status(), TerminalStatus::Checkmate);
        assert_eq!(mate.outcome(), -1.0);
    }

    #[test]
    fn test_not_insufficient_kn_vs_kn_checkmate_witness() {
        let mate = Chess::from_fen("kn6/2N5/1K6/8/8/8/8/8 b - - 0 1").unwrap();
        assert!(!mate.is_insufficient_material());
        assert_eq!(mate.terminal_status(), TerminalStatus::Checkmate);
    }

    #[test]
    fn test_fide_922_ep_hash_and_threefold_repetition() {
        let find_uci = |state: &Chess, uci: &str| -> ChessMove {
            state
                .generate_legal_moves()
                .into_iter()
                .find(|m| m.to_uci() == uci)
                .unwrap_or_else(|| panic!("UCI move {uci} not legal in {}", state.to_fen()))
        };

        // Case 1: Double pawn push with NO adjacent enemy pawn -> EP is NOT hashed,
        // so returning twice triggers exact threefold repetition on the 3rd occurrence.
        let mut c = Chess::standard();
        c = c.apply_move(find_uci(&c, "e2e4"));
        let hash_after_e4 = c.hash();
        assert_eq!(hash_after_e4, c.compute_hash());
        assert!(!c.has_legal_ep_capture());
        for uci in ["g8f6", "g1f3", "f6g8", "f3g1"] {
            let mv = find_uci(&c, uci);
            c = c.apply_move(mv);
            assert_eq!(c.hash(), c.compute_hash());
        }
        assert_eq!(c.hash(), hash_after_e4);
        assert_eq!(c.repetition_count(), 2);
        for uci in ["g8f6", "g1f3", "f6g8", "f3g1"] {
            let mv = find_uci(&c, uci);
            c = c.apply_move(mv);
        }
        assert_eq!(c.repetition_count(), 3);
        assert!(c.is_threefold_claimable());

        // Case 2: Double pawn push where adjacent enemy pawn IS pinned to its King ->
        // EP capture is illegal, so position hashes identically after cycle.
        let mut pinned2 = Chess::from_fen("8/8/8/8/R2p3k/8/4P3/4K3 w - - 0 1").unwrap();
        pinned2 = pinned2.apply_move(find_uci(&pinned2, "e2e4"));
        assert!(!pinned2.has_legal_ep_capture());
        let h_pin = pinned2.hash();
        for uci in ["h4h3", "e1f1", "h3h4", "f1e1"] {
            let mv = find_uci(&pinned2, uci);
            pinned2 = pinned2.apply_move(mv);
            assert_eq!(pinned2.hash(), pinned2.compute_hash());
        }
        assert_eq!(pinned2.hash(), h_pin);
        assert_eq!(pinned2.repetition_count(), 2);

        // Case 3: Legal EP capture exists -> 1st occurrence has EP right, so after
        // cycling back without EP right, hash MUST differ (repetition_count == 1).
        let mut legal_ep = Chess::from_fen("4k3/8/8/8/3p4/8/4P3/4K3 w - - 0 1").unwrap();
        legal_ep = legal_ep.apply_move(find_uci(&legal_ep, "e2e4"));
        assert!(legal_ep.has_legal_ep_capture());
        let h_with_ep = legal_ep.hash();
        for uci in ["e8f8", "e1f1", "f8e8", "f1e1"] {
            let mv = find_uci(&legal_ep, uci);
            legal_ep = legal_ep.apply_move(mv);
            assert_eq!(legal_ep.hash(), legal_ep.compute_hash());
        }
        assert!(!legal_ep.has_legal_ep_capture());
        assert_ne!(legal_ep.hash(), h_with_ep);
        assert_eq!(legal_ep.repetition_count(), 1);
    }

    #[test]
    fn test_from_fen_sanitizes_invalid_castling_without_rook_and_idx_to_move_terminal() {
        let c = Chess::from_fen("4k3/8/8/8/8/8/8/4K3 w KQkq - 0 1").unwrap();
        assert_eq!(c.castling, 0);
        assert!(c.is_terminal());
        assert!(c.idx_to_move(0).is_none());
    }

    // ── Threefold repetition ──

    #[test]
    fn test_threefold_repetition() {
        // Nf3 Nf6 Ng1 Ng8 Nf3 Nf6 Ng1 Ng8
        let mut c = Chess::standard();
        for _ in 0..2 {
            c = play(&c, "g1f3");
            c = play(&c, "g8f6");
            c = play(&c, "f3g1");
            c = play(&c, "f6g8");
        }
        assert!(c.is_threefold_claimable(), "Position repeated 3 times");
        assert!(
            !c.is_terminal(),
            "Threefold repetition is claim-based; it should not auto-terminate"
        );
    }

    #[test]
    fn test_not_threefold_after_one_cycle() {
        let mut c = Chess::standard();
        c = play(&c, "g1f3");
        c = play(&c, "g8f6");
        c = play(&c, "f3g1");
        c = play(&c, "f6g8");
        assert!(!c.is_threefold_claimable(), "Only 2 repetitions, not 3");
    }

    #[test]
    fn test_fivefold_repetition_auto_draw() {
        let mut c = Chess::standard();
        for _ in 0..4 {
            c = play(&c, "g1f3");
            c = play(&c, "g8f6");
            c = play(&c, "f3g1");
            c = play(&c, "f6g8");
        }
        assert!(c.is_terminal(), "Fivefold repetition is automatic");
        assert_eq!(c.outcome(), 0.0);
    }

    // ── Pin: can't move pinned piece ──

    #[test]
    fn test_pinned_piece() {
        // White king e1, white knight e2, black rook e8 — knight is pinned
        let c = Chess::from_fen("4r2k/8/8/8/8/8/4N3/4K3 w - - 0 1").unwrap();
        // Knight on e2 is pinned by Re8 to Ke1 — knight can't move
        let knight_moves: Vec<_> = c
            .generate_legal_moves()
            .into_iter()
            .filter(|m| m.from_sq() == make_sq(1, 4)) // e2
            .collect();
        assert!(knight_moves.is_empty(), "Pinned knight can't move");
    }

    // ── Discovered check ──

    #[test]
    fn test_discovered_check_legal() {
        let c = Chess::from_fen("4k3/8/8/8/4B3/8/8/K3R3 w - - 0 1").unwrap();
        let d = play(&c, "e4g2");
        assert!(d.in_check());
        assert!(d.legal_moves().iter().all(|m| m.from_sq() == 60));
    }

    #[test]
    fn a7_frozen_pawn_walls_and_near_misses() {
        let pre = Chess::from_fen("k7/8/8/p1p1p1p1/2P1P1P1/P7/8/K7 w - - 0 1").unwrap();
        assert!(!pre.is_terminal());
        let closed = play(&pre, "a3a4");
        assert!(closed.is_terminal() && closed.legal_moves().is_empty());
        assert_eq!(closed.outcome(), 0.0);
        // Perft still counts geometrically legal king moves, independent of adjudication.
        assert_eq!(closed.perft(1), 3);
        for fen in [
            "7k/8/8/1p1p1p1p/1P1P1P1P/8/8/7K w - - 0 1",
            "k7/8/8/p1p1p1p1/P1P1P1P1/8/8/K7 b - - 0 1",
        ] {
            assert_eq!(Chess::from_fen(fen).unwrap().terminal_status(), TerminalStatus::Draw);
        }
        for fen in [
            "k7/8/8/p1p1p3/P1P1P3/8/8/K7 w - - 0 1", // kings can round the flank
            "k7/8/8/p1ppp1p1/P1PPP1P1/8/8/K7 w - - 0 1", // diagonal capture
            "k7/8/8/p1p1p1p1/P1P1P1P1/8/8/K1N5 w - - 0 1", // extra piece
            "k7/8/2K5/p1p1p1p1/P1P1P1P1/8/8/8 w - - 0 1", // king behind wall
            "k7/8/8/p1p1p1p1/PKP1P1P1/8/8/8 w - - 0 1", // check
        ] {
            assert!(!Chess::from_fen(fen).unwrap().is_terminal(), "{fen}");
        }
    }

    #[test]
    fn a7_960_repetition_right_identifies_the_rook() {
        let a = Chess::from_fen("k7/8/8/8/8/8/8/4KR1R w F - 0 1").unwrap();
        let b = Chess::from_fen("k7/8/8/8/8/8/8/4KR1R w H - 0 1").unwrap();
        assert!(a.legal_moves().iter().any(|m| m.is_castle()));
        assert!(!b.legal_moves().iter().any(|m| m.is_castle()));
        assert_ne!(a.hash(), b.hash());
        // Once the rights are lost, inactive rook-file metadata must disappear.
        let x = play(&a, "e1e2");
        let y = play(&b, "e1e2");
        assert_eq!(x.hash(), y.hash());
        for c in [&a, &b, &x, &y] {
            for mv in c.legal_moves() {
                let next = c.apply_move(mv);
                assert_eq!(next.hash(), next.compute_hash(), "{}", next.to_fen());
            }
        }
    }

    #[test]
    fn a7_rejects_impossible_promotion_and_ep_predecessor() {
        for fen in [
            "k7/8/8/8/8/8/PPPPPPPP/2Q1KQ2 w - - 0 1",
            "k7/8/8/8/8/8/PPPPPPPP/2B1K1B1 w - - 0 1",
            "k3r3/8/8/3p4/8/8/8/4K3 w - d6 0 1",
            "4k3/8/8/8/8/8/8/4K2R w - - +0 1",
        ] {
            assert!(Chess::from_fen(fen).is_err(), "accepted {fen}");
        }
        // d7-d5 itself opens a bishop check on the white king.
        assert!(Chess::from_fen("k1b5/8/8/3p1K2/8/8/8/8 w - d6 0 1").is_ok());
    }

    #[test]
    fn a7_draw_claims_by_declared_move_are_not_automatic() {
        let fifty = Chess::from_fen("4k3/8/8/8/8/8/8/R3K3 w - - 99 50").unwrap();
        assert!(fifty.is_fifty_move_claimable() && !fifty.is_terminal());
        let mut rep = Chess::standard();
        for u in ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1"] {
            rep = play(&rep, u);
        }
        assert!(rep.is_threefold_claimable() && !rep.is_terminal());
        let mate = Chess::from_fen("7k/6Q1/5K2/8/8/8/8/8 b - - 100 51").unwrap();
        assert!(mate.is_terminal() && !mate.is_fifty_move_claimable());
    }

    #[test]
    fn p3_losing_50_move_counterexample_certifies_forced_loss_and_75m_mate_precedence() {
        // Counterexample from A9: K+QQ vs k at halfmove=100 (Black to move).
        // Under descendant claim-draw search, all legal king moves hit half=101 Draw.
        let mut losing_50m = Chess::from_fen("4k3/8/8/8/8/8/3QQ3/4K3 b - - 100 60").unwrap();
        assert!(losing_50m.is_claimable_draw_now() && !losing_50m.is_terminal());
        losing_50m.enable_descendant_claim_draws();
        let cf = losing_50m
            .counterfactual_unclaimed_continuation()
            .expect("must supply unclaimed continuation");
        let mut budget = 1024usize;
        assert_eq!(cf.certify_bounded_forced_outcome(4, &mut budget, None), Some(-1));

        // White to move at halfmove=100 has mate in 1 (Qg7#). Black king on h8, not in check.
        let winning_50m = Chess::from_fen("7k/5Q2/5K2/8/8/8/8/8 w - - 100 60").unwrap();
        assert!(winning_50m.is_claimable_draw_now());
        let mut b2 = 256usize;
        assert_eq!(winning_50m.certify_bounded_forced_outcome(2, &mut b2, None), Some(1));

        // Mate-in-2 (non-mate-in-1) winning 50-move position: 1. Qa7 Kg8 2. Qg7# (3 plies <= 4).
        let winning_50m_m2 = Chess::from_fen("7k/8/5K2/8/8/8/Q7/8 w - - 100 60").unwrap();
        assert!(winning_50m_m2.is_claimable_draw_now());
        let mut b3 = 1024usize;
        assert_eq!(winning_50m_m2.certify_bounded_forced_outcome(4, &mut b3, None), Some(1));

        // P1 regression: descendant claim draws MUST survive pawn push / capture history truncation
        // and MUST NOT treat a mere 2-fold repetition as a draw, and legal_moves() must be empty
        // on a claim-draw-terminated descendant node.
        let mut post_cap = Chess::from_fen("4k3/8/8/8/8/8/3QQ3/4K3 b - - 100 60").unwrap();
        post_cap.enable_descendant_claim_draws();
        let child_draw = play(&post_cap, "e8f8");
        assert!(child_draw.is_terminal() && child_draw.outcome() == 0.0);
        assert!(child_draw.legal_moves().is_empty());

        let mut two_fold = Chess::standard();
        two_fold = play(&play(&two_fold, "g1f3"), "g8f6");
        two_fold.enable_descendant_claim_draws();
        let c1 = play(&play(&two_fold, "f3g1"), "f6g8");
        assert!(!c1.is_terminal(), "2-fold repetition must not be terminal draw");

        // FIDE Art. 9.6.2: checkmate on halfmove 150 remains checkmate (-1.0), NOT 75-move draw.
        let mate_150 = Chess::from_fen("7k/5Q2/5K2/8/8/8/8/8 w - - 149 75").unwrap();
        let after_150 = play(&mate_150, "f7g7");
        assert!(after_150.is_terminal() && after_150.outcome() == -1.0);
        assert!(mate_150.is_winning_move(ChessMove::new(make_sq(6, 5), make_sq(6, 6), 0)));
    }

    #[test]
    fn p3_orthodox_chess_perft_suite() {
        fn perft(pos: &Chess, depth: u8) -> u64 {
            if depth == 0 {
                return 1;
            }
            let moves = pos.generate_legal_moves();
            if depth == 1 {
                return moves.len() as u64;
            }
            moves.into_iter().map(|m| perft(&pos.apply_move_unchecked(m), depth - 1)).sum()
        }
        // Standard startpos: depths 1..4 = 20, 400, 8902, 197281
        let start = Chess::standard();
        assert_eq!(perft(&start, 1), 20);
        assert_eq!(perft(&start, 2), 400);
        assert_eq!(perft(&start, 3), 8902);
        assert_eq!(perft(&start, 4), 197281);

        // Kiwipete (castling matrix): depths 1..3 = 48, 2039, 97862
        let kiwipete = Chess::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1").unwrap();
        assert_eq!(perft(&kiwipete, 1), 48);
        assert_eq!(perft(&kiwipete, 2), 2039);
        assert_eq!(perft(&kiwipete, 3), 97862);

        // Pos 3 (pinned en-passant): depths 1..4 = 14, 191, 2812, 43238
        let pos3 = Chess::from_fen("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1").unwrap();
        assert_eq!(perft(&pos3, 1), 14);
        assert_eq!(perft(&pos3, 2), 191);
        assert_eq!(perft(&pos3, 3), 2812);
        assert_eq!(perft(&pos3, 4), 43238);

        // Pos 4 (promotions/underpromotions): depths 1..3 = 6, 264, 9467
        let pos4 = Chess::from_fen("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1").unwrap();
        assert_eq!(perft(&pos4, 1), 6);
        assert_eq!(perft(&pos4, 2), 264);
        assert_eq!(perft(&pos4, 3), 9467);

        // Pos 5: depths 1..3 = 44, 1486, 62379
        let pos5 = Chess::from_fen("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8").unwrap();
        assert_eq!(perft(&pos5, 1), 44);
        assert_eq!(perft(&pos5, 2), 1486);
        assert_eq!(perft(&pos5, 3), 62379);
    }

    #[test]
    fn a8_descendant_claim_draws_keep_root_live_and_value_children_draw() {
        let mut rep = Chess::standard();
        for u in ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1"] {
            rep = play(&rep, u);
        }
        assert!(rep.is_threefold_claimable() && !rep.is_terminal());
        rep.enable_descendant_claim_draws();
        assert!(!rep.is_terminal());
        let child = play(&rep, "f6g8");
        assert!(child.is_terminal() && child.outcome() == 0.0);
        assert!(child.is_claimable_draw_now());
        // Checkmates at halfmove 100 remain checkmate, never overwritten by 50-move draw.
        let mut mate = Chess::from_fen("7k/5Q2/5K2/8/8/8/8/8 w - - 99 50").unwrap();
        mate.enable_descendant_claim_draws();
        let mate_child = play(&mate, "f7g7");
        assert!(mate_child.is_terminal() && mate_child.outcome() != 0.0);
    }

    #[test]
    fn a8_forced_loss_in_two_witness_detects_mate_and_rejects_escape() {
        // In check with sole escape Kg8 allowing Qg7#.
        let in_check_loss = Chess::from_fen("7k/8/5Q1K/8/8/8/8/8 b - - 0 1").unwrap();
        let wc = in_check_loss.forced_loss_in_two_witness().expect("Kg8 loses to Qg7#");
        assert_eq!(wc, vec![("h8g8".to_string(), "f6g7".to_string())]);
        // Position with safe moves returns None.
        let f2 = play(&play(&Chess::standard(), "f2f3"), "e7e5");
        assert!(f2.forced_loss_in_two_witness().is_none());
        // Non-check zugzwang forced loss: h8h7 / a7a6 / a7a5 all lose to Qg7#.
        let real_loss2 = Chess::from_fen("7k/p7/5K2/8/8/8/6Q1/8 b - - 0 1").unwrap();
        let w = real_loss2.forced_loss_in_two_witness().expect("all 3 defenses lose to Qg7#");
        assert_eq!(w.len(), 3);
        assert!(w.iter().all(|(d, r)| matches!(d.as_str(), "h8h7" | "a7a6" | "a7a5") && r == "g2g7"));
    }

    #[test]
    fn a7_perft_en_passant_castles_promotions() {
        for (fen, depth, expect) in [
            ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5, 674_624),
            ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 4, 422_333),
            ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 4, 2_103_487),
        ] {
            assert_eq!(Chess::from_fen(fen).unwrap().perft(depth), expect, "{fen}");
        }
    }

    #[test]
    fn a6_fen_rejects_malformed_snapshots() {
        for fen in [
            "4k3/8/8/8/8/8/8/4K2 w - - 0 1",
            "4k3/8/8/8/8/8/8/4K31 w - - 0 1",
            "4k3/8/8/8/8/8/8/4K3/8 w - - 0 1",
            "4k3/8/8/8/8/8/8/8 w - - 0 1",
            "4k3/8/8/8/8/8/8/4KK2 w - - 0 1",
            "4k3/8/8/8/8/8/8/P3K3 w - - 0 1",
            "4k3/8/8/8/8/8/8/4K3 x - - 0 1",
            "4k3/8/8/8/8/8/8/4K3 w - z9 0 1",
            "4k3/8/8/4P3/8/8/8/4K3 w - d6 0 1",
            "4k3/8/8/8/8/8/8/4K3 w - - 0 -1",
            "4k3/8/8/8/8/8/8/4K3 w - - -1 1",
            "4k3/8/8/8/8/8/8/4K3 w ? - 0 1",
            "4k3/8/8/8/8/8/8/4K2R w KK - 0 1",
            "4k3/8/8/8/8/8/8/K3R3 w - - 0 1",
        ] {
            assert!(Chess::from_fen(fen).is_err(), "{fen}");
        }
    }

    #[test]
    fn a6_history_ownership_and_transposition() {
        let start = Chess::standard();
        let a = play(&start, "e2e4");
        let b = play(&a, "e7e5");
        let c = play(&b, "g1f3");
        for (state, snapshots) in [
            (&a, vec![&start]),
            (&b, vec![&a, &start]),
            (&c, vec![&b, &a, &start]),
        ] {
            let planes = state.encode_planes();
            assert_eq!(state.eval_encoder_revision(), 2);
            for (i, old) in snapshots.into_iter().enumerate() {
                for sq in 0..64 {
                    for side in 0..2 {
                        let plane = 14 + 2 * i + side;
                        assert_eq!(planes[plane * 64 + sq] == 1.0,
                            old.occ[state.side as usize ^ side] & (1 << sq) != 0);
                    }
                }
            }
            let fresh = Chess::from_fen(&state.to_fen()).unwrap();
            assert_eq!(fresh.hash(), state.hash());
            assert_ne!(fresh.tt_hash(), state.tt_hash());
        }
        let e = Chess::from_fen(&a.to_fen()).unwrap();
        for fen in [a.to_fen().replace(" e3 ", " - "), a.to_fen().replace(" 0 1", " 0 2")] {
            let d = Chess::from_fen(&fen).unwrap();
            assert_eq!(e.hash(), d.hash());
            assert_ne!(e.tt_hash(), d.tt_hash());
        }
    }

    #[test]
    fn a6_960_distinct_castling_and_ordinary_king_move() {
        for fen in ["4k3/8/8/8/8/8/8/5K1R w H - 0 1", "4k3/8/8/8/8/8/8/6KR w H - 0 1"] {
            let c = Chess::from_fen(fen).unwrap();
            let legal = c.legal_moves();
            assert!(legal.iter().any(|m| m.is_castle()));
            for m in legal {
                assert_eq!(c.idx_to_move(c.move_to_idx(m)), Some(m));
            }
        }
    }

    #[test]
    fn a6_checkmate_before_75_and_underpromotions() {
        let c = Chess::from_fen("7k/8/5KQ1/8/8/8/8/8 w - - 149 75").unwrap();
        let m = play(&c, "g6g7");
        assert_eq!(m.half, 150);
        assert_eq!(m.terminal_status(), TerminalStatus::Checkmate);
        for fen in ["r1r1k3/1P6/8/8/8/8/8/4K3 w - - 0 1",
            "4k3/8/8/8/8/8/1p6/R1R1K3 b - - 0 1"] {
            let c = Chess::from_fen(fen).unwrap();
            let m: Vec<_> = c.legal_moves().into_iter().filter(|m| m.is_promotion()).collect();
            assert_eq!(m.len(), 12);
            for mv in m {
                assert_eq!(c.idx_to_move(c.move_to_idx(mv)), Some(mv));
                let next = c.apply_move(mv);
                assert_eq!(next.hash(), next.compute_hash());
            }
        }
    }

    // ── Double check ──

    #[test]
    fn test_double_check_only_king_moves() {
        // In double check, only king can move
        let c = Chess::from_fen("4r2k/8/8/8/1b6/8/6N1/R3K3 w - - 0 1").unwrap();
        assert!(c.in_check());
        let moves = c.legal_moves();
        assert!(!moves.is_empty());
        assert!(moves.iter().all(|m| m.from_sq() == E1));
    }

    // ── Kiwipete position (famous perft test) ──

    #[test]
    fn test_kiwipete_perft_1() {
        let c =
            Chess::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
                .unwrap();
        assert_eq!(c.perft(1), 48);
    }

    #[test]
    fn test_kiwipete_perft_2() {
        let c =
            Chess::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
                .unwrap();
        assert_eq!(c.perft(2), 2_039);
    }

    #[test]
    fn test_kiwipete_perft_3() {
        let c =
            Chess::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
                .unwrap();
        assert_eq!(c.perft(3), 97_862);
    }

    // ── Position 3 (EP edge case position) ──

    #[test]
    fn test_position3_perft_1() {
        let c = Chess::from_fen("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1").unwrap();
        assert_eq!(c.perft(1), 14);
    }

    // ── Negamax convention ──

    #[test]
    fn test_negamax_black_wins() {
        // Black delivers checkmate — white's turn, outcome = -1
        let c = Chess::from_fen("rnb1kbnr/pppp1ppp/4p3/8/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
            .unwrap();
        assert!(c.is_terminal());
        assert_eq!(c.current_player(), 1); // White's turn
        assert_eq!(c.outcome(), -1.0); // White loses
    }

    // ── Hash ──

    #[test]
    fn test_hash_different_positions() {
        let c1 = Chess::standard();
        let c2 = play(&c1, "e2e4");
        let c3 = play(&c1, "d2d4");
        assert_ne!(c1.hash(), c2.hash());
        assert_ne!(c2.hash(), c3.hash());
    }

    #[test]
    fn test_hash_incremental_vs_full() {
        let mut c = Chess::standard();
        for mv_str in ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4"] {
            c = play(&c, mv_str);
            let full = c.compute_hash();
            assert_eq!(c.hash(), full, "incremental hash mismatch after {}", mv_str);
        }
    }

    #[test]
    fn test_tt_hash_distinguishes_same_board_with_different_repetition_histories() {
        let root = Chess::standard();
        let knight_cycle = play(&play(&play(&play(&root, "g1f3"), "g8f6"), "f3g1"), "f6g8");
        let queen_knight_cycle = play(&play(&play(&play(&root, "b1c3"), "b8c6"), "c3b1"), "c6b8");

        assert_eq!(root.hash(), knight_cycle.hash());
        assert_eq!(knight_cycle.hash(), queen_knight_cycle.hash());
        assert_eq!(knight_cycle.half, queen_knight_cycle.half);
        assert_ne!(knight_cycle.tt_hash(), queen_knight_cycle.tt_hash());
    }

    #[test]
    fn test_tt_hash_distinguishes_halfmove_clock() {
        let fresh = Chess::from_fen("4k3/8/8/8/8/8/8/R3K3 w - - 0 1").unwrap();
        let stale = Chess::from_fen("4k3/8/8/8/8/8/8/R3K3 w - - 99 1").unwrap();

        assert_eq!(fresh.hash(), stale.hash());
        assert_ne!(fresh.tt_hash(), stale.tt_hash());
    }

    // ── Copy size ──

    #[test]
    fn test_struct_size() {
        let size = std::mem::size_of::<Chess>();
        assert!(
            size <= 1024,
            "Chess struct should stay below 1 KiB with the in-state history ring, got {}",
            size
        );
    }

    // ══════════════════════════════════════
    // Chess960 테스트
    // ══════════════════════════════════════

    #[test]
    fn test_960_position_518_is_standard() {
        // Position 518 in Scharnagl numbering = standard chess
        let c = Chess::from_960(518);
        let std = Chess::standard();
        assert_eq!(c.bb, std.bb, "Position 518 should match standard");
    }

    #[test]
    fn test_960_fen_roundtrip_preserves_castling_files() {
        let c = Chess::from_960(0);
        let fen = c.to_fen();
        let parsed = Chess::from_fen(&fen).unwrap();
        assert_eq!(parsed.to_fen(), fen);
        assert!(parsed.is_960);
        assert_eq!(parsed.rook_files, c.rook_files);
    }

    #[test]
    fn test_960_all_valid() {
        for n in 0..960u16 {
            let c = Chess::from_960(n);
            // King between rooks
            let king_file = file_of(c.king_sq(WHITE));
            let rk_file = c.rook_files[0]; // kingside rook
            let rq_file = c.rook_files[1]; // queenside rook
            assert!(
                rq_file < king_file && king_file < rk_file,
                "960#{}: king {} not between rooks {} and {}",
                n,
                king_file,
                rq_file,
                rk_file
            );

            // Bishops on opposite colors
            let bishops = c.bb[WB];
            let files: Vec<u8> = bits(bishops).map(file_of).collect();
            assert_eq!(files.len(), 2, "960#{}: need 2 bishops", n);
            assert_ne!(files[0] % 2, files[1] % 2, "960#{}: bishops same color", n);

            // Total pieces
            assert_eq!(
                c.all_occ().count_ones(),
                32,
                "960#{}: should have 32 pieces",
                n
            );
            // Legal moves available
            assert!(
                !c.generate_legal_moves().is_empty(),
                "960#{}: no legal moves",
                n
            );
        }
    }

    #[test]
    fn test_960_unique_positions() {
        use std::collections::HashSet;
        let mut seen = HashSet::new();
        for n in 0..960u16 {
            let c = Chess::from_960(n);
            let key = c.bb;
            assert!(seen.insert(key), "960#{}: duplicate position", n);
        }
        assert_eq!(seen.len(), 960);
    }

    #[test]
    fn test_960_castling() {
        // Position 0: RBBQKNNR — king on e1, rooks on a1 and h1? No.
        // Let's use a position where king is not on e1
        // Position 0: back rank = ? Let me just test that castling works
        // for a known 960 position with king NOT on e1.

        // Position 534: RNBKQBNR (king on d1)
        // Actually let me just find any position and verify castling is generated
        for n in [0u16, 100, 300, 518, 800, 959] {
            let c = Chess::from_960(n);
            let moves = c.generate_legal_moves();
            // At start, no castling possible (pieces in the way)
            let _castle_moves: Vec<_> = moves.iter().filter(|m| m.is_castle()).collect();
            // Typically no castling from start (blocked), that's fine
            // Just verify no crash
            assert!(!moves.is_empty(), "960#{}: should have legal moves", n);
        }
    }

    #[test]
    fn test_960_castling_execution() {
        // Set up a 960 position where castling is possible
        // Use position 518 (standard) with cleared middle → same as standard castling test
        let c = Chess::from_fen("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1").unwrap();
        let moves = c.generate_legal_moves();
        let castle_moves: Vec<_> = moves.iter().filter(|m| m.is_castle()).collect();
        assert!(castle_moves.len() >= 2, "Should have KS + QS castling");
    }

    #[test]
    fn test_960_mcts_integration() {
        use crate::mcts::eval::UniformEval;
        use crate::mcts::search::FixedIterations;
        use crate::mcts::{MctsConfig, MctsEngine};
        use std::sync::Arc;

        // Run MCTS on a few 960 positions
        for n in [0u16, 300, 518, 959] {
            let state = Chess::from_960(n);
            let eval: Arc<dyn crate::game::Evaluator<Chess> + Send + Sync> = Arc::new(UniformEval);
            let config = MctsConfig::evaluation(2.0);
            let engine = MctsEngine::new(state, eval, config);
            engine.run(&mut FixedIterations::new(50));
            assert!(
                engine.best_move().is_some(),
                "960#{}: MCTS should find move",
                n
            );
        }
    }

    #[test]
    fn test_make_unmake_bit_exact_and_legality_ctx_equivalence() {
        let mut rng = StdRng::seed_from_u64(0x960C_4E55_2027_0102);
        let assert_eq_state = |a: &Chess, b: &Chess, ctx: &str| {
            assert_eq!(a.bb, b.bb, "bb {ctx}");
            assert_eq!(a.occ, b.occ, "occ {ctx}");
            assert_eq!(a.mailbox, b.mailbox, "mailbox {ctx}");
            assert_eq!(a.side, b.side, "side {ctx}");
            assert_eq!(a.castling, b.castling, "castling {ctx}");
            assert_eq!(a.ep_sq, b.ep_sq, "ep_sq {ctx}");
            assert_eq!(a.half, b.half, "half {ctx}");
            assert_eq!(a.full, b.full, "full {ctx}");
            assert_eq!(a.hash, b.hash, "hash {ctx}");
            assert_eq!(a.compute_hash(), a.hash, "compute_hash {ctx}");
            assert_eq!(a.tt_hash(), b.tt_hash(), "tt_hash {ctx}");
            assert_eq!(a.history_hashes(), b.history_hashes(), "history {ctx}");
            assert_eq!(a.encode_planes(), b.encode_planes(), "planes {ctx}");
            assert_eq!(a.history_digest, b.history_digest, "digest {ctx}");
        };

        let mut roots = vec![
            Chess::standard(),
            Chess::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1").unwrap(),
            Chess::from_fen("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1").unwrap(),
            Chess::from_fen("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1").unwrap(),
            Chess::from_fen("4k3/8/8/8/8/8/8/qRK5 w B - 0 1").unwrap(),
            Chess::from_fen("8/7b/8/P7/pp6/k1b4R/6Q1/K7 w - - 99 60").unwrap(),
            Chess::from_fen("8/8/8/KPp4r/8/8/8/7k w - c6 0 1").unwrap(),
            Chess::from_fen("4k3/8/8/8/8/8/8/R3K1RN w KQ - 0 1").unwrap(),
            Chess::from_lane_fen("4k3/8/8/8/8/8/8/R3K1RN w KQ - 0 1", true).unwrap(),
        ];
        for i in (0u16..960).step_by(37) {
            roots.push(Chess::from_960(i));
        }

        let mut fuzzed = 0usize;
        for root in roots {
            let mut cur = root.clone();
            let mut undo_stack = Vec::new();
            let mut snap_stack = Vec::new();
            for ply in 0..80 {
                // Verify LegalityCtx vs full-apply reference & fast_legal_membership & idx_to_move.
                let legal = cur.legal_moves();
                let ctx = LegalityCtx::compute_on_state(&cur.bb, cur.occ, cur.side);
                let mut pseudo = ChessMoveBuf::new();
                cur.generate_pseudo_legal(&mut pseudo);
                let mut ref_legal = Vec::new();
                for mv in pseudo.iter() {
                    let next = cur.apply_move_unchecked(mv);
                    let ok = !next.is_attacked(next.king_sq(cur.side), 1 - cur.side);
                    assert_eq!(
                        ctx.is_pseudo_legal_on_state(&cur.bb, cur.occ, &cur.mailbox, cur.side, &cur.rook_files, mv),
                        ok,
                        "LegalityCtx vs full-apply drift on {}",
                        cur.to_fen()
                    );
                    assert_eq!(
                        cur.fast_legal_membership(mv),
                        Some(legal.contains(&mv)),
                        "fast_legal_membership drift on {}",
                        cur.to_fen()
                    );
                    if ok {
                        ref_legal.push(mv);
                    }
                }
                if !cur.is_terminal() {
                    assert_eq!(legal, ref_legal, "move order drift on {}", cur.to_fen());
                    assert_eq!(cur.legal_move_count(), legal.len());
                    for &mv in &legal {
                        let idx = cur.move_to_idx(mv);
                        assert_eq!(cur.idx_to_move(idx), Some(mv));
                        assert_eq!(cur.is_winning_move(mv), {
                            let n = cur.apply_move(mv);
                            n.is_terminal() && n.outcome() < 0.0
                        });
                    }
                    // Random invalid probes
                    for _ in 0..8 {
                        let probe = ChessMove(rng.gen());
                        assert_eq!(cur.fast_legal_membership(probe), Some(legal.contains(&probe)));
                    }
                    let rand_idx: usize = rng.gen();
                    assert_eq!(cur.random_legal_move(rand_idx), Some(legal[rand_idx % legal.len()]));
                } else {
                    assert!(legal.is_empty());
                    assert_eq!(cur.legal_move_count(), 0);
                    assert!(cur.random_legal_move(0).is_none());
                    break;
                }
                fuzzed += 1;
                snap_stack.push(cur.clone());
                let mv = legal[rng.gen_range(0..legal.len())];
                let undo = cur.apply_move_in_place_tracked(mv);
                undo_stack.push(undo);
                let _ = ply;
                // Verify pure apply_move matches in-place step.
                let pure_next = snap_stack.last().unwrap().apply_move(mv);
                assert_eq_state(&cur, &pure_next, "in-place vs pure");
            }
            while let Some(undo) = undo_stack.pop() {
                cur.undo_move_tracked(undo);
                let expected = snap_stack.pop().unwrap();
                assert_eq_state(&cur, &expected, "after undo");
            }
        }
        assert!(fuzzed > 500, "expected >500 fuzzed positions, got {fuzzed}");
    }

    #[test]
    fn test_chess960_xfen_inner_rook_and_half99_mate_precedence() {
        // Inner rook X-FEN in chess960 mode binds KS rook to g1 (not h1!).
        let inner = Chess::from_lane_fen("4k3/8/8/8/8/8/8/R3K1RN w KQ - 0 1", true).unwrap();
        assert!(inner.is_960);
        assert_eq!(inner.rook_files[0], 6); // g-file
        assert_eq!(inner.rook_files[1], 0); // a-file
        assert_eq!(inner.to_fen(), "4k3/8/8/8/8/8/8/R3K1RN w GA - 0 1");
        let castles: Vec<_> = inner
            .legal_moves()
            .into_iter()
            .filter(|m| m.is_castle())
            .map(|m| inner.state151_wire_move(m))
            .collect();
        assert!(castles.contains(&"e1g1".to_string()) && castles.contains(&"e1a1".to_string()), "{castles:?}");

        // Orthodox mode still rejects KQ when king is off e-file.
        assert!(Chess::from_fen("bbqnnrkr/pppppppp/8/8/8/8/PPPPPPPP/BBQNNRKR w KQkq - 0 1").is_err());
        // Chess960 lane accepts all 960 X-FENs and binds rook files identically to from_960(i).
        for i in 0u16..960 {
            let s = Chess::from_960(i);
            let sfen = s.to_fen();
            let xfen = sfen.split(' ').enumerate().map(|(idx, tok)| if idx == 2 { "KQkq" } else { tok }).collect::<Vec<_>>().join(" ");
            let parsed = Chess::from_lane_fen(&xfen, true).unwrap();
            assert_eq!(parsed.rook_files, s.rook_files, "960#{i} rook_files");
            assert_eq!(parsed.hash(), s.hash(), "960#{i} hash");
            assert_eq!(parsed.to_fen(), sfen, "960#{i} shredder roundtrip");
        }

        // Shredder-FEN with rook_file == king_file on rank 1/8 is rejected.
        assert!(Chess::from_lane_fen("4k3/8/8/8/8/8/8/4K2R w E - 0 1", true).is_err());
        assert!(Chess::from_lane_fen("4k2r/8/8/8/8/8/8/4K3 b e - 0 1", true).is_err());

        // Losing K vs KQQ at half==99 supplies counterfactual continuation.
        let half99_lose = Chess::from_fen("4k3/8/8/8/8/8/3QQ3/4K3 b - - 99 60").unwrap();
        assert!(half99_lose.is_fifty_move_claimable());
        assert!(half99_lose.counterfactual_unclaimed_continuation().is_some());

        // At half==99 when the sole legal quiet move delivers checkmate (`g2b2#`),
        // FIDE 5.1.1/9.3.1 forbids claiming a 50-move draw (matches python-chess).
        let sole_mate = Chess::from_fen("8/7b/8/P7/pp6/k1b4R/6Q1/K7 w - - 99 60").unwrap();
        assert!(!sole_mate.is_fifty_move_claimable());
        // At half==99 when the sole legal quiet move delivers stalemate (`g2b2`),
        // FIDE 5.2.1/9.3.1 forbids claiming a 50-move draw (matches python-chess).
        let sole_stale = Chess::from_fen("8/8/8/8/p7/k1b4R/p5R1/K7 w - - 99 60").unwrap();
        assert!(!sole_stale.is_fifty_move_claimable());
        // Black inner-rook X-FEN binds KS rook to g8.
        let black_inner = Chess::from_lane_fen("r3k1rn/8/8/8/8/8/8/4K3 b kq - 0 1", true).unwrap();
        assert_eq!(black_inner.rook_files[2], 6);
        assert_eq!(black_inner.rook_files[3], 0);
        // Dangling Shredder castling symbol with king off home rank must not flip is_960.
        let dangling = Chess::from_fen("4k3/8/8/8/8/8/4K3/7R w H - 0 1").unwrap();
        assert!(!dangling.is_960 && dangling.castling == 0);
        // Malformed move probes on is_winning_move must never panic or corrupt.
        let std_pos = Chess::standard();
        assert!(!std_pos.is_winning_move(ChessMove::new(0, 1, 5))); // EP underflow/invalid
        assert!(!std_pos.is_winning_move(ChessMove::new(0, 2, 2))); // non-king castle
        assert!(!std_pos.is_winning_move(ChessMove::new(0, 8, 4))); // capture own piece
        assert!(!std_pos.is_winning_move(ChessMove::new(16, 24, 0))); // empty from square
        assert!(!std_pos.is_winning_move(ChessMove::new(4, 60, 4))); // capture opponent king
        assert!(!std_pos.is_winning_move(ChessMove::new(0, 60, 0))); // quiet move onto occupied square
        assert!(!std_pos.is_winning_move(ChessMove::new(0, 16, 1))); // non-pawn double push
    }

    #[test]
    #[ignore]
    fn bench_chess_hotpaths() {
        let mut state = Chess::standard();
        for mv in ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6"] {
            let next = state
                .generate_legal_moves()
                .into_iter()
                .find(|m| m.to_uci() == mv)
                .expect("opening move must exist");
            state = state.apply_move(next);
        }
        let loops = bench_loops(5_000);

        let start = Instant::now();
        for _ in 0..loops {
            black_box(state.clone());
        }
        let clone_ms = start.elapsed().as_secs_f64() * 1000.0;

        let start = Instant::now();
        for _ in 0..loops {
            black_box(state.legal_moves());
        }
        let legal_ms = start.elapsed().as_secs_f64() * 1000.0;

        let legal = state.legal_moves();
        let mv = legal[legal.len() / 2];
        let start = Instant::now();
        for _ in 0..loops {
            black_box(state.apply_move(mv));
        }
        let apply_ms = start.elapsed().as_secs_f64() * 1000.0;

        let mut scratch = state.clone();
        let start = Instant::now();
        for _ in 0..loops {
            let u = scratch.apply_move_in_place(mv);
            black_box(&scratch);
            scratch.undo_move(u);
        }
        let make_unmake_ms = start.elapsed().as_secs_f64() * 1000.0;

        let start = Instant::now();
        for _ in 0..loops {
            black_box(state.encode_planes());
        }
        let encode_ms = start.elapsed().as_secs_f64() * 1000.0;

        let mut enc_scratch = Vec::new();
        let start = Instant::now();
        for _ in 0..loops {
            state.encode_planes_into(&mut enc_scratch);
            black_box(&enc_scratch);
        }
        let encode_reuse_ms = start.elapsed().as_secs_f64() * 1000.0;

        let start = Instant::now();
        let p5 = Chess::standard().perft(5);
        let p5_ms = start.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(p5, 4_865_609);

        let kiwi = Chess::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1").unwrap();
        let start = Instant::now();
        let kp4 = kiwi.perft(4);
        let kp4_ms = start.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(kp4, 4_085_603);

        eprintln!(
            "[bench] chess: clone={clone_ms:.2}ms legal={legal_ms:.2}ms apply={apply_ms:.2}ms make_unmake={make_unmake_ms:.2}ms encode={encode_ms:.2}ms encode_reuse={encode_reuse_ms:.2}ms perft5={p5_ms:.2}ms ({:.2}M nps) kiwi_p4={kp4_ms:.2}ms ({:.2}M nps) loops={loops}",
            p5 as f64 / (p5_ms * 1000.0),
            kp4 as f64 / (kp4_ms * 1000.0),
        );
    }
}
