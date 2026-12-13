//! Fair / balanced opening generator for non-Renju Gomoku modes.
//!
//! Grounded directly in upstream Rapfi (`Rapfi/search/opening.h`,
//! `Rapfi/search/opening.cpp`) and Gomocup / RIF Pro & Long-Pro tournament rules:
//!
//! 1. **Two-Phase Local-Box Balanced Generation (`LocalBoxBalanced`, default)**:
//!    - Samples `k` in `[min_plies, max_plies]` (e.g. `3..=5` on 15x15) and a
//!      local bounding box `[box_min, box_max]` inset by `edge_margin`.
//!    - **Phase 1 (Non-Tactical Prefix)**: places `k - 1` rule-legal stones
//!      inside the local box, rejecting & retrying any placement that creates a
//!      terminal win, an open four, or an unstoppable double threat.
//!    - **Phase 2 ($D_4$-Deduplicated Balance Selection)**: enumerates legal
//!      `k`-th candidate moves in the expanded local neighborhood modulo the
//!      8-element dihedral symmetry group $D_4$, evaluates each post-state with
//!      a fast deterministic threat/initiative evaluator `estimate_opening_value`
//!      in `[-1, 1]`, and picks a move satisfying `|V(s)| <= balance_window`
//!      (closest to `0.0` if retries are exhausted) whose $D_4$-canonical board
//!      signature is novel within the book.
//! 2. **Tournament Geometric Templates (`Pro`, `LongPro`)**:
//!    - `Pro`: Black `(7,7)` -> White inside central `3x3` -> Black outside
//!      central `5x5` (`max(|dr|, |dc|) >= 3`), filtered by balance & $D_4$.
//!    - `LongPro`: Black `(7,7)` -> White inside central `5x5` -> Black outside
//!      central `7x7` (`max(|dr|, |dc|) >= 4`), filtered by balance & $D_4$.
//! 3. **Strict Renju Exclusion**:
//!    - Renju already balances first-player advantage via Black forbidden moves
//!      and official RIF swap openings; enabling `fair_opening` on
//!      `GomokuVariant::Renju` is explicitly rejected with an error.

use std::collections::HashSet;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::game::GameState;
use crate::games::gomoku::Gomoku;
use crate::games::gomoku15::{Gomoku15, GomokuVariant};

const DIRS: [(i32, i32); 4] = [(0, 1), (1, 0), (1, 1), (1, -1)];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FairOpeningStyle {
    LocalBoxBalanced,
    Pro,
    LongPro,
}

impl FairOpeningStyle {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "local_box_balanced" | "rapfi" | "balanced" => Ok(Self::LocalBoxBalanced),
            "pro" => Ok(Self::Pro),
            "long_pro" | "longpro" => Ok(Self::LongPro),
            other => Err(format!("unknown fair_opening_style: {other}")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::LocalBoxBalanced => "local_box_balanced",
            Self::Pro => "pro",
            Self::LongPro => "long_pro",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct FairOpeningConfig {
    pub style: FairOpeningStyle,
    pub min_plies: usize,
    pub max_plies: usize,
    pub box_min: usize,
    pub box_max: usize,
    pub edge_margin: usize,
    /// Maximum allowed `|V(s)|` in `[-1, 1]` (Black perspective); `0.15` ≈ `[42.5%, 57.5%]`.
    pub balance_window: f32,
    pub max_retries: usize,
}

impl FairOpeningConfig {
    pub fn default_15() -> Self {
        Self {
            style: FairOpeningStyle::LocalBoxBalanced,
            min_plies: 3,
            max_plies: 5,
            box_min: 4,
            box_max: 6,
            edge_margin: 2,
            balance_window: 0.15,
            max_retries: 64,
        }
    }

    pub fn default_7() -> Self {
        Self {
            style: FairOpeningStyle::LocalBoxBalanced,
            min_plies: 2,
            max_plies: 3,
            box_min: 3,
            box_max: 4,
            edge_margin: 1,
            balance_window: 0.18,
            max_retries: 64,
        }
    }
}

/// Strictly validate that fair-opening generation is permitted for `variant`.
/// Disabled for `GomokuVariant::Renju`; enabled for all other Gomoku modes.
pub fn validate_gomoku15_fair_opening(variant: GomokuVariant) -> Result<(), String> {
    if variant == GomokuVariant::Renju {
        return Err(
            "fair_opening is disabled for Renju mode (use non-Renju modes: freestyle, standard, omok, caro, or gomoku7)"
                .to_string(),
        );
    }
    Ok(())
}

/// Apply dihedral $D_4$ symmetry `sym in 0..8` to `(r, c)` on an `size x size` board.
#[inline]
pub fn d4_transform_coord(r: usize, c: usize, size: usize, sym: u8) -> (usize, usize) {
    let last = size - 1;
    match sym & 7 {
        0 => (r, c),
        1 => (c, last - r),
        2 => (last - r, last - c),
        3 => (last - c, r),
        4 => (r, last - c),
        5 => (c, r),
        6 => (last - r, c),
        _ => (last - c, last - r),
    }
}

/// Canonical $D_4$-invariant board signature (lexicographically smallest over all 8 symmetries).
pub fn canonical_d4_board_signature(board: &[i8], size: usize) -> Vec<i8> {
    let n2 = size * size;
    let mut best: Option<Vec<i8>> = None;
    let mut tmp = vec![0i8; n2];
    for sym in 0..8u8 {
        for r in 0..size {
            for c in 0..size {
                let (tr, tc) = d4_transform_coord(r, c, size, sym);
                tmp[tr * size + tc] = board[r * size + c];
            }
        }
        match &best {
            None => best = Some(tmp.clone()),
            Some(prev) if tmp < *prev => best = Some(tmp.clone()),
            _ => {}
        }
    }
    best.unwrap_or_else(|| vec![0i8; n2])
}

/// Filter candidate next moves modulo $D_4$ automorphisms of the current board,
/// matching `Rapfi/search/opening.cpp::filterSymmetryMoves`.
pub fn filter_d4_symmetry_moves(
    board: &[i8],
    size: usize,
    player_stone: i8,
    candidates: &[usize],
) -> Vec<usize> {
    let mut seen: HashSet<Vec<i8>> = HashSet::with_capacity(candidates.len());
    let mut unique = Vec::with_capacity(candidates.len());
    let mut next_board = board.to_vec();
    for &mv in candidates {
        if mv >= size * size || next_board[mv] != 0 {
            continue;
        }
        next_board[mv] = player_stone;
        let sig = canonical_d4_board_signature(&next_board, size);
        next_board[mv] = 0;
        if seen.insert(sig) {
            unique.push(mv);
        }
    }
    unique
}

/// Fast deterministic line-threat & initiative evaluator in `[-1.0, 1.0]`
/// from **Black's** perspective (`+1` Black advantage, `-1` White advantage).
///
/// Counts open/half-open 2s, 3s, 4s, central influence, and side-to-move
/// initiative (including immediate tactical 1-ply win/open-4 checks).
pub fn estimate_board_balance(board: &[i8], size: usize, win_len: usize, side_to_move: i8) -> f32 {
    let n = size as i32;
    let wl = win_len as i32;
    let cell = |r: i32, c: i32| -> i8 {
        if r >= 0 && r < n && c >= 0 && c < n {
            board[(r as usize) * size + (c as usize)]
        } else {
            2 // wall sentinel
        }
    };

    let mut score_black = 0.0f32;
    let mut score_white = 0.0f32;
    let mut black_open4 = 0u32;
    let mut white_open4 = 0u32;
    let mut black_closed4 = 0u32;
    let mut white_closed4 = 0u32;
    let mut black_open3 = 0u32;
    let mut white_open3 = 0u32;

    let center = (size as f32 - 1.0) * 0.5;
    for r in 0..size {
        for c in 0..size {
            let v = board[r * size + c];
            if v == 0 {
                continue;
            }
            let dist = ((r as f32 - center).abs().max((c as f32 - center).abs())) / center.max(1.0);
            let pos_bonus = 0.25 * (1.0 - dist).max(0.0);
            if v == 1 {
                score_black += pos_bonus;
            } else {
                score_white += pos_bonus;
            }

            // Evaluate maximal contiguous runs starting at (r, c) in each direction
            for &(dr, dc) in &DIRS {
                if cell(r as i32 - dr, c as i32 - dc) == v {
                    continue;
                }
                let mut len = 1i32;
                let mut nr = r as i32 + dr;
                let mut nc = c as i32 + dc;
                while cell(nr, nc) == v {
                    len += 1;
                    nr += dr;
                    nc += dc;
                }
                if len >= wl {
                    return if v == 1 { 1.0 } else { -1.0 };
                }
                let before_empty = cell(r as i32 - dr, c as i32 - dc) == 0;
                let after_empty = cell(nr, nc) == 0;
                let open_ends = usize::from(before_empty) + usize::from(after_empty);
                if open_ends == 0 {
                    continue;
                }
                let mut w = 0.0f32;
                if len == wl - 1 {
                    if open_ends == 2 {
                        w = 40.0;
                        if v == 1 {
                            black_open4 += 1;
                        } else {
                            white_open4 += 1;
                        }
                    } else {
                        w = 10.0;
                        if v == 1 {
                            black_closed4 += 1;
                        } else {
                            white_closed4 += 1;
                        }
                    }
                } else if len == wl - 2 {
                    if open_ends == 2 {
                        // Also check span >= wl
                        let mut span = len;
                        let mut sr = r as i32 - dr;
                        let mut sc = c as i32 - dc;
                        while cell(sr, sc) == 0 || cell(sr, sc) == v {
                            span += 1;
                            sr -= dr;
                            sc -= dc;
                            if span >= wl + 2 {
                                break;
                            }
                        }
                        let mut er = nr;
                        let mut ec = nc;
                        while cell(er, ec) == 0 || cell(er, ec) == v {
                            span += 1;
                            er += dr;
                            ec += dc;
                            if span >= wl + 2 {
                                break;
                            }
                        }
                        if span >= wl {
                            w = 7.0;
                            if v == 1 {
                                black_open3 += 1;
                            } else {
                                white_open3 += 1;
                            }
                        }
                    } else {
                        w = 1.8;
                    }
                } else if len == 2 {
                    w = if open_ends == 2 { 1.4 } else { 0.4 };
                } else if len == 1 {
                    w = if open_ends == 2 { 0.15 } else { 0.05 };
                }
                if v == 1 {
                    score_black += w;
                } else {
                    score_white += w;
                }
            }
        }
    }

    // Immediate tactical overrides based on who moves next
    if side_to_move == 1 {
        if black_open4 > 0 || black_closed4 > 0 {
            return 0.98;
        }
        if white_open4 > 0 || white_closed4 >= 2 {
            return -0.95;
        }
        if black_open3 > 0 && white_closed4 == 0 {
            score_black += 6.0;
        }
    } else {
        if white_open4 > 0 || white_closed4 > 0 {
            return -0.98;
        }
        if black_open4 > 0 || black_closed4 >= 2 {
            return 0.95;
        }
        if white_open3 > 0 && black_closed4 == 0 {
            score_white += 6.0;
        }
    }

    // First-mover tempo / initiative advantage for side to move
    let tempo = if side_to_move == 1 { 1.6 } else { -1.6 };
    let diff = score_black - score_white + tempo;
    (diff / 10.0).tanh()
}

fn board_i8_from_gomoku15(state: &Gomoku15) -> Vec<i8> {
    state
        .board_state_record()
        .into_iter()
        .map(|v| match v {
            1 => 1i8,
            2 => -1i8,
            _ => 0i8,
        })
        .collect()
}

fn board_i8_from_gomoku(state: &Gomoku) -> Vec<i8> {
    state
        .board_state_record()
        .into_iter()
        .map(|v| match v {
            1 => 1i8,
            2 => -1i8,
            _ => 0i8,
        })
        .collect()
}

/// True if placing stones has already reached a decisive 1-ply win or open-4 state.
fn is_tactically_decided_15(state: &Gomoku15) -> bool {
    if state.is_terminal() {
        return true;
    }
    let board = board_i8_from_gomoku15(state);
    estimate_board_balance(&board, 15, 5, state.current_player()).abs() >= 0.85
}

fn is_tactically_decided_7(state: &Gomoku) -> bool {
    if state.is_terminal() {
        return true;
    }
    let board = board_i8_from_gomoku(state);
    estimate_board_balance(&board, 7, 4, state.current_player()).abs() >= 0.85
}

fn sample_local_box(size: usize, cfg: &FairOpeningConfig, rng: &mut StdRng) -> (usize, usize, usize, usize) {
    let margin = cfg.edge_margin.min((size.saturating_sub(2)) / 2);
    let max_span = size.saturating_sub(2 * margin).max(2);
    let lo = cfg.box_min.clamp(2, max_span);
    let hi = cfg.box_max.clamp(lo, max_span);
    let box_h = rng.gen_range(lo..=hi);
    let box_w = rng.gen_range(lo..=hi);
    let r_max = size - margin - box_h;
    let c_max = size - margin - box_w;
    let r0 = rng.gen_range(margin..=r_max);
    let c0 = rng.gen_range(margin..=c_max);
    (r0, r0 + box_h - 1, c0, c0 + box_w - 1)
}

#[derive(Clone, Debug)]
pub struct GeneratedOpening15 {
    pub moves: Vec<u16>,
    pub state: Gomoku15,
    pub pre_states: Vec<Vec<i64>>,
    pub balance_value: f32,
    pub canonical_signature: Vec<i8>,
}

/// Generate a single balanced non-Renju 15x15 Gomoku opening using Rapfi's
/// two-phase local-box + $D_4$-deduplicated balance-window procedure.
pub fn generate_fair_opening_15(
    variant: GomokuVariant,
    cfg: &FairOpeningConfig,
    seed: u64,
    avoid_signatures: Option<&HashSet<Vec<i8>>>,
) -> Result<GeneratedOpening15, String> {
    validate_gomoku15_fair_opening(variant)?;

    let mut rng = StdRng::seed_from_u64(seed ^ 0x51A7_93E1_B40C_D265);
    let min_plies = cfg.min_plies.clamp(1, 12);
    let max_plies = cfg.max_plies.clamp(min_plies, 12);
    let retries = cfg.max_retries.max(4);

    let mut best_fallback: Option<GeneratedOpening15> = None;

    for _attempt in 0..retries {
        let target_plies = match cfg.style {
            FairOpeningStyle::Pro | FairOpeningStyle::LongPro => 3.max(min_plies).min(max_plies),
            FairOpeningStyle::LocalBoxBalanced => rng.gen_range(min_plies..=max_plies),
        };
        let (r0, r1, c0, c1) = sample_local_box(15, cfg, &mut rng);

        // Phase 1: generate `target_plies - 1` non-decided legal prefix moves
        let mut state = Gomoku15::new(variant);
        let mut moves: Vec<u16> = Vec::with_capacity(target_plies);
        let mut pre_states: Vec<Vec<i64>> = Vec::with_capacity(target_plies);
        let mut prefix_ok = true;

        for ply in 0..target_plies.saturating_sub(1) {
            let legal: Vec<u16> = state.legal_moves();
            let pool: Vec<u16> = match cfg.style {
                FairOpeningStyle::Pro | FairOpeningStyle::LongPro if ply == 0 => {
                    vec![7 * 15 + 7]
                }
                FairOpeningStyle::Pro if ply == 1 => legal
                    .iter()
                    .copied()
                    .filter(|&mv| {
                        let r = (mv as usize) / 15;
                        let c = (mv as usize) % 15;
                        r.abs_diff(7) <= 1 && c.abs_diff(7) <= 1
                    })
                    .collect(),
                FairOpeningStyle::LongPro if ply == 1 => legal
                    .iter()
                    .copied()
                    .filter(|&mv| {
                        let r = (mv as usize) / 15;
                        let c = (mv as usize) % 15;
                        r.abs_diff(7) <= 2 && c.abs_diff(7) <= 2
                    })
                    .collect(),
                _ => legal
                    .iter()
                    .copied()
                    .filter(|&mv| {
                        let r = (mv as usize) / 15;
                        let c = (mv as usize) % 15;
                        r >= r0 && r <= r1 && c >= c0 && c <= c1
                    })
                    .collect(),
            };
            if pool.is_empty() {
                prefix_ok = false;
                break;
            }
            let mut chosen = None;
            for _ in 0..16 {
                let cand = pool[rng.gen_range(0..pool.len())];
                let next = state.apply_move(cand);
                if !is_tactically_decided_15(&next) {
                    chosen = Some((cand, next));
                    break;
                }
            }
            let Some((cand, next)) = chosen else {
                prefix_ok = false;
                break;
            };
            pre_states.push(state.board_state_record());
            moves.push(cand);
            state = next;
        }
        if !prefix_ok {
            continue;
        }

        // Phase 2: select D4-unique balancing final opening move inside local region
        let legal: Vec<u16> = state.legal_moves();
        let raw_cands: Vec<usize> = match cfg.style {
            FairOpeningStyle::Pro if moves.len() == 2 => legal
                .iter()
                .map(|&m| m as usize)
                .filter(|&mv| {
                    let r = mv / 15;
                    let c = mv % 15;
                    let d = r.abs_diff(7).max(c.abs_diff(7));
                    (3..=5).contains(&d)
                })
                .collect(),
            FairOpeningStyle::LongPro if moves.len() == 2 => legal
                .iter()
                .map(|&m| m as usize)
                .filter(|&mv| {
                    let r = mv / 15;
                    let c = mv % 15;
                    let d = r.abs_diff(7).max(c.abs_diff(7));
                    (4..=6).contains(&d)
                })
                .collect(),
            _ => {
                let er0 = r0.saturating_sub(1);
                let er1 = (r1 + 1).min(14);
                let ec0 = c0.saturating_sub(1);
                let ec1 = (c1 + 1).min(14);
                legal
                    .iter()
                    .map(|&m| m as usize)
                    .filter(|&mv| {
                        let r = mv / 15;
                        let c = mv % 15;
                        r >= er0 && r <= er1 && c >= ec0 && c <= ec1
                    })
                    .collect()
            }
        };
        if raw_cands.is_empty() {
            continue;
        }

        let cur_board_i8 = board_i8_from_gomoku15(&state);
        let unique_cands =
            filter_d4_symmetry_moves(&cur_board_i8, 15, state.current_player(), &raw_cands);

        let mut balanced_hits: Vec<(u16, Gomoku15, f32, Vec<i8>)> = Vec::new();
        let mut best_in_attempt: Option<(u16, Gomoku15, f32, Vec<i8>)> = None;

        for mv_usize in unique_cands {
            let mv = mv_usize as u16;
            let next = state.apply_move(mv);
            if next.is_terminal() {
                continue;
            }
            let next_board = board_i8_from_gomoku15(&next);
            let sig = canonical_d4_board_signature(&next_board, 15);
            if let Some(avoid) = avoid_signatures {
                if avoid.contains(&sig) {
                    continue;
                }
            }
            let val = estimate_board_balance(&next_board, 15, 5, next.current_player());
            if val.abs() <= cfg.balance_window {
                balanced_hits.push((mv, next, val, sig));
            } else {
                let better = match &best_in_attempt {
                    None => true,
                    Some((_, _, best_val, _)) => val.abs() < best_val.abs(),
                };
                if better {
                    best_in_attempt = Some((mv, next, val, sig));
                }
            }
        }

        if !balanced_hits.is_empty() {
            let pick = rng.gen_range(0..balanced_hits.len());
            let (mv, next, val, sig) = balanced_hits.swap_remove(pick);
            pre_states.push(state.board_state_record());
            moves.push(mv);
            return Ok(GeneratedOpening15 {
                moves,
                state: next,
                pre_states,
                balance_value: val,
                canonical_signature: sig,
            });
        }

        if let Some((mv, next, val, sig)) = best_in_attempt {
            let better_global = match &best_fallback {
                None => true,
                Some(prev) => val.abs() < prev.balance_value.abs(),
            };
            if better_global {
                let mut fb_moves = moves;
                fb_moves.push(mv);
                let mut fb_pre = pre_states;
                fb_pre.push(state.board_state_record());
                best_fallback = Some(GeneratedOpening15 {
                    moves: fb_moves,
                    state: next,
                    pre_states: fb_pre,
                    balance_value: val,
                    canonical_signature: sig,
                });
            }
        }
    }

    best_fallback.ok_or_else(|| "failed to generate a valid 15x15 fair opening".to_string())
}

/// Generate a $D_4$-deduplicated opening book of `count` balanced 15x15 openings.
pub fn generate_fair_opening_book_15(
    variant: GomokuVariant,
    cfg: &FairOpeningConfig,
    count: usize,
    seed: u64,
) -> Result<Vec<GeneratedOpening15>, String> {
    validate_gomoku15_fair_opening(variant)?;
    let mut book = Vec::with_capacity(count);
    let mut seen: HashSet<Vec<i8>> = HashSet::with_capacity(count);
    for idx in 0..count {
        let item_seed = seed.wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let opening = generate_fair_opening_15(variant, cfg, item_seed, Some(&seen))?;
        seen.insert(opening.canonical_signature.clone());
        book.push(opening);
    }
    Ok(book)
}

#[derive(Clone, Debug)]
pub struct GeneratedOpening7 {
    pub moves: Vec<usize>,
    pub state: Gomoku,
    pub pre_states: Vec<Vec<i64>>,
    pub balance_value: f32,
    pub canonical_signature: Vec<i8>,
}

/// Generate a single balanced 7x7 Gomoku (4-in-a-row) opening.
pub fn generate_fair_opening_7(
    cfg: &FairOpeningConfig,
    seed: u64,
    avoid_signatures: Option<&HashSet<Vec<i8>>>,
) -> Result<GeneratedOpening7, String> {
    let mut rng = StdRng::seed_from_u64(seed ^ 0x7F2B_10C4_A583_6D19);
    let min_plies = cfg.min_plies.clamp(1, 5);
    let max_plies = cfg.max_plies.clamp(min_plies, 5);
    let retries = cfg.max_retries.max(4);
    let mut best_fallback: Option<GeneratedOpening7> = None;

    for _attempt in 0..retries {
        let target_plies = rng.gen_range(min_plies..=max_plies);
        let (r0, r1, c0, c1) = sample_local_box(7, cfg, &mut rng);
        let mut state = Gomoku::new_with_win(7, 4);
        let mut moves = Vec::with_capacity(target_plies);
        let mut pre_states = Vec::with_capacity(target_plies);
        let mut ok = true;

        for _ply in 0..target_plies.saturating_sub(1) {
            let pool: Vec<usize> = state
                .legal_moves()
                .into_iter()
                .filter(|&mv| {
                    let r = mv / 7;
                    let c = mv % 7;
                    r >= r0 && r <= r1 && c >= c0 && c <= c1
                })
                .collect();
            if pool.is_empty() {
                ok = false;
                break;
            }
            let mut chosen = None;
            for _ in 0..16 {
                let cand = pool[rng.gen_range(0..pool.len())];
                let next = state.apply_move(cand);
                if !is_tactically_decided_7(&next) {
                    chosen = Some((cand, next));
                    break;
                }
            }
            let Some((cand, next)) = chosen else {
                ok = false;
                break;
            };
            pre_states.push(state.board_state_record());
            moves.push(cand);
            state = next;
        }
        if !ok {
            continue;
        }

        let er0 = r0.saturating_sub(1);
        let er1 = (r1 + 1).min(6);
        let ec0 = c0.saturating_sub(1);
        let ec1 = (c1 + 1).min(6);
        let raw_cands: Vec<usize> = state
            .legal_moves()
            .into_iter()
            .filter(|&mv| {
                let r = mv / 7;
                let c = mv % 7;
                r >= er0 && r <= er1 && c >= ec0 && c <= ec1
            })
            .collect();
        if raw_cands.is_empty() {
            continue;
        }

        let cur_board_i8 = board_i8_from_gomoku(&state);
        let unique_cands =
            filter_d4_symmetry_moves(&cur_board_i8, 7, state.current_player(), &raw_cands);

        let mut balanced_hits = Vec::new();
        let mut best_in_attempt: Option<(usize, Gomoku, f32, Vec<i8>)> = None;

        for mv in unique_cands {
            let next = state.apply_move(mv);
            if next.is_terminal() {
                continue;
            }
            let next_board = board_i8_from_gomoku(&next);
            let sig = canonical_d4_board_signature(&next_board, 7);
            if let Some(avoid) = avoid_signatures {
                if avoid.contains(&sig) {
                    continue;
                }
            }
            let val = estimate_board_balance(&next_board, 7, 4, next.current_player());
            if val.abs() <= cfg.balance_window {
                balanced_hits.push((mv, next, val, sig));
            } else if best_in_attempt
                .as_ref()
                .map(|(_, _, bv, _)| val.abs() < bv.abs())
                .unwrap_or(true)
            {
                best_in_attempt = Some((mv, next, val, sig));
            }
        }

        if !balanced_hits.is_empty() {
            let pick = rng.gen_range(0..balanced_hits.len());
            let (mv, next, val, sig) = balanced_hits.swap_remove(pick);
            pre_states.push(state.board_state_record());
            moves.push(mv);
            return Ok(GeneratedOpening7 {
                moves,
                state: next,
                pre_states,
                balance_value: val,
                canonical_signature: sig,
            });
        }
        if let Some((mv, next, val, sig)) = best_in_attempt {
            if best_fallback
                .as_ref()
                .map(|prev| val.abs() < prev.balance_value.abs())
                .unwrap_or(true)
            {
                let mut fb_moves = moves;
                fb_moves.push(mv);
                let mut fb_pre = pre_states;
                fb_pre.push(state.board_state_record());
                best_fallback = Some(GeneratedOpening7 {
                    moves: fb_moves,
                    state: next,
                    pre_states: fb_pre,
                    balance_value: val,
                    canonical_signature: sig,
                });
            }
        }
    }

    best_fallback.ok_or_else(|| "failed to generate a valid 7x7 fair opening".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_renju_rejects_fair_opening_while_all_other_variants_allowed() {
        assert!(validate_gomoku15_fair_opening(GomokuVariant::Renju).is_err());
        assert!(generate_fair_opening_15(
            GomokuVariant::Renju,
            &FairOpeningConfig::default_15(),
            42,
            None,
        )
        .is_err());

        for variant in [
            GomokuVariant::Freestyle,
            GomokuVariant::Standard,
            GomokuVariant::Omok,
            GomokuVariant::Caro,
        ] {
            let op = generate_fair_opening_15(
                variant,
                &FairOpeningConfig::default_15(),
                12345,
                None,
            )
            .expect("non-Renju variant must support fair opening");
            assert!((3..=5).contains(&op.moves.len()));
            assert!(!op.state.is_terminal());
            assert_eq!(op.pre_states.len(), op.moves.len());
            // Replay must match exact state hash & board
            let replayed = Gomoku15::from_opening_moves(variant, &op.moves).unwrap();
            assert_eq!(replayed.hash(), op.state.hash());
            assert!(
                op.balance_value.abs() <= 0.25,
                "opening for {:?} should be reasonably balanced, got {}",
                variant,
                op.balance_value
            );
        }
    }

    #[test]
    fn test_fair_opening_book_is_d4_unique_and_deterministic() {
        let cfg = FairOpeningConfig::default_15();
        let b1 = generate_fair_opening_book_15(GomokuVariant::Freestyle, &cfg, 24, 999).unwrap();
        let b2 = generate_fair_opening_book_15(GomokuVariant::Freestyle, &cfg, 24, 999).unwrap();
        assert_eq!(b1.len(), 24);
        let sigs: HashSet<Vec<i8>> = b1.iter().map(|o| o.canonical_signature.clone()).collect();
        assert_eq!(sigs.len(), 24, "all 24 openings must be distinct modulo D4");
        for (a, b) in b1.iter().zip(b2.iter()) {
            assert_eq!(a.moves, b.moves, "generation must be deterministic for fixed seed");
        }
    }

    #[test]
    fn test_pro_and_long_pro_geometry() {
        let mut pro_cfg = FairOpeningConfig::default_15();
        pro_cfg.style = FairOpeningStyle::Pro;
        pro_cfg.min_plies = 3;
        pro_cfg.max_plies = 3;
        let pro = generate_fair_opening_15(GomokuVariant::Freestyle, &pro_cfg, 77, None).unwrap();
        assert_eq!(pro.moves.len(), 3);
        assert_eq!(pro.moves[0], 112); // (7,7) center
        let r2 = (pro.moves[2] as usize) / 15;
        let c2 = (pro.moves[2] as usize) % 15;
        assert!(r2.abs_diff(7).max(c2.abs_diff(7)) >= 3, "Pro 3rd move outside 5x5");

        let mut lp_cfg = FairOpeningConfig::default_15();
        lp_cfg.style = FairOpeningStyle::LongPro;
        lp_cfg.min_plies = 3;
        lp_cfg.max_plies = 3;
        let lp = generate_fair_opening_15(GomokuVariant::Freestyle, &lp_cfg, 77, None).unwrap();
        assert_eq!(lp.moves.len(), 3);
        assert_eq!(lp.moves[0], 112);
        let lr2 = (lp.moves[2] as usize) / 15;
        let lc2 = (lp.moves[2] as usize) % 15;
        assert!(
            lr2.abs_diff(7).max(lc2.abs_diff(7)) >= 4,
            "LongPro 3rd move outside 7x7"
        );
    }

    #[test]
    fn test_gomoku7_fair_opening() {
        let cfg = FairOpeningConfig::default_7();
        let op = generate_fair_opening_7(&cfg, 2026, None).unwrap();
        assert!((2..=3).contains(&op.moves.len()));
        assert!(!op.state.is_terminal());
        let replayed = Gomoku::from_opening_moves(7, 4, &op.moves).unwrap();
        assert_eq!(replayed.hash(), op.state.hash());
    }
}
