//! QZ-Meta: native metalevel computation control (P2 rebuild, 2026-12-01).
//!
//! Reactive layer of the metacontroller, consumed directly by the production
//! search loops (`run_quartz`, `run_par_quartz`) and by the `mcts_server`
//! request handlers.  Each component is a *computation action* in the
//! rational-metareasoning sense: it either replaces NN evaluations with a
//! cheap exact computation (root certificate, see
//! [`crate::mcts::policy::tactical::tactical_certificate`]) or stops paying for
//! NN evaluations whose value of information for the final decision is
//! provably zero (budget lock).
//!
//! Switches (bit flags of the `meta_cert` request field):
//!
//! * `META_FORCED` — exact 2-ply root certificate (`Win`/`Block`/`Lost`).
//! * `META_WIN3`   — additionally the exact 3-ply `Win3` certificate.
//! * `META_LOCK`   — stop when the visit leader cannot be overtaken by the
//!   remaining budget (exact), or, with `kappa > 1`, when its margin exceeds
//!   `remaining / kappa` (relaxed, NOT decision preserving).
//! * `META_SHADOW` — compute certificates/lock times without acting on them
//!   (oracle-free headroom measurement inside the unmodified search).
//!
//! Exactness of the strict lock (visit-argmax decision rule): if at committed
//! root total `t` the leader has `n1` and every other edge at most `n2` with
//! `n1 > n2 + R`, where `R` bounds the number of further committed root
//! visits, then at every later stopping time each trailing edge has at most
//! `n2 + R < n1` visits while the leader keeps at least `n1`; the argmax (and
//! hence the decision, whatever the tie-break) is unchanged.  Bounds used:
//! serial loop `R = max_visits - t`; parallel adaptive loop
//! `R = max_visits + n_threads - 1 - t` (each worker checks before starting an
//! iteration and has at most one iteration in flight); parallel ticket loop
//! `R = limit - t`.

use std::sync::atomic::{AtomicU32, Ordering};

use crate::mcts::node::{ArenaRef, MctsNode};

pub use crate::mcts::policy::tactical::{
    is_forced_win_move, is_safe_move, tactical_certificate, CertKind, TacticalCertificate,
};

pub const META_FORCED: u32 = 1;
pub const META_WIN3: u32 = 2;
pub const META_LOCK: u32 = 4;
pub const META_SHADOW: u32 = 8;
/// Decided-leaf certificates inside the tree (multi-depth extension of FORCED).
pub const META_INTERNAL: u32 = 16;
// Origin111: flags for the opt-in graph-proof variants; base INTERNAL required.
pub const META_F2: u32 = 32;
pub const META_F3: u32 = 64;
pub const META_F5: u32 = 128;
pub const META_M5: u32 = 256;
pub const META_D5:u32=512;
pub const META_E5:u32=1024;
pub const META_R5:u32=2048;
pub const META_S5:u32=4096;
pub const META_B5:u32=8192;
pub const META_T5:u32=16384;
pub const META_V114:u32=32768;
pub const META_Q114:u32=65536;
pub const META_J114:u32=131072;
pub const META_K114:u32=262144;
pub const META_H114:u32=524288;

/// Exact value of a non-terminal state from the side to move's perspective
/// when it is decided by terminal semantics within two plies:
/// `+1` if the mover has an immediate win; `-1` if the mover has none and
/// every mover move leaves the opponent an immediate win.  `None` otherwise.
/// Cost: O(L) probes for the win test, O(L) per examined reply for the loss
/// test with early exit at the first non-losing reply.
pub fn decided_value<G: crate::game::GameState>(state: &G) -> Option<f32> {
    if state.is_terminal() {
        return Some(state.outcome());
    }
    let legal = state.legal_moves();
    if legal.is_empty() {
        return None;
    }
    if legal.iter().any(|&m| state.is_winning_move(m)) {
        return Some(1.0);
    }
    for &m in &legal {
        let next = state.apply_move(m);
        if next.is_terminal() {
            return None; // draw by full board: not a forced loss
        }
        if !next.legal_moves().into_iter().any(|r| next.is_winning_move(r)) {
            return None;
        }
    }
    Some(-1.0)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MetaConfig {
    pub flags: u32,
    /// Relaxed-lock factor; `1.0` = exact lock only.
    pub kappa: f32,
    /// Relaxed lock is consulted only once the root has this many visits.
    pub kappa_min_visits: u32,
}

impl MetaConfig {
    pub fn from_flags(flags: u32, kappa: f32, kappa_min_visits: u32) -> Self {
        MetaConfig {
            flags,
            kappa: if kappa.is_finite() && kappa >= 1.0 {
                kappa
            } else {
                1.0
            },
            kappa_min_visits,
        }
    }
    #[inline]
    pub fn forced(&self) -> bool {
        self.flags & META_FORCED != 0
    }
    #[inline]
    pub fn win3(&self) -> bool {
        self.flags & META_WIN3 != 0
    }
    #[inline]
    pub fn lock(&self) -> bool {
        self.flags & META_LOCK != 0
    }
    #[inline]
    pub fn shadow(&self) -> bool {
        self.flags & META_SHADOW != 0
    }
    #[inline]
    pub fn internal(&self) -> bool {
        self.flags & META_INTERNAL != 0
    }
    pub fn proof111_mode(&self) -> u32 {
        if !self.internal() { return 0; }
        match self.flags & (META_F2|META_F3|META_F5|META_M5|META_D5|META_E5|META_R5|META_S5|META_B5|META_T5) {
            META_F2=>1, META_F3=>2, META_F5=>3, META_M5=>4, META_D5=>5,META_E5=>6,META_R5=>7,META_S5=>8,META_B5=>9,META_T5=>10,_=>0
        }
    }
    pub fn reinvest114_mode(&self)->u32{
        match self.flags&(META_V114|META_Q114|META_J114|META_K114|META_H114){
            META_V114=>1,META_Q114=>2,META_J114=>3,META_K114=>4,META_H114=>5,_=>0
        }
    }
    /// Whether the search loop evaluates the lock predicate at all.
    #[inline]
    pub fn lock_active(&self) -> bool {
        self.lock() || self.shadow()
    }
}

/// Top-two committed root visit counts `(n1, n2)`.
#[inline]
pub fn top2_visits<M: Copy + Send + Sync + 'static>(root: &ArenaRef<MctsNode<M>>) -> (u32, u32) {
    let mut n1 = 0u32;
    let mut n2 = 0u32;
    for e in root.read_edges() {
        let n = e.n.load(Ordering::Acquire);
        if n > n1 {
            n2 = n1;
            n1 = n;
        } else if n > n2 {
            n2 = n;
        }
    }
    (n1, n2)
}

/// Exact lock: strict inequality makes it independent of the tie-break rule.
#[inline]
pub fn exact_lock(n1: u32, n2: u32, remaining: u32) -> bool {
    n1 > n2.saturating_add(remaining)
}

/// Relaxed lock (`kappa >= 1`).
#[inline]
pub fn kappa_lock(n1: u32, n2: u32, remaining: u32, kappa: f32) -> bool {
    (n1.saturating_sub(n2)) as f32 * kappa > remaining as f32
}

/// Per-search metalevel telemetry, shared by worker threads.
#[derive(Debug)]
pub struct MetaTelemetry {
    /// Root total at which the exact lock first held (`u32::MAX` = never).
    pub first_exact_lock: AtomicU32,
    /// Root total at which exact-or-relaxed lock first held.
    pub first_kappa_lock: AtomicU32,
    /// 1 if the loop stopped because of a lock.
    pub lock_stopped: AtomicU32,
    pub reinvest114: parking_lot::Mutex<Option<crate::mcts::reinvest114::Receipt>>,
}

impl Default for MetaTelemetry {
    fn default() -> Self {
        MetaTelemetry {
            first_exact_lock: AtomicU32::new(u32::MAX),
            first_kappa_lock: AtomicU32::new(u32::MAX),
            lock_stopped: AtomicU32::new(0),
            reinvest114:parking_lot::Mutex::new(None),
        }
    }
}

impl MetaTelemetry {
    pub fn reset(&self) {
        *self.reinvest114.lock()=None;
        self.first_exact_lock.store(u32::MAX, Ordering::Relaxed);
        self.first_kappa_lock.store(u32::MAX, Ordering::Relaxed);
        self.lock_stopped.store(0, Ordering::Relaxed);
    }

    /// Evaluate the lock predicates and record first-hit times.  Returns
    /// `true` when the loop must stop (lock switch on, not shadow-only).
    /// `cap` is the largest committed root total the calling loop can reach.
    pub fn check_lock<M: Copy + Send + Sync + 'static>(
        &self,
        cfg: &MetaConfig,
        root: &ArenaRef<MctsNode<M>>,
        cap: u32,
    ) -> bool {
        let total = root.n_total.load(Ordering::Acquire);
        let remaining = cap.saturating_sub(total);
        let (n1, n2) = top2_visits(root);
        let exact = exact_lock(n1, n2, remaining);
        if exact {
            self.first_exact_lock.fetch_min(total, Ordering::AcqRel);
        }
        let relaxed = cfg.kappa > 1.0
            && total >= cfg.kappa_min_visits
            && kappa_lock(n1, n2, remaining, cfg.kappa);
        if exact || relaxed {
            self.first_kappa_lock.fetch_min(total, Ordering::AcqRel);
        }
        if cfg.lock() && (exact || relaxed) {
            self.lock_stopped.store(1, Ordering::Relaxed);
            return true;
        }
        false
    }

    /// `(first exact lock, first exact-or-relaxed lock, stopped by lock)`.
    pub fn snapshot(&self) -> (Option<u32>, Option<u32>, bool) {
        let a = self.first_exact_lock.load(Ordering::Acquire);
        let b = self.first_kappa_lock.load(Ordering::Acquire);
        (
            (a != u32::MAX).then_some(a),
            (b != u32::MAX).then_some(b),
            self.lock_stopped.load(Ordering::Acquire) != 0,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::GameState;
    use crate::games::Gomoku;

    fn board(stones: &[(usize, i64)], to_move: u8) -> Gomoku {
        let mut b = vec![0i64; 49];
        for &(i, c) in stones {
            b[i] = c;
        }
        Gomoku::from_board_12(7, 4, &b, to_move)
    }

    #[test]
    fn exact_lock_is_strict() {
        assert!(!exact_lock(10, 5, 5));
        assert!(exact_lock(11, 5, 5));
        assert!(exact_lock(1, 0, 0));
        assert!(!exact_lock(0, 0, 0));
        assert!(!kappa_lock(10, 5, 10, 1.0));
        assert!(kappa_lock(10, 5, 9, 2.0));
    }

    #[test]
    fn win_certificate_matches_first_winning_move() {
        let s = board(&[(0, 1), (1, 1), (2, 1), (8, 2), (9, 2), (10, 2)], 1);
        let c = tactical_certificate(&s, true).expect("win");
        assert_eq!(c.kind, CertKind::Win);
        assert_eq!(c.mv, 3);
        let first = s
            .legal_moves()
            .into_iter()
            .find(|&m| s.is_winning_move(m))
            .unwrap();
        assert_eq!(c.mv, first, "same choice as MctsEngine::best_move root_forced_win");
    }

    #[test]
    fn block_certificate_is_unique_safe_move() {
        // White (2) holds 0,1,2 on row 0 and threatens 3; black has no win.
        let s = board(&[(0, 2), (1, 2), (2, 2), (16, 1), (24, 1)], 1);
        let c = tactical_certificate(&s, true).expect("block");
        assert_eq!(c.kind, CertKind::Block);
        assert_eq!(c.mv, 3);
        assert_eq!(c.safe, 1);
    }

    #[test]
    fn lost_certificate_when_double_threat() {
        // White threatens 3 (row 0) and 21 (column 0: 0,7,14).
        let s = board(
            &[(0, 2), (1, 2), (2, 2), (7, 2), (14, 2), (30, 1), (31, 1), (40, 1)],
            1,
        );
        let c = tactical_certificate(&s, false).expect("lost");
        assert_eq!(c.kind, CertKind::Lost);
        assert_eq!(c.safe, 0);
    }

    #[test]
    fn quiet_position_has_no_certificate() {
        let s = board(&[(24, 1)], 2);
        assert!(tactical_certificate(&s, true).is_none());
    }

    /// Deterministic, non-uniform test evaluator (hash-derived priors/value)
    /// so that searches are reproducible and non-degenerate.
    struct HashEval;
    impl crate::game::Evaluator<Gomoku> for HashEval {
        fn evaluate(&self, s: &Gomoku) -> crate::game::EvalResult<usize> {
            let h = s.hash();
            let mut policy: Vec<(usize, f32)> = s
                .legal_moves()
                .into_iter()
                .map(|m| {
                    let x = crate::game::tt_mix64(h ^ (m as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    let w = 0.02 + ((x % 1000) as f32 / 1000.0).powi(3);
                    (m, w)
                })
                .collect();
            let z: f32 = policy.iter().map(|p| p.1).sum();
            for p in &mut policy {
                p.1 /= z;
            }
            let v = ((crate::game::tt_mix64(h) % 2001) as f32 / 1000.0 - 1.0) * 0.6;
            crate::game::EvalResult { policy, value: v }
        }
    }

    fn random_position(seed: u64, plies: usize) -> Gomoku {
        let mut s = Gomoku::from_board_12(7, 4, &[0i64; 49], 1);
        let mut x = seed;
        for _ in 0..plies {
            if s.is_terminal() {
                break;
            }
            let legal = s.legal_moves();
            x = crate::game::tt_mix64(x.wrapping_add(0x1234_5678));
            let m = legal[(x % legal.len() as u64) as usize];
            if s.is_winning_move(m) {
                continue;
            }
            s = s.apply_move(m);
        }
        s
    }

    /// Semantic regression for the exact lock on the production serial
    /// A1-style path (`run_quartz`, VOC halting): the decision with the lock
    /// equals the decision without it in every position, and the lock never
    /// spends more evaluator calls.
    #[test]
    fn exact_lock_preserves_serial_quartz_decision() {
        use crate::mcts::quartz::{QuartzConfig, QuartzController};
        use crate::mcts::{MctsConfig, MctsEngine};
        let mut saved = 0u64;
        let mut total = 0u64;
        for seed in 0..120u64 {
            let s = random_position(seed, (seed % 17) as usize);
            if s.is_terminal() {
                continue;
            }
            let base = MctsConfig::evaluation(2.0).with_quartz(QuartzConfig {
                min_visits: 15,
                check_interval: 20,
                ..Default::default()
            });
            let mut with_lock = base.clone();
            with_lock.meta = Some(MetaConfig::from_flags(META_LOCK, 1.0, 0));
            let e0 = MctsEngine::new(s.clone(), std::sync::Arc::new(HashEval), base);
            let mut c0 = QuartzController::new(64, e0.config.quartz.clone().unwrap());
            e0.run_quartz(&mut c0);
            let e1 = MctsEngine::new(s.clone(), std::sync::Arc::new(HashEval), with_lock);
            let mut c1 = QuartzController::new(64, e1.config.quartz.clone().unwrap());
            e1.run_quartz(&mut c1);
            assert_eq!(e0.best_move(), e1.best_move(), "seed {seed}");
            assert!(e1.evaluator_call_count() <= e0.evaluator_call_count());
            saved += e0.evaluator_call_count() - e1.evaluator_call_count();
            total += e0.evaluator_call_count();
        }
        assert!(total > 0);
        eprintln!("exact lock saved {saved}/{total} evaluator calls");
    }

    /// Multi-depth extension: with decided-leaf certificates the plain A1-style
    /// search finds the unique block without a root certificate and spends
    /// fewer evaluator calls, because every non-blocking child is decided.
    #[test]
    fn internal_certificates_make_search_block() {
        use crate::mcts::quartz::{QuartzConfig, QuartzController};
        use crate::mcts::{MctsConfig, MctsEngine};
        // White (2) holds 0,1,2 and threatens 3; black stones scattered.
        let s = board(&[(0, 2), (1, 2), (2, 2), (24, 1), (30, 1), (46, 1)], 1);
        let base = MctsConfig::evaluation(2.0).with_quartz(QuartzConfig {
            min_visits: 15,
            check_interval: 20,
            ..Default::default()
        });
        let mut with_int = base.clone();
        with_int.meta = Some(MetaConfig::from_flags(META_INTERNAL, 1.0, 0));
        let e0 = MctsEngine::new(s.clone(), std::sync::Arc::new(HashEval), base);
        let mut c0 = QuartzController::new(64, e0.config.quartz.clone().unwrap());
        e0.run_quartz(&mut c0);
        let e1 = MctsEngine::new(s.clone(), std::sync::Arc::new(HashEval), with_int);
        let mut c1 = QuartzController::new(64, e1.config.quartz.clone().unwrap());
        e1.run_quartz(&mut c1);
        assert_eq!(e1.best_move(), Some(3), "internal certificates must find the block");
        assert!(e1.evaluator_call_count() < e0.evaluator_call_count());
        eprintln!(
            "plain best {:?} calls {} | internal best {:?} calls {}",
            e0.best_move(),
            e0.evaluator_call_count(),
            e1.best_move(),
            e1.evaluator_call_count()
        );
    }

    #[test]
    fn decided_value_cases() {
        // mover (black) has an immediate win at 3
        let w = board(&[(0, 1), (1, 1), (2, 1), (8, 2), (9, 2), (10, 2)], 1);
        assert_eq!(decided_value(&w), Some(1.0));
        // mover (black) faces two threats (3 and 21) and has no win
        let l = board(&[(0, 2), (1, 2), (2, 2), (7, 2), (14, 2), (30, 1), (31, 1), (40, 1)], 1);
        assert_eq!(decided_value(&l), Some(-1.0));
        // single threat: not decided (the block exists)
        let b = board(&[(0, 2), (1, 2), (2, 2), (16, 1), (24, 1)], 1);
        assert_eq!(decided_value(&b), None);
    }

    #[test]
    fn win3_certificate_is_a_proof() {
        // Black 16,17 on row 2 (cols 2,3) with open ends; white far away.
        let s = board(&[(16, 1), (17, 1), (40, 2), (47, 2)], 1);
        let c = tactical_certificate(&s, true).expect("win3");
        assert_eq!(c.kind, CertKind::Win3);
        let after = s.apply_move(c.mv);
        assert!(!after.legal_moves().into_iter().any(|r| after.is_winning_move(r)));
        for r in after.legal_moves() {
            let s2 = after.apply_move(r);
            assert!(s2.legal_moves().into_iter().any(|w| s2.is_winning_move(w)));
        }
    }
}
