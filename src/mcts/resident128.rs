//! Serial, full-history, strict-identity resident search experiment.
//! All persistent statistics belong to one frozen evaluator and game.
use super::{
    adaptive117, causal115,
    reinvest114::{Arm, Cost},
    MctsEngine,
};
use crate::{game::GameState, games::Gomoku};
use serde::Serialize;
use std::sync::atomic::Ordering::Relaxed;

#[derive(Clone, Debug, Serialize)]
pub(crate) struct RootArm {
    pub mv: usize,
    pub n: u32,
    pub w: f64,
    pub exact: Option<f64>,
    pub prior: f32,
}
#[derive(Debug, Serialize)]
pub(crate) struct Step {
    pub path: Vec<usize>,
    pub leaf_key: [u64; 3],
    pub leaf_value: f32,
    pub n_before: u32,
    pub n_after: u32,
    pub w_before: f64,
    pub w_after: f64,
    pub nn: u64,
}
pub(crate) fn fresh_budget(ns: &[u32], eligible: &[usize], b: u32, mode: u8) -> (bool, u32, u32) {
    let n: u32 = ns.iter().sum();
    if mode <= 2 {
        return (false, b, 0);
    }
    if mode == 3 {
        return (false, b.saturating_sub(n), 0);
    }
    let mut q = eligible.to_vec();
    q.sort_unstable_by_key(|&i| std::cmp::Reverse((ns[i], i)));
    let d = if q.len() < 2 {
        0
    } else {
        ns[q[0]] - ns[q[1]] + u32::from(q[1] < q[0])
    };
    (
        d > b,
        b.div_ceil(2).max(b.saturating_sub(n)).max(d.min(b)),
        d,
    )
}
impl MctsEngine<Gomoku> {
    pub(crate) fn snapshot128(&self) -> Vec<RootArm> {
        self.root
            .read_edges()
            .iter()
            .map(|e| {
                let a = Arm::from_edge(e);
                RootArm {
                    mv: e.mv,
                    n: a.n,
                    w: a.w,
                    exact: a.exact,
                    prior: a.prior,
                }
            })
            .collect()
    }
    // Do not expand intermediate (e.g. opponent) nodes. A failed walk
    // leaves the engine unchanged, and its caller may rebuild from raw eval.
    pub(crate) fn promote128(&mut self, suffix: &[usize], target: &Gomoku) -> (bool, usize) {
        let mut s = self.root_state.clone();
        let mut node = self.root;
        let mut matched = 0;
        for &m in suffix {
            if node.terminal_value.is_some() || s.is_terminal() {
                return (false, matched);
            }
            let Some(e) = node.read_edges().iter().find(|e| e.mv == m) else {
                return (false, matched);
            };
            node = e.child;
            s.apply_move_in_place(m);
            matched += 1;
        }
        assert_eq!(s.identity127(), target.identity127());
        if node.terminal_value.is_some() {
            return (false, matched);
        }
        self.root = node;
        self.root_state = s;
        self.root_noise = None;
        self.clear_quartz_stats();
        self.par_ctrl.reset_for_search();
        self.selection_telemetry.reset();
        self.meta_tel.reset();
        (true, matched)
    }
    pub(crate) fn complete_root128(&mut self) {
        self.tt.visit127(&self.root, self.root_state.identity127());
        self.expand_root();
    }
    pub(crate) fn run128(
        &self,
        b: u32,
        mode: u8,
        contract: Option<u8>,
        audit: bool,
    ) -> serde_json::Value {
        assert!(self.config.pw.is_none() && self.config.dirichlet.is_none());
        self.par_ctrl.set_n_threads(1);
        self.par_ctrl.reset_for_search();
        self.selection_telemetry.reset();
        self.meta_tel.reset();
        self.clear_quartz_stats();
        let inherited = self.snapshot128();
        let old_n = self.root.n_total.load(Relaxed);
        assert_eq!(old_n, inherited.iter().map(|a| a.n).sum::<u32>());
        assert_eq!(inherited.len(), self.root_state.legal_move_count());
        let eligible = inherited
            .iter()
            .enumerate()
            .filter(|(_, a)| a.exact != Some(-1.))
            .map(|(i, _)| i)
            .collect::<Vec<_>>();
        let (reset, bought, d) = fresh_budget(
            &inherited.iter().map(|a| a.n).collect::<Vec<_>>(),
            &eligible,
            b,
            mode,
        );
        let clear = mode == 1 || reset;
        let (reset_nodes, reset_edges, reset_visits) = if clear && old_n > 0 || mode == 1 {
            self.tt.clear_stats128(self.root)
        } else {
            (0, 0, 0)
        };
        let start = self.snapshot128();
        let start_n = self.root.n_total.load(Relaxed);
        if clear {
            assert_eq!(start_n, 0);
        }
        let planned = if clear { b } else { bought };
        let initial = self.evaluator_call_count();
        let mut scratch = super::select::SelectScratch::new(&self.root_state);
        let mut steps = Vec::<Step>::new();
        let c = contract.unwrap_or(0);
        let tick = std::time::Instant::now();
        let root_key = self.root_state.identity127().unwrap().1;
        let mut walks = 0u32;
        let mut avoided = 0usize;
        let mut replayed = 0usize;
        let mut blocks = Vec::new();
        let mut checks = 0u32;
        let mut contracted = 0u32;
        while steps.len() < (planned as usize) {
            let arms: Vec<Arm> = self.root.read_edges().iter().map(Arm::from_edge).collect();
            if arms.iter().any(|a| a.exact == Some(1.)) || arms.iter().all(|a| a.exact.is_some()) {
                break;
            }
            let paid = self.evaluator_call_count();
            let (path, leaf, leaf_key) = if c == 0 {
                let s = super::select::select_in_place_filtered(
                    &self.root,
                    &mut scratch,
                    self.config.c_puct,
                    None,
                    None,
                    0,
                    &self.tt,
                    None,
                    self.config.exact_terminal_value,
                    self.config.fpu_reduction,
                    false,
                    &self.par_ctrl,
                    None,
                    true,
                );
                (s.path, s.leaf, scratch.state_mut().identity127().unwrap().1)
            } else {
                walks += 1;
                super::select::graph129(
                    &self.root,
                    root_key,
                    self.config.c_puct,
                    &self.tt,
                    self.config.exact_terminal_value,
                    self.config.fpu_reduction,
                )
            };
            assert!(!path.is_empty());
            let i = path[0].edge_idx;
            let moves: Vec<usize> = path
                .iter()
                .map(|p| p.parent.read_edges()[p.edge_idx].mv)
                .collect();
            let a = Arm::from_edge(&self.root.read_edges()[i]);
            let v = if c == 0 {
                let v = super::expand::expand_and_evaluate_in_place(
                    &leaf,
                    scratch.state_mut(),
                    self.evaluator.as_ref(),
                    &self.tt,
                    None,
                );
                scratch.reset_to_root();
                v
            } else if let Some(v) = leaf.terminal_value {
                avoided += 2 * path.len();
                v
            } else {
                let mut s = self.root_state.clone();
                for &m in &moves {
                    s.apply_move_in_place(m);
                }
                assert_eq!(s.identity127().unwrap().1, leaf_key);
                replayed += path.len();
                avoided += path.len();
                super::expand::expand_and_evaluate_in_place(
                    &leaf,
                    &mut s,
                    self.evaluator.as_ref(),
                    &self.tt,
                    None,
                )
            };
            super::backup::backprop::<Gomoku>(&path, v);
            let z = Arm::from_edge(&self.root.read_edges()[i]);
            let nn = self.evaluator_call_count() - paid;
            assert!(nn <= 1 && z.n == a.n + 1);
            let repeated = c == 2
                && nn == 0
                && steps
                    .last()
                    .is_some_and(|s| s.nn == 0 && s.path == moves && s.leaf_value == v);
            steps.push(Step {
                path: moves,
                leaf_key,
                leaf_value: v,
                n_before: a.n,
                n_after: z.n,
                w_before: a.w,
                w_after: z.w,
                nn,
            });
            if repeated && leaf.terminal_value == Some(v) {
                let moves = steps.last().unwrap().path.clone();
                let mut k = (planned - steps.len() as u32).min(16);
                // Smallest admitted block is two logical visits; avoid guards
                // on the overwhelmingly common isolated free path.
                while k >= 2 {
                    checks += 1;
                    if super::contract129::certified(
                        &path,
                        v,
                        k,
                        self.config.c_puct,
                        self.config.exact_terminal_value,
                        self.config.fpu_reduction,
                    ) {
                        let at = steps.len();
                        let mut n = z.n;
                        let mut w = z.w;
                        let reward = if path.len() % 2 == 0 {
                            v as f64
                        } else {
                            -(v as f64)
                        };
                        super::contract129::replay(&path, v, k);
                        super::contract129::audit_repeat(&self.tt, root_key, &path, leaf, k);
                        for _ in 0..k {
                            let old = w;
                            w += reward;
                            steps.push(Step {
                                path: moves.clone(),
                                leaf_key,
                                leaf_value: v,
                                n_before: n,
                                n_after: n + 1,
                                w_before: old,
                                w_after: w,
                                nn: 0,
                            });
                            n += 1;
                        }
                        let end = Arm::from_edge(&self.root.read_edges()[i]);
                        assert_eq!(end.n, n);
                        assert_eq!(end.w.to_bits(), w.to_bits());
                        blocks.push(serde_json::json!({"at":at,"k":k,"path":moves,"leaf_key":leaf_key,"value":v}));
                        contracted += k;
                        avoided += 2 * path.len() * k as usize;
                        break;
                    }
                    k /= 2;
                }
            }
        }
        let loop_ns = tick.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        let end = self.snapshot128();
        let end_n = self.root.n_total.load(Relaxed);
        assert_eq!(end_n, start_n + steps.len() as u32);
        let mut arms: Vec<Arm> = self.root.read_edges().iter().map(Arm::from_edge).collect();
        let mut decision = None;
        if !arms.iter().any(|a| a.exact == Some(1.)) && !arms.iter().all(|a| a.exact.is_some()) {
            let costs = vec![Cost::default(); arms.len()];
            let len = arms.len();
            let masks = self.root_state.proof111_masks().unwrap();
            let mut x = adaptive117::decide(
                &arms,
                &costs,
                len,
                len,
                self.evaluator_call_count() - initial,
                adaptive117::Policy { kind: 32 },
                b,
                Some(masks),
            );
            x.base.at = end_n;
            if x.action == 3 {
                x.prove(
                    masks.0,
                    masks.1,
                    &end.iter().map(|a| a.mv).collect::<Vec<_>>(),
                );
            }
            x.overlay(&mut arms);
            decision = Some(x);
        }
        let i = causal115::recommend(&arms, false).unwrap();
        let calls = self.evaluator_call_count() - initial;
        assert_eq!(calls, steps.iter().map(|s| s.nn).sum::<u64>());
        let mut receipt = serde_json::json!({"inherited":inherited,"start":start,"end":end,"old_n":old_n,"start_n":start_n,"end_n":end_n,
            "reset":clear,"reset_nodes":reset_nodes,"reset_edges":reset_edges,"reset_visits":reset_visits,
            "gap_required":d,"planned":planned,"additional":steps.len(),"loop_calls":calls,"steps":steps,
            "best":end[i].mv,"recommended_idx":i,"value":arms[i].q(),"proof":decision});
        if contract.is_some() {
            receipt["contraction129"] = serde_json::json!({"mode":c,"walks":walks,"avoided_board_actions":avoided,"replayed_board_actions":replayed,"checks":checks,"contracted":contracted,"blocks":blocks,"loop_ns":loop_ns,"digest":if audit{self.tt.digest129(self.root)}else{serde_json::Value::Null}});
        }
        receipt
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn resident128_budget_and_ties() {
        assert_eq!(fresh_budget(&[12, 5, 0], &[0, 1, 2], 16, 4), (false, 8, 7));
        assert_eq!(fresh_budget(&[5, 12, 0], &[0, 1, 2], 16, 4), (false, 8, 8));
        assert_eq!(fresh_budget(&[0, 30], &[0, 1], 16, 4), (true, 16, 31));
        assert_eq!(fresh_budget(&[0, 30], &[0, 1], 16, 3), (false, 0, 0));
    }
}
