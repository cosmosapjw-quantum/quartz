//! Origin130: exact WDL knowledge is not an empirical MCTS observation.
use super::{
    causal115,
    node::{ArenaRef, MctsNode},
    reinvest114::Arm,
    MctsEngine,
};
use crate::{game::GameState, games::Gomoku};
use serde::Serialize;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::Ordering::Relaxed;

pub(crate) type Key = [u64; 3];
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct Bounds(pub i8, pub i8);
impl Bounds {
    const UNKNOWN: Self = Self(-1, 1);
    fn terminal(v: f32) -> Self {
        assert!([-1., 0., 1.].contains(&v));
        Self(v as i8, v as i8)
    }
    pub(crate) fn negate(self) -> Self {
        Self(-self.1, -self.0)
    }
    pub(crate) fn exact(self) -> bool {
        self.0 == self.1
    }
}
#[derive(Default)]
struct Entry {
    bounds: Option<Bounds>,
    children: Option<Vec<Key>>,
    parents: Vec<Key>,
}
#[derive(Default)]
pub(crate) struct Controller {
    nodes: HashMap<Key, Entry>,
    updates: u64,
    scans: u64,
    pub(crate) omitted: u64,
}
impl Controller {
    pub(crate) fn bound(&self, k: Key) -> Bounds {
        self.nodes
            .get(&k)
            .and_then(|e| e.bounds)
            .unwrap_or(Bounds::UNKNOWN)
    }
    fn propagate(&mut self, seeds: Vec<Key>) {
        let mut todo: VecDeque<_> = seeds.into();
        while let Some(k) = todo.pop_front() {
            let Some(children) = self.nodes[&k].children.as_ref() else {
                continue;
            };
            assert!(!children.is_empty());
            self.scans += children.len() as u64;
            let mut lo = -1;
            let mut hi = -1;
            for &c in children {
                let a = self.bound(c).negate();
                lo = lo.max(a.0);
                hi = hi.max(a.1);
            }
            let old = self.bound(k);
            assert!(lo >= old.0 && hi <= old.1 && lo <= hi);
            let new = Bounds(lo, hi);
            if new != old {
                let e = self.nodes.get_mut(&k).unwrap();
                e.bounds = Some(new);
                todo.extend(e.parents.iter().copied());
                self.updates += 1;
            }
        }
    }
    fn register(&mut self, k: Key, children: Vec<(Key, Option<Bounds>)>) {
        assert!(!children.is_empty());
        assert!(self.nodes.entry(k).or_default().children.is_none());
        let mut seeds = vec![k];
        for &(c, t) in &children {
            let ent = self.nodes.entry(c).or_default();
            if let Some(v) = t {
                assert!(v.exact() && ent.children.is_none());
                if let Some(old) = ent.bounds {
                    assert_eq!(old, v);
                } else {
                    ent.bounds = Some(v);
                    seeds.extend(ent.parents.iter().copied());
                }
            }
            assert!(!ent.parents.contains(&k));
            ent.parents.push(k);
        }
        self.nodes.get_mut(&k).unwrap().children =
            Some(children.into_iter().map(|x| x.0).collect());
        self.propagate(seeds);
    }
    pub(crate) fn observe(&mut self, k: Key, node: ArenaRef<MctsNode<usize>>) {
        assert!(node.is_expanded() && node.terminal_value.is_none());
        let edges = node.read_edges();
        let mut legal = 0u64;
        let mut children = Vec::with_capacity(edges.len());
        for e in edges.iter() {
            assert!(e.mv < 49 && legal & (1u64 << e.mv) == 0);
            legal |= 1u64 << e.mv;
            children.push((
                super::contract129::next(k, e.mv),
                e.child.terminal_value.map(Bounds::terminal),
            ));
        }
        assert_eq!(legal, ((1u64 << 49) - 1) & !(k[0] | k[1]));
        assert_eq!(edges.len(), node.candidate_count());
        self.register(k, children);
    }
    fn actions(&self, k: Key) -> Vec<Bounds> {
        self.nodes[&k]
            .children
            .as_ref()
            .unwrap()
            .iter()
            .map(|&c| self.bound(c).negate())
            .collect()
    }
    fn regret(a: &[Bounds], i: usize) -> i8 {
        a.iter()
            .enumerate()
            .filter(|(j, _)| *j != i)
            .map(|(_, b)| b.1 - a[i].0)
            .fold(0, i8::max)
    }
    fn witness(a: &[Bounds]) -> Option<usize> {
        (0..a.len()).find(|&i| Self::regret(a, i) == 0)
    }
}

impl MctsEngine<Gomoku> {
    pub(crate) fn run130(&self, b: u32, mode: u8) -> serde_json::Value {
        assert!((3..=5).contains(&mode));
        assert!(self.config.pw.is_none() && self.config.dirichlet.is_none());
        self.par_ctrl.set_n_threads(1);
        self.par_ctrl.reset_for_search();
        self.selection_telemetry.reset();
        self.meta_tel.reset();
        self.clear_quartz_stats();
        let key = self.root_state.identity127().unwrap().1;
        let initial = self.evaluator_call_count();
        let start = self.snapshot128();
        assert_eq!(self.root.n_total.load(Relaxed), 0);
        assert_eq!(start.len(), self.root_state.legal_move_count());
        let tick = std::time::Instant::now();
        let mut ctrl = Controller::default();
        if mode != 3 {
            ctrl.observe(key, self.root);
        }
        let mut steps = Vec::new();
        let stop;
        loop {
            let arms: Vec<_> = self.root.read_edges().iter().map(Arm::from_edge).collect();
            if mode == 3
                && (arms.iter().any(|a| a.exact == Some(1.))
                    || arms.iter().all(|a| a.exact.is_some()))
            {
                stop = "terminal_root";
                break;
            }
            if mode != 3 && ctrl.bound(key).exact() {
                stop = "exact_value";
                break;
            }
            if mode == 5 && Controller::witness(&ctrl.actions(key)).is_some() {
                stop = "exact_decision";
                break;
            }
            let paid = self.evaluator_call_count() - initial;
            if paid >= u64::from(b) {
                stop = "nn_cap";
                break;
            }
            if steps.len() >= 4 * b as usize {
                stop = "visit_cap";
                break;
            }
            let (path, leaf, leaf_key) = if mode == 3 {
                super::select::graph129(
                    &self.root,
                    key,
                    self.config.c_puct,
                    &self.tt,
                    self.config.exact_terminal_value,
                    self.config.fpu_reduction,
                )
            } else {
                super::select::graph130(
                    &self.root,
                    key,
                    self.config.c_puct,
                    &self.tt,
                    self.config.exact_terminal_value,
                    self.config.fpu_reduction,
                    &mut ctrl,
                )
            };
            assert!(!path.is_empty());
            let moves: Vec<usize> = path
                .iter()
                .map(|p| p.parent.read_edges()[p.edge_idx].mv)
                .collect();
            let i = path[0].edge_idx;
            let a = Arm::from_edge(&self.root.read_edges()[i]);
            let v = if let Some(v) = leaf.terminal_value {
                assert_eq!(mode, 3);
                v
            } else {
                let mut s = self.root_state.clone();
                for &m in &moves {
                    s.apply_move_in_place(m);
                }
                assert_eq!(s.identity127().unwrap().1, leaf_key);
                let v = super::expand::expand_and_evaluate_in_place(
                    &leaf,
                    &mut s,
                    self.evaluator.as_ref(),
                    &self.tt,
                    None,
                );
                if mode != 3 {
                    ctrl.observe(leaf_key, leaf);
                }
                v
            };
            // Exactly one empirical backup per actual search visit. In P/Q every
            // selected leaf required a new NN query; proof propagation alone never calls this.
            super::backup::backprop::<Gomoku>(&path, v);
            let z = Arm::from_edge(&self.root.read_edges()[i]);
            let nn = self.evaluator_call_count() - initial - paid;
            assert!(nn <= 1 && z.n == a.n + 1 && (mode == 3 || nn == 1));
            steps.push(super::resident128::Step {
                path: moves,
                leaf_key,
                leaf_value: v,
                n_before: a.n,
                n_after: z.n,
                w_before: a.w,
                w_after: z.w,
                nn,
            });
        }
        let end = self.snapshot128();
        let end_n = self.root.n_total.load(Relaxed);
        assert_eq!(end_n, steps.len() as u32);
        let arms: Vec<_> = self.root.read_edges().iter().map(Arm::from_edge).collect();
        let bounds = if mode == 3 {
            arms.iter()
                .map(|a| {
                    a.exact
                        .map(|v| Bounds::terminal(v as f32))
                        .unwrap_or(Bounds::UNKNOWN)
                })
                .collect()
        } else {
            ctrl.actions(key)
        };
        let witness = Controller::witness(&bounds);
        let lo = bounds.iter().map(|x| x.0).max().unwrap();
        let hi = bounds.iter().map(|x| x.1).max().unwrap();
        let i = if mode == 3 {
            causal115::recommend(&arms, false).unwrap()
        } else {
            witness.unwrap_or_else(|| {
                (0..arms.len())
                    .filter(|&i| bounds[i].1 >= lo)
                    .max_by_key(|&i| (arms[i].n, i))
                    .unwrap()
            })
        };
        let chosen = bounds[i];
        let value = if chosen.exact() {
            chosen.0 as f64
        } else {
            arms[i].q()
        };
        let calls = self.evaluator_call_count() - initial;
        assert_eq!(calls, steps.iter().map(|s| s.nn).sum::<u64>());
        let loop_ns = tick.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        serde_json::json!({"start":start,"end":end,"start_n":0,"end_n":end_n,"best":end[i].mv,
            "recommended_idx":i,"value":value,"additional":steps.len(),"loop_calls":calls,"steps":steps,
            "proof130":{"mode":mode,"stop":stop,"bounds":bounds,"root":[lo,hi],"witness":witness,
            "chosen_regret":Controller::regret(&bounds,i),"nodes":ctrl.nodes.len(),"updates":ctrl.updates,
            "scans":ctrl.scans,"omitted":ctrl.omitted,"loop_ns":loop_ns}})
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn proof130_reverse_dag_and_decision() {
        let [r, a, b, c, d, e] = [1, 2, 3, 4, 5, 6].map(|i| [i, 0, 0]);
        let mut x = Controller::default();
        x.register(r, vec![(a, None), (b, None)]);
        x.register(a, vec![(c, None), (d, Some(Bounds(0, 0)))]);
        x.register(b, vec![(c, None)]);
        assert_eq!(x.bound(r), Bounds(-1, 1));
        x.register(c, vec![(e, Some(Bounds(1, 1)))]);
        assert_eq!(x.bound(c), Bounds(-1, -1));
        assert_eq!(x.bound(a), Bounds(1, 1));
        assert_eq!(x.bound(b), Bounds(1, 1));
        assert_eq!(x.bound(r), Bounds(-1, -1));
        assert_eq!(Controller::witness(&[Bounds(0, 1), Bounds(-1, 0)]), Some(0));
        assert_eq!(Controller::witness(&[Bounds(0, 0), Bounds(-1, 1)]), None);
    }
}
