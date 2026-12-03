//! Origin130: exact WDL knowledge is not an empirical MCTS observation.
use super::proof111::{Frontier119, INF120};
use super::proof132 as meta132;
#[path = "proof130_graph133.rs"]
mod graph133;
use super::{
    causal115,
    node::{ArenaRef, MctsNode},
    reinvest114::Arm,
    MctsEngine,
};
use crate::{game::GameState, games::Gomoku};
use serde::Serialize;
use std::collections::{HashMap, HashSet, VecDeque};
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
#[derive(Clone, Default)]
struct Entry {
    tag133: Option<Option<i8>>,
    bounds: Option<Bounds>,
    children: Option<Vec<Key>>,
    parents: Vec<Key>,
    memo136: std::cell::Cell<(u32, [u32; 2])>,
}
#[derive(Clone, Default)]
pub(crate) struct Controller {
    nodes: HashMap<Key, Entry>,
    index134: Option<super::proof111::ProofIndex134>,
    need_cache134: Option<std::cell::RefCell<HashMap<(Key, i8), u32>>>,
    index_updates134: u64,
    invalidations134: u64,
    epoch136: std::cell::Cell<u32>,
    updates: u64,
    scans: u64,
    pub(crate) omitted: u64,
}
impl Controller {
    fn new134(w: bool, h: bool) -> Self {
        Self {
            index134: w.then(Default::default),
            need_cache134: h.then(Default::default),
            ..Self::default()
        }
    }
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
            // Intersection with independently acquired exact evidence.
            let new = Bounds(lo.max(old.0), hi.min(old.1));
            assert!(new.0 <= new.1);
            if new != old {
                let e = self.nodes.get_mut(&k).unwrap();
                e.bounds = Some(new);
                todo.extend(e.parents.iter().copied());
                self.updates += 1;
                self.sync_index134(k);
                self.invalidate134(k);
            }
        }
    }
    fn register(&mut self, k: Key, children: Vec<(Key, Option<Bounds>)>) {
        assert!(!children.is_empty());
        assert!(self.nodes.entry(k).or_default().children.is_none());
        let mut seeds = vec![k];
        for &(c, t) in &children {
            let ent = self.nodes.entry(c).or_default();
            let local = t.map(|v| v.0);
            let new_tag = ent.tag133.is_none();
            let old_bounds = ent.bounds;
            if let Some(old) = ent.tag133 {
                assert_eq!(old, local);
            } else {
                ent.tag133 = Some(local);
            }
            if let Some(v) = t {
                assert!(v.exact() && ent.children.is_none());
                if let Some(old) = ent.bounds {
                    assert!(old.0 <= v.0 && v.1 <= old.1);
                    if old != v {
                        ent.bounds = Some(v);
                        seeds.extend(ent.parents.iter().copied());
                    }
                } else {
                    ent.bounds = Some(v);
                    seeds.extend(ent.parents.iter().copied());
                }
            }
            assert!(!ent.parents.contains(&k));
            ent.parents.push(k);
            let changed = ent.bounds != old_bounds;
            if new_tag || changed {
                self.sync_index134(c);
            }
            if changed {
                self.invalidate134(c);
            }
        }
        self.nodes.get_mut(&k).unwrap().children =
            Some(children.into_iter().map(|x| x.0).collect());
        self.invalidate134(k);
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

// Exact proof-only rule quotient. The type is scoped to free 7x7 connect-four,
// terminal-first, no repetition/swap. Never used for evaluator or visit data.
type RuleKey131 = [u64; 3];
fn rule_key(k: Key) -> RuleKey131 {
    [k[0], k[1], k[2] >> 42]
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
struct Certificate131 {
    key: Key,
    value: i8,
    ply: u32,
    probe: bool,
}
#[derive(Default)]
pub(crate) struct Memory131 {
    certs: HashMap<RuleKey131, Certificate131>,
    aliases: HashMap<RuleKey131, RuleKey131>,
    symmetric: bool,
}
impl Memory131 {
    pub(crate) fn new132(symmetric: bool) -> Self {
        Self {
            symmetric,
            ..Self::default()
        }
    }
    fn ablate137(&mut self, selection: &str) -> Vec<Certificate131> {
        assert!(
            !self.symmetric && self.aliases.is_empty(),
            "scoped nonsymmetric proof memory"
        );
        let fields: Vec<_> = selection.split(':').collect();
        let target = if fields[0] == "drop" {
            assert_eq!(fields.len(), 4);
            Some([
                fields[1].parse::<u64>().expect("black mask"),
                fields[2].parse::<u64>().expect("white mask"),
                fields[3].parse::<u64>().expect("side"),
            ])
        } else {
            assert!(matches!(selection, "all" | "probe" | "nonprobe"));
            None
        };
        let mut gone = Vec::new();
        self.certs.retain(|k, c| {
            let drop = match selection {
                "all" => true,
                "probe" => c.probe,
                "nonprobe" => !c.probe,
                _ => target == Some(*k),
            };
            if drop {
                gone.push(*c)
            }
            !drop
        });
        gone.sort_unstable_by_key(|c| c.key);
        gone
    }
    fn lookup(&self, k: RuleKey131) -> Option<&Certificate131> {
        if self.symmetric {
            self.aliases.get(&k).and_then(|r| self.certs.get(r))
        } else {
            self.certs.get(&k)
        }
    }
    fn insert132(&mut self, c: Certificate131) -> bool {
        let k = rule_key(c.key);
        if let Some(old) = self.lookup(k) {
            assert_eq!(old.value, c.value);
            return false;
        }
        if self.certs.len() >= 4096 {
            return false;
        }
        if !self.symmetric {
            self.certs.insert(k, c);
            return true;
        }
        let orbit = meta132::orbit(k);
        let canonical = *orbit.iter().min().unwrap();
        assert!(!self.certs.contains_key(&canonical));
        self.certs.insert(canonical, c);
        for a in orbit {
            if let Some(old) = self.aliases.insert(a, canonical) {
                assert_eq!(old, canonical);
            }
        }
        true
    }
}
#[derive(Debug, Serialize)]
struct Import131 {
    at: usize,
    key: Key,
    source: Certificate131,
}
impl Controller {
    fn tighten131(&mut self, k: Key, v: i8) -> bool {
        self.refine132(k, Bounds(v, v))
    }
    fn refine132(&mut self, k: Key, v: Bounds) -> bool {
        let old = self.bound(k);
        let new = Bounds(old.0.max(v.0), old.1.min(v.1));
        assert!(new.0 <= new.1);
        if new == old {
            return false;
        }
        let e = self.nodes.get_mut(&k).expect("materialized child");
        e.bounds = Some(new);
        let seeds = e.parents.clone();
        self.updates += 1;
        self.sync_index134(k);
        self.invalidate134(k);
        self.propagate(seeds);
        true
    }
    fn observe131(
        &mut self,
        k: Key,
        node: ArenaRef<MctsNode<usize>>,
        memory: Option<&Memory131>,
        at: usize,
        imports: &mut Vec<Import131>,
    ) {
        self.observe(k, node);
        if let Some(mem) = memory {
            // No root scalar import; every exact returned action has a local witness.
            let keys = self.nodes[&k].children.as_ref().unwrap().clone();
            for child in keys {
                if let Some(&source) = mem.lookup(rule_key(child)) {
                    if self.tighten131(child, source.value) {
                        imports.push(Import131 {
                            at,
                            key: child,
                            source,
                        });
                    }
                }
            }
        }
    }
    fn export131(
        &self,
        memory: &mut Memory131,
        probes: &HashSet<Key>,
        ply: u32,
    ) -> Vec<Certificate131> {
        let mut keys: Vec<_> = self.nodes.keys().copied().collect();
        keys.sort_unstable();
        let mut out = Vec::new();
        for k in keys {
            let v = self.bound(k);
            if !v.exact() || (self.nodes[&k].children.is_none() && !probes.contains(&k)) {
                continue;
            }
            let c = Certificate131 {
                key: k,
                value: v.0,
                ply,
                probe: probes.contains(&k),
            };
            if memory.insert132(c) {
                out.push(c);
            }
        }
        out
    }
    fn robust(a: &[Bounds]) -> i8 {
        (0..a.len()).map(|i| Self::regret(a, i)).min().unwrap()
    }
}
fn endpoint_probability(a: Bounds, arm: Arm, v: i8) -> f64 {
    let q = (arm.w / (arm.n as f64 + 2.)).clamp(-1., 1.);
    let mass = |x: i8| 1. + f64::from(x) * q;
    mass(v) / (a.0..=a.1).map(mass).sum::<f64>()
}
fn score131(mode: u8, bs: &[Bounds], i: usize, arm: Arm, goal: i8, need: u32) -> f64 {
    let v = -goal;
    if need == 0 || need >= INF120 || bs[i].exact() || v < bs[i].0 || v > bs[i].1 {
        return 0.;
    }
    if mode == 7 {
        return if goal == -1 { 1. } else { 0. };
    }
    let p = endpoint_probability(bs[i], arm, v);
    let gain = if mode == 8 {
        let mut after = bs.to_vec();
        after[i] = Bounds(v, v);
        p * f64::from(Controller::robust(bs) - Controller::robust(&after))
    } else {
        if p == 0. || p == 1. {
            0.
        } else {
            -p * p.ln() - (1. - p) * (1. - p).ln()
        }
    };
    gain / (1. + f64::from(need))
}
fn purchase131(
    ctrl: &mut Controller,
    key: Key,
    arms: &[Arm],
    moves: &[usize],
    mode: u8,
    at: usize,
    frontiers: &mut HashMap<usize, Frontier119>,
    proof_keys: &mut HashSet<Key>,
) -> Option<serde_json::Value> {
    let bs = ctrl.actions(key);
    let lo = bs.iter().map(|b| b.0).max().unwrap();
    let mut eligible: Vec<_> = (0..arms.len())
        .filter(|&i| !bs[i].exact() && bs[i].1 >= lo)
        .collect();
    eligible.sort_unstable_by_key(|&i| std::cmp::Reverse((arms[i].n, i)));
    eligible.truncate(3);
    let mut candidates = Vec::new();
    let mut best: Option<(f64, usize, i8)> = None;
    for i in eligible {
        let w = frontiers.get(&i).map(|t| t.pair120()).unwrap_or([1, 1]);
        for goal in [-1i8, 1] {
            let need = w[usize::from(goal == -1)];
            let sc = score131(mode, &bs, i, arms[i], goal, need);
            candidates.push(serde_json::json!({"index":i,"goal":goal,"need":need,"score":sc}));
            if sc > 0.
                && best.is_none_or(|(v, j, g)| {
                    sc.total_cmp(&v)
                        .then((arms[i].n, i, goal).cmp(&(arms[j].n, j, g)))
                        .is_gt()
                })
            {
                best = Some((sc, i, goal));
            }
        }
    }
    let Some((score, i, goal)) = best else {
        return Some(
            serde_json::json!({"at":at,"candidates":candidates,"paid":0,"skipped":true,"before_bounds":bs}),
        );
    };
    let k = super::contract129::next(key, moves[i]);
    let a = rule_key(k);
    let (x, y) = if a[2] == 0 {
        (a[0], a[1])
    } else {
        (a[1], a[0])
    };
    let t = frontiers
        .entry(i)
        .or_insert_with(|| Frontier119::new(x, y, 3));
    let before = t.work.queries;
    let wb = t.pair120();
    let r0 = Controller::robust(&bs);
    let paid = t.run124(goal, 16);
    assert!(paid <= 16);
    let b = t.bounds();
    if b[0] == b[1] {
        ctrl.tighten131(k, b[0]);
        proof_keys.insert(k);
    }
    let after = ctrl.actions(key);
    let r1 = Controller::robust(&after);
    assert!(r1 <= r0);
    Some(
        serde_json::json!({"at":at,"index":i,"move":moves[i],"key":k,"goal":goal,"score":score,
         "budget":16,"paid":paid,"queries_before":before,"work_before":wb,"work_after":t.pair120(),
         "trace":t.trace120(),"child_interval":b,"before_bounds":bs,"after_bounds":after,"regret_before":r0,
         "regret_after":r1,"candidates":candidates,"work":t.work}),
    )
}
// Probe a fresh independent child frontier. Both goal signs are allowed as
// computation policies; the actual returned interval, not the requested sign,
// is evidence. This routine never writes MCTS statistics or requests NN rows.
fn probe132(key: Key, mv: usize, a: usize) -> (meta132::Obs, serde_json::Value) {
    let k = super::contract129::next(key, mv);
    let r = rule_key(k);
    let (x, y) = if r[2] == 0 {
        (r[0], r[1])
    } else {
        (r[1], r[0])
    };
    let goal = if a % 2 == 0 { -1 } else { 1 };
    let mut t = Frontier119::new(x, y, 3);
    let paid = t.run124(goal, 16);
    let [l, u] = t.bounds();
    assert!(paid <= 16);
    let o = meta132::Obs(l, u, paid as u8);
    (
        o,
        serde_json::json!({"action":a,"goal":goal,"key":k,"obs":o,"work_after":t.pair120(),"trace":t.trace120(),"work":t.work}),
    )
}
fn purchase132(
    ctrl: &mut Controller,
    key: Key,
    arms: &[Arm],
    moves: &[usize],
    mode: u8,
    proof_keys: &mut HashSet<Key>,
) -> serde_json::Value {
    let bs = ctrl.actions(key);
    let mut pool: Vec<_> = (0..bs.len())
        .filter(|&i| meta132::eligible(&bs, i))
        .collect();
    pool.sort_unstable_by_key(|&i| std::cmp::Reverse((arms[i].n, i)));
    let viable = pool.len();
    if pool.len() < 2 {
        return serde_json::json!({"at":4,"skipped":"less_than_two","paid":0,"shadow_paid":0});
    }
    let pool = [pool[0], pool[1]];
    let f = meta132::feature(&bs, pool, (key[0] | key[1]).count_ones(), viable);
    let a0 = arms[pool[0]];
    let a1 = arms[pool[1]];
    let mut jobs = Vec::new();
    let mut paid = 0u32;
    let mut shadow_paid = 0u32;
    let mut second_support = 0;
    let mut scores = [0.; 4];
    let mut support = 0;
    if mode == 10 {
        for a in 0..4 {
            let (o, j) = probe132(key, moves[pool[a / 2]], a);
            shadow_paid += u32::from(o.2);
            jobs.push(j);
        }
    } else {
        let first = if mode == 14 {
            Some(0)
        } else {
            let (a, v, n) = meta132::first(meta132::PANEL, f, &bs, pool, mode == 13);
            scores = v;
            support = n;
            a
        };
        if let Some(a) = first {
            let (o, j) = probe132(key, moves[pool[a / 2]], a);
            paid += u32::from(o.2);
            jobs.push(j);
            let k = super::contract129::next(key, moves[pool[a / 2]]);
            ctrl.refine132(k, Bounds(o.0, o.1));
            if ctrl.bound(k).exact() {
                proof_keys.insert(k);
            }
            let after = ctrl.actions(key);
            let second = if mode == 14 && meta132::eligible(&after, pool[1 - a / 2]) {
                Some((1 - a / 2) * 2)
            } else if mode == 13 {
                let (a2, n) = meta132::second(meta132::PANEL, f, &after, pool, a, o);
                second_support = n;
                a2
            } else {
                None
            };
            if let Some(a2) = second {
                assert_ne!(a2 / 2, a / 2);
                let (o2, j2) = probe132(key, moves[pool[a2 / 2]], a2);
                paid += u32::from(o2.2);
                jobs.push(j2);
                let k2 = super::contract129::next(key, moves[pool[a2 / 2]]);
                ctrl.refine132(k2, Bounds(o2.0, o2.1));
                if ctrl.bound(k2).exact() {
                    proof_keys.insert(k2);
                }
            }
        }
    }
    let after = ctrl.actions(key);
    assert!(paid <= 32 && shadow_paid <= 64 && meta132::regret(&after) <= meta132::regret(&bs));
    serde_json::json!({"at":4,"feature":f,"pool":pool,"viable":viable,"pool_n":[a0.n,a1.n],"pool_w":[a0.w,a1.w],
        "before":bs,"after":after,"jobs":jobs,"paid":paid,"shadow_paid":shadow_paid,"scores":scores,"support":support,
        "second_support":second_support,"regret_before":meta132::regret(&bs),"regret_after":meta132::regret(&after)})
}
impl MctsEngine<Gomoku> {
    pub(crate) fn run130(
        &self,
        b: u32,
        mode: u8,
        mut memory: Option<&mut Memory131>,
    ) -> serde_json::Value {
        assert!((3..=20).contains(&mode));
        assert_eq!(memory.is_some(), mode >= 6);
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
        let variant = if mode == 18 {
            std::env::var("QUARTZ_ORIGIN134").unwrap_or_default()
        } else {
            String::new()
        };
        assert!(matches!(variant.as_str(), "" | "W" | "H" | "WH"));
        let variant135 = if mode == 18 {
            std::env::var("QUARTZ_ORIGIN135").unwrap_or_default()
        } else {
            String::new()
        };
        assert!(matches!(
            variant135.as_str(),
            "" | "B" | "A" | "D" | "AD" | "V" | "AV" | "E" | "N"
        ));
        let variant136 = if mode == 18 {
            std::env::var("QUARTZ_ORIGIN136").unwrap_or_default()
        } else {
            String::new()
        };
        assert!(variant136.is_empty() || graph133::is136(&variant136));
        assert!(
            variant136.is_empty() || (variant.is_empty() && variant135.is_empty()),
            "separate research epochs"
        );
        let variant135 = if variant136.is_empty() {
            variant135
        } else {
            variant136
        };
        assert!(
            variant.is_empty() || variant135.is_empty(),
            "mutations cannot be composed across epochs"
        );
        // Diagnostic direct memory effect: preserve source acquisition, suppress
        // every subsequent purchase at the predeclared later ply.
        let variant135 = if mode == 18
            && std::env::var("QUARTZ_NO_BUY138_FROM_PLY")
                .ok()
                .and_then(|s| s.parse::<u32>().ok())
                .is_some_and(|p| (key[0] | key[1]).count_ones() >= p)
        {
            "N".to_owned()
        } else {
            variant135
        };
        let cpu135 = if variant135.is_empty() {
            None
        } else {
            graph133::thread_ns135()
        };
        let mut ctrl = Controller::new134(variant.contains('W'), variant.contains('H'));
        // Research-only, deletion of authenticated facts, never injection.
        let memory137 = if mode == 18 {
            let spec = std::env::var("QUARTZ_MEMORY137").unwrap_or_default();
            if spec.is_empty() {
                None
            } else {
                let (ply, selection) = spec.split_once(':').expect("ply:selection");
                let ply = ply.parse::<u32>().expect("ply");
                if (key[0] | key[1]).count_ones() == ply {
                    let m = memory.as_deref_mut().unwrap();
                    let before = m.certs.len();
                    let removed = m.ablate137(selection);
                    Some(
                        serde_json::json!({"ply":ply,"selection":selection,"before":before,"after":m.certs.len(),"removed":removed}),
                    )
                } else {
                    None
                }
            }
        } else {
            None
        };
        let prune133 = if mode >= 15 {
            Some(memory.as_deref_mut().unwrap().prune133(key))
        } else {
            None
        };
        let memory_before = memory.as_ref().map_or(0, |m| m.certs.len());
        let mut imports = Vec::new();
        let mut proof_keys = HashSet::new();
        let mut frontiers = HashMap::new();
        let mut probes = Vec::new();
        let mut slots = 0;
        let mut acquisition132 = None;
        let mut acquisitions133 = Vec::new();
        if mode != 3 {
            ctrl.observe131(key, self.root, memory.as_deref(), 0, &mut imports);
        }
        let moves_root: Vec<_> = start.iter().map(|a| a.mv).collect();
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
            if mode >= 5 && Controller::witness(&ctrl.actions(key)).is_some() {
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
            if mode >= 17 && slots < 2 && steps.len() == [4, 12][slots] {
                slots += 1;
                let x = if mode == 20 {
                    graph133::shadow133(&ctrl, key, &arms, steps.len())
                } else {
                    graph133::purchase133(
                        &mut ctrl,
                        key,
                        &arms,
                        mode,
                        steps.len(),
                        &mut proof_keys,
                        &variant135,
                    )
                };
                acquisitions133.push(x);
                continue;
            }
            if (mode == 10 || (12..=14).contains(&mode)) && slots == 0 && steps.len() == 4 {
                slots = 1;
                acquisition132 = Some(purchase132(
                    &mut ctrl,
                    key,
                    &arms,
                    &moves_root,
                    mode,
                    &mut proof_keys,
                ));
                continue;
            }
            if (7..=9).contains(&mode) && slots < 2 && steps.len() == [4, 12][slots] {
                slots += 1;
                if let Some(p) = purchase131(
                    &mut ctrl,
                    key,
                    &arms,
                    &moves_root,
                    mode,
                    steps.len(),
                    &mut frontiers,
                    &mut proof_keys,
                ) {
                    probes.push(p);
                }
                continue;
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
                    ctrl.observe131(
                        leaf_key,
                        leaf,
                        memory.as_deref(),
                        steps.len() + 1,
                        &mut imports,
                    );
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
        let exports = if let Some(m) = memory.as_deref_mut() {
            ctrl.export131(m, &proof_keys, (key[0] | key[1]).count_ones())
        } else {
            Vec::new()
        };
        let proof_queries: u64 = probes.iter().map(|p| p["paid"].as_u64().unwrap()).sum();
        assert!(proof_queries <= 32);
        let loop_ns = tick.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        let mut result = serde_json::json!({"start":start,"end":end,"start_n":0,"end_n":end_n,"best":end[i].mv,
            "recommended_idx":i,"value":value,"additional":steps.len(),"loop_calls":calls,"steps":steps,
            "proof130":{"mode":mode,"stop":stop,"bounds":bounds,"root":[lo,hi],"witness":witness,
            "chosen_regret":Controller::regret(&bounds,i),"nodes":ctrl.nodes.len(),"updates":ctrl.updates,
            "scans":ctrl.scans,"omitted":ctrl.omitted,"loop_ns":loop_ns}});
        if let Some(r) = memory137 {
            result["memory137"] = r;
        }
        if !variant135.is_empty() {
            result["optimization135"] = serde_json::json!({"variant":variant135,"loop_thread_cpu_ns":graph133::cpu_delta135(cpu135)});
            if graph133::is136(&variant135) {
                result["optimization136"] = serde_json::json!({"variant":variant135,"epoch":ctrl.epoch136.get(),"entry_bytes":std::mem::size_of::<Entry>()});
            }
        }
        if !variant.is_empty() {
            result["optimization134"] = serde_json::json!({"variant":variant,"index_entries":ctrl.index134.as_ref().map(|m|m.len()),"index_updates":ctrl.index_updates134,"invalidations":ctrl.invalidations134,"cached_obligations":ctrl.need_cache134.as_ref().map(|m|m.borrow().len())});
        }
        if mode >= 6 {
            result["proof131"] = serde_json::json!({"imports":imports,"exports":exports,"memory_before":memory_before,
            "memory_after":memory.as_ref().unwrap().certs.len(),"probes":probes,"proof_queries":proof_queries});
        }
        if (10..=14).contains(&mode) {
            result["proof132"] = serde_json::json!({"acquisition":acquisition132,"symmetry":true,
                "aliases":memory.as_ref().unwrap().aliases.len()});
        }
        if mode >= 15 {
            let paid = acquisitions133
                .iter()
                .map(|x| x["paid"].as_u64().unwrap())
                .sum::<u64>();
            let logical = acquisitions133
                .iter()
                .map(|x| x["logical"].as_u64().unwrap())
                .sum::<u64>();
            assert!(paid <= logical && logical <= 16);
            result["proof133"] = serde_json::json!({"prune":prune133,"aliases":memory.as_ref().unwrap().aliases.len(),
              "acquisitions":acquisitions133,"paid":paid,"logical":logical});
        }
        result
    }
}
#[cfg(test)]
mod proof137_memory_tests {
    use super::*;
    #[test]
    fn proof137_authentic_deletion_only() {
        let mut m = Memory131::new132(false);
        let a = Certificate131 {
            key: [1, 2, 17],
            value: 1,
            ply: 2,
            probe: true,
        };
        let b = Certificate131 {
            key: [1, 6, 1u64 << 42],
            value: -1,
            ply: 2,
            probe: false,
        };
        assert!(m.insert132(a));
        assert!(m.insert132(b));
        assert_eq!(m.ablate137("drop:1:6:1"), vec![b]);
        assert!(m.lookup(rule_key(a.key)).is_some());
        assert!(m.lookup(rule_key(b.key)).is_none());
        assert_eq!(m.ablate137("probe"), vec![a]);
        assert!(m.certs.is_empty());
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn proof132_native_rule_orbit_memory() {
        // Reachable free connect-four state: black 0,1,2, white 7,14,20.
        let k = [7u64, (1 << 7) | (1 << 14) | (1 << 20), 0];
        let mut f = Frontier119::new(k[0], k[1], 3);
        f.run124(1, 16);
        assert_eq!(f.bounds(), [1, 1]);
        let mut mem = Memory131::new132(true);
        let c = Certificate131 {
            key: k,
            value: 1,
            ply: 4,
            probe: true,
        };
        assert!(mem.insert132(c));
        let mut n = 0;
        for r in meta132::orbit(k) {
            assert_eq!(mem.lookup(r), Some(&c));
            let mut g = Frontier119::new(r[0], r[1], 3);
            g.run124(1, 16);
            assert_eq!(g.bounds(), [1, 1]);
            if r != k {
                n += 1;
            }
            assert!(!mem.insert132(Certificate131 {
                key: r,
                value: 1,
                ply: 4,
                probe: true
            }));
        }
        assert!(n > 0);
        assert_eq!(mem.certs.len(), 1);
        assert!(mem.lookup([k[0], k[1], 1]).is_none());
    }
    #[test]
    fn proof131_typed_memory_and_external_meet() {
        let root = [1, 2, 0];
        let a = [5, 2, 1 << 42];
        let ah = [5, 2, (1 << 42) | 3];
        let b = [9, 2, 1 << 42];
        let c = [5, 18, 0];
        assert_eq!(rule_key(a), rule_key(ah));
        assert_ne!(rule_key(a), rule_key(b));
        let mut ctrl = Controller::default();
        ctrl.register(root, vec![(a, None), (b, None)]);
        ctrl.register(a, vec![(c, None)]);
        assert!(ctrl.tighten131(a, -1));
        assert_eq!(ctrl.bound(root), Bounds(1, 1));
        assert!(ctrl.tighten131(c, 1));
        assert_eq!(ctrl.bound(a), Bounds(-1, -1));
        let mut mem = Memory131::default();
        let mut keys = HashSet::new();
        keys.insert(a);
        let ex = ctrl.export131(&mut mem, &keys, 2);
        assert!(ex.iter().any(|x| x.key == a && x.value == -1 && x.probe));
        let mut other = Controller::default();
        other.register(root, vec![(ah, None), (b, None)]);
        let cert = mem.certs[&rule_key(ah)];
        assert!(other.tighten131(ah, cert.value));
        assert_eq!(other.bound(root), Bounds(1, 1));
        assert!(!other.tighten131(ah, cert.value));
    }
    #[test]
    fn proof131_relevance_and_entropy_disagree() {
        let bs = [Bounds(-1, 1), Bounds(-1, 1), Bounds(-1, 1)];
        let arm = Arm {
            n: 0,
            w: 0.,
            exact: None,
            prior: 1.,
        };
        assert_eq!(score131(8, &bs, 0, arm, 1, 1), 0.);
        assert!(score131(9, &bs, 0, arm, 1, 1) > 0.);
        assert!(score131(8, &bs, 0, arm, -1, 1) > 0.);
        assert_eq!(score131(8, &bs, 0, arm, -1, INF120), 0.);
    }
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
