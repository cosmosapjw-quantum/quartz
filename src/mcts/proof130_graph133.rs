//! Separate proof computation over the already materialized strict DAG.
//! Counts of structural obligations are scheduling surrogates, not unique costs.
use super::*;
use crate::mcts::proof111::Memo121;
use crate::mcts::proof133::contains;
use serde_json::{json, Value};
use std::{cell::RefCell, rc::Rc, time::Instant};

impl Memory131 {
    pub(super) fn prune133(&mut self, root: Key) -> Value {
        let before = self.certs.len();
        let aliases_before = self.aliases.len();
        let keep: HashSet<_> = if self.symmetric {
            self.aliases
                .iter()
                .filter(|(k, _)| contains(root, **k))
                .map(|(_, v)| *v)
                .collect()
        } else {
            self.certs
                .keys()
                .filter(|k| contains(root, **k))
                .copied()
                .collect()
        };
        let mut removed = Vec::new();
        self.certs.retain(|k, v| {
            let ok = keep.contains(k);
            if !ok {
                removed.push(*v);
            }
            ok
        });
        if self.symmetric {
            self.aliases.retain(|_, v| keep.contains(v));
        }
        removed.sort_unstable_by_key(|v| v.key);
        json!({"before":before,"after":self.certs.len(),"aliases_before":aliases_before,
               "aliases_after":self.aliases.len(),"removed":removed})
    }
}
fn rank(k: Key) -> u32 {
    (k[0] | k[1]).count_ones()
}
fn ordered(k: Key) -> (u64, u64) {
    if rule_key(k)[2] == 0 {
        (k[0], k[1])
    } else {
        (k[1], k[0])
    }
}
fn width(bs: &[Bounds]) -> i32 {
    bs.iter().map(|b| i32::from(b.1 - b.0)).sum()
}
impl Controller {
    // Immutable rule-state facts, not neural history or empirical returns.
    pub(super) fn sync_index134(&mut self, k: Key) {
        if self.index134.is_none() {
            return;
        }
        let e = &self.nodes[&k];
        let b = self.bound(k);
        let item = if b.exact() {
            (Some(b.0), if e.tag133 == Some(Some(b.0)) { 2 } else { 3 })
        } else if e.tag133 == Some(None) {
            (None, 1)
        } else {
            return;
        };
        let index = Rc::make_mut(self.index134.as_mut().unwrap());
        let slot = index.entry(ordered(k));
        use std::collections::hash_map::Entry as Slot;
        match slot {
            Slot::Vacant(e) => {
                e.insert(item);
                self.index_updates134 += 1;
            }
            Slot::Occupied(mut e) => {
                let old = *e.get();
                let new = match (old.0, item.0) {
                    (Some(a), Some(b)) => {
                        assert_eq!(a, b);
                        (Some(a), old.1.min(item.1))
                    }
                    (None, Some(_)) => item,
                    _ => old,
                };
                if new != old {
                    e.insert(new);
                    self.index_updates134 += 1;
                }
            }
        }
    }
    // A cached nonterminal recurrence evaluates every child. An uncached
    // vertex therefore separates the changed node from dependent cached ancestors.
    // The caller also invalidates every independently changed interval.
    pub(super) fn invalidate134(&mut self, k: Key) {
        let Some(cache) = &self.need_cache134 else {
            return;
        };
        let mut cache = cache.borrow_mut();
        if cache.is_empty() {
            return;
        }
        let mut todo = vec![k];
        while let Some(x) = todo.pop() {
            let a = cache.remove(&(x, -1)).is_some();
            let b = cache.remove(&(x, 1)).is_some();
            if a || b {
                self.invalidations134 += u64::from(a) + u64::from(b);
                todo.extend(self.nodes[&x].parents.iter().copied());
            }
        }
    }
    fn need133(&self, k: Key, g: i8, m: &mut HashMap<(Key, i8), u32>) -> u32 {
        if let Some(&n) = m.get(&(k, g)) {
            return n;
        }
        let b = self.bound(k);
        let n = if g < b.0 || g > b.1 {
            INF120
        } else if b.exact() {
            0
        } else if let Some(cs) = &self.nodes[&k].children {
            if g == 1 {
                cs.iter().map(|&c| self.need133(c, -g, m)).min().unwrap()
            } else {
                cs.iter().fold(0u32, |s, &c| {
                    s.saturating_add(self.need133(c, -g, m)).min(INF120)
                })
            }
        } else {
            1
        };
        m.insert((k, g), n);
        n
    }
    fn path133(&self, k: Key, g: i8, m: &mut HashMap<(Key, i8), u32>) -> Vec<Key> {
        let (mut k, mut g) = (k, g);
        let mut p = vec![k];
        loop {
            if let Some(cs) = &self.nodes[&k].children {
                let candidates = cs.iter().filter_map(|&c| {
                    let n = self.need133(c, -g, m);
                    (n > 0 && n < INF120).then_some((n, c))
                });
                let order_key = |&(n, c): &(u32, Key)| (if g == 1 { n } else { INF120 - n }, c);
                let c = if self.need_cache134.is_some() {
                    candidates
                        .min_by_key(order_key)
                        .expect("nonempty obligation")
                        .1
                } else {
                    let mut candidates = candidates.collect::<Vec<_>>();
                    assert!(!candidates.is_empty());
                    candidates.sort_unstable_by_key(order_key);
                    candidates[0].1
                };
                assert!(rank(c) > rank(k));
                p.push(c);
                k = c;
                g = -g;
            } else {
                break;
            }
        }
        p
    }
    // Monotone reverse cone, with conflict only a hypothetical infeasibility.
    // All original hard intervals remain constraints; no speculative writes.
    fn hypothetical133(&self, root: Key, leaf: Key, v: i8) -> Option<Vec<Bounds>> {
        let b = self.bound(leaf);
        if v < b.0 || v > b.1 {
            return None;
        }
        let mut affected = HashSet::from([leaf]);
        let mut todo = vec![leaf];
        while let Some(k) = todo.pop() {
            for &p in &self.nodes[&k].parents {
                if affected.insert(p) {
                    todo.push(p);
                }
            }
        }
        let mut order: Vec<_> = affected.into_iter().collect();
        order.sort_unstable_by_key(|&k| (std::cmp::Reverse(rank(k)), k));
        let mut over = HashMap::from([(leaf, Bounds(v, v))]);
        for k in order {
            if k == leaf {
                continue;
            }
            let mut lo = -1;
            let mut hi = -1;
            for &c in self.nodes[&k].children.as_ref().unwrap() {
                let a = over
                    .get(&c)
                    .copied()
                    .unwrap_or_else(|| self.bound(c))
                    .negate();
                lo = lo.max(a.0);
                hi = hi.max(a.1);
            }
            let old = self.bound(k);
            let x = Bounds(old.0.max(lo), old.1.min(hi));
            if x.0 > x.1 {
                return None;
            }
            over.insert(k, x);
        }
        Some(
            self.nodes[&root]
                .children
                .as_ref()
                .unwrap()
                .iter()
                .map(|&c| {
                    over.get(&c)
                        .copied()
                        .unwrap_or_else(|| self.bound(c))
                        .negate()
                })
                .collect(),
        )
    }
    fn seed_band135(&self, target: Key, _depth: u32) -> HashMap<(u64, u64), (Option<i8>, u8)> {
        self.seed133(target)
    }
    fn seed133(&self, target: Key) -> HashMap<(u64, u64), (Option<i8>, u8)> {
        let mut out = HashMap::new();
        for (&k, e) in &self.nodes {
            if !contains(target, k) {
                continue;
            }
            let b = self.bound(k);
            let item = if b.exact() {
                (Some(b.0), if e.tag133 == Some(Some(b.0)) { 2 } else { 3 })
            } else if e.tag133 == Some(None) {
                (None, 1)
            } else {
                continue;
            };
            out.entry(ordered(k))
                .and_modify(|old: &mut (Option<i8>, u8)| {
                    if let (Some(x), Some(y)) = (old.0, item.0) {
                        assert_eq!(x, y);
                        old.1 = old.1.min(item.1);
                    } else if item.0.is_some() {
                        *old = item;
                    }
                })
                .or_insert(item);
        }
        out
    }
}
// Origin135 priced metacontrol (red stub).
fn gate135(_variant: &str, _at: usize, _need: u32) -> bool { true }

#[derive(Clone)]
struct Plan {
    i: usize,
    goal: i8,
    need: u32,
    gain: i8,
    path: Vec<Key>,
}
fn plan133(ctrl: &Controller, key: Key, arms: &[Arm]) -> Option<Plan> {
    let bs = ctrl.actions(key);
    let base = meta132::regret(&bs);
    let mut pool: Vec<_> = (0..arms.len())
        .filter(|&i| meta132::eligible(&bs, i))
        .collect();
    pool.sort_unstable_by_key(|&i| std::cmp::Reverse((arms[i].n, i)));
    pool.truncate(2);
    let cs = ctrl.nodes[&key].children.as_ref().unwrap();
    let mut local = HashMap::new();
    let mut cached = ctrl.need_cache134.as_ref().map(|c| c.borrow_mut());
    let memo = match cached.as_mut() {
        Some(c) => &mut **c,
        None => &mut local,
    };
    let mut best: Option<Plan> = None;
    for i in pool {
        for goal in [-1i8, 1] {
            let need = ctrl.need133(cs[i], goal, memo);
            if need == 0 || need >= INF120 {
                continue;
            }
            let mut after = bs.clone();
            after[i] = Bounds(-goal, -goal);
            let gain = base - meta132::regret(&after);
            if gain <= 0 {
                continue;
            }
            if best.as_ref().is_none_or(|p| {
                i64::from(gain) * i64::from(1 + p.need) > i64::from(p.gain) * i64::from(1 + need)
            }) {
                let path = ctrl.path133(cs[i], goal, memo);
                best = Some(Plan {
                    i,
                    goal,
                    need,
                    gain,
                    path,
                });
            }
        }
    }
    best
}
pub(super) fn purchase133(
    ctrl: &mut Controller,
    key: Key,
    arms: &[Arm],
    mode: u8,
    at: usize,
    proof_keys: &mut HashSet<Key>,
) -> Value {
    let start = Instant::now();
    let bs = ctrl.actions(key);
    let Some(p) = plan133(ctrl, key, arms) else {
        return json!({"at":at,"mode":mode,"skipped":true,"paid":0,"logical":0,"before":bs,"after":bs,"planner_ns":start.elapsed().as_nanos() as u64});
    };
    let mut target = p.path[0];
    let mut goal = p.goal;
    let leaf = *p.path.last().unwrap();
    let mut effects = Vec::new();
    let mut pivot = false;
    if mode == 19 && leaf != target {
        let b = ctrl.bound(leaf);
        for v in b.0..=b.1 {
            if let Some(after) = ctrl.hypothetical133(key, leaf, v) {
                let dw = width(&bs) - width(&after);
                let dr = meta132::regret(&bs) - meta132::regret(&after);
                assert!(dw >= 0 && dr >= 0);
                pivot |= dw > 0;
                effects.push(json!([v, dw, dr]));
            } else {
                effects.push(json!([v, null, null]));
            }
        }
        if pivot {
            target = leaf;
            if (p.path.len() - 1) % 2 == 1 {
                goal = -goal;
            }
        }
    }
    let planner_ns = start.elapsed().as_nanos() as u64;
    let probe_start = Instant::now();
    let lazy = ctrl.index134.is_some() && mode != 17;
    let seeds = if mode == 17 || lazy {
        HashMap::new()
    } else {
        ctrl.seed133(target)
    };
    let (a, b) = ordered(target);
    let mut t = if mode == 17 {
        Frontier119::new(a, b, 3)
    } else if lazy {
        Frontier119::with_index134(a, b, 3, ctrl.index134.as_ref().unwrap().clone())
    } else {
        let cache: Memo121 = Rc::new(RefCell::new(
            seeds.iter().map(|(&k, &(v, _))| (k, v)).collect(),
        ));
        Frontier119::with_cache121(a, b, 3, cache)
    };
    let logical = t.run124(goal, 8);
    let [l, u] = t.bounds();
    let trace = t.trace120();
    let mut kinds = Vec::new();
    let mut seen = HashSet::new();
    for q in &trace {
        let k = (q[0], q[1]);
        let known = if lazy {
            ctrl.index134.as_ref().unwrap().get(&k)
        } else {
            seeds.get(&k)
        };
        let kind = if let Some(x) = known {
            x.1
        } else if mode != 17 && seen.contains(&k) {
            4
        } else {
            0
        };
        kinds.push(kind);
        seen.insert(k);
    }
    let hits = kinds.iter().filter(|&&k| k != 0).count() as u32;
    assert_eq!(hits, t.work.cache_hits121);
    let paid = logical - hits;
    if mode != 17 {
        assert_eq!(paid, t.work.cache_misses121);
    }
    let work = t.work;
    drop(t); // release immutable index snapshot before refining the graph
    let index_entries = ctrl.index134.as_ref().map(|m| m.len());
    let probe_ns = probe_start.elapsed().as_nanos() as u64;
    ctrl.refine132(target, Bounds(l, u));
    if ctrl.bound(target).exact() {
        proof_keys.insert(target);
    }
    let after = ctrl.actions(key);
    let r0 = meta132::regret(&bs);
    let r1 = meta132::regret(&after);
    assert!(r1 <= r0 && logical <= 8);
    let mut receipt = json!({"at":at,"mode":mode,"skipped":false,"root_index":p.i,"root_goal":p.goal,"need":p.need,"headroom":p.gain,
           "path":p.path,"leaf_effects":effects,"pivot":pivot,"target":target,"goal":goal,
           "before":bs,"after":after,"result":[l,u],"logical":logical,"paid":paid,
           "seed_count":if lazy { None } else { Some(seeds.len()) },"kinds":kinds,"trace":trace,"work":work,
           "regret_gain":r0-r1,"width_gain":width(&bs)-width(&after),"planner_ns":planner_ns,"probe_ns":probe_ns});
    if lazy {
        receipt["index_entries134"] = json!(index_entries);
    }
    receipt
}
pub(super) fn shadow133(ctrl: &Controller, key: Key, arms: &[Arm], at: usize) -> Value {
    let mut rows = Vec::new();
    for mode in 17..=19 {
        let mut c = ctrl.clone();
        let mut proofs = HashSet::new();
        rows.push(purchase133(&mut c, key, arms, mode, at, &mut proofs));
    }
    let paid = rows
        .iter()
        .map(|r| r["paid"].as_u64().unwrap())
        .sum::<u64>();
    let logical = rows
        .iter()
        .map(|r| r["logical"].as_u64().unwrap())
        .sum::<u64>();
    assert!(logical <= 24);
    json!({"at":at,"mode":20,"shadow":rows,"shadow_paid":paid,"shadow_logical":logical,"paid":0,"logical":0})
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn proof135_priced_gate_before_query() {
        assert!(!gate135("V", 4, 1));
        assert!(!gate135("V", 12, 2));
        assert!(gate135("V", 12, 1));
        assert!(!gate135("N", 12, 1));
        assert!(gate135("B", 4, 2));
    }
    #[test]
    fn proof135_banded_seed_discards_unqueryable_rank() {
        let root = [0, 0, 0];
        let one = [1, 0, 1u64 << 42];
        let two = [1, 2, 0];
        let three = [5, 2, 1u64 << 42];
        let four = [5, 10, 0];
        let mut c = Controller::default();
        c.register(root, vec![(one, None)]);
        c.register(one, vec![(two, None)]);
        c.register(two, vec![(three, None)]);
        c.register(three, vec![(four, None)]);
        assert_eq!(c.seed133(root).len(), 4);
        let band = c.seed_band135(root, 3);
        assert_eq!(band.len(), 3);
        assert!(!band.contains_key(&ordered(four)));
    }
    #[test]
    fn proof134_index_materialization_and_refinement() {
        let mut c = Controller::new134(true, true);
        let root = [0, 0, 0];
        let child = [1, 0, 1u64 << 42];
        c.register(root, vec![(child, None)]);
        assert_eq!(
            c.index134.as_ref().unwrap().get(&ordered(child)),
            Some(&(None, 1))
        );
        c.refine132(child, Bounds(-1, -1));
        assert_eq!(
            c.index134.as_ref().unwrap().get(&ordered(child)),
            Some(&(Some(-1), 3))
        );
    }
    #[test]
    fn proof134_topology_and_shared_ancestor_invalidate() {
        let [r, a, b, c, d] = [0, 1, 2, 3, 4].map(|i| [(1u64 << i) - 1, 0, 0]);
        let mut x = Controller::new134(false, true);
        x.register(r, vec![(a, None), (b, None)]);
        {
            let mut cache = x.need_cache134.as_ref().unwrap().borrow_mut();
            assert_eq!(x.need133(r, 1, &mut cache), 1);
        }
        x.register(a, vec![(c, None), (d, None)]);
        assert!(!x
            .need_cache134
            .as_ref()
            .unwrap()
            .borrow()
            .contains_key(&(r, 1)));
        x.register(b, vec![(c, None)]);
        {
            let mut cache = x.need_cache134.as_ref().unwrap().borrow_mut();
            assert_eq!(x.need133(r, 1, &mut cache), 1);
        }
        x.refine132(c, Bounds(1, 1));
        let mut cache = x.need_cache134.as_ref().unwrap().borrow_mut();
        assert_eq!(
            x.need133(r, 1, &mut cache),
            x.need133(r, 1, &mut HashMap::new())
        );
    }
    #[test]
    fn proof133_prune_orbit_memory() {
        let k = [7, (1 << 7) | (1 << 14) | (1 << 20), 0];
        let c = Certificate131 {
            key: k,
            value: 1,
            ply: 4,
            probe: true,
        };
        let mut m = Memory131::new132(true);
        assert!(m.insert132(c));
        let alt = meta132::orbit(k)[1];
        assert_ne!(alt, k);
        let r = m.prune133([
            alt[0] & alt[0].wrapping_neg(),
            alt[1] & alt[1].wrapping_neg(),
            0,
        ]);
        assert_eq!(r["after"], 1);
        assert_eq!(m.lookup(alt), Some(&c));
        let r = m.prune133([(1 << 49) - 1, 0, 0]);
        assert_eq!(r["after"], 0);
        assert!(m.aliases.is_empty());
    }
    #[test]
    fn proof133_shared_cone() {
        let [r, a, b, c, d] = [0, 1, 2, 3, 4].map(|i| [(1u64 << i) - 1, 0, 0]);
        // Artificial graph with monotonically increasing rank, shared child c.
        let mut x = Controller::default();
        x.register(r, vec![(a, None), (b, None)]);
        x.register(a, vec![(c, None), (d, Some(Bounds(1, 1)))]);
        x.register(b, vec![(c, None)]);
        let mut memo = HashMap::new();
        assert_eq!(x.need133(b, -1, &mut memo), 1);
        let h = x.hypothetical133(r, c, 1).unwrap();
        let mut y = x.clone();
        y.refine132(c, Bounds(1, 1));
        assert_eq!(h, y.actions(r));
        assert!(!x.bound(c).exact());
    }
}
