from pathlib import Path
from checkpoint134 import *


def replace(p, old, new):
    s = p.read_text()
    assert s.count(old) == 1, (str(p), old, s.count(old))
    p.write_text(s.replace(old, new))


p = ROOT / "src/mcts/proof111.rs"
replace(
    p,
    "    cache121: Option<Memo121>,",
    "    cache121: Option<Memo121>,\n    index134: Option<ProofIndex134>,",
)
replace(
    p,
    "            cache121: None,",
    "            cache121: None,\n            index134: None,",
)
replace(
    p,
    "    pub fn bounds(&self) -> [i8; 2] {",
    "    pub fn with_index134(a: u64, b: u64, depth: u8, index: ProofIndex134) -> Self {\n        let mut s = Self::with_cache121(a, b, depth, Default::default());\n        s.index134 = Some(index);\n        s\n    }\n    pub fn bounds(&self) -> [i8; 2] {",
)
replace(
    p,
    "            let hit = cache.borrow().get(&key).copied();",
    "            let hit = self.index134.as_ref().and_then(|c| c.get(&key).map(|v| v.0))\n                .or_else(|| cache.borrow().get(&key).copied());",
)
p = ROOT / "src/mcts/proof130.rs"
replace(
    p,
    "    need_cache134: Option<std::cell::RefCell<HashMap<(Key, i8), u32>>>,",
    "    need_cache134: Option<std::cell::RefCell<HashMap<(Key, i8), u32>>>,\n    index_updates134: u64,\n    invalidations134: u64,",
)
replace(
    p,
    "                self.updates += 1;\n            }\n        }\n    }\n    fn register",
    "                self.updates += 1;\n                self.sync_index134(k);\n                self.invalidate134(k);\n            }\n        }\n    }\n    fn register",
)
replace(
    p,
    "            let local = t.map(|v| v.0);",
    "            let local = t.map(|v| v.0);\n            let new_tag = ent.tag133.is_none();\n            let old_bounds = ent.bounds;",
)
replace(
    p,
    "            ent.parents.push(k);\n        }\n        self.nodes.get_mut(&k).unwrap().children =",
    "            ent.parents.push(k);\n            let changed = ent.bounds != old_bounds;\n            if new_tag || changed { self.sync_index134(c); }\n            if changed { self.invalidate134(c); }\n        }\n        self.nodes.get_mut(&k).unwrap().children =",
)
replace(
    p,
    "        self.propagate(seeds);\n    }\n    pub(crate) fn observe",
    "        self.invalidate134(k);\n        self.propagate(seeds);\n    }\n    pub(crate) fn observe",
)
replace(
    p,
    "        self.updates += 1;\n        self.propagate(seeds);\n        true",
    "        self.updates += 1;\n        self.sync_index134(k);\n        self.invalidate134(k);\n        self.propagate(seeds);\n        true",
)
replace(
    p,
    "        let mut ctrl = Controller::default();\n        let prune133",
    '        let variant = if mode == 18 { std::env::var("QUARTZ_ORIGIN134").unwrap_or_default() } else { String::new() };\n        assert!(matches!(variant.as_str(), "" | "W" | "H" | "WH"));\n        let mut ctrl = Controller::new134(variant.contains(\'W\'), variant.contains(\'H\'));\n        let prune133',
)
replace(
    p,
    '        if mode >= 6 {\n            result["proof131"]',
    '        if !variant.is_empty() {\n            result["optimization134"] = serde_json::json!({"variant":variant,"index_entries":ctrl.index134.as_ref().map(|m|m.len()),"index_updates":ctrl.index_updates134,"invalidations":ctrl.invalidations134,"cached_obligations":ctrl.need_cache134.as_ref().map(|m|m.borrow().len())});\n        }\n        if mode >= 6 {\n            result["proof131"]',
)
p = ROOT / "src/mcts/proof130_graph133.rs"
replace(
    p,
    "impl Controller {\n    fn need133",
    """impl Controller {
    // Immutable rule-state facts, not neural history or empirical returns.
    pub(super) fn sync_index134(&mut self, k: Key) {
        if self.index134.is_none() { return; }
        let e = &self.nodes[&k];
        let b = self.bound(k);
        let item = if b.exact() {
            (Some(b.0), if e.tag133 == Some(Some(b.0)) { 2 } else { 3 })
        } else if e.tag133 == Some(None) {
            (None, 1)
        } else { return; };
        let index = Rc::make_mut(self.index134.as_mut().unwrap());
        let slot = index.entry(ordered(k));
        use std::collections::hash_map::Entry as Slot;
        match slot {
            Slot::Vacant(e) => { e.insert(item); self.index_updates134 += 1; }
            Slot::Occupied(mut e) => {
                let old = *e.get();
                let new = match (old.0, item.0) {
                    (Some(a), Some(b)) => { assert_eq!(a,b); (Some(a), old.1.min(item.1)) }
                    (None, Some(_)) => item,
                    _ => old,
                };
                if new != old { e.insert(new); self.index_updates134 += 1; }
            }
        }
    }
    // A cached nonterminal recurrence evaluates every child. An uncached
    // vertex therefore separates the changed node from dependent cached ancestors.
    // The caller also invalidates every independently changed interval.
    pub(super) fn invalidate134(&mut self, k: Key) {
        let Some(cache) = &self.need_cache134 else { return; };
        let mut cache = cache.borrow_mut();
        if cache.is_empty() { return; }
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
    fn need133""",
)
replace(
    p,
    "                let mut candidates = cs\n                    .iter()\n                    .filter_map(|&c| {\n                        let n = self.need133(c, -g, m);\n                        (n > 0 && n < INF120).then_some((n, c))\n                    })\n                    .collect::<Vec<_>>();\n                assert!(!candidates.is_empty());\n                candidates.sort_unstable_by_key(|&(n, c)| (if g == 1 { n } else { INF120 - n }, c));\n                let c = candidates[0].1;",
    """                let candidates = cs.iter().filter_map(|&c| {
                    let n = self.need133(c, -g, m);
                    (n > 0 && n < INF120).then_some((n, c))
                });
                let rank = |&(n,c): &(u32,Key)| (if g == 1 { n } else { INF120 - n }, c);
                let c = if self.need_cache134.is_some() {
                    candidates.min_by_key(rank).expect("nonempty obligation").1
                } else {
                    let mut candidates = candidates.collect::<Vec<_>>();
                    assert!(!candidates.is_empty());
                    candidates.sort_unstable_by_key(rank);
                    candidates[0].1
                };""",
)
# closure variable rank shadows rank(k) function below: name order_key instead
replace(
    p,
    "                let rank = |&(n,c): &(u32,Key)|",
    "                let order_key = |&(n,c): &(u32,Key)|",
)
replace(p, "candidates.min_by_key(rank)", "candidates.min_by_key(order_key)")
replace(
    p,
    "candidates.sort_unstable_by_key(rank);",
    "candidates.sort_unstable_by_key(order_key);",
)
replace(
    p,
    "    let mut memo = HashMap::new();\n    let mut best: Option<Plan> = None;",
    "    let mut local = HashMap::new();\n    let mut cached = ctrl.need_cache134.as_ref().map(|c| c.borrow_mut());\n    let memo = match cached.as_mut() { Some(c) => &mut **c, None => &mut local };\n    let mut best: Option<Plan> = None;",
)
replace(p, "ctrl.need133(cs[i], goal, &mut memo)", "ctrl.need133(cs[i], goal, memo)")
replace(p, "ctrl.path133(cs[i], goal, &mut memo)", "ctrl.path133(cs[i], goal, memo)")
replace(
    p,
    "    let seeds = if mode == 17 {\n        HashMap::new()\n    } else {\n        ctrl.seed133(target)\n    };",
    "    let lazy = ctrl.index134.is_some() && mode != 17;\n    let seeds = if mode == 17 || lazy { HashMap::new() } else { ctrl.seed133(target) };",
)
replace(
    p,
    "        Frontier119::new(a, b, 3)\n    } else {\n        let cache: Memo121",
    "        Frontier119::new(a, b, 3)\n    } else if lazy {\n        Frontier119::with_index134(a, b, 3, ctrl.index134.as_ref().unwrap().clone())\n    } else {\n        let cache: Memo121",
)
replace(
    p,
    "        let kind = if let Some(x) = seeds.get(&k) {\n            x.1",
    "        let known = if lazy { ctrl.index134.as_ref().unwrap().get(&k) } else { seeds.get(&k) };\n        let kind = if let Some(x) = known {\n            x.1",
)
replace(
    p,
    "    let probe_ns = probe_start.elapsed().as_nanos() as u64;\n    ctrl.refine132",
    "    let work = t.work;\n    drop(t); // release immutable index snapshot before refining the graph\n    let index_entries = ctrl.index134.as_ref().map(|m| m.len());\n    let probe_ns = probe_start.elapsed().as_nanos() as u64;\n    ctrl.refine132",
)
replace(
    p,
    '"seed_count":seeds.len(),"kinds":kinds,"trace":trace,"work":t.work,',
    '"seed_count":if lazy { None } else { Some(seeds.len()) },"kinds":kinds,"trace":trace,"work":work,',
)
replace(
    p,
    '    json!({"at":at,"mode":mode,"skipped":false',
    '    let mut receipt = json!({"at":at,"mode":mode,"skipped":false',
)
replace(
    p,
    '"planner_ns":planner_ns,"probe_ns":probe_ns})\n}',
    '"planner_ns":planner_ns,"probe_ns":probe_ns});\n    if lazy { receipt["index_entries134"] = json!(index_entries); }\n    receipt\n}',
)
# Independent source is copied, rather than mutating frozen evidence of Origin133.
old = ROOT / "docs/research/quartz_origin133_graph_obligation_20261203/reference133.py"
s = old.read_text()
needle = ' assert rec["seed_count"]==len(seeds)'
assert s.count(needle) == 1
s = s.replace(
    needle,
    ' if "index_entries134" in rec:\n  assert rec["seed_count"] is None and rec["index_entries134"]>=len(seeds)\n else:\n  assert rec["seed_count"]==len(seeds)',
)
(D / "reference134.py").write_text(s)
