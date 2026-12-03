//! Opt-in game-agnostic metacontroller. Exact game facts never enter empirical N/W.
use super::{eval::ShortRollout, node::MctsNode, search::FixedIterations, MctsConfig, MctsEngine};
use crate::game::{Evaluator, GameState};
use crate::games::go::GoRuleset;
use crate::games::gomoku15::GomokuVariant;
use crate::games::{Chess, Go, Gomoku, Gomoku15, TicTacToe};
use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};
use serde::Serialize;
use serde_json::{json, Value};
use std::{
    collections::{HashMap, HashSet},
    hash::Hash,
    sync::{atomic::Ordering, Arc},
    time::Instant,
};
#[path = "hetero138_gravity.rs"]
mod gravity;
#[path = "hetero138_rapfi.rs"]
mod rapfi;
use gravity::Gravity;
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
struct Interval(i8, i8);
const UNKNOWN: Interval = Interval(-1, 1);
fn root_witness(bs: &[Interval]) -> Option<usize> {
    (0..bs.len()).find(|&i| {
        bs[i].0
            >= bs
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, b)| b.1)
                .max()
                .unwrap_or(-1)
    })
}
fn gate138(replies: usize, remaining: u32, known: bool) -> bool {
    remaining > 0 && (known || replies <= 96.min(2 * remaining as usize + 8))
}
#[derive(Default, Clone, Serialize)]
struct Work {
    nodes: u32,
    fresh: u32,
    hits: u32,
    applies: u32,
    legal_calls: u32,
    legal_actions: u64,
    edge_reads: u64,
}
#[derive(Clone)]
struct Fact<M> {
    path: Vec<M>,
    value: i8,
    terminal: bool,
}
struct Memory<M: Copy + Eq + Hash> {
    facts: HashMap<Vec<M>, i8>,
}
impl<M: Copy + Eq + Hash> Default for Memory<M> {
    fn default() -> Self {
        Self {
            facts: HashMap::new(),
        }
    }
}
impl<M: Copy + Eq + Hash> Memory<M> {
    fn prepare(&mut self, h: &[M], retain: bool) -> usize {
        let old = self.facts.len();
        if !retain {
            self.facts.clear();
        } else {
            self.facts.retain(|k, _| k.starts_with(h));
        }
        // Bound the cache without making any claim about optimal retention.
        if self.facts.len() > 3000 {
            self.facts.clear();
        }
        old - self.facts.len()
    }
    fn insert(&mut self, h: &[M], v: i8, terminal: bool, events: &mut Vec<Fact<M>>) {
        assert!((-1..=1).contains(&v));
        if let Some(old) = self.facts.get(h) {
            assert_eq!(*old, v);
            return;
        }
        self.facts.insert(h.to_vec(), v);
        events.push(Fact {
            path: h.to_vec(),
            value: v,
            terminal,
        });
    }
}
fn wdl(v: f32) -> i8 {
    assert!([-1., 0., 1.].contains(&v));
    v as i8
}
fn advance<G: GameState>(s: &G, m: G::Move, w: &mut Work) -> G {
    w.applies += 1;
    let x = s.apply_move(m);
    assert_eq!(
        x.current_player(),
        -s.current_player(),
        "non-alternating game unsupported"
    );
    x
}
fn moves<G: GameState>(s: &G, w: &mut Work) -> Vec<G::Move> {
    let l = s.legal_moves();
    w.legal_calls += 1;
    w.legal_actions += l.len() as u64;
    assert_eq!(l.iter().copied().collect::<HashSet<_>>().len(), l.len());
    l
}
fn hint<G: GameState>(node: Option<&MctsNode<G::Move>>, m: G::Move) -> Option<&MctsNode<G::Move>> {
    node?
        .read_edges()
        .iter()
        .find(|e| e.mv == m)
        .map(|e| &*e.child)
}
fn order<G: GameState>(s: &G, l: &mut [G::Move], node: Option<&MctsNode<G::Move>>, w: &mut Work) {
    let mut rank = HashMap::new();
    if let Some(n) = node {
        for e in n.read_edges() {
            w.edge_reads += 1;
            rank.insert(
                e.mv,
                (
                    e.child.terminal_value == Some(-1.),
                    e.child.terminal_value.is_some(),
                    e.child.is_expanded(),
                    e.n.load(Ordering::Relaxed),
                ),
            );
        }
    }
    l.sort_by_key(|m| {
        (
            std::cmp::Reverse(rank.get(m).copied().unwrap_or_default()),
            s.move_to_idx(*m),
        )
    });
}
// A typed history, not a TT key. Exact-only closure: win with one losing
// child, else all legal children must be exact. Truncation is unknown.
fn solve<G: GameState>(
    s: &G,
    node: Option<&MctsNode<G::Move>>,
    h: &mut Vec<G::Move>,
    mem: &mut Memory<G::Move>,
    events: &mut Vec<Fact<G::Move>>,
    w: &mut Work,
    cap: u32,
    depth: u8,
    probe: bool,
) -> Option<i8> {
    if w.nodes >= cap {
        return None;
    }
    w.nodes += 1;
    if let Some(&v) = mem.facts.get(h.as_slice()) {
        w.hits += 1;
        return Some(v);
    }
    w.fresh += 1;
    if s.is_terminal() {
        let v = wdl(s.outcome());
        mem.insert(h, v, true, events);
        return Some(v);
    }
    if depth == 0 || (!probe && !node.is_some_and(|n| n.is_expanded())) {
        return None;
    }
    let mut legal = moves(s, w);
    if legal.is_empty() {
        return None;
    }
    order(s, &mut legal, node, w);
    let mut n = 0usize;
    let mut best = -1i8;
    for m in legal.iter().copied() {
        let child = hint::<G>(node, m);
        h.push(m);
        let eligible = probe
            || mem.facts.contains_key(h.as_slice())
            || child.is_some_and(|c| c.terminal_value.is_some() || c.is_expanded());
        let v = if eligible && w.nodes < cap {
            let x = advance(s, m, w);
            solve(&x, child, h, mem, events, w, cap, depth - 1, probe)
        } else {
            None
        };
        h.pop();
        if let Some(v) = v {
            n += 1;
            best = best.max(-v);
            if best == 1 {
                mem.insert(h, 1, false, events);
                return Some(1);
            }
        }
    }
    if n == legal.len() {
        mem.insert(h, best, false, events);
        Some(best)
    } else {
        None
    }
}
fn root_scan<G: GameState>(
    s: &G,
    node: &MctsNode<G::Move>,
    legal: &[G::Move],
    history: &[G::Move],
    mem: &mut Memory<G::Move>,
    events: &mut Vec<Fact<G::Move>>,
    w: &mut Work,
    cap: u32,
    guard: bool,
) -> Vec<Interval> {
    let mut sorted = legal.to_vec();
    order(s, &mut sorted, Some(node), w);
    let mut h = history.to_vec();
    for m in sorted {
        let c = hint::<G>(Some(node), m);
        h.push(m);
        // Common immediate terminal guard is shared by all arms. No root hash
        // or evaluator value is accepted as proof; replay the actual rule state.
        let eligible = if guard {
            c.is_some_and(|x| x.terminal_value.is_some())
        } else {
            mem.facts.contains_key(h.as_slice())
                || c.is_some_and(|x| x.terminal_value.is_some() || x.is_expanded())
        };
        if eligible && !mem.facts.contains_key(h.as_slice()) && w.nodes < cap {
            let x = advance(s, m, w);
            let _ = solve(
                &x,
                c,
                &mut h,
                mem,
                events,
                w,
                cap,
                if guard { 0 } else { 2 },
                false,
            );
        }
        h.pop();
    }
    root_bounds(legal, history, mem)
}
fn root_bounds<M: Copy + Eq + Hash>(legal: &[M], h: &[M], mem: &Memory<M>) -> Vec<Interval> {
    let mut path = h.to_vec();
    legal
        .iter()
        .map(|&m| {
            path.push(m);
            let b = mem
                .facts
                .get(path.as_slice())
                .map_or(UNKNOWN, |&v| Interval(-v, -v));
            path.pop();
            b
        })
        .collect()
}
fn thread_ns() -> u64 {
    #[cfg(target_os = "linux")]
    {
        let mut t = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        if unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) } == 0 {
            return (t.tv_sec as u64) * 1_000_000_000 + t.tv_nsec as u64;
        }
    }
    0
}
// Independent logical checker: no MCTS nodes or planner consulted. Replay
// each authentic fact's typed path using the native rules, then verify its
// certificate from already-checked child facts. Audit cost is outside timings.
fn verify_facts<G: GameState>(
    root: &G,
    h: &[G::Move],
    mut facts: HashMap<Vec<G::Move>, i8>,
    events: &[Fact<G::Move>],
    legal: &[G::Move],
    bs: &[Interval],
    witness: Option<usize>,
) -> usize {
    for f in events {
        assert!(f.path.starts_with(h));
        let mut s = root.clone();
        for &m in &f.path[h.len()..] {
            assert!(!s.is_terminal() && s.legal_moves().contains(&m));
            let t = s.apply_move(m);
            assert_eq!(t.current_player(), -s.current_player());
            s = t;
        }
        if f.terminal {
            assert!(s.is_terminal());
            assert_eq!(wdl(s.outcome()), f.value);
        } else {
            assert!(!s.is_terminal());
            let l = s.legal_moves();
            assert!(!l.is_empty());
            let mut p = f.path.clone();
            let vals = l
                .iter()
                .map(|&m| {
                    p.push(m);
                    let v = facts.get(p.as_slice()).map(|v| -*v);
                    p.pop();
                    v
                })
                .collect::<Vec<_>>();
            if f.value == 1 {
                assert!(vals.contains(&Some(1)))
            } else {
                assert!(vals.iter().all(Option::is_some));
                assert_eq!(vals.into_iter().flatten().max(), Some(f.value))
            }
        }
        assert!(facts.insert(f.path.clone(), f.value).is_none());
    }
    let m = Memory { facts };
    assert_eq!(root_bounds(legal, h, &m), bs);
    if let Some(i) = witness {
        assert!(
            bs[i].0
                >= bs
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| *j != i)
                    .map(|(_, b)| b.1)
                    .max()
                    .unwrap_or(-1)
        )
    }
    m.facts.len()
}
fn search<G: GameState>(
    s: &G,
    h: &[G::Move],
    eval: &Arc<dyn Evaluator<G>>,
    prepare: &dyn Fn(),
    arm: &str,
    cap: u32,
    seed: u64,
    mem: &mut Memory<G::Move>,
) -> (G::Move, Value) {
    assert!(!s.is_terminal());
    assert!(["B", "S", "P", "T", "R", "M"].contains(&arm));
    let retain = matches!(arm, "R" | "M");
    let start = Instant::now();
    let cpu = thread_ns();
    prepare();
    let removed = mem.prepare(h, retain);
    let before = mem.facts.len();
    let audit_before = mem.facts.clone(); // bounded, included in elapsed cost
    let mut cfg = MctsConfig::evaluation(2.0).with_seed(seed);
    cfg.root_forced_win = false;
    cfg.exact_terminal_value = true;
    cfg.pw = None;
    // TT is permitted for MCTS, never a proof identity. Rule state replay
    // protects the certificate even if a TT hint is wrong.
    let engine = MctsEngine::new(s.clone(), eval.clone(), cfg);
    let mut guard = Work::default();
    let mut obs = Work::default();
    let mut paid = Work::default();
    let mut events = vec![];
    let legal = moves(s, &mut guard);
    assert!(!legal.is_empty());
    // Make root forced-win guard common across all arms, including B.
    let mut bs = root_scan(
        s,
        &engine.root,
        &legal,
        h,
        mem,
        &mut events,
        &mut guard,
        legal.len() as u32,
        true,
    );
    let mut witness = root_witness(&bs);
    let mut stop = if witness.is_some() {
        "common_guard"
    } else {
        "visit_cap"
    };
    let mut prefix = vec![];
    let mut purchase = Value::Null;
    if witness.is_none() {
        let mut slots = vec![4.min(cap), 12.min(cap), cap];
        slots.sort_unstable();
        slots.dedup();
        for at in slots {
            engine.run(&mut FixedIterations::new(at));
            let visits = engine.root.n_total.load(Ordering::Relaxed);
            assert_eq!(visits, at);
            let ec = engine.evaluator_call_count();
            if arm != "B" {
                bs = root_scan(
                    s,
                    &engine.root,
                    &legal,
                    h,
                    mem,
                    &mut events,
                    &mut obs,
                    192,
                    false,
                );
                witness = root_witness(&bs);
                if witness.is_some() {
                    stop = "observed_certificate";
                }
                if witness.is_none() && at == 4 && at < cap && matches!(arm, "P" | "T" | "M") {
                    let mut opts = engine
                        .root
                        .read_edges()
                        .iter()
                        .filter_map(|e| {
                            let i = legal.iter().position(|m| *m == e.mv)?;
                            if bs[i] != UNKNOWN {
                                return None;
                            }
                            let replies = if e.child.is_expanded() {
                                e.child.candidate_count()
                            } else {
                                legal.len()
                            };
                            let known =
                                e.child.read_edges().iter().any(|c| {
                                    c.child.terminal_value.is_some() || c.child.is_expanded()
                                });
                            Some((i, e.n.load(Ordering::Relaxed), replies, known))
                        })
                        .collect::<Vec<_>>();
                    opts.sort_by_key(|x| (std::cmp::Reverse(x.1), x.0));
                    opts.truncate(4);
                    let chosen = if arm == "P" {
                        opts.first().copied()
                    } else {
                        opts.iter()
                            .copied()
                            .filter(|x| gate138(x.2, cap - at, x.3))
                            .max_by_key(|x| {
                                (x.3, std::cmp::Reverse(x.2), x.1, std::cmp::Reverse(x.0))
                            })
                    };
                    purchase = json!({"at":at,"candidates":opts,"chosen":chosen,"admitted":chosen.is_some()});
                    if let Some((i, _, _, _)) = chosen {
                        let m = legal[i];
                        let child = hint::<G>(Some(&engine.root), m);
                        let mut path = h.to_vec();
                        path.push(m);
                        let t = advance(s, m, &mut paid);
                        let v = solve(
                            &t,
                            child,
                            &mut path,
                            mem,
                            &mut events,
                            &mut paid,
                            96,
                            3,
                            true,
                        );
                        purchase["result"] = json!(v);
                        bs = root_bounds(&legal, h, mem);
                        witness = root_witness(&bs);
                        if witness.is_some() {
                            stop = "purchased_certificate";
                        }
                    }
                }
            }
            prefix.push(json!({"at":at,"evals":ec,"bounds":bs,"certificate":witness.map(|i|s.move_to_idx(legal[i]))}));
            if witness.is_some() {
                break;
            }
        }
    }
    let best = witness
        .map(|i| legal[i])
        .unwrap_or_else(|| engine.best_move().expect("no native move"));
    assert!(legal.contains(&best));
    let visits = engine.root.n_total.load(Ordering::Relaxed);
    let calls = engine.evaluator_call_count();
    assert!(
        visits <= cap && calls <= u64::from(visits) + 1 && obs.nodes <= 192 && paid.nodes <= 96
    );
    let total = mem.facts.len();
    assert!(total <= 4096);
    let wall = start.elapsed().as_nanos() as u64;
    let cpu = thread_ns().saturating_sub(cpu);
    let audited = verify_facts(s, h, audit_before, &events, &legal, &bs, witness);
    assert_eq!(audited, total);
    let best_i = legal.iter().position(|m| *m == best).unwrap();
    let ids = legal.iter().map(|&m| s.move_to_idx(m)).collect::<Vec<_>>();
    let cert = witness.is_some();
    let receipt = json!({"arm":arm,"cap":cap,"evals":calls,"visits":visits,"best":ids[best_i],"best_index":best_i,"legal":ids,
        "best_debug":format!("{:?}",best),"legal_debug":legal.iter().map(|m|format!("{:?}",m)).collect::<Vec<_>>(),
        "bounds":bs,"certificate":cert,"stop":stop,"guard":guard,"observed":obs,"paid":paid,"purchase":purchase,"prefix":prefix,
        "memory_before":before,"memory_removed":removed,"memory_after":total,"new_facts":events.len(),"fact_audit":audited,
        "facts":events.iter().map(|f|json!({"suffix":f.path[h.len()..].iter().map(|m|format!("{:?}",m)).collect::<Vec<_>>(),"v":f.value,"terminal":f.terminal})).collect::<Vec<_>>(),
        "wall_ns":wall,"thread_cpu_ns":cpu});
    (best, receipt)
}
fn opening<G: GameState>(initial: &G, seed: u64, plies: usize) -> (G, Vec<G::Move>, Vec<usize>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut s = initial.clone();
    let mut history = vec![];
    let mut ids = vec![];
    for _ in 0..plies {
        if s.is_terminal() {
            break;
        }
        let mut l = s.legal_moves();
        l.shuffle(&mut rng);
        let mut choice = None;
        for m in l {
            let t = s.apply_move(m);
            if !t.is_terminal() {
                choice = Some((m, t));
                break;
            }
        }
        if let Some((m, t)) = choice {
            ids.push(s.move_to_idx(m));
            history.push(m);
            s = t
        } else {
            break;
        }
    }
    assert!(!s.is_terminal() && !s.legal_moves().is_empty());
    (s, history, ids)
}
const ARMS: [&str; 6] = ["B", "S", "P", "T", "R", "M"];
fn sem(r: &Value) -> Value {
    json!([
        r["best"],
        r["best_debug"],
        r["evals"],
        r["visits"],
        r["bounds"],
        r["certificate"],
        r["stop"],
        r["prefix"]
    ])
}
fn lane<G: GameState>(
    name: &str,
    initial: G,
    eval: Arc<dyn Evaluator<G>>,
    prepare: &dyn Fn(),
    split: &str,
    plies: usize,
    maxcap: u32,
    arena_arm: &str,
) {
    let seeds: Vec<u64> = match split {
        "calibration" => (138100..138104).collect(),
        "holdout" => (138200..138206).collect(),
        "arena" => vec![138300, 138301],
        _ => panic!("bad split"),
    };
    for (ix, seed) in seeds.into_iter().enumerate() {
        let cap = if ix % 2 == 0 {
            maxcap
        } else {
            (maxcap / 2).max(8)
        };
        let (s, h, ids) = opening(&initial, seed, plies);
        if split != "arena" {
            let mut memories: HashMap<&str, Memory<G::Move>> =
                ARMS.iter().map(|&a| (a, Memory::default())).collect();
            let mut rng = StdRng::seed_from_u64(seed ^ 0x138);
            let mut order = ARMS.to_vec();
            order.shuffle(&mut rng);
            let mut rows = serde_json::Map::new();
            let mut bm = None;
            for a in order {
                let (m, r) = search(
                    &s,
                    &h,
                    &eval,
                    prepare,
                    a,
                    cap,
                    seed,
                    &mut memories.get_mut(a).unwrap(),
                );
                if a == "B" {
                    bm = Some(m)
                }
                rows.insert(a.into(), r);
            }
            assert_eq!(sem(&rows["S"]), sem(&rows["R"]));
            assert_eq!(sem(&rows["T"]), sem(&rows["M"]));
            println!(
                "{}",
                json!({"type":"root","lane":name,"split":split,"family":seed,"root":0,"history":ids,"cap":cap,"arms":rows})
            );
            let m = bm.unwrap();
            let s1 = s.apply_move(m);
            if s1.is_terminal() {
                continue;
            }
            let mut h1 = h.clone();
            h1.push(m);
            let mut ids1 = ids.clone();
            ids1.push(s.move_to_idx(m));
            let (opp, receipt) = search(
                &s1,
                &h1,
                &eval,
                prepare,
                "B",
                cap,
                seed,
                &mut Memory::default(),
            );
            println!(
                "{}",
                json!({"type":"opponent","lane":name,"split":split,"family":seed,"history":ids1,"receipt":receipt})
            );
            let s2 = s1.apply_move(opp);
            if s2.is_terminal() {
                continue;
            }
            h1.push(opp);
            ids1.push(s1.move_to_idx(opp));
            let mut rows = serde_json::Map::new();
            let mut order = ARMS.to_vec();
            order.shuffle(&mut rng);
            for a in order {
                let (_, r) = search(
                    &s2,
                    &h1,
                    &eval,
                    prepare,
                    a,
                    cap,
                    seed,
                    memories.get_mut(a).unwrap(),
                );
                rows.insert(a.into(), r);
            }
            let (_, rf) = search(
                &s2,
                &h1,
                &eval,
                prepare,
                "R",
                cap,
                seed,
                &mut Memory::default(),
            );
            let (_, mf) = search(
                &s2,
                &h1,
                &eval,
                prepare,
                "M",
                cap,
                seed,
                &mut Memory::default(),
            );
            assert_eq!(sem(&rf), sem(&rows["S"]));
            assert_eq!(sem(&mf), sem(&rows["T"]));
            println!(
                "{}",
                json!({"type":"root","lane":name,"split":split,"family":seed,"root":1,"history":ids1,"cap":cap,"arms":rows,"reset":{"R":rf,"M":mf}})
            );
        } else {
            assert!(arena_arm != "B" && ARMS.contains(&arena_arm));
            for swap in [false, true] {
                let mut s = s.clone();
                let mut h = h.clone();
                let mut ids = ids.clone();
                let mut memories = [Memory::default(), Memory::default()];
                let mut turns = vec![];
                let candidate_player = if swap { -1 } else { 1 };
                for _ in 0..12 {
                    if s.is_terminal() {
                        break;
                    }
                    let side = s.current_player();
                    let a = if side == candidate_player {
                        arena_arm
                    } else {
                        "B"
                    };
                    let (m, r) = search(
                        &s,
                        &h,
                        &eval,
                        prepare,
                        a,
                        cap,
                        seed,
                        &mut memories[usize::from(side == -1)],
                    );
                    let idx = s.move_to_idx(m);
                    turns.push(json!({"player":side,"receipt":r}));
                    ids.push(idx);
                    h.push(m);
                    s = s.apply_move(m);
                }
                let outcome = if s.is_terminal() {
                    Some(wdl(s.outcome()) * s.current_player() * candidate_player)
                } else {
                    None
                };
                println!(
                    "{}",
                    json!({"type":"game","lane":name,"split":split,"family":seed,"swap":swap,"candidate":arena_arm,"candidate_player":candidate_player,"cap":cap,"history":ids,"initial_plies":h.len()-turns.len(),"moves":turns,"terminal":s.is_terminal(),"candidate_wdl":outcome})
                );
            }
        }
    }
}
fn native<G: GameState>(name: &str, s: G, split: &str, plies: usize, cap: u32, arena: &str) {
    lane(
        name,
        s,
        Arc::new(ShortRollout {
            max_depth: 6,
            draw_value: 0.,
            seed: Some(138),
        }),
        &|| {},
        split,
        plies,
        cap,
        arena,
    )
}
pub(crate) fn cli(args: &[String]) {
    assert!(
        args.len() == 2 || args.len() == 3,
        "--hetero138 LANE SPLIT [ARENA_ARM]"
    );
    let name = args[0].as_str();
    let split = args[1].as_str();
    let arena = args.get(2).map(String::as_str).unwrap_or("T");
    match name {
        "tictactoe" => native(name, TicTacToe::initial(), split, 4, 32, arena),
        "gomoku7" => native(name, Gomoku::new_with_win(7, 4), split, 6, 32, arena),
        "gomoku9" => native(name, Gomoku::new(9), split, 10, 16, arena),
        "chess" => native(name, Chess::standard(), split, 8, 16, arena),
        "chess960" => native(name, Chess::from_960(137), split, 8, 16, arena),
        "gravity_connect4" => native(name, Gravity::initial(), split, 24, 32, arena),
        "rapfi15" => {
            let ev = Arc::new(rapfi::SharedEval::open().expect("Rapfi bridge unavailable"));
            let prep = || ev.reset().expect("Rapfi reset failed");
            lane(
                name,
                Gomoku15::new(GomokuVariant::Freestyle),
                ev.clone(),
                &prep,
                split,
                10,
                16,
                arena,
            )
        }
        n if n.starts_with("gomoku15_") => {
            let v = match n {
                "gomoku15_free" => GomokuVariant::Freestyle,
                "gomoku15_std" => GomokuVariant::Standard,
                "gomoku15_omok" => GomokuVariant::Omok,
                "gomoku15_renju" => GomokuVariant::Renju,
                "gomoku15_caro" => GomokuVariant::Caro,
                _ => panic!("bad gomoku variant"),
            };
            native(n, Gomoku15::new(v), split, 10, 16, arena)
        }
        n if n.starts_with("go") => {
            let (sz, r) = n[2..].split_once('_').unwrap();
            let sz = sz.parse::<usize>().unwrap();
            let rules = match r {
                "cn" => GoRuleset::Chinese,
                "jp" => GoRuleset::Japanese,
                "kr" => GoRuleset::Korean,
                _ => panic!("bad Go rule"),
            };
            native(
                n,
                Go::new_with_rules(sz, 7.5, rules),
                split,
                8,
                if sz == 19 { 8 } else { 16 },
                arena,
            )
        }
        _ => panic!("unknown game lane {name}"),
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hetero138_witness_requires_all_rivals_bounded() {
        assert_eq!(root_witness(&[Interval(0, 0), Interval(-1, 1)]), None);
        assert_eq!(root_witness(&[Interval(0, 0), Interval(-1, 0)]), Some(0));
        assert_eq!(root_witness(&[Interval(-1, 1), Interval(1, 1)]), Some(1));
        assert_eq!(root_witness(&[Interval(-1, 1)]), Some(0));
    }
    #[test]
    fn hetero138_gate_bounds_purchase() {
        assert!(!gate138(361, 28, false));
        assert!(!gate138(6, 0, true));
        assert!(gate138(6, 28, false));
        assert!(gate138(361, 28, true));
    }
    #[test]
    fn hetero138_truncation_not_loss() {
        let s = TicTacToe::initial();
        let mut m = Memory::default();
        let mut ev = vec![];
        let mut w = Work::default();
        assert_eq!(
            solve(&s, None, &mut vec![], &mut m, &mut ev, &mut w, 1, 9, true),
            None
        );
        assert_eq!(w.nodes, 1);
    }
    #[test]
    fn hetero138_exact_witness_and_authentic_memory() {
        let mut s = TicTacToe::initial();
        let h = vec![0, 3, 1, 4];
        for &m in &h {
            s = s.apply_move(m)
        }
        let ev: Arc<dyn Evaluator<TicTacToe>> = Arc::new(super::super::eval::UniformEval);
        let mut mem = Memory::default();
        let (m, r) = search(&s, &h, &ev, &|| {}, "R", 16, 138, &mut mem);
        assert_eq!(m, 2);
        assert_eq!(r["certificate"], true);
        assert_eq!(r["visits"], 0);
        assert!(!mem.facts.is_empty());
        mem.prepare(&[0, 3, 1, 4, 5], true);
        assert!(mem.facts.keys().all(|k| k.starts_with(&[0, 3, 1, 4, 5])));
    }
}
