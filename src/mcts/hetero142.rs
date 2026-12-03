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
#[path = "hetero139_gravity.rs"]
mod gravity;
#[path = "hetero139_rapfi.rs"]
mod rapfi;
use gravity::Gravity;
#[path = "hetero139_hex.rs"]
mod hex;
#[path = "hetero139_nn.rs"]
mod nn;
use hex::Hex;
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
fn linear_witness(bs: &[Interval]) -> Option<usize> {
    let top = bs.iter().map(|b| b.1).max()?;
    let count = bs.iter().filter(|b| b.1 == top).count();
    let second = bs
        .iter()
        .filter(|b| b.1 < top)
        .map(|b| b.1)
        .max()
        .unwrap_or(-1);
    bs.iter().position(|b| {
        b.0 >= if b.1 == top && count == 1 {
            second
        } else {
            top
        }
    })
}
fn corrected(p: &[f32], bs: &[Interval]) -> Vec<f32> {
    assert_eq!(p.len(), bs.len());
    assert!(!p.is_empty());
    if let Some(i) = linear_witness(bs) {
        let mut q = vec![0.; p.len()];
        q[i] = 1.;
        return q;
    }
    let lb = bs.iter().map(|b| b.0).max().unwrap();
    let b = bs.iter().position(|x| x.0 == lb).unwrap();
    let mut q = p.to_vec();
    let mut removed = 0.;
    for (i, x) in bs.iter().enumerate() {
        if x.1 < lb {
            removed += q[i];
            q[i] = 0.;
        }
    }
    q[b] += removed;
    q
}
// Approximate halt, not an exact certificate.
fn allow_stop(slot: u32, share: f64, gate: Option<(u32, f64)>) -> bool {
    gate.is_some_and(|(t, p)| slot == t && share >= p)
}
fn read_gate() -> Option<(u32, f64)> {
    let x = std::env::var("QUARTZ142_STOP").unwrap_or_default();
    if x.is_empty() {
        return None;
    }
    let (a, b) = x.split_once(':').expect("slot:share");
    let t = a.parse().unwrap();
    let p: f64 = b.parse().unwrap();
    assert!(matches!(t, 12 | 32) && [0.35, 0.5, 0.65, 0.8].contains(&p));
    Some((t, p))
}
// A hint filter only. Absence is not a game-theoretic fact.
fn terminal_hint<M: Copy + Eq + Hash + std::fmt::Debug + Send + Sync + 'static>(
    n: &MctsNode<M>,
    depth: u8,
    reads: &mut u64,
) -> bool {
    if n.terminal_value.is_some() {
        return true;
    }
    if depth == 0 || !n.is_expanded() {
        return false;
    }
    for e in n.read_edges() {
        *reads += 1;
        if terminal_hint(&e.child, depth - 1, reads) {
            return true;
        }
    }
    false
}
// Conditional one-sample value in a frozen Beta(1,1) pseudo model.
fn kg(n: u32, q: f64, other: f64) -> f64 {
    let w = f64::from(n) * q;
    let m = w / (f64::from(n) + 2.);
    let p = (1. + m) / 2.;
    let up = (w + 1.) / (f64::from(n) + 3.);
    let dn = (w - 1.) / (f64::from(n) + 3.);
    (p * up.max(other) + (1. - p) * dn.max(other) - m.max(other)).max(0.)
}
fn kg4(n: u32, q: f64, o: f64) -> f64 {
    let w = f64::from(n) * q;
    let a = 1. + (f64::from(n) + w) / 2.;
    let b = 1. + (f64::from(n) - w) / 2.;
    let rise = |x: f64, k: usize| (0..k).fold(1., |z, j| z * (x + j as f64));
    let p = [1., 4., 6., 4., 1.];
    let mut out = 0.;
    for k in 0..=4 {
        let prob = p[k] * rise(a, k) * rise(b, 4 - k) / rise(a + b, 4);
        let v = (w + 2. * k as f64 - 4.) / (a + b + 4.);
        out += prob * v.max(o);
    }
    ((out - (w / (a + b)).max(o)) / 4.).max(0.)
}
fn allocation<G: GameState>(engine: &MctsEngine<G>) -> (Option<usize>, Value) {
    let es = engine.root.read_edges();
    let rows = es
        .iter()
        .map(|e| {
            let n = e.n.load(Ordering::Relaxed);
            let q = f64::from(e.q());
            let known = e.child.terminal_value.map(|v| -f64::from(v));
            let m = known.unwrap_or(f64::from(n) * q / (f64::from(n) + 2.));
            (n, q, known, m, f64::from(e.p))
        })
        .collect::<Vec<_>>();
    let max = rows.iter().map(|r| r.3).fold(-1., f64::max);
    let ties = rows.iter().filter(|r| r.3 == max).count();
    let second = rows
        .iter()
        .filter(|r| r.3 < max)
        .map(|r| r.3)
        .fold(-1., f64::max);
    let scores = rows
        .iter()
        .map(|r| {
            if r.2.is_some() {
                0.
            } else {
                kg4(r.0, r.1, if r.3 == max && ties == 1 { second } else { max })
            }
        })
        .collect::<Vec<_>>();
    let chosen = (0..rows.len())
        .filter(|&i| scores[i] > 1e-12)
        .max_by(|&i, &j| {
            scores[i]
                .total_cmp(&scores[j])
                .then(rows[i].4.total_cmp(&rows[j].4))
                .then(j.cmp(&i))
        });
    (chosen, json!({"rows":rows,"scores":scores,"chosen":chosen}))
}
type Scratch<G> = super::select::SelectScratch<G>;
struct Frontier<M: Copy + Eq + Hash + Send + Sync + 'static> {
    depth: HashMap<*const MctsNode<M>, u8>,
    packed: Option<HashSet<usize>>,
    peak_entries: usize,
    peak_capacity: usize,
    sticky: bool,
    reads: u64,
    events: u64,
    expanded: u64,
    checks: u64,
}
impl<M: Copy + Eq + Hash + Send + Sync + 'static> Frontier<M> {
    fn new() -> Self {
        Self {
            depth: HashMap::new(),
            packed: None,
            peak_entries: 0,
            peak_capacity: 0,
            sticky: false,
            reads: 0,
            events: 0,
            expanded: 0,
            checks: 0,
        }
    }
    fn packed() -> Self {
        let mut f = Self::new();
        f.packed = Some(HashSet::new());
        f
    }
    fn get(&self, p: *const MctsNode<M>) -> Option<u8> {
        if let Some(set) = &self.packed {
            let k = p as usize;
            assert_eq!(k & 3, 0);
            (0..3u8).find(|&d| set.contains(&(k | d as usize)))
        } else {
            self.depth.get(&p).copied()
        }
    }
    fn put(&mut self, p: *const MctsNode<M>, d: u8) {
        let old = self.get(p);
        if let Some(set) = &mut self.packed {
            let k = p as usize;
            assert_eq!(k & 3, 0);
            if let Some(x) = old {
                assert!(set.remove(&(k | x as usize)));
            }
            assert!(set.insert(k | d as usize));
        } else {
            self.depth.insert(p, d);
        }
        let (n, c) = self.size();
        self.peak_entries = self.peak_entries.max(n);
        self.peak_capacity = self.peak_capacity.max(c);
    }
    fn size(&self) -> (usize, usize) {
        self.packed
            .as_ref()
            .map_or((self.depth.len(), self.depth.capacity()), |s| {
                (s.len(), s.capacity())
            })
    }
    fn register(&mut self, n: &MctsNode<M>, d: u8) {
        if self.sticky {
            return;
        }
        if n.terminal_value.is_some() {
            self.sticky = true;
            return;
        }
        if d >= 3 {
            return;
        }
        let ptr = n as *const _;
        if self.get(ptr).is_some_and(|x| x <= d) {
            return;
        }
        self.put(ptr, d);
        if n.is_expanded() {
            self.children(n, d);
        }
    }
    fn children(&mut self, n: &MctsNode<M>, d: u8) {
        assert_eq!(
            n.materialized_count(),
            n.candidate_count(),
            "event registry requires full materialization"
        );
        for e in n.read_edges() {
            self.reads += 1;
            self.register(&e.child, d + 1);
            if self.sticky {
                break;
            }
        }
    }
    fn expanded(&mut self, n: &MctsNode<M>) {
        self.events += 1;
        if self.sticky {
            return;
        }
        if let Some(d) = self.get(n as *const _) {
            self.expanded += 1;
            self.children(n, d)
        }
    }
    fn receipt(&self) -> Value {
        let (n, c) = self.size();
        let bytes = if self.packed.is_some() {
            std::mem::size_of::<usize>()
        } else {
            std::mem::size_of::<(*const MctsNode<M>, u8)>()
        };
        json!({"events":self.events,"watched_expansions":self.expanded,"reads":self.reads,"entries":n,"capacity":c,"key_payload_bytes":n*bytes,"peak_entries":self.peak_entries,"peak_capacity":self.peak_capacity,"peak_capacity_payload":self.peak_capacity*bytes,"packed":self.packed.is_some(),"checks":self.checks,"sticky":self.sticky})
    }
}
// Actual native select, expansion and backup, only in this opt-in path.
// Pointer keys live only as long as engine; never dereferenced as evidence.
fn iterate141<G: GameState>(
    e: &MctsEngine<G>,
    scratch: &mut Scratch<G>,
    forced: Option<usize>,
    frontier: Option<&mut Frontier<G::Move>>,
) -> usize {
    assert!(e.config.pw.is_none() && e.config.quartz.is_none());
    let before = e.root.n_total.load(Ordering::Relaxed);
    let sel = super::select::select_in_place_filtered(
        &e.root,
        scratch,
        e.config.c_puct,
        e.root_noise.as_deref(),
        None,
        e.config.max_depth,
        &e.tt,
        None,
        e.config.exact_terminal_value,
        e.config.fpu_reduction,
        false,
        &e.par_ctrl,
        forced,
        false,
    );
    assert!(!sel.path.is_empty());
    let idx = sel.path[0].edge_idx;
    if let Some(i) = forced {
        assert_eq!(idx, i)
    }
    let old = e.root.read_edges()[idx].n.load(Ordering::Relaxed);
    let was = sel.leaf.is_expanded();
    let v = if e.config.max_tt_size.map_or(true, |c| e.tt.size() < c) {
        super::expand_and_evaluate_in_place(
            &sel.leaf,
            scratch.state_mut(),
            e.evaluator.as_ref(),
            &e.tt,
            None,
        )
    } else {
        sel.leaf.terminal_value.unwrap_or(0.)
    };
    if !was && sel.leaf.is_expanded() {
        if let Some(f) = frontier {
            f.expanded(&sel.leaf)
        }
    }
    super::backprop::<G>(&sel.path, v);
    scratch.reset_to_root();
    assert_eq!(e.root.n_total.load(Ordering::Relaxed), before + 1);
    assert_eq!(e.root.read_edges()[idx].n.load(Ordering::Relaxed), old + 1);
    idx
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
fn indexed<'a, G: GameState>(
    s: &G,
    node: Option<&'a MctsNode<G::Move>>,
    legal: &[G::Move],
    h: &mut Vec<G::Move>,
    mem: &Memory<G::Move>,
    w: &mut Work,
    probe: bool,
    guard: bool,
    root: bool,
) -> Vec<(G::Move, Option<&'a MctsNode<G::Move>>)> {
    let mut map = HashMap::new();
    if let Some(n) = node {
        for e in n.read_edges() {
            w.edge_reads += 1;
            map.insert(
                e.mv,
                (
                    &*e.child,
                    (
                        e.child.terminal_value == Some(-1.),
                        e.child.terminal_value.is_some(),
                        e.child.is_expanded(),
                        e.n.load(Ordering::Relaxed),
                    ),
                ),
            );
        }
    }
    let mut out = Vec::new();
    for &m in legal {
        let c = map.get(&m);
        let child = c.map(|x| x.0);
        h.push(m);
        let cached = mem.facts.contains_key(h.as_slice());
        h.pop();
        let eligible = if guard {
            child.is_some_and(|x| x.terminal_value.is_some())
        } else {
            probe || cached || child.is_some_and(|x| x.terminal_value.is_some() || x.is_expanded())
        };
        if eligible && (!root || !cached) {
            out.push((m, child, c.map(|x| x.1).unwrap_or_default()));
        }
    }
    out.sort_by_key(|x| (std::cmp::Reverse(x.2), s.move_to_idx(x.0)));
    out.into_iter().map(|(m, c, _)| (m, c)).collect()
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
    fast: bool,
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
    let count = legal.len();
    let ordered = if fast {
        indexed(s, node, &legal, h, mem, w, probe, false, false)
    } else {
        order(s, &mut legal, node, w);
        legal.iter().copied().map(|m| (m, None)).collect()
    };
    let mut n = 0usize;
    let mut best = -1i8;
    for (m, child) in ordered {
        let child = if fast { child } else { hint::<G>(node, m) };
        h.push(m);
        let eligible = probe
            || mem.facts.contains_key(h.as_slice())
            || child.is_some_and(|c| c.terminal_value.is_some() || c.is_expanded());
        let v = if eligible && w.nodes < cap {
            let x = advance(s, m, w);
            solve(&x, child, h, mem, events, w, cap, depth - 1, probe, fast)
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
    if n == count {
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
    fast: bool,
) -> Vec<Interval> {
    let mut h = history.to_vec();
    let ordered = if fast {
        indexed(s, Some(node), legal, &mut h, mem, w, false, guard, true)
    } else {
        let mut sorted = legal.to_vec();
        order(s, &mut sorted, Some(node), w);
        sorted.into_iter().map(|m| (m, None)).collect()
    };
    for (m, c) in ordered {
        let c = if fast { c } else { hint::<G>(Some(node), m) };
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
                fast,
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
    let target = arm.strip_prefix("K:").map(|v| v.parse::<u64>().unwrap());
    let arm = if target.is_some() { "B" } else { arm };
    assert!(["B", "S", "P", "T", "R", "M", "F", "J", "V", "E", "N", "H", "A"].contains(&arm));
    let fast = matches!(arm, "F" | "J" | "E" | "N" | "H");
    let stop_gate = if arm == "V" { read_gate() } else { None };
    let retain = matches!(arm, "R" | "M" | "J");
    let witness_fn = if fast { linear_witness } else { root_witness };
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
        fast,
    );
    let mut witness = witness_fn(&bs);
    let mut stop = if witness.is_some() {
        "common_guard"
    } else {
        "visit_cap"
    };
    let mut prefix = vec![];
    let mut purchase = Value::Null;
    let mut metaprefix = vec![];
    let mut hint_reads = 0u64;
    let mut hint_checks = 0u32;
    let mut skipped_scans = 0u32;
    let mut frontier = if matches!(arm, "N" | "H") {
        let mut f = if arm == "H" {
            Frontier::packed()
        } else {
            Frontier::new()
        };
        f.register(&engine.root, 0);
        Some(f)
    } else {
        None
    };
    let mut scratch = if matches!(arm, "N" | "H" | "A") || target.is_some() {
        Some(Scratch::new(s))
    } else {
        None
    };
    let mut allocations = vec![];
    if scratch.is_some() {
        engine.par_ctrl.set_n_threads(1);
        engine.par_ctrl.reset_for_search();
    }

    if witness.is_none() && target.is_some() {
        let wanted = target.unwrap();
        assert!(engine.evaluator_call_count() <= wanted);
        while engine.evaluator_call_count() < wanted
            && engine.root.n_total.load(Ordering::Relaxed) < cap
        {
            let before = engine.evaluator_call_count();
            iterate141(&engine, scratch.as_mut().unwrap(), None, None);
            assert!(
                engine.evaluator_call_count() <= before + 1
                    && engine.evaluator_call_count() <= wanted
            );
        }
        stop = if engine.evaluator_call_count() == wanted {
            "call_budget"
        } else {
            "call_budget_visit_cap"
        };
    } else if witness.is_none() {
        let mut slots = vec![4.min(cap), 12.min(cap), 32.min(cap), cap];
        slots.sort_unstable();
        slots.dedup();
        for at in slots {
            if matches!(arm, "N" | "H") {
                while engine.root.n_total.load(Ordering::Relaxed) < at {
                    iterate141(&engine, scratch.as_mut().unwrap(), None, frontier.as_mut());
                }
            } else if arm == "A" && at >= 32 {
                if engine.root.n_total.load(Ordering::Relaxed) == 12 {
                    let (choice, mut receipt) = allocation(&engine);
                    let mut steps = vec![];
                    while (12..16).contains(&engine.root.n_total.load(Ordering::Relaxed)) {
                        let t = engine.root.n_total.load(Ordering::Relaxed);
                        let paid = engine.evaluator_call_count();
                        let i = iterate141(&engine, scratch.as_mut().unwrap(), choice, None);
                        steps.push(
                            json!({"t":t,"actual":i,"debit":engine.evaluator_call_count()-paid}),
                        );
                    }
                    receipt["steps"] = json!(steps);
                    allocations.push(receipt);
                }
                engine.run(&mut FixedIterations::new(at));
            } else {
                engine.run(&mut FixedIterations::new(at));
            }
            let visits = engine.root.n_total.load(Ordering::Relaxed);
            assert_eq!(visits, at);
            let ec = engine.evaluator_call_count();
            let mut scan = !matches!(arm, "B" | "V" | "A");
            if arm == "E" && mem.facts.is_empty() {
                hint_checks += 1;
                scan = terminal_hint(&engine.root, 3, &mut hint_reads);
                if !scan {
                    skipped_scans += 1;
                }
            }
            if matches!(arm, "N" | "H") && mem.facts.is_empty() {
                hint_checks += 1;
                let f = frontier.as_mut().unwrap();
                f.checks += 1;
                scan = f.sticky;
                if !scan {
                    skipped_scans += 1;
                }
            }
            if scan {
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
                    fast,
                );
                witness = witness_fn(&bs);
                if witness.is_some() {
                    stop = "observed_certificate";
                }
                if witness.is_none() && at == 4 && at < cap && matches!(arm, "P" | "T" | "M" | "J")
                {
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
                            fast,
                        );
                        purchase["result"] = json!(v);
                        bs = root_bounds(&legal, h, mem);
                        witness = witness_fn(&bs);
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
            if matches!(arm, "B" | "V" | "A") {
                let m = engine.best_move().expect("native move");
                let es = engine.root.read_edges();
                let n: u32 = es.iter().map(|e| e.n.load(Ordering::Relaxed)).sum();
                let chosen_n = es
                    .iter()
                    .find(|e| e.mv == m)
                    .map_or(0, |e| e.n.load(Ordering::Relaxed));
                let share = if n == 0 {
                    0.
                } else {
                    f64::from(chosen_n) / f64::from(n)
                };
                metaprefix.push(json!({"at":at,"best":s.move_to_idx(m),"best_debug":format!("{:?}",m),"share":share,"n":chosen_n,"total_n":n,"evals":ec,
                    "thread_cpu_ns":thread_ns().saturating_sub(cpu),"wall_ns":start.elapsed().as_nanos() as u64}));
                if arm == "V" && at < cap && allow_stop(at, share, stop_gate) {
                    stop = "approximate_halt";
                    break;
                }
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
    let mut ns = vec![0u32; legal.len()];
    let mut qs = vec![None::<f32>; legal.len()];
    let mut sum = 0f64;
    for e in engine.root.read_edges() {
        let i = legal.iter().position(|&m| m == e.mv).unwrap();
        let n = e.n.load(Ordering::Relaxed);
        ns[i] = n;
        if n > 0 {
            qs[i] = Some(e.q());
        }
        sum += f64::from(n) * f64::from(e.q());
    }
    let total_n: u32 = ns.iter().sum();
    let empirical: Vec<f32> = if total_n == 0 {
        (0..legal.len()).map(|i| f32::from(i == best_i)).collect()
    } else {
        ns.iter().map(|n| *n as f32 / total_n as f32).collect()
    };
    let value = if total_n == 0 {
        let lo = bs.iter().map(|b| b.0).max().unwrap();
        let hi = bs.iter().map(|b| b.1).max().unwrap();
        if lo == hi {
            f32::from(lo)
        } else {
            0.
        }
    } else {
        (sum / f64::from(total_n)) as f32
    };
    let receipt = json!({"arm":if target.is_some(){"K"}else{arm},"target142":target,"matched142":target.map(|t|calls==t),"cap":cap,"evals":calls,"visits":visits,"best":ids[best_i],"best_index":best_i,"legal":ids,
        "best_debug":format!("{:?}",best),"legal_debug":legal.iter().map(|m|format!("{:?}",m)).collect::<Vec<_>>(),
        "bounds":bs,"certificate":cert,"stop":stop,"guard":guard,"observed":obs,"paid":paid,"purchase":purchase,"prefix":prefix,
        "memory_before":before,"memory_removed":removed,"memory_after":total,"new_facts":events.len(),"fact_audit":audited,
        "facts":events.iter().map(|f|json!({"suffix":f.path[h.len()..].iter().map(|m|format!("{:?}",m)).collect::<Vec<_>>(),"v":f.value,"terminal":f.terminal})).collect::<Vec<_>>(),
        "wall_ns":wall,"thread_cpu_ns":cpu,"counts":ns,"empirical":empirical,"empirical_value":value,"q_est":qs,"meta140":metaprefix,"stop_gate140":stop_gate,"hint140":{"checks":hint_checks,"reads":hint_reads,"skips":skipped_scans},"frontier141":frontier.as_ref().map(|f|f.receipt()),"allocation141":allocations});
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
fn sem(q: &Value) -> Value {
    json!([
        q["best_debug"],
        q["evals"],
        q["visits"],
        q["bounds"],
        q["certificate"],
        q["stop"],
        q["prefix"],
        q["facts"],
        q["counts"],
        q["empirical_value"],
        q["guard"],
        q["observed"],
        q["paid"],
        q["purchase"],
        q["memory_before"],
        q["memory_after"]
    ])
}
fn timed<G: GameState>(
    s: &G,
    h: &[G::Move],
    eval: &Arc<dyn Evaluator<G>>,
    prepare: &dyn Fn(),
    child: &dyn Fn() -> u64,
    arm: &str,
    cap: u32,
    seed: u64,
    mem: &mut Memory<G::Move>,
) -> (G::Move, Value) {
    let c = child();
    let (m, mut r) = search(s, h, eval, prepare, arm, cap, seed, mem);
    r["child_cpu_ns"] = json!(child().saturating_sub(c));
    (m, r)
}
fn play<G: GameState>(initial: &G, seed: u64, plies: usize) -> (G, Vec<G::Move>, Vec<usize>) {
    opening(initial, seed, plies)
}
fn hist_debug<M: std::fmt::Debug>(h: &[M]) -> Vec<String> {
    h.iter().map(|m| format!("{:?}", m)).collect()
}
fn plies(name: &str, i: usize) -> usize {
    let k = i % 3;
    if name == "tictactoe" {
        [2, 4, 6][k]
    } else if name == "gravity_connect4" {
        [8, 18, 28][k]
    } else if name == "hex5" {
        [6, 12, 20][k]
    } else if name == "gomoku7" {
        [6, 12, 22][k]
    } else if name == "gomoku9" {
        [10, 22, 40][k]
    } else if name.starts_with("gomoku15") || name == "rapfi15" {
        [10, 32, 64][k]
    } else if name.starts_with("chess") {
        [8, 24, 50][k]
    } else {
        let n = name[2..]
            .split('_')
            .next()
            .unwrap()
            .parse::<usize>()
            .unwrap();
        [6, n * n / 3, n * n * 2 / 3][k]
    }
}
fn decision_ref<G: GameState>(
    s: &G,
    h: &[G::Move],
    evs: &[Arc<dyn Evaluator<G>>; 2],
    prepare: &dyn Fn(),
    child: &dyn Fn() -> u64,
    legal: &[G::Move],
    idx: usize,
    seed: u64,
) -> Value {
    let m = legal[idx];
    let next = s.apply_move(m);
    assert_eq!(next.current_player(), -s.current_player());
    if next.is_terminal() {
        let v = -wdl(next.outcome());
        return json!({"index":idx,"terminal":true,"values":[v,v],"receipts":[]});
    }
    let mut path = h.to_vec();
    path.push(m);
    let mut r = vec![];
    let mut values = vec![];
    for i in 0..2 {
        let (_, q) = timed(
            &next,
            &path,
            &evs[i],
            prepare,
            child,
            "B",
            64,
            seed ^ ([0x141111, 0x141222][i]),
            &mut Memory::default(),
        );
        values.push(-q["empirical_value"].as_f64().unwrap());
        r.push(q);
    }
    json!({"index":idx,"terminal":false,"values":values,"receipts":r})
}
fn lane<G: GameState>(
    name: &str,
    initial: G,
    eval: Arc<dyn Evaluator<G>>,
    prepare: &dyn Fn(),
    child: &dyn Fn() -> u64,
    split: &str,
    model_dir: Option<&str>,
) {
    let seeds: Vec<u64> = match split {
        "train" => (1421000..1421064).collect(),
        "calibration" | "cal_small" => (1422000..1422024).collect(),
        "test" | "test_small" | "neural" => (1423000..1423024).collect(),
        "arena" => vec![1424000, 1424001],
        "arena_native" => {
            if name == "rapfi15" {
                (1425000..1425012).collect()
            } else {
                vec![1425000, 1425001]
            }
        }
        "arena_small" => vec![1426000, 1426001],
        _ => panic!("bad split"),
    };
    let networks = if matches!(split, "neural" | "arena") {
        let d = std::path::Path::new(model_dir.unwrap());
        Some([
            nn::SmallNet::load(&d.join("K.bin"), initial.num_actions()),
            nn::SmallNet::load(&d.join("Q.bin"), initial.num_actions()),
        ])
    } else {
        None
    };
    let small = matches!(split, "cal_small" | "test_small" | "arena_small");
    let eval: Arc<dyn Evaluator<G>> = if small {
        Arc::new(nn::SmallNet::load(
            &std::path::Path::new(model_dir.unwrap()).join("B.bin"),
            initial.num_actions(),
        ))
    } else {
        eval
    };
    let refs: [Arc<dyn Evaluator<G>>; 2] = if name == "rapfi15" || small {
        [eval.clone(), eval.clone()]
    } else {
        [
            Arc::new(ShortRollout {
                max_depth: 6,
                draw_value: 0.,
                seed: Some(14111),
            }),
            Arc::new(ShortRollout {
                max_depth: 6,
                draw_value: 0.,
                seed: Some(14112),
            }),
        ]
    };
    for (ix, seed) in seeds.into_iter().enumerate() {
        let nply = if split == "arena_native" && name == "rapfi15" {
            [4, 16, 32][ix % 3]
        } else {
            plies(name, ix)
        };
        let (mut s, mut h, mut ids) = play(&initial, seed, nply);
        let mut trajectory = vec![];
        if split == "train" && ix % 2 == 1 {
            for t in 0..2 {
                let (m, r) = timed(
                    &s,
                    &h,
                    &eval,
                    prepare,
                    child,
                    "B",
                    8,
                    seed ^ (0x142000 + t),
                    &mut Memory::default(),
                );
                let next = s.apply_move(m);
                let applied = !next.is_terminal();
                trajectory.push(json!({"history":ids,"receipt":r,"applied":applied}));
                if !applied {
                    break;
                }
                ids.push(s.move_to_idx(m));
                h.push(m);
                s = next;
            }
        }
        if matches!(
            split,
            "train" | "calibration" | "test" | "cal_small" | "test_small"
        ) {
            let cap = 64;
            let (_, b) = timed(
                &s,
                &h,
                &eval,
                prepare,
                child,
                "B",
                cap,
                seed,
                &mut Memory::default(),
            );
            let alias = b["certificate"] == true;
            let j = if alias {
                b.clone()
            } else {
                timed(
                    &s,
                    &h,
                    &eval,
                    prepare,
                    child,
                    "J",
                    cap,
                    seed,
                    &mut Memory::default(),
                )
                .1
            };
            let debit = b["evals"].as_u64().unwrap()
                + if alias {
                    0
                } else {
                    j["evals"].as_u64().unwrap()
                };
            let k = if alias {
                b.clone()
            } else {
                timed(
                    &s,
                    &h,
                    &eval,
                    prepare,
                    child,
                    &format!("K:{debit}"),
                    512,
                    seed,
                    &mut Memory::default(),
                )
                .1
            };
            let matched = k["evals"].as_u64().unwrap() == debit;
            let bs: Vec<Interval> = j["bounds"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| Interval(x[0].as_i64().unwrap() as i8, x[1].as_i64().unwrap() as i8))
                .collect();
            let p: Vec<f32> = serde_json::from_value(b["empirical"].clone()).unwrap();
            let q = corrected(&p, &bs);
            let lo = bs.iter().map(|b| b.0).max().unwrap();
            let hi = bs.iter().map(|b| b.1).max().unwrap();
            let target_value = if lo == hi {
                f32::from(lo)
            } else {
                b["empirical_value"].as_f64().unwrap() as f32
            };
            let mut extra = serde_json::Map::new();
            let mut pairs = vec![];
            let mut labels = vec![];
            let reference = if split != "train" {
                let (_, rf) = timed(
                    &s,
                    &h,
                    &refs[0],
                    prepare,
                    child,
                    "B",
                    256,
                    seed ^ 0x141333,
                    &mut Memory::default(),
                );
                let (_, a) = timed(
                    &s,
                    &h,
                    &eval,
                    prepare,
                    child,
                    "A",
                    cap,
                    seed,
                    &mut Memory::default(),
                );
                extra.insert("A".into(), a);
                if matches!(split, "test" | "test_small") {
                    let mut order = vec!["B", "V"];
                    order.shuffle(&mut StdRng::seed_from_u64(seed ^ 141));
                    for rep in 0..2 {
                        let mut rr = serde_json::Map::new();
                        for &arm in &order {
                            let (_, r) = timed(
                                &s,
                                &h,
                                &eval,
                                prepare,
                                child,
                                arm,
                                64,
                                seed,
                                &mut Memory::default(),
                            );
                            rr.insert(arm.into(), r);
                        }
                        if rep == 0 {
                            extra.insert("V".into(), rr["V"].clone());
                        }
                        pairs.push(json!({"kind":"BV","repeat":rep,"order":order,"arms":rr}));
                        order.reverse();
                    }
                    if split == "test" {
                        let mut order = vec!["E", "N", "H"];
                        order.shuffle(&mut StdRng::seed_from_u64(seed ^ 0x141));
                        for rep in 0..2 {
                            let mut rr = serde_json::Map::new();
                            for &arm in &order {
                                let (_, r) = timed(
                                    &s,
                                    &h,
                                    &eval,
                                    prepare,
                                    child,
                                    arm,
                                    128,
                                    seed,
                                    &mut Memory::default(),
                                );
                                rr.insert(arm.into(), r);
                            }
                            if rep == 0 {
                                extra.insert("E".into(), rr["E"].clone());
                                extra.insert("N".into(), rr["N"].clone());
                                extra.insert("H".into(), rr["H"].clone());
                            }
                            pairs.push(json!({"kind":"EN","repeat":rep,"order":order,"arms":rr}));
                            order.reverse();
                        }
                    }
                }
                let legal = s.legal_moves();
                let mut ids = std::collections::BTreeSet::new();
                for r in [&b, &extra["A"], &rf] {
                    ids.insert(r["best_index"].as_u64().unwrap() as usize);
                }
                for pr in b["meta140"].as_array().unwrap() {
                    if matches!(pr["at"].as_u64().unwrap(), 12 | 32) {
                        let i = b["legal_debug"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .position(|v| v == &pr["best_debug"])
                            .unwrap();
                        ids.insert(i);
                    }
                }
                for i in ids {
                    labels.push(decision_ref(&s, &h, &refs, prepare, child, &legal, i, seed));
                }
                Some(rf)
            } else {
                None
            };
            println!(
                "{}",
                json!({"type":"sample","lane":name,"split":split,"family":seed,"history":ids,"history_debug":hist_debug(&h),"player":s.current_player(),"n_actions":s.num_actions(),"x":nn::features(&s),"legal":b["legal"],"legal_debug":b["legal_debug"],"B":b,"J":j,"p":p,"q":q,"value_b":b["empirical_value"],"value_q":target_value,"reference":reference,"extra":extra,"pairs141":pairs,"decision141":labels,"K":k,"teacher_alias142":alias,"teacher_debit142":debit,"matched142":matched,"trajectory142":trajectory,"eval_identity":if small{"B140_seed1407"}else if name=="rapfi15"{"rapfi_locked_nnue"}else{"ShortRollout6_seed139"}})
            );
        } else if split == "neural" {
            let nets = networks.as_ref().unwrap();
            let mut out = serde_json::Map::new();
            for (i, a) in ["B", "Q"].iter().enumerate() {
                let net = Arc::new(nets[i].clone());
                let pred = net.predict(&s);
                let ev: Arc<dyn Evaluator<G>> = net;
                let (_, r) = timed(
                    &s,
                    &h,
                    &ev,
                    &|| {},
                    &|| 0,
                    "B",
                    32,
                    seed,
                    &mut Memory::default(),
                );
                out.insert(
                    (*a).into(),
                    json!({"prior":pred.0,"value":pred.1,"search":r}),
                );
            }
            println!(
                "{}",
                json!({"type":"neural","lane":name,"family":seed,"history":ids,"legal":s.legal_moves().iter().map(|&m|s.move_to_idx(m)).collect::<Vec<_>>(),"arms":out})
            );
        } else {
            let training = split == "arena";
            for swap in [false, true] {
                let mut s = s.clone();
                let mut h = h.clone();
                let mut ids = ids.clone();
                let init_len = h.len();
                let mut turns = vec![];
                let qp = if swap { -1 } else { 1 };
                let maxply = if name == "rapfi15" && split == "arena_native" {
                    160
                } else {
                    96
                };
                let evs: [Arc<dyn Evaluator<G>>; 2] = if training {
                    let nets = networks.as_ref().unwrap();
                    [Arc::new(nets[0].clone()), Arc::new(nets[1].clone())]
                } else {
                    [eval.clone(), eval.clone()]
                };
                for _ in 0..maxply {
                    if s.is_terminal() {
                        break;
                    }
                    let side = s.current_player();
                    let i = usize::from(side == qp);
                    let arm = if !training && i == 1 { "V" } else { "B" };
                    let (m, r) = if training {
                        timed(
                            &s,
                            &h,
                            &evs[i],
                            &|| {},
                            &|| 0,
                            arm,
                            16,
                            seed,
                            &mut Memory::default(),
                        )
                    } else {
                        timed(
                            &s,
                            &h,
                            &evs[i],
                            prepare,
                            child,
                            arm,
                            64,
                            seed,
                            &mut Memory::default(),
                        )
                    };
                    turns.push(json!({"player":side,"network":if i==1{"Q"}else{"B"},"receipt":r}));
                    ids.push(s.move_to_idx(m));
                    h.push(m);
                    s = s.apply_move(m);
                }
                let result = if s.is_terminal() {
                    Some(wdl(s.outcome()) * s.current_player() * qp)
                } else {
                    None
                };
                println!(
                    "{}",
                    json!({"type":"game","lane":name,"split":split,"family":seed,"swap":swap,"candidate_player":qp,"history":ids,"history_debug":hist_debug(&h),"initial_plies":init_len,"moves":turns,"terminal":s.is_terminal(),"candidate_wdl":result})
                );
            }
        }
    }
}
fn native<G: GameState>(name: &str, s: G, split: &str, dir: Option<&str>) {
    lane(
        name,
        s,
        Arc::new(ShortRollout {
            max_depth: 6,
            draw_value: 0.,
            seed: Some(139),
        }),
        &|| {},
        &|| 0,
        split,
        dir,
    );
}
pub(crate) fn cli(args: &[String]) {
    assert!(
        args.len() == 2 || args.len() == 3,
        "--hetero142 LANE SPLIT [MODEL_DIR]"
    );
    let name = args[0].as_str();
    let split = args[1].as_str();
    let dir = args.get(2).map(String::as_str);
    match name {
        "tictactoe" => native(name, TicTacToe::initial(), split, dir),
        "gomoku7" => native(name, Gomoku::new_with_win(7, 4), split, dir),
        "gomoku9" => native(name, Gomoku::new(9), split, dir),
        "chess" => native(name, Chess::standard(), split, dir),
        "chess960" => native(name, Chess::from_960(137), split, dir),
        "gravity_connect4" => native(name, Gravity::initial(), split, dir),
        "hex5" => native(name, Hex::initial(), split, dir),
        "rapfi15" => {
            if matches!(
                split,
                "neural" | "arena" | "cal_small" | "test_small" | "arena_small"
            ) {
                native(name, Gomoku15::new(GomokuVariant::Freestyle), split, dir);
            } else {
                let e = Arc::new(rapfi::SharedEval::open().expect("Rapfi bridge"));
                lane(
                    name,
                    Gomoku15::new(GomokuVariant::Freestyle),
                    e.clone(),
                    &|| e.reset().unwrap(),
                    &|| e.cpu_ns(),
                    split,
                    dir,
                );
            }
        }
        n if n.starts_with("gomoku15_") => {
            let v = match n {
                "gomoku15_free" => GomokuVariant::Freestyle,
                "gomoku15_std" => GomokuVariant::Standard,
                "gomoku15_omok" => GomokuVariant::Omok,
                "gomoku15_renju" => GomokuVariant::Renju,
                "gomoku15_caro" => GomokuVariant::Caro,
                _ => panic!("rule"),
            };
            native(n, Gomoku15::new(v), split, dir);
        }
        n if n.starts_with("go") => {
            let (sz, r) = n[2..].split_once('_').unwrap();
            let sz = sz.parse().unwrap();
            let rule = match r {
                "cn" => GoRuleset::Chinese,
                "jp" => GoRuleset::Japanese,
                "kr" => GoRuleset::Korean,
                _ => panic!("rule"),
            };
            native(n, Go::new_with_rules(sz, 7.5, rule), split, dir);
        }
        _ => panic!("unknown lane {name}"),
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hetero142_block_gain() {
        assert_eq!(kg(0, 0., 0.4), 0.);
        assert!(kg4(0, 0., 0.4) > 0.);
    }
    #[test]
    fn hetero142_packed_native() {
        let s = TicTacToe::initial().apply_move(4).apply_move(0);
        let ev: Arc<dyn Evaluator<TicTacToe>> = Arc::new(ShortRollout {
            max_depth: 6,
            draw_value: 0.,
            seed: Some(139),
        });
        let (_, n) = search(
            &s,
            &[4, 0],
            &ev,
            &|| {},
            "N",
            128,
            142,
            &mut Memory::default(),
        );
        let (_, h) = search(
            &s,
            &[4, 0],
            &ev,
            &|| {},
            "H",
            128,
            142,
            &mut Memory::default(),
        );
        assert_eq!(sem(&n), sem(&h));
        assert_eq!(n["frontier141"]["entries"], h["frontier141"]["entries"]);
        let (_, k) = search(
            &s,
            &[4, 0],
            &ev,
            &|| {},
            "K:10",
            512,
            142,
            &mut Memory::default(),
        );
        assert_eq!(k["evals"], 10);
    }
    #[test]
    fn hetero142_beta_kg() {
        assert!((kg(0, 0., 0.) - 1. / 6.).abs() < 1e-12);
        assert_eq!(kg(0, 0., 1.), 0.);
        assert!(kg(8, 0.5, 0.4) >= 0.);
    }
    #[test]
    fn hetero142_actual_frontier() {
        let s = TicTacToe::initial().apply_move(4).apply_move(0);
        let ev: Arc<dyn Evaluator<TicTacToe>> = Arc::new(ShortRollout::new(6));
        let mut cfg = MctsConfig::evaluation(2.0).with_seed(141);
        cfg.pw = None;
        cfg.root_forced_win = false;
        cfg.exact_terminal_value = true;
        let e = MctsEngine::new(s.clone(), ev, cfg);
        e.par_ctrl.set_n_threads(1);
        e.par_ctrl.reset_for_search();
        let mut f = Frontier::new();
        f.register(&e.root, 0);
        let mut sc = Scratch::new(&s);
        for _ in 0..64 {
            iterate141(&e, &mut sc, None, Some(&mut f));
            let mut n = 0;
            assert_eq!(f.sticky, terminal_hint(&e.root, 3, &mut n));
        }
    }
    #[test]
    fn hetero142_calibrated_gate() {
        assert!(allow_stop(12, 0.7, Some((12, 0.65))));
        assert!(!allow_stop(12, 0.6, Some((12, 0.65))));
        assert!(!allow_stop(32, 0.9, Some((12, 0.65))));
        assert!(!allow_stop(12, 1., None));
    }
    #[test]
    fn hetero142_linear_ties() {
        assert_eq!(linear_witness(&[Interval(0, 0), Interval(-1, 0)]), Some(0));
        assert_eq!(linear_witness(&[Interval(-1, 1), Interval(1, 1)]), Some(1));
        assert_eq!(linear_witness(&[Interval(0, 0), Interval(-1, 1)]), None);
        assert_eq!(linear_witness(&[Interval(-1, 1)]), Some(0));
    }
    #[test]
    fn hetero142_teacher_correction() {
        assert_eq!(
            corrected(
                &[0.25, 0.25, 0.5],
                &[Interval(0, 1), Interval(-1, -1), Interval(-1, 1)]
            ),
            vec![0.5, 0., 0.5]
        );
        assert_eq!(
            corrected(&[0.5, 0.5], &[Interval(-1, 0), Interval(1, 1)]),
            vec![0., 1.]
        );
        assert_eq!(
            corrected(&[0.5, 0.5], &[Interval(-1, 1), Interval(-1, 1)]),
            vec![0.5, 0.5]
        );
    }
    #[test]
    fn hetero142_sparse_native_parity() {
        let s = TicTacToe::initial().apply_move(4).apply_move(0);
        let eval: Arc<dyn Evaluator<TicTacToe>> = Arc::new(ShortRollout::new(6));
        for (a, b) in [("S", "F"), ("M", "J")] {
            let (_, x) = search(
                &s,
                &[4, 0],
                &eval,
                &|| {},
                a,
                32,
                139,
                &mut Memory::default(),
            );
            let (_, y) = search(
                &s,
                &[4, 0],
                &eval,
                &|| {},
                b,
                32,
                139,
                &mut Memory::default(),
            );
            assert_eq!(sem(&x), sem(&y));
        }
    }
}
