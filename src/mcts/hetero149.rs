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
// Transfer strictly dominated mass to all best lower-bound recipients.
fn strict_transfer(p: &[f32], bs: &[(i8, i8)], inclusive: bool) -> Vec<f32> {
    assert_eq!(p.len(), bs.len());
    let ell = bs.iter().map(|x| x.0).max().unwrap();
    let certified = ell >= bs.iter().map(|x| x.1).max().unwrap();
    let t: Vec<usize> = (0..p.len()).filter(|&i| bs[i].0 == ell).collect();
    let d: Vec<usize> = (0..p.len())
        .filter(|&i| bs[i].1 < ell || (inclusive && certified && bs[i].0 < ell && bs[i].1 <= ell))
        .collect();
    let m: f32 = d.iter().map(|&i| p[i]).sum();
    let z: f32 = t.iter().map(|&i| p[i]).sum();
    let mut q = p.to_vec();
    if m == 0. {
        return q;
    }
    for i in d {
        q[i] = 0.;
    }
    for &i in &t {
        q[i] += m * if z > 0. {
            p[i] / z
        } else {
            1. / t.len() as f32
        };
    }
    q
}
fn conditional_optimal(p: &[f32], support: &[bool]) -> Vec<f32> {
    assert_eq!(p.len(), support.len());
    let n = support.iter().filter(|&&x| x).count();
    assert!(n > 0);
    let z: f32 = p
        .iter()
        .zip(support)
        .filter_map(|(&x, &b)| b.then_some(x))
        .sum();
    p.iter()
        .zip(support)
        .map(|(&x, &b)| {
            if !b {
                0.
            } else if z > 0. {
                x / z
            } else {
                1. / n as f32
            }
        })
        .collect()
}
fn risk_gate() -> Option<(u32, f64, f64)> {
    let x = std::env::var("QUARTZ144_RISK").unwrap_or_default();
    if x.is_empty() {
        return None;
    }
    let a = x.split(':').collect::<Vec<_>>();
    assert_eq!(a.len(), 3);
    let t = a[0].parse().unwrap();
    let p: f64 = a[1].parse().unwrap();
    let e: f64 = a[2].parse().unwrap();
    assert!(matches!(t, 12 | 32) && [0.02, 0.04].contains(&p) && [0.75, 1.25].contains(&e));
    Some((t, p, e))
}
fn residual<G: GameState>(e: &MctsEngine<G>, m: G::Move, at: u32, cap: u32, ec: u64) -> Value {
    let es = e.root.read_edges();
    let rows = es
        .iter()
        .map(|x| {
            let n = x.n.load(Ordering::Relaxed);
            let q = f64::from(x.q()).clamp(-1., 1.);
            let u = f64::from(n) * q / (f64::from(n) + 2.);
            let r = ((1. - u * u) / (f64::from(n) + 3.)).max(0.).sqrt();
            let (l, h) = if n == 0 {
                (-1., 1.)
            } else {
                ((u - r).max(-1.), (u + r).min(1.))
            };
            (format!("{:?}", x.mv), n, q, l, h, f64::from(x.p))
        })
        .collect::<Vec<_>>();
    let i = es.iter().position(|x| x.mv == m).unwrap();
    let lo = rows[i].3;
    let hi = rows
        .iter()
        .enumerate()
        .filter(|(j, _)| *j != i)
        .map(|(_, x)| x.4)
        .fold(-1., f64::max);
    let risk = (hi - lo).max(0.);
    let remaining = (f64::from(cap.saturating_sub(at)) * ec as f64 / f64::from(at + 1)).max(1.);
    json!({"rows":rows,"chosen":i,"risk":risk,"estimated_remaining_calls":remaining,"price":risk/remaining,"unvisited":rows.iter().filter(|x|x.1==0).count(),"unvisited_prior":rows.iter().filter(|x|x.1==0).map(|x|x.5).sum::<f64>()})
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
fn kgm(n: u32, q: f64, o: f64, m: usize) -> f64 {
    let w = f64::from(n) * q.clamp(-1., 1.);
    let a = 1. + (f64::from(n) + w) / 2.;
    let b = 1. + (f64::from(n) - w) / 2.;
    let rise = |x: f64, k: usize| (0..k).fold(1., |z, j| z * (x + j as f64));
    let mut choose = 1.;
    let mut out = 0.;
    for k in 0..=m {
        if k > 0 {
            choose *= ((m - k + 1) as f64) / (k as f64);
        }
        let p = choose * rise(a, k) * rise(b, m - k) / rise(a + b, m);
        out += p * ((w + 2. * k as f64 - m as f64) / (a + b + m as f64)).max(o);
    }
    ((out - (w / (a + b)).max(o)) / m as f64).max(0.)
}
// Conditional one-arm Bellman control: known fixed rival, optional termination.
fn bellman(a: f64, b: f64, o: f64, h: usize, price: f64) -> f64 {
    let mut v = [0f64; 9];
    assert!(h <= 8 && a > 0. && b > 0.);
    for k in 0..=h {
        v[k] = ((a - b + 2. * k as f64 - h as f64) / (a + b + h as f64)).max(o);
    }
    for t in (0..h).rev() {
        for k in 0..=t {
            let aa = a + k as f64;
            let bb = b + (t - k) as f64;
            let stop = ((aa - bb) / (aa + bb)).max(o);
            v[k] = stop.max(-price + (aa * v[k + 1] + bb * v[k]) / (aa + bb));
        }
    }
    v[0]
}
fn allocation<G: GameState>(
    engine: &MctsEngine<G>,
    h: usize,
    last: Option<usize>,
    fee: f64,
) -> (Option<usize>, Value) {
    let es = engine.root.read_edges();
    let rows = es
        .iter()
        .map(|e| {
            let n = e.n.load(Ordering::Relaxed);
            let q = f64::from(e.q()).clamp(-1., 1.);
            let known = e.child.terminal_value.map(|v| -f64::from(v));
            let mu = known.unwrap_or(f64::from(n) * q / (f64::from(n) + 2.));
            (n, q, known, mu, f64::from(e.p))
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
                return 0.;
            }
            let w = f64::from(r.0) * r.1;
            let a = 1. + (f64::from(r.0) + w) / 2.;
            let b = 1. + (f64::from(r.0) - w) / 2.;
            let o = if r.3 == max && ties == 1 { second } else { max };
            (bellman(a, b, o, h, 0.01) - r.3.max(o)).max(0.)
        })
        .collect::<Vec<_>>();
    let adjusted = scores
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            (v - if last.is_some_and(|j| j != i) {
                fee
            } else {
                0.
            })
            .max(0.)
        })
        .collect::<Vec<_>>();
    let chosen = (0..rows.len())
        .filter(|&i| adjusted[i] > 1e-12)
        .max_by(|&i, &j| {
            adjusted[i]
                .total_cmp(&adjusted[j])
                .then(rows[i].4.total_cmp(&rows[j].4))
                .then(j.cmp(&i))
        });
    (
        chosen,
        json!({"rows":rows,"scores":scores,"chosen":chosen,"horizon":h,"price":0.01,"adjusted":adjusted,"last":last,"switch_fee":fee}),
    )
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
fn iterate143<G: GameState>(
    e: &MctsEngine<G>,
    scratch: &mut Scratch<G>,
    forced: Option<usize>,
    frontier: Option<&mut Frontier<G::Move>>,
    mut observer: Option<&mut Observer<G>>,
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
        if !was
            && sel.leaf.terminal_value.is_none()
            && sel.path.len() <= 3
            && observer
                .as_ref()
                .is_some_and(|o| o.capture.is_some() || o.compact.is_some())
        {
            let n = e.evaluator_call_count();
            let evaluation = e.evaluator.evaluate(scratch.state_mut());
            let debit = e.evaluator_call_count();
            assert_eq!(debit, n + 1);
            if let Some(o) = observer.as_deref_mut() {
                if let Some(c) = o.compact.as_deref_mut() {
                    if !scratch.state_mut().is_terminal() {
                        let mut suffix = smallvec::SmallVec::<[G::Move; 3]>::new();
                        for edge in &sel.path {
                            suffix.push(edge.parent.read_edges()[edge.edge_idx].mv);
                        }
                        assert!(!suffix.spilled() && !c.rows.iter().any(|r| r.suffix == suffix));
                        let token = if policy_valid(
                            &scratch.state_mut().legal_moves(),
                            evaluation.value,
                            &evaluation.policy,
                        ) {
                            PolicyToken::Valid
                        } else {
                            PolicyToken::Invalid
                        };
                        let span = match token {
                            PolicyToken::Valid => push_span(&mut c.raw, &evaluation.policy),
                            PolicyToken::Invalid => c.raw.len()..c.raw.len(),
                        };
                        c.rows.push(CompactRow {
                            suffix,
                            span,
                            actor: scratch.state_mut().current_player(),
                            value: evaluation.value,
                            debit,
                            iteration: before,
                            token,
                        });
                    }
                } else {
                    let mut h = o.history.to_vec();
                    for edge in &sel.path {
                        h.push(edge.parent.read_edges()[edge.edge_idx].mv);
                    }
                    let capture = o.capture.as_deref_mut().unwrap();
                    if !scratch.state_mut().is_terminal() {
                        assert!(!capture.iter().any(|r| r.path == h));
                        capture.push(Expansion {
                            path: h,
                            actor: scratch.state_mut().current_player(),
                            value: evaluation.value,
                            policy: evaluation.policy.clone(),
                            debit,
                            iteration: before,
                            token: if o.tokenized {
                                Some(
                                    if policy_valid(
                                        &scratch.state_mut().legal_moves(),
                                        evaluation.value,
                                        &evaluation.policy,
                                    ) {
                                        PolicyToken::Valid
                                    } else {
                                        PolicyToken::Invalid
                                    },
                                )
                            } else {
                                None
                            },
                        });
                    }
                }
            }
            super::expand::expand_with_result_in_place(
                &sel.leaf,
                scratch.state_mut(),
                evaluation,
                &e.tt,
                None,
            )
        } else {
            super::expand_and_evaluate_in_place(
                &sel.leaf,
                scratch.state_mut(),
                e.evaluator.as_ref(),
                &e.tt,
                None,
            )
        }
    } else {
        sel.leaf.terminal_value.unwrap_or(0.)
    };
    if !was && sel.leaf.is_expanded() {
        if let Some(f) = frontier {
            f.expanded(&sel.leaf)
        }
    }
    if let Some(o) = observer {
        o.observe(
            scratch.state_mut(),
            &sel.path,
            &sel.leaf,
            !was && sel.leaf.is_expanded(),
        );
    }
    super::backprop::<G>(&sel.path, v);
    scratch.reset_to_root();
    assert_eq!(e.root.n_total.load(Ordering::Relaxed), before + 1);
    assert_eq!(e.root.read_edges()[idx].n.load(Ordering::Relaxed), old + 1);
    idx
}
// Private token bound to the genuine selected scratch state and paid raw response.
#[derive(Clone, Copy)]
enum PolicyToken {
    Valid,
    Invalid,
}
fn policy_valid<M: Copy + Eq + Hash>(legal: &[M], value: f32, policy: &[(M, f32)]) -> bool {
    if !value.is_finite() || value.abs() > 1.000001 {
        return false;
    }
    let raw = policy.iter().copied().collect::<HashMap<_, _>>();
    if raw.len() != legal.len()
        || raw.len() != policy.len()
        || !legal.iter().all(|m| raw.contains_key(m))
    {
        return false;
    }
    let mut total = 0f64;
    for m in legal {
        let v = raw[m];
        if !v.is_finite() || v < 0. {
            return false;
        }
        total += f64::from(v);
    }
    total > 0.
}
struct Expansion<M> {
    path: Vec<M>,
    actor: i8,
    value: f32,
    policy: Vec<(M, f32)>,
    debit: u64,
    iteration: u32,
    token: Option<PolicyToken>,
}
// Immutable offsets, not pointers into a growable Vec. Suffix is inline.
struct CompactRow<M: Copy> {
    suffix: smallvec::SmallVec<[M; 3]>,
    span: std::ops::Range<usize>,
    actor: i8,
    value: f32,
    debit: u64,
    iteration: u32,
    token: PolicyToken,
}
struct CompactCapture<M: Copy> {
    rows: Vec<CompactRow<M>>,
    raw: Vec<(M, f32)>,
}
impl<M: Copy> CompactCapture<M> {
    fn new() -> Self {
        Self {
            rows: vec![],
            raw: vec![],
        }
    }
}
fn push_span<M: Copy>(pool: &mut Vec<(M, f32)>, raw: &[(M, f32)]) -> std::ops::Range<usize> {
    let start = pool.len();
    pool.extend_from_slice(raw);
    start..pool.len()
}
struct Observer<'a, G: GameState> {
    root: &'a G,
    history: &'a [G::Move],
    mem: &'a mut Memory<G::Move>,
    events: &'a mut Vec<Fact<G::Move>>,
    work: &'a mut Work,
    stream: bool,
    tokenized: bool,
    compact: Option<&'a mut CompactCapture<G::Move>>,
    capture: Option<&'a mut Vec<Expansion<G::Move>>>,
}
impl<G: GameState> Observer<'_, G> {
    fn count(&mut self) -> bool {
        if self.work.nodes >= 192 {
            return false;
        }
        self.work.nodes += 1;
        self.work.fresh += 1;
        true
    }
    fn observe(
        &mut self,
        s: &G,
        path: &[super::node::PathEdge<G::Move>],
        node: &MctsNode<G::Move>,
        expanded: bool,
    ) {
        let d = path.len();
        if d == 0 || d > 3 || self.work.nodes >= 192 {
            return;
        }
        // Terminal values must be obtained from the actual scratch rule state.
        let terminal = s.is_terminal();
        if !terminal && (!expanded || d >= 3) {
            return;
        }
        let mut hints = Vec::new();
        if !terminal {
            if self.stream {
                for e in node.read_edges() {
                    self.work.edge_reads += 1;
                    if e.child.terminal_value.is_some() {
                        hints.push(e.mv);
                    }
                }
                if hints.is_empty() {
                    return;
                }
            } else if !node.read_edges().iter().any(|e| {
                self.work.edge_reads += 1;
                e.child.terminal_value.is_some()
            }) {
                return;
            }
        }
        let mut h = self.history.to_vec();
        for e in path {
            h.push(e.parent.read_edges()[e.edge_idx].mv);
        }
        let old = self.events.len();
        if terminal {
            if !self.mem.facts.contains_key(h.as_slice()) && self.count() {
                self.mem.insert(&h, wdl(s.outcome()), true, self.events);
            }
        } else {
            let legal = moves(s, self.work);
            if self.stream {
                for m in hints {
                    if self.work.nodes >= 192 {
                        break;
                    }
                    if !legal.contains(&m) {
                        continue;
                    }
                    h.push(m);
                    if !self.mem.facts.contains_key(h.as_slice()) && self.count() {
                        let t = advance(s, m, self.work);
                        if t.is_terminal() {
                            self.mem.insert(&h, wdl(t.outcome()), true, self.events);
                        }
                    }
                    h.pop();
                }
            } else {
                for e in node.read_edges() {
                    self.work.edge_reads += 1;
                    if self.work.nodes >= 192 {
                        break;
                    }
                    if e.child.terminal_value.is_none() || !legal.contains(&e.mv) {
                        continue;
                    }
                    h.push(e.mv);
                    if !self.mem.facts.contains_key(h.as_slice()) && self.count() {
                        let t = advance(s, e.mv, self.work);
                        if t.is_terminal() {
                            self.mem.insert(&h, wdl(t.outcome()), true, self.events);
                        }
                    }
                    h.pop();
                }
            }
        }
        if self.events.len() == old {
            return;
        }
        // Only new evidence can make an ancestor exact. Replay bounded actual path.
        let depth = if terminal { d - 1 } else { d };
        for k in (1..=depth).rev() {
            h.truncate(self.history.len() + k);
            if self.mem.facts.contains_key(h.as_slice()) {
                break;
            }
            if !self.count() {
                break;
            }
            let mut t = self.root.clone();
            for &m in &h[self.history.len()..] {
                t = advance(&t, m, self.work);
            }
            assert!(!t.is_terminal());
            let l = moves(&t, self.work);
            let mut n = 0usize;
            let mut best = -1i8;
            for &m in &l {
                h.push(m);
                if let Some(&v) = self.mem.facts.get(h.as_slice()) {
                    n += 1;
                    best = best.max(-v);
                }
                h.pop();
                if best == 1 {
                    break;
                }
            }
            if best == 1 || (!l.is_empty() && n == l.len()) {
                self.mem.insert(&h, best, false, self.events);
            } else {
                break;
            }
        }
    }
}
fn iterate141<G: GameState>(
    e: &MctsEngine<G>,
    sc: &mut Scratch<G>,
    forced: Option<usize>,
    frontier: Option<&mut Frontier<G::Move>>,
) -> usize {
    iterate143(e, sc, forced, frontier, None)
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
fn interior144<G: GameState>(
    root: &G,
    h: &[G::Move],
    engine: &MctsEngine<G>,
    mem: &Memory<G::Move>,
    facts: &[Fact<G::Move>],
) -> Value {
    interior_impl150(root, h, engine, mem, facts, true)
}
fn interior_impl150<G: GameState>(
    root: &G,
    h: &[G::Move],
    engine: &MctsEngine<G>,
    mem: &Memory<G::Move>,
    facts: &[Fact<G::Move>],
    emit: bool,
) -> Value {
    let mut rows = vec![];
    let mut accepted = 0usize;
    let mut examined = 0;
    let mut skipped = 0;
    let mut missing_node = 0;
    let mut missing_visits = 0;
    let mut mismatched_legal = 0;
    for f in facts.iter().filter(|f| !f.terminal) {
        if accepted >= 4 {
            break;
        }
        examined += 1;
        assert!(f.path.starts_with(h) && f.path.len() > h.len());
        let mut state = root.clone();
        let mut node = Some(&*engine.root);
        let mut ids = vec![];
        for &m in &f.path[h.len()..] {
            assert!(!state.is_terminal() && state.legal_moves().contains(&m));
            if emit {
                ids.push(state.move_to_idx(m));
            }
            node = hint::<G>(node, m);
            state = state.apply_move(m);
        }
        assert!(!state.is_terminal());
        let Some(node) = node.filter(|n| n.is_expanded()) else {
            missing_node += 1;
            skipped += 1;
            continue;
        };
        let legal = state.legal_moves();
        let edges = node.read_edges();
        let map = edges.iter().map(|e| (e.mv, e)).collect::<HashMap<_, _>>();
        if map.len() != legal.len() || !legal.iter().all(|m| map.contains_key(m)) {
            mismatched_legal += 1;
            skipped += 1;
            continue;
        }
        if !emit {
            let sum: u32 = legal.iter().map(|m| map[m].n.load(Ordering::Relaxed)).sum();
            if sum == 0 {
                missing_visits += 1;
                skipped += 1;
                continue;
            }
            accepted += 1;
            continue;
        }
        let ns = legal
            .iter()
            .map(|m| map[m].n.load(Ordering::Relaxed))
            .collect::<Vec<_>>();
        let sum: u32 = ns.iter().sum();
        if sum == 0 {
            missing_visits += 1;
            skipped += 1;
            continue;
        }
        accepted += 1;
        let qs = legal
            .iter()
            .map(|m| f64::from(map[m].q()))
            .collect::<Vec<_>>();
        let y = (ns
            .iter()
            .zip(&qs)
            .map(|(&n, &q)| f64::from(n) * q)
            .sum::<f64>()
            / f64::from(sum)) as f32;
        let p = ns
            .iter()
            .map(|&n| n as f32 / sum as f32)
            .collect::<Vec<_>>();
        let mut path = f.path.clone();
        let child = legal
            .iter()
            .map(|&m| {
                path.push(m);
                let x = mem.facts.get(path.as_slice()).map(|v| -*v);
                path.pop();
                x
            })
            .collect::<Vec<_>>();
        let support = child
            .iter()
            .map(|&x| x == Some(f.value))
            .collect::<Vec<_>>();
        assert!(support.iter().any(|&x| x));
        assert!(child.iter().flatten().all(|&x| x <= f.value));
        let q = conditional_optimal(&p, &support);
        rows.push(json!({"suffix":hist_debug(&f.path[h.len()..]),"suffix_ids":ids,"player":state.current_player(),"x":nn::features(&state),"legal":legal.iter().map(|&m|state.move_to_idx(m)).collect::<Vec<_>>(),"legal_debug":hist_debug(&legal),"counts":ns,"q_est":qs,"empirical":p,"value_empirical":y,"value_exact":f.value,"child_exact":child,"support":support,"policy_exact":q,"n_actions":state.num_actions()}));
    }
    if !emit {
        return json!({"count":accepted,"examined":examined,"skipped":skipped,"missing_node":missing_node,"missing_visits":missing_visits,"mismatched_legal":mismatched_legal});
    }
    assert_eq!(accepted, rows.len());
    json!({"rows":rows,"examined":examined,"skipped":skipped,"missing_node":missing_node,"missing_visits":missing_visits,"mismatched_legal":mismatched_legal})
}
struct ExpansionView<'a, M> {
    path: &'a [M],
    actor: i8,
    value: f32,
    policy: &'a [(M, f32)],
    debit: u64,
    iteration: u32,
}
fn expansion_row<G: GameState>(
    root: &G,
    h: &[G::Move],
    r: &Expansion<G::Move>,
    mem: &Memory<G::Move>,
    engine: &MctsEngine<G>,
) -> Option<Value> {
    let view = ExpansionView {
        path: &r.path,
        actor: r.actor,
        value: r.value,
        policy: &r.policy,
        debit: r.debit,
        iteration: r.iteration,
    };
    expansion_view(root, h, &view, mem, engine)
}
fn expansion_view<G: GameState>(
    root: &G,
    h: &[G::Move],
    r: &ExpansionView<'_, G::Move>,
    mem: &Memory<G::Move>,
    engine: &MctsEngine<G>,
) -> Option<Value> {
    let mut s = root.clone();
    let mut ids = vec![];
    let mut node = Some(&*engine.root);
    for &m in &r.path[h.len()..] {
        assert!(!s.is_terminal() && s.legal_moves().contains(&m));
        ids.push(s.move_to_idx(m));
        node = hint::<G>(node, m);
        s = s.apply_move(m);
    }
    assert!(!s.is_terminal() && s.current_player() == r.actor);
    let legal = s.legal_moves();
    let raw = r.policy.iter().copied().collect::<HashMap<_, _>>();
    if raw.len() != legal.len()
        || raw.len() != r.policy.len()
        || !legal.iter().all(|m| raw.contains_key(m))
        || !r.value.is_finite()
        || r.value.abs() > 1.000001
    {
        return None;
    }
    let p = legal.iter().map(|m| raw[m]).collect::<Vec<_>>();
    if p.iter().any(|v| !v.is_finite() || *v < 0.) {
        return None;
    }
    let total: f64 = p.iter().map(|&v| f64::from(v)).sum();
    if total <= 0. {
        return None;
    }
    let prior = p
        .iter()
        .map(|&v| (f64::from(v) / total) as f32)
        .collect::<Vec<_>>();
    let mut path = r.path.to_vec();
    let y = mem.facts.get(path.as_slice()).copied();
    let child = legal
        .iter()
        .map(|&m| {
            path.push(m);
            let x = mem.facts.get(path.as_slice()).map(|v| -*v);
            path.pop();
            x
        })
        .collect::<Vec<_>>();
    let support = child
        .iter()
        .map(|&x| y.is_some() && x == y)
        .collect::<Vec<_>>();
    let exact_policy = y.map(|v| {
        assert!(support.iter().any(|&x| x) && child.iter().flatten().all(|&x| x <= v));
        conditional_optimal(&prior, &support)
    });
    let visits = node.filter(|n| n.is_expanded()).map_or(0, |n| {
        n.read_edges()
            .iter()
            .map(|e| e.n.load(Ordering::Relaxed))
            .sum::<u32>()
    });
    Some(
        json!({"suffix":hist_debug(&r.path[h.len()..]),"suffix_ids":ids,"player":r.actor,"x":nn::features(&s),"legal":legal.iter().map(|&m|s.move_to_idx(m)).collect::<Vec<_>>(),"legal_debug":hist_debug(&legal),"raw_policy":r.policy.iter().map(|(m,v)|(format!("{:?}",m),v)).collect::<Vec<_>>(),"empirical":prior,"value_empirical":r.value,"value_exact":y,"child_exact":child,"support":support,"policy_exact":exact_policy,"n_actions":s.num_actions(),"paid_ordinal":r.debit,"iteration":r.iteration,"child_visits":visits}),
    )
}
fn export145<G: GameState>(
    root: &G,
    h: &[G::Move],
    engine: &MctsEngine<G>,
    mem: &Memory<G::Move>,
    facts: &[Fact<G::Move>],
    rs: &[Expansion<G::Move>],
) -> Value {
    let mut exact = vec![];
    let mut ordinary = vec![];
    let mut invalid = 0;
    // All captures are genuine paid first expansions; only selected states exported.
    for r in rs {
        match expansion_row(root, h, r, mem, engine) {
            Some(q) => {
                if q["value_exact"].is_null() {
                    ordinary.push(q)
                } else {
                    exact.push(q)
                }
            }
            None => invalid += 1,
        }
    }
    let exact_n = exact.len();
    let ordinary_n = ordinary.len();
    let old = interior144(root, h, engine, mem, facts);
    let mut order: Vec<usize> = (0..exact.len()).collect();
    // Stratify by known value, then maximize raw label disagreement within class.
    order.sort_by(|&i, &j| {
        let a = &exact[i];
        let b = &exact[j];
        let d = |x: &Value| {
            (x["value_exact"].as_f64().unwrap() - x["value_empirical"].as_f64().unwrap()).abs()
        };
        d(b).total_cmp(&d(a)).then(i.cmp(&j))
    });
    let mut queues = [Vec::new(), Vec::new(), Vec::new()];
    for i in order {
        queues[(exact[i]["value_exact"].as_i64().unwrap() + 1) as usize].push(i);
    }
    let mut selected = vec![];
    while selected.len() < 4 {
        let mut any = false;
        for q in &mut queues {
            if !q.is_empty() && selected.len() < 4 {
                selected.push(q.remove(0));
                any = true
            }
        }
        if !any {
            break;
        }
    }
    let mut pairs = vec![];
    for i in selected {
        if ordinary.is_empty() {
            break;
        }
        let x = &exact[i];
        let depth = x["suffix"].as_array().unwrap().len();
        let actor = x["player"].as_i64().unwrap();
        let j = (0..ordinary.len())
            .min_by_key(|&j| {
                let y = &ordinary[j];
                let d = y["suffix"].as_array().unwrap().len();
                (
                    d.abs_diff(depth),
                    u8::from(y["player"].as_i64().unwrap() != actor),
                    j,
                )
            })
            .unwrap();
        let y = ordinary.remove(j);
        pairs.push(json!({"exact":x,"ordinary":y,"same_depth":x["suffix"].as_array().unwrap().len()==y["suffix"].as_array().unwrap().len()}));
    }
    json!({"pairs":pairs,"captures":rs.len(),"invalid":invalid,"exact_available":exact_n,"ordinary_available":ordinary_n,"exact_without_visits":exact.iter().filter(|q|q["child_visits"]==0).count(),"legacy_visited":old["rows"].as_array().unwrap().len(),"proof_nonterminal":facts.iter().filter(|f|!f.terminal).count()})
}
// Same receipt selection as eager export, without eagerly serializing features and proof support.
fn lazy_order(labels: &[Option<i8>], raw: &[f32]) -> Vec<usize> {
    assert_eq!(labels.len(), raw.len());
    let mut queues = [Vec::new(), Vec::new(), Vec::new()];
    let mut order = (0..labels.len())
        .filter(|&i| labels[i].is_some())
        .collect::<Vec<_>>();
    let err = |i: usize| (f64::from(labels[i].unwrap()) - f64::from(raw[i])).abs();
    order.sort_by(|&i, &j| err(j).total_cmp(&err(i)).then(i.cmp(&j)));
    for i in order {
        queues[(labels[i].unwrap() + 1) as usize].push(i);
    }
    let mut out = Vec::new();
    while out.len() < 4 {
        let mut any = false;
        for q in &mut queues {
            if !q.is_empty() && out.len() < 4 {
                out.push(q.remove(0));
                any = true
            }
        }
        if !any {
            break;
        }
    }
    out
}
fn validate146<G: GameState>(
    root: &G,
    h: &[G::Move],
    r: &Expansion<G::Move>,
    engine: &MctsEngine<G>,
) -> Option<u32> {
    let mut s = root.clone();
    let mut node = Some(&*engine.root);
    for &m in &r.path[h.len()..] {
        assert!(!s.is_terminal() && s.legal_moves().contains(&m));
        node = hint::<G>(node, m);
        s = s.apply_move(m);
    }
    assert!(!s.is_terminal() && s.current_player() == r.actor);
    let legal = s.legal_moves();
    let raw = r.policy.iter().copied().collect::<HashMap<_, _>>();
    if raw.len() != legal.len()
        || raw.len() != r.policy.len()
        || !legal.iter().all(|m| raw.contains_key(m))
        || !r.value.is_finite()
        || r.value.abs() > 1.000001
    {
        return None;
    }
    let mut total = 0f64;
    for m in &legal {
        let v = raw[m];
        if !v.is_finite() || v < 0. {
            return None;
        }
        total += f64::from(v);
    }
    if total <= 0. {
        return None;
    }
    Some(node.filter(|n| n.is_expanded()).map_or(0, |n| {
        n.read_edges()
            .iter()
            .map(|e| e.n.load(Ordering::Relaxed))
            .sum::<u32>()
    }))
}
fn export146<G: GameState>(
    root: &G,
    h: &[G::Move],
    engine: &MctsEngine<G>,
    mem: &Memory<G::Move>,
    facts: &[Fact<G::Move>],
    rs: &[Expansion<G::Move>],
) -> Value {
    let mut labels = vec![None; rs.len()];
    let mut ordinary = vec![];
    let mut invalid = 0;
    let mut exact_n = 0;
    let mut zero = 0;
    for (i, r) in rs.iter().enumerate() {
        let Some(visits) = validate146(root, h, r, engine) else {
            invalid += 1;
            continue;
        };
        labels[i] = mem.facts.get(r.path.as_slice()).copied();
        if labels[i].is_some() {
            exact_n += 1;
            zero += usize::from(visits == 0);
        } else {
            ordinary.push(i)
        }
    }
    let ordinary_n = ordinary.len();
    let order = lazy_order(&labels, &rs.iter().map(|r| r.value).collect::<Vec<_>>());
    let mut pairs = vec![];
    for i in order {
        if ordinary.is_empty() {
            break;
        }
        let depth = rs[i].path.len() - h.len();
        let actor = rs[i].actor;
        let j = (0..ordinary.len())
            .min_by_key(|&j| {
                let q = &rs[ordinary[j]];
                (
                    (q.path.len() - h.len()).abs_diff(depth),
                    u8::from(q.actor != actor),
                    j,
                )
            })
            .unwrap();
        let k = ordinary.remove(j);
        let x = expansion_row(root, h, &rs[i], mem, engine).expect("validated exact receipt");
        let y = expansion_row(root, h, &rs[k], mem, engine).expect("validated ordinary receipt");
        pairs.push(json!({"exact":x,"ordinary":y,"same_depth":rs[i].path.len()==rs[k].path.len()}));
    }
    let old = interior144(root, h, engine, mem, facts);
    json!({"pairs":pairs,"captures":rs.len(),"invalid":invalid,"exact_available":exact_n,"ordinary_available":ordinary_n,"exact_without_visits":zero,"legacy_visited":old["rows"].as_array().unwrap().len(),"proof_nonterminal":facts.iter().filter(|f|!f.terminal).count()})
}
fn export147<G: GameState>(
    root: &G,
    h: &[G::Move],
    engine: &MctsEngine<G>,
    mem: &Memory<G::Move>,
    facts: &[Fact<G::Move>],
    rs: &[Expansion<G::Move>],
) -> Value {
    let mut labels = vec![None; rs.len()];
    let mut ordinary = vec![];
    let mut invalid = 0;
    let mut exact_n = 0;
    let mut zero = 0;
    for (i, r) in rs.iter().enumerate() {
        match r.token.expect("tokenized capture") {
            PolicyToken::Invalid => {
                invalid += 1;
                continue;
            }
            PolicyToken::Valid => {}
        }
        labels[i] = mem.facts.get(r.path.as_slice()).copied();
        if labels[i].is_some() {
            exact_n += 1;
            let mut node = Some(&*engine.root);
            for &m in &r.path[h.len()..] {
                node = hint::<G>(node, m);
            }
            let visits = node.filter(|n| n.is_expanded()).map_or(0, |n| {
                n.read_edges()
                    .iter()
                    .map(|e| e.n.load(Ordering::Relaxed))
                    .sum::<u32>()
            });
            zero += usize::from(visits == 0);
        } else {
            ordinary.push(i)
        }
    }
    let ordinary_n = ordinary.len();
    let order = lazy_order(&labels, &rs.iter().map(|r| r.value).collect::<Vec<_>>());
    let mut pairs = vec![];
    for i in order {
        if ordinary.is_empty() {
            break;
        }
        let depth = rs[i].path.len() - h.len();
        let actor = rs[i].actor;
        let j = (0..ordinary.len())
            .min_by_key(|&j| {
                let q = &rs[ordinary[j]];
                (
                    (q.path.len() - h.len()).abs_diff(depth),
                    u8::from(q.actor != actor),
                    j,
                )
            })
            .unwrap();
        let k = ordinary.remove(j);
        let x = expansion_row(root, h, &rs[i], mem, engine).expect("validated exact receipt");
        let y = expansion_row(root, h, &rs[k], mem, engine).expect("validated ordinary receipt");
        pairs.push(json!({"exact":x,"ordinary":y,"same_depth":rs[i].path.len()==rs[k].path.len()}));
    }
    let old = interior144(root, h, engine, mem, facts);
    json!({"pairs":pairs,"captures":rs.len(),"invalid":invalid,"exact_available":exact_n,"ordinary_available":ordinary_n,"exact_without_visits":zero,"legacy_visited":old["rows"].as_array().unwrap().len(),"proof_nonterminal":facts.iter().filter(|f|!f.terminal).count()})
}
fn compact_row<G: GameState>(
    root: &G,
    h: &[G::Move],
    r: &CompactRow<G::Move>,
    raw: &[(G::Move, f32)],
    mem: &Memory<G::Move>,
    engine: &MctsEngine<G>,
) -> Value {
    let mut path = h.to_vec();
    path.extend_from_slice(&r.suffix);
    let x = Expansion {
        path,
        actor: r.actor,
        value: r.value,
        policy: raw[r.span.clone()].to_vec(),
        debit: r.debit,
        iteration: r.iteration,
        token: Some(r.token),
    };
    expansion_row(root, h, &x, mem, engine).expect("validated compact row")
}
fn borrowed_row<G: GameState>(
    root: &G,
    h: &[G::Move],
    r: &CompactRow<G::Move>,
    raw: &[(G::Move, f32)],
    mem: &Memory<G::Move>,
    engine: &MctsEngine<G>,
) -> Value {
    let mut path = h.to_vec();
    path.extend_from_slice(&r.suffix);
    let x = ExpansionView {
        path: &path,
        actor: r.actor,
        value: r.value,
        policy: &raw[r.span.clone()],
        debit: r.debit,
        iteration: r.iteration,
    };
    expansion_view(root, h, &x, mem, engine).expect("validated borrowed row")
}
fn legacy_count(row: &Value) -> usize {
    row["rows"].as_array().expect("legacy rows").len()
}
fn export148<G: GameState>(
    root: &G,
    h: &[G::Move],
    engine: &MctsEngine<G>,
    mem: &Memory<G::Move>,
    facts: &[Fact<G::Move>],
    c: &CompactCapture<G::Move>,
    borrowed: bool,
    legacy: Option<usize>,
) -> Value {
    let rs = &c.rows;
    let mut labels = vec![None; rs.len()];
    let mut ordinary = vec![];
    let mut invalid = 0;
    let mut exact_n = 0;
    let mut zero = 0;
    let mut path = h.to_vec();
    let mut end = 0;
    for (i, r) in rs.iter().enumerate() {
        assert_eq!(r.span.start, end);
        assert!(r.span.end <= c.raw.len());
        end = r.span.end;
        match r.token {
            PolicyToken::Invalid => {
                assert!(r.span.is_empty());
                invalid += 1;
                continue;
            }
            PolicyToken::Valid => {}
        }
        path.extend_from_slice(&r.suffix);
        labels[i] = mem.facts.get(path.as_slice()).copied();
        path.truncate(h.len());
        if labels[i].is_some() {
            exact_n += 1;
            let mut node = Some(&*engine.root);
            for &m in &r.suffix {
                node = hint::<G>(node, m);
            }
            let visits = node.filter(|n| n.is_expanded()).map_or(0, |n| {
                n.read_edges()
                    .iter()
                    .map(|e| e.n.load(Ordering::Relaxed))
                    .sum::<u32>()
            });
            zero += usize::from(visits == 0);
        } else {
            ordinary.push(i)
        }
    }
    assert_eq!(end, c.raw.len());
    let ordinary_n = ordinary.len();
    let order = lazy_order(&labels, &rs.iter().map(|r| r.value).collect::<Vec<_>>());
    let mut pairs = vec![];
    for i in order {
        if ordinary.is_empty() {
            break;
        }
        let depth = rs[i].suffix.len();
        let actor = rs[i].actor;
        let j = (0..ordinary.len())
            .min_by_key(|&j| {
                let q = &rs[ordinary[j]];
                (
                    q.suffix.len().abs_diff(depth),
                    u8::from(q.actor != actor),
                    j,
                )
            })
            .unwrap();
        let k = ordinary.remove(j);
        let materialize = if borrowed {
            borrowed_row::<G>
        } else {
            compact_row::<G>
        };
        let x = materialize(root, h, &rs[i], &c.raw, mem, engine);
        let y = materialize(root, h, &rs[k], &c.raw, mem, engine);
        pairs.push(
            json!({"exact":x,"ordinary":y,"same_depth":rs[i].suffix.len()==rs[k].suffix.len()}),
        );
    }
    let old = legacy.unwrap_or_else(|| legacy_count(&interior144(root, h, engine, mem, facts)));
    json!({"pairs":pairs,"captures":rs.len(),"invalid":invalid,"exact_available":exact_n,"ordinary_available":ordinary_n,"exact_without_visits":zero,"legacy_visited":old,"proof_nonterminal":facts.iter().filter(|f|!f.terminal).count()})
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
    let time_target = arm.strip_prefix("T:").map(|v| v.parse::<u64>().unwrap());
    let arm = if target.is_some() || time_target.is_some() {
        "B"
    } else {
        arm
    };
    assert!([
        "B", "S", "S_old", "O", "OX", "LX", "TL", "CA", "BV", "DV", "LE", "OS", "M0", "P", "T",
        "R", "M", "F", "J", "V", "E", "N", "H", "A", "AH", "PB", "PF", "P0", "PO", "PT", "PP",
        "PH", "PR"
    ]
    .contains(&arm));
    let fast = matches!(arm, "F" | "J" | "E" | "N" | "H");
    let stop_gate = if arm == "V" { risk_gate() } else { None };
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
    let mut scratch = if matches!(
        arm,
        "N" | "H"
            | "A"
            | "AH"
            | "PB"
            | "PF"
            | "O"
            | "OX"
            | "LX"
            | "TL"
            | "CA"
            | "BV"
            | "DV"
            | "LE"
            | "P0"
            | "PO"
            | "PT"
            | "PP"
            | "PH"
            | "PR"
            | "OS"
            | "M0"
    ) || target.is_some()
        || time_target.is_some()
    {
        Some(Scratch::new(s))
    } else {
        None
    };
    let mut allocations = vec![];
    let mut captures = vec![];
    let mut compact = CompactCapture::new();
    if scratch.is_some() {
        engine.par_ctrl.set_n_threads(1);
        engine.par_ctrl.reset_for_search();
    }

    let mut override_best = None;
    if matches!(arm, "P0" | "PO" | "PT" | "PP" | "PH" | "PR") {
        let mut steps = vec![];
        if witness.is_none() {
            while engine.root.n_total.load(Ordering::Relaxed) < 12.min(cap) {
                iterate141(&engine, scratch.as_mut().unwrap(), None, None);
            }
        }
        let incumbent = witness
            .map(|i| legal[i])
            .unwrap_or_else(|| engine.best_move().expect("prefix move"));
        let bi = legal.iter().position(|m| *m == incumbent).unwrap();
        let calls0 = engine.evaluator_call_count();
        let visits0 = engine.root.n_total.load(Ordering::Relaxed);
        let mut ps = vec![(0u32, None::<f32>); legal.len()];
        let mut choices = vec![];
        for (ei, e) in engine.root.read_edges().iter().enumerate() {
            let i = legal.iter().position(|m| *m == e.mv).unwrap();
            let n = e.n.load(Ordering::Relaxed);
            let q = if n > 0 { Some(e.q()) } else { None };
            ps[i] = (n, q);
            if i != bi && bs[i].1 >= bs[bi].0 && e.child.terminal_value.is_none() {
                let mu = f64::from(n) * f64::from(q.unwrap_or(0.)) / f64::from(n + 2);
                let hi = mu + ((1. - mu * mu).max(0.) / f64::from(n + 3)).sqrt();
                choices.push((ei, i, hi));
            }
        }
        choices.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.1.cmp(&b.1)));
        let challenger = choices.first().map(|a| a.1);
        let edge = choices.first().map(|a| a.0);
        let v0 = f64::from(ps[bi].1.unwrap_or(0.));
        let qmax = ps
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != bi)
            .map(|(_, q)| f64::from(q.1.unwrap_or(0.)))
            .fold(-1., f64::max);
        let gap = v0 - qmax;
        let bucket = if gap <= 0.25 { "near" } else { "far" };
        let chosen = if witness.is_some() {
            "P0".to_owned()
        } else if arm == "PR" {
            let policy = std::env::var("QUARTZ150_ROUTER").unwrap_or_else(|_| "P0:P0".into());
            let (a, b) = policy.split_once(':').expect("near:far");
            let v = if bucket == "near" { a } else { b };
            assert!(["P0", "PO", "PT", "PP", "PH"].contains(&v));
            v.to_owned()
        } else {
            arm.to_owned()
        };
        let before_bounds = bs.clone();
        if matches!(chosen.as_str(), "PP" | "PH") && witness.is_none() {
            let mut opts = vec![bi];
            if let Some(j) = challenger {
                opts.push(j);
            }
            for (j, i) in opts.into_iter().enumerate() {
                if bs[i] != UNKNOWN {
                    continue;
                }
                let m = legal[i];
                let node = hint::<G>(Some(&engine.root), m);
                let mut path = h.to_vec();
                path.push(m);
                let t = advance(s, m, &mut paid);
                let cap0 = if j == 0 && challenger.is_some() {
                    48
                } else {
                    96
                };
                let _ = solve(
                    &t,
                    node,
                    &mut path,
                    mem,
                    &mut events,
                    &mut paid,
                    cap0,
                    4,
                    true,
                    true,
                );
                bs = root_bounds(&legal, h, mem);
                witness = linear_witness(&bs);
                if witness.is_some() {
                    break;
                }
            }
        }
        if witness.is_none()
            && matches!(chosen.as_str(), "PO" | "PT" | "PH")
            && (chosen != "PT" || edge.is_some())
        {
            while engine.evaluator_call_count() < calls0 + 4
                && engine.root.n_total.load(Ordering::Relaxed) < cap.min(visits0 + 32)
            {
                let old = engine.evaluator_call_count();
                let actual = iterate141(
                    &engine,
                    scratch.as_mut().unwrap(),
                    if chosen == "PT" { edge } else { None },
                    None,
                );
                let debit = engine.evaluator_call_count() - old;
                assert!(debit <= 1);
                steps.push(json!({"edge":actual,"debit":debit}));
            }
        }
        if witness.is_none() && matches!(chosen.as_str(), "PP" | "PH") {
            let native = engine.best_move().expect("prefix/continuation");
            let k = legal.iter().position(|m| *m == native).unwrap();
            let j = (0..legal.len())
                .max_by_key(|&j| (bs[j].0, std::cmp::Reverse(j)))
                .unwrap();
            if bs[k].1 < bs[j].0 {
                override_best = Some(legal[j]);
            }
        }
        assert!(engine.evaluator_call_count() <= calls0 + 4 && paid.nodes <= 96);
        purchase = json!({"contract":"resource150_v1","requested":arm,"chosen":chosen,"bucket":bucket,"gap":gap,"prefix_calls":calls0,"prefix_visits":visits0,"prefix_best":bi,"prefix_stats":ps,"prefix_bounds":before_bounds,"challenger":challenger,"forced_edge":edge,"steps":steps,"override":override_best.map(|m|s.move_to_idx(m)),"new_calls":engine.evaluator_call_count()-calls0});
        stop = if witness.is_some() {
            "resource_certificate"
        } else {
            "resource_stop"
        };
        prefix.push(
            json!({"at":visits0,"evals":calls0,"bounds":before_bounds,"certificate":None::<usize>}),
        );
    } else if witness.is_none() && target.is_some() {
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
    } else if witness.is_none() && time_target.is_some() {
        let wanted = time_target.unwrap();
        while (start.elapsed().as_nanos() as u64) < wanted
            && engine.root.n_total.load(Ordering::Relaxed) < cap
        {
            iterate141(&engine, scratch.as_mut().unwrap(), None, None);
        }
        stop = if engine.root.n_total.load(Ordering::Relaxed) >= cap {
            "time_visit_cap"
        } else {
            "time_budget"
        };
    } else if witness.is_none() {
        let mut slots = vec![4.min(cap), 12.min(cap), 32.min(cap), cap];
        slots.sort_unstable();
        slots.dedup();
        for at in slots {
            if matches!(
                arm,
                "O" | "OX" | "LX" | "TL" | "CA" | "BV" | "DV" | "LE" | "OS" | "M0"
            ) {
                let mut o = Observer {
                    root: s,
                    history: h,
                    mem,
                    events: &mut events,
                    work: &mut obs,
                    stream: matches!(arm, "OS" | "OX" | "LX" | "TL" | "CA" | "BV" | "DV" | "LE"),
                    tokenized: arm == "TL",
                    compact: if matches!(arm, "CA" | "BV" | "DV" | "LE") {
                        Some(&mut compact)
                    } else {
                        None
                    },
                    capture: if matches!(arm, "OX" | "LX" | "TL") {
                        Some(&mut captures)
                    } else {
                        None
                    },
                };
                while engine.root.n_total.load(Ordering::Relaxed) < at {
                    iterate143(
                        &engine,
                        scratch.as_mut().unwrap(),
                        None,
                        None,
                        if arm == "M0" { None } else { Some(&mut o) },
                    );
                }
                bs = root_bounds(&legal, h, mem);
            } else if matches!(arm, "N" | "H") {
                while engine.root.n_total.load(Ordering::Relaxed) < at {
                    iterate141(&engine, scratch.as_mut().unwrap(), None, frontier.as_mut());
                }
            } else if matches!(arm, "PB" | "PF") && at >= 32 {
                if engine.root.n_total.load(Ordering::Relaxed) == 12 {
                    let (choice, mut r) = allocation(&engine, 4, None, 0.);
                    let prior_calls = engine.evaluator_call_count();
                    r["prefix_calls"] = json!(prior_calls);
                    r["prefix_visits"] = json!(12);
                    let chosen = choice.or_else(|| {
                        engine
                            .root
                            .read_edges()
                            .iter()
                            .enumerate()
                            .filter(|(_, e)| e.child.terminal_value.is_none())
                            .max_by_key(|(_, e)| e.n.load(Ordering::Relaxed))
                            .map(|(i, _)| i)
                    });
                    r["intervention"] = json!(chosen);
                    let mut actual = vec![];
                    let mut debit = vec![];
                    for _ in 0..4 {
                        let before = engine.evaluator_call_count();
                        actual.push(iterate141(
                            &engine,
                            scratch.as_mut().unwrap(),
                            if arm == "PF" { chosen } else { None },
                            None,
                        ));
                        debit.push(engine.evaluator_call_count() - before);
                    }
                    r["actual_steps"] = json!(actual);
                    r["debits"] = json!(debit);
                    allocations.push(r);
                }
                engine.run(&mut FixedIterations::new(at));
            } else if matches!(arm, "A" | "AH") && at >= 32 {
                if engine.root.n_total.load(Ordering::Relaxed) == 12 {
                    let mut last = None;
                    for step in 0..8 {
                        let fee = if arm == "AH" { 0.02 } else { 0. };
                        let (choice, mut receipt) = allocation(&engine, 8 - step, last, fee);
                        let t = engine.root.n_total.load(Ordering::Relaxed);
                        receipt["t"] = json!(t);
                        if let Some(i) = choice {
                            let paid = engine.evaluator_call_count();
                            let actual =
                                iterate141(&engine, scratch.as_mut().unwrap(), Some(i), None);
                            receipt["actual"] = json!(actual);
                            receipt["debit"] = json!(engine.evaluator_call_count() - paid);
                            last = Some(i);
                            allocations.push(receipt);
                        } else {
                            receipt["actual"] = Value::Null;
                            receipt["debit"] = json!(0);
                            allocations.push(receipt);
                            break;
                        }
                    }
                }
                engine.run(&mut FixedIterations::new(at));
            } else {
                engine.run(&mut FixedIterations::new(at));
            }
            let visits = engine.root.n_total.load(Ordering::Relaxed);
            assert_eq!(visits, at);
            let ec = engine.evaluator_call_count();
            let mut scan = !matches!(
                arm,
                "B" | "V"
                    | "A"
                    | "AH"
                    | "PB"
                    | "PF"
                    | "S"
                    | "O"
                    | "OX"
                    | "LX"
                    | "TL"
                    | "CA"
                    | "BV"
                    | "DV"
                    | "LE"
                    | "OS"
                    | "M0"
            );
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
            if matches!(
                arm,
                "B" | "V"
                    | "A"
                    | "AH"
                    | "PB"
                    | "PF"
                    | "S"
                    | "O"
                    | "OX"
                    | "LX"
                    | "TL"
                    | "CA"
                    | "BV"
                    | "DV"
                    | "LE"
                    | "OS"
                    | "M0"
            ) {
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
                let r = if matches!(at, 12 | 32) && at < cap {
                    Some(residual(&engine, m, at, cap, ec))
                } else {
                    None
                };
                metaprefix.push(json!({"risk143":r,"at":at,"best":s.move_to_idx(m),"best_debug":format!("{:?}",m),"share":share,"n":chosen_n,"total_n":n,"evals":ec,
                    "thread_cpu_ns":thread_ns().saturating_sub(cpu),"wall_ns":start.elapsed().as_nanos() as u64}));
                if arm == "V"
                    && stop_gate.is_some_and(|(t, p, e)| {
                        t == at
                            && at < cap
                            && r.as_ref().is_some_and(|r| {
                                r["price"].as_f64().unwrap() <= p
                                    && r["risk"].as_f64().unwrap() <= e
                            })
                    })
                {
                    stop = "risk_halt";
                    break;
                }
            }
        }
    }
    // S observes the completed ordinary trace once. Neither S nor O changes the chosen action.
    if arm == "S" && witness.is_none() {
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
            true,
        );
    }
    let teacher_witness = linear_witness(&bs).map(|i| s.move_to_idx(legal[i]));
    let best = witness
        .map(|i| legal[i])
        .or(override_best)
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
    let ast = Instant::now();
    let ac = thread_ns();
    let audited = verify_facts(s, h, audit_before, &events, &legal, &bs, witness);
    let audit_wall = ast.elapsed().as_nanos() as u64;
    let audit_cpu = thread_ns().saturating_sub(ac);
    assert_eq!(audited, total);
    let exst = Instant::now();
    let excpu = thread_ns();
    let interior = if matches!(arm, "OX" | "LX" | "TL" | "CA" | "BV" | "DV") {
        Some(interior144(s, h, &engine, mem, &events))
    } else {
        None
    };
    let legacy_lean = if arm == "LE" {
        Some(interior_impl150(s, h, &engine, mem, &events, false))
    } else {
        None
    };
    let expansion145 = match arm {
        "LE" => Some(export148(
            s,
            h,
            &engine,
            mem,
            &events,
            &compact,
            true,
            Some(legacy_lean.as_ref().unwrap()["count"].as_u64().unwrap() as usize),
        )),

        "OX" => Some(export145(s, h, &engine, mem, &events, &captures)),
        "LX" => Some(export146(s, h, &engine, mem, &events, &captures)),
        "TL" => Some(export147(s, h, &engine, mem, &events, &captures)),
        "CA" => Some(export148(
            s, h, &engine, mem, &events, &compact, false, None,
        )),
        "BV" => Some(export148(s, h, &engine, mem, &events, &compact, true, None)),
        "DV" => Some(export148(
            s,
            h,
            &engine,
            mem,
            &events,
            &compact,
            true,
            Some(legacy_count(interior.as_ref().unwrap())),
        )),
        _ => None,
    };
    let export_wall = exst.elapsed().as_nanos() as u64;
    let export_cpu = thread_ns().saturating_sub(excpu);
    let zst = Instant::now();
    let zcpu = thread_ns();
    let encoded_bytes = expansion145
        .as_ref()
        .map_or(0, |r| serde_json::to_vec(r).unwrap().len());
    let encoding_wall = zst.elapsed().as_nanos() as u64;
    let encoding_cpu = thread_ns().saturating_sub(zcpu);
    let capture_payload = captures
        .iter()
        .map(|r| {
            r.path.capacity() * std::mem::size_of::<G::Move>()
                + r.policy.capacity() * std::mem::size_of::<(G::Move, f32)>()
        })
        .sum::<usize>();
    let capture_owned_bytes = capture_payload
        + captures.capacity() * std::mem::size_of::<Expansion<G::Move>>()
        + compact.rows.capacity() * std::mem::size_of::<CompactRow<G::Move>>()
        + compact.raw.capacity() * std::mem::size_of::<(G::Move, f32)>();
    let capture_payload = if matches!(arm, "CA" | "BV" | "DV" | "LE") {
        compact.raw.capacity() * std::mem::size_of::<(G::Move, f32)>()
    } else {
        capture_payload
    };
    assert_eq!(calls, engine.evaluator_call_count());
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
    let bounds = bs.iter().map(|b| (b.0, b.1)).collect::<Vec<_>>();
    let strict = strict_transfer(&empirical, &bounds, false);
    let inclusive = strict_transfer(&empirical, &bounds, true);
    let lv = bs.iter().map(|b| b.0).max().unwrap() as f32;
    let uv = bs.iter().map(|b| b.1).max().unwrap() as f32;
    let mut receipt = json!({"arm":if target.is_some(){"K"}else if time_target.is_some(){"T"}else{arm},"interior144":interior,"expansion145":expansion145,"encoding_cpu_ns":encoding_cpu,"encoding_wall_ns":encoding_wall,"encoded_bytes":encoded_bytes,"capture_payload_bytes":capture_payload,"capture_owned_bytes":capture_owned_bytes,"export_wall_ns":export_wall,"export_cpu_ns":export_cpu,"time_target143":time_target,"teacher_witness143":teacher_witness,"strict143":strict,"inclusive143":inclusive,"project143":value.clamp(lv,uv),"audit_wall_ns":audit_wall,"audit_cpu_ns":audit_cpu,"stop_gate143":stop_gate,"target142":target,"matched142":target.map(|t|calls==t),"cap":cap,"evals":calls,"visits":visits,"best":ids[best_i],"best_index":best_i,"legal":ids,
        "best_debug":format!("{:?}",best),"legal_debug":legal.iter().map(|m|format!("{:?}",m)).collect::<Vec<_>>(),
        "bounds":bs,"certificate":cert,"stop":stop,"guard":guard,"observed":obs,"paid":paid,"purchase":purchase,"prefix":prefix,
        "memory_before":before,"memory_removed":removed,"memory_after":total,"new_facts":events.len(),"fact_audit":audited,
        "facts":events.iter().map(|f|json!({"suffix":f.path[h.len()..].iter().map(|m|format!("{:?}",m)).collect::<Vec<_>>(),"v":f.value,"terminal":f.terminal})).collect::<Vec<_>>(),
        "wall_ns":wall,"thread_cpu_ns":cpu,"counts":ns,"empirical":empirical,"empirical_value":value,"q_est":qs,"meta140":metaprefix,"stop_gate140":Value::Null,"hint140":{"checks":hint_checks,"reads":hint_reads,"skips":skipped_scans},"frontier141":frontier.as_ref().map(|f|f.receipt()),"allocation141":allocations});
    if arm == "LE" {
        receipt["schema150"] = json!("lean_expansion_v1");
        receipt["legacy_count150"] = legacy_lean.as_ref().unwrap()["count"].clone();
        receipt["legacy_summary150"] = legacy_lean.unwrap();
    }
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
static CYCLE150: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
fn new_cycle() -> bool {
    CYCLE150.load(Ordering::Relaxed)
}
pub(crate) fn cli150(args: &[String]) {
    CYCLE150.store(true, Ordering::Relaxed);
    cli(args)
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
    let seeds: Vec<u64> = if new_cycle() {
        match split {
            "train" => (1501000..1501048).collect(),
            "calibration" => (1502000..1502016).collect(),
            "acceptance" => (1502500..1502516).collect(),
            "test" | "neural" => (1503000..1503016).collect(),
            "arena" => vec![1504000, 1504001],
            "arena_native" => vec![1505000, 1505001],
            "profile" => (1508000..1508004).collect(),
            "probe_cal" => (1508500..1508596).collect(),
            "probe_accept" => (1508600..1508648).collect(),
            "probe_test" | "probe_route" => (1508700..1508796).collect(),
            _ => panic!("bad150 split"),
        }
    } else {
        match split {
            "train" => (1491000..1491064).collect(),
            "calibration" | "cal_small" => (1492000..1492024).collect(),
            "acceptance" => (1492500..1492524).collect(),
            "test" | "test_small" | "neural" => (1493000..1493024).collect(),
            "arena" => vec![1494000, 1494001],
            "arena_native" => {
                if name == "rapfi15" {
                    (1495000..1495012).collect()
                } else {
                    vec![1495000, 1495001]
                }
            }
            "arena_small" => vec![1496000, 1496001],
            "profile" => (1498000..1498004).collect(),
            "probe" => (1498500..1498596).collect(),
            _ => panic!("bad split"),
        }
    };
    // Origin151 optional fresh post-training panel; absent env preserves old seed lists.
    let seeds = match std::env::var("QUARTZ151_ARENA_SEEDS") {
        Ok(raw) => {
            assert_eq!(split, "arena", "QUARTZ151_ARENA_SEEDS is arena-only");
            let supplied: Vec<u64> = raw.split(',').map(|x| {
                assert!(!x.trim().is_empty(), "empty arena seed");
                x.trim().parse().expect("arena seed must be u64")
            }).collect();
            assert!(!supplied.is_empty() && supplied.len() <= 128, "arena seed count must be1..128");
            let unique: HashSet<_> = supplied.iter().copied().collect();
            assert_eq!(unique.len(), supplied.len(), "duplicate arena seeds");
            supplied
        }
        Err(std::env::VarError::NotPresent) => seeds,
        Err(e) => panic!("invalid arena seed environment: {e}"),
    };
    let networks = if matches!(split, "neural" | "arena") {
        let d = std::path::Path::new(model_dir.unwrap());
        Some([
            nn::SmallNet::load(&d.join("B.bin"), initial.num_actions()),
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
                max_depth: 16,
                draw_value: 0.,
                seed: Some(14411),
            }),
            Arc::new(ShortRollout {
                max_depth: 32,
                draw_value: 0.,
                seed: Some(14412),
            }),
        ]
    };
    for (ix, seed) in seeds.into_iter().enumerate() {
        let nply = if new_cycle() && split.starts_with("probe_") {
            match name {
                "tictactoe" => [2, 3, 4, 5, 6][ix % 5],
                "hex5" => [19, 20, 21][ix % 3],
                "gravity_connect4" => [28, 29, 30, 32][ix % 4],
                _ => plies(name, ix),
            }
        } else if split == "probe" {
            match name {
                "tictactoe" => [3, 4, 5, 6, 7][ix % 5],
                "hex5" => [19, 20, 21][ix % 3],
                "gravity_connect4" => [28, 30, 32][ix % 3],
                _ => plies(name, ix),
            }
        } else if split == "arena_native" && name == "rapfi15" {
            [4, 16, 32][ix % 3]
        } else {
            plies(name, ix)
        };
        let (mut s, mut h, mut ids) = play(&initial, seed, nply);
        if split == "profile" {
            let arm = std::env::var(if new_cycle() {
                "QUARTZ150_PROFILE_ARM"
            } else {
                "QUARTZ149_PROFILE_ARM"
            })
            .unwrap();
            assert!(if new_cycle() {
                ["DV", "LE"].contains(&arm.as_str())
            } else {
                ["CA", "BV", "DV"].contains(&arm.as_str())
            });
            let (_, q) = timed(
                &s,
                &h,
                &eval,
                prepare,
                child,
                &arm,
                256,
                seed,
                &mut Memory::default(),
            );
            println!(
                "{}",
                json!({"type":"profile","lane":name,"family":seed,"history":ids,"receipt":q})
            );
            continue;
        }
        if new_cycle() && split.starts_with("probe_") {
            let mut arms = serde_json::Map::new();
            let keys = if split == "probe_route" {
                vec!["PR"]
            } else {
                vec!["P0", "PO", "PT", "PP", "PH"]
            };
            for a in keys {
                let (_, r) = timed(
                    &s,
                    &h,
                    &eval,
                    prepare,
                    child,
                    a,
                    44,
                    seed,
                    &mut Memory::default(),
                );
                arms.insert(a.into(), r);
            }
            println!(
                "{}",
                json!({"type":"probe150","lane":name,"family":seed,"history":ids,"history_debug":hist_debug(&h),"legal":s.legal_moves().iter().map(|&m|s.move_to_idx(m)).collect::<Vec<_>>(),"x":nn::features(&s),"player":s.current_player(),"n_actions":s.num_actions(),"arms":arms})
            );
            continue;
        }
        if split == "probe" {
            let b = timed(
                &s,
                &h,
                &eval,
                prepare,
                child,
                "PB",
                32,
                seed,
                &mut Memory::default(),
            )
            .1;
            let f = timed(
                &s,
                &h,
                &eval,
                prepare,
                child,
                "PF",
                32,
                seed,
                &mut Memory::default(),
            )
            .1;
            println!(
                "{}",
                json!({"lane":name,"family":seed,"history":ids,"history_debug":hist_debug(&h),"legal":b["legal"],"x":nn::features(&s),"player":s.current_player(),"n_actions":s.num_actions(),"PB":b,"PF":f})
            );
            continue;
        }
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
        if new_cycle() && matches!(split, "train" | "calibration" | "acceptance" | "test") {
            let (_, b) = timed(
                &s,
                &h,
                &eval,
                prepare,
                child,
                "B",
                64,
                seed,
                &mut Memory::default(),
            );
            let mut teachers = serde_json::Map::new();
            teachers.insert("B".into(), b.clone());
            for arm in ["DV", "LE"] {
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
                teachers.insert(arm.into(), r);
            }
            let reference = if split != "train" {
                Some(
                    timed(
                        &s,
                        &h,
                        &refs[0],
                        prepare,
                        child,
                        "B",
                        256,
                        seed ^ 0x143333,
                        &mut Memory::default(),
                    )
                    .1,
                )
            } else {
                None
            };
            let mut pairs = vec![];
            if split == "test" {
                let mut order = vec!["DV", "LE"];
                order.shuffle(&mut StdRng::seed_from_u64(seed ^ 150));
                for rep in 0..2 {
                    let mut a = serde_json::Map::new();
                    for &arm in &order {
                        a.insert(
                            arm.into(),
                            timed(
                                &s,
                                &h,
                                &eval,
                                prepare,
                                child,
                                arm,
                                64,
                                seed,
                                &mut Memory::default(),
                            )
                            .1,
                        );
                    }
                    pairs.push(json!({"repeat":rep,"order":order,"arms":a}));
                    order.reverse();
                }
            }
            println!(
                "{}",
                json!({"type":"sample150","lane":name,"split":split,"family":seed,"history":ids,"history_debug":hist_debug(&h),"player":s.current_player(),"n_actions":s.num_actions(),"x":nn::features(&s),"legal":b["legal"],"legal_debug":b["legal_debug"],"B":b,"teachers143":teachers,"reference":reference,"pairs143":pairs,"trajectory142":trajectory,"eval_identity":if name=="rapfi15"{"rapfi_locked_nnue"}else{"ShortRollout6_seed139"}})
            );
        } else if matches!(
            split,
            "train" | "calibration" | "acceptance" | "test" | "cal_small" | "test_small"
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
            let mut teachers = serde_json::Map::new();
            teachers.insert("B".into(), b.clone());
            for arm in ["OS", "OX", "LX", "TL", "CA", "DV", "M0"] {
                let (_, q) = timed(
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
                teachers.insert(arm.into(), q);
            }
            let mut extra = serde_json::Map::new();
            let mut pairs = vec![];
            let mut labels = vec![];
            let reference = if split != "train" {
                let rf = timed(
                    &s,
                    &h,
                    &refs[0],
                    prepare,
                    child,
                    "B",
                    256,
                    seed ^ 0x143333,
                    &mut Memory::default(),
                )
                .1;
                if matches!(split, "calibration" | "test") {
                    for (arm, control) in [("A", "C"), ("AH", "CH")] {
                        let x = timed(
                            &s,
                            &h,
                            &eval,
                            prepare,
                            child,
                            arm,
                            64,
                            seed,
                            &mut Memory::default(),
                        )
                        .1;
                        let d = x["evals"].as_u64().unwrap();
                        let y = timed(
                            &s,
                            &h,
                            &eval,
                            prepare,
                            child,
                            &format!("K:{d}"),
                            512,
                            seed,
                            &mut Memory::default(),
                        )
                        .1;
                        extra.insert(arm.into(), x);
                        extra.insert(control.into(), y);
                    }
                }
                if split == "test" {
                    let config = std::env::var("QUARTZ149_ALLOC").unwrap_or_else(|_| "B:B".into());
                    let (small, large) = config.split_once(':').expect("small:large");
                    assert!(["B", "A", "AH"].contains(&small) && ["B", "A", "AH"].contains(&large));
                    let chosen = if s.legal_moves().len() <= 32 {
                        small
                    } else {
                        large
                    };
                    let x = timed(
                        &s,
                        &h,
                        &eval,
                        prepare,
                        child,
                        chosen,
                        64,
                        seed,
                        &mut Memory::default(),
                    )
                    .1;
                    let d = x["evals"].as_u64().unwrap();
                    let cc = if chosen == "B" {
                        "B".to_string()
                    } else {
                        format!("K:{d}")
                    };
                    let y = timed(
                        &s,
                        &h,
                        &eval,
                        prepare,
                        child,
                        &cc,
                        if chosen == "B" { 64 } else { 512 },
                        seed,
                        &mut Memory::default(),
                    )
                    .1;
                    extra.insert("AC".into(), x);
                    extra.insert("CC".into(), y);
                    for (name, cap) in [("F12", 12), ("F32", 32)] {
                        extra.insert(
                            name.into(),
                            timed(
                                &s,
                                &h,
                                &eval,
                                prepare,
                                child,
                                "B",
                                cap,
                                seed,
                                &mut Memory::default(),
                            )
                            .1,
                        );
                    }
                    let mut order = vec!["OS", "CA", "BV", "DV"];
                    order.shuffle(&mut StdRng::seed_from_u64(seed ^ 143));
                    for rep in 0..2 {
                        let mut rr = serde_json::Map::new();
                        for &arm in &order {
                            rr.insert(
                                arm.into(),
                                timed(
                                    &s,
                                    &h,
                                    &eval,
                                    prepare,
                                    child,
                                    arm,
                                    64,
                                    seed,
                                    &mut Memory::default(),
                                )
                                .1,
                            );
                        }
                        pairs.push(json!({"repeat":rep,"order":order,"arms":rr}));
                        order.reverse();
                    }
                }
                if matches!(split, "acceptance" | "test") {
                    extra.insert(
                        "V".into(),
                        timed(
                            &s,
                            &h,
                            &eval,
                            prepare,
                            child,
                            "V",
                            64,
                            seed,
                            &mut Memory::default(),
                        )
                        .1,
                    );
                }
                let legal = s.legal_moves();
                let mut ix = std::collections::BTreeSet::new();
                for r in [&b, &rf] {
                    ix.insert(r["best_index"].as_u64().unwrap() as usize);
                }
                for r in extra.values() {
                    ix.insert(r["best_index"].as_u64().unwrap() as usize);
                }
                for pr in b["meta140"].as_array().unwrap() {
                    if pr["risk143"].is_object() {
                        let i = b["legal_debug"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .position(|v| v == &pr["best_debug"])
                            .unwrap();
                        ix.insert(i);
                    }
                }
                for i in ix {
                    labels.push(decision_ref(&s, &h, &refs, prepare, child, &legal, i, seed));
                }
                Some(rf)
            } else {
                None
            };
            println!(
                "{}",
                json!({"type":"sample","lane":name,"split":split,"family":seed,"history":ids,"history_debug":hist_debug(&h),"player":s.current_player(),"n_actions":s.num_actions(),"x":nn::features(&s),"legal":b["legal"],"legal_debug":b["legal_debug"],"B":b,"teachers143":teachers,"reference":reference,"extra":extra,"pairs143":pairs,"decision143":labels,"trajectory142":trajectory,"eval_identity":if name=="rapfi15"{"rapfi_locked_nnue"}else{"ShortRollout6_seed139"}})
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
fn balanced_ttt(path: &str) {
    let hs: Vec<Vec<usize>> =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let ev: Arc<dyn Evaluator<TicTacToe>> = Arc::new(ShortRollout {
        max_depth: 6,
        draw_value: 0.,
        seed: Some(139),
    });
    for (i, ids) in hs.into_iter().enumerate() {
        let mut s = TicTacToe::initial();
        let mut h = vec![];
        for id in &ids {
            assert!(!s.is_terminal());
            let m = s
                .legal_moves()
                .into_iter()
                .find(|&m| s.move_to_idx(m) == *id)
                .unwrap();
            h.push(m);
            s = s.apply_move(m);
        }
        assert!(!s.is_terminal());
        let (_, q) = timed(
            &s,
            &h,
            &ev,
            &|| {},
            &|| 0,
            "B",
            64,
            (if new_cycle() { 1509000 } else { 1499000 }) + i as u64,
            &mut Memory::default(),
        );
        println!(
            "{}",
            json!({"history":ids,"history_debug":hist_debug(&h),"player":s.current_player(),"x":nn::features(&s),"legal":q["legal"],"receipt":q})
        );
    }
}
pub(crate) fn cli(args: &[String]) {
    assert!(
        args.len() == 2 || args.len() == 3,
        "--hetero149 LANE SPLIT [MODEL_DIR]"
    );
    let name = args[0].as_str();
    let split = args[1].as_str();
    let dir = args.get(2).map(String::as_str);
    if name == "tictactoe" && split == "balanced" {
        balanced_ttt(dir.unwrap());
        return;
    }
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
    fn hetero150_resource_contract() {
        let ev: Arc<dyn Evaluator<TicTacToe>> = Arc::new(ShortRollout {
            max_depth: 6,
            draw_value: 0.,
            seed: Some(139),
        });
        for h in [[4, 0], [0, 4], [1, 4], [4, 8]] {
            let s = TicTacToe::initial().apply_move(h[0]).apply_move(h[1]);
            let (_, b) = search(&s, &h, &ev, &|| {}, "P0", 44, 150, &mut Memory::default());
            for a in ["PO", "PT", "PP", "PH"] {
                let (_, q) = search(&s, &h, &ev, &|| {}, a, 44, 150, &mut Memory::default());
                for k in [
                    "prefix_calls",
                    "prefix_visits",
                    "prefix_best",
                    "prefix_stats",
                    "prefix_bounds",
                    "bucket",
                    "challenger",
                ] {
                    assert_eq!(b["purchase"][k], q["purchase"][k], "{a} {k}");
                }
                assert!(q["evals"].as_u64().unwrap() <= b["evals"].as_u64().unwrap() + 4);
                assert!(q["paid"]["nodes"].as_u64().unwrap() <= 96);
            }
        }
    }
    #[test]
    fn hetero150_lean_contract() {
        let ev: Arc<dyn Evaluator<TicTacToe>> = Arc::new(ShortRollout {
            max_depth: 6,
            draw_value: 0.,
            seed: Some(139),
        });
        let h = [4, 0];
        let s = TicTacToe::initial().apply_move(h[0]).apply_move(h[1]);
        let (_, d) = search(&s, &h, &ev, &|| {}, "DV", 256, 150, &mut Memory::default());
        let (_, l) = search(&s, &h, &ev, &|| {}, "LE", 256, 150, &mut Memory::default());
        assert_eq!(d["expansion145"], l["expansion145"]);
        assert_eq!(d["facts"], l["facts"]);
        assert!(l["interior144"].is_null());
        assert_eq!(l["schema150"], "lean_expansion_v1");
        assert_eq!(
            l["legacy_count150"],
            d["interior144"]["rows"].as_array().unwrap().len()
        );
    }
    #[test]
    fn hetero149_legacy_count() {
        let q = json!({"rows":[{"a":1},{"a":2}],"examined":3});
        assert_eq!(legacy_count(&q), 2);
        assert_eq!(legacy_count(&json!({"rows":[]})), 0);
    }
    #[test]
    fn hetero149_borrowed_parity() {
        let ev: Arc<dyn Evaluator<TicTacToe>> = Arc::new(ShortRollout {
            max_depth: 6,
            draw_value: 0.,
            seed: Some(139),
        });
        let mut n = 0;
        for h in [[4, 0], [0, 4], [1, 4], [4, 8]] {
            let s = TicTacToe::initial().apply_move(h[0]).apply_move(h[1]);
            let (_, ca) = search(&s, &h, &ev, &|| {}, "CA", 256, 149, &mut Memory::default());
            for a in ["BV", "DV"] {
                let (_, t) = search(&s, &h, &ev, &|| {}, a, 256, 149, &mut Memory::default());
                for k in [
                    "best_debug",
                    "counts",
                    "q_est",
                    "evals",
                    "visits",
                    "facts",
                    "bounds",
                    "expansion145",
                    "interior144",
                    "encoded_bytes",
                ] {
                    assert_eq!(ca[k], t[k], "{a}:{k}");
                }
                n += t["expansion145"]["pairs"].as_array().unwrap().len();
            }
        }
        assert!(n > 0);
    }
    #[test]
    fn hetero149_span() {
        let mut p = vec![];
        let a = push_span(&mut p, &[(3, 0.25), (1, 0.75)]);
        let b = push_span(&mut p, &[(2, 1.)]);
        assert_eq!(a, 0..2);
        assert_eq!(b, 2..3);
        assert_eq!(&p[a], &[(3, 0.25), (1, 0.75)]);
        assert_eq!(&p[b], &[(2, 1.)]);
    }
    #[test]
    fn hetero149_compact_parity() {
        let ev: Arc<dyn Evaluator<TicTacToe>> = Arc::new(ShortRollout {
            max_depth: 6,
            draw_value: 0.,
            seed: Some(139),
        });
        let mut n = 0;
        for h in [[4, 0], [0, 4], [1, 4], [4, 8]] {
            let s = TicTacToe::initial().apply_move(h[0]).apply_move(h[1]);
            let (_, o) = search(&s, &h, &ev, &|| {}, "TL", 256, 148, &mut Memory::default());
            let (_, t) = search(&s, &h, &ev, &|| {}, "CA", 256, 148, &mut Memory::default());
            for k in [
                "best_debug",
                "counts",
                "q_est",
                "evals",
                "visits",
                "facts",
                "bounds",
                "expansion145",
                "interior144",
                "encoded_bytes",
            ] {
                assert_eq!(o[k], t[k], "{k}");
            }
            n += t["expansion145"]["pairs"].as_array().unwrap().len();
        }
        assert!(n > 0);
    }
    #[test]
    fn hetero149_validation_token() {
        assert!(policy_valid(&[1, 2], 0.5, &[(2, 0.3), (1, 0.7)]));
        assert!(!policy_valid(&[1, 2], 0.5, &[(1, 0.3), (1, 0.7)]));
        assert!(!policy_valid(&[1, 2], f32::NAN, &[(1, 0.3), (2, 0.7)]));
        assert!(!policy_valid(&[1, 2], 0., &[(1, 0.), (2, 0.)]));
    }
    #[test]
    fn hetero149_token_parity() {
        let ev: Arc<dyn Evaluator<TicTacToe>> = Arc::new(ShortRollout {
            max_depth: 6,
            draw_value: 0.,
            seed: Some(139),
        });
        let mut n = 0;
        for h in [[4, 0], [0, 4], [1, 4], [4, 8]] {
            let s = TicTacToe::initial().apply_move(h[0]).apply_move(h[1]);
            let (_, o) = search(&s, &h, &ev, &|| {}, "LX", 256, 147, &mut Memory::default());
            let (_, t) = search(&s, &h, &ev, &|| {}, "TL", 256, 147, &mut Memory::default());
            for k in [
                "best_debug",
                "counts",
                "q_est",
                "evals",
                "visits",
                "facts",
                "bounds",
                "expansion145",
                "interior144",
                "encoded_bytes",
            ] {
                assert_eq!(o[k], t[k], "{k}");
            }
            n += t["expansion145"]["pairs"].as_array().unwrap().len();
        }
        assert!(n > 0);
    }
    #[test]
    fn hetero149_lazy_order() {
        assert_eq!(
            lazy_order(
                &[Some(1), None, Some(-1), Some(1), Some(0)],
                &[0., 0., 1., -1., 0.]
            ),
            vec![2, 4, 3, 0]
        );
    }
    #[test]
    fn hetero149_lazy_parity() {
        let ev: Arc<dyn Evaluator<TicTacToe>> = Arc::new(ShortRollout {
            max_depth: 6,
            draw_value: 0.,
            seed: Some(139),
        });
        let mut n = 0;
        for h in [[4, 0], [0, 4], [1, 4], [4, 8]] {
            let s = TicTacToe::initial().apply_move(h[0]).apply_move(h[1]);
            let (_, o) = search(&s, &h, &ev, &|| {}, "OX", 64, 146, &mut Memory::default());
            let (_, x) = search(&s, &h, &ev, &|| {}, "LX", 64, 146, &mut Memory::default());
            for k in [
                "best_debug",
                "counts",
                "q_est",
                "evals",
                "visits",
                "empirical_value",
                "facts",
                "bounds",
                "expansion145",
                "interior144",
                "encoded_bytes",
            ] {
                assert_eq!(o[k], x[k], "{k}");
            }
            n += x["expansion145"]["pairs"].as_array().unwrap().len();
        }
        assert!(n > 0);
    }
    #[test]
    fn hetero149_feedback() {
        assert!((bellman(1., 1., 0.4, 1, 0.01) - 0.4).abs() < 1e-12);
        assert!(bellman(1., 1., 0.4, 4, 0.01) > 0.4);
    }
    #[test]
    fn hetero149_capture_parity() {
        let ev: Arc<dyn Evaluator<TicTacToe>> = Arc::new(ShortRollout {
            max_depth: 6,
            draw_value: 0.,
            seed: Some(139),
        });
        let mut n = 0;
        let mut z = 0;
        for h in [[4, 0], [0, 4], [1, 4], [4, 8]] {
            let s = TicTacToe::initial().apply_move(h[0]).apply_move(h[1]);
            let (_, o) = search(&s, &h, &ev, &|| {}, "O", 64, 145, &mut Memory::default());
            let (_, x) = search(&s, &h, &ev, &|| {}, "OX", 64, 145, &mut Memory::default());
            let (_, v) = search(&s, &h, &ev, &|| {}, "OS", 64, 145, &mut Memory::default());
            for k in [
                "best_debug",
                "counts",
                "q_est",
                "evals",
                "visits",
                "empirical_value",
                "facts",
                "bounds",
            ] {
                assert_eq!(o[k], x[k], "{k}");
                assert_eq!(o[k], v[k], "{k}");
            }
            let r = &x["expansion145"];
            n += r["captures"].as_u64().unwrap();
            z += r["pairs"].as_array().unwrap().len();
        }
        assert!(n > 0 && z > 0);
    }
    #[test]
    fn hetero149_support() {
        let q = conditional_optimal(&[0.2, 0.3, 0.5], &[true, true, false]);
        assert!((q[0] - 0.4).abs() < 1e-6 && (q[1] - 0.6).abs() < 1e-6 && q[2] == 0.);
        assert_eq!(
            conditional_optimal(&[0., 0., 1.], &[true, true, false]),
            vec![0.5, 0.5, 0.]
        );
    }
    #[test]
    fn hetero149_manual_and_interior() {
        let ev: Arc<dyn Evaluator<TicTacToe>> = Arc::new(ShortRollout {
            max_depth: 6,
            draw_value: 0.,
            seed: Some(139),
        });
        let mut emitted = 0;
        for h in [[4, 0], [0, 4], [1, 4], [4, 8]] {
            let s = TicTacToe::initial().apply_move(h[0]).apply_move(h[1]);
            let (_, m) = search(&s, &h, &ev, &|| {}, "M0", 64, 144, &mut Memory::default());
            let (_, o) = search(&s, &h, &ev, &|| {}, "OX", 64, 144, &mut Memory::default());
            for k in [
                "best_debug",
                "counts",
                "q_est",
                "evals",
                "visits",
                "empirical_value",
            ] {
                assert_eq!(m[k], o[k], "{k}");
            }
            for r in o["interior144"]["rows"].as_array().unwrap() {
                emitted += 1;
                assert!(r["support"].as_array().unwrap().iter().any(|x| x == true));
            }
        }
        assert!(emitted > 0);
    }
    #[test]
    fn hetero149_strict_ties() {
        let q = strict_transfer(&[0.2, 0.3, 0.5], &[(1, 1), (1, 1), (-1, -1)], false);
        assert!((q[0] - 0.4).abs() < 1e-6 && (q[1] - 0.6).abs() < 1e-6 && q[2] == 0.);
    }
    #[test]
    fn hetero149_online_parity() {
        let s = TicTacToe::initial().apply_move(4).apply_move(0);
        let ev: Arc<dyn Evaluator<TicTacToe>> = Arc::new(ShortRollout {
            max_depth: 6,
            draw_value: 0.,
            seed: Some(139),
        });
        let (_, b) = search(
            &s,
            &[4, 0],
            &ev,
            &|| {},
            "B",
            64,
            143,
            &mut Memory::default(),
        );
        let (_, o) = search(
            &s,
            &[4, 0],
            &ev,
            &|| {},
            "O",
            64,
            143,
            &mut Memory::default(),
        );
        let (_, a) = search(
            &s,
            &[4, 0],
            &ev,
            &|| {},
            "S",
            64,
            143,
            &mut Memory::default(),
        );
        for k in [
            "best_debug",
            "counts",
            "q_est",
            "evals",
            "visits",
            "empirical_value",
        ] {
            assert_eq!(b[k], o[k], "{k}");
            assert_eq!(b[k], a[k], "{k}");
        }
        assert_eq!(o["paid"]["nodes"], 0);
        assert_eq!(a["paid"]["nodes"], 0);
    }
    #[test]
    fn hetero149_block_gain() {
        assert_eq!(kg(0, 0., 0.4), 0.);
        assert!(kg4(0, 0., 0.4) > 0.);
    }
    #[test]
    fn hetero149_packed_native() {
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
    fn hetero149_beta_kg() {
        assert!((kg(0, 0., 0.) - 1. / 6.).abs() < 1e-12);
        assert_eq!(kg(0, 0., 1.), 0.);
        assert!(kg(8, 0.5, 0.4) >= 0.);
    }
    #[test]
    fn hetero149_actual_frontier() {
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
    fn hetero149_calibrated_gate() {
        assert!(allow_stop(12, 0.7, Some((12, 0.65))));
        assert!(!allow_stop(12, 0.6, Some((12, 0.65))));
        assert!(!allow_stop(32, 0.9, Some((12, 0.65))));
        assert!(!allow_stop(12, 1., None));
    }
    #[test]
    fn hetero149_linear_ties() {
        assert_eq!(linear_witness(&[Interval(0, 0), Interval(-1, 0)]), Some(0));
        assert_eq!(linear_witness(&[Interval(-1, 1), Interval(1, 1)]), Some(1));
        assert_eq!(linear_witness(&[Interval(0, 0), Interval(-1, 1)]), None);
        assert_eq!(linear_witness(&[Interval(-1, 1)]), Some(0));
    }
    #[test]
    fn hetero149_teacher_correction() {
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
    fn hetero149_sparse_native_parity() {
        let s = TicTacToe::initial().apply_move(4).apply_move(0);
        let eval: Arc<dyn Evaluator<TicTacToe>> = Arc::new(ShortRollout::new(6));
        for (a, b) in [("S_old", "F"), ("M", "J")] {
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
