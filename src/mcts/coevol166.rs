//! Origin166 Co-Evolution CLI & Search Harness (`--coevol166`).
//!
//! Connects all 7 game families (including native bitboard `Othello6`/`Othello8`),
//! AVX2/FMA CPU search observers (`observer166`), explicit mathematical meta-controllers
//! (`controller166`), Batched Frontier GPU IPC (`StaticGpuCache166`), and Origin165
//! `Tie162::Eb` final root selection — while leaving all legacy `Origin165` code paths untouched.

use crate::game::{EvalResult, Evaluator, GameState};
use crate::games::go::GoRuleset;
use crate::games::gomoku15::GomokuVariant;
use crate::games::othello::solve_othello_exact;
use crate::games::{Chess, Go, Gomoku, Gomoku15, Othello6, Othello8, TicTacToe};
use crate::mcts::controller166::{
    ComputeAction166, ControllerMode166, ControllerState166, StaticGpuCache166,
    StaticGpuCacheKey166, StaticGpuEvalEntry166,
};
use crate::mcts::eval::ShortRollout;
use crate::mcts::node::atomic_f64_load;
use crate::mcts::observer166::{
    expected_param_count, step_observer, ObserverKind, ObserverModel166, ObserverPrediction166,
    ObserverState166, OBS_X_DIM,
};
use crate::mcts::tie162::{decide162, Edge162, Tie162};
use crate::mcts::{MctsConfig, MctsEngine};
use parking_lot::Mutex;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

#[path = "hetero139_gravity.rs"]
mod gravity;
#[path = "hetero139_hex.rs"]
mod hex;

use gravity::Gravity;
use hex::Hex;

fn lane_id_of(lane: &str) -> u16 {
    match lane {
        "tictactoe" => 1,
        "othello6" => 2,
        "othello8" => 3,
        "gravity_connect4" => 4,
        "hex5" => 5,
        "chess" => 6,
        "gomoku7" => 7,
        "gomoku15_omok" => 8,
        "go9_cn" => 9,
        _ => 99,
    }
}

/// Fast deterministic SplitMix64 PRNG (zero allocation).
struct Rng64(u64);
impl Rng64 {
    fn new(seed: u64) -> Self { Self(seed ^ 0x9e37_79b9_7f4a_7c15) }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    #[inline]
    fn next_usize(&mut self, n: usize) -> usize { (self.next_u64() as usize) % n.max(1) }
}

/// Serialize once. A ChildStdin formatter otherwise forwards tiny chunks to the pipe.
fn write_request169(out: &mut impl Write, request: &Value) -> std::io::Result<()> {
    let mut payload = serde_json::to_vec(request)?;
    payload.push(b'\n');
    out.write_all(&payload)?;
    out.flush()
}

/// Persistent Batched Frontier GPU IPC Worker + `StaticGpuCache166` (§11 I_cache_inv).
struct GpuPipeInner {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    cache: StaticGpuCache166,
    gpu_calls: u64,
    gpu_states_sent: u64,
    gpu_wall_ns: u64,
}

impl Drop for GpuPipeInner {
    fn drop(&mut self) {
        let _ = writeln!(self.stdin, "{{\"cmd\":\"quit\"}}");
        let _ = self.stdin.flush();
        let _ = self.child.wait();
    }
}

struct BatchedGpuEval {
    lane: String,
    lane_id: u16,
    inner: Option<Arc<Mutex<GpuPipeInner>>>,
}

/// Cache on exact model inputs in addition to rule, revision and model identity.
fn input_bytes169(planes: &[f32], ply: u16, n: usize, legal: &[usize]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(18 + 4 * planes.len() + 8 * legal.len());
    bytes.extend_from_slice(&ply.to_le_bytes());
    bytes.extend_from_slice(&(n as u64).to_le_bytes());
    bytes.extend_from_slice(&(planes.len() as u64).to_le_bytes());
    for x in planes { bytes.extend_from_slice(&x.to_bits().to_le_bytes()); }
    for &a in legal { bytes.extend_from_slice(&(a as u64).to_le_bytes()); }
    bytes
}

fn key169<G: GameState>(s: &G, lane_id: u16, weights_digest: u64, ply: u16) -> StaticGpuCacheKey166 {
    let moves: Vec<_> = s.legal_moves().iter().map(|&m| s.move_to_idx(m)).collect();
    StaticGpuCacheKey166 {
        lane_id, encoder_rev: s.eval_encoder_revision(), weights_digest, player: s.current_player(),
        state_hash: s.tt_hash(), canonical_board: input_bytes169(&s.encode_planes(), ply, s.num_actions(), &moves),
    }
}

impl BatchedGpuEval {
    fn new_cpu_only(lane: &str, _seed: u64) -> Self {
        Self {
            lane: lane.to_string(),
            lane_id: lane_id_of(lane),
            inner: None,
        }
    }

    fn spawn(lane: &str, cmd_spec: &str, seed: u64) -> Result<Self, String> {
        if cmd_spec == "none" || cmd_spec.is_empty() {
            return Ok(Self::new_cpu_only(lane, seed));
        }
        let parts: Vec<&str> = cmd_spec.split_whitespace().collect();
        if parts.is_empty() {
            return Ok(Self::new_cpu_only(lane, seed));
        }
        let mut child = Command::new(parts[0])
            .args(&parts[1..])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| format!("spawn gpu server {cmd_spec}: {e}"))?;
        let stdin = child.stdin.take().ok_or("missing child stdin")?;
        let mut stdout = BufReader::new(child.stdout.take().ok_or("missing child stdout")?);
        let mut hello = String::new();
        stdout.read_line(&mut hello).map_err(|e| format!("gpu hello read: {e}"))?;
        let hv: Value = serde_json::from_str(&hello).map_err(|e| format!("gpu hello json {hello:?}: {e}"))?;
        let wdig = hv["weights_digest"].as_u64().unwrap_or(1);
        let inner = GpuPipeInner {
            child,
            stdin,
            stdout,
            cache: StaticGpuCache166::new(8192, wdig),
            gpu_calls: 0,
            gpu_states_sent: 0,
            gpu_wall_ns: 0,
        };
        Ok(Self {
            lane: lane.to_string(),
            lane_id: lane_id_of(lane),
            inner: Some(Arc::new(Mutex::new(inner))),
        })
    }

    /// Batch-evaluate `states` (skipping any cached entries) and return `states[0]`'s eval.
    fn eval_state_batch<G: GameState>(&self, states: &[(G, u16)]) -> Option<(EvalResult<G::Move>, u64)> {
        let pipe_arc = self.inner.as_ref()?;
        if states.is_empty() {
            return None;
        }
        let mut pipe = pipe_arc.lock();
        let wdig = pipe.cache.active_weights_digest;
        let mut req_items = Vec::new();
        let mut keys = Vec::new();
        let mut miss_indices = Vec::new();
        for (i, (st, p)) in states.iter().enumerate() {
            let k = key169(st, self.lane_id, wdig, *p);
            if pipe.cache.get(&k).is_none() {
                let leg_idx: Vec<usize> = st.legal_moves().into_iter().map(|m| st.move_to_idx(m)).collect();
                let planes = st.encode_planes();
                req_items.push(json!({
                    "lane": self.lane,
                    "player": st.current_player(),
                    "ply": p,
                    "n_actions": st.num_actions(),
                    "legal": leg_idx,
                    "planes": planes,
                }));
                miss_indices.push(i);
            }
            keys.push(k);
        }
        let mut call_ns = 0u64;
        if !req_items.is_empty() {
            let t0 = Instant::now();
            let req = json!({"cmd": "eval_batch", "items": req_items});
            if write_request169(&mut pipe.stdin, &req).is_ok() {
                let mut line = String::new();
                if pipe.stdout.read_line(&mut line).is_ok() {
                    call_ns = t0.elapsed().as_nanos() as u64;
                    pipe.gpu_calls += 1;
                    pipe.gpu_states_sent += req_items.len() as u64;
                    pipe.gpu_wall_ns += call_ns;
                    if let Ok(resp) = serde_json::from_str::<Value>(&line) {
                        if let Some(new_d) = resp["weights_digest"].as_u64() {
                            pipe.cache.set_weights_digest(new_d);
                        }
                        if let Some(arr) = resp["results"].as_array() {
                            for (pos, &idx) in miss_indices.iter().enumerate() {
                                if let Some(item) = arr.get(pos) {
                                    let val = item["value"].as_f64().unwrap_or(0.0) as f32;
                                    let mut probs = Vec::new();
                                    if let Some(pa) = item["policy"].as_array() {
                                        for pair in pa {
                                            if let (Some(a), Some(pr)) = (pair[0].as_u64(), pair[1].as_f64()) {
                                                probs.push((a as usize, pr as f32));
                                            }
                                        }
                                    }
                                    let mut k_ins = keys[idx].clone();
                                    k_ins.weights_digest = pipe.cache.active_weights_digest;
                                    pipe.cache.insert(k_ins, StaticGpuEvalEntry166 { policy_probs: probs, value: val });
                                }
                            }
                        }
                    }
                }
            }
        }
        let mut root_key = keys[0].clone();
        root_key.weights_digest = pipe.cache.active_weights_digest;
        let entry = pipe.cache.get(&root_key)?.clone();
        let root = &states[0].0;
        let mut policy = Vec::with_capacity(entry.policy_probs.len());
        for (idx, pr) in entry.policy_probs {
            if let Some(mv) = root.idx_to_move(idx) {
                policy.push((mv, pr));
            }
        }
        if policy.is_empty() {
            return Some((root.uniform_eval(entry.value), call_ns));
        }
        Some((EvalResult { policy, value: entry.value }, call_ns))
    }

    /// Block-0 frontier prefetch: root + evenly strided legal children in ONE GPU round-trip.
    fn prefetch_frontier<G: GameState>(&self, root: &G, ply: u16, max_children: usize) -> Option<(EvalResult<G::Move>, u64)> {
        if self.inner.is_none() {
            return None;
        }
        let mut states: Vec<(G, u16)> = Vec::with_capacity(1 + max_children);
        states.push((root.clone(), ply));
        let leg = root.legal_moves();
        let stride = (leg.len() / max_children.max(1)).max(1);
        for &mv in leg.iter().step_by(stride).take(max_children) {
            let child = root.apply_move(mv);
            if !child.is_terminal() {
                states.push((child, ply + 1));
            }
        }
        self.eval_state_batch(&states)
    }

    /// Targeted mid-search GPU prefetch: top-ranked uncached root children + top-2 principal grandchildren.
    fn prefetch_ranked_frontier<G: GameState>(
        &self,
        engine: &MctsEngine<G>,
        root: &G,
        ply: u16,
        max_states: usize,
    ) -> Option<(EvalResult<G::Move>, u64)> {
        if self.inner.is_none() {
            return None;
        }
        let edges = engine.root.read_edges();
        let mut ranked: Vec<(usize, u32, f32)> = edges
            .iter()
            .enumerate()
            .map(|(i, e)| (i, e.n.load(Ordering::Relaxed), e.p))
            .collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal)));
        let mut states: Vec<(G, u16)> = Vec::with_capacity(1 + max_states);
        states.push((root.clone(), ply));
        // Add top-ranked children first
        for &(i, _, _) in ranked.iter().take(max_states.min(10)) {
            let child = root.apply_move(edges[i].mv);
            if !child.is_terminal() {
                states.push((child, ply + 1));
            }
        }
        // Also expand 2-ply tactical replies under top-2 challengers up to max_states
        for &(i, _, _) in ranked.iter().take(2) {
            if states.len() > max_states { break; }
            let child = root.apply_move(edges[i].mv);
            if child.is_terminal() { continue; }
            let cleg = child.legal_moves();
            let step = (cleg.len() / 3).max(1);
            for &reply in cleg.iter().step_by(step).take(3) {
                if states.len() > max_states { break; }
                let gc = child.apply_move(reply);
                if !gc.is_terminal() {
                    states.push((gc, ply + 2));
                }
            }
        }
        self.eval_state_batch(&states)
    }

    fn stats(&self) -> (u64, u64, u64, u64, u64) {
        if let Some(p) = &self.inner {
            let g = p.lock();
            (g.gpu_calls, g.gpu_states_sent, g.gpu_wall_ns, g.cache.hits, g.cache.misses)
        } else {
            (0, 0, 0, 0, 0)
        }
    }
}

/// Fast CPU Evaluator backed by `StaticGpuCache166` (zero-IPC cache hits + ShortRollout fallback on misses).
struct CacheBackedEval {
    lane_id: u16,
    pipe: Option<Arc<Mutex<GpuPipeInner>>>,
    fallback: ShortRollout,
    calls: AtomicU64,
}

impl<G: GameState> Evaluator<G> for CacheBackedEval {
    fn evaluate(&self, state: &G) -> EvalResult<G::Move> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        if state.is_terminal() {
            return state.uniform_eval(state.outcome());
        }
        if let Some(pipe_arc) = &self.pipe {
            let Some(ply) = state.model_ply169() else {
                return self.fallback.evaluate(state);
            };
            let mut pipe = pipe_arc.lock();
            let k = key169(state, self.lane_id, pipe.cache.active_weights_digest, ply);
            if let Some(entry) = pipe.cache.get(&k).cloned() {
                let mut policy = Vec::with_capacity(entry.policy_probs.len());
                for (idx, pr) in entry.policy_probs {
                    if let Some(mv) = state.idx_to_move(idx) {
                        policy.push((mv, pr));
                    }
                }
                if !policy.is_empty() {
                    return EvalResult { policy, value: entry.value };
                }
                return state.uniform_eval(entry.value);
            }
        }
        self.fallback.evaluate(state)
    }
}

/// Root telemetry snapshot computed in O(|legal_moves|) without heap churn.
#[derive(Clone, Debug)]
struct RootSnapshot166 {
    n_total: u32,
    best_idx: usize,
    second_idx: usize,
    best_move_id: usize,
    gap_12: f32,
    gap_13: f32,
    top1_q: f32,
    top2_q: f32,
    top1_std: f32,
    top2_std: f32,
    visit_shares: Vec<(usize, f32)>,
    kl_visit_prior: f32,
}

fn snapshot_root<G: GameState>(engine: &MctsEngine<G>, root_state: &G) -> RootSnapshot166 {
    let edges = engine.root.read_edges();
    let n_total = engine.root.n_total.load(Ordering::Relaxed);
    if edges.is_empty() {
        return RootSnapshot166 {
            n_total, best_idx: 0, second_idx: 0, best_move_id: 0,
            gap_12: 0.0, gap_13: 0.0, top1_q: 0.0, top2_q: 0.0,
            top1_std: 0.5, top2_std: 0.5, visit_shares: Vec::new(), kl_visit_prior: 0.0,
        };
    }
    let mut e162 = Vec::with_capacity(edges.len());
    let mut ranked: Vec<(usize, u32, f32, f32)> = Vec::with_capacity(edges.len());
    let mut visit_shares = Vec::with_capacity(edges.len());
    let mut kl = 0.0f32;
    let sum_n: u32 = edges.iter().map(|e| e.n.load(Ordering::Relaxed)).sum();
    for (i, e) in edges.iter().enumerate() {
        let n = e.n.load(Ordering::Relaxed);
        let w = atomic_f64_load(&e.w);
        let q = if n > 0 { (w / n as f64) as f32 } else { -0.5 };
        let sig = e.edge_sigma().unwrap_or(0.35);
        let id = root_state.move_to_idx(e.mv);
        e162.push(Edge162 { id, p: e.p, n, w });
        ranked.push((i, n, q, sig));
        if sum_n > 0 && n > 0 {
            let share = n as f32 / sum_n as f32;
            visit_shares.push((id, share));
            kl += share * (share / e.p.max(1e-5)).ln();
        }
    }
    let native = edges.iter().enumerate().max_by_key(|(_, e)| e.n.load(Ordering::Relaxed)).map(|(i, _)| i);
    let eb_idx = decide162(&e162, native).map(|d| d.pick(Tie162::Eb)).unwrap_or(0);
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal)));
    let top1 = eb_idx.min(edges.len() - 1);
    let top2 = ranked.iter().find(|r| r.0 != top1).map(|r| r.0).unwrap_or(top1);
    let top3 = ranked.iter().find(|r| r.0 != top1 && r.0 != top2).map(|r| r.0).unwrap_or(top2);
    let q1 = edges[top1].q();
    let q2 = edges[top2].q();
    let q3 = edges[top3].q();
    RootSnapshot166 {
        n_total,
        best_idx: top1,
        second_idx: top2,
        best_move_id: root_state.move_to_idx(edges[top1].mv),
        gap_12: (q1 - q2).max(0.0),
        gap_13: (q1 - q3).max(0.0),
        top1_q: q1,
        top2_q: q2,
        top1_std: edges[top1].edge_sigma().unwrap_or(0.35),
        top2_std: edges[top2].edge_sigma().unwrap_or(0.35),
        visit_shares,
        kl_visit_prior: kl.clamp(0.0, 8.0),
    }
}

fn build_telemetry_vec(
    snap: &RootSnapshot166,
    prev: Option<&RootSnapshot166>,
    emp_cov_12: f32,
    flips: u32,
    blocks: u32,
    tt_hit_rate: f32,
    elapsed_frac: f32,
    gpu_disagree_or_resid: f32,
    mean_leaf_depth: f32,
) -> [f32; OBS_X_DIM] {
    let mut tv = 0.0f32;
    if let Some(pr) = prev {
        for &(id, s) in &snap.visit_shares {
            let ps = pr.visit_shares.iter().find(|x| x.0 == id).map(|x| x.1).unwrap_or(0.0);
            tv += (s - ps).abs();
        }
        tv *= 0.5;
    }
    let top1_share = snap.visit_shares.iter().map(|x| x.1).fold(0.0f32, f32::max);
    let mut shares_sorted: Vec<f32> = snap.visit_shares.iter().map(|x| x.1).collect();
    shares_sorted.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    let top2_share = shares_sorted.get(1).copied().unwrap_or(0.0);
    let flip_rate = flips as f32 / (blocks.max(1) as f32);
    let novel_ratio = (1.0 - tt_hit_rate).clamp(0.0, 1.0);
    [
        ((snap.n_total as f32 + 1.0).ln() / 8.0).clamp(0.0, 2.0),
        top1_share.clamp(0.0, 1.0),
        top2_share.clamp(0.0, 1.0),
        snap.gap_12.clamp(-2.0, 2.0),
        snap.gap_13.clamp(-2.0, 2.0),
        snap.top1_std.clamp(0.0, 2.0),
        snap.top2_std.clamp(0.0, 2.0),
        emp_cov_12.clamp(-1.0, 1.0),
        tv.clamp(0.0, 1.0),
        flip_rate.clamp(0.0, 1.0),
        (snap.kl_visit_prior / 4.0).clamp(0.0, 2.0),
        tt_hit_rate.clamp(0.0, 1.0),
        novel_ratio,
        (mean_leaf_depth / 12.0).clamp(0.0, 2.0),
        elapsed_frac.clamp(0.0, 1.5),
        gpu_disagree_or_resid.clamp(-2.0, 2.0),
    ]
}

fn run_block<G: GameState>(
    engine: &MctsEngine<G>, state: &G, eval: &dyn Evaluator<G>, sims: u32, targets: Option<[usize; 2]>,
) -> f32 {
    let mut scratch = super::select::SelectScratch::new(state);
    let (_, stats) = engine.quartz_snapshot();
    let qstate = engine.qstate_from_snapshot(&stats);
    let mut depth = 0;
    for i in 0..sims {
        let forced = targets.map(|edges| edges[usize::from(i >= sims / 2)]);
        depth += engine.iterate_from_edge(&mut scratch, qstate, forced, eval);
    }
    depth as f32 / sims.max(1) as f32
}

/// Spend half the block on each selected root edge, backing up individual leaves.
fn run_focus_top2_block<G: GameState>(
    engine: &MctsEngine<G>,
    root_state: &G,
    eval: &Arc<CacheBackedEval>,
    top1_idx: usize,
    top2_idx: usize,
    half_sims: u32,
) -> f32 {
    let targets = (engine.root.read_edges().len() >= 2).then_some([top1_idx, top2_idx]);
    run_block(engine, root_state, eval.as_ref(), 2 * half_sims, targets)
}

/// Exact simple regret helper for exact-solved games (`tictactoe`, `othello6` endgames).
fn exact_tictactoe_value(s: &TicTacToe) -> i8 {
    if s.is_terminal() {
        let o = s.outcome();
        return if o > 0.5 { 1 } else if o < -0.5 { -1 } else { 0 };
    }
    let mut best = -2i8;
    for mv in s.legal_moves() {
        let v = -exact_tictactoe_value(&s.apply_move(mv));
        if v > best { best = v; }
        if best == 1 { break; }
    }
    best
}

/// Complete a game from `start` with paired common-random-numbers using fast MCTS(24) playouts.
fn paired_playout_outcome<G: GameState>(start: &G, seed: u64, max_plies: usize) -> Option<f32> {
    let root_player = start.current_player();
    let mut s = start.clone();
    let mut rng = Rng64::new(seed);
    for step in 0..max_plies {
        if s.is_terminal() {
            return Some(s.outcome() * (s.current_player() * root_player) as f32);
        }
        let leg = s.legal_moves();
        if leg.is_empty() { break; }
        if leg.len() == 1 {
            s = s.apply_move(leg[0]);
            continue;
        }
        let ev: Arc<dyn Evaluator<G>> = Arc::new(ShortRollout {
            max_depth: 8, draw_value: 0.0, seed: Some(seed ^ (step as u64).wrapping_mul(0x9e37)),
        });
        let eng = MctsEngine::new(s.clone(), ev, MctsConfig::evaluation(1.4));
        for _ in 0..24 { eng.iterate(); }
        let snap = snapshot_root(&eng, &s);
        let mv = s.idx_to_move(snap.best_move_id).unwrap_or(leg[rng.next_usize(leg.len())]);
        s = s.apply_move(mv);
    }
    if s.is_terminal() {
        Some(s.outcome() * (s.current_player() * root_player) as f32)
    } else {
        None
    }
}

struct SearchRunStats166 {
    chosen_idx: usize,
    total_wall_ns: u64,
    observer_ns: u64,
    blocks: u32,
    sims_total: u32,
    focus_blocks: u32,
    gpu_blocks: u32,
    early_stopped: bool,
    conformal_fallback: bool,
    visit_probs: Vec<(usize, f32)>,
    action_qs: Vec<(usize, f32)>,
    root_value: f32,
}

fn predict_candidates(
    model: &ObserverModel166, state: &ObserverState166, x: &[f32; OBS_X_DIM],
) -> ([ObserverState166; 3], [ObserverPrediction166; 3]) {
    let mut candidates = std::array::from_fn(|_| state.clone());
    let preds = std::array::from_fn(|q| step_observer(model, &mut candidates[q], x, q));
    (candidates, preds)
}

fn commit_candidate(state: &mut ObserverState166, candidates: &mut [ObserverState166; 3], action: ComputeAction166) -> bool {
    let index = match action {
        ComputeAction166::CpuFastBlock => 0,
        ComputeAction166::FocusTop2Block => 1,
        ComputeAction166::GpuEval => 2,
        ComputeAction166::Stop => return false,
    };
    std::mem::swap(state, &mut candidates[index]);
    true
}

fn run_coevol_search<G: GameState>(
    root_state: &G,
    ply: u16,
    budget_us: u64,
    ctrl_mode: ControllerMode166,
    obs_model: &ObserverModel166,
    obs_state: &mut ObserverState166,
    gpu_eval: &BatchedGpuEval,
    query_id: u64,
    seed: u64,
    selective_transfer: bool,
) -> SearchRunStats166 {
    let t_start = Instant::now();
    if root_state.legal_move_count() <= 1 {
        let chosen = root_state.random_legal_move(0).map(|mv| root_state.move_to_idx(mv));
        let visit_probs = chosen.into_iter().map(|idx| (idx, 1.0)).collect();
        return SearchRunStats166 {
            chosen_idx: chosen.unwrap_or(root_state.num_actions()),
            total_wall_ns: t_start.elapsed().as_nanos() as u64,
            observer_ns: 0, blocks: 0, sims_total: 0, focus_blocks: 0, gpu_blocks: 0,
            early_stopped: true, conformal_fallback: false, visit_probs,
            action_qs: vec![], root_value: if chosen.is_none() { root_state.outcome() } else { 0.0 },
        };
    }
    let budget_ns = budget_us.saturating_mul(1000).max(50_000);
    if selective_transfer && obs_state.event_seq > 0 {
        obs_state.selective_transfer(query_id, root_state.tt_hash(), 0.5, obs_model);
    } else {
        obs_state.reset_for_root(query_id, root_state.tt_hash(), obs_model.weights_digest, obs_model.lambda_ridge);
    }

    let gpu_avail = gpu_eval.inner.is_some();
    let mut ctrl = ControllerState166::new(ctrl_mode, budget_ns, 2);
    // Initial GPU seed if GPU server is attached (1 batched frontier call seeds root + up to 11 children!)
    let mut gpu_blocks = 0u32;
    let mut gpu_root_v = 0.0f32;
    if gpu_avail {
        if let Some((ev0, _)) = gpu_eval.prefetch_frontier(root_state, ply, 11) {
            gpu_root_v = ev0.value;
            gpu_blocks += 1;
            ctrl.gpu_evals_done += 1;
        }
    }

    let eval_arc = Arc::new(CacheBackedEval {
        lane_id: gpu_eval.lane_id,
        pipe: gpu_eval.inner.clone(),
        fallback: ShortRollout { max_depth: 10, draw_value: 0.0, seed: Some(seed) },
        calls: AtomicU64::new(0),
    });
    let ev_dyn: Arc<dyn Evaluator<G>> = eval_arc.clone();
    let engine = MctsEngine::new(root_state.clone(), ev_dyn, MctsConfig::evaluation(1.4));

    let block_sims = 16u32;
    let mut prev_snap: Option<RootSnapshot166> = None;
    let mut flips = 0u32;
    let mut emp_cov = 0.0f32;
    let mut observer_ns = 0u64;
    let mut focus_blocks = 0u32;
    let mut early_stopped = false;
    let mut last_event_blocks = 0u32;
    let mut mean_depth = 0.0;

    loop {
        let elapsed_ns = t_start.elapsed().as_nanos() as u64;
        if elapsed_ns >= budget_ns && ctrl.blocks_done >= 1 {
            break;
        }
        let b_t0 = Instant::now();
        // Run initial block or controller-selected action
        let snap_now = snapshot_root(&engine, root_state);
        let mut observed = false;
        let action = if ctrl.blocks_done == 0 || ctrl_mode == ControllerMode166::FixedV5Eb {
            ComputeAction166::CpuFastBlock
        } else {
            let rem_ns = budget_ns.saturating_sub(elapsed_ns);
            let (_, _, _, hits, misses) = gpu_eval.stats();
            let hit_rate = if hits + misses > 0 { hits as f32 / (hits + misses) as f32 } else { 0.0 };
            let disagree = if gpu_avail { (snap_now.top1_q - gpu_root_v).abs() } else { obs_state.residual_ema };
            let x = build_telemetry_vec(
                &snap_now, prev_snap.as_ref(), emp_cov, flips, ctrl.blocks_done,
                hit_rate, elapsed_ns as f32 / budget_ns as f32, disagree, mean_depth,
            );
            let before = prev_snap.as_ref().expect("completed block has a pre-block snapshot");
            if !ctrl.should_invoke_observer(x[8], (snap_now.gap_12 - before.gap_12).abs(),
                snap_now.best_move_id != before.best_move_id, ctrl.blocks_done - last_event_blocks) {
                ComputeAction166::CpuFastBlock
            } else {
                last_event_blocks = ctrl.blocks_done;
                let o_t0 = Instant::now();
                let (mut candidates, preds) = predict_candidates(obs_model, obs_state, &x);
                let action = ctrl.choose_action(&preds, snap_now.gap_12, snap_now.top1_std,
                    candidates[0].residual_ema, rem_ns, gpu_avail);
                observed = commit_candidate(obs_state, &mut candidates, action);
                observer_ns += o_t0.elapsed().as_nanos() as u64;
                action
            }
        };

        match action {
            ComputeAction166::Stop => {
                early_stopped = true;
                break;
            }
            ComputeAction166::CpuFastBlock => {
                mean_depth = run_block(&engine, root_state, eval_arc.as_ref(), block_sims, None);
            }
            ComputeAction166::FocusTop2Block => {
                focus_blocks += 1;
                mean_depth = run_focus_top2_block(&engine, root_state, &eval_arc, snap_now.best_idx, snap_now.second_idx, block_sims / 2);
            }
            ComputeAction166::GpuEval => {
                if let Some((ev, _)) = gpu_eval.prefetch_ranked_frontier(&engine, root_state, ply, 15) {
                    gpu_root_v = ev.value;
                    gpu_blocks += 1;
                    ctrl.gpu_evals_done += 1;
                }
                mean_depth = run_block(&engine, root_state, eval_arc.as_ref(), block_sims / 2, None);
            }
        }

        let snap_after = snapshot_root(&engine, root_state);
        let dv = if ctrl.blocks_done > 0 {
            let edges = engine.root.read_edges();
            let dq1 = edges[snap_now.best_idx].q() - snap_now.top1_q;
            let dq2 = edges[snap_now.second_idx].q() - snap_now.top2_q;
            emp_cov = 0.7 * emp_cov + 0.3 * (dq1 * dq2);
            if snap_after.best_move_id != snap_now.best_move_id {
                flips += 1;
            }
            if observed { obs_state.observe_feedback(dq2 - dq1, obs_model); }
            dq1.abs()
        } else {
            0.03
        };
        let blk_ms = b_t0.elapsed().as_nanos() as f32 / 1e6;
        let rem_after = budget_ns.saturating_sub(t_start.elapsed().as_nanos() as u64);
        ctrl.update_dual_shadow_price(dv, blk_ms, rem_after);
        prev_snap = Some(snap_now);
        if ctrl.blocks_done >= 64 {
            break;
        }
    }

    let fin = snapshot_root(&engine, root_state);
    let edges = engine.root.read_edges();
    let mut action_qs = Vec::with_capacity(edges.len());
    for e in edges {
        action_qs.push((root_state.move_to_idx(e.mv), e.q()));
    }
    SearchRunStats166 {
        chosen_idx: fin.best_move_id,
        total_wall_ns: t_start.elapsed().as_nanos() as u64,
        observer_ns,
        blocks: ctrl.blocks_done,
        sims_total: fin.n_total,
        focus_blocks,
        gpu_blocks,
        early_stopped,
        conformal_fallback: ctrl.conformal_fallback_active,
        visit_probs: fin.visit_shares,
        action_qs,
        root_value: fin.top1_q,
    }
}

fn run_counterfactual_lane<G: GameState>(
    lane: &str,
    initial: G,
    n_roots: usize,
    seed: u64,
    exact_kind: Option<&str>,
) {
    let mut rng = Rng64::new(seed);
    let max_open_plies = match lane {
        "tictactoe" => 4,
        "othello6" => 18,
        "othello8" => 24,
        "gravity_connect4" => 12,
        "hex5" => 8,
        "chess" => 16,
        "gomoku7" => 10,
        "gomoku15_omok" => 12,
        "go9_cn" => 14,
        _ => 10,
    };
    let playout_cap = match lane {
        "tictactoe" => 12,
        "othello6" => 40,
        "othello8" => 68,
        "gravity_connect4" => 44,
        "hex5" => 28,
        "chess" => 48,
        "gomoku7" => 44,
        "gomoku15_omok" => 48,
        "go9_cn" => 52,
        _ => 40,
    };
    let mut root_id = 0usize;
    let mut attempts = 0usize;
    while root_id < n_roots && attempts < n_roots * 6 {
        attempts += 1;
        let mut s = initial.clone();
        let target_ply = 1 + rng.next_usize(max_open_plies);
        for _ in 0..target_ply {
            if s.is_terminal() { break; }
            let leg = s.legal_moves();
            if leg.is_empty() { break; }
            s = s.apply_move(leg[rng.next_usize(leg.len())]);
        }
        if s.is_terminal() || s.legal_move_count() < 2 {
            continue;
        }
        let split = if root_id % 5 == 0 { "test" } else if root_id % 5 == 1 { "cal" } else { "train" };
        let eval_base = Arc::new(CacheBackedEval {
            lane_id: lane_id_of(lane),
            pipe: None,
            fallback: ShortRollout { max_depth: 8, draw_value: 0.0, seed: Some(seed ^ (root_id as u64)) },
            calls: AtomicU64::new(0),
        });
        let engine = MctsEngine::new(s.clone(), eval_base.clone(), MctsConfig::evaluation(1.4));
        let mut prev_snap: Option<RootSnapshot166> = None;
        let mut flips = 0u32;
        let mut emp_cov = 0.0f32;
        let mut seq_steps = Vec::new();
        // Run 4 sequential blocks of 16 sims collecting trajectory x_0..x_3
        let n_blocks = 4u32;
        let mut mean_depth = 0.0;
        for blk in 0..n_blocks {
            let t0 = Instant::now();
            // Randomly assign computation type q in {0: cpu_fast, 1: focus_top2, 2: deeper_eval} with uniform propensity 1/3
            let q_id = rng.next_usize(3);
            let snap_before = if blk > 0 { snapshot_root(&engine, &s) } else {
                mean_depth = run_block(&engine, &s, eval_base.as_ref(), 16, None);
                snapshot_root(&engine, &s)
            };
            let x_t = build_telemetry_vec(
                &snap_before, prev_snap.as_ref(), emp_cov, flips, blk + 1,
                0.0, (blk + 1) as f32 / (n_blocks as f32 + 1.0), 0.0, mean_depth,
            );
            // Branch A: immediate move decision before additional computation q
            let a0_idx = snap_before.best_move_id;
            // Execute randomized computation q (Branch B)
            let b_t0 = Instant::now();
            match q_id {
                0 => {
                    mean_depth = run_block(&engine, &s, eval_base.as_ref(), 16, None);
                }
                1 => {
                    mean_depth = run_focus_top2_block(&engine, &s, &eval_base, snap_before.best_idx, snap_before.second_idx, 8);
                }
                _ => {
                    // Deeper tactical rollout simulation (high-fidelity proxy for GPU evaluation)
                    let deep_eval = Arc::new(CacheBackedEval {
                        lane_id: lane_id_of(lane),
                        pipe: None,
                        fallback: ShortRollout { max_depth: 20, draw_value: 0.0, seed: Some(seed ^ 0x55aa ^ (blk as u64)) },
                        calls: AtomicU64::new(0),
                    });
                    mean_depth = run_focus_top2_block(&engine, &s, &deep_eval, snap_before.best_idx, snap_before.second_idx, 12);
                }
            }
            let cost_us = (b_t0.elapsed().as_nanos() as f64 / 1000.0).max(1.0);
            let snap_after = snapshot_root(&engine, &s);
            let a_q_idx = snap_after.best_move_id;
            let flipped = a_q_idx != a0_idx;
            if flipped { flips += 1; }

            // Compute relative Q update D = delta_a_challenger - delta_a0
            let edges = engine.root.read_edges();
            let q_a0_after = edges.iter().find(|e| s.move_to_idx(e.mv) == a0_idx).map(|e| e.q()).unwrap_or(snap_before.top1_q);
            let q_a1_after = edges.get(snap_before.second_idx).map(|e| e.q()).unwrap_or(snap_after.top2_q);
            let delta_a0 = q_a0_after - snap_before.top1_q;
            let delta_a1 = q_a1_after - snap_before.top2_q;
            let d_rel = delta_a1 - delta_a0;
            emp_cov = 0.7 * emp_cov + 0.3 * (delta_a0 * delta_a1);
            let surrogate_gain = (d_rel - snap_before.gap_12).max(0.0);

            // Realized terminal decision gain G = U_{a_q} - U_{a0} (0 if move unchanged; paired CRN or exact solver if flipped!)
            let (realized_gain, identified) = if !flipped {
                (0.0f32, true)
            } else {
                let s_a0 = s.apply_move(s.idx_to_move(a0_idx).unwrap());
                let s_aq = s.apply_move(s.idx_to_move(a_q_idx).unwrap());
                let crn_seed = seed ^ ((root_id as u64) << 16) ^ (blk as u64);
                let u_a0 = paired_playout_outcome(&s_a0, crn_seed, playout_cap);
                let u_aq = paired_playout_outcome(&s_aq, crn_seed, playout_cap);
                (u_a0.unwrap_or(0.0) - u_aq.unwrap_or(0.0), u_a0.is_some() && u_aq.is_some())
            };
            let _ = t0;
            seq_steps.push(json!({
                "t": blk,
                "x": x_t,
                "q_id": q_id,
                "propensity": 1.0 / 3.0,
                "gap_12": snap_before.gap_12,
                "d_rel": d_rel,
                "delta_a0": delta_a0,
                "delta_a1": delta_a1,
                "flipped": flipped,
                "surrogate_gain": surrogate_gain,
                "realized_gain": realized_gain,
                "terminal_gain": identified.then_some(realized_gain),
                "cost_us": cost_us,
                "a0": a0_idx,
                "a_q": a_q_idx,
            }));
            prev_snap = Some(snap_before);
        }
        println!("{}", json!({
            "lane": lane,
            "root_id": root_id,
            "split": split,
            "exact_oracle": exact_kind,
            "policy_version": "origin166_cf_v1",
            "steps": seq_steps,
        }));
        root_id += 1;
    }
}

fn run_selfplay_lane<G: GameState>(
    lane: &str,
    initial: G,
    n_games: usize,
    seed: u64,
    ctrl_mode: ControllerMode166,
    obs_model: &ObserverModel166,
    gpu_eval: &BatchedGpuEval,
    budget_us: u64,
) {
    let mut rng = Rng64::new(seed);
    let max_plies: usize = match lane {
        "tictactoe" => 9,
        "othello6" => 40,
        "othello8" => 68,
        "gravity_connect4" => 42,
        "hex5" => 26,
        "chess" => 64,
        "gomoku7" => 48,
        "gomoku15_omok" => 64,
        "go9_cn" => 72,
        _ => 48,
    };
    let mut obs_state = ObserverState166::new(0, 0, 0, obs_model);
    let mut qid = 1u64;
    for g in 0..n_games {
        let mut s = initial.clone();
        let mut traj = Vec::new();
        for ply in 0..max_plies {
            if s.is_terminal() { break; }
            let leg = s.legal_moves();
            if leg.is_empty() { break; }
            let st = run_coevol_search(
                &s, ply as u16, budget_us, ctrl_mode, obs_model, &mut obs_state, gpu_eval, qid, seed ^ (qid * 31), false,
            );
            qid += 1;
            let leg_idx: Vec<usize> = leg.iter().map(|&m| s.move_to_idx(m)).collect();
            let planes = s.encode_planes();
            // Small opening diversity (plies < 3) for teacher-free exploration
            let chosen_idx = if ply < 2 && leg_idx.len() > 1 && (rng.next_u64() % 4 == 0) {
                leg_idx[rng.next_usize(leg_idx.len())]
            } else {
                st.chosen_idx
            };
            traj.push((
                s.current_player(),
                ply,
                s.num_actions(),
                leg_idx,
                planes,
                st.visit_probs,
                st.action_qs,
                st.root_value,
            ));
            let mv = s.idx_to_move(chosen_idx).unwrap_or(leg[0]);
            s = s.apply_move(mv);
        }
        let term_val_p1 = if s.is_terminal() {
            s.outcome() * (s.current_player() as f32)
        } else {
            0.0
        };
        let total_len = traj.len();
        for (idx, (player, ply, n_act, leg_idx, planes, vprobs, aqs, rv)) in traj.into_iter().enumerate() {
            let steps_left = (total_len - 1 - idx) as i32;
            let disc = 0.95f32.powi(steps_left);
            let z_player = term_val_p1 * (player as f32);
            let td_val = 0.65 * disc * z_player + 0.35 * rv;
            println!("{}", json!({
                "lane": lane,
                "game_id": g,
                "ply": ply,
                "player": player,
                "n_actions": n_act,
                "legal": leg_idx,
                "planes": planes,
                "visit_probs": vprobs,
                "action_qs": aqs,
                "value_target": td_val.clamp(-1.0, 1.0),
                "terminal_z": z_player,
                "finished": s.is_terminal(),
                "plies": total_len,
            }));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_arena_lane<G: GameState>(
    lane: &str,
    initial: G,
    n_pairs: usize,
    seed: u64,
    budget_us: u64,
    a_ctrl: ControllerMode166,
    a_obs: &ObserverModel166,
    a_gpu: &BatchedGpuEval,
    b_ctrl: ControllerMode166,
    b_obs: &ObserverModel166,
    b_gpu: &BatchedGpuEval,
    selective_transfer_a: bool,
) {
    let mut rng = Rng64::new(seed);
    let max_plies: usize = match lane {
        "tictactoe" => 9,
        "othello6" => 40,
        "othello8" => 68,
        "gravity_connect4" => 42,
        "hex5" => 26,
        "chess" => 60,
        "gomoku7" => 48,
        "gomoku15_omok" => 60,
        "go9_cn" => 64,
        _ => 48,
    };
    let mut obs_a = ObserverState166::new(0, 0, 0, a_obs);
    let mut obs_b = ObserverState166::new(1, 0, 0, b_obs);
    let mut censored = 0u32;
    let mut wins_a = 0u32;
    let mut draws = 0u32;
    let mut losses_a = 0u32;
    let mut wall_a_ns = 0u64;
    let mut wall_b_ns = 0u64;
    let mut obs_a_ns = 0u64;
    let mut obs_b_ns = 0u64;
    let mut stops_a = 0u32;
    let mut focus_a = 0u32;
    let mut blocks_a = 0u32;
    let mut sims_a = 0u64;
    let mut gpu_blocks_a = 0u32;
    let mut conf_fb_a = 0u32;
    let trace169 = std::env::var_os("Q169_PROFILE").is_some();
    let mut timings169: Vec<(usize, bool, usize, bool, u64, u64)> = Vec::new();
    let mut scores169: Vec<(usize, bool, Option<f32>)> = Vec::new();
    let mut moves_a = 0u32;
    let mut moves_b = 0u32;
    let mut qid = 1u64;

    let open_plies: usize = if lane == "tictactoe" { 1 } else { 2 };
    let est_moves_per_side = ((max_plies.saturating_sub(open_plies) + 1) / 2).max(2) as u64;
    let total_game_bank_ns = est_moves_per_side.saturating_mul(budget_us.saturating_mul(1000));

    for pair in 0..n_pairs {
        // Generate shared opening for paired color-swapped match
        let mut open_s = initial.clone();
        for _ in 0..open_plies {
            if open_s.is_terminal() { break; }
            let leg = open_s.legal_moves();
            if leg.is_empty() { break; }
            open_s = open_s.apply_move(leg[rng.next_usize(leg.len())]);
        }
        for swap in [false, true] {
            let mut s = open_s.clone();
            let a_player: i8 = if swap { -1 } else { 1 };
            let mut bank_a_ns = total_game_bank_ns;
            let mut bank_b_ns = total_game_bank_ns;
            obs_a.reset_for_root(qid, s.tt_hash(), a_obs.weights_digest, a_obs.lambda_ridge);
            obs_b.reset_for_root(qid, s.tt_hash(), b_obs.weights_digest, b_obs.lambda_ridge);
            for ply in open_plies..max_plies {
                if s.is_terminal() { break; }
                let leg = s.legal_moves();
                if leg.is_empty() { break; }
                let rem_side_moves = ((max_plies.saturating_sub(ply) + 1) / 2).max(1) as u64;
                let is_a = s.current_player() == a_player;
                let st = if is_a {
                    moves_a += 1;
                    let nominal_ns = (bank_a_ns / rem_side_moves).max(150_000);
                    let move_budget_us = if a_ctrl == ControllerMode166::FixedV5Eb {
                        (nominal_ns / 1000).max(150)
                    } else {
                        ((nominal_ns.saturating_mul(9) / 5).min(bank_a_ns.max(150_000)) / 1000).max(150)
                    };
                    let r = run_coevol_search(
                        &s, ply as u16, move_budget_us, a_ctrl, a_obs, &mut obs_a, a_gpu,
                        qid, seed ^ (pair as u64 * 17) ^ (ply as u64), selective_transfer_a,
                    );
                    if trace169 {
                        timings169.push((pair, swap, ply, is_a, move_budget_us, r.total_wall_ns));
                    }
                    bank_a_ns = bank_a_ns.saturating_sub(r.total_wall_ns);
                    wall_a_ns += r.total_wall_ns;
                    obs_a_ns += r.observer_ns;
                    if r.early_stopped { stops_a += 1; }
                    focus_a += r.focus_blocks;
                    blocks_a += r.blocks;
                    sims_a += r.sims_total as u64;
                    gpu_blocks_a += r.gpu_blocks;
                    if r.conformal_fallback { conf_fb_a += 1; }
                    r
                } else {
                    moves_b += 1;
                    let nominal_ns = (bank_b_ns / rem_side_moves).max(150_000);
                    let move_budget_us = if b_ctrl == ControllerMode166::FixedV5Eb {
                        (nominal_ns / 1000).max(150)
                    } else {
                        ((nominal_ns.saturating_mul(9) / 5).min(bank_b_ns.max(150_000)) / 1000).max(150)
                    };
                    let r = run_coevol_search(
                        &s, ply as u16, move_budget_us, b_ctrl, b_obs, &mut obs_b, b_gpu,
                        qid, seed ^ (pair as u64 * 17) ^ (ply as u64), false,
                    );
                    if trace169 {
                        timings169.push((pair, swap, ply, is_a, move_budget_us, r.total_wall_ns));
                    }
                    bank_b_ns = bank_b_ns.saturating_sub(r.total_wall_ns);
                    wall_b_ns += r.total_wall_ns;
                    obs_b_ns += r.observer_ns;
                    r
                };
                qid += 1;
                let mv = s.idx_to_move(st.chosen_idx).unwrap_or(leg[0]);
                s = s.apply_move(mv);
            }
            if !s.is_terminal() { censored += 1; }
            let res_a = if s.is_terminal() {
                s.outcome() * (s.current_player() * a_player) as f32
            } else {
                0.0
            };
            if trace169 { scores169.push((pair, swap, s.is_terminal().then_some(res_a))); }
            if res_a > 0.5 { wins_a += 1; } else if res_a < -0.5 { losses_a += 1; } else { draws += 1; }
        }
    }
    let total = (wins_a + draws + losses_a).max(1) as f64;
    let score_a = (wins_a as f64 + 0.5 * draws as f64) / total;
    let (ag_calls, ag_states, ag_ns, ag_hits, ag_misses) = a_gpu.stats();
    let (bg_calls, bg_states, bg_ns, bg_hits, bg_misses) = b_gpu.stats();
    let mut record169 = json!({
        "lane": lane,
        "games": wins_a + draws + losses_a, "censored_in_draws": censored,
        "wins_a": wins_a, "draws": draws, "losses_a": losses_a,
        "score_a": score_a,
        "a_ctrl": a_ctrl.name(), "a_obs": a_obs.kind.name(),
        "b_ctrl": b_ctrl.name(), "b_obs": b_obs.kind.name(),
        "wall_a_ms": wall_a_ns as f64 / 1e6, "wall_b_ms": wall_b_ns as f64 / 1e6,
        "obs_a_ms": obs_a_ns as f64 / 1e6, "obs_b_ms": obs_b_ns as f64 / 1e6,
        "moves_a": moves_a, "moves_b": moves_b,
        "early_stops_a": stops_a, "focus_blocks_a": focus_a,
        "blocks_a": blocks_a, "sims_a": sims_a, "gpu_blocks_a": gpu_blocks_a, "conformal_fallbacks_a": conf_fb_a,
        "gpu_a": {"calls": ag_calls, "states": ag_states, "wall_ms": ag_ns as f64 / 1e6, "cache_hits": ag_hits, "cache_misses": ag_misses},
        "gpu_b": {"calls": bg_calls, "states": bg_states, "wall_ms": bg_ns as f64 / 1e6, "cache_hits": bg_hits, "cache_misses": bg_misses},
    });
    if trace169 {
        record169["move_times169"] = json!(timings169);
        record169["paired_scores169"] = json!(scores169);
    }
    println!("{}", record169);
}

fn eval_exact_regret_othello6(
    n_pos: usize,
    seed: u64,
    budget_us: u64,
    ctrl_mode: ControllerMode166,
    obs_model: &ObserverModel166,
    gpu_eval: &BatchedGpuEval,
) {
    let mut rng = Rng64::new(seed);
    let mut obs_state = ObserverState166::new(0, 0, 0, obs_model);
    let mut sum_reg = 0.0f64;
    let mut count = 0usize;
    let mut attempts = 0usize;
    let mut pool_ns = (n_pos as u64).saturating_mul(budget_us.saturating_mul(1000));
    let mut total_wall_ns = 0u64;
    while count < n_pos && attempts < n_pos * 10 {
        attempts += 1;
        let mut s = Othello6::initial();
        while !s.is_terminal() && s.empty_count() > 10 {
            let leg = s.legal_moves();
            s = s.apply_move(leg[rng.next_usize(leg.len())]);
        }
        if s.is_terminal() || s.legal_move_count() < 2 { continue; }
        let mut best_v = -2i8;
        let mut mv_vals = Vec::new();
        let mut ok = true;
        for mv in s.legal_moves() {
            let mut nodes = 150_000u64;
            if let Some(v) = solve_othello_exact(&s.apply_move(mv), &mut nodes) {
                let u = -v;
                if u > best_v { best_v = u; }
                mv_vals.push((mv, u));
            } else {
                ok = false;
                break;
            }
        }
        if !ok { continue; }
        let rem_pos = (n_pos - count).max(1) as u64;
        let nom_ns = (pool_ns / rem_pos).max(150_000);
        let pos_budget_us = if ctrl_mode == ControllerMode166::FixedV5Eb {
            (nom_ns / 1000).max(150)
        } else {
            ((nom_ns.saturating_mul(17) / 10).min(pool_ns.max(150_000)) / 1000).max(150)
        };
        let st = run_coevol_search(&s, s.ply() as u16, pos_budget_us, ctrl_mode, obs_model, &mut obs_state, gpu_eval, count as u64 + 1, seed ^ (count as u64), false);
        pool_ns = pool_ns.saturating_sub(st.total_wall_ns);
        total_wall_ns += st.total_wall_ns;
        let chosen_u = mv_vals.iter().find(|x| x.0 == st.chosen_idx).map(|x| x.1).unwrap_or(-1);
        sum_reg += (best_v - chosen_u) as f64;
        count += 1;
    }
    println!("{}", json!({
        "lane": "othello6", "positions": count, "ctrl": ctrl_mode.name(), "obs": obs_model.kind.name(),
        "mean_exact_simple_regret": sum_reg / (count.max(1) as f64),
        "total_wall_ms": total_wall_ns as f64 / 1e6,
    }));
}

fn eval_exact_regret_ttt(
    n_pos: usize,
    seed: u64,
    budget_us: u64,
    ctrl_mode: ControllerMode166,
    obs_model: &ObserverModel166,
    gpu_eval: &BatchedGpuEval,
) {
    let mut rng = Rng64::new(seed);
    let mut obs_state = ObserverState166::new(0, 0, 0, obs_model);
    let mut sum_reg = 0.0f64;
    let mut count = 0usize;
    let mut attempts = 0usize;
    let mut pool_ns = (n_pos as u64).saturating_mul(budget_us.saturating_mul(1000));
    let mut total_wall_ns = 0u64;
    while count < n_pos && attempts < n_pos * 10 {
        attempts += 1;
        let mut s = TicTacToe::initial();
        let plies = 1 + rng.next_usize(4);
        for _ in 0..plies {
            if s.is_terminal() { break; }
            let leg = s.legal_moves();
            s = s.apply_move(leg[rng.next_usize(leg.len())]);
        }
        if s.is_terminal() || s.legal_move_count() < 2 { continue; }
        let mut best_v = -2i8;
        let mut mv_vals = Vec::new();
        for mv in s.legal_moves() {
            let u = -exact_tictactoe_value(&s.apply_move(mv));
            if u > best_v { best_v = u; }
            mv_vals.push((s.move_to_idx(mv), u));
        }
        let rem_pos = (n_pos - count).max(1) as u64;
        let nom_ns = (pool_ns / rem_pos).max(150_000);
        let pos_budget_us = if ctrl_mode == ControllerMode166::FixedV5Eb {
            (nom_ns / 1000).max(150)
        } else {
            ((nom_ns.saturating_mul(17) / 10).min(pool_ns.max(150_000)) / 1000).max(150)
        };
        let st = run_coevol_search(&s, plies as u16, pos_budget_us, ctrl_mode, obs_model, &mut obs_state, gpu_eval, count as u64 + 1, seed ^ (count as u64), false);
        pool_ns = pool_ns.saturating_sub(st.total_wall_ns);
        total_wall_ns += st.total_wall_ns;
        let chosen_u = mv_vals.iter().find(|x| x.0 == st.chosen_idx).map(|x| x.1).unwrap_or(-1);
        sum_reg += (best_v - chosen_u) as f64;
        count += 1;
    }
    println!("{}", json!({
        "lane": "tictactoe", "positions": count, "ctrl": ctrl_mode.name(), "obs": obs_model.kind.name(),
        "mean_exact_simple_regret": sum_reg / (count.max(1) as f64),
        "total_wall_ms": total_wall_ns as f64 / 1e6,
    }));
}

fn load_obs(kind_str: &str, path_str: &str) -> ObserverModel166 {
    if kind_str == "stat" || path_str == "none" {
        let k = ObserverKind::parse(kind_str).unwrap_or(ObserverKind::Stat);
        if k == ObserverKind::Stat { ObserverModel166::stat() } else { ObserverModel166::synthetic(k) }
    } else {
        ObserverModel166::load(Path::new(path_str)).expect("load QZ166OBS")
    }
}

macro_rules! dispatch_lane {
    ($lane:expr, $call:ident $(, $arg:expr)*) => {
        match $lane {
            "tictactoe" => $call("tictactoe", TicTacToe::initial() $(, $arg)*),
            "othello6" => $call("othello6", Othello6::initial() $(, $arg)*),
            "othello8" => $call("othello8", Othello8::initial() $(, $arg)*),
            "gravity_connect4" => $call("gravity_connect4", Gravity::initial() $(, $arg)*),
            "hex5" => $call("hex5", Hex::initial() $(, $arg)*),
            "chess" => $call("chess", Chess::standard() $(, $arg)*),
            "gomoku7" => $call("gomoku7", Gomoku::new_with_win(7, 4) $(, $arg)*),
            "gomoku15_omok" => $call("gomoku15_omok", Gomoku15::new(GomokuVariant::Omok) $(, $arg)*),
            "go9_cn" => $call("go9_cn", Go::new_with_rules(9, 7.5, GoRuleset::Chinese) $(, $arg)*),
            other => panic!("unknown coevol166 lane: {other}"),
        }
    };
}

fn othello_verify<const N: usize>(n: usize) {
    let mut rng = Rng64::new(16602);
    for g in 0..n {
        let mut s = crate::games::Othello::<N>::initial();
        let mut moves = Vec::new();
        let mut legal_trace = Vec::new();
        while !s.is_terminal() {
            let leg = s.legal_moves();
            let mv = leg[rng.next_usize(leg.len())];
            legal_trace.push(leg);
            moves.push(mv);
            s = s.apply_move(mv);
        }
        let final_p1 = s.outcome() * (s.current_player() as f32);
        println!("{}", json!({"game": g, "moves": moves, "legal_trace": legal_trace, "outcome_p1": final_p1}));
    }
}

pub(crate) fn cli(args: &[String]) {
    assert!(!args.is_empty(), "--coevol166 <subcommand> ...");
    match args[0].as_str() {
        "chess_codec_verify" => {
            // Count complete tuples, not just action IDs: encoding collisions
            // with different underlying native moves remain visible to Python.
            let mut tuples = std::collections::BTreeMap::new();
            let mut rng = Rng64::new(167);
            let mut plies = 0;
            for _ in 0..500 {
                let mut state = Chess::initial();
                while !state.is_terminal() {
                    let moves = state.legal_moves();
                    for &mv in &moves {
                        let under = if mv.is_promotion() && mv.promo_piece() != 4 { mv.promo_piece() } else { 0 };
                        let row = (state.current_player(), state.move_to_idx(mv), mv.from_sq(), mv.to_sq(), under);
                        *tuples.entry(row).or_insert(0u64) += 1;
                    }
                    state.apply_move_in_place_no_undo(moves[rng.next_usize(moves.len())]);
                    plies += 1;
                }
            }
            let counts: Vec<_> = tuples.into_iter().collect();
            println!("{}", json!({"seed":167, "games":500, "plies":plies, "tuples":counts}));
        }
        "othello_verify" => {
            let n: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(500);
            match args.get(2).map(String::as_str) {
                None | Some("8") => othello_verify::<8>(n),
                Some("6") => othello_verify::<6>(n),
                other => panic!("unsupported Othello board size: {other:?}"),
            }
        }
        "bench_observer" => {
            let iters: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(10_000);
            let kinds = [
                ObserverKind::Stat, ObserverKind::Mlp, ObserverKind::Lstm,
                ObserverKind::LstmResidual, ObserverKind::Ctm, ObserverKind::PlasticCtm,
                ObserverKind::CmmKoopman,
            ];
            let mut results = serde_json::Map::new();
            let x = [0.25f32; OBS_X_DIM];
            for k in kinds {
                let m = if k == ObserverKind::Stat { ObserverModel166::stat() } else { ObserverModel166::synthetic(k) };
                let mut st = ObserverState166::new(0, 1, 1, &m);
                let mut acc = 0.0f32;
                let t0 = Instant::now();
                for i in 0..iters {
                    let p = step_observer(&m, &mut st, &x, i % 3);
                    acc += p.pred_gain;
                    if i % 8 == 7 { st.observe_feedback(0.05, &m); }
                }
                let ns = t0.elapsed().as_nanos() as f64 / iters as f64;
                results.insert(k.name().to_string(), json!({
                    "params": expected_param_count(k),
                    "ns_per_tick": ns,
                    "us_per_tick": ns / 1000.0,
                    "checksum": acc,
                }));
            }
            println!("{}", json!({"schema": "origin166_observer_bench/v1", "iters": iters, "avx2_fma": crate::mcts::observer166::avx2_fma_available(), "observers": results}));
        }
        "verify_parity" => {
            let model_path = Path::new(&args[1]);
            let seq_path = Path::new(&args[2]);
            let m = ObserverModel166::load(model_path).expect("load observer");
            let seq: Value = serde_json::from_str(&std::fs::read_to_string(seq_path).unwrap()).unwrap();
            let mut out_seqs = Vec::new();
            for (si, s_item) in seq["sequences"].as_array().unwrap().iter().enumerate() {
                let mut st = ObserverState166::new(0, si as u64 + 1, si as u64 + 1, &m);
                let mut preds = Vec::new();
                for step in s_item.as_array().unwrap() {
                    let mut x = [0.0f32; OBS_X_DIM];
                    for (i, v) in step["x"].as_array().unwrap().iter().enumerate().take(OBS_X_DIM) {
                        x[i] = v.as_f64().unwrap() as f32;
                    }
                    let q_idx = step["q_id"].as_u64().unwrap() as usize;
                    let p = step_observer(&m, &mut st, &x, q_idx);
                    if let Some(fb) = step.get("feedback").and_then(Value::as_f64) {
                        st.observe_feedback(fb as f32, &m);
                    }
                    preds.push(p);
                }
                out_seqs.push(preds);
            }
            println!("{}", json!({"kind": m.kind.name(), "sequences": out_seqs}));
        }
        "counterfactual" => {
            let lane = args[1].as_str();
            let n_roots: usize = args[2].parse().unwrap();
            let seed: u64 = args[3].parse().unwrap();
            let ex = match lane { "tictactoe" => Some("minimax"), "othello6" => Some("alphabeta"), "gravity_connect4" => Some("pons"), _ => None };
            dispatch_lane!(lane, run_counterfactual_lane, n_roots, seed, ex);
        }
        "selfplay_data" => {
            let lane = args[1].as_str();
            let n_games: usize = args[2].parse().unwrap();
            let seed: u64 = args[3].parse().unwrap();
            let ctrl = ControllerMode166::parse(&args[4]).unwrap();
            let obs = load_obs(&args[5], &args[6]);
            let gpu = BatchedGpuEval::spawn(lane, &args[7], seed).expect("gpu spawn");
            let budget_us: u64 = args[8].parse().unwrap();
            dispatch_lane!(lane, run_selfplay_lane, n_games, seed, ctrl, &obs, &gpu, budget_us);
        }
        "arena" => {
            let lane = args[1].as_str();
            let n_pairs: usize = args[2].parse().unwrap();
            let seed: u64 = args[3].parse().unwrap();
            let budget_us: u64 = args[4].parse().unwrap();
            let a_ctrl = ControllerMode166::parse(&args[5]).unwrap();
            let a_obs = load_obs(&args[6], &args[7]);
            let a_gpu = BatchedGpuEval::spawn(lane, &args[8], seed).expect("gpu a");
            let b_ctrl = ControllerMode166::parse(&args[9]).unwrap();
            let b_obs = load_obs(&args[10], &args[11]);
            let b_gpu = BatchedGpuEval::spawn(lane, &args[12], seed ^ 0x777).expect("gpu b");
            let sel_tr = args.get(13).map(|s| s == "transfer").unwrap_or(false);
            dispatch_lane!(lane, run_arena_lane, n_pairs, seed, budget_us, a_ctrl, &a_obs, &a_gpu, b_ctrl, &b_obs, &b_gpu, sel_tr);
        }
        "exact_regret" => {
            let lane = args[1].as_str();
            let n_pos: usize = args[2].parse().unwrap();
            let seed: u64 = args[3].parse().unwrap();
            let budget_us: u64 = args[4].parse().unwrap();
            let ctrl = ControllerMode166::parse(&args[5]).unwrap();
            let obs = load_obs(&args[6], &args[7]);
            let gpu = BatchedGpuEval::spawn(lane, &args[8], seed).expect("gpu");
            match lane {
                "othello6" => eval_exact_regret_othello6(n_pos, seed, budget_us, ctrl, &obs, &gpu),
                "tictactoe" => eval_exact_regret_ttt(n_pos, seed, budget_us, ctrl, &obs, &gpu),
                other => panic!("exact_regret supports othello6/tictactoe, got {other}"),
            }
        }
        other => panic!("unknown --coevol166 subcommand: {other}"),
    }
}

#[cfg(test)]
mod regression167 {
    use super::*;

    #[test]
    fn counterfactual_queries_isolated_and_commit_chosen_action() {
        let model = ObserverModel166::synthetic(ObserverKind::Lstm);
        let mut initial = ObserverState166::new(1, 2, 3, &model);
        let x = [0.1; OBS_X_DIM];
        step_observer(&model, &mut initial, &x, 2);
        for (q, action) in [ComputeAction166::CpuFastBlock, ComputeAction166::FocusTop2Block,
            ComputeAction166::GpuEval].into_iter().enumerate() {
            let mut expected = initial.clone();
            let pred = step_observer(&model, &mut expected, &x, q);
            let mut state = initial.clone();
            let (mut candidates, preds) = predict_candidates(&model, &state, &x);
            assert_eq!(preds[q].mean_rel_gap_delta, pred.mean_rel_gap_delta);
            assert!(commit_candidate(&mut state, &mut candidates, action));
            assert_eq!(state.event_seq, initial.event_seq + 1);
            assert_eq!(state.h, expected.h);
            assert_eq!(state.c, expected.c);
            state.observe_feedback(pred.mean_rel_gap_delta, &model);
            assert_eq!(state.residual_ema, 0.0);
        }
    }

    #[test]
    fn event_driven_tv_nonzero_and_no_duplicate_feedback() {
        let s = TicTacToe::initial();
        let eval = Arc::new(CacheBackedEval { lane_id: lane_id_of("tictactoe"), pipe: None,
            fallback: ShortRollout { max_depth: 10, draw_value: 0.0, seed: Some(167) },
            calls: AtomicU64::new(0) });
        let engine = MctsEngine::new(s.clone(), eval.clone(), MctsConfig::evaluation(1.4));
        let mut positive = 0;
        for k in 1..=20 {
            let before = snapshot_root(&engine, &s);
            let depth = run_block(&engine, &s, eval.as_ref(), 16, None);
            let after = snapshot_root(&engine, &s);
            let x = build_telemetry_vec(&after, Some(&before), 0.0, 0, k, 0.0, 0.0, 0.0, depth);
            positive += usize::from(x[8] > 0.0);
            assert!(x[13] > 0.0);
        }
        assert!(positive > 6);
        let ctrl = ControllerState166::new(ControllerMode166::EventDrivenBlock, 100000, 1);
        assert!(!ctrl.should_invoke_observer(0.0, 0.0, false, 3));
        assert!(ctrl.should_invoke_observer(0.0, 0.0, false, 4));
        let model = ObserverModel166::stat();
        let mut state = ObserverState166::new(0, 0, s.tt_hash(), &model);
        step_observer(&model, &mut state, &[0.1; OBS_X_DIM], 1);
        state.observe_feedback(0.4, &model);
        let once = state.residual_ema;
        state.observe_feedback(0.9, &model);
        assert_eq!(once, state.residual_ema);
    }

    #[test]
    fn joseph_rls_psd_f32_ill_conditioned_and_forced_move_short_circuit() {
        const D: usize = super::super::observer166::OBS_PHI_DIM;
        let model = ObserverModel166::synthetic(ObserverKind::LstmResidual);
        let mut state = ObserverState166::new(0, 0, 0, &model);
        // Diagonal spectrum spans eight decades. Sylvester's criterion via
        // Cholesky tests strict positive definiteness of the *stored f32* P.
        for i in 0..D { state.ridge_p[i * D + i] = 10f32.powf(-8.0 * i as f32 / (D - 1) as f32); }
        let mut rng = Rng64::new(167);
        for _ in 0..10000 {
            let phi = std::array::from_fn(|_| (rng.next_usize(2001) as f32 - 1000.) / 1000.);
            state.ridge_update(&phi, 0.125);
            let mut l = [[0.0f64; D]; D];
            for i in 0..D {
                for j in 0..=i {
                    let p = state.ridge_p[i * D + j];
                    assert_eq!(p, state.ridge_p[j * D + i]);
                    let residual = f64::from(p) - (0..j).map(|k| l[i][k] * l[j][k]).sum::<f64>();
                    if i == j {
                        assert!(residual > 0.0);
                        l[i][j] = residual.sqrt();
                    } else { l[i][j] = residual / l[j][j]; }
                }
            }
        }
        let mut s = TicTacToe::initial();
        for action in [0, 1, 2, 4, 3, 5, 7, 6] { s.apply_move_in_place_no_undo(action); }
        assert_eq!(s.legal_moves(), [8]);
        let gpu = BatchedGpuEval::new_cpu_only("tictactoe", 167);
        let mut times = Vec::new();
        for _ in 0..100 {
            let start = Instant::now();
            let stats = run_coevol_search(&s, 8, 8000, ControllerMode166::EventDrivenBlock,
                &model, &mut state, &gpu, 1, 2, false);
            times.push(start.elapsed().as_nanos());
            assert_eq!((stats.chosen_idx, stats.observer_ns, stats.gpu_blocks, stats.blocks), (8, 0, 0, 0));
        }
        times.sort_unstable();
        assert!(times[50] < 5000, "median {} ns", times[50]);
    }
}

#[cfg(test)]
mod cache_tests169 {
    use super::*;
    #[test]
    fn full_identity() {
        let x = input_bytes169(&[0.1], 1, 2, &[0, 1]);
        assert_ne!(x, input_bytes169(&[0.2], 1, 2, &[0, 1]));
        assert_ne!(x, input_bytes169(&[0.1], 2, 2, &[0, 1]));
        assert_ne!(x, input_bytes169(&[0.1], 1, 3, &[0, 1]));
        assert_ne!(x, input_bytes169(&[0.1], 1, 2, &[1, 0]));
    }

    fn check<G: GameState>(lane: &str, mut s: G, n: usize) {
        for ply in 0..n {
            assert_eq!(s.model_ply169(), Some(ply as u16), "{}", lane);
            if s.is_terminal() { break; }
            let m = s.legal_moves();
            let before = s.current_player();
            s = s.apply_move(m[(ply * 17 + 1) % m.len()]);
            assert_eq!(s.current_player(), -before);
        }
    }

    #[test]
    fn ply_and_perspective() {
        for lane in ["tictactoe", "othello6", "othello8", "gravity_connect4", "hex5",
                     "chess", "gomoku7", "gomoku15_omok", "go9_cn"] {
            dispatch_lane!(lane, check, 96);
        }
        let g = Go::new_with_rules(9, 7.5, GoRuleset::Chinese);
        let pass = g.idx_to_move(81).unwrap();
        assert_eq!(g.apply_move(pass).model_ply169(), Some(1));
    }
}

#[cfg(test)]
mod pipe_tests169 {
    use super::*;

    #[derive(Default)]
    struct Sink(Vec<u8>, usize);
    impl Write for Sink {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.0.extend_from_slice(b);
            self.1 += 1;
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
    }
    #[test]
    fn same_bytes_one_write() {
        let item = json!({"planes": vec![0.125; 3825], "legal": (0..225).collect::<Vec<i32>>()});
        let req = json!({"cmd":"eval_batch", "items": vec![item;12]});
        let (mut a,mut b) = (Sink::default(),Sink::default());
        writeln!(a, "{}", req).unwrap();
        write_request169(&mut b, &req).unwrap();
        println!("169 writer calls {} -> {}, bytes {}", a.1, b.1, b.0.len());
        assert_eq!(a.0,b.0);
        assert_eq!(b.1,1);
        assert!(a.1>b.1);
    }
}
