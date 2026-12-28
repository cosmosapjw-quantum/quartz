//! Opt-in comparison. Independent native tree per decision.
use crate::game::{EvalResult, Evaluator, GameState};
use crate::games::{Gomoku15, Othello8};
use crate::mcts::{MctsConfig, MctsEngine, PreparedIteration};
use rand::{rngs::StdRng, Rng, SeedableRng};
use serde::Serialize;
use std::io::{BufWriter, Write};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::Instant;

fn cpu() -> u64 {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    assert_eq!(
        unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) },
        0
    );
    t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64
}
#[path = "depth_allocation.rs"]
pub mod allocation;
use allocation::{frontier_mode, prefers_correction, retain, Mode, Plan};

#[path = "reply_gate.rs"]
pub mod gate;
#[path = "reply_trial.rs"]
mod replies;
trait Prior<G: GameState>: Send + Sync {
    fn scores(&self, b: &G, legal: &[G::Move], correct: bool) -> Vec<(G::Move, f32, f32)>;
}

// Spatial adapter only. Eight sites per axis, two bits per site.
struct Square {
    size: usize,
    map: Vec<[[usize; 8]; 4]>,
    table: Vec<[f32; 8]>,
    direct: [f32; 8],
    corr: [f32; 8],
    bias: f32,
    shift: f32,
}
impl Square {
    fn new(n: usize) -> Self {
        let mut map = vec![[[n * n; 8]; 4]; n * n + 1];
        for p in 0..n * n {
            for (a, (dr, dc)) in [(1, 0), (0, 1), (1, 1), (1, -1)].into_iter().enumerate() {
                for (k, t) in [-4, -3, -2, -1, 1, 2, 3, 4].into_iter().enumerate() {
                    let r = (p / n) as i32 + t * dr;
                    let c = (p % n) as i32 + t * dc;
                    if (0..n as i32).contains(&r) && (0..n as i32).contains(&c) {
                        map[p][a][k] = r as usize * n + c as usize;
                    }
                }
            }
        }
        Self {
            size: n,
            map,
            table: vec![],
            direct: [0.; 8],
            corr: [0.; 8],
            bias: 0.,
            shift: 0.,
        }
    }
    fn load(&mut self, file: &str) {
        let raw = std::fs::read(file).unwrap();
        assert_eq!(raw.len(), 4 * (18 + 65536 * 8));
        let f: Vec<_> = raw
            .chunks_exact(4)
            .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
            .collect();
        assert!(f.iter().all(|x| x.is_finite()));
        self.direct.copy_from_slice(&f[0..8]);
        self.corr.copy_from_slice(&f[8..16]);
        self.bias = f[16];
        self.shift = f[17];
        self.table = f[18..]
            .chunks_exact(8)
            .map(|x| x.try_into().unwrap())
            .collect();
    }
    fn cells<G: GameState>(&self, b: &G) -> Vec<u16> {
        let planes = b.encode_planes();
        let k = self.size * self.size;
        let mut z = Vec::with_capacity(k + 1);
        for i in 0..k {
            z.push(planes[i] as u16 + 2 * planes[i + k] as u16);
        }
        z.push(3);
        z
    }
    fn encode(&self, z: &[u16], id: usize) -> [u16; 4] {
        self.map[id].map(|axis| axis.into_iter().rev().fold(0u16, |w, i| (w << 2) | z[i]))
    }
    fn infer(&self, x: [u16; 4], correct: bool) -> (f32, f32) {
        let h = x.map(|c| self.table[c as usize]);
        let mut d = self.bias;
        let mut r = self.shift;
        for j in 0..8 {
            let u = (h[0][j] + h[1][j] + h[2][j] + h[3][j]) * 0.25;
            d += self.direct[j] * u;
            if correct {
                let mut var = 0.;
                for v in h {
                    var += ((v[j] - u) * (4. / 3.)).powi(2);
                }
                r += 0.25 * self.corr[j] * var;
            }
        }
        (d, if correct { d + r } else { d })
    }
}
impl<G: GameState> Prior<G> for Square {
    fn scores(&self, b: &G, legal: &[G::Move], correct: bool) -> Vec<(G::Move, f32, f32)> {
        let z = self.cells(b);
        legal
            .iter()
            .map(|&a| {
                let (d, r) = self.infer(self.encode(&z, b.move_to_idx(a)), correct);
                (a, d, r)
            })
            .collect()
    }
}

fn corpus<G: GameState>(n: usize, seed: u64, count: usize, path: &str) {
    let enc = Square::new(n);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut file = BufWriter::new(std::fs::File::create_new(path).unwrap());
    for _ in 0..count {
        let mut b = G::initial();
        let mut game = vec![];
        while !b.is_terminal() {
            let legal = b.legal_moves();
            let a = legal[rng.gen_range(0..legal.len())];
            game.push((
                enc.encode(&enc.cells(&b), b.move_to_idx(a)),
                b.current_player(),
            ));
            b = b.apply_move(a);
        }
        let mut z = b.outcome() as i8 * b.current_player();
        if z == 0 {
            z = if rng.gen_bool(0.5) { 1 } else { -1 };
        }
        for (code, who) in game {
            for c in code {
                file.write_all(&c.to_le_bytes()).unwrap();
            }
            file.write_all(&(z as i16 * who as i16).to_le_bytes())
                .unwrap();
        }
    }
    file.flush().unwrap();
}

// Atomic flag consumes the restricted policy once, at MctsEngine::new.
// All subsequent frontier calls always use the full direct readout.
struct First<M: Copy> {
    done: AtomicBool,
    prior: EvalResult<M>,
}
impl<G: GameState> Evaluator<G> for First<G::Move> {
    fn evaluate(&self, _: &G) -> EvalResult<G::Move> {
        assert!(!self.done.swap(true, Ordering::SeqCst));
        EvalResult {
            policy: self.prior.policy.clone(),
            value: 0.,
        }
    }
}

#[derive(Serialize, Debug)]
struct Tick {
    #[serde(flatten)]
    extra: Supplement,
    player: i8,
    action: usize,
    legal: usize,
    kept: usize,
    changed: bool,
    restored_played: bool,
    active: usize,
    sims: u32,
    sumsq: u64,
    plies: u64,
    maxpath: usize,
    frontier: u32,
    deep: u32,
    skipped_below: u64,
    swaps_below: u32,
    ties: usize,
    prep: u64,
    wall: u64,
    cpu: u64,
    late: bool,
    signature: u64,
}

#[derive(Default, Serialize, Debug)]
struct Supplement {
    #[serde(skip_serializing_if = "Option::is_none")]
    guard: Option<TerminalAudit>,
    eligible: u32,
    screens: u32,
    added: u32,
    followed: u32,
    extra_visits: u32,
}
fn choose<G: GameState, P: Prior<G>>(
    b: &G,
    net: &P,
    mode: Mode,
    width: usize,
    limit: u64,
    steps: u32,
    plan: Plan,
) -> Tick {
    choose_inner(b, net, mode, width, limit, steps, plan, None)
}
#[derive(Debug, Default, Serialize)]
struct TerminalAudit {
    immediate: bool,
    inspected: usize,
    reply_tests: usize,
    represented: u32,
    rescued: u32,
}
fn choose_inner<G: GameState, P: Prior<G>>(
    b: &G,
    net: &P,
    mode: Mode,
    width: usize,
    limit: u64,
    steps: u32,
    plan: Plan,
    study: Option<(&gate::Gate, gate::Arm)>,
) -> Tick {
    choose_guarded(b, net, mode, width, limit, steps, plan, study, false)
}
fn choose_guarded<G: GameState, P: Prior<G>>(
    b: &G,
    net: &P,
    mode: Mode,
    width: usize,
    limit: u64,
    steps: u32,
    plan: Plan,
    study: Option<(&gate::Gate, gate::Arm)>,
    guarded: bool,
) -> Tick {
    let sw = Instant::now();
    let sc = cpu();
    let mut extra = Supplement::default();
    let mut added_edges = Vec::new();
    assert!(!b.is_terminal());
    let legal = b.legal_moves();
    let scores = net.scores(b, &legal, prefers_correction(mode));
    assert!(legal.iter().map(|m| *m).eq(scores.iter().map(|x| x.0)));
    // A known winning move wins even when below the nominal cutoff.
    let mut immediate = None;
    let (policy, changed) = if guarded {
        let mut g = TerminalAudit::default();
        immediate = legal.iter().copied().find(|&a| {
            g.inspected += 1;
            b.is_winning_move(a)
        });
        g.immediate = immediate.is_some();
        extra.guard = Some(g);
        let mut ranked = scores;
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        if let Some(m) = immediate {
            let j = ranked.iter().position(|x| x.0 == m).unwrap();
            if j >= width {
                ranked.swap(width - 1, j);
            }
        }
        ranked.truncate(width);
        retain(ranked, Mode::Wide, width)
    } else {
        retain(scores, mode, width)
    };
    let last = policy.last().unwrap().0;
    let kept = policy.len();
    let root = Arc::new(First {
        done: AtomicBool::new(false),
        prior: EvalResult { value: 0., policy },
    });
    let mut cfg = MctsConfig::evaluation(2.);
    cfg.root_forced_win = false; // no scan of the omitted successors at readout
    cfg.exact_terminal_value = true;
    cfg.tt_enabled = false;
    cfg.seed = Some(42);
    let tree = MctsEngine::new(b.clone(), root.clone(), cfg);
    assert!(root.done.load(Ordering::SeqCst));
    assert_eq!(tree.root.materialized_count(), kept);
    assert_eq!(tree.root.candidate_count(), kept);
    let prep = cpu() - sc;
    let mut plies = 0;
    let mut sims = 0;
    let mut frontier = 0;
    let mut deep = 0;
    let mut skipped_below = 0;
    let mut swaps_below = 0;
    let mut maxpath = 0;
    while if steps > 0 {
        sims < steps
    } else {
        cpu() - sc < limit * 78 / 100 && (sw.elapsed().as_nanos() as u64) < limit * 90 / 100
    } {
        let length = match tree.prepare_iteration_async() {
            PreparedIteration::Immediate { path, value, .. } => {
                let k = path.len();
                tree.apply_iteration_value_async(path, value);
                k
            }
            PreparedIteration::Pending(p) => {
                let k = p.path.len();
                let state = &p.leaf_state;
                let actions = state.legal_moves();
                // Rebuild the list in the current player's frame. Never inherit a parent mask.
                let local = frontier_mode(mode, plan, k);
                let scores = net.scores(state, &actions, prefers_correction(local));
                let peak = scores.iter().map(|v| v.1).fold(f32::NEG_INFINITY, f32::max);
                let (policy, swap) =
                    if let Some((g, arm)) = study.filter(|_| k == 1 && actions.len() > 4) {
                        let idx = p.path[0].edge_idx;
                        let parent = p.path[0].parent.read_edges()[idx].mv;
                        let (menu, screen, key) = if guarded && arm != gate::Arm::Fifth {
                            replies::guarded_menu(
                                net,
                                state,
                                scores,
                                g,
                                arm,
                                parent == root.prior.policy[0].0,
                                extra.guard.as_mut().unwrap(),
                            )
                        } else {
                            let use_arm = if guarded { gate::Arm::Direct } else { arm };
                            replies::menu(
                                net,
                                state,
                                scores,
                                g,
                                use_arm,
                                parent == root.prior.policy[0].0,
                            )
                        };
                        extra.eligible += 1;
                        extra.screens += u32::from(screen);
                        if let Some(m) = key {
                            added_edges.push((idx, m));
                            extra.added += 1;
                        }
                        (menu, false)
                    } else {
                        retain(scores, local, width)
                    };
                skipped_below += (actions.len() - policy.len()) as u64;
                swaps_below += u32::from(swap);
                tree.complete_iteration_async(
                    p,
                    EvalResult {
                        policy,
                        value: (0.5 * peak).tanh(),
                    },
                );
                frontier += 1;
                k
            }
        };
        assert!(length > 0);
        maxpath = maxpath.max(length);
        plies += length as u64;
        deep += u32::from(length >= 3);
        sims += 1;
    }
    let mut active = 0;
    let mut sumsq = 0;
    let mut total = 0;
    for e in tree.root.read_edges() {
        let v = e.n.load(Ordering::Acquire);
        total += v;
        sumsq += u64::from(v).pow(2);
        active += usize::from(v > 0);
    }
    for (idx, m) in added_edges {
        let e = &tree.root.read_edges()[idx];
        let visits = e
            .child
            .read_edges()
            .iter()
            .find(|x| x.mv == m)
            .expect("missing restored move")
            .n
            .load(Ordering::Acquire);
        extra.extra_visits += visits;
        extra.followed += u32::from(visits > 0);
    }
    assert!(extra.extra_visits <= sims);
    assert_eq!(sims, total);
    let max_visits = tree
        .root
        .read_edges()
        .iter()
        .map(|e| e.n.load(Ordering::Relaxed))
        .max()
        .unwrap();
    let ties = tree
        .root
        .read_edges()
        .iter()
        .filter(|e| e.n.load(Ordering::Relaxed) == max_visits)
        .count();
    let a = if let Some(win) = immediate {
        win
    } else if sims > 0 && plan != Plan::Native {
        tree.root
            .read_edges()
            .iter()
            .filter(|e| e.n.load(Ordering::Relaxed) == max_visits)
            .max_by(|a, b| a.q().total_cmp(&b.q()).then(a.p.total_cmp(&b.p)))
            .unwrap()
            .mv
    } else if sims > 0 {
        tree.best_move().unwrap()
    } else {
        root.prior.policy[0].0
    };
    assert!(root.prior.policy.iter().any(|x| x.0 == a));
    let id = b.move_to_idx(a);
    let n = legal.len();
    drop(tree);
    drop(root);
    drop(legal);
    let signature = b.tt_hash();
    let player = b.current_player();
    let service = cpu() - sc;
    let wall = sw.elapsed().as_nanos() as u64;
    Tick {
        extra,
        player,
        action: id,
        legal: n,
        kept,
        changed,
        restored_played: changed && a == last,
        active,
        sims,
        sumsq,
        plies,
        maxpath,
        frontier,
        deep,
        skipped_below,
        swaps_below,
        ties,
        prep,
        wall,
        cpu: service,
        late: steps == 0 && (wall > limit || sims == 0),
        signature,
    }
}

fn play<G: GameState>(
    n: usize,
    model: &str,
    seed: u64,
    rounds: usize,
    limit: u64,
    width: usize,
    steps: u32,
    plan: Plan,
) {
    use rand::seq::SliceRandom;
    use Mode::*;
    let mut net = Square::new(n);
    let t = Instant::now();
    let c = cpu();
    net.load(model);
    let load = cpu() - c;
    let elapsed = t.elapsed().as_nanos() as u64;
    let mut file = BufWriter::new(std::io::stdout().lock());
    let mut order = StdRng::seed_from_u64(seed ^ 3027);
    for i in 0..rounds {
        let mut rng = StdRng::seed_from_u64(seed + 17 * i as u64);
        let mut start = G::initial();
        let mut opening = vec![];
        for _ in 0..8 {
            let choices = start.legal_moves();
            let a = *choices.choose(&mut rng).unwrap();
            opening.push(start.move_to_idx(a));
            start = start.apply_move(a);
        }
        assert!(!start.is_terminal());
        let mut games = vec![
            (Restore, Wide),
            (Wide, Restore),
            (Restore, Cut),
            (Cut, Restore),
            (Cut, Wide),
            (Wide, Cut),
        ];
        if plan == Plan::Layers {
            games.extend([(Restore, Root), (Root, Restore)]);
        }
        games.shuffle(&mut order);
        for (left, right) in games {
            let mut b = start.clone();
            let mut trace = vec![];
            let mut first_late = 0i8;
            while !b.is_terminal() {
                assert!(trace.len() < 2 * n * n);
                let s = b.current_player();
                let u = choose(
                    &b,
                    &net,
                    if s == 1 { left } else { right },
                    width,
                    limit,
                    steps,
                    plan,
                );
                if u.late && first_late == 0 {
                    first_late = s;
                }
                let mv = b.idx_to_move(u.action).unwrap();
                assert!(b.legal_moves().contains(&mv));
                b = b.apply_move(mv);
                assert_eq!(b.current_player(), -s);
                trace.push(u);
            }
            let result = b.outcome() as i8 * b.current_player();
            let scored = if first_late == 0 { result } else { -first_late };
            let row = serde_json::json!({"plan":plan,"n":n,"seed":seed,"index":i,"width":width,"time":limit,"fixed":steps,"opening":opening,"plus":left,"minus":right,"result":result,"scored":scored,"trace":trace,"load_cpu":load,"load_wall":elapsed});
            writeln!(file, "{}", row).unwrap();
        }
        file.flush().unwrap();
    }
}

fn dispatch<G: GameState>(n: usize, a: &[String]) {
    let seed = a[2].parse().unwrap();
    let count = a[3].parse().unwrap();
    if a[0].starts_with("reply-") {
        return replies::dispatch::<G>(n, a, seed, count);
    }
    if a[0] == "generate" {
        corpus::<G>(n, seed, count, &a[4]);
    } else if a[0] == "predict" {
        let mut m = Square::new(n);
        m.load(&a[4]);
        let mut rng = StdRng::seed_from_u64(seed);
        for _ in 0..count {
            let x: [u16; 4] = rng.gen();
            println!("{}", serde_json::json!([x, m.infer(x, true)]));
        }
    } else {
        assert_eq!(a[0], "arena");
        let lim: u64 = a[5].parse().unwrap();
        assert!((1..=1000000).contains(&lim));
        play::<G>(
            n,
            &a[4],
            seed,
            count,
            lim * 1000,
            a[6].parse().unwrap(),
            a[7].parse().unwrap(),
            match a.get(8).map(String::as_str) {
                None | Some("native") => Plan::Native,
                Some("value") => Plan::ValueTie,
                Some("layers") => Plan::Layers,
                _ => panic!("unknown plan"),
            },
        );
    }
}

pub fn run(a: &[String]) {
    match &a[1][..] {
        "g15" => dispatch::<Gomoku15>(15, a),
        "o8" => dispatch::<Othello8>(8, a),
        _ => panic!("expected g15 or o8"),
    }
}

#[cfg(test)]
#[path = "depth_checks.rs"]
mod checks;
