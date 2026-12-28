//! Offline calibration and independent shallow reference for reply selection.
use super::gate::{choose_extra, feature, Arm, Gate};
use super::*;
use rand::seq::SliceRandom;
use serde_json::json;

fn nominee<G: GameState, P: Prior<G>>(net: &P, b: &G, v: &[(G::Move, f32, f32)]) -> usize {
    let keys: Vec<_> = v.iter().take(12).skip(4).map(|x| x.0).collect();
    let r = net.scores(b, &keys, true);
    assert!(
        !r.is_empty()
            && r.iter().map(|x| x.0).eq(keys.iter().copied())
            && r.iter().all(|x| x.2.is_finite())
    );
    let mut best = 0;
    for k in 1..r.len() {
        if r[k].2 > r[best].2 {
            best = k;
        }
    }
    4 + best
}
pub(super) fn menu<G: GameState, P: Prior<G>>(
    net: &P,
    b: &G,
    mut v: Vec<(G::Move, f32, f32)>,
    g: &Gate,
    arm: Arm,
    first: bool,
) -> (Vec<(G::Move, f32)>, bool, Option<G::Move>) {
    v.sort_by(|a, b| b.1.total_cmp(&a.1));
    let c = feature(first, v[0].1, v[3].1, v[4].1);
    let (screen, j) = choose_extra(g, arm, c, || nominee(net, b, &v));
    let extra = j.map(|i| v[i].0);
    if let Some(i) = j {
        v.swap(4, i);
    }
    v.truncate(4 + usize::from(j.is_some()));
    (retain(v, Mode::Wide, 1).0, screen, extra)
}
fn value<G: GameState, P: Prior<G>>(b: &G, net: &P) -> f32 {
    if b.is_terminal() {
        return b.outcome();
    }
    let a = b.legal_moves();
    let top = net
        .scores(b, &a, false)
        .into_iter()
        .map(|x| x.1)
        .fold(f32::NEG_INFINITY, f32::max);
    (top * 0.5).tanh()
}
#[derive(Serialize)]
struct Candidate {
    key: usize,
    w: f32,
    c: usize,
    j: usize,
    proposed: f32,
    total: usize,
    head: [f32; 3],
    values: Vec<f32>,
}
fn audit<G: GameState, P: Prior<G>>(b: &G, net: &P, all: bool) -> Vec<Candidate> {
    let mut root = net.scores(b, &b.legal_moves(), false);
    root.sort_by(|a, b| b.1.total_cmp(&a.1));
    root.truncate(4);
    let mut out = vec![];
    for (i, (a, _, _)) in root.into_iter().enumerate() {
        let key = b.move_to_idx(a);
        let r = b.apply_move(a);
        if r.is_terminal() {
            let w = -r.outcome();
            out.push(Candidate {
                key,
                w,
                c: 0,
                j: 0,
                proposed: w,
                total: 0,
                head: [0.; 3],
                values: vec![],
            });
            continue;
        }
        let mut v = net.scores(&r, &r.legal_moves(), false);
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        let total = v.len();
        let mut head = [0.; 3];
        let mut j = 0;
        let mut c = 0;
        if total > 4 {
            head = [v[0].1, v[3].1, v[4].1];
            c = feature(i == 0, head[0], head[1], head[2]);
            j = nominee(net, &r, &v);
        }
        let values: Vec<_> = v
            .iter()
            .take(if all { total } else { 4 })
            .map(|x| value(&r.apply_move(x.0), net))
            .collect();
        let w = values.iter().take(4).copied().fold(f32::INFINITY, f32::min);
        let proposed = if total <= 4 {
            w
        } else if j < values.len() {
            values[j]
        } else {
            value(&r.apply_move(v[j].0), net)
        };
        out.push(Candidate {
            key,
            w,
            c,
            j,
            proposed,
            total,
            head,
            values,
        });
    }
    out
}
fn position<G: GameState>(rng: &mut StdRng) -> (G, Vec<usize>) {
    loop {
        let mut b = G::initial();
        let mut ids = vec![];
        for _ in 0..rng.gen_range(8..=31) {
            if b.is_terminal() {
                break;
            }
            let a = *b.legal_moves().choose(rng).unwrap();
            ids.push(b.move_to_idx(a));
            b = b.apply_move(a);
        }
        if !b.is_terminal() && b.legal_moves().len() > 1 {
            return (b, ids);
        }
    }
}
fn fit<G: GameState>(net: &Square, seed: u64, count: usize) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut gate = Gate::default();
    let mut examples = vec![];
    let t = Instant::now();
    let c = cpu();
    for _ in 0..count {
        let (b, ids) = position::<G>(&mut rng);
        let v = audit(&b, net, false);
        let mut best = 0;
        for i in 1..v.len() {
            if v[i].w > v[best].w {
                best = i;
            }
        }
        let rival = v
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != best)
            .map(|(_, a)| a.w)
            .fold(f32::NEG_INFINITY, f32::max);
        for (i, a) in v.iter().enumerate() {
            if a.total > 4 {
                let loss = if i == best {
                    (rival - a.proposed).max(0.)
                } else {
                    0.
                };
                gate.see(a.c, a.j != 4, loss as f64);
            }
        }
        examples.push((ids, v));
    }
    let cpu_ns = cpu() - c;
    let wall = t.elapsed().as_nanos() as u64;
    println!(
        "{}",
        json!({"seed":seed,"gate":gate,"examples":examples,"cpu":cpu_ns,"wall":wall})
    );
}
fn diagnose<G: GameState>(net: &Square, gate: &Gate, seed: u64, count: usize) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut f = BufWriter::new(std::io::stdout().lock());
    for _ in 0..count {
        let (b, moves) = position::<G>(&mut rng);
        let v = audit(&b, net, true);
        let fixed: Vec<_> = [Arm::Direct, Arm::Fifth, Arm::Sham, Arm::Risk]
            .iter()
            .map(|&arm| {
                let t = choose_inner(
                    &b,
                    net,
                    Mode::Cut,
                    4,
                    1,
                    128,
                    Plan::Layers,
                    Some((gate, arm)),
                );
                (
                    arm,
                    t.action,
                    t.extra.eligible,
                    t.extra.screens,
                    t.extra.added,
                    t.extra.followed,
                    t.extra.extra_visits,
                )
            })
            .collect();
        writeln!(f, "{}", json!({"moves":moves,"v":v,"fixed":fixed})).unwrap();
    }
}
pub(super) fn dispatch<G: GameState>(n: usize, args: &[String], seed: u64, count: usize) {
    let mut net = Square::new(n);
    let t = Instant::now();
    let c = cpu();
    net.load(&args[4]);
    let load = (cpu() - c, t.elapsed().as_nanos() as u64);
    if args[0] == "reply-fit" {
        return fit::<G>(&net, seed, count);
    }
    let gate: Gate = serde_json::from_slice(&std::fs::read(&args[5]).unwrap()).unwrap();
    if args[0] == "reply-audit" {
        diagnose::<G>(&net, &gate, seed, count);
    } else {
        assert!(args[0] == "reply-arena" || args[0] == "reply-guard");
        let guarded = args[0] == "reply-guard";
        let micros: u64 = args[6].parse().unwrap();
        assert!((1..=1000000).contains(&micros));
        arena::<G>(&net, &gate, n, seed, count, micros * 1000, load, guarded);
    }
}
fn arena<G: GameState>(
    net: &Square,
    gate: &Gate,
    n: usize,
    seed: u64,
    rounds: usize,
    limit: u64,
    load: (u64, u64),
    guarded: bool,
) {
    use Arm::*;
    let width = 4;
    let steps = 0;
    let mut file = BufWriter::new(std::io::stdout().lock());
    let mut order = StdRng::seed_from_u64(seed ^ 88021);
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
        let mut games = if guarded {
            [
                (Risk, Direct),
                (Direct, Risk),
                (Risk, Fifth),
                (Fifth, Risk),
                (Direct, Fifth),
                (Fifth, Direct),
            ]
        } else {
            [
                (Risk, Direct),
                (Direct, Risk),
                (Risk, Fifth),
                (Fifth, Risk),
                (Risk, Sham),
                (Sham, Risk),
            ]
        };
        games.shuffle(&mut order);
        for (left, right) in games {
            let mut b = start.clone();
            let mut trace = vec![];
            let mut first_late = 0i8;
            while !b.is_terminal() {
                assert!(trace.len() < 2 * n * n);
                let s = b.current_player();
                let u = choose_guarded(
                    &b,
                    net,
                    Mode::Cut,
                    4,
                    limit,
                    0,
                    Plan::Layers,
                    Some((gate, if s == 1 { left } else { right })),
                    guarded,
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
            // The third arm checks for own wins only. Avoid exposing an internal selector as its name.
            let label = |a| match (guarded, a) {
                (true, Risk) => "GuardRisk",
                (true, Direct) => "GuardDirect",
                (true, Fifth) => "OwnOnly",
                (_, Risk) => "Risk",
                (_, Direct) => "Direct",
                (_, Sham) => "Sham",
                (_, Fifth) => "Fifth",
            };
            let row = serde_json::json!({"n":n,"seed":seed,"index":i,"width":width,"time":limit,"fixed":steps,"opening":opening,"plus":label(left),"minus":label(right),"result":result,"scored":scored,"trace":trace,"load_cpu":load.0,"load_wall":load.1});
            writeln!(file, "{}", row).unwrap();
        }
        file.flush().unwrap();
    }
}

pub(super) fn guarded_menu<G: GameState, P: Prior<G>>(
    net: &P,
    b: &G,
    mut v: Vec<(G::Move, f32, f32)>,
    g: &Gate,
    arm: Arm,
    first: bool,
    log: &mut TerminalAudit,
) -> (Vec<(G::Move, f32)>, bool, Option<G::Move>) {
    assert!(matches!(arm, Arm::Direct | Arm::Risk));
    v.sort_by(|a, b| b.1.total_cmp(&a.1));
    if let Some(j) = v.iter().position(|x| {
        log.reply_tests += 1;
        b.is_winning_move(x.0)
    }) {
        let rescue = if j >= 4 {
            log.rescued += 1;
            v.swap(4, j);
            Some(v[4].0)
        } else {
            log.represented += 1;
            None
        };
        v.truncate(4 + usize::from(rescue.is_some()));
        return (retain(v, Mode::Wide, 1).0, false, rescue);
    }
    menu(net, b, v, g, arm, first)
}
