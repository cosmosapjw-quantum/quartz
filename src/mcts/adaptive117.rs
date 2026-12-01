//! Origin117: choose a computation type, with a hard action-availability mask.
//! Bounded exact branch certificates are local to final root readout.
use crate::mcts::{
    adaptive116, proof111,
    reinvest114::{Arm, Cost},
};
use serde::Serialize;
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Policy {
    pub kind: u32,
}
impl Policy {
    pub fn from_flags(f: u32) -> Option<Self> {
        if f & (1 << 29) == 0 {
            return None;
        }
        Some(Self {
            kind: if f & (1 << 31) != 0 && f & (1 << 30) != 0 {
                32 + ((f >> 25) & 7)
            } else if f & (1 << 31) != 0 {
                16 + 8 * u32::from(f & (1 << 28) != 0) + ((f >> 25) & 7)
            } else if f & (1 << 30) != 0 {
                if f & (1 << 26) != 0 {
                    if f & (1 << 28) != 0 {
                        if f & (1 << 25) != 0 {
                            13
                        } else if f & (1 << 27) != 0 {
                            15
                        } else {
                            14
                        }
                    } else if f & (1 << 25) != 0 {
                        11
                    } else if f & (1 << 27) != 0 {
                        12
                    } else {
                        10
                    }
                } else if f & (1 << 25) != 0 && f & (1 << 27) != 0 {
                    7
                } else if f & (1 << 25) != 0 && f & (1 << 28) != 0 {
                    8
                } else if f & (1 << 27) != 0 && f & (1 << 28) != 0 {
                    9
                } else if f & (1 << 25) != 0 {
                    4
                } else if f & (1 << 27) != 0 {
                    5
                } else {
                    6
                }
            } else if f & (1 << 25) != 0 {
                3
            } else if f & (1 << 28) != 0 {
                2
            } else if f & (1 << 27) != 0 {
                1
            } else {
                0
            },
        })
    }
}
include!("adaptive117_weights.rs");
include!("calibration121_table.rs");
include!("intervention122_table.rs");
include!("dynamic123_table.rs");
const FIRST_KIND123: [u32; 4] = [11, 16, 26, 27];
#[derive(Debug, Serialize)]
pub struct Second123 {
    pub bin: usize,
    pub first_kind: u32,
    pub interval: [i8; 2],
    pub work: [u32; 2],
    pub available: [bool; 3],
    pub action: usize,
}
fn second_bin123(bounds: [i8; 2], need: u32) -> usize {
    if bounds[0] == bounds[1] {
        (bounds[0] + 3) as usize
    } else {
        usize::from(need > 0 && need <= 8)
    }
}
fn second_action123(k: u32, b: usize, available: [bool; 3]) -> usize {
    let proposed = match k {
        24 => 1,
        25 => 2,
        26 => SECOND123[0][b],
        27 => SECOND123[1][b],
        _ => 0,
    };
    if available[proposed] {
        proposed
    } else {
        0
    }
}
const KINDS122: [u32; 8] = [16, 17, 18, 19, 20, 21, 6, 11];
fn uniform122(a: u64, b: u64) -> f64 {
    let mut x = a ^ b.rotate_left(29) ^ 0x9e3779b97f4a7c15;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^= x >> 31;
    ((x >> 11) as f64) / 9007199254740992.
}
fn draw122(p: &[f64; 8], u: f64) -> usize {
    let mut cum = 0.;
    for (i, v) in p.iter().enumerate() {
        cum += v;
        if u < cum {
            return i;
        }
    }
    7
}
pub fn choose(values: [f64; 3], available: [bool; 4]) -> u32 {
    let mut best = 0;
    let mut score = 0.;
    for i in 1..4 {
        if available[i] && values[i - 1] > score {
            best = i;
            score = values[i - 1];
        }
    }
    best as u32
}
#[derive(Debug, Serialize)]
pub struct Slice119 {
    pub ordinal: usize,
    pub goal: i8,
    pub budget: u32,
    pub before: u32,
    pub paid: u32,
    pub interval: [i8; 2],
    pub work_before120: Option<[u32; 2]>,
    pub work_after120: Option<[u32; 2]>,
    pub score120: Option<f64>,
    pub prob121: Option<[f64; 4]>,
    pub cost121: Option<f64>,
}
#[derive(Debug, Serialize)]
pub struct Branch {
    pub index: usize,
    pub move_idx: usize,
    pub value: Option<i8>,
    pub goal118: Option<i8>,
    pub interval119: Option<[i8; 2]>,
    pub slices119: Vec<Slice119>,
    pub trace120: Vec<[u64; 3]>,
    pub work: proof111::LocalProofWork117,
    pub elapsed_ns: u64,
}
#[derive(Debug, Serialize)]
pub struct Check124 {
    pub index: usize,
    pub before: u32,
    pub work: [u32; 2],
    pub possible: u8,
    pub suffix: Option<usize>,
    pub suffix_possible: u8,
    pub reason: u8,
    pub stop_suffix: bool,
}
const VALUES124: [Option<f64>; 4] = [None, Some(-1.), Some(0.), Some(1.)];
// Enumerate a conservative superset, including the baseline early win.
// A return of 2 is decision irrelevance, not proof-result equivalence.
fn redundant124(arms: &mut [Arm], i: usize, vs: u8, j: Option<usize>, ws: u8) -> u8 {
    if vs == 1 {
        return 1;
    }
    assert!(arms[i].exact.is_none() && j.is_none_or(|k| arms[k].exact.is_none()));
    for (b, w) in VALUES124.into_iter().enumerate() {
        if ws & (1 << b) == 0 {
            continue;
        }
        if let Some(k) = j {
            arms[k].exact = w;
        }
        let omit = crate::mcts::causal115::recommend(arms, false);
        for (a, v) in VALUES124.into_iter().enumerate() {
            if vs & (1 << a) == 0 {
                continue;
            }
            arms[i].exact = v;
            if let Some(k) = j {
                arms[k].exact = if v == Some(1.) { None } else { w };
            }
            let r = crate::mcts::causal115::recommend(arms, false);
            if r != omit {
                arms[i].exact = None;
                if let Some(k) = j {
                    arms[k].exact = None;
                }
                return 0;
            }
        }
        arms[i].exact = None;
        if let Some(k) = j {
            arms[k].exact = None;
        }
    }
    2
}
#[derive(Debug, Serialize)]
pub struct Decision {
    pub base: adaptive116::Decision,
    pub available: [bool; 4],
    pub action: u32,
    pub candidates: Vec<usize>,
    pub features: [f64; 9],
    pub values: [f64; 3],
    pub proofs: Vec<Branch>,
    pub polarity118: Option<u32>,
    pub incumbent119: Option<usize>,
    pub choice122: Option<usize>,
    pub bin122: Option<usize>,
    pub choice123: Option<u32>,
    pub bin123: Option<usize>,
    pub second123: Option<Second123>,
    pub checks124: Vec<Check124>,
    pub guard_ns124: u64,
}
pub fn decide(
    arms: &[Arm],
    costs: &[Cost],
    visible: usize,
    legal: usize,
    paid: u64,
    policy: Policy,
    cap: u32,
    masks122: Option<(u64, u64)>,
) -> Decision {
    let base = adaptive116::decide(
        arms,
        costs,
        visible,
        legal,
        paid,
        adaptive116::Policy { kind: 0 },
        cap,
    );
    let bin122 = if (16..=23).contains(&policy.kind) {
        Some(usize::from(49 - legal.min(49) > 8) * 2 + usize::from(base.features[3] > 0.125))
    } else {
        None
    };
    let choice122 = if let Some(k) = bin122 {
        Some(match policy.kind {
            16..=21 => (policy.kind - 16) as usize,
            22 => CHOICE122[k],
            23 => {
                let (a, b) = masks122.expect("supported root");
                draw122(&DIST122[k], uniform122(a, b))
            }
            _ => unreachable!(),
        })
    } else {
        None
    };
    let bin123 = if (24..=29).contains(&policy.kind) {
        Some(2 * usize::from(base.features[4] > 0.) + usize::from(base.features[3] > 0.125))
    } else {
        None
    };
    let choice123 = bin123.map(|b| match policy.kind {
        28 => FIRST_KIND123[FIRST123[0][b]],
        29 => FIRST_KIND123[FIRST123[1][b]],
        24..=27 => policy.kind,
        _ => unreachable!(),
    });
    let policy = Policy {
        kind: choice123.unwrap_or_else(|| choice122.map_or(policy.kind, |a| KINDS122[a])),
    };
    let mut candidates: Vec<usize> = arms
        .iter()
        .take(visible)
        .enumerate()
        .filter(|(_, a)| a.exact.is_none())
        .map(|(i, _)| i)
        .collect();
    candidates.sort_unstable_by(|&i, &j| arms[j].n.cmp(&arms[i].n).then(j.cmp(&i)));
    let incumbent119 = if policy.kind >= 7 {
        crate::mcts::causal115::recommend(arms, false)
    } else {
        None
    };
    if matches!(policy.kind, 9 | 12 | 14 | 15 | 18..=21 | 26) {
        if let Some(i) = incumbent119 {
            if let Some(j) = candidates.iter().position(|&x| x == i) {
                candidates.swap(0, j);
            }
        }
    }
    if matches!(policy.kind, 24 | 25 | 27) {
        // V's first rival exactly matches legacy V. Preserve the original
        // incumbent as the optional second target even if outside top two.
        let r = candidates
            .iter()
            .copied()
            .find(|i| Some(*i) != incumbent119);
        let inc = incumbent119.filter(|i| candidates.contains(i));
        candidates.clear();
        if let Some(i) = r {
            candidates.push(i);
        }
        if let Some(i) = inc {
            candidates.push(i);
        }
    }
    candidates.truncate(2);
    let available = [true, true, base.focus.is_some(), !candidates.is_empty()];
    let mut features = [0.; 9];
    features[..7].copy_from_slice(&base.features);
    features[7] = u8::from(available[2]) as f64;
    features[8] = u8::from(available[3]) as f64;
    let values = std::array::from_fn(|j| WEIGHTS[j].iter().zip(features).map(|(a, b)| a * b).sum());
    let action = match policy.kind {
        0 => {
            if cap == 16 {
                0
            } else {
                1
            }
        }
        1 => {
            if available[2] {
                2
            } else {
                1
            }
        }
        16 => 0,
        17 => 1,
        18 | 20 | 21 | 26 => {
            if incumbent119.is_some_and(|i| candidates.contains(&i)) {
                3
            } else {
                0
            }
        }
        19 | 24 | 25 | 27 => {
            if candidates.iter().any(|i| Some(*i) != incumbent119) {
                3
            } else {
                0
            }
        }
        3..=15 | 32..=34 => {
            if available[3] {
                3
            } else {
                0
            }
        }
        _ => choose(values, available),
    };
    Decision {
        base,
        available,
        action,
        candidates,
        features,
        values,
        proofs: Vec::new(),
        incumbent119,
        choice122,
        bin122,
        choice123,
        bin123,
        second123: None,
        checks124: Vec::new(),
        guard_ns124: 0,
        polarity118: if policy.kind >= 4 {
            Some(policy.kind)
        } else {
            None
        },
    }
}
impl Decision {
    pub fn prove(&mut self, a: u64, b: u64, moves: &[usize]) {
        assert_eq!(self.action, 3);
        if let Some(k) = self.polarity118.filter(|k| (32..=34).contains(k)) {
            self.prove124(a, b, moves, k);
            return;
        }
        if let Some(k) = self.polarity118.filter(|k| (24..=27).contains(k)) {
            self.prove123(a, b, moves, k);
            return;
        }
        if let Some(k) = self.polarity118.filter(|k| (18..=21).contains(k)) {
            self.prove122(a, b, moves, k);
            return;
        }
        if let Some(k) = self.polarity118.filter(|k| *k >= 10) {
            self.prove120(a, b, moves, k);
            return;
        }
        if let Some(k) = self.polarity118.filter(|k| *k >= 7) {
            self.prove119(a, b, moves, k);
            return;
        }
        for (j, &i) in self.candidates.iter().enumerate() {
            let m = moves[i];
            assert_eq!((a | b) & (1 << m), 0);
            let start = std::time::Instant::now();
            let goal118 = self
                .polarity118
                .map(|p| if p == 4 || (p == 6 && j == 1) { -1 } else { 1 });
            let (v, work) = if let Some(goal) = goal118 {
                proof111::local_goal118(b, a | (1 << m), goal, 3, 64)
            } else {
                proof111::local_proof117(b, a | (1 << m), 2, 64)
            };
            let value = v.map(|x| -x);
            self.proofs.push(Branch {
                index: i,
                move_idx: m,
                value,
                goal118,
                interval119: None,
                slices119: Vec::new(),
                trace120: Vec::new(),
                work,
                elapsed_ns: start.elapsed().as_nanos().min(u64::MAX as u128) as u64,
            });
            if value == Some(1) {
                break;
            }
        }
    }
    // Actual resident two-stage controller. The second action is selected
    // only from the materialized first frontier, never from alternative labels.
    fn slice123(t: &mut proof111::Frontier119, g: i8, ordinal: usize) -> Option<Slice119> {
        let wb = t.pair120();
        let need = wb[usize::from(g == -1)];
        if need == 0 || need >= proof111::INF120 {
            return None;
        }
        let before = t.work.queries;
        let paid = t.run120(g, 8);
        assert!(paid > 0 && paid <= 8);
        Some(Slice119 {
            ordinal,
            goal: g,
            budget: 8,
            before,
            paid,
            interval: t.root_bounds(),
            work_before120: Some(wb),
            work_after120: Some(t.pair120()),
            score120: None,
            prob121: None,
            cost121: None,
        })
    }
    fn prove123(&mut self, a: u64, b: u64, moves: &[usize], kind: u32) {
        let inc = self.incumbent119.filter(|i| self.candidates.contains(i));
        let rival = self
            .candidates
            .iter()
            .copied()
            .find(|i| Some(*i) != self.incumbent119);
        let refute = kind == 26;
        let (i, other, g) = if refute {
            (inc.expect("feasible R"), rival, 1)
        } else {
            (rival.expect("feasible V"), inc, -1)
        };
        let m = moves[i];
        let start = std::time::Instant::now();
        assert_eq!((a | b) & (1 << m), 0);
        let mut t = proof111::Frontier119::new(b, a | (1 << m), 3);
        let mut slices = vec![Self::slice123(&mut t, g, 0).expect("fresh frontier")];
        let bounds = t.root_bounds();
        let w = t.pair120();
        let need = w[usize::from(g == -1)];
        let bin = second_bin123(bounds, need);
        let available = [
            true,
            bounds[0] != bounds[1] && need > 0 && need < proof111::INF120,
            other.is_some() && bounds != [1, 1],
        ];
        let action = second_action123(kind, bin, available);
        self.second123 = Some(Second123 {
            bin,
            first_kind: kind,
            interval: bounds,
            work: w,
            available,
            action,
        });
        if action == 1 {
            slices.push(Self::slice123(&mut t, g, 1).expect("resumable"));
        }
        let bounds = t.root_bounds();
        self.proofs.push(Branch {
            index: i,
            move_idx: m,
            value: if bounds[0] == bounds[1] {
                Some(bounds[0])
            } else {
                None
            },
            goal118: None,
            interval119: Some(bounds),
            slices119: slices,
            trace120: t.trace120(),
            work: t.work,
            elapsed_ns: start.elapsed().as_nanos().min(u64::MAX as u128) as u64,
        });
        if action == 2 {
            self.buy122(a, b, moves, other.expect("switch available"), -g, false, 1);
        }
    }
    fn prove124(&mut self, a: u64, b: u64, moves: &[usize], kind: u32) {
        let mut arms: Vec<Arm> = self
            .base
            .arms
            .iter()
            .map(|x| Arm {
                n: x.n,
                w: x.w,
                exact: x.exact,
                prior: x.prior,
            })
            .collect();
        let draw = (a | b).count_ones() + 4 >= 49;
        let mut ordinal = 0usize;
        for (j, &i) in self.candidates.iter().enumerate() {
            if arms.iter().any(|x| x.exact == Some(1.)) {
                break;
            }
            let m = moves[i];
            assert_eq!((a | b) & (1 << m), 0);
            let start = std::time::Instant::now();
            let mut t = proof111::Frontier119::new(b, a | (1 << m), 3);
            let mut slices = Vec::new();
            let mut stop_suffix = false;
            let g = if j == 0 { 1 } else { -1 };
            for quantum in [16u32, 48] {
                let before = t.work.queries;
                let wb = t.pair120();
                let need = wb[usize::from(g == -1)];
                if need == 0 || need >= proof111::INF120 {
                    break;
                }
                if before > 0 && kind >= 33 {
                    let tick = std::time::Instant::now();
                    let possible = t.possible124(64 - before);
                    let suffix = self.candidates.get(j + 1).copied();
                    let suffix_possible = if suffix.is_some() {
                        1 | 2 | 8 | if draw { 4 } else { 0 }
                    } else {
                        1
                    };
                    let reason = if possible == 1 {
                        1
                    } else if kind == 34 {
                        redundant124(&mut arms, i, possible, suffix, suffix_possible)
                    } else {
                        0
                    };
                    // If the omitted branch might end in a win, redundancy
                    // implies all suffix completions (including NONE) give the
                    // same move. Omit the suffix too, avoiding extra work.
                    stop_suffix = reason == 2 && possible & 8 != 0 && suffix.is_some();
                    self.checks124.push(Check124 {
                        index: i,
                        before,
                        work: wb,
                        possible,
                        suffix,
                        suffix_possible,
                        reason,
                        stop_suffix,
                    });
                    self.guard_ns124 = self
                        .guard_ns124
                        .saturating_add(tick.elapsed().as_nanos().min(u64::MAX as u128) as u64);
                    if reason != 0 {
                        break;
                    }
                }
                let paid = t.run124(g, quantum);
                assert!(paid > 0);
                let bounds = t.root_bounds();
                let wa = t.pair120();
                slices.push(Slice119 {
                    ordinal,
                    goal: g,
                    budget: quantum,
                    before,
                    paid,
                    interval: bounds,
                    work_before120: Some(wb),
                    work_after120: Some(wa),
                    score120: None,
                    prob121: None,
                    cost121: None,
                });
                ordinal += 1;
                if bounds[0] == bounds[1] {
                    break;
                }
            }
            let bounds = t.root_bounds();
            let value = if bounds[0] == bounds[1] {
                Some(bounds[0])
            } else {
                None
            };
            if let Some(v) = value {
                arms[i].exact = Some(v as f64);
            }
            self.proofs.push(Branch {
                index: i,
                move_idx: m,
                value,
                goal118: None,
                interval119: Some(bounds),
                slices119: slices,
                trace120: t.trace120(),
                work: t.work,
                elapsed_ns: start.elapsed().as_nanos().min(u64::MAX as u128) as u64,
            });
            if stop_suffix {
                break;
            }
        }
    }
    // Fixed intervention recipes. No learned model observes alternative outcomes.
    fn prove122(&mut self, a: u64, b: u64, moves: &[usize], kind: u32) {
        let inc = self.incumbent119;
        let rival = self.candidates.iter().copied().find(|i| Some(*i) != inc);
        let first = if kind == 19 { rival } else { inc }.expect("feasible macro");
        assert!(self.candidates.contains(&first));
        let g = if kind == 19 { -1 } else { 1 };
        self.buy122(a, b, moves, first, g, kind == 20, 0);
        if kind == 21 && !self.proofs.iter().any(|p| p.value == Some(1)) {
            if let Some(i) = rival {
                self.buy122(a, b, moves, i, -1, false, 1);
            }
        }
    }
    fn buy122(
        &mut self,
        a: u64,
        b: u64,
        moves: &[usize],
        i: usize,
        g: i8,
        resume: bool,
        ordinal: usize,
    ) {
        let m = moves[i];
        let start = std::time::Instant::now();
        assert_eq!((a | b) & (1 << m), 0);
        let mut t = proof111::Frontier119::new(b, a | (1 << m), 3);
        let mut slices = Vec::new();
        for j in 0..if resume { 2 } else { 1 } {
            let wb = t.pair120();
            let need = wb[usize::from(g == -1)];
            if need == 0 || need >= proof111::INF120 {
                break;
            }
            let before = t.work.queries;
            let paid = t.run120(g, 8);
            assert!(paid > 0);
            let bounds = t.root_bounds();
            let wa = t.pair120();
            slices.push(Slice119 {
                ordinal: ordinal + j,
                goal: g,
                budget: 8,
                before,
                paid,
                interval: bounds,
                work_before120: Some(wb),
                work_after120: Some(wa),
                score120: None,
                prob121: None,
                cost121: None,
            });
            if bounds[0] == bounds[1] {
                break;
            }
        }
        let bounds = t.root_bounds();
        assert!(!slices.is_empty());
        self.proofs.push(Branch {
            index: i,
            move_idx: m,
            value: if bounds[0] == bounds[1] {
                Some(bounds[0])
            } else {
                None
            },
            goal118: None,
            interval119: Some(bounds),
            slices119: slices,
            trace120: t.trace120(),
            work: t.work,
            elapsed_ns: start.elapsed().as_nanos().min(u64::MAX as u128) as u64,
        });
    }
    fn prove119(&mut self, a: u64, b: u64, moves: &[usize], kind: u32) {
        use proof111::Frontier119;
        let n = self.candidates.len();
        let mut trees: Vec<Option<Frontier119>> = (0..n).map(|_| None).collect();
        let mut slices: Vec<Vec<Slice119>> = (0..n).map(|_| Vec::new()).collect();
        let mut elapsed = vec![0u64; n];
        let mut ordinal = 0;
        let mut goals: Vec<i8> = (0..n)
            .map(|j| match kind {
                7 => 0,
                8 => {
                    if j == 0 {
                        1
                    } else {
                        -1
                    }
                }
                _ => {
                    if Some(self.candidates[j]) == self.incumbent119 {
                        1
                    } else {
                        -1
                    }
                }
            })
            .collect();
        let mut done = vec![false; n];
        let mut budget = 128u32;
        let mut turn = 0usize;
        while budget > 0 && done.iter().any(|x| !*x) {
            let j = if kind == 9 {
                let j = turn % n;
                turn += 1;
                j
            } else {
                done.iter().position(|x| !*x).unwrap()
            };
            if done[j] {
                continue;
            }
            let i = self.candidates[j];
            let m = moves[i];
            assert_eq!((a | b) & (1 << m), 0);
            // Upper bound exclusion is exact, not a probability cutoff.
            if kind == 9 {
                let best_lower = self
                    .base
                    .arms
                    .iter()
                    .map(|x| x.exact.map_or(-1, |v| v as i8))
                    .chain(
                        trees
                            .iter()
                            .filter_map(|t| t.as_ref().map(|x| x.root_bounds()[0])),
                    )
                    .max()
                    .unwrap_or(-1);
                if trees[j]
                    .as_ref()
                    .is_some_and(|t| t.root_bounds()[1] < best_lower)
                {
                    done[j] = true;
                    continue;
                }
            }
            let start = std::time::Instant::now();
            let t = trees[j].get_or_insert_with(|| Frontier119::new(b, a | (1 << m), 3));
            let before = t.work.queries;
            let quantum = if kind == 9 {
                budget.min(16)
            } else {
                (64 - before).min(if before == 0 { 16 } else { 48 })
            };
            if quantum == 0 {
                done[j] = true;
                continue;
            }
            let paid = t.run(goals[j], quantum);
            let bounds = t.root_bounds();
            elapsed[j] =
                elapsed[j].saturating_add(start.elapsed().as_nanos().min(u64::MAX as u128) as u64);
            slices[j].push(Slice119 {
                ordinal,
                goal: goals[j],
                budget: quantum,
                before,
                paid,
                interval: bounds,
                work_before120: None,
                work_after120: None,
                score120: None,
                prob121: None,
                cost121: None,
            });
            ordinal += 1;
            budget -= paid;
            if bounds == [1, 1] {
                break;
            }
            if bounds[0] == bounds[1] {
                done[j] = true;
                continue;
            }
            if kind == 9 {
                if paid < quantum {
                    if goals[j] != 0 {
                        goals[j] = 0;
                    } else {
                        done[j] = true;
                    }
                }
            } else if paid < quantum || t.work.queries >= 64 {
                done[j] = true;
            }
        }
        for (j, t) in trees.into_iter().enumerate() {
            if let Some(t) = t {
                let i = self.candidates[j];
                let bounds = t.root_bounds();
                self.proofs.push(Branch {
                    index: i,
                    move_idx: moves[i],
                    value: if bounds[0] == bounds[1] {
                        Some(bounds[0])
                    } else {
                        None
                    },
                    goal118: None,
                    interval119: Some(bounds),
                    slices119: std::mem::take(&mut slices[j]),
                    trace120: Vec::new(),
                    work: t.work,
                    elapsed_ns: elapsed[j],
                });
            }
        }
    }
    // Conditional readout value under a latent binary endpoint surrogate.
    // Not a calibrated probability of proof success.
    fn score120(arms: &[Arm], i: usize, g: i8, work: u32) -> f64 {
        if work == 0 || work >= proof111::INF120 || arms[i].exact.is_some() {
            return 0.;
        }
        let r = crate::mcts::causal115::recommend(arms, false).unwrap();
        let s = -(g as f64);
        let p = (1. + s * arms[i].q()) * 0.5;
        let mut hypo = arms.to_vec();
        hypo[i].exact = Some(s);
        let rp = crate::mcts::causal115::recommend(&hypo, false).unwrap();
        p * (hypo[rp].q() - hypo[r].q()).max(0.) / (work as f64)
    }
    fn predict121(
        arms: &[Arm],
        i: usize,
        g: i8,
        work: u32,
        before: u32,
        occ: usize,
    ) -> (f64, [f64; 4], f64) {
        if work == 0 || work >= proof111::INF120 || arms[i].exact.is_some() {
            return (0., [0., 0., 0., 1.], 8.);
        }
        let q = arms[i].q();
        let idx = ((((usize::from(g == -1) * 2 + usize::from(occ > 8)) * 3
            + if before == 0 {
                0
            } else if before < 32 {
                1
            } else {
                2
            })
            * 3
            + if work == 1 {
                0
            } else if work <= 8 {
                1
            } else {
                2
            })
            * 2
            + usize::from(-(g as f64) * q >= 0.0));
        let row = MODEL121[idx];
        let prob = [row[0], row[1], row[2], row[3]];
        let cost = row[4];
        let r = crate::mcts::causal115::recommend(arms, false).unwrap();
        let mut gain = 0.;
        for (j, s) in [-1., 0., 1.].into_iter().enumerate() {
            let mut hypo = arms.to_vec();
            hypo[i].exact = Some(s);
            let rp = crate::mcts::causal115::recommend(&hypo, false).unwrap();
            gain += prob[j] * (hypo[rp].q() - hypo[r].q()).max(0.);
        }
        (gain / cost, prob, cost)
    }
    fn prove120(&mut self, a: u64, b: u64, moves: &[usize], kind: u32) {
        use proof111::{Frontier119, INF120};
        let n = self.candidates.len();
        let memo: Option<proof111::Memo121> = if kind == 13 || kind == 15 {
            Some(Default::default())
        } else {
            None
        };
        let occ = (a | b).count_ones() as usize;
        let mut trees: Vec<Option<Frontier119>> = (0..n).map(|_| None).collect();
        let mut slices: Vec<Vec<Slice119>> = (0..n).map(|_| Vec::new()).collect();
        let mut elapsed = vec![0u64; n];
        let mut ordinal = 0;
        let mut budget = 128u32;
        let mut done = vec![false; n];
        while budget > 0 {
            let mut arms: Vec<Arm> = self
                .base
                .arms
                .iter()
                .map(|x| Arm {
                    n: x.n,
                    w: x.w,
                    exact: x.exact,
                    prior: x.prior,
                })
                .collect();
            for (j, t) in trees.iter().enumerate() {
                if let Some(t) = t {
                    let [l, u] = t.root_bounds();
                    if l == u {
                        arms[self.candidates[j]].exact = Some(l as f64);
                    }
                }
            }
            if arms.iter().any(|x| x.exact == Some(1.)) {
                break;
            }
            let mut pick = None::<(usize, i8, u32, Option<f64>)>;
            if kind >= 14 {
                if budget < 8 {
                    break;
                }
                let mut best = 1. / 4096.;
                for (j, &i) in self.candidates.iter().enumerate() {
                    let pair = trees[j].as_ref().map_or([1, 1], |t| t.pair120());
                    let before = trees[j].as_ref().map_or(0, |t| t.work.queries);
                    for (k, g) in [1, -1].into_iter().enumerate() {
                        let (s, _, _) = Self::predict121(&arms, i, g, pair[k], before, occ);
                        if s > best {
                            best = s;
                            pick = Some((j, g, 8, Some(s)));
                        }
                    }
                }
            } else if kind == 12 {
                let mut best = 1. / 4096.;
                for (j, &i) in self.candidates.iter().enumerate() {
                    let pair = trees[j].as_ref().map_or([1, 1], |t| t.pair120());
                    for (k, g) in [1, -1].into_iter().enumerate() {
                        let score = Self::score120(&arms, i, g, pair[k]);
                        if score > best {
                            best = score;
                            pick = Some((j, g, budget.min(8), Some(score)));
                        }
                    }
                }
            } else {
                for j in 0..n {
                    if done[j] {
                        continue;
                    }
                    let pair = trees[j].as_ref().map_or([1, 1], |t| t.pair120());
                    let g = if kind == 10 {
                        0
                    } else if j == 0 {
                        1
                    } else {
                        -1
                    };
                    let need = if g == 0 {
                        pair[0].min(pair[1])
                    } else {
                        pair[usize::from(g == -1)]
                    };
                    let before = trees[j].as_ref().map_or(0, |t| t.work.queries);
                    if need == 0 || need >= INF120 || before >= 64 {
                        done[j] = true;
                        continue;
                    }
                    pick = Some((
                        j,
                        g,
                        (64 - before).min(if before == 0 { 16 } else { 48 }),
                        None,
                    ));
                    break;
                }
            }
            let Some((j, g, quantum, score)) = pick else {
                break;
            };
            let i = self.candidates[j];
            let m = moves[i];
            assert_eq!((a | b) & (1 << m), 0);
            let start = std::time::Instant::now();
            let t = trees[j].get_or_insert_with(|| {
                if let Some(c) = &memo {
                    Frontier119::with_cache121(b, a | (1 << m), 3, c.clone())
                } else {
                    Frontier119::new(b, a | (1 << m), 3)
                }
            });
            let before = t.work.queries;
            let wb = t.pair120();
            let (prob121, cost121) = if kind >= 14 {
                let (_, p, c) =
                    Self::predict121(&arms, i, g, wb[usize::from(g == -1)], before, occ);
                (Some(p), Some(c))
            } else {
                (None, None)
            };
            let paid = t.run120(g, quantum);
            assert!(paid > 0 && paid <= budget);
            let bounds = t.root_bounds();
            let wa = t.pair120();
            elapsed[j] =
                elapsed[j].saturating_add(start.elapsed().as_nanos().min(u64::MAX as u128) as u64);
            slices[j].push(Slice119 {
                ordinal,
                goal: g,
                budget: quantum,
                before,
                paid,
                interval: bounds,
                work_before120: Some(wb),
                work_after120: Some(wa),
                score120: score,
                prob121,
                cost121,
            });
            ordinal += 1;
            budget -= paid;
            if bounds == [1, 1] {
                break;
            }
        }
        for (j, t) in trees.into_iter().enumerate() {
            if let Some(t) = t {
                let i = self.candidates[j];
                let bounds = t.root_bounds();
                self.proofs.push(Branch {
                    index: i,
                    move_idx: moves[i],
                    value: if bounds[0] == bounds[1] {
                        Some(bounds[0])
                    } else {
                        None
                    },
                    goal118: None,
                    interval119: Some(bounds),
                    slices119: std::mem::take(&mut slices[j]),
                    trace120: t.trace120(),
                    work: t.work,
                    elapsed_ns: elapsed[j],
                });
            }
        }
    }
    pub fn overlay(&self, arms: &mut [Arm]) {
        for p in &self.proofs {
            if let Some(v) = p.value {
                assert!(arms[p.index].exact.is_none() || arms[p.index].exact == Some(v as f64));
                arms[p.index].exact = Some(v as f64);
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preservation124_early_win_and_ties() {
        let mut a = [
            Arm {
                n: 12,
                w: 0.,
                exact: None,
                prior: 0.,
            },
            Arm {
                n: 4,
                w: 0.,
                exact: None,
                prior: 0.,
            },
        ];
        assert_eq!(redundant124(&mut a, 0, 1 | 8, Some(1), 1 | 2), 2);
        assert_eq!(redundant124(&mut a, 0, 1 | 2, Some(1), 1 | 8), 0);
        assert_eq!(redundant124(&mut a, 1, 1 | 2, None, 1), 2);
        assert!(a.iter().all(|x| x.exact.is_none()));
        a[0].n = 4;
        assert_eq!(redundant124(&mut a, 1, 1 | 2, None, 1), 0);
        assert_eq!(redundant124(&mut a, 0, 1 | 8, None, 1), 0);
        assert!(a.iter().all(|x| x.exact.is_none()));
    }
    #[test]
    fn dynamic123_state_and_mask() {
        assert_eq!(second_bin123([-1, 1], 9), 0);
        assert_eq!(second_bin123([-1, 1], 8), 1);
        assert_eq!(second_bin123([-1, -1], 0), 2);
        assert_eq!(second_bin123([0, 0], 0), 3);
        assert_eq!(second_bin123([1, 1], 0), 4);
        assert_eq!(second_action123(24, 0, [true, false, true]), 0);
        assert_eq!(second_action123(25, 1, [true, true, false]), 0);
        assert_eq!(second_action123(24, 1, [true, true, true]), 1);
        assert_eq!(second_action123(25, 1, [true, true, true]), 2);
        let a = [
            Arm {
                n: 10,
                w: 0.,
                exact: None,
                prior: 0.5,
            },
            Arm {
                n: 6,
                w: 0.,
                exact: None,
                prior: 0.5,
            },
        ];
        for k in 24..=27 {
            let d = decide(
                &a,
                &[Cost::default(); 2],
                2,
                43,
                1,
                Policy { kind: k },
                32,
                Some((1, 2)),
            );
            assert_eq!(d.choice123, Some(k));
            assert_eq!(d.action, 3);
        }
    }
    #[test]
    fn intervention122_masks_and_draw() {
        let a = [
            Arm {
                n: 10,
                w: 0.,
                exact: None,
                prior: 0.5,
            },
            Arm {
                n: 6,
                w: 0.,
                exact: None,
                prior: 0.5,
            },
        ];
        let cost = [Cost::default(); 2];
        for k in 16..=21 {
            let d = decide(&a, &cost, 2, 43, 1, Policy { kind: k }, 32, Some((1, 2)));
            assert_eq!(d.choice122, Some((k - 16) as usize));
            assert_eq!(
                d.action,
                if k == 16 {
                    0
                } else if k == 17 {
                    1
                } else {
                    3
                }
            );
        }
        let d = decide(
            &a[..1],
            &cost[..1],
            1,
            43,
            1,
            Policy { kind: 19 },
            32,
            Some((1, 2)),
        );
        assert_eq!(d.action, 0);
        assert_eq!(draw122(&[0.125; 8], 0.), 0);
        assert_eq!(draw122(&[0.125; 8], 0.999), 7);
        assert!((0.0..1.0).contains(&uniform122(1, 2)));
    }
    #[test]
    fn feasible_argmax_and_overlay() {
        assert_eq!(choose([0.1, 9., 8.], [true, true, false, false]), 1);
        assert_eq!(choose([-0.1, 9., 8.], [true, true, false, false]), 0);
        assert_eq!(choose([0.1, 0.1, 0.1], [true, true, true, true]), 1);
        assert_eq!(choose([0., 0., 0.5], [true, true, false, true]), 3);
        let arms = [Arm {
            n: 16,
            w: 16.,
            exact: None,
            prior: 1.,
        }];
        let d = decide(
            &arms,
            &[Cost::default()],
            1,
            45,
            1,
            Policy { kind: 1 },
            32,
            None,
        );
        assert_eq!(d.action, 1);
        assert!(!d.available[2] && d.available[3]);
        let d = decide(
            &arms,
            &[Cost::default()],
            1,
            45,
            1,
            Policy { kind: 3 },
            32,
            None,
        );
        assert_eq!(d.action, 3);
    }
}
