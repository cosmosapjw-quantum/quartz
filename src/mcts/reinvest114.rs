//! Origin114: resident root metacontroller, physical evaluator upper budget.
//! Endpoint posterior is a scheduling surrogate, not an iid MCTS theorem.
use crate::mcts::node::{atomic_f64_load, MctsEdge};
use serde::Serialize;
use std::sync::atomic::Ordering;

#[derive(Clone, Copy, Debug, Default)]
pub struct Cost {
    pub attempts: u32,
    pub paid: u32,
}
impl Cost {
    pub fn estimate(self) -> f64 {
        (self.paid as f64 + 1.) / (self.attempts as f64 + 2.)
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Arm {
    pub n: u32,
    pub w: f64,
    pub exact: Option<f64>,
    pub prior: f32,
}
impl Arm {
    pub fn from_edge<M: Copy + Send + Sync + 'static>(e: &MctsEdge<M>) -> Self {
        Self {
            n: e.n.load(Ordering::Acquire),
            w: atomic_f64_load(&e.w),
            exact: e.child.terminal_value.map(|x| -(x as f64)),
            prior: e.p,
        }
    }
    pub fn q(self) -> f64 {
        self.exact
            .unwrap_or((self.w / (self.n as f64 + 2.)).clamp(-1., 1.))
    }
}
fn h(p: f64) -> f64 {
    if p <= 0. || p >= 1. {
        0.
    } else {
        -p * p.ln() - (1. - p) * (-p).ln_1p()
    }
}
/// Expected gain in max posterior mean, and predictive information, both
/// under the same symmetric-pseudocount endpoint model.
pub fn scores(a: Arm, other: f64) -> (f64, f64) {
    if a.exact.is_some() {
        return (0., 0.);
    }
    let q = a.q();
    let p = (1. + q) * 0.5;
    let plus = ((a.w + 1.) / (a.n as f64 + 3.)).clamp(-1., 1.);
    let minus = ((a.w - 1.) / (a.n as f64 + 3.)).clamp(-1., 1.);
    let kg = p * other.max(plus) + (1. - p) * other.max(minus) - other.max(q);
    let info = h(p) - p * h((1. + plus) * 0.5) - (1. - p) * h((1. + minus) * 0.5);
    (kg.max(0.), info.max(0.))
}
pub fn exact_win(a: &[Arm]) -> Option<usize> {
    a.iter().position(|v| v.exact == Some(1.))
}
/// All modes share known-win priority and dominated exact-loss exclusion.
/// V uses visits; Q/J/K/H use the same posterior mean readout.
pub fn recommend(a: &[Arm], mode: u32) -> Option<usize> {
    if let Some(i) = exact_win(a) {
        return Some(i);
    }
    let viable = a.iter().any(|x| x.exact != Some(-1.));
    let all_known = a.iter().all(|x| x.exact.is_some());
    a.iter()
        .enumerate()
        .filter(|(_, x)| !viable || x.exact != Some(-1.))
        .max_by(|(i, x), (j, y)| {
            let o = if mode == 1 && !all_known {
                x.n.cmp(&y.n)
            } else {
                x.q().total_cmp(&y.q())
            };
            o.then_with(|| x.n.cmp(&y.n))
                .then_with(|| x.prior.total_cmp(&y.prior))
                .then_with(|| i.cmp(j))
        })
        .map(|(i, _)| i)
}
pub fn other_best(a: &[Arm], i: usize) -> f64 {
    a.iter()
        .enumerate()
        .filter(|(j, _)| *j != i)
        .map(|(_, x)| x.q())
        .fold(-1., f64::max)
}
pub fn priority(mode: u32, a: Arm, other: f64, c: Cost) -> f64 {
    let (kg, info) = scores(a, other);
    match mode {
        3 => kg,
        4 => kg / (0.125 + c.estimate()),
        5 => info / (0.125 + c.estimate()),
        _ => 0.,
    }
}
/// J/K/H direct one additional resident MCTS visit; otherwise normal PUCT.
/// Unmaterialized edges cannot be forced. Exact arms are not purchased.
pub fn choose(a: &[Arm], costs: &[Cost], visible: usize, mode: u32, t: u32) -> Option<usize> {
    if mode < 3 || t < 16 {
        return None;
    }
    // Top-two values allow all one-step scores in O(n), not O(n^2).
    let mut best = (-1., usize::MAX);
    let mut second = -1.;
    for (i, x) in a.iter().enumerate() {
        let v = x.q();
        if v > best.0 {
            second = best.0;
            best = (v, i);
        } else if v > second {
            second = v;
        }
    }
    a.iter()
        .enumerate()
        .take(visible)
        .filter(|(_, x)| x.exact.is_none())
        .map(|(i, &x)| {
            let other = if i == best.1 { second } else { best.0 };
            (i, priority(mode, x, other, costs[i]))
        })
        .filter(|(_, score)| *score > 1e-12)
        .max_by(|(i, x), (j, y)| {
            x.total_cmp(y)
                .then_with(|| a[*i].prior.total_cmp(&a[*j].prior))
                .then_with(|| j.cmp(i))
        })
        .map(|(i, _)| i)
}

#[derive(Debug, Serialize)]
pub struct Step {
    pub t: u32,
    pub arm: usize,
    pub move_idx: usize,
    pub forced: u32,
    pub n_before: u32,
    pub n_after: u32,
    pub w_before: f64,
    pub w_after: f64,
    pub reward: f64,
    pub paid_before: u64,
    pub nn: u64,
    pub q: f64,
    pub cost_est: f64,
    pub kg: f64,
    pub info: f64,
    pub score: f64,
    pub exact: bool,
    pub recommend_before: Option<usize>,
    pub recommend_after: Option<usize>,
    pub visible: usize,
    pub eligible_nonloss115:bool,
}
#[derive(Debug, Serialize)]
pub struct Receipt {
    pub mode: u32,
    pub cap: u64,
    pub visit_cap: u32,
    pub initial_paid: u64,
    pub paid: u64,
    pub visits: u32,
    pub reason: &'static str,
    pub recommended_idx: usize,
    #[serde(rename = "move")]
    pub move_idx: usize,
    pub known: usize,
    pub materialized: usize,
    pub legal: usize,
    pub steps: Vec<Step>,
    pub policy115:Option<crate::mcts::causal115::Policy>,
    pub policy116:Option<crate::mcts::adaptive116::Policy>,
    pub decision116:Option<crate::mcts::adaptive116::Decision>,
    pub policy117:Option<crate::mcts::adaptive117::Policy>,
    pub decision117:Option<crate::mcts::adaptive117::Decision>,
    pub prefix125:Option<super::prefix125::Prefix>,
}

#[cfg(test)]
mod tests {
    use super::*;
    fn a(n: u32, w: f64, exact: Option<f64>) -> Arm {
        Arm {
            n,
            w,
            exact,
            prior: 0.1,
        }
    }
    #[test]
    fn endpoint_and_known_values() {
        let x = a(2, -2., None);
        let y = a(1, -1., None);
        let (gx, ix) = scores(x, y.q());
        let (gy, iy) = scores(y, x.q());
        assert!((gx - 1. / 30.).abs() < 1e-12 && gy < 1e-12 && ix < iy);
        assert_eq!(
            recommend(&[a(100, 90., None), a(0, 0., Some(1.))], 1),
            Some(1)
        );
        assert_eq!(
            recommend(&[a(100, -100., Some(-1.)), a(0, 0., None)], 1),
            Some(1)
        );
        let z = [x, y];
        let c = [Cost::default(); 2];
        assert_eq!(choose(&z, &c, 2, 3, 15), None);
        assert_eq!(choose(&z, &c, 2, 3, 16), Some(0));
        assert_eq!(choose(&z, &c, 2, 5, 16), Some(1));
        assert_eq!(choose(&z, &c, 1, 5, 16), Some(0));
        for n in 0..8 {
            for k in 0..=n {
                let w = 2. * k as f64 - n as f64;
                for n2 in 0..8 {
                    for k2 in 0..=n2 {
                        let y = a(n2, 2. * k2 as f64 - n2 as f64, None);
                        let (g, i) = scores(a(n, w, None), y.q());
                        assert!(g >= 0. && i >= 0. && g.is_finite() && i.is_finite());
                    }
                }
            }
        }
    }
}
