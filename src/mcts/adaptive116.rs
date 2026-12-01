//! Exact readout ablations and a bounded, causal-utility-trained acquisition action.
use crate::mcts::reinvest114::{Arm, Cost};
use serde::Serialize;
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Policy {
    pub kind: u32,
}
impl Policy {
    pub fn from_flags(f: u32) -> Option<Self> {
        if f & (1 << 24) == 0 {
            return None;
        }
        let kind = if f & (1 << 26) != 0 {
            4
        } else if f & (1 << 25) != 0 {
            3
        } else if f & (1 << 28) != 0 {
            2
        } else if f & (1 << 27) != 0 {
            1
        } else {
            0
        };
        Some(Self { kind })
    }
}
include!("adaptive116_weights.rs");
/// Two draws from one beta-Bernoulli endpoint surrogate, not iid MCTS.
pub fn kg2(a: Arm, m: f64) -> f64 {
    if a.exact.is_some() {
        return 0.;
    }
    let n = a.n as f64;
    let alpha = (n + 2. + a.w) * 0.5;
    let beta = (n + 2. - a.w) * 0.5;
    let d = (n + 2.) * (n + 3.);
    let z = (alpha * (alpha + 1.) * m.max((a.w + 2.) / (n + 4.))
        + 2. * alpha * beta * m.max(a.w / (n + 4.))
        + beta * (beta + 1.) * m.max((a.w - 2.) / (n + 4.)))
        / d
        - m.max(a.q());
    z.max(0.)
}
#[derive(Clone, Debug, Serialize)]
pub struct SnapshotArm {
    pub n: u32,
    pub w: f64,
    pub exact: Option<f64>,
    pub prior: f32,
    pub paid: u32,
}
#[derive(Debug, Serialize)]
pub struct Decision {
    pub at: u32,
    pub action: u32,
    pub focus: Option<usize>,
    pub features: [f64; 7],
    pub values: [f64; 2],
    pub visible: usize,
    pub legal: usize,
    pub paid: u64,
    pub arms: Vec<SnapshotArm>,
}
pub fn predict(x: &[f64; 7]) -> [f64; 2] {
    std::array::from_fn(|j| WEIGHTS[j].iter().zip(x).map(|(a, b)| a * b).sum())
}
pub fn select_action(v: [f64; 2]) -> u32 {
    if v[0] > 0. && v[0] >= v[1] {
        1
    } else if v[1] > 0. {
        2
    } else {
        0
    }
}
pub fn decide(
    arms: &[Arm],
    costs: &[Cost],
    visible: usize,
    legal: usize,
    paid: u64,
    policy: Policy,
    cap: u32,
) -> Decision {
    let mut visits: Vec<u32> = arms
        .iter()
        .filter(|a| a.exact != Some(-1.))
        .map(|a| a.n)
        .collect();
    visits.sort_unstable_by(|a, b| b.cmp(a));
    let gap = visits.first().copied().unwrap_or(0) - visits.get(1).copied().unwrap_or(0);
    let mut qs: Vec<f64> = arms
        .iter()
        .filter(|a| a.exact != Some(-1.))
        .map(|a| a.q())
        .collect();
    qs.sort_unstable_by(|a, b| b.total_cmp(a));
    let qgap = if qs.len() >= 2 { qs[0] - qs[1] } else { 0. };
    let mut maxkg: f64 = 0.;
    let mut best_score = 1e-12;
    let mut focus = None;
    for (i, &a) in arms.iter().enumerate().take(visible) {
        if a.exact.is_some() {
            continue;
        }
        let other = crate::mcts::reinvest114::other_best(arms, i);
        let g = kg2(a, other);
        maxkg = maxkg.max(g);
        let score = g / (0.125 + costs[i].estimate());
        // Stable first-index tie; no forced selection at zero KG.
        if score > best_score {
            best_score = score;
            focus = Some(i);
        }
    }
    let known = arms.iter().filter(|a| a.exact.is_some()).count();
    let features = [
        1.,
        (49 - legal.min(49)) as f64 / 49.,
        paid as f64 / 17.,
        gap as f64 / 16.,
        known as f64 / (arms.len().max(1) as f64),
        qgap / 2.,
        maxkg,
    ];
    let values = predict(&features);
    let action = match policy.kind {
        0 => {
            if cap == 16 {
                0
            } else {
                1
            }
        }
        1 => 2,
        2 => select_action(values),
        _ => 1,
    };
    Decision {
        at: 16,
        action,
        focus,
        features,
        values,
        visible,
        legal,
        paid,
        arms: arms
            .iter()
            .zip(costs)
            .map(|(a, c)| SnapshotArm {
                n: a.n,
                w: a.w,
                exact: a.exact,
                prior: a.prior,
                paid: c.paid,
            })
            .collect(),
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn a(n: u32, w: f64) -> Arm {
        Arm {
            n,
            w,
            exact: None,
            prior: 0.1,
        }
    }
    #[test]
    fn nonmyopic_witness_and_gate() {
        let x = a(0, 0.);
        let y = a(1, -1.);
        assert!(crate::mcts::reinvest114::scores(x, y.q()).0 < 1e-12);
        assert!((kg2(x, y.q()) - 1. / 18.).abs() < 1e-12);
        assert_eq!(select_action([0., 0.]), 0);
        assert_eq!(select_action([0.1, 0.1]), 1);
        assert_eq!(select_action([-0.1, 0.1]), 2);
        let d = decide(
            &[x, y],
            &[Cost::default(); 2],
            2,
            45,
            2,
            Policy { kind: 1 },
            32,
        );
        assert_eq!(d.action, 2);
        assert!(d.focus.is_some());
        let d = decide(
            &[x, y],
            &[Cost::default(); 2],
            0,
            45,
            2,
            Policy { kind: 1 },
            32,
        );
        assert!(d.focus.is_none());
    }
}
