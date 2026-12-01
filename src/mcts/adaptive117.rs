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
            kind: if f & (1 << 30) != 0 {
                if f & (1 << 25) != 0 {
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
pub struct Branch {
    pub index: usize,
    pub move_idx: usize,
    pub value: Option<i8>,
    pub goal118: Option<i8>,
    pub work: proof111::LocalProofWork117,
    pub elapsed_ns: u64,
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
    let base = adaptive116::decide(
        arms,
        costs,
        visible,
        legal,
        paid,
        adaptive116::Policy { kind: 0 },
        cap,
    );
    let mut candidates: Vec<usize> = arms
        .iter()
        .take(visible)
        .enumerate()
        .filter(|(_, a)| a.exact.is_none())
        .map(|(i, _)| i)
        .collect();
    candidates.sort_unstable_by(|&i, &j| arms[j].n.cmp(&arms[i].n).then(j.cmp(&i)));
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
        3..=6 => {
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
                work,
                elapsed_ns: start.elapsed().as_nanos().min(u64::MAX as u128) as u64,
            });
            if value == Some(1) {
                break;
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
        let d = decide(&arms, &[Cost::default()], 1, 45, 1, Policy { kind: 1 }, 32);
        assert_eq!(d.action, 1);
        assert!(!d.available[2] && d.available[3]);
        let d = decide(&arms, &[Cost::default()], 1, 45, 1, Policy { kind: 3 }, 32);
        assert_eq!(d.action, 3);
    }
}
