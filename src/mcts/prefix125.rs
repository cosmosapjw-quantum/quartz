//! Fixed-horizon prefix certificates, exact proof purchase and deferred overlay.
use super::{
    adaptive117::{self, Branch, Decision, Policy, Slice119},
    proof111,
    reinvest114::{Arm, Cost},
};
use serde::Serialize;
#[derive(Debug, Serialize)]
pub struct Purchase {
    pub at: u32,
    pub rank: usize,
    pub index: usize,
    pub stable: usize,
}
#[derive(Debug, Default, Serialize)]
pub struct Prefix {
    pub purchases: Vec<Purchase>,
    pub checks: u32,
    pub certified: bool,
    pub stop_at: u32,
    pub full: bool,
}
pub fn rank(a: &[Arm], visible: usize) -> Vec<usize> {
    let mut q: Vec<_> = a
        .iter()
        .take(visible)
        .enumerate()
        .filter(|(_, x)| x.exact.is_none())
        .map(|(i, _)| i)
        .collect();
    q.sort_unstable_by(|&i, &j| (a[j].n, j).cmp(&(a[i].n, i)));
    q
}
pub fn stable(a: &[Arm], q: &[usize], r: u32) -> usize {
    let mut k = 0;
    for (j, &i) in q.iter().take(2).enumerate() {
        if q[j + 1..]
            .iter()
            .all(|&v| (a[i].n, i) > (a[v].n.saturating_add(r), v))
        {
            k += 1;
        } else {
            break;
        }
    }
    k
}
pub fn invariant(a: &[Arm], r: u32) -> bool {
    if a.iter().any(|x| x.exact == Some(1.)) {
        return true;
    }
    let Some(i) = super::causal115::recommend(a, false) else {
        return false;
    };
    let all = a.iter().all(|x| x.exact.is_some());
    a.iter().enumerate().all(|(j, x)| {
        let eligible = if all {
            x.exact == a[i].exact
        } else {
            x.exact != Some(-1.)
        };
        j == i || !eligible || (a[i].n, i) > (x.n.saturating_add(r), j)
    })
}
fn buy(a: u64, b: u64, m: usize, i: usize, rank: usize, ordinal: usize) -> Branch {
    let start = std::time::Instant::now();
    assert_eq!((a | b) & (1 << m), 0);
    let mut t = proof111::Frontier119::new(b, a | (1 << m), 3);
    let g = if rank == 0 { 1 } else { -1 };
    let mut slices = Vec::new();
    for quantum in [16, 48] {
        let before = t.work.queries;
        let wb = t.pair120();
        let need = wb[usize::from(g == -1)];
        if need == 0 || need >= proof111::INF120 {
            break;
        }
        let paid = t.run124(g, quantum);
        assert!(paid > 0);
        let bounds = t.root_bounds();
        slices.push(Slice119 {
            ordinal: ordinal + slices.len(),
            goal: g,
            budget: quantum,
            before,
            paid,
            interval: bounds,
            work_before120: Some(wb),
            work_after120: Some(t.pair120()),
            score120: None,
            prob121: None,
            cost121: None,
        });
        if bounds[0] == bounds[1] {
            break;
        }
    }
    let bounds = t.root_bounds();
    Branch {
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
    }
}
// Called only in the original serial resident loop. Branches are pure local
// computations and are not overlaid until final readout.
pub fn advance(
    arms: &[Arm],
    costs: &[Cost],
    visible: usize,
    legal: usize,
    paid: u64,
    t: u32,
    kind: u32,
    masks: (u64, u64),
    moves: &[usize],
    pre: &mut Vec<Branch>,
    log: &mut Prefix,
    supported: bool,
) -> Option<Decision> {
    let full = supported && visible == legal && arms.len() == legal;
    let end = if kind == 37 { 8 } else { 16 };
    if t == 0 || t > end || t < end && (!full || kind == 37) {
        return None;
    }
    log.checks += 1;
    log.full = full;
    let q = rank(arms, visible);
    let count = q.len().min(2);
    let k = if t == end {
        count
    } else {
        stable(arms, &q, end - t)
    };
    let limit = if kind == 35 && k != count { 0 } else { k };
    assert!(pre
        .iter()
        .enumerate()
        .all(|(j, p)| q.get(j) == Some(&p.index)));
    while pre.len() < limit && !pre.iter().any(|p| p.value == Some(1)) {
        let j = pre.len();
        let i = q[j];
        let ordinal = pre.iter().map(|p| p.slices119.len()).sum();
        pre.push(buy(masks.0, masks.1, moves[i], i, j, ordinal));
        log.purchases.push(Purchase {
            at: t,
            rank: j,
            index: i,
            stable: k,
        });
    }
    let mut h = arms.to_vec();
    for p in pre.iter() {
        if let Some(v) = p.value {
            h[p.index].exact = Some(v as f64);
        }
    }
    let won = pre.iter().any(|p| p.value == Some(1));
    let safe = full && (won || (pre.len() == count && k == count && invariant(&h, end - t)));
    if t != end && !safe {
        return None;
    }
    let mut d = adaptive117::decide(
        arms,
        costs,
        visible,
        legal,
        paid,
        Policy { kind: 32 },
        32,
        Some(masks),
    );
    assert_eq!(d.candidates, q[..count]);
    d.base.at = t;
    d.proofs = std::mem::take(pre);
    log.certified = kind != 37 && t < 16 && safe;
    log.stop_at = t;
    Some(d)
}
#[cfg(test)]
mod tests {
    use super::*;
    fn a(n: u32, e: Option<f64>) -> Arm {
        Arm {
            n,
            w: 0.,
            exact: e,
            prior: 0.,
        }
    }
    #[test]
    fn prefix125_ties_and_exact_overlay() {
        let mut v = [a(8, None), a(5, None), a(2, None), a(1, Some(-1.))];
        assert_eq!(stable(&v, &rank(&v, 4), 3), 0);
        assert_eq!(stable(&v, &rank(&v, 4), 2), 2);
        assert!(!invariant(&v, 3));
        assert!(invariant(&v, 2));
        v[0].exact = Some(-1.);
        assert!(!invariant(&v, 3));
        assert!(invariant(&v, 2));
        v[2].exact = Some(1.);
        assert!(invariant(&v, 100));
        let v = [a(4, Some(-1.)), a(1, Some(0.)), a(0, Some(-1.))];
        assert!(invariant(&v, 99));
    }
}
