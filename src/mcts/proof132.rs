//! Typed rule symmetry and finite coherent proof-purchase law.
use super::proof130::Bounds;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub(crate) struct Obs(pub i8, pub i8, pub u8);
#[derive(Clone, Copy)]
pub(crate) struct Row {
    pub feature: [u8; 4],
    pub family: u16,
    pub weight: f64,
    pub obs: [Obs; 4],
}
pub(crate) const PRICE: f64 = 1. / 64.;
include!("proof132_table.rs");
const fn perm() -> [[usize; 49]; 8] {
    let mut out = [[0; 49]; 8];
    let mut g = 0;
    while g < 8 {
        let mut m = 0;
        while m < 49 {
            let mut x = m / 7;
            let mut y = m % 7;
            if g >= 4 {
                y = 6 - y;
            }
            let mut j = 0;
            while j < g % 4 {
                let t = x;
                x = y;
                y = 6 - t;
                j += 1;
            }
            out[g][m] = 7 * x + y;
            m += 1;
        }
        g += 1;
    }
    out
}
const PERM: [[usize; 49]; 8] = perm();
pub(crate) fn orbit(k: [u64; 3]) -> [[u64; 3]; 8] {
    let mut out = [[0, 0, k[2]]; 8];
    for (g, o) in out.iter_mut().enumerate() {
        for j in 0..2 {
            let mut b = k[j];
            while b != 0 {
                let m = b.trailing_zeros() as usize;
                b &= b - 1;
                o[j] |= 1 << PERM[g][m];
            }
        }
    }
    out
}
pub(crate) fn regret(a: &[Bounds]) -> i8 {
    assert!(!a.is_empty());
    let (mut u1, mut u2) = (-1, -1);
    for b in a {
        if b.1 >= u1 {
            u2 = u1;
            u1 = b.1;
        } else {
            u2 = u2.max(b.1);
        }
    }
    a.iter()
        .map(|b| (if b.1 == u1 { u2 } else { u1 } - b.0).max(0))
        .min()
        .unwrap()
}
pub(crate) fn feature(bs: &[Bounds], pool: [usize; 2], ply: u32, viable: usize) -> [u8; 4] {
    let code = |b: Bounds| ((b.0 + 1) * 3 + b.1 + 1) as u8;
    [
        code(bs[pool[0]]),
        code(bs[pool[1]]),
        u8::from(ply >= 12),
        u8::from(viable <= 3),
    ]
}
pub(crate) fn eligible(bs: &[Bounds], i: usize) -> bool {
    !bs[i].exact() && bs[i].1 >= bs.iter().map(|b| b.0).max().unwrap() && regret(bs) > 0
}
fn refine(bs: &[Bounds], i: usize, o: Obs) -> Vec<Bounds> {
    assert!((-1..=1).contains(&o.0) && o.0 <= o.1 && o.1 <= 1 && o.2 <= 16);
    let mut a = bs.to_vec();
    let b = a[i];
    let m = Bounds(b.0.max(-o.1), b.1.min(-o.0));
    assert!(m.0 <= m.1);
    a[i] = m;
    a
}
fn selected(rows: &[Row], f: [u8; 4]) -> Vec<&Row> {
    rows.iter().filter(|r| r.feature == f).collect()
}
fn support(rows: &[&Row]) -> usize {
    rows.iter().map(|r| r.family).collect::<BTreeSet<_>>().len()
}
fn mass(rows: &[&Row]) -> f64 {
    rows.iter().map(|r| r.weight).sum()
}
fn second_gain(
    rows: &[&Row],
    bs: &[Bounds],
    pool: [usize; 2],
    first: usize,
) -> (Option<usize>, f64) {
    let rank = 1 - first / 2;
    if support(rows) < 2 || !eligible(bs, pool[rank]) {
        return (None, 0.);
    }
    let mut best = None;
    let mut v = 0.;
    let base = regret(bs);
    for j in rank * 2..rank * 2 + 2 {
        let gain = rows
            .iter()
            .map(|r| {
                let o = r.obs[j];
                r.weight
                    * (f64::from(base - regret(&refine(bs, pool[rank], o)))
                        - PRICE * f64::from(o.2))
            })
            .sum::<f64>();
        if gain > v + 1e-12 {
            best = Some(j);
            v = gain;
        }
    }
    (best, v)
}
pub(crate) fn first(
    rows: &[Row],
    feature: [u8; 4],
    bs: &[Bounds],
    pool: [usize; 2],
    two: bool,
) -> (Option<usize>, [f64; 4], usize) {
    let rows = selected(rows, feature);
    let n = support(&rows);
    let mut vals = [0.; 4];
    if n < 4 {
        return (None, vals, n);
    }
    let total = mass(&rows);
    let base = regret(bs);
    let mut best = None;
    let mut max = 0.;
    for i in 0..4 {
        let mut groups: BTreeMap<Obs, Vec<&Row>> = BTreeMap::new();
        for r in &rows {
            groups.entry(r.obs[i]).or_default().push(*r);
        }
        let mut z = 0.;
        for (o, group) in groups {
            let after = refine(bs, pool[i / 2], o);
            z += mass(&group) * (f64::from(base - regret(&after)) - PRICE * f64::from(o.2));
            if two {
                z += second_gain(&group, &after, pool, i).1;
            }
        }
        vals[i] = z / total;
        if vals[i] > max + 1e-12 {
            max = vals[i];
            best = Some(i);
        }
    }
    (best, vals, n)
}
pub(crate) fn second(
    rows: &[Row],
    f: [u8; 4],
    bs: &[Bounds],
    pool: [usize; 2],
    i: usize,
    o: Obs,
) -> (Option<usize>, usize) {
    let rows: Vec<_> = rows
        .iter()
        .filter(|r| r.feature == f && r.obs[i] == o)
        .collect();
    (second_gain(&rows, bs, pool, i).0, support(&rows))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn proof132_regret_exhaustive() {
        let i = [
            Bounds(-1, -1),
            Bounds(-1, 0),
            Bounds(-1, 1),
            Bounds(0, 0),
            Bounds(0, 1),
            Bounds(1, 1),
        ];
        let mut count = 0;
        for n in 1..=5 {
            for mut x in 0..6usize.pow(n) {
                let mut a = Vec::new();
                for _ in 0..n {
                    a.push(i[x % 6]);
                    x /= 6;
                }
                let slow = (0..a.len())
                    .map(|j| {
                        a.iter()
                            .enumerate()
                            .filter(|(k, _)| *k != j)
                            .map(|(_, v)| v.1 - a[j].0)
                            .fold(0, i8::max)
                    })
                    .min()
                    .unwrap();
                assert_eq!(regret(&a), slow);
                count += 1;
            }
        }
        assert_eq!(count, 9330);
    }
    #[test]
    fn proof132_symmetry_and_nonmyopic() {
        let k = [1, 2, 0];
        let o = orbit(k);
        assert!(o.contains(&[1 << 6, 1 << 13, 0]) || o.contains(&[1 << 6, 1 << 5, 0]));
        let a = [Bounds(-1, 0); 3];
        let rows = (0..4)
            .map(|family| Row {
                feature: [0; 4],
                family,
                weight: 1.,
                obs: [Obs(1, 1, 1), Obs(1, 1, 1), Obs(1, 1, 1), Obs(1, 1, 1)],
            })
            .collect::<Vec<_>>();
        let (g, _, _) = first(&rows, [0; 4], &a, [0, 1], false);
        assert!(g.is_none());
        let (t, v, n) = first(&rows, [0; 4], &a, [0, 1], true);
        assert!(t.is_some() && (v[t.unwrap()] - 31. / 32.).abs() < 1e-12 && n == 4);
    }
}
