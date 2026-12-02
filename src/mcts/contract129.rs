//! Exact serial graph walk and interval-certified terminal replay.
//! Retain logical visits, use identical IEEE arithmetic for moments.
use super::node::{atomic_f64_load, ArenaRef, MctsNode, PathEdge};
use super::tt::TranspositionTable;
use std::sync::atomic::Ordering::Relaxed;

pub(crate) fn next(mut k: [u64; 3], m: usize) -> [u64; 3] {
    assert!(m < 49 && (k[0] | k[1]) & (1u64 << m) == 0);
    let side = (k[2] >> 42) as usize;
    assert!(side <= 1);
    k[side] |= 1u64 << m;
    k[2] = (((k[2] & ((1u64 << 36) - 1)) << 6) | (m as u64 + 1)) | (((1 - side) as u64) << 42);
    k
}
#[derive(Clone, Copy, Debug, PartialEq)]
struct Moment {
    n: u32,
    w: f64,
    m2: f64,
}
impl Moment {
    fn from(
        n: &std::sync::atomic::AtomicU32,
        w: &std::sync::atomic::AtomicU64,
        m2: &std::sync::atomic::AtomicU64,
    ) -> Self {
        Self {
            n: n.load(Relaxed),
            w: atomic_f64_load(w),
            m2: atomic_f64_load(m2),
        }
    }
    fn push(&mut self, v: f64) {
        let n = self.n as f64;
        let w = self.w;
        self.n = self.n.checked_add(1).unwrap();
        self.w = w + v;
        if n >= 1. {
            let mu = w / n;
            let nu = (w + v) / (n + 1.);
            self.m2 += (v - mu) * (v - nu);
        }
    }
    fn store(
        self,
        n: &std::sync::atomic::AtomicU32,
        w: &std::sync::atomic::AtomicU64,
        m2: &std::sync::atomic::AtomicU64,
    ) {
        n.store(self.n, Relaxed);
        w.store(self.w.to_bits(), Relaxed);
        m2.store(self.m2.to_bits(), Relaxed);
    }
}
pub(crate) fn replay(path: &[PathEdge<usize>], leaf: f32, k: u32) {
    assert!(k > 0 && [-1., 0., 1.].contains(&leaf));
    let mut v = leaf as f64;
    for p in path.iter().rev() {
        v = -v;
        let e = &p.parent.read_edges()[p.edge_idx];
        assert_eq!(p.applied_vl, (0., 0.));
        assert_eq!(e.virtual_losses.load(Relaxed), 0);
        assert_eq!(atomic_f64_load(&e.virtual_value), 0.);
        let mut x = Moment::from(&e.n, &e.w, &e.m2);
        let mut r = Moment::from(&e.child.rtt_n, &e.child.rtt_w, &e.child.rtt_m2);
        let mut w = atomic_f64_load(&p.parent.w_total);
        for _ in 0..k {
            if x.n >= 1 {
                r.push(v);
            }
            x.push(v);
            w += v;
        }
        x.store(&e.n, &e.w, &e.m2);
        r.store(&e.child.rtt_n, &e.child.rtt_w, &e.child.rtt_m2);
        p.parent.w_total.store(w.to_bits(), Relaxed);
        let n = p.parent.n_total.load(Relaxed).checked_add(k).unwrap();
        p.parent.n_total.store(n, Relaxed);
    }
}
fn q(w: f64, n: u32) -> f32 {
    if n == 0 {
        0.
    } else {
        w as f32 / n as f32
    }
}
fn explore(c: f32, p: f32, N: u32, n: u32) -> f32 {
    c * p * (N as f32).sqrt() / (1. + n as f32)
}
// Lower/upper use the *actual* monotone rounded operations, not real-only
// endpoint monotonicity of the ratio.
fn qbounds(w: f64, n: u32, v: f64, k: u32) -> (f32, f32) {
    assert!(n > 0 && k > 0);
    let mut end = w;
    for _ in 1..k {
        end += v;
    }
    let z = [q(w, n), q(end, n), q(w, n + k - 1), q(end, n + k - 1)];
    (
        z.into_iter().fold(f32::INFINITY, f32::min),
        z.into_iter().fold(f32::NEG_INFINITY, f32::max),
    )
}
pub(crate) fn certified(
    path: &[PathEdge<usize>],
    leaf: f32,
    k: u32,
    c: f32,
    exact: bool,
    fpu: f32,
) -> bool {
    if path.is_empty()
        || k < 2
        || ![-1., 0., 1.].contains(&leaf)
        || !c.is_finite()
        || c < 0.
        || fpu > 1e-6
    {
        return false;
    }
    let mut v = leaf as f64;
    for (depth, p) in path.iter().enumerate().rev() {
        v = -v;
        let edges = p.parent.read_edges();
        if edges.len() != p.parent.candidate_count() {
            return false;
        }
        let e = &edges[p.edge_idx];
        let n = e.n.load(Relaxed);
        let N = p.parent.n_total.load(Relaxed);
        if n == 0 || n.checked_add(k).is_none() || N.checked_add(k).is_none() {
            return false;
        }
        let w = atomic_f64_load(&e.w);
        if !w.is_finite() || !e.p.is_finite() || e.p < 0. {
            return false;
        }
        let l = if exact && e.child.terminal_value.is_some() {
            -e.child.terminal_value.unwrap()
        } else {
            qbounds(w, n, v, k).0
        };
        let lo = l + explore(c, e.p, N, n + k - 1);
        if !lo.is_finite() {
            return false;
        }
        let prune = depth == 0 && edges.iter().any(|e| e.child.terminal_value != Some(1.));
        if prune && e.child.terminal_value == Some(1.) {
            return false;
        }
        for (j, r) in edges.iter().enumerate() {
            if j == p.edge_idx || prune && r.child.terminal_value == Some(1.) {
                continue;
            }
            let w = atomic_f64_load(&r.w);
            let n = r.n.load(Relaxed);
            if !w.is_finite() || !r.p.is_finite() || r.p < 0. {
                return false;
            }
            let qr = if exact && r.child.terminal_value.is_some() {
                -r.child.terminal_value.unwrap()
            } else {
                q(w, n)
            };
            let hi = qr + explore(c, r.p, N + k - 1, n);
            if !hi.is_finite() || lo < hi || lo == hi && p.edge_idx < j {
                return false;
            }
        }
    }
    true
}
pub(crate) fn audit_repeat(
    tt: &TranspositionTable<usize>,
    root_key: [u64; 3],
    path: &[PathEdge<usize>],
    leaf: ArenaRef<MctsNode<usize>>,
    k: u32,
) {
    let mut key = root_key;
    for p in path {
        tt.visit129_repeat(&p.parent, key, k);
        key = next(key, p.parent.read_edges()[p.edge_idx].mv);
    }
    tt.visit129_repeat(&leaf, key, k);
}
#[cfg(test)]
mod tests {
    use super::super::eval::UniformEval;
    use super::super::{backup, expand};
    use super::*;
    use crate::game::GameState;
    use crate::games::Gomoku;
    #[test]
    fn contract129_key_transition() {
        let mut g = Gomoku::new_with_win(7, 4);
        g.configure127(2, false);
        let mut k = g.identity127().unwrap().1;
        for m in [0, 7, 9, 22, 2, 15, 30, 38, 43, 10, 18, 35] {
            k = next(k, m);
            g.apply_move_in_place(m);
            assert_eq!(g.identity127().unwrap().1, k);
        }
    }
    #[test]
    fn contract129_bitwise_replay() {
        fn run(batched: bool) -> (u32, u64, u64, u32, u64, u64, u32, u64) {
            let tt = TranspositionTable::<usize>::new();
            let g = Gomoku::new_with_win(7, 4);
            let a = tt.get_or_create(g.tt_hash(), None);
            expand::expand_and_evaluate(&a, &g, &UniformEval, &tt, None);
            let p = PathEdge {
                parent: a,
                edge_idx: 0,
                applied_vl: (0., 0.),
            };
            let path = [p];
            for v in [0.23456789f32, -0.7132, 0., 0.91] {
                backup::backprop::<Gomoku>(&path, v);
            }
            if batched {
                replay(&path, -1., 13);
            } else {
                for _ in 0..13 {
                    backup::backprop::<Gomoku>(&path, -1.);
                }
            }
            let e = &a.read_edges()[0];
            (
                e.n.load(Relaxed),
                e.w.load(Relaxed),
                e.m2.load(Relaxed),
                e.child.rtt_n.load(Relaxed),
                e.child.rtt_w.load(Relaxed),
                e.child.rtt_m2.load(Relaxed),
                a.n_total.load(Relaxed),
                a.w_total.load(Relaxed),
            )
        }
        assert_eq!(run(false), run(true));
    }
    #[test]
    fn contract129_bounds_and_ties() {
        for n in [1, 7, 128, 1000] {
            for w in [-0.73f64, 0., 0.713, n as f64] {
                for v in [-1., 0., 1.] {
                    let (l, u) = qbounds(w, n, v, 16);
                    let mut z = w;
                    for t in 0..16 {
                        let y = q(z, n + t);
                        assert!(l <= y && y <= u);
                        z += v;
                    }
                }
            }
        }
    }
}
