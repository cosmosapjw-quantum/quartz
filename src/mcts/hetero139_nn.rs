//! Fixed signed feature hashing and small actual trained policy/value MLP.
use crate::game::{EvalResult, Evaluator, GameState};
use std::{collections::HashMap, path::Path};
const D: usize = 256;
pub(super) fn features<G: GameState>(s: &G) -> Vec<f32> {
    let x = s.encode_planes();
    assert!(!x.is_empty(), "native encoder absent");
    let mut y = vec![0f32; D];
    let mut nonzero = 0usize;
    for (i, v) in x.into_iter().enumerate() {
        assert!(v.is_finite());
        if v == 0. {
            continue;
        }
        nonzero += 1;
        let mut k = (i as u64).wrapping_add(0x9e3779b97f4a7c15);
        k = (k ^ (k >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        k = (k ^ (k >> 27)).wrapping_mul(0x94d049bb133111eb);
        k ^= k >> 31;
        y[(k as usize) % D] += if k >> 63 == 0 { v } else { -v };
    }
    let norm = ((nonzero as f32 / D as f32).max(1.)).sqrt();
    for v in &mut y {
        *v /= norm;
    }
    y
}
#[derive(Clone)]
pub(super) struct SmallNet {
    n: usize,
    h: usize,
    w1: Vec<f32>,
    b1: Vec<f32>,
    wp: Vec<f32>,
    bp: Vec<f32>,
    wv: Vec<f32>,
    bv: f32,
}
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
impl SmallNet {
    pub(super) fn load(p: &Path, n: usize) -> Self {
        let b = std::fs::read(p).unwrap();
        Self::from_bytes(&b,n)
    }
    pub(super) fn from_bytes(b: &[u8], n:usize)->Self{
        assert_eq!(&b[..8], b"QZ139MLP");
        let num = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap()) as usize;
        assert_eq!(num(8), D);
        let h = num(12);
        assert_eq!(h, 32);
        assert_eq!(num(16), n);
        let mut i = 20;
        let mut get = |k: usize| {
            let r = (0..k)
                .map(|j| f32::from_le_bytes(b[i + 4 * j..i + 4 * j + 4].try_into().unwrap()))
                .collect::<Vec<_>>();
            i += 4 * k;
            assert!(r.iter().all(|v| v.is_finite()));
            r
        };
        let w1 = get(h * D);
        let b1 = get(h);
        let wp = get(n * h);
        let bp = get(n);
        let wv = get(h);
        let bv = get(1)[0];
        assert_eq!(i, b.len());
        Self {
            n,
            h,
            w1,
            b1,
            wp,
            bp,
            wv,
            bv,
        }
    }
    pub(super) fn predict<G: GameState>(&self, s: &G) -> (Vec<f32>, f32) {
        assert_eq!(self.n, s.num_actions());
        let x = features(s);
        let z = (0..self.h)
            .map(|j| (dot(&self.w1[j * D..(j + 1) * D], &x) + self.b1[j]).max(0.))
            .collect::<Vec<_>>();
        let l = s.legal_moves();
        let mut counts = HashMap::new();
        for &m in &l {
            *counts.entry(s.move_to_idx(m)).or_insert(0usize) += 1;
        }
        let logits = l
            .iter()
            .map(|&m| {
                let k = s.move_to_idx(m);
                assert!(k < self.n);
                dot(&self.wp[k * self.h..(k + 1) * self.h], &z) + self.bp[k]
                    - (counts[&k] as f32).ln()
            })
            .collect::<Vec<_>>();
        let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut p = logits.iter().map(|v| (v - mx).exp()).collect::<Vec<_>>();
        let sum: f32 = p.iter().sum();
        assert!(sum > 0. && sum.is_finite());
        for v in &mut p {
            *v /= sum
        }
        (p, (dot(&self.wv, &z) + self.bv).tanh())
    }
}
impl<G: GameState> Evaluator<G> for SmallNet {
    fn evaluate(&self, s: &G) -> EvalResult<G::Move> {
        assert!(!s.is_terminal());
        let (p, v) = self.predict(s);
        let l = s.legal_moves();
        assert_eq!(p.len(), l.len());
        EvalResult {
            policy: l.into_iter().zip(p).collect(),
            value: v,
        }
    }
}
