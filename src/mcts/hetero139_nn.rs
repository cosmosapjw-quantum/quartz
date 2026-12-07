//! Fixed signed feature hashing and small actual trained policy/value MLP.
//!
//! Origin159 additions (the inherited behaviour is the default):
//! * the hidden width comes from the QZ139MLP header and must belong to the
//!   declared family `WIDTHS159`;
//! * `QUARTZ159_EVAL=transposed` selects a value-identical evaluation kernel:
//!   column-major zero-skipping accumulation (each output keeps its own ascending
//!   addition order), one legal-move generation and hash-free alias counts;
//! * `QUARTZ159_EVAL_PROFILE=1` accumulates evaluator wall time and reports it on
//!   stderr at process exit (diagnostic only).
use crate::game::{EvalResult, Evaluator, GameState};
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;
use std::{collections::HashMap, path::Path};
const D: usize = 256;
#[allow(dead_code)]
pub(super) const WIDTHS159: [usize; 7] = [2, 4, 8, 16, 32, 64, 128]; // Origin161: upward widths 64, 128 (R07)

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kernel159 {
    Reference,
    Transposed,
}
fn kernel159() -> Kernel159 {
    static KERNEL: OnceLock<Kernel159> = OnceLock::new();
    *KERNEL.get_or_init(|| match std::env::var("QUARTZ159_EVAL").as_deref() {
        Ok("transposed") => Kernel159::Transposed,
        Ok("reference") | Err(_) => Kernel159::Reference,
        Ok(other) => panic!("unknown QUARTZ159_EVAL value: {other}"),
    })
}
static PROFILE_CALLS159: AtomicU64 = AtomicU64::new(0);
static PROFILE_FEATURE_NS159: AtomicU64 = AtomicU64::new(0);
static PROFILE_FORWARD_NS159: AtomicU64 = AtomicU64::new(0);
extern "C" fn profile_dump159() {
    eprintln!(
        "{{\"quartz159_eval_profile\":{{\"module\":\"{}\",\"kernel\":\"{}\",\"calls\":{},\"feature_ns\":{},\"forward_ns\":{}}}}}",
        module_path!(),
        if kernel159() == Kernel159::Transposed { "transposed" } else { "reference" },
        PROFILE_CALLS159.load(Ordering::Relaxed),
        PROFILE_FEATURE_NS159.load(Ordering::Relaxed),
        PROFILE_FORWARD_NS159.load(Ordering::Relaxed)
    );
}
fn profile159() -> bool {
    static PROFILE: OnceLock<bool> = OnceLock::new();
    *PROFILE.get_or_init(|| {
        let on = std::env::var("QUARTZ159_EVAL_PROFILE").as_deref() == Ok("1");
        if on {
            unsafe {
                libc::atexit(profile_dump159);
            }
        }
        on
    })
}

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
/// Origin160 switch `QUARTZ160_FEATURES=table` (or `QUARTZ160_V=1`): the signed bucket of
/// every input index is read from a lazily grown table and the encoder writes into a
/// reused buffer. Addends, their order and the normalization are those of `features`,
/// so the feature vector is bit-identical.
fn features_table160() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("QUARTZ160_FEATURES").as_deref() == Ok("table")
            || std::env::var("QUARTZ160_V").as_deref() == Ok("1")
            || crate::mcts::memory152::memory153::memory154::v2_161()
    })
}
#[derive(Default)]
struct Features160 {
    planes: Vec<f32>,
    table: Vec<(u16, bool)>,
}
thread_local! {
    static FEATURES160: RefCell<Features160> = RefCell::new(Features160::default());
}
fn bucket160(i: usize) -> (u16, bool) {
    let mut k = (i as u64).wrapping_add(0x9e3779b97f4a7c15);
    k = (k ^ (k >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    k = (k ^ (k >> 27)).wrapping_mul(0x94d049bb133111eb);
    k ^= k >> 31;
    (((k as usize) % D) as u16, k >> 63 != 0)
}
pub(super) fn features160<G: GameState>(s: &G) -> Vec<f32> {
    FEATURES160.with(|cell| {
        let sc = &mut *cell.borrow_mut();
        // An empty buffer selects every encoder's full (non-incremental) path, exactly as
        // `encode_planes` does with a new vector; only the allocation is reused.
        sc.planes.clear();
        s.encode_planes_into(&mut sc.planes);
        if sc.planes.is_empty() {
            // encoders that override only `encode_planes`
            sc.planes = s.encode_planes();
        }
        assert!(!sc.planes.is_empty(), "native encoder absent");
        while sc.table.len() < sc.planes.len() {
            let i = sc.table.len();
            sc.table.push(bucket160(i));
        }
        let mut y = vec![0f32; D];
        let mut nonzero = 0usize;
        for (&v, &(b, negative)) in sc.planes.iter().zip(&sc.table) {
            assert!(v.is_finite());
            if v == 0. {
                continue;
            }
            nonzero += 1;
            y[b as usize] += if negative { -v } else { v };
        }
        let norm = ((nonzero as f32 / D as f32).max(1.)).sqrt();
        for v in &mut y {
            *v /= norm;
        }
        y
    })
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
    /// Column-major first layer: `w1t[i * h + j] == w1[j * D + i]` (transposed kernel only).
    w1t: Vec<f32>,
    /// Hidden-major policy layer: `wpt[j * n + k] == wp[k * h + j]` (transposed kernel only).
    wpt: Vec<f32>,
}
#[derive(Default)]
struct Scratch159 {
    z: Vec<f32>,
    counts: Vec<u32>,
    index: Vec<usize>,
    logit: Vec<f32>,
    dense: Vec<f32>,
    gathered: Vec<f32>,
}
thread_local! {
    static SCRATCH159: RefCell<Scratch159> = RefCell::new(Scratch159::default());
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
        assert!(WIDTHS159.contains(&h), "hidden width outside the declared family159");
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
        let (mut w1t, mut wpt) = (Vec::new(), Vec::new());
        if kernel159() == Kernel159::Transposed {
            w1t = vec![0f32; h * D];
            for j in 0..h {
                for c in 0..D {
                    w1t[c * h + j] = w1[j * D + c];
                }
            }
            wpt = vec![0f32; h * n];
            for k in 0..n {
                for j in 0..h {
                    wpt[j * n + k] = wp[k * h + j];
                }
            }
        }
        Self {
            n,
            h,
            w1,
            b1,
            wp,
            bp,
            wv,
            bv,
            w1t,
            wpt,
        }
    }
    /// Inherited reference arithmetic, with the feature vector supplied by the caller.
    fn predict_from<G: GameState>(&self, s: &G, x: &[f32]) -> (Vec<f32>, f32) {
        assert_eq!(self.n, s.num_actions());
        let z = (0..self.h)
            .map(|j| (dot(&self.w1[j * D..(j + 1) * D], x) + self.b1[j]).max(0.))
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
    pub(super) fn predict<G: GameState>(&self, s: &G) -> (Vec<f32>, f32) {
        let x = features(s);
        self.predict_from(s, &x)
    }
    /// Value-identical kernel. Every hidden unit and every logit receives the same
    /// ordered sequence of nonzero addends as the reference dot product; removed
    /// addends are exact zeros, so results agree except possibly in the sign of zero.
    fn forward159<G: GameState>(&self, s: &G, x: &[f32], legal: &[G::Move]) -> (Vec<f32>, f32) {
        let (n, h) = (self.n, self.h);
        assert_eq!(n, s.num_actions());
        SCRATCH159.with(|cell| {
            let sc = &mut *cell.borrow_mut();
            sc.z.clear();
            sc.z.resize(h, 0.0);
            for (c, &xc) in x.iter().enumerate() {
                if xc == 0.0 {
                    continue;
                }
                let column = &self.w1t[c * h..(c + 1) * h];
                for (a, &w) in sc.z.iter_mut().zip(column) {
                    *a += w * xc;
                }
            }
            for (a, &b) in sc.z.iter_mut().zip(&self.b1) {
                *a = (*a + b).max(0.);
            }
            let count = legal.len();
            if sc.counts.len() < n {
                sc.counts.resize(n, 0);
            }
            sc.index.clear();
            for &m in legal {
                let k = s.move_to_idx(m);
                assert!(k < n);
                sc.counts[k] += 1;
                sc.index.push(k);
            }
            sc.logit.clear();
            sc.logit.resize(count, 0.0);
            if n <= 8 * count {
                sc.dense.clear();
                sc.dense.resize(n, 0.0);
                for j in 0..h {
                    let zj = sc.z[j];
                    if zj == 0.0 {
                        continue;
                    }
                    let row = &self.wpt[j * n..(j + 1) * n];
                    for (a, &w) in sc.dense.iter_mut().zip(row) {
                        *a += w * zj;
                    }
                }
                for r in 0..count {
                    sc.logit[r] = sc.dense[sc.index[r]];
                }
            } else {
                sc.gathered.clear();
                sc.gathered.resize(h * count, 0.0);
                for r in 0..count {
                    let k = sc.index[r];
                    let row = &self.wp[k * h..(k + 1) * h];
                    for j in 0..h {
                        sc.gathered[j * count + r] = row[j];
                    }
                }
                for j in 0..h {
                    let zj = sc.z[j];
                    if zj == 0.0 {
                        continue;
                    }
                    let column = &sc.gathered[j * count..(j + 1) * count];
                    for (a, &w) in sc.logit.iter_mut().zip(column) {
                        *a += w * zj;
                    }
                }
            }
            for r in 0..count {
                let k = sc.index[r];
                let multiplicity = sc.counts[k];
                let mut v = sc.logit[r] + self.bp[k];
                if multiplicity != 1 {
                    v -= (multiplicity as f32).ln();
                }
                sc.logit[r] = v;
            }
            for r in 0..count {
                sc.counts[sc.index[r]] = 0;
            }
            let mx = sc.logit.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut p = sc.logit.iter().map(|v| (v - mx).exp()).collect::<Vec<_>>();
            let sum: f32 = p.iter().sum();
            assert!(sum > 0. && sum.is_finite());
            for v in &mut p {
                *v /= sum
            }
            (p, (dot(&self.wv, &sc.z) + self.bv).tanh())
        })
    }
}
impl<G: GameState> Evaluator<G> for SmallNet {
    fn evaluate(&self, s: &G) -> EvalResult<G::Move> {
        assert!(!s.is_terminal());
        let profile = profile159();
        let t0 = if profile { Some(Instant::now()) } else { None };
        let x = if features_table160() { features160(s) } else { features(s) };
        let t1 = if profile { Some(Instant::now()) } else { None };
        let result = if kernel159() == Kernel159::Transposed {
            let l = s.legal_moves();
            let (p, v) = self.forward159(s, &x, &l);
            assert_eq!(p.len(), l.len());
            EvalResult {
                policy: l.into_iter().zip(p).collect(),
                value: v,
            }
        } else {
            let (p, v) = self.predict_from(s, &x);
            let l = s.legal_moves();
            assert_eq!(p.len(), l.len());
            EvalResult {
                policy: l.into_iter().zip(p).collect(),
                value: v,
            }
        };
        if let (Some(t0), Some(t1)) = (t0, t1) {
            PROFILE_CALLS159.fetch_add(1, Ordering::Relaxed);
            PROFILE_FEATURE_NS159.fetch_add((t1 - t0).as_nanos() as u64, Ordering::Relaxed);
            PROFILE_FORWARD_NS159.fetch_add(t1.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        result
    }
}
