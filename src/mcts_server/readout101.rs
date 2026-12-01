//! Frozen paid-information readout over typed resident root cells.
//! Projection and lazy mean screening preserve the real model. The near-tie
//! fallback is workload-validated, not a uniform floating-point proof.
use super::geom89::Cell;
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::OnceLock;

const DMAX: usize = 27;
const GUARD: f64 = 1e-10;
const STAGES: [u32; 4] = [0, 1, 2, 4];
#[derive(Deserialize)]
struct Score { beta: Vec<f64>, p: Vec<Vec<f64>>, rho: f64 }
#[derive(Deserialize)]
struct Aux { coef: Vec<f64>, p: Vec<Vec<f64>>, residual_variance: f64 }
#[derive(Deserialize)]
pub(super) struct Model { name: String, kind: u8, aux: Aux, read: Vec<Option<Score>> }
static MODELS: OnceLock<Vec<Model>> = OnceLock::new();
fn models() -> &'static [Model] {
    MODELS.get_or_init(|| {
        let z: Vec<Model> = serde_json::from_str(include_str!(
            "../../docs/research/quartz_origin101_native_20261201/PROJECTED101.json"
        )).expect("frozen readout101 projection");
        assert_eq!(z.len(), 3);
        for (i, m) in z.iter().enumerate() {
            assert_eq!(m.name, ["PAID_PRIOR", "PC_ADD", "PC_JOINT"][i]);
            assert_eq!(m.kind as usize, i);
            let dim = [12, 17, 27][i];
            assert_eq!(m.read.len(), 4);
            assert_eq!(m.aux.coef.len(), 24);
            assert!(m.aux.coef.iter().all(|v| v.is_finite()));
            assert!(matrix_valid(&m.aux.p, 24));
            assert!(m.aux.residual_variance.is_finite() && m.aux.residual_variance >= 0.);
            for s in m.read.iter().flatten() {
                assert_eq!(s.beta.len(), dim);
                assert!(s.beta.iter().all(|v| v.is_finite()));
                assert!(matrix_valid(&s.p, dim));
                assert!(s.rho.is_finite() && s.rho >= 0.);
            }
        }
        z
    })
}
fn matrix_valid(p: &[Vec<f64>], n: usize) -> bool {
    p.len() == n && p.iter().all(|r| r.len() == n && r.iter().all(|x| x.is_finite()))
}
pub(super) fn model(id: u8) -> Option<&'static Model> { models().get(id as usize) }

// Compensated accumulation limits the context difference from Python math.fsum;
// equality is checked on the frozen workload, not asserted for all libm inputs.
fn sum(xs: impl Iterator<Item = f64>) -> f64 {
    let (mut s, mut c) = (0.0f64, 0.0f64);
    for x in xs {
        let t = s + x;
        c += if s.abs() >= x.abs() { (s - t) + x } else { (x - t) + s };
        s = t;
    }
    s + c
}
struct Context { mass: f64, visits: f64, count: usize, hp: f64, js: f64, gap: f64 }
fn context(es: &[Cell]) -> Option<Context> {
    let mut mask = 0u64;
    let mut count = 0;
    let mut visits = 0u64;
    for e in es.iter().filter(|e| e.safe != 0) {
        if e.m >= 49 || mask & (1u64 << e.m) != 0 || !e.p.is_finite() || e.p < 0.
            || !e.w.is_finite() || !e.l.is_finite() || !e.u.is_finite() || e.l > e.u {
            return None;
        }
        mask |= 1u64 << e.m;
        count += 1;
        visits += e.n as u64;
    }
    let mass = sum(es.iter().filter(|e| e.safe != 0).map(|e| e.p));
    if count == 0 || count > 49 || !mass.is_finite() || mass <= 0. { return None; }
    let ent = |x: f64| if x > 0. { -x * x.ln() } else { 0. };
    let norm = 49f64.ln();
    let hp = sum(es.iter().filter(|e| e.safe != 0).map(|e| ent(e.p / mass))) / norm;
    let nv = (visits as f64).max(1.);
    let hv = sum(es.iter().filter(|e| e.safe != 0).map(|e| ent(e.n as f64 / nv))) / norm;
    let hm = sum(es.iter().filter(|e| e.safe != 0).map(|e| ent((e.p / mass + e.n as f64 / nv) / 2.))) / norm;
    let (mut first, mut second) = (0., 0.);
    for e in es.iter().filter(|e| e.safe != 0) {
        let p = e.p / mass;
        if p > first { second = first; first = p; } else if p > second { second = p; }
    }
    Some(Context { mass, visits: nv, count, hp, js: if visits > 0 { (hm - (hp + hv) / 2.).max(0.) } else { 0. }, gap: first - second })
}
fn local(e: &Cell, c: &Context) -> [f64; DMAX] {
    let mut x = [0.; DMAX];
    let q = if e.n > 0 { e.w / e.n as f64 } else { 0. };
    x[..6].copy_from_slice(&[e.p / c.mass, e.n as f64 / c.visits, (e.n > 0) as u8 as f64, q.clamp(e.l, e.u), e.l, e.u]);
    for j in 0..6 { let g = e.g[j] as f64; x[6 + j] = g / (1. + g.abs()); }
    x
}
fn quadratic(x: &[f64], p: &[Vec<f64>]) -> f64 {
    let mut out = 0.;
    for (i, row) in p.iter().enumerate() {
        let mut v = 0.;
        for j in 0..x.len() { v += row[j] * x[j]; }
        out += x[i] * v;
    }
    out
}
fn aux_predict(e: &Cell, c: &Context, hlen: usize, seed: u32, aux: &Aux) -> Option<(f64, f64)> {
    let a = local(e, c); let pp = a[0]; let mut x = [0.; 24];
    x[..9].copy_from_slice(&[1., hlen as f64 / 49., c.count as f64 / 49., (seed == 41) as u8 as f64, (seed == 211) as u8 as f64, pp, pp.sqrt(), c.hp, c.gap]);
    x[9..15].copy_from_slice(&a[6..12]); x[15..18].copy_from_slice(&[e.l, e.u, pp * c.hp]);
    for j in 0..6 { x[18 + j] = pp * a[6 + j]; }
    let mu: f64 = x.iter().zip(&aux.coef).map(|(x, b)| x * b).sum();
    let raw = quadratic(&x, &aux.p) * aux.residual_variance;
    if !mu.is_finite() || !raw.is_finite() { return None; }
    Some((mu.clamp(-1., 1.), raw.max(0.).sqrt()))
}
#[derive(Clone, Copy, Debug)]
pub(super) struct Choice {
    pub m: u16, pub score: f64, pub variance: f64, pub margin: f64,
    pub candidates: usize, pub quadratics: usize, pub screened: usize, pub auxiliary: usize,
}
impl Choice {
    pub fn receipt(&self) -> Value {
        json!({"score":self.score,"posterior_mean_variance":self.variance,"margin":if self.margin.is_finite(){Some(self.margin)}else{None},
            "candidate_count":self.candidates,"quadratics":self.quadratics,"screened":self.screened,"auxiliary_quadratics":self.auxiliary,"extra_calls":0})
    }
}
pub(super) fn select(m: &Model, es: &[Cell], initial: &[Cell], hlen: usize, k: u32, seed: u32, base: u16, full_variance: bool) -> Option<Choice> {
    let c = context(es)?; let ci = if m.kind > 0 { Some(context(initial)?) } else { None };
    let stage = STAGES.iter().rposition(|s| *s <= k)?;
    let head = m.read.get(stage)?.as_ref();
    let mut ix = [0usize; 49]; let mut count = 0;
    for (i, _e) in es.iter().enumerate().filter(|(_, e)| e.safe != 0) { ix[count] = i; count += 1; }
    ix[..count].sort_unstable_by_key(|&i| es[i].m);
    let bi = ix[..count].iter().position(|&i| es[i].m == base)?;
    let Some(head) = head else {
        return Some(Choice { m: base, score: 0., variance: 0., margin: f64::INFINITY, candidates: count, quadratics: 0, screened: 0, auxiliary: 0 });
    };
    let dim = head.beta.len(); let mut features = [[0.; DMAX]; 49];
    for (i, &j) in ix[..count].iter().enumerate() {
        let e = &es[j]; let mut x = local(e, &c);
        if m.kind > 0 {
            let init = initial.iter().find(|a| a.safe != 0 && a.m == e.m)?;
            let (mu, sigma) = aux_predict(init, ci.as_ref()?, hlen, seed, &m.aux)?;
            let residual = if e.n > 0 { e.w / e.n as f64 - mu } else { 0. };
            let observed_mu=x[2]*mu;
            x[12..17].copy_from_slice(&[mu, sigma, residual, residual * residual, observed_mu]);
            if m.kind == 2 {
                let extra = [mu*x[0],mu*c.hp,mu*x[7],mu*x[10],residual*x[0],residual*c.hp,residual*c.js,residual*x[7],residual*x[10],x[2]*mu*x[3]];
                x[17..27].copy_from_slice(&extra);
            }
        }
        if x[..dim].iter().any(|x| !x.is_finite()) { return None; }
        features[i] = x;
    }
    let mut differences = [[0.; DMAX]; 49]; let mut means = [0.; 49]; let mut order = [0usize; 49];
    for i in 0..count {
        order[i] = i;
        for j in 0..dim { differences[i][j] = features[i][j] - features[bi][j]; }
        means[i] = differences[i][..dim].iter().zip(&head.beta).map(|(x,b)|x*b).sum();
        if !means[i].is_finite() { return None; }
    }
    order[..count].sort_unstable_by(|&i,&j| means[j].total_cmp(&means[i]).then_with(|| es[ix[i]].m.cmp(&es[ix[j]].m)));
    let (mut best, mut value, mut variance, mut second) = (bi, 0., 0., f64::NEG_INFINITY);
    let (mut quadratics, mut screened) = (0, 0);
    for &i in &order[..count] {
        if i == bi { continue; }
        // Exact feature equality shares the exact zero base score and tie priority.
        if differences[i][..dim].iter().all(|v| *v == 0.) { screened += 1; continue; }
        // Strict gap absorbs the observed arithmetic noise; no universal proof
        // for libm/BLAS/feature arithmetic is claimed by this empirical margin.
        if !full_variance && means[i] < value - GUARD { screened += 1; continue; }
        let raw = quadratic(&differences[i][..dim], &head.p) * head.rho;
        if !raw.is_finite() { return None; }
        let var = raw.max(0.); let score = means[i] - var.sqrt(); quadratics += 1;
        if !score.is_finite() { return None; }
        if score > value { second = second.max(value); best = i; value = score; variance = var; }
        else { second = second.max(score); }
    }
    let margin = value - second;
    if second.is_finite() && margin <= GUARD { return None; }
    Some(Choice { m: es[ix[best]].m, score: value, variance, margin, candidates: count, quadratics, screened, auxiliary: if m.kind == 0 { 0 } else { count } })
}
#[cfg(test)]
mod tests {
    use super::*;
    fn cells() -> [Cell;3] {
        [Cell { m:0,safe:1,p:0.4,l:-1.,u:1.,..Cell::default() },
         Cell { m:1,safe:1,p:0.4,l:-1.,u:1.,..Cell::default() },
         Cell { m:2,safe:0,p:0.2,l:-1.,u:1.,..Cell::default() }]
    }
    #[test] fn frozen_shapes_and_ids() { assert_eq!(models().len(),3); assert!(model(3).is_none()); }
    #[test] fn missing_returns_exact_base_tie() {
        let es=cells();
        for id in 0..3 { let z=select(model(id).unwrap(),&es,&es,4,0,101,1,false).unwrap(); assert_eq!(z.m,1); assert_eq!(z.score,0.); assert_eq!(z.quadratics,0); }
    }
    #[test] fn safe_pool_and_invalid_contexts() {
        let mut es=cells();
        assert!(select(model(0).unwrap(),&es,&es,4,0,101,2,false).is_none());
        es[0].p=f64::NAN;assert!(context(&es).is_none());
        es=cells();es[1].m=0;assert!(context(&es).is_none());
    }
    #[test] fn near_tie_declines_native_readout() {
        let mut es=cells();es[1].p+=1e-13;
        assert!(select(model(0).unwrap(),&es,&es,4,0,101,0,false).is_none());
    }
    #[test] fn projected_screening_matches_full() {
        let mut es=cells();es[0].p=0.7;es[1].p=0.1;es[1].n=1;es[1].w=0.2;es[1].g[1]=2;
        for id in 0..3 {
            let a=select(model(id).unwrap(),&es,&cells(),4,1,41,0,false);
            let b=select(model(id).unwrap(),&es,&cells(),4,1,41,0,true);
            assert_eq!(a.as_ref().map(|x|x.m),b.as_ref().map(|x|x.m));
        }
    }
}
