//! Origin166 Dynamic CPU Search Observers — AVX2/FMA Zero-Alloc Batch-1 Rust Inference.
//!
//! Strictly adheres to contract §2.2 & §4: observers consume game-agnostic 16-dim root search
//! telemetry `x_t` and output ONLY calibrated statistical predictions (`ObserverPrediction166`).
//! They NEVER emit stop bits, action commands, or move choices.
//!
//! Supported architectures (`QZ166OBS` binary format):
//!   0: StatObserver         (analytic Welford + Gaussian VOC baseline, 0 learned params)
//!   1: MlpObserver          (16 -> 32 -> 10, 874 params)
//!   2: LstmObserver         (d_h = 32 LSTM -> 10, 6,602 params)
//!   3: LstmResidualObserver (d_h = 32 LSTM + d_phi = 8 Joseph-stabilized Sherman-Morrison ridge)
//!   4: CtmObserver          (Darlow et al. arXiv:2505.05522: D=32, M=4 private NLMs, J=32 multi-decay sync)
//!   5: PlasticCtmObserver   (CTM + Frobenius-clamped prediction-error fast weights ||W_fast||_F <= 0.5)
//!   6: CmmKoopmanObserver   (Regan et al. Oct 2026 CMM: 4x16 STM + 4x16 LTM bidirectional + Koopman norm)

use serde::Serialize;
use std::path::Path;

pub const OBS_X_DIM: usize = 16;
pub const OBS_OUT_DIM: usize = 10;
pub const OBS_H_DIM: usize = 32;
pub const OBS_PHI_DIM: usize = 8;
pub const CTM_M: usize = 4;
pub const CTM_J: usize = 32;
pub const CMM_SLOTS: usize = 4;
pub const CMM_D: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[repr(u32)]
pub enum ObserverKind {
    Stat = 0,
    Mlp = 1,
    Lstm = 2,
    LstmResidual = 3,
    Ctm = 4,
    PlasticCtm = 5,
    CmmKoopman = 6,
}

impl ObserverKind {
    pub fn from_u32(v: u32) -> Result<Self, String> {
        match v {
            0 => Ok(Self::Stat),
            1 => Ok(Self::Mlp),
            2 => Ok(Self::Lstm),
            3 => Ok(Self::LstmResidual),
            4 => Ok(Self::Ctm),
            5 => Ok(Self::PlasticCtm),
            6 => Ok(Self::CmmKoopman),
            _ => Err(format!("unknown observer kind {v}")),
        }
    }

    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "stat" => Ok(Self::Stat),
            "mlp" => Ok(Self::Mlp),
            "lstm" => Ok(Self::Lstm),
            "lstm_res" | "lstm_residual" => Ok(Self::LstmResidual),
            "ctm" => Ok(Self::Ctm),
            "plastic_ctm" => Ok(Self::PlasticCtm),
            "cmm_koopman" | "cmm" => Ok(Self::CmmKoopman),
            _ => Err(format!("unknown observer name {name}")),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Stat => "stat",
            Self::Mlp => "mlp",
            Self::Lstm => "lstm",
            Self::LstmResidual => "lstm_res",
            Self::Ctm => "ctm",
            Self::PlasticCtm => "plastic_ctm",
            Self::CmmKoopman => "cmm_koopman",
        }
    }
}

/// Statistical predictions emitted by the CPU observer for candidate computation `q` (no control actions).
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct ObserverPrediction166 {
    pub mean_rel_gap_delta: f32,
    pub std_rel_gap_delta: f32,
    pub cov_top12: f32,
    pub q10: f32,
    pub q50: f32,
    pub q90: f32,
    pub p_flip: f32,
    pub pred_gain: f32,
    pub pred_log_cost_us: f32,
    pub sync_regime_score: f32,
}

impl ObserverPrediction166 {
    pub fn from_raw(raw: &[f32; OBS_OUT_DIM], sync_override: Option<f32>) -> Self {
        let raw = raw.map(|v| sanitize_f32(v, 0.0, -1e6, 1e6));
        let std_pos = (raw[1].clamp(-8.0, 4.0)).exp().clamp(1e-4, 2.0);
        let cov_bounded = raw[2].tanh() * std_pos * std_pos * 0.95;
        let q50 = raw[4].clamp(-2.0, 2.0);
        let q10 = q50 - softplus(raw[3]);
        let q90 = q50 + softplus(raw[5]);
        let p_flip = sigmoid(raw[6]);
        let pred_gain = raw[7].tanh();
        let pred_log_cost_us = raw[8].clamp(0.0, 14.0);
        let sync_regime_score = sanitize_f32(sync_override.unwrap_or_else(|| raw[9].tanh().abs()), 0.0, 0.0, 1.0);
        Self {
            mean_rel_gap_delta: raw[0].clamp(-2.0, 2.0),
            std_rel_gap_delta: std_pos,
            cov_top12: cov_bounded,
            q10,
            q50,
            q90,
            p_flip,
            pred_gain,
            pred_log_cost_us,
            sync_regime_score,
        }
    }
}

#[inline]
pub(super) fn sanitize_f32(v: f32, default: f32, lo: f32, hi: f32) -> f32 {
    if v.is_finite() { v.clamp(lo, hi) } else { default }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-20.0, 20.0)).exp())
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 15.0 { x } else if x < -15.0 { 1e-6 } else { (1.0 + x.exp()).ln() }
}

/// Explicit AVX2+FMA dot product with automatic scalar fallback.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dot_f32 slice length mismatch: {} != {}", a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if avx2_fma_available() {
        // SAFETY: both CPU features are available and both slices contain a.len() elements.
        return unsafe { dot_f32_avx2_fma(a, b) };
    }
    dot_f32_scalar(a, b)
}

#[inline]
pub fn avx2_fma_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    { is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") }
    #[cfg(not(target_arch = "x86_64"))]
    { false }
}

#[inline]
pub fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        s += x * y;
    }
    s
}

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    while i + 8 <= n {
        let va = _mm256_loadu_ps(pa.add(i));
        let vb = _mm256_loadu_ps(pb.add(i));
        acc = _mm256_fmadd_ps(va, vb, acc);
        i += 8;
    }
    let mut lanes = [0.0f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), acc);
    let mut sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]) + (lanes[4] + lanes[5]) + (lanes[6] + lanes[7]);
    while i < n {
        sum += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    sum
}

/// QZ167OBS weights; legacy QZ166OBS is accepted only with the same shape checks.
#[derive(Clone, Debug)]
pub struct ObserverModel166 {
    pub kind: ObserverKind,
    pub weights_digest: [u8; 32],
    pub lambda_ridge: f32,
    pub alpha_fast: f32,
    pub eta_fast: f32,
    pub beta_fast_max: f32,
    pub params: Vec<f32>,
}

impl ObserverModel166 {
    pub fn stat() -> Self {
        Self {
            kind: ObserverKind::Stat,
            weights_digest: hmac_sha256::Hash::hash(&[]),
            lambda_ridge: 1.5,
            alpha_fast: 0.85,
            eta_fast: 0.10,
            beta_fast_max: 0.50,
            params: Vec::new(),
        }
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("read observer {}: {e}", path.display()))?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 36 {
            return Err("truncated observer header".into());
        }
        let header = match &bytes[..8] {
            b"QZ166OBS" => 36,
            b"QZ167OBS" => 68,
            _ => return Err("invalid observer magic".into()),
        };
        let u32_at = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        let f32_at = |o: usize| f32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        let kind = ObserverKind::from_u32(u32_at(8))?;
        let n_params = u32_at(12) as usize;
        if n_params != expected_param_count(kind) || bytes.len() != header + 4 * n_params {
            return Err(format!("invalid observer size for {kind:?}"));
        }
        let lambda_ridge = f32_at(16);
        let alpha_fast = f32_at(20);
        let eta_fast = f32_at(24);
        let beta_fast_max = f32_at(28);
        if u32_at(32) != 0 || !(0.1..=1e4).contains(&lambda_ridge)
            || !(0.0..=0.99).contains(&alpha_fast) || !(0.0..=1.0).contains(&eta_fast)
            || !(0.05..=2.0).contains(&beta_fast_max) {
            return Err("invalid observer hyperparameters or flags".into());
        }
        let payload = &bytes[header..];
        if header == 68 && bytes[36..68] != hmac_sha256::Hash::hash(payload) {
            return Err("observer payload SHA-256 mismatch".into());
        }
        let mut params = Vec::with_capacity(n_params);
        for i in 0..n_params {
            let v = f32_at(header + 4 * i);
            if !v.is_finite() {
                return Err(format!("nonfinite parameter at {i}"));
            }
            params.push(v);
        }
        Ok(Self {
            kind,
            weights_digest: hmac_sha256::Hash::hash(bytes),
            lambda_ridge,
            alpha_fast,
            eta_fast,
            beta_fast_max,
            params,
        })
    }

    /// Deterministic default-initialized model (for Rust unit tests and microbenchmarks).
    pub fn synthetic(kind: ObserverKind) -> Self {
        let n = expected_param_count(kind);
        let mut params = Vec::with_capacity(n);
        let mut s = 0x1660_0001u64 ^ (kind as u64);
        for _ in 0..n {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let f = (((s >> 33) as i32) as f32 / (1u64 << 31) as f32) * 0.15;
            params.push(f);
        }
        Self {
            kind,
            weights_digest: hmac_sha256::Hash::hash(&s.to_le_bytes()),
            lambda_ridge: 1.5,
            alpha_fast: 0.85,
            eta_fast: 0.10,
            beta_fast_max: 0.50,
            params,
        }
    }
}

pub fn expected_param_count(kind: ObserverKind) -> usize {
    // q_id is one-hot encoded in 3 dims -> total input = 16 + 3 = 19
    let xq = OBS_X_DIM + 3;
    match kind {
        ObserverKind::Stat => 0,
        // W1(32*19) + b1(32) + W2(10*32) + b2(10)
        ObserverKind::Mlp => OBS_H_DIM * xq + OBS_H_DIM + OBS_OUT_DIM * OBS_H_DIM + OBS_OUT_DIM,
        // LSTM: W_ih(4*32*19) + W_hh(4*32*32) + b(4*32) + W_out(10*32) + b_out(10)
        ObserverKind::Lstm | ObserverKind::LstmResidual => {
            4 * OBS_H_DIM * xq + 4 * OBS_H_DIM * OBS_H_DIM + 4 * OBS_H_DIM + OBS_OUT_DIM * OBS_H_DIM + OBS_OUT_DIM
        }
        // CTM / PlasticCtm: W_in(32*(19+32)) + b_in(32) + U_nlm(32*4) + c_nlm(32) + W_out(10*32) + b_out(10)
        ObserverKind::Ctm | ObserverKind::PlasticCtm => {
            OBS_H_DIM * (xq + CTM_J) + OBS_H_DIM + OBS_H_DIM * CTM_M + OBS_H_DIM + OBS_OUT_DIM * CTM_J + OBS_OUT_DIM
        }
        // CMM-Koopman: W_enc(16*19)+b_enc(16) + W_q(16*16) + W_k(16*16) + W_v(16*16) + W_out(10*32)+b_out(10)
        ObserverKind::CmmKoopman => {
            CMM_D * xq + CMM_D + 3 * CMM_D * CMM_D + OBS_OUT_DIM * (2 * CMM_D) + OBS_OUT_DIM
        }
    }
}

/// Strictly root-instance-isolated, zero-heap-alloc runtime state (§11 I_obs_iso).
#[derive(Clone, Debug)]
pub struct ObserverState166 {
    pub worker_id: u32,
    pub query_id: u64,
    pub root_hash: u64,
    pub event_seq: u64,
    pub weights_digest: [u8; 32],
    // Recurrent state (LSTM)
    pub h: [f32; OBS_H_DIM],
    pub c: [f32; OBS_H_DIM],
    // Root-local Sherman-Morrison ridge plasticity state (d_phi = 8)
    pub ridge_p: [f32; OBS_PHI_DIM * OBS_PHI_DIM],
    pub ridge_b: [f32; OBS_PHI_DIM],
    pub ridge_lambda: f32,
    // CTM neuron-level ring buffer & multi-decay synchronization + fast weights
    pub ctm_hist: [f32; OBS_H_DIM * CTM_M],
    pub ctm_sync: [f32; CTM_J],
    pub ctm_last_z: [f32; OBS_H_DIM],
    pub ctm_fast_w: [f32; OBS_H_DIM * OBS_PHI_DIM],
    // CMM matrix STM (4x16) and LTM (4x16)
    pub cmm_stm: [f32; CMM_SLOTS * CMM_D],
    pub cmm_ltm: [f32; CMM_SLOTS * CMM_D],
    // Last feature & prediction for online residual plasticity
    pub last_phi: [f32; OBS_PHI_DIM],
    pub last_pred_d_mean: f32,
    last_base_d_mean: f32,
    pub has_last: bool,
    pub residual_ema: f32,
}

impl ObserverState166 {
    pub fn new(worker_id: u32, query_id: u64, root_hash: u64, model: &ObserverModel166) -> Self {
        let mut st = Self {
            worker_id,
            query_id,
            root_hash,
            event_seq: 0,
            weights_digest: model.weights_digest,
            h: [0.0; OBS_H_DIM],
            c: [0.0; OBS_H_DIM],
            ridge_p: [0.0; OBS_PHI_DIM * OBS_PHI_DIM],
            ridge_b: [0.0; OBS_PHI_DIM],
            ridge_lambda: model.lambda_ridge,
            ctm_hist: [0.0; OBS_H_DIM * CTM_M],
            ctm_sync: [0.0; CTM_J],
            ctm_last_z: [0.0; OBS_H_DIM],
            ctm_fast_w: [0.0; OBS_H_DIM * OBS_PHI_DIM],
            cmm_stm: [0.0; CMM_SLOTS * CMM_D],
            cmm_ltm: [0.0; CMM_SLOTS * CMM_D],
            last_phi: [0.0; OBS_PHI_DIM],
            last_pred_d_mean: 0.0,
            last_base_d_mean: 0.0,
            has_last: false,
            residual_ema: 0.0,
        };
        st.reset_for_root(query_id, root_hash, model.weights_digest, model.lambda_ridge);
        st
    }

    /// Hard root reset guaranteeing 0 bytes leaked across roots or workers (§11).
    pub fn reset_for_root(&mut self, query_id: u64, root_hash: u64, weights_digest: [u8; 32], lambda_ridge: f32) {
        self.query_id = query_id;
        self.root_hash = root_hash;
        self.event_seq = 0;
        self.weights_digest = weights_digest;
        self.h.fill(0.0);
        self.c.fill(0.0);
        self.ridge_p.fill(0.0);
        let inv_lam = 1.0 / lambda_ridge.max(0.1);
        for i in 0..OBS_PHI_DIM {
            self.ridge_p[i * OBS_PHI_DIM + i] = inv_lam;
        }
        self.ridge_b.fill(0.0);
        self.ridge_lambda = lambda_ridge.max(0.1);
        self.ctm_hist.fill(0.0);
        self.ctm_sync.fill(0.0);
        self.ctm_last_z.fill(0.0);
        self.ctm_fast_w.fill(0.0);
        self.cmm_stm.fill(0.0);
        self.cmm_ltm.fill(0.0);
        self.last_phi.fill(0.0);
        self.last_pred_d_mean = 0.0;
        self.last_base_d_mean = 0.0;
        self.has_last = false;
        self.residual_ema = 0.0;
    }

    /// Optional selective root-transition transfer (keeps only decayed LTM/slow sync; resets fast plastic weights).
    pub fn selective_transfer(&mut self, query_id: u64, root_hash: u64, decay: f32, model: &ObserverModel166) {
        if self.weights_digest != model.weights_digest {
            self.reset_for_root(query_id, root_hash, model.weights_digest, model.lambda_ridge);
            return;
        }
        self.query_id = query_id;
        self.root_hash = root_hash;
        self.event_seq = 0;
        for v in &mut self.h { *v *= decay; }
        for v in &mut self.c { *v *= decay; }
        for v in &mut self.cmm_ltm { *v *= decay; }
        self.cmm_stm.fill(0.0);
        self.ctm_hist.fill(0.0);
        for v in &mut self.ctm_sync { *v *= decay; }
        self.ctm_fast_w.fill(0.0);
        self.ridge_p.fill(0.0);
        let inv_lam = 1.0 / self.ridge_lambda;
        for i in 0..OBS_PHI_DIM { self.ridge_p[i * OBS_PHI_DIM + i] = inv_lam; }
        self.ridge_b.fill(0.0);
        self.residual_ema = 0.0;
        self.ctm_last_z.fill(0.0);
        self.last_phi.fill(0.0);
        self.last_pred_d_mean = 0.0;
        self.last_base_d_mean = 0.0;
        self.has_last = false;
    }

    #[inline]
    pub fn ridge_predict(&self, phi: &[f32; OBS_PHI_DIM]) -> f32 {
        let mut pb = [0.0f32; OBS_PHI_DIM];
        for i in 0..OBS_PHI_DIM {
            pb[i] = dot_f32(&self.ridge_p[i * OBS_PHI_DIM..(i + 1) * OBS_PHI_DIM], &self.ridge_b);
        }
        dot_f32(phi, &pb)
    }

    /// Joseph covariance update with measurement variance one. Store in f32,
    /// accumulating the small congruence products in f64 before rounding.
    pub fn ridge_update(&mut self, phi: &[f32; OBS_PHI_DIM], residual: f32) {
        let r = residual.clamp(-2.0, 2.0);
        let mut p_phi = [0.0f32; OBS_PHI_DIM];
        for i in 0..OBS_PHI_DIM {
            p_phi[i] = dot_f32(&self.ridge_p[i * OBS_PHI_DIM..(i + 1) * OBS_PHI_DIM], phi);
        }
        let denom = 1.0 + dot_f32(phi, &p_phi);
        if denom > 1e-6 {
            let k = p_phi.map(|v| f64::from(v) / f64::from(denom));
            let mut a = [[0.0; OBS_PHI_DIM]; OBS_PHI_DIM];
            let mut ap = [[0.0; OBS_PHI_DIM]; OBS_PHI_DIM];
            for i in 0..OBS_PHI_DIM {
                for j in 0..OBS_PHI_DIM {
                    a[i][j] = f64::from(i == j) - k[i] * f64::from(phi[j]);
                    for l in 0..OBS_PHI_DIM {
                        ap[i][l] += a[i][j] * f64::from(self.ridge_p[j * OBS_PHI_DIM + l]);
                    }
                }
            }
            for i in 0..OBS_PHI_DIM {
                for j in i..OBS_PHI_DIM {
                    let v = ap[i].iter().zip(a[j]).fold(k[i] * k[j], |v, (&ap, a)| v + ap * a) as f32;
                    self.ridge_p[i * OBS_PHI_DIM + j] = v;
                    self.ridge_p[j * OBS_PHI_DIM + i] = v;
                }
            }
            for i in 0..OBS_PHI_DIM {
                self.ridge_b[i] += phi[i] * r;
            }
        }
    }

    /// Apply observed outcome residual from the previous block tick (updates plasticity & conformal EMA).
    pub fn observe_feedback(&mut self, realized_d_rel: f32, model: &ObserverModel166) {
        if !realized_d_rel.is_finite() || !self.last_pred_d_mean.is_finite() {
            self.residual_ema = f32::INFINITY;
            return;
        }
        if !self.has_last {
            return;
        }
        self.has_last = false;
        let err = (realized_d_rel - self.last_pred_d_mean).clamp(-2.0, 2.0);
        self.residual_ema = 0.80 * self.residual_ema + 0.20 * err.abs();
        if model.kind == ObserverKind::LstmResidual {
            self.ridge_update(&self.last_phi.clone(), realized_d_rel - self.last_base_d_mean);
        } else if model.kind == ObserverKind::PlasticCtm {
            let e_clip = err.clamp(-1.0, 1.0);
            let mut sq = 0.0f32;
            for d in 0..OBS_H_DIM {
                let z = self.ctm_last_z[d];
                for p in 0..OBS_PHI_DIM {
                    let idx = d * OBS_PHI_DIM + p;
                    let w = model.alpha_fast * self.ctm_fast_w[idx] + model.eta_fast * e_clip * z * self.last_phi[p];
                    self.ctm_fast_w[idx] = w;
                    sq += w * w;
                }
            }
            let frob = sq.sqrt();
            if !frob.is_finite() {
                self.ctm_fast_w.fill(0.0);
                self.residual_ema = f32::INFINITY;
            } else if frob > model.beta_fast_max {
                let scale = model.beta_fast_max / frob;
                for w in &mut self.ctm_fast_w {
                    *w *= scale;
                }
            }
        }
    }
}

#[inline]
fn extract_phi(x: &[f32; OBS_X_DIM]) -> [f32; OBS_PHI_DIM] {
    let mut phi = [0.0f32; OBS_PHI_DIM];
    let mut sq = 0.0f32;
    for i in 0..OBS_PHI_DIM {
        let v = x[i].clamp(-16.0, 16.0);
        phi[i] = v;
        sq += v * v;
    }
    let norm = sq.sqrt().max(1.0);
    for v in &mut phi {
        *v /= norm;
    }
    phi
}

#[inline]
fn ctm_decay(j: usize) -> f32 {
    // Log-spaced [0.50, 0.95] across J=32 synchronization channels
    let frac = j as f32 / (CTM_J - 1) as f32;
    (0.50f32.ln() + frac * (0.95f32.ln() - 0.50f32.ln())).exp()
}

/// Execute one batch-1 zero-alloc observer tick for telemetry `x` and candidate computation index `q_idx in 0..3`.
pub fn step_observer(
    model: &ObserverModel166,
    state: &mut ObserverState166,
    x: &[f32; OBS_X_DIM],
    q_idx: usize,
) -> ObserverPrediction166 {
    debug_assert_eq!(state.weights_digest, model.weights_digest, "observer weight epoch mismatch");
    state.event_seq += 1;
    if x.iter().any(|v| !v.is_finite()) {
        state.residual_ema = f32::INFINITY;
    }
    let x = &x.map(|v| sanitize_f32(v, 0.0, -16.0, 16.0));
    let mut xq = [0.0f32; OBS_X_DIM + 3];
    for i in 0..OBS_X_DIM {
        xq[i] = x[i];
    }
    if q_idx < 3 {
        xq[OBS_X_DIM + q_idx] = 1.0;
    }
    let phi = extract_phi(x);

    let pred = match model.kind {
        ObserverKind::Stat => {
            // Pure analytical Welford/Gaussian observer (0 learned parameters)
            let gap = x[3].max(0.0);
            let s1 = x[5].clamp(0.01, 1.5);
            let s2 = x[6].clamp(0.01, 1.5);
            let cov = x[7].clamp(-0.9 * s1 * s2, 0.9 * s1 * s2);
            let sig_d = (s1 * s1 + s2 * s2 - 2.0 * cov).max(1e-4).sqrt();
            let scale = match q_idx {
                0 => 0.35, // cpu_fast
                1 => 0.50, // focus_top2
                _ => 0.70, // gpu_eval
            };
            let eff_sig = sig_d * scale;
            let z = -gap / eff_sig;
            let p_flip = 0.5 * (1.0 + erf_approx(z / std::f32::consts::SQRT_2));
            let pdf = (-0.5 * z * z).exp() * 0.398_942_28;
            let voi = (eff_sig * pdf - gap * p_flip).max(0.0);
            ObserverPrediction166 {
                mean_rel_gap_delta: 0.0,
                std_rel_gap_delta: eff_sig,
                cov_top12: cov * scale * scale,
                q10: -1.2816 * eff_sig,
                q50: 0.0,
                q90: 1.2816 * eff_sig,
                p_flip,
                pred_gain: voi.min(1.0),
                pred_log_cost_us: match q_idx { 0 => 5.0, 1 => 5.2, _ => 7.8 },
                sync_regime_score: x[8].clamp(0.0, 1.0),
            }
        }
        ObserverKind::Mlp => {
            let p = &model.params;
            let in_d = OBS_X_DIM + 3;
            let mut o = 0usize;
            let w1 = &p[o..o + OBS_H_DIM * in_d]; o += OBS_H_DIM * in_d;
            let b1 = &p[o..o + OBS_H_DIM]; o += OBS_H_DIM;
            let w2 = &p[o..o + OBS_OUT_DIM * OBS_H_DIM]; o += OBS_OUT_DIM * OBS_H_DIM;
            let b2 = &p[o..o + OBS_OUT_DIM];
            let mut h = [0.0f32; OBS_H_DIM];
            for i in 0..OBS_H_DIM {
                h[i] = (dot_f32(&w1[i * in_d..(i + 1) * in_d], &xq) + b1[i]).tanh();
            }
            let mut raw = [0.0f32; OBS_OUT_DIM];
            for i in 0..OBS_OUT_DIM {
                raw[i] = dot_f32(&w2[i * OBS_H_DIM..(i + 1) * OBS_H_DIM], &h) + b2[i];
            }
            ObserverPrediction166::from_raw(&raw, None)
        }
        ObserverKind::Lstm | ObserverKind::LstmResidual => {
            let p = &model.params;
            let in_d = OBS_X_DIM + 3;
            let g4 = 4 * OBS_H_DIM;
            let mut o = 0usize;
            let w_ih = &p[o..o + g4 * in_d]; o += g4 * in_d;
            let w_hh = &p[o..o + g4 * OBS_H_DIM]; o += g4 * OBS_H_DIM;
            let bias = &p[o..o + g4]; o += g4;
            let w_out = &p[o..o + OBS_OUT_DIM * OBS_H_DIM]; o += OBS_OUT_DIM * OBS_H_DIM;
            let b_out = &p[o..o + OBS_OUT_DIM];

            let mut gates = [0.0f32; 4 * OBS_H_DIM];
            for r in 0..g4 {
                gates[r] = dot_f32(&w_ih[r * in_d..(r + 1) * in_d], &xq)
                    + dot_f32(&w_hh[r * OBS_H_DIM..(r + 1) * OBS_H_DIM], &state.h)
                    + bias[r];
            }
            for i in 0..OBS_H_DIM {
                let gi = sigmoid(gates[i]);
                let gf = sigmoid(gates[OBS_H_DIM + i]);
                let gg = gates[2 * OBS_H_DIM + i].tanh();
                let go = sigmoid(gates[3 * OBS_H_DIM + i]);
                let nc = gf * state.c[i] + gi * gg;
                state.c[i] = nc;
                state.h[i] = go * nc.tanh();
            }
            let mut raw = [0.0f32; OBS_OUT_DIM];
            for i in 0..OBS_OUT_DIM {
                raw[i] = dot_f32(&w_out[i * OBS_H_DIM..(i + 1) * OBS_H_DIM], &state.h) + b_out[i];
            }
            if model.kind == ObserverKind::LstmResidual {
                state.last_base_d_mean = sanitize_f32(raw[0], 0.0, -2.0, 2.0);
                let r_hat = state.ridge_predict(&phi).clamp(-0.5, 0.5);
                raw[0] = state.last_base_d_mean + r_hat;
            }
            ObserverPrediction166::from_raw(&raw, None)
        }
        ObserverKind::Ctm | ObserverKind::PlasticCtm => {
            let p = &model.params;
            let in_d = OBS_X_DIM + 3 + CTM_J;
            let mut o = 0usize;
            let w_in = &p[o..o + OBS_H_DIM * in_d]; o += OBS_H_DIM * in_d;
            let b_in = &p[o..o + OBS_H_DIM]; o += OBS_H_DIM;
            let u_nlm = &p[o..o + OBS_H_DIM * CTM_M]; o += OBS_H_DIM * CTM_M;
            let c_nlm = &p[o..o + OBS_H_DIM]; o += OBS_H_DIM;
            let w_out = &p[o..o + OBS_OUT_DIM * CTM_J]; o += OBS_OUT_DIM * CTM_J;
            let b_out = &p[o..o + OBS_OUT_DIM];

            let mut inp = [0.0f32; OBS_X_DIM + 3 + CTM_J];
            inp[..OBS_X_DIM + 3].copy_from_slice(&xq);
            inp[OBS_X_DIM + 3..].copy_from_slice(&state.ctm_sync);

            let mut z = [0.0f32; OBS_H_DIM];
            for d in 0..OBS_H_DIM {
                let mut a_t = dot_f32(&w_in[d * in_d..(d + 1) * in_d], &inp) + b_in[d];
                if model.kind == ObserverKind::PlasticCtm {
                    a_t += dot_f32(&state.ctm_fast_w[d * OBS_PHI_DIM..(d + 1) * OBS_PHI_DIM], &phi);
                }
                // Shift private neuron pre-activation history ring buffer
                let base = d * CTM_M;
                for m in (1..CTM_M).rev() {
                    state.ctm_hist[base + m] = state.ctm_hist[base + m - 1];
                }
                state.ctm_hist[base] = a_t;
                // Private Neuron-Level Model (NLM)
                let mut acc = c_nlm[d];
                for m in 0..CTM_M {
                    acc += u_nlm[base + m] * state.ctm_hist[base + m];
                }
                z[d] = acc.tanh();
            }
            state.ctm_last_z = z;
            // Multi-decay sub-sampled neural synchronization
            let mut sync_energy = 0.0f32;
            for j in 0..CTM_J {
                let u = j % OBS_H_DIM;
                let v = (j * 7 + 3) % OBS_H_DIM;
                let g = ctm_decay(j);
                let ns = (1.0 - g) * (z[u] * z[v]) + g * state.ctm_sync[j];
                state.ctm_sync[j] = ns;
                sync_energy += ns * ns;
            }
            let mut raw = [0.0f32; OBS_OUT_DIM];
            for i in 0..OBS_OUT_DIM {
                raw[i] = dot_f32(&w_out[i * CTM_J..(i + 1) * CTM_J], &state.ctm_sync) + b_out[i];
            }
            ObserverPrediction166::from_raw(&raw, Some((sync_energy / CTM_J as f32).sqrt().min(1.0)))
        }
        ObserverKind::CmmKoopman => {
            let p = &model.params;
            let in_d = OBS_X_DIM + 3;
            let mut o = 0usize;
            let w_enc = &p[o..o + CMM_D * in_d]; o += CMM_D * in_d;
            let b_enc = &p[o..o + CMM_D]; o += CMM_D;
            let w_q = &p[o..o + CMM_D * CMM_D]; o += CMM_D * CMM_D;
            let w_k = &p[o..o + CMM_D * CMM_D]; o += CMM_D * CMM_D;
            let w_v = &p[o..o + CMM_D * CMM_D]; o += CMM_D * CMM_D;
            let w_out = &p[o..o + OBS_OUT_DIM * (2 * CMM_D)]; o += OBS_OUT_DIM * (2 * CMM_D);
            let b_out = &p[o..o + OBS_OUT_DIM];

            let prev_stm = state.cmm_stm;
            // Encode current tick into new STM slot 0, rolling older ticks
            let mut enc = [0.0f32; CMM_D];
            let mut ltm_mean = [0.0f32; CMM_D];
            for s in 0..CMM_SLOTS {
                for d in 0..CMM_D {
                    ltm_mean[d] += state.cmm_ltm[s * CMM_D + d] / CMM_SLOTS as f32;
                }
            }
            for d in 0..CMM_D {
                enc[d] = (dot_f32(&w_enc[d * in_d..(d + 1) * in_d], &xq) + b_enc[d] + 0.3 * ltm_mean[d]).tanh();
            }
            for s in (1..CMM_SLOTS).rev() {
                for d in 0..CMM_D {
                    state.cmm_stm[s * CMM_D + d] = state.cmm_stm[(s - 1) * CMM_D + d];
                }
            }
            state.cmm_stm[..CMM_D].copy_from_slice(&enc);

            // Bidirectional low-rank attention write STM -> LTM
            let mut q_ltm = [[0.0f32; CMM_D]; CMM_SLOTS];
            let mut k_stm = [[0.0f32; CMM_D]; CMM_SLOTS];
            let mut v_stm = [[0.0f32; CMM_D]; CMM_SLOTS];
            for s in 0..CMM_SLOTS {
                let lrow = &state.cmm_ltm[s * CMM_D..(s + 1) * CMM_D];
                let srow = &state.cmm_stm[s * CMM_D..(s + 1) * CMM_D];
                for d in 0..CMM_D {
                    q_ltm[s][d] = dot_f32(&w_q[d * CMM_D..(d + 1) * CMM_D], lrow);
                    k_stm[s][d] = dot_f32(&w_k[d * CMM_D..(d + 1) * CMM_D], srow);
                    v_stm[s][d] = dot_f32(&w_v[d * CMM_D..(d + 1) * CMM_D], srow);
                }
            }
            for s in 0..CMM_SLOTS {
                let mut scores = [0.0f32; CMM_SLOTS];
                let mut mx = f32::NEG_INFINITY;
                for j in 0..CMM_SLOTS {
                    scores[j] = dot_f32(&q_ltm[s], &k_stm[j]) / 4.0;
                    if scores[j] > mx { mx = scores[j]; }
                }
                let mut denom = 0.0f32;
                for j in 0..CMM_SLOTS {
                    scores[j] = (scores[j] - mx).exp();
                    denom += scores[j];
                }
                for d in 0..CMM_D {
                    let mut upd = 0.0f32;
                    for j in 0..CMM_SLOTS {
                        upd += (scores[j] / denom) * v_stm[j][d];
                    }
                    let idx = s * CMM_D + d;
                    state.cmm_ltm[idx] = (0.85 * state.cmm_ltm[idx] + 0.15 * upd).tanh();
                }
            }
            // Koopman innovation norm ||STM_t - STM_{t-1}||_F
            let mut diff_sq = 0.0f32;
            for i in 0..(CMM_SLOTS * CMM_D) {
                let dv = state.cmm_stm[i] - prev_stm[i];
                diff_sq += dv * dv;
            }
            let koopman_innov = (diff_sq.sqrt() / 4.0).min(1.0);
            let mut feat = [0.0f32; 2 * CMM_D];
            for s in 0..CMM_SLOTS {
                for d in 0..CMM_D {
                    feat[d] += state.cmm_stm[s * CMM_D + d] / CMM_SLOTS as f32;
                    feat[CMM_D + d] += state.cmm_ltm[s * CMM_D + d] / CMM_SLOTS as f32;
                }
            }
            let mut raw = [0.0f32; OBS_OUT_DIM];
            for i in 0..OBS_OUT_DIM {
                raw[i] = dot_f32(&w_out[i * (2 * CMM_D)..(i + 1) * (2 * CMM_D)], &feat) + b_out[i];
            }
            ObserverPrediction166::from_raw(&raw, Some(koopman_innov))
        }
    };

    state.last_phi = phi;
    state.last_pred_d_mean = pred.mean_rel_gap_delta;
    state.has_last = true;
    pred
}

/// Abramowitz & Stegun 7.1.26 erf approximation (max abs error < 1.5e-7).
#[inline]
pub fn erf_approx(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592)
            * t
            * (-ax * ax).exp();
    sign * y
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observer167_rejects_bad_param_count_and_nan_triggers_conformal_fallback() {
        use crate::mcts::controller166::{ComputeAction166, ControllerMode166, ControllerState166};
        let mut bytes = b"QZ167OBS".to_vec();
        bytes.extend_from_slice(&[0; 8]); // Stat, no learned parameters.
        for value in [1.5f32, 0.85, 0.10, 0.50] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&hmac_sha256::Hash::hash(&[]));
        ObserverModel166::from_bytes(&bytes).unwrap();
        for offset in [8, 12, 32, 36] {
            let mut invalid = bytes.clone();
            invalid[offset] = 1;
            assert!(ObserverModel166::from_bytes(&invalid).is_err(), "offset {offset}");
        }
        for offset in [16, 20, 24, 28] {
            for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut bad = bytes.clone();
                bad[offset..offset+4].copy_from_slice(&invalid.to_le_bytes());
                assert!(ObserverModel166::from_bytes(&bad).is_err());
            }
        }
        for truncated in 0..68 {
            assert!(ObserverModel166::from_bytes(&bytes[..truncated]).is_err());
        }
        let model = ObserverModel166::synthetic(ObserverKind::PlasticCtm);
        let mut state = ObserverState166::new(0, 1, 2, &model);
        let pred = step_observer(&model, &mut state, &[f32::NAN; OBS_X_DIM], 1);
        assert!(pred.mean_rel_gap_delta.is_finite());
        let mut ctrl = ControllerState166::new(ControllerMode166::MyopicVoc, 1000000, 1);
        assert_eq!(ctrl.choose_action(&[pred; 3], 0.0, 0.1, state.residual_ema, 500000, true),
                   ComputeAction166::CpuFastBlock);
        assert!(ctrl.conformal_fallback_active);
        state.observe_feedback(f32::NAN, &model);
        assert!(state.ctm_fast_w.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn selective_transfer_resets_resid_ema_and_checks_digest() {
        let model = ObserverModel166::synthetic(ObserverKind::Lstm);
        let mut state = ObserverState166::new(0, 1, 2, &model);
        state.h.fill(0.8);
        state.residual_ema = f32::INFINITY;
        state.last_phi.fill(1.0);
        state.selective_transfer(2, 3, 0.5, &model);
        assert_eq!(state.h[0], 0.4);
        assert_eq!(state.residual_ema, 0.0);
        assert_eq!(state.last_phi, [0.0; OBS_PHI_DIM]);
        let other = ObserverModel166::synthetic(ObserverKind::LstmResidual);
        state.selective_transfer(3, 4, 0.5, &other);
        assert_eq!(state.weights_digest, other.weights_digest);
        assert_eq!(state.h, [0.0; OBS_H_DIM]);
    }

    #[test]
    #[should_panic(expected = "dot_f32 slice length mismatch")]
    fn dot_f32_mismatched_len_panics_in_release() {
        dot_f32(&[1.0; 16], &[1.0; 4]);
    }

    #[test]
    fn dot_f32_avx2_equals_scalar_for_lengths_0_to_129() {
        let a: Vec<_> = (0..129).map(|i| (i as f32 * 0.13).sin() * 0.1).collect();
        let b: Vec<_> = (0..129).map(|i| (i as f32 * 0.29).cos()).collect();
        for len in 0..=129 {
            let expected = dot_f32_scalar(&a[..len], &b[..len]);
            assert!((dot_f32(&a[..len], &b[..len]) - expected).abs() < 1e-6, "len={len}");
        }
    }

    #[test]
    fn runtime_avx2_dispatch_matches_scalar_and_no_native_cpu_flag() {
        assert!(!include_str!("../../.cargo/config.toml").contains("target-cpu=native"));
        #[cfg(target_arch = "x86_64")]
        assert_eq!(avx2_fma_available(), is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"));
        dot_f32_avx2_equals_scalar_for_lengths_0_to_129();
    }

    #[test]
    fn avx2_fma_dot_matches_scalar() {
        let a: Vec<f32> = (0..67).map(|i| ((i as f32) * 0.13).sin()).collect();
        let b: Vec<f32> = (0..67).map(|i| ((i as f32) * 0.29).cos()).collect();
        let d_simd = dot_f32(&a, &b);
        let d_scal = dot_f32_scalar(&a, &b);
        assert!((d_simd - d_scal).abs() < 1e-5, "simd={d_simd} scal={d_scal}");
    }

    #[test]
    fn root_reset_and_worker_isolation() {
        let m = ObserverModel166::synthetic(ObserverKind::LstmResidual);
        let mut s1 = ObserverState166::new(0, 1, 111, &m);
        let mut s2 = ObserverState166::new(1, 2, 222, &m);
        let x = [0.2f32; OBS_X_DIM];
        let p_init = step_observer(&m, &mut s1, &x, 0);
        s1.observe_feedback(0.75, &m);
        let _ = step_observer(&m, &mut s1, &x, 1);
        // s2 must remain completely unaffected and identical to fresh s1 after reset
        let p_s2 = step_observer(&m, &mut s2, &x, 0);
        assert!((p_init.pred_gain - p_s2.pred_gain).abs() < 1e-7);
        s1.reset_for_root(3, 333, m.weights_digest, m.lambda_ridge);
        let p_reset = step_observer(&m, &mut s1, &x, 0);
        assert!((p_init.pred_gain - p_reset.pred_gain).abs() < 1e-7);
    }

    #[test]
    fn plastic_ctm_frobenius_stability_under_shocks() {
        let m = ObserverModel166::synthetic(ObserverKind::PlasticCtm);
        let mut st = ObserverState166::new(0, 1, 1, &m);
        for t in 0..80 {
            let x = if t % 15 == 0 { [1e5f32; OBS_X_DIM] } else { [0.3f32; OBS_X_DIM] };
            let pred = step_observer(&m, &mut st, &x, t % 3);
            assert!(pred.pred_gain.is_finite() && pred.p_flip.is_finite());
            st.observe_feedback(1e4, &m);
            let frob: f32 = st.ctm_fast_w.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!(frob <= m.beta_fast_max + 1e-5, "frob={frob}");
        }
    }

    #[test]
    fn sherman_morrison_initial_zero_and_symmetry() {
        let m = ObserverModel166::synthetic(ObserverKind::LstmResidual);
        let mut st = ObserverState166::new(0, 1, 1, &m);
        let phi = [0.25f32; OBS_PHI_DIM];
        assert_eq!(st.ridge_predict(&phi), 0.0);
        for k in 0..20 {
            st.ridge_update(&phi, if k % 2 == 0 { 0.4 } else { -0.2 });
        }
        for i in 0..OBS_PHI_DIM {
            for j in 0..OBS_PHI_DIM {
                assert!((st.ridge_p[i * OBS_PHI_DIM + j] - st.ridge_p[j * OBS_PHI_DIM + i]).abs() < 1e-6);
            }
        }
    }
}
