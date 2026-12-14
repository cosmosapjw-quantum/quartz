//! Origin166 Explicit Mathematical Meta-Controller & Static GPU Cache Isolation (§9, §11).
//!
//! Strictly obeys Contract §2.1 & §4: every computation choice is traceable to an explicit
//! mathematical decision law consuming ONLY statistical predictions from `ObserverPrediction166`.

use crate::mcts::observer166::{erf_approx, sanitize_f32, ObserverPrediction166};
use serde::Serialize;
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum ControllerMode166 {
    FixedV5Eb,
    InstUncertainty,
    RelGapAlloc,
    MyopicVoc,
    NonMyopic2StepPrimalDual,
    EventDrivenBlock,
    SignedSwitch,
    BudgetAlloc,
    BudgetAllocGpu,
    QuartzProd,
    QuartzVoiLc174,
}

impl ControllerMode166 {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "fixed_v5eb" | "fixed" => Ok(Self::FixedV5Eb),
            "inst_uncertainty" | "uncertainty" => Ok(Self::InstUncertainty),
            "rel_gap" | "relgap" => Ok(Self::RelGapAlloc),
            "myopic_voc" | "myopic" => Ok(Self::MyopicVoc),
            "nonmyopic_2step_pd" | "nonmyopic" | "coevol" => Ok(Self::NonMyopic2StepPrimalDual),
            "event_driven" | "event" => Ok(Self::EventDrivenBlock),
            "signed_switch" => Ok(Self::SignedSwitch),
            "budget_alloc" | "alloc" => Ok(Self::BudgetAlloc),
            "budget_alloc_gpu" | "alloc_gpu" | "voi_gpu" => Ok(Self::BudgetAllocGpu),
            "quartz_prod" | "prod" | "prod173" => Ok(Self::QuartzProd),
            "quartz_voi_lc174" | "voi_lc174" => Ok(Self::QuartzVoiLc174),
            _ => Err(format!("unknown controller mode {s}")),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::FixedV5Eb => "fixed_v5eb",
            Self::InstUncertainty => "inst_uncertainty",
            Self::RelGapAlloc => "rel_gap",
            Self::MyopicVoc => "myopic_voc",
            Self::NonMyopic2StepPrimalDual => "nonmyopic_2step_pd",
            Self::EventDrivenBlock => "event_driven",
            Self::SignedSwitch => "signed_switch",
            Self::BudgetAlloc => "budget_alloc",
            Self::BudgetAllocGpu => "budget_alloc_gpu",
            Self::QuartzProd => "quartz_prod",
            Self::QuartzVoiLc174 => "quartz_voi_lc174",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum ComputeAction166 {
    Stop,
    CpuFastBlock,
    FocusTop2Block,
    GpuEval,
}

#[derive(Clone, Debug, Serialize)]
pub struct ControllerState166 {
    pub mode: ControllerMode166,
    pub total_budget_ns: u64,
    pub blocks_done: u32,
    pub focus_done: u32,
    pub min_blocks: u32,
    pub gpu_evals_done: u32,
    pub max_gpu_evals_per_root: u32,
    pub dv_ema: f32,
    pub cost_ema_ms: f32,
    pub conformal_fallback_active: bool,
    pub conformal_threshold: f32,
    pub last_rho: f32,
}

impl ControllerState166 {
    pub fn should_invoke_observer(&self, tv: f32, gap_change: f32, flipped: bool, since: u32) -> bool {
        self.should_invoke_observer_with_visits(tv, gap_change, flipped, since, u32::MAX)
    }

    /// Visit-calibrated observer invocation gate (Origin173 C09 Fix R-2):
    /// Ensures non-GPU FocusTop2Block maturity requires `n_total >= 64` root simulations
    /// (matching 4 * 16 = 64 in GPU arenas) regardless of `block_sims` granularity (e.g. 8 vs 16).
    pub fn should_invoke_observer_with_visits(
        &self,
        tv: f32,
        gap_change: f32,
        flipped: bool,
        since: u32,
        n_total: u32,
    ) -> bool {
        if self.mode == ControllerMode166::FixedV5Eb {
            return false;
        }
        if self.mode == ControllerMode166::BudgetAlloc
            && (self.blocks_done < 4 || self.focus_done.saturating_mul(3) > self.blocks_done)
        {
            return false;
        }
        if matches!(
            self.mode,
            ControllerMode166::BudgetAllocGpu
                | ControllerMode166::QuartzProd
                | ControllerMode166::QuartzVoiLc174
        ) {
            if self.blocks_done < 2 {
                return false;
            }
            if self.gpu_evals_done >= self.max_gpu_evals_per_root
                && (self.blocks_done < 4
                    || (matches!(
                        self.mode,
                        ControllerMode166::QuartzProd | ControllerMode166::QuartzVoiLc174
                    ) && n_total < 64)
                    || self.focus_done.saturating_mul(3) > self.blocks_done)
            {
                return false;
            }
        }
        !(matches!(
            self.mode,
            ControllerMode166::EventDrivenBlock
                | ControllerMode166::SignedSwitch
                | ControllerMode166::BudgetAlloc
                | ControllerMode166::BudgetAllocGpu
                | ControllerMode166::QuartzProd
                | ControllerMode166::QuartzVoiLc174
        ) && tv < 0.05 && gap_change < 0.02 && !flipped && since < 4)
    }

    pub fn new(mode: ControllerMode166, total_budget_ns: u64, max_gpu_evals: u32) -> Self {
        Self {
            mode,
            total_budget_ns: total_budget_ns.max(1),
            blocks_done: 0,
            focus_done: 0,
            min_blocks: 2,
            gpu_evals_done: 0,
            max_gpu_evals_per_root: max_gpu_evals,
            dv_ema: 0.03,
            cost_ema_ms: 0.25,
            conformal_fallback_active: false,
            conformal_threshold: 0.35,
            last_rho: 0.01,
        }
    }

    pub fn update_dual_shadow_price(&mut self, observed_dv: f32, elapsed_block_ms: f32, remaining_ns: u64) {
        self.blocks_done += 1;
        self.dv_ema = 0.75 * sanitize_f32(self.dv_ema, 0.03, 1e-4, 1.0)
            + 0.25 * sanitize_f32(observed_dv.abs(), 0.03, 1e-4, 1.0);
        self.cost_ema_ms = 0.75 * sanitize_f32(self.cost_ema_ms, 0.25, 0.01, 50.0)
            + 0.25 * sanitize_f32(elapsed_block_ms, 50.0, 0.01, 50.0);
        let b_init_ms = (self.total_budget_ns as f32) / 1e6;
        let b_rem_ms = (remaining_ns as f32) / 1e6;
        let scarcity = (b_init_ms / (b_rem_ms + self.cost_ema_ms)).clamp(0.5, 8.0);
        self.last_rho = (0.15 * (self.dv_ema / self.cost_ema_ms) * scarcity).clamp(0.002, 0.50);
    }

    /// Analytic Gaussian + 3-Quantile blended Value of Computation (R01).
    pub fn blended_voc(pred: &ObserverPrediction166, gap: f32) -> f32 {
        let sig = pred.std_rel_gap_delta.max(1e-4);
        let m = pred.mean_rel_gap_delta;
        let z = (m - gap) / sig;
        let cdf = 0.5 * (1.0 + erf_approx(z / std::f32::consts::SQRT_2));
        let pdf = (-0.5 * z * z).exp() * 0.398_942_28;
        let v_gauss = (sig * pdf + (m - gap) * cdf).max(0.0);
        let v_q = 0.25 * (pred.q10 - gap).max(0.0)
            + 0.45 * (pred.q50 - gap).max(0.0)
            + 0.30 * (pred.q90 - gap).max(0.0);
        v_gauss.max(v_q)
    }

    /// Explicit mathematical decision rule (R07).
    /// `preds`: `[pred_cpu_fast, pred_focus_top2, pred_gpu_eval]`.
    pub fn choose_action(
        &mut self,
        preds: &[ObserverPrediction166; 3],
        gap_12: f32,
        top1_std: f32,
        observer_resid_ema: f32,
        remaining_ns: u64,
        gpu_available: bool,
    ) -> ComputeAction166 {
        self.choose_action_with_context(
            preds,
            gap_12,
            top1_std,
            1.0,
            observer_resid_ema,
            remaining_ns,
            gpu_available,
            false,
            1_500_000,
        )
    }

    /// Extended explicit mathematical decision rule with posterior mass concentration (`top12_share`)
    /// and calibrated GPU PV-frontier feasibility (`uncached_pv_ready`, `gpu_call_budget_ns`).
    #[allow(clippy::too_many_arguments)]
    pub fn choose_action_with_context(
        &mut self,
        preds: &[ObserverPrediction166; 3],
        gap_12: f32,
        top1_std: f32,
        top12_share: f32,
        observer_resid_ema: f32,
        remaining_ns: u64,
        gpu_available: bool,
        uncached_pv_ready: bool,
        gpu_call_budget_ns: u64,
    ) -> ComputeAction166 {
        self.conformal_fallback_active = !observer_resid_ema.is_finite()
            || !self.conformal_threshold.is_finite() || observer_resid_ema > self.conformal_threshold
            || !gap_12.is_finite() || !top1_std.is_finite() || !self.last_rho.is_finite();
        if remaining_ns == 0 {
            return ComputeAction166::Stop;
        }
        // Conformal safety guard (§9.2): fall back smoothly to V5_eb if observer drifts out-of-distribution
        if self.mode == ControllerMode166::FixedV5Eb || self.conformal_fallback_active {
            return ComputeAction166::CpuFastBlock;
        }

        let rem_ms = remaining_ns as f32 / 1e6;
        let cost_ms = [
            (preds[0].pred_log_cost_us.exp() / 1000.0).clamp(0.02, 10.0),
            (preds[1].pred_log_cost_us.exp() / 1000.0).clamp(0.02, 10.0),
            (preds[2].pred_log_cost_us.exp() / 1000.0).clamp(0.20, 25.0),
        ];

        match self.mode {
            ControllerMode166::FixedV5Eb => ComputeAction166::CpuFastBlock,
            ControllerMode166::InstUncertainty => {
                if self.blocks_done >= self.min_blocks && top1_std < 0.05 {
                    ComputeAction166::Stop
                } else if gpu_available && self.gpu_evals_done < self.max_gpu_evals_per_root && top1_std > 0.25 && rem_ms > cost_ms[2] {
                    ComputeAction166::GpuEval
                } else {
                    ComputeAction166::CpuFastBlock
                }
            }
            ControllerMode166::RelGapAlloc => {
                if self.blocks_done >= self.min_blocks && gap_12 > 0.35 && top1_std < 0.12 {
                    ComputeAction166::Stop
                } else if gap_12 < 0.15 {
                    ComputeAction166::FocusTop2Block
                } else {
                    ComputeAction166::CpuFastBlock
                }
            }
            ControllerMode166::SignedSwitch => {
                let mut best = ComputeAction166::Stop;
                let mut score = 0.0;
                for (i, action) in [ComputeAction166::CpuFastBlock, ComputeAction166::FocusTop2Block]
                    .into_iter().enumerate()
                {
                    if cost_ms[i] > rem_ms { continue; }
                    let gain = feasible_gain(&preds[i]);
                    let net = gain - self.last_rho * cost_ms[i];
                    if net > score {
                        score = net;
                        best = action;
                    }
                }
                // The third observer channel was trained on deeper CPU rollouts.
                // No incremental GPU proposal until its own costs and gains are calibrated.
                if best == ComputeAction166::Stop && self.blocks_done < self.min_blocks
                    && cost_ms[0] <= rem_ms
                {
                    return ComputeAction166::CpuFastBlock;
                }
                best
            }
            ControllerMode166::BudgetAlloc => {
                // Origin171 R02-R04 Zero-Salvage KKT Budget-Conserving Allocation:
                // Never forfeit unused per-move HardBudget via Stop while remaining_ns > 0.
                // Enforce tree maturity (blocks_done >= 4, N06 lifetime_age recovery) and
                // broad exploration floor (focus_done * 3 <= blocks_done, <= 1/3 FocusTop2).
                // Switch to FocusTop2Block only on contested top-2 SNR band when observer
                // marginal bang-per-buck strictly exceeds CpuFastBlock.
                let mature = self.blocks_done >= 4;
                let under_focus_cap = self.focus_done.saturating_mul(3) <= self.blocks_done;
                let contested = gap_12 > 0.0 && gap_12 < 1.25 * top1_std.max(0.02);
                if mature && under_focus_cap && contested && cost_ms[1] <= rem_ms {
                    let g0 = 0.5 * Self::blended_voc(&preds[0], gap_12)
                        + 0.5 * feasible_gain(&preds[0]).max(0.0);
                    let g1 = 0.5 * Self::blended_voc(&preds[1], gap_12)
                        + 0.5 * feasible_gain(&preds[1]).max(0.0);
                    let r0 = g0 / cost_ms[0];
                    let r1 = g1 / cost_ms[1];
                    if r0.is_finite() && r1.is_finite() && r1 > r0 + 0.02 {
                        self.focus_done += 1;
                        return ComputeAction166::FocusTop2Block;
                    }
                }
                ComputeAction166::CpuFastBlock
            }
            ControllerMode166::BudgetAllocGpu => {
                // Origin172 R02-R05 Calibrated Live-GPU VOI + Lineage-Recovered Majority Gate:
                // 1. Zero-Salvage KKT dominance: never return Stop while remaining_ns > 0.
                // 2. Calibrated mid-search 2-ply GPU PV re-prefetch when uncached PV frontier
                //    exists, deadline guard (remaining_ns > gpu_call_budget_ns) holds, and
                //    uncertainty or observer GPU VOI justifies 1 batched Tier-12 call.
                // 3. Recovered Origin169 lineage gate ("top two have majority", top12_share >= 0.50)
                //    plus maturity (blocks_done >= 4) and broad floor (focus_done*3 <= blocks_done)
                //    eliminates wide-branching FocusTop2 starvation (e.g., 15x15 Gomoku K>>N).
                if gpu_available
                    && uncached_pv_ready
                    && self.blocks_done >= 2
                    && self.gpu_evals_done < self.max_gpu_evals_per_root
                    && remaining_ns > gpu_call_budget_ns
                {
                    let g0 = 0.5 * Self::blended_voc(&preds[0], gap_12)
                        + 0.5 * feasible_gain(&preds[0]).max(0.0);
                    let g2 = 0.5 * Self::blended_voc(&preds[2], gap_12)
                        + 0.5 * feasible_gain(&preds[2]).max(0.0);
                    let high_uncertainty =
                        gap_12 < 1.75 * top1_std.max(0.04) || top1_std > 0.12;
                    let voi_beats_cpu = (g2 / cost_ms[2]).is_finite()
                        && (g0 / cost_ms[0]).is_finite()
                        && (g2 / cost_ms[2]) > (g0 / cost_ms[0]);
                    if high_uncertainty || voi_beats_cpu {
                        return ComputeAction166::GpuEval;
                    }
                }
                let mature = self.blocks_done >= 4;
                let under_focus_cap = self.focus_done.saturating_mul(3) <= self.blocks_done;
                let top2_majority = top12_share.is_finite() && top12_share >= 0.50;
                let contested = gap_12 > 0.0 && gap_12 < 1.25 * top1_std.max(0.02);
                if mature && under_focus_cap && top2_majority && contested && cost_ms[1] <= rem_ms {
                    let g0 = 0.5 * Self::blended_voc(&preds[0], gap_12)
                        + 0.5 * feasible_gain(&preds[0]).max(0.0);
                    let g1 = 0.5 * Self::blended_voc(&preds[1], gap_12)
                        + 0.5 * feasible_gain(&preds[1]).max(0.0);
                    let r0 = g0 / cost_ms[0];
                    let r1 = g1 / cost_ms[1];
                    if r0.is_finite() && r1.is_finite() && r1 > r0 + 0.02 {
                        self.focus_done += 1;
                        return ComputeAction166::FocusTop2Block;
                    }
                }
                ComputeAction166::CpuFastBlock
            }
            ControllerMode166::QuartzProd => {
                // Origin173 Production Controller (R02-R05):
                // 1. Zero-Salvage KKT dominance: never return Stop while remaining_ns > 0.
                // 2. Calibrated mid-search 2-ply GPU PV evaluation ONLY when separate Tier-12 EMA
                //    opportunity-cost guard (`uncached_pv_ready` already enforces 7*est_tier12 <= rem_ns)
                //    and strict deadline guard (`remaining_ns > gpu_call_budget_ns`) pass AND
                //    observer VOI strictly justifies the batch (never starving expensive-GPU wide lanes).
                // 3. Recovered Origin169 lineage majority gate (`top12_share >= 0.50`) + lifetime-age
                //    maturity (`blocks_done >= 4`) + 1/3 FocusTop2 exploration floor.
                if gpu_available
                    && uncached_pv_ready
                    && self.blocks_done >= 2
                    && self.gpu_evals_done < self.max_gpu_evals_per_root
                    && remaining_ns > gpu_call_budget_ns
                {
                    let g0 = 0.5 * Self::blended_voc(&preds[0], gap_12)
                        + 0.5 * feasible_gain(&preds[0]).max(0.0);
                    let g2 = 0.5 * Self::blended_voc(&preds[2], gap_12)
                        + 0.5 * feasible_gain(&preds[2]).max(0.0);
                    let contested_uncertain =
                        gap_12 < 1.25 * top1_std.max(0.04) && top1_std > 0.14;
                    let voi_beats_cpu = (g2 / cost_ms[2]).is_finite()
                        && (g0 / cost_ms[0]).is_finite()
                        && (g2 / cost_ms[2]) > (g0 / cost_ms[0]);
                    if contested_uncertain || voi_beats_cpu {
                        return ComputeAction166::GpuEval;
                    }
                }
                let mature = self.blocks_done >= 4;
                let under_focus_cap = self.focus_done.saturating_mul(3) <= self.blocks_done;
                let top2_majority = top12_share.is_finite() && top12_share >= 0.50;
                let contested = gap_12 > 0.0 && gap_12 < 1.25 * top1_std.max(0.02);
                if mature && under_focus_cap && top2_majority && contested && cost_ms[1] <= rem_ms {
                    let g0 = 0.5 * Self::blended_voc(&preds[0], gap_12)
                        + 0.5 * feasible_gain(&preds[0]).max(0.0);
                    let g1 = 0.5 * Self::blended_voc(&preds[1], gap_12)
                        + 0.5 * feasible_gain(&preds[1]).max(0.0);
                    let r0 = g0 / cost_ms[0];
                    let r1 = g1 / cost_ms[1];
                    if r0.is_finite() && r1.is_finite() && r1 > r0 + 0.02 {
                        self.focus_done += 1;
                        return ComputeAction166::FocusTop2Block;
                    }
                }
                ComputeAction166::CpuFastBlock
            }
            ControllerMode166::QuartzVoiLc174 => {
                // Origin174 R05: Lower-Confidence Risk-Reduction Metareasoning Candidate.
                // Chooses argmax(lower_benefit - lambda * upper_time_us) among feasible safe
                // compute actions where upper_time_us + return_reserve_us <= remaining_us,
                // else retains certified legal incumbent (CpuFastBlock under Zero-Salvage KKT).
                // lambda (utility/us) is estimated online from empirical shadow price dv_ema/cost_ema.
                let rem_us = remaining_ns as f32 / 1000.0;
                let reserve_us = 350.0f32;
                let conf_scale =
                    (1.0 - (observer_resid_ema / self.conformal_threshold).clamp(0.0, 0.80))
                        .max(0.20);
                let lambda_util_per_us =
                    (self.dv_ema / (self.cost_ema_ms.max(0.05) * 1000.0)).clamp(1e-6, 5e-4);

                let lower_benefit = |p: &ObserverPrediction166| -> f32 {
                    let q10_gain = (p.q10 - gap_12).max(0.0);
                    let voc = Self::blended_voc(p, gap_12);
                    let fg = feasible_gain(p).max(0.0);
                    let conservative = (0.5 * q10_gain + 0.5 * voc.min(fg.max(q10_gain))) * conf_scale;
                    if conservative.is_finite() { conservative.max(0.0) } else { 0.0 }
                };

                let mut best_act = ComputeAction166::CpuFastBlock;
                let base_ut_us = (1.35 * cost_ms[0] * 1000.0).max(20.0);
                let mut best_net = if base_ut_us + reserve_us <= rem_us {
                    (lower_benefit(&preds[0]) - lambda_util_per_us * base_ut_us).max(0.0)
                } else {
                    0.0
                };

                // Candidate 1: FocusTop2Block (guarded by maturity, top2 majority, 1/3 floor)
                let mature = self.blocks_done >= 4;
                let under_focus_cap = self.focus_done.saturating_mul(3) <= self.blocks_done;
                let top2_majority = top12_share.is_finite() && top12_share >= 0.50;
                let contested = gap_12 > 0.0 && gap_12 < 1.25 * top1_std.max(0.02);
                if mature && under_focus_cap && top2_majority && contested {
                    let ut_us = (1.35 * cost_ms[1] * 1000.0).max(20.0);
                    if ut_us + reserve_us <= rem_us {
                        let net = lower_benefit(&preds[1]) - lambda_util_per_us * ut_us;
                        if net.is_finite() && net > best_net {
                            best_net = net;
                            best_act = ComputeAction166::FocusTop2Block;
                        }
                    }
                }

                // Candidate 2: Mid-search PV GpuEval (strict upper-time + reserve feasibility)
                if gpu_available
                    && uncached_pv_ready
                    && self.blocks_done >= 2
                    && self.gpu_evals_done < self.max_gpu_evals_per_root
                    && remaining_ns > gpu_call_budget_ns
                {
                    let ut_us = (1.35 * (gpu_call_budget_ns as f32 / 1000.0)).max(cost_ms[2] * 1000.0);
                    if ut_us + reserve_us <= rem_us {
                        let net = lower_benefit(&preds[2]) - lambda_util_per_us * ut_us;
                        if net.is_finite() && net > best_net {
                            best_act = ComputeAction166::GpuEval;
                        }
                    }
                }

                if best_act == ComputeAction166::FocusTop2Block {
                    self.focus_done += 1;
                }
                best_act
            }
            ControllerMode166::MyopicVoc => {
                let mut best_act = if self.blocks_done >= self.min_blocks {
                    ComputeAction166::Stop
                } else {
                    ComputeAction166::CpuFastBlock
                };
                let mut best_net = if self.blocks_done >= self.min_blocks { 0.0f32 } else { f32::NEG_INFINITY };
                let actions = [
                    (0, ComputeAction166::CpuFastBlock, true),
                    (1, ComputeAction166::FocusTop2Block, true),
                    (2, ComputeAction166::GpuEval, gpu_available && self.gpu_evals_done < self.max_gpu_evals_per_root),
                ];
                for (idx, act, ok) in actions {
                    if !ok || rem_ms < cost_ms[idx] { continue; }
                    let g1 = 0.5 * Self::blended_voc(&preds[idx], gap_12) + 0.5 * preds[idx].pred_gain.max(0.0);
                    let net = g1 - self.last_rho * cost_ms[idx];
                    if net.is_finite() && net > best_net {
                        best_net = net;
                        best_act = act;
                    }
                }
                best_act
            }
            ControllerMode166::NonMyopic2StepPrimalDual | ControllerMode166::EventDrivenBlock => {
                // Conformal LCB shrinkage scales down overconfident early stopping when residual is non-trivial
                let lcb_factor = (1.0 - (observer_resid_ema / self.conformal_threshold).clamp(0.0, 0.85)).max(0.15);
                let mut best_act = if self.blocks_done >= self.min_blocks {
                    ComputeAction166::Stop
                } else {
                    ComputeAction166::CpuFastBlock
                };
                let mut best_net = if self.blocks_done >= self.min_blocks { 0.0f32 } else { f32::NEG_INFINITY };
                let actions = [
                    (0, ComputeAction166::CpuFastBlock, true),
                    (1, ComputeAction166::FocusTop2Block, true),
                    (2, ComputeAction166::GpuEval, gpu_available && self.gpu_evals_done < self.max_gpu_evals_per_root),
                ];
                for (idx, act, ok) in actions {
                    if !ok || rem_ms < cost_ms[idx] { continue; }
                    let v1 = Self::blended_voc(&preds[idx], gap_12);
                    let g1 = 0.5 * v1 + 0.5 * preds[idx].pred_gain.max(0.0);
                    let net1 = g1 - self.last_rho * cost_ms[idx];
                    // Non-myopic 2-step real-option Bellman lookahead (R07 Theorem 4.1):
                    // accounts for 2-block sqrt(2) variance/tail resolution and conditional step-2 cost.
                    let net2 = if rem_ms >= 2.0 * cost_ms[idx] {
                        let sig2 = preds[idx].std_rel_gap_delta * std::f32::consts::SQRT_2;
                        let mut p2 = preds[idx];
                        p2.std_rel_gap_delta = sig2;
                        p2.q90 = (preds[idx].q90 * std::f32::consts::SQRT_2).min(1.5);
                        let v2 = Self::blended_voc(&p2, gap_12);
                        let g2 = (1.0 + 0.5 * preds[idx].sync_regime_score) * v2 + 0.5 * preds[idx].pred_gain.max(0.0);
                        g2 - 1.5 * self.last_rho * cost_ms[idx]
                    } else {
                        net1
                    };
                    // Conservative conformal LCB bonus against premature stopping when observer uncertainty rises
                    let net = net1.max(net2) + (1.0 - lcb_factor) * 0.02;
                    if net.is_finite() && net > best_net {
                        best_net = net;
                        best_act = act;
                    }
                }
                best_act
            }
        }
    }
}

/// Cryptographically keyed static GPU evaluation cache (§11 I_cache_inv).
/// Any weight update changes `weights_digest`, immediately invalidating stale entries.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct StaticGpuCacheKey166 {
    pub lane_id: u16,
    pub encoder_rev: u32,
    pub weights_digest: u64,
    pub player: i8,
    pub state_hash: u64,
    pub canonical_board: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct StaticGpuEvalEntry166 {
    pub policy_probs: Vec<(usize, f32)>,
    pub value: f32,
}

#[derive(Default)]
pub struct StaticGpuCache166 {
    map: HashMap<StaticGpuCacheKey166, StaticGpuEvalEntry166>,
    header_counts: HashMap<(u16, u32, u64, i8, u16, u64), u32>,
    pub hits: u64,
    pub misses: u64,
    pub fast_header_rejects: u64,
    pub invalidations: u64,
    pub active_weights_digest: u64,
    pub max_entries: usize,
}

impl StaticGpuCache166 {
    #[inline]
    fn header_of(key: &StaticGpuCacheKey166) -> (u16, u32, u64, i8, u16, u64) {
        let ply = if key.canonical_board.len() >= 2 {
            u16::from_le_bytes([key.canonical_board[0], key.canonical_board[1]])
        } else {
            0
        };
        (key.lane_id, key.encoder_rev, key.weights_digest, key.player, ply, key.state_hash)
    }

    pub fn new(max_entries: usize, weights_digest: u64) -> Self {
        Self {
            map: HashMap::with_capacity(max_entries.min(4096)),
            header_counts: HashMap::with_capacity(max_entries.min(4096)),
            hits: 0,
            misses: 0,
            fast_header_rejects: 0,
            invalidations: 0,
            active_weights_digest: weights_digest,
            max_entries: max_entries.max(64),
        }
    }

    pub fn clear(&mut self) {
        self.map.clear();
        self.header_counts.clear();
    }

    pub fn set_weights_digest(&mut self, new_digest: u64) {
        if new_digest != self.active_weights_digest {
            self.map.clear();
            self.header_counts.clear();
            self.active_weights_digest = new_digest;
            self.invalidations += 1;
        }
    }

    /// O(1) exact header pre-filter (Origin170 R02): returns `false` iff no entry in `map`
    /// can possibly equal any key with this header tuple, eliminating `encode_planes()` and
    /// `legal_moves()` allocations on misses while preserving 100% exact key verification on hits.
    #[inline]
    pub fn may_contain_header(
        &mut self,
        lane_id: u16,
        encoder_rev: u32,
        weights_digest: u64,
        player: i8,
        ply: u16,
        state_hash: u64,
    ) -> bool {
        if weights_digest != self.active_weights_digest
            || !self.header_counts.contains_key(&(lane_id, encoder_rev, weights_digest, player, ply, state_hash))
        {
            self.misses += 1;
            self.fast_header_rejects += 1;
            false
        } else {
            true
        }
    }

    pub fn get(&mut self, key: &StaticGpuCacheKey166) -> Option<&StaticGpuEvalEntry166> {
        if key.weights_digest != self.active_weights_digest {
            self.misses += 1;
            return None;
        }
        if self.map.contains_key(key) {
            self.hits += 1;
            self.map.get(key)
        } else {
            self.misses += 1;
            None
        }
    }

    pub fn insert(&mut self, key: StaticGpuCacheKey166, val: StaticGpuEvalEntry166) {
        if key.weights_digest != self.active_weights_digest {
            return;
        }
        if self.map.len() >= self.max_entries {
            self.map.clear();
            self.header_counts.clear();
        }
        if !self.map.contains_key(&key) {
            let hdr = Self::header_of(&key);
            *self.header_counts.entry(hdr).or_insert(0) += 1;
        }
        self.map.insert(key, val);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_gpu_cache_invalidates_on_weight_update() {
        let mut cache = StaticGpuCache166::new(256, 1001);
        let k1 = StaticGpuCacheKey166 {
            lane_id: 1, encoder_rev: 1, weights_digest: 1001, player: 1,
            state_hash: 42, canonical_board: vec![1, 2, 0],
        };
        cache.insert(k1.clone(), StaticGpuEvalEntry166 { policy_probs: vec![(0, 1.0)], value: 0.5 });
        assert!(cache.get(&k1).is_some());
        cache.set_weights_digest(2002);
        assert!(cache.get(&k1).is_none());
        assert_eq!(cache.invalidations, 1);
    }

    #[test]
    fn two_tier_cache_zero_false_hits_under_collision_and_mutations() {
        let mut cache = StaticGpuCache166::new(256, 777);
        let mk_board = |ply: u16, n_act: u64, p0: f32, legal: &[u64]| {
            let mut b = Vec::new();
            b.extend_from_slice(&ply.to_le_bytes());
            b.extend_from_slice(&n_act.to_le_bytes());
            b.extend_from_slice(&1u64.to_le_bytes());
            b.extend_from_slice(&p0.to_bits().to_le_bytes());
            for &a in legal { b.extend_from_slice(&a.to_le_bytes()); }
            b
        };
        let base = StaticGpuCacheKey166 {
            lane_id: 8, encoder_rev: 1, weights_digest: 777, player: 1,
            state_hash: 0xABCD, canonical_board: mk_board(5, 225, 0.25, &[1, 2]),
        };
        cache.insert(base.clone(), StaticGpuEvalEntry166 { policy_probs: vec![(1, 0.6), (2, 0.4)], value: 0.125 });

        // Exact header + exact key hits
        assert!(cache.may_contain_header(8, 1, 777, 1, 5, 0xABCD));
        assert!(cache.get(&base).is_some());

        // Forced state_hash collision with 1-ULP plane change, legal permutation, or n_actions change:
        // header matches, full key check strictly rejects (0 false hits!)
        let ulp_f = f32::from_bits(0.25f32.to_bits() + 1);
        for mut_board in [
            mk_board(5, 225, ulp_f, &[1, 2]),
            mk_board(5, 225, 0.25, &[2, 1]),
            mk_board(5, 226, 0.25, &[1, 2]),
        ] {
            assert!(cache.may_contain_header(8, 1, 777, 1, 5, 0xABCD));
            let k = StaticGpuCacheKey166 { canonical_board: mut_board, ..base.clone() };
            assert!(cache.get(&k).is_none());
        }

        // Single header field mutations reject immediately in O(1)
        assert!(!cache.may_contain_header(9, 1, 777, 1, 5, 0xABCD)); // lane
        assert!(!cache.may_contain_header(8, 2, 777, 1, 5, 0xABCD)); // encoder_rev
        assert!(!cache.may_contain_header(8, 1, 778, 1, 5, 0xABCD)); // weights_digest
        assert!(!cache.may_contain_header(8, 1, 777, -1, 5, 0xABCD)); // player
        assert!(!cache.may_contain_header(8, 1, 777, 1, 7, 0xABCD)); // ply
        assert!(!cache.may_contain_header(8, 1, 777, 1, 5, 0xABCE)); // state_hash
        assert_eq!(cache.fast_header_rejects, 6);

        cache.clear();
        assert!(!cache.may_contain_header(8, 1, 777, 1, 5, 0xABCD));
        assert!(cache.get(&base).is_none());
    }

    #[test]
    fn conformal_fallback_protects_against_corrupted_observer() {
        let mut ctrl = ControllerState166::new(ControllerMode166::NonMyopic2StepPrimalDual, 5_000_000, 2);
        ctrl.blocks_done = 5;
        let zero_pred = ObserverPrediction166::default();
        let act = ctrl.choose_action(&[zero_pred, zero_pred, zero_pred], 0.5, 0.01, 0.90, 2_000_000, false);
        assert!(ctrl.conformal_fallback_active);
        assert_eq!(act, ComputeAction166::CpuFastBlock);
    }

    #[test]
    fn nonmyopic_continues_when_myopic_stops() {
        let mut myop = ControllerState166::new(ControllerMode166::MyopicVoc, 10_000_000, 2);
        let mut nonm = ControllerState166::new(ControllerMode166::NonMyopic2StepPrimalDual, 10_000_000, 2);
        myop.blocks_done = 2; nonm.blocks_done = 2;
        myop.last_rho = 0.08; nonm.last_rho = 0.08;
        let p = ObserverPrediction166 {
            mean_rel_gap_delta: 0.0, std_rel_gap_delta: 0.06, cov_top12: 0.0,
            q10: -0.05, q50: 0.0, q90: 0.14, p_flip: 0.02, pred_gain: 0.0,
            pred_log_cost_us: 4.6, sync_regime_score: 0.9,
        };
        let a_myop = myop.choose_action(&[p, p, p], 0.15, 0.06, 0.01, 5_000_000, false);
        let a_nonm = nonm.choose_action(&[p, p, p], 0.15, 0.06, 0.01, 5_000_000, false);
        assert_eq!(a_myop, ComputeAction166::Stop);
        assert_ne!(a_nonm, ComputeAction166::Stop);
    }
}


fn feasible_gain(pred: &ObserverPrediction166) -> f32 {
    if !pred.p_flip.is_finite() || !pred.pred_gain.is_finite() {
        return 0.0;
    }
    let bound = 2.0 * pred.p_flip.clamp(0.0, 1.0);
    pred.pred_gain.clamp(-bound, bound)
}

#[test]
fn signed_switch_preserves_losses_and_abstains() {
    let mut pred = ObserverPrediction166::from_raw(&[0.; 10], None);
    pred.p_flip = 0.125;
    pred.pred_gain = -0.75;
    assert_eq!(feasible_gain(&pred), -0.25);
    let mut ctl = ControllerState166::new(ControllerMode166::SignedSwitch, 5_000_000, 2);
    ctl.blocks_done = ctl.min_blocks;
    let mut ps = [pred; 3];
    ps[2].pred_gain = 1.;
    assert_eq!(ctl.choose_action(&ps, 0., 1., 0., 2_000_000, true), ComputeAction166::Stop);
    ps[1].pred_gain = 1.;
    assert_eq!(ctl.choose_action(&ps, 0., 1., 0., 2_000_000, true), ComputeAction166::FocusTop2Block);
    ps[1].p_flip = 0.;
    assert_eq!(feasible_gain(&ps[1]), 0.);
}

#[test]
fn budget_alloc_never_forfeits_remaining_budget_when_signed_switch_stops() {
    let mut pred = ObserverPrediction166::from_raw(&[0.; 10], None);
    pred.p_flip = 0.1;
    pred.pred_gain = -0.2;
    pred.pred_log_cost_us = 5.5;
    let ps = [pred; 3];
    let mut s_ctl = ControllerState166::new(ControllerMode166::SignedSwitch, 8_000_000, 2);
    let mut b_ctl = ControllerState166::new(ControllerMode166::BudgetAlloc, 8_000_000, 2);
    s_ctl.blocks_done = 4;
    b_ctl.blocks_done = 4;
    assert_eq!(s_ctl.choose_action(&ps, 0.05, 0.2, 0.01, 6_000_000, false), ComputeAction166::Stop);
    assert_eq!(b_ctl.choose_action(&ps, 0.05, 0.2, 0.01, 6_000_000, false), ComputeAction166::CpuFastBlock);
    // Remaining budget == 0 still stops cleanly
    assert_eq!(b_ctl.choose_action(&ps, 0.05, 0.2, 0.01, 0, false), ComputeAction166::Stop);
}

#[test]
fn budget_alloc_enforces_maturity_focus_cap_and_snr_band() {
    let mut p0 = ObserverPrediction166::from_raw(&[0.; 10], None);
    p0.p_flip = 0.1;
    p0.pred_gain = 0.01;
    p0.pred_log_cost_us = 5.5;
    let mut p1 = p0;
    p1.p_flip = 0.5;
    p1.pred_gain = 0.30;
    p1.q90 = 0.40;
    let ps = [p0, p1, p0];

    let mut ctl = ControllerState166::new(ControllerMode166::BudgetAlloc, 8_000_000, 2);
    // Immature tree (blocks_done < 4) must stay on broad CpuFastBlock
    ctl.blocks_done = 2;
    assert!(!ctl.should_invoke_observer(0.5, 0.5, true, 10));
    assert_eq!(ctl.choose_action(&ps, 0.05, 0.2, 0.01, 5_000_000, false), ComputeAction166::CpuFastBlock);

    // Mature tree + contested SNR band + higher bang-per-buck => FocusTop2Block
    ctl.blocks_done = 4;
    assert!(ctl.should_invoke_observer(0.5, 0.5, true, 10));
    assert_eq!(ctl.choose_action(&ps, 0.05, 0.2, 0.01, 5_000_000, false), ComputeAction166::FocusTop2Block);
    assert_eq!(ctl.focus_done, 1);

    // Focus cap (focus_done * 3 <= blocks_done): at blocks=4, focus_done=2 exceeds 4/3 => back to CpuFastBlock
    assert_eq!(ctl.choose_action(&ps, 0.05, 0.2, 0.01, 5_000_000, false), ComputeAction166::FocusTop2Block);
    assert_eq!(ctl.focus_done, 2);
    assert_eq!(ctl.choose_action(&ps, 0.05, 0.2, 0.01, 5_000_000, false), ComputeAction166::CpuFastBlock);

    // Uncontested wide gap (gap_12 >= 1.25 * top1_std) => CpuFastBlock
    ctl.blocks_done = 10;
    assert_eq!(ctl.choose_action(&ps, 0.80, 0.2, 0.01, 5_000_000, false), ComputeAction166::CpuFastBlock);
}

#[test]
fn budget_alloc_falls_back_to_cpu_fast_under_conformal_ood() {
    let mut p = ObserverPrediction166::from_raw(&[0.; 10], None);
    p.p_flip = 0.8;
    p.pred_gain = 0.6;
    p.pred_log_cost_us = 5.0;
    let ps = [p; 3];
    let mut ctl = ControllerState166::new(ControllerMode166::BudgetAlloc, 8_000_000, 2);
    ctl.blocks_done = 6;
    assert_eq!(ctl.choose_action(&ps, 0.05, 0.2, 0.90, 5_000_000, false), ComputeAction166::CpuFastBlock);
    assert!(ctl.conformal_fallback_active);
    assert_eq!(ctl.focus_done, 0);
}

#[test]
fn budget_alloc_gpu_triggers_voi_gpu_and_respects_majority_gate() {
    let mut p0 = ObserverPrediction166::from_raw(&[0.; 10], None);
    p0.p_flip = 0.1;
    p0.pred_gain = 0.01;
    p0.pred_log_cost_us = 5.5;
    let mut p1 = p0;
    p1.p_flip = 0.5;
    p1.pred_gain = 0.30;
    p1.q90 = 0.40;
    let mut p2 = p0;
    p2.p_flip = 0.4;
    p2.pred_gain = 0.25;
    p2.pred_log_cost_us = 7.2;
    let ps = [p0, p1, p2];

    let mut ctl = ControllerState166::new(ControllerMode166::BudgetAllocGpu, 8_000_000, 3);
    ctl.gpu_evals_done = 2;
    ctl.blocks_done = 2;
    assert!(ctl.should_invoke_observer(0.5, 0.5, true, 10));
    // Contested mid-search root with uncached PV frontier and budget margin -> GpuEval
    assert_eq!(
        ctl.choose_action_with_context(&ps, 0.05, 0.2, 0.30, 0.01, 4_500_000, true, true, 2_000_000),
        ComputeAction166::GpuEval
    );
    // Tight remaining budget (<= gpu_call_budget_ns) must NOT risk deadline overrun
    assert_eq!(
        ctl.choose_action_with_context(&ps, 0.05, 0.2, 0.30, 0.01, 1_800_000, true, true, 2_000_000),
        ComputeAction166::CpuFastBlock
    );

    // Wide-branching root (top12_share = 0.28 < 0.50, Rapfi 15x15 Gomoku regime) blocks FocusTop2
    ctl.gpu_evals_done = 3;
    ctl.blocks_done = 5;
    assert_eq!(
        ctl.choose_action_with_context(&ps, 0.05, 0.2, 0.28, 0.01, 4_500_000, false, false, 2_000_000),
        ComputeAction166::CpuFastBlock
    );
    assert_eq!(ctl.focus_done, 0);

    // Concentrated root (top12_share = 0.62 >= 0.50) allows contested FocusTop2Block
    assert_eq!(
        ctl.choose_action_with_context(&ps, 0.05, 0.2, 0.62, 0.01, 4_500_000, false, false, 2_000_000),
        ComputeAction166::FocusTop2Block
    );
    assert_eq!(ctl.focus_done, 1);

    // Remaining == 0 stops cleanly
    assert_eq!(
        ctl.choose_action_with_context(&ps, 0.05, 0.2, 0.62, 0.01, 0, true, true, 2_000_000),
        ComputeAction166::Stop
    );
}

#[test]
fn quartz_prod_parses_respects_majority_and_cost_guards() {
    assert_eq!(ControllerMode166::parse("quartz_prod").unwrap(), ControllerMode166::QuartzProd);
    assert_eq!(ControllerMode166::parse("prod").unwrap(), ControllerMode166::QuartzProd);
    assert_eq!(ControllerMode166::QuartzProd.name(), "quartz_prod");

    let mut p0 = ObserverPrediction166::from_raw(&[0.; 10], None);
    p0.p_flip = 0.1;
    p0.pred_gain = 0.01;
    p0.pred_log_cost_us = 5.5;
    let mut p1 = p0;
    p1.p_flip = 0.5;
    p1.pred_gain = 0.30;
    p1.q90 = 0.40;
    let mut p2 = p0;
    p2.p_flip = 0.4;
    p2.pred_gain = 0.25;
    p2.pred_log_cost_us = 7.2;
    let ps = [p0, p1, p2];

    let mut ctl = ControllerState166::new(ControllerMode166::QuartzProd, 8_000_000, 3);
    ctl.gpu_evals_done = 1;
    ctl.blocks_done = 2;
    // When uncached_pv_ready is false (expensive GPU lane blocked by 7*est_tier12 > rem_ns), never fires GpuEval
    assert_eq!(
        ctl.choose_action_with_context(&ps, 0.05, 0.2, 0.30, 0.01, 5_000_000, true, false, 2_000_000),
        ComputeAction166::CpuFastBlock
    );
    // When cheap GPU lane passes uncached_pv_ready and root is contested + uncertain, fires GpuEval
    assert_eq!(
        ctl.choose_action_with_context(&ps, 0.05, 0.2, 0.30, 0.01, 5_000_000, true, true, 1_500_000),
        ComputeAction166::GpuEval
    );
    // Wide-branching root (top12_share < 0.50) blocks FocusTop2; concentrated root allows it
    ctl.gpu_evals_done = 3;
    ctl.blocks_done = 5;
    assert_eq!(
        ctl.choose_action_with_context(&ps, 0.05, 0.2, 0.25, 0.01, 5_000_000, false, false, 2_000_000),
        ComputeAction166::CpuFastBlock
    );
    assert_eq!(
        ctl.choose_action_with_context(&ps, 0.05, 0.2, 0.65, 0.01, 5_000_000, false, false, 2_000_000),
        ComputeAction166::FocusTop2Block
    );
    // Zero remaining time stops cleanly
    assert_eq!(
        ctl.choose_action_with_context(&ps, 0.05, 0.2, 0.65, 0.01, 0, true, true, 1_500_000),
        ComputeAction166::Stop
    );
}

#[test]
fn test_origin174_quartz_voi_lc174_counterexamples() {
    assert_eq!(
        ControllerMode166::parse("quartz_voi_lc174").unwrap(),
        ControllerMode166::QuartzVoiLc174
    );
    assert_eq!(ControllerMode166::QuartzVoiLc174.name(), "quartz_voi_lc174");

    let mut p0 = ObserverPrediction166::from_raw(&[0.; 10], None);
    p0.p_flip = 0.05;
    p0.pred_gain = 0.01;
    p0.q10 = 0.02;
    p0.q90 = 0.08;
    p0.pred_log_cost_us = 5.0; // ~148 us

    let mut p1 = p0;
    p1.p_flip = 0.55;
    p1.pred_gain = 0.35;
    p1.q10 = 0.25;
    p1.q90 = 0.50;
    p1.pred_log_cost_us = 5.2; // ~181 us

    let mut p2 = p0;
    p2.p_flip = 0.70;
    p2.pred_gain = 0.45;
    p2.q10 = 0.35;
    p2.q90 = 0.65;
    p2.pred_log_cost_us = 7.2; // ~1339 us
    let ps = [p0, p1, p2];

    let mut ctl = ControllerState166::new(ControllerMode166::QuartzVoiLc174, 8_000_000, 3);
    ctl.blocks_done = 5;
    // Counterexample 1: Zero remaining budget stops cleanly (never overshoots)
    assert_eq!(
        ctl.choose_action_with_context(&ps, 0.05, 0.2, 0.65, 0.01, 0, true, true, 1_500_000),
        ComputeAction166::Stop
    );
    // Counterexample 2: Tight reserve violation (remaining 1_800 us < 1.35*1500 + 350 = 2375 us)
    // must NOT fire GpuEval; falls back to feasible FocusTop2Block under mature majority root.
    let act_tight = ctl.choose_action_with_context(
        &ps, 0.05, 0.2, 0.65, 0.01, 1_800_000, true, true, 1_500_000,
    );
    assert_eq!(act_tight, ComputeAction166::FocusTop2Block);
    assert_eq!(ctl.focus_done, 1);

    // Counterexample 3: Wide-branching root (top12_share < 0.50) blocks FocusTop2Block even with high q10,
    // and generous remaining budget (6000 us) permits GpuEval when uncached_pv_ready=true.
    let act_gpu = ctl.choose_action_with_context(
        &ps, 0.05, 0.2, 0.25, 0.01, 6_000_000, true, true, 1_500_000,
    );
    assert_eq!(act_gpu, ComputeAction166::GpuEval);

    // Counterexample 4: NaN observer fields never panic or choose invalid action; stay on safe CpuFastBlock.
    let mut p_nan = p1;
    p_nan.q10 = f32::NAN;
    p_nan.pred_gain = f32::NAN;
    let ps_nan = [p0, p_nan, p_nan];
    assert_eq!(
        ctl.choose_action_with_context(&ps_nan, 0.05, 0.2, 0.65, 0.01, 6_000_000, true, true, 1_500_000),
        ComputeAction166::CpuFastBlock
    );
}
