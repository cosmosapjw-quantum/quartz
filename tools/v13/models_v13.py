"""QUARTZ v1.3 L02 GPU Reader Models (H0 baseline + H1 Covariance-Direction + Ablations).

Preserves H0 (`training169.Reader`: Quick-CapsNet + capsule Transformer + direct legal-action
readout + local_mod SE, WIDTH=192, K=16, 2 layers) and adds H1:
  h = X^T (X mu) / ||X||_F^2,   X = C - mu,   h = 0 if ||X||_F^2 == 0
accumulated in FP32, slot-permutation invariant, O(Kd) time/memory, exact matched parameter count
with `matched_mean` (`delta: Linear(WIDTH, WIDTH, bias=False)` initialized to 0).
Mathematical spectral norm bound: ||h||_2 <= ||mu||_2 (MathHarness SOS C9a5f1214dc).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

SRC = Path(__file__).resolve().parents[2]
DOC169 = SRC / "docs/research/quartz_origin169_option_20261212"
DOC168 = SRC / "docs/research/quartz_origin168_switch_20261212"
for p in (DOC168, DOC169):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from model168 import Q, Router  # noqa: E402
from training169 import WIDTH, Lattice, relative  # noqa: E402


def cov_direction_fp32(c: torch.Tensor, eps: float = 0.0) -> torch.Tensor:
    """Compute h = X^T (X mu) / ||X||_F^2 in FP32 per batch item, returning 0 if ||X||_F^2 <= eps.

    Args:
        c: Capsule tensor of shape [B, K, D].
        eps: Non-negative threshold below which output is set to exact 0.
    Returns:
        Tensor of shape [B, D] in `c.dtype`, slot-permutation invariant, with ||h||_2 <= ||mu||_2.
    """
    cf = c.float()
    mu = cf.mean(dim=1)  # [B, D]
    x = cf - mu.unsqueeze(1)  # [B, K, D]
    frob2 = (x * x).sum(dim=(1, 2), keepdim=False)  # [B]
    # X @ mu -> [B, K]
    x_mu = torch.bmm(x, mu.unsqueeze(-1)).squeeze(-1)  # [B, K]
    # X^T @ (X @ mu) -> [B, D]
    num = torch.bmm(x.transpose(1, 2), x_mu.unsqueeze(-1)).squeeze(-1)  # [B, D]
    valid = frob2 > eps
    safe_denom = torch.where(valid, frob2, torch.ones_like(frob2)).unsqueeze(-1)
    h = torch.where(valid.unsqueeze(-1), num / safe_denom, torch.zeros_like(num))
    return h.to(c.dtype)


def orth_cov_direction_fp32(c: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Compute H1b orthogonal innovation: h_perp = h - (<h, mu>/||mu||^2) * mu in FP32.

    By Popoviciu's inequality on eigenvalues of A = X^T X / ||X||_F^2 in [0, 1],
    ||h_perp||_2 <= ||mu||_2 / 2 (exact witness 0.5000, verified in R06 H-R06-ORTH-COVDIR).
    Returns exact 0 if ||X||_F^2 <= eps or ||mu||^2 <= eps.
    """
    cf = c.float()
    mu = cf.mean(dim=1)
    h = cov_direction_fp32(cf, eps=eps)
    mu_n2 = (mu * mu).sum(dim=-1, keepdim=True)
    valid = mu_n2 > eps
    safe_mu2 = torch.where(valid, mu_n2, torch.ones_like(mu_n2))
    proj = (h * mu).sum(dim=-1, keepdim=True) / safe_mu2
    h_perp = torch.where(valid, h - proj * mu, torch.zeros_like(h))
    return h_perp.to(c.dtype)


def cov_direction_explicit_matrix(c: torch.Tensor, eps: float = 0.0) -> torch.Tensor:
    """Reference O(Kd^2) implementation forming explicit X^T X for unit-test parity."""
    cf = c.float()
    mu = cf.mean(dim=1)
    x = cf - mu.unsqueeze(1)
    cov = torch.bmm(x.transpose(1, 2), x)  # [B, D, D]
    tr = cov.diagonal(dim1=1, dim2=2).sum(dim=1)  # [B]
    num = torch.bmm(cov, mu.unsqueeze(-1)).squeeze(-1)
    valid = tr > eps
    safe = torch.where(valid, tr, torch.ones_like(tr)).unsqueeze(-1)
    h = torch.where(valid.unsqueeze(-1), num / safe, torch.zeros_like(num))
    return h.to(c.dtype)


class ReaderV13(nn.Module):
    """Unified Reader supporting H0 modes (`mean`, `spread`, `matched_mean`), H1 (`covdir`),
    and structural ablations (`use_se=False`, `use_transformer=False`)."""

    def __init__(
        self,
        mode: str = "matched_mean",  # mean | spread | matched_mean | covdir
        *,
        width: int = WIDTH,
        k_slots: int = 16,
        n_layers: int = 2,
        use_se: bool = True,
        use_transformer: bool = True,
        cov_eps: float = 0.0,
    ):
        super().__init__()
        if mode not in ("mean", "spread", "matched_mean", "covdir", "orth_covdir"):
            raise ValueError(f"unsupported mode: {mode}")
        self.mode = mode
        self.width = width
        self.k_slots = k_slots
        self.n_layers = n_layers
        self.use_se = use_se
        self.use_transformer = use_transformer
        self.cov_eps = cov_eps

        se_mode = "local_mod" if use_se else "none"
        self.core = Q.QcnRtNet(
            "qcn_rt_direct_se", d=width, K=k_slots, n_layers=n_layers, se_mode=se_mode
        )
        self.core.stem = Lattice(width)
        self.core.tr = Router(self.core.tr, use_transformer)
        self.delta = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.delta.weight)
        self.delta.requires_grad_(mode != "mean")

    def feature_from_capsules(self, c: torch.Tensor) -> torch.Tensor:
        if self.mode == "matched_mean":
            mu0 = c.mean(1)
            return mu0 / (mu0.abs().mean(-1, keepdim=True) + 1e-8)
        if self.mode == "covdir":
            return cov_direction_fp32(c, eps=self.cov_eps)
        if self.mode == "orth_covdir":
            return orth_cov_direction_fp32(c, eps=max(1e-12, self.cov_eps))
        return relative(c)

    def forward(self, b: dict[str, Any]):
        r = self.core(b)
        c = r["capsules"]
        v = r["value"]
        mu0 = c.mean(1)
        feat = self.feature_from_capsules(c)
        mu = mu0 + self.delta(feat)
        alt = self.core.val_head(torch.cat([mu, b["G"]], 1)).squeeze(-1)
        out_v = v if self.mode == "mean" else alt
        return r["logits"], out_v, v, c, alt
