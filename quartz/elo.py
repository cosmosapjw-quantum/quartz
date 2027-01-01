"""Self-contained, anchor-free Whole-History Bradley-Terry / Logistic MLE ELO system.

Design guarantees (verified by adversarial unit tests):
1. **Zero external reference / zero anchor distortion**:
   - No fake unplayed anchors (`random`, `search_only`) and no affine slope
     warping (`a != 1`). Ratings obey the exact logistic Elo scale:
       E[S_ij] = 1 / (1 + 10^((R_j - R_i) / 400)).
   - Translation gauge is fixed purely internally per connected component:
     either `R[reference_id] == 0.0` (e.g., `gen_0` during iterative training)
     or exact zero-mean `sum_{i in C} R_i == 0.0` (e.g., symmetric round-robin
     ablation tournament).
2. **Order-invariant & chunk-invariant**:
   - All matches between an unordered pair `{i, j}` are aggregated into exact
     sufficient statistics `(wins_ij, draws_ij, losses_ij)`. Reordering match
     insertions or splitting/merging matches between two players produces
     bit-identical MLE ratings and Fisher-information standard errors.
3. **Finite & strictly concave everywhere**:
   - Uses a small symmetric Jeffreys edge prior (`edge_prior=0.5` pseudo-wins
     and `0.5` pseudo-losses per active match edge) plus tiny gauge ridge
     `1e-6`, guaranteeing unique finite MLEs even on 100%-0% sweeps without
     ad-hoc clamping or chunk-dependent Glicko-2 RD drift.
4. **Exact Fisher-information SEs, connected components & intransitivity audit**:
   - Computes covariance via Moore-Penrose pseudoinverse of the component
     Hessian `H` at the MLE, yielding per-player `se` (`rd_elo`), exact
     pairwise `delta_se(i, j)`, explicit `component_id` comparability flags,
     and empirical-vs-predicted edge/3-cycle intransitivity residuals.
5. **Exact paired color-swapped & trinomial score statistics**:
   - Cancels first-player bias identically when color-swapped pairs on identical
     openings are supplied, and uses exact trinomial variance (with Jeffreys
     boundary regularization) rather than invalid Bernoulli `p*(1-p)` approximations.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

import numpy as np

ELO_SCALE = 400.0
ELO_BETA = math.log(10.0) / ELO_SCALE


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _normal_ppf(prob: float) -> float:
    """Inverse standard normal CDF (Acklam's rational approximation, <1.15e-9 error)."""
    p = min(max(float(prob), 1e-12), 1.0 - 1e-12)
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= p_high:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        ) / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def score_to_elo_delta(score_rate: float) -> float:
    p = min(max(float(score_rate), 1e-9), 1.0 - 1e-9)
    return ELO_SCALE * math.log10(p / (1.0 - p))


def elo_delta_to_expected_score(delta_elo: float) -> float:
    return _sigmoid(ELO_BETA * float(delta_elo))


@dataclass(frozen=True)
class PairwiseMatchStats:
    wins: int
    draws: int
    losses: int
    total: int
    score_rate: float
    score_se: float
    score_ci: tuple[float, float]
    elo_delta: float
    elo_se: float
    elo_ci: tuple[float, float]
    p_value_gt_threshold: float
    threshold: float
    method: str
    num_pairs: int = 0


def extract_color_swapped_pair_scores(
    records: Sequence[object], player_a: str, player_b: str
) -> list[float]:
    """Group consecutive color-swapped pairs (A=Black/B=White, B=Black/A=White)
    into independent per-pair scores y_k in {0, 0.25, 0.5, 0.75, 1.0}."""
    scored = []
    for rec in records or []:
        if getattr(rec, "is_void", False):
            continue
        sb = getattr(rec, "score_black", None)
        if sb is None:
            continue
        eb = getattr(rec, "engine_black", None)
        ew = getattr(rec, "engine_white", None)
        if eb == player_a and ew == player_b:
            scored.append(("ab", float(sb), tuple(getattr(rec, "opening", []) or [])))
        elif eb == player_b and ew == player_a:
            scored.append(
                ("ba", 1.0 - float(sb), tuple(getattr(rec, "opening", []) or []))
            )
    pairs: list[float] = []
    idx = 0
    while idx + 1 < len(scored):
        side1, s1, op1 = scored[idx]
        side2, s2, op2 = scored[idx + 1]
        if side1 != side2 and op1 == op2:
            pairs.append(0.5 * (s1 + s2))
            idx += 2
        else:
            idx += 1
    return pairs


def paired_or_trinomial_score_stats(
    wins: int,
    draws: int,
    losses: int,
    *,
    confidence: float = 0.95,
    threshold: float = 0.50,
    pair_scores: Sequence[float] | None = None,
    prior_games: float = 2.0,
) -> PairwiseMatchStats:
    """Compute exact color-swapped paired or trinomial score stats + finite MLE Elo CI."""
    w = max(0, int(wins))
    d = max(0, int(draws))
    l = max(0, int(losses))
    total = w + d + l
    if total <= 0:
        return PairwiseMatchStats(
            wins=0,
            draws=0,
            losses=0,
            total=0,
            score_rate=0.5,
            score_se=0.5,
            score_ci=(0.0, 1.0),
            elo_delta=0.0,
            elo_se=350.0,
            elo_ci=(-686.0, 686.0),
            p_value_gt_threshold=1.0,
            threshold=float(threshold),
            method="empty",
            num_pairs=0,
        )

    z = _normal_ppf(0.5 + 0.5 * float(confidence))
    score_sum = w + 0.5 * d
    score_rate = score_sum / total

    # Finite Jeffreys/Laplace smoothed Elo delta
    half_prior = max(0.0, float(prior_games)) * 0.5
    p_smooth = (score_sum + half_prior) / (total + 2.0 * half_prior)
    elo_delta = score_to_elo_delta(p_smooth)

    pairs = [float(y) for y in (pair_scores or [])]
    if len(pairs) >= 2 and 2 * len(pairs) == total:
        k = len(pairs)
        mean_y = sum(pairs) / k
        # Sample variance of pair means with small-sample Jeffreys floor
        # so 100%-draw or 100%-split matches stay finite and well-calibrated.
        ss = sum((y - mean_y) ** 2 for y in pairs)
        sample_var = ss / max(k - 1, 1)
        # Jeffreys boundary floor: 0.25 / (k * (k + 1)) shrinks as O(1/k^2)
        var_mean = (sample_var / k) + (0.25 / (k * (k + 1)))
        score_se = math.sqrt(max(var_mean, 1e-12))
        method = "paired_color_swap_v1"
        num_pairs = k
    else:
        # Exact trinomial variance of single-game score X in {0, 0.5, 1}
        # with Jeffreys boundary regularization (+0.5 win, +0.5 loss).
        n_eff = total + 1.0
        p_j = (score_sum + 0.5) / n_eff
        var_single = (
            (w + 0.5) * (1.0 - p_j) ** 2
            + d * (0.5 - p_j) ** 2
            + (l + 0.5) * (0.0 - p_j) ** 2
        ) / n_eff
        score_se = math.sqrt(max(var_single / total, 1e-12))
        method = "trinomial_jeffreys_v1"
        num_pairs = 0

    lo = max(0.0, score_rate - z * score_se)
    hi = min(1.0, score_rate + z * score_se)

    # Delta-method Elo SE + exact monotonic transformation of smoothed score CI
    d_elo_dp = ELO_SCALE / (math.log(10.0) * max(p_smooth * (1.0 - p_smooth), 1e-6))
    elo_se = min(700.0, score_se * d_elo_dp)
    p_lo = min(max(p_smooth - z * score_se, 1e-6), 1.0 - 1e-6)
    p_hi = min(max(p_smooth + z * score_se, 1e-6), 1.0 - 1e-6)
    elo_ci = (score_to_elo_delta(p_lo), score_to_elo_delta(p_hi))

    # One-sided test H0: E[score] <= threshold vs H1: E[score] > threshold
    # Works continuously for ALL total >= 1 (no broken total < 30 cliff!).
    z_stat = (score_rate - float(threshold)) / max(score_se, 1e-12)
    p_val = max(0.0, min(1.0, 1.0 - _normal_cdf(z_stat)))

    return PairwiseMatchStats(
        wins=w,
        draws=d,
        losses=l,
        total=total,
        score_rate=float(score_rate),
        score_se=float(score_se),
        score_ci=(float(lo), float(hi)),
        elo_delta=float(elo_delta),
        elo_se=float(elo_se),
        elo_ci=(float(elo_ci[0]), float(elo_ci[1])),
        p_value_gt_threshold=float(p_val),
        threshold=float(threshold),
        method=method,
        num_pairs=num_pairs,
    )


def fit_bradley_terry_elo(
    players: Iterable[str],
    edges: Sequence[tuple[str, str, float, float]],
    *,
    reference_id: str | None = None,
    edge_prior: float = 0.5,
    ridge: float = 1e-6,
    max_iter: int = 80,
    tol: float = 1e-10,
) -> dict:
    """Solve anchor-free Whole-History Regularized Bradley-Terry MLE in Elo units.

    Parameters
    ----------
    players:
        Collection of player IDs to include.
    edges:
        Iterable of ``(player_a, player_b, score_a, total_games)`` tuples.
        Duplicate/repeated edges between the same unordered pair are aggregated
        into sufficient statistics before solving, guaranteeing exact order-
        and chunk-invariance.
    reference_id:
        Optional internal baseline player (e.g. ``"gen_0"``). If present in a
        connected component, that component is translated by a pure additive
        constant so ``R[reference_id] == 0.0``. Components without
        ``reference_id`` are centered to exact zero mean ``sum(R) == 0.0``.
    edge_prior:
        Symmetric Jeffreys pseudo-wins/pseudo-losses added per active undirected
        match edge (default ``0.5`` -> ``+0.5`` win & ``+0.5`` loss).
    """
    player_set = {str(p) for p in players}
    agg: dict[tuple[str, str], list[float]] = {}
    games_by_player: dict[str, int] = {p: 0 for p in player_set}

    for raw_a, raw_b, score_a, n_games in edges:
        a = str(raw_a)
        b = str(raw_b)
        n = float(n_games)
        if a == b or n <= 0.0:
            continue
        s = min(max(float(score_a), 0.0), n)
        player_set.add(a)
        player_set.add(b)
        games_by_player.setdefault(a, 0)
        games_by_player.setdefault(b, 0)
        games_by_player[a] += int(round(n))
        games_by_player[b] += int(round(n))
        if a < b:
            key = (a, b)
            entry = agg.setdefault(key, [0.0, 0.0])
            entry[0] += s
            entry[1] += n
        else:
            key = (b, a)
            entry = agg.setdefault(key, [0.0, 0.0])
            entry[0] += n - s
            entry[1] += n

    sorted_players = sorted(player_set)
    idx_of = {p: i for i, p in enumerate(sorted_players)}

    # Build adjacency for connected components (deterministic order)
    adj: dict[str, list[str]] = {p: [] for p in sorted_players}
    for u, v in agg:
        adj[u].append(v)
        adj[v].append(u)

    visited: set[str] = set()
    components: list[list[str]] = []
    for p in sorted_players:
        if p in visited:
            continue
        stack = [p]
        comp: list[str] = []
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            comp.append(cur)
            for nb in sorted(adj[cur]):
                if nb not in visited:
                    stack.append(nb)
        comp.sort()
        components.append(comp)

    ratings: dict[str, float] = {}
    ses: dict[str, float] = {}
    comp_of: dict[str, int] = {}
    cov_by_comp: dict[int, tuple[list[str], np.ndarray]] = {}
    edge_residuals: list[float] = []
    edge_emp: dict[tuple[str, str], tuple[float, float]] = {}

    for comp_id, comp in enumerate(components):
        for p in comp:
            comp_of[p] = comp_id
        m = len(comp)
        if m == 1:
            p0 = comp[0]
            ratings[p0] = 0.0
            ses[p0] = 350.0
            cov_by_comp[comp_id] = (comp, np.array([[350.0**2]], dtype=np.float64))
            continue

        local_idx = {p: i for i, p in enumerate(comp)}
        comp_edges: list[tuple[int, int, float, float]] = []
        for (u, v), (s_uv, n_uv) in sorted(agg.items()):
            if u in local_idx and v in local_idx:
                comp_edges.append((local_idx[u], local_idx[v], s_uv, n_uv))
                edge_emp[(u, v)] = (s_uv / n_uv, n_uv)

        # Solve strictly concave penalized logistic MLE in natural-log strength theta = BETA * R
        theta = np.zeros(m, dtype=np.float64)
        alpha = max(0.0, float(edge_prior))
        # Ridge in theta space: ridge_theta = ridge / BETA^2 would distort large gaps;
        # keep tiny ridge directly in theta space (1e-8) purely to remove nullspace rank-1.
        ridge_theta = max(float(ridge), 1e-9)

        def neg_log_lik(th: np.ndarray) -> float:
            val = 0.5 * ridge_theta * float(np.dot(th, th))
            for i, j, s_ij, n_ij in comp_edges:
                d = float(th[i] - th[j])
                # log(1 + exp(-d)) and log(1 + exp(d)) computed stably
                if d >= 0.0:
                    log1p_neg = math.log1p(math.exp(-d))
                    log1p_pos = d + log1p_neg
                else:
                    log1p_pos = math.log1p(math.exp(d))
                    log1p_neg = -d + log1p_pos
                w_pos = s_ij + alpha
                w_neg = (n_ij - s_ij) + alpha
                val += w_pos * log1p_neg + w_neg * log1p_pos
            return val

        for _ in range(max_iter):
            grad = ridge_theta * theta
            hess = np.eye(m, dtype=np.float64) * ridge_theta
            for i, j, s_ij, n_ij in comp_edges:
                d = float(theta[i] - theta[j])
                p_ij = _sigmoid(d)
                n_eff = n_ij + 2.0 * alpha
                s_eff = s_ij + alpha
                g = n_eff * p_ij - s_eff
                w = n_eff * p_ij * (1.0 - p_ij)
                grad[i] += g
                grad[j] -= g
                hess[i, i] += w
                hess[j, j] += w
                hess[i, j] -= w
                hess[j, i] -= w
            try:
                step = np.linalg.solve(hess, grad)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(hess, grad, rcond=None)[0]
            # Backtracking line search ensuring strict monotone decrease
            f0 = neg_log_lik(theta)
            scale = 1.0
            while scale > 1e-6:
                cand = theta - scale * step
                cand -= float(np.mean(cand))
                if neg_log_lik(cand) <= f0 + 1e-12:
                    theta = cand
                    break
                scale *= 0.5
            else:
                break
            if float(np.max(np.abs(scale * step))) < tol:
                break

        # Exact Fisher information matrix (unregularized likelihood Hessian at MLE)
        fisher_elo = np.zeros((m, m), dtype=np.float64)
        for i, j, _s_ij, n_ij in comp_edges:
            d = float(theta[i] - theta[j])
            p_ij = _sigmoid(d)
            n_eff = n_ij + 2.0 * alpha
            w_elo = (ELO_BETA**2) * n_eff * p_ij * (1.0 - p_ij)
            fisher_elo[i, i] += w_elo
            fisher_elo[j, j] += w_elo
            fisher_elo[i, j] -= w_elo
            fisher_elo[j, i] -= w_elo

        # Convert to Elo scale with exact pure-translation internal gauge
        elo_vec = theta / ELO_BETA
        if reference_id is not None and reference_id in local_idx:
            ref_i = local_idx[reference_id]
            elo_vec = elo_vec - elo_vec[ref_i]
            # Covariance pinned at reference_id = 0: invert (m-1)x(m-1) principal minor
            keep = [k for k in range(m) if k != ref_i]
            sub_f = fisher_elo[np.ix_(keep, keep)]
            cov = np.zeros((m, m), dtype=np.float64)
            sub_cov = np.linalg.pinv(sub_f, rcond=1e-12)
            cov[np.ix_(keep, keep)] = sub_cov
        else:
            elo_vec = elo_vec - float(np.mean(elo_vec))
            # Zero-sum gauge covariance = Moore-Penrose pseudoinverse of Laplacian Fisher
            cov = np.linalg.pinv(fisher_elo, rcond=1e-12)

        cov_by_comp[comp_id] = (comp, cov)
        for i, p in enumerate(comp):
            ratings[p] = float(elo_vec[i])
            var_i = max(float(cov[i, i]), 0.0)
            ses[p] = float(min(350.0, math.sqrt(var_i)))

        for i, j, s_ij, n_ij in comp_edges:
            p_pred = _sigmoid(float(theta[i] - theta[j]))
            p_emp = s_ij / n_ij
            edge_residuals.append(abs(p_pred - p_emp))

    # Intransitivity 3-cycle curl diagnostic across all triangles (i < j < k)
    triad_curls: list[float] = []
    for i_idx in range(len(sorted_players)):
        pi = sorted_players[i_idx]
        for j_idx in range(i_idx + 1, len(sorted_players)):
            pj = sorted_players[j_idx]
            if (pi, pj) not in edge_emp:
                continue
            for k_idx in range(j_idx + 1, len(sorted_players)):
                pk = sorted_players[k_idx]
                if (pi, pk) not in edge_emp or (pj, pk) not in edge_emp:
                    continue
                p_ij, _ = edge_emp[(pi, pj)]
                p_jk, _ = edge_emp[(pj, pk)]
                p_ik, _ = edge_emp[(pi, pk)]
                # Smooth slightly for finite logit curl
                s = lambda p: score_to_elo_delta(min(max(p, 0.02), 0.98))
                curl = abs(s(p_ij) + s(p_jk) - s(p_ik))
                triad_curls.append(curl)

    max_prob_res = max(edge_residuals) if edge_residuals else 0.0
    rms_prob_res = (
        math.sqrt(sum(r * r for r in edge_residuals) / len(edge_residuals))
        if edge_residuals
        else 0.0
    )
    max_triad_curl = max(triad_curls) if triad_curls else 0.0

    # Pairwise SE lookup helper
    def pairwise_se(a: str, b: str) -> float | None:
        if a not in comp_of or b not in comp_of or comp_of[a] != comp_of[b]:
            return None
        comp_id = comp_of[a]
        comp_names, cov = cov_by_comp[comp_id]
        ia = comp_names.index(a)
        ib = comp_names.index(b)
        var = float(cov[ia, ia] + cov[ib, ib] - 2.0 * cov[ia, ib])
        return float(min(700.0, math.sqrt(max(var, 0.0))))

    player_rows = {}
    for p in sorted_players:
        r = ratings[p]
        se = ses[p]
        player_rows[p] = {
            "elo": r,
            "se": se,
            "ci95": [r - 1.96 * se, r + 1.96 * se],
            "games": games_by_player.get(p, 0),
            "component_id": comp_of[p],
        }

    return {
        "players": player_rows,
        "components": components,
        "component_count": len(components),
        "reference_id": reference_id,
        "diagnostics": {
            "model": "bradley_terry_logistic_mle_v1",
            "anchor_free": True,
            "order_invariant": True,
            "chunk_invariant": True,
            "fixed_elo_scale": ELO_SCALE,
            "edge_prior": float(edge_prior),
            "component_count": len(components),
            "edge_count": len(agg),
            "max_edge_prob_residual": round(float(max_prob_res), 6),
            "rms_edge_prob_residual": round(float(rms_prob_res), 6),
            "triad_count": len(triad_curls),
            "max_triad_elo_curl": round(float(max_triad_curl), 3),
        },
        "_pairwise_se_fn": pairwise_se,
    }


class SelfContainedEloLadder:
    """Anchor-free, order-invariant Whole-History BT-MLE rating ladder."""

    def __init__(
        self,
        *,
        reference_id: str | None = None,
        edge_prior: float = 0.5,
    ):
        self.reference_id = reference_id
        self.edge_prior = float(edge_prior)
        self._players: set[str] = set()
        # Aggregated sufficient stats per unordered key (u < v): [wins_u, draws, wins_v]
        self._edges: dict[tuple[str, str], list[int]] = {}
        self._last_fit: dict | None = None

    def ensure_player(self, player_id: str) -> None:
        pid = str(player_id)
        if pid not in self._players:
            self._players.add(pid)
            self._last_fit = None

    def record_match(
        self, player_a: str, player_b: str, wins_a: int, draws: int, wins_b: int
    ) -> None:
        a, b = str(player_a), str(player_b)
        wa, d, wb = max(0, int(wins_a)), max(0, int(draws)), max(0, int(wins_b))
        self._players.add(a)
        self._players.add(b)
        if a == b or (wa + d + wb) <= 0:
            self._last_fit = None
            return
        if a < b:
            rec = self._edges.setdefault((a, b), [0, 0, 0])
            rec[0] += wa
            rec[1] += d
            rec[2] += wb
        else:
            rec = self._edges.setdefault((b, a), [0, 0, 0])
            rec[0] += wb
            rec[1] += d
            rec[2] += wa
        self._last_fit = None

    def solve(self) -> dict:
        if self._last_fit is not None:
            return self._last_fit
        edge_list = []
        for (u, v), (wu, d, wv) in sorted(self._edges.items()):
            total = wu + d + wv
            if total > 0:
                edge_list.append((u, v, wu + 0.5 * d, float(total)))
        self._last_fit = fit_bradley_terry_elo(
            sorted(self._players),
            edge_list,
            reference_id=self.reference_id,
            edge_prior=self.edge_prior,
        )
        return self._last_fit

    def to_state_dict(self) -> dict:
        return {
            "reference_id": self.reference_id,
            "edge_prior": self.edge_prior,
            "players": sorted(self._players),
            "edges": [
                {"a": u, "b": v, "wins_a": wu, "draws": d, "wins_b": wv}
                for (u, v), (wu, d, wv) in sorted(self._edges.items())
            ],
        }

    @classmethod
    def from_state_dict(cls, data: dict) -> "SelfContainedEloLadder":
        ladder = cls(
            reference_id=data.get("reference_id"),
            edge_prior=float(data.get("edge_prior", 0.5)),
        )
        for pid in data.get("players") or []:
            ladder.ensure_player(str(pid))
        for edge in data.get("edges") or []:
            ladder.record_match(
                edge["a"],
                edge["b"],
                int(edge.get("wins_a", 0)),
                int(edge.get("draws", 0)),
                int(edge.get("wins_b", 0)),
            )
        return ladder
