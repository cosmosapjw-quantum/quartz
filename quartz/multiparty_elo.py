"""Zero-hyperparameter, game-agnostic multi-party Elo & sequential promotion.

Design guarantees (P1):
1. Zero tunable hyperparameters:
   - Fixed fundamental logistic Elo scale ``beta = ln(10) / 400``.
   - Zero K-factor, zero pseudo-game ``edge_prior``, zero ridge penalty,
     zero arbitrary anchor weights, and zero ad-hoc score offsets.
2. Exact Ford (1957) separation & graph disconnection handling:
   - Undirected connected components isolate incomparable rating islands.
   - Tarjan strongly connected components (SCCs) on the directed dominance
     graph guarantee strictly concave unpenalized logistic MLEs inside every
     non-trivial SCC, while complete-separation cuts report infinite/boundary
     point gaps paired with exact finite bounded-mixture e-process bounds.
3. Exact Gauss-Markov anchor calibration & covariance propagation:
   - Propagates both internal Fisher covariance ``Sigma_int`` and external
     anchor calibration covariance ``Sigma_anc`` via the unique minimum-variance
     unbiased translation ``b_hat = w*^T (mu_A - R_A)``, plus anchor
     consistency chi-square diagnostics for ``|A| >= 2``.
4. Exact draw, color-swap pairing, intransitivity & sequential error control:
   - Paired two-seat openings produce quarter-unit scores ``{0, 1/4, 1/2, 3/4, 1}``
     canceling first-mover bias without tunable draw parameters.
   - Reports paired sandwich variance alongside Fisher variance, 3-cycle curls,
     Hodge cycle-space energy fraction, and likelihood-ratio deviance ``G^2``.
   - Sequential promotion uses the parameter-free dyadic bounded-mixture
     e-process with ``alpha_k = RISK / (M * k * (k + 1))`` and an anti-cycling
     fixed-panel non-regression guard.
5. Strict scale separation:
   - ``internal_panel_elo``, ``external_calibrated_elo``, and ``human_elo``
     (always ``None`` here — requires witnessed offline games via
     ``quartz.chess_rapid``) are never conflated.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np

ELO_SCALE = 400.0
ELO_BETA = math.log(10.0) / ELO_SCALE
RISK = 1.0 / 20.0
SCHEMA = "quartz-multiparty-elo-v1"
PROMOTION_SCHEMA = "quartz-multiparty-promotion-v1"
ROLES = ("random", "initial", "incumbent", "intermediate", "external_anchor")
ROW_FIELDS = {"game", "protocol", "opening", "first", "second", "score_first"}


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _id(value: Any) -> str:
    _require(type(value) is str and bool(value) and value == value.strip(), "expected nonempty canonical identifier")
    return value


def _sha(value: Any) -> str:
    s = _id(value)
    _require(bool(re.fullmatch(r"[0-9a-f]{64}", s)), "expected lowercase SHA-256")
    return s


def _digest(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def _strict_object(items: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(items)
    _require(len(obj) == len(items), "duplicate JSON key")
    return obj


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 700.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -700.0))
    return z / (1.0 + z)


def _logit(p: float) -> float:
    return math.log(p) - math.log(1.0 - p)


def _elo_from_score(p: float) -> float | None:
    if p <= 0.0 or p >= 1.0:
        return None
    return ELO_SCALE * (math.log10(p) - math.log10(1.0 - p))


def _log_e_lattice(hist: Sequence[int], den: int, q: float) -> float:
    """Parameter-free dyadic bounded-mixture log e-value on {0..den}/den."""
    _require(0.0 < q <= 1.0, "probability outside (0, 1]")
    terms = [(i, n) for i, n in enumerate(hist) if n]
    logs: list[float] = []
    if hist[0] == 0:
        logs.append(math.fsum(n * math.log(i / (den * q)) for i, n in terms) - math.log(2.0))
    ratios = [(i / (den * q) - 1.0, n) for i, n in terms]
    for j in range(1, 53):
        lam = 2.0 ** (-j)
        logs.append(math.fsum(n * math.log1p(lam * r) for r, n in ratios) - (j + 1) * math.log(2.0))
    peak = max(logs)
    return peak + math.log(math.fsum(math.exp(v - peak) for v in logs))


def _lower_bound_lattice(hist: Sequence[int], barrier: float) -> float:
    """Exact anytime-valid lower confidence bound for mean score on {0..den}/den."""
    total = sum(hist)
    _require(total > 0, "empty histogram")
    if hist[0] == total:
        return 0.0
    den = len(hist) - 1
    lo, hi = 0.0, 1.0
    for _ in range(53):
        mid = (lo + hi) * 0.5
        if _log_e_lattice(hist, den, mid) > barrier:
            lo = mid
        else:
            hi = mid
    return lo


def _interval_lattice(hist: Sequence[int], risk: float) -> tuple[float, float]:
    _require(0.0 < risk < 1.0, "invalid risk")
    barrier = math.log(2.0 / risk)
    lo = _lower_bound_lattice(hist, barrier)
    hi = 1.0 - _lower_bound_lattice(list(reversed(hist)), barrier)
    return lo, hi


def _tarjan_sccs(nodes: list[str], adj: dict[str, set[str]]) -> list[list[str]]:
    """Deterministic Tarjan strongly connected components."""
    index = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    sccs: list[list[str]] = []

    def strongconnect(v: str) -> None:
        nonlocal index
        indices[v] = index
        lowlink[v] = index
        index += 1
        stack.append(v)
        on_stack.add(v)
        for w in sorted(adj[v]):
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            scc: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                scc.append(w)
                if w == v:
                    break
            sccs.append(sorted(scc))

    for node in sorted(nodes):
        if node not in indices:
            strongconnect(node)
    sccs.sort(key=lambda g: g[0])
    return sccs


def _parse_paired_rows(rows: Sequence[dict[str, Any]], *, game: str, protocol: str) -> tuple[dict[tuple[str, str], dict[str, Any]], set[str], int]:
    """Validate strictly paired color-swapped rows and aggregate exact sufficient stats."""
    _id(game)
    _id(protocol)
    _require(isinstance(rows, Sequence) and not isinstance(rows, (str, bytes)), "rows must be a sequence")
    pair_slots: dict[tuple[str, str, str], dict[str, float]] = {}
    players: set[str] = set()
    for row in rows:
        _require(type(row) is dict and row.keys() == ROW_FIELDS, "expected exact completed-game fields")
        _require(row["game"] == game and row["protocol"] == protocol, "mixed game or protocol")
        opening = _id(row["opening"])
        first, second = _id(row["first"]), _id(row["second"])
        _require(first != second, "self-play game cannot enter pairwise Elo")
        score = row["score_first"]
        _require(type(score) in (int, float) and score in (0, 0.5, 1), "invalid WDL score_first")
        u, v = (first, second) if first < second else (second, first)
        slot = pair_slots.setdefault((opening, u, v), {})
        _require(first not in slot, "duplicate opening, pair, and seat")
        slot[first] = float(score)

    _require(bool(pair_slots), "no completed games")
    # Every registered opening pair MUST have both seats; never bridge half-pairs.
    edges: dict[tuple[str, str], dict[str, Any]] = {}
    for (opening, u, v), slot in sorted(pair_slots.items()):
        _require(len(slot) == 2 and u in slot and v in slot, f"missing color-swapped seat for opening {opening} ({u}, {v})")
        players.add(u)
        players.add(v)
        # Points for u in this two-game pair: y in {0, 0.5, 1.0, 1.5, 2.0}.
        y_u = slot[u] + (1.0 - slot[v])
        q_u = int(round(2.0 * y_u))
        _require(0 <= q_u <= 4 and abs(2.0 * y_u - q_u) < 1e-12, "invalid quarter-unit score")
        e = edges.setdefault((u, v), {"score_u": 0.0, "games": 0, "pairs": 0, "hist": [0] * 5, "pair_y": []})
        e["score_u"] += y_u
        e["games"] += 2
        e["pairs"] += 1
        e["hist"][q_u] += 1
        e["pair_y"].append(y_u)
    return edges, players, len(pair_slots)


def _solve_exact_scc_bt(
    scc: list[str],
    scc_edges: list[tuple[int, int, float, int]],
    *,
    max_iter: int = 200,
    tol: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, bool, float]:
    """Exact unpenalized logistic MLE (Ford 1957: strictly concave inside every SCC).

    Zero edge prior, zero ridge penalty. Solves on the (m-1)-dimensional gauge
    ``theta[0] == 0`` with backtracking line search, then shifts to zero mean.
    """
    m = len(scc)
    if m == 1:
        return np.zeros(1, dtype=np.float64), np.zeros((1, 1), dtype=np.float64), True, 0.0

    theta = np.zeros(m, dtype=np.float64)

    def nll(th: np.ndarray) -> float:
        val = 0.0
        for i, j, s_ij, n_ij in scc_edges:
            d = float(th[i] - th[j])
            if d >= 0.0:
                lp_neg = math.log1p(math.exp(-min(d, 700.0)))
                lp_pos = d + lp_neg
            else:
                lp_pos = math.log1p(math.exp(max(d, -700.0)))
                lp_neg = -d + lp_pos
            val += s_ij * lp_neg + (n_ij - s_ij) * lp_pos
        return val

    converged = False
    grad_norm = float("inf")
    for _ in range(max_iter):
        grad = np.zeros(m, dtype=np.float64)
        hess = np.zeros((m, m), dtype=np.float64)
        for i, j, s_ij, n_ij in scc_edges:
            p_ij = _sigmoid(float(theta[i] - theta[j]))
            g = n_ij * p_ij - s_ij
            w = n_ij * p_ij * (1.0 - p_ij)
            grad[i] += g
            grad[j] -= g
            hess[i, i] += w
            hess[j, j] += w
            hess[i, j] -= w
            hess[j, i] -= w
        grad_norm = float(np.max(np.abs(grad)))
        if grad_norm < tol:
            converged = True
            break
        # Gauge theta[0] fixed; reduced (m-1)x(m-1) Hessian is SPD inside an SCC.
        sub_h = hess[1:, 1:]
        sub_g = grad[1:]
        try:
            sub_step = np.linalg.solve(sub_h, sub_g)
        except np.linalg.LinAlgError:
            sub_step = np.linalg.lstsq(sub_h, sub_g, rcond=None)[0]
        step = np.zeros(m, dtype=np.float64)
        step[1:] = sub_step
        slope = float(np.dot(grad, step))
        f0 = nll(theta)
        alpha = 1.0
        accepted = False
        while alpha > 1e-12:
            cand = theta - alpha * step
            cand -= float(np.mean(cand))
            if nll(cand) <= f0 - 1e-4 * alpha * max(slope, 0.0) + 1e-14:
                theta = cand
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break
        if float(np.max(np.abs(alpha * step))) < tol:
            grad_norm = float(np.max(np.abs(grad)))
            converged = True
            break

    # Final exact gradient check
    final_grad = np.zeros(m, dtype=np.float64)
    fisher_elo = np.zeros((m, m), dtype=np.float64)
    for i, j, s_ij, n_ij in scc_edges:
        p_ij = _sigmoid(float(theta[i] - theta[j]))
        g = n_ij * p_ij - s_ij
        final_grad[i] += g
        final_grad[j] -= g
        w_elo = (ELO_BETA ** 2) * n_ij * p_ij * (1.0 - p_ij)
        fisher_elo[i, i] += w_elo
        fisher_elo[j, j] += w_elo
        fisher_elo[i, j] -= w_elo
        fisher_elo[j, i] -= w_elo
    grad_norm = float(np.max(np.abs(final_grad)))
    if grad_norm < 1e-8:
        converged = True

    elo_zero_mean = (theta - float(np.mean(theta))) / ELO_BETA
    sigma_int = np.linalg.pinv(fisher_elo, rcond=1e-14)
    # Enforce exact symmetry and PSD floor on numerical rounding
    sigma_int = 0.5 * (sigma_int + sigma_int.T)
    return elo_zero_mean, sigma_int, converged, grad_norm


def _gauss_markov_anchor_shift(
    elo_internal: np.ndarray,
    sigma_int: np.ndarray,
    anchor_indices: list[int],
    anchor_means: np.ndarray,
    anchor_cov: np.ndarray,
) -> dict[str, Any]:
    """Unique minimum-variance unbiased translation (zero user-tunable weights).

    Handles both full-rank ``V_A = Sigma_int[A,A] + Sigma_anc`` and the exact
    singular nullspace case (e.g., all SCC nodes are exact zero-variance anchors).
    """
    m = len(elo_internal)
    q = len(anchor_indices)
    idx = np.asarray(anchor_indices, dtype=int)
    r_a = elo_internal[idx]
    v_a = sigma_int[np.ix_(idx, idx)] + anchor_cov
    v_a = 0.5 * (v_a + v_a.T)
    ones = np.ones(q, dtype=np.float64)

    if q == 1:
        w = np.array([1.0], dtype=np.float64)
    else:
        eigvals, eigvecs = np.linalg.eigh(v_a)
        max_ev = float(np.max(np.abs(eigvals))) if eigvals.size else 0.0
        null_tol = max(1e-12, 1e-12 * max_ev)
        null_mask = eigvals <= null_tol
        if np.any(null_mask):
            u_null = eigvecs[:, null_mask]
            proj_1 = u_null @ (u_null.T @ ones)
            norm2 = float(np.dot(proj_1, proj_1))
            if norm2 > 1e-12:
                w = proj_1 / float(np.dot(ones, proj_1))
            else:
                v_pinv = np.linalg.pinv(v_a, rcond=1e-12)
                u = v_pinv @ ones
                denom = float(np.dot(ones, u))
                w = u / denom if denom > 1e-15 else ones / float(q)
        else:
            u = np.linalg.solve(v_a, ones)
            w = u / float(np.dot(ones, u))

    b_hat = float(np.dot(w, anchor_means - r_a))
    calibrated = elo_internal + b_hat

    # Exact linear covariance propagation:
    # R_cal = (I - 1 * w^T E_A) R_int + 1 * w^T mu_A
    e_a = np.zeros((q, m), dtype=np.float64)
    for row_i, col_j in enumerate(anchor_indices):
        e_a[row_i, col_j] = 1.0
    t_mat = np.eye(m, dtype=np.float64) - np.outer(np.ones(m, dtype=np.float64), w @ e_a)
    cov_int_part = t_mat @ sigma_int @ t_mat.T
    cov_anc_scalar = float(w @ anchor_cov @ w)
    cov_cal = cov_int_part + cov_anc_scalar * np.ones((m, m), dtype=np.float64)
    cov_cal = 0.5 * (cov_cal + cov_cal.T)

    chi2 = None
    df = 0
    if q >= 2:
        resid = (anchor_means - r_a) - b_hat * ones
        v_pinv = np.linalg.pinv(v_a, rcond=1e-12)
        chi2 = float(max(0.0, resid @ v_pinv @ resid))
        df = q - 1

    return dict(
        shift=b_hat,
        weights=w.tolist(),
        ratings=calibrated,
        cov=cov_cal,
        anchor_chi2=chi2,
        anchor_df=df,
        anchor_residuals={
            anchor_indices[k]: float(calibrated[anchor_indices[k]] - anchor_means[k])
            for k in range(q)
        },
    )


def _intransitivity_diagnostics(
    scc: list[str],
    scc_edges: list[tuple[int, int, float, int]],
    theta_hat: np.ndarray,
) -> dict[str, Any]:
    """Compute exact 3-cycle curls, Hodge cycle energy fraction, and deviance G^2."""
    m = len(scc)
    edge_map: dict[tuple[int, int], tuple[float, int]] = {}
    for i, j, s_ij, n_ij in scc_edges:
        a, b, s_ab = (i, j, s_ij) if i < j else (j, i, n_ij - s_ij)
        edge_map[(a, b)] = (s_ab, n_ij)

    # Likelihood-ratio deviance G^2 against exact MLE
    g2 = 0.0
    for (a, b), (s_ab, n_ab) in sorted(edge_map.items()):
        p_hat = _sigmoid(float(theta_hat[a] - theta_hat[b]) * ELO_BETA)
        s_ba = n_ab - s_ab
        if s_ab > 0.0:
            g2 += 2.0 * s_ab * math.log(s_ab / (n_ab * p_hat))
        if s_ba > 0.0:
            g2 += 2.0 * s_ba * math.log(s_ba / (n_ab * (1.0 - p_hat)))
    df_g2 = max(0, len(edge_map) - max(0, m - 1))

    # 3-cycle curls strictly across unseparated (0 < p < 1) triangles
    interior = {k: v for k, v in edge_map.items() if 0.0 < v[0] < v[1]}
    adj_fwd: dict[int, set[int]] = {i: set() for i in range(m)}
    for a, b in interior:
        adj_fwd[a].add(b)
    curls: list[float] = []
    for (a, b), (s_ab, n_ab) in sorted(interior.items()):
        for c in sorted(adj_fwd[a] & adj_fwd[b]):
            if (b, c) in interior and (a, c) in interior:
                s_bc, n_bc = interior[(b, c)]
                s_ac, n_ac = interior[(a, c)]
                curl_elo = abs(
                    _logit(s_ab / n_ab) + _logit(s_bc / n_bc) - _logit(s_ac / n_ac)
                ) / ELO_BETA
                curls.append(curl_elo)

    # Weighted Hodge cycle-space energy fraction on interior log-odds
    hodge_cycle_frac = 0.0
    if len(interior) >= 2:
        elist = sorted(interior.items())
        n_e = len(elist)
        b_mat = np.zeros((n_e, m), dtype=np.float64)
        y_vec = np.zeros(n_e, dtype=np.float64)
        sqrt_w = np.zeros(n_e, dtype=np.float64)
        for row_i, ((a, b), (s_ab, n_ab)) in enumerate(elist):
            b_mat[row_i, a] = 1.0
            b_mat[row_i, b] = -1.0
            y_vec[row_i] = _logit(s_ab / n_ab)
            sqrt_w[row_i] = math.sqrt(float(n_ab))
        yw = sqrt_w * y_vec
        tot_e = float(np.dot(yw, yw))
        if tot_e > 1e-18:
            bw = b_mat * sqrt_w[:, None]
            phi, *_ = np.linalg.lstsq(bw, yw, rcond=None)
            resid = yw - bw @ phi
            hodge_cycle_frac = float(np.dot(resid, resid) / tot_e)

    return dict(
        deviance_g2=float(max(0.0, g2)),
        deviance_df=df_g2,
        interior_triad_count=len(curls),
        max_triad_elo_curl=float(max(curls)) if curls else 0.0,
        mean_triad_elo_curl=float(sum(curls) / len(curls)) if curls else 0.0,
        hodge_cycle_energy_fraction=float(min(max(hodge_cycle_frac, 0.0), 1.0)),
    )


def fit_multiparty_elo(
    rows: Sequence[dict[str, Any]],
    *,
    game: str,
    protocol: str,
    roles: dict[str, str] | None = None,
    anchors: dict[str, float] | None = None,
    anchor_cov: dict[str, Any] | list[list[float]] | None = None,
    anchor_order: list[str] | None = None,
    anchor_scale: str = "internal_panel",
    risk: float = RISK,
) -> dict[str, Any]:
    """Fit exact zero-hyperparameter multi-party Elo on paired WDL match rows.

    Parameters
    ----------
    rows:
        Completed color-swapped two-seat game records.
    roles:
        Optional mapping ``player_id -> role`` where role is in ``ROLES``.
    anchors:
        Optional mapping ``anchor_id -> fixed_elo``. Defaults to exact internal
        origin ``initial=0.0`` when present in ``roles`` and no anchors given.
    anchor_cov:
        Optional anchor calibration covariance:
        - ``None``: exact zero-variance anchor(s) (e.g. internal origin).
        - ``dict[anchor_id, variance]``: diagonal anchor variances.
        - ``list[list[float]]`` aligned with ``anchor_order``: full PSD matrix.
    anchor_scale:
        ``"internal_panel"`` or ``"external_calibrated"`` (never ``"human"``).
    """
    _require(anchor_scale in ("internal_panel", "external_calibrated"), "invalid anchor_scale")
    _require(0.0 < risk < 1.0, "invalid risk")
    edges, players_set, total_pairs = _parse_paired_rows(rows, game=game, protocol=protocol)
    sorted_players = sorted(players_set)

    role_map: dict[str, str] = {}
    if roles is not None:
        for pid, role in roles.items():
            _id(pid)
            _require(role in ROLES, f"unknown role: {role}")
            role_map[pid] = role

    anchor_map: dict[str, float] = {}
    if anchors is not None:
        for aid, val in anchors.items():
            _id(aid)
            _require(type(val) in (int, float) and not isinstance(val, bool) and math.isfinite(val), "invalid anchor elo")
            anchor_map[aid] = float(val)
    else:
        inits = [p for p, r in role_map.items() if r == "initial" and p in players_set]
        if len(inits) == 1:
            anchor_map[inits[0]] = 0.0

    # Build full anchor covariance matrix indexed by sorted anchor keys
    anc_keys = sorted(anchor_map.keys())
    anc_cov_full = np.zeros((len(anc_keys), len(anc_keys)), dtype=np.float64)
    if anchor_cov is not None:
        if isinstance(anchor_cov, dict):
            for k, var_k in anchor_cov.items():
                _require(k in anchor_map, f"anchor_cov references unknown anchor {k}")
                _require(type(var_k) in (int, float) and math.isfinite(var_k) and float(var_k) >= 0.0, "invalid anchor variance")
                idx_k = anc_keys.index(k)
                anc_cov_full[idx_k, idx_k] = float(var_k)
        else:
            _require(anchor_order is not None and set(anchor_order) == set(anc_keys) and len(anchor_order) == len(anc_keys), "anchor_order must match anchors")
            _require(not any(isinstance(x, bool) for row in anchor_cov for x in row), "anchor covariance cannot contain booleans")
            mat = np.asarray(anchor_cov, dtype=np.float64)
            _require(mat.shape == (len(anc_keys), len(anc_keys)) and np.all(np.isfinite(mat)), "invalid anchor covariance matrix shape")
            _require(np.allclose(mat, mat.T, atol=1e-10), "anchor covariance must be symmetric")
            eigmin = float(np.min(np.linalg.eigvalsh(mat)))
            _require(eigmin >= -1e-10, "anchor covariance must be PSD")
            perm = [anchor_order.index(k) for k in anc_keys]
            anc_cov_full = mat[np.ix_(perm, perm)]

    # 1. Undirected connected components (disconnection isolation)
    undir_adj: dict[str, set[str]] = {p: set() for p in sorted_players}
    dir_adj: dict[str, set[str]] = {p: set() for p in sorted_players}
    games_by_player: Counter[str] = Counter()
    pairs_by_player: Counter[str] = Counter()
    for (u, v), e in edges.items():
        undir_adj[u].add(v)
        undir_adj[v].add(u)
        games_by_player[u] += e["games"]
        games_by_player[v] += e["games"]
        pairs_by_player[u] += e["pairs"]
        pairs_by_player[v] += e["pairs"]
        if e["score_u"] > 0.0:
            dir_adj[u].add(v)
        if e["score_u"] < e["games"]:
            dir_adj[v].add(u)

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
            stack.extend(sorted(undir_adj[cur] - visited))
        components.append(sorted(comp))

    # 2. Tarjan SCC decomposition on directed dominance graph inside each component
    player_comp: dict[str, int] = {}
    player_scc: dict[str, int] = {}
    scc_summaries: list[dict[str, Any]] = []
    player_out: dict[str, dict[str, Any]] = {}
    scc_cov_cal: dict[int, tuple[list[str], np.ndarray]] = {}
    separated_edges: list[dict[str, Any]] = []

    scc_counter = 0
    for comp_id, comp in enumerate(components):
        for p in comp:
            player_comp[p] = comp_id
        comp_set = set(comp)
        comp_dir_adj = {p: dir_adj[p] & comp_set for p in comp}
        sccs = _tarjan_sccs(comp, comp_dir_adj)
        for scc in sccs:
            sid = scc_counter
            scc_counter += 1
            for p in scc:
                player_scc[p] = sid
            local = {p: i for i, p in enumerate(scc)}
            scc_edges: list[tuple[int, int, float, int]] = []
            # Paired sandwich variance Laplacian in Elo space
            b_sand = np.zeros((len(scc), len(scc)), dtype=np.float64)
            for (u, v), e in sorted(edges.items()):
                if u in local and v in local:
                    iu, iv = local[u], local[v]
                    scc_edges.append((iu, iv, e["score_u"], e["games"]))
                    k_uv = e["pairs"]
                    if k_uv >= 2:
                        ys = e["pair_y"]
                        ym = sum(ys) / k_uv
                        var_sum = (k_uv / (k_uv - 1)) * sum((y - ym) ** 2 for y in ys)
                    elif k_uv == 1:
                        var_sum = 0.0
                    else:
                        var_sum = 0.0
                    w_s = (ELO_BETA ** 2) * var_sum
                    b_sand[iu, iu] += w_s
                    b_sand[iv, iv] += w_s
                    b_sand[iu, iv] -= w_s
                    b_sand[iv, iu] -= w_s

            elo_int, sigma_int, converged, grad_norm = _solve_exact_scc_bt(scc, scc_edges)
            sigma_sand = 0.5 * ((sigma_int @ b_sand @ sigma_int) + (sigma_int @ b_sand @ sigma_int).T)
            intrans = _intransitivity_diagnostics(scc, scc_edges, elo_int)

            # Anchor calibration (zero tunable weights) inside this SCC
            scc_anchors = [p for p in scc if p in anchor_map]
            if scc_anchors:
                a_local = [local[p] for p in scc_anchors]
                a_means = np.array([anchor_map[p] for p in scc_anchors], dtype=np.float64)
                a_global = [anc_keys.index(p) for p in scc_anchors]
                a_cov = anc_cov_full[np.ix_(a_global, a_global)]
                cal = _gauss_markov_anchor_shift(elo_int, sigma_int, a_local, a_means, a_cov)
                ratings_vec = cal["ratings"]
                cov_vec = cal["cov"]
                anchored = True
                anc_shift = cal["shift"]
                anc_weights = {scc_anchors[k]: cal["weights"][k] for k in range(len(scc_anchors))}
                anc_chi2 = cal["anchor_chi2"]
                anc_df = cal["anchor_df"]
                anc_res = {scc[k]: v for k, v in cal["anchor_residuals"].items()}
            else:
                ratings_vec = elo_int
                cov_vec = sigma_int
                anchored = False
                anc_shift = 0.0
                anc_weights = {}
                anc_chi2 = None
                anc_df = 0
                anc_res = {}

            scc_cov_cal[sid] = (scc, cov_vec)
            scc_scale_type = "external_calibrated" if anchored else "internal_panel"
            scc_summaries.append(
                dict(
                    scc_id=sid,
                    component_id=comp_id,
                    players=scc,
                    anchored=anchored,
                    scale_type=scc_scale_type,
                    anchors=scc_anchors,
                    anchor_shift=anc_shift,
                    anchor_weights=anc_weights,
                    anchor_chi2=anc_chi2,
                    anchor_df=anc_df,
                    anchor_residuals=anc_res,
                    converged=converged,
                    max_grad=grad_norm,
                    **intrans,
                )
            )
            max_pairs_by_player: dict[str, int] = {p: 0 for p in scc}
            for (eu, ev), ed in edges.items():
                if eu in local and ev in local:
                    max_pairs_by_player[eu] = max(max_pairs_by_player[eu], int(ed["pairs"]))
                    max_pairs_by_player[ev] = max(max_pairs_by_player[ev], int(ed["pairs"]))
            for i, p in enumerate(scc):
                se_cal = math.sqrt(max(float(cov_vec[i, i]), 0.0))
                se_int = math.sqrt(max(float(sigma_int[i, i]), 0.0))
                se_sand = math.sqrt(max(float(sigma_sand[i, i]), 0.0))
                elo_val = float(ratings_vec[i]) if (len(scc) >= 2 or anchored) else None
                has_multi_pair = max_pairs_by_player[p] >= 2
                player_out[p] = dict(
                    role=role_map.get(p, "intermediate"),
                    component_id=comp_id,
                    scc_id=sid,
                    scale_type=scc_scale_type,
                    games=games_by_player[p],
                    pairs=pairs_by_player[p],
                    anchored=anchored,
                    is_anchor=(p in anchor_map),
                    internal_elo=float(elo_int[i]) if len(scc) >= 2 else (0.0 if anchored else None),
                    elo=elo_val,
                    se=se_cal if elo_val is not None else None,
                    se_fisher_internal=se_int if elo_val is not None else None,
                    se_paired_sandwich=se_sand if (len(scc) >= 2 and has_multi_pair) else None,
                    elo_boundary=("separated_singleton" if (len(scc) == 1 and not anchored) else None),
                )

    # 3. Edge-level report including complete separation cuts with exact e-process bounds
    edge_reports: list[dict[str, Any]] = []
    n_edges = len(edges)
    edge_risk = risk / max(1, n_edges)
    for (u, v), e in sorted(edges.items()):
        p_u = e["score_u"] / e["games"]
        same_scc = player_scc[u] == player_scc[v]
        lo, hi = _interval_lattice(e["hist"], edge_risk)
        sep = not same_scc
        delta = None
        boundary = None
        if sep:
            boundary = "positive" if p_u == 1.0 else ("negative" if p_u == 0.0 else "scc_cut")
            separated_edges.append(dict(u=u, v=v, winner=u if p_u > 0.5 else v, pairs=e["pairs"], score_u=p_u, lower_score_u=lo, upper_score_u=hi, lower_elo=_elo_from_score(lo), upper_elo=_elo_from_score(hi)))
        else:
            delta = float(player_out[u]["elo"] - player_out[v]["elo"]) if (player_out[u]["elo"] is not None and player_out[v]["elo"] is not None) else None
        edge_reports.append(
            dict(
                u=u,
                v=v,
                pairs=e["pairs"],
                games=e["games"],
                score_u=p_u,
                histogram=e["hist"],
                separated=sep,
                elo_boundary=boundary,
                fitted_delta_elo=delta,
                empirical_delta_elo=_elo_from_score(p_u),
                e_process_lower_score=lo,
                e_process_upper_score=hi,
                e_process_lower_elo=_elo_from_score(lo),
                e_process_upper_elo=_elo_from_score(hi),
                edge_risk=edge_risk,
            )
        )

    def pairwise_delta(a: str, b: str) -> dict[str, Any]:
        if a not in player_out or b not in player_out:
            return dict(comparable=False, reason="unknown_player", delta_elo=None, se=None)
        if player_comp[a] != player_comp[b]:
            return dict(comparable=False, reason="disconnected_components", delta_elo=None, se=None)
        if player_scc[a] != player_scc[b]:
            return dict(comparable=False, reason="complete_separation_scc_cut", delta_elo=None, se=None)
        sid = player_scc[a]
        names, cov = scc_cov_cal[sid]
        ia, ib = names.index(a), names.index(b)
        var = float(cov[ia, ia] + cov[ib, ib] - 2.0 * cov[ia, ib])
        return dict(
            comparable=True,
            reason="same_scc",
            delta_elo=float(player_out[a]["elo"] - player_out[b]["elo"]),
            se=math.sqrt(max(var, 0.0)),
        )

    non_singleton_sccs = [s for s in scc_summaries if len(s["players"]) >= 2]
    any_anchored = any(s["anchored"] for s in scc_summaries)
    any_nonsingleton_unanchored = any(not s["anchored"] for s in non_singleton_sccs)
    any_nonsingleton_anchored = any(s["anchored"] for s in non_singleton_sccs)
    partially_anchored = (
        anchor_scale == "external_calibrated"
        and any_anchored
        and any_nonsingleton_unanchored
    )
    effective_scale_type = "partially_anchored" if partially_anchored else anchor_scale

    return dict(
        schema=SCHEMA,
        game=game,
        protocol=protocol,
        requested_scale_type=anchor_scale,
        effective_scale_type=effective_scale_type,
        scale_type=effective_scale_type,
        all_sccs_converged=all(s["converged"] for s in scc_summaries),
        fixed_elo_scale=ELO_SCALE,
        tunable_hyperparameters=dict(
            k_factor=None,
            edge_prior=0.0,
            ridge=0.0,
            draw_parameter=None,
            arbitrary_anchor_weights=False,
        ),
        total_pairs=total_pairs,
        component_count=len(components),
        components=components,
        scc_count=len(scc_summaries),
        sccs=scc_summaries,
        separated_edge_count=len(separated_edges),
        separated_edges=separated_edges,
        players=player_out,
        edges=edge_reports,
        scales=dict(
            internal_panel_elo=(anchor_scale == "internal_panel" or partially_anchored),
            external_calibrated_elo=(anchor_scale == "external_calibrated" and not partially_anchored and any_nonsingleton_anchored),
            partially_anchored=partially_anchored,
            human_elo=None,
            human_1000=False,
        ),
        human_elo=None,
        _pairwise_fn=pairwise_delta,
    )


def _strip_internal(report: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in report.items() if not k.startswith("_")}


def registration_promotion(
    *,
    game: str,
    protocol: str,
    checkpoint: int,
    candidate: str,
    incumbent: str,
    fixed_anchors: dict[str, str],
    openings: list[str],
    previous: str | None = None,
) -> str:
    """Pre-commit registration digest before observing checkpoint match outcomes."""
    _id(game)
    _sha(protocol)
    _sha(candidate)
    _sha(incumbent)
    _require(type(checkpoint) is int and checkpoint >= 1, "checkpoint starts at 1")
    _require(type(fixed_anchors) is dict and set(fixed_anchors) == {"random", "initial", "incumbent"}, "need random/initial/incumbent anchors")
    _require(fixed_anchors["incumbent"] == incumbent, "fixed_anchors.incumbent must match incumbent")
    for aid in fixed_anchors.values():
        _sha(aid)
    _require(len(set(fixed_anchors.values())) == 3 and candidate not in fixed_anchors.values(), "anchors and candidate must be distinct")
    _require((previous is None) == (checkpoint == 1), "previous receipt required iff checkpoint > 1")
    if previous is not None:
        _sha(previous)
    _require(isinstance(openings, list) and len(openings) > 0 and len({_sha(o) for o in openings}) == len(openings), "need unique opening SHA-256 list")
    return _digest(
        dict(
            schema=PROMOTION_SCHEMA,
            game=game,
            protocol=protocol,
            checkpoint=checkpoint,
            candidate=candidate,
            incumbent=incumbent,
            fixed_anchors=fixed_anchors,
            openings=openings,
            previous=previous,
            risk=RISK,
            contrasts=2,
        )
    )


def sequential_promotion_campaign(
    attempts: Sequence[dict[str, Any]],
    *,
    game: str,
    protocol: str,
    fixed_anchors: dict[str, str],
) -> dict[str, Any]:
    """Anytime-valid sequential promotion gate with anti-cycling panel guard.

    At checkpoint ``k``, spends ``alpha_k = RISK / (2 * k * (k + 1))`` on each of
    two simultaneous contrasts:
      1. Direct paired color-swapped match: ``candidate`` vs ``incumbent``
         must certify ``lower_score > 0.5`` (``lower_elo > 0``).
      2. Fixed-panel non-regression contrast: across the common opening blocks
         played against ``{random, initial, incumbent}``, ``candidate`` vs
         ``incumbent`` (via paired difference against ``{random, initial}``)
         must certify ``lower_delta >= 0.0``.
    """
    _id(game)
    _sha(protocol)
    _require(type(fixed_anchors) is dict and set(fixed_anchors) == {"random", "initial", "incumbent"}, "need random/initial/incumbent")
    for aid in fixed_anchors.values():
        _sha(aid)
    _require(len(set(fixed_anchors.values())) == 3, "anchors must be distinct")
    _require(isinstance(attempts, Sequence) and len(attempts) > 0, "empty campaign")

    seen_openings: set[str] = set()
    previous: str | None = None
    reports: list[dict[str, Any]] = []
    incumbent = fixed_anchors["incumbent"]
    shared_opps = (fixed_anchors["random"], fixed_anchors["initial"])

    for k, slot in enumerate(attempts, 1):
        _require(
            type(slot) is dict
            and set(slot) == {"checkpoint", "candidate", "openings", "rows"}
            and type(slot["checkpoint"]) is int
            and slot["checkpoint"] == k,
            "expected consecutive registered attempts",
        )
        candidate = _sha(slot["candidate"])
        openings = slot["openings"]
        reg = registration_promotion(
            game=game,
            protocol=protocol,
            checkpoint=k,
            candidate=candidate,
            incumbent=incumbent,
            fixed_anchors=fixed_anchors,
            openings=openings,
            previous=previous,
        )
        _require(not seen_openings.intersection(openings), "reused opening across sequential attempts")
        seen_openings.update(openings)
        rows = slot["rows"]
        previous = _digest(dict(registration=reg, rows=rows))
        if rows is None:
            reports.append(dict(checkpoint=k, candidate=candidate, void=True, promote=False, registration=reg, receipt=previous))
            continue

        edges, _, _ = _parse_paired_rows(rows, game=game, protocol=protocol)
        # Re-index by opening for exact paired blocks
        by_op: dict[str, dict[tuple[str, str], float]] = {}
        for row in rows:
            op = row["opening"]
            u, v = row["first"], row["second"]
            y = float(row["score_first"])
            by_op.setdefault(op, {})[(u, v)] = y

        present_ops = set(by_op.keys())
        _require(present_ops == set(openings[: len(present_ops)]), "reordered or incomplete opening prefix")
        risk_k = RISK / (2.0 * k * (k + 1))

        # Contrast 1: direct candidate vs incumbent (paired quarter units {0..4}/4)
        key_ci = (candidate, incumbent) if candidate < incumbent else (incumbent, candidate)
        _require(key_ci in edges, "missing direct candidate vs incumbent matches")
        if candidate < incumbent:
            direct_hist = list(edges[key_ci]["hist"])
        else:
            direct_hist = list(reversed(edges[key_ci]["hist"]))
        d_n = sum(direct_hist)
        d_score = sum(i * c for i, c in enumerate(direct_hist)) / (4.0 * d_n)
        d_lo, d_hi = _interval_lattice(direct_hist, risk_k)

        # Contrast 2: paired anti-cycling non-regression vs {random, initial}
        # For each opening, compare candidate's 4-game total vs incumbent's 4-game total
        # against the two fixed anchors {random, initial}.
        # Difference in quarter-units lies in [-8, +8] -> shift by +8 to [0..16]/16.
        diff_hist = [0] * 17
        has_panel = True
        for op in openings[: len(present_ops)]:
            blk = by_op[op]
            c_pts = 0
            i_pts = 0
            for opp in shared_opps:
                needed = [(candidate, opp), (opp, candidate), (incumbent, opp), (opp, incumbent)]
                if not all(pair in blk for pair in needed):
                    has_panel = False
                    break
                c_pts += int(round(2.0 * (blk[(candidate, opp)] + (1.0 - blk[(opp, candidate)]))))
                i_pts += int(round(2.0 * (blk[(incumbent, opp)] + (1.0 - blk[(opp, incumbent)]))))
            if not has_panel:
                break
            diff_hist[8 + (c_pts - i_pts)] += 1

        if has_panel:
            p_n = sum(diff_hist)
            p_mean = sum((i - 8) * c for i, c in enumerate(diff_hist)) / (8.0 * p_n)
            p_lo_raw, p_hi_raw = _interval_lattice(diff_hist, risk_k)
            p_lo = 2.0 * p_lo_raw - 1.0
            p_hi = 2.0 * p_hi_raw - 1.0
            anti_cycle_ok = p_lo >= 0.0
        else:
            p_mean = p_lo = p_hi = None
            anti_cycle_ok = False

        promote = bool(d_lo > 0.5 and anti_cycle_ok)
        reports.append(
            dict(
                checkpoint=k,
                candidate=candidate,
                incumbent=incumbent,
                void=False,
                risk_per_contrast=risk_k,
                direct_pairs=d_n,
                direct_score=d_score,
                direct_lower_score=d_lo,
                direct_upper_score=d_hi,
                direct_elo=_elo_from_score(d_score),
                direct_lower_elo=_elo_from_score(d_lo),
                direct_upper_elo=_elo_from_score(d_hi),
                panel_blocks=len(present_ops) if has_panel else 0,
                panel_score_delta=p_mean,
                panel_lower_delta=p_lo,
                panel_upper_delta=p_hi,
                anti_cycling_guard_passed=anti_cycle_ok,
                promote=promote,
                registration=reg,
                receipt=previous,
            )
        )

    first_promo = next((r for r in reports if r["promote"]), None)
    return dict(
        schema=PROMOTION_SCHEMA,
        game=game,
        protocol=protocol,
        fixed_anchors=dict(fixed_anchors),
        campaign_risk=RISK,
        attempts=reports,
        first_promotion=first_promo,
        receipt=previous,
        human_elo=None,
    )


def evaluate_multiparty(*, campaign: bool = False, **ledger: Any) -> dict[str, Any]:
    """Canonical public API for P1 zero-hyperparameter multi-party Elo & promotion."""
    _require(type(campaign) is bool, "campaign must be a boolean")
    if campaign:
        return sequential_promotion_campaign(**ledger)
    return _strip_internal(fit_multiparty_elo(**ledger))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("--campaign", action="store_true", help="Run sequential promotion campaign")
    args = parser.parse_args(argv)
    try:
        data = json.loads(args.ledger.read_text(encoding="utf-8"), object_pairs_hook=_strict_object)
        out = evaluate_multiparty(campaign=args.campaign, **data)
        print(json.dumps(out, sort_keys=True, allow_nan=False))
        return 0
    except (OSError, TypeError, ValueError, KeyError) as exc:
        parser.error(str(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
