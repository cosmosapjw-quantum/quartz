"""Origin151 learning primitives: explicit targets, finite guards and orbit data.

Native losses are pointwise. NN7 BatchNorm batch-composition changes are an
experimental sampler mutation, not an exact-gradient-equivalence claim.
"""

from __future__ import annotations
from collections import defaultdict
import hashlib
import json
import math
import time
import numpy as np
import torch


def _finite(*values):
    for value in values:
        if not bool(torch.isfinite(value).all()):
            raise ValueError("nonfinite learning tensor")


def tensors_native(rows, actions, dtype=torch.float32):
    if not rows:
        raise ValueError("empty native records")
    x = torch.tensor([r[0] for r in rows], dtype=dtype)
    mask = torch.zeros(len(rows), actions, dtype=torch.bool)
    policy = torch.zeros(len(rows), actions, dtype=dtype)
    values = []
    weights = []
    for i, (_, legal, p, value, weight) in enumerate(rows):
        if len(legal) != len(p):
            raise ValueError("legal/target length mismatch")
        for a, q in zip(legal, p):
            if not 0 <= a < actions:
                raise ValueError("action outside policy dimension")
            mask[i, a] = True
            policy[i, a] += q
        values.append(value)
        weights.append(weight)
    result = (
        x,
        mask,
        policy,
        torch.tensor(values, dtype=dtype),
        torch.tensor(weights, dtype=dtype),
    )
    _validate_targets(result[0], mask, policy, result[3], result[4])
    return result


def _validate_targets(x, mask, policy, value, weight):
    _finite(x, policy, value, weight)
    if mask.shape != policy.shape or policy.shape[0] != x.shape[0]:
        raise ValueError("incompatible learning dimensions")
    if not bool(mask.any(1).all()) or bool((policy < -1e-7).any()):
        raise ValueError("empty legal set or negative target")
    if not bool(
        torch.allclose(policy.sum(1), torch.ones_like(value), atol=2e-5, rtol=0)
    ):
        raise ValueError("policy target not normalized")
    if bool((policy.masked_select(~mask).abs() > 1e-7).any()):
        raise ValueError("illegal policy target mass")
    if (
        bool((value.abs() > 1.00001).any())
        or bool((weight < 0).any())
        or not float(weight.sum()) > 0
    ):
        raise ValueError("invalid value or weight")


def root_loss(net, tensors):
    x, mask, policy, value, weight = tensors
    policy, value, weight = policy.detach(), value.detach(), weight.detach()
    _validate_targets(x, mask, policy, value, weight)
    logits, pred = net(x)
    _finite(logits, pred)
    lp = torch.log_softmax(logits.masked_fill(~mask, -1e9), 1)
    loss = (
        weight * (-(policy * lp).sum(1) + (pred - value).square())
    ).sum() / weight.sum()
    _finite(loss)
    return loss


def auxiliary_contrast(net, aux):
    """One shared forward and detached matching targets; no ordinary-pair state."""
    x, mask = aux["x"], aux["mask"]
    qb = aux["empirical_policy"].detach()
    qe = aux["exact_policy"].detach()
    zb = aux["empirical_value"].detach()
    ze = aux["exact_value"].detach()
    w = aux["weights"].detach()
    _validate_targets(x, mask, qb, zb, w)
    _validate_targets(x, mask, qe, ze, w)
    logits, value = net(x)
    _finite(logits, value)
    lp = torch.log_softmax(logits.masked_fill(~mask, -1e9), 1)
    # Algebraically equivalent difference avoids two forwards and v^2 cancellation.
    loss = (
        w
        * (-((qe - qb) * lp).sum(1) + 2 * (zb - ze) * value + ze.square() - zb.square())
    ).sum() / w.sum()
    _finite(loss)
    return loss


def aggregate_native(rows):
    groups = {}
    for x, legal, p, value, w in rows:
        key = (np.asarray(x, dtype="<f4").tobytes(), tuple(sorted(set(legal))))
        if key not in groups:
            groups[key] = dict(
                x=list(x), legal=key[1], p=defaultdict(float), v=0.0, v2=0.0, w=0.0, n=0
            )
        g = groups[key]
        if not math.isfinite(w) or w < 0:
            raise ValueError("invalid weight")
        for a, q in zip(legal, p):
            g["p"][a] += w * q
        g["v"] += w * value
        g["v2"] += w * value * value
        g["w"] += w
        g["n"] += 1
    out = []
    constant = 0.0
    for g in groups.values():
        if g["w"] <= 0:
            continue
        v = g["v"] / g["w"]
        out.append(
            (
                g["x"],
                list(g["legal"]),
                [g["p"][a] / g["w"] for a in g["legal"]],
                v,
                g["w"],
            )
        )
        constant += g["v2"] - g["w"] * v * v
    return out, dict(
        raw_rows=len(rows),
        aggregated_rows=len(out),
        total_weight=sum(r[-1] for r in out),
        weighted_value_constant=constant,
        semantics="same encoded-input/mask; physical aliases remain separate provenance",
    )


def _dot(a, b):
    return sum(
        float((x.detach().double() * y.detach().double()).sum()) for x, y in zip(a, b)
    )


def project_correction(g, a, kappa=1.0):
    if not math.isfinite(kappa) or kappa < 0:
        raise ValueError("invalid relative norm cap")
    _finite(*g, *a)
    gg, ga, aa = _dot(g, g), _dot(g, a), _dot(a, a)
    coefficient = min(0.0, ga) / gg if gg > 0 else 0.0
    projected = (
        [x - coefficient * y for x, y in zip(a, g)]
        if gg > 0
        else [torch.zeros_like(x) for x in a]
    )
    pp = _dot(projected, projected)
    scale = min(1.0, kappa * math.sqrt(gg / pp)) if gg > 0 and pp > 0 else 0.0
    guarded = [x * scale for x in projected]
    return guarded, dict(
        root_norm_squared=gg,
        raw_dot=ga,
        raw_norm_squared=aa,
        projection_coefficient=coefficient,
        projected_norm_squared=pp,
        norm_scale=scale,
        guarded_norm_squared=_dot(guarded, guarded),
        root_dot_guarded=_dot(g, guarded),
        kappa=kappa,
    )


def lc_step(net, root, aux, lr=0.08, lam=0.5, kappa=1.0, tolerance=1e-7):
    """A finite current-theta root guard; empty aux exactly follows baseline SGD."""
    if not (
        math.isfinite(lr)
        and lr >= 0
        and math.isfinite(lam)
        and 0 <= lam <= 0.5
        and math.isfinite(tolerance)
        and tolerance >= 0
        and math.isfinite(kappa)
        and kappa >= 0
    ):
        raise ValueError("invalid LC step size, mass, norm cap or tolerance")
    started = time.perf_counter_ns()
    cpu_started = time.process_time_ns()
    params = tuple(net.parameters())
    original = [p.detach().clone() for p in params]
    log = dict(
        empty_aux_fallback=aux is None,
        lr=lr,
        lam=lam,
        kappa=kappa,
        tolerance=tolerance,
        forward_passes=0,
        backward_passes=0,
        root_trials=[],
        correction_trials=[],
        root_forward_cpu_ns=0,
        aux_forward_cpu_ns=0,
        backward_cpu_ns=0,
        trial_cpu_ns=0,
        cost_semantics="cpu_ns is total; trial_cpu_ns is a subset of root_forward_cpu_ns, not additive",
    )

    def root_eval(trial=False):
        clock = time.process_time_ns()
        try:
            return root_loss(net, root)
        finally:
            elapsed = time.process_time_ns() - clock
            log["forward_passes"] += 1
            log["root_forward_cpu_ns"] += elapsed
            if trial:
                log["trial_cpu_ns"] += elapsed

    def set_parameters(values):
        with torch.no_grad():
            for p, v in zip(params, values):
                p.copy_(v)

    def finish():
        log["cpu_ns"] = time.process_time_ns() - cpu_started
        log["wall_ns"] = time.perf_counter_ns() - started
        _finite(*params)
        return log

    r = root_eval()
    before = float(r.detach())
    log["root_before"] = before
    clock = time.process_time_ns()
    g = torch.autograd.grad(r, params)
    log["backward_cpu_ns"] += time.process_time_ns() - clock
    log["backward_passes"] += 1
    _finite(*g)
    if aux is None:
        with torch.no_grad():
            for p, grad in zip(params, g):
                p.add_(grad, alpha=-lr)
        after = float(root_eval().detach())
        log.update(
            root_scale=1.0,
            correction_scale=0.0,
            baseline_root_loss=after,
            actual_root_loss=after,
            guard_scope="empty aux: exact baseline SGD semantics",
        )
        return finish()
    clock = time.process_time_ns()
    contrast = auxiliary_contrast(net, aux)
    log["aux_forward_cpu_ns"] += time.process_time_ns() - clock
    log["forward_passes"] += 1
    log["aux_contrast_before"] = float(contrast.detach())
    clock = time.process_time_ns()
    a = torch.autograd.grad(contrast, params, allow_unused=True)
    log["backward_cpu_ns"] += time.process_time_ns() - clock
    log["backward_passes"] += 1
    a = [torch.zeros_like(p) if z is None else z for p, z in zip(params, a)]
    guarded, info = project_correction(g, a, kappa)
    log["projection"] = info
    base_values = original
    base_loss = before
    root_scale = 0.0
    for scale in (1.0, 0.5, 0.25, 0.0):
        if scale == 0:
            set_parameters(original)
            log["root_trials"].append(
                dict(scale=0.0, loss=before, finite=True, reused=True, accepted=True)
            )
            break
        proposal = [v - lr * scale * grad for v, grad in zip(original, g)]
        set_parameters(proposal)
        try:
            loss = float(root_eval(trial=True).detach())
            finite = math.isfinite(loss)
        except (ValueError, FloatingPointError):
            loss = None
            finite = False
        accepted = finite and loss <= before + tolerance
        log["root_trials"].append(
            dict(scale=scale, loss=loss, finite=finite, accepted=accepted)
        )
        if accepted:
            base_values = [p.detach().clone() for p in params]
            base_loss = loss
            root_scale = scale
            break
    selected = 0.0
    actual = base_loss
    if root_scale == 0 or lam == 0 or info["guarded_norm_squared"] == 0:
        set_parameters(base_values)
        log["correction_trials"].append(
            dict(scale=0.0, loss=base_loss, finite=True, reused=True, accepted=True)
        )
    else:
        for scale in (1.0, 0.5, 0.25, 0.0):
            if scale == 0:
                set_parameters(base_values)
                log["correction_trials"].append(
                    dict(
                        scale=0.0,
                        loss=base_loss,
                        finite=True,
                        reused=True,
                        accepted=True,
                    )
                )
                break
            proposal = [
                v - lr * root_scale * (grad + lam * scale * corr)
                for v, grad, corr in zip(original, g, guarded)
            ]
            set_parameters(proposal)
            try:
                loss = float(root_eval(trial=True).detach())
                finite = math.isfinite(loss)
            except (ValueError, FloatingPointError):
                loss = None
                finite = False
            accepted = finite and loss <= base_loss + tolerance
            log["correction_trials"].append(
                dict(scale=scale, loss=loss, finite=finite, accepted=accepted)
            )
            if accepted:
                selected = scale
                actual = loss
                break
    log.update(
        root_scale=root_scale,
        correction_scale=selected,
        baseline_root_loss=base_loss,
        actual_root_loss=actual,
        guard_scope="measured current-theta root-only baseline; no population guarantee",
    )
    if actual > base_loss + tolerance or base_loss > before + tolerance:
        set_parameters(original)
        raise RuntimeError("finite root guard contract violated")
    return finish()


def nn7_maps():
    maps = []
    for turns in range(4):
        for flip in (False, True):
            mapping = []
            for a in range(49):
                r, c = divmod(a, 7)
                if flip:
                    c = 6 - c
                for _ in range(turns):
                    r, c = c, 6 - r
                mapping.append(r * 7 + c)
            maps.append(np.asarray(mapping, dtype=np.int64))
    return maps


def nn7_transform(board, policy, mapping):
    b = np.empty(49, dtype=np.int8)
    p = np.empty(49, dtype=np.float32)
    b[mapping] = np.asarray(board, dtype=np.int8)
    p[mapping] = np.asarray(policy, dtype=np.float32)
    return b.tolist(), p


def nn7_orbit_key(board, player):
    if player not in (-1, 1):
        raise ValueError("invalid side to move")
    b = np.asarray(board, dtype=np.int8)
    if b.shape != (49,) or not np.isin(b, (-1, 0, 1)).all():
        raise ValueError("invalid NN7 board")
    orientations = []
    for m in nn7_maps():
        transformed = np.empty_like(b)
        transformed[m] = b
        orientations.append(tuple(int(z) for z in transformed))
    return (player, min(orientations))


def _canonical_nn7(row):
    key = nn7_orbit_key(row["board"], row["player"])
    policies = []
    for mapping in nn7_maps():
        b, p = nn7_transform(row["board"], row["policy"], mapping)
        if tuple(b) == key[1]:
            policies.append(p)
    out = dict(row)
    out["board"] = list(key[1])
    out["policy"] = np.mean(np.stack(policies), axis=0, dtype=np.float64).astype(
        np.float32
    )
    return key, out


def filter_validation(train, validation):
    occupied = {nn7_orbit_key(r["board"], r["player"]) for r in train}
    kept = [
        r for r in validation if nn7_orbit_key(r["board"], r["player"]) not in occupied
    ]
    return kept, dict(
        validation_original=len(validation),
        validation_retained=len(kept),
        excluded_train_orbit=len(validation) - len(kept),
        split_order="opening family first; cross-split state orbits excluded before augmentation",
    )


def aggregate_nn7(records):
    groups = defaultdict(list)
    for row in records:
        key, canonical = _canonical_nn7(row)
        groups[key].append(canonical)
    out = []
    for key, rows in sorted(groups.items()):
        row = dict(rows[0])
        weights = np.asarray([r.get("weight", 1.0) for r in rows], dtype=np.float64)
        if not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
            raise ValueError("invalid NN7 aggregate weights")
        row["policy"] = np.average(
            np.stack([r["policy"] for r in rows]), axis=0, weights=weights
        ).astype(np.float32)
        row["value"] = float(np.average([r["value"] for r in rows], weights=weights))
        row["multiplicity"] = len(rows)
        row["weight"] = float(weights.sum())
        row["members"] = [
            dict(
                source=r.get("source"),
                game=r.get("game"),
                ply=r.get("ply"),
                opening_family=r.get("opening_family"),
            )
            for r in rows
        ]
        out.append(row)
    return out, dict(
        raw_rows=len(records),
        orbits=len(out),
        gradient_identity_with_training_bn=False,
        target_convention="canonical orientation; average tied stabilizer orientations before weighted target aggregation",
    )


def choose_nn7_sampler(records, sampler):
    """Do not manufacture a sampler effect when orbit weights already agree."""
    if sampler not in ("rows", "balanced"):
        raise ValueError("unknown NN7 sampler")
    aggregated, receipt = aggregate_nn7(records)
    counts = [r["multiplicity"] for r in aggregated]
    histogram = {str(k): counts.count(k) for k in sorted(set(counts))}
    uniform_multiplicity = len(set(counts)) <= 1
    receipt.update(requested_sampler=sampler, multiplicity_histogram=histogram)
    if sampler == "rows" or uniform_multiplicity:
        receipt.update(
            effective_sampler="rows"
            if sampler == "rows"
            else "rows_identity_equal_orbit_multiplicity",
            identity_fallback=sampler == "balanced",
            sampling_distribution_changed=False,
            input_order_preserved=True,
        )
        return records, receipt
    receipt.update(
        effective_sampler="balanced_canonical_orbits",
        identity_fallback=False,
        sampling_distribution_changed=True,
        input_order_preserved=False,
    )
    return aggregated, receipt
