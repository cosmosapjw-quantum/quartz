"""Source-bound frozen-head and cost-variance sampling studies for Origin157.

Entry point: run(research157). This is a separate normalized float64 shadow;
primary F/M/G/P/PC/Q full-network targets and training are never modified.
"""

from pathlib import Path
import hashlib
import json
import math
import os
import random
import resource
import subprocess
import sys
import time

SEED = 1575101
STEPS = 48
LR = 0.08
EPSILON = 0.2
SAMPLE_BATCH = 4


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(tmp, path)


def _stamp():
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    return (
        time.process_time_ns(),
        round((child.ru_utime + child.ru_stime) * 1e9),
        time.perf_counter_ns(),
    )


def _elapsed(before):
    now = _stamp()
    a = now[0] - before[0]
    b = now[1] - before[1]
    return {
        "self_cpu_ns": a,
        "waited_child_cpu_ns": b,
        "cpu_ns": a + b,
        "wall_ns": now[2] - before[2],
    }


def _sum_costs(costs):
    return {
        key: sum(value[key] for value in costs)
        for key in ("self_cpu_ns", "waited_child_cpu_ns", "cpu_ns", "wall_ns")
    }


def ensure_binary(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).with_name("allocation157.rs")
    binary = directory / "allocation157"
    receipt = directory / "SAMPLER_BUILD157.json"
    if receipt.exists():
        old = json.loads(receipt.read_text())
        if (
            old["source_sha256"] == _sha(source)
            and binary.is_file()
            and old["binary_sha256"] == _sha(binary)
        ):
            return binary, old
        raise RuntimeError(
            "allocation source/binary changed after build receipt; retain old receipt and diagnose"
        )
    before = _stamp()
    cmd = ["rustc", "-O", "--edition=2021", str(source), "-o", str(binary)]
    proc = subprocess.run(cmd, text=True, capture_output=True)
    (directory / "SAMPLER_BUILD157.log").write_text(proc.stdout + proc.stderr)
    proc.check_returncode()
    build = {
        "schema": "quartz_allocation157_build/v1",
        "command": cmd,
        "compiler": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "source_sha256": _sha(source),
        "binary_sha256": _sha(binary),
        "cost": _elapsed(before),
    }
    _write(receipt, build)
    return binary, build


def _normal_data(api, rows, actions):
    torch = api.L.torch_runtime()
    x, mask, p, value = api.L.tensors(rows, actions)
    p = p.double()
    mass = p.sum(1, keepdim=True)
    if not bool((mass > 0).all()):
        raise ValueError("zero shadow target mass")
    normalized = p / mass
    return (
        x.double(),
        mask,
        normalized,
        value.double(),
        {
            "raw_mass_min": float(mass.min()),
            "raw_mass_max": float(mass.max()),
            "normalized_mass_max_error": float((normalized.sum(1) - 1).abs().max()),
        },
    )


def _prob(torch, h, w, mask):
    z = h @ w.T
    lp = torch.log_softmax(z.masked_fill(~mask, float("-inf")), dim=1)
    return z, lp.exp(), torch.where(mask, lp, torch.zeros_like(lp))


def _residual(torch, h, w, mask, target):
    _, p, logp = _prob(torch, h, w, mask)
    # Actual target mass is retained in the floating computational pullback.
    e = (p * target.sum(1, keepdim=True) - target) * mask
    return e, -(target * logp).sum(1).mean()


def _full_shadow(torch, h, mask, p, q, initial):
    n = len(h)
    spectral = float(torch.linalg.matrix_norm(h, ord=2))
    mmax = max(float(p.sum(1).max()), float(q.sum(1).max()))
    smooth = mmax * spectral * spectral / (2 * n)
    rho = max(1.0, abs(1 - LR * smooth))
    beta = float(torch.linalg.vector_norm((q - p).T @ h / n))
    dm = q.sum(1) - p.sum(1)
    mass_correction = float((dm.abs() * torch.linalg.vector_norm(h, dim=1)).sum() / n)
    wf = initial.clone()
    wm = initial.clone()
    envelope = 0.0
    trace = []
    before = _stamp()
    for step in range(STEPS):
        old = float(torch.linalg.vector_norm(wm - wf))
        ef, lf = _residual(torch, h, wf, mask, p)
        em, lm = _residual(torch, h, wm, mask, q)
        wf = wf - LR * (ef.T @ h / n)
        wm = wm - LR * (em.T @ h / n)
        actual = float(torch.linalg.vector_norm(wm - wf))
        nominal = rho * old + LR * beta
        corrected = nominal + LR * mass_correction
        envelope = rho * envelope + LR * (beta + mass_correction)
        tol = (
            256
            * torch.finfo(torch.float64).eps
            * max(
                1.0,
                actual,
                corrected,
                float(torch.linalg.vector_norm(wf)),
                float(torch.linalg.vector_norm(wm)),
            )
        )
        if actual > corrected + tol:
            raise AssertionError(
                ("shadow recurrence violated", step, actual, corrected, tol)
            )
        trace.append(
            {
                "step": step + 1,
                "distance": actual,
                "nominal_step_bound": nominal,
                "mass_corrected_step_bound": corrected,
                "cumulative_bound": envelope,
                "nominal_excess": actual - nominal,
                "roundoff_check_tolerance": tol,
                "prestep_F_target_ce": float(lf),
                "prestep_M_target_ce": float(lm),
            }
        )
    if not bool(torch.isfinite(wf).all() and torch.isfinite(wm).all()):
        raise ValueError("nonfinite shadow head")
    return {
        "steps": STEPS,
        "lr": LR,
        "ridge": 0.0,
        "smoothness_bound": smooth,
        "rho": rho,
        "target_gradient_delta_norm": beta,
        "mass_roundoff_correction": mass_correction,
        "distance": float(torch.linalg.vector_norm(wm - wf)),
        "final_envelope": envelope,
        "trajectory": trace,
        "cost": _elapsed(before),
        "_F": wf,
        "_M": wm,
        "validation": "finite float64 recurrence checks; no outward floating-point certificate",
    }


def _evaluation(torch, h, mask, target, w):
    z, p, lp = _prob(torch, h, w, mask)
    pred = z.masked_fill(~mask, float("-inf")).argmax(1)
    reference = target.argmax(1)
    return {
        "reference_ce": float(-(target * lp).sum(1).mean()),
        "reference_argmax_agreement": int((pred == reference).sum()),
        "roots": len(h),
        "actions": pred.tolist(),
        "policy": p.tolist(),
    }


def _transport_checks(torch, h, mask, wf, wm, distance, envelope):
    zf, pf, _ = _prob(torch, h, wf, mask)
    zm, pm, _ = _prob(torch, h, wm, mask)
    hnorm = torch.linalg.vector_norm(h, dim=1)
    db = (zm - zf).abs().max(1).values
    pb = torch.linalg.vector_norm(pm - pf, dim=1)
    coordinate = hnorm * envelope
    policy = coordinate / 2
    local_coordinate = hnorm * distance
    top = torch.topk(zf.masked_fill(~mask, float("-inf")), min(2, zf.shape[1]), dim=1)
    gaps = (
        (top.values[:, 0] - top.values[:, 1])
        if top.values.shape[1] > 1
        else torch.full((len(h),), float("inf"))
    )
    af = zf.masked_fill(~mask, float("-inf")).argmax(1)
    am = zm.masked_fill(~mask, float("-inf")).argmax(1)
    certified = gaps > 2 * coordinate
    if bool((db > local_coordinate + 1e-11).any() or (pb > policy + 1e-11).any()):
        raise AssertionError(
            "shadow output perturbation bound violated beyond finite-check tolerance"
        )
    if bool((certified & (af != am)).any()):
        raise AssertionError("certified direct argmax changed")
    return {
        "roots": len(h),
        "argmax_same": int((af == am).sum()),
        "argmax_certified_by_cumulative_bound": int(certified.sum()),
        "max_actual_coordinate_change": float(db.max()),
        "max_coordinate_envelope": float(coordinate.max()),
        "max_policy_l2_change": float(pb.max()),
        "max_policy_l2_envelope": float(policy.max()),
        "scope": "direct legal policy argmax, not MCTS recommendation",
    }


def _allocate(torch, binary, h, e, costs):
    before = _stamp()
    n = len(h)
    # Head gradient is e_i outer h_i. Its Gram is the Hadamard product below.
    # A square root supplies n-dimensional vectors with the same dot products,
    # avoiding an actions*hidden payload for every example.
    gram = (e @ e.T) * (h @ h.T)
    gram = (gram + gram.T) / 2
    eig, u = torch.linalg.eigh(gram)
    scale = max(1.0, float(eig.abs().max()))
    if float(eig.min()) < -512 * torch.finfo(torch.float64).eps * scale:
        raise ValueError("gradient Gram is non-PSD beyond declared roundoff tolerance")
    factor = u * eig.clamp(min=0).sqrt()[None, :]
    reconstruction = float(torch.linalg.vector_norm(factor @ factor.T - gram))
    rows = factor.tolist()
    w = 1 / n
    raw = (
        "\n".join(
            [f"{n} {n} {EPSILON:.17g}"]
            + [
                " ".join(format(v, ".17g") for v in [w, float(c), *g])
                for c, g in zip(costs, rows)
            ]
        )
        + "\n"
    )
    call_before = _stamp()
    proc = subprocess.run(
        [str(binary)], input=raw, text=True, capture_output=True, check=True
    )
    invocation = _elapsed(call_before)
    result = json.loads(proc.stdout)
    if result["status"] != "ok" or result["p_is_exact_optimum"]:
        raise ValueError("invalid sampler status/mixture optimality claim")
    p = result["p"]
    if len(p) != n or min(p) <= 0 or abs(math.fsum(p) - 1) > 1e-12:
        raise ValueError("invalid sampled probabilities")
    return p, {
        "input": raw,
        "output": result,
        "score_and_call_cost": _elapsed(before),
        "native_invocation_cost": invocation,
        "gram_reconstruction_fro": reconstruction,
        "gram_min_eigenvalue": float(eig.min()),
        "gram_scale": scale,
        "gradient_embedding": "(E E^T) hadamard (H H^T), PSD eigen square root",
    }


def _inverse_cdf(p, u):
    total = 0.0
    for i, pi in enumerate(p):
        total += pi
        if u < total:
            return i
    return len(p) - 1


def _sampled_head(
    torch, binary, h, mask, target, initial, costs, uniforms, kind, log_path
):
    before = _stamp()
    w = initial.clone()
    n = len(h)
    trace = []
    calls = []
    score_cpu = 0
    invoke_cpu = 0
    selected_proxy = 0
    for step in range(STEPS):
        if kind == "costvar":
            score_before = _stamp()
            e, _ = _residual(torch, h, w, mask, target)
            p, call = _allocate(torch, binary, h, e, costs)
            call["step"] = step + 1
            calls.append(call)
            score_cpu += _elapsed(score_before)["cpu_ns"]
            invoke_cpu += call["native_invocation_cost"]["cpu_ns"]
        elif kind == "uniform":
            p = [1 / n] * n
        else:
            raise ValueError(kind)
        ids = [_inverse_cdf(p, u) for u in uniforms[step]]
        index = torch.tensor(ids, dtype=torch.long)
        hs = h[index]
        ps = target[index]
        ms = mask[index]
        if kind == "uniform":
            es, _ = _residual(torch, hs, w, ms, ps)
        else:
            es = e[index]
        corrections = torch.tensor([1 / (n * p[i]) for i in ids], dtype=torch.float64)
        update = es.T @ (hs * corrections[:, None]) / len(ids)
        w = w - LR * update
        if not bool(torch.isfinite(w).all()):
            raise ValueError("nonfinite sampled head")
        # Acquisition cost has already been incurred. This is an allocation
        # proxy only, never added to actual replay CPU or charged again as work.
        selected_proxy += sum(costs[i] for i in ids)
        _, loss = _residual(torch, h, w, mask, target)
        trace.append(
            {
                "step": step + 1,
                "indices": ids,
                "p": p,
                "importance_corrections": corrections.tolist(),
                "target_ce": float(loss),
                "update_norm": float(torch.linalg.vector_norm(update)),
            }
        )
    if log_path is not None:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text(
            "".join(json.dumps(c, allow_nan=False) + "\n" for c in calls)
        )
    return {
        "kind": kind,
        "steps": STEPS,
        "minibatch": SAMPLE_BATCH,
        "lr": LR,
        "epsilon": EPSILON if kind == "costvar" else 1.0,
        "trace": trace,
        "cost": _elapsed(before),
        "score_and_native_cpu_ns": score_cpu,
        "native_invocation_cpu_ns": invoke_cpu,
        "selected_teacher_cost_proxy_ns": selected_proxy,
        "native_calls": len(calls),
        "max_gram_reconstruction_fro": max(
            [c["gram_reconstruction_fro"] for c in calls] or [0.0]
        ),
        "_W": w,
        "cost_weight_scope": "measured warmup+query teacher native CPU proxy; no claim of actual replay-sampling cost optimum",
    }


def _teacher_cost(row):
    searches = [*row["warmups"], row["search"]]
    values = [x["operation_process_cpu_ns"] for x in searches]
    if not all(
        isinstance(x, (int, float)) and math.isfinite(x) and x >= 0 for x in values
    ):
        raise ValueError("invalid measured teacher CPU")
    value = sum(values)
    if value <= 0:
        raise ValueError("nonpositive measured teacher CPU")
    return value


def run_lane(api, binary, lane, producer):
    torch = api.L.torch_runtime()
    before = _stamp()
    target_path = api.OUT / "teachers" / f"{lane}.json"
    teachers = api.read(target_path)
    if teachers["plan_sha256"] != api.sha(api.PLAN):
        raise ValueError("teacher plan identity differs from current guarded plan")
    init_path = api.model(lane, SEED, "init")
    init_hash = api.sha(init_path)
    source = {
        "teachers_sha256": api.sha(target_path),
        "init_sha256": init_hash,
        "plan_sha256": teachers["plan_sha256"],
        "producer": producer,
    }
    dest = api.RUN / "shadow157" / lane
    report = dest / "REPORT157.json"
    if report.exists():
        old = api.read(report)
        if old["source"] != source:
            raise RuntimeError("shadow source/input identity changed")
        for name, digest in old["archives"].items():
            if api.sha(dest / name) != digest:
                raise RuntimeError("shadow archive identity changed")
        return old
    dest.mkdir(parents=True, exist_ok=True)
    actions = teachers["teacher_model"]["n_actions"]
    queries = teachers["queries"]
    index = {(q["root_id"], q["arm"]): q for q in queries}
    if len(index) != len(queries):
        raise ValueError("duplicate teacher identity")
    train = api.roots(lane, "train")
    ids = [r["id"] for r in train]
    prepared = {}
    normalization = {}
    for label in ("F", "M"):
        prepared[label] = _normal_data(
            api, [index[i, label]["target"] for i in ids], actions
        )
        normalization[label] = prepared[label][-1]
    xf, mask, p, _, _ = prepared["F"]
    xm, mm, q, _, _ = prepared["M"]
    if not torch.equal(xf, xm) or not torch.equal(mask, mm):
        raise ValueError("teacher feature/legal support mismatch")
    net = api.L.load_net(init_path, actions).double().eval()
    for parameter in net.parameters():
        parameter.requires_grad_(False)

    def features(x):
        hh = torch.relu(net.hidden(x))
        return torch.cat((hh, torch.ones((len(hh), 1), dtype=torch.float64)), dim=1)

    with torch.no_grad():
        h = features(xf)
        initial = torch.cat(
            (net.policy.weight, net.policy.bias[:, None]), dim=1
        ).clone()
        held = {}
        for split in ("calibration", "test"):
            data = _normal_data(
                api,
                [index[r["id"], "reference"]["target"] for r in api.roots(lane, split)],
                actions,
            )
            x, legal, t, _, nr = data
            held[split] = (features(x), legal, t)
            normalization[split] = nr
        setup = _elapsed(before)
        full = _full_shadow(torch, h, mask, p, q, initial)
        wf = full.pop("_F")
        wm = full.pop("_M")
        transport = {
            s: _transport_checks(
                torch, *data[:2], wf, wm, full["distance"], full["final_envelope"]
            )
            for s, data in held.items()
        }
        costs = [_teacher_cost(index[i, "M"]) for i in ids]
        rng = random.Random(api.seed("shadow-sampling-v1", lane, SEED))
        uniforms = [[rng.random() for _ in range(SAMPLE_BATCH)] for _ in range(STEPS)]
        # Alternating execution order limits a systematic warm/cold comparison.
        order = (
            ("uniform", "costvar")
            if list(api.lanes()).index(lane) % 2 == 0
            else ("costvar", "uniform")
        )
        sampled = {}
        weights = {"F": wf, "M": wm, "initial": initial}
        for kind in order:
            value = _sampled_head(
                torch,
                binary,
                h,
                mask,
                q,
                initial,
                costs,
                uniforms,
                kind,
                dest / "ALLOCATION_CALLS157.jsonl" if kind == "costvar" else None,
            )
            weights["sample_" + kind] = value.pop("_W")
            sampled[kind] = value
        evaluation = {
            label: {s: _evaluation(torch, *data, w) for s, data in held.items()}
            for label, w in weights.items()
        }
        import numpy as np

        archive = {
            "H_train": h.numpy(),
            "mask_train": mask.numpy(),
            "target_F": p.numpy(),
            "target_M": q.numpy(),
            "teacher_cpu_costs": np.array(costs, dtype=np.float64),
            "common_uniforms": np.array(uniforms),
            **{f"W_{label}": w.numpy() for label, w in weights.items()},
        }
        for split, (hh, mm, tt) in held.items():
            archive.update(
                {
                    f"H_{split}": hh.numpy(),
                    f"mask_{split}": mm.numpy(),
                    f"reference_{split}": tt.numpy(),
                }
            )
        np.savez_compressed(dest / "HEADS157.npz", **archive)
    result = {
        "schema": "quartz_shadow157_lane/v1",
        "status": "completed",
        "lane": lane,
        "seed": SEED,
        "source": source,
        "actions": actions,
        "train_roots": ids,
        "setup_cost": setup,
        "full_batch": full,
        "sampled": sampled,
        "direct_output_checks": transport,
        "evaluation": evaluation,
        "normalization": normalization,
        "feature_source": "initial seed1575101 model, float64 hidden/ReLU; frozen augmented hidden+bias",
        "target_contract": "normalize stored float32 targets in float64; legal-only softmax; separate from primary raw fullnet",
        "teacher_native_costs_ns": costs,
        "teacher_generation_source_allin_cpu_ns": teachers["allin_cpu_ns"],
        "teacher_cost_accounting": "generation already paid once; retained source cost, never summed with selected proxy",
        "archives": {
            p.name: api.sha(p)
            for p in (dest / "HEADS157.npz", dest / "ALLOCATION_CALLS157.jsonl")
        },
        "allin_cost_through_archives": _elapsed(before),
        "torch_version": torch.__version__,
        "claims": "source-bound finite shadow training and allocation; empirical learning/cost outcomes, no generic strength guarantee",
    }
    _write(report, result)
    print("SHADOW157", lane, full["distance"], full["final_envelope"], flush=True)
    return result


def run(api):
    """Execute all 23 lanes after the primary 414-fit campaign is materialized."""
    before = _stamp()
    lane_names = list(api.lanes())
    if len(lane_names) != 23:
        raise ValueError("Origin157 shadow expects the frozen23-lane panel")
    api.guard()
    plan_hash = api.sha(api.PLAN)
    for lane in lane_names:
        fit = api.read(api.OUT / "fits" / f"{lane}.json")
        if len(fit["fits"]) != 18 or any(
            f["status"] != "completed" for f in fit["fits"]
        ):
            raise ValueError("primary fits incomplete before shadow")
        if fit["plan_sha256"] != plan_hash or any(
            f["plan_sha256"] != plan_hash for f in fit["fits"]
        ):
            raise ValueError("primary fit plan differs from current plan")
        if {(f["seed"], f["arm"]) for f in fit["fits"]} != {
            (s, l) for s in api.SEEDS for l in api.LABELS
        }:
            raise ValueError("primary fit identities incomplete or duplicated")
        teachers = api.read(api.OUT / "teachers" / f"{lane}.json")
        if teachers["plan_sha256"] != plan_hash:
            raise ValueError("primary teacher plan changed")
        if any(
            f["initial_sha256"] != api.sha(api.model(lane, SEED, "init"))
            for f in fit["fits"]
            if f["seed"] == SEED
        ):
            raise ValueError("initial model differs from the primary source-bound fits")
    binary, build = ensure_binary(api.RUN / "shadow157")
    producer = {
        p.name: api.sha(p)
        for p in (Path(__file__), Path(__file__).with_name("allocation157.rs"))
    }
    producer.update(
        binary_sha256=api.sha(binary),
        research157_sha256=api.sha(Path(api.__file__)),
        helper_sha256=api.sha(api.L.__file__),
    )
    summary_path = api.RUN / "shadow157" / "SHADOW157.json"
    if summary_path.exists():
        old = api.read(summary_path)
        if old["producer"] != producer or set(old["reports"]) != set(lane_names):
            raise ValueError("completed shadow producer or lane registry changed")
        for lane, digest in old["reports"].items():
            if api.sha(api.RUN / "shadow157" / lane / "REPORT157.json") != digest:
                raise ValueError("completed shadow receipt changed")
            run_lane(
                api, binary, lane, producer
            )  # validates current inputs and archives, without writing
        print("SHADOW157_REUSED", api.sha(summary_path), flush=True)
        return old
    rows = [run_lane(api, binary, lane, producer) for lane in lane_names]
    totals = {
        "lanes": len(rows),
        "full_batch_head_fits": 2 * len(rows),
        "sampled_head_fits": 2 * len(rows),
        "shadow_sgd_steps": 4 * STEPS * len(rows),
        "native_sampler_calls": sum(
            r["sampled"]["costvar"]["native_calls"] for r in rows
        ),
        "max_recurrence_excess": max(
            x["nominal_excess"] for r in rows for x in r["full_batch"]["trajectory"]
        ),
        "direct_argmax_certified": sum(
            v["argmax_certified_by_cumulative_bound"]
            for r in rows
            for v in r["direct_output_checks"].values()
        ),
        "training_test_ce_F_minus_M": {
            r["lane"]: r["evaluation"]["F"]["test"]["reference_ce"]
            - r["evaluation"]["M"]["test"]["reference_ce"]
            for r in rows
        },
        "sampling_test_ce_uniform_minus_costvar": {
            r["lane"]: r["evaluation"]["sample_uniform"]["test"]["reference_ce"]
            - r["evaluation"]["sample_costvar"]["test"]["reference_ce"]
            for r in rows
        },
        "sample_costvar_over_uniform_cpu": {
            r["lane"]: r["sampled"]["costvar"]["cost"]["cpu_ns"]
            / r["sampled"]["uniform"]["cost"]["cpu_ns"]
            for r in rows
        },
    }
    result = {
        "schema": "quartz_shadow157_summary/v1",
        "status": "completed",
        "producer": producer,
        "build": build,
        "totals": totals,
        "reports": {
            r["lane"]: api.sha(api.RUN / "shadow157" / r["lane"] / "REPORT157.json")
            for r in rows
        },
        "materialized_lane_cost_plus_build": _sum_costs(
            [build["cost"]] + [r["allin_cost_through_archives"] for r in rows]
        ),
        "summary_creation_invocation_cost": _elapsed(before),
        "cost_boundary": "aggregate retained lane input/setup/score/factorization/native invocation/updates/archive costs plus one build; invocation separately includes validation/receipt work; final summary write excluded",
        "selection": "fixed final48, no heldout-based fitting or stopping",
    }
    _write(summary_path, result)
    print("SHADOW157_COMPLETE", json.dumps(totals, sort_keys=True), flush=True)
    return result


def _greedy_simplex_coreset(torch, gram, budget=4):
    """At most budget atoms; convex greedy matching, no global optimum claim."""
    n = len(gram)
    target_dot = gram.mean(1)
    diag = gram.diagonal()
    first = int((diag - 2 * target_dot).argmin())
    alpha = torch.zeros(n, dtype=torch.float64)
    alpha[first] = 1.0
    rounds = []
    for _ in range(max(0, budget - 1)):
        product = gram @ alpha
        vnorm = float(alpha @ product)
        residual_dot = target_dot - product
        j = int(residual_dot.argmax())
        numerator = float(residual_dot[j] - alpha @ residual_dot)
        denominator = float(diag[j] - 2 * product[j] + vnorm)
        tol = (
            64
            * torch.finfo(torch.float64).eps
            * max(1.0, float(diag.abs().max()), abs(vnorm))
        )
        if denominator < -tol:
            raise ValueError("coreset Gram direction has negative squared norm")
        if denominator <= tol or numerator <= 0:
            break
        gamma = min(1.0, max(0.0, numerator / denominator))
        alpha = alpha * (1 - gamma)
        alpha[j] += gamma
        rounds.append({"atom": j, "gamma": gamma, "direction_norm2": denominator})
    if bool((alpha < 0).any()) or abs(float(alpha.sum()) - 1) > 1e-12:
        raise ValueError("invalid coreset convex weights")
    if int((alpha > 0).sum()) > budget:
        raise ValueError("coreset support exceeds atom budget")
    return alpha, rounds


def _coreset_trajectory(torch, h, mask, target, initial, budget=4):
    before = _stamp()
    n = len(h)
    reference = initial.clone()
    candidate = initial.clone()
    smooth = (
        float(target.sum(1).max())
        * float(torch.linalg.matrix_norm(h, ord=2)) ** 2
        / (2 * n)
    )
    rho = max(1.0, abs(1 - LR * smooth))
    envelope = 0.0
    records = []
    selection_cpu = 0
    for step in range(STEPS):
        old = float(torch.linalg.vector_norm(candidate - reference))
        ref_e, _ = _residual(torch, h, reference, mask, target)
        e, _ = _residual(torch, h, candidate, mask, target)
        select_start = _stamp()
        gram = (e @ e.T) * (h @ h.T)
        gram = (gram + gram.T) / 2
        alpha, rounds = _greedy_simplex_coreset(torch, gram, budget)
        selection_cpu += _elapsed(select_start)["cpu_ns"]
        full_gradient = e.T @ h / n
        subset_gradient = e.T @ (h * alpha[:, None])
        epsilon = float(torch.linalg.vector_norm(subset_gradient - full_gradient))
        candidate = candidate - LR * subset_gradient
        reference = reference - LR * (ref_e.T @ h / n)
        distance = float(torch.linalg.vector_norm(candidate - reference))
        step_bound = rho * old + LR * epsilon
        envelope = rho * envelope + LR * epsilon
        tol = (
            256
            * torch.finfo(torch.float64).eps
            * max(
                1.0,
                distance,
                step_bound,
                float(torch.linalg.vector_norm(reference)),
                float(torch.linalg.vector_norm(candidate)),
            )
        )
        if distance > step_bound + tol:
            raise AssertionError("coreset finite-step drift bound violated")
        _, loss = _residual(torch, h, candidate, mask, target)
        records.append(
            {
                "step": step + 1,
                "indices": (alpha > 0).nonzero().flatten().tolist(),
                "weights": alpha.tolist(),
                "greedy_rounds": rounds,
                "gradient_error": epsilon,
                "distance": distance,
                "step_bound": step_bound,
                "cumulative_bound": envelope,
                "bound_excess": distance - step_bound,
                "roundoff_check_tolerance": tol,
                "target_ce": float(loss),
            }
        )
    if not bool(torch.isfinite(candidate).all() and torch.isfinite(reference).all()):
        raise ValueError("nonfinite coreset shadow head")
    return {
        "steps": STEPS,
        "lr": LR,
        "budget": budget,
        "smoothness_bound": smooth,
        "rho": rho,
        "distance": float(torch.linalg.vector_norm(candidate - reference)),
        "final_envelope": envelope,
        "trace": records,
        "cost": _elapsed(before),
        "selection_cpu_ns": selection_cpu,
        "_reference": reference,
        "_candidate": candidate,
        "algorithm": "simplex-constrained greedy four-atom gradient matching; no exact subset optimum",
        "cost_scope": "full current gradients and Gram are computed and charged; experiment does not skip their cost",
    }


def run_coreset(api):
    """Separately identified C10 reserve, executed after the main shadow."""
    before = _stamp()
    api.guard()
    torch = api.L.torch_runtime()
    import numpy as np

    lane_names = list(api.lanes())
    if len(lane_names) != 23:
        raise ValueError("coreset reserve requires frozen23-lane panel")
    directory = api.RUN / "coreset157"
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    producer = api.sha(Path(__file__))
    summary_path = directory / "CORESET157.json"
    if summary_path.exists():
        old = api.read(summary_path)
        if old["producer_sha256"] != producer or set(old["reports"]) != set(lane_names):
            raise ValueError("completed coreset producer or lanes changed")
        for lane, digest in old["reports"].items():
            receipt = directory / lane / "REPORT157.json"
            value = api.read(receipt)
            if (
                api.sha(receipt) != digest
                or api.sha(directory / lane / "HEADS157.npz")
                != value["head_archive_sha256"]
            ):
                raise ValueError("completed coreset receipt/archive changed")
            if (
                api.sha(api.RUN / "shadow157" / lane / "HEADS157.npz")
                != value["source"]["head_archive_sha256"]
                or api.sha(api.RUN / "shadow157" / lane / "REPORT157.json")
                != value["source"]["main_shadow_receipt_sha256"]
            ):
                raise ValueError("completed coreset upstream input changed")
        print("CORESET157_REUSED", api.sha(summary_path), flush=True)
        return old
    for lane in lane_names:
        source_path = api.RUN / "shadow157" / lane / "HEADS157.npz"
        source_report = api.RUN / "shadow157" / lane / "REPORT157.json"
        upstream = api.read(source_report)
        if upstream["source"]["producer"]["shadow157.py"] != producer:
            raise ValueError(
                "shadow source changed between main study and coreset reserve"
            )
        digest = api.sha(source_path)
        if upstream["archives"]["HEADS157.npz"] != digest:
            raise ValueError("upstream shadow archive changed")
        source = {
            "head_archive_sha256": digest,
            "main_shadow_receipt_sha256": api.sha(source_report),
            "producer_sha256": producer,
            "prototype": "N157-C10-gradient-matching-drift-reserve",
        }
        dest = directory / lane
        dest.mkdir(parents=True, exist_ok=True)
        receipt = dest / "REPORT157.json"
        if receipt.exists():
            result = api.read(receipt)
            if (
                result["source"] != source
                or api.sha(dest / "HEADS157.npz") != result["head_archive_sha256"]
            ):
                raise ValueError("coreset reserve source or archive changed")
            rows.append(result)
            continue
        started = _stamp()
        with np.load(source_path, allow_pickle=False) as saved:
            h = torch.from_numpy(saved["H_train"].copy())
            mask = torch.from_numpy(saved["mask_train"].copy())
            target = torch.from_numpy(saved["target_M"].copy())
            initial = torch.from_numpy(saved["W_initial"].copy())
            with torch.no_grad():
                trajectory = _coreset_trajectory(torch, h, mask, target, initial)
                reference = trajectory.pop("_reference")
                candidate = trajectory.pop("_candidate")
                parity = float(
                    (reference - torch.from_numpy(saved["W_M"].copy())).abs().max()
                )
                if parity > 1e-12:
                    raise AssertionError(
                        "coreset reference does not reproduce main full-M head"
                    )
                evaluation = {}
                transport = {}
                for split in ("calibration", "test"):
                    hh = torch.from_numpy(saved[f"H_{split}"].copy())
                    mm = torch.from_numpy(saved[f"mask_{split}"].copy())
                    tt = torch.from_numpy(saved[f"reference_{split}"].copy())
                    evaluation[split] = {
                        label: _evaluation(torch, hh, mm, tt, w)
                        for label, w in (
                            ("full_M", reference),
                            ("coreset4_M", candidate),
                        )
                    }
                    transport[split] = _transport_checks(
                        torch,
                        hh,
                        mm,
                        reference,
                        candidate,
                        trajectory["distance"],
                        trajectory["final_envelope"],
                    )
                np.savez_compressed(
                    dest / "HEADS157.npz",
                    W_full_M=reference.numpy(),
                    W_coreset4_M=candidate.numpy(),
                )
        result = {
            "schema": "quartz_coreset157_lane/v1",
            "status": "completed",
            "lane": lane,
            "source": source,
            "trajectory": trajectory,
            "evaluation": evaluation,
            "direct_output_checks": transport,
            "reference_main_M_max_abs_difference": parity,
            "head_archive_sha256": api.sha(dest / "HEADS157.npz"),
            "allin_cost_through_archive": _elapsed(started),
            "scope": "separate normalized float64 fixed-feature prototype; no primary-model mutation or strength promotion",
        }
        _write(receipt, result)
        rows.append(result)
        print(
            "CORESET157",
            lane,
            trajectory["distance"],
            trajectory["final_envelope"],
            flush=True,
        )
    result = {
        "schema": "quartz_coreset157_summary/v1",
        "status": "completed",
        "producer_sha256": producer,
        "prototype": "N157-C10-gradient-matching-drift-reserve",
        "lanes": len(rows),
        "new_head_fits": len(rows),
        "reference_head_replays": len(rows),
        "new_head_updates": STEPS * len(rows),
        "max_step_bound_excess": max(
            t["bound_excess"] for r in rows for t in r["trajectory"]["trace"]
        ),
        "test_ce_full_minus_coreset": {
            r["lane"]: r["evaluation"]["test"]["full_M"]["reference_ce"]
            - r["evaluation"]["test"]["coreset4_M"]["reference_ce"]
            for r in rows
        },
        "reports": {
            r["lane"]: api.sha(directory / r["lane"] / "REPORT157.json") for r in rows
        },
        "materialized_lane_cost": _sum_costs(
            [r["allin_cost_through_archive"] for r in rows]
        ),
        "summary_creation_invocation_cost": _elapsed(before),
        "selection": "fixed48; no heldout selection",
    }
    _write(summary_path, result)
    print(
        "CORESET157_COMPLETE",
        json.dumps({k: v for k, v in result.items() if k != "reports"}, sort_keys=True),
        flush=True,
    )
    return result


def self_test(binary):
    """Synthetic interface check only; never entered into real-lane evidence."""
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(157)
    h = torch.randn(6, 4, dtype=torch.float64)
    mask = torch.ones((6, 5), dtype=torch.bool)
    mask[0, 0] = False
    mask[1, 4] = False
    p = torch.softmax(
        torch.randn(6, 5, dtype=torch.float64).masked_fill(~mask, float("-inf")), 1
    )
    q = 0.9 * p + 0.1 * mask / mask.sum(1, keepdim=True)
    initial = torch.randn(5, 4, dtype=torch.float64) * 0.1
    full = _full_shadow(torch, h, mask, p, q, initial)
    transport = _transport_checks(
        torch, h, mask, full["_F"], full["_M"], full["distance"], full["final_envelope"]
    )
    e, _ = _residual(torch, h, initial, mask, p)
    costs = [1.0, 2.0, 5.0, 3.0, 7.0, 4.0]
    probabilities, allocation = _allocate(torch, Path(binary), h, e, costs)
    direct = e[:, :, None] * h[:, None, :]
    actual = (
        direct
        * torch.tensor(probabilities, dtype=torch.float64).reciprocal()[:, None, None]
        / len(h)
    )
    recovered = (
        actual * torch.tensor(probabilities, dtype=torch.float64)[:, None, None]
    ).sum(0)
    error = float(torch.linalg.vector_norm(recovered - direct.mean(0)))
    assert error < 1e-12
    probability_star = allocation["output"]["p_star"]

    def true_j(probs):
        pp = torch.tensor(probs, dtype=torch.float64)
        mu = direct.mean(0)
        variance = (
            pp[:, None, None] * (direct / (len(h) * pp[:, None, None]) - mu).square()
        ).sum()
        return float(variance * (pp * torch.tensor(costs, dtype=torch.float64)).sum())

    gram_j_error = abs(true_j(probability_star) - allocation["output"]["j_star"])
    assert gram_j_error < 1e-11
    coreset = _coreset_trajectory(torch, h, mask, q, initial)
    subset_counts = [len(t["indices"]) for t in coreset["trace"]]
    assert max(subset_counts) <= 4
    return {
        "status": "synthetic_interface_verified",
        "recurrence_steps": STEPS,
        "max_nominal_recurrence_excess": max(
            t["nominal_excess"] for t in full["trajectory"]
        ),
        "gram_reconstruction_fro": allocation["gram_reconstruction_fro"],
        "importance_unbiased_error": error,
        "gram_vs_full_gradient_objective_error": gram_j_error,
        "coreset_steps": STEPS,
        "max_coreset_atoms": max(subset_counts),
        "max_coreset_bound_excess": max(t["bound_excess"] for t in coreset["trace"]),
        "transport": transport,
        "scope": "synthetic fixture, not real teacher or game evidence",
    }


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "self-test":
        print(json.dumps(self_test(sys.argv[2]), indent=2, allow_nan=False))
    elif len(sys.argv) == 2 and sys.argv[1] == "coreset":
        import research157

        run_coreset(research157)
    else:
        import research157

        run(research157)
