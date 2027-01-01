#!/usr/bin/env python3
"""Independent read-only Origin154 reconciliation; never imports research/scorer.

Outputs are reviewer-owned artifacts. No search, training, model modification,
or external engine invocation is performed.
"""

from pathlib import Path
import argparse, collections, hashlib, itertools, json, math, os, struct, time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

ROOT = Path("/home/cosmosapjw/quantum/research/quartz_origin154_cpu_memory_20261205")
D = ROOT / "docs/research/quartz_origin154_cpu_memory_20261205"
RUN = ROOT.parent / "quartz_origin154_cpu_memory_run_20261205"
PRUN = ROOT.parent / "quartz_origin153_demand_memory_run_20261204"


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def family(lane):
    if lane.startswith("chess"):
        return "chess"
    if lane.startswith("gomoku") or lane == "rapfi15":
        return "gomoku"
    if lane.startswith("go"):
        return "go"
    return {"tictactoe": "tictactoe", "gravity_connect4": "connect4", "hex5": "hex"}[
        lane
    ]


def avg(values):
    values = list(values)
    return math.fsum(values) / len(values)


def macro(rows):
    by_lane = collections.defaultdict(list)
    for lane, value in rows:
        by_lane[lane].append(value)
    lanes = {lane: avg(v) for lane, v in by_lane.items()}
    families = {
        f: avg(v for l, v in lanes.items() if family(l) == f)
        for f in set(map(family, lanes))
    }
    assert len(families) == 6
    return avg(families.values()), families


def close(a, b, tol=1e-11):
    assert math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol, (a, b, tol)


def bounds(rows):
    n = len(rows)
    w = sum(x["candidate_outcome"] == 1 for x in rows)
    l = sum(x["candidate_outcome"] == -1 for x in rows)
    d = sum(x["candidate_outcome"] == 0 for x in rows)
    u = n - w - l - d
    return dict(
        N=n,
        W=w,
        L=l,
        D=d,
        unknown=u,
        completion_interval=[(w - l - u) / n, (w - l + u) / n] if n else [-1.0, 1.0],
    )


def state_keys(state):
    full = canonical({"config": state["config"], "history": state["history"]})
    features = struct.pack("<256f", *state["x256"])
    semantic = None
    if state["lane"] == "tictactoe":
        board = [0] * 9
        for i, move in enumerate(state["history"]):
            assert 0 <= move < 9 and board[move] == 0
            board[move] = 1 if i % 2 == 0 else -1
        semantic = canonical({"board": board, "player": state["current_player"]})
    return {
        k: hashlib.sha256(v).hexdigest() if v is not None else None
        for k, v in [("full", full), ("feature", features), ("semantic", semantic)]
    }


def independent_forward(path, rows):
    import numpy as np

    raw = path.read_bytes()
    assert raw[:8] == b"QZ139MLP"
    dim, hidden, actions = struct.unpack("<III", raw[8:20])
    assert (dim, hidden) == (256, 32)
    flat = np.frombuffer(raw[20:], dtype="<f4").astype(np.float64)
    offset = 0

    def take(shape):
        nonlocal offset
        n = math.prod(shape)
        result = flat[offset : offset + n].reshape(shape)
        offset += n
        return result

    w1, b1, wp, bp, wv, bv = [
        take(s) for s in [(32, 256), (32,), (actions, 32), (actions,), (1, 32), (1,)]
    ]
    assert offset == len(flat) and np.isfinite(flat).all()
    x = np.array([r["target"]["x"] for r in rows])
    h = np.maximum(x @ w1.T + b1, 0.0)
    z = h @ wp.T + bp
    values = np.tanh(h @ wv.T + bv)[:, 0]
    losses = []
    ces = []
    mses = []
    hinges = []
    regrets = []
    coverages = []
    floors = []
    near_tie = []
    for j, row in enumerate(rows):
        target = row["target"]
        proxy = row["proxy"]
        cls = sorted(map(int, proxy["class_min"]))
        logits = z[j, cls]
        lp = logits - max(logits)
        lp -= math.log(float(np.exp(lp).sum()))
        mass = collections.defaultdict(float)
        for k, v in zip(target["legal"], target["policy"]):
            mass[k] += v
        ce = -sum(mass[k] * lp[i] for i, k in enumerate(cls))
        mse = (values[j] - target["value"]) ** 2
        best = [k for k in cls if proxy["class_min"][str(k)] == proxy["vstar"]]
        zbest = max(z[j, k] for k in best)
        hinge = max(
            proxy["vstar"] - proxy["class_min"][str(k)] + z[j, k] - zbest for k in cls
        )
        chosen = cls[int(logits.argmax())]
        regret = proxy["qstar"] - proxy["class_min"][str(chosen)]
        assert regret <= proxy["alias_floor"] + hinge + 1e-12
        ces.append(ce)
        mses.append(mse)
        losses.append(ce + mse)
        hinges.append(hinge)
        regrets.append(regret)
        coverages.append(proxy["visited_fraction"])
        floors.append(proxy["alias_floor"])
        sorted_z = sorted(logits, reverse=True)
        near_tie.append(len(sorted_z) > 1 and sorted_z[0] - sorted_z[1] <= 1e-5)
    return dict(
        loss=avg(losses),
        ce=avg(ces),
        mse=avg(mses),
        hinge_excess=avg(hinges),
        alias_floor=avg(floors),
        raw_class_worst_member_proxy_regret=avg(regrets),
        reference_visited_fraction=avg(coverages),
        near_tie_rows=sum(near_tie),
    )


def audit_credits(h, summary, comparisons, learning, game_bounds):
    empirical = sorted(
        [(key, e) for key, e in h["evidence"].items() if e["kind"] == "empirical"],
        key=lambda row: row[1]["empirical_sequence"],
    )
    if not empirical:
        return {
            "status": "not_applied",
            "events": 0,
            "components": len(h["components"]),
        }
    assert len(empirical) == 12
    before = read(D / "harness_snapshots/C08_before_empirical.json")
    priorities = {k: v["log_priority"] for k, v in before["candidates"].items()}
    p = read(D / "PLAN154.json")
    seen = {}
    events = []
    routes = {"M/F": "N154-R03", "G/F": "N154-R05", "D/G": "N154-R04"}
    for seq, (eid, e) in enumerate(empirical, 1):
        c = e["context"]
        contrast = c["comparison"]
        kind = c["kind"]
        assert e["empirical_sequence"] == seq and e["candidate"] == routes[contrast]
        assert c["plan_sha256"] == sha(D / "PLAN154.json")
        for k in ["binary_sha256", "panel_sha256", "scoring_sha256"]:
            assert c[k] == p[k]
        if kind == "cost":
            resource = c["resource_estimand"].split(":")[0]
            expected = -macro(comparisons[resource, contrast])[0]
            assert len(e["raw_id_sha_map"]) == 736
        elif kind == "learning":
            assert c["resource_estimand"] == "heldout_common_reference_CE_plus_MSE"
            expected = macro(learning[contrast])[0]
            assert len(e["raw_id_sha_map"]) == 92
        else:
            assert kind == "strength"
            game_kind = c["resource_estimand"].split(":")[0].removeprefix("native_")
            lo, hi = game_bounds[game_kind + " " + contrast]["family_macro_interval"]
            expected = lo if lo > 0 else hi if hi < 0 else 0.0
        expected = max(-1.0, min(1.0, expected))
        close(expected, e["score"])
        before_value = priorities[e["candidate"]]
        close(e["log_priority_before"], before_value)
        after = max(-4.0, min(4.0, before_value + expected))
        close(e["log_priority_after"], after)
        priorities[e["candidate"]] = after
        artifact = ROOT / e["artifact"]
        assert sha(artifact) == e["artifact_sha256"]
        ck = hashlib.sha256(canonical(c)).hexdigest()
        for raw_id, digest in e["raw_id_sha_map"].items():
            if kind == "cost":
                path = RUN / "cost154" / f"{raw_id}.json"
            elif kind == "learning":
                prefix, lane, sd, label = raw_id.split(":")
                assert prefix == "fit"
                path = RUN / "learning154/models" / lane / sd / (label + ".fit.json")
            else:
                path = RUN / "learning154/games" / f"{raw_id}.json"
            assert sha(path) == digest
            key = ck + ":" + raw_id
            assert key not in seen
            seen[key] = eid
        events.append(
            dict(
                sequence=seq,
                candidate=e["candidate"],
                kind=kind,
                comparison=contrast,
                score=expected,
                raw_components=len(e["raw_id_sha_map"]),
            )
        )
    assert seen == h["components"] and len(seen) == 3588
    for key, value in priorities.items():
        close(h["candidates"][key]["log_priority"], value)
    for key, c in h["candidates"].items():
        if key not in priorities:
            close(c["log_priority"], c["initial_log_priority"])
    return {
        "status": "implementation_verified",
        "events": 12,
        "components": len(seen),
        "rows": events,
        "scope": "Exact frozen score replay and exploratory priority/softmax accounting; shared baselines are not independent trials.",
    }


def audit(windows):
    begin = time.monotonic()
    p = read(D / "PLAN154.json")
    ps = sha(D / "PLAN154.json")
    suffix = "WINDOW0" if windows == 1 else "ALL"
    summary = read(D / f"RESULTS154_{suffix}.json")
    identities = {
        "binary_sha256": RUN / "mcts_demo154",
        "driver_sha256": D / "research154.py",
        "helper_sha256": ROOT
        / "docs/research/quartz_origin152_adaptive_memory_20261204/learning152.py",
        "gate_driver_sha256": D / "gate154.py",
        "gate_sha256": RUN / "gate154/GATE154.json",
        "panel_sha256": RUN / "learning154/PANEL154.json",
        "calibration_sha256": RUN / "budget154/CALIBRATION154.json",
        "contract_sha256": D / "EXECUTION_CONTRACT154.json",
        "scoring_sha256": D / "NUMERICS154.md",
        "frozen_models_manifest_sha256": D / "FROZEN_MODELS154.json",
    }
    for key, path in identities.items():
        assert sha(path) == p[key], key
    panel = read(RUN / "learning154/PANEL154.json")
    old = read(PRUN / "learning153/PANEL153.json")
    rootmaps = {}
    panel_count = 0
    for lane in p["lanes"]:
        seen = {k: set() for k in ("full", "feature", "semantic")}
        for group in old["lanes"][lane]["splits"].values():
            for root in group:
                for k, v in state_keys(root["state"]).items():
                    if v is not None:
                        seen[k].add(v)
        rootmaps[lane] = {}
        for split, count in [
            ("train", 32),
            ("calibration", 8),
            ("test", 8),
            ("play", 2),
        ]:
            rows = panel["lanes"][lane]["splits"][split]
            assert len(rows) == count
            for row in rows:
                assert not row["state"]["terminal"] and row["keys"] == state_keys(
                    row["state"]
                )
                for key, value in row["keys"].items():
                    if value is not None:
                        assert value not in seen[key]
                        seen[key].add(value)
                rootmaps[lane][row["id"]] = row
                panel_count += 1
    cost = {}
    raw_cost = {}
    fixed = 0
    comparisons = collections.defaultdict(list)
    contexts = ["repeat_root", "forward_descendant", "trained_epoch", "repeat8"]
    for w, lane, ctx, cap, resource, arm in itertools.product(
        range(windows),
        p["lanes"],
        contexts,
        [16, 32],
        ["fixed_logical", "cpu"],
        ["F", "M", "G", "Z"],
    ):
        ident = f"w{w}-{lane}-{ctx}-{cap}-{resource}-{arm}"
        path = RUN / "cost154" / f"{ident}.json"
        r = read(path)
        raw_cost[ident] = sha(path)
        assert summary["raw_cost_sha256"][ident] == raw_cost[ident]
        assert r["plan_sha256"] == ps and r["binary_sha256"] == p["binary_sha256"]
        assert (
            r["status"] == "completed"
            and r["failure"] is None
            and r["native_process"]["exit_code"] == 0
        )
        assert (
            r["allin_cpu_ns"] == r["native_process"]["cpu_ns"] + r["client_cpu_ns"] > 0
        )
        close(
            r["native_process"]["cpu_ns"] / 1e9,
            r["native_process"]["user_cpu_s"] + r["native_process"]["system_cpu_s"],
            2e-9,
        )
        assert len(r["queries"]) == (8 if ctx == "repeat8" else 2)
        assert r["physical_calls"] == sum(q["evaluator_calls"] for q in r["queries"])
        assert r["logical_iterations"] == sum(q["iterations"] for q in r["queries"])
        for q in r["queries"]:
            assert q["root_visits"] == q["iterations"] == q["work_tokens_used"]
            assert (
                q["physical_budget_used"]
                == q["evaluator_calls"]
                == q["root_evaluator_calls"] + q["iteration_evaluator_calls"]
            )
            assert (
                q["memory"]["stale_evaluator_hits"]
                == q["memory"]["historical_visits_imported"]
                == 0
            )
            assert q["cpu_threshold_overrun_ns"] == max(
                0, q["cpu_used_at_stop_ns"] - q["cpu_budget_ns"]
            )
            if arm in ["G", "Z"]:
                assert q["gate_decision"]["gate_sha256"] == p["gate_sha256"]
                assert q["gate_decision"]["client_cpu_ns"] > 0
                if arm == "Z":
                    assert not q["gate_decision"]["memory_admit"]
        cost[w, lane, ctx, cap, resource, arm] = r
    for w, lane, ctx, cap, resource in itertools.product(
        range(windows), p["lanes"], contexts, [16, 32], ["fixed_logical", "cpu"]
    ):
        for a, b in [("M", "F"), ("G", "F"), ("Z", "F"), ("G", "M")]:
            aa, bb = (
                cost[w, lane, ctx, cap, resource, a],
                cost[w, lane, ctx, cap, resource, b],
            )
            if resource == "fixed_logical":
                for x, y in zip(aa["queries"], bb["queries"]):
                    assert (x["policy"], x["chosen"], x["root_value"]) == (
                        y["policy"],
                        y["chosen"],
                        y["root_value"],
                    )
                fixed += 1
            comparisons[resource, a + "/" + b].append(
                (lane, math.log2(aa["allin_cpu_ns"] / bb["allin_cpu_ns"]))
            )
    cpu = {}
    for (resource, contrast), rows in comparisons.items():
        m, f = macro(rows)
        reported = summary["cost"][resource][contrast]
        close(m, reported["macro"])
        close(2**m, reported["macro_cpu_geomean_ratio"])
        for name, value in f.items():
            close(value, reported["families"][name])
        cpu[resource + " " + contrast] = 2**m
    fits = {}
    teacher_count = warmups = references = 0
    independent_max = collections.defaultdict(float)
    independent_regret_disagreements = []
    learning = collections.defaultdict(list)
    model_aliases = []
    typed_alias_reference_rows = 0
    visited = []
    for lane in p["lanes"]:
        tp = RUN / "learning154/teachers" / f"{lane}.json"
        t = read(tp)
        assert t["plan_sha256"] == ps
        queries = t["queries"]
        assert len(queries) == 144
        teacher_count += len(queries)
        refs = {q["root_id"]: q for q in queries if q["arm"] == "reference"}
        assert len(refs) == 48
        for q in queries:
            root = rootmaps[lane][q["root_id"]]
            target = q["target"]
            assert root["split"] == q["split"] and target["x"] == root["state"]["x256"]
            assert target["typed_legal"] == root["state"]["legal"] and target[
                "legal"
            ] == [a["policy_idx"] for a in target["typed_legal"]]
            close(sum(target["policy"]), 1.0, 2e-5)
            if q["arm"] == "reference":
                references += 1
                assert q["search"]["iterations"] == 128
                proxy = q["proxy"]
                scores = q["search"]["root_action_scores"]
                classes = collections.defaultdict(list)
                assert len(scores) == len(target["typed_legal"])
                for row, score, action in zip(
                    proxy["typed"], scores, target["typed_legal"]
                ):
                    assert (
                        (row["move_id"], row["policy_idx"])
                        == (score["move_id"], score["policy_idx"])
                        == (action["move_id"], action["policy_idx"])
                    )
                    expected = (
                        score["q"] if score["visits"] else q["search"]["root_value"]
                    )
                    assert row["qhat"] == expected and row["imputed"] == (
                        score["visits"] == 0
                    )
                    classes[row["policy_idx"]].append(expected)
                v = {str(k): min(vals) for k, vals in classes.items()}
                assert proxy["class_min"] == v
                close(proxy["vstar"], max(v.values()))
                close(proxy["qstar"], max(row["qhat"] for row in proxy["typed"]))
                close(proxy["alias_floor"], proxy["qstar"] - proxy["vstar"])
                assert proxy["uniform_true_score_error_bound"] is None
                visited.append((lane, proxy["visited_fraction"]))
                typed_alias_reference_rows += len(classes) < len(scores)
            else:
                assert (
                    q["split"] == "train"
                    and q["arm"] in ["F", "M", "G"]
                    and len(q["warmups"]) == 2
                )
                warmups += 2
        for sd in p["seeds"]:
            folder = RUN / "learning154/models" / lane / str(sd)
            initial = sha(folder / "init.bin")
            for label in p["student_labels"]:
                fp = folder / (label + ".fit.json")
                fit = read(fp)
                mp = folder / (label + ".bin")
                assert (
                    fit["status"] == "completed"
                    and fit["plan_sha256"] == ps
                    and fit["teacher_sha256"] == sha(tp)
                )
                assert (
                    fit["initial_sha256"] == initial
                    and fit["final_sha256"] == sha(mp)
                    and initial != sha(mp)
                )
                assert (
                    fit["updates"]
                    == fit["backward_passes"]
                    == fit["optimizer_updates"]
                    == 48
                )
                assert (
                    fit["changed_parameters"] > 0
                    and fit["parameter_delta_l2"] > 0
                    and len(fit["step_receipts"]) == 48
                )
                assert fit["gap_lambda"] == (0.25 if label == "D" else 0.0)
                assert fit["lr"] == 0.08 and fit["selection"] == "fixed_final_update"
                assert all(
                    s["backward_passes"] == s["optimizer_updates"] == 1
                    and math.isfinite(s["gradient_l2"])
                    for s in fit["step_receipts"]
                )
                assert (
                    fit["inference"]["value_abs_error"] <= 2e-5
                    and fit["inference"]["policy_max_abs_error"] <= 2e-5
                )
                for split in ["calibration", "test"]:
                    rows = [
                        refs[r["id"]] for r in panel["lanes"][lane]["splits"][split]
                    ]
                    independent = independent_forward(mp, rows)
                    published = fit["heldout_reference"][split]
                    for metric in [
                        "loss",
                        "ce",
                        "mse",
                        "hinge_excess",
                        "alias_floor",
                        "reference_visited_fraction",
                    ]:
                        delta = abs(independent[metric] - published[metric])
                        independent_max[metric] = max(independent_max[metric], delta)
                        assert delta < 1e-4, (lane, sd, label, split, metric, delta)
                    delta = abs(
                        independent["raw_class_worst_member_proxy_regret"]
                        - published["raw_class_worst_member_proxy_regret"]
                    )
                    if delta > 1e-9:
                        independent_regret_disagreements.append(
                            dict(
                                lane=lane,
                                seed=sd,
                                label=label,
                                split=split,
                                delta=delta,
                                near_tie_rows=independent["near_tie_rows"],
                            )
                        )
                fits[lane, sd, label] = fit
            for a, b in [("M", "F"), ("G", "F"), ("D", "G")]:
                aa, bb = fits[lane, sd, a], fits[lane, sd, b]
                if aa["final_sha256"] == bb["final_sha256"]:
                    model_aliases.append(dict(lane=lane, seed=sd, contrast=a + "/" + b))
                learning[a + "/" + b].append(
                    (
                        lane,
                        bb["heldout_reference"]["test"]["loss"]
                        - aa["heldout_reference"]["test"]["loss"],
                    )
                )
    for contrast, rows in learning.items():
        close(
            macro(rows)[0],
            summary["training"]["comparisons"][contrast]["base_CE_MSE_improvement"][
                "macro"
            ],
        )
    game_groups = collections.defaultdict(list)
    raw_games = {}
    counts = collections.Counter()
    game_total = 0
    for lane in p["lanes"]:
        for kind, contrasts, seeds in [
            ("search", ["M/F", "G/F"], [0]),
            ("weight", ["M/F", "G/F", "D/G"], p["seeds"]),
        ]:
            for contrast, sd, side in itertools.product(contrasts, seeds, [1, -1]):
                name = f"{kind}-{contrast.replace('/', '')}-{lane}-{sd}-{side}"
                gp = RUN / "learning154/games" / f"{name}.json"
                g = read(gp)
                assert (
                    g["id"] == name
                    and g["plan_sha256"] == ps
                    and g["status"] != "running"
                )
                assert g["spec"]["opening"] == panel["lanes"][lane]["splits"]["play"][0]
                assert g["native_process"]["exit_code"] == 0 and g["native_exit_valid"]
                raw_games[name] = sha(gp)
                assert summary["raw_game_sha256"][name] == raw_games[name]
                ids = g["model_identities"]
                alias = kind == "weight" and ids["1"]["sha256"] == ids["-1"]["sha256"]
                assert g["alias_null_control"] == alias and g[
                    "strength_credit_eligible"
                ] == (not alias)
                if g["candidate_outcome"] is not None:
                    assert g["status"] == "completed" and g["last_state"]["terminal"]
                    assert (
                        g["candidate_outcome"]
                        == g["last_state"]["outcome_first"] * side
                    )
                elif g["status"] == "censored":
                    assert not g["last_state"]["terminal"]
                for move in g["moves"]:
                    q = move["search"]
                    chosen = q["chosen"]
                    assert (chosen["move_id"], chosen["policy_idx"]) in [
                        (a["move_id"], a["policy_idx"]) for a in q["policy"]
                    ]
                counts[g["status"]] += 1
                game_groups[kind, contrast].append(g)
                game_total += 1
    bounds_report = {}
    for (kind, contrast), games in game_groups.items():
        eligible = [g for g in games if g["strength_credit_eligible"]]
        r = summary["native_games"][kind][contrast]
        assert bounds(games) == r["all"] and bounds(eligible) == r["eligible"]
        families = {
            f: bounds([g for g in eligible if family(g["spec"]["lane"]) == f])
            for f in p["families"]
        }
        assert families == r["families"]
        interval = [
            avg(f["completion_interval"][i] for f in families.values()) for i in [0, 1]
        ]
        for a, b in zip(interval, r["macro_completion_interval"]):
            close(a, b)
        bounds_report[kind + " " + contrast] = {
            "all": bounds(games),
            "eligible": bounds(eligible),
            "family_macro_interval": interval,
        }
    h = read(D / "MATHHARNESS154.json")
    bank = h["candidates"]
    maxp = max(c["log_priority"] for c in bank.values())
    z = math.fsum(math.exp(c["log_priority"] - maxp) for c in bank.values())
    for c in bank.values():
        close(
            c["proposal_weight"],
            0.8 * math.exp(c["log_priority"] - maxp) / z + 0.2 / len(bank),
        )
    credit_audit = audit_credits(h, summary, comparisons, learning, bounds_report)
    out = {
        "schema": "origin154_independent_evidence_review/v1",
        "status": "implementation_verified",
        "windows": windows,
        "plan_sha256": ps,
        "analyzer_sha256": sha(D / "analyze154.py"),
        "reviewer_script_sha256": sha(__file__),
        "reviewed_result_sha256": sha(D / f"RESULTS154_{suffix}.json"),
        "panel_roots": panel_count,
        "cost_cells": len(cost),
        "fixed_logical_equal_contrasts": fixed,
        "cpu_geomean_ratios": cpu,
        "teacher_target_and_reference_records": teacher_count,
        "charged_warmup_queries": warmups,
        "reference_rows": references,
        "reference_rows_with_typed_aliases": typed_alias_reference_rows,
        "reference_coverage_family_macro": macro(visited)[0],
        "fits": len(fits),
        "student_optimizer_updates": len(fits) * 48,
        "actual_model_pair_aliases": model_aliases,
        "float64_independent_saved_model_metric_max_abs_errors": dict(independent_max),
        "float64_argmax_proxy_regret_disagreements": independent_regret_disagreements,
        "test_base_loss_improvements": {k: macro(v)[0] for k, v in learning.items()},
        "native_games": game_total,
        "native_status_counts": dict(counts),
        "game_bounds": bounds_report,
        "harness_candidates": len(bank),
        "harness_sha256_at_review": sha(D / "MATHHARNESS154.json"),
        "harness_empirical_components": len(h["components"]),
        "harness_empirical_credit_audit": credit_audit,
        "elapsed_seconds": time.monotonic() - begin,
        "scope": "Independent stdlib raw reconciliation plus NumPy float64 saved-model forward; no scientific campaign rerun, training, game execution, or confidence claim.",
    }
    path = D / f"EVIDENCE_REVIEW154_{suffix}.json"
    path.write_text(json.dumps(out, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(
        json.dumps(
            {k: v for k, v in out.items() if k not in ["game_bounds"]}, sort_keys=True
        ),
        flush=True,
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--windows", type=int, choices=[1, 2], default=1)
    audit(a.parse_args().windows)
