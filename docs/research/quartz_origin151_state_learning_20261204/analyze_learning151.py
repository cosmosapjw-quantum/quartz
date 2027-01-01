#!/usr/bin/env python3
"""Read existing Origin151 learning receipts; no fits, games, or model selection."""

from common151 import *
import argparse, collections, math, time
import numpy as np

sys.path.insert(0, str(ROOT / "scripts/p2"))
sys.path.insert(0, str(ROOT))
from learning151 import nn7_orbit_key
from quartz.game_adapters import GomokuGameAdapter
from exit_train import load_records
from nn7_151 import save


def rows(p):
    return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]


def score_summary(games):
    scores = [float(g["x_score"]) for g in games]
    by = collections.defaultdict(list)
    costs = {side: collections.Counter() for side in ("X", "Y")}
    for g in games:
        by[g["opening_id"]].append(g["x_score"])
        for side in costs:
            for k, v in g["agg"][side].items():
                costs[side][k] += v
    keys = sorted(by)
    vector = np.asarray([np.mean(by[k]) for k in keys], dtype=np.float64)
    rng = np.random.default_rng(1517501)
    boot = vector[rng.integers(0, len(vector), size=(20000, len(vector)))].mean(1)
    costs = {s: dict(v) for s, v in costs.items()}
    for s, c in costs.items():
        c["rows_per_move"] = c["rows"] / c["moves"] if c["moves"] else None
    x, y = costs["X"], costs["Y"]
    return dict(
        games=len(games),
        win=scores.count(1.0),
        draw=scores.count(0.5),
        loss=scores.count(0.0),
        score=float(np.mean(scores)),
        opening_ids=keys,
        paired_opening_score_vector=vector.tolist(),
        exploratory_cluster_percentile95=np.quantile(boot, [0.025, 0.975]).tolist(),
        bootstrap="fixed eight opening clusters; average seeded/color repeats first; exploratory finite-panel interval, not iid games",
        costs=costs,
        physical_rows_ratio=x["rows"] / y["rows"] if y["rows"] else None,
        physical_rows_per_move_ratio=x["rows_per_move"] / y["rows_per_move"]
        if y["rows_per_move"]
        else None,
        budget="both nominal cap64, adaptive C3LI may stop early; cap parity is not equal realized compute",
        cost_limit="recorded Python CPU and wall include measured move work; zero srv_cpu_ms is not evidence that server CPU cost is absent",
    )


def replay_nn7(g, training, validation):
    adapter = GomokuGameAdapter(7, 4, variant="gomoku7")
    opening = [int(x) for x in g["opening_id"].split("_")[1:]]
    for a in opening:
        assert a in adapter.legal_moves() and not adapter.is_terminal()
        adapter.apply_move(a)
    overlap = collections.Counter()
    for m in g["moves"]:
        assert not adapter.is_terminal()
        key = nn7_orbit_key(adapter._board, adapter._player)
        overlap["decision_states"] += 1
        overlap["train_orbit_collisions"] += key in training
        overlap["validation_orbit_collisions"] += key in validation
        assert m["best"] in adapter.legal_moves()
        side = "X" if ((adapter._player == 1) == bool(g["x_black"])) else "Y"
        assert m["side"] == side
        adapter.apply_move(m["best"])
    assert adapter.is_terminal()
    outcome = adapter.outcome_for_black()
    expected = 0.5 if outcome == 0 else float((outcome == 1) == bool(g["x_black"]))
    assert expected == g["x_score"]
    assert not g["protocol_failure"]
    return overlap


def nn7():
    out = RUN / "nn7"
    fits = read(out / "FITS.json")["results"]
    models = {f"{r['arm']}_{r['seed']}": r for r in fits}
    provenance = {}
    for key, r in models.items():
        assert sha(r["path"]) == r["sha256"]
        p = read(r["fit_receipt"])["provenance"]
        assert p["steps"] == 48 and p["training_examples"] == 3072
        provenance[key] = p
    aliases = []
    for seed in (1516101, 1516103):
        a = f"C3LI_rows_{seed}"
        b = f"C3LI_balanced_{seed}"
        assert provenance[a]["init_state_sha"] == provenance[b]["init_state_sha"]
        assert provenance[a]["final_state_sha"] == provenance[b]["final_state_sha"]
        assert provenance[a]["fit_rows_sha"] == provenance[b]["fit_rows_sha"]
        aliases.append([a, b])
    training = set()
    validation = set()
    for teacher in ("A1", "C3LI"):
        tr, _ = load_records([out / f"matched_{teacher}_train.jsonl"])
        va, _ = load_records([out / f"teacher_{teacher}_validation.jsonl"])
        training |= {nn7_orbit_key(r["board"], r["player"]) for r in tr}
        validation |= {nn7_orbit_key(r["board"], r["player"]) for r in va}
    groups = collections.defaultdict(list)
    allgames = []
    replay = collections.Counter()
    for job in read(out / "POST_JOBS.json"):
        games = rows(out / (job["id"] + ".jsonl"))
        assert len(games) == 16
        for g in games:
            for key in ("xm", "ym"):
                assert g["model_hashes"][key] == models[g[key]]["sha256"]
            assert g["binary_sha"] == sha(RUN / "mcts_demo151")
            replay.update(replay_nn7(g, training, validation))
        groups[job["id"]] = games
        allgames.extend(games)
    teacher = [g for g in allgames if g["contrast"] == "teacher"]
    sampler = [g for g in allgames if g["contrast"] == "sampler"]
    controller = [g for g in allgames if g["contrast"] == "controller"]
    unique = [g for g in controller if "balanced" not in g["xm"]]
    result = dict(
        schema="quartz_origin151_nn7_analysis_v1",
        models=6,
        steps_per_fit=48,
        examples_per_fit=3072,
        model_tensor_alias_pairs=aliases,
        distinct_tensor_models=4,
        actual_teacher_games=read(out / "TEACHERS.json")["actual_games"],
        actual_post_games=len(allgames),
        natural_terminal_games=len(allgames),
        actual_post_replay=dict(replay),
        post_model_sha_verified=True,
        union_train_validation_orbit_overlap=len(training & validation),
        data_counts=read(out / "PRE_FIT_DATA_COUNTS.json"),
        learning_teacher=score_summary(teacher),
        learning_sampler_identity=score_summary(sampler),
        controller_raw_with_alias_repeats=score_summary(controller),
        controller_distinct_checkpoints=score_summary(unique),
        per_job={k: score_summary(v) for k, v in groups.items()},
        checkpoint_summaries={
            k: dict(
                initial_sha=p["init_state_sha"],
                tensor_sha=p["final_state_sha"],
                sampler=p["aggregation"],
                last_step=p["log"][-1],
                train_cpu_seconds=p["train_cpu_seconds"],
                train_wall_seconds=p["train_wall_seconds"],
                validation_caveat="each teacher has its own disjoint validation trajectories/targets; cross-teacher loss values are not a common-test estimate",
            )
            for k, p in provenance.items()
        },
        conclusions=dict(
            teacher_learning="no demonstrated positive benefit on the frozen eight-opening panel",
            sampler="exact tensor identity control; no effective weighting mutation and no strength credit",
            controller="finite same-checkpoint adaptive-search benefit; checkpoint aliases removed from strength count",
            generality="NN7 only; six actual fits, four distinct tensor states, two optimizer seeds, eight shared opening clusters",
        ),
        sources={
            str(p): sha(p)
            for p in (
                out / "PLAN.json",
                out / "FITS.json",
                out / "POST_RESULTS.json",
                out / "FITS_EXEC.json",
                out / "POST_EXEC.json",
                out / "PRE_FIT_DATA_COUNTS.json",
            )
        },
    )
    save(out / "ANALYSIS151.json", result)
    print(
        "NN7_ANALYSIS",
        json.dumps(
            {
                k: result[k]
                for k in (
                    "actual_post_games",
                    "actual_post_replay",
                    "union_train_validation_orbit_overlap",
                )
            }
        ),
        flush=True,
    )
    return result


def native():
    out = RUN / "native"
    tr = read(out / "TRAIN151.json")
    arena = read(out / "ARENA151.json")
    assert tr["actual_fits"] == 138 and arena["completed_games"] == 552
    stats = collections.defaultdict(collections.Counter)
    lane_stats = {}
    aliases = []
    guards = collections.Counter()
    for lane, z in tr["lanes"].items():
        lane_stats[lane] = dict(
            root_rows=z["fit_roots"],
            inner_rows=z["inner_roots"],
            aux_rows=z["usable_aux"],
            lambda_aux=z["lambda_aux"],
            rb_root=z["rb_root"],
            rb_S5R=z["rb_s5"],
            seeds={},
        )
        for seed, group in z["seeds"].items():
            aliases.extend(
                dict(lane=lane, seed=int(seed), arms=p) for p in group["aliases"]
            )
            lane_stats[lane]["seeds"][seed] = {}
            for arm, fit in group["fits"].items():
                model = out / "models" / lane / seed / (arm + ".bin")
                assert sha(model) == fit["model_sha"]
                stats[arm].update(
                    dict(
                        fits=1,
                        train_cpu_ns=fit["train_cpu_ns"],
                        train_wall_ns=fit["train_wall_ns"],
                        forward_rows=fit["total_physical_forward_rows"],
                        update_rows=fit["training_update_forward_rows"],
                        diagnostic_rows=fit["diagnostic_forward_rows"],
                    )
                )
                lane_stats[lane]["seeds"][seed][arm] = dict(
                    model_sha=fit["model_sha"],
                    root_final=fit["curve"][-1]["fit_root"],
                    inner=fit["inner_fixed_diagnostic"],
                )
                if arm == "LC151":
                    for s in fit["step_receipts"]:
                        guards["steps"] += 1
                        guards["empty_aux_steps"] += s["empty_aux_fallback"]
                        if s["empty_aux_fallback"]:
                            continue
                        guards["nonempty_steps"] += 1
                        guards["correction_accepted"] += s["correction_scale"] > 0
                        guards["root_backtracked"] += s["root_scale"] < 1
                        guards["root_frozen"] += s["root_scale"] == 0
                        guards["projection_conflicts"] += s["projection"]["raw_dot"] < 0
                        guards["norm_capped"] += s["projection"]["norm_scale"] < 1
                        guards["root_trial_evaluations"] += sum(
                            not q.get("reused", False) for q in s["root_trials"]
                        )
                        guards["correction_trial_evaluations"] += sum(
                            not q.get("reused", False) for q in s["correction_trials"]
                        )
                        guards["finite_guard_violations"] += (
                            s["actual_root_loss"]
                            > s["baseline_root_loss"] + s["tolerance"]
                        )
    result = dict(
        schema="quartz_origin151_native_analysis_v1",
        actual_fits=138,
        actual_games=552,
        root_rows=sum(z["fit_roots"] for z in tr["lanes"].values()),
        usable_aux_rows=sum(z["usable_aux"] for z in tr["lanes"].values()),
        alias_pairs=aliases,
        training_costs={k: dict(v) for k, v in stats.items()},
        guard_summary=dict(guards),
        lanes=lane_stats,
        nonalias_outcomes=arena["nonalias_outcomes"],
        alias_outcomes=arena["alias_outcomes"],
        certificate_scope=read(out / "CERT_SCOPE_ANALYSIS.json")["counts"],
        caveats=[
            "fixed final models and tiny shared two-opening native panels",
            "current-theta finite training-root guard is not a held-out or game-strength guarantee",
            "S5R and LC151 share exactly the same revised verified optimal-action support",
            "Go19 empty-aux model aliases are controls, not independent candidate evidence",
            "censored games remain missing terminal outcomes",
        ],
        sources={
            str(p): sha(p)
            for p in (
                out / "TRAIN151.json",
                out / "ARENA151.json",
                out / "EXEC151.json",
                out / "CERTIFICATES.json",
                out / "CERT_SCOPE_ANALYSIS.json",
            )
        },
    )
    save(out / "ANALYSIS151.json", result)
    print(
        "NATIVE_ANALYSIS",
        json.dumps(
            dict(
                guard_summary=dict(guards),
                nonalias_outcomes=arena["nonalias_outcomes"],
                alias_outcomes=arena["alias_outcomes"],
            )
        ),
        flush=True,
    )
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("nn7", "native", "all"))
    a = p.parse_args()
    if a.phase in ("nn7", "all"):
        nn7()
    if a.phase in ("native", "all"):
        native()


if __name__ == "__main__":
    main()
