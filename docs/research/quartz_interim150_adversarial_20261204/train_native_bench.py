#!/usr/bin/env python3
"""Interim150 benchmark-only reuse of frozen Origin150 learning recipes.

No learner, search algorithm, controller, training target or hyperparameter is
introduced here. Fresh optimizer seeds measure the old recipes on the old data.
Native arena opening panels are compiled historical panels, not fresh states.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict

OLD = Path(
    "/home/cosmosapjw/quantum/research/quartz_origin150_direct_decision_20261204"
)
OLD_DOC = OLD / "docs/research/quartz_origin150_direct_decision_20261204"
OLD_RUN = OLD.parent / "quartz_origin150_direct_decision_run_20261204"
ROOT = Path(__file__).resolve().parents[3]
OUT = OLD.parent / "quartz_interim150_adversarial_run_20261204" / "native"
BIN = OLD_RUN / "mcts_demo150"
BINARY_SHA = "c44dc7e09d56d935e0bef5269f81e0e29daa46cd98a7cc3342ba605ef51d271a"
BASE_SHA = "7730cae3b7e15756ede88cab3986d4306997f013"
ARMS = ("B", "S5", "BA", "EA", "XA")
SEEDS = (15171, 15181)
PAIRS = (("S5vsB", "B", "S5"), ("XAvsEA", "EA", "XA"))
CLIS = ("hetero149", "hetero150")
CONTRACT = {
    "scope": "benchmark_only_frozen_recipes_no_selection_or_development",
    "optimizer_seeds": SEEDS,
    "arms": ARMS,
    "epochs": 48,
    "sgd_lr": 0.08,
    "adam_lr": 0.01,
    "aux_beta": 0.5,
    "same_initialization_within_lane_seed": True,
    "expected_lanes": 23,
    "expected_fits": 230,
    "expected_arena_invocations": 184,
    "expected_games": 736,
    "native_search_arm_both_sides": "B",
    "native_cap_both_sides": 16,
    "compiled_panels": {
        "hetero149": [1494000, 1494001],
        "hetero150": [1504000, 1504001],
    },
    "max_extra_plies": 96,
    "censored_is_draw": False,
    "workers_max": 3,
    "arena_timeout_seconds": 120,
    "interpretation": "S5 transfer stress vs B; same-state exact-vs-raw value XA vs EA. Historical fixed openings replay, not new independent roots.",
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def ensure_same(path, obj):
    path = Path(path)
    if path.exists():
        assert read(path) == json.loads(json.dumps(obj)), path
    else:
        save(path, obj)


def load_recipes():
    # Imports only existing code; none of its train()/validate()/main() functions
    # runs. Existing checkpoint module mkdir calls find pre-existing old folders.
    sys.path.insert(0, str(OLD_DOC))
    import train150 as t
    import torch

    torch.set_num_threads(1)
    # Existing frozen recipe imports may already configure the one-shot setting.
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    assert torch.get_num_interop_threads() == 1
    torch.use_deterministic_algorithms(True)
    assert t.P["epochs"] == 48 and t.P["lr"] == 0.08
    assert t.P["adam_lr"] == 0.01 and t.P["aux_beta"] == 0.5
    assert len(t.P["lanes"]) == 23
    return t, torch


def freeze_inputs(t):
    paths = {BIN, Path(__file__).resolve(), OLD_DOC / "PLAN150.json"}
    for mod in list(sys.modules.values()):
        value = getattr(mod, "__file__", None)
        if value:
            p = Path(value).resolve()
            if p.is_file() and OLD in p.parents and p.suffix == ".py":
                paths.add(p)
    manifest = OLD_DOC / "RUN_TRAIN150.json"
    paths.add(manifest)
    for row in read(manifest)["results"]:
        paths.add(OLD_RUN / row["raw"])
        paths.add(OLD_RUN / row["stderr"])
    return {str(p): sha(p) for p in sorted(paths)}


def verify_inputs(hashes):
    for p, expected in hashes.items():
        assert sha(p) == expected, ("input changed", p)


def train(t, torch, identity):
    summary_path = OUT / "TRAIN_NATIVE.json"
    if summary_path.exists():
        result = read(summary_path)
        assert result["identity"] == identity
        for p, h in result["model_hashes"].items():
            assert sha(OUT / p) == h, p
        return result
    rows_by_lane = t.getrows("train")
    assert set(rows_by_lane) == set(t.P["lanes"])
    lanes = {}
    models = {}
    for lane in sorted(rows_by_lane):
        raw = rows_by_lane[lane]
        fit, inner, aux, aux_stats, families = t.partition(raw)
        n = fit[0]["n_actions"]
        inner_t = t.tensor_records(t.records(inner, "B"), n)
        targets = {arm: t.records(fit, arm, aux, families) for arm in ARMS}
        stats = {
            "raw_roots": len(raw),
            "fit_roots": len(fit),
            "inner_roots": len(inner),
            "excluded_roots": len(raw) - len(fit) - len(inner),
            "fit_families": [r["family"] for r in fit],
            "inner_families": [r["family"] for r in inner],
            "n_actions": n,
            "aux": aux_stats,
            "targets": {
                a: {
                    "rows": len(rr),
                    "weight": sum(x[-1] for x in rr),
                    "sha256": t.recsha(rr),
                }
                for a, rr in targets.items()
            },
            "seeds": {},
        }
        for seed in SEEDS:
            torch.manual_seed(seed)
            init = t.Net(n)
            init_sha = hashlib.sha256(t.bytes_net(init, n)).hexdigest()
            folder = OUT / "models" / lane / str(seed)
            folder.mkdir(parents=True, exist_ok=True)
            fit_records = {}
            for arm in ARMS:
                model_path = folder / (arm + ".bin")
                receipt_path = folder / (arm + ".fit.json")
                fit_identity = dict(
                    identity=identity,
                    lane=lane,
                    seed=seed,
                    arm=arm,
                    init_sha=init_sha,
                    targets_sha=t.recsha(targets[arm]),
                )
                if receipt_path.exists():
                    rec = read(receipt_path)
                    assert rec["fit_identity"] == fit_identity
                    assert model_path.exists() and sha(model_path) == rec["model_sha"]
                    fit_records[arm] = rec
                    models[str(model_path.relative_to(OUT))] = rec["model_sha"]
                    continue
                assert not model_path.exists(), (
                    "model without completed receipt",
                    str(model_path),
                )
                net = copy.deepcopy(init)
                assert hashlib.sha256(t.bytes_net(net, n)).hexdigest() == init_sha
                tt = t.tensor_records(targets[arm], n)
                rt = t.tensor_records(targets[arm][: len(fit)], n)
                optimizer = (
                    torch.optim.Adam(net.parameters(), lr=0.01)
                    if arm in ("BA", "EA", "XA")
                    else None
                )
                curve = [
                    dict(
                        epoch=0,
                        fit_root=t.measure(net, rt),
                        weighted=t.measure(net, tt),
                    )
                ]
                wall = time.perf_counter_ns()
                cpu = time.process_time_ns()
                for epoch in range(48):
                    net.zero_grad(set_to_none=True)
                    objective, _, _ = t.loss149(net, tt)
                    objective = objective * tt[-1].sum() / len(fit)
                    assert torch.isfinite(objective)
                    objective.backward()
                    if optimizer is not None:
                        optimizer.step()
                    else:
                        with torch.no_grad():
                            for parameter in net.parameters():
                                parameter.add_(parameter.grad, alpha=-0.08)
                    if (epoch + 1) % 8 == 0:
                        curve.append(
                            dict(
                                epoch=epoch + 1,
                                fit_root=t.measure(net, rt),
                                weighted=t.measure(net, tt),
                            )
                        )
                wall = time.perf_counter_ns() - wall
                cpu = time.process_time_ns() - cpu
                payload = t.bytes_net(net, n)
                with model_path.open("xb") as f:
                    f.write(payload)
                assert t.bytes_net(t.load_net(model_path, n), n) == payload
                rec = {
                    "fit_identity": fit_identity,
                    "model_sha": sha(model_path),
                    "steps": 48,
                    "optimizer": "Adam" if optimizer else "SGD",
                    "lr": 0.01 if optimizer else 0.08,
                    "params": sum(p.numel() for p in net.parameters()),
                    "curve": curve,
                    "inner_fixed_diagnostic": t.measure(net, inner_t),
                    "train_wall_ns": wall,
                    "train_cpu_ns": cpu,
                    "byte_alias_init": sha(model_path) == init_sha,
                    "selection": "none",
                }
                save(receipt_path, rec)
                fit_records[arm] = rec
                models[str(model_path.relative_to(OUT))] = rec["model_sha"]
            stats["seeds"][str(seed)] = fit_records
        lanes[lane] = stats
        ensure_same(OUT / "models" / lane / "LANE_TRAIN.json", stats)
        print(
            json.dumps(
                {
                    "stage": "train",
                    "lane": lane,
                    "fits": 10,
                    "fit_roots": len(fit),
                    "aux": len(aux),
                }
            ),
            flush=True,
        )
    assert len(models) == 230
    result = dict(
        identity=identity,
        contract=CONTRACT,
        lanes=lanes,
        model_hashes=models,
        actual_fits=len(models),
        torch=torch.__version__,
        device="cpu",
        source="Frozen train150.partition/records/tensor_records/loss149; model149.Net/bytes_net",
        scope="Fresh optimizer seeds on unchanged historical training data; no model selection, no new algorithm.",
    )
    save(summary_path, result)
    return result


def inspect_games(path, lane, cli):
    games = [json.loads(line) for line in path.open() if line.strip()]
    expected = set(CONTRACT["compiled_panels"][cli])
    assert len(games) == 4
    assert {(g["family"], g["swap"]) for g in games} == {
        (seed, swap) for seed in expected for swap in (False, True)
    }
    outcomes = Counter(win=0, loss=0, draw=0, censored=0)
    costs = {"B": Counter(), "Q": Counter()}
    per_game = []
    for g in games:
        assert g["lane"] == lane and g["split"] == "arena" and g["type"] == "game"
        assert len(g["history"]) == g["initial_plies"] + len(g["moves"])
        terminal = g["terminal"]
        wdl = g["candidate_wdl"]
        if terminal:
            assert wdl in (-1, 0, 1)
            outcome = {-1: "loss", 0: "draw", 1: "win"}[wdl]
        else:
            assert wdl is None
            outcome = "censored"
        outcomes[outcome] += 1
        for j, move in enumerate(g["moves"]):
            q = move["receipt"]
            net = move["network"]
            assert net in ("B", "Q")
            assert (net == "Q") == (move["player"] == g["candidate_player"])
            assert q["arm"] == "B" and q["cap"] == 16
            assert q["best"] in q["legal"] and q["best_debug"] in q["legal_debug"]
            assert q["best"] == g["history"][g["initial_plies"] + j]
            assert 0 <= q["evals"] <= q["visits"] + 1 and 0 <= q["visits"] <= 16
            c = costs[net]
            c["moves"] += 1
            for key in (
                "evals",
                "visits",
                "wall_ns",
                "thread_cpu_ns",
                "child_cpu_ns",
                "audit_cpu_ns",
                "audit_wall_ns",
                "export_cpu_ns",
                "export_wall_ns",
            ):
                c[key] += q[key]
            c["proof_nodes"] += sum(
                q[k]["nodes"] for k in ("guard", "observed", "paid")
            )
        per_game.append(
            {
                k: g[k]
                for k in (
                    "family",
                    "swap",
                    "initial_plies",
                    "candidate_player",
                    "terminal",
                    "candidate_wdl",
                )
            }
        )
    return dict(
        outcomes=dict(outcomes),
        costs={k: dict(v) for k, v in costs.items()},
        games=per_game,
        receipt_validation="schema/accounting/history consistency; not an independent full-rule replay",
        evaluator_count_semantics="Native Counting evaluator calls to actual SmallNet; same frozen inference code on both sides",
    )


def arena_job(
    lane, seed, cli, contrast, base_arm, candidate_arm, identity, model_hashes
):
    folder = OUT / "arenas" / cli / lane / str(seed) / contrast
    folder.mkdir(parents=True, exist_ok=True)
    receipt_path = folder / "RUN.json"
    if receipt_path.exists():
        old = read(receipt_path)
        assert old["identity"] == identity
        assert sha(folder / "stdout.jsonl") == old["stdout_sha"]
        assert sha(folder / "stderr.log") == old["stderr_sha"]
        return old
    inp = folder / "inputs"
    inp.mkdir(exist_ok=True)
    source_hashes = {}
    for side, arm in (("B", base_arm), ("Q", candidate_arm)):
        source = OUT / "models" / lane / str(seed) / (arm + ".bin")
        expected = model_hashes[str(source.relative_to(OUT))]
        assert sha(source) == expected
        target = inp / (side + ".bin")
        if target.exists():
            assert sha(target) == expected
        else:
            with target.open("xb") as f:
                f.write(source.read_bytes())
        source_hashes[side] = expected
    argv = [str(BIN), "--" + cli, lane, "arena", str(inp)]
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(
            (
                "QUARTZ_ORIGIN",
                "QUARTZ_MEMORY",
                "QUARTZ_NO_BUY",
                "QUARTZ14",
                "QUARTZ150_",
            )
        ):
            env.pop(key)
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    wall = time.monotonic()
    status = "completed"
    error = None
    rc = None
    raw, log = folder / "stdout.jsonl", folder / "stderr.log"
    assert not raw.exists() and not log.exists(), ("unfinished run retained", folder)
    with raw.open("x") as stdout, log.open("x") as stderr:
        try:
            p = subprocess.run(
                argv, cwd=OLD, env=env, stdout=stdout, stderr=stderr, timeout=120
            )
            rc = p.returncode
            if rc != 0:
                status = "failed"
        except subprocess.TimeoutExpired:
            status = "timeout"
        except OSError as exc:
            status = "launch_failed"
            error = repr(exc)
    rec = dict(
        identity=identity,
        lane=lane,
        seed=seed,
        cli=cli,
        contrast=contrast,
        base_arm=base_arm,
        candidate_arm=candidate_arm,
        argv=argv,
        binary_sha=sha(BIN),
        model_hashes=source_hashes,
        byte_alias=source_hashes["B"] == source_hashes["Q"],
        status=status,
        returncode=rc,
        error=error,
        elapsed_seconds=time.monotonic() - wall,
        stdout=str(raw.relative_to(OUT)),
        stdout_sha=sha(raw),
        stderr=str(log.relative_to(OUT)),
        stderr_sha=sha(log),
    )
    if status == "completed":
        try:
            rec.update(inspect_games(raw, lane, cli))
        except Exception as exc:
            rec["status"] = "invalid_output"
            rec["error"] = repr(exc)
    save(receipt_path, rec)
    print(
        json.dumps(
            {
                "stage": "arena",
                "lane": lane,
                "seed": seed,
                "cli": cli,
                "contrast": contrast,
                "status": rec["status"],
                "outcomes": rec.get("outcomes"),
                "byte_alias": rec["byte_alias"],
            }
        ),
        flush=True,
    )
    return rec


def arenas(training, identity, workers):
    summary_path = OUT / "ARENA_NATIVE.json"
    if summary_path.exists():
        old = read(summary_path)
        assert old["identity"] == identity
        for result in old["results"]:
            assert sha(OUT / result["stdout"]) == result["stdout_sha"]
            assert sha(OUT / result["stderr"]) == result["stderr_sha"]
        return old
    jobs = [
        (lane, seed, cli, *contrast)
        for lane in sorted(training["lanes"])
        for seed in SEEDS
        for cli in CLIS
        for contrast in PAIRS
    ]
    random.Random(151_20261204).shuffle(jobs)
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(arena_job, *job, identity, training["model_hashes"])
            for job in jobs
        ]
        results = [f.result() for f in cf.as_completed(futures)]
    results.sort(key=lambda z: (z["lane"], z["seed"], z["cli"], z["contrast"]))
    totals = defaultdict(Counter)
    alias_totals = defaultdict(Counter)
    for r in results:
        if r["status"] == "completed":
            (alias_totals if r["byte_alias"] else totals)[r["contrast"]].update(
                r["outcomes"]
            )
    out = dict(
        identity=identity,
        contract=CONTRACT,
        results=results,
        invocation_count=len(results),
        completed_games=sum(len(r.get("games", [])) for r in results),
        nonalias_outcomes={k: dict(v) for k, v in totals.items()},
        alias_outcomes={k: dict(v) for k, v in alias_totals.items()},
        status_counts=dict(Counter(r["status"] for r in results)),
        interpretation="Descriptive repeated compiled panels; pair unit is lane/CLI/family, not every seeded game. No training/strength promotion.",
    )
    save(summary_path, out)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("describe", "train", "arena", "all"))
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--plan-sha")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.mode == "describe":
        print(json.dumps(CONTRACT, indent=2))
        return
    assert args.plan and args.plan_sha, (
        "Explicit frozen plan path and SHA256 required before execution"
    )
    assert sha(args.plan) == args.plan_sha
    assert 1 <= args.workers <= 3
    assert sha(BIN) == BINARY_SHA
    assert (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=OLD, text=True
        ).strip()
        == BASE_SHA
    )
    OUT.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
    )
    t, torch = load_recipes()
    inputs = freeze_inputs(t)
    identity = dict(
        base_sha=BASE_SHA,
        binary_sha=BINARY_SHA,
        script_sha=sha(__file__),
        plan=str(args.plan.resolve()),
        plan_sha=args.plan_sha,
        input_hashes=inputs,
        contract=CONTRACT,
    )
    identity = json.loads(json.dumps(identity))
    ensure_same(OUT / "INPUTS.json", identity)
    if args.mode in ("train", "all"):
        training = train(t, torch, identity)
    else:
        training = read(OUT / "TRAIN_NATIVE.json")
        assert training["identity"] == identity
        verify_inputs(inputs)
    arena_summary = None
    if args.mode in ("arena", "all"):
        arena_summary = arenas(training, identity, args.workers)
    verify_inputs(inputs)
    assert sha(args.plan) == args.plan_sha
    print(
        json.dumps(
            {
                "status": "completed",
                "mode": args.mode,
                "fits": training["actual_fits"],
                "games": None
                if arena_summary is None
                else arena_summary["completed_games"],
                "arena_statuses": None
                if arena_summary is None
                else arena_summary["status_counts"],
            }
        ),
        flush=True,
    )
    if arena_summary is not None:
        assert arena_summary["status_counts"] == {"completed": 184}, arena_summary[
            "status_counts"
        ]
        assert arena_summary["completed_games"] == 736


if __name__ == "__main__":
    main()
