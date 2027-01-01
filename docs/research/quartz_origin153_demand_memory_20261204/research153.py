#!/usr/bin/env python3
"""Frozen Origin153 native memory, actual training and complete-cost pilot.

The inherited152 helpers are imported as pure protocol/tensor functions. All new
physical-budget validation, plans, datasets, models and receipts belong to153.
"""

from pathlib import Path
import argparse, collections, concurrent.futures, copy, functools, hashlib, json, math, os, statistics
import subprocess, sys, time, traceback
from common153 import D, ROOT, RUN, PD, PRUN, BASE, PY, read, write, sha, env, git

sys.path.insert(
    0, str(ROOT / "docs/research/quartz_origin152_adaptive_memory_20261204")
)
import learning152 as L

OUT = RUN / "learning153"
BINARY = RUN / "mcts_demo153"
PLAN = D / "PLAN153.json"
ARMS = {"F": "fresh153", "L": "lazy153", "P": "physical153", "R": "reinvest153"}
SEEDS = (1535101, 1535103)
CONTRACT = D / "EXECUTION_CONTRACT153.json"
L.ENV = env()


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


@functools.lru_cache(maxsize=1)
def panel():
    # The immutable107MB parent panel is shared within each process. guard()
    # authenticates its bytes against the frozen plan at every stage/job boundary.
    return read(OUT / "PANEL153.json")


def lanes():
    return list(panel()["lanes"])


def roots(lane, split):
    return panel()["lanes"][lane]["splits"][split]


def frozen_model(lane):
    return RUN / "frozen_models" / f"{lane}.bin"


def model(lane, seed, label):
    return OUT / "models" / lane / str(seed) / (label + ".bin")


def seed(*items):
    return L.stable_seed("origin153", *items)


def guard():
    p = read(PLAN)
    assert p["binary_sha256"] == sha(BINARY)
    assert p["contract_sha256"] == sha(CONTRACT)
    assert p["panel_sha256"] == sha(OUT / "PANEL153.json")
    assert p["driver_sha256"] == sha(__file__)
    assert p["helper_sha256"] == sha(L.__file__)
    for lane, identity in p["frozen_models"].items():
        assert sha(frozen_model(lane)) == identity["sha256"], (
            "frozen model changed",
            lane,
        )
    release = read(D / "RELEASE153.json")
    assert release["scientific_data"] and release["binary_sha256"] == p["binary_sha256"]
    return p


def validate_search(state, response, arm, identity, iters):
    L.same_state(state, response, features=False)
    r = response["search"]
    terminal = state.get("terminal", False)
    if not terminal:
        assert (
            r["model_bytes"] == identity["bytes"]
            and r["model_digest"] == identity["native_digest"]
        )
        assert r["model_digest_kind"] == "fnv1a64_noncryptographic_bytes_index"
    assert r["n_actions"] == identity["n_actions"]
    assert r["requested_iters"] == iters and r["iterations"] >= 0
    assert r["physical_budget_used"] == r["evaluator_calls"]
    assert (
        r["root_evaluator_calls"] + r["iteration_evaluator_calls"]
        == r["evaluator_calls"]
    )
    assert r["root_evaluator_calls"] <= 1 and r["revalidation_forwards"] == 0
    assert (
        r["work_tokens_used"] == r["iterations"] and r["root_visits"] == r["iterations"]
    )
    physical = arm in ("physical153", "reinvest153")
    if physical:
        assert r["physical_cap"] == iters and r["logical_limit"] == 2 * iters
        assert r["evaluator_calls"] <= iters and r["iterations"] <= 2 * iters
        if not terminal:
            if r["evaluator_calls"] == iters:
                assert r["stop_reason"] == "physical_evaluator_cap"
            else:
                assert (
                    r["iterations"] == 2 * iters
                    and r["stop_reason"] == "logical_safety_cap"
                )
    else:
        assert r["physical_cap"] is None and r["logical_limit"] == iters
        assert r["iterations"] <= iters and r["evaluator_calls"] <= iters + 1
        if not terminal:
            assert (
                r["iterations"] == iters and r["stop_reason"] == "logical_iteration_cap"
            )
    if terminal:
        assert (
            r["iterations"] == r["root_visits"] == r["evaluator_calls"] == 0
            and r["stop_reason"] == "native_terminal"
        )
    for name in (
        "initial_live_visits",
        "initial_live_w",
        "initial_live_m2",
        "historical_visits_imported",
        "stale_evaluator_hits",
    ):
        assert r["memory"][name] == 0, (name, r["memory"][name])
    assert all(math.isfinite(float(r[k])) for k in ("root_value",))
    return r


class Native(L.Native):
    def __init__(self, log, timeout=60):
        super().__init__(binary=BINARY, log=log, timeout=timeout)

    def search(self, arm, model, iters=32, seed=153, deadline=None):
        identity = L.model_identity(model)
        response = self.request(
            {
                "cmd": "search",
                "session_id": self.state["session_id"],
                "state_version": self.state["state_version"],
                "arm": arm,
                "model_path": str(model),
                "iters": int(iters),
                "seed": int(seed),
            },
            deadline,
        )
        assert L.model_identity(model) == identity, "model changed during search"
        r = validate_search(self.state, response, arm, identity, iters)
        r["client_model_identity"] = identity
        return r


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    parent_panel = PRUN / "learning152/PANEL152.json"
    dest = OUT / "PANEL153.json"
    if dest.exists():
        assert dest.read_bytes() == parent_panel.read_bytes()
    else:
        dest.write_bytes(parent_panel.read_bytes())
    L.validate_panel(read(dest))
    models = {}
    for lane in lanes():
        source = L.frozen_model(lane)
        target = frozen_model(lane)
        target.parent.mkdir(exist_ok=True)
        if target.exists():
            assert sha(target) == sha(source)
        else:
            target.write_bytes(source.read_bytes())
        models[lane] = {
            "source": str(source),
            "sha256": sha(target),
            "bytes": target.stat().st_size,
        }
    p = {
        "schema": "origin153_frozen_plan/v1",
        "parent": BASE,
        "source_commit": git("rev-parse", "HEAD"),
        "binary_sha256": sha(BINARY),
        "contract_sha256": sha(CONTRACT),
        "driver_sha256": sha(__file__),
        "helper_sha256": sha(L.__file__),
        "helper_parent_commit": BASE,
        "panel_sha256": sha(dest),
        "panel_source": str(parent_panel),
        "panel_exposure": "previous research panel; not blind new benchmark",
        "frozen_models": models,
        "lanes": lanes(),
        "arms": ARMS,
        "seeds": SEEDS,
        "cost_contexts": [
            "repeat_root",
            "forward_descendant",
            "trained_epoch",
            "repeat8",
        ],
        "cost_caps": [16, 32, 64],
        "cost_cells": 1104,
        "training": {
            "train_roots": 32,
            "teacher_cap": 32,
            "warmups": 2,
            "reference_roots": 16,
            "reference_cap": 128,
            "reference_warmups": 0,
            "fits": 184,
            "updates": 48,
            "lr": 0.08,
        },
        "native_game_counts": {"weight": 184, "search": 92},
        "per_game_cap": 16,
        "scoring_sha256": sha(D / "NUMERICS153.md"),
    }
    if PLAN.exists():
        old = read(PLAN)
        for k in p:
            if k != "source_commit":
                assert old[k] == json.loads(json.dumps(p[k])), ("plan changed", k)
    else:
        write(PLAN, p)
    print("PREPARED153", len(lanes()), sha(PLAN), flush=True)


def smoke():
    results = []
    for lane in ("tictactoe", "chess", "go5_cn", "gomoku7", "gravity_connect4", "hex5"):
        n = Native(RUN / "smoke" / sha(BINARY)[:12] / f"{lane}.jsonl")
        m = L.frozen_model(lane)
        try:
            n.open(lane, features=True)
            pairs = {}
            for label, arm in ARMS.items():
                n.open(lane, features=True)
                n.search(arm, m, 16, seed(lane))
                r = n.search(arm, m, 16, seed(lane))
                pairs[label] = r
            assert pairs["F"]["policy"] == pairs["L"]["policy"]
            assert pairs["F"]["chosen"] == pairs["L"]["chosen"]
            assert pairs["F"]["root_value"] == pairs["L"]["root_value"]
            legacy = n.request(
                {
                    "cmd": "search",
                    "session_id": n.state["session_id"],
                    "state_version": n.state["state_version"],
                    "arm": "baseline",
                    "model_path": str(m),
                    "iters": 16,
                    "seed": seed(lane),
                }
            )["search"]
            assert (
                legacy["policy"] == pairs["F"]["policy"]
                and legacy["chosen"] == pairs["F"]["chosen"]
                and legacy["root_value"] == pairs["F"]["root_value"]
            )
            results.append(
                {
                    "lane": lane,
                    "fixed_trace_equal": True,
                    "legacy152_baseline_equal": True,
                    "calls": {k: v["evaluator_calls"] for k, v in pairs.items()},
                    "iterations": {k: v["iterations"] for k, v in pairs.items()},
                }
            )
        finally:
            assert n.close()["exit_code"] == 0
    write(
        D / "DRIVER_SMOKE153.json",
        {
            "status": "implementation_verified",
            "binary_sha256": sha(BINARY),
            "driver_sha256": sha(__file__),
            "results": results,
        },
    )
    print("SMOKE153", json.dumps(results), flush=True)


def teacher_lane(lane):
    phase_c0 = time.process_time_ns()
    phase_w0 = time.perf_counter_ns()
    guard()
    path = OUT / "teachers" / f"{lane}.json"
    if path.exists():
        x = read(path)
        assert x["plan_sha256"] == sha(PLAN)
        return {"lane": lane, "reused": True}
    queries = []
    lifetimes = {}
    train = roots(lane, "train")
    m = frozen_model(lane)
    for label, arm in ARMS.items():
        c0 = time.process_time_ns()
        n = Native(OUT / "logs/teachers" / f"{lane}-{label}.jsonl")
        try:
            for root in train:
                n.open(lane, root["history"], root["initial_options"], features=True)
                L.same_state(n.state, root["state"])
                sd = seed("teacher", lane, root["id"])
                for _ in range(2):
                    n.search(arm, m, 32, sd)
                r = n.search(arm, m, 32, sd)
                queries.append(
                    {
                        "root_id": root["id"],
                        "split": "train",
                        "arm": label,
                        "state_keys": root["keys"],
                        "target": L.teacher_target(n.state, r),
                        "search": r,
                    }
                )
        finally:
            life = n.close()
            life["client_cpu_ns"] = time.process_time_ns() - c0
            assert life["exit_code"] == 0
            life["allin_cpu_ns"] = life["cpu_ns"] + life["client_cpu_ns"]
            lifetimes[label] = life
    ref_c0 = time.process_time_ns()
    ref_w0 = time.perf_counter_ns()
    ref = Native(OUT / "logs/teachers" / f"{lane}-reference.jsonl")
    try:
        for split in ("calibration", "test"):
            for root in roots(lane, split):
                ref.open(lane, root["history"], root["initial_options"], features=True)
                L.same_state(ref.state, root["state"])
                r = ref.search("fresh153", m, 128, seed("reference", lane, root["id"]))
                queries.append(
                    {
                        "root_id": root["id"],
                        "split": split,
                        "arm": "reference",
                        "target": L.teacher_target(ref.state, r),
                        "search": r,
                    }
                )
    finally:
        reference_life = ref.close()
        assert reference_life["exit_code"] == 0
        reference_life.update(
            client_cpu_ns=time.process_time_ns() - ref_c0,
            allin_wall_ns=time.perf_counter_ns() - ref_w0,
        )
        reference_life["allin_cpu_ns"] = (
            reference_life["cpu_ns"] + reference_life["client_cpu_ns"]
        )
    index = {(q["root_id"], q["arm"]): q for q in queries}
    for root in train:
        assert index[root["id"], "F"]["target"] == index[root["id"], "L"]["target"], (
            "fixed logical teachers diverged"
        )
    complete_client = time.process_time_ns() - phase_c0
    out = {
        "schema": "origin153_teachers/v1",
        "lane": lane,
        "plan_sha256": sha(PLAN),
        "teacher_model": L.model_identity(m),
        "queries": queries,
        "lifetimes": lifetimes,
        "reference_lifetime": reference_life,
        "fixed_logical_equal_pairs": 32,
        "warmups_per_root": 2,
        "warmup_cost_included": True,
        "complete_client_cpu_ns": complete_client,
        "generation_allin_cpu_ns": complete_client
        + sum(v["cpu_ns"] for v in lifetimes.values())
        + reference_life["cpu_ns"],
        "generation_allin_wall_ns": time.perf_counter_ns() - phase_w0,
    }
    write(path, out)
    print("TEACHER153", lane, len(queries), flush=True)
    return {"lane": lane, "queries": len(queries)}


def fit_lane(lane):
    c0 = time.process_time_ns()
    w0 = time.perf_counter_ns()
    guard()
    torch = L.torch_runtime()
    teacher_path = OUT / "teachers" / f"{lane}.json"
    t = read(teacher_path)
    actions = t["teacher_model"]["n_actions"]
    rows = t["queries"]
    data = {
        label: L.tensors([q["target"] for q in rows if q["arm"] == label], actions)
        for label in ARMS
    }
    heldout = {
        s: L.tensors([q["target"] for q in rows if q["split"] == s], actions)
        for s in ("calibration", "test")
    }
    receipts = []
    checkroot = roots(lane, "calibration")[0]
    n = Native(OUT / "logs/inference" / f"{lane}.jsonl")
    try:
        for sd in SEEDS:
            torch.manual_seed(sd)
            initial = L.Net(actions)
            initpath = model(lane, sd, "init")
            initialid = L.write_model(initpath, initial, actions)
            for label in ARMS:
                dest = model(lane, sd, label)
                rp = dest.with_suffix(".fit.json")
                if rp.exists():
                    receipt = read(rp)
                    assert receipt["plan_sha256"] == sha(PLAN) and receipt[
                        "final_sha256"
                    ] == sha(dest)
                    assert (
                        receipt["teacher_sha256"] == sha(teacher_path)
                        and receipt["initial_sha256"] == initialid["sha256"]
                    )
                    assert (
                        receipt["lane"],
                        receipt["seed"],
                        receipt["arm"],
                        receipt["updates"],
                        receipt["status"],
                    ) == (lane, sd, label, 48, "completed")
                else:
                    net = copy.deepcopy(initial)
                    fit = L.actual_fit(net, data[label], updates=48, lr=0.08)
                    ident = L.write_model(dest, net, actions)
                    assert (
                        fit["changed_parameters"] > 0
                        and ident["sha256"] != initialid["sha256"]
                    )
                    n.open(
                        lane,
                        checkroot["history"],
                        checkroot["initial_options"],
                        features=True,
                    )
                    native = n.search(
                        "fresh153", dest, 1, seed("inference", lane, sd, label)
                    )
                    inference = L.check_inference(net, n.state, native)
                    receipt = {
                        "schema": "origin153_fit/v1",
                        "status": "completed",
                        "lane": lane,
                        "seed": sd,
                        "arm": label,
                        "model_path": str(dest),
                        "plan_sha256": sha(PLAN),
                        "teacher_sha256": sha(teacher_path),
                        "initial_sha256": initialid["sha256"],
                        "final_sha256": ident["sha256"],
                        "heldout_reference": {
                            s: L.measure(net, v) for s, v in heldout.items()
                        },
                        "initial_heldout_reference": {
                            s: L.measure(initial, v) for s, v in heldout.items()
                        },
                        "inference": inference,
                        "torch_version": torch.__version__,
                        "threads": torch.get_num_threads(),
                        "selection": "fixed_final_update",
                        **fit,
                    }
                    write(rp, receipt)
                receipts.append(receipt)
            assert (
                model(lane, sd, "F").read_bytes() == model(lane, sd, "L").read_bytes()
            ), "optimizer null violated"
        root = roots(lane, "train")[0]
        n.open(lane, root["history"], root["initial_options"], features=True)
        before = n.search(
            "lazy153", model(lane, SEEDS[0], "init"), 16, seed("epoch", lane)
        )
        after = n.search("lazy153", model(lane, SEEDS[0], "R"), 16, seed("epoch", lane))
        assert (
            before["model_digest"] != after["model_digest"]
            and after["root_evaluator_calls"] == 1
        )
        assert (
            after["memory"]["stale_evaluator_hits"] == 0
            and after["evaluator_calls"] > 0
        )
        write(
            OUT / "epochs" / f"{lane}.json",
            {
                "lane": lane,
                "actual_fit_updates": 48,
                "initial_sha256": sha(model(lane, SEEDS[0], "init")),
                "final_sha256": sha(model(lane, SEEDS[0], "R")),
                "before": before,
                "after": after,
                "status": "implementation_verified",
                "plan_sha256": sha(PLAN),
            },
        )
    finally:
        native_life = n.close()
        client_cpu = time.process_time_ns() - c0
        attempt = {
            "lane": lane,
            "plan_sha256": sha(PLAN),
            "native_inference_epoch_process": native_life,
            "client_cpu_ns": client_cpu,
            "allin_cpu_ns": client_cpu + native_life["cpu_ns"],
            "allin_wall_ns": time.perf_counter_ns() - w0,
            "scope": "all fitting, Python setup/IO/checks and native inference/epoch process in this attempt; optimizer receipts are subsets",
        }
        write(OUT / "fit_attempts" / lane / f"{time.time_ns()}.json", attempt)
        assert native_life["exit_code"] == 0
    attempts = [read(p) for p in (OUT / "fit_attempts" / lane).glob("*.json")]
    write(
        OUT / "fits" / f"{lane}.json",
        {
            "lane": lane,
            "plan_sha256": sha(PLAN),
            "fits": receipts,
            "complete_cost_attempts": attempts,
            "allin_cpu_ns_total_attempts": sum(x["allin_cpu_ns"] for x in attempts),
            "FL_byte_equal_seeds": list(SEEDS),
            "PR_alias_seeds": [
                sd
                for sd in SEEDS
                if sha(model(lane, sd, "P")) == sha(model(lane, sd, "R"))
            ],
        },
    )
    print("FIT153", lane, len(receipts), flush=True)
    return {"lane": lane, "fits": len(receipts)}


def cost_specs():
    cells = []
    for i, lane in enumerate(lanes()):
        for j, ctx in enumerate(
            ("repeat_root", "forward_descendant", "trained_epoch", "repeat8")
        ):
            for k, cap in enumerate((16, 32, 64)):
                labels = list(ARMS)
                offset = (i + j + k) % 4
                labels = labels[offset:] + labels[:offset]
                for label in labels:
                    cells.append(
                        {
                            "lane": lane,
                            "context": ctx,
                            "cap": cap,
                            "arm": label,
                            "id": f"{lane}-{ctx}-{cap}-{label}",
                        }
                    )
    return cells


def cost_one(cell):
    path = RUN / "cost153" / f"{cell['id']}.json"
    if path.exists():
        previous = read(path)
        assert previous["plan_sha256"] == sha(PLAN)
        assert previous["status"] == "completed", (
            "prior failed cost cell retained; inspect before an explicit new attempt"
        )
        return {"id": cell["id"], "reused": True, "status": "completed"}
    lane, ctx, cap, label = (cell[k] for k in ("lane", "context", "cap", "arm"))
    root = roots(lane, "calibration")[0]
    c0 = time.process_time_ns()
    w0 = time.perf_counter_ns()
    n = Native(RUN / "cost153/logs" / f"{cell['id']}.jsonl")
    queries = []
    failure = None
    try:
        n.open(lane, root["history"], root["initial_options"], features=True)
        queries.append(
            n.search(ARMS[label], frozen_model(lane), cap, seed("cost", lane, ctx, cap))
        )
        if ctx == "forward_descendant":
            n.step(n.state["legal"][0]["move_id"], features=True)
        target = (
            model(lane, SEEDS[0], "R") if ctx == "trained_epoch" else frozen_model(lane)
        )
        if ctx == "trained_epoch":
            fit = read(target.with_suffix(".fit.json"))
            assert (
                fit["final_sha256"] == sha(target)
                and fit["updates"] == 48
                and fit["status"] == "completed"
            )
        for _ in range(7 if ctx == "repeat8" else 1):
            queries.append(
                n.search(ARMS[label], target, cap, seed("cost", lane, ctx, cap))
            )
    except Exception as error:
        failure = {
            "classification": "runtime_or_implementation",
            "error": repr(error),
            "traceback": traceback.format_exc(),
        }
    finally:
        life = n.close()
    client = time.process_time_ns() - c0
    out = {
        "schema": "origin153_cost/v1",
        "cell": cell,
        "plan_sha256": sha(PLAN),
        "binary_sha256": sha(BINARY),
        "queries": queries,
        "failure": failure,
        "native_process": life,
        "client_cpu_ns": client,
        "allin_cpu_ns": life["cpu_ns"] + client,
        "allin_wall_ns": time.perf_counter_ns() - w0,
        "physical_calls": sum(q["evaluator_calls"] for q in queries),
        "logical_iterations": sum(q["iterations"] for q in queries),
        "status": "completed"
        if failure is None and life["exit_code"] == 0
        else "error",
    }
    write(path, out)
    assert out["status"] == "completed", (cell, failure, life)
    return {"id": cell["id"], "status": out["status"]}


def game_specs():
    jobs = []
    for lane in lanes():
        for oi, root in enumerate(roots(lane, "play")):
            for kind in ("weight", "search"):
                for sd in SEEDS if kind == "weight" else (0,):
                    for side in (1, -1):
                        jobs.append(
                            {
                                "kind": kind,
                                "lane": lane,
                                "opening_index": oi,
                                "opening": root,
                                "seed": sd,
                                "candidate_player": side,
                                "id": f"{kind}-{lane}-{oi}-{sd}-{side}",
                            }
                        )
    return jobs


def game_one(spec):
    ident = spec["id"]
    dest = OUT / "games" / f"{ident}.json"
    if dest.exists():
        assert read(dest)["plan_sha256"] == sha(PLAN)
        return {"id": ident, "reused": True}
    c0 = time.process_time_ns()
    w0 = time.perf_counter_ns()
    deadline = time.monotonic() + 180
    lane = spec["lane"]
    candidate = spec["candidate_player"]
    kind = spec["kind"]
    sd = spec["seed"]
    models = (
        {candidate: model(lane, sd, "R"), -candidate: model(lane, sd, "P")}
        if kind == "weight"
        else {1: frozen_model(lane), -1: frozen_model(lane)}
    )
    identities = {str(k): L.model_identity(v) for k, v in models.items()}
    alias = kind == "weight" and identities["1"]["sha256"] == identities["-1"]["sha256"]
    if kind == "weight":
        for p in models.values():
            fit = read(p.with_suffix(".fit.json"))
            assert (
                fit["status"] == "completed"
                and fit["updates"] == 48
                and fit["final_sha256"] == sha(p)
            )
    n = Native(OUT / "logs/games" / f"{ident}.jsonl")
    result = {
        "schema": "origin153_game/v1",
        "id": ident,
        "spec": spec,
        "plan_sha256": sha(PLAN),
        "model_identities": identities,
        "alias_null_control": alias,
        "strength_credit_eligible": not alias,
        "moves": [],
        "overlap_encounters": [],
        "status": "running",
        "candidate_outcome": None,
    }
    comparison = {
        s: {
            k: {
                root["keys"][k]
                for root in roots(lane, s)
                if root["keys"][k] is not None
            }
            for k in ("full", "feature", "semantic")
        }
        for s in ("train", "calibration", "test")
    }
    state = None
    try:
        root = spec["opening"]
        state = n.open(
            lane,
            root["history"],
            root["initial_options"],
            features=True,
            deadline=deadline,
        )
        L.same_state(state, root["state"])
        cap = 128 if family(lane) == "go" else 120
        for ply in range(cap):
            if state["terminal"] or time.monotonic() >= deadline:
                break
            keys = L.root_keys(state)
            matches = {
                s: [k for k, v in keys.items() if v is not None and v in table[k]]
                for s, table in comparison.items()
            }
            if any(matches.values()):
                result["overlap_encounters"].append(
                    {"ply": ply, "keys": keys, "matches": matches}
                )
            side = state["current_player"]
            arm = (
                "reinvest153"
                if kind == "search" and side == candidate
                else "physical153"
            )
            r = n.search(
                arm,
                models[side],
                16,
                seed("game", lane, spec["opening_index"], sd, ply, side),
                deadline,
            )
            chosen = r["chosen"]
            assert any(
                x["move_id"] == chosen["move_id"]
                and x["policy_idx"] == chosen["policy_idx"]
                for x in state["legal"]
            )
            result["moves"].append(
                {
                    "ply": ply,
                    "player": side,
                    "arm": arm,
                    "state_keys": keys,
                    "search": r,
                    "history": state["history"],
                }
            )
            state = n.step(chosen["move_id"], features=True, deadline=deadline)
        result.update(
            L.outcome_record(
                state,
                candidate,
                "wall_limit" if time.monotonic() >= deadline else "ply_limit",
            )
        )
    except TimeoutError as error:
        result.update(
            status="censored",
            candidate_outcome=None,
            stop_reason="wall_limit",
            error=str(error),
        )
    except Exception as error:
        result.update(
            status="error",
            candidate_outcome=None,
            stop_reason="execution_error",
            error=repr(error),
            traceback=traceback.format_exc(),
        )
    finally:
        life = n.close()
    result["native_process"] = life
    result["allin_cpu_ns"] = life["cpu_ns"] + time.process_time_ns() - c0
    result["wall_ns"] = time.perf_counter_ns() - w0
    result["last_state"] = state
    L.invalidate_failed_exit(result, life["exit_code"])
    result.update(L.count_answered_evaluations(n.operations, n.pending))
    write(dest, result)
    print("GAME153", ident, result["status"], result["candidate_outcome"], flush=True)
    return {"id": ident, "status": result["status"]}


def jobs(fn, items, workers=1):
    if workers == 1:
        return [fn(item) for item in items]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, items))


def bounds(rows):
    n = len(rows)
    if not n:
        return {"N": 0, "W": 0, "D": 0, "L": 0, "unknown": 0, "bounds": [-1.0, 1.0]}
    wins = sum(r.get("candidate_outcome") == 1 for r in rows)
    draws = sum(r.get("candidate_outcome") == 0 for r in rows)
    losses = sum(r.get("candidate_outcome") == -1 for r in rows)
    u = n - wins - draws - losses
    return {
        "N": n,
        "W": wins,
        "D": draws,
        "L": losses,
        "unknown": u,
        "bounds": [(wins - losses - u) / n, (wins - losses + u) / n],
    }


def analyze():
    guard()
    cost = [read(RUN / "cost153" / f"{s['id']}.json") for s in cost_specs()]
    games = [read(OUT / "games" / f"{s['id']}.json") for s in game_specs()]
    assert len(cost) == 1104 and len(games) == 276
    index = {
        (r["cell"]["lane"], r["cell"]["context"], r["cell"]["cap"], r["cell"]["arm"]): r
        for r in cost
    }
    paired = []
    for lane in lanes():
        for ctx in ("repeat_root", "forward_descendant", "trained_epoch", "repeat8"):
            for cap in (16, 32, 64):
                for base, alt in (("F", "L"), ("P", "R")):
                    b = index[lane, ctx, cap, base]
                    a = index[lane, ctx, cap, alt]
                    assert b["status"] == a["status"] == "completed"
                    if base == "F":
                        assert len(a["queries"]) == len(b["queries"])
                        for qa, qb in zip(a["queries"], b["queries"]):
                            assert (
                                qa["policy"] == qb["policy"]
                                and qa["chosen"] == qb["chosen"]
                                and qa["root_value"] == qb["root_value"]
                            )
                    paired.append(
                        {
                            "lane": lane,
                            "family": family(lane),
                            "context": ctx,
                            "cap": cap,
                            "comparison": alt + "/" + base,
                            "cpu_ratio": a["allin_cpu_ns"] / b["allin_cpu_ns"],
                            "wall_ratio": a["allin_wall_ns"] / b["allin_wall_ns"],
                            "physical_ratio": a["physical_calls"]
                            / max(1, b["physical_calls"]),
                            "logical_ratio": a["logical_iterations"]
                            / max(1, b["logical_iterations"]),
                            "base_id": b["cell"]["id"],
                            "candidate_id": a["cell"]["id"],
                        }
                    )
    summary = {}
    for comp in ("L/F", "R/P"):
        summary[comp] = {}
        for ctx in ("repeat_root", "forward_descendant", "trained_epoch", "repeat8"):
            v = [p for p in paired if p["comparison"] == comp and p["context"] == ctx]
            summary[comp][ctx] = {
                k: statistics.median(r[k] for r in v)
                for k in ("cpu_ratio", "wall_ratio", "physical_ratio", "logical_ratio")
            }
        groups = collections.defaultdict(list)
        for r in paired:
            if r["comparison"] == comp:
                groups[r["family"]].append(math.log2(r["cpu_ratio"]))
        summary[comp]["family_mean_log2_cpu"] = {
            k: statistics.mean(v) for k, v in groups.items()
        }
        summary[comp]["macro_mean_log2_cpu"] = statistics.mean(
            statistics.mean(v) for v in groups.values()
        )
    gameout = {}
    for kind in ("weight", "search"):
        raw = [r for r in games if r["spec"]["kind"] == kind]
        eligible = [r for r in raw if r["strength_credit_eligible"]]
        fam = {
            f: bounds([r for r in eligible if family(r["spec"]["lane"]) == f])
            for f in sorted({family(l) for l in lanes()})
        }
        gameout[kind] = {
            "raw": bounds(raw),
            "eligible": bounds(eligible),
            "alias_null_count": len(raw) - len(eligible),
            "families": fam,
            "macro_completion_bounds": [
                statistics.mean(v["bounds"][i] for v in fam.values()) for i in (0, 1)
            ],
        }
    fits = [
        read(model(l, sd, a).with_suffix(".fit.json"))
        for l in lanes()
        for sd in SEEDS
        for a in ARMS
    ]
    assert len(fits) == 184
    for r in fits:
        assert (
            r["plan_sha256"] == sha(PLAN)
            and r["status"] == "completed"
            and r["updates"] == 48
        )
        assert sha(model(r["lane"], r["seed"], r["arm"])) == r["final_sha256"]
        assert sha(OUT / "teachers" / f"{r['lane']}.json") == r["teacher_sha256"]
    fl_equal = sum(
        sha(model(l, sd, "F")) == sha(model(l, sd, "L"))
        for l in lanes()
        for sd in SEEDS
    )
    assert fl_equal == 46
    fit_index = {(r["lane"], r["seed"], r["arm"]): r for r in fits}
    differences = []
    for lane in lanes():
        for sd in SEEDS:
            p = fit_index[lane, sd, "P"]
            r = fit_index[lane, sd, "R"]
            differences.append(
                {
                    "lane": lane,
                    "family": family(lane),
                    "seed": sd,
                    "alias": p["final_sha256"] == r["final_sha256"],
                    "reference_test_loss_P_minus_R": p["heldout_reference"]["test"][
                        "loss"
                    ]
                    - r["heldout_reference"]["test"]["loss"],
                }
            )
    promotions = sum(
        q["memory"].get("promotions", 0) for r in cost for q in r["queries"]
    )
    training_families = {
        f: statistics.mean(
            r["reference_test_loss_P_minus_R"] for r in differences if r["family"] == f
        )
        for f in sorted({family(l) for l in lanes()})
    }
    result = {
        "schema": "origin153_results/v1",
        "plan_sha256": sha(PLAN),
        "binary_sha256": sha(BINARY),
        "cost_cells": len(cost),
        "cost_pairs": len(paired),
        "cost_summary": summary,
        "fixed_logical_cost_trace_pairs": 276,
        "training": {
            "fits": len(fits),
            "updates_per_fit": 48,
            "all_changed": all(r["changed_parameters"] > 0 for r in fits),
            "FL_equal_models": fl_equal,
            "PR_alias_models": sum(r["alias"] for r in differences),
            "common_reference_loss_differences": differences,
            "mean_test_loss_P_minus_R": statistics.mean(
                r["reference_test_loss_P_minus_R"] for r in differences
            ),
            "median_test_loss_P_minus_R": statistics.median(
                r["reference_test_loss_P_minus_R"] for r in differences
            ),
            "family_mean_test_loss_P_minus_R": training_families,
            "macro_family_test_loss_P_minus_R": statistics.mean(
                training_families.values()
            ),
        },
        "native_games": gameout,
        "cost_promotion_event_sum": promotions,
        "default": "baseline unchanged",
        "interpretation": "finite descriptive pilot; logical equivalence independent from cost and playing/learning strength; completion intervals are not confidence intervals",
    }
    write(D / "COST_PAIRS153.json", paired)
    write(D / "RESULTS153.json", result)
    print(
        "RESULT153",
        json.dumps(
            {k: v for k, v in result.items() if k not in ("training", "native_games")}
        ),
        flush=True,
    )
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "stage",
        choices=("prepare", "smoke", "teachers", "fit", "cost", "games", "analyze"),
    )
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--lanes", default="")
    a = p.parse_args()
    if a.stage == "prepare":
        prepare()
        return
    if a.stage == "smoke":
        smoke()
        return
    guard()
    selected = a.lanes.split(",") if a.lanes else lanes()
    if a.stage == "teachers":
        jobs(teacher_lane, selected, a.workers)
    elif a.stage == "fit":
        jobs(fit_lane, selected, a.workers)
    elif a.stage == "cost":
        jobs(cost_one, [s for s in cost_specs() if s["lane"] in selected], a.workers)
    elif a.stage == "games":
        jobs(game_one, [s for s in game_specs() if s["lane"] in selected], a.workers)
    elif a.stage == "analyze":
        analyze()


if __name__ == "__main__":
    main()
