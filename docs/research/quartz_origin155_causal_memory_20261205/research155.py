#!/usr/bin/env python3
"""Prospective155: real CPU-governed native searches, shared gate and student fits.

Frozen mathematical/scoring definitions live in NUMERICS155.md. Inherited152
helpers are used only for their actual protocol/tensor/model/rule operations.
"""

from pathlib import Path
import argparse, collections, concurrent.futures, copy, functools, hashlib, json, math, os, random
import shutil, statistics, sys, time, traceback
from common155 import D, ROOT, RUN, PD, PRUN, BASE, PY, read, write, sha, env, git

sys.path.insert(
    0, str(ROOT / "docs/research/quartz_origin152_adaptive_memory_20261204")
)
import learning152 as L

OUT = RUN / "learning155"
BINARY = RUN / "mcts_demo155"
PLAN = D / "PLAN155.json"
CONTRACT = D / "EXECUTION_CONTRACT155.json"
BUDGET = RUN / "budget155/CALIBRATION155.json"
SEEDS = (1555101, 1555103)
ARMS = {
    "F": "cpu_fresh155",
    "M": "cpu_memory155",
    "G": "cpu_gate155",
    "C": "cpu_blind155",
    "Z": "cpu_gate_bypass155",
}
PAID_ARMS = {"cpu_gate155", "cpu_blind155", "cpu_gate_bypass155", "cpu_gate_memory155"}
LABELS = ("F", "M", "G", "D", "P")
FAMILIES = ("tictactoe", "chess", "go", "gomoku", "connect4", "hex")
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
def lanes():
    return list(
        read(ROOT / "docs/research/quartz_origin154_cpu_memory_20261205/PLAN154.json")[
            "lanes"
        ]
    )


@functools.lru_cache(maxsize=1)
def panel():
    return read(OUT / "PANEL155.json")


def roots(lane, split):
    return panel()["lanes"][lane]["splits"][split]


def frozen_model(lane):
    return RUN / "frozen_models" / f"{lane}.bin"


def epoch_model(lane):
    return RUN / "epoch_models" / f"{lane}.bin"


def model(lane, sd, label):
    return OUT / "models" / lane / str(sd) / (label + ".bin")


def seed(*items):
    return L.stable_seed("origin155", *items)


def copy_exact(source, dest):
    source, dest = Path(source), Path(dest)
    digest = sha(source)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        assert sha(dest) == digest, ("copied input changed", str(dest))
    else:
        tmp = dest.with_name(dest.name + ".partial")
        shutil.copyfile(source, tmp)
        os.replace(tmp, dest)
    assert sha(dest) == digest
    return {
        "source": str(source),
        "path": str(dest),
        "sha256": digest,
        "bytes": dest.stat().st_size,
    }


def copy_models():
    dest = RUN / "frozen_provenance154"
    records = {}
    plan_copy = copy_exact(PD / "PLAN154.json", dest / "PLAN154.json")
    for lane in lanes():
        source = PRUN / "learning154/models" / lane / "1545101"
        f = copy_exact(source / "F.bin", frozen_model(lane))
        d = copy_exact(source / "D.bin", epoch_model(lane))
        assert f["sha256"] != d["sha256"], (
            "trained epoch requires distinct actual model bytes",
            lane,
        )
        proofs = {
            name: copy_exact(source / name, dest / lane / name)
            for name in ("F.fit.json", "D.fit.json", "init.bin")
        }
        proofs["teachers.json"] = copy_exact(
            PRUN / "learning154/teachers" / f"{lane}.json",
            dest / lane / "teachers.json",
        )
        for label, target in (("F", f), ("D", d)):
            fit = read(dest / lane / (label + ".fit.json"))
            assert (
                fit["final_sha256"] == target["sha256"]
                and fit["status"] == "completed"
                and fit["updates"] == 48
            )
            assert fit["teacher_sha256"] == proofs["teachers.json"]["sha256"]
            assert (
                fit["initial_sha256"] == proofs["init.bin"]["sha256"]
                and fit["plan_sha256"] == plan_copy["sha256"]
            )
        records[lane] = {
            "F": f,
            "epoch_D": d,
            "provenance": proofs,
            "historical_fit_only": True,
        }
    panels = {}
    for number, folder in (
        (152, "quartz_origin152_adaptive_memory_run_20261204"),
        (153, "quartz_origin153_demand_memory_run_20261204"),
        (154, "quartz_origin154_cpu_memory_run_20261205"),
    ):
        panels[str(number)] = copy_exact(
            ROOT.parent / folder / f"learning{number}/PANEL{number}.json",
            RUN / "parent_panels" / f"PANEL{number}.json",
        )
    result = {
        "schema": "origin155_frozen154_models/v1",
        "parent": BASE,
        "plan": plan_copy,
        "lanes": records,
        "parent_panels": panels,
    }
    write(D / "FROZEN_MODELS155.json", result)
    print("COPIED155_MODELS", len(records), flush=True)
    return result


def gate_path155(arm):
    assert arm in PAID_ARMS
    return (
        RUN / "gate155" / ("BLIND155.json" if arm == "cpu_blind155" else "GATE155.json")
    )


@functools.lru_cache(maxsize=1)
def budget_map():
    return read(BUDGET)


def cpu_budget(lane, cap):
    return max(1000, round(budget_map()["lanes"][lane]["nominal32_cpu_ns"] * cap / 32))


def validate_search(
    state,
    response,
    arm,
    identity,
    physical_cap,
    logical_limit,
    budget,
    include_scores=False,
):
    L.same_state(state, response, features=False)
    r = response["search"]
    terminal = state["terminal"]
    assert r["requested_iters"] == physical_cap and r["physical_cap"] == physical_cap
    assert r["logical_limit"] == logical_limit and r["cpu_budget_ns"] == budget
    assert r["root_visits"] == r["iterations"] == r["work_tokens_used"]
    assert (
        0 <= r["iterations"] <= logical_limit
        and 0 <= r["evaluator_calls"] <= physical_cap
    )
    assert (
        r["physical_budget_used"]
        == r["evaluator_calls"]
        == r["root_evaluator_calls"] + r["iteration_evaluator_calls"]
    )
    assert r["root_evaluator_calls"] <= 1 and r["revalidation_forwards"] == 0
    for key in (
        "initial_live_visits",
        "initial_live_w",
        "initial_live_m2",
        "historical_visits_imported",
        "stale_evaluator_hits",
    ):
        assert r["memory"][key] == 0, (key, r["memory"][key])
    assert r["n_actions"] == identity["n_actions"]
    if terminal:
        assert (
            r["stop_reason"] == "native_terminal"
            and r["iterations"] == r["evaluator_calls"] == 0
        )
        assert r["chosen"] is None and not r["policy"]
    else:
        assert (
            r["model_digest"] == identity["native_digest"]
            and r["model_bytes"] == identity["bytes"]
        )
        assert r["model_digest_kind"] == "fnv1a64_noncryptographic_bytes_index"
        assert r["cpu_clock"] == "CLOCK_PROCESS_CPUTIME_ID"
        assert r["cpu_condition_met"] == (r["cpu_used_at_stop_ns"] >= budget)
        assert r["physical_condition_met"] == (r["evaluator_calls"] >= physical_cap)
        assert r["logical_condition_met"] == (r["iterations"] >= logical_limit)
        expected = (
            (
                "cpu_budget_root_minimum"
                if r["iterations"] == 0
                else "cpu_budget_exhausted"
            )
            if r["cpu_condition_met"]
            else (
                "physical_safety_cap"
                if r["physical_condition_met"]
                else "logical_safety_cap"
            )
        )
        assert r["stop_reason"] == expected, (r["stop_reason"], expected)
        assert r["cpu_threshold_overrun_ns"] == max(
            0, r["cpu_used_at_stop_ns"] - budget
        )
        if r["cpu_condition_met"] and r["iterations"]:
            assert r["cpu_threshold_overrun_ns"] <= r["final_completed_quantum_cpu_ns"]
        assert r["cpu_exhausted_before_simulation"] == (
            r["cpu_condition_met"] and r["iterations"] == 0
        )
        assert (
            r["max_completed_quantum_cpu_ns"]
            >= r["final_completed_quantum_cpu_ns"]
            >= 0
        )
        assert r["post_stop_cpu_ns"] >= 0 and r["initialization_cpu_ns"] >= 0
        legal = {(m["move_id"], m["policy_idx"]) for m in state["legal"]}
        assert (r["chosen"]["move_id"], r["chosen"]["policy_idx"]) in legal
        assert math.isfinite(r["root_value"]) and abs(r["root_value"]) <= 1.00001
    if include_scores:
        scores = r["root_action_scores"]
        legal = state["legal"]
        assert [(q["move_id"], q["policy_idx"]) for q in scores] == [
            (m["move_id"], m["policy_idx"]) for m in legal
        ]
        assert r["root_action_scores_perspective"] == "current_player_at_queried_state"
        assert r["root_action_scores_precision"] == "f64_sum_over_integer_visits"
        assert r["root_action_scores_unvisited_imputation"] == "none_native"
        for q in scores:
            assert q["visits"] >= 0
            if q["visits"]:
                assert (
                    q["q"] is not None
                    and math.isfinite(q["q"])
                    and abs(q["q"]) <= 1.00001
                )
            else:
                assert q["q"] is None
    return r


class Native(L.Native):
    def __init__(self, log, timeout=60):
        super().__init__(binary=BINARY, log=log, timeout=timeout)
        self.controller_query_index = 0

    def open(self, *args, **kwargs):
        response = super().open(*args, **kwargs)
        self.controller_query_index = 0
        return response

    def search(
        self,
        arm,
        model,
        iters=32,
        seed=155,
        deadline=None,
        resource="cpu",
        include_scores=False,
        cpu_budget_ns=None,
        logical_limit=None,
        physical_cap=4096,
        gate_force_off=False,
        gate_path=None,
    ):
        identity = L.model_identity(model)
        nominal = int(iters)
        if gate_force_off:
            assert arm in PAID_ARMS
            arm = "cpu_gate_bypass155"
        assert arm in set(ARMS.values()) | {"cpu_gate_memory155"} and resource in (
            "cpu",
            "fixed_logical",
        )
        budget = (
            int(cpu_budget_ns)
            if cpu_budget_ns is not None
            else (
                10**12
                if resource == "fixed_logical"
                else cpu_budget(self.state["lane"], nominal)
            )
        )
        limit = (
            int(logical_limit)
            if logical_limit is not None
            else (nominal if resource == "fixed_logical" else 256)
        )
        request = {
            "cmd": "search",
            "session_id": self.state["session_id"],
            "state_version": self.state["state_version"],
            "arm": arm,
            "model_path": str(model),
            "iters": int(physical_cap),
            "logical_limit": limit,
            "cpu_budget_ns": budget,
            "include_root_action_scores": bool(include_scores),
            "seed": int(seed),
        }
        gate_file = (
            (Path(gate_path) if gate_path is not None else gate_path155(arm))
            if arm in PAID_ARMS
            else None
        )
        gate_sha = (
            sha(gate_file)
            if gate_file is not None and not self.state["terminal"]
            else None
        )
        if gate_file is not None:
            request["gate_path"] = str(gate_file)
        response = self.request(request, deadline)
        assert L.model_identity(model) == identity, "model changed during query"
        r = validate_search(
            self.state,
            response,
            arm,
            identity,
            physical_cap,
            limit,
            budget,
            include_scores,
        )
        ctl = r["controller155"]
        assert ctl["controller_query_index"] == self.controller_query_index
        assert ctl["controller_next_query_index"] == self.controller_query_index + 1
        self.controller_query_index += 1
        if gate_sha is not None:
            assert sha(gate_file) == gate_sha
            assert (
                ctl["controller_applicable"] and len(ctl["feature_vector_used"]) == 12
            )
            assert all(
                math.isfinite(x) and -16 <= x <= 16 for x in ctl["feature_vector_used"]
            )
            if arm == "cpu_blind155":
                assert ctl["feature_vector_used"][4:] == [0.0] * 8
            ctl["gate_sha256"] = gate_sha
        else:
            assert ctl["controller_applicable"] is False
        if self.state["terminal"]:
            assert ctl["memory_admit"] is None
        elif arm in ("cpu_fresh155", "cpu_gate_bypass155"):
            assert ctl["memory_admit"] is False
        elif arm in ("cpu_memory155", "cpu_gate_memory155"):
            assert ctl["memory_admit"] is True
        else:
            assert ctl["memory_admit"] == (
                ctl["learned_memory_admit"] or ctl["revival_due"]
            )
        r["client_model_identity"] = identity
        r["nominal_cap"] = nominal
        r["resource_mode"] = resource
        r["gate_decision"] = ctl if gate_sha is not None else None
        r["operation_process_cpu_ns"] = response["operation_process_cpu_ns"]
        assert r["operation_process_cpu_ns"] >= 0
        return r


def generate_panel():
    assert BINARY.is_file()
    old_panels = {
        str(n): read(RUN / "parent_panels" / f"PANEL{n}.json") for n in (152, 153, 154)
    }
    entries = {}
    for lane in lanes():
        path = OUT / "panel_lanes" / f"{lane}.json"
        if path.exists():
            entries[lane] = read(path)
            continue
        seen = {k: set() for k in ("full", "feature", "semantic")}
        for old in old_panels.values():
            for rs in old["lanes"][lane]["splits"].values():
                for r in rs:
                    for k, v in L.key_bytes(r["state"]).items():
                        if v is not None:
                            seen[k].add(v)
        n = Native(OUT / "logs/panel" / f"{lane}.jsonl")
        entry = {"lane": lane, "splits": {}, "rejections": []}
        c0 = time.process_time_ns()
        w0 = time.perf_counter_ns()
        try:
            for split, count in (
                ("play", 2),
                ("calibration", 8),
                ("test", 8),
                ("train", 32),
            ):
                chosen = []
                for ordinal in range(4096):
                    if len(chosen) == count:
                        break
                    sd = seed("panel-v1", lane, split, ordinal)
                    rng = random.Random(sd)
                    state = n.open(lane, features=True)
                    depth = 2 + ordinal % 4
                    for _ in range(depth):
                        if state["terminal"]:
                            break
                        legal = sorted(
                            state["legal"],
                            key=lambda q: (q["move_id"], q["policy_idx"]),
                        )
                        state = n.step(
                            legal[rng.randrange(len(legal))]["move_id"], features=True
                        )
                    actual = L.key_bytes(state)
                    conflicts = [
                        k for k, v in actual.items() if v is not None and v in seen[k]
                    ]
                    if state["terminal"] or conflicts:
                        entry["rejections"].append(
                            {
                                "split": split,
                                "ordinal": ordinal,
                                "terminal": state["terminal"],
                                "conflicts": conflicts,
                            }
                        )
                        continue
                    fid = f"{lane}:{split}:{ordinal}"
                    chosen.append(
                        {
                            "id": fid + ":" + str(depth),
                            "family_id": fid,
                            "split": split,
                            "episode_ordinal": ordinal,
                            "panel_seed": sd,
                            "initial_options": {},
                            "history": state["history"],
                            "keys": L.root_keys(state),
                            "state": copy.deepcopy(state),
                        }
                    )
                    for k, v in actual.items():
                        if v is not None:
                            seen[k].add(v)
                assert len(chosen) == count, (
                    "fresh panel shortfall",
                    lane,
                    split,
                    len(chosen),
                )
                entry["splits"][split] = chosen
            assert not any(x["request"]["cmd"] == "search" for x in n.operations)
            L.validate_panel({"lanes": {lane: entry}})
        finally:
            life = n.close()
        assert life["exit_code"] == 0
        entry.update(
            status="completed",
            evaluator_calls=0,
            generation_calls=len(n.operations),
            native_process=life,
            allin_cpu_ns=life["cpu_ns"] + time.process_time_ns() - c0,
            allin_wall_ns=time.perf_counter_ns() - w0,
            generator_binary_sha256=sha(BINARY),
            parent_panels_sha256={
                str(n): sha(RUN / "parent_panels" / f"PANEL{n}.json")
                for n in (152, 153, 154)
            },
        )
        write(path, entry)
        entries[lane] = entry
        print("PANEL155", lane, flush=True)
    result = {
        "schema": "origin155_fresh_panel/v1",
        "lanes": entries,
        "generation": "native rules only; one root per independently seeded trajectory",
        "prior_panels_sha256": {
            str(n): sha(RUN / "parent_panels" / f"PANEL{n}.json")
            for n in (152, 153, 154)
        },
        "binary_sha256": sha(BINARY),
    }
    L.validate_panel(result)
    for lane in lanes():
        oldkeys = {
            k: {
                r["keys"][k]
                for old in old_panels.values()
                for rs in old["lanes"][lane]["splits"].values()
                for r in rs
                if r["keys"][k] is not None
            }
            for k in ("full", "feature", "semantic")
        }
        for rs in entries[lane]["splits"].values():
            for r in rs:
                assert all(
                    v is None or v not in oldkeys[k] for k, v in r["keys"].items()
                )
    dest = OUT / "PANEL155.json"
    if dest.exists():
        assert read(dest) == result
    else:
        write(dest, result)
    panel.cache_clear()
    print("PANEL155_FROZEN", sha(dest), flush=True)


def calibrate():
    if BUDGET.exists():
        b = read(BUDGET)
        assert b["binary_sha256"] == sha(BINARY) and b["panel_sha256"] == sha(
            OUT / "PANEL155.json"
        )
        return b
    rows = {}
    for lane in lanes():
        c0 = time.process_time_ns()
        w0 = time.perf_counter_ns()
        n = Native(RUN / "budget155/logs" / f"{lane}.jsonl")
        qs = []
        try:
            for root in roots(lane, "calibration")[:5]:
                n.open(lane, root["history"], root["initial_options"], features=True)
                L.same_state(n.state, root["state"])
                r = n.search(
                    "cpu_fresh155",
                    frozen_model(lane),
                    32,
                    seed("calibration", lane, root["id"]),
                    resource="fixed_logical",
                )
                assert r["iterations"] == 32
                qs.append({"root_id": root["id"], "search": r})
        finally:
            life = n.close()
        assert life["exit_code"] == 0
        rows[lane] = {
            "nominal32_cpu_ns": max(
                1000,
                round(
                    statistics.median(q["search"]["cpu_used_at_stop_ns"] for q in qs)
                ),
            ),
            "queries": qs,
            "native_process": life,
            "allin_cpu_ns": life["cpu_ns"] + time.process_time_ns() - c0,
            "wall_ns": time.perf_counter_ns() - w0,
        }
        print("BUDGET155", lane, rows[lane]["nominal32_cpu_ns"], flush=True)
    result = {
        "schema": "origin155_cpu_calibration/v1",
        "binary_sha256": sha(BINARY),
        "panel_sha256": sha(OUT / "PANEL155.json"),
        "rule": "median five fresh32 logical calibration-root stop CPU; scale nominal cap/32; min1000ns",
        "equal_allin_cpu_claim": False,
        "lanes": rows,
    }
    write(BUDGET, result)
    budget_map.cache_clear()
    return result


def prepare():
    import gate155, fit155

    L.validate_panel(panel())
    models = read(D / "FROZEN_MODELS155.json")
    p = {
        "schema": "origin155_frozen_plan/v1",
        "parent": BASE,
        "source_commit": git("rev-parse", "HEAD"),
        "binary_sha256": sha(BINARY),
        "driver_sha256": sha(__file__),
        "helper_sha256": sha(L.__file__),
        "common_sha256": sha(D / "common155.py"),
        "gate_driver_sha256": sha(gate155.__file__),
        "fit_driver_sha256": sha(fit155.__file__),
        "gate_sha256": sha(RUN / "gate155/GATE155.json"),
        "blind_gate_sha256": sha(RUN / "gate155/BLIND155.json"),
        "gate_acquisition_manifest_sha256": sha(RUN / "gate155/ACQUISITIONS155.json"),
        "panel_sha256": sha(OUT / "PANEL155.json"),
        "calibration_sha256": sha(BUDGET),
        "contract_sha256": sha(CONTRACT),
        "scoring_sha256": sha(D / "NUMERICS155.md"),
        "input_amendment_sha256": sha(D / "INPUT_AMENDMENT155.json"),
        "frozen_models_manifest_sha256": sha(D / "FROZEN_MODELS155.json"),
        "frozen_models": {
            lane: {"F": sha(frozen_model(lane)), "epoch_D": sha(epoch_model(lane))}
            for lane in lanes()
        },
        "lanes": lanes(),
        "families": list(FAMILIES),
        "student_labels": list(LABELS),
        "seeds": list(SEEDS),
        "training": {
            "fits": 230,
            "updates": 48,
            "lr": 0.08,
            "gap_lambda": 0.25,
            "train_roots": 32,
            "reference_roots": 48,
            "reference_logical_cap": 128,
        },
        "cost": {
            "windows": 2,
            "cells_per_window": 1840,
            "contexts": [
                "repeat_root",
                "forward_descendant",
                "trained_epoch",
                "repeat8",
            ],
            "caps": [16, 32],
            "resource_modes": ["fixed_logical", "cpu"],
            "arms": list(ARMS),
        },
        "games": {
            "native_total": 506,
            "search": 138,
            "weight": 368,
            "opening_index": 0,
            "nominal_cap": 16,
            "wall_limit_seconds": 180,
        },
    }
    if PLAN.exists():
        old = read(PLAN)
        for k in p:
            if k != "source_commit":
                assert old[k] == p[k], ("plan changed", k)
    else:
        write(PLAN, p)
    print("PLAN155", sha(PLAN), flush=True)
    return p


def guard(require_release=True):
    import gate155, fit155

    p = read(PLAN)
    actual = {
        "binary_sha256": sha(BINARY),
        "driver_sha256": sha(__file__),
        "helper_sha256": sha(L.__file__),
        "common_sha256": sha(D / "common155.py"),
        "gate_driver_sha256": sha(gate155.__file__),
        "fit_driver_sha256": sha(fit155.__file__),
        "gate_sha256": sha(RUN / "gate155/GATE155.json"),
        "blind_gate_sha256": sha(RUN / "gate155/BLIND155.json"),
        "gate_acquisition_manifest_sha256": sha(RUN / "gate155/ACQUISITIONS155.json"),
        "panel_sha256": sha(OUT / "PANEL155.json"),
        "calibration_sha256": sha(BUDGET),
        "contract_sha256": sha(CONTRACT),
        "scoring_sha256": sha(D / "NUMERICS155.md"),
        "input_amendment_sha256": sha(D / "INPUT_AMENDMENT155.json"),
        "frozen_models_manifest_sha256": sha(D / "FROZEN_MODELS155.json"),
    }
    for k, v in actual.items():
        assert p[k] == v, ("frozen input changed", k)
    for lane, x in p["frozen_models"].items():
        assert x["F"] == sha(frozen_model(lane)) and x["epoch_D"] == sha(
            epoch_model(lane)
        )
    if require_release:
        r = read(D / "RELEASE155.json")
        assert (
            r["scientific_data"]
            and r["plan_sha256"] == sha(PLAN)
            and r["binary_sha256"] == p["binary_sha256"]
        )
    return p


def reference_proxy(state, r):
    rows = r["root_action_scores"]
    legal = state["legal"]
    assert len(rows) == len(legal) and rows
    q = []
    classes = collections.defaultdict(list)
    visited = 0
    for action, s in zip(legal, rows):
        assert (action["move_id"], action["policy_idx"]) == (
            s["move_id"],
            s["policy_idx"],
        )
        val = s["q"] if s["visits"] else r["root_value"]
        assert math.isfinite(val) and abs(val) <= 1.00001
        visited += s["visits"] > 0
        q.append(float(val))
        classes[action["policy_idx"]].append(float(val))
    mins = {i: min(v) for i, v in classes.items()}
    best = max(mins.values())
    qs = max(q)
    return {
        "typed": [
            {**m, "qhat": v, "visits": s["visits"], "imputed": s["visits"] == 0}
            for m, v, s in zip(legal, q, rows)
        ],
        "class_min": {str(i): v for i, v in mins.items()},
        "qstar": qs,
        "vstar": best,
        "alias_floor": qs - best,
        "visited_count": visited,
        "legal_count": len(rows),
        "visited_fraction": visited / len(rows),
        "fill_rule": "reference_root_value_for_unvisited",
        "uniform_true_score_error_bound": None,
        "perspective": "current_player_at_queried_state",
    }


def smoke(preplan=False):
    import gate155

    if not preplan:
        guard(False)
    fixture = gate155.fixture() if preplan else None
    result = []
    for lane in lanes():
        n = Native(RUN / "driver_smoke155" / f"{lane}.jsonl")
        m = frozen_model(lane)
        root = roots(lane, "calibration")[0]
        try:
            compared = {}
            for label in ARMS:
                n.open(lane, root["history"], root["initial_options"], features=True)
                L.same_state(n.state, root["state"])
                for _ in range(2):
                    r = n.search(
                        ARMS[label],
                        m,
                        8,
                        seed("smoke", lane),
                        resource="fixed_logical",
                        include_scores=True,
                        gate_force_off=label == "Z",
                        gate_path=fixture,
                    )
                compared[label] = r
                if r["gate_decision"]:
                    import gate155

                    gg = r["gate_decision"]
                    expected = gate155.predict(
                        read(fixture or gate_path155(ARMS[label])),
                        gg["feature_vector_used"],
                    )
                    assert abs(
                        gg["learned_score_ms"] - expected
                    ) <= 1e-10 + 1e-10 * abs(expected)
                proxy = reference_proxy(n.state, r)
                assert (
                    proxy["alias_floor"] >= 0
                    and proxy["visited_count"] <= proxy["legal_count"]
                )
            first = compared["F"]
            for r in compared.values():
                assert (
                    r["policy"] == first["policy"]
                    and r["chosen"] == first["chosen"]
                    and r["root_value"] == first["root_value"]
                )
            legacy = n.request(
                {
                    "cmd": "search",
                    "session_id": n.state["session_id"],
                    "state_version": n.state["state_version"],
                    "arm": "fresh153",
                    "model_path": str(m),
                    "iters": 8,
                    "seed": seed("smoke", lane),
                }
            )["search"]
            assert (
                legacy["policy"] == first["policy"]
                and legacy["chosen"] == first["chosen"]
                and legacy["root_value"] == first["root_value"]
            )
            net = L.load_net(m)
            inference = L.check_inference(net, n.state, first)
            tiny = n.search(
                "cpu_fresh155",
                m,
                8,
                seed("tiny", lane),
                cpu_budget_ns=1,
                include_scores=True,
            )
            assert (
                tiny["iterations"] == 0
                and tiny["stop_reason"] == "cpu_budget_root_minimum"
            )
            record = {
                "lane": lane,
                "fixed_logical_all_five_equal": True,
                "old153_equal": True,
                "inference": inference,
                "tiny_budget_reason": tiny["stop_reason"],
                "calls": {k: v["evaluator_calls"] for k, v in compared.items()},
            }
        finally:
            life = n.close()
        assert life["exit_code"] == 0
        record["native_process"] = life
        result.append(record)
        print("SMOKE155", lane, flush=True)
    write(
        D / ("DRIVER_PROBE155.json" if preplan else "DRIVER_SMOKE155.json"),
        {
            "status": "implementation_verified",
            "preplan_fixture": preplan,
            "plan_sha256": None if preplan else sha(PLAN),
            "binary_sha256": sha(BINARY),
            "lanes": result,
        },
    )


def teacher_lane(lane):
    c0 = time.process_time_ns()
    w0 = time.perf_counter_ns()
    guard()
    dest = OUT / "teachers" / f"{lane}.json"
    if dest.exists():
        assert read(dest)["plan_sha256"] == sha(PLAN)
        return {"lane": lane, "reused": True}
    queries = []
    lifetimes = {}
    m = frozen_model(lane)
    for label in ("F", "M", "G"):
        n = Native(OUT / "logs/teachers" / f"{lane}-{label}.jsonl")
        calls = []
        try:
            for root in roots(lane, "train"):
                n.open(lane, root["history"], root["initial_options"], features=True)
                L.same_state(n.state, root["state"])
                warm = [
                    n.search(ARMS[label], m, 32, seed("teacher", lane, root["id"]))
                    for _ in range(2)
                ]
                r = n.search(ARMS[label], m, 32, seed("teacher", lane, root["id"]))
                queries.append(
                    {
                        "root_id": root["id"],
                        "split": "train",
                        "arm": label,
                        "state_keys": root["keys"],
                        "warmups": warm,
                        "search": r,
                        "target": L.teacher_target(n.state, r),
                    }
                )
        finally:
            life = n.close()
        assert life["exit_code"] == 0
        lifetimes[label] = life
    ref = Native(OUT / "logs/teachers" / f"{lane}-reference.jsonl")
    try:
        for split in ("train", "calibration", "test"):
            for root in roots(lane, split):
                ref.open(lane, root["history"], root["initial_options"], features=True)
                L.same_state(ref.state, root["state"])
                r = ref.search(
                    "cpu_fresh155",
                    m,
                    128,
                    seed("reference", lane, root["id"]),
                    resource="fixed_logical",
                    include_scores=True,
                )
                queries.append(
                    {
                        "root_id": root["id"],
                        "split": split,
                        "arm": "reference",
                        "search": r,
                        "target": L.teacher_target(ref.state, r),
                        "proxy": reference_proxy(ref.state, r),
                    }
                )
    finally:
        life = ref.close()
    assert life["exit_code"] == 0
    lifetimes["reference"] = life
    result = {
        "schema": "origin155_teachers/v1",
        "lane": lane,
        "plan_sha256": sha(PLAN),
        "teacher_model": L.model_identity(m),
        "queries": queries,
        "lifetimes": lifetimes,
        "warmups_per_root": 2,
        "warmup_cost_included": True,
        "client_cpu_ns": time.process_time_ns() - c0,
        "allin_wall_ns": time.perf_counter_ns() - w0,
    }
    result["allin_cpu_ns"] = result["client_cpu_ns"] + sum(
        x["cpu_ns"] for x in lifetimes.values()
    )
    write(dest, result)
    print("TEACHER155", lane, len(queries), flush=True)
    return {"lane": lane, "queries": len(queries)}


def gap_tensors(proxies, actions):
    torch = L.torch_runtime()
    n = len(proxies)
    mask = torch.zeros((n, actions), dtype=torch.bool)
    gap = torch.zeros((n, actions))
    best = torch.zeros((n, actions), dtype=torch.bool)
    floor = torch.tensor([p["alias_floor"] for p in proxies])
    vstar = torch.tensor([p["vstar"] for p in proxies])
    for j, p in enumerate(proxies):
        for key, value in p["class_min"].items():
            i = int(key)
            assert 0 <= i < actions
            mask[j, i] = True
            gap[j, i] = p["vstar"] - value
            best[j, i] = value == p["vstar"]
    assert (
        bool(best.any(1).all()) and bool(mask.any(1).all()) and bool((floor >= 0).all())
    )
    return {"mask": mask, "gap": gap, "best": best, "floor": floor, "proxies": proxies}


def loss_parts(net, data, gaps, lam=0.0):
    torch = L.torch_runtime()
    x, mask, policy, value = data
    logits, prediction = net(x)
    assert bool((mask == gaps["mask"]).all())
    logprob = torch.log_softmax(logits.masked_fill(~mask, -1e9), 1)
    ce = -(policy.detach() * logprob).sum(1)
    mse = (prediction - value.detach()).square()
    zbest = logits.masked_fill(~gaps["best"], -1e9).max(1).values
    hinge = (
        (gaps["gap"] + logits - zbest[:, None]).masked_fill(~mask, -1e9).max(1).values
    )
    assert bool(torch.isfinite(hinge).all()) and bool((hinge >= -1e-6).all())
    objective = (ce + mse + lam * hinge).mean()
    assert bool(torch.isfinite(objective))
    return objective, ce.mean(), mse.mean(), hinge.mean(), logits


def measure(net, data, gaps):
    torch = L.torch_runtime()
    with torch.no_grad():
        base, ce, mse, h, logits = loss_parts(net, data, gaps, 0.0)
        chosen = logits.masked_fill(~gaps["mask"], -1e9).argmax(1).tolist()
        regret = [
            p["qstar"] - p["class_min"][str(i)] for p, i in zip(gaps["proxies"], chosen)
        ]
        # Report the class worst-member guarantee, not an asserted native decoder.
        zbest = logits.masked_fill(~gaps["best"], -1e9).max(1).values
        hv = (
            (gaps["gap"] + logits - zbest[:, None])
            .masked_fill(~gaps["mask"], -1e9)
            .max(1)
            .values
        )
        assert all(
            r <= float(f + hh) + 2e-6 for r, f, hh in zip(regret, gaps["floor"], hv)
        )
    return {
        "loss": float(base),
        "ce": float(ce),
        "mse": float(mse),
        "hinge_excess": float(h),
        "alias_floor": float(gaps["floor"].mean()),
        "raw_class_worst_member_proxy_regret": statistics.mean(regret),
        "reference_visited_fraction": statistics.mean(
            p["visited_fraction"] for p in gaps["proxies"]
        ),
    }


def actual_fit(net, data, gaps, mode, artifact_dir):
    from fit155 import actual_fit as fit

    return fit(net, data, gaps, mode, artifact_dir)


def fit_lane(lane):
    c0 = time.process_time_ns()
    w0 = time.perf_counter_ns()
    guard()
    torch = L.torch_runtime()
    tp = OUT / "teachers" / f"{lane}.json"
    teachers = read(tp)
    assert teachers["plan_sha256"] == sha(PLAN)
    actions = teachers["teacher_model"]["n_actions"]
    rows = teachers["queries"]
    refs = {q["root_id"]: q for q in rows if q["arm"] == "reference"}
    ordered = roots(lane, "train")
    gaps = gap_tensors([refs[r["id"]]["proxy"] for r in ordered], actions)
    index = {(q["root_id"], q["arm"]): q for q in rows}
    datasets = {
        label: L.tensors(
            [
                index[r["id"], "G" if label in ("D", "P") else label]["target"]
                for r in ordered
            ],
            actions,
        )
        for label in LABELS
    }
    held = {
        s: (
            L.tensors([refs[r["id"]]["target"] for r in roots(lane, s)], actions),
            gap_tensors([refs[r["id"]]["proxy"] for r in roots(lane, s)], actions),
        )
        for s in ("calibration", "test")
    }
    n = Native(OUT / "logs/inference" / f"{lane}.jsonl")
    receipts = []
    try:
        for sd in SEEDS:
            torch.manual_seed(sd)
            initial = L.Net(actions)
            init = L.write_model(model(lane, sd, "init"), initial, actions)
            for label in LABELS:
                dest = model(lane, sd, label)
                rp = dest.with_suffix(".fit.json")
                if rp.exists():
                    fit = read(rp)
                    assert (
                        fit["plan_sha256"] == sha(PLAN)
                        and fit["teacher_sha256"] == sha(tp)
                        and fit["final_sha256"] == sha(dest)
                    )
                    assert (
                        fit["initial_sha256"] == init["sha256"]
                        and fit["updates"] == 48
                        and fit["status"] == "completed"
                    )
                else:
                    net = copy.deepcopy(initial)
                    training = actual_fit(
                        net,
                        datasets[label],
                        gaps,
                        label,
                        OUT / "gradients" / lane / str(sd) / label,
                    )
                    identity = L.write_model(dest, net, actions)
                    assert (
                        training["changed_parameters"] > 0
                        and identity["sha256"] != init["sha256"]
                    )
                    root = roots(lane, "calibration")[0]
                    n.open(
                        lane, root["history"], root["initial_options"], features=True
                    )
                    r = n.search(
                        "cpu_fresh155",
                        dest,
                        1,
                        seed("inference", lane, sd, label),
                        resource="fixed_logical",
                    )
                    inference = L.check_inference(net, n.state, r)
                    fit = {
                        "schema": "origin155_fit/v1",
                        "status": "completed",
                        "lane": lane,
                        "seed": sd,
                        "arm": label,
                        "plan_sha256": sha(PLAN),
                        "teacher_sha256": sha(tp),
                        "initial_sha256": init["sha256"],
                        "final_sha256": identity["sha256"],
                        "model_path": str(dest),
                        "inference": inference,
                        "torch_version": torch.__version__,
                        "threads": torch.get_num_threads(),
                        "selection": "fixed_final_update",
                        "heldout_reference": {
                            s: measure(net, *data) for s, data in held.items()
                        },
                        "initial_heldout_reference": {
                            s: measure(initial, *data) for s, data in held.items()
                        },
                        **training,
                    }
                    write(rp, fit)
                receipts.append(fit)
        root = ordered[0]
        n.open(lane, root["history"], root["initial_options"], features=True)
        before = n.search(
            "cpu_memory155",
            model(lane, SEEDS[0], "init"),
            8,
            seed("epoch", lane),
            resource="fixed_logical",
        )
        after = n.search(
            "cpu_memory155",
            model(lane, SEEDS[0], "D"),
            8,
            seed("epoch", lane),
            resource="fixed_logical",
        )
        assert (
            before["model_digest"] != after["model_digest"]
            and after["root_evaluator_calls"] == 1
        )
        assert after["memory"]["stale_evaluator_hits"] == 0
        write(
            OUT / "epochs" / f"{lane}.json",
            {
                "status": "implementation_verified",
                "before": before,
                "after": after,
                "plan_sha256": sha(PLAN),
            },
        )
    finally:
        life = n.close()
    assert life["exit_code"] == 0
    aliases = [
        {
            "seed": sd,
            "comparison": a + "/" + b,
            "equal": sha(model(lane, sd, a)) == sha(model(lane, sd, b)),
        }
        for sd in SEEDS
        for a, b in (("M", "F"), ("G", "F"), ("D", "G"), ("P", "G"), ("P", "D"))
    ]
    write(
        OUT / "fits" / f"{lane}.json",
        {
            "lane": lane,
            "plan_sha256": sha(PLAN),
            "fits": receipts,
            "aliases": aliases,
            "native_process": life,
            "allin_cpu_ns": life["cpu_ns"] + time.process_time_ns() - c0,
            "allin_wall_ns": time.perf_counter_ns() - w0,
        },
    )
    print("FIT155", lane, len(receipts), flush=True)
    return {"lane": lane, "fits": len(receipts)}


def cost_specs(window=0):
    out = []
    for i, lane in enumerate(lanes()):
        for j, context in enumerate(
            ("repeat_root", "forward_descendant", "trained_epoch", "repeat8")
        ):
            for k, cap in enumerate((16, 32)):
                for ri, resource in enumerate(("fixed_logical", "cpu")):
                    labels = list(ARMS)
                    offset = (i + j + k + ri + 2 * window) % 5
                    labels = labels[offset:] + labels[:offset]
                    for label in labels:
                        out.append(
                            {
                                "lane": lane,
                                "context": context,
                                "cap": cap,
                                "resource": resource,
                                "arm": label,
                                "window": window,
                                "id": f"w{window}-{lane}-{context}-{cap}-{resource}-{label}",
                            }
                        )
    assert len(out) == 1840
    return out


def cost_one(cell):
    dest = RUN / "cost155" / f"{cell['id']}.json"
    if dest.exists():
        old = read(dest)
        assert old["plan_sha256"] == sha(PLAN) and old["status"] == "completed"
        return {"id": cell["id"], "reused": True}
    lane, ctx, cap, label, resource = (
        cell[k] for k in ("lane", "context", "cap", "arm", "resource")
    )
    root = roots(lane, "calibration")[0]
    c0 = time.process_time_ns()
    w0 = time.perf_counter_ns()
    n = Native(RUN / "cost155/logs" / f"{cell['id']}.jsonl")
    queries = []
    failure = None
    try:
        n.open(lane, root["history"], root["initial_options"], features=True)
        queries.append(
            n.search(
                ARMS[label],
                frozen_model(lane),
                cap,
                seed("cost", lane, ctx, cap),
                resource=resource,
                gate_force_off=label == "Z",
            )
        )
        if ctx == "forward_descendant":
            n.step(n.state["legal"][0]["move_id"], features=True)
        m = epoch_model(lane) if ctx == "trained_epoch" else frozen_model(lane)
        for _ in range(7 if ctx == "repeat8" else 1):
            queries.append(
                n.search(
                    ARMS[label],
                    m,
                    cap,
                    seed("cost", lane, ctx, cap),
                    resource=resource,
                    gate_force_off=label == "Z",
                )
            )
    except Exception as e:
        failure = {
            "classification": "runtime_or_implementation",
            "error": repr(e),
            "traceback": traceback.format_exc(),
        }
    finally:
        life = n.close()
    result = {
        "schema": "origin155_cost/v1",
        "cell": cell,
        "plan_sha256": sha(PLAN),
        "binary_sha256": sha(BINARY),
        "queries": queries,
        "failure": failure,
        "native_process": life,
        "client_cpu_ns": time.process_time_ns() - c0,
        "allin_wall_ns": time.perf_counter_ns() - w0,
        "status": "completed"
        if failure is None and life["exit_code"] == 0
        else "error",
        "physical_calls": sum(q["evaluator_calls"] for q in queries),
        "logical_iterations": sum(q["iterations"] for q in queries),
    }
    result["allin_cpu_ns"] = life["cpu_ns"] + result["client_cpu_ns"]
    write(dest, result)
    assert result["status"] == "completed", (cell, failure, life)
    return {"id": cell["id"], "status": "completed"}


def game_specs():
    out = []
    for lane in lanes():
        root = roots(lane, "play")[0]
        for kind, contrasts, seeds in (
            ("search", (("M", "F"), ("G", "F"), ("C", "F")), (0,)),
            ("weight", (("M", "F"), ("G", "F"), ("D", "G"), ("P", "D")), SEEDS),
        ):
            for a, b in contrasts:
                for sd in seeds:
                    for side in (1, -1):
                        out.append(
                            {
                                "id": f"{kind}-{a}{b}-{lane}-{sd}-{side}",
                                "lane": lane,
                                "kind": kind,
                                "comparison": a + "/" + b,
                                "candidate": a,
                                "baseline": b,
                                "seed": sd,
                                "candidate_player": side,
                                "opening_index": 0,
                                "opening": root,
                            }
                        )
    assert len(out) == 506
    return out


def game_one(spec):
    dest = OUT / "games" / f"{spec['id']}.json"
    if dest.exists():
        assert read(dest)["plan_sha256"] == sha(PLAN)
        return {"id": spec["id"], "reused": True}
    lane = spec["lane"]
    side = spec["candidate_player"]
    kind = spec["kind"]
    sd = spec["seed"]
    models = (
        {
            side: model(lane, sd, spec["candidate"]),
            -side: model(lane, sd, spec["baseline"]),
        }
        if kind == "weight"
        else {1: frozen_model(lane), -1: frozen_model(lane)}
    )
    ids = {str(k): L.model_identity(v) for k, v in models.items()}
    alias = kind == "weight" and ids["1"]["sha256"] == ids["-1"]["sha256"]
    if kind == "weight":
        for m in models.values():
            fit = read(m.with_suffix(".fit.json"))
            assert (
                fit["status"] == "completed"
                and fit["updates"] == 48
                and fit["final_sha256"] == sha(m)
            )
    c0 = time.process_time_ns()
    w0 = time.perf_counter_ns()
    deadline = time.monotonic() + 180
    n = Native(OUT / "logs/games" / f"{spec['id']}.jsonl")
    state = None
    result = {
        "schema": "origin155_game/v1",
        "id": spec["id"],
        "spec": spec,
        "plan_sha256": sha(PLAN),
        "model_identities": ids,
        "alias_null_control": alias,
        "strength_credit_eligible": not alias,
        "moves": [],
        "overlap_encounters": [],
        "status": "running",
        "candidate_outcome": None,
    }
    keys_by_split = {
        s: {
            k: {r["keys"][k] for r in roots(lane, s) if r["keys"][k] is not None}
            for k in ("full", "feature", "semantic")
        }
        for s in ("train", "calibration", "test")
    }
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
        for ply in range(128 if family(lane) == "go" else 120):
            if state["terminal"] or time.monotonic() >= deadline:
                break
            keys = L.root_keys(state)
            matches = {
                s: [k for k, v in keys.items() if v is not None and v in tab[k]]
                for s, tab in keys_by_split.items()
            }
            if any(matches.values()):
                result["overlap_encounters"].append(
                    {"ply": ply, "keys": keys, "matches": matches}
                )
            player = state["current_player"]
            label = (
                (spec["candidate"] if player == side else spec["baseline"])
                if kind == "search"
                else "F"
            )
            r = n.search(
                ARMS[label],
                models[player],
                16,
                seed("game", lane, sd, ply, player),
                deadline,
            )
            chosen = r["chosen"]
            assert any(
                q["move_id"] == chosen["move_id"]
                and q["policy_idx"] == chosen["policy_idx"]
                for q in state["legal"]
            )
            result["moves"].append(
                {
                    "ply": ply,
                    "player": player,
                    "arm": ARMS[label],
                    "history": state["history"],
                    "state_keys": keys,
                    "search": r,
                }
            )
            state = n.step(chosen["move_id"], features=True, deadline=deadline)
        result.update(
            L.outcome_record(
                state,
                side,
                "wall_limit" if time.monotonic() >= deadline else "ply_limit",
            )
        )
    except TimeoutError as e:
        result.update(
            status="censored",
            candidate_outcome=None,
            stop_reason="wall_limit",
            error=str(e),
        )
    except Exception as e:
        result.update(
            status="error",
            candidate_outcome=None,
            stop_reason="execution_error",
            error=repr(e),
            traceback=traceback.format_exc(),
        )
    finally:
        life = n.close()
    result.update(
        native_process=life,
        allin_cpu_ns=life["cpu_ns"] + time.process_time_ns() - c0,
        allin_wall_ns=time.perf_counter_ns() - w0,
        last_state=state,
    )
    L.invalidate_failed_exit(result, life["exit_code"])
    result.update(L.count_answered_evaluations(n.operations, n.pending))
    write(dest, result)
    print(
        "GAME155", spec["id"], result["status"], result["candidate_outcome"], flush=True
    )
    return {"id": spec["id"], "status": result["status"]}


def jobs(fn, items, workers=1):
    assert 1 <= workers <= 2
    if workers == 1:
        return [fn(x) for x in items]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, items))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "stage",
        choices=(
            "copy_models",
            "panel",
            "calibrate",
            "prepare",
            "smoke",
            "probe",
            "teachers",
            "fit",
            "cost",
            "games",
        ),
    )
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--window", type=int, default=0)
    ap.add_argument("--lanes", default="")
    a = ap.parse_args()
    selected = a.lanes.split(",") if a.lanes else lanes()
    assert set(selected) <= set(lanes())
    if a.stage == "copy_models":
        copy_models()
        return
    if a.stage == "panel":
        generate_panel()
        return
    if a.stage == "calibrate":
        calibrate()
        return
    if a.stage == "prepare":
        prepare()
        return
    if a.stage == "smoke":
        smoke()
        return
    if a.stage == "probe":
        smoke(True)
        return
    guard()
    start = time.perf_counter_ns()
    c0 = time.process_time_ns()
    if a.stage == "teachers":
        result = jobs(teacher_lane, selected, a.workers)
    elif a.stage == "fit":
        result = jobs(fit_lane, selected, a.workers)
    elif a.stage == "cost":
        assert a.workers == 1 and a.window in (0, 1)
        items = [x for x in cost_specs(a.window) if x["lane"] in selected]
        result = []
        for i, x in enumerate(items):
            result.append(cost_one(x))
            if (i + 1) % 64 == 0:
                print("COST155", a.window, i + 1, len(items), flush=True)
    else:
        result = jobs(
            game_one, [x for x in game_specs() if x["lane"] in selected], a.workers
        )
    write(
        OUT / "phase_runs" / f"{a.stage}-{a.window}-{time.time_ns()}.json",
        {
            "stage": a.stage,
            "window": a.window,
            "workers": a.workers,
            "plan_sha256": sha(PLAN),
            "results": result,
            "coordinator_cpu_ns": time.process_time_ns() - c0,
            "wall_ns": time.perf_counter_ns() - start,
        },
    )
    print("COMPLETED155", a.stage, len(result), flush=True)


if __name__ == "__main__":
    sys.modules["research155"] = sys.modules[__name__]
    main()
