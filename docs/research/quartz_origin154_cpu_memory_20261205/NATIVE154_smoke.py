"""Native154 real SmallNet/protocol smoke; no training or strength claim."""

from pathlib import Path
import hashlib, json, math, os, sys, time

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
RUN = ROOT.parent / "quartz_origin154_cpu_memory_run_20261205"
PARENT = ROOT.parent / "quartz_origin153_demand_memory_run_20261204"
sys.path.insert(
    0, str(ROOT / "docs/research/quartz_origin152_adaptive_memory_20261204")
)
import learning152 as L

sys.path.insert(0, str(D))
from common154 import env

L.ENV = env()
BINARY = RUN / "mcts_demo154"
PENDING = ROOT.parent / "quartz_origin154_native_pending_20261205"
PENDING.mkdir(exist_ok=True)


def validate(state, r, cap, logical, budget, admit, scores=True):
    assert (
        r["requested_iters"] == cap
        and r["physical_cap"] == cap
        and r["logical_limit"] == logical
    )
    assert r["cpu_budget_ns"] == budget and r["memory_admit"] == admit
    assert r["iterations"] == r["root_visits"] == r["work_tokens_used"] <= logical
    assert r["evaluator_calls"] == r["physical_budget_used"] <= cap
    assert (
        r["evaluator_calls"]
        == r["root_evaluator_calls"] + r["iteration_evaluator_calls"]
    )
    assert r["revalidation_forwards"] == 0
    for k in (
        "initial_live_visits",
        "initial_live_w",
        "initial_live_m2",
        "historical_visits_imported",
        "stale_evaluator_hits",
    ):
        assert r["memory"][k] == 0, (k, r["memory"][k])
    if state["terminal"]:
        assert (
            r["stop_reason"] == "native_terminal"
            and r["iterations"] == r["evaluator_calls"] == 0
        )
        assert (
            r["model_load_policy"] == "skipped_terminal"
            and not r["cpu_controller_applicable"]
        )
        assert r["chosen"] is None and r["policy"] == []
    else:
        assert r["cpu_controller_applicable"]
        assert r["cpu_threshold_overrun_ns"] == max(
            0, r["cpu_used_at_stop_ns"] - budget
        )
        assert r["cpu_condition_met"] == (r["cpu_used_at_stop_ns"] >= budget)
        assert r["physical_condition_met"] == (r["evaluator_calls"] >= cap)
        assert r["logical_condition_met"] == (r["iterations"] >= logical)
        expected = (
            (
                "cpu_budget_root_minimum"
                if r["iterations"] == 0
                else "cpu_budget_exhausted"
            )
            if r["cpu_condition_met"]
            else "physical_safety_cap"
            if r["physical_condition_met"]
            else "logical_safety_cap"
        )
        assert r["stop_reason"] == expected, (r["stop_reason"], expected)
        if r["iterations"]:
            assert (
                r["max_completed_quantum_cpu_ns"]
                >= r["final_completed_quantum_cpu_ns"]
                > 0
            )
            if r["cpu_condition_met"]:
                assert (
                    r["cpu_threshold_overrun_ns"] <= r["final_completed_quantum_cpu_ns"]
                )
        else:
            assert (
                r["max_completed_quantum_cpu_ns"]
                == r["final_completed_quantum_cpu_ns"]
                == 0
            )
        assert r["post_stop_cpu_ns"] >= r["retirement_cpu_ns"] + r["tree_drop_cpu_ns"]
    if scores:
        rows = r["root_action_scores"]
        legal = state["legal"]
        assert [(x["move_id"], x["policy_idx"]) for x in rows] == [
            (x["move_id"], x["policy_idx"]) for x in legal
        ]
        assert r["root_action_scores_legal_count"] == len(legal)
        assert r["root_action_scores_visited_count"] == sum(
            x["visits"] > 0 for x in rows
        )
        assert sum(x["visits"] for x in rows) == r["root_visits"]
        for row in rows:
            assert (row["q"] is None) == (row["visits"] == 0)
            if row["q"] is not None:
                assert math.isfinite(row["q"]) and abs(row["q"]) <= 1.00001
        assert r["root_action_scores_perspective"] == "current_player_at_queried_state"
    return r


def search(n, arm, model, logical=16, cap=4096, budget=10**12, admit=None, scores=True):
    v = {
        "cmd": "search",
        "session_id": n.state["session_id"],
        "state_version": n.state["state_version"],
        "arm": arm,
        "model_path": str(model),
        "iters": cap,
        "logical_limit": logical,
        "cpu_budget_ns": budget,
        "include_root_action_scores": scores,
        "seed": 1540601,
    }
    if admit is not None:
        v["memory_admit"] = admit
    response = n.request(v)
    L.same_state(n.state, response, features=False)
    enabled = (arm == "cpu_memory154") or (arm == "cpu_gate154" and admit)
    return validate(
        n.state, response["search"], cap, logical, budget, bool(enabled), scores
    )


def main():
    c0 = time.process_time_ns()
    w0 = time.perf_counter_ns()
    results = []
    lifetimes = []
    for lane in ("tictactoe", "chess", "go5_cn", "gomoku7", "gravity_connect4", "hex5"):
        model = PARENT / "learning153/models" / lane / "1535101/R.bin"
        identity = L.model_identity(model)
        n = L.Native(binary=BINARY, log=PENDING / f"{lane}.jsonl")
        try:
            state = n.open(lane, features=True)
            warm = search(n, "cpu_memory154", model)
            off = search(n, "cpu_gate154", model, admit=False)
            on = search(n, "cpu_gate154", model, admit=True)
            fresh = search(n, "cpu_fresh154", model)
            legacy = n.request(
                {
                    "cmd": "search",
                    "session_id": state["session_id"],
                    "state_version": state["state_version"],
                    "arm": "fresh153",
                    "iters": 16,
                    "model_path": str(model),
                    "seed": 1540601,
                }
            )["search"]
            for candidate in (warm, off, on, legacy):
                for k in ("policy", "chosen", "root_value"):
                    assert candidate[k] == fresh[k], (lane, k)
            assert (
                off["memory"]["lookup_requests"] == off["memory"]["retired_nodes"] == 0
            )
            assert (
                on["root_evaluator_calls"] == 0
                and on["memory"]["compatible_evaluator_hits"] > 0
            )
            assert (
                fresh["model_bytes"] == identity["bytes"]
                and fresh["model_digest"] == identity["native_digest"]
            )
            inference = L.check_inference(L.load_net(model), n.state, fresh)
            tiny = search(n, "cpu_fresh154", model, budget=1)
            assert (
                tiny["iterations"] == 0
                and tiny["root_evaluator_calls"] == 1
                and tiny["stop_reason"] == "cpu_budget_root_minimum"
            )
            timed = search(
                n,
                "cpu_fresh154",
                model,
                logical=256,
                budget=max(1000, 2 * fresh["cpu_used_at_stop_ns"]),
            )
            results.append(
                {
                    "lane": lane,
                    "model": identity,
                    "inference": inference,
                    "equal_logical_fresh_memory_gate_and_153": True,
                    "gate_off_lookups": off["memory"]["lookup_requests"],
                    "compatible_hits_after_off": on["memory"][
                        "compatible_evaluator_hits"
                    ],
                    "tiny": {
                        k: tiny[k]
                        for k in (
                            "iterations",
                            "evaluator_calls",
                            "stop_reason",
                            "initialization_cpu_ns",
                            "cpu_threshold_overrun_ns",
                        )
                    },
                    "timed": {
                        k: timed[k]
                        for k in (
                            "iterations",
                            "evaluator_calls",
                            "stop_reason",
                            "cpu_used_at_stop_ns",
                            "initialization_cpu_ns",
                            "final_completed_quantum_cpu_ns",
                            "cpu_threshold_overrun_ns",
                            "post_stop_cpu_ns",
                        )
                    },
                    "typed_rows": fresh["root_action_scores_legal_count"],
                    "visited_rows": fresh["root_action_scores_visited_count"],
                }
            )
        finally:
            life = n.close()
            lifetimes.append(life)
            assert life["exit_code"] == 0
        print("NATIVE154_SMOKE_LANE", lane, flush=True)
    n = L.Native(binary=BINARY, log=PENDING / "terminal.jsonl")
    try:
        n.open("tictactoe", [0, 3, 1, 4, 2], features=True)
        terminal = search(n, "cpu_gate154", "/no-such-model154", budget=1, admit=False)
        try:
            search(n, "cpu_fresh154", "/no-such-model154", budget=0)
        except L.ContractError:
            assert "cpu_budget_ns" in n.last_response["error"]
        else:
            raise AssertionError("invalid zero budget accepted")
    finally:
        life = n.close()
        lifetimes.append(life)
        assert life["exit_code"] == 0
    logs = RUN / "native154/smoke_logs"
    # All native processes are closed before files become backup-visible.
    logs.mkdir(parents=True, exist_ok=True)
    for p in list(PENDING.iterdir()):
        if p.is_file():
            os.replace(p, logs / p.name)
    result = {
        "schema": "origin154_native_smoke/v1",
        "status": "implementation_verified",
        "binary_sha256": L.sha(BINARY),
        "script_sha256": L.sha(__file__),
        "results": results,
        "terminal_model_skip": True,
        "invalid_terminal_cpu_before_model": True,
        "native_processes": lifetimes,
        "client_cpu_ns": time.process_time_ns() - c0,
        "wall_ns": time.perf_counter_ns() - w0,
        "limits": "real native model/protocol invariants only; no performance, training or playing claim",
    }
    L.save(D / "NATIVE154_SMOKE.json", result)
    print(
        "NATIVE154_SMOKE_COMPLETE",
        json.dumps({"lanes": len(results), "binary_sha256": result["binary_sha256"]}),
        flush=True,
    )


if __name__ == "__main__":
    main()
