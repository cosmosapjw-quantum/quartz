#!/usr/bin/env python3
"""Independent raw external receipt reconciliation, without engine execution."""

from pathlib import Path
import collections, hashlib, json, math

ROOT = Path("/home/cosmosapjw/quantum/research/quartz_origin154_cpu_memory_20261205")
D = ROOT / "docs/research/quartz_origin154_cpu_memory_20261205"
RUN = ROOT.parent / "quartz_origin154_cpu_memory_run_20261205"
OUT = RUN / "external154"


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    plan = read(OUT / "PLAN.json")
    binding = read(OUT / "BINDINGS.json")
    models = read(D / "FROZEN_MODELS154.json")
    assert len(plan["cells"]) == plan["planned_games"] == 76
    assert len({c["id"] for c in plan["cells"]}) == 76
    ps = sha(OUT / "PLAN.json")
    bs = sha(OUT / "BINDINGS.json")
    counts = collections.Counter()
    groups = collections.defaultdict(collections.Counter)
    raw = {}
    queries = gate_calls = evaluations = actual_starts = 0
    gate_cost = 0
    process_cost = 0
    model_lanes = set()
    scored = {
        "TERMINAL_NATIVE",
        "TERMINAL_NATIVE_AND_OPENSPIEL",
        "TERMINAL_GNU_ADJUDICATED",
        "EXTERNAL_RESIGNATION",
    }
    spawned = {
        "Stockfish",
        "GNU Go",
        "MoHex",
        "Rapfi",
        "NN7_X1_policy",
        "Rapfi_NNUE_policy",
    }
    for cell in plan["cells"]:
        path = OUT / (cell["id"] + ".json")
        r = read(path)
        raw[cell["id"]] = sha(path)
        assert (
            r["cell"] == cell and r["plan_sha256"] == ps and r["binding_sha256"] == bs
        )
        assert r["source_binding"] == binding["source_binding"]
        assert r["binary_sha256"] == plan["locks"][str(RUN / "mcts_demo154")]
        lane = cell["lane"]
        model_lanes.add(lane)
        model = RUN / "frozen_models" / (lane + ".bin")
        assert (
            r["model_sha256"]
            == sha(model)
            == models["lanes"][lane]["R"]["sha256"]
            == binding["models"][lane]["sha256"]
        )
        assert r["fit_receipt_sha256"] == binding["models"][lane]["fit_receipt_sha256"]
        assert r["native_process_started"] is True
        actual_starts += 1
        assert (
            r["native_exitcode"] == 0 and r["native_process_lifetime"]["exit_code"] == 0
        )
        if cell["engine"] in spawned:
            assert r["external_exitcode"] == 0
        assert "native_close_error" not in r and "external_close_error" not in r
        assert r["physical_evaluator_calls_unknown"] is False
        sign = 1 if cell["own_first"] else -1
        assert r["native_player_sign"] == sign
        state = r["final_native_state"]
        value = r["native_wdl"]
        status = r["status"]
        if status in scored:
            assert value in (-1, 0, 1)
            if status == "EXTERNAL_RESIGNATION":
                assert (
                    value == 1
                    and r["resignation_player"] == state["current_player"] == -sign
                    and not state["terminal"]
                )
            else:
                assert state["terminal"] and not state.get("metadata", {}).get(
                    "japanese_cycle_void"
                )
                outcome = state["outcome_first"]
                if status == "TERMINAL_GNU_ADJUDICATED":
                    adj = r["adjudication"]
                    assert adj["board_agreement"] is True
                    assert r["native_raw_wdl"] == outcome * sign and r[
                        "score_disagreement"
                    ] == (adj["outcome_first"] != outcome)
                    outcome = adj["outcome_first"]
                assert value == outcome * sign
                if status == "TERMINAL_NATIVE_AND_OPENSPIEL":
                    ref = r["referee"]
                    assert (
                        ref["terminal"]
                        and ref["returns"] == [outcome, -outcome]
                        and ref["full_transcript_legal_player_agreed"]
                    )
        else:
            assert value is None
            if status in ["CENSORED_PLY", "CENSORED_WALL"]:
                assert not state["terminal"]
        counts[status] += 1
        outcome_name = (
            "W" if value == 1 else "L" if value == -1 else "D" if value == 0 else "U"
        )
        counts[outcome_name] += 1
        groups[cell["engine"] + "|" + cell["arm"]][outcome_name] += 1
        history = list(r["opening"])
        assert history == plan["openings"][lane]
        assert r["opening_replay_completed"] and r["opening_replay_history"] == history
        for move in r["moves"]:
            history.append(move["action"]["move_id"])
            assert move["after"]["history"] == history
            if move["native_turn"]:
                assert move["receipt"]["native_search"]["chosen"] == move["action"]
            elif cell["engine"] == "Pons":
                assert move["receipt"]["raw"]["returncode"] == 0
            elif cell["panel"] == "specialist":
                assert (
                    move["receipt"]["method"] == "NN-only/no-search"
                    and move["receipt"]["search_calls"] == 0
                )
        assert r["history"] == state["history"] == history
        cell_evals = cell_gates = cell_gate_cost = 0
        for op in r["native_operations"]:
            if op["cmd"] != "search" or not op["receipt"].get("ok"):
                continue
            q = op["receipt"]["search"]
            queries += 1
            cell_evals += q["evaluator_calls"]
            assert (
                q["arm"] == cell["arm"]
                and q["requested_iters"] == q["physical_cap"] == 4096
                and q["logical_limit"] == 256
            )
            assert q["cpu_budget_ns"] == plan["native_cpu_budgets_ns"][lane]
            assert (
                q["evaluator_calls"]
                == q["root_evaluator_calls"] + q["iteration_evaluator_calls"]
                == q["physical_budget_used"]
            )
            assert q["iterations"] == q["root_visits"] == q["work_tokens_used"]
            assert q["evaluator_calls"] <= 4096 and q["iterations"] <= 256
            assert (
                q["memory"]["stale_evaluator_hits"]
                == q["memory"]["historical_visits_imported"]
                == 0
            )
            assert q["cpu_threshold_overrun_ns"] == max(
                0, q["cpu_used_at_stop_ns"] - q["cpu_budget_ns"]
            )
            gate = q.get("gate_decision")
            if cell["arm"] == "cpu_gate154":
                assert gate is not None and gate["gate_sha256"] == sha(
                    RUN / "gate154/GATE154.json"
                )
                assert (
                    gate["memory_admit"]
                    == q["memory_admit"]
                    == (gate["score_cpu_ns"] > 0)
                )
                cell_gates += 1
                cell_gate_cost += gate["client_cpu_ns"]
            else:
                assert gate is None and q["memory_admit"] is False
        assert cell_evals == r["answered_physical_evaluator_calls"]
        assert (
            cell_gates == r["answered_gate_inferences"]
            and cell_gate_cost == r["answered_gate_client_cpu_ns"]
        )
        evaluations += cell_evals
        gate_calls += cell_gates
        gate_cost += cell_gate_cost
        process_cost += r["native_process_lifetime"]["cpu_ns"]
    out = {
        "schema": "origin154_independent_external_review/v1",
        "status": "implementation_verified",
        "plan_sha256": ps,
        "binding_sha256": bs,
        "reviewer_script_sha256": sha(Path(__file__)),
        "adapter_sha256": sha(D / "external154.py"),
        "asset_helper_sha256": sha(D / "asset_snapshot154.py"),
        "owner_audit_sha256": sha(OUT / "AUDIT154.json"),
        "owner_summary_sha256": sha(OUT / "SUMMARY.json"),
        "actual_game_starts": actual_starts,
        "native_queries": queries,
        "known_evaluator_calls": evaluations,
        "gate_inferences": gate_calls,
        "nested_gate_client_cpu_ns": gate_cost,
        "native_process_lifetime_cpu_ns": process_cost,
        "historical_model_lanes": len(model_lanes),
        "counts": dict(counts),
        "engine_arm_counts": {k: dict(v) for k, v in groups.items()},
        "raw_id_sha256": raw,
        "scientific_games_created_by_review": 0,
        "scope": "76 immutable receipts; no replay, new efficacy trial, or calibrated strength inference.",
    }
    dest = D / "EVIDENCE_REVIEW154_EXTERNAL.json"
    dest.write_text(json.dumps(out, sort_keys=True, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in out.items()
                if k not in ["raw_id_sha256", "engine_arm_counts"]
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
