#!/usr/bin/env python3
"""Apply only the nine prospective156 allocation rules to reconciled raw data."""

from pathlib import Path
import json
import math
import statistics
from common156 import D, ROOT, RUN, read, write, sha
import harness156 as H


def identity_check(item):
    path = Path(item["path"]).resolve(strict=True)
    assert path.is_relative_to(ROOT.resolve()) or path.is_relative_to(RUN.resolve())
    assert sha(path) == item["sha256"]
    return path


def raw_key(path):
    path = Path(path).resolve(strict=True)
    if path.is_relative_to(RUN.resolve()):
        return "RUN:" + str(path.relative_to(RUN.resolve()))
    assert path.is_relative_to(ROOT.resolve())
    return "CODE:" + str(path.relative_to(ROOT.resolve()))


def register_raw(raw, item):
    path = identity_check(item)
    key = raw_key(path)
    if key in raw:
        assert Path(raw[key]) == path
    raw[key] = str(path)


def paired_score(rows, score_key, expected_count, lanes):
    assert len(rows) == expected_count and {x["lane"] for x in rows} == set(lanes)
    return H.macro(
        rows, score_key, ("tictactoe", "chess", "go", "gomoku", "connect4", "hex")
    )


def main():
    import research156 as R

    plan = R.guard()
    results_path = D / "RESULTS156.json"
    results = read(results_path)
    rules_path = D / "HARNESS_RULES156.json"
    rules = read(rules_path)
    assert results["campaign_coverage_complete"] and results["windows"] == 2
    assert (
        results["cost_cells"] == 4232
        and results["training"]["fits"] == 368
        and results["native_game_total"] == 736
    )
    for key in ("plan_sha256", "binary_sha256", "panel_sha256", "scoring_sha256"):
        assert results[key] == (sha(R.PLAN) if key == "plan_sha256" else plan[key])
    assert (
        sha(rules_path)
        == plan["allocation_rules_sha256"]
        == results["allocation_rules_sha256"]
    )
    main_pairs = read(D / "COST_PAIRS156_ALL.json")
    binding_pairs = read(D / "BINDING_PAIRS156_ALL.json")
    learning = read(D / "LEARNING_PAIRS156_ALL.json")
    before_path = D / "HARNESS_PREEMPIRICAL156.json"
    if before_path.exists():
        initial = read(before_path)
        assert initial["results_sha256"] == sha(results_path) and initial[
            "rules_sha256"
        ] == sha(rules_path)
        assert initial["updater_sha256"] == sha(__file__)
        before = initial["harness"]
    else:
        before = read(D / "MATHHARNESS156.json")
        assert not any(
            x.get("kind") == "empirical" for x in before["evidence"].values()
        )
        write(
            before_path,
            {
                "results_sha256": sha(results_path),
                "rules_sha256": sha(rules_path),
                "updater_sha256": sha(__file__),
                "harness": before,
            },
        )
    # Source-bound atomic registration persists after each event. A retry must
    # acknowledge the exact completed event; it cannot credit it a second time.
    events = []
    blocked = []
    for rule in rules["events"]:
        eid = rule["id"]
        raw = {}
        metrics = {"rule": rule, "supporting_sources": {}}
        context = {
            k: results[k]
            for k in ("plan_sha256", "binary_sha256", "scoring_sha256", "panel_sha256")
        }
        context.update(
            rules_sha256=sha(rules_path),
            namespace=rule["namespace"],
            contrast=rule["contrast"],
            resource_estimand=rule["resource_estimand"],
        )
        if eid in ("binding_cost", "trace_cost"):
            pairs = binding_pairs if eid == "binding_cost" else main_pairs
            rows = [
                x
                for x in pairs
                if x["comparison"] == rule["contrast"]
                and x["resource"] == "fixed_logical"
            ]
            count = 184 if eid == "binding_cost" else 276
            assert len(rows) == count and all(x["fixed_logical_parity"] for x in rows)
            assert {x["window"] for x in rows} == {0, 1}
            groups = {}
            for row in rows:
                groups.setdefault(row["semantic_id"], []).append(row)
                register_raw(raw, row["candidate_raw"])
                register_raw(raw, row["baseline_raw"])
            reduced = []
            for key, values in groups.items():
                assert sorted(x["window"] for x in values) == [0, 1]
                reduced.append(
                    {
                        "lane": values[0]["lane"],
                        "family": values[0]["family"],
                        "score": -statistics.mean(x["log2_cpu_ratio"] for x in values),
                    }
                )
            score, families = paired_score(reduced, "score", count // 2, R.lanes())
            metrics.update(
                measurements=count,
                paired_contexts=count // 2,
                family_scores=families,
                repeated_windows_are_independent_trials=False,
                macro_complete_cpu_geomean_ratio=2 ** (-score),
            )
        elif eid in ("Q_fit_cost", "Q_heldout", "trace_heldout"):
            rows = [x for x in learning if x["comparison"] == rule["contrast"]]
            assert len(rows) == 46
            scored = []
            for row in rows:
                assert row["same_initial"] and row["same_reference"]
                if eid.startswith("Q_"):
                    assert row["same_teacher_targets"]
                for role in ("candidate_raw", "baseline_raw"):
                    source = row[role]
                    # The empirical component is the completed fit. Its teacher,
                    # init, model, archive and guard are supporting provenance,
                    # not six additional trials on the same fitted model.
                    register_raw(raw, source["fit"])
                    for item in source.values():
                        path = identity_check(item)
                        metrics["supporting_sources"][raw_key(path)] = item["sha256"]
                value = (
                    -row["log2_train_cpu_ratio"]
                    if eid == "Q_fit_cost"
                    else H.learning_utility(
                        row["candidate_test_base"],
                        row["baseline_test_base"],
                        row["candidate_test_proxy"],
                        row["baseline_test_proxy"],
                    )
                )
                scored.append(
                    {"lane": row["lane"], "family": row["family"], "score": value}
                )
            score, families = paired_score(scored, "score", 46, R.lanes())
            metrics.update(
                paired_fits=46,
                family_scores=families,
                aliases=sum(x["alias"] for x in rows),
                test_selection=False,
                same_own_postbase_guard_is_not_heldout_dominance=True,
            )
            if eid == "Q_fit_cost":
                metrics["macro_fit_cpu_geomean_ratio"] = 2 ** (-score)
        else:
            kind = (
                "search"
                if eid in ("trace_search", "trace_blind_ablation")
                else "weight"
            )
            group = results["native_games"][kind][rule["contrast"]]
            expected = {
                "trace_search": 46,
                "trace_blind_ablation": 46,
                "Q_weight_games": 184,
                "trace_weight_games": 92,
            }[eid]
            assert group["all"]["N"] == expected
            if group["missing_eligible_families"]:
                blocked.append(
                    {
                        "event": eid,
                        "reason": "missing eligible family after byte-alias exclusion",
                        "families": group["missing_eligible_families"],
                        "diagnostic": group,
                    }
                )
                continue
            low, high = group["macro_completion_interval"]
            score = H.strength_utility(low, high)
            for game_id in group["eligible_raw_ids"]:
                register_raw(raw, results["raw_games"][game_id])
            assert raw
            metrics.update(
                diagnostic=group,
                deterministic_unknown_completion_interval=[low, high],
                confidence_interval=False,
                byte_alias_strength_credit=False,
            )
        assert math.isfinite(score)
        current = read(D / "MATHHARNESS156.json")
        same = [
            key
            for key, value in current["evidence"].items()
            if value.get("kind") == "empirical"
            and value.get("metrics", {}).get("rule", {}).get("id") == eid
        ]
        if same:
            assert len(same) == 1
            old = current["evidence"][same[0]]
            assert old["context"] == context and old["candidate"] == rule["candidate"]
            assert old["raw_id_sha_map"] == {k: sha(p) for k, p in raw.items()}
            assert old["unclipped_score"] == score and old["metrics"] == metrics
            event_id = same[0]
            reused = True
        else:
            event_id = H.credit(
                rule["candidate"], context, raw, results_path, score, metrics
            )
            reused = False
        events.append(
            {
                "rule": eid,
                "event_id": event_id,
                "candidate": rule["candidate"],
                "score": H.clip(score),
                "unclipped_score": score,
                "raw_components": len(raw),
                "reused_without_recredit": reused,
            }
        )
    after = read(D / "MATHHARNESS156.json")
    write(
        D / "HARNESS_UPDATE156.json",
        {
            "schema": "origin156_reconciled_allocation_update/v1",
            "status": "source_bound_exploratory_update",
            "source_sha256": sha(__file__),
            "rules_sha256": sha(rules_path),
            "results_sha256": sha(results_path),
            "events": events,
            "blocked_events": blocked,
            "before_weights": {
                k: v["proposal_weight"] for k, v in before["candidates"].items()
            },
            "after_weights": {
                k: v["proposal_weight"] for k, v in after["candidates"].items()
            },
            "after_harness_sha256": sha(D / "MATHHARNESS156.json"),
            "new_independence_claim": False,
            "weight_snapshot_scope": "after empirical updates, before subsequent stage candidates are admitted",
            "preempirical_snapshot_sha256": sha(before_path),
        },
    )
    print("HARNESS156_UPDATED", len(events), "BLOCKED", len(blocked), flush=True)


if __name__ == "__main__":
    main()
