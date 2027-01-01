#!/usr/bin/env python3
"""Apply only the nine prospective156 allocation rules to reconciled raw data."""

from pathlib import Path
import json
import hashlib
import math
import statistics
from common156 import D, ROOT, RUN, read, write, sha
import harness156 as H
import analyze156 as A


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


def read_identified(path):
    path = Path(path).resolve(strict=True)
    payload = path.read_bytes()
    return json.loads(payload), {
        "path": str(path),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


class Reports:
    """One verified identity per actual file, shared across correlated events."""

    def __init__(self):
        self.identities = {}
        self.objects = {}

    def verify(self, item, expected_path=None):
        path = Path(item["path"]).resolve(strict=True)
        assert path.is_relative_to(ROOT.resolve()) or path.is_relative_to(RUN.resolve())
        if expected_path is not None:
            assert path == Path(expected_path).resolve(strict=True), (
                "raw report path does not match declared cell"
            )
        if path not in self.identities:
            assert sha(path) == item["sha256"], "raw source hash mismatch"
            self.identities[path] = item["sha256"]
        else:
            assert self.identities[path] == item["sha256"], (
                "one raw path has conflicting identities"
            )
        return path

    def report(self, item, expected_path=None):
        path = self.verify(item, expected_path)
        if path not in self.objects:
            payload = path.read_bytes()
            assert hashlib.sha256(payload).hexdigest() == self.identities[path], (
                "raw report changed while reading"
            )
            self.objects[path] = json.loads(payload)
        return self.objects[path]

    def snapshot(self):
        return {raw_key(path): digest for path, digest in self.identities.items()}


def reconcile_cost_rows(rows, rule, R, plan, results, reports):
    binding = rule["id"] == "binding_cost"
    candidate, baseline = rule["contrast"].split("/")
    banks = {}
    for window in (0, 1):
        for spec in R.binding_specs(window) if binding else R.cost_specs(window):
            if spec["resource"] != "fixed_logical":
                continue
            label = spec["binding_scope"] if binding else spec["arm"]
            if label not in (candidate, baseline):
                continue
            key = tuple(
                spec[k]
                for k in (
                    "kind",
                    "window",
                    "lane",
                    "context",
                    "queries",
                    "cap",
                    "resource",
                )
            )
            assert label not in banks.setdefault(key, {}), "duplicate planned cost cell"
            banks[key][label] = spec
    expected = {}
    for bank in banks.values():
        assert set(bank) == {candidate, baseline}, "planned cost contrast incomplete"
        a, b = bank[candidate], bank[baseline]
        expected[a["id"], b["id"]] = (a, b)
    keys = [(row["candidate_id"], row["base_id"]) for row in rows]
    assert len(keys) == len(set(keys)) and set(keys) == set(expected), (
        "cost contrast exact coverage mismatch"
    )
    verified = []
    gate_hashes = {
        label: plan[key]
        for label, key in [
            ("G", "gate_sha256"),
            ("T", "trace_gate_sha256"),
            ("B", "blind_gate_sha256"),
        ]
    }
    for row, key in zip(rows, keys):
        values = []
        identities = []
        for role, spec in zip(("candidate_raw", "baseline_raw"), expected[key]):
            item = row[role]
            assert item == results["raw_cost"][spec["id"]], (
                "cost pair differs from reconciled source index"
            )
            path = (
                R.RUN
                / ("binding_cost156" if binding else "cost156")
                / (spec["id"] + ".json")
            )
            x = reports.report(item, path)
            A.validate_cost_record(
                x, spec, results["plan_sha256"], plan["binary_sha256"], gate_hashes
            )
            for qi, query in enumerate(x["queries"]):
                model = plan["frozen_models"][spec["lane"]][
                    "epoch_D" if qi >= 1 and spec["context"] == "trained_epoch" else "F"
                ]
                assert query["client_model_identity"]["sha256"] == (
                    None if query["stop_reason"] == "native_terminal" else model
                )
            values.append(x)
            identities.append(item)
        actual = A.cost_pair(*values, *identities, rule["contrast"])
        assert actual == row, "derived cost row disagrees with actual raw reports"
        assert actual["fixed_logical_parity"], (
            "fixed-logical contrast lacks equal-work parity"
        )
        verified.append(actual)
    return verified


class FitReports:
    """Bind raw fit reports to the exact planned models and analysis receipts.

    This rechecks raw identities and recorded numerical inputs. It does not
    rerun SGD, gradients or heldout inference. Their original reconciliation
    remains explicitly source-bound evidence from analyze156.
    """

    def __init__(self, R, plan, results, reports):
        self.R, self.plan, self.results, self.reports = R, plan, results, reports
        self.checks = {}
        self.values = {}
        self.ids = {}
        self.coverage_checked = False
        for check in results["training"]["original_gradient_verification"]["checks"]:
            key = check["lane"], check["seed"], check["arm"]
            assert key not in self.checks, "duplicated original-fit reconciliation"
            self.checks[key] = check

    def __getitem__(self, key):
        if key in self.values:
            return self.values[key]
        R = self.R
        lane, seed, label = key
        if not self.coverage_checked:
            assert set(self.checks) == {
                (l, s, a) for l in R.lanes() for s in R.SEEDS for a in R.LABELS
            }, "original-fit exact coverage mismatch"
            self.coverage_checked = True
        check = self.checks[key]
        ids = check["raw"]
        mp = R.model(lane, seed, label)
        gp = R.OUT / "gradients" / lane / str(seed) / label / "gradients.npz"
        paths = {
            "fit": mp.with_suffix(".fit.json"),
            "model": mp,
            "teacher": R.OUT / "teachers" / (lane + ".json"),
            "initial": R.model(lane, seed, "init"),
            "gradient_archive": gp,
            "acceptance": gp.parent / "acceptance.json",
        }
        assert set(ids) == set(paths), "fit supporting source set mismatch"
        for name, path in paths.items():
            self.reports.verify(ids[name], path)
        x = self.reports.report(ids["fit"], paths["fit"])
        assert (
            x["schema"] == "origin156_fit/v1"
            and x["status"] == "completed"
            and x["updates"] == 48
        )
        assert (x["lane"], x["seed"], x["arm"]) == key and x[
            "plan_sha256"
        ] == self.results["plan_sha256"]
        assert (
            x["selection"] == "fixed_final_update"
            and x["changed_parameters"] > 0
            and x["train_cpu_ns"] > 0
        )
        assert (
            x["teacher_sha256"] == ids["teacher"]["sha256"]
            and x["initial_sha256"] == ids["initial"]["sha256"]
        )
        assert (
            x["final_sha256"] == ids["model"]["sha256"]
            and Path(x["model_path"]).resolve() == mp.resolve()
        )
        for field, name in [
            ("gradient_archive", "gradient_archive"),
            ("acceptance_ledger", "acceptance"),
        ]:
            assert (
                x[field]["sha256"] == ids[name]["sha256"]
                and Path(x[field]["path"]).resolve() == paths[name].resolve()
            )
        sources = {
            name: {"path": str(Path(path).resolve()), "sha256": self.plan[pk]}
            for name, path, pk in [
                ("fit_module", R.D / "fit156.py", "fit_driver_sha256"),
                ("research_api", R.__file__, "driver_sha256"),
                ("model_helper", R.L.__file__, "helper_sha256"),
            ]
        }
        assert x["source_identities"] == sources, "fit producer source mismatch"
        for item in sources.values():
            self.reports.verify(item)
        context, arrays = (
            check["context_reconciliation"],
            check["raw_array_reconciliation"],
        )
        assert (
            context["status"] == "reconciled"
            and context["mode"] == label
            and context["inputs_bound"]
            and context["final_model_bound"]
        )
        assert (
            arrays["status"] == "raw_arrays_reconciled"
            and arrays["primary_steps_checked"] == 48
        )
        assert (
            context["archive_sha256"]
            == arrays["archive_sha256"]
            == ids["gradient_archive"]["sha256"]
        )
        self.values[key] = x
        self.ids[key] = ids
        return x


def reconcile_learning_rows(rows, rule, R, fits):
    candidate, baseline = rule["contrast"].split("/")
    keys = [(row["lane"], row["seed"], row["comparison"]) for row in rows]
    expected = {
        (lane, seed, rule["contrast"]) for lane in R.lanes() for seed in R.SEEDS
    }
    assert len(keys) == len(set(keys)) and set(keys) == expected, (
        "learning exact lane/seed coverage mismatch"
    )
    verified = []
    for row in rows:
        lane, seed = row["lane"], row["seed"]
        akey = (lane, seed, candidate)
        bkey = (lane, seed, baseline)
        a, b = fits[akey], fits[bkey]
        actual = A.learning_pair(
            a, b, fits.ids[akey], fits.ids[bkey], rule["contrast"], lane, seed
        )
        assert actual == row, "derived learning row disagrees with actual raw fits"
        verified.append(actual)
    return verified


def reconcile_games(R, plan, results, reports, fits):
    specs = R.game_specs()
    assert len({s["id"] for s in specs}) == len(specs) == 736
    assert set(results["raw_games"]) == {s["id"] for s in specs}, (
        "game exact coverage mismatch"
    )
    for spec in specs:
        reports.verify(
            results["raw_games"][spec["id"]], R.OUT / "games" / (spec["id"] + ".json")
        )
    # This invokes the actual analyzer's spec, model, alias, outcome, per-move
    # and successful-exit checks, then its equal-family unknown-outcome bounds.
    summaries, raw, games = A.analyze_games(R, plan, fits)
    assert raw == results["raw_games"], (
        "game source index disagrees with actual reports"
    )
    assert summaries == results["native_games"], (
        "derived strength summary disagrees with actual raw games"
    )
    return summaries


def main():
    import research156 as R

    plan = R.guard()
    results_path = D / "RESULTS156.json"
    results, results_identity = read_identified(results_path)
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
    assert (
        results["status"] == "reconciled_descriptive_pilot"
        and results["contract_sha256"] == plan["contract_sha256"]
    )
    assert (
        results["allocation_driver_sha256"]
        == plan["allocation_driver_sha256"]
        == sha(H.__file__)
    )
    assert results["analyzer_sha256"] == sha(A.__file__) and results[
        "reconciler_sha256"
    ] == sha(A.RF.__file__)
    main_pairs, main_identity = read_identified(D / "COST_PAIRS156_ALL.json")
    binding_pairs, binding_identity = read_identified(D / "BINDING_PAIRS156_ALL.json")
    learning, learning_identity = read_identified(D / "LEARNING_PAIRS156_ALL.json")
    derivative_inputs = dict(
        zip(
            (
                "RESULTS156.json",
                "COST_PAIRS156_ALL.json",
                "BINDING_PAIRS156_ALL.json",
                "LEARNING_PAIRS156_ALL.json",
            ),
            (results_identity, main_identity, binding_identity, learning_identity),
        )
    )
    reports = Reports()
    fits = FitReports(R, plan, results, reports)
    verified_rows = {}
    for rule in rules["events"]:
        if rule["id"] in ("binding_cost", "trace_cost"):
            pairs = binding_pairs if rule["id"] == "binding_cost" else main_pairs
            rows = [
                x
                for x in pairs
                if x["comparison"] == rule["contrast"]
                and x["resource"] == "fixed_logical"
            ]
            verified_rows[rule["id"]] = reconcile_cost_rows(
                rows, rule, R, plan, results, reports
            )
        elif rule["namespace"] == "learning" or rule["id"] == "Q_fit_cost":
            rows = [x for x in learning if x["comparison"] == rule["contrast"]]
            verified_rows[rule["id"]] = reconcile_learning_rows(rows, rule, R, fits)
    game_summaries = (
        reconcile_games(R, plan, results, reports, fits)
        if any(rule["namespace"] == "strength" for rule in rules["events"])
        else {}
    )
    # Every declared credit input is reconciled before the first harness write.
    reconstruction = {
        "status": "raw_reports_reconstructed_before_credit",
        "analyzer_sha256": sha(A.__file__),
        "reconciler_sha256": sha(A.RF.__file__),
        "derivative_inputs": derivative_inputs,
        "verified_raw_inputs": reports.snapshot(),
        "scope": "raw cost/fit/game report reconstruction and exact declared coverage; no new training or independent trials",
    }
    for item in derivative_inputs.values():
        identity_check(item)
    before_path = D / "HARNESS_PREEMPIRICAL156.json"
    if before_path.exists():
        initial = read(before_path)
        assert initial["results_sha256"] == sha(results_path) and initial[
            "rules_sha256"
        ] == sha(rules_path)
        assert initial["updater_sha256"] == sha(__file__)
        assert initial["reconstruction"] == reconstruction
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
                "reconstruction": reconstruction,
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
            rows = verified_rows[eid]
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
            rows = verified_rows[eid]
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
            group = game_summaries[kind][rule["contrast"]]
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
            assert (
                old["score"] == H.clip(score)
                and old["artifact"] == results_identity
                and old["independence_claim"] is False
            )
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
            "reconstruction": reconstruction,
            "after_harness_sha256": sha(D / "MATHHARNESS156.json"),
            "new_independence_claim": False,
            "weight_snapshot_scope": "after empirical updates, before subsequent stage candidates are admitted",
            "preempirical_snapshot_sha256": sha(before_path),
        },
    )
    print("HARNESS156_UPDATED", len(events), "BLOCKED", len(blocked), flush=True)


if __name__ == "__main__":
    main()
