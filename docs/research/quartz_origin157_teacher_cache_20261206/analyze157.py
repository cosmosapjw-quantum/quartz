#!/usr/bin/env python3
"""Source-bound Origin157 aggregation and prospective binding consumer.

Commands: protocol, fits, freeze-binding, report. Pure helpers import without
loading the research runtime; the deployment scope_for entry point loads it
only when a known-horizon selector must be verified.
"""

from pathlib import Path
import argparse
import collections
import hashlib
import importlib
import json
import math
import statistics

D = Path(__file__).resolve().parent
FAMILIES = ("tictactoe", "chess", "go", "gomoku", "connect4", "hex")
HORIZONS = (1, 2, 8, 32)
RESOURCES = ("fixed_logical", "cpu")
SCOPES = ("legacy155", "gate", "model", "model_gate")
GUARD_METADATA = {
    "cpu_ns",
    "head_gradient_provider",
    "hidden_snapshot_sha256",
    "loaded_nonpolicy_bytes_equal",
}


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(
            read(path) == value, "immutable analysis artifact differs: " + str(path)
        )
        return
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("xb") as stream:
        stream.write(canonical(value) + b"\n")
    temporary.replace(path)


def context():
    api = importlib.import_module("research157")
    api.guard()
    return api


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


def path_key(api, path):
    path = Path(path).resolve()
    for name, root in (("RUN", api.RUN), ("ROOT", api.ROOT), ("DATA", api.DATA)):
        if path.is_relative_to(root.resolve()):
            return name + "/" + str(path.relative_to(root.resolve()))
    raise ValueError("analysis input is outside declared roots: " + str(path))


def resolve_key(api, key):
    name, tail = key.split("/", 1)
    require(name in ("RUN", "ROOT", "DATA"), "unknown identity root")
    require(
        not Path(tail).is_absolute() and ".." not in Path(tail).parts,
        "invalid identity path",
    )
    return getattr(api, name) / tail


class Ledger:
    def __init__(self, api):
        self.api = api
        self.inputs = {}

    def add(self, path, expected=None):
        key = path_key(self.api, path)
        value = sha(path)
        if expected is not None:
            require(value == expected, "input hash mismatch: " + key)
        if key in self.inputs:
            require(value == self.inputs[key], "input changed during analysis: " + key)
        self.inputs[key] = value
        return value

    def load(self, path, expected=None):
        self.add(path, expected)
        return read(path)

    def merge(self, inputs):
        for key, value in inputs.items():
            self.add(resolve_key(self.api, key), value)


def protocol(api, create=False):
    value = {
        "schema": "origin157_analysis_protocol/v1",
        "analysis_source_sha256": sha(__file__),
        "plan_sha256": sha(api.PLAN),
        "execution_contract_sha256": sha(api.CONTRACT),
        "family_aggregation": "mean seeds within lane, equal lanes within family, equal six families",
        "binding_rule": "known lane/resource/horizon; window0 choose lowest allin CPU among exactly logical-equivalent scopes, including legacy; ties fixed scope order; unknown horizon legacy",
        "binding_validation": "freeze before any window1 file; evaluate same known horizon in window1, retain negative effects; no reselection",
        "strength_interval": "signed WDL; [(W-L-U)/N,(W-L+U)/N]; descriptive finite completion, no confidence interval",
        "alias_rule": "report all scheduled games; exclude byte-identical model pairs from strength evidence",
        "heldout_rule": "final48 test evaluation only, no checkpoint/selection fitting",
        "cost_rule": "retimed207 actual_fit CPU is primary; original414 observational; full process wrappers separately, never sum nested timers",
        "gradient_comparisons": "PC/P exact array specs/hashes; Q/PC exact status plus max absolute and l2 numerical difference",
        "guard_comparison": "canonical decision-field bytes excluding explicitly listed timing/provider metadata; whole-file identity separately",
        "guard_metadata_exclusions": sorted(GUARD_METADATA),
        "event_groups": "same consumer, baseline, metric, resource and workload only; overlapping raw component hashes are not replications",
    }
    path = D / "ANALYSIS_PROTOCOL157.json"
    if create:
        save_new(path, value)
    require(
        path.exists() and read(path) == value,
        "analysis protocol/source not frozen or changed",
    )
    return value


def finite_interval(outcomes):
    values = list(outcomes)
    require(
        all(x is None or type(x) in (int, float) and x in (-1, 0, 1) for x in values),
        "invalid signed game outcome",
    )
    n = len(values)
    counts = {
        k: sum(x == v for x in values) for k, v in (("W", 1), ("D", 0), ("L", -1))
    }
    u = sum(x is None for x in values)
    s = counts["W"] - counts["L"]
    return {
        **counts,
        "U": u,
        "N": n,
        "gain": s / n if n else None,
        "lower": (s - u) / n if n else None,
        "upper": (s + u) / n if n else None,
        "gain_interpretation": "finite-completion interval midpoint; unknown games are not scored as draws",
    }


def geo(values):
    values = list(values)
    require(
        values and all(math.isfinite(x) and x > 0 for x in values),
        "invalid geometric ratio",
    )
    return math.exp(statistics.mean(math.log(x) for x in values))


def point(value, n=1):
    require(math.isfinite(value), "nonfinite observed gain")
    return {
        "gain": value,
        "lower": value,
        "upper": value,
        "observations": n,
        "unknown": 0,
        "alias_excluded": 0,
    }


def family_macro(lanes, observations):
    result = {}
    for f in FAMILIES:
        expected = [lane for lane in lanes if family(lane) == f]
        rows = [
            observations[lane]
            for lane in expected
            if lane in observations and observations[lane].get("gain") is not None
        ]
        complete = len(rows) == len(expected) and len(expected) > 0
        result[f] = {
            "status": "observed" if complete else "missing",
            "lanes": len(rows),
            "expected_lanes": len(expected),
            **{
                key: statistics.mean(r[key] for r in rows) if complete else None
                for key in ("gain", "lower", "upper")
            },
            "observations": sum(r.get("observations", r.get("N", 0)) for r in rows),
            "unknown": sum(r.get("unknown", r.get("U", 0)) for r in rows),
            "alias_excluded": sum(
                observations.get(lane, {}).get("alias_excluded", 0) for lane in expected
            ),
        }
    complete = all(r["status"] == "observed" for r in result.values())
    macro = {
        "status": "complete" if complete else "blocked_missing_families",
        **{
            key: statistics.mean(r[key] for r in result.values()) if complete else None
            for key in ("gain", "lower", "upper")
        },
    }
    return result, macro


def event(
    api,
    name,
    namespace,
    consumer,
    comparison,
    estimand,
    unit,
    group,
    observations,
    components,
    eligible=True,
    reason="actual source-bound consumer",
):
    families, macro = family_macro(api.lanes(), observations)
    return {
        "name": name,
        "namespace": namespace,
        "consumer": consumer,
        "comparison": comparison,
        "estimand": estimand,
        "unit": unit,
        "lp_group": group,
        "component_ids": sorted(set(components)),
        "families": families,
        "macro": macro,
        "credit_eligible": eligible and macro["status"] == "complete",
        "reason": reason,
        "uncertainty_scope": "finite panel and completion bounds, not population confidence",
        "lanes": observations,
    }


def exact_output_signature(record):
    return digest(
        [
            {
                k: q[k]
                for k in ("policy", "chosen", "root_value", "iterations", "root_visits")
            }
            for q in record["queries"]
        ]
    )


def load_binding_window(api, ledger, window):
    result = {}
    for cell in api.binding_specs(window):
        p = api.RUN / "binding157" / (cell["id"] + ".json")
        r = ledger.load(p)
        require(
            r["cell"] == cell and r["status"] == "completed" and r["failure"] is None,
            "invalid binding cell " + cell["id"],
        )
        require(
            r["plan_sha256"] == sha(api.PLAN) and r["native_process"]["exit_code"] == 0,
            "binding source/process mismatch",
        )
        require(
            len(r["queries"]) == cell["queries"] and r["allin_cpu_ns"] > 0,
            "binding work/cost mismatch",
        )
        result[(cell["lane"], cell["resource"], cell["queries"], cell["scope"])] = (
            r,
            p,
        )
    require(len(result) == 736, "binding window coverage mismatch")
    return result


def choose_scope(costs, admissible):
    require(costs["legacy155"] > 0, "nonpositive baseline binding cost")
    choices = [s for s in SCOPES if admissible[s]]
    require("legacy155" in choices, "missing safe binding fallback")
    require(
        all(
            type(costs[s]) in (int, float) and math.isfinite(costs[s]) and costs[s] > 0
            for s in choices
        ),
        "nonfinite/nonpositive admissible binding cost",
    )
    return min(choices, key=lambda s: (costs[s], SCOPES.index(s)))


def freeze_binding(api):
    protocol(api)
    path = api.RUN / "analysis157/BINDING_SELECTION157.json"
    if path.exists():
        value = read(path)
        verify_selector(api, value)
        return value
    require(
        not any((api.RUN / "binding157").rglob("b1-*")),
        "window1 already exists; prospective selection cannot be recreated",
    )
    ledger = Ledger(api)
    cells = load_binding_window(api, ledger, 0)
    mapping = {}
    for lane in api.lanes():
        mapping[lane] = {}
        for resource in RESOURCES:
            mapping[lane][resource] = {}
            for horizon in HORIZONS:
                reference = exact_output_signature(
                    cells[lane, "fixed_logical", horizon, "legacy155"][0]
                )
                admissible = {
                    s: exact_output_signature(
                        cells[lane, "fixed_logical", horizon, s][0]
                    )
                    == reference
                    for s in SCOPES
                }
                costs = {
                    s: cells[lane, resource, horizon, s][0]["allin_cpu_ns"]
                    for s in SCOPES
                }
                selected = choose_scope(costs, admissible)
                dependencies = {
                    path_key(api, cells[lane, res, horizon, s][1]): sha(
                        cells[lane, res, horizon, s][1]
                    )
                    for res in set((resource, "fixed_logical"))
                    for s in SCOPES
                }
                mapping[lane][resource][str(horizon)] = {
                    "scope": selected,
                    "reason": "window0_minimum_cost_same_known_horizon",
                    "logical_admissible": admissible,
                    "window0_cpu_ns": costs,
                    "window0_saving": 1 - costs[selected] / costs["legacy155"],
                    "inputs": dependencies,
                }
    value = {
        "schema": "origin157_binding_selection/v1",
        "analysis_source_sha256": sha(__file__),
        "protocol_sha256": sha(D / "ANALYSIS_PROTOCOL157.json"),
        "plan_sha256": sha(api.PLAN),
        "frozen_before_window1": True,
        "unknown_horizon_scope": "legacy155",
        "mapping": mapping,
        "inputs": ledger.inputs,
    }
    save_new(path, value)
    return value


def verify_selector(api, value, dependencies=None):
    require(
        value["schema"] == "origin157_binding_selection/v1"
        and value["frozen_before_window1"],
        "invalid selector",
    )
    require(
        value["analysis_source_sha256"] == sha(__file__)
        and value["protocol_sha256"] == sha(D / "ANALYSIS_PROTOCOL157.json")
        and value["plan_sha256"] == sha(api.PLAN),
        "selector producer/plan identity changed",
    )
    for key, expected in (
        value["inputs"] if dependencies is None else dependencies
    ).items():
        require(
            value["inputs"].get(key) == expected
            and sha(resolve_key(api, key)) == expected,
            "selector input changed: " + key,
        )


def scope_for(lane, resource, queries):
    if resource not in RESOURCES:
        raise ValueError("unknown resource")
    if type(queries) is not int or queries not in HORIZONS:
        return {"scope": "legacy155", "reason": "unknown_horizon", "queries": queries}
    api = context()
    protocol(api)
    require(lane in api.lanes(), "unknown lane")
    path = api.RUN / "analysis157/BINDING_SELECTION157.json"
    if not path.exists():
        return {
            "scope": "legacy155",
            "reason": "selector_not_frozen",
            "queries": queries,
        }
    selector = read(path)
    selected = selector["mapping"][lane][resource][str(queries)]
    verify_selector(api, selector, selected["inputs"])
    return {
        "scope": selected["scope"],
        "reason": selected["reason"],
        "queries": queries,
        "selector_sha256": sha(path),
        "input_count_verified": len(selected["inputs"]),
    }


def _archive_manifest(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as arrays:
        return json.loads(arrays["manifest_utf8"].tobytes())


def compare_fits(a, b, ledger, numeric):
    import numpy as np

    ap, bp = Path(a["gradient_archive"]["path"]), Path(b["gradient_archive"]["path"])
    ledger.add(ap, a["gradient_archive"]["sha256"])
    ledger.add(bp, b["gradient_archive"]["sha256"])
    am, bm = _archive_manifest(ap), _archive_manifest(bp)
    require(
        am["schema"] == bm["schema"] == "origin157_original_gradients/v1",
        "gradient manifest schema mismatch",
    )
    keys = sorted(set(am["arrays"]) | set(bm["arrays"]))
    specs_equal = (
        am["arrays"] == bm["arrays"] and am["stream_steps"] == bm["stream_steps"]
    )
    ga = ledger.load(a["acceptance_ledger"]["path"], a["acceptance_ledger"]["sha256"])
    gb = ledger.load(b["acceptance_ledger"]["path"], b["acceptance_ledger"]["sha256"])
    pa = [
        {k: v for k, v in r.items() if k not in GUARD_METADATA} for r in ga["attempts"]
    ]
    pb = [
        {k: v for k, v in r.items() if k not in GUARD_METADATA} for r in gb["attempts"]
    ]
    ma, mb = Path(a["model_path"]).read_bytes(), Path(b["model_path"]).read_bytes()
    require(ma[:20] == mb[:20] and ma[:8] == b"QZ139MLP", "model format mismatch")
    delta = np.frombuffer(ma[20:], dtype="<f4").astype("float64") - np.frombuffer(
        mb[20:], dtype="<f4"
    ).astype("float64")
    result = {
        "gradient_arrays_exact": specs_equal,
        "model_bytes_equal": ma == mb,
        "guard_file_bytes_equal": a["acceptance_ledger"]["sha256"]
        == b["acceptance_ledger"]["sha256"],
        "guard_decision_projection_bytes_equal": canonical(pa) == canonical(pb),
        "guard_metadata_exclusions": sorted(GUARD_METADATA),
        "accepted_steps_equal": [r["step"] for r in ga["attempts"] if r["accepted"]]
        == [r["step"] for r in gb["attempts"] if r["accepted"]],
        "model_max_abs_difference": float(np.max(np.abs(delta))),
        "model_l2_difference": float(np.linalg.norm(delta)),
    }
    if numeric:
        differences = {}
        with (
            np.load(ap, allow_pickle=False) as aa,
            np.load(bp, allow_pickle=False) as bb,
        ):
            for key in keys:
                if (
                    key not in aa.files
                    or key not in bb.files
                    or aa[key].shape != bb[key].shape
                ):
                    differences[key] = {"shape_or_stream_mismatch": True}
                    continue
                av, bv = aa[key], bb[key]
                d = av.astype("float64") - bv.astype("float64")
                differences[key] = {
                    "exact": av.dtype == bv.dtype and av.tobytes() == bv.tobytes(),
                    "max_abs": float(np.max(np.abs(d))) if d.size else 0.0,
                    "l2": float(np.linalg.norm(d)),
                    "changed_elements": int(np.count_nonzero(d)),
                }
        result["array_differences"] = differences
    return result


def fit_analysis(api, ledger):
    cache = api.RUN / "analysis157/FITS157.json"
    if cache.exists():
        old = read(cache)
        require(
            old["producer"] == sha(__file__) and old["plan_sha256"] == sha(api.PLAN),
            "fit analysis source changed",
        )
        ledger.merge(old["inputs"])
        return old["result"], old["events"]
    fits = {}
    summaries = {}
    comparisons = {}
    inference = []
    components = []
    for lane in api.lanes():
        path = api.OUT / "fits" / (lane + ".json")
        r = ledger.load(path)
        summaries[lane] = r
        components.append(sha(path))
        require(r["plan_sha256"] == sha(api.PLAN), "fit summary plan mismatch")
        expected = {(sd, label) for sd in api.SEEDS for label in api.LABELS}
        require(
            {(f["seed"], f["arm"]) for f in r["fits"]} == expected
            and len(r["fits"]) == 18,
            "fit label/seed coverage mismatch",
        )
        for f in r["fits"]:
            require(
                f["status"] == "completed"
                and f["updates"] == 48
                and f["plan_sha256"] == sha(api.PLAN),
                "incomplete fit",
            )
            require(
                f["initial_sha256"] != f["final_sha256"]
                and f["changed_parameters"] > 0,
                "untrained model",
            )
            ledger.add(f["model_path"], f["final_sha256"])
            ledger.add(f["gradient_archive"]["path"], f["gradient_archive"]["sha256"])
            ledger.add(f["acceptance_ledger"]["path"], f["acceptance_ledger"]["sha256"])
            inf = f["inference"]
            require(
                inf["absolute_tolerance"] == 2e-5
                and inf["policy_max_abs_error"] <= inf["absolute_tolerance"]
                and inf["value_abs_error"] <= inf["absolute_tolerance"],
                "inference failed",
            )
            inference.append(inf)
            fits[lane, f["seed"], f["arm"]] = f
        for sd in api.SEEDS:
            for a, b, numeric in (("PC", "P", False), ("Q", "PC", True)):
                comparisons[f"{lane}/{sd}/{a}/{b}"] = compare_fits(
                    fits[lane, sd, a], fits[lane, sd, b], ledger, numeric
                )
    require(len(fits) == 414, "fit count mismatch")
    retiming = ledger.load(api.RUN / "retiming157/SUMMARY157.json")
    require(
        retiming["schema"] == "origin157_retiming_summary/v1"
        and retiming["complete"]
        and retiming["planned"] == retiming["executed"] == 207,
        "controlled retiming incomplete; no original-cost substitution",
    )
    retimed = {}
    for row in retiming["rows"]:
        key = (row["lane"], row["seed"], row["label"])
        require(
            key not in retimed and key in fits and row["label"] in ("P", "PC", "Q"),
            "retiming identity/duplicate error",
        )
        require(
            row["final_model_bytes_equal"]
            and row["gradient_array_bytes_equal"]
            and row["guard_semantics_equal"],
            "retiming changed scientific behavior",
        )
        require(row["train_cpu_ns"] > 0, "nonpositive retiming cost")
        ledger.add(row["original_fit_path"], row["original_fit_sha256"])
        ledger.add(row["path"], row["sha256"])
        require(
            row["original_gradient_archive_sha256"]
            == fits[key]["gradient_archive"]["sha256"],
            "retiming original gradient mismatch",
        )
        retimed[key] = row
    require(
        set(retimed)
        == {
            (lane, sd, label)
            for lane in api.lanes()
            for sd in api.SEEDS
            for label in ("P", "PC", "Q")
        },
        "retiming207 coverage mismatch",
    )
    events = {}
    ratios = {}
    learning = {}
    for a, b, key in (
        ("PC", "P", "pc_vs_p"),
        ("Q", "PC", "q_vs_pc"),
        ("M", "F", "m_vs_f"),
    ):
        costobs = {}
        learnobs = {}
        raw = {}
        lossrows = {}
        for lane in api.lanes():
            rr = [
                (
                    retimed[lane, sd, a]["train_cpu_ns"]
                    / retimed[lane, sd, b]["train_cpu_ns"]
                    if a != "M"
                    else fits[lane, sd, a]["train_cpu_ns"]
                    / fits[lane, sd, b]["train_cpu_ns"]
                )
                for sd in api.SEEDS
            ]
            delta = []
            relative = []
            for sd in api.SEEDS:
                ca = fits[lane, sd, a]["heldout_reference"]["test"]
                ba = fits[lane, sd, b]["heldout_reference"]["test"]
                require(ba["loss"] > 0, "zero baseline heldout loss")
                relative.append((ba["loss"] - ca["loss"]) / ba["loss"])
                delta.append(
                    {
                        k: ba[k] - ca[k]
                        for k in (
                            "loss",
                            "ce",
                            "mse",
                            "hinge_excess",
                            "raw_class_worst_member_proxy_regret",
                        )
                    }
                )
            costobs[lane] = point(statistics.mean(1 - x for x in rr), len(rr))
            raw[lane] = {"ratios": rr, "geomean": geo(rr)}
            learnobs[lane] = point(statistics.mean(relative), len(relative))
            lossrows[lane] = delta
        ratios[key] = {
            "lanes": raw,
            "all_pairs_geomean": geo(x for row in raw.values() for x in row["ratios"]),
            "six_family_geomean": geo(
                geo(row["geomean"] for lane, row in raw.items() if family(lane) == f)
                for f in FAMILIES
            ),
        }
        learning[key] = lossrows
        if a != "M":
            parity = all(
                v["gradient_arrays_exact"]
                and v["model_bytes_equal"]
                and v["guard_decision_projection_bytes_equal"]
                for k, v in comparisons.items()
                if k.endswith("/PC/P")
            )
            events["cost/" + key + "_fit"] = event(
                api,
                key + "_fit",
                "cost",
                a,
                a + "/" + b,
                "relative retimed actual_fit CPU saving",
                "dimensionless_relative_cpu_saving",
                "retimed_fit_" + a + "_vs_" + b,
                costobs,
                [row["sha256"] for row in retimed.values() if row["label"] in (a, b)],
                eligible=(a != "PC" or parity),
                reason="controlled207 timing; PC/P additionally requires exact gradient/model/guard parity",
            )
        events["learning/" + key + "_test"] = event(
            api,
            key + "_test",
            "learning",
            a,
            a + "/" + b,
            "relative final48 test CE+MSE reduction",
            "dimensionless_relative_test_loss_reduction",
            "test_" + a + "_vs_" + b,
            learnobs,
            components,
        )
        if a == "PC":
            events["learning/" + key + "_test"].update(
                credit_eligible=False,
                reason="PC/P is a parity control, no learning improvement credit",
            )
    result = {
        "fits": len(fits),
        "updates": sum(f["updates"] for f in fits.values()),
        "inference_passed": len(inference),
        "inference_max_policy_abs": max(x["policy_max_abs_error"] for x in inference),
        "inference_max_value_abs": max(x["value_abs_error"] for x in inference),
        "comparisons": comparisons,
        "cost_ratios": ratios,
        "learning_pair_deltas": learning,
        "comparison_totals": {
            name: {
                field: sum(
                    v[field] is True
                    for k, v in comparisons.items()
                    if k.endswith("/" + name)
                )
                for field in (
                    "gradient_arrays_exact",
                    "model_bytes_equal",
                    "guard_decision_projection_bytes_equal",
                    "accepted_steps_equal",
                )
            }
            for name in ("PC/P", "Q/PC")
        },
        "inner_fit_cpu_ns": sum(f["train_cpu_ns"] for f in fits.values()),
        "retimed_inner_fit_cpu_ns": sum(r["train_cpu_ns"] for r in retimed.values()),
        "retiming_summary": retiming,
        "original_observational_cost_ratios": {
            a + "/" + b: {
                lane: [
                    fits[lane, sd, a]["train_cpu_ns"]
                    / fits[lane, sd, b]["train_cpu_ns"]
                    for sd in api.SEEDS
                ]
                for lane in api.lanes()
            }
            for a, b in (("PC", "P"), ("Q", "PC"), ("Q", "P"))
        },
        "lane_invocation_cpu_ns": sum(r["allin_cpu_ns"] for r in summaries.values()),
        "cost_boundary": "inner fit vs complete lane invocation are nested; do not sum",
        "initial_to_final_test_loss": {
            label: {
                lane: [
                    fits[lane, sd, label]["initial_heldout_reference"]["test"]["loss"]
                    - fits[lane, sd, label]["heldout_reference"]["test"]["loss"]
                    for sd in api.SEEDS
                ]
                for lane in api.lanes()
            }
            for label in api.LABELS
        },
    }
    save_new(
        cache,
        {
            "schema": "origin157_fit_analysis/v1",
            "producer": sha(__file__),
            "plan_sha256": sha(api.PLAN),
            "inputs": dict(ledger.inputs),
            "result": result,
            "events": events,
        },
    )
    return result, events


def binding_analysis(api, ledger):
    path = api.RUN / "analysis157/BINDING_SELECTION157.json"
    selector = ledger.load(path)
    verify_selector(api, selector)
    ledger.merge(selector["inputs"])
    cells = load_binding_window(api, ledger, 1)
    details = {}
    events = {}
    components = [sha(path)]
    for resource in RESOURCES:
        details[resource] = {}
        observations = {
            name: {} for name in ("selected", "gate", "model", "model_gate")
        }
        for lane in api.lanes():
            details[resource][lane] = {}
            accum = {name: [] for name in observations}
            valid = {name: True for name in observations}
            for horizon in HORIZONS:
                baseline, bpath = cells[lane, resource, horizon, "legacy155"]
                components.append(sha(bpath))
                ref = exact_output_signature(
                    cells[lane, "fixed_logical", horizon, "legacy155"][0]
                )
                selection = selector["mapping"][lane][resource][str(horizon)]["scope"]
                row = {}
                for name in observations:
                    scope = selection if name == "selected" else name
                    candidate, cpath = cells[lane, resource, horizon, scope]
                    components.append(sha(cpath))
                    equivalent = (
                        exact_output_signature(
                            cells[lane, "fixed_logical", horizon, scope][0]
                        )
                        == ref
                    )
                    saving = 1 - candidate["allin_cpu_ns"] / baseline["allin_cpu_ns"]
                    accum[name].append(saving)
                    valid[name] &= equivalent
                    row[name] = {
                        "scope": scope,
                        "gain": saving,
                        "logical_equivalent_window1": equivalent,
                        "candidate_cpu_ns": candidate["allin_cpu_ns"],
                        "baseline_cpu_ns": baseline["allin_cpu_ns"],
                    }
                details[resource][lane][str(horizon)] = row
            for name in observations:
                if valid[name]:
                    observations[name][lane] = point(statistics.mean(accum[name]), 4)
        for name, laneobs in observations.items():
            key = "binding_" + name + "_" + resource
            events["cost/" + key] = event(
                api,
                key,
                "cost",
                "binding_" + name,
                "same known horizon vs legacy155",
                "relative full-cell CPU saving, equal four known horizons",
                "dimensionless_relative_cpu_saving",
                "binding_" + resource + "_same_horizon_vs_legacy",
                laneobs,
                components,
            )
    return {
        "cells": 1472,
        "selector_sha256": sha(path),
        "window1": details,
        "claim": "frozen window0 scope selection at supplied horizon; negative validation effects retained",
    }, events


def game_analysis(api, ledger):
    specs = api.game_specs(False) + api.game_specs(True)
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    rows = []
    require(
        len({s["id"] for s in specs}) == len(specs), "duplicate expected game identity"
    )
    for spec in specs:
        path = api.OUT / "games" / (spec["id"] + ".json")
        r = ledger.load(path)
        require(
            r["spec"] == spec and r["plan_sha256"] == sha(api.PLAN),
            "game source/spec mismatch",
        )
        require(
            r["status"] in ("completed", "censored", "error", "void"),
            "unfinished or unknown game status",
        )
        if r["status"] != "completed":
            require(r["candidate_outcome"] is None, "unknown game incorrectly scored")
        else:
            require(
                r["terminal"]
                and r["native_process"]["exit_code"] == 0
                and type(r["candidate_outcome"]) in (int, float)
                and r["candidate_outcome"] in (-1, 0, 1),
                "invalid terminal game",
            )
        identities = r["model_identities"]
        alias = identities["1"]["sha256"] == identities["-1"]["sha256"]
        for player in (1, -1):
            label = (
                spec["candidate"]
                if player == spec["candidate_player"]
                else spec["baseline"]
            )
            ledger.add(
                api.model(spec["lane"], spec["seed"], label),
                identities[str(player)]["sha256"],
            )
        require(
            r["alias_null_control"] == alias
            and r["strength_credit_eligible"] == (not alias),
            "alias policy mismatch",
        )
        groups[spec["comparison"]][spec["lane"]].append((r, sha(path)))
        rows.append(r)
    require(
        sum(r["spec"]["comparison"] in ("M/F", "Q/P") for r in rows) == 1104,
        "primary game coverage mismatch",
    )
    result = {}
    events = {}
    for comparison, lanerows in groups.items():
        observed = {}
        laneout = {}
        components = []
        for lane, pairs in lanerows.items():
            records = [x[0] for x in pairs]
            eligible = [r for r in records if r["strength_credit_eligible"]]
            for sd in api.SEEDS:
                block = [r for r in records if r["spec"]["seed"] == sd]
                require(
                    len(block) in (0, 8)
                    and (
                        not block or len({r["alias_null_control"] for r in block}) == 1
                    ),
                    "seed/opening/color balance or alias block changed",
                )
                if comparison in ("M/F", "Q/P"):
                    require(len(block) == 8, "primary seed block incomplete")
            counts = finite_interval(r["candidate_outcome"] for r in eligible)
            counts.update(
                observations=counts["N"],
                unknown=counts["U"],
                alias_excluded=len(records) - len(eligible),
            )
            observed[lane] = counts
            components.extend(x[1] for x in pairs)
            laneout[lane] = {
                "scheduled": finite_interval(r["candidate_outcome"] for r in records),
                "eligible": counts,
                "status_counts": dict(
                    collections.Counter(r["status"] for r in records)
                ),
                "overlap_encounters": sum(
                    len(r["overlap_encounters"]) for r in records
                ),
            }
        families, macro = family_macro(api.lanes(), observed)
        result[comparison] = {"lanes": laneout, "families": families, "macro": macro}
        if comparison in ("M/F", "Q/P"):
            key = {"M/F": "m_vs_f_native", "Q/P": "q_vs_p_native"}[comparison]
            events["strength/" + key] = event(
                api,
                key,
                "strength",
                comparison.split("/")[0],
                comparison,
                "signed terminal utility of candidate against baseline",
                "signed_terminal_utility",
                "native_" + comparison,
                observed,
                components,
            )
    return {
        "primary_games": 1104,
        "additional_pc_p_games": len(specs) - 1104,
        "total": len(rows),
        "comparisons": result,
        "allin_native_game_cpu_ns": sum(r["allin_cpu_ns"] for r in rows),
        "interval_scope": "finite completion, no CI; aliases excluded from evidence",
    }, events


def auxiliary_analysis(api, ledger):
    events = {}
    external = ledger.load(api.RUN / "external157/SUMMARY157.json")
    extrows = external["receipts"]
    require(len(extrows) == 76, "external76-cell coverage mismatch")
    extlanes = collections.defaultdict(lambda: collections.defaultdict(list))
    components = []
    for row in extrows:
        ledger.add(row["path"], row["sha256"])
        components.append(row["sha256"])
        require(
            row["native_wdl"] is None or row["native_wdl"] in (-1, 0, 1),
            "invalid external outcome",
        )
        extlanes[row["cell"]["lane"]][row["cell"]["student_label"]].append(row)
    extobserved = {}
    extdetail = {}
    for lane, bylabel in extlanes.items():
        require(set(bylabel) == {"F", "M"}, "external student labels missing")
        fm = {
            label: finite_interval(r["native_wdl"] for r in rs)
            for label, rs in bylabel.items()
        }
        require(fm["F"]["N"] == fm["M"]["N"], "unpaired external counts")
        extobserved[lane] = {
            "gain": (fm["M"]["gain"] - fm["F"]["gain"]) / 2,
            "lower": (fm["M"]["lower"] - fm["F"]["upper"]) / 2,
            "upper": (fm["M"]["upper"] - fm["F"]["lower"]) / 2,
            "observations": fm["M"]["N"] + fm["F"]["N"],
            "unknown": fm["M"]["U"] + fm["F"]["U"],
            "alias_excluded": 0,
        }
        extdetail[lane] = {
            "F": fm["F"],
            "M": fm["M"],
            "compute_classes": dict(
                collections.Counter(
                    r["compute157"]["classification"]
                    for rs in bylabel.values()
                    for r in rs
                )
            ),
            "zero_opponent_search_wins": sum(
                r["zero_opponent_search_win"] is True
                for rs in bylabel.values()
                for r in rs
            ),
        }
    ext = event(
        api,
        "external_m_vs_f_diagnostic",
        "strength",
        "external_current_student",
        "M/F",
        "external expected score difference across source-bound routes",
        "expected_score_difference",
        "external_oracle_diagnostic",
        extobserved,
        components,
        eligible=False,
        reason="heterogeneous opponent compute/oracle diagnostic; no global matched-compute strength credit",
    )
    events["strength/external_m_vs_f_diagnostic"] = ext
    available_families, available_macro = family_macro(sorted(extlanes), extobserved)
    shadow = ledger.load(api.RUN / "shadow157/SHADOW157.json")
    require(shadow["totals"]["lanes"] == 23, "shadow lane coverage mismatch")
    shadowrows = {
        lane: ledger.load(api.RUN / "shadow157" / lane / "REPORT157.json", h)
        for lane, h in shadow["reports"].items()
    }
    require(set(shadowrows) == set(api.lanes()), "shadow missing lane")
    sc = [sha(api.RUN / "shadow157" / lane / "REPORT157.json") for lane in api.lanes()]
    for namespace, key, description, unit, get in (
        (
            "learning",
            "shadow_m_vs_f",
            "normalized frozen-head F CE minus M CE",
            "nats_per_root",
            lambda r: (
                r["evaluation"]["F"]["test"]["reference_ce"]
                - r["evaluation"]["M"]["test"]["reference_ce"]
            ),
        ),
        (
            "learning",
            "shadow_costvar_vs_uniform",
            "sampled uniform CE minus costvar CE",
            "nats_per_root",
            lambda r: (
                r["evaluation"]["sample_uniform"]["test"]["reference_ce"]
                - r["evaluation"]["sample_costvar"]["test"]["reference_ce"]
            ),
        ),
        (
            "cost",
            "shadow_costvar_vs_uniform",
            "actual sampled shadow CPU saving including full scoring and native calls",
            "dimensionless_relative_cpu_saving",
            lambda r: (
                1
                - r["sampled"]["costvar"]["cost"]["cpu_ns"]
                / r["sampled"]["uniform"]["cost"]["cpu_ns"]
            ),
        ),
    ):
        events[namespace + "/" + key] = event(
            api,
            key,
            namespace,
            "frozen_head_" + key,
            "source-bound shadow",
            description,
            unit,
            key,
            {lane: point(get(r)) for lane, r in shadowrows.items()},
            sc,
        )
    coresetpath = api.RUN / "coreset157/CORESET157.json"
    coreset = None
    if coresetpath.exists():
        coreset = ledger.load(coresetpath)
        require(coreset["lanes"] == 23, "coreset incomplete")
        cs = []
        for lane, h in coreset["reports"].items():
            cs.append(ledger.add(api.RUN / "coreset157" / lane / "REPORT157.json", h))
        vals = coreset["test_ce_full_minus_coreset"]
        require(set(vals) == set(api.lanes()), "coreset missing lane")
        events["learning/coreset_vs_full"] = event(
            api,
            "coreset_vs_full",
            "learning",
            "frozen_head_coreset4",
            "coreset/full",
            "full-head test CE minus coreset-head test CE",
            "nats_per_root",
            "coreset4_vs_full",
            {lane: point(value) for lane, value in vals.items()},
            cs,
        )
    routepath = api.RUN / "teacher_route157/ROUTE157.json"
    route = ledger.load(routepath)
    rule = ledger.load(api.RUN / "teacher_route157/RULE157.json", route["rule_sha256"])
    selection = ledger.load(
        api.RUN / "teacher_route157/SELECTED157.json", route["selected_sha256"]
    )
    ledger.add(D / "teacher_route157.py", rule["source_sha256"])
    require(
        rule["plan_sha256"] == sha(api.PLAN)
        and selection["selection_uses_test"] is False
        and selection["rule_sha256"] == route["rule_sha256"],
        "teacher route selection provenance mismatch",
    )
    for path, value in route["fit_identities"].items():
        ledger.add(path, value)
    require(
        len(route["rows"]) == 69
        and {(x["lane"], x["seed"]) for x in route["rows"]}
        == {(lane, sd) for lane in api.lanes() for sd in api.SEEDS},
        "teacher route seed/lane coverage mismatch",
    )
    routeobs = {}
    for lane in api.lanes():
        rows = [r for r in route["rows"] if r["lane"] == lane]
        chosen = selection["selected"][lane]
        require(
            chosen["label"]
            == ("M" if max(chosen["calibration_differences"]) < 0 else "F"),
            "teacher route criterion mismatch",
        )
        require(
            all(
                r["selected"] == chosen["label"]
                and abs(r["gain"] - (r["F_test_ce"] - r["selected_test_ce"])) <= 1e-15
                for r in rows
            ),
            "teacher route test arithmetic mismatch",
        )
        routeobs[lane] = point(statistics.mean(r["gain"] for r in rows), 3)
    events["learning/teacher_route_vs_f"] = event(
        api,
        "teacher_route_vs_f",
        "learning",
        "seed_unanimous_calibration_route",
        "selected/F",
        "calibration-selected label test CE gain against fixed F",
        "nats_per_root",
        "teacher_route_vs_F",
        routeobs,
        [
            sha(routepath),
            route["rule_sha256"],
            route["selected_sha256"],
            *route["fit_identities"].values(),
        ],
    )
    return {
        "external": {
            "starts": 76,
            "lanes": extdetail,
            "available_lane_families": available_families,
            "available_lane_macro": available_macro,
            "summary": external,
        },
        "shadow": shadow,
        "coreset": coreset,
        "teacher_route": route,
    }, events


def complete_process_cost(api, ledger):
    rows = []
    for path in sorted((api.RUN / "commands").glob("*.json")):
        record = ledger.load(path)
        require(
            all(
                key in record
                for key in (
                    "waited_tree_cpu_ns",
                    "wrapper_cpu_ns",
                    "wall_ns",
                    "exit_code",
                    "scope",
                )
            ),
            "unknown outer process cost receipt schema",
        )
        rows.append({"path": path_key(api, path), "sha256": sha(path), **record})
    return {
        "receipts": rows,
        "waited_tree_cpu_ns": sum(r["waited_tree_cpu_ns"] for r in rows),
        "wrapper_cpu_ns": sum(r["wrapper_cpu_ns"] for r in rows),
        "boundary": "outer command process trees; nested native/lane/fit costs are diagnostics and are not added",
        "coverage": "only listed completed/failed wrapper invocations; standalone retiming/external scopes separately retained",
    }


def report(api):
    protocol(api)
    output = api.RUN / "analysis157/ANALYSIS157.json"
    if output.exists():
        old = read(output)
        require(
            old["identity"]["analysis_source_sha256"] == sha(__file__),
            "analysis source changed",
        )
        ledger = Ledger(api)
        ledger.merge(old["inputs"])
        return old
    ledger = Ledger(api)
    fit, fe = fit_analysis(api, ledger)
    binding, be = binding_analysis(api, ledger)
    games, ge = game_analysis(api, ledger)
    aux, ae = auxiliary_analysis(api, ledger)
    process_cost = complete_process_cost(api, ledger)
    identity = {
        "analysis_source_sha256": sha(__file__),
        "protocol_sha256": sha(D / "ANALYSIS_PROTOCOL157.json"),
        "plan_sha256": sha(api.PLAN),
        "input_manifest_sha256": digest(ledger.inputs),
        "binding_selection_sha256": sha(
            api.RUN / "analysis157/BINDING_SELECTION157.json"
        ),
    }
    namespaces = {n: {} for n in ("cost", "learning", "strength")}
    for key, value in {**fe, **be, **ge, **ae}.items():
        value["evidence_id"] = digest(
            {
                "identity": identity,
                "namespace": value["namespace"],
                "consumer": value["consumer"],
                "comparison": value["comparison"],
                "estimand": value["estimand"],
                "components": value["component_ids"],
            }
        )
        namespaces[value["namespace"]][value["name"]] = value
    result = {
        "schema": "origin157_analysis/v1",
        "status": "completed",
        "identity": identity,
        "inputs": ledger.inputs,
        "coverage": {
            "fits": fit["fits"],
            "inference": fit["inference_passed"],
            "native_games": games["total"],
            "binding_cells": binding["cells"],
            "external_starts": aux["external"]["starts"],
            "shadow_lanes": aux["shadow"]["totals"]["lanes"],
        },
        "namespaces": namespaces,
        "fits": fit,
        "binding": binding,
        "games": games,
        "complete_process_cost": process_cost,
        **aux,
    }
    save_new(output, result)
    lines = [
        "# Origin157 observed results",
        "",
        "All figures below describe the finite frozen campaign. Completion intervals are not confidence intervals.",
        "",
        f"- Verified fits/inference: {fit['fits']}/{fit['inference_passed']}; original SGD updates: {fit['updates']}.",
        f"- Native games: {games['total']} including {games['additional_pc_p_games']} conditional PC/P games; external starts:76.",
        "- Binding:736 calibration cells, frozen known-horizon scope rule,736 independent-window validation cells.",
        "",
        "| Namespace | Event | Six-family gain | Completion lower | Completion upper | Eligible |",
        "|---|---|---:|---:|---:|---|",
    ]
    for ns, items in namespaces.items():
        for key, e in items.items():
            m = e["macro"]
            fmt = lambda x: "missing" if x is None else f"{x:.8g}"
            lines.append(
                f"| {ns} | {key} | {fmt(m['gain'])} | {fmt(m['lower'])} | {fmt(m['upper'])} | {e['credit_eligible']} |"
            )
    lines += [
        "",
        "## Exactness and cost boundaries",
        "",
        json.dumps(fit["comparison_totals"], indent=2),
        "",
        "PC/P guard equality refers to the explicitly documented canonical decision projection; full ledger bytes also include different timing/provider metadata. Q/PC numerical differences are retained per tensor.",
        "",
        "Inner actual_fit CPU and complete lane invocation CPU are nested and are reported separately. External oracle/compute classes remain diagnostic; no missing outcome is converted to a draw.",
        "",
        f"Analysis source SHA256: `{identity['analysis_source_sha256']}`.",
        f"Input manifest SHA256: `{identity['input_manifest_sha256']}`.",
    ]
    (D / "RESULTS157.md").write_text("\n".join(lines) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=["protocol", "fits", "freeze-binding", "report"]
    )
    args = parser.parse_args()
    api = context()
    if args.stage == "protocol":
        value = protocol(api, True)
    elif args.stage == "freeze-binding":
        value = freeze_binding(api)
    elif args.stage == "fits":
        protocol(api)
        value = fit_analysis(api, Ledger(api))[0]
    else:
        value = report(api)
    print(
        json.dumps(
            {
                "stage": args.stage,
                "status": "completed",
                "schema": value.get("schema"),
                "source_sha256": sha(__file__),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
