#!/usr/bin/env python3
"""Independent C09 receipt/harness reconciliation; standard library, read-only.

No study module is imported. No model, fit, native process, optimizer, credit
operation, or remote write is invoked. All scientific inputs are read after
the root declares the campaign and credit artifacts quiescent. Results go to
stdout only. Original gradient NPZ payloads are deliberately not reread: A1
was closed separately and its source-bound analyzer report is cross-linked.

Usage:
  python c09_reconcile155.py --self-test
  python c09_reconcile155.py --docs D --run RUN --root ROOT
       [--checkpoint-manifest MANIFEST-C08.json] [--reviewer-sha SHA]
The reviewer-sha option binds this file when supplied to Python via stdin.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import statistics
import sys
import time

sys.dont_write_bytecode = True
FAMILY_LANES = {
    "tictactoe": ("tictactoe",),
    "chess": ("chess", "chess960"),
    "go": (
        "go5_cn",
        "go9_cn",
        "go9_jp",
        "go9_kr",
        "go13_cn",
        "go13_jp",
        "go13_kr",
        "go19_cn",
        "go19_jp",
        "go19_kr",
    ),
    "gomoku": (
        "gomoku7",
        "gomoku9",
        "gomoku15_std",
        "gomoku15_free",
        "gomoku15_renju",
        "gomoku15_omok",
        "gomoku15_caro",
        "rapfi15",
    ),
    "connect4": ("gravity_connect4",),
    "hex": ("hex5",),
}
FAMILY = {lane: family for family, lanes in FAMILY_LANES.items() for lane in lanes}
FAMILIES = tuple(FAMILY_LANES)
SEEDS = (1555101, 1555103)
LABELS = ("F", "M", "G", "D", "P")
ARMS = ("F", "M", "G", "C", "Z")
CONTEXTS = ("repeat_root", "forward_descendant", "trained_epoch", "repeat8")
RESOURCES = ("fixed_logical", "cpu")
COST_COMPARISONS = ("M/F", "G/F", "C/F", "Z/F", "G/M", "G/C")
LEARNING_COMPARISONS = ("M/F", "G/F", "D/G", "P/G", "P/D")
GAME_COMPARISONS = {
    "search": ("M/F", "G/F", "C/F"),
    "weight": ("M/F", "G/F", "D/G", "P/D"),
}
ROUTES = {
    "M/F": "N155-C01",
    "G/F": "N155-C02",
    "C/F": "N155-C03",
    "D/G": "N155-C07",
    "P/G": "N155-R07",
    "P/D": "N155-R07",
}
METRICS = {
    "base_CE_MSE_improvement": "loss",
    "hinge_improvement": "hinge_excess",
    "proxy_regret_improvement": "raw_class_worst_member_proxy_regret",
}
PINS = {
    "analyze155.py": "919046a45b4f9b926050049bc98c53d763de7d08bdcdd805b5599e05a559b5d1",
    "credit155.py": "533f3ed4f6d9a07482750d9fbe3f2c589c5ead12a6dae4b985cf1e477bf5906a",
    "reconcile_fit155.py": "02d99f3443b8f9067a6048af8d8afa5d8fab4a0baee0126275321a163a6d5d42",
    "research155.py": "7a84536aa4adee707717427c73962c0564d990493256343abfe162644251c165",
    "fit155.py": "ddfc65a11aae1e253113b1ebe353dcb4812ebba9d70737cf5ade0dd2246739de",
    "harness155.py": "6ebb2da965f05222013d89a061e777a859ecc2ad9bac402dcc40a764881493cc",
    "NUMERICS155.md": "62c99b6342651aad637024d30657e69fb8a3a15ced42d48f26f63518ae0f5fd1",
    "EXECUTION_CONTRACT155.json": "01db18c4378b26c77e9f37412def3c3b1351aff50aceeba97f9b2ec28c63cdfe",
}
SCORE_SCOPE = "Scores recomputed from exact raw receipts; semantic credit context remains unchanged"


class ReviewFailure(Exception):
    def __init__(self, field, detail=None):
        self.field, self.detail = field, detail
        super().__init__(
            field + (": " + repr(detail)[:800] if detail is not None else "")
        )


def require(condition, field, detail=None):
    if not condition:
        raise ReviewFailure(field, detail)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def number(actual, expected, field):
    require(
        type(actual) in (int, float) and math.isfinite(actual),
        field,
        "nonfinite/non-numeric",
    )
    require(
        math.isfinite(expected)
        and math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-14),
        field,
        {"actual": actual, "expected": expected},
    )


def tree(actual, expected, field):
    if isinstance(expected, dict):
        require(
            isinstance(actual, dict) and set(actual) == set(expected), field + ".keys"
        )
        for key, value in expected.items():
            tree(actual[key], value, field + "." + str(key))
    elif isinstance(expected, list):
        require(
            isinstance(actual, list) and len(actual) == len(expected), field + ".length"
        )
        for i, value in enumerate(expected):
            tree(actual[i], value, field + "." + str(i))
    elif type(expected) is float:
        number(actual, expected, field)
    else:
        require(
            type(actual) is type(expected) and actual == expected,
            field,
            (actual, expected),
        )


def equal_family(rows, metric):
    # Deliberately independent of analyze155.macro and credit155 helpers.
    lane_values = {}
    for lane in FAMILY:
        values = [row[metric] for row in rows if row["lane"] == lane]
        require(
            values and all(math.isfinite(v) for v in values),
            "aggregate.coverage." + lane,
        )
        lane_values[lane] = math.fsum(values) / len(values)
    families = {
        family: math.fsum(lane_values[lane] for lane in lanes) / len(lanes)
        for family, lanes in FAMILY_LANES.items()
    }
    return {
        "lanes": lane_values,
        "families": families,
        "macro": math.fsum(families.values()) / len(FAMILIES),
    }


def completion(rows):
    n = len(rows)
    counts = Counter(row["candidate_outcome"] for row in rows)
    require(set(counts) <= {None, -1, 0, 1}, "games.outcome_domain")
    known_sum = math.fsum(
        value for value in (r["candidate_outcome"] for r in rows) if value is not None
    )
    unknown = counts[None]
    interval = (
        [(known_sum - unknown) / n, (known_sum + unknown) / n] if n else [-1.0, 1.0]
    )
    return {
        "N": n,
        "W": counts[1],
        "D": counts[0],
        "L": counts[-1],
        "unknown": unknown,
        "completion_interval": interval,
    }


def summarize_games(rows):
    eligible = [row for row in rows if row["strength_credit_eligible"]]
    families = {
        family: completion([r for r in eligible if FAMILY[r["lane"]] == family])
        for family in FAMILIES
    }
    return {
        "all": completion(rows),
        "eligible": completion(eligible),
        "alias_null_controls": len(rows) - len(eligible),
        "families": families,
        "macro_completion_interval": [
            math.fsum(v["completion_interval"][i] for v in families.values())
            / len(FAMILIES)
            for i in (0, 1)
        ],
        "status_counts": dict(Counter(r["status"] for r in rows)),
        "overlap_games": sum(r["overlap"] for r in rows),
    }


def clip(value, bound):
    return min(bound, max(-bound, value))


def normalized(logs):
    maximum = max(logs.values())
    exponentials = {key: math.exp(value - maximum) for key, value in logs.items()}
    total = math.fsum(exponentials.values())
    return {
        key: 0.2 / len(logs) + 0.8 * value / total
        for key, value in exponentials.items()
    }


class Review:
    def __init__(self, docs, run, root):
        self.docs, self.run, self.root = map(
            lambda p: Path(p).resolve(), (docs, run, root)
        )
        self.files, self.stats = {}, {}
        self.phase = "source_identity"
        self.report = {
            "schema": "origin155_independent_C09_review/v1",
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "status": "running",
            "scope": {
                "independent": "all raw cost/fit/game receipts, derived aggregates, empirical proposals and harness replay",
                "not_reexecuted": [
                    "training",
                    "model inference",
                    "native searches",
                    "games",
                    "credit application",
                ],
                "gradient_payloads": "not reread; source-bound A1 analyzer reconciliation cross-linked only",
            },
            "numeric_comparison": {
                "relative_tolerance": 1e-12,
                "absolute_tolerance": 1e-14,
                "integer_counts_and_identity_sets": "exact",
            },
        }

    @staticmethod
    def stamp(path):
        s = path.stat()
        return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_mode)

    def sha(self, path):
        path = Path(path).resolve()
        if str(path) in self.files:
            return self.files[str(path)]["sha256"]
        before = self.stamp(path)
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1048576), b""):
                h.update(block)
        require(self.stamp(path) == before, "input_changed_while_hashing", str(path))
        self.files[str(path)] = {"sha256": h.hexdigest(), "bytes": before[2]}
        self.stats[str(path)] = before
        return h.hexdigest()

    def read(self, path):
        path = Path(path).resolve()
        before = self.stamp(path)
        data = path.read_bytes()
        require(self.stamp(path) == before, "input_changed_while_reading", str(path))
        entry = {"sha256": digest(data), "bytes": len(data)}
        if str(path) in self.files:
            require(
                self.files[str(path)] == entry, "input_changed_between_reads", str(path)
            )
        self.files[str(path)], self.stats[str(path)] = entry, before
        return json.loads(
            data,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ReviewFailure("nonfinite_json", value)
            ),
        )

    def begin(self):
        d, run = self.docs, self.run
        for name, wanted in PINS.items():
            require(self.sha(d / name) == wanted, "source_pin." + name)
        self.plan = self.read(d / "PLAN155.json")
        self.result = self.read(d / "RESULTS155.json")
        p, r = self.plan, self.result
        require(set(p["lanes"]) == set(FAMILY) and len(p["lanes"]) == 23, "plan.lanes")
        require(set(p["families"]) == set(FAMILIES), "plan.families")
        require(
            p["seeds"] == list(SEEDS) and p["student_labels"] == list(LABELS),
            "plan.students",
        )
        require(
            p["cost"]
            == {
                "arms": list(ARMS),
                "caps": [16, 32],
                "cells_per_window": 1840,
                "contexts": list(CONTEXTS),
                "resource_modes": list(RESOURCES),
                "windows": 2,
            },
            "plan.cost",
        )
        self.plan_sha = self.sha(d / "PLAN155.json")
        self.panel = self.read(run / "learning155/PANEL155.json")
        self.binary_sha = self.sha(run / "mcts_demo155")
        require(
            r["plan_sha256"] == self.plan_sha
            and r["binary_sha256"] == p["binary_sha256"] == self.binary_sha,
            "results.plan_binary",
        )
        require(
            r["panel_sha256"]
            == p["panel_sha256"]
            == self.sha(run / "learning155/PANEL155.json"),
            "results.panel",
        )
        require(
            r["analyzer_sha256"] == PINS["analyze155.py"]
            and r["reconciler_sha256"] == PINS["reconcile_fit155.py"],
            "results.analysis_sources",
        )
        for key, path in (
            ("scoring_sha256", d / "NUMERICS155.md"),
            ("contract_sha256", d / "EXECUTION_CONTRACT155.json"),
            ("driver_sha256", d / "research155.py"),
            ("fit_driver_sha256", d / "fit155.py"),
            ("common_sha256", d / "common155.py"),
            ("gate_driver_sha256", d / "gate155.py"),
            ("input_amendment_sha256", d / "INPUT_AMENDMENT155.json"),
            ("gate_sha256", run / "gate155/GATE155.json"),
            ("blind_gate_sha256", run / "gate155/BLIND155.json"),
            ("calibration_sha256", run / "budget155/CALIBRATION155.json"),
            (
                "helper_sha256",
                self.root
                / "docs/research/quartz_origin152_adaptive_memory_20261204/learning152.py",
            ),
        ):
            require(self.sha(path) == p[key], "plan.input." + key)
        require(
            r["windows"] == 2
            and r["cost_cells"] == 3680
            and r["training"]["fits"] == 230
            and r["native_game_total"] == 506,
            "results.population",
        )
        self.context_base = {
            "plan_sha256": self.plan_sha,
            "binary_sha256": p["binary_sha256"],
            "panel_sha256": p["panel_sha256"],
            "scoring_sha256": p["scoring_sha256"],
        }
        self.score_source = {
            "results_sha256": self.sha(d / "RESULTS155.json"),
            "analyzer_sha256": PINS["analyze155.py"],
            "reconciler_sha256": PINS["reconcile_fit155.py"],
            "scope": SCORE_SCOPE,
        }
        self.proposals = []
        self.report["identities"] = {
            "plan_sha256": self.plan_sha,
            "results_sha256": self.score_source["results_sha256"],
            "sources": PINS,
            "frozen_plan_source_commit": p["source_commit"],
        }

    def add_proposal(
        self, kind, resource, comparison, rows, raw_map, artifact, score, metrics
    ):
        context = self.context_base | {
            "kind": kind,
            "resource_estimand": resource,
            "comparison": comparison,
        }
        self.proposals.append(
            {
                "candidate": ROUTES[comparison],
                "context": context,
                "raw_id_map": raw_map,
                "artifact": str(self.docs / artifact),
                "score": score,
                "metrics": {"score_source": self.score_source, **metrics},
            }
        )

    def costs(self):
        self.phase = "raw_costs_and_aggregates"
        pairs = self.read(self.docs / "COST_PAIRS155_ALL.json")
        pair_index = {row["id"]: row for row in pairs}
        require(len(pairs) == len(pair_index) == 4416, "cost.pair_population")
        raw_ids, expected_ids, computed = {}, set(), []
        for w, lane, ctx, cap, resource in product(
            (0, 1), self.plan["lanes"], CONTEXTS, (16, 32), RESOURCES
        ):
            cells = {}
            for arm in ARMS:
                identity = f"w{w}-{lane}-{ctx}-{cap}-{resource}-{arm}"
                path = self.run / "cost155" / (identity + ".json")
                x = self.read(path)
                spec = {
                    "window": w,
                    "lane": lane,
                    "context": ctx,
                    "cap": cap,
                    "resource": resource,
                    "arm": arm,
                    "id": identity,
                }
                require(
                    x["cell"] == spec
                    and x["plan_sha256"] == self.plan_sha
                    and x["binary_sha256"] == self.binary_sha,
                    "cost.raw_context",
                    identity,
                )
                require(
                    x["status"] == "completed"
                    and x["native_process"]["exit_code"] == 0,
                    "cost.incomplete",
                    identity,
                )
                require(
                    type(x["allin_cpu_ns"]) is int
                    and x["allin_cpu_ns"] > 0
                    and x["allin_cpu_ns"]
                    == x["native_process"]["cpu_ns"] + x["client_cpu_ns"],
                    "cost.cpu_identity",
                    identity,
                )
                require(
                    x["client_cpu_ns"] >= 0
                    and x["native_process"]["cpu_ns"] >= 0
                    and x["allin_wall_ns"] > 0,
                    "cost.cost_domain",
                )
                require(
                    len(x["queries"]) == (8 if ctx == "repeat8" else 2),
                    "cost.query_count",
                    identity,
                )
                require(
                    x["physical_calls"]
                    == sum(q["evaluator_calls"] for q in x["queries"])
                    and x["logical_iterations"]
                    == sum(q["iterations"] for q in x["queries"]),
                    "cost.work_totals",
                    identity,
                )
                raw_ids[identity] = self.sha(path)
                cells[arm] = x
            if resource == "fixed_logical":
                baseline = [
                    (q["policy"], q["chosen"], q["root_value"])
                    for q in cells["F"]["queries"]
                ]
                for arm in ARMS:
                    require(
                        [
                            (q["policy"], q["chosen"], q["root_value"])
                            for q in cells[arm]["queries"]
                        ]
                        == baseline,
                        "cost.fixed_logical_policy",
                        (w, lane, ctx, cap, arm),
                    )
            for comparison in COST_COMPARISONS:
                a, b = comparison.split("/")
                aa, bb = cells[a], cells[b]
                identity = f"w{w}|{lane}|{ctx}|{cap}|{resource}|{comparison}"
                expected_ids.add(identity)
                require(identity in pair_index, "cost.missing_pair", identity)
                row = pair_index[identity]
                expected_raw = {
                    "base": raw_ids[bb["cell"]["id"]],
                    "candidate": raw_ids[aa["cell"]["id"]],
                }
                expected = {
                    "id": identity,
                    "window": w,
                    "lane": lane,
                    "family": FAMILY[lane],
                    "context": ctx,
                    "cap": cap,
                    "resource": resource,
                    "comparison": comparison,
                    "base_id": bb["cell"]["id"],
                    "candidate_id": aa["cell"]["id"],
                    "raw_sha256": expected_raw,
                    "pair_sha256": digest(
                        json.dumps(expected_raw, sort_keys=True).encode()
                    ),
                    "cpu_ratio": aa["allin_cpu_ns"] / bb["allin_cpu_ns"],
                    "log2_cpu_ratio": math.log2(
                        aa["allin_cpu_ns"] / bb["allin_cpu_ns"]
                    ),
                    "wall_ratio": aa["allin_wall_ns"] / bb["allin_wall_ns"],
                    "cpu_saving_ns_per_query": (bb["allin_cpu_ns"] - aa["allin_cpu_ns"])
                    / len(aa["queries"]),
                    "physical_ratio": aa["physical_calls"]
                    / max(1, bb["physical_calls"]),
                    "logical_ratio": aa["logical_iterations"]
                    / max(1, bb["logical_iterations"]),
                    "chosen_disagreements": sum(
                        qa["chosen"] != qb["chosen"]
                        for qa, qb in zip(aa["queries"], bb["queries"])
                    ),
                }
                tree(row, expected, "cost.pair." + identity)
                computed.append(expected)
        require(
            set(pair_index) == expected_ids
            and self.result["raw_cost_sha256"] == raw_ids,
            "cost.identity_maps",
        )
        require(
            {p.stem for p in (self.run / "cost155").glob("*.json")} == set(raw_ids),
            "cost.raw_file_population",
        )
        require(
            self.result["paired_contrasts"] == 4416
            and self.result["fixed_logical_equal_contrasts"] == 2208,
            "cost.contrast_counts",
        )
        summaries = {}
        for resource in RESOURCES:
            summaries[resource] = {}
            for comparison in COST_COMPARISONS:
                rows = [
                    row
                    for row in computed
                    if row["resource"] == resource and row["comparison"] == comparison
                ]
                agg = equal_family(rows, "log2_cpu_ratio")
                observed = self.result["cost"][resource][comparison]
                for key in ("lanes", "families", "macro"):
                    tree(
                        observed[key],
                        agg[key],
                        "cost.aggregate." + resource + "." + comparison + "." + key,
                    )
                ratio = 2 ** agg["macro"]
                number(observed["macro_cpu_geomean_ratio"], ratio, "cost.geomean")
                windows = {
                    str(w): 2
                    ** equal_family(
                        [row for row in rows if row["window"] == w], "log2_cpu_ratio"
                    )["macro"]
                    for w in (0, 1)
                }
                tree(observed["windows"], windows, "cost.windows")
                tree(
                    observed["family_cpu_geomean_ratio"],
                    {k: 2**v for k, v in agg["families"].items()},
                    "cost.family_ratios",
                )
                tree(
                    observed["additive_saving_ns_per_query"],
                    equal_family(rows, "cpu_saving_ns_per_query"),
                    "cost.additive",
                )
                contexts = {}
                for context_name in CONTEXTS:
                    context_rows = [
                        row for row in rows if row["context"] == context_name
                    ]
                    contexts[context_name] = {
                        "cpu_geomean_ratio": 2
                        ** equal_family(context_rows, "log2_cpu_ratio")["macro"],
                        "median_physical_ratio": statistics.median(
                            row["physical_ratio"] for row in context_rows
                        ),
                        "median_logical_ratio": statistics.median(
                            row["logical_ratio"] for row in context_rows
                        ),
                    }
                tree(observed["contexts"], contexts, "cost.contexts")
                summaries[resource][comparison] = {
                    "macro_log2_cpu_ratio": agg["macro"],
                    "macro_cpu_geomean_ratio": ratio,
                    "windows": windows,
                    "families": agg["families"],
                    "pairs": len(rows),
                }
                if comparison in ("M/F", "G/F", "C/F"):
                    raw = {
                        row[role + "_id"]: row["raw_sha256"][role]
                        for row in rows
                        for role in ("base", "candidate")
                    }
                    require(len(raw) == 736, "cost.credit_raw_count")
                    self.add_proposal(
                        "cost",
                        resource + ":full_native_wait4_plus_client_cpu",
                        comparison,
                        rows,
                        raw,
                        "COST_PAIRS155_ALL.json",
                        -agg["macro"],
                        {
                            "macro_log2_cpu_ratio": agg["macro"],
                            "macro_cpu_geomean_ratio": ratio,
                            "windows": windows,
                            "pair_count": len(rows),
                            "pair_id_sha256": {
                                row["id"]: row["pair_sha256"] for row in rows
                            },
                        },
                    )
        self.report["cost"] = {
            "cells": len(raw_ids),
            "pairs": len(computed),
            "fixed_logical_equal_contrasts": 2208,
            "raw_id_map_sha256": digest(canonical(raw_ids)),
            "summary": summaries,
        }
        print(
            "C09_PROGRESS raw costs and aggregates verified",
            file=sys.stderr,
            flush=True,
        )

    def learning(self):
        self.phase = "raw_fits_and_learning"
        fits, fit_hashes = {}, {}
        self.model_hashes = {}
        for lane in self.plan["lanes"]:
            teacher_sha = self.sha(self.run / "learning155/teachers" / (lane + ".json"))
            for seed in SEEDS:
                initial_sha = self.sha(
                    self.run / "learning155/models" / lane / str(seed) / "init.bin"
                )
                for label in LABELS:
                    stem = self.run / "learning155/models" / lane / str(seed) / label
                    path = stem.with_suffix(".fit.json")
                    x = self.read(path)
                    key = (lane, seed, label)
                    require(
                        (x["lane"], x["seed"], x["arm"]) == key
                        and x["plan_sha256"] == self.plan_sha
                        and x["teacher_sha256"] == teacher_sha
                        and x["initial_sha256"] == initial_sha,
                        "fit.context",
                        key,
                    )
                    model_sha = self.sha(stem.with_suffix(".bin"))
                    require(
                        x["status"] == "completed"
                        and x["updates"] == 48
                        and x["selection"] == "fixed_final_update"
                        and x["final_sha256"] == model_sha
                        and x["changed_parameters"] > 0,
                        "fit.completion",
                        key,
                    )
                    fits[key], fit_hashes[key], self.model_hashes[key] = (
                        x,
                        self.sha(path),
                        model_sha,
                    )
        self.fits = fits
        rows = self.read(self.docs / "LEARNING_PAIRS155_ALL.json")
        indexed = {(r["lane"], r["seed"], r["comparison"]): r for r in rows}
        expected_keys = set(product(self.plan["lanes"], SEEDS, LEARNING_COMPARISONS))
        require(
            set(indexed) == expected_keys and len(rows) == len(indexed) == 230,
            "learning.pair_population",
        )
        computed = []
        for lane, seed, comparison in sorted(expected_keys):
            a, b = comparison.split("/")
            aa, bb = fits[lane, seed, a], fits[lane, seed, b]
            ar, br = aa["heldout_reference"]["test"], bb["heldout_reference"]["test"]
            expected = {
                "id": f"{lane}|{seed}|{comparison}",
                "lane": lane,
                "family": FAMILY[lane],
                "seed": seed,
                "comparison": comparison,
                "alias": aa["final_sha256"] == bb["final_sha256"],
                **{metric: br[raw] - ar[raw] for metric, raw in METRICS.items()},
                "candidate_reference_coverage": ar["reference_visited_fraction"],
                "candidate_alias_floor": ar["alias_floor"],
                "raw_sha256": {
                    "candidate": fit_hashes[lane, seed, a],
                    "baseline": fit_hashes[lane, seed, b],
                },
            }
            tree(indexed[lane, seed, comparison], expected, "learning.pair")
            if expected["alias"]:
                require(
                    all(expected[k] == 0 for k in METRICS),
                    "learning.alias_nonzero_delta",
                )
            computed.append(expected)
        summaries = {}
        for comparison in LEARNING_COMPARISONS:
            selected = [row for row in computed if row["comparison"] == comparison]
            summary = {metric: equal_family(selected, metric) for metric in METRICS}
            summary["aliases"] = sum(row["alias"] for row in selected)
            tree(
                self.result["training"]["comparisons"][comparison],
                summary,
                "learning.aggregate." + comparison,
            )
            summaries[comparison] = {
                metric: {"macro": value["macro"], "families": value["families"]}
                for metric, value in summary.items()
                if metric != "aliases"
            } | {"aliases": summary["aliases"]}
            if comparison != "P/D":
                a, b = comparison.split("/")
                raw = {
                    f"fit:{row['lane']}:{row['seed']}:{label}": row["raw_sha256"][role]
                    for row in selected
                    for role, label in (("candidate", a), ("baseline", b))
                }
                require(len(raw) == 92, "learning.credit_raw_count")
                self.add_proposal(
                    "learning",
                    "heldout_common_reference_CE_plus_MSE",
                    comparison,
                    selected,
                    raw,
                    "LEARNING_PAIRS155_ALL.json",
                    summary["base_CE_MSE_improvement"]["macro"],
                    {
                        "pair_count": len(selected),
                        "aliases": summary["aliases"],
                        "base_CE_MSE_improvement": summary["base_CE_MSE_improvement"],
                        "hinge_improvement_not_extra_credit": summary[
                            "hinge_improvement"
                        ],
                        "proxy_regret_improvement_not_extra_credit": summary[
                            "proxy_regret_improvement"
                        ],
                    },
                )
        t = self.result["training"]
        require(
            t["total_optimizer_updates"] == 11040 and t["updates_per_fit"] == 48,
            "learning.update_count",
        )
        require(
            t["extra_head_gradient_calls"]
            == sum(x["extra_head_gradient_calls"] for x in fits.values())
            and t["manual_accepted_corrections"]
            == sum(x["manual_corrections_accepted"] for x in fits.values()),
            "learning.recorded_P_counts",
        )
        tree(
            t["training_cpu_ns_by_arm"],
            {
                a: sum(
                    x["train_cpu_ns"] for (l, s, label), x in fits.items() if label == a
                )
                for a in LABELS
            },
            "learning.training_CPU_subtotals",
        )
        archive_report = t["original_gradient_verification"]
        checks = {(c["lane"], c["seed"], c["arm"]): c for c in archive_report["checks"]}
        require(
            len(checks)
            == len(archive_report["checks"])
            == archive_report["archives"]
            == 230
            and set(checks) == set(fits)
            and archive_report["primary_named_step_tensors"] == 66240,
            "A1.report_population",
        )
        for key, check in checks.items():
            require(
                check["archive_sha256"] == fits[key]["gradient_archive"]["sha256"]
                and check["context_reconciliation"]["status"] == "reconciled"
                and check["context_reconciliation"]["inputs_bound"] is True
                and check["context_reconciliation"]["final_model_bound"] is True,
                "A1.report_binding",
                key,
            )
        self.report["learning"] = {
            "fits": len(fits),
            "pairs": len(computed),
            "optimizer_updates": 11040,
            "summary": summaries,
            "fit_identity_map_sha256": digest(
                canonical({"|".join(map(str, k)): v for k, v in fit_hashes.items()})
            ),
            "P_local_guard_reported": t["P_local_guard"],
            "A1_scope": "230 analyzer reconciliation records cross-linked; NPZ payloads not independently reread",
        }
        print(
            "C09_PROGRESS raw fits and learning aggregates verified",
            file=sys.stderr,
            flush=True,
        )

    def games(self):
        self.phase = "raw_games_and_completion_bounds"
        rows, raw_ids, summaries = [], {}, {}
        for lane in self.plan["lanes"]:
            frozen_sha = self.sha(self.run / "frozen_models" / (lane + ".bin"))
            require(
                frozen_sha == self.plan["frozen_models"][lane]["F"],
                "game.frozen_model",
                lane,
            )
            opening = self.panel["lanes"][lane]["splits"]["play"][0]
            for kind, comparisons in GAME_COMPARISONS.items():
                for comparison, seed, side in product(
                    comparisons, (0,) if kind == "search" else SEEDS, (1, -1)
                ):
                    a, b = comparison.split("/")
                    identity = f"{kind}-{a}{b}-{lane}-{seed}-{side}"
                    spec = {
                        "id": identity,
                        "lane": lane,
                        "kind": kind,
                        "comparison": comparison,
                        "candidate": a,
                        "baseline": b,
                        "seed": seed,
                        "candidate_player": side,
                        "opening_index": 0,
                        "opening": opening,
                    }
                    path = self.run / "learning155/games" / (identity + ".json")
                    g = self.read(path)
                    require(
                        g["spec"] == spec
                        and g["plan_sha256"] == self.plan_sha
                        and g["status"] != "running",
                        "game.context",
                        identity,
                    )
                    candidate = (
                        frozen_sha
                        if kind == "search"
                        else self.model_hashes[lane, seed, a]
                    )
                    baseline = (
                        frozen_sha
                        if kind == "search"
                        else self.model_hashes[lane, seed, b]
                    )
                    require(
                        g["model_identities"][str(side)]["sha256"] == candidate
                        and g["model_identities"][str(-side)]["sha256"] == baseline,
                        "game.model_identity",
                        identity,
                    )
                    alias = kind == "weight" and candidate == baseline
                    require(
                        g["alias_null_control"] is alias
                        and g["strength_credit_eligible"] is (not alias),
                        "game.alias_eligibility",
                        identity,
                    )
                    outcome = g["candidate_outcome"]
                    require(
                        outcome is None
                        or (type(outcome) in (int, float) and outcome in (-1, 0, 1)),
                        "game.outcome",
                        identity,
                    )
                    if outcome is not None:
                        require(
                            g["status"] == "completed"
                            and g["native_process"]["exit_code"] == 0
                            and g["last_state"]["terminal"]
                            and outcome == g["last_state"]["outcome_first"] * side,
                            "game.terminal_score",
                            identity,
                        )
                    raw_ids[identity] = self.sha(path)
                    rows.append(
                        {
                            "id": identity,
                            "lane": lane,
                            "kind": kind,
                            "comparison": comparison,
                            "candidate_outcome": outcome,
                            "strength_credit_eligible": not alias,
                            "status": g["status"],
                            "overlap": bool(g["overlap_encounters"]),
                        }
                    )
        require(
            len(rows) == len(raw_ids) == 506
            and self.result["raw_game_sha256"] == raw_ids,
            "game.raw_population",
        )
        require(
            {p.stem for p in (self.run / "learning155/games").glob("*.json")}
            == set(raw_ids),
            "game.raw_file_population",
        )
        for kind, comparisons in GAME_COMPARISONS.items():
            summaries[kind] = {}
            for comparison in comparisons:
                selected = [
                    row
                    for row in rows
                    if row["kind"] == kind and row["comparison"] == comparison
                ]
                summary = summarize_games(selected)
                tree(
                    self.result["native_games"][kind][comparison],
                    summary,
                    "game.aggregate." + kind + "." + comparison,
                )
                summaries[kind][comparison] = summary
                lo, hi = summary["macro_completion_interval"]
                score = lo if lo > 0 else hi if hi < 0 else 0.0
                self.add_proposal(
                    "strength",
                    "native_" + kind + ":nominal16_completion_interval",
                    comparison,
                    selected,
                    {r["id"]: raw_ids[r["id"]] for r in selected},
                    "RESULTS155.json",
                    score,
                    {
                        "macro_completion_interval": [lo, hi],
                        "eligible": summary["eligible"],
                        "planned": summary["all"],
                        "alias_null_controls": summary["alias_null_controls"],
                        "status": "descriptive identification interval, not a confidence interval",
                    },
                )
        self.report["games"] = {
            "records": 506,
            "raw_id_map_sha256": digest(canonical(raw_ids)),
            "summary": summaries,
            "empty_eligible_family_convention": "[-1,1] is uninformative, not an empirical N=0 fraction",
        }
        print(
            "C09_PROGRESS game eligibility and completion bounds verified",
            file=sys.stderr,
            flush=True,
        )

    def harness(self):
        self.phase = "proposals_and_harness_replay"
        d = self.docs
        mapping = self.read(d / "CREDIT_PLAN155.json")
        receipt = self.read(d / "CREDIT_RECEIPT155.json")
        before = self.read(d / "harness_snapshots/C08_before_empirical.json")
        after = self.read(d / "harness_snapshots/C08_after_empirical.json")
        current = self.read(d / "MATHHARNESS155.json")
        require(
            mapping["route_mapping"] == ROUTES
            and mapping["score_rules_frozen_before_science"] is True,
            "credit.route_mapping",
        )
        require(
            len(self.proposals) == 17
            and sum(len(p["raw_id_map"]) for p in self.proposals) == 5290,
            "credit.expected_population",
        )
        tree(mapping["credits"], self.proposals, "credit.proposals")
        require(
            receipt["status"] == "implementation_verified"
            and receipt["script_sha256"] == PINS["credit155.py"]
            and receipt["credit_plan_sha256"] == self.sha(d / "CREDIT_PLAN155.json")
            and receipt["before_sha256"]
            == self.sha(d / "harness_snapshots/C08_before_empirical.json")
            and receipt["after_sha256"]
            == self.sha(d / "harness_snapshots/C08_after_empirical.json"),
            "credit.receipt_identities",
        )
        require(
            before["components"] == {}
            and not any(e["kind"] == "empirical" for e in before["evidence"].values()),
            "harness.before_empirical",
        )
        require(
            before["parent"] == after["parent"]
            and before["contracts"] == after["contracts"]
            and before["stage_history"] == after["stage_history"]
            and set(before["candidates"]) == set(after["candidates"]),
            "harness.nonempirical_invariants",
        )
        require(
            after["contracts"]["proposal_floor"] == 0.2
            and after["contracts"]["lineage_transfer_coefficient"] == 0.25
            and after["contracts"]["same_semantic_trial_cannot_be_recredited"] is True,
            "harness.contract",
        )
        logs = {key: row["log_priority"] for key, row in before["candidates"].items()}
        for key, row in before["candidates"].items():
            lineage = row.get("lineage", [])
            prior = (
                0.25
                * math.fsum(
                    before["parent"]["candidates"][item]["log_priority"]
                    for item in lineage
                )
                / max(1, len(lineage))
            )
            number(row["initial_log_priority"], prior, "harness.prior." + key)
            number(row["log_priority"], prior, "harness.pre_credit_priority." + key)
        for key, weight in normalized(logs).items():
            number(
                before["candidates"][key]["proposal_weight"],
                weight,
                "harness.before_weight",
            )
        empirical = {
            key: event
            for key, event in after["evidence"].items()
            if event["kind"] == "empirical"
        }
        require(
            len(empirical) == 17
            and {e["empirical_sequence"] for e in empirical.values()}
            == set(range(1, 18)),
            "harness.empirical_sequences",
        )
        require(
            {k: v for k, v in after["evidence"].items() if v["kind"] != "empirical"}
            == before["evidence"],
            "harness.stage_evidence_unchanged",
        )
        components, events, seen_contexts = {}, [], set()
        for seq, proposal in enumerate(self.proposals, 1):
            context = proposal["context"]
            ck = digest(canonical(context))
            require(ck not in seen_contexts, "harness.duplicate_context")
            seen_contexts.add(ck)
            keys = [ck + ":" + raw_id for raw_id in sorted(proposal["raw_id_map"])]
            require(
                not (set(keys) & set(components)),
                "harness.duplicate_semantic_component",
            )
            eid = "empirical:" + digest(json.dumps(keys).encode())
            require(eid in empirical, "harness.evidence_id", eid)
            event = empirical[eid]
            for key in ("candidate", "context", "metrics"):
                tree(event[key], proposal[key], "harness.event." + key)
            require(
                event["raw_id_sha_map"] == proposal["raw_id_map"]
                and event["empirical_sequence"] == seq,
                "harness.event.raw_sequence",
            )
            artifact = Path(proposal["artifact"])
            require(
                event["artifact"] == str(artifact.relative_to(self.root))
                and event["artifact_sha256"] == self.sha(artifact),
                "harness.artifact_identity",
            )
            score = clip(proposal["score"], 1.0)
            candidate = proposal["candidate"]
            previous, updated = logs[candidate], clip(logs[candidate] + score, 4.0)
            number(event["score"], score, "harness.score")
            number(event["log_priority_before"], previous, "harness.priority_before")
            number(event["log_priority_after"], updated, "harness.priority_after")
            logs[candidate] = updated
            components.update({key: eid for key in keys})
            events.append(
                {
                    "sequence": seq,
                    "evidence": eid,
                    "candidate": candidate,
                    "kind": context["kind"],
                    "resource": context["resource_estimand"],
                    "comparison": context["comparison"],
                    "raw_components": len(keys),
                    "unclipped_score": proposal["score"],
                    "score": score,
                    "priority_before": previous,
                    "priority_after": updated,
                }
            )
        require(
            len(components) == 5290 and after["components"] == components,
            "harness.component_map",
        )
        require(
            receipt["empirical_events"] == 17
            and receipt["context_locked_components"] == 5290
            and len(receipt["events"]) == 17,
            "harness.receipt_counts",
        )
        weights = normalized(logs)
        require(set(receipt["weights"]) == set(logs), "harness.receipt_weight_keys")
        for key, row in after["candidates"].items():
            number(row["log_priority"], logs[key], "harness.final_priority." + key)
            number(row["proposal_weight"], weights[key], "harness.final_weight." + key)
            number(
                receipt["weights"][key]["log_priority"],
                logs[key],
                "harness.receipt_priority",
            )
            number(
                receipt["weights"][key]["proposal_weight"],
                weights[key],
                "harness.receipt_weight",
            )
            require(
                {
                    k: v
                    for k, v in row.items()
                    if k not in ("log_priority", "proposal_weight")
                }
                == {
                    k: v
                    for k, v in before["candidates"][key].items()
                    if k not in ("log_priority", "proposal_weight")
                },
                "harness.candidate_metadata",
            )
        for observed, expected, proposal in zip(
            receipt["events"], events, self.proposals
        ):
            require(
                observed["evidence"] == expected["evidence"]
                and observed["candidate"] == expected["candidate"]
                and type(observed["reused_exact_credit"]) is bool,
                "harness.receipt_event",
            )
            number(
                observed["score"],
                expected["score"]
                if observed["reused_exact_credit"]
                else proposal["score"],
                "harness.receipt_event_score",
            )
        # A later stage may add non-empirical candidates; it cannot reapply credit.
        require(
            current["components"] == components
            and {
                k: v for k, v in current["evidence"].items() if v["kind"] == "empirical"
            }
            == empirical,
            "harness.current_empirical_state",
        )
        require(
            all(current["evidence"].get(k) == v for k, v in after["evidence"].items())
            and current["stage_history"][: len(after["stage_history"])]
            == after["stage_history"],
            "harness.current_history",
        )
        for key in logs:
            number(
                current["candidates"][key]["log_priority"],
                logs[key],
                "harness.current_priority",
            )
        current_logs = {k: v["log_priority"] for k, v in current["candidates"].items()}
        for key, weight in normalized(current_logs).items():
            number(
                current["candidates"][key]["proposal_weight"],
                weight,
                "harness.current_weight",
            )
        for key in set(current["evidence"]) - set(after["evidence"]):
            require(
                current["evidence"][key]["kind"] != "empirical"
                and current["evidence"][key]["performance_credit"] is False,
                "harness.current_extra_stage",
            )
        self.report["harness"] = {
            "contexts": 17,
            "context_locked_components": 5290,
            "events": events,
            "before_sha256": self.sha(
                d / "harness_snapshots/C08_before_empirical.json"
            ),
            "after_sha256": self.sha(d / "harness_snapshots/C08_after_empirical.json"),
            "current_sha256": self.sha(d / "MATHHARNESS155.json"),
            "after_weights": {
                key: {"log_priority": logs[key], "proposal_weight": weights[key]}
                for key in logs
            },
            "current_equals_after_bytes": self.sha(d / "MATHHARNESS155.json")
            == self.sha(d / "harness_snapshots/C08_after_empirical.json"),
            "component_count_is_independent_sample_count": False,
        }
        print(
            "C09_PROGRESS all 17 empirical updates replayed",
            file=sys.stderr,
            flush=True,
        )

    def finish(self, checkpoint=None):
        self.phase = "checkpoint_and_quiescence"
        if checkpoint:
            manifest = self.read(checkpoint)
            require(manifest["stage"] == "C08", "checkpoint.stage")
            checked = 0
            for path, identity in list(self.files.items()):
                try:
                    relative = str(Path(path).relative_to(self.run))
                except ValueError:
                    continue
                require(
                    manifest["data"].get(relative) == identity["sha256"],
                    "checkpoint.raw_binding",
                    relative,
                )
                checked += 1
            require(
                manifest["mathharness_sha"]
                == self.sha(self.docs / "MATHHARNESS155.json"),
                "checkpoint.harness",
            )
            self.report["checkpoint"] = {
                "stage": manifest["stage"],
                "head": manifest["head"],
                "tree": manifest["tree"],
                "manifest_sha256": self.sha(checkpoint),
                "reviewed_RUN_files_bound": checked,
                "scope": "reviewed files matched checkpoint map; backup/CAS restoration not rerun",
            }
        else:
            self.report["checkpoint"] = {
                "status": "not_supplied",
                "scope": "no C08 checkpoint-map binding claimed",
            }
        for path, before in self.stats.items():
            require(
                self.stamp(Path(path)) == before, "input_changed_during_review", path
            )
        self.report["input_inventory"] = {
            "files_hashed": len(self.files),
            "bytes_hashed": sum(x["bytes"] for x in self.files.values()),
            "map_sha256": digest(canonical(self.files)),
            "artifact_identities": {
                str(Path(path).relative_to(self.docs)): value
                for path, value in self.files.items()
                if Path(path).is_relative_to(self.docs)
            },
        }
        self.report.update(
            status="verified",
            finished_utc=datetime.now(timezone.utc).isoformat(),
            conclusion="Independent raw receipt aggregates, alias/censor handling, 17 proposal routes, 5290 components and actual harness updates agree within stated arithmetic tolerance.",
        )
        return self.report


def self_test():
    rows = [
        {"lane": lane, "value": value}
        for lane in FAMILY
        for value in ((0.0, 2.0) if FAMILY[lane] == "chess" else (0.0, 0.0))
    ]
    result = equal_family(rows, "value")
    number(result["macro"], 1 / 6, "self.equal_family")
    require(not math.isclose(result["macro"], 2 / 23), "self.reject_lane_microaverage")
    bounds = completion([{"candidate_outcome": x} for x in (1, -1, None)])
    tree(bounds["completion_interval"], [-1 / 3, 1 / 3], "self.unknown_bound")
    require(
        completion([])["completion_interval"] == [-1.0, 1.0], "self.empty_convention"
    )
    logs = {"a": clip(clip(3.8 + 1, 4) - 1, 4), "b": 0.0}
    require(logs["a"] == 3.0 and logs["a"] != 3.8, "self.sequential_clipping")
    weights = normalized(logs)
    number(math.fsum(weights.values()), 1.0, "self.normalization")
    require(all(w >= 0.2 / 2 for w in weights.values()), "self.proposal_floor")
    return {
        "status": "passed",
        "cases": 4,
        "scope": "tiny equal-family, unknown/empty interval, sequential-clipping and proposal-floor arithmetic; no files read",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs")
    parser.add_argument("--run")
    parser.add_argument("--root")
    parser.add_argument("--checkpoint-manifest")
    parser.add_argument("--reviewer-sha")
    parser.add_argument("--expected-results-sha")
    parser.add_argument("--expected-credit-plan-sha")
    parser.add_argument("--expected-harness-sha")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), sort_keys=True))
        return 0
    require(
        args.docs and args.run and args.root,
        "arguments",
        "--docs, --run and --root are required",
    )
    review = Review(args.docs, args.run, args.root)
    started = time.perf_counter()
    try:
        anchors = {
            "RESULTS155.json": args.expected_results_sha,
            "CREDIT_PLAN155.json": args.expected_credit_plan_sha,
            "MATHHARNESS155.json": args.expected_harness_sha,
        }
        for name, wanted in anchors.items():
            if wanted:
                require(
                    review.sha(review.docs / name) == wanted,
                    "root_ready_anchor." + name,
                )
        review.report["root_ready_anchors"] = {
            name: value for name, value in anchors.items() if value
        }
        review.begin()
        review.costs()
        review.learning()
        review.games()
        review.harness()
        result = review.finish(args.checkpoint_manifest)
    except Exception as error:
        result = review.report | {
            "status": "failed",
            "failed_phase": review.phase,
            "failure_type": type(error).__name__,
            "failure": str(error),
        }
    here = Path(__file__)
    result["reviewer_source_sha256"] = (
        digest(here.read_bytes()) if here.is_file() else args.reviewer_sha
    )
    result["elapsed_seconds"] = time.perf_counter() - started
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0 if result["status"] == "verified" else 1


if __name__ == "__main__":
    raise SystemExit(main())
