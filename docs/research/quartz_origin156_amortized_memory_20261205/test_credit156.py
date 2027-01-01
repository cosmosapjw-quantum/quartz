"""Synthetic-only credit boundary checks; imports no live research driver.

All files and harness writes are inside a TemporaryDirectory. Models/archives
are deliberately synthetic identity fixtures, never training evidence.
"""

from pathlib import Path
import contextlib
import copy
import hashlib
import importlib.util
import json
import math
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

BUILD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BUILD / "analysis_agent"))
import analyze156 as A
from test_analysis156 import fake_cost


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")


class Fixture:
    def __init__(self, directory, rule_id):
        self.root = Path(directory) / "repo"
        self.d = self.root / "docs"
        self.run = Path(directory) / "run"
        self.out = self.run / "learning156"
        self.d.mkdir(parents=True)
        self.out.mkdir(parents=True)
        self.lanes = ["tictactoe"] + ["chess"] + [f"chess_{i}" for i in range(1, 7)]
        self.lanes += [f"go{s}_{r}" for s in (9, 13, 19) for r in ("cn", "jp")]
        self.lanes += [f"gomoku{i}" for i in (5, 7, 9, 11, 13, 15)] + [
            "rapfi15",
            "gravity_connect4",
            "hex5",
        ]
        assert len(self.lanes) == 23
        self.seeds = (1565101, 1565103)
        self.labels = tuple("FMGTBDPQ")
        self.rule = next(
            r
            for r in read(BUILD / "HARNESS_RULES156.json")["events"]
            if r["id"] == rule_id
        )
        self.rules = read(BUILD / "HARNESS_RULES156.json")
        self.rules["events"] = [self.rule]
        write(self.d / "HARNESS_RULES156.json", self.rules)
        for name in ("research156.py", "fit156.py", "learning152.py"):
            (self.d / name).write_text("# synthetic identity only\n" + name)
        self.plan = {
            "binary_sha256": "1" * 64,
            "panel_sha256": "2" * 64,
            "scoring_sha256": "3" * 64,
            "contract_sha256": "4" * 64,
            "allocation_rules_sha256": sha(self.d / "HARNESS_RULES156.json"),
            "allocation_driver_sha256": sha(BUILD / "harness156.py"),
            "driver_sha256": sha(self.d / "research156.py"),
            "fit_driver_sha256": sha(self.d / "fit156.py"),
            "helper_sha256": sha(self.d / "learning152.py"),
            "gate_sha256": "5" * 64,
            "trace_gate_sha256": "6" * 64,
            "blind_gate_sha256": "7" * 64,
            "frozen_models": {
                lane: {"F": "8" * 64, "epoch_D": "9" * 64} for lane in self.lanes
            },
        }
        write(self.d / "PLAN156.json", self.plan)
        self.results = {
            "schema": "origin156_reconciled_results/v1",
            "status": "reconciled_descriptive_pilot",
            "campaign_coverage_complete": True,
            "windows": 2,
            "cost_cells": 4232,
            "training": {"fits": 368, "original_gradient_verification": {"checks": []}},
            "native_game_total": 736,
            "raw_cost": {},
            "raw_games": {},
            "native_games": {},
            "analyzer_sha256": sha(Path(A.__file__)),
            "reconciler_sha256": sha(Path(A.RF.__file__)),
            **{
                k: self.plan[k]
                for k in (
                    "binary_sha256",
                    "panel_sha256",
                    "scoring_sha256",
                    "contract_sha256",
                    "allocation_rules_sha256",
                    "allocation_driver_sha256",
                )
            },
            "plan_sha256": sha(self.d / "PLAN156.json"),
        }
        self.cost_specs = {0: [], 1: []}
        self.game_specs = []
        self.fit_records = {}
        self.fit_ids = {}
        self.pairs = []
        self.learning = []
        if rule_id in ("Q_fit_cost", "Q_heldout", "trace_heldout"):
            self.make_fits()
        if rule_id in ("binding_cost", "trace_cost"):
            self.make_costs()
        if self.rule["namespace"] == "strength":
            self.make_games()
        self.save_inputs()
        self.r = types.ModuleType("research156")
        self.r.__file__ = str(self.d / "research156.py")
        self.r.L = types.SimpleNamespace(__file__=str(self.d / "learning152.py"))
        self.r.D, self.r.ROOT, self.r.RUN, self.r.OUT = (
            self.d,
            self.root,
            self.run,
            self.out,
        )
        self.r.PLAN = self.d / "PLAN156.json"
        self.r.SEEDS = self.seeds
        self.r.LABELS = self.labels
        self.r.ARMS = {
            "F": "cpu_fresh156",
            "M": "cpu_memory156",
            "G": "cpu_gate156",
            "T": "cpu_trace156",
            "B": "cpu_trace_blind156",
        }
        self.r.lanes = lambda: list(self.lanes)
        self.r.guard = lambda: self.plan
        self.r.model = self.model
        self.r.cost_specs = lambda window: []
        self.r.binding_specs = lambda window: self.cost_specs[window]
        self.r.game_specs = lambda: self.game_specs
        self.common = types.ModuleType("common156")
        for key, value in {
            "D": self.d,
            "ROOT": self.root,
            "RUN": self.run,
            "read": read,
            "write": write,
            "sha": sha,
        }.items():
            setattr(self.common, key, value)
        candidate = self.rule["candidate"]
        write(
            self.d / "MATHHARNESS156.json",
            {
                "parent": {"head": self.rules["parent_head"]},
                "evidence": {},
                "components": {},
                "candidates": {
                    candidate: {"log_priority": 0.0, "proposal_weight": 0.5},
                    "control": {"log_priority": 0.0, "proposal_weight": 0.5},
                },
            },
        )

    def model(self, lane, seed, label):
        return self.out / "models" / lane / str(seed) / (label + ".bin")

    def make_fits(self):
        sources = {
            key: {"path": str(self.d / name), "sha256": sha(self.d / name)}
            for key, name in [
                ("fit_module", "fit156.py"),
                ("research_api", "research156.py"),
                ("model_helper", "learning152.py"),
            ]
        }
        for lane in self.lanes:
            tp = self.out / "teachers" / (lane + ".json")
            write(tp, {"synthetic": True, "lane": lane})
            for seed in self.seeds:
                ip = self.model(lane, seed, "init")
                ip.parent.mkdir(parents=True, exist_ok=True)
                ip.write_bytes(b"synthetic init")
                for label in self.labels:
                    mp = self.model(lane, seed, label)
                    mp.write_bytes(("synthetic model " + label).encode())
                    gp = (
                        self.out
                        / "gradients"
                        / lane
                        / str(seed)
                        / label
                        / "gradients.npz"
                    )
                    gp.parent.mkdir(parents=True)
                    gp.write_bytes(("synthetic archive " + label).encode())
                    ap = gp.parent / "acceptance.json"
                    write(ap, {"synthetic": True})
                    x = {
                        "schema": "origin156_fit/v1",
                        "status": "completed",
                        "lane": lane,
                        "seed": seed,
                        "arm": label,
                        "updates": 48,
                        "selection": "fixed_final_update",
                        "plan_sha256": self.results["plan_sha256"],
                        "teacher_sha256": sha(tp),
                        "initial_sha256": sha(ip),
                        "final_sha256": sha(mp),
                        "model_path": str(mp),
                        "initial_model_sha256": sha(ip),
                        "final_model_sha256": sha(mp),
                        "source_identities": sources,
                        "changed_parameters": 1,
                        "train_cpu_ns": 200 if label == "Q" else 100,
                        "gradient_archive": {"path": str(gp), "sha256": sha(gp)},
                        "acceptance_ledger": {"path": str(ap), "sha256": sha(ap)},
                        "heldout_reference": {
                            "test": {
                                "loss": 0.8 if label == "Q" else 1.0,
                                "hinge_excess": 0.2,
                                "raw_class_worst_member_proxy_regret": 0.4
                                if label == "Q"
                                else 0.5,
                                "reference_visited_fraction": 0.5,
                                "alias_floor": 0.1,
                            }
                        },
                    }
                    fp = mp.with_suffix(".fit.json")
                    write(fp, x)
                    ids = {
                        k: A.identity(p)
                        for k, p in {
                            "fit": fp,
                            "model": mp,
                            "teacher": tp,
                            "initial": ip,
                            "gradient_archive": gp,
                            "acceptance": ap,
                        }.items()
                    }
                    self.fit_records[lane, seed, label] = x
                    self.fit_ids[lane, seed, label] = ids
                    self.results["training"]["original_gradient_verification"][
                        "checks"
                    ].append(
                        {
                            "lane": lane,
                            "seed": seed,
                            "arm": label,
                            "raw": ids,
                            "context_reconciliation": {
                                "status": "reconciled",
                                "mode": label,
                                "archive_sha256": sha(gp),
                                "inputs_bound": True,
                                "final_model_bound": True,
                            },
                            "raw_array_reconciliation": {
                                "status": "raw_arrays_reconciled",
                                "archive_sha256": sha(gp),
                                "primary_steps_checked": 48,
                            },
                        }
                    )
        a, b = self.rule["contrast"].split("/")
        self.learning = [
            A.learning_pair(
                self.fit_records[l, s, a],
                self.fit_records[l, s, b],
                self.fit_ids[l, s, a],
                self.fit_ids[l, s, b],
                self.rule["contrast"],
                l,
                s,
            )
            for l in self.lanes
            for s in self.seeds
        ]

    def make_costs(self):
        assert self.rule["id"] == "binding_cost"
        for window in (0, 1):
            for lane in self.lanes:
                for n in (1, 2, 8, 32):
                    bank = {}
                    for scope in ("model_gate", "legacy155"):
                        x = fake_cost("G", window, n, "binding", scope)
                        spec = x["cell"]
                        spec.update(
                            lane=lane, id=f"b{window}-{lane}-n{n}-fixed_logical-{scope}"
                        )
                        for q in x["queries"]:
                            q["client_model_identity"] = {
                                "sha256": self.plan["frozen_models"][lane]["F"]
                            }
                            q["controller156"]["gate_sha256"] = self.plan["gate_sha256"]
                        if scope == "legacy155":
                            x["binding_events"] = []
                        x["plan_sha256"] = self.results["plan_sha256"]
                        x["binary_sha256"] = self.plan["binary_sha256"]
                        x["native_process"]["cpu_ns"] = (
                            180 if scope == "model_gate" else 80
                        )
                        x["allin_cpu_ns"] = (
                            x["native_process"]["cpu_ns"] + x["client_cpu_ns"]
                        )
                        path = self.run / "binding_cost156" / (spec["id"] + ".json")
                        write(path, x)
                        self.results["raw_cost"][spec["id"]] = A.identity(path)
                        self.cost_specs[window].append(copy.deepcopy(spec))
                        bank[scope] = x
                    a, b = bank["model_gate"], bank["legacy155"]
                    self.pairs.append(
                        A.cost_pair(
                            a,
                            b,
                            self.results["raw_cost"][a["cell"]["id"]],
                            self.results["raw_cost"][b["cell"]["id"]],
                            "model_gate/legacy155",
                        )
                    )

    def make_games(self):
        groups = {"T/G": [], "G/F": []}
        for lane in self.lanes:
            for j in range(32):
                comparison = "T/G" if j < 2 else "G/F"
                a, b = comparison.split("/")
                side = 1 if j % 2 == 0 else -1
                spec = {
                    "id": f"{lane}-{j}",
                    "lane": lane,
                    "kind": "search",
                    "comparison": comparison,
                    "candidate": a,
                    "baseline": b,
                    "seed": 0,
                    "candidate_player": side,
                    "opening_index": 0,
                }
                x = {
                    "schema": "origin156_game/v1",
                    "id": spec["id"],
                    "spec": spec,
                    "plan_sha256": self.results["plan_sha256"],
                    "model_identities": {
                        str(p): {"sha256": self.plan["frozen_models"][lane]["F"]}
                        for p in (1, -1)
                    },
                    "alias_null_control": False,
                    "strength_credit_eligible": True,
                    "moves": [],
                    "overlap_encounters": [],
                    "status": "completed",
                    "candidate_outcome": -1,
                    "last_state": {"terminal": True, "outcome_first": -side},
                    "native_process": {
                        "exit_code": 0,
                        "processes": {"1": {"exit_code": 0}, "-1": {"exit_code": 0}},
                    },
                }
                p = self.out / "games" / (spec["id"] + ".json")
                write(p, x)
                self.results["raw_games"][spec["id"]] = A.identity(p)
                self.game_specs.append(spec)
                groups[comparison].append(x)
        self.results["native_games"] = {
            "search": {k: A.game_summary(v, self.lanes) for k, v in groups.items()},
            "weight": {},
        }

    def save_inputs(self):
        write(self.d / "RESULTS156.json", self.results)
        write(self.d / "COST_PAIRS156_ALL.json", [])
        write(self.d / "BINDING_PAIRS156_ALL.json", self.pairs)
        write(self.d / "LEARNING_PAIRS156_ALL.json", self.learning)

    @contextlib.contextmanager
    def updater(self):
        with patch.dict(sys.modules, {"common156": self.common, "research156": self.r}):
            spec = importlib.util.spec_from_file_location(
                "harness156", BUILD / "harness156.py"
            )
            h = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(h)
            with patch.dict(sys.modules, {"harness156": h}):
                spec = importlib.util.spec_from_file_location(
                    "credit156_under_test", BUILD / "credit_results156.py"
                )
                c = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(c)
                yield c


class CreditTests(unittest.TestCase):
    def test_derived_fit_cost_flip_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="credit156_synthetic_") as path:
            f = Fixture(path, "Q_fit_cost")
            for row in f.learning:
                row["log2_train_cpu_ratio"] = -row["log2_train_cpu_ratio"]
            f.save_inputs()
            with f.updater() as c, self.assertRaises((AssertionError, ValueError)):
                c.main()
            self.assertEqual(read(f.d / "MATHHARNESS156.json")["evidence"], {})
            self.assertFalse((f.d / "HARNESS_PREEMPIRICAL156.json").exists())

    def test_duplicate_seed_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="credit156_synthetic_") as path:
            f = Fixture(path, "Q_heldout")
            f.learning[1] = copy.deepcopy(f.learning[0])
            f.save_inputs()
            with f.updater() as c, self.assertRaises((AssertionError, ValueError)):
                c.main()
            self.assertEqual(read(f.d / "MATHHARNESS156.json")["evidence"], {})
            self.assertFalse((f.d / "HARNESS_PREEMPIRICAL156.json").exists())

    def test_derived_complete_cpu_flip_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="credit156_synthetic_") as path:
            f = Fixture(path, "binding_cost")
            for row in f.pairs:
                row["log2_cpu_ratio"] = -row["log2_cpu_ratio"]
            f.save_inputs()
            with f.updater() as c, self.assertRaises((AssertionError, ValueError)):
                c.main()
            self.assertEqual(read(f.d / "MATHHARNESS156.json")["evidence"], {})
            self.assertFalse((f.d / "HARNESS_PREEMPIRICAL156.json").exists())

    def test_strength_interval_flip_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="credit156_synthetic_") as path:
            f = Fixture(path, "trace_search")
            f.results["native_games"]["search"]["T/G"]["macro_completion_interval"] = [
                1.0,
                1.0,
            ]
            f.save_inputs()
            with f.updater() as c, self.assertRaises((AssertionError, ValueError)):
                c.main()
            self.assertEqual(read(f.d / "MATHHARNESS156.json")["evidence"], {})
            self.assertFalse((f.d / "HARNESS_PREEMPIRICAL156.json").exists())

    def test_valid_fit_credit_is_idempotent(self):
        with tempfile.TemporaryDirectory(prefix="credit156_synthetic_") as path:
            f = Fixture(path, "Q_fit_cost")
            with f.updater() as c:
                c.main()
                first = read(f.d / "MATHHARNESS156.json")
                c.main()
                second = read(f.d / "MATHHARNESS156.json")
            self.assertEqual(first, second)
            self.assertEqual(len(second["evidence"]), 1)
            self.assertEqual(
                second["candidates"][f.rule["candidate"]]["log_priority"], -1.0
            )

    def test_valid_complete_cpu_credit_uses_both_windows_once(self):
        with tempfile.TemporaryDirectory(prefix="credit156_synthetic_") as path:
            f = Fixture(path, "binding_cost")
            with f.updater() as c:
                c.main()
            event = next(iter(read(f.d / "MATHHARNESS156.json")["evidence"].values()))
            self.assertEqual(event["score"], -1.0)
            self.assertEqual(event["metrics"]["paired_contexts"], 92)
            self.assertEqual(len(event["raw_id_sha_map"]), 368)

    def test_valid_strength_uses_raw_losses(self):
        with tempfile.TemporaryDirectory(prefix="credit156_synthetic_") as path:
            f = Fixture(path, "trace_search")
            with f.updater() as c:
                c.main()
            event = next(iter(read(f.d / "MATHHARNESS156.json")["evidence"].values()))
            self.assertEqual(event["score"], -1.0)
            self.assertEqual(len(event["raw_id_sha_map"]), 46)


if __name__ == "__main__":
    unittest.main()
