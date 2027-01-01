"""Local restoration integration tests. No native or engine process is started."""

import copy
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
COMMON_DIR = next(p for p in (HERE, HERE.parent) if (p / "common155.py").is_file())
ADAPTER_DIR = (
    COMMON_DIR
    if (COMMON_DIR / "external155.py").is_file()
    else COMMON_DIR / "external_agent"
)
sys.path.insert(0, str(COMMON_DIR))
spec = importlib.util.spec_from_file_location(
    "restore155_under_test",
    Path(os.environ.get("RESTORE155_TEST_SOURCE", str(HERE / "restore155.py"))),
)
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)

DOCS = Path("docs/research/quartz_origin155_causal_memory_20261205")
RUN_NAME = "quartz_origin155_causal_memory_run_20261205"
P_MODEL = "learning155/models/tictactoe/1555101/P.bin"
GATES = ("gate155/GATE155.json", "gate155/BLIND155.json", "gate155/FIXTURE155.json")
PARENT_DOCS = Path("docs/research/quartz_origin154_cpu_memory_20261205")
HELPER = Path("docs/research/quartz_origin152_adaptive_memory_20261204/external152.py")
ROUTES = [
    ("Stockfish", "chess"),
    ("GNU Go", "go5_cn"),
    ("Rapfi", "gomoku9"),
    ("Pons", "gravity_connect4"),
    ("OpenSpiel", "tictactoe"),
    ("NN7_X1_policy", "gomoku7"),
    ("Rapfi_NNUE_policy", "rapfi15"),
    ("MoHex", "hex5"),
]


class RestoreIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="restore155-unit-")
        self.base = Path(self.temp.name)
        self.root = self.base / "repo"
        self.docs = self.root / DOCS
        self.docs.mkdir(parents=True)
        self.run = self.base / RUN_NAME
        self.run.mkdir()
        self.manifest = {"data": {}, "data_meta": {}}
        for name in ("external155.py", "asset_snapshot155.py", "common155.py"):
            (self.docs / name).write_text("# copied code: " + name + "\n")
        for rel in (PARENT_DOCS / "asset_snapshot154.py", HELPER):
            p = self.root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("# copied inherited helper\n")
        self.add_data("mcts_demo155", b"unit fixture; never executable code\n", 0o755)
        self.add_data(P_MODEL, b"QZ139MLP" + bytes(range(40)))
        for rel in GATES:
            self.add_data(rel, json.dumps({"fixture": rel}).encode())
        self.add_data("learning155/PANEL155.json", b'{"fixture": "fresh155"}\n')
        self.add_data(
            "external_assets/runtime/python/pyspiel.test.so",
            b"unit extension bytes\n",
            0o755,
        )
        runtime = {
            "pyspiel": {
                "relative_to_runtime": "python/pyspiel.test.so",
                "source_path": "/historical/pyspiel.so",
            }
        }
        p = self.run / "external_assets/runtime/python/pyspiel.test.so"
        assets = {
            "runtime": runtime,
            "source_to_snapshot": {
                "/historical/pyspiel.so": {
                    "sha256": r.sha(p),
                    "bytes": p.stat().st_size,
                    "source_mode": "0755",
                }
            },
        }
        self.add_data(
            "external_assets/ASSET_BACKUP154.json", json.dumps(assets).encode()
        )
        self.receipt = {
            "schema": "origin155_relocated_external_runtime_probe/v1",
            "status": "IMPLEMENTATION_VERIFIED",
            "restored_repo": str(self.root),
            "restored_run": str(self.run),
            "runtime_root": str(self.run / "external_assets/runtime"),
            "route_count": 8,
            "actual_engine_decision_attempts": 9,
            "answered_engine_decisions": 9,
            "new_games": 0,
            "new_native_searches": 0,
            "native_rule_binary_sha256": r.sha(self.run / "mcts_demo155"),
            "asset_manifest_sha256": r.sha(
                self.run / "external_assets/ASSET_BACKUP154.json"
            ),
            "code_sha256": r.sha(self.docs / "asset_snapshot155.py"),
            "helper_sha256": r.sha(self.root / HELPER),
            "inherited_asset_resolver_sha256": r.sha(
                self.root / PARENT_DOCS / "asset_snapshot154.py"
            ),
            "panel_sha256": r.sha(self.run / "learning155/PANEL155.json"),
            "pyspiel_path": str(p),
            "pyspiel_sha256": r.sha(p),
            "runtime_paths": {"pyspiel": str(p)},
            "rows": [],
        }
        for engine, lane in ROUTES:
            decisions = 2 if engine == "MoHex" else 1
            row = dict(
                engine=engine,
                lane=lane,
                status="IMPLEMENTATION_VERIFIED",
                engine_decision_attempts=decisions,
                answered_engine_decisions=decisions,
                new_games=0,
                new_native_searches=0,
            )
            if engine == "MoHex":
                row.update(exitcodes=[0, 0], ordinary_uct_completed=True)
            else:
                row["native_exitcode"] = 0
                if engine != "OpenSpiel":
                    row["external_exitcode"] = 0
            self.receipt["rows"].append(row)

    def tearDown(self):
        self.temp.cleanup()

    def add_data(self, rel, raw, mode=0o644):
        p = self.run / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(raw)
        p.chmod(mode)
        self.manifest["data"][rel] = r.sha(p)
        self.manifest["data_meta"][rel] = {"bytes": len(raw), "mode": mode}

    def test_actual_copied_module_layout_matches_restore_layout(self):
        # Import the actual adapter/common modules relocated under the canonical
        # docs tree. Their imports must not load the research driver or engines.
        for name in ("external155.py", "asset_snapshot155.py"):
            shutil.copyfile(ADAPTER_DIR / name, self.docs / name)
        shutil.copyfile(COMMON_DIR / "common155.py", self.docs / "common155.py")
        source = (
            "import sys;sys.path.insert(0,sys.argv[1]);"
            "import common155,asset_snapshot155,external155;"
            "assert common155.ROOT==asset_snapshot155.ROOT==external155.ROOT;"
            "assert common155.RUN==asset_snapshot155.RUN==external155.RUN;"
            'assert "research155" not in sys.modules;'
            'assert "pyspiel" not in sys.modules;'
            "print(str(common155.ROOT));print(str(common155.RUN))"
        )
        output = r.subprocess.check_output(
            [sys.executable, "-c", source, str(self.docs)],
            text=True,
            env=r.isolated_environment(),
        ).splitlines()
        self.assertEqual(output, [str(self.root), str(self.run)])
        self.assertEqual(self.root / r.DOCS_RELATIVE, self.docs)
        self.assertEqual(self.root.parent / r.RUN_BASENAME, self.run)

    def test_ambient_python_import_overrides_are_removed(self):
        with patch.dict(
            os.environ,
            {
                "PYTHONHOME": "/live/python",
                "PYTHONPATH": "/live/modules",
                "PYTHONNOUSERSITE": "0",
                "GIT_OBJECT_DIRECTORY": "/live/objects",
            },
            clear=True,
        ):
            result = r.isolated_environment()
        self.assertNotIn("PYTHONHOME", result)
        self.assertNotIn("PYTHONPATH", result)
        self.assertNotIn("GIT_OBJECT_DIRECTORY", result)
        self.assertEqual(result["PYTHONNOUSERSITE"], "1")

    def test_copied_inputs_are_sha_bound_and_use_P155(self):
        result = r.restore_probe_inputs(self.root, self.run, self.manifest)
        self.assertIn(P_MODEL, result["run_files"])
        self.assertEqual(result["run_files"][P_MODEL], self.manifest["data"][P_MODEL])
        self.assertTrue(set(GATES) <= set(result["run_files"]))
        self.assertIn(str(PARENT_DOCS / "asset_snapshot154.py"), result["code_files"])

    def test_missing_P_model_does_not_fall_back_to_old_F(self):
        (self.run / P_MODEL).unlink()
        self.add_data("frozen_models/tictactoe.bin", b"old F is not the P probe")
        with self.assertRaises((AssertionError, FileNotFoundError)):
            r.restore_probe_inputs(self.root, self.run, self.manifest)

    def test_wrong_gate_bytes_and_live_symlink_are_rejected(self):
        gate = self.run / GATES[0]
        original = gate.read_bytes()
        gate.write_bytes(original + b" ")
        with self.assertRaises(AssertionError):
            r.restore_probe_inputs(self.root, self.run, self.manifest)
        outside = self.base / "live_gate.json"
        outside.write_bytes(original)
        gate.unlink()
        gate.symlink_to(outside)
        with self.assertRaises(AssertionError):
            r.restore_probe_inputs(self.root, self.run, self.manifest)

    def test_required_runtime_modes_are_not_relaxed(self):
        (self.run / "mcts_demo155").chmod(0o777)
        with self.assertRaises(AssertionError):
            r.restore_probe_inputs(self.root, self.run, self.manifest)

    def test_native_probe_rejects_wrong_gate_before_starting_process(self):
        expected = {
            "G": self.manifest["data"][GATES[0]],
            "C": self.manifest["data"][GATES[1]],
            "zero_fixture": self.manifest["data"][GATES[2]],
        }
        (self.run / GATES[0]).write_bytes(b"changed gate")
        with patch.object(r.subprocess, "Popen") as spawn:
            with self.assertRaises(AssertionError):
                r.native_restore_probe(
                    self.run / "mcts_demo155",
                    self.root,
                    self.run,
                    self.manifest["data"]["mcts_demo155"],
                    self.manifest["data"][P_MODEL],
                    expected,
                )
            spawn.assert_not_called()

    def test_native_probe_rejects_wrong_P_before_starting_process(self):
        (self.run / P_MODEL).write_bytes(b"changed student")
        with patch.object(r.subprocess, "Popen") as spawn:
            with self.assertRaises(AssertionError):
                r.native_restore_probe(
                    self.run / "mcts_demo155",
                    self.root,
                    self.run,
                    self.manifest["data"]["mcts_demo155"],
                    self.manifest["data"][P_MODEL],
                    {},
                )
            spawn.assert_not_called()

    def test_stale_run_layout_is_rejected(self):
        wrong = self.run.with_name("quartz_origin155_cpu_memory_run_20261205")
        self.run.rename(wrong)
        with self.assertRaises(AssertionError):
            r.restore_probe_inputs(self.root, wrong, self.manifest)

    def test_valid_external_receipt_has_exact_routes_and_counts(self):
        r.validate_external_receipt(self.receipt, self.root, self.run)

    def test_external_receipt_wrong_root_or_identity_is_rejected(self):
        changes = {
            "restored_repo": "/live/repo",
            "restored_run": "/live/run",
            "runtime_root": "/live/runtime",
            "panel_sha256": "0" * 64,
            "helper_sha256": "0" * 64,
            "inherited_asset_resolver_sha256": "0" * 64,
            "native_rule_binary_sha256": "0" * 64,
            "code_sha256": "0" * 64,
            "asset_manifest_sha256": "0" * 64,
            "pyspiel_sha256": "0" * 64,
            "pyspiel_path": "/live/pyspiel.so",
        }
        for key, bad in changes.items():
            with self.subTest(key=key):
                receipt = copy.deepcopy(self.receipt)
                receipt[key] = bad
                with self.assertRaises((AssertionError, FileNotFoundError)):
                    r.validate_external_receipt(receipt, self.root, self.run)

    def test_external_receipt_live_or_incomplete_runtime_map_is_rejected(self):
        for mapping in (
            {"pyspiel": "/live/pyspiel.so"},
            {},
            {**self.receipt["runtime_paths"], "extra": "/live/extra"},
        ):
            with self.subTest(mapping=mapping):
                receipt = copy.deepcopy(self.receipt)
                receipt["runtime_paths"] = mapping
                with self.assertRaises(AssertionError):
                    r.validate_external_receipt(receipt, self.root, self.run)

    def test_external_counts_are_recomputed_from_rows(self):
        for change in (
            "duplicate_route",
            "missing_route",
            "search",
            "game",
            "failed",
            "missing_answer",
            "bad_native_exit",
            "bad_engine_exit",
            "mohex_exit",
        ):
            with self.subTest(change=change):
                receipt = copy.deepcopy(self.receipt)
                rows = receipt["rows"]
                if change == "duplicate_route":
                    rows[-1] = copy.deepcopy(rows[0])
                elif change == "missing_route":
                    rows.pop()
                elif change == "search":
                    rows[0]["new_native_searches"] = 1
                elif change == "game":
                    rows[0]["new_games"] = 1
                elif change == "failed":
                    rows[0]["status"] = "FAILED"
                elif change == "missing_answer":
                    rows[0]["answered_engine_decisions"] = 0
                elif change == "bad_native_exit":
                    rows[0]["native_exitcode"] = 1
                elif change == "bad_engine_exit":
                    rows[0]["external_exitcode"] = 1
                elif change == "mohex_exit":
                    rows[-1]["exitcodes"] = [0, 1]
                with self.assertRaises(AssertionError):
                    r.validate_external_receipt(receipt, self.root, self.run)

    def test_external_top_level_count_claims_are_checked(self):
        for key in (
            "route_count",
            "actual_engine_decision_attempts",
            "answered_engine_decisions",
            "new_games",
            "new_native_searches",
        ):
            with self.subTest(key=key):
                receipt = copy.deepcopy(self.receipt)
                receipt[key] += 1
                with self.assertRaises(AssertionError):
                    r.validate_external_receipt(receipt, self.root, self.run)


if __name__ == "__main__":
    unittest.main(verbosity=2)
