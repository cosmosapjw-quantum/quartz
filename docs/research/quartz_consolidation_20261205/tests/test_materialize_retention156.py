"""Focused local selection/copy/byte-projection fixtures; no science execution."""

from pathlib import Path
import base64
import hashlib
import importlib.util
import json
import os
import stat
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "retention_materializer", HERE.parent / "materialize_retention156.py"
)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
RT = M.runtime_helper()


class MaterializerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.repo, self.data = self.root / "repo", self.root / "source"
        self.repo.mkdir()
        self.data.mkdir()
        self.manifest = {
            "stage": "C10",
            "data_meta_schema": "origin156_run_file_metadata/v1",
            "data": {},
            "data_meta": {},
        }
        self.c = RT.Closure(self.repo, self.data)
        self.S = M.Selection(RT, self.c, self.manifest)

    def tearDown(self):
        self.temp.cleanup()

    def put(self, scope, name, value, mode=0o644):
        raw = value if isinstance(value, bytes) else M.canonical(value)
        path = {"repo": self.repo, "data": self.data}[scope] / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        path.chmod(mode)
        identity = {
            "path": "/original/" + name,
            "sha256": M.sha(raw),
            "bytes": len(raw),
        }
        if scope == "data":
            self.manifest["data"][name] = identity["sha256"]
            self.manifest["data_meta"][name] = {
                "bytes": len(raw),
                "mode": mode,
                "restore_type": "regular_file_from_verified_bytes",
            }
        return identity

    def test_independent_copy_full_readback_and_mode(self):
        self.put("data", "nested/input.bin", b"original bytes", 0o444)
        row = self.S.add("nested/input.bin", "fixture")
        dest = self.root / "new/nested/input.bin"
        after = M.copy_active(
            RT, self.data / row["path"], dest, row, self.S.observed[row["path"]]
        )
        self.assertEqual(dest.read_bytes(), b"original bytes")
        self.assertEqual(stat.S_IMODE(dest.stat().st_mode), 0o444)
        self.assertNotEqual(
            (after["dev"], after["ino"]),
            (
                self.data.joinpath(row["path"]).stat().st_dev,
                self.data.joinpath(row["path"]).stat().st_ino,
            ),
        )

    def test_copy_conflict_no_overwrite(self):
        self.put("data", "input", b"original")
        row = self.S.add("input", "fixture")
        dest = self.root / "existing"
        dest.write_bytes(b"keep existing")
        with self.assertRaises(FileExistsError):
            M.copy_active(RT, self.data / "input", dest, row, self.S.observed["input"])
        self.assertEqual(dest.read_bytes(), b"keep existing")
        self.assertEqual((self.data / "input").read_bytes(), b"original")

    def test_wrong_source_sha_preserves_failed_destination(self):
        self.put("data", "input", b"original")
        row = dict(self.S.add("input", "fixture"), sha256="0" * 64)
        dest = self.root / "failed-copy"
        with self.assertRaisesRegex(RuntimeError, "source full SHA mismatch"):
            M.copy_active(RT, self.data / "input", dest, row, self.S.observed["input"])
        self.assertTrue(dest.exists())
        self.assertEqual((self.data / "input").read_bytes(), b"original")

    def test_stale_source_refused_before_copy(self):
        self.put("data", "input", b"1234")
        row = self.S.add("input", "fixture")
        (self.data / "input").write_bytes(b"5678")
        dest = self.root / "not-created"
        with self.assertRaisesRegex(RuntimeError, "source changed before copy"):
            M.copy_active(RT, self.data / "input", dest, row, self.S.observed["input"])
        self.assertFalse(dest.exists())

    def test_archive_only_exact_json_not_redundant_logs_or360_arrays(self):
        for name in (
            "cost156/cells/a.json",
            "binding_cost156/cells/b.json",
            "learning156/games/a.json",
            "learning156/teachers/a.json",
            "learning156/models/lane/seed/F.fit.json",
            "learning156/gradients/lane/seed/F/acceptance.json",
            "parent_panels/PANEL152.json",
            "cost156/logs/a.json",
            "external156/game.native.jsonl",
            "learning156/gradients/lane/seed/F/gradients.npz",
        ):
            self.put("data", name, b"bytes")
        archive = M.archive_only_rows(self.S)
        paths = {r["path"] for r in archive}
        self.assertEqual(len(paths), 7)
        self.assertFalse(
            any("logs/" in p or p.endswith((".jsonl", ".npz")) for p in paths)
        )
        self.assertTrue(all(not r["materialized_in_active_data"] for r in archive))

    def test_exact_key_projection_preserves_minus_zero_and_none(self):
        source = HERE / "fixtures/learning152.py"
        self.put("repo", RT.HELPER, source.read_bytes())
        self.c.add("repo", RT.HELPER)
        L = M.load_module(self.repo / RT.HELPER, "_fixture_key_helper")
        state = {
            "lane": "tictactoe",
            "config": {"rule": "fixture"},
            "history": [0],
            "current_player": -1,
            "x256": [-0.0] + [0.0] * 255,
        }
        root = {"id": "root", "state": state, "keys": L.root_keys(state)}
        go = dict(state, lane="go9_cn", config={"rule": "go-fixture"})
        go_root = {"id": "go-root", "state": go, "keys": L.root_keys(go)}
        for n in (152, 153, 154, 155, 156):
            name = (
                f"parent_panels/PANEL{n}.json"
                if n < 156
                else "learning156/PANEL156.json"
            )
            self.put(
                "data",
                name,
                {
                    "lanes": {
                        "tictactoe": {"splits": {"train": [root]}},
                        "go9_cn": {"splits": {"train": [go_root]}},
                    }
                },
            )
        p = M.exclusion_projection(self.S, L)
        self.assertEqual(p["root_records"], 10)
        self.assertEqual(p["unique_keysets"], 2)
        encoded = p["keysets"][
            next(r["keyset"] for r in p["references"] if r["lane"] == "tictactoe")
        ]
        self.assertEqual(base64.b64decode(encoded["feature"])[:4], b"\x00\x00\x00\x80")
        self.assertEqual(base64.b64decode(encoded["full"]), L.key_bytes(state)["full"])
        self.assertIsNone(
            p["keysets"][
                next(r["keyset"] for r in p["references"] if r["lane"] == "go9_cn")
            ]["semantic"]
        )
        self.assertFalse(any(key[0] == "data" for key in self.c.jsons))
        self.assertFalse(p["hash_only_exclusion"])

    def test_panel_wrong_stored_key_refused(self):
        source = HERE / "fixtures/learning152.py"
        self.put("repo", RT.HELPER, source.read_bytes())
        self.c.add("repo", RT.HELPER)
        L = M.load_module(self.repo / RT.HELPER, "_fixture_bad_key_helper")
        state = {
            "lane": "tictactoe",
            "config": {},
            "history": [],
            "current_player": 1,
            "x256": [0.0] * 256,
        }
        self.put(
            "data",
            "parent_panels/PANEL152.json",
            {
                "lanes": {
                    "tictactoe": {
                        "splits": {
                            "train": [
                                {"id": "bad", "state": state, "keys": {"full": "bad"}}
                            ]
                        }
                    }
                }
            },
        )
        with self.assertRaisesRegex(RuntimeError, "panel key/state mismatch"):
            M.exclusion_projection(self.S, L)

    def test_c10_ancestor_allows_maintenance_descendant(self):
        def git(*args):
            return subprocess.check_output(
                ["git", *args], cwd=self.repo, text=True
            ).strip()

        git("init", "-q")
        self.put("repo", "original", b"frozen")
        git("add", ".")
        git(
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "-qm",
            "C10 fixture",
        )
        self.manifest.update(
            head=git("rev-parse", "HEAD"), tree=git("rev-parse", "HEAD^{tree}")
        )
        self.put("repo", "new-maintenance-helper", b"new source")
        git("add", ".")
        git(
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "-qm",
            "maintenance fixture",
        )
        head, tree = git("rev-parse", "HEAD"), git("rev-parse", "HEAD^{tree}")
        M.validate_c10(RT, self.manifest, self.repo, head, tree)
        self.manifest["stage"] = "C06"
        with self.assertRaisesRegex(RuntimeError, "final C10"):
            M.validate_c10(RT, self.manifest, self.repo, head, tree)

    def test_reference_maps_only_git_docs_and_never_original_path(self):
        identity = self.put("repo", M.DOCS + "/payload.json", {"payload": 1})
        value, mapped = M.resolve_repo_reference(self.S, identity, "library")
        self.assertEqual(value, {"payload": 1})
        self.assertEqual(mapped["path"], M.DOCS + "/payload.json")
        identity["path"] = "/unknown-unbacked-run/payload.json"
        with self.assertRaisesRegex(RuntimeError, "additional source mapping required"):
            M.resolve_repo_reference(self.S, identity, "library")

    def test_finalizer_current_harness_data_reference_exact_allowlist(self):
        rel = "verification156/mutation/MATHHARNESS_FINAL_INPUT156.json"
        identity = self.put("data", rel, {"candidates": {"final-input": True}})
        identity["path"] = (
            "/old-root/quartz_origin156_amortized_memory_run_20261205/" + rel
        )
        value, mapped = M.resolve_repo_reference(
            self.S, identity, "candidate_catalog_current_harness_snapshot"
        )
        self.assertEqual(value["candidates"], {"final-input": True})
        self.assertEqual((mapped["scope"], mapped["path"]), ("data", rel))
        self.assertIn(rel, self.S.active)
        with self.assertRaisesRegex(RuntimeError, "additional source mapping required"):
            M.resolve_repo_reference(
                self.S, identity, "candidate_catalog_payload_library"
            )

    def test_catalog_all_payload_bytes_and_canonical_identity(self):
        values = [
            123,
            {"source_segment": "def f():\n return 1"},
            {"recipe": "retained failure"},
        ]
        payloads = {
            M.sha(
                M.canonical(
                    v["source_segment"]
                    if isinstance(v, dict) and "source_segment" in v
                    else v
                )
            ): v
            for v in values
        }
        sources = {}
        data = {
            "recovery": {},
            "parent_mutation": {},
            "parent_harness": {"candidates": {str(i): {} for i in range(20)}},
            "current_harness_snapshot": {"candidates": {str(i): {} for i in range(20)}},
            "registry": {"record_count": 1051, "records": [{} for _ in range(1051)]},
            "payload_library": {"source_payloads": payloads},
        }
        for key, value in data.items():
            sources[key] = self.put("repo", M.DOCS + "/" + key + ".json", value)
        catalog = {
            "final_context_coverage_complete": True,
            "missing_current_candidates": [],
            "historical_contexts": 1051,
            "final155_contexts": 20,
            "current_stage_candidates": 20,
            "total_available_contexts": 1091,
            "all_whole_candidates_rerun": False,
            "retained_payload_objects": 3,
            "sources": sources,
        }
        self.put("repo", M.DOCS + "/MUTATION_CLOSE156.json", {"catalog": catalog})
        for name in (
            "FINAL_RESEARCH156.json",
            "NEXT157_SPEC.md",
            "REPORT156.md",
            "mutation156.py",
            "FUTURE_PARAMETER_PROPOSALS156.json",
            "FUTURE_PROBE_ARGUMENTS156.json",
        ):
            self.put("repo", M.DOCS + "/" + name, b"fixture document/source")
        result = M.catalog_closure(self.S)
        self.assertEqual(result["payload_objects"], 3)
        self.assertFalse(result["whole_historical_replay_claimed"])
        self.assertEqual(
            result["sources"]["payload_library"]["sha256"],
            sources["payload_library"]["sha256"],
        )

    def test_external35_only_runtime_without_full_asset_cas(self):
        manifest = {"runtime": {}, "source_to_snapshot": {}}
        for i in range(35):
            path = f"external_assets/runtime/engine{i}/asset"
            identity = self.put("data", path, f"asset{i}".encode(), 0o755)
            key = f"engine{i}"
            original = f"/never-open-original/{key}"
            manifest["runtime"][key] = {
                "source_path": original,
                "relative_to_runtime": f"engine{i}/asset",
            }
            manifest["source_to_snapshot"][original] = {
                **identity,
                "source_mode": "0o755",
            }
        self.put("data", "external_assets/ASSET_BACKUP154.json", manifest)
        for path in (
            M.DOCS + "/asset_snapshot156.py",
            M.DOCS + "/external156.py",
            M.OLD154 + "/asset_snapshot154.py",
            M.OLD152 + "/external152.py",
            M.OLD152 + "/INVENTORY152.json",
        ):
            self.put("repo", path, b"fixture source")
        result = M.external_closure(self.S)
        self.assertEqual(result["runtime_file_count"], 35)
        self.assertFalse(any("/sha256/" in path for path in self.S.active))
        self.assertFalse(result["full_asset_CAS_required_for_configured_runtime"])

    def test_eight_diagnostics_exact_links_and_ephemeral_candidates(self):
        producer = {}
        for key, path in (
            ("fit_module", M.DOCS + "/fit156.py"),
            ("research_api", M.DOCS + "/research156.py"),
            ("model_helper", RT.HELPER),
        ):
            producer[key] = self.put("repo", path, key.encode())
            self.c.add("repo", path)
        results = {
            "plan_sha256": "a" * 64,
            "training": {"original_gradient_verification": {"checks": []}},
        }
        for lane in M.DIAGNOSTIC_LANES:
            teacher = self.put(
                "data", f"learning156/teachers/{lane}.json", {"original_teacher": lane}
            )
            for seed in M.SEEDS:
                base = f"learning156/models/{lane}/{seed}/"
                initial = self.put("data", base + "init.bin", b"initial")
                for arm in ("P", "Q"):
                    directory = f"learning156/gradients/{lane}/{seed}/{arm}/"
                    model = self.put("data", base + arm + ".bin", (lane + arm).encode())
                    gradient = self.put(
                        "data",
                        directory + "gradients.npz",
                        b"original opaque archive fixture",
                    )
                    acceptance = self.put(
                        "data",
                        directory + "acceptance.json",
                        {
                            "attempts": [
                                {
                                    "step": 1,
                                    "candidate_sha256": M.sha(b"candidate"),
                                    "accepted": False,
                                }
                            ]
                        },
                    )
                    self.put(
                        "data", directory + "receipt.json", {"original_execution": True}
                    )
                    ids = {
                        "teacher": teacher,
                        "initial": initial,
                        "model": model,
                        "gradient_archive": gradient,
                        "acceptance": acceptance,
                    }
                    fit = {
                        "lane": lane,
                        "seed": seed,
                        "arm": arm,
                        "status": "completed",
                        "updates": 48,
                        "plan_sha256": results["plan_sha256"],
                        "final_sha256": model["sha256"],
                        "initial_sha256": initial["sha256"],
                        "teacher_sha256": teacher["sha256"],
                        "gradient_archive": gradient,
                        "acceptance_ledger": acceptance,
                        "source_identities": producer,
                    }
                    ids["fit"] = self.put("data", base + arm + ".fit.json", fit)
                    results["training"]["original_gradient_verification"][
                        "checks"
                    ].append(
                        {
                            "lane": lane,
                            "seed": seed,
                            "arm": arm,
                            "raw": ids,
                            "context_reconciliation": {
                                "status": "reconciled",
                                "mode": arm,
                            },
                            "raw_array_reconciliation": {
                                "status": "raw_arrays_reconciled",
                                "primary_steps_checked": 48,
                            },
                        }
                    )
        rows = M.diagnostic_closure(self.S, results)
        self.assertEqual(len(rows), 8)
        self.assertTrue(all(r["candidate_files_present_in_C10"] == [] for r in rows))
        self.assertTrue(all(len(r["candidate_sha_receipts"]) == 1 for r in rows))
        self.assertTrue(
            all(not r["reconstructed_candidate_bytes_claimed_original"] for r in rows)
        )
        self.assertEqual(
            len([p for p in self.S.active if p.endswith("gradients.npz")]), 8
        )
        self.assertEqual(len([p for p in self.S.active if p.endswith("/init.bin")]), 4)
        self.assertEqual(
            len([p for p in self.S.active if p.startswith("learning156/teachers/")]), 2
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
