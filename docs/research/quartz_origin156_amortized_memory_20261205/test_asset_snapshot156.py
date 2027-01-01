"""Fixture filesystem and mocked dispatch tests; no actual game engine is executed."""

from contextlib import ExitStack
import copy, json, os, shutil, stat, tempfile, types, unittest
from pathlib import Path
from unittest import mock
import asset_snapshot156 as a

HERE = Path(__file__).resolve().parent
RESOLVER = HERE.parents[1] / "origin154_build/asset_snapshot154.py"


class Asset156Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="quartz156_assets_test_")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.root = self.base / "restored_repo"
        self.run = self.base / "restored_run"
        self.parent = self.base / "parent155_run"
        self.docs = self.root / "docs/research/current156"
        for p in (self.root / a.PARENT_REL, self.run, self.parent, self.docs):
            p.mkdir(parents=True)
        shutil.copyfile(RESOLVER, self.root / a.PARENT_REL / "asset_snapshot154.py")
        original = self.base / "original_engine"
        original.write_bytes(b"identity fixture, not executable code\n")
        original.chmod(0o755)
        digest = a.sha(original)
        rel = "external_assets/cas/" + digest
        cas = self.parent / rel
        cas.parent.mkdir(parents=True)
        shutil.copyfile(original, cas)
        cas.chmod(0o444)
        row = dict(
            sha256=digest,
            bytes=original.stat().st_size,
            source_mode="0o755",
            snapshot_relative_to_run=rel,
        )
        self.manifest = dict(
            schema="origin154_external_asset_snapshot/v1",
            source_to_snapshot={str(original): row},
            objects={digest: dict(relative_to_run=rel, bytes=row["bytes"])},
            runtime={
                "fixture": dict(
                    source_path=str(original), relative_to_runtime="fixture/engine"
                )
            },
            frozen_inputs={},
            required_named_inputs={
                "fixture": dict(source_path=str(original), sha256=digest)
            },
            mohex_share_files=0,
        )
        raw = (json.dumps(self.manifest, sort_keys=True, indent=2) + "\n").encode()
        for path in (
            self.root / a.PARENT_REL / "ASSET_BACKUP154.json",
            self.parent / a.MANIFEST_REL,
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        self.original = original
        self.digest = digest
        self.cas = cas
        self.rel = rel

    def adopt(self):
        return a.adopt_assets(self.root, self.run, self.parent, self.docs)

    def test_exact_resolver_manifest_and_hardlink_cas_copy_runtime(self):
        result = self.adopt()
        self.assertEqual(result["status"], "IMPLEMENTATION_VERIFIED")
        self.assertEqual(
            result["parent_head"], "33dab1ff1a06b162fdb64c5401159fb22ff58026"
        )
        self.assertEqual(
            (self.run / a.MANIFEST_REL).read_bytes(),
            (self.parent / a.MANIFEST_REL).read_bytes(),
        )
        self.assertEqual((self.run / self.rel).stat().st_ino, self.cas.stat().st_ino)
        manifest, paths = a.runtime_paths(self.run, root=self.root)
        runtime = paths["fixture"]
        self.assertNotEqual(runtime.stat().st_ino, self.cas.stat().st_ino)
        self.assertEqual(runtime.read_bytes(), self.original.read_bytes())
        self.assertEqual(stat.S_IMODE(runtime.stat().st_mode), 0o755)
        self.assertEqual(
            a.adopt_assets(self.root, self.run, self.parent, self.docs), result
        )

    def test_resolver_change_is_rejected_before_import(self):
        path = self.root / a.PARENT_REL / "asset_snapshot154.py"
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaisesRegex(a.AssetError, "resolver changed"):
            self.adopt()

    def test_parent_manifest_byte_drift_is_rejected(self):
        path = self.parent / a.MANIFEST_REL
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaisesRegex(a.AssetError, "manifest identities"):
            self.adopt()

    def test_parent_cas_mutation_is_rejected(self):
        self.cas.chmod(0o644)
        self.cas.write_bytes(b"changed")
        self.cas.chmod(0o444)
        with self.assertRaisesRegex(a.AssetError, "parent CAS identity"):
            self.adopt()

    def test_runtime_tamper_is_rejected_without_original_fallback(self):
        self.adopt()
        _, paths = a.runtime_paths(self.run, root=self.root)
        paths["fixture"].write_bytes(b"tamper")
        with self.assertRaisesRegex(Exception, "runtime identity"):
            a.runtime_paths(self.run, root=self.root)
        self.assertEqual(a.sha(self.original), self.digest)

    def test_runtime_paths_cannot_escape_or_use_link(self):
        inside = self.run / "inside"
        inside.write_text("x")
        a.validate_runtime_locations(self.run, {"inside": inside})
        link = self.run / "link"
        link.symlink_to(inside)
        for path in (self.original, link, Path("relative")):
            with self.subTest(path=path), self.assertRaises(a.AssetError):
                a.validate_runtime_locations(self.run, {"bad": path})

    def test_current_absolute_probe_matches_changes_and_missing_are_observations(self):
        self.adopt()
        first = a.probe_original_assets156(
            self.root, self.run, self.run / "diagnostics/match"
        )
        self.assertEqual(
            (first["status"], first["matched"], first["changed"], first["unavailable"]),
            ("ALL_MATCH", 1, 0, 0),
        )
        self.original.write_bytes(b"changed")
        changed = a.probe_original_assets156(
            self.root, self.run, self.run / "diagnostics/changed"
        )
        self.assertEqual(
            (changed["status"], changed["changed"]), ("CHANGED_OR_UNAVAILABLE", 1)
        )
        self.original.unlink()
        missing = a.probe_original_assets156(
            self.root, self.run, self.run / "diagnostics/missing"
        )
        self.assertEqual(missing["unavailable"], 1)
        receipt = a.read(missing["path"])
        self.assertFalse(receipt["runtime_fallback_to_original_paths"])
        self.assertEqual(
            (receipt["new_games"], receipt["new_native_searches"], receipt["new_fits"]),
            (0, 0, 0),
        )
        # Copied runtime remains usable for byte verification despite missing original.
        _, paths = a.runtime_paths(self.run, root=self.root)
        self.assertEqual(a.sha(paths["fixture"]), self.digest)

    def test_inherited_environment_clears156_and_older_overrides(self):
        with mock.patch.dict(
            os.environ,
            {
                "QUARTZ156_FAKE": "x",
                "QUARTZ155_FAKE": "x",
                "QUARTZ154_FAKE": "x",
                "PYTHONPATH": "x",
            },
        ):
            env = a.inherited(self.root).clean_environment()
        self.assertFalse(
            any(
                k in env
                for k in (
                    "QUARTZ156_FAKE",
                    "QUARTZ155_FAKE",
                    "QUARTZ154_FAKE",
                    "PYTHONPATH",
                )
            )
        )
        self.assertEqual(env["OMP_NUM_THREADS"], "1")

    def test_probe_dispatch_all8_and_failed_mohex_stays_failed(self):
        self.adopt()
        for failed in (False, True):
            with self.subTest(mohex_failed=failed):
                output = self.run / ("probe_failed" if failed else "probe_good")
                result = self.mock_probe(output, failed)
                self.assertEqual(result["route_count"], 8)
                self.assertEqual(result["actual_engine_decision_attempts"], 9)
                self.assertEqual(
                    result["answered_engine_decisions"], 7 if failed else 9
                )
                self.assertEqual(
                    (result["new_games"], result["new_native_searches"]), (0, 0)
                )
                self.assertEqual(
                    result["status"], "FAILED" if failed else "IMPLEMENTATION_VERIFIED"
                )
                rows = a.read(result["path"])["rows"]
                mohex = next(r for r in rows if r["engine"] == "MoHex")
                self.assertEqual(mohex["exitcodes"], [-11, -11] if failed else [0, 0])
                self.assertEqual(mohex["ordinary_uct_completed"], not failed)

    def mock_probe(self, output, failed):
        lanes = (
            "chess",
            "go5_cn",
            "gomoku9",
            "gravity_connect4",
            "tictactoe",
            "gomoku7",
            "rapfi15",
        )
        legal = [dict(move_id=0, wire="a1", policy_idx=0)]

        def state(lane):
            return dict(
                config={"lane": lane},
                history=[],
                history_digest="fixture_" + lane,
                current_player=1,
                legal=legal,
                terminal=False,
                n_actions=1,
                metadata={},
                lane=lane,
            )

        # Construct the ordinary PANEL156 layout; exact state is checked by the probe.
        panel = {
            "lanes": {
                lane: {
                    "splits": {
                        "play": [
                            dict(initial_options={}, history=[], state=state(lane))
                        ]
                    }
                }
                for lane in lanes
            }
        }
        panelpath = self.run / "learning156/PANEL156.json"
        panelpath.parent.mkdir(exist_ok=True)
        panelpath.write_text(json.dumps(panel))
        binary = self.run / "mcts_demo156"
        binary.write_text("mock, never executed")
        binary.chmod(0o755)
        pyspiel = self.run / "external_assets/runtime/pyspiel.so"
        pyspiel.write_text("mock, never imported")

        class Native:
            def __init__(self, log):
                self.log = log
                log.parent.mkdir(parents=True, exist_ok=True)
                log.write_text("mock native\n")
                self.operations = []
                self.p = types.SimpleNamespace(p=types.SimpleNamespace(returncode=None))

            def open(self, lane, history, deadline):
                self.state = state(lane)
                self.operations.append(dict(cmd="open"))
                return self.state

            def close(self):
                self.p.p.returncode = 0

        class Opponent:
            def __init__(self, *args):
                pass

            def move(self, *args):
                return 0, {"mock": True}

            def close(self):
                return 0

        class Fish(Opponent):
            def move(self, *args):
                return "a1", {"mock": True}

        def typed(st, move_id=None, wire=None):
            if (move_id is not None and move_id != 0) or (
                wire is not None and wire != "a1"
            ):
                raise AssertionError("illegal fake move")
            return st["legal"][0]

        protocol = types.SimpleNamespace(
            Native=Native,
            Fish=Fish,
            GTP=Opponent,
            Rapfi=Opponent,
            NN7Policy=Opponent,
            NNUEPolicy=Opponent,
            typed=typed,
            LIVE_LINES=[],
            check_referee=lambda *args: None,
            ttt_best=lambda ref: (0, {"mock": True}),
            pons_move=lambda *args: (0, {"raw": {"returncode": 0}}),
        )
        py = types.SimpleNamespace(
            load_game=lambda name: types.SimpleNamespace(
                new_initial_state=lambda: object()
            )
        )

        def diagnose(root, run, path):
            self.assertEqual((root, run), (self.root, self.run))
            path.mkdir(parents=True, exist_ok=True)
            value = dict(
                status="FAILED" if failed else "IMPLEMENTATION_VERIFIED",
                actual_engine_decision_requests=2,
                answered_engine_decisions=0 if failed else 2,
                rows=[
                    dict(
                        exitcode=-11 if failed else 0, ordinary_uct_completed=not failed
                    )
                    for _ in range(2)
                ],
            )
            receipt = path / "MOCK_DIAGNOSIS.json"
            receipt.write_text(json.dumps(value))
            return value, receipt

        helper = types.SimpleNamespace(
            diagnose_mohex154=diagnose, clean_environment=lambda: {}
        )
        with (
            mock.patch.object(
                a,
                "configured_protocols",
                return_value=(protocol, self.manifest, {"pyspiel": pyspiel}),
            ),
            mock.patch.object(a, "load_runtime_pyspiel", return_value=py),
            mock.patch.object(a, "inherited", return_value=helper),
            mock.patch.object(
                a.subprocess,
                "check_output",
                return_value=json.dumps(
                    {"python": "mock", "torch": "mock", "numpy": "mock"}
                ),
            ),
        ):
            return a.probe_runtime156(self.root, self.run, output)


if __name__ == "__main__":
    unittest.main(verbosity=2)
