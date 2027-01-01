"""Small local metadata fixtures; no native science, remote Git or live storage."""

from pathlib import Path
from contextlib import ExitStack
import copy
import hashlib
import importlib.util
import json
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location(
    "close_ssd_fixture", HERE.parent / "close_ssd_operations156.py"
)
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ClosureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.top = Path(self.tmp.name)
        self.root = self.top / "root"
        self.d = self.root / "docs"
        self.ops = self.top / "ops"
        self.hot = self.top / "hot"
        self.hotops = self.top / "hotops"
        self.parent = self.top / "parent"
        for p in (self.d, self.ops, self.hot, self.hotops, self.parent):
            p.mkdir(parents=True)
        self.head, self.tree = "a" * 40, "b" * 40
        actual_sources = {
            "common156.py": HERE / "fixtures/common156.py",
            "hot_backup156.py": HERE / "fixtures/hot_backup156.py",
            "restore156.py": HERE / "fixtures/restore156.py",
            "restore_probe156.py": HERE / "fixtures/restore_probe156.py",
            "ssd_checkpoint156.py": HERE.parent / "ssd_checkpoint156.py",
        }
        for name, source in actual_sources.items():
            self.put(self.d / name, source.read_bytes())
        self.source_pins = {name: sha(self.d / name) for name in actual_sources}
        self.assertEqual(self.source_pins, C.SOURCE_PINS)
        stop = {
            "schema": "origin156_usb_copy_stop_observation/v1",
            "status": "preseed_and_parent_drivers_terminated_failure_preserved",
        }
        recovery = {
            "consolidation156/STOP_V3_FOR_SSD156.json": {
                "schema": "origin156_controlled_usb_copy_stop/v1"
            },
            "consolidation156/STOP_V3_VERIFIED156.json": stop,
            "consolidation156/IO_HEALTH156.json": {
                "schema": "origin156_io_health_evidence/v1"
            },
            "FINISH_OPERATIONS_V3_156.json": {
                "phase": "failed_preserve_all_evidence",
                "completed": False,
            },
        }
        self.recovery_pins = {}
        for name, value in recovery.items():
            self.recovery_pins[name] = self.j(self.ops / name, value)
        self.legacy_sha = self.j(
            self.hotops / "STATE156.json", {"last_external_stage": "C05"}
        )
        self.qdir = self.ops / "qmc_guard156" / C.QMC_SESSION
        qp = self.j(self.qdir / "PLAN.json", {"session": C.QMC_SESSION})
        self.qsha = self.j(
            self.qdir / "RESULT.json",
            {
                "schema": "origin156_exact_QMC_pause_result/v1",
                "session": C.QMC_SESSION,
                "status": "released",
                "failure": None,
                "plan_sha256": qp,
                "resumed": [
                    {
                        "pid": i,
                        "status": "SIGCONT_sent_running_state_observed",
                        "state": "D" if i < 6 else "R",
                    }
                    for i in range(7)
                ],
            },
        )
        names = ["N156-" + s for s in C.ORDER]
        weights = {key: 0.05 for key in names}
        harness = {
            "candidates": {
                name: {
                    "proposal_weight": 0.05,
                    "empirical_events": ["event-" + str(i)] if i < 9 else [],
                }
                for i, name in enumerate(names)
            }
        }
        self.harness_sha = self.j(self.d / "MATHHARNESS156.json", harness)
        self.j(
            self.d / "HARNESS_UPDATE156.json",
            {
                "blocked_events": [],
                "events": [
                    {"candidate": names[i], "event_id": "event-" + str(i)}
                    for i in range(9)
                ],
            },
        )
        result_sha = self.j(self.d / "RESULTS156.json", {"synthetic_fixture": True})
        mutation_sha = self.j(
            self.d / "MUTATION_CLOSE156.json", {"synthetic_fixture": True}
        )
        self.j(
            self.d / "FINAL_RESEARCH156.json",
            {
                "actual_candidates": 20,
                "actual_empirical_events": 9,
                "final_weights": weights,
                "mathharness_sha256": self.harness_sha,
                "results_sha256": result_sha,
                "mutation_sha256": mutation_sha,
                "declaration": {"synthetic_fixture_not_science": True},
                "claims": {"performance": False},
            },
        )
        self.lines(self.d / "STAGES156.jsonl", [{"stage": s} for s in C.ORDER])
        self.lines(
            self.d / "DRIFT156.jsonl",
            [
                {"stage": s, "parent_unchanged": True, "protected_assets": True}
                for s in C.ORDER
            ],
        )
        tools = {}
        for name in ("common156.py", "restore156.py"):
            p = self.hot / "restore_tools" / name
            self.put(p, (self.d / name).read_bytes())
            tools[name] = {
                "path": "restore_tools/" + name,
                "sha256": sha(p),
                "bytes": p.stat().st_size,
            }
        self.data_sha = hashlib.sha256(b"fixture").hexdigest()
        self.publications, self.history = [], []
        for stage in C.ORDER:
            manifest = {
                "stage": stage,
                "head": self.head,
                "tree": self.tree,
                "data": {"fixture.bin": self.data_sha},
                "data_meta": {"fixture.bin": {"bytes": 7}},
                "restore_tools": tools,
            }
            msha = self.j(self.hot / ("MANIFEST-" + stage + ".json"), manifest)
            row = {
                "stage": stage,
                "head": self.head,
                "tree": self.tree,
                "remote": self.head,
                "manifest": "MANIFEST-" + stage + ".json",
                "manifest_sha": msha,
                "cas_unique_objects_verified": 1,
                "mathharness_sha": self.harness_sha,
                "bundle_sha": "c" * 64,
            }
            self.publications.append(row)
            self.history.append(
                {
                    "stage": stage,
                    "manifest": row["manifest"],
                    "manifest_sha256": msha,
                    "data_paths": 1,
                    "unique_cas_references": 1,
                }
            )
        self.manifest = manifest
        self.lines(self.hot / "PUBLICATION156.jsonl", self.publications)
        self.policy = {
            "schema": "origin156_ssd_storage_policy/v1",
            "protocol": "origin156_explicit_same_device_ssd_checkpoint/v1",
            "backend": str(self.hot),
            "usb_copy_complete": False,
            "independent_physical_device": False,
            "same_device_failure_domain": True,
            "original_hot_state_sha256": self.legacy_sha,
            "final_full_restore_required": True,
            "final_restore_source_sha256": C.SOURCE_PINS["restore156.py"],
            "source_pins": self.source_pins,
        }
        psha = self.j(self.d / "SSD_STORAGE_POLICY156.json", self.policy)
        self.states, self.records = {}, []
        for label in ("C06", "C07", "C08", "C09", "C10"):
            pub = next(r for r in self.publications if r["stage"] == label)
            state = {
                "schema": "origin156_ssd_checkpoint_state/v1",
                "stage": label,
                "status": "existing_C06_promoted_after_durable_full_CAS_verification"
                if label == "C06"
                else "ssd_stage_published_durable_and_full_CAS_verified",
                "publication": pub,
                "backend": str(self.hot),
                "source_pins": self.source_pins,
                "policy_sha256": psha,
                "original_hot_state_sha256": self.legacy_sha,
                "original_hot_state_unchanged": True,
                "usb_copy_complete": False,
                "full_restore_completed": False,
                "barrier": {"syncfs_calls": 1, "directory_fsync": True},
            }
            sp = self.ops / "ssd_recovery156" / ("STATE-" + label + ".json")
            self.j(sp, state)
            self.states[label] = state
            if label != "C06":
                log = sp.with_name(label + ".log")
                self.put(log, b"synthetic checkpoint progress\n")
                record = {
                    "stage": label,
                    "publication": pub,
                    "state": self.id(sp),
                    "log": self.id(log),
                }
                self.records.append(record)
                self.j(sp.with_name(label + "_DISPATCH.json"), record)
        self.completed = {
            "schema": "origin156_ssd_publication_complete/v1",
            "status": "twenty_stages_published_ssd_full_restore_pending",
            "backend": str(self.hot),
            "head": self.head,
            "tree": self.tree,
            "publication": self.publications[-1],
            "publication_stages": 20,
            "drift_watchdog_stages": 20,
            "stage_order": C.ORDER,
            "full_restore_completed": False,
            "usb_copy_complete": False,
            "same_device_failure_domain": True,
            "original_hot_state_unchanged": True,
            "original_hot_state_sha256": self.legacy_sha,
            "protocol": self.policy["protocol"],
            "source_pins": self.source_pins,
            "policy_sha256": psha,
            "remaining_stage_receipts": self.records,
        }
        self.j(
            self.ops / "ssd_recovery156/SSD_PUBLICATION_COMPLETE156.json",
            self.completed,
        )
        self.rb = {
            "status": "implementation_verified",
            "stage": "C10",
            "head": self.head,
            "tree": self.tree,
            "publication": self.publications[-1],
            "manifest_sha256": self.publications[-1]["manifest_sha"],
            "backup_directory_used": str(self.hot),
            "bundle_sha256": "c" * 64,
            "mathharness_sha256": self.harness_sha,
            "data_paths_restored": 1,
            "data_file_modes_and_sizes_verified": 1,
            "post_probe_all_restored_files_verified": 1,
            "historical_manifest_identities": self.history,
            "cas_objects_checked": 1,
            "current_unique_cas_objects": 1,
            "historical_only_cas_objects_verified": 0,
            "historical_union_unique_bytes": 7,
            "native_restore_probe": {
                "status": "implementation_verified",
                "returncode": 0,
            },
            "external_restore_probe": {
                "status": "implementation_verified",
                "exit_code": 0,
            },
            "code_source_files_modified": False,
            "original_asset_paths_opened": False,
            "new_scientific_games": 0,
            "new_scientific_fits": 0,
            "elapsed_s": 0.01,
            "environment_scope": "synthetic fixture only",
        }
        self.j(self.hot / "READBACK-C10.json", self.rb)
        self.j(
            self.ops / "CI_FINAL_OBSERVATION156.json",
            {
                "commit": self.head,
                "all_observed_jobs_completed": True,
                "all_ci_green": False,
                "summary": "fixture",
            },
        )

    def tearDown(self):
        self.tmp.cleanup()

    def put(self, p, raw):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(raw)

    def j(self, p, value):
        self.put(p, (json.dumps(value, sort_keys=True) + "\n").encode())
        return sha(p)

    def lines(self, p, values):
        self.put(p, b"".join((json.dumps(x) + "\n").encode() for x in values))

    def id(self, p):
        return {"path": str(p), "sha256": sha(p), "bytes": p.stat().st_size}

    def git(self, *args, root=None):
        if args == ("status", "--porcelain"):
            return ""
        if args == ("branch", "--show-current"):
            return C.BRANCH
        if args == ("rev-parse", "HEAD"):
            return C.BASE if root == self.parent else self.head
        if args == ("rev-parse", "HEAD^{tree}"):
            return self.tree
        if args[:1] == ("ls-remote",):
            return self.head + "\trefs/heads/" + C.BRANCH
        raise AssertionError(args)

    def boundary(self):
        stack = ExitStack()
        for key, value in dict(
            ROOT=self.root,
            D=self.d,
            OPS=self.ops,
            HOT=self.hot,
            HOTOPS=self.hotops,
            PARENT=self.parent,
            RECOVERY_PINS=self.recovery_pins,
            QMC_RESULT_SHA=self.qsha,
            LEGACY_STATE_SHA=self.legacy_sha,
        ).items():
            stack.enter_context(patch.object(C, key, value))
        stack.enter_context(patch.object(C, "git", side_effect=self.git))
        return stack

    def test_synthetic_full_receipt_preserves_incomplete_USB_and_no_deletion(self):
        with self.boundary():
            result = C.close()
        self.assertEqual(result["status"], C.STATUS)
        raw = (self.ops / "FINAL_CLOSURE156.json").read_bytes()
        self.assertEqual(raw, (self.hot / "FINAL_CLOSURE156.json").read_bytes())
        value = json.loads(raw)
        self.assertFalse(value["backup_media"]["independent_physical_device"])
        self.assertFalse(value["backup_media"]["usb_completion"])
        self.assertFalse(value["failed_USB_backup_opened"])
        self.assertFalse(value["QMC_release"]["CPU_progress_claimed"])
        self.assertEqual(value["duplicate_cleanup"]["removed_paths"], [])
        self.assertEqual(len(value["ssd_stage_evidence"]), 5)
        self.assertEqual(sha(self.hotops / "STATE156.json"), self.legacy_sha)
        with (
            self.boundary(),
            self.assertRaisesRegex(RuntimeError, "prior closure attempt"),
        ):
            C.close()

    def test_restore_does_not_accept_wrong_bundle_or_harness(self):
        for key in ("bundle_sha256", "mathharness_sha256"):
            value = copy.deepcopy(self.rb)
            value[key] = "0" * 64
            with (
                self.boundary(),
                self.subTest(key=key),
                self.assertRaisesRegex(RuntimeError, "bundle/harness"),
            ):
                C.validate_restore(
                    value,
                    self.manifest,
                    self.publications,
                    self.history,
                    {self.data_sha: 7},
                )

    def test_restore_mode_or_postprobe_gap_refuses(self):
        value = copy.deepcopy(self.rb)
        value["post_probe_all_restored_files_verified"] = 0
        with (
            self.boundary(),
            self.assertRaisesRegex(RuntimeError, "path/mode/full post-probe"),
        ):
            C.validate_restore(
                value,
                self.manifest,
                self.publications,
                self.history,
                {self.data_sha: 7},
            )

    def test_stage_durability_field_refuses(self):
        self.states["C06"]["barrier"]["directory_fsync"] = False
        self.j(self.ops / "ssd_recovery156/STATE-C06.json", self.states["C06"])
        with (
            self.boundary(),
            self.assertRaisesRegex(RuntimeError, "durability barrier"),
        ):
            C.close()
        self.assertFalse((self.ops / "FINAL_CLOSURE156.json").exists())

    def test_legacy_state_mutation_refuses(self):
        self.j(self.hotops / "STATE156.json", {"last_external_stage": "C10"})
        with self.boundary(), self.assertRaisesRegex(RuntimeError, "SHA differs"):
            C.close()

    def test_false_independent_policy_refuses(self):
        self.policy["independent_physical_device"] = True
        self.completed["policy_sha256"] = self.j(
            self.d / "SSD_STORAGE_POLICY156.json", self.policy
        )
        self.j(
            self.ops / "ssd_recovery156/SSD_PUBLICATION_COMPLETE156.json",
            self.completed,
        )
        with self.boundary(), self.assertRaisesRegex(RuntimeError, "storage policy"):
            C.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
