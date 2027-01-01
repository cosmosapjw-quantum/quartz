"""Real temporary-file controls; receipts below are synthetic accounting fixtures."""

import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import command_snapshot158 as s
import harness158 as h


class SnapshotControls(unittest.TestCase):
    def test_fixed_snapshot_late_receipt_member_drift_and_same_sha_alias(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            api = SimpleNamespace(D=root / "docs", RUN=root / "run")
            h.write(api.D / "ENGINE_PLAN158.json", {"synthetic_control": True})
            engine = h.file_record(api.D / "ENGINE_PLAN158.json")
            folder = api.RUN / "complete_command_costs158"

            def create(name, phase, nonce, exit_code=0):
                record = {
                    "schema": "origin158_complete_command_cost/v1",
                    "phase": phase,
                    "engine_plan_sha256": engine["sha256"],
                    "command_pid": nonce,
                    "exit_code": exit_code,
                    "command_wait4_cpu_ns": 100,
                    "launcher_self_cpu_ns": 10,
                    "complete_cpu_ns": 110,
                }
                path = folder / name
                h.write(path, record)
                return path

            original = create("1-fit_failed.json", "fits", 1, exit_code=1)
            create("2-fit_ok.json", "fits", 2)
            create("3-fit_repeated.json", "fits", 3)
            create("4-summary.json", "head_deploy_summary", 4)
            phases = ["fits", "head_deploy_summary"]
            first = s.freeze_science_command_snapshot(api, scientific_phases=phases)
            snapshot_path = Path(first["snapshot"]["path"])
            saved_snapshot = snapshot_path.read_bytes()
            before = s.load_science_command_snapshot(api, expected_engine_plan=engine)
            self.assertEqual(before["totals"]["receipts"], 4)
            self.assertEqual(before["totals"]["complete_cpu_ns"], 440)
            self.assertEqual(before["totals"]["statuses"], {"0": 3, "1": 1})
            create("5-review_after_cutoff.json", "harness_review", 5)
            after = s.load_science_command_snapshot(api, expected_engine_plan=engine)
            self.assertEqual(h.canonical(before), h.canonical(after))
            replay = s.freeze_science_command_snapshot(api, scientific_phases=phases)
            self.assertEqual(replay["status"], "exact_snapshot_reuse")
            self.assertEqual(snapshot_path.read_bytes(), saved_snapshot)
            original_bytes = original.read_bytes()
            original.write_bytes(original_bytes + b" ")
            with self.assertRaisesRegex(h.ContractError, "source identity mismatch"):
                s.load_science_command_snapshot(api, expected_engine_plan=engine)
            original.write_bytes(original_bytes)
            alias = folder / "6-copied_receipt_alias.json"
            alias.write_bytes(original_bytes)
            changed = h.read(snapshot_path)
            copied = copy.deepcopy(changed["records"][0])
            copied["receipt"] = h.file_record(alias)
            changed["records"].append(copied)
            changed["records_sha256"] = h.digest(changed["records"])
            h.write(snapshot_path, changed)
            with self.assertRaisesRegex(
                h.ContractError, "duplicate scientific-command receipt SHA"
            ):
                s.load_science_command_snapshot(api, expected_engine_plan=engine)
            snapshot_path.unlink()
            with self.assertRaisesRegex(
                h.ContractError, "duplicate scientific-command receipt SHA"
            ):
                s.freeze_science_command_snapshot(api, scientific_phases=phases)


if __name__ == "__main__":
    unittest.main(verbosity=2)
