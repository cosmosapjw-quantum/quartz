"""No network, no repository mutations. All synthetic receipts live in a temp directory."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import check_plan as cp


class TestPlan(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.dag = cp.HERE / "DAG.json"
        self.plan = cp.load(self.dag.read_bytes())
        self.graph, self.anc = cp.check_plan(self.plan)
        self.rows, self.active = [], {}
        self.tip = "0" * 64

    def append(self, k, state="DONE", attempt=1, **override):
        e = dict(
            attempt=attempt,
            node=k,
            state=state,
            prev=self.tip,
            dag_sha256=cp.digest(self.dag),
        )
        if state == "INVALIDATE":
            e["reason"] = "fixture"
        else:
            e.update(
                source="1" * 40,
                evidence="2" * 40,
                backup_manifest="3" * 64,
                parents={p: self.active[p] for p in self.graph[k]["parents"]},
                files={},
            )
            work = self.root / f"attempt-{attempt}" / k
            work.mkdir(parents=True)
            for name in [
                "audit.json",
                "drift.md",
                "commands.jsonl",
                self.graph[k]["output"],
            ]:
                path = work / name
                path.write_text("{}\n")
                e["files"][name] = cp.digest(path)
            if k == "F01" or "F01" in self.anc[k]:
                e["rc_sha256"] = e["files"][self.graph[k]["output"]]
        e.update(override)
        b = json.dumps(e, sort_keys=True).encode()
        self.rows.append(b + b"\n")
        self.tip = hashlib.sha256(b).hexdigest()
        for key in cp.affected({k}, self.anc):
            self.active.pop(key, None)
        if state == "DONE":
            self.active[k] = self.tip

    def replay(self):
        return cp.replay(
            self.root, b"".join(self.rows), self.graph, self.anc, cp.digest(self.dag)
        )[0]

    def until(self, k):
        for key in self.graph:
            self.append(key)
            if key == k:
                return

    def test_graph(self):
        self.assertEqual(len(self.graph), 42)
        self.assertEqual(sum(len(n["parents"]) for n in self.graph.values()), 50)
        self.assertEqual(cp.table(self.graph), (cp.HERE / "NODES_KO.md").read_text())

    def test_cycle(self):
        self.graph["M04"]["parents"].append("C09")
        self.assertRaises(ValueError, cp.check_plan, self.plan)

    def test_orphan(self):
        self.graph["C09"]["parents"].remove("L04")
        self.assertRaises(ValueError, cp.check_plan, self.plan)

    def test_replay_branches(self):
        self.until("P02")
        self.assertEqual(set(self.replay()), cp.IDS)
        self.append("L03", "INVALIDATE")
        self.assertEqual(
            set(self.replay()),
            cp.IDS - {"L03", "L04", "C09", "C10", "A01", "A02", "P01", "P02"},
        )
        self.append("L03", attempt=2)
        self.assertIn("L03", self.replay())
        self.assertNotIn("L04", self.replay())

    def test_change_rc(self):
        self.until("F01")
        self.append("V01", rc_sha256="b" * 64)
        self.assertRaises(ValueError, self.replay)

    def test_stale(self):
        self.append("N00")
        self.append("N01", parents={"N00": "b" * 64})
        self.assertRaises(ValueError, self.replay)

    def test_damaged_bytes(self):
        self.append("N00")
        (self.root / "attempt-1/N00/inventory.json").write_text("tampered")
        self.assertRaises(ValueError, self.replay)

    def test_symlink(self):
        self.append("N00")
        f = self.root / "attempt-1/N00/drift.md"
        f.unlink()
        f.symlink_to("audit.json")
        self.assertRaises(ValueError, self.replay)

    def test_parent_traversal(self):
        self.assertRaises(ValueError, cp.file_at, self.root, "../notallowed")

    def test_truncated(self):
        self.append("N00")
        self.rows[-1] = self.rows[-1].rstrip()
        self.assertRaises(ValueError, self.replay)

    def test_failed(self):
        self.until("R07")
        self.append("R06", "FAILED", attempt=2)
        self.assertNotIn("R07", self.replay())
        self.append("R06", "HOLD", attempt=3)
        self.assertNotIn("R06", self.replay())

    def test_tamper(self):
        self.until("N01")
        self.rows[0] = self.rows[0].replace(b'"attempt": 1', b'"attempt": 1 ')
        self.assertRaises(ValueError, self.replay)

    def test_duplicate_field(self):
        self.assertRaises(ValueError, cp.load, '{"node":"C01","node":"C10"}')

    def test_wrong_spec(self):
        self.assertRaises(ValueError, cp.check_spec, self.dag)


if __name__ == "__main__":
    unittest.main()
