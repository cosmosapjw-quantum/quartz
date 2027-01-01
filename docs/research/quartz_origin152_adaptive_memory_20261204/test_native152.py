#!/usr/bin/env python3
"""Origin152 endpoint acceptance specification. Staged before implementation.
No execution is claimed by staging this file. Native source/unit fixtures cover
exact history identity and Weak<TT> owner destruction separately.
"""

from pathlib import Path
import argparse, json, math, os, select, struct, subprocess, time, unittest

ROOT = Path(
    "/home/cosmosapjw/quantum/research/quartz_origin152_adaptive_memory_20261204"
)
RUN = ROOT.parent / "quartz_origin152_adaptive_memory_run_20261204"
BINARY = RUN / "mcts_demo152"
PROTOCOL = "--state152"
DEST = RUN / "native_contracts"
MODELS = {}


def model(path, n, shift):
    # Actual QZ139MLP forward: hidden zero, policy output biases, tanh value.
    weights = [0.0] * (256 * 32 + 32 + n * 32)
    weights += [shift * (n - 1 - i) / max(1, n - 1) for i in range(n)]
    weights += [0.0] * 32 + [shift * 0.2]
    path.write_bytes(
        b"QZ139MLP"
        + struct.pack("<III", 256, 32, n)
        + struct.pack("<" + "f" * len(weights), *weights)
    )


class Native:
    def __init__(self):
        self.p = subprocess.Popen(
            [str(BINARY), PROTOCOL],
            cwd=ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env={
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
            },
        )
        self.receipts = []

    def req(self, **kw):
        self.p.stdin.write(json.dumps(kw) + "\n")
        self.p.stdin.flush()
        ready, _, _ = select.select([self.p.stdout], [], [], 30)
        if not ready:
            raise TimeoutError(("native response", kw))
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError(("native EOF", self.p.poll()))
        out = json.loads(line)
        self.receipts.append({"request": kw, "response": out})
        return out

    def close(self):
        if self.p.poll() is None:
            self.p.stdin.close()
            try:
                self.p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()
        return self.p.returncode

    def open(self, lane="tictactoe", history=(0, 4), **kw):
        r = self.req(
            cmd="open", lane=lane, history=list(history), include_features=True, **kw
        )
        assert r["ok"], r
        return r

    def search(self, s, arm="adaptive", path=None, cap=32):
        r = self.req(
            cmd="search",
            session_id=s["session_id"],
            state_version=s["state_version"],
            arm=arm,
            iters=cap,
            seed=15201,
            model_path=str(path or MODELS["init"]),
        )
        assert r["ok"], r
        return r["search"]


class Contract(unittest.TestCase):
    def setUp(self):
        self.n = Native()

    def tearDown(self):
        self.n.close()
        path = DEST / (self.id().split(".")[-1] + ".json")
        path.write_text(json.dumps(self.n.receipts, indent=2, allow_nan=False) + "\n")

    def budget(self, q, cap):
        self.assertEqual(q["requested_iters"], cap)
        self.assertLessEqual(q["iterations"] + q["revalidation_forwards"], cap)
        self.assertEqual(
            q["work_tokens_used"], q["iterations"] + q["revalidation_forwards"]
        )
        self.assertLessEqual(q["root_evaluator_calls"], 1)
        self.assertLessEqual(q["evaluator_calls"], cap + 1)
        self.assertEqual(sum(x["visits"] for x in q["policy"]), q["root_visits_delta"])
        self.assertTrue(all(x["visits"] >= 0 for x in q["policy"]))
        self.assertEqual(q["memory"]["initial_live_visits"], 0)
        self.assertEqual(q["memory"]["initial_live_w"], 0)
        self.assertEqual(q["memory"]["stale_evaluator_hits"], 0)
        self.assertEqual(q["model_digest_kind"], "fnv1a64_noncryptographic_bytes_index")
        self.assertTrue(math.isfinite(q["root_value"]))
        self.assertAlmostEqual(sum(x["prob"] for x in q["policy"]), 1, places=5)

    def test_owned_multilevel_reactivation(self):
        s = self.n.open()
        a = self.n.search(s)
        b = self.n.search(s)
        self.budget(a, 32)
        self.budget(b, 32)
        self.assertGreaterEqual(a["memory"]["retired_nodes"], 2)
        self.assertGreaterEqual(b["memory"]["restored_nodes"], 2)
        self.assertGreater(b["memory"]["restored_edges"], 0)
        self.assertGreaterEqual(b["memory"]["restored_depth"], 1)
        self.assertNotEqual(a["memory"]["generation"], b["memory"]["generation"])
        self.assertEqual(b["memory"]["initial_live_m2"], 0)

    def test_store_only_is_paid_null(self):
        s = self.n.open()
        for _ in range(2):
            q = self.n.search(s, "store_only")
            self.budget(q, 32)
            self.assertGreater(q["memory"]["retired_nodes"], 0)
            self.assertEqual(q["memory"]["restored_nodes"], 0)

    def test_actual_bytes_epoch_fork(self):
        s = self.n.open()
        a = self.n.search(s, path=MODELS["init"])
        b = self.n.search(s, path=MODELS["changed"])
        self.budget(b, 32)
        self.assertNotEqual(a["model_digest"], b["model_digest"])
        self.assertGreater(b["memory"]["epoch_forks"], 0)
        self.assertGreater(b["memory"]["revalidated_nodes"], 0)
        self.assertLessEqual(b["revalidation_forwards"], 8)
        self.assertGreater(b["iterations"], 0)

    def test_small_caps_force_eviction(self):
        s = self.n.open(
            memory_limits={
                "max_expanded_records": 2,
                "max_store_bytes": 131072,
                "stm_records": 1,
                "ltm_records": 1,
                "capture_limit": 32,
                "restore_limit": 8,
            }
        )
        q = self.n.search(s)
        m = q["memory"]
        self.assertLessEqual(m["store_records"], 2)
        self.assertLessEqual(m["store_charged_bytes"], 131072)
        self.assertGreater(m["evicted_records"], 0)

    def test_terminal_remains_exact(self):
        s = self.n.open(history=[0, 3, 1, 4, 2])
        self.assertTrue(s["terminal"])
        q = self.n.search(s)
        self.assertEqual(q["evaluator_calls"], 0)
        self.assertEqual(q["policy"], [])
        self.assertEqual(q["value_target_type"], "native_terminal_exact")
        self.assertEqual(q["root_value"], s["outcome_current"])

    def test_typed_chess960_alias_atomic_rejection(self):
        s = self.n.open(
            "chess960", [], initial_options={"fen": "4k3/8/8/8/8/8/8/5K1R w H - 0 1"}
        )
        a = [m for m in s["legal"] if m["display"] == "f1g1"]
        self.assertEqual(len(a), 2)
        self.assertNotEqual(a[0]["move_id"], a[1]["move_id"])
        self.assertEqual(a[0]["policy_idx"], a[1]["policy_idx"])
        r = self.n.req(
            cmd="step",
            session_id=s["session_id"],
            state_version=0,
            action={"display": "f1g1"},
        )
        self.assertFalse(r["ok"])
        after = self.n.req(cmd="inspect", session_id=s["session_id"])
        self.assertEqual(after["history"], s["history"])
        self.assertEqual(after["state_version"], 0)

    def test_same_root_soft_retire_wake(self):
        s = self.n.open()
        r = self.n.req(
            cmd="lifecycle",
            session_id=s["session_id"],
            state_version=s["state_version"],
            model_path=str(MODELS["init"]),
            seed=15201,
            prefix_iters=64,
            dormant_iters=8,
            wake_iters=64,
        )
        self.assertTrue(r["ok"], r)
        z = r["lifecycle"]
        action = z["retired_action"]["move_id"]
        self.assertIn(action, z["active_before"])
        self.assertNotIn(action, z["active_dormant"])
        self.assertIn(action, z["active_after_wake"])
        self.assertGreater(z["retired_nodes"], 0)
        self.assertGreater(z["restored_nodes"], 0)
        self.assertGreater(z["revived_edge_fresh_visits"], 0)
        self.assertFalse(z["source_arena_alive_after_drop"])
        self.assertEqual(z["initial_live_visits_after_wake"], 0)
        self.assertEqual(len(set(z["generations"])), len(z["generations"]))
        self.assertEqual(r["history"], s["history"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--binary", type=Path, default=BINARY)
    p.add_argument("--protocol", default=PROTOCOL)
    a, remaining = p.parse_known_args()
    BINARY = a.binary
    PROTOCOL = a.protocol
    DEST.mkdir(parents=True, exist_ok=True)
    MODELS = {
        "init": DEST / "fixture_init.bin",
        "changed": DEST / "fixture_changed.bin",
    }
    model(MODELS["init"], 9, 0.4)
    model(MODELS["changed"], 9, -0.6)
    unittest.main(argv=["native152_contract_tests.py", *remaining], verbosity=2)
