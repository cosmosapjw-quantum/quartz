#!/usr/bin/env python3
"""Compiled cross-game verification; diagnostic resources are not production claims."""

import subprocess, time, sys
from common153 import D, ROOT, RUN, read, write, sha, env
import research153 as R


def main():
    R.smoke()
    rows = []
    for entry in read(D / "LIFECYCLE153.json")["rows"]:
        lane = entry["lane"]
        cap = 256 if lane.startswith("go19_") else 64
        n = R.Native(
            RUN / "lifecycle153" / f"{lane}-verified-attempt02.jsonl", timeout=120
        )
        try:
            n.open(lane)
            reply = n.request(
                {
                    "cmd": "lifecycle",
                    "session_id": n.state["session_id"],
                    "state_version": n.state["state_version"],
                    "variant153": True,
                    "model_path": str(R.L.frozen_model(lane)),
                    "prefix_iters": cap,
                    "dormant_iters": 8,
                    "wake_iters": cap,
                    "seed": 153,
                }
            )
            x = reply["lifecycle"]
            assert x["status"] == "completed"
            assert x["owned_after_source_drop"] and x["target_owned_after_dormant_drop"]
            assert all(
                not x[k]
                for k in (
                    "source_arena_alive_after_drop",
                    "dormant_arena_alive_after_drop",
                    "wake_arena_alive_after_drop",
                )
            )
            assert (
                x["structural_support_reconstructed"]
                and x["first_touch_outgoing_statistics_fresh"]
            )
            assert (
                x["initial_live_visits_after_wake"]
                == x["historical_visits_imported"]
                == x["stale_evaluator_hits"]
                == 0
            )
            # This field is sampled after all wake iterations. The native diagnostic
            # separately rejects any first-touch edge visit count other than one.
            assert 1 <= x["first_touch_iteration"] <= x["wake_iterations"]
            assert (
                1
                <= x["revived_edge_fresh_visits"]
                <= x["wake_iterations"] - x["first_touch_iteration"] + 1
            )
            assert x["restored_nodes"] > 0
            assert not x["wake_child_initially_expanded"]
            assert x["diagnostic_limits"]["restore_limit"] == 256
            assert (
                x["reconstructed_candidate_count"]
                == x["first_touch_materialized_edges"]
            )
        finally:
            life = n.close()
            assert life["exit_code"] == 0
        row = {
            "lane": lane,
            "prefix_iters": cap,
            "wake_iters": cap,
            "status": "implementation_verified",
            "result": x,
            "native_process": life,
        }
        write(RUN / "lifecycle153" / f"{lane}-verified.json", row)
        rows.append(row)
        print("LIFECYCLE153_VERIFIED", lane, x["first_touch_iteration"], flush=True)
    write(
        D / "LIFECYCLE153_VERIFIED.json",
        {
            "status": "implementation_verified",
            "binary_sha256": sha(R.BINARY),
            "passed": len(rows),
            "diagnostic_restore_limit": 256,
            "production_restore_limit": 32,
            "rows": rows,
            "prior_attempts": {
                n: sha(D / n)
                for n in (
                    "LIFECYCLE153.json",
                    "LIFECYCLE153_EXTENDED.json",
                    "NATIVE_FIX153.json",
                    "INTEGRATION_FIX153.json",
                )
            },
        },
    )
    verify_tests()


def verify_tests():
    assert read(D / "LIFECYCLE153_VERIFIED.json")["binary_sha256"] == sha(R.BINARY)
    # test_native152.py is a standalone historical runner whose __main__ creates
    # fixtures and whose paths target RUN152; it is not a pytest-collectable suite.
    old = ROOT / "docs/research/quartz_origin152_adaptive_memory_20261204"
    files = [
        *sorted(D.glob("test_*.py")),
        *[
            old / n
            for n in (
                "test_harness152.py",
                "test_external152.py",
                "test_learning152.py",
            )
        ],
    ]
    t = time.perf_counter()
    p = subprocess.run(
        [str(ROOT / "venv/bin/python"), "-m", "pytest", "-q", *map(str, files)],
        cwd=ROOT,
        env=env(),
        text=True,
        capture_output=True,
    )
    write(
        D / "C06_VERIFY153.json",
        {
            "schema": "origin153_integration_verification/v1",
            "status": "implementation_verified" if p.returncode == 0 else "failed",
            "binary_sha256": sha(R.BINARY),
            "driver_sha256": sha(R.__file__),
            "verifier_sha256": sha(__file__),
            "tests": {
                "command": ["python", "-m", "pytest", "-q", *map(str, files)],
                "exit_code": p.returncode,
                "stdout": p.stdout,
                "stderr": p.stderr,
                "wall_s": time.perf_counter() - t,
            },
            "artifacts": {
                n: sha(D / n)
                for n in (
                    "NATIVE_TESTS153.json",
                    "NATIVE_FIX153.json",
                    "DRIVER_SMOKE153.json",
                    "LIFECYCLE153_VERIFIED.json",
                    "ASSET_BACKUP153.json",
                )
            },
        },
    )
    print("C06_VERIFY153", p.returncode, p.stdout, flush=True)
    assert p.returncode == 0


if __name__ == "__main__":
    if "--python-only" in sys.argv:
        verify_tests()
    else:
        main()
