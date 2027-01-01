from pathlib import Path
import sys, subprocess, json, hashlib, select, time

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D))
from common152 import *


def main():
    binary = PRUN / "mcts_demo151"
    model = (
        ROOT.parent
        / "quartz_origin150_direct_decision_run_20261204/models/tictactoe/1507/B.bin"
    )
    p = subprocess.Popen(
        [str(binary), "--state151"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        cwd=ROOT,
        env=env(),
    )

    def q(v):
        p.stdin.write(json.dumps(v) + "\n")
        p.stdin.flush()
        if not select.select([p.stdout], [], [], 30)[0]:
            raise TimeoutError("baseline receipt timeout")
        r = json.loads(p.stdout.readline())
        assert r["ok"], r
        return r

    cap = q({"cmd": "capabilities"})
    s = q({"cmd": "open", "lane": "tictactoe", "history": []})
    req = {
        "cmd": "search",
        "session_id": s["session_id"],
        "state_version": 0,
        "arm": "baseline",
        "model_path": str(model),
        "iters": 32,
        "seed": 1520101,
    }
    first = q(req)
    second = q(req)
    q({"cmd": "close", "session_id": s["session_id"]})
    p.stdin.close()
    rc = p.wait(timeout=10)
    stderr = p.stderr.read()
    out = {
        "schema": "origin152_red/v1",
        "expected": "owned retired expanded descendant restored after source engine destruction, zero inherited live statistics",
        "observed_missing": "151 keeps state but no retired topology payload or retrieval API; repeated identical search recomputes evaluator work",
        "meaningful_red": first["search"]["evaluator_calls"] > 0
        and second["search"]["evaluator_calls"] == first["search"]["evaluator_calls"]
        and "memory" not in second["search"],
        "baseline_binary": str(binary),
        "binary_sha": sha(binary),
        "model_sha": sha(model),
        "capabilities": cap,
        "first": first,
        "second": second,
        "returncode": rc,
        "stderr": stderr,
        "status": "RED_EXPECTED_ABSENT_RETIRED_STRUCTURE",
    }
    assert out["meaningful_red"] and rc == 0, out
    write(D / "RED152.json", out)
    print(
        json.dumps(
            {
                "red": out["meaningful_red"],
                "evals": [
                    first["search"]["evaluator_calls"],
                    second["search"]["evaluator_calls"],
                ],
                "returncode": rc,
            }
        )
    )


if __name__ == "__main__":
    main()
