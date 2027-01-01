#!/usr/bin/env python3
"""Apply the frozen PREREG.json decision rule to the confirmatory runs.

Primary (P2-literal): C3L@64 vs A1@64 on the confirm split, all three locked
checkpoints, 1254 games; success iff ratio_ec_ub95_one_sided <= 0.70 and
score_x_lb95_one_sided > 0.45 (p2analyze.summarize, seeds as frozen).
Secondaries (S1 null, S2 cheap fixed, S3 frontier) are descriptive.

Usage: prereg_verdict.py CONFIRM_DIR PREREG.json > VERDICT.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2analyze import load, summarize  # noqa: E402


def main(cdir, prereg_path):
    prereg = json.loads(Path(prereg_path).read_text())
    cdir = Path(cdir)
    out = {"prereg_written": prereg["written"], "primary": None, "secondary": {}}
    prim = cdir / "C3L_64__vs__A1_64.jsonl"
    rows = load([str(prim)])
    assert all(r["split"] == "confirm" for r in rows)
    assert {r["model"] for r in rows} == set(prereg["evaluator_bank"]), {
        r["model"] for r in rows
    }
    s = summarize(rows, margin=0.05)
    cost_ok = s["ratio_ec_ub95_one_sided"] <= 0.70
    qual_ok = s["score_x_lb95_one_sided"] > 0.45
    out["primary"] = {
        "games": s["games"],
        "openings": s["openings"],
        "models": s["models"],
        "x_manifest": s["x_manifest"],
        "y_manifest": s["y_manifest"],
        "ratio_ec": s["ratio_ec"],
        "ratio_ec_ci95": s["ratio_ec_ci95"],
        "ratio_ec_ub95_one_sided": s["ratio_ec_ub95_one_sided"],
        "score_x": s["score_x"],
        "score_x_ci95": s["score_x_ci95"],
        "score_x_lb95_one_sided": s["score_x_lb95_one_sided"],
        "x_wld": s["x_wld"],
        "cost_success": cost_ok,
        "quality_success": qual_ok,
        "verdict": "P2 literal achieved"
        if (cost_ok and qual_ok)
        else "P2 literal NOT achieved",
        "complete_sample": s["games"] == 1254,
    }
    for sec in prereg["secondary"]:
        name = f"{sec['x'].replace('@', '_')}__vs__{sec['y'].replace('@', '_')}.jsonl"
        p = cdir / name
        if not p.exists():
            out["secondary"][sec["id"]] = None
            continue
        t = summarize(load([str(p)]), margin=0.05)
        out["secondary"][sec["id"]] = {
            "x": sec["x"],
            "y": sec["y"],
            "games": t["games"],
            "score_x": t["score_x"],
            "score_x_ci95": t["score_x_ci95"],
            "score_x_lb95_one_sided": t["score_x_lb95_one_sided"],
            "ratio_ec": t["ratio_ec"],
            "ratio_ec_ci95": t["ratio_ec_ci95"],
            "ratio_ec_ub95_one_sided": t["ratio_ec_ub95_one_sided"],
            "noninferior_at_0.05": t["score_x_lb95_one_sided"] > 0.45,
        }
    json.dump(out, sys.stdout, indent=1, default=str)
    print()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
