#!/usr/bin/env python3
"""Apply the frozen PREREG_HELDOUT.json decision rule to the held-out runs.

Primary: C3LI@64 vs A1@64 with the EXIT1 evaluator on the held-out 4-ply
openings (file SHA-256 frozen in the plan), 300 openings x 2 colours = 600
games; success iff ratio_ec_ub95_one_sided <= 0.70 and
score_x_lb95_one_sided > 0.45 (p2analyze.summarize, the bootstrap seeds of
PREREG.json).  Secondaries are descriptive.  Every run is checked against the
plan: opening set, evaluator hash, binary hash, split label.

Usage: prereg_verdict_heldout.py HELDOUT_DIR PREREG_HELDOUT.json > VERDICT.json
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2analyze import load, summarize  # noqa: E402

KEYS = (
    "games",
    "openings",
    "score_x",
    "score_x_ci95",
    "score_x_lb95_one_sided",
    "ratio_ec",
    "ratio_ec_ci95",
    "ratio_ec_ub95_one_sided",
    "x_wld",
)


def tag(x, y):
    return f"{x.replace('@', '_')}__vs__{y.replace('@', '_')}"


def main(hdir, prereg_path):
    pr = json.loads(Path(prereg_path).read_text())
    hdir = Path(hdir)
    of = hdir / "heldout_openings.json"
    sha = hashlib.sha256(of.read_bytes()).hexdigest()
    assert sha == pr["openings"]["sha256"], ("opening file changed", sha)
    ids = {o["opening_id"] for o in json.loads(of.read_text())["openings"]}
    ev = pr["evaluator"]

    def run(x, y):
        p = hdir / (tag(x, y) + ".jsonl")
        if not p.exists():
            return None
        rows = load([str(p)])
        assert all(r["split"] == "heldout" and r["opening_id"] in ids for r in rows)
        assert {r["model"] for r in rows} == {ev["name"]}
        man = json.loads(p.with_suffix(".manifest.json").read_text())
        assert man["models_resolved"][ev["name"]]["sha256"] == ev["sha256"]
        assert man["binary_sha256"] == pr["runtime"]["binary_sha256"]
        assert man["openings_file_sha256"] == sha
        s = summarize(rows, margin=0.05)
        d = {k: s.get(k) for k in KEYS}
        d.update(
            x=x,
            y=y,
            x_manifest=s.get("x_manifest"),
            y_manifest=s.get("y_manifest"),
            noninferior_at_0_05=s["score_x_lb95_one_sided"] > 0.45,
        )
        return d

    p = pr["primary"]
    prim = run(p["x"], p["y"])
    out = {
        "prereg_written": pr["written"],
        "openings_sha256": sha,
        "primary": prim,
        "secondary": {},
    }
    if prim is not None:
        cost_ok = prim["ratio_ec_ub95_one_sided"] <= 0.70
        qual_ok = prim["score_x_lb95_one_sided"] > 0.45
        prim.update(
            cost_success=cost_ok,
            quality_success=qual_ok,
            complete_sample=prim["games"] == pr["sample"]["games_per_comparison"],
            verdict=(
                "P2 achieved on held-out openings (EXIT1)"
                if (cost_ok and qual_ok)
                else "P2 NOT achieved on held-out openings (EXIT1)"
            ),
        )
    for sec in pr["secondary"]:
        out["secondary"][sec["id"]] = run(sec["x"], sec["y"])
    json.dump(out, sys.stdout, indent=1, default=str)
    print()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
