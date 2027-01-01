"""Rebuild both splits and check common membership and baselines on CPU."""

from collections import Counter
import json
import math
from statistics import mean
from pathlib import Path
from . import dev_replay as d

DOC = Path(__file__).resolve().parents[2] / "docs/research/quartz-v13-dev-20261230"


def subset(rows, superset):
    return not (
        Counter(map(d.fingerprint, rows)) - Counter(map(d.fingerprint, superset))
    )


def audit(panel):
    from .dev_learning import prepare, Exclusion, BASE
    from .learning_guard import evaluation_weights

    def read(name):
        return json.loads((DOC / (name + ".json")).read_text())

    primary, secondary, cross = map(read, ("learning", "sensitivity", "cross"))
    tr, ev, audit1 = prepare(panel, False)
    tr2, ev2, audit2 = prepare(panel, True)
    d.require(
        primary["audit"] == audit1 and secondary["audit"] == audit2, "split changed"
    )
    d.require(
        d.digest(panel / "panel.json")
        == cross["panel"]
        == primary["panel_sha256"]
        == secondary["panel_sha256"],
        "panel mismatch",
    )
    for item, role in ((primary, "primary"), (secondary, "sensitivity")):
        a = {
            (r["arm"], r["seed"], r["ckpt_sha256"])
            for r in item["fits"]
            if r["verified_reload"]
        }
        b = {
            (r["arm"], r["seed"], r["sha256"])
            for r in cross["checkpoint_results"][role]
        }
        d.require(a == b and len(a) == 6, "checkpoint mismatch")
    lanes = {}
    for lane, rows in ev.items():
        d.require(
            d.fingerprint(rows) == cross["evaluation_sha256"][lane]
            and subset(rows, ev2[lane]),
            "holdout membership",
        )
        for groups in (tr, tr2):
            for arm in (d.A, d.B):
                Exclusion(lane, rows).batch(groups[arm][lane], lambda x: None)
                Exclusion(lane, groups[arm][lane]).batch(rows, lambda x: None)
        wm, wc = evaluation_weights(rows)
        lanes[lane] = dict(
            mse=math.fsum(w * r["z"] ** 2 for w, r in zip(wm, rows)),
            ce=math.fsum(w * math.log(len(r["legal"])) for w, r in zip(wc, rows)),
        )
    base = dict(lanes=lanes)
    for k in ("mse", "ce"):
        fam = {
            f: mean(m[k] for l, m in lanes.items() if d.GAMES[l] == f)
            for f in sorted(set(d.GAMES.values()))
        }
        base["family_" + k] = fam
        base["macro_" + k] = mean(fam.values())
    d.require(base == cross["uniform_zero"], "baseline mismatch")
    return dict(
        **d.DEV,
        panel=cross["panel"],
        source=d.digest(Path(__file__)),
        common_subset=True,
        verified_arms=4,
        lanes=len(lanes),
        checkpoints=12,
        uniform_zero=base,
    )


if __name__ == "__main__":
    from .dev_cross_eval import directory
    import sys

    print(d.encode(audit(directory(sys.argv[1], "panel-"))))
