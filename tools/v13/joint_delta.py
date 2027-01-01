"""Exact decomposition of action gains, fallback noise and schedule effects."""

import json
import gzip
from pathlib import Path
from . import joint_follow as f, joint_panel as p, joint_wall as w
from .dev_replay import DEV, digest, require


def split(base, proof, y):
    require(
        base["i"] == proof["i"]
        and base["phase"] == proof["phase"]
        and base["seed"] == proof["seed"]
        and base["j"] == proof["j"],
        "alignment",
    )
    group = "same_path"
    if proof["call"] is None:
        group = (
            "loss"
            if all(z[2] == -1 for z in proof["proof"]["bounds"])
            else "other_proven"
        )
    a, b = base["action"], proof["action"]
    deadline = base["j"] * 4_000_000 + 8_000_000
    delta = y[b] - y[a]
    schedule = y[a] * (base["finish"] > deadline) - y[b] * (proof["finish"] > deadline)
    return group, dict(
        n=1,
        switched=int(a != b),
        gain=int(delta > 0),
        loss=int(delta < 0),
        action=delta,
        timing=schedule,
        net=delta + schedule,
    )


def main():
    manifest = json.loads((p.REPORT / "FOLLOW.json").read_text())
    r = dict(
        **DEV,
        source=digest(Path(__file__)),
        score=digest(p.REPORT / "SCORE.json"),
        rows={},
    )
    score = json.loads((p.REPORT / "SCORE.json").read_text())
    for tag, table in zip(w.PANELS, [p.old.load(), p.load()], strict=True):
        for model in p.MODELS:
            for lane, cases in table.items():
                name = f"{tag}-{model}-{lane}.jsonl.gz"
                path = p.ROOT / "follow/run" / name
                require(digest(path) == manifest["files"][name]["raw"], "play")
                vals = [{} for _ in cases]
                with gzip.open(path, "rt") as src:
                    for g in map(json.loads, src):
                        x = cases[g["i"]]
                        vals[x["i"]][g["first"]] = (1 + x["player"] * g["winner"]) / 2
                raw = f.trace(tag, model, lane)
                for h in (0, 1):
                    case = f"{tag}-{model}-{h}"
                    out = r["rows"].setdefault(case, {}).setdefault(lane, {})
                    for t in ("pace", "proof4"):
                        require(
                            sum(row["phase"] == h and row["arm"] == t for row in raw)
                            == 96,
                            "support",
                        )
                    data = [
                        [row for row in raw if row["phase"] == h and row["arm"] == t]
                        for t in ("pace", "proof4")
                    ]
                    for a, b in zip(*data, strict=True):
                        key, z = split(a, b, vals[a["i"]])
                        group = out.setdefault(key, {})
                        for k, v in z.items():
                            group[k] = group.get(k, 0) + v
                    ledger = score["cases"][case]["lanes"][lane]
                    for x, y in (("net", "timely_score"), ("action", "score")):
                        require(
                            sum(z[x] for z in out.values())
                            == ledger["proof4"][y] - ledger["pace"][y],
                            "decomposition",
                        )
    (p.ROOT / "score/DELTA.json").write_text(json.dumps(r, indent=2) + "\n")


if __name__ == "__main__":
    main()
