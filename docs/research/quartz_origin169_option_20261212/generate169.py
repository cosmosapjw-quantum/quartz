"""Independent CPU panels on the locked parent. No cross-source or post-hoc label imputation."""

from common169 import *
import subprocess, json, gzip, time
from concurrent.futures import ThreadPoolExecutor

BASE = RUN / "baseline"


def run(task):
    lane, panel, mode = task
    seed = 16900000 + 10000 * panel + 100 * list(FAMILY).index(lane)
    if mode == "options":
        path = RUN / f"options_{lane}.jsonl.gz"
        args = ["counterfactual", lane, 256, seed + 97]
    else:
        path = RUN / f"p{panel}_{lane}_{mode}.jsonl.gz"
        signed = mode in ("signed", "tsign")
        n = 8 if mode.startswith("t") else 16
        obs = (
            OLD / "exp_b_observers166" / f"obs_lofgo_no_{FAMILY[lane]}_plastic_ctm.bin"
        )
        args = [
            "selfplay_data",
            lane,
            n,
            seed + dict(fixed=0, signed=0, tfix=1, tsign=2)[mode],
            "signed_switch" if signed else "fixed",
            "plastic_ctm" if signed else "stat",
            obs if signed else "none",
            "none",
            2000,
        ]
    t = time.monotonic()
    data = subprocess.check_output([BASE, "--coevol166", *map(str, args)], timeout=480)
    elapsed = time.monotonic() - t
    rows = [json.loads(l) for l in data.splitlines()]
    assert all(x["lane"] == lane for x in rows)
    if mode == "options":
        assert len(rows) == 256 and all(len(r["steps"]) == 4 for r in rows)
        stats = dict(flips=sum(s["flipped"] for x in rows for s in x["steps"]))
    else:
        assert len({x["game_id"] for x in rows}) == n
        stats = dict(
            games=n,
            finished=len({x["game_id"] for x in rows if x["finished"]}),
            observer=digest(obs) if signed else None,
        )
    path.write_bytes(gzip.compress(data, mtime=0))
    print(path.name, len(rows), flush=True)
    return dict(
        path=path.name,
        rows=len(rows),
        seed=args[3],
        seconds=elapsed,
        sha256=digest(path),
        **stats,
    )


if __name__ == "__main__":
    assert (
        digest(BASE)
        == "1477f501a011238e8eb95139b5eb377ffc5d2dc228cf976d0ef5829c036c095d"
    )
    jobs = [
        (l, p, s)
        for p in range(2)
        for l in FAMILY
        for s in ("fixed", "signed", "tfix", "tsign")
    ]
    jobs += [(l, 2, "options") for l in FAMILY]
    with ThreadPoolExecutor(6) as pool:
        out = list(pool.map(run, jobs))
    (D / "panels.json").write_text(
        json.dumps(dict(parent=digest(BASE), jobs=out), indent=2) + "\n"
    )
