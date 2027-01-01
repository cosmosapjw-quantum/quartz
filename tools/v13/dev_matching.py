"""Post hoc composition control at identical lane budgets and primary holdout."""

import json
import tempfile
from pathlib import Path
from statistics import mean
from . import dev_replay as d

DOC = Path(__file__).resolve().parents[2] / "docs/research/quartz-v13-dev-20261230"


def thin(rows, n):
    """One deterministic midpoint in each equal-length stratum of the paired list."""
    d.require(0 < n <= len(rows), "unavailable training rows")
    return [rows[((2 * i + 1) * len(rows)) // (2 * n)] for i in range(n)]


def main():
    from . import dev_learning as l
    from .dev_cross_eval import directory
    import sys
    import torch

    panel = directory(sys.argv[1], "panel-")
    out = d.OUT / "p01/match"
    d.require(out.resolve() == out, "unexpected target")
    out.mkdir(exist_ok=True, parents=True)
    dst = Path(tempfile.mkdtemp(dir=out))
    primary = json.loads((DOC / "learning.json").read_text())
    sensitivity = json.loads((DOC / "sensitivity.json").read_text())
    d.require(
        primary["panel_sha256"]
        == sensitivity["panel_sha256"]
        == d.digest(panel / "panel.json"),
        "panel changed",
    )
    _, common, old = l.prepare(panel, False)
    source, _, masked = l.prepare(panel, True)
    d.require(primary["audit"] == old and sensitivity["audit"] == masked, "panel drift")
    selection = {}
    for lane, a in old.items():
        goal = a["rows_per_fit"]
        arms = [thin(source[k][lane], goal) for k in l.SOURCES]
        d.require(
            [r["game_id"] for r in arms[0]] == [r["game_id"] for r in arms[1]],
            "unpaired games",
        )
        hashes = {k: d.fingerprint(rows) for k, rows in zip(l.SOURCES, arms)}
        if goal == masked[lane]["rows_per_fit"]:
            d.require(
                hashes == a["train_sha256"], "unexpected change outside affected lane"
            )
        for k, rows in zip(l.SOURCES, arms):
            l.Exclusion(lane, common[lane]).batch(rows, lambda x: None)
            source[k][lane] = rows
        selection[lane] = dict(
            rows=goal,
            games=len({r["game_id"] for r in arms[0]}),
            train_sha256=hashes,
            eval_sha256=d.fingerprint(common[lane]),
        )
    rec = dict(
        **d.DEV,
        status="INCOMPLETE",
        source=d.digest(Path(__file__)),
        fit_source=d.digest(Path(l.__file__)),
        selection=selection,
        panel=primary["panel_sha256"],
        fits=[],
        train_rows=primary["rows_per_fit"],
        eval_rows=sum(map(len, common.values())),
    )
    (dst / "design.json").write_text(d.encode(rec))
    with d.lease():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        rec["gpu"] = torch.cuda.get_device_name()
        ev = {k: l.evaluation_batch(v) for k, v in common.items()}
        train = {
            a: {k: l.build_batch(v) for k, v in groups.items()}
            for a, groups in source.items()
        }
        for seed in l.INIT_SEEDS:
            for arm in l.SOURCES:
                path = dst / f"{arm}-{seed}.pt"
                x = l.fit_masked(
                    train[arm],
                    ev,
                    mode="matched_mean",
                    use_se=True,
                    use_transformer=True,
                    seed=seed,
                    batch_order_seed=seed,
                    save_path=path,
                )
                d.require(
                    d.digest(path) == x["ckpt_sha256"]
                    and all(r["steps"] == x["steps"] for r in primary["fits"]),
                    "optimizer schedule or file drift",
                )
                net = l.ReaderV13(
                    mode="matched_mean", use_se=True, use_transformer=True
                )
                net.load_state_dict(
                    torch.load(path, map_location="cpu", weights_only=True)[
                        "model_state_dict"
                    ]
                )
                check = l.predictive_metrics(net.cuda(), ev)
                del net
                d.require(
                    all(
                        abs(x["metrics"][m] - check[m]) <= 1e-6
                        for m in ("macro_mse", "macro_ce")
                    ),
                    "reload mismatch",
                )
                x.update(arm=arm, verified_reload=True)
                rec["fits"].append(x)
                print(
                    seed,
                    arm,
                    x["steps"],
                    check["macro_mse"],
                    check["macro_ce"],
                    flush=True,
                )
                (dst / "partial.json").write_text(d.encode(rec))
    rec["comparison"] = {}
    for m in ("macro_mse", "macro_ce"):
        vals = {(r["seed"], r["arm"]): r["metrics"][m] for r in rec["fits"]}
        dif = [vals[s, d.A] - vals[s, d.B] for s in l.INIT_SEEDS]
        rec["comparison"][m] = dict(
            means={a: mean(vals[s, a] for s in l.INIT_SEEDS) for a in l.SOURCES},
            paired_deltas=dif,
            delta=mean(dif),
        )
    rec["status"] = "POSTHOC_ONLY"
    print(rec["comparison"])
    (dst / "matched.json").write_text(json.dumps(rec, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
