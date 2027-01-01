"""Post hoc diagnostic. Restore both fits onto the identical primary evaluation panel."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

from .dev_learning import (
    A,
    B,
    BASE,
    DEV,
    INIT_SEEDS,
    ReaderV13,
    digest,
    evaluation_batch,
    fingerprint,
    lease,
    predictive_metrics,
    prepare,
    require,
)


def directory(name, prefix):
    path = BASE / name
    require(
        path.parent == BASE and path.resolve() == path and path.name.startswith(prefix),
        "dev path",
    )
    return path


def main():
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel")
    p.add_argument("primary")
    p.add_argument("sensitivity")
    args = p.parse_args()
    panel = directory(args.panel, "panel-")
    folders = dict(
        primary=directory(args.primary, "fit-"),
        sensitivity=directory(args.sensitivity, "fit-"),
    )
    train, test, audit = prepare(panel, False)
    del train
    inputs = {lane: fingerprint(rows) for lane, rows in test.items()}
    payload = dict(
        **DEV,
        source=digest(Path(__file__)),
        evaluation_sha256=inputs,
        panel=digest(panel / "panel.json"),
        rows=sum(map(len, test.values())),
        checkpoint_results={},
        comparison={},
    )
    with lease():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        ev = {lane: evaluation_batch(rows) for lane, rows in test.items()}
        for role, folder in folders.items():
            record = json.loads((folder / "learning.json").read_text())
            require(
                all(record[k] == v for k, v in DEV.items())
                and record["panel_sha256"] == payload["panel"]
                and record.get("sensitivity", False) == (role == "sensitivity"),
                "invalid experiment",
            )
            if role == "primary":
                require(
                    record["audit"] == audit
                    and all(inputs[l] == x["eval_sha256"] for l, x in audit.items()),
                    "common panel changed",
                )
            expected = {(s, a) for s in INIT_SEEDS for a in (A, B)}
            results = []
            for rec in record["fits"]:
                seed, arm = rec["seed"], rec["arm"]
                expected.remove((seed, arm))
                path = folder / f"{arm}-{seed}.pt"
                require(
                    rec["verified_reload"] and digest(path) == rec["ckpt_sha256"],
                    "wrong checkpoint",
                )
                saved = torch.load(path, weights_only=True, map_location="cpu")
                require(
                    saved["cfg"]["seed"] == seed and saved["cfg"]["teacher_free"],
                    "configuration",
                )
                net = ReaderV13(mode="matched_mean", use_se=True, use_transformer=True)
                net.load_state_dict(saved["model_state_dict"], strict=True)
                metrics = predictive_metrics(net.cuda(), ev)
                if role == "primary":
                    for lane, current in metrics["lanes"].items():
                        for k in ("ce", "mse"):
                            require(
                                abs(current[k] - rec["metrics"]["lanes"][lane][k])
                                <= 1e-6,
                                "primary metric replay failed",
                            )
                results.append(
                    dict(
                        seed=seed,
                        arm=arm,
                        steps=rec["steps"],
                        train_rows=record["rows_per_fit"],
                        sha256=rec["ckpt_sha256"],
                        metrics=metrics,
                    )
                )
                del net
            require(
                not expected and len({x["steps"] for x in results}) == 1,
                "missing fit or unequal work",
            )
            payload["checkpoint_results"][role] = results
            summary = {}
            for key in ("macro_mse", "macro_ce"):
                vals = {(r["seed"], r["arm"]): r["metrics"][key] for r in results}
                diff = [vals[s, A] - vals[s, B] for s in INIT_SEEDS]
                summary[key] = dict(
                    means={a: mean(vals[s, a] for s in INIT_SEEDS) for a in [A, B]},
                    paired_deltas=diff,
                    delta=mean(diff),
                )
            payload["comparison"][role] = summary
    print(payload["comparison"])
    with (BASE / "cross.json").open("x") as f:
        json.dump(payload, f, allow_nan=False, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
