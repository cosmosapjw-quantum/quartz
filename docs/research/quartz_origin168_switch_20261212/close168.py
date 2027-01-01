"""Independent aggregations, checkpoint IDs, and resource-specific proposal updates."""

from generate168 import *
from statistics import fmean
import math
from collections import defaultdict


def read(name):
    return json.loads((D / (name + ".json")).read_text())


def summary(rows):
    out = {}
    for field in ("mse", "ce", "matched_mse", "rank", "seconds"):
        out[field] = fmean(r[field] for r in rows)
    out["mse_excluding_c4"] = fmean(
        (5 * r["matched_mse"] - r["lanes"]["gravity_connect4"]["mse"]) / 4 for r in rows
    )
    return out


def main():
    groups = defaultdict(list)
    checkpoints = {}
    for kind, pre in [
        ("training", ""),
        ("paired_training", "paired_"),
        ("split", "split_"),
    ]:
        data = read(kind)
        for r in data["runs"]:
            name = (
                pre
                + (
                    f"model_{r['seed']}_{int(r['reflected'])}_{r['source']}"
                    if kind != "split"
                    else str(r["seed"])
                )
                + ".pt"
            )
            assert digest(RUN / name) == r["sha256"]
            checkpoints[name] = r["sha256"]
            for field in ("mse", "matched_mse", "ce", "rank"):
                vals = defaultdict(list)
                for lane, row in r["lanes"].items():
                    if row[field] is not None:
                        vals[FAMILY[lane]].append(row[field])
                assert math.isclose(
                    fmean(map(fmean, vals.values())), r[field], abs_tol=1e-10
                )
            if kind != "training":
                groups[r.get("source", "split")].append(r)
    assert len(checkpoints) == 21 and all(len(t) == 3 for t in groups.values())
    m = {k: summary(v) for k, v in groups.items()}
    # Matched training panel only. Different units, different scheduling distributions.
    weights = {}
    for field in ("mse", "ce"):
        base = m["fixed"][field]
        w = {k: math.exp((base - a[field]) / (base + a[field])) for k, a in m.items()}
        weights[field] = {k: t / sum(w.values()) for k, t in w.items()}
    f, s = m["fixed"], m["signed"]
    reduction = f["mse"] - s["mse"]
    fraction = 1 - 0.8 * (f["mse_excluding_c4"] - s["mse_excluding_c4"]) / reduction
    arena = list(read("arena")["lanes"].values())

    def total(k):
        return sum(r[k] for r in arena)

    assert len(arena) == 9 and total("games") == 36
    agg = dict(
        wins=total("wins_a"),
        losses=total("losses_a"),
        censored=total("censored_in_draws"),
        draws=total("draws") - total("censored_in_draws"),
    )
    for k in "ab":
        agg[k] = dict(
            ms_per_move=total("wall_" + k + "_ms") / total("moves_" + k),
            ipc_fraction=sum(r["gpu_" + k]["wall_ms"] for r in arena)
            / total("wall_" + k + "_ms"),
        )
    report = dict(
        checkpoints=checkpoints,
        balanced=m,
        C4_fraction_of_signed_mse_drop=fraction,
        next_panel_proposal_only=weights,
        arena=agg,
        status="HOLD",
    )
    print(m, weights, agg, fraction)
    (D / "result.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
