"""Recompute paired endpoints and audit all checkpoint, arena and timing identities."""

from common169 import *
from statistics import fmean, median
from collections import defaultdict
import numpy as np, json, math, re


def read(name):
    return json.loads((D / (name + ".json")).read_text())


def arenas(name):
    rec = read(name)
    lanes = rec["lanes"]
    assert set(lanes) == set(FAMILY)
    parity = [r["parity"] for r in lanes.values()]
    err = max(max(z["max_abs_policy"], z["max_abs_value"]) for z in parity)
    assert err <= 1e-4
    binary = (
        RUN
        / ("buffer_target" if name.startswith("buffer_") else "target")
        / "release/mcts_demo"
    )
    assert digest(binary) == rec["binary"]
    assert rec["model"] == digest(
        (RUN / "fit_0_1691_fixed_1.pt")
        if "wide" in name
        else (PREV / "model_168_1_event.pt")
    )
    report = dict(max_abs=err, checkpoint=rec["model"], binary=rec["binary"], modes={})
    for mode in ["fast"] if "wide" in name else ["classic", "fast"]:
        rows = [v[mode] for v in lanes.values()]

        def total(k):
            return sum(v[k] for v in rows)

        n = total("games")
        lost = total("censored_in_draws")
        win = total("wins_a")
        draw = total("draws") - lost
        scores = win + draw * 0.5
        r = dict(
            games=n,
            wins=win,
            losses=total("losses_a"),
            draws=draw,
            censored=lost,
            possible_score=[scores / n, (scores + lost) / n],
            batch12_median_of_p50_ms=median(
                z["timings"]["12"][mode]["p50_ms"] for z in parity
            ),
            batch1_median_of_p50_ms=median(
                z["timings"]["1"][mode]["p50_ms"] for z in parity
            ),
            fallbacks=total("oversize_fallbacks"),
        )
        for side in "ab":
            v = dict(
                moves=total("moves_" + side),
                mean_ms=total("wall_" + side + "_ms") / total("moves_" + side),
                calls=sum(x["gpu_" + side]["calls"] for x in rows),
                lanes_mean_le8=sum(x["ms_per_move"][side] <= 8 for x in rows),
            )
            if name.startswith("buffer_"):
                moves = [
                    x
                    for row in rows
                    for x in row["move_times169"]
                    if x[3] == (side == "a")
                ]
                assert len(moves) == v["moves"] and math.isclose(
                    sum(x[5] for x in moves) / 1e6, total("wall_" + side + "_ms")
                )
                ns = np.array([x[5] for x in moves])
                alloc = np.array([x[4] * 1000 for x in moves])
                v.update(
                    ms_percentiles_50_95_99=np.percentile(
                        ns / 1e6, [50, 95, 99]
                    ).tolist(),
                    over8=int(sum(ns > 8e6)),
                    over_allocation=int(sum(ns > alloc)),
                    allocation_ms=fmean(alloc) / 1e6,
                )
                assert all(len(row["paired_scores169"]) == 4 for row in rows)
            r[side] = v
        report["modes"][mode] = r
    return report


def main():
    orig, ctrl = read("training"), read("control")
    rows = orig["runs"] + ctrl["runs"]
    assert len(rows) == len({r["file"] for r in rows}) == 24
    assert all(
        digest(RUN / r["file"]) == r["sha256"] and r["initial_gap"] <= 1e-6
        for r in rows
    )
    stats = {}
    for src in ("fixed", "signed"):
        for h, name in enumerate(("mean", "spread", "matched_mean")):
            selected = [r for r in rows if r["moment"] == h and r["source"] == src]
            assert len(selected) == 4

            def reduce(group):
                out = {
                    k: fmean(r[k] for r in group)
                    for k in [
                        "common5",
                        "common4",
                        "ce",
                        "rank",
                        "sensitivity",
                        "train_seconds",
                    ]
                }

                def by_family(row, metric):
                    a = defaultdict(list)
                    for lane, v in row["lanes"].items():
                        if FAMILY[lane] not in ("go", "chess"):
                            assert v[metric] is not None
                            a[FAMILY[lane]].append(v[metric])
                    assert len(a) == 5
                    return {k: fmean(v) for k, v in a.items()}

                by = [by_family(r, "mse") for r in group]
                out["disabled5"] = fmean(
                    fmean(by_family(r, "disabled_mse").values()) for r in group
                )
                out["families"] = {k: fmean(x[k] for x in by) for k in by[0]}
                out["omit"] = {
                    k: fmean(v for f, v in out["families"].items() if k != f)
                    for k in by[0]
                }
                assert abs(fmean(out["families"].values()) - out["common5"]) < 1e-7
                assert abs(out["omit"]["connect4"] - out["common4"]) < 1e-7
                return out

            stats[src + "_" + name] = dict(
                **reduce(selected),
                panels=[
                    reduce([r for r in selected if r["panel"] == p]) for p in (0, 1)
                ],
            )
    # Different architecture/resource contract: record 168 scheduling evidence as reference only.
    previous = read_from_168()
    weights = {}
    for k in ("common5", "common4", "ce"):
        base = stats["fixed_mean"][k]
        u = {a: math.exp((base - v[k]) / (base + v[k])) for a, v in stats.items()}
        weights[k] = {a: v / sum(u.values()) for a, v in u.items()}
    ar = {
        name: arenas(name) for name in ("infer", "wide", "buffer_infer", "buffer_wide")
    }
    assert (RUN / "buffer.done").exists()
    tests = re.findall("test result: .*", (RUN / "buffer_tests.log").read_text())
    assert tests and all("0 failed" in s for s in tests)
    verdict = dict(
        decision="HOLD",
        study="two generations, initialization nested within generation",
        tests=tests,
        aggregate=stats,
        arena=ar,
        planner_only=weights,
        prior_resource_reference=previous,
        output_hashes={
            k.name: digest(k)
            for k in sorted(D.glob("*.json"))
            if k.name
            in (
                "infer.json",
                "buffer_infer.json",
                "buffer_wide.json",
                "wide.json",
                "control.json",
                "training.json",
                "option.json",
                "panels.json",
                "external.json",
                "mutation.json",
                "audit.json",
            )
        },
    )
    (D / "result.json").write_text(
        json.dumps(verdict, indent=2, allow_nan=False) + "\n"
    )
    for k, v in stats.items():
        print(
            k,
            *[
                round(v[r], 6)
                for r in ("common5", "common4", "ce", "sensitivity", "disabled5")
            ],
        )
    for k, v in ar.items():
        for key, r in v["modes"].items():
            print(
                k,
                key,
                v["max_abs"],
                *[r[t] for t in ["wins", "losses", "draws", "censored"]],
                *[
                    (
                        round(r[s]["mean_ms"], 3),
                        r[s].get("over8"),
                        r[s]["moves"],
                        r[s].get("over_allocation"),
                    )
                    for s in "ab"
                ],
            )


def read_from_168():
    return json.loads((DOC168 / "result.json").read_text())["next_panel_proposal_only"]


if __name__ == "__main__":
    main()
