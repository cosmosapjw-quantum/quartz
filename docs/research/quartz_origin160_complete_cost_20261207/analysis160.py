#!/usr/bin/env python3
"""Origin160 analysis (C04-C09): learning curves and selector, package V timing and equal-CPU
decisions, prior temperature, size-quality frontier, regime panel, games.

Estimator: per lane, seeds averaged per root; lanes within family; six families equal.
Uncertainty: 2,000 bootstrap replicates resampling game clusters within each lane, seeded by
SHA-256 of ("origin160:" + tag + lane), so results do not depend on PYTHONHASHSEED.
usage: analysis160.py learning|timing|equalcpu|tau|temptest|frontier|regime|games
"""

import gzip
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
RUN = D.parents[3] / "quartz_origin160_complete_cost_run_20261207"
OUT = RUN / "learning160"
OUT159 = D.parents[3] / "quartz_origin159_compact_search_run_20261207" / "learning159"
B = 2000
DELTA = 0.010
Z95 = 1.6448536269514722
SEEDS = (1595101, 1595103, 1595107)
WIDTHS = (2, 4, 8, 16, 32)
FAM = lambda l: (
    "chess"
    if l.startswith("chess")
    else "gomoku"
    if l.startswith("gomoku") or l == "rapfi15"
    else "go"
    if l.startswith("go")
    else {"tictactoe": "tictactoe", "gravity_connect4": "connect4", "hex5": "hex"}[l]
)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(value, sort_keys=True, indent=1, allow_nan=False) + "\n"
    )


def lanes():
    return sorted(
        p.name for p in (OUT159 / "data").iterdir() if (p / "GEN159.json").exists()
    )


class Boot:
    """Game-cluster bootstrap weights for one lane and one root set."""

    def __init__(self, games, tag):
        games = np.asarray(games)
        ids, cluster = np.unique(games, return_inverse=True)
        rng = np.random.default_rng(
            int.from_bytes(
                hashlib.sha256(("origin160:" + tag).encode()).digest()[:8], "little"
            )
        )
        draws = rng.integers(0, len(ids), size=(B, len(ids)))
        weights = np.zeros((B, len(ids)))
        for b in range(B):
            np.add.at(weights[b], draws[b], 1.0)
        self.w = weights[:, cluster]

    def __call__(self, values):
        values = np.asarray(values, float)
        return float(values.mean()), (self.w * values[None, :]).sum(1) / self.w.sum(1)


def macro(items):
    """items: {lane: (point, boot[B])} -> family-macro value with 95% interval."""
    fam = {}
    for lane, out in items.items():
        fam.setdefault(FAM(lane), []).append(out)
    fp = {f: float(np.mean([o[0] for o in v])) for f, v in fam.items()}
    fb = {f: np.mean([o[1] for o in v], axis=0) for f, v in fam.items()}
    boot = np.mean(list(fb.values()), axis=0)
    return dict(
        value=float(np.mean(list(fp.values()))),
        ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        upper95_one_sided=float(np.percentile(boot, 95)),
        families=fp,
        lanes_used=sum(len(v) for v in fam.values()),
    )


def macro_plain(values):
    fam = {}
    for lane, v in values.items():
        fam.setdefault(FAM(lane), []).append(v)
    return float(np.mean([np.mean(v) for v in fam.values()]))


# ----------------------------------------------------------------------------- C04 learning
def learning():
    rows_out, repro, selector = {}, {}, {}
    for lane in lanes():
        for rows in (512, 1024, 2048, 4096):
            path = OUT / "models" / lane / f"rows{rows}" / "TRAIN160.json"
            if not path.exists():
                continue
            models = read(path)["models"]
            for h in WIDTHS:
                for stop in ("fixed200", "es"):
                    ms = [models[f"w{h}_F_r{rows}_{stop}_s{s}"] for s in SEEDS]
                    rows_out.setdefault((h, rows, stop), {})[lane] = dict(
                        test_loss=float(
                            np.mean([m["metrics"]["test"]["loss"] for m in ms])
                        ),
                        cal_loss=float(
                            np.mean([m["metrics"]["calibration"]["loss"] for m in ms])
                        ),
                        train_loss=float(
                            np.mean([m["metrics"]["train"]["loss"] for m in ms])
                        ),
                        test_top1=float(
                            np.mean(
                                [m["metrics"]["test"]["top1_agreement"] for m in ms]
                            )
                        ),
                        best_epoch=float(np.mean([m["best_epoch"] for m in ms])),
                    )
            if rows == 2048:
                old = read(OUT159 / "models" / lane / "TRAIN159.json")["models"]
                for h in WIDTHS:
                    same = [
                        models[f"w{h}_F_r2048_fixed200_s{s}"]["sha256"]
                        == old[f"w{h}_F_s{s}"]["sha256"]
                        for s in SEEDS
                    ]
                    repro.setdefault(h, []).append(sum(same))
        sel_path = OUT / "selector" / f"{lane}.json"
        if sel_path.exists():
            sel = read(sel_path)
            old = read(OUT159 / "models" / lane / "TRAIN159.json")["models"]
            for h in (8, 32):
                full = {
                    a: float(
                        np.mean(
                            [
                                old[f"w{h}_{k}_s{s}"]["metrics"]["calibration"]["loss"]
                                for s in SEEDS
                            ]
                        )
                    )
                    for a, k in (
                        (0.0, "F"),
                        (0.25, "K025"),
                        (0.5, "K050"),
                        (0.75, "K075"),
                        (1.0, "K100"),
                    )
                }
                argmin = min(full, key=full.get)
                for t in (10, 25):
                    r = sel["results"][f"w{h}_T{t}"]
                    selector.setdefault((h, t), {})[lane] = dict(
                        selected=r["selected"],
                        full_argmin=argmin,
                        agree=r["selected"] == argmin,
                        full_loss_at_selected=full[r["selected"]],
                        full_loss_min=full[argmin],
                    )
            selector.setdefault("gpu", {})[lane] = sel["gpu_wall_seconds"]
    table = {
        f"w{h}_r{rows}_{stop}": dict(
            test_loss=macro_plain({l: v["test_loss"] for l, v in d.items()}),
            cal_loss=macro_plain({l: v["cal_loss"] for l, v in d.items()}),
            train_loss=macro_plain({l: v["train_loss"] for l, v in d.items()}),
            test_top1=macro_plain({l: v["test_top1"] for l, v in d.items()}),
            best_epoch=macro_plain({l: v["best_epoch"] for l, v in d.items()}),
            lanes=len(d),
        )
        for (h, rows, stop), d in sorted(rows_out.items())
    }
    out = dict(
        table=table,
        reproduction_2048_fixed_vs_159={
            f"w{h}": dict(identical_seeds=sum(v), of=3 * len(v))
            for h, v in repro.items()
        },
    )
    pred = {}
    for rows in (2048, 4096):
        k = lambda h, s: table.get(f"w{h}_r{rows}_{s}", {}).get("test_loss")
        if k(32, "es") is not None:
            pred[f"es_gain_r{rows}"] = dict(
                w32=k(32, "fixed200") - k(32, "es"), w2=k(2, "fixed200") - k(2, "es")
            )
    if "w32_r4096_es" in table:
        pred["gap_w32_minus_w2_es"] = {
            r: table[f"w32_r{r}_es"]["test_loss"] - table[f"w2_r{r}_es"]["test_loss"]
            for r in (512, 1024, 2048, 4096)
        }
    out["predictions"] = pred
    if selector:
        gpu = selector.pop("gpu", {})
        sel_out = {}
        for (h, t), d in selector.items():
            sel_out[f"w{h}_T{t}"] = dict(
                agreement=float(np.mean([v["agree"] for v in d.values()])),
                mean_excess_full_loss=float(
                    np.mean(
                        [
                            v["full_loss_at_selected"] - v["full_loss_min"]
                            for v in d.values()
                        ]
                    )
                ),
                selected_counts={
                    str(a): sum(v["selected"] == a for v in d.values())
                    for a in (0.0, 0.25, 0.5, 0.75, 1.0)
                },
                lanes=len(d),
            )
        out["selector"] = sel_out
        out["selector_gpu_wall_seconds"] = float(sum(gpu.values()))
        out["selector_per_lane"] = {f"w{h}_T{t}": d for (h, t), d in selector.items()}
    write(OUT / "analysis" / "LEARNING160.json", out)
    return out


# ----------------------------------------------------------------------------- C06 temperature
def tau():
    taus = (0.8, 1.0, 1.25, 1.6, 2.0)
    per = {}
    for lane in lanes():
        path = OUT / "temperature" / "select" / f"{lane}.npz"
        meta = read(path.with_suffix(".json"))
        a = np.load(path)["regret_typed"][:, :, 0, :]  # (tau, models, roots)
        for w in (2, 8, 32):
            idx = [i for i, m in enumerate(meta["models"]) if m.startswith(f"w{w}_")]
            for t, tv in enumerate(taus):
                per.setdefault((w, tv), {})[lane] = float(a[t, idx, :].mean())
    table = {
        f"w{w}": {str(tv): macro_plain(per[(w, tv)]) for tv in taus} for w in (2, 8, 32)
    }
    tau_hat = {
        str(w): float(min(taus, key=lambda tv: table[f"w{w}"][str(tv)]))
        for w in (2, 8, 32)
    }
    value = dict(
        table_macro_regret_N8_calibration=table,
        tau_hat=tau_hat,
        rule="per width: argmin over tau of the six-family macro typed regret at N = 8 on calibration roots 0-127",
    )
    write(OUT / "temperature" / "TAU160.json", value)
    return value


def temptest():
    chosen = read(OUT / "temperature" / "TAU160.json")["tau_hat"]
    res = {}
    for lane in lanes():
        meta159 = read(OUT159 / "evaluation" / f"{lane}.json")
        arr159 = np.load(OUT159 / "evaluation" / f"{lane}.npz")
        names159 = [m["name"] for m in meta159["models"]]
        budgets159 = meta159["budgets"]
        path = OUT / "temperature" / "test" / f"{lane}.npz"
        new = np.load(path)
        boot = Boot(meta159["games"], "temptest:" + lane)
        for w in (2, 8, 32):
            if float(chosen[str(w)]) == 1.0:
                continue
            for j, n in enumerate((8, 32, 128)):
                diffs = []
                for s in SEEDS:
                    name = f"w{w}_F_s{s}"
                    old = arr159["regret_typed"][
                        names159.index(name), budgets159.index(n), :
                    ]
                    diffs.append(new[f"{name}__regret_typed"][j, :] - old)
                res.setdefault((w, n), {})[lane] = boot(np.mean(diffs, axis=0))
    value = {f"w{w}_N{n}": macro(d) for (w, n), d in sorted(res.items())}
    value = dict(
        tau_hat=chosen,
        regret_difference_tauhat_minus_tau1=value,
        note="tau = 1 is the Origin159 evaluation (same seeds, value-identical executable)",
    )
    write(OUT / "analysis" / "TEMPERATURE160.json", value)
    return value


# ----------------------------------------------------------------------------- C05 timing and equal CPU
def root_boot(values, tag):
    values = np.asarray(values, float)
    rng = np.random.default_rng(
        int.from_bytes(
            hashlib.sha256(("origin160:" + tag).encode()).digest()[:8], "little"
        )
    )
    draws = rng.integers(0, len(values), size=(B, len(values)))
    return float(values.mean()), values[draws].mean(1)


def ratio_macro(items):
    m = macro(items)
    return dict(
        ratio=float(math.exp(m["value"])),
        ci95=[float(math.exp(m["ci95"][0])), float(math.exp(m["ci95"][1]))],
        families={f: float(math.exp(v)) for f, v in m["families"].items()},
        lanes_used=m["lanes_used"],
    )


def timing():
    T = RUN / "timing160" / "timing"
    keys = {}
    per_lane = {}
    for lane in lanes():
        a = np.load(T / f"{lane}.npz")
        for w in (2, 32):
            m = {
                arm: a[f"cpu__{arm}__w{w}"].min(axis=2).astype(float)
                for arm in ("b159", "v_off", "v_on")
            }
            slope = {arm: (v[:, 1] - v[:, 0]) / 96.0 for arm, v in m.items()}
            ok = (slope["v_off"] > 0) & (slope["v_on"] > 0) & (slope["b159"] > 0)
            pairs = {
                "kappa_N128": np.log(m["v_off"][:, 1] / m["v_on"][:, 1]),
                "kappa_N32": np.log(m["v_off"][:, 0] / m["v_on"][:, 0]),
                "kappa_slope": np.log(slope["v_off"][ok] / slope["v_on"][ok]),
                "control_b159_over_v_off_N128": np.log(
                    m["b159"][:, 1] / m["v_off"][:, 1]
                ),
                "b159_over_v_on_N128": np.log(m["b159"][:, 1] / m["v_on"][:, 1]),
            }
            for key, v in pairs.items():
                keys.setdefault((key, w), {})[lane] = root_boot(
                    v, f"timing:{key}:{w}:{lane}"
                )
            per_lane.setdefault(lane, {})[f"w{w}"] = dict(
                cpu_N128_ms={
                    arm: float(np.median(v[:, 1]) / 1e6) for arm, v in m.items()
                },
                us_per_iteration_slope={
                    arm: float(np.median(s[ok]) / 1e3) for arm, s in slope.items()
                },
                roots_positive_slope=int(ok.sum()),
                clock_reads_v_on=int(a[f"reads__v_on__w{w}"].max()),
                load_mean=float(a["load"].mean()),
            )
    out = {f"{key}_w{w}": ratio_macro(d) for (key, w), d in sorted(keys.items())}
    pooled = {}
    for key in (
        "kappa_N128",
        "kappa_N32",
        "kappa_slope",
        "control_b159_over_v_off_N128",
        "b159_over_v_on_N128",
    ):
        pooled[key] = ratio_macro(
            {
                lane: (
                    0.5 * (keys[(key, 2)][lane][0] + keys[(key, 32)][lane][0]),
                    0.5 * (keys[(key, 2)][lane][1] + keys[(key, 32)][lane][1]),
                )
                for lane in lanes()
            }
        )
    value = dict(
        by_width=out,
        widths_pooled=pooled,
        lanes=per_lane,
        prediction_i=dict(
            interval=[1.10, 1.35],
            kappa_N128=pooled["kappa_N128"]["ratio"],
            inside=bool(1.10 <= pooled["kappa_N128"]["ratio"] <= 1.35),
        ),
        estimator="min over 3 interleaved repeats; paired per-root log-ratio; root bootstrap within lane; family macro",
    )
    write(OUT / "analysis" / "TIMING160.json", value)
    return value


def equalcpu():
    E_ = RUN / "timing160" / "equalcpu"
    res, its, stops = {}, {}, {}
    for lane in lanes():
        d = read(E_ / f"{lane}.json")
        recs = d["records"]
        for w in (2, 32):
            for n in (32, 128):
                on = {
                    r["root"]: r
                    for r in recs
                    if r["width"] == w and r["nominal"] == n and r["arm"] == "v_on"
                }
                off = {
                    r["root"]: r
                    for r in recs
                    if r["width"] == w and r["nominal"] == n and r["arm"] == "v_off"
                }
                roots = [k for k in on if k in off]
                boot = Boot([on[k]["game"] for k in roots], f"equalcpu:{w}:{n}:{lane}")
                res.setdefault((w, n), {})[lane] = boot(
                    [on[k]["regret"] - off[k]["regret"] for k in roots]
                )
                its.setdefault((w, n), {})[lane] = (
                    float(np.mean([on[k]["iterations"] for k in roots])),
                    float(np.mean([off[k]["iterations"] for k in roots])),
                )
                for arm, table in (("v_on", on), ("v_off", off)):
                    s = stops.setdefault(arm, dict(queries=0, init_only=0))
                    s["queries"] += len(roots)
                    s["init_only"] += sum(table[k]["iterations"] == 0 for k in roots)
    value = {}
    for (w, n), d in sorted(res.items()):
        it = its[(w, n)]
        value[f"w{w}_N{n}"] = dict(
            regret_on_minus_off=macro(d),
            iterations_on=macro_plain({l: v[0] for l, v in it.items()}),
            iterations_off=macro_plain({l: v[1] for l, v in it.items()}),
            iteration_ratio=macro_plain({l: v[0] / v[1] for l, v in it.items()}),
        )
    out = dict(
        panels=value,
        stops=stops,
        budget_rule="C(N) = median V-off CPU of an N-iteration search (C05 timing panel)",
    )
    write(OUT / "analysis" / "EQUALCPU160.json", out)
    return out


# ----------------------------------------------------------------------------- C07 frontier
def frontier():
    order = (16, 8, 4, 2)
    lane_sel, fam_items, macro_items, val_items = {}, {}, {}, {}
    for lane in lanes():
        for rows in (2048, 4096):
            meta = read(OUT / "frontier" / f"r{rows}" / f"{lane}.json")
            a = np.load(OUT / "frontier" / f"r{rows}" / f"{lane}.npz")
            names = meta["models"]
            bc = Boot(meta["calibration_games"], "frontier:cal:" + lane)
            bt = Boot(meta["test_games"], "frontier:test:" + lane)

            def per_root(split, h, j):
                idx = [names.index(f"w{h}_F_r{rows}_es_s{s}") for s in SEEDS]
                return a[f"{split}__regret_typed"][idx, j, :].mean(0)

            for j, n in enumerate((32, 128)):
                for h in (2, 4, 8, 16):
                    for split, boot in (("cal", bc), ("test", bt)):
                        val = boot(per_root(split, h, j) - per_root(split, 32, j))
                        macro_items.setdefault((rows, n, h, split), {})[lane] = val
        # fixed-sequence selection on calibration roots, rows 4,096, both budgets must certify
        chosen, trail = 32, []
        for h in order:
            ok = all(
                np.percentile(macro_items[(4096, n, h, "cal")][lane][1], 95) <= DELTA
                for n in (32, 128)
            )
            trail.append(dict(width=h, certified=bool(ok)))
            if not ok:
                break
            chosen = h
        valid = chosen == 32 or all(
            np.percentile(macro_items[(4096, n, chosen, "test")][lane][1], 95) <= DELTA
            for n in (32, 128)
        )
        lane_sel[lane] = dict(selected=chosen, sequence=trail, validated=bool(valid))
    # per-family selection: family-mean bootstrap
    fam_sel = {}
    for fam in sorted({FAM(l) for l in lanes()}):
        members = [l for l in lanes() if FAM(l) == fam]
        chosen, trail = 32, []
        for h in order:
            ok = True
            for n in (32, 128):
                boots = np.mean(
                    [macro_items[(4096, n, h, "cal")][l][1] for l in members], axis=0
                )
                ok &= bool(np.percentile(boots, 95) <= DELTA)
            trail.append(dict(width=h, certified=bool(ok)))
            if not ok:
                break
            chosen = h
        valid = chosen == 32 or all(
            np.percentile(
                np.mean(
                    [macro_items[(4096, n, chosen, "test")][l][1] for l in members],
                    axis=0,
                ),
                95,
            )
            <= DELTA
            for n in (32, 128)
        )
        fam_sel[fam] = dict(
            selected=chosen, sequence=trail, validated=bool(valid), lanes=members
        )
    tables = {
        f"r{rows}_N{n}_w{h}_{split}": macro(d)
        for (rows, n, h, split), d in sorted(macro_items.items())
    }
    smaller = [l for l, v in lane_sel.items() if v["selected"] < 32]
    value = dict(
        per_lane=lane_sel,
        per_family=fam_sel,
        macro_delta_vs_w32=tables,
        delta=DELTA,
        order=list(order),
        validation_pass_share_lanes=float(
            np.mean([lane_sel[l]["validated"] for l in smaller])
        )
        if smaller
        else None,
        lanes_selecting_smaller=len(smaller),
        selected_width={l: v["selected"] for l, v in lane_sel.items()},
        selected_width_counts={
            str(h): sum(v["selected"] == h for v in lane_sel.values())
            for h in (2, 4, 8, 16, 32)
        },
    )
    write(OUT / "frontier" / "FRONTIER160.json", value)
    return value


# ----------------------------------------------------------------------------- C08 regime
def regime():
    pooled, lanes_out = {}, {}
    for lane in lanes():
        d = read(RUN / "regime160" / f"{lane}.json")
        for model, m in d["models"].items():
            for r in m["records"]:
                p = pooled.setdefault(
                    (model, r["target"]),
                    dict(queries=0, reach=0, init_only=0, over=[], its=[], reads=[]),
                )
                p["queries"] += 1
                p["reach"] += r["iterations"] >= r["target"] / 2
                p["init_only"] += r["iterations"] == 0
                p["over"].append(r["cpu_ns"] / r["budget_ns"])
                p["its"].append(r["iterations"])
                p["reads"].append(r["reads"] or 0)
            lanes_out.setdefault(lane, {})[model] = dict(
                jitter_q90=m["jitter_q90"],
                c0_q99_ms=m["c0_q99_ns"] / 1e6,
                c_it_q99_us=m["c_it_q99_ns"] / 1e3,
                budgets_ms={k: v / 1e6 for k, v in m["budgets_ns"].items()},
            )
    summary = {}
    for (model, n), p in sorted(pooled.items()):
        over = np.asarray(p["over"])
        summary[f"{model}_N{n}"] = dict(
            queries=p["queries"],
            reach_half_share=p["reach"] / p["queries"],
            init_only=p["init_only"],
            pass_=bool(p["reach"] / p["queries"] >= 0.95 and p["init_only"] == 0),
            cpu_over_budget=dict(
                median=float(np.median(over)),
                p90=float(np.percentile(over, 90)),
                p99=float(np.percentile(over, 99)),
                max=float(over.max()),
            ),
            iterations_quantiles={
                q: float(np.percentile(p["its"], q)) for q in (1, 5, 50, 95)
            },
            clock_reads_median=float(np.median(p["reads"])),
        )
    value = dict(
        summary=summary,
        lanes=lanes_out,
        all_pass=all(v["pass_"] for v in summary.values()),
        init_only_total=sum(v["init_only"] for v in summary.values()),
        jitter_q90_macro=macro_plain(
            {
                l: np.mean([v["jitter_q90"] for v in m.values()])
                for l, m in lanes_out.items()
            }
        ),
    )
    write(OUT / "analysis" / "REGIME160.json", value)
    return value


# ----------------------------------------------------------------------------- C09 games
def games():
    by = {}
    for f in sorted((RUN / "games160").glob("*.json.gz")):
        with gzip.open(f, "rt") as s:
            v = json.load(s)
        for r in v["records"]:
            by.setdefault(r["matchup"], {}).setdefault(v["lane"], []).append(r)
    result = {}
    for key, lanes_ in by.items():
        items, counts = {}, dict(games=0, completed=0, censored=0, void=0)
        cpu_ratio = []
        for lane, recs in lanes_.items():
            counts["games"] += len(recs)
            done = [r for r in recs if r["status"] == "completed"]
            counts["completed"] += len(done)
            counts["censored"] += sum(r["status"] == "censored" for r in recs)
            counts["void"] += sum(r["status"] == "void" for r in recs)
            cpu_ratio.append(
                np.sum([r["iterations"]["candidate"] for r in recs])
                / max(1, np.sum([r["iterations"]["baseline"] for r in recs]))
            )
            if not done:
                continue
            clusters = [f"{r['seed']}:{r['opening']}" for r in done]
            items[lane] = Boot(clusters, f"games:{key}:{lane}")(
                [(1 + r["candidate_outcome"]) / 2 for r in done]
            )
        m = macro(items)
        result[key] = dict(
            score=m["value"],
            ci95=m["ci95"],
            families=m["families"],
            **counts,
            strength_margin_met=bool(m["ci95"][0] >= 0.45),
            candidate_over_baseline_iterations_median_lane=float(np.median(cpu_ratio)),
        )
    write(OUT / "analysis" / "GAMES160.json", result)
    return result


if __name__ == "__main__":
    command = sys.argv[1]
    result = globals()[command]()
    print(command.upper() + "160", json.dumps(result)[:4000], flush=True)
