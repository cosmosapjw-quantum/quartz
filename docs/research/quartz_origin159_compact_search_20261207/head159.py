#!/usr/bin/env python3
"""Origin159 native head experiment on the 69 Origin158 fixed-feature inputs.

Phases:
  equiv     dense versus union layout at 96 updates for every arm: byte-identical weights;
            Origin158 regression (head159 dense == stored Origin158 weights for shared arms);
            cv_credit1 trace invariants S(t) >= -(n-b), S(T) > 0.
  budgets   inherited CPU rule: max(0.02, median of three dense uniform4 fixed-96 whole-child CPU)
  fixed     timing panel, fixed 96 updates, 3 counterbalanced windows
  cpu       timing panel, requested CPU = budget, update cap 4096
  analyze   paired family-macro CPU saving and test-CE gain versus uniform4 (dense and union)
"""

import gzip
import hashlib
import json
import os
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
RUN = D.parents[3] / "quartz_origin159_compact_search_run_20261207"
RUN158 = D.parents[3] / "quartz_origin158_variance_reuse_run_20261206"
OUT = RUN / "head159"
BINARY = RUN / "native159/head159"
INPUTS = RUN158 / "head158/INPUTS158.json"
ARMS = ("uniform1", "uniform4", "cv_adaptive1", "cv_damped1", "cv_credit1")
LAYOUTS = ("dense", "union")
UPDATES, CAP, WINDOWS = 96, 4096, 3


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(value, sort_keys=True, indent=1) + "\n")
    os.replace(tmp, path)


def read(path):
    return json.loads(Path(path).read_text())


def inputs():
    rows = read(INPUTS)["inputs"]
    for row in rows:
        assert sha(row["binary_input"]["path"]) == row["binary_input"]["sha256"]
    return rows


def children_cpu():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime


def invoke(item, arm, layout, updates, budget, prefix):
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(BINARY),
        item["binary_input"]["path"],
        arm,
        str(updates),
        format(budget, ".17g"),
        str(prefix),
        "--" + layout,
    ]
    c0, w0 = children_cpu(), time.perf_counter()
    result = subprocess.run(command, capture_output=True, timeout=300)
    cpu, wall = children_cpu() - c0, time.perf_counter() - w0
    if result.returncode:
        raise RuntimeError(
            f"native head failed {prefix}: {result.stderr.decode()[-500:]}"
        )
    summary = read(str(prefix) + ".summary.json")
    return dict(
        command=command,
        whole_child_cpu_seconds=cpu,
        whole_child_wall_seconds=wall,
        native=summary,
        weights_sha256=sha(str(prefix) + ".weights.bin"),
    )


def trace_invariants(prefix, n, b=4):
    lines = Path(str(prefix) + ".trace.jsonl").read_text().splitlines()
    steps = [json.loads(x) for x in lines[1:]]
    credits = [s["credit_after"] for s in steps]
    granted = [
        s["t"] for s in steps if s["refresh"] != "none" and s["refresh"] != "denied"
    ]
    return dict(
        min_credit=min(credits),
        final_credit=credits[-1],
        bound=-(n - b),
        ok=min(credits) >= -(n - b) and credits[-1] > 0,
        refresh_steps=granted,
        denied=sum(s["gate"] == "denied" for s in steps),
    )


def seal(path):
    path = Path(path)
    raw = path.read_bytes()
    target = path.with_name(path.name + ".gz")
    with (
        open(target, "wb") as f,
        gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as g,
    ):
        g.write(raw)
    path.unlink()
    return dict(raw_sha256=hashlib.sha256(raw).hexdigest(), gz_sha256=sha(target))


def equiv():
    out = OUT / "equiv"
    results, regression = [], []
    receipts158 = {}
    for path in (RUN158 / "head158/runs/fixed/0").rglob("*.receipt.json"):
        r = read(path)
        receipts158[(r["cell"]["input_key"], r["cell"]["arm"])] = r["weights"]["sha256"]
    for item in inputs():
        n = None
        for arm in ARMS:
            digests = {}
            for layout in LAYOUTS:
                prefix = out / item["key"] / f"{arm}.{layout}"
                rec = invoke(item, arm, layout, UPDATES, 0.0, prefix)
                n = rec["native"]["n"]
                digests[layout] = rec["weights_sha256"]
                if arm == "cv_credit1":
                    inv = trace_invariants(prefix, n)
                    results.append(
                        dict(key=item["key"], arm=arm, layout=layout, invariants=inv)
                    )
                seal(str(prefix) + ".trace.jsonl")
            results.append(
                dict(
                    key=item["key"],
                    arm=arm,
                    dense=digests["dense"],
                    union=digests["union"],
                    identical=digests["dense"] == digests["union"],
                )
            )
            if (item["key"], arm) in receipts158:
                regression.append(
                    dict(
                        key=item["key"],
                        arm=arm,
                        origin158=receipts158[(item["key"], arm)],
                        head159_dense=digests["dense"],
                        identical=receipts158[(item["key"], arm)] == digests["dense"],
                    )
                )
    pairs = [r for r in results if "identical" in r]
    inv = [r for r in results if "invariants" in r]
    value = dict(
        schema="origin159_head_equivalence/v1",
        binary=dict(path=str(BINARY), sha256=sha(BINARY)),
        inputs=sha(INPUTS),
        pairs=len(pairs),
        identical_pairs=sum(r["identical"] for r in pairs),
        regression_pairs=len(regression),
        regression_identical=sum(r["identical"] for r in regression),
        credit_traces=len(inv),
        credit_invariants_ok=sum(r["invariants"]["ok"] for r in inv),
        results=results,
        regression=regression,
    )
    write(OUT / "EQUIVALENCE159.json", value)
    print(
        "HEAD_EQUIV159",
        value["identical_pairs"],
        "/",
        value["pairs"],
        "regression",
        value["regression_identical"],
        "/",
        value["regression_pairs"],
        "credit",
        value["credit_invariants_ok"],
        "/",
        value["credit_traces"],
        flush=True,
    )


def schedule(items, mode):
    cells = []
    arms = [(a, l) for a in ARMS for l in LAYOUTS]
    for window in range(WINDOWS):
        offset = window * 23 % len(items)
        order = items[offset:] + items[:offset]
        for index, item in enumerate(order):
            shift = (index + window) % len(arms)
            ao = arms[shift:] + arms[:shift]
            if window % 2:
                ao = list(reversed(ao))
            for arm, layout in ao:
                cells.append(
                    dict(
                        mode=mode,
                        window=window,
                        key=item["key"],
                        arm=arm,
                        layout=layout,
                    )
                )
    return cells


def budgets():
    target = OUT / "CPU_BUDGETS159.json"
    if target.exists():
        return read(target)
    obs = {}
    for rep in range(3):
        for item in inputs():
            rec = invoke(
                item,
                "uniform4",
                "dense",
                UPDATES,
                0.0,
                OUT / "budget_runs" / str(rep) / item["key"],
            )
            obs.setdefault(item["key"], []).append(rec["whole_child_cpu_seconds"])
    value = dict(
        schema="origin159_head_cpu_budgets/v1",
        rule="max(0.02, median of three dense uniform4 fixed-96 whole-child CPU)",
        observations=obs,
        budgets={k: max(0.02, statistics.median(v)) for k, v in obs.items()},
    )
    write(target, value)
    return value


def panel(mode):
    items = {i["key"]: i for i in inputs()}
    bud = budgets()["budgets"] if mode == "cpu" else None
    cells = schedule(list(items.values()), mode)
    receipts = []
    cost0 = children_cpu()
    for cell in cells:
        item = items[cell["key"]]
        prefix = (
            OUT
            / "runs"
            / mode
            / str(cell["window"])
            / cell["key"]
            / f"{cell['arm']}.{cell['layout']}"
        )
        rec = invoke(
            item,
            cell["arm"],
            cell["layout"],
            UPDATES if mode == "fixed" else CAP,
            0.0 if mode == "fixed" else bud[cell["key"]],
            prefix,
        )
        seal(str(prefix) + ".trace.jsonl")
        receipts.append(
            dict(
                cell=cell,
                **{
                    k: rec[k]
                    for k in (
                        "whole_child_cpu_seconds",
                        "whole_child_wall_seconds",
                        "weights_sha256",
                        "native",
                    )
                },
                weights=str(prefix) + ".weights.bin",
            )
        )
    write(
        OUT / f"{mode.upper()}_PANEL159.json",
        dict(
            schema="origin159_head_panel/v1",
            mode=mode,
            cells=len(cells),
            binary=sha(BINARY),
            receipts=receipts,
            whole_panel_child_cpu_seconds=children_cpu() - cost0,
        ),
    )
    print("HEAD_PANEL159", mode, len(cells), flush=True)


def loss(h, q, mask, w):
    logits = h @ w.T
    mx = np.max(np.where(mask, logits, -np.inf), axis=1)
    logz = mx + np.log(
        np.sum(
            np.where(mask, np.exp(np.where(mask, logits - mx[:, None], -np.inf)), 0),
            axis=1,
        )
    )
    rows = q.sum(1) * logz - np.sum(q * logits, axis=1)
    return float(rows.mean())


def family_macro(rows, field, reps=2000):
    """Windows averaged per input, inputs (seeds) per lane, lanes per family, families equal.
    Interval: inputs resampled with replacement inside each lane (2,000 replicates)."""
    per_input = {}
    for r in rows:
        per_input.setdefault((r["family"], r["lane"], r["key"]), []).append(r[field])
    lanes = {}
    for (family, lane, key), values in per_input.items():
        lanes.setdefault((family, lane), []).append(float(np.mean(values)))
    fam = {}
    for (family, lane), values in lanes.items():
        fam.setdefault(family, []).append(float(np.mean(values)))
    means = {k: float(np.mean(v)) for k, v in sorted(fam.items())}
    rng = np.random.default_rng(1595777)
    boot = np.zeros(reps)
    for b in range(reps):
        fb = {}
        for (family, lane), values in lanes.items():
            v = np.asarray(values)
            fb.setdefault(family, []).append(
                float(v[rng.integers(0, len(v), len(v))].mean())
            )
        boot[b] = np.mean([np.mean(x) for x in fb.values()])
    return dict(
        value=float(np.mean(list(means.values()))),
        families=means,
        ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
    )


def analyze():
    items = {i["key"]: i for i in inputs()}
    arrays = {
        k: dict(np.load(v["npz"]["path"], allow_pickle=False)) for k, v in items.items()
    }
    out = {}
    for mode in ("fixed", "cpu"):
        panel_rows = read(OUT / f"{mode.upper()}_PANEL159.json")["receipts"]
        lookup = {}
        for r in panel_rows:
            c = r["cell"]
            data = arrays[c["key"]]
            w = np.fromfile(r["weights"], dtype="<f8").reshape(data["W0"].shape)
            r["test_ce"] = loss(data["H_test"], data["Q_test"], data["mask_test"], w)
            lookup[(c["window"], c["key"], c["arm"], c["layout"])] = r
        comparisons = []
        for layout in LAYOUTS:
            for arm in ARMS:
                for base_layout, base_arm in (
                    ("dense", "uniform4"),
                    (layout, "uniform4"),
                    (layout, "uniform1"),
                ):
                    if (arm, layout) == (base_arm, base_layout):
                        continue
                    rows = []
                    for key, item in items.items():
                        for window in range(WINDOWS):
                            a, b = (
                                lookup[(window, key, arm, layout)],
                                lookup[(window, key, base_arm, base_layout)],
                            )
                            rows.append(
                                dict(
                                    key=key,
                                    lane=item["lane"],
                                    family=item["family"],
                                    window=window,
                                    cpu_saving=1
                                    - a["whole_child_cpu_seconds"]
                                    / b["whole_child_cpu_seconds"],
                                    test_ce_gain=b["test_ce"] - a["test_ce"],
                                    updates=a["native"]["updates"],
                                    base_updates=b["native"]["updates"],
                                )
                            )
                    comparisons.append(
                        dict(
                            candidate=f"{arm}.{layout}",
                            baseline=f"{base_arm}.{base_layout}",
                            cpu_saving=family_macro(rows, "cpu_saving"),
                            test_ce_gain=family_macro(rows, "test_ce_gain"),
                            mean_updates=float(np.mean([r["updates"] for r in rows])),
                            mean_base_updates=float(
                                np.mean([r["base_updates"] for r in rows])
                            ),
                        )
                    )
        out[mode] = comparisons
    write(
        OUT / "HEAD_ANALYSIS159.json",
        dict(
            schema="origin159_head_analysis/v1",
            comparisons=out,
            estimator="three windows per seed, seeds within lane, lanes within family, six families equal",
            loss="policy CE against the Origin158 named128 reference on test rows",
        ),
    )
    for mode, comps in out.items():
        for c in comps:
            cs, cg = c["cpu_saving"], c["test_ce_gain"]
            print(
                f"HEAD159 {mode:5s} {c['candidate']:20s} vs {c['baseline']:16s} cpu_saving={cs['value']:+.4f}"
                f"[{cs['ci95'][0]:+.4f},{cs['ci95'][1]:+.4f}] ce_gain={cg['value']:+.6f}[{cg['ci95'][0]:+.6f},{cg['ci95'][1]:+.6f}] "
                f"updates={c['mean_updates']:.0f}/{c['mean_base_updates']:.0f}",
                flush=True,
            )


if __name__ == "__main__":
    {
        "equiv": equiv,
        "budgets": budgets,
        "fixed": lambda: panel("fixed"),
        "cpu": lambda: panel("cpu"),
        "analyze": analyze,
    }[sys.argv[1]]()
