#!/usr/bin/env python3
"""Origin160 coding-stage checks C04-C09. usage: check_C160.py STAGE

Each check verifies the stage's receipts (SHA, counts, contract constants read with `ast`),
re-runs the analysis function from analysis160.py, and writes RUN/pending_stage_drafts/STAGE_CHECK.json.
Gates follow CONTRACT160.json; a prediction that fails is reported, not a check failure.
"""

import ast
import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

import analysis160 as A
import common160 as C

CONTRACT = C.read(C.D / "CONTRACT160.json")["frozen"]


def constants(path):
    out = {}
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, ast.Assign):
            try:
                value = ast.literal_eval(node.value)
            except ValueError:
                continue
            for t in node.targets:
                if isinstance(t, ast.Name):
                    out[t.id] = value
    return out


def costs(prefix):
    return [
        dict(file=Path(f).name, **C.read(f)["cost"])
        if "cost" in C.read(f)
        else dict(
            file=Path(f).name, **{k: C.read(f)[k] for k in ("wall_s", "process_cpu_s")}
        )
        for f in sorted(glob.glob(str(C.RUN / "cost160" / f"{prefix}-*.json")))
    ]


def c04():
    t = constants(C.D / "train160.py")
    protocols = [
        C.read(p)["protocol"]
        for p in sorted((C.RUN / "learning160" / "selector").glob("*.json"))
    ]
    checks = dict(
        widths=list(t["WIDTHS"]) == CONTRACT["widths"],
        rows=list(t["ROWS"]) == CONTRACT["rows"],
        seeds=list(t["SEEDS"]) == CONTRACT["seeds"],
        selector=len(protocols) == 23
        and all(
            p["alphas"] == CONTRACT["selector"]["alphas"]
            and p["truncation"] == CONTRACT["selector"]["truncation"]
            and p["widths"] == CONTRACT["selector"]["widths"]
            for p in protocols
        ),
    )
    models, bad = 0, []
    for lane in A.lanes():
        for rows in CONTRACT["rows"]:
            directory = C.RUN / "learning160" / "models" / lane / f"rows{rows}"
            rec = C.read(directory / "TRAIN160.json")["models"]
            for name, r in rec.items():
                models += 1
                if (
                    hashlib.sha256(
                        (directory / (name + ".bin")).read_bytes()
                    ).hexdigest()
                    != r["sha256"]
                ):
                    bad.append(f"{lane}/{name}")
        assert (C.RUN / "learning160" / "selector" / f"{lane}.json").exists()
    checks.update(
        models=models, models_expected=23 * 4 * 5 * 2 * 3, sha_mismatch=bad[:5]
    )
    learning = A.learning()
    gpu = [
        C.read(f) for f in sorted(glob.glob(str(C.RUN / "cost160" / "train-*.json")))
    ]
    value = dict(
        stage="C04",
        checks=checks,
        learning=learning,
        gpu_wall_s=float(sum(g["wall_s"] for g in gpu)),
        host_process_cpu_s=float(sum(g["process_cpu_s"] for g in gpu)),
    )
    value["pass"] = bool(
        all(v for k, v in checks.items() if isinstance(v, bool))
        and models == checks["models_expected"]
        and not bad
    )
    return value


def c05():
    t = constants(C.D / "timing160.py")
    checks = dict(
        widths=list(t["WIDTHS"]) == CONTRACT["timing"]["widths"],
        repeats=t["REPEATS"] == CONTRACT["timing"]["repeats"],
        roots=t["ROOTS"] == CONTRACT["timing"]["roots"],
        eq_roots=t["EQ_ROOTS"] == CONTRACT["equal_cpu"]["roots"],
    )
    timing = A.timing()
    eq = A.equalcpu()
    budgets = np.asarray(t["BUDGETS"])
    exact = True
    for f in glob.glob(str(C.RUN / "timing160" / "timing" / "*.npz")):
        a = np.load(f)
        exact &= all(
            bool((a[k] == budgets[None, :]).all())
            for k in a.files
            if k.startswith("iters__")
        )
    checks["iterations_exact"] = bool(exact)
    value = dict(
        stage="C05",
        checks=checks,
        timing=dict(
            widths_pooled=timing["widths_pooled"],
            by_width=timing["by_width"],
            prediction_i=timing["prediction_i"],
        ),
        equal_cpu=eq,
        command_costs=costs("timing") + costs("equalcpu"),
    )
    value["pass"] = bool(all(checks.values()) and len(timing["lanes"]) == 23)
    return value


def c06():
    t = constants(C.D / "evaluate160.py")
    checks = dict(
        taus=list(t["TAUS"]) == CONTRACT["temperature"]["taus"],
        widths=list(t["TEMP_WIDTHS"]) == CONTRACT["temperature"]["widths"],
        test_budgets=list(t["TEMP_TEST_BUDGETS"])
        == CONTRACT["temperature"]["test_budgets"],
    )
    sel = A.tau()
    test = A.temptest()
    value = dict(
        stage="C06",
        checks=checks,
        selection=sel,
        test=test,
        command_costs=costs("temp-select") + costs("temp-test"),
    )
    value["pass"] = bool(all(checks.values()))
    return value


def c07():
    t = constants(C.D / "evaluate160.py")
    checks = dict(
        widths=list(t["FRONTIER_WIDTHS"]) == CONTRACT["widths"],
        rows=list(t["FRONTIER_ROWS"]) == CONTRACT["frontier"]["rows"],
        budgets=list(t["FRONTIER_BUDGETS"]) == CONTRACT["frontier"]["budgets"],
        delta=A.DELTA == CONTRACT["frontier"]["delta"],
    )
    fr = A.frontier()
    value = dict(
        stage="C07",
        checks=checks,
        frontier={k: v for k, v in fr.items() if k != "macro_delta_vs_w32"},
        macro=fr["macro_delta_vs_w32"],
        command_costs=costs("frontier"),
    )
    value["pass"] = bool(all(checks.values()) and len(fr["per_lane"]) == 23)
    return value


def c08():
    t = constants(C.D / "regime160.py")
    checks = dict(
        targets=list(t["TARGETS"]) == CONTRACT["regime"]["targets"],
        env=t["ENV"] == {"QUARTZ160_V": "1", "QUARTZ160_ROOT_MINIMUM": "1"},
    )
    reg = A.regime()
    value = dict(stage="C08", checks=checks, regime=reg, command_costs=costs("regime"))
    value["pass"] = bool(
        all(checks.values()) and reg["all_pass"] and reg["init_only_total"] == 0
    )
    return value


def c09():
    g = A.games()
    # independent recomputation: score rates from raw records without the analysis module
    raw = {}
    for f in sorted(glob.glob(str(C.RUN / "games160" / "*.json.gz"))):
        import gzip

        with gzip.open(f, "rt") as s:
            v = json.load(s)
        for r in v["records"]:
            if r["status"] == "completed":
                raw.setdefault(r["matchup"], {}).setdefault(v["lane"], []).append(
                    (1 + r["candidate_outcome"]) / 2
                )
    recomputed = {}
    for key, lanes in raw.items():
        fam = {}
        for lane, s in lanes.items():
            fam.setdefault(A.FAM(lane), []).append(float(np.mean(s)))
        recomputed[key] = float(np.mean([np.mean(v) for v in fam.values()]))
    agree = all(abs(recomputed[k] - g[k]["score"]) < 1e-12 for k in g)
    value = dict(
        stage="C09",
        games=g,
        independent_score_recomputation=recomputed,
        recomputation_equal=agree,
        command_costs=costs("games"),
    )
    value["pass"] = bool(agree and len(g) == 2)
    return value


STAGES = dict(C04=c04, C05=c05, C06=c06, C07=c07, C08=c08, C09=c09)

if __name__ == "__main__":
    stage = sys.argv[1]
    out = STAGES[stage.upper()]()
    C.write(C.RUN / f"pending_stage_drafts/{stage.upper()}_CHECK.json", out)
    print(stage.upper() + "_CHECK", json.dumps(out)[:3000], flush=True)
