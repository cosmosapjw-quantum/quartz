"""Read-only historical handoff intake; no native query, policy fit, or credit update.

Usage: python intake_handoff100.py RAW_DIRECTORY OUTPUT_DIRECTORY
The same Q02/Q03 labels appear in multiple snapshots. The exported label_id is
the deduplication unit, and family is the grouping unit, never a policy feature.
"""
from pathlib import Path
from collections import Counter, defaultdict
from fractions import Fraction
import csv
import gzip
import hashlib
import json
import math
import statistics
import sys


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def jid(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def main(raw, out):
    raw, out = Path(raw), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((raw / "RAW_MANIFEST.json").read_text())["files"]
    sources = {}

    def path(rel):
        p = raw / rel
        meta = manifest[rel]
        assert p.stat().st_size == meta["bytes"]
        h = digest(p)
        assert h == meta["sha256"], rel
        sources[rel] = h
        return p

    def js(rel):
        return json.loads(path(rel).read_text())

    def lines(rel):
        p = path(rel)
        with (gzip.open(p, "rt") if rel.endswith(".gz") else p.open()) as f:
            return [json.loads(line) for line in f]

    def table(rel):
        return list(csv.DictReader(path(rel).open()))

    q2 = "mqft_quartz_Q02_20261130/"
    q3 = "mqft_quartz_Q03_20261130/"
    f124 = "reboot_20261120/mqft_restore124_20261130/"
    bounds = table(q3 + "Q03_DEV_BOUNDS.csv")
    observed = [r for r in bounds if r["status"] == "observed"]
    missing = [r for r in bounds if r["status"] != "observed"]
    s_obs = sum((Fraction(r["net_or_upper"]) for r in observed), Fraction())
    s_mis = sum((Fraction(r["net_or_upper"]) for r in missing), Fraction())
    assert len(bounds) == 21 and len(observed) == 17 and len(missing) == 4
    assert s_obs == Fraction(-273, 100) and s_mis == Fraction(187, 100)
    for r in observed:
        assert Fraction(r["net_or_upper"]) == Fraction(r["payoff_delta"]) - Fraction(1, 100) * (Fraction(r["root_cost_delta"]) + Fraction(r["future_cost_delta"]))
    for r in missing:
        assert Fraction(r["net_or_upper"]) == 1 - Fraction(r["base_payoff"]) - Fraction(1, 100) * (Fraction(r["root_cost_delta"]) - Fraction(r["base_future_calls"]))

    roots = {r["job"]["id"]: r for r in lines(q2 + "ROOTS.jsonl.gz")}
    q2_labels = table(q2 + "Q02_CONTINUATIONS.csv")
    assert len(q2_labels) == 94
    labels_by_root_mode = defaultdict(dict)
    for r in q2_labels:
        labels_by_root_mode[(int(r["root"]), r["mode"])][str(r["action"])] = [int(r["payoff"]), int(r["own_calls"])]
    dev97 = js(q3 + "DEV97_COMPACT.json")
    dev03 = lines(q3 + "Q03_DEV.jsonl")
    paired02 = lines(q2 + "Q02_ROOT_RECEIPTS.jsonl")
    assert len(dev97) == 90 and len(dev03) == 21 and len(paired02) == 24

    # Stable snapshot/action features contain no root id, family id, raw action
    # index, history, seed, or outcome. Such fields live only in provenance.
    feature_rows, label_bank, availability = [], {}, Counter()

    def add_snapshot(source, checkpoint, family, history, snap, base, labels, mode):
        safe = set(snap["safe"])
        edges = {int(a): (int(n), float(w), float(p)) for a, n, w, p in snap["edges"]}
        assert base in safe and safe.issubset(edges)
        bounds = {int(a): (float(lo), float(hi)) for a, lo, hi in snap["bounds"]}
        paid = {a for a in safe if edges[a][0] > 0}
        k = int(snap["k"])
        availability[(source, k, "contexts")] += 1
        availability[(source, k, "paid_actions")] += len(paid)
        availability[(source, k, "paid_alternative_contexts")] += bool(paid - {base})
        geometry = dict(snap.get("geometry", []))
        z = math.fsum(edges[a][2] for a in safe)
        prior = {a: edges[a][2] / z if z > 0 else 1 / len(safe) for a in safe}
        H = -math.fsum(p * math.log(p) for p in prior.values() if p > 0)
        n_all = sum(edges[a][0] for a in safe)
        bn, bw, bp = edges[base]
        bq = max(bounds[base][0], min(bounds[base][1], bw / bn if bn else 0))
        for a in sorted(paid | {base}):
            n, w, p = edges[a]
            q = max(bounds[a][0], min(bounds[a][1], w / n if n else 0))
            continuation_pin = "Origin95:" + mode if source == "Q02" else "Origin97:" + mode
            key = jid(["nn7k4", checkpoint, history, a, continuation_pin])
            label = labels.get(str(a))
            if label is not None:
                assert len(label) == 2 and label[0] in [-1, 0, 1] and label[1] >= 0
                old = label_bank.get(key)
                if old is not None:
                    assert old["payoff"] == label[0] and old["future_own_calls"] == label[1]
                label_bank[key] = {"label_id": key, "payoff": label[0], "future_own_calls": label[1], "family": family, "checkpoint": checkpoint, "history": history, "action": a, "continuation": mode, "continuation_pin": continuation_pin}
            f = {"stage": k, "safe_size": len(safe), "paid_size": len(paid), "safe_visits": n_all, "n": n, "q": q, "prior": prior[a], "prior_entropy": H, "base_n": bn, "base_q": bq, "base_prior": prior[base], "delta_q": q - bq, "delta_prior": prior[a] - prior[base], "novelty": 1 / (1 + n), "is_baseline": a == base, "geometry": geometry.get(a)}
            feature_rows.append({"source": source, "family": family, "checkpoint": checkpoint, "history": history, "action": a, "continuation": mode, "continuation_pin": continuation_pin, "label_id": key if label is not None else None, "label_missing": label is None, "features": f})

    for r in dev97:
        for snap in (r["snapshot"], r["prefix1"]):
            add_snapshot("DEV97", r["seed"], r["family"], r["history"], snap, r["baseline"], r["labels"], "GEOM")
    for r in dev03:
        for snap in r["candidate"]["prefix87"]["trace"]:
            add_snapshot("Q03", r["seed"], r["family"], r["history"], snap, r["base"], r["labels"], "GEOM")
    for r in paired02:
        root_id = r["job"]["id"]
        base = roots[root_id]["arms"]["COMPACT_GEOM"]["move"]
        family = "Q02:" + json.dumps(sorted(r["job"]["h"]), separators=(",", ":"))
        for mode in ["GEOM", "B32"]:
            for snap in r["arms"]["SAFE_INC4"]["prefix87"]["trace"]:
                add_snapshot("Q02", 101, family, r["job"]["h"], snap, base, labels_by_root_mode[(root_id, mode)], mode)

    # Rebuild the independent first-return field from all 2,544 raw records.
    raw_marks = defaultdict(dict)
    for g in range(4):
        for r in lines(f124 + f"data/field_g{g}.jsonl.gz"):
            j = r["job"]
            assert j["g"] == g and j["rep"] not in raw_marks[(g, j["a"])]
            raw_marks[(g, j["a"])][j["rep"]] = float(r["mark"])
            assert -1 <= r["mark"] <= 1
    assert len(raw_marks) == 636 and sum(map(len, raw_marks.values())) == 2544
    field_rows = table(f124 + "FIELD_ACTIONS124.csv")
    max_field_error = 0.0
    for r in field_rows:
        vals = list(raw_marks[(int(r["g"]), int(r["action"]))].values())
        assert len(vals) == 4
        mu = math.fsum(vals) / 4
        max_field_error = max(max_field_error, abs(mu - float(r["mean"])), abs(statistics.stdev(vals) - float(r["sd"])))
    assert max_field_error < 1e-14
    first_rows = table(f124 + "FIRST_MARKS124.csv")
    grouped = defaultdict(list)
    first_key = {(int(r["g"]), int(r["beta_index"]), int(r["rep"]), int(r["action"])): r for r in first_rows}
    assert len(first_key) == len(first_rows) == 611
    checked_marks = 0
    for g in range(4):
        for b in [1, 2]:
            for rep in [0, 1]:
                p = path(f124 + f"data/native_g{g}_b{b}_r{rep}.json.gz")
                with gzip.open(p, "rt") as f:
                    native = json.load(f)
                seen = set()
                for e in sorted(native["trace"]["replicas"][0]["events"], key=lambda e: e["root_selection"]["clock"]):
                    a = e["actions"][0]
                    if a not in seen:
                        r = first_key[(g, b, rep, a)]
                        assert abs(float(r["observed"]) - e["root_value"]) < 1e-15
                        mu = math.fsum(raw_marks[(g, a)].values()) / 4
                        assert abs(mu - float(r["field_mean"])) < 1e-15
                        mse = (mu - e["root_value"]) ** 2
                        assert abs(mse - float(r["field_mse"])) < 1e-14
                        grouped[(b, g)].append((mse, float(r["empirical_mse"])))
                        checked_marks += 1
                    seen.add(a)
    assert checked_marks == 611
    mark_summary = {}
    for b in [1, 2]:
        blocks = [[statistics.mean(v[i] for v in grouped[(b, g)]) for i in [0, 1]] for g in range(4)]
        mark_summary[str(b)] = {"geometry_block_means": blocks, "equal_geometry_field_mse": statistics.mean(x[0] for x in blocks), "equal_geometry_empirical_mse": statistics.mean(x[1] for x in blocks)}
    forecast = js(f124 + "EVALUATION124.json")
    outfiles = {"PAID_FEATURES100.jsonl": feature_rows, "LABEL_BANK100.jsonl": list(label_bank.values())}
    for name, rows in outfiles.items():
        (out / name).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    summary = {
        "status": "implementation-verified historical intake; no fresh scientific outcomes",
        "q03": {"observed": 17, "missing": 4, "observed_sum": str(s_obs), "missing_upper_sum": str(s_mis), "total_upper": str(s_obs + s_mis)},
        "q02": {"continuation_cells": len(q2_labels), "reused_cells": sum(r["reused"] == "True" for r in q2_labels), "root_receipts": len(paired02)},
        "paid_snapshot_availability": [{"source": s, "stage": k, "metric": m, "count": v} for (s, k, m), v in sorted(availability.items())],
        "feature_rows": len(feature_rows), "unique_label_bank": len(label_bank), "missing_feature_rows": sum(r["label_missing"] for r in feature_rows),
        "field": {"raw_records": 2544, "actions": 636, "first_ever_marks_checked": checked_marks, "max_raw_to_csv_error": max_field_error, "mark_summary": mark_summary, "finite_forecast_passes": forecast["finite_passes"], "robust_forecast_passes": forecast["robust_passes"]},
        "source_hashes": sources,
        "output_hashes": {name: digest(out / name) for name in outfiles},
        "credit_contract": "Historical handoff import once; snapshot duplicates are not independent observations. PAYOFF labels train only matching NN lane; R124 fields train auxiliary discovery/mark motifs and carry no game-strength credit. Missing labels remain null. Family/checkpoint/history/action are provenance, excluded from predictor features.",
    }
    (out / "HANDOFF_INTAKE100.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in ["source_hashes", "paid_snapshot_availability"]}, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
