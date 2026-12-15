#!/usr/bin/env python3
"""R04: candidates.jsonl from candidate_spec.json, with MathHarness priors and novelty checks.

Usage: r04_candidates.py NODE_DIR
Priors: clone-normalized operator weights as in tools/quartz174/mutate.py, published (as coded) and
corrected (latency term fed from the rows' 'us' field, cost = us/400; teacher_transfer excluded).
Novelty: every lineage row (R02) is flattened to lower-case text and searched for each candidate's
novelty terms; hits are reported, so novelty is stated only relative to the recorded history.
"""
import collections
import json
import math
import subprocess as sp
import sys
from pathlib import Path

S = Path.home() / "quantum/research/quartz_v12_convergence_20261215"
RUN = Path.home() / "quantum/research/quartz_v12_convergence_20261215_run"
PLAN = "bfefd9b18ab38f29e7b63efd72fa74670fe7dd95"
D = "docs/research"


def show(path):
    return sp.run(["git", "show", f"{PLAN}:{path}"], cwd=S, capture_output=True, text=True, check=True).stdout


def weights(records, cost_fn, exclude=()):
    sig = collections.Counter(r["signature"] for r in records)
    raw = collections.defaultdict(float)
    for r in records:
        if r["operator"] in exclude:
            continue
        g = float(r.get("sel_gain", r.get("gain", 0.0)))
        c = cost_fn(r)
        u = g - 0.15 * max(0.0, c - 1.0) - 0.50 * max(0.0, -g)
        raw[str(r["operator"])] += math.exp(max(-4.0, min(4.0, 2.0 * u))) / sig[r["signature"]]
    t = sum(raw.values())
    return {k: v / t for k, v in sorted(raw.items())}


def ranks(w):
    return {k: i + 1 for i, (k, _) in enumerate(sorted(w.items(), key=lambda kv: -kv[1]))}


def main():
    node = Path(sys.argv[1])
    spec = json.loads((node / "candidate_spec.json").read_text())
    rules = [json.loads(l) for l in show(f"{D}/quartz_origin173_prod_release_20261214/descendants173.jsonl").splitlines() if l.strip()]
    published = weights(rules, lambda r: float(r.get("sel_cost", r.get("cost", 1.0))))
    corrected = weights(rules, lambda r: float(r["us"]) / 400.0, exclude=("teacher_transfer",))
    rp, rc = ranks(published), ranks(corrected)
    lineage = [json.loads(l) for l in (RUN / "attempt-1/R02/lineage.jsonl").open()]
    ids = {r.get("id") for r in lineage}
    texts = [(r.get("id"), json.dumps(r, ensure_ascii=False).lower()) for r in lineage]
    out_rows = []
    missing_parents = []
    for c in spec["candidates"]:
        op = c["operator"]
        assert op != "teacher_transfer"
        hits = {}
        for term in c["novelty_terms"]:
            found = [i for i, t in texts if term.lower() in t]
            hits[term] = {"rows": len(found), "examples": found[:5]}
        for p in c["parents"]:
            if p not in ids and not p.startswith("K-R0"):
                missing_parents.append((c["id"], p))
        row = dict(c)
        row.update({
            "mathharness_prior_published": published.get(op),
            "mathharness_prior_corrected": corrected.get(op),
            "operator_rank_published": rp.get(op),
            "operator_rank_corrected": rc.get(op),
            "novelty_check": {"lineage_rows_searched": len(texts), "term_hits": hits,
                              "statement": "terms with 0 hits do not occur in the recorded history (R02 lineage); hits are listed"},
            "status": "proposed",
            "node": "R04",
        })
        out_rows.append(row)
    out_rows.sort(key=lambda r: (-(r["mathharness_prior_corrected"] or 0.0), r["id"]))
    with (node / "candidates.jsonl").open("w") as f:
        for r in out_rows:
            f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")
    rank_change = {op: {"published": published.get(op), "corrected": corrected.get(op),
                        "rank_published": rp.get(op), "rank_corrected": rc.get(op)}
                   for op in sorted(set(published) | set(corrected))}
    summary = {"schema": "quartz_v12conv_r04_summary/1", "candidates": len(out_rows),
               "order_by_corrected_prior": [r["id"] for r in out_rows],
               "operator_weights": rank_change, "missing_parent_ids": missing_parents,
               "excluded": ["teacher_transfer operator", "candidates where a neural network makes the continue/stop or action decision"]}
    (node / "r04_summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"order": summary["order_by_corrected_prior"], "missing_parents": missing_parents,
                      "novel_terms_zero_hits": {r["id"]: [t for t, h in r["novelty_check"]["term_hits"].items() if h["rows"] == 0] for r in out_rows},
                      "terms_with_hits": {r["id"]: {t: h["rows"] for t, h in r["novelty_check"]["term_hits"].items() if h["rows"]} for r in out_rows}}, indent=1))


if __name__ == "__main__":
    main()
