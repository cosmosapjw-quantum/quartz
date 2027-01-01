from checkpoint131 import *
from collections import Counter
import math

# Exact paired trajectories; compare physical spending only at aligned own roots.
out = {}
alljobs = {}
for split in ("dev", "arena"):
    result = {}
    for f in sorted(RUN.glob(split + "_*.jsonl")):
        a, b = f.stem.split("_")[1:]
        rows = [json.loads(l) for l in f.open()]
        fam = {}
        for g in rows:
            fam.setdefault(tuple(g["start"]), []).append(g)
        c = Counter()
        witness = []
        for h, gs in fam.items():
            assert len(gs) == 2
            first, second = gs
            x, y = first["moves"], second["moves"]
            c["families"] += 1
            c["identical_complete_game"] += int(
                [r["best"] for r in x] == [r["best"] for r in y]
            )
            for i, (r, s) in enumerate(zip(x, y)):
                if r["arm"] == s["arm"]:
                    raise AssertionError("colors not swapped")
                if r["best"] != s["best"]:
                    break
                c["common_moves"] += 1
                z, t = (r, s) if r["arm"] == a else (s, r)
                c["aligned_a_rows"] += z["rows"]
                c["aligned_b_rows"] += t["rows"]
                m = z["meta"]["resident128"].get("proof131", {})
                if m.get("imports"):
                    c["aligned_import_turns"] += 1
                    c["aligned_imports"] += len(m["imports"])
                    c["rows_saved_at_import_turns"] += t["rows"] - z["rows"]
                    witness.append(
                        dict(
                            history=list(h) + [rr["best"] for rr in x[:i]],
                            a_rows=z["rows"],
                            b_rows=t["rows"],
                            imports=m["imports"],
                        )
                    )
            for g in gs:
                h0 = list(h)
                for z in g["moves"]:
                    r = z["meta"]["resident128"]
                    mode = z["arm"]
                    m = r.get("proof131", {})
                    for p in m.get("probes", []):
                        if p.get("skipped"):
                            continue
                        a0 = r["start"][p["index"]]
                        n = 0
                        w = 0.0
                        for step in r["steps"][: p["at"]]:
                            if step["path"][0] == a0["mv"]:
                                n = step["n_after"]
                                w = step["w_after"]
                        q = w / (n + 2)
                        l, u = p["before_bounds"][p["index"]]
                        v = -p["goal"]
                        p0 = (1 + v * q) / sum(1 + t * q for t in range(l, u + 1))
                        # Selected-only diagnostic; repeated identical mode/state/trace not new samples.
                        k = json.dumps(
                            [
                                h0,
                                mode,
                                p["at"],
                                p["key"],
                                p["goal"],
                                p["queries_before"],
                                p["before_bounds"],
                                p["trace"],
                            ]
                        )
                        alljobs[k] = dict(
                            split=split,
                            arm=mode,
                            prob=p0,
                            paid=p["paid"],
                            exact=p["child_interval"][0] == p["child_interval"][1],
                            target=p["child_interval"] == [p["goal"]] * 2,
                            gain=p["regret_before"] - p["regret_after"],
                        )
                    h0.append(z["best"])
        result[a + "__" + b] = dict(counts=c, import_witnesses=witness[:6])
    out[split] = result
out["selected_probe_diagnostic"] = {}
for split in ("dev", "arena"):
    for a in ("V", "R", "H"):
        jobs = [v for v in alljobs.values() if v["split"] == split and v["arm"] == a]
        if jobs:
            out["selected_probe_diagnostic"][split + "_" + a] = dict(
                n=len(jobs),
                paid=sum(v["paid"] for v in jobs),
                exact=sum(v["exact"] for v in jobs),
                goal_success=sum(v["target"] for v in jobs),
                regret_gain=sum(v["gain"] for v in jobs),
                mean_proxy=sum(v["prob"] for v in jobs) / len(jobs),
                target_brier=sum((v["prob"] - v["target"]) ** 2 for v in jobs)
                / len(jobs),
            )
t = read(D / "TIMING_SUMMARY131.json")
out["timing"] = {}
for b, vals in t["totals"].items():
    out["timing"][b] = {}
    for a, v in vals.items():
        base = vals["Q"]
        out["timing"][b][a] = dict(
            rows=v["first"]["physical"],
            physical_ratio=v["first"]["physical"] / max(1, base["first"]["physical"]),
            cpu_ratio=v["first"]["cpu_ms"] / base["first"]["cpu_ms"],
            repeat_cpu_ratio=v["repeat"]["cpu_ms"] / base["repeat"]["cpu_ms"],
            imports=v["first"].get("imports", 0),
            cross_history=v["first"].get("cross_history_imports", 0),
            queries=v["first"].get("proof_queries", 0),
            regret_gain=v["first"].get("regret_gain", 0),
        )
out["old_matches"] = t["old_matches"]
out["repro_matches"] = t["repro_matches"]
write(D / "AUDIT131.json", out)
print(
    json.dumps(
        {
            k: ({a: v["counts"] for a, v in x.items()} if k in ("dev", "arena") else x)
            for k, x in out.items()
        },
        indent=2,
    )
)
