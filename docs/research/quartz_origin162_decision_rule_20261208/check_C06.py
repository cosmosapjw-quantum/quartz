#!/usr/bin/env python3
"""Independent check of C06 (E1, frozen networks on test roots): point estimates recomputed from the raw panel
(lane means, lanes within family, families equal), the family extremes, the tie-heavy share and the prediction
outcomes P1-P4 read against FROZEN162.json's intervals."""
import json

import numpy as np

import common162 as C
import engine162 as E

TIE_HEAVY = ("go13_cn", "go13_jp", "go13_kr", "go19_cn", "go19_jp", "go19_kr", "rapfi15", "gomoku15_caro", "hex5",
             "go5_cn", "go9_jp")


def macro_point(per_lane):
    fam = {}
    for lane, v in per_lane.items():
        fam.setdefault(E.family(lane), []).append(v)
    f = {k: float(np.mean(v)) for k, v in fam.items()}
    return float(np.mean(list(f.values()))), f


def main():
    fz = C.read(E.RUN / "learning162" / "FROZEN162.json")
    problems, out = [], {}
    diffs = {}
    for lane in E.lanes():
        meta = C.read(E.RUN / "learning162" / "frontier162" / f"{lane}.json")
        a = np.load(E.RUN / "learning162" / "frontier162" / f"{lane}.npz")
        k = meta["models"].index("frozen")
        for j, n in enumerate((32, 128)):
            last = a["test__regret_last"][k][j]
            for r in ("prior", "q", "hybrid"):
                diffs.setdefault((r, n), {})[lane] = float((a[f"test__regret_{r}"][k][j] - last).mean())
            diffs.setdefault(("hybrid_vs_prior", n), {})[lane] = float((a["test__regret_hybrid"][k][j] - a["test__regret_prior"][k][j]).mean())
    for (r, n), per in diffs.items():
        point, fam = macro_point(per)
        key = f"{r}_N{n}"
        ref = fz["effects"][key]
        if abs(point - ref["value"]) > 1e-12:
            problems.append(("macro", key))
        # "upper bound" = upper end of the two-sided 95% interval (the frozen estimator states 95% intervals); the
        # one-sided 95th percentile is kept beside it and is never used to turn a refutation into a hold
        out[key] = dict(point=point, ci95=ref["ci95"], upper95=ref["ci95"][1], upper95_one_sided=ref["upper95_one_sided"],
                        families=fam, worst_family=max(fam.items(), key=lambda kv: kv[1]))
    for r in ("prior", "hybrid"):
        per = diffs[(r, 32)]
        total = -sum(per[l] * 256 for l in per)
        heavy = -sum(per[l] * 256 for l in per if l in TIE_HEAVY)
        out[f"tie_heavy_share_{r}_N32"] = heavy / total if total > 0 else None
    pred = {}
    h32, p32 = out["hybrid_N32"], out["prior_N32"]
    pred["P1"] = h32["point"] < 0 and h32["upper95"] < 0
    pred["P2a"] = p32["point"] < 0 and p32["upper95"] < 0
    pred["P2b"] = max(out["prior_N32"]["worst_family"][1], out["prior_N128"]["worst_family"][1]) <= 0.002
    pred["P2c"] = (out["tie_heavy_share_prior_N32"] or 0) >= 0.5
    pred["P3a"] = max(out["hybrid_N32"]["worst_family"][1], out["hybrid_N128"]["worst_family"][1]) <= 0.002
    pred["P3b"] = (out["tie_heavy_share_hybrid_N32"] or 0) >= 0.5
    pred["P4"] = out["hybrid_vs_prior_N32"]["point"] < 0 and out["hybrid_vs_prior_N128"]["point"] < 0
    out["predictions"] = pred
    out["late_roots"] = {k: fz["effects"][k] for k in fz["effects"] if "_late_" in k}
    final = dict(stage="C06", checks=out, problems=problems, **{"pass": not problems})
    C.write(C.RUN / "pending_stage_drafts" / "C06_CHECK.json", final)
    print("C06_CHECK", json.dumps(dict(passed=not problems, problems=problems, predictions=pred)))
    print(json.dumps({k: v for k, v in out.items() if k not in ("late_roots",)}, indent=1, default=str)[:5000])


if __name__ == "__main__":
    main()
