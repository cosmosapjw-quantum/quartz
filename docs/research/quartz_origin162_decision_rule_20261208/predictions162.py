#!/usr/bin/env python3
"""Origin162 C10: audit of the sixteen predictions frozen at R10 (PREDICTIONS162_FROZEN.json) against the stage
checks and analysis files. Each verdict is held / refuted / untested with the numbers it rests on."""

import json

import common162 as C
import engine162 as E


def main():
    frozen = C.read(C.D / "PREDICTIONS162_FROZEN.json")
    # C07 correction: the engine's move is the V2 baseline; the corrected C06 check is the authority for P1-P4
    # (the published C06_CHECK.json, which read the report's visit-rule field, gives the same verdicts)
    c06 = C.read(C.D / "C06_CORRECTION_CHECK.json")["checks"]
    c06_published = C.read(C.D / "C06_CHECK.json")["checks"]["predictions"]
    c05 = C.read(C.D / "C05_CHECK.json")["checks"]
    c03 = C.read(C.D / "C03_CHECK.json")["checks"]
    c02 = C.read(C.D / "C02_CHECK.json")
    st = C.read(E.RUN / "learning162" / "STUDENTS162.json")
    games = (
        C.read(E.RUN / "games162" / "GAMES162.json")
        if (E.RUN / "games162" / "GAMES162.json").exists()
        else {}
    )
    out = {}
    p = c06["predictions"]
    for key in ("P1", "P2a", "P2b", "P2c", "P3a", "P3b", "P4"):
        out[key] = dict(
            verdict="held" if p[key] else "refuted",
            same_verdict_as_published_C06=p[key] == c06_published[key],
        )
    out["P1"]["evidence"] = dict(
        point=c06["hybrid_N32"]["point"], upper95=c06["hybrid_N32"]["upper95"]
    )
    out["P2a"]["evidence"] = dict(
        point=c06["prior_N32"]["point"], upper95=c06["prior_N32"]["upper95"]
    )
    out["P2b"]["evidence"] = dict(
        worst_N32=c06["prior_N32"]["worst_family"],
        worst_N128=c06["prior_N128"]["worst_family"],
    )
    out["P3a"]["evidence"] = dict(
        worst_N32=c06["hybrid_N32"]["worst_family"],
        worst_N128=c06["hybrid_N128"]["worst_family"],
    )
    out["P2c"]["evidence"] = dict(share=c06["tie_heavy_share_prior_N32"])
    out["P3b"]["evidence"] = dict(share=c06["tie_heavy_share_hybrid_N32"])
    out["P4"]["evidence"] = dict(
        N32=c06["hybrid_vs_prior_N32"]["point"],
        N128=c06["hybrid_vs_prior_N128"]["point"],
    )
    out["P2d"] = dict(
        verdict="untested", evidence="games were played with the hybrid rule (R10)"
    )
    g = games.get("V3_vs_V2_frozen32")
    out["P3c"] = (
        dict(verdict="untested", evidence="games not played")
        if g is None
        else dict(
            verdict="held" if g["score"] >= 0.5 and g["ci95"][0] >= 0.45 else "refuted",
            evidence=dict(score=g["score"], ci95=g["ci95"]),
        )
    )
    e1, e8 = c05.get("entry_lazy_over_v2_c1"), c05.get("entry_lazy_over_v2_c8")
    out["P5a"] = dict(
        verdict="held"
        if (e1 is not None and e8 is not None and e1 <= 0.5 and e8 <= 0.5)
        else "refuted",
        evidence=dict(entry_ratio_c1=e1, entry_ratio_c8=e8),
    )
    r32, r128 = c05["ratios"]["lazy_process_N32"], c05["ratios"]["lazy_process_N128"]
    # lower bound = lower end of the two-sided 95% interval (frozen estimator: 95% intervals)
    out["P5b"] = dict(
        verdict="held"
        if r32["ci95"][0] >= 1.15 and r128["ci95"][0] >= 1.05
        else "refuted",
        evidence=dict(N32=r32, N128=r128),
    )
    ident = st["identity_E4"]
    t = c02["panel"]["totals"]
    out["P6"] = dict(
        verdict="held"
        if ident["mismatches"] == 0
        and all(t[k] == t["queries"] for k in ("I1", "I2", "I3", "I4", "I5", "I6"))
        else "refuted",
        evidence=dict(E4=ident, panel=t),
    )
    pl, ph = st["rules"]["last"]["pooled"], st["rules"]["hybrid"]["pooled"]
    gap_last, gap_h = pl["Lnarrow_2-8_N32"]["value"], ph["Lnarrow_2-8_N32"]["value"]
    out["P7"] = dict(
        verdict="held" if gap_h <= 0.75 * gap_last else "refuted",
        evidence=dict(
            gap_last=gap_last,
            gap_hybrid=gap_h,
            ratio=gap_h / gap_last if gap_last else None,
        ),
    )
    ks = (ph["KS_2-8_N32"]["value"], pl["KS_2-8_N32"]["value"])
    ksw = (ph["KSW_2-8_N32"]["value"], pl["KSW_2-8_N32"]["value"])
    out["P8"] = dict(
        verdict="held" if ks[0] < ks[1] and ksw[0] < ksw[1] else "refuted",
        evidence=dict(
            KS_hybrid=ks[0], KS_last=ks[1], KSW_hybrid=ksw[0], KSW_last=ksw[1]
        ),
    )
    out["P9"] = dict(
        verdict="held" if c03["rule"]["retrain"] else "refuted",
        evidence=dict(headroom=c03["rule"]["headroom"]),
    )
    out["P10"] = dict(verdict="untested", evidence="no retraining (P9 refuted)")
    for k in out:
        out[k]["statement"] = frozen["predictions"][k]
    counts = {
        v: sum(o["verdict"] == v for o in out.values())
        for v in ("held", "refuted", "untested")
    }
    value = dict(
        schema="origin162_predictions_audit/v1",
        frozen_sha256=C.sha(C.D / "PREDICTIONS162_FROZEN.json"),
        predictions=out,
        counts=counts,
        producer_sha256=C.sha(__file__),
    )
    C.write(C.D / "PREDICTIONS162.json", value)
    print(
        "PREDICTIONS162",
        json.dumps(counts),
        json.dumps({k: v["verdict"] for k, v in out.items()}),
    )


if __name__ == "__main__":
    main()
