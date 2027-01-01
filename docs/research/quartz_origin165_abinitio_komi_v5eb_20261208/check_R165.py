#!/usr/bin/env python3
"""Independent machine checks for Origin165 design stages R01-R10.

Recomputes every numerical claim from raw probe files and verifies stage artifacts,
candidate lineage (N164-*), historical reserves, and frozen pre-registration before publication.
Usage: check_R165.py [R01|...|R10|all]
"""

import json
import sys
from pathlib import Path

import common165 as C
import engine165 as E

D = C.D
DR = C.RUN / "pending_stage_drafts"
P164 = C.P164
TH_DIR = E.RUN / "theory165"


def stage_text(stage):
    p = D / f"{stage}.md"
    return (p if p.exists() else DR / f"{stage}.md").read_text()


def check_common(stage):
    txt = stage_text(stage)
    cand = (
        json.loads((DR / f"cand_{stage}.json").read_text())
        if (DR / f"cand_{stage}.json").exists()
        else C.read(D / "CANDIDATES165.json")[stage]
    )
    parent = C.read(P164 / "MATHHARNESS164.json")["candidates"]
    lineage_ok = bool(cand.get("lineage")) and all(k in parent for k in cand["lineage"])
    sections_ok = all(s in txt for s in C.JUDGMENT_SECTIONS)
    reserves_ok = bool(cand.get("reserves"))
    return dict(lineage_ok=lineage_ok, sections_ok=sections_ok, reserves_ok=reserves_ok)


def check_r01():
    base = check_common("R01")
    raw = E.read(TH_DIR / "CHINESE_KOMI_DIAG165.json")
    s = raw["cn_blocker_summary"]
    ok = (
        all(base.values())
        and len(raw["lanes"]) == 8
        and s["go9_cn"]["score_white"] < 0.30
        and s["go13_cn"]["score_white"] < 0.30
        and s["go9_cn"]["pass_ratio"] > 2.0
        and s["go13_cn"]["pass_ratio"] > 1.4
        and s["go13_cn"]["repair_provenance"] == "origin163_unflipped"
    )
    return dict(
        stage="R01",
        pass_=ok,
        go9_cn_white=s["go9_cn"]["score_white"],
        go13_cn_white=s["go13_cn"]["score_white"],
        go9_cn_pass_ratio=s["go9_cn"]["pass_ratio"],
        go13_cn_pass_ratio=s["go13_cn"]["pass_ratio"],
        source_sha256=E.sha(TH_DIR / "CHINESE_KOMI_DIAG165.json"),
        **base,
    )


def check_r02():
    base = check_common("R02")
    raw = E.read(TH_DIR / "PASS_BARRIER_MODEL165.json")
    ok = (
        all(base.values())
        and raw["all_d4_exact"] is True
        and raw["lanes"]["go9_cn"]["d4_transforms_checked"] == 256
        and raw["lanes"]["go13_cn"]["d4_transforms_checked"] == 256
        and raw["lanes"]["go9_cn"]["d4_legality_violations"] == 0
        and raw["lanes"]["go13_cn"]["d4_legality_violations"] == 0
    )
    return dict(
        stage="R02",
        pass_=ok,
        all_d4_exact=raw["all_d4_exact"],
        go9_cn_distinct=raw["lanes"]["go9_cn"]["mean_distinct_x_per_orbit"],
        go13_cn_distinct=raw["lanes"]["go13_cn"]["mean_distinct_x_per_orbit"],
        source_sha256=E.sha(TH_DIR / "PASS_BARRIER_MODEL165.json"),
        **base,
    )


def check_r03():
    base = check_common("R03")
    raw = E.read(TH_DIR / "ABINITIO_THEORY165.json")
    w8 = raw["init_analysis"]["w8"]
    w16 = raw["init_analysis"]["w16"]
    ok = (
        all(base.values())
        and len(raw["abinitio_lanes"]) == 8
        and len(raw["families_covered"]) == 6
        and w8["exact_half_space_coverage"] is True
        and w16["exact_half_space_coverage"] is True
        and w8["antipodal_min_active_units"] == 4
        and w16["antipodal_min_active_units"] == 8
        and w8["naive_min_active_units"] < w8["antipodal_min_active_units"]
    )
    return dict(
        stage="R03",
        pass_=ok,
        abinitio_lanes=len(raw["abinitio_lanes"]),
        families_covered=len(raw["families_covered"]),
        w8_min_active=w8["antipodal_min_active_units"],
        w16_min_active=w16["antipodal_min_active_units"],
        source_sha256=E.sha(TH_DIR / "ABINITIO_THEORY165.json"),
        **base,
    )


def check_r04():
    base = check_common("R04")
    raw = E.read(TH_DIR / "HW_SCALING165.json")
    gpu = raw["gpu_roofline"]
    ok = (
        all(base.values())
        and raw["host_logical_cpus"] == 24
        and "3070" in gpu["device"]
        and gpu["M8_H32_A170"]["sam_steps_per_sec"] > 100.0
        and gpu["M8_H16_A225"]["peak_vram_mib"] < 512.0
    )
    return dict(
        stage="R04",
        pass_=ok,
        host_cpus=raw["host_logical_cpus"],
        gpu_device=gpu["device"],
        sam_steps_per_s_w16=gpu["M8_H16_A225"]["sam_steps_per_sec"],
        gomoku15_w8_speedup=raw["cpu_cache_velocity"]["gomoku15_omok"][
            "speedup_w8_vs_w32"
        ],
        source_sha256=E.sha(TH_DIR / "HW_SCALING165.json"),
        **base,
    )


def check_r05():
    base = check_common("R05")
    raw = E.read(TH_DIR / "V5EB_COUPLING165.json")
    p = raw["parent_d3_components"]
    b = raw["v5_origin164_blockers"]
    ok = (
        all(base.values())
        and p["reuse164"]["deploy"] == "D3"
        and p["V2eb_rep16"]["deploy"] == "D3"
        and p["V2eb_rep16"]["eb_g6_failures"] == 0
        and p["reuse164"]["value_identical_mismatches"] == 0
        and b["passing_lanes"] == 21
        and set(b["failing_lanes"]) == {"go9_cn", "go13_cn"}
    )
    return dict(
        stage="R05",
        pass_=ok,
        reuse164_deploy=p["reuse164"]["deploy"],
        v2eb_deploy=p["V2eb_rep16"]["deploy"],
        origin164_v5_passing=b["passing_lanes"],
        origin164_v5_blockers=b["failing_lanes"],
        source_sha256=E.sha(TH_DIR / "V5EB_COUPLING165.json"),
        **base,
    )


def check_r06():
    base = check_common("R06")
    raw = E.read(TH_DIR / "HETERO_PLAN165.json")
    ok = (
        all(base.values())
        and raw["diagnostic_only"] is True
        and raw["mathharness_empirical_score_events"] == 0
        and raw["runtime_count"] == 8
        and len(raw["families_covered"]) == 6
    )
    return dict(
        stage="R06",
        pass_=ok,
        runtime_count=raw["runtime_count"],
        families_covered=len(raw["families_covered"]),
        diagnostic_only=raw["diagnostic_only"],
        source_sha256=E.sha(TH_DIR / "HETERO_PLAN165.json"),
        **base,
    )


def check_r07():
    base = check_common("R07")
    txt = stage_text("R07")
    invariants_present = all(f"I{k}" in txt for k in range(1, 10))
    ok = all(base.values()) and invariants_present and "zero-teacher" in txt.lower()
    return dict(stage="R07", pass_=ok, invariants_I1_to_I9=invariants_present, **base)


def check_r08():
    base = check_common("R08")
    txt = stage_text("R08")
    gates_present = all(
        g in txt for g in ("G1", "G2", "G3", "G4", "G5", "G5d", "G6", "G7")
    )
    ok = all(base.values()) and gates_present and "V5eb_rep16_165" in txt
    return dict(stage="R08", pass_=ok, gates_present=gates_present, **base)


def check_r09():
    base = check_common("R09")
    txt = stage_text("R09")
    parent_mut = C.read(P164 / "MUTATIONS164.json")
    n_hist = len(parent_mut["entries"])
    ok = (
        all(base.values())
        and n_hist == 1231
        and "1,251" in txt
        and "abinitio_small_nn" in txt
    )
    return dict(
        stage="R09",
        pass_=ok,
        inherited_contexts=n_hist,
        target_contexts=n_hist + 20,
        **base,
    )


def check_r10():
    base = check_common("R10")
    pf = D / "PREDICTIONS165_FROZEN.json"
    if not pf.exists():
        pf = DR / "PREDICTIONS165_FROZEN.json"
    pred = E.read(pf)
    items = pred.get("predictions", [])
    ok = (
        all(base.values())
        and pred.get("schema") == "origin165_predictions_frozen/v1"
        and len(items) == 15
        and all(p.get("id") and p.get("criterion") and p.get("stage") for p in items)
    )
    return dict(
        stage="R10",
        pass_=ok,
        frozen_predictions_count=len(items),
        frozen_sha256=E.sha(pf),
        **base,
    )


CHECKS = {
    "R01": check_r01,
    "R02": check_r02,
    "R03": check_r03,
    "R04": check_r04,
    "R05": check_r05,
    "R06": check_r06,
    "R07": check_r07,
    "R08": check_r08,
    "R09": check_r09,
    "R10": check_r10,
}


def run_one(stage):
    res = CHECKS[stage]()
    res["pass"] = bool(res.pop("pass_"))
    out_path = DR / f"{stage}_CHECK.json"
    if (D / f"{stage}.md").exists():
        out_path = D / f"{stage}_CHECK.json"
    C.write(out_path, res)
    print(f"CHECK165 {stage}: pass={res['pass']}", flush=True)
    if not res["pass"]:
        sys.exit(2)


def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    if arg == "all":
        for s in sorted(CHECKS):
            run_one(s)
    else:
        run_one(arg)


if __name__ == "__main__":
    main()
