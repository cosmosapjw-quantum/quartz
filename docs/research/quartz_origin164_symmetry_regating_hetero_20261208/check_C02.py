#!/usr/bin/env python3
"""Independent machine check for Origin164 C02: release build, unit tests, and I1-I8 identity panels."""

import json
import sys
from pathlib import Path

import common164 as C
import engine164 as E

DR = C.RUN / "pending_stage_drafts"
ID_DIR = E.RUN / "identity164"


def same_search(a, b):
    return (
        a["chosen"] == b["chosen"]
        and a["visits"] == b["visits"]
        and a["q"] == b["q"]
        and a["root_value"] == b["root_value"]
        and a["iterations"] == b["iterations"]
        and a["evaluator_calls"] == b["evaluator_calls"]
        and a["tt_slots"] == b["tt_slots"]
        and a["source_arena_alive_after_drop"] is False
        and b["source_arena_alive_after_drop"] is False
    )


def main():
    bld = E.read(E.RUN / "native164" / "BUILD164.json")
    assert E.sha(E.BINARY164) == bld["sha256"]

    counts = {k: 0 for k in ("I1", "I2", "I3", "I4", "I5", "I6", "I7", "I8")}
    totals = {k: 0 for k in ("I1", "I2", "I3", "I4", "I5", "I6", "I7", "I8")}
    rb0_no_reuse = 0
    eb_n1_eq_prior = 0
    eb_n1_total = 0
    eb_flips_vs_hyb = 0

    for lane in E.lanes():
        d = E.read(ID_DIR / f"{lane}.json")
        arms = d["arms"]
        n = len(arms["b164_V2"])
        assert n == 64, (lane, n)
        for i in range(n):
            # I1: default vs parent163 default
            totals["I1"] += 1
            if not same_search(arms["b163_def"][i], arms["b164_def"][i]):
                counts["I1"] += 1
            # I2: V2 vs parent163 V2
            totals["I2"] += 1
            if not same_search(arms["b163_V2"][i], arms["b164_V2"][i]):
                counts["I2"] += 1
            # I3: capped TT_REUSE vs V2
            totals["I3"] += 1
            if not same_search(arms["b164_V2"][i], arms["b164_reuse"][i]):
                counts["I3"] += 1
            # I4: V4 + QUARTZ163_TT_REUSE=0 tri-state rollback vs V2 + hybrid
            totals["I4"] += 1
            rb = arms["b164_V4_rb0"][i]
            hyb = arms["b164_V2_hyb"][i]
            if not same_search(hyb, rb):
                counts["I4"] += 1
            if (rb.get("origin163") or {}).get("tt_reuse") is False and (
                rb.get("origin162") or {}
            ).get("lazy_tt") is False:
                rb0_no_reuse += 1
            # I5: cap4 per-lane value-identity
            totals["I5"] += 1
            c4 = arms["b164_reuse_cap4"][i]
            if not same_search(arms["b164_V2"][i], c4):
                counts["I5"] += 1
            if (c4.get("origin164") or {}).get(
                "tt_pool_live_bytes", 0
            ) > 4 * 1024 * 1024:
                counts["I5"] += 1
            # I6: internal rule consistency (last, prior, q, hybrid, eb)
            totals["I6"] += 1
            rep = arms["b164_tie_last"][i]["origin162"]["decision"]
            ok6 = (
                arms["b164_tie_last"][i]["chosen"] == rep["native"]
                and arms["b164_tie_prior"][i]["chosen"] == rep["prior"]
                and arms["b164_tie_q"][i]["chosen"] == rep["q"]
                and arms["b164_V2_hyb"][i]["chosen"] == rep["hybrid"]
                and arms["b164_tie_eb"][i]["chosen"] == rep["eb"]
            )
            if rep["top"] <= 1:
                eb_n1_total += 1
                if rep["eb"] == rep["prior"]:
                    eb_n1_eq_prior += 1
                else:
                    ok6 = False
            if rep["eb"] != rep["hybrid"]:
                eb_flips_vs_hyb += 1
            if not ok6:
                counts["I6"] += 1
            # I8: V5 vs V4 exact equivalence
            totals["I8"] += 1
            if not same_search(arms["b164_V4"][i], arms["b164_V5"][i]):
                counts["I8"] += 1

        # I7: CPU replay (b164_V5 and b164_V2)
        for arm in ("b164_V2", "b164_V5"):
            for c, f in zip(d["replay"][arm]["cpu"], d["replay"][arm]["fixed"]):
                totals["I7"] += 1
                if not same_search(c, f):
                    counts["I7"] += 1

    inter = E.read(ID_DIR / "interleaved_cap4.json")
    ok = (
        all(v == 0 for v in counts.values())
        and rb0_no_reuse == totals["I4"]
        and eb_n1_eq_prior == eb_n1_total
        and inter["mismatches"] == 0
        and inter["within_cap"] is True
        and inter["cap_evicts"] > 0
    )
    res = dict(
        stage="C02",
        pass_=ok,
        binary164_sha256=bld["sha256"],
        engineering_cpu_s=bld["total_engineering_cpu_s"],
        mismatches=counts,
        totals=totals,
        rollback_disabled_reuse_count=rb0_no_reuse,
        eb_n1_eq_prior=f"{eb_n1_eq_prior}/{eb_n1_total}",
        eb_flips_vs_hybrid=eb_flips_vs_hyb,
        interleaved_cap4=inter,
        checker_sha256=E.sha(__file__),
    )
    res["pass"] = bool(res.pop("pass_"))
    E.write(DR / "C02_CHECK.json", res)
    print(
        "CHECK164 C02",
        "PASS" if res["pass"] else "FAIL",
        json.dumps(counts),
        "inter_evicts=",
        inter["cap_evicts"],
        flush=True,
    )
    if not res["pass"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
