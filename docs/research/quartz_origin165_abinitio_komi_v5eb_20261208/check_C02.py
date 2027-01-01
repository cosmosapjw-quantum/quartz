#!/usr/bin/env python3
"""Independent machine check for Origin165 C02: release build, unit tests, and I1-I6 + replay identity panels."""

import sys

import common165 as C
import engine165 as E

DR = C.RUN / "pending_stage_drafts"
ID_DIR = E.RUN / "identity165"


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
    bld = E.read(E.RUN / "native165" / "BUILD165.json")
    assert E.sha(E.BINARY165) == bld["sha256"]

    keys = ("I1", "I2", "I3", "I4", "I5", "I6", "V5eb_eq_V2eb", "Replay")
    counts = {k: 0 for k in keys}
    totals = {k: 0 for k in keys}
    rb0_no_reuse = 0
    rb0_zero_pool_bytes = 0
    eb_n1_eq_prior = 0
    eb_n1_total = 0

    for lane in E.lanes():
        d = E.read(ID_DIR / f"{lane}.json")
        arms = d["arms"]
        n = len(arms["b165_V2"])
        assert n == 64, (lane, n)
        for i in range(n):
            # I1: default vs parent164 default
            totals["I1"] += 1
            if not same_search(arms["b164_def"][i], arms["b165_def"][i]):
                counts["I1"] += 1
            # I2: V2 vs parent164 V2
            totals["I2"] += 1
            if not same_search(arms["b164_V2"][i], arms["b165_V2"][i]):
                counts["I2"] += 1
            # I3: capped TT_REUSE vs V2
            totals["I3"] += 1
            if not same_search(arms["b165_V2"][i], arms["b165_reuse"][i]):
                counts["I3"] += 1
            # I4: QUARTZ165_V5_EB=1 + QUARTZ163_TT_REUSE=0 tri-state rollback vs V2 + eb
            totals["I4"] += 1
            rb = arms["b165_V5eb_rb0"][i]
            v2eb = arms["b165_V2_eb"][i]
            if not same_search(v2eb, rb):
                counts["I4"] += 1
            o165 = rb.get("origin165") or {}
            o164 = rb.get("origin164") or {}
            if (
                o165.get("v5_eb_bundle") is True
                and o165.get("tt_reuse") is False
                and (rb.get("origin162") or {}).get("lazy_tt") is False
            ):
                rb0_no_reuse += 1
            if (
                int(o164.get("tt_pool_live_bytes", 0)) == 0
                and int(o164.get("tt_pool_hits", 0)) == 0
            ):
                rb0_zero_pool_bytes += 1
            # I5: QUARTZ165_V5_EB=1 + QUARTZ162_TIE=hybrid == QUARTZ164_V5=1
            totals["I5"] += 1
            if not same_search(arms["b165_V5"][i], arms["b165_V5eb_hyb"][i]):
                counts["I5"] += 1
            # V5_EB default == V2 + eb
            totals["V5eb_eq_V2eb"] += 1
            if not same_search(v2eb, arms["b165_V5eb"][i]):
                counts["V5eb_eq_V2eb"] += 1
            # I6: cap4 per-lane value-identity + internal tie consistency
            totals["I6"] += 1
            c4 = arms["b165_V5eb_cap4"][i]
            rep = arms["b165_tie_last"][i]["origin162"]["decision"]
            ok6 = (
                same_search(v2eb, c4)
                and int((c4.get("origin164") or {}).get("tt_pool_live_bytes", 0))
                <= 4 * 1024 * 1024
                and arms["b165_tie_last"][i]["chosen"] == rep["native"]
                and arms["b165_tie_prior"][i]["chosen"] == rep["prior"]
                and arms["b165_tie_q"][i]["chosen"] == rep["q"]
                and arms["b165_V5"][i]["chosen"] == rep["hybrid"]
                and arms["b165_V5eb"][i]["chosen"] == rep["eb"]
            )
            if rep["top"] <= 1:
                eb_n1_total += 1
                if rep["eb"] == rep["prior"]:
                    eb_n1_eq_prior += 1
                else:
                    ok6 = False
            if not ok6:
                counts["I6"] += 1

        for arm in ("b165_V2", "b165_V5eb"):
            for c, f in zip(d["replay"][arm]["cpu"], d["replay"][arm]["fixed"]):
                totals["Replay"] += 1
                if not same_search(c, f):
                    counts["Replay"] += 1

    inter = E.read(ID_DIR / "interleaved_cap4.json")
    ok = (
        bld["build_exit"] == 0
        and bld["unit_test_exit"] == 0
        and bld["unit_tests_failed"] == 0
        and all(v == 0 for v in counts.values())
        and rb0_no_reuse == totals["I4"]
        and rb0_zero_pool_bytes == totals["I4"]
        and eb_n1_eq_prior == eb_n1_total
        and inter["mismatches"] == 0
        and inter["within_cap"] is True
        and inter["cap_evicts"] > 0
    )
    res = dict(
        stage="C02",
        pass_=ok,
        binary165_sha256=bld["sha256"],
        unit_tests_passed=bld["unit_tests_passed"],
        engineering_cpu_s=bld["total_engineering_cpu_s"],
        mismatches=counts,
        totals=totals,
        rollback_disabled_reuse_count=rb0_no_reuse,
        rollback_zero_pool_count=rb0_zero_pool_bytes,
        eb_n1_eq_prior=dict(matched=eb_n1_eq_prior, total=eb_n1_total),
        interleaved_cap4=inter,
    )
    res["pass"] = bool(res.pop("pass_"))
    C.write(DR / "C02_CHECK.json", res)
    print(
        "CHECK165 C02:",
        res["pass"],
        "mismatches=",
        counts,
        "interleaved=",
        inter["within_cap"],
        "evicts=",
        inter["cap_evicts"],
    )
    if not res["pass"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
