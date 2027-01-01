#!/usr/bin/env python3
"""Collect the numbers the Origin159 figures draw into one compact JSON (no recomputation)."""

import json
from pathlib import Path

D = Path(__file__).resolve().parent
RUN = D.parents[3] / "quartz_origin159_compact_search_run_20261207"
OUT = RUN / "learning159"


def read(p):
    return json.loads(Path(p).read_text())


def vc(x):
    return (
        None
        if x is None
        else [round(x["value"], 6), round(x["ci95"][0], 6), round(x["ci95"][1], 6)]
    )


def main():
    a = read(OUT / "ANALYSIS159.json")
    fig = dict(lanes=len(a["lanes"]))
    fig["levels"] = {
        k: {n: vc(v) for n, v in d.items()} for k, d in a["levels"].items()
    }
    fig["m1"] = {
        w: {n: vc(d[n]) for n in ("8", "32", "128", "512")}
        for w, d in a["M1_equal_iterations_vs_w32_student"].items()
    }
    fig["m2"] = {
        w: {n: vc(d[n]) for n in ("32", "128")}
        for w, d in a["M2_equal_cpu_vs_w32_student"].items()
    }
    fig["vs_frozen"] = {
        w: {n: vc(d[n]) for n in ("8", "32", "128", "512")}
        for w, d in a["students_vs_frozen32"].items()
    }
    fig["direct_vs_w32"] = {
        w: vc(d["direct_policy"])
        for w, d in a["M1_equal_iterations_vs_w32_student"].items()
    }
    if a.get("games"):
        fig["games"] = {
            k: [
                round(v["score"], 6),
                round(v["ci95"][0], 6),
                round(v["ci95"][1], 6),
                v["completed"],
                v["games"],
            ]
            for k, v in a["games"].items()
        }
    fig["arms"] = {
        k: {n: vc(d[n]) for n in ("32", "128")} for k, d in a["target_arms"].items()
    }
    c6 = (
        read(RUN / "pending_stage_drafts/C06_CHECK.json")
        if (RUN / "pending_stage_drafts/C06_CHECK.json").exists()
        else read(D / "C06_CHECK.json")
    )
    fig["bytes_macro"] = {
        w: round(s["family_macro_bytes"], 1) for w, s in c6["size_macro"].items()
    }
    fig["test_ce"] = {w: round(s["test_ce"], 5) for w, s in c6["fit_macro"].items()}
    for panel in ("kernel", "width"):
        p = RUN / "timing159" / panel / "TIMING159.json"
        if p.exists():
            t = read(p)
            fig["timing_" + panel] = dict(
                ratio={
                    k: {
                        n: [
                            round(r["ratio"], 5),
                            round(r["ci95"][0], 5),
                            round(r["ci95"][1], 5),
                        ]
                        for n, r in rows.items()
                    }
                    for k, rows in t["macro"].items()
                },
                bind_bytes=[
                    [l, n, s["bytes"][n], s["bind_cpu_ns"][n]]
                    for l, s in t["lanes"].items()
                    for n in s["bytes"]
                ],
                load=[t["load_at_start"][0], t["load_at_end"][0]],
            )
    r01 = read(D / "R01_CHECK.json")["measured_forward_share"]
    fig["forward_share"] = {
        l: round(v["transposed"]["forward_share"], 5) for l, v in r01.items()
    }
    for name in ("FD_GATE159", "FD_GATE159_softplus"):
        v = read(RUN / "fd_gate159" / (name + ".json"))
        fig[name] = {
            lane: {
                h: {
                    e: [round(x, 12) for x in r["relative_error"][e]]
                    for e in r["relative_error"]
                }
                for h, r in hs.items()
            }
            for lane, hs in v["lanes"].items()
        }
    head = RUN / "head159/HEAD_ANALYSIS159.json"
    if head.exists():
        fig["head"] = {
            mode: {
                f"{c['candidate']}|{c['baseline']}": dict(
                    cpu=vc(c["cpu_saving"]), ce=vc(c["test_ce_gain"])
                )
                for c in comps
            }
            for mode, comps in read(head)["comparisons"].items()
        }
    reg = RUN / "regime159/REGIME159.json"
    if reg.exists():
        fig["regime"] = {
            k: [
                s["reach_half_share"],
                s["init_only"],
                s["iterations_quantiles"]["5"],
                s["iterations_quantiles"]["50"],
            ]
            for k, s in read(reg)["summary"].items()
        }
    text = json.dumps(fig, sort_keys=True, separators=(",", ":"))
    (OUT / "FIGDATA159.json").write_text(text + "\n")
    print("FIGDATA159", len(text))


if __name__ == "__main__":
    main()
