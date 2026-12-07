#!/usr/bin/env python3
"""Independent checks of the Origin162 theory-stage numbers (recomputed from the raw probe files, not from the
producers' summaries). usage: check_R162.py STAGE  -> RUN/pending_stage_drafts/STAGE_CHECK.json"""
import json
import re
import statistics as st
import sys

import common162 as C

P = C.RUN / "probe162"


def perf_shares(path):
    shares = {}
    for line in path.read_text().splitlines():
        m = re.match(r"\s+([0-9.]+)%\s+\[\.\]\s+(.*\S)", line)
        if m:
            shares[m.group(2)[:80]] = float(m.group(1))
    return shares


def r01():
    entry = C.read(P / "ENTRY162.json")
    out, problems = {}, []
    loads = [r["load"] for lane in entry["lanes"].values() for r in lane["records"]]
    shares = {lane: st.median(r["init"] / v["budget_ns"] for r in v["records"]) for lane, v in entry["lanes"].items()}
    out["queries"] = len(loads)
    out["model_load_nonzero"] = sum(x != 0 for x in loads)
    out["entry_share_range"] = [min(shares.values()), max(shares.values())]
    out["entry_share_go5_cn"] = shares["go5_cn"]
    for lane, v in entry["lanes"].items():
        if abs(v["init_over_budget_median"] - shares[lane]) > 1e-12:
            problems.append(("entry share", lane))
    perf = {}
    for copies in (1, 8):
        d = C.read(P / "entryperf" / f"c{copies}.json")
        perf[copies] = dict(init_median_ns=st.median(r["init_median_ns"] for r in d["results"]),
                            copies=len(d["results"]), queries=d["queries"],
                            shares={k: v for k, v in perf_shares(P / "entryperf" / f"c{copies}.perf.txt").items() if v >= 4.0})
        if abs(perf[copies]["init_median_ns"] - d["init_median_over_copies_ns"]) > 1e-9:
            problems.append(("entry median", copies))
    out["perf"] = perf
    out["ratio_8_over_1"] = perf[8]["init_median_ns"] / perf[1]["init_median_ns"]
    ok = out["model_load_nonzero"] == 0 and out["queries"] == 23 * 32 and not problems
    return out, problems, ok


def r02():
    d = C.read(P / "R02_PILOT162.json")
    rules, budgets = d["rules"], d["budgets"]
    out, problems = {}, []
    import numpy as np
    for n in budgets:
        for rule in rules:
            fam = {}
            for lane, v in d["lanes"].items():
                fam.setdefault(C_family(lane), []).append(float(np.mean(v["raw"][f"{rule}_N{n}"])))
            out[f"{rule}_N{n}_macro"] = float(np.mean([np.mean(x) for x in fam.values()]))
        for rule in ("prior", "q"):
            out[f"{rule}_minus_last_N{n}_macro"] = out[f"{rule}_N{n}_macro"] - out[f"last_N{n}_macro"]
        out[f"tied_N{n}"] = sum(int(np.sum(np.asarray(v["raw"][f"tied_N{n}"]) > 1)) for v in d["lanes"].values())
        out[f"override_N{n}"] = sum(int(np.sum(v["raw"][f"override_N{n}"])) for v in d["lanes"].values())
        for lane, v in d["lanes"].items():
            for rule in rules:
                if abs(float(np.mean(v["raw"][f"{rule}_N{n}"])) - v["summary"][f"{rule}_N{n}"]) > 1e-12:
                    problems.append((lane, rule, n))
    out["positions"] = sum(len(v["raw"][f"last_N{budgets[0]}"]) for v in d["lanes"].values())
    return out, problems, not problems


def C_family(lane):
    for f in ("chess", "connect4", "go", "gomoku", "hex", "tictactoe"):
        if f in lane or (f == "connect4" and "connect4" in lane) or (f == "gomoku" and lane.startswith(("gomoku", "rapfi"))):
            return "gomoku" if lane.startswith(("gomoku", "rapfi")) else f
    return lane


CHECKS = {"R01": r01, "R02": r02}


def main(stage):
    out, problems, ok = CHECKS[stage]()
    value = dict(stage=stage, checks=out, problems=problems, **{"pass": bool(ok)})
    C.write(C.RUN / "pending_stage_drafts" / f"{stage}_CHECK.json", value)
    print(f"{stage}_CHECK", json.dumps(dict(passed=ok, problems=problems))[:400], json.dumps(out)[:1200])


if __name__ == "__main__":
    main(sys.argv[1])
