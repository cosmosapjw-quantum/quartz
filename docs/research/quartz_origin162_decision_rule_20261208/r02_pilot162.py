#!/usr/bin/env python3
"""R02 pilot: typed regret of four final-move rules computed from the same V2 searches (frozen L-w32).

Roots: the first ROOTS of the 128 Origin161 calibration roots per lane, with the Origin160 2,048-iteration references
(the test roots stay for validation; a first run of this pilot on 64 test roots per lane, rules last/prior/q only, is
kept, disclosed, as R02_PILOT162_testroots_disclosed.json and is not used for any selection). One fixed-N search per
root and N in {32, 128} with root action scores (visits, Q) and the root prior (QUARTZ161_V2=1). The final move is
taken offline by four rules over the same root statistics (n* = the largest visit count):
  last   : the largest visit count, ties to the last edge in descending-prior order (the engine's rule);
  prior  : the largest visit count, ties to the highest prior, then the lowest move id (NEXT162 item 1);
  q      : the largest visit count, ties to the highest mean value Q, then prior, then id;
  hybrid : as q when n* >= 2 and as prior when n* <= 1.
Where the native choice differs from the offline last rule (a forced win found at the root, or equal priors stored
in a different order), every rule keeps the native choice and the case is counted. Typed regret = q* - qhat(chosen).
Per root it also records n*, the number of tied edges, the largest prior and the parity of the history length.
Output RUN/probe162/R02_PILOT162.json."""

import gzip
import json
import sys
import time

import numpy as np

import engine162 as E

OUT = E.RUN / "probe162"
BUDGETS = (32, 128)
RULES = ("last", "prior", "q", "hybrid")


def decide(scores, prior, rule):
    rows = [
        (s["move_id"], s["visits"], s.get("q"), prior.get(s["move_id"], 0.0))
        for s in scores
        if s.get("materialized", True)
    ]
    top = max(r[1] for r in rows)
    tied = [r for r in rows if r[1] == top]
    if rule == "hybrid":
        rule = "q" if top >= 2 else "prior"
    if rule == "last":
        order = sorted(rows, key=lambda r: -r[3])
        move = [r for r in order if r[1] == top][-1][0]
    elif rule == "prior":
        move = min(tied, key=lambda r: (-r[3], r[0]))[0]
    else:
        move = min(
            tied, key=lambda r: (-(r[2] if r[2] is not None else -9.0), -r[3], r[0])
        )[0]
    return move, len(tied), top


def calibration_set(lane, roots):
    with gzip.open(E.OUT159 / "data" / lane / "calibration.rows.json.gz", "rt") as f:
        rows = json.load(f)[:roots]
    with gzip.open(E.OUT160 / "reference_cal" / f"{lane}.json.gz", "rt") as f:
        ref = json.load(f)["records"][:roots]
    assert [r["id"] for r in ref] == [r["id"] for r in rows]
    return rows, ref


def lane_pilot(lane, roots):
    rows, ref = calibration_set(lane, roots)
    native = E.Native(OUT / "logs" / f"r02-{lane}.jsonl")
    frozen = str(E.frozen_model(lane))
    out = {f"{rule}_N{n}": [] for rule in RULES for n in BUDGETS}
    for key in ("tied", "override", "top"):
        out.update({f"{key}_N{n}": [] for n in BUDGETS})
    out.update(pmax=[], parity=[])
    try:
        for index, row in enumerate(rows):
            proxy = ref[index]["proxy"]
            qhat = {e["move_id"]: e["qhat"] for e in proxy["typed"]}
            native.open(lane, row["history"], features=False)
            for n in BUDGETS:
                r = native.fixed(
                    frozen, n, E.seed("r02pilot162", lane, row["id"], n), scores=True
                )
                prior = {
                    p["move_id"]: p["prob"] for p in r["root_evaluation"]["policy"]
                }
                chosen = r["chosen"]["move_id"]
                last, tied, top = decide(r["root_action_scores"], prior, "last")
                override = last != chosen
                for rule in RULES:
                    move = (
                        chosen
                        if override
                        else decide(r["root_action_scores"], prior, rule)[0]
                    )
                    out[f"{rule}_N{n}"].append(proxy["qstar"] - qhat[move])
                out[f"tied_N{n}"].append(tied)
                out[f"override_N{n}"].append(override)
                out[f"top_N{n}"].append(top)
                if n == BUDGETS[0]:
                    out["pmax"].append(max(prior.values()))
                    out["parity"].append(len(row["history"]) % 2)
            native.forget()
    finally:
        life = native.close()
    return out, life


def main(roots=64):
    E.protocol_log("lifetime")
    E.bind_binary(
        E.BINARY161,
        E.BINARY161_SHA,
        kernel="transposed",
        extra_env={"QUARTZ161_V2": "1"},
    )
    cpu0, lanes, lives = time.process_time_ns(), {}, {}
    for lane in E.lanes():
        out, life = lane_pilot(lane, roots)
        lives[lane] = life
        s = {k: float(np.mean(v)) for k, v in out.items() if k.split("_")[0] in RULES}
        s.update(
            {
                k: int(np.sum(np.asarray(v) > 1))
                for k, v in out.items()
                if k.startswith("tied")
            }
        )
        s.update(
            {k: int(np.sum(v)) for k, v in out.items() if k.startswith("override")}
        )
        s.update(
            {
                f"tied1_N{n}": int(
                    sum(
                        t > 1 and m <= 1
                        for t, m in zip(out[f"tied_N{n}"], out[f"top_N{n}"])
                    )
                )
                for n in BUDGETS
            }
        )
        lanes[lane] = dict(summary=s, raw=out)
        print(
            "R02",
            lane,
            " ".join(
                f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                for k, v in sorted(s.items())
            ),
            flush=True,
        )
    E.write(
        OUT / "R02_PILOT162.json",
        dict(
            schema="origin162_r02_pilot/v3",
            roots=roots,
            root_set="calibration 0..roots-1",
            budgets=list(BUDGETS),
            rules=list(RULES),
            lanes=lanes,
            lives=lives,
            producer_sha256=E.sha(__file__),
            allin_cpu_ns=time.process_time_ns()
            - cpu0
            + sum(v["cpu_ns"] for v in lives.values()),
        ),
    )


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 64)
