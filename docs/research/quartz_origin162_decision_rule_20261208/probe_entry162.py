#!/usr/bin/env python3
"""R01 probe: what a move's entry segment is made of, per lane, on the Origin161 V2 bundle (idle machine).

For each lane: the first 32 Origin159 test roots, one CPU-budgeted search per root at the lane's Origin160 C09
budget C(32) with the frozen hidden-32 network (QUARTZ161_V2=1). Recorded per query: the model read and parse
CPU (model_load_cpu_ns), the whole entry CPU (initialization_cpu_ns), the CPU at stop and the budget.
Output RUN/probe162/ENTRY162.json (science compute, typed in the cost receipt)."""

import gzip
import json
import statistics as st
import sys
import time

import engine162 as E

OUT = E.RUN / "probe162"


def budget_of(lane):
    with gzip.open(E.RUN160 / "games160" / f"{lane}.json.gz", "rt") as f:
        return int(json.load(f)["cpu_budget_ns"])


def main(roots=32):
    E.protocol_log("lifetime")
    E.bind_binary(
        E.BINARY161,
        E.BINARY161_SHA,
        kernel="transposed",
        extra_env={"QUARTZ161_V2": "1"},
    )
    native = E.Native(OUT / "logs" / "entry162.jsonl")
    rows, cpu0 = {}, time.process_time_ns()
    try:
        for lane in E.lanes():
            with gzip.open(E.OUT159 / "data" / lane / "test.rows.json.gz", "rt") as f:
                test = json.load(f)[:roots]
            budget, frozen = budget_of(lane), str(E.frozen_model(lane))
            recs = []
            for k, row in enumerate(test):
                native.open(lane, row["history"], features=False)
                r = native.cpu(frozen, budget, E.seed("entry162", lane, k))
                recs.append(
                    dict(
                        load=r["model_load_cpu_ns"],
                        init=r["initialization_cpu_ns"],
                        used=r["cpu_used_at_stop_ns"],
                        iterations=r["iterations"],
                    )
                )
                native.forget()
            rows[lane] = dict(
                budget_ns=budget,
                model_bytes=r["model_bytes"],
                queries=len(recs),
                load_over_budget_median=st.median(x["load"] / budget for x in recs),
                init_over_budget_median=st.median(x["init"] / budget for x in recs),
                load_over_init_median=st.median(
                    x["load"] / max(1, x["init"]) for x in recs
                ),
                simulations_median=st.median(x["iterations"] for x in recs),
                records=recs,
            )
            print(
                "ENTRY162",
                lane,
                budget,
                rows[lane]["model_bytes"],
                round(rows[lane]["load_over_budget_median"], 3),
                round(rows[lane]["init_over_budget_median"], 3),
                round(rows[lane]["load_over_init_median"], 3),
                flush=True,
            )
    finally:
        life = native.close()
    E.write(
        OUT / "ENTRY162.json",
        dict(
            schema="origin162_entry_probe/v1",
            roots=roots,
            lanes=rows,
            life=life,
            loadavg=open("/proc/loadavg").read().split()[:3],
            allin_cpu_ns=time.process_time_ns() - cpu0 + life["cpu_ns"],
            producer_sha256=E.sha(__file__),
        ),
    )


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 32)
