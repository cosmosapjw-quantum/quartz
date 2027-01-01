#!/usr/bin/env python3
"""C07 diagnosis of the E4 mismatches: does a fixed-N decision depend on the searches run before it in the same
opened root (session state), and does it depend on the executable?

Per lane: the first R test roots; three students of the lane (L-w2, L-w32, KS-w8, seed 1595101) and the frozen
network; N = 32 and 128 with the Origin159 evaluation seeds. Four sequences per executable, each in its own native
process: forward (models in order, as Origin161 C07 would see a 66-model rotation), backward, each model alone in a
fresh process per root ("isolated"), and forward twice in the same opened root ("repeat"). Executables: the Origin161
release with QUARTZ161_V2=1 (V2) and the C02 executable with QUARTZ161_V2=1, QUARTZ162_LAZY_TT=1, QUARTZ162_TIE=last
(the C06-C07 configuration, "V2L"). Output: RUN/probe162/order/<lane>.json with every chosen move.
usage: probe_order162.py LANE [ROOTS]
"""

import json
import sys

import engine162 as E

L = E.L
SEED = 1595101
BUDGETS = (32, 128)


def models(lane):
    base = E.OUT161 / "c04" / lane
    out = [("frozen", str(E.frozen_model(lane)))]
    for name in (f"L_w2_s{SEED}", f"L_w32_s{SEED}", f"KS_w8_s{SEED}"):
        out.append((name, str(base / (name + ".bin"))))
    return out


def bind(arm):
    if arm == "V2":
        E.bind_binary(
            E.BINARY161,
            E.BINARY161_SHA,
            kernel="transposed",
            extra_env={"QUARTZ161_V2": "1"},
        )
    else:
        E.bind_binary(
            E.BINARY162,
            E.read(E.RUN / "native162" / "BUILD162.json")["sha256"],
            kernel="transposed",
            extra_env={
                "QUARTZ161_V2": "1",
                "QUARTZ162_LAZY_TT": "1",
                "QUARTZ162_TIE": "last",
            },
        )


def run(lane, rows, arm, order, mode):
    bind(arm)
    log = E.RUN / "probe162" / "order" / "logs" / f"{lane}-{arm}-{mode}.jsonl"
    out = {}
    native = E.Native(log)
    try:
        for row in rows:
            if mode == "isolated":
                native.close()
                native = E.Native(log)
            native.open(lane, row["history"], features=False)
            passes = 2 if mode == "repeat" else 1
            for p in range(passes):
                for name, path in order:
                    for n in BUDGETS:
                        r = native.fixed(
                            path,
                            n,
                            L.stable_seed("origin159", "eval", lane, row["id"], n),
                        )
                        out[f"{row['id']}|{name}|{n}|{p}"] = r["chosen"]["move_id"]
            native.forget()
    finally:
        native.close()
    return out


def main(lane, count):
    import gzip

    with gzip.open(E.OUT159 / "data" / lane / "test.rows.json.gz", "rt") as f:
        rows = json.load(f)[:count]
    ms = models(lane)
    result = {}
    for arm in ("V2", "V2L"):
        result[arm] = dict(
            forward=run(lane, rows, arm, ms, "forward"),
            backward=run(lane, rows, arm, ms[::-1], "backward"),
            isolated=run(lane, rows, arm, ms, "isolated"),
            repeat=run(lane, rows, arm, ms, "repeat"),
        )
    old = E.read(E.OUT161 / "frontier161" / f"{lane}.json")
    import numpy as np

    a = np.load(E.OUT161 / "frontier161" / f"{lane}.npz")
    c07 = {}
    for row_index, row in enumerate(rows):
        for name, _ in ms:
            if name in old["models"]:
                k = old["models"].index(name)
                for j, n in enumerate(BUDGETS):
                    c07[f"{row['id']}|{name}|{n}|0"] = int(
                        a["test__chosen"][k, j, row_index]
                    )
    summary = {}
    ref = result["V2"]["isolated"]
    for arm, seqs in result.items():
        for mode, d in seqs.items():
            keys = [k for k in d if k.endswith("|0")]
            summary[f"{arm}_{mode}_vs_V2_isolated"] = sum(d[k] != ref[k] for k in keys)
            if mode == "repeat":
                summary[f"{arm}_repeat_second_vs_first"] = sum(
                    d[k] != d[k[:-1] + "1"] for k in keys
                )
            summary[f"{arm}_{mode}_vs_C07"] = sum(
                d[k] != c07[k] for k in keys if k in c07
            )
    summary["queries_per_sequence"] = len(rows) * len(ms) * len(BUDGETS)
    summary["c07_comparable"] = len(c07)
    value = dict(
        schema="origin162_order_probe/v1",
        lane=lane,
        roots=[r["id"] for r in rows],
        models=[m[0] for m in ms],
        summary=summary,
        chosen=result,
        c07=c07,
        producer_sha256=E.sha(__file__),
    )
    E.write(E.RUN / "probe162" / "order" / f"{lane}.json", value)
    print("ORDER162", lane, json.dumps(summary), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 16)
