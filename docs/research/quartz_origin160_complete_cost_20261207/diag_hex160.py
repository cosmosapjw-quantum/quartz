#!/usr/bin/env python3
"""C05 diagnostic: which package-V switch makes hex5 with the width-2 student slower?

hex5, Origin159 student w2_F_s1595101 (and w32 as a control), test roots 0-15, fixed N in {32, 128},
three repeats, arms: V off, each single switch, package V. Reports the median over roots of the
minimum CPU over repeats. Diagnostic only; not part of the pre-registered panels.
"""

import gzip
import json

import numpy as np

import engine160 as E

ARMS = {
    "v_off": {},
    "POLL": {"QUARTZ160_POLL": "deadline"},
    "FAST": {"QUARTZ160_FAST": "1"},
    "HASH": {"QUARTZ160_HASH": "fx"},
    "FEATURES": {"QUARTZ160_FEATURES": "table"},
    "V": {"QUARTZ160_V": "1"},
}


def main(lane="hex5"):
    E.protocol_log("lifetime")
    with gzip.open(E.OUT159 / "data" / lane / "test.rows.json.gz", "rt") as f:
        roots = json.load(f)[:16]
    out = {}
    for width in (2, 32):
        model = str(E.OUT159 / "models" / lane / f"w{width}_F_s1595101.bin")
        natives = {}
        for arm, env in ARMS.items():
            E.bind_binary(E.BINARY160, None, kernel="transposed", extra_env=env)
            natives[arm] = E.Native(
                E.RUN / "diagnostics160" / "logs" / f"{lane}-{arm}-w{width}.jsonl"
            )
        cpu = {arm: np.zeros((len(roots), 2, 3)) for arm in ARMS}
        its = {arm: np.zeros((len(roots), 2)) for arm in ARMS}
        try:
            for arm, nat in natives.items():
                nat.open(lane, roots[0]["history"], features=False)
                nat.fixed(model, 8, 1)
            for i, root in enumerate(roots):
                for j, n in enumerate((32, 128)):
                    for rep in range(3):
                        for arm, nat in natives.items():
                            nat.open(lane, root["history"], features=False)
                            r = nat.fixed(
                                model, n, E.seed("diag-hex", lane, root["id"], n, rep)
                            )
                            cpu[arm][i, j, rep] = r["cpu_used_at_stop_ns"]
                            its[arm][i, j] = r["iterations"]
                            nat.forget()
        finally:
            for nat in natives.values():
                nat.close()
        out[f"w{width}"] = {
            arm: dict(
                median_ms_N32=float(np.median(c.min(2)[:, 0]) / 1e6),
                median_ms_N128=float(np.median(c.min(2)[:, 1]) / 1e6),
            )
            for arm, c in cpu.items()
        }
    E.write(E.RUN / "diagnostics160" / f"DIAG_{lane}.json", out)
    print("DIAG160", json.dumps(out))


if __name__ == "__main__":
    main()
