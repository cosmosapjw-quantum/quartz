#!/usr/bin/env python3
"""C05 diagnostic (second step): where the extra CPU of QUARTZ160_FAST appears for hex5 / width 2.

Runs 8 test roots at N = 32 with V off and with FAST and records the receipt split: entry
(initialization) CPU, CPU at stop, and the observer's search/forward CPU where measured.
"""

import gzip
import json

import engine160 as E


def main(lane="hex5", width=2):
    E.protocol_log("lifetime")
    with gzip.open(E.OUT159 / "data" / lane / "test.rows.json.gz", "rt") as f:
        roots = json.load(f)[:8]
    model = str(E.OUT159 / "models" / lane / f"w{width}_F_s1595101.bin")
    out = {}
    for arm, env in (("v_off", {}), ("FAST", {"QUARTZ160_FAST": "1"})):
        E.bind_binary(E.BINARY160, None, kernel="transposed", extra_env=env)
        nat = E.Native(E.RUN / "diagnostics160" / "logs" / f"b-{lane}-{arm}.jsonl")
        rows = []
        try:
            nat.open(lane, roots[0]["history"], features=False)
            nat.fixed(model, 8, 1)
            for root in roots:
                nat.open(lane, root["history"], features=False)
                r = nat.fixed(model, 32, E.seed("diag-hex-b", lane, root["id"]))
                m = r["memory"]
                rows.append(
                    dict(
                        init=r["initialization_cpu_ns"],
                        used=r["cpu_used_at_stop_ns"],
                        post=r["post_stop_cpu_ns"],
                        search=m.get("search_cpu_ns"),
                        forward=m.get("physical_forward_cpu_ns"),
                        wrapper=m.get("wrapper_overhead_cpu_ns"),
                        calls=r["evaluator_calls"],
                        its=r["iterations"],
                        lifecycle=m.get("native_lifecycle_cpu_ns"),
                        tree_drop=r.get("tree_drop_cpu_ns"),
                        retire=r.get("retirement_cpu_ns"),
                    )
                )
                nat.forget()
        finally:
            nat.close()
        out[arm] = rows
    E.write(E.RUN / "diagnostics160" / f"DIAG_{lane}_w{width}_split.json", out)
    for arm, rows in out.items():
        print(arm, [{k: v for k, v in r.items()} for r in rows[:3]])


if __name__ == "__main__":
    main()
