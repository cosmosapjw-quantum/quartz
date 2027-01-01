#!/usr/bin/env python3
"""Repeated fixed-512 native searches on one lane, used only as a perf(1) workload."""

import sys

import engine159 as E

if __name__ == "__main__":
    lane, label = sys.argv[1], sys.argv[2]
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    if label == "binary157":
        E.bind_binary(E.BINARY157, E.BINARY157_SHA)
    else:
        E.bind_binary(E.BINARY159)
    model = sys.argv[4] if len(sys.argv) > 4 else E.frozen_model(lane)
    panel = E.read(E.RUN158 / "learning158/PANEL158.json")
    native = E.Native(E.RUN / "profile159" / label / (lane + ".jsonl"))
    total = 0
    try:
        for rep in range(reps):
            for root in panel["lanes"][lane]["splits"]["calibration"]:
                native.open(
                    lane, root["history"], root["initial_options"], features=False
                )
                r = native.fixed(model, 512, E.seed("profile", lane, root["id"], rep))
                total += r["iterations"]
    finally:
        life = native.close()
    print(
        "PROFILE159",
        lane,
        label,
        "iterations",
        total,
        "native_cpu_s",
        life["cpu_ns"] / 1e9,
        flush=True,
    )
