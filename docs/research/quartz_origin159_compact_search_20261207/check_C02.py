#!/usr/bin/env python3
"""C02: native width family and transposed kernel.

Checks: native unit tests (log), header acceptance of every declared width and rejection
of undeclared widths (3, 64) by the Origin159 binary, parameter-count identity of the
trained student files, kernel value identity (1,104 queries), and the single-run cost
summary typed against both the Origin157/158 binary and the in-binary reference kernel.
"""

import json
import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

import common159 as C
import engine159 as E
import research159 as R

RUN = C.RUN
WORK = RUN / "c02_width_check"
LANE = "tictactoe"


def synthetic(width, actions, path):
    rng = np.random.default_rng(width)
    parts = [
        rng.uniform(-0.1, 0.1, size).astype("<f4").tobytes()
        for size in (width * 256, width, actions * width, actions, width, 1)
    ]
    path.write_bytes(
        b"QZ139MLP" + struct.pack("<III", 256, width, actions) + b"".join(parts)
    )
    return path


def bind_probe(model, tag):
    native = E.Native(WORK / f"probe_{tag}.jsonl")
    try:
        native.open(LANE, [], features=False)
        result = native.fixed(str(model), 8, E.seed("c02", tag))
        return dict(accepted=True, iterations=result["iterations"])
    except Exception as exc:  # the native binary refuses the model
        return dict(accepted=False, error=str(exc)[:300])
    finally:
        try:
            native.close()
        except Exception as exc:
            print("close after refusal:", str(exc)[:120], flush=True)


def main():
    R.guard()
    R.bind()
    WORK.mkdir(parents=True, exist_ok=True)
    checks = {}
    log = Path("/home/cosmosapjw/quantum/research/quartz159_libtest.log").read_text()
    m = re.findall(r"test result: ok\. (\d+) passed; (\d+) failed", log)
    checks["native_unit_tests"] = dict(
        results=[tuple(map(int, x)) for x in m],
        ok=bool(m) and all(int(f) == 0 for _, f in m) and sum(int(p) for p, _ in m) > 0,
    )
    actions = struct.unpack("<III", E.frozen_model(LANE).read_bytes()[8:20])[2]
    probes = {}
    for width in E.WIDTHS:
        student = R.OUT / "models" / LANE / f"w{width}_F_s1595101.bin"
        raw = student.read_bytes()
        hidden = struct.unpack("<III", raw[8:20])[1]
        probes[f"student_w{width}"] = dict(
            **bind_probe(student, f"w{width}"),
            hidden=hidden,
            parameters=(len(raw) - 20) // 4,
            parameter_identity=(len(raw) - 20) // 4
            == E.parameter_count(width, actions),
        )
    for width in (3, 64):
        probes[f"synthetic_w{width}"] = bind_probe(
            synthetic(width, actions, WORK / f"synthetic_w{width}.bin"), f"syn{width}"
        )
    checks["width_acceptance"] = all(
        probes[f"student_w{w}"]["accepted"]
        and probes[f"student_w{w}"]["parameter_identity"]
        for w in E.WIDTHS
    )
    checks["undeclared_widths_refused"] = (
        not probes["synthetic_w3"]["accepted"]
        and not probes["synthetic_w64"]["accepted"]
    )
    kernel = C.read(RUN / "kernel_check159/KERNEL_IDENTITY159.json")
    checks["kernel_identity"] = dict(
        queries=kernel["total_queries"],
        equal=kernel["all_reference_equal"] and kernel["all_transposed_equal"],
    )
    cost = C.read(RUN / "cost_probe159/COST_SUMMARY159.json")
    fam = {}
    for lane, row in cost["lanes"].items():
        c = row["c_iter_us"]
        fam.setdefault(E.family(lane), []).append(
            1 - c["transposed159"] / c["binary157"]
        )
    vs157 = {f: float(np.mean(v)) for f, v in fam.items()}
    checks["single_run_costs"] = dict(
        c_iter_saving_transposed_vs_reference159_macro=cost["c_iter_saving_macro"][
            "six_family_macro"
        ],
        c_iter_saving_transposed_vs_binary157_macro=float(
            np.mean(list(vs157.values()))
        ),
        c_iter_saving_transposed_vs_binary157_families=vs157,
        evaluator_share_reference_macro=cost["evaluator_share_reference_macro"][
            "six_family_macro"
        ],
        evaluator_share_transposed_macro=cost["evaluator_share_transposed_macro"][
            "six_family_macro"
        ],
        forward_speedup_macro=cost["forward_speedup_macro"]["six_family_macro"],
        status="single run under load; replaced by interleaved paired timing in C08",
    )
    diff = subprocess.check_output(
        ["git", "diff", "--stat", C.PARENT, "HEAD", "--", *C.SOURCE_PATHS],
        cwd=C.ROOT,
        text=True,
    )
    checks["source_diff_stat"] = (
        diff.strip().splitlines()[-1] if diff.strip() else "none"
    )
    passed = (
        checks["native_unit_tests"]["ok"]
        and checks["width_acceptance"]
        and checks["undeclared_widths_refused"]
        and checks["kernel_identity"]["equal"]
    )
    value = dict(
        stage="C02",
        checks=checks,
        probes=probes,
        binary=dict(path=str(E.BINARY159), sha256=E.sha(E.BINARY159)),
    )
    value["pass"] = bool(passed)
    C.write(RUN / "pending_stage_drafts/C02_CHECK.json", value)
    print(
        "C02_CHECK",
        json.dumps(dict(passed=passed, checks=checks), default=str)[:3000],
        flush=True,
    )


if __name__ == "__main__":
    main()
