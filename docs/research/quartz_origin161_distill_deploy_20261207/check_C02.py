#!/usr/bin/env python3
"""C02 check: build receipt, native tests, identity panel (every 161 arm against b160_V and b160_default),
switch receipts, and the width-64/128 root priors against a float64 forward of the same weights."""

import json
import math
import struct

import numpy as np

import common161 as C
import engine161 as E

FIELDS = ("chosen", "visits", "q", "root_value", "iterations", "evaluator_calls")


def forward64(path, x, legal):
    raw = open(path, "rb").read()
    d, h, a = struct.unpack("<III", raw[8:20])
    v = np.frombuffer(raw[20:], dtype="<f4").astype(np.float64)
    o = 0
    w1 = v[o : o + h * d].reshape(h, d)
    o += h * d
    b1 = v[o : o + h]
    o += h
    wp = v[o : o + a * h].reshape(a, h)
    o += a * h
    bp = v[o : o + a]
    o += a
    wv = v[o : o + h]
    o += h
    bv = v[o]
    z = np.maximum(w1 @ np.asarray(x, dtype=np.float64) + b1, 0.0)
    counts = {}
    for k in legal:
        counts[k] = counts.get(k, 0) + 1
    logits = np.array([wp[k] @ z + bp[k] - math.log(counts[k]) for k in legal])
    p = np.exp(logits - logits.max())
    return p / p.sum(), math.tanh(wv @ z + bv)


def main():
    build = C.read(C.RUN / "native161" / "BUILD161.json")
    tests = (C.RUN / "logs" / "libtest161.log").read_text()
    summary = [line for line in tests.splitlines() if line.startswith("test result:")]
    passed = sum(int(s.split(" passed")[0].split()[-1]) for s in summary)
    failed = sum(int(s.split(" failed")[0].split()[-1]) for s in summary)
    new_tests = [
        line
        for line in tests.splitlines()
        if "memory161_" in line and line.strip().endswith("ok")
    ]
    panel, wide_dev, receipts = {}, [], {}
    for lane in E.lanes():
        d = C.read(C.RUN / "identity161" / f"{lane}.json")
        ref = {(r["root"], r["model"], r["budget"]): r for r in d["arms"]["b160_V"]}
        ref0 = {
            (r["root"], r["model"], r["budget"]): r for r in d["arms"]["b160_default"]
        }
        for arm, recs in d["arms"].items():
            if arm.startswith("b160"):
                continue
            base = ref0 if arm == "b161_default" else ref
            eq = tot = 0
            for r in recs:
                key = (r["root"], r["model"], r["budget"])
                if key not in base:
                    continue  # width-64/128 models exist on the b161 arms only
                tot += 1
                eq += all(r[f] == base[key][f] for f in FIELDS)
            cell = panel.setdefault(arm, [0, 0])
            cell[0] += eq
            cell[1] += tot
            receipts.setdefault(arm, set()).add(
                (r.get("poll_mode"), json.dumps(r.get("origin161"), sort_keys=True))
            )
        # width extension: equality across the 161 arms and prior agreement with the float64 forward
        wide = {}
        for arm in ("b161_V", "b161_robust", "b161_resident", "b161_V2"):
            wide[arm] = {
                (r["root"], r["model"], r["budget"]): tuple(
                    json.dumps(r[f]) for f in FIELDS
                )
                for r in d["arms"][arm]
                if r["model"].endswith("identity161")
            }
        for arm in ("b161_robust", "b161_resident", "b161_V2"):
            panel.setdefault("wide_" + arm, [0, 0])
            for key, val in wide["b161_V"].items():
                panel["wide_" + arm][1] += 1
                panel["wide_" + arm][0] += wide[arm].get(key) == val
        for r in d["arms"]["b161_V"]:
            if r["model"].endswith("identity161") and "root_prior" in r:
                path = C.RUN / "identity161" / "models" / lane / f"{r['model']}.bin"
                p, v = forward64(path, r["x256"], r["legal"])
                prior = dict(r["root_prior"])
                native = np.array([prior[m] for m in r["legal_moves"]])
                wide_dev.append(
                    max(float(np.abs(native - p).max()), abs(r["root_nn_value"] - v))
                )
    checks = dict(
        build_recorded=build["sha256"] == C.sha(E.BINARY161) and build["exit"] == 0,
        native_tests_pass=failed == 0 and passed > 61 and "TEST_EXIT 0" in tests,
        new_controller_tests=len(new_tests) == 4,
        identity_all_arms=all(
            e == t and t == 1472
            for a, (e, t) in panel.items()
            if not a.startswith("wide_")
        ),
        wide_identity=all(
            e == t and t == 23 * 16 * 2 * 2
            for a, (e, t) in panel.items()
            if a.startswith("wide_")
        ),
        wide_prior_matches_forward=bool(wide_dev) and max(wide_dev) < 1e-4,
        robust_receipt=any(
            mode == "robust161_guard_cap_theta_half"
            for mode, _ in receipts["b161_robust"]
        ),
        v2_receipt=any('"v2_bundle": true' in blk for _, blk in receipts["b161_V2"]),
        resident_applied=any(
            '"residency_applied": true' in blk for _, blk in receipts["b161_resident"]
        ),
    )
    value = dict(
        stage="C02",
        checks=checks,
        identity={a: dict(equal=e, queries=t) for a, (e, t) in panel.items()},
        tests=dict(passed=passed, failed=failed, new=new_tests),
        wide_prior_max_abs=max(wide_dev) if wide_dev else None,
        receipts={a: sorted(map(list, v)) for a, v in receipts.items()},
        build=build,
    )
    value["pass"] = bool(all(checks.values()))
    C.write(C.RUN / "pending_stage_drafts/C02_CHECK.json", value)
    print(
        "C02_CHECK",
        json.dumps(
            dict(passed=value["pass"], checks=checks, identity=value["identity"])
        )[:2000],
        flush=True,
    )


if __name__ == "__main__":
    main()
