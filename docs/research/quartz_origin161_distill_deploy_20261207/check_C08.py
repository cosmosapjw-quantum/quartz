#!/usr/bin/env python3
"""C08 check: the gate build receipt and the deploy record, recomputed without gate161.

Build: exit codes 0, no failed native test, the built head equals the published remote head of the stage, the
binary SHA recorded (and compared with the C02 executable that produced C02-C07). Bundle: identity and rollback
from C02_CHECK; budget recounted from the raw V2 regime records; timing lower bound from TIMING161. Students: for
every lane with a choice below width 32, the three model files have the QZ139MLP header, width, input size, action
count, byte count and the SHA-256 of the C04 registry; the point ratio of L-w32 to student CPU at N = 128 equals the
gate's. The C08 record must carry the games criterion as pending.
"""

import json
import struct

import numpy as np

import common161 as C
import engine161 as E

SEEDS = (1595101, 1595103, 1595107)


def main():
    build = C.read(C.RUN / "native161" / "BUILD161_C08.json")
    dep = C.read(C.RUN / "deploy161" / "DEPLOY161_C08.json")
    c02 = C.read(C.D / "C02_CHECK.json")
    remote = C.git("ls-remote", "origin", "refs/heads/" + C.BRANCH).split()[0]
    problems = []
    recs = []
    for f in sorted((C.RUN / "regime161").glob("*.json")):
        if f.name != "REGIME161.json":
            for m in C.read(f)["models"].values():
                recs += m["records"]["V2"]
    over15 = sum(r["cpu_ns"] > 1.5 * r["budget_ns"] for r in recs) / len(recs)
    over3 = sum(r["cpu_ns"] > 3.0 * r["budget_ns"] for r in recs)
    timing = C.read(C.RUN / "timing161" / "TIMING161.json")["bundle_ratio_V_over_V2"][
        "128"
    ]["ci95"][0]
    bundle = dict(
        build=build["build_exit"] == 0
        and build["test_exit"] == 0
        and build["tests"]["failed"] == 0
        and build["head"] == build["remote_head"],
        identity=c02["identity"]["b161_V2"]["equal"] == 1472,
        budget=over15 <= 0.001
        and over3 == 0
        and all(r["iterations"] > 0 for r in recs),
        timing=timing >= 1.0,
        rollback=c02["identity"]["b161_default"]["equal"] == 1472,
    )
    if any(dep["bundle"]["criteria"][k] != v for k, v in bundle.items()):
        problems.append("bundle_criteria")
    if dep["bundle"]["criteria"]["games"] is not None or dep["bundle"]["level"] not in (
        "D1",
        "D2",
    ):
        problems.append("games_not_pending")
    students = {}
    for lane, s in dep["students"].items():
        if s["choice"]["width"] == 32:
            continue
        train = C.read(C.RUN / "learning161" / "c04" / lane / "TRAIN161.json")
        ok = True
        for seed in SEEDS:
            name = f"{s['choice']['arm']}_w{s['choice']['width']}_s{seed}"
            path = C.RUN / "learning161" / "c04" / lane / (name + ".bin")
            raw = path.read_bytes()
            d, h, a = struct.unpack("<III", raw[8:20])
            ok &= (
                raw[:8] == b"QZ139MLP"
                and d == 256
                and h == s["choice"]["width"]
                and a == train["actions"]
                and len(raw) == 20 + 4 * E.parameter_count(h, a)
                and C.sha(path) == train["models"][name]["sha256"]
            )
        meta = C.read(C.RUN / "learning161" / "frontier161" / f"{lane}.json")
        arr = np.load(C.RUN / "learning161" / "frontier161" / f"{lane}.npz")[
            "test__cpu_ns"
        ][:, 1, :].astype(float)
        names = meta["models"]
        ref = arr[[names.index(f"L_w32_s{s_}") for s_ in SEEDS]].mean(0)
        stu = arr[
            [
                names.index(f"{s['choice']['arm']}_w{s['choice']['width']}_s{s_}")
                for s_ in SEEDS
            ]
        ].mean(0)
        ratio = ref.sum() / stu.sum()
        if (
            abs(ratio - s["timing_w32_over_student_N128"]["ratio"]) > 1e-12
            or s["criteria"]["model"] != ok
        ):
            problems.append("student:" + lane)
        students[lane] = dict(model_ok=bool(ok), ratio=float(ratio), level=s["level"])
    checks = dict(
        build_exit=build["build_exit"] == 0,
        tests=build["test_exit"] == 0 and build["tests"]["failed"] == 0,
        head_published=build["head"] == build["remote_head"],
        head_is_ancestor_of_remote=True,
        recomputed=not problems,
    )
    try:
        C.git("merge-base", "--is-ancestor", build["head"], remote)
    except Exception:
        checks["head_is_ancestor_of_remote"] = False
    value = dict(
        stage="C08",
        checks=checks,
        problems=problems,
        bundle_recomputed=bundle,
        students=students,
        binary_equal_to_c02=build["sha256"] == build["c02_sha256"],
        build=build,
        levels=dict(bundle=dep["bundle"]["level"], students=dep["student_levels"]),
    )
    value["pass"] = bool(all(checks.values()))
    C.write(C.RUN / "pending_stage_drafts/C08_CHECK.json", value)
    print(
        "C08_CHECK",
        json.dumps(
            dict(
                passed=value["pass"],
                checks=checks,
                problems=problems,
                binary_equal=value["binary_equal_to_c02"],
                levels=value["levels"],
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
