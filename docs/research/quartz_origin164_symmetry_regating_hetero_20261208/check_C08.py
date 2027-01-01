#!/usr/bin/env python3
"""Independent verification of Origin164 C08 (clean git archive HEAD build, full test suite, pre-game gate)."""

import json
import sys

import common164 as C
import engine164 as E


def main():
    build = C.read(E.RUN / "native164" / "BUILD164_C08.json")
    dep = C.read(E.RUN / "deploy164" / "DEPLOY164_C08.json")
    c02 = C.read(C.D / "C02_CHECK.json")
    problems = []
    if not (
        build["head_published"]
        and build["build_exit"] == 0
        and build["test_exit"] == 0
        and build["tests"]["failed"] == 0
        and build["bit_identical_to_c02"]
    ):
        problems.append("G1_clean_build_or_tests")
    if (E.RUN / "games164" / "GAMES164.json").exists():
        problems.append("C09_games_existed_before_C08")
    if dep["stage"] != "C08":
        problems.append("deploy_stage")
    for s, v in dep["subjects"].items():
        if "G6" in v["applies"] and v["criteria"]["G6"] is not None:
            problems.append(f"{s}:G6_not_pending")
    levels = {s: (v["level"], v["blockers"]) for s, v in dep["subjects"].items()}
    p6b = bool(
        all(v == 0 for v in c02["mismatches"].values())
        and build["bit_identical_to_c02"]
        and build["tests"]["failed"] == 0
        and dep["subjects"]["reuse164"]["criteria"]["G2"]
    )
    out = dict(
        stage="C08",
        build=dict(
            sha256=build["sha256"],
            bit_identical_to_c02=build["bit_identical_to_c02"],
            tests=build["tests"],
            build_cpu_seconds=build["build_cpu_seconds"],
            test_cpu_seconds=build["test_cpu_seconds"],
        ),
        levels=levels,
        predictions=dict(P6b=p6b),
        problems=problems,
        **{"pass": not problems},
    )
    C.write(C.RUN / "pending_stage_drafts" / "C08_CHECK.json", out)
    print(
        "C08_CHECK",
        json.dumps(
            dict(
                passed=out["pass"],
                bit_id=build["bit_identical_to_c02"],
                tests=build["tests"],
                levels=levels,
                P6b=p6b,
                problems=problems,
            )
        ),
    )
    if not out["pass"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
