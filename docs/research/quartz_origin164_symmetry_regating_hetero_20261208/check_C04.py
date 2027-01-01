#!/usr/bin/env python3
"""Independent machine check for Origin164 C04: Stage-2 GPU repair (REPAIR16) + 144-model CLS small-NN training."""

import json
import sys

import common164 as C
import engine164 as E

DR = C.RUN / "pending_stage_drafts"


def main():
    s1 = E.read(E.RUN / "models164" / "stage1" / "STAGE1_SUMMARY164.json")
    s2 = E.read(E.RUN / "models164" / "stage2" / "STAGE2_SUMMARY164.json")
    sel = E.read(E.RUN / "models164" / "repaired" / "REPAIR164_SELECT.json")
    imp = E.read(E.RUN / "models164" / "impact_students" / "IMPACT_TRAIN164.json")

    assert set(s2["lanes"].keys()) == set(E.REPAIR8_164)
    assert set(sel["lanes"].keys()) == set(E.REPAIR8_164)
    assert len(sel["repair16_deployed_sha256"]) == 16
    for lane in E.REPAIR16:
        p = E.RUN / "models164" / "repaired" / f"{lane}.bin"
        assert p.is_file() and E.sha(p) == sel["repair16_deployed_sha256"][lane]
    # Verify all 144 compact student models trained and 48 deployed checkpoints match
    assert imp["total_models_trained"] == 144
    deployed_impact = 0
    for lane in E.REPAIR8_164:
        for w in (8, 16):
            for reg in ("frozen_teacher", "repaired_teacher", "repaired_evb"):
                p = (
                    E.RUN
                    / "models164"
                    / "impact_students"
                    / f"{reg}_w{w}"
                    / f"{lane}.bin"
                )
                assert (
                    p.is_file()
                    and E.sha(p) == imp["lanes"][lane][f"{reg}_w{w}"]["deployed_sha256"]
                )
                deployed_impact += 1
    total_gpu = (
        s1["gpu_seconds_total"] + s2["gpu_seconds_total"] + imp["gpu_seconds_total"]
    )
    max_cal_v = max(
        max(
            abs(
                sel["lanes"][l]["candidates"][sel["lanes"][l]["winner"]]["cal_raw_v_p0"]
            ),
            abs(
                sel["lanes"][l]["candidates"][sel["lanes"][l]["winner"]]["cal_raw_v_p1"]
            ),
        )
        for l in E.REPAIR8_164
    )
    ok = deployed_impact == 48 and total_gpu <= 600.0 and max_cal_v < 0.25
    res = dict(
        stage="C04",
        pass_=ok,
        repair16_count=16,
        stage2_gpu_seconds=s2["gpu_seconds_total"],
        impact_gpu_seconds=imp["gpu_seconds_total"],
        total_round_gpu_seconds=total_gpu,
        select_cal_cpu_seconds=sel["cost"]["whole_command_cpu_s"],
        impact_models_trained=imp["total_models_trained"],
        impact_models_deployed=deployed_impact,
        max_cal_abs_raw_v=max_cal_v,
        checker_sha256=E.sha(__file__),
    )
    res["pass"] = bool(res.pop("pass_"))
    E.write(DR / "C04_CHECK.json", res)
    print(
        "CHECK164 C04", "PASS" if res["pass"] else "FAIL", json.dumps(res), flush=True
    )
    if not res["pass"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
