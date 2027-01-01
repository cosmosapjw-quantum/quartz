#!/usr/bin/env python3
"""Independent machine check for Origin164 C03: Stage-1 GPU repair + 512-visit target regeneration."""

import json
import sys

import common164 as C
import engine164 as E

DR = C.RUN / "pending_stage_drafts"


def main():
    s1 = E.read(E.RUN / "models164" / "stage1" / "STAGE1_SUMMARY164.json")
    rg = E.read(E.RUN / "regen164" / "REGEN164_SUMMARY.json")
    assert set(s1["lanes"].keys()) == set(E.REPAIR8_164)
    assert set(rg["lanes"].keys()) == set(E.REPAIR8_164)
    max_es_v = 0.0
    max_regen_fo = 0.0
    omok_masked = s1["lanes"]["gomoku15_omok"]["twin_masked_rows"]["train"]
    renju_masked = s1["lanes"]["gomoku15_renju"]["twin_masked_rows"]["train"]
    for lane in E.REPAIR8_164:
        lr = s1["lanes"][lane]
        tpath = E.RUN / "models164" / "stage1" / lane / "R1_teacher.bin"
        assert E.sha(tpath) == lr["teacher_sha256"]
        bm = lr["models"][lr["best_model"]]
        max_es_v = max(max_es_v, abs(bm["es_v_mean_p0"]), abs(bm["es_v_mean_p1"]))
        rr = rg["lanes"][lane]
        assert rr["train"]["rows"] == 4096 and rr["cal_es"]["rows"] == 128
        assert (
            E.sha(E.RUN / "regen164" / lane / "train.npz") == rr["train"]["npz_sha256"]
        )
        assert (
            E.sha(E.RUN / "regen164" / lane / "cal_es.npz")
            == rr["cal_es"]["npz_sha256"]
        )
        max_regen_fo = max(max_regen_fo, rr["train"]["fanout_share"])
    ok = (
        s1["gpu_seconds_total"] > 0.0
        and s1["gpu_seconds_total"] < 300.0
        and max_es_v < 0.25
        and max_regen_fo < 0.05
        and omok_masked > 100
        and renju_masked > 100
    )
    res = dict(
        stage="C03",
        pass_=ok,
        lanes=len(E.REPAIR8_164),
        stage1_gpu_seconds=s1["gpu_seconds_total"],
        stage1_cpu_seconds=s1["cpu_seconds_total"],
        regen_cpu_seconds=rg["cost"]["whole_command_cpu_s"],
        regen_wall_seconds=rg["cost"]["wall_s"],
        max_stage1_abs_es_v=max_es_v,
        max_regen_train_fanout=max_regen_fo,
        omok_twin_masked_train_rows=omok_masked,
        renju_twin_masked_train_rows=renju_masked,
        checker_sha256=E.sha(__file__),
    )
    res["pass"] = bool(res.pop("pass_"))
    E.write(DR / "C03_CHECK.json", res)
    print(
        "CHECK164 C03", "PASS" if res["pass"] else "FAIL", json.dumps(res), flush=True
    )
    if not res["pass"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
