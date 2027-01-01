#!/usr/bin/env python3
"""Independent verification of Origin163 C03 (Stage-1 GPU repair + 512-visit target regeneration)."""

import json
import sys

import numpy as np

import common163 as C
import engine163 as E


def main():
    s1 = C.read(E.RUN / "models163" / "stage1" / "STAGE1_SUMMARY.json")
    rg = C.read(E.RUN / "regen163" / "REGEN163_SUMMARY.json")
    problems = []
    per_lane = {}
    for lane in E.REPAIR8:
        l1 = s1["lanes"][lane]
        lr = rg["lanes"][lane]
        tpath = E.RUN / "models163" / "stage1" / lane / "R1_teacher.bin"
        ident = E.model_identity(tpath)
        if ident["sha256"] != l1["teacher_sha256"] or ident["hidden"] != 32:
            problems.append(f"{lane}:teacher_sha")
        best_recomp = min(l1["models"], key=lambda k: l1["models"][k]["es_loss"])
        if best_recomp != l1["best_model"]:
            problems.append(f"{lane}:best_model_mismatch")
        for mname, mrec in l1["models"].items():
            mp = E.RUN / "models163" / "stage1" / lane / f"{mname}.bin"
            if E.model_identity(mp)["sha256"] != mrec["sha256"]:
                problems.append(f"{lane}:{mname}:sha")
        # Independent recomputation from raw regenerated .npz files
        tr_p = E.RUN / "regen163" / lane / "train.npz"
        es_p = E.RUN / "regen163" / lane / "cal_es.npz"
        if (
            E.sha(tr_p) != lr["train"]["npz_sha256"]
            or E.sha(es_p) != lr["cal_es"]["npz_sha256"]
        ):
            problems.append(f"{lane}:regen_npz_sha")
        tr = np.load(tr_p)
        es = np.load(es_p)
        if tr["x"].shape != (4096, 256) or es["x"].shape != (128, 256):
            problems.append(f"{lane}:regen_shape")
        top_v = tr["visits"].max(1)
        fanout = float((top_v <= 1).mean())
        med_top = float(np.median(top_v))
        ok = tr["legal"] >= 0
        pol_err = float(np.abs(np.where(ok, tr["policy"], 0.0).sum(1) - 1.0).max())
        if pol_err > 1e-4:
            problems.append(f"{lane}:policy_sum")
        bm = l1["models"][l1["best_model"]]
        v_gap = abs(bm["es_v_mean_p0"] - bm["es_v_mean_p1"])
        v_max = max(abs(bm["es_v_mean_p0"]), abs(bm["es_v_mean_p1"]))
        if v_max > 0.12:
            problems.append(f"{lane}:v_imbalance({v_max:.3f})")
        per_lane[lane] = dict(
            best_model=l1["best_model"],
            best_epoch=bm["best_epoch"],
            es_loss=bm["es_loss"],
            es_v_mean_p0=bm["es_v_mean_p0"],
            es_v_mean_p1=bm["es_v_mean_p1"],
            es_v_gap=v_gap,
            es_pass_top1=bm["es_pass_top1"],
            regen_train_fanout=fanout,
            regen_train_median_top_visits=med_top,
            regen_train_conc=lr["train"]["mean_conc_x_uniform"],
            regen_val_p0=lr["train"]["val_mean_p0"],
            regen_val_p1=lr["train"]["val_mean_p1"],
            gpu_seconds=l1["gpu_seconds"],
        )
    if not (0.0 < s1["gpu_seconds_total"] <= 600.0):
        problems.append("gpu_budget")
    out = dict(
        stage="C03",
        gpu_seconds_total=s1["gpu_seconds_total"],
        stage1_host_cpu_seconds=s1["cpu_seconds_total"],
        regen_cpu_seconds=rg["cost"]["whole_command_cpu_s"],
        regen_wall_seconds=rg["cost"]["wall_s"],
        max_regen_fanout=max(v["regen_train_fanout"] for v in per_lane.values()),
        max_teacher_abs_v_mean=max(
            max(abs(v["es_v_mean_p0"]), abs(v["es_v_mean_p1"]))
            for v in per_lane.values()
        ),
        per_lane=per_lane,
        problems=problems,
        **{"pass": not problems},
    )
    C.write(C.RUN / "pending_stage_drafts" / "C03_CHECK.json", out)
    print(
        "C03_CHECK",
        json.dumps(
            dict(
                passed=out["pass"],
                gpu_s=round(out["gpu_seconds_total"], 2),
                regen_cpu_s=round(out["regen_cpu_seconds"], 1),
                max_fanout=out["max_regen_fanout"],
                max_v=round(out["max_teacher_abs_v_mean"], 4),
                problems=problems,
            )
        ),
    )
    if not out["pass"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
