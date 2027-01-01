#!/usr/bin/env python3
"""Origin165 C07: Held-out test evaluation of 100% teacher-free Ab-Initio small NNs
(ABINITIO8_165 x w8/w16 x Gen 0..3 vs frozen_w32) at N=32, N=128, and equal process-CPU budget,
plus go9_cn CLS follow-up static audit (P7, P10-static).

Writes RUN/learning165/ABINITIO_EVAL165.json.
"""

import argparse
import concurrent.futures
import gzip
import json
import math
import multiprocessing
import sys
import time

import numpy as np

import analysis165 as A
import engine165 as E

L = E.L
OUT = E.RUN / "learning165" / "abinitio_eval165"
BUDGETS = (32, 128)
ENV_FIXED = {
    "QUARTZ165_V5_EB": "1",
    "QUARTZ162_TIE": "last",
    "QUARTZ164_EB_REPORT": "1",
}
ENV_CPU = {"QUARTZ165_V5_EB": "1"}


def seed159(*items):
    return L.stable_seed("origin159", *items)


def test_set(lane):
    with gzip.open(E.OUT159 / "data" / lane / "test.rows.json.gz", "rt") as f:
        rows = json.load(f)
    with gzip.open(E.OUT159 / "reference" / f"{lane}.json.gz", "rt") as f:
        ref = json.load(f)["records"]
    assert [r["id"] for r in ref] == [r["id"] for r in rows]
    return rows, ref


def eval_lane(lane):
    final = OUT / f"{lane}.npz"
    meta_path = OUT / f"{lane}.json"
    if final.exists() and meta_path.exists():
        return E.read(meta_path)

    E.protocol_log("lifetime")
    b165 = E.read(E.RUN / "native165" / "BUILD165.json")["sha256"]
    rows, ref = test_set(lane)
    with gzip.open(E.RUN160 / "games160" / f"{lane}.json.gz", "rt") as f:
        budget_ns = int(json.load(f)["cpu_budget_ns"])

    models = []
    for w in (8, 16):
        for g in (0, 1, 2, 3):
            p = E.abinitio_model(lane, w, g)
            assert p.is_file(), f"missing {p}"
            models.append((f"w{w}_gen{g}", str(p)))
    models.append(("frozen_w32", str(E.frozen_model(lane))))

    n_m, n_b, n_r = len(models), len(BUDGETS), len(rows)
    reg_eb = np.full((n_m, n_b, n_r), np.nan)
    reg_last = np.full((n_m, n_b, n_r), np.nan)
    top_arr = np.full((n_m, n_b, n_r), -1, dtype=np.int32)
    cpu_arr = np.full((n_m, n_b, n_r), -1, dtype=np.int64)
    raw_v = np.full((n_m, n_b, n_r), np.nan, dtype=np.float32)

    cpu_models = ("w8_gen0", "w8_gen3", "w16_gen0", "w16_gen3", "frozen_w32")
    cpu_idx = [i for i, (nm, _) in enumerate(models) if nm in cpu_models]
    eq_reg = np.full((len(cpu_idx), n_r), np.nan)
    eq_iters = np.full((len(cpu_idx), n_r), -1, dtype=np.int32)
    eq_cpu = np.full((len(cpu_idx), n_r), -1, dtype=np.int64)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    cpu0 = time.process_time_ns()

    # Pass 1: Fixed visits N in {32, 128}
    E.bind_binary(E.BINARY165, b165, kernel="transposed", extra_env=ENV_FIXED)
    nat = E.Native(OUT / "logs" / f"{lane}-fixed.jsonl")
    try:
        for idx, row in enumerate(rows):
            proxy = ref[idx]["proxy"]
            qhat = {e["move_id"]: e["qhat"] for e in proxy["typed"]}
            native_open_ok = nat.open(lane, row["history"], features=False)
            assert not native_open_ok["terminal"]
            for k, (_, mpath) in enumerate(models):
                for j, nb in enumerate(BUDGETS):
                    r = nat.fixed(mpath, nb, seed159("eval", lane, row["id"], nb))
                    rep = r["memory"]["origin162"]["decision"]
                    ov = bool(rep["overridden"])
                    mv_last = rep["native"] if ov else rep["last"]
                    mv_eb = rep["eb"]
                    reg_eb[k, j, idx] = proxy["qstar"] - qhat[mv_eb]
                    reg_last[k, j, idx] = proxy["qstar"] - qhat[mv_last]
                    top_arr[k, j, idx] = rep["top"]
                    cpu_arr[k, j, idx] = r["cpu_used_at_stop_ns"]
                    raw_v[k, j, idx] = float(r["root_evaluation"]["value"])
            nat.forget()
    finally:
        life_fixed = nat.close()

    # Pass 2: Equal process-CPU budget under V5_eb
    E.bind_binary(E.BINARY165, b165, kernel="transposed", extra_env=ENV_CPU)
    nat2 = E.Native(OUT / "logs" / f"{lane}-eqcpu.jsonl")
    try:
        # warm once
        nat2.open(lane, rows[0]["history"], features=False)
        nat2.fixed(models[-1][1], 8, E.seed("ab_eqcpu_warm", lane))
        nat2.forget()
        for idx, row in enumerate(rows):
            proxy = ref[idx]["proxy"]
            qhat = {e["move_id"]: e["qhat"] for e in proxy["typed"]}
            nat2.open(lane, row["history"], features=False)
            for ci, k in enumerate(cpu_idx):
                r = nat2.cpu(
                    models[k][1], budget_ns, E.seed("ab_eqcpu", lane, row["id"])
                )
                mv = int(r["chosen"]["move_id"])
                eq_reg[ci, idx] = proxy["qstar"] - qhat[mv]
                eq_iters[ci, idx] = int(r["iterations"])
                eq_cpu[ci, idx] = int(r["cpu_used_at_stop_ns"])
            nat2.forget()
    finally:
        life_cpu = nat2.close()

    tmp = final.with_name("pending_" + final.name)
    np.savez_compressed(
        tmp,
        reg_eb=reg_eb,
        reg_last=reg_last,
        top=top_arr,
        cpu_ns=cpu_arr,
        raw_v=raw_v,
        eq_reg=eq_reg,
        eq_iters=eq_iters,
        eq_cpu=eq_cpu,
    )
    tmp.rename(final)

    summary = {}
    for k, (nm, _) in enumerate(models):
        summary[nm] = dict(
            reg_eb_N32=float(reg_eb[k, 0].mean()),
            reg_last_N32=float(reg_last[k, 0].mean()),
            reg_eb_N128=float(reg_eb[k, 1].mean()),
            fanout_N32=float((top_arr[k, 0] <= 1).mean()),
            fanout_N128=float((top_arr[k, 1] <= 1).mean()),
            median_top_N32=float(np.median(top_arr[k, 0])),
            median_top_N128=float(np.median(top_arr[k, 1])),
        )
    eq_summary = {}
    for ci, k in enumerate(cpu_idx):
        nm = models[k][0]
        eq_summary[nm] = dict(
            reg_eb=float(eq_reg[ci].mean()),
            mean_iters=float(eq_iters[ci].mean()),
            median_iters=float(np.median(eq_iters[ci])),
        )

    meta = dict(
        schema="origin165_abinitio_eval_lane/v1",
        lane=lane,
        family=E.family(lane),
        budget_ns=budget_ns,
        models=[m[0] for m in models],
        model_shas={m[0]: E.sha(m[1]) for m in models},
        cpu_models=list(cpu_models),
        test_games=[r["game"] for r in rows],
        test_plys=[len(r["history"]) for r in rows],
        summary=summary,
        eqcpu_summary=eq_summary,
        npz_sha256=E.sha(final),
        lives=dict(fixed=life_fixed, eqcpu=life_cpu),
        allin_cpu_ns=(time.process_time_ns() - cpu0)
        + life_fixed["cpu_ns"]
        + life_cpu["cpu_ns"],
    )
    E.write(meta_path, meta)
    print(
        f"AB_EVAL165 {lane:16s} w8_N32:{summary['w8_gen0']['reg_eb_N32']:.4f}->{summary['w8_gen3']['reg_eb_N32']:.4f} "
        f"w16_N32:{summary['w16_gen0']['reg_eb_N32']:.4f}->{summary['w16_gen3']['reg_eb_N32']:.4f} "
        f"fo16:{summary['w16_gen0']['fanout_N32']:.3f}->{summary['w16_gen3']['fanout_N32']:.3f}",
        flush=True,
    )
    return meta


def eval_go9_cn_cls_followup():
    """Static held-out test audit of the 4 go9_cn CLS follow-up models (frozen_teacher vs repaired_evb at w8/w16)."""
    lane = "go9_cn"
    E.protocol_log("lifetime")
    b165 = E.read(E.RUN / "native165" / "BUILD165.json")["sha256"]
    E.bind_binary(E.BINARY165, b165, kernel="transposed", extra_env=ENV_FIXED)
    rows, ref = test_set(lane)
    regen = E.read(E.RUN / "regen165" / "REGEN165_SUMMARY.json")["lanes"][lane]["train"]
    eq0, eq1 = float(regen["val_mean_p0"]), float(regen["val_mean_p1"])
    rep_bin = str(E.repaired_model(lane))
    cls_dir = E.RUN / "models165" / "cls_followup"
    arms = (
        ("frozen_teacher_w8", str(cls_dir / "frozen_teacher_w8" / "go9_cn.bin")),
        ("repaired_evb_w8", str(cls_dir / "repaired_evb_w8" / "go9_cn.bin")),
        ("frozen_teacher_w16", str(cls_dir / "frozen_teacher_w16" / "go9_cn.bin")),
        ("repaired_evb_w16", str(cls_dir / "repaired_evb_w16" / "go9_cn.bin")),
    )
    pass_id = 81
    plys = np.array([len(r["history"]) for r in rows])
    mid_mask = plys < 55
    p0_mask = plys % 2 == 0
    p1_mask = plys % 2 == 1

    nat = E.Native(OUT / "logs" / "go9_cn-cls_followup.jsonl")
    stats = {
        nm: dict(ce=[], reg_eb=[], fanout=[], raw_v=[], mid_pass=[]) for nm, _ in arms
    }
    try:
        for idx, row in enumerate(rows):
            proxy = ref[idx]["proxy"]
            qhat = {e["move_id"]: e["qhat"] for e in proxy["typed"]}
            nat.open(lane, row["history"], features=False)
            # Get repaired w32 prior at root
            r_ref = nat.fixed(rep_bin, 1, seed159("eval", lane, row["id"], 32))
            p_ref = {
                e["move_id"]: float(e["prob"])
                for e in r_ref["root_evaluation"]["policy"]
            }
            for nm, mpath in arms:
                r = nat.fixed(mpath, 32, seed159("eval", lane, row["id"], 32))
                rep = r["memory"]["origin162"]["decision"]
                pol = r["root_evaluation"]["policy"]
                p_cur = {e["move_id"]: max(1e-12, float(e["prob"])) for e in pol}
                ce = -sum(
                    pv * math.log(p_cur[m]) for m, pv in p_ref.items() if m in p_cur
                )
                top_m = max(pol, key=lambda e: (e["prob"], -e["move_id"]))["move_id"]
                stats[nm]["ce"].append(ce)
                stats[nm]["reg_eb"].append(proxy["qstar"] - qhat[rep["eb"]])
                stats[nm]["fanout"].append(1.0 if rep["top"] <= 1 else 0.0)
                stats[nm]["raw_v"].append(float(r["root_evaluation"]["value"]))
                stats[nm]["mid_pass"].append(1.0 if top_m == pass_id else 0.0)
            nat.forget()
    finally:
        life = nat.close()

    out = {}
    for nm, mpath in arms:
        rv = np.array(stats[nm]["raw_v"])
        v0 = float(rv[p0_mask].mean())
        v1 = float(rv[p1_mask].mean())
        mp = np.array(stats[nm]["mid_pass"])
        out[nm] = dict(
            sha256=E.sha(mpath),
            ce_vs_repaired_prior=float(np.mean(stats[nm]["ce"])),
            regret_eb_N32=float(np.mean(stats[nm]["reg_eb"])),
            fanout_N32=float(np.mean(stats[nm]["fanout"])),
            raw_v_p0=v0,
            raw_v_p1=v1,
            parity_err_vs_regen=0.5 * (abs(v0 - eq0) + abs(v1 - eq1)),
            parity_bias_l1=0.5 * (abs(v0) + abs(v1)),
            midgame_pass_top1=float(mp[mid_mask].mean()),
            all_pass_top1=float(mp.mean()),
        )
    return dict(lane=lane, roots=len(rows), arms=out, life=life)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(parents=True, exist_ok=True)

    def run():
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers, mp_context=ctx
        ) as pool:
            lane_metas = list(pool.map(eval_lane, list(E.ABINITIO8_165)))
        cls_go9 = eval_go9_cn_cls_followup()
        return lane_metas, cls_go9

    (lane_metas, cls_go9), cost = E.invocation_cost(run)
    by_lane = {m["lane"]: m for m in lane_metas}

    # 6-family cluster bootstrap across ABINITIO8_165
    boot_diffs = {
        "w8_N32_g3_minus_g0": {},
        "w16_N32_g3_minus_g0": {},
        "w8_N128_g3_minus_g0": {},
        "w16_N128_g3_minus_g0": {},
        "w8_eqcpu_g3_minus_g0": {},
        "w16_eqcpu_g3_minus_g0": {},
        "w16_eqcpu_minus_w32": {},
        "w8_eqcpu_minus_w32": {},
    }
    trajectories = {
        f"w{w}": {
            f"gen{g}": {"reg_N32": {}, "reg_N128": {}, "fanout_N32": {}}
            for g in (0, 1, 2, 3)
        }
        for w in (8, 16)
    }
    frozen_n32 = {}
    frozen_n128 = {}
    frozen_eq = {}
    fanout_g0_32 = {8: {}, 16: {}}
    fanout_g3_32 = {8: {}, 16: {}}
    iter_ratios_eq = {8: {}, 16: {}}

    for lane in E.ABINITIO8_165:
        meta = by_lane[lane]
        a = np.load(OUT / f"{lane}.npz")
        models = meta["models"]
        cmodels = meta["cpu_models"]
        boot = A.Boot(meta["test_games"], "abinitio:" + lane)
        for w in (8, 16):
            k0 = models.index(f"w{w}_gen0")
            k3 = models.index(f"w{w}_gen3")
            boot_diffs[f"w{w}_N32_g3_minus_g0"][lane] = boot(
                a["reg_eb"][k3, 0] - a["reg_eb"][k0, 0]
            )
            boot_diffs[f"w{w}_N128_g3_minus_g0"][lane] = boot(
                a["reg_eb"][k3, 1] - a["reg_eb"][k0, 1]
            )
            c0 = cmodels.index(f"w{w}_gen0")
            c3 = cmodels.index(f"w{w}_gen3")
            cf = cmodels.index("frozen_w32")
            boot_diffs[f"w{w}_eqcpu_g3_minus_g0"][lane] = boot(
                a["eq_reg"][c3] - a["eq_reg"][c0]
            )
            boot_diffs[f"w{w}_eqcpu_minus_w32"][lane] = boot(
                a["eq_reg"][c3] - a["eq_reg"][cf]
            )
            fanout_g0_32[w][lane] = float((a["top"][k0, 0] <= 1).mean())
            fanout_g3_32[w][lane] = float((a["top"][k3, 0] <= 1).mean())
            iter_ratios_eq[w][lane] = float(
                a["eq_iters"][c3].mean() / max(1e-9, a["eq_iters"][cf].mean())
            )
            for g in (0, 1, 2, 3):
                kg = models.index(f"w{w}_gen{g}")
                trajectories[f"w{w}"][f"gen{g}"]["reg_N32"][lane] = boot(
                    a["reg_eb"][kg, 0]
                )
                trajectories[f"w{w}"][f"gen{g}"]["reg_N128"][lane] = boot(
                    a["reg_eb"][kg, 1]
                )
                trajectories[f"w{w}"][f"gen{g}"]["fanout_N32"][lane] = boot(
                    (a["top"][kg, 0] <= 1).astype(float)
                )
        kf = models.index("frozen_w32")
        cf = cmodels.index("frozen_w32")
        frozen_n32[lane] = boot(a["reg_eb"][kf, 0])
        frozen_n128[lane] = boot(a["reg_eb"][kf, 1])
        frozen_eq[lane] = boot(a["eq_reg"][cf])

    macro_diffs = {k: A.macro(v) for k, v in boot_diffs.items()}
    macro_traj = {}
    for w in (8, 16):
        macro_traj[f"w{w}"] = {}
        for g in (0, 1, 2, 3):
            t = trajectories[f"w{w}"][f"gen{g}"]
            macro_traj[f"w{w}"][f"gen{g}"] = dict(
                reg_N32=A.macro(t["reg_N32"])["value"],
                reg_N128=A.macro(t["reg_N128"])["value"],
                fanout_N32=A.macro(t["fanout_N32"])["value"],
            )
    fo_cut = {}
    for w in (8, 16):
        f0 = macro_traj[f"w{w}"]["gen0"]["fanout_N32"]
        f3 = macro_traj[f"w{w}"]["gen3"]["fanout_N32"]
        fo_cut[f"w{w}"] = dict(gen0=f0, gen3=f3, reduction_factor=(f0 / max(1e-9, f3)))

    out = dict(
        schema="origin165_abinitio_eval/v1",
        lanes=list(E.ABINITIO8_165),
        macro_diffs=macro_diffs,
        macro_trajectories=macro_traj,
        frozen_w32_macro=dict(
            reg_N32=A.macro(frozen_n32)["value"],
            reg_N128=A.macro(frozen_n128)["value"],
            reg_eqcpu=A.macro(frozen_eq)["value"],
        ),
        fanout_N32_reduction=fo_cut,
        eqcpu_iter_ratio_vs_w32={f"w{w}": iter_ratios_eq[w] for w in (8, 16)},
        per_lane={
            l: dict(
                summary=by_lane[l]["summary"],
                eqcpu_summary=by_lane[l]["eqcpu_summary"],
                budget_ns=by_lane[l]["budget_ns"],
            )
            for l in E.ABINITIO8_165
        },
        go9_cn_cls_followup=cls_go9,
        cost=cost,
        producer_sha256=E.sha(__file__),
    )
    E.write(E.RUN / "learning165" / "ABINITIO_EVAL165.json", out)
    E.write(
        E.RUN / "cost165" / f"eval_abinitio-{time.strftime('%Y%m%dT%H%M%S')}.json",
        dict(
            schema="origin165_command_cost/v1",
            command="eval_abinitio",
            workers=args.workers,
            cost=cost,
        ),
    )
    print(
        "ABINITIO_EVAL165_DONE",
        json.dumps(
            dict(
                w8_diff32=round(macro_diffs["w8_N32_g3_minus_g0"]["value"], 5),
                w8_u95=round(macro_diffs["w8_N32_g3_minus_g0"]["upper95_one_sided"], 5),
                w16_diff32=round(macro_diffs["w16_N32_g3_minus_g0"]["value"], 5),
                w16_u95=round(
                    macro_diffs["w16_N32_g3_minus_g0"]["upper95_one_sided"], 5
                ),
                fo_cut_w8=round(fo_cut["w8"]["reduction_factor"], 2),
                fo_cut_w16=round(fo_cut["w16"]["reduction_factor"], 2),
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
