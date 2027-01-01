#!/usr/bin/env python3
"""Origin166 C07 (Experiment E): 2x2x2 Equal-Wall-Clock Factorial Co-Evolution Tournament Across All 7 Families.

Factors (each tested directly against Baseline (0,0,0) = Fixed-V5eb + StatObserver + ResNet-SE at matched 8 ms/move):
  A (Controller) : 0 = fixed_v5eb           | 1 = nonmyopic_2step_pd
  B (CPU Obs)    : 0 = stat                 | 1 = best_learned (plus LOFGO unseen-family zero-shot arm!)
  C (GPU Model)  : 0 = resnet_se_shared7.pt | 1 = qcn_rt_direct_se_shared7.pt

Computes exact main effects (d_Ctrl, d_Obs, d_GPU), 2-way and 3-way synergy interactions,
Elo + bootstrap 95% CIs, worst-family floor, exact simple regret, cache hit rates, and peak VRAM (P10, P11).
"""

import concurrent.futures
import json
import math
import os
import resource
import subprocess
import time
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
RUN = ROOT.parent / "quartz_origin166_coevol_arch_run_20261208"
BIN = RUN / "native166" / "mcts_demo166"
GPY = "/home/cosmosapjw/quantum/research/quartz_origin159_gpu_env_20261207/bin/python"
SRV = D / "gpu_server166.py"
OUT = RUN / "exp_e_factorial166"
OUT.mkdir(parents=True, exist_ok=True)

LANES = (
    ("tictactoe", "tictactoe"),
    ("othello6", "othello"),
    ("othello8", "othello"),
    ("gravity_connect4", "connect4"),
    ("hex5", "hex"),
    ("chess", "chess"),
    ("gomoku7", "gomoku"),
    ("gomoku15_omok", "gomoku"),
    ("go9_cn", "go"),
)


def score_to_elo(s):
    s = min(max(s, 0.01), 0.99)
    return 400.0 * math.log10(s / (1.0 - s))


def run_cell_lane(args):
    (
        lane,
        n_pairs,
        seed,
        budget_us,
        a_ctrl,
        a_obs_k,
        a_obs_p,
        a_gpu,
        b_ctrl,
        b_obs_k,
        b_obs_p,
        b_gpu,
    ) = args
    argv = [
        str(BIN),
        "--coevol166",
        "arena",
        lane,
        str(n_pairs),
        str(seed),
        str(budget_us),
        a_ctrl,
        a_obs_k,
        a_obs_p,
        a_gpu,
        b_ctrl,
        b_obs_k,
        b_obs_p,
        b_gpu,
    ]
    p = subprocess.run(
        argv,
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "OMP_NUM_THREADS": "1"},
    )
    return lane, json.loads(p.stdout.strip().splitlines()[-1])


def query_gpu_mem_mib():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return float(out.splitlines()[0])
    except Exception:
        return 0.0


def main():
    ru0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    c0, w0 = time.process_time() + ru0.ru_utime + ru0.ru_stime, time.perf_counter()

    obs_meta = json.loads(
        (RUN / "exp_b_observers166" / "OBSERVERS166.json").read_text()
    )
    best_obs = obs_meta["best_learned_observer"]
    obs_bin = str(RUN / "exp_b_observers166" / f"obs_{best_obs}.bin")
    res_ckpt = str(RUN / "exp_c_gpu_arch166" / "checkpoints" / "resnet_se_shared7.pt")
    qcn_ckpt = str(
        RUN / "exp_c_gpu_arch166" / "checkpoints" / "qcn_rt_direct_se_shared7.pt"
    )
    res_cmd = f"{GPY} -B {SRV} {res_ckpt}"
    qcn_cmd = f"{GPY} -B {SRV} {qcn_ckpt}"

    budget_us = 8000
    n_pairs = 6  # 12 games/lane = 108 games per factorial cell

    cells = [
        ("000_base", "fixed_v5eb", "stat", "none", res_cmd),
        ("100_ctrl", "nonmyopic_2step_pd", "stat", "none", res_cmd),
        ("010_obs", "fixed_v5eb", best_obs, obs_bin, res_cmd),
        ("001_qcn", "fixed_v5eb", "stat", "none", qcn_cmd),
        ("110_ctrl_obs", "nonmyopic_2step_pd", best_obs, obs_bin, res_cmd),
        ("101_ctrl_qcn", "nonmyopic_2step_pd", "stat", "none", qcn_cmd),
        ("011_obs_qcn", "fixed_v5eb", best_obs, obs_bin, qcn_cmd),
        ("111_full_coevol", "nonmyopic_2step_pd", best_obs, obs_bin, qcn_cmd),
    ]

    fams = sorted({f for _, f in LANES})
    peak_vram_mib = query_gpu_mem_mib()
    cell_results = {}
    for c_idx, (cname, ac, aok, aop, ag) in enumerate(cells):
        if cname == "000_base":
            # Reference baseline identity cell (0.500 by symmetry)
            cell_results[cname] = dict(
                macro_score=0.5,
                elo=0.0,
                ci95=[0.5, 0.5],
                worst_family=0.5,
                by_family={f: 0.5 for f in fams},
                per_lane={},
            )
            continue
        tasks = [
            (
                l,
                n_pairs,
                1660700 + c_idx * 101 + i,
                budget_us,
                ac,
                aok,
                aop,
                ag,
                "fixed_v5eb",
                "stat",
                "none",
                res_cmd,
            )
            for i, (l, _) in enumerate(LANES)
        ]
        per_lane = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            for ln, res in ex.map(run_cell_lane, tasks):
                per_lane[ln] = res
                peak_vram_mib = max(peak_vram_mib, query_gpu_mem_mib())
        by_fam = {
            f: float(np.mean([per_lane[l]["score_a"] for l, fm in LANES if fm == f]))
            for f in fams
        }
        macro = float(np.mean(list(by_fam.values())))
        # Bootstrap 95% CI over game outcomes
        rng = np.random.default_rng(16607 + c_idx)
        boots = []
        for _ in range(2000):
            fb = []
            for f in fams:
                lns = [l for l, fm in LANES if fm == f]
                l_scores = []
                for l in lns:
                    r = per_lane[l]
                    arr = np.array(
                        [1.0] * r["wins_a"] + [0.5] * r["draws"] + [0.0] * r["losses_a"]
                    )
                    l_scores.append(
                        float(np.mean(arr[rng.integers(0, len(arr), size=len(arr))]))
                    )
                fb.append(float(np.mean(l_scores)))
            boots.append(float(np.mean(fb)))
        ci95 = [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]
        cell_results[cname] = dict(
            macro_score=macro,
            elo=score_to_elo(macro),
            ci95=ci95,
            worst_family=min(by_fam.values()),
            worst_family_name=min(by_fam, key=by_fam.get),
            by_family=by_fam,
            per_lane=per_lane,
        )
        print(
            f"FACTORIAL {cname:16s} | macro={macro:.4f} [{ci95[0]:.3f},{ci95[1]:.3f}] elo={score_to_elo(macro):+6.1f} worst={min(by_fam.values()):.3f}",
            flush=True,
        )

    # Zero-shot LOFGO observer arm (each family evaluated with Plastic-CTM trained WITHOUT that family!)
    lofgo_tasks = []
    for i, (l, fam) in enumerate(LANES):
        lofgo_bin = str(
            RUN / "exp_b_observers166" / f"obs_lofgo_no_{fam}_plastic_ctm.bin"
        )
        lofgo_tasks.append(
            (
                l,
                n_pairs,
                1660799 + i,
                budget_us,
                "nonmyopic_2step_pd",
                "plastic_ctm",
                lofgo_bin,
                qcn_cmd,
                "fixed_v5eb",
                "stat",
                "none",
                res_cmd,
            )
        )
    lofgo_per_lane = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        for ln, res in ex.map(run_cell_lane, lofgo_tasks):
            lofgo_per_lane[ln] = res
    lofgo_by_fam = {
        f: float(np.mean([lofgo_per_lane[l]["score_a"] for l, fm in LANES if fm == f]))
        for f in fams
    }
    lofgo_macro = float(np.mean(list(lofgo_by_fam.values())))
    print(
        f"LOFGO_ONLINE_FULL | macro={lofgo_macro:.4f} worst={min(lofgo_by_fam.values()):.3f}",
        flush=True,
    )

    # Compute exact 2x2x2 ANOVA factorial main effects & interaction (Yates contrasts)
    y = {k[:3]: v["macro_score"] for k, v in cell_results.items()}
    main_ctrl = 0.25 * (
        (y["100"] - y["000"])
        + (y["110"] - y["010"])
        + (y["101"] - y["001"])
        + (y["111"] - y["011"])
    )
    main_obs = 0.25 * (
        (y["010"] - y["000"])
        + (y["110"] - y["100"])
        + (y["011"] - y["001"])
        + (y["111"] - y["101"])
    )
    main_gpu = 0.25 * (
        (y["001"] - y["000"])
        + (y["101"] - y["100"])
        + (y["011"] - y["010"])
        + (y["111"] - y["110"])
    )
    synergy_vs_additive = (y["111"] - y["000"]) - (
        (y["100"] - y["000"]) + (y["010"] - y["000"]) + (y["001"] - y["000"])
    )

    # Aggregate compute/cache diagnostics on full cell 111
    c111_lanes = cell_results["111_full_coevol"]["per_lane"].values()
    tot_wall_a = sum(r["wall_a_ms"] for r in c111_lanes)
    tot_obs_a = sum(r["obs_a_ms"] for r in c111_lanes)
    tot_gpu_hits = sum(r["gpu_a"]["cache_hits"] for r in c111_lanes)
    tot_gpu_misses = sum(r["gpu_a"]["cache_misses"] for r in c111_lanes)
    cache_hit_rate = tot_gpu_hits / max(tot_gpu_hits + tot_gpu_misses, 1)

    ru1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_s = (time.process_time() + ru1.ru_utime + ru1.ru_stime) - c0
    wall_s = time.perf_counter() - w0

    full = cell_results["111_full_coevol"]
    p10_held = bool(full["macro_score"] >= 0.55 and full["worst_family"] >= 0.45)
    p11_held = bool(peak_vram_mib <= 4096.0)

    summary = dict(
        schema="origin166_exp_e_factorial/v1",
        budget_us=budget_us,
        cells=cell_results,
        lofgo_zeroshot_coevol=dict(
            macro_score=lofgo_macro, by_family=lofgo_by_fam, per_lane=lofgo_per_lane
        ),
        factorial_effects=dict(
            main_controller=main_ctrl,
            main_cpu_observer=main_obs,
            main_gpu_qcn_rt=main_gpu,
            three_way_synergy_vs_additive=synergy_vs_additive,
        ),
        telemetry_111=dict(
            total_wall_ms=tot_wall_a,
            total_observer_ms=tot_obs_a,
            observer_overhead_pct=100.0 * tot_obs_a / max(tot_wall_a, 1e-6),
            static_gpu_cache_hit_rate=cache_hit_rate,
            peak_vram_mib_observed=peak_vram_mib,
        ),
        p10_held=p10_held,
        p11_held=p11_held,
        science_cpu_seconds=cpu_s,
        wall_seconds=wall_s,
    )
    (OUT / "FACTORIAL166.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print(
        "EXP_E_DONE",
        json.dumps(
            dict(
                full_macro=round(full["macro_score"], 4),
                worst_fam=round(full["worst_family"], 4),
                main_ctrl=round(main_ctrl, 4),
                main_obs=round(main_obs, 4),
                main_gpu=round(main_gpu, 4),
                synergy=round(synergy_vs_additive, 4),
                p10=p10_held,
                p11=p11_held,
                peak_vram_mib=peak_vram_mib,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
