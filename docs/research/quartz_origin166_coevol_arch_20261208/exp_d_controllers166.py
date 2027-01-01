#!/usr/bin/env python3
"""Origin166 C06 (Experiment D): Explicit Mathematical Controller & Meta-Controller Benchmark.

Holds the trained QCN-RT-Direct-SE GPU evaluator and best learned CPU observer fixed across
all 9 COEVOL9_166 lanes (7 game families) under equal hard wall-clock budget per move:
  1. NonMyopic-2Step-PD vs Fixed-V5eb
  2. NonMyopic-2Step-PD vs Inst-Uncertainty
  3. NonMyopic-2Step-PD vs RelGap-Alloc
  4. NonMyopic-2Step-PD vs Myopic-VOC
  5. EventDriven-BlockGate vs NonMyopic-2Step-PD (observer call cost vs quality)
  6. Root-transition selective_transfer vs hard_reset (§11)
  7. Exact-oracle simple regret on tictactoe & othello6 across all 6 controller modes.
"""

import concurrent.futures
import json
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
OUT = RUN / "exp_d_controllers166"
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


def fam_macro(per_lane, key="score_a"):
    fams = sorted({f for _, f in LANES})
    fvals = {
        f: float(np.mean([per_lane[l][key] for l, fm in LANES if fm == f]))
        for f in fams
    }
    return float(np.mean(list(fvals.values()))), fvals


def run_match_lane(args):
    (
        lane,
        n_pairs,
        seed,
        budget_us,
        a_ctrl,
        b_ctrl,
        obs_kind,
        obs_path,
        gpu_cmd,
        extra,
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
        obs_kind,
        obs_path,
        gpu_cmd,
        b_ctrl,
        obs_kind,
        obs_path,
        gpu_cmd,
    ]
    if extra:
        argv.append(extra)
    p = subprocess.run(
        argv,
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "OMP_NUM_THREADS": "1"},
    )
    return lane, json.loads(p.stdout.strip().splitlines()[-1])


def main():
    ru0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    c0, w0 = time.process_time() + ru0.ru_utime + ru0.ru_stime, time.perf_counter()

    obs_meta = json.loads(
        (RUN / "exp_b_observers166" / "OBSERVERS166.json").read_text()
    )
    best_obs = obs_meta["best_learned_observer"]
    obs_bin = str(RUN / "exp_b_observers166" / f"obs_{best_obs}.bin")
    gpu_ckpt = str(
        RUN / "exp_c_gpu_arch166" / "checkpoints" / "qcn_rt_direct_se_shared7.pt"
    )
    gpu_cmd = f"{GPY} -B {SRV} {gpu_ckpt}"

    budget_us = 8000  # 8 ms/move equal wall-clock budget
    n_pairs = 6  # 12 color-swapped games/lane = 108 games per matchup across 7 families

    matchups = [
        ("nonmyopic_vs_fixed_v5eb", "nonmyopic_2step_pd", "fixed_v5eb", None),
        ("nonmyopic_vs_uncertainty", "nonmyopic_2step_pd", "inst_uncertainty", None),
        ("nonmyopic_vs_rel_gap", "nonmyopic_2step_pd", "rel_gap", None),
        ("nonmyopic_vs_myopic_voc", "nonmyopic_2step_pd", "myopic_voc", None),
        ("event_driven_vs_nonmyopic", "event_driven", "nonmyopic_2step_pd", None),
        (
            "transfer_vs_hard_reset",
            "nonmyopic_2step_pd",
            "nonmyopic_2step_pd",
            "transfer",
        ),
    ]

    match_results = {}
    for m_idx, (m_name, a_c, b_c, extra) in enumerate(matchups):
        tasks = [
            (
                l,
                n_pairs,
                1660600 + m_idx * 97 + i,
                budget_us,
                a_c,
                b_c,
                best_obs,
                obs_bin,
                gpu_cmd,
                extra,
            )
            for i, (l, _) in enumerate(LANES)
        ]
        per_lane = {}
        # Use 2 workers to keep GPU memory & CPU load quiet for low-load equal-wall-clock fairness
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            for ln, res in ex.map(run_match_lane, tasks):
                per_lane[ln] = res
        macro, by_fam = fam_macro(per_lane, "score_a")
        match_results[m_name] = dict(
            macro_score_a=macro, by_family=by_fam, per_lane=per_lane
        )
        print(
            f"EXP_D {m_name:26s} | 7-fam macro={macro:.4f} | min_fam={min(by_fam.values()):.3f}",
            flush=True,
        )

    # Exact-oracle simple regret across all 6 controller modes on tictactoe (80) & othello6 (50)
    exact_regret = {}
    for mode in (
        "fixed_v5eb",
        "inst_uncertainty",
        "rel_gap",
        "myopic_voc",
        "nonmyopic_2step_pd",
        "event_driven",
    ):
        p_ttt = subprocess.run(
            [
                str(BIN),
                "--coevol166",
                "exact_regret",
                "tictactoe",
                "80",
                "166061",
                "6000",
                mode,
                best_obs,
                obs_bin,
                gpu_cmd,
            ],
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "OMP_NUM_THREADS": "1"},
        )
        p_oth = subprocess.run(
            [
                str(BIN),
                "--coevol166",
                "exact_regret",
                "othello6",
                "50",
                "166062",
                "7000",
                mode,
                best_obs,
                obs_bin,
                gpu_cmd,
            ],
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "OMP_NUM_THREADS": "1"},
        )
        r_ttt = json.loads(p_ttt.stdout.strip().splitlines()[-1])
        r_oth = json.loads(p_oth.stdout.strip().splitlines()[-1])
        exact_regret[mode] = dict(
            tictactoe=r_ttt["mean_exact_simple_regret"],
            othello6=r_oth["mean_exact_simple_regret"],
            mean=0.5
            * (r_ttt["mean_exact_simple_regret"] + r_oth["mean_exact_simple_regret"]),
        )
        print(
            f"EXACT_REGRET {mode:20s} | ttt={r_ttt['mean_exact_simple_regret']:.4f} oth6={r_oth['mean_exact_simple_regret']:.4f}",
            flush=True,
        )

    ru1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_s = (time.process_time() + ru1.ru_utime + ru1.ru_stime) - c0
    wall_s = time.perf_counter() - w0

    s_vs_fixed = match_results["nonmyopic_vs_fixed_v5eb"]["macro_score_a"]
    s_vs_unc = match_results["nonmyopic_vs_uncertainty"]["macro_score_a"]
    s_vs_myop = match_results["nonmyopic_vs_myopic_voc"]["macro_score_a"]
    reg_nm = exact_regret["nonmyopic_2step_pd"]["mean"]
    reg_fx = exact_regret["fixed_v5eb"]["mean"]
    reg_un = exact_regret["inst_uncertainty"]["mean"]
    reg_my = exact_regret["myopic_voc"]["mean"]

    p9_held = bool(
        s_vs_fixed > 0.52
        and s_vs_unc > 0.52
        and reg_nm <= reg_fx + 1e-6
        and reg_nm <= reg_un + 1e-6
        and (s_vs_myop >= 0.50 or reg_nm <= reg_my)
    )
    summary = dict(
        schema="origin166_exp_d_controllers/v1",
        fixed_observer=best_obs,
        fixed_gpu_ckpt=gpu_ckpt,
        budget_us=budget_us,
        matchups=match_results,
        exact_regret=exact_regret,
        p9_held=p9_held,
        science_cpu_seconds=cpu_s,
        wall_seconds=wall_s,
    )
    (OUT / "CONTROLLERS166.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print(
        "EXP_D_DONE",
        json.dumps(
            dict(
                p9_held=p9_held,
                vs_fixed=s_vs_fixed,
                vs_unc=s_vs_unc,
                vs_myop=s_vs_myop,
                reg_nm=reg_nm,
                reg_fx=reg_fx,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
