"""C06 (N02): Same-root multi-branch counterfactual VOC decomposition (2,304 CPU roots + 576 live GPU q2 roots).
Separates delayed yield after unchanged first action, pure conditional VOI over (q0, q2),
prefix tree-state synergy vs direct_q2 (skipping q0), and real GPU GpuEval cost/gain vs CPU ShortRollout(20)."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from common170 import BIN, D, DOC169, FAMILY, OLD166, PREV168, RUN, RUN169, digest
from infer169 import held
import option169 as opt169
from worker170 import SocketGpuServer170, Worker170, load_checkpoint

CPU_ROOTS = 256
GPU_ROOTS = 64
CHALLENGE_ROOTS = 128


def generate_cpu_forks(prefix: str, n_roots: int, seed_base: int):
    def one_lane(item):
        idx, lane = item
        path = RUN / f"{prefix}_{lane}.jsonl.gz"
        seed = seed_base + idx * 100
        t0 = time.monotonic()
        raw = subprocess.check_output(
            [
                BIN,
                "--coevol166",
                "counterfactual_fork170",
                lane,
                str(n_roots),
                str(seed),
                "none",
            ],
            timeout=300,
        )
        rows = [json.loads(l) for l in raw.splitlines()]
        assert len(rows) == n_roots, (lane, len(rows))
        path.write_bytes(gzip.compress(raw, mtime=0))
        return lane, path.name, len(rows), time.monotonic() - t0, digest(path)

    with ThreadPoolExecutor(max_workers=6) as pool:
        res = list(pool.map(one_lane, enumerate(FAMILY)))
    return {
        lane: {"file": fn, "roots": n, "seconds": sec, "sha256": sha}
        for lane, fn, n, sec, sha in res
    }


def generate_gpu_forks(n_roots: int, seed_base: int):
    net, ckpt_sha, key = load_checkpoint("wide")
    meta = {}
    with torch.inference_mode():
        for idx, lane in enumerate(FAMILY):
            items = held(lane)
            worker = Worker170(net, lane, items[0], batch_tiers=(12, 48))
            path = RUN / f"forks170_gpu_{lane}.jsonl.gz"
            seed = seed_base + idx * 100
            with tempfile.TemporaryDirectory(dir="/tmp") as td:
                sock = str(Path(td) / "eval.sock")
                srv = SocketGpuServer170(
                    worker, sock, key, bin_in=True, bin_out=True, vectorized=True
                )
                t0 = time.monotonic()
                try:
                    raw = subprocess.check_output(
                        [
                            BIN,
                            "--coevol166",
                            "counterfactual_fork170",
                            lane,
                            str(n_roots),
                            str(seed),
                            f"bin_io_fast_unix:{sock}",
                        ],
                        timeout=300,
                    )
                finally:
                    srv.close()
                dt = time.monotonic() - t0
            rows = [json.loads(l) for l in raw.splitlines()]
            assert len(rows) == n_roots and all(
                r["actions"]["q0_gpu"] is not None for r in rows
            )
            path.write_bytes(gzip.compress(raw, mtime=0))
            meta[lane] = {
                "file": path.name,
                "roots": len(rows),
                "seconds": dt,
                "sha256": digest(path),
            }
            del worker
    del net
    torch.cuda.empty_cache()
    return ckpt_sha, meta


def load_forks(prefix: str):
    data = {}
    for lane in FAMILY:
        path = RUN / f"{prefix}_{lane}.jsonl.gz"
        with gzip.open(path, "rt") as f:
            data[lane] = [json.loads(l) for l in f]
    return data


def fit_frozen_historical_policy():
    """Fit frozen second-stage rule strictly on Origin166 + Origin168 + Origin169 historical traces (0 leakage)."""
    history = []
    hist_hashes = {}
    for lane in FAMILY:
        for path in (
            OLD166 / "exp_a_counterfactual166" / f"{lane}_cf.jsonl.gz",
            PREV168 / f"{lane}_cf.jsonl.gz",
            PREV168 / f"check_{lane}.jsonl.gz",
            RUN169 / f"options_{lane}.jsonl.gz",
        ):
            hist_hashes[f"{path.parent.name}/{path.name}"] = digest(path)
            history.extend(opt169.read(lane, path, fresh=False))
    return opt169.fit(history), len(history), hist_hashes


def eval_contrast(u_a, u_b, act_a, act_b):
    """Paired contrast U(act_a) - U(act_b): exact 0 if actions match; censored [-2, +2] if terminal unresolved."""
    if act_a == act_b:
        return 0.0, 0.0, 0.0, False
    if u_a is not None and u_b is not None:
        d = float(u_a - u_b)
        return d, d, d, False
    # Conservative censored sensitivity bounds [-2, +2] when either rollout hits ply cap
    return 0.0, -2.0, 2.0, True


def summarize_contrasts(lane_records, seed=170, draws=2000):
    rng = np.random.default_rng(seed)
    names = list(next(iter(lane_records.values()))[0].keys())
    cols = ("capped_gain", "lo", "hi", "cost_delta_us", "unchanged_gain")
    fam_counts = Counter(FAMILY.values())
    n_fams = len(fam_counts)
    size = (len(names), len(cols))
    macro = np.zeros(size)
    boots = np.zeros((draws, *size))
    by_fam = defaultdict(lambda: np.zeros(size))

    def pack(arr):
        return {k: dict(zip(cols, row.tolist())) for k, row in zip(names, arr)}

    for lane, rows in lane_records.items():
        v = np.asarray([[r[k] for k in names] for r in rows], dtype=np.float64)
        n = len(v)
        mean = v.mean(axis=0)
        fam = FAMILY[lane]
        by_fam[fam] += mean / fam_counts[fam]
        factor = 1.0 / (n_fams * fam_counts[fam])
        macro += mean * factor
        w = rng.multinomial(n, np.ones(n) / n, size=draws)
        boots += (w @ v.reshape(n, -1)).reshape((draws, *size)) * (factor / n)

    out = pack(macro)
    for i, k in enumerate(names):
        out[k]["bootstrap95"] = {
            cols[j]: np.quantile(boots[:, i, j], [0.025, 0.975]).tolist()
            for j in (0, 3, 4)
        }
    return {
        "macro": out,
        "by_family": {fam: pack(arr) for fam, arr in by_fam.items()},
        "draws": draws,
        "seed": seed,
    }


def analyze_panel(forks_by_lane, frozen_model, include_gpu=False):
    lane_records = {}
    counts = {}
    decisions = Counter()
    for lane, rows in forks_by_lane.items():
        recs = []
        n_s1_unchanged = 0
        n_censored = 0
        for r in rows:
            s1 = bool(r["s1_flip"])
            if not s1:
                n_s1_unchanged += 1
            x = tuple(r["x_after_q0"])
            d = opt169.policy("primary", s1, x, frozen_model)
            decisions[str(d)] += 1

            acts = r["actions"]
            costs = r["costs_us"]
            utils = r["utilities"]

            def get_branch(choice):
                if choice == -1:
                    return acts["q0"], utils["q0"], 0.0
                key = f"q0_q{choice}"
                return acts[key], utils[key], float(costs[key])

            a_d, u_d, c_d = get_branch(d)
            a_q0, u_q0, c_q0 = acts["q0"], utils["q0"], float(costs["q0"])
            a_q0q2, u_q0q2, c_q0q2 = (
                acts["q0_q2"],
                utils["q0_q2"],
                float(costs["q0_q2"]),
            )
            a_dq2, u_dq2, c_dq2 = (
                acts["direct_q2"],
                utils["direct_q2"],
                float(costs["direct_q2"]),
            )
            a_base, u_base = acts["base"], utils["base"]

            def mk(ua, ub, aa, ab, cd):
                g, lo, hi, cens = eval_contrast(ua, ub, aa, ab)
                return (g, lo, hi, cd, g * (0.0 if s1 else 1.0)), cens

            rec = {}
            rec["primary_minus_q0_stop"], c1 = mk(u_d, u_q0, a_d, a_q0, c_d)
            rec["fixed_q0q2_minus_q0_stop"], c2 = mk(u_q0q2, u_q0, a_q0q2, a_q0, c_q0q2)
            rec["pure_voi_primary_minus_q0q2"], c3 = mk(
                u_d, u_q0q2, a_d, a_q0q2, c_d - c_q0q2
            )
            rec["prefix_synergy_q0q2_minus_direct_q2"], c4 = mk(
                u_q0q2, u_dq2, a_q0q2, a_dq2, c_q0 + c_q0q2 - c_dq2
            )
            rec["skip_q0_direct_q2_minus_primary"], c5 = mk(
                u_dq2, u_d, a_dq2, a_d, c_dq2 - (c_q0 + c_d)
            )
            rec["direct_q2_minus_q0_stop"], c6 = mk(
                u_dq2, u_q0, a_dq2, a_q0, c_dq2 - c_q0
            )
            rec["q0_stop_minus_base"], c7 = mk(u_q0, u_base, a_q0, a_base, c_q0)
            if include_gpu:
                a_gpu, u_gpu, c_gpu = (
                    acts["q0_gpu"],
                    utils["q0_gpu"],
                    float(costs["q0_gpu"]),
                )
                rec["live_gpu_q2_minus_q0_stop"], cg1 = mk(
                    u_gpu, u_q0, a_gpu, a_q0, c_gpu
                )
                rec["live_gpu_q2_minus_cpu_q2"], cg2 = mk(
                    u_gpu, u_q0q2, a_gpu, a_q0q2, c_gpu - c_q0q2
                )
                if cg1 or cg2:
                    n_censored += 1
            elif c1 or c2 or c3 or c4 or c5 or c6 or c7:
                n_censored += 1
            recs.append(rec)
        lane_records[lane] = recs
        counts[lane] = {
            "roots": len(rows),
            "first_unchanged_s1_0": n_s1_unchanged,
            "roots_with_any_censored_branch": n_censored,
        }
    return {
        "counts": counts,
        "primary_second_decisions": dict(decisions),
        **summarize_contrasts(lane_records),
    }


def main():
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    frozen_model, hist_roots, hist_hashes = fit_frozen_historical_policy()
    cpu_meta = generate_cpu_forks("forks170", CPU_ROOTS, 1701000)
    chal_meta = generate_cpu_forks("challenge170", CHALLENGE_ROOTS, 1702000)
    gpu_ckpt_sha, gpu_meta = generate_gpu_forks(GPU_ROOTS, 1703000)

    cpu_analysis = analyze_panel(
        load_forks("forks170"), frozen_model, include_gpu=False
    )
    gpu_analysis = analyze_panel(
        load_forks("forks170_gpu"), frozen_model, include_gpu=True
    )

    # Check whether pure_voi or live_gpu passes non-zero positive lower bound -> shadow decision
    pv = cpu_analysis["macro"]["pure_voi_primary_minus_q0q2"]
    lg = gpu_analysis["macro"]["live_gpu_q2_minus_q0_stop"]
    pure_voi_supported = pv["bootstrap95"]["capped_gain"][0] > 0.0 and pv["lo"] > 0.0
    live_gpu_supported = lg["bootstrap95"]["capped_gain"][0] > 0.0 and lg["lo"] > 0.0

    out = {
        "schema": "origin170_option_support_n02/v1",
        "binary_sha256": digest(BIN),
        "gpu_checkpoint_sha256": gpu_ckpt_sha,
        "history_roots_for_frozen_fit": hist_roots,
        "history_hashes": hist_hashes,
        "cpu_fork_files": cpu_meta,
        "challenge_fork_files": chal_meta,
        "gpu_fork_files": gpu_meta,
        "cpu_2304_roots_same_root_fork": cpu_analysis,
        "gpu_576_roots_live_q2_calibration": gpu_analysis,
        "activation_check": {
            "pure_conditional_voi_supported": pure_voi_supported,
            "live_gpu_q2_supported": live_gpu_supported,
            "controller_status": "ACTIVE"
            if (pure_voi_supported or live_gpu_supported)
            else "SHADOW_HOLD",
        },
    }
    (D / "option_support.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    m = cpu_analysis["macro"]
    gm = gpu_analysis["macro"]
    print(
        "N02 option_support.json written:",
        f"primary-q0={m['primary_minus_q0_stop']['capped_gain']:+.5f} (95% {m['primary_minus_q0_stop']['bootstrap95']['capped_gain']}),",
        f"pure_voi={m['pure_voi_primary_minus_q0q2']['capped_gain']:+.5f},",
        f"skip_q0-primary={m['skip_q0_direct_q2_minus_primary']['capped_gain']:+.5f} ({m['skip_q0_direct_q2_minus_primary']['cost_delta_us']:+.1f}us),",
        f"live_gpu-q0={gm['live_gpu_q2_minus_q0_stop']['capped_gain']:+.5f} ({gm['live_gpu_q2_minus_q0_stop']['cost_delta_us']:+.1f}us),",
        f"status={out['activation_check']['controller_status']}",
    )


if __name__ == "__main__":
    main()
