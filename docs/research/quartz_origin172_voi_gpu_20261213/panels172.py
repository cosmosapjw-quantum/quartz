"""C06 (Origin172-P2 NN-Guided Sealed Self-Play Panels):
Generate 3 sealed NN-guided self-play panels x 9 lanes x 3 controller sources
(fixed, alloc, alloc_gpu; 12 train + 6 eval games/arm/lane = 972 main NN-guided games)
using persistent Tier-(1, 12, 48) SocketGpuServer170 (frozen CKPT_COMBO171, budget_us=3000)
with Tromp-Taylor horizon go9_cn max_plies=162, chess max_plies=140, gomoku15_omok max_plies=90,
plus a 2x2 Go9 termination diagnostic (CPU rollout vs NN-guided x max_plies 72 vs 162)
and exact + canonical D4/Z2 board-symmetry train-vs-eval leakage filtering."""

from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import torch

from common172 import BIN, CKPT_COMBO171, D, FAMILY, OLD166, RUN, digest
from infer169 import held
from panels170 import exact_state_key, symmetry_orbit_key
from worker172 import (
    DEFAULT_BATCH_TIERS_172,
    SocketGpuServer170,
    load_checkpoint_file,
    make_worker172,
)

N_PANELS = 3
TRAIN_GAMES = 12
EVAL_GAMES = 6
BUDGET_US = 3000
SOURCES = ("fixed", "alloc", "alloc_gpu")
MODES = ("fixed", "alloc", "alloc_gpu", "tfix", "talloc", "talloc_gpu")
MODE_CTRL = {
    "fixed": ("fixed", False),
    "tfix": ("fixed", False),
    "alloc": ("budget_alloc", True),
    "talloc": ("budget_alloc", True),
    "alloc_gpu": ("budget_alloc_gpu", True),
    "talloc_gpu": ("budget_alloc_gpu", True),
}
MODE_SEED_OFF = {
    "fixed": 0,
    "alloc": 0,
    "alloc_gpu": 0,
    "tfix": 1,
    "talloc": 2,
    "talloc_gpu": 3,
}
MAX_PLIES_OVERRIDE = {
    "go9_cn": 162,
    "chess": 140,
    "gomoku15_omok": 90,
}


def run_one_selfplay(task):
    tag_prefix, lane, panel, mode, max_plies_override, gpu_spec, ckpt_sha = task
    seed = (
        17200000 + 10000 * panel + 100 * list(FAMILY).index(lane) + MODE_SEED_OFF[mode]
    )
    ctrl_name, uses_obs = MODE_CTRL[mode]
    n_games = EVAL_GAMES if mode.startswith("t") else TRAIN_GAMES
    obs = OLD166 / "exp_b_observers166" / f"obs_lofgo_no_{FAMILY[lane]}_plastic_ctm.bin"
    args = [
        str(BIN),
        "--coevol166",
        "selfplay_data",
        lane,
        str(n_games),
        str(seed),
        ctrl_name,
        "plastic_ctm" if uses_obs else "stat",
        str(obs) if uses_obs else "none",
        gpu_spec,
        str(BUDGET_US),
    ]
    if max_plies_override is not None:
        args.append(str(max_plies_override))
    env = dict(os.environ, Q170_CACHE_FAST="1")
    path = RUN / f"{tag_prefix}_{lane}_{mode}.jsonl.gz"
    t0 = time.monotonic()
    raw = subprocess.check_output(args, env=env, timeout=600)
    dt = time.monotonic() - t0
    rows = [json.loads(l) for l in raw.splitlines()]
    assert len({r["game_id"] for r in rows}) == n_games, (
        path.name,
        len({r["game_id"] for r in rows}),
    )
    fin = len({r["game_id"] for r in rows if r["finished"]})
    path.write_bytes(gzip.compress(raw, mtime=0))
    print(
        f"{path.name:44s} rows={len(rows):4d} fin={fin:2d}/{n_games:2d} ({dt:.2f}s)",
        flush=True,
    )
    source = (
        "fixed"
        if mode in ("fixed", "tfix")
        else ("alloc" if mode in ("alloc", "talloc") else "alloc_gpu")
    )
    return {
        "panel": panel,
        "tag": tag_prefix,
        "lane": lane,
        "mode": mode,
        "source": source,
        "split": "eval" if mode.startswith("t") else "train",
        "path": path.name,
        "seed": seed,
        "budget_us": BUDGET_US,
        "max_plies_override": max_plies_override,
        "nn_guided": gpu_spec != "none",
        "guide_checkpoint_sha256": ckpt_sha if gpu_spec != "none" else None,
        "games": n_games,
        "finished_games": fin,
        "rows": len(rows),
        "finished_rows": sum(1 for r in rows if r["finished"]),
        "seconds": dt,
        "sha256": digest(path),
        "observer_sha256": digest(obs) if uses_obs else None,
    }


def run_go9_2x2_diagnostic(sock_spec: str, ckpt_sha: str):
    diag = {}
    specs = (
        ("cpu_mp72", "none", 72, 17280001),
        ("cpu_mp162", "none", 162, 17280002),
        ("nn_mp72", sock_spec, 72, 17280003),
        ("nn_mp162", sock_spec, 162, 17280004),
    )
    env = dict(os.environ, Q170_CACHE_FAST="1")
    for name, gpu_spec, mp, seed in specs:
        args = [
            str(BIN),
            "--coevol166",
            "selfplay_data",
            "go9_cn",
            "12",
            str(seed),
            "fixed",
            "stat",
            "none",
            gpu_spec,
            str(BUDGET_US),
            str(mp),
        ]
        t0 = time.monotonic()
        raw = subprocess.check_output(args, env=env, timeout=300)
        dt = time.monotonic() - t0
        rows = [json.loads(l) for l in raw.splitlines()]
        fin_games = len({r["game_id"] for r in rows if r["finished"]})
        pass_top1 = sum(
            1
            for r in rows
            if r.get("visit_probs")
            and max(r["visit_probs"], key=lambda kv: kv[1])[0] == 81
        )
        mean_pass_prob = sum(
            dict(r.get("visit_probs", [])).get(81, 0.0) for r in rows
        ) / max(len(rows), 1)
        mean_plies = sum(r["plies"] for r in rows) / max(len(rows), 1)
        diag[name] = {
            "nn_guided": gpu_spec != "none",
            "guide_checkpoint_sha256": ckpt_sha if gpu_spec != "none" else None,
            "max_plies": mp,
            "seed": seed,
            "games": 12,
            "finished_games": fin_games,
            "rows": len(rows),
            "mean_plies": mean_plies,
            "pass_top1_plies": pass_top1,
            "mean_pass_visit_prob": mean_pass_prob,
            "seconds": dt,
        }
        print(
            f"[go9_diag] {name:10s} fin={fin_games:2d}/12 rows={len(rows):4d} "
            f"pass_top1={pass_top1:4d} mean_pass_p={mean_pass_prob:.4f} ({dt:.2f}s)",
            flush=True,
        )
    return diag


def audit_panel_leakage(tag_prefix: str, lanes):
    audit = {}
    for lane in lanes:

        def load(m):
            with gzip.open(RUN / f"{tag_prefix}_{lane}_{m}.jsonl.gz", "rt") as f:
                return [json.loads(l) for l in f]

        tr = {s: load(s) for s in SOURCES}
        ev = {m: load(m) for m in ("tfix", "talloc", "talloc_gpu")}
        all_train = tr["fixed"] + tr["alloc"] + tr["alloc_gpu"]
        seen_exact = {exact_state_key(r) for r in all_train}
        seen_sym = {symmetry_orbit_key(lane, r) for r in all_train}

        raw_eval = sum(len(v) for v in ev.values())
        ev_ex = {
            m: [r for r in rows if exact_state_key(r) not in seen_exact]
            for m, rows in ev.items()
        }
        exact_dropped = raw_eval - sum(len(v) for v in ev_ex.values())

        ev_sym = {
            m: [r for r in rows if symmetry_orbit_key(lane, r) not in seen_sym]
            for m, rows in ev_ex.items()
        }
        sym_extra_dropped = sum(len(v) for v in ev_ex.values()) - sum(
            len(v) for v in ev_sym.values()
        )

        train_pol_matched = min(len(tr[s]) for s in tr)
        train_val_matched = min(sum(r["finished"] for r in tr[s]) for s in tr)
        eval_pol_matched = min(len(ev_sym[m]) for m in ev_sym)
        eval_val_matched = min(sum(r["finished"] for r in ev_sym[m]) for m in ev_sym)

        audit[lane] = {
            "train_raw": {s: len(tr[s]) for s in tr},
            "train_matched_policy": train_pol_matched,
            "train_matched_terminal_value": train_val_matched,
            "eval_raw_total": raw_eval,
            "eval_exact_overlap_dropped": exact_dropped,
            "eval_symmetry_orbit_extra_dropped": sym_extra_dropped,
            "eval_clean": {m: len(ev_sym[m]) for m in ev_sym},
            "eval_matched_policy_each": eval_pol_matched,
            "eval_matched_terminal_value_each": eval_val_matched,
            "finished_games": {
                m: len(
                    {
                        r["game_id"]
                        for r in (tr[m] if m in tr else ev[m])
                        if r["finished"]
                    }
                )
                for m in MODES
            },
        }
    return audit


def main():
    net, ckpt_sha, key = load_checkpoint_file(CKPT_COMBO171)
    all_results = []
    go9_diag = None
    with torch.inference_mode():
        for lane in FAMILY:
            worker = make_worker172(
                net, lane, held(lane)[0], batch_tiers=DEFAULT_BATCH_TIERS_172
            )
            with tempfile.TemporaryDirectory(dir="/tmp") as td:
                sock = str(Path(td) / "eval.sock")
                srv = SocketGpuServer170(
                    worker,
                    sock,
                    key,
                    bin_in=True,
                    bin_out=True,
                    vectorized=True,
                    coalesce_ms=0.15,
                )
                gpu_spec = f"bin_io_fast_unix:{sock}"
                mp = MAX_PLIES_OVERRIDE.get(lane)
                lane_jobs = [
                    (f"rep172_{p}", lane, p, mode, mp, gpu_spec, ckpt_sha)
                    for p in range(N_PANELS)
                    for mode in MODES
                ]
                try:
                    with ThreadPoolExecutor(max_workers=3) as pool:
                        lane_res = list(pool.map(run_one_selfplay, lane_jobs))
                    all_results.extend(lane_res)
                    if lane == "go9_cn":
                        go9_diag = run_go9_2x2_diagnostic(gpu_spec, ckpt_sha)
                finally:
                    srv.close()
            del worker
    del net
    torch.cuda.empty_cache()

    panel_audits = {
        str(p): audit_panel_leakage(f"rep172_{p}", list(FAMILY))
        for p in range(N_PANELS)
    }
    gen_seconds_by_source = {
        src: float(sum(r["seconds"] for r in all_results if r["source"] == src))
        for src in SOURCES
    }
    finished_by_lane = {
        lane: {
            "total_games": sum(r["games"] for r in all_results if r["lane"] == lane),
            "finished_games": sum(
                r["finished_games"] for r in all_results if r["lane"] == lane
            ),
            "finished_rate": sum(
                r["finished_games"] for r in all_results if r["lane"] == lane
            )
            / max(sum(r["games"] for r in all_results if r["lane"] == lane), 1),
        }
        for lane in FAMILY
    }
    tot_exact = sum(
        a["eval_exact_overlap_dropped"]
        for pa in panel_audits.values()
        for a in pa.values()
    )
    tot_sym = sum(
        a["eval_symmetry_orbit_extra_dropped"]
        for pa in panel_audits.values()
        for a in pa.values()
    )
    tot_games = sum(r["games"] for r in all_results)
    tot_fin = sum(r["finished_games"] for r in all_results)

    index = {
        "schema": "origin172_panel_index_c06/v1",
        "binary_sha256": digest(BIN),
        "guide_checkpoint_name": CKPT_COMBO171.name,
        "guide_checkpoint_sha256": ckpt_sha,
        "nn_guided_selfplay": True,
        "budget_us": BUDGET_US,
        "batch_tiers": list(DEFAULT_BATCH_TIERS_172),
        "max_plies_override": MAX_PLIES_OVERRIDE,
        "n_panels": N_PANELS,
        "sources": list(SOURCES),
        "train_games_per_arm_per_lane": TRAIN_GAMES,
        "eval_games_per_arm_per_lane": EVAL_GAMES,
        "total_main_panel_games": tot_games,
        "total_main_panel_finished_games": tot_fin,
        "total_eval_exact_overlap_dropped": tot_exact,
        "total_eval_symmetry_orbit_extra_dropped": tot_sym,
        "gen_seconds_by_source": gen_seconds_by_source,
        "finished_by_lane": finished_by_lane,
        "go9_termination_2x2_diagnostic": go9_diag,
        "peak_vram_allocated_MiB": torch.cuda.max_memory_allocated() / 2**20,
        "peak_vram_reserved_MiB": torch.cuda.max_memory_reserved() / 2**20,
        "panels": panel_audits,
        "jobs": all_results,
    }
    (D / "panel_index.json").write_text(json.dumps(index, indent=2) + "\n")
    print(
        f"C06 panel_index.json written: {tot_games} NN-guided games ({tot_fin} finished), "
        f"exact_drops={tot_exact}, sym_extra_drops={tot_sym}, "
        f"chess_fin={finished_by_lane['chess']['finished_games']}/{finished_by_lane['chess']['total_games']}, "
        f"go9_fin={finished_by_lane['go9_cn']['finished_games']}/{finished_by_lane['go9_cn']['total_games']}"
    )


if __name__ == "__main__":
    main()
