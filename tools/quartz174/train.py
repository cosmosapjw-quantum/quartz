"""Origin174 C07: 36-fit matched-budget causal GPU training experiment (METHODS.md §4) +
leak-free teacher-free (I9=0) multi-generation all7 co-evolution (Gen0 -> Gen1 -> Gen2) with all 5
causal interventions and zero Gen0/Gen1/Gen2 train-eval overlap."""

from __future__ import annotations

import gzip
import hashlib
import hmac
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
RUN = Path("/home/cosmosapjw/quantum/research/quartz_origin174_production_run")
ATTEMPT = int(os.environ.get("QUARTZ174_ATTEMPT", "1"))
EXT_RAW = Path("/mnt/extdrive/QuartzResearch/quartz_origin174_prod_run") / (
    "c07_training" if ATTEMPT == 1 else f"c07_training_a{ATTEMPT}"
)
BIN = Path(os.environ.get("QUARTZ174_BIN", str(RUN / "target/release/mcts_demo")))
DOC173 = ROOT / "docs/research/quartz_origin173_prod_release_20261214"

os.environ["Q173_BIN"] = str(BIN)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(DOC173) not in sys.path:
    sys.path.insert(0, str(DOC173))

from common173 import ALL_LANES, CKPT_COMBO171, FAMILY, OLD166, digest  # noqa: E402
from infer169 import held  # noqa: E402
from model168 import batch, contrast, take  # noqa: E402
from training169 import BATCH, EPOCHS, WIDTH, Reader, relative  # noqa: E402
from training170 import fam_avg, make_orthogonal_q  # noqa: E402
from tools.quartz174.split import (  # noqa: E402
    build_leak_free_eval_subset,
    load_origin171_gen0_rows,
    load_rows_gz,
    validate_rows_strict_v174,
    verify_split_no_leakage,
)
from tools.quartz174.worker174 import (  # noqa: E402
    DEFAULT_BATCH_TIERS_173,
    SocketGpuServer174,
    load_checkpoint_file,
    make_worker173,
)

ALL_FAMILIES = ("tictactoe", "othello", "connect4", "hex", "chess", "gomoku", "go")
HEADS = ((0, "mean"), (1, "spread"), (2, "matched_mean"))
TRAIN_SEEDS = tuple(1740 + 100 * (ATTEMPT - 1) + i for i in (1, 2, 3))
BUDGET_US = 3000
EVAL_BATCH = 256
TRAIN_GAMES = 16
EVAL_GAMES = 8
MAX_PLIES_SELFPLAY = {
    "go9_cn": 260,
    "chess": 300,
    "gomoku15_omok": 180,
}

Q_ROT = None


def _gpu_util_pct() -> float | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        return float(out.splitlines()[0].strip())
    except Exception:
        return None


def generate_selfplay_arm(
    tag: str,
    ckpt_path: Path,
    ctrl_mode: str,
    obs_kind: str,
    base_seed: int,
    n_games: int,
    out_dir: Path,
) -> tuple[str, dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Generate self-play panel across all 9 lanes from `ckpt_path` under fixed `BUDGET_US`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    net, ckpt_sha, key = load_checkpoint_file(ckpt_path)
    rows_by_lane: dict[str, list[dict[str, Any]]] = {}
    jobs: list[dict[str, Any]] = []

    with torch.inference_mode():
        for idx, lane in enumerate(ALL_LANES):
            items = held(lane)
            worker = make_worker173(
                net, lane, items[0], batch_tiers=DEFAULT_BATCH_TIERS_173
            )
            obs = (
                OLD166
                / "exp_b_observers166"
                / f"obs_lofgo_no_{FAMILY[lane]}_plastic_ctm.bin"
            )
            obs_arg = str(obs) if obs_kind != "stat" else "none"
            mp = MAX_PLIES_SELFPLAY.get(lane)
            out_p = out_dir / f"{tag}_{lane}.jsonl.gz"
            seed = int(base_seed + idx * 101)
            if out_p.is_file():
                rows = load_rows_gz(out_p)
                if len({r["game_id"] for r in rows}) == n_games:
                    for r in rows:
                        r["_source_tag"] = f"{tag}_{lane}"
                    fin_games = len({r["game_id"] for r in rows if r["finished"]})
                    fin_rows = sum(1 for r in rows if r["finished"])
                    rows_by_lane[lane] = rows
                    jobs.append(
                        {
                            "tag": tag,
                            "lane": lane,
                            "ctrl_mode": ctrl_mode,
                            "obs_kind": obs_kind,
                            "path": str(out_p),
                            "sha256": digest(out_p),
                            "guide_checkpoint": str(ckpt_path),
                            "guide_checkpoint_sha256": ckpt_sha,
                            "seed": seed,
                            "budget_us": BUDGET_US,
                            "max_plies_override": mp,
                            "games": n_games,
                            "finished_games": fin_games,
                            "rows": len(rows),
                            "finished_rows": fin_rows,
                            "seconds": 0.0,
                            "reused_existing_panel": True,
                        }
                    )
                    print(
                        f"[C07 reuse:{tag}] {lane:16s} rows={len(rows):4d} fin={fin_games:2d}/{n_games:2d}",
                        flush=True,
                    )
                    continue
            with tempfile.TemporaryDirectory(dir="/tmp") as td:
                sock = str(Path(td) / "eval_sp.sock")
                srv = SocketGpuServer174(
                    worker,
                    sock,
                    key,
                    ckpt_sha,
                    bin_in=True,
                    bin_out=True,
                    vectorized=True,
                )
                gpu_spec = f"bin_io_fast_unix:{sock}"
                env = dict(
                    os.environ,
                    Q170_CACHE_FAST="1",
                    QUARTZ173_PROD="1",
                    OMP_NUM_THREADS="1",
                    RAYON_NUM_THREADS="1",
                )
                args = [
                    str(BIN),
                    "--coevol166",
                    "selfplay_data",
                    lane,
                    str(n_games),
                    str(seed),
                    ctrl_mode,
                    obs_kind,
                    obs_arg,
                    gpu_spec,
                    str(BUDGET_US),
                ]
                if mp is not None:
                    args.append(str(mp))
                t0 = time.monotonic()
                try:
                    raw = subprocess.check_output(args, env=env, timeout=900)
                finally:
                    srv.close()
                dt = time.monotonic() - t0
            del worker
            out_p.write_bytes(gzip.compress(raw, mtime=0))
            rows = [json.loads(l) for l in raw.splitlines() if l.strip()]
            for r in rows:
                r["_source_tag"] = f"{tag}_{lane}"
            assert len({r["game_id"] for r in rows}) == n_games, (tag, lane)
            fin_games = len({r["game_id"] for r in rows if r["finished"]})
            fin_rows = sum(1 for r in rows if r["finished"])
            rows_by_lane[lane] = rows
            jobs.append(
                {
                    "tag": tag,
                    "lane": lane,
                    "ctrl_mode": ctrl_mode,
                    "obs_kind": obs_kind,
                    "path": str(out_p),
                    "sha256": digest(out_p),
                    "guide_checkpoint": str(ckpt_path),
                    "guide_checkpoint_sha256": ckpt_sha,
                    "seed": seed,
                    "budget_us": BUDGET_US,
                    "max_plies_override": mp,
                    "games": n_games,
                    "finished_games": fin_games,
                    "rows": len(rows),
                    "finished_rows": fin_rows,
                    "seconds": dt,
                }
            )
            print(
                f"[C07 gen:{tag}] {lane:16s} ctrl={ctrl_mode:11s} rows={len(rows):4d} "
                f"fin={fin_games:2d}/{n_games:2d} ({dt:.1f}s)",
                flush=True,
            )
    del net
    torch.cuda.empty_cache()
    return ckpt_sha, rows_by_lane, jobs


def match_arm_counts(
    fixed_rows: list[dict[str, Any]],
    quartz_rows: list[dict[str, Any]],
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Match exact valid terminal count `k` AND exact non-terminal count `u` (total `n = k + u`)
    between fixed and quartz arms, recording exact subsampling indices for reproducibility."""
    k = min(
        sum(bool(r["finished"]) for r in fixed_rows),
        sum(bool(r["finished"]) for r in quartz_rows),
    )
    u = min(
        sum(not bool(r["finished"]) for r in fixed_rows),
        sum(not bool(r["finished"]) for r in quartz_rows),
    )
    n = k + u

    def subsample(rows: list[dict[str, Any]], s: int):
        fin_idx = [i for i, r in enumerate(rows) if r["finished"]]
        non_idx = [i for i, r in enumerate(rows) if not r["finished"]]
        rng = random.Random(s)
        rng.shuffle(fin_idx)
        rng.shuffle(non_idx)
        chosen = sorted(fin_idx[:k] + non_idx[:u])
        return [rows[i] for i in chosen], chosen

    f_sub, f_idx = subsample(fixed_rows, seed)
    q_sub, q_idx = subsample(quartz_rows, seed + 17)
    assert len(f_sub) == len(q_sub) == n
    assert (
        sum(bool(r["finished"]) for r in f_sub)
        == sum(bool(r["finished"]) for r in q_sub)
        == k
    )
    return (
        f_sub,
        q_sub,
        {
            "matched_rows": n,
            "matched_terminal_rows": k,
            "matched_nonterminal_rows": u,
            "fixed_raw_rows": len(fixed_rows),
            "quartz_raw_rows": len(quartz_rows),
            "fixed_indices": f_idx,
            "quartz_indices": q_idx,
        },
    )


@torch.inference_mode()
def evaluate_reader_v174(
    net: Reader, test_batches: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    global Q_ROT
    if Q_ROT is None:
        Q_ROT = make_orthogonal_q(WIDTH, 1749)
    net.eval()
    lanes: dict[str, Any] = {}
    for lane, b in test_batches.items():
        n = len(b["X"])
        pred, shadow, ce_l, ranks = [], [], [], []
        col_dv, rot_dv, perm_dv = [], [], []
        col_mse_num = 0.0
        rot_mse_num = 0.0
        end_count = 0

        for i in range(0, n, EVAL_BATCH):
            s = take(b, torch.arange(i, min(i + EVAL_BATCH, n), device="cuda"))
            logit, v, base, c, _ = net(s)
            pred.append(v)
            shadow.append(base)
            ce_l.append(-(s["pi"] * logit.log_softmax(1)).sum(1))
            ranks.append(contrast(c)[1])

            mu0 = c.mean(1)
            mu_exp = mu0.unsqueeze(1).expand_as(c)
            f_col = (
                mu0 / (mu0.abs().mean(-1, keepdim=True) + 1e-8)
                if net.moment == 2
                else relative(mu_exp)
            )
            v_col = (
                net.core.val_head(
                    torch.cat([mu0 + net.delta(f_col), s["G"]], 1)
                ).squeeze(-1)
                if net.moment
                else base
            )
            col_dv.append((v - v_col).abs())

            x_c = c - mu_exp
            c_rot = mu_exp + torch.matmul(x_c, Q_ROT)
            mu_r = c_rot.mean(1)
            f_rot = (
                mu_r / (mu_r.abs().mean(-1, keepdim=True) + 1e-8)
                if net.moment == 2
                else relative(c_rot)
            )
            v_rot = (
                net.core.val_head(
                    torch.cat([mu_r + net.delta(f_rot), s["G"]], 1)
                ).squeeze(-1)
                if net.moment
                else base
            )
            rot_dv.append((v - v_rot).abs())

            perm = torch.arange(c.size(1) - 1, -1, -1, device="cuda")
            c_perm = c[:, perm, :]
            mu_p = c_perm.mean(1)
            f_p = (
                mu_p / (mu_p.abs().mean(-1, keepdim=True) + 1e-8)
                if net.moment == 2
                else relative(c_perm)
            )
            v_perm = (
                net.core.val_head(
                    torch.cat([mu_p + net.delta(f_p), s["G"]], 1)
                ).squeeze(-1)
                if net.moment
                else base
            )
            perm_dv.append((v - v_perm).abs())

            em = s["end"]
            if em.any():
                col_mse_num += float((v_col[em] - s["z"][em]).square().sum())
                rot_mse_num += float((v_rot[em] - s["z"][em]).square().sum())
                end_count += int(em.sum())

        pred_t = torch.cat(pred)
        shadow_t = torch.cat(shadow)
        end = b["end"]
        ok = bool(end.any())

        def mse(y):
            return float((y[end] - b["z"][end]).square().mean()) if ok else None

        row = {
            "mse": mse(pred_t),
            "disabled_mse": mse(shadow_t),
            "ce": float(torch.cat(ce_l).mean()),
            "rank": float(torch.cat(ranks).mean()),
            "sensitivity_disable": float((pred_t - shadow_t).abs().mean()),
            "collapse_abs_dv": float(torch.cat(col_dv).mean()),
            "collapse_mse": (col_mse_num / end_count)
            if (ok and end_count > 0)
            else None,
            "rot_abs_dv": float(torch.cat(rot_dv).mean()),
            "rot_mse": (rot_mse_num / end_count) if (ok and end_count > 0) else None,
            "slot_perm_max_dv": float(torch.cat(perm_dv).max()),
        }
        assert row["slot_perm_max_dv"] <= 1e-4, (
            lane,
            net.moment,
            row["slot_perm_max_dv"],
        )
        lanes[lane] = row

    c_zero = torch.full((2, 16, WIDTH), 0.5, device="cuda")
    c_k1 = torch.randn((2, 1, WIDTH), device="cuda")
    assert (
        torch.isfinite(relative(c_zero)).all() and torch.isfinite(relative(c_k1)).all()
    )

    family_mse = {}
    for fam in ALL_FAMILIES:
        vals = [
            r["mse"]
            for l, r in lanes.items()
            if FAMILY[l] == fam and r["mse"] is not None
        ]
        family_mse[fam] = float(np.mean(vals)) if vals else None
    active_fams = [fam for fam in ALL_FAMILIES if family_mse[fam] is not None]

    return {
        "all_active_mse": fam_avg(lanes, "mse"),
        "disabled_active_mse": fam_avg(lanes, "disabled_mse"),
        "ce": fam_avg(lanes, "ce"),
        "rank": fam_avg(lanes, "rank"),
        "sensitivity_disable": fam_avg(lanes, "sensitivity_disable"),
        "collapse_abs_dv": fam_avg(lanes, "collapse_abs_dv"),
        "collapse_active_mse": fam_avg(lanes, "collapse_mse"),
        "rot_abs_dv": fam_avg(lanes, "rot_abs_dv"),
        "rot_active_mse": fam_avg(lanes, "rot_mse"),
        "slot_perm_max_dv": max(v["slot_perm_max_dv"] for v in lanes.values()),
        "zero_variance_finite": True,
        "active_value_families": active_fams,
        "n_active_value_families": len(active_fams),
        "family_mse": family_mse,
        "lanes": lanes,
    }


def train_one_fit(
    train_batches: dict[str, dict[str, Any]],
    test_batches: dict[str, dict[str, Any]],
    *,
    moment: int,
    head_name: str,
    seed: int,
    ckpt_path: Path,
    meta: dict[str, Any],
) -> dict[str, Any]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    net = Reader(moment).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    with torch.no_grad():
        v0 = net(take(test_batches["tictactoe"], torch.arange(2, device="cuda")))
        init_parity = float((v0[2] - v0[4]).abs().max())
        assert init_parity <= 1e-6, init_parity

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    losses = []
    steps = 0
    for _ in range(EPOCHS):
        jobs = []
        for lane, g in train_batches.items():
            idx = rng.permutation(len(g["X"]))
            for k in range(0, len(idx), BATCH):
                jobs.append((lane, idx[k : k + BATCH]))
        rng.shuffle(jobs)
        terms = []
        for lane, ip in jobs:
            bp = take(train_batches[lane], torch.as_tensor(ip, device="cuda"))
            logits, pred, *_ = net(bp)
            loss = (
                -(bp["pi"] * logits.log_softmax(1)).sum(1)
                + (pred - bp["z"]).square() * bp["end"]
            ).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            steps += 1
            terms.append(loss.detach())
        losses.append(float(torch.stack(terms).mean()))
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    gpu_util = _gpu_util_pct()

    cfg = dict(
        width=WIDTH,
        depth=2,
        K=16,
        head=head_name,
        moment=moment,
        seed=seed,
        teacher_free=True,
        **meta,
    )
    torch.save({"cfg": cfg, "model_state_dict": net.state_dict()}, ckpt_path)
    metrics = evaluate_reader_v174(net, test_batches)
    del net, opt
    torch.cuda.empty_cache()

    rec = {
        "ckpt_path": str(ckpt_path),
        "ckpt_sha256": digest(ckpt_path),
        "head": head_name,
        "moment": moment,
        "seed": seed,
        "steps": steps,
        "epochs": EPOCHS,
        "batch_size": BATCH,
        "train_seconds": dt,
        "gpu_util_pct": gpu_util,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "metrics": metrics,
        **meta,
    }
    print(
        f"[C07 fit] {ckpt_path.name:44s} steps={steps:3d} ({dt:.2f}s) "
        f"MSE={metrics['all_active_mse']:.5f} CE={metrics['ce']:.5f} "
        f"fams={metrics['n_active_value_families']}/7 perm={metrics['slot_perm_max_dv']:.2e}",
        flush=True,
    )
    return rec


def derive_attempt_seed(
    protocol_sha: str, seeds_cfg: dict[str, Any], key: str, attempt: int
) -> int:
    if attempt == 1:
        return int(seeds_cfg[key])
    mac = hmac.new(
        protocol_sha.encode("utf-8"),
        f"origin174/attempt-{attempt}/{key}".encode("utf-8"),
        hashlib.sha256,
    ).digest()
    return int.from_bytes(mac[:4], "big") & 0x3FFFFFFF


def main():
    t_all = time.perf_counter()
    EXT_RAW.mkdir(parents=True, exist_ok=True)
    protocol_path = ROOT / "docs/research/quartz_origin174/protocol.json"
    protocol_sha = digest(protocol_path)
    protocol = json.loads(protocol_path.read_text())
    cand = json.loads(
        (ROOT / "docs/research/quartz_origin174/candidate.json").read_text()
    )
    frozen_ctrl = cand["frozen_deployment_candidate"]["controller_mode"]
    frozen_head = cand["frozen_deployment_candidate"]["primary_shipping_head"]
    seeds_cfg = protocol["seed_commitments"]

    torch.cuda.reset_peak_memory_stats()
    print(
        f"[C07 attempt={ATTEMPT}] Starting 36-fit causal training + leak-free multi-gen all7 "
        f"(ctrl={frozen_ctrl}, head={frozen_head}, seeds={TRAIN_SEEDS})",
        flush=True,
    )

    # 1. Load Origin171 Gen0 rows per lane (for zero cross-generation leakage!)
    gen0_by_lane = {lane: load_origin171_gen0_rows(lane) for lane in ALL_LANES}

    # 2. Generate 2 independent confirmatory training panels (each: fixed vs frozen_ctrl) + 1 strictly disjoint eval pool
    panel_seeds = {
        "panel1": derive_attempt_seed(
            protocol_sha, seeds_cfg, "confirmatory_c07_panel1", ATTEMPT
        ),
        "panel2": derive_attempt_seed(
            protocol_sha, seeds_cfg, "confirmatory_c07_panel2", ATTEMPT
        ),
    }
    eval_base_seed = derive_attempt_seed(
        protocol_sha, seeds_cfg, "confirmatory_c07_multigen_g1", ATTEMPT
    )
    g2_base_seed = derive_attempt_seed(
        protocol_sha, seeds_cfg, "confirmatory_c07_multigen_g2", ATTEMPT
    )

    gen_jobs = []
    panels_raw: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {}
    for pname, pseed in panel_seeds.items():
        panels_raw[pname] = {}
        _, r_fix, j_fix = generate_selfplay_arm(
            f"{pname}_fixed",
            CKPT_COMBO171,
            "fixed",
            "stat",
            pseed,
            TRAIN_GAMES,
            EXT_RAW / "panels",
        )
        _, r_qtz, j_qtz = generate_selfplay_arm(
            f"{pname}_quartz",
            CKPT_COMBO171,
            frozen_ctrl,
            "plastic_ctm",
            pseed,
            TRAIN_GAMES,
            EXT_RAW / "panels",
        )
        panels_raw[pname]["fixed"] = r_fix
        panels_raw[pname]["quartz"] = r_qtz
        gen_jobs.extend(j_fix + j_qtz)

    # Disjoint confirmatory eval pool (both fixed and quartz arms at independent eval seed so neither arm's policy dominates eval!)
    _, eval_fix, j_ev_fix = generate_selfplay_arm(
        "eval_pool_fixed",
        CKPT_COMBO171,
        "fixed",
        "stat",
        eval_base_seed,
        EVAL_GAMES,
        EXT_RAW / "panels",
    )
    _, eval_qtz, j_ev_qtz = generate_selfplay_arm(
        "eval_pool_quartz",
        CKPT_COMBO171,
        frozen_ctrl,
        "plastic_ctm",
        eval_base_seed + 50000,
        EVAL_GAMES,
        EXT_RAW / "panels",
    )
    gen_jobs.extend(j_ev_fix + j_ev_qtz)

    # 3. Match valid terminal & state counts per lane inside each panel, saving subsampling indices
    matched_panels: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {
        "panel1": {"fixed": {}, "quartz": {}},
        "panel2": {"fixed": {}, "quartz": {}},
    }
    subsampling_manifest: dict[str, Any] = {}
    for pi, pname in enumerate(("panel1", "panel2")):
        subsampling_manifest[pname] = {}
        for li, lane in enumerate(ALL_LANES):
            f_sub, q_sub, meta = match_arm_counts(
                panels_raw[pname]["fixed"][lane],
                panels_raw[pname]["quartz"][lane],
                seed=1740700 + pi * 100 + li,
            )
            matched_panels[pname]["fixed"][lane] = f_sub
            matched_panels[pname]["quartz"][lane] = q_sub
            subsampling_manifest[pname][lane] = meta

    sub_idx_path = EXT_RAW / "subsampling_indices_c07.json"
    sub_idx_path.write_text(
        json.dumps(subsampling_manifest, indent=2) + "\n", encoding="utf-8"
    )

    # 4. Build strictly disjoint leak-free 36-fit test set excluding Gen0 + ALL panel1/panel2 train rows
    test_36_rows: dict[str, list[dict[str, Any]]] = {}
    test_36_audit: dict[str, Any] = {}
    for li, lane in enumerate(ALL_LANES):
        all_tr_lane = (
            panels_raw["panel1"]["fixed"][lane]
            + panels_raw["panel1"]["quartz"][lane]
            + panels_raw["panel2"]["fixed"][lane]
            + panels_raw["panel2"]["quartz"][lane]
        )
        ev_pool_lane = eval_fix[lane] + eval_qtz[lane]
        sel_rows, sel_idx, aud = build_leak_free_eval_subset(
            lane,
            all_tr_lane,
            ev_pool_lane,
            gen0_rows=gen0_by_lane[lane],
            max_eval=600,
            seed=1740750 + li,
            exclude_opening_groups=False,
        )
        aud["selected_indices_sha256"] = digest(sub_idx_path)[:16]
        test_36_rows[lane] = sel_rows
        test_36_audit[lane] = aud

    test_36_batches = {lane: batch(rows) for lane, rows in test_36_rows.items()}

    # 5. Evaluate Gen0 baseline on 36-fit leak-free test set
    gen0_ck = torch.load(CKPT_COMBO171, map_location="cuda", weights_only=True)
    gen0_net = Reader(int(gen0_ck["cfg"]["moment"])).cuda()
    gen0_net.load_state_dict(gen0_ck["model_state_dict"])
    gen0_metrics_36 = evaluate_reader_v174(gen0_net, test_36_batches)
    del gen0_net
    torch.cuda.empty_cache()

    # 6. Train all 36 matched GPU fits (2 panels x 2 generators x 3 heads x 3 seeds)
    fits_36: list[dict[str, Any]] = []
    for pname in ("panel1", "panel2"):
        for arm in ("fixed", "quartz"):
            tr_batches = {
                lane: batch(matched_panels[pname][arm][lane]) for lane in ALL_LANES
            }
            for seed in TRAIN_SEEDS:
                for moment, head_name in HEADS:
                    ck_p = EXT_RAW / f"fit174_{pname}_{arm}_s{seed}_{head_name}.pt"
                    rec = train_one_fit(
                        tr_batches,
                        test_36_batches,
                        moment=moment,
                        head_name=head_name,
                        seed=seed,
                        ckpt_path=ck_p,
                        meta={
                            "experiment": "causal_36fit",
                            "panel": pname,
                            "generator": arm,
                        },
                    )
                    fits_36.append(rec)
            del tr_batches
            torch.cuda.empty_cache()

    assert len(fits_36) == 36, len(fits_36)
    # Verify exact step parity between fixed and quartz inside each panel!
    for pname in ("panel1", "panel2"):
        f_steps = {
            r["steps"]
            for r in fits_36
            if r["panel"] == pname and r["generator"] == "fixed"
        }
        q_steps = {
            r["steps"]
            for r in fits_36
            if r["panel"] == pname and r["generator"] == "quartz"
        }
        assert f_steps == q_steps and len(f_steps) == 1, (pname, f_steps, q_steps)

    # Aggregate Delta_train(B) = mean_s[ L_test(Fixed) - L_test(Quartz) ] (> 0 favors Quartz)
    causal_summary: dict[str, Any] = {}
    for _, head_name in HEADS:
        per_panel = {}
        d_mse_panels, d_ce_panels = [], []
        for pname in ("panel1", "panel2"):
            f_recs = [
                r
                for r in fits_36
                if r["panel"] == pname
                and r["generator"] == "fixed"
                and r["head"] == head_name
            ]
            q_recs = [
                r
                for r in fits_36
                if r["panel"] == pname
                and r["generator"] == "quartz"
                and r["head"] == head_name
            ]
            f_mse = float(np.mean([r["metrics"]["all_active_mse"] for r in f_recs]))
            q_mse = float(np.mean([r["metrics"]["all_active_mse"] for r in q_recs]))
            f_ce = float(np.mean([r["metrics"]["ce"] for r in f_recs]))
            q_ce = float(np.mean([r["metrics"]["ce"] for r in q_recs]))
            d_mse = f_mse - q_mse
            d_ce = f_ce - q_ce
            d_mse_panels.append(d_mse)
            d_ce_panels.append(d_ce)
            per_panel[pname] = {
                "fixed_mse": f_mse,
                "quartz_mse": q_mse,
                "delta_train_mse": d_mse,
                "fixed_ce": f_ce,
                "quartz_ce": q_ce,
                "delta_train_ce": d_ce,
            }
        causal_summary[head_name] = {
            "per_panel": per_panel,
            "mean_delta_train_mse": float(np.mean(d_mse_panels)),
            "mean_delta_train_ce": float(np.mean(d_ce_panels)),
            "panel_agreement_mse_positive": all(x > 0 for x in d_mse_panels),
            "panel_agreement_ce_positive": all(x > 0 for x in d_ce_panels),
        }

    # 7. Part B: Leak-free teacher-free (I9=0) multi-generation all7 co-evolution (Gen0 -> Gen1 -> Gen2)
    gen1_guide_ckpt = (
        EXT_RAW / f"fit174_panel1_quartz_s{TRAIN_SEEDS[0]}_{frozen_head}.pt"
    )
    assert gen1_guide_ckpt.exists(), gen1_guide_ckpt
    _, g2_tr_rows, j_g2_tr = generate_selfplay_arm(
        "multigen_gen2_train",
        gen1_guide_ckpt,
        frozen_ctrl,
        "plastic_ctm",
        g2_base_seed,
        TRAIN_GAMES,
        EXT_RAW / "panels",
    )
    _, g2_ev_rows, j_g2_ev = generate_selfplay_arm(
        "multigen_gen2_eval",
        gen1_guide_ckpt,
        frozen_ctrl,
        "plastic_ctm",
        g2_base_seed + 50000,
        EVAL_GAMES,
        EXT_RAW / "panels",
    )
    gen_jobs.extend(j_g2_tr + j_g2_ev)

    # Strictly deduplicate multi-gen all7 test set against Gen0 U Gen1_train U Gen2_train
    mg_test_rows: dict[str, list[dict[str, Any]]] = {}
    mg_test_audit: dict[str, Any] = {}
    mg_g2_train_batches: dict[str, dict[str, Any]] = {}
    for li, lane in enumerate(ALL_LANES):
        g1_tr_l = panels_raw["panel1"]["quartz"][lane]
        g2_cum_l = g1_tr_l + g2_tr_rows[lane]
        mg_g2_train_batches[lane] = batch(g2_cum_l)
        ev_pool_mg = eval_qtz[lane] + g2_ev_rows[lane]
        sel_rows, _, aud = build_leak_free_eval_subset(
            lane,
            g2_cum_l,
            ev_pool_mg,
            gen0_rows=gen0_by_lane[lane],
            max_eval=600,
            seed=1740850 + li,
            exclude_opening_groups=False,
        )
        mg_test_rows[lane] = sel_rows
        mg_test_audit[lane] = aud

    mg_test_batches = {lane: batch(rows) for lane, rows in mg_test_rows.items()}
    # Evaluate Gen0 on multi-gen all7 leak-free test set
    gen0_net2 = Reader(int(gen0_ck["cfg"]["moment"])).cuda()
    gen0_net2.load_state_dict(gen0_ck["model_state_dict"])
    mg_gen0 = evaluate_reader_v174(gen0_net2, mg_test_batches)
    del gen0_net2
    torch.cuda.empty_cache()

    # Train 9 Gen2 cumulative checkpoints (3 heads x 3 seeds)
    mg_gen2_fits: list[dict[str, Any]] = []
    for seed in TRAIN_SEEDS:
        for moment, head_name in HEADS:
            ck_p = EXT_RAW / f"fit174_gen2_s{seed}_{head_name}.pt"
            rec = train_one_fit(
                mg_g2_train_batches,
                mg_test_batches,
                moment=moment,
                head_name=head_name,
                seed=seed + 1000,
                ckpt_path=ck_p,
                meta={
                    "experiment": "multigen_all7_g_prod_06b",
                    "generation": "gen2",
                    "generator": frozen_ctrl,
                },
            )
            mg_gen2_fits.append(rec)

    mg_head_summary = {}
    for _, head_name in HEADS:
        rs = [r for r in mg_gen2_fits if r["head"] == head_name]
        mg_head_summary[head_name] = {
            "mean_mse": float(np.mean([r["metrics"]["all_active_mse"] for r in rs])),
            "mean_ce": float(np.mean([r["metrics"]["ce"] for r in rs])),
            "max_slot_perm_dv": float(
                max(r["metrics"]["slot_perm_max_dv"] for r in rs)
            ),
            "min_active_families": int(
                min(r["metrics"]["n_active_value_families"] for r in rs)
            ),
            "non_degradation_vs_gen0": bool(
                float(np.mean([r["metrics"]["all_active_mse"] for r in rs]))
                <= mg_gen0["all_active_mse"]
                and float(np.mean([r["metrics"]["ce"] for r in rs])) <= mg_gen0["ce"]
            ),
        }

    # Select best Gen2 checkpoint for suite4 in C08 (using frozen head from C06!)
    best_gen2_rec = min(
        [r for r in mg_gen2_fits if r["head"] == frozen_head],
        key=lambda r: r["metrics"]["all_active_mse"] + r["metrics"]["ce"],
    )

    causal_iv_ok = all(
        r["metrics"]["slot_perm_max_dv"] <= 1e-4
        and r["metrics"]["zero_variance_finite"]
        for r in (fits_36 + mg_gen2_fits)
    )
    gen2_nondeg = all(mg_head_summary[h]["non_degradation_vs_gen0"] for _, h in HEADS)

    total_gen_s = float(sum(j["seconds"] for j in gen_jobs))
    total_train_gpu_s = float(sum(r["train_seconds"] for r in (fits_36 + mg_gen2_fits)))
    peak_vram_mib = torch.cuda.max_memory_reserved() / 2**20

    report = {
        "schema": "origin174_training_c07/v1",
        "attempt": ATTEMPT,
        "node": "C07",
        "binary_sha256": digest(BIN),
        "used_panel_seeds": {
            "panel1": panel_seeds["panel1"],
            "panel2": panel_seeds["panel2"],
            "multigen_g1": eval_base_seed,
            "multigen_g2": g2_base_seed,
            "train_seeds": list(TRAIN_SEEDS),
        },
        "frozen_controller": frozen_ctrl,
        "frozen_primary_head": frozen_head,
        "initial_checkpoint": {
            "path": str(CKPT_COMBO171),
            "sha256": digest(CKPT_COMBO171),
        },
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "peak_vram_reserved_MiB": peak_vram_mib,
        "total_generation_seconds": total_gen_s,
        "total_training_gpu_seconds": total_train_gpu_s,
        "elapsed_seconds": time.perf_counter() - t_all,
        "causal_36fit_experiment": {
            "total_fits": len(fits_36),
            "panels": 2,
            "generators": ["fixed", frozen_ctrl],
            "heads": [h for _, h in HEADS],
            "seeds": list(TRAIN_SEEDS),
            "subsampling_indices_path": str(sub_idx_path),
            "subsampling_indices_sha256": digest(sub_idx_path),
            "eval_zero_leakage_audit": test_36_audit,
            "gen0_baseline": gen0_metrics_36,
            "delta_train_summary": causal_summary,
            "epistemic_note": (
                "With 2 independent generation panels, Delta_train(B) reports matched-budget effect sizes and "
                "panel-to-panel agreement honestly without overclaiming high-power causal proof."
            ),
            "fits": fits_36,
        },
        "multigen_all7_g_prod_06b": {
            "multigen_all7_teacher_free_I9": True,
            "teacher_distillation_count_I9": 0,
            "multigen_gen2_all7_non_degradation_vs_gen0": gen2_nondeg,
            "multigen_causal_interventions_verified": causal_iv_ok,
            "eval_zero_leakage_audit": mg_test_audit,
            "gen0_all7": mg_gen0,
            "gen2_by_head": mg_head_summary,
            "selected_gen2_checkpoint_for_c08_suite4": {
                "path": best_gen2_rec["ckpt_path"],
                "sha256": best_gen2_rec["ckpt_sha256"],
                "head": best_gen2_rec["head"],
                "seed": best_gen2_rec["seed"],
                "mse": best_gen2_rec["metrics"]["all_active_mse"],
                "ce": best_gen2_rec["metrics"]["ce"],
            },
            "gen2_fits": mg_gen2_fits,
        },
        "selfplay_generation_jobs": gen_jobs,
    }

    out_run = RUN / f"attempt-{ATTEMPT}/C07/training.json"
    out_doc = ROOT / "docs/research/quartz_origin174/training.json"
    out_run.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    out_run.write_text(text, encoding="utf-8")
    out_doc.write_text(text, encoding="utf-8")
    print(
        f"C07 TRAINING OK: 36 causal fits + 9 Gen2 all7 fits | I9=0 | nondeg={gen2_nondeg} | "
        f"causal_iv={causal_iv_ok} | VRAM={peak_vram_mib:.1f}MiB | "
        f"gen_s={total_gen_s:.1f}s train_s={total_train_gpu_s:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
