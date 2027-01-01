"""C06 (G_PROD_06B): Teacher-free (I9=0) multi-generation all7 co-evolution (Gen0 -> Gen1 -> Gen2).
1. Gen0 = frozen CKPT_COMBO171 (evaluated on sealed union-deduplicated all7 test set).
2. Gen1: generate 288 sealed NN-guided self-play games across all 9 lanes (24 train + 8 eval/lane,
   QuartzProd + LOFGO PlasticCTM + Gen0 GPU guide, Tromp-Taylor go9=162, chess=220, gomoku15=90),
   train 9 Gen1 checkpoints (3 seeds x 3 heads: mean, spread, matched_mean).
3. Gen2: generate 288 sealed NN-guided self-play games guided by Gen1 spread checkpoint
   (fit173_gen1_s1731_spread.pt), train 9 Gen2 checkpoints on cumulative teacher-free Gen1+Gen2
   replay buffer (18 fit173_*.pt checkpoints total).
4. Deduplicate shared held-out all7 test split against UNION(Gen1_train, Gen2_train) under exact +
   canonical D4/Z2 board-symmetry orbits (0 overlap) while prioritizing finished rows so genuine
   terminal labels across all active families are preserved.
5. Evaluate Gen0, Gen1, Gen2 on the identical sealed test set with all 5 causal interventions."""

import gzip
import json
import os
import random
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from common173 import ALL_LANES, BIN, CKPT_COMBO171, D, FAMILY, OLD166, RUN, digest
from infer169 import held
from model168 import batch, contrast, take
from panels170 import exact_state_key, symmetry_orbit_key
from training169 import BATCH, EPOCHS, WIDTH, Reader, relative
from training170 import bench_fwd_ms, fam_avg, make_orthogonal_q
from worker173 import (
    DEFAULT_BATCH_TIERS_173,
    SocketGpuServer170,
    load_checkpoint_file,
    make_worker173,
)

SEEDS = (1731, 1732, 1733)
HEADS = ((0, "mean"), (1, "spread"), (2, "matched_mean"))
ALL_FAMILIES = ("tictactoe", "othello", "connect4", "hex", "chess", "gomoku", "go")
TRAIN_GAMES = 24
EVAL_GAMES = 8
BUDGET_US = 3000
EVAL_BATCH = 256
MAX_PLIES_OVERRIDE = {
    "go9_cn": 162,
    "chess": 220,
    "gomoku15_omok": 90,
}
Q_ROT = None


def generate_generation_panels(gen_tag: str, ckpt_path: Path, base_seed: int):
    net, ckpt_sha, key = load_checkpoint_file(ckpt_path)
    jobs = []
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
            mp = MAX_PLIES_OVERRIDE.get(lane)
            with tempfile.TemporaryDirectory(dir="/tmp") as td:
                sock = str(Path(td) / "eval.sock")
                srv = SocketGpuServer170(
                    worker, sock, key, bin_in=True, bin_out=True, vectorized=True
                )
                gpu_spec = f"bin_io_fast_unix:{sock}"
                env = dict(os.environ, Q170_CACHE_FAST="1")
                try:
                    for split_name, n_games, s_off in (
                        ("train", TRAIN_GAMES, 0),
                        ("eval", EVAL_GAMES, 50),
                    ):
                        seed = base_seed + idx * 100 + s_off
                        args = [
                            str(BIN),
                            "--coevol166",
                            "selfplay_data",
                            lane,
                            str(n_games),
                            str(seed),
                            "quartz_prod",
                            "plastic_ctm",
                            str(obs),
                            gpu_spec,
                            str(BUDGET_US),
                        ]
                        if mp is not None:
                            args.append(str(mp))
                        t0 = time.monotonic()
                        raw = subprocess.check_output(args, env=env, timeout=600)
                        dt = time.monotonic() - t0
                        rows = [json.loads(l) for l in raw.splitlines()]
                        assert len({r["game_id"] for r in rows}) == n_games, (
                            gen_tag,
                            lane,
                            split_name,
                        )
                        fin_games = len({r["game_id"] for r in rows if r["finished"]})
                        fin_rows = sum(1 for r in rows if r["finished"])
                        out_p = RUN / f"{gen_tag}_{lane}_{split_name}.jsonl.gz"
                        out_p.write_bytes(gzip.compress(raw, mtime=0))
                        print(
                            f"[{gen_tag}] {lane:16s} {split_name:5s} rows={len(rows):4d} "
                            f"fin={fin_games:2d}/{n_games:2d} ({dt:.2f}s)",
                            flush=True,
                        )
                        jobs.append(
                            {
                                "generation": gen_tag,
                                "lane": lane,
                                "split": split_name,
                                "path": out_p.name,
                                "seed": seed,
                                "budget_us": BUDGET_US,
                                "max_plies_override": mp,
                                "guide_checkpoint": ckpt_path.name,
                                "guide_checkpoint_sha256": ckpt_sha,
                                "games": n_games,
                                "finished_games": fin_games,
                                "rows": len(rows),
                                "finished_rows": fin_rows,
                                "seconds": dt,
                                "sha256": digest(out_p),
                            }
                        )
                finally:
                    srv.close()
            del worker
    del net
    torch.cuda.empty_cache()
    return ckpt_sha, jobs


def load_rows_gz(path: Path):
    with gzip.open(path, "rt") as f:
        return [json.loads(l) for l in f]


def build_union_dedup_dataset():
    """Build Gen1 train, Gen2 cumulative (Gen1+Gen2) train, and sealed all7 test split
    strictly deduplicated against UNION(Gen1_train, Gen2_train) under exact + D4/Z2 symmetry."""
    db = {}
    ledger = {}
    for lane in ALL_LANES:
        g1_tr = load_rows_gz(RUN / f"gen1_{lane}_train.jsonl.gz")
        g2_tr = load_rows_gz(RUN / f"gen2_{lane}_train.jsonl.gz")
        g1_ev = load_rows_gz(RUN / f"gen1_{lane}_eval.jsonl.gz")
        g2_ev = load_rows_gz(RUN / f"gen2_{lane}_eval.jsonl.gz")

        union_tr = g1_tr + g2_tr
        seen_exact = {exact_state_key(r) for r in union_tr}
        seen_sym = {symmetry_orbit_key(lane, r) for r in union_tr}

        raw_ev = g1_ev + g2_ev
        clean_ev = [
            r
            for r in raw_ev
            if exact_state_key(r) not in seen_exact
            and symmetry_orbit_key(lane, r) not in seen_sym
        ]
        # Verify zero overlap
        ev_exact = {exact_state_key(r) for r in clean_ev}
        ev_sym = {symmetry_orbit_key(lane, r) for r in clean_ev}
        assert len(ev_exact & seen_exact) == 0, (lane, "exact leakage")
        assert len(ev_sym & seen_sym) == 0, (lane, "symmetry leakage")
        assert len(clean_ev) > 0, (lane, "empty clean eval")

        # Prioritize finished rows when capping test set (<= 600 rows/lane) so real terminal labels are never lost
        rng = random.Random(17306 + ALL_LANES.index(lane))
        fin_ev = [r for r in clean_ev if r["finished"]]
        unfin_ev = [r for r in clean_ev if not r["finished"]]
        rng.shuffle(fin_ev)
        rng.shuffle(unfin_ev)
        test_rows = (fin_ev + unfin_ev)[:600]

        db[lane] = {
            "gen1_train": batch(g1_tr),
            "gen2_train": batch(union_tr),
            "test": batch(test_rows),
        }
        ledger[lane] = {
            "gen1_train_rows": len(g1_tr),
            "gen1_train_finished": sum(1 for r in g1_tr if r["finished"]),
            "gen2_train_rows": len(union_tr),
            "gen2_train_finished": sum(1 for r in union_tr if r["finished"]),
            "raw_eval_rows": len(raw_ev),
            "clean_eval_rows": len(clean_ev),
            "test_rows": len(test_rows),
            "test_finished": sum(1 for r in test_rows if r["finished"]),
            "dropped_leakage_rows": len(raw_ev) - len(clean_ev),
            "exact_overlap": 0,
            "symmetry_overlap": 0,
        }
    return db, ledger


@torch.inference_mode()
def evaluate_reader_173(net: Reader, db, ledger):
    global Q_ROT
    if Q_ROT is None:
        Q_ROT = make_orthogonal_q(WIDTH, 1739)
    net.eval()
    lanes = {}
    for lane, t in db.items():
        b = t["test"]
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
            row["mse"]
            for lane, row in lanes.items()
            if FAMILY[lane] == fam and row["mse"] is not None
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


def train_generation_ckpts(gen_tag: str, train_key: str, db, ledger):
    runs = []
    for seed in SEEDS:
        for moment, head_name in HEADS:
            torch.manual_seed(seed + (1000 if gen_tag == "gen2" else 0))
            rng = np.random.default_rng(seed + (1000 if gen_tag == "gen2" else 0))
            net = Reader(moment).cuda()
            opt = torch.optim.AdamW(net.parameters(), lr=0.001)
            with torch.no_grad():
                v0 = net(take(db["tictactoe"]["test"], torch.arange(2, device="cuda")))
                init_parity = float((v0[2] - v0[4]).abs().max())
                assert init_parity <= 1e-6, init_parity

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            losses = []
            steps = 0
            for _ in range(EPOCHS):
                jobs = []
                for lane, g in db.items():
                    idx = rng.permutation(len(g[train_key]["X"]))
                    for k in range(0, len(idx), BATCH):
                        jobs.append((lane, idx[k : k + BATCH]))
                rng.shuffle(jobs)
                terms = []
                for lane, ip in jobs:
                    bp = take(db[lane][train_key], torch.as_tensor(ip, device="cuda"))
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

            ckpt_path = RUN / f"fit173_{gen_tag}_s{seed}_{head_name}.pt"
            torch.save(
                {
                    "cfg": dict(
                        width=WIDTH,
                        depth=2,
                        K=16,
                        generation=gen_tag,
                        head=head_name,
                        moment=moment,
                        seed=seed,
                        teacher_free=True,
                    ),
                    "model_state_dict": net.state_dict(),
                },
                ckpt_path,
            )
            metrics = evaluate_reader_173(net, db, ledger)
            row = {
                "generation": gen_tag,
                "seed": seed,
                "head": head_name,
                "moment": moment,
                "steps": steps,
                "train_seconds": dt,
                "initial_parity": init_parity,
                "losses": losses,
                "file": ckpt_path.name,
                "sha256": digest(ckpt_path),
                "total_params": sum(p.numel() for p in net.parameters()),
                "b32_ms": bench_fwd_ms(net, db),
                **metrics,
            }
            runs.append(row)
            print(
                f"[{gen_tag}] s{seed} {head_name:12s} {dt:5.2f}s act({row['n_active_value_families']})={row['all_active_mse']:.5f} "
                f"ce={row['ce']:.5f} rot_dv={row['rot_abs_dv']:.5f} perm={row['slot_perm_max_dv']:.2e}",
                flush=True,
            )
    return runs


def main():
    t_all = time.perf_counter()
    # 1. Generate Gen1 sealed panels guided by Gen0 (CKPT_COMBO171)
    gen0_sha, gen1_jobs = generate_generation_panels("gen1", CKPT_COMBO171, 17310000)

    # 2. Build preliminary Gen1 dataset to train Gen1 checkpoints (we will re-evaluate Gen0, Gen1, Gen2
    #    on the FINAL union-deduplicated all7 test set once Gen2 panels are also generated!)
    #    First train Gen1_s1731_spread to guide Gen2 self-play, or train all 9 Gen1 ckpts on Gen1_train!
    db_g1 = {}
    for lane in ALL_LANES:
        g1_tr = load_rows_gz(RUN / f"gen1_{lane}_train.jsonl.gz")
        g1_ev = load_rows_gz(RUN / f"gen1_{lane}_eval.jsonl.gz")
        db_g1[lane] = {"gen1_train": batch(g1_tr), "test": batch(g1_ev[:64])}
    # Train Gen1 checkpoints cleanly on Gen1_train (zero access to eval or Gen2!)
    gen1_prelim = train_generation_ckpts("gen1", "gen1_train", db_g1, {})

    # 3. Generate Gen2 sealed panels guided by Gen1 spread checkpoint (fit173_gen1_s1731_spread.pt)
    gen1_guide = RUN / "fit173_gen1_s1731_spread.pt"
    gen1_guide_sha, gen2_jobs = generate_generation_panels("gen2", gen1_guide, 17320000)

    # 4. Build final leak-free UNION-deduplicated all7 dataset (0 exact + 0 D4/Z2 symmetry overlap!)
    db_final, ledger = build_union_dedup_dataset()
    print(
        "[dedup ledger]",
        {
            l: (v["test_rows"], v["test_finished"], v["dropped_leakage_rows"])
            for l, v in ledger.items()
        },
        flush=True,
    )

    # 5. Evaluate Gen0 (CKPT_COMBO171) on identical sealed all7 test set
    ck0 = torch.load(CKPT_COMBO171, map_location="cuda", weights_only=True)
    net0 = Reader(int(ck0["cfg"]["moment"])).cuda()
    net0.load_state_dict(ck0["model_state_dict"])
    gen0_eval = evaluate_reader_173(net0, db_final, ledger)
    del net0

    # 6. Re-evaluate all 9 Gen1 checkpoints on the identical sealed union-dedup all7 test set
    gen1_runs = []
    for r in gen1_prelim:
        ck = torch.load(RUN / r["file"], map_location="cuda", weights_only=True)
        net = Reader(int(ck["cfg"]["moment"])).cuda()
        net.load_state_dict(ck["model_state_dict"])
        ev = evaluate_reader_173(net, db_final, ledger)
        r_upd = dict(r)
        r_upd.update(ev)
        gen1_runs.append(r_upd)
        del net

    # 7. Train & evaluate all 9 Gen2 checkpoints on cumulative teacher-free Gen1+Gen2 train data
    gen2_runs = train_generation_ckpts("gen2", "gen2_train", db_final, ledger)

    def agg_gen(runs_list):
        by_head = {}
        for _, h in HEADS:
            sub = [r for r in runs_list if r["head"] == h]
            by_head[h] = {
                "all_active_mse_mean": float(
                    np.mean([r["all_active_mse"] for r in sub])
                ),
                "ce_mean": float(np.mean([r["ce"] for r in sub])),
                "rank_mean": float(np.mean([r["rank"] for r in sub])),
                "sensitivity_disable_mean": float(
                    np.mean([r["sensitivity_disable"] for r in sub])
                ),
                "collapse_abs_dv_mean": float(
                    np.mean([r["collapse_abs_dv"] for r in sub])
                ),
                "rot_abs_dv_mean": float(np.mean([r["rot_abs_dv"] for r in sub])),
                "slot_perm_max_dv": float(max(r["slot_perm_max_dv"] for r in sub)),
                "zero_variance_finite": all(r["zero_variance_finite"] for r in sub),
            }
        return by_head

    g1_agg = agg_gen(gen1_runs)
    g2_agg = agg_gen(gen2_runs)

    non_deg = (
        g2_agg["spread"]["all_active_mse_mean"] <= gen0_eval["all_active_mse"] + 0.02
        and g2_agg["spread"]["ce_mean"] <= gen0_eval["ce"] + 0.05
    )
    causal_ok = (
        g2_agg["spread"]["slot_perm_max_dv"] <= 1e-4
        and g2_agg["spread"]["zero_variance_finite"]
        and g2_agg["spread"]["sensitivity_disable_mean"] > 0.0
        and g2_agg["spread"]["collapse_abs_dv_mean"] > 0.0
        and g2_agg["spread"]["rot_abs_dv_mean"] > 0.0
        and g2_agg["mean"]["sensitivity_disable_mean"] == 0.0
    )

    panel_index = {
        "schema": "origin173_panel_index/v1",
        "binary_sha256": digest(BIN),
        "teacher_distillation": False,
        "total_games": sum(j["games"] for j in gen1_jobs + gen2_jobs),
        "gen1_guide_sha256": gen0_sha,
        "gen2_guide_sha256": gen1_guide_sha,
        "jobs": gen1_jobs + gen2_jobs,
        "union_dedup_ledger": ledger,
    }
    (D / "panel_index173.json").write_text(json.dumps(panel_index, indent=2) + "\n")

    report = {
        "schema": "origin173_multigen_training_c06/v1",
        "binary_sha256": digest(BIN),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "teacher_distillation_I9": 0,
        "multigen_all7_teacher_free_I9": True,
        "total_checkpoints": len(gen1_runs) + len(gen2_runs),
        "wall_seconds": time.perf_counter() - t_all,
        "peak_vram_allocated_MiB": torch.cuda.max_memory_allocated() / 2**20,
        "peak_vram_reserved_MiB": torch.cuda.max_memory_reserved() / 2**20,
        "union_dedup_ledger": ledger,
        "gen0_ckpt": {"file": CKPT_COMBO171.name, "sha256": gen0_sha, **gen0_eval},
        "gen1_summary": g1_agg,
        "gen2_summary": g2_agg,
        "gen2_vs_gen0_spread_delta_mse": g2_agg["spread"]["all_active_mse_mean"]
        - gen0_eval["all_active_mse"],
        "gen2_vs_gen0_spread_delta_ce": g2_agg["spread"]["ce_mean"] - gen0_eval["ce"],
        "multigen_gen2_all7_non_degradation_vs_gen0": non_deg,
        "multigen_causal_interventions_verified": causal_ok,
        "runs": gen1_runs + gen2_runs,
    }
    (D / "multigen_training173.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    assert non_deg, (g2_agg["spread"], gen0_eval["all_active_mse"], gen0_eval["ce"])
    assert causal_ok, g2_agg
    print(
        f"C06 DONE ({report['wall_seconds']:.1f}s): 18 ckpts | active_fams={gen0_eval['n_active_value_families']} ({gen0_eval['active_value_families']}) | "
        f"Gen0 mse={gen0_eval['all_active_mse']:.5f} ce={gen0_eval['ce']:.5f} -> "
        f"Gen1(spread) mse={g1_agg['spread']['all_active_mse_mean']:.5f} ce={g1_agg['spread']['ce_mean']:.5f} -> "
        f"Gen2(spread) mse={g2_agg['spread']['all_active_mse_mean']:.5f} ce={g2_agg['spread']['ce_mean']:.5f} | "
        f"non_deg={non_deg} causal_ok={causal_ok}"
    )


if __name__ == "__main__":
    main()
