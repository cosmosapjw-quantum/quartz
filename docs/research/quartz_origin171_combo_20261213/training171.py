"""C07 (N10 Sealed 3x3 Factorial GPU Training):
4 sealed D4/Z2-deduplicated panels x 3 nested seeds (1711, 1712, 1713) x 3 sources (fixed, signed, alloc)
x 3 heads (mean, spread, matched_mean) = 108 GPU checkpoints on RTX 3070 with all 5 causal interventions."""

from collections import defaultdict
import gzip
import json
import random
import time

import numpy as np
import torch

from common171 import D, FAMILY, RUN, digest
from model168 import batch, contrast, take
from panels170 import exact_state_key, symmetry_orbit_key
from panels171 import N_PANELS
from training169 import BATCH, EPOCHS, WIDTH, Reader, relative
from training170 import aggregate_nested, bench_fwd_ms, fam_avg, make_orthogonal_q

SEEDS = (1711, 1712, 1713)
SOURCES = ("fixed", "signed", "alloc")
HEADS = ((0, "mean"), (1, "spread"), (2, "matched_mean"))
EVAL_BATCH = 256
Q_ROT = None


@torch.inference_mode()
def evaluate_with_interventions_fast(
    net: Reader, db, ledger, run_interventions: bool = True
):
    global Q_ROT
    if Q_ROT is None:
        Q_ROT = make_orthogonal_q(WIDTH, 1709)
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

            if run_interventions:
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
        ok = bool(end.any()) and ledger[lane]["k"] > 0

        def mse(y):
            return float((y[end] - b["z"][end]).square().mean()) if ok else None

        row = {
            "mse": mse(pred_t),
            "disabled_mse": mse(shadow_t),
            "ce": float(torch.cat(ce_l).mean()),
            "rank": float(torch.cat(ranks).mean()),
            "sensitivity_disable": float((pred_t - shadow_t).abs().mean()),
        }
        if run_interventions:
            row["collapse_abs_dv"] = float(torch.cat(col_dv).mean())
            row["collapse_mse"] = (
                (col_mse_num / end_count) if (ok and end_count > 0) else None
            )
            row["rot_abs_dv"] = float(torch.cat(rot_dv).mean())
            row["rot_mse"] = (
                (rot_mse_num / end_count) if (ok and end_count > 0) else None
            )
            row["slot_perm_max_dv"] = float(torch.cat(perm_dv).max())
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

    summary = {
        k: fam_avg(lanes, k)
        for k in ("mse", "disabled_mse", "ce", "rank", "sensitivity_disable")
    }
    summary["common5"] = fam_avg(lanes, "mse", ("chess", "go"))
    summary["common4"] = fam_avg(lanes, "mse", ("chess", "go", "connect4"))
    summary["disabled5"] = fam_avg(lanes, "disabled_mse", ("chess", "go"))
    summary["omit_common5"] = {
        fam: fam_avg(lanes, "mse", ("chess", "go", fam))
        for fam in ("tictactoe", "othello", "connect4", "hex", "gomoku")
    }
    if run_interventions:
        summary["collapse_abs_dv"] = fam_avg(lanes, "collapse_abs_dv")
        summary["collapse5"] = fam_avg(lanes, "collapse_mse", ("chess", "go"))
        summary["rot_abs_dv"] = fam_avg(lanes, "rot_abs_dv")
        summary["rot5"] = fam_avg(lanes, "rot_mse", ("chess", "go"))
        summary["slot_perm_max_dv"] = max(v["slot_perm_max_dv"] for v in lanes.values())
        summary["zero_variance_finite"] = True
    summary["lanes"] = lanes
    return summary


def load_clean_3src_panel(tag_prefix: str, lanes, panel_seed: int):
    db, ledger = {}, {}
    for lane in lanes:

        def load(m):
            with gzip.open(RUN / f"{tag_prefix}_{lane}_{m}.jsonl.gz", "rt") as f:
                return [json.loads(l) for l in f]

        tr = {s: load(s) for s in SOURCES}
        ev = {m: load(m) for m in ("tfix", "tsign", "talloc")}
        all_train = tr["fixed"] + tr["signed"] + tr["alloc"]
        seen_exact = {exact_state_key(r) for r in all_train}
        seen_sym = {symmetry_orbit_key(lane, r) for r in all_train}
        ev_clean = {
            m: [
                r
                for r in rows
                if exact_state_key(r) not in seen_exact
                and symmetry_orbit_key(lane, r) not in seen_sym
            ]
            for m, rows in ev.items()
        }

        def sample_group(groups_dict):
            n = min(len(v) for v in groups_dict.values())
            assert n > 0, (tag_prefix, lane)
            k = min(sum(r["finished"] for r in v) for v in groups_dict.values())
            sampled = {}
            for key_name, rows in groups_dict.items():
                rows_cp = list(rows)
                random.Random(171 + panel_seed).shuffle(rows_cp)
                labels = [r for r in rows_cp if r["finished"]][:k]
                used = {id(r) for r in labels}
                sampled[key_name] = (
                    labels
                    + [dict(r, finished=False) for r in rows_cp if id(r) not in used][
                        : n - k
                    ]
                )
            return sampled, n, k

        tr_s, n, k = sample_group(tr)
        empty_eval_splits = [m for m, rows in ev_clean.items() if len(rows) == 0]
        non_empty_ev = {m: rows for m, rows in ev_clean.items() if len(rows) > 0}
        assert len(non_empty_ev) > 0, (tag_prefix, lane)
        ev_s, tn, tk = sample_group(non_empty_ev)
        test_rows = [
            r for m in ("tfix", "tsign", "talloc") if m in ev_s for r in ev_s[m]
        ]
        db[lane] = {
            "fixed": batch(tr_s["fixed"]),
            "signed": batch(tr_s["signed"]),
            "alloc": batch(tr_s["alloc"]),
            "test": batch(test_rows),
        }
        ledger[lane] = {
            "n": n,
            "k": k,
            "heldout": tn * len(non_empty_ev),
            "natural": tk * len(non_empty_ev),
            "empty_eval_splits": empty_eval_splits,
            "dropped": sum(len(v) for v in ev.values())
            - sum(len(v) for v in ev_clean.values()),
        }
    return db, ledger


def train_one(
    panel: int,
    seed: int,
    src: str,
    moment: int,
    head_name: str,
    db,
    ledger,
    ext_db=None,
    ext_ledger=None,
):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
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
            idx = rng.permutation(len(g[src]["X"]))
            for k in range(0, len(idx), BATCH):
                jobs.append((lane, idx[k : k + BATCH]))
        rng.shuffle(jobs)
        terms = []
        for lane, ip in jobs:
            bp = take(db[lane][src], torch.as_tensor(ip, device="cuda"))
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

    arm_tag = f"{src}_{head_name}"
    ckpt_path = RUN / f"fit171_p{panel}_s{seed}_{arm_tag}.pt"
    torch.save(
        {
            "cfg": dict(
                width=WIDTH,
                depth=2,
                K=16,
                source=src,
                head=head_name,
                moment=moment,
                seed=seed,
                panel=panel,
            ),
            "model_state_dict": net.state_dict(),
        },
        ckpt_path,
    )
    metrics = evaluate_with_interventions_fast(net, db, ledger, run_interventions=True)
    ext_eval = None
    if ext_db is not None and moment in (0, 1):
        ext_eval = evaluate_with_interventions_fast(
            net, ext_db, ext_ledger, run_interventions=False
        )["lanes"]["chess"]
    row = {
        "panel": panel,
        "seed": seed,
        "source": src,
        "head": head_name,
        "moment": moment,
        "arm": arm_tag,
        "steps": steps,
        "train_seconds": dt,
        "initial_parity": init_parity,
        "losses": losses,
        "file": ckpt_path.name,
        "sha256": digest(ckpt_path),
        "total_params": sum(p.numel() for p in net.parameters()),
        "trainable_params": sum(p.numel() for p in net.parameters() if p.requires_grad),
        "b32_ms": bench_fwd_ms(net, db),
        "extended_chess_eval": ext_eval,
        **metrics,
    }
    print(
        f"p{panel} s{seed} {arm_tag:20s} {dt:5.2f}s c5={row['common5']:.5f} c4={row['common4']:.5f} "
        f"ce={row['ce']:.5f} rot_dv={row['rot_abs_dv']:.5f}",
        flush=True,
    )
    return row


def panel_contrast(agg, arm_a: str, arm_b: str):
    pa = agg[arm_a]["panels"]
    pb = agg[arm_b]["panels"]
    dc5 = [a["common5"] - b["common5"] for a, b in zip(pa, pb)]
    dc4 = [a["common4"] - b["common4"] for a, b in zip(pa, pb)]
    dce = [a["ce"] - b["ce"] for a, b in zip(pa, pb)]
    return {
        "delta_common5": agg[arm_a]["common5"] - agg[arm_b]["common5"],
        "delta_common4": agg[arm_a]["common4"] - agg[arm_b]["common4"],
        "delta_ce": agg[arm_a]["ce"] - agg[arm_b]["ce"],
        "delta_common5_by_panel": dc5,
        "delta_common4_by_panel": dc4,
        "delta_ce_by_panel": dce,
        "panels_better_common5": sum(x < 0.0 for x in dc5),
        "panels_better_common4": sum(x < 0.0 for x in dc4),
        "panels_better_both_c5_c4": sum(
            (x < 0.0 and y < 0.0) for x, y in zip(dc5, dc4)
        ),
        "lofgo_delta_common5": {
            fam: agg[arm_a]["omit_common5"][fam] - agg[arm_b]["omit_common5"][fam]
            for fam in ("tictactoe", "othello", "connect4", "hex", "gomoku")
        },
    }


def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True

    ext_db, ext_ledger = load_clean_3src_panel("ext171", ["chess"], panel_seed=99)
    arm_specs = [(src, m, h) for src in SOURCES for (m, h) in HEADS]
    all_runs = []
    panel_ledgers = {}

    for p in range(N_PANELS):
        db, ledger = load_clean_3src_panel(f"rep171_{p}", list(FAMILY), panel_seed=p)
        panel_ledgers[str(p)] = ledger
        for seed in SEEDS:
            order = arm_specs if (p + seed) % 2 == 0 else list(reversed(arm_specs))
            for src, m, h in order:
                all_runs.append(
                    train_one(
                        p,
                        seed,
                        src,
                        m,
                        h,
                        db,
                        ledger,
                        ext_db=ext_db,
                        ext_ledger=ext_ledger,
                    )
                )
        del db
        torch.cuda.empty_cache()

    agg = aggregate_nested(all_runs, "arm")

    # Orthogonal 3x3 factorial decomposition on common5 and common4
    decomp = {}
    for metric in ("common5", "common4", "ce"):
        mat = np.array(
            [[agg[f"{s}_{h}"][metric] for _, h in HEADS] for s in SOURCES],
            dtype=np.float64,
        )
        mu = float(mat.mean())
        alpha = mat.mean(axis=1) - mu
        beta = mat.mean(axis=0) - mu
        gamma = mat - mu - alpha[:, None] - beta[None, :]
        decomp[metric] = {
            "grand_mean": mu,
            "source_main_effect": {s: float(alpha[i]) for i, s in enumerate(SOURCES)},
            "head_main_effect": {h: float(beta[j]) for j, (_, h) in enumerate(HEADS)},
            "interaction": {
                s: {h: float(gamma[i, j]) for j, (_, h) in enumerate(HEADS)}
                for i, s in enumerate(SOURCES)
            },
        }

    contrasts = {
        "standalone_source_signed_vs_fixed_mean": panel_contrast(
            agg, "signed_mean", "fixed_mean"
        ),
        "standalone_source_alloc_vs_fixed_mean": panel_contrast(
            agg, "alloc_mean", "fixed_mean"
        ),
        "standalone_head_fixed_spread_vs_fixed_mean": panel_contrast(
            agg, "fixed_spread", "fixed_mean"
        ),
        "standalone_head_fixed_spread_vs_fixed_matched": panel_contrast(
            agg, "fixed_spread", "fixed_matched_mean"
        ),
        "head_signed_spread_vs_signed_mean": panel_contrast(
            agg, "signed_spread", "signed_mean"
        ),
        "head_signed_spread_vs_signed_matched": panel_contrast(
            agg, "signed_spread", "signed_matched_mean"
        ),
        "head_alloc_spread_vs_alloc_mean": panel_contrast(
            agg, "alloc_spread", "alloc_mean"
        ),
        "head_alloc_spread_vs_alloc_matched": panel_contrast(
            agg, "alloc_spread", "alloc_matched_mean"
        ),
        "combo_alloc_spread_vs_baseline_fixed_mean": panel_contrast(
            agg, "alloc_spread", "fixed_mean"
        ),
        "combo_alloc_spread_vs_standalone_fixed_spread": panel_contrast(
            agg, "alloc_spread", "fixed_spread"
        ),
        "combo_signed_spread_vs_standalone_fixed_spread": panel_contrast(
            agg, "signed_spread", "fixed_spread"
        ),
    }

    ext_chess = {}
    for src in SOURCES:
        for h in ("mean", "spread"):
            arm = f"{src}_{h}"
            sub = [
                r["extended_chess_eval"]
                for r in all_runs
                if r["arm"] == arm and r["extended_chess_eval"] is not None
            ]
            ext_chess[arm] = {
                "mse": float(np.mean([x["mse"] for x in sub if x["mse"] is not None])),
                "ce": float(np.mean([x["ce"] for x in sub])),
            }

    peak_alloc = torch.cuda.max_memory_allocated() / 2**20
    peak_res = torch.cuda.max_memory_reserved() / 2**20

    out = {
        "schema": "origin171_factorial_training_n10/v1",
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "n_panels": N_PANELS,
        "seeds_per_panel": list(SEEDS),
        "sources": list(SOURCES),
        "heads": [h for _, h in HEADS],
        "total_checkpoints": len(all_runs),
        "total_train_seconds": float(sum(r["train_seconds"] for r in all_runs)),
        "peak_allocated_MiB": peak_alloc,
        "peak_reserved_MiB": peak_res,
        "panel_ledgers": panel_ledgers,
        "aggregate": agg,
        "orthogonal_3x3_decomposition": decomp,
        "contrasts": contrasts,
        "extended_ply_chess_eval": ext_chess,
        "runs": all_runs,
    }
    (D / "factorial_training171.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    print(
        f"C07 DONE! {len(all_runs)} checkpoints, peak_res={peak_res:.1f}MiB | "
        f"fixed(m/s/mm)={agg['fixed_mean']['common5']:.5f}/{agg['fixed_spread']['common5']:.5f}/{agg['fixed_matched_mean']['common5']:.5f} | "
        f"signed(m/s/mm)={agg['signed_mean']['common5']:.5f}/{agg['signed_spread']['common5']:.5f}/{agg['signed_matched_mean']['common5']:.5f} | "
        f"alloc(m/s/mm)={agg['alloc_mean']['common5']:.5f}/{agg['alloc_spread']['common5']:.5f}/{agg['alloc_matched_mean']['common5']:.5f}"
    )


if __name__ == "__main__":
    main()
