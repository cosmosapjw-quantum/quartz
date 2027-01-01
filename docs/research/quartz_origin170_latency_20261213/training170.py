"""C08 (N07 & N08): 4-panel x 3-seed GPU training on RTX 3070 (96 checkpoints).
- N07 (source_effect.json): 2x2 policy/value source factorial (fixed/fixed, signed/signed, fixed/signed, signed/fixed)
  under Mean head (48 fits) + extended-ply Chess/Go9 terminal value evaluation + LOFGO signs.
- N08 (moment_ablation.json): mean vs zero-init relative variance (spread) vs equal-parameter normalized mean
  (matched_mean) across BOTH sources (72 head-comparison models) with all 5 causal interventions
  including centered orthogonal slot rotation X -> XQ."""

from collections import defaultdict
import gzip
import json
import random
import time

import numpy as np
import torch
from torch import nn

from common170 import D, FAMILY, RUN, digest
from model168 import batch, contrast, take
from panels170 import N_PANELS, exact_state_key, symmetry_orbit_key
from training169 import BATCH, EPOCHS, WIDTH, Reader, relative

SEEDS = (1701, 1702, 1703)


def load_clean_panel(tag_prefix: str, lanes, panel_seed: int):
    db, ledger = {}, {}
    for lane in lanes:

        def load(m):
            with gzip.open(RUN / f"{tag_prefix}_{lane}_{m}.jsonl.gz", "rt") as f:
                return [json.loads(l) for l in f]

        a, b, u, v = map(load, ("fixed", "signed", "tfix", "tsign"))
        seen_exact = {exact_state_key(r) for r in (a + b)}
        seen_sym = {symmetry_orbit_key(lane, r) for r in (a + b)}
        u_clean = [
            r
            for r in u
            if exact_state_key(r) not in seen_exact
            and symmetry_orbit_key(lane, r) not in seen_sym
        ]
        v_clean = [
            r
            for r in v
            if exact_state_key(r) not in seen_exact
            and symmetry_orbit_key(lane, r) not in seen_sym
        ]

        def pair(x, y):
            n = min(len(x), len(y))
            assert n > 0, (tag_prefix, lane)
            k = min(sum(r["finished"] for r in x), sum(r["finished"] for r in y))

            def sample(rows):
                rows_cp = list(rows)
                random.Random(170 + panel_seed).shuffle(rows_cp)
                labels = [r for r in rows_cp if r["finished"]][:k]
                used = {id(r) for r in labels}
                return (
                    labels
                    + [dict(r, finished=False) for r in rows_cp if id(r) not in used][
                        : n - k
                    ]
                )

            return sample(x), sample(y), n, k

        a_s, b_s, n, k = pair(a, b)
        u_s, v_s, tn, tk = pair(u_clean, v_clean)
        db[lane] = dict(fixed=batch(a_s), signed=batch(b_s), test=batch(u_s + v_s))
        ledger[lane] = dict(
            n=n,
            k=k,
            heldout=tn * 2,
            natural=tk * 2,
            dropped=(len(u) + len(v)) - (len(u_clean) + len(v_clean)),
        )
    return db, ledger


def fam_avg(lanes_dict, key, without=()):
    g = defaultdict(list)
    for lane, row in lanes_dict.items():
        if row[key] is not None and FAMILY[lane] not in without:
            g[FAMILY[lane]].append(row[key])
    return float(np.mean([np.mean(v) for v in g.values()])) if g else None


def make_orthogonal_q(d: int, seed: int = 1709):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(d, d))
    q, r = np.linalg.qr(a)
    q = q * np.sign(np.diag(r))
    return torch.as_tensor(q, dtype=torch.float32, device="cuda")


Q_ROT = None


@torch.inference_mode()
def evaluate_with_interventions(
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
        pol_tv_col = 0.0

        for i in range(0, n, BATCH):
            s = take(b, torch.arange(i, min(i + BATCH, n), device="cuda"))
            logit, v, base, c, _ = net(s)
            pred.append(v)
            shadow.append(base)
            ce_l.append(-(s["pi"] * logit.log_softmax(1)).sum(1))
            ranks.append(contrast(c)[1])

            if run_interventions:
                mu0 = c.mean(1)  # (B, d)
                mu_exp = mu0.unsqueeze(1).expand_as(c)
                # 1. Slot collapse to mean: C -> 1*mu^T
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

                # 2. Centered orthogonal rotation: C -> 1*mu^T + (C - 1*mu^T) Q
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

                # 3. Slot permutation invariance: C -> P C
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

    # Zero-variance finiteness check (constant cloud & K=1)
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


@torch.inference_mode()
def bench_fwd_ms(net, db):
    b = db["gomoku15_omok"]["test"]
    t = take(b, torch.arange(32, device="cuda") % len(b["X"]))
    ts = []
    for i in range(30):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        net(t)
        torch.cuda.synchronize()
        if i >= 5:
            ts.append(1000.0 * (time.perf_counter() - t0))
    return [float(np.percentile(ts, 50)), float(np.percentile(ts, 95))]


def train_one(
    panel: int,
    seed: int,
    pi_src: str,
    val_src: str,
    moment: int,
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

    mixed = pi_src != val_src
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    losses = []
    forwards = 0
    steps = 0
    for _ in range(EPOCHS):
        jobs = []
        for lane, g in db.items():
            idx_p = rng.permutation(len(g[pi_src]["X"]))
            idx_v = rng.permutation(len(g[val_src]["X"])) if mixed else idx_p
            for k in range(0, len(idx_p), BATCH):
                jobs.append((lane, idx_p[k : k + BATCH], idx_v[k : k + BATCH]))
        rng.shuffle(jobs)
        terms = []
        for lane, ip, iv in jobs:
            bp = take(db[lane][pi_src], torch.as_tensor(ip, device="cuda"))
            if not mixed:
                logits, pred, *_ = net(bp)
                loss = (
                    -(bp["pi"] * logits.log_softmax(1)).sum(1)
                    + (pred - bp["z"]).square() * bp["end"]
                ).mean()
                forwards += 1
            else:
                bv = take(db[lane][val_src], torch.as_tensor(iv, device="cuda"))
                logits, *_ = net(bp)
                _, pred, *_ = net(bv)
                loss = (-(bp["pi"] * logits.log_softmax(1)).sum(1)).mean() + (
                    (pred - bv["z"]).square() * bv["end"]
                ).mean()
                forwards += 2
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

    head_name = {0: "mean", 1: "spread", 2: "matched_mean"}[moment]
    arm_tag = f"{pi_src}_{val_src}_{head_name}"
    ckpt_path = RUN / f"fit170_p{panel}_s{seed}_{arm_tag}.pt"
    torch.save(
        {
            "cfg": dict(
                width=WIDTH,
                depth=2,
                K=16,
                pi_source=pi_src,
                val_source=val_src,
                head=head_name,
                moment=moment,
                seed=seed,
                panel=panel,
            ),
            "model_state_dict": net.state_dict(),
        },
        ckpt_path,
    )
    metrics = evaluate_with_interventions(
        net, db, ledger, run_interventions=(not mixed)
    )
    ext_eval = None
    if ext_db is not None and not mixed and moment == 0:
        ext_eval = evaluate_with_interventions(
            net, ext_db, ext_ledger, run_interventions=False
        )["lanes"]
    row = {
        "panel": panel,
        "seed": seed,
        "pi_source": pi_src,
        "val_source": val_src,
        "head": head_name,
        "moment": moment,
        "arm": arm_tag,
        "mixed_dual_forward": mixed,
        "steps": steps,
        "forward_passes": forwards,
        "train_seconds": dt,
        "initial_parity": init_parity,
        "losses": losses,
        "file": ckpt_path.name,
        "sha256": digest(ckpt_path),
        "total_params": sum(p.numel() for p in net.parameters()),
        "trainable_params": sum(p.numel() for p in net.parameters() if p.requires_grad),
        "b32_ms": bench_fwd_ms(net, db),
        "extended_ply_eval": ext_eval,
        **metrics,
    }
    print(
        f"p{panel} s{seed} {arm_tag:26s} {dt:5.2f}s c5={row['common5']:.5f} c4={row['common4']:.5f} "
        f"ce={row['ce']:.5f} rot_dv={row.get('rot_abs_dv', 0.0):.5f}",
        flush=True,
    )
    return row


def aggregate_nested(runs, group_key):
    """Panel is independent unit; seeds are nested inside each panel."""
    by_arm = defaultdict(lambda: defaultdict(list))
    for r in runs:
        by_arm[r[group_key]][r["panel"]].append(r)
    agg = {}
    for arm, pmap in by_arm.items():
        panel_rows = []
        for p in sorted(pmap):
            srows = pmap[p]
            pr = {
                "panel": p,
                "common5": float(np.mean([x["common5"] for x in srows])),
                "common4": float(np.mean([x["common4"] for x in srows])),
                "ce": float(np.mean([x["ce"] for x in srows])),
                "rank": float(np.mean([x["rank"] for x in srows])),
                "disabled5": float(np.mean([x["disabled5"] for x in srows])),
                "sensitivity_disable": float(
                    np.mean([x["sensitivity_disable"] for x in srows])
                ),
                "train_seconds": float(np.mean([x["train_seconds"] for x in srows])),
                "omit_common5": {
                    fam: float(np.mean([x["omit_common5"][fam] for x in srows]))
                    for fam in ("tictactoe", "othello", "connect4", "hex", "gomoku")
                },
            }
            if "rot_abs_dv" in srows[0]:
                pr["collapse_abs_dv"] = float(
                    np.mean([x["collapse_abs_dv"] for x in srows])
                )
                pr["collapse5"] = float(np.mean([x["collapse5"] for x in srows]))
                pr["rot_abs_dv"] = float(np.mean([x["rot_abs_dv"] for x in srows]))
                pr["rot5"] = float(np.mean([x["rot5"] for x in srows]))
                pr["slot_perm_max_dv"] = float(
                    max(x["slot_perm_max_dv"] for x in srows)
                )
            panel_rows.append(pr)
        out_arm = {
            "n_panels": len(panel_rows),
            "n_runs": sum(len(v) for v in pmap.values()),
            "common5": float(np.mean([x["common5"] for x in panel_rows])),
            "common5_panel_sd": float(
                np.std([x["common5"] for x in panel_rows], ddof=1)
            ),
            "common4": float(np.mean([x["common4"] for x in panel_rows])),
            "common4_panel_sd": float(
                np.std([x["common4"] for x in panel_rows], ddof=1)
            ),
            "ce": float(np.mean([x["ce"] for x in panel_rows])),
            "rank": float(np.mean([x["rank"] for x in panel_rows])),
            "disabled5": float(np.mean([x["disabled5"] for x in panel_rows])),
            "sensitivity_disable": float(
                np.mean([x["sensitivity_disable"] for x in panel_rows])
            ),
            "train_seconds": float(np.mean([x["train_seconds"] for x in panel_rows])),
            "omit_common5": {
                fam: float(np.mean([x["omit_common5"][fam] for x in panel_rows]))
                for fam in ("tictactoe", "othello", "connect4", "hex", "gomoku")
            },
            "panels": panel_rows,
        }
        if "rot_abs_dv" in panel_rows[0]:
            out_arm["collapse_abs_dv"] = float(
                np.mean([x["collapse_abs_dv"] for x in panel_rows])
            )
            out_arm["collapse5"] = float(np.mean([x["collapse5"] for x in panel_rows]))
            out_arm["rot_abs_dv"] = float(
                np.mean([x["rot_abs_dv"] for x in panel_rows])
            )
            out_arm["rot5"] = float(np.mean([x["rot5"] for x in panel_rows]))
            out_arm["slot_perm_max_dv"] = float(
                max(x["slot_perm_max_dv"] for x in panel_rows)
            )
        agg[arm] = out_arm
    return agg


def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True

    ext_db, ext_ledger = load_clean_panel("ext170", ["chess", "go9_cn"], panel_seed=99)
    all_runs = []
    panel_ledgers = {}

    # 8 arms per (panel, seed):
    # N07 2x2 factorial under mean head: (fixed,fixed,0), (signed,signed,0), (fixed,signed,0), (signed,fixed,0)
    # N08 heads on BOTH sources: (fixed,fixed,1), (fixed,fixed,2), (signed,signed,1), (signed,signed,2)
    # Total = 4 panels x 3 seeds x 8 arms = 96 GPU fits!
    arm_specs = [
        ("fixed", "fixed", 0),
        ("signed", "signed", 0),
        ("fixed", "signed", 0),
        ("signed", "fixed", 0),
        ("fixed", "fixed", 1),
        ("fixed", "fixed", 2),
        ("signed", "signed", 1),
        ("signed", "signed", 2),
    ]

    for p in range(N_PANELS):
        db, ledger = load_clean_panel(f"p170_{p}", list(FAMILY), panel_seed=p)
        panel_ledgers[str(p)] = ledger
        for seed in SEEDS:
            order = arm_specs if (p + seed) % 2 == 0 else list(reversed(arm_specs))
            for pi_s, v_s, m in order:
                all_runs.append(
                    train_one(
                        p,
                        seed,
                        pi_s,
                        v_s,
                        m,
                        db,
                        ledger,
                        ext_db=ext_db,
                        ext_ledger=ext_ledger,
                    )
                )
        del db
        torch.cuda.empty_cache()

    n07_runs = [r for r in all_runs if r["moment"] == 0]
    n08_runs = [r for r in all_runs if not r["mixed_dual_forward"]]

    n07_agg = aggregate_nested(n07_runs, "arm")
    n08_agg = aggregate_nested(n08_runs, "arm")

    # Sign consistency checks across panels and LOFGO for signed_signed_mean - fixed_fixed_mean
    ff_p = [x["common5"] for x in n07_agg["fixed_fixed_mean"]["panels"]]
    ss_p = [x["common5"] for x in n07_agg["signed_signed_mean"]["panels"]]
    signed_minus_fixed_panels = [s - f for s, f in zip(ss_p, ff_p)]
    lofgo_signed_minus_fixed = {
        fam: n07_agg["signed_signed_mean"]["omit_common5"][fam]
        - n07_agg["fixed_fixed_mean"]["omit_common5"][fam]
        for fam in ("tictactoe", "othello", "connect4", "hex", "gomoku")
    }

    # N08 spread vs mean and spread vs matched_mean across BOTH sources
    n08_contrasts = {}
    for src in ("fixed", "signed"):
        m_arm = n08_agg[f"{src}_{src}_mean"]
        s_arm = n08_agg[f"{src}_{src}_spread"]
        mm_arm = n08_agg[f"{src}_{src}_matched_mean"]
        n08_contrasts[src] = {
            "spread_minus_mean_c5": s_arm["common5"] - m_arm["common5"],
            "spread_minus_mean_c4": s_arm["common4"] - m_arm["common4"],
            "spread_minus_mean_ce": s_arm["ce"] - m_arm["ce"],
            "spread_minus_matched_mean_c5": s_arm["common5"] - mm_arm["common5"],
            "spread_minus_mean_c5_by_panel": [
                sp["common5"] - mp["common5"]
                for sp, mp in zip(s_arm["panels"], m_arm["panels"])
            ],
            "spread_rot_abs_dv": s_arm["rot_abs_dv"],
            "matched_mean_rot_abs_dv": mm_arm["rot_abs_dv"],
            "mean_rot_abs_dv": m_arm["rot_abs_dv"],
            "spread_collapse_abs_dv": s_arm["collapse_abs_dv"],
            "spread_disabled5_minus_enabled5": s_arm["disabled5"] - s_arm["common5"],
        }

    # Extended-ply Chess & Go9 evaluation summary
    ext_summary = {}
    for arm in ("fixed_fixed_mean", "signed_signed_mean"):
        sub = [
            r["extended_ply_eval"]
            for r in n07_runs
            if r["arm"] == arm and r["extended_ply_eval"] is not None
        ]
        ext_summary[arm] = {
            lane: {
                "mse": float(
                    np.mean([x[lane]["mse"] for x in sub if x[lane]["mse"] is not None])
                )
                if any(x[lane]["mse"] is not None for x in sub)
                else None,
                "ce": float(np.mean([x[lane]["ce"] for x in sub])),
            }
            for lane in ("chess", "go9_cn")
        }

    peak_alloc = torch.cuda.max_memory_allocated() / 2**20
    peak_res = torch.cuda.max_memory_reserved() / 2**20

    source_effect = {
        "schema": "origin170_source_effect_n07/v1",
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "n_panels": N_PANELS,
        "seeds_per_panel": list(SEEDS),
        "total_n07_fits": len(n07_runs),
        "peak_allocated_MiB": peak_alloc,
        "peak_reserved_MiB": peak_res,
        "panel_ledgers": panel_ledgers,
        "aggregate": n07_agg,
        "signed_minus_fixed_common5_by_panel": signed_minus_fixed_panels,
        "lofgo_signed_minus_fixed_common5": lofgo_signed_minus_fixed,
        "extended_ply_chess_go9_eval": ext_summary,
        "runs": n07_runs,
    }
    moment_ablation = {
        "schema": "origin170_moment_ablation_n08/v1",
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "n_panels": N_PANELS,
        "seeds_per_panel": list(SEEDS),
        "total_n08_head_models": len(n08_runs),
        "total_checkpoints_all_c08": len(all_runs),
        "peak_allocated_MiB": peak_alloc,
        "peak_reserved_MiB": peak_res,
        "aggregate": n08_agg,
        "contrasts_both_sources": n08_contrasts,
        "runs": n08_runs,
    }
    (D / "source_effect.json").write_text(
        json.dumps(source_effect, indent=2, allow_nan=False) + "\n"
    )
    (D / "moment_ablation.json").write_text(
        json.dumps(moment_ablation, indent=2, allow_nan=False) + "\n"
    )
    print(
        f"C08 DONE! {len(all_runs)} checkpoints, peak_res={peak_res:.1f} MiB | "
        f"N07 c5: ff={n07_agg['fixed_fixed_mean']['common5']:.5f}, ss={n07_agg['signed_signed_mean']['common5']:.5f}, "
        f"fs={n07_agg['fixed_signed_mean']['common5']:.5f}, sf={n07_agg['signed_fixed_mean']['common5']:.5f} | "
        f"N08 fixed spread-mean={n08_contrasts['fixed']['spread_minus_mean_c5']:+.5f}, "
        f"signed spread-mean={n08_contrasts['signed']['spread_minus_mean_c5']:+.5f}, "
        f"rot_dv(spread/matched/mean)={n08_contrasts['fixed']['spread_rot_abs_dv']:.4f}/"
        f"{n08_contrasts['fixed']['matched_mean_rot_abs_dv']:.2e}/{n08_contrasts['fixed']['mean_rot_abs_dv']:.2e}"
    )


if __name__ == "__main__":
    main()
