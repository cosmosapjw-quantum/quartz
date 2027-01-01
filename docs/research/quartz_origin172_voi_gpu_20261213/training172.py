"""C07 (Origin172-P2 NN-Guided 3x3 Factorial GPU Training):
3 sealed NN-guided D4/Z2-deduplicated panels x 3 nested seeds (1721, 1722, 1723)
x 3 sources (fixed, alloc, alloc_gpu) x 3 heads (mean, spread, matched_mean)
= 81 GPU checkpoints on RTX 3070 with all 5 causal interventions, active-family all7/common6/common5/common4
evaluation, 7-family LOFGO jackknife, and exact 3x3 orthogonal main-effect/interaction decomposition."""

from collections import defaultdict
import gzip
import json
import random
import time

import numpy as np
import torch

from common172 import D, FAMILY, RUN, digest
from model168 import batch, contrast, take
from panels170 import exact_state_key, symmetry_orbit_key
from panels172 import N_PANELS, SOURCES
from training169 import BATCH, EPOCHS, WIDTH, Reader, relative
from training170 import bench_fwd_ms, fam_avg, make_orthogonal_q

SEEDS = (1721, 1722, 1723)
HEADS = ((0, "mean"), (1, "spread"), (2, "matched_mean"))
ALL_FAMILIES = ("tictactoe", "othello", "connect4", "hex", "chess", "gomoku", "go")
COMMON5_FAMILIES = ("tictactoe", "othello", "connect4", "hex", "gomoku")
EVAL_BATCH = 256
Q_ROT = None


@torch.inference_mode()
def evaluate_with_interventions_172(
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

    family_mse = {}
    for fam in ALL_FAMILIES:
        vals = [
            row["mse"]
            for lane, row in lanes.items()
            if FAMILY[lane] == fam and row["mse"] is not None
        ]
        family_mse[fam] = float(np.mean(vals)) if vals else None
    active_fams = [fam for fam in ALL_FAMILIES if family_mse[fam] is not None]

    summary = {
        k: fam_avg(lanes, k)
        for k in ("mse", "disabled_mse", "ce", "rank", "sensitivity_disable")
    }
    summary["all_active"] = fam_avg(lanes, "mse")
    summary["active_value_families"] = active_fams
    summary["n_active_value_families"] = len(active_fams)
    summary["family_mse"] = family_mse
    summary["common6_go"] = fam_avg(lanes, "mse", ("chess",))
    summary["common5"] = fam_avg(lanes, "mse", ("chess", "go"))
    summary["common4"] = fam_avg(lanes, "mse", ("chess", "go", "connect4"))
    summary["disabled_active"] = fam_avg(lanes, "disabled_mse")
    summary["disabled5"] = fam_avg(lanes, "disabled_mse", ("chess", "go"))
    summary["omit_active"] = {fam: fam_avg(lanes, "mse", (fam,)) for fam in active_fams}
    summary["omit_common6_go"] = {
        fam: fam_avg(lanes, "mse", ("chess", fam)) for fam in (*COMMON5_FAMILIES, "go")
    }
    summary["omit_common5"] = {
        fam: fam_avg(lanes, "mse", ("chess", "go", fam)) for fam in COMMON5_FAMILIES
    }
    if run_interventions:
        summary["collapse_abs_dv"] = fam_avg(lanes, "collapse_abs_dv")
        summary["collapse_active"] = fam_avg(lanes, "collapse_mse")
        summary["collapse5"] = fam_avg(lanes, "collapse_mse", ("chess", "go"))
        summary["rot_abs_dv"] = fam_avg(lanes, "rot_abs_dv")
        summary["rot_active"] = fam_avg(lanes, "rot_mse")
        summary["rot5"] = fam_avg(lanes, "rot_mse", ("chess", "go"))
        summary["slot_perm_max_dv"] = max(v["slot_perm_max_dv"] for v in lanes.values())
        summary["zero_variance_finite"] = True
    summary["lanes"] = lanes
    return summary


def load_clean_3src_panel_172(tag_prefix: str, lanes, panel_seed: int):
    db, ledger = {}, {}
    for lane in lanes:

        def load(m):
            with gzip.open(RUN / f"{tag_prefix}_{lane}_{m}.jsonl.gz", "rt") as f:
                return [json.loads(l) for l in f]

        tr = {s: load(s) for s in SOURCES}
        ev = {m: load(m) for m in ("tfix", "talloc", "talloc_gpu")}
        all_train = tr["fixed"] + tr["alloc"] + tr["alloc_gpu"]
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
                random.Random(172 + panel_seed).shuffle(rows_cp)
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
        tn = min(len(v) for v in non_empty_ev.values())
        ev_s = {}
        for key_name, rows in non_empty_ev.items():
            rows_cp = list(rows)
            random.Random(172 + panel_seed).shuffle(rows_cp)
            # Keep finished rows prioritized when subsampling to balanced tn so genuine
            # held-out terminal labels (e.g. Go9 double-pass) are never artificially erased.
            fin_rows = [r for r in rows_cp if r["finished"]]
            nonfin_rows = [r for r in rows_cp if not r["finished"]]
            ev_s[key_name] = (fin_rows + nonfin_rows)[:tn]
        test_rows = [
            r for m in ("tfix", "talloc", "talloc_gpu") if m in ev_s for r in ev_s[m]
        ]
        tk_total = sum(1 for r in test_rows if r["finished"])
        db[lane] = {
            "fixed": batch(tr_s["fixed"]),
            "alloc": batch(tr_s["alloc"]),
            "alloc_gpu": batch(tr_s["alloc_gpu"]),
            "test": batch(test_rows),
        }
        ledger[lane] = {
            "n": n,
            "k": k,
            "heldout": tn * len(non_empty_ev),
            "natural": tk_total,
            "eval_finished_by_split": {
                m: sum(1 for r in ev_s[m] if r["finished"]) for m in ev_s
            },
            "empty_eval_splits": empty_eval_splits,
            "dropped": sum(len(v) for v in ev.values())
            - sum(len(v) for v in ev_clean.values()),
        }
    return db, ledger


def train_one(panel: int, seed: int, src: str, moment: int, head_name: str, db, ledger):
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
    ckpt_path = RUN / f"fit172_p{panel}_s{seed}_{arm_tag}.pt"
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
    metrics = evaluate_with_interventions_172(net, db, ledger, run_interventions=True)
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
        **metrics,
    }
    print(
        f"p{panel} s{seed} {arm_tag:22s} {dt:5.2f}s act({row['n_active_value_families']})={row['all_active']:.5f} "
        f"c5={row['common5']:.5f} c4={row['common4']:.5f} ce={row['ce']:.5f} rot_dv={row['rot_abs_dv']:.5f}",
        flush=True,
    )
    return row


def aggregate_nested_172(runs, group_key: str):
    by_arm = defaultdict(lambda: defaultdict(list))
    for r in runs:
        by_arm[r[group_key]][r["panel"]].append(r)

    # Active families present in ALL panels
    common_active_fams = sorted(
        set.intersection(*(set(r["active_value_families"]) for r in runs))
    )
    agg = {}
    for arm, pmap in by_arm.items():
        panel_rows = []
        for p in sorted(pmap):
            srows = pmap[p]
            pr = {
                "panel": p,
                "all_active": float(np.mean([x["all_active"] for x in srows])),
                "common6_go": float(np.mean([x["common6_go"] for x in srows])),
                "common5": float(np.mean([x["common5"] for x in srows])),
                "common4": float(np.mean([x["common4"] for x in srows])),
                "ce": float(np.mean([x["ce"] for x in srows])),
                "rank": float(np.mean([x["rank"] for x in srows])),
                "disabled_active": float(
                    np.mean([x["disabled_active"] for x in srows])
                ),
                "disabled5": float(np.mean([x["disabled5"] for x in srows])),
                "sensitivity_disable": float(
                    np.mean([x["sensitivity_disable"] for x in srows])
                ),
                "collapse_abs_dv": float(
                    np.mean([x["collapse_abs_dv"] for x in srows])
                ),
                "collapse_active": float(
                    np.mean([x["collapse_active"] for x in srows])
                ),
                "collapse5": float(np.mean([x["collapse5"] for x in srows])),
                "rot_abs_dv": float(np.mean([x["rot_abs_dv"] for x in srows])),
                "rot_active": float(np.mean([x["rot_active"] for x in srows])),
                "rot5": float(np.mean([x["rot5"] for x in srows])),
                "slot_perm_max_dv": float(max(x["slot_perm_max_dv"] for x in srows)),
                "train_seconds": float(np.mean([x["train_seconds"] for x in srows])),
                "family_mse": {
                    fam: (
                        float(
                            np.mean(
                                [
                                    x["family_mse"][fam]
                                    for x in srows
                                    if x["family_mse"][fam] is not None
                                ]
                            )
                        )
                        if any(x["family_mse"][fam] is not None for x in srows)
                        else None
                    )
                    for fam in ALL_FAMILIES
                },
                "omit_active": {
                    fam: float(np.mean([x["omit_active"][fam] for x in srows]))
                    for fam in common_active_fams
                },
                "omit_common6_go": {
                    fam: float(np.mean([x["omit_common6_go"][fam] for x in srows]))
                    for fam in (*COMMON5_FAMILIES, "go")
                },
                "omit_common5": {
                    fam: float(np.mean([x["omit_common5"][fam] for x in srows]))
                    for fam in COMMON5_FAMILIES
                },
            }
            panel_rows.append(pr)

        ddof = 1 if len(panel_rows) > 1 else 0
        fam_mse_agg = {
            fam: (
                float(
                    np.mean(
                        [
                            x["family_mse"][fam]
                            for x in panel_rows
                            if x["family_mse"][fam] is not None
                        ]
                    )
                )
                if any(x["family_mse"][fam] is not None for x in panel_rows)
                else None
            )
            for fam in ALL_FAMILIES
        }
        all7_vals = [fam_mse_agg[f] for f in ALL_FAMILIES if fam_mse_agg[f] is not None]
        agg[arm] = {
            "n_panels": len(panel_rows),
            "n_runs": sum(len(v) for v in pmap.values()),
            "common_active_families": common_active_fams,
            "all7_macro": float(np.mean(all7_vals)) if len(all7_vals) == 7 else None,
            "all_active": float(np.mean([x["all_active"] for x in panel_rows])),
            "all_active_panel_sd": float(
                np.std([x["all_active"] for x in panel_rows], ddof=ddof)
            ),
            "common6_go": float(np.mean([x["common6_go"] for x in panel_rows])),
            "common6_go_panel_sd": float(
                np.std([x["common6_go"] for x in panel_rows], ddof=ddof)
            ),
            "common5": float(np.mean([x["common5"] for x in panel_rows])),
            "common5_panel_sd": float(
                np.std([x["common5"] for x in panel_rows], ddof=ddof)
            ),
            "common4": float(np.mean([x["common4"] for x in panel_rows])),
            "common4_panel_sd": float(
                np.std([x["common4"] for x in panel_rows], ddof=ddof)
            ),
            "ce": float(np.mean([x["ce"] for x in panel_rows])),
            "ce_panel_sd": float(np.std([x["ce"] for x in panel_rows], ddof=ddof)),
            "rank": float(np.mean([x["rank"] for x in panel_rows])),
            "disabled_active": float(
                np.mean([x["disabled_active"] for x in panel_rows])
            ),
            "disabled5": float(np.mean([x["disabled5"] for x in panel_rows])),
            "sensitivity_disable": float(
                np.mean([x["sensitivity_disable"] for x in panel_rows])
            ),
            "collapse_abs_dv": float(
                np.mean([x["collapse_abs_dv"] for x in panel_rows])
            ),
            "collapse_active": float(
                np.mean([x["collapse_active"] for x in panel_rows])
            ),
            "collapse5": float(np.mean([x["collapse5"] for x in panel_rows])),
            "rot_abs_dv": float(np.mean([x["rot_abs_dv"] for x in panel_rows])),
            "rot_active": float(np.mean([x["rot_active"] for x in panel_rows])),
            "rot5": float(np.mean([x["rot5"] for x in panel_rows])),
            "slot_perm_max_dv": float(max(x["slot_perm_max_dv"] for x in panel_rows)),
            "train_seconds": float(np.mean([x["train_seconds"] for x in panel_rows])),
            "family_mse": fam_mse_agg,
            "omit_active": {
                fam: float(np.mean([x["omit_active"][fam] for x in panel_rows]))
                for fam in common_active_fams
            },
            "omit_common6_go": {
                fam: float(np.mean([x["omit_common6_go"][fam] for x in panel_rows]))
                for fam in (*COMMON5_FAMILIES, "go")
            },
            "omit_common5": {
                fam: float(np.mean([x["omit_common5"][fam] for x in panel_rows]))
                for fam in COMMON5_FAMILIES
            },
            "panels": panel_rows,
        }
    return agg, common_active_fams


def panel_contrast_172(agg, arm_a: str, arm_b: str, common_active_fams):
    pa = agg[arm_a]["panels"]
    pb = agg[arm_b]["panels"]
    da = [a["all_active"] - b["all_active"] for a, b in zip(pa, pb)]
    dc6 = [a["common6_go"] - b["common6_go"] for a, b in zip(pa, pb)]
    dc5 = [a["common5"] - b["common5"] for a, b in zip(pa, pb)]
    dc4 = [a["common4"] - b["common4"] for a, b in zip(pa, pb)]
    dce = [a["ce"] - b["ce"] for a, b in zip(pa, pb)]
    return {
        "delta_all7_macro": (
            (agg[arm_a]["all7_macro"] - agg[arm_b]["all7_macro"])
            if (
                agg[arm_a]["all7_macro"] is not None
                and agg[arm_b]["all7_macro"] is not None
            )
            else None
        ),
        "delta_all_active": agg[arm_a]["all_active"] - agg[arm_b]["all_active"],
        "delta_common6_go": agg[arm_a]["common6_go"] - agg[arm_b]["common6_go"],
        "delta_common5": agg[arm_a]["common5"] - agg[arm_b]["common5"],
        "delta_common4": agg[arm_a]["common4"] - agg[arm_b]["common4"],
        "delta_ce": agg[arm_a]["ce"] - agg[arm_b]["ce"],
        "delta_all_active_by_panel": da,
        "delta_common6_go_by_panel": dc6,
        "delta_common5_by_panel": dc5,
        "delta_common4_by_panel": dc4,
        "delta_ce_by_panel": dce,
        "panels_better_all_active": sum(x < 0.0 for x in da),
        "panels_better_common6_go": sum(x < 0.0 for x in dc6),
        "panels_better_common5": sum(x < 0.0 for x in dc5),
        "panels_better_common4": sum(x < 0.0 for x in dc4),
        "panels_better_both_c5_c4": sum(
            (x < 0.0 and y < 0.0) for x, y in zip(dc5, dc4)
        ),
        "lofgo_delta_active": {
            fam: agg[arm_a]["omit_active"][fam] - agg[arm_b]["omit_active"][fam]
            for fam in common_active_fams
        },
        "lofgo_delta_common6_go": {
            fam: agg[arm_a]["omit_common6_go"][fam] - agg[arm_b]["omit_common6_go"][fam]
            for fam in (*COMMON5_FAMILIES, "go")
        },
        "lofgo_delta_common5": {
            fam: agg[arm_a]["omit_common5"][fam] - agg[arm_b]["omit_common5"][fam]
            for fam in COMMON5_FAMILIES
        },
    }


def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True

    arm_specs = [(src, m, h) for src in SOURCES for (m, h) in HEADS]
    all_runs = []
    panel_ledgers = {}

    for p in range(N_PANELS):
        db, ledger = load_clean_3src_panel_172(
            f"rep172_{p}", list(FAMILY), panel_seed=p
        )
        panel_ledgers[str(p)] = ledger
        for seed in SEEDS:
            order = arm_specs if (p + seed) % 2 == 0 else list(reversed(arm_specs))
            for src, m, h in order:
                all_runs.append(train_one(p, seed, src, m, h, db, ledger))
        del db
        torch.cuda.empty_cache()

    agg, common_active_fams = aggregate_nested_172(all_runs, "arm")

    decomp = {}
    decomp_metrics = ["all_active", "common6_go", "common5", "common4", "ce"]
    if all(
        agg[f"{s}_{h}"]["all7_macro"] is not None for s in SOURCES for _, h in HEADS
    ):
        decomp_metrics.insert(0, "all7_macro")
    for metric in decomp_metrics:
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
        "standalone_source_alloc_vs_fixed_mean": panel_contrast_172(
            agg, "alloc_mean", "fixed_mean", common_active_fams
        ),
        "standalone_source_alloc_gpu_vs_fixed_mean": panel_contrast_172(
            agg, "alloc_gpu_mean", "fixed_mean", common_active_fams
        ),
        "standalone_source_alloc_gpu_vs_alloc_mean": panel_contrast_172(
            agg, "alloc_gpu_mean", "alloc_mean", common_active_fams
        ),
        "standalone_head_fixed_spread_vs_fixed_mean": panel_contrast_172(
            agg, "fixed_spread", "fixed_mean", common_active_fams
        ),
        "standalone_head_fixed_spread_vs_fixed_matched": panel_contrast_172(
            agg, "fixed_spread", "fixed_matched_mean", common_active_fams
        ),
        "head_alloc_spread_vs_alloc_mean": panel_contrast_172(
            agg, "alloc_spread", "alloc_mean", common_active_fams
        ),
        "head_alloc_spread_vs_alloc_matched": panel_contrast_172(
            agg, "alloc_spread", "alloc_matched_mean", common_active_fams
        ),
        "head_alloc_gpu_spread_vs_alloc_gpu_mean": panel_contrast_172(
            agg, "alloc_gpu_spread", "alloc_gpu_mean", common_active_fams
        ),
        "head_alloc_gpu_spread_vs_alloc_gpu_matched": panel_contrast_172(
            agg, "alloc_gpu_spread", "alloc_gpu_matched_mean", common_active_fams
        ),
        "combo_alloc_gpu_spread_vs_baseline_fixed_mean": panel_contrast_172(
            agg, "alloc_gpu_spread", "fixed_mean", common_active_fams
        ),
        "combo_alloc_gpu_spread_vs_fixed_spread": panel_contrast_172(
            agg, "alloc_gpu_spread", "fixed_spread", common_active_fams
        ),
        "combo_alloc_gpu_spread_vs_alloc_spread": panel_contrast_172(
            agg, "alloc_gpu_spread", "alloc_spread", common_active_fams
        ),
        "combo_alloc_spread_vs_baseline_fixed_mean": panel_contrast_172(
            agg, "alloc_spread", "fixed_mean", common_active_fams
        ),
    }

    peak_alloc = torch.cuda.max_memory_allocated() / 2**20
    peak_res = torch.cuda.max_memory_reserved() / 2**20

    panels_all7 = sorted(
        {r["panel"] for r in all_runs if r["n_active_value_families"] == 7}
    )
    out = {
        "schema": "origin172_factorial_training_c07/v1",
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "n_panels": N_PANELS,
        "seeds_per_panel": list(SEEDS),
        "sources": list(SOURCES),
        "heads": [h for _, h in HEADS],
        "common_active_value_families": common_active_fams,
        "all7_families_unlocked": all(
            agg["fixed_mean"]["family_mse"][f] is not None for f in ALL_FAMILIES
        ),
        "panels_with_all7_simultaneous": panels_all7,
        "total_checkpoints": len(all_runs),
        "total_train_seconds": float(sum(r["train_seconds"] for r in all_runs)),
        "peak_allocated_MiB": peak_alloc,
        "peak_reserved_MiB": peak_res,
        "panel_ledgers": panel_ledgers,
        "aggregate": agg,
        "orthogonal_3x3_decomposition": decomp,
        "contrasts": contrasts,
        "runs": all_runs,
    }
    (D / "factorial_training172.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    print(
        f"C07 DONE! {len(all_runs)} checkpoints, active_fams={common_active_fams}, peak_res={peak_res:.1f}MiB | "
        f"fixed(m/s/mm)={agg['fixed_mean']['all_active']:.5f}/{agg['fixed_spread']['all_active']:.5f}/{agg['fixed_matched_mean']['all_active']:.5f} | "
        f"alloc(m/s/mm)={agg['alloc_mean']['all_active']:.5f}/{agg['alloc_spread']['all_active']:.5f}/{agg['alloc_matched_mean']['all_active']:.5f} | "
        f"alloc_gpu(m/s/mm)={agg['alloc_gpu_mean']['all_active']:.5f}/{agg['alloc_gpu_spread']['all_active']:.5f}/{agg['alloc_gpu_matched_mean']['all_active']:.5f}"
    )


if __name__ == "__main__":
    main()
