#!/usr/bin/env python3
"""Origin163 C07: 20,000-replicate Holm step-down certification & 32-seed stability audit (NEXT163 item 5).

Reads RUN162/learning162/frontier162 (and OUT161/frontier161 for E4 identity verification).
No new student training (NEXT163 item 6). Keeps delta = 0.010, alpha = 0.05.
Writes RUN/learning163/SELECTION163.json.
"""

import collections
import hashlib
import json
import time

import numpy as np

import engine163 as E

DELTA = 0.010
ALPHA = 0.05
SEEDS = (1595101, 1595103, 1595107)
ARMS = ("L", "LW", "KS", "KSW")
WIDTHS_TESTED = (16, 8, 4, 2)
RULES = ("last", "hybrid")
N_SEEDS_STAB = 32


class Frontier(dict):
    def __init__(self, a):
        super().__init__({k: a[k] for k in a.files})
        for split in ("cal", "test"):
            ov = self[f"{split}__overridden"]
            self[f"{split}__regret_visitlast"] = self[f"{split}__regret_last"]
            self[f"{split}__chosen_visitlast"] = self[f"{split}__chosen_last"]
            self[f"{split}__regret_last"] = np.where(
                ov, self[f"{split}__regret_prior"], self[f"{split}__regret_last"]
            )
            self[f"{split}__chosen_last"] = np.where(
                ov, self[f"{split}__chosen_prior"], self[f"{split}__chosen_last"]
            )


def boot_weights(games, B_val, tag):
    ids, cl = np.unique(np.asarray(games), return_inverse=True)
    n_cl = len(ids)
    cl_counts = np.bincount(cl, minlength=n_cl).astype(np.float64)
    rng = np.random.default_rng(
        int.from_bytes(hashlib.sha256(tag.encode()).digest()[:8], "little")
    )
    draws = rng.integers(0, n_cl, size=(B_val, n_cl))
    w = np.zeros((B_val, n_cl), dtype=np.float64)
    for b in range(B_val):
        w[b] = np.bincount(draws[b], minlength=n_cl)
    denom = w @ cl_counts
    return cl, n_cl, w, denom


def eval_cluster_boot(diff_2xR, cl, n_cl, w, denom):
    cl_sums = np.zeros((2, n_cl), dtype=np.float64)
    for j in range(2):
        cl_sums[j] = np.bincount(cl, weights=diff_2xR[j], minlength=n_cl)
    means = (w @ cl_sums.T) / denom[:, None]
    p_max = float(((1.0 + (means >= DELTA).sum(0)) / (w.shape[0] + 1.0)).max())
    u95_max = float(np.percentile(means, 95, axis=0).max())
    return p_max, u95_max


def holm_certify_lane(cal_diffs, test_diffs, cal_games, test_games, B_val, tag_prefix):
    """Run Holm step-down on cal_diffs (dict[(arm, h)] -> 2xR) and test validation on test_diffs."""
    c_cl, c_n, c_w, c_den = boot_weights(cal_games, B_val, f"{tag_prefix}:cal")
    t_cl, t_n, t_w, t_den = boot_weights(test_games, B_val, f"{tag_prefix}:test")
    by_arm = {}
    best = dict(arm="L", width=32)
    for arm in ARMS:
        pvals = {}
        t_valid = {}
        for h in WIDTHS_TESTED:
            p, _ = eval_cluster_boot(cal_diffs[(arm, h)], c_cl, c_n, c_w, c_den)
            _, tu95 = eval_cluster_boot(test_diffs[(arm, h)], t_cl, t_n, t_w, t_den)
            pvals[h] = p
            t_valid[h] = bool(tu95 <= DELTA)
        # Holm step-down across the 4 widths {16, 8, 4, 2}
        order = sorted(WIDTHS_TESTED, key=lambda h: (pvals[h], -h))
        certified = []
        for rank, h in enumerate(order):
            if pvals[h] <= ALPHA / (len(WIDTHS_TESTED) - rank):
                certified.append(h)
            else:
                break
        validated = sorted(h for h in certified if t_valid[h])
        smallest = validated[0] if validated else 32
        by_arm[arm] = dict(
            pvals={str(h): pvals[h] for h in WIDTHS_TESTED},
            certified=sorted(certified),
            validated=validated,
            smallest=smallest,
        )
        if smallest < best["width"]:
            best = dict(arm=arm, width=smallest)
    return dict(by_arm=by_arm, deploy=best)


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    identity_e4 = dict(decisions=0, mismatches=0, lanes=0)
    canonical = {r: {} for r in RULES}
    stability = {r: {str(B_val): {} for B_val in (2000, 20000)} for r in RULES}

    for lane in E.lanes():
        meta = E.read(E.RUN162 / "learning162" / "frontier162" / f"{lane}.json")
        a = Frontier(np.load(E.RUN162 / "learning162" / "frontier162" / f"{lane}.npz"))
        names = meta["models"]
        # E4 identity verification against Origin161 frontier161
        old_meta = E.read(E.OUT161 / "frontier161" / f"{lane}.json")
        old = np.load(E.OUT161 / "frontier161" / f"{lane}.npz")
        for split in ("cal", "test"):
            for i, name in enumerate(old_meta["models"]):
                k = names.index(name)
                eq = a[f"{split}__chosen_last"][k] == old[f"{split}__chosen"][i]
                identity_e4["decisions"] += int(eq.size)
                identity_e4["mismatches"] += int((~eq).sum())
        identity_e4["lanes"] += 1

        cal_g = meta["calibration_games"]
        test_g = meta["test_games"]
        for rule in RULES:
            idx32 = [names.index(f"L_w32_s{s}") for s in SEEDS]
            cal32 = a[f"cal__regret_{rule}"][idx32].mean(0)
            test32 = a[f"test__regret_{rule}"][idx32].mean(0)
            cal_diffs, test_diffs = {}, {}
            for arm in ARMS:
                for h in WIDTHS_TESTED:
                    idx = [names.index(f"{arm}_w{h}_s{s}") for s in SEEDS]
                    cal_diffs[(arm, h)] = a[f"cal__regret_{rule}"][idx].mean(0) - cal32
                    test_diffs[(arm, h)] = (
                        a[f"test__regret_{rule}"][idx].mean(0) - test32
                    )
            # Canonical B=20,000 certification
            can = holm_certify_lane(
                cal_diffs,
                test_diffs,
                cal_g,
                test_g,
                20000,
                f"origin163:cert20k:{rule}:{lane}",
            )
            canonical[rule][lane] = can
            can_key = f"{can['deploy']['arm']}_w{can['deploy']['width']}"

            # 32-seed stability at B=2,000 and B=20,000
            for B_val in (2000, 20000):
                draws_deploy = []
                draws_widths = []
                for s in range(N_SEEDS_STAB):
                    res = holm_certify_lane(
                        cal_diffs,
                        test_diffs,
                        cal_g,
                        test_g,
                        B_val,
                        f"origin163:stab{B_val}:s{s}:{rule}:{lane}",
                    )
                    draws_deploy.append(
                        f"{res['deploy']['arm']}_w{res['deploy']['width']}"
                    )
                    draws_widths.append(int(res["deploy"]["width"]))
                w_counts = collections.Counter(draws_widths)
                modal_w, modal_n = w_counts.most_common(1)[0]
                d_counts = collections.Counter(draws_deploy)
                modal_d, modal_dn = d_counts.most_common(1)[0]
                stability[rule][str(B_val)][lane] = dict(
                    canonical=can_key,
                    canonical_width=int(can["deploy"]["width"]),
                    modal_width=int(modal_w),
                    modal_width_agreement=modal_n / N_SEEDS_STAB,
                    width_flip_rate=1.0 - modal_n / N_SEEDS_STAB,
                    width_distribution={str(k): v for k, v in sorted(w_counts.items())},
                    modal_deploy=modal_d,
                    modal_deploy_agreement=modal_dn / N_SEEDS_STAB,
                    exact_canonical_match_rate=sum(x == can_key for x in draws_deploy)
                    / N_SEEDS_STAB,
                )
        print(
            "SELECTION163",
            lane,
            "hyb20k_w=",
            canonical["hybrid"][lane]["deploy"]["width"],
            "agree2k=",
            round(stability["hybrid"]["2000"][lane]["modal_width_agreement"], 3),
            "agree20k=",
            round(stability["hybrid"]["20000"][lane]["modal_width_agreement"], 3),
            flush=True,
        )

    summary = {}
    for rule in RULES:
        summary[rule] = {}
        for B_str in ("2000", "20000"):
            per = stability[rule][B_str]
            flip_rates = [v["width_flip_rate"] for v in per.values()]
            exact_rates = [v["exact_canonical_match_rate"] for v in per.values()]
            summary[rule][B_str] = dict(
                mean_width_flip_rate=float(np.mean(flip_rates)),
                mean_exact_canonical_rate=float(np.mean(exact_rates)),
                lanes_100pct_width_stable=sum(
                    v["modal_width_agreement"] == 1.0 for v in per.values()
                ),
                lanes_ge90pct_width_stable=sum(
                    v["modal_width_agreement"] >= 0.90 for v in per.values()
                ),
                lanes_with_any_width_flip=sorted(
                    l for l, v in per.items() if v["modal_width_agreement"] < 1.0
                ),
                lanes_below_32_canonical=sum(
                    canonical[rule][l]["deploy"]["width"] < 32 for l in E.lanes()
                ),
            )
    out = dict(
        schema="origin163_selection_stability/v1",
        delta=DELTA,
        alpha=ALPHA,
        replicate_seeds=N_SEEDS_STAB,
        identity_E4=identity_e4,
        summary=summary,
        canonical=canonical,
        stability=stability,
        allin_cpu_ns=int((time.process_time() - c0) * 1e9),
        wall_seconds=time.perf_counter() - t0,
        producer_sha256=E.sha(__file__),
    )
    E.write(E.RUN / "learning163" / "SELECTION163.json", out)
    E.write(
        E.RUN / "cost163" / f"selection-{time.strftime('%Y%m%dT%H%M%S')}.json",
        dict(
            schema="origin163_command_cost/v1",
            command="selection",
            cost=dict(
                whole_command_cpu_s=out["allin_cpu_ns"] / 1e9,
                wall_s=out["wall_seconds"],
            ),
        ),
    )
    print(
        "SELECTION163_DONE",
        json.dumps(dict(E4=identity_e4, summary=summary)),
        flush=True,
    )


if __name__ == "__main__":
    main()
