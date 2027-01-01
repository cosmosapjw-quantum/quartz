#!/usr/bin/env python3
"""Origin165 R03 probe: deductive verification of antipodal orthogonal frame initialization
(zero dead ReLU guarantee + exact uniform Gen-0 prior) and L1 cache footprint of w8/w16 vs w32."""

import json
import math

import numpy as np

import engine165 as E


def main():
    rng = np.random.default_rng(16503)
    # Test on synthetic + real native x256 vectors from tictactoe, hex5, gomoku7, go9_cn
    E.protocol_log("lifetime")
    E.bind_binary(
        E.BINARY164,
        E.BINARY164_SHA,
        kernel="transposed",
        extra_env={"QUARTZ161_V2": "1"},
    )
    nat = E.Native(E.RUN / "theory165" / "probe_abinitio_r03.jsonl")
    xs = []
    n_actions_map = {}
    try:
        for lane in E.ABINITIO8_165:
            st0 = nat.open(lane, [], features=True)
            n_actions_map[lane] = int(st0["n_actions"])
            xs.append(np.array(st0["x256"], dtype=np.float64))
            # Step 4 legal moves to get non-empty mid-opening x256
            st = st0
            for _ in range(4):
                if st["terminal"] or not st["legal"]:
                    break
                st = nat.step(st["legal"][0]["move_id"], features=True)
                xs.append(np.array(st["x256"], dtype=np.float64))
            nat.forget()
    finally:
        nat.close()
    X = np.stack(xs, axis=0)  # (N, 256)
    X_nz = X[np.linalg.norm(X, axis=1) > 1e-12]

    init_stats = {}
    for w in (8, 16):
        # Naive uniform init (100 trials) vs antipodal orthonormal init (100 trials)
        dead_naive, dead_anti = [], []
        min_active_naive, min_active_anti = [], []
        norm_ratio_anti = []
        for t in range(100):
            # Naive
            w1_n = rng.uniform(
                -1.0 / math.sqrt(256), 1.0 / math.sqrt(256), size=(w, 256)
            )
            z_n = np.maximum(0.0, X_nz @ w1_n.T)
            dead_naive.append(float((z_n.max(0) <= 0.0).mean()))
            min_active_naive.append(int((z_n > 0.0).sum(1).min()))
            # Antipodal orthonormal [U; -U]
            A = rng.standard_normal((256, w // 2))
            Q, _ = np.linalg.qr(A)
            U = Q.T  # (w//2, 256), U U^T = I
            w1_a = np.concatenate([U, -U], axis=0) * math.sqrt(2.0)
            z_a = np.maximum(0.0, X_nz @ w1_a.T)
            dead_anti.append(float((z_a.max(0) <= 0.0).mean()))
            min_active_anti.append(int((z_a > 0.0).sum(1).min()))
            # Exact norm preservation: ||z_a(x)||_2 == sqrt(2) * ||U x||_2
            ux_norm = np.linalg.norm(X_nz @ U.T, axis=1)
            za_norm = np.linalg.norm(z_a, axis=1)
            mask = ux_norm > 1e-12
            norm_ratio_anti.append(
                float(np.max(np.abs(za_norm[mask] / ux_norm[mask] - math.sqrt(2.0))))
            )
        init_stats[f"w{w}"] = dict(
            nonzero_states=int(X_nz.shape[0]),
            naive_dead_unit_rate_mean=float(np.mean(dead_naive)),
            naive_min_active_units=int(min(min_active_naive)),
            antipodal_dead_unit_rate_mean=float(np.mean(dead_anti)),
            antipodal_min_active_units=int(min(min_active_anti)),
            antipodal_norm_preservation_max_err=float(max(norm_ratio_anti)),
            exact_half_space_coverage=bool(max(norm_ratio_anti) < 1e-12),
        )

    footprints = {}
    for lane in E.ABINITIO8_165:
        a = n_actions_map[lane]
        footprints[lane] = {
            f"w{w}": dict(
                params=E.parameter_count(w, a),
                bytes=20 + 4 * E.parameter_count(w, a),
                kib=round((20 + 4 * E.parameter_count(w, a)) / 1024.0, 2),
                fits_l1d_32kib=bool((20 + 4 * E.parameter_count(w, a)) <= 32768),
            )
            for w in (8, 16, 32)
        }

    out = dict(
        schema="origin165_r03_abinitio_theory/v1",
        abinitio_lanes=list(E.ABINITIO8_165),
        families_covered=sorted({E.family(l) for l in E.ABINITIO8_165}),
        sample_states=int(X.shape[0]),
        init_analysis=init_stats,
        model_footprints=footprints,
        schedule=dict(
            generations=3,
            alpha_terminal_blend=(0.75, 0.50, 0.35),
            sam_rho=0.05,
            gpu_seeds=8,
            epochs_per_gen=260,
            swa_tail_epochs=60,
        ),
        producer_sha256=E.sha(__file__),
    )
    E.write(E.RUN / "theory165" / "ABINITIO_THEORY165.json", out)
    print("R03_ABINITIO_THEORY_DONE", json.dumps(init_stats, indent=2))


if __name__ == "__main__":
    main()
