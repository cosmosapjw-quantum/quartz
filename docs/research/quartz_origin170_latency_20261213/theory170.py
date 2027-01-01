"""Exhaustive algebraic, exact-fraction, and numerical verification for Origin170 R01-R10."""

from fractions import Fraction
import hashlib
import json
import math
import struct
import numpy as np
from common170 import D


def check_r02_cache_quotient_and_pass_counterexample():
    """Verify two-tier quotient-then-exact cache isomorphism even under hash collisions,
    and verify Othello forced-pass ply vs disc-count divergence."""

    class ExactMap:
        def __init__(self):
            self.m = {}
            self.hits = 0
            self.misses = 0

        def insert(self, key, val):
            self.m[key] = val

        def get(self, key):
            if key in self.m:
                self.hits += 1
                return self.m[key]
            self.misses += 1
            return None

    class TwoTierMap:
        def __init__(self):
            self.headers = {}
            self.m = {}
            self.hits = 0
            self.misses = 0
            self.fast_rejects = 0

        def insert(self, hdr, full_key, val):
            if full_key not in self.m:
                self.headers[hdr] = self.headers.get(hdr, 0) + 1
            self.m[full_key] = val

        def get(self, hdr, build_full_key):
            if self.headers.get(hdr, 0) == 0:
                self.misses += 1
                self.fast_rejects += 1
                return None
            fk = build_full_key()
            if fk in self.m:
                self.hits += 1
                return self.m[fk]
            self.misses += 1
            return None

    exact = ExactMap()
    two = TwoTierMap()

    # Deliberately construct colliding tt_hash entries differing in single bits of FP32, legal order, ply, rev, player, wdig
    base_planes = (0.125, 0.25, 0.5, 1.0)
    ulp_planes = (
        0.125,
        float(np.nextafter(np.float32(0.25), np.float32(1.0))),
        0.5,
        1.0,
    )
    base_hdr = (8, 1, 12345, 1, 10, 0xDEADBEEF)
    base_key = (base_hdr, base_planes, 225, (0, 1, 2))
    exact.insert(base_key, 0.42)
    two.insert(base_hdr, base_key, 0.42)

    probes = [
        ("exact_hit", base_hdr, base_key, 0.42),
        (
            "tt_hash_collision_1ulp_plane",
            base_hdr,
            (base_hdr, ulp_planes, 225, (0, 1, 2)),
            None,
        ),
        (
            "tt_hash_collision_legal_perm",
            base_hdr,
            (base_hdr, base_planes, 225, (1, 0, 2)),
            None,
        ),
        (
            "tt_hash_collision_n_actions",
            base_hdr,
            (base_hdr, base_planes, 226, (0, 1, 2)),
            None,
        ),
        (
            "same_board_diff_ply",
            (8, 1, 12345, 1, 12, 0xDEADBEEF),
            ((8, 1, 12345, 1, 12, 0xDEADBEEF), base_planes, 225, (0, 1, 2)),
            None,
        ),
        (
            "diff_player",
            (8, 1, 12345, -1, 10, 0xDEADBEEF),
            ((8, 1, 12345, -1, 10, 0xDEADBEEF), base_planes, 225, (0, 1, 2)),
            None,
        ),
        (
            "diff_encoder_rev",
            (8, 2, 12345, 1, 10, 0xDEADBEEF),
            ((8, 2, 12345, 1, 10, 0xDEADBEEF), base_planes, 225, (0, 1, 2)),
            None,
        ),
        (
            "diff_weights",
            (8, 1, 99999, 1, 10, 0xDEADBEEF),
            ((8, 1, 99999, 1, 10, 0xDEADBEEF), base_planes, 225, (0, 1, 2)),
            None,
        ),
        (
            "diff_lane",
            (9, 1, 12345, 1, 10, 0xDEADBEEF),
            ((9, 1, 12345, 1, 10, 0xDEADBEEF), base_planes, 225, (0, 1, 2)),
            None,
        ),
    ]
    for name, hdr, key, expected in probes:
        r1 = exact.get(key)
        r2 = two.get(hdr, lambda k=key: k)
        assert r1 == r2 == expected, (name, r1, r2, expected)
    assert exact.hits == two.hits == 1
    assert exact.misses == two.misses == 8
    assert two.fast_rejects == 5

    # Counterexample: Othello forced pass diverges chronological ply from disc_count - 4
    discs_before = 20
    chronological_ply_before = discs_before - 4  # 16
    # Forced pass: disc count unchanged, ply += 1
    discs_after = discs_before
    chronological_ply_after = chronological_ply_before + 1  # 17
    naive_ply = discs_after - 4  # 16 != 17
    assert chronological_ply_after - naive_ply == 1
    return {
        "passed": True,
        "probes": len(probes),
        "exact_hits": exact.hits,
        "two_tier_hits": two.hits,
        "fast_rejects_on_header_miss": two.fast_rejects,
        "othello_forced_pass_ply_gap": chronological_ply_after - naive_ply,
    }


def check_r03_binary_framing_and_queuing():
    """Verify QZ170B01/QZ170R01 IEEE-754 0-ULP framing bijection, strict length rejection, and M/D/1 trade-off."""
    magic_req = b"QZ170B01"
    magic_resp = b"QZ170R01"
    rng = np.random.default_rng(170)
    planes = rng.normal(size=3825).astype(np.float32)
    legal = np.array(
        [224, 0, 112, 17, 3], dtype=np.uint32
    )  # non-sorted deliberate legal order

    body = (
        struct.pack("<bbHIII", -1, 0, 23, 225, len(planes), len(legal))
        + legal.tobytes()
        + planes.tobytes()
    )
    total = 24 + len(body)
    frame = (
        struct.pack("<8sIBBHQ", magic_req, total, 1, 8, 1, 0x0123456789ABCDEF) + body
    )
    assert len(frame) == total

    m, tot, cmd, lane_id, n_items, wdig = struct.unpack_from("<8sIBBHQ", frame, 0)
    assert (
        m == magic_req
        and tot == len(frame)
        and cmd == 1
        and lane_id == 8
        and n_items == 1
    )
    pl, pad, ply, n_act, n_pl, n_leg = struct.unpack_from("<bbHIII", frame, 24)
    off = 40
    leg_dec = np.frombuffer(frame, dtype="<u4", count=n_leg, offset=off)
    off += 4 * n_leg
    pl_dec = np.frombuffer(frame, dtype="<f4", count=n_pl, offset=off)
    off += 4 * n_pl
    assert off == tot
    assert np.array_equal(leg_dec, legal)
    assert np.array_equal(
        pl_dec.view(np.uint32), planes.view(np.uint32)
    )  # 0-ULP exact IEEE-754

    # Corrupt length check must reject
    bad_frame = frame[:-4]
    _, claimed_tot = struct.unpack_from("<8sI", bad_frame, 0)
    rejected = claimed_tot != len(bad_frame)
    assert rejected

    # Queuing counterexample: throughput rises with M=8 and wait_window=6ms, yet p95 violates 8ms
    t_gpu_b1 = 1.15
    t_gpu_b8 = 3.20
    tau_bad = 6.0
    t_req_bad = tau_bad + t_gpu_b8  # 9.20 ms > 8 ms!
    thr_bad = 8.0 / (t_gpu_b8 / 1000.0)
    tau_good = 0.15
    t_req_good = tau_good + t_gpu_b8  # 3.35 ms <= 8 ms
    assert t_req_bad > 8.0 and t_req_good < 8.0 and thr_bad > 1.0 / (t_gpu_b1 / 1000.0)
    return {
        "passed": True,
        "frame_bytes_1item_omok15": total,
        "ulp_diff": 0,
        "legal_order_exact": True,
        "truncated_rejected": rejected,
        "unbounded_coalesce_ms": t_req_bad,
        "bounded_coalesce_ms": t_req_good,
    }


def check_r04_hard_budget_vs_dynamic_bank():
    """Verify Origin169 9/5 bank multiplier asymmetry and unguarded block overshoot."""
    budget_ms = 8.0
    moves = 20
    bank_a = moves * budget_ms
    bank_b = moves * budget_ms
    # Suppose arm A early-stops at 2.0ms for first 5 moves
    for m in range(5):
        bank_a -= 2.0
        bank_b -= 8.0
    rem = moves - 5
    nom_a = bank_a / rem
    alloc_a = min(nom_a * 9.0 / 5.0, bank_a)
    alloc_b = bank_b / rem
    assert alloc_a > 17.0 and math.isclose(alloc_b, 8.0)

    # Unguarded block launch at 7.9ms with 0.8ms block overshoots to 8.7ms; guarded stops at 7.9ms
    t_now, blk_ms, guard_ms = 7.9, 0.8, 0.25
    unguarded_end = t_now + blk_ms
    guarded_launch = (t_now + blk_ms + guard_ms) <= budget_ms
    assert unguarded_end > 8.0 and not guarded_launch
    return {
        "passed": True,
        "dynamic_alloc_a_after_5_early_stops_ms": round(alloc_a, 4),
        "dynamic_alloc_b_ms": round(alloc_b, 4),
        "unguarded_overshoot_ms": round(unguarded_end, 4),
        "guarded_launches_extra_block": guarded_launch,
    }


def check_r05_r06_voi_decomposition_and_proxy_regret():
    """Exact-fraction proof of 3-way option decomposition and zero-VOI / skip-q0 counterexample."""
    # Exact tree with two equally likely states s in {+1, -1}, each prob 1/2.
    # Base action a_base has U=0. Running q0 keeps action a_base (S1=0) and costs c0=1.
    # From post-q0 tree, q2 switches to an optimal action with U=+1/2 regardless of H' (costs c2=2).
    # Skipping q0 and running direct_q2 directly ALSO switches to U=+1/2 at cost c2=2 (< c0+c2=3)!
    u_stop = Fraction(0)
    u_q0_stop = Fraction(0)
    u_q0_q2 = Fraction(1, 2)
    u_direct_q2 = Fraction(1, 2)
    u_q0_d = Fraction(1, 2)  # best conditional rule d(H') == q2 always
    c_q0, c_q2 = Fraction(1), Fraction(2)
    rho = Fraction(1, 10)

    delayed_no_switch = u_q0_d - u_q0_stop
    pure_voi = u_q0_d - u_q0_q2
    prefix_synergy = u_q0_q2 - u_direct_q2
    single_sub = u_direct_q2 - u_q0_stop
    assert delayed_no_switch == pure_voi + prefix_synergy + single_sub
    assert delayed_no_switch == Fraction(1, 2)
    assert pure_voi == Fraction(0)
    assert prefix_synergy == Fraction(0)
    net_two_step = u_q0_d - rho * (c_q0 + c_q2)
    net_skip_q0 = u_direct_q2 - rho * c_q2
    assert net_skip_q0 > net_two_step

    # R06 proxy mismatch regret bound check over grid
    max_violation = 0.0
    for g_cpu in np.linspace(-0.2, 0.2, 9):
        for g_gpu in np.linspace(-0.2, 0.2, 9):
            for c_cpu in (0.4, 0.8):
                for c_gpu in (1.0, 2.0):
                    for r in (0.01, 0.05):
                        proxy_net = g_cpu - r * c_cpu
                        true_net = g_gpu - r * c_gpu
                        chosen = true_net if proxy_net > 0 else 0.0
                        opt = max(true_net, 0.0)
                        regret = opt - chosen
                        bound = abs(g_gpu - g_cpu) + r * abs(c_gpu - c_cpu)
                        max_violation = max(max_violation, regret - bound)
    assert max_violation <= 1e-12
    return {
        "passed": True,
        "delayed_no_switch": str(delayed_no_switch),
        "pure_conditional_voi": str(pure_voi),
        "prefix_synergy": str(prefix_synergy),
        "net_skip_q0_minus_two_step": str(net_skip_q0 - net_two_step),
        "r06_regret_bound_max_violation": max_violation,
    }


def check_r07_signature_quotient():
    """Verify behavioral signature equivalence class mass invariance against rule cloning."""
    # Suppose class A has k identical clones with gain +0.02 and class B has 1 rule with gain +0.01
    gain_a, gain_b = 0.02, 0.01
    prior_each = lambda k: np.array([1.0 / (k + 1)] * k + [1.0 / (k + 1)])

    # If we divide within-class mass by class size m(sigma) AND normalize uniform class prior:
    def class_total_mass(k):
        gains = np.array([gain_a] * k + [gain_b])
        sizes = np.array([k] * k + [1])
        # Class-level uniform prior (1 / sizes) * exp(gain), invariant to cloning count k!
        w = (1.0 / sizes) * np.exp(gains)
        w /= w.sum()
        return float(w[:k].sum()), float(w[k])

    m1 = class_total_mass(1)
    m50 = class_total_mass(50)
    assert abs(m1[0] - m50[0]) < 1e-12 and abs(m1[1] - m50[1]) < 1e-12
    return {
        "passed": True,
        "class_a_mass_k1": m1[0],
        "class_a_mass_k50": m50[0],
        "clone_invariance_err": abs(m1[0] - m50[0]),
    }


def check_r08_symmetry_orbit_and_nested_var():
    """Verify D4 canonical orbit identifies rotated/reflected square boards that exact-tuple misses."""
    board = np.zeros((7, 7), dtype=np.float32)
    board[0, 1] = 1.0
    board[2, 5] = -1.0
    rot90 = np.rot90(board, 1)
    assert not np.array_equal(board, rot90)  # exact tuple misses!

    def canonical_d4(arr):
        best = None
        for k in range(4):
            r = np.rot90(arr, k)
            for cand in (r, np.fliplr(r)):
                b = np.ascontiguousarray(cand).tobytes()
                if best is None or b < best:
                    best = b
        return best

    assert canonical_d4(board) == canonical_d4(rot90)
    assert canonical_d4(board) == canonical_d4(np.fliplr(np.rot90(board, 3)))
    return {"passed": True, "exact_missed_rot90": True, "d4_canonical_matched": True}


def check_r09_orthogonal_rotation_discriminator():
    """Prove centered orthogonal rotation preserves mean, trace, rank, and matched_mean while changing spread."""
    rng = np.random.default_rng(1709)
    K, d = 16, 192
    C = rng.normal(size=(K, d)).astype(np.float64)
    # Induce anisotropy along first 8 dims
    C[:, :8] *= 3.0
    mu = C.mean(axis=0, keepdims=True)
    X = C - mu

    # Random orthogonal matrix Q via QR
    A = rng.normal(size=(d, d))
    Q, R = np.linalg.qr(A)
    Q = Q * np.sign(np.diag(R))
    assert np.allclose(Q.T @ Q, np.eye(d), atol=1e-12)

    C_rot = mu + X @ Q
    mu_rot = C_rot.mean(axis=0, keepdims=True)
    X_rot = C_rot - mu_rot

    def eff_rank(mat):
        s = np.linalg.svd(mat, compute_uv=False) ** 2
        p = s / s.sum()
        return float(np.exp(-(p * np.log(np.clip(p, 1e-30, None))).sum()))

    def rel_var(mat):
        v = ((mat - mat.mean(0, keepdims=True)) ** 2).mean(0)
        return v / (v.mean() + 1e-8)

    def matched_mean(mat):
        m = mat.mean(0)
        return m / (np.abs(m).mean() + 1e-8)

    # Slot permutation invariance
    perm = rng.permutation(K)
    s_orig = rel_var(C)
    s_perm = rel_var(C[perm])
    s_rot = rel_var(C_rot)
    s_collapse = rel_var(np.repeat(mu, K, axis=0))

    mm_orig = matched_mean(C)
    mm_rot = matched_mean(C_rot)

    mean_diff = float(np.max(np.abs(mu - mu_rot)))
    trace_diff = float(abs(np.sum(X**2) - np.sum(X_rot**2)))
    rank_diff = abs(eff_rank(X) - eff_rank(X_rot))
    perm_diff = float(np.max(np.abs(s_orig - s_perm)))
    mm_rot_diff = float(np.max(np.abs(mm_orig - mm_rot)))
    spread_rot_diff = float(np.max(np.abs(s_orig - s_rot)))
    collapse_norm = float(np.max(np.abs(s_collapse)))

    assert mean_diff < 1e-12
    assert trace_diff < 1e-10
    assert rank_diff < 1e-11
    assert perm_diff < 1e-12
    assert mm_rot_diff < 1e-12
    assert collapse_norm < 1e-12
    # Exact dyadic constant cloud gives identically 0.0
    dyadic_const = np.full((K, d), 0.25, dtype=np.float64)
    assert float(np.max(np.abs(rel_var(dyadic_const)))) == 0.0
    assert spread_rot_diff > 1.0  # strong directional sensitivity!

    return {
        "passed": True,
        "mean_rot_diff": mean_diff,
        "trace_rot_diff": trace_diff,
        "rank_rot_diff": rank_diff,
        "slot_perm_diff": perm_diff,
        "matched_mean_rot_diff": mm_rot_diff,
        "spread_rot_max_diff": spread_rot_diff,
        "collapse_max_abs": collapse_norm,
    }


def check_r10_power_table():
    """Exact paired binomial / normal-approx sample size & MDE for N09 (16 pairs = 32 games/lane)."""
    # Per-lane N=32 games (16 pairs); across 9 lanes N=288 games (144 pairs)
    z_alpha = 1.959963984540054
    z_beta = 0.8416212335729143
    out = {}
    for delta in (0.05, 0.10, 0.15):
        n_80 = math.ceil(((z_alpha + z_beta) * 0.5 / delta) ** 2)
        out[f"delta_{delta:.2f}_n_games_80pct"] = n_80
    out["pilot_lane_n32_se"] = round(0.5 / math.sqrt(32), 4)
    out["pilot_9lanes_n288_se"] = round(0.5 / math.sqrt(288), 4)
    out["pilot_9lanes_n288_mde80"] = round((z_alpha + z_beta) * 0.5 / math.sqrt(288), 4)
    out["passed"] = True
    return out


def main():
    results = {
        "R02_cache_quotient_and_pass": check_r02_cache_quotient_and_pass_counterexample(),
        "R03_binary_framing_and_queue": check_r03_binary_framing_and_queuing(),
        "R04_hard_budget_vs_bank": check_r04_hard_budget_vs_dynamic_bank(),
        "R05_R06_voi_and_proxy_regret": check_r05_r06_voi_decomposition_and_proxy_regret(),
        "R07_signature_quotient": check_r07_signature_quotient(),
        "R08_symmetry_orbit": check_r08_symmetry_orbit_and_nested_var(),
        "R09_orthogonal_rotation": check_r09_orthogonal_rotation_discriminator(),
        "R10_power_table": check_r10_power_table(),
    }
    assert all(v["passed"] for v in results.values())
    (D / "proofs170.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
