#!/usr/bin/env python3
"""Independent NumPy equation oracle and source-bound native trace replay."""

from pathlib import Path
import gzip
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import time

for _thread_environment in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_thread_environment] = "1"
import numpy as np
import head158 as h

S = 1 << 53
MASK64 = (1 << 64) - 1


def draw(seed, step, slot):
    x = (
        seed
        + step * 0xD1B54A32D192ED03
        + slot * 0x94D049BB133111EB
        + 0x9E3779B97F4A7C15
    ) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return (x ^ (x >> 31)) >> 11


def decode(path):
    raw = Path(path).read_bytes()
    assert raw[:8] == b"QHEAD158"
    n, d, a, seed = struct.unpack_from("<QQQQ", raw, 8)
    identity = raw[40:72].hex()
    at = 72
    H = np.frombuffer(raw, dtype="<f8", count=n * d, offset=at).reshape(n, d).copy()
    at += n * d * 8
    Q = np.frombuffer(raw, dtype="<f8", count=n * a, offset=at).reshape(n, a).copy()
    at += n * a * 8
    mask = (
        np.frombuffer(raw, dtype="u1", count=n * a, offset=at)
        .reshape(n, a)
        .astype(bool)
    )
    at += n * a
    W = np.frombuffer(raw, dtype="<f8", count=a * d, offset=at).reshape(a, d).copy()
    at += a * d * 8
    assert at == len(raw)
    return dict(H=H, Q=Q, mask=mask, W0=W, n=n, d=d, a=a, seed=seed, id=identity)


def read_trace(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f]


class Oracle:
    def __init__(self, data):
        self.data = data
        self.H = data["H"]
        self.W = data["W0"].copy()
        self.n = data["n"]
        self.legal = [np.flatnonzero(m) for m in data["mask"]]
        self.y = [data["Q"][i, aa] for i, aa in enumerate(self.legal)]
        self.mass = np.array([float(v.sum()) for v in self.y])
        self.h2 = np.sum(self.H * self.H, axis=1)
        self.L = self.mass * self.h2 * 0.5
        self.L[[len(a) == 1 for a in self.legal]] = 0.0
        self.eta = min(0.08, 1 / self.L.mean()) if self.L.mean() > 0 else 0.08
        self.Ps = None
        self.Ws = None
        self.mu = None
        self.q = None
        self.last = 0
        self.Vs = 0.0
        self.max_gradient2_error = 0.0
        self.max_envelope_error = 0.0
        self.max_variance_error = 0.0
        self.expected_forwards = 0
        self.expected_selected = 0

    def probability(self, i, W=None):
        if W is None:
            W = self.W
        logits = W[self.legal[i]] @ self.H[i]
        p = np.exp(logits - logits.max())
        return p / p.sum()

    def row_add(self, G, i, coeff, scale=1.0):
        G[self.legal[i]] += scale * coeff[:, None] * self.H[i][None, :]

    def full(self, ps):
        G = np.zeros_like(self.W)
        for i, p in enumerate(ps):
            self.row_add(G, i, self.mass[i] * p - self.y[i], 1 / self.n)
        return G

    def centered_variance(self, ps, q, mu):
        # Independent centered form avoids the native uncentered subtraction.
        result = 0.0
        for i, p in enumerate(ps):
            component = -mu.copy()
            self.row_add(
                component, i, self.mass[i] * p - self.y[i], 1 / (self.n * q[i])
            )
            result += q[i] * float(np.sum(component * component))
        return result

    def check_proposal(self, counts, scores=None):
        k = np.array(counts, dtype=np.uint64)
        assert int(sum(int(v) for v in k)) == S
        assert all(int(v) >= (S + 5 * self.n - 1) // (5 * self.n) for v in k)
        q = k.astype(np.float64) / S
        if scores is not None and np.any(scores):
            # Independent continuous bisection of the KKT normalization equation.
            floor = 0.2 / self.n
            lo = 0.0
            hi = float(scores.sum() / (1 - 0.2) + scores.max() + 1)
            for _ in range(100):
                middle = (lo + hi) / 2
                total = np.maximum(floor, scores / middle).sum()
                if total > 1:
                    lo = middle
                else:
                    hi = middle
            ideal = np.maximum(floor, scores / hi)
            assert np.max(np.abs(q - ideal)) < max(8 * self.n / S, 1e-13)
        return q

    def begin(self, header, arm):
        assert header["id"] == self.data["id"] and header["seed"] == self.data["seed"]
        assert abs(header["eta"] - self.eta) < 1e-14
        self.q = self.check_proposal(
            header["initial_q_counts"], self.L if arm.startswith("cv_") else None
        )

    def step(self, row, arm):
        t = row["t"]
        cv = arm.startswith("cv_")
        m = 4 if arm in ["uniform4", "fresh4", "stale4"] else 1
        age = 0 if self.Ps is None else t - self.last
        assert row["age_before"] == age
        distance = 0.0 if self.Ws is None else float(np.sum((self.W - self.Ws) ** 2))
        U = (
            distance * float(np.sum(self.L * self.L / self.q)) / (self.n * self.n)
            if cv
            else 0.0
        )
        if cv:
            expected = (
                "initial"
                if self.Ps is None
                else "age"
                if age >= 32
                else "variance"
                if arm == "cv_adaptive1" and U > 0.25 * self.Vs
                else "none"
            )
            # An exactly threshold-adjacent floating case is a numerical boundary,
            # never silently switched. Compare the native recorded scalar too.
            if expected != row["refresh"]:
                assert arm == "cv_adaptive1" and abs(U - 0.25 * self.Vs) <= 2e-12 * (
                    1 + abs(U) + self.Vs
                )
        elif arm == "stale4":
            expected = "initial" if self.Ps is None else "age" if age >= 32 else "none"
        else:
            expected = "none"
        if not (cv and arm == "cv_adaptive1"):
            assert row["refresh"] == expected
        refreshed = row["refresh"] != "none"
        forwards = 0
        selected = 0
        allp = None
        if refreshed:
            self.Ps = [self.probability(i) for i in range(self.n)]
            self.last = t
            forwards += self.n
            if cv:
                self.Ws = self.W.copy()
                self.mu = self.full(self.Ps)
                V = self.centered_variance(self.Ps, self.q, self.mu)
                self.max_variance_error = max(
                    self.max_variance_error, abs(V - row["snapshot_variance"])
                )
                assert abs(V - row["snapshot_variance"]) <= 2e-11 * (1 + V)
                # Following the recorded finite scalar preserves threshold
                # decisions, while its independent real-form residual is checked.
                self.Vs = row["snapshot_variance"]
                U = 0.0
                distance = 0.0
            else:
                score = np.array(
                    [
                        np.linalg.norm(self.mass[i] * p - self.y[i])
                        * math.sqrt(self.h2[i])
                        for i, p in enumerate(self.Ps)
                    ]
                )
                self.q = self.check_proposal(row["q_counts"], score)
        if arm in ["fresh4", "fullbatch"]:
            allp = [self.probability(i) for i in range(self.n)]
            forwards += self.n
            if arm == "fresh4":
                score = np.array(
                    [
                        np.linalg.norm(self.mass[i] * p - self.y[i])
                        * math.sqrt(self.h2[i])
                        for i, p in enumerate(allp)
                    ]
                )
                self.q = self.check_proposal(row["q_counts"], score)
        if cv and refreshed:
            assert np.array_equal(self.q, self.check_proposal(row["q_counts"], self.L))
        if arm == "fullbatch":
            G = self.full(allp)
            beta = 0.0
            assert row["indices"] == row["raw_cells"] == []
        elif cv and refreshed:
            G = self.mu.copy()
            beta = 1.0
            assert row["indices"] == row["raw_cells"] == []
        else:
            beta = (
                (max(0.0, 1 - math.sqrt(U / self.Vs)) if self.Vs > 0 else 0.0)
                if arm == "cv_damped1"
                else 1.0
                if cv
                else 0.0
            )
            assert abs(beta - row["beta"]) <= 2e-10
            G = beta * self.mu.copy() if cv else np.zeros_like(self.W)
            assert len(row["indices"]) == len(row["raw_cells"]) == m
            cdf = np.cumsum((self.q * S).astype(np.uint64))
            for slot, (i, raw) in enumerate(zip(row["indices"], row["raw_cells"])):
                assert raw == draw(self.data["seed"], t, slot)
                assert i == int(np.searchsorted(cdf, np.uint64(raw), side="right"))
                selected += 1
                if allp is not None:
                    p = allp[i]
                elif refreshed and not cv:
                    p = self.Ps[i]
                else:
                    p = self.probability(i)
                    forwards += 1
                # Direct weighted full current gradient minus weighted stored
                # gradient, not the target-cancelled production expression.
                current = self.mass[i] * p - self.y[i]
                if cv:
                    stored = self.mass[i] * self.Ps[i] - self.y[i]
                    current = current - beta * stored
                self.row_add(G, i, current, 1 / (m * self.n * self.q[i]))
        self.max_envelope_error = max(self.max_envelope_error, abs(U - row["U"]))
        assert abs(U - row["U"]) <= 2e-10 * (1 + abs(U))
        assert abs(distance - row["distance2"]) <= 2e-10 * (1 + distance)
        g2 = float(np.sum(G * G))
        self.max_gradient2_error = max(
            self.max_gradient2_error, abs(g2 - row["gradient2"])
        )
        assert abs(g2 - row["gradient2"]) <= 2e-10 * (1 + g2)
        assert forwards == row["forwards"] and selected == row["selected_rows"]
        self.expected_forwards += forwards
        self.expected_selected += selected
        self.W -= self.eta * G


def replay(binary_input, arm, traces, endpoints):
    data = decode(binary_input)
    longest = max(traces, key=len)
    for rows in traces:
        assert rows == longest[: len(rows)], "deterministic trajectory prefix mismatch"
    oracle = Oracle(data)
    oracle.begin(longest[0], arm)
    targets = {}
    for updates, weights in endpoints:
        targets.setdefault(updates, []).append(weights)
    maximum = 0.0
    compared = 0

    def check(t):
        nonlocal maximum, compared
        for path in targets.get(t, []):
            expected = np.fromfile(path, dtype="<f8").reshape(data["W0"].shape)
            error = float(np.max(np.abs(expected - oracle.W)))
            assert error <= 2e-10 * (1 + float(np.max(np.abs(expected)))), (
                arm,
                t,
                error,
            )
            maximum = max(maximum, error)
            compared += 1

    check(0)
    for row in longest[1:]:
        oracle.step(row, arm)
        check(row["t"] + 1)
    return dict(
        arm=arm,
        steps=len(longest) - 1,
        compared_endpoints=compared,
        max_weight_error=maximum,
        max_gradient2_error=oracle.max_gradient2_error,
        max_variance_error=oracle.max_variance_error,
        max_envelope_error=oracle.max_envelope_error,
        expected_forwards=oracle.expected_forwards,
        expected_selected=oracle.expected_selected,
        independent_equations="NumPy centered variance/direct gradient subtraction",
    )


def controls():
    out = h.OUT / "controls158"
    out.mkdir(parents=True, exist_ok=True)
    receipt = out / "CONTROLS158.json"
    assert not receipt.exists()
    rng = np.random.default_rng(1580621)
    cases = []
    gradient_errors = []
    c0, w0, child0 = time.process_time(), time.perf_counter(), h.children_cpu()
    for case in range(8):
        n = 3 + case % 3
        d = 2 + case % 3
        a = 3 + case % 4
        H = rng.normal(0, 0.4, (n, d))
        W = rng.normal(0, 0.2, (a, d))
        mask = rng.random((n, a)) > 0.3
        mask[:, 0] = True
        if case == 0:
            mask[0] = False
            mask[0, 0] = True
        Q = rng.random((n, a)) * mask * rng.uniform(0.1, 1.8, (n, 1))
        if case == 1:
            Q[0] = 0
        arrays = dict(H_train=H, Q_train=Q, mask_train=mask, W0=W)
        source = hashlib.sha256(
            H.tobytes() + Q.tobytes() + mask.tobytes() + W.tobytes()
        ).hexdigest()
        inp = out / f"case{case}.bin"
        h.pack_input(inp, arrays, 1585101 + case, source)
        data = decode(inp)
        oracle = Oracle(data)
        gradient = oracle.full([oracle.probability(i) for i in range(n)])
        eps = 1e-6
        finite = np.zeros_like(W)
        for index in np.ndindex(W.shape):
            plus = W.copy()
            minus = W.copy()
            plus[index] += eps
            minus[index] -= eps
            finite[index] = (h.loss(H, Q, mask, plus) - h.loss(H, Q, mask, minus)) / (
                2 * eps
            )
        error = float(np.max(np.abs(finite - gradient)))
        assert error < 2e-9
        gradient_errors.append(error)
        first_weights = {}
        for arm in h.read(h.CONTRACT)["arms"]:
            prefix = out / f"case{case}_{arm}"
            cmd = [str(h.BINARY), str(inp), arm, "36", "0", str(prefix)]
            result = subprocess.run(cmd, capture_output=True, text=True)
            assert result.returncode == 0, (cmd, result.stdout, result.stderr)
            trace = read_trace(str(prefix) + ".trace.jsonl")
            item = replay(inp, arm, [trace], [(36, str(prefix) + ".weights.bin")])
            item["case"] = case
            cases.append(item)
            summary = h.read(str(prefix) + ".summary.json")
            assert (
                summary["max_reuse_unselected_forward_calls"]
                == summary["max_fused_selected_calls"]
                == 0
            )
            if arm in ["cv_fixed1", "cv_adaptive1", "cv_damped1", "fullbatch"]:
                pp = out / f"first{case}_{arm}"
                single = subprocess.run(
                    [str(h.BINARY), str(inp), arm, "1", "0", str(pp)],
                    capture_output=True,
                    text=True,
                )
                assert single.returncode == 0
                first_weights[arm] = h.sha(str(pp) + ".weights.bin")
        assert len(set(first_weights.values())) == 1, (
            "fused first step differs from full gradient"
        )
    # A deliberately stale current-gradient substitution fails the mean identity.
    p0 = np.array([0.2, 0.8])
    pt = np.array([0.7, 0.3])
    target = np.array([0.4, 0.6])
    mass = target.sum()
    stale = mass * p0 - target
    current = mass * pt - target
    rejected = float(np.linalg.norm(stale - current))
    assert rejected > 0.5
    # Parser refusal for a changed declared shape demonstrates a real consumer failure.
    original = (out / "case0.bin").read_bytes()
    bad = bytearray(original)
    bad[8:16] = struct.pack("<Q", 99)
    badpath = out / "invalid_shape.bin"
    badpath.write_bytes(bad)
    failure = subprocess.run(
        [str(h.BINARY), str(badpath), "uniform1", "1", "0", str(out / "rejected")],
        capture_output=True,
        text=True,
    )
    assert failure.returncode != 0 and "input length mismatch" in failure.stderr
    value = dict(
        schema="origin158_native_head_controls/v1",
        status="implementation_verified",
        source_sha256=h.sha(__file__),
        driver_sha256=h.sha(h.__file__),
        binary=h.identity(h.BINARY),
        finite_difference_max_error=max(gradient_errors),
        cases=cases,
        complete_trajectories=len(cases),
        fused_first_step_exact_bytes_cases=8,
        wrong_stale_gradient_rejected_residual=rejected,
        malformed_input_refused=dict(
            returncode=failure.returncode, stderr=failure.stderr
        ),
        max_weight_error=max(x["max_weight_error"] for x in cases),
        scope="synthetic implementation controls; no campaign performance or playing strength credit",
        verification_cpu_seconds=time.process_time() - c0,
        verification_child_cpu_seconds=h.children_cpu() - child0,
        verification_allin_cpu_seconds=time.process_time()
        - c0
        + h.children_cpu()
        - child0,
        verification_wall_seconds=time.perf_counter() - w0,
    )
    h.write(receipt, value)
    print(
        "HEAD_CONTROLS158",
        json.dumps(
            {
                k: value[k]
                for k in [
                    "status",
                    "complete_trajectories",
                    "max_weight_error",
                    "finite_difference_max_error",
                ]
            }
        ),
        flush=True,
    )


def audit_campaign():
    h.verify_plan()
    destination = h.D / "HEAD_REPLAY158.json"
    assert not destination.exists()
    c0, w0 = time.process_time(), time.perf_counter()
    inputs = h.read(h.OUT / "INPUTS158.json")["inputs"]
    groups = {}
    for mode in ["fixed", "cpu"]:
        for ref in h.read(h.OUT / (mode.upper() + "_TIMING158.json"))["invocations"]:
            assert h.sha(ref["path"]) == ref["sha256"]
            r = h.read(ref["path"])
            key = (r["cell"]["input_key"], r["cell"]["arm"])
            groups.setdefault(key, []).append(r)
    lookup = {i["key"]: i for i in inputs}
    results = []
    for index, ((key, arm), records) in enumerate(sorted(groups.items())):
        item = lookup[key]
        assert h.sha(item["binary_input"]["path"]) == item["binary_input"]["sha256"]
        traces = []
        endpoints = []
        for r in records:
            assert h.sha(r["trace"]["path"]) == r["trace"]["sha256"]
            assert h.sha(r["weights"]["path"]) == r["weights"]["sha256"]
            traces.append(read_trace(r["trace"]["path"]))
            endpoints.append((r["native"]["updates"], r["weights"]["path"]))
        result = replay(item["binary_input"]["path"], arm, traces, endpoints)
        result["input_key"] = key
        results.append(result)
        if (index + 1) % 23 == 0:
            print("HEAD_REPLAY_PROGRESS158", index + 1, len(groups), flush=True)
    value = dict(
        schema="origin158_campaign_trace_replay/v1",
        status="implementation_verified",
        source_sha256=h.sha(__file__),
        plan=h.identity(h.PLAN),
        input_manifest=h.identity(h.OUT / "INPUTS158.json"),
        fixed_timing=h.identity(h.OUT / "FIXED_TIMING158.json"),
        cpu_timing=h.identity(h.OUT / "CPU_TIMING158.json"),
        groups=len(results),
        invocation_endpoints=sum(r["compared_endpoints"] for r in results),
        unique_prefix_steps=sum(r["steps"] for r in results),
        results=results,
        max_weight_error=max(r["max_weight_error"] for r in results),
        max_gradient2_error=max(r["max_gradient2_error"] for r in results),
        max_variance_error=max(r["max_variance_error"] for r in results),
        max_envelope_error=max(r["max_envelope_error"] for r in results),
        verification_cpu_seconds=time.process_time() - c0,
        verification_wall_seconds=time.perf_counter() - w0,
        cost_scope="independent replay after timing; not charged inside native algorithm comparison",
    )
    h.write(destination, value)
    print(
        "HEAD_REPLAY158",
        json.dumps(
            {
                k: value[k]
                for k in [
                    "status",
                    "groups",
                    "invocation_endpoints",
                    "max_weight_error",
                ]
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    if sys.argv[1] == "controls":
        controls()
    elif sys.argv[1] == "campaign":
        audit_campaign()
    else:
        raise ValueError(sys.argv[1])
