"""Independent wire/header/f64 gate parity fixture; no learned/scientific model."""

from pathlib import Path
import hashlib, json, math, struct, subprocess, sys, time
import torch

R = Path("/home/cosmosapjw/quantum/research/quartz_origin155_causal_memory_20261205")
D = R / "docs/research/quartz_origin155_causal_memory_20261205"
RUN = R.parent / "quartz_origin155_causal_memory_run_20261205"
OUT = RUN / "native155_verification/parity"
OUT.mkdir(parents=True, exist_ok=False)
torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, v):
    p.write_text(json.dumps(v, sort_keys=True, indent=2, allow_nan=False) + "\n")


actions = 9
model = OUT / "uniform_fixture.bin"
model.write_bytes(
    b"QZ139MLP"
    + struct.pack("<III", 256, 32, actions)
    + struct.pack("<f", 0.0) * (8257 + 33 * actions)
)
gate = {
    "schema": "quartz_gate155_tanh12x8_v1",
    "feature_schema": "quartz_memory_header155_v1",
    "input_dimension": 12,
    "hidden_dimension": 8,
    "trainable_parameters": 113,
    "w1": [[(((i + 3) * (j + 5)) % 19 - 9) / 23 for j in range(12)] for i in range(8)],
    "b1": [(i - 3) / 17 for i in range(8)],
    "w2": [(i - 4) / 13 for i in range(8)],
    "b2": -0.125,
    "output_units": "milliseconds",
    "routing_threshold_ms": 0,
    "revival_period": 16,
    "revival_phase": 0,
    "metadata": {"fixture": "fixed arithmetic pattern; zero training updates"},
}
gatepath = OUT / "pattern_gate.json"
save(gatepath, gate)
requests = [{"cmd": "capabilities"}, {"cmd": "open", "lane": "tictactoe"}]
for arm in [
    "cpu_fresh155",
    "cpu_gate_memory155",
    "cpu_gate155",
    "cpu_blind155",
    "cpu_gate_bypass155",
    "cpu_memory155",
]:
    requests.append(
        {
            "cmd": "search",
            "session_id": 1,
            "state_version": 0,
            "arm": arm,
            "model_path": str(model),
            "gate_path": str(gatepath),
            "iters": 4096,
            "logical_limit": 16,
            "cpu_budget_ns": 10**12,
            "seed": 155333,
            "include_root_action_scores": True,
        }
    )
requests.extend(
    [
        {"cmd": "open", "lane": "tictactoe", "history": [0, 3, 1, 4, 2]},
        {
            "cmd": "search",
            "session_id": 2,
            "state_version": 5,
            "arm": "cpu_gate155",
            "model_path": "/missing155",
            "gate_path": "/missing155",
            "iters": 4096,
            "logical_limit": 16,
            "cpu_budget_ns": 1,
        },
        {"cmd": "close", "session_id": 1},
        {"cmd": "close", "session_id": 2},
    ]
)
started = time.perf_counter()
command = [str(RUN / "mcts_demo155"), "--state152"]
p = subprocess.run(
    command,
    input="".join(json.dumps(x) + "\n" for x in requests),
    text=True,
    capture_output=True,
    timeout=60,
)
(OUT / "stdout.jsonl").write_text(p.stdout)
(OUT / "stderr.txt").write_text(p.stderr)
rows = [json.loads(x) for x in p.stdout.splitlines()]
assert p.returncode == 0 and len(rows) == len(requests) and all(x["ok"] for x in rows)
assert len(rows[0]["lanes"]) == 23
maxfeature = maxpython = maxtorch = 0.0
checks = []
for req, response in zip(requests, rows):
    if req["cmd"] != "search":
        continue
    s = response["search"]
    c = s["controller155"]
    if c["controller_applicable"]:
        h = c["raw_header"]
        expected = [
            math.log2(h["n_actions"]) / 12,
            math.log2(h["logical_limit"]) / 13,
            math.log2(h["physical_cap"]) / 12,
            math.log1p(h["cpu_budget_ns"] / 1e6) / 20,
            float(h["root_key_candidate"]),
            h["eligible_prefix_records"] / max(1, h["restore_limit"]),
            h["eligible_payload_bytes"] / max(1, h["max_store_bytes"]),
            h["current_origin_epoch_records"] / max(1, h["resident_records"]),
            h["resident_records"] / max(1, h["max_expanded_records"]),
            math.log1p(h["historical_root_forward_cpu_ns"] / 1000) / 16,
            h["mean_eligible_fast_ns"] / 1e6,
            h["mean_eligible_slow_ns"] / 1e6,
        ]
        expected = [max(-16.0, min(16.0, x)) for x in expected]
        maxfeature = max(
            maxfeature,
            max(
                abs(x - y)
                for x, y in zip(expected, c["feature_vector_before_blinding"])
            ),
        )
        if req["arm"] == "cpu_blind155":
            expected[4:] = [0.0] * 8
        assert all(
            abs(x - y) <= 1e-12 for x, y in zip(expected, c["feature_vector_used"])
        )
        hidden = [
            math.tanh(sum(x * w for x, w in zip(expected, wrow)) + bias)
            for wrow, bias in zip(gate["w1"], gate["b1"])
        ]
        py = sum(x * w for x, w in zip(hidden, gate["w2"])) + gate["b2"]
        x = torch.tensor(expected, dtype=torch.float64)
        w1 = torch.tensor(gate["w1"], dtype=torch.float64)
        b1 = torch.tensor(gate["b1"], dtype=torch.float64)
        w2 = torch.tensor(gate["w2"], dtype=torch.float64)
        tv = float(torch.dot(torch.tanh(w1 @ x + b1), w2) + gate["b2"])
        native = c["learned_score_ms"]
        maxpython = max(maxpython, abs(native - py))
        maxtorch = max(maxtorch, abs(native - tv))
        assert abs(native - py) <= 1e-10 + 1e-10 * abs(py) and abs(
            native - tv
        ) <= 1e-10 + 1e-10 * abs(tv)
        assert c["learned_memory_admit"] == (native > 0)
        checks.append(
            {
                "arm": req["arm"],
                "native_score_ms": native,
                "python_score_ms": py,
                "torch_score_ms": tv,
                "header": h,
                "feature_used": expected,
            }
        )
    else:
        assert (
            c["raw_header"] is None
            and c["feature_vector_used"] is None
            and c["gate_artifact_bytes"] == 0
        )
    if response["terminal"]:
        assert (
            s["n_actions"] == actions
            and c["memory_admit"] is None
            and s["evaluator_calls"] == 0
        )
out = {
    "schema": "origin155_native_parity/v1",
    "status": "implementation_verified",
    "command": command,
    "exit_code": p.returncode,
    "binary_sha256": sha(RUN / "mcts_demo155"),
    "script_sha256": sha(__file__),
    "model_sha256": sha(model),
    "gate_sha256": sha(gatepath),
    "torch_version": torch.__version__,
    "python_version": sys.version,
    "max_header_feature_abs_error": maxfeature,
    "max_python_native_gate_abs_error_ms": maxpython,
    "max_torch_native_gate_abs_error_ms": maxtorch,
    "gate_tolerance_abs": 1e-10,
    "gate_tolerance_relative": 1e-10,
    "paid_rows": len(checks),
    "native_search_queries": 7,
    "scientific_searches": 0,
    "training_updates": 0,
    "actual_fixture_checks": checks,
    "requests": requests,
    "stdout_sha256": sha(OUT / "stdout.jsonl"),
    "stderr_sha256": sha(OUT / "stderr.txt"),
    "wall_s": time.perf_counter() - started,
}
save(D / "NATIVE_PARITY155.json", out)
print(
    json.dumps(
        {k: v for k, v in out.items() if k not in ["requests", "actual_fixture_checks"]}
    ),
    flush=True,
)
