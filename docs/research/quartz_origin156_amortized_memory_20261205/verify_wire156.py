"""Independent release-wire arithmetic and immutable-binding acceptance check.

Run on the authorized native host after the final release build. All outputs and
synthetic fixtures are confined to OPS/native/wire156. No repository edits.
"""

from pathlib import Path
import hashlib
import json
import math
import os
import struct
import subprocess
import time

ROOT = Path(
    "/home/cosmosapjw/quantum/research/quartz_origin156_amortized_memory_20261205"
)
OPS = Path(
    "/home/cosmosapjw/quantum/research/quartz_origin156_operations_20261205/native"
)
BINARY = OPS / "mcts_demo156"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fnv(data):
    value = 0xCBF29CE484222325
    for byte in data:
        value = ((value ^ byte) * 0x100000001B3) & ((1 << 64) - 1)
    return f"{value:016x}"


def gate(hidden, features):
    temporal = features == 14
    output = dict(
        schema="quartz_gate156_paircorr14x7_v1"
        if temporal
        else "quartz_gate155_tanh12x8_v1",
        feature_schema="quartz_memory_header156_paircorr_v1"
        if temporal
        else "quartz_memory_header155_v1",
        input_dimension=features,
        hidden_dimension=hidden,
        trainable_parameters=113,
        w1=[
            [(i - 3) * 0.013 + (j - 5) * 0.009 for j in range(features)]
            for i in range(hidden)
        ],
        b1=[(i - 3) * 0.017 for i in range(hidden)],
        w2=[(-1 if i % 2 else 1) * (i + 1) / 32 for i in range(hidden)],
        b2=-0.003,
        output_units="milliseconds",
        routing_threshold_ms=0.0,
        revival_period=16,
        revival_phase=0,
    )
    if temporal:
        output.update(
            base_feature_schema="quartz_memory_header155_v1",
            trace_pairs=[[4, 5], [7, 9]],
            trace_decays=[0.5, 0.9],
            trace_normalization="softsign_x_over_1_plus_abs_x",
            trace_update_clock="successful_active_trace_query",
            trace_input_lag=1,
        )
    return output


def prediction(parameters, features):
    value = parameters["b2"]
    for w1, b1, w2 in zip(parameters["w1"], parameters["b1"], parameters["w2"]):
        hidden = b1
        for weight, x in zip(w1, features):
            hidden += weight * x
        value += w2 * math.tanh(hidden)
    return value


def header_features(r):
    values = [
        math.log2(r["n_actions"]) / 12,
        math.log2(r["logical_limit"]) / 13,
        math.log2(r["physical_cap"]) / 12,
        math.log1p(r["cpu_budget_ns"] / 1e6) / 20,
        float(r["root_key_candidate"]),
        r["eligible_prefix_records"] / max(r["restore_limit"], 1),
        r["eligible_payload_bytes"] / max(r["max_store_bytes"], 1),
        r["current_origin_epoch_records"] / max(r["resident_records"], 1),
        r["resident_records"] / max(r["max_expanded_records"], 1),
        math.log1p(r["historical_root_forward_cpu_ns"] / 1000) / 16,
        r["mean_eligible_fast_ns"] / 1e6,
        r["mean_eligible_slow_ns"] / 1e6,
    ]
    return [min(16.0, max(-16.0, value)) for value in values]


def main():
    destination = OPS / "wire156"
    destination.mkdir(exist_ok=False)
    model_path = destination / "nonzero_model.bin"
    count = 8257 + 33 * 9
    weights = [((i * 7) % 19 - 9) * 0.005 for i in range(count)]
    model = (
        b"QZ139MLP"
        + struct.pack("<III", 256, 32, 9)
        + struct.pack("<" + "f" * count, *weights)
    )
    model_path.write_bytes(model)
    static, temporal = gate(8, 12), gate(7, 14)
    static_path, temporal_path = (
        destination / "static155.json",
        destination / "trace156.json",
    )
    static_path.write_text(json.dumps(static, allow_nan=False) + "\n")
    temporal_path.write_text(json.dumps(temporal, allow_nan=False) + "\n")
    inputs = {str(p): sha(p) for p in (model_path, static_path, temporal_path, BINARY)}
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", RAYON_NUM_THREADS="1")
    start = time.perf_counter()
    process = subprocess.Popen(
        [str(BINARY), "--state152"],
        cwd=ROOT,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    stream, checks, errors = [], [], []
    max_feature_error = max_score_error = max_trace_error = 0.0

    def ask(request, success=True):
        process.stdin.write(json.dumps(request, allow_nan=False) + "\n")
        process.stdin.flush()
        raw = process.stdout.readline()
        response = json.loads(raw)
        stream.append(dict(request=request, response=response))
        assert response["ok"] is success, response
        return response

    def bind(sid, version, path):
        return ask(
            dict(
                cmd="bind156",
                session_id=sid,
                state_version=version,
                scope="model_gate",
                model_path=str(model_path),
                gate_path=str(path),
            )
        )

    def query(sid, version, arm, binding):
        return ask(
            dict(
                cmd="search",
                session_id=sid,
                state_version=version,
                arm=arm,
                binding_id=binding,
                iters=4096,
                logical_limit=8,
                cpu_budget_ns=10**12,
                seed=156987,
                include_root_action_scores=True,
            )
        )

    def audit(response, parameters):
        nonlocal max_feature_error, max_score_error, max_trace_error
        s = response["search"]
        c = s["controller156"]
        assert s["model_load_policy"] == "bound_immutable_snapshot156"
        assert (
            s["model_load_cpu_ns"]
            == s["model_load_wall_ns"]
            == c["gate_artifact_load_cpu_ns"]
            == 0
        )
        assert s["model_digest"] == fnv(model)
        assert (
            c["raw_header"]["resident_mutation"] is False
            and c["raw_header"]["evaluator_calls"] == 0
        )
        base = header_features(c["raw_header"])
        for a, b in zip(base, c["feature_vector_before_blinding"][:12]):
            max_feature_error = max(max_feature_error, abs(a - b))
            assert abs(a - b) < 2e-12
        value = prediction(parameters, c["feature_vector_used"])
        max_score_error = max(max_score_error, abs(value - c["learned_score_ms"]))
        assert abs(value - c["learned_score_ms"]) < 2e-12
        assert c["revival_due"] == (c["controller_query_index"] % 16 == 0)
        if c["routing_override"] == "forced_memory":
            assert c["memory_admit"] is True and c["revival_selected"] is False
        elif c["routing_override"] == "forced_fresh":
            assert c["memory_admit"] is False and c["revival_selected"] is False
        else:
            assert c["memory_admit"] == (c["learned_score_ms"] > 0 or c["revival_due"])
        if parameters["input_dimension"] == 14:
            assert c["feature_vector_before_blinding"][12:] == c["trace_before"]
            assert c["trace_updated"] is True
            assert c["trace_next_event_index"] == c["trace_event_index"] + 1
            for k, ((i, j), decay) in enumerate(zip(((4, 5), (7, 9)), (0.5, 0.9))):
                x = c["feature_vector_before_blinding"]
                product = (x[i] / (1 + abs(x[i]))) * (x[j] / (1 + abs(x[j])))
                value = decay * c["trace_before"][k] + (1 - decay) * product
                max_trace_error = max(max_trace_error, abs(value - c["trace_after"][k]))
                assert abs(value - c["trace_after"][k]) < 2e-15
            assert c["trace_after"] == c["trace_proposed"]
        else:
            assert c["trace_updated"] is False
        assert (
            s["memory"]["historical_visits_imported"]
            == s["memory"]["stale_evaluator_hits"]
            == 0
        )
        checks.append(
            dict(
                arm=s["arm"],
                ordinal=c["controller_query_index"],
                trace_event=c["trace_event_index"],
                score_ms=c["learned_score_ms"],
            )
        )

    try:
        capabilities = ask(dict(cmd="capabilities"))
        assert "bind156" in capabilities["commands"]
        sid = ask(dict(cmd="open", lane="tictactoe"))["session_id"]
        bound = bind(sid, 0, static_path)
        assert bound["binding_id"] == bound["binding156"]["binding_id"]
        assert bound["binding156"]["model_digest"] == fnv(model)
        assert bound["binding156"]["gate_artifact_digest"] == fnv(
            static_path.read_bytes()
        )
        assert (
            bound["binding156"]["bound_numeric_parameter_bytes"] == count * 4 + 113 * 8
        )
        first = query(sid, 0, "cpu_gate156", bound["binding_id"])
        audit(first, static)
        audit(query(sid, 0, "cpu_gate156", bound["binding_id"]), static)
        oldid = ask(dict(cmd="open", lane="tictactoe"))["session_id"]
        old = ask(
            dict(
                cmd="search",
                session_id=oldid,
                state_version=0,
                arm="cpu_fresh155",
                model_path=str(model_path),
                gate_path=str(static_path),
                iters=4096,
                logical_limit=8,
                cpu_budget_ns=10**12,
                seed=156987,
                include_root_action_scores=True,
            )
        )
        for name in ("chosen", "policy", "root_value", "root_action_scores"):
            assert first["search"][name] == old["search"][name], name
        ask(dict(cmd="close", session_id=oldid))
        rebound = bind(sid, 0, temporal_path)
        assert rebound["binding156"]["query_index156"] == 2
        assert rebound["binding156"]["trace_state"] == [0, 0]
        previous = [0.0, 0.0]
        for arm in (
            "cpu_trace_memory156",
            "cpu_trace_memory156",
            "cpu_trace156",
            "cpu_trace_blind156",
            "cpu_trace_bypass156",
        ):
            response = query(sid, 0, arm, rebound["binding_id"])
            audit(response, temporal)
            c = response["search"]["controller156"]
            assert c["trace_before"] == previous
            if arm == "cpu_trace_blind156":
                assert c["feature_vector_used"][12:] == [0, 0]
                assert any(v != 0 for v in c["trace_before"])
            previous = c["trace_after"]
        move = first["search"]["chosen"]["move_id"]
        stepped = ask(dict(cmd="step", session_id=sid, state_version=0, move_id=move))
        assert stepped["state_version"] == 1
        response = query(sid, 1, "cpu_trace156", rebound["binding_id"])
        audit(response, temporal)
        assert response["search"]["controller156"]["trace_before"] == previous
        model_path.rename(model_path.with_suffix(".bin.saved"))
        temporal_path.rename(temporal_path.with_suffix(".json.saved"))
        response = query(sid, 1, "cpu_trace156", rebound["binding_id"])
        audit(response, temporal)
        ask(
            dict(
                cmd="bind156",
                session_id=sid,
                state_version=1,
                scope="model_gate",
                model_path=str(model_path),
                gate_path=str(temporal_path),
            ),
            success=False,
        )
        after = query(sid, 1, "cpu_trace156", rebound["binding_id"])
        audit(after, temporal)
        assert after["search"]["controller156"]["controller_query_index"] == 9
        ask(dict(cmd="close", session_id=sid))
    except Exception as error:
        errors.append(dict(type=type(error).__name__, message=str(error)))
    finally:
        process.stdin.close()
        returncode = process.wait(timeout=30)
        stderr = process.stderr.read()
    result = dict(
        schema="origin156_native_wire_acceptance/v1",
        status="implementation_verified"
        if not errors and returncode == 0
        else "failed",
        binary_sha256=sha(BINARY),
        inputs_sha256=inputs,
        command=[str(BINARY), "--state152"],
        queries=checks,
        requests_and_responses=stream,
        returncode=returncode,
        stderr=stderr,
        errors=errors,
        max_feature_abs_error=max_feature_error,
        max_gate_score_abs_error=max_score_error,
        max_trace_abs_error=max_trace_error,
        wall_seconds=time.perf_counter() - start,
        nonzero_model_fresh155_parity=True if not errors else None,
        whole_cost_performance_claim=False,
    )
    output = OPS / "WIRE_ACCEPTANCE156.json"
    assert not output.exists()
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "status",
                    "returncode",
                    "errors",
                    "max_feature_abs_error",
                    "max_gate_score_abs_error",
                    "max_trace_abs_error",
                )
            }
        )
    )
    print(
        json.dumps(
            dict(output=str(output), sha256=sha(output), native_queries=len(checks))
        )
    )
    if errors or returncode != 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
