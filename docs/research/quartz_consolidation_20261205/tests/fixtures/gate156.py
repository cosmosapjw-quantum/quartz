#!/usr/bin/env python3
"""Actual causal paid-pair acquisition and three frozen113-parameter gates."""

from pathlib import Path
import argparse, collections, hashlib, json, math, statistics, time, traceback
from common156 import D, RUN, read, write, sha
import research156 as R

OUT = RUN / "gate156"
CONTEXTS = ("cold", "repeat_root", "forward_descendant", "trained_epoch", "repeat8")


def artifact(w1, b1, w2, b2, metadata=None, trace=False):
    a = {
        "schema": "quartz_gate156_paircorr14x7_v1"
        if trace
        else "quartz_gate155_tanh12x8_v1",
        "feature_schema": "quartz_memory_header156_paircorr_v1"
        if trace
        else "quartz_memory_header155_v1",
        "input_dimension": 14 if trace else 12,
        "hidden_dimension": 7 if trace else 8,
        "trainable_parameters": 113,
        "w1": w1,
        "b1": b1,
        "w2": w2,
        "b2": b2,
        "output_units": "milliseconds",
        "routing_threshold_ms": 0,
        "revival_period": 16,
        "revival_phase": 0,
        "metadata": metadata or {},
    }
    if trace:
        a.update(
            base_feature_schema="quartz_memory_header155_v1",
            trace_pairs=[[4, 5], [7, 9]],
            trace_decays=[0.5, 0.9],
            trace_normalization="softsign_x_over_1_plus_abs_x",
            trace_update_clock="successful_active_trace_query",
            trace_input_lag=1,
        )
    return a


def fixture(trace=False):
    p = OUT / ("FIXTURE_TRACE156.json" if trace else "FIXTURE156.json")
    dim, h = (14, 7) if trace else (12, 8)
    v = artifact(
        [[0.0] * dim for _ in range(h)],
        [0.0] * h,
        [0.0] * h,
        0.0,
        {"purpose": "explicit forced-acquisition fixture, not trained model"},
        trace,
    )
    if p.exists():
        assert read(p) == v
    else:
        write(p, v)
    return p


def predict(a, x):
    assert len(x) == a["input_dimension"] and all(math.isfinite(v) for v in x)
    hidden = [
        math.tanh(sum(w * y for w, y in zip(row, x)) + b)
        for row, b in zip(a["w1"], a["b1"])
    ]
    y = sum(w * h for w, h in zip(a["w2"], hidden)) + a["b2"]
    assert math.isfinite(y)
    return y


def routing_sensitivity(a, x):
    """Conditional input-radius certificate for this fixed exact-real gate.

    Tanh is1-Lipschitz. The constant below bounds score change for any
    feature perturbation with infinity norm at most delta. It is not a
    hardware rounding enclosure or learned prediction-error certificate.
    """
    score = predict(a, x)
    bound = sum(abs(v) * sum(abs(w) for w in row) for v, row in zip(a["w2"], a["w1"]))
    assert math.isfinite(bound) and bound >= 0
    return {
        "score_ms": score,
        "input_linf_lipschitz_ms": bound,
        "strict_raw_route_radius": abs(score) / bound if bound > 0 else None,
        "constant_gate": bound == 0,
        "revival_override_not_included": True,
    }


def acquisition_specs():
    out = []
    for li, lane in enumerate(R.lanes()):
        for ri, root in enumerate(R.roots(lane, "train")[:4]):
            for ci, context in enumerate(CONTEXTS):
                for ki, cap in enumerate((16, 32)):
                    for qi, resource in enumerate(("fixed_logical", "cpu")):
                        out.append(
                            {
                                "id": f"{lane}-{ri}-{context}-{cap}-{resource}",
                                "lane": lane,
                                "root_id": root["id"],
                                "root_index": ri,
                                "context": context,
                                "cap": cap,
                                "resource": resource,
                                "order": ["F", "M"]
                                if (li + ri + ci + ki + qi) % 2 == 0
                                else ["M", "F"],
                            }
                        )
    assert len(out) == 1840
    return out


def acquisition_one(spec):
    dest = OUT / "pairs" / f"{spec['id']}.json"
    context = {
        "binary_sha256": sha(R.BINARY),
        "driver_sha256": sha(__file__),
        "research_driver_sha256": sha(R.__file__),
        "panel_sha256": sha(R.OUT / "PANEL156.json"),
        "calibration_sha256": sha(R.BUDGET),
        "scoring_sha256": sha(D / "NUMERICS156.md"),
        "contract_sha256": sha(D / "EXECUTION_CONTRACT156.json"),
        "fixture_sha256": sha(fixture(True)),
    }
    if dest.exists():
        old = read(dest)
        assert (
            old["spec"] == spec
            and old["context"] == context
            and old["status"] == "completed"
        )
        for record in old["arms"].values():
            assert sha(RUN / record["log_path"]) == record["log_sha256"]
        return old
    root = R.roots(spec["lane"], "train")[spec["root_index"]]
    records = {}
    failure = None
    for label in spec["order"]:
        c0 = time.process_time_ns()
        w0 = time.perf_counter_ns()
        log = OUT / "logs" / f"{spec['id']}-{label}.jsonl"
        n = R.Native(log)
        final = None
        warm = []
        keys = None
        try:
            n.open(
                spec["lane"], root["history"], root["initial_options"], features=True
            )
            R.L.same_state(n.state, root["state"])
            warm_count = (
                0
                if spec["context"] == "cold"
                else (7 if spec["context"] == "repeat8" else 1)
            )
            sd = R.seed("gate-acquisition", spec["id"])
            for _ in range(warm_count):
                q = n.search(
                    "cpu_trace_memory156",
                    R.frozen_model(spec["lane"]),
                    spec["cap"],
                    sd,
                    resource=spec["resource"],
                    gate_path=fixture(True),
                )
                warm.append(
                    {
                        "evaluator_calls": q["evaluator_calls"],
                        "iterations": q["iterations"],
                        "operation_process_cpu_ns": q["operation_process_cpu_ns"],
                        "controller_query_index": q["controller156"][
                            "controller_query_index"
                        ],
                        "controller156": q["controller156"],
                    }
                )
            if spec["context"] == "forward_descendant":
                n.step(n.state["legal"][0]["move_id"], features=True)
            model = (
                R.epoch_model(spec["lane"])
                if spec["context"] == "trained_epoch"
                else R.frozen_model(spec["lane"])
            )
            keys = R.L.root_keys(n.state)
            final = n.search(
                "cpu_trace_bypass156" if label == "F" else "cpu_trace_memory156",
                model,
                spec["cap"],
                sd,
                resource=spec["resource"],
                gate_path=fixture(True),
            )
        except Exception as exc:
            failure = {
                "classification": "runtime_or_implementation",
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            }
        finally:
            life = n.close()
        records[label] = {
            "final_search": final,
            "warmups": warm,
            "state_keys": keys,
            "native_process": life,
            "client_cpu_ns": time.process_time_ns() - c0,
            "wall_ns": time.perf_counter_ns() - w0,
            "log_path": str(log.relative_to(RUN)),
            "log_sha256": sha(log),
        }
        records[label]["allin_cpu_ns"] = (
            life["cpu_ns"] + records[label]["client_cpu_ns"]
        )
        if failure or life["exit_code"] != 0:
            break
    result = {
        "schema": "origin156_causal_gate_pair/v1",
        "spec": spec,
        "context": context,
        "arms": records,
        "failure": failure,
        "status": "completed"
        if failure is None
        and len(records) == 2
        and all(x["native_process"]["exit_code"] == 0 for x in records.values())
        else "error",
    }
    if result["status"] == "completed":
        f, m = records["F"]["final_search"], records["M"]["final_search"]
        assert records["F"]["state_keys"] == records["M"]["state_keys"]
        assert (
            f["controller156"]["controller_query_index"]
            == m["controller156"]["controller_query_index"]
        )
        terminal = f["stop_reason"] == "native_terminal"
        assert terminal == (m["stop_reason"] == "native_terminal")
        result["active_training_row"] = not terminal
        result["full_pair_cpu_difference_ms"] = (
            records["F"]["allin_cpu_ns"] - records["M"]["allin_cpu_ns"]
        ) / 1e6
        if terminal:
            assert (
                f["controller156"]["memory_admit"] is None
                and m["controller156"]["memory_admit"] is None
            )
            result.update(
                features=None,
                memory_arm_features=None,
                target_ms=None,
                feature_max_abs_pair_difference=None,
                exclusion_reason="terminal_no_admission",
                terminal_operation_cpu_difference_ms=(
                    f["operation_process_cpu_ns"] - m["operation_process_cpu_ns"]
                )
                / 1e6,
            )
        else:
            x = f["controller156"]["feature_vector_used"]
            xm = m["controller156"]["feature_vector_used"]
            assert len(x) == len(xm) == 14
            if spec["resource"] == "fixed_logical":
                assert (
                    f["policy"] == m["policy"]
                    and f["chosen"] == m["chosen"]
                    and f["root_value"] == m["root_value"]
                )
            result.update(
                features=x,
                memory_arm_features=xm,
                feature_max_abs_pair_difference=max(abs(a - b) for a, b in zip(x, xm)),
                target_ms=(
                    f["operation_process_cpu_ns"] - m["operation_process_cpu_ns"]
                )
                / 1e6,
                full_pair_cpu_difference_ms=(
                    records["F"]["allin_cpu_ns"] - records["M"]["allin_cpu_ns"]
                )
                / 1e6,
                target_scope="final native operation only; includes paid header/gate, excludes subsequent JSON and process lifecycle",
                counterfactual_identity="matched logical instructions and state keys; hardware and timing-trace identity not asserted",
            )
    write(dest, result)
    assert result["status"] == "completed", (spec, failure, records)
    return result


def acquire():
    fixture(True)
    specs = acquisition_specs()
    entries = {}
    start = time.perf_counter_ns()
    c0 = time.process_time_ns()
    for i, s in enumerate(specs):
        x = acquisition_one(s)
        p = OUT / "pairs" / f"{s['id']}.json"
        entries[s["id"]] = {"path": str(p.relative_to(RUN)), "sha256": sha(p)}
        if (i + 1) % 64 == 0:
            print("GATE156_ACQUISITION", i + 1, len(specs), flush=True)
    result = {
        "schema": "origin156_gate_acquisitions/v1",
        "pairs": entries,
        "pair_count": len(entries),
        "binary_sha256": sha(R.BINARY),
        "panel_sha256": sha(R.OUT / "PANEL156.json"),
        "calibration_sha256": sha(R.BUDGET),
        "driver_sha256": sha(__file__),
        "research_driver_sha256": sha(R.__file__),
        "scoring_sha256": sha(D / "NUMERICS156.md"),
        "contract_sha256": sha(D / "EXECUTION_CONTRACT156.json"),
        "coordinator_cpu_ns": time.process_time_ns() - c0,
        "wall_ns": time.perf_counter_ns() - start,
        "composite_cost_warning": "coordinator CPU includes acquisition client CPU, so do not sum it again with allin pair totals",
    }
    p = OUT / "ACQUISITIONS156.json"
    if p.exists():
        old = read(p)
        assert all(
            old[k] == result[k]
            for k in result
            if k not in ("coordinator_cpu_ns", "wall_ns")
        )
    else:
        write(p, result)
    print("GATE156_ACQUIRED", len(entries), sha(p), flush=True)


def train():
    import torch, numpy as np

    R.L.torch_runtime()
    torch.set_default_dtype(torch.float32)
    acquisition = read(OUT / "ACQUISITIONS156.json")
    assert acquisition["pair_count"] == 1840
    assert acquisition["driver_sha256"] == sha(__file__) and acquisition[
        "research_driver_sha256"
    ] == sha(R.__file__)
    assert acquisition["binary_sha256"] == sha(R.BINARY) and acquisition[
        "panel_sha256"
    ] == sha(R.OUT / "PANEL156.json")
    assert acquisition["calibration_sha256"] == sha(R.BUDGET) and acquisition[
        "contract_sha256"
    ] == sha(D / "EXECUTION_CONTRACT156.json")
    planned_rows = []
    for entry in acquisition["pairs"].values():
        p = RUN / entry["path"]
        assert sha(p) == entry["sha256"]
        planned_rows.append(read(p))
    rows = [q for q in planned_rows if q["active_training_row"]]
    assert rows and {R.family(q["spec"]["lane"]) for q in rows} == set(R.FAMILIES)
    x = torch.tensor([q["features"] for q in rows], dtype=torch.float64)
    y = torch.tensor([q["target_ms"] for q in rows], dtype=torch.float64)
    assert bool(torch.isfinite(x).all()) and bool(torch.isfinite(y).all())
    fam = [R.family(q["spec"]["lane"]) for q in rows]
    counts = collections.Counter(fam)
    weights = torch.tensor(
        [1.0 / (len(R.FAMILIES) * counts[f]) for f in fam], dtype=torch.float64
    )
    scale = max(float(torch.sqrt((weights * y.square()).sum())), 1e-15)
    if not bool(y.any()):
        scale = 1.0
    results = {}
    for label in ("G", "T", "B"):
        dest = (
            OUT
            / ({"G": "GATE156.json", "T": "TRACE156.json", "B": "BLIND156.json"}[label])
        )
        receipt = OUT / (label + ".fit.json")
        if dest.exists() or receipt.exists():
            assert dest.exists() and receipt.exists()
            r = read(receipt)
            assert (
                r["artifact_sha256"] == sha(dest)
                and r["acquisitions_sha256"] == sha(OUT / "ACQUISITIONS156.json")
                and r["source_sha256"] == sha(__file__)
            )
            results[label] = r
            continue
        c0 = time.process_time_ns()
        w0 = time.perf_counter_ns()
        torch.manual_seed(1560501)
        dim, h = (12, 8) if label == "G" else (14, 7)
        net = torch.nn.Sequential(
            torch.nn.Linear(dim, h, dtype=torch.float64),
            torch.nn.Tanh(),
            torch.nn.Linear(h, 1, dtype=torch.float64),
        )
        initial = {k: v.detach().clone() for k, v in net.state_dict().items()}
        optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
        xx = x[:, :12].clone() if label == "G" else x.clone()
        if label == "B":
            xx[:, -2:] = 0
        curve = []
        gradients = {name: [] for name, _ in net.named_parameters()}
        for step in range(512):
            optimizer.zero_grad(set_to_none=True)
            prediction = net(xx).flatten()
            loss = (weights * (prediction - y / scale).square()).sum()
            assert bool(torch.isfinite(loss))
            loss.backward()
            assert all(
                p.grad is not None and bool(torch.isfinite(p.grad).all())
                for p in net.parameters()
            )
            grad = math.sqrt(
                sum(float(p.grad.square().sum()) for p in net.parameters())
            )
            for name, p in net.named_parameters():
                gradients[name].append(p.grad.detach().numpy().copy())
            optimizer.step()
            curve.append(
                {
                    "step": step + 1,
                    "normalized_equal_family_mse": float(loss.detach()),
                    "gradient_l2": grad,
                }
            )
        a = artifact(
            net[0].weight.detach().tolist(),
            net[0].bias.detach().tolist(),
            (net[2].weight.detach()[0] * scale).tolist(),
            float(net[2].bias.detach()[0] * scale),
            {
                "arm": label,
                "seed": 1560501,
                "updates": 512,
                "acquisitions_sha256": sha(OUT / "ACQUISITIONS156.json"),
                "target_rms_ms": scale,
                "source_sha256": sha(__file__),
            },
            trace=label != "G",
        )
        predicted = [predict(a, row.tolist()) for row in xx]
        target = (net(xx).detach().flatten() * scale).tolist()
        errors = [abs(u - v) for u, v in zip(predicted, target)]
        assert all(e <= 1e-10 + 1e-10 * abs(v) for e, v in zip(errors, target))
        archive = OUT / (label + ".gradients.npz")
        arrays = {name: np.stack(values) for name, values in gradients.items()}
        np.savez_compressed(archive, **arrays)
        with np.load(archive, allow_pickle=False) as saved:
            assert set(saved.files) == set(arrays)
            for name, v in arrays.items():
                assert (
                    saved[name].dtype == v.dtype
                    and saved[name].shape == v.shape
                    and saved[name].tobytes() == v.tobytes()
                )
        write(dest, a)
        changed = sum(int((net.state_dict()[k] != v).sum()) for k, v in initial.items())
        assert changed > 0
        r = {
            "schema": "origin156_gate_fit/v1",
            "status": "completed",
            "arm": label,
            "updates": 512,
            "parameters": 113,
            "optimizer": "Adam",
            "lr": 0.01,
            "seed": 1560501,
            "artifact_sha256": sha(dest),
            "acquisitions_sha256": sha(OUT / "ACQUISITIONS156.json"),
            "source_sha256": sha(__file__),
            "rows": len(rows),
            "planned_pairs": len(planned_rows),
            "terminal_no_admission_pairs": len(planned_rows) - len(rows),
            "family_counts": dict(counts),
            "dtype": "float64",
            "target_rms_ms": scale,
            "target_clipping": False,
            "gradient_archive": {
                "path": str(archive.relative_to(RUN)),
                "sha256": sha(archive),
                "provenance": "original backward tensors captured before optimizer mutation",
                "tensors": {
                    k: {
                        "shape": list(v.shape),
                        "dtype": str(v.dtype),
                        "raw_sha256": hashlib.sha256(v.tobytes()).hexdigest(),
                    }
                    for k, v in arrays.items()
                },
            },
            "curve": curve,
            "changed_parameters": changed,
            "direct_torch_max_abs_error_ms": max(errors),
            "native_parity": "pending driver smoke",
            "train_cpu_ns": time.process_time_ns() - c0,
            "train_wall_ns": time.perf_counter_ns() - w0,
            "training_mse_ms2": float(
                (
                    weights
                    * (torch.tensor(predicted, dtype=torch.float64) - y).square()
                ).sum()
            ),
            "predicted_positive_fraction": sum(v > 0 for v in predicted)
            / len(predicted),
        }
        write(receipt, r)
        results[label] = r
        print("GATE156_FIT", label, len(rows), r["training_mse_ms2"], flush=True)
    write(
        D / "GATE_TRAINING156.json",
        {
            "schema": "origin156_gate_training_summary/v1",
            "actual_fits": 3,
            "actual_updates": 1536,
            "planned_pairs": len(planned_rows),
            "active_pairs": len(rows),
            "terminal_no_admission_pairs": len(planned_rows) - len(rows),
            "acquisitions_sha256": sha(OUT / "ACQUISITIONS156.json"),
            "models": results,
            "pair_header_max_abs_difference": max(
                q["feature_max_abs_pair_difference"] for q in rows
            ),
            "causal_scope": "paid temporal-bypass pre-query features and lagged coactivation only; final operation CPU target; full acquisition cost preserved",
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("fixture", "acquire", "train"))
    a = p.parse_args()
    {"fixture": fixture, "acquire": acquire, "train": train}[a.stage]()
