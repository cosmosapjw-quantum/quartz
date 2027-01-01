#!/usr/bin/env python3
"""Frozen154 paid query gate. Source fitting reads only historical153 data.

Deployment imports NumPy lazily inside the measured first decision; Torch is
training-only. Completed artifacts are immutable and published by directory rename.
"""

from __future__ import annotations
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import tempfile
import time
import traceback

FAMILIES = ("chess", "go", "gomoku", "connect4", "hex", "tictactoe")
LANE_FAMILY = {
    "chess": "chess",
    "chess960": "chess",
    "gravity_connect4": "connect4",
    "hex5": "hex",
    "tictactoe": "tictactoe",
    "rapfi15": "gomoku",
    **{f"go{n}_{rule}": "go" for n in (9, 13, 19) for rule in ("cn", "jp", "kr")},
    "go5_cn": "go",
    **{
        lane: "gomoku"
        for lane in (
            "gomoku7",
            "gomoku9",
            "gomoku15_free",
            "gomoku15_std",
            "gomoku15_omok",
            "gomoku15_renju",
            "gomoku15_caro",
        )
    },
}
CONTEXTS = ("forward_descendant", "repeat8", "repeat_root", "trained_epoch")
TRAIN_CAPS, VALIDATION_CAPS = (16, 32), (64,)
SEED, UPDATES, LR = 1540501, 512, 0.01
ATOL, RTOL = 1e-5, 1e-5
SOURCE_HEAD = "e32108111b7ae665b57efe041fb937d45e7a0d47"
SOURCE_EXPECTED = {
    "PLAN153.json": "48809c81fb749a841b5bce257f2ab0c09c2ebc4e22076e82c3addbeb75465a4f",
    "REPRO_PLAN153.json": "24eacc985de04980328a820b3c35482fc20834a7ec3d8c7c1cf94d9684f2236b",
    "REPRO_RESULTS153.json": "719fd515f2335d5aab064f44be3f94689334ae594c5557f5fca711dd6e22b302",
    "REPRO_PAIRS153.json": "938a343f65f974ec17db0595dbc880b9308aa3895aee3f05bf239701ed839ee2",
}
FEATURE_SCHEMA = {
    "family_order": list(FAMILIES),
    "dimension": 8,
    "continuous": ["log2(actual_model_n_actions)/12", "log2(nominal_cap)/6"],
    "permitted_state_fields": ["lane", "n_actions"],
    "outcome_features": False,
}


class GateError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise GateError(message)


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    return sha_bytes(Path(path).read_bytes())


def json_bytes(value):
    return (
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()


def write_once(path, value):
    path = Path(path)
    data = json_bytes(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == data, f"immutable output differs: {path}")
    else:
        with path.open("xb") as f:
            f.write(data)
    return sha_bytes(data)


def default_paths():
    from common154 import D, RUN, PD, PRUN

    return Path(D), Path(RUN), Path(PD), Path(PRUN)


def positive_int(value, name):
    require(type(value) is int and value > 0, f"{name} must be a positive integer")
    return value


def family(lane):
    require(isinstance(lane, str) and lane in LANE_FAMILY, f"unknown154 lane: {lane!r}")
    return LANE_FAMILY[lane]


def family_features(fam, n_actions, nominal_cap):
    require(fam in FAMILIES, "unknown family")
    positive_int(n_actions, "n_actions")
    positive_int(nominal_cap, "nominal_cap")
    return [float(fam == f) for f in FAMILIES] + [
        math.log2(n_actions) / 12.0,
        math.log2(nominal_cap) / 6.0,
    ]


def feature_vector(state, nominal_cap, n_actions=None):
    # No current search, target, payoff, history summary or future result is read.
    lane = state["lane"]
    if n_actions is None:
        n_actions = state["n_actions"]
    elif "n_actions" in state:
        require(
            state["n_actions"] == n_actions,
            "explicit action dimension disagrees with native state",
        )
    return family_features(family(lane), n_actions, nominal_cap)


def equal_family_weights(rows):
    counts = Counter(r["family"] for r in rows)
    require(
        set(counts) == set(FAMILIES), "equal-family objective requires all six families"
    )
    return [1.0 / (len(FAMILIES) * counts[r["family"]]) for r in rows]


def collapse_windows(window_rows):
    groups = defaultdict(dict)
    for row in window_rows:
        key = (row["lane"], row["context"], row["cap"])
        rep = row["replication"]
        require(rep in (0, 1, 2), "unexpected timing replication")
        require(rep not in groups[key], "duplicate semantic cell/window")
        groups[key][rep] = row
    result = []
    for key, windows in sorted(groups.items()):
        require(
            set(windows) == {0, 1, 2}, "a semantic cell must have all three windows"
        )
        ordered = [windows[r] for r in (0, 1, 2)]
        first = ordered[0]
        for other in ordered[1:]:
            for field in ("lane", "family", "context", "cap", "n_actions", "n_queries"):
                require(first[field] == other[field], f"window changes {field}")
        ys = [x["saving_cpu_ns_per_query"] for x in ordered]
        target = math.fsum(ys) / 3.0
        require(math.isfinite(target), "nonfinite source target")
        result.append(
            {
                "semantic_id": "|".join(map(str, key)),
                "lane": key[0],
                "context": key[1],
                "cap": key[2],
                "family": first["family"],
                "n_actions": first["n_actions"],
                "n_queries": first["n_queries"],
                "features": family_features(
                    first["family"], first["n_actions"], first["cap"]
                ),
                "target_cpu_ns_per_query": target,
                "window_targets_cpu_ns": ys,
                "within_window_target_variance_cpu_ns2": math.fsum(
                    (y - target) ** 2 for y in ys
                )
                / 3.0,
                "split": "train" if key[2] in TRAIN_CAPS else "validation",
                "source_pairs": [
                    {"replication": x["replication"], "F": x["F"], "L": x["L"]}
                    for x in ordered
                ],
            }
        )
    return result


def extract_receipt(doc, raw_id, pair, arm, plan_sha, repro_sha, binary_sha):
    require(
        doc.get("schema") == "origin153_cost/v1", "unexpected historical cost schema"
    )
    require(
        doc.get("status") == "completed" and doc.get("failure") is None,
        "source cell is not completed",
    )
    require(
        doc.get("plan_sha256") == plan_sha and doc.get("binary_sha256") == binary_sha,
        "source plan/binary identity differs",
    )
    cell = doc["cell"]
    canonical = f"{pair['lane']}-{pair['context']}-{pair['cap']}-{arm}"
    rep = pair["replication"]
    expected_id = canonical if rep == 0 else f"rep{rep}--{canonical}"
    require(
        raw_id == expected_id and cell["id"] == raw_id, "raw ID/cell identity mismatch"
    )
    require(
        all(cell[k] == pair[k] for k in ("lane", "context", "cap"))
        and cell["arm"] == arm,
        "raw cell metadata differs from declared pair",
    )
    if rep:
        require(
            cell.get("canonical_id") == canonical
            and cell.get("measurement_replication") == rep
            and cell.get("replication_plan_sha256") == repro_sha,
            "replication provenance mismatch",
        )
    cpu = positive_int(doc["allin_cpu_ns"], "allin_cpu_ns")
    client = doc["client_cpu_ns"]
    native = doc["native_process"]
    require(
        type(client) is int
        and client >= 0
        and type(native["cpu_ns"]) is int
        and native["cpu_ns"] >= 0,
        "invalid CPU component",
    )
    require(
        native.get("exit_code") == 0 and native.get("unanswered_request") is None,
        "source native process failed or has an unanswered request",
    )
    require(
        cpu == client + native["cpu_ns"],
        "all-in CPU does not equal client plus native process CPU",
    )
    queries = doc["queries"]
    require(
        isinstance(queries, list)
        and len(queries) == (8 if pair["context"] == "repeat8" else 2),
        "source query count differs from its context",
    )
    projections = []
    for query in queries:
        require(
            query.get("arm") == {"F": "fresh153", "L": "lazy153"}[arm],
            "wrong native source arm",
        )
        require(query["requested_iters"] == pair["cap"], "source nominal cap mismatch")
        actions = positive_int(query["n_actions"], "source n_actions")
        model = query["client_model_identity"]
        require(model["n_actions"] == actions, "source model action dimension mismatch")
        projections.append(
            {
                "n_actions": actions,
                "requested_iters": query["requested_iters"],
                "seed": query["seed"],
                "model_sha256": model["sha256"],
                "model_native_digest": query["model_digest"],
            }
        )
    require(
        len({q["n_actions"] for q in projections}) == 1,
        "action dimension changes within source cell",
    )
    return {
        "raw_id": raw_id,
        "allin_cpu_ns": cpu,
        "client_cpu_ns": client,
        "native_process_cpu_ns": native["cpu_ns"],
        "native_exit_code": 0,
        "plan_sha256": plan_sha,
        "binary_sha256": binary_sha,
        "cell": cell,
        "n_queries": len(queries),
        "n_actions": projections[0]["n_actions"],
        "queries": projections,
    }


def load_source_dataset(source_docs, source_run):
    source_docs, source_run = Path(source_docs), Path(source_run)
    documents = {}
    document_bytes = {}
    for name, expected in SOURCE_EXPECTED.items():
        data = (source_docs / name).read_bytes()
        require(
            sha_bytes(data) == expected, f"historical document identity changed: {name}"
        )
        documents[name] = json.loads(data)
        document_bytes[name] = data
    plan = documents["PLAN153.json"]
    repplan = documents["REPRO_PLAN153.json"]
    summary = documents["REPRO_RESULTS153.json"]
    pairs = documents["REPRO_PAIRS153.json"]
    require(
        summary["status"] == "completed"
        and summary["replication_plan_sha256"] == SOURCE_EXPECTED["REPRO_PLAN153.json"],
        "historical reproduction is not complete/bound",
    )
    require(
        repplan["parent_plan_sha256"] == SOURCE_EXPECTED["PLAN153.json"],
        "historical plan chain mismatch",
    )
    require(
        set(plan["lanes"]) == set(LANE_FAMILY)
        and set(plan["cost_caps"]) == {16, 32, 64}
        and set(plan["cost_contexts"]) == set(CONTEXTS),
        "historical panel coverage differs",
    )
    selected = [p for p in pairs if p["comparison"] == "L/F"]
    expected = {
        (lane, context, cap, rep)
        for lane in plan["lanes"]
        for context in CONTEXTS
        for cap in (16, 32, 64)
        for rep in (0, 1, 2)
    }
    observed = {(p["lane"], p["context"], p["cap"], p["replication"]) for p in selected}
    require(
        len(selected) == len(observed) == 828 and observed == expected,
        "missing/duplicate historical F/L pairs",
    )
    raw_projections = []
    rows = []
    raw_ids = set()
    lane_dims = {}
    for pair in sorted(
        selected, key=lambda p: (p["lane"], p["context"], p["cap"], p["replication"])
    ):
        require(
            pair["family"] == family(pair["lane"]), "source family mapping mismatch"
        )
        arms = {}
        for arm, id_field in (("F", "base_id"), ("L", "candidate_id")):
            ident = pair[id_field]
            require(
                ident not in raw_ids and Path(ident).name == ident and "/" not in ident,
                "duplicate or invalid source raw ID",
            )
            raw_ids.add(ident)
            path = source_run / "cost153" / (ident + ".json")
            data = path.read_bytes()
            digest = sha_bytes(data)
            require(
                digest == summary["raw_id_sha_map"][ident],
                "historical raw SHA mismatch",
            )
            if pair["replication"] == 0:
                require(
                    digest == repplan["original_raw"][ident],
                    "canonical raw SHA mismatch",
                )
            projection = extract_receipt(
                json.loads(data),
                ident,
                pair,
                arm,
                SOURCE_EXPECTED["PLAN153.json"],
                SOURCE_EXPECTED["REPRO_PLAN153.json"],
                plan["binary_sha256"],
            )
            projection.update(
                raw_sha256=digest, source_path=str(path), source_bytes=len(data)
            )
            raw_projections.append(projection)
            arms[arm] = projection
        fresh, lazy = arms["F"], arms["L"]
        require(
            fresh["n_queries"] == lazy["n_queries"]
            and fresh["n_actions"] == lazy["n_actions"],
            "paired query count or action dimension mismatch",
        )
        require(
            fresh["queries"] == lazy["queries"],
            "paired query/model/seed contract differs",
        )
        lane = pair["lane"]
        old = lane_dims.setdefault(lane, fresh["n_actions"])
        require(old == fresh["n_actions"], "lane action dimension changes across cells")
        rows.append(
            {
                "lane": lane,
                "family": family(lane),
                "context": pair["context"],
                "cap": pair["cap"],
                "replication": pair["replication"],
                "n_actions": fresh["n_actions"],
                "n_queries": fresh["n_queries"],
                "saving_cpu_ns_per_query": (
                    fresh["allin_cpu_ns"] - lazy["allin_cpu_ns"]
                )
                / fresh["n_queries"],
                "F": {"raw_id": fresh["raw_id"], "sha256": fresh["raw_sha256"]},
                "L": {"raw_id": lazy["raw_id"], "sha256": lazy["raw_sha256"]},
            }
        )
    collapsed = collapse_windows(rows)
    require(
        len(collapsed) == 276
        and Counter(x["split"] for x in collapsed) == {"train": 184, "validation": 92},
        "unexpected source train/validation coverage",
    )
    dataset = {
        "schema": "origin154_gate_dataset/v1",
        "rows": collapsed,
        "lane_n_actions": lane_dims,
        "feature_schema": FEATURE_SCHEMA,
        "source_head": SOURCE_HEAD,
        "source_documents": SOURCE_EXPECTED,
        "counts": {
            "semantic_cells": 276,
            "train": 184,
            "validation": 92,
            "window_pairs": 828,
            "raw_receipts": 1656,
        },
        "target": "mean_r[(allin_cpu_F_r-allin_cpu_L_r)/observed_n_queries_r] in CPU ns/query",
        "target_clipped": False,
        "source_raw_receipts_embedded": False,
        "source_projection_scope": "Every input needed to reconstruct features/targets is retained; original full raw receipts remain identified by exact SHA in the parent153 backup.",
    }
    sources = {
        "schema": "origin154_gate_source_projections/v1",
        "source_head": SOURCE_HEAD,
        "source_documents": SOURCE_EXPECTED,
        "original_source_docs": str(source_docs),
        "original_source_run": str(source_run),
        "projections": raw_projections,
        "scope": "Lossless for learning input extraction; not a copy of complete native query traces.",
    }
    return dataset, sources, document_bytes


def params_from_torch(model):
    return {
        name: tensor.detach().cpu().numpy().tolist()
        for name, tensor in model.state_dict().items()
    }


def arrays_from_parameters(parameters):
    import numpy as np

    shapes = {"0.weight": (8, 8), "0.bias": (8,), "2.weight": (1, 8), "2.bias": (1,)}
    require(set(parameters) == set(shapes), "wrong gate parameter names")
    result = {}
    for name, shape in shapes.items():
        array = np.asarray(parameters[name], dtype=np.float32)
        require(
            array.shape == shape and bool(np.isfinite(array).all()),
            "invalid gate parameter shape/value",
        )
        array.setflags(write=False)
        result[name] = array
    return result


def numpy_predict_normalized(arrays, features):
    import numpy as np

    x = np.asarray(features, dtype=np.float32)
    require(
        x.shape[-1:] == (8,) and bool(np.isfinite(x).all()),
        "invalid inference features",
    )
    hidden = np.tanh(x @ arrays["0.weight"].T + arrays["0.bias"])
    return (hidden @ arrays["2.weight"].T + arrays["2.bias"])[..., 0]


def fit_dataset(dataset):
    import numpy as np
    import torch

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    rows = dataset["rows"]
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "validation"]
    require(
        all(r["cap"] in TRAIN_CAPS for r in train_rows)
        and all(r["cap"] in VALIDATION_CAPS for r in val_rows),
        "source cap split mismatch",
    )
    weights64 = np.asarray(equal_family_weights(train_rows), dtype=np.float64)
    target64 = np.asarray(
        [r["target_cpu_ns_per_query"] for r in train_rows], dtype=np.float64
    )
    rms = float(math.sqrt(float(np.sum(weights64 * target64**2))))
    zero_target = rms == 0.0
    scale = 1.0 if zero_target else rms
    x = torch.tensor([r["features"] for r in train_rows], dtype=torch.float32)
    y = torch.tensor(target64 / scale, dtype=torch.float32)
    weights = torch.tensor(weights64, dtype=torch.float32)
    model = torch.nn.Sequential(
        torch.nn.Linear(8, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1)
    ).float()
    initial = params_from_torch(model)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
        amsgrad=False,
        foreach=False,
    )
    curve = []
    started_cpu = time.process_time_ns()
    started_wall = time.perf_counter_ns()
    for step in range(1, UPDATES + 1):
        optimizer.zero_grad(set_to_none=True)
        prediction = model(x).squeeze(-1)
        loss = torch.sum(weights * (prediction - y) ** 2)
        require(bool(torch.isfinite(loss).item()), "nonfinite gate training loss")
        loss.backward()
        gradient_sq = 0.0
        for parameter in model.parameters():
            require(
                parameter.grad is not None
                and bool(torch.isfinite(parameter.grad).all()),
                "invalid gradient",
            )
            gradient_sq += float(parameter.grad.double().square().sum())
        curve.append(
            {
                "update": step,
                "pre_update_equal_family_mse_normalized": float(loss.detach()),
                "gradient_l2": math.sqrt(gradient_sq),
            }
        )
        optimizer.step()
    fit_cpu = time.process_time_ns() - started_cpu
    fit_wall = time.perf_counter_ns() - started_wall
    steps = [int(state["step"].item()) for state in optimizer.state.values()]
    require(
        len(steps) == 4 and set(steps) == {UPDATES}, "optimizer update count differs"
    )
    final = params_from_torch(model)
    arrays = arrays_from_parameters(final)
    differences = np.concatenate(
        [
            (
                np.asarray(final[k], dtype=np.float32)
                - np.asarray(initial[k], dtype=np.float32)
            ).ravel()
            for k in sorted(final)
        ]
    )
    require(
        bool(np.isfinite(differences).all()) and int(np.count_nonzero(differences)) > 0,
        "gate parameters did not change",
    )
    summaries = {}
    predictions = []
    for label, group in (("train", train_rows), ("validation", val_rows)):
        gx = np.asarray([r["features"] for r in group], dtype=np.float32)
        gy = (
            np.asarray([r["target_cpu_ns_per_query"] for r in group], dtype=np.float64)
            / scale
        )
        gw = np.asarray(equal_family_weights(group), dtype=np.float64)
        with torch.no_grad():
            tp = model(torch.from_numpy(gx)).squeeze(-1).cpu().numpy()
        err = tp.astype(np.float64) - gy
        summaries[label] = {
            "n": len(group),
            "caps": sorted({r["cap"] for r in group}),
            "equal_family_mse_normalized": float(np.sum(gw * err**2)),
            "equal_family_mae_cpu_ns": float(np.sum(gw * np.abs(err)) * scale),
            "positive_predictions": int(np.count_nonzero(tp > 0)),
            "family_counts": dict(sorted(Counter(r["family"] for r in group).items())),
        }
        predictions.extend(
            {
                "semantic_id": r["semantic_id"],
                "split": label,
                "prediction_normalized": float(p),
                "prediction_cpu_ns": float(p) * scale,
                "target_cpu_ns": r["target_cpu_ns_per_query"],
            }
            for r, p in zip(group, tp)
        )
    # Rowwise NumPy is the deployed path; batched Torch is an independent operator path.
    checks = [r["features"] for r in rows] + [
        family_features(f, n, c)
        for f in FAMILIES
        for n in (1, 2, 7, 9, 25, 49, 81, 225, 361, 4672)
        for c in (1, 8, 16, 32, 64, 128, 4096)
    ]
    grid = np.asarray(checks, dtype=np.float32)
    with torch.no_grad():
        tp = model(torch.from_numpy(grid)).squeeze(-1).cpu().numpy()
    npred = np.asarray(
        [numpy_predict_normalized(arrays, row) for row in grid], dtype=np.float32
    )
    error = np.abs(npred.astype(np.float64) - tp.astype(np.float64))
    require(
        bool(np.allclose(npred, tp, atol=ATOL, rtol=RTOL)),
        "NumPy/Torch deployment mismatch",
    )
    normalization = {
        "kind": "equal_family_training_target_RMS",
        "rms_cpu_ns": rms,
        "scale_cpu_ns": scale,
        "zero_training_target": zero_target,
        "caps_used": [16, 32],
        "clipping": False,
    }
    return (
        final,
        initial,
        normalization,
        {
            "schema": "origin154_gate_fit/v1",
            "status": "completed",
            "optimizer": "Adam",
            "updates": UPDATES,
            "seed": SEED,
            "lr": LR,
            "architecture": [8, 8, 1],
            "hidden": "tanh",
            "dtype": "float32",
            "parameter_count": int(differences.size),
            "parameters_changed": int(np.count_nonzero(differences)),
            "parameter_delta_l2": float(np.linalg.norm(differences.astype(np.float64))),
            "parameter_delta_max_abs": float(np.max(np.abs(differences))),
            "optimizer_parameter_steps": steps,
            "curve": curve,
            "normalization": normalization,
            "summary": summaries,
            "predictions": predictions,
            "deployment_agreement": {
                "status": "pass_scoped",
                "points": len(checks),
                "absolute_tolerance_normalized": ATOL,
                "relative_tolerance_normalized": RTOL,
                "max_abs_error_normalized": float(error.max()),
                "max_tolerance_fraction": float(
                    np.max(error / (ATOL + RTOL * np.abs(tp)))
                ),
                "sign_disagreements": int(np.count_nonzero((npred > 0) != (tp > 0))),
                "path": "rowwise NumPy float32 vs batched Torch float32",
            },
            "fit_cpu_ns": fit_cpu,
            "fit_wall_ns": fit_wall,
            "validation_used_for_fit": False,
            "selected_update": UPDATES,
            "versions": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "numpy": np.__version__,
            },
            "thread_settings": {
                "torch": torch.get_num_threads(),
                "torch_interop": torch.get_num_interop_threads(),
            },
        },
    )


def validate_contract(docs):
    docs = Path(docs)
    raw = (docs / "EXECUTION_CONTRACT154.json").read_bytes()
    contract = json.loads(raw)
    g = contract["gate"]
    expected = {
        "architecture": [8, 8, 1],
        "hidden": "tanh",
        "optimizer": "Adam",
        "updates": UPDATES,
        "lr": LR,
        "seed": SEED,
        "feature_dimension": 8,
        "family_objective": "equal_six_family_MSE",
        "source_train_caps": [16, 32],
        "source_validation_caps": [64],
        "rule": "predicted_mean_saving_gt_0",
        "paid_for_all_queries": True,
    }
    require(
        all(g.get(k) == v for k, v in expected.items()),
        "frozen execution gate contract differs",
    )
    return {
        "EXECUTION_CONTRACT154.json": sha_bytes(raw),
        "R05.md": sha(docs / "R05.md"),
        "NUMERICS154.md": sha(docs / "NUMERICS154.md"),
    }


def verify_completed(directory, docs=None):
    directory = Path(directory)
    manifest = json.loads((directory / "GATE_MANIFEST154.json").read_text())
    require(
        manifest["status"] == "completed"
        and manifest["gate_code_sha256"] == sha(__file__),
        "gate source/completion mismatch",
    )
    for relative, digest in manifest["files"].items():
        require(
            sha(directory / relative) == digest,
            f"completed artifact changed: {relative}",
        )
    if docs is not None:
        require(
            validate_contract(docs) == manifest["frozen_contract"],
            "gate frozen contract changed",
        )
    return manifest


def train(source_docs=None, source_run=None, output_dir=None, docs_dir=None):
    if any(v is None for v in (source_docs, source_run, output_dir, docs_dir)):
        d, run, pd, prun = default_paths()
        source_docs = source_docs or pd
        source_run = source_run or prun
        output_dir = output_dir or run / "gate154"
        docs_dir = docs_dir or d
    output_dir, docs_dir = Path(output_dir), Path(docs_dir)
    if output_dir.exists():
        return {"reused": True, **verify_completed(output_dir, docs_dir)}
    c0 = time.process_time_ns()
    w0 = time.perf_counter_ns()
    code_sha = sha(__file__)
    contracts = validate_contract(docs_dir)
    # Outside RUN: checkpoint never sees a partially assembled final directory.
    output_dir.parent.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(
            prefix="quartz154-gate-", suffix=".partial", dir=output_dir.parent.parent
        )
    )
    try:
        dataset, sources, document_bytes = load_source_dataset(source_docs, source_run)
        dataset_sha = write_once(temporary / "GATE_DATASET154.json", dataset)
        source_sha = write_once(temporary / "GATE_SOURCES154.json", sources)
        for name, data in document_bytes.items():
            p = temporary / "source_documents" / name
            p.parent.mkdir(exist_ok=True)
            p.write_bytes(data)
        parameters, initial, normalization, fit = fit_dataset(dataset)
        model = {
            "schema": "origin154_query_gate/v1",
            "architecture": [8, 8, 1],
            "hidden": "tanh",
            "output": "linear",
            "parameter_dtype": "float32",
            "parameters": parameters,
            "normalization": normalization,
            "feature_schema": FEATURE_SCHEMA,
            "lane_n_actions": dataset["lane_n_actions"],
            "decision_rule": "score_cpu_ns > 0; force_off still evaluates and charges inference",
            "gate_code_sha256": code_sha,
            "dataset_sha256": dataset_sha,
            "sources_sha256": source_sha,
            "frozen_contract": contracts,
            "historical_source_head": SOURCE_HEAD,
            "training": {
                "seed": SEED,
                "optimizer": "Adam",
                "updates": UPDATES,
                "lr": LR,
                "train_caps": [16, 32],
                "validation_caps": [64],
                "validation_used_for_fit": False,
                "family_objective": "equal_six_family_MSE",
            },
            "deployment_tolerance": {"atol_normalized": ATOL, "rtol_normalized": RTOL},
        }
        model_sha = write_once(temporary / "GATE154.json", model)
        write_once(
            temporary / "GATE_INITIAL154.json", {"parameters": initial, "seed": SEED}
        )
        fit.update(
            gate_sha256=model_sha,
            gate_code_sha256=code_sha,
            dataset_sha256=dataset_sha,
            sources_sha256=source_sha,
            frozen_contract=contracts,
            attempt_cpu_ns_through_fit=time.process_time_ns() - c0,
            attempt_wall_ns_through_fit=time.perf_counter_ns() - w0,
        )
        fit_sha = write_once(temporary / "GATE_FIT154.json", fit)
        require(
            sha(__file__) == code_sha and validate_contract(docs_dir) == contracts,
            "code/contract changed during fit",
        )
        files = {
            str(p.relative_to(temporary)): sha(p)
            for p in sorted(temporary.rglob("*"))
            if p.is_file()
        }
        manifest = {
            "schema": "origin154_gate_manifest/v1",
            "status": "completed",
            "gate_sha256": model_sha,
            "gate_code_sha256": code_sha,
            "dataset_sha256": dataset_sha,
            "fit_sha256": fit_sha,
            "sources_sha256": source_sha,
            "frozen_contract": contracts,
            "files": files,
            "source_counts": dataset["counts"],
            "source_projection_scope": sources["scope"],
            "updates": UPDATES,
            "parameters_changed": fit["parameters_changed"],
            "deployment_agreement": fit["deployment_agreement"],
            "summary": fit["summary"],
        }
        write_once(temporary / "GATE_MANIFEST154.json", manifest)
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        require(
            not output_dir.exists(),
            "output appeared during gate fit; refusing overwrite",
        )
        temporary.rename(output_dir)
        release = {
            **manifest,
            "artifact": str(output_dir / "GATE154.json"),
            "fit_receipt": str(output_dir / "GATE_FIT154.json"),
            "manifest_sha256": sha(output_dir / "GATE_MANIFEST154.json"),
            "actual_fit_done": True,
        }
        write_once(docs_dir / "GATE_RELEASE154.json", release)
        return release
    except BaseException:
        if temporary.exists():
            write_once(
                temporary / "GATE_FAILURE154.json",
                {
                    "status": "failed",
                    "code_sha256": code_sha,
                    "traceback": traceback.format_exc(),
                    "attempt_cpu_ns": time.process_time_ns() - c0,
                },
            )
            failed = (
                output_dir.parent
                / "gate154_failures"
                / temporary.name.removesuffix(".partial")
            )
            failed.parent.mkdir(parents=True, exist_ok=True)
            temporary.rename(failed)
        raise


@dataclass(frozen=True)
class LoadedGate:
    path: Path
    digest: str
    arrays: dict
    scale: float
    dimensions: dict


_CACHE = {}


def load_gate(path, expected_sha256=None):
    path = Path(path).resolve()
    key = str(path)
    if key not in _CACHE:
        data = path.read_bytes()
        digest = sha_bytes(data)
        if expected_sha256 is not None:
            require(
                digest == expected_sha256,
                "gate artifact SHA differs from caller's frozen identity",
            )
        model = json.loads(data)
        require(
            model.get("schema") == "origin154_query_gate/v1"
            and model.get("architecture") == [8, 8, 1]
            and model.get("hidden") == "tanh"
            and model.get("output") == "linear",
            "wrong deployment model",
        )
        require(
            model["feature_schema"] == FEATURE_SCHEMA,
            "deployment feature schema differs",
        )
        require(
            model["gate_code_sha256"] == sha(__file__),
            "gate artifact was made by another implementation",
        )
        scale = model["normalization"]["scale_cpu_ns"]
        require(
            isinstance(scale, (float, int)) and math.isfinite(scale) and scale > 0,
            "invalid gate target scale",
        )
        _CACHE[key] = LoadedGate(
            path,
            digest,
            arrays_from_parameters(model["parameters"]),
            float(scale),
            dict(model["lane_n_actions"]),
        )
    gate = _CACHE[key]
    if expected_sha256 is not None:
        require(
            gate.digest == expected_sha256,
            "cached gate identity differs from caller's frozen identity",
        )
    return gate


def decide(
    state,
    nominal_cap,
    force_off=False,
    *,
    n_actions=None,
    artifact_path=None,
    expected_gate_sha256=None,
):
    c0 = time.process_time_ns()
    require(type(force_off) is bool, "force_off must be boolean")
    features = feature_vector(state, nominal_cap, n_actions)
    if artifact_path is None:
        _, run, _, _ = default_paths()
        artifact_path = run / "gate154/GATE154.json"
    key = str(Path(artifact_path).resolve())
    was_cached = key in _CACHE
    load_start = time.process_time_ns()
    gate = load_gate(artifact_path, expected_gate_sha256)
    load_cpu = 0 if was_cached else time.process_time_ns() - load_start
    actual_dimension = state["n_actions"] if n_actions is None else n_actions
    require(
        gate.dimensions.get(state["lane"]) == actual_dimension,
        "native action dimension differs from fitted lane contract",
    )
    prediction_start = time.process_time_ns()
    normalized = float(numpy_predict_normalized(gate.arrays, features))
    score = normalized * gate.scale
    require(math.isfinite(score), "nonfinite gate prediction")
    result = {
        "memory_admit": bool(score > 0 and not force_off),
        "score_cpu_ns": score,
        "score_normalized": normalized,
        "features": features,
        "gate_sha256": gate.digest,
        "client_cpu_ns": None,
        "load_cpu_ns": load_cpu,
        "prediction_cpu_ns": time.process_time_ns() - prediction_start,
        "model_loaded_this_call": not was_cached,
        "force_off": force_off,
        "timing_scope": "entry through validation/features/first-load/NumPy prediction; nested diagnostics, not additive to whole-cell Python CPU",
    }
    result["client_cpu_ns"] = time.process_time_ns() - c0
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("train", "inspect"))
    args = parser.parse_args()
    if args.action == "train":
        result = train()
    else:
        d, run, _, _ = default_paths()
        result = verify_completed(run / "gate154", d)
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "status",
                    "gate_sha256",
                    "gate_code_sha256",
                    "source_counts",
                    "updates",
                    "parameters_changed",
                    "deployment_agreement",
                    "summary",
                )
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
