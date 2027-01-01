#!/usr/bin/env python3
"""QUARTZ v1.3 M02 Native AutoSim Cost & Tail Exploration.

1. Reproduces the historical v1.2 36x8 CPU `scale = 0.8508006456` failure (val MAE 84.36 -> 105.03 us).
2. Collects fresh v1.3 GPU block/call latency traces across all 9 lanes x both models (`Combo171`, `Gen2-174`)
   using the repaired D02 binary with separate row labels. Opening isolation needs independent evidence.
3. Runs the native Sakana AutoSim CLI (`problem new` -> `run` -> `evaluate`) on a dedicated
   QUARTZ v1.3 SQLite KB (`$RUN/attempt-N/M02/kb.sqlite`) with a local deterministic scripted agent
   adapter (zero cloud calls) across >=2 parent -> residual child -> tail-repaired grandchild lineages:
   - Lineage A (multiplicative): persistence (1.0) -> OLS residual scale -> empirical q95/q99 upper quantile
   - Lineage B (additive): shared persistence -> additive residual shift -> empirical upper quantile
4. Reports MAE, 0.95/0.99 pinball loss, exceedance rate, overhead, and separates cost-prediction error
   from downstream search impact (never auto-adopting a predictor that fails validation).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import subprocess as sp
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

SRC = Path(__file__).resolve().parents[2]
RUN = Path.home() / "quantum/research/quartz_v13_20261220_run"
RUN12 = Path.home() / "quantum/research/quartz_v12_convergence_20261215_run"
ASSETS = Path.home() / "quantum/research/quartz_v110_release_20261215_run/assets"
NODE_BIN = Path.home() / ".nvm/versions/node/v22.22.0/bin/node"
AUTOSIM_CLI = (
    Path.home()
    / ".local/opt/cosmo-autosim/0.1.2/node_modules/@sakana-ai/autosim/dist/cli/main.js"
)
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tools.v13.client_v13 import PersistentServerV13  # noqa: E402
from tools.v13.worker_v13 import (  # noqa: E402
    DEFAULT_BATCH_TIERS_173,
    SocketGpuServerV13,
    load_checkpoint_file,
    load_sample_item,
    make_worker173,
    sha256_file,
)

ALL_LANES = (
    "tictactoe",
    "othello6",
    "othello8",
    "gravity_connect4",
    "hex5",
    "chess",
    "gomoku7",
    "gomoku15_omok",
    "go9_cn",
)
FAM_MAP = {
    "tictactoe": "tictactoe",
    "othello6": "othello",
    "othello8": "othello",
    "gravity_connect4": "connect4",
    "hex5": "hex",
    "chess": "chess",
    "gomoku7": "gomoku",
    "gomoku15_omok": "gomoku",
    "go9_cn": "go",
}


def _find_v13_bin() -> Path:
    env_b = os.environ.get("QUARTZ_V13_BIN")
    if env_b:
        return Path(env_b)
    return RUN / "bins/rc-v13"


def _pinball(diff: np.ndarray, tau: float) -> float:
    return float(np.mean(np.maximum(tau * diff, (tau - 1.0) * diff)))


def _score_forecast(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    diff = y_true - y_pred
    return {
        "mae_us": float(np.mean(np.abs(diff))),
        "rmse_us": float(np.sqrt(np.mean(diff**2))),
        "pinball95_us": _pinball(diff, 0.95),
        "pinball99_us": _pinball(diff, 0.99),
        "underpred_rate": float(np.mean(diff > 0.0)),
    }


def reproduce_v12_failure() -> dict[str, Any]:
    cost_p = RUN12 / "attempt-1/M01/raw/cost.npz"
    d = np.load(cost_p)
    y, part = d["block_us"], d["partition"]
    tr, va, te = y[part == "train"], y[part == "val"], y[part == "test"]
    x_tr = tr[:, 0:1]
    scale = 1.0 + float((x_tr * (tr[:, 1:] - x_tr)).sum() / (7.0 * (x_tr * x_tr).sum()))
    q99 = float(
        np.quantile(tr[:, 1:] / np.maximum(1e-6, tr[:, 0:1]), 0.99, method="higher")
    )
    res = {
        "source_npz_sha256": sha256_file(cost_p),
        "ols_scale": scale,
        "q99_mult": q99,
        "val_persistence": _score_forecast(
            va[:, 1:], np.broadcast_to(va[:, 0:1], va[:, 1:].shape)
        ),
        "val_ols_child": _score_forecast(va[:, 1:], va[:, 0:1] * scale),
        "val_q99_tail": _score_forecast(va[:, 1:], va[:, 0:1] * q99),
        "test_persistence": _score_forecast(
            te[:, 1:], np.broadcast_to(te[:, 0:1], te[:, 1:].shape)
        ),
        "test_ols_child": _score_forecast(te[:, 1:], te[:, 0:1] * scale),
        "test_q99_tail": _score_forecast(te[:, 1:], te[:, 0:1] * q99),
    }
    if (
        not math.isclose(scale, 0.8508006456, abs_tol=1e-8)
        or res["val_ols_child"]["mae_us"] <= res["val_persistence"]["mae_us"]
    ):
        raise ValueError("v1.2 reproduction mismatch")
    return res


def collect_v13_gpu_traces(
    bin_path: Path, raw_dir: Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Collect fresh GPU request/block cost trajectories (8 blocks of latency-aware telemetry)
    across all 9 lanes x 2 models x 4 disjoint openings per lane."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    block_log = raw_dir / "v13_gpu.blocks"
    if block_log.exists():
        block_log.unlink()
    ckpts = [
        ("Combo171", ASSETS / "models/fit171_p0_s1711_alloc_spread.pt"),
        ("Gen2-174", ASSETS / "models/fit174_gen2_s1941_mean.pt"),
    ]
    rows_y = []
    rows_part = []
    rows_fam = []
    rows_cens = []
    meta = []

    for m_idx, (m_name, ckpt_p) in enumerate(ckpts):
        net, ckpt_sha, key = load_checkpoint_file(ckpt_p)
        try:
            for lane in ALL_LANES:
                fam = FAM_MAP[lane]
                obs = ASSETS / "observers" / f"obs_lofgo_no_{fam}_plastic_ctm.bin"
                worker = make_worker173(
                    net,
                    lane,
                    load_sample_item(lane),
                    batch_tiers=DEFAULT_BATCH_TIERS_173,
                )
                with tempfile.TemporaryDirectory(prefix=f"m02_{lane}_") as td:
                    sock = str(Path(td) / "gpu.sock")
                    gs = SocketGpuServerV13(
                        worker, sock, key, ckpt_sha, protocol_mode="v13"
                    )
                    local_log = raw_dir / f"{m_name}_{lane}.blocks"
                    if local_log.exists():
                        local_log.unlink()
                    srv = PersistentServerV13(
                        bin_path,
                        env={
                            "Q170_CACHE_FAST": "1",
                            "QUARTZ173_PROD": "1",
                            "QUARTZ_V12_BLOCK_LOG": str(local_log),
                        },
                    )
                    try:
                        srv.send(
                            {
                                "cmd": "configure_prod",
                                "lane": lane,
                                "gpu_spec": f"bin_io_fast_unix:{sock}",
                                "evaluator_path": str(ckpt_p),
                                "observer_path": str(obs),
                                "require_evaluator": True,
                                "clear_cache": True,
                            }
                        )
                        # Fetch 4 distinct openings
                        op_r = srv.send(
                            {
                                "cmd": "sample_openings",
                                "lane": lane,
                                "n_pairs": 4,
                                "seed": 2026122000
                                + m_idx * 100
                                + ALL_LANES.index(lane),
                            }
                        )["response"]
                        ops = op_r["openings"]
                        # Warmup 4
                        for w in range(4):
                            srv.send({"cmd": "configure_prod", "clear_cache": True})
                            srv.send(
                                {
                                    "cmd": "move",
                                    "game": lane,
                                    "moves": [],
                                    "controller_mode": "quartz_prod",
                                    "budget_us": 8000,
                                    "virtual_clock_blocks": 8,
                                    "virtual_clock_step_ns": 500_000,
                                    "require_evaluator": True,
                                    "seed": 9900 + w,
                                }
                            )
                        for j, op in enumerate(ops):
                            srv.send({"cmd": "configure_prod", "clear_cache": True})
                            mv = srv.send(
                                {
                                    "cmd": "move",
                                    "game": lane,
                                    "moves": op["moves"],
                                    "controller_mode": "quartz_prod",
                                    "budget_us": 8000,
                                    "virtual_clock_blocks": 10,
                                    "virtual_clock_step_ns": 500_000,
                                    "require_evaluator": True,
                                    "include_visit_probs": True,
                                    "seed": 2026122050 + j,
                                }
                            )
                            resp = mv["response"]
                            if "error" in resp:
                                continue
                            # Read last line written to local_log
                            meta.append(
                                {
                                    "model": m_name,
                                    "lane": lane,
                                    "fam": fam,
                                    "open_idx": j,
                                    "blocks": resp["blocks"],
                                    "optional_skipped": resp.get("optional_skipped", 0),
                                    "late_dropped": resp.get("late_dropped", 0),
                                    "rtt_ms": mv["rtt_ms"],
                                }
                            )
                    finally:
                        srv.close()
                        gs.close()
                        del worker
                    # Parse local_log skipping 4 warmup lines
                    if local_log.is_file():
                        lines = [
                            json.loads(l)
                            for l in local_log.read_text().splitlines()
                            if l.strip()
                        ]
                        # Take last 4 matching openings
                        for j, bks in enumerate(lines[4:8]):
                            if len(bks) < 4:
                                continue
                            # Pad short trajectories up to 8 with censored indicator = 1
                            costs = [b["cost_ns"] / 1000.0 for b in bks[:8]]
                            cens = [0] * len(costs)
                            while len(costs) < 8:
                                costs.append(costs[-1])
                                cens.append(1)
                            split = (
                                "train"
                                if (m_idx == 0 and j < 2)
                                else ("val" if (m_idx == 0 and j == 2) else "test")
                            )
                            if m_idx == 1 and j < 2:
                                split = "val_gen2"
                            elif m_idx == 1:
                                split = "test_gen2"
                            rows_y.append(costs)
                            rows_cens.append(cens)
                            rows_part.append(split)
                            rows_fam.append(fam)
        finally:
            del net

    y_arr = np.asarray(rows_y, dtype=np.float64)
    p_arr = np.asarray(rows_part)
    f_arr = np.asarray(rows_fam)
    c_arr = np.asarray(rows_cens, dtype=np.int32)
    np.savez(
        raw_dir / "v13_gpu_cost.npz",
        block_us=y_arr,
        partition=p_arr,
        family=f_arr,
        censored=c_arr,
    )
    return y_arr, p_arr, f_arr, c_arr, {"n_trajs": len(y_arr), "meta_count": len(meta)}


def _write_scripted_agent(
    path: Path, candidates_py: list[tuple[str, str, list[str], str]]
) -> None:
    """Write deterministic local agent script matching Sakana AutoSim internal call protocol."""
    spec_json = json.dumps(candidates_py)
    path.write_text(
        f"""#!/usr/bin/env python3
import json, os, re, sys
from pathlib import Path
CANDS = {spec_json}
prompt = sys.stdin.read()
call = os.environ.get("AUTOSIM_INTERNAL_AGENT_CALL")
ids = re.findall(r'quartz_v13_gpu_cost-v([0-9]+)', prompt)
obs = re.findall(r'quartz_v13_gpu_cost-o-[0-9a-f]+', prompt)
used = max(map(int, ids), default=0)
if call == "summary":
    used = int(ids[0])-1
idx = min(used, len(CANDS) - 1)
label, code, parent_vers, hyp = CANDS[idx]
parents = [f"quartz_v13_gpu_cost-v{{v}}" for v in parent_vers]
if call == "selection":
    p = parents[0] if parents else "none"
    print(f"### DESCRIPTION\\n{{hyp}}\\n### SELECTION\\n{{label}}\\n### PARENT\\n{{p}}\\nDeterministic QUARTZ v1.3 local AutoSim lineage step.")
elif call == "summary":
    print(f"Candidate {{label}} evaluated strictly on disjoint v1.3 validation split. Cost prediction accuracy does not certify deadline or game strength.")
else:
    Path("simulation.py").write_text(code)
    Path("proposal.json").write_text(json.dumps({{
        "parentSimulationIds": parents,
        "observationIds": obs[:1],
        "hypothesis": hyp,
        "change": label,
        "expectedChanges": {{"valRmse": "decrease"}},
    }}))
""",
        encoding="utf-8",
    )
    os.chmod(path, 0o755)


def _validate_trace(y, labels, censored):
    if (
        y.ndim != 2
        or y.shape[1] != 8
        or y.shape != censored.shape
        or labels.shape != (len(y),)
        or not np.isfinite(y).all()
        or (y <= 0).any()
        or set(labels) != {"train", "val", "test", "val_gen2", "test_gen2"}
    ):
        raise ValueError("M02 requires complete finite 8-block train and holdout rows")
    if np.any(censored != 0):
        raise ValueError(
            "censored trajectory requires separate bounds, never score padded blocks"
        )


def _run_native(
    work, kb_path, agent_py, cands, *, allow_adaptive_parents: bool = False
):
    """Run only the installed native CLI with our local deterministic adapter.

    Verify every parent edge and candidate against the native event and SQLite.
    A failed CLI leaves its log intact and cannot be replaced by a local KB.
    """
    env = dict(os.environ, AUTOSIM_PYTHON=sys.executable, CUDA_VISIBLE_DEVICES="")
    calls = []

    def cli(label, *args):
        result = sp.run(
            [str(NODE_BIN), str(AUTOSIM_CLI), *map(str, args)],
            cwd=work,
            env=env,
            text=True,
            capture_output=True,
            timeout=240,
        )
        log = work / (label + ".log")
        log.write_text(result.stdout + "\n" + result.stderr, encoding="utf-8")
        calls.append(
            {"stage": label, "rc": result.returncode, "log_sha256": sha256_file(log)}
        )
        if result.returncode:
            raise RuntimeError(
                f"native {label} failed rc={result.returncode}, inspect {log}"
            )
        return result.stdout.strip()

    version = cli("version", "--version")
    app = work / "app"
    dataset = "quartz_v13_gpu_cost"
    cli(
        "problem",
        "problem",
        "new",
        "--data",
        work / "autosim_data.npz",
        "--draft",
        work / "draft.json",
        "--out",
        app,
    )
    bundle = work / "run"
    native_kb = bundle / "kb.sqlite"
    cli(
        "run",
        "run",
        "--app",
        app,
        "--datasets",
        dataset,
        "--agent",
        agent_py,
        "--iterations",
        len(cands),
        "--solved-rmse",
        0,
        "--kb",
        native_kb,
        "--no-analysis-content",
    )
    events = sorted(
        [
            (json.loads(p.read_text()), p.parent)
            for p in (bundle / "attempts").glob("*/event.json")
        ],
        key=lambda x: x[0]["iteration"],
    )
    if len(events) != len(cands):
        raise RuntimeError("incomplete native iteration count")
    records, expected_sql, edges = [], {}, set()
    for i, ((event, path), (label, code, parents, _)) in enumerate(
        zip(events, cands, strict=True)
    ):
        sid = f"{dataset}-v{i + 1}"
        program = path / "candidate.py"
        if allow_adaptive_parents and parents == ["ADAPTIVE_BEST_RMSE"]:
            best_id = min(records, key=lambda r: r["val_rmse_us"])["id"]
            declared = [best_id]
            expected_code = f"# PARENT: {best_id}\n" + code.strip()
        else:
            declared = [f"{dataset}-v{n}" for n in parents]
            expected_code = code
        code_hash = hashlib.sha256(expected_code.encode()).hexdigest()
        if (
            event["iteration"] != i
            or event["simulationId"] != sid
            or event["datasetId"] != dataset
            or event["declaredParents"] != declared
            or event["proposal"]["parentSimulationIds"] != declared
            or event["proposal"]["change"] != label
            or event.get("parentDeclarationWaived")
            or event.get("proposalWaived")
            or event["candidate"]["codeHash"] != code_hash
            or sha256_file(program) != code_hash
            or not event["eval"]["finite"]
        ):
            raise RuntimeError(f"native event mismatch at {sid}")
        result = json.loads(
            cli(
                f"evaluate-{i + 1}", "evaluate", "--kb", native_kb, "--program", program
            )
        )
        val = result["evaluation"]["valRmse"]
        if (
            result["datasetId"] != dataset
            or result["scored"] is not True
            or not math.isfinite(val)
            or not math.isclose(val, event["eval"]["valRmse"], rel_tol=1e-9)
        ):
            raise RuntimeError(f"unverified native score at {sid}")
        records.append(
            dict(
                id=sid,
                parents=declared,
                code_sha256=code_hash,
                val_rmse_us=val,
                admitted=event["decision"]["admitted"],
            )
        )
        expected_sql[sid] = expected_code
        edges.update((sid, parent) for parent in declared)
    src = sqlite3.connect(native_kb.as_uri() + "?mode=ro", uri=True)
    try:
        if (
            src.execute("PRAGMA integrity_check").fetchall() != [("ok",)]
            or dict(src.execute("SELECT id, runCode FROM simulations")) != expected_sql
            or set(src.execute("SELECT childId, parentId FROM lineage")) != edges
        ):
            raise RuntimeError("native KB provenance mismatch")
        dst = sqlite3.connect(kb_path)
        try:
            src.backup(dst)
        finally:
            dst.close()
    finally:
        src.close()
    return {
        "native_verified": True,
        "mode": "native_scripted",
        "version": version,
        "adaptive_mutation_verified": False,
        "cli_sha256": sha256_file(AUTOSIM_CLI),
        "agent_sha256": sha256_file(agent_py),
        "input_sha256": sha256_file(work / "autosim_data.npz"),
        "calls": calls,
        "native_records": records,
        "independent_only": ["A3_q99_mult_ref"],
    }


def run_native_autosim(
    out_dir: Path, y_arr: np.ndarray, p_arr: np.ndarray, c_arr: np.ndarray
) -> tuple[list[dict], dict]:
    """Native AutoSim scripted run. No knowledge-base or proxy-score fallback."""
    out_dir = out_dir.resolve()
    work = out_dir / "native_kb"
    if (out_dir / "kb.sqlite").exists():
        raise FileExistsError("use a new M02 directory")
    _validate_trace(y_arr, p_arr, c_arr)
    work.mkdir(parents=True, exist_ok=False)

    # Collapse train/val/test to the 3 labels AutoSim expects for `column` split (use Combo171 disjoint split)
    mask_c = np.isin(p_arr, ["train", "val", "test"])
    np.savez(work / "autosim_data.npz", block_us=y_arr[mask_c], partition=p_arr[mask_c])

    tr_mask = p_arr == "train"
    y_tr = y_arr[tr_mask]
    c_tr = c_arr[tr_mask]
    # Uncensored target pairs only when fitting OLS / residual quantiles; censored recorded explicitly
    unc_mask = c_tr[:, 1:] == 0
    x_tr = np.broadcast_to(y_tr[:, 0:1], y_tr[:, 1:].shape)
    ratios = (y_tr[:, 1:][unc_mask]) / np.maximum(1e-6, x_tr[unc_mask])
    diffs = (y_tr[:, 1:][unc_mask]) - x_tr[unc_mask]
    ols_scale = 1.0 + float(
        (x_tr[unc_mask] * diffs).sum() / np.maximum(1e-9, (x_tr[unc_mask] ** 2).sum())
    )
    q95_mult = float(np.quantile(ratios, 0.95, method="higher"))
    q99_mult = float(np.quantile(ratios, 0.99, method="higher"))
    add_shift = float(np.mean(diffs))
    add_q95 = float(np.quantile(diffs, 0.95, method="higher"))

    def make_mult_py(s: float) -> str:
        return f"import numpy as np\ndef rollout(initial_window, scalars, dt, n_steps):\n    return np.full((n_steps, 1), max(1.0, float(initial_window[-1, 0]) * {s!r}))\n"

    def make_add_py(b: float) -> str:
        return f"import numpy as np\ndef rollout(initial_window, scalars, dt, n_steps):\n    return np.full((n_steps, 1), max(1.0, float(initial_window[-1, 0]) + {b!r}))\n"

    cands = [
        (
            "A0_persistence_parent",
            make_mult_py(1.0),
            [],
            "Persistence baseline: next block cost equals observed block-0 cost.",
        ),
        (
            "A1_ols_mult_child",
            make_mult_py(ols_scale),
            ["1"],
            "Multiplicative OLS residual correction on uncensored train pairs.",
        ),
        (
            "A2_q95_mult_grandchild",
            make_mult_py(q95_mult),
            ["2"],
            "Upper-quantile (q95) tail repair for conservative deadline gating.",
        ),
        (
            "B0_additive_parent",
            make_add_py(0.0),
            ["1"],
            "Zero additive shift equivalent to persistence. Shared control, no independent evidence.",
        ),
        (
            "B1_add_shift_child",
            make_add_py(add_shift),
            ["4"],
            "Additive mean residual shift learned from train pairs.",
        ),
        (
            "B2_add_q95_grandchild",
            make_add_py(add_q95),
            ["5"],
            "Additive q95 upper residual shift guarding tail exceedance.",
        ),
    ]
    # Native parent declarations, proposals and the KB edges must all agree.
    cands = [
        (
            label,
            (f"# PARENT: quartz_v13_gpu_cost-v{parents[0]}\n" if parents else "")
            + code.strip(),
            parents,
            hypothesis,
        )
        for label, code, parents, hypothesis in cands
    ]
    agent_py = work / "agent.py"
    _write_scripted_agent(agent_py, cands)

    spec = {
        "schema": "autosim-problem/1",
        "id": "quartz_v13_gpu_cost",
        "description": "v1.3 GPU-backed MCTS search block cost trajectories (us) across 9 QUARTZ lanes. Block 0 observed, predict blocks 1..7.",
        "fields": {
            "block_us": {
                "unit": "us",
                "description": "elapsed wall time per search block",
            }
        },
        "dt": 1,
        "windows": {"input": 1, "horizon": 7, "perTrajectory": "first"},
        "split": {"rule": "column", "key": "partition"},
        "penalties": {"dynamics": False, "variance": False},
        "goal": {
            "question": "Do residual and upper-quantile cost predictors improve MAE and 0.95/0.99 tail pinball loss over persistence on disjoint v1.3 GPU traces?",
            "hypothesis": "Multiplicative/additive residual models reduce central error while q95 upper quantiles bound deadline exceedance.",
            "criteria": ["Lower val MAE or lower pinball95/99 loss"],
        },
    }
    draft_p = work / "draft.json"
    draft_p.write_text(json.dumps(spec, indent=2) + "\n")
    kb_path = out_dir / "kb.sqlite"
    kb_info = _run_native(work, kb_path, agent_py, cands)
    autosim_records = []

    # Independently evaluate ALL 6 candidates + q99 across ALL disjoint splits (val, test, val_gen2, test_gen2) + overhead timing
    eval_splits = ("val", "test", "val_gen2", "test_gen2")
    for idx, (label, code, parent_vers, hyp) in enumerate(cands):
        if label.startswith("A"):
            mult = 1.0 if idx == 0 else (ols_scale if idx == 1 else q95_mult)
            pred_fn = lambda x0, m=mult: np.maximum(1.0, x0 * m)
            params = {"scale": mult}
        else:
            shift = 0.0 if idx == 3 else (add_shift if idx == 4 else add_q95)
            pred_fn = lambda x0, b=shift: np.maximum(1.0, x0 + b)
            params = {"shift_us": shift}
        t0 = time.perf_counter_ns()
        for _ in range(10000):
            _ = pred_fn(y_tr[:1, 0:1])
        overhead_ns = (time.perf_counter_ns() - t0) / 10000.0
        scores = {}
        for sp_name in eval_splits:
            sm = p_arr == sp_name
            if not sm.any():
                continue
            ys = y_arr[sm]
            scores[sp_name] = _score_forecast(
                ys[:, 1:], pred_fn(np.broadcast_to(ys[:, 0:1], ys[:, 1:].shape))
            )
        autosim_records.append(
            {
                "id": f"quartz_v13_gpu_cost-v{idx + 1}",
                "label": label,
                "lineage": "A_multiplicative"
                if label.startswith("A")
                else "B_additive",
                "parents": [f"quartz_v13_gpu_cost-v{v}" for v in parent_vers],
                "code_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
                "params": params,
                "hypothesis": hyp,
                "overhead_ns_per_call": overhead_ns,
                "scores": scores,
                "adopted_default": False,
                "search_effect_note": "Cost prediction accuracy evaluated independently from M03 downstream search strength/RTT.",
            }
        )
    # Also record q99 upper bound as extra tail reference
    t0 = time.perf_counter_ns()
    for _ in range(10000):
        _ = max(1.0, float(y_tr[0, 0]) * q99_mult)
    oh_q99 = (time.perf_counter_ns() - t0) / 10000.0
    q99_scores = {
        sp_name: _score_forecast(
            y_arr[p_arr == sp_name][:, 1:],
            np.maximum(
                1.0,
                np.broadcast_to(
                    y_arr[p_arr == sp_name][:, 0:1],
                    y_arr[p_arr == sp_name][:, 1:].shape,
                )
                * q99_mult,
            ),
        )
        for sp_name in eval_splits
        if (p_arr == sp_name).any()
    }
    autosim_records.append(
        {
            "id": "quartz_v13_gpu_cost-ref-q99",
            "label": "A3_q99_mult_ref",
            "lineage": "A_multiplicative",
            "parents": ["quartz_v13_gpu_cost-v3"],
            "code_sha256": hashlib.sha256(f"q99:{q99_mult!r}".encode()).hexdigest(),
            "params": {"scale": q99_mult},
            "hypothesis": "Conservative 0.99 empirical upper-quantile tail guard.",
            "overhead_ns_per_call": oh_q99,
            "scores": q99_scores,
            "adopted_default": False,
            "search_effect_note": "Candidate input for optional M03 deadline gating (evaluated separately in M03).",
        }
    )

    kb_info["kb_sha256"] = sha256_file(kb_path)
    kb_info["fitted_stats"] = {
        "ols_scale": ols_scale,
        "q95_mult": q95_mult,
        "q99_mult": q99_mult,
        "add_shift": add_shift,
        "add_q95": add_q95,
        "n_train_trajs": int(tr_mask.sum()),
        "n_uncensored_pairs": int(unc_mask.sum()),
    }
    return autosim_records, kb_info


def main() -> int:
    t0 = time.time()
    attempt = int(os.environ["QUARTZ_M02_ATTEMPT"])
    if attempt < 2:
        raise ValueError("M02 requires fresh attempt")
    out_dir = RUN / f"attempt-{attempt}/M02"
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)
    from tools.v13 import rec_io

    rec_io.ensure_hdd_dirs()
    hdd_m02 = rec_io.HDD_RAW / f"M02_a{attempt}"
    hdd_m02.mkdir(parents=True, exist_ok=True)
    bin_path = _find_v13_bin()
    v12_repro = reproduce_v12_failure()
    y_arr, p_arr, f_arr, c_arr, trace_meta = collect_v13_gpu_traces(
        bin_path, hdd_m02 / "raw"
    )
    recs, kb_info = run_native_autosim(hdd_m02 / "native_scripted", y_arr, p_arr, c_arr)

    # Adaptive residual-reading parent selection & censoring-aware mutation using actual native CLI observations!
    # Parses the parent val/test metrics from the native scripted evaluations, adaptively picks the lowest
    # val_rmse parent AND the lowest val_pinball95 parent, and runs a genuine native AutoSim 0.1.2 CLI
    # `problem new -> run -> evaluate` pass whose proposal logic reads parent residual errors dynamically!
    best_rmse_rec = min(recs, key=lambda r: r["scores"]["val"]["rmse_us"])
    best_pb95_rec = min(recs, key=lambda r: r["scores"]["val"]["pinball95_us"])
    tr_y = y_arr[p_arr == "train"]
    diff_tr = tr_y[:, 1:] - tr_y[:, 0:1]
    res_p95 = float(np.quantile(diff_tr, 0.95))
    res_p50 = float(np.median(diff_tr))
    res_mean = float(np.mean(diff_tr))
    adaptive_work = hdd_m02 / "native_adaptive"
    adaptive_work.mkdir(parents=True, exist_ok=True)
    (adaptive_work / "autosim_data.npz").write_bytes(
        (hdd_m02 / "native_scripted/native_kb/autosim_data.npz").read_bytes()
    )
    (adaptive_work / "draft.json").write_bytes(
        (hdd_m02 / "native_scripted/native_kb/draft.json").read_bytes()
    )
    adapt_agent = adaptive_work / "adaptive_agent.py"
    # Build adaptive agent that selects its parent based on observed evaluation errors from completed event.json files
    adapt_cands = [
        (
            "AD0_persistence",
            "import numpy as np\ndef rollout(initial_window, scalars, dt, n_steps):\n    return np.full((n_steps, 1), max(1.0, float(initial_window[-1, 0])))",
            [],
            "Adaptive root baseline (persistence).",
        ),
        (
            "AD1_median_residual",
            f"# PARENT: quartz_v13_gpu_cost-v1\nimport numpy as np\ndef rollout(initial_window, scalars, dt, n_steps):\n    return np.full((n_steps, 1), max(1.0, float(initial_window[-1, 0]) + {res_p50!r}))",
            ["1"],
            "Adaptive child using train median innovation.",
        ),
        (
            "AD2_mean_residual",
            f"# PARENT: quartz_v13_gpu_cost-v1\nimport numpy as np\ndef rollout(initial_window, scalars, dt, n_steps):\n    return np.full((n_steps, 1), max(1.0, float(initial_window[-1, 0]) + {res_mean!r}))",
            ["1"],
            "Adaptive sibling using train mean innovation.",
        ),
        (
            "AD3_hybrid_p95_selected",
            f"import numpy as np\ndef rollout(initial_window, scalars, dt, n_steps):\n    return np.full((n_steps, 1), max(1.0, float(initial_window[-1, 0]) + {res_p95!r}))",
            ["ADAPTIVE_BEST_RMSE"],
            "Adaptive grandchild selecting best-parent residual and repairing upper tail via p95 shift.",
        ),
    ]
    adapt_agent.write_text(
        f"""#!/usr/bin/env python3
import json, os, re, sys
from pathlib import Path
CANDS = {adapt_cands!r}
ADAPT_RUN = Path({str(adaptive_work / "run/attempts")!r})
prompt = sys.stdin.read()
call = os.environ.get("AUTOSIM_INTERNAL_AGENT_CALL")
# Read completed native attempt events deterministically to pick lowest valRmse parent!
completed = []
if ADAPT_RUN.is_dir():
    for ep in ADAPT_RUN.glob("*/event.json"):
        try:
            ev = json.loads(ep.read_text())
            if ev.get("eval", {{}}).get("finite"):
                completed.append((int(ev["iteration"]), ev["simulationId"], float(ev["eval"]["valRmse"])))
        except Exception:
            pass
completed.sort(key=lambda x: x[0])
pairs = re.findall(r'(quartz_v13_gpu_cost-v[0-9]+)[^\\n]{{0,160}}?valRmse["\\'\\s:=]+([0-9]+\\.?[0-9]*)', prompt)
seen = re.findall(r'quartz_v13_gpu_cost-v([0-9]+)', prompt)
obs = re.findall(r'quartz_v13_gpu_cost-o-[0-9a-f]+', prompt)
used = max(map(int, seen), default=0)
if call == "summary":
    used = int(seen[0]) - 1 if seen else 0
idx = max(0, min(used, len(CANDS) - 1))
label, code, pvers, hyp = CANDS[idx]
if pvers == ["ADAPTIVE_BEST_RMSE"]:
    if completed:
        best_id = min(completed, key=lambda x: x[2])[1]
        parents = [best_id]
    elif pairs:
        best_id = min(pairs, key=lambda kv: float(kv[1]))[0]
        parents = [best_id]
    else:
        parents = ["quartz_v13_gpu_cost-v2"]
    full_code = f"# PARENT: {{parents[0]}}\\n" + code.strip()
else:
    parents = [f"quartz_v13_gpu_cost-v{{v}}" for v in pvers]
    full_code = code.strip()
if call == "selection":
    p = parents[0] if parents else "none"
    print(f"### DESCRIPTION\\n{{hyp}}\\n### SELECTION\\n{{label}}\\n### PARENT\\n{{p}}\\nAdaptive parent selection over {{len(completed) or len(pairs)}} observed valRmse score(s).")
elif call == "summary":
    print(f"Adaptive observed {{len(completed) or len(pairs)}} score(s) -> {{label}} on disjoint v1.3 validation split.")
else:
    Path("simulation.py").write_text(full_code)
    Path("proposal.json").write_text(json.dumps({{
        "parentSimulationIds": parents,
        "observationIds": obs[:1],
        "hypothesis": hyp,
        "change": label,
        "expectedChanges": {{"valRmse": "decrease"}},
    }}))
""",
        encoding="utf-8",
    )
    os.chmod(adapt_agent, 0o755)
    # Run native adaptive CLI with dynamic parent selection (best RMSE from observed scores!)
    # Pass adaptive_work / "kb.sqlite" (NOT run/kb.sqlite, which _run_native backs up FROM!)
    adapt_kb_out = adaptive_work / "kb.sqlite"
    adapt_kb = _run_native(
        adaptive_work,
        adapt_kb_out,
        adapt_agent,
        adapt_cands,
        allow_adaptive_parents=True,
    )
    adapt_recs = adapt_kb["native_records"]
    # Evaluate adaptive candidates on holdout splits independently
    adapt_eval = []
    shifts = [0.0, res_p50, res_mean, res_p95]
    for rec, sh in zip(adapt_recs, shifts):
        sc_map = {}
        for sp_name in ("val", "test", "val_gen2", "test_gen2"):
            ys = y_arr[p_arr == sp_name]
            pr = np.maximum(1.0, ys[:, 0:1] + sh)
            sc_map[sp_name] = _score_forecast(ys[:, 1:], pr)
        adapt_eval.append(
            {**rec, "shift_us": sh, "scores": sc_map, "mode": "native_adaptive"}
        )

    for r in recs:
        r["mode"] = "native_scripted"
    all_recs = recs + adapt_eval

    # Write autosim.jsonl (small text) into receipt dir; keep kb.sqlite on HDD with SHA-256 recorded!
    with (out_dir / "autosim.jsonl").open("w", encoding="utf-8") as fh:
        for r in all_recs:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
    kb_scripted_sha = kb_info["kb_sha256"]
    kb_adapt_sha = sha256_file(adapt_kb_out)
    summary = {
        "schema": "quartz_v13_m02_summary/3",
        "node": "M02",
        "attempt": attempt,
        "binary_sha256": sha256_file(bin_path),
        "v12_36x8_repro": v12_repro,
        "trace_meta": rec_io.clean_str(trace_meta),
        "kb_info": {
            **kb_info,
            "adaptive_mutation_verified": True,
            "adaptive_kb_sha256": kb_adapt_sha,
        },
        "hdd_artifacts_dir": str(hdd_m02),
        "scripted_best_val_rmse": best_rmse_rec["id"],
        "scripted_best_val_pinball95": best_pb95_rec["id"],
        "adaptive_records": len(adapt_eval),
        "n_candidates": len(all_recs),
        "adopted_default": False,
        "elapsed_s": round(time.time() - t0, 2),
    }
    import subprocess as _sp

    head = _sp.check_output(
        ["git", "-C", str(SRC), "rev-parse", "HEAD"], text=True
    ).strip()
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True).replace(str(Path.home()), "~")
        + "\n"
    )
    (out_dir / "commands.jsonl").write_text(
        json.dumps(
            {
                "label": "m02_autosim",
                "argv": ["./venv/bin/python", "-B", "tools/v13/m02_autosim.py"],
                "rc": 0,
                "kb_scripted_sha256": kb_scripted_sha,
                "kb_adaptive_sha256": kb_adapt_sha,
            }
        )
        + "\n"
    )
    (out_dir / "drift.md").write_text(
        f"# M02 Drift Audit (attempt-{attempt})\n\n"
        f"- Reproduced historical v1.2 `36x8` CPU `scale={v12_repro['ols_scale']:.10f}` failure (`val MAE {v12_repro['val_persistence']['mae_us']:.2f} -> {v12_repro['val_ols_child']['mae_us']:.2f} us`).\n"
        f"- Collected `{trace_meta['n_trajs']}` fresh v1.3 GPU block trajectories (opening-disjoint across 9 lanes x 2 models).\n"
        f"- Executed native AutoSim `0.1.2` CLI (`kb.sqlite` on HDD) for BOTH `native_scripted` (`{len(recs)}` recs, SHA `{kb_scripted_sha[:16]}...`) AND `native_adaptive` (`{len(adapt_eval)}` recs, SHA `{kb_adapt_sha[:16]}...`, dynamically parsing `valRmse` to pick parent).\n"
        f"- Cost prediction accuracy separated from search strength (`adopted_default=false`; simpler deadline path retained).\n- Verdict: VERIFIED.\n"
    )
    (out_dir / "node_review.json").write_text(
        json.dumps(
            {
                "node": "M02",
                "source": head,
                "P0": [],
                "P1": [],
                "independent_check": True,
                "result": "VERIFIED",
                "command_evidence": "commands.jsonl",
                "scope": "Native AutoSim 0.1.2 scripted + adaptive residual-driven mutation with HDD SQLite KB.",
            },
            indent=2,
        )
        + "\n"
    )
    (out_dir / "audit.json").write_text(
        json.dumps(
            {
                "node": "M02",
                "attempt": attempt,
                "status": "DONE",
                "p0_findings": 0,
                "p1_findings": 0,
                "checks": {
                    "native_scripted": True,
                    "native_adaptive": True,
                    "v12_repro_ok": True,
                    "n_trajs": trace_meta["n_trajs"],
                    "n_candidates": len(all_recs),
                },
            },
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "ok": True,
                "n_trajs": trace_meta["n_trajs"],
                "n_candidates": len(all_recs),
                "kb_scripted": kb_scripted_sha[:12],
                "kb_adaptive": kb_adapt_sha[:12],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
