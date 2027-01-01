"""Offline development replay with frozen data. No GPU and no publication.

Run python -B -m tools.v13.claims_diagnostic TRACE.npz --candidate BIN --reference BIN.
Use --native-dir NEW_DIR for a separate, scripted AutoSim 0.1.2 replay (local adapter).
The archived splits have already been viewed and cannot certify generalization.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from tools.v13.g03_thesis import short_budget_probe
from tools.v13.m02_autosim import (
    _score_forecast,
    _validate_trace,
    reproduce_v12_failure,
    run_native_autosim,
)
from tools.v13.m03_controller import PersistentServerV13, compare_binary_paths
from tools.v13.mathharness_v13 import (
    DOC173,
    largest_remainder_seats,
    paired_sign_weights,
)
from tools.v13.worker_v13 import sha256_file


def online_forecast(fit, prefix):
    """Single trajectory forecasts at an observed prefix, predictions in us.

    Use the previous block as a local parent. Pool complete *training*
    trajectories for the median residual correction. After each new observation,
    update a trajectory-local correction with the observed innovations only.
    A separate cost guard estimates p95 from out-of-trajectory residuals.
    The empirical guard has no formal coverage assertion.
    """
    fit, prefix = np.asarray(fit), np.asarray(prefix)
    if (
        fit.ndim != 2
        or len(fit) < 2
        or fit.shape[1] < 2
        or prefix.ndim != 1
        or len(prefix) < 1
        or len(prefix) >= fit.shape[1]
        or any(not np.isfinite(a).all() or (a <= 0).any() for a in [fit, prefix])
    ):
        raise ValueError("invalid causal forecast input")
    j = len(prefix) - 1
    d = np.diff(fit, axis=1)
    global_shift = np.median(d[:, j])
    last = prefix[-1]
    # One global observation at cold start. Subsequently use only the median
    # of innovations available before the target block.
    shift = np.median(np.diff(prefix)) if j else global_shift
    center = max(1.0, last + shift)
    if j:
        fit_shifts = np.median(d[:, :j], axis=1)
    else:
        fit_shifts = np.array(
            [np.median(np.delete(d[:, 0], i)) for i in range(len(fit))]
        )
    residuals = fit[:, j + 1] - np.maximum(1.0, fit[:, j] + fit_shifts)
    tail = np.quantile(residuals, 0.95, method="higher")
    return {
        "first": prefix[0],
        "previous": last,
        "center": center,
        "tail95": max(center, center + tail),
    }


def leave_family_out(y, labels, families):
    """Cross-model, leave-whole-family-out descriptive development diagnostic."""
    if families.shape != labels.shape:
        raise ValueError("misaligned family")
    all_families = set(families)
    if len(all_families) < 2:
        raise ValueError("need multiple families")
    totals = {}
    for family in sorted(all_families):
        train = (labels == "train") & (families != family)
        test = (labels == "test_gen2") & (families == family)
        if not test.any():
            raise ValueError("missing target family")
        pred = [
            [online_forecast(y[train], row[:i]) for i in range(1, y.shape[1])]
            for row in y[test]
        ]
        scores = {}
        for arm in pred[0][0]:
            arr = np.array([[p[arm] for p in row] for row in pred])
            scores[arm] = _score_forecast(y[test, 1:], arr)
        totals[str(family)] = dict(
            scores=scores, n_train=int(train.sum()), n_target=int(test.sum())
        )
    macro = {
        arm: {
            loss: float(np.mean([v["scores"][arm][loss] for v in totals.values()]))
            for loss in metrics
        }
        for arm, metrics in scores.items()
    }
    return {
        "families": totals,
        "family_macro": macro,
        "unit": "us",
        "forecast": "one_step_prefix",
        "eligible_for_deployment": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--native-dir", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--v12-failure", action="store_true")
    args = parser.parse_args()
    hist = DOC173 / "descendants173.jsonl"
    rows = list(map(json.loads, hist.read_text().splitlines()))
    withdrawn = {"C14", "c14", "c14_vs_v110", "29e139cb"}
    weights, audit = paired_sign_weights(rows, withdrawn)
    if (weights, audit) != paired_sign_weights(rows[::-1], withdrawn):
        raise RuntimeError("M01 order drift")
    with np.load(args.trace, allow_pickle=False) as data:
        y, labels, censor, family = (
            data[k] for k in ("block_us", "partition", "censored", "family")
        )
    _validate_trace(y, labels, censor)
    out = dict(
        scope="historical_diagnostics_only",
        trace_sha256=sha256_file(args.trace),
        source_sha256=sha256_file(hist),
        weights=weights,
        audit=audit,
        allocations=largest_remainder_seats(weights, 32),
        online=leave_family_out(y, labels, family),
    )
    if args.v12_failure:
        out["historical_cpu"] = reproduce_v12_failure()
    if args.native_dir:
        args.native_dir.mkdir(parents=True, exist_ok=False)
        recs, info = run_native_autosim(args.native_dir, y, labels, censor)
        (args.native_dir / "replay.json").write_text(
            json.dumps({"kb_info": info, "rows": recs}, indent=2, allow_nan=False)
            + "\n"
        )
        out["native_scripted"] = info
    if args.candidate and args.reference:
        out["binary_replay"] = compare_binary_paths(args.candidate, args.reference)
        server = PersistentServerV13(args.candidate)
        try:
            out["virtual_only"] = {
                l: short_budget_probe(server, l) for l in ("tictactoe", "gomoku7")
            }
        finally:
            server.close()
    elif args.candidate or args.reference:
        parser.error("candidate and reference are paired")
    print(json.dumps(out, allow_nan=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
