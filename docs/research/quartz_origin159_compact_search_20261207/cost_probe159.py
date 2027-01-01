#!/usr/bin/env python3
"""Origin159 cost probe: affine CPU model of native search and the evaluator share.

cpu(N) ~ c_init + c_iter * N on the Origin158 calibration roots, for a chosen
executable/kernel/model. With `profile` the executable also reports the wall time
spent inside the evaluator (feature hashing and forward pass), which gives the
evaluator share s of the search CPU. Measurements of an existing system; no
performance claim by themselves.

usage: cost_probe159.py LABEL [MODEL_TEMPLATE]
  LABEL in binary157 | reference159 | transposed159 | reference159_profile | transposed159_profile
  MODEL_TEMPLATE optional path with {lane}; default is the frozen hidden-32 model.
"""

import json
import statistics
import sys
from pathlib import Path

import engine159 as E

BUDGETS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
REPEATS = 3
CONFIGURATIONS = {
    "binary157": (E.BINARY157, E.BINARY157_SHA, None, False),
    "reference159": (E.BINARY159, None, "reference", False),
    "transposed159": (E.BINARY159, None, "transposed", False),
    "reference159_profile": (E.BINARY159, None, "reference", True),
    "transposed159_profile": (E.BINARY159, None, "transposed", True),
}


def fit_affine(points):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return my - slope * mx, slope


def profile_lines(path):
    out = []
    for line in Path(path).read_text().splitlines():
        if line.startswith('{"quartz159_eval_profile"'):
            out.append(json.loads(line)["quartz159_eval_profile"])
    return out


def probe(label, template=None, tag=None):
    binary, digest, kernel, profile = CONFIGURATIONS[label]
    E.bind_binary(binary, digest, kernel=kernel, profile=profile)
    panel = E.read(E.RUN158 / "learning158/PANEL158.json")
    name = label if tag is None else f"{label}-{tag}"
    final = E.RUN / "cost_probe159" / name
    out = E.RUN / "cost_probe159" / ("pending_" + name)
    lanes = {}
    for lane in E.lanes():
        model = Path(template.format(lane=lane)) if template else E.frozen_model(lane)
        native = E.Native(out / "logs" / (lane + ".jsonl"))
        records = []
        try:
            for root in panel["lanes"][lane]["splits"]["calibration"]:
                state = native.open(
                    lane, root["history"], root["initial_options"], features=True
                )
                nnz = sum(1 for v in state["x256"] if v != 0.0)
                for n in BUDGETS:
                    for rep in range(REPEATS):
                        r = native.fixed(
                            model, n, E.seed("cost", lane, root["id"], n, rep)
                        )
                        records.append(
                            dict(
                                root=root["id"],
                                n=n,
                                rep=rep,
                                iterations=r["iterations"],
                                evaluator_calls=r["evaluator_calls"],
                                cpu_ns=r["cpu_used_at_stop_ns"],
                                init_ns=r.get("initialization_cpu_ns"),
                                op_ns=r["operation_process_cpu_ns"],
                                legal=len(state["legal"]),
                                nnz=nnz,
                                stop=r["stop_reason"],
                            )
                        )
        finally:
            life = native.close()
        best = {}
        for row in records:
            key = (row["root"], row["n"])
            best[key] = min(best.get(key, 1 << 62), row["cpu_ns"])
        iters = {(row["root"], row["n"]): row["iterations"] for row in records}
        evals = {(row["root"], row["n"]): row["evaluator_calls"] for row in records}
        c0, c1 = fit_affine([(iters[k], v) for k, v in best.items()])
        big = [(evals[k], iters[k]) for k in best if k[1] == 512]
        entry = dict(
            c_init_ns=c0,
            c_iter_ns=c1,
            family=E.family(lane),
            model=E.model_identity(model),
            nnz_mean=statistics.fmean(r["nnz"] for r in records),
            legal_mean=statistics.fmean(r["legal"] for r in records),
            evals_per_iter_512=statistics.fmean(e / max(i, 1) for e, i in big),
            search_cpu_ns_total=sum(r["cpu_ns"] for r in records),
            evaluator_calls_total=sum(r["evaluator_calls"] for r in records),
            native_process=life,
            records=records,
        )
        if profile:
            lines = profile_lines(native.stderr_path)
            entry["profile"] = lines
            calls = sum(x["calls"] for x in lines)
            feature = sum(x["feature_ns"] for x in lines)
            forward = sum(x["forward_ns"] for x in lines)
            entry.update(
                profile_calls=calls,
                feature_ns_per_call=feature / max(calls, 1),
                forward_ns_per_call=forward / max(calls, 1),
                evaluator_share_of_search_cpu=(feature + forward)
                / entry["search_cpu_ns_total"],
            )
        lanes[lane] = entry
        extra = (
            (
                f" share={entry['evaluator_share_of_search_cpu']:.3f} feat={entry['feature_ns_per_call']:.0f}ns "
                f"fwd={entry['forward_ns_per_call']:.0f}ns"
            )
            if profile
            else ""
        )
        print(
            f"COST159 {name} {lane:16s} c_iter={c1 / 1e3:8.2f}us nnz={entry['nnz_mean']:6.1f} "
            f"legal={entry['legal_mean']:6.1f}{extra}",
            flush=True,
        )
    value = dict(
        schema="origin159_cost_probe/v2",
        label=name,
        bound=dict(E._BOUND),
        budgets=list(BUDGETS),
        repeats=REPEATS,
        estimator="min over repeats, OLS affine in iterations",
        profile_clock="std::time::Instant wall time inside Evaluator::evaluate (single thread)"
        if profile
        else None,
        lanes=lanes,
    )
    E.write(out / "COST_PROBE159.json", value)
    out.rename(final)
    return value


if __name__ == "__main__":
    probe(
        sys.argv[1],
        sys.argv[2] if len(sys.argv) > 2 else None,
        sys.argv[3] if len(sys.argv) > 3 else None,
    )
