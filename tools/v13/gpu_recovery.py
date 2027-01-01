"""Exploratory GPU ablation on the *previously viewed* L02 a4 data only.

Run under an exclusive GPU lease. No new selfplay, no promotion, no F01 claims.
The five lanes are fixed from the historical split audit before model fitting.
"""

import argparse
import json
from pathlib import Path
import random
import torch

from tools.v13.l02_architectures import (
    load_panel_gz,
    evaluation_batch,
    _train_fit,
    build_batch,
    sha256_file,
    EPOCHS,
    BATCH_SZ,
    LR,
)
from tools.v13.learning_guard import Exclusion, flatten
from tools.quartz174.split import validate_rows_strict_v174

LANES = ("gravity_connect4", "hex5", "gomoku7", "gomoku15_omok", "go9_cn")
ARMS = ("B_v12_ctm", "S_v13_ctm")
SEEDS = (2026122901, 2026122902)


def run(raw, out):
    if not torch.cuda.is_available() or not __debug__:
        raise RuntimeError("real CUDA, checks enabled")
    out.mkdir(exist_ok=False)
    inputs = {}

    def read(key):
        p = raw / "L02_a4" / "data" / (key + ".jsonl.gz")
        inputs[key] = sha256_file(p)
        return load_panel_gz(p)

    ev = [read("p99_eval_" + a) for a in ("fixed", "v12")]
    tests = {}
    guards = {}
    for l in LANES:
        rows = flatten(ev[0][l] + ev[1][l])
        validate_rows_strict_v174(l, rows)
        guards[l] = Exclusion(l, rows)
        tests[l] = evaluation_batch(rows)
    audits = []
    fits = []
    for panel in range(2):
        data = {a: read(f"p{panel}_{a}") for a in ARMS}
        batches = {a: {} for a in ARMS}
        for i, l in enumerate(LANES):
            selected = {a: guards[l].select(data[a][l]) for a in ARMS}
            rows = {a: flatten(selected[a][0]) for a in ARMS}
            count = min(map(len, rows.values()))
            for a in ARMS:
                # Draw only from entirely retained games. Match input state counts.
                chosen = random.Random(20261229 + panel * 100 + i).sample(
                    rows[a], count
                )
                batches[a][l] = guards[l].batch(chosen, build_batch)
                audits.append(dict(panel=panel, arm=a, states=count, **selected[a][1]))
        for seed in SEEDS:
            for se in (False, True):
                for arm in ARMS:
                    name = f"{panel}_{arm}_{seed}_{int(se)}.pt"
                    fit = _train_fit(
                        batches[arm],
                        tests,
                        mode="covdir",
                        use_se=se,
                        use_transformer=True,
                        seed=seed,
                        batch_order_seed=seed + panel,
                        save_path=out / name,
                    )
                    fit.update(panel=panel, arm=arm)
                    fits.append(fit)
                    with (out / "partial.jsonl").open("a") as f:
                        f.write(json.dumps(fit, allow_nan=False) + "\n")
                    print(
                        len(fits),
                        arm,
                        seed,
                        se,
                        fit["metrics"]["macro_mse"],
                        fit["metrics"]["macro_ce"],
                        flush=True,
                    )
    result = dict(
        device=torch.cuda.get_device_name(),
        torch_version=str(torch.__version__),
        scope="previously viewed data, selected lanes, no adoption or confirmation",
        training_source="L02_a4 historical generators, not current recovery binary",
        lanes=LANES,
        epochs=EPOCHS,
        batch_size=BATCH_SZ,
        lr=LR,
        inputs=inputs,
        fits=fits,
        guards=audits,
        eligible_for_confirmation=False,
    )
    (out / "exploratory.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.raw, args.out)
