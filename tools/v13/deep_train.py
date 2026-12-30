"""P1-D. Fresh seeds, paired policy treatment and a prespecified live return."""

from collections import Counter
from contextlib import closing
import gzip
import json
import math
from pathlib import Path
import tempfile
from . import fusion_reader as f
from .dev_replay import require, digest, encode, fingerprint, BINARY, BIN, OUT, DEV, A

DEST = OUT / "deeper/p1d"
SEEDS = (301260001, 301260002, 301260003)
MODES = f.MODES


def select_openings(pool, prior):
    forbidden = set(prior)
    out = []
    for op in pool:
        if op["opening_hash"] not in forbidden:
            forbidden.add(op["opening_hash"])
            out.append(op)
        if len(out) == len(SEEDS):
            return out
    raise ValueError("no independent development openings")


def check_fits(rows, training):
    require(
        len(rows) == 9
        and {(r["seed"], r["treatment"]) for r in rows}
        == {(s, m) for s in SEEDS for m in MODES},
        "missing treatment",
    )
    require(
        len({r["ckpt_sha256"] for r in rows}) == 9
        and all(
            r["verified_reload"] and r["steps"] == 255 and r["training"] == training
            for r in rows
        ),
        "fit mismatch",
    )
    for seed in SEEDS:
        require(
            len({r["order"] for r in rows if r["seed"] == seed}) == 1, "order mismatch"
        )


def generation(lanes):
    costs = Counter()
    for lane in lanes:
        with gzip.open(f.PANEL / (lane + ".jsonl.gz"), "rt") as src:
            for pair in map(json.loads, src):
                if pair["role"] != "train":
                    continue
                for g in pair["games"]:
                    if g["arm"] != A:
                        continue
                    costs.update(
                        games=1,
                        rows=len(g["rows"]),
                        sims=sum(r["sims"] for r in g["rows"]),
                        blocks=sum(r["blocks"] for r in g["rows"]),
                    )
    require(costs["games"] == 72, "unexpected generator")
    return costs


def main():
    import torch
    from . import dev_learning as l

    require(digest(BIN) == BINARY and torch.cuda.is_available(), "frozen CUDA runner")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dst = Path(tempfile.mkdtemp(dir=DEST, prefix="train-"))
    print(dst, flush=True)
    train, test, tr, ev = f.panel()
    train[f.LANE].extend(r for r, c in tr)
    auth = json.loads((f.PANEL / "inputs.json").read_text())
    with closing(l.PlanesEncoder(BIN)) as enc:
        pool = l.opening_pools(enc, BIN, l.ALL_LANES, "L02_dev_deep_301260")["eval"]
        ops = {}
        for lane in l.ALL_LANES:
            prior = {op["opening_hash"] for bank in auth.values() for op in bank[lane]}
            prior.update(
                l.symmetry_orbit_key_v174(lane, r)[2] for r in train[lane] + test[lane]
            )
            if lane == f.LANE:
                prior.update(l.symmetry_orbit_key_v174(lane, r)[2] for r, c in ev)
            ops[lane] = select_openings(pool[lane], prior)
    design = dict(
        **DEV,
        source=digest(Path(__file__)),
        trainer=digest(Path(l.__file__)),
        input_source=digest(Path(f.__file__)),
        panel=digest(f.PANEL / "panel.json"),
        cert=f.CERT,
        binary=BINARY,
        training=fingerprint(train),
        eval_sha=fingerprint(test),
        generation_common=generation(train),
        train_rows=sum(map(len, train.values())),
        ordinary_rows=sum(map(len, test.values())),
        intervention_rows=len(tr),
        held_out=len(ev),
        seeds=SEEDS,
        lr=l.LR,
        batch=l.BATCH_SZ,
        epochs=l.EPOCHS,
        ops=ops,
        contrasts=["mask", "proof"],
        baseline="visit",
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
    )
    require(
        (design["train_rows"], design["ordinary_rows"], len(tr), len(ev))
        == (3025, 3542, 9, 6),
        "rows",
    )
    (dst / "design.json").write_text(encode(design))
    loaded = {k: l.build_batch(rows) for k, rows in train.items()}
    ordinary = {k: l.evaluation_batch(rows) for k, rows in test.items()}
    hard = l.build_batch([dict(r, visit_probs=c["target"]) for r, c in ev])
    old = loaded[f.LANE]["pi"].clone()
    gold = l.build_batch([dict(r, visit_probs=f.policy("proof", r, c)) for r, c in tr])[
        "pi"
    ]
    target = torch.zeros_like(old[-9:])
    target[:, : gold.shape[1]] = gold
    require(
        (old[-9:] * target).sum().item() == 0 and target.sum().item() == 9, "overlap"
    )
    fits = []
    for i, seed in enumerate(SEEDS):
        for mode in MODES[i:] + MODES[:i]:
            loaded[f.LANE]["pi"].copy_(old)
            if mode != "visit":
                loaded[f.LANE]["pi"][-9:] = target if mode == "proof" else 0.0
            path = dst / f"{mode}-{seed}.pt"
            fit = l.fit_masked(
                loaded,
                ordinary,
                mode="matched_mean",
                use_se=True,
                use_transformer=True,
                seed=seed,
                batch_order_seed=seed,
                save_path=path,
            )
            require(digest(path) == fit["ckpt_sha256"], "changed checkpoint")
            reader = l.ReaderV13(mode="matched_mean", use_se=True, use_transformer=True)
            reader.load_state_dict(
                torch.load(path, map_location="cpu", weights_only=True)[
                    "model_state_dict"
                ],
                strict=True,
            )
            reader.cuda().eval()
            audit = l.predictive_metrics(reader, ordinary)
            require(
                all(
                    math.isclose(audit[k], fit["metrics"][k], abs_tol=1e-6)
                    for k in ("macro_ce", "macro_mse")
                ),
                "reload mismatch",
            )
            with torch.inference_mode():
                lp = reader(hard)[0].log_softmax(1)
                logps = (lp * hard["pi"]).sum(1)
                rank = 1 + ((lp > logps[:, None]) & hard["M"]).sum(1)
                hits = (lp.argmax(1) == hard["pi"].argmax(1)).sum().item()
                fit.update(
                    treatment=mode,
                    training=design["training"],
                    order=fingerprint(
                        [
                            seed,
                            list(loaded),
                            [len(g["X"]) for g in loaded.values()],
                            l.EPOCHS,
                            l.BATCH_SZ,
                        ]
                    ),
                    verified_reload=True,
                    hits=hits,
                    proof_ce=-float(logps.mean()),
                    rank=rank.tolist(),
                )
            del reader
            fits.append(fit)
            (dst / "partial.json").write_text(encode(fits))
            print(seed, mode, fit["steps"], fit["proof_ce"], flush=True)
    check_fits(fits, design["training"])
    (dst / "training.json").write_text(
        encode(dict(**design, fits=fits, design_sha=digest(dst / "design.json")))
    )


if __name__ == "__main__":
    main()
